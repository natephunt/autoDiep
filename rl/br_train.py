#!/usr/bin/env python3
"""Train the battle royale agent with PPO, one shared policy driving all 10
tanks of every match (self-play). Progress is measured against the scripted
bot: every --eval-every rollouts, one policy tank plays matches against 9
ScriptedBots and we report its average placement (1 = won, 10 = first out).

    ./venv/bin/python -m rl.br_train --timesteps 30000000
    ./venv/bin/python -m rl.br_train --resume checkpoints/br_2026-11-23_12-00-00
"""

import argparse
import csv
import json
import os
import threading
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from .br_env import VecBR
from .br_policy import ACTION_KEYS, BRPolicy, actions_to_array
from .checkpoint_utils import new_run_name
from game.tanks import CLASS_NAMES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=30_000_000, help="agent decisions")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--matches-per-worker", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--entropy-coef-final", type=float, default=0.001)
    p.add_argument("--evolve-eps", type=float, default=1.0,
                   help="random share of class picks at the start of training (1 = classes assigned at random)")
    p.add_argument("--evolve-eps-final", type=float, default=1.0,
                   help="random share of class picks from halfway on")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-matches", type=int, default=20)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--resume", type=str, default=None, help="run folder or .pt file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sync", action="store_true",
                   help="collect and update in turn instead of overlapping them")
    return p.parse_args()


def save(net, opt, timesteps, run_dir):
    payload = {"model": net.state_dict(), "optimizer": opt.state_dict(), "timesteps": timesteps}
    torch.save(payload, os.path.join(run_dir, "latest.pt"))
    torch.save(payload, os.path.join(run_dir, f"step_{timesteps}.pt"))


def evaluate(net, env, matches, deterministic):
    """Policy tank (slot 0 of each match) vs 9 ScriptedBots, picking its own
    class (no exploration mixture unless classes are fully random)."""
    eps = net.evolve_eps
    if eps < 1.0:           # random-class training evaluates with random classes too
        net.evolve_eps = 0.0
    try:
        return _evaluate(net, env, matches, deterministic)
    finally:
        net.evolve_eps = eps


def _evaluate(net, env, matches, deterministic):
    obs, tm, um, sm, valid = env.observe()
    results = []
    while len(results) < matches:
        a, _, _ = net.act(*(torch.as_tensor(x) for x in (obs, tm, um, sm)),
                          deterministic=deterministic)
        _, _, eps = env.step(actions_to_array(a))
        results += [e for e in eps if not e["scripted"]]
        obs, tm, um, sm, valid = env.observe()
    results = results[:matches]
    return (float(np.mean([e["placement"] for e in results])),
            float(np.mean([e["won"] for e in results])),
            float(np.mean([e["level"] for e in results])))


def collect(actor, env, state, T):
    """Play T steps of every match with `actor`. state["obs"] carries the
    latest observation between rollouts."""
    obs, tm, um, sm, valid = state["obs"]
    buf = {k: [] for k in ("obs", "tm", "um", "sm", "valid", "logp", "value", "rew", "done")}
    acts = {k: [] for k in ACTION_KEYS}
    eps_out = []
    for _ in range(T):
        tens = [torch.as_tensor(x) for x in (obs, tm, um, sm)]
        a, logp, value = actor.act(*tens)
        rew, done, eps = env.step(actions_to_array(a))
        eps_out += [e for e in eps if not e["scripted"]]
        for k, v in zip(("obs", "tm", "um", "sm", "valid", "logp", "value", "rew", "done"),
                        (*tens, torch.as_tensor(valid), logp, value,
                         torch.as_tensor(rew), torch.as_tensor(done))):
            buf[k].append(v)
        for k in ACTION_KEYS:
            acts[k].append(a[k])
        obs, tm, um, sm, valid = env.observe()
    _, _, last_value = actor.act(*(torch.as_tensor(x) for x in (obs, tm, um, sm)))
    state["obs"] = (obs, tm, um, sm, valid)
    return {"B": {k: torch.stack(v) for k, v in buf.items()},
            "A": {k: torch.stack(v) for k, v in acts.items()},
            "last_value": last_value, "last_valid": torch.as_tensor(valid),
            "eps": eps_out, "evolve_eps": actor.evolve_eps}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    net = BRPolicy()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    timesteps = 0
    if args.resume:
        path = args.resume if args.resume.endswith(".pt") else os.path.join(args.resume, "latest.pt")
        ckpt = torch.load(path)
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        timesteps = ckpt["timesteps"]
        run_dir = os.path.dirname(path)
        print(f"Resuming {run_dir} at {timesteps}")
    else:
        run_dir = os.path.join("checkpoints", "br_" + new_run_name())
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump(vars(args), f, indent=2)  # read by rl/br_status.py
    start = timesteps

    env = VecBR(args.workers, args.matches_per_worker, seed=args.seed)
    eval_env = VecBR(args.workers, 1, seed=1_000_000, scripted=range(1, 10))
    N, T = env.n, args.n_steps

    fields = ["timesteps", "fps", "ent_coef", "entropy", "kl", "clip_frac", "ev", "aim_std", "evolve_eps",
              "match_len", "avg_level", "avg_kills", "eval_place_sto", "eval_win_sto",
              "eval_level_sto", "eval_place_det", "eval_win_det"] + \
             [f"stat{i}" for i in range(8)] + \
             [f"cls_{c}" for c in CLASS_NAMES] + [f"place_{c}" for c in CLASS_NAMES] + ["lag_kl"]
    metrics_path = os.path.join(run_dir, "metrics.csv")
    new_file = not os.path.isfile(metrics_path)
    if not new_file:
        # Resuming: keep only rows up to the checkpoint, and rewrite the file
        # if this version logs different columns.
        with open(metrics_path, newline="") as f:
            r = csv.DictReader(f)
            old_fields = r.fieldnames
            rows = [row for row in r if int(float(row["timesteps"])) <= timesteps]
        with open(metrics_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        if old_fields != fields:
            print(f"metrics.csv: columns updated")
    mf = open(metrics_path, "a", newline="")
    mw = csv.DictWriter(mf, fieldnames=fields)
    if new_file:
        mw.writeheader()

    recent = deque(maxlen=400)

    def evolve_eps_at(ts):
        # Class exploration: --evolve-eps random picks at the start, easing
        # to --evolve-eps-final by halfway, then held.
        half = min(1.0, 2 * (ts - start) / max(1, args.timesteps - start))
        return args.evolve_eps + (args.evolve_eps_final - args.evolve_eps) * half

    # Rollouts are played by `actor`, a copy of the network. In the default
    # async mode the next rollout is collected on a background thread while
    # the main thread runs the PPO update, so the workers never sit idle; the
    # cost is that each rollout comes from the weights one update old, which
    # PPO's stored log-probs and clipping already account for. --sync plays
    # and updates in turn, as before.
    actor = BRPolicy()
    state = {"obs": env.observe()}

    def start_collect():
        actor.load_state_dict(net.state_dict())
        actor.evolve_eps = evolve_eps_at(timesteps)
        if args.sync:
            return collect(actor, env, state, T)
        box = {}

        def run():
            try:
                box["data"] = collect(actor, env, state, T)
            except BaseException as e:  # re-raised on the main thread
                box["error"] = e
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return th, box

    def finish_collect(job):
        if args.sync:
            return job
        th, box = job
        th.join()
        if "error" in box:
            raise box["error"]
        return box["data"]

    rollout, t0 = 0, time.time()
    data = finish_collect(start_collect())
    while timesteps < args.timesteps:
        job = None if args.sync else start_collect()
        B, A, last_value, last_valid = data["B"], data["A"], data["last_value"], data["last_valid"]
        recent.extend(data["eps"])
        net.evolve_eps = data["evolve_eps"]   # same mixture the samples came from

        # GAE. A slot is only a real sample while its tank is alive and policy
        # controlled (valid). Death / match end sets done, so nothing leaks
        # across into the dead time or the next match.
        adv = torch.zeros(T, N)
        gae = torch.zeros(N)
        for t in reversed(range(T)):
            if t == T - 1:
                next_v, next_ok = last_value, last_valid
            else:
                next_v, next_ok = B["value"][t + 1], B["valid"][t + 1]
            nonterm = (1 - B["done"][t]) * next_ok
            delta = B["rew"][t] + args.gamma * next_v * nonterm - B["value"][t]
            gae = (delta + args.gamma * args.gae_lambda * nonterm * gae) * B["valid"][t]
            adv[t] = gae
        ret = adv + B["value"]

        idx = torch.nonzero(B["valid"].reshape(-1) > 0.5).squeeze(-1)
        flat = lambda x: x.reshape(T * N, *x.shape[2:])[idx]
        F = {k: flat(v) for k, v in B.items()}
        FA = {k: flat(v) for k, v in A.items()}
        f_adv, f_ret = flat(adv), flat(ret)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        n_valid = len(idx)
        timesteps += n_valid
        rollout += 1

        frac = min(1.0, (timesteps - start) / max(1, args.timesteps - start))
        ent_coef = args.entropy_coef + (args.entropy_coef_final - args.entropy_coef) * frac
        # Decoupled PPO (Hilton et al. 2021). In async mode the samples come
        # from the weights one update old, so the trust region is measured
        # from the current pre-update weights ("proximal" policy) and each
        # sample is reweighted by prox / behaviour probability (truncated) to
        # correct for the lag. In --sync mode prox == behaviour and this is
        # plain PPO.
        with torch.no_grad():
            prox = torch.cat([net.evaluate(F["obs"][c], F["tm"][c], F["um"][c], F["sm"][c],
                                           {k: v[c] for k, v in FA.items()})[0]
                              for c in torch.arange(n_valid).split(8192)])
            is_w = (prox - F["logp"]).exp().clamp(max=2.0)
        stats = {"entropy": 0.0, "kl": 0.0, "clip_frac": 0.0, "n": 0, "lag_kl": 0.0}
        with torch.no_grad():
            lr_b = F["logp"] - prox
            stats["lag_kl"] = ((lr_b.exp() - 1) - lr_b).mean().item()
        for _ in range(args.epochs):
            perm = torch.randperm(n_valid)
            for s0 in range(0, n_valid, args.minibatch_size):
                mb = perm[s0:s0 + args.minibatch_size]
                logp, ent, value = net.evaluate(F["obs"][mb], F["tm"][mb], F["um"][mb],
                                                F["sm"][mb], {k: v[mb] for k, v in FA.items()})
                log_ratio = logp - prox[mb]
                ratio = log_ratio.exp()
                adv_mb = f_adv[mb]
                pl = -(is_w[mb] * torch.min(ratio * adv_mb,
                                            ratio.clamp(1 - args.clip, 1 + args.clip) * adv_mb)).mean()
                vl = nn.functional.mse_loss(value, f_ret[mb])
                loss = pl + 0.5 * vl - ent_coef * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    stats["kl"] += ((ratio - 1) - log_ratio).mean().item()
                    stats["clip_frac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
                    stats["entropy"] += ent.mean().item()
                    stats["n"] += 1
        for k in ("entropy", "kl", "clip_frac"):
            stats[k] /= max(1, stats["n"])
        with torch.no_grad():
            ev = 1 - (F["value"] - f_ret).var() / (f_ret.var() + 1e-8)

        fps = int((timesteps - start) / (time.time() - t0))
        row = {"timesteps": timesteps, "fps": fps, "ent_coef": ent_coef, "ev": ev.item(),
               "aim_std": net.aim_std().item(), "evolve_eps": net.evolve_eps, **{k: stats[k] for k in ("entropy", "kl", "clip_frac", "lag_kl")}}
        if recent:
            row["match_len"] = np.mean([e["length"] for e in recent])
            row["avg_level"] = np.mean([e["level"] for e in recent])
            row["avg_kills"] = np.mean([e["kills"] for e in recent])
            st = np.mean([e["stats"] for e in recent], axis=0)
            row.update({f"stat{i}": st[i] for i in range(8)})
            # Class picks and average placement per class (self-play; only
            # tanks that lived long enough to choose count as a class pick).
            for c in CLASS_NAMES:
                eps_c = [e for e in recent if e["cls"] == c]
                row[f"cls_{c}"] = len(eps_c) / len(recent)
                if eps_c:
                    row[f"place_{c}"] = np.mean([e["placement"] for e in eps_c])
        line = (f"t={timesteps:>10d} fps={fps:>6d} ent={stats['entropy']:.2f} kl={stats['kl']:.4f} "
                f"ev={ev.item():+.2f} aim_std={row['aim_std']:.3f} "
                f"len={row.get('match_len', 0):5.1f}s lvl={row.get('avg_level', 0):4.1f} "
                f"kills={row.get('avg_kills', 0):.2f}")
        if rollout % args.eval_every == 0:
            row["eval_place_sto"], row["eval_win_sto"], row["eval_level_sto"] = evaluate(
                net, eval_env, args.eval_matches, deterministic=False)
            row["eval_place_det"], row["eval_win_det"], _ = evaluate(
                net, eval_env, args.eval_matches, deterministic=True)
            line += (f" | vs 9 bots: place sto={row['eval_place_sto']:.1f} "
                     f"det={row['eval_place_det']:.1f} win sto={row['eval_win_sto']:.0%} "
                     f"det={row['eval_win_det']:.0%} lvl={row['eval_level_sto']:.1f}")
        print(line, flush=True)
        mw.writerow(row)
        mf.flush()
        if rollout % args.save_every == 0:
            save(net, opt, timesteps, run_dir)
        data = finish_collect(job if job is not None else start_collect())

    save(net, opt, timesteps, run_dir)
    env.close()
    eval_env.close()
    print(f"Training complete -> {run_dir}")


if __name__ == "__main__":
    main()
