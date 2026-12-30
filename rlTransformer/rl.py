"""Reinforcement learning for the transformer: PPO from an imitation checkpoint.

    ./venv/bin/python -m rlTransformer.rl --steps 3000000      # run again to continue up to --steps

Each match: 6 learning tanks, 2 of the best PPO bot, 2 scripted bots (--herders:
scripted bots that try to push others out of the zone take their places). A
penalty for drifting from the starting policy (--anchor) keeps its style.
Battle royale only.
"""

import argparse
import copy
import json
import os
import time

# Rewards (names from rl/br_env.py, which reads this at import; workers inherit it).
REWARDS = {"XP_REWARD": 0.005, "DEAL_BAR_REWARD": 4.0, "KILL_REWARD": 5.0, "SURVIVE_BONUS": 0.1,
           "HEALTH_C": 2.0, "HEALTH_FULL": 0.5,     # damage costs nothing above half health...
           "ZONE_MARGIN_C": 3.0, "OUTSIDE_PENALTY": 0.1}    # ...so the zone needs its own cost
os.environ.setdefault("AUTODIEP_REWARDS", json.dumps(REWARDS))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from game.settings import FFA
from rl.br_agent import latest_br_checkpoint
from rl.br_env import OBS_DIM, BRMatch, VecBR
from rl.br_eval import load
from rl.br_policy import actions_to_array

from .agent import CLASS_PATH, env_action, stage_duel
from .eval import style
from .model import ACT_DIM, CONTEXT, N_KEYS, load_net

LEARNERS, PPO_BOTS, SCRIPTED = range(6), (6, 7), (8, 9)
WARM = 20           # decisions of context every trained decision gets at least (if its life is that old)
GAMMA, LAM, CLIP, TARGET_KL = 0.999, 0.95, 0.2, 0.015
WINDOWS = 256       # per minibatch
CRITIC_WARMUP = 5   # iterations in which only the critic learns


class KeysMatch(BRMatch):
    """BRMatch whose learner slots take the transformer's action vectors."""
    transformers = LEARNERS

    def observe(self):
        self.seen = super().observe()
        return self.seen

    def step(self, actions):
        obs, _, umask, _, valid = self.seen
        rows = actions.copy()
        for i in self.transformers:
            if valid[i]:
                rows[i] = env_action(actions[i], self.angles[i], umask[i], obs[i])
        return super().step(rows)


class LeagueMatch(KeysMatch):
    """KeysMatch with transformers in the PPO bots' slots too."""
    transformers = (*LEARNERS, *PPO_BOTS)


class DuelMatch(LeagueMatch):
    """LeagueMatch, but every other world only plays final 1v1s: a learner
    against another learner or one of the saved bots."""

    def _new_match(self):
        super()._new_match()
        if self.seed % 2:
            rng = self.world.rng
            a, other = rng.sample(LEARNERS, 2)
            stage_duel(self.world, a, rng.choice([other, *PPO_BOTS]))


class History:
    """The last CONTEXT (obs, previous action) of every row, as the network's input."""

    def __init__(self, n, device, context=CONTEXT, keep=None):
        self.context, self.keep = context, keep or context - 1     # see model.TargetNet
        self.x = torch.zeros(n, context, OBS_DIM + ACT_DIM, device=device)
        self.len = torch.zeros(n, dtype=torch.long, device=device)
        self.rows = torch.arange(n, device=device)

    def push(self, obs, prev, alive):
        full = (self.len == self.context)[:, None, None]
        self.x = torch.where(full, self.x.roll(self.keep - self.context, 1), self.x)
        at = torch.where(self.len == self.context, self.keep, self.len)
        self.x[self.rows, at] = torch.cat([obs, prev], -1)
        self.len = torch.where(alive, at + 1, 0)        # a dead row starts over
        return at


def log_prob(logits, aim, log_std, act, smask):
    """Of the keys (the trigger only counts when the gun is loaded) and the aim angle."""
    keys = -F.binary_cross_entropy_with_logits(logits, act[..., :N_KEYS], reduction="none")
    keys = keys[..., :-1].sum(-1) + keys[..., -1] * smask
    return keys - 0.5 * (aim_error(aim, act[..., N_KEYS:]) / log_std.exp()) ** 2 - log_std


def aim_error(a, b):
    """Signed angle between unit vectors."""
    return torch.atan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1))


def windows(alive, starts, context=CONTEXT, warm=WARM):
    """Cut every life in a (time, row) buffer into windows of `context`, so each
    decision after the first `warm` (which are only there as context) is trained
    exactly once -> (first time, row, positions that count (W, context))."""
    out = []
    for r in range(alive.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[0, alive[:, r], 0]) | np.r_[starts[:, r] & alive[:, r], 0])
        for a, b in zip(edges[:-1], edges[1:]):
            if not alive[a, r]:
                continue
            first = 0 if starts[a, r] else warm
            while a + first < b:
                at = np.arange(context)
                out.append((a, r, (at >= first) & (a + at < b) & (a + at >= warm)))
                a, first = a + context - warm, warm
    out = [w for w in out if w[2].any()]
    return np.array([w[0] for w in out]), np.array([w[1] for w in out]), np.array([w[2] for w in out])


def gae(rewards, values, dones, last_value):
    adv, running = np.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        nxt = last_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + GAMMA * nxt * (1 - dones[t]) - values[t]
        running = delta + GAMMA * LAM * (1 - dones[t]) * running
        adv[t] = running
    return adv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="checkpoints/transformer_me.pt")
    p.add_argument("--out", default="checkpoints/transformer_rl.pt", help="continued if it exists")
    p.add_argument("--steps", type=int, default=3_000_000, help="total decisions by the learning tanks")
    p.add_argument("--anchor", type=float, default=0.02, help="weight of the drift penalty")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--matches", type=int, default=4, help="per worker")
    p.add_argument("--herders", type=int, default=0, choices=range(4), help="zone herders per match")
    p.add_argument("--progress", metavar="FILE", help="keep decisions done/total in this file")
    args = p.parse_args()
    if FFA:
        raise SystemExit("The rewards here are for battle royale; run without AUTODIEP_MODE=ffa")
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    # eval() everywhere: dropout would make the same action's probability change by itself.
    start = load_net(args.init).to(device)
    net = copy.deepcopy(start)
    log_std = nn.Parameter(torch.tensor(-3.0, device=device))      # aim noise, ~3 degrees
    critic = nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                           nn.Linear(256, 1)).to(device)
    opt = torch.optim.Adam([{"params": [*net.parameters(), log_std], "lr": args.lr},
                            {"params": critic.parameters(), "lr": 3e-4}])
    steps = iteration = 0
    if os.path.isfile(args.out):
        ck = torch.load(args.out, map_location=device)
        net.load_state_dict(ck["rl"]["net"])
        critic.load_state_dict(ck["rl"]["critic"])
        log_std.data.copy_(ck["rl"]["log_std"])
        opt.load_state_dict(ck["rl"]["opt"])
        steps, iteration = ck["rl"]["steps"], ck["rl"]["iteration"]
        print(f"Continuing {args.out} at {steps} steps")

    scripted = range(10 - max(len(SCRIPTED), args.herders), 10)
    env = VecBR(args.workers, args.matches, seed=20_000_000 + steps, scripted=scripted, herders=args.herders,
                class_paths={i: CLASS_PATH for i in LEARNERS}, match_cls=KeysMatch)
    slot = np.arange(env.n) % 10
    mine, theirs = np.flatnonzero(np.isin(slot, LEARNERS)), np.flatnonzero(np.isin(slot, PPO_BOTS) & ~np.isin(slot, scripted))
    ppo = load(latest_br_checkpoint())
    n, T = len(mine), args.rollout
    buf = {k: np.zeros((WARM + T, n) + shape, np.float32) for k, shape in dict(
        obs=(OBS_DIM,), prev=(ACT_DIM,), act=(ACT_DIM,), smask=(), alive=(), start=(), reward=(),
        done=(), value=(), played=()).items()}
    buf["act"][..., N_KEYS] = 1.0      # a zero aim has no angle: its gradient is nan even when masked out
    hist = History(n, device)
    to = lambda x: torch.as_tensor(x, device=device)
    prev, was_alive = np.zeros((n, ACT_DIM), np.float32), np.zeros(n, bool)
    state = env.observe()
    recent, t0, steps0 = [], time.time(), steps
    try:
        while steps < args.steps:
            for v in buf.values():      # the end of the last rollout is context for this one
                v[:WARM] = v[-WARM:].copy()
            for t in range(WARM, WARM + T):
                obs, tmask, umask, smask, valid = state
                alive = valid[mine] > 0
                prev[~was_alive] = 0.0
                with torch.no_grad():
                    o = to(obs[mine])
                    at = hist.push(o, to(prev), to(alive))
                    logits, aim = net(*hist.x.split((OBS_DIM, ACT_DIM), -1))
                    logits, aim = logits[hist.rows, at], aim[hist.rows, at]
                    keys = (torch.rand_like(logits) < torch.sigmoid(logits)).float()
                    angle = torch.atan2(aim[:, 1], aim[:, 0]) + log_std.exp() * torch.randn(n, device=device)
                    act = torch.cat([keys, angle.cos()[:, None], angle.sin()[:, None]], -1)
                    played = log_prob(logits, aim, log_std, act, to(smask[mine])).cpu().numpy()
                    act = act.cpu().numpy()
                    value = critic(o)[:, 0].cpu().numpy()
                    a, _, _ = ppo.act(*(torch.as_tensor(x[theirs]) for x in (obs, tmask, umask, smask)))
                acts = np.zeros((env.n, 7), np.float32)
                acts[mine], acts[theirs] = act, actions_to_array(a)
                rewards, dones, episodes = env.step(acts)
                for k, v in dict(obs=obs[mine], prev=prev, act=act, smask=smask[mine], alive=alive,
                                 start=alive & ~was_alive, reward=rewards[mine], done=dones[mine],
                                 value=value, played=played).items():
                    buf[k][t] = v
                recent += [e for e in episodes if e["slot"] in LEARNERS]
                prev = act.copy()
                was_alive = alive & (dones[mine] == 0)      # a new match can start right after a death
                hist.len[to(~was_alive)] = 0
                state = env.observe()

            with torch.no_grad():
                last = critic(to(state[0][mine]))[:, 0].cpu().numpy()
            new = slice(WARM, None)
            adv = np.zeros_like(buf["reward"])
            adv[new] = gae(buf["reward"][new], buf["value"][new], buf["done"][new], last)
            t_first, row, mask = windows(buf["alive"].astype(int), buf["start"].astype(int))
            ix = np.minimum(t_first[:, None] + np.arange(CONTEXT), WARM + T - 1)
            data = {k: to(v[ix, row[:, None]]) for k, v in
                    dict(buf, adv=adv, ret=adv + buf["value"]).items() if k not in ("alive", "start", "reward")}
            data["mask"] = m = to(mask)
            with torch.no_grad():
                # The old probabilities are recomputed on these windows (not taken from play, where
                # the context was a little longer), so the ratio starts at exactly 1.
                parts = [(log_prob(*net(data["obs"][w], data["prev"][w]), log_std, data["act"][w],
                                   data["smask"][w]), *start(data["obs"][w], data["prev"][w]))
                         for w in torch.arange(len(ix), device=device).split(WINDOWS)]
                data["logp"], data["logits0"], data["aim0"] = (torch.cat(x) for x in zip(*parts))
                # Where that shorter context changes its mind (mostly about which target to aim at),
                # the action isn't one it would have sampled: leave those decisions out.
                agrees = (data["logp"] - data["played"]).abs() < 1.0
                left_out = 1 - agrees[m].float().mean().item()
                m &= agrees
                a = data["adv"][m]
                data["adv"] = (data["adv"] - a.mean()) / (a.std() + 1e-8)

            train_policy, kl = iteration >= CRITIC_WARMUP, 0.0
            for _ in range(args.epochs):
                for w in torch.randperm(len(ix), device=device).split(WINDOWS):
                    # The network sees whole windows; everything after it only the rows that count.
                    # (Masking the losses instead isn't enough: a dead row's ratio can be inf, and inf * 0 = nan.)
                    obs, prev_act, on = data["obs"][w], data["prev"][w], m[w]
                    d = {k: v[w][on] for k, v in data.items()}
                    v_loss = ((critic(d["obs"])[..., 0] - d["ret"]) ** 2).mean()
                    loss = 0.5 * v_loss
                    if train_policy and kl < 1.5 * TARGET_KL:
                        logits, aim = (x[on] for x in net(obs, prev_act))
                        diff = log_prob(logits, aim, log_std, d["act"], d["smask"]) - d["logp"]
                        diff = diff.clamp(-5, 5)    # a flipped aim is thousands of nats away
                        ratio = diff.exp()
                        surrogate = torch.min(ratio * d["adv"], ratio.clamp(1 - CLIP, 1 + CLIP) * d["adv"])
                        prob = torch.sigmoid(logits)
                        entropy = F.binary_cross_entropy_with_logits(logits, prob, reduction="none").sum(-1) + log_std
                        # KL from the starting policy: keys, then aim.
                        drift = (F.binary_cross_entropy_with_logits(d["logits0"], prob, reduction="none")
                                 - F.binary_cross_entropy_with_logits(logits, prob, reduction="none")).sum(-1)
                        drift = drift + 0.5 * (aim_error(aim, d["aim0"]) / 0.05) ** 2
                        loss = loss + (-surrogate - 0.003 * entropy + args.anchor * drift).mean()
                        kl = (ratio - 1 - diff).mean().item()
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"loss is {loss.item()}; {args.out} still holds the last good round")
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_([*net.parameters(), log_std], 0.5)
                    nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    opt.step()
                    log_std.data.clamp_(-3.9, -1.0)

            alive = buf["alive"][new] > 0
            steps += int(alive.sum())
            iteration += 1
            ck = torch.load(args.init, map_location="cpu")      # same layout, so load_net plays it
            if "legs" in ck:
                ck["model"], ck["legs"] = net.base.state_dict(), net.legs.state_dict()
            else:
                ck["model"] = net.state_dict()
            ck["rl"] = dict(net=net.state_dict(), critic=critic.state_dict(), log_std=log_std.data,
                            opt=opt.state_dict(), steps=steps, iteration=iteration)
            torch.save(ck, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
            if args.progress:
                with open(args.progress, "w") as f:
                    f.write(f"{min(steps, args.steps)}/{args.steps}\n")
            recent = recent[-600:]
            avg = lambda k: np.mean([e[k] for e in recent]) if recent else np.nan      # no match over yet
            ev = 1 - (data["ret"] - data["value"])[m].pow(2).mean() / data["ret"][m].var()
            on_screen, backs_off, outside, _ = style(buf["obs"][new][alive])
            print(f"steps {steps}  {(steps - steps0) / (time.time() - t0):.0f}/s  place {avg('placement'):.2f}"
                  f"  kills {avg('kills'):.2f}  level {avg('level'):.1f}  return {avg('return'):.1f}"
                  f"  enemy on screen {on_screen:.0%}  backs off {backs_off:.0%}  outside {outside:.1%}  kl {kl:.4f}"
                  f"  ev {ev.item():.2f}  aim std {log_std.exp().item():.3f}"
                  f"  left out {left_out:.0%}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
