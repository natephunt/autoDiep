#!/usr/bin/env python3
"""Train the PPO tank agent in the 1v1 sandbox (rl/env.py).

Each fresh run gets its own timestamped folder under checkpoints/, e.g.
checkpoints/2026-09-23_14-32-05/, holding that run's checkpoint(s) plus every
step_<n>.pt snapshot. Resuming (--resume) writes back into the same folder
the checkpoint came from, so a run's history never gets split across
folders.

Three training modes, meant to be run as phases on the SAME checkpoint:
  phase 1 (default): the agent trains against the scripted EnemyTank.
  phase 2a (--self-play): two copies of ONE policy play each other, sharing
    weights - whatever either seat learns is instantly the other's too, but
    an opponent that is always exactly as good as you can collapse into a
    mutual "never engage" standoff (this happened in practice - see the
    STALL_PENALTY / asymmetric reward comments in rl/env.py for the fix).
  phase 2b (--self-play --separate-networks): two INDEPENDENT networks
    (blue/red) play each other and each only trains on its own experience.
    Real skill gaps can persist between them, which avoids the mutual-
    standoff failure mode of the shared-weight variant at the cost of
    training (and checkpointing) two networks instead of one.
  Pass --resume so a later phase continues learning from an earlier phase's
  weights instead of starting over. For --separate-networks, resuming a run
  that only has a single shared checkpoint (e.g. straight from phase 1)
  seeds BOTH blue and red from it identically; they diverge from there.

Usage:
    ./venv/bin/python -m rl.train
    ./venv/bin/python -m rl.train --timesteps 2000000 --n-envs 32
    ./venv/bin/python -m rl.train --resume checkpoints/2026-09-23_14-32-05 --timesteps 4000000
    # phase 2a, continuing the same run:
    ./venv/bin/python -m rl.train --resume checkpoints/2026-09-23_14-32-05 \\
        --timesteps 6000000 --self-play
    # phase 2b, two independent networks:
    ./venv/bin/python -m rl.train --resume checkpoints/2026-09-23_14-32-05 \\
        --timesteps 6000000 --self-play --separate-networks
"""

import argparse
import os
import time
from collections import deque

import torch

from .checkpoint_utils import (
    load_flexible, new_run_name, open_metrics_csv, resolve_checkpoint_path, save_checkpoint,
)
from .env import VecSelfPlayEnv, VecTwoPlayerEnv
from .eval import evaluate_vs_scripted
from .network import ActorCritic
from .ppo import PPO, VecDuelEnv, collect_rollout_two_player

METRICS_FIELDS = [
    "timesteps", "rollout", "wall_time_sec", "fps", "entropy_coef",
    "avg_return", "win_rate", "avg_length", "avg_damage_dealt", "avg_damage_taken",
    "accuracy", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
    "explained_variance", "grad_norm", "aim_std_x", "aim_std_y",
    "eval_win_rate_vs_scripted", "eval_return_vs_scripted",
]

SIDE_FIELDS = [
    "avg_return", "win_rate", "avg_damage_dealt", "avg_damage_taken", "accuracy",
    "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
    "explained_variance", "grad_norm", "aim_std_x", "aim_std_y",
    "eval_win_rate_vs_scripted", "eval_return_vs_scripted",
]
TWO_PLAYER_METRICS_FIELDS = (
    ["timesteps", "rollout", "wall_time_sec", "fps", "entropy_coef", "avg_length"]
    + [f"blue_{f}" for f in SIDE_FIELDS]
    + [f"red_{f}" for f in SIDE_FIELDS]
)


def _avg(d):
    return sum(d) / len(d) if d else float("nan")


def _entropy_coef_at(args, timesteps, start_timestep=0):
    """Progress through THIS invocation's own decay arc, not cumulative
    absolute timesteps - a resumed phase must get its own full
    entropy_coef -> entropy_coef_final schedule starting fresh, or (as
    actually happened once) it inherits whatever decay position the
    cumulative timestep count implies and can start most of the way to
    entropy_coef_final already, with almost no exploration budget left in
    the new phase to recover from a losing position before freezing into it."""
    phase_budget = max(1, args.timesteps - start_timestep)
    progress = min(1.0, (timesteps - start_timestep) / phase_budget)
    return args.entropy_coef + (args.entropy_coef_final - args.entropy_coef) * progress


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--n-steps", type=int, default=256, help="steps per env per rollout")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=0.01,
                    help="entropy bonus coefficient at the START of this run (decays "
                         "linearly to --entropy-coef-final by --timesteps). A FIXED "
                         "entropy_coef held for millions of steps was found to be a real "
                         "problem: once the reward gradient on a given action saturates "
                         "(e.g. shoot-probability above ~20%% is behaviorally identical "
                         "during training because the reload cooldown already gates "
                         "actual firing - see rl/env.py's Tank.can_shoot()), entropy "
                         "becomes the only force still pushing that head's probability "
                         "around, and it pushes toward 0.5 (max entropy for a binary "
                         "choice), eroding a previously-decisive policy over time.")
    p.add_argument("--entropy-coef-final", type=float, default=0.001,
                    help="entropy bonus coefficient at --timesteps (see --entropy-coef)")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--core-obs-only", action="store_true",
                    help="use exactly the 24-dim observation from the spec, "
                         "no self-hp/self-velocity extras")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                    help="parent folder; each fresh run gets its own timestamped "
                         "subfolder here")
    p.add_argument("--save-every", type=int, default=20, help="rollouts between checkpoints")
    p.add_argument("--resume", type=str, default=None,
                    help="a run folder (or a .pt file inside one) to continue - "
                         "checkpoints keep saving into that same folder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--self-play", action="store_true",
                    help="phase 2: train two copies of the current policy against "
                         "each other instead of the scripted EnemyTank. Combine with "
                         "--resume to carry over a phase-1 checkpoint's weights.")
    p.add_argument("--separate-networks", action="store_true",
                    help="with --self-play: use two INDEPENDENT networks (blue/red) "
                         "instead of one shared-weight policy playing itself. Saves "
                         "blue.pt/red.pt (+ step_<n>_blue.pt/step_<n>_red.pt) in the "
                         "run folder instead of latest.pt.")
    p.add_argument("--resume-blue", type=str, default=None,
                    help="--separate-networks only: exact checkpoint file to seed blue "
                         "from, overriding --resume's own resolution for this side (e.g. "
                         "pick a specific step_N_blue.pt rather than that folder's "
                         "current blue.pt). Pair with --resume-red to pick both explicitly.")
    p.add_argument("--resume-red", type=str, default=None,
                    help="--separate-networks only: exact checkpoint file to seed red from "
                         "- see --resume-blue.")
    p.add_argument("--eval-every", type=int, default=25,
                    help="self-play only: rollouts between held-out evaluations "
                         "against the scripted EnemyTank (the real progress signal, "
                         "since self-play win_rate is tautologically ~50%%)")
    p.add_argument("--eval-episodes", type=int, default=20,
                    help="self-play only: episodes per held-out evaluation")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    if args.self_play and args.separate_networks:
        run_separate_networks(args, device)
        return
    run_shared_weights(args, device)


def run_shared_weights(args, device):
    """Phase 1 (scripted opponent) or phase 2a (--self-play, one shared
    network playing both seats of its own mirror match)."""
    if args.self_play:
        vec_env = VecSelfPlayEnv(args.n_envs, include_extra_obs=not args.core_obs_only,
                                  seed=args.seed)
        print(
            f"Self-play mode: {args.n_envs} mirrored matches ({vec_env.n_envs} effective "
            "parallel agents). win_rate/damage_dealt/damage_taken below are tautologically "
            "~50%/symmetric (one seat's win is the other seat's loss) - watch "
            "eval_win_rate_vs_scripted for real progress instead."
        )
    else:
        vec_env = VecDuelEnv(args.n_envs, include_extra_obs=not args.core_obs_only, seed=args.seed)
    net = ActorCritic(vec_env.obs_dim)

    start_timestep = 0
    fully_compatible = False
    if args.resume:
        resume_path = resolve_checkpoint_path(args.resume)
        run_dir = os.path.dirname(resume_path)
        ckpt = torch.load(resume_path, map_location=device)
        fully_compatible = load_flexible(net, ckpt["model"], source_label=resume_path)
        start_timestep = ckpt.get("timesteps", 0)
        print(f"Resuming run '{run_dir}' at timestep {start_timestep}")
    else:
        run_dir = os.path.join(args.checkpoint_dir, new_run_name())
        print(f"Starting new run '{run_dir}'")

    ppo = PPO(net, device, lr=args.lr, epochs=args.epochs, minibatch_size=args.minibatch_size,
              entropy_coef=args.entropy_coef)
    if args.resume and fully_compatible and ckpt.get("optimizer") is not None:
        # Only safe when the architecture matched exactly - see load_flexible's
        # docstring: Adam's load_state_dict doesn't validate shapes, so a
        # mismatch here wouldn't raise until well into the first update.
        ppo.optimizer.load_state_dict(ckpt["optimizer"])
    elif args.resume and ckpt.get("optimizer") is not None:
        print("Skipping optimizer state (architecture changed) - starting fresh Adam moments.")

    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.csv")
    metrics_file, metrics_writer = open_metrics_csv(metrics_path, METRICS_FIELDS)

    obs = vec_env.reset()

    recent_returns = deque(maxlen=200)
    recent_wins = deque(maxlen=200)
    recent_lengths = deque(maxlen=200)
    recent_damage_dealt = deque(maxlen=200)
    recent_damage_taken = deque(maxlen=200)
    recent_accuracy = deque(maxlen=200)
    timesteps = start_timestep
    rollout_i = 0
    t_start = time.time()

    while timesteps < args.timesteps:
        buffer, last_value, next_obs = ppo.collect_rollout(vec_env, obs, args.n_steps)
        obs = next_obs.cpu().numpy()
        # vec_env.n_envs is the *effective* parallel-agent count: equals
        # --n-envs normally, but 2x that in self-play (each match runs 2
        # simultaneous agent-steps, one per seat).
        timesteps += args.n_steps * vec_env.n_envs
        rollout_i += 1

        ppo.entropy_coef = _entropy_coef_at(args, timesteps, start_timestep)
        stats = ppo.update(buffer, last_value)

        for ep in vec_env.drain_episode_stats():
            recent_returns.append(ep["return"])
            recent_wins.append(1.0 if ep["won"] else 0.0)
            recent_lengths.append(ep["length"])
            recent_damage_dealt.append(ep["damage_dealt"])
            recent_damage_taken.append(ep["damage_taken"])
            recent_accuracy.append(ep["accuracy"])

        elapsed = time.time() - t_start
        fps = int(timesteps / max(elapsed, 1e-6))

        avg_ret = _avg(recent_returns)
        win_rate = _avg(recent_wins)
        avg_length = _avg(recent_lengths)
        avg_dmg_dealt = _avg(recent_damage_dealt)
        avg_dmg_taken = _avg(recent_damage_taken)
        accuracy = _avg(recent_accuracy)
        aim_std = net.aim_std().detach().cpu().tolist() * 2  # one aim dim; CSV keeps x/y columns

        eval_win_rate = eval_return = float("nan")
        if args.self_play and rollout_i % args.eval_every == 0:
            eval_win_rate, eval_return = evaluate_vs_scripted(
                net, device, episodes=args.eval_episodes,
                include_extra_obs=not args.core_obs_only,
            )

        print(
            f"t={timesteps:>9d} rollout={rollout_i:>5d} fps={fps:>5d} "
            f"avg_return={avg_ret:6.2f} win_rate={win_rate:5.2%} len={avg_length:6.1f} "
            f"dmg_dealt={avg_dmg_dealt:5.1f} dmg_taken={avg_dmg_taken:5.1f} acc={accuracy:5.2%} | "
            f"p_loss={stats['policy_loss']:+.4f} v_loss={stats['value_loss']:.4f} "
            f"ent={stats['entropy']:.3f} kl={stats['approx_kl']:.4f} "
            f"clip={stats['clip_fraction']:5.2%} ev={stats['explained_variance']:+.3f} "
            f"grad={stats['grad_norm']:.3f} aim_std=({aim_std[0]:.3f},{aim_std[1]:.3f})"
            + (f" | vs_scripted: win_rate={eval_win_rate:5.2%} return={eval_return:6.2f}"
               if eval_win_rate == eval_win_rate else "")  # NaN != NaN
        )

        metrics_writer.writerow({
            "timesteps": timesteps, "rollout": rollout_i, "wall_time_sec": elapsed, "fps": fps,
            "entropy_coef": ppo.entropy_coef,
            "avg_return": avg_ret, "win_rate": win_rate, "avg_length": avg_length,
            "avg_damage_dealt": avg_dmg_dealt, "avg_damage_taken": avg_dmg_taken,
            "accuracy": accuracy, "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"], "entropy": stats["entropy"],
            "approx_kl": stats["approx_kl"], "clip_fraction": stats["clip_fraction"],
            "explained_variance": stats["explained_variance"], "grad_norm": stats["grad_norm"],
            "aim_std_x": aim_std[0], "aim_std_y": aim_std[1],
            "eval_win_rate_vs_scripted": eval_win_rate, "eval_return_vs_scripted": eval_return,
        })
        metrics_file.flush()

        if rollout_i % args.save_every == 0:
            save_checkpoint(net, ppo.optimizer, timesteps, run_dir, vec_env.obs_dim,
                             args.core_obs_only)

    save_checkpoint(net, ppo.optimizer, timesteps, run_dir, vec_env.obs_dim,
                     args.core_obs_only)
    metrics_file.close()
    print("Training complete.")


def _resolve_two_player_sources(resume_arg):
    """Figures out what --resume should feed into --separate-networks:
    (run_dir, blue_path, red_path, shared_path) - exactly one of
    (blue_path and red_path) or shared_path is set, the other pair is None.

    - A folder (or the checkpoints root) with existing blue.pt/red.pt in it:
      resume each network from its own file.
    - A specific single .pt file (e.g. an old run's latest.pt, or a
      pre-collapse step_N.pt snapshot picked out by hand): seed BOTH
      networks from exactly that file - never silently substitutes a
      different file (like that folder's latest.pt) even if one exists,
      since the whole point of naming a specific snapshot is to pick that
      one over whatever "latest" currently means.
    - A folder with neither blue/red nor a file explicitly named: fall back
      to resolve_checkpoint_path's "most recent run" search.
    """
    if os.path.isdir(resume_arg):
        run_dir = resume_arg
        explicit_shared = None
    else:
        run_dir = os.path.dirname(resume_arg)
        explicit_shared = resume_arg

    blue_path = os.path.join(run_dir, "blue.pt")
    red_path = os.path.join(run_dir, "red.pt")
    if os.path.isfile(blue_path) and os.path.isfile(red_path):
        return run_dir, blue_path, red_path, None

    if explicit_shared and os.path.isfile(explicit_shared):
        return run_dir, None, None, explicit_shared

    shared_path = resolve_checkpoint_path(run_dir, name="latest")
    return os.path.dirname(shared_path), None, None, shared_path


def run_separate_networks(args, device):
    """Phase 2b: two independently-trained networks (blue/red) play each
    other. See the module docstring and rl/env.py's reward-shaping comments
    for why this exists (the shared-weight variant's mirror-match dynamic
    collapsed into a mutual standoff in practice)."""
    vec_env = VecTwoPlayerEnv(args.n_envs, include_extra_obs=not args.core_obs_only,
                               seed=args.seed)
    print(
        f"Self-play mode (separate networks): {args.n_envs} matches, blue vs. red, "
        "each training only on its own experience. win_rate/avg_return are now "
        "genuinely meaningful (not tautological) since the two sides can actually differ."
    )
    net_blue = ActorCritic(vec_env.obs_dim)
    net_red = ActorCritic(vec_env.obs_dim)

    start_timestep = 0
    ckpt_blue = ckpt_red = None
    blue_compatible = red_compatible = False
    if bool(args.resume_blue) != bool(args.resume_red):
        raise SystemExit("--resume-blue and --resume-red must be given together")

    if args.resume_blue:
        # Explicit per-side checkpoints (e.g. picking two different step_N
        # snapshots, possibly not even each other's most recent). Always a
        # NEW run folder - never silently overwrite either source file's own
        # run just because they happen to live in the same directory as
        # a plain blue.pt/red.pt that isn't what was actually asked for.
        ckpt_blue = torch.load(args.resume_blue, map_location=device)
        ckpt_red = torch.load(args.resume_red, map_location=device)
        blue_compatible = load_flexible(net_blue, ckpt_blue["model"], source_label=args.resume_blue)
        red_compatible = load_flexible(net_red, ckpt_red["model"], source_label=args.resume_red)
        start_timestep = max(ckpt_blue.get("timesteps", 0), ckpt_red.get("timesteps", 0))
        run_dir = os.path.join(args.checkpoint_dir, new_run_name())
        print(f"Starting new run '{run_dir}': blue seeded from {args.resume_blue} "
              f"(t={ckpt_blue.get('timesteps', 0)}), red seeded from {args.resume_red} "
              f"(t={ckpt_red.get('timesteps', 0)})")
    elif args.resume:
        run_dir, blue_path, red_path, shared_path = _resolve_two_player_sources(args.resume)
        if blue_path:
            ckpt_blue = torch.load(blue_path, map_location=device)
            ckpt_red = torch.load(red_path, map_location=device)
            blue_compatible = load_flexible(net_blue, ckpt_blue["model"], source_label=blue_path)
            red_compatible = load_flexible(net_red, ckpt_red["model"], source_label=red_path)
            start_timestep = max(ckpt_blue.get("timesteps", 0), ckpt_red.get("timesteps", 0))
            print(f"Resuming two-network run '{run_dir}' "
                  f"(blue @ {ckpt_blue.get('timesteps', 0)}, red @ {ckpt_red.get('timesteps', 0)})")
        else:
            ckpt_shared = torch.load(shared_path, map_location=device)
            load_flexible(net_blue, ckpt_shared["model"], source_label=shared_path)
            load_flexible(net_red, ckpt_shared["model"], source_label=shared_path)
            start_timestep = ckpt_shared.get("timesteps", 0)
            print(f"Resuming '{run_dir}': no blue.pt/red.pt yet, seeding BOTH networks "
                  f"from {shared_path} - they'll diverge from here.")
    else:
        run_dir = os.path.join(args.checkpoint_dir, new_run_name())
        print(f"Starting new two-network run '{run_dir}'")

    ppo_blue = PPO(net_blue, device, lr=args.lr, epochs=args.epochs,
                   minibatch_size=args.minibatch_size, entropy_coef=args.entropy_coef)
    ppo_red = PPO(net_red, device, lr=args.lr, epochs=args.epochs,
                  minibatch_size=args.minibatch_size, entropy_coef=args.entropy_coef)
    # Only safe when each network's architecture matched exactly - see
    # load_flexible's docstring: Adam's load_state_dict doesn't validate
    # shapes, so a mismatch wouldn't raise until well into the first update.
    if blue_compatible and ckpt_blue.get("optimizer") is not None:
        ppo_blue.optimizer.load_state_dict(ckpt_blue["optimizer"])
    elif ckpt_blue is not None and ckpt_blue.get("optimizer") is not None:
        print("Skipping blue's optimizer state (architecture changed) - starting fresh Adam moments.")
    if red_compatible and ckpt_red.get("optimizer") is not None:
        ppo_red.optimizer.load_state_dict(ckpt_red["optimizer"])
    elif ckpt_red is not None and ckpt_red.get("optimizer") is not None:
        print("Skipping red's optimizer state (architecture changed) - starting fresh Adam moments.")

    os.makedirs(run_dir, exist_ok=True)
    # A different filename from single-network mode's metrics.csv - the two
    # schemas aren't compatible (flat columns vs. blue_/red_-prefixed ones),
    # and open_metrics_csv refuses to migrate a non-additive schema change
    # rather than risk destroying data by guessing a mapping.
    metrics_path = os.path.join(run_dir, "metrics_two_player.csv")
    metrics_file, metrics_writer = open_metrics_csv(metrics_path, TWO_PLAYER_METRICS_FIELDS)

    obs_blue, obs_red = vec_env.reset()
    stats_window = {
        side: {k: deque(maxlen=200) for k in
               ("return", "won", "length", "damage_dealt", "damage_taken", "accuracy")}
        for side in ("blue", "red")
    }
    timesteps = start_timestep
    rollout_i = 0
    t_start = time.time()

    while timesteps < args.timesteps:
        (buf_blue, lv_blue, next_obs_blue,
         buf_red, lv_red, next_obs_red) = collect_rollout_two_player(
            ppo_blue, ppo_red, vec_env, obs_blue, obs_red, args.n_steps
        )
        obs_blue = next_obs_blue.cpu().numpy()
        obs_red = next_obs_red.cpu().numpy()
        # Two independent agent-steps happen per env per rollout step (one
        # per side), matching the shared-weight self-play accounting.
        timesteps += args.n_steps * vec_env.n_envs * 2
        rollout_i += 1

        ppo_blue.entropy_coef = ppo_red.entropy_coef = _entropy_coef_at(args, timesteps, start_timestep)
        stats_blue_ppo = ppo_blue.update(buf_blue, lv_blue)
        stats_red_ppo = ppo_red.update(buf_red, lv_red)

        eps_blue, eps_red = vec_env.drain_episode_stats()
        for side, eps in (("blue", eps_blue), ("red", eps_red)):
            for ep in eps:
                w = stats_window[side]
                w["return"].append(ep["return"])
                w["won"].append(1.0 if ep["won"] else 0.0)
                w["length"].append(ep["length"])
                w["damage_dealt"].append(ep["damage_dealt"])
                w["damage_taken"].append(ep["damage_taken"])
                w["accuracy"].append(ep["accuracy"])

        elapsed = time.time() - t_start
        fps = int(timesteps / max(elapsed, 1e-6))
        avg_length = _avg(stats_window["blue"]["length"])  # same episodes, either side works

        row = {"timesteps": timesteps, "rollout": rollout_i, "wall_time_sec": elapsed,
               "fps": fps, "entropy_coef": ppo_blue.entropy_coef, "avg_length": avg_length}
        line = (f"t={timesteps:>9d} rollout={rollout_i:>5d} fps={fps:>5d} "
                f"ecoef={ppo_blue.entropy_coef:.4f} len={avg_length:6.1f}")

        for side, net, ppo_stats in (("blue", net_blue, stats_blue_ppo), ("red", net_red, stats_red_ppo)):
            w = stats_window[side]
            avg_ret, win_rate = _avg(w["return"]), _avg(w["won"])
            dmg_dealt, dmg_taken, accuracy = _avg(w["damage_dealt"]), _avg(w["damage_taken"]), _avg(w["accuracy"])
            aim_std = net.aim_std().detach().cpu().tolist() * 2  # one aim dim; CSV keeps x/y columns

            eval_win_rate = eval_return = float("nan")
            if rollout_i % args.eval_every == 0:
                eval_win_rate, eval_return = evaluate_vs_scripted(
                    net, device, episodes=args.eval_episodes,
                    include_extra_obs=not args.core_obs_only,
                )

            line += (
                f" | {side}: ret={avg_ret:6.2f} win={win_rate:5.2%} dmg={dmg_dealt:5.1f}/{dmg_taken:5.1f} "
                f"acc={accuracy:5.2%} ent={ppo_stats['entropy']:.3f} kl={ppo_stats['approx_kl']:.4f} "
                f"aim_std=({aim_std[0]:.2f},{aim_std[1]:.2f})"
                + (f" vs_scripted={eval_win_rate:5.2%}" if eval_win_rate == eval_win_rate else "")
            )
            row.update({
                f"{side}_avg_return": avg_ret, f"{side}_win_rate": win_rate,
                f"{side}_avg_damage_dealt": dmg_dealt, f"{side}_avg_damage_taken": dmg_taken,
                f"{side}_accuracy": accuracy, f"{side}_policy_loss": ppo_stats["policy_loss"],
                f"{side}_value_loss": ppo_stats["value_loss"], f"{side}_entropy": ppo_stats["entropy"],
                f"{side}_approx_kl": ppo_stats["approx_kl"], f"{side}_clip_fraction": ppo_stats["clip_fraction"],
                f"{side}_explained_variance": ppo_stats["explained_variance"],
                f"{side}_grad_norm": ppo_stats["grad_norm"],
                f"{side}_aim_std_x": aim_std[0], f"{side}_aim_std_y": aim_std[1],
                f"{side}_eval_win_rate_vs_scripted": eval_win_rate,
                f"{side}_eval_return_vs_scripted": eval_return,
            })

        print(line)
        metrics_writer.writerow(row)
        metrics_file.flush()

        if rollout_i % args.save_every == 0:
            save_checkpoint(net_blue, ppo_blue.optimizer, timesteps, run_dir, vec_env.obs_dim,
                             args.core_obs_only, name="blue")
            save_checkpoint(net_red, ppo_red.optimizer, timesteps, run_dir, vec_env.obs_dim,
                             args.core_obs_only, name="red")

    save_checkpoint(net_blue, ppo_blue.optimizer, timesteps, run_dir, vec_env.obs_dim,
                     args.core_obs_only, name="blue")
    save_checkpoint(net_red, ppo_red.optimizer, timesteps, run_dir, vec_env.obs_dim,
                     args.core_obs_only, name="red")
    metrics_file.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
