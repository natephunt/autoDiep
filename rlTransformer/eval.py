"""One transformer tank vs 9 scripted bots, like `rl.br_eval bots`, or a 5 v 5
head-to-head against another checkpoint (transformer or PPO; everyone evolves
along CLASS_PATH, equal strength = place 5.5 each).

    ./venv/bin/python -m rlTransformer.eval [CHECKPOINT] [MATCHES] [--deterministic]
    ./venv/bin/python -m rlTransformer.eval NEW 100 --vs checkpoints/best.pt

"backs off" = of the time a healthy tank (over 30% hp) has an enemy on
screen, the share it spends moving away from the nearest one. --herders makes
the scripted bots try to push it out of the zone.
"""

import argparse
import multiprocessing as mp

import numpy as np
import torch

from game.settings import FFA, FPS
from rl.br_env import ACTION_REPEAT, LAYOUT, N_STATS, BRMatch
from rl.br_eval import load, se
from rl.br_policy import actions_to_array

from .agent import CLASS_PATH, TransformerAgent, stage_duel
from .model import CHECKPOINT


def style(obs):
    """(share of rows with an enemy on screen, share of those, healthy, spent backing off, share of
    rows outside the zone, number of rows)."""
    hp, vel = obs[:, N_STATS + 2], obs[:, N_STATS + 4:N_STATS + 6]
    enemy, rel = obs[:, LAYOUT.tank0] > 0, obs[:, LAYOUT.tank0 + 1:LAYOUT.tank0 + 3]
    healthy = enemy & (hp > 0.3)
    away = (vel * rel).sum(1) < -0.2 * np.linalg.norm(rel, axis=1)   # over 20% of base top speed
    return enemy.mean(), away[healthy].mean() if healthy.any() else np.nan, (obs[:, N_STATS + 12] > 0).mean(), len(obs)


def _actor(path, deterministic, seed):
    """fn(tank ids, obs, tmask, angles, umask, smask) -> env action rows, for either kind of checkpoint."""
    if "trunk.0.weight" in torch.load(path, map_location="cpu", weights_only=False).get("model", ()):
        net = load(path)
        return lambda ids, obs, tmask, angles, umask, smask: actions_to_array(
            net.act(*(torch.as_tensor(x) for x in (obs, tmask, umask, smask)), deterministic)[0])
    agent = TransformerAgent(path, deterministic)
    agent.rng = np.random.default_rng(seed)
    return lambda ids, obs, tmask, angles, umask, smask: agent.act(ids, obs, angles, umask)


def _match(args):
    """-> per side: (finished lives, style)."""
    seed, paths, deterministic, herders, *duel = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actors = [_actor(p, deterministic, seed + k) for k, p in enumerate(paths)]
    h2h = len(paths) == 2
    slots = [range(5), range(5, 10)] if h2h else [range(1)]
    m = BRMatch(seed, scripted=() if h2h else range(1, 10), herders=herders,
                class_paths={i: CLASS_PATH for side in slots for i in side})
    if duel and duel[0]:
        stage_duel(m.world, 0, 5)
    lives, seen = [], [[] for _ in slots]
    while True:
        obs, tmask, umask, smask, valid = m.observe()
        acts = np.zeros((len(valid), 7), np.float32)
        for k, side in enumerate(slots):
            ids = [i for i in side if valid[i]]
            if ids:
                seen[k].append(obs[ids])
                acts[ids] = actors[k](ids, obs[ids], tmask[ids], m.angles[ids], umask[ids], smask[ids])
        before = m.world.time
        _, _, episodes = m.step(acts)
        lives += episodes
        if m.world.time < before:       # match over
            return [([e for e in lives if e["slot"] in side and not (duel and duel[0] and e["slot"] % 5)], style(np.concatenate(x)))
                    for side, x in zip(slots, seen)]


def describe(sides):
    """One side's results over all matches -> a line."""
    eps = [e for lives, _ in sides for e in lives]
    seen, away, outside, _ = np.array([st for _, st in sides]).T
    away = away[~np.isnan(away)]
    kills = [e["kills"] for e in eps]
    alive = sum(n for _, (*_, n) in sides) * ACTION_REPEAT / FPS     # seconds, all tanks
    line = (f"kills/life {np.mean(kills):.2f} ± {se(kills):.2f}   kills/min {60 * sum(kills) / alive:.2f}   level {np.mean([e['level'] for e in eps]):.1f}"
            f"   enemy on screen {seen.mean():.0%} ± {se(seen):.0%}   backs off {away.mean():.0%} ± {se(away):.0%}"
            f"   outside zone {outside.mean():.1%}")
    if FFA:
        return line + f"   K/D {sum(kills) / max(1, sum(e['died'] for e in eps)):.2f}"
    # Tanks of one side in one match aren't independent: the error is over matches.
    place = [np.mean([e["placement"] for e in lives]) for lives, _ in sides]
    return (f"place {np.mean(place):.2f} ± {se(place):.2f}   win {np.mean([e['won'] for e in eps]):.1%}   "
            f"top-3 {np.mean([e['placement'] <= 3 for e in eps]):.0%}   {line}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?", default=CHECKPOINT)
    p.add_argument("matches", nargs="?", type=int, default=200)
    p.add_argument("--vs", help="checkpoint to play 5 v 5 against, instead of the scripted bots")
    p.add_argument("--duel", action="store_true", help="with --vs: fully upgraded final 1v1s instead")
    p.add_argument("--deterministic", action="store_true", help="press keys with p > 0.5, don't sample")
    p.add_argument("--herders", action="store_true", help="all scripted bots are zone herders")
    args = p.parse_args()
    paths = [args.checkpoint] + ([args.vs] if args.vs else [])
    if args.duel and not args.vs:
        p.error("--duel needs --vs")
    jobs = [(7_000_000 + k, paths, args.deterministic, 9 * args.herders, args.duel) for k in range(args.matches)]
    with mp.get_context("spawn").Pool() as pool:
        results = list(pool.imap_unordered(_match, jobs))
    print(f"{args.matches} matches {'final 1v1' if args.duel else '5 v 5' if args.vs else 'vs 9 scripted bots'}")
    for path, sides in zip(paths, zip(*results)):
        print(f"{path}: {describe(sides)}")
