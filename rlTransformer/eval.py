"""One transformer tank vs 9 scripted bots, like `rl.br_eval bots`.

    ./venv/bin/python -m rlTransformer.eval [CHECKPOINT] [MATCHES] [--deterministic]
"""

import argparse
import multiprocessing as mp

import numpy as np
import torch

from game.settings import FFA
from rl.br_env import BRMatch
from rl.br_eval import se

from .agent import CLASS_PATH, TransformerAgent
from .model import CHECKPOINT


def _match(args):
    seed, path, deterministic = args
    torch.set_num_threads(1)
    agent = TransformerAgent(path, deterministic)
    agent.rng = np.random.default_rng(seed)
    m = BRMatch(seed, scripted=range(1, 10), class_paths={0: CLASS_PATH})
    out = []
    while True:
        obs, _, umask, _, valid = m.observe()
        ids = np.flatnonzero(valid)
        acts = np.zeros((len(valid), 7), np.float32)
        if len(ids):
            acts[ids] = agent.act(ids, obs[ids], m.angles[ids], umask[ids])
        before = m.world.time
        _, _, episodes = m.step(acts)
        out += [e for e in episodes if not e["scripted"]]
        if m.world.time < before:       # match over
            return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?", default=CHECKPOINT)
    p.add_argument("matches", nargs="?", type=int, default=200)
    p.add_argument("--deterministic", action="store_true", help="press keys with p > 0.5, don't sample")
    args = p.parse_args()
    jobs = [(7_000_000 + k, args.checkpoint, args.deterministic) for k in range(args.matches)]
    with mp.get_context("spawn").Pool() as pool:
        eps = [e for match in pool.imap_unordered(_match, jobs) for e in match]
    kills = [e["kills"] for e in eps]
    line = f"kills/life {np.mean(kills):.2f} ± {se(kills):.2f}   level {np.mean([e['level'] for e in eps]):.1f}"
    if FFA:
        line += f"   K/D {sum(kills) / max(1, sum(e['died'] for e in eps)):.2f}"
    else:
        place = [e["placement"] for e in eps]
        line += (f"   place {np.mean(place):.2f} ± {se(place):.2f}   win {np.mean([e['won'] for e in eps]):.1%}"
                 f"   top-3 {np.mean(np.array(place) <= 3):.0%}")
    print(f"vs 9 bots: {line}   ({len(eps)} lives)")
