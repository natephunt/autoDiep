"""Demonstrations: .npz files with obs (N, OBS_DIM), act (N, ACT_DIM) and
start (N,), which is True on the first decision of each life.

    ./venv/bin/python main.py --record auto               # you play: DATA_DIR/human/
    ./venv/bin/python -m rlTransformer.data [MATCHES]     # the best PPO bot plays: DATA_DIR/teacher/
"""

import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

from rl.br_agent import latest_br_checkpoint
from rl.br_env import ACTION_REPEAT, MOVE_DELTA, BRMatch, build_obs
from rl.br_eval import load
from rl.br_policy import actions_to_array

from .agent import CLASS_PATH, next_stat
from .model import DATA_DIR, action_vector


def save(path, lives):
    """lives: list of (obs list, action list), one per life."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    start = np.concatenate([np.arange(len(o)) == 0 for o, _ in lives])
    np.savez_compressed(path, obs=np.concatenate([o for o, _ in lives]).astype(np.float16),
                        act=np.concatenate([a for _, a in lives]).astype(np.float32), start=start)


class Recorder:
    """Records the human player for game/game.py, one file per life.
    auto_build: the player gets the transformer bot's stats and classes."""

    def __init__(self, auto_build=False):
        self.auto_build = auto_build
        self.frame, self.obs, self.act = 0, [], []

    def step(self, world, tank, control):
        """Call every frame before world.step; control=None while dead."""
        if control is None:
            self.save()
            return
        if self.auto_build:
            if tank.class_path != CLASS_PATH:
                world.set_class_path(tank.idx, CLASS_PATH)
            control.upgrade = next_stat(tank.stats)     # (ignored without a point to spend)
        if self.frame % ACTION_REPEAT == 0:
            angle = tank.angle if control.angle is None else control.angle
            self.obs.append(build_obs(world, tank)[0])
            self.act.append(action_vector(*control.move, control.shoot, angle))
        self.frame += 1

    def save(self):
        if self.obs:
            path = f"{DATA_DIR}/human/{time.time_ns()}.npz"
            save(path, [(self.obs, self.act)])
            print(f"Recorded {len(self.obs)} decisions to {path}")
        self.frame, self.obs, self.act = 0, [], []


def _teacher_match(args):
    seed, path = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = load(path)
    # Alternate self-play with 5 teachers vs 5 scripted bots.
    m = BRMatch(seed, scripted=range(5, 10) if seed % 2 else ())
    lives, current = [], {}
    while True:
        obs, tmask, umask, smask, valid = m.observe()
        a, _, _ = net.act(*(torch.as_tensor(x) for x in (obs, tmask, umask, smask)))
        acts = actions_to_array(a)
        for i in np.flatnonzero(valid):
            mx, my, target, aim, shoot = acts[i, :5]
            o, k = current.setdefault(i, ([], []))
            o.append(obs[i])
            k.append(action_vector(MOVE_DELTA[int(mx)], MOVE_DELTA[int(my)], shoot,
                                   m.angles[i, int(target)] + aim))
        before = m.world.time
        _, dones, _ = m.step(acts)
        lives += [current.pop(i) for i in np.flatnonzero(dones) if i in current]
        if m.world.time < before:       # match over: BRMatch already started the next one
            break
    save(f"{DATA_DIR}/teacher/{seed}.npz", lives)
    return sum(len(o) for o, _ in lives)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    teacher = latest_br_checkpoint()
    if teacher is None:
        raise SystemExit("No trained bot under checkpoints/ to record")
    total = 0
    with mp.get_context("spawn").Pool() as pool:
        for k, size in enumerate(pool.imap_unordered(_teacher_match, [(s, teacher) for s in range(n)]), 1):
            total += size
            if k % 20 == 0 or k == n:
                print(f"{k}/{n} matches, {total} decisions", flush=True)
