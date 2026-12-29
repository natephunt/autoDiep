"""Imitation transformer checks: ./venv/bin/python -m tests.test_transformer"""

import math
import tempfile

import numpy as np
import torch

from game import settings as s
from game.world import Control, World
from rl.br_env import ACTION_REPEAT, N_EVOLVE, N_TARGETS, N_UPGRADE, OBS_DIM, action_to_control
from rlTransformer import data
from rlTransformer.agent import BUILD, TransformerBots, env_action, next_stat
from rlTransformer.model import ACT_DIM, CONTEXT, ActionTransformer, action_vector
from rlTransformer.train import Demos


def test_action_vector_round_trip():
    angles = np.linspace(-3, 3, N_TARGETS)
    umask = np.zeros(N_UPGRADE + N_EVOLVE)
    for mx in (-1, 0, 1):
        for my in (-1, 0, 1):
            for angle in (-3.0, 0.4, 3.1):
                row = env_action(action_vector(mx, my, True, angle), angles, umask, np.zeros(8))
                c = action_to_control(row, angles, True)
                assert c.move == (mx, my) and c.shoot and c.upgrade is None and c.evolve is None
                assert abs(math.remainder(c.angle - angle, 2 * math.pi)) < 1e-6


def test_model_never_sees_the_future():
    net = ActionTransformer().eval()
    obs, prev = torch.randn(2, CONTEXT, OBS_DIM), torch.randn(2, CONTEXT, ACT_DIM)
    keys, aim = net(obs, prev)
    obs[:, 10:] = 0
    keys2, aim2 = net(obs, prev)
    assert torch.allclose(keys[:, :10], keys2[:, :10], atol=1e-5)
    assert torch.allclose(aim[:, :10], aim2[:, :10], atol=1e-5)
    assert not torch.allclose(keys[:, 10:], keys2[:, 10:], atol=1e-5)


def test_recorded_lives_become_separate_windows():
    world = World(seed=0)
    with tempfile.TemporaryDirectory() as d:
        old, data.DATA_DIR = data.DATA_DIR, d
        try:
            rec = data.Recorder()
            for decisions in (3, 40):
                for _ in range(decisions * ACTION_REPEAT):
                    rec.step(world, world.tanks[0], Control(move=(1, 0), angle=0.0, shoot=True))
                rec.step(world, world.tanks[0], None)       # died
                rec.step(world, world.tanks[0], None)       # still dead: nothing more to save
        finally:
            data.DATA_DIR = old
        demos = Demos(f"{d}/human", "cpu")
    assert len(demos.obs) == 43
    _, prev, act, mask = demos.batch(np.array([0, 3, 40]))
    assert mask.sum(1).tolist() == [3, CONTEXT, 3]          # life end, full window, end of data
    assert prev[0, 0].abs().sum() == 0 and prev[1, 0].abs().sum() == 0      # nothing before a life
    assert torch.equal(prev[1, 1:], act[1, :-1])


def test_auto_build_matches_the_bot():
    world = World(seed=0)
    you = world.tanks[0]
    rec = data.Recorder(auto_build=True)
    you.add_xp(s.xp_for_level(s.MAX_LEVEL))
    for _ in range(60):
        c = Control(move=(1, 0), angle=0.0)
        rec.step(world, you, c)
        world.step([c] + [None] * 9, 1 / 60)
    assert you.cls.name == "Triplet" and you.stat_points == 0
    assert you.stats[5] == you.stats[6] == s.STAT_MAX and you.stats[0] == 0


def test_build_order():
    stats = [0] * 8
    for k, st in enumerate(BUILD):
        assert next_stat(stats) == st
        stats[st] += 1
        if k < 10:
            assert stats[5] - stats[4] in (0, 1) and stats[6] == 0      # damage and penetration together
        if k == 18:
            assert stats == [0, 0, 0, 0, 5, 7, 7, 0]                    # battle royale's last point
    assert next_stat(stats) is None and max(stats) == s.STAT_MAX


def test_bots_drive_the_game():
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save({"model": ActionTransformer().state_dict()}, f.name)
        bots = TransformerBots(f.name)
    world = World(seed=0)
    bots.reset(world, range(10))
    world.tanks[0].add_xp(s.xp_for_level(s.MAX_LEVEL))
    for frame in range(CONTEXT * ACTION_REPEAT + 20):       # past a full context
        if frame == 50:
            world.tanks[3].take_damage(1e9)
        controls = bots.controls(world, 1 / 60)
        assert set(controls) == {t.idx for t in world.tanks if t.alive}
        world.step([controls.get(i) for i in range(10)], 1 / 60)
    assert world.tanks[0].cls.name == "Triplet"
    assert world.tanks[0].stats[5] == world.tanks[0].stats[6] == s.STAT_MAX
    assert 3 not in bots.agent.hist and len(bots.agent.hist[0]) == CONTEXT


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
