"""Imitation transformer checks: ./venv/bin/python -m tests.test_transformer"""

import math
import os
import tempfile

import numpy as np
import torch

from game import settings as s
from game.world import Control, World
from rl.br_env import ACTION_REPEAT, N_EVOLVE, N_TARGETS, N_UPGRADE, OBS_DIM, action_to_control, build_obs
from rlTransformer import data
from rlTransformer.agent import BUILD, TransformerBots, env_action, next_stat
from rlTransformer.model import ACT_DIM, CONTEXT, ActionTransformer, BlendedNet, action_vector
from rlTransformer.train import Demos


def test_action_vector_round_trip():
    angles = np.linspace(-3, 3, N_TARGETS)
    umask = np.zeros(N_UPGRADE + N_EVOLVE)
    for mx in (-1, 0, 1):
        for my in (-1, 0, 1):
            for angle in (-3.0, 0.4, 3.1):
                row = env_action(action_vector(mx, my, True, angle), angles, umask, np.zeros(OBS_DIM))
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


def test_blend_takes_only_movement_from_the_human():
    base, legs = ActionTransformer().eval(), ActionTransformer().eval()
    x = torch.randn(1, 5, OBS_DIM), torch.randn(1, 5, ACT_DIM)
    (kb, ab), (kl, _) = base(*x), legs(*x)
    k, a = BlendedNet(base, legs, 1.0)(*x)
    assert torch.equal(a, ab) and torch.equal(k[..., 4:], kb[..., 4:]) and torch.allclose(k[..., :4], kl[..., :4])
    assert torch.allclose(BlendedNet(base, legs, 0.0)(*x)[0], kb)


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


def test_zone_guard_overrides_only_at_the_edge():
    from game.world import pygame
    world = World(seed=0)
    me = world.tanks[0]
    world.time = s.ZONE_SHRINK_END
    umask = np.zeros(N_UPGRADE + N_EVOLVE)
    out = action_vector(1, 0, True, 0.0)            # wants to go right
    for offset, moves in ((-50, (1, 0)), (world.zone_radius - 60, (-1, 0)), (world.zone_radius + 300, (-1, 0))):
        me.pos = world.zone_center + pygame.Vector2(offset, 0)
        row = env_action(out, np.zeros(N_TARGETS), umask, build_obs(world, me)[0])
        assert action_to_control(row, np.zeros(N_TARGETS), True).move == (moves if not s.FFA else (1, 0))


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


def test_rl_windows_train_every_decision_once():
    from rlTransformer.rl import WARM, windows
    rng = np.random.default_rng(0)
    T, n = WARM + 128, 100
    alive, start = np.zeros((T, n), int), np.zeros((T, n), int)
    for r in range(n):
        t, started_before = 0, rng.random() < 0.5
        while t < T:
            length = rng.integers(1, 90)
            alive[t:t + length, r] = 1
            start[t, r] = t > 0 or not started_before
            t += length + rng.integers(0, 2) * rng.integers(0, 20)
    life, count = np.cumsum(start, 0), np.zeros((T, n), int)
    for a, r, mask in zip(*windows(alive, start)):
        for t in a + np.flatnonzero(mask):
            count[t, r] += 1
            assert life[t, r] == life[a, r] and alive[a:t + 1, r].all()     # never across lives
            assert t - a >= WARM or start[a, r]                             # enough context
    assert (count[WARM:] == alive[WARM:]).all() and count[:WARM].sum() == 0


def test_training_sees_the_windows_that_were_played():
    from rlTransformer.aggro import played_windows
    from rlTransformer.model import TargetNet
    from rlTransformer.rl import History
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = TargetNet(d_model=16, layers=1, heads=2, context=12, keep=4).eval()
    torch.nn.init.normal_(net.head.weight, std=0.3)
    T, n, before = 100, 6, 12
    hist = History(n, "cpu", 12, 4)
    obs, prev = torch.randn(T, n, OBS_DIM), torch.randn(T, n, ACT_DIM)
    alive = rng.random((T, n)) > 0.05
    at, played = np.zeros((T, n)), torch.zeros(T, n, 9)
    with torch.no_grad():
        for t in range(T):
            at[t] = k = hist.push(obs[t], prev[t], torch.as_tensor(alive[t]))
            played[t] = net(*hist.x.split((OBS_DIM, ACT_DIM), -1))["move"][torch.arange(n), k]
        first, row, mask = played_windows(at, alive, before, 12)
        ix = np.minimum(first[:, None] + np.arange(12), T - 1)
        again = net(obs[ix, row[:, None]], prev[ix, row[:, None]])["move"]
    assert mask.sum() == alive[before:].sum() and (first >= 0).all()
    assert torch.allclose(again[mask], played[ix, row[:, None]][mask], atol=1e-5)


def test_opponents_play_like_the_game_bot():
    from rlTransformer.aggro import Opponent
    from rlTransformer.agent import TransformerAgent
    from rlTransformer.model import TargetNet
    torch.manual_seed(0)
    net = TargetNet(d_model=16, layers=1, heads=2, context=6, keep=3).eval()
    torch.nn.init.normal_(net.head.weight, std=0.3)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "net.pt")
        torch.save({"target_net": net.state_dict(), "config": net.config}, path)
        opponent, agent = Opponent(path, np.arange(3), "cpu"), TransformerAgent(path)
    vectors = lambda: np.stack([agent.prev[i] for i in ids])
    with torch.no_grad():
        for t in range(25):
            obs = np.random.default_rng(t).normal(size=(3, OBS_DIM)).astype(np.float32)
            alive = np.array([True, t % 9 != 8, True])
            ids = np.flatnonzero(alive)
            for bot in (opponent, agent):        # least random, so both must pick the same
                bot.net.sample = lambda out, *a, **k: TargetNet.sample(out, deterministic=True)
            a = opponent.act(obs, alive)[ids]
            agent.act(ids, obs[ids], np.zeros((len(ids), 5)), np.zeros((len(ids), 9)))
            assert np.allclose(a, vectors(), atol=1e-4), t


def test_duel_is_a_fully_upgraded_final():
    from rlTransformer.agent import CLASS_PATH, stage_duel
    if s.FFA:
        return
    for seed in range(40):
        w = World(seed=seed)
        stage_duel(w, 2, 7)
        a, b = w.alive_tanks()
        assert (a.idx, b.idx) == (2, 7)
        assert sorted(p for p in w.placement if p) == list(range(3, 11))
        for t in (a, b):
            assert t.level == s.MAX_LEVEL and t.cls.name == CLASS_PATH[-1]
            assert t.stat_points == 0 and sum(t.stats) == s.MAX_LEVEL - 1
            assert t.hp == t.max_hp and t.pos.distance_to(w.zone_center) < w.zone_radius
        b.take_damage(1e9)
        w.step([None] * 10, 1 / 60)
        assert w.done and w.placement[2] == 1 and w.placement[7] == 2


def test_closing_net_hands_over_for_the_final():
    from rlTransformer.agent import stage_duel
    from rlTransformer.model import ClosingNet, TargetNet
    if s.FFA:
        return
    torch.manual_seed(0)
    base, closer = (TargetNet(d_model=16, layers=1, heads=2).eval() for _ in range(2))
    for net in (base, closer):
        torch.nn.init.normal_(net.head.weight, std=0.3)
    both = ClosingNet(base, closer, 2)
    w = World(seed=0)
    full = build_obs(w, w.tanks[2])[0]
    stage_duel(w, 2, 7)
    obs, prev = torch.as_tensor(np.stack([full, build_obs(w, w.tanks[2])[0]]))[None], torch.zeros(1, 2, ACT_DIM)
    out, a, b = both(obs, prev), base(obs, prev), closer(obs, prev)
    for k in out:
        assert torch.equal(out[k][0, 0], a[k][0, 0]) and torch.equal(out[k][0, 1], b[k][0, 1]), k


def test_health_only_matters_below_half():
    from types import SimpleNamespace
    from rl import br_env
    phi = lambda hp: br_env.health_potential(SimpleNamespace(alive=True, hp=hp, max_hp=100))
    old = br_env.HEALTH_C, br_env.HEALTH_FULL
    try:
        br_env.HEALTH_C, br_env.HEALTH_FULL = 4.0, 1.0
        assert abs(phi(25) - 2.0) < 1e-9 and phi(100) == 4.0        # the PPO bots' curve is unchanged
        br_env.HEALTH_C, br_env.HEALTH_FULL = 2.0, 0.5
        assert phi(100) == phi(50) == 2.0 and phi(25) < 2.0 and phi(0) == 0.0
    finally:
        br_env.HEALTH_C, br_env.HEALTH_FULL = old


def test_target_net_samples_match_their_probabilities():
    from rlTransformer.model import TargetNet
    torch.manual_seed(0)
    net = TargetNet().eval()
    torch.nn.init.normal_(net.head.weight, std=0.3)
    world = World(seed=0)
    obs = torch.as_tensor(np.stack([build_obs(world, t)[0] for t in world.tanks]))[None]
    out = net(obs, torch.zeros(1, 10, ACT_DIM))
    assert out["pick"][0, 0].exp().sum() > 0.999
    one = {k: v[0, 0] for k, v in out.items()}
    many = {k: v.expand(20000, *v.shape) for k, v in one.items()}
    acts = net.sample(many)
    keys, aim = net.log_prob(many, acts)
    # Share of samples doing exactly this move + trigger = its probability.
    same = (acts[:, :5] == acts[0, :5]).all(-1).float().mean()
    assert abs(same - keys[0].exp()) < 0.02
    # The aim density integrates to 1 over the circle.
    angle = torch.linspace(-math.pi, math.pi, 20001)[:-1]
    grid = torch.cat([acts[:, :5], angle.cos()[:, None], angle.sin()[:, None]], -1)
    assert abs(net.log_prob(many, grid)[1].exp().mean() * 2 * math.pi - 1) < 0.01


def test_mirrored_state_is_the_mirrored_world():
    from rlTransformer.aggro import mirror_signs
    signs, flips = mirror_signs(), ((-1, 1), (1, -1))
    for sign, (fx, fy) in zip(signs, flips):
        world = World(seed=3)
        me, foe = world.tanks[:2]
        foe.pos.update(me.pos.x + 100, me.pos.y + 50)
        me.velocity.update(30, -20)
        foe.velocity.update(-60, 15)
        before = build_obs(world, me)[0]
        size = world.size
        things = [t.pos for t in world.tanks] + [sh.pos for sh in world.shapes] + [world.zone_center]
        for pos in things:
            pos.update(pos.x if fx > 0 else size - pos.x, pos.y if fy > 0 else size - pos.y)
        for t in world.tanks:
            t.velocity.update(t.velocity.x * fx, t.velocity.y * fy)
        after = build_obs(world, me)[0]
        assert before[25 + 20 + 6] == 1 and np.allclose(after, before * sign.numpy(), atol=1e-4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
