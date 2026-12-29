"""Checks for the class tree and for warm-starting nets across class additions.
Run: AUTODIEP_MODE=ffa ./venv/bin/python -m tests.test_classes"""

import math
import os

import numpy as np
import pygame
import torch

from game import settings as s
from game.entities import Tank
from game.tanks import CLASS_NAMES, TANKS, TIER_LEVELS
from game.world import Control, World
from rl.br_env import LAYOUT, N_EVOLVE, N_TARGETS, N_UPGRADE, Layout, build_obs
from rl.br_policy import BRPolicy, policy_from_state_dict
from rl.br_warmstart import adapt, layout_of

OLD5 = ["Basic", "Twin", "Sniper", "Machine Gun", "Flank Guard"]


def test_tree():
    assert CLASS_NAMES[:5] == OLD5, "new classes must be appended (class ids are inputs)"
    for name, t in TANKS.items():
        for u in t.upgrades:
            assert u in TANKS and TANKS[u].tier > t.tier, (name, u)
    reach = {"Basic"}
    for _ in range(4):
        reach |= {u for n in reach for u in TANKS[n].upgrades}
    assert reach == set(TANKS), set(TANKS) - reach


def test_every_class_fires():
    for name, t in TANKS.items():
        if not t.barrels:
            continue
        tank = Tank(pygame.Vector2(500, 500), (0, 0, 0), (0, 0, 0), (0, 0, 0))
        tank.set_class(name)
        shots = []
        for _ in range(int(10 * s.FPS)):
            shots += tank.fire(True, 1 / s.FPS)
        # every barrel fires within 10 s
        assert len(shots) >= len(t.barrels), (name, len(shots))


def test_evolve_levels():
    tank = Tank(pygame.Vector2(500, 500), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    while tank.level < TIER_LEVELS[3]:
        tank.add_xp(50)
    assert set(tank.class_options()) == set(TANKS["Basic"].upgrades)
    assert tank.evolve("Twin") and tank.cls.name == "Twin"
    assert set(tank.class_options()) == set(TANKS["Twin"].upgrades)
    assert not tank.evolve("Destroyer")       # not on Twin's branch
    assert tank.evolve("Triple Shot") and tank.class_options() == []


def test_world_runs_with_tier3():
    w = World(seed=3)
    for i, t in enumerate(w.tanks):
        while t.level < TIER_LEVELS[3]:
            t.add_xp(50)
        t.set_class(CLASS_NAMES[5 + i % (len(CLASS_NAMES) - 5)])
    w.tanks[0].set_class("Smasher")
    for _ in range(300):
        ctl = [Control(move=(1, 0), angle=0.3 * i, shoot=True) for i in range(len(w.tanks))]
        w.step(ctl, 1 / s.FPS)
    for t in w.tanks:   # every class, including gunless Smasher, gives finite inputs
        obs = build_obs(w, t)[0]
        assert obs.shape == (LAYOUT.dim,) and np.isfinite(obs).all(), t.cls.name


def test_smasher():
    tank = Tank(pygame.Vector2(500, 500), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    while tank.level < TIER_LEVELS[3]:
        tank.add_xp(50)
    assert "Smasher" in tank.class_options()
    assert tank.evolve("Smasher")
    assert tank.fire(True, 1.0) == [] and not tank.can_shoot()
    tank.stat_points = 40
    for st in range(8):
        while tank.upgrade(st):
            pass
    assert tank.stats == [10, 10, 10, 0, 0, 0, 0, 10], tank.stats


def test_traps_stop():
    tank = Tank(pygame.Vector2(1000, 1000), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    tank.set_class("Trapper")
    traps = []
    for _ in range(int(3 * s.FPS)):
        traps += tank.fire(True, 1 / s.FPS)
    trap = traps[0]
    assert trap.trap
    for _ in range(int(2 * s.FPS)):
        trap.update(1 / s.FPS)
    assert trap.alive and trap.velocity.length() < 5, trap.velocity.length()
    for _ in range(int(20 * s.FPS)):       # diep: traps last 24 s (lifeLength 8)
        trap.update(1 / s.FPS)
    assert trap.alive
    for _ in range(int(3 * s.FPS)):
        trap.update(1 / s.FPS)
    assert not trap.alive


def test_drones():
    w = World(seed=5)
    me, foe = w.tanks[0], w.tanks[1]
    me.pos, foe.pos = pygame.Vector2(1000, 1000), pygame.Vector2(2500, 1000)
    me.set_class("Overseer")
    me.stats[6] = 7
    w.shapes = []                                            # nothing else for the drone AI
    for t in w.tanks[2:]:
        t.alive = False
    w.respawn_at = [1e9] * w.n_tanks
    ctl = [Control(angle=0.0, shoot=False)] + [Control() for _ in w.tanks[1:]]
    for _ in range(int(60 * s.FPS)):
        foe.pos = pygame.Vector2(2500, 1000); foe.hp = foe.max_hp   # (keep the target put)
        w.step(ctl, 1 / s.FPS)
    drones = [b for b in w.bullets if b.owner is me]
    assert len(drones) == 8, len(drones)                     # 4 per spawner
    assert sorted(d.barrel for d in drones) == [0] * 4 + [1] * 4
    assert all(d.pos.distance_to(me.pos) < 6 * me.radius for d in drones)   # nothing in range: circling
    foe.hp = foe.max_hp
    for _ in range(int(3 * s.FPS)):                          # foe within 900 diep units: the AI goes for it
        foe.pos = pygame.Vector2(1350, 1000)
        w.step(ctl, 1 / s.FPS)
    assert foe.hp < foe.max_hp, "idle drones should attack a tank in range"
    for _ in range(int(30 * s.FPS)):                          # (let the spawners refill)
        foe.pos = pygame.Vector2(2500, 1000); foe.hp = foe.max_hp
        w.step(ctl, 1 / s.FPS)
    foe.pos = pygame.Vector2(1600, 1000)                     # out of AI range; aim at it instead
    ctl[0] = Control(angle=0.0, shoot=True)                  # aim at foe: drones attack it
    for _ in range(int(8 * s.FPS)):
        foe.pos = pygame.Vector2(1600, 1000)
        w.step(ctl, 1 / s.FPS)
    assert w.taken[1] > 0 or foe.hp < foe.max_hp
    near = [d for d in w.bullets if d.owner is me and d.pos.distance_to(foe.pos) < 200]
    alive = [d for d in w.bullets if d.owner is me]
    print("  drones alive", len(alive), "near foe", len(near), "foe hp", round(foe.hp), "/", round(foe.max_hp),
          [round(d.pos.distance_to(foe.pos)) for d in alive])
    # (drones die on the foe's body and respawn at the tank, so where they are varies; damage is the check)
    me.hp = 0; me.alive = False                              # owner dies: drones go
    w.step(ctl, 1 / s.FPS)
    w.step(ctl, 1 / s.FPS)
    assert not [d for d in w.bullets if d.owner is me]


def test_old_nets_act_the_same():
    """A net trained with 5 classes, grown to the current class list, gives
    exactly the same outputs on observations that only use old classes."""
    old = Layout(True, 5)
    assert layout_of(old.dim).n_classes == 5
    torch.manual_seed(0)
    net5 = BRPolicy(obs_dim=old.dim)
    for p in net5.parameters():
        p.data.normal_(0, 0.1)
    # evolve head is sized by the current N_EVOLVE; cut to 6 outputs (5 classes + stay)
    sd5 = net5.state_dict()
    sd5["evolve.weight"], sd5["evolve.bias"] = sd5["evolve.weight"][:6], sd5["evolve.bias"][:6]
    big = policy_from_state_dict(dict(sd5))
    assert big.trunk[0].weight.shape[1] == LAYOUT.dim
    # an observation in the old layout and the same one in the new layout
    x_old = torch.randn(32, old.dim)
    x_new = torch.zeros(32, LAYOUT.dim)
    for (na, a, n), (nb, b, m) in zip(old.class_blocks(), LAYOUT.class_blocks()):
        x_new[:, b:b + n] = x_old[:, a:a + n]
    with torch.no_grad():
        z_old = net5.trunk(x_old)
        z_new = big.trunk(x_new)
        assert torch.allclose(z_old, z_new, atol=1e-5)
        assert torch.allclose(net5.value(net5.value_trunk(x_old)), big.value(big.value_trunk(x_new)),
                              atol=1e-5)
        e_old = z_old @ sd5["evolve.weight"].T + sd5["evolve.bias"]
        e_new = big.evolve(z_new)
        assert torch.allclose(e_old, e_new[:, :6], atol=1e-5)


def test_real_checkpoints_load():
    for p in ("checkpoints/best_ffa.pt", "checkpoints/best.pt"):
        if os.path.isfile(p):
            sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
            net = policy_from_state_dict(sd)
            assert net.trunk[0].weight.shape[1] == LAYOUT.dim, p



def test_diep_leveling():
    assert s.FFA, "run with AUTODIEP_MODE=ffa"
    assert s.MAX_LEVEL == 45 and TIER_LEVELS == {2: 15, 3: 30, 4: 45}
    assert round(s.xp_for_level(45)) == 23537 and round(s.xp_for_level(15)) == 788
    tank = Tank(pygame.Vector2(500, 500), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    tank.add_xp(s.xp_for_level(45))
    assert tank.level == 45 and tank.stat_points == 33


def test_tier4():
    for path in (("Twin", "Triple Shot", "Triplet"), ("Sniper", "Assassin", "Ranger"),
                 ("Sniper", "Hunter", "Streamliner"), ("Machine Gun", "Destroyer", "Annihilator")):
        tank = Tank(pygame.Vector2(500, 500), (0, 0, 0), (0, 0, 0), (0, 0, 0))
        tank.add_xp(s.xp_for_level(44))
        assert tank.evolve(path[0]) and tank.evolve(path[1])
        assert not tank.evolve(path[2])            # tier 4 needs level 45
        tank.add_xp(s.xp_for_level(45) - s.xp_for_level(44))
        assert tank.evolve(path[2]) and tank.cls.tier == 4
    triplet = TANKS["Triplet"]
    assert all(b.angle == 0 for b in triplet.barrels) and len(triplet.barrels) == 3


def test_class_path():
    path = ("Twin", "Triple Shot", "Triplet")
    w = World(seed=5)
    w.set_class_path(0, path)
    t = w.tanks[0]
    t.add_xp(s.xp_for_level(30))
    w.step([Control(evolve="Sniper")] + [None] * (w.n_tanks - 1), 1 / s.FPS)
    assert t.cls.name == "Triple Shot", t.cls.name       # its own pick is ignored
    um = build_obs(w, t)[3]
    assert um[N_UPGRADE] == 1 and um[N_UPGRADE + 1:].sum() == 0   # evolve head: only "stay"
    t.add_xp(s.xp_for_level(45))
    w.step([Control()] + [None] * (w.n_tanks - 1), 1 / s.FPS)
    assert t.cls.name == "Triplet"
    t.take_damage(1e9)                                   # respawn keeps the path
    for _ in range(int((s.FFA_RESPAWN_DELAY + 1) * s.FPS)):
        w.step([None] * w.n_tanks, 1 / s.FPS)
    # respawns at diep's level 22 (from 45): straight back to Twin on its path
    assert t.alive and t.class_path == path and t.level == 22 and t.cls.name == "Twin"
    assert w.tanks[1].class_path is None


def test_wall_closeness():
    from rl.br_env import wall_closeness
    w = World(seed=1)
    t = w.tanks[0]
    t.pos = pygame.Vector2(t.radius, w.size / 2)
    assert wall_closeness(w, t) == 1.0
    t.pos = pygame.Vector2(w.size / 2, w.size / 2)
    assert wall_closeness(w, t) == 0.0


def test_diep_kill_xp_and_respawn_level():
    from game.world import respawn_level
    assert [respawn_level(l) for l in (1, 2, 15, 30, 45)] == [1, 1, 12, 17, 22]
    w = World(seed=2)
    a, b = w.tanks[0], w.tanks[1]
    b.add_xp(s.xp_for_level(30))
    b.last_attacker = a
    b.take_damage(1e9)
    w.step([None] * w.n_tanks, 1 / s.FPS)
    assert a.xp >= s.xp_for_level(30) and a.level >= 30      # killer gets the victim's level score
    for _ in range(int((s.FFA_RESPAWN_DELAY + 1) * s.FPS)):
        w.step([None] * w.n_tanks, 1 / s.FPS)
    assert b.alive and b.level == 17 and b.cls.name == "Basic"

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
