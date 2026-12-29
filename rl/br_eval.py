"""Measure a checkpoint properly (the in-training eval is only 20 matches).

    ./venv/bin/python -m rl.br_eval bots CKPT [N]       policy tank vs 9 scripted bots
    ./venv/bin/python -m rl.br_eval h2h NEW OLD [N]     5 NEW vs 5 OLD tanks per match
    AUTODIEP_MODE=ffa ./venv/bin/python -m rl.br_eval ffa CKPT [ROUNDS]       FFA: K/D vs 9 bots
    AUTODIEP_MODE=ffa ./venv/bin/python -m rl.br_eval ffa-h2h NEW OLD [ROUNDS] FFA: 5 v 5 K/D
      (ROUNDS x 10 complete 5-minute worlds, default 2)

`bots` plays N matches (default 200) with the policy in slot 0 and prints
its average placement ± standard error, win rate, level and kills. `h2h`
plays N matches (default 100) of 5 vs 5; equal strength = both 5.5.
Seeds are fixed, so two checkpoints are compared on the same matches.
Actions are sampled (like the game's default bots); classes are random.
Pre-classes checkpoints need AUTODIEP_NO_CLASSES=1.
"""

import sys

import numpy as np
import torch

from game.settings import FFA

from .br_env import VecBR
from .br_policy import actions_to_array, policy_from_state_dict


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = policy_from_state_dict(ck["model"])
    net.evolve_eps = ck.get("play_evolve_eps", 1.0)   # random classes unless the run learned to pick
    net.class_path = ck.get("class_path")              # class specialists: the path they play
    return net


def paths_for(net_for_slot):
    """{slot: class path} for the slots whose checkpoint plays a fixed path."""
    return {sl: net_for_slot(sl).class_path for sl in range(10) if net_for_slot(sl).class_path}


def play(net_for_slot, env, n_eps):
    """Run until n_eps policy episodes finish. net_for_slot(slot) -> net."""
    groups = {}
    for row in range(env.n):
        net = net_for_slot(row % 10)
        groups.setdefault(id(net), (net, []))[1].append(row)
    out = []
    obs = env.observe()
    while len(out) < n_eps:
        acts = np.zeros((env.n, 7), np.float32)
        for net, rows in groups.values():
            ix = torch.as_tensor(rows)
            a, _, _ = net.act(*(torch.as_tensor(x)[ix] for x in obs[:4]))
            acts[rows] = actions_to_array(a)
        _, _, eps = env.step(acts)
        out += [e for e in eps if not e["scripted"]]
        obs = env.observe()
    return out


def se(x):
    return float(np.std(x) / np.sqrt(len(x)))


def vs_bots(path, n=200, workers=10, seed=7_000_000):
    """seed: 7_000_000 is the standard set every chunk is scored on; use a
    different one to re-check a result on matches it wasn't picked on."""
    net = load(path)
    env = VecBR(workers, 1, seed=seed, scripted=range(1, 10))
    try:
        eps = play(lambda sl: net, env, n)[:n]
    finally:
        env.close()
    p = [e["placement"] for e in eps]
    return {"place": float(np.mean(p)), "place_se": se(p),
            "win": float(np.mean([e["won"] for e in eps])),
            "top3": float(np.mean([e["placement"] <= 3 for e in eps])),
            "level": float(np.mean([e["level"] for e in eps])),
            "kills": float(np.mean([e["kills"] for e in eps])), "n": n}


def head_to_head(new_path, old_path, n=100, workers=10):
    new, old = load(new_path), load(old_path)
    env = VecBR(workers, 2, seed=8_000_000)
    try:
        eps = play(lambda sl: new if sl < 5 else old, env, n * 10)
    finally:
        env.close()
    pn = [e["placement"] for e in eps if e["slot"] < 5]
    po = [e["placement"] for e in eps if e["slot"] >= 5]
    return {"new_place": float(np.mean(pn)), "old_place": float(np.mean(po)), "se": se(pn),
            "new_wins": sum(e["won"] for e in eps if e["slot"] < 5),
            "old_wins": sum(e["won"] for e in eps if e["slot"] >= 5), "matches": len(eps) // 10}


# ----- free-for-all (AUTODIEP_MODE=ffa): no placement, so K/D -----

def _kd(eps):
    k, d = sum(e["kills"] for e in eps), sum(e["died"] for e in eps)
    return k / max(1, d)


def _ffa_play(net_for_slot, env, rounds):
    """Play `rounds` complete FFA worlds in every env slot and return every
    life that started and ended in them. Counting only finished lives would
    skew K/D low if we stopped mid-world (long lives with many kills would
    still be running), so we stop exactly at a world end. All worlds start
    together and last FFA_MATCH_TIME, so they all end on the same step; that
    step is the one where lives end without dying."""
    groups = {}
    for row in range(env.n):
        net = net_for_slot(row % 10)
        groups.setdefault(id(net), (net, []))[1].append(row)
    out, ends = [], 0
    obs = env.observe()
    while ends < rounds:
        acts = np.zeros((env.n, 7), np.float32)
        for net, rows in groups.values():
            ix = torch.as_tensor(rows)
            a, _, _ = net.act(*(torch.as_tensor(x)[ix] for x in obs[:4]))
            acts[rows] = actions_to_array(a)
        _, _, eps = env.step(acts)
        out += eps
        ends += any(not e["died"] for e in eps)
        obs = env.observe()
    return out


def ffa_vs_bots(path, rounds=2, workers=10, seed=7_000_000):
    """One policy tank among 9 scripted bots, `rounds` x `workers` complete
    FFA worlds. (Scripted bots are much weaker in FFA - use the head-to-head
    to measure progress.)"""
    net = load(path)
    env = VecBR(workers, 1, seed=seed, scripted=range(1, 10))
    try:
        eps = _ffa_play(lambda sl: net, env, rounds)
    finally:
        env.close()
    mine = [e for e in eps if not e["scripted"]]
    bots = [e for e in eps if e["scripted"]]
    kills = [e["kills"] for e in mine]
    return {"kd": _kd(mine), "bots_kd": _kd(bots), "kills_per_life": float(np.mean(kills)),
            "kills_se": se(kills), "level": float(np.mean([e["level"] for e in mine])),
            "life": float(np.mean([e["length"] for e in mine])), "lives": len(mine)}


def ffa_vs_pool(new_path, pool_paths, rounds=2, workers=10, seed=8_500_000):
    """5 NEW tanks vs 5 tanks drawn from a pool of other checkpoints (slot
    5 + k plays pool[k % len(pool)]), `rounds` x `workers` complete FFA
    worlds. FFA strength isn't transitive (A beats B beats C beats A
    happens), so a mixed lobby is a steadier yardstick than one rival.
    ratio = NEW K/D / pool K/D; per_opp = NEW K/D vs each pool member's K/D."""
    new = load(new_path)
    pool = [load(p) for p in pool_paths]
    pick = lambda sl: new if sl < 5 else pool[(sl - 5) % len(pool)]
    env = VecBR(workers, 1, seed=seed, class_paths=paths_for(pick))
    try:
        eps = _ffa_play(pick, env, rounds)
    finally:
        env.close()
    n = [e for e in eps if e["slot"] < 5]
    o = [e for e in eps if e["slot"] >= 5]
    per = {p: _kd([e for e in o if (e["slot"] - 5) % len(pool) == k])
           for k, p in enumerate(pool_paths)}
    return {"new_kd": _kd(n), "pool_kd": _kd(o), "ratio": _kd(n) / max(1e-6, _kd(o)),
            "new_wall": float(np.mean([e["wall"] for e in n])),
            "new_level": float(np.mean([e["level"] for e in n])),
            "per_opp": {p: _kd(n) / max(1e-6, v) for p, v in per.items()}, "lives": len(eps)}


def ffa_head_to_head(new_path, old_path, rounds=2, workers=10, seed=8_000_000):
    """5 NEW vs 5 OLD tanks per world, `rounds` x `workers` complete FFA
    worlds; each side's K/D. ratio = NEW K/D / OLD K/D (1.0 = equal)."""
    new, old = load(new_path), load(old_path)
    pick = lambda sl: new if sl < 5 else old
    env = VecBR(workers, 1, seed=seed, class_paths=paths_for(pick))
    try:
        eps = _ffa_play(pick, env, rounds)
    finally:
        env.close()
    n = [e for e in eps if e["slot"] < 5]
    o = [e for e in eps if e["slot"] >= 5]
    return {"new_kd": _kd(n), "old_kd": _kd(o), "ratio": _kd(n) / max(1e-6, _kd(o)),
            "new_level": float(np.mean([e["level"] for e in n])),
            "new_kills_per_life": float(np.mean([e["kills"] for e in n])),
            "new_deaths": sum(e["died"] for e in n), "old_deaths": sum(e["died"] for e in o),
            "lives": len(eps)}


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if len(sys.argv) < 3 or sys.argv[1] not in ("bots", "h2h", "ffa", "ffa-h2h"):
        raise SystemExit(__doc__)
    if sys.argv[1] in ("ffa", "ffa-h2h") and not FFA:
        raise SystemExit("FFA evaluation: run with AUTODIEP_MODE=ffa")
    if sys.argv[1] == "ffa":
        r = ffa_vs_bots(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
        print(f"FFA vs 9 bots: K/D {r['kd']:.2f} (bots {r['bots_kd']:.2f})   kills/life "
              f"{r['kills_per_life']:.2f} ± {r['kills_se']:.2f}   level {r['level']:.1f}   "
              f"life {r['life']:.0f}s   ({r['lives']} lives)")
    elif sys.argv[1] == "ffa-h2h":
        r = ffa_head_to_head(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
        print(f"FFA head-to-head: NEW K/D {r['new_kd']:.2f}, OLD K/D {r['old_kd']:.2f}  ({r['lives']} lives)")
    elif sys.argv[1] == "bots":
        r = vs_bots(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200)
        print(f"vs 9 bots: place {r['place']:.2f} ± {r['place_se']:.2f}   win {r['win']:.1%}   "
              f"top-3 {r['top3']:.0%}   level {r['level']:.1f}   kills {r['kills']:.2f}   (n={r['n']})")
    else:
        r = head_to_head(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 100)
        print(f"head-to-head, {r['matches']} matches: NEW place {r['new_place']:.2f}, "
              f"OLD place {r['old_place']:.2f} (± {r['se']:.2f}; equal = 5.5 each)   "
              f"wins NEW {r['new_wins']} / OLD {r['old_wins']}")
