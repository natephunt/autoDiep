"""Film the stages of the project that today's game can't run by itself.

    ./venv/bin/python -m legacy.film list
    ./venv/bin/python -m legacy.film september out.mp4                    # stage 1: the first 1v1 bots, original code
    ./venv/bin/python -m legacy.film september out.mp4 --vs scripted --run 2026-09-23_14-29-34
    ./venv/bin/python -m legacy.film simulate run4 --seed 3               # bots only -> a replay for video.clips render
    ./venv/bin/python -m legacy.film play first-transformer               # you play -> replays too
    ./venv/bin/python -m legacy.film match 4 out.mp4 --camera duel --start 97    # the Dec 29 matches, from position logs

Replays go to video/replays; turn them into clips with `video.clips info` and `video.clips render`.
"""

import argparse
import glob
import math
import os
import random
import sys

from video import clips

CONVERTED = "legacy/converted"
TIER2 = ("Twin", "Sniper", "Machine Gun", "Flank Guard")    # all the classes there were on Nov 23-25
# name: (checkpoint, share of random class picks, classes on offer, what it shows)
OLD_POLICIES = {
    "run4": ("br_2026-11-23_15-40-42/latest.pt", 0.0, TIER2,
             "stage 4: first bots with classes; they pick their own, nearly always Flank Guard"),
    "run5": ("br_2026-11-23_17-54-45/latest.pt", 1.0, TIER2[:3],
             "stage 4: 'they seem worse than before'; random classes, and a bug kept Flank Guard out"),
    "per-class": ("br_perclass2/latest.pt", 1.0, TIER2, "stage 4: a separate network per class; never beat its start"),
}
TRANSFORMERS = {    # as they played when they were made: no zone rule, full randomness
    "first-transformer": ("transformer_br.pt", "stage 6: copies the PPO bot"),
    "your-movement": ("transformer_me.pt", "stage 6: + the player's movement"),
    "first-rl": ("transformer_rl.pt", "stage 7: + reinforcement learning; can be pushed out of the zone"),
    "first-aggro": ("transformer_aggro.pt", "stage 8: the first aggressive bot"),
}
SEPTEMBER = "2026-09-23_21-55-14"
MATCHES = "rlTransformer/data/match_logs/*.npz"


# ---------- stage 1 ----------

def september_net(path):
    import torch
    from .september.network import ActorCritic
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net, sd = ActorCritic(ck["obs_dim"]), dict(ck["model"])
    if "aim_log_std" in sd:         # all but the last run: stored directly, before the tanh squashing
        frac = (sd.pop("aim_log_std") - net.aim_log_std_min) / (net.aim_log_std_max - net.aim_log_std_min)
        sd["aim_log_std_raw"] = torch.atanh((frac * 2 - 1).clamp(-0.999, 0.999))
    net.load_state_dict(sd)

    def act(obs, greedy):
        # The very first run didn't see its own position yet (the last 2 inputs).
        with torch.no_grad():
            a = net.act(torch.as_tensor(obs[None, :ck["obs_dim"]]), deterministic=greedy)[0]
        return {"move_x": int(a["move_x"][0]), "move_y": int(a["move_y"][0]),
                "aim": a["aim"][0].numpy(), "shoot": bool(a["shoot"][0])}
    return act


def september_fights(run, vs, seed, greedy=True):
    """Yields (env, its two tanks, result) every 1/60 s, fight after fight. result: None until a
    fight ends, then "blue", "red" or "draw"."""
    import torch
    from .september.env import DuelEnv, SelfPlayEnv
    folder = f"checkpoints/{run}"
    blue = next((p for p in (f"{folder}/blue.pt", f"{folder}/latest.pt") if os.path.isfile(p)), None)
    if blue is None:
        sys.exit(f"No September run in {folder}")
    red = f"{folder}/red.pt"
    red = red if os.path.isfile(red) else blue      # the first run was one network playing both sides
    random.seed(seed)
    torch.manual_seed(seed)
    a, b = september_net(blue), september_net(red)
    env = DuelEnv(seed=seed) if vs == "scripted" else SelfPlayEnv(seed=seed)
    while True:
        obs, done = env.reset(), False
        while not done:
            if vs == "scripted":
                obs, _, done, _ = env.step(a(obs, greedy))
                pair = env.agent, env.enemy
            else:
                *obs, _, _, done, _ = env.step(a(obs[0], greedy), b(obs[1], greedy))
                pair = env.a, env.b
            result = None if not done else ("draw" if pair[0].alive == pair[1].alive else
                                            "blue" if pair[0].alive else "red")
            yield env, pair, result


def september(args):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from .september import settings as s
    from .september.env import ARENA_HEIGHT, ARENA_WIDTH
    pygame.init()
    out = tuple(map(int, args.size.split("x")))
    scale = min(out[0] / ARENA_WIDTH, out[1] / ARENA_HEIGHT)
    size = round(ARENA_WIDTH * scale), round(ARENA_HEIGHT * scale)
    encoder, due, written, results = clips.ffmpeg(args.out, out, 60), 0.0, 0, []
    for env, pair, result in september_fights(args.run, args.vs, args.seed, not args.stochastic):
        if result:
            results.append(result)
        due += 1 / args.speed
        while due >= 1:
            v = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT))
            v.fill(s.BG_COLOR)
            for x in range(0, int(ARENA_WIDTH), 50):
                pygame.draw.line(v, s.GRID_COLOR, (x, 0), (x, ARENA_HEIGHT))
                pygame.draw.line(v, s.GRID_COLOR, (0, x), (ARENA_WIDTH, x))
            pygame.draw.rect(v, s.BORDER_COLOR, v.get_rect(), 4)
            for thing in (*env.bullets, *pair):
                if thing.alive:
                    thing.draw(v, pygame.Vector2(0, 0))
            frame = pygame.Surface(out)
            frame.fill(s.BG_COLOR)
            frame.blit(pygame.transform.smoothscale(v, size), ((out[0] - size[0]) // 2, (out[1] - size[1]) // 2))
            encoder.stdin.write(pygame.image.tobytes(frame, "RGB"))
            written, due = written + 1, due - 1
        if written >= args.seconds * 60:
            break
    clips.finish(encoder, args.out)
    print("Fights finished: " + (", ".join(f"{r} {results.count(r)}" for r in ("blue", "red", "draw"))))


# ---------- stage 4 ----------

def convert(name):
    """The checkpoint rewritten for today's inputs, playing the same: new inputs and classes get weight 0."""
    import torch
    from game.tanks import CLASS_NAMES, N_CLASSES
    from rl.br_env import LAYOUT, N_EVOLVE, Layout
    from rl.br_warmstart import FIRST_LAYERS
    source, random_share, _, _ = OLD_POLICIES[name]
    assert CLASS_NAMES[:5] == ("Basic", *TIER2) or list(CLASS_NAMES[:5]) == ["Basic", *TIER2]
    sd = dict(torch.load(f"checkpoints/{source}", map_location="cpu", weights_only=False)["model"])
    old = Layout(True, 5)
    width = sd["trunk.0.weight"].shape[1]
    weapons = width == old.dim      # runs 4 and 5 came before the weapon inputs
    at, columns = 0, []
    for (block, _, n), (_, new, _) in zip(old.class_blocks(), LAYOUT.class_blocks()):
        if weapons or not block.endswith("_weapon"):
            columns += [(at + k, new + k) for k in range(n)]
            at += n
    assert at == width, (at, width)
    src, dst = zip(*columns)
    for k in FIRST_LAYERS:
        w = torch.zeros(sd[k].shape[0], LAYOUT.dim)
        w[:, dst] = sd[k][:, src]
        sd[k] = w
    for k in ("evolve.weight", "evolve.bias"):
        sd[k] = torch.cat([sd[k], torch.zeros(N_EVOLVE - sd[k].shape[0], *sd[k].shape[1:])])
    for k in [k for k in sd if k.startswith(("x_", "xv_"))]:       # per-class layers; the new classes are never used
        sd[k] = torch.cat([sd[k], sd[k][:1].repeat(N_CLASSES - 5, *[1] * (sd[k].dim() - 1))])
    os.makedirs(CONVERTED, exist_ok=True)
    path = f"{CONVERTED}/{name}.pt"
    torch.save({"model": sd, "timesteps": 0, "play_evolve_eps": random_share}, path)
    return path


def prepare(name):
    """Sets up the stage in this process -> (checkpoint, --bots kind)."""
    if name in TRANSFORMERS:
        from rlTransformer import agent
        agent.ZONE_GUARD, agent.TEMPERATURE = -math.inf, 1.0
        return f"checkpoints/{TRANSFORMERS[name][0]}", "transformer"
    import dataclasses
    from game import tanks
    path = convert(name)
    for cls in ("Basic", *TIER2):
        tanks.TANKS[cls] = dataclasses.replace(tanks.TANKS[cls], upgrades=OLD_POLICIES[name][2] if cls == "Basic" else ())
    return path, "policy"


# ---------- stage 8 ----------

def logged_match(path):
    """Worlds every 1/60 s from a position log (15 a second). It has no shapes or bullets."""
    import numpy as np
    from game import settings as s
    from game.world import World
    from rlTransformer.agent import CLASS_PATH

    class Shown(World):
        zone_radius = 0.0
    log = np.load(path)["log"]
    world = Shown(seed=0)
    world.shapes, world.you = [], int(log[0, 0, 4])
    for i in range(world.n_tanks):
        world.set_class_path(i, CLASS_PATH)
    for a, b in zip(log, log[1:]):
        for k in range(4):
            f = k / 4
            row = a + (b - a) * f
            world.time, world.zone_center.x, world.zone_center.y, world.zone_radius = map(float, row[0, :4])
            for t, now, was, then in zip(world.tanks, row[1:], a[1:], b[1:]):
                t.alive = was[0] > 0
                t.pos.update(float(now[1]), float(now[2]))
                t.add_xp(max(0.0, s.xp_for_level(int(was[8])) - t.xp))
                world._follow_path(t)
                t.hp, t.max_hp = float(now[5]), float(was[6])
                t.angle = float(was[7]) + math.remainder(float(then[7] - was[7]), 2 * math.pi) * f
            yield world


def match(args):
    paths = sorted(glob.glob(MATCHES))
    if not 1 <= args.number <= len(paths):
        sys.exit(f"There are {len(paths)} logged matches in {MATCHES}")
    clips.render(args, logged_match(paths[args.number - 1]))


def show_list():
    print(f"september  stage 1 (runs: {', '.join(sorted(os.path.basename(p) for p in glob.glob('checkpoints/2026-09-23_*')))})")
    for name, (*_, what) in {**OLD_POLICIES, **TRANSFORMERS}.items():
        print(f"{name:18} {what}")
    print(f"match 1-{len(glob.glob(MATCHES))}          stage 8: the player's matches on Dec 29 (tanks and zone only)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    q = sub.add_parser("september")
    q.add_argument("out")
    q.add_argument("--run", default=SEPTEMBER)
    q.add_argument("--vs", choices=["self", "scripted"], default="self", help="blue against red, or against the scripted enemy")
    q.add_argument("--seconds", type=float, default=20, help="length of the video")
    q.add_argument("--speed", type=float, default=1.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--size", default="1080x1080", help="WIDTHxHEIGHT")
    q.add_argument("--stochastic", action="store_true", help="play with training's randomness instead of the best move")
    names = [*OLD_POLICIES, *TRANSFORMERS]
    q = sub.add_parser("play")
    q.add_argument("stage", choices=names)
    q.add_argument("--spectate", action="store_true")
    q = sub.add_parser("simulate")
    q.add_argument("stage", choices=names)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--seconds", type=float, default=300)
    q = sub.add_parser("match")
    q.add_argument("number", type=int)
    q.add_argument("out")
    clips.render_options(q)
    a = p.parse_args()
    if a.cmd == "list":
        show_list()
    elif a.cmd == "september":
        september(a)
    elif a.cmd == "match":
        match(a)
    else:
        a.checkpoint, bots = prepare(a.stage)
        if a.cmd == "simulate":
            clips.simulate(a)
        else:
            clips.play(["--bots", bots, "--checkpoint", a.checkpoint] + ["--spectate"] * a.spectate)
