"""Film the game. A replay is a match's seed plus every tank's controls, so one
match can be played once and rendered later from any camera, size or speed.

    ./venv/bin/python -m video.clips play --bots transformer --checkpoint checkpoints/transformer_closer.pt
                                        # main.py with any of its flags; every match is saved
    ./venv/bin/python -m video.clips simulate checkpoints/transformer_win.pt --seed 3   # bots only, no window
    ./venv/bin/python -m video.clips info video/replays/X.json.gz                       # deaths, final, winner
    ./venv/bin/python -m video.clips render video/replays/X.json.gz out.mp4 --camera duel --start 98 --speed 0.5
    ./venv/bin/python -m video.clips grab out.mp4 --seconds 10 -- rl.watch --checkpoint checkpoints/2026-11-23_00-08-13
                                        # films any script that opens a pygame window (the 1v1 stage)
"""

import argparse
import gzip
import json
import os
import random
import runpy
import subprocess
import sys
import time

FOLDER = "video/replays"
MODE_VARS = ("AUTODIEP_MODE", "AUTODIEP_BR_RULES", "AUTODIEP_NO_CLASSES")     # read by game/settings.py at import


def ffmpeg(path, size, fps):
    """A running ffmpeg that turns raw RGB frames on stdin into an mp4."""
    import imageio_ffmpeg
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def finish(encoder, path):
    encoder.stdin.close()
    if encoder.wait():
        sys.exit(f"ffmpeg could not write {path}")
    print(f"Wrote {path}")


def state(world):
    """Changes if anything about any tank does."""
    return sum(t.pos.x * 3 + t.pos.y * 7 + t.hp for t in world.tanks) + len(world.bullets)


def logged_world(meta):
    """A World class that saves itself as a replay when its match ends or the next one starts."""
    from game.world import World

    class LoggedWorld(World):
        last = None

        def __init__(self, *args, seed=None, **kwargs):
            if LoggedWorld.last:
                LoggedWorld.last.save()
            self.replay = None
            seed = random.randrange(2**31) if seed is None else seed
            super().__init__(*args, seed=seed, **kwargs)
            self.replay = dict(meta, seed=seed, time_limit=self.time_limit, frames=[], paths=[], check=[])
            LoggedWorld.last = self

        def step(self, controls, dt):
            r = self.replay
            paths = {str(k): v for k, v in self.class_paths.items()}
            if not r["paths"] or r["paths"][-1][1] != paths:
                r["paths"].append([len(r["frames"]), paths])
            r["frames"].append([c and [list(c.move), c.angle, bool(c.shoot), c.upgrade, c.evolve,
                                       None if c.aim is None else list(c.aim)] for c in controls])
            super().step(controls, dt)
            if len(r["frames"]) % 60 == 0:
                r["check"].append(state(self))
            if self.done:
                self.save()

        def save(self):
            r, self.replay = self.replay, None
            if self.done or (r and len(r["frames"]) > 300):      # not the ones closed right away
                if r is None:
                    return
                os.makedirs(FOLDER, exist_ok=True)
                path = f"{FOLDER}/{time.strftime('%Y-%m-%d_%H-%M-%S')}_{r['seed']}.json.gz"
                with gzip.open(path, "wt") as f:
                    json.dump(r, f)
                print(f"Saved replay {path}", flush=True)
    return LoggedWorld


def play(argv):
    # main.py sets these too, but only after the import below has read them.
    if "--ffa" in argv:
        os.environ["AUTODIEP_MODE"] = "ffa"
    if "--no-classes" in argv:
        os.environ["AUTODIEP_NO_CLASSES"] = "1"
    os.environ["AUTODIEP_BR_RULES"] = (argv[argv.index("--rules") + 1] if "--rules" in argv else
                                       "v2" if os.path.isfile("checkpoints/best_v2.pt") else "v1")
    import game.game
    import main
    real, args = game.game.Game, " ".join(argv)
    meta = {"title": args, "you": None if "--spectate" in argv else 0}

    class Filmed(real):
        def __init__(self, *a, **k):
            from game import game as module
            module.World = logged_world(dict(meta, env={v: os.environ.get(v) for v in MODE_VARS}))
            super().__init__(*a, **k)

        def run(self):
            try:
                super().run()
            finally:
                self.world.replay and self.world.save()
    game.game.Game = Filmed
    sys.argv = ["main.py", *argv]
    main.main()


def simulate(args):
    from game import settings as s
    env = {v: os.environ.get(v) for v in MODE_VARS}
    vs, duel = getattr(args, "vs", None), getattr(args, "duel", False)      # legacy.film has neither

    def load(path):
        kind = "rlTransformer.agent TransformerBots" if "transformer" in path else "rl.br_agent PolicyBots"
        module, name = kind.split()
        return getattr(__import__(module, fromlist=[name]), name)(path)
    title = args.checkpoint + (f" vs {vs}" if vs else "")
    world = logged_world({"title": title, "you": None, "env": env, "duel": duel, "blue": list(range(5)) if vs else []})(seed=args.seed)
    teams = [(load(args.checkpoint), range(5)), (load(vs), range(5, 10))] if vs else [(load(args.checkpoint), range(world.n_tanks))]
    for bots, slots in teams:
        bots.reset(world, slots)
    if vs:      # equal classes, like rlTransformer.eval --vs
        from rlTransformer.agent import CLASS_PATH, stage_duel
        for i in range(world.n_tanks):
            world.set_class_path(i, CLASS_PATH)
        if duel:
            stage_duel(world, 0, 5)
    while not world.done and world.time < args.seconds:
        controls = {i: c for bots, _ in teams for i, c in bots.controls(world, 1 / s.FPS).items()}
        world.step([controls.get(i) for i in range(world.n_tanks)], 1 / s.FPS)
    if world.replay:
        world.save()


def replay(path):
    """Yields the world before every frame, then after the last one. Fails if it isn't the match that was played."""
    with gzip.open(path, "rt") as f:
        r = json.load(f)
    for k, v in r["env"].items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    import pygame
    from game import settings as s
    from game.world import Control, World
    random.seed(0)      # how shapes spin (looks only)
    world = World(seed=r["seed"], time_limit=r["time_limit"])
    world.you = r["you"]
    world.blue = r.get("blue", [])
    if r.get("duel"):
        from rlTransformer.agent import CLASS_PATH, stage_duel
        for i in range(world.n_tanks):
            world.set_class_path(i, CLASS_PATH)
        stage_duel(world, 0, 5)
    paths = {at: p for at, p in r["paths"]}
    for n, controls in enumerate(r["frames"]):
        for slot, p in paths.get(n, {}).items():
            if world.class_paths.get(int(slot)) != tuple(p):
                world.set_class_path(int(slot), p)
        yield world
        world.step([c and Control(pygame.Vector2(c[0]), c[1], c[2], c[3], c[4], c[5]) for c in controls], 1 / s.FPS)
        if (n + 1) % 60 == 0 and abs(state(world) - r["check"][n // 60]) > 1e-6:
            sys.exit(f"{path} no longer replays the same from {world.time:.0f} s: the game's rules changed since")
    yield world


def info(args):
    alive = None
    for world in replay(args.replay):
        now = {t.idx for t in world.tanks if t.alive}
        for i in sorted((alive or now) - now):
            k = world.tanks[i].last_attacker
            print(f"{world.time:6.1f}s  {'you' if i == world.you else f'tank {i}'} out, {len(now)} left"
                  + (f"  (last hit by {'you' if k.idx == world.you else f'tank {k.idx}'})" if k is not None else ""))
        alive = now
    print(f"{world.time:6.1f}s  end; still in: " + ", ".join(
        f"{'you' if i == world.you else f'tank {i}'} ({world.tanks[i].hp / world.tanks[i].max_hp:.0%} health)" for i in sorted(alive)))


def render(args, worlds=None):
    """worlds: what to film, one per 1/60 s (default: the replay args.replay)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()
    out_w, out_h = map(int, args.size.split("x"))
    encoder = ffmpeg(args.out, (out_w, out_h), 60)
    center = view = None
    due = 0.0
    from_time = args.start
    for world in worlds or replay(args.replay):
        from game import settings as s
        tanks = [t for t in world.tanks if t.alive]
        hero = world.you if args.camera in ("you", "duel") and world.you is not None else None
        if args.camera.isdigit():
            hero = int(args.camera)
        if args.camera == "map":
            want, width = pygame.Vector2(world.size / 2), world.size * max(1, out_w / out_h)
        elif args.camera == "duel" and 1 <= len(tanks) <= 3:
            xs, ys = [t.pos.x for t in tanks], [t.pos.y for t in tanks]
            want = pygame.Vector2(min(xs) + max(xs), min(ys) + max(ys)) / 2
            width = max(args.width, max(xs) - min(xs) + 300, (max(ys) - min(ys) + 300) * out_w / out_h)
        else:
            t = world.tanks[hero or 0]
            if not t.alive and t.last_attacker is not None and t.last_attacker.alive:
                t = t.last_attacker
            want, width = t.pos, args.width
        center = pygame.Vector2(want) if center is None else center + (want - center) * 0.08
        view = width if view is None else view + (width - view) * 0.04
        if world.time < from_time:
            continue
        if world.time > args.end:
            break
        due += 1 / args.speed       # output frames owed for this game frame
        if due < 1:
            continue
        w, h = round(view), round(view * out_h / out_w)
        v = pygame.Surface((w, h))
        cam = center - pygame.Vector2(w, h) / 2
        v.fill(s.BG_COLOR)
        for x in range(int(-(cam.x % 50)), w, 50):
            pygame.draw.line(v, s.GRID_COLOR, (x, 0), (x, h))
        for y in range(int(-(cam.y % 50)), h, 50):
            pygame.draw.line(v, s.GRID_COLOR, (0, y), (w, y))
        pygame.draw.rect(v, s.BORDER_COLOR, (-cam.x, -cam.y, world.size, world.size), 4)
        for t in world.tanks:
            if t.idx == hero or t.idx in getattr(world, "blue", ()):
                t.color, t.barrel_color, t.bullet_color = s.PLAYER_COLOR, s.PLAYER_BARREL_COLOR, s.BULLET_PLAYER_COLOR
        for thing in (*world.shapes, *world.bullets, *tanks):
            thing.draw(v, cam)
        if not s.FFA:
            red = pygame.Surface((w, h), pygame.SRCALPHA)
            red.fill((200, 40, 40, 70))
            pygame.draw.circle(red, (0, 0, 0, 0), world.zone_center - cam, world.zone_radius)
            v.blit(red, (0, 0))
            pygame.draw.circle(v, (230, 70, 70), world.zone_center - cam, world.zone_radius, 3)
        frame = pygame.image.tobytes(pygame.transform.smoothscale(v, (out_w, out_h)), "RGB")
        while due >= 1:
            encoder.stdin.write(frame)
            due -= 1
    finish(encoder, args.out)


def grab(args):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    encoder, left = None, round(args.seconds * args.fps)

    class Done(Exception):
        pass

    def flip():
        nonlocal encoder, left
        screen = pygame.display.get_surface()
        encoder = encoder or ffmpeg(args.out, screen.get_size(), args.fps)
        encoder.stdin.write(pygame.image.tobytes(screen, "RGB"))
        left -= 1
        if left <= 0:
            raise Done
    pygame.display.flip = flip
    time.sleep = lambda seconds: None
    module, *rest = args.command
    sys.argv = [module, *rest]
    try:
        runpy.run_module(module, run_name="__main__")
    except (Done, SystemExit):
        pass
    if encoder is None:
        sys.exit("That script never drew a frame")
    finish(encoder, args.out)


def render_options(q):
    q.add_argument("--camera", default="you", help="you, a tank number, duel (frames the last 2-3) or map")
    q.add_argument("--start", type=float, default=0.0, help="match time, seconds")
    q.add_argument("--end", type=float, default=1e9)
    q.add_argument("--speed", type=float, default=1.0, help="0.5 = slow motion, 4 = fast-forward")
    q.add_argument("--size", default="1080x1350", help="WIDTHxHEIGHT")
    q.add_argument("--width", type=float, default=1000, help="how much of the world is across the frame, px")


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        play(sys.argv[2:])
        sys.exit()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("play", help="main.py, saving a replay of every match")
    q = sub.add_parser("simulate")
    q.add_argument("checkpoint")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--seconds", type=float, default=300)
    q.add_argument("--vs", help="5 v 5: the checkpoint is blue (tanks 0-4), this one red (5-9)")
    q.add_argument("--duel", action="store_true", help="with --vs: straight to a fully upgraded final 1v1, tank 0 against 5")
    q = sub.add_parser("info")
    q.add_argument("replay")
    q = sub.add_parser("render")
    q.add_argument("replay")
    q.add_argument("out")
    render_options(q)
    q = sub.add_parser("grab")
    q.add_argument("out")
    q.add_argument("--seconds", type=float, default=10)
    q.add_argument("--fps", type=int, default=30, help="the 1v1 scripts draw 15 pictures a game second, so 30 = 2x speed")
    cut = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    a = p.parse_args(sys.argv[1:cut])
    a.command = sys.argv[cut + 1:]
    if a.cmd == "simulate" and a.duel and not a.vs:
        p.error("--duel needs --vs")
    if a.cmd == "grab" and not a.command:
        p.error("grab needs -- and then the script to film")
    {"simulate": simulate, "info": info, "render": render, "grab": grab}[a.cmd](a)
