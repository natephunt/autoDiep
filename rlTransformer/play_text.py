"""Play a match through text commands: the game is frozen until you send one.
You are tank 0 against 9 bots, with the transformer's stats and classes.

    ./venv/bin/python -m rlTransformer.play_text serve [CHECKPOINT] [SEED]   # leave running
    ./venv/bin/python -m rlTransformer.play_text look
    ./venv/bin/python -m rlTransformer.play_text go MOVE TARGET SECONDS

MOVE     any of w a s d (e.g. wd = up-right), toward (stops 200 px short: touching things hurts)
         / away (from TARGET), or - to stand still
TARGET   t3 = tank 3, s = nearest shape, a number = degrees (0 right, 90 down); aims with
         lead and keeps shooting. - holds fire.
SECONDS  0.1 to 3. Stops early when an enemy you haven't seen for 5 s comes into
         view, or you lose 25% health.
"""

import math
import os
import sys
import tempfile
from multiprocessing.connection import Client, Listener

SOCKET = os.path.join(tempfile.gettempdir(), "autodiep_play.sock")
KEYS = {"w": (0, -1), "a": (-1, 0), "s": (0, 1), "d": (1, 0)}


class TextGame:
    def __init__(self, checkpoint, seed):
        from game.world import World
        from .agent import CLASS_PATH, TransformerBots
        self.world = World(seed=seed)
        self.me = self.world.tanks[0]
        self.world.set_class_path(0, CLASS_PATH)
        self.bots = TransformerBots(checkpoint)
        self.bots.reset(self.world, range(1, self.world.n_tanks))
        self.last_seen = {t.idx: 0.0 for t in self.seen(self.world.tanks)}     # tank -> time

    @property
    def over(self):
        return self.world.done or not self.me.alive

    def seen(self, things):
        from game.world import visible
        out = [t for t in things if t.alive and t is not self.me and visible(self.me, t)]
        return sorted(out, key=lambda t: self.me.pos.distance_squared_to(t.pos))

    def look(self):
        w, me = self.world, self.me
        if self.over:
            return f"MATCH OVER at {w.time:.0f}s: you placed {w.placement[0]}, level {me.level}, kills {me.kills}"
        rel = lambda t: f"dx {t.pos.x - me.pos.x:+.0f} dy {t.pos.y - me.pos.y:+.0f} dist {me.pos.distance_to(t.pos):.0f}"
        lines = [f"{w.time:.1f}s  {me.cls.name} level {me.level}  hp {me.hp / me.max_hp:.0%}  kills {me.kills}"
                 f"  alive {len(w.alive_tanks())}/{w.n_tanks}  pos {me.pos.x:.0f},{me.pos.y:.0f} of {w.size:.0f}"]
        if not w.ffa:
            c = w.zone_center - me.pos
            inside = w.zone_radius - c.length()
            lines.append(f"zone: {abs(inside):.0f} px {'inside' if inside > 0 else 'OUTSIDE (taking damage)'}"
                         f", center dx {c.x:+.0f} dy {c.y:+.0f}")
        lines += [f"t{t.idx}: {t.cls.name} level {t.level} hp {t.hp / t.max_hp:.0%} {rel(t)}"
                  f" velocity {t.velocity.x:+.0f},{t.velocity.y:+.0f}" for t in self.seen(w.tanks)]
        lines += [f"shape: {sh.kind} {rel(sh)}" for sh in self.seen(w.shapes)[:3]]
        lines += [f"enemy bullet: {rel(b)} velocity {b.velocity.x:+.0f},{b.velocity.y:+.0f}"
                  for b in self.seen([b for b in w.bullets if b.owner is not me])[:3]]
        return "\n".join(lines)

    def go(self, move, target, seconds):
        from game import settings as s
        from game.world import Control, lead_angle
        from .agent import next_stat
        w, me = self.world, self.me
        seconds = float(seconds)
        if not 0.1 <= seconds <= 3:
            raise ValueError("SECONDS must be 0.1 to 3")
        if move not in ("toward", "away", "-") and set(move) - set(KEYS):
            raise ValueError(f"bad MOVE {move}")
        if move in ("toward", "away") and target[0] not in "ts":
            raise ValueError("toward / away need a tank or shape TARGET")
        if target[0] == "t":
            if int(target[1:]) not in [t.idx for t in self.seen(w.tanks)]:
                raise ValueError(f"{target} is not in view")
        elif target not in ("s", "-"):
            float(target)
        hp = me.hp / me.max_hp
        dealt, note = 0.0, ""
        for _ in range(round(seconds * s.FPS)):
            enemies = self.seen(w.tanks)
            aim, thing = None, None
            if target[0] == "t":
                thing = next((t for t in enemies if t.idx == int(target[1:])), None)
            elif target == "s":
                thing = next(iter(self.seen(w.shapes)), None)
            elif target != "-":
                aim = math.radians(float(target))
            if target[0] in "ts" and thing is None:
                note = f"stopped early: {target} is gone"
                break
            if thing is not None:
                aim = lead_angle(me, thing.pos, thing.velocity, thing.radius)
            if move in ("toward", "away"):
                d = (thing.pos - me.pos) * (1 if move == "toward" else -1)
                direction = (0, 0) if move == "toward" and d.length() < 200 else (d.x, d.y)
            else:
                keys = [KEYS[k] for k in move if k in KEYS]
                direction = (sum(k[0] for k in keys), sum(k[1] for k in keys))
            controls = [None] * w.n_tanks
            for i, c in self.bots.controls(w, 1 / s.FPS).items():
                controls[i] = c
            controls[0] = Control(move=direction, angle=aim, shoot=aim is not None, upgrade=next_stat(me.stats))
            w.step(controls, 1 / s.FPS)
            dealt += w.dealt_frac[0]
            if self.over:
                break
            seen = [t.idx for t in self.seen(w.tanks)]
            new = [i for i in seen if w.time - self.last_seen.get(i, -99) > 5]
            self.last_seen.update((i, w.time) for i in seen)
            if new:
                note = f"stopped early: {', '.join(f't{i}' for i in sorted(new))} came into view"
                break
            if hp - me.hp / me.max_hp >= 0.25:
                note = "stopped early: you lost 25% health"
                break
        return "\n".join(x for x in (note, f"damage dealt to tanks: {dealt:.0%} of a health bar", self.look()) if x)


def serve(checkpoint=None, seed="0"):
    from .model import CHECKPOINT
    game = TextGame(checkpoint or CHECKPOINT, int(seed))
    if os.path.exists(SOCKET):
        os.unlink(SOCKET)
    with Listener(SOCKET, "AF_UNIX") as listener:
        print("ready", flush=True)
        while not game.over:
            with listener.accept() as conn:
                try:
                    cmd, *args = conn.recv()
                    reply = game.look() if cmd == "look" else game.go(*args)
                except (ValueError, TypeError, IndexError) as e:
                    reply = f"error: {e}"
                print(cmd, *args, "->", reply, "\n", flush=True)
                conn.send(reply)


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(*sys.argv[2:])
    elif sys.argv[1:2] in (["look"], ["go"]):
        try:
            with Client(SOCKET, "AF_UNIX") as conn:
                conn.send(sys.argv[1:])
                print(conn.recv())
        except (FileNotFoundError, ConnectionRefusedError):
            raise SystemExit("No match running (it's over, or start one with serve)")
    else:
        raise SystemExit(__doc__)
