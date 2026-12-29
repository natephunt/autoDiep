"""Playable battle royale: you (blue) vs 9 bots, no respawns, shrinking zone.
With settings.FFA (main.py --ffa): free-for-all, no zone, everyone respawns
at level 1, endless.

Controls:
  WASD / arrows   move          mouse        aim
  left click      shoot         1-8          spend a stat point
  Z X C V         pick a class when offered (or click its box)
  Tab             cycle spectated tank (after you die / in spectate mode)
  Space           new match (after you die or the match ends)
  P               pause / resume (nothing is recorded while paused)
  Esc             quit
"""

import math
import sys

import pygame

from . import settings as s
from .bots import ScriptedBot
from .entities import clamp
from .world import Control, World

ACTION_REPEAT = 4  # bots decide every 4 frames, same as RL training
CLASS_KEYS = [pygame.K_z, pygame.K_x, pygame.K_c, pygame.K_v, pygame.K_b]
STAT_COLORS = [(240, 180, 130), (240, 120, 220), (160, 100, 240), (100, 140, 240),
               (240, 220, 100), (240, 100, 100), (130, 240, 100), (100, 240, 240)]


class ScriptedBots:
    """Controller for a set of tanks driven by game/bots.py."""

    def __init__(self):
        self.bots = {}

    def reset(self, world, indices):
        self.bots = {i: ScriptedBot(seed=i) for i in indices}

    def controls(self, world, dt):
        return {i: b.control(world, world.tanks[i], dt)
                for i, b in self.bots.items() if world.tanks[i].alive}


class Game:
    def __init__(self, bots=None, spectate=False, recorder=None):
        pygame.init()
        pygame.display.set_caption("autoDiep - " + ("free-for-all" if s.FFA else "battle royale"))
        self.screen = pygame.display.set_mode((s.SCREEN_WIDTH, s.SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 18)
        self.small = pygame.font.SysFont("arial", 14, bold=True)
        self.big_font = pygame.font.SysFont("arial", 48, bold=True)
        self.bots = bots or ScriptedBots()
        self.spectate = spectate  # True: every tank is a bot, you just watch
        self.recorder = recorder  # rlTransformer.data.Recorder: saves what you do, for training
        self.running = True
        self.new_match()

    # ---------- setup ----------

    def new_match(self):
        if self.recorder:
            self.recorder.save()
        self.paused = False
        self.world = World(time_limit=None)      # FFA: endless (ignored in battle royale)
        self.total_kills = [0] * self.world.n_tanks
        self.size = self.world.size
        self.player = None if self.spectate else self.world.tanks[0]
        for t in self.world.tanks:
            if t is self.player:
                t.color, t.barrel_color, t.bullet_color = (
                    s.PLAYER_COLOR, s.PLAYER_BARREL_COLOR, s.BULLET_PLAYER_COLOR)
        bot_ids = [t.idx for t in self.world.tanks if t is not self.player]
        self.bots.reset(self.world, bot_ids)
        self.followed = self.player or self.world.tanks[0]
        self.cam_center = pygame.Vector2(self.followed.pos)
        self.pending_upgrade = None
        self.pending_evolve = None
        self.class_boxes = []

    # ---------- main loop ----------

    def run(self):
        while self.running:
            self.clock.tick(s.FPS)
            dt = 1.0 / s.FPS  # fixed step: identical physics to training
            self._handle_events()
            if not self.world.done and not self.paused:
                self._update(dt)
            self._update_camera(dt)
            self._draw()
        if self.recorder:
            self.recorder.save()
        pygame.quit()
        sys.exit()

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif pygame.K_1 <= event.key <= pygame.K_8:
                    self.pending_upgrade = event.key - pygame.K_1
                elif event.key == pygame.K_p:
                    self.paused = not self.paused
                elif event.key == pygame.K_TAB:
                    self._cycle_follow()
                elif event.key == pygame.K_SPACE and self._player_out():
                    self.new_match()
                elif event.key in CLASS_KEYS:
                    self._pick_class(CLASS_KEYS.index(event.key))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for k, (rect, _) in enumerate(self.class_boxes):
                    if rect.collidepoint(event.pos):
                        self._pick_class(k)

    def _pick_class(self, k):
        if self.player is not None and self.player.alive:
            options = self.player.class_options()
            if k < len(options):
                self.pending_evolve = options[k]

    def _player_out(self):
        if s.FFA:
            return False    # you respawn; Esc quits
        return self.world.done or self.player is None or not self.player.alive

    def _cycle_follow(self):
        alive = self.world.alive_tanks()
        if not alive:
            return
        i = alive.index(self.followed) if self.followed in alive else -1
        self.followed = alive[(i + 1) % len(alive)]

    def _player_control(self):
        keys = pygame.key.get_pressed()
        move = pygame.Vector2(
            (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT]),
            (keys[pygame.K_s] or keys[pygame.K_DOWN]) - (keys[pygame.K_w] or keys[pygame.K_UP]),
        )
        mouse = pygame.Vector2(pygame.mouse.get_pos())
        world_mouse = self.camera + mouse * self.zoom
        aim = world_mouse - self.player.pos
        angle = math.atan2(aim.y, aim.x) if aim.length_squared() > 0 else None
        upgrade, self.pending_upgrade = self.pending_upgrade, None
        evolve, self.pending_evolve = self.pending_evolve, None
        on_panel = any(r.collidepoint(mouse) for r, _ in self.class_boxes)
        return Control(move=(move.x, move.y), angle=angle,
                       shoot=pygame.mouse.get_pressed()[0] and not on_panel,
                       upgrade=upgrade, evolve=evolve, aim=world_mouse)

    def _update(self, dt):
        controls = [None] * self.world.n_tanks
        for i, c in self.bots.controls(self.world, dt).items():
            controls[i] = c
        if self.player is not None and self.player.alive:
            controls[self.player.idx] = self._player_control()
        if self.recorder:
            self.recorder.step(self.world, self.player, controls[self.player.idx])
        self.world.step(controls, dt)
        for i, k in enumerate(self.world.kills):
            self.total_kills[i] += k
        if not self.followed.alive and s.FFA and self.followed is self.player:
            return          # stay on your own tank: it respawns
        if not self.followed.alive:
            killer = self.followed.last_attacker
            alive = self.world.alive_tanks()
            if killer is not None and killer.alive:
                self.followed = killer
            elif alive:
                self.followed = alive[0]

    # ---------- camera ----------

    def _update_camera(self, dt):
        self.cam_center += (self.followed.pos - self.cam_center) * min(s.CAMERA_SMOOTH * dt, 1.0)

    @property
    def zoom(self):
        """World px per screen px: you see exactly what the followed tank
        sees (Tank.view_half: wider for Sniper and at higher levels)."""
        return self.followed.view_half[0] / (s.SCREEN_WIDTH / 2)

    @property
    def camera(self):  # world position of the view's top-left corner
        hw, hh = self.followed.view_half
        return self.cam_center - pygame.Vector2(hw, hh)

    # ---------- drawing ----------

    def _draw(self):
        hw, hh = self.followed.view_half
        size = (int(2 * hw), int(2 * hh))
        if getattr(self, "view", None) is None or self.view.get_size() != size:
            self.view = pygame.Surface(size)
            self.zone_overlay = pygame.Surface(size, pygame.SRCALPHA)
        v, cam = self.view, self.camera
        v.fill(s.BG_COLOR)
        self._draw_grid(v, cam)
        pygame.draw.rect(v, s.BORDER_COLOR, (-cam.x, -cam.y, self.size, self.size), 4)
        w = self.world
        for shape in w.shapes:
            shape.draw(v, cam)
        for bullet in w.bullets:
            bullet.draw(v, cam)
        for t in w.tanks:
            if t.alive:
                t.draw(v, cam)
                lvl = self.small.render(str(t.level), True, s.WHITE)
                v.blit(lvl, lvl.get_rect(center=t.pos - cam))
        if not s.FFA:
            self._draw_zone(v, cam)
        if size == (s.SCREEN_WIDTH, s.SCREEN_HEIGHT):
            self.screen.blit(v, (0, 0))
        else:
            pygame.transform.smoothscale(v, (s.SCREEN_WIDTH, s.SCREEN_HEIGHT), self.screen)
        self._draw_hud()
        self._draw_class_panel()
        self._draw_minimap()
        if s.FFA:
            if self.player is not None and not self.player.alive:
                self._draw_respawn()
        elif self.world.done or (self.player is not None and not self.player.alive):
            self._draw_end()
        if self.paused:
            text = self.big_font.render("Paused - press P", True, s.WHITE)
            self.screen.blit(text, text.get_rect(center=(s.SCREEN_WIDTH / 2, 120)))
        pygame.display.flip()

    def _draw_grid(self, v, cam):
        g = 50
        W, H = v.get_size()
        x = -(cam.x % g)
        while x < W:
            pygame.draw.line(v, s.GRID_COLOR, (x, 0), (x, H))
            x += g
        y = -(cam.y % g)
        while y < H:
            pygame.draw.line(v, s.GRID_COLOR, (0, y), (W, y))
            y += g

    def _draw_class_panel(self):
        self.class_boxes = []
        p = self.player
        if p is None or not p.alive:
            return
        options = p.class_options()
        if not options:
            return
        x, y = 16, 70
        self.screen.blit(self.font.render("Upgrade class:", True, s.WHITE), (x, y))
        for k, name in enumerate(options):
            rect = pygame.Rect(x + k * 110, y + 24, 104, 44)
            pygame.draw.rect(self.screen, (70, 110, 160), rect, border_radius=6)
            pygame.draw.rect(self.screen, s.WHITE, rect, 2, border_radius=6)
            label = self.small.render(name, True, s.WHITE)
            self.screen.blit(label, label.get_rect(center=(rect.centerx, rect.centery - 7)))
            key = self.small.render(f"[{'ZXCVB'[k]}]", True, (220, 220, 220))
            self.screen.blit(key, key.get_rect(center=(rect.centerx, rect.centery + 10)))
            self.class_boxes.append((rect, name))

    def _draw_zone(self, v, cam):
        c = self.world.zone_center - cam
        r = self.world.zone_radius
        self.zone_overlay.fill((200, 40, 40, 70))
        pygame.draw.circle(self.zone_overlay, (0, 0, 0, 0), c, r)
        v.blit(self.zone_overlay, (0, 0))
        pygame.draw.circle(v, (230, 70, 70), c, r, 3)

    def _draw_hud(self):
        w, t = self.world, self.followed
        alive = len(w.alive_tanks())
        if s.FFA:
            info = [f"Kills: {self.total_kills[t.idx]}", f"Deaths: {w.deaths[t.idx]}",
                    f"Time: {int(w.time)}s", f"FPS: {int(self.clock.get_fps())}"]
            board = sorted((x for x in w.tanks if x.alive), key=lambda x: -x.xp)[:5]
            self.screen.blit(self.small.render("Top scores", True, s.WHITE), (s.SCREEN_WIDTH - 300, 16))
            for k, x in enumerate(board):
                who = "you" if x is self.player else f"tank {x.idx}"
                line = f"{k + 1}. {who}  {int(x.xp)}  ({x.cls.name} {x.level})"
                col = s.PLAYER_COLOR if x is self.player else s.WHITE
                self.screen.blit(self.small.render(line, True, col), (s.SCREEN_WIDTH - 300, 36 + 18 * k))
        else:
            info = [f"Alive: {alive}/{w.n_tanks}", f"Time: {int(w.time)}s",
                    f"Kills: {t.kills}", f"FPS: {int(self.clock.get_fps())}"]
        for k, line in enumerate(info):
            self.screen.blit(self.font.render(line, True, s.WHITE), (s.SCREEN_WIDTH - 140, 16 + 22 * k))

        # Level + xp bar, bottom center.
        lo, hi = s.xp_for_level(t.level), s.xp_for_level(min(t.level + 1, s.MAX_LEVEL))
        frac = 1.0 if t.level >= s.MAX_LEVEL else (t.xp - lo) / max(1, hi - lo)
        bw, bx, by = 360, s.SCREEN_WIDTH / 2 - 180, s.SCREEN_HEIGHT - 40
        pygame.draw.rect(self.screen, s.HEALTH_BG, (bx, by, bw, 18), border_radius=9)
        pygame.draw.rect(self.screen, (240, 220, 100), (bx, by, bw * frac, 18), border_radius=9)
        label = self.font.render(f"Lvl {t.level} {t.cls.name}   score {int(t.xp)}", True, s.WHITE)
        self.screen.blit(label, label.get_rect(center=(s.SCREEN_WIDTH / 2, by + 9)))

        # Stat panel, bottom left.
        x0, y0 = 16, s.SCREEN_HEIGHT - 8 * 22 - 40
        if t.stat_points:
            self.screen.blit(self.font.render(f"x{t.stat_points} points", True, s.WHITE), (x0, y0 - 24))
        for i, name in enumerate(s.STAT_NAMES):
            y = y0 + i * 22
            pygame.draw.rect(self.screen, s.HEALTH_BG, (x0, y, 220, 18), border_radius=4)
            for k in range(t.stats[i]):
                pygame.draw.rect(self.screen, STAT_COLORS[i], (x0 + 2 + k * 31, y + 2, 29, 14), border_radius=3)
            txt = self.small.render(f"[{i + 1}] {name}", True, s.WHITE)
            self.screen.blit(txt, (x0 + 6, y + 1))

        # HP, top left.
        self.screen.blit(self.font.render(f"HP {int(t.hp)}/{int(t.max_hp)}", True, s.WHITE), (16, 16))
        pygame.draw.rect(self.screen, s.HEALTH_BG, (16, 40, 220, 14))
        pygame.draw.rect(self.screen, s.HEALTH_FG, (16, 40, 220 * t.hp / t.max_hp, 14))

    def _draw_minimap(self):
        m, margin = 160, 16
        x0, y0 = s.SCREEN_WIDTH - m - margin, s.SCREEN_HEIGHT - m - margin
        surf = pygame.Surface((m, m))
        surf.set_alpha(180)
        surf.fill((0, 0, 0))
        self.screen.blit(surf, (x0, y0))
        pygame.draw.rect(self.screen, s.WHITE, (x0, y0, m, m), 1)
        k = m / self.size
        if not s.FFA:
            zc = self.world.zone_center
            self.screen.set_clip((x0, y0, m, m))
            pygame.draw.circle(self.screen, (230, 70, 70), (x0 + zc.x * k, y0 + zc.y * k),
                               max(2, self.world.zone_radius * k), 1)
            self.screen.set_clip(None)
        # Like diep, the minimap only shows yourself: enemies off screen stay hidden.
        t = self.followed
        if t.alive:
            color = s.PLAYER_COLOR if t is self.player else s.ENEMY_COLOR
            pygame.draw.circle(self.screen, color, (x0 + t.pos.x * k, y0 + t.pos.y * k), 4)

    def _draw_respawn(self):
        """FFA: who killed you and when you're back."""
        overlay = pygame.Surface((s.SCREEN_WIDTH, 110), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, s.SCREEN_HEIGHT / 2 - 75))
        k = self.player.last_attacker
        who = f"tank {k.idx} ({k.cls.name}, lvl {k.level})" if k is not None else "a shape"
        text = self.big_font.render(f"Killed by {who}", True, s.WHITE)
        self.screen.blit(text, text.get_rect(center=(s.SCREEN_WIDTH / 2, s.SCREEN_HEIGHT / 2 - 35)))
        at = self.world.respawn_at[self.player.idx]
        left = max(0.0, at - self.world.time) if at is not None else s.FFA_RESPAWN_DELAY
        h = self.font.render(f"respawning in {left:.1f}s", True, s.WHITE)
        self.screen.blit(h, h.get_rect(center=(s.SCREEN_WIDTH / 2, s.SCREEN_HEIGHT / 2 + 10)))

    def _draw_end(self):
        overlay = pygame.Surface((s.SCREEN_WIDTH, 140), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, s.SCREEN_HEIGHT / 2 - 90))
        if self.player is not None:
            place = self.world.placement[self.player.idx]
            title = "Winner!" if place == 1 else f"You placed #{place}" if place else "Match over"
        else:
            winners = [t for t in self.world.tanks if self.world.placement[t.idx] == 1]
            title = (f"Winner: tank {winners[0].idx} ({winners[0].cls.name}, lvl {winners[0].level})"
                     if winners else "Match over")
        text = self.big_font.render(title, True, s.WHITE)
        self.screen.blit(text, text.get_rect(center=(s.SCREEN_WIDTH / 2, s.SCREEN_HEIGHT / 2 - 40)))
        hint = "SPACE: new match    TAB: spectate another tank" if not self.world.done else "SPACE: new match"
        h = self.font.render(hint, True, s.WHITE)
        self.screen.blit(h, h.get_rect(center=(s.SCREEN_WIDTH / 2, s.SCREEN_HEIGHT / 2 + 10)))
