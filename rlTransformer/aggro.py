"""The aggressive bot: TargetNet, first imitating your recordings from scratch,
then PPO with rewards for fighting while it keeps imitating you.

    ./venv/bin/python -m rlTransformer.aggro imitate                  # -> checkpoints/transformer_aggro.pt
    ./venv/bin/python -m rlTransformer.aggro rl --steps 10000000      # run again to continue

Matches: 6 learning tanks, 2 of the best PPO bot, 2 scripted "herders" that try
to push others out of the zone. Battle royale only.
"""

import argparse
import json
import os
import time

# Rewards (names from rl/br_env.py, which reads this at import; workers inherit it).
REWARDS = {"XP_REWARD": 0.005, "DEAL_BAR_REWARD": 4.0, "KILL_REWARD": 5.0, "SURVIVE_BONUS": 0.1,
           "HEALTH_C": 2.0, "HEALTH_FULL": 0.5,             # damage costs nothing above half health
           "RETREAT_PENALTY": 0.03, "ENGAGE_BONUS": 0.004,  # 15 decisions a second
           "ZONE_MARGIN_C": 3.0, "OUTSIDE_PENALTY": 0.1}
os.environ.setdefault("AUTODIEP_REWARDS", json.dumps(REWARDS))

import numpy as np
import torch
import torch.nn as nn

from game.settings import FFA
from rl.br_agent import latest_br_checkpoint
from rl.br_env import K_BULLETS, K_SHAPES, K_TANKS, LAYOUT, N_STATS, OBS_DIM, VecBR
from rl.br_eval import load
from rl.br_policy import actions_to_array

from .agent import CLASS_PATH, TEMPERATURE
from .eval import style
from .model import ACT_DIM, CONTEXT, DATA_DIR, N_KEYS, TargetNet, load_net
from .rl import CLIP, LEARNERS, PPO_BOTS, SCRIPTED, TARGET_KL, DuelMatch, History, KeysMatch, LeagueMatch, gae
from .train import Demos

OUT = "checkpoints/transformer_aggro.pt"
CRITIC_WARMUP = 5
BLUR, HIDE = 0.25, 0.3       # see blur()


def mirror_signs():
    """(2, OBS_DIM): what to multiply a state by to flip the game in x and in y."""
    L = LAYOUT
    xs = [N_STATS + k for k in (4, 7, 9)]                                        # velocity, position, zone
    xs += [L.tank0 + k * L.tank_dim + f for k in range(K_TANKS) for f in (1, 3, 8)]     # offset, velocity, lead
    xs += [L.shape0 + k * L.shape_dim + 1 for k in range(K_SHAPES)]
    xs += [L.bullet0 + k * L.bullet_dim + f for k in range(K_BULLETS) for f in (1, 3)]
    signs = torch.ones(2, OBS_DIM)
    signs[0, xs] = -1
    signs[1, [i + 1 for i in xs]] = -1          # every y follows its x
    return signs


def mirror(obs, prev, act, signs):
    """Flip a batch of demonstrations at random: the game is symmetric, so it's 4x the data."""
    for axis, swap in ((0, [0, 3, 2, 1, 4, 5, 6]), (1, [2, 1, 0, 3, 4, 5, 6])):     # a <-> d, w <-> s
        if np.random.random() < 0.5:
            obs = obs * signs[axis]
            flip = torch.ones(ACT_DIM, device=obs.device)
            flip[N_KEYS + axis] = -1
            prev, act = prev[..., swap] * flip, act[..., swap] * flip
    return obs, prev, act


def blur(prev):
    """Previous aims off by ~15 degrees, and missing in 30% of windows. People
    turn so little that copying the last aim is right 87% of the time; blurred,
    it only tells which target they were on, and the angle has to come from the
    target itself."""
    angle = torch.atan2(prev[..., N_KEYS + 1], prev[..., N_KEYS]) + BLUR * torch.randn_like(prev[..., 0])
    known = (prev[..., N_KEYS:].abs().sum(-1) > 0) & (torch.rand_like(prev[:, :1, 0]) > HIDE)
    return torch.cat([prev[..., :N_KEYS], (torch.stack([angle.cos(), angle.sin()], -1) * known[..., None])], -1)


class Recordings:
    """Your recordings ("human") or the PPO bot's ("teacher"), as a loss."""

    def __init__(self, device, held_out=(), who="human"):
        self.demos = Demos(f"{DATA_DIR}/{who}", device)
        self.blur = blur if who == "human" else (lambda prev: prev)
        life = self.demos.life.cpu().numpy()
        self.train_ix = np.flatnonzero(~np.isin(life, held_out))
        self.val_ix = np.flatnonzero(np.isin(life, held_out))
        self.signs = mirror_signs().to(device)

    def loss(self, net, n):
        obs, prev, act, mask = self.demos.batch(np.random.choice(self.train_ix, n), net.context)
        obs, prev, act = mirror(obs, prev, act, self.signs)
        keys, aim = net.log_prob(net(obs, self.blur(prev)), act)
        return -((keys + aim) * mask).sum() / mask.sum()

    @torch.no_grad()
    def score(self, net):
        """Held-out: (movement + trigger log prob, aim log prob, share of aims within 10 degrees)."""
        obs, prev, act, mask = self.demos.batch(self.val_ix[::len(self.val_ix) // 512 + 1], net.context)
        out = net(obs, prev)
        keys, aim = net.log_prob(out, act)
        near = (net.sample(out, True)[..., N_KEYS:] * act[..., N_KEYS:]).sum(-1) > np.cos(np.radians(10))
        return [((x * mask).sum() / mask.sum()).item() for x in (keys, aim, near.float())]


def played_windows(at, alive, before, context):
    """The windows the bot played with: at[t, row] is the position decision t had
    in its memory. Covers the living rows from time `before` on, each once ->
    (first time, row, positions that count (W, context))."""
    t, row = np.nonzero(alive[before:])
    t += before
    pos = at[t, row].astype(int)
    windows, which = np.unique(np.stack([t - pos, row], 1), axis=0, return_inverse=True)
    mask = np.zeros((len(windows), context), bool)
    mask[which.ravel(), pos] = True
    return windows[:, 0], windows[:, 1], mask


def imitate(args, device):
    human = Recordings(device, args.held_out, args.data)
    net = TargetNet(args.d_model, args.layers, args.heads, args.context).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=args.steps, pct_start=0.1)
    for step in range(1, args.steps + 1):
        loss = human.loss(net, 256)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if args.progress and step % 50 == 0:
            with open(args.progress, "w") as f:
                f.write(f"{step}/{args.steps}\n")
        if step % 500 == 0 or step == args.steps:
            msg = f"step {step}  loss {loss.item():.3f}"
            if len(human.val_ix):
                net.eval()
                msg += "  held out: keys {:.3f}  aim {:.3f}  aim within 10 deg {:.0%}".format(*human.score(net))
                net.train()
            print(msg, flush=True)
    torch.save({"target_net": net.state_dict(), "config": net.config}, args.out)


class Opponent:
    """A saved TargetNet checkpoint that plays env rows `rows` as it would in a game."""

    def __init__(self, path, rows, device):
        self.net, self.rows, self.device = load_net(path).to(device), rows, device
        self.hist = History(len(rows), device, self.net.context, self.net.keep)
        self.prev = torch.zeros(len(rows), ACT_DIM, device=device)

    def act(self, obs, alive):
        """Action vectors; a dead tank's memory starts over."""
        alive = torch.as_tensor(alive, device=self.device)
        at = self.hist.push(torch.as_tensor(obs, device=self.device), self.prev, alive)
        out = self.net(*self.hist.x.split((OBS_DIM, ACT_DIM), -1))
        self.prev = self.net.sample({k: v[self.hist.rows, at] for k, v in out.items()}, temperature=TEMPERATURE)
        self.prev[~alive] = 0.0
        return self.prev.cpu().numpy()


def reinforce(args, device):
    # eval() everywhere: dropout would make the same action's probability change by itself.
    ck = torch.load(args.init or args.out if not os.path.isfile(args.out) else args.out, map_location=device)
    net = TargetNet(**{**ck.get("config", {}), "keep": args.keep}).to(device).eval()
    critic = nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                           nn.Linear(256, 1)).to(device)
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": args.lr},
                            {"params": critic.parameters(), "lr": 3e-4}])
    net.load_state_dict(ck["target_net"])
    steps = iteration = 0
    if "rl" in ck and os.path.isfile(args.out):
        critic.load_state_dict(ck["rl"]["critic"])
        opt.load_state_dict(ck["rl"]["opt"])
        steps, iteration = ck["rl"]["steps"], ck["rl"]["iteration"]
        print(f"Continuing {args.out} at {steps} steps")
    human = Recordings(device) if args.human else None

    env = VecBR(10, 4, seed=30_000_000 + steps, scripted=SCRIPTED, herders=args.herders,
                class_paths={i: CLASS_PATH for i in (*LEARNERS, *(PPO_BOTS if args.opponents else ()))},
                match_cls=DuelMatch if args.duels else LeagueMatch if args.opponents else KeysMatch)
    slot = np.arange(env.n) % 10
    mine, theirs = np.flatnonzero(np.isin(slot, LEARNERS)), np.flatnonzero(np.isin(slot, PPO_BOTS))
    ppo = None if args.opponents else load(latest_br_checkpoint())
    league = [Opponent(path, np.flatnonzero(slot == s), device) for path, s in zip(args.opponents or (), PPO_BOTS)]
    n, T, WARM = len(mine), args.rollout, net.context      # WARM: old rows kept as context
    buf = {k: np.zeros((WARM + T, n) + shape, np.float32) for k, shape in dict(
        obs=(OBS_DIM,), prev=(ACT_DIM,), act=(ACT_DIM,), smask=(), alive=(), start=(), reward=(),
        done=(), value=(), played=(), at=()).items()}
    hist = History(n, device, net.context, net.keep)
    to = lambda x: torch.as_tensor(x, device=device)
    prev, was_alive = np.zeros((n, ACT_DIM), np.float32), np.zeros(n, bool)
    state, recent, t0, steps0 = env.observe(), [], time.time(), steps
    try:
        while steps < args.steps:
            for v in buf.values():      # the end of the last rollout is context for this one
                v[:WARM] = v[-WARM:].copy()
            for t in range(WARM, WARM + T):
                obs, tmask, umask, smask, valid = state
                alive = valid[mine] > 0
                prev[~was_alive] = 0.0
                with torch.no_grad():
                    o = to(obs[mine])
                    at = hist.push(o, to(prev), to(alive))
                    out = {k: v[hist.rows, at] for k, v in net(*hist.x.split((OBS_DIM, ACT_DIM), -1)).items()}
                    act = net.sample(out)
                    played = sum(net.log_prob(out, act, to(smask[mine]))).cpu().numpy()
                    act, value = act.cpu().numpy(), critic(o)[:, 0].cpu().numpy()
                    acts = np.zeros((env.n, 7), np.float32)
                    acts[mine] = act
                    for bot in league:
                        acts[bot.rows] = bot.act(obs[bot.rows], valid[bot.rows] > 0)
                    if ppo:
                        a, _, _ = ppo.act(*(torch.as_tensor(x[theirs]) for x in (obs, tmask, umask, smask)))
                        acts[theirs] = actions_to_array(a)
                rewards, dones, episodes = env.step(acts)
                for k, v in dict(obs=obs[mine], prev=prev, act=act, smask=smask[mine], alive=alive,
                                 start=alive & ~was_alive, reward=rewards[mine], done=dones[mine],
                                 value=value, played=played, at=at.cpu().numpy()).items():
                    buf[k][t] = v
                recent += [e for e in episodes if e["slot"] in LEARNERS]
                prev = act.copy()
                was_alive = alive & (dones[mine] == 0)
                hist.len[to(~was_alive)] = 0
                state = env.observe()

            with torch.no_grad():
                last = critic(to(state[0][mine]))[:, 0].cpu().numpy()
            new = slice(WARM, None)
            adv = np.zeros_like(buf["reward"])
            adv[new] = gae(buf["reward"][new], buf["value"][new], buf["done"][new], last)
            first, row, mask = played_windows(buf["at"], buf["alive"], WARM, net.context)
            ix = np.minimum(first[:, None] + np.arange(net.context), WARM + T - 1)
            data = {k: to(v[ix, row[:, None]]) for k, v in
                    dict(buf, adv=adv, ret=adv + buf["value"]).items() if k not in ("alive", "start", "reward")}
            m = to(mask)
            with torch.no_grad():
                again = torch.cat([
                    sum(net.log_prob(net(data["obs"][w], data["prev"][w]), data["act"][w], data["smask"][w]))
                    for w in torch.arange(len(ix), device=device).split(256)])
                mismatch = (again - data["played"])[m].abs().max().item()       # should be rounding only
                a = data["adv"][m]
                data["adv"] = (data["adv"] - a.mean()) / (a.std() + 1e-8)

            kl, kls, bc = 0.0, [], torch.zeros(())
            for _ in range(args.epochs):
                kls = []
                for w in torch.randperm(len(ix), device=device).split(args.minibatch):
                    obs, prev_act, on = data["obs"][w], data["prev"][w], m[w]
                    d = {k: v[w][on] for k, v in data.items()}
                    loss = 0.5 * ((critic(d["obs"])[..., 0] - d["ret"]) ** 2).mean()
                    if iteration >= CRITIC_WARMUP and kl < TARGET_KL:
                        out = {k: v[on] for k, v in net(obs, prev_act).items()}
                        diff = (sum(net.log_prob(out, d["act"], d["smask"])) - d["played"]).clamp(-5, 5)
                        ratio = diff.exp()
                        surrogate = torch.min(ratio * d["adv"], ratio.clamp(1 - CLIP, 1 + CLIP) * d["adv"])
                        bc = human.loss(net, 64) if human else bc
                        loss = loss - surrogate.mean() - args.entropy * net.entropy(out).mean() + args.human * bc
                        kls.append((ratio - 1 - diff).mean().item())
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"loss is {loss.item()}; {args.out} still holds the last good round")
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    opt.step()
                kl = np.mean(kls) if kls else kl

            alive = buf["alive"][new] > 0
            steps += int(alive.sum())
            iteration += 1
            torch.save({"target_net": net.state_dict(), "config": net.config, "rl": dict(
                critic=critic.state_dict(), opt=opt.state_dict(), steps=steps, iteration=iteration)}, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
            if args.progress:
                with open(args.progress, "w") as f:
                    f.write(f"{min(steps, args.steps)}/{args.steps}\n")
            recent = recent[-600:]
            avg = lambda k: np.mean([e[k] for e in recent]) if recent else np.nan      # no match over yet
            ev = 1 - (data["ret"] - data["value"])[m].pow(2).mean() / data["ret"][m].var()
            on_screen, backs_off, outside, _ = style(buf["obs"][new][alive])
            print(f"steps {steps}  {(steps - steps0) / (time.time() - t0):.0f}/s  place {avg('placement'):.2f}"
                  f"  kills {avg('kills'):.2f}  level {avg('level'):.1f}  return {avg('return'):.1f}"
                  f"  enemy on screen {on_screen:.0%}  backs off {backs_off:.0%}  outside {outside:.1%}"
                  f"  kl {kl:.4f}  ev {ev.item():.2f}  human {bc.item():.2f}  mismatch {mismatch:.3f}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["imitate", "rl"])
    p.add_argument("--out", default=OUT)
    p.add_argument("--steps", type=int, help="imitate: updates (default 600); rl: total decisions (default 10M)")
    p.add_argument("--held-out", type=int, nargs="*", default=[], help="imitate: lives to only score on")
    p.add_argument("--data", choices=["human", "teacher"], default="human", help="imitate: whose play")
    p.add_argument("--d-model", type=int, default=128, help="imitate: network size (rl keeps the checkpoint's)")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--context", type=int, default=CONTEXT, help="decisions of memory, 15 a second")
    p.add_argument("--keep", type=int, default=10, help="rl: see model.TargetNet")
    p.add_argument("--rollout", type=int, default=128, help="rl: decisions per tank between updates")
    p.add_argument("--epochs", type=int, default=3, help="rl: passes over each rollout")
    p.add_argument("--minibatch", type=int, default=256, help="rl: windows per update")
    p.add_argument("--init", help="rl: start --out from this checkpoint if it doesn't exist yet")
    p.add_argument("--opponents", nargs=len(PPO_BOTS), metavar="CKPT",
                   help="rl: newer transformer bots to train against instead of the PPO bot")
    p.add_argument("--duels", action="store_true", help="rl: half the worlds only play final 1v1s (needs --opponents)")
    p.add_argument("--herders", type=int, default=2, choices=range(3), help="rl: scripted bots that herd")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--human", type=float, default=0.05, help="rl: weight of imitating your recordings")
    p.add_argument("--entropy", type=float, default=0.003)
    p.add_argument("--progress", metavar="FILE", help="keep steps done/total in this file")
    args = p.parse_args()
    if FFA:
        raise SystemExit("The rewards here are for battle royale; run without AUTODIEP_MODE=ffa")
    if args.duels and not args.opponents:
        p.error("--duels needs --opponents")
    torch.manual_seed(0)
    np.random.seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    args.steps = args.steps or (600 if args.stage == "imitate" else 10_000_000)
    (imitate if args.stage == "imitate" else reinforce)(args, device)
