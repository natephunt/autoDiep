"""Behavioral cloning: train the transformer to press what the demonstrator pressed.

    ./venv/bin/python -m rlTransformer.train                       # from scratch, on the teacher's data
    ./venv/bin/python -m rlTransformer.train --data human --init checkpoints/transformer_br.pt \
        --lr 2e-4 --steps 400 --out checkpoints/transformer_me.pt  # then learn your movement

Human data only teaches movement, blended with the base's (--share). People
hold keys and stay on one target for so long that copying their previous
action predicts 94% of their keys: a net that sees it learns to repeat itself,
and one that doesn't can't tell which target they were aiming at.
"""

import argparse
import glob
import time

import numpy as np
import torch
import torch.nn.functional as F

from rl.br_env import OBS_DIM

from .model import CHECKPOINT, CONTEXT, DATA_DIR, N_KEYS, N_MOVE, ActionTransformer

AIM_WEIGHT = 10.0   # 1 - cos is tiny for small angles (5 degrees = 0.004)


class Demos:
    def __init__(self, folder, device, hide_prev=False):
        files = [np.load(f) for f in sorted(glob.glob(f"{folder}/*.npz"))]
        if not files:
            raise SystemExit(f"No demonstrations in {folder} (see rlTransformer/data.py)")
        cat = lambda k: np.concatenate([f[k] for f in files])
        obs, act, start = cat("obs"), cat("act"), cat("start")
        prev = np.roll(act, 1, 0)
        prev[start] = 0.0
        if hide_prev:
            prev[:] = 0.0
        life = np.cumsum(start)
        held_out = life % 20 == 0       # every 20th life is validation
        self.train_ix, self.val_ix = np.flatnonzero(~held_out), np.flatnonzero(held_out)
        self.obs, self.act, self.prev, self.life = (
            torch.as_tensor(x, device=device) for x in (obs, act, prev, life))

    def batch(self, first, context=CONTEXT):
        """Windows starting at rows `first`; `mask` is 0 past the end of the life."""
        ix = torch.as_tensor(first, device=self.obs.device)[:, None] + torch.arange(
            context, device=self.obs.device)
        past_end = ix >= len(self.obs)
        ix = ix.clamp(max=len(self.obs) - 1)
        mask = (self.life[ix] == self.life[ix[:, :1]]) & ~past_end
        return self.obs[ix].float(), self.prev[ix], self.act[ix], mask.float()


def losses(net, obs, prev, act, mask, n_keys=N_KEYS):
    """Key loss, aim loss (1 - cosine), share of keys right, share of aims within 5 degrees."""
    logits, aim = net(obs, prev)
    logits = logits[..., :n_keys]
    keys, cos = act[..., :n_keys], (aim * act[..., N_KEYS:]).sum(-1)
    mean = lambda x: (x * mask).sum() / mask.sum()
    return (mean(F.binary_cross_entropy_with_logits(logits, keys, reduction="none").mean(-1)),
            mean(1 - cos),
            mean(((logits > 0) == (keys > 0.5)).float().mean(-1)),
            mean((cos > np.cos(np.radians(5))).float()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["teacher", "human"], default="teacher")
    p.add_argument("--init", help="base checkpoint (needed with --data human)")
    p.add_argument("--share", type=float, default=0.5,
                   help="human data: how much of the movement is the human's, 0-1 (higher = more aggressive)")
    p.add_argument("--out", default=CHECKPOINT)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    args = p.parse_args()
    human = args.data == "human"
    if human and not args.init:
        p.error("--data human needs --init, the base model that aims and shoots")
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    demos = Demos(f"{DATA_DIR}/{args.data}", device, hide_prev=human)
    net = ActionTransformer().to(device)
    if args.init:
        base = torch.load(args.init, map_location=device)["model"]
        net.load_state_dict(base)
    if human:       # disconnect the previous action, so it can stay connected for the base's half
        net.embed.weight.data[:, OBS_DIM:] = 0.0
    print(f"{len(demos.obs)} decisions, {sum(x.numel() for x in net.parameters())} parameters, {device}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    val_ix = rng.permutation(demos.val_ix)[:4096]
    n_keys = N_MOVE if human else N_KEYS
    t0 = time.time()
    for step in range(1, args.steps + 1):
        keys, aim, _, _ = losses(net, *demos.batch(rng.choice(demos.train_ix, args.batch)), n_keys)
        opt.zero_grad()
        (keys if human else keys + AIM_WEIGHT * aim).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            msg = f"step {step}  train keys {keys.item():.3f} aim {aim.item():.4f}"
            if len(val_ix):      # fewer than 20 lives: nothing held out
                net.eval()
                with torch.no_grad():
                    v = np.mean([[x.item() for x in losses(net, *demos.batch(ix), n_keys)]
                                 for ix in np.array_split(val_ix, max(1, len(val_ix) // 512))], 0)
                net.train()
                msg += (f"  val keys {v[0]:.3f} aim {v[1]:.4f}  keys right {v[2]:.1%}"
                        f"  aim within 5 deg {v[3]:.1%}")
            print(f"{msg}  {time.time() - t0:.0f}s", flush=True)
            ck = {"model": net.state_dict()}
            if human:
                ck = {"model": base, "legs": net.state_dict(), "share": args.share}
            torch.save(ck, args.out)
