"""Behavioral cloning: train the transformer to press what the demonstrator pressed.

    ./venv/bin/python -m rlTransformer.train                       # from scratch, on the teacher's data
    ./venv/bin/python -m rlTransformer.train --data human --init checkpoints/transformer_br.pt \
        --lr 3e-5 --steps 1000 --out checkpoints/transformer_me.pt # then fine-tune on your own play
"""

import argparse
import glob
import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import CHECKPOINT, CONTEXT, DATA_DIR, N_KEYS, ActionTransformer

AIM_WEIGHT = 10.0   # 1 - cos is tiny for small angles (5 degrees = 0.004)


class Demos:
    def __init__(self, folder, device):
        files = [np.load(f) for f in sorted(glob.glob(f"{folder}/*.npz"))]
        if not files:
            raise SystemExit(f"No demonstrations in {folder} (see rlTransformer/data.py)")
        cat = lambda k: np.concatenate([f[k] for f in files])
        obs, act, start = cat("obs"), cat("act"), cat("start")
        prev = np.roll(act, 1, 0)
        prev[start] = 0.0
        life = np.cumsum(start)
        held_out = life % 20 == 0       # every 20th life is validation
        self.train_ix, self.val_ix = np.flatnonzero(~held_out), np.flatnonzero(held_out)
        self.obs, self.act, self.prev, self.life = (
            torch.as_tensor(x, device=device) for x in (obs, act, prev, life))

    def batch(self, first):
        """Windows starting at rows `first`; `mask` is 0 past the end of the life."""
        ix = torch.as_tensor(first, device=self.obs.device)[:, None] + torch.arange(
            CONTEXT, device=self.obs.device)
        past_end = ix >= len(self.obs)
        ix = ix.clamp(max=len(self.obs) - 1)
        mask = (self.life[ix] == self.life[ix[:, :1]]) & ~past_end
        return self.obs[ix].float(), self.prev[ix], self.act[ix], mask.float()


def losses(net, obs, prev, act, mask):
    """Key loss, aim loss (1 - cosine), share of keys right, share of aims within 5 degrees."""
    logits, aim = net(obs, prev)
    keys, cos = act[..., :N_KEYS], (aim * act[..., N_KEYS:]).sum(-1)
    mean = lambda x: (x * mask).sum() / mask.sum()
    return (mean(F.binary_cross_entropy_with_logits(logits, keys, reduction="none").mean(-1)),
            mean(1 - cos),
            mean(((logits > 0) == (keys > 0.5)).float().mean(-1)),
            mean((cos > np.cos(np.radians(5))).float()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["teacher", "human"], default="teacher")
    p.add_argument("--init", help="checkpoint to fine-tune")
    p.add_argument("--out", default=CHECKPOINT)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    args = p.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    demos = Demos(f"{DATA_DIR}/{args.data}", device)
    net = ActionTransformer().to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device)["model"])
    print(f"{len(demos.obs)} decisions, {sum(x.numel() for x in net.parameters())} parameters, {device}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    val_ix = rng.permutation(demos.val_ix)[:4096]
    t0 = time.time()
    for step in range(1, args.steps + 1):
        keys, aim, _, _ = losses(net, *demos.batch(rng.choice(demos.train_ix, args.batch)))
        opt.zero_grad()
        (keys + AIM_WEIGHT * aim).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            msg = f"step {step}  train keys {keys.item():.3f} aim {aim.item():.4f}"
            if len(val_ix):      # fewer than 20 lives: nothing held out
                net.eval()
                with torch.no_grad():
                    v = np.mean([[x.item() for x in losses(net, *demos.batch(ix))]
                                 for ix in np.array_split(val_ix, max(1, len(val_ix) // 512))], 0)
                net.train()
                msg += (f"  val keys {v[0]:.3f} aim {v[1]:.4f}  keys right {v[2]:.1%}"
                        f"  aim within 5 deg {v[3]:.1%}")
            print(f"{msg}  {time.time() - t0:.0f}s", flush=True)
            torch.save({"model": net.state_dict()}, args.out)
