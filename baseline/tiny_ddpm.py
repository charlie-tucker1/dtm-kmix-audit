"""Tiny class-conditional DDPM baseline on binarized Fashion-MNIST (torch).

Purpose: the honest same-GPU comparison point for the DTM energy study.
Matches the DTM's data domain exactly: 28x28, binarize at >0.1, all 10 classes,
class-conditional generation, 512 images/class = 5120 samples.

Outputs per sampling-step count S in SAMPLE_STEPS:
  baseline/out/ddpm_samples_S{S}.npy      (5120, 784) float32 in [0,1], thresholded binary
  baseline/out/ddpm_samples_S{S}_cont.npy (5120, 784) float32 in [0,1], continuous
  baseline/out/ddpm_timing.csv            wall-clock windows for energy join

FID is computed separately (baseline/fid_eval.py) with the same frozen jax-fid
protocol used for the DTM, on the thresholded binary samples.

Usage:
    python baseline/tiny_ddpm.py train      # ~10-20 min on GPU
    python baseline/tiny_ddpm.py sample     # all step counts + timing csv
"""

import csv
import gzip
import math
import os
import struct
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda"
T_TRAIN = 400
SAMPLE_STEPS = [5, 10, 20, 50, 100]
BATCH = 256
EPOCHS = int(os.environ.get("DDPM_EPOCHS", "30"))
LR = 2e-4
N_PER_CLASS = 512
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
CKPT = os.path.join(OUT_DIR, "tiny_ddpm.pt")


# ---------------- data ----------------
def load_fmnist_binary():
    base = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
    d = "datasets/fashion_mnist"
    os.makedirs(d, exist_ok=True)
    f = "train-images-idx3-ubyte.gz"
    lf = "train-labels-idx1-ubyte.gz"
    for name in (f, lf):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            print(f"downloading {name}")
            urllib.request.urlretrieve(base + name, p)
    with gzip.open(os.path.join(d, f), "rb") as fh:
        magic, n, r, c = struct.unpack(">IIII", fh.read(16))
        x = np.frombuffer(fh.read(), dtype=np.uint8).reshape(n, r, c)
    with gzip.open(os.path.join(d, lf), "rb") as fh:
        struct.unpack(">II", fh.read(8))
        y = np.frombuffer(fh.read(), dtype=np.uint8)
    xb = (x.astype(np.float32) / 255.0 > 0.1).astype(np.float32)  # same threshold as DTM
    return xb, y.astype(np.int64)


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Linear(128, cout)
        self.norm1 = nn.GroupNorm(8, cout)
        self.norm2 = nn.GroupNorm(8, cout)

    def forward(self, x, emb):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.emb(emb)[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return h


class TinyUNet(nn.Module):
    """~1.6M params: 28 -> 14 -> 7 with skip connections."""

    def __init__(self, ch=64):
        super().__init__()
        self.time_emb = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.class_emb = nn.Embedding(10, 128)
        self.down1 = Block(1, ch)
        self.down2 = Block(ch, ch * 2)
        self.mid = Block(ch * 2, ch * 2)
        self.up1 = Block(ch * 4, ch)
        self.up2 = Block(ch * 2, ch)
        self.out = nn.Conv2d(ch, 1, 1)

    @staticmethod
    def timestep_embedding(t, dim=64):
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, x, t, y):
        emb = self.time_emb(self.timestep_embedding(t)) + self.class_emb(y)
        d1 = self.down1(x, emb)                          # 28, ch
        d2 = self.down2(F.avg_pool2d(d1, 2), emb)        # 14, 2ch
        m = self.mid(F.avg_pool2d(d2, 2), emb)           # 7, 2ch
        u1 = F.interpolate(m, scale_factor=2)            # 14
        u1 = self.up1(torch.cat([u1, d2], 1), emb)       # 14, ch
        u2 = F.interpolate(u1, scale_factor=2)           # 28
        u2 = self.up2(torch.cat([u2, d1], 1), emb)       # 28, ch
        return self.out(u2)


# ---------------- diffusion ----------------
def make_schedule(T=T_TRAIN):
    betas = torch.linspace(1e-4, 0.02, T)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)
    return betas, alphas, abar


def train():
    os.makedirs(OUT_DIR, exist_ok=True)
    x, y = load_fmnist_binary()
    x = torch.from_numpy(x).unsqueeze(1) * 2 - 1  # {-1,+1}
    y = torch.from_numpy(y)
    model = TinyUNet().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    _, _, abar = make_schedule()
    abar = abar.to(DEVICE)

    n = x.shape[0]
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            xb = x[idx].to(DEVICE)
            yb = y[idx].to(DEVICE)
            t = torch.randint(0, T_TRAIN, (xb.shape[0],), device=DEVICE)
            noise = torch.randn_like(xb)
            a = abar[t][:, None, None, None]
            xt = a.sqrt() * xb + (1 - a).sqrt() * noise
            pred = model(xt, t, yb)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"epoch {ep:3d}  loss {np.mean(losses):.4f}  ({time.time()-t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), CKPT)
    print(f"saved {os.path.relpath(CKPT)}")


@torch.no_grad()
def ddim_sample(model, n_steps, y, batch):
    """Deterministic DDIM with n_steps out of T_TRAIN."""
    _, _, abar = make_schedule()
    abar = abar.to(DEVICE)
    ts = torch.linspace(T_TRAIN - 1, 0, n_steps).long().to(DEVICE)
    x = torch.randn(batch, 1, 28, 28, device=DEVICE)
    for i in range(n_steps):
        t = ts[i]
        at = abar[t]
        eps = model(x, t.repeat(batch), y)
        x0 = (x - (1 - at).sqrt() * eps) / at.sqrt()
        x0 = x0.clamp(-1, 1)
        if i < n_steps - 1:
            at_next = abar[ts[i + 1]]
            x = at_next.sqrt() * x0 + (1 - at_next).sqrt() * eps
        else:
            x = x0
    return (x + 1) / 2  # [0,1]


def sample():
    model = TinyUNet().to(DEVICE)
    model.load_state_dict(torch.load(CKPT))
    model.eval()
    timing_rows = []
    for S in SAMPLE_STEPS:
        # warm-up/compile pass excluded from timing
        _ = ddim_sample(model, S, torch.zeros(8, dtype=torch.long, device=DEVICE), 8)
        torch.cuda.synchronize()
        t0 = time.time()
        outs = []
        for cls in range(10):
            y = torch.full((N_PER_CLASS,), cls, dtype=torch.long, device=DEVICE)
            imgs = ddim_sample(model, S, y, N_PER_CLASS)
            outs.append(imgs.cpu().numpy())
        torch.cuda.synchronize()
        t1 = time.time()
        cont = np.concatenate(outs, 0).reshape(-1, 784)
        binary = (cont > 0.5).astype(np.float32)
        np.save(os.path.join(OUT_DIR, f"ddpm_samples_S{S}.npy"), binary)
        np.save(os.path.join(OUT_DIR, f"ddpm_samples_S{S}_cont.npy"), cont)
        timing_rows.append(
            dict(steps=S, n_images=cont.shape[0], t_start=t0, t_end=t1, wall_s=t1 - t0)
        )
        print(f"S={S:4d}: {cont.shape[0]} imgs in {t1-t0:.1f}s", flush=True)
    with open(os.path.join(OUT_DIR, "ddpm_timing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys()))
        w.writeheader()
        w.writerows(timing_rows)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    if mode == "train":
        train()
    elif mode == "sample":
        sample()
    else:
        raise SystemExit("usage: tiny_ddpm.py [train|sample]")
