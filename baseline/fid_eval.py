"""Evaluate exported baseline samples with the SAME frozen FID protocol as the DTM.

Protocol (identical to thrmlDenoising training-time eval):
  jax-fid InceptionV3 (pretrained pickle), 28->256 bilinear+antialias resize,
  gray tiled to 3ch, 2x-1 scaling, reference stats = bw_fashion_mnist_train.npz
  (full binarized train set), 5120 generated images.

Usage:
    python baseline/fid_eval.py baseline/out/ddpm_samples_S*.npy
"""

import csv
import glob
import os
import sys

import numpy as np

import thrmlDenoising
from thrmlDenoising.fid.fid import bootstrap_fid_fn

REF = os.path.join(
    os.path.dirname(os.path.abspath(thrmlDenoising.__file__)),
    "fid",
    "precomputed_stats",
    "bw_fashion_mnist_train.npz",
)


def main(patterns):
    paths = []
    for p in patterns:
        paths.extend(glob.glob(p))
    paths = sorted(set(paths))
    assert paths, f"no files match {patterns}"
    rows = []
    for p in paths:
        imgs = np.load(p).astype(np.float32)
        assert imgs.ndim == 2 and imgs.shape[1] == 784, imgs.shape
        fid, _, _ = bootstrap_fid_fn(imgs, REF)
        rows.append(dict(file=os.path.basename(p), n=imgs.shape[0], fid=fid))
        print(f"{os.path.basename(p):40s} n={imgs.shape[0]}  FID={fid:.2f}", flush=True)
    out = os.path.join(os.path.dirname(paths[0]), "baseline_fids.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "n", "fid"])
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["baseline/out/ddpm_samples_S*.npy"])
