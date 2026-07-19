"""K_mix-vs-FID frontier for a trained DTM — the audit of Extropic's energy claim.

The TSU energy model E = T * K_mix * N_cells * E_cell (arXiv:2510.23972, Eq. 12)
uses K_mix = 250 at implicit fixed beta. But the actual generation code uses
600-2400 warmup sweeps WITH beta annealing 0.8->1.2 (annealing absent from the
hardware analysis). This sweep measures FID as a function of K under BOTH
regimes, under the frozen FID protocol (jax-fid InceptionV3, 28->256 bilinear,
bw_fashion_mnist_train.npz reference, 5120 images/point):

  - anneal:   beta linspace(0.8, 1.2, K)   (what the code/paper figures do)
  - fixed:    beta == 1.0 for all K sweeps (what the energy model assumes)
  - fixed_hi: beta == 1.2 for all K sweeps (the anneal's endpoint, held constant)

The beta schedule is baked into each stage's sampler at construction with
len(betas) == n_warmup asserted, so we rebuild every step's
BinomialIsingGenerationSpec per (K, beta-mode).

Usage:
    python dtm/kmix_sweep.py <model_saving_dir> <epoch> [out_csv] [beta_modes]
    (beta_modes: comma-separated subset of anneal,fixed,fixed_hi;
     default anneal,fixed)
"""

import csv
import os
import sys
import time

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

from thrml.block_sampling import SamplingSchedule
from thrmlDenoising.DTM import DTM
from thrmlDenoising.fid.fid import bootstrap_fid_fn
from thrmlDenoising.sampling_specs import (
    BinomialIsingGenerationSpec,
    get_new_per_block_interactions,
)

# 800 first: (anneal, free, 800) is the anchor row — it must reproduce the
# training-eval FID for this checkpoint or the sweep aborts.
K_VALUES = [800, 12, 25, 50, 100, 200, 250, 400, 1600, 3200]
ANCHOR_FID_MAX = 60.0
BETA_MODES = ("anneal", "fixed")
GEN_MODES = (True, False)  # free, clamped
IMAGES_PER_DIGIT = 512  # frozen protocol: 512 x 10 classes = 5120 images
SEED = 1234


def rebuild_generation_specs(dtm, k_warmup: int, beta_mode: str):
    """Return a new steps list whose generation specs use exactly k_warmup
    sweeps and the requested beta schedule."""
    if beta_mode == "anneal":
        betas = jnp.linspace(0.8, 1.2, k_warmup)
    elif beta_mode == "fixed":
        betas = jnp.full((k_warmup,), 1.0)
    elif beta_mode == "fixed_hi":
        # anneal's terminal temperature, held constant: separates "schedule
        # shape matters" from "final beta matters"
        betas = jnp.full((k_warmup,), 1.2)
    else:
        raise ValueError(beta_mode)
    # steps_per_sample=-1 mirrors the original generating schedule exactly
    schedule = SamplingSchedule(n_warmup=k_warmup, n_samples=1, steps_per_sample=-1)

    new_steps = []
    for step in dtm.steps:
        spec = step.generation_spec
        n_out = len(spec.image_output_blocks) + len(spec.label_output_blocks)
        free_blocks = spec.program_free.gibbs_spec.free_blocks
        hidden_blocks = free_blocks[n_out:]
        new_spec = BinomialIsingGenerationSpec(
            step.model,
            spec.input_block,
            spec.image_output_blocks,
            spec.label_output_blocks,
            hidden_blocks,
            schedule,
            betas,
        )
        # The constructor derives interactions from model.factors, which after
        # DTM.load still reflect construction-time random weights (load patches
        # the existing specs' per_block_interactions, never model.factors).
        # Resync from the trained weights exactly like DTM.load does.
        new_spec = eqx.tree_at(
            lambda gs: (
                gs.program_free.per_block_interactions,
                gs.program_conditioned.per_block_interactions,
            ),
            new_spec,
            (
                get_new_per_block_interactions(
                    new_spec.program_free, step.model.weights, step.model.biases
                ),
                get_new_per_block_interactions(
                    new_spec.program_conditioned, step.model.weights, step.model.biases
                ),
            ),
        )
        new_steps.append(eqx.tree_at(lambda s: s.generation_spec, step, new_spec))
    return new_steps, schedule


def gen_final_images(dtm, key, free: bool, batch_size: int, schedule):
    all_images, _ = dtm._run_denoising(key, free, batch_size, schedule)
    n_digits = dtm.one_hot_target_labels.shape[0]
    x = all_images[-1]  # final (cleanest) stage output
    assert x.shape[2] == 1  # n_samples == 1
    final = jnp.array(x[:, :, -1, :], dtype=jnp.float32) / dtm.n_grayscale_levels
    assert final.shape == (n_digits, batch_size, dtm.n_image_pixels)
    return final


def main(base_path: str, epoch: int, out_csv: str, beta_modes=BETA_MODES):
    print(f"[kmix] loading DTM from {base_path} epoch {epoch}", flush=True)
    dtm = DTM.load(base_path, epoch=epoch)
    orig_steps = dtm.steps

    import thrmlDenoising

    ref_stats = os.path.join(
        os.path.dirname(os.path.abspath(thrmlDenoising.__file__)),
        "fid",
        "precomputed_stats",
        "bw_fashion_mnist_train.npz",
    )
    assert os.path.exists(ref_stats), ref_stats

    key = jr.PRNGKey(SEED)
    rows = []
    fieldnames = [
        "beta_mode",
        "gen_mode",
        "k_warmup",
        "fid",
        "n_images",
        "t_gen_start",
        "t_gen_end",
        "gen_wall_s",
        "fid_wall_s",
    ]
    for beta_mode in beta_modes:
        for k in K_VALUES:
            dtm.steps, schedule = rebuild_generation_specs(dtm, k, beta_mode)
            for free in GEN_MODES:
                mode = "free" if free else "clamped"
                key, gk = jr.split(key)
                t0 = time.time()
                imgs = gen_final_images(dtm, gk, free, IMAGES_PER_DIGIT, schedule)
                imgs.block_until_ready()
                t_gen = time.time()
                fid, _, _ = bootstrap_fid_fn(
                    imgs.reshape(-1, dtm.n_image_pixels), ref_stats
                )
                t_fid = time.time()
                rows.append(
                    dict(
                        beta_mode=beta_mode,
                        gen_mode=mode,
                        k_warmup=k,
                        fid=fid,
                        n_images=int(imgs.shape[0] * imgs.shape[1]),
                        t_gen_start=t0,
                        t_gen_end=t_gen,
                        gen_wall_s=t_gen - t0,
                        fid_wall_s=t_fid - t_gen,
                    )
                )
                print(
                    f"[kmix] {beta_mode:6s} {mode:7s} K={k:5d}: "
                    f"FID={fid:7.2f}  gen={t_gen - t0:6.1f}s",
                    flush=True,
                )
                if beta_mode == "anneal" and k == 800 and fid > ANCHOR_FID_MAX:
                    print(
                        f"[kmix] ANCHOR FAILED: anneal K=800 {mode} FID {fid:.1f} "
                        f"> {ANCHOR_FID_MAX} (training eval ~33/29) — aborting",
                        flush=True,
                    )
                    sys.exit(1)
                with open(out_csv, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(rows)
    dtm.steps = orig_steps
    print(f"[kmix] done -> {out_csv}", flush=True)


if __name__ == "__main__":
    base = sys.argv[1]
    ep = int(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else "dtm/kmix_frontier.csv"
    modes = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else BETA_MODES
    main(base, ep, out, modes)
