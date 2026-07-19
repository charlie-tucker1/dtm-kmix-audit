"""Train the paper-replication 4-step DTM+ACP on Fashion-MNIST (all 10 classes).

Config matches figures/chain_depth_ablation/train_and_plot_fig5c_lower.py with
grid_side_len=60 (the ~25% visible-fraction sweet spot) and schedule_factor=1
(training warmup 400, steps_per_sample 8, generation warmup 800).

Run from the repo root with the project venv active:
    python dtm/train_dtm_fmnist.py
"""

import csv
import os
import time

from thrmlDenoising.DTM import DTM
from thrmlDenoising.utils import make_cfg

GRID = 60
FACTOR = 1
N_EPOCHS = 20
DESCRIPT = f"fmnist_dtm4_acp_grid{GRID}_f{FACTOR}"

cfg = make_cfg(
    exp=dict(seed=1, descriptor=DESCRIPT),
    data=dict(dataset_name="fashion_mnist", target_classes=tuple(range(10))),
    graph=dict(
        graph_preset_architecture=int(f"{GRID}12"),
        num_label_spots=10,
        grayscale_levels=1,
        torus=True,
    ),
    sampling=dict(
        batch_size=400,
        n_samples=50,
        steps_per_sample=8 * FACTOR,
        steps_warmup=400 * FACTOR,
        training_beta=1.0,
    ),
    generation=dict(
        generation_beta_start=0.8,
        generation_beta_end=1.2,
        steps_warmup=800 * FACTOR,
    ),
    diffusion_schedule=dict(num_diffusion_steps=4, kind="log", diffusion_offset=0.15),
    diffusion_rates=dict(image_rate=0.9, label_rate=0.2),
    optim=dict(
        momentum=0.9,
        b2_adam=0.999,
        step_learning_rates=(0.022,),
        n_epochs_for_lrd=20,
        alpha_cosine_decay=0.2,
    ),
    cp=dict(adaptive_cp=True, adaptive_threshold=0.016),
)

if __name__ == "__main__":
    t0 = time.time()
    dtm = DTM(cfg)
    print(f"[train] DTM constructed in {time.time() - t0:.1f}s", flush=True)
    dtm.train(N_EPOCHS, 1)
    print(f"[train] total wall time {time.time() - t0:.1f}s", flush=True)

    # dump per-epoch metrics alongside the run
    out_csv = f"dtm/{DESCRIPT}_metrics.csv"
    os.makedirs("dtm", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        n_steps = cfg.diffusion_schedule.num_diffusion_steps
        w.writerow(
            ["epoch_idx"]
            + [f"autocorr_step_{i}" for i in range(n_steps)]
            + ["free_fid", "clamped_fid"]
        )
        free = dtm.fids_dict.get("free", [])
        clamped = dtm.fids_dict.get("clamped", [])
        for e in range(max(len(free), len(clamped))):
            row = [e]
            row += [dtm.steps[i].autocorrelations.get(e, "") for i in range(n_steps)]
            row += [free[e] if e < len(free) else "", clamped[e] if e < len(clamped) else ""]
            w.writerow(row)
    print(f"[train] metrics -> {out_csv}", flush=True)
