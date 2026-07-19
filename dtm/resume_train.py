"""Resume DTM training from a saved epoch checkpoint.

Loads weights/biases/opt_state from run 2 epoch 5 and continues training.
LR schedule position rides along inside opt_state; ACP lambda re-adapts from
measured autocorrelation within an epoch or two (its state is not serialized).

Usage: python dtm/resume_train.py <model_saving_dir> <epoch> <n_more_epochs> [cp_seed]

cp_seed: optional initial correlation-penalty per stage. ACP's lambda state is
not serialized, so resuming a mature model with the default 0.0 lets mixing
degrade for many epochs while the multiplicative adaptation crawls up from
cp_min=0.001. Seed it near the working level instead; overshoot decays fast.
"""

import csv
import sys
import time
from dataclasses import replace

from thrmlDenoising.DTM import DTM

base, epoch, n_more = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cp_seed = float(sys.argv[4]) if len(sys.argv) > 4 else None

t0 = time.time()
dtm = DTM.load(base, epoch=epoch)
if cp_seed is not None:
    dtm.cfg = replace(dtm.cfg, cp=replace(dtm.cfg.cp, correlation_penalty=(cp_seed,)))
    print(f"[resume] seeded correlation_penalty = {cp_seed}", flush=True)
print(f"[resume] loaded epoch {epoch} from {base} in {time.time()-t0:.1f}s", flush=True)

dtm.train(n_more, 1)
print(f"[resume] done, total wall {time.time()-t0:.1f}s", flush=True)

out_csv = f"dtm/resume_from_e{epoch}_metrics.csv"
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    n_steps = len(dtm.steps)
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
print(f"[resume] metrics -> {out_csv}", flush=True)
