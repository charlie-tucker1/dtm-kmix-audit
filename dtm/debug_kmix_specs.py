"""Diff the original loaded generation spec vs kmix_sweep's rebuilt spec.

Rebuilds at K=800/anneal — the exact original configuration — so every
per_block_interactions array should match to the bit. Any diff is the bug.

Run on CPU: JAX_PLATFORMS=cpu python dtm/debug_kmix_specs.py <model_saving_dir> <epoch>
"""

import sys

import jax.numpy as jnp
import jax.tree_util as jtu

from thrmlDenoising.DTM import DTM

sys.path.insert(0, "dtm")
from kmix_sweep import rebuild_generation_specs

base, epoch = sys.argv[1], int(sys.argv[2])
dtm = DTM.load(base, epoch=epoch)

new_steps, sched = rebuild_generation_specs(dtm, 800, "anneal")

for i, (old, new) in enumerate(zip(dtm.steps, new_steps)):
    for prog_name in ("program_free", "program_conditioned"):
        po = getattr(old.generation_spec, prog_name)
        pn = getattr(new.generation_spec, prog_name)
        lo = jtu.tree_leaves(po.per_block_interactions)
        ln = jtu.tree_leaves(pn.per_block_interactions)
        if len(lo) != len(ln):
            print(f"step {i} {prog_name}: LEAF-COUNT MISMATCH {len(lo)} vs {len(ln)}")
            continue
        diffs = []
        for a, b in zip(lo, ln):
            if a.shape != b.shape:
                diffs.append(f"shape {a.shape} vs {b.shape}")
            else:
                d = float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))
                if d > 0:
                    diffs.append(f"maxdiff {d:.4g}")
        n_bad = len(diffs)
        status = "OK" if n_bad == 0 else f"{n_bad}/{len(lo)} arrays differ: {diffs[:4]}"
        print(f"step {i} {prog_name}: {status}")

    # betas parity
    bo = old.generation_spec.beta_schedule
    bn = new.generation_spec.beta_schedule
    same_b = bo.shape == bn.shape and bool(jnp.all(bo == bn))
    print(f"step {i} betas: orig {bo.shape} new {bn.shape} equal={same_b} "
          f"orig[0]={float(bo[0]):.3f} orig[-1]={float(bo[-1]):.3f}")
    so = old.generation_spec.schedule
    print(f"step {i} orig schedule: warmup={so.n_warmup} n_samples={so.n_samples} sps={so.steps_per_sample}")
