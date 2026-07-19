"""Join K_mix frontier + power logs + baseline results into the final energy study.

Inputs (produced by other stages):
  dtm/kmix_frontier*.csv         beta_mode, gen_mode, k_warmup, fid, t_gen_start/end, ...
  dtm/logs/power_resume.csv[.gz] t_unix, power_w, ...  (continuous 10 Hz log; a fresh
                                 uncompressed log from a rerun takes priority over the
                                 shipped .gz snapshot)
  baseline/out/ddpm_timing.csv   steps, n_images, t_start, t_end, wall_s
  baseline/out/baseline_fids.csv file, n, fid

Outputs:
  dtm/energy_study.csv   one row per measured point (system, knob, fid, J/sample gross+net, TSU projection)
  printed summary of the money numbers
"""

import csv
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from energy_model import (  # noqa: E402
    E_CELL_APPENDIX,
    E_CELL_CONSERVATIVE,
    TSUProjection,
    gpu_energy_joules,
    measure_idle_watts,
)

# our trained model's geometry (fig-5c config, grid 60)
T_STEPS = 4
N_CELLS = 3600  # paper convention: N = L^2 grid cells per stage


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def analyze(
    kmix_csvs=("dtm/kmix_frontier.csv", "dtm/kmix_frontier_fixedhi.csv"),
    power_csv=None,
    ddpm_timing_csv="baseline/out/ddpm_timing.csv",
    ddpm_fids_csv="baseline/out/baseline_fids.csv",
    out_csv="dtm/energy_study.csv",
):
    if power_csv is None:
        # a fresh log from a rerun beats the shipped snapshot
        fresh = "dtm/logs/power_resume.csv"
        power_csv = fresh if os.path.exists(fresh) else fresh + ".gz"
    print(f"power log: {power_csv}")
    idle_w = measure_idle_watts(power_csv)
    print(f"idle floor estimate: {idle_w:.1f} W")
    rows_out = []

    # --- DTM simulated-on-GPU points + TSU projections ---
    kmix_rows = []
    for p in kmix_csvs:
        if os.path.exists(p):
            kmix_rows += read_csv(p)
        else:
            print(f"[skip] {p} not found yet")
    if kmix_rows:
        for r in kmix_rows:
            k = int(r["k_warmup"])
            n_img = int(r["n_images"])
            gross, net, mean_w, npts = gpu_energy_joules(
                power_csv, float(r["t_gen_start"]), float(r["t_gen_end"]), idle_w
            )
            proj = TSUProjection(T_STEPS, N_CELLS, k)
            rows_out.append(
                dict(
                    system="dtm_sim_gpu",
                    beta_mode=r["beta_mode"],
                    gen_mode=r["gen_mode"],
                    knob=k,
                    fid=float(r["fid"]),
                    n_images=n_img,
                    j_per_sample_gross=gross / n_img if n_img else np.nan,
                    j_per_sample_net=net / n_img if n_img else np.nan,
                    mean_watts=mean_w,
                    tsu_j_per_sample_2fJ=proj.energy_per_sample(E_CELL_CONSERVATIVE),
                    tsu_j_per_sample_13fJ=proj.energy_per_sample(E_CELL_APPENDIX),
                    tsu_latency_s=proj.latency_per_sample(),
                )
            )

    # --- DDPM baseline measured points ---
    if os.path.exists(ddpm_timing_csv) and os.path.exists(ddpm_fids_csv):
        fid_by_steps = {}
        for r in read_csv(ddpm_fids_csv):
            m = re.match(r"ddpm_samples_S(\d+)\.npy", r["file"])
            if m:
                fid_by_steps[int(m.group(1))] = float(r["fid"])
        for r in read_csv(ddpm_timing_csv):
            s = int(r["steps"])
            n_img = int(r["n_images"])
            gross, net, mean_w, npts = gpu_energy_joules(
                power_csv, float(r["t_start"]), float(r["t_end"]), idle_w
            )
            rows_out.append(
                dict(
                    system="ddpm_gpu",
                    beta_mode="",
                    gen_mode="conditional",
                    knob=s,
                    fid=fid_by_steps.get(s, np.nan),
                    n_images=n_img,
                    j_per_sample_gross=gross / n_img if n_img else np.nan,
                    j_per_sample_net=net / n_img if n_img else np.nan,
                    mean_watts=mean_w,
                    tsu_j_per_sample_2fJ=np.nan,
                    tsu_j_per_sample_13fJ=np.nan,
                    tsu_latency_s=np.nan,
                )
            )
    else:
        print(f"[skip] baseline outputs not found yet")

    if not rows_out:
        print("nothing to analyze yet")
        return

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"-> {out_csv} ({len(rows_out)} rows)")

    # --- money numbers ---
    dtm = [r for r in rows_out if r["system"] == "dtm_sim_gpu"]
    ddpm = [r for r in rows_out if r["system"] == "ddpm_gpu" and np.isfinite(r["fid"])]
    if dtm:
        best = min(dtm, key=lambda r: r["fid"])
        print(
            f"\nDTM best: FID {best['fid']:.1f} at K={best['knob']} "
            f"({best['beta_mode']}/{best['gen_mode']}), "
            f"GPU-sim {best['j_per_sample_net']:.2e} J/sample net, "
            f"TSU proj {best['tsu_j_per_sample_2fJ']:.2e} J/sample"
        )
        for bm in ("fixed", "fixed_hi", "anneal"):
            pts = [r for r in dtm if r["knob"] == 250 and r["beta_mode"] == bm]
            if pts:
                p = min(pts, key=lambda r: r["fid"])
                print(
                    f"K=250 {bm:8s}: FID {p['fid']:.1f} "
                    f"(gap to plateau {p['fid'] - best['fid']:+.1f})"
                )
    if ddpm and dtm:
        best_dtm = min(dtm, key=lambda r: r["fid"])
        # closest-FID ddpm point at or below DTM quality (higher fid = worse)
        cands = sorted(ddpm, key=lambda r: abs(r["fid"] - best_dtm["fid"]))
        near = cands[0]
        ratio_sim = near["j_per_sample_net"] / best_dtm["tsu_j_per_sample_2fJ"]
        print(
            f"DDPM nearest-FID point: FID {near['fid']:.1f} at {near['knob']} steps, "
            f"{near['j_per_sample_net']:.2e} J/sample measured -> "
            f"vs TSU projection: {ratio_sim:.0f}x"
        )


if __name__ == "__main__":
    analyze()
