"""Deliverable charts for the DTM K_mix audit.

Reads: dtm/kmix_frontier.csv, dtm/kmix_frontier_fixedhi.csv,
       dtm/training_history.csv, dtm/energy_study.csv (if present)
Writes: dtm/charts/*.png
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "dtm/charts"
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_ANNEAL = "#0072B2"   # blue
C_FIXHI = "#E69F00"    # orange
C_FIX = "#D55E00"      # vermillion
C_GREY = "#7f7f7f"
C_GREEN = "#009E73"

plt.rcParams.update({
    "figure.dpi": 130, "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def frontier_chart():
    rows = read_csv("dtm/kmix_frontier.csv") + read_csv("dtm/kmix_frontier_fixedhi.csv")
    series = {}  # (beta_mode, gen_mode) -> sorted [(k, fid)]
    for r in rows:
        key = (r["beta_mode"], r["gen_mode"])
        series.setdefault(key, []).append((int(r["k_warmup"]), float(r["fid"])))
    for v in series.values():
        v.sort()

    labels = {
        "anneal": ("β annealed 0.8→1.2 (paper's actual code)", C_ANNEAL, "o"),
        "fixed_hi": ("β = 1.2 constant", C_FIXHI, "s"),
        "fixed": ("β = 1.0 constant (energy model's regime)", C_FIX, "^"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, gm, title in zip(axes, ["free", "clamped"],
                             ["Free generation", "Label-conditioned (clamped)"]):
        plateau = min(f for k, f in series[("anneal", gm)])
        for bm, (lab, color, marker) in labels.items():
            pts = series[(bm, gm)]
            ax.plot([k for k, _ in pts], [f for _, f in pts],
                    marker=marker, ms=5, lw=1.8, color=color,
                    label=lab if gm == "free" else None)
        ax.axhline(plateau, color=C_GREY, ls=":", lw=1.2)
        ax.text(13, plateau * 1.04, f"plateau {plateau:.1f}", color=C_GREY, fontsize=9)
        ax.axvline(250, color=C_GREEN, ls="--", lw=1.4)
        ax.text(250 * 1.12, 210, "K_mix = 250\n(energy claim)", color=C_GREEN, fontsize=9)
        # annotate the K=250 gap for the energy-model regime
        f250 = dict(series[("fixed", gm)])[250]
        ax.annotate(f"{f250:.0f}", (250, f250), textcoords="offset points",
                    xytext=(8, 6), color=C_FIX, fontsize=9, fontweight="bold")
        f250a = dict(series[("anneal", gm)])[250]
        ax.annotate(f"{f250a:.0f}", (250, f250a), textcoords="offset points",
                    xytext=(8, -14), color=C_ANNEAL, fontsize=9, fontweight="bold")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([12, 25, 50, 100, 250, 800, 3200])
        ax.set_xticklabels(["12", "25", "50", "100", "250", "800", "3200"])
        ax.set_yticks([30, 50, 100, 200, 300])
        ax.set_yticklabels(["30", "50", "100", "200", "300"])
        ax.set_xlabel("K = warmup sweeps per denoising stage")
        ax.set_title(title, fontsize=11)
        ax.minorticks_off()
    axes[0].set_ylabel("FID (5120 imgs, frozen protocol)  ↓ better")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
               fontsize=9.5)
    fig.suptitle("Sample quality vs mixing budget: DTM Fashion-MNIST (grid-60, T=4)",
                 y=1.12, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/kmix_frontier.png", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {OUT}/kmix_frontier.png")


def history_chart():
    rows = read_csv("dtm/training_history.csv")
    runs = {
        "run2": ("fresh train (ACP active)", C_ANNEAL, "o"),
        "resume1": ("resume, λ reset to ~0 (bug)", C_FIX, "^"),
        "resume2": ("resume, λ seeded 0.02", C_FIXHI, "s"),
    }
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    for run, (lab, color, marker) in runs.items():
        rr = [r for r in rows if r["run"] == run]
        ep = [int(r["global_epoch"]) for r in rr]
        ax1.plot(ep, [float(r["clamped_fid"]) for r in rr], marker=marker, ms=5,
                 lw=1.8, color=color, label=lab)
        ax1.plot(ep, [float(r["free_fid"]) for r in rr], marker=marker, ms=4,
                 lw=1.2, color=color, alpha=0.45)
        ax2.plot(ep, [float(r["autocorr_step_0"]) for r in rr], marker=marker,
                 ms=5, lw=1.8, color=color)
    ax1.set_ylabel("FID  (bold: clamped, faint: free)")
    ax1.set_ylim(25, 60)
    ax1.legend(frameon=False, fontsize=9.5)
    ax2.axhline(0.016, color=C_GREY, ls=":", lw=1.2)
    ax2.text(0.2, 0.02, "ACP threshold 0.016", color=C_GREY, fontsize=9)
    ax2.set_ylabel("stage-0 autocorrelation")
    ax2.set_xlabel("global training epoch")
    ax2.set_yscale("log")
    fig.suptitle("ACP's λ is not checkpointed: resume behavior of a mature DTM",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/training_history.png", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {OUT}/training_history.png")


def energy_chart():
    if not os.path.exists("dtm/energy_study.csv"):
        print("[skip] energy_study.csv missing — run dtm/analysis.py first")
        return
    rows = read_csv("dtm/energy_study.csv")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    def pts(cond):
        sel = [r for r in rows if cond(r)]
        return ([float(r["j_per_sample_net"]) for r in sel],
                [float(r["fid"]) for r in sel],
                [int(r["knob"]) for r in sel])

    # DTM simulated on GPU (annealed, clamped)
    x, y, k = pts(lambda r: r["system"] == "dtm_sim_gpu"
                  and r["beta_mode"] == "anneal" and r["gen_mode"] == "clamped")
    ax.plot(x, y, "o-", color=C_ANNEAL, lw=1.6, ms=5,
            label="DTM sim on GPU (annealed, clamped)")
    # TSU projection for the same points
    xt = [float(r["tsu_j_per_sample_2fJ"]) for r in rows
          if r["system"] == "dtm_sim_gpu" and r["beta_mode"] == "anneal"
          and r["gen_mode"] == "clamped"]
    ax.plot(xt, y, "o--", color=C_GREEN, lw=1.4, ms=5, alpha=0.9,
            label="same points, TSU projection (2 fJ/cell-flip)")
    # DDPM measured
    x, y, s = pts(lambda r: r["system"] == "ddpm_gpu" and np.isfinite(float(r["fid"])))
    ax.plot(x, y, "^-", color=C_FIX, lw=1.6, ms=6,
            label="tiny DDPM on GPU (binarized, DDIM steps)")
    for xi, yi, si in zip(x, y, s):
        ax.annotate(f"S={si}", (xi, yi), textcoords="offset points",
                    xytext=(5, 5), fontsize=8, color=C_FIX)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([30, 50, 100, 200, 300])
    ax.set_yticklabels(["30", "50", "100", "200", "300"])
    ax.set_xlabel("energy per generated image (J, net of idle; TSU = projected)")
    ax.set_ylabel("FID  ↓ better")
    ax.set_title("Quality vs energy: measured GPU points and paper-constant TSU projection")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.minorticks_off()
    fig.tight_layout()
    fig.savefig(f"{OUT}/energy_frontier.png", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {OUT}/energy_frontier.png")


if __name__ == "__main__":
    frontier_chart()
    history_chart()
    energy_chart()
