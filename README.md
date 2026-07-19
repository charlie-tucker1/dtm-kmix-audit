# Measuring K_mix: an audit of Extropic's DTM energy claim

Extropic's Denoising Thermodynamic Model paper ([arXiv:2510.23972](https://arxiv.org/abs/2510.23972))
estimates the energy a future thermodynamic chip would spend per generated
image as **E = T · K_mix · N · E_cell**, with K_mix = 250 Gibbs sweeps per
denoising stage. That constant was asserted, not measured against output
quality. This repo replicates the paper's Fashion-MNIST DTM on a consumer GPU
with the official [`thrml`](https://github.com/extropic-ai/thrml) stack and
measures the missing curve: **FID as a function of K**, under the β-annealing
schedule the paper's code really uses and under the fixed-β regime its energy
model assumes.

![Denoising chain](dtm/charts/hero_denoising_clamped.gif)

*The replicated DTM denoising a batch of Fashion-MNIST images, stage by stage
(class-clamped mode; the free-running variant is at
`dtm/charts/hero_denoising_free.gif`).*

![K_mix frontier](dtm/charts/kmix_frontier.png)

Findings, in one breath: with annealing, K = 250 costs only 1–2 FID over the
K = 800 plateau, so the constant itself is close to honest; without annealing
at β = 1.0 — what the energy model actually describes — quality stalls ~13 FID
short of the plateau at every K measured (up to 3200); sampling at a constant
β = 1.2 (the anneal's endpoint) recovers full quality but needs K ≈ 800, so
the energy claim at matched quality carries a 3.2× correction and a hardware
requirement (run at the terminal β, which weight scaling provides for free).
The corrected accounting still projects a ~10⁷× energy advantage for the TSU —
measured 0.30–0.32 J/image on GPU at the quality plateau vs 23 nJ projected.

**Full analysis** — energy measurements, a same-protocol DDPM baseline, and
two reproducibility traps (ACP λ is not checkpointed; `DTM.load` leaves factor
objects stale, silently sampling an untrained model at FID ≈ 311) — is in
**[REPORT.md](REPORT.md)**.
**Blog version** (self-contained HTML with embedded charts):
[read it in your browser](https://charlie-tucker1.github.io/dtm-kmix-audit/kmix-audit-blog.html)
or open [`docs/kmix-audit-blog.html`](docs/kmix-audit-blog.html) from a clone.

## Layout

```
dtm/                    the audit
  train_dtm_fmnist.py     training config/entry (fig-5c ablation config, grid 60, T=4)
  resume_train.py         checkpoint resume, with ACP-lambda seeding (see REPORT §4)
  kmix_sweep.py           THE audit: FID(K) under anneal / fixed / fixed_hi betas
  debug_kmix_specs.py     spec-parity differ that caught the stale-factors bug
  energy_model.py         TSU projection constants + GPU power integration
  analysis.py             joins frontier + power log + baseline into energy_study.csv
  aggregate_history.py    scrapes training logs into training_history.csv
  make_charts.py          the PNG charts in dtm/charts/ (hero GIFs come from training)
  checkpoint_audited/     the audited model (run2, epoch 5) — load with DTM.load(dir, epoch=5)
  kmix_frontier*.csv      the measured frontier (60 rows, all modes)
  energy_study.csv        per-point energy join (GPU measured, TSU projected)
  logs/                   training logs + gzipped 10 Hz power logs (raw evidence)
baseline/               0.94M-param class-conditional DDPM on the identical protocol
  out_run1_30ep/          30-epoch training-budget control run (reruns don't touch it)
tfds_shim/              numpy-only tensorflow_datasets stand-in (no TF install needed)
smoke_*.py, bench_scale.py   toolchain validation (Ising physics checks, throughput)
docs/                   blog builder + the self-contained HTML writeup
```

## Setup

Needs an NVIDIA GPU (tested: 8 GB laptop Blackwell, CUDA 12.9, Python 3.14).

```bash
python -m venv --system-site-packages .venv && source .venv/bin/activate
pip install thrml "jax[cuda12]" equinox optax flax imageio matplotlib tqdm requests pytest
pip install torch          # baseline only

# official replication package, without its TF dependency
mkdir -p vendor && git clone https://github.com/pschilliOrange/dtm-replication vendor/dtm-replication
pip install -e vendor/dtm-replication --no-deps
echo "$(pwd)/tfds_shim" > .venv/lib/python3*/site-packages/tfds_shim.pth
```

The shim satisfies `thrmlDenoising`'s `tensorflow_datasets.load` calls with a
pure-numpy IDX downloader, so TensorFlow never enters the environment.

## Reproduce

```bash
# 1. sanity: Ising critical point, Potts colorings, 3-body stats, throughput
python smoke_ising.py && python smoke_potts.py && python bench_scale.py

# 2. the audit on the shipped checkpoint (~50 min GPU; skips ~6 h of training)
# NOTE: the launch_* scripts detach (nohup) and return immediately — run each
# stage to COMPLETION before starting the next (two sweeps at once will fight
# over an 8 GB GPU). Watch progress with: tail -f <logfile>
bash dtm/launch_kmix.sh dtm/checkpoint_audited 5 dtm/kmix_frontier.csv dtm/logs/kmix.log
# ...wait for "[kmix] done" in dtm/logs/kmix.log, then:
bash dtm/launch_kmix.sh dtm/checkpoint_audited 5 dtm/kmix_frontier_fixedhi.csv dtm/logs/kmix_hi.log fixed_hi

# 3. baseline + join + charts (again: let the baseline finish before analysis)
bash baseline/launch_baseline.sh
python dtm/analysis.py && python dtm/make_charts.py

# (optional) full training from scratch: launch_train.sh prints its run dir;
# pass that dir to the resume launchers:
#   bash dtm/launch_resume.sh  <model_saving_dir>   # demonstrates the lambda-reset decay
#   bash dtm/launch_resume2.sh <model_saving_dir>   # resumes with lambda seeded 0.02
# NOTE: reruns overwrite the shipped evidence files (dtm/kmix_frontier*.csv,
# baseline/out/*, dtm/logs/*.log)
```

The annealed sweep (the first command) validates itself: its first row
regenerates the checkpoint's known training-eval FID (expected ~33; an
untrained-model failure reads ~311) and aborts on mismatch. If you build your own generation specs after `DTM.load`,
read REPORT §4 first — there is a trap.

## Series

Project 1 of a thermodynamic-computing POC series. Project 2 —
[**thermo-wfc**](https://github.com/charlie-tucker1/thermo-wfc) — re-frames
wave-function-collapse procedural generation as annealed Gibbs sampling on
THRML, and extends this repo's fixed-β finding to a regime where annealing
becomes a hard hardware requirement.

## License

MIT — see [LICENSE](LICENSE).
