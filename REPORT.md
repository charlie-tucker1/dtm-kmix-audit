# Measuring K_mix: what Extropic's energy claim assumes, and what a replication says

Extropic is building hardware that generates samples from probability
distributions by letting physics do the work. Their chips implement networks of
stochastic cells that relax toward a programmed Boltzmann distribution, so the
"inference compute" is mostly just the circuit sitting there flipping. In
October 2025 they published the Denoising Thermodynamic Model
([arXiv:2510.23972](https://arxiv.org/abs/2510.23972)): a chain of small Ising
models that turns noise into Fashion-MNIST images stage by stage, plus an
estimate that this workload on their future chip (the thermodynamic sampling
unit, or TSU) would cost about 10,000× less energy than a GPU.

That estimate comes from one formula:

> **E = T · K_mix · N · E_cell**

T is the number of denoising stages, N the number of cells per stage, E_cell
the energy of one stochastic cell update (they estimate ~2 fJ), and K_mix the
number of Gibbs sweeps each stage runs before its sample is considered mixed.
T, N, and E_cell are properties of the architecture. K_mix is different: it is
a claim about *how hard the sampling problem is*, and the paper sets it to 250
without showing what image quality you get at 250 sweeps versus 100 or 800.

There is a second wrinkle. The paper's actual generation code does not sample
at a fixed temperature. It anneals: each stage starts sampling hot (inverse
temperature β = 0.8, weak couplings, fast mixing) and cools to β = 1.2
(strong couplings, sharp images) over the course of its sweeps. The energy
formula has no term for this schedule, and a chip that must ramp β per sweep
is a different chip than one that runs at a constant operating point.

So the question I set out to answer on my own hardware: what does the
quality-versus-K_mix curve actually look like, with and without annealing?
As far as I can tell nobody had published it, including Extropic.

## The setup

I replicated the paper's Fashion-MNIST DTM using their open-source stack:
[`thrml`](https://github.com/extropic-ai/thrml), their JAX library for block
Gibbs sampling on sparse graphs, plus the official replication package. The
model is the paper's fig-5c ablation configuration: four denoising stages,
each a sparse Ising model on a 60×60 toroidal grid (3600 cells per stage,
~10.8k parameters each), trained with the paper's adaptive correlation penalty
(ACP) for about six epochs on a binarized version of Fashion-MNIST. Everything
ran on one 8 GB RTX 5070 laptop GPU (drawing roughly 80 W under this load),
which simulates about 2 billion cell updates per second: enough to train this
model in about six hours and to sample it exhaustively.

A DTM generates the way diffusion models do, but with Boltzmann machines.
Generation runs the chain from noisy to clean: the noisiest stage samples
first, unconditioned; each following stage takes the sample just produced,
clamps it as input, and samples a slightly cleaner image conditioned on it;
after four stages you have a garment. Every stage's sample comes from running
K sweeps of block Gibbs on its grid, so generation cost is literally T × K
sweeps of N cells. The energy formula's structure is right, and the only
empirical question is what K has to be.

Quality is scored with FID against binarized Fashion-MNIST (5120 generated
images per measurement, InceptionV3 features, identical pipeline for every
number in this post — FID is only comparable within a fixed protocol). Two
generation modes matter: *free* (generate anything) and *clamped*
(class-conditional — the label bits are clamped, the same mechanism the stages
use for conditioning). For reference, my checkpoint's training-time evaluation
scored 32.9 free / 29.1 clamped: within half an FID point of the paper's
clamped number for this ablation config (~28.6) and about 3 above its free
number (~29.7). The paper's flagship 150-epoch model reaches 26.8 / 25.8.

One methodological note I'd urge on anyone doing this: build in an anchor.
My sweep's first measurement re-runs the exact configuration the training code
used for evaluation (annealed, K = 800). If that number doesn't reproduce the
known checkpoint FID, the harness is broken and the run aborts. This check
caught a genuine silent-failure bug on my first attempt (more on that at the
end), and without it I would have shipped a plot of noise.

## The curve

Ten values of K from 12 to 3200, three temperature regimes, both generation
modes, 5120 images per point:

![K_mix frontier](dtm/charts/kmix_frontier.png)

| K | annealed 0.8→1.2 | β = 1.2 constant | β = 1.0 constant |
|---:|---:|---:|---:|
| 100 | 61.9 / 46.2 | 94.3 / 82.2 | 99.1 / 82.7 |
| **250** | **34.3 / 30.0** | **39.4 / 37.5** | **52.1 / 44.8** |
| 400 | 32.7 / 29.2 | 34.1 / 31.7 | 46.5 / 41.1 |
| 800 | 32.7 / 29.0 | 33.0 / 30.2 | 45.8 / 40.0 |
| 3200 | 31.8 / 29.7 | 32.5 / 29.6 | 44.9 / 39.7 |

*(free / clamped FID; the full 60-row grid is in the repo CSVs)*

Reading the blue annealed curve first: quality is noise below K ≈ 50, falls
off a cliff between 50 and 250, and plateaus by K ≈ 400. At the paper's
K_mix = 250 you give up only 1–2 FID against the plateau. Taken alone, that's
a point *for* the paper — their constant sits right at the knee, where you'd
want an operating point.

The red curve is the regime the energy formula actually describes: every sweep
at β = 1.0, the temperature the model was trained at. Here K = 250 lands at
FID 52 free / 45 clamped — visibly degraded samples, about 60% above the
annealed plateau (52.1 vs 32.7, free mode) — and, more damning, the curve goes
flat there. At K = 3200, thirteen times the
claimed budget, it has only reached 44.9 / 39.7. Within anything I could
measure, no fixed-β=1.0 budget recovers the model's own quality. If your
mental model was "K_mix = 250 is enough sweeps to mix," the red curve says
mixing was never the whole story.

The orange curve supplies the missing piece. I added a third regime that
nobody's code path uses — every sweep at constant β = 1.2, the anneal's *end
point* — and it converges to the annealed plateau (33.0 / 30.2 at K = 800). So the gap between
red and blue is not about the annealing schedule being magic; it's about
*which distribution you sample*. The model's usable distribution lives at
β = 1.2, i.e. with all couplings scaled 1.2× harder than trained. The anneal
is doing two jobs at once: its endpoint fixes the temperature, and its hot
start speeds up burn-in. Separate them and each becomes cheap to reason about:

- **Temperature is free for hardware.** β multiplies the energy function, so a
  chip can bake β = 1.2 into its programmed weights. No annealing circuitry
  needed.
- **The hot start is what K = 250 was implicitly buying.** At K = 250,
  constant-β=1.2 sampling is still 5–8 FID worse than annealed (5.1 free,
  7.5 clamped); it needs K ≈ 800 to catch up. Cold chains starting from random states mix slowly at
  β = 1.2, and the anneal's early hot sweeps are what get them into the right
  basin quickly.

Put together: to reach the paper's own quality on fixed-temperature hardware,
you need K ≈ 800, not 250. **The energy claim survives with a 3.2×
correction** — or alternatively, with per-sweep β control added to the
hardware story to keep K at 250.

## What the electricity meter said

While the sweep ran, a 10 Hz `nvidia-smi` logger recorded GPU power, and each
CSV row carries its generation window, so joining them gives measured joules
per image (net of the 5.6 W idle floor, the 5th-percentile of the whole log):

| operating point | FID (free/clamped) | GPU J/image | TSU J/image (projected) |
|---|---|---:|---:|
| annealed, K = 800 | 32.7 / 29.0 | 0.30–0.32 | 2.3×10⁻⁸ |
| energy formula read literally: β = 1.0, K = 250 | 52.1 / 44.8 | 0.06–0.07 | 7.2×10⁻⁹ |
| matched quality, β = 1.2, K = 800 | 33.0 / 30.2 | ~0.25 | 2.3×10⁻⁸ |

The TSU column is a projection, not a measurement: the paper's constants
(2 fJ per cell update, 200 ns per sweep) applied to the sweep counts I
measured. At matched quality it works out to 23 nanojoules and about 0.6 ms
per image, against ~0.3 J on my GPU. That is a factor of about 10⁷. My audit
*shrinks* Extropic's headline by 3.2× and it doesn't matter: seven orders of
magnitude is the kind of gap that survives any amount of nitpicking about
idle-power conventions (using a 13 W floor instead shifts the GPU numbers
10–27% depending on the row; nothing about the conclusion moves).

Fairness notes, because projected-versus-measured comparisons deserve them:
this is a laptop GPU, not an H100 with a big batch; short measurement windows
include JAX compile time, which inflates the small-K GPU numbers; and the TSU
numbers inherit every assumption in the paper's constants. The right reading
is not "TSUs are 10⁷× better than GPUs" but "even a corrected, quality-honest
accounting leaves an enormous projected advantage on this workload."

## A GPU-native baseline on the same protocol

To anchor the other end, I trained a small class-conditional diffusion model
(0.94M parameters, 400-step DDPM, DDIM sampling) on the identical binarized
data and scored it with the identical FID pipeline:

| DDIM steps | FID (120 epochs) | FID (30 epochs) | J/image measured |
|---:|---:|---:|---:|
| 5 | **67.9** | 73.6 | 0.018 |
| 10 | 75.2 | 79.5 | 0.061 |
| 20 | 78.8 | 85.5 | 0.12 |
| 50 | 100.0 | 116.0 | 0.31 |
| 100 | 146.6 | 169.8 | 0.62 |

![energy frontier](dtm/charts/energy_frontier.png)

Two things stand out. First, the DTM reaches less than half the DDPM's best
FID (29 vs 68) on this binarized domain — the tiny DDPM never reaches DTM
quality at any step count, so a matched-quality energy comparison never even
triggers.
Second, the DDPM gets *worse* as you give it more sampling steps, from 67.9 at
S = 5 to 146.6 at S = 100, robustly across a 4× training-budget change. That's
a known failure mode of noise-prediction models on near-binary data: at low
noise levels the network's prediction error dwarfs the tiny true noise, and
fine-grained sampling trajectories accumulate that error (visually:
salt-and-pepper speckle that never gets cleaned up), while coarse 5-step jumps
skip the regime entirely. I report it because it's in the data and because it
cuts both ways: the DTM's home turf — binarized 28×28 thumbnails — is
genuinely hostile to small pixel-space diffusion models, and nothing here
predicts how a DTM fares on natural images.

At its best operating point the DDPM is 17× cheaper per image than the
simulated DTM (0.018 vs 0.30 J) at half the quality; at S = 100 it manages to
be both more expensive (0.62 J) and 5× worse.

## Two traps for anyone who resumes or reloads these models

Both of these cost me real GPU-hours, and neither is documented anywhere.

**The adaptive correlation penalty's state is not checkpointed.** ACP is the
paper's trick for keeping Gibbs mixing fast: measure the sampler's
autocorrelation each epoch, and adapt a per-stage penalty λ that pushes
weights away from slow-mixing configurations. Checkpoints save weights,
biases, and optimizer state, but not λ. Resume a mature model and λ silently
restarts near zero, and its multiplicative re-adaptation is far too slow to
matter. Measured consequence: stage-0 autocorrelation climbed 0.014 → 0.30
over seven post-resume epochs. Deceptively, FID held for five of those epochs
(and even set my project-best values of 28.71 clamped / 30.91 free) before
breaking down to 36.9 free / 33.1 clamped. Autocorrelation is the early
warning; FID alone gives you five epochs of false comfort.

![training history](dtm/charts/training_history.png)

The obvious fix — seed λ at a working level (0.02) when resuming — restored
fast mixing on two of the four stages within two epochs, but the worst stage
only halved (0.30 → 0.14 by epoch 3) and the penalty shock sent clamped FID
from 29 to 42 before I stopped the run. Neither branch of the experiment
recovers cleanly. Treat λ as model state: log it, and if you fork the repo,
serialize it.

**`DTM.load` leaves the model's factor objects stale.** Loading a checkpoint
deserializes trained weights into `model.weights` and patches the existing
sampling programs' precomputed interaction tables in place. It never touches
the factor objects that `model.factors` returns (those still hold
construction-time initial values). Build a *new* generation spec from a loaded
model — which is exactly what a K-sweep has to do, since each stage's β
schedule is baked into its sampler at construction — and you silently sample
an untrained network. My first full sweep produced FID ≈ 311 (pure noise) at
every K, in both modes, with perfectly plausible-looking runtime behavior. The
fix is one call to the repo's own `get_new_per_block_interactions` after
constructing the spec; the diagnosis was a differ that compared interaction
tables between the loaded spec and a rebuilt one (order-1 absolute differences
in the weight-derived entries, machine-epsilon everywhere else). This is why
the sweep carries its anchor check: an assertion that one known configuration
reproduces a known FID converts this whole class of bug from "publish garbage"
to "abort in minute two."

## Bottom line

- The shape of Extropic's energy claim checks out on a faithful replication,
  and the knee of the real quality curve sits near their K_mix = 250 — but
  only under the annealing schedule their energy analysis doesn't model.
- At an honest fixed operating point (β = 1.2, which hardware gets free via
  weight scaling), matched quality costs K ≈ 800: **a 3.2× correction to the
  claimed energy, leaving a projected ~10⁷× advantage over my GPU intact.**
- β = 1.0 — the naive reading of the energy model — never reaches the model's
  quality at any measured budget. K_mix is not a pure mixing-time constant;
  it's entangled with the temperature schedule, and honest hardware accounting
  has to say which distribution it's sampling.
- The replication stack works but has sharp edges: ACP's λ is silently lost on
  resume, and rebuilt sampling specs after `DTM.load` sample an untrained
  model. Anchor-validate anything you measure.

Setup, layout, and step-by-step reproduction (including the shipped audited
checkpoint, so you can rerun the sweep without six hours of training) are in
[README.md](README.md). Raw evidence — the 60-row frontier, per-epoch training
history, gzipped power logs, and the energy join — is versioned in `dtm/`.
