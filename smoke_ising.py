"""Smoke test: 2D Ising lattice via THRML checkerboard block-Gibbs on GPU.

Validates: model construction, block structure, sampling, physics (phase
transition around beta_c ~ 0.4407), and throughput (spin-flips/sec).
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from thrml import Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

L = 64  # lattice side


def build_lattice(L):
    from thrml import SpinNode

    nodes = [[SpinNode() for _ in range(L)] for _ in range(L)]
    flat = [n for row in nodes for n in row]
    edges = []
    for i in range(L):
        for j in range(L):
            edges.append((nodes[i][j], nodes[i][(j + 1) % L]))  # right (periodic)
            edges.append((nodes[i][j], nodes[(i + 1) % L][j]))  # down (periodic)
    # checkerboard blocks: same color => conditionally independent
    black = [nodes[i][j] for i in range(L) for j in range(L) if (i + j) % 2 == 0]
    white = [nodes[i][j] for i in range(L) for j in range(L) if (i + j) % 2 == 1]
    return flat, edges, black, white


def magnetization_curve():
    flat, edges, black, white = build_lattice(L)
    n, m = len(flat), len(edges)
    betas = [0.25, 0.35, 0.4407, 0.55, 0.7]
    mags = []
    t_first = t_warm = None
    for bi, beta in enumerate(betas):
        ebm = IsingEBM(
            flat,
            edges,
            biases=jnp.zeros(n),
            weights=jnp.ones(m),
            beta=jnp.asarray(beta),
        )
        program = IsingSamplingProgram(ebm, [Block(black), Block(white)], [])
        schedule = SamplingSchedule(n_warmup=2000, n_samples=200, steps_per_sample=2)
        key = jax.random.PRNGKey(bi)
        init = hinton_init(key, ebm, [Block(black), Block(white)], ())
        t0 = time.time()
        samples = sample_states(key, program, schedule, init, [], [Block(flat)])
        s = 2.0 * np.asarray(samples[0]).astype(np.float32) - 1.0  # bool -> +/-1
        jax.block_until_ready(samples)
        dt = time.time() - t0
        if bi == 0:
            t_first = dt
        else:
            t_warm = dt
        mag = np.abs(s.mean(axis=1)).mean()
        mags.append(mag)
        sweeps = 2000 + 200 * 2
        flips = sweeps * n
        print(
            f"beta={beta:.4f}  <|m|>={mag:.3f}   {dt:5.1f}s  "
            f"({flips / dt / 1e6:.1f}M spin-updates/s)"
        )
    # sanity: disordered at low beta, ordered at high beta
    assert mags[0] < 0.25, f"expected disorder at beta=0.25, got m={mags[0]}"
    assert mags[-1] > 0.85, f"expected order at beta=0.7, got m={mags[-1]}"
    print("\nPASS: phase transition where it should be (beta_c~0.44)")
    print(f"note: first call includes JIT compile ({t_first:.1f}s vs {t_warm:.1f}s warm)")


if __name__ == "__main__":
    print(f"devices: {jax.devices()}")
    print(f"lattice {L}x{L} = {L * L} spins, {2 * L * L} edges, periodic BCs\n")
    magnetization_curve()
