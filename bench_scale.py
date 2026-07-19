"""Scale benchmark: how big/fast can we run THRML block-Gibbs on this GPU?

Tests lattice size scaling and vmapped batch chains — numbers that bound
what project directions are feasible.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init


def build(L):
    nodes = [[SpinNode() for _ in range(L)] for _ in range(L)]
    flat = [n for row in nodes for n in row]
    edges = []
    for i in range(L):
        for j in range(L):
            edges.append((nodes[i][j], nodes[i][(j + 1) % L]))
            edges.append((nodes[i][j], nodes[(i + 1) % L][j]))
    black = [nodes[i][j] for i in range(L) for j in range(L) if (i + j) % 2 == 0]
    white = [nodes[i][j] for i in range(L) for j in range(L) if (i + j) % 2 == 1]
    return flat, edges, black, white


def bench(L, batch, n_sweeps=200):
    flat, edges, black, white = build(L)
    n = len(flat)
    ebm = IsingEBM(flat, edges, jnp.zeros(n), jnp.ones(len(edges)), jnp.asarray(0.4407))
    program = IsingSamplingProgram(ebm, [Block(black), Block(white)], [])
    schedule = SamplingSchedule(n_warmup=n_sweeps, n_samples=1, steps_per_sample=1)
    key = jax.random.PRNGKey(0)

    if batch == 1:
        init = hinton_init(key, ebm, [Block(black), Block(white)], ())
        run = lambda k: sample_states(k, program, schedule, init, [], [Block(flat)])
        # compile
        jax.block_until_ready(run(key))
        t0 = time.time()
        jax.block_until_ready(run(jax.random.PRNGKey(1)))
        dt = time.time() - t0
    else:
        init = hinton_init(key, ebm, [Block(black), Block(white)], (batch,))
        run = jax.vmap(
            lambda k, i: sample_states(k, program, schedule, i, [], [Block(flat)])
        )
        keys = jax.random.split(key, batch)
        jax.block_until_ready(run(keys, init))
        t0 = time.time()
        jax.block_until_ready(run(jax.random.split(jax.random.PRNGKey(1), batch), init))
        dt = time.time() - t0

    flips = n_sweeps * n * batch
    rate = flips / dt
    print(
        f"L={L:4d} ({n:>7d} spins)  batch={batch:4d}  "
        f"{n_sweeps} sweeps in {dt:6.2f}s -> {rate / 1e9:7.2f}B updates/s"
    )
    return rate


if __name__ == "__main__":
    print(f"devices: {jax.devices()}\n")
    bench(64, 1)
    bench(64, 256)
    bench(128, 64)
    bench(256, 16)
    bench(256, 64)
    bench(512, 16)
