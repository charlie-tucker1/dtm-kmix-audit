"""Smoke test: categorical (Potts) sampling + higher-order factors in THRML.

1. Anti-ferromagnetic Potts model on a ring = proper graph coloring sampler.
2. Third-order spin factor (parity/XOR-style constraint) — beyond pairwise.
"""

import jax
import jax.numpy as jnp
import numpy as np

from thrml import (
    Block,
    CategoricalNode,
    SamplingSchedule,
    SpinNode,
    sample_states,
)
from thrml.factor import FactorSamplingProgram
from thrml.models import (
    CategoricalEBMFactor,
    CategoricalGibbsConditional,
    SpinEBMFactor,
    SpinGibbsConditional,
)
from thrml.block_sampling import BlockGibbsSpec


def potts_ring_coloring(n=12, q=3, penalty=4.0):
    """AF Potts on an even ring: E = penalty * sum 1[c_i == c_j]. Sampling at
    low T should yield proper colorings (no adjacent same colors)."""
    nodes = [CategoricalNode() for _ in range(n)]
    edges = [(nodes[i], nodes[(i + 1) % n]) for i in range(n)]
    # W[a,b] = -penalty if a==b else 0  (energy = -W ... THRML convention: E = -sum W)
    W = -penalty * jnp.eye(q)
    Wb = jnp.tile(W[None], (len(edges), 1, 1))
    fac = CategoricalEBMFactor(
        [Block([e[0] for e in edges]), Block([e[1] for e in edges])], Wb
    )
    # ring with even n is bipartite: even/odd blocks
    even = Block([nodes[i] for i in range(0, n, 2)])
    odd = Block([nodes[i] for i in range(1, n, 2)])
    spec = BlockGibbsSpec([even, odd], [], {CategoricalNode: jax.ShapeDtypeStruct((), jnp.uint8)})
    samplers = [CategoricalGibbsConditional(n_categories=q) for _ in spec.free_blocks]
    groups = [g for g in fac.to_interaction_groups()]
    program = FactorSamplingProgram(spec, samplers, [fac], [])
    schedule = SamplingSchedule(n_warmup=500, n_samples=100, steps_per_sample=5)
    key = jax.random.PRNGKey(0)
    init = [
        jax.random.randint(key, (len(even.nodes),), 0, q).astype(jnp.uint8),
        jax.random.randint(key, (len(odd.nodes),), 0, q).astype(jnp.uint8),
    ]
    out = sample_states(key, program, schedule, init, [], [Block(nodes)])
    states = np.asarray(out[0])  # [n_samples, n]
    # count adjacent-equal violations per sample
    viol = (states == np.roll(states, -1, axis=1)).sum(axis=1)
    print(f"Potts ring (n={n}, q={q}): mean violations/sample = {viol.mean():.3f}")
    print(f"  fraction of proper colorings: {(viol == 0).mean():.2%}")
    assert (viol == 0).mean() > 0.5, "low-T AF Potts should mostly produce proper colorings"
    return True


def third_order_parity(J=2.0):
    """Three spins with energy E = -J*s1*s2*s3: ground states have s1*s2*s3=+1.
    Tests higher-order (3-body) factors."""
    s = [SpinNode() for _ in range(3)]
    fac = SpinEBMFactor([Block([s[0]]), Block([s[1]]), Block([s[2]])], jnp.array([J]))
    # no shared factors within a block? each spin depends on the other two ->
    # sample one at a time (3 blocks)
    spec = BlockGibbsSpec(
        [Block([s[0]]), Block([s[1]]), Block([s[2]])],
        [],
        {SpinNode: jax.ShapeDtypeStruct((), jnp.bool_)},
    )
    samplers = [SpinGibbsConditional() for _ in spec.free_blocks]
    program = FactorSamplingProgram(spec, samplers, [fac], [])
    schedule = SamplingSchedule(n_warmup=200, n_samples=500, steps_per_sample=3)
    key = jax.random.PRNGKey(1)
    init = [jnp.zeros((1,), dtype=jnp.bool_) for _ in range(3)]
    out = sample_states(key, program, schedule, init, [], [Block(s)])
    states = 2 * np.asarray(out[0]).astype(np.int8) - 1  # [n_samples, 3]
    prod = states.prod(axis=1)
    frac_pos = (prod == 1).mean()
    # boltzmann: P(prod=+1)/P(prod=-1) = e^{2J} per config class; with J=2 ~ 98%
    print(f"3-body parity factor: P(s1*s2*s3=+1) = {frac_pos:.2%} (theory ~{1/(1+np.exp(-2*J)):.2%})")
    assert frac_pos > 0.9
    return True


if __name__ == "__main__":
    print(f"devices: {jax.devices()}\n")
    potts_ring_coloring()
    print()
    third_order_parity()
    print("\nPASS: categorical Potts + higher-order factors both work")
