"""Energy accounting for the DTM POC.

Two sides of the comparison:

1. MEASURED GPU energy: integrate power-log CSV (nvidia-smi, ~10Hz) over a
   [t_start, t_end] window -> joules. Report both gross and net-of-idle.

2. PROJECTED TSU energy: the paper's model (arXiv:2510.23972 Eq. 12, App. E)
       E = T_steps * K_mix * N_cells * E_cell
   with paper constants E_cell ~= 2e-15 J (conservative; their concrete App E.4
   run implies ~1.3e-15 J), tau_0 = 100 ns, one full Gibbs sweep ~= 2*tau_0.

   IMPORTANT HONESTY NOTES baked into this module:
   - K_mix here is the *measured* number of sweeps needed to hit a target FID
     (from our kmix_frontier.csv), not the paper's assumed 250.
   - The projection covers sampling-cell energy only (paper's own scoping);
     I/O and control overheads beyond E_cell's clock/comm terms are excluded,
     as in the paper.
   - beta-annealing (0.8 -> 1.2 over the sweep) is used by the actual DTM
     code at generation; whether a TSU can anneal (global weight rescale per
     sweep) is an open hardware question the paper does not address. We report
     both annealed and fixed-beta frontiers.
"""

from dataclasses import dataclass

import numpy as np

E_CELL_CONSERVATIVE = 2.0e-15  # J per cell per sweep (paper's rounded number)
E_CELL_APPENDIX = 1.3e-15  # J implied by App. E.4 concrete run
TAU_SWEEP = 200e-9  # s per full Gibbs sweep (2 * tau_0)


@dataclass
class TSUProjection:
    t_steps: int  # diffusion chain depth T
    n_cells: int  # cells per stage (grid nodes + input nodes)
    k_mix: float  # measured sweeps per stage to hit target quality

    def energy_per_sample(self, e_cell: float = E_CELL_CONSERVATIVE) -> float:
        return self.t_steps * self.k_mix * self.n_cells * e_cell

    def latency_per_sample(self) -> float:
        """Serial latency; a TSU pipelines stages so throughput is 1/stage-time."""
        return self.t_steps * self.k_mix * TAU_SWEEP


def gpu_energy_joules(power_csv: str, t_start: float, t_end: float,
                      idle_watts: float | None = None):
    """Trapezoidal integral of power over [t_start, t_end].

    Returns (gross_J, net_J, mean_W, n_points). net_J subtracts idle_watts * dt
    if provided (energy attributable to the workload vs. the card existing).
    """
    d = np.genfromtxt(power_csv, delimiter=",", names=True)
    t, p = d["t_unix"], d["power_w"]
    m = (t >= t_start) & (t <= t_end)
    if m.sum() < 2:
        return float("nan"), float("nan"), float("nan"), int(m.sum())
    tt, pp = t[m], p[m]
    gross = float(np.trapezoid(pp, tt))
    dt = tt[-1] - tt[0]
    net = gross - idle_watts * dt if idle_watts is not None else float("nan")
    return gross, net, float(pp.mean()), int(m.sum())


def measure_idle_watts(power_csv: str, quantile: float = 0.05) -> float:
    """Estimate the idle floor as a low quantile of the whole log."""
    d = np.genfromtxt(power_csv, delimiter=",", names=True)
    return float(np.quantile(d["power_w"], quantile))
