# Hydrodynamics of the FPUT chain

Simulation and analysis codes from a project on the hydrodynamics of the
Fermi–Pasta–Ulam–Tsingou (FPUT) chain, carried out at ICTS-TIFR, Bengaluru.

The chain has the nearest-neighbour potential

    V(r) = r^2/2 + r^3/3 + r^4/4

and three conserved fields: stretch `r`, momentum `u` and energy `e`. The
project compares the microscopic dynamics of the chain, started from
nonequilibrium initial conditions, with the predictions of the Euler
hydrodynamic equations built from the exact equation of state. The cases
studied are

- **Domain wall (Riemann problem)** — two halves of the chain prepared in
  Gibbs states at different temperatures, both at zero pressure. The
  microscopic profiles are compared with the self-similar solution of the
  Euler equations (a shock on one side, a rarefaction fan on the other, or
  two shocks depending on the initial states).
- **Blast** — a cold chain with a hot core of a few sites in the middle,
  and the question of whether the resulting blast wave shows
  Taylor–von Neumann–Sedov scaling.
- **Equilibrium current correlators** — total current–current correlation
  functions in the Gibbs state, from which the Drude weights and the
  decay of the correlators (exponential vs power law) are extracted.

## Files

### Microscopic simulations

All scripts sample the initial Gibbs state exactly (ratio-of-uniforms
sampler for the stretches, Gaussian momenta), integrate Hamilton's equations
with fixed-step RK4, and average over an ensemble of realisations. They were
written to be launched as independent jobs on a cluster, with the job id as a
command-line argument, so that results from many jobs can be averaged
afterwards.

| File | What it does |
|---|---|
| `domain_wall_sharp_simulation.py` | Sharp domain wall: left half at `beta_L`, right half at `beta_R`. Saves the ensemble-averaged `u(x)`, `e(x)`, `r(x)` profiles at `t_final`. Usage: `python domain_wall_sharp_simulation.py <job_id> <seed>` |
| `domain_wall_smooth_simulation.py` | Same, but the initial inverse temperature varies smoothly across the interface over a width `w`. Usage: `python domain_wall_smooth_simulation.py <job_id>` |
| `blast_wave_simulation.py` | Blast: `jc` core sites at temperature `Tc` in an otherwise cold chain (`p = 0`, `r = 0`). Usage: `python blast_wave_simulation.py <job_id>` |
| `current_correlators_drude_weight.py` | Periodic chain in equilibrium at given `(beta, P)`. Accumulates the 3×3 matrix of total-current correlators `Gamma_mn(t)` over `K` realisations and writes the raw sum to a text file. Usage: `python current_correlators_drude_weight.py <run_id>` |

Parameters (`N`, `K`, `beta`, `t_final`, `dt`, ...) are set near the bottom of
each script. Output paths are hard-coded to a `./dat/...` directory; change
them as needed.

### Euler / Riemann solution

| File | What it does |
|---|---|
| `equation_of_state_and_riemann_solver_shock_rarefaction.ipynb` | Builds the equation of state of the chain by quadrature in the `(P, beta)` ensemble, inverts it numerically to get `P(r, e)` and `beta(r, e)`, computes the sound speed, and then constructs the full self-similar solution of the Riemann problem for the case of a left-moving shock and a right-moving rarefaction: Hugoniot curve, rarefaction integral curve, matching of the starred states, Lax admissibility check, and the final profiles `r(x/t), u(x/t), e(x/t), P(x/t)`. Also locates the zero-sound-speed locus of the EOS. |
| `riemann_solver_shock_shock_P0.ipynb` | Same machinery for the case where both waves are shocks. |

## Reference

A detailed write-up of the project, with the derivation of the hydrodynamic
equations and the results of these simulations, is available on arXiv:
https://arxiv.org/abs/2606.04674.

## Requirements

Python 3 with `numpy`, `scipy` (≥ 1.7, for `scipy.stats.sampling.RatioUniforms`)
and `matplotlib`.

## Authors

Shubhadeep Chakraborty and Abhishek Dhar, ICTS-TIFR, Bengaluru.
