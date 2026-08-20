# Equilibrium total-current correlators for the periodic FPUT chain,
#   Gamma_mn(t) = (1/N) < dJ_m(t) dJ_n(0) >,   m,n = stretch, momentum, energy
# sampled from the Gibbs state rho ~ exp[-beta (V(r) + P r)] (so P = -<V'(r)>).
# The Drude weight follows from the long-time limit / time integral of Gamma.
# Each job accumulates K realizations and writes the raw sum; average over jobs afterwards.
#
# usage: python current_correlators_drude_weight.py <run_id>

import sys
import os
import numpy as np
from scipy.stats.sampling import RatioUniforms
from scipy.optimize import brentq


def V(r):
    return 0.5*r*r + (1.0/3.0)*r**3 + 0.25*r**4


def dV(r):
    return r + r**2 + r**3

def make_rng():
    return np.random.default_rng()


def make_ratio_uniforms_sampler(beta, P, rng, R=10.0, grid_points=200_001, safety=1.2):
    def pdf(r):
        return np.exp(-beta * (V(r) + P*r))

    x = np.linspace(-R, R, grid_points)

    # centre at the minimum of V(r) + P r
    c = brentq(lambda z: dV(z) + P, -R, R)

    fx = pdf(x)
    sqrt_fx = np.sqrt(fx)

    umax = safety * np.max(sqrt_fx)

    vx = (x - c) * sqrt_fx
    vmin = safety * np.min(vx)
    vmax = safety * np.max(vx)

    return RatioUniforms(
        pdf,
        umax=umax,
        vmin=vmin,
        vmax=vmax,
        c=c,
        random_state=rng
    )

def init_microstate_equilibrium_periodic(
    N=4096,
    beta=1.0,
    P=0.0,
    R=10.0,
    grid_points=200_001,
    safety=1.2,
    sampler_r=None,
):
    
    rng = make_rng()

    if sampler_r is None:
        sampler_r = make_ratio_uniforms_sampler(
            beta=beta,
            P=P,
            rng=rng,
            R=R,
            grid_points=grid_points,
            safety=safety
        )
    
    r = sampler_r.rvs(size=N)
    p = rng.normal(loc=0.0, scale=np.sqrt(1.0 / beta), size=N)

    return {
        "r": r,
        "p": p,
        "N": N,
        "beta": beta,
        "P": P,
        "sampler_r": sampler_r,
    }

def total_currents_periodic(r, p):
    # returns [J_r, J_u, J_eps]
    fp = dV(r)
    fp_left = np.roll(fp, 1)

    J_r = -np.sum(p)
    J_u = -np.sum(fp)
    J_eps = -np.sum(p * fp_left)

    return np.array([J_r, J_u, J_eps], dtype=float)

def connected_total_currents_periodic(r, p, P):
    # subtract the equilibrium means: <J_r> = 0, <J_u> = N P, <J_eps> = 0
    N = p.size

    J = total_currents_periodic(r, p)

    J_mean = np.array([0.0, N * P, 0.0], dtype=float)

    return J - J_mean


# dynamics in (r, p) variables with periodic boundaries:
#   dr_j/dt = p_{j+1} - p_j,   dp_j/dt = V'(r_j) - V'(r_{j-1})

def rhs_periodic(r, p):
    fp = dV(r)

    drdt = np.roll(p, -1) - p
    dpdt = fp - np.roll(fp, 1)

    return drdt, dpdt


def step_rk4_periodic(r, p, dt):
    k1_r, k1_p = rhs_periodic(r, p)

    k2_r, k2_p = rhs_periodic(
        r + 0.5 * dt * k1_r,
        p + 0.5 * dt * k1_p
    )

    k3_r, k3_p = rhs_periodic(
        r + 0.5 * dt * k2_r,
        p + 0.5 * dt * k2_p
    )

    k4_r, k4_p = rhs_periodic(
        r + dt * k3_r,
        p + dt * k3_p
    )

    r_new = r + (dt / 6.0) * (k1_r + 2.0*k2_r + 2.0*k3_r + k4_r)
    p_new = p + (dt / 6.0) * (k1_p + 2.0*k2_p + 2.0*k3_p + k4_p)

    return r_new, p_new

def accumulate_one_realization_current_correlator(
    r0, p0, beta, P, dt, nsteps, save_every, Gamma_acc,
    run_id=None, k=None, K=None,
    progress_percent=1,
):
    # Gamma_acc[t, m, n] += dJ_m(t) dJ_n(0) / N  along one trajectory
    N = p0.size
    r, p = r0.copy(), p0.copy()
 
    dJ0 = connected_total_currents_periodic(r, p, P)
 
    progress_step = max(1, int(np.ceil(nsteps * progress_percent / 100.0)))
 
    save_idx = 0
    for n in range(nsteps + 1):
 
        if (n % save_every == 0) or (n == nsteps):
            dJt = connected_total_currents_periodic(r, p, P)
            Gamma_acc[save_idx] += np.outer(dJt, dJ0) / N
            save_idx += 1
 
        if n < nsteps:
            r, p = step_rk4_periodic(r, p, dt)
 
            if (n + 1) % progress_step == 0 or (n + 1) == nsteps:
                percent = 100.0 * (n + 1) / nsteps
                t_now   = (n + 1) * dt
                prefix  = f"[run {run_id}] " if run_id is not None else ""
                k_str   = f" realization {k}/{K}" if (k is not None and K is not None) else ""
                print(
                    f"{prefix}RK4{k_str}: {percent:6.2f}%  "
                    f"step {n+1}/{nsteps}  t={t_now:.4f}",
                    flush=True
                )
 
    return Gamma_acc
 

def run_job(
    run_id,
    N       = 4096,
    K       = 100,
    beta    = 1.0,
    P       = 0.0,
    dt      = 1e-3,
    t_final = 100.0,
    save_every    = 100,
    progress_percent = 1,
    R           = 10.0,
    grid_points = 200_001,
    safety      = 1.2,
    outdir      = "./dat/gamma",
):
    os.makedirs(outdir, exist_ok=True)
 
    nsteps = int(np.round(t_final / dt))
 
    save_steps = list(range(0, nsteps + 1, save_every))
    if save_steps[-1] != nsteps:
        save_steps.append(nsteps)
 
    times  = np.array(save_steps, dtype=float) * dt
    n_save = len(times)
 
    Gamma_acc = np.zeros((n_save, 3, 3), dtype=float)
 
    rng = make_rng()
    sampler_r = make_ratio_uniforms_sampler(
        beta=beta, P=P, rng=rng,
        R=R, grid_points=grid_points, safety=safety
    )
 
    for k in range(1, K + 1):
        state = init_microstate_equilibrium_periodic(
            N=N, beta=beta, P=P,
            R=R, grid_points=grid_points, safety=safety,
            sampler_r=sampler_r,
        )
 
        Gamma_acc = accumulate_one_realization_current_correlator(
            r0=state["r"], p0=state["p"],
            beta=beta, P=P,
            dt=dt, nsteps=nsteps,
            save_every=save_every,
            Gamma_acc=Gamma_acc,
            run_id=run_id, k=k, K=K,
            progress_percent=progress_percent,
        )
 
        print(f"[run {run_id}] Finished realization {k}/{K}", flush=True)
 
    tag = f"N{N}_K{K}_beta{beta}_P{P}_t{t_final}_dt{dt}_run{run_id}"
 
    outfile = os.path.join(outdir, f"Gamma_{tag}.txt")
 
    Gamma_flat = Gamma_acc.reshape(n_save, 9)
 
    header = (
        "times  "
        "G00 G01 G02  G10 G11 G12  G20 G21 G22\n"
        "(Gamma_acc is the raw sum over K realizations; divide by M*K to get the average)"
    )
    np.savetxt(outfile, np.column_stack([times, Gamma_flat]), header=header, comments="# ")
 
    print(f"[run {run_id}] Saved -> {outfile}", flush=True)
 
    return times, Gamma_acc

if __name__ == "__main__":
 
    if len(sys.argv) < 2:
        print("Usage: python current_correlators_drude_weight.py <run_id>")
        sys.exit(1)
 
    run_id = sys.argv[1]
 
    N       = 4096
    K       = 100        # realizations per job
    beta    = 1.0
    P       = 0.0
    dt      = 1e-3
    t_final = 100.0
    save_every = 100
 
    run_job(
        run_id  = run_id,
        N       = N,
        K       = K,
        beta    = beta,
        P       = P,
        dt      = dt,
        t_final = t_final,
        save_every    = save_every,
        progress_percent = 1,
        outdir  = "./dat/gamma",
    )
