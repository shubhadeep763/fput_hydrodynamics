# Domain wall problem for the FPUT chain: left half at beta_L, right half at beta_R
# (P = 0 on both sides), evolved with RK4 on an open chain. Ensemble averages of
# the momentum, energy and stretch profiles at time t_final are written to disk.
#
# usage: python domain_wall_sharp_simulation.py <job_id> <seed>

from scipy.stats.sampling import RatioUniforms
import matplotlib.pyplot as plt
import numpy as np
import sys


def V(r):
    return 0.5*r*r + (1.0/3.0)*r**3 + 0.25*r**4

def dV(r):
    return r + r**2 + r**3


def make_rng(base_seed=12346, run_id=0):
    return np.random.default_rng(base_seed + run_id)

def make_label_coords(N, j0=None):
    if j0 is None:
        j0 = N // 2
    j = np.arange(N)
    x_label = j - j0
    return j0, j, x_label


def sample_momenta(N, j0, beta_L, beta_R, rng):
    p = np.empty(N, dtype=float)

    sigma_L = np.sqrt(1.0 / beta_L)
    sigma_R = np.sqrt(1.0 / beta_R)

    p[:j0+1] = rng.normal(loc=0.0, scale=sigma_L, size=j0+1)
    p[j0+1:] = rng.normal(loc=0.0, scale=sigma_R, size=N-(j0+1))

    return p

# ratio-of-uniforms sampler for rho(r) ~ exp(-beta V(r))
def make_ratio_uniforms_sampler(beta, rng, R=10.0, grid_points=200_001, safety=1.2):
    def pdf(r):
        return np.exp(-beta * V(r))

    x = np.linspace(-R, R, grid_points)
    c = 0.0   # mode of the density

    fx = pdf(x)
    sqrt_fx = np.sqrt(fx)

    umax = safety * np.max(sqrt_fx)
    vx = (x - c) * sqrt_fx
    vmin = safety * np.min(vx)
    vmax = safety * np.max(vx)

    return RatioUniforms(pdf, umax=umax, vmin=vmin, vmax=vmax, c=c, random_state=rng)

def sample_stretches(N, j0, beta_L, beta_R, rng, R=10.0, grid_points=200_001, safety=1.2):
    sampler_L = make_ratio_uniforms_sampler(beta_L, rng, R=R, grid_points=grid_points, safety=safety)
    sampler_R = make_ratio_uniforms_sampler(beta_R, rng, R=R, grid_points=grid_points, safety=safety)

    r = np.empty(N-1, dtype=float)

    n_left_bonds = j0
    r[:n_left_bonds] = sampler_L.rvs(size=n_left_bonds)
    r[n_left_bonds:] = sampler_R.rvs(size=(N-1) - n_left_bonds)

    return r

def positions_from_stretches(r, q0=0.0):
    N = r.size + 1
    q = np.empty(N, dtype=float)
    q[0] = q0
    q[1:] = q0 + np.cumsum(r)
    return q

def energy_per_site(q, p):
    N = p.size
    r = q[1:] - q[:-1]

    e = 0.5 * p**2
    e[:-1] += 0.5 * V(r)
    e[1:]  += 0.5 * V(r)
    return e


def init_microstate_domain_wall(
    N=50_000,
    beta_L=1.0,
    beta_R=2.0,
    base_seed=12346,
    run_id=0,
    R=10.0,
    grid_points=200_001,
    safety=1.2,
):
    j0, j, x_label = make_label_coords(N)
    rng = make_rng(base_seed, run_id)

    p = sample_momenta(N, j0, beta_L, beta_R, rng)
    r = sample_stretches(N, j0, beta_L, beta_R, rng, R=R, grid_points=grid_points, safety=safety)
    q = positions_from_stretches(r, q0=0.0)

    return {
        "q": q,
        "p": p,
        "j0": j0,
        "r": r,
        "x_label": x_label,
        "beta_L": beta_L,
        "beta_R": beta_R,
        "seed": base_seed + run_id,
    }


# dynamics: open chain, fixed-step RK4

def forces_open(q):
    r = q[1:] - q[:-1]
    fp = dV(r)
    F = np.empty_like(q)
    F[0] = fp[0]
    F[1:-1] = -fp[:-1] + fp[1:]
    F[-1] =-fp[-1]
    return F

def rhs(q, p):
    dqdt = p
    dpdt = forces_open(q)
    return dqdt, dpdt

def step_rk4(q, p, dt):
    k1_q, k1_p = rhs(q, p)

    k2_q, k2_p = rhs(q + 0.5*dt*k1_q, p + 0.5*dt*k1_p)

    k3_q, k3_p = rhs(q + 0.5*dt*k2_q, p + 0.5*dt*k2_p)

    k4_q, k4_p = rhs(q + dt*k3_q, p + dt*k3_p)

    q_new = q + (dt/6.0)*(k1_q + 2.0*k2_q + 2.0*k3_q + k4_q)
    p_new = p + (dt/6.0)*(k1_p + 2.0*k2_p + 2.0*k3_p + k4_p)

    return q_new, p_new

def simulate_rk4(q0, p0, dt, nsteps, save_every=100):
    q = q0.copy()
    p = p0.copy()

    times = []
    Q = []
    P = []

    for n in range(nsteps + 1):
        do_save = (n % save_every == 0) or (n == nsteps)
        if do_save:
            times.append(n*dt)
            Q.append(q.copy())
            P.append(p.copy())
        if n < nsteps:
            q, p = step_rk4(q, p, dt)

    return np.array(times), np.array(Q), np.array(P)

def evolve_rk4_final(q0, p0, dt, nsteps):
    q = q0.copy()
    p = p0.copy()
    for _ in range(nsteps):
        q, p = step_rk4(q, p, dt)
    return q, p


# stretch (bond), momentum and energy (site) fields
def compute_fields(q, p):
    N = p.size
    r = q[1:] - q[:-1]
    Vr = V(r)

    e = np.empty(N, dtype=float)
    e[0] = 0.5*p[0]**2 + 0.5*Vr[0]
    e[1:-1] = 0.5*p[1:-1]**2 + 0.5*(Vr[1:] + Vr[:-1])
    e[-1] = 0.5*p[-1]**2 + 0.5*Vr[-1]

    u = p.copy()
    ell = r.copy()
    return ell, u, e


def ensemble_average_profiles_at_time_t(
    t_final,
    N=1000,
    K=200,
    beta_L=1.0,
    beta_R=2.0,
    dt=1e-3,
    save_errors=True,
    base_seed=12345,
    save_every=100
):
    j0 = N // 2
    x_site = np.arange(N) - j0
    x_bond = (np.arange(N-1) + 0.5) - j0

    nsteps = int(np.round(t_final / dt))

    sum_u = np.zeros(N)
    sum_e = np.zeros(N)
    sum_ell = np.zeros(N-1)

    sum_u2 = np.zeros(N)
    sum_e2 = np.zeros(N)
    sum_ell2 = np.zeros(N-1)

    for _ in range(K):
        state = init_microstate_domain_wall(
        N=N,
        beta_L=beta_L,
        beta_R=beta_R,
        base_seed=base_seed+_,
        run_id=0
    )
        q, p, j0, r = state["q"], state["p"], state["j0"], state["r"]
        t, q_t, p_t = simulate_rk4(q, p, dt=dt, nsteps=nsteps, save_every=save_every)
        ell, u, e = compute_fields(q_t[-1], p_t[-1])

        sum_u += u
        sum_e += e
        sum_ell += ell

        sum_u2 += u*u
        sum_e2 += e*e
        sum_ell2 += ell*ell
        print(_, flush=True)

    u_mean = sum_u / K
    e_mean = sum_e / K
    ell_mean = sum_ell / K

    # standard error of the mean
    u_se = np.sqrt(np.maximum(sum_u2 / K - u_mean**2, 0.0) / K)
    e_se = np.sqrt(np.maximum(sum_e2 / K - e_mean**2, 0.0) / K)
    ell_se = np.sqrt(np.maximum(sum_ell2 / K - ell_mean**2, 0.0) / K)

    return (x_site, x_bond, u_mean, e_mean, ell_mean, u_se, e_se, ell_se)

N = 1000
K =200
beta_L = 1.0
beta_R = 5.0
seed = int(sys.argv[2])
t_final=0
dt=1e-3
save_dt=1
save_every = int(np.round(save_dt / dt))

x_site, x_bond, u_mean, e_mean, ell_mean, u_se, e_se, ell_se = ensemble_average_profiles_at_time_t(
    t_final,
    N,
    K,
    beta_L,
    beta_R,
    dt,
    save_errors=True,
    base_seed=seed
)

import os

os.makedirs("./dat", exist_ok=True)

np.savetxt(
    './dat/1000/0/u_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(beta_L) + '_' + str(beta_R) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_site, u_mean, u_se],
    header="x_site  u_mean  u_se",
    comments=""
)

np.savetxt(
    './dat/1000/0/e_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(beta_L) + '_' + str(beta_R) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_site, e_mean, e_se],
    header="x_site  e_mean  e_se",
    comments=""
)

np.savetxt(
    './dat/1000/0/ell_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(beta_L) + '_' + str(beta_R) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_bond, ell_mean, ell_se],
    header="x_bond  ell_mean  ell_se",
    comments=""
)
