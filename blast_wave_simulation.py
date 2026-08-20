# Blast problem for the FPUT chain: a cold chain (p = 0, r = 0) with a hot core
# of jc sites at temperature Tc in the middle. Evolved with RK4 on an open chain,
# ensemble-averaged profiles at t_final are written to disk.
#
# usage: python blast_wave_simulation.py <job_id>

from scipy.stats.sampling import RatioUniforms
import matplotlib.pyplot as plt
import numpy as np
import sys


def V(r):
    return 0.5*r*r + (1.0/3.0)*r**3 + 0.25*r**4

def dV(r):
    return r + r**2 + r**3


def make_rng():
    return np.random.default_rng()

def make_ratio_uniforms_sampler(beta, rng, R=10.0, grid_points=200_001, safety=1.2):
    def pdf(r):
        return np.exp(-beta * V(r))

    x = np.linspace(-R, R, grid_points)
    c = 0.0

    fx = pdf(x)
    sqrt_fx = np.sqrt(fx)

    umax = safety * np.max(sqrt_fx)
    vx = (x - c) * sqrt_fx
    vmin = safety * np.min(vx)
    vmax = safety * np.max(vx)

    return RatioUniforms(pdf, umax=umax, vmin=vmin, vmax=vmax, c=c, random_state=rng)


def init_microstate_blast(
    N=10_000,
    Tc=1.0,            # core temperature
    jc=50,             # number of core sites
    R=10.0,
    grid_points=200_001,
    safety=1.2
):
    rng = make_rng()

    Ncold = N - jc
    NL = Ncold // 2
    NR = Ncold - NL

    j_start = NL
    j_end = j_start + jc - 1

    p = np.zeros(N, dtype=float)
    r = np.zeros(N-1, dtype=float)

    core_sites = np.arange(j_start, j_end + 1)
    p[core_sites] = rng.normal(loc=0.0, scale=np.sqrt(Tc), size=jc)

    # bonds internal to the core are thermal; the two bonds joining the core
    # to the cold region are left at r = 0
    beta_c = 1.0 / Tc
    sampler_c = make_ratio_uniforms_sampler(beta_c, rng, R=R, grid_points=grid_points, safety=safety)

    core_internal_bonds = np.arange(j_start, j_end)
    r[core_internal_bonds] = sampler_c.rvs(size=core_internal_bonds.size)

    if j_start - 1 >= 0:
        r[j_start - 1] = 0.0
    if j_end <= N - 2:
        r[j_end] = 0.0

    q = np.empty(N, dtype=float)
    q[0] = 0.0
    q[1:] = np.cumsum(r)

    j0 = N // 2
    x_site = np.arange(N) - j0
    x_bond = (np.arange(N-1) + 0.5) - j0

    return {
        "q": q,
        "p": p,
        "r": r,
        "core_sites": core_sites,
        "core_internal_bonds": core_internal_bonds,
        "j_start": j_start,
        "j_end": j_end,
        "Tc": Tc,
        "beta_c": beta_c,
        "x_site": x_site,
        "x_bond": x_bond,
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
    Tc=1.0,
    jc=10,
    dt=1e-3,
    save_errors=True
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

    for k in range(K):
        state = init_microstate_blast(
                N=N,
                Tc=Tc,
                jc=jc,
                R=10.0,
                grid_points=200_001,
                safety=1.2   
    )
        q, p, r = state["q"], state["p"], state["r"]
        qf, pf = evolve_rk4_final(q, p, dt, nsteps)
        ell, u, e = compute_fields(qf, pf)

        sum_u += u
        sum_e += e
        sum_ell += ell

        sum_u2 += u*u
        sum_e2 += e*e
        sum_ell2 += ell*ell
        print(k, flush=True)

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
Tc = 1.0
t_final=0
dt=1e-3
jc=20

x_site, x_bond, u_mean, e_mean, ell_mean, u_se, e_se, ell_se = ensemble_average_profiles_at_time_t(
    t_final,
    N,
    K,
    Tc,
    jc,
    dt,
    save_errors=True
)

import os

os.makedirs("./dat", exist_ok=True)

np.savetxt(
    './dat/1000_w_10/0/u_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(Tc) + '_' + str(jc) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_site, u_mean, u_se],
    header="x_site  u_mean  u_se",
    comments=""
)

np.savetxt(
    './dat/1000_w_10/0/e_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(Tc) + '_' + str(jc) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_site, e_mean, e_se],
    header="x_site  e_mean  e_se",
    comments=""
)

np.savetxt(
    './dat/1000_w_10/0/ell_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(Tc) + '_' + str(jc) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_bond, ell_mean, ell_se],
    header="x_bond  ell_mean  ell_se",
    comments=""
)
