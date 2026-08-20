# Same as the sharp domain wall, but the initial inverse temperature varies
# smoothly across the interface, beta(x) = beta_R + (beta_L - beta_R)/(1 + exp(x/w)).
# Each bond gets its own Gibbs sampler since beta differs bond to bond.
#
# usage: python domain_wall_smooth_simulation.py <job_id>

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

def make_label_coords(N, j0=None):
    if j0 is None:
        j0 = N // 2
    j = np.arange(N)
    x_label = j - j0
    return x_label

def beta_fermi(x, beta_L, beta_R, w):
    return beta_R + (beta_L - beta_R) / (1.0 + np.exp(x / w))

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

def sample_momenta_smooth_beta(N, beta_L, beta_R, w, rng=make_rng()):
    x_site= make_label_coords(N)
    beta_site = beta_fermi(x_site, beta_L, beta_R, w)
    sigma_site = np.sqrt(1.0 / beta_site)
    p = rng.normal(loc=0.0, scale=sigma_site, size=N)
    return p, beta_site, x_site

def sample_stretches_smooth_beta_no_binning(
    N, j0, beta_L, beta_R, rng, w,
    R=10.0, grid_points=200_001, safety=1.2,
):
    # one sampler per bond, one draw each. Slow for large N but exact.
    jb = np.arange(N-1)
    x_bond = (jb + 0.5) - j0
    beta_bond = beta_fermi(x_bond, beta_L, beta_R, w)

    x = np.linspace(-R, R, grid_points)
    Vx = V(x)

    r = np.empty(N-1, dtype=float)

    for j in range(N-1):
        beta = float(beta_bond[j])

        def pdf(z):
            return np.exp(-beta * V(z))

        fx = np.exp(-beta * Vx)
        sqrt_fx = np.sqrt(fx)
        c = 0.0

        umax = safety * np.max(sqrt_fx)
        vx = (x - c) * sqrt_fx
        vmin = safety * np.min(vx)
        vmax = safety * np.max(vx)

        sampler = RatioUniforms(pdf, umax=umax, vmin=vmin, vmax=vmax, c=c, random_state=rng)

        r[j] = sampler.rvs(size=1)[0]

    return r, beta_bond, x_bond

def init_microstate_smooth_beta_no_binning(N, beta_L, beta_R, w, R=10.0, grid_points=200_001, safety=1.2):
    j0 = N // 2
    rng = np.random.default_rng()

    p, beta_site, x_site = sample_momenta_smooth_beta(N, beta_L, beta_R, w, rng)

    r, beta_bond, x_bond = sample_stretches_smooth_beta_no_binning(
        N, j0, beta_L, beta_R, rng, w,
        R=R, grid_points=grid_points, safety=safety
    )

    q = np.empty(N)
    q[0] = 0.0
    q[1:] = np.cumsum(r)

    return {"q": q, "p": p, "r": r, "j0": j0,"x_site": x_site, "beta_site": beta_site, "x_bond": x_bond,"beta_bond": beta_bond}


# dynamics: open chain, fixed-step RK4

def forces_open(q):
    r = q[1:] - q[:-1]
    fp = dV(r)
    F = np.empty_like(q)
    F[0] = fp[0]
    F[1:-1] = fp[1:]-fp[:-1] 
    F[-1] = -fp[-1]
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
    beta_L=1.0,
    beta_R=2.0,
    dt=1e-3,
    w=10,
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
        state = init_microstate_smooth_beta_no_binning(
        N=N,
        beta_L=beta_L,
        beta_R=beta_R,
        w=w,
        R=10.0, grid_points=200_001, safety=1.2
        
    )
        q, p, j0, r = state["q"], state["p"], state["j0"], state["r"]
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
beta_L = 1.0
beta_R = 2.0
t_final=0
dt=1e-3
w=10

x_site, x_bond, u_mean, e_mean, ell_mean, u_se, e_se, ell_se = ensemble_average_profiles_at_time_t(
    t_final,
    N,
    K,
    beta_L,
    beta_R,
    dt,
    w=w,
    save_errors=True
)

import os

os.makedirs("./dat", exist_ok=True)

np.savetxt(
    './dat/1000_w_10/0/u_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(beta_L) + '_' + str(beta_R) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_site, u_mean, u_se],
    header="x_site  u_mean  u_se",
    comments=""
)

np.savetxt(
    './dat/1000_w_10/0/e_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(beta_L) + '_' + str(beta_R) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_site, e_mean, e_se],
    header="x_site  e_mean  e_se",
    comments=""
)

np.savetxt(
    './dat/1000_w_10/0/ell_profile_'+ str(N)+ '_' + str(t_final) + '_' + str(beta_L) + '_' + str(beta_R) +'_' + str(sys.argv[1]) + '.txt',
    np.c_[x_bond, ell_mean, ell_se],
    header="x_bond  ell_mean  ell_se",
    comments=""
)
