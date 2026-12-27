#!/usr/bin/env python3
"""Quench protocol of Rapp, PRA 90, 053607 (2014) [arXiv:1401.3966], cases (a)-(h).

    python reference/triangular_protocol.py                      # parameters + energy check
    python reference/triangular_protocol.py --run build/tdgw     # all cases to 200 ms
    python reference/triangular_protocol.py --run build/tdgw --cases af --ms 600

Initial state: Gutzwiller ground state at V_L = 5.5 E_R, a_s = +400 a_B, 60 Hz trap,
N = 2260. At t = 0: V_L = 3 E_R, a_s = -50 a_B, 30 Hz anti-trap, and one of eight
lattice anisotropies alpha (J1 = J3 >= J2). tdgw works in units of J1 = 1.

Trap units. The paper gives V0/E_R = 2.78e-8 nu^2 without saying what r is measured
in. The number fits r in units of lambda_L/2, while tdgw uses the lattice spacing
2 lambda_L/3, hence the factor 16/9. The total energies quoted in the paper (-46.31
and -38.15 E_R) are reproduced to 2% that way; without the factor the second is 19% off.

The paper does not state the Fock cutoff, time step or boundary conditions. The state
prepared here has no noise: which chirality wins is decided by rounding.
"""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fieldio import write_field

# Table III: alpha, J1/E_R (= J3), J2/E_R, u
CASES = {"a": (0.0, 0.0133173, 0.0133173, 0.226388), "b": (0.1, 0.0139504, 0.0121748, 0.226222),
         "c": (0.2, 0.014631, 0.0111764, 0.225722), "d": (0.3, 0.015362, 0.0103051, 0.224902),
         "e": (0.4, 0.0161468, 0.0095464, 0.223772), "f": (0.5, 0.0169886, 0.008888, 0.222343),
         "g": (0.6, 0.0178908, 0.00831952, 0.220625), "h": (0.7, 0.0188569, 0.00783222, 0.218627)}
J_INIT, U_OVER_J_INIT, N_TOT = 0.00221681, 582.0, 2260.0     # Table I at 5.5 E_R; Sec. III, IV
ER_PER_MS = 2 * np.pi * 9.4                                  # E_R/hbar = 2 pi x 9.4 kHz (Eq. 11)
TRAP = 2.78e-8 * 16.0 / 9.0                                  # V0/E_R per Hz^2, per site^2 (Eq. 12)
KL_AS = 2 * np.pi / 736.65e-9 * 5.29177e-11                  # k_L x Bohr radius
D = 7


def final_params(case):
    """(alpha, J2, U, V0, J1 t per ms), energies in units of J1."""
    alpha, J1, J2, u = CASES[case]
    U = 8 * np.pi * (-50 * KL_AS) * u * 0.848035             # Eq. (13)
    return alpha, J2 / J1, U / J1, -TRAP * 30 ** 2 / J1, J1 * ER_PER_MS


def neighbour_sum(p, L):
    p = np.pad(p.reshape(L, L), 1)
    return (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] + p[2:, 2:] + p[:-2, :-2]).ravel()


def ground_state(J, mu0, V0, L=80, mix=0.3, seed=0.05, iters=600, tol=1e-9):
    """Same iteration as ground_state.gs_solve (U = 1, isotropic), all sites at once."""
    c = (L - 1) / 2.0; y, x = np.mgrid[0:L, 0:L]
    r2 = (((x - c) - 0.5 * (y - c)) ** 2 + 0.75 * (y - c) ** 2).ravel()
    N = L * L; i = np.arange(N); m = np.arange(D); cup = np.sqrt(m[1:])
    eps = 0.5 * m * (m - 1) + (V0 * r2 - mu0)[:, None] * m
    f = np.zeros((N, D)); n0 = eps.argmin(axis=1); f[i, n0] = 1.0
    for s in (1, -1):
        ok = (n0 + s >= 0) & (n0 + s < D); f[i[ok], n0[ok] + s] += seed
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    order = lambda f: (f[:, :-1] * cup * f[:, 1:]).sum(axis=1)
    psi = order(f)
    for _ in range(iters):
        h = np.zeros((N, D, D)); h[:, m, m] = eps
        off = -J * neighbour_sum(psi, L)[:, None] * cup
        h[:, m[:-1], m[1:]] = off; h[:, m[1:], m[:-1]] = off
        f = np.linalg.eigh(h)[1][:, :, 0]
        f *= np.sign(f[i, np.abs(f).argmax(axis=1)])[:, None]
        new = order(f); change = np.abs(new - psi).max(); psi = (1 - mix) * psi + mix * new
        if change < tol: break
    else:
        raise RuntimeError(f"ground state not converged (change {change:.1e})")
    n = (f ** 2 * m).sum(axis=1); psi = order(f)
    return f, dict(N=n.sum(), r2n=(r2 * n).sum(), K=-(psi * neighbour_sum(psi, L)).sum(),
                   N0=(psi ** 2).sum(), edge=max(n.reshape(L, L)[0].max(), n.reshape(L, L)[:, 0].max()))


def initial_state(L):
    """Paper's initial state on an L x L grid (solved on 80 x 80, padded with vacuum)."""
    U = U_OVER_J_INIT * J_INIT; V0 = TRAP * 60 ** 2 / U
    mu0 = V0 * N_TOT * np.sqrt(0.75) / np.pi                 # n=1 disk
    for _ in range(3):
        f, info = ground_state(1 / U_OVER_J_INIT, mu0, V0)
        if abs(info["N"] - N_TOT) < 0.5: break
        mu0 *= N_TOT / info["N"]
    assert info["edge"] < 1e-9 and L >= 80 and L % 2 == 0
    o = (L - 80) // 2; F = np.zeros((L, L, D), complex); F[..., 0] = 1.0
    F[o:o + 80, o:o + 80] = f.reshape(80, 80, D)
    return F.reshape(-1, D), dict(info, mu0=mu0, V0=V0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", metavar="TDGW", help="path to the tdgw binary; omit to only print")
    ap.add_argument("--cases", default="abcdefgh")
    ap.add_argument("--ms", type=float, default=200.0, help="evolution time")
    ap.add_argument("--dt", type=float, default=0.005, help="time step in 1/J1")
    ap.add_argument("--L", type=int, default=160, help="grid (paper: 192; cloud radius stays < 60)")
    ap.add_argument("--frames", type=int, default=10, help="field dumps per run")
    ap.add_argument("--jobs", type=int, default=2, help="runs sharing the GPU")
    ap.add_argument("--out", default="results/triangular")
    args = ap.parse_args()

    F, s = initial_state(args.L)
    print(f"initial: J/U={1/U_OVER_J_INIT:.5f} V0/U={s['V0']:.3e} mu0/U={s['mu0']:.4f} N={s['N']:.1f} "
          f"N0/N={s['N0']/s['N']:.3f} K/(N J)={s['K']/s['N']:+.3f}")
    for VL, J, paper in ((2, 0.0295701, -46.31), (3, 0.0133173, -38.15)):
        print(f"  E_tot after quench to {VL} E_R: {J*s['K'] - TRAP*900*s['r2n']:.2f} E_R (paper {paper})")

    def run(case):
        alpha, J2, U, V0, rate = final_params(case)
        per = max(1, round(args.ms * rate / args.dt / args.frames))
        cmd = [args.run or "tdgw", "--lattice", "triangular", "--J1", "1", "--J2", f"{J2:.6f}", "--J3", "1",
               "--load", f"{args.out}/init.bin", "--U", f"{U:.5f}", "--V0", f"{V0:.7f}", "--dt", str(args.dt),
               "--steps", str(per * args.frames), "--diag", str(per), "--dump-every", str(per),
               "--dump-prefix", f"{args.out}/{case}"]
        print(f"({case}) alpha={alpha:.1f} J2/J1={J2:.4f} U/J1={U:.3f} V0/J1={V0:.6f}\n    {' '.join(cmd)}", flush=True)
        if args.run:
            with open(f"{args.out}/{case}.log", "w") as log:
                subprocess.run(cmd, check=True, stdout=log)
            print(f"({case}) done", flush=True)

    if args.run:
        os.makedirs(args.out, exist_ok=True); write_field(f"{args.out}/init.bin", F, args.L, D)
    with ThreadPoolExecutor(args.jobs if args.run else 1) as pool:
        list(pool.map(run, args.cases))


if __name__ == "__main__":
    main()
