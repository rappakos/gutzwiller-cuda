#!/usr/bin/env python3
"""Validation ladder step 4 on the GPU: tdgw against the Python oracle.

    python tests/gpu_vs_reference.py [path/to/tdgw]

Evolves one random 8x8 state on both lattices and compares every amplitude. The
triangular lattice uses three different hoppings so that swapped directions show up.
RK4 is only checked where it is stable (U/J not too large).
"""
import os, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "reference"))
from fieldio import read_field, write_field
from tdgw_reference import TDGW, random_normalized_state, square_lattice, triangular_lattice

L, D, T, DT = 8, 7, 1.0, 2e-3
LATTICES = {
    "square": (square_lattice(L, 1.0, 0.7), ["--Jx", "1", "--Jy", "0.7"]),
    "triangular": (triangular_lattice(L, 1.0, 0.6, 0.8), ["--J1", "1", "--J2", "0.6", "--J3", "0.8"]),
}
# U, V0, {integrator: largest allowed |df|}
CASES = [(-0.5, -2.5e-3, {"splitstep": 1e-3, "rk4": 2e-5}),
         (-2.2, -8e-4, {"splitstep": 1e-3, "rk4": 5e-5}),
         (-8.2, -3.3e-3, {"splitstep": 2e-3})]


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "tdgw")
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
        write_field(a, random_normalized_state(L * L, D, seed=3), L, D)
        f0 = read_field(a)[0].astype(complex)
        f0 /= np.linalg.norm(f0, axis=1, keepdims=True)
        for name, ((A, r2), hop) in LATTICES.items():
            for U, V0, limits in CASES:
                ref = TDGW(A, r2, U, V0, 0.0, D).evolve(f0, T, n_eval=2, rtol=1e-9, atol=1e-11)[1][-1]
                for integ, limit in limits.items():
                    subprocess.run([exe, "--lattice", name, *hop, "--load", a, "--dump", b,
                                    "--U", str(U), "--V0", str(V0), "--dt", str(DT),
                                    "--steps", str(round(T / DT)), "--integrator", integ],
                                   check=True, stdout=subprocess.DEVNULL)
                    err = np.abs(read_field(b)[0] - ref).max(); good = err < limit; ok &= bool(good)
                    print(f"{name:10s} U={U:5.1f} {integ:9s} max|df|={err:.1e} (limit {limit:.0e}) "
                          f"{'PASS' if good else 'FAIL'}")
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
