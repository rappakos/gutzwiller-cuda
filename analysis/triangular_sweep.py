#!/usr/bin/env python3
"""Order versus anisotropy from a reference/triangular_protocol.py run.

    python analysis/triangular_sweep.py results/triangular --out results/triangular/sweep.png

Prints, per case, late-time averages (second half of the run, or --last frames) and draws |b(k)|^2
averaged over the same frames. Columns:
    C_K        coherent weight at the band maxima +-Q (1 = perfect; flat = no structure)
    core       the same within a quarter of the window radius: sharp peaks only
    peak, off  weight at the strongest point wherever it is, and its distance from +-Q
    chi_net/loc  chirality; local >> |net| means opposite domains
    |C(l)|     phase coherence at distance l along a2, normalized by the local |b|
A second table gives the last frame in the paper's own quantities (PRA 90, 053607, Figs. 5
and 7): N0, C (all six neighbours), pair density D and Re C(l) along a2, all per atom.
"""
import argparse, glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "reference")]
import tof
from fieldio import read_field
from triangular_protocol import CASES, final_params


def coherence(psi, l):
    a, b = psi[:-l], psi[l:]
    return abs((a.conj() * b).sum()) / (np.abs(a) * np.abs(b)).sum()


def paper_quantities(path, lmax=8):
    """N0/N, C/N, D/N and Re C(l)/N for l = 1..lmax, as defined in the paper."""
    psi, N, N0 = tof.load_field(path); L = len(psi)
    f, _, D = read_field(path); m = np.arange(D)
    pairs = (np.abs(f) ** 2 * m * (m - 1) / 2).sum()
    bond = lambda dx, dy: (psi[:L - dy, :L - dx].conj() * psi[dy:, dx:]).sum().real   # open edges
    C = 2 * (bond(1, 0) + bond(0, 1) + bond(1, 1))
    return [N0 / N, C / N, pairs / N] + [bond(0, l) / N for l in range(1, lmax + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", nargs="?", default="results/triangular")
    ap.add_argument("--out", default="results/triangular/sweep.png")
    ap.add_argument("--last", type=int, help="average the last N frames instead of half the run")
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = [c for c in CASES if glob.glob(f"{args.dir}/{c}_*.bin")]
    if not cases: sys.exit(f"no frames in {args.dir}")
    fig, axes = plt.subplots(2, (len(cases) + 1) // 2, figsize=(3.1 * ((len(cases) + 1) // 2), 6.4),
                             squeeze=False, layout="constrained")
    print("case alpha J2/J1   N0/N   C_K  (flat)  core (flat)  peak   off    chi_net chi_loc  |C(1)| |C(2)| |C(4)| |C(8)| |C(16)|")
    for ax, case in zip(axes.flat, cases):
        alpha, J2, *_ = final_params(case)
        files = sorted(glob.glob(f"{args.dir}/{case}_*.bin")); files = files[-args.last:] if args.last else files[len(files) // 2:]
        rows, power = [], 0.0
        for path in files:
            psi, N, N0 = tof.load_field(path)
            C, _, _, flat = tof.kpoint_weights(psi, 1, J2, 1)
            core, _, _, cflat = tof.kpoint_weights(psi, 1, J2, 1, win=0.05)
            rows.append([N0 / N, C, flat, core, cflat, *tof.strongest_peak(psi, 1, J2, 1), *tof.chirality(psi),
                         *(coherence(psi, l) for l in (1, 2, 4, 8, 16))])
            w = np.abs(np.fft.fft2(psi)) ** 2; power = power + w / w.mean()
        r = np.mean(rows, axis=0)
        print(f"({case})  {alpha:.1f}  {J2:.3f}  {r[0]:.3f}  {r[1]:.3f} ({r[2]:.3f})  {r[3]:.3f} ({r[4]:.3f})  "
              f"{r[5]:.3f}  {r[6]:.3f}  {r[7]:+.3f}  {r[8]:.3f}   " + "  ".join(f"{v:.2f} " for v in r[9:]))
        L = power.shape[0]; p = np.fft.fftshift(power / len(files))
        f = np.fft.fftshift(np.fft.fftfreq(L)); FX, FY = np.meshgrid(f, f)
        for n1 in (-1, 0, 1):
            for n2 in (-1, 0, 1):
                k = ((FX + n1)[..., None] * tof._B1 + (FY + n2)[..., None] * tof._B2) / np.pi
                im = ax.pcolormesh(k[..., 0], k[..., 1], p, vmin=0, vmax=10, cmap="inferno", rasterized=True)
        for q in tof.band_max_k(1, J2, 1)[0]:
            ax.plot(*q, "o", mfc="none", mec="cyan", ms=13, mew=1)
        ax.set(xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect="equal",
               title=rf"({case}) $\alpha$={alpha:.1f}, $J_2/J_1$={J2:.2f}")
    print("\nlast frame:  N0/N   C/N    D/N    Re C(l)/N, l = 1..8")
    for case in cases:
        q = paper_quantities(sorted(glob.glob(f"{args.dir}/{case}_*.bin"))[-1])
        print(f"({case})          {q[0]:.3f}  {q[1]:+.2f}  {q[2]:.3f}  " + " ".join(f"{v:+.2f}" for v in q[3:]))
    for ax in axes.flat[len(cases):]: ax.set_visible(False)
    fig.supxlabel(r"$k_x\ (\pi/a)$"); fig.supylabel(r"$k_y\ (\pi/a)$")
    fig.colorbar(im, ax=axes, label=r"$|b(k)|^2$ / mean", shrink=0.6)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=110); print("wrote", args.out)


if __name__ == "__main__":
    main()
