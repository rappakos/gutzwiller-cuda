#!/usr/bin/env python3
"""Check the triangular order measures in analysis/tof.py on fields with known answers.

    python tests/test_tof_triangular.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
import tof


def cloud(L=64, width=0.13):
    c = (L - 1) / 2.0; y, x = np.mgrid[0:L, 0:L]
    X, Y = (x - c) - 0.5 * (y - c), np.sqrt(3) / 2 * (y - c)
    return x, y, np.exp(-(X ** 2 + Y ** 2) / (2 * (width * L) ** 2))


def main():
    # Band maxima for J1=J3=1: k.a1=t, k.a3=-t, cos t = -1/(2 J2) above J2=1/2, else t=pi.
    for J2 in (1.0, 0.9, 1 / np.sqrt(2), 0.55, 0.5232, 0.4, 0.0):
        peaks, E = tof.band_max_k(1.0, J2, 1.0)
        t = np.arccos(-1 / (2 * J2)) if J2 > 0.5 else np.pi
        exact = 1 / J2 + 2 * J2 if J2 > 0.5 else 4 - 2 * J2
        k = np.linalg.solve(np.array([tof._A1, tof._A3]), [t, -t]) / np.pi
        G = [(n * tof._B1 + m * tof._B2) / np.pi for n in range(-2, 3) for m in range(-2, 3)]
        off = min(np.hypot(*(p - s * k - g)) for p in peaks for s in (1, -1) for g in G)
        assert abs(E - exact) < 1e-6 and off < 1e-3, (J2, E, exact, off)
    assert len(tof.band_max_k(1, 1, 1)[0]) == 6

    x, y, amp = cloud()
    spiral = amp * np.exp(2j * np.pi / 3 * (x + y))              # one chirality
    tot, wp, wm, flat = tof.kpoint_weights(spiral, 1, 1, 1)
    assert tot > 0.99 and min(wp, wm) < 0.01 and flat < 0.1, (tot, wp, wm, flat)
    tot2, wp2, wm2, _ = tof.kpoint_weights(np.conj(spiral), 1, 1, 1)
    assert tot2 > 0.99 and abs(wp2 - wm) < 1e-9 and abs(wm2 - wp) < 1e-9
    step = 2 * 2 / np.sqrt(3) / 64                               # momentum grid of the 64 x 64 field
    share, off = tof.strongest_peak(spiral, 1, 1, 1); assert off < step and share > 0.5, (share, off)
    q = 0.9 * tof.band_max_k(1, 1, 1)[0][0] * np.pi             # order shifted off the K-point
    moved = amp * np.exp(1j * ((q @ tof._A1) * x + (q @ tof._A2) * y))
    _, off = tof.strongest_peak(moved, 1, 1, 1); assert abs(off - 0.4 / 3) < step, off
    net, loc = tof.chirality(spiral); net2, _ = tof.chirality(np.conj(spiral))
    assert abs(abs(net) - 1) < 1e-6 and abs(loc - 1) < 1e-6 and abs(net + net2) < 1e-9

    both = np.where(x < 32, spiral, np.conj(spiral))             # two opposite domains
    net, loc = tof.chirality(both); assert abs(net) < 0.1 and loc > 0.9, (net, loc)
    assert tof.kpoint_coherence(amp + 0j, 1, 1, 1) < 0.01        # k=0 condensate
    print("PASS")


if __name__ == "__main__":
    main()
