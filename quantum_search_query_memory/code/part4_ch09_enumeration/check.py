"""Numerical checks for quantum enumeration. Python 3.10+ and NumPy.

Run from the paper directory with
    timeout 600s nice -n 19 python3 -I code/part4_ch09_enumeration/check.py
No inputs, network access or output files. All the tests are deterministic.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from itertools import combinations
from math import comb, fsum, isclose, isqrt, pi, sin, sqrt, tan
import numpy as np


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def adv(n, t):
    """Accumulate C(n,j)/C(n,t) backwards to avoid large binomials."""
    t = min(t, n-t)
    def terms():
        ratio = 1.0
        for j in range(t-1, -1, -1):
            ratio *= (j+1)/(n-j)
            yield (1-ratio)*(n-2*j)/sqrt((t-j)*(n-t-j))
    return fsum(terms())


def optimize(n, t):
    """Fit feasible primal and dual matrices without using the formula.

    The polar part of the distance-one cut suggests the primal off-diagonal
    blocks. Group its singular vectors to form PSD factors for the dual.
    A nonnegative least-squares fit with zero residual gives dual feasibility
    if the resulting diagonal costs are bounded. Here the unconstrained
    solution is positive, which is checked explicitly.
    """
    subsets = np.array(list(combinations(range(n), t)))
    h = comb(n, t)
    bits = np.zeros((h, n), dtype=int)
    bits[np.arange(h)[:, None], subsets] = 1
    dist = t - bits @ bits.T
    # Z[j] accumulates Delta_i Hadamard-multiplied by R_ij R_ij^T.
    Z = np.zeros((t, h, h))
    diag = np.zeros((t, h))
    max_cut = 0.0
    for i in range(n):
        yes, no = (np.flatnonzero(bits[:, i] == v) for v in (1, 0))
        cut = np.ix_(yes, no)
        d = dist[cut]
        u, s, vh = np.linalg.svd((d == 1).astype(float), full_matrices=False)
        polar = u @ vh
        if i == 0:
            coeff = np.array([0.0] + [polar[d == j].mean() for j in range(1, t+1)])
            gamma = coeff[dist]
        require(np.max(abs(gamma[cut]-polar)) < 1e-11, "polar fit failed")
        max_cut = max(max_cut, np.linalg.norm(gamma[cut], ord=2))
        groups = np.split(np.arange(len(s)), np.flatnonzero(np.diff(s) < -1e-6)+1)
        require(len(groups) == t and s.min() > 0, "unexpected singular subspaces")
        for j, idx in enumerate(groups):
            r = np.empty((h, len(idx)))
            r[yes], r[no] = u[:, idx], vh.T[:, idx]
            diag[j] += np.sum(r*r, axis=1)
            Z[j] += (r @ r.T) * (bits[:, i, None] != bits[None, :, i])

    target = np.ones((h, h)) - np.eye(h)
    design = Z.reshape(t, -1).T
    weights = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    require(weights.min() > 0, "dual factor weights must be positive")
    residual = np.max(abs(design @ weights-target.ravel()))
    costs = weights @ diag
    dual = costs.max()
    require(max_cut <= 1+1e-11 and not gamma.diagonal().any(), "primal constraint")
    primal = np.max(abs(np.linalg.eigvalsh(gamma))) / max(1.0, max_cut)
    return primal, dual, residual, np.ptp(costs), max_cut


def finite():
    print("N t size formula primal dual half dual_residual diagonal_spread max_cut")
    worst = 0.0
    for n in (8, 10):
        for t in range(1, n//2+1):
            lo, hi, err, spread, cut = optimize(n, t)
            value = adv(n, t)
            worst = max(worst, err, spread, abs(hi-lo), abs(value-lo), abs(value-hi))
            print(n, t, comb(n, t), *(f"{v:.10f}" for v in (value, lo, hi, value/2)),
                  f"{err:.3g}", f"{spread:.3g}", f"{cut:.13f}")
    require(worst < 1e-10, "finite optimization check failed")
    print(f"maximum absolute discrepancy = {worst:.4g}")


def curve():
    # Compare deterministic sums, not simulated query counts or success rates.
    print("N t k F F/sqrt(Nt) Riemann/F layer_distance/F Adv/(2sqrt(Nt))")
    for t in (64, 1024, 16384, 262144):
        n = t*t
        ratio = adv(n, t)/(2*sqrt(n*t))
        for k in (isqrt(t), t//2, t):
            cost = k*sqrt(n)/(sqrt(t)+sqrt(t-k))
            integral = 2*cost/sqrt(n)
            series = fsum(1/sqrt(j) for j in range(t-k+1, t+1))
            distance = fsum((n-2*j)/(2*sqrt((t-j)*(n-t-j))) for j in range(k))
            require(-1e-10 <= integral-series <= 2/sqrt(t-k+1)+1e-10, "sum bound")
            require(isclose(cost/sqrt(n*t), 1-sqrt(1-k/t), abs_tol=1e-14), "curve")
            print(n, t, k, f"{cost:.8f}", *(f"{x:.10f}" for x in (
                cost/sqrt(n*t), series/integral, distance/cost, ratio)))


def baselines():
    lo, hi = pi/4, pi/2
    for _ in range(60):
        v = (lo+hi)/2
        if tan(v) > 2*v:
            hi = v
        else:
            lo = v
    c = sin(v)**2/v
    print(f"restart angle = {v:.13f}, C = {c:.13f}, 1/(2C) = {1/(2*c):.13f}")
    print(f"fraction saved relative to sequential near-certain Grover = {1-2/pi:.12f}")


if __name__ == "__main__":
    print("NumPy", np.__version__)
    finite()
    curve()
    baselines()
