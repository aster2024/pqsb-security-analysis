"""Finite checks for affine concentration and the fixed classical list."""
from fractions import Fraction as F
from itertools import product
from math import asin, comb, sin, sqrt

import numpy as np

from pathlib import Path
import runpy

_dag = runpy.run_path(str(Path(__file__).with_name("check_dag.py")))
R = _dag["R"]
T = _dag["T"]


def check_walsh():
    size = 8
    signs = np.array([[(-1)**((h & y).bit_count()) for y in range(size)] for h in range(size)])
    count = 0
    worst = 0
    for mask in range(1, 2**size - 1):
        good = np.array([bool(mask & (1 << i)) for i in range(size)])
        a = np.ones(good.sum()) / np.sqrt(good.sum())
        b = np.ones((~good).sum()) / np.sqrt((~good).sum())
        alpha = signs[:, good].mean(axis=1)
        high = (np.abs(alpha) > .6)
        high[0] = False
        raw = np.sign(alpha[high]) @ signs[high][:, ~good]
        v = b * (1 + (raw-raw.mean()) / 17)
        J = np.outer(a, v)
        assert np.allclose(J @ b, a)
        for h in range(size):
            diag = signs[h, ~good]
            diff = signs[h, good, None] * J - J * diag
            pred = max((1 + s*alpha[h]) * (v @ v - s*(v @ (diag*v))) for s in (-1, 1))
            err = abs(np.linalg.norm(diff, 2)**2 - pred)
            worst = max(err, worst)
            assert err < 1e-12
            count += 1
    print("Walsh comparisons", count, "max absolute squared-norm error", worst)


def check_hyperplane_example():
    for m, modulus in [(1, 3), (2, 7), (3, 11), (4, 19), (5, 37)]:
        size = 1 << m
        def multiply(x, y):
            v = 0
            while y:
                if y & 1:
                    v ^= x
                y >>= 1
                x <<= 1
                if x & size:
                    x ^= modulus
            return v
        spectrum = np.zeros(size**3, dtype=np.int64)
        for x, y in product(range(size), repeat=2):
            spectrum[(x << (2*m)) ^ (y << m) ^ multiply(x, y)] = 1
        for k in range(3*m):
            matrix = spectrum.reshape(-1, 2, 1 << k)
            u, v = matrix[:, 0].copy(), matrix[:, 1].copy()
            matrix[:, 0], matrix[:, 1] = u+v, u-v
        assert spectrum[0] == size**2
        assert np.max(np.abs(spectrum[1:])) == size
        print("Quadratic graph suffix", m, "characters", size**3 - 1,
              "max bias", F(size, size**2))


def walk_states(d, h):
    # Columns: F_0,...,F_{d-1}, B_d,...,B_1, four answers, residual flag.
    # The true prefix of each row is implicit in its channel.
    n = len(h)
    rows = np.arange(n)
    x = np.zeros((n, 2*d+5))
    unit = 1 / sqrt(n * (2*d + sqrt(2) if d else 2))
    x[:, :2*d] = unit
    c = unit * (T / (1-R) if d else 1)
    x[:, 2*d] = c
    x[rows, np.where(h == 0, -1, 2*d+h)] = -c
    for _ in range(8):
        assert abs(np.sum(x*x)-1) < 1e-13
        yield x
        y = np.zeros_like(x)
        y[:, -1] = x[:, -1]
        y[:, 2*d:2*d+4] = -x[rows[:, None], 2*d+(h[:, None] ^ np.arange(4))]
        if d:
            y[:, 1:d] = x[:, :d-1]
            y[:, d+1:2*d] = x[:, d:2*d-1]
            z = -y[:, 2*d].copy()
            y[:, d] = -R*x[:, d-1] - T*z
            y[:, 2*d] = T*x[:, d-1] - R*z
            root = x[:, 2*d-1]
        else:
            root = y[:, 0].copy()
        y[:, 0] = 2*root.mean()-root
        x = y


def check_refinement():
    cases = 0
    refine_error = outer_error = 0.
    for values in product(range(3), repeat=5):
        h = np.asarray(values)
        hits = np.flatnonzero(h == 0)
        if len(hits) < 2:
            continue
        for d in (0, 1, 2):
            for x in walk_states(d, h):
                total = np.sum(x[hits]**2)
                for size in range(1, len(hits)):
                    selected = hits[:size]
                    u = total * size / len(hits)
                    refine_error = max(refine_error, abs(np.sum(x[selected]**2)-u))
                    # Evaluating the row in fresh registers is an isometry.
                    # On its image, membership is a phase on the selected rows.
                    y = x.copy()
                    for m in (1, 3, 5, 7, 9):
                        predicted = sin(m*asin(sqrt(u)))**2
                        outer_error = max(outer_error, abs(np.sum(y[selected]**2)-predicted))
                        cases += 1
                        y[selected] *= -1
                        y = 2*np.sum(x*y)*x-y
    assert cases == 23280 and max(refine_error, outer_error) < 1e-12
    print("Refinement and amplification", cases, "max errors", refine_error, outer_error)


def check_lists():
    # Unconditioned lists may contain repeats. Check the count before deduplication.
    count = 0
    for w in (1, 2, 3):
        M = 2**w
        signs = np.array([[(-1)**((h & y).bit_count()) for y in range(M)]
                          for h in range(1, M)])
        for b in range(1, min(5, M)+1):
            lists = np.array(list(product(range(M), repeat=b)))
            totals = signs[:, lists].sum(axis=2)
            for j in range(b+1):
                expected = comb(b, j)*(M//2)**b
                assert np.all(np.sum(totals == 2*j-b, axis=1) == expected)
            count += len(lists)
    theta = F(1, 3)
    value = theta*(1-theta)**2
    assert (value, 2*value) == (F(4, 27), F(8, 27))
    print("Ordered lists", count, "coefficients", value, 2*value)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks need assertions enabled")
    check_walsh()
    check_hyperplane_example()
    check_refinement()
    check_lists()
