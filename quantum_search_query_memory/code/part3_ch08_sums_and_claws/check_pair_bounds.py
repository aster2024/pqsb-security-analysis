"""Check the pair and triple exponents, integer budgets and deletion identities."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt, sqrt

import numpy as np


def check_powers():
    expected = [(2, 3, 1, 2), (3, 5, 3, 4), (10, 17, 55, 68),
                (17, 29, 191, 232), (58, 99, 655, 792), (99, 169, 2239, 2704)]
    p, b = F(3, 2), F(1, 4)
    for n, (i, j, k, m) in enumerate(expected):
        a = 1 / (3 - p)
        c = 1 - a + a*b
        assert p + b <= 2 and (a, c) == (F(i, j), F(k, m))
        edge = (F(2, 3) - a) / (a + c)
        print("Pairs", n, a, c, edge)
        if n == 1:
            assert (1 - a)/(3*c) == F(8, 45)
            assert (1 + 2*a)/(3*c) == F(44, 45)
            exponent = ((1-a) - (1+2*a)*F(2, 25))/(3*c)
            assert exponent == F(112, 1125)
            assert exponent > F(2, 9) - F(14, 9)*F(2, 25) == F(22, 225)
            assert exponent > 1/6 - (1/6+1/sqrt(2))*2/25
        p, b = 1 + a/2, (1+a*b)/2
    assert edge == F(656, 11469) and edge > 1-2*sqrt(2)/3
    alpha = sqrt(2)/4
    print("Triple", (3 + alpha)/(7 + 2*alpha))
    assert (3 + alpha)/(7 + 2*alpha) > (4.5 + alpha)/(10.5 + 2*alpha) > 19/44
    sigma = F(1, 40)
    assert (40-11*sigma)/92 == F(1589, 3680)
    assert (40-11*sigma)/92 > max((13-2*sigma)/30,
                                 (3+alpha-3*alpha*sigma)/(7+2*alpha))


def check_budgets():
    pairs = triples = 0
    for n in range(2, 160):
        for t in range(1, n + 1):
            for k in range(1, n//2 + 1):
                if k*k*n <= t**3 and t*t <= k*n:
                    b = k*n//(t*t)
                    hits = F(t*t*b, n)
                    assert 1 <= b and b*b*t <= n and F(k, 2) <= hits <= k
                    assert F(t*b, n) <= F(k, t)
                    pairs += 1
            if t*t >= n and t**3 <= n*n:
                b = isqrt(n*n//(t**3))
                hits = F(t*t*b, n)
                assert 1 <= b and b*b*t <= n and F(t, 4) <= hits*hits <= t
                assert t**3*b*b <= n*n
                triples += 1
    assert (pairs, triples) == (63246, 1477)
    print("Integer budgets", pairs, triples)


def check_deletion():
    rows, labels, length = 4, 3, 4
    rng = np.random.default_rng(1209)

    def unitary():
        a = rng.normal(size=(rows, rows)) + 1j*rng.normal(size=(rows, rows))
        return np.linalg.qr(a)[0]

    def norm2(a):
        return np.vdot(a, a).real

    phase = np.exp(2j*np.pi*rng.random(size=(length, rows, labels)))
    gate = [unitary() for _ in range(length)]
    cases = 0
    err = np.zeros(4)
    for table in product(range(labels), repeat=rows):
        for i, j in combinations(range(rows), 2):
            if table[i] != table[j]:
                continue
            proj = np.diag([float(k in (i, j)) for k in range(rows)])
            keep = np.eye(rows)-proj
            for c in range(rows):
                if c in (i, j):
                    continue
                cases += 1
                f = rng.normal(size=rows) + 1j*rng.normal(size=rows)
                # Run the full and deleted blocks on the original and modified tables.
                u, v, up, vp = [f.copy() for _ in range(4)]
                for step in range(length):
                    ph = phase[step, np.arange(rows), list(table)]
                    w = gate[step] @ np.diag(ph)
                    ph[c] = phase[step, c, table[i]]
                    wp = gate[step] @ np.diag(ph)
                    d = u-v
                    x = up-u-(vp-v)
                    dc = w @ (keep @ d + proj @ u)
                    a, b = keep @ x, proj @ (up-u)
                    xc = wp @ (a+b) + (wp-w) @ d
                    err[2] = max(err[2], abs(norm2(a+b)-norm2(a)-norm2(b)))
                    err[3] = max(err[3], abs(norm2(dc)-norm2(keep @ d)-norm2(proj @ u)))
                    u, v, up, vp = w @ u, w @ keep @ v, wp @ up, wp @ keep @ vp
                    err[0] = max(err[0], np.linalg.norm(dc-(u-v)))
                    err[1] = max(err[1], np.linalg.norm(xc-(up-u-(vp-v))))
    print("Deletion", cases, cases*length, err)
    assert cases == 324 and max(err) < 1e-11


if __name__ == "__main__":
    check_powers()
    check_budgets()
    check_deletion()
