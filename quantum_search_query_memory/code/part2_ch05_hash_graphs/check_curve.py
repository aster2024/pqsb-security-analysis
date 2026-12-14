"""Reproduce the fixed-list collision curve and test the Walsh walk."""
from decimal import Decimal, localcontext
from itertools import combinations, product
from math import comb, sqrt

import numpy as np


def check_close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-11)


def optimum(lam):
    """Bisect in r, where theta increases from 1/lam to infinity."""
    log2 = Decimal(2).ln()
    lo, hi = Decimal(0), Decimal("0.5")
    for _ in range(180):
        r = (lo+hi)/2
        rate = log2 + r*r.ln() + (1-r)*(1-r).ln()
        theta = log2/(lam*rate)
        g = rate/((1-r)*((1-r)/r).ln())
        slope = 1-3*theta-(1-theta)*g
        if theta >= Decimal(1)/3 or slope <= 0:
            hi = r
        else:
            lo = r
    assert abs(slope) < Decimal("1e-48")
    assert Decimal(1)/lam < theta < Decimal(1)/3
    return theta, r, 2*theta*(1-theta)**2*(1-r)


def table():
    with localcontext() as ctx:
        ctx.prec = 70
        one = Decimal(1)
        rows = [(3, one/3, 0, 8*one/27)]
        rows.extend((lam, *optimum(lam)) for lam in (4, 6, 12))
        rows.append((r"\(\infty\)", one/3, one/2, 4*one/27))
        for lam, theta, r, value in rows:
            print(f"{lam} & {theta:.10f} & {r:.10f} & {value:.10f}", r"\\")


def check_counts():
    """Count all pairs of sign weights before excluding repeated values."""
    w, b = 3, 4
    m = 2**w
    lists = np.array(list(product(range(m), repeat=b)))
    signs = np.array([[(h & y).bit_count() % 2 for y in range(m)]
                      for h in range(1, m)])
    weights = signs[:, lists].sum(axis=2)
    counts = np.array([comb(b, j) for j in range(b+1)])
    expected = np.outer(counts, counts)*(m//4)**b
    for i, j in combinations(range(m-1), 2):
        joint = np.zeros((b+1, b+1), dtype=int)
        np.add.at(joint, (weights[i], weights[j]), 1)
        np.testing.assert_array_equal(joint, expected)
    print(f"Sign counts: {len(lists)} lists, {comb(m-1, 2)} pairs, {(b+1)**2} cells per pair")


def verify_walk(n):
    """Compare the reflection with the amplitude recurrence on six hits."""
    w, b = 10, 6
    chars = np.array([[(-1)**((y & h).bit_count()) for h in range(1, 2**w)]
                      for y in range(2**w)], dtype=float)
    target = np.array([1, 2, 4, 8, 16, 32])
    mask = np.count_nonzero(chars[target] < 0, axis=0) == 1
    chars = chars[:, mask]
    dim = chars.shape[1]
    u = np.ones(dim)/sqrt(dim)
    data = np.vstack((u, chars[target]*u))
    _, s, vt = np.linalg.svd(data, full_matrices=False)
    basis = vt[s > 1e-11]
    def project(x):
        return (x @ basis.T) @ basis
    check_close(np.mean(np.sum(project(chars*u)**2, axis=1)), len(basis)/dim)
    check_close(np.mean((chars[target]*u) @ u), 1-2/b)
    # The free seventh bit makes label 64 orthogonal to the span.
    labels = np.full(n, 64)
    labels[:b] = target
    z = chars[labels]
    xi = np.broadcast_to(u, z.shape)/sqrt(n)
    x = z*xi
    delta = np.linalg.norm(project(x))
    v = (xi - x + project(x))/sqrt(2)
    check_close(np.linalg.norm(v)**2 + delta**2/2, 1.)
    marked = np.isin(labels, target)
    a = (z[marked]*u) @ u
    wy = (1+z[marked])*u/np.sqrt(2*(1+a[:, None]))
    c = wy @ u
    amp = c/sqrt(2*n)
    for step in range(1, 9):
        x = z*v
        overlap = np.sum(x*xi)
        amp = amp - (2/sqrt(n))*c*overlap
        v = 2*project(x) - x - 2*overlap*xi
        check_close(np.sum(wy*v[marked], axis=1), amp)
        check_close(np.linalg.norm(v)**2 + delta**2/2, 1.)
        lower = step**2/n*np.sum(1+a)*max(0, 1-(step+1)*delta)**2
        assert 0 < lower <= np.linalg.norm(v[marked])**2+1e-12
    print(f"Walk: N={n}, D={dim}, rank={len(basis)}, hits={marked.sum()}, steps={step}")


if __name__ == "__main__":
    check_counts()
    verify_walk(1018)
    verify_walk(1024)
    table()
