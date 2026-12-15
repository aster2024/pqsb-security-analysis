"""Exact conditional moments for hidden label sets (Python 3.10+)."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import prod


def multiplicities(n):
    # Weak compositions, grouped by type. Within each type the prior
    # gives equal weight to each distinct ordering, including zeros.
    types = defaultdict(list)
    for cuts in combinations(range(1, 2*n), n-1):
        edges = (0,) + cuts + (2*n,)
        k = tuple(y-x-1 for x, y in zip(edges, edges[1:]))
        types[tuple(sorted(x for x in k if x))].append(k)
    return types


def check(n, kind, prior, h):
    # By symmetry use the first h labels as the other records.
    r = n-h
    weighted = [(k[h:], prod(k[:h])) for k in prior if all(k[:h])]
    mass = sum(w for k, w in weighted)
    mu = F(sum(w*sum(k) for k, w in weighted), r*mass)
    for i in range(r):
        extended = sum(w*k[i] for k, w in weighted)
        assert extended == mass*mu
        for k, w in weighted:
            assert F(w*k[i], extended) == F(w, mass)*k[i]/mu
    # The longitudinal term contains a square root. The transverse
    # eigenvalue of the deletion Gram matrix is rational for every type.
    if r > 1:
        direct = sum(F(w*(k[0]-k[1])**2, 2*sum(k)) for k, w in weighted)
        predicted = F(0)
        for k, w in weighted:
            total = sum(k)
            variance = F(sum(x*x for x in k), r) - F(total, r)**2
            predicted += F(w*r, (r-1)*total)*variance
        assert direct == predicted
        if len(set(kind)) == 1:
            ell = len(kind)-h
            assert direct/(mass*mu) == F(r-ell, ell*(r-1))
    return len({sum(k) for k, w in weighted}) > 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    count = varied = 0
    for n in range(2, 8):
        for kind, prior in multiplicities(n).items():
            for h in range(len(kind)):
                varied += check(n, kind, prior, h)
                count += 1
    print(f"type and record size combinations={count}, nonconstant remaining mass={varied}")
    assert (count, varied) == (130, 62)
