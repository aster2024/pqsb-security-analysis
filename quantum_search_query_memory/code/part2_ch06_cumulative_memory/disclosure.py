"""Core support, simultaneous rotations and list lengths."""

from collections import Counter
from itertools import product

import numpy as np


def check_support():
    # All ordered DAGs on 5 vertices containing the four consecutive edges.
    # The exit core parents are {3,4}, {4}. L=4, J=2.
    n, length, rounds = 5, 4, 2
    optional = [(u, v) for u in range(n) for v in range(u+2, n)]
    cnt = Counter()
    for bits in product((0, 1), repeat=len(optional)):
        parents = [0, 1, 2, 4, 8, 24, 16]
        for (u, v), bit in zip(optional, bits):
            parents[v] |= bit << u
        bad = []
        accessible = []
        for subset in range(1 << n):
            depth = []
            for v in range(n):
                depth.append(0 if subset >> v & 1 else 1 + max(
                    (depth[u] for u in range(v) if parents[v] >> u & 1), default=0))
            loss = sum(1 << j for j in range(2) if max(
                depth[u] for u in range(n) if parents[n+j] >> u & 1) < length)
            bad.append(loss)
            closure = subset
            for _ in range(rounds-1):
                closure |= sum(1 << v for v in range(n) if parents[v] & ~closure == 0)
            accessible.append(sum(1 << j for j in range(2) if parents[n+j] & ~closure == 0))
        if any(loss.bit_count() > s.bit_count() for s, loss in enumerate(bad)):
            continue
        cnt["graphs"] += 1
        choices = []
        for selected in range(1 << (n+2)):
            needed = 0
            for v, pa in enumerate(parents):
                if selected >> v & 1:
                    needed |= pa
            choices.append((selected & 31, needed, selected >> n))
        tested = set()
        for first, second in product(choices, repeat=rounds):
            a, p, x = first
            b, r, y = second
            demand = p | (r & ~a)
            union = a | b | p | r
            assert (x | y) & ~bad[demand] == 0
            cnt["terms"] += 1
            tested.add((demand, union))
        for demand, union in tested:
            active = union
            while True:
                assert accessible[active] & ~bad[demand] == 0
                cnt["support_checks"] += 1
                if not active:
                    break
                active = (active - 1) & union
    assert cnt["graphs"] > 0
    print("support", dict(cnt))


def rotation(values):
    u = np.full(4, 0.5)
    v = np.array([int(i not in values) for i in range(4)], dtype=float)
    v /= np.linalg.norm(v)
    skew = np.outer(v, u) - np.outer(u, v)
    rot = np.eye(4) + skew + skew @ skew / (1+u @ v)
    assert np.allclose(rot @ u, v)
    return rot


def check_parallel():
    # One source, two distinct ports (allow equal addresses) to the next
    # vertex, a third core vertex and one exit. All responses are in phase.
    walsh = np.array([[(-1)**((i & j).bit_count())/2 for i in range(4)]
                      for j in range(4)])
    triples = np.array(list(product(range(4), repeat=3)))
    y0, y1, y2 = triples.T
    supp = ((y0 != 0) + 2*(y1 != 0) + 4*(y2 != 0))
    reach = supp | 1 | ((supp << 1) & 7)
    forbidden = (supp[:, None] & ~reach[None, :]) != 0
    peak = 0.0
    source = np.kron(np.kron(walsh, walsh), walsh)
    raw = 0
    count = 0
    for a, b, c, d in product(range(4), repeat=4):
        transform = np.kron(np.kron(rotation({a, b}) @ walsh, rotation({c}) @ walsh),
                            rotation({d}) @ walsh)
        matrices = []
        for x in range(2):
            signs = 1.0 - 2*((y0 ^ ((y0 == a)*y1) ^ ((y0 == b)*(y1 >> 1)) ^
                              ((y1 == c)*y2) ^ ((y2 == d)*x)) & 1)
            op = transform.T @ (signs[:, None]*transform)
            assert np.allclose(op.T @ op, np.eye(64))
            peak = max(peak, np.max(np.abs(op[forbidden])))
            matrices.append(op)
            unchanged = source.T @ (signs[:, None]*source)
            raw += int(np.max(np.abs(unchanged[forbidden])) > 1e-10)
            count += 1
        peak = max(peak, np.max(np.abs((matrices[1]-matrices[0])[:, y2 == 0])))
    assert peak < 1e-12 and raw > 0
    print(f"parallel blocks={count} raw_nonzero={raw} max_forbidden={peak:.4g}")


def check_lengths():
    # Truncation at 256: no significant boundary error for t <= 40.
    d = 256
    h = np.diag(np.ones(d), 1)
    vals, vecs = np.linalg.eigh(h+h.T)
    j = np.arange(d+1)
    for t in (2, 4, 8, 12, 16, 24, 32, 40):
        state = vecs @ (vecs[0, :]*np.exp(1j*t*vals))
        p = np.abs(state)**2
        moment = p @ (j+1)**2
        assert abs(moment - (1+3*t*t)) < 1e-8
        assert p[j >= t/2].sum() >= 9/484
        print(f"length t={t} moment={moment:.8f} prob={p[j >= t/2].sum():.10f}")


if __name__ == "__main__":
    check_support()
    check_parallel()
    check_lengths()
