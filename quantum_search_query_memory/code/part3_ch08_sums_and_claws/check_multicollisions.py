"""Finite checks for disjoint pairs, triples and deletion masks. Standard library only, no data or file access."""
from cmath import exp, pi, sqrt
from fractions import Fraction as Q
from itertools import combinations, product


def parameters():
    assert (13 - 30 * Q(3, 7)) / 2 == Q(1, 14)
    assert (25 - 58 * Q(3, 7)) / 3 == Q(1, 21)
    assert (13 - 28 * Q(3, 7)) / 2 == Q(1, 2)
    assert (25 - 55 * Q(3, 7)) / 3 == Q(10, 21)
    assert 9 + 4 == 13 and 18 + 12 == 30
    assert 13 + 6 == 19 and 26 + 18 == 44
    assert 2 * Q(1, 5) + 1 - 2 * Q(7, 15) == Q(7, 15)
    pairs = triples = 0
    for i in range(61):
        k = Q(i, 60)
        lo, hi = (1 + 2*k)/3, (1 + k)/2
        for j in range(31):
            t = lo + (hi-lo)*j/30
            lower = 1+k-2*t
            for r in (lower, (lower+t)/2, t):
                u = max(2*k+1-2*t, k+1-r-t)
                b = min(r, (1-u)/2)
                assert k <= u <= t and t+b <= 1 and t+b+u-1 == k
                if r == lower:
                    assert u == t
                pairs += 1
    for i in range(101):
        t = Q(3, 7)+(Q(2, 3)-Q(3, 7))*i/100
        lower = max((3-5*t)/2, 1-3*t/2)
        for j in range(31):
            r = lower+(t-lower)*j/30
            rho = min(r, 1-t)
            v = 1-rho-t
            u = max(0, 3-2*r-4*t, 2-2*r-2*t)
            b = min(rho, (1-u)/2)
            assert 0 <= v <= u <= t and t+rho <= 1
            assert t+b+u-1 == v and 2*rho+v <= 1
            assert u == max(2*v, 1+2*v-2*t)
            if r == lower:
                assert u == t
            triples += 1
    assert (pairs, triples) == (5673, 3131)
    return pairs, triples


def norm2(v):
    return sum(abs(a)**2 for a in v)


def fourier(v, inverse=False):
    base = -1j if inverse else 1j
    return [sum(base**(i*j)*x for j, x in enumerate(v))/2 for i in range(4)]


def query(v, h, step, inverse=False):
    return [x*exp(((-1 if inverse else 1)*2j*pi/3)*(step+1)*h[i])
            for i, x in enumerate(v)]


def run(h, erased, original=None):
    v = [0.5, 0.5j, -0.5, -0.5j]
    before = []
    loss = 0
    for step in range(4):
        before.append(v)
        if original is not None:
            loss += sum(abs(original[step][a])**2 for a in erased)
        v = [0 if i in erased else x for i, x in enumerate(v)]
        v = fourier(query(v, h, step))
    return v, before, loss


def aux_inner(left, right, forced, z):
    # One auxiliary bit per optional row. Keep the same E(z) on the backward half.
    bit = {row: 1 << j for j, row in enumerate(sorted(set(range(4))-forced))}
    v0 = [0.5, 0.5j, -0.5, -0.5j]
    v = [v0.copy()] + [[0j]*4 for _ in range(3)]
    cross = sqrt(z*(1-z))

    def mask():
        for row in range(4):
            if row in forced:
                for vec in v:
                    vec[row] = 0
                continue
            d = bit[row]
            for b in range(4):
                if b & d:
                    continue
                p, q = v[b][row], v[b+d][row]
                v[b][row], v[b+d][row] = (1-z)*p+cross*q, cross*p+z*q

    for step in range(4):
        mask()
        v = [fourier(query(vec, right, step)) for vec in v]
    for step in reversed(range(4)):
        v = [query(fourier(vec, True), left, step, True) for vec in v]
        mask()
    return sum(p.conjugate()*q for p, q in zip(v0, v[0]))


def masks():
    largest = excess = 0
    tests = projections = 0
    for h in product(range(3), repeat=4):
        full, path, _ = run(h, set())
        for bits in product((0, 1), repeat=4):
            erased = {i for i, b in enumerate(bits) if b}
            v, _, loss = run(h, erased, path)
            excess = max(excess, norm2([p-q for p, q in zip(full, v)])-loss)
            projections += 1
        for i, j in combinations(range(4), 2):
            if h[i] != h[j]:
                continue
            forced = {i, j}
            optional = sorted(set(range(4))-forced)
            for c in optional:
                g = tuple(h[i] if b == c else x for b, x in enumerate(h))
                for z in (0j, -0.08+0.1j, 0.24-0.27j):
                    average = 0j
                    for bits in product((0, 1), repeat=2):
                        erased = forced | {a for a, b in zip(optional, bits) if b}
                        p, q = run(g, erased)[0], run(h, erased)[0]
                        average += z**sum(bits)*(1-z)**(2-sum(bits))*norm2(
                            [a-b for a, b in zip(p, q)])
                    actual = sum((1 if a == b else -1)*aux_inner(left, right, forced, z)
                                 for a, left in enumerate((h, g))
                                 for b, right in enumerate((h, g)))
                    largest = max(largest, abs(average-actual))
                    tests += 1
    assert max(largest, excess) < 1e-12
    assert (tests, projections) == (972, 1296)
    return tests, largest, projections, excess


if __name__ == "__main__":
    print("pair and triple parameter cases", parameters())
    print("mask cases, max error, projection cases, max violation", masks())
