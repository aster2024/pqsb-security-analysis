"""Exact two-row checks for the common resampled table (Python 3.10+)."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb

bits = range(2)
tables = tuple(product(bits, repeat=2))
samples = tuple(product(tables, repeat=2))
g = dict(zip(tables, [(1, 0), (0, 1), (F(3, 5), F(-4, 5)),
                      (F(-5, 13), F(12, 13))], strict=True))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def mean(terms):
    return tuple(map(sum, zip(*(tuple(p*x for x in v) for p, v in terms),
                              strict=True)))


def setrow(h, a, w):
    return tuple(w if i == a else h[i] for i in bits)


def resample(h, sample):
    mask, copy = sample
    return tuple(copy[i] if mask[i] else h[i] for i in bits)


def prob(sample, x):
    k = sum(sample[0])
    return x**k * (1-x)**(2-k) / 4


@cache
def B(h, y):
    i = (h[0]+2*h[1]+2*y) % 4
    v = ((1, 0), (1, 1), (0, 1), (1, -2))[i]
    return tuple(F(x*z, dot(v, v)) for x in v for z in v)


def apply(m, v):
    return tuple(m[2*i]*v[0] + m[2*i+1]*v[1] for i in bits)


@cache
def averaged(h, a, y):
    return mean((F(1, 2), B(setrow(h, a, w), y)) for w in bits)


def center(v, a):
    return {h: mean(((F(1, 2), v[h]), (F(-1, 2), v[setrow(h, a, 1-h[a])])))
            for h in tables}


def row(v, a, sample):
    u = center(v, a)
    return center({h: apply(averaged(resample(h, sample), a, h[a]), u[h])
                   for h in tables}, a)


def inner(u, v):
    return sum(dot(u[h], v[h]) for h in tables) / F(4)


def forced():
    x = F(1, 8)
    original = weights = both = selected = F(0)
    noncommuting = 0
    tests = {}
    for z in samples:
        r, s = (row(g, a, z) for a in bits)
        noncommuting += row(s, 0, z) != row(r, 1, z)
        tests[z] = {h: mean(((1, r[h]), (1, s[h]))) for h in tables}
    for z in samples:
        mask, copy = z
        for a in bits:
            f = tests[z]
            original += prob(z, x)*inner(f, row(f, a, z))
            u = center(f, a)
            if mask[a]:
                selected += prob(z, x)*sum(
                    dot(u[h], apply(B(resample(h, z), h[a]), u[h]))
                    for h in tables) / (4*x)
            for w in bits:
                new = setrow(mask, a, 1), setrow(copy, a, w)
                v = center(tests[new], a)
                for h in tables:
                    m = B(resample(h, new), h[a])
                    weights += prob(z, x)*dot(u[h], apply(m, u[h]))/8
                    both += prob(z, x)*dot(v[h], apply(m, v[h]))/8
    assert noncommuting == 8
    assert original == weights == F(43265127, 216320000)
    assert both == selected == F(82001583, 432640000)
    print(f"noncommuting={noncommuting}/16 weights={weights} both={both}")


@cache
def matrix(h):
    cols = [apply(B(h, 0), apply(B(h, 1), apply(B(h, 0), v)))
            for v in [(1, 0), (0, 1)]]
    return cols[0]+cols[1]


def energies(states, law, values):
    # Orthogonal decomposition by averaging one sampling coordinate at a time.
    ans = [F(0)]*3
    for support in tables:
        vec = values
        for i in bits:
            out = {}
            for state in states:
                avg = mean((p, vec[setrow(state, i, w)]) for w, p in law.items())
                out[state] = mean(((1, vec[state]), (-1, avg))) if support[i] else avg
            vec = out
        ans[sum(support)] += sum(law[u]*law[v]*dot(vec[u, v], vec[u, v])
                                 for u, v in states)
    return ans


def splitting():
    x = F(1, 8)
    theta = 2*x-x*x
    raw = energies(tables, {i: F(1, 2) for i in bits},
                   {h: matrix(h) for h in tables})
    assert raw == [F(11, 8000), F(1, 400), F(9, 8000)]
    predicted = [sum(raw[k]*comb(k, j)*theta**j*(1-theta)**(k-j)
                     for k in range(j, 3)) for j in range(3)]
    law = {(b, w): (x if b else 1-x)/2 for b, w in tables}
    direct = [F(0)]*3
    for h in tables:
        values = {z: matrix(resample(h, tuple(zip(*z)))) for z in samples}
        for j, mass in enumerate(energies(samples, law, values)):
            direct[j] += mass/4
    assert direct == predicted == [F(25877, 6553600), F(3243, 3276800),
                                   F(81, 1310720)]
    print("sampling degrees 0,1,2:", *direct)


def expanded(h, order, z):
    # Each centered binary row is (identity - flip)/2. Outside the
    # chosen rows integrate the shared product with one noise operator.
    inside = set(order)
    answer = F(0)
    for changed in tables:
        sampling = F(1)
        for i in bits:
            if i not in inside:
                sampling *= z/2 if h[i] != changed[i] else 1-z/2
        # For each row factor its own row is averaged. If both rows occur,
        # keep the actual mask and copy, since the true rows can change.
        if len(inside) == 1:
            a = order[0]
            if changed[a] != h[a]:
                continue
            mask = tuple(int(i != a) for i in bits)
            cases = [(sampling, (mask, changed))]
        else:
            if changed != h:
                continue
            cases = [(prob(sample, z), sample) for sample in samples]
        for flips in product(bits, repeat=6):
            current = h
            factors = []
            for j, a in enumerate(order):
                if flips[2*j]:
                    current = setrow(current, a, 1-current[a])
                factors.append((current, a))
                if flips[2*j+1]:
                    current = setrow(current, a, 1-current[a])
            for weight, sample in cases:
                v = g[current]
                for t, a in reversed(factors):
                    v = apply(averaged(resample(t, sample), a, t[a]), v)
                answer += weight*(-1)**sum(flips)*dot(g[h], v)/64
    return answer


def ordered():
    z = F(-1, 8)
    total = F(0)
    for order in product(bits, repeat=3):
        direct = F(0)
        for sample in samples:
            v = g
            for a in reversed(order):
                v = row(v, a, sample)
            direct += prob(sample, z)*inner(g, v)
        assert direct == sum(expanded(h, order, z) for h in tables)/4
        total += direct
    assert total == F(45352763, 216320000)
    print(f"ordered triples=8 signed average={total}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    forced()
    splitting()
    ordered()
