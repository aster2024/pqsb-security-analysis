"""Exact finite checks for the collision tradeoff and the bounds for sums and triples."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb


def curve():
    # Compute the two conjugate powers by integer arithmetic in Z[sqrt(2)].
    u, v = 2, 1
    a, b, g = F(1), F(1, 2), F(1, 2)
    old_x, old_sigma = F(2, 3), F(2, 9)
    old_gamma = F(0)
    for k in range(121):
        d = u
        u, v = 2*u + 2*v, u + 2*v
        assert b == 2 - a - F(1, d) and g == 4*a - F(k+7, d)
        aa = 2/(4-a)
        bb = 1 + aa*b/2
        gg = 3*(1-aa) + aa*(g+b)/2
        assert aa == F(2*d, u)
        c, cc = b-a, bb-aa
        delta = a-aa
        assert delta == F(2**(k+2), d*u)
        rho = F(u-d, 2**(k+2))
        gamma = (gg-g)/delta
        assert gamma == (k+7)*rho - 4 - F(d, 2**(k+2))
        assert gamma > old_gamma
        old_gamma = gamma
        assert (cc-c)/delta == 2+rho
        # At the two balances, the short-block exponent is (aa, bb-1, gg-3)
        # or (aa, cc-1, gg-3), in the order time, space, logarithm.
        p = 1-a/2
        assert 1-aa*p == aa
        assert 1+b/2-(bb-1)*p == bb and b/2-(cc-1)*p == cc
        assert (g+b)/2-(gg-3)*p == gg and gg >= 4*(1-aa)
        if k:
            x = delta/(cc-c)
            tau = 1/(2+a+c*x)
            sigma = x*tau
            assert 0 < x < old_x and 0 < sigma < old_sigma
            assert (1-cc*sigma)/(2+aa) == tau == (1-c*sigma)/(2+a)
            old_x, old_sigma = x, sigma
            if k <= 5:
                print(" & ".join([str(k)] + ["$"+str(n)+"$" for n in
                      (2+a, c, g, x, sigma, tau)]) + r"\\")
            if k == 1:
                assert gamma == F(37, 4) and sigma == F(2, 21)
            if k == 2:
                assert (1-c/12)/(2+a) == F(75, 208)
        a, b, g = aa, bb, gg
    print("Checked the first 120 positive depths against their successors.")


def exponents():
    for d in range(2, 41):
        t = F(1, d + 1)
        s = 2 * (1 - (d + F(2, 3)) * t)
        assert s == 2 * t / 3
        assert s + t == 5 * t / 3
        assert d * s == F(2 * d, 3 * (d + 1))
        # The three exponent coordinates are time, space and the logarithm.
        for length, first, second, result in [
            (F(2, 3), 0, 1, F(2, 3)),
            (F(-1, 2), 1, F(1, 4), F(1, 2)),
            (F(-5, 3), 3, F(1, 2), F(4, 3)),
        ]:
            assert first + length == second - length / 2 == result
    assert 2 * (1 - F(8, 9)) == F(2, 9)
    assert 2 * (F(8, 9) - F(5, 3)) == F(-14, 9)
    for power, log_d, log_a, lhs, space, log, rhs in [
        (4, F(5, 8), 0, 58, 3, 10, 25),
        (2, F(5, 4), 5, 30, 2, 15, 13),
    ]:
        # (N/T^2)^(4p+1) <= A D^(4p).
        b = 4 * power
        assert 2 * (b + 1) + b * F(3, 2) == lhs
        assert 1 + b * F(1, 8) == space
        assert log_a + b * log_d == log
        assert b + 1 + b * F(1, 2) == rhs
        assert rhs - lhs * F(3, 7) == F(1, 7)
    for i in range(10, 312):
        t = F(3, 7) + (F(2, 3) - F(3, 7)) * F(i - 10, 301)
        r = max(F(3, 2) - 5 * t / 2, 1 - 3 * t / 2)
        b = min(r, (1 - t) / 2)
        p = 2 * t + b - 1
        assert t + r + p == 1 and 0 <= b <= r <= t
        assert 2 * r + p <= 1 and 2 * b + t <= 1
        assert t + r < 1 and min(2 * r + 3 * t - 2, 2 * r + 5 * t - 3) == 0
    print("Checked arities 2 through 40 and 302 triple collision query exponents.")


def square(a):
    return sum(x*x for x in a)


def verify_projection():
    # One-row compression times four at N=4. The first entry denotes a blank.
    columns = [(2,) + tuple(4*int(i == j)-1 for i in range(4)) for j in range(4)]
    for y in range(4):
        w = columns[y]
        assert square(w) == 16
        for l in range(4):
            assert sum(a*b for a, b in zip(w, columns[l])) == 16 * (y == l)

    def tensor(vs):
        value = [1]
        for col in vs:
            value = [a*b for a in value for b in col]
        return value

    count = 0
    for y in range(4):
        w = columns[y]
        for h in product(range(4), repeat=3):
            cols = [columns[j] for j in h]
            true = tensor(cols)
            # P=ww^T/16. Clear the common denominator 16^3 before comparison.
            by_count = [[0]*125 for _ in range(4)]
            for bits in product((0, 1), repeat=3):
                projected = []
                for col, bit in zip(cols, bits):
                    inner = sum(a*b for a, b in zip(col, w))
                    projected.append([inner*b if bit else 16*a-inner*b
                                      for a, b in zip(col, w)])
                for i, a in enumerate(tensor(projected)):
                    by_count[sum(bits)][i] += a
            accum = [0]*125
            for m, block in enumerate(by_count):
                accum = [a+b for a, b in zip(accum, block)]
                assert accum == [16**3*x*int(h.count(y) <= m) for x in true]
                count += 1
    print("Multiplicity projection on four labels and three rows,", count, "cases.")


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def subsets(mask):
    return (u for u in range(16) if u & mask == u)


def verify_paths(h, steps=5):
    # On four addresses, alternate label phases and a normalized Hadamard.
    # Omit a common 1/2 per step. Final squared norms have denominator 4^(steps+1).
    def step(v, t):
        w = [(-1 if (h[i]+t*i) % 2 else 1)*x for i, x in enumerate(v)]
        return tuple(sum((-1)**((i & j).bit_count())*x for i, x in enumerate(w))
                     for j in range(4))

    def projected(v, mask):
        return tuple(x if mask & (1 << i) else 0 for i, x in enumerate(v))

    f = {m: [(1, 1, 1, 1)] for m in range(16)}
    for m in f:
        for t in range(steps):
            f[m].append(step(projected(f[m][-1], 15 ^ m), t))

    def g(a, t, deleted=0):
        return tuple(sum((-1)**b.bit_count()*f[deleted | b][t][i]
                         for b in subsets(a)) for i in range(4))

    def source(a, t, deleted=0):
        return tuple(g(a ^ bit, t, deleted | bit)[i] if bit & a else 0
                     for i, bit in enumerate((1, 2, 4, 8)))

    def layers(a, deleted=0):
        hist = [[(0,)*4 for _ in range(steps+1)]]
        mass = 0
        for t in range(steps):
            old = hist[-1]
            src = source(a, t, deleted)
            lost = sum(square(projected(v, deleted)) for v in old)
            mass = 4*(mass-lost+square(src))
            new = []
            for k in range(steps+1):
                inp = tuple(0 if (1 << i) & deleted else
                            ((old[k-1][i] if k else 0) + (src[i] if k == 1 else 0))
                            if (1 << i) & a else old[k][i] for i in range(4))
                new.append(step(inp, t))
            assert tuple(map(sum, zip(*new))) == g(a, t+1, deleted)
            assert sum(map(square, new)) == mass
            hist.append(new)
        return hist

    for d in (1, 2, 3, 4):
        energy = 0
        for rows in combinations(range(4), d):
            a = sum(1 << i for i in rows)
            energy += square(g(a, steps))
            energy += sum(4**(steps-t)*square(projected(g(a, t), a))
                          for t in range(steps))
            p = layers(a)
            if d != 2:
                continue
            for k in set(range(4)) - set(rows):
                bit = 1 << k
                q = layers(a, bit)
                old = 0
                for t in range(steps):
                    u = [sub(x, y) for x, y in zip(p[t], q[t])]
                    src = sub(source(a, t), source(a, t, bit))
                    assert src == projected(source(a | bit, t), a)
                    old = 4*(old-sum(x[k]**2 for x in u)
                             +sum(x[k]**2 for x in p[t])+square(src))
                    assert old == sum(square(sub(x, y)) for x, y in zip(p[t+1], q[t+1]))
        assert energy <= comb(steps, d)*4**(steps+1)


if __name__ == "__main__":
    curve()
    exponents()
    verify_projection()
    for table in product(range(2), repeat=4):
        verify_paths(table)
    print("Path identities on 16 binary tables, 15 sets and 12 pair/deletion choices each.")
