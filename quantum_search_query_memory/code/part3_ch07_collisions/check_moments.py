"""Exact checks for the two-copy bound and the exponents (Python 3.10+)."""
from fractions import Fraction as F
from itertools import product


def exponents():
    # Arithmetic in Q(sqrt(2)), with the constant coordinate first.
    def add(p, q):
        return p[0]+q[0], p[1]+q[1]

    def scale(k, p):
        return k*p[0], k*p[1]

    def mul(p, q):
        x, y = p
        z, w = q
        return x*z + 2*y*w, x*w + y*z

    one = (F(1), F(0))
    a = (F(2), F(-1))
    b = (F(0), F(1))
    half = F(1, 2)
    assert add(a, b) == (2, 0)
    slope = add(scale(half, a), (-1, 0))
    assert add(one, mul(a, slope)) == a
    assert add(add(one, scale(half, b)), mul(add(one, scale(-1, a)), slope)) == b
    # Scheduled moment: powers before squaring the sum of root costs.
    assert add(scale(half, one), mul(a, scale(half, slope))) == scale(half, a)
    assert add(add(scale(half, one), scale(F(1, 4), b)),
               mul(add(one, scale(-1, a)), scale(half, slope))) == scale(half, b)
    length_space = scale(-half, mul(a, a))
    assert add(a, scale(half, length_space)) == (half, 0)
    space = add(one, length_space)
    assert add(scale(half, b), mul(length_space, slope)) == space == (-2, 2)
    time = add((2, 0), a)
    cumulative = add(time, scale(-1, space))
    assert time == (4, -1) and cumulative == (6, -3)
    assert add(scale(F(1, 3), time), scale(F(1, 6), space)) == one
    assert add(scale(F(2, 3), time), scale(F(1, 3), space)) == (2, 0)
    assert add(scale(F(1, 3), cumulative), scale(half, space)) == one
    assert add(scale(F(2, 3), cumulative), space) == (2, 0)
    g = scale(4, a)
    shift = add(g, (-3, 0))
    assert add(scale(half, add(g, b)), mul(shift, slope)) == g
    assert mul(space, (0, 2)) == g
    assert add(g, space) == (6, -2)
    assert mul((-11, 8), b) == add(scale(2, g), scale(-3, b))
    assert add((0, 2), shift) == (5, -2)
    # In the marked return bound the two costs have identical squares.
    # The second square has powers T^(1+a*slope), s^(b/2+length_space*slope).
    return_time = add((3, 0), mul(a, slope))
    return_space = add(scale(half, b), mul(length_space, slope))
    return_log = add(scale(half, add(g, b)), mul(shift, slope))
    assert (return_time, return_space, return_log) == (time, space, g)
    assert add(return_time, scale(-1, return_space)) == cumulative
    assert add(return_time, scale(half, return_space)) == (3, 0)
    assert mul(return_space, (0, 2)) == return_log
    assert mul(return_time, (F(4, 14), F(1, 14))) == one
    # Separate returns in the direct bounded-multiplicity comparison.
    promise = scale(half, add((3, 0), time))
    d = scale(half, space)
    assert promise == (F(7, 2), -half) and d == (-1, 1)
    total = add(promise, scale(-1, d))
    assert total == (F(9, 2), F(-3, 2))
    assert add(scale(F(1, 3), promise), scale(F(1, 6), d)) == one
    assert add(scale(F(1, 3), total), scale(half, d)) == one
    theta = (F(14, 41), F(-4, 41))
    uniform = (F(106, 41), F(-1, 41))
    assert add((F(5, 2), 0), scale(F(1, 4), theta)) == uniform
    assert add(time, mul(theta, add(space, (-1, 0)))) == uniform
    assert F(13, 5)-1 == F(8, 5)
    assert (1-F(5, 6))/F(3, 4) == F(2, 9)
    assert mul(time, (F(4, 14), F(1, 14))) == one
    lo, hi = F(14142135, 10**7), F(14142136, 10**7)
    assert lo**2 < 2 < hi**2
    assert F(386725, 10**6) < (4 + lo)/14 < (4 + hi)/14 < F(386735, 10**6)
    assert 11 < 8*lo and 4-lo < F(13, 5) < F(50, 19)
    assert F(358045, 10**6) < 2/(7-lo) < 2/(7-hi) < F(358055, 10**6)
    print("fixed point, logs, schedules, marked and separate returns, conditional powers exact")


def copies():
    bits = (0, 1)
    tables = list(product(bits, repeat=2))
    pairs = list(product(bits, repeat=2))
    q = 4

    def fix(h, b, y):
        return tuple(y if k == b else h[k] for k in bits)

    def phase(h, i):
        return 1 - 2*h[i]

    def diff(h, i, b, y):
        return phase(fix(h, b, y), i) - phase(h, i)

    def weight(h, i, y):
        return sum(diff(h, i, b, y)**2 for b in bits)

    def moment(h, i, j):
        return sum(weight(h, i, y)*weight(h, j, y) for y in bits) / F(2)

    def average(fun, h, b):
        return sum(fun(fix(h, b, w)) for w in bits) / F(2)

    def centered(fun, h, b):
        return fun(h) - average(fun, h, b)

    states = list(product(tables, pairs))
    for h, (i, j) in states:
        assert moment(h, i, j) == 8*(h[i] == h[j])
        assert sum(weight(h, i, y)*weight(h, j, w)
                   for y, w in pairs) / F(4) == 4
    norm = sum(moment(h, i, j)**(2*q) for h, (i, j) in states) / len(states)
    prob = norm / (16*2**2)**(2*q)
    assert prob == F(3, 67108864)
    print(f"tables={len(tables)} eigenvalues={len(states)} P={prob}")

    before = after = error = F(0)
    count = 0
    for h, (i, j) in states:
        # Omit the common normalizer of the amplitudes until squaring.
        def f(t):
            return moment(t, i, j)**q

        def u(t):
            return phase(t, i)*f(t)

        for b, y in pairs:
            t = fix(h, b, y)
            lhs = diff(h, i, b, y)*f(h)
            rhs = centered(u, t, b) - centered(u, h, b)
            rhs -= phase(t, i)*(centered(f, t, b) - centered(f, h, b))
            assert lhs == rhs
            count += 1
            for c in bits:
                v = diff(h, j, c, y)
                w = average(lambda z: diff(z, j, c, y), h, b)
                mass = lhs**2 / (len(states)*2*norm)
                before += mass*v**2
                after += mass*w**2
                error += mass*(v-w)**2
    assert (count, before, after, error) == (64, 8, 4, F(4, 3))
    print(f"split={count} original={before} averaged={after} error={error}")

    for x, fx, rx in [(F(1, 9), F(902, 243), F(140, 27)),
                      (F(1, 4), F(27, 8), F(5)),
                      (F(1, 2), F(17, 6), F(14, 3)),
                      (F(1), F(2), F(4))]:
        fval = rval = F(0)
        for h, (i, j) in states:
            for b, y in pairs:
                mass = (diff(h, i, b, y)*moment(h, i, j)**q)**2
                mass /= len(states)*2*norm
                for c in bits:
                    mean = second = total = F(0)
                    for mask, copy in product(pairs, tables):
                        if not mask[b]:
                            continue
                        k = sum(mask)
                        p = x**(k-1)*(1-x)**(2-k)/len(tables)
                        table = tuple(copy[r] if mask[r] else h[r] for r in bits)
                        val = diff(table, j, c, y)
                        mean += p*val
                        second += p*val**2
                        total += p
                    assert total == 1 and mean**2 <= second
                    # Separately compute P_b T_(1-x) on the two rows.
                    value = lambda z: diff(z, j, c, y)
                    smooth = lambda z: (1-x)*value(z) + x*average(value, z, 1-b)
                    assert mean == average(smooth, h, b)
                    fval += mass*mean**2
                    rval += mass*second
        assert (fval, rval) == (fx, rx) and fval <= rval
        print(f"x={x} f(x)={fval} R(x)/x={rval}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    exponents()
    copies()
