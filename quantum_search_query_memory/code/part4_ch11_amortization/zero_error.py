"""Rational checks for fixed slices and interval bounds for five positions."""
from fractions import Fraction as F
from math import comb
from mpmath import iv

if not __debug__:
    raise RuntimeError("Enable assertions.")


def law(d, t, marks):
    denominator = comb(d, t) * comb(t, marks)
    result = []
    for j in range(min(marks, d-t) + 1):
        rank = comb(d, j) - (comb(d, j-1) if j else 0)
        result.append(F(rank * comb(t-j, marks-j) *
                        comb(d-marks-j, t-marks), denominator))
    assert min(result) > 0 and sum(result) == 1
    return result


def slices():
    count = shifted = sites = 0
    for d in range(2, 33):
        for t in range(1, d):
            for marks in range(1, t+1):
                q = law(d, t, marks)
                count += 1
                if t == marks:
                    continue
                other = [F(0)] + law(d-2, t-1, marks)
                shifted += 1
                for j, prob in enumerate(q):
                    assert other[j]/prob == F(j*(d+1-j)*(t-marks),
                                              (d-t)*(marks+1-j)*(d-marks-j))
                    assert sum(other[j:]) >= sum(q[j:])
                    sites += 1
    assert (count, shifted, sites) == (5456, 4960, 26720)
    print("Laws, shifts, likelihood ratios:", count, shifted, sites)


def single():
    stop = F(19, 24)
    go = 1-stop
    assert F(8, 11)-F(16, 25) == F(24, 275)
    assert 3-F(9, 25) == F(66, 25)
    assert F(24, 275)*F(66, 25) == F(12, 25)**2
    assert 2-stop == (3+13*stop)/11 == 1+go == F(29, 24)
    for i in range(5):
        # The input vectors have common scale 1/sqrt(5) before the map.
        def before(j):
            return [1-2*(h == j) for h in range(5)]

        def continuing(j):
            return [F(2+(h == j), 5) for h in range(5)]

        def dot(u, v):
            return sum(x*y for x, y in zip(u, v))

        for j in range(5):
            lhs = F(dot(before(i), before(j)), 5)
            rhs = stop*(i == j)+go*dot(continuing(i), continuing(j))
            assert lhs == rhs
        post = [x*y for x, y in zip(before(i), continuing(i))]
        assert [2*sum(post)/5-x for x in post] == [int(h == i) for h in range(5)]
    assert F(1, 4)-F(1, 2) < 0 and 60*F(1, 4)-30*F(1, 2) == 0
    assert 22**15 > 5**15 * 4**16
    assert F(12*5+5*6, 17) == F(90, 17) < F(16, 3)
    print("Gram entries: 25. Exact continuations: 5. Expected calls:", 1+go)


def stationary(x):
    y = iv.exp(x)
    t = 2*(iv.exp(x/2)-iv.exp(-x/2))/5
    f = iv.ln((1+4*y)/5)
    g = 2*iv.ln(t + iv.sqrt(1+t*t))
    df = 4*y/(1+4*y)
    dg = 2*(iv.exp(x/2)+iv.exp(-x/2))/(5*iv.sqrt(1+t*t))
    return df*g-f*dg, f/g


def optimum():
    iv.dps = 70
    a, b = 19034999094195684, 19034999094195685
    den = 10**16
    assert stationary(iv.mpf(a)/den)[0] > 0
    assert stationary(iv.mpf(b)/den)[0] < 0
    for _ in range(48):
        mid = a+b
        a, b, den = 2*a, 2*b, 2*den
        sign = stationary(iv.mpf(mid)/den)[0]
        if sign > 0:
            a = mid
        else:
            assert sign < 0
            b = mid
    x = iv.mpf([a, b])/den
    ratio = stationary(x)[1]
    print("Maximizer:", x)
    print("Rate:", ratio)
    assert iv.mpf("1.0795926984455503") < ratio < iv.mpf("1.0795926984455504")


if __name__ == "__main__":
    slices()
    single()
    optimum()
