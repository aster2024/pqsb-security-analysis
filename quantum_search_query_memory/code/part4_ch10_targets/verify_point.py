"""Exact level laws and an integer interval certificate for partial enumeration."""
from fractions import Fraction
from functools import lru_cache
from math import comb, isqrt

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

S = 10**32


class Box:
    """Closed interval [l/S, r/S] with outward rounding."""
    def __init__(self, l, r=None):
        self.l = l
        self.r = l if r is None else r
        assert type(l) is int and type(self.r) is int and l <= self.r

    def __add__(self, y):
        y = box(y)
        return Box(self.l + y.l, self.r + y.r)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.r, -self.l)

    def __sub__(self, y):
        return self + (-y)

    def __rsub__(self, y):
        return y + (-self)

    def __mul__(self, y):
        y = box(y)
        a, b = self.l, self.r
        c, d = y.l, y.r
        p = (a*c, a*d, b*c, b*d)
        return Box(min(p)//S, -((-max(p))//S))

    __rmul__ = __mul__

    def __truediv__(self, y):
        y = box(y)
        assert y.l > 0
        return self * Box(S*S//y.r, -((-S*S)//y.l))

    def __rtruediv__(self, y):
        return box(y) / self

    def __lt__(self, y):
        return self.r < box(y).l

    def __gt__(self, y):
        return self.l > box(y).r

    def __repr__(self):
        def fmt(i):
            return ("-" if i < 0 else "") + str(abs(i)//S) + "." + str(abs(i)%S).zfill(32)
        return "[" + fmt(self.l) + ", " + fmt(self.r) + "]"


def box(y):
    return y if isinstance(y, Box) else Box(y*S)


def dec(n, k=6):
    return Box(n*(S//10**k))


def sqrt(x):
    return Box(isqrt(x.l*S), isqrt(x.r*S)+1)


def log_unit(x):
    # 0 <= u <= 1/3, 40 terms. Remainder <= 2*(1/3)^81/(1-1/9) < 1/S.
    assert S <= x <= 2*S
    u = (x-S)*S//(x+S)
    v = -((-(x-S)*S)//(x+S))
    lo, hi = u, v
    l, r = u, v
    for j in range(3, 81, 2):
        lo = lo*u*u//(S*S)
        hi = -((-hi*v*v)//(S*S))
        l += lo//j
        r += -((-hi)//j)
    return Box(2*l, 2*r+1)


LN2 = log_unit(2*S)


@lru_cache(maxsize=50000)
def log_endpoint(n):
    assert n > 0
    k = 0
    while n < S:
        n *= 2
        k -= 1
    while n >= (2*S << max(k, 0)):
        k += 1
    d = 1 << max(k, 0)
    a, b = n//d, -((-n)//d)
    return Box(log_unit(a).l, log_unit(b).r) + k*LN2


def ln(x):
    return Box(log_endpoint(x.l).l, log_endpoint(x.r).r)


@lru_cache(maxsize=4096)
def trig(e):
    # 0 < e < 1, exponential remainder <= 3/41! < 1/S.
    assert 0 < e < 1
    t = v = box(1)
    for j in range(1, 41):
        t = t*e/j
        v += t
    v += Box(0, 1)
    return (v-1/v)/2, (v+1/v)/2


def entropy(x):
    if x.l == x.r == 0 or x.l == x.r == S:
        return box(0)
    return -x*ln(x)-(1-x)*ln(1-x)


a, c = dec(499000), dec(498950)
b, d = 1-a, 1-2*a
p, U = b*c, c*(1-c)
z = (1-sqrt(1-4*p))/2
common = entropy(a)+a*entropy(c/a)
e1, e2, e3 = dec(570000), dec(635000), dec(680000)
zero = box(0)


def rate(x):
    last = (1-c-x)*entropy((a-c)/(1-c-x))
    return (common-entropy(x)-(a-x)*entropy((c-x)/(a-x))-last)/2


def slope(x):
    return ln(x*(a-x)*(1-c-x)/((1-x)*(b-x)*(c-x)))/2


def primitive(e, x):
    sh, ch = trig(e)
    P = 1-2*x
    R = sqrt(P*P-d*d/(ch*ch))
    t = P*sh/sqrt(P*P-d*d)
    theta = ln(t+sqrt(1+t*t))
    u = d*sh/(ch*R)
    B = (P*theta-d*ln((1+u)/(1-u))/2)/2
    return B, R, theta-e*P/R


@lru_cache(maxsize=4096)
def base(e):
    return primitive(e, zero)


def values(e, x):
    b0, r0, _ = base(e)
    bx, rx, g = primitive(e, x)
    tau = (r0-rx)/2
    return b0-bx, tau, b0-bx-e*tau, g


def check_mesh(title, start, end, left, right):
    # Bisect on a 1e-9 grid and compare opposite endpoints.
    todo = [(1000*start, 1000*end)]
    count = 0
    while todo:
        i, j = todo.pop()
        l, r = left(dec(i, 9)), right(dec(j, 9))
        if l > r:
            count += 1
        else:
            assert j-i > 1, (title, i, j, l, r)
            t = (i+j)//2
            todo.extend(((i, t), (t, j)))
    print(title, count, "closed intervals")


def maximum(e):
    sh, ch = trig(e)
    q = 2*p+U*sh*sh
    u = (q+sqrt(q*q-4*ch*ch*p*p))/(2*ch*ch)
    x = (1-sqrt(1-4*u))/2
    assert z < x < c
    return (values(e, x)[0]-rate(x))/e


def check_laws():
    """Compare insertion recursion with the shifted laws and test both ratios."""
    cases = positions = 0
    for n in range(3, 29):
        for t in range(1, (n-1)//2+1):
            for k in range(1, t+1):
                for level in range(t-k+1):
                    mass = {level: Fraction(1)}
                    for t0 in range(t-k, t):
                        nxt = {}
                        for j, weight in mass.items():
                            up = Fraction(n-t-j, t0+n-t-2*j+1)
                            nxt[j] = nxt.get(j, 0)+(1-up)*weight
                            nxt[j+1] = nxt.get(j+1, 0)+up*weight
                        mass = nxt
                    g, h = n-2*level, t-level
                    law = {}
                    for i in range(k+1):
                        rank = comb(g, i)-(comb(g, i-1) if i else 0)
                        law[level+i] = Fraction(
                            rank*comb(h-i, k-i)*comb(g-k-i, h-k),
                            comb(g, h)*comb(h, k))
                    assert law == mass
                    if level == 0:
                        ref = law
                    ratios = [law.get(i, 0)/ref[i] for i in range(k+1)]
                    tails = [sum(f for j, f in law.items() if j >= i) /
                             sum(f for j, f in ref.items() if j >= i)
                             for i in range(k+1)]
                    assert ratios == sorted(ratios) and tails == sorted(tails)
                    cases += 1
                    positions += k+1
    print("Insertion laws and ratios", cases, "cases,", positions, "level positions")


def main():
    check_laws()
    # Rational enclosures for constants in the strict gap proof.
    assert 150*LN2-2 > 128*LN2
    assert (1+ln(box(384)))/64 < dec(110000)
    sh, ch = trig(box(1)/2)
    e = (sh+ch)*(sh+ch)
    e2box = e*e
    assert ln(3/sqrt(box(5))) + ln(1-1/(e2box*e2box)) > dec(270000)
    assert dec(270000)*31/64-dec(110000) > dec(20000)
    print("Fixed gap constants passed")
    e0 = dec(633500)
    assert values(e0, dec(498700))[2] < rate(dec(498700))
    assert values(e0, dec(498810))[2] > rate(dec(498810))
    print("Nonmonotonicity witness passed")
    y0, y1, v, w, u = map(dec, (494800, 496000, 498750, 498890, 498900))
    assert y0 < z < y1 < v < w < u < c
    Dv = sqrt(a*b)-sqrt((a-v)*(b-v))
    t1 = values(e1, u)[1]
    print("D(v)", Dv)
    print("tau_0.57(u)", t1)
    assert Dv < dec(499320) and t1 < dec(499320)
    gaps = [
        ("C_0.57(y0)-I(y1)", values(e1, y0)[2]-rate(y1)),
        ("I(v)-C_0.57(v)", rate(v)-values(e1, v)[2]),
        ("I(u)-C_0.635(u)", rate(u)-values(e2, u)[2]),
        ("C_0.68(c)-I(c)", values(e3, c)[2]-rate(c)),
    ]
    for name, gap in gaps:
        print(name, gap)
        assert gap > 0
    check_mesh("Middle slopes", 496000, 498900, slope, lambda x: values(e1, x)[3])
    # Bound I across z by its larger endpoint value.
    assert rate(y0) < rate(dec(495100)) < values(e2, y0)[2]
    assert z < dec(495100)
    check_mesh("Early cumulative costs", 495100, 498890, lambda x: values(e2, x)[2], rate)
    check_mesh("Final slopes", 498890, 498950, slope, lambda x: values(e3, x)[3])

    lo, hi = dec(49932986646, 11), dec(49932986647, 11)
    witness = maximum(dec(668291))
    print("M(0.668291)", witness)
    assert dec(499320) < lo < witness < hi
    assert 4*(a-c)*(b-c) > dec(90000)*(1-2*c)*(1-2*c)
    # At fixed x the second derivative of F has magnitude below six.
    stack = [(e2, e3, maximum(e2), maximum(e3))]
    n = 0
    while stack:
        low, high, ml, mh = stack.pop()
        if Box(max(ml.r, mh.r)) + 6*(high-low)*(high-low)/(8*low) < hi:
            n += 1
            continue
        middle = Box((low.r+high.l)//2)
        assert low < middle < high
        mm = maximum(middle)
        assert mm < hi
        stack.extend(((low, middle, ml, mm), (middle, high, mm, mh)))
    print("Chord bound", n, "closed intervals")
    print("Passed, 0.49932986646 < T < 0.49932986647")


if __name__ == "__main__":
    main()
