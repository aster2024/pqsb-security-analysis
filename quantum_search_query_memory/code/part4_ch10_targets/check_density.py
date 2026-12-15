"""Johnson moments and independent interval enclosures for exact enumeration."""
from functools import lru_cache
from math import comb
from mpmath import iv

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
iv.dps = 92
R, ln, sqrt, exp = iv.mpf, iv.ln, iv.sqrt, iv.exp


def moments():
    # Compute adjacency moments on classes of intersection size j.
    cases = sites = 0
    for n in range(3, 29):
        for t in range(1, (n-1)//2+1):
            for k in range(1, t+1):
                for l in range(t-k+1):
                    m, h = n-2*l, t-l
                    dim = comb(m, h)*comb(h, k)
                    J = range(k+1)
                    weights = [(comb(m, i)-(comb(m, i-1) if i else 0))
                               * comb(h-i, k-i)*comb(m-k-i, h-k) for i in J]
                    eigen = [h*(m-h)-i*(m-i+1) for i in J]
                    up = [(h-j)*(k-j) for j in J]
                    down = [j*(m-h-k+j) for j in J]
                    diag = [h*(m-h)-up[j]-down[j] for j in J]
                    col = [0]*k+[1]
                    for power in J:
                        assert dim*col[k] == sum(weights[i]*eigen[i]**power for i in J)
                        col = [diag[j]*col[j]+(up[j]*col[j+1] if j<k else 0)
                               +down[j]*col[j-1] for j in J]
                    # Include mass above k. The common denominator cancels.
                    if l == 0:
                        base = weights
                    law = [0]*l+weights
                    for i in range(k):
                        assert law[i+1]*base[i] >= law[i]*base[i+1]
                        assert sum(law[i+1:])*sum(base[i:]) >= sum(law[i:])*sum(base[i+1:])
                    cases += 1
                    sites += k+1
    print("Johnson moments", cases, sites)


def ent(a, c, x):
    # Use only y log y terms. Pass the endpoint as the original object.
    def f(y):
        assert y > 0
        return y*ln(y)
    b = 1-a
    return (f(x)+f(1-x)+f(a-c)+f(b-x)+(0 if x is c else f(c-x))
            -f(b)-f(c)-f(a-x)-f(1-c-x))/2


def condition(a, c):
    q = 2-sqrt(2)
    assert sqrt(a-c) < q*sqrt(a)/4
    assert 2*(1-2*a)-q*q*a/8 < q*a


def fixed_example():
    eps = R(2)**(-160)
    a = R("0.5")-eps
    c = a-eps/64
    condition(a, c)
    y0, y = R("0.5")-2*eps, R("0.5")-3*eps/2
    assert (1-a)*c < y0*(1-y0) and y0 < c
    assert sqrt(a*(1-a))-sqrt((a-y0)*(1-a-y0)) < c
    first = ent(a, c, y0)/eps
    assert first > ln(2)
    assert (1-a)*c < (c-3*eps)*(1-c+3*eps)
    loss = (ent(a, c, c)-ent(a, c, c-3*eps))/eps
    assert loss < R(".11")
    t = (exp(2)-exp(-2))*(1-2*y)/(4*sqrt((a-y)*(1-a-y)))
    assert (c-y)/eps == R(31)/64
    gain = ln(t+sqrt(t*t+1))-2
    assert gain > ln(3*(1-exp(-4))/sqrt(5)) > R(".27")
    gap = (gain*31/64-loss)/2
    assert gap > R(".0412")
    print("I(y0)/eps", first, "loss/eps <=", loss, "gap/eps >=", gap)


a, c = R(".499"), R(".49895")
b, d = 1-a, 1-2*a
z = R(".5")-sqrt(R(".25")-b*c)


def rate(x):
    return ent(a, c, x)


@lru_cache(None)
def hyper(e):
    t = exp(R(e))
    return (t-1/t)/2, (t+1/t)/2


def primitive(e, x):
    S, C = hyper(e)
    P = 1-2*x
    A = sqrt((P-d)*(P+d))
    B = sqrt((P-d/C)*(P+d/C))
    theta = ln((P*S+C*B)/A)
    return (P*theta-d*ln((B+d*S/C)/A))/2, B/2, theta-R(e)*P/B


def integrals(e, x):
    u, t, _ = primitive(e, R(0))
    v, s, _ = primitive(e, x)
    return u-v, t-s, u-v-R(e)*(t-s)


def slope(x):
    return (ln(x/(1-x))+ln((a-x)/(c-x))+ln((1-c-x)/(b-x)))/2


def cover(l, r, f, g):
    stack, count = [(l, r)], 0
    while stack:
        x, y = stack.pop()
        if f(x) > g(y):
            count += 1
        else:
            assert y-x > R("1e-13")
            m, n = (2*x+y)/3, (x+2*y)/3
            stack.extend([(x, m), (m, n), (n, y)])
    return count


def point():
    condition(a, c)
    y0, y1, v, w, u = map(R, (".4948", ".496", ".49875", ".49889", ".49890"))
    assert y0 < z < y1 < v < w < u < c
    A, B, C = ".57", ".635", ".68"
    for s, lo, hi in [(".49870", "-1.394e-7", "-1.393e-7"),
                      (".49881", "1.813e-7", "1.814e-7")]:
        x = R(s)
        assert R(lo) < integrals(".6335", x)[2]-rate(x) < R(hi)
    assert sqrt(a*b)-sqrt((a-v)*(b-v)) < R(".499320")
    assert integrals(A, u)[1] < R(".499320")
    assert integrals(A, y0)[2]-rate(y1) > R("6.54e-6")
    assert rate(v)-integrals(A, v)[2] > R("1.58e-5")
    assert rate(u)-integrals(B, u)[2] > R("4.35e-7")
    assert integrals(C, c)[2]-rate(c) > R("1.02e-6")
    print("three covers", cover(y1, u, slope, lambda y: primitive(A, y)[2]),
          cover(z, w, lambda y: integrals(B, y)[2], rate),
          cover(w, c, slope, lambda y: primitive(C, y)[2]))


def maximizer(e, a, c):
    # Use the smaller root for U-r to avoid cancellation.
    S = (exp(e)-exp(-e))/2
    U, p = c*(1-c), (1-a)*c
    K = U-p
    J = 2*K+U*S*S
    dist = 2*K*K/(J+S*sqrt(4*p*K+U*U*S*S))
    assert 0 < dist < K
    x = R(".5")-sqrt((R(".5")-c)**2+dist)
    assert x*(1-x) > p and x < c
    return x


def objective(e, a, c):
    x = maximizer(e, a, c)
    d = 1-2*a
    S, C = (exp(e)-exp(-e))/2, (exp(e)+exp(-e))/2
    P = 1-2*x
    def value(t):
        Z = sqrt(t*t-(d/C)**2)
        return (t*ln(t*S+C*Z)-d*ln(Z+d*S/C)
                -(t-d)*ln(t*t-d*d)/2)/2
    return (value(R(1))-value(P)-ent(a, c, x))/e


def chords(a, c, left, right, e, floor, cap):
    d = 1-2*a
    bound = d*d/(2*sqrt((1-2*c)**2-d*d))
    witness = objective(e, a, c)
    assert floor < witness < cap
    todo = [(left, right, objective(left, a, c), objective(right, a, c))]
    count = 0
    while todo:
        l, r, f, g = todo.pop()
        err = bound*(r-l)**2/(8*l)
        if f+err < cap and g+err < cap:
            count += 1
        else:
            assert r-l > R("1e-13")
            mid = (l+r)/2
            h = objective(mid, a, c)
            todo.extend([(l, mid, f, h), (mid, r, h, g)])
    print("witness", witness, "chords", count, "cap", cap)


def published():
    q = 2-sqrt(2)
    assert R(".432088662091185") < 2/(4+q+q*q/8) < R(".432088662091186")
    a, c, left, right = R(".2"), R(".14"), R(2)**-10, R(8)
    x = maximizer(left, a, c)
    assert sqrt(a*(1-a))-sqrt((a-x)*(1-a-x)) < R(".180980")
    sc = 2*sqrt((a-c)*(1-a-c))/(1-2*c)
    assert c*(1-ln(sc)/right) < R(".150375")
    chords(a, c, left, right, R(5217443627815)/2**44,
           R(".1857508876976299"), R(".1857508876976300"))


if __name__ == "__main__":
    moments()
    fixed_example()
    point()
    assert d*d/(2*sqrt((1-2*c)**2-d*d)) < R(".0032")
    chords(a, c, R(".635"), R(".68"), R(".668291"),
           R(".49932986646617"), R(".499329866467"))
    published()
