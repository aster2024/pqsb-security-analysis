"""Exact rational bounds and finite examples for serial queries in Chapter 3."""
from fractions import Fraction as F
from math import isqrt


def sqrt_up(x):
    n = 10**10
    return F(isqrt(x.numerator * n**2 // x.denominator) + 1, n)


def maximum(c, b, a):
    # max_{[0,1]} c + b x + a x^2
    z = max(c, c + b + a)
    if a < 0 and 0 < b < -2 * a:
        z = max(z, c - b*b / (4*a))
    return z


def certificate():
    k, A, B = F(3, 8), F(19, 25), F(9, 50)
    s, a = sqrt_up(F(5, 8)), sqrt_up(F(5, 24))
    d, q = s/3, a + s/3
    sa0 = F(36084, 100000)
    assert sa0**2 < F(25, 192) and q < F(72, 100)
    assert A + 4*B/3 == 1 and A > 2*k
    hmax = F(191, 1000)
    assert 4*A*B*hmax**2 >= k**4
    D = d*(q+a)*q**2
    K = q**3 * (1+q**2*k**2)
    L = s*d*q
    cb = 2*s*a*q**2 + s*d*q**3*hmax + 2*D*q**2*hmax**2
    cm = L + q**3 + D*hmax
    # cb b^2 + cm b beta <= E (b^2 + b beta + beta^2/3)
    E = F(444, 1000)
    assert cb < E and (cm-E)**2 < 4*(E-cb)*E/3
    bound = F(515, 10000)
    top = F(0)
    n = 4096
    for j in range(n):
        # x=A v, H^2=k^4 x(1-x)/(AB), J=(2kv)^2
        l, r = F(j, n), F(j+1, n)
        m = min(r, max(l, F(1, 2)))
        H = sqrt_up(k**4*m*(1-m)/(A*B))
        J = (2*k*r/A)**2
        assert J < 1
        W = H**2 / (2*(1-J))
        f0 = J * sqrt_up(1-(2*k*l/A)**2)/2
        f1 = 1-1/sqrt_up(1/(1-J))
        L0 = (L + K*f0)*H
        L1 = D*H**2 + K*f1*H
        W0 = (s*a*q**2 + 2*s*d*q**3*H)*W
        W1 = D*H**2 + q**3*(2*s + q**2*H)*W
        z = maximum(L1+W1, max(0, L0-L1), W0-W1)
        assert z <= bound, j
        top = max(top, z)
    amp = k*(sa0 - bound - E*k**2/3)
    w = (F(72, 100)*k)**2
    assert F(3, 2)/A <= 2
    # Account for a different row extracted at an interruption.
    lost = F(1, 40)
    assert 2*s*s*q*q*k**4/(4*A*B) < lost
    inv = (1+w)/amp**2 + 5/(1-2*w-lost)
    assert inv < 98
    print("intervals", n, "largest upper bound (decimal)", float(top))
    print("amplitude lower bound", amp, "reciprocal factor", inv, float(inv))


def upper_example(q):
    # Each coordinate denotes (u + v sqrt(2)) / den in units of 1/sqrt(2N).
    n = q**4
    size = 2*q*q
    def step(a, b, z):
        return (-(n-2)*b-2*z, -n*a, -2*(n-1)*b+(n-2)*z)
    u, v, den = (1, -1, 0), (0, 0, 1), 1
    for _ in range(q-4):
        u, v, den = step(*u), step(*v), den*n
    au, av = F(u[0]-u[1], 2*den), F(v[0]-v[1], 2*den)
    zu, zv = F(v[2], den), F(u[2], 2*den)
    h, w = F(1, n), F(size-1, size*q)
    c = (1-h)*au+h*zu+2*w*(zv-av)
    d = (1-h)*av+h*zv+w*(zu-au)
    # Use the unique solution event and the bound 1-1/N on the other rows.
    n2 = 10**18
    t = isqrt(2*n2*n2)
    lower = c + d*F(t+(d < 0), n2)
    assert lower > 0
    return (1-h)*lower**2/3


def rotation_test():
    """Check the coherence identity over Q(sqrt(3)) for three rows."""
    # Tags are E, three true letters and a pad.
    rows, dim = range(3), range(8)
    co = [F(3, 5), F(5, 13), F(8, 17)]
    si = [F(4, 5), F(12, 13), F(15, 17)]
    beta = [v/2 for v in si]
    zero = [F(0)]*8
    assert all(x*x+y*y == 1 for x, y in zip(co, si))

    def sweep(reg, reverse=False):
        for i in (rows if reverse else reversed(rows)):
            c, t = co[i], (-si[i] if reverse else si[i])
            for j in dim:
                k = j | (1 << i)
                if j != k:
                    x, y = reg[0][k], reg[i+1][j]
                    reg[0][k], reg[i+1][j] = c*x+t*y, -t*x+c*y

    def select(reg):
        # The reflection sends the pad to the four equal amplitudes.
        for j in dim:
            z = (reg[4][j] - sum(reg[h][j] for h in (1, 2, 3)))/2
            for h in (1, 2, 3):
                reg[h][j] += z
            reg[4][j] -= z

    def prefix(j, lo, hi):
        v = F(1)
        for h in range(lo, hi):
            if j & (1 << h):
                v *= co[h]
        return v

    def dot(x, y):
        return sum(a*b for a, b in zip(x, y))

    def cut(v, i, l):
        return [v[j] for j in dim if (j >> i) & 1 == l]

    def inner(x, y):
        return (dot(x[0], y[0])+3*dot(x[1], y[1]),
                dot(x[0], y[1])+dot(x[1], y[0]))

    def test_one(psi):
        reg = [psi.copy()] + [zero.copy() for _ in range(4)]
        sweep(reg, True)
        select(reg)
        z = reg[4]
        expected = [sum(beta[h]*prefix(j, 0, h)*psi[j | (1 << h)]
                        for h in rows if not j & (1 << h)) for j in dim]
        assert z == expected
        # Rescale E and address tags by sigma and F by rho before rotating.
        f = ([2*x/3 for x in psi], [-5*x/9 for x in z])
        reg[4] = [2*x/3 for x in z]
        irr = [zero.copy() for _ in range(4)] + [[x/3 for x in psi]]
        for r in (reg, irr):
            select(r)
            sweep(r)
        out = list(zip(reg, irr))
        assert F(5, 8)*sum(inner(v, v)[0] for v in out) + F(3, 8)*inner(f, f)[0] == dot(psi, psi)
        assert 5*sum(inner(v, v)[1] for v in out) + 3*inner(f, f)[1] == 0
        for i in rows:
            def m(v):
                return inner(tuple(cut(x, i, 0) for x in v),
                             tuple(cut(x, i, 1) for x in v))
            def apply_b(v):
                r = zero.copy()
                for j in dim:
                    for h in range(i+1, 3):
                        if not j & (1 << h):
                            r[j | (1 << h)] += v[j]*beta[h]*prefix(j, i+1, h)
                return r
            phi = ([-x/3 for x in z], [x/3 for x in psi])
            bp = tuple(apply_b(x) for x in phi)
            dp = ([x*prefix(j, 0, i) for j, x in enumerate(psi)], zero)
            def pair(u, l, v, k):
                return inner(tuple(cut(x, i, l) for x in u),
                             tuple(cut(x, i, k) for x in v))
            for h in (0, 1):
                lhs = (sum(m(v)[h] for v in out) + F(3, 5)*m(f)[h]
                       - F(8, 5)*m((psi, zero))[h])
                rhs = beta[i]*sum((-1)**l*(pair(dp, l, phi, l)[h]+pair(bp, l, phi, l)[h])
                                  for l in (0, 1))
                rhs -= (1-co[i])*(pair(dp, 0, bp, 1)[h]-pair(bp, 0, dp, 1)[h]
                                  + m(bp)[h]+m(phi)[h]/4)
                assert lhs == rhs, (psi, i, h, lhs, rhs, z)

    count = 0
    for j in dim:
        for l in range(j+1):
            test_one([F(h in (j, l)) for h in dim])
            count += 1
    print("three rows, inputs", count, "coherence identities", 3*count)


def examples():
    for q in (8, 16, 32, 64, 128, 256, 512, 1024):
        val = upper_example(q)
        print("queries", q, "floor of 1e6 times lower bound for Q/Vcoh", (10**6 * val)//1)
    # Reading all n rows with n+1 letters.
    for n in (1, 2, 3):
        print("rows read", n, "exact Q/Vcoh", 1-F(n, n+1)**n)
    theta2 = F(3, 8)**2*F(25, 192)
    # Enclose the limit using alternating cosine sums.
    term, total = F(1), F(0)
    for j in range(1, 7):
        term *= -4*theta2/((2*j-1)*(2*j))
        total -= term/2
    assert F(1819906, 10**8) < total < total + term/2 < F(1819907, 10**8)
    print("interval for limiting ratio", float(total), float(total+term/2))


if __name__ == "__main__":
    certificate()
    rotation_test()
    examples()
