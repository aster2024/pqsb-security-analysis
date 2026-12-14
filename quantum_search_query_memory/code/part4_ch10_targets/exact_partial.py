"""Johnson masses, tilted walks and interval bounds for exact partial enumeration."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb, exp, sqrt, asinh, sinh
from mpmath import iv, mp
import numpy as np

iv.dps = 45
mp.dps = 55


def check_masses():
    cases = levels = compressed = 0
    worst = 0.0
    for n in range(2, 35):
        for t in range(1, n):
            h = min(t, n-t)
            if n <= 10:
                # The Johnson eigenvalues (t-j)(n-t-j)-j decrease strictly.
                rows = list(combinations(range(n), t))
                matrix = np.zeros((len(rows), n))
                for i, row in enumerate(rows):
                    matrix[i, list(row)] = 1
                adj = (matrix @ matrix.T == t-1).astype(float)
                val, vec = np.linalg.eigh(adj)
            for k in range(1, t + 1):
                p = [Fraction(1)]
                for weight in range(t - k, t):
                    new = [Fraction()] * (len(p) + 1)
                    for j, mass in enumerate(p):
                        if not mass:
                            continue
                        up = Fraction(n - t - j, weight + n - t - 2*j + 1)
                        new[j+1] += up * mass
                        new[j] += (1-up) * mass
                    p = new
                p.extend([Fraction()] * max(0, h+1-len(p)))
                for j in range(h+1):
                    rank = comb(n, j) - (comb(n, j-1) if j else 0)
                    formula = Fraction(rank * (comb(t-j, k-j) if k>=j else 0) * comb(n-k-j, t-k),
                                       comb(n, t) * comb(t, k))
                    assert formula == p[j] and (p[j] > 0) == (j <= k)
                    levels += 1
                    if n <= 10:
                        keep = np.all(matrix[:, :k] == 1, axis=1)
                        cols = val > (t-j)*(n-t-j)-j-0.5
                        block = vec[keep][:, cols]
                        norm = np.linalg.eigvalsh(block @ block.T)[-1]
                        worst = max(worst, abs(norm-float(sum(p[:j+1]))))
                        compressed += 1
                assert sum(p[:h+1]) == sum(p) == 1
                cases += 1
    assert (levels, compressed) == (50762, 540) and worst < 1e-11
    print("Insertion law and incidence formula agree, cases and rational masses", cases, levels)
    print("Conditional compressions and largest absolute error", compressed, worst)


def check_walk():
    cases = 0
    for s in (0.12, 0.55, 0.81, 0.995):
        b = sqrt(1-s*s)
        for w in (0.08, 0.5, 1.2):
            h = asinh(s * sinh(w))
            r, l = b, exp(h) - s * exp(w)
            length = sqrt(r*r + l*l)
            r, l = r / length, l / length
            state = {0: (r, l)}
            for m in range(1, 45):
                after = {}
                for j in range(-m, m+1):
                    R, L = state.get(j, (0, 0))
                    right = s*state.get(j-1, (0, 0))[0] + b*L
                    left = b*R - s*state.get(j+1, (0, 0))[1]
                    after[j] = (right, left)
                state = after
                mass = {j: R*R + L*L for j, (R, L) in state.items()}
                assert abs(sum(mass.values()) - 1) < 1e-12
                moment = sum(exp(2*w*j-2*m*h)*p for j, p in mass.items())
                assert 1/(2*m+1)-1e-12 <= moment <= 1+1e-12
                for idx, initial in enumerate((r, l)):
                    tilted = sum(exp(w*j-m*h)*v[idx] for j, v in state.items())
                    assert abs(tilted-initial) < 1e-11
                cases += 1
    assert cases == 528
    print("Walk normalization, tilted sums and moment bounds, cases", cases)


def entropy(x):
    return -x*iv.ln(x) - (1-x)*iv.ln(1-x)


def asinh_interval(u):
    return iv.ln(u+iv.sqrt(1+u*u))


def atanh_interval(u):
    return iv.ln((1+u)/(1-u))/2


A = iv.mpf(1)/5
B = 1-A
C = iv.mpf(7)/50
D = 1-2*A


def transport(a, c, E, x):
    b, d = 1-a, 1-2*a
    sh, ch = (iv.exp(E)-iv.exp(-E))/2, (iv.exp(E)+iv.exp(-E))/2
    rate = (entropy(a)+a*entropy(c/a)-entropy(x)
            -(a-x)*entropy((c-x)/(a-x))
            -(1-c-x)*entropy((a-c)/(1-c-x)))/2

    def radius(p):
        return iv.sqrt(p*p-d*d/(ch*ch))

    def primitive(p):
        return (p*asinh_interval(p*sh/iv.sqrt(p*p-d*d))
                - d*atanh_interval(d*sh/ch/radius(p)))/2

    F = primitive(iv.mpf(1))-primitive(1-2*x)
    tau = (radius(iv.mpf(1))-radius(1-2*x))/2
    return F, rate, tau


@lru_cache(None)
def at(e):
    """Return the maximum quotient, its location and F for dyadic e."""
    E = iv.mpf(e)
    j = ((iv.exp(E)-iv.exp(-E))/2)**2
    h = 2*B*C+j*C*(1-C)
    u = (h+iv.sqrt(h**2-4*(1+j)*(B*C)**2))/(2*(1+j))
    x = (1-iv.sqrt(1-4*u))/2
    assert B*C < u and u < C*(1-C)
    F, rate, _ = transport(A, C, E, x)
    return (F-rate)/E, x, F


def check_scope():
    a, c, E = map(iv.mpf, ("0.499", "0.49895", "0.6335"))
    for x, sign in (("0.49870", -1), ("0.49881", 1)):
        F, rate, tau = transport(a, c, E, iv.mpf(x))
        diff = F - E*tau - rate
        print("High density, x and C_E-I", x, diff)
        lo, hi = ("1.393e-7", "1.394e-7") if sign < 0 else ("1.813e-7", "1.814e-7")
        assert iv.mpf(lo) < sign*diff < iv.mpf(hi)
        assert iv.mpf(x)*(1-iv.mpf(x)) > (1-a)*c
    q = 2-iv.sqrt(2)
    cutoff = 2/(4+q+q*q/8)
    assert iv.mpf("0.432088662091185") < cutoff < iv.mpf("0.432088662091186")
    print("Uniform density cutoff", cutoff)


def bracket(tight):
    # For each fixed x, bound -F'' by 4 or by 4c. Divide the
    # interpolation error by the left endpoint before maximizing in x.
    if tight:
        lower = iv.mpf("0.1857508876976299")
        upper = iv.mpf("0.1857508876976300")
        witness = 5217443627815 / 2**44
    else:
        lower = iv.mpf("0.1857508876")
        upper = iv.mpf("0.1857508878")
        witness = 0.29657745361328125
    curvature = 4*C if tight else iv.mpf(4)
    lw, _, _ = at(witness)
    assert lw > lower
    small, large = 2**-10, 8
    _, x0, _ = at(small)
    # At small E use monotonicity of x(E).
    assert iv.sqrt(A*B)-iv.sqrt((A-x0)*(B-x0)) < iv.mpf("0.180980")
    # At large E use theta_E <= E - log s(c).
    s_min = 2*iv.sqrt((A-C)*(B-C))/(1-2*C)
    assert s_min > iv.mpf("0.5") and C*(1-iv.ln(s_min)/large) < iv.mpf("0.150375")
    boxes = [(small, large)]
    passed = 0
    while boxes:
        l, r = boxes.pop()
        left, right = at(l)[0], at(r)[0]
        cap = max(left.b, right.b) + curvature*(iv.mpf(r)-l)**2/(8*iv.mpf(l))
        if cap < upper:
            passed += 1
            continue
        mid = (l+r)/2
        assert l < mid < r and left < upper and right < upper
        boxes.extend(((l, mid), (mid, r)))
    print("Witness interval", lw)
    print("Intervals covering the middle range", passed)
    assert passed == (149 if tight else 215)
    print("Strict bounds", lower, upper)
    if not tight:
        return
    for e in (small, 0.125, witness, 1, 3, large):
        _, x, F = at(e)
        m = mp.mpf(x.mid)
        a, b = mp.mpf(1)/5, mp.mpf(4)/5
        value = mp.quad(lambda v: mp.asinh(mp.sinh(e)*(1-2*v) /
                                            (2*mp.sqrt((a-v)*(b-v)))), [0, m])
        assert abs(value-mp.mpf(F.mid)) < mp.mpf("1e-30")
    print("Antiderivative agrees with quadrature at six points")


if __name__ == "__main__":
    check_masses()
    check_walk()
    bracket(False)
    bracket(True)
    check_scope()
