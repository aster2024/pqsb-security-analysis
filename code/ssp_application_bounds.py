#!/usr/bin/env python3
"""Reproduce the SSP tables with outward-rounded rational arithmetic."""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from itertools import product
from math import comb, isqrt


U, V = 2**256, 2**160
ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
FIELD = 2**256 - 2**32 - 977
N, H, W = 113, 8, 2**28
Q0, ONLINE = 2**48, 2**20
SCALE = 2**512


def sqrt_bound(x, upper=True):
    x = F(x)
    n = isqrt(x.numerator * SCALE**2 // x.denominator)
    exact = n*n*x.denominator == x.numerator*SCALE**2
    return F(n + int(upper and not exact), SCALE)


def scientific(x, upper=True):
    with localcontext() as ctx:
        ctx.prec = 8
        ctx.rounding = ROUND_CEILING if upper else ROUND_FLOOR
        return format(Decimal(x.numerator) / Decimal(x.denominator), ".7E")


def der_limit(width):
    return 2**(8*width-1)-1 if width > 0 else 0


def width_count(width, top):
    return max(0, min(top, der_limit(width)) - der_limit(width-1))


def position_exception(limit):
    def pairs(top):
        return sum(width_count(a, top)*width_count(b, ORDER-1)
                   for a in range(1, 34) for b in range(1, 34)
                   if a+b <= limit-7)
    return (F(4*der_limit(limit-40), ORDER)
            + F(256*(16*pairs(ORDER-1)+48*pairs(FIELD-ORDER-1)), ORDER**2))


def density_422():
    delta = F(U-ORDER, ORDER)
    inflation = (1 + 511*delta)/(1+delta)**9
    exception, prefix, assignments = F(0), F(1), 1
    for j, limit in enumerate((56,)+(59,)*7, 1):
        assignments *= H-j+1
        exception += (F(2*ORDER, U)**(j+1) * assignments * prefix
                      * position_exception(limit))
        prefix *= F(4*der_limit(limit-28), ORDER)
    main = F(U, ORDER)**8/2**80
    assert prefix < main and exception < F(1, 2**100)
    cell = ((ORDER-1)//2 - 2**248)//N - 2**248 - 1
    assert cell >= 2**240
    assert N*(F(1, 2**204)+F(2, cell)) <= F(1, 2**197)
    return inflation*main + F(1, 2**100)


def bound_422(q1, q2, alpha, upper=True):
    def root(x):
        return sqrt_bound(x, upper)
    q = Q0+q1+q2
    t, k = 2*q+H, q+N+(2*H+8)*W+9*H+13
    e = (comb(N, 2)*(F(1, U)+F(1, V))
         + ((root(6)*(t+1)+1)*root(F(N, V))+(2*t+1)*root(F(1, 2**197)))**2)
    eps = e + F(8, U)*((k+2)*root(k+1)+1)**2 + F(128*k**3, U)
    online = (root(6)*(q1+q2+3)+1)*root(alpha)
    d = F(4*Q0, 2**128)
    return eps, online+d


def check_coverage():
    # Four equally likely row classes: fail, hit, other pass, other pass.
    for width in range(1, 6):
        counts = [0, 0]
        for tape in product(range(4), repeat=width):
            passes = [value for value in tape if value]
            counts[0] += bool(passes and passes[0] == 1)
            counts[1] += 1 in passes
        assert F(counts[0], 4**width) == (1-F(1, 4)**width)/3
        assert F(counts[1], 4**width) == 1-F(3, 4)**width


def check_toys():
    alpha = F(1, 2**12)
    beta = F(64, 2**32)
    sharp = (sqrt_bound(beta)+sqrt_bound(alpha))**2
    assert sharp == F(129**2, 8192**2) and sharp < F(1016, 1000)*alpha
    two_online = (sqrt_bound(beta)+(2*sqrt_bound(6)+1)*sqrt_bound(alpha))**2
    assert two_online <= F("8.5181132e-3") and sharp <= F("2.4797023e-4")
    assert (64*sqrt_bound(6, False)+1)**2*alpha > 1
    print(f"Lane toy: old=1; (64,0,0)<={scientific(sharp)}; "
          f"(64,1,1)<={scientific(two_online)}; blind=1/4096")

    labels = comb(N, H)
    p = F(1, 2**81)
    r, size = 2**39, 2**128
    assert 2*r+3 <= Q0 and 2*p == F(1, 2**80)
    assert 2**38 < labels < 2**39
    tail = 4/(size*p)
    assert tail == F(1, 2**45)
    assert (2*r+1)*sqrt_bound(p/2, False) >= F(1, 2)
    assert (2*r+1)*F(4, 3)*sqrt_bound(2*p) < F(3, 2)
    issuer = W*labels*p
    assert issuer < 1
    issue_lower = issuer-comb(W, 2)*(labels*p)**2
    lower = (1-F(1, U))*(1-tail)*F(1, 10)*issue_lower
    assert lower >= F("5.6810602e-6") > F(1, 2**20)
    # Four raw calls per Grover mark, all honest rows, plus setup and checks.
    assert 4*r + 2*(H+1)*W + 4*N + 32 < Q0
    switching = F(128*Q0**3, U)
    assert switching == F(1, 2**105) and lower-switching > F(1, 2**20)
    print(f"Overlap example: {labels} subsets; win>={scientific(lower, False)} "
          "with Q_on = 0")


def main():
    if not __debug__:
        raise RuntimeError("Checks require Python without -O.")
    check_coverage()
    alpha = density_422()
    assert F(1, 2**80) < alpha <= F("8.2718141e-25")
    print(f"422: alpha<={scientific(alpha)}; Q0=2^48; W=2^28; one side rule")
    print("Q1       Q2       beta=0 upper    beta=2^-21 upper    total-only")
    for q1, q2 in [(0, ONLINE), (ONLINE//2, ONLINE//2), (ONLINE, 0)]:
        eps, cost = bound_422(q1, q2, alpha)
        zero = eps+cost**2
        small = eps+(sqrt_bound(F(1, 2**21))+cost)**2
        old = (sqrt_bound(6, False)*(Q0+q1+q2+3)+1)**2 * alpha
        assert old > 1 and zero < small < F(1, 2**20)
        assert zero <= F("5.4571560e-12") and small <= F("4.8006883e-7")
        assert eps <= F("1.4701788e-16")
        print(f"{q1:<8} {q2:<8} {scientific(zero)}   {scientific(small)}       1")
    eps_low, cost_low = bound_422(ONLINE//2, ONLINE//2, alpha, False)
    target = F(1, 2**20)
    lower_amp = sqrt_bound(target-eps, False)-cost
    upper_amp = sqrt_bound(target-eps_low)-cost_low
    assert 0 < lower_amp <= upper_amp
    floor, ceiling = lower_amp**2, upper_amp**2
    assert F("9.49117e-7") < floor <= ceiling < F("9.49118e-7")
    assert F(4*Q0, 2**128)**2 == F(1, 2**156)
    assert Q0*F(1, 2**70)+6*Q0**2*F(1, 2**122) < F(1, 2**21)
    assert F(W, 2**29*(2**31-1)) == F(1, 2**32-2)
    print(f"eps<={scientific(eps)}; d^2=2^-156; "
          "9.49117e-7 < beta_crit < 9.49118e-7")
    check_toys()
    print("PASS: First/Any coverage, 422 arithmetic, three splits, both examples")


if __name__ == "__main__":
    main()
