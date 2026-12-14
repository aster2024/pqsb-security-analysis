"""Independent rational check of the two level-80 nomination intervals."""
from fractions import Fraction as R
from math import comb, isqrt, factorial, prod

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

U, d, rho = 2**256, 432420386565659656852420866394968145599, 2**204
q, W, P, D, N = U-d, 2**28, 2**48, 2**90, 113
widths = [255*2**(8*n-9) for n in [28]+[31]*7]
p = R((q+511*d)*prod(4*x for x in widths), U**9)
hc = R((q-16*rho-9*d)*prod(4*(x-2*rho) for x in widths), U**9)
first = R(4*N*q*(widths[0]-2*rho), U**2)
base = 10**80

def root(x, upper=False):
    a = isqrt(int(x*base**2))
    assert R(a,base)**2 <= x < R(a+1,base)**2
    return R(a+int(upper),base)

def asin_max(x):
    assert 0 < x < 1
    return x + x**3/(6*(1-x*x))

def sine(x, upper=False):
    assert 0 < x <= R(3,2)
    n = int(x*base)
    y = R(n+int(upper),base)
    assert 0 < y <= R(3,2)
    return sum((-1)**j*y**(2*j+1)/factorial(2*j+1) for j in range(5 if upper else 6))

def g_lower(t):
    # g is decreasing. After term 60 the tail starts positive and
    # absolute terms decrease because (W-i)*t/(i+1) < 3/(i+1).
    x = R(int(t*base)+1,base)
    assert t < x and W*x < 3
    return sum((-x)**(i-1)*comb(W,i) for i in range(1,61))

def check(l,h,B,expected):
    e, A, f = R(1,1000), 523, l*hc
    assert 0 < f < first < 1 and 0 < l <= h and h*p < 1
    for k, density, target in [(A,first,R(12,100)), (B,f,R(11655,10000*A))]:
        assert k%2 and k*root(density,True) < target < (k+2)*root(density)
    x = A*root((1-e)*first)
    y = A*asin_max(root((1+e)*first,True))
    lo = B*sine(x)*root((1-e)*f/((1+e)*first))
    hi = B*asin_max(sine(y,True)*root((1+e)*f/((1-e)*first),True))
    assert 0 < x <= y <= R(3,2) and 0 < lo <= hi <= R(3,2)
    eta = (1/first + 1/f)/(D*e*e)
    assert 0 < eta < 1
    success = (1-eta)*sine(lo)**2
    cost = B*(4*A+14)
    M = (P-2-4*2**32)//cost
    assert M > 0 and M*D <= (2**31-3)*2**96
    record = M*success - comb(M,2)*success**2/l
    assert record > 0
    setup = 1-comb(N,2)*(R(1,U)+R(1,2**160))
    pool = 1-R(2*comb(2**32,2),U)
    win = setup*pool*record*hc*g_lower(h*p)-R(128*(P+N+24*W+85)**3,U)
    assert int(win*10**14) == expected
    print(l,h,A,B,cost,M,'floor(10^20 * bound) =',int(win*10**20))
    return win

L, H, V = 4201714543446696, 7050000000000000, 10518987769612830
assert L < H < V
low = min(check(L,H,37,32365155),check(H,V,29,32285014))
assert R(32285014,10**14) <= low < R(1,2**21)
print("PASS")
