"""Whole-message lower bounds with a public first-edge interval."""
from math import comb, prod
from fractions import Fraction as F
from mpmath import iv, mp

if not __debug__:
    raise RuntimeError("Enable assertions")
iv.dps = mp.dps = 90
I, root = iv.mpf, iv.sqrt
U, W, P, N = 2**256, 2**28, 2**48, 113
q = U - 432420386565659656852420866394968145599
l, h = 5147241831340797, 7907044076170321
D, L, delta = 2**126, 3350, I("2e-11")
pre = 2 + 4*2**32
widths = [255*2**215] + [255*2**239]*7
high, low = 2**223-1, 2**215
A0 = prod(4*w for w in widths)
p = I(A0*(q+511*(U-q)))/U**9
h0 = I(A0*(q-16))/U**9

def triangle(x):
    return max(x,0)*max(x+1,0)//2

def overlap(rho, size):
    # Count (d,t) with d in the centered mark, 0 <= t < rho and
    # low <= |d+t| <= high. Count lattice points under four diagonals.
    assert size%2 == rho%2 == 0
    left = 1-(rho+size)//2
    def below(z):
        x = z-left
        return triangle(x)-triangle(x-size)-triangle(x-rho)+triangle(x-size-rho)
    count = below(high+1)-below(low)+below(1-low)-below(-high)
    assert count == 2*(below(high+1)-below(low))
    assert 0 < count <= size*rho
    return count

def amplify(A,x):
    # Imaginary part of (sqrt(1-x)+i sqrt(x))**A by binary powering.
    def mult(v,w):
        a,b = v
        c,d = w
        return a*c-b*d,a*d+b*c
    assert A%2 and A*root(x/(1-x)) < I("1.5")
    v,w = (I(1),I(0)),(root(1-x),root(x))
    while A:
        if A%2:
            v = mult(v,w)
        w = mult(w,w)
        A //= 2
    return v[1]

def bound(b,A,cut):
    rho = U >> b
    size = 9*rho//4 if cut else rho+2*high
    assert size+rho < 2**248 and 2*rho < widths[1]
    c = overlap(rho,size)
    if cut:
        cell = ( (q-1)//2-2*(2**247-1) )//N-2**248+1
        def prob(a):
            left = 2**247+a*(cell+2**248-1)
            return F(((left+cell)//rho-(left+rho-1)//rho)*rho,cell)
        full = min(map(prob,range(N)))
        assert full >= F(cell-2*rho,cell)
    else:
        assert c == 2*widths[0]*rho
        full = F(1)
    u = F((q-16)*c,q*size*rho)*full
    if cut:
        assert u > F(".8229164")
    q1 = I(2*N*q*size)/U**2
    hm = I(q*2*size*prod(4*(w-2*rho) for w in widths[1:]))/U**9
    assert 0 < h*hm < q1 < 1 and 0 < u <= 1
    def a(k,e):
        return amplify(A,(1+e)*q1)*root(k*hm*(1+e)/((1-e)*q1))
    amin,amax = a(l,-delta),a(h,delta)
    assert iv.pi/102 < amin < amax < I(".054")
    step = 4*A+14
    T = (P-pre)//step-3349*51
    assert T == {27:673343840783,33:124648986349,34:129227467787}[b]
    assert T>0 and pre+step*(T+3349*51)<=P
    drift = 2*(iv.pi/(L+1))**2*root(I(L+2)/(3*(L+1)))
    inv = 1/root(1-amax**2)
    n = (1-drift*root(I(2))*inv)*amin*T-root(I(2))*L-I("1.5")-(amax*inv)**2
    M = (L+amax*T+1)*inv+amax**2*inv**3
    assert M**2 < T*n/10
    eta = (1/q1+1/(l*hm))/(delta**2*D)
    pair = 1-I(T)/(20*l)*(1+1/((1-delta)*D*hm))
    assert pair>0 and eta<I(".1")
    loss = I("3.2")*delta*root(I(L)/2*(T+L)*W*p)
    success = (1-I(comb(N,2))*(I(1)/U+I(1)/2**160))*(1-I(2*comb(2**32,2))/U)
    bounds = []
    for k in [l,h]:
        # Repeated squaring with outward rounding.
        miss = 1-k*p
        for _ in range(28):
            miss *= miss
        y = (1-miss)/(k*p)*h0*root(I(k)/l)*n*pair*u.numerator/u.denominator
        assert root(y)>loss
        bounds.append(success*(1-eta)*(root(y)-loss)**2*(1-I(1)/U**9)**2)
    result = min(x.a for x in bounds)
    print(b,A,T,"cut" if cut else "full","useful fraction >=",mp.nstr(mp.mpf(u.numerator)/u.denominator,13))
    print("lower endpoint",result)
    return result

if __name__ == "__main__":
    assert bound(33,561,True) > I("5.0190462e-7") > I(1)/2**21
    assert bound(34,541,False) > I("5.1214158e-7") > I(1)/2**21
    assert bound(27,101,False) > I("9.6982236e-8")
