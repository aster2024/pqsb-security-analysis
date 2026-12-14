"""Level 80. All inequalities use integers or fractions with outward rounding."""
from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb, factorial, isqrt, perm, prod

assert __debug__
U, P, W, N, rho = 2**256, 2**48, 2**28, 113, 2**204
d = 432420386565659656852420866394968145599
q, pf = U-d, U-2**32-977
Qmin, Qmax = 4201714543446696, 10518987769612830
assert Qmax == 880885*10926*10611*103
wire = [56]+[59]*7
om = [255*2**(8*(i-28)-9) for i in wire]
A0 = prod(4*x for x in om)
p = F(A0*(q+511*d), U**9)
p1 = F(A0*(U+1022*d), U**9)
h0 = F(A0*(q-16), U**9)
hc = F((q-16*rho-9*d)*prod(4*(x-2*rho) for x in om), U**9)
q1 = F(4*N*q*(om[0]-2*rho), U**2)
grid = 2**384

def up(x, scale=grid):
    return F(-(-x*scale//1), scale)

def down(x, scale=grid):
    return -up(-x, scale)

def root(x, hi=True):
    r = isqrt(x*grid**2//1)
    return F(r+int(hi and r*r < x*grid**2), grid)

def show(label, x, hi=True):
    assert x > 0
    e = 0
    while x < 1:
        x *= 10
        e -= 1
    while x >= 10:
        x /= 10
        e += 1
    v = str(int((up if hi else down)(x, 10**10)*10**10))
    print(label, '<=' if hi else '>=', v[0]+'.'+v[1:]+'e'+str(e))

def power(x, n, hi):
    f = up if hi else down
    a, b = F(1), f(x)
    while n:
        if n%2:
            a = f(a*b)
        b = f(b*b)
        n //= 2
    return a

def window(t, hi):
    return (1-power(1-t, W, not hi))/root(t, not hi)

left, right = F('1.256430')/W, F('1.256433')/W
assert power(1-left,W-1,False)*(1+(2*W-1)*left)>1
assert power(1-right,W-1,True)*(1+(2*W-1)*right)<1
cwin = F('0.638174')
assert (1-power(1-right,W,False))/root(left,False)<cwin*root(W)

def sin_series(x, terms):
    assert 0 <= x <= 3
    return sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(terms))

def sin_pi(y):
    # Reduce before approximating pi. Absolute error < 1e-12.
    y %= 2
    sign = 1 if y<=1 else -1
    y %= 1
    return sign*up(sin_series(F('3.141592653589793')*min(y,1-y),11),10**15)

def center(k, sign=1):
    y = F(127*k,256*N)
    err = F('1e-12')
    num, den = sin_pi(2*N*y), sin_pi(y)
    assert abs(den)>err
    return max(sign*(num+i*err)/(2*N*(den+j*err)) for i in (-1,1) for j in (-1,1))

def check_identities():
    # Check the exact permutation moment before imposing the numerical bound.
    z, y = (2,-3,-1,6,-5,1), (7,-2,1,-1,-1,-4)
    n = len(z)
    assert sum(z) == sum(y) == 0
    inner4 = sum(sum(a*b for a,b in zip(z,v))**4 for v in permutations(y))
    Z = sum(i*i for i in z)
    b = F(sum(i**4 for i in z), Z**2)
    a2, a4 = (F(sum(i**j for i in y),n) for j in (2,4))
    rhs = (b*a4*(1+F(4,n-1))+3*(1-b)*(n*a2**2-a4)/(n-1)
           +6*(2*b-1)*(2*a4-n*a2**2)/((n-1)*(n-2))
           +(3-6*b)*(3*n*a2**2-6*a4)/((n-1)*(n-2)*(n-3)))
    assert F(inner4,factorial(n)*Z**2) == rhs
    # Equality-target dual, entrywise, in alphabets of sizes 2, 4 and 8.
    def chi(h,t):
        return (-1)**((h&t).bit_count())
    for size in (2,4,8):
        for r in range(size):
            for s,t in permutations(range(size),2):
                dsum = sum(2 for h in range(size) for j in (s,t)
                           if chi(h,s)!=chi(h,t) and chi(h,j)!=chi(h,r))
                assert dsum == size
    print('identity checks passed (720 permutations, 500 hit/miss pairs)')

def lower():
    D, delta, m = 2**126, F(1,10**9), 2346
    T = (P-(2+4*2**32)-59823000)//m
    cap = T+500
    assert T == 119973459939 and 499*51*m <= 59823000
    x = root((1-delta)*q1, False)
    a = 583*down(x+x**3/6)
    assert 0 < a < 1
    amp = down(sin_series(a, 12))*root((1-delta)*hc/((1+delta)*q1),False)
    b = (1-F('0.000401'))*T*amp-712/root(Qmin,False)
    pair = 1-F(cap-1,2)*(F(1,Qmin)+1/((1-delta)*D*Qmin*hc))
    good = (1-comb(N,2)*(F(1,U)+F(1,2**160)))*(1-F(2*comb(2**32,2),U))
    good *= 1-(1/q1+1/(Qmin*hc))/(D*delta**2)
    loss = root(250)*F('3.2')*delta*root(cap*W*p)
    bounds = []
    for Q in (Qmin,Qmax):
        y = window(Q*p,False)/root(p)*h0*b*pair
        assert root(y,False) > loss and good > 0
        lb = (1-F(1,U**9))**2*good*(root(y,False)-loss)**2
        show('walk Q='+str(Q), lb, False)
        bounds.append(lb)
    assert min(bounds) >= F('5.4528065e-7')
    return min(bounds)

def exceptional():
    def L(v):
        return 2**(8*v-1)-1 if v else 0
    def M(D,t):
        return sum(max(0,min(t,L(a))-L(a-1))*(min(q-1,L(b))-L(b-1))
                   for a in range(1,34) for b in range(1,34) if a+b<=D-7)
    E = {D:F(4*L(D-40),q)+F(256*(16*M(D,q-1)+48*M(D,pf-q-1)),q*q)
         for D in set(wire)}
    total = F()
    for mask in range(1,256):
        S = [i for i in range(8) if mask >> i & 1]
        mass = prod(F(4*om[i],q) for i in range(8) if i not in S)
        total += min([E[wire[i]]*mass for i in S]+[
            E[wire[i]]*E[wire[j]] for i,j in combinations(S,2) if j-i>1])
    return 6*P**2*F(2*q,U)**9*total

def spectral():
    # E Lambda <= base + linear * D0^2 + residual * D0, D0=(N)_8/Q-1.
    f = perm(N,8)
    dim = comb(N,2)-N
    assert dim == 6215 and all(comb(N,j)-comb(N,j-1)>=dim for j in range(2,9))
    assert 3*F(N,N-1)+F(6*(N+7),(N-1)*(N-2))+F(3*(3*N+20),(N-1)*(N-2)*(N-3)) < F('3.4')
    assert F('3.2')*(1+F(4,N-1))+F(6*(N+7),(N-1)*(N-2))+F(3*(3*N+20),(N-1)*(N-2)*(N-3)) < F('3.4')
    pi_lo, pi_hi = F('3.14159'), F('3.14160')
    L = 2**247-1
    H = ((q-1)//2-2*L)//N
    assert abs(F(H,q)-F(127,256*N))*N*2*pi_hi*414 < F('1e-12')
    assert pi_hi*F(H-2*L-2,q) < F('0.001522')
    assert sum(F(113,8)**i/factorial(i) for i in range(50)) > 1250000
    assert F(48,208)*F(256,255)+F('1e-12') < F('.235')
    assert (1/(2*pi_lo)+F(1,256))*F(256,255)+F('1e-12') < F('.235')
    assert F(1,1)/((pi_lo*1024/q-F(1,10**200))*om[1]) < F('.17')
    high_r = F('.235')
    assert 2+2*high_r**2/(1-2*high_r**2)<F('2.125')
    # High-frequency second lobe via a tangent line on [0, pi].
    u = F('1.35')
    cs = sum((-1)**j*u**(2*j)/factorial(2*j) for j in range(11))
    for t in (0,pi_hi):
        assert sin_series(u,11)+cs*(t-u)+F('1e-12') < F('.22')*(pi_lo+t)
    assert (F('.22')+F(1,256))*F(256,255)+F('1e-12') < high_r
    base = F('2.125')+(9-F('2.125'))*207*3/F(1250000)
    linear = residual = F()
    def rnd(x):
        return up(x,10**14)
    for k in range(1,208):
        shift = F('0.000761')*k+F('1e-10')
        mu = rnd(shift+max(center(k),center(k,-1)))
        s = rnd(F(1,2)+shift+max(F(),center(2*k))/2)
        x = pi_lo*k/256
        r = min(F(1),rnd((sin_series(x,11)/x+F('.004'))/F('.996')))
        B = [F(1),max(F('.04'),(N*mu+1)/(N-1))]
        for l in range(2,9):
            e = (N*mu+1)*B[-1]+sum(N*s*B[l-j]*F(comb(N-1,l-j),comb(N-1,l-1))
                                      for j in range(2,l+1))
            B.append(rnd(max(e/(N-l), F('.04')*B[-1])))
        assert all((B[l]+B[l-1])**2 <= F('3.2')*s*B[l-1]**2 for l in range(1,9))
        mass0 = (1+r)*mu+sum(2*r**(l-1)*B[l] for l in range(2,9))
        V = [rnd(r**(2*l-2)*l*l*F(N,N-l)**2*s*B[l-1]**2) for l in range(1,9)]
        factor = min((root(sum(V[0::2]))+root(V[1]+V[5])+root(V[3])+root(V[7]))**2,
                     F(16,9)*sum(V))
        lin4 = rnd(F('3.4')*F(N-1,N-8)**2*factor**2/N**2)
        sd = rnd(root(s))
        total = F()
        for l in range(2,9):
            row = r**(l-1)*sum(comb(l,t)*sd**t*mu**(l-t) for t in range(2,l+1))
            col = r**(l-1)*max((l-t+1)*sd**t*mu**(l-t) for t in range(2,l+1))
            total += row*col
        res2 = rnd(2*F(N**8,f)*total/dim)
        b = F(31,100)-F(12*k,10000)
        a = F('1.125')-mass0-b
        assert min(a,b)>0
        linear += rnd(27*lin4/(256*a**3))
        residual += rnd(res2/(4*b))
    show('Lambda base',base)
    show('Lambda coefficient D0^2',linear)
    show('Lambda coefficient D0',residual)
    def coeff(Q):
        D0 = F(f,Q)-1
        lam = base+linear*D0**2+residual*D0
        z = root(1-1/lam)
        return z/(1+2*z),lam
    return coeff

def main():
    check_identities()
    lb = lower()
    exc = exceptional()
    show('exceptional',exc)
    old = P*(p+cwin*root(W*p*p1))+exc
    show('old',old)
    assert old<F('2.3596260e-6')
    coeff = spectral()
    show('E Lambda uniform',coeff(Qmin)[1])
    show('E gamma uniform',coeff(Qmin)[0])
    switch = F(64*(4*P)**4,U)
    eps = 8*root(F(81*P+36+18*P,U))
    sharing = F(2*9*512*P,2**128)+F(4,U)+4*P*eps+switch
    show('sharing per P incl. switch',sharing)
    lift = P*W*p*(Qmax*p*F(511*d,q)+root(2*Qmax*p*F(511*d,q)))
    show('lifts', lift)
    def score(Q, C):
        t = F(Q*A0,q**8)
        eta = root(t)/(1-t)
        return (root(eta*C*root(1+F(d,q))+sharing)+eta)**2
    def global_bound(C):
        return P*p*cwin*root(W)*score(Qmax,C)/root(Qmax*h0,False)+exc+lift
    show('uniform without spectral averaging',global_bound(F(1,3)))
    show('uniform with spectral averaging',global_bound(coeff(Qmin)[0]))
    # On each interval, C decreases and score(t,C)/sqrt(t) increases at fixed C
    # except for the additive sharing term. Bound that term separately.
    def block(lo,hi):
        C = coeff(lo)[0]
        t = F(hi*A0,q**8)
        R = root(F(A0,q**8)/h0)/(1-t)
        factor = (root(R*C*root(1+F(d,q))+sharing/root(lo*h0,False))
                  +R*root(root(hi*h0)))**2
        if hi*h0<left:
            wg = window(hi*h0,True)
        elif lo*h0>right:
            wg = window(lo*h0,True)
        else:
            wg = cwin*root(W)
        return P*p*factor*wg+exc+lift
    cuts = [Qmin+(Qmax-Qmin)*i//1024 for i in range(1025)]
    ub,lo,hi = max((block(l,h),l,h) for l,h in zip(cuts,cuts[1:]))
    print('maximizing bracket',lo,hi)
    show('upper',ub)
    show('upper / lower',ub/lb)
    assert lb < ub < old
    assert ub <= F('7.28248e-7') and ub/lb < F('1.336')
    assert global_bound(F(1,3)) <= F('8.12794e-7')
    assert global_bound(coeff(Qmin)[0]) <= F('7.36888e-7')

if __name__ == '__main__':
    main()
