"""Compression-query coverage bounds for the 113-commitment layout."""
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
from fractions import Fraction as F
from itertools import accumulate, combinations
from math import comb, isqrt, prod
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING


def show(x, up=True):
    x = F(x)
    with localcontext() as ctx:
        ctx.prec = 14
        ctx.rounding = ROUND_CEILING if up else ROUND_FLOOR
        return str(Decimal(x.numerator) / Decimal(x.denominator))


def ceildiv(a, b):
    return -(-a // b)


G = 1 << 512


def root(x, up=True):
    x = F(x)
    assert x >= 0
    z = isqrt(x.numerator * G**2 // x.denominator)
    return F(z + int(up and z*z*x.denominator < x.numerator*G**2), G)


def power(x, n, up):
    x = F(x)
    assert 0 <= x <= 1 and n > 0 and n & (n-1) == 0
    div = ceildiv if up else int.__floordiv__
    z = div(x.numerator * G, x.denominator)
    while n > 1:
        z = div(z*z, G)
        n //= 2
    return F(z, G)


U, V, N, W, P = 2**256, 2**160, 113, 2**28, 2**48
d = 432420386565659656852420866394968145599
q, fp = U-d, U-2**32-977
target = F(1, 2**21)
lo = 151203538770073 + 4996038292570724
hi = 151203538770073 + 7755840537400248
assert lo == 5147241831340797 and hi == 7907044076170321
print("Q", lo, hi, "P", P, "threshold", show(target))


def L(v):
    return (1 << (8*v-1))-1 if v else 0


def nbytes(v, t):
    return max(0, min(t, L(v))-L(v-1))


def M(D, t):
    return sum(nbytes(a,t)*nbytes(b,q-1) for a in range(1,34)
               for b in range(1,34) if a+b <= D-7)


def e(D):
    return F(4*L(D-40),q) + F(256*(16*M(D,q-1)+48*M(D,fp-q-1)),q*q)


Ds = [56]+[59]*7
width = [L(D-28)-L(D-29) for D in Ds]
assert all(w == L(D-28)-2**(8*(D-28)-9)+1 for D,w in zip(Ds,width))
A0 = prod(4*w for w in width)
p = F(A0*(q+511*d), U**9)
p1 = F(A0*(U+1022*d), U**9)
h0 = F(A0*(q-16), U**9)
rho52 = U >> 52
hc = F((q-16*rho52)*prod(4*(w-2*rho52) for w in width), U**9)
H = ((q-1)//2-2*L(31))//N
mcell = H-2*L(31)-1
assert 0 < mcell and L(31) + 1 + (N-1)*H + mcell-1 < 2**255
assert nbytes(32, q-1) and 7+21+32 == 60
E = [e(D) for D in Ds]
pi = [F(4*w,q) for w in width]
estar = 0
for mask in range(1,256):
    hits = [i for i in range(8) if (mask >> i) & 1]
    others = prod(pi[i] for i in range(8) if i not in hits)
    estar += min([E[i]*others for i in hits] +
                 [E[i]*E[j] for i,j in combinations(hits,2) if j-i >= 2])
estar *= F(2*q,U)**9
print("p,p1,h0,hc,e*", *(show(x) for x in [p,p1,h0,hc,estar]))


def buckets(b):
    rho = U >> b
    cnt = val = 0
    for a in range(N):
        l = L(31)+1+a*H
        r = l+mcell
        i, j = l//rho, (r-1)//rho
        cnt += j-i+1
        k = 2*width[0]
        val += (min(k,mcell) if i == j else
                min(k,(i+1)*rho-l)+min(k,r-j*rho)+(j-i-1)*min(k,rho))
    return F(val,N*mcell), F(cnt,mcell)


c = F(638174,10**6)
aa, bb = F(1256430,10**6*W), F(1256433,10**6*W)
assert power(1-aa,W,False)*(1+(2*W-1)*aa) > 1-aa
assert power(1-bb,W,True)*(1+(2*W-1)*bb) < 1-bb
assert (1-power(1-bb,W,False))**2 < c*c*aa*W
for b in [0, 26, 27, 28, 52]:
    print("b,f,gamma", b, *(show(z) for z in buckets(b)))
assert all(buckets(b)[0] <= buckets(b+1)[0] and
           buckets(b)[1] <= buckets(b+1)[1] for b in range(52))


def blocks(n):
    return ceildiv(n+9,64)


ecdsa = 120//8
full = 21*113+107+51+8*ecdsa+35
assert full == 2686
body = [full]+[2+(8-j)*ecdsa+35 for j in range(1,9)]
sizes = [s+(1 if s < 253 else 3) for s in body]
assert len(set(sizes)) == 9
ns = [156+s for s in sizes]
ks = [blocks(n) for n in ns]
u = [(n-40)//64 for n in ns]
v = [(n-8)//64 for n in ns]
r = [k-i for k,i in zip(ks,v)]
print("j,script,with_len,n,mod64,k,u,v,r")
for row in zip(range(9),body,sizes,ns,[n%64 for n in ns],ks,u,v,r):
    print(*row)
assert all(1 <= blocks(n)-(n-8)//64 <= 2 for n in range(64,128))
assert all((blocks(n)-(n-8)//64 == 1) == (8 <= n%64 <= 55)
           for n in range(64,128))
assert all(0 <= (n-8)//64-(n-40)//64 <= 1 for n in range(64,128))
print("whole,share_first,window_once,per_slot,total",
      sum(ks)+9, sum(ks)+9-8, sum(v)-8, sum(r)+9, sum(v)-8+W*(sum(r)+9))
print("header", list(accumulate([4,32,32,36,8,4,32,4])))
print("root first length bytes", [253 if s>=253 else s for s in body])
print("static prefixes",sum(u)-8, "per output",sum(v)-sum(u))
print("actual prefix cost",4+sum(u)-8+(2+sum(v)-sum(u))*2**38)
print("salt output padding examples, extra anchor=0",
      [(s, s+43, blocks(s+43)+1,53-s) for s in (31,32,34,43)])
print("prevouts,sequence,output43,outer,opening", [blocks(n) for n in (36,4,43,32,60)])
assert blocks(10003+156) <= 160


def cost(work, A):
    return A*sum(i+1 for i in work[:2])+sum(i+1 for i in work[2:])


raw_step = cost([1]*9,583)
cold = cost(ks,583)
shared = cold - 583 - 7
warm = cost(r,583)
Traw = (P-2-4*2**32)//raw_step-3349*51
coldP = 2+4*2**32+(Traw+3349*51)*cold
print("raw,cold,shared,warm",raw_step,cold,shared,warm)
print("ratios cold/warm,shared/warm",show(F(cold,warm)),show(F(shared,warm)))
print("raw steps,coldP,coldP/P",Traw,coldP,show(F(coldP,P)))
print("clean XOR inner", [2*k-1 for k in ks])
assert ks == [45,5,5,5,5,4,4,4,4] and r == [1,1,1,1,2,1,1,1,2]
assert 57+5 == sum(v)-8 and sum(v)-sum(u)==5
assert 9*(max(ks)+1)*2+40 < 2000


tol = F(1,2**16)
moment = 2**80
zmin = min(estar,p,p1)
assert F(200*moment,U) < zmin*tol/4
assert 2**20 + (2**49)*520 + 2000 < moment*tol/4
assert (9*256+113+20)*256 < 2**20
S = 2**20
initbad = F(comb(2*N+1,2),U)
print("initbad, moment exponent allowance",show(initbad),moment*tol/4)
naive = root(2-F(4,U-2),False)-2*root(F(2,U))-F(4,2**128)
assert naive > F(14,10)
print("naive two-level operator error lower", show(naive,False))
assert 2*520*2**49 < moment*tol/4


def upper(b, budget=P, h=h0, verbose=False):
    t = budget+S
    assert t < 2**49
    f, gamma = buckets(b)
    badamp = 16*t*root(F(2*(t+2*N+2),U))
    delta = badamp + (4*t+2)*t*root(F(2,U))
    tail = 2*t*root(gamma+F(N*(t+1),U))
    ord_err = 8*9*t*t*W*p*root(F(2,U))
    exc_err = 8*9*256*t*t*root(F(2,U))
    typ = F(1,2**400)
    ordinary = t*(1+tol)*(p+c*root(p/h*W*p*p1*f))+ord_err+typ
    exc = (t*root(6*(1+tol)*estar)+exc_err+typ)**2
    ans = (root(ordinary+exc)+tail+delta)**2 + initbad + badamp**2
    if b == 27 and budget == P:
        assert delta < F("1.318e-9") and exc < F("6.487e-11")
    if verbose:
        print("upper",b,budget, "ordinary,exception,total",
              show(ordinary),show(exc),show(ans))
        print("delta,tail,ord_err,exc_err", *(show(x) for x in [delta,tail,ord_err,exc_err]))
    return ans


for b in (0,26,27,28,52):
    upper(b,verbose=True)
assert upper(27) < target < upper(28)
assert upper(27) < F('4.16573e-7') and upper(52) < F('2.35973e-6')
assert upper(28) < F('5.89000e-7') and estar < F('8.28760e-42')
assert upper(27,h=hc,verbose=True) < F('4.16574e-7') < target
assert upper(27, (114*P)//100) < F('4.74923e-7') < target
print("at 1.14P", show(upper(27,114*P//100)))
print("whole-message tail 27",show((root(P*(p+c*root(p/h0*W*p*p1*buckets(27)[0])))+
                   2*P*root(buckets(27)[1]))**2+6*P*P*estar))


def geom(x):
    return (1-power(1-x,W,True))/x


def walk(bits, budget, costs, *, original=False):
    rho = U >> bits
    if bits == 52:
        a = 4*(width[0]-2*rho)
        signed = [4*(w-2*rho) for w in width]
        hm = F((q-16*rho-9*d)*prod(signed),U**9)
        usable = hm
        A, delta = 583, F(1,100000)
    else:
        assert bits == 27
        assert 2*rho+2*L(28) < 2*L(31)
        a = 2*(rho+2*L(28))
        tailwidth = prod(4*(w-2*rho) for w in width[1:])
        hm = F(q*a*tailwidth,U**9)
        usable = F((q-16)*4*width[0]*tailwidth,U**9)
        A, delta = 101, F(1,400000)
    assert 0 < usable <= hm
    q1 = F(N*q*a,U**2)
    step = cost(costs,A)
    L0 = 3350
    pre_mult = 51
    pool_outputs = 2**38
    D = pool_outputs*2**32
    pre = 4+9*160+11*pool_outputs
    if original:
        D, pre, delta = 2**126, 2+4*2**32, F(2,10**11)
    T = (budget-pre)//step - (L0-1)*pre_mult
    if budget == P and costs == r and not original:
        assert (step,T) == {27:(420,662979161898),52:(2348,118590680875)}[bits]
    assert T>0 and pre+(T+(L0-1)*pre_mult)*step <= budget
    xm, xp = (1-delta)*q1, (1+delta)*q1
    zm = A*root(xm,False)
    zp = A*root(xp/(1-xp))
    assert 0 < zm < zp < F(3,2)
    am = (zm-zm**3/6)*root((1-delta)*lo*hm/xp,False)
    ap = (zp-zp**3/6+zp**5/120)*root((1+delta)*hi*hm/xm)
    assert F(11,7*pre_mult) < am < ap < F(54,1000)
    assert F(11,7)**2 < F(16,10)**2*(1-((1+2*delta)*F(11,7*pre_mult))**2)
    dw = F(44,7*(L0+1))**2/2*root(F(L0+2,3*(L0+1)))
    speed = 1-dw*root(2/(1-ap**2))
    base = root(2)*L0+F(3,2)+ap**2/(1-ap**2)
    nmin = speed*am*T-base
    assert nmin > 0
    pairs = 1-F(T+L0-1,2)*(F(1,lo)+1/((1-delta)*D*lo*hm))
    eta = (1/q1+1/(lo*hm))/(delta**2*D)
    assert 0 < pairs < 1 and 0 < eta < 1
    err = root(F(L0,2))*F(32,10)*delta*root((T+L0)*W*p)
    bounds = []
    for k in (lo,hi):
        y = geom(k*p)*root(F(k,lo),False)*h0*nmin*pairs*usable/hm
        assert root(y,False) > err
        bounds.append((1-eta)*(root(y,False)-err)**2)
    if not original:
        nodes = 2*N+pre+27*D+2
        loss = F(comb(nodes,2),U)+F(comb(N,2),V)+F(8,2**224)
        assert loss < F(1,2**98)
        assert loss+F(comb(nodes,2),U) < F(1,2**97)
        badamp = 16*(budget+S)*root(F(2*(budget+S+2*N+2),U))
        # At most 9*(45+1) slots on the selected paths, including outer calls.
        lossamp = badamp + 2000*root(F(2,U))
        assert lossamp < F(1,2**43)
        assert min(bounds)>loss and root(min(bounds)-loss,False)>lossamp
        value = (root(min(bounds)-loss,False)-lossamp)**2
    else:
        value = (1-F(comb(N,2),V)-F(comb(N,2),U))*(1-F(2*comb(2**32,2),U))*(1-F(1,U**9))**2*min(bounds)
    print("walk",bits,budget,"pre,step,T",pre,step,T,"D",D)
    print("q1,hm,usable/hm,eta,pairs",show(q1),show(hm),show(usable/hm,False),show(eta),show(pairs,False))
    print("phi+,alpha-,alpha+,nmin,err",show(zp),show(am,False),show(ap),show(nmin,False),show(err))
    print("endpoints,lower",*(show(x,False) for x in bounds),show(value,False))
    return value


raw = walk(52,P,[1]*9,original=True)
lb = walk(52,P,r)
assert lb > F('5.49493e-7') > target and raw > F('5.74108e-7')
assert walk(27,P,r)>F('9.27886e-8')
assert walk(27,6*P,r)>F('5.55665e-7')>target
assert walk(27,coldP,r)>F('1.18105e-6')>target
assert (raw_step,cold,warm,coldP)==(2346,30354,2348,3641692356884592)
print("upper_comp52/lower_raw52",show(upper(52)/raw))
assert upper(52)/raw < F('4.111')
print("PASS")
