"""Interval certificate for the nine-coordinate record bound and the subset SDP."""
from prefix_tradeoff import exceptional, H_STEP, M_CELL
if not __debug__:
    raise RuntimeError("Run without -O. The numerical certificate uses assertions.")
from collections import defaultdict
from math import comb, perm, prod, factorial
from itertools import permutations
from fractions import Fraction as F
from mpmath import iv, mp

iv.dps = 60
mp.dps = 30
D, sq, sin, exp = iv.mpf, iv.sqrt, iv.sin, iv.exp
N = 113
U, P, W = 2**256, 2**48, 2**28
d = 432420386565659656852420866394968145599
q = U - d
lo = 151203538770073 + 4996038292570724
hi = 151203538770073 + 7755840537400248
assert lo == 5147241831340797 and hi == 7907044076170321
width = [255*2**215] + [255*2**239]*7
mass = prod(4*b for b in width)
p = D(mass*(q+511*d))/U**9
h = D(mass*(q-16))/U**9
t0 = D(mass)/q**8
delta = 9216*P/sq(U)+D(4+64*(4*P)**4)/U+32*P*sq(D(99*P+36)/U)
exact = 6*P**2*exceptional((56,)+(59,)*7, tuple(width))
exc = D(exact.numerator)/exact.denominator
assert exc < D("3.9396663988e-12")
assert delta < D("5.3068178906e-15")
dh = abs(F(H_STEP,q)-F(127,256*N))
dm = abs(F(M_CELL,q)-F(14,256*N))
assert max(dh,dm) < F(1,10**34)
dist = N*dh+dm/2+F(1,q)
low_err = 2*iv.pi*2**17*exp(1)*dist.numerator/dist.denominator
high_err = 2*iv.pi*2**33*D("1.5")*exp(D("1.5"))/q
assert low_err < D("1e-26") and high_err < D("1e-12")
assert F(M_CELL,q) > F("0.00048")
assert iv.pi*(M_CELL-1)/q < D(".001522")
assert 3*exp(-D(N)/8) < D(3)/1250000
ell = hi*p*511*d/q
lift = P*W*p*(ell+sq(2*ell))
assert lift < D("9.4216927056e-24")

def show(name,x):
    print(name,mp.nstr(mp.mpf(x.a),19),mp.nstr(mp.mpf(x.b),19))

def g(x):
    return (1-exp(W*iv.log(1-x)))/x

def counts():
    hist = [0]*113
    for r in range(112):
        for a in range(111):
            for b in range(104):
                y = r-a+b-2
                if 0 <= y < 113:
                    hist[r+(r>=y)] += 1
    assert max(hist) == 8892 and sum(hist) == 880885
    B = sum(0 <= abs(j-i-1)-3 < N-3 for i in range(N-4) for j in range(N-8))
    C = sum(0 <= abs(j-i-1)-4 < N-5 for i in range(N-6) for j in range(N-7))
    free = N-10
    assert (B,C,free) == (10926,10611,103)
    assert sum(hist)*B*C*free == 10518987769612830
    return max(hist)*B*C*free

cap = counts()
assert cap == 106182803938536 and lo//cap == 48
print("count",lo,hi,"max first label count",cap)
show("exceptional",exc)
show("low MGF error",low_err)
show("high MGF error",high_err)
c_lower = 1/(4+14*sq(D(4*N*q*width[0])/U**2/(1-hi*p)))
show("C lower",c_lower)
assert c_lower > D(".24979983663")
assert F(2,15)*F(100,314)**2+F(1,2*(2**20-1)) < F(14,1000)
assert F(q,2*2**33*width[0]) < F(503,1000)
assert 2*2**33*(2+4*F(22,7)*2**33)*2*F(d,U) < F(1,10**15)
left,right = D("1.256430")/W,D("1.256433")/W
def peak_sign(x):
    return (1+(2*W-1)*x)*exp((W-1)*iv.log(1-x))-1
assert peak_sign(left)>0 and peak_sign(right)<0
assert g(right)*right/sq(left)<D(".638174")*sq(W)

# Lower endpoints for absolute sines, interval width 2/G.
G = 10**12
def up(a,b):
    return (a+b-1)//b

def sine_table(n):
    S = 10**32
    x = F(31415926535897932384626433832795,10**31*n)
    a = int(S*sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(6)))
    b = int(S*sum((-1)**j*x**(2*j)/factorial(2*j) for j in range(6)))
    s,c = 0,S
    tab = []
    assert 20000 <= n <= 2**19 and n%2 == 0
    # The approximate rotation is a contraction. Bound its accumulated
    # coefficient and integer rounding errors against the exact rotation.
    assert a*a+b*b <= S*S
    err = n//2*(sq((D(a)/S-sin(iv.pi/n))**2+(D(b)/S-iv.cos(iv.pi/n))**2)+sq(2)/S)
    assert err < D("1e-24")
    for i in range(n//2+1):
        # Certify both ends even when a sample is near a grid boundary.
        bot = max(0,s*G//S-1)
        if (bot+2)*S-s*G < S*G//10**24:
            assert i == n//2 and bot+2 >= G
        tab.append(bot)
        s,c = (s*b+c*a)//S,(c*b-s*a)//S
    assert tab[-1]+2 >= G
    return tab+tab[-2:0:-1]

K = 2**17
dy = sine_table(2*K)
def cosup(k,l):
    # |cos(pi k/2^l)|
    return min(G,dy[((k<<(18-l))+K)%(2*K)]+2)

def wal(k):
    a = 2*G
    for l in range(17):
        a = up(a*(G+cosup(k,l)),2*G)
    return min(G,a)

# Eight transfer steps on a grid of mesh 1/1024.
def transfer(i,j):
    if j == 8:
        return G
    return up((G+cosup(i,10+j))*(transfer(i,j+1)+transfer(i+2**(10+j),j+1)),2*G)

vmax = max(transfer(i,0) for i in range(1025))
assert 1000*vmax < 54322*G
assert vmax*7*2048+256*22*G < 55*G*7*2048
reson = [227,228,455,456,457,683,684,911,1139,1367]
sums = [0]*8192
for k in reson:
    z = [2*G]
    for j in range(13):
        c = cosup(k,j)
        # A common Walsh bit string for all resonances.
        if ((k*2+2**j)%(4*2**j)) > 2*2**j:
            c = -max(c-2,0)
        z = [up(a*(G+c),2*G) for a in z]+[up(a*min(2*G,G-c+2),2*G) for a in z]
    sums = [a+b for a,b in zip(sums,z)]
assert max(sums)*1000 < 212*G
print("resonant mass upper",max(sums),"/",G)
# A later nonzero bit further reduces the resonant mass.
assert F(212,1000)*F(22*max(reson),7*16384)**2 < F(15,1000)

def bessel(s,j):
    return sum((s/2)**(2*i+j)/(factorial(i)*factorial(i+j)) for i in range(16))

def fixed(x):
    return up(x.numerator*G,x.denominator)

def low_bins():
    # Cosine moments of the mixture of continuous cells.
    M = 256*N
    tab = sine_table(M)
    def cell(k):
        a = tab[(k*127)%M]
        b = tab[(k*127*2*N)%M]+2
        c = tab[(k*14)%M]+2
        # Use one at a removable singularity.
        f = min(G,up(G*b,2*N*a)) if a else G
        return min(G,up(f*c*M*10**10,G*31415926535*k*14))
    coeff = [fixed(bessel(F(1),j)) for j in range(11)]
    assert 2*F(4,3)*F(1,2)**11/factorial(11)*F(24,23) < F(1,10**10)
    assert 2*F(3,4)**32/factorial(16)**2 < F(1,10**27)
    buckets = defaultdict(int)
    for k in range(1,K+1):
        if k in reson:
            continue
        m = coeff[0]+up(2*sum(coeff[j]*cell(k*j) for j in range(1,11)),G)+200
        buckets[up(m,10**8)] += wal(k)
    return buckets

bins = low_bins()
print("mgf bins",len(bins))
# Spectral excess and wide-edge variance excess.
def spectral():
    quad,lin,wide4,wide2 = [D(0) for _ in range(4)]
    threshold = D("2.5")
    r0 = D(".60")
    for k in range(1,208):
        x = iv.pi*127*k/(256*N)
        er = D(".000761")*k+D("1e-10")
        mean = sin(2*N*x)/(2*N*sin(x))
        assert abs(mean-sum(iv.cos((2*a+1)*x) for a in range(N))/N) < D("1e-50")
        mu = abs(mean)+er
        twice = sin(4*N*x)/(2*N*sin(2*x))
        direct = sum(iv.cos((2*a+1)*2*x) for a in range(N))/N
        assert twice.a <= direct.b and direct.a <= twice.b
        assert abs(twice-direct) < D("1e-50")
        # The numerator vanishes at k = 64, 128, 192. Use the upper endpoint.
        if k % 64 == 0:
            assert twice.a <= 0 <= twice.b
        second = (1+max(D(0),twice.b))/2+er
        y = D("3.14159")*k/256
        r = min(D(1),(sin(y)/y+D(".004"))/D(".996"))
        B,groups,res = [D(1)],[D(0) for _ in range(4)],D(0)
        pmax = D(wal(k))/G
        for l in range(1,9):
            new = sum(((N*mu+1) if j==1 else N*second)*B[l-j]*comb(N-1,l-j)
                      for j in range(1,l+1))/(l*comb(N-1,l))
            B.append(max(new.b,(D(".04")*B[l-1]).b))
            assert (1+B[l]/B[l-1])**2 < D("3.2")*second
            term = (r**(l-1)*l*N*B[l-1]/(N-l))**2*second
            groups[(l&-l).bit_length()-1] += term
            if l == 1:
                w0,tau,L = r*mu,D(1),term*r**2
            else:
                w0,tau,L = r**(l-1)*B[l],D(".25"),term
                z = [r**(l-1)*sq(second)**j*mu**(l-j) for j in range(2,l+1)]
                res += sum(comb(l,j)*u for j,u in enumerate(z,2))*max(((l-j+1)*u).b for j,u in enumerate(z,2))
            b = sq(tau)*r0
            assert b>w0
            wide4 += pmax*D("3.4")*(L*(N-1)/(N*(N-8)))**2*b/(4*tau*(b-w0)**3)
        norm = min(sum(map(sq,groups))**2,16*sum(groups)/9)
        B2 = res*N**8/(perm(N,8)*6215)
        wide2 += pmax*B2/D(".75")
        dk = (1+r)*mu+2*sum(B[l]*r**(l-1) for l in range(2,9))
        b = (threshold-1-dk)*D(".245")
        a = threshold-1-dk-b
        assert a>0 and b>0
        quad += D("3.4")*(norm*(N-1)/(N*(N-8)))**2*27/(256*a**3)
        lin += B2/(2*b)
    return quad,lin,wide4,wide2

A,B,A2,B2 = spectral()
for name,val in zip(("Lambda quadratic","Lambda linear","wide quadratic","wide linear"),(A,B,A2,B2)):
    show(name,val)

assert A < D(".0036249960") and B < D(".0206348035")
assert A2 < D(".0021481013") and B2 < D(".0055513609")

def narrow(n,r,high):
    # Low and high frequency thresholds.
    e = exp(-r)
    le = sum(D(wt)/G*min(1-r*r,4*(e*i/10000)**n/n) for i,wt in bins.items())
    # Use s=3/2 and cell width at least 0.00048.
    m = bessel(F(3,2),0)
    base = (D(m.numerator)/m.denominator+D("1e-14"))*(1+1/(D(".00048")*K))+D("1e-12")
    he = 4*D(55)**4*4/(n*D("1.5"))*(exp(-high*D("1.5"))*base)**n
    # Two possible locations of the last nonzero Walsh bit.
    floor = max((r*r+D(".212")*(1-r*r)+D(".014")*(high**2-r*r)).b,
                (high*high+D(".015")*(1-high*high)).b)
    return floor,le,he

# Matrix costs and finite readout.
v = D(".625")
def Fcost(x):
    a = sq((1-2*v*v+v*v*x)/(1-2*v*v+2*v*v*x))
    return 1/(2+v+a)

def Fgram(l):
    return 1/(1+v+2*sq(1-v*v*(l-1)/4))

def Fold(l):
    return 1/(2+sq(l/(l-1)))

slope = D(".013")
cut = D("5.12")
assert F("5.12")*F(5,8)**2/2 == 1
assert Fgram(D("2.5")) < Fcost(D(".361"))
assert Fgram(cut) < Fold(cut) < Fcost(D(".361"))+slope*(cut-D("2.5"))
assert 1/(2*(cut-1)**2) < 4*slope
show("cost lambda=2.5",Fgram(D("2.5")))

# Uniform bounds for the progress increment and readout.
Lmax = 1+v+2*sq(1-v*v/4)
Lmin = 1+v+2*sq(1-(cut-1)*v*v/4)
assert Lmax < D("3.52484") and Lmin > 3
assert Lmin < 2+v+sq(1-v*v)
assert 1/Lmax > D(".25") and 1/(2+sq(2)) > D(".25")
assert (1+D(d)/q)*max(1/Lmin,D(1)/3) < 1/sq(8)
# Singleton constant and centered terms, pairs, larger sets, centered root.
norms = [1-1/D("3.52484"), sq((1+v)**2+(cut-1)*v**2/4)/(2+v),
         (1+v)/(2+v), sq(2)*v/(2+v), 1/(2+v), sq(2)/(2+v)]
# In the second family s <= 1/(1+sqrt(2)).
norms.extend([1-1/(2+sq(2)), 1/(1+sq(2)), D(1)/3])
assert max(norms) < D(".723")
bcol = D(99*P+36)/U
assert D(".723")+sq(hi*t0)+sq(2*(1-(D(q)/U)**D("4.5"))) < D(".724")
assert D(".724")+sq(bcol) < D(".73")

def loss(l):
    z = D(perm(113,8))/l-1
    fail = D(207*3)/1250000
    return A*z*z+B*z+D("6.5")*fail,A2*z*z+B2*z+fail

# For each piece take the largest listed n with n*cap <= left endpoint.
groups = [(40,".51",".693"),(43,".49",".672"),(45,".48",".655"),
          (47,".47",".64"),(48,".46",".63"),(49,".46",".625"),
          (50,".45",".62"),(51,".45",".615"),(52,".44",".61"),
          (53,".44",".60"),(54,".44",".595"),(55,".435",".59"),
          (56,".43",".59"),(58,".43",".58"),(60,".425",".58")]
bands = {}
for n,low,high in groups:
    vals = narrow(n,D(low),D(high))
    bands[n] = max(vals[0],D(".361").b)+vals[1]+vals[2]+D("1e-12")
    assert bands[n] > D(".361") and D(high)>D(".503") and D(low)<D(high)
    print("n",n,"floor, low, high, sum",*(mp.nstr(mp.mpf(a.b),10) for a in (*vals,bands[n])))

def coefficient(l):
    n = max(i for i in bands if i*cap<=l)
    lam,wide = loss(l)
    return Fcost(bands[n]+wide)+slope*lam

def upper(l,r,c):
    a,b = D("1.256430")/W,D("1.256433")/W
    x = h*r if h*r<a else h*l if h*l>b else None
    peak = D(".638174")*sq(W) if x is None else sq(x)*g(x)
    zeta = D(".0045")
    R = sq(t0/h)/(1-t0*r)
    eta = R*sq(h*r)
    assert eta < D(".0001")
    J = 1+eta**2+eta*D(".73")**2/zeta
    rate = R*(c*(1+D(d)/q)+zeta/2+zeta**2/2+eta/8)
    return P*p*peak*J*(rate+(1+eta*zeta)*delta/sq(l*h))+exc+lift

cuts = sorted({lo+(hi-lo)*i//1024 for i in range(1025)} |
              {n*cap for n in bands if lo<n*cap<hi})
results = []
for l,r in zip(cuts,cuts[1:]):
    c = coefficient(l)
    results.append((upper(l,r,c),l,r,c))
ub,l,r,c = max(results,key=lambda row: row[0].b)
print("intervals",len(results),"worst",l,r)
show("Lambda excess here",loss(l)[0])
show("wide excess here",loss(l)[1])
show("cost here",c)
show("bias bound here",bands[l//cap]+loss(l)[1])
assert l//cap == 52 and bands[52]+loss(l)[1] < D(".440")
assert loss(l)[0] < D(".08410528") and loss(l)[1] < D(".03060654")
assert c < D(".29024927")
show("max cost",max(row[3].b for row in results))
sdp = max(row[3].b for row in results)/(1-hi*t0)*(D(U)/q)**D("5.5")
show("max SDP upper",sdp)
assert len(results) == 1034 and (l,r) == (5624277961550587,5626973080930304)
assert all(row[0].b < ub.a for row in results if row[1] != l)
assert max(row[3].b for row in results) < D(".290751318")
assert sdp < D(".29075132") < D(".290752")
assert ub < D("6.9547919e-7")
assert F("6.9547919")/F("5.7706381") < F("1.20521")
show("coverage upper",ub)

# Enumerate all 3! 8! arrangements of the reference group.
x0 = (36,9,27,6,18,49,38,89,30,63,3)
y0 = (36,9,27,7,23,51,38,89,30,54,3)
assert sorted(range(11),key=x0.__getitem__)==sorted(range(11),key=y0.__getitem__)
assert (y0[0],y0[3],y0[5]) == (y0[1]-y0[2]+y0[9],y0[8]-y0[4],y0[7]-y0[6])
def join(x):
    a = [b-sum(c<b for c in x[:i]) for i,b in enumerate(x)]
    return (a[0]==a[1]-a[2]+a[9]-2 and a[3]==abs(a[8]-a[4]-1)-3
            and a[5]==abs(a[7]-a[6]-1)-4)
sol = []
for a,d0,f in permutations((36,6,49)):
    for b,c,e,g0,h0,i,j,k in permutations((9,27,18,38,89,30,63,3)):
        x = (a,b,c,d0,e,f,g0,h0,i,j,k)
        if join(x):
            sol.append(x)
assert sol == [x0]
print("reference arrangements",sol)
print("PASS")
