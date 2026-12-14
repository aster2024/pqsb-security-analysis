"""Level 80. Evaluate the squared-sine packet and the prefix and budget tables."""
from fractions import Fraction as F
from math import comb, prod
from mpmath import iv, mp
import prefix_tradeoff as base

if not __debug__:
    raise RuntimeError("Run without -O. The numerical certificate uses assertions.")
iv.dps = 60
mp.dps = 40
D, sine, root = iv.mpf, iv.sin, iv.sqrt
U, q, d, N = base.U, base.Q_ORD, base.D_GAP, base.N_ROOTS
P, W, pool = 2**48, 2**28, 2**126
lo = 151203538770073 + 4996038292570724
hi = 151203538770073 + 7755840537400248
L, tol = 3350, D("2e-11")
pre = 2+4*2**32
width = base.level_params(80)["omegas"]
mass = prod(4*w for w in width)
p, h = D(mass*(q+511*d))/U**9, D(mass*(q-16))/U**9
target = D(1)/2**21
theta = 2*iv.pi/(L+1)
wave = theta**2/2*root(D(L+2)/(3*(L+1)))
assert (1-iv.cos(theta))*root(D(L)/(3*(L+1))) < wave


def angle(x):
    return iv.atan2(root(x),root(1-x))


def window(x):
    return (1-iv.exp(W*iv.log(1-x)))/x


def down(x, places=7):
    """Return a certified decimal lower endpoint in units of 1e-7."""
    scale = 10**(7+places)
    n = int(mp.mpf((x*scale).a))
    assert n < x*scale < n+1
    return f"{n//10**places}.{n%10**places:0{places}d}"


def walk(b, symmetric, budget=P, report=False):
    rho = 2**(256-b)
    shrink = 2*rho if symmetric else rho-1
    if width[0] <= shrink or q <= 16*rho+9*d:
        return None
    hc = D((q-16*rho-9*d)*prod(4*(w-shrink) for w in width))/U**9
    first = F(4*q*N*(width[0]-shrink), U**2)
    q1 = D(first.numerator)/first.denominator
    assert 0 < hi*hc < q1
    # The floating-point search only proposes an odd integer.
    A = base.find_optimal_odd_A(first)
    assert A > 0 and A % 2 and A*angle((1+tol)*q1) < D("1.5")
    m = 4*A+14

    def alpha(count, e):
        return sine(A*angle((1+e)*q1))*root((1+e)*count*hc/((1-e)*q1))

    amin, amax = alpha(lo,-tol), alpha(hi,tol)
    assert 0 < amin < amax < D(".054")
    a = 51
    while not a*alpha(lo,0) > D(11)/7:
        a += 2
    u = sine(iv.pi/(2*a))
    sens = a*u/root(1-((1+2*tol)*u)**2)
    assert u < alpha(lo,0) and sens < D("1.6")
    assert 1-(D("3.2")*tol)**2 > 1-D(2)/L
    prep = (L-1)*m*a
    T = (budget-pre-prep)//m
    assert T > 0 and pre+prep+m*T <= budget < pre+prep+m*(T+1)
    loss = root(2/(1-amax**2))*wave
    length = (1-loss)*amin*T-root(2)*L-D("1.5")-amax**2/(1-amax**2)
    moment = (L+amax*T+1)/root(1-amax**2)+amax**2/(1-amax**2)**D("1.5")
    assert moment**2 < D(".1")*T*length
    pair = 1-D(".05")*T*(1+1/((1-tol)*pool*hc))/lo
    cheb = (1/q1+1/(lo*hc))/(pool*tol**2)
    assert pair > 0 and cheb < D(".1")
    good = (1-comb(N,2)*(D(1)/U+D(1)/2**160))*(1-D(2*comb(2**32,2))/U)*(1-cheb)
    err = root(D(L)/2*(T+L)*W*p)*D("3.2")*tol
    switch = D(128*(budget+N+24*W+85)**3)/U

    def match(count, density):
        net = root(window(count*p)*root(D(count)/lo)*density*length*pair)-err
        assert net > 0
        return good*net**2

    full = [match(j,h) for j in (lo,hi)]
    cov = [x*(1-D(1)/U**9)**2 for x in full]
    win = [match(j,hc)-switch for j in (lo,hi)]
    if report:
        assert (A,a,prep,T) == (583,51,400694454,119973314640)
        assert amin > iv.pi/102 and loss < D("1.438e-6")
        assert sens < D("1.572") and root(D(L)/2)*D("3.2")*tol < D("2.62e-9")
        assert err < D("1.331e-11")
        assert length > 4479704499 and 1-pair < D("1.166e-6")
        assert [down(x) for x in cov] == ["5.8282736","5.7411563"]
        assert [down(x-switch) for x in full] == ["5.8282736","5.7411563"]
        assert [down(x) for x in win] == ["5.8282513","5.7411343"]
        assert min(full)-switch > D("5.7411563e-7")
        assert min(win) > D("1.2039")*target
        for name,x in (("sensitivity",sens),("speed loss",loss),("mean",length),
                       ("second moment ratio",moment**2/(T*length)),("pair loss",1-pair),
                       ("Chebyshev",cheb),("amplitude loss",err),("device",min(full)-switch),
                       ("win margin percent",100*(min(win)/target-1))):
            print(name, mp.nstr(mp.mpf(x.a),20),mp.nstr(mp.mpf(x.b),20))
    assert cov[1] < cov[0] and win[1] < win[0]
    return cov[1],win[1],T,A,a


def check_private():
    rho = 2**204
    hc = F((q-16*rho)*prod(4*(w-2*rho) for w in width),U**9)
    par = base.level_params(80)
    public = base.upper_bounds_for_b(80,27)["ub_drift_tail"]
    private = base.upper_bounds_for_b(80,27,h_min=hc)["ub_drift_tail"]
    assert base.upper_bounds_for_b(80,52)["gamma"] < F(1,2**197)
    win,_ = base.raw_win_certificate(private,par["p_up"]+par["exc"],W,F(1,2**197),P)
    assert public < F("4.1650357e-7") and private < F("4.1650437e-7")
    assert win < F("4.1947803e-7")
    print("27 bits", float(public), float(private), float(win))


def tables():
    check_private()
    for b in range(53):
        row = []
        for sym in (True,False):
            result = walk(b,sym,report=(sym and b==52))
            if result is None:
                assert b < 34+sym
                row.extend(["--","--"])
                continue
            cov,win,T,A,a = result
            assert b >= 34+sym
            assert (cov > target if b >= 35+sym else cov < target)
            assert (win > target if b >= 37+sym else win < target)
            row.extend([down(cov),down(win)])
            print("symmetric" if sym else "one-sided", b,A,a,T,down(cov,13),down(win,13))
        if b in (34,35,36,37,38,40,52):
            assert base.upper_bounds_for_b(80,b)["ub_drift_tail"] > F("6.95480e-7")
            print(" & ".join("--" if x=="--" else "$"+x+"$" for x in [str(b),"6.95480",*row])+r"\\")
    for i,metric in enumerate(("coverage","win")):
        left,right = 2**47,P
        assert walk(52,True,left)[i] < target < walk(52,True,right)[i]
        while right-left > 1:
            mid = (left+right)//2
            val = walk(52,True,mid)[i]
            if val < target:
                left = mid
            else:
                assert val > target
                right = mid
        prev = walk(52,True,left)[i]
        current = walk(52,True,right)
        assert prev < target < current[i]
        assert right == pre+2346*((L-1)*51+current[2])
        assert (right,current[2]) == ((233784681837570,99644970705),
                                      (233785577089938,99645352313))[i]
        print(metric, right, current[2], down(prev,16), down(current[i],16))
    print("PASS")


if __name__ == "__main__":
    tables()
