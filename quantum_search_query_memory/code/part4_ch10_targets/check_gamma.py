"""Finite quotient optimizations and a walk on eight values."""
from math import sqrt, pi, cos
import os
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import numpy as np
from scipy.optimize import minimize, linprog, OptimizeWarning
import warnings
import mpmath as mp


def signs(h, values):
    return np.array([(-1)**((h & x).bit_count()) for x in values])


def codimension(k):
    n = 2**k
    masks = np.array([signs(h, range(n)) < 0 for h in range(1, n)], float)
    def slack(x):
        return np.r_[1-x@x, .25-masks@(x*x)]
    res = minimize(lambda x: -x.sum()/sqrt(n), np.full(n, .5/sqrt(n)),
                   jac=lambda x: -np.ones(n)/sqrt(n),
                   method='SLSQP', constraints=dict(type='ineq', fun=slack,
                   jac=lambda x: -2*np.vstack([x,masks*x])),
                   options=dict(ftol=1e-13, maxiter=500))
    assert res.success and min(slack(res.x)) > -1e-10
    return -res.fun


def one_bit(alpha):
    # Outer approximation by singular vector cuts. Check the final norm.
    q = (1+alpha)/2
    a = np.sqrt([q, 1-q])
    b = np.ones(2)/sqrt(2)
    linear = np.column_stack([np.kron(np.eye(2),b),-a])
    cuts = [np.zeros(5)]
    for _ in range(150):
        # Pass a single-thread limit through SciPy to HiGHS.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads.*", OptimizeWarning)
            res = linprog([0,0,0,0,-1],A_ub=cuts,b_ub=np.ones(len(cuts)),
                      A_eq=linear,b_eq=np.zeros(2),
                      bounds=[(-1,1),(-.5,.5),(-.5,.5),(-1,1),(0,1)],
                      options=dict(threads=1, primal_feasibility_tolerance=1e-10,
                                   dual_feasibility_tolerance=1e-10))
        assert res.success, res.message
        X = res.x[:4].reshape(2,2)
        U,s,V = np.linalg.svd(X)
        if s[0] <= 1+1e-9:
            break
        cuts.append(np.r_[np.outer(U[:,0],V[0]).ravel(),0])
    t = -res.fun
    assert np.linalg.norm(X@b-t*a) < 1e-9
    assert max(np.linalg.norm(X,2), 2*abs(X[1,0]), 2*abs(X[0,1])) < 1+1e-8
    assert abs(t-min(1,cos(pi/12)/sqrt(q))) < 1e-8
    return 1/t, 1/t**2


def small_dual():
    good, bad = [1,2,3], [0,4,5,6,7]
    a,b = np.ones(3)/sqrt(3), np.ones(5)/sqrt(5)
    v = np.array([.5,.25,.25,.25,.25])
    X = np.outer(a,v)
    U,V,Z = [],[],[]
    costs = []
    for h in range(1,8):
        sy,sx = signs(h,good),signs(h,bad)
        costs.append(np.linalg.norm((sy[:,None]-sx)*X,2))
        sign = 1 if h==4 else -1
        wt = (6 if h==4 else 1)/(8*sqrt(5))
        l,r = a*(sy==sign),v*(sx!=sign)
        U.append(sqrt(2*wt)*l/np.linalg.norm(l))
        V.append(sqrt(2*wt)*r/np.linalg.norm(r))
        Z.append(sign*np.r_[sy,sx])
    U,V,Z = map(np.array,(U,V,Z))
    H = a@X@b
    assert abs(max(costs)-1) < 1e-13
    assert np.allclose(U.T@V,np.outer(a,b),rtol=0,atol=1e-14)
    assert abs(np.sum(U**2)-2*H)+abs(np.sum(V**2)-2*H) < 1e-13
    print('F2^3 H, Gamma, miss energies', H,1/H,5*np.sum(V**2,axis=0))
    # Test a walk on the eight value classes with artificial hit mass f.
    # This checks the dynamics, not a sparse-limit claim at p = 3/8.
    for d in (0,1,2):
        u,v = U*sqrt(3), V*sqrt(5)
        if d:
            u = np.vstack([np.ones((2*d,3)),u])
            v = np.vstack([np.tile([[1.],[-1.]],(d,5)),v])
            r = np.eye(len(u))[0]
        else:
            r = v@np.linalg.lstsq(v,u[:,0],rcond=None)[0]
            r /= np.linalg.norm(r)
        def proj(C):
            return C@np.linalg.pinv(C)
        P = np.zeros((len(u),len(u)))
        if d:
            P[0,0] = 1
            for j in range(1,2*d-1,2):
                P[j:j+2,j:j+2] = .5
            P[2*d-1:,2*d-1:] = proj(u[2*d-1:])
        else:
            P = proj(np.column_stack([r,u]))
        f,steps = 1e-10,100
        xi = np.outer(r,np.sqrt(np.r_[np.full(3,f/3),np.full(5,(1-f)/5)]))
        state = np.column_stack([np.zeros_like(u),v])/sqrt(5*2*(H+d))
        for j in range(steps):
            z = np.vstack([state[:2*d].reshape(d,2,8)[:,::-1].reshape(2*d,8),
                           Z*state[2*d:]])
            state = 2*P@z-z-2*xi*np.sum(xi*z)
        val = np.linalg.norm(np.sum(u*state[:,:3],axis=0)/np.linalg.norm(u,axis=0))
        ratio = val/(steps*sqrt(f))
        assert abs(ratio-1/(H+d)) < 1e-5
        print('walk d, measured, limit',d,ratio,1/(H+d))


if __name__ == '__main__':
    mp.mp.dps = 60
    for k,exact in enumerate([8-4*mp.sqrt(3),28-12*mp.sqrt(5),mp.mpf(32)/25],1):
        a = mp.mpf(2)**(-k)
        c = mp.sqrt(2)/(1-a+mp.sqrt(a*(1+a)))
        assert abs(c*c-exact) < mp.mpf('1e-55')
        radial = codimension(k)
        assert abs(radial-1/float(c)) < 1e-9
        print('k, list, search, numeric search',k,mp.nstr(c,18),mp.nstr(exact,18),1/radial**2)
    for alpha in [0,.5,.86,sqrt(3)/2,.87,.9,.99,1]:
        print('alpha, list, search',alpha,*one_bit(alpha))
    print('g=2, one fixed bit',1/(1+codimension(1)))
    print('alpha=.86 two-bit lower bound',.93/codimension(2))
    small_dual()
