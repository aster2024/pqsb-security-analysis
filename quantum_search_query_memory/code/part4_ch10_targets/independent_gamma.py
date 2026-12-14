"""Quotient SDP by a log barrier, and explicit walk matrices."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
from math import sqrt, sin, cos, pi, acos, tan
import numpy as np
from scipy.linalg import null_space, block_diag, hadamard
from scipy.optimize import nnls
import mpmath as mp


def radial(a, b, row_sign, col_sign, d):
    """Eliminate the equalities and solve I + sum x_i F_i >= 0.
    Recover a dual estimate from the barrier Newton step.
    """
    a, b = np.asarray(a), np.asarray(b)
    r, n = len(a), len(b)
    if d == 0:
        basis = null_space(b[None, :])
        def unpack(x):
            return x[:-1].reshape(r, n-1) @ basis.T + x[-1]*np.outer(a, b)
        nv = r*(n-1)+1
    else:
        def unpack(x):
            return x[:-1].reshape(r, n)
        nv = r*n+1
    def pencil(x):
        J = unpack(x)
        blocks = [J]
        for u, v in zip(row_sign, col_sign):
            for sign in (-1, 1):
                part = J[np.ix_(u == sign, v != sign)]
                if part.size:
                    blocks.append(2*part)
        if d:
            blocks.append(((x[-1]*a-J@b)/d)[:, None])
        def symmetric(B):
            p, q = B.shape
            return np.block([[np.zeros((p,p)), B], [B.T, np.zeros((q,q))]])
        return block_diag(*map(symmetric, blocks))
    I = np.eye(nv)
    A = np.stack([pencil(v) for v in I])
    E = np.eye(A.shape[1])
    x = np.zeros(nv)
    # Cholesky whitening gives the gradient and the Gram Hessian.
    for mu in 10.**np.arange(-1., -12., -1):
        for _ in range(80):
            L = np.linalg.cholesky(E + (x @ A.reshape(nv,-1)).reshape(E.shape))
            W = np.linalg.inv(L)
            R = W @ A @ W.T
            flat = R.reshape(nv,-1)
            Q, T = np.linalg.qr(flat.T, mode='reduced')
            rhs = np.linalg.solve(T.T,I[-1])/mu + Q.T@E.ravel()
            dx = np.linalg.solve(T, rhs)
            change = (Q @ rhs).reshape(E.shape)
            lam = np.linalg.eigvalsh(change)
            if max(abs(lam)) < 2.e-4:
                dual = mu*W.T @ (E-change) @ W
                break
            step = min(1., -.95/lam[0]) if lam[0] < 0 else 1.
            while step*dx[-1]+mu*np.log1p(step*lam).sum() < .01*step*mu*(rhs@rhs):
                step *= .5
                assert step > 1e-13
            x += step*dx
        else:
            raise ArithmeticError("Newton iteration")
    # For feasible coordinates ||x|| <= sqrt(r+(d+1)^2).
    # Correct small negative eigenvalues with I (all A_i are traceless).
    low = x[-1]/max(1.,-np.linalg.eigvalsh(pencil(x))[0])
    dual += E*max(0.,-np.linalg.eigvalsh(dual)[0])
    res = I[-1]+A.reshape(nv,-1)@dual.ravel()
    high = np.trace(dual)+np.linalg.norm(res)*sqrt(r+(d+1)**2)
    assert low > 0 and -1e-12 <= high-low < 2e-8, (low, high)
    return 1/high, 1/low


def quotient(q,d=0,expected=None):
    q = np.asarray(q)
    H = hadamard(len(q))
    use = q > 0
    lo, hi = radial(np.sqrt(q[use]), H[0]/sqrt(len(q)), H[1:,use], H[1:], d)
    print("quotient",q.tolist(),"d",d,"C",format(lo,'.12f'),format(hi,'.12f'))
    if expected is not None:
        assert lo-1e-11 <= expected <= hi+1e-11, (expected,lo,hi)
    return lo,hi


def constants():
    mp.mp.dps = 75
    for k, c2 in enumerate([8-4*mp.sqrt(3),28-12*mp.sqrt(5),mp.mpf(32)/25],1):
        n = 2**k
        # Solve for the squared components from all tight constraints.
        F = mp.matrix([[int(i==0 or (i&j).bit_count()%2) for j in range(n)]
                       for i in range(n)])
        x = mp.lu_solve(F,mp.matrix([1]+[mp.mpf(1)/4]*(n-1)))
        h = sum(mp.sqrt(t) for t in x)/mp.sqrt(n)
        assert abs(1/h**2-c2)<mp.mpf('1e-68')
        quotient([1]+[0]*(n-1),expected=float(mp.sqrt(c2)))
        if k == 1:
            h1 = h
            quotient([1,0],1,float(1/(1+h)))
        if k == 2:
            h2 = h
    print("g=2, threshold, 00 bound",*(mp.nstr(v,24) for v in
          [1/(1+h1),2*h1**2-1,mp.mpf('.93')/h2]))
    theta = pi/12
    for alpha in [0,.5,.86,sqrt(3)/2,.87,.9,.99,1]:
        q = (1+alpha)/2
        phi = acos(sqrt(q))
        for d in [0,1,3]:
            if phi >= theta:
                length = 1+d
            elif (d+cos(theta))*tan(phi) <= sin(theta):
                length = (d+cos(theta))/cos(phi)
            else:
                length = cos(theta-phi)+sqrt(d*d-sin(theta-phi)**2)
            quotient([q,1-q],d,1/length)
    lo,hi = quotient([.8649,.0651,.0651,.0049])
    assert lo > .93/float(h2)


def span(B):
    Q, sv, _ = np.linalg.svd(B, full_matrices=False)
    Q = Q[:,sv > 1.e-12]
    return Q @ Q.T


def eight(reverse=False):
    # Recover weights from the leading singular vectors of all tight sign blocks.
    H = hadamard(8)
    rows, cols = [1,2,3], [0,4,5,6,7]
    if reverse:
        rows, cols = cols, rows
    m,n = len(rows),len(cols)
    a, b = np.ones(m)/sqrt(m), np.ones(n)/sqrt(n)
    if reverse:
        # For d=1 use the unit normal a/C-Xb with Xb=(1/2,1/4,...).
        X = np.outer([.5,.25,.25,.25,.25],b)
        psi = (3+sqrt(19))/10-X@b
    else:
        X = np.outer(a,[.5,.25,.25,.25,.25])
        psi = a
    assert abs(np.linalg.norm(psi)-1)<1e-14
    z = sqrt(m)*psi
    left, right, signs = [], [], []
    for ch in H[1:]:
        for sign in [1,-1]:
            Y = 2*X*np.outer(ch[rows]==sign,ch[cols]!=sign)
            U,s,V = np.linalg.svd(Y, full_matrices=False)
            assert s[0] <= 1+1e-13
            if s[0] > 1-1e-13:
                left.append(U[:,0])
                right.append(V[0])
                signs.append(sign*ch[rows+cols])
    pairs = np.array([2*np.outer(l,r).ravel() for l,r in zip(left,right)])
    weights, error = nnls(pairs.T,np.outer(psi,b).ravel())
    assert error < 1e-13 and abs(weights.sum()-psi@X@b)<1e-13
    u = np.array(left).T*np.sqrt(2*m*weights)
    v = np.array(right).T*np.sqrt(2*n*weights)
    np.testing.assert_allclose(u@v.T,np.outer(z,np.ones(n)),atol=1e-13,rtol=0)
    np.testing.assert_allclose((v*v).sum(axis=1),2*np.sqrt(n)*(X.T@psi),atol=1e-13,rtol=0)
    print("eight dual",weights.sum(),"energies",(v*v).sum(axis=1),"z",z)
    for d in ([1] if reverse else [0,1,2]):
        L = d+weights.sum()
        coeff = (psi@a)/L
        np.testing.assert_allclose(X@b+d*psi,a/coeff,rtol=0,atol=1e-13)
        lo,hi = radial(a,b,H[1:,rows],H[1:,cols],d)
        assert lo <= coeff <= hi
        # Use the uniform direction of each class with unequal hit frequencies.
        r = np.zeros(2*d+len(weights))
        U = np.column_stack([np.tile(z[:,None],(1,2*d)),u])
        V = np.column_stack([np.tile([1.,-1.],(n,d)),v])
        if d:
            r[0] = 1
            P = block_diag([[1.]], *([np.ones((2,2))/2]*(d-1)),span(U[:,2*d-1:].T))
        else:
            r = np.linalg.lstsq(V,np.ones(n),rcond=None)[0]
            r /= np.linalg.norm(r)
            P = span(np.vstack([r,U]).T)
        Z = block_diag(*[block_diag(*([np.fliplr(np.eye(2))]*d),np.diag(s))
                         for s in np.array(signs).T])
        f, steps, A = 1.e-9, 64, 9
        hit = np.arange(1,m+1,dtype=float)
        hit /= hit.sum()
        mass = np.r_[f*hit,np.full(n,(1-f)/n)]
        root = np.kron(np.sqrt(mass),r)
        T = (2*np.kron(np.eye(8),P)-np.eye(len(root))-2*np.outer(root,root))@Z
        np.testing.assert_allclose(T.T@T,np.eye(len(root)),atol=1e-13,rtol=0)
        # Include the idle component and apply both preparation reflections.
        loaded = np.vstack([np.zeros_like(U),V])*sin(pi/(2*A))/sqrt(2*L)
        idle = np.sqrt(1-(loaded**2).sum(axis=1))
        initial = np.r_[(np.sqrt(mass[:,None])*loaded).ravel(),np.sqrt(mass)*idle]
        state = initial.copy()
        for _ in range((A-1)//2):
            state[:-8] *= -1
            state = 2*(initial@state)*initial-state
        state = (np.linalg.matrix_power(T,steps)@state[:-8]).reshape(8,-1)
        prob = ((state[:m]*U).sum(axis=1)**2)/(U*U).sum(axis=1)
        np.testing.assert_allclose(prob/prob.sum(),hit*z/(hit@z),rtol=0,atol=1e-11)
        ratio = sqrt(prob.sum()/f)/steps
        reference = sqrt(coeff*(hit@z)/L)
        print("eight d",d,"SDP",lo,hi,"walk",ratio,"reference",reference)
        assert abs(ratio-reference)<5e-6
        if reverse:
            print("conditional masses",prob/prob.sum(),"unweighted",hit)


if __name__ == '__main__':
    constants()
    eight()
    eight(True)
