"""Generate and certify two-query bounds for the two disclosure times."""
import math
from fractions import Fraction

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


class Cones:
    def __init__(self):
        self.n = 0
        self.blocks = {}
        self.eq = []
        self.rhs = []

    def var(self, kind, *shape):
        a = np.arange(self.n, self.n + math.prod(shape)).reshape(shape)
        self.n += a.size
        self.blocks.setdefault((kind, shape[-1] if kind != 'pos' else 1), []).append(a)
        return a

    def equal(self, rhs, *terms):
        sh = np.broadcast_shapes(*(np.shape(idx) for _, idx in terms))
        rows = np.arange(math.prod(sh)) + len(self.rhs)
        self.rhs.extend(np.broadcast_to(rhs, sh).ravel())
        for coef, idx in terms:
            self.eq.append((rows, np.broadcast_to(idx, sh).ravel(), np.broadcast_to(coef, sh).ravel()))

    def setup(self):
        i, j, v = [np.concatenate(col) for col in zip(*self.eq)]
        self.A = sp.csr_matrix((v, (i, j)), shape=(len(self.rhs), self.n))
        self.AT = self.A.T.tocsr()
        self.b = np.asarray(self.rhs)
        self.lu = splu((self.A @ self.AT).tocsc())
        self.proj = []
        for (kind, k), idx in self.blocks.items():
            z = np.concatenate([a.ravel() for a in idx])
            self.proj.append((kind, z.reshape((-1,k,k) if kind == 'psd' else (-1,k))))

    def project(self, a):
        v = np.maximum(a, 0.)
        for kind, idx in self.proj:
            if kind == 'pos' or idx.shape[-1] == 1:
                continue
            x = a[idx]
            if kind == 'psd':
                w, u = np.linalg.eigh((x+x.transpose(0,2,1))*.5)
                v[idx] = (u*np.maximum(w,0)[:,None,:]) @ u.transpose(0,2,1)
            else:
                t = x[:,0]
                r = np.sqrt(np.sum(x[:,1:]**2, axis=1))
                s = np.clip(.5*(r+t)/np.maximum(r,1.e-100),0,1)
                x[:,1:] *= s[:,None]
                x[:,0] = np.maximum(t,r*s)
                v[idx] = x
        return v

    def run(self, c, tol=2.e-5, limit=800):
        a = np.zeros(self.n)
        for it in range(1,limit+1):
            x = self.project(a)
            u = x-a
            v = x+u+c
            y = self.lu.solve(self.A @ v-self.b)
            delta = u + c - self.AT @ y
            a += 1.6*delta
            if it % 40 == 0 or it == limit:
                l, witness = self.feasible(x,c)
                h = min(1., self.b @ y + self.correction(self.AT @ y - c))
                if h-l < tol:
                    break
        assert h >= l-2.e-9
        stats = dict(lo=float(l), hi=float(h), it=it, raw=float(c@x),
                     eq=float(np.linalg.norm(self.A@x-self.b)), step=float(np.linalg.norm(delta)),
                     dual=float(self.b@y))
        return stats, dict(primal=witness, dual=y)


class Query(Cones):
    def __init__(self, n, m, parent, ends):
        super().__init__()
        assert m & (m-1) == 0
        self.nx, self.m = n,m
        self.nodes = []
        out = []
        L = list(range(1+n*(m-1)))
        for i,p in enumerate(parent+ends):
            leaf = i>=len(parent)
            incoming = [0] if p<0 else out[p][0]
            k = len(incoming)
            b = self.var('psd', n if leaf else len(L), k,k)
            self.nodes.append((p,b))
            terms = [(1,t) for t in b]
            if p<0:
                self.equal(1,*terms)
            else:
                _, maps = out[p]
                prev = self.nodes[p][1]
                grid = np.arange(k*k).reshape(k,k)
                for mat, ix in zip(prev, maps):
                    rows = len(self.rhs)+grid[np.ix_(ix,ix)].ravel()
                    self.eq.append((rows,mat.ravel(),-np.ones(mat.size)))
                self.equal(0,*terms)
            if not leaf:
                shifts = [0]+[d*m**j for j in range(n) for d in range(1,m)]
                moved = np.bitwise_xor(np.array(shifts)[:,None], incoming)
                basis, inv = np.unique(moved, return_inverse=True)
                out.append((basis,inv.reshape(moved.shape)))
        self.length = len(parent)
        self.out = out
        self.setup()

    def cost(self, masks, weights):
        c = np.zeros(self.n)
        for (p,b), rel, w in zip(self.nodes[self.length:], masks, weights):
            inc = self.out[p][0] if p>=0 else np.array([0])
            d = inc[:,None]^inc
            for j,mask in enumerate(rel):
                value = np.array([sum((-1)**((z&t).bit_count()) for t in range(self.m)
                                     if (mask>>t)&1)/self.m for z in range(self.m)])
                f = d//(self.m**j)%self.m
                c[b[j]] = w*(d==f*self.m**j)*value[f]
        return c

    def correction(self, slack):
        s = 0.
        for _,b in self.nodes:
            x = slack[b]
            s += max(0.,-np.linalg.eigvalsh((x+x.transpose(0,2,1))*.5).min())
        return s

    def feasible(self,x,c):
        v = np.zeros_like(x)
        res = []
        for t,(p,b) in enumerate(self.nodes):
            g = np.ones((1,1)) if p<0 else res[p]
            eig,U = np.linalg.eigh(g)
            root = (U*np.sqrt(np.maximum(eig,0))) @ U.T
            raw = x[b]
            eig,U = np.linalg.eigh(raw.sum(axis=0))
            ok = eig>1.e-9
            B = (U[:,ok]/np.sqrt(eig[ok])) @ U[:,ok].T @ root
            fix = B.T @ raw @ B
            rem = U[:,~ok].T @ root
            fix[0] += rem.T @ rem
            v[b] = fix
            if t<self.length:
                basis,maps = self.out[t]
                mat = np.zeros((len(basis),len(basis)))
                for elem,idx in zip(fix,maps):
                    mat[np.ix_(idx,idx)] += elem
                res.append(mat)
        assert np.linalg.norm(self.A@v-self.b)<1.e-6
        return c@v, v


def positive(matrix):
    """Strict positivity by fraction-free elimination (Python integers)."""
    assert matrix.dtype == object and np.array_equal(matrix, matrix.T)
    a = matrix.tolist()
    n = len(a)
    prev = 1
    for i in range(n):
        pivot = a[i][i]
        assert type(pivot) is int and pivot > 0
        for j in range(i+1, n):
            for k in range(j, n):
                term = pivot*a[j][k]-a[j][i]*a[i][k]
                val, rem = divmod(term, prev)
                assert not rem
                a[j][k] = a[k][j] = val
        prev = pivot


def certify(early):
    # The floating point solver only supplies candidates.
    parents = [-1,0,0] if early else [-1,0]
    ends = [1,2] if early else [1,1]
    q = Query(4,4,parents,ends)
    c = q.cost([[1]*4,[2]*4],np.array([.5,.5]))
    stats, data = q.run(c,limit=750)
    D, W = 2**40, 2**22
    def integer(x):
        a = np.rint(x*(D//2)).astype(np.int64).astype(object)
        return a + a.swapaxes(-1,-2)
    mult = []
    pos = 0
    for _,idx in q.nodes:
        k = idx.shape[-1]
        mult.append(integer(data['dual'][pos:pos+k*k].reshape(k,k)))
        pos += k*k
    assert pos == len(data['dual'])
    corrections = ([66314,86333,86333,264267,264267] if early else
                   [4461732,1672274,581756,581756])
    outputs = []
    bases = []
    total = checked = 0
    shifts = [0]+[v << (2*j) for j in range(4) for v in range(1,4)]
    for t,(p,idx) in enumerate(q.nodes):
        leaf = t >= len(parents)
        basis = [0] if p < 0 else bases[p]
        k = len(basis)
        target,uniform = (np.array([[D]],object),np.array([[676]],object)) if p<0 else outputs[p]
        raw = integer(data['primal'][idx])
        raw[0] += target-raw.sum(axis=0)
        count = 4 if leaf else 13
        assert raw.shape == (count,k,k) and not (uniform % count).any()
        even = uniform//count
        assert np.array_equal(raw.sum(axis=0),target)
        if not leaf:
            after = sorted({f^s for f in basis for s in shifts})
            bases.append(after)
            out = np.zeros((len(after),len(after)),object)
            alt = out.copy()
        for j,block in enumerate(raw):
            positive((W-1)*676*block + D*even)
            slack = mult[t]+corrections[t]*np.eye(k,dtype=object)
            if leaf:
                # Eight times the Walsh matrix of the weighted reward.
                letter = t-len(parents)
                cost = np.array([[(-1)**(((u^v)>>(2*j)) & letter)
                                  if (u^v) & ~(3<<(2*j)) == 0 else 0
                                  for v in basis] for u in basis],object)
                total += (cost*block).sum()
                slack -= (D//8)*cost
            else:
                loc = [after.index(f^shifts[j]) for f in basis]
                ix = np.ix_(loc,loc)
                out[ix] += block
                alt[ix] += even
                for child,parent in enumerate(parents+ends):
                    if parent == t:
                        slack -= mult[child][ix]
            positive(slack)
            checked += 2
        if not leaf:
            outputs.append((out,alt))
    lo = Fraction((W-1)*total+2*D,8*D*W)
    hi = Fraction(mult[0][0,0]+sum(corrections),D)
    assert lo <= hi
    if early:
        assert Fraction(67704,100000) < lo <= hi < Fraction(67705,100000)
    else:
        assert Fraction(64730,100000) < lo <= hi < Fraction(64732,100000)
    print('early' if early else 'late',stats['it'],checked,lo,hi)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    certify(False)
    certify(True)


