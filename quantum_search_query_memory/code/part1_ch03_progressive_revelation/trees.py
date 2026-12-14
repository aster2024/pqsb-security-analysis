"""Small disclosure trees. Print one complete JSON record per solve."""
import argparse
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


models = runpy.run_path(str(Path(__file__).with_name('timing.py')))
Cones, Query = models['Cones'], models['Query']


class Program(Cones):
    def __init__(self,n,m,parent,ends,coh=True):
        super().__init__()
        self.parent, self.ends, self.coh = parent,ends,coh
        self.m, self.nx = m,n
        z = self.z = self.var('pos',len(parent),n,m)
        self.equal(1,(1,z),(1,self.var('pos',*z.shape)))
        for t,p in enumerate(parent):
            d = self.var('pos',n,1)
            self.equal(1,*[(1,k) for k in d],(1,self.var('pos',1)))
            if p<0 or not coh:
                terms = [(-1,z[p])] if p>=0 else []
                self.equal(0,(1,z[t]),*terms,(-1,d),(1,self.var('pos',n,m)))
                if p<0:
                    continue
            else:
                h = self.var('soc',n,m,3)
                self.equal(0,(1,h[:,:,0]),(-1,z[t]),(-1,z[p]))
                self.equal(0,(1,h[:,:,1]),(-1,z[t]),(1,z[p]))
                self.equal(0,(1,h[:,:,2]),(-1,h[:,:,0]),(1,d),(-1,self.var('pos',n,m)))
            f = self.var('pos',n,m)
            self.equal(0,(1,f),(1,z[p]),(-1,z[t]))
            if coh:
                a = self.var('soc',n,m+1)
                self.equal(0,(1,a[:,1:]),(-1/math.sqrt(m),f))
                self.equal(1,*[(1,k) for k in a[:,0]],(1,self.var('pos',1)))

    def cost(self,masks,weights):
        self.rel = np.array([[[(r>>y)&1 for y in range(self.m)] for r in leaf] for leaf in masks])
        self.guess = self.rel.mean(axis=2).max(axis=1)
        self.w = np.array(weights)
        self.coord_bound = max(2.,float(self.rel.mean(axis=2).sum(axis=1).max()))
        self.leaf = l = self.var('pos',len(weights))
        self.equal(1,(1,l),(1,self.var('pos',len(l))))
        for t,(p,r) in enumerate(zip(self.ends,self.rel)):
            terms = [] if p<0 else [(-1/self.m,i) for i in self.z[p][r>0]]
            self.equal(self.guess[t], (1,l[t]), (1,self.var('pos',1)), *terms)
        self.setup()
        c = np.zeros(self.n)
        c[l] = self.w
        return c

    def correction(self,slack):
        return self.coord_bound*np.abs(slack-self.project(slack)).sum()

    def feasible(self,x,c):
        z = np.zeros_like(self.z,dtype=float)
        for i,p in enumerate(self.parent):
            a = z[p] if p>=0 else np.zeros_like(z[i])
            d = np.clip(x[self.z[i]]-a,0,1-a)
            d /= max(1,np.sqrt(np.mean(d*d,axis=1)).sum())
            if self.coh and p>=0:
                b = np.sqrt(a+d)-np.sqrt(a)
                b /= max(1,np.linalg.norm(b.max(axis=1)))
                z[i] = (np.sqrt(a)+b)**2
            else:
                z[i] = a+d/max(1,d.max(axis=1).sum())
        vals = [0. if p<0 else (r*z[p]).mean(axis=1).sum() for r,p in zip(self.rel,self.ends)]
        return self.w@np.minimum(1,self.guess+vals), z


def solve(case,tol=2.e-5,limit=800):
    name,n,m,parent,ends,masks,weights = case
    weights = np.array(weights)/sum(weights)
    res = dict(case=case)
    record = {}
    for tag,obj in [('Q',Query(n,m,parent,ends)), ('Vcoh',Program(n,m,parent,ends)),
                    ('V',Program(n,m,parent,ends,False))]:
        c = obj.cost(masks,weights)
        stats, data = obj.run(c,tol,limit)
        res[tag] = stats
        record.update({tag+'_'+key:val for key,val in data.items()})
    res['ratio'] = [res['Vcoh']['lo']/res['Q']['hi'], res['Vcoh']['hi']/res['Q']['lo']]
    return res, record


def calibration():
    yield 'zero',2,2,[],[-1],[[1,1]],[1]
    yield 'one',2,2,[-1],[0],[[1,1]],[1]
    yield 'two',2,4,[-1,0],[1],[[1,1]],[1]
    yield 'late',2,4,[-1],[0]*4,[[1<<j,1<<j] for j in range(4)],[1]*4
    yield 'nested',2,4,[-1,0,0],[1,1,2,2],[[1<<j,1<<j] for j in range(4)],[1]*4
    yield 'prefix',3,2,[-1,0,0],[1,1,2,2],[[0,1,0],[1,1,0],[2,2,1],[0,2,2]],[3,1,1,2]


def suite(group):
    if group=='cal':
        yield from calibration()
    if group=='bin':
        rel = [list(row) for row in itertools.product(range(3),repeat=3) if any(row)]
        for i,(a,b) in enumerate(itertools.combinations_with_replacement(rel,2)):
            yield f'b{i}',3,2,[-1],[0,0],[a,b],[1,1]
    if group=='tree':
        rng = np.random.default_rng(23927)
        for i in range(50):
            depth = 2+i%2
            n = 4
            prev = ([-1,0,0] if depth==2 else [-1,0,0,1,1,2,2])
            ends = [1,1,2,2] if depth==2 else [3,4,5,6]
            masks = []
            for _ in ends:
                row = rng.integers(1,3,n)
                row[rng.choice(n,size=int(rng.integers(3)),replace=False)] = 0
                masks.append(row.tolist())
            yield f't{i}',n,2,prev,ends,masks,rng.integers(1,6,len(ends)).tolist()
    if group.startswith('four'):
        rng = np.random.default_rng(9273)
        for i in range(32):
            ends = [1,1,2,2]
            masks = []
            for k in range(4):
                row = 1 << rng.integers(0,4,3)
                if i%4==1:
                    row[int(rng.integers(3))] = 0
                if i%4==2:
                    row[int(rng.integers(3))] |= (1 << int(rng.integers(4)))
                masks.append(row.tolist())
            w = [1]*4 if i%4==0 else rng.integers(1,6,4).tolist()
            if i//4==int(group[4:]):
                yield f'f{i}',3,4,[-1,0,0],ends,masks,w
    if group=='many':
        for n in (3,4,5,6):
            for m in (2,4):
                rows = [[1<<(k%m) if x in (k%n,(k+1)%n) else 0 for x in range(n)]
                        for k in range(n)]
                yield f'm{n}-{m}',n,m,[-1],[0]*n,rows,[1]*n
    if group=='refine':
        for i in range(8):
            for case in suite('four'+str(i)):
                if case[0] in ('f15','f17','f29'):
                    yield case
    if group=='stress':
        for i,rel in enumerate(([[1,1,1,1],[2,2,2,2]],[[1,8,2,0],[4,1,0,2]],[[1,1,8,4],[1,2,8,4]])):
            for j in (0,1):
                yield f'h{i}-{j}',4,4,[-1,0,0] if j else [-1,0],[1,2] if j else [1,1],rel,[1,1]
    if group=='split':
        for n,m,r in ((4,2,1),(6,2,1),(8,2,1),(4,4,1),(6,4,1),(6,2,2)):
            rel = [[int(j//(r+1)==i) for j in range(n)] for i in range(n//(r+1))]
            d = len(rel)
            for early in (0,1):
                if r==1:
                    parent,ends = ([-1]*d,list(range(d))) if early else ([-1],[0]*d)
                else:
                    parent,ends = ([-1]*d+list(range(d)),list(range(d,2*d))) if early else ([-1]+[0]*d,list(range(1,d+1)))
                yield f's{n}-{m}-{r}-{early}',n,m,parent,ends,rel,[1]*d


def check_queries(q,v,c,n,m,parent,ends,rel,weights):
    h = np.arange(m**n)[:,None]//(m**np.arange(n))%m
    signs = np.array([[(-1)**((i&j).bit_count()) for i in range(m)] for j in range(m)])
    shift = np.column_stack([np.ones(len(h))]+[signs[h[:,i],d] for i in range(n) for d in range(1,m)])
    gram = []
    error = 0.
    val = 0.
    for t,(p,b) in enumerate(q.nodes):
        if p<0:
            basis = np.ones((len(h),1))
            goal = 1.
        else:
            freq = q.out[p][0][:,None]//(m**np.arange(n))%m
            basis = np.prod(signs[h[:,None,:],freq[None,:,:]],axis=2)
            goal = gram[p]
        z = v[b]
        error = max(error,abs(z-z.transpose(0,2,1)).max(),-np.linalg.eigvalsh(z).min())
        blocks = (basis@z)@basis.T
        error = max(error,abs(blocks.sum(axis=0)-goal).max())
        if t<len(parent):
            gram.append(np.einsum('kij,ik,jk->ij',blocks,shift,shift))
        else:
            l = t-len(parent)
            for i,mask in enumerate(rel[l]):
                val += weights[l]*np.mean(((mask>>h[:,i])&1)*blocks[i].diagonal())
    return val,max(error,abs(c@v-val))


def check_program(v,m,parent,ends,rel,weights,coh):
    error = 0.
    for i,p in enumerate(parent):
        a = v[p] if p>=0 else np.zeros_like(v[i])
        d = v[i]-a
        cost = (np.sqrt(v[i])-np.sqrt(a))**2 if coh else d
        error = max(error,-d.min(),v[i].max()-1,cost.max(axis=1).sum()-1,
                    np.linalg.norm(d,axis=1).sum()/math.sqrt(m)-1)
    val = 0.
    for p,r,w in zip(ends,rel,weights):
        mask = ((np.array(r)[:,None]>>np.arange(m))&1)
        gain = 0. if p<0 else (v[p]*mask).sum()/m
        val += w*min(1,max(mask.mean(axis=1))+gain)
    return val,error


def experiment(group, index=None):
    tol = {'cal':1.e-8, 'split':2.e-6, 'refine':1.e-7}.get(group,2.e-5)
    limit = {'stress':750, 'refine':12000}.get(group,800)
    cases = list(suite(group))
    if index is not None:
        cases = [cases[index]]
    for case in cases:
        result, data = solve(case,tol,limit)
        name,n,m,parent,ends,r,w = case
        weights = np.array(w)/sum(w)
        error = 0.
        for tag in ('Q','Vcoh','V'):
            v = data[tag+'_primal']
            y = data[tag+'_dual']
            q = (Query(n,m,parent,ends) if tag=='Q' else
                 Program(n,m,parent,ends,tag=='Vcoh'))
            c = q.cost(r,weights)
            assert tag=='Q' or q.coord_bound==2.
            lo,err = (check_queries(q,v,c,n,m,parent,ends,r,weights) if tag=='Q'
                      else check_program(v,m,parent,ends,r,weights,tag=='Vcoh'))
            hi = min(1.,q.b@y+q.correction(q.AT@y-c))
            error = max(error,err,abs(lo-result[tag]['lo']),abs(hi-result[tag]['hi']),lo-hi)
        assert error < 1.e-6
        assert result['Vcoh']['hi']+1.e-7>=result['V']['lo']
        print(json.dumps(dict(group=group,check_error=error,**result)),flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['cal','bin','tree','many','split','stress','refine']
                        +['four'+str(i) for i in range(8)])
    parser.add_argument('index',nargs='?',type=int)
    args = parser.parse_args()
    experiment(args.group,args.index)
