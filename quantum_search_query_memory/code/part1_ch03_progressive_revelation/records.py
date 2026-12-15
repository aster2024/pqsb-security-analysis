"""Sum the return branches in the eigenbasis of the compressed reflection."""
from fractions import Fraction

import numpy as np


def check_constants():
    """Evaluate the bounds for the proof parameter in exact arithmetic."""
    gamma = Fraction(1, 512)
    length = 32
    moment = 2 + 2 / (1 - 2 * (4 * gamma)**2)
    assert moment == Fraction(32766, 8191) < 5
    assert 2 / (1 - 4 * gamma)**2 < 4
    assert 4 / (1 - 4 * gamma)**3 < 16
    tail = 15 * ((1 - 8 * gamma)**-2 - 1)
    drift = 1 - 80 * gamma**2 - tail
    assert tail == Fraction(635, 1323)
    assert drift == Fraction(11265577, 21676032) > Fraction(1, 2)
    late = Fraction(5, 2**(length//2) - 5)
    assert late < Fraction(1, 1024)
    denom = 4096 * (16 + 256 * gamma**2)
    assert denom == 65540 < 2**17
    aligned = gamma**2 / (2**17 * length**3)
    mixed = min(Fraction(1, 2 * (1 + 2 * length**2)), aligned/4)
    assert aligned == Fraction(1, 2**50) and mixed == Fraction(1, 2**52)
    assert gamma**2 / (256 * length**2) == Fraction(1, 2**36)
    print("proof parameter", gamma, "moment", moment, "tail", tail,
          "drift", drift, "late", late, "denominator", denom, "mixed", mixed)


def test_walk():
    rng = np.random.default_rng(83215)
    n,gamma = 4,1/32
    bits = np.arange(2**n)[:,None]>>np.arange(n)&1
    dim = len(bits)
    eye = np.eye(dim)
    up = np.array([eye[:,np.arange(dim)^(1<<i)]*(1-bits[:,i]) for i in range(n)])
    X = up+up.transpose(0,2,1)
    seq = []
    for trial in range(12):
        rho = np.zeros((dim,dim,dim))
        rho[:,0,0] = 1.
        a = np.zeros((n,2))
        for t in range(9):
            b = rng.random((n,2))**3/8
            a += b
            assert a.max()<=1 and np.linalg.norm(b.max(axis=1))<=1
            assert np.linalg.norm(a*b,axis=1).sum()/np.sqrt(2)<=1
            pi = (b**2).max(axis=1,keepdims=True)+np.sqrt(np.mean((a*b)**2,axis=1,keepdims=True))
            w,h = b*b/pi,a*b/pi
            change = []
            for j,y in enumerate(bits):
                sel = (np.arange(n),y)
                order = np.argsort(h[sel])
                cost = np.zeros(dim)
                T = np.zeros((dim,dim))
                load = np.zeros(dim)
                for i in order:
                    T += up[i]*b[i,y[i]]/(1+cost)
                    load += bits[:,i]*w[i,y[i]]/(1+cost)**2
                    cost += bits[:,i]*w[i,y[i]]
                assert load.max()<=2
                G = T-T.T
                H = 1j*gamma*G
                D,U = np.linalg.eigh(H)
                F = (U*np.sqrt(1-D**2)) @ U.conj().T
                R = np.block([[H,F],[F,-H]])
                assert abs(R@R-np.eye(2*dim)).max()<1.e-12
                K = (eye+gamma*G)/np.sqrt(2.)
                B = U.conj().T@rho[j]@U
                v = 1-D**2
                out = K@rho[j]@K.T + .5*U@(B*(v[:,None]*v[None,:])/(1-D[:,None]*D[None,:]))@U.conj().T
                assert abs(np.trace(out)-1)<1.e-12 and abs(out.imag).max()<1.e-12
                delta = out.real-rho[j]
                change.append(np.einsum('kij,ji->k',X,delta))
                rho[j] = out.real
            for i in range(n):
                for y in range(2):
                    avg = np.array(change)[bits[:,i]==y,i].mean()
                    seq.append(avg/(gamma*b[i,y]))
    print('drift tests',len(seq),'normalized min/max',min(seq),max(seq))



if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check_constants()
    test_walk()
