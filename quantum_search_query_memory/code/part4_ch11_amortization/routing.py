"""Adversary and coherent routing tests for bit queries."""
import itertools
import math

import numpy as np


def amortization():
    # For one bit take X=J/2 and off-diagonal entries of H equal to 1/2.
    H = np.array([[0.,.5],[.5,0.]])
    X = np.ones((2,2))/2
    Z = np.diag([1.,-1.])
    assert np.allclose(X-Z@X@Z+np.eye(2),np.ones((2,2)))
    for theta in (.01,.1,.4,.8,1.6):
        W = np.linalg.inv(np.eye(2)+theta*H)
        c = 1+theta/(1-theta/2)
        assert np.linalg.eigvalsh(c*W-Z@W@Z).min() >= -1.e-12
        assert np.allclose(np.linalg.inv(W).diagonal(),1)
        for n in range(1,51):
            for k in range(1,n+1):
                for T in range(k+1):
                    # Uniform low-degree characters on the first k bits give this binomial CDF.
                    p = sum(math.comb(k,j) for j in range(T+1))/2**k
                    assert p <= c**T/(1+theta/2)**k + 1.e-12
    print("Single-bit dual and product bounds passed")
    for d in range(1, 9):
        xs = np.arange(1 << d)
        leads = 1 << np.arange(d)
        H = np.zeros((len(xs),len(xs)))
        H[0,leads] = H[leads,0] = .5
        assert abs(np.linalg.eigvalsh(H)[-1]-math.sqrt(d)/2) < 1.e-12
        for bit in leads:
            phase = 1-2*((xs & bit) != 0)
            change = H-H*phase[:,None]*phase[None,:]
            assert abs(np.linalg.norm(change,2)-1)<1.e-12
    print("OR stars attain sqrt(d)/2 for d=1,...,8")


def packed_bit():
    # The one-bit auxiliary vector is independent of the bit.
    m, k = 3, 4
    dim = 2*m+1
    plane = np.array([[.5,.5,1/math.sqrt(2)], [.5,.5,-1/math.sqrt(2)],
                      [1/math.sqrt(2),-1/math.sqrt(2),0]])
    assert np.allclose(plane.T @ plane, np.eye(3))
    initial = np.zeros(dim)
    initial[0:2*m:2] = 1
    initial[-1] = 1/math.sqrt(2)
    initial /= math.sqrt(m+.5)
    product = np.array(1.)
    for _ in range(k):
        product = np.multiply.outer(product,initial)
    indices = np.indices(product.shape)
    active = indices == dim-1
    load = np.sum(active,axis=0)
    sims = 0
    for bits in itertools.product((0,1), repeat=k):
        signs = (-1.)**np.tensordot(bits,active,axes=1)
        right = np.ones_like(product,dtype=bool)
        for i, bit in enumerate(bits):
            right &= (indices[i] == dim-1) | (indices[i]%2 == bit)
        for cap in range(k,-1,-1):
            state = product.copy()
            for j in range(m):
                state *= np.where(load<=cap,signs,1.)
                select = [2*j,2*j+1,dim-1]
                unitary = np.eye(dim)
                unitary[np.ix_(select,select)] = plane
                for i in range(k):
                    state = np.moveaxis(np.tensordot(unitary,state,axes=(1,i)),0,i)
            if cap == k:
                ideal = state.copy()
                assert np.linalg.norm(ideal[~right]) < 1.e-12
            p = .5/(m+.5)
            over = sum(math.comb(k,i)*p**i*(1-p)**(k-i) for i in range(cap+1,k+1))
            assert abs(np.linalg.norm(state)-1)<1.e-12
            assert np.linalg.norm(state-ideal)<=2*m*math.sqrt(over)+1.e-12
            sims += 1
    print(f"Coherent routing on all four-bit inputs and five capacities: {sims} states passed")


if __name__ == "__main__":
    amortization()
    packed_bit()
