"""Biased bit queries and selective outputs with overlapping valid sets."""
from itertools import combinations, product
from math import comb, log, sqrt

import numpy as np
from scipy.linalg import null_space


def biased_bit():
    mu = np.array([.8, .2])
    w = np.array([.5, 1.])
    X = np.outer(w, w)
    H = np.array([[0., .5], [.5, 0.]])
    Z = np.diag([1., -1.])
    np.testing.assert_allclose(X-Z@X@Z+np.eye(2), np.ones((2, 2)))
    assert abs(mu@np.diag(X)-.4) < 1e-14
    assert abs(np.sqrt(mu)@H@np.sqrt(mu)-.4) < 1e-14
    # For a single bit r(G) = log((1+theta/2)/(1-theta/2)).
    for theta in (.25, .125, 1/64, 1/1024):
        G = np.linalg.inv(np.eye(2)+theta*H)
        r = log((1+theta/2)/(1-theta/2))
        ratio = -log(np.sqrt(mu)@G@np.sqrt(mu))/r
        assert 0 < .4-ratio < .3*theta

    k, m = 3, 2
    # Local state: m answer pairs plus an active and an idle auxiliary tag.
    # Tensor each tag with a work bit for controlled loading and final readout.
    tags = 2*m+2
    base = np.zeros(tags)
    base[::2] = 1/sqrt(m+1)
    initial = np.kron(base, [1., 0.])
    start = np.einsum("i,j,k->ijk", initial, initial, initial)
    grid = np.indices(start.shape)
    tile, work = grid//2, grid % 2
    aux = tile >= 2*m
    active = tile == 2*m
    # A simultaneous unitary on each public slot and the auxiliary slot.
    pre = np.array([[1., 0., (-1)**x*w[x], sqrt(1-w[x]**2)] for x in range(2)]).T
    post = np.array([[1.-x, x, w[x], sqrt(1-w[x]**2)] for x in range(2)]).T
    np.testing.assert_allclose(pre.T@pre, post.T@post)
    U = post@np.linalg.pinv(pre)+null_space(post.T)@null_space(pre.T).T
    np.testing.assert_allclose(U.T@U, np.eye(4), atol=1e-13)

    def apply(state, matrix, axis):
        return np.moveaxis(np.tensordot(matrix, state, axes=(1, axis)), 0, axis)

    def call(state, bits, cap):
        # All ports idle on overflow. Otherwise query each auxiliary work bit.
        enough = aux.sum(axis=0) <= cap
        return state[tuple(grid[i] ^ (bits[i]*aux[i]*enough) for i in range(k))]

    def run(bits, end, middle):
        state = call(start, bits, end)
        rotation = np.eye(2*tags)
        for bit in range(2):
            c, s = w[bit], sqrt(1-w[bit]**2)
            idx = [4*m+bit, 4*m+2+bit]
            rotation[np.ix_(idx, idx)] = [[c, -s], [s, c]]
        for i in range(k):
            state = apply(state, rotation, i)
        state = call(state, bits, end)
        signs = (-1.)**np.tensordot(bits, active, axes=1)
        for slot in range(m):
            state *= np.where(active.sum(axis=0) <= middle, signs, 1.)
            idx = [2*slot, 2*slot+1, 2*m, 2*m+1]
            gate = np.eye(tags)
            gate[np.ix_(idx, idx)] = U
            for i in range(k):
                state = apply(state, np.kron(gate, np.eye(2)), i)
        return call(state, bits, end)

    distances = np.zeros((k+1, k+1))
    cases = 0
    for bits in product((0, 1), repeat=k):
        ideal = run(bits, k, k)
        correct = np.ones_like(ideal, dtype=bool)
        for i, x in enumerate(bits):
            correct &= np.where(aux[i], work[i] == x, tile[i] % 2 == x)
        assert np.linalg.norm(ideal[~correct]) < 1e-13
        for a, b in np.ndindex(distances.shape):
            state = run(bits, a, b)
            assert abs(np.linalg.norm(state)-1) < 1e-13
            distances[a,b] += np.prod(mu[list(bits)])*np.linalg.norm(state-ideal)**2
            cases += 1

    def tail(p, cap):
        return sum(comb(k,j)*p**j*(1-p)**(k-j) for j in range(cap+1, k+1))

    for a, b in np.ndindex(distances.shape):
        bound = 2*(3*sqrt(tail(1/(m+1),a))+m*sqrt(tail(.4/(m+1),b)))
        assert sqrt(distances[a,b]) <= bound+1e-12
    print("Biased bit: primal and dual 0.4; endpoint and", cases, "routing cases passed")


def overlapping():
    # Inputs 00, 01, 10. Any label other than the input's index is valid.
    H = (np.ones((3,3))-2*np.eye(3))/(2*sqrt(2))
    for bit in [1, 2]:
        Z = np.diag([1-2*bool(x & bit) for x in range(3)])
        assert abs(np.linalg.norm(H-Z@H@Z, 2)-1) < 1e-13
    theta, n, k = .5, 4, 2
    Ginv = np.eye(3)+theta*H
    s = np.linalg.eigvalsh(Ginv)[-1]
    words = np.array(list(product(range(3), repeat=n)))
    tensor = np.array([[1.]])
    for _ in range(n):
        tensor = np.kron(tensor, Ginv)
    residuals = []
    for indices in combinations(range(n), k):
        for answers in product(range(3), repeat=k):
            mask = np.all(words[:, indices] != answers, axis=1)
            compression = tensor[np.ix_(mask,mask)]
            residuals.append(abs(np.linalg.eigvalsh(compression)[-1]-s**(n-k)))
    assert len(residuals) == 54 and max(residuals) < 1e-12
    print("Overlapping answers:", len(residuals), "projections, max residual", max(residuals))


if __name__ == "__main__":
    biased_bit()
    overlapping()
