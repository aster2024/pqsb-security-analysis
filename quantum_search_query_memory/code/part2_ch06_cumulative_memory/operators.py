"""Scalar multiplication tests with the linear and two cutoff weights."""

from itertools import product
from math import sqrt
import numpy as np


def norm(matrix):
    return np.linalg.norm(matrix, ord=2)


def row_matrices(q, m, kind):
    # Build in the share basis. A block is chi_rep(x) times all functions of z.
    points = np.asarray(list(product(range(q), repeat=m)))
    z = np.bitwise_xor.reduce(points, axis=1)
    dim = len(z)
    kernel = np.zeros((dim, dim))
    weights = np.zeros_like(kernel)
    for rep in product(range(q), repeat=m):
        if rep[0]:
            continue
        counts = [rep.count(i) for i in range(q)]
        freq = max(counts)
        a = 1-freq/m
        omega = {"linear": max(2*freq - m, 0)/m,
                 "pre": max(0, 1-8*a),
                 "post": min(1, max(0, 2-4*a))}[kind]
        canonical = np.asarray(rep) ^ counts.index(freq)
        indices = np.bitwise_xor.reduce(points & canonical, axis=1)
        chi = np.asarray([(-1)**int(j).bit_count() for j in indices]) / sqrt(dim)
        outer = np.outer(chi, chi)
        kernel += omega * outer
        weights += omega * q * outer * (z[:, None] == z)
    assert np.allclose(kernel @ np.ones(dim), 1)
    assert np.allclose(weights @ kernel, kernel @ weights)
    assert np.allclose(kernel @ kernel, weights @ kernel)
    return z, kernel, weights


def check_operators(kind):
    rng = np.random.default_rng(2317)
    tests = 0
    peak = np.zeros(4)
    for q, m, rows in ((2, 3, 2), (4, 2, 2), (4, 3, 1), (2, 4, 1)):
        z, kernel, weights = row_matrices(q, m, kind)
        dim = len(z)**rows
        basis = np.asarray(list(product(range(q), repeat=m*rows)))
        freqs = np.count_nonzero(basis, axis=1)
        signs = np.asarray([(-1)**i.bit_count() for i in range(q)])
        fourier = signs[np.bitwise_xor.reduce(basis[:, None] & basis[None, :], axis=2)]
        zero = np.ones(dim) / sqrt(dim)
        eye = np.eye(dim)

        def on_row(matrix, i):
            return np.kron(np.kron(np.eye(len(z)**i), matrix), np.eye(len(z)**(rows-i-1)))

        kernels = [on_row(kernel, i) for i in range(rows)]
        values = [on_row(np.diag(z), i).diagonal() for i in range(rows)]
        for k in range(1, m*rows+1):
            for _ in range(4):
                coeff = rng.normal(size=dim) + 1j*rng.normal(size=dim)
                op = fourier @ (coeff * (freqs <= k))
                op /= np.max(abs(op))
                state = op * zero
                observed = []
                comms = np.zeros((dim, dim), complex)
                witness = np.zeros((dim, dim))
                for i, row in enumerate(kernels):
                    diff = (eye-row) @ state
                    g = np.array([q * np.sum(abs(diff[values[i] == a])**2) for a in range(q)])
                    observed.append(g)
                    select = np.diag(sqrt(q)*(values[i] == np.argmax(g)))
                    block = select @ row
                    comm = block * (op[None, :] - op[:, None])
                    comms += comm.conj().T @ comm
                    h = g / max(1e-14, sqrt(np.mean(g**2)))
                    mult = np.diag(h[z])
                    correction = -kernel @ mult - mult @ kernel + np.mean(h)*kernel
                    assert np.min(np.linalg.eigvalsh(mult + correction -
                        (np.eye(len(z))-kernel) @ mult @ (np.eye(len(z))-kernel))) >= -1e-10
                    witness += on_row(correction, i)
                g = np.asarray(observed)
                ratio = np.array([
                    np.sqrt(np.mean(g*g, axis=1)).sum() / (4*k/m),
                    g.max(axis=1).sum() / (16*(k/m)**2),
                    np.linalg.eigvalsh(comms)[-1] / (16*(k/m)**2),
                    norm(witness*(op[None, :]-op[:, None])) / (4*k/m),
                ])
                # Compare with the original scales for the linear weight.
                # For the two cutoff weights use c0=8(1+2e), c1=4*c0**2.
                if kind != "linear":
                    c0 = 8*(1+2*np.e)
                    ratio /= np.array([c0/2, c0**2/4, c0**2/4, c0/2])
                assert np.all(ratio <= 1 + 1e-10)
                peak = np.maximum(peak, ratio)
                tests += 1
    assert tests == 68
    print(kind, "scalar_contractions=%d peak_ratios_L2_Linf_direct_sum_linear=%s" %
          (tests, np.array2string(peak, precision=9)))


if __name__ == "__main__":
    for kind in ("linear", "pre", "post"):
        check_operators(kind)
