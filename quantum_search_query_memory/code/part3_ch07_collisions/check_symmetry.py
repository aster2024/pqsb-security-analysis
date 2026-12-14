"""Check permutation marginals and the projected input state on small tables."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import itertools
import math
import numpy as np


def check_law():
    n, d = 8, 4
    perms = np.array(list(itertools.permutations(range(n))))
    signs = 1 - 2 * (perms % 2)
    h = signs[:, :d].prod(axis=1)
    score = np.zeros(len(perms))
    for b in itertools.permutations(range(d, n)):
        score += (signs[:, :d] - signs[:, b]).prod(axis=1)
    score /= math.factorial(d)
    j = (signs[:, :d] == 1).sum(axis=1)
    c = np.array([2**d * math.perm(n//2-d+i, i) *
                  math.perm(n//2-i, d-i) / math.perm(n-d, d)
                  for i in range(d+1)])
    assert np.allclose(score, h * c[j])
    prob = (1 + score / c.max()) / len(perms)
    assert prob.min() >= 0 and np.isclose(prob.sum(), 1)
    for triple in itertools.combinations(range(n), d-1):
        code = perms[:, triple] @ (n ** np.arange(d-1))
        counts = np.bincount(code, weights=prob)
        assert np.count_nonzero(counts) == math.perm(n, d-1)
        assert np.allclose(counts[counts > 0], 1 / math.perm(n, d-1))
    assert np.isclose((prob @ h - h.mean())/2, 4/35)
    print(f"Law  N={n}  permutations={len(perms)}  "
          f"triples={math.comb(n, d-1)}  overlap gap={(prob @ h - h.mean())/2:.9f}")


def check_walk(n, t):
    m = (n-1)//t
    assert m == 2
    k = np.arange(m)
    labels = np.arange(n)
    freq = 1 + np.arange(m*t).reshape(t, m)
    phases = np.exp((2j*np.pi/n) * freq[:, :, None] * labels)
    fourier = np.exp((2j*np.pi/m) * np.outer(k, k)) / np.sqrt(m)
    h = fourier @ phases
    flat = h.reshape(t*m, n)
    assert np.allclose(flat @ flat.conj().T, n * np.eye(t*m))
    assert np.allclose(flat.sum(axis=1), 0)
    gates = np.einsum("bk,jky,ak->jyba", fourier, phases, fourier.conj())
    tables = np.indices((n,)*(t*m), dtype=np.int16).reshape(t*m, -1)
    state = np.zeros((m, m, tables.shape[1]), dtype=complex)
    state[0, 0] = 1
    for j in range(t):
        nxt = np.empty_like(state)
        for current in k:
            nxt[current] = np.einsum("lba,al->bl", gates[j, tables[j*m+current]],
                                      state[:, current])
        state = nxt
    paths = list(itertools.product(k, repeat=t))
    reconstructed = np.zeros_like(state)
    inj = np.array(list(itertools.permutations(labels, t)))
    v = np.zeros((len(inj), len(paths)), complex)
    for idx, path in enumerate(paths):
        a = (0, 0) + path
        factors = h[np.arange(t), (np.array(a[2:])-np.array(a[:-2])) % m]
        occupied = m*np.arange(t) + a[1:t+1]
        reconstructed[a[-2], a[-1]] += np.prod(
            factors[np.arange(t)[:, None], tables[occupied]], axis=0) / m**(t/2)
        v[:, idx] = np.prod(factors[np.arange(t), inj], axis=1) / (n*m)**(t/2)
    assert np.allclose(state, reconstructed)
    # Intersect the kernels of all coordinate sums on injective tuples.
    equations = []
    for i in range(t):
        rest = np.delete(inj, i, axis=1)
        codes = rest @ (n ** np.arange(t-1))
        equations.extend(codes == c for c in np.unique(codes))
    mat = np.array(equations, float)
    eig, basis = np.linalg.eigh(mat.T @ mat)
    basis = basis[:, eig < 1e-8]
    projected = basis @ (basis.T @ v)
    mass = np.linalg.norm(projected)**2
    gamma = math.perm(n, t)/n**t - (2*t-2)/n
    assert mass >= gamma - 1e-9
    perms = np.array(list(itertools.permutations(labels)))
    powers = n ** np.arange(t)
    lookup = np.full(n**t, -1)
    lookup[inj @ powers] = np.arange(len(inj))
    indices = lookup[perms[:, inj] @ powers]
    assert indices.min() >= 0
    # The last occupied address a_t also occurs in the work register.
    # Its database copy indexes orthogonal blocks after tracing out work.
    # Within a block, sum over a_{t+1} and permutations, keeping all
    # coherences between earlier address paths.
    blocks = []
    for last in k:
        columns = [i for i, path in enumerate(paths) if path[-2] == last]
        projected_block = projected[:, columns]
        gram = 0
        for offset in range(0, len(perms), 128):
            batch = indices[offset:offset+128]
            orbit = projected_block[batch].reshape(len(batch), len(inj), m**(t-2), m)
            rows = orbit.transpose(1, 2, 0, 3).reshape(len(inj)*m**(t-2), -1)
            gram = gram + rows @ rows.conj().T
        blocks.append(gram / len(perms))
    assert np.isclose(sum(np.trace(block) for block in blocks), mass)
    largest = max(np.linalg.eigvalsh(block)[-1] for block in blocks)
    assert np.isclose(largest, {(5, 2): 1/24, (7, 3): 1/480}[n, t])
    bound = 1 / (m**(t-2) * math.perm(n-t, t))
    assert largest <= bound + 1e-9
    print(f"Walk  N={n}  t={t}  tables={tables.shape[1]}  permutations={len(perms)}  "
          f"mass={mass:.9f}  lower bound={gamma:.9f}  "
          f"largest eigenvalue={largest:.9f}  upper bound={bound:.9f}")


if __name__ == "__main__":
    check_law()
    check_walk(5, 2)
    check_walk(7, 3)
