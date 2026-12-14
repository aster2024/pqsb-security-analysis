"""Check the marked-pair identities on the full four-row database."""
import os
from itertools import combinations

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

N, STEPS = 4, 6
DIM = N + 1
PAIRS = list(combinations(range(N), 2))
DB = np.array(list(np.ndindex(*(DIM,) * N)))
EMPTY = np.eye(DIM)[0]
UNIFORM = (1 - EMPTY) / np.sqrt(N)
C = np.eye(DIM) - np.outer(EMPTY - UNIFORM, EMPTY - UNIFORM)


def local(f, x, matrix):
    """The final axis indexes the database. Symbol zero is blank."""
    tensor = f.reshape(-1, *([DIM] * N))
    out = np.tensordot(matrix, tensor, axes=(1, 1 + x))
    return np.moveaxis(out, 0, 1 + x).reshape(f.shape)


def decompress(f):
    for x in range(N):
        f = local(f, x, C)
    return f


def reconstruct(before, phase, labels):
    """Reconstruct the inserted vector in decompressed coordinates."""
    raw = decompress(before)
    result = np.zeros_like(raw)
    f = (raw[:, :, (DB > 0).all(1)] * N ** (N / 2)).reshape(N, -1, *([N] * N))
    pair_projection = (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0)
    cc = np.kron(C, C)
    for x in range(N):
        z = np.diag(phase[x])
        diff = np.kron(z - C @ z @ C, np.eye(DIM))
        kernel = cc @ diff @ np.diag(pair_projection.ravel()) @ cc
        kernel = kernel.reshape(DIM, DIM, DIM, DIM)[:, :, 1:, 1:]
        for a in range(N):
            if a == x:
                continue
            # Contract the two input slots and condition on the output slots.
            axes = (1 + x, 1 + a)
            inputs = np.moveaxis(f[x], axes, (-2, -1))
            term = np.einsum("IJjk,...jk->...IJ", kernel, inputs)
            # Normalize extra directions and convert table functions to vectors.
            extra = np.array([N ** (-0.5)] + [1] * N)
            term = term * extra[:, None] * extra[None, :]
            normal = np.array([1] + [N ** (-0.5)] * N)
            term = term * normal[:, None] * normal[None, :] * N ** (-(N - 2) / 2)
            term = np.moveaxis(term, (-2, -1), axes)
            mask = (np.delete(DB, [x, a], axis=1) > 0).all(1)
            result[x][:, mask] += term.reshape(len(f[x]), -1)
    return result


def check(rng, labels, gates):
    projections = np.stack([
        (DB[:, x] > 0) & (labels[DB[:, x]] == labels[DB[:, a]]) for x, a in PAIRS
    ])
    good = ~projections.any(0)
    phases = np.exp(2j * np.pi * rng.random((STEPS, N, N)))
    phases = np.concatenate([np.ones((STEPS, N, 1)), phases[:, :, labels[1:]]], axis=-1)

    def mix(f, i):
        # Step three creates an inaccessible two-dimensional environment.
        return (gates[i] @ f.reshape(N, -1)).reshape(N, -1, DIM**N)

    def step(f, i, frozen=()):
        out = mix(f, i)
        for x in range(N):
            z = np.diag(phases[i, x])
            out[x] = local(out[x], x, z if x in frozen else C @ z @ C)
        return out

    def mark(f):
        return f[None] * projections[:, None, None, :]

    def marked_step(f, i):
        return np.stack([step(w, i, d) for d, w in zip(PAIRS, f)])

    def run(f, start, end):
        for i in range(start, end):
            f = step(f, i)
        return f

    def interval(start, end):
        return sum(run(returns[i], i + 1, end) for i in range(start, end))

    f = np.zeros((N, 1, DIM**N), complex)
    f[0, 0, 0] = 1
    states = [f]
    returns, increments = [], []
    projected, prepared, extra, cross = [], [], [], []
    for i in range(STEPS):
        v = marked_step(mark(f), i)
        following = step(f, i)
        y = (v * projections[:, None, None, :]).sum(0) - step(mark(f).sum(0), i)
        projected.append(np.linalg.norm(good * (y + step(f * (~good), i))))
        prepared.append(np.linalg.norm(reconstruct(mix(f, i), phases[i], labels) - decompress(y)))
        increments.append(mark(following) - v)
        returns.append(y)
        states.append(following)
        f = following

    for a, b, c in combinations(range(STEPS + 1), 3):
        h = interval(a, b)
        extra.append(np.linalg.norm(decompress(h)[:, :, (DB == 0).sum(1) > 2]))
        w = np.zeros_like(mark(h))
        rhs = 0j
        for i in range(b, c):
            following = step(h, i)
            w = marked_step(w, i) + mark(following) - marked_step(mark(h), i)
            rhs -= np.vdot(w, increments[i])
            h = following
        rhs += np.vdot(w, mark(states[c]))
        cross.append(abs(rhs - np.vdot(h, interval(b, c))))

    print("slot labels", labels[1:], "norm of the sum of returns", np.linalg.norm(interval(0, STEPS)))
    for equation, errors in [("projection", projected), ("extra directions", extra),
                             ("preparation", prepared), ("cross term", cross)]:
        print(f"{equation}, {len(errors)} tests, maximum residual {max(errors):.6g}")
        if not np.all(np.asarray(errors) < 1e-12):
            raise ArithmeticError(f"{equation} failed")


if __name__ == "__main__":
    rng = np.random.default_rng(1731)
    gates = []
    for i in range(STEPS):
        shape = (N * 2 if i == 2 else N, N)
        gates.append(np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))[0])
    for grouping in ((-1, 0, 1, 2, 3), (-1, 0, 0, 1, 1)):
        check(rng, np.array(grouping), gates)
