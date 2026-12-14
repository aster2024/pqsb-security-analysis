"""Conditional commutators and the transcript recurrence."""
import itertools
import numpy as np


rng = np.random.default_rng(827341)


def norms_test(parents, chains, alphabet, ntests):
    # Fix addresses and Fourier characters.
    size = len(parents)
    labels = np.array(list(itertools.product(*([range(alphabet)] * (size - 1) + [range(2)]))))
    total = len(labels)
    cones = []
    for v in range(size):
        desc = {v}
        for j, ps in enumerate(parents):
            if any(u in desc for u in ps):
                desc.add(j)
        assert size - 1 in desc
        cones.append(desc)
    assert sorted(itertools.chain.from_iterable(chains)) == list(range(size))
    for chain in chains:
        assert all(b in cones[a] for a, b in zip(chain, chain[1:]))
    kernel = np.zeros((total, total))
    for desc in cones:
        other = [u for u in range(size) if u not in desc]
        rest = labels[:, other]
        same = np.all(rest[:, None, :] == rest[None, :, :], axis=2)
        kernel += same / same.sum(axis=1, keepdims=True) / size
    assert np.allclose(kernel.sum(axis=1), 1) and np.allclose(kernel, kernel.T)
    assert np.allclose(kernel[0::2], kernel[1::2])
    largest = 0.0
    for _ in range(ntests):
        count = int(rng.integers(1, 2 * size + 2))
        background = {}
        phase = np.ones(total, dtype=complex)
        for v in rng.integers(0, size, count):
            mod = alphabet if v < size - 1 else 2
            addr = tuple(rng.integers(alphabet, size=len(parents[v])))
            use = np.all(labels[:, parents[v]] == np.array(addr), axis=1)
            back = background.setdefault((v, addr), int(rng.integers(mod)))
            answer = np.where(use, labels[:, v], back)
            phase *= np.exp(2j * np.pi * rng.integers(1, mod) * answer / mod)
        comm = (phase[:, None] - phase[None, :]) * kernel
        bound = 4 * min(count, len(chains)) / size + 8 * np.sqrt(count / alphabet)
        for y in range(2):
            value = np.sqrt(2) * np.linalg.norm(comm[y::2], ord=2)
            largest = max(largest, value / bound)
            assert value <= bound + 1e-11
    print(f"m={size} M={alphabet} dim={total} batches={ntests} max_norm/bound={largest:.8g}")
    return kernel


def chi(p, q):
    return np.divide((p - q)**2, p + q, out=np.zeros_like(p + q), where=p+q > 0)


def one_step(kernel, trials):
    # Three outcomes with two hidden amplitudes each.
    n = kernel.shape[0]
    residual = 0.0
    for _ in range(trials):
        w = rng.random(n)**5
        w[rng.random(n) < 0.2] = 0
        psi = rng.normal(size=(n, 3, 2)) + 1j * rng.normal(size=(n, 3, 2))
        psi[rng.random(n) < 0.25, 1:] = 0
        psi /= np.linalg.norm(psi, axis=(1, 2))[:, None, None]
        v = kernel @ w
        out = np.linalg.norm(psi, axis=2)
        child = kernel @ (w[:, None] * out)
        after = (kernel @ (w[:, None] * psi.reshape(n, -1))).reshape(psi.shape)
        loss = v**2 - np.sum(child**2, axis=1)
        var = v**2 - np.sum(np.abs(after)**2, axis=(1, 2))
        dist = np.sum((v[:, None] * out - child)**2, axis=1)
        comm = v[:, None, None] * psi - after
        square = np.sum(np.abs(comm)**2, axis=(1, 2))
        cross = np.sum((psi.conj() * comm).real, axis=(1, 2))
        p, q = w**2, v**2
        inc = chi((w[:, None] * out)**2, child**2).sum(axis=1) - chi(p, q)
        frac = np.divide(p, p+q, out=np.zeros(n), where=p+q > 0)
        assert np.all(loss >= -1e-12) and np.all(var >= loss - 1e-12)
        assert np.all(dist <= square + var + 1e-12)
        assert np.all(inc <= 16 * frac * dist + 3 * loss + 1e-12)
        assert np.all(inc <= 16 * w * cross + 3 * var + 1e-12)
        assert np.all(inc <= 16 * square + 19 * var + 1e-12)
        residual = max(residual, np.abs(square + var - 2 * v * cross).max())
    print(f"transcript_trials={trials} coordinates={n * trials} max_identity_error={residual:.4g}")


if __name__ == "__main__":
    norms_test([(), (0,)], [[0, 1]], 4, 120)
    norms_test([(), (0,), (1,)], [[0, 1, 2]], 9, 80)
    norms_test([(), (), (0, 1)], [[0, 2], [1]], 9, 80)
    diamond = norms_test([(), (0,), (0,), (1, 2)], [[0, 1, 3], [2]], 3, 120)
    one_step(diamond, 1000)
