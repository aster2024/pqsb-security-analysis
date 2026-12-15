"""Matrix identities for the address moment bound."""

import numpy as np


def adj(a):
    return a.conj().T


def norm2(a):
    return np.vdot(a, a).real


def optimum(a, d, t):
    # Restrict the minimizer to the positive singular spaces.
    ua, sa, va = np.linalg.svd(a, full_matrices=False)
    ud, sd, vd = np.linalg.svd(d, full_matrices=False)
    ma, md = sa > 1e-13, sd > 1e-13
    x, y = sa[ma][None, :], sd[md][:, None]
    k = (1 + t) * x * y / (x*x + t*y*y)
    return ud[:, md] @ (k * (vd[md] @ adj(va[ma]))) @ adj(ua[:, ma])


def loss(b, a, d, t):
    return norm2(b @ a - d) + t * norm2(adj(b) @ d - a)


def fit(a, t):
    d = np.vstack(a) / np.sqrt(2)
    return [optimum(x, d, t) for x in a]


def cost(b, a, t):
    d = np.vstack(a) / np.sqrt(2)
    return sum(loss(y, x, d, t) for x, y in zip(a, b))


def action(b, a):
    return np.vstack([adj(b[0]) @ b[1] @ a[1], adj(b[1]) @ b[0] @ a[0]])


def gram_entropy(x):
    v = np.linalg.eigvalsh(adj(x) @ x)
    v = v[v > 1e-14]
    return -np.sum(v * np.log(v))


def information(a):
    return (norm2(a) * np.log(2) + gram_entropy(np.vstack(a))
            - sum(gram_entropy(x) for x in a))


def integrated_loss(a):
    # Quadrature after the substitution z=t/(1+t).
    # Refine both endpoints to resolve small eigenvalues.
    d = np.vstack(a) / np.sqrt(2)
    r, w = np.polynomial.legendre.leggauss(128)
    h = (1-r)/2
    edge = h**3 / 2
    z = np.r_[edge, 1 - edge]
    weights = 0.75*w*h*h
    total = np.zeros_like(z)
    ev, v = np.linalg.eigh(adj(d) @ d)
    for x in a:
        eu, u = np.linalg.eigh(adj(x) @ x)
        for i, s in enumerate(eu):
            for j, b in enumerate(ev):
                s = 0.0 if s < 1e-14 else s
                b = 0.0 if b < 1e-14 else b
                if b == 0:
                    continue
                overlap = abs(np.vdot(u[:, i], v[:, j]))**2
                total += overlap * z * (s-b)**2 / (s*(1-z) + b*z)
    return np.dot(total, np.r_[weights, weights])


def split_solution(a, t):
    rows = a.shape[1]
    out = [np.zeros((2*rows, rows), dtype=complex) for _ in range(2)]
    for part in np.array_split(np.arange(rows), 2):
        lifted = np.r_[part, part+rows]
        for b, sol in enumerate(fit(a[:, part], t)):
            out[b][np.ix_(lifted, part)] = sol
    return out


def check(seed=103, trials=48):
    rng = np.random.default_rng(seed)
    residuals = dict(normal=0., square=0., entropy=0., order=0., split=0.)
    for case in range(trials):
        shape = (2, 3 + case % 5, 5 + case % 7)
        a = rng.normal(size=shape) + 1j*rng.normal(size=shape)
        if case % 3 == 1:
            a[0, 0] = a[0, 1]
            a[:, :, 0] = 1j*a[:, :, 1]
        if case % 3 == 2:
            a[1, :, 0::2] = 0.
            a[0, -1] = 0.
        a /= np.sqrt(norm2(a))
        d = np.vstack(a) / np.sqrt(2)
        t = rng.uniform(1., 2.)
        b = fit(a, t)
        residuals['entropy'] = max(residuals['entropy'],
                                   abs(integrated_loss(a) - information(a)))
        for y, x in zip(b, a):
            eq = y @ x @ adj(x) + t*d @ adj(d) @ y - (1+t)*d @ adj(x)
            residuals['normal'] = max(residuals['normal'], np.linalg.norm(eq))
            v = rng.normal(size=y.shape) + 1j*rng.normal(size=y.shape)
            gap = loss(y+v, x, d, t) - loss(y, x, d, t)
            err = gap - norm2(v @ x) - t*norm2(adj(v) @ d)
            residuals['square'] = max(residuals['square'], abs(err))
            assert np.linalg.norm(y, 2) <= 2
            order = (y @ x) @ adj(y @ x) - 8*d @ adj(d)
            residuals['order'] = max(residuals['order'], np.linalg.eigvalsh(order).max())

        blocks = np.array_split(a, 3, axis=2)
        assert abs(sum(cost(b, x, t) for x in blocks) - cost(b, a, t)) < 1e-12
        for part in blocks:
            c = fit(part, t)
            loc = split_solution(part, t)
            # Use the column minimizer on the right in each product difference.
            for alternative in (b, loc):
                gap = cost(alternative, part, t) - cost(c, part, t)
                err = norm2(action(alternative, part) - action(c, part))
                residuals['split'] = max(residuals['split'], -gap, err - 16*gap)
    print('cases', trials, 'residuals', residuals)
    assert max(residuals.values()) < 1e-9


if __name__ == "__main__":
    check()
