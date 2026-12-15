"""Finite checks for serial XOR queries on single-sink hash graphs."""
from itertools import permutations, product
from math import sqrt
import numpy as np


# Vertex g-1 is the sink. Each tuple lists parents in address order.
GRAPHS = {
    "point": ((),),
    "edge": ((), (0,)),
    "merge": ((), (), (0, 1)),
    "chain4": ((), (0,), (1,), (2,)),
    "diamond": ((), (0,), (0,), (1, 2)),
    "star": ((), (), (), (0, 1, 2)),
    "skip": ((), (0,), (0, 1), (0, 1, 2)),
    "bow": ((), (), (0, 1), (0, 1), (2, 3)),
}
R = (1 - sqrt(2)) / (1 + sqrt(2))
T = sqrt(1 - R*R)


def block_norms(graph):
    # M=4, target {0}. Enumerate all internal label assignments.
    l = len(graph)-1
    d = 4**l
    rows = np.array(list(product(range(4), repeat=l)), dtype=int)
    a = sqrt(3/8)
    c = 1/(l+a)
    H = a*np.eye(d)
    for v in range(l):
        descendants = {v}
        for u in range(v+1, l):
            if descendants.intersection(graph[u]):
                descendants.add(u)
        E = np.array([[1.]])
        for j in range(l):
            E = np.kron(E, np.full((4, 4), 0.25) if j in descendants else np.eye(4))
        H += E
    H *= c
    assert np.max(abs(H.sum(axis=1)-1)) < 1e-13
    # All addresses are equivalent by relabeling parents. Nontrivial
    # Walsh characters are equivalent by a linear change of coordinates.
    internal = sink = 0.
    A = np.kron(H, np.ones((1, 3))/sqrt(3))
    for u, parents in enumerate(graph):
        hit = np.all(rows[:, list(parents)] == 0, axis=1)
        for bg in (-1, 1):
            if u < l:
                sign = np.where(hit, 1-2*(rows[:, u] % 2), bg)
                comm = (sign[:, None]-sign[None, :])*H
                internal = max(internal, np.linalg.norm(comm, 2))
            else:
                good = np.where(hit, 1, bg)
                bad = np.where(hit[:, None], [-1, 1, -1], bg).ravel()
                comm = (good[:, None]-bad[None, :])*A
                sink = max(sink, np.linalg.norm(comm, 2))
    bound = c*(1+2*l)
    assert max(internal, sink) <= bound+1e-12
    return internal, sink, bound


def reduced(l, f):
    # Bad then good. Within each class F_0,...,F_{l-1}, B_l,...,B_1, C0, [Ch].
    n = 2*l+2
    m = 2*n-1
    U = np.zeros((m, m))
    D = np.array([[1-2*f, 2*sqrt(f*(1-f))], [2*sqrt(f*(1-f)), 2*f-1]])
    V = np.zeros((m, 2))
    for j, start in enumerate((0, n)):
        sig = 2*j-1
        z = start+2*l
        incoming = z+1-j
        if j == 0:
            U[z+1, z] = -1
        if l:
            for i in range(l-1):
                U[start+i+1, start+i] = U[start+l+i+1, start+l+i] = 1
            U[np.ix_([start+l, z], [start+l-1, incoming])] = [[-R, -T], [T, -R]]
            U[[0, n], z-1] = D[:, j]
        else:
            U[[0, n], incoming] = -D[:, j]
        V[start:start+l, j] = 1
        V[start+l:z, j] = -sig
        V[z, j] = T/(1+R*sig) if l else 1
        if j == 0:
            V[z+1, j] = -V[z, j]
        V[:, j] /= np.linalg.norm(V[:, j])
    assert np.linalg.norm(U.T @ U-np.eye(m)) < 1e-13
    if f == 0:
        assert np.linalg.norm(U@V-V) < 1e-13
        assert np.linalg.matrix_rank(U-np.eye(m), tol=1e-10) == m-2
    # Actual preparation. On good rows the Ch branch has a residual flag.
    init = sqrt(1-f)*V[:, 0]
    init[n:] = sqrt(f)*V[:n-1, 0]
    flag_sq = f*V[n-1, 0]**2
    assert abs(init @ init+flag_sq-1) < 1e-13
    return U, init, flag_sq, n


def direct(graph, order, tables, good, steps):
    # Sparse simulation with real row indices, labels, and XOR erasure.
    l = len(order)
    N = len(tables)
    state = {}
    flag_sq = 0.
    def query(i, u, prefix):
        labels = dict(zip(order, prefix))
        return tables[i][u][tuple(labels[v] for v in graph[u])]
    for i in range(N):
        pref = ()
        unit = 1/sqrt(N*(2*l+sqrt(2) if l else 2))
        for u in order:
            state[i, 'F', pref, 0] = unit
            pref += (query(i, u, pref),)
            state[i, 'B', pref, 0] = unit
        c = unit*(T/(1-R) if l else 1)
        state[i, 'C', pref, 0] = c
        h = query(i, l, pref) ^ 1
        if h:
            state[i, 'C', pref, h] = -c
        else:
            flag_sq += c*c
    probs = []
    for step in range(steps+1):
        assert abs(sum(x*x for x in state.values())+flag_sq-1) < 1e-12
        probs.append(flag_sq + sum(x*x for key, x in state.items() if good[key[0]]))
        if step == steps:
            break
        nxt = {}
        def put(key, x):
            nxt[key] = nxt.get(key, 0.)+x
        root = np.zeros(N)
        for (i, ch, pref, y), x in state.items():
            r = len(pref)
            if ch == 'F':
                out = pref+(query(i, order[r], pref),)
                if r+1 < l:
                    put((i, 'F', out, 0), x)
                else:
                    put((i, 'B', out, 0), -R*x)
                    put((i, 'C', out, 0), T*x)
            elif ch == 'B':
                erased = pref[-1] ^ query(i, order[r-1], pref[:-1])
                assert erased == 0
                if r == 1:
                    root[i] += x
                else:
                    put((i, 'B', pref[:-1], 0), x)
            else:
                out = y ^ query(i, l, pref) ^ 1
                if out:
                    put((i, 'C', pref, out), -x)
                elif l:
                    put((i, 'B', pref, 0), -T*x)
                    put((i, 'C', pref, 0), -R*x)
                else:
                    root[i] -= x
        for i, x in enumerate(2*root.mean()-root):
            put((i, 'F' if l else 'C', (), 0), x)
        state = nxt
    return np.array(probs)


def test_orders(graph):
    rng = np.random.default_rng(20261212)
    l = len(graph)-1
    steps = 40
    N = 17
    tables = []
    good = []
    for i in range(N):
        row = [{a: int(rng.integers(4)) for a in product(range(4), repeat=len(pa))}
               for pa in graph]
        tables.append(row)
        values = []
        for u, pa in enumerate(graph):
            values.append(row[u][tuple(values[v] for v in pa)])
        good.append(values[-1] == 1)
    assert 0 < sum(good) < N
    U, x, flag_sq, n = reduced(l, sum(good)/N)
    expected = []
    for step in range(steps+1):
        expected.append(x[n:] @ x[n:]+flag_sq)
        x = U @ x
    errors = []
    for order in permutations(range(l)):
        if all(order.index(v) < order.index(u) for u in order for v in graph[u]):
            actual = direct(graph, order, tables, good, steps)
            errors.append(np.max(abs(actual-expected)))
    assert max(errors) < 1e-12
    return sum(good), len(errors), max(errors)


if __name__ == '__main__':
    print('graph g internal sink upper hits/17 orders max_abs_error')
    for name, graph in GRAPHS.items():
        a, b, h = block_norms(graph)
        hits, count, error = test_orders(graph)
        print(f'{name:8s} {len(graph)} {a:.8f} {b:.8f} {h:.8f} {hits}/17 {count} {error:.3e}')
    print('g limit  P/(Q^2 f) for q=64,4096,262144  f=q^-4  Q=q+g')
    for g in range(1, 6):
        reduced(g-1, 0.)
        data = []
        for q in (64, 4096, 262144):
            f = q**(-4)
            U, x, flag_sq, n = reduced(g-1, f)
            y = np.linalg.matrix_power(U, q) @ x
            data.append((y[n:] @ y[n:]+flag_sq)/((q+g)**2*f))
        limit = 1/(g-1+1/sqrt(2))**2
        assert abs(data[-1]/limit-1) < 1e-4
        print(g, *(f'{v:.9f}' for v in [limit]+data))
