"""Exact identities on three rows after four queries."""
from fractions import Fraction as Q
from itertools import permutations, product

N, T = 3, 4
I = range(N)
pairs = list(permutations(I, 2))
tables = list(product(I, repeat=N))
zero = (0,) * N


def plus(*vectors):
    return tuple(map(sum, zip(*vectors))) if vectors else zero


def sub(u, v):
    return tuple(x - y for x, y in zip(u, v))


def dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def sq(u):
    return dot(u, u)


def select(v, *rows):
    return tuple(v[i] if i in rows else 0 for i in I)


def replace(h, y, *rows):
    return tuple(y if i in rows else h[i] for i in I)


def gate(h, t, v):
    # Phase oracle followed by the reflection 2J/3-I.
    w = tuple(-x if h[i] == (i * (t + 1) + t * t) % N else x
              for i, x in enumerate(v))
    return tuple(2 * Q(sum(w), 3) - x for x in w)


def run(h, deleted=()):
    states = [(Q(1, 3), Q(2, 3), Q(2, 3))]
    for t in range(T):
        v = states[-1]
        states.append(gate(h, t, sub(v, select(v, *deleted))))
    return states


F = {h: run(h) for h in tables}
assert all(sq(v) == 1 for states in F.values() for v in states)
times = range(T + 1)
M0 = M1 = M2 = 0
for h in tables:
    d = {i: [sub(x, y) for x, y in zip(F[h], run(h, (i,)))] for i in I}
    lhs = rhs = 0
    for i, j in pairs:
        deleted = run(h, (i, j))
        g = [plus(d[i][t], d[j][t], sub(deleted[t], F[h][t])) for t in times]
        lhs += sq(g[T]) + sum(sq(select(v, i, j)) for v in g[:-1])
        rhs += sum(d[j][t][i]**2 + d[i][t][j]**2 for t in range(T))
        # Count paths directly, independently of the coefficient recurrence.
        coeff = [[zero] * (T + 1) for t in times]
        for t in range(1, T + 1):
            for path in product(I, repeat=t):
                if i not in path or j not in path:
                    continue
                first_pair = max(path.index(i), path.index(j))
                k = sum(p in (i, j) for p in path[first_pair:])
                v = F[h][0]
                for step, p in enumerate(path):
                    v = gate(h, step, select(v, p))
                coeff[t][k] = plus(coeff[t][k], v)
            assert plus(*coeff[t]) == g[t]
        energy = sum((d[j][t][i] - g[t][i])**2 + (d[i][t][j] - g[t][j])**2
                     for t in range(T))
        assert sum(map(sq, coeff[T])) == energy
        for k in range(1, T + 1):
            assert sum(sq(select(coeff[t][k], i, j)) for t in range(T)) == sum(
                sq(coeff[T][l]) for l in range(k + 1, T + 1))
            if h[i] == h[j]:
                p = Q(N, len(tables)) * sq(coeff[T][k])
                M0 += p
                M1 += k * p
                M2 += k * k * p
    assert lhs == rhs <= T * (T - 1)
assert M0 <= 4 * T * (T - 1)


def avg(h, rows):
    values = [F[g][-1] for g in tables if all(g[i] == h[i] or i in rows for i in I)]
    return tuple(x / len(values) for x in plus(*values))


# Row averages give both inner products. The support expansion gives D_+.
Z1 = Z2 = A = NC2 = Dplus = B2 = mixed = 0
for h in tables:
    support = {}
    for mask in range(1 << N):
        rows = {i for i in I if mask & (1 << i)}
        support[mask] = sub(avg(h, set(I) - rows), plus(
            *(v for old, v in support.items() if old & mask == old)))
        Dplus += len(rows) * (len(rows) + 1) * sq(support[mask]) / len(tables)
    assert plus(*support.values()) == F[h][-1]
    for i, j in pairs:
        u, v, w = avg(h, {i}), avg(h, {j}), avg(h, {i, j})
        both = sub(plus(F[h][-1], w), plus(u, v))
        A += sq(both) / len(tables)
        if h[i] == h[j]:
            p = Q(N, len(tables))
            Z1 += p * dot(plus(sub(u, w), sub(v, w)), both)
            Z2 += p * dot(w, both)
            NC2 += p * sq(both)
    for y in I:
        changed = {i: replace(h, y, i) for i in I}
        single = {i: sub(F[changed[i]][T], avg(h, {i})) for i in I}
        B2 += sq(plus(*single.values())) / (N * len(tables))
        for i in I:
            hi = changed[i]
            K = zero
            R = [zero] * (T + 1)
            a_energy = 0
            for t in range(T):
                l = c = exact = zero
                for j in I:
                    if j == i:
                        continue
                    hj, hij = changed[j], replace(hi, y, j)
                    l = plus(l, sub(F[hj][t], F[h][t]))
                    v = sub(F[hij][t], F[hj][t])
                    c = plus(c, sub(gate(hj, t, v), gate(h, t, v)))
                    exact = plus(exact, sub(plus(F[hij][t+1], F[h][t+1]),
                                            plus(F[hi][t+1], F[hj][t+1])))
                a = sub(gate(hi, t, l), gate(h, t, l))
                K = plus(gate(hi, t, K), a, c)
                assert K == exact
                a_energy += sq(a)
                new = [zero] * (T + 1)
                new[1] = a
                for k in range(1, t + 1):
                    part = select(R[k], i)
                    new[k] = plus(new[k], gate(hi, t, sub(R[k], part)))
                    new[k+1] = gate(hi, t, part)
                R = new
                assert sum(map(sq, R)) == a_energy
            mixed += dot(single[i], K) / (N * len(tables))
assert NC2 == Dplus - 2 * (B2 + Z1 + Z2)
assert mixed == Z1 / 2 - A
print("tables", len(tables), "ordered pairs", len(pairs), "replacement labels", N)
print("Z1", Z1, "Z2", Z2, "NC^2", NC2, "Z1/2-A", mixed)
print("M0", M0, "M1", M1, "M2", M2)
print("all identities passed")
