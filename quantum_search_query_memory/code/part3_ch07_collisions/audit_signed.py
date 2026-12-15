"""Exact checks of the two signed sums by interpolation and direct projection."""
from fractions import Fraction as Fr
from itertools import permutations, product
from functools import lru_cache
from math import comb


def add(*xs):
    return tuple(map(sum, zip(*xs)))


def mul(k, x):
    return tuple(k*a for a in x)


def diff(x, y):
    return tuple(a-b for a, b in zip(x, y))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def sq(x):
    return dot(x, x)


def mv(m, x):
    return tuple(dot(row, x) for row in m)


def adj(m):
    return tuple(zip(*m))


def mm(a, b):
    return tuple(mv(adj(b), row) for row in a)


def change(h, i, y):
    return tuple(y if j == i else v for j, v in enumerate(h))


def run(n, T):
    # Integer numerators at cut t have common denominator q**(t+1).
    I = range(n)
    tim = range(T)
    table = list(product(I, repeat=n))
    pairs = list(permutations(I, 2))
    q = 3 if n == 3 else 2
    seed = (1, 2, 2) if n == 3 else (1, -1, 1, 1)
    zero = (0,)*n
    eye = tuple(tuple(int(i == j) for j in I) for i in I)
    base = tuple(tuple(2-3*x for x in row) for row in eye) if n == 3 else (
        (1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))

    def active(t, i):
        return n == 3 or (i+t) % 4 != 0

    def sign(h, t, i):
        if n == 3:
            return (-1)**(h[i] == (i*t+i+t**2) % 3)
        return (-1)**(active(t, i) and (h[i]+i+t*i) % 4 in (0, 1))

    def proj(x, t, *J):
        return tuple(x[i] if i in J and active(t, i) else 0 for i in I)

    V = {h: [adj(tuple(mul(sign(h, t, i), col)
                      for i, col in enumerate(adj(base)))) for t in tim] for h in table}
    F = {}
    for h in table:
        F[h] = [seed]
        for t in tim:
            F[h].append(mv(V[h][t], F[h][t]))
            assert sq(F[h][-1]) == q**(2*t+4)

    # Apply tensor row projections directly, including all other coordinates.
    def mean(v, i):
        out = {}
        for h in table:
            if h[i] == 0:
                fibre = [change(h, i, y) for y in I]
                total = add(*(v[g] for g in fibre))
                assert all(a % n == 0 for a in total)
                for g in fibre:
                    out[g] = tuple(a//n for a in total)
        return out

    def minus(x, y):
        return {h: diff(x[h], y[h]) for h in table}

    scale = n**n
    den = q**(T+1)
    norm = len(table)*den**2
    full = {h: mul(scale, F[h][-1]) for h in table}
    P = [mean(full, i) for i in I]
    Q = [minus(full, p) for p in P]
    A = Z1 = Z2 = NC = B = Kdot = E = 0
    for i in I:
        E += sum(map(sq, Q[i].values()))
        for j in I:
            if i == j:
                continue
            c = mean(Q[i], j)
            d = minus(Q[i], c)
            p = mean(P[i], j)
            A += sum(map(sq, d.values()))
            for h in table:
                # Replace i by H_j. The untouched table remains uniform.
                w = change(h, i, h[j])
                Z1 += 2*dot(c[w], d[w])
                Z2 += dot(p[w], d[w])
                NC += sq(d[w])
    for h, y in product(table, I):
        one = [change(h, i, y) for i in I]
        B += sq(add(*(Q[i][one[i]] for i in I)))
        for i in I:
            hi = one[i]
            rest = [j for j in I if i != j]
            two = {j: change(hi, j, y) for j in rest}

            def K(t):
                return add(*(diff(diff(F[two[j]][t], F[one[j]][t]),
                                  diff(F[hi][t], F[h][t])) for j in rest))

            # Evaluate the injection polynomial at z=0,...,T. Recover coefficients by
            # Lagrange interpolation at the end, with no path enumeration.
            vals = [zero]*(T+1)
            energy = 0
            for t in tim:
                old, new = V[h][t], V[hi][t]
                L = add(*(diff(F[one[j]][t], F[h][t]) for j in rest))
                a = diff(mv(new, L), mv(old, L))
                c = zero
                for j in rest:
                    x = diff(F[two[j]][t], F[one[j]][t])
                    c = add(c, diff(mv(V[one[j]][t], x), mv(old, x)))
                assert K(t+1) == add(mv(new, K(t)), a, c)
                energy = q*q*energy+sq(a)
                vals = [add(mv(new, add(v, mul(z-1, proj(v, t, i)))), mul(z, a))
                        for z, v in enumerate(vals)]
            coeff = [zero]*(T+1)
            for z, v in enumerate(vals):
                poly, div = [1], 1
                for u in range(T+1):
                    if u != z:
                        poly = add([0]+list(poly), mul(-u, list(poly)+[0]))
                        div *= z-u
                coeff = [add(w, mul(Fr(p, div), v)) for w, p in zip(coeff, poly)]
            assert coeff[0] == zero and sum(map(sq, coeff)) == energy
            Kdot += dot(Q[i][hi], K(T))*scale
    assert 2*Kdot == n*(Z1-2*A)
    assert NC*n == n*(A+2*E-2*Z1-2*Z2)-2*B

    # Split amplitudes by the two visited bits. For mask 3 also keep the
    # number of visits since completion. Work at one common final scale.
    M = [0, 0, 0]
    Xi = U = W = 0
    for h in table:
        S = [eye]*(T+1)
        for t in reversed(tim):
            S[t] = mm(S[t+1], V[h][t])
        charge = arrivals = rhs6 = 0
        for i, j in pairs:
            state = {(0, 0): seed}
            flow = [0]*(T+1)
            injections = []
            g_mass = cross = outflux = 0
            for t in tim:
                assert add(*state.values()) == F[h][t]
                g = add(zero, *(v for (mask, k), v in state.items() if mask == 3))
                src = add(proj(state.get((1, 0), zero), t, j),
                          proj(state.get((2, 0), zero), t, i))
                hit = proj(g, t, i, j)
                factor = q**(2*(T-t))
                arrivals += factor*sq(src)
                rhs6 += factor*sq(add(src, hit))
                charge += factor*sq(add(src, hit))
                g_mass += factor*sq(src)
                cross += factor*dot(src, hit)
                outflux += factor*sq(hit)
                # Independently evaluate the strictly lower triangular Gram action.
                hist = add(zero, *injections)
                pulled = proj(mv(adj(S[t]), hist), t, i, j)
                assert pulled == mul(factor, hit)
                injections.append(mv(S[t], src))
                nxt = {}
                for (mask, k), v in state.items():
                    flow[k] += factor*sq(proj(v, t, i, j)) if mask == 3 else 0
                    for a in I:
                        bit = ((a == i)+2*(a == j))*active(t, a)
                        updated = mask | bit
                        key = (updated, k+int(updated == 3 and bit != 0))
                        nxt[key] = add(nxt.get(key, zero), mul(v[a], adj(V[h][t])[a]))
                state = nxt
            levels = [state.get((3, k), zero) for k in range(T+1)]
            final = add(*levels)
            assert final == add(*injections)
            assert sq(final) == g_mass+2*cross
            assert g_mass == sum(map(sq, levels))
            for k in range(1, T+1):
                assert flow[k] == sum(sq(v) for l, v in enumerate(levels) if l > k)
            charge -= sq(final)+outflux
            if h[i] == h[j]:
                Xi += n*cross
                U += n*sq(final)
                W += n*outflux
                for p in range(3):
                    M[p] += n*sum(k**p*sq(v) for k, v in enumerate(levels))
        assert charge == 0 and rhs6 <= T*(T-1)*den**2
        assert arrivals <= 4*T*(T-1)*den**2
    assert U == M[0]+2*Xi and M[0] <= 4*T*(T-1)*norm
    assert U <= T*M[0] and W <= T*(M[1]-M[0])
    # Square the comparison of the two norms twice, only if the residual is positive.
    nc = Fr(NC, scale**2)
    assert max(0, nc+U-9*T*(T-1)*norm)**2 <= 4*nc*U
    print('N,T', n, T, 'tables', len(table), 'pairs', len(pairs), 'y', n)
    print('Z1 Z2 NC2 mixed', *(Fr(x, scale**2*norm) for x in (Z1, Z2, NC, Fr(Kdot, n))))
    print('M0 M1 M2 U Xi W', *(Fr(x, norm) for x in M+[U, Xi, W]))


def sharp(m):
    """Exact kernel of two terminal states for the one-group example, r=m.

    Sum over the equality patterns of the resampled labels. For each pattern,
    integrate all unexposed search rows by their four possible mark pairs.
    """
    d = 4*m*m
    n = m*d
    amp = []
    for k in range(d+1):
        no = yes = 1
        for step in range(m):
            twice = 2*((d-k)*no-k*yes)
            no, yes = twice-d*no, twice+d*yes
        assert (d-k)*no*no+k*yes*yes == d**(2*m+1)
        amp.append((no, yes))

    @lru_cache(None)
    def kernel(left, right, common, fixed):
        # Order: 00, 01, 10, 11. fixed contains the known search rows.
        p = (n-left-right+common, right-common, left-common, common)
        rows = d-sum(fixed)
        total = 0
        for both in range(rows+1 if p[3] else 1):
            a = rows-both
            outer = comb(rows, both)*p[3]**both
            for only_l in range(a+1 if p[2] else 1):
                b = a-only_l
                mid = outer*comb(a, only_l)*p[2]**only_l
                for only_r in range(b+1 if p[1] else 1):
                    w = mid*comb(b, only_r)*p[1]**only_r*p[0]**(b-only_r)
                    x, y, z, t = add(fixed, (b-only_r, only_r, only_l, both))
                    l0, l1 = amp[z+t]
                    r0, r1 = amp[y+t]
                    total += w*(l0*(x*r0+y*r1)+l1*(z*r0+t*r1))
        return Fr(total, n**rows*d**(2*m+1))

    def sizes(length):
        ways = {0: 1}
        for _ in range(length):
            ways = {k: k*ways.get(k, 0)+(n-k+1)*ways.get(k-1, 0)
                    for k in range(1, len(ways)+2)}
            ways = {k: v for k, v in ways.items() if v}
        assert sum(ways.values()) == n**length
        return [(k, Fr(v, n**length)) for k, v in ways.items()]

    def draws(k, length, seq=(), count=1):
        if len(seq) == length:
            yield seq, count
            return
        for x in range(k):
            yield from draws(k, length, seq+(x,), count)
        yield from draws(k+1, length, seq+(k,), count*(n-k))

    rho = sum(prob*(1-kernel(k, k, k, (0, 1, 0, 0))) for k, prob in sizes(m-1))
    assert 0 < rho <= 2
    # Matrix indices correspond to f, P_i f, P_j f, P_i P_j f.
    def entries(a, u):
        gram = [[0]*4 for _ in range(4)]
        for k, prob in sizes(m-a):
            known = set(range(k))
            for x in range(4):
                for y in range(x, 4):
                    bits = [x & 1, x & 2, y & 1, y & 2]
                    length = 1+sum(map(bool, bits))
                    weighted = 0
                    for vals, weight in draws(k, length):
                        it = iter(vals)
                        same = next(it)
                        v = [next(it) if b else same for b in bits]
                        left = known.union(v[l] for l in range(a))
                        right = known.union(v[2+l] for l in range(a))
                        trace = sum(v[l] != v[2+l] for l in range(a))
                        flags = [0]*4
                        for l in range(a, 2):
                            flags[2*(v[l] in left)+(v[2+l] in right)] += 1
                        weighted += weight*u**trace*kernel(
                            len(left), len(right), len(left & right), tuple(flags))
                    gram[x][y] += prob*weighted/n**length
                    gram[y][x] = gram[x][y]
        assert gram[0][0] == 1
        mixed = mv(gram, (1, -1, -1, 1))
        return (dot((0, 1, 1, -2), mixed), mixed[3], dot((1, -1, -1, 1), mixed))

    print('one group, m=r', m, 'N', n, 'rho', float(rho))
    for u in [Fr(0), Fr(1, 2), Fr(1)]:
        aa, ab, bb = entries(2, u), entries(1, u), entries(0, u)
        z1, z2, nc = add(mul(m*(m-1), aa), mul(2*m*d, ab), mul(d*(d-1), bb))
        assert 0 <= nc and 2*(z1+z2) <= 3*m*(3*m+1)
        print('u', u, 'Z1/N Z2/N NC2/N', *(float(x/n) for x in (z1, z2, nc)),
              'errors divided by b', float((z1+2*n*(1-u)*rho)/d), float((z2+2*n*u*rho)/d))


if __name__ == '__main__':
    run(3, 4)
    run(4, 4)
    sharp(2)
    sharp(4)
