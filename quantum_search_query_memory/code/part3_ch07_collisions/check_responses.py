"""Finite checks for mean responses and search examples. Standard library only."""
import itertools
import math
import random


def grover(mask, n, r):
    v = [1 / math.sqrt(n)] * n
    for _ in range(r):
        v = [-x if (mask >> i) & 1 else x for i, x in enumerate(v)]
        t = 2 * sum(v) / n
        v = [t - x for x in v]
    return v


def dist(v, w):
    return sum((x - y) ** 2 for x, y in zip(v, w))


def grouped():
    print("grouped: k B rounds mass response response_with_position")
    for k, b in ((4, 4), (8, 4), (16, 4), (64, 8), (256, 16)):
        r = max(1, math.isqrt(k) // 4)
        v, w = grover(0, k, r), grover(1, k, r)
        angle = math.asin(1 / math.sqrt(k))
        assert math.isclose(dist(v, w), 4 * math.sin(r * angle)**2, abs_tol=1e-12)
        e = k * b / 2
        # Reading a nonzero difference makes the changed group orthogonal.
        print(k, b, r, e * w[0] ** 2, e * dist(v, w),
              e * (dist(v, w) + 2 * v[0] * w[0]))


def checksum():
    print("retained checksum: N r responses_by_basis_state")
    for n, r in ((16, 2), (32, 2), (64, 2), (64, 4)):
        m = r * r
        h, pool = list(range(r)), list(range(r, r + m))

        def run(x, a, b):
            diff = x
            for i, y in enumerate(a):
                if y >= n // 2:
                    diff ^= i + 1
            z = a[diff - 1] if 1 <= diff <= r else -1
            mask = sum((y == z) << j for j, y in enumerate(b))
            return (diff, z), grover(mask, m, r)

        def eta(x):
            u, v = run(x, h, pool)
            scores = []
            for y in range(n):
                val = 0
                for j in range(r + m):
                    a, b = h.copy(), pool.copy()
                    if j < r:
                        a[j] = y
                    else:
                        b[j - r] = y
                    t, w = run(x, a, b)
                    val += 2 if t != u else dist(v, w)
                scores.append(val)
            return math.sqrt(sum(z*z for z in scores) / n)

        print(n, r, [eta(x) for x in range(1 << r.bit_length())])


def rare():
    print("empty table: N rounds scalar_response probability")
    for n in (16, 32, 64, 256, 1024):
        r = math.isqrt(n) // 2
        p = math.isqrt(n) / n
        d = dist(grover(0, n, r), grover(1, n, r))
        print(n, r, n * d * math.sqrt(p), (1 - p) ** n)
    print("group search: B empty_probability unique_hit_probability address_mass_lower_bound")
    for b in (4, 8, 16, 32, 64, 128):
        t = math.ceil(math.sqrt(b))
        angle = math.asin(1 / math.sqrt(b))
        g = sum(math.sin((2*j + 1) * angle) ** 2 for j in range(t)) / t
        assert g >= 0.25
        c = math.ceil(math.log(100*b) / math.log(4/3))
        print(b, (1-1/b)**b, g, b * (1-1/b)**b * (1-b*(.75**c)) * g)


def degree():
    print("binary: n rounds degree max_M max_error max_ratio mean_M max_mean")
    for n in (4, 6, 8):
        tables = list(itertools.product((0, 1), repeat=n))
        for r in (1, 2):
            v = {x: grover(sum(h << i for i, h in enumerate(x)), n, r)
                 for x in tables}

            def response(x, i, y):
                z = list(x)
                z[i] = y
                return dist(v[x], v[tuple(z)])

            a = {x: [sum(response(x, i, y) for i in range(n)) for y in (0, 1)]
                 for x in tables}
            deg = max(sum(mask) for mask in tables if any(
                abs(sum(a[x][y] * (-1)**sum(i*j for i, j in zip(x, mask))
                        for x in tables)) > 1e-7 for y in (0, 1)))
            assert deg == 2*r - 1
            ms, errs, ratios = [], [], []
            for x in tables:
                total = energy = 0
                for i in range(n):
                    z = list(x)
                    z[i] ^= 1
                    for y in (0, 1):
                        u = (a[x][y]-a[tuple(z)][y])/2
                        total += response(x, i, y)*u/2
                        energy += u*u/2
                ms.append(sum(t*t for t in a[x])/2)
                errs.append(abs(total))
                ratios.append(abs(total)/max(1e-12, math.sqrt(2*energy*sum(a[x]))))
            assert max(ratios) <= 1 + 1e-10
            print(n, r, deg, max(ms), max(errs), max(ratios), sum(ms)/len(ms),
                  max(sum(vals)/2 for vals in a.values()))


def control():
    print("control sum: m modulus triples lower_bound")
    for m in (2, 4, 8):
        n = m*m
        counts = [0]*n
        for a, b in itertools.product(range(n), repeat=2):
            found = [(a+b+x) % n for x in range(n)]
            assert sorted(found) == list(range(n))
            for u in found:
                counts[u] += 1
        assert min(counts) == max(counts) == n*n
        d = 4*math.sin((m//2)*math.asin(1/m))**2
        print(m, n, sum(counts), n*d*(1-1/n)**n)


def random_sets():
    print("dictionary: B N empty_groups hits max_suffix_count candidate_rms candidate_mean")
    for b in (2, 4, 8, 16, 32, 64):
        k = b
        # Smaller finite instances than the asymptotic M = B**5 family.
        m = 32*b*b
        n = b*m
        rng = random.Random(b)
        tags = [rng.randrange(b) for _ in range(m)]
        pool = [rng.randrange(n) for _ in range(16*k*b)]

        def hit(z):
            return tags[z//b] == z % b

        good = [i for i in range(16*k) if
                not any(hit(pool[i*b+j]) for j in range(b))]
        assert len(good) >= k
        d = 4*math.sin((b//2)*math.asin(1/b))**2
        mult = max(sum(z % b == t for z in pool) for t in range(b))
        print(b, n, len(good), sum(map(hit, pool)), mult, d*b**1.5, d*b)


if __name__ == "__main__":
    grouped()
    checksum()
    rare()
    degree()
    control()
    random_sets()
