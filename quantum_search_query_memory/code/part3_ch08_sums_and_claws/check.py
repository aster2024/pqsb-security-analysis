"""Exact finite tests for the paper. Run with Python 3.10 or newer."""
from fractions import Fraction as Rat
from itertools import product, combinations
from decimal import Decimal, localcontext
from math import prod


class Radical:
    """Exact arithmetic in Q(sqrt(2))."""
    def __init__(self, a, b=0):
        if isinstance(a, Radical):
            self.a, self.b = a.a, a.b
        else:
            self.a, self.b = Rat(a), Rat(b)

    def __add__(self, y):
        y = Radical(y)
        return Radical(self.a + y.a, self.b + y.b)

    __radd__ = __add__

    def __neg__(self):
        return Radical(-self.a, -self.b)

    def __sub__(self, y):
        return self + (-y)

    def __rsub__(self, y):
        return y + (-self)

    def __mul__(self, y):
        y = Radical(y)
        return Radical(self.a*y.a + 2*self.b*y.b, self.a*y.b + self.b*y.a)

    __rmul__ = __mul__

    def __truediv__(self, y):
        y = Radical(y)
        norm = y.a*y.a - 2*y.b*y.b
        return self * Radical(y.a/norm, -y.b/norm)

    def __rtruediv__(self, y):
        return Radical(y) / self

    def __eq__(self, y):
        diff = self - y
        return diff.a == diff.b == 0

    def __gt__(self, y):
        diff = self - y
        a, b = diff.a, diff.b
        if a >= 0 and b >= 0:
            return a + b > 0
        if a <= 0 and b <= 0:
            return False
        return (a > 0) == (a*a > 2*b*b)

    def __str__(self):
        with localcontext() as ctx:
            ctx.prec = 25
            def dec(r):
                return Decimal(r.numerator) / Decimal(r.denominator)
            return str(dec(self.a) + dec(self.b)*Decimal(2).sqrt())


def current_exponents():
    root = Radical(0, 1)
    fixed = 2 - root
    inputs = (1, Rat(2, 3), Rat(3, 5), fixed)
    expected = ((Rat(2, 3), Rat(2, 3), Rat(1, 4)),
                (Rat(3, 5), Rat(4, 5), Rat(2, 7)),
                (Rat(10, 17), Rat(14, 17), Rat(7, 24)),
                (fixed, 2*root-2, 1-1/root))
    for u, (a0, b0, threshold) in zip(inputs, expected):
        u = Radical(u)
        a = 1/(2-u/2)
        b = 1-a*u/2
        v = 2-u
        assert 1+a*(u/2-1) == a
        assert 1+v/2+(1-a)*(u/2-1) == 2-a
        assert v/2-(a*u/2)*(u/2-1) == b == 2*(1-a)
        assert (a, b) == (a0, b0)
        assert (1-a)/(a+b) == threshold
        assert (1-a)/(3*b) == Rat(1, 6) and (1-a)/(4*b) == Rat(1, 8)
        alpha = (2-u)/4
        t, s, n = 7+2*alpha, 3*alpha+v/2, 3+alpha
        assert s == 5*alpha
        assert 3*t/7+s/28 > n and Radical(Rat(4, 9)) > n/t
        assert (n-3*t/7)/s == Rat(1, 35)
        print("Block power, space power, comparison threshold:", a, b, threshold)
        # Coefficients of T, s, log, N and L after balancing the two terms.
        left = (0, 3, 6, 0, 2)
        right = (Rat(3, 2), alpha, Rat(3, 2), Rat(-1, 2), -alpha)
        ratio = (2, 0, 0, -1, 0)
        powers = tuple(alpha*i+2*j+(2+alpha)*k
                       for i, j, k in zip(left, right, ratio))
        assert powers == (t, s, 6*alpha+3, -n, 0)
    assert 1+a+b == 1+root and 2+a-b == 6-3*root
    assert 4/b == 2*(root+1)
    # Divide the matching bound by tau^3 min(K,S), or by tau^(8/3) S.
    assert 1+a == 3-root and a+b == root and b-1 == 2*root-3
    assert (1-a)/b == Rat(1, 2) and b/2 == root-1
    assert a/b == 1/root and Rat(1, 2)-threshold/root == threshold
    assert Radical(1) > b and 2+a-Rat(8, 3) == Rat(4, 3)-root
    cutoff = (Rat(8, 3)-2-a)/(a+b)
    assert cutoff == 1-2*root/3
    assert Rat(13, 5) - (2+a) == Rat(8, 5) - (1+a) == root - Rat(7, 5)
    assert root > Rat(7, 5)
    for d in range(3, 33):
        query = Rat(d, d+1)
        assert (d-(d+a)*query)/b == Rat(d, 2*(d+1))
        assert (1-(d+a)/(d+1))/b == Rat(1, 2*(d+1))
    assert alpha == root/4 and s/t == 5*root/(28+2*root)
    assert s/t > Rat(1, 6) and n/t == Rat(3, 7)+(s/t)/35
    assert 6*7 - 2*3 == 36
    assert (13-5*Rat(1, 35))/30 == Rat(3, 7)
    assert (13-30*Rat(3, 7))/5 == Rat(1, 35)
    assert Rat(5, 30) == Rat(1, 6) and Rat(4, 30) == Rat(2, 15)
    print("Bounded K threshold: 1/2. Threshold for tau^(8/3) S:", cutoff)
    assert Rat(25, 56) > Rat(4, 9)
    assert Rat(30*3, 7)+Rat(5, 28)-13 == Rat(1, 28)
    assert 4-Rat(60, 7) == Rat(-32, 7)
    for name, value, floor in (
            ("Single pair", 1/(2+a), 386729540169),
            ("3-SUM search", 1/(3+a), 278878850537),
            ("3-SUM decision", 3/(3+a), 836636551613),
            ("Triple collision gain", s/t, 229368426201),
            ("Triple collision", n/t, 435124812177)):
        print(name, value)
        assert value > Rat(floor, 10**12) and Radical(Rat(floor+1, 10**12)) > value


def sum_table():
    """Derive the two endpoint rows from the power of the size parameter."""
    from pathlib import Path
    rows = []
    for task, symbol, scale in (("Search", "N", 1), ("Decision", "n", 3)):
        query = Rat(scale, 4)
        space = Rat(scale, 8)
        a = 2-Radical(0, 1)
        assert (scale-(3+a)*query)/(2*(1-a)) == space
        rows.append(rf"{task} & ${symbol}$ & $O({symbol}^{{{query}}})$ & "
                    rf"$\widetilde\Omega({symbol}^{{{space}}})$ & "
                    rf"${symbol}^{{{scale}/(5-\sqrt2)-o(1)}}$\\")
    body = "\n".join(rows)
    source = Path(__file__).resolve().parents[2] / "parts" / "ch08.tex"
    assert body in source.read_text(encoding="utf-8")
    return body


def hash_partitions():
    # Group functions by exact equality pattern. Verify each probability
    # and interpolate the polynomial at zero using positive grid points.
    from collections import Counter
    count = 0
    for size in range(1, 6):
        grid = [Rat(1, m) for m in range(1, size+2)]
        def pattern(w):
            return tuple(w.index(i) for i in w)
        counts = [Counter(pattern(w) for w in product(range(m), repeat=size))
                  for m in range(1, size+2)]
        for partition in counts[-1]:
            j = len(set(partition))
            at_zero = 0
            for x, frequencies in zip(grid, counts):
                value = frequencies[partition]*x**size
                assert value == x**(size-j)*prod(1-i*x for i in range(j))
                at_zero += value*prod(y/(y-x) for y in grid if x != y)
                count += 1
            assert at_zero == int(j == size)
    print("Hash partition probabilities:", count)


def conditioning():
    """Check the two conditional laws and the proper marginals by counting."""
    from collections import Counter
    n, d, modulus = 6, 3, 4
    rows = tuple(range(n))
    sets = tuple(combinations(rows, d))
    outside = {D: tuple(i for i in rows if i not in D) for D in sets}
    counts = Counter()
    for table in product(range(modulus), repeat=n):
        solutions = {D for D in sets if sum(table[i] for i in D) % modulus == 0}
        admissible = {D for D in sets if outside[D] not in solutions}
        planted = admissible & solutions
        if len(solutions) == 0:
            assert len(admissible) == len(sets) and not planted
        elif len(solutions) == 1:
            assert planted == solutions
        counts[len(solutions)] += 1
    assert sum(counts.values()) == 4096 and (counts[0], counts[1]) == (149, 40)
    print("Tables, no solution, unique solution:", sum(counts.values()), counts[0], counts[1])
    for d, modulus, target in ((3, 4, 0), (3, 27, 5), (4, 6, 1)):
        inside = [x for x in product(range(modulus), repeat=d)
                  if sum(x) % modulus == target]
        for k in range(d):
            for J in combinations(range(d), k):
                freq = Counter(tuple(x[i] for i in J) for x in inside)
                assert len(freq) == modulus**k
                assert set(freq.values()) == {modulus**(d-k-1)}
        print("Proper marginal counts checked for arity, modulus, target:", d, modulus, target)


def decision_modulus():
    """Count all 64^4 tables, grouping the last coordinate by multiplicity."""
    modulus, target = 4**3, 7
    none = unique = total = 0
    for a, b, c in product(range(modulus), repeat=3):
        base = int((a+b+c) % modulus == target)
        # Each pair of old rows determines one possible fourth value.
        hits = [(target-u-v) % modulus for u, v in combinations((a, b, c), 2)]
        missed = modulus - len(set(hits))
        if base:
            unique += missed
        else:
            none += missed
            unique += sum(hits.count(y) == 1 for y in hits)
        total += modulus
    # The vector of four triple sums is (sum x) * 1 - x.
    # Its sum is 3 * sum x, and 3 is invertible modulo 64.
    assert total == modulus**4
    assert none == (modulus-1)**4 and unique == 4*(modulus-1)**3
    print("Decision modulus: tables, no solution, unique solution:", total, none, unique)


def table_sign(i, x):
    return 1 - 2 * ((x >> i) & 1)


def sub(f, g):
    return tuple(x - y for x, y in zip(f, g))


def add(f, g):
    return tuple(x + y for x, y in zip(f, g))


def half(f):
    return tuple(x / 2 if isinstance(x, Rat) else Rat(x, 2) for x in f)


def edge(e, f):
    # Sixteen tables, four workspace coordinates. Center before testing equality.
    for i in e:
        f = half(tuple(x - f[z ^ (4 << i)] for z, x in enumerate(f)))
    return tuple(x if table_sign(e[0], z // 4) == table_sign(e[1], z // 4)
                 else 0 for z, x in enumerate(f))


def phase(f):
    return tuple(x * table_sign(z % 4, z // 4) for z, x in enumerate(f))


def mix(f):
    return half(tuple(sum((-1)**((i & j).bit_count()) * f[t+j]
                          for j in range(4))
                      for t in range(0, 64, 4) for i in range(4)))


def second(f):
    return phase(mix(f))


def comm(e, op, f):
    return sub(edge(e, op(f)), op(edge(e, f)))


def check_matchings():
    count = 0
    for i in (1, 2, 3):
        e = (0, i)
        b = tuple(sorted({1, 2, 3} - {i}))
        for j in range(64):
            f = tuple(int(l == j) for l in range(64))
            def delta(op):
                return sub(edge(e, edge(b, op(f))), op(edge(e, edge(b, f))))

            def linear(op):
                return add(comm(e, op, edge(b, f)), comm(b, op, edge(e, f)))

            assert delta(phase) == linear(phase)
            block = lambda x: second(phase(x))
            remainder = add(comm(e, second, comm(b, phase, f)),
                            comm(b, second, comm(e, phase, f)))
            assert delta(block) == add(linear(block), remainder)
            count += 1
    print("Matching expansions on basis vectors:", count)


def saturation(j):
    # Binary phases are self-inverse. Use the matching (0,1), (2,3), ...
    size = 1 << (2*j)
    edges = [(2*i, 2*i+1) for i in range(j)]
    phase_all = tuple((-1)**z.bit_count() for z in range(size))
    def op(v):
        return tuple(x * y for x, y in zip(phase_all, v))
    def B(e, f):
        for i in e:
            f = half(tuple(x - f[z ^ (1 << i)] for z, x in enumerate(f)))
        return tuple(x if table_sign(e[0], z) == table_sign(e[1], z) else 0
                     for z, x in enumerate(f))
    terms = []
    for e in edges:
        v = phase_all
        for a in edges:
            if a != e:
                v = B(a, v)
        terms.append(sub(B(e, op(v)), op(B(e, v))))
    target = tuple(-int(all(table_sign(a, z) == table_sign(b, z)
                            for a, b in edges)) for z in range(size))
    assert all(x == target for x in terms)
    ratio = Rat(sum(sum(c)**2 for c in zip(*terms)),
                sum(x*x for v in terms for x in v))
    assert ratio == j
    print("Matching size, tables, squared norm ratio:", j, size, ratio)


def mixed():
    # Use point masses for the operator and the vector. Target 111.
    table = tuple(product(range(2), repeat=3))
    rows = (0, 1, 2)
    def diff(f, x, a):
        ans = 0
        for bits in product((0, 1), repeat=len(a)):
            y = list(x)
            for i, b in zip(a, bits):
                if b:
                    y[i] = 1
            ans += (-1)**(len(a)-sum(bits))*f[tuple(y)]
        return ans
    count = 0
    for u, v, x in product(table, repeat=3):
        U = {t: int(t == u) for t in table}
        f = {t: int(t == v) for t in table}
        lhs = diff({t: U[t]*f[t] for t in table}, x, rows)
        rhs = 0
        for l in range(4):
            for B in combinations(rows, l):
                G = tuple(1 if i in B else x[i] for i in rows)
                rhs += diff(U, G, tuple(i for i in rows if i not in B))*diff(f, x, B)
        assert lhs == rhs
        count += 1
    print("Three-row product identities:", count)


def tape():
    words = [w for i in range(4) for w in product(range(2), repeat=i)]
    signs = list(product((-1, 1), repeat=6))
    def coefficient(w, s):
        p = 1
        for i, bit in enumerate(w):
            p *= s[2*i+bit]
        return p
    for a, b in product(words, repeat=2):
        gram = int(len(a) == len(b))*sum(coefficient(a, s)*coefficient(b, s)
                                         for s in signs)
        assert gram == len(signs)*int(a == b)
    print("Gram entries of signed tape simulation:", len(words)**2)


def boundary_measurement():
    # Omit the common 1/sqrt(2) from each Hadamard. A measurement
    # retains the prefix in a separate register throughout the computation.
    from collections import defaultdict
    def success(measure):
        amplitudes = {(0, "", ""): 1}
        for step, record in enumerate("AAB"):
            updated = defaultdict(int)
            for (old, word, prefix), value in amplitudes.items():
                for bit in (0, 1):
                    new = word + record*bit
                    tag = new if measure and step == 0 else prefix
                    updated[bit, new, tag] += (-1)**(old*bit)*value
            amplitudes = updated
            assert sum(v*v for v in amplitudes.values()) == 2**(step+1)
        return Rat(sum(v*v for (_, w, _), v in amplitudes.items()
                       if "A" in w and "B" in w), 8)
    answer = success(False), success(True)
    assert answer == (Rat(1, 8), Rat(3, 8))
    print("Success before and after adding a boundary measurement:", *answer)


def pair_weight():
    # Three labels on three rows. The first row is active.
    # Compare the partner event and weighted pairs under partial and full compression.
    tables = list(product(range(3), repeat=3))
    x = Rat(2, 7)
    def row_entry(a, b, label):
        if label == -1:
            return Rat(1, 3)
        return (int(a == label) - Rat(1, 3))*(int(b == label) - Rat(1, 3))
    # Pullback entries in the orthonormal table basis.
    entries = {(a, b, y): row_entry(a, b, y)
               for a, b, y in product(range(3), range(3), range(-1, 3))}
    def kernel(a, b, D):
        return (entries[a[0], b[0], D[0]] * entries[a[1], b[1], D[1]]
                * entries[a[2], b[2], D[2]])
    count = 0
    strings = list(product(range(-1, 3), repeat=3))
    for a, b in product(tables, repeat=2):
        active, pairs = Rat(), Rat()
        for D in strings:
            if D[0] == -1:
                continue
            n = D[1:].count(D[0])
            active += kernel(a, b, D)*x*(1-(1-x)**n)
            if D[0] == D[1]:
                pairs += kernel(a, b, D)*(D[0]+1)
        partial = Rat()
        for flags in product((False, True), repeat=2):
            p = x**(1+sum(flags))*(1-x)**(2-sum(flags))
            labels = [range(-1, 3) if flag else (-2,) for flag in flags]
            for D in product(range(3), *labels):
                if D[0] not in D[1:]:
                    continue
                val = p
                for i, y in enumerate(D):
                    val *= int(a[i] == b[i]) if y == -2 else entries[a[i], b[i], y]
                partial += val
        assert partial == active
        assert pairs == int(a[2] == b[2])*sum((y+1)*entries[a[0], b[0], y]*
                                               entries[a[1], b[1], y] for y in range(3))
        count += 1
    print("Weighted pairs and partner events, matrix entries:", count)


def triple_exponents():
    # Coordinates T, s, log, N, L. One first term and eight second terms cancel L.
    first = (0, 3, 0, 0, 2)
    second_term = (Rat(3, 2), Rat(1, 4), Rat(1, 2), Rat(-1, 2), Rat(-1, 4))
    ratio = (2, 0, 0, -1, 0)
    assert tuple(a+8*b+9*c for a, b, c in zip(first, second_term, ratio)) == (30, 5, 4, -13, 0)
    print("Inversion powers: 30, 5, 4, 13")


def two_row_inverse():
    # Average the character basis over samples containing two prescribed rows.
    x = Rat(2, 7)
    n = 5
    z = 1/(1-x)
    count = 0
    for a, b in combinations(range(n), 2):
        mask = (1 << a) | (1 << b)
        for mode in range(1 << n):
            val = 0
            for I in range(1 << n):
                if I & mask != mask or I & mode:
                    continue
                val += z**mode.bit_count()*x**(I.bit_count()-2)*(1-x)**(n-I.bit_count())
            assert val == int(not mask & mode)
            count += 1
    print("Two-row inversion identities:", count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks.")
    conditioning()
    decision_modulus()
    current_exponents()
    print(sum_table())
    hash_partitions()
    check_matchings()
    for num in (2, 3, 4):
        saturation(num)
    mixed()
    tape()
    boundary_measurement()
    pair_weight()
    triple_exponents()
    two_row_inverse()
