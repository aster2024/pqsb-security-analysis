"""Exact checks for the four identities in the appendix (Python 3.10+)."""
from fractions import Fraction as F
from itertools import product


def replace(h, a, v):
    return tuple(v if i == a else x for i, x in enumerate(h))


def add(*xs):
    return tuple(map(sum, zip(*xs, strict=True)))


def scale(c, x):
    return tuple(c * u for u in x)


def sub(x, y):
    return add(x, scale(-1, y))


def mul(x, y):
    return tuple(u * v for u, v in zip(x, y, strict=True))


def check(n, m):
    rows, labels = range(n), range(m)
    tables = list(product(labels, repeat=n))
    subsets = [tuple(i for i in rows if mask & (1 << i)) for mask in range(1 << n)]
    d = len(tables)
    basis = [tuple(F(h == j) for h in tables) for j in tables]
    indices = {h: i for i, h in enumerate(tables)}
    lookup = {(a, v): [indices[replace(h, a, v)] for h in tables]
              for a in rows for v in labels}

    def fix(x, a, v):
        return tuple(x[i] for i in lookup[a, v])

    def p(x, a):
        return scale(F(1, m), add(*(fix(x, a, v) for v in labels)))

    def q(x, a):
        return sub(x, p(x, a))

    def apply(x, coords, op):
        for a in coords:
            x = op(x, a)
        return x

    rho = F(2, 7)
    z = 1 / (1 - rho)

    def noise(x):
        return apply(x, rows, lambda f, a: add(p(f, a), scale(z, q(f, a))))

    def correction(x, a):
        return add(scale(-rho, x), scale(-rho * (1 - rho), p(x, a)))

    # Product identity on all ordered pairs of point masses.
    projected = [{I: apply(noise(x), I, q) for I in subsets} for x in basis]
    for i, x in enumerate(basis):
        for j, y in enumerate(basis):
            rhs = add(*(apply(mul(projected[i][I], projected[j][I]), I, correction)
                        for I in subsets))
            assert noise(mul(x, y)) == rhs

    # Conditional average with the target parameter held fixed.
    for a in rows:
        for x in basis:
            b = noise(x)
            terms = [scale(rho ** (len(I) - 1) * (1 - rho) ** (n - len(I)),
                           apply(b, I, p)) for I in subsets if a in I]
            assert add(*terms) == p(x, a)

    # Commutator identity and the two independent replacements.
    count = 0
    for a, b in product(rows, repeat=2):
        if a == b:
            continue
        for u, f in product(basis, repeat=2):
            def comm(g, i):
                return sub(q(mul(u, g), i), mul(u, q(g, i)))

            nested = sub(q(comm(f, b), a), comm(q(f, a), b))
            rhs = add(mul(u, q(q(f, b), a)), comm(q(f, a), b),
                      comm(q(f, b), a), nested)
            assert rhs == q(q(mul(u, f), b), a)
            terms = []
            for v, w in product(labels, repeat=2):
                mixed = add(u, scale(-1, fix(u, a, v)), scale(-1, fix(u, b, w)),
                            fix(fix(u, a, v), b, w))
                terms.append(mul(mixed, fix(fix(f, a, v), b, w)))
            assert scale(F(1, m*m), add(*terms)) == nested
            count += 1
    print(f"rows={n} labels={m} tables={d} product={d*d} "
          f"average={n*d} commutator={count} replacements={count} all equal")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    check(3, 2)
    check(2, 3)
