"""Exact enumeration of the signed support identity for scalar final states."""
from fractions import Fraction as F
from itertools import permutations, product

if not __debug__:
    raise RuntimeError("Enable assertions.")


def replace(h, i, x):
    return tuple(x if j == i else y for j, y in enumerate(h))


def check(n, sign, expected):
    rows = range(n)
    tables = list(product(rows, repeat=n))
    f = {h: F(sign(h)) for h in tables}
    assert all(x*x == 1 for x in f.values())

    def average(data, i):
        return {h: sum(data[replace(h, i, x)] for x in rows)/n for h in tables}

    # Evaluate the two-row centering directly at equal labels.
    lhs = F(0)
    for i, j in permutations(rows, 2):
        a, b = average(f, i), average(f, j)
        ab = average(a, j)
        for h in tables:
            if h[i] == h[j]:
                lhs += n*(f[h]-a[h]-b[h]+ab[h])**2
    lhs /= len(tables)

    # Split all rows independently before restricting to any diagonal.
    pieces = {frozenset(): f}
    for i in rows:
        new = {}
        for support, data in pieces.items():
            mean = average(data, i)
            new[support] = mean
            new[support | {i}] = {h: data[h]-mean[h] for h in tables}
        pieces = new
    assert all(sum(data[h] for data in pieces.values()) == f[h] for h in tables)
    diag = square = z1 = z2 = F(0)
    for support, data in pieces.items():
        missing = set(rows)-support
        diag += len(support)*(len(support)+1)*sum(t*t for t in data.values())/len(tables)
        for vals in product(rows, repeat=len(support)):
            h = tuple(dict(zip(sorted(support), vals)).get(i, 0) for i in rows)
            weight = F(1, n**(len(support)+1))
            for y in rows:
                filled = tuple(h[i] if i in support else y for i in rows)
                b = {i: pieces[support | {i}][filled] for i in missing}
                square += weight*sum(b.values())**2
                for i, j in permutations(missing, 2):
                    d = pieces[support | {i, j}][filled]
                    z1 += weight*(b[i]+b[j])*d
                    z2 += weight*data[h]*d
    rhs = diag-2*(square+z1+z2)
    assert lhs == rhs
    assert (diag, square, z1, z2, lhs) == tuple(map(F, expected.split()))
    print("N =", n, "tables =", len(tables), "diagonal, square, Z1, Z2, both sides:",
          diag, square, z1, z2, lhs)


def polynomial(h):
    residue = sum((i+1)*(x+1)**2 for i, x in enumerate(h)) % 5
    return 1 if h[0] == h[1] or residue in (0, 1) else -1


if __name__ == "__main__":
    check(3, lambda h: 1-2*(h[0] == h[1] == 0), "128/81 64/81 32/81 -56/81 16/27")
    check(3, polynomial, "512/81 112/81 0 8/81 272/81")
    check(4, polynomial, "139/16 31/16 -1/2 9/16 75/16")
