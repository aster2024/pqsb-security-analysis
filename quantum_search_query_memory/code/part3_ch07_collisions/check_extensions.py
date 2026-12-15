"""Exact distribution, schedule and exponent checks (Python 3.10+)."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, comb, prod


def distribution(n, size):
    pairs = list(combinations(range(n), 2))
    rest = [(a, b, tuple(i for i in range(n) if i not in (a, b))) for a, b in pairs]
    counts = Counter()
    totals = Counter()
    for row in product(range(size), repeat=n):
        z = sum(row[a] == row[b] for a, b in pairs)
        signed = sum(size * (row[a] == row[b]) - 1 for a, b, other in rest
                     if len({row[i] for i in other}) == n - 2)
        counts[z, signed] += 1
        totals[z] += 1
    assert sum(totals.values()) == size**n
    assert totals[0] == prod(range(size - n + 1, size + 1))
    assert totals[1] == comb(n, 2) * prod(range(size - n + 2, size + 1))
    zeta = prod(F(size - i, size) for i in range(n - 2))
    norm = size**n * comb(n, 2) * zeta
    positive = negative = F(0)
    mass = Counter()
    for (z, signed), count in counts.items():
        value = F(signed, norm) - F(z == 1, totals[1]) + F(z == 0, totals[0])
        if value > 0:
            assert z in (0, 3)
            positive += count * value
        else:
            negative -= count * value
        mass[z] += count * value
    k = n - 2
    assert mass[0] == 1 - F((size-k)*(size-k-1), size**2)
    # Three disjoint pairs also have z=3 but zero signed weight.
    assert mass[3] == F(k, size) - F(k, size**2)
    assert positive == negative == F(3*n-5, size) - F(n*(n-2), size**2)
    print(f"n={n} N={size} tables={size**n} injective={totals[0]} "
          f"unique={totals[1]} error={positive}")
    return positive


def schedules():
    count = 0
    for length in range(1, 11):
        for mem in product((5, 10005), repeat=length):
            q = max(mem[0], ceil(F(sum(mem), length)))
            for block in range(1, length + 1):
                h = block // 4
                if h == 0:
                    cuts = list(range(length + 1))
                else:
                    cuts = [0]
                    for start in range(2*h, length-2*h+1, 2*h):
                        cuts.append(min(range(start, start+h), key=mem.__getitem__))
                    cuts.append(length)
                total = 0
                for lo, hi in zip(cuts, cuts[1:]):
                    assert max(1, h) <= hi - lo <= block
                    avg = F(sum(mem[lo:hi]), hi-lo)
                    order = ceil(q + mem[lo] + avg)
                    assert order >= max(q, mem[lo], avg)
                    total += order
                assert total * block <= 32 * length * q
                count += 1
    assert count == 18434
    print(f"schedule and length combinations={count}")


def exponents():
    # For a block length T^x s^y, compare both powers in each balance.
    for x, y, power, coefficient, slope, result in [
            (F(2, 3), -F(1, 3), 1, 1, F(1, 2), (F(8, 3), F(2, 3))),
            (F(3, 5), -F(1, 5), 1, 1, F(2, 3), (F(13, 5), F(4, 5))),
            (F(1, 2), -F(3, 4), 1, 2, 1, (F(5, 2), F(5, 4))),
            (F(1, 2), -F(1, 4), 1, 1, 1, (F(5, 2), F(3, 4)))]:
        growth = slope if slope != 1 else F(1, 2)
        assert (2+power*x, coefficient+power*y) == result
        assert (3-slope*x, growth-slope*y) == result
    assert F(5, 2)+F(3, 4)*F(2, 3) == F(5, 2)+F(5, 4)*F(2, 5) == 3
    assert (1-F(8, 9))/F(2, 3) == F(1, 6)
    print("finite and conditional block balances exact")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    cases = {(n, m) for n in range(2, 6) for m in range(n, 9)}
    square = {(2, 4): F(1, 4), (3, 9): F(11, 27), (4, 16): F(13, 32)}
    cases.update(square)
    for n, m in sorted(cases):
        error = distribution(n, m)
        if (n, m) in square:
            assert error == square[n, m]
    tables = sum(m**n for n, m in cases)
    print(f"distinct parameter pairs={len(cases)} tables={tables}")
    assert len(cases) == 24 and tables == 136905
    schedules()
    exponents()
