"""Exhaust the four-row advice example, averaging both labels equally."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import isqrt, sqrt


TABLES = tuple(product(range(2), repeat=4))


def classical(pairs):
    scores = Counter()
    for decoder in product(pairs, repeat=2):
        # An encoder chooses one message before learning the group.
        score = sum(max(h[i] * (i < 2) + h[j] * (j >= 2)
                        for i, j in decoder) for h in TABLES)
        scores[score] += 1
    return dict(sorted(scores.items()))


def quantum():
    # Use the computational and Hadamard bases. The table-specific
    # success effect has entries (x, z, z, y)/4 in row-major order.
    # Express the top eigenvalue exactly as (s + t sqrt(2))/8.
    counts = Counter()
    for a, b, c, d in TABLES:
        x, y, z = 2*a + c + d, 2*b + c + d, c - d
        disc = (x-y)**2 + 4*z*z
        root = isqrt(disc)
        if root**2 == disc:
            counts[x+y+root, 0] += 1
        else:
            root = isqrt(disc//2)
            assert 2*root**2 == disc
            counts[x+y, root] += 1
    return counts


def main():
    assert len(TABLES) == 16
    within = classical(product(range(2), range(2, 4)))
    all_outputs = classical(product(range(4), repeat=2))
    assert within == {16: 4, 20: 8, 22: 4}
    assert all_outputs == {0: 16, 8: 80, 12: 48, 16: 68, 18: 32, 20: 8, 22: 4}
    score = Fraction(max(all_outputs), 2*len(TABLES))
    assert score == Fraction(11, 16)
    print("Within-group decoders", within)
    print("All decoders", all_outputs)
    print("Best classical score", score)
    counts = quantum()
    assert counts == {(0, 0): 1, (4, 0): 6, (4, 2): 4, (8, 0): 5}
    a, b = [Fraction(sum(pair[i]*n for pair, n in counts.items()),
                     8*len(TABLES)) for i in range(2)]
    assert (a, b) == (Fraction(10, 16), Fraction(1, 16))
    assert a < score and 2*b*b > (score-a)**2
    print("Top eigenvalues (s + t sqrt(2))/8, counts", dict(sorted(counts.items())))
    print("Quantum score (10 + sqrt(2))/16", float(a+b*sqrt(2)))


if __name__ == "__main__":
    main()
