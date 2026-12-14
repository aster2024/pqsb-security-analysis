"""Rounded interpolation and majority frequencies."""

from itertools import product
from math import prod
from fractions import Fraction


def check_gaps():
    pairs = changes = 0
    for q, end in ((2, 7), (4, 4), (8, 3)):
        for m in range(1, end + 1):
            data = []
            for vec in product(range(q), repeat=m):
                counts = [vec.count(i) for i in range(q)]
                maximum = max(counts)
                data.append((vec, counts.index(maximum), max(0, 2 * maximum - m)))
            for u, a, left in data:
                for v, b, right in data:
                    distance = sum(i != j for i, j in zip(u, v))
                    assert abs(left - right) <= 2 * distance
                    if a != b or not left or not right:
                        assert left + right <= 2 * distance
                        changes += int(a != b and left * right > 0)
                    pairs += 1
    print(f"frequency_pairs={pairs} strict_majority_switches={changes}")


def check_products():
    # Exact arithmetic at the rounded interpolation nodes, including all j.
    total = 0
    highest = Fraction()
    for degree in (*range(1, 41), 64, 100, 200):
        nodes = [(8 * degree**3 + j*j - 1) // (j*j) for j in range(1, degree+1)]
        assert len(set(nodes)) == degree
        for j, r in enumerate(nodes):
            value = Fraction(r**(degree-1), prod(abs(r-s) for i, s in enumerate(nodes) if i != j))
            assert value <= 2
            highest = max(highest, value)
            total += 1
    print(f"exact_interpolation_products={total} maximum={float(highest):.12g}")


if __name__ == "__main__":
    check_gaps()
    check_products()
