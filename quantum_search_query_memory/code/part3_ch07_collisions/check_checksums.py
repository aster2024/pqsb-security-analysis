"""Check two checksum circuits on 256 assignments with the search rows fixed."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product

N = 16
LABELS = range(N)


@lru_cache(None)
def search(target, first, rest):
    # Twice the true amplitudes. The second through fourth labels agree.
    state = (1, 1, 1, 1)
    if target is not None:
        for _ in range(2):
            flipped = tuple(-v if y == target else v for v, y in
                            zip(state, (first, rest, rest, rest)))
            assert sum(flipped) % 2 == 0
            state = tuple(sum(flipped)//2 - v for v in flipped)
    assert sum(v*v for v in state) == 4
    return state


def parity(a, other):
    return (a >> 3) ^ ((other >> 3) << 1)


def sums(a, other):
    # Multipliers 0 and 1 in GF(16). Field addition is bitwise XOR.
    return (a ^ other, other)


def output(mode, x, a, other, first, rest):
    if mode == "parity":
        retained = x ^ parity(a, other)
        target = {1: a, 2: other}.get(retained)
    else:
        u, v = sums(a, other)
        diff = (x[0] ^ u, x[1] ^ v)
        d0, d1 = diff
        if d0 and d1 in (0, d0):
            target = (a if d1 == 0 else other) ^ d0
            retained = x
        else:
            target, retained = None, diff
    # None is the inactive flag, distinct from every possible target.
    return (retained, target), search(target, first, rest)


def add(vector, sign, output_pair):
    tag, entries = output_pair
    for j, value in enumerate(entries):
        vector[tag, j] += sign*value


def norm2(vector, denominator):
    return Fraction(sum(v*v for v in vector.values()), (2*denominator)**2)


def parity_test(a, other):
    rest = a ^ 1
    x = parity(a, other)
    single, mixed = defaultdict(int), defaultdict(int)
    for u, v in product(LABELS, repeat=2):
        old = parity(u, other)
        # [Q_b,U] Q_a F at the equal pair, with independent averages.
        def run(message, row, mark):
            return output("parity", message, row, other, mark, rest)
        add(single, 1, run(x, a, a))
        add(single, -1, run(x, a, v))
        add(single, -1, run(old, a, a))
        add(single, 1, run(old, a, v))
        # Direct four-table expansion of the double commutator.
        add(mixed, 1, run(old, a, a))
        add(mixed, -1, run(old, u, a))
        add(mixed, -1, run(old, a, v))
        add(mixed, 1, run(old, u, v))
    assert all(single[i]+mixed[i] == 0 for i in single.keys() | mixed.keys())
    return norm2(single, N*N)


def field_test(a, other):
    rest = a ^ 1
    original, centered = defaultdict(int), defaultdict(int)
    for w in LABELS:
        for u in LABELS:
            x = sums(u, other)
            # Replace a by w in the circuit, holding the target at a.
            for sign, first in [(1, a), (-1, rest)]:
                out = output("field", x, w, other, first, rest)
                if u == a:
                    add(original, sign, out)
                add(centered, sign*((u == a)*N - 1), out)
    return norm2(original, N), norm2(centered, N*N)


def main():
    count = 0
    for a, other in product(LABELS, repeat=2):
        first = parity_test(a, other)
        second, third = field_test(a, other)
        assert first == Fraction(675, 1024)
        assert second == Fraction(675, 256)
        assert third == Fraction(76275, 32768)
        count += 1
    assert count == 256
    print("Assignments on A with coordinatewise cancellation", count)
    print("Squared norms on each assignment", first, second, third)


if __name__ == "__main__":
    main()
