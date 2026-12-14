"""Check two reflections and random stopping exactly where possible."""

from fractions import Fraction
from itertools import product
from math import sqrt
import numpy as np


def check_reflections():
    rng = np.random.default_rng(821)
    rows, rounds = 8, 12
    dim = 1 + rows + rounds
    eye = np.eye(dim)
    error = 0.0
    steps = 0
    for _ in range(200):
        updates = rng.exponential(1, (rounds, rows)) * rng.integers(0, 2, (rounds, rows))
        updates /= max(sqrt(32)*np.linalg.norm(updates.sum(axis=0)),
                       8*sqrt(2)*np.linalg.norm(updates, axis=1).max(), 1)
        state = eye[0].copy()
        accumulated = np.zeros(rows)
        for j, d in enumerate(updates):
            c = 1 - d@d
            a = state[0]
            v = state[1:1+rows]
            b = d@v
            prediction = np.r_[(2*c-1)*a - 2*c*b, v + 2*d*(c*a - (1+c)*b)]
            for sign in (-1, 1):
                phi = eye[0] + sqrt(c)*eye[1+rows+j]
                phi[1:1+rows] = sign*d
                phi /= sqrt(2)
                state = (eye - 2*np.outer(phi, phi)) @ state
            error = max(error, np.max(abs(prediction-state[:1+rows])))
            assert abs(state@state - 1) < 1e-11 and error < 1e-11
            accumulated += d
            assert 1-state[0] <= 2*(accumulated@accumulated) + 1e-12
            stored = state[1:1+rows]
            assert np.all(stored + 1e-12 >= accumulated)
            assert np.all(stored <= 2*accumulated + 1e-12)
            steps += 1
    print(f"reflection_pairs={steps} max_error={error:.12g}")


def check_stops():
    minimum = Fraction(1)
    branches = checks = 0
    for length in range(41):
        probabilities = [Fraction(0) for _ in range(max(0, length-3))]
        total = Fraction(0)
        for offset in range(4):
            slots = list(range(offset, length, 4))
            weight = Fraction(1, 4 * 2**len(slots))
            for flips in product((0, 1), repeat=len(slots)):
                branches += 1
                total += weight
                starts = [j for j, flip in zip(slots, flips) if flip]
                if starts and starts[-1]+4 > length:
                    continue
                for j in starts:
                    probabilities[j] += weight
        assert total == 1
        for p in probabilities:
            minimum = min(minimum, p)
            checks += 1
            assert p >= Fraction(1, 16)
    print(f"stopping_lengths=41 branches={branches} usable_slot_checks={checks} minimum={minimum}")


def check_blocks():
    count = 0
    for r in (2, 4, 8, 16):
        sizes = [r*r*4**(r-i-1) for i in range(r)]
        depths = [2**(r-i-1) for i in range(r)]
        assert all(s == r*r*t*t for s, t in zip(sizes, depths))
        assert all((2*i+1) <= r*2**i for i in range(r))
        # Sum of the per-block infinity-budget bounds in units of p.
        best = Fraction(0)
        bounds = {(i, j): Fraction(sizes[-1]*sum(depths[i:j])**2, sizes[i])
                  for i in range(r) for j in range(i+1, r+1)}
        for cut in product((0, 1), repeat=r-1):
            ends = [0] + [i+1 for i, bit in enumerate(cut) if bit] + [r]
            bound = sum(bounds[i, j] for i, j in zip(ends, ends[1:]))
            best = max(best, bound)
            assert bound <= 4*r
            count += 1
        print(f"rounds={r} max_uncapped_block_sum_over_p={best} coherent_mass_over_p={sizes[-1]}")
    print(f"partitions_checked={count}")


if __name__ == "__main__":
    check_reflections()
    check_stops()
    check_blocks()
