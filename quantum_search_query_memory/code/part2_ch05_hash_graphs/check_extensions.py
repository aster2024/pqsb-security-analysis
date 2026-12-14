"""Finite checks for recovery, the sink comparison and two equal-density sets."""
from itertools import product
from math import sqrt

import numpy as np


def recovery():
    n, m = 5, 4
    # Fix the table. A deterministic response to each disclosure is a map Y -> [N].
    answers = np.array(list(product(range(n), repeat=m)))
    count = 0
    for row_values in product(range(m), repeat=n):
        y = np.asarray(row_values)
        recovered = (answers[:, y] == np.arange(n)).sum(axis=1)
        found = (y[answers] == np.arange(m)).sum(axis=1)
        assert np.array_equal(recovered, found)
        assert int(recovered.max()) == len(set(row_values))
        count += len(answers)
    print("Output vectors times response maps:", count)


def sink_norms():
    count = 0
    error = 0.
    for m in (2, 4, 8):
        for mask in range(1, (1 << m) - 1):
            inside = np.array([bool(mask & (1 << i)) for i in range(m)])
            p = inside.mean()
            for h in range(1, m):
                signs = np.array([(-1)**((h & y).bit_count()) for y in range(m)])
                good, bad = signs[inside], signs[~inside]
                block = (good[:, None] - bad[None, :]) / sqrt(len(good) * len(bad))
                alpha = abs(good.mean())
                predicted = (1 + alpha) * (1 + p * alpha / (1 - p))
                error = max(error, abs(np.linalg.norm(block, 2)**2 - predicted))
                count += 1
    print("Sink blocks and maximum absolute squared-norm error:", count, error)
    assert error < 1e-12


def multiply(x, y, q, modulus):
    result = 0
    while y:
        if y & 1:
            result ^= x
        y >>= 1
        x <<= 1
        if x & q:
            x ^= modulus
    return result


def bias():
    for m, modulus in enumerate((0b11, 0b111, 0b1011, 0b10011), 1):
        q = 1 << m
        for x in range(1, q):
            assert {multiply(x, y, q, modulus) for y in range(q)} == set(range(q))
        spectrum = np.zeros((2, q**3), dtype=np.int64)
        for x, y in product(range(q), repeat=2):
            index = (x * q + y) * q
            spectrum[0, index] = 1
            spectrum[1, index + multiply(x, y, q, modulus)] = 1
        # Unnormalized Walsh transform on all 3m bits of each indicator.
        for k in range(3 * m):
            blocks = spectrum.reshape(2, -1, 2, 1 << k)
            left, right = blocks[:, :, 0], blocks[:, :, 1]
            left[:], right[:] = left + right, left - right
        assert np.all(spectrum[:, 0] == q**2)
        maxima = np.max(np.abs(spectrum[:, 1:]), axis=1)
        assert list(maxima) == [q**2, q]
        print("m, set size, maximum absolute nonconstant sums:", m, q**2, *maxima)


if __name__ == "__main__":
    recovery()
    sink_norms()
    bias()
