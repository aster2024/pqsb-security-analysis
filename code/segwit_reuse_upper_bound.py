#!/usr/bin/env python3
"""Recompute the universal order-count bound using only gap profiles."""

from itertools import combinations
from math import comb, log2, perm


N = 113
OPENINGS = 16


def bound_for_short_gaps(short_gaps):
    # All indices with this pattern dominate these distances to the anchor.
    base = [0]
    for gap in range(OPENINGS - 1):
        base.append(base[-1] + (1 if gap in short_gaps else 6))

    lo = base[:8]
    hi = base[8:]
    anchor = lo[-1]
    # Each event changes the number of impossible unordered endpoint pairs
    # with a distinguished middle position, at one value of the anchor.
    events = [0] * (N + 1)
    for a, b in combinations(lo, 2):
        for c in hi:
            first_possible = anchor - a - b + c + 2
            events[0] += 1
            events[min(N, first_possible)] -= 1
    for a, b in combinations(hi, 2):
        for c in lo:
            first_impossible = N + 12 - (a + b - c - anchor)
            events[min(N, max(0, first_impossible))] += 1

    first_anchor = anchor
    last_anchor = N - 1 - (base[-1] - anchor)
    fail = sum(events[:first_anchor])
    min_fail = comb(OPENINGS, 2) * (OPENINGS - 2)
    for value in range(first_anchor, last_anchor + 1):
        fail += events[value]
        min_fail = min(min_fail, fail)

    short = len(short_gaps)
    c_bad = short * perm(14, 6)
    a_only_bad = 2 * min_fail * (perm(13, 2) - short) * perm(11, 3)
    return perm(16, 8) - c_bad - a_only_bad


def universal_bound():
    # With 15 or fewer openings use the unrestricted falling factorial.
    upper = perm(15, 8)
    profiles = 0
    # The C condition alone suffices whenever the corresponding total
    # is already at or below an upper bound for an earlier profile.
    for short in range(16):
        if perm(16, 8) - short * perm(14, 6) <= upper:
            return upper, profiles, short
        for gaps in combinations(range(15), short):
            profiles += 1
            upper = max(upper, bound_for_short_gaps(gaps))
    return upper, profiles, 16


def overlap_exclusion(j):
    """Lower bound on P[shared opening count >= j], as a rational pair."""
    return comb(8, j), comb(N, j)


def main():
    upper, profiles, cutoff = universal_bound()
    print(f"upper={upper} bits={log2(upper):.10f} profiles={profiles} cutoff={cutoff}")
    for j in (7, 6):
        excluded, denominator = overlap_exclusion(j)
        print(f"overlap>={j}: at least {excluded}/{denominator}")


if __name__ == '__main__':
    main()
