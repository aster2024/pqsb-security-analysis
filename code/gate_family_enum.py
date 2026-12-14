#!/usr/bin/env python3
"""Exact counts for finite-field window predicates. Run with nice -n 19."""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, factorial, log2, perm


POOL = 4
EDGE = ((0, 1),)
PATH2 = ((0, 1), (2, 1))
PATH3 = (*PATH2, (2, 3))
STAR = ((0, 1), (0, 2), (0, 3))
TRIANGLE = ((0, 1), (1, 2), (0, 2))
SQUARE = (*PATH3, (0, 3))


@dataclass(frozen=True)
class Gate:
    name: str
    edges: tuple
    openings: int
    cost: int
    rule: str = "ordered"
    extra: int = 0

    @property
    def vertices(self):
        return max(max(edge) for edge in self.edges) + 1

    @property
    def ops(self):
        return self.cost + self.extra


GATES = (
    Gate("baseline", EDGE, 1, 11),
    Gate("baseline-sign", EDGE, 1, 11, "signed"),
    Gate("path2-open", PATH2, 2, 22, "set"),
    Gate("path2-pin", PATH2, 2, 22, extra=6),
    Gate("path3-pin", PATH3, 3, 33, extra=7),
    Gate("star-pin", STAR, 3, 33, extra=7),
    Gate("triangle-pin", TRIANGLE, 3, 33, extra=7),
    Gate("square-pin", SQUARE, 4, 44, extra=8),
    Gate("triangle-2of3", TRIANGLE, 2, 38, "threshold"),
    Gate("shared-path2", PATH2, 1, 21, "reuse"),
    Gate("shared-path3", PATH3, 1, 31, "reuse"),
    Gate("shared-star", STAR, 1, 31, "reuse"),
    Gate("shared-square", SQUARE, 1, 39, "reuse"),
    Gate("shared-affine", PATH2, 1, 21, "affine"),
    Gate("short-tied", PATH2, 1, 19, "tied"),
    Gate("free-linear", PATH2, 1, 21, "free"),
    Gate("sum-set", EDGE, 2, 12, "sum"),
    Gate("diff-set", EDGE, 2, 12, "difference"),
    Gate("diff-pin", EDGE, 2, 12, "ordered-difference", extra=6),
    Gate("reveal2-pin", PATH2, 2, 26, extra=6),
)


@dataclass(frozen=True)
class Counts:
    honest: Fraction
    worst: Fraction

    @property
    def ratio(self):
        return self.honest / self.worst

    @property
    def bits(self):
        return log2(self.ratio)


def prime(p):
    return p > 2 and all(p % d for d in range(2, 1 + int(p**0.5)))


def keys(p, size):
    """Pool order is exchangeable. Weight each multiset by labelled pools."""
    for pool in combinations_with_replacement(range(p), size):
        weight = factorial(size)
        for repeats in Counter(pool).values():
            weight //= factorial(repeats)
        yield pool, weight


def masks(p, window, edges):
    """Bit i is the i-th digest tuple with z0=0, after quotient by translation."""
    vertices = max(max(edge) for edge in edges) + 1
    size = p ** (vertices - 1)
    residues = [[bytearray((size + 7) // 8) for _ in range(p)] for _ in edges]
    for i, tail in enumerate(product(range(p), repeat=vertices - 1)):
        z = (0, *tail)
        for (u, v), bucket in zip(edges, residues):
            bucket[(z[v] - z[u]) % p][i // 8] |= 1 << (i % 8)
    result = []
    for bucket in residues:
        exact = [int.from_bytes(row, "little") for row in bucket]
        result.append(tuple(sum(exact[(s + t) % p] for t in window) for s in range(p)))
    return tuple(result), size


def witness_table(gate, table, p, size):
    """Index the digest masks by the value tuple used by one placement."""
    if gate.openings == 1:
        hits = {}
        for s in range(p):
            mask = (1 << size) - 1
            if gate.rule == "signed":
                mask = table[0][s] | table[0][-s % p]
            elif gate.rule == "free":
                mask = table[0][s]
            else:
                window_rows = table[:-1] if gate.rule == "tied" else table
                centers = (s, (1 - s) % p) if gate.rule == "affine" else (s,) * len(window_rows)
                for row, center in zip(window_rows, centers):
                    mask &= row[center]
                if gate.rule == "tied":
                    # The two windows must use the same residual, not just two members of W.
                    mask &= table[-1][0]
            hits[s] = mask
        return hits

    hits = {}
    for values in product(range(p), repeat=gate.openings):
        if gate.rule == "sum":
            mask = table[0][sum(values) % p]
        elif gate.rule in ("difference", "ordered-difference"):
            d = (values[0] - values[1]) % p
            mask = table[0][d]
            if gate.rule == "difference":
                mask |= table[0][-d % p]
        elif gate.rule == "threshold":
            # Select two distinct edges and two distinct commitment IDs.
            mask = 0
            for a, b in permutations(range(len(table)), 2):
                mask |= table[a][values[0]] & table[b][values[1]]
        else:
            mask = (1 << size) - 1
            for row, value in zip(table, values):
                mask &= row[value]
        hits[values] = mask
    return hits


def evaluate(gate, table, p, size, pools, pool_size=POOL):
    hit = witness_table(gate, table, p, size)
    honest = worst = 0
    if gate.openings == 1:
        for pool, weight in pools:
            union = 0
            for s in set(pool):
                union |= hit[s]
            honest += weight * union.bit_count()
        worst = max(mask.bit_count() for mask in hit.values())
    else:
        locked = gate.rule in ("ordered", "ordered-difference")
        groups = [
            tuple(permutations(ids)) if gate.rule == "set" else (ids,)
            for ids in (
                permutations(range(pool_size), gate.openings) if locked
                else combinations(range(pool_size), gate.openings)
            )
        ]
        for pool, weight in pools:
            union = 0
            for placements in groups:
                disclosure = 0
                for ids in placements:
                    disclosure |= hit[tuple(pool[i] for i in ids)]
                worst = max(worst, disclosure.bit_count())
                union |= disclosure
            honest += weight * union.bit_count()
    return Counts(Fraction(honest, p**pool_size * size), Fraction(worst, size))


def alternatives(p, window, phases):
    """Expected failure of a pool against a union of independently shifted windows."""
    width = len(window)
    shift_masks = [sum(1 << ((d - t) % p) for t in window) for d in range(p)]
    failure = 0
    # A common shift of all branches leaves the number of covered openings invariant.
    for tail, weight in keys(p, phases - 1):
        covered = shift_masks[0]
        for d in tail:
            covered |= shift_masks[d]
        failure += weight * (p - covered.bit_count()) ** POOL
    single = Fraction(width, p)
    return (
        Counts(1 - Fraction(failure, p ** (POOL + phases - 1)), 1 - (1 - single) ** phases),
        Counts(1 - (1 - single) ** POOL, single),
    )


def run(p, window):
    pools = list(keys(p, POOL))
    assert sum(weight for _, weight in pools) == p**POOL
    by_edge = {edges: masks(p, window, edges) for edges in dict.fromkeys(g.edges for g in GATES)}
    rows = {}
    for gate in GATES:
        table, size = by_edge[gate.edges]
        if gate.rule == "tied":
            # Δ01 = Δ21 iff z2 - z0 = 0.
            equal, _ = masks(p, (0,), ((0, 2),))
            table = (*table, equal[0])
        rows[gate.name] = (evaluate(gate, table, p, size, pools), gate.ops)
    rho = Fraction(len(window), p)
    assert rows["baseline"][0] == Counts(1 - (1 - rho) ** POOL, rho)
    for name in ("path2-pin", "path3-pin", "star-pin"):
        gate = next(g for g in GATES if g.name == name)
        assert rows[name][0].worst == rho**gate.openings
    assert rows["reveal2-pin"][0] == rows["path2-pin"][0]
    assert rows["free-linear"][0] == rows["baseline"][0]
    assert rows["short-tied"][0] == Counts(rows["baseline"][0].honest / p, rho / p)
    for phases in (2, 3, 4):
        free, locked = alternatives(p, window, phases)
        cost = 10 + phases + 3 * (phases - 1)
        rows[f"branch{phases}-free"] = (free, cost)
        rows[f"branch{phases}-locked"] = (locked, cost + 4)
    asymmetric = rho * (1 - (1 - rho) ** (POOL - 1))
    rows["asym-3+1"] = (Counts(asymmetric, rho**2), 22)
    return rows


@dataclass(frozen=True)
class Budget:
    name: str
    scalars: int
    body: int
    mode: str


BUDGETS = (
    Budget("baseline-B5", 1, 11, "pin"),
    Budget("baseline-free", 1, 11, "free"),
    Budget("path2-separate", 2, 22, "pin"),
    Budget("path3-separate", 3, 33, "pin"),
    Budget("square-separate", 4, 44, "pin"),
    Budget("triangle-separate", 3, 33, "pin"),
    Budget("triangle-2of3", 2, 38, "free"),
    Budget("path2-ideal-share", 2, 20, "pin"),
    Budget("tree-ideal-share", 3, 29, "pin"),
    Budget("tree-one-check-share", 3, 31, "pin"),
    Budget("triangle-ideal-share", 3, 26, "pin"),
    Budget("square-ideal-share", 4, 35, "pin"),
    Budget("shared-path2", 1, 21, "pin"),
    Budget("short-tied", 1, 19, "pin"),
    Budget("shared-tree", 1, 31, "pin"),
    Budget("shared-square", 1, 39, "pin"),
    Budget("branch2-free", 1, 15, "pin"),
    Budget("branch3-free", 1, 19, "pin"),
    Budget("branch4-free", 1, 23, "pin"),
    Budget("branch2-locked", 1, 19, "pin"),
    Budget("branch3-locked", 1, 23, "pin"),
    Budget("branch4-locked", 1, 27, "pin"),
    Budget("sum-set", 2, 12, "free"),
    Budget("sum-paired-pin", 2, 12, "pair"),
    Budget("diff-set", 2, 12, "free"),
    Budget("diff-pin", 2, 12, "pin"),
    Budget("reveal2-pin", 2, 26, "pin"),
    Budget("asym-3+1", 2, 22, "split"),
)


def project(budget):
    """Maximize the number of authenticated disclosures under the budget model."""
    best = (0, 0, 0, 0, 0, 0, 0)
    for copies in range(1, 1 + 201 // (budget.body + 5 * budget.scalars)):
        h = copies * budget.scalars
        body = copies * budget.body
        symmetry = 2**copies if budget.mode == "pair" else 1
        orders = factorial(h) // symmetry
        if budget.mode == "split":
            orders = factorial(copies)**2
        pins = (0,) if budget.mode == "free" else range(0, 1 + 201 // 6)
        for c in pins:
            if c == 0 and budget.mode != "free" and orders != 1:
                continue
            pin_ops = max(h - 1, 2 * c) + 4 * c if c else 0
            fixed_ops = body + 5 * h + pin_ops + 1
            fixed_bytes = 19 * h + max(0, body - 11 * h) + 10 * c + 35
            n = min(h + c + 2 * (201 - fixed_ops), (3600 - fixed_bytes) // 21)
            if n < h + c or (c and comb(n - h, c) < orders):
                continue
            count = comb(n, h) if budget.mode == "free" else perm(n, h) // symmetry
            if budget.mode == "split":
                a = (3 * n + 2) // 4
                if min(a, n - a) < copies:
                    continue
                count = perm(a, copies) * perm(n - a, copies)
            ops = fixed_ops + (n - h - c + 1) // 2
            best = max(best, (count, copies, h, c, n, ops, 21 * n + fixed_bytes))
    return best


def self_check():
    """Independent direct product of labelled pools and unnormalized digests."""
    p = 5
    pool_size = 3
    for window in ((0,), (0, 1, 4)):
        for gate in (g for g in GATES if g.name in {
            "baseline", "path2-open", "path2-pin", "triangle-2of3", "shared-affine",
            "sum-set", "diff-set", "diff-pin",
        }):
            honest = worst = 0
            for pool in product(range(p), repeat=pool_size):
                per_disclosure = Counter()
                for z in product(range(p), repeat=gate.vertices):
                    d = tuple((z[v] - z[u]) % p for u, v in gate.edges)
                    accepted = set()
                    for ids in permutations(range(pool_size), gate.openings):
                        s = tuple(pool[i] for i in ids)
                        disclosure = ids
                        if gate.rule in ("set", "sum", "difference", "threshold"):
                            disclosure = tuple(sorted(ids))
                        if gate.rule == "threshold":
                            ok = any(
                                (d[a] - s[0]) % p in window and (d[b] - s[1]) % p in window
                                for a, b in permutations(range(len(d)), 2)
                            )
                        elif gate.rule == "sum":
                            ok = (d[0] - sum(s)) % p in window
                        elif gate.rule in ("difference", "ordered-difference"):
                            ok = (d[0] - s[0] + s[1]) % p in window
                        else:
                            if gate.rule == "affine":
                                s = (s[0], 1 - s[0])
                            ok = all((delta - val) % p in window for delta, val in zip(d, s))
                        if ok:
                            accepted.add(disclosure)
                    honest += bool(accepted)
                    per_disclosure.update(accepted)
                worst = max(worst, max(per_disclosure.values(), default=0))
            table, size = masks(p, window, gate.edges)
            direct = Counts(Fraction(honest, p ** (pool_size + gate.vertices)),
                            Fraction(worst, p**gate.vertices))
            assert direct == evaluate(gate, table, p, size, list(keys(p, pool_size)), pool_size), gate
    for phases in (2, 3, 4):
        window = (0,)
        n_digests = p**phases
        honest = 0
        for deltas in product(range(p), repeat=phases):
            honest += sum(bool(set(pool).intersection(deltas)) for pool in product(range(p), repeat=POOL))
        free, _ = alternatives(p, window, phases)
        assert free.honest == Fraction(honest, n_digests * p**POOL)
    assert perm(113, 8) == 20_632_508_204_394_240
    count, _, h, c, n, ops, _ = project(BUDGETS[0])
    assert (count, h, c, n, ops) == (perm(77, 9), 9, 4, 77, 201)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primes", type=int, nargs="+", default=(13, 17, 23))
    windows = parser.add_mutually_exclusive_group()
    windows.add_argument("--widths", type=int, nargs="+",
                         help="centered window radii, including zero (default: 0 1 2)")
    windows.add_argument("--subset", type=int, nargs="+",
                         help="an explicit set of residues instead of centered windows")
    parser.add_argument("--check", action="store_true", help="also run independent direct enumeration")
    args = parser.parse_args()
    widths = args.widths if args.widths is not None else (0, 1, 2)
    for p in args.primes:
        if not prime(p) or (args.subset is None and any(not 0 <= w <= (p - 1) // 2 for w in widths)):
            parser.error("each p must be an odd prime and each radius must fit in its field")
    if args.check:
        self_check()
        print("independent checks passed")
    print("p w gate theta alpha ratio bits ops bits/op")
    for p in args.primes:
        if args.subset is None:
            entries = [(w, tuple(range(-w, w + 1))) for w in widths]
        else:
            window = tuple(sorted({r % p for r in args.subset}))
            entries = [("{" + ",".join(map(str, window)) + "}", window)]
        for label, window in entries:
            for name, (counts, ops) in run(p, window).items():
                print(p, label, name, counts.honest, counts.worst, counts.ratio,
                      f"{counts.bits:.8f}", ops, f"{counts.bits / ops:.8f}")
    print("budget topology copies h c N ops bytes disclosure-count bits")
    for case in BUDGETS:
        count, *layout = project(case)
        print("budget", case.name, *layout, count, f"{log2(count):.8f}")
    print(f"T2-4 log2((113)_8) = {log2(perm(113, 8)):.8f}")


if __name__ == "__main__":
    main()
