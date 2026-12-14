"""Reproduce the finite checks and the stopping-time table."""
from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations, product
from math import comb, factorial
from pathlib import Path


def check_scan_law():
    checked = 0
    for n in range(1, 6):
        for table in product((0, 1), repeat=n):
            weight = sum(table)
            for r in range(1, weight + 1):
                atoms = Counter()
                for order in permutations(range(n)):
                    hits = tuple((index, x) for index, x in enumerate(order, 1) if table[x])
                    atoms[hits[:r]] += 1
                for hits, multiplicity in atoms.items():
                    failed = hits[-1][0] - r
                    for p in (Fraction(1, 3), Fraction(1, 2)):
                        enumeration = (
                            Fraction(multiplicity, factorial(n))
                            * p**weight * (1 - p)**(n - weight)
                        )
                        conditional = (
                            p**r * (1 - p)**failed
                            / (factorial(n) // factorial(n - r))
                            * Fraction(comb(n - weight, failed), comb(n - r, failed))
                            * p**(weight - r) * (1 - p)**(n - weight - failed)
                        )
                        assert enumeration == conditional, (table, hits, p)
                        checked += 1
    return checked


def binomial_mass(n, k, p):
    if k < 0 or k > n:
        return Fraction(0)
    return comb(n, k) * p**k * (1 - p)**(n - k)


def check_deletion_identity():
    checked = 0
    rates = (Fraction(1, 17), Fraction(1, 3), Fraction(1, 2))
    for n in range(1, 12):
        for j in range(n):
            remaining = n - j
            for p in rates:
                for k in range(remaining + 1):
                    full_mass = binomial_mass(remaining, k, p)
                    reduced_mass = binomial_mass(remaining - 1, k, p)
                    derivative = full_mass * (k / p - (remaining - k) / (1 - p))
                    assert full_mass - reduced_mass == p * derivative / remaining
                    checked += 1
    return checked


def check_witness():
    """Enumerate both success counts and the joint event of a hit on draw one."""
    gaps = {}
    for n in (2, 3):
        draws = n * n
        event = Fraction(0)
        for table in product((0, 1), repeat=n):
            hit_counts = Counter()
            for salts in product(range(n), repeat=draws):
                for index, x in enumerate(salts, 1):
                    if table[x]:
                        hit_counts[x, index] += 1
                        break
            for x, good in enumerate(table):
                if not good:
                    continue
                success = sum(hit_counts[x, index] for index in range(1, draws + 1))
                first = hit_counts[x, 1]
                q = Fraction(first, success)
                event += Fraction(first, 2**n * n**draws) * (1 - q / 2)
        gaps[n] = event - Fraction(1, 4)
    return gaps


def stopping_rows():
    rows = []
    with localcontext() as context:
        context.prec = 60
        for n in (32, 256, 2048, 16384):
            z = Decimal(n)**-6
            cosine = 1 - 2 * z
            sine = 2 * (z * (1 - z)).sqrt()
            a, b = Decimal(1), Decimal(0)
            second_moment = Decimal(0)
            for j in range(1, n + 1):
                second_moment += (2 * j - 1) * (a*a + b*b)
                a, b = (
                    Decimal(j) / (j + 1) * (cosine * a - sine * b),
                    sine * a + cosine * b,
                )
            scaled_amplitude = a + b * ((1 - z) / z).sqrt()
            rows.append((n, f"{scaled_amplitude:.7f}", f"{second_moment:.7f}"))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--latex", type=Path, help="write the table body to a new file")
    options = parser.parse_args()
    scan_count = check_scan_law()
    deletion_count = check_deletion_identity()
    gaps = check_witness()
    rows = stopping_rows()
    assert scan_count == 6846
    assert deletion_count == 1056
    assert gaps == {2: Fraction(7, 120), 3: Fraction(124928385, 1509294488)}
    assert rows == [
        (32, "8.1472872", "6.5028609"),
        (256, "12.2525810", "10.6076545"),
        (2048, "16.4046456", "14.7597116"),
        (16384, "20.5626745", "18.9177404"),
    ]
    print(f"Scan atoms: {scan_count}")
    print(f"Deletion coefficients: {deletion_count}")
    for n, gap in gaps.items():
        print(f"Witness event gap at N={n}: {gap}")
    for row in rows:
        print(*row)
    if options.latex:
        with options.latex.open("x", encoding="ascii") as output:
            output.write("\\begin{tabular}{rrr}\n\\toprule\n")
            output.write(r"\(n\) & Amplitude times \(\sqrt N\) & \(\E[\tau^2\mid z=p]\)\\" + "\n")
            output.write("\\midrule\n")
            for n, amplitude, moment in rows:
                output.write(f"{n} & {amplitude} & {moment} " + r"\\" + "\n")
            output.write("\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
