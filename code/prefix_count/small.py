"""Independent small-N enumeration in sequential rank coordinates and solver cross-checks."""
from collections import Counter
from itertools import combinations, product
from math import comb
from pathlib import Path
import runpy
import sys


def brute(n: int):
    r = [range(n - i) for i in range(11)]
    a = [(x - y + z - 2, x, y, z) for x, y, z in product(r[1], r[2], r[9]) if 0 <= x - y + z - 2 < n]
    b = [(abs(y - x - 1) - 3, x, y) for x, y in product(r[4], r[8]) if 0 <= abs(y - x - 1) - 3 < n - 3]
    c = [(abs(y - x - 1) - 4, x, y) for x, y in product(r[6], r[7]) if 0 <= abs(y - x - 1) - 4 < n - 5]
    seen = set()
    freq = Counter()
    for (t, x, y, z), (v, e, k), (w, f, g), j in product(a, b, c, r[10]):
        pool = list(range(n))
        seq = [pool.pop(h) for h in (t, x, y, v, e, w, f, g, k, z, j)]
        key = tuple(seq[i] for i in (1, 2, 4, 6, 7, 8, 9, 10))
        assert key not in seen
        seen.add(key)
        freq[tuple(sorted(key)), tuple(sorted(seq[h] for h in (0, 3, 5)))] += 1
    total, unique, pairs = Counter(), Counter(), Counter()
    for (roots, tags), d in freq.items():
        s = sorted(roots + tags)
        m = sum(1 << s.index(t) for t in tags)
        total[m] += d
        unique[m] += int(d == 1)
        pairs[m] += d * (d - 1)
    print(
        n,
        "arrangements",
        sum(total.values()),
        "groups occupied",
        len(freq),
        "singleton",
        sum(unique.values()),
        "ordered pairs",
        sum(pairs.values()),
    )
    return total, unique, pairs


def read_pairs(path: Path):
    data = {}
    for line in path.read_text().splitlines():
        if not line.startswith("PAIR "):
            continue
        n, m, size, blocks, checks, t, x, y, z, l, u, nav, nsel = map(int, line.split()[1:])
        assert checks == blocks * (blocks - 1) // 2 and 0 <= l <= u <= t and y + z == nav >= nsel >= 0
        assert (n, m) not in data
        data[n, m] = t, u, x + y + z
    return data


def check_pairs_mode(pairs_log: Path) -> None:
    data = read_pairs(pairs_log)
    for n in (11, 12, 13):
        t, u, p = brute(n)
        for a in combinations(range(11), 3):
            m = sum(1 << i for i in a)
            v, h, raw = data.pop((n, m))
            assert (v, h) == (t[m], u[m]) and t[m] - u[m] <= raw <= p[m]
    assert not data
    print("PASS pairs small", 3 * 165, "masks")


def check_sweep_mode(folder: Path, variant: int) -> None:
    here = Path(__file__).resolve().parent
    mod = runpy.run_path(str(here / "combine.py"))
    read_rows = mod["read_rows"]
    base = mod["load_tab"](here / "base.tsv")
    prefix = "limit" if variant == 24 else "check"
    data = {}
    for line in (folder / "checks.log").read_text().splitlines():
        s = line.split()
        if s and s[0] == "CHECK":
            n, m, q = map(int, s[1:])
            assert (n, m) not in data
            data[n, m] = q
    assert len(data) == 495
    for n in (11, 12, 13):
        weights, q, pairs = brute(n)
        rows = {r["m"]: r for r in read_rows(folder / f"{prefix}{n}.log")}
        assert len(rows) == 165
        loss = gain = upper = floor = 0
        for m in base:
            r = rows[m]
            assert n == r["n"] and r["mode"] == 0 and r["variant"] == variant
            assert weights[m] == r["v"] and data.pop((n, m)) == q[m]
            known = r["loss"] + r["inc"]
            assert 0 <= known <= weights[m] - q[m] <= pairs[m]
            assert 2 * (r["x1"] + r["o1"] + r["x2"] + r["o2"]) <= pairs[m]
            low = max(0, r["e"] - r["loss"] - 2 * r["o2"] - r["x2"])
            assert low <= r["left"]
            floor += low
            loss += r["loss"]
            gain += r["inc"]
            upper += r["v"] - known
        print(
            "PASS sweep small",
            n,
            "masks",
            len(rows),
            "groups",
            165 * comb(n, 11),
            "rank1 in O",
            loss,
            "improvement",
            gain,
            "V minus O coverage",
            upper,
            "floor on O",
            floor,
        )
    assert not data


if __name__ == "__main__":
    assert __debug__
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    if target.is_file():
        check_pairs_mode(target)
    else:
        variant = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        check_sweep_mode(target, variant)
