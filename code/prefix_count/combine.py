"""End-to-end receipt verifier and combiner for Theorem 8 and Proposition 8A.

Reads only complete machine-checked receipts inside code/ and code/prefix_count/
(or an explicit replay output directory). Contains no hand-entered per-mask bounds.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
from math import comb
from pathlib import Path
import csv
import re
import sys

assert __debug__, "run without -O so all assertions execute"

HERE = Path(__file__).resolve().parent
CODE = HERE.parent

V113 = 10_518_987_769_612_830
L1_TOTAL = 4_317_713_923_266_704
H1_TOTAL = 8_818_189_987_340_123
PASS1_L = 5_144_430_575_761_258
PASS1_H = 7_924_283_033_038_658
FINAL_L = 5_147_241_831_340_797
FINAL_H = 7_907_044_076_170_321
EXACT21_SUM = 151_203_538_770_073
BOUNDED133_L = 4_996_038_292_570_724
BOUNDED133_H = 7_755_840_537_400_248
LOW_RANK_SIMPLE = 7_133_092_073_218_591
LOW_RANK_ENHANCED = 7_140_517_717_141_836
HYBRID_SIMPLE = 7_128_567_938_648_463
HYBRID_ENHANCED = 7_128_567_938_648_463
CORE_T3 = 2_168_640_441_774
CORE_CHARGE = 103 * CORE_T3
METHOD_FLOOR_SIMPLE = 6_905_197_973_145_741
METHOD_FLOOR_ENHANCED = 6_905_197_973_145_741

ROW_FIELDS = (
    "n m mode variant active no v e blocks screened tests n1 n2 "
    "x1 o1 x2 o2 loss pack inc sep adj left"
).split()


def load_tab(path: Path) -> dict[int, dict[str, str]]:
    t = list(csv.DictReader(path.open(), delimiter="\t"))
    rows = {int(z["mask"]): z for z in t}
    assert len(t) == len(rows) == 165
    assert rows.keys() == {sum(1 << j for j in a) for a in combinations(range(11), 3)}
    return rows


def iter_log_files(folder: Path, single_name: str, glob_pat: str) -> list[Path]:
    single = folder / single_name
    if single.exists():
        return [single]
    found = sorted(folder.glob(glob_pat))
    assert found, f"missing {single} or {glob_pat} in {folder}"
    return found


def read_rows(path: Path):
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        s = line.split()
        assert s[0] == "ROW" and len(s) == len(ROW_FIELDS) + 3
        r = dict(zip(ROW_FIELDS, map(int, s[1:-2])))
        r.update(proj=Decimal(s[-2]), time=Decimal(s[-1]))
        assert min(r.values()) >= 0 and r["mode"] in (0, 1) and r["variant"] <= 10000
        assert r["e"] == r["loss"] + r["inc"] + r["left"] and r["v"] >= r["e"]
        assert r["loss"] <= r["x1"] + 2 * r["o1"] and r["pack"] <= r["inc"] <= r["x2"] + 2 * r["o2"]
        assert r["adj"] <= r["sep"] and r["n1"] + r["n2"] <= r["tests"] and r["screened"] <= r["blocks"]
        if r["mode"] == 1:
            assert r["o2"] == 0
        if not r["variant"]:
            assert r["inc"] == r["pack"]
        yield r


def read_full(path: Path, base: dict[int, dict[str, str]], pass1: dict[int, dict[str, str]]):
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    m, v, c, a, b = map(
        int,
        re.fullmatch(
            r"EXACT n=113 mask=(\d+) V=(\d+) active=(\d+) range=\[(\d+),(\d+)\)",
            lines[0],
        ).groups(),
    )
    assert int(base[m]["systems"]) == c and int(pass1[m]["V"]) == v and 0 <= a < b <= c
    covered = plus = minus = tests = 0
    start = a
    for s in lines[1:-1]:
        if s.startswith("depth="):
            d, t, h, u, _sk = map(
                int,
                re.fullmatch(
                    r"depth=(\d+) tests=(\d+) hits=(\d+) full=(\d+) skipped=(\d+)",
                    s,
                ).groups(),
            )
            assert t >= h >= u and 1 <= d <= 12
            tests += t
        else:
            rec = s.split()
            assert rec[0] == "DELTA" and len(rec) == 10 and rec[-1].startswith("seconds=")
            n, j, i, k, w, p, l, q = map(int, rec[1:-1])
            assert n == 113 and j == m and start == i < k <= b and q == p - l and p + l <= w and min(l, p) >= 0
            start = k
            covered += w
            plus += p
            minus += l
    m2, q, seconds = re.fullmatch(r"SUMMARY m=(\d+) delta=(-?\d+) seconds=([.\d]+)", lines[-1]).groups()
    assert start == b and int(m2) == m and int(q) == plus - minus
    return m, c, a, b, covered, plus, minus, tests, Decimal(seconds)


def det(mat: list[list[int]]) -> int:
    if len(mat) == 1:
        return mat[0][0]
    return sum(
        (-1) ** j * x * det([[z for k, z in enumerate(r) if k != j] for r in mat[1:]])
        for j, x in enumerate(mat[0])
        if x
    )


def find_minor(d: list[list[int]], k: int):
    for rr in combinations(range(len(d)), k):
        for cc in combinations(range(len(d[0])), k):
            v = det([[d[r][c] for c in cc] for r in rr])
            if v:
                return rr, cc, v
    return None


def check_three_way_example(path: Path, dependent: bool) -> None:
    lines = path.read_text().splitlines()

    def take(kind: str):
        return [list(map(int, r.split()[1:])) for r in lines if r.startswith(kind + " ")]

    xs, aa = take("event"), take("ranks")
    assert len(xs) == len(aa) == 3 and len({x[10] for x in xs}) == 3
    y = sorted(xs[0])
    tags = sorted(xs[0][h] for h in (0, 3, 5))
    roots = [z for z in y if z not in tags]
    assert len(set(y)) == 11 and 0 <= y[0] < y[-1] < 113
    mats = {}
    for x, a in zip(xs, aa):
        assert sorted(x) == y and sorted(x[h] for h in (0, 3, 5)) == tags
        assert a == [v - sum(x[j] < v for j in range(i)) for i, v in enumerate(x)]
        assert (a[0], a[3], a[5]) == (
            a[1] - a[2] + a[9] - 2,
            abs(a[8] - a[4] - 1) - 3,
            abs(a[7] - a[6] - 1) - 4,
        )
        b = [[0] * 8 for _ in tags]
        f = b[tags.index(x[0])]
        f[roots.index(x[1])] = f[roots.index(x[9])] = 1
        f[roots.index(x[2])] = -1
        for t_idx, i, j in ((3, 4, 8), (5, 6, 7)):
            f = b[tags.index(x[t_idx])]
            sgn = 1 if a[j] - a[i] > 1 else -1
            f[roots.index(x[i])] = -sgn
            f[roots.index(x[j])] = sgn
        mats[x[10]] = b
    data = [mats[int(r.split()[-1])] for r in lines if r.startswith("id ")]
    d = []
    for i, j in combinations(range(3), 2):
        q = [[w - z for w, z in zip(r1, r2)] for r1, r2 in zip(data[i], data[j])]
        z = find_minor(q, 3)
        assert z is not None
        if i == 0:
            d.extend(q)
    if dependent:
        assert all(y[i] + 1 < y[i + 1] for i in range(10))
        assert d == [list(map(int, r.split())) for r in lines if r.startswith(" ")]
        assert d[4] == [u + v for u, v in zip(d[0], d[1])]
        assert find_minor(d, 6) is None
        assert find_minor(d, 5) is not None
    else:
        assert find_minor(d, 6) is not None


def check_all(log_dir: Path, out_tsv: Path | None = None):
    base = load_tab(HERE / "base.tsv")
    pass1_ref = load_tab(HERE / "first_pass.tsv")
    final_ref = load_tab(HERE / "results.tsv")

    assert sum(int(r["V"]) for r in base.values()) == V113
    assert sum(int(r["L"]) for r in base.values()) == L1_TOTAL
    assert sum(int(r["H"]) for r in base.values()) == H1_TOTAL

    raw_base = {}
    for i in range(3):
        for line in (CODE / "logs" / f"count_part{i}.log").read_text().splitlines():
            if line.startswith("MASK "):
                m, one, v, k, b_cnt, t, u, _q, _l = map(int, line.split()[1:])
                assert m not in raw_base and one == 1 and 0 < k <= v and v == int(base[m]["V"])
                raw_base[m] = (v, k, b_cnt, t, u)

    # First-pass logs: pairs + cover
    pair = {}
    for p in iter_log_files(log_dir, "pairs.log", "pairs_*.log"):
        for line in p.read_text().splitlines():
            if line.startswith("PAIR "):
                n, m, count, blocks, nb, k, r, s, t, h, j, nav, sel = map(int, line.split()[1:])
                assert m not in pair and base[m]["status"] == "bounded" and n == 113 and j == 0
                assert k == raw_base[m][1] and comb(blocks, 2) == nb == raw_base[m][2]
                assert 0 <= sel <= nav == s + t and 0 <= h <= k
                pair[m] = (k, r, s, t, h, sel, count)
    assert pair.keys() == {m for m, z in base.items() if z["status"] == "bounded"}

    post = defaultdict(list)
    rebate = {}
    for p in iter_log_files(log_dir, "cover.log", "cover_*.log"):
        for line in p.read_text().splitlines():
            if line.startswith("COVER "):
                m, cap, used, tries, hits, rc, lo, gain = map(int, line.split()[1:])
                assert rc == int(base[m]["corr"]) and 0 <= hits <= tries
                assert used <= cap * pair[m][-1] and 0 <= gain <= pair[m][5]
                post[m].append((lo, gain, used, tries, hits, cap))
            elif line.startswith("POST "):
                _, m_s, _kept, stride, d_s, _skips, _dt = line.split()
                m_i, d_i = int(m_s), int(d_s)
                assert stride == "1" and m_i in pair and d_i >= 0
                rebate[m_i] = max(rebate.get(m_i, 0), d_i)
    assert post.keys() == pair.keys() == rebate.keys()

    p1_lo = p1_hi = 0
    for m, x in sorted(base.items()):
        l = int(x["L"])
        h = int(x["H"])
        if m in pair:
            v, k_raw, *_ = raw_base[m]
            k, r, s, t, clip, _sel, _cnt = pair[m]
            assert k == k_raw
            net = k - r - s - t + int(x["corr"])
            c = max(net, clip, max((z[0] for z in post[m]), default=0))
            l = max(l, c - (v - k - int(x["save"])))
            best = max((z[1] for z in post[m]), default=0)
            h = min(h, int(x["local_H"]) - best)
        assert l == int(pass1_ref[m]["new_L"]) and h == int(pass1_ref[m]["new_H"])
        p1_lo += l
        p1_hi += h
    assert (p1_lo, p1_hi) == (PASS1_L, PASS1_H)

    # Second-pass logs: listed, proj, refined84, full{448,784,1104}
    listed = {}
    sums = Counter()
    for row in (log_dir / "listed.log").read_text().splitlines():
        if not row.strip():
            continue
        kind, *nums = row.split()
        m, sel, c2, c3, clip, n2, n3 = map(int, nums)
        assert kind == "LIST" and m not in listed and m in pair
        assert c2 + c3 == sel and 0 <= c2 <= pair[m][2] and 0 <= c3 <= pair[m][3]
        listed[m] = (c3, clip)
        sums.update(dict(saved2=c2, saved3=c3, nlist2=n2, nlist3=n3, rebate=rebate[m]))
    assert listed.keys() == pair.keys()
    assert sums["saved2"] + sums["saved3"] == 1_577_067_285_168_873
    assert sums["saved3"] == 137_949_222_013_842
    assert sums["rebate"] == 133_469_265_104_110

    replacements = {}
    for file in sorted(log_dir.glob("refined[0-9]*.log")):
        for r in read_rows(file):
            assert r["variant"] == 1 and r["m"] not in replacements
            replacements[r["m"]] = r

    chunks = {}
    for p in sorted(log_dir.glob("full[0-9]*.log")):
        m, c, a, b, w, u, d, t, sec = read_full(p, base, pass1_ref)
        chunks.setdefault(m, []).append((a, b, w, u, d, t, sec))
    full = {}
    for m, parts in sorted(chunks.items()):
        c = int(base[m]["systems"])
        pos = v = q = work = 0
        sec = Decimal(0)
        for a, b, w, u, d, t, dt in sorted(parts):
            assert pos == a
            pos = b
            v += w
            q += u - d
            work += t
            sec += dt
        assert c == pos and v == int(pass1_ref[m]["V"])
        full[m] = q
        sums["full_tests"] += work
        sums["full_sec"] += sec
    assert set(full) == {448, 784, 1104}

    extra = {}
    low = {}
    hybrid = {}
    simple_rows = {}
    for file in iter_log_files(log_dir, "proj.log", "proj[0-9]*.log"):
        for z in read_rows(file):
            m = z["m"]
            assert z["n"] == 113 and m not in extra and m in pair
            if m in replacements:
                r = replacements.pop(m)
                assert all(
                    r[k] == z[k]
                    for k in ROW_FIELDS
                    if k not in ("variant", "pack", "inc", "sep", "adj", "left")
                )
                assert r["inc"] >= z["inc"]
                z = r
            v = z["v"]
            e = z["e"]
            h = int(base[m]["local_H"])
            assert v == int(base[m]["V"]) == int(pass1_ref[m]["V"]) and e == v - pair[m][0]
            assert 241920 * e < 2**63
            assert int(base[m]["systems"]) == z["active"] and z["loss"] >= int(base[m]["save"])
            hk = h - e + z["loss"]
            assert 0 <= pair[m][0] - pair[m][1] + int(base[m]["corr"]) - hk <= z["x1"]
            extra[m] = z["inc"]
            simple_rows[m] = (z["x2"], z["o2"], z["inc"])
            c3, clip = listed[m]
            loK = max(0, hk - pair[m][2] - z["x2"], clip - z["x1"] - z["x2"])
            loO = max(0, e - z["loss"] - z["x2"] - 2 * z["o2"]) if z["mode"] == 0 else 0
            low[m] = loK + loO
            hybrid[m] = loO + max(0, loK - c3, hk - pair[m][2] - z["x2"] - c3 + rebate[m])
            sums.update(z)
    assert not replacements and extra.keys() == pair.keys()

    data = []
    infeasible_cnt = exact_cnt = bounded_cnt = 0
    exact_sum = bounded_lo = bounded_hi = 0
    flat_simple = hybrid_simple = 0
    for m, row in sorted(pass1_ref.items()):
        v, l, h = map(int, (row["V"], row["new_L"], row["new_H"]))
        new_h = h - extra.get(m, 0)
        if m in full:
            assert l <= full[m] <= new_h
        lo = full.get(m, l)
        hi = full.get(m, new_h)
        both = full.get(m, max(l, hybrid.get(m, 0)))
        floor = full.get(m, max(both, low.get(m, 0)))
        assert 0 <= lo <= hi <= h and floor <= v and both <= hi
        status = base[m]["status"]
        if status == "empty":
            assert lo == hi == 0
            infeasible_cnt += 1
        elif status == "exact" or m in full:
            assert lo == hi
            exact_cnt += 1
            exact_sum += lo
        else:
            bounded_cnt += 1
            bounded_lo += lo
            bounded_hi += hi
        if m in full or m not in simple_rows:
            flat_simple += lo
            hybrid_simple += lo
        else:
            x2, o2, _ = simple_rows[m]
            v_simple = int(base[m]["local_H"]) - pair[m][2] - 2 * (x2 + o2)
            c3, _ = listed[m]
            flat_simple += v_simple
            hybrid_simple += v_simple - c3 + rebate[m]
            assert v_simple <= floor and v_simple - c3 + rebate[m] <= both
        ref_row = final_ref[m]
        assert (lo, hi, floor, both) == (
            int(ref_row["L"]),
            int(ref_row["H"]),
            int(ref_row["floor"]),
            int(ref_row["hybrid"]),
        )
        data.append((m, v, l, h, lo, hi, lo - l, h - hi, int(m in full), int(m in extra), floor, both))

    _, v_tot, _l_old, _h_old, a_tot, b_tot, gl_tot, gh_tot, nf, nx, f_tot, g_tot = map(sum, zip(*data))
    assert (infeasible_cnt, exact_cnt, bounded_cnt) == (11, 21, 133)
    assert exact_sum == EXACT21_SUM
    assert (bounded_lo, bounded_hi) == (BOUNDED133_L, BOUNDED133_H)
    assert (v_tot, a_tot, b_tot) == (V113, FINAL_L, FINAL_H)
    assert (flat_simple, f_tot) == (LOW_RANK_SIMPLE, LOW_RANK_ENHANCED)
    assert (hybrid_simple, g_tot) == (HYBRID_SIMPLE, HYBRID_ENHANCED)

    # Shared-last-root 120-mask core verification + counterexamples (Proposition 8A)
    core_files = iter_log_files(log_dir, "core113.log", "core[0-9]*.log")
    uv = []
    for p in core_files:
        for line in p.read_text().splitlines():
            if not line.strip() or line.startswith("systems="):
                continue
            s = line.split()
            assert s[0] == "CORE"
            n, m, stride, a, b, v, t, work, k, w, h = map(int, s[1:-1])
            assert n == 113 and stride == 1 and t == comb(b, 2) and w == h
            uv.append((m, v, w, t, work, Decimal(s[-1])))
    assert len(uv) == len({x[0] for x in uv}) == 120
    assert sum(x[1] for x in uv) * 103 == V113
    t3_sum = sum(x[2] for x in uv)
    charge = 103 * t3_sum
    assert t3_sum == CORE_T3 and charge == CORE_CHARGE
    assert hybrid_simple - charge == METHOD_FLOOR_SIMPLE
    assert g_tot - charge == METHOD_FLOOR_ENHANCED

    if (log_dir / "witness.log").exists():
        check_three_way_example(log_dir / "witness.log", dependent=False)
    if (log_dir / "dep1.log").exists():
        check_three_way_example(log_dir / "dep1.log", dependent=True)

    if (log_dir / "core_brute.log").exists() and (log_dir / "link.log").exists():
        brute_totals = {11: 0, 12: 0, 13: 0}
        brute_s = {11: 0, 12: 0, 13: 0}
        for line in (log_dir / "core_brute.log").read_text().splitlines():
            kind, *nums = line.split()
            n, _m, v, _p, _h, s_val = map(int, nums)
            assert kind == "BRUTE"
            brute_totals[n] += v
            brute_s[n] += s_val
        assert {n: brute_totals[n] * (n - 10) for n in (11, 12, 13)} == {
            11: 2916,
            12: 35640,
            13: 244530,
        }
        for line in (log_dir / "link.log").read_text().splitlines():
            kind, *nums = line.split()
            n, ways, uniq, blocked, veto, twins = map(int, nums)
            assert kind == "LINK" and ways == brute_s[n] * (n - 10) == uniq + blocked and twins >= blocked >= veto

    if out_tsv is not None:
        with out_tsv.open("x") as f:
            print(
                *"mask V oldL oldH L H gainL gainH full projection floor hybrid".split(),
                sep="\t",
                file=f,
            )
            for row in data:
                print(*row, sep="\t", file=f)

    print(f"Table 6 summary: infeasible={infeasible_cnt} (0), exact={exact_cnt} ({exact_sum:,}), "
          f"bounded={bounded_cnt} ([{bounded_lo:,}, {bounded_hi:,}])")
    print(f"Theorem 8 certified count interval: [{a_tot:,}, {b_tot:,}] (width {b_tot - a_tot:,})")
    print(f"Proposition 8A floors: low-rank={f_tot:,} (simple {flat_simple:,}), "
          f"+saved-rank3={g_tot:,}, shared-last-root 103*T3={charge:,}, "
          f"combined floor={g_tot - charge:,} (simple {hybrid_simple - charge:,})")
    print("All counting receipts and counterexamples: PASS")
    return data


if __name__ == "__main__":
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (HERE / "logs")
    out_file = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    check_all(target_dir, out_file)
