#!/usr/bin/env python3
"""Exact-arithmetic verifier for public-prefix upper bounds, amplitude-amplified
lower bounds, certificate-plugged verdicts, raw-interface ceiling, and tolerable
pre-salt query budgets in the 422 signing window. Python 3.10+, stdlib only."""

import ast
from functools import cache
import importlib.util
import sys
import time
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, isqrt, log2, perm, prod
from pathlib import Path


_HERE = Path(__file__).resolve().parent
HELPERS = _HERE / "helpers"

U, V, N, PRE, ONLINE = 2**256, 2**160, 113, 2**48, 2**20
GRID = 2**512
TRIG_GRID = 2**256
RHO = 2**204
TARGET = F(1, 2**21)
J_REF = (9, 27, 18, 38, 89, 30, 63, 3)
V_COUNT_EXACT = 10_518_987_769_612_830
Q_CERT = 4_201_714_543_446_696
Q_SIMPLE = 4_058_453_064_044_584


def ceiling(n: int, d: int) -> int:
    return -(-n // d)


def sqrt_lo(x: F) -> F:
    x = F(x)
    assert x >= 0
    n, d = x.numerator * GRID**2, x.denominator
    k = isqrt(n // d)
    assert k * k * d <= n < (k + 1) ** 2 * d
    return F(k, GRID)


def sqrt_up(x: F) -> F:
    x = F(x)
    assert x >= 0
    n, d = x.numerator * GRID**2, x.denominator
    k = isqrt(n // d)
    assert k * k * d <= n < (k + 1) ** 2 * d
    return F(k + (k * k * d != n), GRID)


def power_bounds(x: F, n: int) -> tuple[F, F]:
    """Enclose x**n by binary powering with directed grid rounding."""
    assert 0 <= x <= 1 and n >= 0
    a, b = x.numerator * GRID, x.denominator
    lo, hi = a // b, ceiling(a, b)
    left = right = GRID
    while n:
        if n & 1:
            left, right = left * lo // GRID, ceiling(right * hi, GRID)
        lo, hi = lo * lo // GRID, ceiling(hi * hi, GRID)
        n //= 2
    return F(left, GRID), F(right, GRID)


def grid_down(x: F, g: int = TRIG_GRID) -> F:
    x = F(x)
    assert x >= 0
    return F((x.numerator * g) // x.denominator, g)


def grid_up(x: F, g: int = TRIG_GRID) -> F:
    x = F(x)
    assert x >= 0
    return F(ceiling(x.numerator * g, x.denominator), g)


def sin_lo(t: F) -> F:
    """Alternating Taylor lower bound for sin(t), valid for 0 <= t <= 3/2."""
    t = grid_down(t)
    assert 0 <= t <= F(3, 2)
    t2 = t * t
    return t * (1 - t2 / 6 + t2**2 / 120 - t2**3 / 5040 + t2**4 / 362880 - t2**5 / 39916800)


def sin_up(t: F) -> F:
    """Alternating Taylor upper bound for sin(t), valid for 0 <= t <= 3/2."""
    t = grid_up(t)
    assert 0 <= t <= F(3, 2)
    t2 = t * t
    return t * (1 - t2 / 6 + t2**2 / 120 - t2**3 / 5040 + t2**4 / 362880)


def asin_lo(x: F) -> F:
    x = F(x)
    assert 0 <= x < 1
    return x


def asin_up(x: F) -> F:
    """Exact rational upper bound: arcsin(x) <= x + x^3 / (6 (1 - x^2)) for 0 <= x < 1."""
    x = grid_up(x)
    assert 0 <= x < 1
    return x + x**3 / (6 * (1 - x * x))


def check_trig_monotonicity():
    """Certify cos(3/2) > 0, hence 3/2 < pi/2 and sin is strictly increasing on [0, 3/2]."""
    t = F(3, 2)
    t2 = t * t
    cos_lo = 1 - t2 / 2 + t2**2 / 24 - t2**3 / 720
    assert cos_lo > 0


def directed(x: F, up: bool, digits: int = 8) -> str:
    """Scientific notation rounded outward at the requested precision."""
    x = F(x)
    assert x > 0
    e = 0
    value = x
    while value < 1:
        value *= 10
        e -= 1
    while value >= 10:
        value /= 10
        e += 1
    scaled = value * 10 ** (digits - 1)
    n = ceiling(scaled.numerator, scaled.denominator) if up else int(scaled)
    if n == 10**digits:
        n //= 10
        e += 1
    s = str(n)
    out = f"{s[0]}.{s[1:]}e{e:+d}"
    assert F(out) >= x if up else F(out) <= x
    return out


def high(w: int) -> int:
    return 2 ** (8 * w - 1) - 1 if w else 0


def check_sign_blocks():
    h = [F(v, 11) for v in (0, 2, 7, 0, 5, 2, 0, 9)]
    n, mean = len(h), sum(h) / len(h)
    for signs in ((1, 2, 5, 7), (0, 3, 6), (4,)):
        other = set(range(n)).difference(signs)
        lp = F(len(signs), n)
        mp = sum(h[i] for i in signs) / len(signs)
        mm = sum(h[i] for i in other) / len(other)
        for i, j in product(signs, other):
            actual = sum((int(i == k) - F(1, n)) * h[k] * (int(k == j) - F(1, n)) for k in range(n))
            assert -n * actual == (1 - lp) * mp + lp * mm + (h[i] - mp) + (h[j] - mm)
        assert mean == lp * mp + (1 - lp) * mm


def check_lifts():
    u, q = 8, 7
    for d1, d2 in product(range(q), repeat=2):
        paths = [(i, (i + d1) % q, (i + d1 + d2) % q) for i in range(q)]
        lifts = [row for path in paths for row in product(*(range(v, u, q) for v in path))]
        assert len(lifts) <= q + 7 * (u - q)
        for j in range(3):
            for half in combinations(range(u), u // 2):
                assert sum(row[j] in half for row in lifts) <= u // 2 + 7 * (u - q)
    chi = lambda v: (-1) ** ((v & 3).bit_count())
    assert sum(chi(v % q) for v in range(u)) == 0


def geometric_constant(w: int) -> F:
    a, b = F("1.256430"), F("1.256433")
    for t, positive in ((a, True), (b, False)):
        lo, hi = power_bounds(1 - t / w, w - 1)
        multiplier = 1 + (2 * w - 1) * t / w
        assert lo * multiplier > 1 if positive else hi * multiplier < 1
    lo, _ = power_bounds(1 - b / w, w)
    c = F("0.638174")
    assert (1 - lo) ** 2 < c * c * a
    return c


def load_reference():
    src = HELPERS / "p2wsh_tags.py"
    nodes = ast.parse(src.read_text()).body
    funcs = {"events", "join", "_prep", "solve_tags", "run", "arrangements"}
    constants = {"GROUPS", "LEVELS", "DRAWS"}
    selected = [
        node for node in nodes
        if (isinstance(node, ast.FunctionDef) and node.name in funcs)
        or (isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in constants for t in node.targets
        ))
    ]
    ns = {}
    exec(compile(ast.Module(selected, []), str(src), "exec"), ns)
    for level, d in ((80, 56), (88, 55)):
        assert ns["LEVELS"][level] == ((d,) + (59,) * 7, N, "AllBlCllllf", "422", 1)
    assert 96 not in ns["LEVELS"]
    args = (N, "AllBlCllllf", "422")
    histogram = ns["DRAWS"][("AllBlCllllf", "422", 113)]
    assert sum(histogram) == 60000 and histogram[1] == 19644
    tags, words = ns["solve_tags"](*args, J_REF)
    assert tags == {0: 36, 1: 6, 2: 49}
    assert tuple(words) == (11, 27, 18, 36, 84, 27, 55, 3)
    assert ns["run"](*args, J_REF, tags) == (words, True)
    assert ns["arrangements"](*args, J_REF, tuple(tags.values()), 1) == 1

    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("pqsb_ecc", HELPERS / "ecc.py")
    ecc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ecc)
    q, pf = ecc.N, ecc.P
    assert U - q == 432420386565659656852420866394968145599
    assert pf == U - 2**32 - 977
    k = (q + 1) // 2
    r = ecc.mul(k)[0] % q
    assert pf - q < r < q and q - r > pf - q
    assert (ecc.der_len(r), ecc.der_len(q - r)) == (21, 33)
    assert ecc.G[0] % q not in (0, r)
    for d in (54, 55, 56, 59):
        a, l = 2 ** (8 * (d - 28) - 9), high(d - 28)
        assert [len(ecc.der(r, v)) for v in (a - 1, a, l, l + 1)] == [d - 1, d, d, d + 1]
        u = 2 ** (8 * (d - 7 - 33 - 1))
        assert len(ecc.der(u, q)) == d and not ecc.verify(ecc.G, 0, u, q)
    return ns, q, pf


@cache
def exceptional(q: int, pf: int, ds: tuple[int, ...], widths: tuple[int, ...]) -> F:
    def pairs(d: int, bound: int) -> int:
        def count(w: int, top: int) -> int:
            return max(0, min(high(w), top) - high(w - 1))
        return sum(
            count(a, bound) * count(b, q - 1)
            for a in range(1, 34)
            for b in range(1, 34)
            if a + b <= d - 7
        )

    per_edge = {
        d: F(4 * high(d - 40), q) + F(256 * (16 * pairs(d, q - 1) + 48 * pairs(d, pf - q - 1)), q * q)
        for d in set(ds)
    }
    errors = [per_edge[d] for d in ds]
    total = F()
    for mask in range(1, 1 << 8):
        bad = [i for i in range(8) if mask >> i & 1]
        ordinary = prod(F(4 * widths[i], q) for i in range(8) if i not in bad)
        bounds = [errors[i] * ordinary for i in bad]
        bounds.extend(errors[i] * errors[j] for i, j in combinations(bad, 2) if j - i >= 2)
        total += min(bounds)
    return F(2 * q, U) ** 9 * total


def raw_certificate(beta: F, alpha: F, window: int, m: int, pre: int = PRE, online: int = ONLINE, root=sqrt_up) -> tuple[F, F]:
    t = 2 * (pre + online) + 8
    k = pre + online + N + 24 * window + 85
    assert N * (F(1, RHO) + F(2, m)) < F(1, 2**197)
    commitment = comb(N, 2) * (F(1, U) + F(1, V)) + (
        (root(6) * (t + 1) + 1) * root(F(N, V)) + (2 * t + 1) * root(F(1, 2**197))
    ) ** 2
    collisions = F(8, U) * ((k + 2) * root(k + 1) + 1) ** 2
    switch = F(128 * k**3, U)
    amplitude = F(4 * pre, 2**128) + (root(6) * (online + 3) + 1) * root(alpha)
    return commitment + collisions + switch + (root(beta) + amplitude) ** 2, switch


def hidden_total_bound(level: int, q: int, pf: int, m: int, pre: int, online: int = ONLINE, root=sqrt_up) -> tuple[F, F]:
    """Exact hidden-prefix coverage and total forgery upper bound (hidden-prefix first-pass experiment)."""
    first = {80: 56, 88: 55, 96: 54}[level]
    limits = (first,) + (59,) * 7
    window = 2 ** (level - 52)
    p_edges = [F(4 * high(d - 28), q) for d in limits]
    exc = exceptional(q, pf, limits, tuple(high(d - 28) for d in limits))
    rq = F(U - q, q)
    inflation = (1 + 511 * rq) / (1 + rq) ** 9
    ordinary_row = inflation * prod(p_edges)
    main_cap = inflation * F(U, q) ** 8 / 2**level
    exc_cap = F(1, 2 ** (level + 20))
    assert ordinary_row < main_cap and exc < exc_cap
    alpha = main_cap + exc_cap
    frac = F(2 * high(first - 28), m)

    ordinary = pre * window * ordinary_row * frac
    exception = 6 * pre**2 * exc
    hybrid = 2 * pre * root(F(1, m))
    beta = (root(ordinary) + hybrid) ** 2 + exception
    win, _ = raw_certificate(beta, alpha, window, m, pre=pre, online=online, root=root)
    return beta, win


def exact_valid_11tuples() -> int:
    cA = sum(
        1 for a1 in range(112) for a2 in range(111) for a9 in range(104)
        if 0 <= a9 - a2 + a1 - 2 < 113
    )
    cB = sum(
        1 for a4 in range(109) for a8 in range(105)
        if 0 <= abs(a8 - a4 - 1) - 3 < 110
    )
    cC = sum(
        1 for a6 in range(107) for a7 in range(106)
        if 0 <= abs(a7 - a6 - 1) - 4 < 108
    )
    cF = 103
    assert (cA, cB, cC, cF) == (880885, 10926, 10611, 103)
    v_count = cA * cB * cC * cF
    assert v_count == V_COUNT_EXACT
    return v_count


def _all_offsets(j_order: tuple[int, ...], t_keys: tuple[F, F, F]) -> tuple[int, int, int]:
    keys = [
        t_keys[0], j_order[0], j_order[1], t_keys[1], j_order[2], t_keys[2],
        j_order[3], j_order[4], j_order[5], j_order[6], j_order[7],
    ]
    c = [sum(1 for u in range(i) if keys[u] < keys[i]) for i in range(11)]
    off_A = c[2] - c[1] - c[9] - 2
    off_B = (c[3] - c[8] + c[4] - 4) if j_order[5] > j_order[2] else (c[3] + c[8] - c[4] - 2)
    off_C = (c[5] - c[7] + c[6] - 5) if j_order[4] > j_order[3] else (c[5] + c[7] - c[6] - 3)
    return off_A, off_B, off_C


def certify_cap1_family(tag_ns: dict) -> int:
    for s_sm in range(8):
        for s_lg in range(s_sm, 8):
            k_sm, k_lg = s_sm - F(3, 5), s_lg - F(3, 10)
            seen = set()
            for bc in (0, 1):
                for oA in (0, 1):
                    j0, j6 = (4, 5) if oA == 0 else (5, 4)
                    for o07 in (0, 1):
                        p07 = (0, 7) if o07 == 0 else (7, 0)
                        for o16 in (0, 1):
                            p16 = (1, 6) if o16 == 0 else (6, 1)
                            if bc == 0:
                                j_ord = (j0, 2, p16[0], p07[0], p07[1], p16[1], j6, 3)
                                oA_v, oB_v, oC_v = _all_offsets(j_ord, (9, k_sm, k_lg))
                                sig = (oA_v, oC_v, oB_v)
                            else:
                                j_ord = (j0, 2, p07[0], p16[0], p16[1], p07[1], j6, 3)
                                oA_v, oB_v, oC_v = _all_offsets(j_ord, (9, k_lg, k_sm))
                                sig = (oA_v, oB_v, oC_v)
                            assert sig not in seen
                            seen.add(sig)
            assert len(seen) == 16

    grand_total = 0
    total_witnesses = 0
    for bc in (0, 1):
        for oA in (0, 1):
            j0, j6 = (4, 5) if oA == 0 else (5, 4)
            for o07 in (0, 1):
                p07 = (0, 7) if o07 == 0 else (7, 0)
                for o16 in (0, 1):
                    p16 = (1, 6) if o16 == 0 else (6, 1)
                    j_ord = (
                        (j0, 2, p16[0], p07[0], p07[1], p16[1], j6, 3)
                        if bc == 0
                        else (j0, 2, p07[0], p16[0], p16[1], p07[1], j6, 3)
                    )
                    gm07 = gm16 = 99
                    gM07 = gM16 = -99
                    mA = m07 = m16 = 99
                    MA = M07 = M16 = -99
                    for s_sm in range(8):
                        for s_lg in range(s_sm, 8):
                            k_sm, k_lg = s_sm - F(3, 5), s_lg - F(3, 10)
                            oA_v, oB_v, oC_v = _all_offsets(
                                j_ord, (9, k_sm, k_lg) if bc == 0 else (9, k_lg, k_sm)
                            )
                            o07_v, o16_v = (oC_v, oB_v) if bc == 0 else (oB_v, oC_v)
                            gm07, gM07 = min(gm07, o07_v), max(gM07, o07_v)
                            gm16, gM16 = min(gm16, o16_v), max(gM16, o16_v)
                            if 2 <= s_sm <= 6 and s_lg in (6, 7):
                                mA, MA = min(mA, oA_v), max(MA, oA_v)
                                m07, M07 = min(m07, o07_v), max(M07, o07_v)
                                m16, M16 = min(m16, o16_v), max(M16, o16_v)
                    gC = max(2 - m07, (gM16 - gm07) // 2 + 1)
                    gB = 2 - m16
                    gA = -3 - mA
                    g0 = 9 if oA == 0 else 8
                    max_A = 112 - MA

                    max_diff_all72 = -99
                    for s_sm in range(8):
                        for s_lg in range(8):
                            sub_pairs = (
                                [(s_sm - F(1, 2), s_lg - F(1, 2))]
                                if s_sm != s_lg
                                else [(s_sm - F(3, 5), s_lg - F(3, 10)), (s_sm - F(3, 10), s_lg - F(3, 5))]
                            )
                            for k_sm, k_lg in sub_pairs:
                                oA_v, oB_v, oC_v = _all_offsets(
                                    j_ord, (9, k_sm, k_lg) if bc == 0 else (9, k_lg, k_sm)
                                )
                                o07_v, o16_v = (oC_v, oB_v) if bc == 0 else (oB_v, oC_v)
                                max_diff_all72 = max(max_diff_all72, o16_v - o07_v)
                    assert 2 * gC - max_diff_all72 >= 6
                    assert 4 + gC >= 9 and 2 * gB + 2 * gA + 1 >= 19
                    assert gC + gB >= 4 - m07 and 2 * gC >= 4 - m07 and 2 * gC > gM16 - gm07
                    assert 3 * gA >= -2 - mA and gB + gC + g0 > 10 and gM07 <= -2 and gM16 <= -1

                    total = 0
                    witnesses_J = []
                    for D16 in range(2 * gB + 2 * gA + 1, 112 - 4 - 2 * gC + 1):
                        sm_lo, sm_hi = D16 + m16, D16 + M16
                        y1_hi = min(D16 + gm16 - 1, 112 - gC - D16)
                        for y1 in range(4 + gC, y1_hi + 1):
                            y6 = y1 + D16
                            if sm_lo <= y6 <= sm_hi:
                                continue
                            lo2, hi5 = y1 + gB, y6 - gB
                            if hi5 - lo2 < 2 * gA + 1:
                                continue
                            y7_lo, y5_lo = y6 + gC, lo2 + 2 * gA + 1
                            y0_max_base, y7_len = y1 - gC, 113 - y7_lo
                            outer = {}
                            for y5 in range(y5_lo, hi5 + 1):
                                if sm_lo <= y5 <= sm_hi:
                                    continue
                                req_d = y5 + 1 - gm07
                                arr = [0] * y7_len
                                acc = 0
                                for idx in range(y7_len):
                                    y7 = y7_lo + idx
                                    hi_y0 = min(y0_max_base, y7 - req_d)
                                    if hi_y0 >= 4:
                                        cnt0 = hi_y0 - 3
                                        f_lo = max(4, y7 - y6 + m07)
                                        f_hi = min(hi_y0, y7 - y6 + M07)
                                        if f_lo <= f_hi:
                                            cnt0 -= f_hi - f_lo + 1
                                        acc += cnt0
                                    arr[idx] = acc
                                if acc > 0:
                                    outer[y5] = arr
                            if not outer:
                                continue
                            cnt_d = {}
                            for y5 in range(y5_lo, hi5 + 1):
                                y4 = y5 - 1
                                if not (sm_lo <= y4 <= sm_hi):
                                    for y2 in range(lo2, y4 - 2 * gA + 1):
                                        if sm_lo <= y2 <= sm_hi:
                                            continue
                                        lo3, hi3 = y2 + gA, y4 - gA
                                        c3 = hi3 - lo3 + 1
                                        f_lo, f_hi = max(sm_lo, lo3), min(sm_hi, hi3)
                                        if f_lo <= f_hi:
                                            c3 -= f_hi - f_lo + 1
                                        if c3 > 0:
                                            d = y4 - y2
                                            cnt_d[d] = cnt_d.get(d, 0) + c3
                                            if len(witnesses_J) < 2 and y5 in outer:
                                                vA = y5 + d
                                                if vA <= max_A:
                                                    y7_cap = min(112, vA - g0)
                                                    if y7_cap >= y7_lo and outer[y5][y7_cap - y7_lo] > 0:
                                                        for y3 in range(lo3, hi3 + 1):
                                                            if sm_lo <= y3 <= sm_hi:
                                                                continue
                                                            for y7_w in range(y7_lo, y7_cap + 1):
                                                                hi_y0_w = min(y0_max_base, y7_w - (y5 + 1 - gm07))
                                                                for y0_w in range(4, hi_y0_w + 1):
                                                                    if not (y7_w - y0_w + m07 <= y6 <= y7_w - y0_w + M07):
                                                                        ys = (y0_w, y1, y2, y3, y4, y5, y6, y7_w)
                                                                        cand_J = tuple(ys[i] for i in j_ord)
                                                                        if cand_J not in witnesses_J:
                                                                            witnesses_J.append(cand_J)
                                                                        if len(witnesses_J) >= 2:
                                                                            break
                                                                if len(witnesses_J) >= 2:
                                                                    break
                                                            if len(witnesses_J) >= 2:
                                                                break
                                arr = outer.get(y5)
                                if arr is None:
                                    continue
                                for d, c234 in cnt_d.items():
                                    vA = y5 + d
                                    if vA <= max_A:
                                        y7_cap = min(112, vA - g0)
                                        if y7_cap >= y7_lo:
                                            total += c234 * arr[y7_cap - y7_lo]
                    assert len(witnesses_J) == 2 and total > 0
                    for wJ in witnesses_J:
                        got = tag_ns["solve_tags"](N, "AllBlCllllf", "422", wJ)
                        assert got is not None
                        tags, _ = got
                        assert tag_ns["run"](N, "AllBlCllllf", "422", wJ, tags)[1]
                        assert tag_ns["arrangements"](N, "AllBlCllllf", "422", list(wJ), list(tags.values()), 2) == 1
                        total_witnesses += 1
                    grand_total += total
    assert total_witnesses == 32 and grand_total == 5653294748
    return grand_total


def geometric_g_lo(theta_hi: F, w: int) -> F:
    _, hi_pow = power_bounds(1 - theta_hi, w)
    assert hi_pow < 1
    return (1 - hi_pow) / theta_hi


def bonferroni(m: int, x: F) -> F:
    assert m >= 1 and 0 <= x <= 1
    return m * x - comb(m, 2) * x * x


def multi_address_grover_whole(
    K0: int, K_hi: int, w: int, h_c: F, h_sign: F, p_upper: F, setup_loss: F,
    D: int = 2**90, delta: F = F(1, 500),
) -> tuple[F, int, int]:
    q_full = K0 * h_c
    target_alpha = F(11655, 10000)
    two_r_plus_1 = int(target_alpha / sqrt_up(q_full))
    if two_r_plus_1 % 2 == 0:
        two_r_plus_1 -= 1
    r = max(0, (two_r_plus_1 - 1) // 2)
    q_blk = 2 * r + 1
    M = PRE // q_blk
    assert M >= 1 and M * D <= (2**31 - 3) * 2**96
    cheb_fail = F(1) / (delta * delta * D * q_full)
    assert cheb_fail < F(1, 10)
    alpha_lo = q_blk * asin_lo(sqrt_lo((1 - delta) * q_full))
    alpha_hi = q_blk * asin_up(sqrt_up((1 + delta) * q_full))
    assert 0 < alpha_lo <= alpha_hi <= F(3, 2)
    p_succ_lo = (1 - cheb_fail) * sin_lo(alpha_lo) ** 2
    g_lo = geometric_g_lo(K_hi * p_upper, w)
    beta_lo = (1 - setup_loss) * ((1 - F(1, U**9)) ** 2) * g_lo * h_sign * K0 * bonferroni(M, p_succ_lo / K0)
    assert beta_lo > 0
    return beta_lo, M, q_blk


def multi_address_nested_aa(
    K0: int, K_hi: int, w: int, h_c: F, h_sign: F, p_upper: F, q_1: F, setup_loss: F,
    c_in: int, c_check: int, c_read: int, D: int = 2**90,
    delta1: F = F(1, 1000), delta2: F = F(1, 500), use_precomp: bool = True, L_pre: int = 2**32,
) -> tuple[F, F | None, int, int, int, int]:
    q_full = K0 * h_c
    assert 0 < q_full < q_1 < F(1, 4)
    if use_precomp:
        q_pre = 2 + 4 * L_pre
        pre_coll = 2 * F(comb(L_pre, 2), U)
        addr_cap = (2**31 - 3) * 2**32 * L_pre * L_pre
    else:
        q_pre = 0
        pre_coll = F(0)
        addr_cap = (2**31 - 3) * 2**96

    two_rin_p1 = int(F(12, 100) / sqrt_up(q_1))
    if two_rin_p1 % 2 == 0:
        two_rin_p1 -= 1
    r_in = max(1, (two_rin_p1 - 1) // 2)
    two_rout_p1 = int(F(11655, 10000) / ((2 * r_in + 1) * sqrt_up(q_full)))
    if two_rout_p1 < 3:
        r_in = 0
        two_rout_p1 = int(F(11655, 10000) / sqrt_up(q_full))
    if two_rout_p1 % 2 == 0:
        two_rout_p1 -= 1
    r_out = max(1, (two_rout_p1 - 1) // 2)

    q_blk = c_in * (2 * r_out + 1) * (2 * r_in + 1) + c_check * r_out + c_read
    M = (PRE - q_pre) // q_blk
    assert M >= 1 and M * D <= addr_cap
    cheb_fail = F(1) / (delta1 * delta1 * D * q_1) + F(1) / (delta2 * delta2 * D * q_full)
    assert cheb_fail < F(1, 10)
    f1_lo, f1_hi = (1 - delta1) * q_1, (1 + delta1) * q_1
    ff_lo, ff_hi = (1 - delta2) * q_full, (1 + delta2) * q_full
    ang1_lo = (2 * r_in + 1) * asin_lo(sqrt_lo(f1_lo))
    ang1_hi = (2 * r_in + 1) * asin_up(sqrt_up(f1_hi))
    assert 0 < ang1_lo <= ang1_hi <= F(3, 2)
    sqrt_a_lo = sin_lo(ang1_lo) * sqrt_lo(ff_lo / f1_hi)
    sqrt_a_hi = sin_up(ang1_hi) * sqrt_up(ff_hi / f1_lo)
    assert 0 < sqrt_a_lo <= sqrt_a_hi < 1
    alpha_out_lo = (2 * r_out + 1) * asin_lo(sqrt_a_lo)
    alpha_out_hi = (2 * r_out + 1) * asin_up(sqrt_a_hi)
    assert 0 < alpha_out_lo <= alpha_out_hi <= F(3, 2)

    p_succ_lo = (1 - cheb_fail) * sin_lo(alpha_out_lo) ** 2
    g_lo = geometric_g_lo(K_hi * p_upper, w)
    win_perm_lo = (1 - setup_loss) * (1 - pre_coll) * g_lo * h_sign * K0 * bonferroni(M, p_succ_lo / K0)
    beta_lo = ((1 - F(1, U**9)) ** 2) * win_perm_lo
    assert beta_lo > 0
    if use_precomp:
        k_switch = PRE + N + 24 * w + 85
        win_real_lo = win_perm_lo - F(128 * k_switch**3, U)
        assert win_real_lo > 0
    else:
        win_real_lo = None
    return beta_lo, win_real_lo, M, q_blk, r_in, r_out


def certify_coarse_interval(k_thr, k_max, kind, w, h_c_ur, p_upper, q_1, setup_loss, target) -> int:
    def interval_ok(k_L: int, k_R: int) -> bool:
        if kind == "row":
            b, _, _ = multi_address_grover_whole(k_L, k_R, w, h_c_ur, h_c_ur, p_upper, setup_loss, delta=F(1, 1000))
        else:
            b, _, _, _, _, _ = multi_address_nested_aa(
                k_L, k_R, w, h_c_ur, h_c_ur, p_upper, q_1, setup_loss,
                c_in=2, c_check=14, c_read=7, delta1=F(1, 1000), delta2=F(1, 1000), use_precomp=False,
            )
        return b > target

    assert interval_ok(k_thr, k_thr)
    intervals, k_cur = 0, k_thr
    while k_cur < k_max:
        if interval_ok(k_cur, k_max):
            k_cur = k_max
            intervals += 1
            break
        step = max(1, (k_max - k_cur) // 2)
        while not interval_ok(k_cur, k_cur + step):
            step //= 2
            assert step >= 1
        k_cur += step
        intervals += 1
    assert k_cur == k_max
    return intervals


def binsearch_pmax(eval_fn, target: F = TARGET) -> int:
    lo, hi = 1, 2**65
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if eval_fn(mid) <= target:
            lo = mid
        else:
            hi = mid - 1
    left, right = eval_fn(lo, sqrt_up), eval_fn(lo + 1, sqrt_lo)
    assert left <= target < right
    print(f"    n={lo}  left slack >= {directed(target-left, False)}  right slack >= {directed(right-target, False)}")
    return lo


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that assertions execute.")
    t0 = time.time()
    check_trig_monotonicity()
    check_sign_blocks()
    check_lifts()
    tag_ns, q, pf = load_reference()
    gap = U - q
    l = high(31)
    step = ((q - 1) // 2 - 2 * l) // N
    m = step - 2 * l - 1
    # Sum the expected conditional atoms before disclosure. The
    # independent index permutation only reorders the cell factors.
    assert step - m + 1 == 2*l + 2 > RHO
    occupied = 0
    for a in range(N):
        left = l + 1 + a*step
        right = left + m - 1
        occupied += right//RHO - left//RHO + 1
    gamma = F(occupied, m)
    assert gamma <= N*(F(1, RHO)+F(2, m)) < F(1, 2**197)
    print("Occupied cell-bucket pairs", occupied, "gamma <=", directed(gamma, True, 14))
    setup_loss = comb(N, 2) * (F(1, U) + F(1, V))
    eta = F(9 * gap, U)
    imbalance = (1 + 2 * eta) / (1 - 2 * eta)
    p8 = perm(N, 8)
    v_count = exact_valid_11tuples()
    k_cert = certify_cap1_family(tag_ns)
    assert p8 == 20632508204394240 and comb(135, 11) == 4475144139102000 < 2**52
    assert 2**44 <= 2**29 * (2**31 - 1)
    assert 2 * F(comb(2**32, 2), U) < F(1, 2**192)
    assert F("0.20364") <= F(Q_CERT, p8) and F("0.19670") <= F(Q_SIMPLE, p8)

    print(f"=== Combinatorics ===")
    print(f"  (113)_8 = {p8:,d}")
    print(f"  |V|     = {v_count:,d} ({float(F(v_count, p8))*100:.4f}%)")
    print(f"  |F|     = {k_cert:,d} ({float(F(k_cert, p8)):.6e})")
    print(f"  Q_cert  = {Q_CERT:,d} ({float(F(Q_CERT, p8))*100:.4f}%)")
    print(f"  Q_simp  = {Q_SIMPLE:,d} ({float(F(Q_SIMPLE, p8))*100:.4f}%)")

    # Published directed upper and lower endpoints at P = 2^48, Q_on <= 2^20
    pub_upper = {
        80: ("3.3369200e-6", "2.3596260e-6", "2.3666966e-6", "2.4653597e-32", "8.4328819e-9"),
        88: ("2.0854405e-7", "1.4746318e-7", "1.4757359e-7", "2.5087782e-32", "3.2940945e-11"),
        96: ("1.3033951e-8", "9.2163964e-9", "9.2181214e-9", "3.8518600e-31", "1.2867557e-13"),
    }
    pub_uncond_F = {
        80: ("1.1670343e-9", "5.7801974e-10", "2.8907902e-10", "2.9483120e-9", "7.3030858e-10"),
        88: ("7.2876674e-11", "3.6299792e-11", "1.8149094e-11", "1.8393062e-10", "4.5805798e-11"),
        96: ("3.9335227e-12", "1.9599387e-12", "9.7989903e-13", "7.4433140e-12", "1.8542402e-12"),
    }

    print("\n=== Levels 80, 88, 96 at P = 2^48, Q_on = 2^20 ===")
    level_data = {}
    for level, first in ((80, 56), (88, 55), (96, 54)):
        w = 2 ** (level - 52)
        ds = (first,) + (59,) * 7
        widths = [high(d - 28) - 2 ** (8 * (d - 28) - 9) + 1 for d in ds]
        paths = prod(4 * h for h in widths)
        p_up = F(paths * (q + 511 * gap), U**9)
        half = F(paths * (U + 1022 * gap), U**9)
        h_0 = F(paths * (q - 16), U**9)
        h_c_ur = F((q - 16 * RHO - 9 * gap) * prod(4 * (h - 2 * RHO) for h in widths), U**9)
        q_1 = F(N * q * 4 * (widths[0] - 2 * RHO), U**2)
        exc = exceptional(q, pf, ds, tuple(widths))
        c = geometric_constant(w)
        theta_v = v_count * p_up
        whole = PRE * (imbalance * p_up + c * sqrt_up(w * p_up * p_up / (F(1, 2) - eta))) + (5 + (1 + 2 * eta) ** 2) * PRE**2 * exc
        raw = PRE * (p_up + c * sqrt_up(w * p_up * half)) + 6 * PRE**2 * exc
        win_raw, switch = raw_certificate(raw, p_up + exc, w, m)

        pu = pub_upper[level]
        print("  published bounds", level, *pu)
        print("  explicit family", level, *pub_uncond_F[level])
        assert whole < F(pu[0]) and raw < F(pu[1]) and win_raw < F(pu[2]) and switch < F(pu[3]) and theta_v < F(pu[4])
        assert (directed(raw,True,6),directed(win_raw,True,6)) == {
            80: ("2.35963e-6","2.36670e-6"),88: ("1.47464e-7","1.47574e-7"),96: ("9.21640e-9","9.21813e-9")}[level]

        delta_lvl = F(1, 500) if level == 80 else (F(1, 200) if level == 88 else F(1, 100))
        b_row_ref, _, _ = multi_address_grover_whole(k_cert, v_count, w, h_c_ur, h_0, p_up, setup_loss, delta=delta_lvl)
        b_1c_ref, _, _, _, _, _ = multi_address_nested_aa(
            k_cert, v_count, w, h_c_ur, h_0, p_up, q_1, setup_loss,
            c_in=2, c_check=14, c_read=7, delta1=F(1, 1000), delta2=delta_lvl, use_precomp=False,
        )
        b_raw_ref, win_raw_ref, _, _, _, _ = multi_address_nested_aa(
            k_cert, v_count, w, h_c_ur, h_0, p_up, q_1, setup_loss,
            c_in=4, c_check=28, c_read=14, delta1=F(1, 1000), delta2=delta_lvl, use_precomp=True,
        )
        b_row_c, _, _ = multi_address_grover_whole(k_cert, k_cert, w, h_c_ur, h_c_ur, p_up, setup_loss, delta=delta_lvl)
        b_raw_c, win_raw_c, _, _, _, _ = multi_address_nested_aa(
            k_cert, k_cert, w, h_c_ur, h_c_ur, p_up, q_1, setup_loss,
            c_in=4, c_check=28, c_read=14, delta1=F(1, 1000), delta2=delta_lvl, use_precomp=True,
        )
        pf_exp = pub_uncond_F[level]
        assert b_row_ref >= F(pf_exp[0]) and b_1c_ref >= F(pf_exp[1])
        assert b_raw_ref >= F(pf_exp[2]) and win_raw_ref >= F(pf_exp[2])
        assert b_row_c >= F(pf_exp[3]) and b_raw_c >= F(pf_exp[4]) and win_raw_c >= F(pf_exp[4])

        hc = F((q - 16*RHO) * prod(4 * (h - 2*RHO) for h in widths), U**9)
        fixed = [(1-setup_loss)*bonferroni(w, h)*bonferroni(PRE, h_0) for h in (h_0, hc)]
        assert tuple(directed(v, False) for v in fixed) == {
            80: ("4.8560573e-26","4.8560387e-26"), 88: ("1.8968973e-28","1.8950376e-28"),
            96: ("7.4097554e-31","5.5500521e-31")}[level]
        print("  fixed", level, *[directed(v, False) for v in fixed])
        assert 0 < h_c_ur < hc < h_0 < p_up and theta_v < 1
        if level == 96:
            assert theta_v < F(1,2**37)
        level_data[level] = (w, p_up, half, h_0, h_c_ur, q_1, exc, c)
        print(f"  Level {level}: whole<={directed(whole, True)}, raw<={directed(raw, True)}, win<={directed(win_raw, True)}, theta<={directed(theta_v, True)}")

    # Level-80 certificate-plugged unconditional lower bounds & thresholds
    w80, p80, half80, h0_80, hcur80, q1_80, exc80, c80 = level_data[80]
    print("\n=== Level-80 Unconditional Verdict from Integer Certificate ===")
    for lbl, k0 in (("Q_cert", Q_CERT), ("Q_simple", Q_SIMPLE)):
        br, _, _ = multi_address_grover_whole(k0, v_count, w80, hcur80, h0_80, p80, setup_loss, delta=F(1, 1000))
        b1, _, _, _, _, _ = multi_address_nested_aa(
            k0, v_count, w80, hcur80, h0_80, p80, q1_80, setup_loss,
            c_in=2, c_check=14, c_read=7, delta1=F(1, 1000), delta2=F(1, 1000), use_precomp=False,
        )
        braw, wraw, _, _, _, _ = multi_address_nested_aa(
            k0, v_count, w80, hcur80, h0_80, p80, q1_80, setup_loss,
            c_in=4, c_check=28, c_read=14, delta1=F(1, 1000), delta2=F(1, 1000), use_precomp=True,
        )
        assert br > TARGET and b1 > TARGET and braw < TARGET
        assert tuple(directed(t, False) for t in (br, b1, braw, wraw)) == (
            ("1.0078376e-6", "4.9797763e-7", "2.4897370e-7", "2.4897370e-7") if k0 == Q_CERT else
            ("9.9050689e-7", "4.9028010e-7", "2.4512517e-7", "2.4512517e-7"))
        print("  device win", lbl, directed(wraw, False))
        print(f"  {lbl:8s}: row>={directed(br, False)} (>2^-21), 1c-dh>={directed(b1, False)} (>2^-21), raw>={directed(braw, False)} ({float(braw/TARGET)*100:.2f}% of 2^-21)")

    # Verify the four certified sufficient thresholds and interval certifications
    thresholds = (
        ("ref whole-row", "row", True, 940_560_988_391_789),
        ("ref 1c-dh", "1c", True, 3_847_388_748_260_598),
        ("coarse whole-row", "row", False, 152_265_855_758_414),
        ("coarse 1c-dh", "1c", False, 698_061_691_870_948),
    )
    for (lbl, kind, use_v, k_thr), thousandths in zip(thresholds, (4559,18647,738,3383)):
        assert round(F(k_thr*100000, p8)) == thousandths
        if use_v:
            if kind == "row":
                b, _, _ = multi_address_grover_whole(k_thr, v_count, w80, hcur80, h0_80, p80, setup_loss, delta=F(1, 1000))
            else:
                b, _, _, _, _, _ = multi_address_nested_aa(
                    k_thr, v_count, w80, hcur80, h0_80, p80, q1_80, setup_loss,
                    c_in=2, c_check=14, c_read=7, delta1=F(1, 1000), delta2=F(1, 1000), use_precomp=False,
                )
            assert b > TARGET
        else:
            n_iv = certify_coarse_interval(k_thr, v_count, kind, w80, hcur80, p80, q1_80, setup_loss, TARGET)
            assert n_iv == (9 if kind == "row" else 16)
            print(lbl, "contiguous intervals", n_iv)
        print(lbl, "sufficient size", k_thr)
    for t in (F(1, 2**34), F("6.1967316e-11")):
        value = PRE*w80*(p80*t+sqrt_up(p80*half80*t))+6*PRE**2*exc80
        assert value < TARGET and (t != F(1,2**34) or value < F("4.6214561e-7"))
    for t in (F(1, 2**35), F("3.0983902e-11")):
        value = PRE*w80*p80*(imbalance*t+sqrt_up(t/(F(1,2)-eta)))+(5+(1+2*eta)**2)*PRE**2*exc80
        assert value < TARGET and (t != F(1,2**35) or value < F("4.6214385e-7"))

    # Bound the analytic expression evaluated at the two mean densities.
    assert F("5.24e-8") < q1_80 < F("5.25e-8")
    assert asin_up(sqrt_up(q1_80)) < sqrt_lo(q1_80) * (1 + F("1e-7"))
    assert q1_80 + F(1, 2**90) < F("1e-7")
    assert v_count*hcur80 < F("8.44e-9") < q1_80
    max_ratio_up = F(0)
    steps = 1500
    for idx in range(steps):
        a_pt, b_pt = F(3 * idx, 2 * steps), F(3 * (idx + 1), 2 * steps)
        # On [0, b_pt], sin(x)^2 / x <= sin(x) <= b_pt for small x; else sin(b_pt)^2 / a_pt
        ub = b_pt if idx == 0 else min(b_pt, (sin_up(b_pt) ** 2) / a_pt)
        if ub > max_ratio_up:
            max_ratio_up = ub
    assert F(2,3) < max_ratio_up < F("0.725234")
    bound = F("0.725234") * (1+F("1e-7")) * PRE*p80*c80*sqrt_up(w80)/4
    assert bound < F("4.2778e-7") < TARGET
    print("grid upper", directed(max_ratio_up, True, 14), "formula ceiling", directed(bound, True, 12))
    delta = F(1,1000)
    def lower(level, count, cap):
        w,p,_,h,hc,q1,_,_ = level_data[level]
        assert count <= cap <= v_count
        args = count,cap,w,hc,h,p
        row = multi_address_grover_whole(*args,setup_loss,delta=delta)[0]
        dh = multi_address_nested_aa(*args,q1,setup_loss,2,14,7,delta1=delta,delta2=delta,use_precomp=False)[0]
        raw,device,_,cost,ri,ro = multi_address_nested_aa(*args,q1,setup_loss,4,28,14,delta1=delta,delta2=delta)
        result = tuple(directed(u,False) for u in (row,dh,raw,device))
        print(level,count,cap,*result,"inner/outer",ri,ro)
        return result, (cost,ri,ro)
    split = 7_000_000_000_000_000
    assert Q_CERT < split < v_count
    for level, pair in {
        80: ("1.3154837e-6 6.4998714e-7 3.2497385e-7", "1.3008475e-6 6.4331240e-7 3.2163665e-7"),
        88: ("8.2177690e-8 4.0865605e-8 2.0431555e-8", "8.1263357e-8 4.0444028e-8 2.0220780e-8"),
        96: ("4.4472706e-9 2.2124565e-9 1.1061606e-9", "4.3977889e-9 2.1896234e-9 1.0947448e-9")
    }.items():
        for (count,cap), expected in zip(((Q_CERT,split),(split,v_count)),pair):
            result,_ = lower(level,count,cap)
            assert " ".join(result[:3]) == expected and result[2] == result[3]

    # Standard outsourcing with a full-scalar signer. Only interior first
    # passes score, but every full-scalar pass competes for first place.
    boundary = 7_050_000_000_000_000
    assert Q_CERT < boundary < v_count
    endpoints = []
    for count, cap, odd, expected in (
        (Q_CERT, boundary, (523, 37, 77922, 3612045338), "3.2365155e-7"),
        (boundary, v_count, (523, 29, 61074, 4608471638), "3.2285014e-7"),
    ):
        _, win, blocks, cost, ri, ro = multi_address_nested_aa(
            count, cap, w80, hcur80, hcur80, p80, q1_80, setup_loss,
            4, 28, 14, delta1=delta, delta2=delta, use_precomp=True)
        assert (2*ri+1, 2*ro+1, cost, blocks) == odd
        assert win is not None and directed(win, False) == expected
        endpoints.append(win)
        print("Full-scalar outsourcing", count, cap, cost, blocks, directed(win, False, 14))
    assert directed(min(endpoints), False) == "3.2285014e-7"
    for f,diagonal,expected in (
        (F(".05"),False,"4.9938752e-7 2.4716656e-7 1.2357582e-7"),
        (F(".20"),False,"9.9877644e-7 4.9307498e-7 2.4652253e-7"),
        (F(".30"),False,"1.2232466e-6 6.0511666e-7 3.0253995e-7"),
        (F(19644,60000),False,"1.2778878e-6 6.3104667e-7 3.1550416e-7"),
        (F(19644,60000),True,"1.7017959e-6 8.4038096e-7 4.2016495e-7")):
        count = int(f*p8)
        if f <= F(".20"):
            assert count <= Q_CERT
        result,_ = lower(80,count,count if diagonal else v_count)
        assert " ".join(result[:3]) == expected and result[2] == result[3]
    # Parameter evaluations, without any assumption on the true count.
    for f,k,low,high_t,endpoint in (
        (F(".283"),5838999821843569,F("4.22343e-7"),F("4.22443e-7"),"4.2161604e-7"),
        (F(".30"),6189752461318272,F("4.23041e-7"),F("4.23142e-7"),"4.2235002e-7")):
        assert int(f*p8)==k and w80*k*p80 > F("1.256433")
        result,(cost,ri,ro) = lower(80,k,k)
        assert result[2] == endpoint and (ri,ro)==(261,15) and cost==31*(4*523+14)
        ratio = k*hcur80/q1_80
        alo = 31*asin_lo(sin_lo(523*asin_lo(sqrt_lo(q1_80)))*sqrt_lo(ratio))
        ahi = 31*asin_up(sin_up(523*asin_up(sqrt_up(q1_80)))*sqrt_up(ratio))
        assert 0 < alo <= ahi <= F(3,2)
        gl,gu = power_bounds(1-k*p80,w80)
        scale = F(PRE,cost)*h0_80/(k*p80)
        left,right = scale*(1-gu)*sin_lo(alo)**2, scale*(1-gl)*sin_up(ahi)**2
        print("T interval", directed(left,False,12),directed(right,True,12))
        assert low < left <= right < high_t

    k = int(F(".37")*p8)
    assert lower(80,k,k)[0][2] == "4.1554440e-7"

    # Tolerable pre-salt query budget P_max table (total forgery <= 2^-21 and beta <= 2^-21 at Q_on = 2^20)
    print("\n=== Tolerable Pre-Salt Query Budget P_max (target = 2^-21, Q_on = 2^20) ===")
    hid80_beta_48, hid80_win_48 = hidden_total_bound(80, q, pf, m, PRE)
    assert hid80_beta_48 < F("3.00725e-8") and hid80_win_48 < F("3.08882e-8")

    pmax_hid80_win = binsearch_pmax(lambda pr, root=sqrt_up: hidden_total_bound(80, q, pf, m, pr, root=root)[1])
    pmax_hid80_beta = binsearch_pmax(lambda pr, root=sqrt_up: hidden_total_bound(80, q, pf, m, pr, root=root)[0])
    assert (pmax_hid80_win, pmax_hid80_beta) == (4424266169959788, 4454289412364138)
    print(f"  Hidden-80 (raw):  win<=2^-21: P_max = {pmax_hid80_win:,d} (2^{log2(pmax_hid80_win):.4f}) | beta<=2^-21: {pmax_hid80_beta:,d} (2^{log2(pmax_hid80_beta):.4f})")

    for level in (80, 88, 96):
        w, p_up, half, _, _, _, exc, c = level_data[level]
        def pub_raw_beta(pr: int, root=sqrt_up) -> F:
            return pr * (p_up + c * root(w * p_up * half)) + 6 * pr**2 * exc
        def pub_raw_win(pr: int, root=sqrt_up) -> F:
            return raw_certificate(pub_raw_beta(pr, root), p_up + exc, w, m, pre=pr, root=root)[0]
        def pub_row_beta(pr: int, root=sqrt_up) -> F:
            return pr * (imbalance * p_up + c * root(w * p_up * p_up / (F(1, 2) - eta))) + (5 + (1 + 2 * eta) ** 2) * pr**2 * exc

        pmax_win = binsearch_pmax(pub_raw_win)
        pmax_beta = binsearch_pmax(pub_raw_beta)
        pmax_row = binsearch_pmax(pub_row_beta)
        assert (pmax_win, pmax_beta, pmax_row) == {
            80: (56502770676234, 56881009672155, 40222081053950),
            88: (909798860125868, 910177727453045, 643594088623373),
            96: (14562470718190785, 14562861636297860, 10297523732226466),
        }[level]
        print(
            f"  Public-{level} (raw): win<=2^-21: P_max = {pmax_win:,d} (2^{log2(pmax_win):.4f}) | "
            f"beta_raw<=2^-21: {pmax_beta:,d} (2^{log2(pmax_beta):.4f}) | "
            f"beta_row<=2^-21: {pmax_row:,d} (2^{log2(pmax_row):.4f})"
        )

    print(f"\nAll exact-arithmetic checks passed in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
