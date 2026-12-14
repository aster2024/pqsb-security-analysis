#!/usr/bin/env python3
"""Pure standard-library numerical certificates for Section 10 of prefix_tiers_422.tex:
post-salt scalar-prefix release, completeness-free Any-pass short-prefix outsourcing,
and tightened level-88 shared-outer-table bounds and window parameters.

Uses only the Python standard library:
  - exact fractions (fractions.Fraction) with outward square-root and power rounding
    on a 2^-512 grid, and
  - 560-bit (~168-decimal-digit) directed fixed-point interval arithmetic (RIV) with
    certified Taylor enclosures for pi, ln(2), exp, ln, sin, and cos.

Run from the repository root (or from inside code/) with assertions enabled:
    python3 -B code/prefix_postsalt.py
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("Run without -O: assertions are required.")

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb, factorial, isqrt, log2, perm, prod
import time

# ============================================================================
# 1. Directed 2^-512 rational helpers and 560-bit fixed-point interval engine
# ============================================================================
GRID = 1 << 512
BITS = 560
ONE = 1 << BITS


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def r_up(x: F) -> F:
    return F(cdiv(x.numerator * GRID, x.denominator), GRID)


def r_dn(x: F) -> F:
    return F((x.numerator * GRID) // x.denominator, GRID)


def sqrt_up(x: F | int) -> F:
    x = F(x)
    assert x >= 0
    num = x.numerator * (GRID * GRID)
    den = x.denominator
    k = isqrt(num // den)
    return F(k + (k * k * den < num), GRID)


def sqrt_lo(x: F | int) -> F:
    x = F(x)
    assert x >= 0
    num = x.numerator * (GRID * GRID)
    den = x.denominator
    return F(isqrt(num // den), GRID)


def power_bounds(x: F, n: int) -> tuple[F, F]:
    """Rigorous [lo, hi] for x**n (0 <= x <= 1, n >= 0) on the 2^-512 grid."""
    assert 0 <= x <= 1 and n >= 0
    a, b = x.numerator * GRID, x.denominator
    lo, hi = a // b, cdiv(a, b)
    left = right = GRID
    while n:
        if n & 1:
            left = (left * lo) // GRID
            right = cdiv(right * hi, GRID)
        lo = (lo * lo) // GRID
        hi = cdiv(hi * hi, GRID)
        n >>= 1
    return F(left, GRID), F(right, GRID)


def fmt_frac(x: F, digits: int = 8, up: bool = True) -> str:
    """Directed scientific formatting for a positive rational number."""
    x = F(x)
    assert x > 0
    e = 0
    v = x
    while v < 1:
        v *= 10
        e -= 1
    while v >= 10:
        v /= 10
        e += 1
    scaled = v * (10 ** (digits - 1))
    n = cdiv(scaled.numerator, scaled.denominator) if up else (scaled.numerator // scaled.denominator)
    if n == 10**digits:
        n //= 10
        e += 1
    s = str(n)
    out = f"{s[0]}.{s[1:]}e{e:+d}"
    assert (F(out) >= x) if up else (F(out) <= x)
    return out


class RIV:
    """Directed fixed-point interval [a / 2^BITS, b / 2^BITS] in pure Python ints."""

    __slots__ = ("a", "b")

    def __init__(self, a: int, b: int):
        assert a <= b, (a, b)
        self.a = a
        self.b = b

    @staticmethod
    def from_int(n: int) -> RIV:
        v = n << BITS
        return RIV(v, v)

    @staticmethod
    def from_frac(x: F) -> RIV:
        num = x.numerator << BITS
        den = x.denominator
        return RIV(num // den, cdiv(num, den))

    @staticmethod
    def from_str(s: str) -> RIV:
        return RIV.from_frac(F(s))

    def __add__(self, o: RIV | int) -> RIV:
        if isinstance(o, int):
            v = o << BITS
            return RIV(self.a + v, self.b + v)
        return RIV(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __sub__(self, o: RIV | int) -> RIV:
        if isinstance(o, int):
            v = o << BITS
            return RIV(self.a - v, self.b - v)
        return RIV(self.a - o.b, self.b - o.a)

    def __rsub__(self, o: int) -> RIV:
        v = o << BITS
        return RIV(v - self.b, v - self.a)

    def __neg__(self) -> RIV:
        return RIV(-self.b, -self.a)

    def __mul__(self, o: RIV | int) -> RIV:
        if isinstance(o, int):
            return RIV(self.a * o, self.b * o) if o >= 0 else RIV(self.b * o, self.a * o)
        if self.a >= 0 and o.a >= 0:
            return RIV((self.a * o.a) >> BITS, cdiv(self.b * o.b, ONE))
        p1, p2, p3, p4 = self.a * o.a, self.a * o.b, self.b * o.a, self.b * o.b
        return RIV(min(p1, p2, p3, p4) >> BITS, cdiv(max(p1, p2, p3, p4), ONE))

    __rmul__ = __mul__

    def __truediv__(self, o: RIV | int) -> RIV:
        if isinstance(o, int):
            assert o != 0
            return RIV(self.a // o, cdiv(self.b, o)) if o > 0 else RIV(self.b // o, cdiv(self.a, o))
        assert o.a > 0 or o.b < 0
        if o.a > 0:
            lo_num, hi_num = self.a << BITS, self.b << BITS
            lo_den = o.b if self.a >= 0 else o.a
            hi_den = o.a if self.b >= 0 else o.b
            return RIV(lo_num // lo_den, cdiv(hi_num, hi_den))
        return (-self) / (-o)

    def __rtruediv__(self, o: int) -> RIV:
        return RIV.from_int(o) / self

    def __pow__(self, n: int) -> RIV:
        assert isinstance(n, int) and n >= 0
        if n == 0:
            return RIV(ONE, ONE)
        if n == 2:
            if self.a >= 0:
                return RIV((self.a * self.a) >> BITS, cdiv(self.b * self.b, ONE))
            if self.b <= 0:
                return RIV((self.b * self.b) >> BITS, cdiv(self.a * self.a, ONE))
            m = max(-self.a, self.b)
            return RIV(0, cdiv(m * m, ONE))
        res = RIV(ONE, ONE)
        base = self
        k = n
        while k:
            if k & 1:
                res = res * base
            k >>= 1
            if k:
                base = base * base
        return res

    def __abs__(self) -> RIV:
        if self.a >= 0:
            return self
        if self.b <= 0:
            return RIV(-self.b, -self.a)
        return RIV(0, max(-self.a, self.b))

    def sqrt(self) -> RIV:
        assert self.a >= 0
        la = isqrt(self.a << BITS)
        hb_arg = self.b << BITS
        hb = isqrt(hb_arg)
        return RIV(la, hb + (hb * hb < hb_arg))

    def fmt_up(self, digits: int = 7) -> str:
        return fmt_frac(F(self.b, ONE), digits=digits, up=True)

    def fmt_dn(self, digits: int = 7) -> str:
        return fmt_frac(F(self.a, ONE), digits=digits, up=False)


def _init_pi_ln2() -> tuple[RIV, RIV]:
    def atan_inv(q_inv: int) -> RIV:
        s_lo = s_hi = 0
        q2 = q_inv * q_inv
        p_pow = q_inv
        k = 0
        while p_pow * (2 * k + 1) <= (ONE << 16):
            den = p_pow * (2 * k + 1)
            t_lo, t_hi = ONE // den, cdiv(ONE, den)
            if k & 1:
                s_lo -= t_hi
                s_hi -= t_lo
            else:
                s_lo += t_lo
                s_hi += t_hi
            k += 1
            p_pow *= q2
        return RIV(s_lo - 2, s_hi + 2)

    pi_iv = 16 * atan_inv(5) - 4 * atan_inv(239)
    s_lo = s_hi = 0
    p_pow = 3
    k = 0
    while p_pow * (2 * k + 1) <= (ONE << 16):
        den = p_pow * (2 * k + 1)
        s_lo += (2 * ONE) // den
        s_hi += cdiv(2 * ONE, den)
        k += 1
        p_pow *= 9
    return pi_iv, RIV(s_lo, s_hi + 2)


PI_IV, LN2_IV = _init_pi_ln2()
_FACT = [factorial(i) for i in range(120)]


def _exp_small(x_int: int, upper: bool) -> int:
    K_RED, G = 12, 32
    OG = ONE << G
    u = x_int << (G - K_RED)
    t_lo = t_hi = s_lo = s_hi = OG
    for j in range(1, 52):
        p1, p2 = t_lo * u, t_hi * u
        lo_p, hi_p = (p1, p2) if p1 <= p2 else (p2, p1)
        den = j * OG
        t_lo, t_hi = lo_p // den, cdiv(hi_p, den)
        s_lo += t_lo
        s_hi += t_hi
    v = (s_hi + 2) if upper else max(0, s_lo - 2)
    for _ in range(K_RED):
        v = cdiv(v * v, OG) if upper else ((v * v) // OG)
    return cdiv(v, 1 << G) if upper else (v >> G)


def exp_iv(x: RIV) -> RIV:
    def eval_end(val_int: int, upper: bool) -> int:
        m = (2 * val_int + LN2_IV.a) // (2 * LN2_IV.a)
        r_iv = RIV(val_int, val_int) - m * LN2_IV
        r_end = r_iv.b if upper else r_iv.a
        assert abs(r_end) <= ONE
        ev = _exp_small(r_end, upper)
        if m >= 0:
            return ev << m
        return cdiv(ev, 1 << (-m)) if upper else (ev >> (-m))

    return RIV(eval_end(x.a, False), eval_end(x.b, True))


def _log_point(y_int: int, upper: bool) -> int:
    assert y_int > 0
    bl = y_int.bit_length() - 1
    m = bl - BITS
    G = 32
    OG = ONE << G
    sh = BITS + G - bl
    z = (y_int << sh) if sh >= 0 else (cdiv(y_int, 1 << (-sh)) if upper else (y_int >> (-sh)))
    if z >= (3 * OG) // 2:
        m += 1
        z = cdiv(z, 2) if upper else (z >> 1)
    for _ in range(12):
        arg = z * OG
        r = isqrt(arg)
        z = (r + (r * r < arg)) if upper else r
    num, den = z - OG, z + OG
    w_lo, w_hi = (num * OG) // den, cdiv(num * OG, den)
    w2_lo = min(w_lo * w_lo, w_hi * w_hi) // OG
    w2_hi = cdiv(max(w_lo * w_lo, w_hi * w_hi), OG)
    p_lo, p_hi = w_lo, w_hi
    s_lo = s_hi = 0
    for k in range(25):
        s_lo += p_lo // (2 * k + 1)
        s_hi += cdiv(p_hi, 2 * k + 1)
        q1, q2, q3, q4 = p_lo * w2_lo, p_lo * w2_hi, p_hi * w2_lo, p_hi * w2_hi
        p_lo = min(q1, q2, q3, q4) // OG
        p_hi = cdiv(max(q1, q2, q3, q4), OG)
    ln_z = cdiv((s_hi + 2) * 8192, 1 << G) if upper else (((s_lo - 2) * 8192) >> G)
    return ln_z + m * ((LN2_IV.b if upper else LN2_IV.a) if m >= 0 else (LN2_IV.a if upper else LN2_IV.b))


def log_iv(y: RIV) -> RIV:
    return RIV(_log_point(y.a, False), _log_point(y.b, True))


def _sincos_point(x_int: int) -> tuple[RIV, RIV]:
    hp = PI_IV / 2
    q_rot = (2 * x_int + hp.a) // (2 * hp.a)
    r_iv = RIV(x_int, x_int) - q_rot * hp
    r2 = r_iv**2
    sin_s, cos_s = RIV(0, 0), RIV(0, 0)
    p_sin, p_cos = r_iv, RIV(ONE, ONE)
    for k in range(59):
        tc = p_cos / _FACT[2 * k]
        ts = p_sin / _FACT[2 * k + 1]
        if k & 1:
            cos_s = cos_s - tc
            sin_s = sin_s - ts
        else:
            cos_s = cos_s + tc
            sin_s = sin_s + ts
        p_cos = p_cos * r2
        p_sin = p_sin * r2
    sin_s = RIV(sin_s.a - 2, sin_s.b + 2)
    cos_s = RIV(cos_s.a - 2, cos_s.b + 2)
    m = q_rot & 3
    if m == 0:
        return sin_s, cos_s
    if m == 1:
        return cos_s, -sin_s
    if m == 2:
        return -sin_s, -cos_s
    return -cos_s, sin_s


def sin_iv(x: RIV) -> RIV:
    if x.a == x.b:
        return _sincos_point(x.a)[0]
    mid = (x.a + x.b) >> 1
    rad = cdiv(x.b - x.a, 2)
    sm = _sincos_point(mid)[0]
    return RIV(max(-ONE, sm.a - rad), min(ONE, sm.b + rad))


def cos_iv(x: RIV) -> RIV:
    if x.a == x.b:
        return _sincos_point(x.a)[1]
    mid = (x.a + x.b) >> 1
    rad = cdiv(x.b - x.a, 2)
    cm = _sincos_point(mid)[1]
    return RIV(max(-ONE, cm.a - rad), min(ONE, cm.b + rad))


D = RIV.from_str
Di = RIV.from_int
Df = RIV.from_frac
sq = lambda v: v.sqrt()


# ============================================================================
# 2. Exact protocol constants and baseline quantities (Section 2, Theorem 8)
# ============================================================================
N = 113
H_EDGES = 8
U = 1 << 256
V_SHORT = 1 << 160
D_GAP = 432420386565659656852420866394968145599
Q_ORD = U - D_GAP
P_FIELD = U - (1 << 32) - 977

P48 = 1 << 48
QON20 = 1 << 20
QON32 = 1 << 32
W80 = 1 << 28
W88 = 1 << 36
W_MAINT = 1_107_732_586

TARGET_F = F(1, 1 << 21)
TARGET_IV = Df(TARGET_F)

LO_Q = 5_147_241_831_340_797
HI_Q = 7_907_044_076_170_321
MC_Q = 6_724_262_931_725_001

PRESALT52_WIN_FULL_UB = F("6.9932023e-7")
PRESALT52_WIN_LB = F("5.7411343e-7")
WALK88_WIN_BUDGET = 3_914_303_709_813_618
OLD88_WIN_PMAX = 909_798_860_125_868


def high_byte(v: int) -> int:
    return (1 << (8 * v - 1)) - 1 if v > 0 else 0


L_CELL = high_byte(31)
H_STEP = ((Q_ORD - 1) // 2 - 2 * L_CELL) // N
M_CELL = H_STEP - 2 * L_CELL - 1
assert H_STEP - M_CELL + 1 == 1 << 248
DELTA_0_F = F(comb(N, 2)) * (F(1, U) + F(1, V_SHORT))
C_GEOM_F = F("0.638174")


def compute_e_star(ds: tuple[int, ...], widths: tuple[int, ...]) -> F:
    def pairs(lim_d: int, bound: int) -> int:
        def cnt(w: int, top: int) -> int:
            return max(0, min(high_byte(w), top) - high_byte(w - 1))

        return sum(
            cnt(a, bound) * cnt(b, Q_ORD - 1)
            for a in range(1, 34)
            for b in range(1, 34)
            if a + b <= lim_d - 7
        )

    per_edge = {
        di: F(4 * high_byte(di - 40), Q_ORD)
        + F(256 * (16 * pairs(di, Q_ORD - 1) + 48 * pairs(di, P_FIELD - Q_ORD - 1)), Q_ORD**2)
        for di in set(ds)
    }
    errs = [per_edge[di] for di in ds]
    tot = F(0)
    for mask in range(1, 1 << 8):
        bad = [i for i in range(8) if (mask >> i) & 1]
        ord_prod = prod(F(4 * widths[i], Q_ORD) for i in range(8) if i not in bad)
        cands = [errs[i] * ord_prod for i in bad]
        cands.extend(errs[i] * errs[j] for i, j in combinations(bad, 2) if j - i >= 2)
        tot += min(cands)
    return F(2 * Q_ORD, U) ** 9 * tot


def level_params(level: int) -> dict:
    d1 = {80: 56, 88: 55, 96: 54}[level]
    ds = (d1,) + (59,) * 7
    ell_lo = tuple(1 << (8 * (di - 28) - 9) for di in ds)
    l_hi = tuple(high_byte(di - 28) for di in ds)
    widths = tuple(l_hi[i] - ell_lo[i] + 1 for i in range(8))
    a0 = prod(4 * w for w in widths)
    p_up = F(a0 * (Q_ORD + 511 * D_GAP), U**9)
    p_1 = F(a0 * (U + 1022 * D_GAP), U**9)
    h_0 = F(a0 * (Q_ORD - 16), U**9)
    r52, r88, r96 = 1 << 204, 1 << 168, 1 << 160
    hc52 = F((Q_ORD - 16 * r52) * prod(4 * (w - 2 * r52) for w in widths), U**9)
    hcp52 = F((Q_ORD - 16 * r52 - 9 * D_GAP) * prod(4 * (w - 2 * r52) for w in widths), U**9)
    hcp88 = F((Q_ORD - 16 * r88 - 9 * D_GAP) * prod(4 * (w - 2 * r88) for w in widths), U**9)
    hcp96 = F((Q_ORD - 16 * r96 - 9 * D_GAP) * prod(4 * (w - 2 * r96) for w in widths), U**9)
    e_star = compute_e_star(ds, widths)
    return {
        "ds": ds,
        "ell_lo": ell_lo,
        "l_hi": l_hi,
        "widths": widths,
        "a0": a0,
        "p": p_up,
        "p1": p_1,
        "h0": h_0,
        "hc52": hc52,
        "hcp52": hcp52,
        "hcp88": hcp88,
        "hcp96": hcp96,
        "e_star": e_star,
        "alpha": p_up + e_star,
    }


LP80 = level_params(80)
LP88 = level_params(88)


def bucket_stats(b: int, two_w1: int) -> tuple[int, F, F, F]:
    """Return (occ, gamma_b, f_bar_b, p_bnd) for b public bits."""
    rho = 1 << (256 - b)
    occ = 0
    sum_min = 0
    p_full = F(1)
    for a in range(N):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        b_lo, b_hi = left // rho, right // rho
        occ += b_hi - b_lo + 1
        if b_lo == b_hi:
            sum_min += min(M_CELL, two_w1)
            p_full = F(0)
        else:
            n_l = (b_lo + 1) * rho - left
            n_r = right - b_hi * rho + 1
            n_f = b_hi - b_lo - 1
            assert n_l + n_r + n_f * rho == M_CELL
            sum_min += min(n_l, two_w1) + min(n_r, two_w1) + n_f * min(rho, two_w1)
            v0 = (left + rho - 1) // rho
            v1 = (right + 1) // rho
            p_full *= F((v1 - v0) * rho, M_CELL)
    return occ, F(occ, M_CELL), F(sum_min, N * M_CELL), 1 - p_full


GAMMA_0_F = bucket_stats(0, 2 * LP80["widths"][0])[1]
assert GAMMA_0_F == F(N, M_CELL)
GAMMA_52_F = bucket_stats(52, 2 * LP80["widths"][0])[1]
GAMMA_88_F = bucket_stats(88, 2 * LP80["widths"][0])[1]
GAMMA_96_F = bucket_stats(96, 2 * LP88["widths"][0])[1]
assert GAMMA_52_F == F(246_290_604_621_936, M_CELL) < F(1, 1 << 197)


def check_commitment_disjointness_and_geom() -> None:
    reserved_fixed = {4, 13, 20, 31, 32, 34, 36, 43, 59, 60, 152, 2036, 2686, 2845}
    out_2_or_p2a = {31 + 43, 32 + 43, 34 + 43, 43 + 43, 31 + 43 + 13, 32 + 43 + 13, 34 + 43 + 13, 43 + 43 + 13}
    assert out_2_or_p2a == {74, 75, 77, 86, 87, 88, 90, 99}
    out_3_fixed_chg = set(range(105, 130))
    canonical_bip143 = {2845} | {156 + 1 + 2 + 15 * (8 - j) + 35 for j in range(1, 9)}
    assert canonical_bip143.issubset({2845} | set(range(194, 300)))
    all_reserved = reserved_fixed | set(range(74, 100)) | out_3_fixed_chg | set(range(194, 300))
    assert 800 not in all_reserved

    a, b = F("1.256430"), F("1.256433")
    for w in (1 << 28, 1 << 29, 1 << 30, W_MAINT, 1 << 31, 1 << 32, 1 << 36, 1 << 37, 1 << 38, 1 << 39):
        lo_a, _ = power_bounds(1 - a / w, w - 1)
        _, hi_b = power_bounds(1 - b / w, w - 1)
        assert lo_a * (1 + (2 * w - 1) * a / w) > 1
        assert hi_b * (1 + (2 * w - 1) * b / w) < 1
        lo_w, _ = power_bounds(1 - b / w, w)
        assert (1 - lo_w) ** 2 < C_GEOM_F * C_GEOM_F * a


def pmax_bisect_frac(fn, lo: int, hi: int) -> int:
    """Certify fn(P_max, sqrt_up) <= 2^-21 < fn(P_max + 1, sqrt_lo)."""
    assert fn(lo, sqrt_up) <= TARGET_F
    assert fn(hi, sqrt_lo) > TARGET_F
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fn(mid, sqrt_up) <= TARGET_F:
            lo = mid
        else:
            hi = mid
    assert fn(lo, sqrt_up) <= TARGET_F < fn(lo + 1, sqrt_lo)
    return lo


# ============================================================================
# 3. Variant (a): Adaptive SSP reduction and post-salt prefix release
# ============================================================================
def beta_any_drift(level: int, b_rest: int, P_val: int, W_val: int, root=sqrt_up) -> F:
    lp = LP80 if level == 80 else LP88
    p, p1, e = lp["p"], lp["p1"], lp["e_star"]
    _, gam, fbar, _ = bucket_stats(b_rest, 2 * lp["widths"][0])
    m_any = W_val * p
    k_list = W_val * HI_Q * p
    cmp_term = P_val * m_any * (HI_Q * p + root(HI_Q * p1 * fbar))
    return (root(cmp_term) + 2 * P_val * root(gam)) ** 2 + 6 * (P_val**2) * k_list * e


def beta_first_drift(level: int, b_rest: int, P_val: int, W_val: int, h_min: F, root=sqrt_up) -> F:
    lp = LP80 if level == 80 else LP88
    p, p1, e = lp["p"], lp["p1"], lp["e_star"]
    _, gam, fbar, _ = bucket_stats(b_rest, 2 * lp["widths"][0])
    cmp_term = P_val * (p + C_GEOM_F * root((p / h_min) * W_val * p * p1 * fbar))
    return (root(cmp_term) + 2 * P_val * root(gam)) ** 2 + 6 * (P_val**2) * e


def beta_late_leak_any(level: int, W_val: int, P0_val: int, P1_val: int, b0: int = 0, root=sqrt_up) -> F:
    lp = LP80 if level == 80 else LP88
    p, p1, e = lp["p"], lp["p1"], lp["e_star"]
    m_any = W_val * p
    k_list = W_val * HI_Q * p
    _, g0, f0, _ = bucket_stats(b0, 2 * lp["widths"][0])
    _, g52, f52, _ = bucket_stats(52, 2 * lp["widths"][0])
    r0 = m_any * (HI_Q * p + root(p1 * HI_Q * f0))
    r52 = m_any * (HI_Q * p + root(p1 * HI_Q * f52))
    return (root(P0_val * r0 + P1_val * r52) + 2 * P0_val * root(g0) + 2 * P1_val * root(g52)) ** 2 + 6 * ((P0_val + P1_val) ** 2) * k_list * e


def win_ssp_frac(
    beta_val: F,
    level: int,
    W_val: int,
    P_val: int,
    Q_on: int = QON20,
    k_online: F = F(1),
    gamma_priv: F = GAMMA_52_F,
    is_mode_a: bool = True,
    has_com800: bool = False,
    root=sqrt_up,
) -> F:
    lp = LP80 if level == 80 else LP88
    N_c = N if is_mode_a else 0
    I_chg = 1 if is_mode_a else 0
    I_com = 1 if has_com800 else 0
    t = 2 * (P_val + Q_on) + H_EDGES + 2 * N_c
    K = P_val + Q_on + N + 24 * W_val + 85 + N_c + I_chg + I_com
    comm = DELTA_0_F + ((root(6) * (t + 1) + 1) * root(F(N, V_SHORT)) + (2 * t + 1) * root(gamma_priv)) ** 2
    coll = F(8, U) * ((K + 2) * root(K + 1) + 1) ** 2
    sw = F(128 * (K**3), U)
    d_tot = F((4 + 2 * I_com) * P_val, 1 << 128) + (F(2 * (P_val + 1), 1 << 151) if is_mode_a else F(0))
    amp = d_tot + root(beta_val) + (root(6) * (Q_on + 3) + 1) * root(k_online * lp["alpha"])
    return comm + coll + sw + amp**2


def liveness_and_early_stop(level: int, W_val: int) -> tuple[F, F, F, F]:
    """Return (live_lo, live_hi, live_mc, exp_comp_mc) for 52-bit early-stop search."""
    lp = LP80 if level == 80 else LP88
    th_lo = LO_Q * lp["hc52"]
    th_hi = HI_Q * lp["p"]
    th_mc = MC_Q * lp["hc52"]
    _, p_fail_hi = power_bounds(1 - th_lo, W_val)
    p_fail_lo, _ = power_bounds(1 - th_hi, W_val)
    _, p_fail_mc_hi = power_bounds(1 - th_mc, W_val)
    p_fail_mc_lo, _ = power_bounds(1 - th_mc, W_val)
    live_lo = 1 - p_fail_hi
    live_hi = 1 - p_fail_lo
    live_mc = 1 - (p_fail_mc_lo + p_fail_mc_hi) / 2
    q1 = F(4 * N * Q_ORD * (lp["widths"][0] - 2 * (1 << 204)), U**2)
    n_segs = cdiv(W_val, 1 << 29)
    precomp = 62 if n_segs == 1 else 90 * n_segs
    exp_slots_mc = live_mc / th_mc
    exp_comp_mc = precomp + (4 + 16 * q1) * exp_slots_mc
    return live_lo, live_hi, live_mc, exp_comp_mc


# ============================================================================
# 4. Variant (b): Completeness-free Any-pass short-prefix bounds & batch tails
# ============================================================================
def edge1_l2_and_choquet_up(b: int) -> tuple[F, F, F, int]:
    rho = 1 << (256 - b)
    w1 = LP80["widths"][0]
    G0 = 2 * LP80["ell_lo"][0] - 1
    pts = sorted({-rho, 0, w1 - rho, w1, w1 + G0 - rho, w1 + G0, 2 * w1 + G0 - rho, 2 * w1 + G0})

    def n1(t: int) -> int:
        return max(0, min(t + rho, w1) - max(t, 0)) + max(0, min(t + rho, 2 * w1 + G0) - max(t, w1 + G0))

    sum_sq, supp_len, segs = 0, 0, []
    for a_p, b_p in zip(pts, pts[1:]):
        L_s = b_p - a_p
        if L_s <= 0:
            continue
        va, vb = n1(a_p), n1(b_p - 1)
        sl = 0 if L_s == 1 else (vb - va) // (L_s - 1)
        segs.append((a_p, b_p, va, vb, sl))
        sum_sq += L_s * va * va + va * sl * L_s * (L_s - 1) + sl * sl * (L_s - 1) * L_s * (2 * L_s - 1) // 6
        if va > 0 or vb > 0:
            supp_len += L_s - (1 if va == 0 else 0) - (1 if vb == 0 else 0)
    assert supp_len == 2 * w1 + G0 - 1 + rho
    l2_up = sqrt_up(F(sum_sq, rho * rho * 2 * w1))
    w_max = F(max(n1(p_p) for p_p in pts), rho)

    u_breaks = sorted({F(0), w_max} | {F(v, rho) for seg in segs for v in (seg[2], seg[3]) if 0 <= v <= rho})
    ch_num = F(0)
    for u0, u1 in zip(u_breaks, u_breaks[1:]):
        if u1 <= u0:
            continue
        cc, cs = F(0), F(0)
        for a_p, b_p, va, vb, sl in segs:
            L_s = b_p - a_p
            if sl == 0:
                if F(va, rho) >= u1:
                    cc += L_s
            elif sl > 0:
                if F(vb, rho) <= u0:
                    continue
                if F(va, rho) >= u1:
                    cc += L_s
                else:
                    cc += F(vb, sl) + 1
                    cs += F(rho, sl)
            else:
                asl = -sl
                if F(va, rho) <= u0:
                    continue
                if F(vb, rho) >= u1:
                    cc += L_s
                else:
                    cc += F(va, asl) + 1
                    cs += F(rho, asl)
        s0, s1 = cc - cs * u0, cc - cs * u1
        assert s0 >= s1 >= 0
        if cs == 0:
            ch_num += sqrt_up(s0) * (u1 - u0)
        else:
            ch_num += F(2, 3) * (u1 - u0) * (s0**2 + s0 * s1 + s1**2) / (s0 * sqrt_lo(s0) + s1 * sqrt_lo(s1))
    ch_up = ch_num / sqrt_lo(F(2 * w1))
    return l2_up, ch_up, w_max, supp_len


def anypass_levelset_win_frac(
    b: int,
    P_val: int,
    W_val: int,
    Q_on: int = QON20,
    signer: str = "priv52",
    is_mode_a: bool = True,
    root=sqrt_up,
) -> tuple[F, F]:
    """Certify (beta_Any, win_Any) on the 2^-512 rational grid via Theorem 17A Choquet level sets."""
    assert P_val >= N + 24 * W_val + 85
    rho = 1 << (256 - b)
    t_star = F(LP80["a0"], Q_ORD**8)
    zeta = F("0.0045")
    _, gamma_b, _, p_bnd = bucket_stats(b, 2 * LP80["widths"][0])
    _, ch_up, w_max, _ = edge1_l2_and_choquet_up(b)

    wide_supp_hi = prod(1 + F(rho, wi) for wi in LP80["widths"][1:])
    tm = HI_Q * t_star * (1 + F(rho, LP80["widths"][0])) * wide_supp_hi
    assert sqrt_up(tm) + sqrt_up(2 * (1 - F(Q_ORD, U) ** 5)) < F("0.001")
    eta = root(tm) / (1 - tm)
    Jm = 1 + eta**2 + F("0.73") ** 2 * eta / zeta
    cm = F(U, 3 * Q_ORD) + zeta / 2 + zeta**2 / 2 + eta / 8
    wide_infl = prod(root(1 + F(rho, wi)) for wi in LP80["widths"][1:]) if root is sqrt_up else sqrt_lo(wide_supp_hi)
    eff_ch = (1 - p_bnd) * ch_up * wide_infl + p_bnd
    wmax_avg = (1 - p_bnd) * w_max + p_bnd

    b_col = F(99 * P_val + 36, U)
    assert F("0.724") + sqrt_up(b_col) < F("0.73")
    del_P = F(9216 * P_val, 1 << 128) + F(4 + 64 * (4 * P_val) ** 4, U) + 32 * P_val * root(b_col)
    D_level = Jm * (cm * root(HI_Q * t_star) * eff_ch / (1 - tm) + wmax_avg * (1 + zeta * eta) * del_P)

    ell_lift = HI_Q * LP80["p"] * F(511 * D_GAP, Q_ORD)

    if signer in ("priv52", "priv88"):
        h_pol = LP80["hc52"] if signer == "priv52" else LP80["hcp88"]
        gam_priv = GAMMA_52_F if signer == "priv52" else GAMMA_88_F
        lo_pow, hi_pow = power_bounds(1 - h_pol, W_val)
        m_any = (1 - lo_pow) if root is sqrt_up else (1 - hi_pow)
        k_list = W_val * HI_Q * h_pol
        e_lift = P_val * W_val * h_pol * (ell_lift + root(2 * ell_lift))
        beta_v = (root(P_val * m_any * D_level + e_lift) + 2 * P_val * root(gamma_b)) ** 2 + 6 * (P_val**2) * k_list * LP80["e_star"]
        win_v = win_ssp_frac(beta_v, 80, W_val, P_val, Q_on=Q_on, k_online=k_list, gamma_priv=gam_priv, is_mode_a=is_mode_a, root=root)
        return beta_v, win_v

    if signer == "full":
        _, win_88 = anypass_levelset_win_frac(b, P_val, W_val, Q_on=Q_on, signer="priv88", is_mode_a=is_mode_a, root=root)
        lo_p, hi_p = power_bounds(1 - LP80["p"], W_val)
        m_any_f = (1 - lo_p) if root is sqrt_up else (1 - hi_p)
        e_lift_f = P_val * W_val * LP80["p"] * (ell_lift + root(2 * ell_lift))
        beta_f = (root(P_val * m_any_f * D_level + e_lift_f) + 2 * P_val * root(gamma_b)) ** 2 + 6 * (P_val**2) * (W_val * HI_Q * LP80["p"]) * LP80["e_star"]
        N_c = N if is_mode_a else 0
        I_chg = 1 if is_mode_a else 0
        K_t = P_val + Q_on + N + 24 * W_val + 85 + N_c + I_chg
        sw_t = F(128 * (K_t**3), U)
        d_salt = F(4 * P_val, 1 << 128) + (F(2 * (P_val + 1), 1 << 151) if is_mode_a else F(0))
        coup = W_val * HI_Q * (LP80["p"] - LP80["hcp88"])
        p_g2 = (root(win_88 + sw_t) + d_salt) ** 2
        win_f = (root(p_g2 + coup) + d_salt) ** 2 + sw_t
        return beta_f, win_f

    raise ValueError(signer)


def binomial_upper_tail_iv(w_trials: int, p_prob: RIV, k_cap: int) -> RIV:
    """Rigorous upper bound on Pr[Binomial(w_trials, p_prob) > k_cap] in 560-bit RIV."""
    k1 = Di(k_cap + 1)
    mu = p_prob * w_trials
    assert k1.a > mu.b
    log_fact = sum((log_iv(Di(i)) for i in range(1, k_cap + 2)), Di(0))
    log_term = k1 * log_iv(p_prob * w_trials) - log_fact - p_prob * (w_trials - (k_cap + 1))
    ratio = p_prob * (w_trials - (k_cap + 1)) / ((1 - p_prob) * (k_cap + 2))
    assert ratio.b < ONE
    series_ub = exp_iv(log_term) / (1 - ratio)

    q_frac = RIV.from_frac(F(k_cap + 1, w_trials))
    kl = q_frac * log_iv(q_frac / p_prob) + (1 - q_frac) * log_iv((1 - q_frac) / (1 - p_prob))
    chernoff_ub = exp_iv(-kl * w_trials)
    ub = min(series_ub.b, chernoff_ub.b)
    return RIV(ub, ub)


def certify_b29_dyadic_walsh_any() -> tuple[RIV, RIV]:
    """Certify the 1,034-piece exact-weight dyadic-Walsh Any-pass win bound at b = 29, W = 2^28."""
    b = 29
    rho = 1 << (256 - b)
    n_groups = (40, 43, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 60)
    thresholds = {
        40: ("0.504", "0.642"), 43: ("0.486", "0.630"), 45: ("0.477", "0.624"),
        47: ("0.468", "0.618"), 48: ("0.465", "0.618"), 49: ("0.462", "0.615"),
        50: ("0.459", "0.612"), 51: ("0.456", "0.612"), 52: ("0.453", "0.609"),
        53: ("0.450", "0.609"), 54: ("0.447", "0.603"), 55: ("0.447", "0.600"),
        56: ("0.444", "0.594"), 58: ("0.441", "0.588"), 60: ("0.438", "0.579"),
    }

    prods_by_k = []
    for k in RESONANT_SET:
        cur = [Di(2)]
        for a in range(1, 14):
            cs = cos_iv(PI_IV * (2 * k) / (1 << a))
            fp, fm = (1 + cs) / 2, (1 - cs) / 2
            nxt = []
            for val in cur:
                nxt.append(val * fp)
                nxt.append(val * fm)
            cur = nxt
        prods_by_k.append(cur)
    later_fac_k = [sin_iv(PI_IV * k / 16384) ** 2 for k in RESONANT_SET]
    mx_13 = max(sum((prods_by_k[ik][m] for ik in range(len(RESONANT_SET))), Di(0)).b for m in range(8192))
    mx_lat = max(sum((prods_by_k[ik][m] * later_fac_k[ik] for ik in range(len(RESONANT_SET))), Di(0)).b for m in range(8192))
    c_res13, c_later = RIV(mx_13, mx_13), RIV(mx_lat, mx_lat)
    x_max = PI_IV * (1 << 33) / (U // 2)
    c_denom = PI_IV * (1 - (x_max**2) / 6)
    c_tail = Di(2) / (15 * (c_denom**2)) + Df(F(1, 2 * ((1 << 20) - 1)))
    assert c_res13.b < D("0.2115765").a and c_later.b < D("0.0038").a and c_tail.b < D("0.013514").a

    L_ub = [Di(1)]
    for r in range(1, 5):
        M_base = 256
        M0 = M_base << r
        w_full = [Di(0)] * (M0 + 1)
        for j in range(M0 // 2 + 1):
            val = (1 + abs(cos_iv(PI_IV * j / M0))) / 2
            w_full[j] = w_full[M0 - j] = val
        g_cur = [Di(1)] * (M0 + 1)
        stride = 1
        for step_i in range(r):
            M_nxt = M0 >> (step_i + 1)
            stride_nxt = stride << 1
            g_cur = [w_full[idx * stride_nxt] * (g_cur[idx] + g_cur[M_nxt + idx]) for idx in range(M_nxt + 1)]
            stride = stride_nxt
        grid_mx = max(v.b for v in g_cur)
        lip_err = PI_IV * ((1 << r) - 1) / (2 * M_base)
        ub_r = grid_mx + lip_err.b
        L_ub.append(RIV(ub_r, ub_r))
    for r in (1, 2, 3):
        ub_v = (L_ub[r] * L_ub[4]).b
        L_ub.append(RIV(ub_v, ub_v))
    L_ub.append(Di(55))

    v_m, cut_m = D("0.625"), D("5.12")
    Lmax = 1 + v_m + 2 * sq(1 - (v_m**2) / 4)
    Lmin = 1 + v_m + 2 * sq(1 - (cut_m - 1) * (v_m**2) / 4)
    mx_sl_b = max(
        x.b
        for x in (
            3 * v_m / Lmin,
            1 - 1 / Lmax,
            sq(((Lmax - 1 + v_m) / 2) ** 2 + 2 * (v_m**2)) / Lmin,
            (1 + v_m) / Lmin,
            sq(Di(2)) * v_m / Lmin,
            1 / Lmin,
            1 - 1 / (2 + sq(Di(2))),
            3 / (2 * (1 + sq(Di(2)))),
            1 / (1 + sq(Di(2))),
            Df(F(1, 3)),
        )
    )
    mx_slice = RIV(mx_sl_b, mx_sl_b)
    assert mx_slice.b < D("0.7162988190").a

    cap_A, wal_arr, mgf_arr = _get_shared_tables()
    cuts = sorted(
        {LO_Q + (HI_Q - LO_Q) * i // 1024 for i in range(1025)}
        | {n_g * cap_A for n_g in n_groups if LO_Q < n_g * cap_A < HI_Q}
    )
    res_set = set(RESONANT_SET)

    w1, l1_lo = LP80["widths"][0], LP80["ell_lo"][0]
    G0 = 2 * l1_lo - 1
    _, gamma_b_f, _, p_bnd_f = bucket_stats(b, 2 * w1)
    gamma_b = Df(gamma_b_f)
    p_bnd = Df(p_bnd_f)
    M_min = min(((L_CELL + a * H_STEP + M_CELL + 1) // rho) - cdiv(L_CELL + 1 + a * H_STEP, rho) for a in range(N))

    pts = sorted({-rho, 0, w1 - rho, w1, w1 + G0 - rho, w1 + G0, 2 * w1 + G0 - rho, 2 * w1 + G0})
    n1_int = lambda t: max(0, min(t + rho, w1) - max(t, 0)) + max(0, min(t + rho, 2 * w1 + G0) - max(t, w1 + G0))
    f_int = lambda t: n1_int(t) ** 2
    mid2 = 2 * w1 + G0 - rho
    sum_sq, supp_len, segs = 0, 0, []
    for a_pt, b_pt in zip(pts, pts[1:]):
        L_s = b_pt - a_pt
        if L_s <= 0:
            continue
        va, vb = n1_int(a_pt), n1_int(b_pt - 1)
        sl = 0 if L_s == 1 else (vb - va) // (L_s - 1)
        segs.append((a_pt, b_pt, va, vb, sl))
        sum_sq += L_s * va * va + va * sl * L_s * (L_s - 1) + sl * sl * (L_s - 1) * L_s * (2 * L_s - 1) // 6
        if va > 0 or vb > 0:
            supp_len += L_s - (1 if va == 0 else 0) - (1 if vb == 0 else 0)

    l2_fac = sq(Df(F(sum_sq, (rho**2) * 2 * w1)))
    supp_fac = Df(F(supp_len, 2 * w1))
    wide_supp_ex = Df(prod(F(wi + rho - 1, wi) for wi in LP80["widths"][1:]))
    wide_l2_ex = prod((sq(Df(1 - F(rho**2 - 1, 3 * rho * wi))) for wi in LP80["widths"][1:]), start=Di(1))

    extra_shift_k = 3 * PI_IV * Df(F(rho, Q_ORD))
    quad, lin, wide4, wide2 = Di(0), Di(0), Di(0), Di(0)
    threshold, r0 = D("2.5"), D("0.60")
    for k in range(1, 208):
        x = PI_IV * (127 * k) / (256 * N)
        er = (D("0.000761") + extra_shift_k) * k + D("1e-10")
        mu = abs(sin_iv(x * (2 * N)) / (sin_iv(x) * (2 * N))) + er
        twice = sin_iv(x * (4 * N)) / (sin_iv(x * 2) * (2 * N))
        t_pos = max(0, twice.b)
        second = (1 + RIV(t_pos, t_pos)) / 2 + er
        y = D("3.14159") * k / 256
        r_cand = (sin_iv(y) / y + D("0.004")) / D("0.996")
        r = RIV(min(ONE, r_cand.a), min(ONE, r_cand.b))
        B_arr = [Di(1)]
        grp = [Di(0) for _ in range(4)]
        res = Di(0)
        pmax = Df(F(wal_arr[k], G_GRID))
        for l in range(1, 9):
            new = sum(
                ((mu * N + 1) if j == 1 else second * N) * B_arr[l - j] * comb(N - 1, l - j)
                for j in range(1, l + 1)
            ) / (l * comb(N - 1, l))
            fl_b = max(new.b, (D("0.04") * B_arr[l - 1]).b)
            B_arr.append(RIV(fl_b, fl_b))
            term = ((r ** (l - 1) * (l * N) * B_arr[l - 1]) / (N - l)) ** 2 * second
            grp[(l & -l).bit_length() - 1] = grp[(l & -l).bit_length() - 1] + term
            if l == 1:
                w0, tau_w, L_val = r * mu, Di(1), term * (r**2)
            else:
                w0, tau_w, L_val = (r ** (l - 1)) * B_arr[l], D("0.25"), term
                zv = [(r ** (l - 1)) * (sq(second) ** j) * (mu ** (l - j)) for j in range(2, l + 1)]
                mx_u = max(((l - j + 1) * u).b for j, u in enumerate(zv, 2))
                res = res + sum(comb(l, j) * u for j, u in enumerate(zv, 2)) * RIV(mx_u, mx_u)
            b_thr = sq(tau_w) * r0
            assert b_thr.a > w0.b
            wide4 = wide4 + pmax * D("3.4") * ((L_val * (N - 1)) / (N * (N - 8))) ** 2 * b_thr / (4 * tau_w * ((b_thr - w0) ** 3))
        n1, n2 = sum(sq(g) for g in grp) ** 2, sum(grp) * 16 / 9
        norm = RIV(min(n1.a, n2.a), min(n1.b, n2.b))
        B2_val = res * (N**8) / (perm(N, 8) * 6215)
        wide2 = wide2 + pmax * B2_val / D("0.75")
        dk = (1 + r) * mu + 2 * sum(B_arr[l] * (r ** (l - 1)) for l in range(2, 9))
        bk = (threshold - 1 - dk) * D("0.245")
        ak = threshold - 1 - dk - bk
        assert ak.a > 0 and bk.a > 0
        quad = quad + D("3.4") * ((norm * (N - 1)) / (N * (N - 8))) ** 2 * 27 / (256 * (ak**3))
        lin = lin + B2_val / (2 * bk)

    dh = abs(F(H_STEP, Q_ORD) - F(127, 256 * N))
    dm = abs(F(M_CELL, Q_ORD) - F(14, 256 * N))
    dist_b_iv = Df(N * dh + dm / 2 + F(1, Q_ORD) + F(3 * rho, 2 * Q_ORD))
    low_shift_per_k = 2 * PI_IV * exp_iv(Di(1)) * dist_b_iv
    SCALE = 10**18
    shift_num = cdiv((low_shift_per_k * (G_GRID * SCALE)).b, ONE)
    bins_b = defaultdict(int)
    for k in range(1, K0_BAND + 1):
        if k in res_set:
            continue
        extra_g = cdiv(shift_num * k, SCALE)
        bins_b[cdiv(mgf_arr[k] + extra_g, 10**8)] += wal_arr[k]

    corners = sorted({t for p_pt in pts for t in (p_pt - 1, p_pt)})
    cset = set(corners)
    cterms = [(t, f_int(t + 1) - 2 * f_int(t) + f_int(t - 1)) for t in corners if f_int(t + 1) - 2 * f_int(t) + f_int(t - 1) != 0]
    isegs = []
    for a_pt, b_pt, _, _, sl in segs:
        if sl == 0:
            continue
        t_lo, t_hi = a_pt, b_pt - 1
        while t_lo < b_pt and t_lo in cset:
            t_lo += 1
        while t_hi >= t_lo and t_hi in cset:
            t_hi -= 1
        if t_lo <= t_hi:
            isegs.append((t_lo, t_hi, 2 * sl * sl))
    tv2 = sum(abs(c) for _, c in cterms) + sum((th - tl + 1) * abs(val) for tl, th, val in isegs)
    lip_theta = Df(F(2 * w1 + G0 + rho, 2))

    def max_abs_hat_on(th_a: int, th_b: int) -> RIV:
        mid = RIV((th_a + th_b) >> 1, cdiv(th_a + th_b, 2))
        sh = sin_iv(mid / 2)
        sv = sum((cos_iv(mid * Df(F(2 * t - mid2, 2))) * c for t, c in cterms), Di(0))
        for tl, th_i, val in isegs:
            sv = sv + (sin_iv(mid * Df(F(2 * th_i + 1 - mid2, 2))) - sin_iv(mid * Df(F(2 * tl - 1 - mid2, 2)))) * val / (2 * sh)
        rad = cdiv(th_b - th_a, 2)
        return abs(-sv / (4 * (sh**2) * sum_sq)) + lip_theta * RIV(rad, rad)

    al_cut, al_top = F(85, 100), F(5, 1)
    th_lo_iv, th_hi_iv = 2 * PI_IV * Df(al_cut / rho), 2 * PI_IV * Df(al_top / rho)
    mx_cut_b = max(
        max_abs_hat_on(
            (th_lo_iv + (th_hi_iv - th_lo_iv) * i / 512).a,
            (th_lo_iv + (th_hi_iv - th_lo_iv) * (i + 1) / 512).b,
        ).b
        for i in range(512)
    )
    ub_top = Di(tv2) / (sum_sq * 4 * (sin_iv(PI_IV * Df(al_top / rho)) ** 2))
    assert mx_cut_b < D("0.503").a and ub_top.b < D("0.503").a

    def bessel_iv_15(r: int) -> RIV:
        s_f = F(3, 2)
        tot = sum((s_f / 2) ** (2 * i + r) / (_FACT[i] * _FACT[i + r]) for i in range(24))
        tail = F(2) * (s_f / 2) ** (48 + r) / (_FACT[24] * _FACT[24 + r])
        return Df(tot) + RIV(0, Df(tail).b)

    I_vals = [bessel_iv_15(r) for r in range(7)]
    tail_r7 = exp_iv(D("1.5")) - I_vals[0] - 2 * sum(I_vals[1:], Di(0))
    w_cell_min = Df(F(M_min * rho, Q_ORD))
    y_max_subA = PI_IV * 6 / 64
    c_sin_subA = PI_IV * sin_iv(y_max_subA) / y_max_subA
    assert c_sin_subA.a > D("3.095").b

    subB_all = []
    for i in range(128):
        a0_f = F(1, 64) + (al_cut - F(1, 64)) * F(i, 128)
        a1_f = F(1, 64) + (al_cut - F(1, 64)) * F(i + 1, 128)
        al_iv = RIV(Df(a0_f).a, Df(a1_f).b)
        w_ub_b = min(ONE, max_abs_hat_on((2 * PI_IV * Df(a0_f / rho)).a, (2 * PI_IV * Df(a1_f / rho)).b).b)
        mgf_ub = I_vals[0] + tail_r7
        for r in range(1, 7):
            s_iv = abs(sin_iv(PI_IV * r * al_iv))
            fac_b = ONE if s_iv.a <= 0 else min(ONE, (1 / (s_iv * M_min)).b)
            mgf_ub = mgf_ub + 2 * I_vals[r] * RIV(fac_b, fac_b)
        k_sub_lo = int((a0_f * Q_ORD) // rho)
        k_sub_hi = cdiv((a1_f * Q_ORD).numerator, (a1_f * Q_ORD).denominator * rho)
        subB_all.append((k_sub_lo, k_sub_hi, RIV(w_ub_b, w_ub_b), RIV(mgf_ub.b, mgf_ub.b)))

    dyadic_bands_info = []
    for m in range(18, b + 3):
        k_lo = max(K0_BAND + 1, 1 << (m - 1))
        k_hi = (1 << m) - 1
        if F(k_lo * rho, Q_ORD) >= al_cut:
            continue
        w_dyad = 2 * L_ub[m % 8] * (L_ub[8] ** (m // 8))
        sub_list = []
        if F(k_lo * rho, Q_ORD) < F(1, 64):
            mgf_A = I_vals[0] + 2 * sum((I_vals[r] / (c_sin_subA * (r * k_lo) * w_cell_min) for r in range(1, 7)), Di(0)) + tail_r7
            sub_list.append((Di(1), RIV(mgf_A.b, mgf_A.b)))
        for k_s_lo, k_s_hi, w_ub_i, mgf_ub_i in subB_all:
            if k_s_hi >= k_lo and k_s_lo <= k_hi:
                sub_list.append((w_ub_i, mgf_ub_i))
        dyadic_bands_info.append((w_dyad, sub_list))

    exp_ratio_cache: dict[tuple[int, int], RIV] = {}
    bands_b = {}
    for n_g in n_groups:
        r_lo, R0 = D(thresholds[n_g][0]), D(thresholds[n_g][1])
        e_r = exp_iv(-r_lo)
        cap_1m = 1 - r_lo**2
        le = Di(0)
        for idx, wt in bins_b.items():
            vt = 4 * ((e_r * idx / 10000) ** n_g) / n_g
            le = le + Df(F(wt, G_GRID)) * RIV(min(cap_1m.a, vt.a), min(cap_1m.b, vt.b))
        he = Di(0)
        for w_dyad, sub_list in dyadic_bands_info:
            best_m = Di(0)
            for w_ub, mgf_ub in sub_list:
                if w_ub.b > R0.a:
                    key = (R0.a, w_ub.b)
                    er_w = exp_ratio_cache.get(key)
                    if er_w is None:
                        er_w = exp_iv(-D("1.5") * (R0 / w_ub))
                        exp_ratio_cache[key] = er_w
                    cand = (w_ub**2) * ((er_w * mgf_ub) ** n_g)
                    if cand.b > best_m.b:
                        best_m = cand
            he = he + w_dyad * (4 / (n_g * D("1.5"))) * best_m
        fl = max(
            (r_lo**2 + c_res13 * (1 - r_lo**2) + c_tail * (R0**2 - r_lo**2)).b,
            (R0**2 + c_later * (1 - R0**2)).b,
            D("0.361").b,
        )
        bands_b[n_g] = RIV(fl, fl) + le + he + D("1e-12")

    v_mat = D("0.625")
    fail_g = Df(F(207 * 3, 1250000))
    Fcost = lambda x: 1 / (2 + v_mat + sq((1 - 2 * (v_mat**2) + (v_mat**2) * x) / (1 - 2 * (v_mat**2) + 2 * (v_mat**2) * x)))
    cbar_list = []
    for l_ep in cuts[:-1]:
        n_g = max(i for i in bands_b if i * cap_A <= l_ep)
        zv = Df(F(perm(N, 8), l_ep) - 1)
        cbar_list.append(
            Fcost(bands_b[n_g] + wide4 * (zv**2) + wide2 * zv + fail_g)
            + D("0.013") * (quad * (zv**2) + lin * zv + D("6.5") * fail_g)
        )

    t0_iv = Df(F(LP80["a0"], Q_ORD**8))
    t0_max = HI_Q * t0_iv * supp_fac * wide_supp_ex
    read_c = mx_slice + sq(t0_max) + sq(2 * (1 - Df(F(Q_ORD, U) ** 4) * sq(Df(F(Q_ORD, U))))) + sq(Df(F(99 * (4 * P48) + 36, U)))
    assert read_c.b < D("0.7170").a
    read_c_sq = RIV(read_c.b, read_c.b) ** 2

    del_P0 = Df(F(9216 * P48, 1 << 128) + F(4 + 64 * (4 * P48) ** 4, U)) + 32 * P48 * sq(Df(F(99 * P48 + 36, U)))
    best_D = Di(0)
    scale_tau = 10**18
    for idx, (_, r_ep) in enumerate(zip(cuts[:-1], cuts[1:])):
        cb = cbar_list[idx]
        t_supp_r = r_ep * t0_iv * supp_fac * wide_supp_ex
        eta0_r = sq(t_supp_r) / (1 - t_supp_r)
        mean_w_c1 = sq(t0_iv * r_ep) * Df(F(U, Q_ORD)) * ((1 - p_bnd) * l2_fac * wide_l2_ex * cb + p_bnd * Df(F(1, 3)))
        A_tot = mean_w_c1 + 14 * (1 + eta0_r) * (eta0_r**2) + del_P0
        B_rd = read_c_sq * (t0_iv * r_ep) / ((1 - t_supp_r) ** 2)
        ratio_iv = B_rd / (A_tot * (1 + eta0_r**2))
        tau_num = max(1, (sq(ratio_iv).b * scale_tau) >> BITS)
        val = (1 + Df(F(tau_num, scale_tau))) * (1 + eta0_r**2) * A_tot + (1 + Df(F(scale_tau, tau_num))) * B_rd
        if val.b > best_D.b:
            best_D = val

    p_iv, hc52_iv, hcp88_iv, estar_iv = Df(LP80["p"]), Df(LP80["hc52"]), Df(LP80["hcp88"]), Df(LP80["e_star"])
    ell = HI_Q * p_iv * Df(F(511 * D_GAP, Q_ORD))

    def win_from_D(h_pol: RIV, gam_iv: RIV) -> RIV:
        m_any = 1 - exp_iv(log_iv(1 - h_pol) * W80)
        k_l = W80 * HI_Q * h_pol
        beta_a = (sq(P48 * m_any * best_D + P48 * W80 * h_pol * (ell + sq(2 * ell))) + 2 * P48 * sq(gamma_b)) ** 2 + 6 * (P48**2) * k_l * estar_iv
        t_c = 2 * (P48 + QON20) + H_EDGES + 2 * N
        K_t = P48 + QON20 + N + 24 * W80 + 85 + N + 1
        comm = Df(DELTA_0_F) + ((sq(Di(6)) * (t_c + 1) + 1) * sq(Df(F(N, V_SHORT))) + (2 * t_c + 1) * sq(gam_iv)) ** 2
        coll = 8 * ((K_t + 2) * sq(Di(K_t + 1)) + 1) ** 2 / U
        sw = Df(F(128 * (K_t**3), U))
        ds = Df(F(4 * P48, 1 << 128) + F(2 * (P48 + 1), 1 << 151))
        on_amp = (sq(Di(6)) * (QON20 + 3) + 1) * sq(k_l * (p_iv + estar_iv))
        return comm + coll + sw + (ds + sq(beta_a) + on_amp) ** 2

    w29_p52 = win_from_D(hc52_iv, Df(GAMMA_52_F))
    w29_p88 = win_from_D(hcp88_iv, Df(GAMMA_88_F))
    K_t = P48 + QON20 + N + 24 * W80 + 85 + N + 1
    sw_t = Df(F(128 * (K_t**3), U))
    ds_t = Df(F(4 * P48, 1 << 128) + F(2 * (P48 + 1), 1 << 151))
    coup = W80 * HI_Q * (p_iv - hcp88_iv)
    w29_ful = (sq((sq(w29_p88 + sw_t) + ds_t) ** 2 + coup) + ds_t) ** 2 + sw_t
    return w29_p52, w29_ful


# ============================================================================
# 5. Shared spectral helpers & Level-88 1,034-piece shared-table bound (K_hi = 2^41)
# ============================================================================
G_GRID = 10**12
K0_BAND = 1 << 17
K_HI_88 = 1 << 41
RESONANT_SET = (227, 228, 455, 456, 457, 683, 684, 911, 1139, 1367)
GROUPS_SPEC_88 = (
    (40, ".51", ".730"),
    (43, ".49", ".708"),
    (45, ".48", ".692"),
    (47, ".47", ".676"),
    (48, ".46", ".666"),
    (49, ".46", ".660"),
    (50, ".45", ".655"),
    (51, ".45", ".650"),
    (52, ".44", ".644"),
    (53, ".44", ".636"),
    (54, ".44", ".630"),
    (55, ".435", ".624"),
    (56, ".43", ".620"),
    (58, ".43", ".610"),
    (60, ".425", ".605"),
)


def sine_table(n: int) -> list[int]:
    S = 10**32
    x = F(31415926535897932384626433832795, 10**31 * n)
    a = int(S * sum((-1) ** j * x ** (2 * j + 1) / factorial(2 * j + 1) for j in range(6)))
    b = int(S * sum((-1) ** j * x ** (2 * j) / factorial(2 * j) for j in range(6)))
    assert a * a + b * b <= S * S
    s, c = 0, S
    tab = []
    for _ in range(n // 2 + 1):
        tab.append(max(0, s * G_GRID // S - 1))
        s, c = (s * b + c * a) // S, (c * b - s * a) // S
    assert tab[-1] + 2 >= G_GRID
    return tab + tab[-2:0:-1]


def bessel_trunc_F(s: F, j: int, terms: int = 16) -> F:
    return sum((s / 2) ** (2 * i + j) / (factorial(i) * factorial(i + j)) for i in range(terms))


_SHARED_TABLES = None


def _get_shared_tables():
    global _SHARED_TABLES
    if _SHARED_TABLES is not None:
        return _SHARED_TABLES
    hist = [0] * N
    for r in range(112):
        for a in range(111):
            for b_i in range(104):
                y = r - a + b_i - 2
                if 0 <= y < N:
                    hist[r + (r >= y)] += 1
    cap_A = max(hist) * 10926 * 10611 * (N - 10)
    assert cap_A == 106_182_803_938_536

    dy = sine_table(2 * K0_BAND)

    def cosup(k: int, l: int) -> int:
        return min(G_GRID, dy[((k << (18 - l)) + K0_BAND) & (2 * K0_BAND - 1)] + 2)

    cur = [2 * G_GRID]
    for l in range(17):
        step = 1 << l
        nxt = [0] * (2 * step)
        for r in range(step):
            av = cur[r]
            nxt[r] = cdiv(av * (G_GRID + cosup(r, l)), 2 * G_GRID)
            nxt[r + step] = cdiv(av * (G_GRID + cosup(r + step, l)), 2 * G_GRID)
        cur = nxt
    wal_arr = [min(G_GRID, x) for x in cur] + [min(G_GRID, cur[0])]

    M = 256 * N
    tab_cell = sine_table(M)
    coeff = [cdiv(bessel_trunc_F(F(1), j).numerator * G_GRID, bessel_trunc_F(F(1), j).denominator) for j in range(11)]
    c0 = coeff[0]
    mgf_arr = [0] * (K0_BAND + 1)
    res_set = set(RESONANT_SET)
    c_pi_14 = G_GRID * 31415926535 * 14
    M_1e10 = M * 10**10
    two_N = 2 * N
    for k in range(1, K0_BAND + 1):
        if k in res_set:
            continue
        s_tot = 0
        for j in range(1, 11):
            kj = k * j
            a = tab_cell[(kj * 127) % M]
            b_v = tab_cell[(kj * 127 * two_N) % M] + 2
            c_v = tab_cell[(kj * 14) % M] + 2
            f = min(G_GRID, (G_GRID * b_v + two_N * a - 1) // (two_N * a)) if a else G_GRID
            den = c_pi_14 * kj
            s_tot += coeff[j] * min(G_GRID, (f * c_v * M_1e10 + den - 1) // den)
        mgf_arr[k] = c0 + (2 * s_tot + G_GRID - 1) // G_GRID + 200
    _SHARED_TABLES = (cap_A, wal_arr, mgf_arr)
    return _SHARED_TABLES


def build_level88_52bit_evaluators():
    """Certify the 1,034-piece shared-outer-table curve cbar^{(88)}(Q) in pure stdlib RIV."""
    assert F(Q_ORD, 2 * K_HI_88 * LP88["widths"][0]) < F(128, 255) < F("0.503")
    err_q2u_88 = (8 * (K_HI_88 - 1) + 8 * PI_IV * K_HI_88 * (K_HI_88 - 1)) * Df(F(D_GAP, U))
    assert err_q2u_88.b < D("4.54e-13").a
    x_max_88 = PI_IV * K_HI_88 / (U // 2)
    assert (PI_IV * (1 - (x_max_88**2) / 6)).a > D("3.1415926535").b
    disc_err_88 = 2 * PI_IV * K_HI_88 * D("1.5") * exp_iv(D("1.5")) / Q_ORD
    assert disc_err_88.b < D("1e-60").a

    cap_A, wal_arr, mgf_arr = _get_shared_tables()
    bins88 = defaultdict(int)
    res_set = set(RESONANT_SET)
    for k in range(1, K0_BAND + 1):
        if k in res_set:
            continue
        bins88[cdiv(mgf_arr[k], 10**8)] += wal_arr[k]

    quad, lin, wide4, wide2 = Di(0), Di(0), Di(0), Di(0)
    threshold, r0 = D("2.5"), D("0.60")
    for k in range(1, 208):
        x = PI_IV * (127 * k) / (256 * N)
        er = D("0.000761") * k + D("1e-10")
        mu = abs(sin_iv(x * (2 * N)) / (sin_iv(x) * (2 * N))) + er
        twice = sin_iv(x * (4 * N)) / (sin_iv(x * 2) * (2 * N))
        t_pos = max(0, twice.b)
        second = (1 + RIV(t_pos, t_pos)) / 2 + er
        y = D("3.14159") * k / 256
        r_cand = (sin_iv(y) / y + D("0.004")) / D("0.996")
        r = RIV(min(ONE, r_cand.a), min(ONE, r_cand.b))
        B_arr = [Di(1)]
        grp = [Di(0) for _ in range(4)]
        res = Di(0)
        pmax = Df(F(wal_arr[k], G_GRID))
        for l in range(1, 9):
            new = sum(
                ((mu * N + 1) if j == 1 else second * N) * B_arr[l - j] * comb(N - 1, l - j)
                for j in range(1, l + 1)
            ) / (l * comb(N - 1, l))
            fl_b = max(new.b, (D("0.04") * B_arr[l - 1]).b)
            B_arr.append(RIV(fl_b, fl_b))
            term = ((r ** (l - 1) * (l * N) * B_arr[l - 1]) / (N - l)) ** 2 * second
            grp[(l & -l).bit_length() - 1] = grp[(l & -l).bit_length() - 1] + term
            if l == 1:
                w0, tau, L_val = r * mu, Di(1), term * (r**2)
            else:
                w0, tau, L_val = (r ** (l - 1)) * B_arr[l], D("0.25"), term
                zv = [(r ** (l - 1)) * (sq(second) ** j) * (mu ** (l - j)) for j in range(2, l + 1)]
                mx_u = max(((l - j + 1) * u).b for j, u in enumerate(zv, 2))
                res = res + sum(comb(l, j) * u for j, u in enumerate(zv, 2)) * RIV(mx_u, mx_u)
            b_thr = sq(tau) * r0
            assert b_thr.a > w0.b
            wide4 = wide4 + pmax * D("3.4") * ((L_val * (N - 1)) / (N * (N - 8))) ** 2 * b_thr / (4 * tau * ((b_thr - w0) ** 3))
        n1, n2 = sum(sq(g) for g in grp) ** 2, sum(grp) * 16 / 9
        norm = RIV(min(n1.a, n2.a), min(n1.b, n2.b))
        B2_val = res * (N**8) / (perm(N, 8) * 6215)
        wide2 = wide2 + pmax * B2_val / D("0.75")
        dk = (1 + r) * mu + 2 * sum(B_arr[l] * (r ** (l - 1)) for l in range(2, 9))
        bk = (threshold - 1 - dk) * D("0.245")
        ak = threshold - 1 - dk - bk
        assert ak.a > 0 and bk.a > 0
        quad = quad + D("3.4") * ((norm * (N - 1)) / (N * (N - 8))) ** 2 * 27 / (256 * (ak**3))
        lin = lin + B2_val / (2 * bk)

    cuts = sorted(
        {LO_Q + (HI_Q - LO_Q) * i // 1024 for i in range(1025)}
        | {n_g * cap_A for n_g, _, _ in GROUPS_SPEC_88 if LO_Q < n_g * cap_A < HI_Q}
    )
    assert len(cuts) - 1 == 1034

    I0_15 = Df(bessel_trunc_F(F(3, 2), 0))
    base_hi1 = (I0_15 + D("1e-14")) * (1 + 1 / (D("0.00048") * K0_BAND)) + disc_err_88
    base_hi2 = (I0_15 + D("1e-14")) * (1 + 1 / (D("0.00048") * (1 << 33))) + disc_err_88

    # Precompute exp(-1.5 * R0) once across the 3-decimal grid [0.580, 0.748]:
    exp_r0_cache = {
        r0_int: (Df(F(r0_int, 1000)), exp_iv(-Df(F(r0_int, 1000)) * D("1.5")))
        for r0_int in range(580, 750, 2)
    }

    bands88 = {}
    for n_g, low_s, _ in GROUPS_SPEC_88:
        r_lo = D(low_s)
        er_lo = exp_iv(-r_lo)
        le = Di(0)
        cap_1m = 1 - r_lo**2
        for idx, wt in bins88.items():
            v_term = 4 * ((er_lo * idx / 10000) ** n_g) / n_g
            m_term = RIV(min(cap_1m.a, v_term.a), min(cap_1m.b, v_term.b))
            le = le + Df(F(wt, G_GRID)) * m_term
        best_band = None
        for R0, er0 in exp_r0_cache.values():
            if not (r_lo.b < R0.a and D("0.503").b < R0.a):
                continue
            he1 = 4 * (55**4) * 4 / (n_g * D("1.5")) * ((er0 * base_hi1) ** n_g)
            he2 = 4 * (55**5) * 4 / (n_g * D("1.5")) * ((er0 * base_hi2) ** n_g)
            fl1 = (r_lo**2 + D("0.212") * (1 - r_lo**2) + D("0.014") * (R0**2 - r_lo**2)).b
            fl2 = (R0**2 + D("0.015") * (1 - R0**2)).b
            fl = max(fl1, fl2, D("0.361").b)
            cand = RIV(fl, fl) + le + he1 + he2 + 2 * err_q2u_88
            if best_band is None or cand.b < best_band.b:
                best_band = cand
        assert best_band is not None
        bands88[n_g] = best_band

    v_mat = D("0.625")
    fail_g = Df(F(207 * 3, 1250000))

    def Fcost(x: RIV) -> RIV:
        av = sq((1 - 2 * (v_mat**2) + (v_mat**2) * x) / (1 - 2 * (v_mat**2) + 2 * (v_mat**2) * x))
        return 1 / (2 + v_mat + av)

    cbar88 = []
    for l_ep in cuts[:-1]:
        n_g = max(i for i in bands88 if i * cap_A <= l_ep)
        zv = Df(F(perm(N, 8), l_ep) - 1)
        cbar88.append(
            Fcost(bands88[n_g] + wide4 * (zv**2) + wide2 * zv + fail_g)
            + D("0.013") * (quad * (zv**2) + lin * zv + D("6.5") * fail_g)
        )
    assert max((c * Df(F(U, Q_ORD))).b for c in cbar88) < (1 / sq(Di(8))).a
    assert max(c.b for c in cbar88) < D("0.295").a

    p88_iv = Df(LP88["p"])
    estar88_iv = Df(LP88["e_star"])
    t0_88_iv = Df(F(LP88["a0"], Q_ORD**8))
    zeta = D("0.0045")
    ell88 = HI_Q * p88_iv * Df(F(511 * D_GAP, Q_ORD))
    assert (sq(t0_88_iv * HI_Q) + sq(2 * (1 - Df(F(Q_ORD, U) ** 4) * sq(Df(F(Q_ORD, U)))))).b < D("0.001").a

    piece_core = []
    for idx, (l_ep, r_ep) in enumerate(zip(cuts[:-1], cuts[1:])):
        cb = cbar88[idx]
        eta_r = sq(t0_88_iv * r_ep) / (1 - t0_88_iv * r_ep)
        J_r = 1 + eta_r**2 + eta_r * (D("0.73") ** 2) / zeta
        c_rate = cb * Df(F(U, Q_ORD)) + zeta / 2 + (zeta**2) / 2 + eta_r / 8
        piece_core.append((l_ep, r_ep, J_r, eta_r, c_rate))

    def delta_iv(P_val: int) -> RIV:
        b_col = Df(F(99 * P_val + 36, U))
        assert (D("0.724") + sq(b_col)).b < D("0.73").a
        return Df(F(9216 * P_val, 1 << 128) + F(4 + 64 * (4 * P_val) ** 4, U)) + 32 * P_val * sq(b_col)

    def eval_b88_first(P_val: int, W_val: int, h_pol: RIV, w_mult: RIV) -> RIV:
        assert P_val >= N + 24 * W_val + 85
        a_br, b_br = Df(F("1.256430") / W_val), Df(F("1.256433") / W_val)
        del_P = delta_iv(P_val)
        exc_P = 6 * (P_val**2) * estar88_iv
        lift_P = P_val * W_val * w_mult * (ell88 + sq(2 * ell88))
        best = Di(0)
        for l_ep, r_ep, J_r, eta_r, c_rate in piece_core:
            xw = h_pol * r_ep if (h_pol * r_ep).b < a_br.a else (h_pol * l_ep if (h_pol * l_ep).a > b_br.b else None)
            pk = D("0.638174") * sq(Di(W_val)) if xw is None else sq(xw) * (1 - exp_iv(log_iv(1 - xw) * W_val)) / xw
            Rq = sq(t0_88_iv / h_pol) / (1 - t0_88_iv * r_ep)
            val = P_val * w_mult * pk * J_r * (Rq * c_rate + (1 + eta_r * zeta) * del_P / sq(h_pol * l_ep)) + exc_P + lift_P
            if val.b > best.b:
                best = val
        return best

    def eval_b88_any(P_val: int, W_val: int, w_mult: RIV) -> RIV:
        assert P_val >= N + 24 * W_val + 85
        del_P = delta_iv(P_val)
        k_list = W_val * HI_Q * w_mult
        exc_P = 6 * (P_val**2) * k_list * estar88_iv
        lift_P = P_val * W_val * w_mult * (ell88 + sq(2 * ell88))
        m_any = 1 - exp_iv(log_iv(1 - w_mult) * W_val)
        best_cs = Di(0)
        for _, _, J_r, eta_r, c_rate in piece_core:
            cs_rate = J_r * (eta_r * c_rate + (1 + eta_r * zeta) * del_P)
            if cs_rate.b > best_cs.b:
                best_cs = cs_rate
        return P_val * m_any * best_cs + exc_P + lift_P

    alpha88_iv = Df(LP88["alpha"])

    def eval_win88(beta_v: RIV, gam_v: RIV, P_val: int, W_val: int, Q_on: int, k_on: RIV, is_mode_a: bool) -> RIV:
        N_c = N if is_mode_a else 0
        I_chg = 1 if is_mode_a else 0
        q_tot = P_val + Q_on
        t_c = 2 * q_tot + H_EDGES + 2 * N_c
        K_t = q_tot + N + 24 * W_val + 85 + N_c + I_chg
        d0 = Df(DELTA_0_F)
        comm = d0 + ((sq(Di(6)) * (t_c + 1) + 1) * sq(Df(F(N, V_SHORT))) + (2 * t_c + 1) * sq(gam_v)) ** 2
        coll = 8 * ((K_t + 2) * sq(Di(K_t + 1)) + 1) ** 2 / U
        sw = Df(F(128 * (K_t**3), U))
        dsalt = Df(F(4 * P_val, 1 << 128) + (F(2 * (P_val + 1), 1 << 151) if is_mode_a else F(0)))
        on_amp = (sq(Di(6)) * (Q_on + 3) + 1) * sq(k_on * alpha88_iv)
        return comm + coll + sw + (dsalt + sq(beta_v) + on_amp) ** 2

    return eval_b88_first, eval_b88_any, eval_win88


# ============================================================================
# 6. Main certification suite
# ============================================================================
def main() -> None:
    t_start = time.time()
    check_commitment_disjointness_and_geom()

    print("=== 1. Level-80 Post-Salt Prefix Release (b_rest = 0, b_rel <= 52, P = 2^48, Q_on <= 2^20) ===")
    post_salt_windows = [
        ("2^28", 1 << 28, "3.7292038e-9", "4.1045938e-9", 29_989_105_743_537_932, 29_989_105_743_535_659),
        ("2^30", 1 << 30, "1.4916816e-8", "1.6418375e-8", 8_405_915_421_422_550, 8_405_915_421_422_494),
        ("W_maint=1,107,732,586", W_MAINT, "1.5389028e-8", "1.6938121e-8", 8_158_015_820_040_115, 8_158_015_820_040_064),
        ("2^32", 1 << 32, "5.9667261e-8", "6.5673498e-8", 2_146_374_405_065_220, 2_146_374_405_065_219),
    ]
    for label, W_val, beta_exp, win_exp, pmax_mode_a_exp, pmax_b2_cap_exp in post_salt_windows:
        beta_a = beta_any_drift(80, 0, P48, W_val, root=sqrt_up)
        k_p = W_val * HI_Q * LP80["p"]
        win_a_mode_a = win_ssp_frac(beta_a, 80, W_val, P48, QON20, k_p, GAMMA_52_F, is_mode_a=True, has_com800=False)
        win_a_com800 = win_ssp_frac(beta_a, 80, W_val, P48, QON20, k_p, GAMMA_52_F, is_mode_a=True, has_com800=True)
        win_a_b2_cap = win_ssp_frac(beta_a, 80, W_val, P48, QON20, k_p, F(1, 1 << 197), is_mode_a=False, has_com800=False)
        assert fmt_frac(beta_a, 8) == beta_exp, (label, fmt_frac(beta_a, 8), beta_exp)
        assert fmt_frac(win_a_mode_a, 8) == win_exp
        assert fmt_frac(win_a_com800, 8) == win_exp
        assert fmt_frac(win_a_b2_cap, 8) == win_exp

        fn_a = lambda pv, rt, wv=W_val, kp=k_p: win_ssp_frac(
            beta_any_drift(80, 0, pv, wv, root=rt), 80, wv, pv, QON20, kp, GAMMA_52_F, is_mode_a=True, root=rt
        )
        fn_b2 = lambda pv, rt, wv=W_val, kp=k_p: win_ssp_frac(
            beta_any_drift(80, 0, pv, wv, root=rt), 80, wv, pv, QON20, kp, F(1, 1 << 197), is_mode_a=False, root=rt
        )
        assert fn_a(pmax_mode_a_exp, sqrt_up) <= TARGET_F < fn_a(pmax_mode_a_exp + 1, sqrt_lo)
        assert fn_b2(pmax_b2_cap_exp, sqrt_up) <= TARGET_F < fn_b2(pmax_b2_cap_exp + 1, sqrt_lo)
        assert win_ssp_frac(beta_any_drift(80, 0, pmax_mode_a_exp, W_val, root=sqrt_up), 80, W_val, pmax_mode_a_exp, QON20, k_p, GAMMA_52_F, True, True, sqrt_up) <= TARGET_F
        assert win_ssp_frac(beta_any_drift(80, 0, pmax_b2_cap_exp, W_val, root=sqrt_up), 80, W_val, pmax_b2_cap_exp, QON20, k_p, F(1, 1 << 197), False, True, sqrt_up) <= TARGET_F

        live_lo, live_hi, live_mc, exp_comp = liveness_and_early_stop(80, W_val)
        _, p_fail_hi = power_bounds(1 - LO_Q * LP80["hc52"], W_val)
        if W_val == (1 << 28):
            assert live_lo >= F("0.6696") and live_hi <= F("0.8177")
        elif W_val == (1 << 30):
            assert live_lo >= F("0.9880") and live_hi <= F("0.9989")
        elif W_val == W_MAINT:
            assert live_lo >= F("0.9896") and live_hi <= F("0.9992")
        elif W_val == (1 << 32):
            assert p_fail_hi <= F("2.01e-8") and live_lo > F("0.9999999")
        K_h = 113 + 24 * W_val + 85
        sw_err = F(comb(K_h, 2), U)
        assert sw_err < F(1, 10**53)
        lv_lo_dn = int(live_lo * 10000) / 100
        lv_hi_up = cdiv((live_hi * 10000).numerator, (live_hi * 10000).denominator) / 100
        print(
            f"  W={label:<21}: beta_Any <= {fmt_frac(beta_a, 8)} | win_Any <= {fmt_frac(win_a_mode_a, 8)} | "
            f"P_max(Mode A) = {pmax_mode_a_exp:,d} | liveness [{lv_lo_dn:.2f}%, {lv_hi_up:.2f}%] "
            f"(est {float(live_mc)*100:.2f}%) | E[comp] ~ {float(exp_comp):.3e}"
        )

    # First-pass post-salt comparison at W = 2^28 (h = h_{c,52}):
    beta_f28 = beta_first_drift(80, 0, P48, W80, LP80["hc52"], root=sqrt_up)
    win_f28 = win_ssp_frac(beta_f28, 80, W80, P48, QON20, F(1), GAMMA_52_F, is_mode_a=True)
    assert fmt_frac(beta_f28, 7) == "1.862899e-9" or fmt_frac(beta_f28, 7) == "1.862898e-9"
    assert fmt_frac(win_f28, 8) == "2.0667055e-9"
    fn_f28 = lambda pv, rt: win_ssp_frac(
        beta_first_drift(80, 0, pv, W80, LP80["hc52"], root=rt), 80, W80, pv, QON20, F(1), GAMMA_52_F, is_mode_a=True, root=rt
    )
    PMAX_F28 = 51_640_885_181_352_993
    assert fn_f28(PMAX_F28, sqrt_up) <= TARGET_F < fn_f28(PMAX_F28 + 1, sqrt_lo)

    # Reduction ratios at W = 2^28 vs pre-salt 52-bit upper (6.9932023e-7) and walk lower (5.7411343e-7):
    win_a28 = win_ssp_frac(beta_any_drift(80, 0, P48, W80), 80, W80, P48, QON20, W80 * HI_Q * LP80["p"], GAMMA_52_F, True)
    assert F("170.37") < PRESALT52_WIN_FULL_UB / win_a28 < F("170.38")
    assert F("139.87") < PRESALT52_WIN_LB / win_a28 < F("139.88")
    assert F("338.37") < PRESALT52_WIN_FULL_UB / win_f28 < F("338.38")
    assert F("28.15") < TARGET_F / win_ssp_frac(beta_any_drift(80, 0, P48, W_MAINT), 80, W_MAINT, P48, QON20, W_MAINT * HI_Q * LP80["p"], GAMMA_52_F, True) < F("28.16")

    # Late exogenous 52-bit leakage grace budget P_1 after P_0 = 2^48 at b_0 = 0, W = 2^28:
    k80_p = W80 * HI_Q * LP80["p"]
    fn_grace = lambda p1v, rt: win_ssp_frac(
        beta_late_leak_any(80, W80, P48, p1v, 0, root=rt),
        80,
        W80,
        P48 + p1v,
        QON20,
        k80_p,
        F(1, 1 << 197),
        is_mode_a=False,
        root=rt,
    )
    P1_GRACE = 27_369_241_804_713
    assert fn_grace(P1_GRACE, sqrt_up) <= TARGET_F < fn_grace(P1_GRACE + 1, sqrt_lo)
    fn_grace_a = lambda p1v, rt: win_ssp_frac(
        beta_late_leak_any(80, W80, P48, p1v, 0, root=rt), 80, W80, P48 + p1v, QON20, k80_p, GAMMA_52_F, True, True, root=rt
    )
    assert fn_grace_a(P1_GRACE, sqrt_up) <= TARGET_F < fn_grace_a(P1_GRACE + 1, sqrt_lo)
    print(f"  First-pass W=2^28: win <= {fmt_frac(win_f28, 8)} (P_max = {PMAX_F28:,d}) | Late-leakage grace P_1 = {P1_GRACE:,d}")

    print("\n=== 2. Level-80 Completeness-Free Short-Prefix Outsourcing (Any-Pass, Single Batch) ===")
    short_checks = [
        (28, 1 << 28, "4.307928e-7", "4.307945e-7", 311_700_958_645_545, 311_699_759_675_083, 128, "3.382e-42", "29.05"),
        (27, 1 << 28, "3.132092e-7", "3.132104e-7", 429_395_299_200_624, 429_393_647_524_543, 128, "9.050e-17", "56.38"),
        (26, 1 << 28, "2.319935e-7", "2.319944e-7", 580_718_606_032_140, 580_716_372_313_276, 256, "2.330e-32", "111.05"),
        (26, 1 << 29, "4.639869e-7", "4.639887e-7", None, None, 384, "2.763e-23", "222.09"),
    ]
    for bv, wv, exp_p52, exp_ful, pmax_p52, pmax_ful, bcand, exp_tail, exp_ecand_ub in short_checks:
        p_sm = N + 24 * wv + 85
        assert win_ssp_frac(beta_any_drift(80, bv, p_sm, wv), 80, wv, p_sm, QON20, wv * HI_Q * LP80["p"], GAMMA_52_F, True) < TARGET_F
        _, w_p52 = anypass_levelset_win_frac(bv, P48, wv, QON20, "priv52", is_mode_a=True, root=sqrt_up)
        _, w_ful = anypass_levelset_win_frac(bv, P48, wv, QON20, "full", is_mode_a=True, root=sqrt_up)
        assert fmt_frac(w_p52, 7) == exp_p52, (bv, wv, fmt_frac(w_p52, 7), exp_p52)
        assert fmt_frac(w_ful, 7) == exp_ful, (bv, wv, fmt_frac(w_ful, 7), exp_ful)
        assert w_ful < TARGET_F

        if pmax_p52 is not None and pmax_ful is not None:
            fp52 = lambda pv, rt, b_=bv, w_=wv: anypass_levelset_win_frac(b_, pv, w_, QON20, "priv52", True, rt)[1]
            fful = lambda pv, rt, b_=bv, w_=wv: anypass_levelset_win_frac(b_, pv, w_, QON20, "full", True, rt)[1]
            assert fp52(pmax_p52, sqrt_up) <= TARGET_F < fp52(pmax_p52 + 1, sqrt_lo)
            assert fful(pmax_ful, sqrt_up) <= TARGET_F < fful(pmax_ful + 1, sqrt_lo)

        rho = 1 << (256 - bv)
        _, _, _, supp_len = edge1_l2_and_choquet_up(bv)
        supp_fac = F(supp_len, 2 * LP80["widths"][0])
        wide_supp_ex = prod(F(wi + rho - 1, wi) for wi in LP80["widths"][1:])
        th_pub_hi_f = HI_Q * LP80["p"] * supp_fac * wide_supp_ex
        th_pub_hi = Df(th_pub_hi_f)
        th_pub_mc = MC_Q * LP80["hc52"] * supp_fac * wide_supp_ex
        ecand_ub_f = th_pub_hi_f * wv
        ecand_ub_cent = cdiv((ecand_ub_f * 100).numerator, (ecand_ub_f * 100).denominator)
        assert f"{ecand_ub_cent / 100:.2f}" == exp_ecand_ub and ecand_ub_f <= F(exp_ecand_ub)
        tail_iv = binomial_upper_tail_iv(wv, th_pub_hi, bcand)
        assert tail_iv.fmt_up(4) == exp_tail, (bv, wv, tail_iv.fmt_up(4), exp_tail)

        q1_pub_hi = F(2 * N * supp_len * (Q_ORD + 3 * D_GAP), U**2)
        extra_pct = F(16) * (wv * q1_pub_hi) / (4 * wv) * 100
        full_scan_comp = 4 * wv + 16 * (wv * q1_pub_hi)
        K_h = 113 + 24 * wv + 85
        sw_err = F(comb(K_h, 2), U)
        assert sw_err < F("2e-58") if wv == (1 << 28) else sw_err < F("1e-57")
        print(
            f"  (b={bv}, W=2^{int(log2(wv))}): win_priv52 <= {exp_p52} | win_full <= {exp_ful} | "
            f"full-scan comp ~ {float(full_scan_comp):.3e} (+{float(extra_pct):.5f}%) | "
            f"E[cand] ~ {float(wv * th_pub_mc):.2f} (UB <= {exp_ecand_ub}) | "
            f"Pr[>{bcand}] <= {exp_tail}"
        )

    # Check A-28 pre-test abort degradation (without and with free aborted-window issuance):
    _, w_abort_28 = anypass_levelset_win_frac(28, P48 + 114 + 1, W80, QON20, "priv52", is_mode_a=True, root=sqrt_up)
    assert fmt_frac(w_abort_28, 7) == "4.307928e-7" and w_abort_28 < TARGET_F
    _, w_abort_28_win = anypass_levelset_win_frac(28, P48 + 114 + 1 + 18 * W80 + 6, W80, QON20, "priv52", is_mode_a=True, root=sqrt_up)
    assert fmt_frac(w_abort_28_win, 7) == "4.308002e-7" and w_abort_28_win < TARGET_F
    _, w_abort_28_win24 = anypass_levelset_win_frac(28, P48 + 114 + 1 + 24 * W80, W80, QON20, "priv52", is_mode_a=True, root=sqrt_up)
    assert fmt_frac(w_abort_28_win24, 7) == "4.308027e-7" and w_abort_28_win24 < TARGET_F
    # Check b=27 expanded window W = 3 * 2^27:
    _, w_27_15 = anypass_levelset_win_frac(27, P48, 3 << 27, QON20, "priv52", is_mode_a=True, root=sqrt_up)
    assert fmt_frac(w_27_15, 7) == "4.698138e-7" and w_27_15 < TARGET_F
    # Check b=26, W=2^29 liveness:
    lv26_lo, lv26_hi, lv26_mc, _ = liveness_and_early_stop(80, 1 << 29)
    assert F("0.89088") < lv26_lo < F("0.89090") and F("0.9446") < lv26_mc < F("0.9448")
    # Check b=29 level-set and dyadic-Walsh exact-weight bounds both exceed 2^-21:
    _, w_29_lvl = anypass_levelset_win_frac(29, P48, W80, QON20, "priv52", is_mode_a=True, root=sqrt_up)
    assert fmt_frac(w_29_lvl, 7) == "5.981321e-7" and w_29_lvl > TARGET_F
    w_29_dw_p52, w_29_dw_ful = certify_b29_dyadic_walsh_any()
    assert w_29_dw_p52.fmt_up(7) == "5.557031e-7" and w_29_dw_p52.a > TARGET_IV.b
    assert w_29_dw_ful.fmt_up(7) == "5.557053e-7" and w_29_dw_ful.a > TARGET_IV.b
    print(
        f"  (b=29, W=2^28): LevelSet win_priv52 <= {fmt_frac(w_29_lvl, 7)} | "
        f"Exact-w Walsh win_priv52 <= {w_29_dw_p52.fmt_up(7)} (win_full <= {w_29_dw_ful.fmt_up(7)}) [> 2^-21]"
    )

    print("\n=== 3. Level-88 Cost, Tight Shared-Outer-Table Bounds (K_hi = 2^41), and Window Expansion ===")
    # Pass-rate intervals (directed outward in log2 via 560-bit RIV) & search ratio 256.25x:
    th80_lo, th80_hi = LO_Q * LP80["hc52"], HI_Q * LP80["p"]
    th88_lo, th88_hi = LO_Q * LP88["hc52"], HI_Q * LP88["p"]
    assert (log_iv(Df(th80_lo)) / LN2_IV).a > D("-27.853").b
    assert (log_iv(Df(th80_hi)) / LN2_IV).b < D("-27.233").a
    assert (log_iv(Df(th88_lo)) / LN2_IV).a > D("-35.854").b
    assert (log_iv(Df(th88_hi)) / LN2_IV).b < D("-35.233").a
    search_ratio_exact = LP80["hc52"] / LP88["hc52"]
    assert search_ratio_exact == F(261_119, 1_019)
    assert F("256.2502") < search_ratio_exact < F("256.2503")
    print(
        f"  Pass-rate intervals: L80 [2^-27.853, 2^-27.233], L88 [2^-35.854, 2^-35.233] | "
        f"exact 52-bit search ratio = 261119/1019 = {float(search_ratio_exact):.4f}x | device work = 82 compressions"
    )

    # Non-shared-table L88 52-bit Any baseline at W = 2^36:
    b88_gen_any = P48 * ((W88 * LP88["p"]) * (HI_Q * LP88["p"] + sqrt_up(LP88["p1"] * HI_Q))) + 6 * (P48**2) * (W88 * HI_Q * LP88["p"]) * LP88["e_star"]
    w88_gen_any = win_ssp_frac(b88_gen_any, 88, W88, P48, QON20, W88 * HI_Q * LP88["p"], F(1, 1 << 197), is_mode_a=False)
    assert fmt_frac(w88_gen_any, 8) == "3.0162592e-7"

    # Shared-outer-table L88 1,034-piece spectral evaluation:
    eval_b88_first, eval_b88_any, eval_win88 = build_level88_52bit_evaluators()
    h0_88_iv, p88_iv = Df(LP88["h0"]), Df(LP88["p"])
    hc52_88_iv, hcp52_88_iv, hcp96_88_iv = Df(LP88["hc52"]), Df(LP88["hcp52"]), Df(LP88["hcp96"])
    gam52_iv, gam96_iv = Df(GAMMA_52_F), Df(GAMMA_96_F)

    beta_full_88 = eval_b88_first(P48, W88, h0_88_iv, p88_iv)
    beta_int_88 = eval_b88_first(P48, W88, hcp52_88_iv, hcp52_88_iv)
    win_int_88 = eval_win88(beta_int_88, gam52_iv, P48, W88, QON20, Di(1), True)
    beta_96_88 = eval_b88_first(P48, W88, hcp96_88_iv, hcp96_88_iv)
    coup96 = W88 * HI_Q * (p88_iv - hcp96_88_iv)
    assert coup96.b < D("1e-16").a

    def win_full88_at(pv: int, is_mode_a: bool) -> RIV:
        w96 = eval_win88(eval_b88_first(pv, W88, hcp96_88_iv, hcp96_88_iv), gam96_iv, pv, W88, QON20, Di(1), is_mode_a)
        N_c = N if is_mode_a else 0
        I_chg = 1 if is_mode_a else 0
        Kv = pv + QON20 + N + 24 * W88 + 85 + N_c + I_chg
        swv = Df(F(128 * (Kv**3), U))
        ds = Df(F(4 * pv, 1 << 128) + (F(2 * (pv + 1), 1 << 151) if is_mode_a else F(0)))
        return (sq((sq(w96 + swv) + ds) ** 2 + coup96) + ds) ** 2 + swv

    win_full_88_b2 = win_full88_at(P48, False)
    win_full_88_a = win_full88_at(P48, True)
    assert beta_full_88.fmt_up(7) == "4.320169e-8"
    assert win_int_88.fmt_up(7) == "4.323967e-8"
    assert win_full_88_b2.fmt_up(7) == "4.326146e-8"
    assert win_full_88_a.fmt_up(7) == "4.326146e-8"

    P_COV_88 = 3_106_725_076_535_955
    P_INT_88 = 3_106_997_902_419_290
    P_FUL_88 = 3_105_431_567_774_160
    assert eval_b88_first(P_COV_88, W88, h0_88_iv, p88_iv).b <= TARGET_IV.a < eval_b88_first(P_COV_88 + 1, W88, h0_88_iv, p88_iv).a
    assert eval_win88(eval_b88_first(P_INT_88, W88, hcp52_88_iv, hcp52_88_iv), gam52_iv, P_INT_88, W88, QON20, Di(1), False).b <= TARGET_IV.a
    assert eval_win88(eval_b88_first(P_INT_88 + 1, W88, hcp52_88_iv, hcp52_88_iv), gam52_iv, P_INT_88 + 1, W88, QON20, Di(1), False).a > TARGET_IV.b
    assert eval_win88(eval_b88_first(P_INT_88, W88, hcp52_88_iv, hcp52_88_iv), gam52_iv, P_INT_88, W88, QON20, Di(1), True).b <= TARGET_IV.a
    assert win_full88_at(P_FUL_88, False).b <= TARGET_IV.a < win_full88_at(P_FUL_88 + 1, False).a
    assert win_full88_at(P_FUL_88, True).b <= TARGET_IV.a < win_full88_at(P_FUL_88 + 1, True).a
    # Check small-budget coverage (P = 9.09e14) for full-scalar via general bound coupled to P_{cons,96}:
    P_sm88 = 909_000_000_000_000
    b_gen88 = P_sm88 * (LP88["p"] + C_GEOM_F * sqrt_up(W88 * LP88["p"] * LP88["p1"])) + 6 * (P_sm88**2) * LP88["e_star"]
    w96_sm88 = win_ssp_frac(b_gen88, 88, W88, P_sm88, QON20, F(1), GAMMA_96_F, True)
    K_sm88 = P_sm88 + QON20 + N + 24 * W88 + 85 + N + 1
    sw_sm88 = F(128 * (K_sm88**3), U)
    ds_sm88 = F(4 * P_sm88, 1 << 128) + F(2 * (P_sm88 + 1), 1 << 151)
    assert (sqrt_up((sqrt_up(w96_sm88 + sw_sm88) + ds_sm88) ** 2 + W88 * HI_Q * (LP88["p"] - LP88["hcp96"])) + ds_sm88) ** 2 + sw_sm88 < TARGET_F
    gap_ratio = F(WALK88_WIN_BUDGET, P_FUL_88)
    assert F("1.2604") < gap_ratio < F("1.2605")
    print(
        f"  L88 W=2^36 52-bit First (shared table): cov <= {beta_full_88.fmt_up(7)} (P_max={P_COV_88:,d}) | "
        f"Int_* win <= {win_int_88.fmt_up(7)} (P_max={P_INT_88:,d}) | "
        f"full win <= {win_full_88_b2.fmt_up(7)} (P_max={P_FUL_88:,d}, walk/P_max={float(gap_ratio):.4f}x)"
    )

    # Level-88 52-bit public-prefix Any-pass window expansion (W = 2^36, 2^37, 2^38) and First saturation (W = 2^39):
    for exp_w, exp_any_s, exp_any_ful_s in ((36, "8.7953e-8", "8.8040e-8"), (37, "1.7591e-7", "1.7608e-7"), (38, "3.5182e-7", "3.5216e-7")):
        wv = 1 << exp_w
        b_any = eval_b88_any(P48, wv, hc52_88_iv)
        w_any = eval_win88(b_any, gam52_iv, P48, wv, QON20, wv * HI_Q * hc52_88_iv, True)
        assert w_any.fmt_up(5) == exp_any_s and w_any.b < TARGET_IV.a
        w_any_96 = eval_win88(eval_b88_any(P48, wv, hcp96_88_iv), gam96_iv, P48, wv, QON20, wv * HI_Q * hcp96_88_iv, True)
        Kw = P48 + QON20 + N + 24 * wv + 85 + N + 1
        sww = Df(F(128 * (Kw**3), U))
        dsw = Df(F(4 * P48, 1 << 128) + F(2 * (P48 + 1), 1 << 151))
        w_any_ful = (sq((sq(w_any_96 + sww) + dsw) ** 2 + wv * HI_Q * (p88_iv - hcp96_88_iv)) + dsw) ** 2 + sww
        assert w_any_ful.fmt_up(5) == exp_any_ful_s and w_any_ful.b < TARGET_IV.a
        lv_lo, lv_hi, lv_mc, e_comp = liveness_and_early_stop(88, wv)
        if exp_w == 38:
            assert lv_lo >= F("0.9880") and lv_hi <= F("0.9989")
        lv_lo_dn = int(lv_lo * 10000) / 100
        lv_hi_up = cdiv((lv_hi * 10000).numerator, (lv_hi * 10000).denominator) / 100
        print(
            f"  L88 W=2^{exp_w} 52-bit Any (shared table): Int <= {w_any.fmt_up(5)}, full <= {w_any_ful.fmt_up(5)} (< 2^-21) | "
            f"liveness [{lv_lo_dn:.2f}%, {lv_hi_up:.2f}%] (est {float(lv_mc)*100:.3f}%) | "
            f"E[comp] ~ {float(e_comp):.3e}"
        )
    w_f39 = eval_win88(eval_b88_first(P48, 1 << 39, hcp52_88_iv, hcp52_88_iv), gam52_iv, P48, 1 << 39, QON20, Di(1), True)
    assert w_f39.fmt_up(5) == "6.4523e-8"
    w_f39_96 = eval_win88(eval_b88_first(P48, 1 << 39, hcp96_88_iv, hcp96_88_iv), gam96_iv, P48, 1 << 39, QON20, Di(1), True)
    K39 = P48 + QON20 + N + 24 * (1 << 39) + 85 + N + 1
    sw39 = Df(F(128 * (K39**3), U))
    ds39 = Df(F(4 * P48, 1 << 128) + F(2 * (P48 + 1), 1 << 151))
    w_f39_ful = (sq((sq(w_f39_96 + sw39) + ds39) ** 2 + (1 << 39) * HI_Q * (p88_iv - hcp96_88_iv)) + ds39) ** 2 + sw39
    assert w_f39_ful.fmt_up(5) == "6.4523e-8"
    _, _, _, ec36 = liveness_and_early_stop(88, 1 << 36)
    _, _, _, ec38 = liveness_and_early_stop(88, 1 << 38)
    assert F("1.452e11") < ec36 < F("1.454e11") and F("1.895e11") < ec38 < F("1.897e11")
    assert F("1.304") < ec38 / ec36 < F("1.306")

    # Online query ceilings and Q_on = 2^32 post-salt bounds at level 88:
    on_term = lambda q_on, mult, rt: ((rt(6) * (q_on + 3) + 1) ** 2) * mult
    QON_CEIL_80_FIRST = 314_853_395
    QON_CEIL_80_ANY_CERT = 241_368_815
    QON_CEIL_80_ANY_LO = 299_158_228
    assert on_term(QON_CEIL_80_FIRST, LP80["alpha"], sqrt_up) <= TARGET_F < on_term(QON_CEIL_80_FIRST + 1, LP80["alpha"], sqrt_lo)
    k80_cert = W80 * HI_Q * LP80["hc52"]
    k80_lo = W80 * LO_Q * LP80["hc52"]
    assert on_term(QON_CEIL_80_ANY_CERT, k80_cert * LP80["alpha"], sqrt_up) <= TARGET_F < on_term(QON_CEIL_80_ANY_CERT + 1, k80_cert * LP80["alpha"], sqrt_lo)
    assert on_term(QON_CEIL_80_ANY_LO, k80_lo * LP80["alpha"], sqrt_up) <= TARGET_F < on_term(QON_CEIL_80_ANY_LO + 1, k80_lo * LP80["alpha"], sqrt_lo)

    fn_qon_ps80 = lambda qv, rt: win_ssp_frac(
        beta_any_drift(80, 0, P48, W80, root=rt), 80, W80, P48, qv, k80_p, F(1, 1 << 197), is_mode_a=False, root=rt
    )
    QON_PS80 = 220_022_999
    assert fn_qon_ps80(QON_PS80, sqrt_up) <= TARGET_F < fn_qon_ps80(QON_PS80 + 1, sqrt_lo)

    # Level-88 post-salt bounds at Q_on = 2^20 (W = 2^36) and Q_on = 2^32 (First W = 2^38, Any W_max):
    w_ps88_20 = win_ssp_frac(beta_any_drift(88, 0, P48, W88), 88, W88, P48, QON20, W88 * HI_Q * LP88["p"], GAMMA_52_F, True)
    assert fmt_frac(w_ps88_20, 8) == "1.6036267e-11"
    w_ps88_f32 = win_ssp_frac(
        beta_first_drift(88, 0, P48, 1 << 38, LP88["hc52"]), 88, 1 << 38, P48, QON32, F(1), GAMMA_52_F, True
    )
    assert fmt_frac(w_ps88_f32, 5) == "3.5097e-7" and w_ps88_f32 < TARGET_F

    fn_wmax_ps88_32 = lambda wv, rt: win_ssp_frac(
        beta_any_drift(88, 0, P48, wv, root=rt), 88, wv, P48, QON32, wv * HI_Q * LP88["p"], GAMMA_52_F, True, root=rt
    )
    WMAX_PS88_32 = 55_011_606_358
    assert fn_wmax_ps88_32(WMAX_PS88_32, sqrt_up) <= TARGET_F < fn_wmax_ps88_32(WMAX_PS88_32 + 1, sqrt_lo)
    print(
        f"  Online ceilings (L80, beta=0): First={QON_CEIL_80_FIRST:,d}, Any(cert)={QON_CEIL_80_ANY_CERT:,d} "
        f"(post-salt P=2^48: {QON_PS80:,d}) | L88 post-salt Q_on=2^32: First(W=2^38)<={fmt_frac(w_ps88_f32, 5)}, "
        f"Any W_max={WMAX_PS88_32:,d}"
    )
    print(f"ALL POST-SALT, ANY-PASS, AND LEVEL-88 CERTIFICATES PASSED ({time.time() - t_start:.2f}s)")


if __name__ == "__main__":
    main()
