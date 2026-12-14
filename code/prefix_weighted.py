#!/usr/bin/env python3
"""Level-80 prefix and budget bounds. All tests use 80-digit intervals or exact arithmetic."""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Run without -O: assertions are required for certification.")

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb, factorial, perm, prod
import time
from mpmath import iv, mp

iv.dps = 80
mp.dps = 80
D, sq, sin, cos, exp, log = iv.mpf, iv.sqrt, iv.sin, iv.cos, iv.exp, iv.log

# ============================================================================
# 1. Exact protocol and group constants (Section 2 of the paper)
# ============================================================================
N = 113
U = 1 << 256
V_SHORT = 1 << 160
d = 432420386565659656852420866394968145599
q = U - d
p_f = U - (1 << 32) - 977
P0 = 1 << 48
W80 = 1 << 28
QON_DEFAULT = 1 << 20
TARGET_F = F(1, 1 << 21)
TARGET = D(1) / (1 << 21)

# Theorem 8 (thm:cert) count interval [l_*, h_*]
LO_Q = 151203538770073 + 4996038292570724
HI_Q = 151203538770073 + 7755840537400248
assert LO_Q == 5147241831340797 and HI_Q == 7907044076170321


def high_byte(v: int) -> int:
    return (1 << (8 * v - 1)) - 1 if v > 0 else 0


WIRE_80 = (56,) + (59,) * 7
ELL_LO_80 = tuple(1 << (8 * (di - 28) - 9) for di in WIRE_80)
L_HI_80 = tuple(high_byte(di - 28) for di in WIRE_80)
WIDTH_80 = tuple(L_HI_80[i] - ELL_LO_80[i] + 1 for i in range(8))
assert WIDTH_80 == (255 << 215,) + (255 << 239,) * 7

A0_INT = prod(4 * w for w in WIDTH_80)
RHO_52 = 1 << 204

P_UP_F = F(A0_INT * (q + 511 * d), U**9)
P_1_F = F(A0_INT * (U + 1022 * d), U**9)
H0_F = F(A0_INT * (q - 16), U**9)
HC52_F = F((q - 16 * RHO_52) * prod(4 * (w - 2 * RHO_52) for w in WIDTH_80), U**9)
HCP52_F = F((q - 16 * RHO_52 - 9 * d) * prod(4 * (w - 2 * RHO_52) for w in WIDTH_80), U**9)

L_CELL = high_byte(31)
H_STEP = ((q - 1) // 2 - 2 * L_CELL) // N
M_CELL = H_STEP - 2 * L_CELL - 1
assert H_STEP - M_CELL + 1 == 2 * L_CELL + 2 == 1 << 248


def f2iv(x: F) -> iv.mpf:
    return D(x.numerator) / D(x.denominator)


p_iv = f2iv(P_UP_F)
h0_iv = f2iv(H0_F)
hc52_iv = f2iv(HC52_F)
hcp52_iv = f2iv(HCP52_F)
t0_iv = D(A0_INT) / D(q) ** 8


def compute_exceptional_exact(ds: tuple[int, ...], widths: tuple[int, ...]) -> F:
    """Recompute e_* from scratch (Section 3.2 of the paper)."""
    def pairs(lim_d: int, bound: int) -> int:
        def cnt(w: int, top: int) -> int:
            return max(0, min(high_byte(w), top) - high_byte(w - 1))
        return sum(
            cnt(a, bound) * cnt(b, q - 1)
            for a in range(1, 34)
            for b in range(1, 34)
            if a + b <= lim_d - 7
        )

    per_edge = {
        di: F(4 * high_byte(di - 40), q)
        + F(256 * (16 * pairs(di, q - 1) + 48 * pairs(di, p_f - q - 1)), q * q)
        for di in set(ds)
    }
    errs = [per_edge[di] for di in ds]
    tot = F(0)
    for mask in range(1, 1 << 8):
        bad = [i for i in range(8) if (mask >> i) & 1]
        ord_prod = prod(F(4 * widths[i], q) for i in range(8) if i not in bad)
        cands = [errs[i] * ord_prod for i in bad]
        cands.extend(errs[i] * errs[j] for i, j in combinations(bad, 2) if j - i >= 2)
        tot += min(cands)
    return F(2 * q, U) ** 9 * tot


E_STAR_F = compute_exceptional_exact(WIRE_80, WIDTH_80)
e_star_iv = f2iv(E_STAR_F)


def delta_iv(P_val: int) -> iv.mpf:
    b_col = D(99 * P_val + 36) / D(U)
    eps = 8 * sq(b_col)
    return 9216 * P_val / sq(D(U)) + D(4 + 64 * (4 * P_val) ** 4) / D(U) + 4 * P_val * eps


def gW_iv(x: iv.mpf, W_val: int = W80) -> iv.mpf:
    return (1 - exp(W_val * log(1 - x))) / x


# ============================================================================
# 2. Precomputed discrete sine table and low-frequency MGF bins (exact integer)
# ============================================================================
G_GRID = 10**12
K0_BAND = 1 << 17
RESONANT_SET = (227, 228, 455, 456, 457, 683, 684, 911, 1139, 1367)
GROUPS_SPEC = (
    (40, ".51", ".693"), (43, ".49", ".672"), (45, ".48", ".655"),
    (47, ".47", ".64"),  (48, ".46", ".63"),  (49, ".46", ".625"),
    (50, ".45", ".62"),  (51, ".45", ".615"), (52, ".44", ".61"),
    (53, ".44", ".60"),  (54, ".44", ".595"), (55, ".435", ".59"),
    (56, ".43", ".59"),  (58, ".43", ".58"),  (60, ".425", ".58"),
)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def sine_table(n: int) -> list[int]:
    S = 10**32
    x = F(31415926535897932384626433832795, 10**31 * n)
    a = int(S * sum((-1) ** j * x ** (2 * j + 1) / factorial(2 * j + 1) for j in range(6)))
    b = int(S * sum((-1) ** j * x ** (2 * j) / factorial(2 * j) for j in range(6)))
    assert 20000 <= n <= 2**19 and n % 2 == 0 and a * a + b * b <= S * S
    err = (n // 2) * (sq((D(a) / S - sin(iv.pi / n)) ** 2 + (D(b) / S - cos(iv.pi / n)) ** 2) + sq(D(2)) / S)
    assert err < D("1e-24")
    s, c = 0, S
    tab = []
    for i in range(n // 2 + 1):
        bot = max(0, s * G_GRID // S - 1)
        if (bot + 2) * S - s * G_GRID < S * G_GRID // 10**24:
            assert i == n // 2 and bot + 2 >= G_GRID
        tab.append(bot)
        s, c = (s * b + c * a) // S, (c * b - s * a) // S
    assert tab[-1] + 2 >= G_GRID
    return tab + tab[-2:0:-1]


def bessel_trunc_F(s: F, j: int, terms: int = 16) -> F:
    return sum((s / 2) ** (2 * i + j) / (factorial(i) * factorial(i + j)) for i in range(terms))


def bessel_iv(s_str: str, r: int) -> iv.mpf:
    s = D(s_str)
    tot = sum((s / 2) ** (2 * i + r) / (D(factorial(i)) * D(factorial(i + r))) for i in range(20))
    tail = D(2) * (s / 2) ** (40 + r) / (D(factorial(20)) * D(factorial(20 + r)))
    return tot + iv.mpf([0, tail.b])


def build_base_tables() -> tuple[list[int], list[int], dict[int, int]]:
    """Build Walsh upper weights M_k (k=1..K0) and base MGF values (scale G_GRID=10^12)."""
    dy = sine_table(2 * K0_BAND)

    def cosup(k: int, l: int) -> int:
        return min(G_GRID, dy[((k << (18 - l)) + K0_BAND) % (2 * K0_BAND)] + 2)

    def wal(k: int) -> int:
        a = 2 * G_GRID
        for l in range(17):
            a = ceil_div(a * (G_GRID + cosup(k, l)), 2 * G_GRID)
        return min(G_GRID, a)

    # Certify transfer operator ||L^8 1||_inf < 55 and resonant mass < 0.212
    def transfer(i: int, j: int) -> int:
        if j == 8:
            return G_GRID
        return ceil_div((G_GRID + cosup(i, 10 + j)) * (transfer(i, j + 1) + transfer(i + (1 << (10 + j)), j + 1)), 2 * G_GRID)

    vmax = max(transfer(i, 0) for i in range(1025))
    assert 1000 * vmax < 54322 * G_GRID
    assert vmax * 7 * 2048 + 256 * 22 * G_GRID < 55 * G_GRID * 7 * 2048

    sums = [0] * 8192
    for k in RESONANT_SET:
        z = [2 * G_GRID]
        for j in range(13):
            c = cosup(k, j)
            if ((k * 2 + (1 << j)) % (4 << j)) > (2 << j):
                c = -max(c - 2, 0)
            z = [ceil_div(a * (G_GRID + c), 2 * G_GRID) for a in z] + [
                ceil_div(a * min(2 * G_GRID, G_GRID - c + 2), 2 * G_GRID) for a in z
            ]
        sums = [a + b for a, b in zip(sums, z)]
    assert max(sums) * 1000 < 212 * G_GRID
    assert F(212, 1000) * F(22 * max(RESONANT_SET), 7 * 16384) ** 2 < F(15, 1000)

    M = 256 * N
    tab_cell = sine_table(M)

    def cell(k: int) -> int:
        a = tab_cell[(k * 127) % M]
        b = tab_cell[(k * 127 * 2 * N) % M] + 2
        c = tab_cell[(k * 14) % M] + 2
        f = min(G_GRID, ceil_div(G_GRID * b, 2 * N * a)) if a else G_GRID
        return min(G_GRID, ceil_div(f * c * M * 10**10, G_GRID * 31415926535 * k * 14))

    coeff = [ceil_div(bessel_trunc_F(F(1), j).numerator * G_GRID, bessel_trunc_F(F(1), j).denominator) for j in range(11)]
    assert 2 * F(4, 3) * F(1, 2) ** 11 / factorial(11) * F(24, 23) < F(1, 10**10)
    assert 2 * F(3, 4) ** 32 / factorial(16) ** 2 < F(1, 10**27)

    wal_arr = [0] * (K0_BAND + 1)
    mgf_arr = [0] * (K0_BAND + 1)
    res_set = set(RESONANT_SET)
    bins52 = defaultdict(int)
    for k in range(1, K0_BAND + 1):
        wk = wal(k)
        wal_arr[k] = wk
        if k in res_set:
            continue
        mk = coeff[0] + ceil_div(2 * sum(coeff[j] * cell(k * j) for j in range(1, 11)), G_GRID) + 200
        mgf_arr[k] = mk
        bins52[ceil_div(mk, 10**8)] += wk
    return wal_arr, mgf_arr, dict(bins52)


def compute_cap_A() -> int:
    hist = [0] * N
    for r in range(112):
        for a in range(111):
            for b in range(104):
                y = r - a + b - 2
                if 0 <= y < N:
                    hist[r + (r >= y)] += 1
    assert max(hist) == 8892 and sum(hist) == 880885
    B = sum(0 <= abs(j - i - 1) - 3 < N - 3 for i in range(N - 4) for j in range(N - 8))
    C = sum(0 <= abs(j - i - 1) - 4 < N - 5 for i in range(N - 6) for j in range(N - 7))
    free = N - 10
    assert (B, C, free) == (10926, 10611, 103)
    return max(hist) * B * C * free


def spectral_poly_coeffs(wal_arr: list[int], extra_shift_per_k: iv.mpf) -> tuple[iv.mpf, iv.mpf, iv.mpf, iv.mpf]:
    """Compute (A_Lambda, B_Lambda, A_wide, B_wide) with e_{k,b} = 0.000761*k + 1e-10 + extra_shift_per_k * k."""
    quad, lin, wide4, wide2 = D(0), D(0), D(0), D(0)
    threshold = D("2.5")
    r0 = D(".60")
    for k in range(1, 208):
        x = iv.pi * 127 * k / (256 * N)
        er = (D(".000761") + extra_shift_per_k) * k + D("1e-10")
        mean = sin(2 * N * x) / (2 * N * sin(x))
        direct1 = sum(cos((2 * a + 1) * x) for a in range(N)) / N
        assert abs(mean - direct1) < D("1e-50")
        mu = abs(mean) + er
        twice = sin(4 * N * x) / (2 * N * sin(2 * x))
        direct2 = sum(cos((2 * a + 1) * 2 * x) for a in range(N)) / N
        assert twice.a <= direct2.b and direct2.a <= twice.b and abs(twice - direct2) < D("1e-50")
        second = (1 + max(D(0), twice.b)) / 2 + er
        y = D("3.14159") * k / 256
        r = min(D(1), (sin(y) / y + D(".004")) / D(".996"))
        B_arr = [D(1)]
        grp = [D(0) for _ in range(4)]
        res = D(0)
        pmax = D(wal_arr[k]) / G_GRID
        for l in range(1, 9):
            new = sum(
                ((N * mu + 1) if j == 1 else N * second) * B_arr[l - j] * comb(N - 1, l - j)
                for j in range(1, l + 1)
            ) / (l * comb(N - 1, l))
            B_arr.append(D(max(new.b, (D(".04") * B_arr[l - 1]).b)))
            assert (1 + B_arr[l] / B_arr[l - 1]) ** 2 < D("3.2") * second
            term = (r ** (l - 1) * l * N * B_arr[l - 1] / (N - l)) ** 2 * second
            grp[(l & -l).bit_length() - 1] += term
            if l == 1:
                w0, tau, L_val = r * mu, D(1), term * r**2
            else:
                w0, tau, L_val = r ** (l - 1) * B_arr[l], D(".25"), term
                z = [r ** (l - 1) * sq(second) ** j * mu ** (l - j) for j in range(2, l + 1)]
                res += sum(comb(l, j) * u for j, u in enumerate(z, 2)) * max(
                    ((l - j + 1) * u).b for j, u in enumerate(z, 2)
                )
            b_thr = sq(tau) * r0
            assert b_thr > w0
            wide4 += pmax * D("3.4") * (L_val * (N - 1) / (N * (N - 8))) ** 2 * b_thr / (4 * tau * (b_thr - w0) ** 3)
        norm = min(sum(sq(g) for g in grp) ** 2, 16 * sum(grp) / 9)
        B2_val = res * N**8 / (perm(N, 8) * 6215)
        wide2 += pmax * B2_val / D(".75")
        dk = (1 + r) * mu + 2 * sum(B_arr[l] * r ** (l - 1) for l in range(2, 9))
        bk = (threshold - 1 - dk) * D(".245")
        ak = threshold - 1 - dk - bk
        assert ak > 0 and bk > 0
        quad += D("3.4") * (norm * (N - 1) / (N * (N - 8))) ** 2 * 27 / (256 * ak**3)
        lin += B2_val / (2 * bk)
    return quad, lin, wide4, wide2


# ============================================================================
# 3. Worker function for per-prefix-bit b (level sets and integrated bound) certification
# ============================================================================
_SHARED: dict = {}


def certify_one_b(b: int) -> dict:
    wal_arr = _SHARED["wal_arr"]
    mgf_arr = _SHARED["mgf_arr"]
    cap_A = _SHARED["cap_A"]
    cuts = _SHARED["cuts"]
    rho = 1 << (256 - b)
    w1 = WIDTH_80[0]
    l1_lo = ELL_LO_80[0]
    G0 = 2 * l1_lo - 1

    # 3.1 Exact cell-bucket statistics: gamma_b, p_all_full, M_min
    occ = 0
    p_all_full = F(1)
    M_min = M_CELL
    for a in range(N):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        b_lo = left // rho
        b_hi = right // rho
        occ += b_hi - b_lo + 1
        v0 = ceil_div(left, rho)
        v1 = (right + 1) // rho
        Ma = v1 - v0
        assert Ma >= 1
        if Ma < M_min:
            M_min = Ma
        p_all_full *= F(Ma * rho, M_CELL)
    gamma_b = f2iv(F(occ, M_CELL))
    p_bnd = f2iv(1 - p_all_full)

    # 3.2 Exact Edge-1 overlap kernel N1(t) on a full bucket of size rho:
    #     Compute exact sum_sq (L2 factor), upper bound on the Choquet integral (Level-set factor),
    #     exact support length, and exact second-difference Fourier representation!
    pts = sorted(set([-rho, 0, w1 - rho, w1, w1 + G0 - rho, w1 + G0, 2 * w1 + G0 - rho, 2 * w1 + G0]))

    def n1_int(t: int) -> int:
        return max(0, min(t + rho, w1) - max(t, 0)) + max(0, min(t + rho, 2 * w1 + G0) - max(t, w1 + G0))

    def f_int(t: int) -> int:
        v = n1_int(t)
        return v * v

    mid2 = 2 * w1 + G0 - rho
    for p_pt in pts:
        for off in (-2, -1, 0, 1, 2):
            assert f_int(p_pt + off) == f_int(mid2 - (p_pt + off))

    sum_lin = 0
    sum_sq = 0
    supp_len = 0
    segs = []
    for a_pt, b_pt in zip(pts, pts[1:]):
        L_seg = b_pt - a_pt
        if L_seg <= 0:
            continue
        va, vb = n1_int(a_pt), n1_int(b_pt - 1)
        sl = 0 if L_seg == 1 else (vb - va) // (L_seg - 1)
        assert va + sl * (L_seg - 1) == vb
        segs.append((a_pt, b_pt, va, vb, sl))
        sum_lin += L_seg * va + sl * L_seg * (L_seg - 1) // 2
        sum_sq += L_seg * va * va + va * sl * L_seg * (L_seg - 1) + sl * sl * (L_seg - 1) * L_seg * (2 * L_seg - 1) // 6
        if va > 0 or vb > 0:
            supp_len += L_seg
    assert sum_lin == rho * 2 * w1
    l2_fac = sq(D(sum_sq) / (D(rho) ** 2 * D(2 * w1)))
    supp_fac = D(supp_len) / D(2 * w1)
    w_max_full = D(max(n1_int(p_pt) for p_pt in pts)) / D(rho)

    # Bound the Choquet integral int_0^{w_max_full} sqrt(|{t : N1(t) > u*rho}| / (2*w1)) du
    # Note: |{t in Z : N1(t) > u*rho}| is a step function changing only at integer multiples u = k/rho!
    # on an affine segment va + sl*t (t=0..L-1) with sl in {1, 2} or {-1, -2}, we can bound
    # |{t in {0..L-1} : va + sl*t > u*rho}| <= continuous measure + 1 (at most 1 extra integer per segment)!
    # Let us check continuous upper envelope S_up(u) >= |{t in Z : N1(t) > u*rho}| for ALL real u in (0, w_max_full)!
    # For integer m = va + sl*t > u*rho:
    # If sl > 0: t in [0, L-1] with va + sl*t > u*rho => number of integers <= min(L, max(0, (va + sl*(L-1) - u*rho)/sl + 1))!
    # Adding +1 integer on <= 6 sloped segments has relative measure 6 / 2^223 < 10^-66!
    u_breaks = sorted(set([F(0), F(max(n1_int(p_pt) for p_pt in pts), rho)] + [
        F(v, rho) for seg in segs for v in (seg[2], seg[3]) if 0 <= v <= rho
    ]))
    choquet_iv = D(0)
    for u0_f, u1_f in zip(u_breaks, u_breaks[1:]):
        if u1_f <= u0_f:
            continue
        c_const_f = F(0)
        c_slope_f = F(0)
        for a_pt, b_pt, va, vb, sl in segs:
            L_seg = b_pt - a_pt
            if sl == 0:
                if F(va, rho) >= u1_f:
                    c_const_f += L_seg
            elif sl > 0:
                if F(vb, rho) <= u0_f:
                    continue
                elif F(va, rho) >= u1_f:
                    c_const_f += L_seg
                else:
                    c_const_f += F(vb, sl) + 1
                    c_slope_f += F(rho, sl)
            else:
                asl = -sl
                if F(va, rho) <= u0_f:
                    continue
                elif F(vb, rho) >= u1_f:
                    c_const_f += L_seg
                else:
                    c_const_f += F(va, asl) + 1
                    c_slope_f += F(rho, asl)
        s0_f = c_const_f - c_slope_f * u0_f
        s1_f = c_const_f - c_slope_f * u1_f
        assert s0_f >= s1_f >= 0
        du_iv = f2iv(u1_f - u0_f)
        s0_iv, s1_iv = f2iv(s0_f), f2iv(s1_f)
        if c_slope_f == 0:
            choquet_iv += sq(s0_iv) * du_iv
        else:
            # Cancellation-free exact identity: (2/(3*c_slope))*(s0^(3/2) - s1^(3/2))
            # = (2/3)*(u1 - u0)*(s0^2 + s0*s1 + s1^2)/(s0*sqrt(s0) + s1*sqrt(s1))
            choquet_iv += (D(2) / 3) * du_iv * (s0_iv**2 + s0_iv * s1_iv + s1_iv**2) / (
                s0_iv * sq(s0_iv) + s1_iv * sq(s1_iv)
            )
    choquet_fac = choquet_iv / sq(D(2 * w1))
    assert l2_fac.a <= choquet_fac.b  # Lorentz L^{2,1} >= L^2 sanity check!

    # 3.3 Level-set bound (Universal Lemma lem:feasible c_0 <= 1/3 on every level set S_u):
    wide_supp = prod(1 + D(rho) / D(wi) for wi in WIDTH_80[1:])
    wide_infl = prod(sq(1 + D(rho) / D(wi)) for wi in WIDTH_80[1:])
    tm_hi = HI_Q * t0_iv * (1 + D(rho) / D(w1)) * wide_supp
    assert sq(tm_hi) + sq(2 * (1 - (D(q) / D(U)) ** D("4.5"))) < D(".001")
    eta_m = sq(tm_hi) / (1 - tm_hi)
    zeta = D(".0045")
    Jm = 1 + eta_m**2 + D(".73") ** 2 * eta_m / zeta
    cm_levels = D(U) / (3 * D(q)) + zeta / 2 + zeta**2 / 2 + eta_m / 8
    del_P0 = delta_iv(P0)
    ell = HI_Q * p_iv * 511 * d / q
    lift = P0 * W80 * p_iv * (ell + sq(2 * ell))
    exc = 6 * P0**2 * e_star_iv

    # Level-set (Choquet bound on E_full + p_bnd * 1 on E_full^c) AND  CS version:
    f_cs = min(D(1), D(2 * w1) / D(rho))
    bnd_cs = D(2 * rho) / D(M_CELL)
    levels_results = {}
    for pol_key, h_pol in (("full", h0_iv), ("priv52", hc52_iv)):
        # Tight Level-set (event split E_full / E_full^c, no spectral assumption):
        eff_ch = (1 - p_bnd) * choquet_fac * wide_infl + p_bnd * D(1)
        wmax_avg = (1 - p_bnd) * w_max_full + p_bnd * D(1)
        B_t1 = P0 * p_iv * Jm * (
            D(".638174") * sq(W80 * t0_iv / h_pol) * eff_ch * cm_levels / (1 - tm_hi)
            + W80 * wmax_avg * (1 + zeta * eta_m) * del_P0
        )
        beta_t1 = (sq(B_t1 + lift) + 2 * P0 * sq(gamma_b)) ** 2 + exc
        #  Cauchy-Schwarz relaxation (for direct comparison):
        gamma_relaxed = N * (D(1) / D(rho) + D(2) / D(M_CELL))
        B_cs = P0 * p_iv * Jm * (
            D(".638174") * sq(W80 * t0_iv / h_pol) * (sq(f_cs) + sq(bnd_cs)) * cm_levels / (1 - tm_hi)
            + W80 * (1 + zeta * eta_m) * del_P0
        )
        beta_cs = (sq(B_cs + lift) + 2 * P0 * sq(gamma_relaxed)) ** 2 + exc
        levels_results[pol_key] = (beta_t1, beta_cs)

    # 3.4 Integrated bound (Integrated weighted graph + bucket-smoothed difference spectrum on E_full):
    # Verify wide-edge Fourier perturbations for b >= 27:
    wide_fourier_shift = D(2 * rho) / D(WIDTH_80[1])
    assert D(1) / 256 + 2 * iv.pi * 1024 * (D(d) / q + D(1) / U) + wide_fourier_shift < D(".004")
    assert (D(48) / 208) * (D(256) / 255) + D("1e-12") + wide_fourier_shift < D(".235")
    assert (D(".22") + D(1) / 256) * (D(256) / 255) + D("1e-12") + wide_fourier_shift < D(".235")

    # Small-frequency (1 <= k <= 207) polynomial coefficients with e_{k,b}:
    # Quantile shift between X_a ~ Unif(I_a) and midpoint tilde{X}_a | E_full is <= 1.5 * rho / q:
    extra_shift_k = 3 * iv.pi * D(rho) / D(q)
    A_lam, B_lam, A_wide, B_wide = spectral_poly_coeffs(wal_arr, extra_shift_k)

    # First-edge low-frequency band (1 <= k <= 2^17, s = 1):
    # Quantile shift <= dist_0 + 1.5 * rho / q:
    dh = abs(F(H_STEP, q) - F(127, 256 * N))
    dm = abs(F(M_CELL, q) - F(14, 256 * N))
    dist_b_iv = f2iv(N * dh + dm / 2 + F(1, q) + F(3 * rho, 2 * q))
    low_shift_per_k = 2 * iv.pi * exp(D(1)) * dist_b_iv
    bins_b = defaultdict(int)
    res_set = set(RESONANT_SET)
    for k in range(1, K0_BAND + 1):
        if k in res_set:
            continue
        extra_g = int(mp.ceil(mp.mpf((low_shift_per_k * k * G_GRID).b)))
        assert D(extra_g) >= (low_shift_per_k * k * G_GRID).b
        bins_b[ceil_div(mgf_arr[k] + extra_g, 10**8)] += wal_arr[k]

    # First-edge high-frequency band (k > 2^17, s = 1.5) via exact double summation by parts + Jacobi-Anger:
    corners = sorted(set(t for p_pt in pts for t in (p_pt - 1, p_pt)))
    corner_set = set(corners)
    corner_terms = [(t, f_int(t + 1) - 2 * f_int(t) + f_int(t - 1)) for t in corners]
    corner_terms = [(t, c) for t, c in corner_terms if c != 0]
    int_segs = []
    for a_pt, b_pt, va, vb, sl in segs:
        if sl == 0:
            continue
        t_lo = a_pt
        while t_lo < b_pt and t_lo in corner_set:
            t_lo += 1
        t_hi = b_pt - 1
        while t_hi >= t_lo and t_hi in corner_set:
            t_hi -= 1
        if t_lo <= t_hi:
            int_segs.append((t_lo, t_hi, 2 * sl * sl))
    assert sum(c for _, c in corner_terms) + sum((th - tl + 1) * val for tl, th, val in int_segs) == 0
    tv2 = sum(abs(c) for _, c in corner_terms) + sum((th - tl + 1) * abs(val) for tl, th, val in int_segs)
    lip_theta = D(2 * w1 + G0 + rho) / 2

    def eval_hat_pt(theta_pt: iv.mpf) -> iv.mpf:
        half = theta_pt / 2
        sh = sin(half)
        s_val = D(0)
        for t, c in corner_terms:
            s_val += c * cos(theta_pt * (D(2 * t - mid2) / 2))
        for tl, th_i, val in int_segs:
            num = sin(theta_pt * (D(2 * th_i + 1 - mid2) / 2)) - sin(theta_pt * (D(2 * tl - 1 - mid2) / 2))
            s_val += val * num / (2 * sh)
        return -s_val / (4 * sh * sh * D(sum_sq))

    def max_abs_hat_on(th_a: iv.mpf, th_b: iv.mpf) -> iv.mpf:
        mid = (th_a + th_b) / 2
        rad = (th_b - th_a) / 2
        return abs(eval_hat_pt(mid)) + lip_theta * rad

    # Certify |hat_w1^(2)(k)| < 0.503 for ALL k >= al_cut * q / rho:
    al_cut = D("0.70") if b <= 31 else D("0.90")
    al_top = D("5.0")
    th_lo = 2 * iv.pi * al_cut / D(rho)
    th_hi = 2 * iv.pi * al_top / D(rho)
    N_grid = 512
    mx_cut = D(0)
    for i in range(N_grid):
        a_th = th_lo + (th_hi - th_lo) * i / N_grid
        b_th = th_lo + (th_hi - th_lo) * (i + 1) / N_grid
        v_ub = max_abs_hat_on(D(a_th.a), D(b_th.b))
        if v_ub.b > mx_cut.b:
            mx_cut = v_ub
    ub_top = D(tv2) / (D(sum_sq) * 4 * sin(al_top * iv.pi / D(rho)) ** 2)
    assert mx_cut < D("0.503") and ub_top < D("0.503")

    I_vals = [bessel_iv("1.5", r) for r in range(7)]
    tail_r7 = exp(D("1.5")) - I_vals[0] - 2 * sum(I_vals[1:])
    # Certify sin(pi * x) / x > 3.09 for 0 < x <= 6/64 = 3/32:
    assert sin(iv.pi * D(3) / 32) / (D(3) / 32) > D("3.09")
    w_cell_min = D(M_min * rho) / D(q)
    m_subA = I_vals[0] + 2 * sum(I_vals[r] / (D("3.09") * r * K0_BAND * w_cell_min) for r in range(1, 7)) + tail_r7

    N_al = 256
    al_start, al_end = D(1) / 64, al_cut
    subB_pairs = []
    for i in range(N_al):
        a0 = al_start + (al_end - al_start) * i / N_al
        a1 = al_start + (al_end - al_start) * (i + 1) / N_al
        al_iv = iv.mpf([a0.a, a1.b])
        th_a = 2 * iv.pi * D(a0.a) / D(rho)
        th_b = 2 * iv.pi * D(a1.b) / D(rho)
        w_ub = min(D(1).b, max_abs_hat_on(D(th_a.a), D(th_b.b)).b)
        mgf_ub = I_vals[0] + tail_r7
        for r in range(1, 7):
            s_iv = abs(sin(iv.pi * r * al_iv))
            term = D(1) if s_iv.a <= 0 else D(min(D(1).b, (1 / (D(M_min) * s_iv)).b))
            mgf_ub += 2 * I_vals[r] * term
        subB_pairs.append((D(w_ub), D(mgf_ub.b)))

    bands_b = {}
    for n_g, low_s, high_s in GROUPS_SPEC:
        r_lo, R0 = D(low_s), D(high_s)
        e_r = exp(-r_lo)
        le = sum(D(wt) / G_GRID * min(1 - r_lo * r_lo, 4 * (e_r * idx / 10000) ** n_g / n_g) for idx, wt in bins_b.items())
        best_base = exp(-D("1.5") * R0) * m_subA
        for w_ub, mgf_ub in subB_pairs:
            if w_ub <= R0:
                continue
            cand = exp(-D("1.5") * (R0 / w_ub)) * mgf_ub
            if cand.b > best_base.b:
                best_base = cand
        he = 4 * D(55) ** 4 * 4 / (n_g * D("1.5")) * (best_base ** n_g)
        floor_v = max(
            (r_lo * r_lo + D(".212") * (1 - r_lo * r_lo) + D(".014") * (R0**2 - r_lo**2)).b,
            (R0 * R0 + D(".015") * (1 - R0 * R0)).b,
        )
        bands_b[n_g] = max(floor_v, D(".361").b) + le + he + D("1e-12")

    v_mat = D(".625")
    slope = D(".013")
    fail_g = D(207 * 3) / 1250000

    def Fcost(x: iv.mpf) -> iv.mpf:
        a_v = sq((1 - 2 * v_mat * v_mat + v_mat * v_mat * x) / (1 - 2 * v_mat * v_mat + 2 * v_mat * v_mat * x))
        return 1 / (2 + v_mat + a_v)

    def cbar_b(l_ep: int) -> iv.mpf:
        n_g = max(i for i in bands_b if i * cap_A <= l_ep)
        z = D(perm(N, 8)) / l_ep - 1
        h_lam = A_lam * z * z + B_lam * z + D("6.5") * fail_g
        h_wide = A_wide * z * z + B_wide * z + fail_g
        return Fcost(bands_b[n_g] + h_wide) + slope * h_lam

    cbar_list = [cbar_b(l_ep) for l_ep in cuts[:-1]]
    max_cbar_b = max(c.b for c in cbar_list)
    if b == 31:
        assert max_cbar_b < D(".290748")

    # Evaluate across all 1034 pieces of [LO_Q, HI_Q]:
    a_br, b_br = D("1.256430") / W80, D("1.256433") / W80
    integrated_results = {}
    for pol_key, h_pol in (("full", h0_iv), ("priv52", hc52_iv)):
        best_B = D(0)
        worst_seg = None
        for idx, (l_ep, r_ep) in enumerate(zip(cuts[:-1], cuts[1:])):
            cb = cbar_list[idx]
            x_win = h_pol * r_ep if h_pol * r_ep < a_br else h_pol * l_ep if h_pol * l_ep > b_br else None
            peak = D(".638174") * sq(D(W80)) if x_win is None else sq(x_win) * gW_iv(x_win)

            t_supp_r = r_ep * t0_iv * supp_fac * wide_supp
            assert sq(t_supp_r) + sq(2 * (1 - (D(q) / D(U)) ** D("4.5"))) < D(".001")
            eta0_r = sq(t_supp_r) / (1 - t_supp_r)
            read_per_sqx = D(".73") ** 2 * sq(r_ep * t0_iv) * sq(t0_iv / h_pol) * wide_supp / (1 - t_supp_r) ** 2

            R_ratio = sq(t0_iv / h_pol)
            mean_l2_c1 = R_ratio * (1 + D(d) / D(q)) * (
                (1 - p_bnd) * l2_fac * wide_infl * cb + p_bnd * (D(1) / 3)
            )
            rem_per_sqx = 14 * (1 + eta0_r) * (r_ep * t0_iv * supp_fac * wide_supp) / ((1 - t_supp_r) ** 2 * sq(l_ep * h_pol))
            hK_per_sqx = mean_l2_c1 + rem_per_sqx + del_P0 / sq(l_ep * h_pol)

            tau_float = mp.sqrt(mp.mpf(read_per_sqx.b) / mp.mpf(hK_per_sqx.a) / (1 + mp.mpf(eta0_r.b) ** 2))
            tau = D(mp.nstr(tau_float, 20))
            assert tau > 0
            tot_per_sqx = (1 + tau) * (1 + eta0_r**2) * hK_per_sqx + (1 + 1 / tau) * read_per_sqx
            B_piece = P0 * p_iv * peak * tot_per_sqx
            if B_piece.b > best_B.b:
                best_B = B_piece
                worst_seg = (l_ep, r_ep)
        beta_t2 = (sq(best_B + lift) + 2 * P0 * sq(gamma_b)) ** 2 + exc
        integrated_results[pol_key] = (beta_t2, worst_seg)

    return {
        "b": b,
        "occ": occ,
        "M_min": M_min,
        "gamma_b": gamma_b,
        "p_bnd": p_bnd,
        "l2_fac": l2_fac,
        "choquet_fac": choquet_fac,
        "mx_cut": mx_cut,
        "ub_top": ub_top,
        "max_cbar_b": mp.nstr(mp.mpf(max_cbar_b), 75),
        "levels": {k: (v[0], v[1]) for k, v in levels_results.items()},
        "integrated": {k: (v[0], v[1]) for k, v in integrated_results.items()},
    }


# ============================================================================
# 4. Outsourced win reduction (eq:win-upper) and  52-bit certification
# ============================================================================
def exact_gamma_b(b: int) -> F:
    rho = 1 << (256 - b)
    occ = 0
    for a in range(N):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        occ += (right // rho) - (left // rho) + 1
    return F(occ, M_CELL)


GAMMA_52_EXACT_F = exact_gamma_b(52)
assert GAMMA_52_EXACT_F < F(1, 1 << 197)
GAMMA_52_EXACT_IV = f2iv(GAMMA_52_EXACT_F)
GAMMA_52_CAP_IV = D(1) / D(1 << 197)


def win_upper_iv(beta_iv: iv.mpf, P_val: int = P0, Q_on: int = QON_DEFAULT, gamma_iv: iv.mpf = GAMMA_52_CAP_IV) -> iv.mpf:
    """Equation (eq:win-upper) of the paper in 80-digit interval arithmetic."""
    t_comm = 2 * (P_val + Q_on) + 8
    K_tot = P_val + Q_on + N + 24 * W80 + 85
    delta_0 = D(comb(N, 2)) * (D(1) / D(U) + D(1) / D(V_SHORT))
    alpha = p_iv + e_star_iv
    term_comm = ((sq(D(6)) * (t_comm + 1) + 1) * sq(D(N) / D(V_SHORT)) + (2 * t_comm + 1) * sq(gamma_iv)) ** 2
    term_coll = 8 * ((K_tot + 2) * sq(D(K_tot + 1)) + 1) ** 2 / D(U)
    term_sw = D(128 * K_tot**3) / D(U)
    term_amp = (D(4 * P_val) / D(1 << 128) + sq(beta_iv) + (sq(D(6)) * (Q_on + 3) + 1) * sq(alpha)) ** 2
    return delta_0 + term_comm + term_coll + term_sw + term_amp


def fmt_up(x_iv: iv.mpf, digits: int = 8) -> str:
    """Format upper endpoint of x_iv rounded STRICTLY UPWARD to `digits` significant figures."""
    xb = mp.mpf(x_iv.b)
    e = int(mp.floor(mp.log10(xb)))
    scaled = xb * (mp.mpf(10) ** (digits - 1 - e))
    n = int(mp.ceil(scaled))
    if D(n) * (D(10) ** (e - digits + 1)) <= x_iv.b:
        n += 1
    if n >= 10**digits:
        n //= 10
        e += 1
    s = str(n)
    res = f"{s[0]}.{s[1:]}e{e:+d}"
    assert D(res) >= x_iv
    return res


def check_uniform_matrix_norms() -> None:
    """Assert every operator-norm bound, window peak constant, and small-instance double-SBP identity."""
    # Window peak unimodality and eq:geom-c (0.638174 * sqrt(W80)):
    left_w, right_w = D("1.256430") / W80, D("1.256433") / W80
    assert (1 + (2 * W80 - 1) * left_w) * exp((W80 - 1) * log(1 - left_w)) - 1 > 0
    assert (1 + (2 * W80 - 1) * right_w) * exp((W80 - 1) * log(1 - right_w)) - 1 < 0
    assert gW_iv(right_w) * right_w / sq(left_w) < D(".638174") * sq(D(W80))

    # Brute-force check of the exact double summation-by-parts identity on a small trapezoid:
    rho_s, w1_s, l1_s = 64, 20, 8
    G0_s = 2 * l1_s - 1
    pts_s = sorted(set([-rho_s, 0, w1_s - rho_s, w1_s, w1_s + G0_s - rho_s, w1_s + G0_s, 2 * w1_s + G0_s - rho_s, 2 * w1_s + G0_s]))

    def n1_s(t: int) -> int:
        return max(0, min(t + rho_s, w1_s) - max(t, 0)) + max(0, min(t + rho_s, 2 * w1_s + G0_s) - max(t, w1_s + G0_s))

    def f_s(t: int) -> int:
        v0 = n1_s(t)
        return v0 * v0

    mid2_s = 2 * w1_s + G0_s - rho_s
    sum_sq_s = sum(f_s(t) for t in range(-rho_s - 2, 2 * w1_s + G0_s + 3))
    segs_s = []
    for a_p, b_p in zip(pts_s, pts_s[1:]):
        Ls = b_p - a_p
        if Ls <= 0:
            continue
        va_s, vb_s = n1_s(a_p), n1_s(b_p - 1)
        sl_s = 0 if Ls == 1 else (vb_s - va_s) // (Ls - 1)
        segs_s.append((a_p, b_p, va_s, vb_s, sl_s))
    corners_s = sorted(set(t for p_p in pts_s for t in (p_p - 1, p_p)))
    cset_s = set(corners_s)
    cterms_s = [(t, f_s(t + 1) - 2 * f_s(t) + f_s(t - 1)) for t in corners_s if f_s(t + 1) - 2 * f_s(t) + f_s(t - 1) != 0]
    isegs_s = []
    for a_p, b_p, _, _, sl_s in segs_s:
        if sl_s == 0:
            continue
        tl_s = a_p
        while tl_s < b_p and tl_s in cset_s:
            tl_s += 1
        th_s = b_p - 1
        while th_s >= tl_s and th_s in cset_s:
            th_s -= 1
        if tl_s <= th_s:
            isegs_s.append((tl_s, th_s, 2 * sl_s * sl_s))
    for idx_th in range(1, 21):
        th_test = D(idx_th) * D("0.137")
        direct_sum = sum(f_s(t) * cos(th_test * (D(2 * t - mid2_s) / 2)) for t in range(-rho_s - 1, 2 * w1_s + G0_s + 2)) / D(sum_sq_s)
        sh_t = sin(th_test / 2)
        sbp_val = sum(c * cos(th_test * (D(2 * t - mid2_s) / 2)) for t, c in cterms_s)
        for tl_s, th_s_i, val_s in isegs_s:
            sbp_val += val_s * (sin(th_test * (D(2 * th_s_i + 1 - mid2_s) / 2)) - sin(th_test * (D(2 * tl_s - 1 - mid2_s) / 2))) / (2 * sh_t)
        sbp_closed = -sbp_val / (4 * sh_t * sh_t * D(sum_sq_s))
        assert abs(direct_sum - sbp_closed) < D("1e-55")

    v = D(".625")
    cut = D("5.12")
    slope = D(".013")

    def Fcost(x: iv.mpf) -> iv.mpf:
        a = sq((1 - 2 * v * v + v * v * x) / (1 - 2 * v * v + 2 * v * v * x))
        return 1 / (2 + v + a)

    def Fgram(l: iv.mpf) -> iv.mpf:
        return 1 / (1 + v + 2 * sq(1 - v * v * (l - 1) / 4))

    def Fold(l: iv.mpf) -> iv.mpf:
        return 1 / (2 + sq(l / (l - 1)))

    assert F("5.12") * F(5, 8) ** 2 / 2 == 1
    assert Fgram(D("2.5")) < Fcost(D(".361"))
    assert Fgram(cut) < Fold(cut) < Fcost(D(".361")) + slope * (cut - D("2.5"))
    assert 1 / (2 * (cut - 1) ** 2) < 4 * slope

    Lmax = 1 + v + 2 * sq(1 - v * v / 4)
    Lmin = 1 + v + 2 * sq(1 - (cut - 1) * v * v / 4)
    assert Lmax < D("3.52484") and Lmin > 3
    assert (1 + D(d) / D(q)) * max(1 / Lmin, D(1) / 3) < 1 / sq(D(8))

    # Unconditional slice-u bounds using ONLY 0 <= P_i'^(u) <= I (i.e. Lambda_u <= 9!):
    # Check across [Lmin, Lmax] for retained family (5) and for lem:feasible family:
    # Root centered norm <= sqrt(9 * (v/Lmin)^2) = 3*v/Lmin < 0.625 < 0.723!
    # Singleton centered norm <= sqrt((v + e)^2 + 8*(v/2)^2) / L:
    # Since e = (L - 1 - v)/2, (v + e)/L = (L - 1 + v)/(2L) <= 1/2 - (1-v)/(2*Lmax),
    # and sqrt(((Lmax - 1 + v)/2)^2 + 2*v^2) / Lmin < 0.723!
    uncond_slice_norms = [
        3 * v / Lmin,
        1 - 1 / Lmax,
        sq(((Lmax - 1 + v) / 2) ** 2 + 2 * v * v) / Lmin,
        (1 + v) / Lmin,
        sq(D(2)) * v / Lmin,
        1 / Lmin,
        1 - 1 / (2 + sq(D(2))),
        3 / (2 * (1 + sq(D(2)))),  # lem:feasible root centered norm with Lambda_u <= 9, Lambda >= 2
        1 / (1 + sq(D(2))),
        D(1) / 3,
    ]
    assert max(x.b for x in uncond_slice_norms) < D(".723")

    # Coefficient L1 sum |\alpha_R| + \sum_i |\beta_{R,i}| < 3 across both families:
    coef_sums = [
        1 + 9 * v / Lmin,
        (Lmax - 1) / Lmin + ((Lmax - 1 + v) / 2 + 4 * v) / Lmin,
        (Lmax - 2 + 2 * v) / Lmin,
        1 + D("4.5") / (1 + sq(D(2))),
    ]
    assert max(x.b for x in coef_sums) < D("3")

    b_col = D(99 * P0 + 36) / D(U)
    # Even at b=27 (largest t_0 among b >= 27), sqrt(t_0) + sqrt(2*(1-(q/U)^4.5)) < 0.001:
    rho27 = 1 << (256 - 27)
    t0_27 = HI_Q * t0_iv * prod(1 + D(rho27) / D(wi) for wi in WIDTH_80)
    assert D(".723") + sq(t0_27) + sq(2 * (1 - (D(q) / D(U)) ** D("4.5"))) < D(".724")
    assert D(".724") + sq(b_col) < D(".73")


def main() -> None:
    t_start = time.time()
    check_uniform_matrix_norms()
    cap_A = compute_cap_A()
    assert cap_A == 106182803938536 and LO_Q // cap_A == 48
    wal_arr, mgf_arr, bins52 = build_base_tables()

    cuts = sorted(
        {LO_Q + (HI_Q - LO_Q) * i // 1024 for i in range(1025)}
        | {n_g * cap_A for n_g, _, _ in GROUPS_SPEC if LO_Q < n_g * cap_A < HI_Q}
    )
    assert len(cuts) - 1 == 1034

    # ------------------------------------------------------------------------
    # Baseline b=52 spectral curve & : 52-bit conservative win + P_max
    # ------------------------------------------------------------------------
    A52, B52, A2_52, B2_52 = spectral_poly_coeffs(wal_arr, D(0))
    assert A52 < D(".0036249960") and B52 < D(".0206348035")
    assert A2_52 < D(".0021481013") and B2_52 < D(".0055513609")

    I0_15 = bessel_trunc_F(F(3, 2), 0)
    base_hi52 = (f2iv(I0_15) + D("1e-14")) * (1 + 1 / (D(".00048") * K0_BAND)) + D("1e-12")
    bands52 = {}
    for n_g, low_s, high_s in GROUPS_SPEC:
        r_lo, R0 = D(low_s), D(high_s)
        le = sum(D(wt) / G_GRID * min(1 - r_lo**2, 4 * (exp(-r_lo) * idx / 10000) ** n_g / n_g) for idx, wt in bins52.items())
        he = 4 * D(55) ** 4 * 4 / (n_g * D("1.5")) * (exp(-R0 * D("1.5")) * base_hi52) ** n_g
        fl = max((r_lo**2 + D(".212") * (1 - r_lo**2) + D(".014") * (R0**2 - r_lo**2)).b, (R0**2 + D(".015") * (1 - R0**2)).b)
        bands52[n_g] = max(fl, D(".361").b) + le + he + D("1e-12")

    v_mat = D(".625")
    fail_g = D(207 * 3) / 1250000

    def Fcost(x: iv.mpf) -> iv.mpf:
        a_v = sq((1 - 2 * v_mat**2 + v_mat**2 * x) / (1 - 2 * v_mat**2 + 2 * v_mat**2 * x))
        return 1 / (2 + v_mat + a_v)

    cbar52 = []
    for l_ep in cuts[:-1]:
        n_g = max(i for i in bands52 if i * cap_A <= l_ep)
        z = D(perm(N, 8)) / l_ep - 1
        cbar52.append(Fcost(bands52[n_g] + A2_52 * z**2 + B2_52 * z + fail_g) + D(".013") * (A52 * z**2 + B52 * z + D("6.5") * fail_g))

    a_br, b_br = D("1.256430") / W80, D("1.256433") / W80
    # Precompute piece constants at 52 bits for both full-scalar (h0, p) and conservative Int_* (hcp52, hcp52):
    pieces_52 = []
    for idx, (l_ep, r_ep) in enumerate(zip(cuts[:-1], cuts[1:])):
        cb = cbar52[idx]
        zeta = D(".0045")
        eta_r = sq(t0_iv * r_ep) / (1 - t0_iv * r_ep)
        J_r = 1 + eta_r**2 + eta_r * D(".73") ** 2 / zeta
        c_rate = cb * (1 + D(d) / D(q)) + zeta / 2 + zeta**2 / 2 + eta_r / 8

        # Full-scalar window peak
        xf = h0_iv * r_ep if h0_iv * r_ep < a_br else h0_iv * l_ep if h0_iv * l_ep > b_br else None
        pk_f = D(".638174") * sq(D(W80)) if xf is None else sq(xf) * gW_iv(xf)
        Rf = sq(t0_iv / h0_iv) / (1 - t0_iv * r_ep)

        # Conservative Int_*(S_valid) window peak (m_J = h'_c * g_W(Q * h'_c))
        xc = hcp52_iv * r_ep if hcp52_iv * r_ep < a_br else hcp52_iv * l_ep if hcp52_iv * l_ep > b_br else None
        pk_c = D(".638174") * sq(D(W80)) if xc is None else sq(xc) * gW_iv(xc)
        Rc = sq(t0_iv / hcp52_iv) / (1 - t0_iv * r_ep)

        pieces_52.append((l_ep, r_ep, J_r, eta_r, c_rate, pk_f, Rf, pk_c, Rc))

    ell = HI_Q * p_iv * 511 * d / q

    def eval_beta52(P_val: int, conservative: bool) -> iv.mpf:
        assert P_val >= N + 24 * W80 + 85  # ensures total outer calls <= 2*P_val in lem:share
        del_P = delta_iv(P_val)
        exc_P = 6 * (P_val**2) * e_star_iv
        w_mult = hcp52_iv if conservative else p_iv
        h_den = hcp52_iv if conservative else h0_iv
        lift_P = P_val * W80 * w_mult * (ell + sq(2 * ell))
        best = D(0)
        for l_ep, r_ep, J_r, eta_r, c_rate, pk_f, Rf, pk_c, Rc in pieces_52:
            pk = pk_c if conservative else pk_f
            R_q = Rc if conservative else Rf
            val = P_val * w_mult * pk * J_r * (R_q * c_rate + (1 + eta_r * D(".0045")) * del_P / sq(l_ep * h_den)) + exc_P + lift_P
            if val.b > best.b:
                best = val
        return best

    beta52_full = eval_beta52(P0, conservative=False)
    beta52_cons = eval_beta52(P0, conservative=True)
    assert beta52_full < D("6.9547919e-7")
    assert beta52_cons < beta52_full  # conservative Int_* coverage strictly smaller than full-scalar bound!

    win52_cons_Q0_cap = win_upper_iv(beta52_cons, P0, 0, GAMMA_52_CAP_IV)
    win52_cons_Q20_cap = win_upper_iv(beta52_cons, P0, QON_DEFAULT, GAMMA_52_CAP_IV)
    win52_cons_Q0_ex = win_upper_iv(beta52_cons, P0, 0, GAMMA_52_EXACT_IV)
    win52_cons_Q20_ex = win_upper_iv(beta52_cons, P0, QON_DEFAULT, GAMMA_52_EXACT_IV)

    # Also evaluate using full-scalar upper bound 6.9547919e-7 directly (since m_J^cons < m_J^full_ub):
    win52_from_full_Q0 = win_upper_iv(beta52_full, P0, 0, GAMMA_52_CAP_IV)
    win52_from_full_Q20 = win_upper_iv(beta52_full, P0, QON_DEFAULT, GAMMA_52_CAP_IV)

    # Pure secant root-finding from [56_000_000_000_000, P0] + exact 80-digit interval certification at cand and cand + 1:
    def find_pmax(fn_iv) -> int:
        x0, x1 = 56_000_000_000_000, P0
        y0 = float(mp.mpf(fn_iv(x0).b) - mp.mpf(TARGET.a))
        y1 = float(mp.mpf(fn_iv(x1).b) - mp.mpf(TARGET.a))
        assert y0 < 0 < y1
        for _ in range(12):
            if abs(x1 - x0) <= 2:
                break
            xn = int(round(x1 - y1 * (x1 - x0) / (y1 - y0)))
            xn = max(min(x0, x1) + 1, min(max(x0, x1) - 1, xn))
            yn = float(mp.mpf(fn_iv(xn).b) - mp.mpf(TARGET.a))
            if yn == 0.0:
                x0 = x1 = xn
                break
            if (yn > 0) == (y0 > 0):
                x0, y0 = xn, yn
            else:
                x1, y1 = xn, yn
        cand = (x0 + x1) // 2
        while fn_iv(cand).b > TARGET.a:
            cand -= 1
        while fn_iv(cand + 1).b <= TARGET.a:
            cand += 1
        v_at = fn_iv(cand)
        v_next = fn_iv(cand + 1)
        assert v_at.b <= TARGET.a < v_next.a
        print("Budget and successor",cand,v_at,v_next)
        return cand

    pmax_cov52 = find_pmax(lambda pv: eval_beta52(pv, conservative=False))
    pmax_win52_cons = find_pmax(lambda pv: win_upper_iv(eval_beta52(pv, conservative=True), pv, QON_DEFAULT, GAMMA_52_CAP_IV))

    print("========================================================================")
    print("Level-80 52-bit Public Conservative Policy Int_*(S_valid)")
    print("========================================================================")
    print(f"  Full-scalar coverage upper (Theorem 16 check): {fmt_up(beta52_full, 8)} (approx. iv.b = {mp.nstr(mp.mpf(beta52_full.b), 14)})")
    print(f"  Conservative Int_* coverage upper (P=2^48)   : {fmt_up(beta52_cons, 8)} (approx. iv.b = {mp.nstr(mp.mpf(beta52_cons.b), 14)})")
    print(f"  Conservative outsourced win (Q_on = 0,   2^-197 cap): {fmt_up(win52_cons_Q0_cap, 8)} (approx. iv.b = {mp.nstr(mp.mpf(win52_cons_Q0_cap.b), 14)})")
    print(f"  Conservative outsourced win (Q_on <= 2^20, 2^-197)  : {fmt_up(win52_cons_Q20_cap, 8)} (approx. iv.b = {mp.nstr(mp.mpf(win52_cons_Q20_cap.b), 14)})")
    print(f"  Conservative outsourced win (Q_on <= 2^20, exact g) : {fmt_up(win52_cons_Q20_ex, 8)} (approx. iv.b = {mp.nstr(mp.mpf(win52_cons_Q20_ex.b), 14)})")
    print(f"  Using full-scalar beta_ub directly (Q_on=0 / 2^20)  : {fmt_up(win52_from_full_Q0, 8)} / {fmt_up(win52_from_full_Q20, 8)}")
    print(f"  Ratio win_ub(Q_on<=2^20) / walk_lb(5.7411343e-7)    : < {fmt_up(win52_cons_Q20_cap / D('5.7411343e-7'), 7)}")
    print(f"  Refined P_max (52-bit full-scalar coverage <= 2^-21): {pmax_cov52:,d}")
    print(f"  Refined P_max (52-bit conservative win    <= 2^-21) : {pmax_win52_cons:,d}")
    print()

    # ------------------------------------------------------------------------
    # Serial certification across b in (27, 28, 29, 30, 31, 32)
    # ------------------------------------------------------------------------
    _SHARED["wal_arr"] = wal_arr
    _SHARED["mgf_arr"] = mgf_arr
    _SHARED["cap_A"] = cap_A
    _SHARED["cuts"] = cuts
    b_list = [27, 28, 29, 30, 31, 32]
    res_by_b = list(map(certify_one_b, b_list))
    print("========================================================================")
    print("Level-80 Partial Public Prefix Bounds (P = 2^48, target 2^-21 = 4.76837158e-7)")
    print("========================================================================")
    for row in res_by_b:
        b_val = row["b"]
        p_bnd = row["p_bnd"]
        l2_fac = row["l2_fac"]
        choquet_fac = row["choquet_fac"]
        b_t1_full, b_cs_full = row["levels"]["full"][0], row["levels"]["full"][1]
        b_t1_priv, b_cs_priv = row["levels"]["priv52"][0], row["levels"]["priv52"][1]
        w_t1_priv = win_upper_iv(b_t1_priv, P0, QON_DEFAULT, GAMMA_52_CAP_IV)
        w_cs_priv = win_upper_iv(b_cs_priv, P0, QON_DEFAULT, GAMMA_52_CAP_IV)

        b_t2_full, seg_f = row["integrated"]["full"][0], row["integrated"]["full"][1]
        b_t2_priv, seg_p = row["integrated"]["priv52"][0], row["integrated"]["priv52"][1]
        w_t2_priv_Q20 = win_upper_iv(b_t2_priv, P0, QON_DEFAULT, GAMMA_52_CAP_IV)
        w_t2_priv_Q0 = win_upper_iv(b_t2_priv, P0, 0, GAMMA_52_CAP_IV)

        print(f"--- b = {b_val} (rho = 2^{256-b_val}, occ = {row['occ']}, M_min = {row['M_min']}, p_bnd <= {fmt_up(p_bnd, 5)}) ---")
        print(f"  Edge-1 factors : L2 = {mp.nstr(mp.mpf(l2_fac.b), 8)}, Choquet = {mp.nstr(mp.mpf(choquet_fac.b), 8)}, max_cbar = {mp.nstr(mp.mpf(row['max_cbar_b']), 8)}")
        print(f"  Level-set (CS  c0<=1/3): full_cov <= {fmt_up(b_cs_full, 8)} | priv52_cov <= {fmt_up(b_cs_priv, 8)} | priv52_win(2^20) <= {fmt_up(w_cs_priv, 8)}")
        print(f"  Level-set (Chq c0<=1/3): full_cov <= {fmt_up(b_t1_full, 8)} | priv52_cov <= {fmt_up(b_t1_priv, 8)} | priv52_win(2^20) <= {fmt_up(w_t1_priv, 8)}")
        print(f"  Integrated (L2+Spectrum): full_cov <= {fmt_up(b_t2_full, 8)} (<2^-21: {b_t2_full < TARGET}) | priv52_cov <= {fmt_up(b_t2_priv, 8)} | priv52_win(2^20) <= {fmt_up(w_t2_priv_Q20, 8)} (<2^-21: {w_t2_priv_Q20 < TARGET}) | priv52_win(0) <= {fmt_up(w_t2_priv_Q0, 8)}")
        print(f"  Integrated worst Q-piece: full={seg_f}, priv52={seg_p}")

        # Upper column of the prefix table, in units of 10^-7.
        table = {27:"1.5159352", 28:"2.0883509", 29:"2.6697225",
                 30:"3.4917898", 31:"4.6008306", 32:"5.7596201"}
        stated = table[b_val]
        assert (b_t1_full if b_val <= 28 else b_t2_full) < D(stated+"e-7")
        print("Coverage upper", b_val, stated)
        if b_val == 30:
            assert b_t2_priv < D("3.4917967e-7")
        if b_val == 32:
            assert b_t2_priv < D("5.7596308e-7")
            assert w_t2_priv_Q0 < D("5.7596310e-7")
        if b_val <= 30:
            assert b_cs_full < TARGET and w_cs_priv < TARGET
            assert b_t1_full < TARGET and w_t1_priv < TARGET
        if b_val == 30:
            assert b_cs_full < D("4.0795848e-7") and w_cs_priv < D("4.1090231e-7")
        if b_val <= 31:
            assert b_t2_full < TARGET and b_t2_priv < TARGET and w_t2_priv_Q20 < TARGET

        if b_val == 30:
            assert b_t1_full < D("4.0537545e-7") and w_t1_priv < D("4.0830996e-7")
            assert b_t2_full < D("3.4917898e-7") and w_t2_priv_Q20 < D("3.5190285e-7") and w_t2_priv_Q0 < D("3.4917968e-7")
        if b_val == 31:
            assert b_t2_priv < D("4.6008392e-7")
            assert b_t2_full < D("4.6008306e-7") and w_t2_priv_Q20 < D("4.6320900e-7") and w_t2_priv_Q0 < D("4.6008393e-7")
        if b_val == 32:
            assert w_t2_priv_Q20 < D("5.7945902e-7")
            assert b_t2_full > TARGET and b_t2_full < D("5.7596201e-7")
        if b_val == 32:
            # Normalize the weighted hit vector on its actual support.
            rho = U >> 32
            k = 5623027781694248
            assert LO_Q <= k <= HI_Q
            length = 2*WIDTH_80[0]+2*ELL_LO_80[0]-2+rho
            t = k*t0_iv*D(length)/(2*WIDTH_80[0])
            wide = D(1)
            for wi in WIDTH_80[1:]:
                assert rho < wi
                t *= D(wi+rho-1)/wi
                wide *= sq(1-D(rho**2-1)/(3*rho*wi))
            f = t*(D(q)/U)**9
            r = D(2*N*q*length)/D(U)**2
            floor = 1/(4+14*sq(r/(1-f)))
            c1 = floor*(1-t)*(D(q)/U)**D("4.5")/sq(1-f)
            main_term = P0*p_iv*gW_iv(k*h0_iv)*sq(k*t0_iv)*l2_fac*wide*c1
            assert floor > D(".2497164664") and c1 > D(".2497164652")
            assert l2_fac > D(".81450229")
            assert main_term > D("4.79759932e-7") > TARGET
            assert (1-p_bnd)*main_term > D("4.7973385e-7") > TARGET
            print("weighted SDP, scaled cost, wide factor, leading term, with full-bucket probability")
            for v in (floor,c1,wide,main_term,(1-p_bnd)*main_term):
                print(v)
    # Independent tape only.
    rho88 = U >> 88
    h88 = F((q-16*rho88-9*d)*prod(4*(wi-2*rho88) for wi in WIDTH_80), U**9)
    assert W80*HI_Q*(P_UP_F-h88) < F("9.4827938e-17")
    assert exact_gamma_b(88) < F("3.0202242e-49")
    assert beta52_cons < D("6.9547782e-7")
    assert win52_cons_Q0_cap < D("6.9547783e-7")
    assert win52_cons_Q20_cap < D("6.9931885e-7")
    assert pmax_cov52 == 192986317785641
    assert pmax_win52_cons == 191703407412347
    assert win52_cons_Q20_cap < D("7.00e-7") and win52_cons_Q0_cap < D("6.955e-7")
    assert win52_cons_Q20_cap < D("1.218085")*D("5.7411343e-7")
    print(f"\nALL ASSERTIONS PASSED in {time.time() - t_start:.2f}s!")


if __name__ == "__main__":
    main()

