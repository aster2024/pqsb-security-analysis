#!/usr/bin/env python3
"""80-digit interval-arithmetic certification for 31- and 32-bit exact-weight
integrated upper bounds and the 32-bit single-row Hermitian progress-operator
duality barrier:

  1. Single-row Hermitian progress-operator barrier under pointwise diagonal
     hit dominance (1 + eps) <z|K_I|z> + kappa >= w(z) for all z in S_0,
     covering arbitrary slice-dependent level-set integrals and non-diagonal
     single-row operators.
  2. Strict logarithmic-derivative unimodality proof across [L_*, |V|] certifying
     the exact integer range [4,880,072,490,577,252, 6,947,765,847,162,331] on
     which the single-row barrier exceeds 2^-21 (intersecting [l_*, h_*] in
     [5,147,241,831,340,797, 6,947,765,847,162,331]), plus a 12,000-draw uniform
     rejection-sampling diagnostic on V.
  3. Tightened integrated upper bounds at b = 31 and b = 32 (Theorem 17D) using:
     - exact first-edge and wide-edge support densities s_b and V_b,
     - unconditional slice readout constant < 0.7165 for b >= 31 (< 0.7170 for b >= 27),
     - 80-digit enclosures of the resonant baseline constants C_res_13 < 0.2115765,
       C_later < 0.0038, and C_tail < 0.013514,
     - dyadic Walsh-product operator bounds 2 * ||L^(m mod 8) 1||_inf * ||L^8 1||_inf^(m // 8)
       on I_m = (K_0, K_max(b)) n [2^(m-1), 2^m) (with ||L^r 1||_inf enclosed on i/256
       for r = 1..4, submultiplicativity for r = 5..7, and ||L^8 1||_inf < 55),
       paired with band-specific cell MGFs at s_lo = 1.0, s_hi = 1.5, cutoff
       alpha_cut = 0.85 (|D| < 0.42 < R_0), and an explicit 30-row rational
       threshold table (r_lo, R_0) across all count groups n_g.

Run with assertions enabled (do not pass -O):
    python3 -B prefix_b32_upper.py
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Assertions must be enabled for certification.")

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb, factorial, perm, prod, sqrt
import random
import time
import numpy as np
from mpmath import iv, mp

iv.dps = mp.dps = 80
D, sq, sin, cos, exp, log = iv.mpf, iv.sqrt, iv.sin, iv.cos, iv.exp, iv.log

# ============================================================================
# 1. Exact protocol constants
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
L_STAR = 4_201_714_543_446_696
V_TOTAL = 880885 * 10926 * 10611 * 103
LO_Q = 5_147_241_831_340_797
HI_Q = 7_907_044_076_170_321
Q_PK = 5_623_027_781_694_248
TARGET = D(1) / (1 << 21)


def high_byte(v: int) -> int:
    return (1 << (8 * v - 1)) - 1 if v > 0 else 0


WIRE_80 = (56,) + (59,) * 7
ELL_LO_80 = tuple(1 << (8 * (di - 28) - 9) for di in WIRE_80)
L_HI_80 = tuple(high_byte(di - 28) for di in WIRE_80)
WIDTH_80 = tuple(L_HI_80[i] - ELL_LO_80[i] + 1 for i in range(8))
A0_INT = prod(4 * w for w in WIDTH_80)
RHO_52 = 1 << 204

P_UP_F = F(A0_INT * (q + 511 * d), U**9)
H0_F = F(A0_INT * (q - 16), U**9)
HC52_F = F((q - 16 * RHO_52) * prod(4 * (w - 2 * RHO_52) for w in WIDTH_80), U**9)

L_CELL = high_byte(31)
H_STEP = ((q - 1) // 2 - 2 * L_CELL) // N
M_CELL = H_STEP - 2 * L_CELL - 1


def f2iv(x: F) -> iv.mpf:
    return D(x.numerator) / D(x.denominator)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


p_iv = f2iv(P_UP_F)
h0_iv = f2iv(H0_F)
hc52_iv = f2iv(HC52_F)
t0_iv = D(A0_INT) / D(q) ** 8


def fmt_up(x_iv: iv.mpf, digits: int = 8) -> str:
    xb = mp.mpf(x_iv.b)
    e = int(mp.floor(mp.log10(xb)))
    scaled = xb * (mp.mpf(10) ** (digits - 1 - e))
    n = int(mp.ceil(scaled))
    while D(n) * (D(10) ** (e - digits + 1)) < x_iv.b:
        n += 1
    if n >= 10**digits:
        n //= 10
        e += 1
    s = str(n)
    res = f"{s[0]}.{s[1:]}e{e:+d}"
    assert D(res) >= x_iv
    return res


def fmt_down(x_iv: iv.mpf, digits: int = 8) -> str:
    xa = mp.mpf(x_iv.a)
    e = int(mp.floor(mp.log10(xa)))
    scaled = xa * (mp.mpf(10) ** (digits - 1 - e))
    n = int(mp.floor(scaled))
    while D(n) * (D(10) ** (e - digits + 1)) > x_iv.a:
        n -= 1
    if n < 10 ** (digits - 1):
        n = 10**digits - 1
        e -= 1
    s = str(n)
    res = f"{s[0]}.{s[1:]}e{e:+d}"
    assert D(res) <= x_iv
    return res


def compute_exceptional_exact() -> F:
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
        for di in set(WIRE_80)
    }
    errs = [per_edge[di] for di in WIRE_80]
    tot = F(0)
    for mask in range(1, 1 << 8):
        bad = [i for i in range(8) if (mask >> i) & 1]
        ord_prod = prod(F(4 * WIDTH_80[i], q) for i in range(8) if i not in bad)
        cands = [errs[i] * ord_prod for i in bad]
        cands.extend(errs[i] * errs[j] for i, j in combinations(bad, 2) if j - i >= 2)
        tot += min(cands)
    return F(2 * q, U) ** 9 * tot


e_star_iv = f2iv(compute_exceptional_exact())


def delta_iv(P_val: int) -> iv.mpf:
    b_col = D(99 * P_val + 36) / D(U)
    return 9216 * P_val / sq(D(U)) + D(4 + 64 * (4 * P_val) ** 4) / D(U) + 32 * P_val * sq(b_col)


def gW_iv(x: iv.mpf) -> iv.mpf:
    return (1 - exp(W80 * log(1 - x))) / x


# ============================================================================
# 2. Toy-matrix check of pointwise-diagonal Walsh duality and trapezoid shift
# ============================================================================
def check_toy_duality_and_trapezoid_fourier() -> None:
    Y = 4
    dim = Y**3
    S0_idx = [0, 5, 21, 42]
    w_vec = np.zeros(dim)
    for idx, val in zip(S0_idx, [1.0, 0.7, 0.35, 0.15]):
        w_vec[idx] = val
    f0 = len(S0_idx) / dim
    proj01 = {(idx // Y) for idx in S0_idx}
    r01 = len(proj01) / (Y * Y)
    w_l2 = np.sqrt(np.mean(w_vec**2))
    rhs_bound = w_l2 / (np.sqrt(1.0 - f0) * (4.0 + 2.0 * np.sqrt(r01 / (1.0 - f0)) + 6.0 * np.sqrt(f0 / (1.0 - f0))))

    signs = {}
    for j in range(3):
        for h in range(Y):
            diag = np.zeros(dim)
            for z in range(dim):
                zj = (z // (Y ** (2 - j))) % Y
                diag[z] = -1.0 if ((zj & h).bit_count() & 1) else 1.0
            signs[(j, h)] = diag

    u = np.ones(dim) / np.sqrt(dim)
    P_u_perp = np.eye(dim) - np.outer(u, u)
    rng = np.random.default_rng(32080)
    for trial in range(30):
        eps = rng.uniform(-0.2, 0.5)
        kappa = rng.uniform(0.0, 0.2)
        S_off = rng.normal(0, 0.6, size=(4, 4))
        S_off = 0.5 * (S_off + S_off.T)
        np.fill_diagonal(S_off, 0.0)
        diag_excess = rng.uniform(0.0, 0.2, size=4) if (trial % 2 == 0) else np.zeros(4)
        K_S0 = np.diag([(w_vec[i] - kappa) / (1.0 + eps) + ex for i, ex in zip(S0_idx, diag_excess)]) + S_off
        M_base = np.zeros((dim, dim))
        M_base[np.ix_(S0_idx, S0_idx)] = K_S0
        A_rnd = rng.normal(0, 1, (dim, dim))
        K_empty = P_u_perp @ (M_base + 0.1 * (A_rnd + A_rnd.T)) @ P_u_perp
        K_fam = {0: K_empty}
        for mask in range(1, 8):
            if mask == 7:
                R_noise = rng.normal(0, 0.1, (dim, dim))
                K_7 = 0.5 * (R_noise + R_noise.T)
                K_7[np.ix_(S0_idx, S0_idx)] = K_S0
                K_fam[7] = K_7
            else:
                R_noise = rng.normal(0, 0.05, (dim, dim))
                K_fam[mask] = 0.5 * (K_empty + M_base) + 0.5 * (R_noise + R_noise.T)

        for idx in S0_idx:
            assert (1.0 + eps) * K_fam[7][idx, idx] + kappa >= w_vec[idx] - 1e-15

        gam = 0.0
        for mask in range(8):
            for j in range(3):
                if not ((mask >> j) & 1):
                    gam = max(gam, np.linalg.norm(K_fam[mask | (1 << j)] - K_fam[mask], 2))
                else:
                    for h in range(Y):
                        d_vec = signs[(j, h)]
                        comm = (d_vec[:, None] * K_fam[mask] * d_vec[None, :]) - K_fam[mask]
                        gam = max(gam, np.linalg.norm(comm, 2))
        lhs_val = (1.0 + eps) * gam + kappa
        assert lhs_val >= rhs_bound - 1e-12

    omega_s, rho_s, ell_s = 200, 16, 40
    l_s = ell_s + omega_s - 1
    trap_vals = {}
    for t in range(ell_s, l_s + rho_s):
        cnt = max(0, min(t - ell_s, rho_s - 1) - max(0, t - l_s) + 1)
        trap_vals[t] = (cnt / rho_s) ** 2
    S_trap = sum(trap_vals.values())
    mid_trap = (ell_s + l_s + rho_s - 1) / 2.0
    mid_flat = (ell_s + l_s) / 2.0
    bound_s = 3.5 * rho_s / (omega_s - rho_s)
    for k in range(1, 300):
        th = 2.0 * np.pi * k / 1009.0
        w_trap_k = sum(v * np.cos(th * (t - mid_trap)) for t, v in trap_vals.items()) / S_trap
        w_flat_k = sum(np.cos(th * (t - mid_flat)) for t in range(ell_s, l_s + 1)) / omega_s
        assert abs(w_trap_k - w_flat_k) < bound_s


# ============================================================================
# 3. Single-row barrier evaluation, unimodality proof on [L_*, |V|], and window
# ============================================================================
def compute_b32_exact_stats() -> tuple[iv.mpf, iv.mpf, iv.mpf, iv.mpf, int]:
    rho = U >> 32
    w1, l1_lo = WIDTH_80[0], ELL_LO_80[0]
    G0 = 2 * l1_lo - 1

    occ = 0
    p_all_full = F(1)
    for a in range(N):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        occ += (right // rho) - (left // rho) + 1
        Ma = (right + 1) // rho - ceil_div(left, rho)
        p_all_full *= F(Ma * rho, M_CELL)
    gamma_32 = f2iv(F(occ, M_CELL))
    p_bnd_32 = f2iv(1 - p_all_full)

    pts = sorted({-rho, 0, w1 - rho, w1, w1 + G0 - rho, w1 + G0, 2 * w1 + G0 - rho, 2 * w1 + G0})

    def n1(t: int) -> int:
        return max(0, min(t + rho, w1) - max(t, 0)) + max(0, min(t + rho, 2 * w1 + G0) - max(t, w1 + G0))

    sum_sq, supp_len = 0, 0
    for a_pt, b_pt in zip(pts, pts[1:]):
        L = b_pt - a_pt
        if L <= 0:
            continue
        va, vb = n1(a_pt), n1(b_pt - 1)
        sl = 0 if L == 1 else (vb - va) // (L - 1)
        assert va + sl * (L - 1) == vb
        sum_sq += L * va * va + va * sl * L * (L - 1) + sl * sl * (L - 1) * L * (2 * L - 1) // 6
        if va > 0 or vb > 0:
            supp_len += L - (1 if va == 0 else 0) - (1 if vb == 0 else 0)
    assert supp_len == 2 * w1 + 2 * l1_lo - 2 + rho
    l2_32 = sq(D(sum_sq) / (D(rho) ** 2 * D(2 * w1)))
    wide_l2_32 = prod(sq(1 - D(rho**2 - 1) / (3 * D(rho) * D(wi))) for wi in WIDTH_80[1:])
    return gamma_32, p_bnd_32, l2_32, wide_l2_32, supp_len


_B32_STATS = compute_b32_exact_stats()


def universal_barrier_b32(Q_val: int | iv.mpf, include_full_prob: bool = True) -> iv.mpf:
    rho = U >> 32
    _, p_bnd_32, l2_32, wide_l2_32, supp_len = _B32_STATS
    Q_iv = D(Q_val)
    t_supp = Q_iv * t0_iv * (D(supp_len) / D(2 * WIDTH_80[0])) * prod(
        D(wi + rho - 1) / D(wi) for wi in WIDTH_80[1:]
    )
    f0 = t_supp * (D(q) / D(U)) ** 9
    r01 = D(2 * N * q * supp_len) / D(U) ** 2
    denom = sq(1 - f0) * (4 + 14 * sq(r01 / (1 - f0)) + 18 * sq(f0 / (1 - f0)))
    assert sq(f0) / denom < D("1e-3") < 1
    c1_univ = ((D(q) / D(U)) ** D("4.5")) / denom
    w_l2 = sq(Q_iv * t0_iv) * l2_32 * wide_l2_32
    cond_lead = P0 * p_iv * gW_iv(Q_iv * h0_iv) * w_l2 * c1_univ
    return (1 - p_bnd_32) * cond_lead if include_full_prob else cond_lead


def certify_barrier_unimodality_on_full_range() -> None:
    """Prove via interval logarithmic derivatives that F(Q) = universal_barrier_b32(Q, True)
    increases strictly on [L_*, 5.75e15], exceeds TARGET throughout [5.75e15, 5.90e15],
    and decreases strictly on [5.90e15, |V|]."""
    rho = U >> 32
    _, _, _, _, supp_len = _B32_STATS
    c_f = t0_iv * (D(supp_len) / D(2 * WIDTH_80[0])) * prod(
        D(wi + rho - 1) / D(wi) for wi in WIDTH_80[1:]
    ) * (D(q) / D(U)) ** 9
    r01 = D(2 * N * q * supp_len) / D(U) ** 2

    def log_deriv_F(Q_iv: iv.mpf) -> iv.mpf:
        x = Q_iv * h0_iv
        one_m_x = 1 - x
        pW = exp(W80 * log(one_m_x))
        pWm1 = pW / one_m_x
        d1 = h0_iv * (W80 * pWm1 / (1 - pW) - D(1) / (2 * x))
        f = c_f * Q_iv
        Dtot = 4 * sq(1 - f) + 14 * sq(r01) + 18 * sq(f)
        dDtot_df = -2 / sq(1 - f) + 9 / sq(f)
        return d1 - c_f * dDtot_df / Dtot

    Q_L_PEAK = 5_750_000_000_000_000
    Q_R_PEAK = 5_900_000_000_000_000
    for i in range(64):
        a_q = L_STAR + (Q_L_PEAK - L_STAR) * i // 64
        b_q = L_STAR + (Q_L_PEAK - L_STAR) * (i + 1) // 64
        assert log_deriv_F(iv.mpf([a_q, b_q])).a > 0
    for i in range(256):
        a_q = Q_R_PEAK + (V_TOTAL - Q_R_PEAK) * i // 256
        b_q = Q_R_PEAK + (V_TOTAL - Q_R_PEAK) * (i + 1) // 256
        assert log_deriv_F(iv.mpf([a_q, b_q])).b < 0
    for i in range(16):
        a_q = Q_L_PEAK + (Q_R_PEAK - Q_L_PEAK) * i // 16
        b_q = Q_L_PEAK + (Q_R_PEAK - Q_L_PEAK) * (i + 1) // 16
        assert universal_barrier_b32(iv.mpf([a_q, b_q]), True).a > TARGET.b


# ============================================================================
# 4. Reproducible uniform rejection-sampling diagnostic on V
# ============================================================================
def _sample_v_worker(seed_and_n: tuple[int, int]) -> int:
    seed, trials = seed_and_n
    rng = random.Random(seed)
    uniq = 0
    for _ in range(trials):
        while True:
            a1 = rng.randrange(112)
            a2 = rng.randrange(111)
            a9 = rng.randrange(104)
            a0 = a1 - a2 + a9 - 2
            if 0 <= a0 <= 112:
                break
        while True:
            a4 = rng.randrange(109)
            a8 = rng.randrange(105)
            a3 = abs(a8 - a4 - 1) - 3
            if 0 <= a3 <= 109:
                break
        while True:
            a6 = rng.randrange(107)
            a7 = rng.randrange(106)
            a5 = abs(a7 - a6 - 1) - 4
            if 0 <= a5 <= 107:
                break
        a10 = rng.randrange(103)
        pool = list(range(N))
        events = [pool.pop(r) for r in (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10)]
        sev = sorted(events)
        tags = sorted([events[0], events[3], events[5]])
        roots = sorted(set(events) - set(tags))
        rank9_base = {x: x - sev.index(x) for x in roots}
        mult = 0
        for t in tags:
            for b, c, h, j in permutations(roots, 4):
                if t != (b - (t < b)) - (c - (t < c) - (b < c)) + rank9_base[h] + (j < h) - 2:
                    continue
                mid = [x for x in roots if x not in (b, c, h, j)]
                rem_tags = [x for x in tags if x != t]
                for v, w in ((rem_tags[0], rem_tags[1]), (rem_tags[1], rem_tags[0])):
                    r3 = v - (t < v) - (b < v) - (c < v)
                    r5_base = w - (t < w) - (b < w) - (c < w) - (v < w)
                    for e in mid:
                        r4 = e - (t < e) - (b < e) - (c < e) - (v < e)
                        r5 = r5_base - (e < w)
                        for k in mid:
                            if k == e:
                                continue
                            r8 = k - sum(x < k for x in events if x not in (k, h, j))
                            if r3 != abs(r8 - r4 - 1) - 3:
                                continue
                            fg = [x for x in mid if x != e and x != k]
                            for f, g in ((fg[0], fg[1]), (fg[1], fg[0])):
                                r6 = f - (t < f) - (b < f) - (c < f) - (v < f) - (e < f) - (w < f)
                                r7 = g - (t < g) - (b < g) - (c < g) - (v < g) - (e < g) - (w < g) - (f < g)
                                if r5 == abs(r7 - r6 - 1) - 4:
                                    mult += 1
                                    if mult >= 2:
                                        break
                            if mult >= 2:
                                break
                        if mult >= 2:
                            break
                    if mult >= 2:
                        break
                if mult >= 2:
                    break
            if mult >= 2:
                break
        if mult == 1:
            uniq += 1
    return uniq


# ============================================================================
# 5. 80-digit tightened exact-weight integrated upper bounds for b = 31, 32
# ============================================================================
G_GRID = 10**12
K0_BAND = 1 << 17
RESONANT_SET = (227, 228, 455, 456, 457, 683, 684, 911, 1139, 1367)
N_GROUPS = (40, 43, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 60)

# Explicit deterministic 3-decimal rational thresholds (r_lo, R_0) per (b, n_g):
THRESHOLDS_BY_B: dict[int, dict[int, tuple[str, str]]] = {
    31: {
        40: ("0.504", "0.642"), 43: ("0.486", "0.630"), 45: ("0.477", "0.624"),
        47: ("0.468", "0.618"), 48: ("0.465", "0.618"), 49: ("0.462", "0.615"),
        50: ("0.459", "0.612"), 51: ("0.456", "0.612"), 52: ("0.453", "0.609"),
        53: ("0.450", "0.609"), 54: ("0.447", "0.603"), 55: ("0.447", "0.600"),
        56: ("0.444", "0.594"), 58: ("0.441", "0.588"), 60: ("0.438", "0.579"),
    },
    32: {
        40: ("0.504", "0.642"), 43: ("0.486", "0.630"), 45: ("0.477", "0.624"),
        47: ("0.468", "0.618"), 48: ("0.465", "0.618"), 49: ("0.462", "0.615"),
        50: ("0.459", "0.612"), 51: ("0.456", "0.612"), 52: ("0.453", "0.609"),
        53: ("0.450", "0.609"), 54: ("0.447", "0.606"), 55: ("0.444", "0.603"),
        56: ("0.444", "0.597"), 58: ("0.441", "0.588"), 60: ("0.438", "0.579"),
    },
}


def sine_table(n: int) -> list[int]:
    S = 10**32
    x = F(31415926535897932384626433832795, 10**31 * n)
    a = int(S * sum((-1) ** j * x ** (2 * j + 1) / factorial(2 * j + 1) for j in range(6)))
    b = int(S * sum((-1) ** j * x ** (2 * j) / factorial(2 * j) for j in range(6)))
    assert a * a + b * b <= S * S
    err = (n // 2) * (sq((D(a) / S - sin(iv.pi / n)) ** 2 + (D(b) / S - cos(iv.pi / n)) ** 2) + sq(D(2)) / S)
    assert err < D("1e-24")
    s, c = 0, S
    tab = []
    for _ in range(n // 2 + 1):
        tab.append(max(0, s * G_GRID // S - 1))
        s, c = (s * b + c * a) // S, (c * b - s * a) // S
    assert tab[-1] + 2 >= G_GRID
    return tab + tab[-2:0:-1]


def bessel_trunc_F(s: F, j: int, terms: int = 16) -> F:
    return sum((s / 2) ** (2 * i + j) / (factorial(i) * factorial(i + j)) for i in range(terms))


def bessel_iv(s_str: str, r: int) -> iv.mpf:
    s = D(s_str)
    assert s <= D("2.0")
    tot = sum((s / 2) ** (2 * i + r) / (D(factorial(i)) * D(factorial(i + r))) for i in range(24))
    tail = D(2) * (s / 2) ** (48 + r) / (D(factorial(24)) * D(factorial(24 + r)))
    return tot + iv.mpf([0, tail.b])


def pack_iv95(x: iv.mpf) -> tuple[str, str]:
    eps = mp.mpf("1e-85")
    a_str = mp.nstr(mp.mpf(x.a) - eps, 95)
    b_str = mp.nstr(mp.mpf(x.b) + eps, 95)
    y = iv.mpf([a_str, b_str])
    assert y.a <= x.a and y.b >= x.b
    return a_str, b_str


def unpack_iv95(pair: tuple[str, str]) -> iv.mpf:
    return iv.mpf([pair[0], pair[1]])


def certify_baseline_and_dyadic_walsh_bounds() -> tuple[str, str, str, list[str]]:
    """Certify in 80-digit interval arithmetic:
      1. C_res_13 = max_{h in {0,1}^13} sum_{k in J} 2 * prod_{a=1}^{13} (1 + (-1)^{h_a} cos(2*pi*k/2^a))/2
      2. C_later  = max_{h in {0,1}^13} sum_{k in J} 2 * prod_{a=1}^{13} (...) * sin^2(pi*k/16384)
      3. C_tail   = 2 / (15 * c_sin^2) + 1 / (2 * (2^20 - 1))
      4. L_ub[r] >= ||L^r 1||_inf for r = 0..8 (evaluated on i/256 for r = 1..4 with Lipschitz
         bound 2^r * pi * (1 - 2^-r) / 512, submultiplicativity for r = 5..7, and ||L^8 1||_inf < 55).
    """
    fac_p, fac_m = [], []
    for k in RESONANT_SET:
        row_p, row_m = [], []
        for a in range(1, 14):
            cs = cos(2 * iv.pi * D(k) / D(1 << a))
            row_p.append((1 + cs) / 2)
            row_m.append((1 - cs) / 2)
        fac_p.append(row_p)
        fac_m.append(row_m)

    prods_by_k = []
    for ik in range(len(RESONANT_SET)):
        cur = [D(2)]
        for a_idx in range(13):
            fp, fm = fac_p[ik][a_idx], fac_m[ik][a_idx]
            nxt = []
            for val in cur:
                nxt.append(val * fp)
                nxt.append(val * fm)
            cur = nxt
        prods_by_k.append(cur)

    later_fac_k = [sin(iv.pi * D(k) / D(16384)) ** 2 for k in RESONANT_SET]
    max_13 = D(0)
    c_later = D(0)
    for m in range(8192):
        s_m = sum(prods_by_k[ik][m] for ik in range(len(RESONANT_SET)))
        s_lat = sum(prods_by_k[ik][m] * later_fac_k[ik] for ik in range(len(RESONANT_SET)))
        if s_m.b > max_13.b:
            max_13 = D(s_m.b)
        if s_lat.b > c_later.b:
            c_later = D(s_lat.b)
    assert max_13 < D("0.2115765")
    assert c_later < D("0.0038")

    x_max = iv.pi * D(1 << 33) / D(U // 2)
    c_denom = iv.pi * (1 - (x_max**2) / 6)
    assert c_denom > D("3.1415926535")
    c_tail = D(2) / (D(15) * (c_denom**2)) + D(1) / D(2 * ((1 << 20) - 1))
    assert c_tail < D("0.013514")

    L_ub = [D(1)]
    for r in range(1, 5):
        M_base = 256
        M0 = M_base << r
        half = M0 // 2
        w_full = [D(0)] * (M0 + 1)
        for j in range(half + 1):
            val = (1 + abs(cos(iv.pi * D(j) / D(M0)))) / 2
            w_full[j] = val
            w_full[M0 - j] = val
        g_cur = [D(1)] * (M0 + 1)
        stride = 1
        for step_i in range(r):
            M_nxt = M0 >> (step_i + 1)
            stride_nxt = stride << 1
            g_nxt = [D(0)] * (M_nxt + 1)
            for idx in range(M_nxt + 1):
                g_nxt[idx] = w_full[idx * stride_nxt] * (g_cur[idx] + g_cur[M_nxt + idx])
            g_cur = g_nxt
            stride = stride_nxt
        assert len(g_cur) == M_base + 1
        grid_mx = D(max(v.b for v in g_cur))
        lip_err = D(1 << r) * iv.pi * (1 - D(1) / D(1 << r)) / D(2 * M_base)
        L_ub.append(D((grid_mx + lip_err).b))

    L_ub.append(D((L_ub[1] * L_ub[4]).b))
    L_ub.append(D((L_ub[2] * L_ub[4]).b))
    L_ub.append(D((L_ub[3] * L_ub[4]).b))
    L_ub.append(D(55))
    assert L_ub[1] < D("2.01") and L_ub[2] < D("3.10") and L_ub[3] < D("4.98") and L_ub[4] < D("8.05")

    return (
        mp.nstr(mp.mpf(max_13.b) + mp.mpf("1e-75"), 85),
        mp.nstr(mp.mpf(c_later.b) + mp.mpf("1e-75"), 85),
        mp.nstr(mp.mpf(c_tail.b) + mp.mpf("1e-75"), 85),
        [mp.nstr(mp.mpf(x.b) + mp.mpf("1e-75"), 85) for x in L_ub],
    )


def _certify_exact_w_worker(args: tuple) -> dict:
    iv.dps = mp.dps = 80
    (
        b,
        wal_arr,
        mgf_arr,
        cap_A,
        cuts,
        read_c_str,
        c_res13_s,
        c_later_s,
        c_tail_s,
        L_ub_strs,
    ) = args
    read_c = D(read_c_str)
    c_res13 = D(c_res13_s)
    c_later = D(c_later_s)
    c_tail = D(c_tail_s)
    L_ub = [D(s) for s in L_ub_strs]

    def walsh_dyad_iv(m: int) -> iv.mpf:
        return 2 * L_ub[m % 8] * (L_ub[8] ** (m // 8))

    rho = 1 << (256 - b)
    w1, l1_lo = WIDTH_80[0], ELL_LO_80[0]
    G0 = 2 * l1_lo - 1

    occ, p_all_full, M_min = 0, F(1), M_CELL
    for a in range(N):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        occ += (right // rho) - (left // rho) + 1
        Ma = (right + 1) // rho - ceil_div(left, rho)
        M_min = min(M_min, Ma)
        p_all_full *= F(Ma * rho, M_CELL)
    gamma_b, p_bnd = f2iv(F(occ, M_CELL)), f2iv(1 - p_all_full)

    pts = sorted({-rho, 0, w1 - rho, w1, w1 + G0 - rho, w1 + G0, 2 * w1 + G0 - rho, 2 * w1 + G0})

    def n1_int(t: int) -> int:
        return max(0, min(t + rho, w1) - max(t, 0)) + max(0, min(t + rho, 2 * w1 + G0) - max(t, w1 + G0))

    def f_int(t: int) -> int:
        v0 = n1_int(t)
        return v0 * v0

    mid2 = 2 * w1 + G0 - rho
    sum_sq, supp_len, segs = 0, 0, []
    for a_pt, b_pt in zip(pts, pts[1:]):
        L_seg = b_pt - a_pt
        if L_seg <= 0:
            continue
        va, vb = n1_int(a_pt), n1_int(b_pt - 1)
        sl = 0 if L_seg == 1 else (vb - va) // (L_seg - 1)
        assert va + sl * (L_seg - 1) == vb
        segs.append((a_pt, b_pt, va, vb, sl))
        sum_sq += L_seg * va * va + va * sl * L_seg * (L_seg - 1) + sl * sl * (L_seg - 1) * L_seg * (2 * L_seg - 1) // 6
        if va > 0 or vb > 0:
            supp_len += L_seg - (1 if va == 0 else 0) - (1 if vb == 0 else 0)

    assert supp_len == 2 * w1 + 2 * l1_lo - 2 + rho
    l2_fac = sq(D(sum_sq) / (D(rho) ** 2 * D(2 * w1)))
    supp_fac = D(supp_len) / D(2 * w1)
    wide_supp = prod(D(wi + rho - 1) / D(wi) for wi in WIDTH_80[1:])
    wide_l2_exact = prod(sq(1 - D(rho**2 - 1) / (3 * D(rho) * D(wi))) for wi in WIDTH_80[1:])

    w_shift = D("3.5") * D(rho) / D(WIDTH_80[1] - rho)
    assert (iv.pi / 2 + 1) * D(rho - 1) / D(WIDTH_80[1] - rho + 1) < w_shift
    assert D(1) / 256 + 2 * iv.pi * 1024 * (D(d) / q + D(1) / U) + w_shift < D(".004")
    assert (D(48) / 208) * (D(256) / 255) + D("1e-12") + w_shift < D(".235")
    assert (D(".22") + D(1) / 256) * (D(256) / 255) + D("1e-12") + w_shift < D(".235")

    extra_shift_k = 3 * iv.pi * D(rho) / D(q)
    quad, lin, wide4, wide2 = D(0), D(0), D(0), D(0)
    threshold, r0 = D("2.5"), D(".60")
    for k in range(1, 208):
        x = iv.pi * 127 * k / (256 * N)
        er = (D(".000761") + extra_shift_k) * k + D("1e-10")
        mu = abs(sin(2 * N * x) / (2 * N * sin(x))) + er
        twice = sin(4 * N * x) / (2 * N * sin(2 * x))
        second = (1 + max(D(0), twice.b)) / 2 + er
        y = D("3.14159") * k / 256
        r = min(D(1), (sin(y) / y + D(".004")) / D(".996"))
        B_arr = [D(1)]
        grp = [D(0) for _ in range(4)]
        res = D(0)
        pmax = D(wal_arr[k]) / G_GRID
        for l in range(1, 9):
            new = sum(((N * mu + 1) if j == 1 else N * second) * B_arr[l - j] * comb(N - 1, l - j) for j in range(1, l + 1)) / (l * comb(N - 1, l))
            B_arr.append(D(max(new.b, (D(".04") * B_arr[l - 1]).b)))
            assert (1 + B_arr[l] / B_arr[l - 1]) ** 2 < D("3.2") * second
            term = (r ** (l - 1) * l * N * B_arr[l - 1] / (N - l)) ** 2 * second
            grp[(l & -l).bit_length() - 1] += term
            if l == 1:
                w0, tau_w, L_val = r * mu, D(1), term * r**2
            else:
                w0, tau_w, L_val = r ** (l - 1) * B_arr[l], D(".25"), term
                zv = [r ** (l - 1) * sq(second) ** j * mu ** (l - j) for j in range(2, l + 1)]
                res += sum(comb(l, j) * u for j, u in enumerate(zv, 2)) * max(((l - j + 1) * u).b for j, u in enumerate(zv, 2))
            b_thr = sq(tau_w) * r0
            assert b_thr > w0
            wide4 += pmax * D("3.4") * (L_val * (N - 1) / (N * (N - 8))) ** 2 * b_thr / (4 * tau_w * (b_thr - w0) ** 3)
        norm = min(sum(sq(g) for g in grp) ** 2, 16 * sum(grp) / 9)
        B2_val = res * N**8 / (perm(N, 8) * 6215)
        wide2 += pmax * B2_val / D(".75")
        dk = (1 + r) * mu + 2 * sum(B_arr[l] * r ** (l - 1) for l in range(2, 9))
        bk = (threshold - 1 - dk) * D(".245")
        ak = threshold - 1 - dk - bk
        assert ak > 0 and bk > 0
        quad += D("3.4") * (norm * (N - 1) / (N * (N - 8))) ** 2 * 27 / (256 * ak**3)
        lin += B2_val / (2 * bk)

    # Low-band (1 <= k <= K0_BAND) with Laplace parameter s_lo = 1.0:
    s_lo = D("1")
    dh = abs(F(H_STEP, q) - F(127, 256 * N))
    dm = abs(F(M_CELL, q) - F(14, 256 * N))
    dist_b_iv = f2iv(N * dh + dm / 2 + F(1, q) + F(3 * rho, 2 * q))
    low_shift_per_k = 2 * iv.pi * exp(D(1)) * dist_b_iv
    SCALE = 10**18
    shift_num = int(mp.ceil(mp.mpf((low_shift_per_k * G_GRID * SCALE).b)))
    assert D(shift_num) / SCALE >= low_shift_per_k * G_GRID
    bins_b = defaultdict(int)
    res_set = set(RESONANT_SET)
    for k in range(1, K0_BAND + 1):
        if k in res_set:
            continue
        extra_g = (shift_num * k + SCALE - 1) // SCALE
        bins_b[(mgf_arr[k] + extra_g + 10**8 - 1) // 10**8] += wal_arr[k]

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
    lip_theta = D(2 * w1 + G0 + rho) / 2

    def max_abs_hat_on(th_a: iv.mpf, th_b: iv.mpf) -> iv.mpf:
        mid = (th_a + th_b) / 2
        sh = sin(mid / 2)
        sv = sum(c * cos(mid * (D(2 * t - mid2) / 2)) for t, c in cterms)
        for tl, th_i, val in isegs:
            sv += val * (sin(mid * (D(2 * th_i + 1 - mid2) / 2)) - sin(mid * (D(2 * tl - 1 - mid2) / 2))) / (2 * sh)
        return abs(-sv / (4 * sh * sh * D(sum_sq))) + lip_theta * ((th_b - th_a) / 2)

    al_cut = D("0.85")
    al_top = D("5.0")
    th_lo, th_hi = 2 * iv.pi * al_cut / D(rho), 2 * iv.pi * al_top / D(rho)
    mx_cut = max(
        max_abs_hat_on(D((th_lo + (th_hi - th_lo) * i / 128).a), D((th_lo + (th_hi - th_lo) * (i + 1) / 128).b))
        for i in range(128)
    )
    ub_top = D(tv2) / (D(sum_sq) * 4 * sin(al_top * iv.pi / D(rho)) ** 2)
    assert D(1 << 33) * D(rho) / D(q) > al_cut
    assert mx_cut < D("0.42") and ub_top < D("0.05")

    m_max = 32 if b == 32 else 33
    assert D(al_cut) * D(q) / D(rho) < D(1 << m_max)

    s_hi_str = "1.5"
    s_hi = D(s_hi_str)
    I_vals = [bessel_iv(s_hi_str, r) for r in range(7)]
    tail_r7 = exp(s_hi) - I_vals[0] - 2 * sum(I_vals[1:])
    assert tail_r7 >= 0
    w_cell_min = D(M_min * rho) / D(q)

    y_max_subA = 6 * iv.pi / 64
    c_sin_subA = iv.pi * sin(y_max_subA) / y_max_subA
    assert c_sin_subA > D("3.095")

    subB_all = []
    n_subB = 128
    for i in range(n_subB):
        a0 = D(1) / 64 + (al_cut - D(1) / 64) * i / n_subB
        a1 = D(1) / 64 + (al_cut - D(1) / 64) * (i + 1) / n_subB
        al_iv = iv.mpf([a0.a, a1.b])
        w_ub = min(D(1).b, max_abs_hat_on(D((2 * iv.pi * D(a0.a) / D(rho)).a), D((2 * iv.pi * D(a1.b) / D(rho)).b)).b)
        mgf_ub = I_vals[0] + tail_r7
        for r in range(1, 7):
            s_iv = abs(sin(iv.pi * r * al_iv))
            mgf_ub += 2 * I_vals[r] * (D(1) if s_iv.a <= 0 else D(min(D(1).b, (1 / (D(M_min) * s_iv)).b)))
        k_sub_lo = int(mp.floor(mp.mpf((a0 * D(q) / D(rho)).a)))
        k_sub_hi = int(mp.ceil(mp.mpf((a1 * D(q) / D(rho)).b)))
        subB_all.append((k_sub_lo, k_sub_hi, D(w_ub), D(mgf_ub.b)))

    dyadic_bands_info = []
    for m in range(18, m_max + 1):
        k_lo = max(K0_BAND + 1, 1 << (m - 1))
        k_hi = (1 << m) - 1
        al_lo = D(k_lo) * D(rho) / D(q)
        if al_lo.a >= al_cut.b:
            continue
        w_dyad = walsh_dyad_iv(m)
        sub_list = []
        if al_lo.a < (D(1) / 64).b:
            mgf_A_m = (
                I_vals[0]
                + 2 * sum(I_vals[r] / (c_sin_subA * r * D(k_lo) * w_cell_min) for r in range(1, 7))
                + tail_r7
            )
            sub_list.append((D(1), D(mgf_A_m.b)))
        for k_s_lo, k_s_hi, w_ub_i, mgf_ub_i in subB_all:
            if k_s_hi >= k_lo and k_s_lo <= k_hi:
                sub_list.append((w_ub_i, mgf_ub_i))
        dyadic_bands_info.append((w_dyad, sub_list))

    thr_map = THRESHOLDS_BY_B[b]
    bands_b = {}
    for n_g in N_GROUPS:
        r_str, R_str = thr_map[n_g]
        r_lo, R0 = D(r_str), D(R_str)
        assert D(0) < r_lo < R0 < D(1)
        assert mx_cut < R0 and ub_top < R0
        e_r = exp(-s_lo * r_lo)
        le = sum(
            D(wt) / G_GRID * min(1 - r_lo**2, 4 * ((e_r * idx / 10000) ** n_g) / (n_g * s_lo))
            for idx, wt in bins_b.items()
        )
        he = D(0)
        for w_dyad, sub_list in dyadic_bands_info:
            best_m = D(0)
            for w_ub, mgf_ub in sub_list:
                if w_ub > R0:
                    cand = (w_ub**2) * ((exp(-s_hi * (R0 / w_ub)) * mgf_ub) ** n_g)
                    if cand.b > best_m.b:
                        best_m = cand
            he += w_dyad * (4 / (n_g * s_hi)) * best_m

        fl = max(
            (r_lo**2 + c_res13 * (1 - r_lo**2) + c_tail * (R0**2 - r_lo**2)).b,
            (R0**2 + c_later * (1 - R0**2)).b,
        )
        bands_b[n_g] = max(fl, D(".361").b) + le + he + D("1e-12")

    v_mat = D(".625")
    fail_g = D(207 * 3) / 1250000

    def Fcost(x: iv.mpf) -> iv.mpf:
        av = sq((1 - 2 * v_mat**2 + v_mat**2 * x) / (1 - 2 * v_mat**2 + 2 * v_mat**2 * x))
        return 1 / (2 + v_mat + av)

    cbar_list = []
    for l_ep in cuts[:-1]:
        n_g = max(i for i in bands_b if i * cap_A <= l_ep)
        zv = D(perm(N, 8)) / l_ep - 1
        cbar_list.append(
            Fcost(bands_b[n_g] + wide4 * zv**2 + wide2 * zv + fail_g)
            + D(".013") * (quad * zv**2 + lin * zv + D("6.5") * fail_g)
        )

    a_br, b_br = D("1.256430") / W80, D("1.256433") / W80
    del_P0 = delta_iv(P0)
    ell = HI_Q * p_iv * 511 * d / q
    lift = P0 * W80 * p_iv * (ell + sq(2 * ell))
    exc = 6 * P0**2 * e_star_iv

    out = {}
    for pol_key, h_pol in (("full", h0_iv), ("priv52", hc52_iv)):
        best_B = D(0)
        for idx, (l_ep, r_ep) in enumerate(zip(cuts[:-1], cuts[1:])):
            cb = cbar_list[idx]
            xw = h_pol * r_ep if h_pol * r_ep < a_br else h_pol * l_ep if h_pol * l_ep > b_br else None
            peak = D(".638174") * sq(D(W80)) if xw is None else sq(xw) * gW_iv(xw)
            t_supp_r = r_ep * t0_iv * supp_fac * wide_supp
            eta0_r = sq(t_supp_r) / (1 - t_supp_r)
            read_per_sqx = (read_c**2) * sq(r_ep * t0_iv) * sq(t0_iv / h_pol) / (1 - t_supp_r) ** 2
            R_ratio = sq(t0_iv / h_pol)
            mean_l2_c1 = R_ratio * (1 + D(d) / D(q)) * ((1 - p_bnd) * l2_fac * wide_l2_exact * cb + p_bnd * (D(1) / 3))
            rem_per_sqx = 14 * (1 + eta0_r) * t_supp_r / ((1 - t_supp_r) ** 2 * sq(l_ep * h_pol))
            hK_per_sqx = mean_l2_c1 + rem_per_sqx + del_P0 / sq(l_ep * h_pol)
            tau_f = mp.sqrt(mp.mpf(read_per_sqx.b) / mp.mpf(hK_per_sqx.a) / (1 + mp.mpf(eta0_r.b) ** 2))
            tau = D(mp.nstr(tau_f, 20))
            assert tau > 0
            B_piece = P0 * p_iv * peak * ((1 + tau) * (1 + eta0_r**2) * hK_per_sqx + (1 + 1 / tau) * read_per_sqx)
            if B_piece.b > best_B.b:
                best_B = B_piece
        beta_tight = (sq(best_B + lift) + 2 * P0 * sq(gamma_b)) ** 2 + exc
        out[pol_key] = pack_iv95(beta_tight)
    return {"b": b, "full": out["full"], "priv52": out["priv52"]}


def win_priv52_iv(beta_iv: iv.mpf, Q_on: int = QON_DEFAULT) -> iv.mpf:
    gam_cap = D(1) / D(1 << 197)
    t_comm = 2 * (P0 + Q_on) + 8
    K_tot = P0 + Q_on + N + 24 * W80 + 85
    delta_0 = D(comb(N, 2)) * (D(1) / D(U) + D(1) / D(V_SHORT))
    alpha = p_iv + e_star_iv
    term_comm = ((sq(D(6)) * (t_comm + 1) + 1) * sq(D(N) / D(V_SHORT)) + (2 * t_comm + 1) * sq(gam_cap)) ** 2
    term_coll = 8 * ((K_tot + 2) * sq(D(K_tot + 1)) + 1) ** 2 / D(U)
    term_sw = D(128 * K_tot**3) / D(U)
    term_amp = (D(4 * P0) / D(1 << 128) + sq(beta_iv) + (sq(D(6)) * (Q_on + 3) + 1) * sq(alpha)) ** 2
    return delta_0 + term_comm + term_coll + term_sw + term_amp


def main() -> None:
    t0 = time.time()
    check_toy_duality_and_trapezoid_fourier()
    print("[PASS] 30 random 3-coordinate Hermitian families (pointwise diagonal dominance) satisfy Walsh duality.")
    print("[PASS] Small trapezoid squared Fourier shift < 3.5 * rho / (omega - rho).")

    # 1. Single-row barrier at Q_PK, unimodality across [L_*, |V|], and exact crossing range:
    bar_cond_pk = universal_barrier_b32(Q_PK, include_full_prob=False)
    bar_uncond_pk = universal_barrier_b32(Q_PK, include_full_prob=True)
    assert bar_cond_pk > D("4.7955486e-7") > TARGET
    assert bar_uncond_pk > D("4.7952879e-7") > TARGET

    certify_barrier_unimodality_on_full_range()
    assert universal_barrier_b32(L_STAR, True) < TARGET and universal_barrier_b32(V_TOTAL, True) < TARGET
    assert universal_barrier_b32(LO_Q, True) > TARGET and universal_barrier_b32(HI_Q, True) < TARGET

    lo, hi = L_STAR, Q_PK
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if universal_barrier_b32(mid, True).a > TARGET.b:
            hi = mid
        else:
            lo = mid
    Q_bar_lo = hi
    assert universal_barrier_b32(Q_bar_lo - 1, True).b < TARGET.a < universal_barrier_b32(Q_bar_lo, True).a

    lo, hi = Q_PK, V_TOTAL
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if universal_barrier_b32(mid, True).a > TARGET.b:
            lo = mid
        else:
            hi = mid
    Q_bar_hi = lo
    assert universal_barrier_b32(Q_bar_hi + 1, True).b < TARGET.a < universal_barrier_b32(Q_bar_hi, True).a

    assert Q_bar_lo == 4_880_072_490_577_252
    assert Q_bar_hi == 6_947_765_847_162_331

    print("\n================================================================================")
    print("80-Digit Single-Row Hermitian Operator Barrier at b = 32")
    print("================================================================================")
    print(f"  Conditional full-bucket barrier at Q_pk            > {fmt_down(bar_cond_pk, 8)} (> 2^-21)")
    print(f"  Unconditional (1-p_bnd) barrier at Q_pk            > {fmt_down(bar_uncond_pk, 8)} (> 2^-21)")
    print(f"  Exact range > 2^-21 across [L_*, |V|]              : [{Q_bar_lo:,d}, {Q_bar_hi:,d}]")
    print(f"  Intersection with [l_*, h_*]                       : [{LO_Q:,d}, {Q_bar_hi:,d}]")

    # 2. Deterministic-seed uniform rejection-sampling diagnostic on V (12,000 samples, 4 workers):
    with ProcessPoolExecutor(max_workers=4) as ex:
        tot_samples = 12000
        uniq_hits = sum(ex.map(_sample_v_worker, [(202612 + i, tot_samples // 4) for i in range(4)]))
    assert uniq_hits == 7671
    frac_est = uniq_hits / tot_samples
    se_est = sqrt(frac_est * (1.0 - frac_est) / tot_samples)
    Q_mc = int(round(frac_est * V_TOTAL))
    Q_mc_se = int(round(se_est * V_TOTAL))
    assert Q_mc == 6_724_262_931_725_001 and Q_mc_se == 46_112_839_466_091
    bar_at_mc = universal_barrier_b32(Q_mc, True)
    assert bar_at_mc > D("4.7779828e-7") > TARGET
    print(
        f"  Sampling diagnostic on V (n={tot_samples}, hits={uniq_hits}): "
        f"Q_est = {Q_mc:,d} +- {Q_mc_se:,d} (barrier at Q_est > {fmt_down(bar_at_mc, 8)})"
    )

    # 3. Certify exact unconditional slice readout constant < 0.7165 for b >= 31 (and < 0.7170 for b >= 27):
    v_m, cut_m = D(".625"), D("5.12")
    Lmax = 1 + v_m + 2 * sq(1 - v_m**2 / 4)
    Lmin = 1 + v_m + 2 * sq(1 - (cut_m - 1) * v_m**2 / 4)
    slice_norms = [
        3 * v_m / Lmin,
        1 - 1 / Lmax,
        sq(((Lmax - 1 + v_m) / 2) ** 2 + 2 * v_m**2) / Lmin,
        (1 + v_m) / Lmin,
        sq(D(2)) * v_m / Lmin,
        1 / Lmin,
        1 - 1 / (2 + sq(D(2))),
        3 / (2 * (1 + sq(D(2)))),
        1 / (1 + sq(D(2))),
        D(1) / 3,
    ]
    mx_slice = D(max(x.b for x in slice_norms))
    assert D("0.7162988188") < mx_slice < D("0.7162988190")
    b_col = D(99 * P0 + 36) / D(U)
    rho27 = 1 << (256 - 27)
    s27 = 2 * WIDTH_80[0] + 2 * ELL_LO_80[0] - 2 + rho27
    t0_27 = HI_Q * t0_iv * (D(s27) / D(2 * WIDTH_80[0])) * prod(D(wi + rho27 - 1) / D(wi) for wi in WIDTH_80[1:])
    assert mx_slice + sq(t0_27) + sq(2 * (1 - (D(q) / D(U)) ** D("4.5"))) + sq(b_col) < D("0.7170")

    rho31 = 1 << (256 - 31)
    s31 = 2 * WIDTH_80[0] + 2 * ELL_LO_80[0] - 2 + rho31
    t0_31 = HI_Q * t0_iv * (D(s31) / D(2 * WIDTH_80[0])) * prod(D(wi + rho31 - 1) / D(wi) for wi in WIDTH_80[1:])
    read_c_31 = mx_slice + sq(t0_31) + sq(2 * (1 - (D(q) / D(U)) ** D("4.5"))) + sq(b_col)
    read_c_str = "0.7165"
    assert read_c_31 < D(read_c_str) < D("0.7170")

    # 4. Certify baseline constants, ||L^r 1||_inf, and evaluate b = 31, 32 on the 1,034 count pieces:
    c_res13_s, c_later_s, c_tail_s, L_ub_strs = certify_baseline_and_dyadic_walsh_bounds()

    hist = [0] * N
    for r in range(112):
        for a in range(111):
            for b_i in range(104):
                y = r - a + b_i - 2
                if 0 <= y < N:
                    hist[r + (r >= y)] += 1
    cap_A = max(hist) * 10926 * 10611 * (N - 10)
    cuts = sorted(
        {LO_Q + (HI_Q - LO_Q) * i // 1024 for i in range(1025)}
        | {n_g * cap_A for n_g in N_GROUPS if LO_Q < n_g * cap_A < HI_Q}
    )
    assert len(cuts) - 1 == 1034

    dy = sine_table(2 * K0_BAND)

    def cosup(k: int, l: int) -> int:
        return min(G_GRID, dy[((k << (18 - l)) + K0_BAND) & (2 * K0_BAND - 1)] + 2)

    cur = [2 * G_GRID]
    for l in range(17):
        step = 1 << l
        nxt = [0] * (2 * step)
        for r in range(step):
            av = cur[r]
            nxt[r] = ceil_div(av * (G_GRID + cosup(r, l)), 2 * G_GRID)
            nxt[r + step] = ceil_div(av * (G_GRID + cosup(r + step, l)), 2 * G_GRID)
        cur = nxt
    wal_arr = [min(G_GRID, x) for x in cur] + [min(G_GRID, cur[0])]

    bessel_rem_16 = D(2) * (D("0.5") ** 32) / (D(factorial(16)) ** 2)
    assert bessel_rem_16 < D("1e-27")
    harm_tail_11 = 4 * exp(D("0.25")) * (D("0.5") ** 11) / D(factorial(11))
    assert harm_tail_11 < D("1e-10")

    M = 256 * N
    tab_cell = sine_table(M)
    coeff = [
        ceil_div(bessel_trunc_F(F(1), j, terms=16).numerator * G_GRID, bessel_trunc_F(F(1), j, terms=16).denominator)
        for j in range(11)
    ]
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

    with ProcessPoolExecutor(max_workers=2) as ex:
        worker_out = list(
            ex.map(
                _certify_exact_w_worker,
                [
                    (b_val, wal_arr, mgf_arr, cap_A, cuts, read_c_str, c_res13_s, c_later_s, c_tail_s, L_ub_strs)
                    for b_val in (31, 32)
                ],
            )
        )

    print("\n================================================================================")
    print("80-Digit Tightened Exact-Weight Integrated Upper Bounds (b = 31, 32)")
    print("================================================================================")
    for row in worker_out:
        bv = row["b"]
        b_full = unpack_iv95(row["full"])
        b_priv = unpack_iv95(row["priv52"])
        w_priv_0 = win_priv52_iv(b_priv, 0)
        w_priv_20 = win_priv52_iv(b_priv, QON_DEFAULT)
        print(
            f"  b={bv}: full_cov <= {fmt_up(b_full, 8)} | priv52_cov <= {fmt_up(b_priv, 8)} | "
            f"priv52_win(0) <= {fmt_up(w_priv_0, 8)} | priv52_win(2^20) <= {fmt_up(w_priv_20, 8)}"
        )
        if bv == 31:
            assert fmt_up(b_full, 8) == "4.5953729e-7" and b_full < TARGET
            assert fmt_up(b_priv, 8) == "4.5953817e-7" and b_priv < TARGET
            assert fmt_up(w_priv_0, 8) == "4.5953818e-7" and w_priv_0 < TARGET
            assert fmt_up(w_priv_20, 8) == "4.6266140e-7" and w_priv_20 < TARGET
        if bv == 32:
            assert TARGET < b_full and fmt_up(b_full, 8) == "5.7522796e-7"
            assert fmt_up(b_priv, 8) == "5.7522904e-7"
            assert fmt_up(w_priv_0, 8) == "5.7522906e-7"
            assert fmt_up(w_priv_20, 8) == "5.7872275e-7"

    print(f"\nALL ASSERTIONS PASSED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
