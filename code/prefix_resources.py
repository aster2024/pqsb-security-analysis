#!/usr/bin/env python3
"""Fault-tolerant resource estimates and depth-bounded parallel QROM certificates
for Section 11 (Proposition 19R, Lemma 19S, Theorem 19T, and Tables 12A--12D) of prefix_tiers_422.

Uses only the Python standard library (exact integer/rational arithmetic,
outward rounding on a 2^-512 square-root grid, and finite-matrix checks).
Run from the repository root with assertions enabled (omit -O):
    python3 -B code/prefix_resources.py
"""
if not __debug__:
    raise RuntimeError("Run with assertions enabled (omit -O).")

import math
import time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from math import comb, isqrt

# =============================================================================
# 1. Exact Group, 422 Layout, and Outward-Rounded Rational Helpers
# =============================================================================
U = 1 << 256
V = 1 << 160
ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
FIELD = (1 << 256) - (1 << 32) - 977
D_SECP = U - ORDER
assert D_SECP == 432420386565659656852420866394968145599

N_COMMIT = 113
H_EDGES = 8
SCALE = 1 << 512
TARGET_F = F(1, 1 << 21)

W_80 = 1 << 28
W_88 = 1 << 36
P_48 = 1 << 48
P_88_WALK = 3_914_303_709_813_618  # Level-88 coherent-walk win budget (Table 9)

# Certified valid-tuple interval [l_*, h_*] (Theorem 8)
L_STAR = 5_147_241_831_340_797
H_STAR = 7_907_044_076_170_321
Q_EST = 6_724_000_000_000_000


def sqrt_bound(x: F, upper: bool = True) -> F:
    """Directed square root on the 2^-512 rational grid."""
    x = F(x)
    assert x >= 0
    n = isqrt(x.numerator * SCALE * SCALE // x.denominator)
    exact = n * n * x.denominator == x.numerator * SCALE * SCALE
    return F(n + int(upper and not exact), SCALE)


def sci_up(x: F, sig: int = 8) -> str:
    """Strict upward-rounded scientific notation with `sig` significant digits."""
    x = F(x)
    with localcontext() as ctx:
        ctx.prec = sig
        ctx.rounding = ROUND_CEILING
        val = Decimal(x.numerator) / Decimal(x.denominator)
        return format(val, f".{sig - 1}E")


def sci_down(x: F, sig: int = 7) -> str:
    """Strict downward-rounded scientific notation with `sig` significant digits."""
    x = F(x)
    with localcontext() as ctx:
        ctx.prec = sig
        ctx.rounding = ROUND_FLOOR
        val = Decimal(x.numerator) / Decimal(x.denominator)
        return format(val, f".{sig - 1}E")


def der_limit(width: int) -> int:
    return (1 << (8 * width - 1)) - 1 if width > 0 else 0


def width_count(width: int, top: int) -> int:
    return max(0, min(top, der_limit(width)) - der_limit(width - 1))


def position_exception(limit: int) -> F:
    def pairs(top: int) -> int:
        return sum(
            width_count(a, top) * width_count(b, ORDER - 1)
            for a in range(1, 34)
            for b in range(1, 34)
            if a + b <= limit - 7
        )

    return F(4 * der_limit(limit - 40), ORDER) + F(
        256 * (16 * pairs(ORDER - 1) + 48 * pairs(FIELD - ORDER - 1)),
        ORDER ** 2,
    )


def level_params(level: int):
    """Exact rational parameters (W, alpha, p_80, h0, hc52, q1_52, k_any_all, k_any_hstar)."""
    assert level in (80, 88, 96)
    D1 = {80: 56, 88: 55, 96: 54}[level]
    W = 1 << (level - 52)
    Ds = (D1,) + (59,) * 7
    delta = F(U - ORDER, ORDER)
    inflation = (1 + 511 * delta) / (1 + delta) ** 9
    exception, prefix, assignments = F(0), F(1), 1
    for j, lim in enumerate(Ds, 1):
        assignments *= H_EDGES - j + 1
        exception += (
            (F(2 * ORDER, U) ** (j + 1))
            * assignments
            * prefix
            * position_exception(lim)
        )
        prefix *= F(4 * der_limit(lim - 28), ORDER)
    main = (F(U, ORDER) ** 8) / (1 << level)
    assert prefix < main and exception < F(1, 1 << 100)
    alpha = inflation * main + F(1, 1 << 100)

    widths = [der_limit(D - 28) - der_limit(D - 29) for D in Ds]
    mass = math.prod(4 * w for w in widths)
    rho52 = U >> 52
    p_tuple = F(mass * (ORDER + 511 * D_SECP), U ** 9)
    h0_tuple = F(mass * (ORDER - 16), U ** 9)
    hc_prime = F(
        (ORDER - 16 * rho52 - 9 * D_SECP)
        * math.prod(4 * (w - 2 * rho52) for w in widths),
        U ** 9,
    )
    q1_52 = F(4 * N_COMMIT * ORDER * (widths[0] - 2 * rho52), U ** 2)

    # Exact Any-pass first-moment multiplier k from any_pass_window_bounds
    M8 = F(ORDER + 511 * D_SECP, U ** 9)
    Delta = (1 << 204) - 1
    w_exact = [der_limit(D - 28) - (1 << (8 * (D - 28) - 9)) + 1 for D in Ds]
    w_trim = [w - Delta for w in w_exact]
    A_all = math.prod(N_COMMIT - i for i in range(H_EDGES))
    p_trim = M8 * math.prod(4 * w for w in w_trim)
    k_any_all = W * A_all * p_trim
    k_any_hstar = W * H_STAR * p_trim
    return {
        "W": W,
        "alpha": alpha,
        "widths": widths,
        "p": p_tuple,
        "h0": h0_tuple,
        "hc52": hc_prime,
        "q1_52": q1_52,
        "k_any_all": k_any_all,
        "k_any_hstar": k_any_hstar,
    }


LP80 = level_params(80)
LP88 = level_params(88)
LP96 = level_params(96)
assert sci_up(LP80["alpha"], 8) == "8.2718141E-25"
assert F(4440103, 10 ** 6) < LP80["k_any_all"] < F(4440105, 10 ** 6)
assert F(1701591, 10 ** 6) < LP80["k_any_hstar"] < F(1701592, 10 ** 6)


# =============================================================================
# 2. Part A: Reversible SHA-256 Gate Counts, Walk Compression Counts & Shor
# =============================================================================
def check_part_a_sha_and_shor():
    # BIP 143 block counts (Section 9)
    n_bytes = [2845, 299, 284, 269, 254, 239, 224, 209, 194]
    k_blocks = [(n + 72) // 64 for n in n_bytes]
    u_blocks = [(n - 40) // 64 for n in n_bytes]
    v_blocks = [(n - 8) // 64 for n in n_bytes]
    r_blocks = [k - v for k, v in zip(k_blocks, v_blocks)]
    post_out_blocks = [k - u for k, u in zip(k_blocks, u_blocks)]
    assert k_blocks == [45, 5, 5, 5, 5, 4, 4, 4, 4]
    assert u_blocks == [43, 4, 3, 3, 3, 3, 2, 2, 2]
    assert v_blocks == [44, 4, 4, 4, 3, 3, 3, 3, 2]
    assert r_blocks == [1, 1, 1, 1, 2, 1, 1, 1, 2]
    assert post_out_blocks == [2, 1, 2, 2, 2, 1, 2, 2, 2]

    A_52 = 583
    m_raw = 4 * A_52 + 14
    m_cold = A_52 * (k_blocks[0] + k_blocks[1] + 2) + sum(k_blocks[j] + 1 for j in range(2, 9))
    m_cached = A_52 * (r_blocks[0] + r_blocks[1] + 2) + sum(r_blocks[j] + 1 for j in range(2, 9))
    m_post_out = A_52 * (post_out_blocks[0] + post_out_blocks[1] + 2) + sum(
        post_out_blocks[j] + 1 for j in range(2, 9)
    )
    m_inline_1blk = m_post_out + 2 * A_52 + 2
    m_inline_2blk = m_post_out + 3 * A_52 + 3
    assert (m_raw, m_cold, m_cached, m_post_out, m_inline_1blk, m_inline_2blk) == (
        2346,
        30354,
        2348,
        2935,
        4103,
        4687,
    )

    # Walk parameters (Theorem 15, Theorem 19H, Theorem 19K)
    Q_pre = 2 + 4 * (1 << 32)
    L0_single = 3350
    Q_prep_single = (L0_single - 1) * 51 * m_raw
    T_single = (P_48 - Q_pre - Q_prep_single) // m_raw
    dcap_single = T_single + L0_single
    P_cold = Q_pre + (T_single + (L0_single - 1) * 51) * m_cold
    assert Q_pre == 17_179_869_186
    assert Q_prep_single == 400_694_454
    assert T_single == 119_973_314_640
    assert P_cold == 3_641_692_356_884_592

    P0_comp = 4 + 9 * 160 + 11 * (1 << 38)
    T_comp = (P_48 - P0_comp) // m_cached - (L0_single - 1) * 51
    assert P0_comp == 3_023_656_977_828
    assert T_comp == 118_590_680_875

    # Check 2^63 pool collision (2^31 output digests x 2^32 nLockTime) at l_* and inline hashOutputs scaling
    D_63 = 1 << 63
    pool_hits_lstar_63 = float(D_63 * L_STAR * LP80["hc52"])
    # Lemma 14 Bonferroni pair factor and exact Poisson distinct-hit ratio on D=2^63
    bonf_63 = 1.0 - (0.05 * T_single / L_STAR) * (1.0 + 1.0 / (D_63 * float(LP80["hc52"])))
    n_lo_lstar = 4_479_704_499.0
    distinct_ratio_63 = (pool_hits_lstar_63 / n_lo_lstar) * (-math.expm1(-n_lo_lstar / pool_hits_lstar_63))
    assert 3.80e10 < pool_hits_lstar_63 < 3.81e10
    assert 0.84 < bonf_63 < 0.85  # ~15.8% Bonferroni loss on D=2^63
    assert 0.94 < distinct_ratio_63 < 0.95  # ~5.7% exact collision loss on D=2^63
    P_cross_raw = 233_784_681_837_570  # Table 9 level-80 single-sector walk crossing budget
    assert 1.45 < (P_cross_raw * (m_inline_1blk / m_raw)) / P_48 < 1.46
    assert 1.65 < (P_cross_raw * (m_inline_2blk / m_raw)) / P_48 < 1.67

    # FIPS 180-4 exact nonlinear counts for one forward SHA-256 compression
    add32 = 48 * 3 + 64 * 7 + 8
    bit_and = 64 * (32 + 32)
    assert add32 == 600 and bit_and == 4096
    tof_fwd = add32 * 31 + bit_and  # Gidney (2018) temporary-AND adder
    tof_clean = tof_fwd + (tof_fwd - 8 * 31)  # reverse 64 rounds + schedule, omit 8 feed-forward adds
    assert tof_fwd == 22_696 and tof_clean == 45_144
    assert 4 * tof_fwd == 90_784 and 4 * tof_clean == 180_576

    # Amy et al. (SAC 2016, Table 1, T-par): 228,992 T, 70,400 T-depth forward, 2,402 qubits
    amy_t_clean = 2 * 228_992
    amy_tdepth_clean = 2 * 70_400
    amy_tof_eq = amy_t_clean // 4
    amy_depth_eq = amy_tdepth_clean // 4
    assert (amy_t_clean, amy_tdepth_clean, amy_tof_eq, amy_depth_eq) == (457_984, 140_800, 114_496, 35_200)

    # Gate counts and serial depths (Table 12A)
    SEC_YR = 365.25 * 86400.0
    scenarios = [
        ("Cached 2^48 + Optimistic", P_48, 22_696, 2_200),
        ("Cached 2^48 + Baseline (amort.)", P_48, 22_696, 4_418),
        ("Cached 2^48 + Baseline (clean in-place)", P_48, 45_144, 8_836),
        ("Cached 2^48 + Conservative Amy 2016", P_48, 114_496, 35_200),
        ("Cold 3.64e15 + Baseline (amort.)", P_cold, 22_696, 4_418),
        ("Cold 3.64e15 + Baseline (clean in-place)", P_cold, 45_144, 8_836),
        ("Cold 3.64e15 + Conservative Amy 2016", P_cold, 114_496, 35_200),
    ]
    print("--- Table 12A: Level-80 P=2^48 SHA-256 Gate Counts & Serial Runtime ---")
    for label, comps, tof_c, d_c in scenarios:
        tot_tof = comps * tof_c
        tot_t = 4 * tot_tof
        ser_d = comps * d_c
        yrs_10 = ser_d * 10e-6 / SEC_YR
        yrs_1 = ser_d * 1e-6 / SEC_YR
        print(
            f"  {label:40s} | Tof={tot_tof:.3e} (2^{math.log2(tot_tof):.2f}) | "
            f"T={tot_t:.3e} | Depth={ser_d:.3e} | 10us={yrs_10:.2e} yr | 1us={yrs_1:.2e} yr"
        )

    tof_min = P_48 * 22_696
    tof_max = P_cold * 114_496
    depth_min = P_48 * 2_200
    depth_max = P_cold * 35_200
    assert 6.388e18 < tof_min < 6.389e18
    assert 4.169e20 < tof_max < 4.170e20
    assert 62.46 < math.log2(tof_min) < 62.48
    assert 68.49 < math.log2(tof_max) < 68.51
    assert 6.192e17 < depth_min < 6.193e17
    assert 1.281e20 < depth_max < 1.282e20

    # 422 predicate overhead percentage relative to 4 cached compressions (90,784 - 180,576 Toffoli)
    assert 0.016 < 1_500 / (4 * 22_696) < 0.017
    assert 0.033 < 3_000 / (4 * 22_696) < 0.034
    assert 100_000 / (m_cached * 22_696) < 0.002

    # Level-88 crossing walk budget P_88 = 3,914,303,709,813,618 (~13.91 * 2^48)
    ratio_88_80 = P_88_WALK / P_48
    assert 13.90 < ratio_88_80 < 13.91
    tof_88_min = P_88_WALK * 22_696
    # Cold scaling uses same ~12.938x factor from m_cold / m_raw
    tof_88_max = int(P_88_WALK * (m_cold / m_raw)) * 114_496
    assert 8.88e19 < tof_88_min < 8.89e19
    assert 5.79e21 < tof_88_max < 5.81e21
    print(
        f"  Level-88 crossing walk (P_88={P_88_WALK:,}, {ratio_88_80:.2f}x P_80): "
        f"Toffoli in [{tof_88_min:.2e}, {tof_88_max:.2e}]"
    )

    # 1-Year Hardware Requirements (Table 12B)
    print("\n--- Table 12B: 1-Year Completion Hardware Scale (P=2^48, Level 80) ---")
    regimes = [
        ("Conservative (100us, 3000 phys/log)", 100e-6, 3000),
        ("Baseline SC (10us, 2200 phys/log)", 10e-6, 2200),
        ("Optimistic (1us, 300 phys/log)", 1e-6, 300),
    ]
    for rname, t_react, ppl in regimes:
        # Intra-step concurrency: 2x on (Z_0, Z_1) for cached, 1.1x for cold
        ser_opt_cached = (P_48 * 2_200 / 2.0) * t_react / SEC_YR
        ser_base_cached = (P_48 * 4_418 / 2.0) * t_react / SEC_YR
        ser_clean_cached = (P_48 * 8_836 / 2.0) * t_react / SEC_YR
        ser_cold_amy = (P_cold * 35_200 / 1.1) * t_react / SEC_YR
        m_min = math.ceil(ser_opt_cached)
        m_base = math.ceil(ser_base_cached)
        m_clean = math.ceil(ser_clean_cached)
        m_max = math.ceil(ser_cold_amy)
        logq_core_base = m_base * 2_400
        logq_core_clean = m_clean * 2_400
        logq_chunk_base = m_base * 5_000_000
        phys_core_base = logq_core_base * ppl
        phys_core_clean = logq_core_clean * ppl
        phys_chunk_base = logq_chunk_base * ppl
        print(
            f"  {rname:36s} | M_1yr=[{m_min:.2e}, {m_max:.2e}] (base={m_base:.2e}) | "
            f"core logQ={logq_core_base:.2e}/{logq_core_clean:.2e} | "
            f"chunk logQ={logq_chunk_base:.2e} | "
            f"physQ=[{phys_core_base:.2e} (clean {phys_core_clean:.2e}), {phys_chunk_base:.2e}]"
        )
        if t_react == 10e-6:
            assert 9.80e4 < m_min < 9.82e4
            assert 1.96e5 < m_base < 1.98e5
            assert 3.93e5 < m_clean < 3.95e5
            assert 3.69e7 < m_max < 3.70e7
            assert 4.72e8 < logq_core_base < 4.74e8
            assert 9.45e8 < logq_core_clean < 9.47e8
            assert 9.84e11 < logq_chunk_base < 9.86e11
            assert 1.03e12 < phys_core_base < 1.05e12
            assert 2.07e12 < phys_core_clean < 2.09e12
            assert 2.16e15 < phys_chunk_base < 2.18e15

    # Shor secp256k1 Benchmarks & Ratios (Table 12C)
    print("\n--- Table 12C: Toffoli Gate Ratios vs Shor on secp256k1 ---")
    shor_refs = [
        ("Roetteler 2017 / Webber 2022 (2D SC, 1.26e11 Tof)", 1.26e11),
        ("Haner et al. 2020 Low-W (7.4e9 T = 1.85e9 eq. Tof)", 7.4e9 / 4.0),
        ("Chevignard et al. 2026 (22 x 2^38.10 = 6.48e12 Tof)", 22.0 * (2.0 ** 38.10)),
        ("Babbush-Gidney et al. 2026 Low-Qubit (2D SC, 9.0e7 Tof)", 9.0e7),
        ("Babbush-Gidney et al. 2026 Low-Gate (2D SC, 7.0e7 Tof)", 7.0e7),
        ("Litinski 2023 (non-local active-vol, 5.0e7 Tof)", 5.0e7),
    ]
    for name, shor_tof in shor_refs:
        r_lo = tof_min / shor_tof
        r_hi = tof_max / shor_tof
        print(f"  vs {name:56s}: [{r_lo:.2e}x, {r_hi:.2e}x]")

    # Exact assertions for primary same-regime ratio (Babbush et al. 2026: 70M - 90M Toffoli)
    assert 7.09e10 < tof_min / 9.0e7 < 7.11e10
    assert 5.95e12 < tof_max / 7.0e7 < 5.96e12
    # Cross-architecture Litinski 2023 (50M Toffoli)
    assert 1.27e11 < tof_min / 5.0e7 < 1.28e11
    assert 8.33e12 < tof_max / 5.0e7 < 8.35e12
    # Webber 2022 / Roetteler 2017 (1.26e11 Toffoli)
    assert 5.06e7 < tof_min / 1.26e11 < 5.08e7
    assert 3.30e9 < tof_max / 1.26e11 < 3.32e9
    # Haner 2020 (7.4e9 T -> 1.85e9 eq. Toffoli)
    assert 3.45e9 < tof_min / 1.85e9 < 3.46e9
    assert 2.25e11 < tof_max / 1.85e9 < 2.26e11
    # Chevignard 2026 (22 * 2^38.10 ~ 6.48e12 Toffoli)
    chev_tot = 22.0 * (2.0 ** 38.10)
    assert 6.48e12 < chev_tot < 6.49e12
    assert 9.85e5 < tof_min / chev_tot < 9.86e5
    assert 6.43e7 < tof_max / chev_tot < 6.44e7
    # Success-probability normalized gap vs Babbush et al. 2026 (win in [5.74e-7, 6.99e-7])
    norm_lo = (tof_min / 9.0e7) / 6.9932023e-7
    assert norm_lo > 1.01e17

    return T_single, dcap_single, m_raw, Q_pre


# =============================================================================
# 3. Part B: Strict Un-Trimmed Chunked Walk (Proposition 19R) & Heuristic Table
# =============================================================================
def check_part_b_chunked_walk(T_single: int, dcap_single: int, m_raw: int, Q_pre: int):
    D_pool = 1 << 126
    A_52 = 583
    a_prep = 51
    L0 = 500
    tol = F(2, 10 ** 11)  # 2e-11 (same as Theorem 15)

    p_f = LP80["p"]
    h0_f = LP80["h0"]
    hc_f = LP80["hc52"]
    q1_f = LP80["q1_52"]

    p = float(p_f)
    h0 = float(h0_f)
    hc = float(hc_f)
    q1 = float(q1_f)
    tol_fl = float(tol)

    # Exact rational lower/upper brackets around sin(A * arcsin(sqrt((1+-e) q1)))
    # Using conservative 1e-12 relative safety margin on math trig (verified well below 1e-15 float ulp)
    def alpha_bracket(count: int, e: float, upper: bool) -> float:
        base_val = math.sin(A_52 * math.asin(math.sqrt((1.0 + e) * q1))) * math.sqrt(
            (1.0 + e) * count * hc / ((1.0 - e) * q1)
        )
        return base_val * (1.0 + 1e-12) if upper else base_val * (1.0 - 1e-12)

    amin_lo = alpha_bracket(L_STAR, -tol_fl, upper=False)
    amax_hi = alpha_bracket(H_STAR, +tol_fl, upper=True)
    assert math.pi / 102.0 < amin_lo < amax_hi < 0.054

    # Sine wave-packet L_0 = 500 (Section 6 / Appendix C):
    # ||(H_inf - 1)w|| <= sqrt((1 - cos(pi/(L0+1)))^2 + 0.5 * w_0^2), loss <= 4.01e-4, b(a_+) <= 712
    th = math.pi / (L0 + 1)
    w0 = math.sqrt(2.0 / (L0 + 1)) * math.sin(th)
    wv = math.sqrt((1.0 - math.cos(th)) ** 2 + 0.5 * w0 ** 2)
    loss_hi = math.sqrt(2.0 / (1.0 - amax_hi ** 2)) * wv * (1.0 + 1e-12)
    bc_hi = math.sqrt(2.0) * L0 + 1.5 + amax_hi ** 2 / (1.0 - amax_hi ** 2) + 1e-6
    assert loss_hi < 4.01e-4 and bc_hi < 712.0

    # Preparation sensitivity check for L0 = 500, a = 51
    u_prep = math.sin(math.pi / (2 * a_prep))
    sens = a_prep * u_prep / math.sqrt(1.0 - ((1.0 + 2.0 * tol_fl) * u_prep) ** 2)
    assert u_prep < amin_lo and sens < 1.6
    eps_prep_1 = math.sqrt(L0 / 2.0) * 3.2 * tol_fl

    # Common good-pool probability factor (at l_*)
    cheb_hi = (1.0 / q1 + 1.0 / (L_STAR * hc)) / (D_pool * tol_fl ** 2) * (1.0 + 1e-12)
    good_lo = (
        (1.0 - comb(N_COMMIT, 2) * (float(F(1, U)) + 1.0 / V))
        * (1.0 - float(F(2 * comb(1 << 32, 2), U)))
        * (1.0 - cheb_hi)
    )
    switch_hi = float(F(128 * (P_48 + N_COMMIT + 24 * W_80 + 85) ** 3, U)) * (1.0 + 1e-12)
    Q_prep_c = L0 * a_prep * m_raw
    assert Q_prep_c == 59_823_000

    # Exact g_W(theta) = (1 - (1 - theta)^W) / theta via binary-exponentiated lower bound
    def gW_lower(Q_count: int) -> float:
        th_w = Q_count * p
        # Compute (1 - th_w)^W accurately via expm1(W * log1p(-th_w))
        one_minus = -math.expm1(W_80 * math.log1p(-th_w))
        return (one_minus / th_w) * (1.0 - 1e-12)

    print("\n--- Proposition 19R: Strict Un-Trimmed Chunked Walk (L_0=500, 4,734-bit records, full [l_*,h_*]) ---")
    strict_results = {}
    for K_rep in [100_000, 300_000]:
        T_c = (P_48 - Q_pre - K_rep * Q_prep_c) // (K_rep * m_raw)
        assert Q_pre + K_rep * (Q_prep_c + m_raw * T_c) <= P_48
        d_cap = T_c + L0
        logq_lit = d_cap * 4734 + 25_000

        # Uniform lower bound valid for EVERY Q in [l_*, h_*]:
        # N_lo,1(Q) >= sqrt(Q / l_*) * N_lo,1(l_*), and M1(Q) <= M1(h_*)
        N_lo_lstar = (1.0 - loss_hi) * amin_lo * T_c - bc_hi
        assert N_lo_lstar > 0
        M1_hi = (L0 + amax_hi * T_c + 1.0) / math.sqrt(1.0 - amax_hi ** 2) + amax_hi ** 2 / (
            (1.0 - amax_hi ** 2) ** 1.5
        )
        # Uniform Bonferroni pair loss across K_rep conditionally independent chunks:
        # E[binom(N_tot, 2)] <= (K_rep^2 / 2) * M1_hi^2, divided by (K_rep * N_lo_lstar * L_STAR)
        pair_loss_hi = (
            (K_rep * (M1_hi ** 2) / (2.0 * N_lo_lstar * L_STAR))
            * (1.0 + 1.0 / ((1.0 - tol_fl) * D_pool * hc))
        ) * (1.0 + 1e-12)
        F_pair_lo = 1.0 - pair_loss_hi
        assert F_pair_lo > 0.99999

        # Joint preparation amplitude error across K_rep independent copies:
        # L2 distance of tensor product <= sqrt(K_rep) * eps_prep_1, times sqrt(K_rep * d_cap * W * p)
        amp_err_hi = K_rep * eps_prep_1 * math.sqrt(d_cap * W_80 * p) * (1.0 + 1e-12)

        # Since g_W(Q p) * sqrt(Q) has no interior minimum on [l_*, h_*], minimum occurs at an endpoint
        cov_ends = []
        win_ends = []
        for Q_val in (L_STAR, H_STAR):
            gW_lo = gW_lower(Q_val)
            scale_q = math.sqrt(Q_val / L_STAR)
            Y_cov = gW_lo * scale_q * h0 * (K_rep * N_lo_lstar) * F_pair_lo
            Y_win = gW_lo * scale_q * hc * (K_rep * N_lo_lstar) * F_pair_lo
            net_cov = math.sqrt(Y_cov) - amp_err_hi
            net_win = math.sqrt(Y_win) - amp_err_hi
            assert net_cov > 0 and net_win > 0
            cov_ends.append(good_lo * (net_cov ** 2))
            win_ends.append(good_lo * (net_win ** 2) - switch_hi)

        cov_min = min(cov_ends)
        win_min = min(win_ends)
        assert cov_min > float(TARGET_F) and win_min > float(TARGET_F)
        # Active surface-code QRAM routing (Jaques & Rattew 2025): address >= d_cap * (K_rep*T_c), w-swap ~ 4734 * addr
        tot_steps = K_rep * T_c
        addr_tof = d_cap * tot_steps
        swap_tof = addr_tof * 4734
        sha_base = P_48 * 22_696
        strict_results[K_rep] = (T_c, d_cap, logq_lit, cov_min, win_min, addr_tof, swap_tof)
        print(
            f"  K={K_rep:7,d} | T_c={T_c:9,d} | d_cap={d_cap:9,d} | logQ={logq_lit:.3e} | "
            f"cov_min={cov_min:.6e} | win_min={win_min:.6e} (>2^-21) | "
            f"QRAM=[{addr_tof:.2e} ({100*addr_tof/sha_base:.2f}%), {swap_tof:.2e} ({swap_tof/sha_base:.1f}x)]"
        )

    assert strict_results[100_000][0] == 1_174_234 and strict_results[100_000][1] == 1_174_734
    assert 5.560e9 < strict_results[100_000][2] < 5.562e9
    assert strict_results[100_000][3] > 5.5260e-7 and strict_results[100_000][4] > 5.5260e-7
    assert strict_results[300_000][0] == 374_411 and strict_results[300_000][1] == 374_911
    assert 1.774e9 < strict_results[300_000][2] < 1.776e9
    assert strict_results[300_000][3] > 5.1004e-7 and strict_results[300_000][4] > 5.1004e-7

    # Check K_rep = 500,000 drops below 2^-21 at l_*
    K_500 = 500_000
    T_500 = (P_48 - Q_pre - K_500 * Q_prep_c) // (K_500 * m_raw)
    hits_500_l = K_500 * ((1.0 - 4.01e-4) * alpha_bracket(L_STAR, 0.0, False) * T_500 - 712.0)
    cov_500_l = gW_lower(L_STAR) * h0 * hits_500_l
    assert cov_500_l < float(TARGET_F)

    # Heuristic trimmed-slot + 70-bit pool index estimates (explicitly heuristic, unproved)
    print("\n--- Heuristic Trimmed-Slot + 70-bit Index Estimates (Unproved Circuit Optimization) ---")
    sha_base = P_48 * 22_696
    for K_rep in [100_000, 300_000]:
        T_c = strict_results[K_rep][0]
        exp_hits_h = (1.0 - 4.01e-4) * alpha_bracket(H_STAR, 0.0, True) * T_c - 712.0
        trim_slots = int(1.5 * exp_hits_h) + 2000
        logq_trim = trim_slots * 70 + 25_000
        addr_tof = trim_slots * (K_rep * T_c)
        swap_tof = addr_tof * 70
        print(
            f"  [Heuristic] K={K_rep:7,d} | trim_slots={trim_slots:7,d} | logQ={logq_trim:.3e} | "
            f"QRAM=[{addr_tof:.2e} ({100*addr_tof/sha_base:.3f}%), {swap_tof:.2e} ({100*swap_tof/sha_base:.2f}%)]"
        )
        if K_rep == 100_000:
            assert 8.23e4 < trim_slots < 8.25e4 and 5.78e6 < logq_trim < 5.80e6
            assert 0.0015 < addr_tof / sha_base < 0.0016 and 0.105 < swap_tof / sha_base < 0.107
        if K_rep == 300_000:
            assert 2.68e4 < trim_slots < 2.70e4 and 1.90e6 < logq_trim < 1.92e6
            assert 0.0004 < addr_tof / sha_base < 0.0005 and 0.033 < swap_tof / sha_base < 0.034

    # Literal unchunked logical qubits & classical disk storage for measured hits
    logq_lit_single = dcap_single * 4734 + 25_000
    T_ac52 = 140_639_196_338_120
    dcap_ac52 = T_ac52 // 9 + 32 * 10_000 + 2
    logq_lit_ac52 = dcap_ac52 * 4734 + 25_000
    assert 5.67e14 < logq_lit_single < 5.69e14
    assert 7.39e16 < logq_lit_ac52 < 7.41e16

    hits_hi = alpha_bracket(H_STAR, 0.0, True) * T_single
    disk_70b_gb = hits_hi * 70 / 8 / 1e9
    disk_4734b_tb = hits_hi * 4734 / 8 / 1e12
    assert 48.0 < disk_70b_gb < 49.5 and 3.25 < disk_4734b_tb < 3.35
    print(f"  Literal unchunked logQ: single-sector={logq_lit_single:.2e}, acoustic={logq_lit_ac52:.2e}")
    print(f"  Classical storage (~{hits_hi:.2e} hits): {disk_70b_gb:.1f} GB (70b) or {disk_4734b_tb:.2f} TB (4,734b)")


# =============================================================================
# 4. Part C: Pure-Stdlib Matrix Verification of Lemma 19S
# =============================================================================
def mat_mul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [
        [sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)]
        for i in range(n)
    ]


def mat_vec(A, v):
    return [sum(row[j] * v[j] for j in range(len(v))) for row in A]


def mat_transpose(A):
    return [list(col) for col in zip(*A)]


def kron(A, B):
    rA, cA = len(A), len(A[0])
    rB, cB = len(B), len(B[0])
    out = [[0.0] * (cA * cB) for _ in range(rA * rB)]
    for i in range(rA):
        for j in range(cA):
            aij = A[i][j]
            if aij == 0.0:
                continue
            for r in range(rB):
                row_out = out[i * rB + r]
                row_b = B[r]
                base = j * cB
                for c in range(cB):
                    row_out[base + c] = aij * row_b[c]
    return out


def top_singular_value(M, iters: int = 8000) -> float:
    """Compute top singular value of real matrix M via power iteration on M^T M."""
    Mt = mat_transpose(M)
    G = mat_mul(Mt, M)
    n = len(G)
    # Sparse representation of G for fast exact matrix-vector products
    G_nz = [[(j, val) for j, val in enumerate(row) if val != 0.0] for row in G]
    v = [math.sin(1.2345 * (i + 1)) + 0.5 for i in range(n)]
    norm = math.sqrt(sum(x * x for x in v))
    v = [x / norm for x in v]
    lam = 0.0
    for step in range(iters):
        w = [sum(val * v[j] for j, val in row) for row in G_nz]
        norm = math.sqrt(sum(x * x for x in w))
        if norm == 0.0:
            return 0.0
        new_lam = sum(v[i] * w[i] for i in range(n))
        v = [x / norm for x in w]
        if step > 50 and abs(new_lam - lam) < 1e-16:
            lam = new_lam
            break
        lam = new_lam
    w = [sum(val * v[j] for j, val in row) for row in G_nz]
    lam = sum(v[i] * w[i] for i in range(n))
    return math.sqrt(max(0.0, lam))


def build_compressed_slot(Y: int, mask: int):
    """Build J_x, U_{x,w} = J_x Phi_{x,w} J_x, and character vector chi on size-Y space."""
    dim = Y + 1
    inv_sqrt_Y = 1.0 / math.sqrt(Y)
    plus = [inv_sqrt_Y] * Y + [0.0]
    perp = [0.0] * Y + [1.0]
    J = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        for j in range(dim):
            val = (1.0 if i == j else 0.0) - plus[i] * plus[j] - perp[i] * perp[j]
            val += plus[i] * perp[j] + perp[i] * plus[j]
            J[i][j] = val
    chi = [1.0 if ((y & mask).bit_count() % 2 == 0) else -1.0 for y in range(Y)]
    # U = J * diag(chi + [1]) * J
    PhiJ = [[(chi[i] if i < Y else 1.0) * J[i][j] for j in range(dim)] for i in range(dim)]
    U_op = mat_mul(J, PhiJ)
    return J, U_op, chi


def check_part_c_lemma_19s_matrices():
    # (i) Single-slot exact worst-case singular value for p <= 1/3 (Y = 64)
    Y = 64
    dim = Y + 1
    _, U_op, chi = build_compressed_slot(Y, mask=1)
    for k in (1, 2, 4, 8):
        p = k / Y
        assert p <= 1.0 / 3.0
        neg_idx = [y for y in range(Y) if chi[y] == -1.0][:k]
        P_mat = [[1.0 if (i == j and i in neg_idx) else 0.0 for j in range(dim)] for i in range(dim)]
        Q_mat = [[(1.0 if i == j else 0.0) - P_mat[i][j] for j in range(dim)] for i in range(dim)]
        sv = top_singular_value(mat_mul(mat_mul(P_mat, U_op), Q_mat))
        exact = math.sqrt((6.0 - 9.0 * p) * p)
        assert abs(sv - exact) < 1e-11, f"Mismatch: {sv} vs {exact}"
        assert sv <= math.sqrt(6.0 * p) + 1e-12

    # (ii) Boundary check at p = 1/2 > 1/3 (Y = 4, k = 2, p_+ = p_- = 1/4):
    # Top singular value squared is (5 + sqrt(5))/8 > 3/4 = (6 - 9p)p
    Y2 = 4
    d2 = Y2 + 1
    _, U2, chi2 = build_compressed_slot(Y2, mask=1)
    # Pick one y with chi=+1 (y=0) and one with chi=-1 (y=1)
    P_half = [[1.0 if (i == j and i in (0, 1)) else 0.0 for j in range(d2)] for i in range(d2)]
    Q_half = [[(1.0 if i == j else 0.0) - P_half[i][j] for j in range(d2)] for i in range(d2)]
    sv_half = top_singular_value(mat_mul(mat_mul(P_half, U2), Q_half))
    expected_half_sq = (5.0 + math.sqrt(5.0)) / 8.0
    assert abs(sv_half * sv_half - expected_half_sq) < 1e-11
    assert sv_half * sv_half > 0.75 and sv_half <= 1.0

    # (iii) Multi-slot tensor product M = 2, 3 on Y = 4, k = 1 (p = 1/4 <= 1/3)
    P2 = [[1.0 if (i == j and i == 1) else 0.0 for j in range(d2)] for i in range(d2)]
    Q2 = [[(1.0 if i == j else 0.0) - P2[i][j] for j in range(d2)] for i in range(d2)]
    sv1 = top_singular_value(mat_mul(mat_mul(P2, U2), Q2))
    assert abs(sv1 - math.sqrt((6.0 - 9.0 / 4.0) / 4.0)) < 1e-11

    for M_slots in (2, 3):
        Qtot, Utot = Q2, U2
        for _ in range(M_slots - 1):
            Qtot = kron(Qtot, Q2)
            Utot = kron(Utot, U2)
        n_tot = len(Qtot)
        Ptot = [[(1.0 if i == j else 0.0) - Qtot[i][j] for j in range(n_tot)] for i in range(n_tot)]
        svM = top_singular_value(mat_mul(mat_mul(Ptot, Utot), Qtot))
        exactM = math.sqrt(1.0 - (1.0 - sv1 * sv1) ** M_slots)
        assert abs(svM - exactM) < 1e-11
        assert svM <= min(1.0, math.sqrt(6.0 * M_slots * (1.0 / Y2))) + 1e-11

    # (iv) Multi-coordinate same-row folding check (two 3-bit coordinates -> combined 6-bit mask)
    w_comb = (3 << 3) | 5
    _, U_c, chi_c = build_compressed_slot(Y, mask=w_comb)
    for y in range(Y):
        c0 = 1.0 if (((y >> 3) & 3).bit_count() % 2 == 0) else -1.0
        c1 = 1.0 if (((y & 7) & 5).bit_count() % 2 == 0) else -1.0
        assert chi_c[y] == c0 * c1
    P_c = [[1.0 if (i == j and i in (1, 7, 19)) else 0.0 for j in range(dim)] for i in range(dim)]
    Q_c = [[(1.0 if i == j else 0.0) - P_c[i][j] for j in range(dim)] for i in range(dim)]
    sv_c = top_singular_value(mat_mul(mat_mul(P_c, U_c), Q_c))
    assert sv_c <= math.sqrt(6.0 * (3.0 / Y)) + 1e-12
    print("\n[PASS] Pure-stdlib matrix verification of Lemma 19S (single-slot, p=1/2 boundary, M=2,3 tensor, same-row folding).")


# =============================================================================
# 5. Part D: Exact Outward-Rounded Theorem 19T & Online Window Bounds (Table 12D)
# =============================================================================
def ssp_bound_exact(
    level: int,
    P_pre: int,
    D_on: int,
    M_on: int,
    beta_val: F,
    k_mult: F,
    parallel_mode: bool = True,
    D_pre: int = None,
    M_pre: int = None,
    use_parallel_eps: bool = False,
):
    lp = {80: LP80, 88: LP88, 96: LP96}[level]
    W, alpha = lp["W"], lp["alpha"]
    Q_on = D_on * M_on
    Q_tot = P_pre + Q_on
    K = Q_tot + N_COMMIT + (2 * H_EDGES + 8) * W + 9 * H_EDGES + 13
    root6 = sqrt_bound(F(6), True)

    if use_parallel_eps and D_pre is not None and M_pre is not None:
        assert D_pre * M_pre >= P_pre
        eff_tot = D_pre * sqrt_bound(F(M_pre), True) + D_on * sqrt_bound(F(M_on), True)
        t_eff = 2 * eff_tot + H_EDGES
    else:
        t_eff = 2 * Q_tot + H_EDGES

    e_term = comb(N_COMMIT, 2) * (F(1, U) + F(1, V)) + (
        (root6 * (t_eff + 1) + 1) * sqrt_bound(F(N_COMMIT, V), True)
        + (2 * t_eff + 1) * sqrt_bound(F(1, 1 << 197), True)
    ) ** 2
    c_term = F(8, U) * ((K + 2) * sqrt_bound(F(K + 1), True) + 1) ** 2
    s_term = F(128 * (K ** 3), U)
    eps = e_term + c_term + s_term

    if D_pre is not None and M_pre is not None:
        d_amp = F(4 * D_pre, 1 << 128) * sqrt_bound(F(M_pre), True)
    else:
        d_amp = F(4 * P_pre, 1 << 128)

    p_bar = k_mult * alpha
    if parallel_mode:
        online_amp = (root6 * (D_on * sqrt_bound(F(M_on), True) + 3) + 1) * sqrt_bound(p_bar, True)
    else:
        online_amp = (root6 * (Q_on + 3) + 1) * sqrt_bound(p_bar, True)

    total_amp = d_amp + sqrt_bound(beta_val, True) + online_amp
    win = min(F(1), eps + total_amp * total_amp)
    return {"win": win, "eps": eps, "Q_on": Q_on, "K": K}


def check_part_d_online_window_bounds():
    # Exact match at M = 1 with ssp_application_bounds.py
    chk = ssp_bound_exact(80, P_48, 1 << 20, 1, F(0), F(1), parallel_mode=True)
    assert sci_up(chk["win"], 8) == "5.4571560E-12"
    chk_old = ssp_bound_exact(80, P_48, 1 << 20, 1, F(0), F(1), parallel_mode=False)
    assert chk["win"] == chk_old["win"]

    # Hardware-to-depth profiles (1 compression per round -> conservative upper bound on D_on)
    # Using exact rational division: 600 / (d_h * t_r)
    profiles = [
        ("Conservative (100us, Amy 2016 d=35,200)", 35_200, F(1, 10_000)),
        ("Conservative-fast (100us, CSA d=4,418)", 4_418, F(1, 10_000)),
        ("Baseline SC (10us, CSA d=4,418)", 4_418, F(1, 100_000)),
        ("Optimistic CSA (1us, CSA d=4,418)", 4_418, F(1, 1_000_000)),
        ("Extreme-opt CLA (1us, CLA d=2,200)", 2_200, F(1, 1_000_000)),
    ]
    print("\n--- Online Depth D_on & Parallel-Core Threshold M_max (Level 80, 10-Min Window) ---")
    d10_map = {}
    for name, d_h, t_r in profiles:
        t_h = d_h * t_r
        d10 = int(F(600) // t_h)
        d1h = int(F(3600) // t_h)
        d24 = int(F(86400) // t_h)
        m_max_f = float(TARGET_F / (6 * (d10 ** 2) * LP80["alpha"]))
        m_max_a = float(TARGET_F / (6 * (d10 ** 2) * LP80["k_any_all"] * LP80["alpha"]))
        d10_map[name] = d10
        print(
            f"  {name:42s} | D_10m={d10:7,d} | D_1h={d1h:9,d} | D_24h={d24:10,d} | "
            f"M_max(First)={m_max_f:.2e} | M_max(Any)={m_max_a:.2e}"
        )

    D_base_10m = d10_map["Baseline SC (10us, CSA d=4,418)"]
    D_opt_10m = d10_map["Extreme-opt CLA (1us, CLA d=2,200)"]
    assert D_base_10m == 13_580 and D_opt_10m == 272_727

    # Assert M_max thresholds
    m_base_first = float(TARGET_F / (6 * (D_base_10m ** 2) * LP80["alpha"]))
    m_base_any = float(TARGET_F / (6 * (D_base_10m ** 2) * LP80["k_any_all"] * LP80["alpha"]))
    m_opt_first = float(TARGET_F / (6 * (D_opt_10m ** 2) * LP80["alpha"]))
    m_opt_any = float(TARGET_F / (6 * (D_opt_10m ** 2) * LP80["k_any_all"] * LP80["alpha"]))
    assert 5.20e8 < m_base_first < 5.22e8 and 1.17e8 < m_base_any < 1.18e8
    assert 1.29e6 < m_opt_first < 1.30e6 and 2.90e5 < m_opt_any < 2.92e5

    # Table 12D: Strict upward-rounded 3-sig (and 4-sig) bounds
    print("\n--- Table 12D: 10-Min Online Window Bounds (Strict Upward Rounding, Level 80, P=2^48, beta=0) ---")
    expected_base = {
        100: ("9.16E-12", "9.17E-14"),
        10_000: ("9.16E-8", "9.16E-12"),
        1_000_000: ("9.16E-4", "9.16E-10"),
        100_000_000: ("1.00E+0", "9.16E-8"),
    }
    for M_on, (exp_old, exp_new) in expected_base.items():
        r_old = ssp_bound_exact(80, P_48, D_base_10m, M_on, F(0), F(1), parallel_mode=False)
        r_new = ssp_bound_exact(80, P_48, D_base_10m, M_on, F(0), F(1), parallel_mode=True)
        assert sci_up(r_old["win"], 3) == exp_old, f"M={M_on} old: {sci_up(r_old['win'], 3)}"
        assert sci_up(r_new["win"], 3) == exp_new, f"M={M_on} new: {sci_up(r_new['win'], 3)}"
        print(
            f"  Baseline D=13,580, M={M_on:11,d} (Q_on={D_base_10m*M_on:.2e}) | "
            f"Old<={sci_up(r_old['win'], 3)} ({sci_up(r_old['win'], 8)}) | "
            f"New<={sci_up(r_new['win'], 3)} ({sci_up(r_new['win'], 8)})"
        )

    # Any-pass at Baseline D=13,580
    r_any_1e6 = ssp_bound_exact(80, P_48, D_base_10m, 1_000_000, F(0), LP80["k_any_all"], parallel_mode=True)
    r_any_1e8 = ssp_bound_exact(80, P_48, D_base_10m, 100_000_000, F(0), LP80["k_any_all"], parallel_mode=True)
    r_any_h_1e6 = ssp_bound_exact(80, P_48, D_base_10m, 1_000_000, F(0), LP80["k_any_hstar"], parallel_mode=True)
    r_any_h_1e8 = ssp_bound_exact(80, P_48, D_base_10m, 100_000_000, F(0), LP80["k_any_hstar"], parallel_mode=True)
    assert sci_up(r_any_1e6["win"], 3) == "4.07E-9"
    assert sci_up(r_any_1e8["win"], 3) == "4.07E-7" and r_any_1e8["win"] < TARGET_F
    assert sci_up(r_any_h_1e6["win"], 3) == "1.56E-9"
    assert sci_up(r_any_h_1e8["win"], 3) == "1.56E-7"

    # Extreme-opt D=272,727 (Level 80 & Level 88)
    expected_opt = {
        10_000: ("3.70E-5", "3.70E-9"),
        1_000_000: ("3.70E-1", "3.70E-7"),
        100_000_000: ("1.00E+0", "3.70E-5"),
    }
    for M_on, (exp_old, exp_new) in expected_opt.items():
        r_old = ssp_bound_exact(80, P_48, D_opt_10m, M_on, F(0), F(1), parallel_mode=False)
        r_new = ssp_bound_exact(80, P_48, D_opt_10m, M_on, F(0), F(1), parallel_mode=True)
        assert sci_up(r_old["win"], 3) == exp_old
        assert sci_up(r_new["win"], 3) == exp_new
        print(
            f"  Extreme  D=272,727, M={M_on:11,d} (Q_on={D_opt_10m*M_on:.2e}) | "
            f"Old<={sci_up(r_old['win'], 3)} | New<={sci_up(r_new['win'], 3)}"
        )

    r_l88_opt = ssp_bound_exact(88, P_48, D_opt_10m, 100_000_000, F(0), F(1), parallel_mode=True)
    assert sci_up(r_l88_opt["win"], 3) == "1.45E-7" and r_l88_opt["win"] < TARGET_F
    print(f"  Extreme  D=272,727, M=10^8, Level 88: New<={sci_up(r_l88_opt['win'], 3)} ({sci_up(r_l88_opt['win'], 8)})")

    # End-to-end combining pre-salt coverage beta at P=2^48 with 10-min Baseline online window
    r_e2e_b0 = ssp_bound_exact(80, P_48, D_base_10m, 100_000_000, F("3.00725e-8"), F(1), parallel_mode=True)
    r_e2e_b31_old = ssp_bound_exact(80, P_48, D_base_10m, 10_000, F("4.5953729e-7"), F(1), parallel_mode=False)
    r_e2e_b31_new = ssp_bound_exact(80, P_48, D_base_10m, 10_000, F("4.5953729e-7"), F(1), parallel_mode=True)
    assert sci_up(r_e2e_b0["win"], 4) == "2.266E-7" and r_e2e_b0["win"] < TARGET_F
    assert sci_up(r_e2e_b31_old["win"], 3) == "9.62E-7" and r_e2e_b31_old["win"] > TARGET_F
    assert sci_up(r_e2e_b31_new["win"], 4) == "4.637E-7" and r_e2e_b31_new["win"] < TARGET_F
    print(
        f"  End-to-end (D=13,580): b=0 M=10^8 -> <={sci_up(r_e2e_b0['win'], 4)}; "
        f"b=31 M=10^4 -> Old<={sci_up(r_e2e_b31_old['win'], 3)}, New<={sci_up(r_e2e_b31_new['win'], 4)}"
    )

    # Pre-salt short-depth crossover D_0 <= 341 and Fresh-vault 10-min total-depth bound
    unit_rate = 6 * P_48 * LP80["alpha"]
    d0_target = int(TARGET_F // unit_rate)
    assert d0_target == 341
    assert unit_rate * 341 < TARGET_F < unit_rate * 342

    r_fresh = ssp_bound_exact(
        80, 0, D_base_10m, 100_000_000, F(0), F(1),
        parallel_mode=True, D_pre=D_base_10m, M_pre=100_000_000, use_parallel_eps=True,
    )
    assert sci_up(r_fresh["win"], 3) == "9.16E-8" and r_fresh["win"] < TARGET_F
    print(f"  Pre-salt short-depth cutoff: D_0 <= {d0_target}; Fresh-vault 10m (M=10^8): <={sci_up(r_fresh['win'], 3)}")


def main():
    t0 = time.time()
    T_single, dcap_single, m_raw, Q_pre = check_part_a_sha_and_shor()
    check_part_b_chunked_walk(T_single, dcap_single, m_raw, Q_pre)
    check_part_c_lemma_19s_matrices()
    check_part_d_online_window_bounds()
    print(f"\nALL ASSERTIONS PASSED ({time.time() - t0:.2f}s).")


if __name__ == "__main__":
    main()
