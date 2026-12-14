#!/usr/bin/env python3
"""Exact-arithmetic verifier for the level-80 coherent half-line quantum walk
(raw SHA-256 coverage and zero-online-query outsourced win) and for the exact
stationary point defining C_* = sup_{v>0} sin^2(v)/v.

Part 1 uses Python 3.10+ standard library exact rational arithmetic (Fraction
and isqrt) with outward rounding throughout. Part 2 runs finite-dimensional
unitary cross-checks if NumPy is installed.
"""

from fractions import Fraction as F
from math import asin, comb, isqrt, pi, prod, sin, sqrt


GRID = 10**36


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def isqrt_bounds(x: F, grid: int = GRID) -> tuple[F, F]:
    """Rigorous rational lower and upper bounds on sqrt(x) for x >= 0."""
    assert x >= 0
    num = x.numerator * (grid * grid)
    den = x.denominator
    r = isqrt(num // den)
    assert r * r * den <= num < (r + 1) * (r + 1) * den
    lo = F(r, grid)
    hi = F(r + (r * r * den != num), grid)
    return lo, hi


def sin_bounds(x: F) -> tuple[F, F]:
    """Alternating Taylor bounds for sin(x), valid for 0 <= x <= 2."""
    assert 0 <= x <= 2
    x2 = x * x
    # Alternating series: odd number of negative-ending terms gives lower bound
    s = F(0)
    term = x
    for k in range(12):  # k=0..11 -> ends at -x^23/23! (lower bound)
        s += term
        term = -term * x2 / ((2 * k + 2) * (2 * k + 3))
    lo = s
    hi = s + term  # +x^25/25! (upper bound)
    return lo, hi


def cos_bounds(x: F) -> tuple[F, F]:
    """Alternating Taylor bounds for cos(x), valid for 0 <= x <= 2."""
    assert 0 <= x <= 2
    x2 = x * x
    c = F(0)
    term = F(1)
    for k in range(12):  # k=0..11 -> ends at -x^22/22! (lower bound)
        c += term
        term = -term * x2 / ((2 * k + 1) * (2 * k + 2))
    lo = c
    hi = c + term  # +x^24/24! (upper bound)
    return lo, hi


def asin_bounds(x: F) -> tuple[F, F]:
    """Exact rational bounds for arcsin(x), valid for 0 <= x < 1."""
    assert 0 <= x < 1
    lo = x + x**3 / 6
    hi = x + x**3 / (6 * (1 - x * x))
    return lo, hi


def pow_one_minus_upper(theta: F, exp_n: int, grid: int = GRID) -> F:
    """Rigorous rational upper bound on (1 - theta)^exp_n for 0 < theta < 1."""
    assert 0 < theta < 1 and exp_n >= 0
    one_minus = 1 - theta
    b = ceil_div(grid * one_minus.numerator, one_minus.denominator)
    res = grid
    n = exp_n
    while n > 0:
        if n & 1:
            res = (res * b + grid - 1) // grid
        b = (b * b + grid - 1) // grid
        n >>= 1
    return F(res, grid)


def directed(x: F, up: bool, digits: int = 8) -> str:
    """Scientific notation rounded outward at the requested number of significant digits."""
    assert x > 0
    e = 0
    val = x
    while val < 1:
        val *= 10
        e -= 1
    while val >= 10:
        val /= 10
        e += 1
    scaled = val * 10 ** (digits - 1)
    n = ceil_div(scaled.numerator, scaled.denominator) if up else int(scaled)
    if n == 10**digits:
        n //= 10
        e += 1
    s = str(n)
    out = f"{s[0]}.{s[1:]}e{e:+d}"
    assert F(out) >= x if up else F(out) <= x
    return out


def certify_c_star() -> tuple[F, F, F, F]:
    """Certify the unique stationary point tan(v) = 2v on (0, pi/2) and C_* = sin^2(v)/v."""
    # Check 3/2 < pi/2 via cos(3/2) > 0, and pi/2 < 1.5708 via cos(1.5708) < 0
    assert cos_bounds(F(3, 2))[0] > 0
    assert cos_bounds(F(15708, 10000))[1] < 0

    # Bisect h(v) = 2*v*cos(v) - sin(v) on [1, 3/2] to width < 10^-18
    # Note h > 0 on (0, v_*) and h < 0 on (v_*, pi/2).
    lo, hi = F(1), F(3, 2)
    for _ in range(62):
        mid = (lo + hi) / 2
        h_lo = 2 * mid * cos_bounds(mid)[0] - sin_bounds(mid)[1]
        h_hi = 2 * mid * cos_bounds(mid)[1] - sin_bounds(mid)[0]
        if h_lo > 0:
            lo = mid
        elif h_hi < 0:
            hi = mid
        else:
            break
    assert 2 * lo * cos_bounds(lo)[0] - sin_bounds(lo)[1] > 0
    assert 2 * hi * cos_bounds(hi)[1] - sin_bounds(hi)[0] < 0
    assert F("1.1655611852072") < lo < hi < F("1.1655611852073")

    # Since tan(v_*) = 2*v_* and v_* in (1/2, pi/2), C_* = sin^2(v_*)/v_* = 4*v_*/(1 + 4*v_*^2),
    # which is strictly decreasing in v_* for v_* > 1/2.
    c_lo = (4 * hi) / (1 + 4 * hi * hi)
    c_hi = (4 * lo) / (1 + 4 * lo * lo)
    assert F("0.7246113537767") < c_lo < c_hi < F("0.7246113537768")
    # Also verify 2/pi < C_* (using pi/2 > 3/2 -> 2/pi < 2/3 < c_lo)
    assert F(2, 3) < c_lo
    return lo, hi, c_lo, c_hi


def run_exact_rational_certification() -> None:
    print("=== PART 1: EXACT RATIONAL CERTIFICATION ===")

    v_lo, v_hi, c_lo, c_hi = certify_c_star()
    print(f"Stationary point v_* in [{directed(v_lo, False, 15)}, {directed(v_hi, True, 15)}]")
    print(f"Exact C_* = sin^2(v_*)/v_* in [{directed(c_lo, False, 15)}, {directed(c_hi, True, 15)}]")

    # Level-80 parameters (matching Section 2 of main.tex)
    U = 2**256
    V_short = 2**160
    d_gap = 432420386565659656852420866394968145599
    q = U - d_gap
    rho = 2**204
    N_roots = 113
    W_win = 2**28
    P_budget = 2**48
    D_pool = 2**126
    threshold = F(1, 2**21)

    assert D_pool < (2**31 - 3) * (2**96)

    D_wires = [56] + [59] * 7
    omegas = []
    for D_i in D_wires:
        v = D_i - 28
        l_i = 2 ** (8 * v - 1) - 1
        ell_minus_i = 2 ** (8 * v - 9)
        omegas.append(l_i - ell_minus_i + 1)

    A_0 = prod(4 * w for w in omegas)
    p_upper = F(A_0 * (q + 511 * d_gap), U**9)
    h_0 = F(A_0 * (q - 16), U**9)
    h_c_prime = F((q - 16 * rho - 9 * d_gap) * prod(4 * (w - 2 * rho) for w in omegas), U**9)
    q_1 = F(4 * N_roots * q * (omegas[0] - 2 * rho), U**2)

    # Check tightened Proposition 7 ceiling with exact C_*
    c_geom = F("0.638174")
    assert asin_bounds(isqrt_bounds(q_1)[1])[1] < isqrt_bounds(q_1)[0] * (1 + F(1, 10**7))
    assert q_1 + F(1, 2**90) < F(1, 10**7)
    prop7_ceil = c_hi * (1 + F(1, 10**7)) * P_budget * p_upper * c_geom * isqrt_bounds(F(W_win))[1] / 4
    assert prop7_ceil < F("4.2742e-7") < threshold
    print(f"Tightened Proposition 7 ceiling <= {directed(prop7_ceil, True, 8)} (< 4.2742e-7 < 2^-21)")

    # Certified count interval from Theorems 2 and 6
    L_star = 4_201_714_543_446_696
    V_max = 880_885 * 10_926 * 10_611 * 103
    assert V_max == 10_518_987_769_612_830

    delta_0 = comb(N_roots, 2) * (F(1, U) + F(1, V_short))
    L_pre = 2**32
    Q_pre = 2 + 4 * L_pre
    delta_pre = F(2 * comb(L_pre, 2), U)
    K_switch = P_budget + N_roots + 24 * W_win + 85
    err_switch = F(128 * K_switch**3, U)
    comp_factor = (1 - F(1, U**9)) ** 2

    # Inner amplification parameters
    A_in = 583
    m_step = 4 * A_in + 14
    assert m_step == 2346
    # Verify A_in = 583 maximizes sin(A * arcsin(sqrt(q_1))) / (4A + 14) over odd A < 2000
    q1_flt = float(q_1)
    assert max(range(1, 2000, 2), key=lambda a: sin(a * asin(sqrt(q1_flt))) / (4 * a + 14)) == A_in

    # Wavepacket preparation and walk budget
    L_0 = 500
    a_prep = 51  # 2 * 25 + 1 calls to U_{1,eta} / U_{1,eta}^dag
    Q_prep_exact = (L_0 - 1) * a_prep * m_step
    Q_prep_cap = L_0 * a_prep * m_step
    assert Q_prep_exact == 59_703_354
    assert Q_prep_cap == 59_823_000
    T_steps = (P_budget - Q_pre - Q_prep_cap) // m_step
    assert T_steps == 119_973_459_939
    assert Q_pre + Q_prep_exact + m_step * T_steps <= P_budget
    d_cap = T_steps + L_0
    assert d_cap == 119_973_460_439

    print(f"Parameters: A={A_in}, m={m_step}, L_0={L_0}, Q_prep={Q_prep_exact:,d} <= {Q_prep_cap:,d}")
    print(f"Walk steps: T={T_steps:,d}, capacity d={d_cap:,d}, total queries <= {P_budget:,d}")

    delta_tol = F(1, 10**9)

    def alpha_bounds(K_0: int, tol: F) -> tuple[F, F]:
        x1_lo = isqrt_bounds((1 - tol) * q_1)[0]
        x1_hi = isqrt_bounds((1 + tol) * q_1)[1]
        ang_lo = A_in * asin_bounds(x1_lo)[0]
        ang_hi = A_in * asin_bounds(x1_hi)[1]
        assert 0 < ang_lo <= ang_hi < F(3, 2)
        s_lo = sin_bounds(ang_lo)[0]
        s_hi = sin_bounds(ang_hi)[1]
        rat_lo = isqrt_bounds((1 - tol) * K_0 * h_c_prime / ((1 + tol) * q_1))[0]
        rat_hi = isqrt_bounds((1 + tol) * K_0 * h_c_prime / ((1 - tol) * q_1))[1]
        return s_lo * rat_lo, s_hi * rat_hi

    def gW_lower(K_hi: int) -> F:
        th = K_hi * p_upper
        return (1 - pow_one_minus_upper(th, W_win)) / th

    def eta_cheb(K_0: int, tol: F) -> F:
        return (F(1, 1) / q_1 + F(1, 1) / (K_0 * h_c_prime)) / (D_pool * tol * tol)

    # Verify global amplitude, fine-tuning, and drift inequalities across [L_*, |V|]
    alpha_min_lo = alpha_bounds(L_star, F(0))[0]
    alpha_max_hi = alpha_bounds(V_max, delta_tol)[1]
    assert alpha_max_hi < F(54, 1000)

    pi_hi = F(22, 7)
    assert cos_bounds(pi_hi / 2)[1] < 0  # certifies pi < 22/7
    assert a_prep * alpha_min_lo > pi_hi / 2  # certifies sin(pi/102) < pi/102 < alpha_0(K_0)

    # Certify preparation sensitivity constant <= 16/10:
    # u_max <= sin(pi/102) * (1 + 2*delta) < (pi_hi / 102) * (1 + 2*delta)
    u_max_hi = (pi_hi / (2 * a_prep)) * (1 + 2 * delta_tol)
    inv_sqrt_hi = F(1, 1) / isqrt_bounds(1 - u_max_hi * u_max_hi)[0]
    assert a_prep * (pi_hi / (2 * a_prep)) * inv_sqrt_hi < F(16, 10)
    # Certify |(alpha - alpha_0)/alpha_0| <= delta / (1 - delta) < 2*delta
    assert delta_tol / (1 - delta_tol) < 2 * delta_tol

    # Certify ballistic drift constants: drift_err = 401e-6 and additive constant 712
    theta_e_hi = pi_hi / (L_0 + 1)
    env_var_hi = theta_e_hi**4 / 4 + theta_e_hi**2 / (L_0 + 1)
    drift_err = F(401, 10**6)
    alpha_cap = F(54, 1000)
    assert 2 * env_var_hi < drift_err * drift_err * (1 - alpha_cap * alpha_cap)
    # Additive constant: sqrt(2)*L_0 + 1 + 1/2 + alpha_cap^2 / (1 - alpha_cap^2) < 712
    add_const_hi = isqrt_bounds(F(2))[1] * L_0 + F(3, 2) + alpha_cap**2 / (1 - alpha_cap**2)
    assert add_const_hi < 712

    # Matching-operator norm bound ||M_match|| <= d_cap * W_win * p_upper
    M_op_sqrt_hi = isqrt_bounds(d_cap * W_win * p_upper)[1]

    # Uniform preparation norm error bound across [L_*, |V|]
    gamma_unif = F(16, 10) * (2 * delta_tol)
    # Certify beta = sqrt(1 - gamma^2) >= 1 - 2/L_0 so (L_0 - 1)/(1 + beta) <= L_0 / 2
    assert isqrt_bounds(1 - gamma_unif * gamma_unif)[0] >= 1 - F(2, L_0)
    norm_err_unif = isqrt_bounds(F(L_0, 2) * gamma_unif * gamma_unif)[1]

    # ---- Unpartitioned bound (S = S_valid, reduced to endpoints by unimodality of g_W(Qp)*sqrt(Q)) ----
    x1_lo = isqrt_bounds((1 - delta_tol) * q_1)[0]
    s_lo = sin_bounds(A_in * asin_bounds(x1_lo)[0])[0]
    c_amp_lo = s_lo * isqrt_bounds((1 - delta_tol) * h_c_prime / ((1 + delta_tol) * q_1))[0]
    coeff_sqrtQ = (1 - drift_err) * T_steps * c_amp_lo - F(712, 1) / isqrt_bounds(F(L_star))[0]
    marks_L = (1 - delta_tol) * D_pool * L_star * h_c_prime
    pair_L = 1 - F(d_cap - 1, 2) * (F(1, L_star) + F(1, 1) / marks_L)
    good_L = (1 - delta_0) * (1 - delta_pre) * (1 - eta_cheb(L_star, delta_tol))

    ep_h0 = []
    ep_hc = []
    for Q_ep in (L_star, V_max):
        g_lo = gW_lower(Q_ep)
        sqQ_lo = isqrt_bounds(F(Q_ep))[0]
        raw_h0 = g_lo * h_0 * coeff_sqrtQ * sqQ_lo * pair_L
        raw_hc = g_lo * h_c_prime * coeff_sqrtQ * sqQ_lo * pair_L
        after_h0 = (isqrt_bounds(raw_h0)[0] - norm_err_unif * M_op_sqrt_hi) ** 2
        after_hc = (isqrt_bounds(raw_hc)[0] - norm_err_unif * M_op_sqrt_hi) ** 2
        ep_h0.append(good_L * after_h0)
        ep_hc.append(good_L * after_hc)

    unpart_beta = min(ep_h0) * comp_factor
    unpart_dev_win = min(ep_h0) - err_switch
    unpart_win = min(ep_hc) - err_switch

    assert unpart_beta >= F("5.45280e-7") > threshold
    assert unpart_dev_win >= F("5.45280e-7") > threshold
    assert unpart_win >= F("5.45278e-7") > threshold
    assert directed(unpart_beta, False, 8) == "5.4528065e-7"
    assert directed(unpart_dev_win, False, 8) == "5.4528065e-7"
    assert directed(unpart_win, False, 8) == "5.4527856e-7"

    cs_loss = norm_err_unif * M_op_sqrt_hi
    pair_loss_L = 1 - pair_L
    ec_L = eta_cheb(L_star, delta_tol)
    assert ec_L < F("3.72e-12")
    assert norm_err_unif < F("5.07e-8")
    assert cs_loss < F("2.58e-10")
    assert pair_loss_L < F("1.43e-5")
    assert err_switch < F("2.47e-32")

    print("\n--- Unpartitioned Theorem (S = S_valid) ---")
    print(f"Target 2^-21                     = {float(threshold):.10e}")
    print(
        f"Error budgets (delta=1e-9): eta_cheb <= {directed(ec_L, True, 4)}, "
        f"prep_norm <= {directed(norm_err_unif, True, 4)}, "
        f"CS_amp_loss <= {directed(cs_loss, True, 4)}, "
        f"pair_loss <= {directed(pair_loss_L, True, 4)}, "
        f"switch <= {directed(err_switch, True, 4)}"
    )
    print(f"Endpoint L_*  (h_c' match)      >= {directed(ep_hc[0], False, 8)}")
    print(f"Endpoint |V|  (h_c' match)      >= {directed(ep_hc[1], False, 8)}")
    print(f"Certified sup beta_raw (h_0)    >= {directed(unpart_beta, False, 8)} (5-dec: {directed(unpart_beta, False, 6)})")
    print(f"Certified Pr_real[win] (h_c')   >= {directed(unpart_win, False, 8)} (5-dec: {directed(unpart_win, False, 6)})")
    print(f"Margin above 2^-21               = +{(float(unpart_win / threshold) - 1) * 100:.2f}%")

    # ---- Geometric partitions (4, 8, 16, 32 segments) for comparison ----
    def certified_segment(K_0: int, K_hi: int, h_sign: F) -> F:
        alp_lo = alpha_bounds(K_0, delta_tol)[0]
        alp0_lo, alp0_hi = alpha_bounds(K_0, F(0))
        alp_hi = alpha_bounds(K_0, delta_tol)[1]
        rel_dev = max((alp0_hi - alp_lo) / alp0_lo, (alp_hi - alp0_lo) / alp0_lo)
        gamma_hi = F(16, 10) * rel_dev
        assert isqrt_bounds(1 - gamma_hi * gamma_hi)[0] >= 1 - F(2, L_0)
        norm_err_hi = isqrt_bounds(F(L_0, 2) * gamma_hi * gamma_hi)[1]

        len_lo = (1 - drift_err) * T_steps * alp_lo - 712
        marks_lo = (1 - delta_tol) * D_pool * K_0 * h_c_prime
        pair_fac = 1 - F(d_cap - 1, 2) * (F(1, K_0) + F(1, 1) / marks_lo)
        ideal_match = gW_lower(K_hi) * h_sign * len_lo * pair_fac
        after_prep = (isqrt_bounds(ideal_match)[0] - norm_err_hi * M_op_sqrt_hi) ** 2
        good_env = (1 - delta_0) * (1 - delta_pre) * (1 - eta_cheb(K_0, delta_tol))
        return good_env * after_prep

    def geom_edges(parts: int) -> list[int]:
        edges = [L_star]
        for idx in range(1, parts):
            target = (L_star ** (parts - idx)) * (V_max**idx)
            lo, hi = L_star, V_max
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if mid**parts <= target:
                    lo = mid
                else:
                    hi = mid
            edges.append(lo)
        edges.append(V_max)
        return edges

    print("\n--- Geometric Partition Comparison (4, 8, 16, 32 segments) ---")
    expected_5dec = {
        4: ("4.86188e-7", "4.86186e-7"),
        8: ("5.14889e-7", "5.14887e-7"),
        16: ("5.29869e-7", "5.29867e-7"),
        32: ("5.37522e-7", "5.37520e-7"),
    }
    for parts in (4, 8, 16, 32):
        edges = geom_edges(parts)
        betas = [certified_segment(lo, hi, h_0) * comp_factor for lo, hi in zip(edges, edges[1:])]
        wins = [certified_segment(lo, hi, h_c_prime) - err_switch for lo, hi in zip(edges, edges[1:])]
        min_b = min(betas)
        min_w = min(wins)
        assert min_b > threshold and min_w > threshold
        assert (directed(min_b, False, 6), directed(min_w, False, 6)) == expected_5dec[parts]
        margin = (float(min_w / threshold) - 1) * 100
        print(
            f"  parts={parts:2d} | sup beta_raw >= {directed(min_b, False, 8)} ({directed(min_b, False, 6)}) | "
            f"Pr_real[win] >= {directed(min_w, False, 8)} ({directed(min_w, False, 6)}) | margin=+{margin:.2f}%"
        )

    print("Part 1 exact rational assertions passed.")


def run_hilbert_space_checks() -> None:
    try:
        import numpy as np
    except ImportError:
        print("\nNumPy not available; skipping optional Part 2 finite unitary checks.")
        return

    print("\n=== PART 2: FINITE HILBERT-SPACE UNITARY CROSS-CHECKS ===")
    rng = np.random.default_rng(20261213)

    # 2A. Shared m-query Hermitian block encoding W = [[0, V^dag], [V, 0]]
    dim_sys = 12
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim_sys, dim_sys)) + 1j * rng.normal(size=(dim_sys, dim_sys)))
    signs = np.array([1, -1, 1, -1, 1, -1, 1, 1, -1, 1, -1, -1], dtype=float)
    O_oracle = q_mat @ np.diag(signs) @ q_mat.conj().T
    m_calls = 5
    R_list = [
        np.linalg.qr(rng.normal(size=(dim_sys, dim_sys)) + 1j * rng.normal(size=(dim_sys, dim_sys)))[0]
        for _ in range(m_calls + 1)
    ]
    V_exp = R_list[0].copy()
    for k in range(1, m_calls + 1):
        V_exp = R_list[k] @ O_oracle @ V_exp
    z_blk = np.zeros((dim_sys, dim_sys), dtype=complex)
    W_exp = np.block([[z_blk, V_exp.conj().T], [V_exp, z_blk]])

    I2_O = np.kron(np.eye(2, dtype=complex), O_oracle)
    op = np.block([[R_list[0], z_blk], [z_blk, R_list[m_calls].conj().T]])
    for k in range(1, m_calls + 1):
        op = np.block([[R_list[k], z_blk], [z_blk, R_list[m_calls - k].conj().T]]) @ I2_O @ op
    W_shared = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.eye(dim_sys)) @ op
    err_shared = np.linalg.norm(W_shared - W_exp, ord=2)
    print(f"[2A] Shared m={m_calls} query identity ||W_shared - W_exp||_2 = {err_shared:.3e}")
    assert err_shared < 1e-14

    # 2B. Three-state sector tag block encoding on a table with r(0) = 0_scr (miss)
    rec_vals = [0, 1, 2, 3]
    marked_set = {1, 2}
    d_cap = 3
    all_lists = [()]
    for length in range(1, d_cap + 1):
        for L in [x for x in all_lists if len(x) == length - 1]:
            for r in rec_vals:
                all_lists.append(L + (r,))
    list_to_idx = {L: idx for idx, L in enumerate(all_lists)}
    n_lists = len(all_lists)

    dim_anc = 12  # 3 sector tags x 4 scratch values
    anc_idx = lambda tag, r: tag * 4 + r
    u1_col0 = np.zeros(dim_anc, dtype=complex)
    u1_col0[anc_idx(2, 0)] = 0.5  # i=0 -> miss with all-zero scratch
    u1_col0[anc_idx(1, 1)] = 0.5  # hit
    u1_col0[anc_idx(1, 2)] = 0.5  # hit
    u1_col0[anc_idx(2, 3)] = 0.5  # miss
    alpha_small = sqrt(0.5)

    mat = np.eye(dim_anc, dtype=complex)
    mat[:, 0] = u1_col0
    U1_anc, _ = np.linalg.qr(mat)
    U1_anc[:, 0] *= np.vdot(U1_anc[:, 0], u1_col0)
    U1_full = np.kron(np.eye(n_lists, dtype=complex), U1_anc)

    dim_va = n_lists * dim_anc
    U2 = np.eye(dim_va, dtype=complex)
    for L_idx, L in enumerate(all_lists):
        if len(L) < d_cap:
            for r in marked_set:
                s1 = L_idx * dim_anc + anc_idx(1, r)
                s2 = list_to_idx[L + (r,)] * dim_anc + anc_idx(0, 0)
                U2[s1, s1] = U2[s2, s2] = 0.0
                U2[s1, s2] = U2[s2, s1] = 1.0
    assert np.allclose(U2 @ U2, np.eye(dim_va))

    V_op = U2.conj().T @ U1_full
    z_va = np.zeros((dim_va, dim_va), dtype=complex)
    W_op = np.block([[z_va, V_op.conj().T], [V_op, z_va]])

    good_vecs = []
    for n in range(d_cap + 1):
        vec = np.zeros(n_lists, dtype=complex)
        for L_idx, L in enumerate(all_lists):
            if len(L) == n and all(x in marked_set for x in L):
                vec[L_idx] = (1.0 / sqrt(2.0)) ** n
        good_vecs.append(vec)

    plus_sel = np.array([1.0, 1.0], dtype=complex) / sqrt(2.0)
    idle_anc = np.zeros(dim_anc, dtype=complex)
    idle_anc[anc_idx(0, 0)] = 1.0
    J0_all = np.column_stack([
        np.kron(plus_sel, np.kron(np.eye(n_lists)[:, idx], idle_anc))
        for idx in range(n_lists)
    ])
    J0_good = np.column_stack([np.kron(plus_sel, np.kron(gv, idle_anc)) for gv in good_vecs])

    B_actual = J0_good.conj().T @ W_op @ J0_good
    B_ideal = np.zeros((d_cap + 1, d_cap + 1), dtype=complex)
    for n in range(d_cap):
        B_ideal[n, n + 1] = B_ideal[n + 1, n] = alpha_small / 2.0
    err_block = np.linalg.norm(B_actual - B_ideal, ord=2)
    print(f"[2B] Three-state tag block encoding ||J0^dag W J0 - B_d||_2 = {err_block:.3e}")
    assert err_block < 1e-15

    # 2C. Purity and exact expected-length identity after T=2 steps of (D0 W)^T
    D0 = 2.0 * (J0_all @ J0_all.conj().T) - np.eye(2 * dim_va, dtype=complex)
    Q0 = D0 @ W_op
    w0 = sqrt(2.0 / 3.0) * sin(pi / 3.0)
    w1 = sqrt(2.0 / 3.0) * sin(2.0 * pi / 3.0)
    psi_init = w0 * J0_good[:, 0] + (1j * w1) * J0_good[:, 1]
    final_state = np.linalg.matrix_power(Q0, 2) @ psi_init

    P_good_list = sum(np.outer(gv, gv.conj()) for gv in good_vecs)
    P_good_full = np.kron(np.eye(2), np.kron(P_good_list, np.eye(dim_anc)))
    purity = np.vdot(final_state, P_good_full @ final_state).real
    assert abs(purity - 1.0) < 1e-14

    N_list = np.diag([len(L) for L in all_lists]).astype(float)
    N_full = np.kron(np.eye(2), np.kron(N_list, np.eye(dim_anc)))
    exp_N_sim = np.vdot(final_state, N_full @ final_state).real

    psi_1d = np.array([w0, 1j * w1, 0.0, 0.0], dtype=complex)
    x_T = (2.0 * (B_ideal @ B_ideal) - np.eye(d_cap + 1)) @ psi_1d
    eta = (2.0 * B_ideal) @ psi_1d
    N_1d = np.diag(np.arange(d_cap + 1, dtype=float))
    exp_N_formula = (
        np.vdot(x_T, N_1d @ x_T).real
        + np.vdot(eta, (N_1d - B_ideal @ N_1d @ B_ideal) @ eta).real
        - 0.5 * (1.0 - alpha_small**2) * (np.linalg.norm(eta) ** 2)
        + 0.5 * (abs(eta[0]) ** 2)
    )
    print(f"[2C] List purity = {purity:.15f}, |E[N_T]_sim - E[N_T]_id| = {abs(exp_N_sim - exp_N_formula):.3e}")
    assert abs(exp_N_sim - exp_N_formula) < 1e-14

    # 2D. Exact odd-reflection FFT verification of post-bounce ballistic drift at T=120000
    L0_num, alpha_num, M_fft, T_num = 500, 0.0337358594, 2**18, 120000
    n_grid = np.arange(L0_num)
    w_env = np.sqrt(2.0 / (L0_num + 1)) * np.sin(pi * (n_grid + 1) / (L0_num + 1))
    psi_Z = np.zeros(M_fft, dtype=complex)
    for n in range(L0_num):
        amp = w_env[n] * (1j**n) / sqrt(2.0)
        psi_Z[n + 1] = amp
        psi_Z[M_fft - (n + 1)] = -amp
    f_k = np.fft.fft(psi_Z)
    k_vec = 2.0 * pi * np.arange(M_fft) / M_fft
    cos_phi = alpha_num * np.cos(k_vec)
    phi_vec = np.arccos(cos_phi)
    sin_phi = np.sqrt(1.0 - cos_phi**2)
    t_curr = sqrt(2.0) * np.fft.ifft(np.cos(T_num * phi_vec) * f_k)[1 : T_num + L0_num + 2]
    u_curr = sqrt(2.0) * np.fft.ifft((np.sin(T_num * phi_vec) / sin_phi) * f_k)[1 : T_num + L0_num + 2]
    Bu = np.zeros_like(u_curr)
    Bu[:-1] += (alpha_num / 2.0) * u_curr[1:]
    Bu[1:] += (alpha_num / 2.0) * u_curr[:-1]
    n_idx = np.arange(len(t_curr), dtype=float)
    exp_N_ballistic = (
        np.sum(n_idx * np.abs(t_curr) ** 2)
        + np.sum(n_idx * np.abs(u_curr) ** 2)
        - np.sum(n_idx * np.abs(Bu) ** 2)
        - 0.5 * (1.0 - alpha_num**2) * np.sum(np.abs(u_curr) ** 2)
        + 0.5 * abs(u_curr[0]) ** 2
    )
    rigorous_lb = (1.0 - 401e-6) * alpha_num * T_num - 712.0
    print(
        f"[2D] Post-bounce drift (L0={L0_num}, T={T_num}): "
        f"E[N_T]/(alpha*T) = {exp_N_ballistic / (alpha_num * T_num):.8f}, "
        f"E[N_T] = {exp_N_ballistic:.2f} > LB {rigorous_lb:.2f}"
    )
    assert exp_N_ballistic > rigorous_lb
    print("Part 2 finite unitary cross-checks passed.")


if __name__ == "__main__":
    run_exact_rational_certification()
    run_hilbert_space_checks()
