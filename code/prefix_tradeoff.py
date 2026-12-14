#!/usr/bin/env python3
"""Exact-arithmetic analysis of the public scalar prefix length b tradeoff
and critical pre-salt query budgets P for PQSB 422 (levels 80 and 88).

All upper and lower bounds use Python stdlib exact rational arithmetic
(fractions.Fraction + math.isqrt) with strict outward rounding and assertions.
"""

from __future__ import annotations

assert __debug__
import math
from fractions import Fraction as F
from functools import cache
from itertools import combinations
from math import asin, comb, isqrt, log2, prod, sin, sqrt


# Core secp256k1 and PQSB 422 constants
U = 2**256
V_SHORT = 2**160
D_GAP = 432420386565659656852420866394968145599
Q_ORD = U - D_GAP
P_FIELD = U - 2**32 - 977
N_ROOTS = 113
PRE_DEFAULT = 2**48
ONLINE_DEFAULT = 2**20
TARGET = F(1, 2**21)

L_STAR = 4_201_714_543_446_696
V_MAX = 10_518_987_769_612_830

GRID_UP = 2**512
GRID_WALK = 10**36


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def high(w: int) -> int:
    return (1 << (8 * w - 1)) - 1 if w else 0


def sqrt_lo(x: F, grid: int = GRID_UP) -> F:
    x = F(x)
    assert x >= 0
    num = x.numerator * (grid * grid)
    den = x.denominator
    k = isqrt(num // den)
    assert k * k * den <= num < (k + 1) ** 2 * den
    return F(k, grid)


def sqrt_up(x: F, grid: int = GRID_UP) -> F:
    x = F(x)
    assert x >= 0
    num = x.numerator * (grid * grid)
    den = x.denominator
    k = isqrt(num // den)
    assert k * k * den <= num < (k + 1) ** 2 * den
    return F(k + (k * k * den != num), grid)


def isqrt_bounds(x: F, grid: int = GRID_WALK) -> tuple[F, F]:
    x = F(x)
    assert x >= 0
    num = x.numerator * (grid * grid)
    den = x.denominator
    r = isqrt(num // den)
    assert r * r * den <= num < (r + 1) * (r + 1) * den
    return F(r, grid), F(r + (r * r * den != num), grid)


def sin_bounds(x: F) -> tuple[F, F]:
    """Alternating Taylor bounds for sin(x), valid on [0, 2]."""
    assert 0 <= x <= 2
    x2 = x * x
    s = F(0)
    term = x
    for k in range(12):
        s += term
        term = -term * x2 / ((2 * k + 2) * (2 * k + 3))
    return s, s + term


def cos_bounds(x: F) -> tuple[F, F]:
    """Alternating Taylor bounds for cos(x), valid on [0, 2]."""
    assert 0 <= x <= 2
    x2 = x * x
    c = F(0)
    term = F(1)
    for k in range(12):
        c += term
        term = -term * x2 / ((2 * k + 1) * (2 * k + 2))
    return c, c + term


def asin_bounds(x: F) -> tuple[F, F]:
    assert 0 <= x < 1
    return x + x**3 / 6, x + x**3 / (6 * (1 - x * x))


def power_bounds(x: F, n: int, grid: int = GRID_UP) -> tuple[F, F]:
    assert 0 <= x <= 1 and n >= 0
    a, b = x.numerator * grid, x.denominator
    lo, hi = a // b, ceil_div(a, b)
    left = right = grid
    while n:
        if n & 1:
            left = (left * lo) // grid
            right = ceil_div(right * hi, grid)
        lo = (lo * lo) // grid
        hi = ceil_div(hi * hi, grid)
        n //= 2
    return F(left, grid), F(right, grid)


def pow_one_minus_upper(theta: F, exp_n: int, grid: int = GRID_WALK) -> F:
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
    x = F(x)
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


def geometric_constant(w: int) -> F:
    a, b = F("1.256430"), F("1.256433")
    for t, positive in ((a, True), (b, False)):
        lo, hi = power_bounds(1 - t / w, w - 1)
        mult = 1 + (2 * w - 1) * t / w
        assert lo * mult > 1 if positive else hi * mult < 1
    lo, _ = power_bounds(1 - b / w, w)
    c = F("0.638174")
    assert (1 - lo) ** 2 < c * c * a
    return c


@cache
def exceptional(ds: tuple[int, ...], widths: tuple[int, ...]) -> F:
    def pairs(d: int, bound: int) -> int:
        def count(w: int, top: int) -> int:
            return max(0, min(high(w), top) - high(w - 1))
        return sum(
            count(a, bound) * count(b, Q_ORD - 1)
            for a in range(1, 34)
            for b in range(1, 34)
            if a + b <= d - 7
        )

    per_edge = {
        d: F(4 * high(d - 40), Q_ORD)
        + F(256 * (16 * pairs(d, Q_ORD - 1) + 48 * pairs(d, P_FIELD - Q_ORD - 1)), Q_ORD * Q_ORD)
        for d in set(ds)
    }
    errors = [per_edge[d] for d in ds]
    total = F(0)
    for mask in range(1, 1 << 8):
        bad = [i for i in range(8) if mask >> i & 1]
        ordinary = prod(F(4 * widths[i], Q_ORD) for i in range(8) if i not in bad)
        bounds = [errors[i] * ordinary for i in bad]
        bounds.extend(errors[i] * errors[j] for i, j in combinations(bad, 2) if j - i >= 2)
        total += min(bounds)
    return F(2 * Q_ORD, U) ** 9 * total


# Scalar cell geometry
L_CELL = high(31)
H_STEP = ((Q_ORD - 1) // 2 - 2 * L_CELL) // N_ROOTS
M_CELL = H_STEP - 2 * L_CELL - 1
assert H_STEP - M_CELL + 1 == 2 * L_CELL + 2 == 2**248
DELTA_0 = comb(N_ROOTS, 2) * (F(1, U) + F(1, V_SHORT))
ETA_RES = F(9 * D_GAP, U)
IMBALANCE = (1 + 2 * ETA_RES) / (1 - 2 * ETA_RES)


@cache
def level_params(level: int) -> dict:
    d1 = {80: 56, 88: 55, 96: 54}[level]
    ds = (d1,) + (59,) * 7
    w_win = 2 ** (level - 52)
    omegas = tuple(high(di - 28) - (1 << (8 * (di - 28) - 9)) + 1 for di in ds)
    l_list = tuple(high(di - 28) for di in ds)
    a0 = prod(4 * w for w in omegas)
    p_up = F(a0 * (Q_ORD + 511 * D_GAP), U**9)
    p_1 = F(a0 * (U + 1022 * D_GAP), U**9)
    h_0 = F(a0 * (Q_ORD - 16), U**9)
    exc = exceptional(ds, omegas)
    c_geom = geometric_constant(w_win)
    return {
        "level": level,
        "ds": ds,
        "w_win": w_win,
        "omegas": omegas,
        "l_list": l_list,
        "a0": a0,
        "p_up": p_up,
        "p_1": p_1,
        "h_0": h_0,
        "exc": exc,
        "c_geom": c_geom,
    }


@cache
def exact_bucket_stats(b: int, two_w1: int) -> tuple[int, F, F, F]:
    """Exact rational bucket statistics over all N=113 cells for b public prefix bits (rho = 2^(256-b)).

    Returns:
      occ: total number of nonempty cell-bucket intersections
      gamma: exact sum_{a,b0} (n_{a,b0}/m)*(1/n_{a,b0}) = occ / m
      f_bar: exact (1/(N*m)) * sum_{a,b0} min(n_{a,b0}, two_w1)
      f_max_ub: rigorous upper bound on E_c[max_a min(1, two_w1 / n_{a,c})]
    """
    rho = 1 << (256 - b)
    occ = 0
    sum_min = 0
    sum_partial_min = 0
    for a in range(N_ROOTS):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        b_lo = left // rho
        b_hi = right // rho
        occ += b_hi - b_lo + 1
        if b_lo == b_hi:
            n_ab = M_CELL
            sum_min += min(n_ab, two_w1)
            sum_partial_min += min(n_ab, two_w1)
        else:
            n_L = (b_lo + 1) * rho - left
            n_R = right - b_hi * rho + 1
            n_full = b_hi - b_lo - 1
            assert n_L + n_R + n_full * rho == M_CELL
            sum_min += min(n_L, two_w1) + min(n_R, two_w1) + n_full * min(rho, two_w1)
            if n_L < rho:
                sum_partial_min += min(n_L, two_w1)
            if n_R < rho:
                sum_partial_min += min(n_R, two_w1)
    gamma = F(occ, M_CELL)
    assert gamma <= N_ROOTS * (F(1, rho) + F(2, M_CELL))
    f_bar = F(sum_min, N_ROOTS * M_CELL)
    interior_ratio = min(F(1), F(two_w1, rho)) if rho < M_CELL else F(0)
    f_max_ub = min(F(1), interior_ratio + F(sum_partial_min, M_CELL))
    return occ, gamma, f_bar, f_max_ub


def upper_bounds_for_b(level: int, b: int, P: int = PRE_DEFAULT, root=sqrt_up, h_min=None) -> dict:
    """Compute exact rational upper bounds on raw SHA-256 coverage beta_raw at (level, b, P)."""
    lp = level_params(level)
    w_win = lp["w_win"]
    p_up, p_1, h_0, exc, c_geom = lp["p_up"], lp["p_1"], lp["h_0"], lp["exc"], lp["c_geom"]
    omegas = lp["omegas"]
    rho = 1 << (256 - b)

    # 1. Paper Section 3.1 public-prefix upper bound (independent of b; valid for both policies)
    ub_pub31_raw = P * (p_up + c_geom * root(w_win * p_up * p_1)) + 6 * P * P * exc
    ub_pub31_row = (
        P * (IMBALANCE * p_up + c_geom * root(w_win * p_up * p_up / (F(1, 2) - ETA_RES)))
        + (5 + (1 + 2 * ETA_RES) ** 2) * P * P * exc
    )

    # 2. Unified Drift-Tail upper bound (combining Lemma 2 compressed-oracle drift with hidden tails;
    #    rigorous for full-scalar signer for all b in [0, 52])
    occ, gamma, f_bar, f_max_ub = exact_bucket_stats(b, 2 * omegas[0])
    # Note: for full-scalar signer, theta_J(s) in [h_0, p_up] for every J in S_valid,
    # hence m_J(s) <= g_W(Q*h_0)*p_up and Q*p_up*g_W(Q*h_0)^2 <= (p_up/h_0)*c_geom^2*W_win.
    if h_min is not None:
        h_0 = h_min
    cmp_drift = P * (p_up + c_geom * root((p_up / h_0) * w_win * p_up * p_1 * f_bar))
    hyb_prog = 2 * P * root(gamma)
    ub_drift_tail = (root(cmp_drift) + hyb_prog) ** 2 + 6 * P * P * exc

    # Minimum of the two drift bounds
    ub_tight = min(ub_pub31_raw, ub_drift_tail)

    # 3. Generalized Section 3.3 count-only upper bound (using max_a f_max_ub for b > 0, and exact 2*l_1/m for b == 0)
    l_list = lp["l_list"]
    rq = F(D_GAP, Q_ORD)
    infl = (1 + 511 * rq) / (1 + rq) ** 9
    p_hid = infl * prod(F(4 * li, Q_ORD) for li in l_list)
    exc_hid = exceptional(lp["ds"], l_list)
    if b == 0:
        f_cnt = F(2 * l_list[0], M_CELL)
        hyb_cnt = 2 * P * root(F(1, M_CELL))
    else:
        _, _, _, f_cnt_l = exact_bucket_stats(b, 2 * l_list[0])
        f_cnt = f_cnt_l
        hyb_cnt = hyb_prog
    ub_count_hid = (root(P * w_win * p_hid * f_cnt) + hyb_cnt) ** 2 + 6 * P * P * exc_hid

    return {
        "b": b,
        "rho": rho,
        "occ": occ,
        "gamma": gamma,
        "f_bar": f_bar,
        "ub_pub31_raw": ub_pub31_raw,
        "ub_pub31_row": ub_pub31_row,
        "ub_drift_tail": ub_drift_tail,
        "ub_tight": ub_tight,
        "ub_count_hid": ub_count_hid,
    }


def raw_win_certificate(beta: F, alpha: F, w_win: int, gamma_cap: F, pre: int, online: int = ONLINE_DEFAULT, root=sqrt_up) -> tuple[F, F]:
    t = 2 * (pre + online) + 8
    k = pre + online + N_ROOTS + 24 * w_win + 85
    commitment = DELTA_0 + (
        (root(6) * (t + 1) + 1) * root(F(N_ROOTS, V_SHORT)) + (2 * t + 1) * root(gamma_cap)
    ) ** 2
    collisions = F(8, U) * ((k + 2) * root(k + 1) + 1) ** 2
    switch = F(128 * k**3, U)
    amplitude = F(4 * pre, 2**128) + (root(6) * (online + 3) + 1) * root(alpha)
    return commitment + collisions + switch + (root(beta) + amplitude) ** 2, switch


def find_optimal_odd_A(q_1: F) -> int:
    """Find odd A maximizing sin(A * arcsin(sqrt(q_1))) / (4A + 14) with A * arcsin(sqrt(q_1)) < 1.45."""
    theta1 = asin(sqrt(float(q_1)))
    # Continuous approximate optimum: tan(u) = (4u + 14*theta1) / 4 => u^3 ~ (21/2)*theta1 -> A ~ (21 / (2*theta1^2))^(1/3)
    approx_A = max(1, int((10.5 / (theta1 * theta1)) ** (1.0 / 3.0)))
    lo = max(1, approx_A - 200)
    if lo % 2 == 0:
        lo += 1
    hi = min(int(1.45 / theta1), approx_A + 200)
    best_A = 1
    best_val = -1.0
    for A in range(lo, hi + 1, 2):
        val = sin(A * theta1) / (4 * A + 14)
        if val > best_val:
            best_val = val
            best_A = A
    # Also check global small range if approx_A is small
    for A in range(1, min(hi + 1, 200), 2):
        val = sin(A * theta1) / (4 * A + 14)
        if val > best_val:
            best_val = val
            best_A = A
    return best_A


def certify_walk(
    level: int,
    b: int,
    P: int = PRE_DEFAULT,
    shrink_mode: str = "2rho",
    L_0: int = 500,
    delta_tol: F = F(1, 10**9),
    D_pool: int = 2**126,
    L_pre: int = 2**32,
    use_paper_qprep_cap: bool = True,
) -> dict | None:
    """Certify Section 6 coherent half-line quantum walk lower bounds at (level, b, P).

    Returns None if the deterministic conservative interior Int_*(J) is empty (omega_1 <= shrink).
    Check the parameter inequalities in the walk proof with rational bounds.
    """
    lp = level_params(level)
    w_win = lp["w_win"]
    omegas = lp["omegas"]
    p_up = lp["p_up"]
    h_0 = lp["h_0"]
    rho = 1 << (256 - b)

    if shrink_mode == "2rho":
        shrink = 2 * rho
    elif shrink_mode == "1rho":
        shrink = rho - 1
    else:
        raise ValueError(f"Unknown shrink_mode: {shrink_mode}")

    if omegas[0] <= shrink or Q_ORD <= 16 * rho + 9 * D_GAP:
        return None

    h_c_prime = F((Q_ORD - 16 * rho - 9 * D_GAP) * prod(4 * (w - shrink) for w in omegas), U**9)
    q_1 = F(4 * N_ROOTS * Q_ORD * (omegas[0] - shrink), U**2)
    assert 0 < V_MAX * h_c_prime < q_1 < F(1, 4)

    assert D_pool < (2**31 - 3) * 2**32 * L_pre**2
    Q_pre = 2 + 4 * L_pre
    delta_pre = F(2 * comb(L_pre, 2), U)
    K_switch = P + N_ROOTS + 24 * w_win + 85
    err_switch = F(128 * K_switch**3, U)
    comp_factor = (1 - F(1, U**9)) ** 2

    A_in = find_optimal_odd_A(q_1)
    m_step = 4 * A_in + 14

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

    alpha_min_lo = alpha_bounds(L_STAR, F(0))[0]
    alpha_max_hi = alpha_bounds(V_MAX, delta_tol)[1]
    alpha_cap = F(54, 1000)
    assert alpha_max_hi < alpha_cap

    # Certify pi < 22/7 and pick smallest odd a_prep >= 51 with a_prep * alpha_min_lo > pi_hi / 2
    pi_hi = F(22, 7)
    assert cos_bounds(pi_hi / 2)[1] < 0
    a_req = ceil_div((pi_hi / 2 / alpha_min_lo).numerator, (pi_hi / 2 / alpha_min_lo).denominator)
    if a_req * alpha_min_lo <= pi_hi / 2:
        a_req += 1
    if a_req % 2 == 0:
        a_req += 1
    a_prep = max(51, a_req)
    assert a_prep * alpha_min_lo > pi_hi / 2

    # Certify preparation sensitivity constant <= 16/10
    u_max_hi = (pi_hi / (2 * a_prep)) * (1 + 2 * delta_tol)
    inv_sqrt_hi = F(1, 1) / isqrt_bounds(1 - u_max_hi * u_max_hi)[0]
    assert a_prep * (pi_hi / (2 * a_prep)) * inv_sqrt_hi < F(16, 10)
    assert delta_tol / (1 - delta_tol) < 2 * delta_tol

    # Certify ballistic drift constants for L_0
    theta_e_hi = pi_hi / (L_0 + 1)
    env_var_hi = theta_e_hi**4 / 4 + theta_e_hi**2 / (L_0 + 1)
    # Use paper constants (401e-6, 712) when L_0 == 500, else compute tight rigorous constants
    if L_0 == 500:
        drift_err = F(401, 10**6)
        add_const = F(712, 1)
        assert 2 * env_var_hi < drift_err * drift_err * (1 - alpha_cap * alpha_cap)
        assert isqrt_bounds(F(2))[1] * L_0 + F(3, 2) + alpha_cap**2 / (1 - alpha_cap**2) < add_const
    else:
        drift_err = isqrt_bounds(2 * env_var_hi / (1 - alpha_cap * alpha_cap))[1]
        add_const = isqrt_bounds(F(2))[1] * L_0 + F(3, 2) + alpha_cap**2 / (1 - alpha_cap**2)

    Q_prep_exact = (L_0 - 1) * a_prep * m_step
    Q_prep_cap = L_0 * a_prep * m_step if use_paper_qprep_cap else Q_prep_exact
    if P <= Q_pre + Q_prep_cap + m_step:
        return None
    T_steps = (P - Q_pre - Q_prep_cap) // m_step
    assert T_steps >= 1
    assert Q_pre + Q_prep_exact + m_step * T_steps <= P
    d_cap = T_steps + L_0

    M_op_sqrt_hi = isqrt_bounds(d_cap * w_win * p_up)[1]
    gamma_unif = F(16, 10) * (2 * delta_tol)
    assert isqrt_bounds(1 - gamma_unif * gamma_unif)[0] >= 1 - F(2, L_0)
    norm_err_unif = isqrt_bounds(F(L_0, 2) * gamma_unif * gamma_unif)[1]

    # Unpartitioned S = S_valid reduction to endpoints {L_*, |V|} by unimodality of g_W(Q*p)*sqrt(Q)
    x1_lo = isqrt_bounds((1 - delta_tol) * q_1)[0]
    s_lo = sin_bounds(A_in * asin_bounds(x1_lo)[0])[0]
    c_amp_lo = s_lo * isqrt_bounds((1 - delta_tol) * h_c_prime / ((1 + delta_tol) * q_1))[0]
    coeff_sqrtQ = (1 - drift_err) * T_steps * c_amp_lo - add_const / isqrt_bounds(F(L_STAR))[0]
    assert coeff_sqrtQ > 0

    marks_L = (1 - delta_tol) * D_pool * L_STAR * h_c_prime
    pair_L = 1 - F(d_cap - 1, 2) * (F(1, L_STAR) + F(1, 1) / marks_L)
    assert pair_L > 0

    eta_cheb_L = (F(1, 1) / q_1 + F(1, 1) / (L_STAR * h_c_prime)) / (D_pool * delta_tol * delta_tol)
    assert eta_cheb_L < F(1, 10)
    good_L = (1 - DELTA_0) * (1 - delta_pre) * (1 - eta_cheb_L)

    cs_loss = norm_err_unif * M_op_sqrt_hi

    ep_h0 = []
    ep_hc = []
    for Q_ep in (L_STAR, V_MAX):
        th = Q_ep * p_up
        g_lo = (1 - pow_one_minus_upper(th, w_win)) / th
        sqQ_lo = isqrt_bounds(F(Q_ep))[0]
        raw_h0 = g_lo * h_0 * coeff_sqrtQ * sqQ_lo * pair_L
        raw_hc = g_lo * h_c_prime * coeff_sqrtQ * sqQ_lo * pair_L
        sq_h0 = isqrt_bounds(raw_h0)[0]
        sq_hc = isqrt_bounds(raw_hc)[0]
        assert sq_h0 > cs_loss and sq_hc > cs_loss
        ep_h0.append(good_L * (sq_h0 - cs_loss) ** 2)
        ep_hc.append(good_L * (sq_hc - cs_loss) ** 2)

    beta_raw_lb = min(ep_h0) * comp_factor
    dev_win_lb = min(ep_h0) - err_switch
    out_win_lb = min(ep_hc) - err_switch
    assert beta_raw_lb > 0 and dev_win_lb > 0 and out_win_lb > 0

    return {
        "level": level,
        "b": b,
        "P": P,
        "shrink_mode": shrink_mode,
        "A_in": A_in,
        "m_step": m_step,
        "a_prep": a_prep,
        "L_0": L_0,
        "Q_prep_exact": Q_prep_exact,
        "Q_prep_cap": Q_prep_cap,
        "T_steps": T_steps,
        "d_cap": d_cap,
        "alpha_min_lo": float(alpha_min_lo),
        "alpha_max_hi": float(alpha_max_hi),
        "eta_cheb_L": eta_cheb_L,
        "pair_loss_L": 1 - pair_L,
        "cs_loss": cs_loss,
        "err_switch": err_switch,
        "hc_over_h0": float(h_c_prime / h_0),
        "ep_h0": ep_h0,
        "ep_hc": ep_hc,
        "beta_raw_lb": beta_raw_lb,
        "dev_win_lb": dev_win_lb,
        "out_win_lb": out_win_lb,
    }


def binsearch_pmax_upper(eval_fn, target: F = TARGET) -> int:
    """Largest integer P such that eval_fn(P, sqrt_up) <= target, certified against eval_fn(P+1, sqrt_lo) > target."""
    lo, hi = 1, 2**65
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if eval_fn(mid, sqrt_up) <= target:
            lo = mid
        else:
            hi = mid - 1
    left = eval_fn(lo, sqrt_up)
    right = eval_fn(lo + 1, sqrt_lo)
    assert left <= target < right
    return lo


def binsearch_pmin_walk(level: int, b: int, metric: str = "beta_raw_lb", L_0: int = 500, use_paper_qprep_cap: bool = True) -> tuple[int, dict, dict]:
    """Find an adjacent crossing for the fixed walk certificate.

    Verifies strictly that walk(P_crit)[metric] > TARGET and walk(P_crit - 1)[metric] <= TARGET.
    """
    # Exponential bracket
    lo = 10**11
    hi = 2**48 if level == 80 else 2**54
    while True:
        res_hi = certify_walk(level, b, hi, L_0=L_0, use_paper_qprep_cap=use_paper_qprep_cap)
        if res_hi is not None and res_hi[metric] > TARGET:
            break
        lo = hi
        hi *= 2

    while lo < hi:
        mid = (lo + hi) // 2
        res_mid = certify_walk(level, b, mid, L_0=L_0, use_paper_qprep_cap=use_paper_qprep_cap)
        if res_mid is not None and res_mid[metric] > TARGET:
            hi = mid
        else:
            lo = mid + 1

    res_at = certify_walk(level, b, lo, L_0=L_0, use_paper_qprep_cap=use_paper_qprep_cap)
    res_prev = certify_walk(level, b, lo - 1, L_0=L_0, use_paper_qprep_cap=use_paper_qprep_cap)
    assert res_at is not None and res_at[metric] > TARGET
    assert res_prev is None or res_prev[metric] <= TARGET
    return lo, res_prev, res_at


def main() -> None:
    print(f"Target threshold 2^-21 = {float(TARGET):.10e}\n")

    # Sanity check against published level-80 b=52 P=2^48 numbers
    ub80_52 = upper_bounds_for_b(80, 52, PRE_DEFAULT)
    wk80_52 = certify_walk(80, 52, PRE_DEFAULT)
    assert directed(ub80_52["ub_pub31_raw"], True, 8) == "2.3596260e-6"
    assert directed(wk80_52["beta_raw_lb"], False, 8) == "5.4528065e-7"
    assert directed(wk80_52["out_win_lb"], False, 8) == "5.4527856e-7"
    assert (wk80_52["A_in"], wk80_52["a_prep"], wk80_52["T_steps"]) == (583, 51, 119_973_459_939)
    print("[Sanity Check] Level 80, b=52, P=2^48 matches code/check_walk_level80.py & check_levels.py identically.\n")

    summary = {"target": float(TARGET), "levels": {}, "critical_P": {}}

    # =========================================================================
    # Prefix lengths for Level 80 and Level 88 at P=2^48
    # =========================================================================
    for level in (80, 88):
        print(f"================ LEVEL {level} (W = 2^{level-52}, P = 2^48) ================")
        rows = []
        max_b_ub_tight = None
        max_b_ub_cnt = None
        min_b_walk_2rho_beta = None
        min_b_walk_2rho_out = None
        min_b_walk_1rho_beta = None
        min_b_walk_1rho_out = None

        # Evaluate every integer b from 0 to 52 so no threshold can be missed
        for b in range(0, 53):
            ub = upper_bounds_for_b(level, b, PRE_DEFAULT)
            wk2 = certify_walk(level, b, PRE_DEFAULT, shrink_mode="2rho")
            wk1 = certify_walk(level, b, PRE_DEFAULT, shrink_mode="1rho")

            if ub["ub_tight"] <= TARGET:
                max_b_ub_tight = b
            if ub["ub_count_hid"] <= TARGET:
                max_b_ub_cnt = b
            if wk2 is not None:
                if wk2["beta_raw_lb"] > TARGET and min_b_walk_2rho_beta is None:
                    min_b_walk_2rho_beta = b
                if wk2["out_win_lb"] > TARGET and min_b_walk_2rho_out is None:
                    min_b_walk_2rho_out = b
            if wk1 is not None:
                if wk1["beta_raw_lb"] > TARGET and min_b_walk_1rho_beta is None:
                    min_b_walk_1rho_beta = b
                if wk1["out_win_lb"] > TARGET and min_b_walk_1rho_out is None:
                    min_b_walk_1rho_out = b

            row = {
                "b": b,
                "log2_rho": 256 - b,
                "occ": ub["occ"],
                "f_bar": float(ub["f_bar"]),
                "ub_pub31_raw": directed(ub["ub_pub31_raw"], True, 8),
                "ub_drift_tail": directed(ub["ub_drift_tail"], True, 8),
                "ub_tight": directed(ub["ub_tight"], True, 8),
                "ub_tight_le_target": bool(ub["ub_tight"] <= TARGET),
                "ub_count_hid": directed(ub["ub_count_hid"], True, 8),
                "walk_2rho": None if wk2 is None else {
                    "A_in": wk2["A_in"],
                    "m_step": wk2["m_step"],
                    "a_prep": wk2["a_prep"],
                    "T_steps": wk2["T_steps"],
                    "hc_over_h0": wk2["hc_over_h0"],
                    "alpha_min_lo": wk2["alpha_min_lo"],
                    "alpha_max_hi": wk2["alpha_max_hi"],
                    "eta_cheb_L": directed(wk2["eta_cheb_L"], True, 4),
                    "beta_raw_lb": directed(wk2["beta_raw_lb"], False, 8),
                    "out_win_lb": directed(wk2["out_win_lb"], False, 8),
                    "beta_gt_target": bool(wk2["beta_raw_lb"] > TARGET),
                    "out_gt_target": bool(wk2["out_win_lb"] > TARGET),
                },
                "walk_1rho": None if wk1 is None else {
                    "A_in": wk1["A_in"],
                    "a_prep": wk1["a_prep"],
                    "hc_over_h0": wk1["hc_over_h0"],
                    "beta_raw_lb": directed(wk1["beta_raw_lb"], False, 8),
                    "out_win_lb": directed(wk1["out_win_lb"], False, 8),
                    "beta_gt_target": bool(wk1["beta_raw_lb"] > TARGET),
                    "out_gt_target": bool(wk1["out_win_lb"] > TARGET),
                },
            }
            rows.append(row)

        print(f"  Max b with UB_tight <= 2^-21:           {max_b_ub_tight}")
        print(f"  Max b with UB_count_hid <= 2^-21:       {max_b_ub_cnt}")
        print(f"  Min b with Walk(2rho) beta_raw > 2^-21: {min_b_walk_2rho_beta}")
        print(f"  Min b with Walk(2rho) out_win  > 2^-21: {min_b_walk_2rho_out}")
        print(f"  Min b with Walk(1rho) beta_raw > 2^-21: {min_b_walk_1rho_beta}")
        print(f"  Min b with Walk(1rho) out_win  > 2^-21: {min_b_walk_1rho_out}")
        print()
        print("  b  | log2(rho) | UB_pub31      | UB_drift_tail | Walk2rho_beta | Walk2rho_out  | A_in | a_prep | hc'/h0  | Walk1rho_beta | Walk1rho_out")
        for r in rows:
            b = r["b"]
            w2 = r["walk_2rho"]
            w1 = r["walk_1rho"]
            w2_b = w2["beta_raw_lb"] if w2 else "EMPTY"
            w2_o = w2["out_win_lb"] if w2 else "EMPTY"
            a_s = f"{w2['A_in']:4d}" if w2 else "   -"
            ap_s = f"{w2['a_prep']:6d}" if w2 else "     -"
            hc_s = f"{w2['hc_over_h0']:.5f}" if w2 else "      -"
            w1_o = w1["out_win_lb"] if w1 else "EMPTY"
            w1_b = w1["beta_raw_lb"] if w1 else "EMPTY"
            print(f"  {b:2d} | {r['log2_rho']:9d} | {r['ub_pub31_raw']:13s} | {r['ub_drift_tail']:13s} | {w2_b:13s} | {w2_o:13s} | {a_s} | {ap_s} | {hc_s} | {w1_b:13s} | {w1_o:13s}")
        print()

        summary["levels"][str(level)] = {
            "max_b_ub_tight": max_b_ub_tight,
            "max_b_ub_cnt": max_b_ub_cnt,
            "min_b_walk_2rho_beta": min_b_walk_2rho_beta,
            "min_b_walk_2rho_out": min_b_walk_2rho_out,
            "min_b_walk_1rho_beta": min_b_walk_1rho_beta,
            "min_b_walk_1rho_out": min_b_walk_1rho_out,
            "rows": rows,
        }

    # =========================================================================
    # Critical pre-salt query budgets P at b=52
    # =========================================================================
    print("================ CRITICAL PRE-SALT BUDGETS P (b = 52, target = 2^-21) ================")
    for level in (80, 88):
        lp = level_params(level)
        w_win, p_up, p_1, exc, c_geom = lp["w_win"], lp["p_up"], lp["p_1"], lp["exc"], lp["c_geom"]
        gamma_52_cap = F(1, 2**197)

        def pub_raw_beta(pr: int, root=sqrt_up) -> F:
            return pr * (p_up + c_geom * root(w_win * p_up * p_1)) + 6 * pr * pr * exc

        def pub_raw_win(pr: int, root=sqrt_up) -> F:
            return raw_win_certificate(pub_raw_beta(pr, root), p_up + exc, w_win, gamma_52_cap, pre=pr, root=root)[0]

        def pub_row_beta(pr: int, root=sqrt_up) -> F:
            return (
                pr * (IMBALANCE * p_up + c_geom * root(w_win * p_up * p_up / (F(1, 2) - ETA_RES)))
                + (5 + (1 + 2 * ETA_RES) ** 2) * pr * pr * exc
            )

        pmax_beta = binsearch_pmax_upper(pub_raw_beta)
        pmax_win = binsearch_pmax_upper(pub_raw_win)
        pmax_row = binsearch_pmax_upper(pub_row_beta)

        # Verify exact match with paper Table 1 / Proposition prop:pmax
        expected = {
            80: (56_881_009_672_155, 56_502_770_676_234, 40_222_081_053_950),
            88: (910_177_727_453_045, 909_798_860_125_868, 643_594_088_623_373),
        }[level]
        assert (pmax_beta, pmax_win, pmax_row) == expected

        # Budget where the fixed walk certificate > 2^-21 (paper L_0=500, Q_prep_cap = L_0*a_prep*m)
        pmin_walk_beta, prev_b, at_b = binsearch_pmin_walk(level, 52, metric="beta_raw_lb", L_0=500, use_paper_qprep_cap=True)
        pmin_walk_out, prev_o, at_o = binsearch_pmin_walk(level, 52, metric="out_win_lb", L_0=500, use_paper_qprep_cap=True)

        # Sensitivity check: exact Q_prep_exact = (L_0-1)*a_prep*m and larger L_0=2000
        pmin_walk_beta_exactq, _, _ = binsearch_pmin_walk(level, 52, metric="beta_raw_lb", L_0=500, use_paper_qprep_cap=False)
        pmin_walk_beta_L2000, _, _ = binsearch_pmin_walk(level, 52, metric="beta_raw_lb", L_0=2000, use_paper_qprep_cap=False)

        gap_ratio = pmin_walk_beta / pmax_beta
        print(f"Level {level} (b = 52):")
        print(f"  Upper P_max (beta_raw <= 2^-21)           = {pmax_beta:,d}  (2^{log2(pmax_beta):.6f})")
        print(f"  Upper P_max (coarse win <= 2^-21, Qon=2^20) = {pmax_win:,d}  (2^{log2(pmax_win):.6f})")
        print(f"  Upper P_max (beta_row <= 2^-21)           = {pmax_row:,d}  (2^{log2(pmax_row):.6f})")
        print(f"  Walk  P_walk (beta_raw > 2^-21, L0=500)    = {pmin_walk_beta:,d}  (2^{log2(pmin_walk_beta):.6f})")
        print(f"    at P_walk-1: {directed(prev_b['beta_raw_lb'], False, 17)} <= 2^-21; at P_walk: {directed(at_b['beta_raw_lb'], False, 17)} > 2^-21 (T={at_b['T_steps']:,d})")
        print(f"  Walk  P_walk (out_win  > 2^-21, L0=500)    = {pmin_walk_out:,d}  (2^{log2(pmin_walk_out):.6f})")
        print(f"    at P_walk-1: {directed(prev_o['out_win_lb'], False, 17)} <= 2^-21; at P_walk: {directed(at_o['out_win_lb'], False, 17)} > 2^-21 (T={at_o['T_steps']:,d})")
        print(f"  Walk  P_walk (exact Q_prep, L0=500)        = {pmin_walk_beta_exactq:,d}  (2^{log2(pmin_walk_beta_exactq):.6f})")
        print(f"  Walk  P_walk (tuned L0=2000)               = {pmin_walk_beta_L2000:,d}  (2^{log2(pmin_walk_beta_L2000):.6f})")
        print(f"  Uncertainty ratio P_walk / P_max (beta_raw) = {gap_ratio:.4f}x  ({log2(gap_ratio):.4f} bits)\n")

        summary["critical_P"][str(level)] = {
            "pmax_beta_raw": pmax_beta,
            "pmax_beta_raw_log2": log2(pmax_beta),
            "pmax_win_coarse": pmax_win,
            "pmax_win_coarse_log2": log2(pmax_win),
            "pmax_beta_row": pmax_row,
            "pmax_beta_row_log2": log2(pmax_row),
            "pmin_walk_beta_raw": pmin_walk_beta,
            "pmin_walk_beta_raw_log2": log2(pmin_walk_beta),
            "pmin_walk_beta_T": at_b["T_steps"],
            "pmin_walk_beta_prev_val": directed(prev_b["beta_raw_lb"], False, 17),
            "pmin_walk_beta_at_val": directed(at_b["beta_raw_lb"], False, 17),
            "pmin_walk_out_win": pmin_walk_out,
            "pmin_walk_out_win_log2": log2(pmin_walk_out),
            "pmin_walk_out_T": at_o["T_steps"],
            "pmin_walk_out_prev_val": directed(prev_o["out_win_lb"], False, 17),
            "pmin_walk_out_at_val": directed(at_o["out_win_lb"], False, 17),
            "pmin_walk_beta_exactq": pmin_walk_beta_exactq,
            "pmin_walk_beta_L2000": pmin_walk_beta_L2000,
            "gap_ratio": gap_ratio,
            "gap_bits": log2(gap_ratio),
        }

    for b in range(53):
        rho = 1 << (256-b)
        overlaps = sum((L_CELL+a*H_STEP+M_CELL)//rho >= (L_CELL+1+(a+1)*H_STEP)//rho
                       for a in range(N_ROOTS-1))
        assert (overlaps==0)==(b>=8)
        if b in (7,8):
            print("b, adjacent overlaps:", b, overlaps)
    lp = level_params(80)
    r = 2**204
    hc = F((Q_ORD-16*r)*prod(4*(w-2*r) for w in lp["omegas"]),U**9)
    beta = upper_bounds_for_b(80,27,h_min=hc)["ub_drift_tail"]
    assert ub80_52["gamma"] < F(1,2**197)
    win = raw_win_certificate(beta,lp["p_up"]+lp["exc"],lp["w_win"],F(1,2**197),PRE_DEFAULT)[0]
    vals = [directed(x,True) for x in (upper_bounds_for_b(80,27)["ub_drift_tail"],
            upper_bounds_for_b(80,28)["ub_drift_tail"],beta,win)]
    print("Full coverage (27,28), private 52-bit recheck (coverage,win):", *vals)
    assert vals == ["4.1650357e-7","5.8892764e-7","4.1650437e-7","4.1947803e-7"]
    assert win < TARGET
    for level,expected in [(80,(27,37,38,36,37)), (88,(52,None,None,None,None))]:
        data=summary["levels"][str(level)]["rows"]
        assert len(data)==53
        for mode in ("walk_2rho","walk_1rho"):
            for metric in ("beta_gt_target","out_gt_target"):
                crossed=[x["b"] for x in data if x[mode] and x[mode][metric]]
                j=(1 if mode=="walk_2rho" else 3)+int(metric=="out_gt_target")
                assert crossed == ([] if expected[j] is None else list(range(expected[j],53)))
        assert max(x["b"] for x in data if x["ub_tight_le_target"])==expected[0]
    assert upper_bounds_for_b(80,28,root=sqrt_lo)["ub_drift_tail"]>TARGET
    for level,expected in [(80,(246146033327142,246146975931174)),(88,(3910466053426170,3914303709813618))]:
        j=summary["critical_P"][str(level)]
        assert (j["pmin_walk_beta_raw"],j["pmin_walk_out_win"])==expected
        for suffix in ("beta","out"):
            assert F(j["pmin_walk_"+suffix+"_prev_val"])<=TARGET<F(j["pmin_walk_"+suffix+"_at_val"])
    print("All 106 parameter pairs passed.")
    return summary

if __name__ == "__main__":
    main()
