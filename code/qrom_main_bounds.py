#!/usr/bin/env python3
"""
Exact concrete QROM vs ROM security calculation for PQSB (Concrete QROM vs ROM Bounds).

Reproduces every parameter and numerical table in papers/pqsb_hardening.tex from first principles:
  - Exact secp256k1 order q and DER encoding counts K_D, J_D (Espresso Appendix A);
  - Direct matrix construction & numpy.linalg.svd verification of Remark 1's singleton
    compressed-oracle singular value sqrt(6p - 9p^2) for M in {16, 64, 256};
  - Exact bucketed scalar conditional min-entropy chi;
  - Exact PQSB-legacy expected nonce counts Q_0, shared-subset upper bound xi = Q_0/(1-delta),
    simulator losses Gamma, and zero-key error epsilon_zk (Espresso Sec 5.2.6);
  - Exact PQSB-segwit zero-key factor Gamma_sw = (1 - 2h/q)^(-1) and MC point estimate
    p_tot = 0.3274 (95% CI [0.3236, 0.3312], Espresso 60,000 trials, Sec 5.4.2);
  - Exact integer-counted direction-correct upper bound M_leg(r) for Legacy r=2;
  - Exact Theorem 1 decoupling bound delta_dec, Theorem 2 fixed-oracle Chebyshev and
    first-proposal rejection bounds (including Legacy strict-DER & global 0x30 filtering),
    Corollary 2(4) merged-node multi-user collision bounds, and Theorem 3 full thresholds.

External / empirical inputs (explicitly tagged below, NOT claimed as first-principles proofs):
  - p_tot_mu1 = 0.3274 (Espresso Sec 5.4.2, 60k MC; sensitivity checked at CI lower bound 0.3236)
  - SegWit r=2 empirical loss = 18.6700 bits mean / 20.550 bits worst (SegWit two-spend empirical sample, 1,000 exact pairs)

Run with: python3 -I code/qrom_main_bounds.py
"""

import math
import numpy as np

# =============================================================================
# 1. Exact secp256k1 parameters & DER encoding counts (Espresso Appendix A)
# =============================================================================
P_CURVE = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
Q_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
LEN_R = 21
LEN_Q_MINUS_R = 33


def L_omega(omega: int) -> int:
    if omega < 1:
        return 0
    return (1 << (8 * omega - 1)) - 1


def n_omega(omega: int) -> int:
    if omega == 1:
        return 127
    if 2 <= omega <= 32:
        return 255 * (1 << (8 * omega - 9))
    if omega == 33:
        return Q_ORDER - (1 << 255)
    return 0


def n_prime_omega(omega: int) -> int:
    limit = P_CURVE - Q_ORDER - 1
    lo = L_omega(omega - 1)
    hi = min(limit, L_omega(omega))
    return max(0, hi - lo)


def compute_pD_and_DeltaD(D: int):
    omega = D - 7 - LEN_R  # D - 28
    L = L_omega(omega)
    p_D = (4 * L) / Q_ORDER
    omega_prime = D - 7 - LEN_Q_MINUS_R
    L_p = L_omega(omega_prime)
    K_D = 0
    J_D = 0
    for w1 in range(1, 34):
        for w2 in range(1, 34):
            if w1 + w2 <= D - 7:
                nw2 = n_omega(w2)
                K_D += n_omega(w1) * nw2
                J_D += n_prime_omega(w1) * nw2
    Delta_D = (4 * L_p) / Q_ORDER + (256 * (16 * K_D + 48 * J_D)) / (Q_ORDER ** 2)
    return p_D, Delta_D, L


def exact_bucketed_chi(N: int, D_max: int) -> float:
    """Exact worst-case conditional min-entropy chi = log2(w_b - 2*L - 1) (Espresso Sec 5.2.1)."""
    omega = D_max - 28
    L = L_omega(omega)
    w_b = ((Q_ORDER - 1) // 2 - 2 * L) // N
    usable = w_b - 2 * L - 1
    assert usable > 0
    return math.log2(usable)


# =============================================================================
# 2. Direct matrix SVD verification of Remark 1 (NOT plugging into closed form!)
# =============================================================================
def check_remark1_singular_value():
    print("=== Remark 1: Direct Matrix Construction & SVD of P_R O_c (I - P_R) ===")
    for M in [16, 64, 256]:
        # Basis order: index 0 = |bot>, indices 1..M = |0>, ..., |M-1|
        dim = M + 1
        # |hat 0> = (1/sqrt(M)) sum_{y=0}^{M-1} |y>
        hat0 = np.zeros(dim, dtype=np.float64)
        hat0[1:] = 1.0 / math.sqrt(M)
        e_bot = np.zeros(dim, dtype=np.float64)
        e_bot[0] = 1.0
        # StdDecomp swaps |bot> <-> |hat 0> and is identity on their orthogonal complement:
        # StdDecomp = I - |bot><bot| - |hat0><hat0| + |bot><hat0| + |hat0><bot|
        StdDecomp = (
            np.eye(dim)
            - np.outer(e_bot, e_bot)
            - np.outer(hat0, hat0)
            + np.outer(e_bot, hat0)
            + np.outer(hat0, e_bot)
        )
        # Choose a valid balanced character chi(eta, y) in {+1, -1} with chi(eta, 0) = +1
        # and nonzero target y* = 1 (matrix index 2) having s = chi(eta, y*) = -1:
        # indices 1..M represent y = 0..M-1; set even y -> +1, odd y -> -1.
        ph = np.ones(dim, dtype=np.float64)
        ph[0] = 1.0  # O_ph |bot> = |bot>
        for y in range(M):
            ph[1 + y] = 1.0 if (y % 2 == 0) else -1.0
        O_ph = np.diag(ph)
        O_c = StdDecomp @ O_ph @ StdDecomp
        assert np.max(np.abs(O_c.T @ O_c - np.eye(dim))) < 1e-12
        # Singleton target R = {y* = 1} -> matrix index 2
        row = O_c[2, :].copy()
        row[2] = 0.0
        sv_num = float(np.linalg.svd(row.reshape(1, -1), compute_uv=False)[0])
        p = 1.0 / M
        sv_exact = math.sqrt(6.0 * p - 9.0 * p * p)
        diff = abs(sv_num - sv_exact)
        print(
            f"  M={M:3d}: SVD={sv_num:.14f}, sqrt(6p-9p^2)={sv_exact:.14f}, "
            f"|diff|={diff:.2e}, sv/sqrt(p)={sv_num/math.sqrt(p):.12f}"
        )
        assert diff < 1e-13


# =============================================================================
# 3. Exact PQSB-segwit & PQSB-legacy parameters (including zero-key corrections)
# =============================================================================
def segwit_alpha(D_list, mu=1):
    h = len(D_list)
    ps, ds = [], []
    for D in D_list:
        pD, dD, _ = compute_pD_and_DeltaD(D)
        ps.append(pD)
        ds.append(dD)
    main = mu * math.prod(ps)
    exc = 0.0
    for ell in range(1, h + 1):
        exc += math.perm(h, ell) * math.prod(ps[: ell - 1]) * ds[ell - 1]
    return main + exc, main, exc


def legacy_r_variant_upper_bound(t_list, r: int) -> int:
    """
    Exact integer direction-correct UPPER BOUND M_leg(r) on the number of valid
    variant tuples in Mall(pk, tau) for ANY reachable r-spend transcript (disjoint or overlapping).
    """
    t1, t2, t3 = t_list
    m_scal = r * r * (2 * r - 1) * (3 * r - 2)
    m_sub = (
        math.comb(t1 * r, t1)
        * math.comb((t1 + t2) * r - t1, t2)
        * math.comb((t1 + t2 + t3) * r - t1 - t2, t3)
    )
    return m_scal * m_sub


def legacy_params_calc(name, D_list, t_list, K, N_list):
    ps, ds, a_list = [], [], []
    for D in D_list:
        pD, dD, _ = compute_pD_and_DeltaD(D)
        pD_prev, _, _ = compute_pD_and_DeltaD(D - 1)
        ps.append(pD)
        ds.append(dD)
        a_list.append(pD - pD_prev)
    alpha = math.prod(p + d for p, d in zip(ps, ds))
    beta = -math.log2(alpha)

    g = [0, t_list[0], t_list[0] + t_list[1]]
    m = [math.comb(K - g[i], t_list[i]) for i in range(3)]

    theta_0 = [N_list[i] * a_list[i] for i in range(4)]
    theta_sub = [1.0 - (1.0 - theta_0[i + 1]) ** m[i] for i in range(3)]
    theta_all = theta_0[0] * math.prod(theta_sub)
    Q0 = 1.0 / theta_all

    gamma_i = [
        N_list[i + 1] * (1.0 - (1.0 - a_list[i + 1]) ** m[i]) / theta_sub[i]
        for i in range(3)
    ]
    gamma_indep = math.prod(gamma_i)

    if t_list == (4, 4, 4):
        Ls = [L_omega(D - 28) for D in D_list]
        delta = 0.0
        for i in range(1, 4):
            for j in range(i + 1, 4):
                delta += (4 * N_list[i] * N_list[j] * (2 * (Ls[i] + Ls[j]) + 1)) / Q_ORDER
        gamma_full = (
            gamma_indep
            / (1.0 - delta)
            * ((1.0 - a_list[1]) ** (-2))
            * ((1.0 - a_list[2]) ** (-(m[1] - 1)))
            * ((1.0 - a_list[3]) ** (-(m[2] - 1)))
        )
        theta_real_lb = (1.0 - delta) * theta_all
        xi = Q0 / (1.0 - delta)
    else:
        delta = 0.0
        gamma_full = gamma_indep
        theta_real_lb = theta_all
        xi = Q0

    # Zero-key additive error (Espresso Sec 5.2.6, line 875):
    # eps_zk <= 2/q + sum_{i=1}^3 2*N_i*(m_i + 1) / (q * theta_real)
    eps_zk = 2.0 / Q_ORDER + sum(
        2.0 * N_list[i + 1] * (m[i] + 1) / (Q_ORDER * theta_real_lb) for i in range(3)
    )

    N_sc = sum(N_list)
    E = 3 * K + N_sc
    chi_min = min(exact_bucketed_chi(Ni, max(D_list)) for Ni in N_list)
    return {
        "name": name, "D_list": D_list, "t_list": t_list, "K": K, "N_list": N_list,
        "N_sc": N_sc, "E": E, "beta": beta, "alpha": alpha, "Q0": Q0, "xi": xi,
        "gamma_indep": gamma_indep, "gamma_full": gamma_full, "delta": delta,
        "chi_min": chi_min, "eps_zk": eps_zk,
    }


# =============================================================================
# 4. Proved QROM Bounds: Theorem 1 (decoupling) & Theorem 2 (hash chains)
# =============================================================================
def proved_delta_dec(Q: float, r: int, eta: int, mu_T: float, mu_max: float = None):
    """Exact Theorem 1 decoupling distance upper bound."""
    if mu_max is None:
        mu_max = mu_T
    two_eta = 2.0 ** eta
    term_s1 = 4.0 * r * Q * math.sqrt(mu_T / two_eta)
    term_s2 = 2.0 * Q * math.sqrt(r * max(0.0, mu_T - 1.0) / two_eta)
    term_coll = (0.5 * r * (r + 1) * (mu_max ** 2) - r * mu_max) / two_eta
    return term_s1 + term_s2 + term_coll, term_s1, term_s2, term_coll


def proved_thm2_first_prop(Q_c: float, L_max: int, p_pre: float, p_hid: float, eps_coll_int: float, p_rej: float):
    """Theorem 2(1a) First-proposal coupling (exact on fixed H_com; tight for small p_rej)."""
    a = (math.sqrt(6.0) * (Q_c + L_max - 1) + 1.0) * math.sqrt(p_pre)
    b = (2.0 * Q_c + 1.0) * math.sqrt(p_hid)
    return (a + b) ** 2 + eps_coll_int + p_rej


def proved_thm2_chebyshev(
    Q_c: float, L_max: int, p_pre: float, p_hid: float, eps_coll_int: float,
    p_acc: float, eps_cross: float, delta: float = 0.01
):
    """Theorem 2(1b) Fixed-oracle resampling via fresh-oracle variance coupling + Chebyshev."""
    a = (math.sqrt(6.0) * (Q_c + L_max - 1) + 1.0) * math.sqrt(p_pre)
    b = (2.0 * Q_c + 1.0) * math.sqrt(p_hid)
    bad_H = eps_cross / ((delta * p_acc) ** 2)
    return bad_H + ((a + b) ** 2 + eps_coll_int) / ((1.0 - delta) * p_acc)


def solve_Q_half_thm2_add(L_max: int, p_pre: float, p_hid: float, add_err: float, mult: float = 1.0, target=0.5):
    """Solve mult * ((sqrt(6)*(Q_c+L_max-1)+1)*sqrt(p_pre) + (2*Q_c+1)*sqrt(p_hid))^2 + add_err = target."""
    rem = (target - add_err) / mult
    if rem <= 0.0:
        return 0.0
    rhs = math.sqrt(rem)
    slope = math.sqrt(6.0 * p_pre) + 2.0 * math.sqrt(p_hid)
    const = (math.sqrt(6.0) * (L_max - 1) + 1.0) * math.sqrt(p_pre) + math.sqrt(p_hid)
    return max(0.0, (rhs - const) / slope)


def solve_Q_half_var(beta: float, target=0.5):
    return (math.sqrt(target * (2.0 ** beta)) - 1.0) / math.sqrt(6.0)


def main():
    check_remark1_singular_value()
    print()

    chi_sw_113 = exact_bucketed_chi(113, 59)
    chi_sw_99 = exact_bucketed_chi(99, 59)
    chi_sw_97 = exact_bucketed_chi(97, 59)
    print("=== Exact Bucketed Scalar Conditional Min-Entropy chi ===")
    print(f"  PQSB-segwit N=113, D=59: chi = {chi_sw_113:.4f} bits (Espresso: 244.99)")
    print(f"  PQSB-segwit N=99,  D=59: chi = {chi_sw_99:.4f} bits")
    print(f"  PQSB-segwit N=97,  D=59: chi = {chi_sw_97:.4f} bits")
    print()

    # External MC point estimate from Espresso Sec 5.4.2 (60,000 trials): 0.3274 (95% CI [0.3236, 0.3312])
    P_TOT_SW_POINT = 0.3274
    P_TOT_SW_CI_LO = 0.3236
    # Empirical SegWit r=2 loss from SegWit two-spend empirical sample (1,000 exact pairs): 18.6700 +/- 0.0276 mean, 20.550 worst
    SEGWIT_R2_MEAN_LOSS = 18.6700
    SEGWIT_R2_WORST_LOSS = 20.550

    gamma_sw = 1.0 / (1.0 - 16.0 / Q_ORDER)  # (1 - 2h/q)^(-1) = 1 + 2^-251.9

    segwit_configs = []
    for name, D1 in [("PQSB-segwit 80b", 56), ("PQSB-segwit 88b", 55), ("PQSB-segwit 96b", 54)]:
        D_list = [D1] + [59] * 7
        alpha, _, _ = segwit_alpha(D_list, mu=1)
        beta = -math.log2(alpha)
        a_list = [compute_pD_and_DeltaD(D)[0] - compute_pD_and_DeltaD(D - 1)[0] for D in D_list]
        Q_nonce_pt = 1.0 / (P_TOT_SW_POINT * math.perm(113, 8) * math.prod(a_list))
        Q_nonce_lo = 1.0 / (P_TOT_SW_CI_LO * math.perm(113, 8) * math.prod(a_list))
        eps_int = math.comb(113, 2) / (2.0 ** 256)
        p_rej = math.comb(113, 2) / (2.0 ** 160) + eps_int
        segwit_configs.append({
            "name": name, "beta": beta, "alpha": alpha, "Q_pt": Q_nonce_pt, "Q_lo": Q_nonce_lo,
            "gamma": gamma_sw, "N": 113, "E": 226, "L_max": 2, "chi": chi_sw_113,
            "p_pre": 113.0 / (2.0 ** 160), "p_hid": 113.0 / (2.0 ** chi_sw_113),
            "eps_coll_int": eps_int, "p_rej": p_rej,
            "eps_cross": (113 ** 2) / (2.0 ** chi_sw_113) + (113 ** 2) / (2.0 ** 256),
        })

    legacy_configs = [
        legacy_params_calc("PQSB-legacy 124b (4,4,4)", (56, 56, 56, 56), (4, 4, 4), 206, (30, 37, 40, 43)),
        legacy_params_calc("PQSB-legacy 132b prim (4,4,4)", (55, 56, 56, 56), (4, 4, 4), 222, (48, 26, 26, 27)),
        legacy_params_calc("PQSB-legacy 132b alt (3,4,5)", (56, 56, 56, 55), (3, 4, 5), 220, (30, 30, 20, 50)),
        legacy_params_calc("PQSB-legacy 140b (3,4,5)", (56, 56, 55, 55), (3, 4, 5), 230, (28, 29, 30, 28)),
    ]

    print("=== Exact Legacy Parameters, Zero-Key Error, & Fixed-Oracle Chebyshev Rejection ===")
    for cfg in legacy_configs:
        N_sc, K = cfg["N_sc"], cfg["K"]
        N_list = cfg["N_list"]
        N_com = N_sc + K
        # Within-lock cross-list scalar root collision upper bound s_in = sum_{i<j} N_i*N_j * 2^-chi_min
        s_in = sum(N_list[i] * N_list[j] for i in range(4) for j in range(i + 1, 4)) * (2.0 ** -cfg["chi_min"])
        # Cross-proposal input collision upper bound (all hash inputs are >= chi_min or 256-bit)
        eps_cross = (N_sc ** 2) / (2.0 ** cfg["chi_min"]) + (5 * K * K) / (2.0 ** 256)
        eps_coll_int = s_in + math.comb(3 * K, 2) * (2.0 ** -256)
        eps_coll_tot = math.comb(N_com, 2) * (2.0 ** -160) + eps_coll_int
        # Strict DER filtering (any 1-byte hashtype: <= 12 * 2^-40 per 20-byte commitment)
        p_rej_der = N_com * 12.0 * (2.0 ** -40) + eps_coll_tot
        p_acc_der = 1.0 - p_rej_der
        bad_H_der = eps_cross / ((1e-3 * p_acc_der) ** 2)
        # Global 0x30 first-byte filtering
        p_acc_30 = ((255.0 / 256.0) ** N_com) - eps_coll_tot
        bad_H_30 = eps_cross / ((0.01 * p_acc_30) ** 2)
        cfg["s_in"] = s_in
        cfg["eps_cross"] = eps_cross
        cfg["p_acc_der"] = p_acc_der
        cfg["p_acc_30"] = p_acc_30
        cfg["eps_coll_int"] = eps_coll_int
        cfg["p_rej_dup"] = eps_coll_tot
        print(
            f"  {cfg['name']:30s}: beta={cfg['beta']:.4f}, E={cfg['E']}, log2(xi)={math.log2(cfg['xi']):.4f}, "
            f"Gamma={cfg['gamma_full']:.4f}, chi_min={cfg['chi_min']:.4f}, log2(eps_zk)={math.log2(cfg['eps_zk']):.1f}"
        )
        print(
            f"     Chebyshev fixed-H: log2(eps_cross)={math.log2(eps_cross):.1f} | "
            f"strict-DER mult={1/(0.999*p_acc_der):.4f} (bad_H=2^{math.log2(bad_H_der):.1f}) | "
            f"0x30 mult={1/(0.99*p_acc_30):.3f} (bad_H=2^{math.log2(bad_H_30):.1f})"
        )
    print()

    # Exact integer Legacy r=2 upper bounds
    M_124_r2 = legacy_r_variant_upper_bound((4, 4, 4), 2)
    M_140_r2 = legacy_r_variant_upper_bound((3, 4, 5), 2)
    print("=== Exact Integer Legacy r=2 Direction-Correct Upper Bounds M_leg(2) ===")
    print(f"  Legacy 124b (4,4,4): M_leg(2) = {M_124_r2:,d} -> log2 = {math.log2(M_124_r2):.6f} b -> beta_2 = {legacy_configs[0]['beta'] - math.log2(M_124_r2):.4f} b")
    print(f"  Legacy 140b (3,4,5): M_leg(2) = {M_140_r2:,d} -> log2 = {math.log2(M_140_r2):.6f} b -> beta_2 = {legacy_configs[3]['beta'] - math.log2(M_140_r2):.4f} b")
    print()

    # =========================================================================
    # Table 1: In-Flight QROM vs ROM (Theorem 3)
    # =========================================================================
    print("=== TABLE 1: In-Flight QROM vs ROM (Independent Aggregated-Label QROM) ===")
    hdr = (
        f"{'Scheme':38s} | {'ROM b':>6s} | {'Q_var':>6s} | {'Q_full':>6s} | "
        f"{'d_dec(256)':>10s} | {'d_dec(60)':>9s} | {'Base term':>10s} | {'Grover 1ms':>10s}"
    )
    print(hdr)
    print("-" * len(hdr))

    def print_inflight_row(label, beta, r, mu_T, gamma, eps_zk, base_fn):
        Q_var = solve_Q_half_var(beta)
        lo, hi = 0.0, Q_var
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            v_term = ((math.sqrt(6.0) * mid + 1.0) ** 2) * (2.0 ** (-beta))
            d_term, _, _, _ = proved_delta_dec(mid, r, 256, mu_T)
            c_term = (gamma ** r) * base_fn(mid) + r * eps_zk
            if v_term + d_term + c_term <= 0.5:
                lo = mid
            else:
                hi = mid
        Q_full = lo
        d256, _, _, _ = proved_delta_dec(Q_var, r, 256, mu_T)
        d60, _, _, _ = proved_delta_dec(Q_var, r, 60, mu_T)
        c_at = (gamma ** r) * base_fn(Q_var) + r * eps_zk
        grover_days = (math.pi / 4.0) * (2.0 ** (beta / 2.0)) * 1e-3 / 86400.0
        print(
            f"{label:38s} | {beta:6.2f} | {math.log2(Q_var):6.2f} | {math.log2(Q_full):6.2f} | "
            f"{math.log2(d256):10.2f} | {math.log2(d60):+9.2f} | {math.log2(c_at):10.2f} | {grover_days:9.2e}d"
        )

    for cfg in segwit_configs:
        bf = lambda q, c=cfg: proved_thm2_first_prop(q, c["L_max"], c["p_pre"], c["p_hid"], c["eps_coll_int"], c["p_rej"])
        print_inflight_row(cfg["name"] + " (r=1, CI_lo xi)", cfg["beta"], 1, cfg["Q_lo"], cfg["gamma"], 0.0, bf)

    for cfg in legacy_configs:
        N_sc, K = cfg["N_sc"], cfg["K"]
        p_pre = (N_sc + K) / (2.0 ** 160)
        p_hid = max(N_sc / (2.0 ** cfg["chi_min"]), (2 * K) / (2.0 ** 256))
        # Strict-DER Chebyshev bound (mult ~ 1.001)
        bf_der = lambda q, pp=p_pre, ph=p_hid, c=cfg: proved_thm2_chebyshev(
            q, 3, pp, ph, c["eps_coll_int"], c["p_acc_der"], c["eps_cross"], delta=1e-3
        )
        print_inflight_row(cfg["name"] + " (r=1, DER)", cfg["beta"], 1, cfg["xi"], cfg["gamma_full"], cfg["eps_zk"], bf_der)

    # Legacy 124b r=1 under global 0x30 filtering check
    cfg124 = legacy_configs[0]
    p_pre124 = (cfg124["N_sc"] + cfg124["K"]) / (2.0 ** 160)
    p_hid124 = max(cfg124["N_sc"] / (2.0 ** cfg124["chi_min"]), (2 * cfg124["K"]) / (2.0 ** 256))
    bf_30 = lambda q: proved_thm2_chebyshev(q, 3, p_pre124, p_hid124, cfg124["eps_coll_int"], cfg124["p_acc_30"], cfg124["eps_cross"], delta=0.01)
    print_inflight_row("PQSB-legacy 124b (r=1, 0x30 filter)", cfg124["beta"], 1, cfg124["xi"], cfg124["gamma_full"], cfg124["eps_zk"], bf_30)

    # Legacy r=2 proved worst-case upper bound (exact integer M_leg(2))
    for idx, M_r2, lbl in [(0, M_124_r2, "PQSB-legacy 124b (r=2, proved UB)"), (3, M_140_r2, "PQSB-legacy 140b (r=2, proved UB)")]:
        cfg = legacy_configs[idx]
        p_pre = (cfg["N_sc"] + cfg["K"]) / (2.0 ** 160)
        p_hid = max(cfg["N_sc"] / (2.0 ** cfg["chi_min"]), (2 * cfg["K"]) / (2.0 ** 256))
        bf_der = lambda q, pp=p_pre, ph=p_hid, c=cfg: proved_thm2_chebyshev(
            q, 3, pp, ph, c["eps_coll_int"], c["p_acc_der"], c["eps_cross"], delta=1e-3
        )
        print_inflight_row(lbl, cfg["beta"] - math.log2(M_r2), 2, cfg["xi"], cfg["gamma_full"], cfg["eps_zk"], bf_der)

    # SegWit r=2 empirical 1,000-pair sample-mean & worst-case illustrations (SegWit two-spend empirical sample)
    for cfg in segwit_configs:
        bf = lambda q, c=cfg: proved_thm2_first_prop(q, c["L_max"], c["p_pre"], c["p_hid"], c["eps_coll_int"], c["p_rej"])
        print_inflight_row(cfg["name"] + " (r=2, 1k-pair mean*)", cfg["beta"] - SEGWIT_R2_MEAN_LOSS, 2, cfg["Q_lo"], cfg["gamma"], 0.0, bf)
    bf0 = lambda q: proved_thm2_first_prop(q, 2, segwit_configs[0]["p_pre"], segwit_configs[0]["p_hid"], segwit_configs[0]["eps_coll_int"], segwit_configs[0]["p_rej"])
    print_inflight_row("PQSB-segwit 80b (r=2, 1k worst*)", segwit_configs[0]["beta"] - SEGWIT_R2_WORST_LOSS, 2, segwit_configs[0]["Q_lo"], segwit_configs[0]["gamma"], 0.0, bf0)

    print()
    d256_62, s1_62, s2_62, sc_62 = proved_delta_dec(2.0 ** 62, 1, 256, cfg124["xi"])
    d60_62, s1_60, s2_60, sc_60 = proved_delta_dec(2.0 ** 62, 1, 60, cfg124["xi"])
    print("=== Explicit delta_dec Upper Bound at Q = 2^62 (Legacy 124b, r=1, xi=2^27.57) ===")
    print(f"  eta=256: UB = 2^{math.log2(d256_62):.2f} (Phase1=2^{math.log2(s1_62):.2f}, Phase2=2^{math.log2(s2_62):.2f}, Coll=2^{math.log2(sc_62):.2f})")
    print(f"  eta=60:  UB = 2^{math.log2(d60_62):+.2f} (vacuous > 1; Phase1=2^{math.log2(s1_60):+.2f}, Phase2=2^{math.log2(s2_60):+.2f}, Coll=2^{math.log2(sc_60):.2f})")
    print()

    # =========================================================================
    # Table 2: At-Rest (r=0) Single-User & Multi-User (Exact Merged-Node Collisions!)
    # =========================================================================
    print("=== TABLE 2: At-Rest (r=0) QROM Thresholds (Exact Merged-Node Collisions & Per-Lock Rej) ===")
    U_vals = [1, 100, 1000, 10000, 1000000]
    hdr_b = f"{'Scheme (links E, targets M_pre, b)':40s} | {'ROM U=1':>7s} | " + " | ".join(f"U={u:>7d}" for u in U_vals)
    print(hdr_b)
    print("-" * len(hdr_b))

    # Each row: (label, L_max, N_com, b_com, N_int256, M_pre, b_pre, p_hid_1,
    #            N_sc_root, chi_sc, N_aux_root, p_rej_dup_1, cheb_U1_params)
    # where cheb_U1_params = (p_acc, eps_cross, delta) or None (if first-proposal additive)
    def merged_coll_U(U, N_com, b_com, N_int256, N_sc_root, chi_sc, N_aux_root, s_in_1=0.0, cross_layer_256=False):
        # Collision probability UPPER BOUND across U independent locks (no cross-user rejection):
        # 1. Scalar root collisions: within-lock cross-list (U * s_in_1) + cross-lock (C(U,2)*N_sc^2*2^-chi)
        scalar_root_coll = U * s_in_1 + math.comb(U, 2) * (N_sc_root ** 2) * (2.0 ** -chi_sc)
        # 2. All non-root and 32-byte auxiliary-root node collisions (no double counting):
        if cross_layer_256:
            tot_256 = U * (N_com + N_int256 + N_aux_root)
            nonroot_coll = math.comb(tot_256, 2) * (2.0 ** -256)
        else:
            nonroot_coll = math.comb(U * N_com, 2) * (2.0 ** -b_com)
            tot_256 = U * (N_int256 + N_aux_root)
            nonroot_coll += math.comb(tot_256, 2) * (2.0 ** -256)
        return scalar_root_coll + nonroot_coll

    at_rest_rows = [
        # (label, L_max, N_com, b_com, N_int256, M_pre, b_pre, p_hid_1,
        #  N_sc_root, chi_sc, N_aux_root, s_in_1, p_rej_dup_1, cl256, cheb)
        ("PQSB-segwit H160 (N=113, E=226, b=160)", 2, 113, 160, 113, 113, 160,
         113.0 * (2.0 ** -chi_sw_113), 113, chi_sw_113, 0, 0.0, segwit_configs[0]["p_rej"], False, None),
        ("PQSB-legacy 124b (E=768, M=356, DER*)", 3, 356, 160, 2*206, 356, 160,
         150.0 * (2.0 ** -legacy_configs[0]["chi_min"]), 150, legacy_configs[0]["chi_min"], 206,
         legacy_configs[0]["s_in"], legacy_configs[0]["p_rej_dup"], False,
         (legacy_configs[0]["p_acc_der"], legacy_configs[0]["eps_cross"], 1e-3)),
        ("PQSB-legacy 124b (E=768, 0x30 filter*)", 3, 356, 160, 2*206, 356, 160,
         150.0 * (2.0 ** -legacy_configs[0]["chi_min"]), 150, legacy_configs[0]["chi_min"], 206,
         legacy_configs[0]["s_in"], legacy_configs[0]["p_rej_dup"], False,
         (legacy_configs[0]["p_acc_30"], legacy_configs[0]["eps_cross"], 0.01)),
        ("PQSB-legacy 132b prim (E=793, M=349)", 3, 349, 160, 2*222, 349, 160,
         127.0 * (2.0 ** -legacy_configs[1]["chi_min"]), 127, legacy_configs[1]["chi_min"], 222,
         legacy_configs[1]["s_in"], legacy_configs[1]["p_rej_dup"], False,
         (legacy_configs[1]["p_acc_der"], legacy_configs[1]["eps_cross"], 1e-3)),
        ("PQSB-legacy 132b alt (E=790, M=350)", 3, 350, 160, 2*220, 350, 160,
         130.0 * (2.0 ** -legacy_configs[2]["chi_min"]), 130, legacy_configs[2]["chi_min"], 220,
         legacy_configs[2]["s_in"], legacy_configs[2]["p_rej_dup"], False,
         (legacy_configs[2]["p_acc_der"], legacy_configs[2]["eps_cross"], 1e-3)),
        ("PQSB-legacy 140b (E=805, M=345)", 3, 345, 160, 2*230, 345, 160,
         115.0 * (2.0 ** -legacy_configs[3]["chi_min"]), 115, legacy_configs[3]["chi_min"], 230,
         legacy_configs[3]["s_in"], legacy_configs[3]["p_rej_dup"], False,
         (legacy_configs[3]["p_acc_der"], legacy_configs[3]["eps_cross"], 1e-3)),
        ("PQSB-segwit H256 (N=99, E=198, bkt)", 2, 99, 256, 99, 198, 256,
         99.0 * (2.0 ** -chi_sw_99) + 99.0 * (2.0 ** -256), 99, chi_sw_99, 0, 0.0,
         math.comb(198, 2) * (2.0 ** -256), True, None),
        ("PQSB-segwit SHA256^2 (N=97, E=194)", 2, 97, 256, 97, 194, 256,
         97.0 * (2.0 ** -chi_sw_97) + 97.0 * (2.0 ** -256), 97, chi_sw_97, 0, 0.0,
         math.comb(194, 2) * (2.0 ** -256), True, None),
        ("PQSB-segwit H256 + 256b salt (E=198)", 2, 99, 256, 99, 198, 256,
         198.0 * (2.0 ** -256), 99, 256.0, 0, 0.0, math.comb(198, 2) * (2.0 ** -256), True, None),
        ("PQSB-legacy 140b b=256 (M=1035, bkt)", 3, 345, 256, 2*230, 1035, 256,
         115.0 * (2.0 ** -legacy_configs[3]["chi_min"]) + 690.0 * (2.0 ** -256), 115,
         legacy_configs[3]["chi_min"], 230, legacy_configs[3]["s_in"],
         legacy_configs[3]["s_in"] + math.comb(1035, 2) * (2.0 ** -256), True, None),
        ("PQSB-legacy 140b b=256 (M=1035, salt)", 3, 345, 256, 2*230, 1035, 256,
         (115 + 690) * (2.0 ** -256), 115, 256.0, 230,
         sum(legacy_configs[3]["N_list"][i] * legacy_configs[3]["N_list"][j] for i in range(4) for j in range(i + 1, 4)) * (2.0 ** -256),
         math.comb(1035, 2) * (2.0 ** -256), True, None),
    ]

    for row in at_rest_rows:
        (label, L_max, N_com, b_com, N_int256, M_pre, b_pre, p_hid_1,
         N_sc_root, chi_sc, N_aux_root, s_in_1, p_rej_dup_1, cl256, cheb) = row
        rom_q = 0.5 / (M_pre * (2.0 ** -b_pre) + p_hid_1) - 1.0
        q_cols = []
        for U in U_vals:
            p_pre_U = U * M_pre * (2.0 ** -b_pre)
            p_hid_U = U * p_hid_1
            if U == 1 and cheb is not None:
                p_acc, eps_cross, dlt = cheb
                eps_int_1 = s_in_1 + math.comb(N_int256 + N_aux_root, 2) * (2.0 ** -256)
                add_err = eps_cross / ((dlt * p_acc) ** 2) + eps_int_1 / ((1.0 - dlt) * p_acc)
                mult = 1.0 / ((1.0 - dlt) * p_acc)
                Q_sol = solve_Q_half_thm2_add(L_max, p_pre_U, p_hid_U, add_err, mult=mult)
            else:
                coll_U = merged_coll_U(U, N_com, b_com, N_int256, N_sc_root, chi_sc, N_aux_root, s_in_1, cl256)
                add_err = coll_U + U * p_rej_dup_1
                Q_sol = solve_Q_half_thm2_add(L_max, p_pre_U, p_hid_U, add_err, mult=1.0)
            if "0x30 filter" in label and U > 1:
                q_cols.append(f"{'n/a*':>9s}")
            else:
                q_cols.append(f"{math.log2(Q_sol):9.2f}")
        print(f"{label:40s} | {math.log2(rom_q):7.2f} | " + " | ".join(q_cols))


if __name__ == "__main__":
    main()
