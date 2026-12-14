#!/usr/bin/env python3
"""
Nonce Randomness and Remark 3 Reproduction:
  1. First-principles reproduction of Espresso Remark 3's 4 numbers (64/72/80/88b) + 96b ratio (0.91x).
  2. Random-start sequential enumeration attack advantage curve & threshold eta* for eta = 30..60 bits,
     comparing linear upward scan vs cyclic wrap-around vs Espresso's naive eps_rho = Q*E[T]/2^eta.

Run with: python3 -I code/nonce_window_analysis.py
"""

import math

# Exact secp256k1 parameters (Espresso Appendix A)
P_CURVE = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
Q_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
LEN_R = 21
LEN_Q_MINUS_R = 33


def L_omega(omega: int) -> int:
    return 0 if omega < 1 else (1 << (8 * omega - 1)) - 1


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


def pD_DeltaD(D: int):
    L = L_omega(D - 7 - LEN_R)
    p_D = (4 * L) / Q_ORDER
    L_p = L_omega(D - 7 - LEN_Q_MINUS_R)
    K_D = J_D = 0
    for w1 in range(1, 34):
        for w2 in range(1, 34):
            if w1 + w2 <= D - 7:
                nw2 = n_omega(w2)
                K_D += n_omega(w1) * nw2
                J_D += n_prime_omega(w1) * nw2
    Delta_D = (4 * L_p) / Q_ORDER + (256 * (16 * K_D + 48 * J_D)) / (Q_ORDER ** 2)
    return p_D, Delta_D, L


def segwit_113_params(D1: int, p_tot: float = 0.3274):
    """Exact parameters for 113-commitment AllBlCllllf 422 (h=8, c=3, mu=1)."""
    D_list = [D1] + [59] * 7
    h = 8
    ps, ds, a_list = [], [], []
    for D in D_list:
        pD, dD, _ = pD_DeltaD(D)
        pDm1, _, _ = pD_DeltaD(D - 1)
        ps.append(pD)
        ds.append(dD)
        a_list.append(pD - pDm1)
    alpha_main = math.prod(ps)
    alpha_exc = sum(math.perm(h, ell) * math.prod(ps[: ell - 1]) * ds[ell - 1] for ell in range(1, h + 1))
    alpha = alpha_main + alpha_exc
    theta = p_tot * math.perm(113, 8) * math.prod(a_list)
    return alpha, alpha_main, theta


def remark3_ratio(alpha: float, theta: float, h: int = 8, c: float = 4.0 / 3.0):
    """
    Remark 3 near-collision attack with predictable first nonce (rho = 0):
      Q = 2 * c^(-h/2) * alpha^(-1/2)
      Pr[win] = (1 - 1/e) * theta * (1 - c/4)^h
      Ratio = Pr[win] / (Q * alpha) = (1 - 1/e) * (theta / (2 * alpha^(1/2))) * (sqrt(c) * (1 - c/4))^h
    At c = 4/3 (exact optimum maximizing sqrt(c)*(1 - c/4)):
      sqrt(c)*(1 - c/4) = 4 / (3*sqrt(3)).
    """
    Q = 2.0 * (c ** (-h / 2.0)) * (alpha ** -0.5)
    p_hit_first = theta
    p_cond = (1.0 - c / 4.0) ** h
    p_pair = 1.0 - math.exp(-1.0)
    pr_win = p_pair * p_hit_first * p_cond
    ratio = pr_win / (Q * alpha)
    return Q, pr_win, ratio, math.log2(ratio)


def random_start_p_hit(theta: float, eta: int, mode: str = "linear_worst") -> float:
    """
    Exact probability that a chosen target nonce rho* is the signer's winning nonce
    when the signer picks starting offset rho_0 ~ Unif({0, ..., 2^eta - 1}) and scans sequentially:
      - mode == 'linear_worst': linear upward scan rho_0, rho_0 + 1, ... without wrap;
        optimal target rho* = 2^eta - 1 (or 2^eta) is hit with probability:
          Pr[rho_win = rho*] = (1 / 2^eta) * sum_{k=0}^{2^eta - 1} (1 - theta)^k * theta
                             = (1 - (1 - theta)^(2^eta)) / 2^eta.
      - mode == 'cyclic': cyclic wrap-around mod 2^eta (assuming at least one passing nonce in cycle);
        by exact translation invariance on Z_{2^eta}:
          Pr[rho_win = rho*] = (1 - (1 - theta)^(2^eta)) / 2^eta  (identical exact expression!).
        (Note: conditional on cycle having >=1 passing nonce, exact prob is 1/2^eta for every rho*.)
    """
    n = 2.0 ** eta
    # Stable computation of 1 - (1 - theta)^n = -expm1(n * log1p(-theta))
    x = n * math.log1p(-theta)
    if x < -700.0:
        num = 1.0
    else:
        num = -math.expm1(x)
    return num / n


def main():
    levels = [
        (64, 58),
        (72, 57),
        (80, 56),
        (88, 55),
        (96, 54),
    ]
    h = 8
    print("=== PART 1: First-Principles Reproduction of Espresso Remark 3 (N=113, h=8, mu=1) ===")
    print(f"Constant check: (4/(3*sqrt(3)))^8 = {(4.0/(3.0*math.sqrt(3.0)))**8:.8f} (log2 = {8*math.log2(4/(3*math.sqrt(3))):.4f} b)")
    print(f"Full prefactor (1-1/e)/2 * (4/(3*sqrt(3)))^8: log2 = {math.log2((1-math.exp(-1))/2) + 8*math.log2(4/(3*math.sqrt(3))):.4f} b\n")

    hdr = f"{'Level':>5s} | {'D1':>2s} | {'-log2(a)':>8s} | {'-log2(th)':>9s} | {'log2(Q)':>7s} | {'Gain (bits)':>11s} | {'Ratio':>10s} | {'Paper Remark 3':>14s}"
    print(hdr)
    print("-" * len(hdr))
    paper_ref = {64: "+15.9 b", 72: "+11.9 b", 80: "+7.9 b", 88: "+3.9 b", 96: "0.91x (-0.14b)"}
    level_data = []
    for lv, D1 in levels:
        alpha, alpha_main, theta = segwit_113_params(D1, p_tot=0.3274)
        Q, pr_win, ratio, gain_b = remark3_ratio(alpha, theta, h=h)
        level_data.append((lv, D1, alpha, theta, Q, ratio, gain_b))
        print(
            f"{lv:5d} | {D1:2d} | {-math.log2(alpha):8.4f} | {-math.log2(theta):9.4f} | "
            f"{math.log2(Q):7.2f} | {gain_b:+11.4f} | {ratio:10.4f}x | {paper_ref[lv]:>14s}"
        )

    # Check sensitivity to p_tot in 95% CI [0.3236, 0.3312] and using alpha_main vs full alpha
    print("\nSensitivity check (p_tot CI [0.3236, 0.3312] & alpha_main vs full alpha):")
    for lv, D1 in levels:
        a_lo, am_lo, th_lo = segwit_113_params(D1, p_tot=0.3236)
        a_hi, _, th_hi = segwit_113_params(D1, p_tot=0.3312)
        _, _, r_lo, g_lo = remark3_ratio(a_lo, th_lo)
        _, _, r_hi, g_hi = remark3_ratio(a_hi, th_hi)
        _, _, r_m, g_m = remark3_ratio(am_lo, segwit_113_params(D1, 0.3274)[2])
        print(f"  Level {lv:2d}: CI gain [{g_lo:+.3f}, {g_hi:+.3f}] b (ratio [{r_lo:.3f}x, {r_hi:.3f}x]) | alpha_main only: {g_m:+.3f} b ({r_m:.3f}x)")

    # Part 2: Random starting offset eta = 30..60 advantage curve & exact thresholds eta*
    print("\n=== PART 2: Random-Start Sequential Enumeration Advantage Curve (eta = 30..60) ===")
    print("Ratio R(eta) = Pr[win]/(Q*alpha) for Remark-3 near-collision attack with rho_0 ~ Unif([0, 2^eta)).")
    print("At optimal target rho* = 2^eta - 1 (linear scan) or any rho* (cyclic wrap),")
    print("Pr[rho_win = rho*] = (1 - (1 - theta)^(2^eta)) / 2^eta, replacing theta in Remark 3.\n")

    etas = [0, 20, 25, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 55, 60]
    hdr2 = f"{'eta':>4s} | " + " | ".join(f"L{lv} log2(R)" for lv, *_ in level_data) + " | L88 naive eps_rho (Q=2^44)"
    print(hdr2)
    print("-" * len(hdr2))
    pref = (1.0 - math.exp(-1.0)) * 0.5 * ((4.0 / (3.0 * math.sqrt(3.0))) ** h)
    for eta in etas:
        cols = []
        for lv, D1, alpha, theta, Q, _, _ in level_data:
            p_hit = theta if eta == 0 else random_start_p_hit(theta, eta)
            R = pref * p_hit / math.sqrt(alpha)
            cols.append(f"{math.log2(R):+11.3f}")
        # Compare naive eps_rho = Q * E[T] / 2^eta at L88 with Q = Q_attack(L88) ~ 2^44.69
        th88 = level_data[3][3]
        Q88 = level_data[3][4]
        naive_log2 = math.log2(Q88) - math.log2(th88) - eta
        print(f"{eta:4d} | " + " | ".join(cols) + f" | 2^{naive_log2:+6.2f}")

    print("\n=== Exact Thresholds eta* (where Remark-3 ratio R(eta) <= 1, i.e., beats bound by <= 0 bits) ===")
    print("And safety margin at eta = 60 bits (locktime + sequence):\n")
    for lv, D1, alpha, theta, Q, ratio0, gain0 in level_data:
        # Exact continuous eta* solving pref * (1 - (1-theta)^(2^eta)) / (2^eta * sqrt(alpha)) = 1
        if ratio0 <= 1.0:
            eta_star = 0.0
        else:
            lo, hi = 0.0, 64.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                n = 2.0 ** mid
                x = n * math.log1p(-theta)
                p_hit = (1.0 if x < -700 else -math.expm1(x)) / n
                if pref * p_hit / math.sqrt(alpha) > 1.0:
                    lo = mid
                else:
                    hi = mid
            eta_star = hi
        # Asymptotic formula eta*_asym = beta/2 + log2(pref) (exact once 2^eta >> 1/theta)
        beta = -math.log2(alpha)
        eta_asym = 0.5 * beta + math.log2(pref)
        # Value at eta = 60
        p60 = random_start_p_hit(theta, 60)
        R60 = pref * p60 / math.sqrt(alpha)
        # Also compare naive eps_rho = Q*E[T]/2^60 at Q = 2^(beta/2) and Q = 2^(beta - 1)
        naive_at_Qatt = math.log2(Q) - math.log2(theta) - 60.0
        print(
            f"  Level {lv:2d} (log2 E[T]={-math.log2(theta):5.2f}): "
            f"eta* = {eta_star:5.2f} b (asym={eta_asym:5.2f} b) | "
            f"at eta=60: log2(R) = {math.log2(R60):+6.2f} b (margin {-math.log2(R60):5.2f} b below 1x) | "
            f"naive Q*E[T]/2^60 = 2^{naive_at_Qatt:+6.2f}"
        )


if __name__ == "__main__":
    main()
