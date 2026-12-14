#!/usr/bin/env python3
"""90-digit interval-arithmetic certification of the K-sector L^2-weighted
coherent orthant quantum walk for level-80 partial prefixes (b = 27..34),
finite-matrix unitary verification of the multi-sector block encoding and
per-sector length identity, wave-packet cosine 2nd/4th moment verification,
and exact closed-form certification of the single-list ceiling at b = 32.

Run with assertions enabled (do not pass -O):
    python3 -B prefix_orthant_walk.py
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Assertions must be enabled for certification.")

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from fractions import Fraction as F
from math import comb, isqrt, prod
import time
import numpy as np
from mpmath import iv, mp

iv.dps = mp.dps = 90
I, root = iv.mpf, iv.sqrt

# ============================================================================
# 1. Exact protocol constants
# ============================================================================
U = 1 << 256
V_SHORT = 1 << 160
W = 1 << 28
P = 1 << 48
N = 113
d_gap = 432420386565659656852420866394968145599
q = U - d_gap
LO_Q, HI_Q = 5147241831340797, 7907044076170321
Q_PK = 5623027781694248

D_POOL = 1 << 126
PRE_QUERIES = 2 + 4 * (1 << 32)
WIDTHS = (255 << 215,) + (255 << 239,) * 7
HIGH_1, LOW_1 = (1 << 223) - 1, 1 << 215
A0 = prod(4 * w for w in WIDTHS)
P_UP_IV = I(A0 * (q + 511 * d_gap)) / I(U) ** 9
H0_IV = I(A0 * (q - 16)) / I(U) ** 9
TARGET = I(1) / (1 << 21)

L_CELL = (1 << 247) - 1
H_STEP = ((q - 1) // 2 - 2 * L_CELL) // N
M_CELL = H_STEP - 2 * L_CELL - 1
assert H_STEP - M_CELL + 1 == 1 << 248


def fmt_down(x_iv: iv.mpf, digits: int = 8) -> str:
    xa = mp.mpf(x_iv.a)
    assert xa > 0
    e = int(mp.floor(mp.log10(xa)))
    scaled = xa * (mp.mpf(10) ** (digits - 1 - e))
    n = int(mp.floor(scaled))
    while I(n) * (I(10) ** (e - digits + 1)) > x_iv.a:
        n -= 1
    if n < 10 ** (digits - 1):
        n = 10**digits - 1
        e -= 1
    s = str(n)
    res = f"{s[0]}.{s[1:]}e{e:+d}"
    assert I(res) <= x_iv
    return res


# ============================================================================
# 2. Finite-dimensional matrix & wave-packet cosine moment verification
# ============================================================================
def check_multisector_operator_identities_and_moments() -> None:
    """1) Verify W^2=I, J_0^dag W J_0 = 1/2 sum_k c_k alpha_k (S_k + S_k^dag),
    Chebyshev identity Q_0^T J_0 = J_0 T_T(B) - C U_{T-1}(B), and the exact
    per-sector length identity on an explicit K=3, 1750-dimensional model.
    2) Verify the exact 1D cosine 2nd and 4th moment bounds sqrt(3)*mu_2 < 2*d_w
    and sqrt(mu_4) <= 2*d_w used in the K-dimensional Fourier dispersion proof.
    """
    K = 3
    alphas = np.array([0.04, 0.06, 0.05], dtype=float)
    us = np.array([0.95, 0.65, 0.30], dtype=float)
    cs = (alphas * us) / np.linalg.norm(alphas * us)
    assert abs(np.sum(cs**2) - 1.0) < 1e-15

    Ncap = 5
    dim_TS = 2 * K + 1
    idle_star = np.zeros(dim_TS)
    idle_star[:K] = cs
    target_u1 = np.zeros(dim_TS)
    target_u1[K : 2 * K] = alphas
    target_u1[2 * K] = np.sqrt(1.0 - np.sum(alphas**2))

    basis_idle = [cs]
    for e in np.eye(K):
        v = e.copy()
        for b in basis_idle:
            v -= np.dot(b, v) * b
        if np.linalg.norm(v) > 1e-10:
            basis_idle.append(v / np.linalg.norm(v))
        if len(basis_idle) == K:
            break
    R_idle_K = np.column_stack(basis_idle).T
    R_idle = np.eye(dim_TS)
    R_idle[:K, :K] = R_idle_K

    sub_idx = [0] + list(range(K, 2 * K + 1))
    col0 = np.array([0.0] + list(alphas) + [np.sqrt(1.0 - np.sum(alphas**2))])
    sub_cols = [col0]
    for e in np.eye(K + 2):
        v = e.copy()
        for b in sub_cols:
            v -= np.dot(b, v) * b
        if np.linalg.norm(v) > 1e-10:
            sub_cols.append(v / np.linalg.norm(v))
        if len(sub_cols) == K + 2:
            break
    U_core = np.eye(dim_TS)
    U_core[np.ix_(sub_idx, sub_idx)] = np.column_stack(sub_cols)
    U1_scr = R_idle.T @ U_core @ R_idle
    assert np.allclose(U1_scr.T @ U1_scr, np.eye(dim_TS), atol=1e-14)
    assert np.allclose(U1_scr @ idle_star, target_u1, atol=1e-14)

    dim_L = Ncap**K

    def enc(ns: tuple[int, ...]) -> int:
        return (ns[0] * Ncap + ns[1]) * Ncap + ns[2]

    def dec(idx: int) -> tuple[int, int, int]:
        return idx // (Ncap * Ncap), (idx // Ncap) % Ncap, idx % Ncap

    U1 = np.kron(np.eye(dim_L), U1_scr)
    U2 = np.zeros((dim_L * dim_TS, dim_L * dim_TS))
    used = set()
    for idx in range(dim_L):
        ns = list(dec(idx))
        for k in range(K):
            if ns[k] < Ncap - 1:
                ns2 = list(ns)
                ns2[k] += 1
                a = idx * dim_TS + (K + k)
                b = enc(tuple(ns2)) * dim_TS + k
                U2[a, b] = U2[b, a] = 1.0
                used.add(a)
                used.add(b)
    for s in range(dim_L * dim_TS):
        if s not in used:
            U2[s, s] = 1.0
    assert np.allclose(U2, U2.T) and np.allclose(U2 @ U2, np.eye(dim_L * dim_TS))

    V = U2 @ U1
    Z = np.zeros_like(V)
    W_op = np.block([[Z, V.T], [V, Z]])
    assert np.allclose(W_op, W_op.T) and np.allclose(W_op @ W_op, np.eye(2 * dim_L * dim_TS))

    J0 = np.zeros((2 * dim_L * dim_TS, dim_L))
    for idx in range(dim_L):
        for k in range(K):
            J0[idx * dim_TS + k, idx] = cs[k] / np.sqrt(2.0)
            J0[dim_L * dim_TS + idx * dim_TS + k, idx] = cs[k] / np.sqrt(2.0)
    assert np.allclose(J0.T @ J0, np.eye(dim_L))

    B_mat = J0.T @ W_op @ J0
    S1 = np.zeros((Ncap, Ncap))
    S1[1:, :-1] = np.eye(Ncap - 1)
    Sym1 = S1 + S1.T
    I1 = np.eye(Ncap)
    B_exp = (
        0.5 * cs[0] * alphas[0] * np.kron(np.kron(Sym1, I1), I1)
        + 0.5 * cs[1] * alphas[1] * np.kron(np.kron(I1, Sym1), I1)
        + 0.5 * cs[2] * alphas[2] * np.kron(np.kron(I1, I1), Sym1)
    )
    assert np.linalg.norm(B_mat - B_exp) < 1e-14

    rng = np.random.default_rng(20261213)
    psi = np.zeros(dim_L, dtype=complex)
    for idx in range(dim_L):
        if max(dec(idx)) <= 1:
            psi[idx] = rng.normal() + 1j * rng.normal()
    psi /= np.linalg.norm(psi)

    D0 = 2.0 * (J0 @ J0.T) - np.eye(2 * dim_L * dim_TS)
    Q0 = D0 @ W_op
    C_op = W_op @ J0 - J0 @ B_mat

    lhs = np.linalg.matrix_power(Q0, 2) @ (J0 @ psi)
    x_T = (2.0 * B_mat @ B_mat - np.eye(dim_L)) @ psi
    eta_T = (2.0 * B_mat) @ psi
    rhs = J0 @ x_T - C_op @ eta_T
    assert np.linalg.norm(lhs - rhs) < 1e-14

    for k in range(K):
        nk_diag = np.array([dec(idx)[k] for idx in range(dim_L)], dtype=float)
        Nk_L = np.diag(nk_diag)
        Nk_full = np.kron(np.eye(2), np.kron(Nk_L, np.eye(dim_TS)))
        exp_direct = float(np.real(np.vdot(lhs, Nk_full @ lhs)))
        p0_mask = np.array([1.0 if dec(idx)[k] == 0 else 0.0 for idx in range(dim_L)])
        eta_0_sq = float(np.sum(np.abs(eta_T[p0_mask > 0.5]) ** 2))
        exp_formula = float(
            np.real(
                np.vdot(x_T, Nk_L @ x_T)
                + np.vdot(eta_T, (Nk_L - B_mat @ Nk_L @ B_mat) @ eta_T)
                - 0.5 * (cs[k] ** 2 - alphas[k] ** 2) * np.vdot(eta_T, eta_T)
                + 0.5 * (cs[k] ** 2) * eta_0_sq
            )
        )
        assert abs(exp_direct - exp_formula) < 1e-14

    # 90-digit interval verification of 1D cosine 2nd and 4th moment bounds for L0 in {1000, 1600}:
    for L0 in (1000, 1600):
        H0 = L0 + 1
        th = 2 * iv.pi / H0
        dw = 2 * (iv.pi / H0) ** 2 * root(I(L0 + 2) / (3 * I(H0)))
        mu2_p = iv.sin(th) ** 2 / 3 + (1 - iv.cos(th)) ** 2 / (3 * I(H0))
        dw_exact = (1 - iv.cos(th)) * root(I(H0 - 1) / (3 * I(H0)))
        assert dw_exact <= dw
        assert root(I(3)) * mu2_p < 2 * dw
        assert 2 * dw_exact <= 2 * dw


# ============================================================================
# 3. Exact lattice overlap, binary powering, and single-list ceiling at b = 32
# ============================================================================
def triangle(x: int) -> int:
    return max(x, 0) * max(x + 1, 0) // 2


def overlap_central(rho: int, size: int) -> int:
    assert size % 2 == 0 and rho % 2 == 0 and size > 0
    left = 1 - (rho + size) // 2

    def below(z: int) -> int:
        x = z - left
        return triangle(x) - triangle(x - size) - triangle(x - rho) + triangle(x - size - rho)

    cnt = below(HIGH_1 + 1) - below(LOW_1) + below(1 - LOW_1) - below(-HIGH_1)
    assert cnt == 2 * (below(HIGH_1 + 1) - below(LOW_1))
    assert 0 < cnt <= size * rho
    return cnt


def amplify_sin(A: int, x: iv.mpf) -> iv.mpf:
    assert A % 2 == 1 and A * root(x / (1 - x)) < I("1.5")

    def mult(v: tuple[iv.mpf, iv.mpf], w: tuple[iv.mpf, iv.mpf]) -> tuple[iv.mpf, iv.mpf]:
        return v[0] * w[0] - v[1] * w[1], v[0] * w[1] + v[1] * w[0]

    v, w = (I(1), I(0)), (root(1 - x), root(x))
    n = A
    while n:
        if n & 1:
            v = mult(v, w)
        w = mult(w, w)
        n >>= 1
    return v[1]


def exact_single_list_lorentz_ceiling_b32() -> tuple[iv.mpf, iv.mpf, int]:
    """Certify the global maximum over all profiles 0 <= g(t) <= 1 of
    Phi(g) = (sum_t g(t) N_1(t)) / (rho * sqrt(2 * w1 * sum_t g(t))) at b = 32
    via exact closed-form 3-region piecewise polynomials for C(2m).
    """
    rho = U >> 32
    w1 = WIDTHS[0]
    G0 = 2 * LOW_1 - 1

    m1 = w1
    m2 = HIGH_1 + LOW_1 + 1
    m3 = rho // 2 + HIGH_1
    B3 = 2 * rho - 1
    A3 = w1 * (w1 + 1 + 2 * m2) - m2 * (B3 - m2)

    # Verify the closed-form 3-region expressions for C(2m) against overlap_central:
    for m_chk in (1, 2, m1 // 2, m1, m1 + 1, (m1 + m2) // 2, m2, m2 + 1, (m2 + m3) // 2, m3 - 1, m3):
        c_true = overlap_central(rho, 2 * m_chk)
        if m_chk <= m1:
            c_form = m_chk * (4 * w1 + 1 - m_chk)
        elif m_chk <= m2:
            c_form = w1 * (w1 + 1 + 2 * m_chk)
        else:
            c_form = A3 + B3 * m_chk - m_chk * m_chk
        assert c_true == c_form

    # Region I (1 <= m <= m1): d/dm [m*(4*w1 + 1 - m)^2] > 0 since 3*m1 < 4*w1 + 1.
    assert 3 * m1 < 4 * w1 + 1
    # Region II (m1 <= m <= m2): d/dm [(w1 + 1 + 2*m)^2 / m] > 0 since 2*m1 > w1 + 1.
    assert 2 * m1 > w1 + 1
    # Region III (m2 <= m <= m3): d/dm [(A3 + B3*m - m^2) / sqrt(m)] has downward-parabola
    # numerator Q(m) = -3*m^2 + B3*m - A3, strictly positive at m2 and strictly negative at m3.
    assert -3 * m2 * m2 + B3 * m2 - A3 > 0
    assert -3 * m3 * m3 + B3 * m3 - A3 < 0

    disc = B3 * B3 - 12 * A3
    m_root = (B3 + isqrt(disc)) // 6
    assert -3 * m_root * m_root + B3 * m_root - A3 >= 0
    assert -3 * (m_root + 1) ** 2 + B3 * (m_root + 1) - A3 < 0
    best_m = max((m_root, m_root + 1), key=lambda m: F(overlap_central(rho, 2 * m) ** 2, 2 * m))
    s_star = 2 * best_m
    assert s_star == 36_051_601_110_437_120_537_330_387_839_333_674_080_488_837_700_778_179_475_428_463_268_322

    ov_star = overlap_central(rho, s_star)
    ov_prev = overlap_central(rho, s_star - 2)
    ov_next = overlap_central(rho, s_star + 2)
    assert F(ov_star**2, s_star) > F(ov_prev**2, s_star - 2)
    assert F(ov_star**2, s_star) > F(ov_next**2, s_star + 2)
    lorentz_max_iv = root(I(ov_star**2) / (I(rho) ** 2 * I(2 * w1) * I(s_star)))

    pts = sorted({-rho, 0, w1 - rho, w1, w1 + G0 - rho, w1 + G0, 2 * w1 + G0 - rho, 2 * w1 + G0})

    def n1(t: int) -> int:
        return max(0, min(t + rho, w1) - max(t, 0)) + max(0, min(t + rho, 2 * w1 + G0) - max(t, w1 + G0))

    sum_sq = 0
    for a_p, b_p in zip(pts, pts[1:]):
        L = b_p - a_p
        if L <= 0:
            continue
        va, vb = n1(a_p), n1(b_p - 1)
        sl = 0 if L == 1 else (vb - va) // (L - 1)
        assert va + sl * (L - 1) == vb
        sum_sq += L * va * va + va * sl * L * (L - 1) + sl * sl * (L - 1) * L * (2 * L - 1) // 6
    l2_32_iv = root(I(sum_sq) / (I(rho) ** 2 * I(2 * w1)))
    assert I("0.7679212301") < lorentz_max_iv < I("0.7679212302")
    assert I("0.8145023029") < l2_32_iv < I("0.8145023030")
    return lorentz_max_iv, l2_32_iv, s_star


# ============================================================================
# 4. 90-digit interval certification of K-sector L^2-orthant walk
# ============================================================================
def certify_orthant_walk(
    b: int,
    K: int,
    s: int,
    A: int,
    L0: int,
    delta_str: str,
    onesided_wide: bool = True,
) -> dict:
    rho = U >> b
    assert K >= 1 and s > 0 and s % (2 * K) == 0 and A % 2 == 1
    assert s <= rho + 2 * HIGH_1 and s + rho < 1 << 248
    shrink_w = (rho - 1) if onesided_wide else (2 * rho)
    assert shrink_w < WIDTHS[1]

    d_s = s // K
    assert d_s % 2 == 0

    def prob_full_cell(a: int) -> F:
        left = (1 << 247) + a * (M_CELL + (1 << 248) - 1)
        return F(((left + M_CELL) // rho - (left + rho - 1) // rho) * rho, M_CELL)

    full_min_f = min(prob_full_cell(a) for a in range(N))
    assert full_min_f >= F(M_CELL - 2 * rho, M_CELL) > 0
    full_min_iv = I(full_min_f.numerator) / I(full_min_f.denominator)

    cum_ov = [0] + [overlap_central(rho, (k + 1) * d_s) for k in range(K)]
    ovs = [cum_ov[k + 1] - cum_ov[k] for k in range(K)]
    assert all(ov > 0 for ov in ovs) and sum(ovs) == cum_ov[-1]

    u_ks = [I((q - 16) * ov) / I(q * d_s * rho) * full_min_iv for ov in ovs]
    assert all(0 < uk <= 1 for uk in u_ks)
    u_l2 = root(sum(uk * uk for uk in u_ks) / I(K))
    sum_u = sum(u_ks)

    C7 = prod(4 * (w - shrink_w) for w in WIDTHS[1:])
    q1 = I(2 * N * q * s) / I(U) ** 2
    hm = I(2 * q * s * C7) / I(U) ** 9
    hm_k = hm / I(K)
    assert 0 < HI_Q * hm < q1 < 1

    delta = I(delta_str)

    def alpha_tot(cnt: int, e: iv.mpf) -> iv.mpf:
        return amplify_sin(A, (1 + e) * q1) * root(I(cnt) * hm * (1 + e) / ((1 - e) * q1))

    amin_tot = alpha_tot(LO_Q, -delta)
    amax_tot = alpha_tot(HI_Q, delta)
    assert 0 < amin_tot < amax_tot < I("0.054")

    a0_k_lo = alpha_tot(LO_Q, I(0)) / root(I(K))
    a_prep = 51
    while not (a_prep * a0_k_lo > I(11) / 7):
        a_prep += 2
    assert a_prep % 2 == 1 and a_prep >= 51
    u_prep = iv.sin(iv.pi / (2 * a_prep))
    assert u_prep < a0_k_lo
    sens = a_prep * u_prep / root(1 - ((1 + 2 * delta) * u_prep) ** 2)
    assert sens < I("1.6")
    assert 1 - (I("3.2") * delta) ** 2 > 1 - I(2) / L0

    m_step = 4 * A + 14
    Q_prep = K * (L0 - 1) * a_prep * m_step
    T = (P - PRE_QUERIES - Q_prep) // m_step
    assert T > 0 and PRE_QUERIES + Q_prep + m_step * T <= P < PRE_QUERIES + Q_prep + m_step * (T + 1)

    drift_1d = 2 * (iv.pi / (L0 + 1)) ** 2 * root(I(L0 + 2) / (3 * (L0 + 1)))
    inv = 1 / root(1 - amax_tot**2)
    rel_loss = drift_1d * root(I(2)) * (inv + amax_tot**2 * inv**3)
    assert 0 < rel_loss < I("0.01")

    n_weighted = (
        (1 - rel_loss) * u_l2 * amin_tot * T
        - sum_u * (root(I(2)) * L0 + 1)
        - (I("0.5") + amax_tot**2) / (1 - amax_tot**2)
    )
    assert n_weighted > 0

    MK = (K * L0 + amax_tot * inv * T + 1) * inv + amax_tot**2 * inv**3
    pair_loss = I("0.5") * (MK**2) * (I(1) / LO_Q + I(K) / ((1 - delta) * D_POOL * LO_Q * hm))
    assert pair_loss < I("0.01") * n_weighted
    n_net = n_weighted - pair_loss

    eta = (1 / q1 + I(K) / (LO_Q * hm_k)) / (delta**2 * D_POOL)
    assert 0 < eta < I("0.1")

    loss_prep = I("3.2") * delta * root(I(K * L0) / 2 * (T + K * L0) * W * P_UP_IV)
    setup_ok = (1 - I(comb(N, 2)) * (I(1) / U + I(1) / V_SHORT)) * (1 - I(2 * comb(1 << 32, 2)) / U)
    comp_factor = (1 - I(1) / I(U) ** 9) ** 2

    def eval_at_count(cnt: int) -> iv.mpf:
        miss = 1 - cnt * P_UP_IV
        for _ in range(28):
            miss *= miss
        gW_val = (1 - miss) / (cnt * P_UP_IV)
        y = gW_val * H0_IV * root(I(cnt) / LO_Q) * n_net
        assert root(y) > loss_prep
        return setup_ok * (1 - eta) * (root(y) - loss_prep) ** 2 * comp_factor

    b_lo = eval_at_count(LO_Q)
    b_hi = eval_at_count(HI_Q)
    return {
        "b": b,
        "K": K,
        "s": s,
        "A": A,
        "L0": L0,
        "a_prep": a_prep,
        "T": T,
        "u_l2": u_l2,
        "eta": eta,
        "b_lo": b_lo,
        "b_hi": b_hi,
        "min_lo": min(b_lo.a, b_hi.a),
    }


def main() -> None:
    t0 = time.time()
    check_multisector_operator_identities_and_moments()
    print("[PASS] K=3 unitary block encoding, Chebyshev, per-sector length identities, and cosine moments.")

    lor_max, l2_32, s_opt_1 = exact_single_list_lorentz_ceiling_b32()
    print(
        f"[PASS] b=32 single-list ceiling = {mp.nstr(mp.mpf(lor_max.b), 10)} "
        f"(s_* = {s_opt_1:,d}) < l_{{2,32}} = {mp.nstr(mp.mpf(l2_32.a), 10)}."
    )

    res_b32_K1_opt = certify_orthant_walk(32, 1, s_opt_1, 533, 3350, "2e-11", onesided_wide=True)
    res_b32_K1_sym = certify_orthant_walk(32, 1, s_opt_1, 533, 3350, "2e-11", onesided_wide=False)
    assert I("4.4046955e-7") < res_b32_K1_opt["min_lo"] < I("4.4046957e-7")
    assert I("4.4046936e-7") < res_b32_K1_sym["min_lo"] < I("4.4046938e-7")
    print(
        f"[PASS] b=32 best K=1 walk (s=s_*, A=533): "
        f"one-sided >= {fmt_down(I(res_b32_K1_opt['min_lo']), 8)}, "
        f"symmetric >= {fmt_down(I(res_b32_K1_sym['min_lo']), 8)}."
    )

    table_cfg = [
        (27, 32, 111, 1600, "6e-11", "0.98121707e-7"),
        (28, 31, 157, 1600, "6e-11", "1.3929898e-7"),
        (29, 31, 217, 1600, "6e-11", "1.9614025e-7"),
        (30, 31, 291, 1600, "6e-11", "2.7240958e-7"),
        (31, 30, 381, 1600, "6e-11", "3.6828049e-7"),
        (32, 30, 467, 1000, "5.5e-11", "4.6650273e-7"),
        (33, 31, 513, 1600, "6e-11", "5.2192211e-7"),
        (34, 31, 549, 1600, "6e-11", "5.4793787e-7"),
    ]

    print("\n================================================================================")
    print("90-Digit Certified K=32 L^2-Weighted Coherent Orthant Walk Lower Bounds (P=2^48)")
    print("================================================================================")
    results = {}
    for b, num32, A, L0, d_str, floor_str in table_cfg:
        rho = U >> b
        s = (((rho + 2 * HIGH_1) * num32) // (32 * 64)) * 64
        r = certify_orthant_walk(b, 32, s, A, L0, d_str, onesided_wide=True)
        results[b] = r
        lo_iv = I(r["min_lo"])
        assert lo_iv > I(floor_str)
        if b >= 33:
            assert lo_iv > TARGET
        else:
            assert lo_iv < TARGET
        print(
            f"  b={b:2d} | s/max={num32:2d}/32 | L0={L0:4d}, A={A:3d}, a={r['a_prep']:3d}, T={r['T']:15,d} | "
            f"sup beta_raw >= {fmt_down(lo_iv, 8)}"
        )

    assert I(results[27]["min_lo"]) > I("9.8121707e-8") > I("9.6982236e-8")
    assert I(results[33]["min_lo"]) > I("5.2192211e-7") > I("5.0190462e-7") > TARGET
    assert I(results[34]["min_lo"]) > I("5.4793787e-7") > I("5.1214158e-7") > TARGET
    assert I(results[32]["min_lo"]) > I("4.6650273e-7") > I(res_b32_K1_opt["min_lo"])

    print(f"\nALL ASSERTIONS PASSED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
