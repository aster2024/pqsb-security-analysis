#!/usr/bin/env python3
"""80-digit interval-arithmetic and 2^-512 exact-rational certification for
end-to-end outsourced win upper bounds and integer pre-salt cutoffs P_max at
level 80 with 52 public bits per scalar, for both the private 88-bit
conservative signer and the full-scalar signer.

Run with assertions enabled (do not pass -O):
    python3 -B prefix_fullwin.py
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Assertions must be enabled for certification.")

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb, factorial, isqrt, perm, prod
import time
from mpmath import iv, mp

iv.dps = mp.dps = 80
D, sq, sin, cos, exp, log = iv.mpf, iv.sqrt, iv.sin, iv.cos, iv.exp, iv.log

# ============================================================================
# 1. Exact protocol constants (Section 2 of the paper)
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
LO_Q = 5147241831340797
HI_Q = 7907044076170321
TARGET_F = F(1, 1 << 21)
TARGET = D(1) / (1 << 21)
WALK_WIN_LB = D("5.7411343e-7")


def high_byte(v: int) -> int:
    return (1 << (8 * v - 1)) - 1 if v > 0 else 0


WIRE_80 = (56,) + (59,) * 7
ELL_LO_80 = tuple(1 << (8 * (di - 28) - 9) for di in WIRE_80)
L_HI_80 = tuple(high_byte(di - 28) for di in WIRE_80)
WIDTH_80 = tuple(L_HI_80[i] - ELL_LO_80[i] + 1 for i in range(8))
A0_INT = prod(4 * w for w in WIDTH_80)

P_UP_F = F(A0_INT * (q + 511 * d), U**9)
P_1_F = F(A0_INT * (U + 1022 * d), U**9)
H0_F = F(A0_INT * (q - 16), U**9)

L_CELL = high_byte(31)
H_STEP = ((q - 1) // 2 - 2 * L_CELL) // N
M_CELL = H_STEP - 2 * L_CELL - 1


def f2iv(x: F) -> iv.mpf:
    return D(x.numerator) / D(x.denominator)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def fmt_up(x_iv: iv.mpf, digits: int = 8) -> str:
    """Format upper endpoint rounded strictly upward to `digits` sig figs."""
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


def exact_hcp_b(b_priv: int) -> F:
    rho = 1 << (256 - b_priv)
    assert q > 16 * rho + 9 * d and all(w > 2 * rho for w in WIDTH_80)
    return F((q - 16 * rho - 9 * d) * prod(4 * (w - 2 * rho) for w in WIDTH_80), U**9)


def exact_gamma_b(b_priv: int) -> F:
    rho = 1 << (256 - b_priv)
    occ = 0
    for a in range(N):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        occ += (right // rho) - (left // rho) + 1
    return F(occ, M_CELL)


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


E_STAR_F = compute_exceptional_exact()
p_iv = f2iv(P_UP_F)
p1_iv = f2iv(P_1_F)
h0_iv = f2iv(H0_F)
e_star_iv = f2iv(E_STAR_F)
t0_iv = D(A0_INT) / D(q) ** 8


def delta_iv(P_val: int) -> iv.mpf:
    b_col = D(99 * P_val + 36) / D(U)
    return 9216 * P_val / sq(D(U)) + D(4 + 64 * (4 * P_val) ** 4) / D(U) + 32 * P_val * sq(b_col)


def gW_iv(x: iv.mpf) -> iv.mpf:
    return (1 - exp(W80 * log(1 - x))) / x


# ============================================================================
# 2. Exact 1034-piece 52-bit spectral curve builder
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


def build_52bit_cbar() -> tuple[list[int], list[iv.mpf]]:
    hist = [0] * N
    for r in range(112):
        for a in range(111):
            for b in range(104):
                y = r - a + b - 2
                if 0 <= y < N:
                    hist[r + (r >= y)] += 1
    cap_A = max(hist) * 10926 * 10611 * (N - 10)
    assert cap_A == 106182803938536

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

    M = 256 * N
    tab_cell = sine_table(M)
    coeff = [ceil_div(bessel_trunc_F(F(1), j).numerator * G_GRID, bessel_trunc_F(F(1), j).denominator) for j in range(11)]
    c0 = coeff[0]
    bins52 = defaultdict(int)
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
            b = tab_cell[(kj * 127 * two_N) % M] + 2
            c = tab_cell[(kj * 14) % M] + 2
            f = min(G_GRID, (G_GRID * b + two_N * a - 1) // (two_N * a)) if a else G_GRID
            den = c_pi_14 * kj
            s_tot += coeff[j] * min(G_GRID, (f * c * M_1e10 + den - 1) // den)
        mk = c0 + (2 * s_tot + G_GRID - 1) // G_GRID + 200
        bins52[(mk + 10**8 - 1) // 10**8] += wal_arr[k]

    quad, lin, wide4, wide2 = D(0), D(0), D(0), D(0)
    threshold, r0 = D("2.5"), D(".60")
    for k in range(1, 208):
        x = iv.pi * 127 * k / (256 * N)
        er = D(".000761") * k + D("1e-10")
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
            term = (r ** (l - 1) * l * N * B_arr[l - 1] / (N - l)) ** 2 * second
            grp[(l & -l).bit_length() - 1] += term
            if l == 1:
                w0, tau, L_val = r * mu, D(1), term * r**2
            else:
                w0, tau, L_val = r ** (l - 1) * B_arr[l], D(".25"), term
                zv = [r ** (l - 1) * sq(second) ** j * mu ** (l - j) for j in range(2, l + 1)]
                res += sum(comb(l, j) * u for j, u in enumerate(zv, 2)) * max(((l - j + 1) * u).b for j, u in enumerate(zv, 2))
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

    cuts = sorted(
        {LO_Q + (HI_Q - LO_Q) * i // 1024 for i in range(1025)}
        | {n_g * cap_A for n_g, _, _ in GROUPS_SPEC if LO_Q < n_g * cap_A < HI_Q}
    )
    assert len(cuts) - 1 == 1034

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
        av = sq((1 - 2 * v_mat**2 + v_mat**2 * x) / (1 - 2 * v_mat**2 + 2 * v_mat**2 * x))
        return 1 / (2 + v_mat + av)

    cbar52 = []
    for l_ep in cuts[:-1]:
        n_g = max(i for i in bands52 if i * cap_A <= l_ep)
        zv = D(perm(N, 8)) / l_ep - 1
        cbar52.append(Fcost(bands52[n_g] + wide4 * zv**2 + wide2 * zv + fail_g) + D(".013") * (quad * zv**2 + lin * zv + D("6.5") * fail_g))
    return cuts, cbar52


# ============================================================================
# 3. End-to-end outsourced win reductions (256-bit salt, canonical Z_win)
# ============================================================================
def win_coarse_iv(beta_iv: iv.mpf, gamma_iv: iv.mpf, P_val: int = P0, Q_on: int = QON_DEFAULT) -> iv.mpf:
    """One-disclosure win bound for a coarse policy with unopened-scalar atom sum gamma_iv."""
    t_comm = 2 * (P_val + Q_on) + 8
    K_tot = P_val + Q_on + N + 24 * W80 + 85
    delta_0 = D(comb(N, 2)) * (D(1) / D(U) + D(1) / D(V_SHORT))
    alpha = p_iv + e_star_iv
    term_comm = ((sq(D(6)) * (t_comm + 1) + 1) * sq(D(N) / D(V_SHORT)) + (2 * t_comm + 1) * sq(gamma_iv)) ** 2
    term_coll = 8 * ((K_tot + 2) * sq(D(K_tot + 1)) + 1) ** 2 / D(U)
    term_sw = D(128 * K_tot**3) / D(U)
    # Two 256-bit block-replacement hops each contribute 2*P / sqrt(U) = 2*P / 2^128:
    term_amp = (D(4 * P_val) / D(1 << 128) + sq(beta_iv) + (sq(D(6)) * (Q_on + 3) + 1) * sq(alpha)) ** 2
    return delta_0 + term_comm + term_coll + term_sw + term_amp


def win_fullscalar_hybrid_iv(
    beta_cons_iv: iv.mpf,
    b_priv: int,
    P_val: int = P0,
    Q_on: int = QON_DEFAULT,
) -> iv.mpf:
    """Six-game hybrid reduction G0(full) <-> G1(full) <-> G1.5(full) <-> G2(full)
    <-> G2(cons_{b_priv}) <-> G1.5(cons) <-> G1(cons) <-> G0(cons_{b_priv}) with
    all N=113 sixty-byte openings kept programmed during the salted-window decoupling.
    """
    gam_iv = f2iv(exact_gamma_b(b_priv))
    h_bp_f = exact_hcp_b(b_priv)
    coup_iv = f2iv(W80 * HI_Q * (P_UP_F - h_bp_f))
    K_tot = P_val + Q_on + N + 24 * W80 + 85
    sw_iv = D(128 * K_tot**3) / D(U)
    b2_amp = D(4 * P_val) / D(1 << 128)

    p_g0_cons = win_coarse_iv(beta_cons_iv, gam_iv, P_val, Q_on)
    p_g2_cons = (sq(p_g0_cons + sw_iv) + b2_amp) ** 2
    p_g2_full = p_g2_cons + coup_iv
    p_g1_full = (sq(p_g2_full) + b2_amp) ** 2
    return p_g1_full + sw_iv


# ============================================================================
# 4. Pure stdlib exact-rational cross-check on 2^-512 outward grid
# ============================================================================
GRID_R = 1 << 512


def r_up(x: F) -> F:
    return F(-((-x.numerator * GRID_R) // x.denominator), GRID_R)


def r_down(x: F) -> F:
    return F((x.numerator * GRID_R) // x.denominator, GRID_R)


def r_sqrt_up(x: F) -> F:
    assert x >= 0
    num = x.numerator * (GRID_R * GRID_R)
    den = x.denominator
    k = isqrt(num // den)
    return F(k + (k * k * den < num), GRID_R)


def r_sqrt_down(x: F) -> F:
    assert x >= 0
    num = x.numerator * (GRID_R * GRID_R)
    den = x.denominator
    return F(isqrt(num // den), GRID_R)


def r_powW(x: F, upper: bool) -> F:
    op = r_up if upper else r_down
    v = op(1 - x)
    for _ in range(28):
        v = op(v * v)
    return v


def mpf_to_exact_fraction(v) -> F:
    sign, man, exp, _ = mp.mpf(v)._mpf_
    val = -int(man) if sign else int(man)
    return F(val << exp, 1) if exp >= 0 else F(val, 1 << (-exp))


def iv_to_rational_bounds(x_iv: iv.mpf) -> tuple[F, F]:
    """Convert an 80-digit mpmath interval enclosure exactly to dyadic Fractions."""
    flo = mpf_to_exact_fraction(x_iv.a)
    fhi = mpf_to_exact_fraction(x_iv.b)
    assert flo <= fhi
    assert f2iv(flo).a <= x_iv.a <= f2iv(flo).b
    assert f2iv(fhi).a <= x_iv.b <= f2iv(fhi).b
    return flo, fhi


def rational_crosscheck_all(
    cuts: list[int],
    cbar52: list[iv.mpf],
    pmax_priv88: int,
    pmax_full88: int,
) -> tuple[F, F, F, F]:
    """Recompute piece bounds and win reductions in pure stdlib Fractions (both up and down)
    at P = 2^48 and at the adjacent integer cutoffs P_max and P_max + 1.
    """
    cbar_bounds = [iv_to_rational_bounds(cb) for cb in cbar52]
    h88 = exact_hcp_b(88)
    gam88 = exact_gamma_b(88)
    coup88 = W80 * HI_Q * (P_UP_F - h88)
    assert coup88 < F("9.4827938e-17")
    assert gam88 < F("3.0202242e-49")

    t0_f = F(A0_INT, q**8)
    zeta_f = F(45, 10000)
    a_br_f = F("1.256430") / W80
    b_br_f = F("1.256433") / W80
    ell_f = HI_Q * P_UP_F * 511 * d / q

    # Precompute outward upper and lower piece constants for conservative Int_{*,88}:
    pieces_r = []
    for idx, (l_ep, r_ep) in enumerate(zip(cuts[:-1], cuts[1:])):
        cb_lo, cb_hi = cbar_bounds[idx]
        eta_up = r_up(r_sqrt_up(t0_f * r_ep) / (1 - t0_f * r_ep))
        eta_dn = r_down(r_sqrt_down(t0_f * r_ep) / (1 - t0_f * r_ep))
        J_up = 1 + r_up(eta_up * eta_up) + r_up(eta_up * F(73, 100) ** 2 / zeta_f)
        J_dn = 1 + r_down(eta_dn * eta_dn) + r_down(eta_dn * F(73, 100) ** 2 / zeta_f)
        c_up = r_up(cb_hi * F(U, q) + zeta_f / 2 + zeta_f * zeta_f / 2 + eta_up / 8)
        c_dn = r_down(cb_lo * F(U, q) + zeta_f / 2 + zeta_f * zeta_f / 2 + eta_dn / 8)

        if h88 * r_ep < a_br_f:
            xw = h88 * r_ep
            pk_up = r_up(r_sqrt_up(xw) * r_up((1 - r_powW(xw, False)) / xw))
            pk_dn = r_down(r_sqrt_down(xw) * r_down((1 - r_powW(xw, True)) / xw))
        elif h88 * l_ep > b_br_f:
            xw = h88 * l_ep
            pk_up = r_up(r_sqrt_up(xw) * r_up((1 - r_powW(xw, False)) / xw))
            pk_dn = r_down(r_sqrt_down(xw) * r_down((1 - r_powW(xw, True)) / xw))
        else:
            pk_up = r_up(F("0.638174") * r_sqrt_up(F(W80)))
            pk_dn = r_down(F("0.638174") * r_sqrt_down(F(W80)))

        Rq_up = r_up(r_sqrt_up(t0_f / h88) / (1 - t0_f * r_ep))
        Rq_dn = r_down(r_sqrt_down(t0_f / h88) / (1 - t0_f * r_ep))
        den_l_dn = r_sqrt_down(l_ep * h88)
        den_l_up = r_sqrt_up(l_ep * h88)
        pieces_r.append((J_up, J_dn, eta_up, eta_dn, c_up, c_dn, pk_up, pk_dn, Rq_up, Rq_dn, den_l_dn, den_l_up))

    def r_beta_cons88(P_val: int, upper: bool) -> F:
        b_col = F(99 * P_val + 36, U)
        exc_p = 6 * (P_val**2) * E_STAR_F
        if upper:
            del_p = F(9216 * P_val, 1 << 128) + F(4 + 64 * (4 * P_val) ** 4, U) + 32 * P_val * r_sqrt_up(b_col)
            lift_p = P_val * W80 * h88 * (ell_f + r_sqrt_up(2 * ell_f))
            best = F(0)
            for J_up, _, eta_up, _, c_up, _, pk_up, _, Rq_up, _, den_l_dn, _ in pieces_r:
                term = r_up(P_val * h88 * pk_up) * r_up(J_up * (r_up(Rq_up * c_up) + r_up((1 + eta_up * zeta_f) * del_p / den_l_dn)))
                val = term + exc_p + lift_p
                if val > best:
                    best = val
            return best
        else:
            del_p = F(9216 * P_val, 1 << 128) + F(4 + 64 * (4 * P_val) ** 4, U) + 32 * P_val * r_sqrt_down(b_col)
            lift_p = P_val * W80 * h88 * (ell_f + r_sqrt_down(2 * ell_f))
            best = F(0)
            for _, J_dn, _, eta_dn, _, c_dn, _, pk_dn, _, Rq_dn, _, den_l_up in pieces_r:
                term = r_down(P_val * h88 * pk_dn) * r_down(J_dn * (r_down(Rq_dn * c_dn) + r_down((1 + eta_dn * zeta_f) * del_p / den_l_up)))
                val = term + exc_p + lift_p
                if val > best:
                    best = val
            return best

    def r_win_priv88(P_val: int, q_on: int, upper: bool) -> F:
        sq_fn = r_sqrt_up if upper else r_sqrt_down
        beta_v = r_beta_cons88(P_val, upper)
        t = 2 * (P_val + q_on) + 8
        K = P_val + q_on + N + 24 * W80 + 85
        d0 = F(comb(N, 2)) * (F(1, U) + F(1, V_SHORT))
        alpha = P_UP_F + E_STAR_F
        comm = ((sq_fn(F(6)) * (t + 1) + 1) * sq_fn(F(N, V_SHORT)) + (2 * t + 1) * sq_fn(gam88)) ** 2
        coll = F(8, U) * ((K + 2) * sq_fn(F(K + 1)) + 1) ** 2
        sw = F(128 * K**3, U)
        amp = (F(4 * P_val, 1 << 128) + sq_fn(beta_v) + (sq_fn(F(6)) * (q_on + 3) + 1) * sq_fn(alpha)) ** 2
        return d0 + comm + coll + sw + amp

    def r_win_full88(P_val: int, q_on: int, upper: bool) -> F:
        sq_fn = r_sqrt_up if upper else r_sqrt_down
        K = P_val + q_on + N + 24 * W80 + 85
        sw = F(128 * K**3, U)
        b2 = F(4 * P_val, 1 << 128)
        p0 = r_win_priv88(P_val, q_on, upper)
        p2c = (sq_fn(p0 + sw) + b2) ** 2
        return (sq_fn(p2c + coup88) + b2) ** 2 + sw

    w_priv88_0 = r_win_priv88(P0, 0, True)
    w_priv88_20 = r_win_priv88(P0, QON_DEFAULT, True)
    w_full_0 = r_win_full88(P0, 0, True)
    w_full_20 = r_win_full88(P0, QON_DEFAULT, True)
    assert w_priv88_0 < F("6.9547920e-7") and w_full_0 < F("6.9547920e-7")
    assert w_priv88_20 < F("6.9932023e-7") and w_full_20 < F("6.9932023e-7")

    # Independent rational verification of both integer budget cutoffs P_max and P_max + 1:
    assert r_win_priv88(pmax_priv88, QON_DEFAULT, True) <= TARGET_F
    assert r_win_priv88(pmax_priv88 + 1, QON_DEFAULT, False) > TARGET_F
    assert r_win_full88(pmax_full88, QON_DEFAULT, True) <= TARGET_F
    assert r_win_full88(pmax_full88 + 1, QON_DEFAULT, False) > TARGET_F

    return w_priv88_0, w_priv88_20, w_full_0, w_full_20


def main() -> None:
    t0 = time.time()
    cuts, cbar52 = build_52bit_cbar()
    a_br, b_br = D("1.256430") / W80, D("1.256433") / W80
    zeta = D(".0045")
    ell = HI_Q * p_iv * 511 * d / q

    def make_eval_beta52(h_pol_iv: iv.mpf, w_mult_iv: iv.mpf):
        pieces = []
        for idx, (l_ep, r_ep) in enumerate(zip(cuts[:-1], cuts[1:])):
            cb = cbar52[idx]
            eta_r = sq(t0_iv * r_ep) / (1 - t0_iv * r_ep)
            J_r = 1 + eta_r**2 + eta_r * D(".73") ** 2 / zeta
            c_rate = cb * (1 + D(d) / D(q)) + zeta / 2 + zeta**2 / 2 + eta_r / 8
            xw = h_pol_iv * r_ep if h_pol_iv * r_ep < a_br else h_pol_iv * l_ep if h_pol_iv * l_ep > b_br else None
            pk = D(".638174") * sq(D(W80)) if xw is None else sq(xw) * gW_iv(xw)
            Rq = sq(t0_iv / h_pol_iv) / (1 - t0_iv * r_ep)
            pieces.append((l_ep, J_r, eta_r, c_rate, pk, Rq))

        def eval_P(P_val: int) -> iv.mpf:
            assert P_val >= N + 24 * W80 + 85
            del_P = delta_iv(P_val)
            exc_P = 6 * (P_val**2) * e_star_iv
            lift_P = P_val * W80 * w_mult_iv * (ell + sq(2 * ell))
            best = D(0)
            for l_ep, J_r, eta_r, c_rate, pk, Rq in pieces:
                val = P_val * w_mult_iv * pk * J_r * (Rq * c_rate + (1 + eta_r * zeta) * del_P / sq(l_ep * h_pol_iv)) + exc_P + lift_P
                if val.b > best.b:
                    best = val
            return best

        return eval_P

    eval_full_cov = make_eval_beta52(h0_iv, p_iv)
    h88_iv = f2iv(exact_hcp_b(88))
    eval_cons88_cov = make_eval_beta52(h88_iv, h88_iv)

    beta_full_52 = eval_full_cov(P0)
    beta_cons88_52 = eval_cons88_cov(P0)
    assert beta_cons88_52 < D("6.9547919e-7") and beta_full_52 < D("6.9547919e-7")
    assert beta_cons88_52 < beta_full_52

    # 1. Private 88-bit conservative signer bounds:
    gam88_iv = f2iv(exact_gamma_b(88))
    assert gam88_iv < D("3.0202242e-49")
    win_priv88_Q0 = win_coarse_iv(beta_cons88_52, gam88_iv, P0, 0)
    win_priv88_Q20 = win_coarse_iv(beta_cons88_52, gam88_iv, P0, QON_DEFAULT)
    assert win_priv88_Q0 < D("6.9547920e-7")
    assert win_priv88_Q20 < D("6.9932023e-7")

    # 2. Full-scalar interactive outsourced win bounds:
    win_full_88_Q0 = win_fullscalar_hybrid_iv(beta_cons88_52, 88, P0, 0)
    win_full_88_Q20 = win_fullscalar_hybrid_iv(beta_cons88_52, 88, P0, QON_DEFAULT)
    assert win_full_88_Q0 < D("6.9547920e-7")
    assert win_full_88_Q20 < D("6.9932023e-7")

    # Ratios to walk lower bound 5.7411343e-7:
    ratio_Q0 = win_full_88_Q0 / WALK_WIN_LB
    ratio_Q20 = win_full_88_Q20 / WALK_WIN_LB
    assert ratio_Q0 < D("1.211397") and ratio_Q20 < D("1.218088")

    # 3. Verify smaller budgets P <= 5.6e13 (covering P < N + 24*W + 85) via general one-query drift bound:
    P_small = 56_000_000_000_000
    assert P_small > N + 24 * W80 + 85
    beta_gen_small = P_small * (p_iv + D("0.638174") * sq(D(W80) * p_iv * p1_iv)) + 6 * (P_small**2) * e_star_iv
    win_priv88_small = win_coarse_iv(beta_gen_small, gam88_iv, P_small, QON_DEFAULT)
    win_full_small = win_fullscalar_hybrid_iv(beta_gen_small, 88, P_small, QON_DEFAULT)
    assert win_priv88_small < win_full_small < TARGET

    # 4. Exact pre-salt integer budgets P_max at 2^-21 (Q_on <= 2^20):
    def find_pmax(fn_iv) -> int:
        x0, x1 = P_small, P0
        y0 = float(mp.mpf(fn_iv(x0).b) - mp.mpf(TARGET.a))
        y1 = float(mp.mpf(fn_iv(x1).b) - mp.mpf(TARGET.a))
        assert y0 < 0 < y1
        for _ in range(14):
            if abs(x1 - x0) <= 2:
                break
            xn = int(round(x1 - y1 * (x1 - x0) / (y1 - y0)))
            xn = max(min(x0, x1) + 1, min(max(x0, x1) - 1, xn))
            yn = float(mp.mpf(fn_iv(xn).b) - mp.mpf(TARGET.a))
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
        return cand

    pmax_win_priv88 = find_pmax(lambda pv: win_coarse_iv(eval_cons88_cov(pv), gam88_iv, pv, QON_DEFAULT))
    pmax_win_full88 = find_pmax(lambda pv: win_fullscalar_hybrid_iv(eval_cons88_cov(pv), 88, pv, QON_DEFAULT))
    assert pmax_win_priv88 == 191_703_030_166_251
    assert pmax_win_full88 == 191_703_030_128_000

    # 5. Pure stdlib 2^-512 rational cross-check (including piece evaluation and P_max / P_max + 1):
    rw_p0, rw_p20, rw_f0, rw_f20 = rational_crosscheck_all(cuts, cbar52, pmax_win_priv88, pmax_win_full88)

    print("================================================================================")
    print("80-Digit Certified End-to-End Outsourced Win Bounds at Level 80 (52 Public Bits)")
    print("================================================================================")
    print(f"  Full-scalar coverage beta_raw(2^48; 52)           <= {fmt_up(beta_full_52, 8)}")
    print(f"  Private 88-bit Int_{{*,88}} coverage (2^48; 52)    <= {fmt_up(beta_cons88_52, 8)}")
    print(f"  Private 88-bit outsourced win (Q_on = 0)          <= {fmt_up(win_priv88_Q0, 8)}")
    print(f"  Private 88-bit outsourced win (Q_on <= 2^20)      <= {fmt_up(win_priv88_Q20, 8)}")
    print(f"  Full-scalar outsourced win (Q_on = 0)             <= {fmt_up(win_full_88_Q0, 8)}")
    print(f"  Full-scalar outsourced win (Q_on <= 2^20)         <= {fmt_up(win_full_88_Q20, 8)}")
    print(f"  Ratio full-scalar win / walk lower (Q_on=0 / 2^20): < {fmt_up(ratio_Q0, 7)} / < {fmt_up(ratio_Q20, 7)}")
    print(f"  Small-budget check at P=5.6e13 (general formula)  <= {fmt_up(win_full_small, 8)} (< 2^-21)")
    print(f"  Certified P_max (private 88-bit win <= 2^-21)     : {pmax_win_priv88:,d}")
    print(f"  Certified P_max (full-scalar win    <= 2^-21)     : {pmax_win_full88:,d}")
    print(f"  2^-512 rational check: priv88(2^20) < {float(rw_p20):.8e}, full(2^20) < {float(rw_f20):.8e}")
    print(f"\nALL ASSERTIONS PASSED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
