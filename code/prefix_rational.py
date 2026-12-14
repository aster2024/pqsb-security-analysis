#!/usr/bin/env python3
"""Pure Python stdlib exact-rational cross-check (fractions.Fraction + math.isqrt on 2^-512 grid).

Zero external library dependency: independently verifies all exact protocol constants,
Level-set partial-prefix bounds for b = 27..31 (both Cauchy-Schwarz and piecewise upper
Choquet integral), private 52-bit conservative recheck outsourced win bounds, and
52-bit public conservative outsourced win reduction from Theorem 16.
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("Run without -O: assertions are required.")

from fractions import Fraction as F
from itertools import combinations
from math import comb, isqrt, prod

GRID = 1 << 512


def sqrt_up(x: F) -> F:
    x = F(x)
    assert x >= 0
    num = x.numerator * (GRID * GRID)
    den = x.denominator
    k = isqrt(num // den)
    return F(k + (k * k * den != num), GRID)


def sqrt_lo(x: F) -> F:
    x = F(x)
    assert x >= 0
    num = x.numerator * (GRID * GRID)
    den = x.denominator
    return F(isqrt(num // den), GRID)


def high_byte(v: int) -> int:
    return (1 << (8 * v - 1)) - 1 if v > 0 else 0


U = 1 << 256
V = 1 << 160
d = 432420386565659656852420866394968145599
q = U - d
p_f = U - (1 << 32) - 977
N = 113
P0 = 1 << 48
W80 = 1 << 28
QON = 1 << 20
TARGET = F(1, 1 << 21)
HI_Q = 7907044076170321

WIRE = (56,) + (59,) * 7
ELL_LO = tuple(1 << (8 * (di - 28) - 9) for di in WIRE)
L_HI = tuple(high_byte(di - 28) for di in WIRE)
WIDTH = tuple(L_HI[i] - ELL_LO[i] + 1 for i in range(8))
A0 = prod(4 * w for w in WIDTH)

p = F(A0 * (q + 511 * d), U**9)
h0 = F(A0 * (q - 16), U**9)
r52 = 1 << 204
hc52 = F((q - 16 * r52) * prod(4 * (w - 2 * r52) for w in WIDTH), U**9)
hcp52 = F((q - 16 * r52 - 9 * d) * prod(4 * (w - 2 * r52) for w in WIDTH), U**9)
assert hcp52 < h0 < p

L_CELL = high_byte(31)
H_STEP = ((q - 1) // 2 - 2 * L_CELL) // N
M_CELL = H_STEP - 2 * L_CELL - 1


def compute_e_star() -> F:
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
        for di in set(WIRE)
    }
    errs = [per_edge[di] for di in WIRE]
    tot = F(0)
    for mask in range(1, 1 << 8):
        bad = [i for i in range(8) if (mask >> i) & 1]
        ord_p = prod(F(4 * WIDTH[i], q) for i in range(8) if i not in bad)
        cands = [errs[i] * ord_p for i in bad]
        cands.extend(errs[i] * errs[j] for i, j in combinations(bad, 2) if j - i >= 2)
        tot += min(cands)
    return F(2 * q, U) ** 9 * tot


E_STAR = compute_e_star()
E_EXC = 6 * P0**2 * E_STAR
assert E_EXC < F("3.9396663988e-12")

ELL_LIFT = HI_Q * p * F(511 * d, q)
E_LIFT = P0 * W80 * p * (ELL_LIFT + sqrt_up(2 * ELL_LIFT))
assert E_LIFT < F("9.4216927056e-24")

B_COL = F(99 * P0 + 36, U)
DELTA = F(9216 * P0, 1 << 128) + F(4 + 64 * (4 * P0) ** 4, U) + 32 * P0 * sqrt_up(B_COL)
assert DELTA < F("5.3068178906e-15")


def exact_gamma_and_pbnd(b: int) -> tuple[F, F]:
    rho = 1 << (256 - b)
    occ = 0
    p_full = F(1)
    for a in range(N):
        left = L_CELL + 1 + a * H_STEP
        right = left + M_CELL - 1
        occ += (right // rho) - (left // rho) + 1
        v0 = (left + rho - 1) // rho
        v1 = (right + 1) // rho
        p_full *= F((v1 - v0) * rho, M_CELL)
    return F(occ, M_CELL), 1 - p_full


GAMMA52, _ = exact_gamma_and_pbnd(52)
assert GAMMA52 < F(1, 1 << 197)


def win_upper_F(beta: F, Q_on: int = QON, gamma_cap: F = F(1, 1 << 197)) -> F:
    t = 2 * (P0 + Q_on) + 8
    K = P0 + Q_on + N + 24 * W80 + 85
    d0 = F(comb(N, 2)) * (F(1, U) + F(1, V))
    alpha = p + E_STAR
    comm = ((sqrt_up(F(6)) * (t + 1) + 1) * sqrt_up(F(N, V)) + (2 * t + 1) * sqrt_up(gamma_cap)) ** 2
    coll = F(8, U) * ((K + 2) * sqrt_up(F(K + 1)) + 1) ** 2
    sw = F(128 * K**3, U)
    amp = (F(4 * P0, 1 << 128) + sqrt_up(beta) + (sqrt_up(F(6)) * (Q_on + 3) + 1) * sqrt_up(alpha)) ** 2
    return d0 + comm + coll + sw + amp


def edge1_l2_and_choquet_up(b: int) -> tuple[F, F, F]:
    rho = 1 << (256 - b)
    w1 = WIDTH[0]
    G0 = 2 * ELL_LO[0] - 1
    pts = sorted(set([-rho, 0, w1 - rho, w1, w1 + G0 - rho, w1 + G0, 2 * w1 + G0 - rho, 2 * w1 + G0]))

    def n1(t: int) -> int:
        return max(0, min(t + rho, w1) - max(t, 0)) + max(0, min(t + rho, 2 * w1 + G0) - max(t, w1 + G0))

    sum_sq = 0
    segs = []
    for a_p, b_p in zip(pts, pts[1:]):
        L = b_p - a_p
        if L <= 0:
            continue
        va, vb = n1(a_p), n1(b_p - 1)
        sl = 0 if L == 1 else (vb - va) // (L - 1)
        segs.append((a_p, b_p, va, vb, sl))
        sum_sq += L * va * va + va * sl * L * (L - 1) + sl * sl * (L - 1) * L * (2 * L - 1) // 6
    l2_up = sqrt_up(F(sum_sq, rho * rho * 2 * w1))
    w_max = F(max(n1(p_p) for p_p in pts), rho)

    u_breaks = sorted(set([F(0), w_max] + [F(v, rho) for seg in segs for v in (seg[2], seg[3]) if 0 <= v <= rho]))
    ch_num = F(0)
    for u0, u1 in zip(u_breaks, u_breaks[1:]):
        if u1 <= u0:
            continue
        cc, cs = F(0), F(0)
        for a_p, b_p, va, vb, sl in segs:
            L = b_p - a_p
            if sl == 0:
                if F(va, rho) >= u1:
                    cc += L
            elif sl > 0:
                if F(vb, rho) <= u0:
                    continue
                elif F(va, rho) >= u1:
                    cc += L
                else:
                    cc += F(vb, sl) + 1
                    cs += F(rho, sl)
            else:
                asl = -sl
                if F(va, rho) <= u0:
                    continue
                elif F(vb, rho) >= u1:
                    cc += L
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
    return l2_up, ch_up, w_max


def main() -> None:
    a = F(A0, q**8)
    z = F("0.0045")
    c_geom = F("0.638174")

    print("=== Pure Exact-Rational Cross-Check (2^-512 outward grid) ===")
    for b in (27, 28, 29, 30, 31):
        rho = 1 << (256 - b)
        gamma_b, p_bnd = exact_gamma_and_pbnd(b)
        gamma_relaxed = N * (F(1, rho) + F(2, M_CELL))
        assert gamma_b <= gamma_relaxed
        l2_up, ch_up, w_max = edge1_l2_and_choquet_up(b)
        wide_infl = prod(sqrt_up(1 + F(rho, wi)) for wi in WIDTH[1:])
        tm = HI_Q * a * prod(1 + F(rho, wi) for wi in WIDTH)
        assert sqrt_up(tm) + sqrt_up(2 * (1 - F(q, U) ** 5)) < F("0.001")
        eta = sqrt_up(tm) / (1 - tm)
        Jm = 1 + eta**2 + F("0.73") ** 2 * eta / z
        cm = F(U, 3 * q) + z / 2 + z**2 / 2 + eta / 8

        f_cs = min(F(1), F(2 * WIDTH[0], rho))
        bnd_cs = F(2 * rho, M_CELL)
        eff_ch = (1 - p_bnd) * ch_up * wide_infl + p_bnd
        wmax_avg = (1 - p_bnd) * w_max + p_bnd

        B_cs_full = P0 * p * Jm * (c_geom * sqrt_up(W80 * a / h0) * (sqrt_up(f_cs) + sqrt_up(bnd_cs)) * cm / (1 - tm) + W80 * (1 + z * eta) * DELTA)
        beta_cs_full = (sqrt_up(B_cs_full + E_LIFT) + 2 * P0 * sqrt_up(gamma_relaxed)) ** 2 + E_EXC

        B_cs_priv = P0 * p * Jm * (c_geom * sqrt_up(W80 * a / hc52) * (sqrt_up(f_cs) + sqrt_up(bnd_cs)) * cm / (1 - tm) + W80 * (1 + z * eta) * DELTA)
        beta_cs_priv = (sqrt_up(B_cs_priv + E_LIFT) + 2 * P0 * sqrt_up(gamma_relaxed)) ** 2 + E_EXC
        win_cs_priv = win_upper_F(beta_cs_priv, QON)

        B_ch_full = P0 * p * Jm * (c_geom * sqrt_up(W80 * a / h0) * eff_ch * cm / (1 - tm) + W80 * wmax_avg * (1 + z * eta) * DELTA)
        beta_ch_full = (sqrt_up(B_ch_full + E_LIFT) + 2 * P0 * sqrt_up(gamma_b)) ** 2 + E_EXC

        B_ch_priv = P0 * p * Jm * (c_geom * sqrt_up(W80 * a / hc52) * eff_ch * cm / (1 - tm) + W80 * wmax_avg * (1 + z * eta) * DELTA)
        beta_ch_priv = (sqrt_up(B_ch_priv + E_LIFT) + 2 * P0 * sqrt_up(gamma_b)) ** 2 + E_EXC
        win_ch_priv = win_upper_F(beta_ch_priv, QON)

        print(
            f"b={b}: CS_full={float(beta_cs_full):.8e}, CS_win52={float(win_cs_priv):.8e} | "
            f"Chq_full={float(beta_ch_full):.8e}, Chq_win52={float(win_ch_priv):.8e}"
        )
        if b <= 30:
            assert beta_cs_full < TARGET and win_cs_priv < TARGET
            assert beta_ch_full < beta_cs_full < TARGET and win_ch_priv < win_cs_priv < TARGET
        if b == 30:
            assert beta_cs_full < F("4.0795848e-7") < F("4.07959e-7")
            assert win_cs_priv < F("4.1090231e-7") < F("4.10903e-7")
            assert beta_ch_full < F("4.0537545e-7")
            assert win_ch_priv < F("4.0830996e-7")

    # cross-check directly from Theorem 16 certified bound 6.9547919e-7 (since m_J^cons < m_J^full_ub):
    beta52_thm16 = F("6.9547919e-7")
    win52_Q0 = win_upper_F(beta52_thm16, 0)
    win52_Q20 = win_upper_F(beta52_thm16, QON)
    assert win52_Q0 < F("6.9547921e-7")
    assert win52_Q20 < F("6.9932024e-7") < F("7.00e-7")
    print(f"52-bit conservative win from Thm 16 (<6.9547919e-7): Q_on=0 -> {float(win52_Q0):.8e}, Q_on<=2^20 -> {float(win52_Q20):.8e}")
    print("RATIONAL CROSS-CHECK PASSED!")


if __name__ == "__main__":
    main()
