#!/usr/bin/env python3
"""Cross-check the public prefix bounds by binomial series and rational intervals."""
from __future__ import annotations

import runpy
from contextlib import redirect_stdout
from io import StringIO
import math
assert __debug__
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import asin, comb, isqrt, log2, prod, sin, sqrt
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Independent Exact Rational Interval Arithmetic
# ---------------------------------------------------------------------------
UB_DEN = 10**160   # High precision for upper bounds (sqrt(gamma) ~ 10^-30)
PREC_DEN = 10**40  # Walk & trig interval precision (avoids multi-thousand-digit GCDs)
SERIES_DEN = 10**45


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class Iv:
    lo: F
    hi: F

    def __post_init__(self) -> None:
        assert self.lo <= self.hi, f"Invalid interval [{self.lo}, {self.hi}]"

    @staticmethod
    def exact(v: int | F) -> "Iv":
        fv = F(v)
        return Iv(fv, fv)

    def __add__(self, other: "Iv | int | F") -> "Iv":
        o = other if isinstance(other, Iv) else Iv.exact(other)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    def __radd__(self, other: int | F) -> "Iv":
        return Iv.exact(other) + self

    def __sub__(self, other: "Iv | int | F") -> "Iv":
        o = other if isinstance(other, Iv) else Iv.exact(other)
        return Iv(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, other: int | F) -> "Iv":
        return Iv.exact(other) - self

    def __mul__(self, other: "Iv | int | F") -> "Iv":
        o = other if isinstance(other, Iv) else Iv.exact(other)
        cands = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Iv(min(cands), max(cands))

    def __rmul__(self, other: int | F) -> "Iv":
        return Iv.exact(other) * self

    def __truediv__(self, other: "Iv | int | F") -> "Iv":
        o = other if isinstance(other, Iv) else Iv.exact(other)
        assert o.lo > 0 or o.hi < 0, "Division by interval containing 0"
        cands = (self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi)
        return Iv(min(cands), max(cands))

    def sq(self) -> "Iv":
        assert self.lo >= 0
        return Iv(self.lo * self.lo, self.hi * self.hi)


def iv_sqrt(x: Iv | F | int, grid: int = PREC_DEN) -> Iv:
    xv = x if isinstance(x, Iv) else Iv.exact(x)
    assert xv.lo >= 0
    num_lo = xv.lo.numerator * (grid * grid)
    den_lo = xv.lo.denominator
    k_lo = isqrt(num_lo // den_lo)

    num_hi = xv.hi.numerator * (grid * grid)
    den_hi = xv.hi.denominator
    q_hi = cdiv(num_hi, den_hi)
    k_hi = isqrt(q_hi)
    if k_hi * k_hi < q_hi:
        k_hi += 1
    out = Iv(F(k_lo, grid), F(k_hi, grid))
    assert out.lo * out.lo <= xv.lo and out.hi * out.hi >= xv.hi
    return out


def iv_sin(x: Iv) -> Iv:
    """Rigorous sin enclosure on [0, 3/2] using alternating Taylor polynomials (monotone increasing)."""
    assert 0 <= x.lo <= x.hi <= F(3, 2)
    x_lo = F((x.lo.numerator * PREC_DEN) // x.lo.denominator, PREC_DEN)
    x_hi = F(cdiv(x.hi.numerator * PREC_DEN, x.hi.denominator), PREC_DEN)
    assert 0 <= x_lo <= x.lo <= x.hi <= x_hi <= F(3, 2)

    def poly(t: F, terms: int) -> F:
        t2 = t * t
        acc = F(0)
        cur = t
        for k in range(terms):
            acc += cur
            cur = -cur * t2 / ((2 * k + 2) * (2 * k + 3))
        return acc

    # Odd terms=14 ends with negative term (-t^27/27!) -> lower bound; terms=13 ends positive (+t^25/25!) -> upper bound
    lo = poly(x_lo, 14)
    hi = poly(x_hi, 13)
    return Iv(lo, hi)


def iv_asin(x: Iv) -> Iv:
    """Rigorous arcsin enclosure on [0, 1) via truncated hypergeometric series + geometric tail."""
    assert 0 <= x.lo <= x.hi < 1
    # arcsin(t) = t + (1/6)t^3 + (3/40)t^5 + ...
    lo = x.lo + (x.lo**3) / 6 + F(3, 40) * (x.lo**5)
    hi = x.hi + (x.hi**3) / 6 + F(3, 40) * (x.hi**5) / (1 - x.hi * x.hi)
    return Iv(lo, hi)


def iv_gW_binomial(theta: F, W: int) -> Iv:
    """Independent evaluation of g_W(theta) = (1 - (1 - theta)^W) / theta via alternating binomial series!

    Completely avoids binary powering on grids:
      g_W(theta) = sum_{k=1}^{W} (-1)^{k-1} comb(W, k) theta^{k-1}.
    For W * theta < 10, terms strictly decrease in magnitude and alternate for k >= 25.
    """
    assert 0 < theta < 1 and W * theta < 10
    # Downsample theta slightly outward to keep rational denominators tiny during 40-term series
    g = SERIES_DEN
    th_lo = F((theta.numerator * g) // theta.denominator, g)
    th_hi = F(cdiv(theta.numerator * g, theta.denominator), g)

    def eval_series(th: F, need_lower: bool) -> F:
        # Note g_W(th) is decreasing in th!
        # Partial sum stopping after an EVEN k (negative term -comb(W,k)*th^{k-1}) is a LOWER bound;
        # stopping after an ODD k (positive term +comb(W,k)*th^{k-1}) is an UPPER bound.
        stop_k = 40 if need_lower else 41
        acc = F(0)
        th_pow = F(1)
        binom = W
        for k in range(1, stop_k + 1):
            term = binom * th_pow
            # Verify strict decrease near tail
            if k >= 25:
                next_term = (binom * (W - k) // (k + 1)) * th_pow * th
                assert next_term < term
            if k % 2 == 1:
                acc += term
            else:
                acc -= term
            th_pow *= th
            binom = binom * (W - k) // (k + 1)
        return acc

    # Since g_W is strictly decreasing in theta:
    lo = eval_series(th_hi, need_lower=True)
    hi = eval_series(th_lo, need_lower=False)
    return Iv(lo, hi)


def fmt_outward(x: F, up: bool, sig: int = 8) -> str:
    assert x > 0
    e = 0
    v = x
    while v < 1:
        v *= 10
        e -= 1
    while v >= 10:
        v /= 10
        e += 1
    sc = v * (10 ** (sig - 1))
    n = cdiv(sc.numerator, sc.denominator) if up else (sc.numerator // sc.denominator)
    if n == 10**sig:
        n //= 10
        e += 1
    s = str(n)
    res = f"{s[0]}.{s[1:]}e{e:+d}"
    assert (F(res) >= x) if up else (F(res) <= x)
    return res


# ---------------------------------------------------------------------------
# 2. Protocol & Group Parameters
# ---------------------------------------------------------------------------
U = 1 << 256
V = 1 << 160
D_GAP = 432420386565659656852420866394968145599
Q_ORD = U - D_GAP
P_FIELD = U - (1 << 32) - 977
N_CELLS = 113
P_DEF = 1 << 48
QON_DEF = 1 << 20
THR = F(1, 1 << 21)

L_STAR = 4_201_714_543_446_696
V_TOTAL = 880_885 * 10_926 * 10_611 * 103
assert V_TOTAL == 10_518_987_769_612_830

L31 = (1 << (8 * 31 - 1)) - 1
H_CELL = ((Q_ORD - 1) // 2 - 2 * L31) // N_CELLS
M_CELL = H_CELL - 2 * L31 - 1
assert H_CELL - M_CELL + 1 == 2 * L31 + 2 == (1 << 248)

DELTA_ABORT = comb(N_CELLS, 2) * (F(1, U) + F(1, V))
ETA_WHOLE = F(9 * D_GAP, U)
C_IMBAL = (1 + 2 * ETA_WHOLE) / (1 - 2 * ETA_WHOLE)
C_GEOM = F("0.638174")


def Lv(v: int) -> int:
    return (1 << (8 * v - 1)) - 1 if v > 0 else 0


def calc_exceptional(ds: tuple[int, ...], omegas: tuple[int, ...]) -> F:
    def M_D(D: int, t: int) -> int:
        tot = 0
        for a in range(1, 34):
            na = max(0, min(t, Lv(a)) - Lv(a - 1))
            if na == 0:
                continue
            for b in range(1, 34):
                if a + b <= D - 7:
                    nb = max(0, min(Q_ORD - 1, Lv(b)) - Lv(b - 1))
                    tot += na * nb
        return tot

    e_map = {}
    for D in set(ds):
        e_map[D] = F(4 * Lv(D - 40), Q_ORD) + F(
            256 * (16 * M_D(D, Q_ORD - 1) + 48 * M_D(D, P_FIELD - Q_ORD - 1)), Q_ORD * Q_ORD
        )
    e_vec = [e_map[D] for D in ds]
    pi_vec = [F(4 * w, Q_ORD) for w in omegas]

    s_tot = F(0)
    for mask in range(1, 256):
        S = [i for i in range(8) if (mask >> i) & 1]
        comp_prod = prod(pi_vec[j] for j in range(8) if j not in S)
        cands = [e_vec[i] * comp_prod for i in S]
        for i, j in combinations(S, 2):
            if j >= i + 2:
                cands.append(e_vec[i] * e_vec[j])
        s_tot += min(cands)
    return (F(2 * Q_ORD, U) ** 9) * s_tot


def get_level(level: int) -> dict:
    d1 = {80: 56, 88: 55, 96: 54}[level]
    ds = (d1,) + (59,) * 7
    W = 1 << (level - 52)
    omegas = tuple(Lv(d - 28) - (1 << (8 * (d - 28) - 9)) + 1 for d in ds)
    A0 = prod(4 * w for w in omegas)
    p = F(A0 * (Q_ORD + 511 * D_GAP), U**9)
    p1 = F(A0 * (U + 1022 * D_GAP), U**9)
    h0 = F(A0 * (Q_ORD - 16), U**9)
    e_star = calc_exceptional(ds, omegas)
    return {"level": level, "ds": ds, "W": W, "omegas": omegas, "A0": A0, "p": p, "p1": p1, "h0": h0, "e_star": e_star}


# ---------------------------------------------------------------------------
# 3. Independent Bucket Geometry, Sigma Recovery, and Upper Bounds
# ---------------------------------------------------------------------------
def cell_endpoints(a: int) -> tuple[int, int]:
    lo = L31 + 1 + a * H_CELL
    return lo, lo + M_CELL - 1


def check_sigma_recovery() -> dict:
    """Determine exact set of b where sorting c_j = floor(s_j / 2^(256-b)) ALWAYS uniquely recovers sigma."""
    results = {}
    for b in range(0, 15):
        rho = 1 << (256 - b)
        intervals = []
        for a in range(N_CELLS):
            lo, hi = cell_endpoints(a)
            intervals.append((lo // rho, hi // rho))
        # Unique recovery for EVERY compatible draw iff max bucket of cell a < min bucket of cell a+1 for all a
        guaranteed = all(intervals[a][1] < intervals[a + 1][0] for a in range(N_CELLS - 1))
        overlaps = sum(1 for a in range(N_CELLS - 1) if intervals[a][1] >= intervals[a + 1][0])
        results[b] = {"guaranteed": guaranteed, "overlapping_adjacent_pairs": overlaps}
    return results


def bucket_stats_independent(b: int, cap_2w1: int) -> tuple[int, F, F]:
    rho = 1 << (256 - b)
    occ = 0
    f_num = 0
    for a in range(N_CELLS):
        lo, hi = cell_endpoints(a)
        k0, k1 = lo // rho, hi // rho
        occ += k1 - k0 + 1
        if k0 == k1:
            f_num += min(M_CELL, cap_2w1)
        else:
            left_part = (k0 + 1) * rho - lo
            right_part = hi - k1 * rho + 1
            mid_cnt = k1 - k0 - 1
            assert left_part + right_part + mid_cnt * rho == M_CELL
            f_num += min(left_part, cap_2w1) + min(right_part, cap_2w1) + mid_cnt * min(rho, cap_2w1)
    return occ, F(occ, M_CELL), F(f_num, N_CELLS * M_CELL)


def iv_upper_bounds(level: int, b: int, P: int = P_DEF, h_min_override: F | None = None) -> dict:
    tp = get_level(level)
    W, p, p1, h0, e_star = tp["W"], tp["p"], tp["p1"], tp["h0"], tp["e_star"]
    h_min = h0 if h_min_override is None else h_min_override

    # Pub31 raw & row
    pub31_raw = Iv.exact(P) * (p + C_GEOM * iv_sqrt(W * p * p1, UB_DEN)) + 6 * P * P * e_star
    pub31_row = (
        Iv.exact(P) * (C_IMBAL * p + C_GEOM * iv_sqrt(W * p * p / (F(1, 2) - ETA_WHOLE), UB_DEN))
        + (5 + (1 + 2 * ETA_WHOLE) ** 2) * P * P * e_star
    )

    occ, gamma, f_bar = bucket_stats_independent(b, 2 * tp["omegas"][0])
    inner = Iv.exact(P) * (p + C_GEOM * iv_sqrt((p / h_min) * W * p * p1 * f_bar, UB_DEN))
    drift_tail = (iv_sqrt(inner, UB_DEN) + 2 * P * iv_sqrt(gamma, UB_DEN)).sq() + 6 * P * P * e_star

    tight_hi = min(pub31_raw.hi, drift_tail.hi)
    tight_lo = min(pub31_raw.lo, drift_tail.lo)
    return {
        "occ": occ,
        "gamma": gamma,
        "f_bar": f_bar,
        "pub31_raw": pub31_raw,
        "pub31_row": pub31_row,
        "drift_tail": drift_tail,
        "tight": Iv(tight_lo, tight_hi),
    }


def iv_win_upper(beta_iv: Iv, alpha: F, W: int, gamma_cap: F, P: int, Q_on: int = QON_DEF) -> Iv:
    t = 2 * (P + Q_on) + 8
    K = P + Q_on + N_CELLS + 24 * W + 85
    s6 = iv_sqrt(6, UB_DEN)
    comm = DELTA_ABORT + ((s6 * (t + 1) + 1) * iv_sqrt(F(N_CELLS, V), UB_DEN) + (2 * t + 1) * iv_sqrt(gamma_cap, UB_DEN)).sq()
    coll = F(8, U) * ((Iv.exact(K + 2) * iv_sqrt(K + 1, UB_DEN) + 1).sq())
    sw = F(128 * (K**3), U)
    amp = F(4 * P, 1 << 128) + (s6 * (Q_on + 3) + 1) * iv_sqrt(alpha, UB_DEN)
    return comm + coll + sw + (iv_sqrt(beta_iv, UB_DEN) + amp).sq()


# ---------------------------------------------------------------------------
# 4. Independent Walk Lower Bound Verifier & Global Odd-A Check
# ---------------------------------------------------------------------------
def global_optimal_odd_A(q1: F) -> tuple[int, bool]:
    """Exhaustively find optimal odd A across the entire admissible interval (0, 1.49/theta1)."""
    th1 = asin(sqrt(float(q1)))
    max_A = int(1.49 / th1)
    best_A = 1
    best_v = -1.0
    for A in range(1, max_A + 1, 2):
        v = sin(A * th1) / (4 * A + 14)
        if v > best_v:
            best_v = v
            best_A = A
    # Cross-check local optimality in exact rational arithmetic around best_A!
    q1_iv = Iv.exact(q1)
    th_iv = iv_asin(iv_sqrt(q1_iv))
    best_rat_lo = (iv_sin(best_A * th_iv) / (4 * best_A + 14)).lo
    certified_local = True
    for dA in (-4, -2, 2, 4):
        cand = best_A + dA
        if cand >= 1 and float(cand * th_iv.hi) <= 1.5:
            cand_hi = (iv_sin(cand * th_iv) / (4 * cand + 14)).hi
            if cand_hi >= best_rat_lo:
                certified_local = False
    return best_A, certified_local


def walk_lb_independent(
    level: int,
    b: int,
    P: int = P_DEF,
    mode: str = "2rho",
    L0: int = 500,
    delta: F = F(1, 10**9),
    D: int = 1 << 126,
    L_pre: int = 1 << 32,
    cap_qprep: bool = True,
    check_global_A: bool = False,
) -> dict | None:
    tp = get_level(level)
    W, omegas, p, h0 = tp["W"], tp["omegas"], tp["p"], tp["h0"]
    rho = 1 << (256 - b)
    sh = 2 * rho if mode == "2rho" else (rho - 1)
    if omegas[0] <= sh or Q_ORD <= 16 * rho + 9 * D_GAP:
        return None

    hc_p = F((Q_ORD - 16 * rho - 9 * D_GAP) * prod(4 * (w - sh) for w in omegas), U**9)
    q1 = F(4 * N_CELLS * Q_ORD * (omegas[0] - sh), U**2)

    if check_global_A:
        A_in, cert_loc = global_optimal_odd_A(q1)
    else:
        th1 = asin(sqrt(float(q1)))
        c0 = max(1, int((10.5 / (th1 * th1)) ** (1.0 / 3.0)))
        lo_a = max(1, c0 - 250) | 1
        hi_a = min(int(1.48 / th1), c0 + 250)
        A_in = max(range(lo_a, hi_a + 1, 2), key=lambda a: sin(a * th1) / (4 * a + 14))
        cert_loc = True

    m_step = 4 * A_in + 14

    # Angle and amplitude bounds
    ang_lo = A_in * iv_asin(iv_sqrt((1 - delta) * q1)).lo
    ang_hi = A_in * iv_asin(iv_sqrt((1 + delta) * q1)).hi
    assert 0 < ang_lo <= ang_hi < F(3, 2)

    alpha0_min_lo = iv_sin(Iv.exact(A_in * iv_asin(iv_sqrt(q1)).lo)).lo * iv_sqrt(L_STAR * hc_p / q1).lo
    alpha_max_hi = iv_sin(Iv.exact(ang_hi)).hi * iv_sqrt((1 + delta) * V_TOTAL * hc_p / ((1 - delta) * q1)).hi
    alpha_cap = F(54, 1000)
    assert alpha_max_hi < alpha_cap

    # Match the conservative 11/7 preparation threshold.
    pi_hi_22_7 = F(22, 7)
    a_prep = 51
    while a_prep * alpha0_min_lo <= pi_hi_22_7 / 2:
        a_prep += 2
    # Preparation error
    u_max_hi = (pi_hi_22_7 / (2 * a_prep)) * (1 + 2 * delta)
    sens_hi = (pi_hi_22_7 / 2) / iv_sqrt(1 - u_max_hi * u_max_hi).lo
    assert sens_hi < F(16, 10)
    gamma_cp = F(16, 10) * (2 * delta)
    eps_prep_hi = iv_sqrt(F(L0, 2) * gamma_cp * gamma_cp).hi

    # Drift constants
    th_e_hi = pi_hi_22_7 / (L0 + 1)
    lap_hi = (th_e_hi**4) / 4 + (th_e_hi**2) / (L0 + 1)
    if L0 == 500:
        drift_loss = F(401, 10**6)
        add_loss = F(712)
        assert iv_sqrt(2 * lap_hi / (1 - alpha_cap**2)).hi <= drift_loss
        assert iv_sqrt(2).hi * L0 + F(3, 2) + (alpha_cap**2) / (1 - alpha_cap**2) <= add_loss
    else:
        drift_loss = iv_sqrt(2 * lap_hi / (1 - alpha_cap**2)).hi
        add_loss = iv_sqrt(2).hi * L0 + F(3, 2) + (alpha_cap**2) / (1 - alpha_cap**2)

    assert D < ((1 << 31) - 3) * (1 << 32) * L_pre * L_pre
    Q_pre = 2 + 4 * L_pre
    delta_pre = F(2 * comb(L_pre, 2), U)
    Q_prep_ex = (L0 - 1) * a_prep * m_step
    Q_prep_used = (L0 * a_prep * m_step) if cap_qprep else Q_prep_ex
    if P <= Q_pre + Q_prep_used + m_step:
        return None
    T = (P - Q_pre - Q_prep_used) // m_step
    d_cap = T + L0

    c_amp_lo = iv_sin(Iv.exact(ang_lo)).lo * iv_sqrt((1 - delta) * hc_p / ((1 + delta) * q1)).lo
    C_len = (1 - drift_loss) * T * c_amp_lo - add_loss / iv_sqrt(L_STAR).lo
    if C_len <= 0:
        return None

    F_pair = 1 - F(d_cap - 1, 2) * (F(1, L_STAR) + F(1, 1) / ((1 - delta) * D * L_STAR * hc_p))
    if F_pair <= 0:
        return None

    eta_cheb = (F(1, 1) / q1 + F(1, 1) / (L_STAR * hc_p)) / (D * delta * delta)
    if eta_cheb >= 1:
        return None

    env_ok = (1 - DELTA_ABORT) * (1 - delta_pre) * (1 - eta_cheb)
    eps_cs = eps_prep_hi * iv_sqrt(d_cap * W * p).hi

    vals_h0 = []
    vals_hc = []
    for Q_ep in (L_STAR, V_TOTAL):
        g_lo = iv_gW_binomial(Q_ep * p, W).lo
        sqQ_lo = iv_sqrt(Q_ep).lo
        y_h0 = g_lo * h0 * C_len * sqQ_lo * F_pair
        y_hc = g_lo * hc_p * C_len * sqQ_lo * F_pair
        s_h0 = iv_sqrt(y_h0).lo
        s_hc = iv_sqrt(y_hc).lo
        if s_h0 <= eps_cs or s_hc <= eps_cs:
            return None
        vals_h0.append(env_ok * ((s_h0 - eps_cs) ** 2))
        vals_hc.append(env_ok * ((s_hc - eps_cs) ** 2))

    K_sw = P + N_CELLS + 24 * W + 85
    err_sw = F(128 * (K_sw**3), U)
    beta_lb = min(vals_h0) * ((1 - F(1, U**9)) ** 2)
    win_lb = min(vals_hc) - err_sw

    return {
        "A_in": A_in,
        "cert_local_A": cert_loc,
        "a_prep": a_prep,
        "m_step": m_step,
        "T": T,
        "hc_over_h0": float(hc_p / h0),
        "beta_lb": beta_lb,
        "win_lb": win_lb,
    }



def main():
    with redirect_stdout(StringIO()):
        ref_json=runpy.run_path(str(Path(__file__).with_name("prefix_tradeoff.py")))["main"]()
    for b,row in check_sigma_recovery().items():
        assert row["guaranteed"]==(b>=8)
    tp80=get_level(80)
    assert iv_upper_bounds(80,28)["drift_tail"].lo > THR
    gammas = [iv_upper_bounds(80,b)["gamma"] for b in range(53)]
    assert gammas == sorted(gammas) and gammas[52] < F(1,2**197)
    hc_52 = F((Q_ORD - 16 * (1 << 204)) * prod(4 * (w - 2 * (1 << 204)) for w in tp80["omegas"]), U**9)
    ub27_full = iv_upper_bounds(80, 27, P_DEF, h_min_override=tp80["h0"])
    ub27_c52 = iv_upper_bounds(80, 27, P_DEF, h_min_override=hc_52)
    win27_c52 = iv_win_upper(ub27_c52["drift_tail"], tp80["p"] + tp80["e_star"], tp80["W"], gammas[52], P_DEF)
    assert fmt_outward(ub27_full["drift_tail"].hi,True)=="4.1650357e-7"
    assert fmt_outward(ub27_c52["drift_tail"].hi,True)=="4.1650437e-7"
    assert fmt_outward(win27_c52.hi,True)=="4.1947803e-7"
    print("27 public bits and 52 private bits: both policy checks passed.")
    for level in (80, 88):
        j_rows = ref_json["levels"][str(level)]["rows"]
        for b in range(53):
            jr = j_rows[b]
            ub = iv_upper_bounds(level, b)
            assert ub["occ"] == jr["occ"]
            assert fmt_outward(ub["pub31_raw"].hi, True, 8) == jr["ub_pub31_raw"]
            assert fmt_outward(ub["drift_tail"].hi, True, 8) == jr["ub_drift_tail"]
            assert fmt_outward(ub["tight"].hi, True, 8) == jr["ub_tight"]
            assert (ub["tight"].hi <= THR) == jr["ub_tight_le_target"]

            for mode, jkey in (("2rho", "walk_2rho"), ("1rho", "walk_1rho")):
                # Globally verify A_in at key points
                do_glob = (level == 80 and b in (34, 35, 36, 37, 38, 40, 52)) or (level == 88 and b in (42, 43, 44, 52))
                wk = walk_lb_independent(level, b, P_DEF, mode=mode, check_global_A=do_glob)
                jw = jr[jkey]
                if wk is None:
                    assert jw is None
                else:
                    assert jw is not None
                    assert wk["cert_local_A"], f"A_in not locally optimal at level={level}, b={b}, mode={mode}"
                    assert wk["A_in"] == jw["A_in"]
                    assert wk["a_prep"] == jw["a_prep"]
                    assert fmt_outward(wk["beta_lb"],False)==jw["beta_raw_lb"]
                    assert fmt_outward(wk["win_lb"],False)==jw["out_win_lb"]
    print("Binomial cross-check: 106 parameter pairs passed.")
    for level in (80, 88):
        jc = ref_json["critical_P"][str(level)]
        tp = get_level(level)

        # Upper P_max checks: evaluate Iv at P_max (.hi <= THR) and P_max + 1 (.lo > THR)
        p_beta = jc["pmax_beta_raw"]
        assert iv_upper_bounds(level, 52, p_beta)["pub31_raw"].hi <= THR
        assert iv_upper_bounds(level, 52, p_beta + 1)["pub31_raw"].lo > THR

        p_row = jc["pmax_beta_row"]
        assert iv_upper_bounds(level, 52, p_row)["pub31_row"].hi <= THR
        assert iv_upper_bounds(level, 52, p_row + 1)["pub31_row"].lo > THR

        p_win = jc["pmax_win_coarse"]
        w_at = iv_win_upper(iv_upper_bounds(level, 52, p_win)["pub31_raw"], tp["p"] + tp["e_star"], tp["W"], F(1, 1 << 197), p_win)
        w_nx = iv_win_upper(iv_upper_bounds(level, 52, p_win + 1)["pub31_raw"], tp["p"] + tp["e_star"], tp["W"], F(1, 1 << 197), p_win + 1)
        assert w_at.hi <= THR < w_nx.lo

        # Lower P_min checks
        pm_beta = jc["pmin_walk_beta_raw"]
        wb_prev = walk_lb_independent(level, 52, pm_beta - 1)
        wb_at = walk_lb_independent(level, 52, pm_beta)
        assert wb_prev["beta_lb"] <= THR < wb_at["beta_lb"]
        assert wb_at["T"] == jc["pmin_walk_beta_T"]
        # Verify exact step boundary: P_min == Q_pre + Q_prep_cap + m_step * T
        Q_pre_52 = 2 + 4 * (1 << 32)
        Q_prep_cap_52 = 500 * wb_at["a_prep"] * wb_at["m_step"]
        assert pm_beta == Q_pre_52 + Q_prep_cap_52 + wb_at["m_step"] * wb_at["T"]

        pm_out = jc["pmin_walk_out_win"]
        wo_prev = walk_lb_independent(level, 52, pm_out - 1)
        wo_at = walk_lb_independent(level, 52, pm_out)
        assert wo_prev["win_lb"] <= THR < wo_at["win_lb"]
        assert wo_at["T"] == jc["pmin_walk_out_T"]
        assert pm_out == Q_pre_52 + Q_prep_cap_52 + wo_at["m_step"] * wo_at["T"]

        print(f"Level {level}: five adjacent budget checks passed.")

if __name__=="__main__":
    main()
