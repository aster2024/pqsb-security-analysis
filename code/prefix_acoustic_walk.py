#!/usr/bin/env python3
"""120-digit interval-arithmetic certification for the multi-sector acoustic
bipartite Szegedy quantum walk at level 80, P = 2^48 (Section 8.6):

  1. Finite-dimensional algebraic checks:
     - 308-dimensional oracle-independent 5-factor reflection circuit
       R_B = U_unpack * O_B * R_B_tilde * O_B * U_unpack (involution, unitarity,
       invariance of G_edge, and [N_k, R_A] = 0);
     - zero-query Dirichlet dummy chain discrete sine modes, Schur-complement
       dispersion under 7% count mismatch, and telescoping Riesz overlap with
       denominator sqrt(R_1) against explicit SVD;
     - K = 3 Bloch velocity and zero transverse flat-band projection of |pi>;
     - 1D Riesz operator identity, odd-extended Fourier second-moment identity,
       and Yukawa pole decomposition;
     - odd-extended half-line sine-transform 1st/2nd/4th/6th moments against
       high-resolution continuous quadrature;
     - single-phase QSP Chebyshev alternation and phase-gate insertion curvature.
  2. Zero-loss ideal rate-1/4 and zero-loss Belovs crossing windows for the
     acoustic bipartite walk family, strict unimodality across [L_*, |V|], and
     evaluation on [l_*, h_*] = [5,147,241,831,340,797, 7,907,044,076,170,321].
  3. 32-sector acoustic bipartite walk certification at b = 32 (both the fixed
     [l_1, h_1]-envelope circuit crossing 2^-21 on
     [4,975,206,825,310,711, 6,828,846,504,023,367] and the [l_*, h_*]-envelope
     circuit achieving >= 4.7058461e-7 unconditionally) and across b = 27..34
     and b = 52 (>= 5.7706381e-7 for full-scalar coverage and device win).

Run with assertions enabled (do not pass -O):
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 timeout 300 python3 -B prefix_acoustic_walk.py
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Assertions must be enabled for certification.")

from fractions import Fraction as F
import itertools
from math import comb, prod
import time
import numpy as np
from scipy.linalg import schur
from mpmath import iv, mp

iv.dps = mp.dps = 120
I, root = iv.mpf, iv.sqrt

# ============================================================================
# 1. Exact protocol constants (Section 2 and Theorem 8)
# ============================================================================
U = 1 << 256
V_SHORT = 1 << 160
W = 1 << 28
P = 1 << 48
N = 113
d_gap = 432420386565659656852420866394968145599
q = U - d_gap

L_STAR = 4_201_714_543_446_696
V_TOTAL = 880885 * 10926 * 10611 * 103
LO_Q_RANK1, HI_Q_RANK1 = 4_317_713_923_266_704, 8_818_189_987_340_123
LO_Q, HI_Q = 5_147_241_831_340_797, 7_907_044_076_170_321
Q_PK = 5_623_027_781_694_248
Q_EST_REF = 6_724_262_931_725_001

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

C1_LEN = 4    # First-edge raw queries: y_0, Z_0, y_1, Z_1
C2_LEN = 14   # Extension raw queries: y_2, Z_2, ..., y_8, Z_8
L_CELL_WALK = C1_LEN + C2_LEN  # 18 (even => bipartite)


def fmt_down(x_iv: iv.mpf, digits: int = 8) -> str:
    """Format lower endpoint of x_iv rounded strictly downward to `digits` sig figs."""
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


def fmt_up(x_iv: iv.mpf, digits: int = 8) -> str:
    """Format upper endpoint of x_iv rounded strictly upward to `digits` sig figs."""
    xb = mp.mpf(x_iv.b)
    assert xb > 0
    e = int(mp.floor(mp.log10(xb)))
    scaled = xb * (mp.mpf(10) ** (digits - 1 - e))
    n = int(mp.ceil(scaled))
    while I(n) * (I(10) ** (e - digits + 1)) < x_iv.b:
        n += 1
    if n >= 10**digits:
        n //= 10
        e += 1
    s = str(n)
    res = f"{s[0]}.{s[1:]}e{e:+d}"
    assert I(res) >= x_iv
    return res


# ============================================================================
# 2. Exact 3rd-order interval Taylor-Jet arithmetic for Schur complement
# ============================================================================
class Jet3:
    """Exact 3rd-order interval Taylor jet (v0, v1, v2, v3) over mpmath.iv."""
    __slots__ = ("v0", "v1", "v2", "v3")

    def __init__(self, v0, v1=None, v2=None, v3=None):
        self.v0 = v0 if isinstance(v0, iv.mpf) else I(v0)
        self.v1 = I(0) if v1 is None else (v1 if isinstance(v1, iv.mpf) else I(v1))
        self.v2 = I(0) if v2 is None else (v2 if isinstance(v2, iv.mpf) else I(v2))
        self.v3 = I(0) if v3 is None else (v3 if isinstance(v3, iv.mpf) else I(v3))

    def __add__(a: Jet3, b) -> Jet3:
        b = b if isinstance(b, Jet3) else Jet3(b)
        return Jet3(a.v0 + b.v0, a.v1 + b.v1, a.v2 + b.v2, a.v3 + b.v3)

    def __radd__(a: Jet3, b) -> Jet3:
        return a + b

    def __sub__(a: Jet3, b) -> Jet3:
        b = b if isinstance(b, Jet3) else Jet3(b)
        return Jet3(a.v0 - b.v0, a.v1 - b.v1, a.v2 - b.v2, a.v3 - b.v3)

    def __rsub__(a: Jet3, b) -> Jet3:
        return Jet3(b) - a

    def __neg__(a: Jet3) -> Jet3:
        return Jet3(-a.v0, -a.v1, -a.v2, -a.v3)

    def __mul__(a: Jet3, b) -> Jet3:
        b = b if isinstance(b, Jet3) else Jet3(b)
        return Jet3(
            a.v0 * b.v0,
            a.v1 * b.v0 + a.v0 * b.v1,
            a.v2 * b.v0 + 2 * a.v1 * b.v1 + a.v0 * b.v2,
            a.v3 * b.v0 + 3 * a.v2 * b.v1 + 3 * a.v1 * b.v2 + a.v0 * b.v3,
        )

    def __rmul__(a: Jet3, b) -> Jet3:
        return a * b

    def inv(a: Jet3) -> Jet3:
        r = 1 / a.v0
        d1 = -a.v1 * r * r
        d2 = (-a.v2 * a.v0 + 2 * a.v1 * a.v1) * (r**3)
        d3 = (-a.v3 * a.v0 * a.v0 + 6 * a.v2 * a.v1 * a.v0 - 6 * (a.v1**3)) * (r**4)
        return Jet3(r, d1, d2, d3)

    def __truediv__(a: Jet3, b) -> Jet3:
        b = b if isinstance(b, Jet3) else Jet3(b)
        return a * b.inv()


def j_sin(a: Jet3) -> Jet3:
    s, c = iv.sin(a.v0), iv.cos(a.v0)
    return Jet3(s, c * a.v1, c * a.v2 - s * (a.v1**2), c * a.v3 - 3 * s * a.v1 * a.v2 - c * (a.v1**3))


def j_cos(a: Jet3) -> Jet3:
    s, c = iv.sin(a.v0), iv.cos(a.v0)
    return Jet3(c, -s * a.v1, -s * a.v2 - c * (a.v1**2), -s * a.v3 - 3 * c * a.v1 * a.v2 + s * (a.v1**3))


def j_tan(a: Jet3) -> Jet3:
    return j_sin(a) / j_cos(a)


# ============================================================================
# 3. Finite-Dimensional Circuit, Schur, Bloch, Riesz & QSP Algebraic Checks
# ============================================================================
def check_oracle_independent_5factor_circuit() -> int:
    """Gate-by-gate 5-factor circuit check R_B = U_unpack * O_B * R_B_tilde * O_B * U_unpack
    on a complete oracle-independent register space containing genuine and non-genuine
    hash bitstrings, non-E_1 states, and zero-query Dirichlet dummy chains."""
    D, K, d_cap = 3, 2, 1
    G_in = {
        (0, 0): 1, (0, 1): 1, (0, 2): 0,
        (1, 0): 0, (1, 1): 1, (1, 2): 0,
    }
    G_out = {
        (0, 0): 0, (0, 1): 1,
        (1, 0): 1, (1, 1): 0,
    }

    def genuine_hashes(i: int) -> tuple[int, int, int, int]:
        h1 = G_in[(0, i)]
        h2 = G_out[(0, h1)]
        h3 = G_in[(1, i)]
        h4 = G_out[(1, h3)]
        return (h1, h2, h3, h4)

    def in_E1(h2: int) -> bool:
        return h2 == 1

    def shell_of(h2: int, h3: int, h4: int) -> int | None:
        if h2 == 1 and h4 == 1:
            return h3
        return None

    assert shell_of(*genuine_hashes(0)[1:]) == 0
    assert in_E1(genuine_hashes(1)[1]) and shell_of(*genuine_hashes(1)[1:]) is None
    assert not in_E1(genuine_hashes(2)[1])

    all_recs_k = {0: [], 1: []}
    for i in range(D):
        for h1, h2, h3, h4 in itertools.product((0, 1), repeat=4):
            sk = shell_of(h2, h3, h4)
            if sk is not None:
                all_recs_k[sk].append((i, h1, h2, h3, h4))

    lists = [((), ())]
    for r in all_recs_k[0]:
        lists.append(((r,), ()))
    for r in all_recs_k[1]:
        lists.append(((), (r,)))

    basis = []
    L0 = ((), ())
    for d in (1, 2, 3, 4):
        for i in range(D):
            for hs in itertools.product((0, 1), repeat=4):
                basis.append(("e", d, L0, i, hs))
    for i in range(D):
        for hs in itertools.product((0, 1), repeat=4):
            basis.append(("leaf4", L0, i, hs))
    for k in range(K):
        for d in (1, 2, 3, 4):
            basis.append(("dummy", k, d, L0))
    for L_t in lists[1:]:
        for k in range(K):
            if len(L_t[k]) >= 1:
                basis.append(("back", k, L_t))
            else:
                for d in (1, 2, 3, 4):
                    basis.append(("dummy", k, d, L_t))

    dim = len(basis)
    b_id = {st: idx for idx, st in enumerate(basis)}
    assert dim == 308

    w2 = np.sqrt(1.5)
    q_nom_k = [1.0 / 3.0, 1.0 / 6.0]

    stars_A = []
    for L_t in lists:
        tot = len(L_t[0]) + len(L_t[1])
        idxs, ws = [], []
        if tot < d_cap:
            for i in range(D):
                idxs.append(b_id[("e", 1, L_t, i, (0, 0, 0, 0))])
                ws.append(1.0 / D)
        for k in range(K):
            if len(L_t[k]) >= 1:
                idxs.append(b_id[("back", k, L_t)])
                ws.append(q_nom_k[k] * w2)
            else:
                idxs.append(b_id[("dummy", k, 4, L_t)])
                ws.append(q_nom_k[k] * w2)
        ws_a = np.array(ws)
        ws_a /= np.sum(ws_a)
        stars_A.append((idxs, np.sqrt(ws_a)))
    for i in range(D):
        for h1, h2 in itertools.product((0, 1), repeat=2):
            hs = (h1, h2, 0, 0)
            if in_E1(h2):
                ws_a = np.array([1.0, w2])
                ws_a /= np.sum(ws_a)
                stars_A.append(([b_id[("e", 2, L0, i, hs)], b_id[("e", 3, L0, i, hs)]], np.sqrt(ws_a)))
            else:
                stars_A.append(([b_id[("e", 2, L0, i, hs)]], np.array([1.0])))
    for i in range(D):
        for hs in itertools.product((0, 1), repeat=4):
            if in_E1(hs[1]) and shell_of(hs[1], hs[2], hs[3]) is None:
                stars_A.append(([b_id[("leaf4", L0, i, hs)]], np.array([1.0])))
    for L_t in lists:
        for k in range(K):
            if len(L_t[k]) == 0:
                ws_a = np.array([1.0, w2])
                ws_a /= np.sum(ws_a)
                stars_A.append(([b_id[("dummy", k, 2, L_t)], b_id[("dummy", k, 3, L_t)]], np.sqrt(ws_a)))

    PA = np.zeros((len(stars_A), dim))
    for r, (idxs, amps) in enumerate(stars_A):
        PA[r, idxs] = amps
    assert np.allclose(PA @ PA.T, np.eye(len(stars_A)), atol=1e-14)
    RA = 2.0 * (PA.T @ PA) - np.eye(dim)
    assert np.allclose(RA.T, RA, atol=1e-14) and np.allclose(RA @ RA, np.eye(dim), atol=1e-14)

    U_unpack = np.eye(dim)
    for i in range(D):
        for hs in itertools.product((0, 1), repeat=4):
            sk = shell_of(hs[1], hs[2], hs[3])
            e4_idx = b_id[("e", 4, L0, i, hs)]
            if sk is not None:
                rec = (i,) + hs
                L_new = ((rec,), ()) if sk == 0 else ((), (rec,))
                bk_idx = b_id[("back", sk, L_new)]
                U_unpack[e4_idx, e4_idx] = 0.0
                U_unpack[bk_idx, bk_idx] = 0.0
                U_unpack[e4_idx, bk_idx] = 1.0
                U_unpack[bk_idx, e4_idx] = 1.0
            else:
                lf_idx = b_id[("leaf4", L0, i, hs)]
                U_unpack[e4_idx, e4_idx] = 0.0
                U_unpack[lf_idx, lf_idx] = 0.0
                U_unpack[e4_idx, lf_idx] = 1.0
                U_unpack[lf_idx, e4_idx] = 1.0
    assert np.allclose(U_unpack.T, U_unpack, atol=1e-14)
    assert np.allclose(U_unpack @ U_unpack, np.eye(dim), atol=1e-14)

    O_B = np.zeros((dim, dim))
    for idx, st in enumerate(basis):
        if st[0] == "e":
            _, d, L_t, i, (h1, h2, h3, h4) = st
            if d == 1:
                nh = (h1 ^ G_in[(0, i)], h2, h3, h4)
            elif d == 2:
                nh = (h1, h2 ^ G_out[(0, h1)], h3, h4)
            elif d == 3:
                nh = (h1, h2, h3 ^ G_in[(1, i)], h4)
            else:
                nh = (h1, h2, h3, h4 ^ G_out[(1, h3)])
            O_B[b_id[("e", d, L_t, i, nh)], idx] = 1.0
        else:
            O_B[idx, idx] = 1.0
    assert np.allclose(O_B.T, O_B, atol=1e-14)
    assert np.allclose(O_B @ O_B, np.eye(dim), atol=1e-14)

    stars_B_tilde = []
    for i in range(D):
        for h1 in (0, 1):
            hs = (h1, 0, 0, 0)
            stars_B_tilde.append(([b_id[("e", 1, L0, i, hs)], b_id[("e", 2, L0, i, hs)]], np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])))
        for h1, h2, h3 in itertools.product((0, 1), repeat=3):
            if in_E1(h2):
                hs = (h1, h2, h3, 0)
                stars_B_tilde.append(([b_id[("e", 3, L0, i, hs)], b_id[("e", 4, L0, i, hs)]], np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])))
    for L_t in lists:
        for k in range(K):
            if len(L_t[k]) == 0:
                stars_B_tilde.append(([b_id[("dummy", k, 1, L_t)], b_id[("dummy", k, 2, L_t)]], np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])))
                stars_B_tilde.append(([b_id[("dummy", k, 3, L_t)], b_id[("dummy", k, 4, L_t)]], np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])))
    PB_t = np.zeros((len(stars_B_tilde), dim))
    for r, (idxs, amps) in enumerate(stars_B_tilde):
        PB_t[r, idxs] = amps
    assert np.allclose(PB_t @ PB_t.T, np.eye(len(stars_B_tilde)), atol=1e-14)
    RB_tilde = 2.0 * (PB_t.T @ PB_t) - np.eye(dim)
    assert np.allclose(RB_tilde.T, RB_tilde, atol=1e-14)
    assert np.allclose(RB_tilde @ RB_tilde, np.eye(dim), atol=1e-14)

    RB = U_unpack @ O_B @ RB_tilde @ O_B @ U_unpack
    assert np.allclose(RB.T, RB, atol=1e-14)
    assert np.allclose(RB @ RB, np.eye(dim), atol=1e-14)
    Q_walk = RB @ RA
    assert np.allclose(Q_walk.T @ Q_walk, np.eye(dim), atol=1e-14)

    gen_indices = []
    for i in range(D):
        h1, h2, h3, h4 = genuine_hashes(i)
        gen_indices.append(b_id[("e", 1, L0, i, (0, 0, 0, 0))])
        gen_indices.append(b_id[("e", 2, L0, i, (h1, h2, 0, 0))])
        if in_E1(h2):
            gen_indices.append(b_id[("e", 3, L0, i, (h1, h2, 0, 0))])
            sk = shell_of(h2, h3, h4)
            if sk is not None:
                rec = (i, h1, h2, h3, h4)
                L_new = ((rec,), ()) if sk == 0 else ((), (rec,))
                gen_indices.append(b_id[("back", sk, L_new)])
                for k2 in range(K):
                    if len(L_new[k2]) == 0:
                        for d in (1, 2, 3, 4):
                            gen_indices.append(b_id[("dummy", k2, d, L_new)])
            else:
                gen_indices.append(b_id[("leaf4", L0, i, (h1, h2, h3, h4))])
    for k in range(K):
        for d in (1, 2, 3, 4):
            gen_indices.append(b_id[("dummy", k, d, L0)])
    gen_indices = sorted(set(gen_indices))
    U_G = np.zeros((dim, len(gen_indices)))
    for c, r in enumerate(gen_indices):
        U_G[r, c] = 1.0
    P_G = U_G @ U_G.T
    assert np.linalg.norm((np.eye(dim) - P_G) @ RA @ U_G) < 1e-14
    assert np.linalg.norm((np.eye(dim) - P_G) @ RB @ U_G) < 1e-14

    N0_diag = np.diag([
        len(st[2][0]) if st[0] == "e" else (len(st[1][0]) if st[0] == "leaf4" else (len(st[2][0]) if st[0] == "back" else len(st[3][0])))
        for st in basis
    ])
    N1_diag = np.diag([
        len(st[2][1]) if st[0] == "e" else (len(st[1][1]) if st[0] == "leaf4" else (len(st[2][1]) if st[0] == "back" else len(st[3][1])))
        for st in basis
    ])
    assert np.linalg.norm(N0_diag @ RA - RA @ N0_diag) < 1e-14
    assert np.linalg.norm(N1_diag @ RA - RA @ N1_diag) < 1e-14
    return dim


def check_dirichlet_dummy_chain_schur_and_telescoping() -> None:
    """Check zero-query Dirichlet dummy chain DST sine modes, Schur-complement
    dispersion under 7% mismatch, and exact telescoping overlap denominator sqrt(R_1)."""
    c1, c2 = 4, 14
    L = c1 + c2
    q1, p = 1e-2, 0.09
    qf = q1 * p
    q_nom = qf * 0.93
    M_g, M_b, M_m = qf, q1 - qf, 1.0 - q1
    w2 = 1.0 / np.sqrt(q1)
    ew = [1.0] * c1 + [w2] * c2
    R1 = c1 + c2 / w2
    N_box = 8

    E_id = {}
    for n in range(N_box):
        for d in range(1, L + 1):
            E_id[("g", n, d)] = len(E_id)
        for d in range(1, L + 1):
            E_id[("b", n, d)] = len(E_id)
        for d in range(1, c1 + 1):
            E_id[("m", n, d)] = len(E_id)
    for d in range(1, L + 1):
        E_id[("dL", d)] = len(E_id)
    dim_E = len(E_id)

    A_id, B_id = {}, {}
    for n in range(N_box):
        A_id[("u", n)] = len(A_id)
        for d in range(2, L, 2):
            A_id[("g", n, d)] = len(A_id)
        for d in range(2, L + 1, 2):
            A_id[("b", n, d)] = len(A_id)
        for d in range(2, c1 + 1, 2):
            A_id[("m", n, d)] = len(A_id)
        for d in range(1, L, 2):
            B_id[("g", n, d)] = len(B_id)
            B_id[("b", n, d)] = len(B_id)
        for d in range(1, c1, 2):
            B_id[("m", n, d)] = len(B_id)
    for d in range(2, L, 2):
        A_id[("dL", d)] = len(A_id)
    for d in range(1, L, 2):
        B_id[("dL", d)] = len(B_id)

    PA = np.zeros((len(A_id), dim_E))
    PB = np.zeros((len(B_id), dim_E))
    P_back = (q_nom * w2) / (1.0 + q_nom * w2)
    P_fwd = 1.0 - P_back
    deg_g = [0.0] + [ew[d - 1] + ew[d] for d in range(1, L)]
    deg_b = [0.0] + [ew[d - 1] + ew[d] for d in range(1, L)] + [ew[L - 1]]
    deg_m = [0.0] + [ew[d - 1] + ew[d] for d in range(1, c1)] + [ew[c1 - 1]]

    for n in range(N_box):
        iu = A_id[("u", n)]
        PA[iu, E_id[("g", n, 1)]] = np.sqrt(P_fwd * M_g)
        PA[iu, E_id[("b", n, 1)]] = np.sqrt(P_fwd * M_b)
        PA[iu, E_id[("m", n, 1)]] = np.sqrt(P_fwd * M_m)
        if n >= 1:
            PA[iu, E_id[("g", n - 1, L)]] = np.sqrt(P_back)
        else:
            PA[iu, E_id[("dL", L)]] = np.sqrt(P_back)
        for d in range(2, L, 2):
            ia = A_id[("g", n, d)]
            PA[ia, E_id[("g", n, d)]] = np.sqrt(ew[d - 1] / deg_g[d])
            PA[ia, E_id[("g", n, d + 1)]] = np.sqrt(ew[d] / deg_g[d])
        for d in range(2, L + 1, 2):
            ia = A_id[("b", n, d)]
            PA[ia, E_id[("b", n, d)]] = np.sqrt(ew[d - 1] / deg_b[d])
            if d < L:
                PA[ia, E_id[("b", n, d + 1)]] = np.sqrt(ew[d] / deg_b[d])
        for d in range(2, c1 + 1, 2):
            ia = A_id[("m", n, d)]
            PA[ia, E_id[("m", n, d)]] = np.sqrt(ew[d - 1] / deg_m[d])
            if d < c1:
                PA[ia, E_id[("m", n, d + 1)]] = np.sqrt(ew[d] / deg_m[d])
        for d in range(1, L, 2):
            ib = B_id[("g", n, d)]
            PB[ib, E_id[("g", n, d)]] = 1.0 / np.sqrt(2.0)
            PB[ib, E_id[("g", n, d + 1)]] = 1.0 / np.sqrt(2.0)
            ib = B_id[("b", n, d)]
            PB[ib, E_id[("b", n, d)]] = 1.0 / np.sqrt(2.0)
            PB[ib, E_id[("b", n, d + 1)]] = 1.0 / np.sqrt(2.0)
        for d in range(1, c1, 2):
            ib = B_id[("m", n, d)]
            PB[ib, E_id[("m", n, d)]] = 1.0 / np.sqrt(2.0)
            PB[ib, E_id[("m", n, d + 1)]] = 1.0 / np.sqrt(2.0)
    for d in range(2, L, 2):
        ia = A_id[("dL", d)]
        PA[ia, E_id[("dL", d)]] = np.sqrt(ew[d - 1] / deg_g[d])
        PA[ia, E_id[("dL", d + 1)]] = np.sqrt(ew[d] / deg_g[d])
    for d in range(1, L, 2):
        ib = B_id[("dL", d)]
        PB[ib, E_id[("dL", d)]] = 1.0 / np.sqrt(2.0)
        PB[ib, E_id[("dL", d + 1)]] = 1.0 / np.sqrt(2.0)

    assert np.allclose(PA @ PA.T, np.eye(len(A_id)), atol=1e-14)
    assert np.allclose(PB @ PB.T, np.eye(len(B_id)), atol=1e-14)
    Dmat = PA @ PB.T
    U_svd, svals, Vt_svd = np.linalg.svd(Dmat, full_matrices=False)
    u_indices = [A_id[("u", n)] for n in range(N_box)]
    g0 = 0.5 * (np.sqrt(M_g) - np.sqrt(q_nom)) ** 2
    h = np.sqrt(M_g * q_nom)

    for m in range(1, N_box + 1):
        alpha_m = U_svd[:, m - 1]
        beta_m = Vt_svd[m - 1, :]
        k_m = np.pi * m / (N_box + 1)
        exact_sine = np.array([np.sqrt(2.0 / (N_box + 1)) * np.sin(k_m * (n + 1)) for n in range(N_box)])
        if np.dot(alpha_m[u_indices], exact_sine) < 0:
            alpha_m = -alpha_m
            beta_m = -beta_m
        psi_u = alpha_m[u_indices]
        Z_m_inv = np.linalg.norm(psi_u)
        Z_m = 1.0 / Z_m_inv
        assert np.linalg.norm(psi_u / Z_m_inv - exact_sine) < 1e-9

        th = float(np.arccos(np.clip(svals[m - 1], -1.0, 1.0)))
        x1, x2 = c1 * th, c2 * th
        B_t = np.cos(x1) * np.sin(x2) / w2 + np.sin(x1) * np.cos(x2)
        G_val = (
            M_m * 0.5 * np.tan(x1) * B_t
            + M_b * 0.5 * (np.tan(x1) + w2 * np.tan(x2)) * B_t / (1.0 - w2 * np.tan(x1) * np.tan(x2))
            + M_g * 0.5 * (1.0 - np.cos(x1) * np.cos(x2) + np.sin(x1) * np.sin(x2) / w2)
            + q_nom * 0.5 * (1.0 - np.cos(x1) * np.cos(x2) + w2 * np.sin(x1) * np.sin(x2))
        )
        rhs = g0 + 2.0 * h * (np.sin(k_m / 2.0) ** 2)
        assert abs(G_val - rhs) / rhs < 1e-8

        a_m = PA.T @ alpha_m
        b_m = PB.T @ beta_m
        raw_c = b_m - svals[m - 1] * a_m
        sin_th_exact = float(np.linalg.norm(raw_c))
        assert abs(sin_th_exact - np.sin(th)) < 1e-9
        c_m = raw_c / sin_th_exact
        th_exact = float(np.arcsin(sin_th_exact))

        Z_k = 4.0 * np.sin(k_m / 2.0) ** 2
        c_riesz = np.zeros(dim_E)
        for d in range(1, L + 1):
            sgn = (-1.0) ** (d - 1)
            c_riesz[E_id[("dL", d)]] = (sgn / np.sqrt(ew[d - 1] * R1)) * exact_sine[0] / np.sqrt(Z_k)
        for n in range(N_box):
            s_next = exact_sine[n + 1] if (n + 1 < N_box) else 0.0
            diff_s = (s_next - exact_sine[n]) / np.sqrt(Z_k)
            for d in range(1, L + 1):
                sgn = (-1.0) ** (d - 1)
                c_riesz[E_id[("g", n, d)]] = (sgn / np.sqrt(ew[d - 1] * R1)) * diff_s
        assert abs(np.linalg.norm(c_riesz) - 1.0) < 1e-12

        ov_svd = float(np.dot(c_riesz, c_m))
        ov_formula = (
            (np.sqrt(P_fwd) / np.tan(th_exact))
            / (Z_m * np.sqrt(R1) * np.sqrt(Z_k))
            * 0.5
            * (np.sqrt(q_nom) + np.sqrt(M_g))
            * Z_k
        )
        assert abs(ov_svd - ov_formula) < 1e-9


def check_bloch_velocity_and_zero_flat_leak() -> None:
    """Check K = 3 Bloch velocity at level-80 parameters (c1 = 4, c2 = 14) and zero
    flat-band projection of |pi>."""
    K = 3
    q1, p = 9.866199e-08, 0.086005
    qf = q1 * p
    M_gk, M_bk, M_m = qf / K, (q1 - qf) / K, 1.0 - q1
    w2 = 1.0 / np.sqrt(q1)
    ew = [1.0] * C1_LEN + [w2] * C2_LEN
    u_vec = np.array([0.95, 0.65, 0.30])
    c_vec = u_vec / np.linalg.norm(u_vec)

    v_id, v_side = {}, []

    def add_v(key, side):
        idx = len(v_side)
        v_id[key] = idx
        v_side.append(side)
        return idx

    add_v(("u",), 0)
    for k in range(K):
        for d in range(1, L_CELL_WALK):
            add_v(("g", k, d), d % 2)
        for d in range(1, L_CELL_WALK + 1):
            add_v(("b", k, d), d % 2)
    for d in range(1, C1_LEN + 1):
        add_v(("m", d), d % 2)

    edges = []
    for k in range(K):
        for d in range(L_CELL_WALK):
            v1 = v_id[("u",)] if d == 0 else v_id[("g", k, d)]
            v2 = v_id[("u",)] if d == L_CELL_WALK - 1 else v_id[("g", k, d + 1)]
            vA, vB = (v1, v2) if v_side[v1] == 0 else (v2, v1)
            shift = np.zeros(K)
            if d == L_CELL_WALK - 1:
                shift[k] = 1.0
            edges.append((vA, vB, M_gk * ew[d], shift, "g", k, d))
        for d in range(L_CELL_WALK):
            v1 = v_id[("u",)] if d == 0 else v_id[("b", k, d)]
            v2 = v_id[("b", k, d + 1)]
            vA, vB = (v1, v2) if v_side[v1] == 0 else (v2, v1)
            edges.append((vA, vB, M_bk * ew[d], np.zeros(K), "b", k, d))
    for d in range(C1_LEN):
        v1 = v_id[("u",)] if d == 0 else v_id[("m", d)]
        v2 = v_id[("m", d + 1)]
        vA, vB = (v1, v2) if v_side[v1] == 0 else (v2, v1)
        edges.append((vA, vB, M_m * ew[d], np.zeros(K), "m", -1, d))

    num_V, num_E = len(v_side), len(edges)
    deg = np.zeros(num_V)
    for vA, vB, w, *_ in edges:
        deg[vA] += w
        deg[vB] += w

    def build_Q(kvec):
        PA = np.zeros((num_V, num_E), dtype=complex)
        PB = np.zeros((num_V, num_E), dtype=complex)
        for e_idx, (vA, vB, w, shift, *_) in enumerate(edges):
            PA[vA, e_idx] = np.exp(1j * np.dot(kvec, shift)) * np.sqrt(w / deg[vA])
            PB[vB, e_idx] = np.sqrt(w / deg[vB])
        RA = 2.0 * (PA.conj().T @ PA) - np.eye(num_E)
        RB = 2.0 * (PB.conj().T @ PB) - np.eye(num_E)
        return RB @ RA

    W_cell = C1_LEN + C2_LEN * q1 * w2
    R_cell_k = (C1_LEN + C2_LEN / w2) / M_gk
    pi_vec = np.array([np.sqrt(w / W_cell) for (_, _, w, *_) in edges], dtype=complex)
    flow_vec = np.zeros(num_E, dtype=complex)
    for e_idx, (_, _, w, _, kind, k_idx, d) in enumerate(edges):
        if kind == "g":
            sgn = -1.0 if (d % 2 == 0) else +1.0
            flow_vec[e_idx] = c_vec[k_idx] * sgn / np.sqrt(w * R_cell_k)
    phi_plus = (pi_vec + flow_vec) / np.sqrt(2.0)

    Q0 = build_Q(np.zeros(K))
    assert np.linalg.norm(Q0 @ phi_plus - phi_plus) < 1e-13
    dk = 1e-6
    v_pred = (2.0 * np.sqrt(qf) / (C1_LEN + C2_LEN * np.sqrt(q1))) / np.sqrt(K) * c_vec
    for j in range(K):
        ek = np.zeros(K)
        ek[j] = dk
        dQ = (build_Q(ek) - build_Q(-ek)) / (2 * dk)
        vel_j = float(np.real(np.vdot(phi_plus, -1j * (Q0.conj().T @ dQ) @ phi_plus)))
        assert abs(vel_j / v_pred[j] - 1.0) < 1e-8

    kv = 0.05 * c_vec + 0.02 * np.array([c_vec[1], -c_vec[0], 0.0])
    T_s, Z_s = schur(build_Q(kv), output="complex")
    d_angs = np.angle(np.diag(T_s))
    ov2 = np.abs(Z_s.conj().T @ pi_vec) ** 2
    p_flat = float(sum(o2 for a, o2 in zip(d_angs, ov2) if abs(a) < 1e-11))
    p_ac = float(sum(o2 for a, o2 in zip(d_angs, ov2) if 1e-11 <= abs(a) <= 1e-3))
    assert p_flat < 1e-15 and p_ac > 0.999999


def check_1d_riesz_and_second_moment_identity() -> None:
    """Check 1D Riesz operator identity, odd-extended Fourier second-moment identity,
    and Yukawa pole decomposition H_z(k) = (1 + z/2 + cos k)/2 - (z + z^2/4)/(z + 2 - 2 cos k)."""
    N_grid = 256
    ks = 2 * np.pi * np.arange(N_grid) / N_grid
    Z_perp = 0.07
    Z_k = Z_perp + 4.0 * np.sin(ks / 2.0) ** 2
    M_k = 1.0 / np.sqrt(Z_k)
    grad_k = np.exp(1j * ks) - 1.0
    rng = np.random.default_rng(42)
    ns = np.arange(N_grid)
    env = np.where((ns >= 40) & (ns <= 120), np.sin(np.pi * (ns - 40) / 80) ** 4, 0.0)
    g1 = env * (rng.standard_normal(N_grid) + 1j * rng.standard_normal(N_grid))
    g2 = env * (rng.standard_normal(N_grid) + 1j * rng.standard_normal(N_grid))
    Mg1, Mg2 = np.fft.ifft(M_k * np.fft.fft(g1)), np.fft.ifft(M_k * np.fft.fft(g2))
    dMg1, dMg2 = np.fft.ifft(grad_k * M_k * np.fft.fft(g1)), np.fft.ifft(grad_k * M_k * np.fft.fft(g2))
    lhs = Z_perp * np.vdot(Mg1, (ns + 1.0) * Mg2) + np.vdot(dMg1, (ns + 1.5) * dMg2)
    rhs = np.vdot(g1, (ns + 1.0) * g2)
    assert abs(lhs - rhs) / abs(rhs) < 1e-14

    N_f = 8192
    kf = np.linspace(-np.pi, np.pi, N_f, endpoint=False)
    z0 = 0.02
    T0 = 500.0
    Zk = z0 + 4.0 * np.sin(kf / 2.0) ** 2
    thk = 0.01 * np.sqrt(Zk)
    thp = 0.01 * np.sin(kf) / np.sqrt(Zk)
    phi_hat = (1.0 - np.exp(-2j * kf)) / np.sqrt(2.0)
    u_hat = phi_hat - np.exp(2j * kf) * np.conj(phi_hat)
    lhs_exact = float(np.mean(10.0 + 4 * T0**2 * (thp**2) * (np.abs(u_hat) ** 2) + (z0 * np.cos(kf / 2.0) ** 2 / Zk**2) * (np.sin(2 * T0 * thk) ** 2) * (np.abs(u_hat) ** 2)))
    rhs_no_cross = float(2.0 * np.mean(5.0 + 4 * T0**2 * (thp**2) * (np.abs(phi_hat) ** 2) + (z0 * np.cos(kf / 2.0) ** 2 / Zk**2) * (np.abs(phi_hat) ** 2)))
    assert lhs_exact > rhs_no_cross + 0.25

    H_exact = (np.sin(kf) ** 2) / Zk
    H_yuk = 0.5 * (1.0 + 0.5 * z0 + np.cos(kf)) - (z0 + 0.25 * z0**2) / (z0 + 2.0 - 2.0 * np.cos(kf))
    assert np.max(np.abs(H_exact - H_yuk)) < 1e-14


def check_qsp_curvature() -> None:
    """Check 1 - S_f phase-gate insertion cubic curvature 1/54 + 4/27 * p and Chebyshev alternation."""
    for p21 in [0.0, 0.05, 0.086, 0.25]:
        th1 = 1e-4
        s1, c1 = np.sin(th1), np.cos(th1)
        u0 = np.array([s1 * np.sqrt(p21), s1 * np.sqrt(1 - p21), c1], dtype=complex)
        S0 = np.eye(3) - 2.0 * np.outer(u0, u0)
        S1 = np.diag([-1.0, -1.0, 1.0])
        G_step = -S0 @ S1
        S_bad = np.diag([1.0, -1.0, 1.0])
        r1, r2 = 50, 100
        x = (2 * (r1 + r2) + 1) * th1
        psi_ins = np.linalg.matrix_power(G_step, r2) @ S_bad @ np.linalg.matrix_power(G_step, r1) @ u0
        if p21 > 0:
            amp_ins = abs(psi_ins[0]) / np.sqrt(p21)
            curv_num = (x - amp_ins) / (x**3)
            curv_exact = 1.0 / 54.0 + (4.0 / 27.0) * p21
            assert abs(curv_num - curv_exact) < 5e-4
            assert 9.0 * curv_exact > 1.0 / 6.0

    for A_odd in [1, 3, 5, 7, 9]:
        ys = [np.sin((2 * j - A_odd) * np.pi / (2 * A_odd)) for j in range(A_odd + 1)]
        vals = [np.sin(A_odd * np.arcsin(y)) for y in ys]
        for j, v in enumerate(vals):
            expected = (-1.0) ** (j + (A_odd + 1) // 2)
            assert abs(v - expected) < 1e-14
        x_mid = 0.5 * np.sin(np.pi / (2 * A_odd))
        assert 0.0 < np.sin(A_odd * np.arcsin(x_mid)) < 1.0


# ============================================================================
# 4. Overlap counts, binary powering, and exact odd/zero-extended 1D moments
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


def exact_l2_32() -> iv.mpf:
    rho = U >> 32
    w1 = WIDTHS[0]
    G0 = 2 * LOW_1 - 1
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
    return root(I(sum_sq) / (I(rho) ** 2 * I(2 * w1)))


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


def sin4_exact_1d_moments_iv(L0: int, a_iv: iv.mpf) -> dict[str, iv.mpf]:
    """120-digit interval computation of 1D trigonometric moments of the finite-support
    sin^4 packet w_n = sqrt(8/(35*H0))*(1 - cos((n+1)*th))^2 on 0 <= n <= L0-1,
    modulated by e^{i*a*n}, computing both zero-extended Fourier moments (z_m2, z_m4, z_m6)
    and exact odd-extended half-line sine-transform moments (z_m2_odd, z_m4_odd, z_m6_odd)."""
    H0 = L0 + 1
    assert H0 >= 20
    th = 2 * iv.pi / I(H0)
    ca, sa = iv.cos(a_iv), iv.sin(a_iv)
    cw = root(I(8) / I(35 * H0))

    def f_per(n_idx: int) -> iv.mpf:
        return cw * (1 - iv.cos(I(n_idx + 1) * th)) ** 2

    def w_fin(n_idx: int) -> iv.mpf:
        return f_per(n_idx) if (0 <= n_idx < L0) else I(0)

    modes = [
        (I(0), I(18) / I(35)),
        (th, I(8) / I(35)),
        (-th, I(8) / I(35)),
        (2 * th, I(1) / I(70)),
        (-2 * th, I(1) / I(70)),
    ]

    def mul_stencil(st1: dict[int, iv.mpf], st2: dict[int, iv.mpf]) -> dict[int, iv.mpf]:
        out: dict[int, iv.mpf] = {}
        for k1, v1 in st1.items():
            for k2, v2 in st2.items():
                out[k1 + k2] = out.get(k1 + k2, I(0)) + v1 * v2
        return out

    def eval_stencil_at(st: dict[int, iv.mpf], func, n_idx: int) -> iv.mpf:
        tot = I(0)
        for sh, coeff in st.items():
            tot += coeff * func(n_idx + sh)
        return tot

    def exact_inner_sq(st_re: dict[int, iv.mpf], st_im: dict[int, iv.mpf], deg: int) -> iv.mpf:
        per_val = I(0)
        for om, wt in modes:
            re_m, im_m = I(0), I(0)
            for sh, c in st_re.items():
                re_m += c * iv.cos(I(sh) * om)
                im_m += c * iv.sin(I(sh) * om)
            for sh, c in st_im.items():
                re_m -= c * iv.sin(I(sh) * om)
                im_m += c * iv.cos(I(sh) * om)
            per_val += wt * (re_m * re_m + im_m * im_m)

        b_per = list(range(-1, deg)) + list(range(L0 - deg, L0))
        b_fin = list(range(-deg, deg)) + list(range(L0 - deg, L0 + deg))
        sub_per = I(0)
        for n_idx in b_per:
            vr = eval_stencil_at(st_re, f_per, n_idx)
            vi = eval_stencil_at(st_im, f_per, n_idx)
            sub_per += vr * vr + vi * vi
        add_fin = I(0)
        for n_idx in b_fin:
            vr = eval_stencil_at(st_re, w_fin, n_idx)
            vi = eval_stencil_at(st_im, w_fin, n_idx)
            add_fin += vr * vr + vi * vi
        res = per_val - sub_per + add_fin
        assert res.a >= 0
        return res

    Dz1_re = {0: 2 * ca, 1: -ca, -1: -ca}
    Dz1_im = {1: -sa, -1: sa}
    Ds1_re = {0: -sa, 1: sa / 2, -1: sa / 2}
    Ds1_im = {1: -ca / 2, -1: ca / 2}

    e_1mcos = sum(wt * (1 - iv.cos(om)) for om, wt in modes)
    assert abs(w_fin(-1).b) == 0 and abs(f_per(-1).b) < 1e-100
    z_m1 = 2 * ca * e_1mcos
    s_m1 = -sa * e_1mcos

    def mul_cplx_stencil(r1, i1, r2, i2):
        rr = mul_stencil(r1, r2)
        ii = mul_stencil(i1, i2)
        re = {k: rr.get(k, I(0)) - ii.get(k, I(0)) for k in set(rr) | set(ii)}
        ri = mul_stencil(r1, i2)
        ir = mul_stencil(i1, r2)
        im = {k: ri.get(k, I(0)) + ir.get(k, I(0)) for k in set(ri) | set(ir)}
        return re, im

    Dz2_re, Dz2_im = mul_cplx_stencil(Dz1_re, Dz1_im, Dz1_re, Dz1_im)
    Dz3_re, Dz3_im = mul_cplx_stencil(Dz2_re, Dz2_im, Dz1_re, Dz1_im)
    Ds2_re, Ds2_im = mul_cplx_stencil(Ds1_re, Ds1_im, Ds1_re, Ds1_im)
    Ds3_re, Ds3_im = mul_cplx_stencil(Ds2_re, Ds2_im, Ds1_re, Ds1_im)

    z_m2 = exact_inner_sq(Dz1_re, Dz1_im, 1)
    z_m4 = exact_inner_sq(Dz2_re, Dz2_im, 2)
    z_m6 = exact_inner_sq(Dz3_re, Dz3_im, 3)

    def cplx_zero(n_idx: int) -> tuple[iv.mpf, iv.mpf]:
        w = w_fin(n_idx)
        return (w * iv.cos(a_iv * n_idx), w * iv.sin(a_iv * n_idx))

    def cplx_odd(n_idx: int) -> tuple[iv.mpf, iv.mpf]:
        if n_idx >= 0:
            return cplx_zero(n_idx)
        if n_idx == -1:
            return (I(0), I(0))
        r_v, i_v = cplx_zero(-2 - n_idx)
        return (-r_v, -i_v)

    def apply_Dz_raw(arr: dict[int, tuple[iv.mpf, iv.mpf]]) -> dict[int, tuple[iv.mpf, iv.mpf]]:
        out: dict[int, tuple[iv.mpf, iv.mpf]] = {}
        z00 = (I(0), I(0))
        for n_idx in range(-9, 10):
            c0 = arr.get(n_idx, z00)
            cp = arr.get(n_idx + 1, z00)
            cm = arr.get(n_idx - 1, z00)
            out[n_idx] = (2 * ca * c0[0] - cp[0] - cm[0], 2 * ca * c0[1] - cp[1] - cm[1])
        return out

    zm = {n_idx: cplx_zero(n_idx) for n_idx in range(-12, 13)}
    om_map = {n_idx: cplx_odd(n_idx) for n_idx in range(-12, 13)}
    odd_diffs: list[iv.mpf] = []
    for r in (1, 2, 3):
        zm = apply_Dz_raw(zm)
        om_map = apply_Dz_raw(om_map)
        s_z = sum(zm[n_idx][0] ** 2 + zm[n_idx][1] ** 2 for n_idx in range(-r, r))
        s_o = sum(om_map[n_idx][0] ** 2 + om_map[n_idx][1] ** 2 for n_idx in range(0, r))
        odd_diffs.append(s_o - s_z)

    z_m2_odd = z_m2 + odd_diffs[0]
    z_m4_odd = z_m4 + odd_diffs[1]
    z_m6_odd = z_m6 + odd_diffs[2]
    assert z_m2_odd.a > 0 and z_m4_odd.a > 0 and z_m6_odd.a > 0

    return {
        "z0": 2 * (1 - ca),
        "z_m1": z_m1,
        "z_m2": z_m2,
        "z_m4": z_m4,
        "z_m6": z_m6,
        "z_m2_odd": z_m2_odd,
        "z_m4_odd": z_m4_odd,
        "z_m6_odd": z_m6_odd,
        "s_m1": s_m1,
        "s_m2": exact_inner_sq(Ds1_re, Ds1_im, 1),
        "s_m4": exact_inner_sq(Ds2_re, Ds2_im, 2),
        "s_m6": exact_inner_sq(Ds3_re, Ds3_im, 3),
        "e_1mcos": e_1mcos,
        "w0_sq": w_fin(0) ** 2,
    }


def check_odd_extended_moments_vs_quadrature() -> None:
    """Check odd-extended moments at L0 = 30 against continuous half-line sine quadrature (< 1e-13)."""
    L0 = 30
    a_val = 0.25
    m_iv = sin4_exact_1d_moments_iv(L0, I("0.25"))
    H0 = L0 + 1
    th0 = 2.0 * np.pi / H0
    cw = np.sqrt(8.0 / (35.0 * H0))
    ns = np.arange(L0)
    phi = cw * ((1.0 - np.cos((ns + 1) * th0)) ** 2) * np.exp(1j * a_val * ns)
    assert abs(np.sum(np.abs(phi) ** 2) - 1.0) < 1e-14

    M_q = 4096
    ks = (np.arange(M_q) + 0.5) * np.pi / M_q
    S_mat = np.sin(np.outer(ks, ns + 1))
    spec = (2.0 / np.pi) * (np.abs(S_mat @ phi) ** 2) * (np.pi / M_q)
    assert abs(np.sum(spec) - 1.0) < 1e-13
    Z_k = 4.0 * np.sin(ks / 2.0) ** 2
    z0 = 2.0 * (1.0 - np.cos(a_val))
    for deg, key in [(1, "z_m1"), (2, "z_m2_odd"), (4, "z_m4_odd"), (6, "z_m6_odd")]:
        num_val = float(np.sum(((Z_k - z0) ** deg) * spec))
        iv_val = float(m_iv[key].a)
        assert abs(num_val - iv_val) / max(1e-30, abs(iv_val)) < 1e-13


# ============================================================================
# 5. Zero-Loss Walk-Family Ceilings and Exact Crossing Windows
# ============================================================================
def certify_walk_family_ceilings() -> dict:
    """Certify the zero-loss rate-1/4 ideal ceiling and zero-loss Belovs ceiling
    for the acoustic bipartite walk family across [L_*, |V|] and [l_*, h_*]."""
    rho = U >> 32
    l2_32 = exact_l2_32()
    wide_l2 = I(1)
    for w in WIDTHS[1:]:
        wide_l2 *= root(1 - I(rho**2 - 1) / I(3 * rho * w))

    s32_full = rho + 2 * HIGH_1
    r32_full = I(2 * N * q * s32_full) / I(U) ** 2
    belovs_factor_full = 1 / (1 + I("3.5") * root(r32_full))

    def beta_ideal_at(Q_iv: iv.mpf) -> iv.mpf:
        x = Q_iv * H0_IV
        miss = 1 - x
        for _ in range(28):
            miss *= miss
        gW = (1 - miss) / x
        w_l2 = root(Q_iv * I(A0) / (I(q) ** 8)) * l2_32 * wide_l2
        return I(P) * P_UP_IV * gW * w_l2 * (I(q) / I(U)) ** (I(9) / 2) / 4

    def log_deriv_sign_check(Q_iv: iv.mpf) -> iv.mpf:
        x = Q_iv * H0_IV
        miss = 1 - x
        for _ in range(28):
            miss *= miss
        miss_m1 = miss / (1 - x)
        return I(W) * x * miss_m1 / (1 - miss) - I("0.5")

    for k in range(64):
        a_q = L_STAR + (5_750_000_000_000_000 - L_STAR) * k // 64
        b_q = L_STAR + (5_750_000_000_000_000 - L_STAR) * (k + 1) // 64
        assert log_deriv_sign_check(iv.mpf([I(a_q).a, I(b_q).b])).a > 0
    for k in range(16):
        a_q = 5_750_000_000_000_000 + (5_900_000_000_000_000 - 5_750_000_000_000_000) * k // 16
        b_q = 5_750_000_000_000_000 + (5_900_000_000_000_000 - 5_750_000_000_000_000) * (k + 1) // 16
        assert beta_ideal_at(iv.mpf([I(a_q).a, I(b_q).b])).a > TARGET.b
    for k in range(256):
        a_q = 5_900_000_000_000_000 + (V_TOTAL - 5_900_000_000_000_000) * k // 256
        b_q = 5_900_000_000_000_000 + (V_TOTAL - 5_900_000_000_000_000) * (k + 1) // 256
        assert log_deriv_sign_check(iv.mpf([I(a_q).a, I(b_q).b])).b < 0

    def find_window(fn):
        lo_a, hi_a = L_STAR, Q_PK
        assert fn(I(lo_a)).b < TARGET.a and fn(I(hi_a)).a > TARGET.b
        while hi_a - lo_a > 1:
            mid = (lo_a + hi_a) // 2
            if fn(I(mid)).a > TARGET.b:
                hi_a = mid
            else:
                lo_a = mid
        q_lo = hi_a
        assert fn(I(q_lo)).a > TARGET.b and fn(I(q_lo - 1)).b < TARGET.a

        lo_b, hi_b = Q_PK, V_TOTAL
        assert fn(I(lo_b)).a > TARGET.b and fn(I(hi_b)).b < TARGET.a
        while hi_b - lo_b > 1:
            mid = (lo_b + hi_b) // 2
            if fn(I(mid)).a > TARGET.b:
                lo_b = mid
            else:
                hi_b = mid
        q_hi = lo_b
        assert fn(I(q_hi)).a > TARGET.b and fn(I(q_hi + 1)).b < TARGET.a
        return q_lo, q_hi

    Q_id_lo, Q_id_hi = find_window(beta_ideal_at)
    Q_bel_lo, Q_bel_hi = find_window(lambda x: beta_ideal_at(x) * belovs_factor_full)

    points = {
        "l_1": beta_ideal_at(I(LO_Q_RANK1)),
        "l_*": beta_ideal_at(I(LO_Q)),
        "Q_pk": beta_ideal_at(I(Q_PK)),
        "Q_est": beta_ideal_at(I(Q_EST_REF)),
        "Q_id_hi": beta_ideal_at(I(Q_id_hi)),
        "Q_id_hi+1": beta_ideal_at(I(Q_id_hi + 1)),
        "h_*": beta_ideal_at(I(HI_Q)),
        "h_1": beta_ideal_at(I(HI_Q_RANK1)),
    }
    c_req_hi = TARGET / (4 * points["h_*"])
    assert Q_id_lo == 4_769_308_145_359_370 and Q_id_hi == 7_109_137_382_198_520
    assert Q_bel_lo == 4_846_893_130_508_676 and Q_bel_hi == 7_000_980_534_860_020
    assert points["l_*"].a > TARGET.b and points["h_*"].b < TARGET.a
    return {
        "Q_ideal_window": (Q_id_lo, Q_id_hi),
        "Q_belovs_window": (Q_bel_lo, Q_bel_hi),
        "belovs_factor_full": belovs_factor_full,
        "points": points,
        "c_req_hi": c_req_hi,
    }


# ============================================================================
# 6. Schur-Complement Taylor-Jet Bounds and Multi-Sector Acoustic Walk
# ============================================================================
def certify_schur_jet_iv(
    q1_iv: iv.mpf,
    qf_hi: iv.mpf,
    delta: iv.mpf,
    w2_iv: iv.mpf,
    th_hi: iv.mpf,
) -> dict[str, iv.mpf]:
    """Certify uniform 120-digit interval bounds across all theta in [0, th_hi] via Jet3."""
    W_eff_lo = I(C1_LEN) + I(C2_LEN) * (1 - delta) * q1_iv * w2_iv
    W_eff_hi = I(C1_LEN) + I(C2_LEN) * (1 + delta) * q1_iv * w2_iv
    R_1 = I(C1_LEN) + I(C2_LEN) / w2_iv

    th_j = Jet3(iv.mpf([I(0).a, th_hi.b]), 1, 0, 0)
    x1, x2 = th_j * C1_LEN, th_j * C2_LEN
    s1, c1j, t1 = j_sin(x1), j_cos(x1), j_tan(x1)
    s2, c2j, t2 = j_sin(x2), j_cos(x2), j_tan(x2)
    B_j = c1j * s2 / w2_iv + s1 * c2j
    denom_j = Jet3(1) - t1 * t2 * w2_iv
    assert denom_j.v0.a > I("0.95")

    f_miss = t1 * B_j * I("0.5")
    f_bad = (t1 + t2 * w2_iv) * B_j / denom_j * I("0.5")
    f_ga = (Jet3(1) - c1j * c2j + s1 * s2 / w2_iv) * I("0.5")
    f_gc = (Jet3(1) - c1j * c2j + s1 * s2 * w2_iv) * I("0.5")

    r_m = f_miss.v2 / (I(C1_LEN) * R_1)
    r_b = f_bad.v2 / ((I(C1_LEN) + I(C2_LEN) * w2_iv) * R_1)
    r_ga = f_ga.v2 / (I(C1_LEN**2 + C2_LEN**2) / 2 + I(C1_LEN * C2_LEN) / w2_iv)
    r_gc = f_gc.v2 / (I(C1_LEN**2 + C2_LEN**2) / 2 + I(C1_LEN * C2_LEN) * w2_iv)

    e_m = max(I(1) - I(r_m.a), I(r_m.b) - I(1))
    e_b = max(I(1) - I(r_b.a), I(r_b.b) - I(1))
    e_g = max(I(1) - I(r_ga.a), I(r_ga.b) - I(1), I(1) - I(r_gc.a), I(r_gc.b) - I(1))

    w_miss_hi = I(C1_LEN) / W_eff_lo
    w_bad_hi = (1 + delta) * q1_iv * (I(C1_LEN) + I(C2_LEN) * w2_iv) / W_eff_lo
    w_good_hi = 2 * (1 + delta) * qf_hi * (I(C1_LEN) + I(C2_LEN) * w2_iv) / W_eff_lo
    eps_G2 = w_miss_hi * e_m + w_bad_hi * e_b + w_good_hi * (e_g + delta)

    def abs_hi(x: iv.mpf) -> iv.mpf:
        return max(I(abs(x.a)), I(abs(x.b)))

    G3_abs_hi = (
        abs_hi(f_miss.v3)
        + (1 + delta) * q1_iv * abs_hi(f_bad.v3)
        + (1 + delta) * qf_hi * (abs_hi(f_ga.v3) + abs_hi(f_gc.v3))
    )
    G3_norm_hi = G3_abs_hi / (W_eff_lo * R_1)

    x1_hi, x2_hi = I(C1_LEN) * th_hi, I(C2_LEN) * th_hi
    rho_min = iv.cos(x1_hi) * iv.cos(x2_hi) - w2_iv * iv.sin(x1_hi) * iv.sin(x2_hi)
    assert rho_min.a > I("0.95")
    dev_miss = 1 / iv.cos(x1_hi) - 1
    dev_bad = 1 / rho_min - 1

    w_miss_A = I(3) / W_eff_lo
    w_bad_A = (1 + delta) * q1_iv * (I(3) + I(14) * w2_iv) / W_eff_lo
    w_good_A = (1 + delta) * qf_hi * (I(3) + I(13) * w2_iv) / W_eff_lo
    w_good_A_umb = w_good_A + delta * qf_hi * w2_iv / W_eff_lo

    eps_Z2_hi = (
        w_miss_A * ((1 + dev_miss) ** 2 - 1)
        + w_bad_A * ((1 + dev_bad) ** 2 - 1)
        + w_good_A * ((1 + dev_bad) ** 2 / (1 - delta) - 1)
        + delta * qf_hi * w2_iv / W_eff_lo
    )
    eps_Z2_lo_bz = w_good_A * ((1 + dev_bad) ** 2) * (1 + delta) + (delta / (1 - delta)) * qf_hi * (I(3) + I(14) * w2_iv) / W_eff_lo

    return {
        "th_hi": th_hi,
        "W_eff_lo": W_eff_lo,
        "W_eff_hi": W_eff_hi,
        "R_1": R_1,
        "eps_G2": eps_G2,
        "G3_norm_hi": G3_norm_hi,
        "rho_min": rho_min,
        "dev_miss": dev_miss,
        "dev_bad": dev_bad,
        "w_miss_A": w_miss_A,
        "w_bad_A": w_bad_A,
        "w_good_A": w_good_A,
        "w_good_A_umb": w_good_A_umb,
        "eps_Z2_hi": eps_Z2_hi,
        "eps_Z2_lo_bz": eps_Z2_lo_bz,
    }


def certify_acoustic_walk(
    b: int,
    K: int,
    s: int,
    L0: int,
    kappa0_str: str,
    delta_str: str,
    A_prep: int = 467,
    onesided_wide: bool = True,
    env_lo_q: int = LO_Q,
    env_hi_q: int = HI_Q,
    count_list: list[int] | None = None,
) -> dict:
    """Certify the K-sector acoustic bipartite Szegedy walk in 120-digit interval arithmetic
    with preparation and Schur/junk envelopes valid for all Q in [env_lo_q, env_hi_q]."""
    assert env_lo_q <= LO_Q <= HI_Q <= env_hi_q
    rho = U >> b
    assert K >= 2 and s > 0 and s % (2 * K) == 0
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
    u_norm = root(sum(uk * uk for uk in u_ks))
    u_l2 = u_norm / root(I(K))
    c_ks = [uk / u_norm for uk in u_ks]

    C7 = prod(4 * (w - shrink_w) for w in WIDTHS[1:])
    q1 = I(2 * N * q * s) / I(U) ** 2
    hm = I(2 * q * s * C7) / I(U) ** 9
    hm_k = hm / I(K)
    assert 0 < env_hi_q * hm < q1 < 1

    w2_iv = 1 / root(q1)
    delta = I(delta_str)
    kappa0 = I(kappa0_str)

    ms = [sin4_exact_1d_moments_iv(L0, kappa0 * c_ks[k]) for k in range(K)]
    mus = [m["z0"] + m["z_m1"] for m in ms]
    vars_odd = [m["z_m2_odd"] - m["z_m1"] ** 2 for m in ms]
    vars_zero = [m["z_m2"] - m["z_m1"] ** 2 for m in ms]
    vars_max = [iv.mpf([min(vo.a, vz.a), max(vo.b, vz.b)]) for vo, vz in zip(vars_odd, vars_zero)]
    assert all(v.a > 0 and mu.a > 0 for v, mu in zip(vars_odd, mus))
    Z_mean = sum(mus)
    Z_var_odd = sum(vars_odd)
    Z_var_max = sum(vars_max)

    mu4s_odd = [8 * (m["z_m4_odd"] + m["z_m1"] ** 4) for m in ms]
    mu6s_odd = [32 * (m["z_m6_odd"] + m["z_m1"] ** 6) for m in ms]
    mu4s_max = [8 * (max(m["z_m4_odd"], m["z_m4"], key=lambda x: x.b) + m["z_m1"] ** 4) for m in ms]
    mu6s_max = [32 * (max(m["z_m6_odd"], m["z_m6"], key=lambda x: x.b) + m["z_m1"] ** 6) for m in ms]
    Z_c6_odd = sum(mu6s_odd) + 25 * sum(mu4s_odd) * Z_var_odd + 15 * (Z_var_odd**3)
    Z_c6_max = sum(mu6s_max) + 25 * sum(mu4s_max) * Z_var_max + 15 * (Z_var_max**3)

    tau = I("0.25")
    Z_cut = ((1 - tau) ** 2) * Z_mean
    p_tail_js: list[iv.mpf] = []
    for j in range(K):
        Z_mean_perp = Z_mean - mus[j]
        thresh_j = Z_mean_perp - Z_cut
        assert thresh_j.a > 0
        best_lam = 1000
        best_lp_f = 0.0
        for lam_try in [int(x) for x in np.geomspace(100, 50000, 80)]:
            if any(lam_try * float(mus[l].b) >= 40.0 for l in range(K) if l != j):
                continue
            lp_f = -lam_try * float(thresh_j.a) + sum(
                float(vars_odd[l].b)
                * (np.exp(lam_try * float(mus[l].b)) - 1.0 - lam_try * float(mus[l].b))
                / (float(mus[l].a) ** 2)
                for l in range(K)
                if l != j
            )
            if lp_f < best_lp_f:
                best_lp_f = lp_f
                best_lam = lam_try
        lam_iv = I(best_lam)
        log_pj = -lam_iv * thresh_j + sum(
            vars_odd[l] * (iv.exp(lam_iv * mus[l]) - 1 - lam_iv * mus[l]) / (mus[l] ** 2)
            for l in range(K)
            if l != j
        )
        assert log_pj.b < I("-20")
        p_tail_js.append(iv.exp(log_pj))
    p_tail_max = max(p_tail_js, key=lambda x: x.b)

    Z_hi = I(8) * Z_mean
    thresh_up = Z_hi - Z_mean
    p_tail_up = Z_c6_odd / (thresh_up**6)
    assert p_tail_up.b < I("1e-12")
    p_tail_all = p_tail_max

    H0_pkt = L0 + 1
    th0_pkt = 2 * iv.pi / I(H0_pkt)
    cw_pkt = root(I(8) / I(35 * H0_pkt))
    alpha_cut = 1 + Z_cut / 2 - root(Z_cut * (1 + Z_cut / 4))
    assert I(0) < alpha_cut < I(1)
    poly4_cut = (1 + 11 * alpha_cut + 11 * (alpha_cut**2) + (alpha_cut**3)) / ((1 - alpha_cut) ** 5)
    eps_cross_H = I("0.25") * alpha_cut * ((cw_pkt * (th0_pkt**4) / 4 * poly4_cut) ** 2)
    assert eps_cross_H.b < I("2.863e-21")

    W_eff_lo = I(C1_LEN) + I(C2_LEN) * (1 - delta) * q1 * w2_iv
    W_eff_hi = I(C1_LEN) + I(C2_LEN) * (1 + delta) * q1 * w2_iv
    R_1 = I(C1_LEN) + I(C2_LEN) / w2_iv
    qf_hi_all = I(env_hi_q) * hm
    g0_hi_all = (delta**2) / 4 * qf_hi_all

    th_max = I("1.02") * 2 * root(qf_hi_all / (W_eff_lo * R_1))
    sch_bz = certify_schur_jet_iv(q1, qf_hi_all, delta, w2_iv, th_max)
    assert I("0.5") * W_eff_lo * R_1 * (th_max**2) * (1 - sch_bz["eps_G2"]) > g0_hi_all + 2 * (1 + delta) * qf_hi_all

    th_pkt = I("1.02") * root(((1 + delta) * qf_hi_all * Z_hi / I(K) + 2 * g0_hi_all) / (W_eff_lo * R_1))
    assert th_pkt < th_max
    sch_pkt = certify_schur_jet_iv(q1, qf_hi_all, delta, w2_iv, th_pkt)
    assert (
        I("0.5") * W_eff_lo * R_1 * (th_pkt**2) * (1 - sch_pkt["eps_G2"])
        > g0_hi_all + I("0.5") * (1 + delta) * qf_hi_all * Z_hi / I(K)
    )

    eps_Z2_lo_pkt = (
        sch_pkt["w_good_A"] * ((1 + sch_pkt["dev_bad"]) ** 2) * (1 + delta) * (Z_hi / I(4 * K))
        + (delta / (1 - delta)) * qf_hi_all * (I(3) + I(14) * w2_iv) / W_eff_lo
    )
    eps_Z2_hi_pkt = sch_pkt["eps_Z2_hi"]
    rZ_lo = 1 / root(1 + eps_Z2_hi_pkt)
    rZ_hi = 1 / root(1 - eps_Z2_lo_pkt)
    rZ_dev = max(I(1) - rZ_lo, rZ_hi - I(1))

    dev_u_sq = (1 + (1 + delta) * qf_hi_all * w2_iv) / W_eff_lo * (rZ_dev**2)
    dev_m_sq = sch_pkt["w_miss_A"] * (max(I(1) - rZ_lo, rZ_hi * (1 + sch_pkt["dev_miss"]) - 1) ** 2)
    dev_b_sq = sch_pkt["w_bad_A"] * (max(I(1) - rZ_lo, rZ_hi * (1 + sch_pkt["dev_bad"]) - 1) ** 2)
    eps_loc_umb = root(dev_u_sq + dev_m_sq + dev_b_sq + 4 * p_tail_up)

    w_g2 = I(2) * (1 + delta) * qf_hi_all / W_eff_lo
    w_g4_16 = (1 + delta) * qf_hi_all * (I(1) + I(13) * w2_iv) / W_eff_lo
    c_L_max = I(C2_LEN) / (w2_iv * I(C1_LEN) * iv.cos(I(C1_LEN) * th_pkt) * iv.cos(I(C2_LEN) * th_pkt))
    cR_coeff_err = max(
        I(1) - rZ_lo * (1 - c_L_max) * (1 - delta),
        rZ_hi * (1 + sch_pkt["dev_bad"]) / (1 - delta) - I(1),
    )
    dev_g2_sq = (
        2
        * w_g2
        * (
            max(I(1) - rZ_lo * (1 - delta), rZ_hi * (1 + sch_pkt["dev_bad"]) / (1 - delta) - 1) ** 2
            + ((rZ_hi * (1 + sch_pkt["dev_bad"])) ** 2) * ((root(Z_mean / I(K)) + 2 * root(p_tail_up)) ** 2)
        )
    )
    e_env_diff_sq = (root(2 * ms[0]["e_1mcos"]) + 2 * root(p_tail_up)) ** 2
    dev_g4_16_sq = (
        3
        * w_g4_16
        * (
            (rZ_hi * c_L_max * (1 + delta)) ** 2
            + (cR_coeff_err**2)
            + e_env_diff_sq
        )
    )
    eps_loc = root(dev_u_sq + dev_m_sq + dev_b_sq + dev_g2_sq + dev_g4_16_sq + 4 * p_tail_up)
    eps_loc_X_full = root(
        dev_u_sq + dev_m_sq + dev_b_sq + 2 * sch_pkt["w_good_A"] * (cR_coeff_err**2 + (Z_mean / I(K))) + 4 * p_tail_up
    )
    assert eps_loc < I("1e-2") and eps_loc_umb < I("1e-2") and eps_loc_X_full < I("1e-2")

    W_true_hi = W_eff_hi + delta * qf_hi_all * w2_iv
    g0_rel_hi = (delta**2) * I(K) / (2 * root(1 - delta) * Z_cut)
    ov_riesz_lo = (
        root((1 - delta) / (1 + delta))
        * root(W_eff_lo / W_true_hi)
        * root(1 - sch_pkt["eps_G2"])
        * (1 - (th_pkt**2) / 2)
        / (root(1 + eps_Z2_hi_pkt) * root(1 + g0_rel_hi))
    )
    assert I("0.99") < ov_riesz_lo <= I(1)
    eps_C = root(2 * (1 - ov_riesz_lo) + 4 * (p_tail_all + p_tail_up))
    assert eps_C < I("1e-2")

    a0_k_lo = amplify_sin(A_prep, q1) * root(I(env_lo_q) * hm / (I(K) * q1))
    a_prep = 51
    while not (a_prep * a0_k_lo > I(11) / 7):
        a_prep += 2
    assert a_prep % 2 == 1 and a_prep >= 51
    u_prep = iv.sin(iv.pi / (2 * a_prep))
    assert u_prep < a0_k_lo
    sens = a_prep * u_prep / root(1 - ((1 + 2 * delta) * u_prep) ** 2)
    assert sens < I("1.6")
    assert 1 - (I("3.2") * delta) ** 2 > 1 - I(2) / L0

    m_prep_block = 4 * A_prep + 14
    Q_prep_list = K * (L0 - 1) * a_prep * m_prep_block

    a_cell = 51
    while not (a_cell * root(q1) > I(11) / 7):
        a_cell += 2
    assert a_cell % 2 == 1
    u_cell = iv.sin(iv.pi / (2 * a_cell))
    assert u_cell < root(q1)
    sens_cell = a_cell * u_cell / root(1 - ((1 + delta) * u_cell) ** 2)
    assert sens_cell < I("1.6")
    Q_prep_cell = 4 * a_cell + 34
    Q_prep_tot = Q_prep_list + Q_prep_cell

    T = (P - PRE_QUERIES - Q_prep_tot) // 2
    assert T > 0 and PRE_QUERIES + Q_prep_tot + 2 * T <= P < PRE_QUERIES + Q_prep_tot + 2 * (T + 1)

    d_cap = T // (L_CELL_WALK // 2) + K * L0 + 2
    assert d_cap == T // 9 + K * L0 + 2

    W_P2_lo = I(C1_LEN) + q1 * (1 + I(C2_LEN) * w2_iv) + I(env_lo_q) * hm * w2_iv
    eps_junk_sq = (
        (1 + delta) * q1 / W_P2_lo
        + ((1 + delta) / (1 - delta)) * I(env_hi_q) * hm * w2_iv / W_P2_lo
        + ((I("1.6") * delta) ** 2) * q1 * (1 + I(C2_LEN) * w2_iv) / W_P2_lo
    )
    assert eps_junk_sq < I("1e-2")

    dummy_bdry_err = root(sum(m["w0_sq"] for m in ms) * I(18) * qf_hi_all * w2_iv / W_eff_lo)
    eps_prep_state = I("3.2") * delta * root(I(K * L0) / 2) + I("2.6") * delta + dummy_bdry_err
    loss_prep = eps_prep_state * root(I(d_cap) * W * P_UP_IV)

    setup_ok = (1 - I(comb(N, 2)) * (I(1) / U + I(1) / V_SHORT)) * (1 - I(2 * comb(1 << 32, 2)) / U)
    comp_factor = (1 - I(1) / I(U) ** 9) ** 2

    v_center = sum(c_ks[j] * iv.sin(kappa0 * c_ks[j]) for j in range(K)) / root(Z_mean)
    assert I("0.99") < v_center < I(1)

    s_c = 1 / root(Z_cut)
    A1_norm = I(L0) + 2 * s_c
    A2_norm = I(L0**2) + 4 * s_c * I(L0) + 7 * (s_c**2)
    A3_norm = I(L0**3) + 6 * s_c * I(L0**2) + 21 * (s_c**2) * I(L0) + 41 * (s_c**3)

    C_young = root(I(8 * 3125) / I(46656))
    C_young_sub = root(I(2 * 3125) / I(46656))

    vel_factor_lo = (
        2
        * ((1 - delta) / root(1 + delta))
        * root(W_eff_lo)
        / (W_eff_hi * root(R_1))
        * root(1 - sch_bz["eps_G2"])
        / ((1 + sch_bz["eps_G2"]) * root(1 + g0_rel_hi))
    )
    vel_factor_hi = (
        2
        * ((1 + delta) / root(1 - delta))
        * root(W_eff_hi)
        / (W_eff_lo * root(R_1))
        * root(1 + sch_bz["eps_G2"])
        / (1 - sch_bz["eps_G2"])
    )
    vel_factor_mid = (vel_factor_lo + vel_factor_hi) / 2
    vel_factor_halfgap = (vel_factor_hi - vel_factor_lo) / 2
    vel_ratio_hi_lo = vel_factor_hi / vel_factor_lo

    # Include w_good_A_umb (with explicit +delta*w_2*q_{f,hi}/W_{eff,lo} umbrella mismatch):
    cs_coeff = 2 * root((eps_loc + eps_loc_umb) ** 2 + (eps_loc + eps_C) ** 2) + sch_pkt["w_good_A_umb"]

    def eval_at_Q(Q_cnt: int) -> dict[str, iv.mpf]:
        qf_nom = I(Q_cnt) * hm
        v_belovs_lo = vel_factor_lo * root(qf_nom)
        v_belovs_hi = vel_factor_hi * root(qf_nom)
        v_belovs_mid = vel_factor_mid * root(qf_nom)
        v_belovs_halfgap = vel_factor_halfgap * root(qf_nom)

        v_max_1d = v_belovs_hi / root(I(K))
        B_max = 2 * v_max_1d * I(T) * s_c
        thp_max = I("0.5") * v_max_1d * s_c
        th_min_cut = root((1 - delta) * qf_nom * Z_cut / (I(K) * W_eff_hi * R_1 * (1 + sch_bz["eps_G2"])))
        r_G2_G1 = (1 + sch_bz["eps_G2"]) / ((1 - sch_bz["eps_G2"]) * th_min_cut)
        r_G3_G1 = sch_bz["G3_norm_hi"] / ((1 - sch_bz["eps_G2"]) * th_min_cut)
        Bp_max = v_max_1d * I(T) * s_c + 2 * I(T) * r_G2_G1 * (thp_max**2)
        Bpp_max = (
            v_max_1d * I(T) * s_c
            + 3 * r_G2_G1 * thp_max * Bp_max
            + 2 * I(T) * r_G3_G1 * (thp_max**3)
        )

        n_weighted_clean = I(0)
        B_js: list[iv.mpf] = []
        loss_direct_tot = I(0)
        loss_cross_lead_tot = I(0)
        loss_cross_sub_tot = I(0)
        max_delta_cap = I(0)

        for j in range(K):
            m = ms[j]
            sa = iv.sin(kappa0 * c_ks[j])
            vj0 = sa / root(Z_mean)
            xbar_j = v_belovs_mid * I(T) * vj0 / root(I(K))
            t_j = xbar_j - I("1.5")
            s_cap_j = I(d_cap) - xbar_j - I(2)
            assert t_j.a > 0 and s_cap_j.a > 0

            d_main = (1 - I("1.5") * p_tail_js[j]) * vj0
            d_shift = (-m["s_m1"]) / root(Z_mean)
            d_zfluc = root(m["s_m2"] * Z_var_max) / ((1 - tau) * (2 - tau) * (Z_mean * root(Z_mean)))
            d_negsin = (vel_ratio_hi_lo - 1) * (m["s_m2"] / (sa * sa))
            drift_j_lo = (v_belovs_lo * I(T) / root(I(K))) * (d_main - d_shift - d_zfluc - d_negsin)
            assert drift_j_lo.a > 0

            drift_j_hi = (v_belovs_hi * I(T) / root(I(K))) * (
                vj0 + root(m["s_m2"]) * s_c + sa * root(Z_var_max) / ((1 - tau) * (2 - tau) * (Z_mean * root(Z_mean)))
            )

            b6_s = (m["s_m6"] ** (I(1) / 6)) * s_c
            b6_z = sa * (Z_c6_max ** (I(1) / 6)) / ((1 - tau) * (2 - tau) * (Z_mean * root(Z_mean)))
            B_L6 = (v_belovs_mid * I(T) / root(I(K))) * (b6_s + b6_z) + v_belovs_halfgap * I(T) / root(I(K))
            B3_L2 = B_L6**3

            ds2_X = (I(L0) + 2) * root(m["s_m4"]) + 2 * root(m["s_m2"])
            z4_perp = Z_c6_odd ** (I(1) / 3)
            dz2_X = (
                I(L0) * z4_perp
                + 2 * root(Z_var_odd) * ((I(L0) + 1) * root(vars_zero[j]) + 2)
                + (I(L0) + 2) * root(mu4s_max[j])
                + 4 * root(vars_zero[j])
            )
            c_scale = v_belovs_mid * I(T) / root(I(K))
            B2_X_L2 = (
                3 * (c_scale**2) * (ds2_X / Z_cut + (sa**2) * dz2_X / (((1 - tau) * (2 - tau)) ** 2 * (Z_mean**3)))
                + 3 * ((v_belovs_halfgap * I(T) / root(I(K))) ** 2) * I(L0)
            )
            B2_Ag_L2 = B2_X_L2 + 2 * s_c * (B_L6**2)

            sub_one = (
                3 * B2_Ag_L2
                + 3 * B_max * A2_norm
                + A3_norm
                + 3 * B_L6 * Bp_max
                + 3 * Bp_max * A1_norm
                + Bpp_max
            )
            sqrt_Ineg_lead = C_young * B3_L2 / (t_j**2 * root(t_j))
            sqrt_Ineg_sub = C_young_sub * root(I(6)) * sub_one / (t_j**2 * root(t_j))
            cross_lead_j = root(drift_j_hi) * sqrt_Ineg_lead
            cross_sub_j = root(drift_j_hi) * sqrt_Ineg_sub

            delta_cap_j = ((t_j / s_cap_j) ** 5) * ((sqrt_Ineg_lead + sqrt_Ineg_sub) ** 2)
            assert delta_cap_j.b < I("1e-18")
            if delta_cap_j.b > max_delta_cap.b:
                max_delta_cap = delta_cap_j

            E_j_lo = drift_j_lo - cross_lead_j - cross_sub_j - delta_cap_j - I("1.5")
            assert E_j_lo.a > 0
            n_weighted_clean += u_ks[j] * E_j_lo

            loss_direct_tot += c_ks[j] * (I("1.5") * p_tail_js[j] * vj0 + d_shift + d_zfluc + d_negsin)
            loss_cross_lead_tot += c_ks[j] * (cross_lead_j / (v_belovs_lo * I(T) / root(I(K))))
            loss_cross_sub_tot += c_ks[j] * (cross_sub_j / (v_belovs_lo * I(T) / root(I(K))))

            rms_sinZ = (
                sa * (1 / root(Z_mean) + root(Z_var_max) / ((1 - tau) * (2 - tau) * (Z_mean * root(Z_mean))))
                + root(m["s_m2"]) * s_c
            )
            B_j_sq = (
                I(L0**2)
                + ((v_belovs_hi * I(T) / root(I(K))) ** 2) * (rms_sinZ**2 + eps_cross_H)
                + 1 / Z_cut
                + p_tail_js[j] * ((I(d_cap) + 2) ** 2)
            )
            B_js.append(root(B_j_sq))

        Nu_rms_hi = sum(u_ks[j] * B_js[j] for j in range(K))
        cs_loss = cs_coeff * Nu_rms_hi
        n_weighted = n_weighted_clean - cs_loss
        assert n_weighted.a > 0

        M_K = root(I(2)) * sum(B_js) + (2 * eps_loc + eps_loc_X_full + eps_C) * I(d_cap)
        pair_loss = I("0.5") * (M_K**2) * (I(1) / I(Q_cnt) + I(K) / ((1 - delta) * D_POOL * I(Q_cnt) * hm))
        assert pair_loss < I("0.005") * n_weighted
        n_net = n_weighted - pair_loss

        eta_cnt = (1 / q1 + I(K) / (I(Q_cnt) * hm_k)) / (delta**2 * D_POOL)
        assert 0 < eta_cnt < I("0.01")

        miss = 1 - I(Q_cnt) * P_UP_IV
        for _ in range(28):
            miss *= miss
        gW_val = (1 - miss) / (I(Q_cnt) * P_UP_IV)

        y = (1 - eps_junk_sq) * gW_val * H0_IV * n_net
        assert root(y) > loss_prep
        beta_lo = setup_ok * (1 - eta_cnt) * ((root(y) - loss_prep) ** 2) * comp_factor

        ideal_tot = u_l2 * v_belovs_lo * I(T)
        return {
            "Q": I(Q_cnt),
            "beta": beta_lo,
            "v_belovs_lo": v_belovs_lo,
            "rel_center": 1 - v_center,
            "rel_direct": loss_direct_tot,
            "rel_cross_lead": loss_cross_lead_tot,
            "rel_cross_sub": loss_cross_sub_tot,
            "rel_cs": cs_loss / ideal_tot,
            "total_rel_loss": 1 - n_weighted / ideal_tot,
            "pair_frac": pair_loss / n_weighted,
            "eta": eta_cnt,
            "n_net": n_net,
            "max_delta_cap": max_delta_cap,
        }

    def certify_interval_min(q_lo: int, q_hi: int) -> iv.mpf:
        """Lower-bound beta(Q) for all integers Q in [q_lo, q_hi] using monotonicity of
        n_net(Q)/sqrt(Q) and 1 - eta(Q), and unimodality of g_W(Q*p)*sqrt(Q)."""
        assert env_lo_q <= q_lo <= q_hi <= env_hi_q
        e_l = eval_at_Q(q_lo)
        miss_r = 1 - I(q_hi) * P_UP_IV
        for _ in range(28):
            miss_r *= miss_r
        gW_r = (1 - miss_r) / (I(q_hi) * P_UP_IV)
        y_r = (1 - eps_junk_sq) * gW_r * root(I(q_hi) / I(q_lo)) * H0_IV * e_l["n_net"]
        beta_r = setup_ok * (1 - e_l["eta"]) * ((root(y_r) - loss_prep) ** 2) * comp_factor
        return iv.mpf([min(e_l["beta"].a, beta_r.a), max(e_l["beta"].b, beta_r.b)])

    def certify_segmented_min(q_lo: int, q_hi: int) -> iv.mpf:
        """Piecewise right-tail anchored lower bound across [q_lo, q_hi]."""
        anchors = sorted({
            q_lo,
            q_hi,
            *(x for x in (Q_PK, Q_EST_REF, q_hi - 10**13, q_hi - 10**11, q_hi - 10**9, q_hi - 10**6, q_hi - 10**3) if q_lo < x < q_hi),
        })
        mins = [certify_interval_min(anchors[i], anchors[i + 1]) for i in range(len(anchors) - 1)]
        return iv.mpf([min(x.a for x in mins), max(x.b for x in mins)])

    if count_list is None:
        count_list = sorted({env_lo_q, LO_Q, Q_PK, Q_EST_REF, HI_Q, env_hi_q})
    evals = {qc: eval_at_Q(qc) for qc in count_list}

    beta_uncond_single = certify_interval_min(LO_Q, HI_Q)
    beta_uncond_seg = certify_segmented_min(LO_Q, HI_Q)
    beta_env_single = certify_interval_min(env_lo_q, env_hi_q)

    return {
        "b": b,
        "K": K,
        "s": s,
        "L0": L0,
        "kappa0": kappa0,
        "delta": delta,
        "a_prep": a_prep,
        "a_cell": a_cell,
        "T": T,
        "Q_prep_tot": Q_prep_tot,
        "d_cap": d_cap,
        "u_l2": u_l2,
        "q1": q1,
        "belovs_eff": 1 / (1 + I("3.5") * root(q1)),
        "p_tail_max": p_tail_max,
        "p_tail_up": p_tail_up,
        "eps_cross_H": eps_cross_H,
        "eps_loc": eps_loc,
        "eps_C": eps_C,
        "eps_G2_bz": sch_bz["eps_G2"],
        "eps_G2_pkt": sch_pkt["eps_G2"],
        "eps_junk_sq": eps_junk_sq,
        "loss_prep": loss_prep,
        "beta_uncond_single": beta_uncond_single,
        "beta_uncond_seg": beta_uncond_seg,
        "beta_env_single": beta_env_single,
        "evals": evals,
        "eval_fn": eval_at_Q,
        "certify_interval_min": certify_interval_min,
        "certify_segmented_min": certify_segmented_min,
    }


def certify_exact_crossing_interval(res_b32: dict, lo_bound: int, hi_bound: int) -> tuple[int, int]:
    """Certify the exact integer crossing interval [Q_cross^-, Q_cross^+] inside [lo_bound, hi_bound]
    by piecewise anchoring, checking outer neighbors when strictly inside [lo_bound, hi_bound]."""
    eval_fn = res_b32["eval_fn"]
    cert_seg = res_b32["certify_segmented_min"]

    if eval_fn(lo_bound)["beta"].a > TARGET.b:
        Q_lo_cross = lo_bound
    else:
        lo_a, hi_a = lo_bound, Q_PK
        while hi_a - lo_a > 1:
            mid = (lo_a + hi_a) // 2
            if eval_fn(mid)["beta"].a > TARGET.b:
                hi_a = mid
            else:
                lo_a = mid
        Q_lo_cross = hi_a
        assert eval_fn(Q_lo_cross)["beta"].a > TARGET.b
        assert eval_fn(Q_lo_cross - 1)["beta"].b < TARGET.a

    lo_b, hi_b = Q_PK, hi_bound
    assert eval_fn(lo_b)["beta"].a > TARGET.b and eval_fn(hi_b)["beta"].b < TARGET.a
    while hi_b - lo_b > 1:
        mid = (lo_b + hi_b) // 2
        if eval_fn(mid)["beta"].a > TARGET.b:
            lo_b = mid
        else:
            hi_b = mid
    Q_hi_cross = lo_b
    assert eval_fn(Q_hi_cross)["beta"].a > TARGET.b
    assert eval_fn(Q_hi_cross + 1)["beta"].b < TARGET.a
    assert cert_seg(Q_lo_cross, Q_hi_cross).a > TARGET.b
    return Q_lo_cross, Q_hi_cross


def main() -> None:
    t0 = time.time()
    print("================================================================================")
    print("1. Finite-Dimensional Circuit, Schur, Bloch, Riesz & QSP Algebraic Checks")
    print("================================================================================")
    dim_oi = check_oracle_independent_5factor_circuit()
    print(f"[PASS] 308-dim oracle-independent 5-factor circuit R_B (dim={dim_oi}): involution, G_edge invariant, [N_k, R_A]=0.")
    check_dirichlet_dummy_chain_schur_and_telescoping()
    print("[PASS] Zero-query Dirichlet dummy chain: DST modes, Schur dispersion, and sqrt(R_1) telescoping overlap vs SVD.")
    check_bloch_velocity_and_zero_flat_leak()
    print("[PASS] K=3 level-80 Bloch velocity matches 2*sqrt(q_full)/(4+14*sqrt(q1)); flat-band overlap < 1e-15.")
    check_1d_riesz_and_second_moment_identity()
    print("[PASS] 1D Riesz identity, odd-extended Fourier second-moment identity, and Yukawa pole decomposition.")
    check_odd_extended_moments_vs_quadrature()
    print("[PASS] Odd-extended half-line sine moments match continuous quadrature (< 1e-13).")
    check_qsp_curvature()
    print("[PASS] Phase-gate insertion cubic curvature 1/54 + 4/27 * p and Chebyshev alternation.")

    print("\n================================================================================")
    print("2. Zero-Loss Walk-Family Ceilings on [l_*, h_*] = [5,147,241,831,340,797, 7,907,044,076,170,321]")
    print("================================================================================")
    ceil_res = certify_walk_family_ceilings()
    q_id_lo, q_id_hi = ceil_res["Q_ideal_window"]
    q_bel_lo, q_bel_hi = ceil_res["Q_belovs_window"]
    pts = ceil_res["points"]
    print(f"  Zero-loss rate-1/4 crossing window : [{q_id_lo:,d}, {q_id_hi:,d}]")
    print(f"  Zero-loss Belovs crossing window   : [{q_bel_lo:,d}, {q_bel_hi:,d}] (factor >= {fmt_down(ceil_res['belovs_factor_full'], 8)})")
    expected_ideal_pts = {
        "l_1": ("4.7259279e-7", "4.7259280e-7"),
        "l_*": ("4.7901759e-7", "4.7901760e-7"),
        "Q_pk": ("4.8030466e-7", "4.8030467e-7"),
        "Q_est": ("4.7859048e-7", "4.7859049e-7"),
        "Q_id_hi": ("4.7683715e-7", "4.7683716e-7"),
        "Q_id_hi+1": ("4.7683715e-7", "4.7683716e-7"),
        "h_*": ("4.7185754e-7", "4.7185755e-7"),
        "h_1": ("4.6456305e-7", "4.6456306e-7"),
    }
    for name, (exp_lo, exp_hi) in expected_ideal_pts.items():
        v = pts[name]
        lo_s, hi_s = fmt_down(v, 8), fmt_up(v, 8)
        assert lo_s == exp_lo and hi_s == exp_hi, f"{name}: got [{lo_s}, {hi_s}], expected [{exp_lo}, {exp_hi}]"
        print(f"    beta_ideal({name:9s}) in [{lo_s}, {hi_s}]")
    c_req_lo, c_req_hi = fmt_down(ceil_res["c_req_hi"], 8), fmt_up(ceil_res["c_req_hi"], 8)
    assert (c_req_lo, c_req_hi) == ("2.5263830e-1", "2.5263831e-1")
    assert fmt_down(ceil_res["belovs_factor_full"], 8) == "9.9886586e-1"
    print(f"  Required rate at h_*: c_req(h_*) in [{c_req_lo}, {c_req_hi}] > 0.25")

    print("\n================================================================================")
    print("3. 32-Sector Acoustic Bipartite Walk at b = 32 (Conditional Window & Unconditional Bounds)")
    print("================================================================================")
    rho32 = U >> 32
    max_span32 = rho32 + 2 * HIGH_1
    K32 = 32
    s32 = ((max_span32 * 31) // (32 * 64)) * 64

    # (A) Fixed [l_1, h_1]-envelope circuit (a_prep = 233): certifies full two-sided crossing window
    r32_rank1 = certify_acoustic_walk(
        b=32, K=K32, s=s32, L0=10000, kappa0_str="0.18", delta_str="5.5e-11",
        A_prep=467, onesided_wide=True, env_lo_q=LO_Q_RANK1, env_hi_q=HI_Q_RANK1,
    )
    Q_c_lo, Q_c_hi = certify_exact_crossing_interval(r32_rank1, LO_Q_RANK1, HI_Q_RANK1)
    assert r32_rank1["a_prep"] == 233 and r32_rank1["a_cell"] == 4923
    assert r32_rank1["T"] == 140_658_744_466_968 and r32_rank1["d_cap"] == 15_628_749_705_220
    assert (Q_c_lo, Q_c_hi) == (4_975_206_825_310_711, 6_828_846_504_023_367)
    assert fmt_down(r32_rank1["beta_env_single"], 8) == "4.6327197e-7"
    assert fmt_down(r32_rank1["beta_uncond_single"], 8) == "4.7054753e-7"
    assert fmt_down(r32_rank1["beta_uncond_seg"], 8) == "4.7054982e-7"
    # Upward-rounded diagnostic assertions across [l_1, h_1]:
    assert fmt_up(r32_rank1["eps_cross_H"], 4) == "2.863e-21"
    assert fmt_up(r32_rank1["evals"][HI_Q_RANK1]["max_delta_cap"], 4) == "1.129e-24"
    assert fmt_up(r32_rank1["evals"][HI_Q]["max_delta_cap"], 4) == "8.168e-25"
    assert fmt_up(r32_rank1["p_tail_max"], 4) == "5.115e-14"
    assert fmt_up(r32_rank1["p_tail_up"], 4) == "8.588e-18"
    assert fmt_up(r32_rank1["eps_loc"], 4) == "3.401e-5"
    assert fmt_up(r32_rank1["eps_C"], 4) == "1.280e-4"
    assert fmt_up(r32_rank1["eps_junk_sq"], 4) == "1.078e-5"

    # (B) Tightened [l_*, h_*]-envelope circuit (a_prep = 215):
    r32 = certify_acoustic_walk(
        b=32, K=K32, s=s32, L0=10000, kappa0_str="0.18", delta_str="5.5e-11",
        A_prep=467, onesided_wide=True, env_lo_q=LO_Q, env_hi_q=HI_Q,
    )
    Q_c_lo_v9, Q_c_hi_v9 = certify_exact_crossing_interval(r32, LO_Q, HI_Q)
    assert r32["a_prep"] == 215 and r32["a_cell"] == 4923
    assert r32["T"] == 140_664_164_084_952 and r32["d_cap"] == 15_629_351_884_996
    assert (Q_c_lo_v9, Q_c_hi_v9) == (LO_Q, 6_837_107_444_720_385)
    assert fmt_down(r32["beta_uncond_seg"], 8) == "4.7058461e-7"
    assert fmt_down(r32["evals"][LO_Q]["beta"], 8) == "4.7772318e-7"
    assert fmt_down(r32["evals"][Q_PK]["beta"], 8) == "4.7900732e-7"
    assert fmt_down(r32["evals"][Q_EST_REF]["beta"], 8) == "4.7729871e-7"
    assert fmt_down(r32["evals"][HI_Q]["beta"], 8) == "4.7058461e-7"

    print(
        f"  Fixed [l_1, h_1] circuit (a_prep=233, T={r32_rank1['T']:,d}, d_cap={r32_rank1['d_cap']:,d}):\n"
        f"    Exact two-sided > 2^-21 crossing window : [{Q_c_lo:,d}, {Q_c_hi:,d}]\n"
        f"    Unconditional on [l_1, h_1] / [l_*, h_*]: >= {fmt_down(r32_rank1['beta_env_single'], 8)} / >= {fmt_down(r32_rank1['beta_uncond_seg'], 8)}\n"
        f"    Diagnostics (fmt_up): eps_cross_H <= {fmt_up(r32_rank1['eps_cross_H'], 4)}, "
        f"max_delta_cap@h_1 <= {fmt_up(r32_rank1['evals'][HI_Q_RANK1]['max_delta_cap'], 4)}, "
        f"p_tail_max <= {fmt_up(r32_rank1['p_tail_max'], 4)}, p_tail_up <= {fmt_up(r32_rank1['p_tail_up'], 4)}, "
        f"eps_loc <= {fmt_up(r32_rank1['eps_loc'], 4)}, eps_C <= {fmt_up(r32_rank1['eps_C'], 4)}, "
        f"eps_junk^2 <= {fmt_up(r32_rank1['eps_junk_sq'], 4)}\n"
        f"  Tightened [l_*, h_*] circuit (a_prep=215, T={r32['T']:,d}, d_cap={r32['d_cap']:,d}):\n"
        f"    Crossing range inside [l_*, h_*]        : [{Q_c_lo_v9:,d}, {Q_c_hi_v9:,d}]\n"
        f"    Unconditional on [l_*, h_*]             : >= {fmt_down(r32['beta_uncond_seg'], 8)}\n"
        f"    Diagnostics on [l_*, h_*] (fmt_up): eps_cross_H <= {fmt_up(r32['eps_cross_H'], 4)}, "
        f"max_delta_cap@h_* <= {fmt_up(r32['evals'][HI_Q]['max_delta_cap'], 4)}, "
        f"eps_loc <= {fmt_up(r32['eps_loc'], 4)}, eps_C <= {fmt_up(r32['eps_C'], 4)}, "
        f"eps_junk^2 <= {fmt_up(r32['eps_junk_sq'], 4)}"
    )

    print("\n================================================================================")
    print("4. Certified Unconditional Bounds Across b = 27..34 and b = 52 on [l_*, h_*]")
    print("================================================================================")
    cfg_table = [
        (27, 32, 32, 111, 219, 1193, 140_712_851_703_164, "1.0080082e-7", "1.0259024e-7", "1.0223268e-7"),
        (28, 32, 31, 157, 219, 1689, 140_706_404_986_908, "1.4214319e-7", "1.4467980e-7", "1.4416801e-7"),
        (29, 32, 31, 217, 217, 2321, 140_698_278_438_380, "1.9921924e-7", "2.0278109e-7", "2.0205997e-7"),
        (30, 32, 31, 291, 217, 3113, 140_688_002_344_508, "2.7580311e-7", "2.8073774e-7", "2.7973739e-7"),
        (31, 32, 31, 381, 215, 4019, 140_675_996_503_400, "3.7204819e-7", "3.7870662e-7", "3.7735615e-7"),
        (32, 32, 31, 467, 215, 4923, 140_664_164_084_952, "4.7058461e-7", "4.7900732e-7", "4.7729871e-7"),
        (33, 32, 31, 513, 225, 5683, 140_654_529_846_952, "5.2608103e-7", "5.3549734e-7", "5.3358706e-7"),
        (34, 32, 31, 549, 231, 6227, 140_647_224_976_424, "5.5203861e-7", "5.6191971e-7", "5.5991507e-7"),
    ]
    for b_val, K_val, num32, Ap, exp_ap, exp_ac, exp_T, exp_unc, exp_pk, exp_est in cfg_table:
        rho_b = U >> b_val
        max_span_b = rho_b + 2 * HIGH_1
        s_b = ((max_span_b * num32) // (32 * 2 * K_val)) * (2 * K_val)
        rb = certify_acoustic_walk(
            b=b_val, K=K_val, s=s_b, L0=10000, kappa0_str="0.18", delta_str="5.5e-11",
            A_prep=Ap, onesided_wide=True, env_lo_q=LO_Q, env_hi_q=HI_Q,
        )
        assert (rb["a_prep"], rb["a_cell"], rb["T"]) == (exp_ap, exp_ac, exp_T)
        bu_s = fmt_down(rb["beta_uncond_seg"], 8)
        bpk_s = fmt_down(rb["evals"][Q_PK]["beta"], 8)
        best_s = fmt_down(rb["evals"][Q_EST_REF]["beta"], 8)
        assert (bu_s, bpk_s, best_s) == (exp_unc, exp_pk, exp_est), (b_val, bu_s, bpk_s, best_s)
        print(
            f"  b={b_val:2d} | a_prep={rb['a_prep']:3d}, a_cell={rb['a_cell']:4d} | T={rb['T']:15,d} | "
            f"uncond >= {bu_s} | @Q_pk >= {bpk_s} | @Q_est >= {best_s}"
        )

    # Also check unretuned [l_1, h_1]-envelope b=33 lower bound on [l_*, h_*]:
    s33 = (((U >> 33) + 2 * HIGH_1) * 31 // (32 * 64)) * 64
    r33_unretuned = certify_acoustic_walk(
        b=33, K=32, s=s33, L0=10000, kappa0_str="0.18", delta_str="5.5e-11",
        A_prep=513, onesided_wide=True, env_lo_q=LO_Q_RANK1, env_hi_q=HI_Q_RANK1,
    )
    assert fmt_down(r33_unretuned["beta_uncond_single"], 8) == "5.2603826e-7"

    # Full-scalar / b = 52 coverage and device-variant one-nomination win probability:
    s52 = ((2 * HIGH_1) // 64) * 64
    r52 = certify_acoustic_walk(
        b=52, K=32, s=s52, L0=10000, kappa0_str="0.18", delta_str="5.5e-11",
        A_prep=583, onesided_wide=True, env_lo_q=LO_Q, env_hi_q=HI_Q,
    )
    assert (r52["a_prep"], r52["a_cell"], r52["T"]) == (239, 6851, 140_639_196_338_120)
    assert fmt_down(r52["beta_uncond_seg"], 8) == "5.7706381e-7"
    assert fmt_down(r52["evals"][Q_PK]["beta"], 8) == "5.8739304e-7"
    assert fmt_down(r52["evals"][Q_EST_REF]["beta"], 8) == "5.8529741e-7"
    dev_sub = I(128 * (P + N + 24 * W + 85) ** 3) / I(U)
    assert dev_sub < I("1e-30")
    assert fmt_down(r52["beta_uncond_seg"] - dev_sub, 8) == "5.7706381e-7"
    print(
        f"  b=52 | a_prep={r52['a_prep']:3d}, a_cell={r52['a_cell']:4d} | T={r52['T']:15,d} | "
        f"uncond >= {fmt_down(r52['beta_uncond_seg'], 8)} (device win >= {fmt_down(r52['beta_uncond_seg'] - dev_sub, 8)}) | "
        f"@Q_pk >= {fmt_down(r52['evals'][Q_PK]['beta'], 8)} | @Q_est >= {fmt_down(r52['evals'][Q_EST_REF]['beta'], 8)}"
    )

    print(f"\nALL 120-DIGIT CERTIFICATIONS PASSED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
