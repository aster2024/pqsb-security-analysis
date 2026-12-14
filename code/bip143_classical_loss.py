#!/usr/bin/env python3
"""Exact numerical verification of Table 5 and multiplicative mod-q bounds in pqsb_hardening.tex.

Uses exact arbitrary-precision Fraction arithmetic for TV and F_h, includes full window sub-digest + target-lock Script
verification budget (24*W + 83 + N for h=8; 83 covers 4h+1 CHECKSIG/CHECKSIGVERIFY context hashes, 8 sub-digest hashes
including in-range SIGHASH_SINGLE, h opening hashes, and P2WSH script hash), uses the expanded Coll_G* bound
31255*B*(B-1)/2^257 + (10311 + 2*N)*B/2^256 (covering Hit_hdr, SelfCycle on |x_0|<=10^6, PreSignTagHit, Hit_out32_all,
and Hit_out_hdr), and prints strict upper-bound (ceiling) exponents alongside exact 6-decimal values.
"""
from fractions import Fraction
import math
import sys

import importlib.util
from pathlib import Path as _Path

def _load_helper(name):
    _p = _Path(__file__).resolve().parent / "helpers" / f"{name}.py"
    _sp = importlib.util.spec_from_file_location(f"_pqsb_helper_{name}", _p)
    _mod = importlib.util.module_from_spec(_sp)
    _sp.loader.exec_module(_mod)
    return _mod

ecc = _load_helper("ecc")
pr = _load_helper("predicate")

U = 1 << 256
q = ecc.N
r_q = U - q
b = Fraction(r_q, q)
c = Fraction(2 * q, U)

tv_1 = Fraction(r_q * (q - r_q), q * U)
def tv_m_exact(m):
    return (1 - Fraction(r_q, q)) ** m - (1 - Fraction(2 * r_q, U)) ** m

def F_h_exact(h):
    return (1 + ((1 << (h + 1)) - 1) * b) / ((1 + b) ** (h + 1))

def ceil2(x):
    """Strict 2-decimal ceiling of log2(x) so 2^(ceil2(x)) >= x always holds."""
    return math.ceil(math.log2(x) * 100.0) / 100.0

print(f"secp256k1 q = {q}")
print(f"r_q = 2^256 - q = {r_q} (log2(r_q/U) = {math.log2(r_q / U):.6f}, log2(b) = {math.log2(float(b)):.6f})")
print(f"Exact TV: d_1 = 2^{math.log2(float(tv_1)):.6f}, d_8 = 2^{math.log2(float(tv_m_exact(8))):.6f}, "
      f"d_9 = 2^{math.log2(float(tv_m_exact(9))):.6f}, d_10 = 2^{math.log2(float(tv_m_exact(10))):.6f}")
for h in (1, 8, 9):
    fh_minus_1 = F_h_exact(h) - 1
    print(f"Exact F_{h} - 1 = 2^{math.log2(float(fh_minus_1)):.6f}")
assert (q + 3 * r_q) * (q ** 2) < (q + r_q) ** 3
print("Exact integer 2-digest mod-q algebraic inequality verified.\n")

tv_9 = float(tv_m_exact(9))
F8_m1 = float(F_h_exact(8) - 1)
c_f = float(c)

# Using explicit deterministic integer window sizes W = ceil(6 / theta_bar) from Espresso's point estimate p_tot = 0.3274
layouts = [
    ("SegWit-64", (58,) + (59,) * 7, 11.46027755),
    ("SegWit-72", (57,) + (59,) * 7, 19.46027755),
    ("SegWit-80", (56,) + (59,) * 7, 27.46027755),
    ("SegWit-88", (55,) + (59,) * 7, 35.46027755),
    ("SegWit-96*", (54,) + (59,) * 7, 43.46027755),
]
print(f"{'Level':<10} | {'nom alpha':>9} | {'nc(unif)':>10} | {'nc(c^l+1)':>10} | {'rel(TV) UB':>10} | {'rel(mult) UB':>12} | {'Coll_G* UB (24W)':>16}")
print("-" * 98)
for name, Ds, log2_ET in layouts:
    h = len(Ds)
    ps = [pr.p_upto(D) for D in Ds]
    dels = [pr.delta(D) for D in Ds]
    nom = math.prod(ps)  # mu = 1
    nc = 0.0
    nc_mult = 0.0
    for ell in range(h):
        ff = math.perm(h, ell + 1)
        prod_prev = math.prod(ps[:ell])
        term = ff * prod_prev * dels[ell]
        nc += term
        nc_mult += (c_f ** (ell + 2)) * term
    rel_tv = (nc + tv_9) / nom
    rel_mult = (F8_m1 * nom + nc_mult) / nom
    Q_adv = 1.0 / math.sqrt(nom)
    W = math.ceil(6.0 * (2.0 ** log2_ET))
    # Full deterministic G-evaluation count B = Q_adv + 24*W (18 context + 6 sub-digest per window label) + 83 (target-lock Script verify for h=8: 2*(4h+1)=66 context + 8 sub-digest + 8 opening + 1 P2WSH) + 113 (keygen)
    N_lock = 113
    B = Q_adv + 24.0 * W + 83.0 + float(N_lock)
    eps_coll_star = 31255.0 * B * (B - 1.0) / (2.0 * U) + (10311.0 + 2.0 * N_lock) * B / U
    print(f"{name:<10} | 2^{math.log2(nom):+6.2f} | 2^{ceil2(nc):+7.2f} | 2^{ceil2(nc_mult):+7.2f} | "
          f"2^{ceil2(rel_tv):+7.2f} | 2^{ceil2(rel_mult):+9.2f} | 2^{ceil2(eps_coll_star):+13.2f} "
          f"(exact {math.log2(eps_coll_star):.4f})")
