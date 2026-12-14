#!/usr/bin/env python3
"""Numerical tables & exact rational 113-cell coarse-bucket audit for Salted Counter Windows:
Single-Vault Salt + Disjoint Counter Windows (Mode A/B2) & Random-Start Windows (Mode B1).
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

import ast
ecc = _load_helper("ecc")
pr = _load_helper("predicate")
_tags_src = (_Path(__file__).resolve().parent / "helpers" / "p2wsh_tags.py").read_text(encoding="utf-8")
_tags_tree = ast.parse(_tags_src)
_lvl_node = next(
    n for n in _tags_tree.body
    if isinstance(n, ast.Assign) and len(n.targets) == 1
    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "LEVELS"
)
_ns = {}
exec(compile(ast.Module(body=[_lvl_node], type_ignores=[]), "p2wsh_tags.py", "exec"), _ns)
class _TagsNS:
    LEVELS = _ns["LEVELS"]
p2wsh_tags = _TagsNS()

print("=== 1. Exact Rational 113-Cell Coarse-Prefix Bucket Audit (qsb2/p2wsh.py:46-56, P = 204) ===")
N_ORD = ecc.N
P_LOW = 204
BUCKET = 1 << P_LOW

# Real TagLock.LEVELS all use D_max = 59 (SegWit-80: 56,59x7; SegWit-88: 55,59x7; Paper SegWit-96*: 54,59x7)
real_layouts = [
    ("SegWit-80", (56,) + (59,) * 7),
    ("SegWit-88", (55,) + (59,) * 7),
    ("SegWit-96*", (54,) + (59,) * 7),
]
# Verify 64, 72, 80, 88 directly against qsb2/p2wsh_tags.py LEVELS:
assert p2wsh_tags.LEVELS[64][0] == (58,) + (59,) * 7
assert p2wsh_tags.LEVELS[72][0] == (57,) + (59,) * 7
assert p2wsh_tags.LEVELS[80][0] == (56,) + (59,) * 7
assert p2wsh_tags.LEVELS[88][0] == (55,) + (59,) * 7

# Exact bucket audit for the real D_max = 59 key generator (shared by levels 80, 88, 96*)
L_lo59, L_hi59 = pr.bounds(59)
lo59, hi59 = L_hi59 + 1, (N_ORD - 1) // 2 - L_hi59
width59 = (hi59 - lo59 + 1) // 113
spread59 = width59 - 2 * L_hi59 - 1

min_m = None
min_info = None
total_B = 0
for c in range(113):
    a = lo59 + c * width59
    b = a + spread59 - 1
    fb, lb = a >> P_LOW, b >> P_LOW
    total_B += (lb - fb + 1)
    for side, m in (("first", ((fb + 1) << P_LOW) - a), ("last", b - (lb << P_LOW) + 1)):
        if min_m is None or m < min_m:
            min_m = m
            min_info = (c, side)

exact_sum_mu = Fraction(total_B, spread59)
ideal_sum_mu = Fraction(113, BUCKET)
exact_rel_diff = (exact_sum_mu - ideal_sum_mu) / ideal_sum_mu
print(f"  Real D_max=59 113-cell keygen (used by levels 80, 88, 96*):")
print(f"    |I_59| = spread = {spread59} (2^{math.log2(spread59):.4f})")
print(f"    Min non-empty boundary bucket: cell {min_info[0]} ({min_info[1]}), size = 2^{math.log2(min_m):.8f}")
print(f"    Exact total non-empty buckets sum B_j = {total_B}")
print(f"    Exact sum_j mu_j = {total_B}/|I_59| = 2^{math.log2(float(exact_sum_mu)):.8f}")
print(f"    Exact rational rel diff vs 113/2^204 = {float(exact_rel_diff):.8e}")

print("\n  Exact 8-position conservative distance-width loss (shrinking each side of [L_lo(D_i), L_hi(D_i)] by 2^204):")
for name, D_tuple in real_layouts:
    keep = Fraction(1, 1)
    for D in D_tuple:
        loD, hiD = pr.bounds(D)
        uD = hiD - loD + 1
        keep *= Fraction(uD - 2 * BUCKET, uD)
    loss = 1 - keep
    eff_k6 = 6.0 * float(keep)
    print(f"    {name:<10} {str(D_tuple):<32} -> rel distance loss = {float(loss):.10f} (keep={float(keep):.10f}, eff kappa_6={eff_k6:.4f}, exp(-eff_k)={math.exp(-eff_k6):.5f})")

print("\n=== 2. Window Parameters & Conditional Liveness Approximation (Fixed M, Distinct Labels L = B_max * W) ===")
R_btc = (1 << 29) * ((1 << 31) - 1)
R_bench = 1 << 60
levels = [
    ("SegWit-64", 64.0, 64.0, 11.46027755),
    ("SegWit-72", 72.0, 72.0, 19.46027755),
    ("SegWit-80", 80.0, 79.999, 27.46027755),
    ("SegWit-88", 88.0, 87.999, 35.46027755),
    ("SegWit-96*", 96.0, 96.0, 43.46027755),
]

print(f"{'Config (B_max, kappa0)':<24} | {'Picker loss':>12} | {'exp(-B*k)':>12} | {'W at L80':>10} | {'W at L88':>10} | {'B*W/R_btc (L88)':>15}")
print("-" * 98)
for B, k0 in [(1, 4.0), (1, 6.0), (1, 8.0), (2, 4.0), (2, 6.0), (4, 4.0)]:
    loss = math.log2(B * k0)
    fail = math.exp(-B * k0)
    w80 = math.ceil(k0 * (2.0 ** 27.46027755))
    w88 = math.ceil(k0 * (2.0 ** 35.46027755))
    frac88 = (B * w88) / R_btc
    print(f"B={B}, kappa0={k0:<12.1f} | {loss:10.3f} b | {fail:12.3e} | 2^{math.log2(w80):7.2f} | 2^{math.log2(w88):7.2f} | 2^{math.log2(frac88):+12.2f}")

print("\n=== 3. End-to-End Forgery Bounds at Birthday Budget Q = alpha^(-1/2) (B_max=1, kappa0=6) ===")
print("  Mode A (single vault salt): Q_1/2^160 + B*k*(Q+1)*alpha (evaluated at worst-case Q_1 = Q, Q_2 = 0).")
print("  Mode B1 tight 3-term sum: B*k*(Q_1*(Q_1-1)/R + Q + 1 + Q_1*(Q_2+1)/R)*alpha = B*k*(Q + 1 + Q_1*Q/R)*alpha,")
print("    maximized over Q_1 + Q_2 = Q at (Q_1 = Q, Q_2 = 0) giving B*k*(Q + 1 + Q^2/R)*alpha.")
print("  Mode B1 loose envelope: B*k*Q*(Q-1)*alpha/R + B*k*(1 + Q/R)*(Q + 1)*alpha (upper bound for all splits).")
print("  Commitment eps_com^split <= 2^-105.18 at Q_H1, Q_H2 <= 2^48 (omitted from effective-bit column, noted in caption).")
B, k0 = 1, 6.0
print(f"{'Level':<10} | {'log2 Q':>6} | {'Esp eps_rho':>11} | {'A(160b) coll':>12} | {'A eff':>8} | {'B1 coll':>10} | {'B1 tight':>9} | {'B1 env':>8} | {'vs T*a':>8}")
print("-" * 108)
for name, beta, beta_fav, log2_ET in levels:
    Q = 2.0 ** (beta / 2.0)
    alpha = 2.0 ** (-beta)
    ET = 2.0 ** log2_ET
    W = math.ceil(k0 * ET)
    k_act = W / ET
    esp = Q * ET / R_bench
    a_coll = Q / (2.0 ** 160)
    a_tot = a_coll + B * k_act * (Q + 1.0) * alpha
    a_eff = -math.log2(a_tot / Q)
    b1_coll = B * k_act * Q * (Q - 1.0) * alpha / R_bench
    b1_tight = B * k_act * (Q + 1.0 + (Q * Q) / R_bench) * alpha
    b1_env = b1_coll + B * k_act * (1.0 + Q / R_bench) * (Q + 1.0) * alpha
    b1_tight_eff = -math.log2(b1_tight / Q)
    b1_env_eff = -math.log2(b1_env / Q)
    vs_ta = a_eff - (beta - math.log2(W))
    print(f"{name:<10} | {math.log2(Q):6.1f} | 2^{math.log2(esp):+9.2f} | 2^{math.log2(a_coll):+10.2f} | {a_eff:6.2f} b | 2^{math.log2(b1_coll):+8.2f} | {b1_tight_eff:7.4f} b | {b1_env_eff:6.2f} b | +{vs_ta:5.2f} b")

print("\n=== 4. Exact Verification of Multi-Salt Cross-Window Counterexample (B_max=2, W=3, alpha=1/64, Q1=Q2=0) ===")
pD1 = Fraction(1, 64**2)
pD2 = Fraction(3 * 63, 64**2)
pD3 = Fraction(63 * 62, 64**2)
p_win = 1 - (pD1 * Fraction(63, 64)**3 + pD2 * Fraction(62, 64)**3 + pD3 * Fraction(61, 64)**3)
print(f"  Exact conditional win prob (given s^(1) != s^(2)) = {p_win} = {float(p_win):.10f}")
print(f"  Unconditional (256-bit salt): multiply by (1 - 2^-256) -> still strictly > 6/64 = {6/64:.10f}")
print(f"  Conservative cross-window bound B*(B-1)*W^2*theta*alpha = 18/64 = {18/64:.10f}")
