#!/usr/bin/env python3
"""Numerical verification of Theorem mu-0x30 (Multi-user PQSB-legacy with global 0x30 KeyGen rejection)."""
import math

# Exact Legacy-124b (4,4,4) parameters from the main paper
# K = 206 auxiliary 3-link chains (x -> SHA256 -> SHA256 -> RIPEMD160), N_sc = 150 SHA1 scalar chains -> E = 768
# 160-bit outputs: M_160 = K + N_sc = 356 (RIPEMD160 and SHA1 are independent 160-bit oracles; max_a M_a = max(206, 150) = 206,
# conservative merged M_pre = 356 matches Table 2 of the main paper)
configs = [
    ("Legacy-124b (4,4,4)", 206, 150, 768, 249.5737, 2**-235.0),
    ("Legacy-132b prim (4,4,4)", 222, 127, 793, 249.4150, 2**-235.2),
    ("Legacy-132b alt (3,4,5)", 220, 130, 790, 249.3561, 2**-235.1),
    ("Legacy-140b (3,4,5)", 230, 115, 805, 250.0931, 2**-236.0),
]

delta = 0.001
lam = 128.0 * math.log(2.0)  # e^-lam = 2^-128
Us = [1, 100, 1000, 10_000, 1_000_000]

print("=== Multi-User QROM At-Rest Thresholds (log2 Q at Adv = 0.5) under Legacy Global 0x30 Filter ===")
print(f"{'Scheme':<26} | {'p_acc(0x30)':>11} | " + " | ".join(f"U={u:>7}" for u in Us))
print("-" * 98)

for name, K, N_sc, E, chi_min, eps_cross in configs:
    # Global 0x30 filter: every 20-byte commitment (K + N_sc) must NOT start with 0x30 -> p_acc = (255/256)^(K + N_sc)
    M_160 = K + N_sc
    p_acc = (255.0 / 256.0) ** M_160
    q0 = (1.0 - delta) * p_acc
    # Match Table 2 conservative parameters: p_pre = M_160 / 2^160, p_hid <= (N_sc * 2^-chi_min + 3*K * 2^-256)
    p_pre = M_160 / (2.0 ** 160)
    p_hid = N_sc * (2.0 ** (-chi_min)) + (3 * K) * (2.0 ** (-256))
    p_pre_star = p_pre  # 20-byte commitments dominate (roots are 57-60B or 32B -> 2^-249 / 2^-256)
    eps_coll_int = (E * (E - 1) / 2.0) * (2.0 ** (-256)) + (N_sc * (N_sc - 1) / 2.0) * (2.0 ** (-chi_min))
    cheb_term = eps_cross / (delta * delta * p_acc * p_acc)

    def adv_at(Q, U):
        B_chain = (2.0 * Q * math.sqrt(p_hid) + math.sqrt(p_hid + ((math.sqrt(6.0) * (Q + 2.0) + 1.0) ** 2) * p_pre)) ** 2
        if U == 1:
            extra = 0.0
        else:
            M_cap = math.ceil((2.0 * math.log(2.0) * max(U - 2, 0) + 2.0 * lam) / q0)
            extra = math.exp(-lam) + E * M_cap * (p_hid + p_pre_star)
        return cheb_term + (U / q0) * (B_chain + eps_coll_int + extra)

    row = []
    for U in Us:
        lo, hi = 1.0, 1e30
        for _ in range(120):
            mid = math.sqrt(lo * hi)
            if adv_at(mid, U) < 0.5:
                lo = mid
            else:
                hi = mid
        row.append(f"{math.log2(lo):9.2f}")
    print(f"{name:<26} | {p_acc:11.6f} | " + " | ".join(row))
    # Print U=1e6 overhead breakdown for Legacy-124b
    if "124b" in name:
        U = 1_000_000
        M_cap = math.ceil((2.0 * math.log(2.0) * (U - 2) + 2.0 * lam) / q0)
        ex_hit = E * M_cap * (p_hid + p_pre_star)
        print(f"   [124b U=1e6 diagnostics: 1/q0={1/q0:.3f}, cheb=2^{math.log2(cheb_term):.1f}, "
              f"M_cap={M_cap:,}, E*M_cap*(p_hid+p_pre*)=2^{math.log2(ex_hit):.2f}]")
