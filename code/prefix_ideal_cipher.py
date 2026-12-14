#!/usr/bin/env python3
"""Exact-rational and outward-rounded 2^-512-grid certification for level-80
coverage in the random compression-function model and the bidirectional ideal-
cipher model with eight-word modular feed-forward, under whole-row readout and
two alternative slotwise readouts.

Run with assertions enabled (do not pass -O):
    python3 -B prefix_ideal_cipher.py
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Assertions must be enabled for certification.")

from fractions import Fraction as F
from math import comb, factorial, isqrt, prod


def readout_example() -> None:
    """Two-coordinate binary counterexample (states ordered 00, 01, 10, 11,
    omitting the common 1/sqrt(2) factor): whole-row compression gives zero
    amplitude on 00, whereas slotwise compression gives -1/(2*sqrt(2)) (prob 1/8).
    """
    v = [F(0), F(1), F(0), F(-1)]
    row = [x - sum(v) / 4 for x in v]

    def center(w: list[F], bit: int) -> list[F]:
        return [(x - w[j ^ bit]) / 2 for j, x in enumerate(w)]

    slots = center(center(v, 1), 2)
    assert row[0] == 0 and slots[0] == F(-1, 2) and slots[0] ** 2 / 2 == F(1, 8)
    assert center([F(1), F(1)], 1) == [0, 0]


readout_example()

U = 2**256
d = 432420386565659656852420866394968145599
q = U - d
pf = U - 2**32 - 977
N = 113
P = 2**48
S_SETUP = 2**20
t = P + S_SETUP
W = 2**28
lo = 5147241831340797
hi = 7907044076170321
P_COLD = 3641692356884592


def L(i: int) -> int:
    return 2 ** (8 * i - 1) - 1 if i else 0


H = ((q - 1) // 2 - 2 * L(31)) // N
m = H - 2 * L(31) - 1
width = [56] + [59] * 7
omega = [L(i - 28) - 2 ** (8 * (i - 28) - 9) + 1 for i in width]
a0 = prod(4 * a for a in omega)
tau = F(a0, q**8)
h = F(a0 * (q - 16), U**9)
p = F(a0 * (q + 511 * d), U**9)


def M_der(D_len: int, x: int) -> int:
    def n(i: int, bound: int) -> int:
        return max(0, min(bound, L(i)) - L(i - 1))
    return sum(n(i, x) * n(j, q - 1) for i in range(1, 34) for j in range(1, 34) if i + j <= D_len - 7)


def ee(D_len: int) -> F:
    return F(4 * L(D_len - 40), q) + F(256 * (16 * M_der(D_len, q - 1) + 48 * M_der(D_len, pf - q - 1)), q * q)


e = list(map(ee, width))


def ex(new: bool) -> F:
    tot = F(0)
    for mask in range(1, 256):
        I_set = [i for i in range(8) if (mask >> i) & 1]
        a_prod = prod(F(4 * w + d, U) if new else F(4 * w, q) for i, w in enumerate(omega) if i not in I_set)
        c_q = F(2 * q, U) if new else F(1)
        tot += min(
            [c_q**2 * e[i] * a_prod for i in I_set]
            + [c_q**4 * e[i] * e[j] for i in I_set for j in I_set if i + 2 <= j]
        )
    return tot if new else tot * F(2 * q, U) ** 9


grid = 1 << 512


def up(x: F) -> F:
    return F(-((-x.numerator * grid) // x.denominator), grid)


def down(x: F) -> F:
    return F((x.numerator * grid) // x.denominator, grid)


def sq(x: F) -> F:
    assert x >= 0
    a_rt = isqrt((x.numerator * grid**2) // x.denominator)
    return F(a_rt + (a_rt * a_rt * x.denominator < x.numerator * grid**2), grid)


def lower(x: F) -> F:
    return max(F(0), sq(x) - F(1, grid))


def out(x: F, k: int = 17) -> str:
    """Format strictly upward in scientific notation."""
    assert x > 0
    power = 0
    while x < 1:
        x *= 10
        power -= 1
    while x >= 10:
        x /= 10
        power += 1
    a_sc = -((-x.numerator * 10**k) // x.denominator)
    return str(a_sc // 10**k) + "." + str(a_sc % 10**k).zfill(k) + "e" + str(power)


def log(label: str, x: F) -> None:
    print(label, out(x))


def powW(x: F, upper: bool) -> F:
    op = up if upper else down
    v = op(1 - x)
    for _ in range(28):
        v = op(v * v)
    return v


def g_hi(x: F) -> F:
    return up((1 - powW(x, False)) / x)


def g_lo(x: F) -> F:
    return down((1 - powW(x, True)) / x)


a_br, b_br = F("1.256430") / W, F("1.256433") / W
c = F(".638174")
assert powW(a_br, False) * (1 + (2 * W - 1) * a_br) > 1 - a_br
assert powW(b_br, True) * (1 + (2 * W - 1) * b_br) < 1 - b_br
assert (1 - powW(b_br, False)) ** 2 < c * c * W * a_br
assert 0 < lo <= hi and hi * p < 1
assert t < 2**49 and t + 1 <= (U - 2 * N) // 4

scripts = [21 * N + 107 + 51 + 8 * 15 + 35] + [2 + 15 * (8 - i) + 35 for i in range(1, 9)]
lens = [156 + s + (3 if s >= 253 else 1) for s in scripts]
ks = [(n + 72) // 64 for n in lens]
assert ks == [45, 5, 5, 5, 5, 4, 4, 4, 4] and len(set(lens)) == 9
assert 2**247 <= L(31) + 1 and L(31) + 1 + (N - 1) * H + m - 1 < 2**255
assert 7 + 21 + 32 == 60 and 2 * L(31) + 2 == H - m + 1
print("blocks", ks)


def buckets(bits: int) -> tuple[F, F]:
    rho = 1 << (256 - bits)
    n_occ = 0
    full = F(1)
    for i in range(N):
        x = L(31) + 1 + i * H
        n_occ += (x + m - 1) // rho - x // rho + 1
        cnt = (x + m) // rho - ((x + rho - 1) // rho)
        assert 0 <= cnt * rho <= m
        full = down(full * F(cnt * rho, m))
    return F(n_occ, m), 1 - full


gam27, partial = buckets(27)
gam52, _ = buckets(52)
assert gam27 <= gam52 < F(1, 2**197)
log("partial", partial)

frozen = F(2 * comb(2 * N, 2), U) + F(2 * N, U)
lam = sq(F(2, U))
r0 = t + 2 * N + 3
s = sq(F(r0, U - 2 * r0))
bad = 128 * t * s
comp = 4 * t / lower(F(U - 2 * N)) + bad + 16 * t * (t + 1) * lam
release = 2 * t * sq((t + 2) * gam52 + F(2 * N, U))
base = comp + release
log("pre_move", base)

nu = F(1, 32)
floor = F(1, 2**175)
k_mom = 2**66
assert 200 * F(k_mom, U) < nu * floor / 4
assert 2**20 + 520 * 2**49 + 2000 < k_mom * nu / 4
assert 9 * 256 * 256 + 113 * 256 + 10000 < 2**20
assert (1 + nu / 4) / (1 + nu) <= 1 - nu / 4


def typical(z: F) -> F:
    return up((1 + nu) * (z + floor))


def amp(z: F, D_f: int) -> F:
    return up(t * (sq(6 * typical(z)) + 16 * D_f * lam * sq(F(t))) + F(1, 2**400))


old = ex(False)
new = ex(True)
assert old < F("8.28760e-42") and new < F("6.479e-44")
log("e_old", old)
log("e_new", new)
X = amp(new, 2304) ** 2
log("X", X)


def physical_exc() -> F:
    """Complete physical-witness exceptional bound across single-anchor and separated-pair groups."""
    c2 = F(2 * q, U) ** 2

    def group(z: F, D_f: int, n_flags: int) -> F:
        u_s = 2 if D_f == 11 else 4
        factor = 2 ** (D_f - u_s) * (1 + sq(F(2))) ** u_s
        return up(
            (
                factor * (t * (sq(6 * typical(z + n_flags * floor)) + 16 * D_f * lam * sq(F(t * n_flags))) + sq(F(n_flags)) * F(1, 2**400))
                + sq(F(n_flags)) * 2**13 * t / sq(F(U))
            )
            ** 2
        )

    one = sum(
        group(c2 * min(e[j] for j in I_s) * prod(F(4 * v + d, U) for j, v in enumerate(omega) if j not in I_s), 11, 256)
        for i in range(8)
        for I_s in ([i], [i, i + 1])
        if max(I_s) < 8
    )
    two = sum(group(c2 * c2 * e[i] * e[j], 8, 256**2) for i in range(8) for j in range(i + 2, 8))
    log("physical_adj", one)
    log("physical_sep", two)
    return one + two


Xp = physical_exc()
log("physical_X", Xp)
Xi = 512**2 * X
log("individual_X", Xi)

b0 = F(500 * t + 100, U)
eps = 32 * sq(b0)
move = eps + 80 * (t + 1) * lam
err = 10**5 * t * (sq(F(t + 3, U)) + lam + 1 / lower(F(omega[0]))) + 4 * t * eps
log("move_amplitude", 2 * t * move)
log("graph_error", err)
assert 81 * t + 36 + 9 * 10 * t + 81 * t + 36 < 500 * t + 100
assert F(4 * omega[0], q) < 1
common = base + 2 * t * move
log("total_amplitude", common)
lift = amp(F(9 * d, U), 9)
assert W * p * lift**2 < F("1e-21")

rho27 = 2**229
f27 = F(2 * omega[0], rho27)
width1 = rho27 + 2 * L(28)
V27 = F(width1, 2 * omega[0]) * prod(1 + F(rho27, w) for w in omega[1:])
assert f27 < 1 and width1 + rho27 < 2 * L(31) + 2
assert rho27 < 2**239
log("support_factor", V27)
log("f", f27)

C52 = F("0.29075132")
Cdet = F(1, 2 + lower(F(9, 8)))
Cpair = F(1, 2 + lower(F(2)))
assert F(1, 4) <= C52 <= Cpair <= Cdet < F(1, 3) and Cdet * U / q < 1 / sq(F(8))


def cost(density: F, c0: F, zeta: F) -> tuple[F, F, F]:
    assert 0 < density < F(1, 100000)
    eta = sq(density) / (1 - density)
    J = 1 + eta**2 + eta / zeta
    m0 = c0 * U / q + zeta / 2 + zeta**2 / 2 + eta / 8
    return J, m0, eta


def row(V_fac: F, c0: F) -> F:
    x = hi * tau * V_fac
    zeta = F(7, 1000) if V_fac == 1 else F(17, 1000)
    J, m0, eta = cost(x, c0, zeta)
    return up(J * (t * p * c * sq(W * tau * V_fac / h) * m0 / (1 - x) + t * p * W * err))


def finish(y: F, exc: F) -> F:
    return up((sq(y + exc) + common) ** 2 + frozen + (bad + 4 * t / lower(F(U - 2 * N))) ** 2)


for cp in (Cdet, C52):
    y = finish(row(F(1), cp) + W * p * lift**2, X)
    log("row52", y)
    log("ratio comp", y / F("5.49493e-7"))
    log("ratio raw", y / F("5.7706381e-7"))
    if cp == C52:
        Y52 = y
    else:
        Ydet = y

Y27 = finish(f27 * row(V27, Cdet) + partial * row(F(1), Cdet) + W * p * lift**2, X)
log("row27", Y27)


def pair(s_len: int) -> F:
    x = F(2 * N * s_len, q)
    assert x < 1
    J, m0, eta = cost(x, Cpair, F(28, 1000) if s_len == width1 else F(12, 1000))
    z = J * (eta * m0 + err)
    return up(t * p * g_hi(lo * h) * (sq(z) + 2 * sq(typical(x)) + 9 * sq(typical(F(d, U))) + 3 * lift / lower(F(t)) + F(2**13, 2**128) * sq(F(t))) ** 2)


r52 = pair(2 * omega[0])
r27 = f27 * pair(width1) + partial * r52
for bits, r_val in ((27, r27), (52, r52)):
    yi = finish(r_val, Xi)
    log("individual" + str(bits), yi)
    yp = finish(r_val, Xp)
    log("physical" + str(bits), yp)
    assert yi < ({27: F("6.309e-7"), 52: F("2.856e-6")}[bits])
    assert yp < ({27: F("9.052e-7"), 52: F("3.130e-6")}[bits])

log("cut", F(1, 2**21))


def atan_partial(a_arg: int, n_terms: int = 24) -> tuple[F, F]:
    s_p = sum(F((-1) ** j, (2 * j + 1) * a_arg ** (2 * j + 1)) for j in range(n_terms))
    return s_p, s_p + F(1, (2 * n_terms + 1) * a_arg ** (2 * n_terms + 1))


z1, z2 = atan_partial(5)
z3, z4 = atan_partial(239, 8)
pl = 16 * z1 - 4 * z4
pu = 16 * z2 - 4 * z3
assert F("3.141592653589793238462") < pl < pu < F("3.141592653589793238463")
S_FIX = 10**32


def rotation(n_pts: int) -> list[int]:
    x = pl / n_pts

    def coeff(start: int) -> int:
        v = sum((-1) ** j * x ** (2 * j + start) / factorial(2 * j + start) for j in range(6))
        z = int(v * S_FIX)
        assert v + x ** (12 + start) / factorial(12 + start) + (pu - pl) / n_pts < F(z + 2, S_FIX)
        return z

    co, si = coeff(0), coeff(1)
    assert co * co + si * si <= S_FIX * S_FIX and 5 * n_pts < 10**8
    a_c, b_s = S_FIX, 0
    table = []
    for _ in range(n_pts):
        table.append(abs(b_s))
        a_c, b_s = (a_c * co - b_s * si) // S_FIX, (a_c * si + b_s * co) // S_FIX
    return table


def ceildiv(a_n: int, b_d: int) -> int:
    return (a_n + b_d - 1) // b_d


def bessel(j: int, x: F) -> F:
    return sum((x / 2) ** (2 * i + j) / (factorial(i) * factorial(i + j)) for i in range(16))


def expo(x: F) -> F:
    assert 0 < x < 3
    v = 1 / sum(x**i / factorial(i) for i in range(32))
    return F(ceildiv(v.numerator * S_FIX, v.denominator), S_FIX)


def spectral() -> F:
    """Certify mean matrix cost < 0.29075132 over wordwise modular outer shifts."""
    n_grid = 256 * N
    M0 = 2**17
    assert abs(F(H, q) - F(127, n_grid)) < F(1, 10**34) and abs(F(m, q) - F(14, n_grid)) < F(1, 10**34)
    assert F(m, q) > F("0.00048")
    counts = [0] * N
    for a_i in range(112):
        for b_i in range(111):
            for c0 in range(104):
                r_idx = a_i - b_i + c0 - 2
                if 0 <= r_idx < 113:
                    counts[a_i + (a_i >= r_idx)] += 1
    assert sum(counts) == 880885 and max(counts) == 8892
    assert 48 * 8892 * 10926 * 10611 * 103 <= lo
    sc = rotation(n_grid)
    sw = rotation(M0)
    tol = 10**8
    scale = 10**16

    def cell(l_k: int) -> int:
        i = 127 * l_k % n_grid
        num, den = (sc[(2 * N * i) % n_grid] + tol, 2 * N * (sc[i] - tol)) if i else (1, 1)
        assert den > 0
        return min(scale, ceildiv(num * (sc[(14 * l_k) % n_grid] + tol) * n_grid * scale, den * int(pl * S_FIX) * 14 * l_k))

    bs = [ceildiv((bessel(j, F(1)) * scale).numerator, (bessel(j, F(1)) * scale).denominator) for j in range(11)]
    rr = F(".46")
    R = F(".63")
    special = {227, 228, 455, 456, 457, 683, 684, 911, 1139, 1367}

    def step(a_v: int, k_f: int, j: int) -> int:
        idx = (M0 // 2 + (k_f * (2 * M0 // 2**j))) % M0
        return ceildiv(a_v * (S_FIX + sw[idx] + tol), 2 * S_FIX)

    bks: dict[int, int] = {}
    for k_f in range(1, M0 + 1):
        if k_f in special:
            continue
        v = bs[0] * scale + 2 * sum(bs[j] * cell(j * k_f) for j in range(1, 11)) + 2 * 10**22
        idx = ceildiv(v, 10**28)
        prod0 = 2 * scale
        for j in range(1, 18):
            prod0 = step(prod0, k_f, j)
        bks[idx] = bks.get(idx, 0) + min(scale, prod0)
    er = expo(rr)
    el = sum(F(sumM, scale) * min(1 - rr**2, up(F(4, 48) * (er * F(idx, 10000)) ** 48)) for idx, sumM in bks.items())

    totals = [0] * 8192
    for k_f in special:
        row_v = [2 * scale]
        for j in range(1, 14):
            z = (M0 // 2 + k_f * (2 * M0 // 2**j)) % (2 * M0)
            cos_v = sw[z % M0] * (1 if z < M0 else -1)
            row_v = [ceildiv(a_v * (S_FIX + sign * cos_v + tol), 2 * S_FIX) for sign in (1, -1) for a_v in row_v]
        totals = [a_v + b_v for a_v, b_v in zip(totals, row_v)]
    assert max(totals) * 1000 < 212 * scale
    assert F(".212") * (pu * 1367 / 16384) ** 2 < F(".015")
    assert F(".212") * (4 * pu * 1367 / 2**32) ** 2 < F(".015")
    assert 2 / (15 * F("3.14") ** 2) + F(1, 2 * (2**20 - 1)) < F(".014")

    def path(i: int, j: int) -> int:
        if j == 8:
            return scale
        cos_v = sw[(M0 // 2 + i * (M0 // (1024 << j))) % M0] + tol
        return ceildiv((S_FIX + cos_v) * (path(i, j + 1) + path(i + (1024 << j), j + 1)), 2 * S_FIX)

    assert 1000 * max(path(i, 0) for i in range(1025)) < 54322 * scale
    assert F("54.322") + pu / 8 < 55

    x0 = pl * 2**31 * omega[0] / q
    assert F(".78") < x0 < 1
    assert (1 - x0**2 / 6 + x0**4 / 120) / (1 - (pu * 2**33 / q) ** 2 / 6) < F(".95")
    assert 3 * expo(48 * F("1.5") * R / 19) < 1
    assert F(q, 2 * 2**33 * omega[0]) < F(".503")
    assert 4 * 2**33 * (2 + 4 * pu * 2**33) * d / U < F(1, 10**15)
    mhi = (bessel(0, F("1.5")) + F("1e-14")) * (1 + 1 / (F(".00048") * M0)) + F("1e-12")
    eh = 4 * 55**4 * F(4, 72) * (expo(F("1.5") * R) * mhi) ** 48
    b0_fl = max(rr**2 + F(".212") * (1 - rr**2) + F(".014") * (R**2 - rr**2), R**2 + F(".015") * (1 - R**2))
    z_q = F(prod(range(N - 7, N + 1)), lo) - 1
    dg = F(207 * 3, 1250000)
    hl = F("6.5") * dg + F(".0036249960") * z_q**2 + F(".0206348035") * z_q
    hw = dg + F(".0021481013") * z_q**2 + F(".0055513609") * z_q
    bx = up(max(b0_fl, F(".361")) + el + eh + F("1e-12") + hw)
    v = F(5, 8)
    cval = up(1 / (2 + v + lower((1 - 2 * v * v + v * v * bx) / (1 - 2 * v * v + 2 * v * v * bx))) + F(".013") * hl)
    for key, value in (("El", el), ("Eh", eh), ("HL", hl), ("Hw", hw), ("avg_c", cval)):
        log(key, value)
    return cval


mean_c = spectral()


def walk(bits: int, budget: int, target_str: str) -> F:
    """Certify whole-row lower bounds in both the random compression-function and
    bidirectional ideal-cipher models under doubled pool coupling and Kim conditioning.
    """
    D_p = 2**70
    rho = 2 ** (256 - bits)
    P0_pre = 4 + 9 * 160 + 11 * 2**38
    free = [(n - 8) // 64 for n in lens]
    r_rem = [ki - vi for ki, vi in zip(ks, free)]
    assert r_rem == [1, 1, 1, 1, 2, 1, 1, 1, 2]
    if bits == 52:
        A = 583
        delta = F(1, 100000)
        hm = F((q - 16 * rho - 9 * d) * prod(4 * (v - 2 * rho) for v in omega), U**9)
        prob = F(4 * N * q * (omega[0] - 2 * rho), U**2)
        use = F(1)
    else:
        assert bits == 27
        A = 101
        delta = F(1, 400000)
        hm = F(2 * q * width1 * prod(4 * (v - 2 * rho) for v in omega[1:]), U**9)
        prob = F(2 * N * q * width1, U**2)
        use = F((q - 16) * 2 * omega[0], q * width1)
    step_cost = A * (r_rem[0] + r_rem[1] + 2) + sum(v + 1 for v in r_rem[2:])
    L0 = 3350
    T = (budget - P0_pre) // step_cost - (L0 - 1) * 51
    if budget == P:
        assert T == ({27: 662979161898, 52: 118590680875}[bits])
    cap = T + L0
    eta = (1 / prob + 1 / (lo * hm)) / (delta**2 * D_p)
    xm, xp = (1 - delta) * prob, (1 + delta) * prob
    az = A * lower(xm)
    bz = A * sq(xp / (1 - xp))
    assert 0 < az < bz < F(3, 2)
    amin = down((az - az**3 / 6) * lower((1 - delta) * lo * hm / xp))
    amax = up((bz - bz**3 / 6 + bz**5 / 120) * sq((1 + delta) * hi * hm / xm))
    pi = F("3.141592653589793238463")
    assert pi / 102 < amin < amax < F(".054") and (F("3.2") * delta) ** 2 < F(2, L0)
    assert 0 < eta < 1
    hh = L0 + 1
    dw = F(1, 2) * (2 * pi / hh) ** 2 * sq(F(hh + 1, 3 * hh))
    n_len = down((1 - dw * sq(2 / (1 - amax**2))) * T * amin - sq(F(2)) * L0 - F(3, 2) - amax**2 / (1 - amax**2))
    pair_f = down(1 - F(cap - 1, 2) * (F(1, lo) + 1 / ((1 - delta) * D_p * lo * hm)))
    prep = up(F("3.2") * delta * sq(F(L0 * cap * W, 2) * p))
    assert 0 < pair_f < 1 and n_len > 0
    y = down((1 - eta) * min(max(0, lower(g_lo(K * p) * lower(F(K, lo)) * h * n_len * pair_f * use) - prep) ** 2 for K in (lo, hi)))
    pool = F(2 * comb(2 * N + P0_pre + 27 * D_p + 2, 2), U) + F(comb(N, 2), 2**160) + F(8, 2**224)
    J_p = 9 * (45 + 1)
    t_b = budget + S_SETUP
    assert t_b + 1 <= (U - 2 * N) // 4
    r0_b = t_b + 2 * N + 3
    bad_b = 128 * t_b * sq(F(r0_b, U - 2 * r0_b))
    loss = bad_b + 4 * t_b / lower(F(U - 2 * N)) + 8 * J_p / lower(F(U - 2 * r0_b)) + 28 * lam
    bound = down(max(0, lower(y - pool) - loss) ** 2)
    target = F(target_str)
    print("walk lower verified", bits, "budget", budget, "target", target_str, "step", step_cost, "T", T)
    assert bound >= target
    return target


lower52 = walk(52, P, "5.49493e-7")
lower27 = walk(27, P, "9.27886e-8")
lower27_6P = walk(27, 6 * P, "5.55665e-7")
lower27_cold = walk(27, P_COLD, "1.18105e-6")

assert mean_c < C52
assert F(".00173813") < partial < F(".00173814")
assert 0 < V27 < F("33.131") and f27 == F(".0311279296875")
assert base < F("2.507e-8") and common < F("7.776e-8")
assert err < F("1.436e-12") and amp(new, 2304) ** 2 < F("3.176e-14")
assert Xi < F("8.326e-9") and Xp < F("2.827e-7")
assert t * W * p < 1 and 2 * t * move < F("5.269e-8")
assert 13 * sq(F(32)) < 2**13
assert 2 * sq(F(8)) <= 6 and 2 * sq(F(10)) <= 7 and 2 * 4 * 7 + 8 < 128
assert 4 * sq(F(18)) < 18 and 2 * sq(F(2)) * 6 < 32
assert 2 * (9 * 2 * (2 + 2 + 40) + 200) < 10**5
assert Y27 < F("1.470480e-7") and Y52 < F("7.023646e-7")
assert lower27 < Y27 < F("1.471e-7") < F(1, 2**21) < lower52 < Y52 < F("7.024e-7")
assert lower27_6P > F(1, 2**21) and lower27_cold > F(1, 2**21)
assert Ydet < F("7.883e-7")
assert F("7.024e-7") / lower52 < F("1.279")
assert F("7.024e-7") / F("5.7706381e-7") < F("1.218")
print("ALL ASSERTIONS PASSED.")
