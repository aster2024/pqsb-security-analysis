"""Share averaging, collision probabilities and exit graphs."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import asin, comb, exp, log2, pi, sin, sqrt


def falling(n, k):
    ans = 1
    for j in range(k):
        ans *= n - j
    return ans


def test_fourier():
    # N=q=4, m=2. Two disjoint two-share characters interfere in each arm.
    # For arm j the two characters multiply to chi_c(z_0+z_j).
    def chi(c, t):
        return -1 if (c & t).bit_count() % 2 else 1

    table = Counter()
    for a, b, c, d, e, f, g, h in product(range(4), repeat=8):
        z = (a ^ b, c ^ d, e ^ f, g ^ h)
        v = 0
        for j, (u, t) in enumerate(((c, d), (e, f), (g, h)), 1):
            v += (chi(j, a ^ u) + chi(j, b ^ t)) ** 2
        # One extra interference term whose mean on every fiber vanishes.
        table[z] += v + (1 + chi(1, a ^ c)) ** 2
    assert len(table) == 256
    for z, value in table.items():
        assert value == 256 * (8 + 2 * sum(chi(j, z[0] ^ z[j]) for j in range(1, 4)))
    spec = Counter()
    for nu in product(range(4), repeat=4):
        val = sum(v * chi(nu[0], a) * chi(nu[1], b) * chi(nu[2], c) * chi(nu[3], d)
                  for (a, b, c, d), v in table.items())
        if val:
            spec[sum(int(s != 0) for s in nu)] += 1
    assert spec == {0: 1, 2: 3}
    print("shares=65536 fibers=256 nonzero_row_frequencies_by_weight=", dict(spec))


def test_bucket():
    # N=4. Compare one sample against the other three using one Grover step.
    # h matches give probability h*(9-4h)^2/27.
    n = 4
    values = {}
    for z in product(range(n), repeat=n):
        h = sum(z[0] == x for x in z[1:])
        values[z] = F(h * (9 - 4*h)**2, 27)
    direct = sum(values.values()) / n**n
    for r in (1, 2, 3, 4, 5, 7, 8, 11, 17):
        weights = {z: F(falling(r, len(set(z))), r**n * falling(n, len(set(z))))
                   for z in values}
        assert sum(weights.values()) == 1
        if r == 4:
            assert all(w == F(1, n**n) for w in weights.values())
        p = sum(weights[z] * values[z] for z in values)
        # h is Bin(3,1/r). Use factorial moments for the cubic.
        x = F(1, r)
        assert p == (75*x - 144*x**2 + 96*x**3) / 27
        assert 0 <= p <= 1 and (r != 4 or p == direct)
    print("bucket_laws=9 words_per_law=256 uniform_success=", direct)


def binomial_check(n, short=False):
    k = 1
    while k**3 < n:
        k += 1
    m = n-k
    distinct = F(falling(n, k), n**k)
    if not m:
        assert n == k == 2 and distinct == F(1, 2)
        assert sum(x == y for x, y in product(range(2), repeat=2)) == 2
        return (n, k, None, 1-distinct, F(0), 1-distinct)
    # At the tie pi/(4 theta)=1 we also test the shorter schedule.
    j = 1 if 2*k == n else int(pi/(4*asin(sqrt(k/n))))
    if short:
        assert 2*k == n
        j = 0
    # Exact average of the integer-iteration Grover success polynomial via
    # binomial factorial moments. sin^2((2j+1)t)=sin^2(t)*U_{2j}(cos t)^2.
    # Work with cos(2t) instead: success = (1 - T_{2j+1}(1-2h/m))/2.
    prev, cur = [1], [1, -2]  # variable h/m
    for _ in range(2*j):
        nxt = [0]*(len(cur)+1)
        for a, v in enumerate(cur):
            nxt[a] += 2*v
            nxt[a+1] -= 4*v
        for a, v in enumerate(prev):
            nxt[a] -= v
        prev, cur = cur, nxt
    stirling = [1]
    expectation = F()
    for d, coeff in enumerate(cur):
        moment = sum(s * falling(m, i) * F(k, n)**i for i, s in enumerate(stirling))
        expectation += coeff * moment / m**d
        stirling = [0] + [i * stirling[i] + stirling[i-1] for i in range(1, len(stirling))] + [1]
    match = (1-expectation)/2
    if n <= 256:
        numeric = sum(comb(m, i)*(k/n)**i*(1-k/n)**(m-i) *
                      sin((2*j+1)*asin(sqrt(i/m)))**2 for i in range(m+1))
        assert abs(float(match) - numeric) < 1e-12
    result = 1-distinct + distinct*match
    assert 0 <= match <= 1 and 1-distinct <= result <= 1
    return n, k, j, 1-distinct, match, result


def test_graph():
    # Complete ordered 16-vertex base DAG. Enumerate all 0- and 1-deletions.
    n, d, m = 16, 15, 2
    pa = []
    tails = []
    for i in range(n):
        start = len(pa)
        for u in range(2*d):
            pa.append(([start+u-1] if u else []) + ([tails[u]] if u < i else []))
        tails.append(len(pa)-1)
    ends = []
    for j in range(m):
        start = len(pa)
        for u in range(d):
            pa.append(([start+u-1] if u else []) +
                      ([tails[12+2*j+u]] if u < 2 else []))
        ends.append(len(pa)-1)
    L, g = n*d//4, len(pa)+m
    losses = Counter()
    for removed in range(-1, len(pa)):
        depth = []
        for v, parents in enumerate(pa):
            depth.append(0 if v == removed else 1 + max((depth[p] for p in parents), default=0))
        loss = sum(depth[v] < L for v in ends)
        assert loss <= int(removed >= 0)
        losses[loss] += 1
    print(f"g={g} m={m} L={L} deletion_cases={len(pa)+1} losses={dict(losses)}")
    nrows = q = 2**24
    w = int(64*log2(2*nrows*g*q))
    # Use the common cap t,b <= w*g^2*N. Compute log2 in order to avoid underflow.
    cap = w*g*g*nrows
    bu_log = log2(nrows*len(pa)*2*L) + log2(cap)/2 - w/2
    eta_log = w/4 + log2(q)/2 + bu_log
    # 1/(M-1)<=2/M and e^(Bu)<=2, then E<=2*max(terms).
    assert bu_log < -1 and exp(0.5) < 2
    log_e_upper = 1 + max(1+log2(cap)+0.5*(log2(cap*(q-1))+1-w),
                          3+log2(cap)+eta_log)
    print(f"w={w} log2_eta={eta_log:.6f} log2_E_upper={log_e_upper:.6f} "
          f"zero_cost_proxy_bound={30*8/nrows:.12g}")


if __name__ == "__main__":
    test_fourier()
    test_bucket()
    test_graph()
    rows = [binomial_check(size)
            for size in (2, 4, 8, 16, 64, 256, 1024, 4096, 65536)]
    assert rows[1][2] == 1
    assert binomial_check(4, short=True)[3:] == rows[1][3:] == (F(1,4), F(1,2), F(5,8))
    lines = []
    for n, k, j, sample, cond, total in rows:
        label = str(j) if j is not None else "n/a"
        print(f"N={n} k={k} j={label} sample={float(sample):.10f} "
              f"conditional={float(cond):.10f} total={float(total):.10f}")
        lines.append(f"{n} & {k} & {label} & {float(sample):.6f} & "
                     f"{float(cond):.6f} & {float(total):.6f} " + r"\\")
    from pathlib import Path
    paper = (Path(__file__).resolve().parents[2] / 'parts' / 'ch06.tex').read_text()
    assert "\n".join(lines) in paper
    print("All nine typeset rows agree with the generated values.")
