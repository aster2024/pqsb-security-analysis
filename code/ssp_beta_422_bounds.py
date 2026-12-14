#!/usr/bin/env python3
"""Finite counts and outward rational bounds for the 422 coverage calculation."""

from dataclasses import dataclass
from fractions import Fraction as F
import importlib.util
from itertools import combinations, product
from math import comb, isqrt, perm, prod
from pathlib import Path


U, V = 2**256, 2**160
Q = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
FIELD = U - 2**32 - 977
N, W, PRE, ONLINE = 113, 2**28, 2**48, 2**20
RHO, SCALE = 2**204, 2**512
LIMITS = (56,) + (59,) * 7
TUPLE = (9, 27, 18, 38, 89, 30, 63, 3)
TAGS = (36, 6, 49)


def root(x, up=True):
    x = F(x)
    a = isqrt(x.numerator * SCALE**2 // x.denominator)
    exact = a*a*x.denominator == x.numerator*SCALE**2
    return F(a + int(up and not exact), SCALE)


def fmt(x, *, up, digits=15):
    """Nearest decimal grid point in the requested direction, using integers."""
    x = F(x)
    assert x >= 0 and digits >= 2
    if not x:
        return '0'
    n, d = x.as_integer_ratio()
    exponent = len(str(n // d)) - 1 if n >= d else -len(str((d-1) // n))
    unit = F(10) ** (exponent + 1 - digits)
    integer, remainder = divmod(x, unit)
    integer += int(up and remainder != 0)
    if integer == 10**digits:
        integer //= 10
        exponent += 1
    mantissa = str(integer)
    assert len(mantissa) == digits
    label = f'{mantissa[0]}.{mantissa[1:]}e{exponent:+d}'
    error = F(label)-x if up else x-F(label)
    assert 0 <= error < unit
    return label


def high(width):
    return 2**(8*width-1)-1 if width else 0


def low(limit):
    return 2**(8*(limit-28)-9)


def delta(limit):
    def widths(w, top):
        return max(0, min(top, high(w))-high(w-1))

    def pairs(top):
        return sum(widths(a, top)*widths(b, Q-1)
                   for a in range(1, 34) for b in range(1, 34)
                   if a+b <= limit-7)

    return (F(4*high(limit-40), Q)
            + F(256*(16*pairs(Q-1)+48*pairs(FIELD-Q-1)), Q**2))


def exceptional_density(p, exc):
    # In an adjacent pair take the better of the two anchored edge bounds.
    # Every other nonsingleton pattern has two vertex-disjoint edges.
    total = F(0)
    for mask in range(1, 256):
        bad = [i for i in range(8) if mask & (1 << i)]
        normal = prod(p[i] for i in range(8) if i not in bad)
        bounds = [exc[i]*normal for i in bad]
        bounds.extend(exc[i]*exc[j] for i, j in combinations(bad, 2)
                      if j > i+1)
        total += min(bounds)
    return F(2*Q, U)**9 * total


def tag_certificate():
    # Each lookup sees all still-unconsumed copies above the pool.
    # These above-pool offsets follow by pushing 3, 2, 2 copies.
    groups = {0: (6, 1, 0), 1: (5, 2), 2: (4, 3)}
    schedule = 'AllBlCllllf'
    offsets = (3, 2, 1, 3, 2, 4, 3, 2, 1, 0, 0)
    accepted = []

    def visit(step, removed, positions, tags, ranks, words):
        if step == len(schedule):
            accepted.append((positions, tags, words))
            return
        action, offset = schedule[step], offsets[step]
        rank = lambda x: x-sum(previous < x for previous in removed)
        if action in 'ABC':
            for tag in TAGS:
                if tag not in tags:
                    visit(step+1, removed+(tag,), positions, tags+(tag,),
                          ranks+(rank(tag)+offset,), words)
            return
        i = len(positions)
        for j in TUPLE:
            if j in positions:
                continue
            w = words+(rank(j)+offset,)
            if any(i == idx[0] and
                   ((w[idx[0]]-w[idx[1]]+w[idx[2]]) if g == 0
                    else abs(w[idx[0]]-w[idx[1]])) != ranks[g]
                   for g, idx in groups.items()):
                continue
            visit(step+1, removed+(j,), positions+(j,), tags, ranks, w)

    visit(0, (), (), (), (), ())
    assert accepted == [(TUPLE, TAGS, (11, 27, 18, 36, 84, 27, 55, 3))]
    return accepted[0]


def ledger(alpha, pre, online, window, up):
    total = pre + online
    t = 2*total+8
    k = total+N+24*window+85
    e = comb(N, 2)*(F(1, U)+F(1, V)) + (
        (root(6, up)*(t+1)+1)*root(F(N, V), up)
        +(2*t+1)*root(F(1, 2**197), up))**2
    eps = e + F(8, U)*((k+2)*root(k+1, up)+1)**2 + F(128*k**3, U)
    d = F(4*pre, 2**128)
    cost = d+(root(6, up)*(online+3)+1)*root(alpha, up)
    return t, k, eps, d, cost


@dataclass(frozen=True)
class Layout:
    level: int
    window: int
    ordinary: F
    exception: F
    alpha: F
    fraction: F
    theta_cap: F


def layout(level, m):
    first = {80: 56, 88: 55, 96: 54}[level]
    limits = (first,) + (59,)*7
    window = 2**(level-52)
    assert window <= 2**29*(2**31-1)
    p = [F(4*high(limit-28), Q) for limit in limits]
    exc = exceptional_density(p, [delta(limit) for limit in limits])
    rq = F(U-Q, Q)
    inflation = (1+511*rq)/(1+rq)**9
    ordinary = inflation*prod(p)
    main_cap = inflation*F(U, Q)**8/2**level
    exc_cap = F(1, 2**(level+20))
    assert ordinary < main_cap and exc < exc_cap
    theta = perm(N, 8)*ordinary
    assert 0 < theta < 1 and high(first-28) == 2**(303-level)-1
    return Layout(level, window, ordinary, exc, main_cap+exc_cap,
                  F(2*high(first-28), m), theta)


def coverage(params, pre, m):
    ordinary = pre*params.window*params.ordinary*params.fraction
    exception = 6*pre**2*params.exception
    hybrid = 2*pre*root(F(1, m))
    hidden = (root(ordinary)+hybrid)**2 + exception
    public = pre*params.ordinary*root(6*params.window/(2-params.theta_cap)) + exception
    return ordinary, exception, hybrid, min(F(1), hidden), min(F(1), public)


def win_bound(beta, eps, cost):
    return min(F(1), eps+(cost+root(beta))**2)


def network_bound(single, targets):
    assert 0 <= single <= 1 and targets >= 1
    return min(F(1), targets*single)


def common_oracle_bound(params, m, pre, online, targets):
    # Fixed payments: privately cache peers' honest windows and opening records
    # in the reduction before the challenge salt. Only reveal them on schedule.
    peers = targets-1
    charged_pre = pre + peers*(N+1+24*params.window)
    _, _, _, beta, _ = coverage(params, charged_pre, m)
    _, _, eps, _, cost = ledger(params.alpha, charged_pre, online, params.window, True)
    return network_bound(win_bound(beta, eps, cost), targets)


def table_value(value):
    return '1' if value == 1 else fmt(value, up=True, digits=5)


def check_first_identity():
    # The first passing symbol is 1 or 2. Only 1 authorizes the row.
    for w in range(1, 6):
        tapes = list(product(range(4), repeat=w))
        hits = sum(next((x for x in a if x in (1, 2)), 0) == 1 for a in tapes)
        assert F(hits, 4**w) == F(1, 4)*sum(F(1, 2)**i for i in range(w))


def check_path_counts():
    # Count three-edge paths in two ways, including word-to-residue folding.
    n, field = 8, 7
    weights = [sum(x % field == z for x in range(n)) for z in range(field)]

    def edge(z, zz, s):
        return (2*(zz-z)+s) % field in (1, 2)

    def contract(factors):
        left = weights.copy()
        for factor in factors:
            left = [weights[b]*sum(left[a]*factor[a][b] for a in range(field))
                    for b in range(field)]
        return sum(left)

    tails = ((0, 1), (2, 3), (4, 5))
    summed = 0
    for draw in product(*tails):
        factors = [[[int(edge(a, b, s)) for b in range(field)]
                    for a in range(field)] for s in draw]
        direct = sum(all(edge(path[i], path[i+1], s) for i, s in enumerate(draw))
                     for path in product(range(n), repeat=4))
        assert direct == contract(factors)
        summed += direct
    averaged = [[[F(sum(edge(a, b, s) for s in cell), len(cell))
                  for b in range(field)] for a in range(field)] for cell in tails]
    assert contract(averaged) == F(summed, 8)
    # On a field path, an anchor pair and all the other edge differences
    # form a bijection for each choice of the anchored edge.
    for i in range(3):
        keys = {(z[i], z[i+1], *((z[j+1]-z[j]) % field for j in range(3) if j != i))
                for z in product(range(field), repeat=4)}
        assert len(keys) == field**4


def check_curve_constant():
    # The two points at this field abscissa double to +/-G.
    r = 0x3B78CE563F89A0ED9414F5AA28AD0D96D6795F9C63
    ordinate = pow((r**3+7) % FIELD, (FIELD+1)//4, FIELD)
    assert (ordinate**2-r**3-7) % FIELD == 0
    slope = 3*r**2*pow(2*ordinate, -1, FIELD) % FIELD
    x2 = (slope**2-2*r) % FIELD
    y2 = (slope*(r-x2)-ordinate) % FIELD
    assert x2 == 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
    gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
    assert y2 in (gy, FIELD-gy)
    assert r > FIELD-Q and high(20) < r <= high(21) and high(32) < Q-r <= high(33)

    # Strict DER accepts a 33-byte order as the second scalar; ECDSA rejects it.
    here = Path(__file__).resolve().parent
    ecc_path = next(
        (p for p in (here / "helpers" / "ecc.py",) if p.is_file()),
        None,
    )
    if ecc_path is None:
        raise FileNotFoundError(f"ecc.py not found under {here}")
    spec = importlib.util.spec_from_file_location("pqsb_materials_ecc", ecc_path)
    ecc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ecc)
    for size in (56, 59):
        u = 1 << (8*(size-7-33-1))
        wire = ecc.der(u, Q)
        assert len(wire) == size and ecc.parse_der(wire) == (u, Q, 1)
        assert not ecc.verify(ecc.G, 0, u, Q)


def public_block(m, cell_width):
    # Identity cell permutation, lowest scalar in each of the eight cells.
    k = (Q+1)//2
    scalars = [high(31)+1+j*cell_width for j in TUPLE]
    centers = [s//RHO*RHO for s in scalars]
    shifts = [0]
    for limit, center in zip(LIMITS, centers):
        d = (low(limit)+RHO-center) % Q
        shifts.append((shifts[-1]+k*d) % Q)
    # Use a specified anchor, and check that it is safe for entire buckets.
    anchor = 0
    z = [(anchor+s) % Q for s in shifts]
    for i, (limit, center, scalar) in enumerate(zip(LIMITS, centers, scalars)):
        assert scalar in range(center, center+RHO)
        assert scalar in range(high(31)+1+TUPLE[i]*cell_width,
                               high(31)+1+TUPLE[i]*cell_width+m)
        for forbidden in ((2*z[i]) % Q, (-2*z[i+1]) % Q):
            assert forbidden not in range(center, center+RHO)
        for s in (center, scalar, center+RHO-1):
            u = (2*(z[i+1]-z[i])+s) % Q
            assert low(limit) <= u <= high(limit-28)
    return z


def main():
    if not __debug__:
        raise RuntimeError('Run without -O.')
    check_first_identity()
    check_path_counts()
    check_curve_constant()
    cert = tag_certificate()
    width = ((Q-1)//2 - 2*high(31))//N
    m = width-2*high(31)-1
    layouts = [layout(level, m) for level in (80, 88, 96)]
    base = layouts[0]
    rq = F(U-Q, Q)
    inflation = (1+511*rq)/(1+rq)**9
    ordinary_row, alpha, lex = base.ordinary, base.alpha, base.exception
    assert ordinary_row < alpha <= F('8.2718141e-25')
    distinct_words = F(perm(U, 9), U**9)
    assert alpha/distinct_words < F(1, 2**70)
    assert 1-distinct_words <= F(36, U) < F(1, 2**122)
    assert lex < F(1, 2**136)
    assert width-m+1 == 2*high(31)+2
    assert N*(F(1, RHO)+F(2, m)) <= F(1, 2**197)
    beta_pos, beta_exc, hybrid, beta, beta_public = coverage(base, PRE, m)
    _, _, eps, _, cost = ledger(alpha, PRE, ONLINE, W, True)
    _, _, e_lo, _, c_lo = ledger(alpha, PRE, ONLINE, W, False)
    win = win_bound(beta, eps, cost)
    target = F(1, 2**20)
    crit_lo = (root(target-eps, False)-cost)**2
    crit_hi = (root(target-e_lo)-c_lo)**2
    assert root(target-eps, False) > cost
    assert F('9.49117e-7') < crit_lo <= crit_hi < F('9.49118e-7')
    assert eps < F('1.4701788e-16')
    assert beta < F('3.008e-8') < F(1, 2**21)
    assert win < F('3.10e-8') < target
    assert eps+(cost+root(F(1, 2**21)))**2 <= F('4.8006883e-7')
    assert 6*PRE**2*F(1, 2**122)+PRE*F(1, 2**70) == F(11, 2**25)

    z = public_block(m, width)
    count = (Q-16*RHO)*prod(4*(high(d-28)-low(d)+1-2*RHO) for d in LIMITS)
    t = F(count, U**9)
    issue_lo, issue_hi = W*t-comb(W, 2)*t*t, W*t
    mass_lo = W*t/(1+W*perm(N, 8)*ordinary_row)
    assert F('8.01678e-25') < t < F('8.01679e-25')
    assert F('2.151990170231225e-16') < issue_lo <= issue_hi < F('2.151990170231228e-16')
    assert mass_lo > F('3.85568e-17') > F(1, 2**69)
    assert 6*PRE**2*t > F(1, 2**21)
    assert issue_hi < F(1, 2**21)
    assert F(1, 2**117*6) < t
    widths = [high(d-28)-low(d)+1 for d in LIMITS]
    nu_lo = F((Q-16)*prod(4*a for a in widths), U**9)
    nu_hi = inflation*prod(F(4*a, Q) for a in widths)+lex
    nu_obs_hi = (inflation*prod(F(4*(a+2*RHO), Q) for a in widths)
                 + lex*issue_hi*2**70)
    assert F('8.0168188052257838e-25') < nu_lo <= nu_hi < F('8.0168188052257840e-25')
    assert (nu_hi-nu_lo)/nu_lo < F(11, 10**18)
    assert t < nu_obs_hi < F('8.016850e-25')
    assert beta < F('3.00725e-8') and win < F('3.08882e-8')
    win_public = win_bound(beta_public, eps, cost)
    beta_thin = PRE*ordinary_row*W*root(F(6, 2**37))+beta_exc
    win_thin = eps+(cost+root(beta_thin))**2
    assert beta_public < F('6.60726e-6') and win_public < F('6.61927e-6')
    assert beta_thin < F('4.12958e-7') < F(1, 2**21)
    assert win_thin < F('4.15965e-7') < target
    print('unique arrangement (positions, tags, witness numbers):', cert)
    print('example residue vector (identity outer permutation):', z)
    for name, value in [('cell size', m), ('public block numerator', count),
                        ('public block denominator', U**9)]:
        print(f'{name} = {value}')
    for name, value in [('alpha', alpha), ('exception row cap', lex),
                        ('strict cell fraction', base.fraction),
                        ('hidden normal cap before coupling', beta_pos),
                        ('hidden prefix amplitude change', hybrid),
                        ('exception hit cap', beta_exc), ('hidden beta cap', beta),
                        ('epsilon cap', eps), ('hidden win cap', win),
                        ('critical beta upper', crit_hi),
                        ('one-plan passing-window upper', issue_hi),
                        ('fixed-key exceeding fraction upper', nu_hi),
                        ('public-bucket exceeding fraction upper', nu_obs_hi),
                        ('general public beta cap', beta_public), ('general public win cap', win_public),
                        ('thin public beta cap', beta_thin), ('thin public win cap', win_thin)]:
        print(f'{name} <= {fmt(value, up=True)}')
    for name, value in [('critical beta lower', crit_lo),
                        ('certified violating fraction', t),
                        ('one-plan passing-window lower', issue_lo),
                        ('general interior mass lower', mass_lo),
                        ('fixed-key exceeding fraction lower', nu_lo)]:
        print(f'{name} >= {fmt(value, up=False)}')
    sensitivity(layouts, m)


def sensitivity(layouts, m):
    network = []
    count = 0
    for params in layouts:
        print(f'level {params.level}, W={params.window}, '
              f'alpha <= {fmt(params.alpha, up=True)}, '
              f'e_* <= {fmt(params.exception, up=True)}, '
              f'strict fraction <= {fmt(params.fraction, up=True)}')
        print('log2(Q0) log2(Qon) t K d(exact) eps(upper) '
              'beta_hidden(upper) beta_public(upper) win_hidden(upper) win_public(upper)')
        for pre_log in (32, 40, 48, 56):
            pre = 2**pre_log
            _, _, _, hidden, public = coverage(params, pre, m)
            for on_log in (20, 32, 40):
                online = 2**on_log
                t, k, eps, d, cost = ledger(params.alpha, pre, online, params.window, True)
                p_hidden = win_bound(hidden, eps, cost)
                p_public = win_bound(public, eps, cost)
                print(pre_log, on_log, t, k, d, fmt(eps, up=True), table_value(hidden),
                      table_value(public), table_value(p_hidden), table_value(p_public))
                count += 1
                if pre == PRE and on_log in (20, 32):
                    values = [network_bound(p_hidden, n) for n in (1, 10**4, 10**8)]
                    assert values[0] == p_hidden <= values[1] <= values[2] <= 1
                    assert (values[2] == 1) == (params.level == 80 or
                                                (params.level == 88 and on_log == 32))
                    common = [common_oracle_bound(params, m, pre, online, n)
                              for n in (1, 10**4, 10**8)]
                    assert common[0] == p_hidden and values[1] <= common[1] < 1
                    assert common[2] == 1
                    network.append((params.level, on_log,
                                    *(table_value(p) for p in values+common[1:])))
    assert count == 36 and len(network) == 6
    print('hidden, log2(Q0)=48: level log2(Qon) targeted; '
          'independent instances/local continuations T=10000,100000000; '
          'shared hash with free interactive peers T=10000,100000000 (upper)')
    for row in network:
        print(*row)


if __name__ == '__main__':
    main()
