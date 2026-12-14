"""Numerical and gate checks for any_pass_window_bounds.tex. No wallet or network I/O."""
import ast
import runpy
from bisect import bisect_left, bisect_right
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, localcontext
from fractions import Fraction as F
from math import comb, perm, prod
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
MAT = HERE / 'helpers'
PAPERS = HERE.parent / 'papers'
Q2 = runpy.run_path(str(HERE / 'qrom_salted_bounds.py'))
U, q, V = Q2['U'], Q2['ORDER'], Q2['V']
N, H, W = 113, 8, 2**28
LIMITS = (56,) + (59,) * 7
DELTA = 2**204 - 1
ORDERS = perm(N, H)
WITNESS = (12, 62, 3, 106, 49, 55, 77, 97)


def der_interval(d):
    # Positive minimal signed INTEGER. The fixed r takes 21 bytes.
    width = d - 28
    return 2**(8*(width-1)-1), 2**(8*width-1)-1


def width(d, gate):
    lo, hi = der_interval(d)
    if gate == 'Q2 envelope':
        return hi + 1
    if gate == 'exact DER':
        return hi - lo + 1
    assert gate == 'coarse'
    return hi - lo + 1 - DELTA


def word_weight(h):
    # At most this much probability for one entire difference tuple.
    return F(q + (2**(h+1)-1)*(U-q), U**(h+1))


def pass_upper(gate):
    return ORDERS * word_weight(H) * prod(4*width(d, gate) for d in LIMITS)


def raw_prefix_probability(buckets, shift, order=q, words=U):
    """Exact prefix probability for (Z[0]-Z[1]) % order, two iid suffix digests."""
    excess = words - order
    assert 0 <= excess < order and shift >= 0

    def ramp(start, stop):
        # Sum of max(0,excess-x) on [start,stop).
        length = max(0, min(stop, excess) - start)
        return length*(2*(excess-start)-length+1)//2

    total = 0
    for b in set(buckets):
        assert b >= 0
        start, stop = b << shift, min(order, (b+1) << shift)
        if start < stop:
            total += ((stop-start)*(order+2*excess) + ramp(start, stop)
                      + ramp(order-stop+1, order-start+1))
    return F(total, words**2)


def directed_decimal(x, rounding=ROUND_CEILING, precision=70):
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = rounding
        return Decimal(x.numerator)/Decimal(x.denominator)


def scan_interval(p, w):
    """Enclose 1-(1-p)^w by directed fixed-point squaring, w a power of two."""
    assert 0 <= p <= 1 and w > 0 and (w & (w-1)) == 0
    grid = 10**80
    miss = (1-p)*grid
    lo, hi = miss.__floor__(), miss.__ceil__()
    for _ in range(w.bit_length()-1):
        lo = lo*lo//grid
        hi = -(-(hi*hi)//grid)
    return F(grid-hi, grid), F(grid-lo, grid)


def selected_code(file, names, env):
    """Run only the supplied pure definitions. The wallet's package imports are absent."""
    path = MAT / file
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), env)
    return SimpleNamespace(**{n.name: env[n.name] for n in nodes})


def audit_gate():
    tags = selected_code('p2wsh_tags.py',
                         ('events', 'join', 'run', '_prep', 'solve_tags', 'arrangements'),
                         {'GROUPS': 'ABCD'})
    # The schedule validation and separator parser are outside these pure method tests.
    env = dict(Q=q, pr=SimpleNamespace(bounds=der_interval, KINV=2),
               bisect_left=bisect_left, bisect_right=bisect_right, p2wsh_tags=tags)
    src = selected_code('coarse_planner.py',
                        ('CoarseIndex', 'coarse_sign_ok', 'is_zero_key_edge_bucket', 'assign_tags'), env)
    layout = (N, 'AllBlCllllf', '422')
    chosen, indices = tags.solve_tags(*layout, WITNESS)
    assert chosen == {0: 19, 1: 45, 2: 56}
    assert tags.run(*layout, WITNESS, chosen) == (indices, True)
    assert tags.arrangements(*layout, WITNESS, tuple(chosen.values()), 1) == 1
    cand = [[(j, 1)] for j in WITNESS]
    assert src.assign_tags(*layout, 1, cand) == [a[0] for a in cand]
    assert src.assign_tags(*layout, 1, [cand[0], *cand[:-1]]) is None
    local_class = selected_code('p2wsh_tags.py', ('TagLock',), dict(
        p2wsh=SimpleNamespace(Lock=object), solve_tags=tags.solve_tags,
        arrangements=tags.arrangements)).TagLock
    local = local_class.__new__(local_class)
    local.n,local.sched,local.sizes = layout
    local.h,local.cutoff = H,1
    assert local.assign(cand) == [a[0] for a in cand]
    for entries, expected in (((17,72,108,102,97,8,32,15),0),
                              ((63,97,57,60,83,48,100,26),2)):
        plan = local.plan(entries)
        assert (plan[2] if plan else 0) == expected
        lists = [[(j,1)] for j in entries]
        assert local.assign(lists) is None and src.assign_tags(*layout,1,lists) is None

    # Exercise both modular range tables and their zero-key veto at endpoints.
    # Supply mathematically specified predicate parameters and synthetic public prefixes.
    idx = src.CoarseIndex.__new__(src.CoarseIndex)
    idx.shift_bits, idx.delta = 204, DELTA
    idx.prefixes = [3, 7, 2**45]
    for e, group in ((1, 'pos'), (-1, 'neg')):
        pairs = sorted(((e*(c << 204)) % q, j) for j, c in enumerate(idx.prefixes))
        setattr(idx, f'_{group}_k', [k for k, _ in pairs])
        setattr(idx, f'_{group}_j', [j for _, j in pairs])
    for d in set(LIMITS):
        a, b = der_interval(d)
        for j, c in enumerate(idx.prefixes):
            base = c << 204
            for e in (1, -1):
                for left, right in ((a,b), (q-b,q-a)):
                    lo = left + (DELTA if e == -1 else 0)
                    hi = right - (DELTA if e == 1 else 0)
                    for target in (lo-1, lo, lo+1, hi-1, hi, hi+1):
                        z1 = 1
                        z0 = (z1 + (target-e*base)*pow(2, -1, q)) % q
                        hits = idx.coarse_matches(z0, z1, d)
                        assert hits == idx.coarse_matches_bruteforce(z0, z1, d)
                        veto = src.is_zero_key_edge_bucket(z0, z1, c, 204, e)
                        assert ((j, e) in hits) == (lo <= target <= hi and not veto)
                        if (j, e) in hits:
                            for tail in (0, 1, DELTA//2, DELTA):
                                t = (target+e*tail) % q
                                assert a <= min(t, q-t) <= b
                for edge in (base, base+DELTA):
                    assert src.is_zero_key_edge_bucket(0, edge*pow(2*e,-1,q)%q, c, 204, e)
                    assert src.is_zero_key_edge_bucket(edge*pow(-2*e,-1,q)%q, 0, c, 204, e)

    # Exercise coarse_try_tx on complete nine-word rows. The same first two
    # words can extend to either verdict even for a well-spaced standard pool.
    suffixes = Q2['fixture_script']('422')
    idx.script = suffixes[0]
    idx.codes = [len(idx.script)-len(suffix) for suffix in suffixes]
    idx.h, idx.n, idx.limits = H, N, LIMITS
    idx.sched, idx.sizes, idx.cutoff = layout[1], layout[2], 1
    idx._order = list(range(H))
    idx.prefixes = [((2*j+1)*(q-1)//(4*N)) >> 204 for j in range(N)]
    for e, group in ((1,'pos'),(-1,'neg')):
        pairs = sorted(((e*(c << 204))%q,j) for j,c in enumerate(idx.prefixes))
        setattr(idx, f'_{group}_k', [k for k,_ in pairs])
        setattr(idx, f'_{group}_j', [j for _,j in pairs])
    words = [23]
    for j,d in zip(WITNESS,LIMITS):
        lo, hi = der_interval(d)
        t0 = (lo+hi-DELTA)//2
        words.append((words[-1] + (t0-(idx.prefixes[j]<<204))*pow(2,-1,q))%q)
    row = dict(zip(suffixes,words))
    tx = SimpleNamespace(bip143_digest=lambda inp,suffix,amount: row[suffix])
    assert idx.coarse_try_tx(tx,0) == [a[0] for a in cand]
    row[suffixes[2]] = words[1]
    assert idx.coarse_try_tx(tx,0) is None
    # A disjoint first-position-only example. For each difference and sign,
    # at most two buckets of translations are lost to the zero-key veto.
    centers = sorted((e*(c<<204))%q for c in idx.prefixes for e in (-1,1))
    assert min((centers[(i+1)%len(centers)]-x)%q for i,x in enumerate(centers)) > 2*der_interval(56)[1]
    first_lower = F(N*4*width(56,'coarse')*(q-2*(DELTA+1)),U**2)
    assert W*first_lower > F('14.06979727')

    # DRAWS contains summary cells; no original draw records are supplied.
    tree = ast.parse((MAT / 'p2wsh_tags.py').read_text())
    hist = next(ast.literal_eval(n.value)[('AllBlCllllf', '422', N)] for n in tree.body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == 'DRAWS')
    assert (hist[1], sum(hist)) == (19644, 60000)
    return F(hist[1], sum(hist))


def q2_value(budget, q1, mode, w, k, up):
    # Salted QROM numerical inputs, including the rounded-up exception term.
    root = lambda x: Q2['root'](x, up)
    change = N if mode == 'A' else 0
    t = 2*budget + H + 2*change
    K = budget + N + (2*H+8)*w + 9*H+13 + change + int(mode == 'A')
    e = comb(N, 2)*(F(1, U)+F(1, V)) + (
        (root(6)*(t+1)+1)*root(F(N,V)) + (2*t+1)*root(F(1,2**197)))**2
    C = 8*((K+2)*root(K+1)+1)**2/U
    S = F(128*K**3, U)
    v = (root(6)*(budget+3)+1)**2*Q2['model_inputs']()
    if mode == 'B1':
        d = 2*q1*root(F(w,Q2['R']))
    else:
        d = F(4*q1,2**128) + (F(2*(q1+1),2**151) if change else 0)
    result = e+C+S+(root(k*v)+d)**2
    if w == W:
        assert (result, K) == Q2['evaluate'](budget,q1,mode,k,up)
    return min(F(1), result)


def cell(budget, q1, mode, w, k):
    lo, hi = (q2_value(budget,q1,mode,w,k,up) for up in (False,True))
    assert Q2['tex_upper'](lo) == Q2['tex_upper'](hi)
    return '1' if hi == 1 else format(directed_decimal(hi, precision=7), '.6E')


def percent(interval, certified_upper=False):
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_CEILING if certified_upper else ROUND_HALF_UP
        strings = [format(100*directed_decimal(v, ctx.rounding), '.4f') for v in interval]
        assert strings[0] == strings[1]
        return strings[1]


def main():
    tag_fraction = audit_gate()
    assert ORDERS == 20632508204394240 and q < U < 2*q
    for d in set(LIMITS):
        lo, hi = der_interval(d)
        assert [Q2['der_width'](i)+28 for i in (lo-1, lo, hi, hi+1)] == [d-1,d,d,d+1]
    for b in range(8):
        for shift in (0,1,2):
            raw = sum((((u-v)%11) >> shift) == b for u in range(16) for v in range(16))
            assert raw_prefix_probability([b,b],shift,11,16) == F(raw,16**2)
    assert raw_prefix_probability([0],256) == 1
    soft, exact, coarse = (pass_upper(g) for g in ('Q2 envelope','exact DER','coarse'))
    assert soft == F(ORDERS,2**80)*F(q+511*(U-q),U)
    assert exact == soft*F(255,256)**8
    assert Q2['model_inputs']() == word_weight(H)*q**H*F(1,2**80)*F(U,q)**H + F(1,2**100)
    for name, prob in (('Q2 envelope',soft),('exact DER',exact),('coarse',coarse)):
        k = W*prob
        print(f'{name}: E[count] <= {k}\n  decimal upper {directed_decimal(k)}')
    assert W*coarse < W*exact < W*soft < F('4.582')
    for value, floor in ((W*soft,'4.581337132'),(W*exact,'4.440112488'),(W*coarse,'4.440103986')):
        assert F(floor) < value < F(floor)+F(1,10**9)
    one_pos = N*4*width(56,'coarse')*word_weight(1)
    assert F('14.069797277') < W*one_pos < F('14.069797278')
    print('Exact first-position coarse gate alone, E[count] <=', directed_decimal(W*one_pos))
    print('Raw prefix membership: W * raw_prefix_probability(buckets, shift); universal cap', W)

    # For a fixed difference tuple one free translation remains; each of 16
    # affine zero-key bucket exclusions removes <= 2^204 translations.
    single = F(q-16*(DELTA+1), U**9)*prod(2*width(d,'coarse') for d in LIMITS)
    assert single > 0
    ref_rows, overheads, _ = Q2['numeric_rows']()
    old = (PAPERS/'qrom_salted_forward_header.tex').read_text()
    for label, rows in (('probabilities',ref_rows),('overheads',overheads)):
        assert old.split('% BEGIN '+label+'\n')[1].split('% END '+label)[0].splitlines() == rows
    Q2['check_presigning_regime']()
    tables = {}
    note = (PAPERS/'any_pass_window_bounds.tex').read_text()
    for name, p in (('envelope',soft),('device',coarse)):
        print(f'\n{name}: log2Q Q1 policy  B1  B2  A  (adaptive)')
        lines = []
        for exp in (20,32):
            budget = 2**exp
            for q1 in (16,budget//2):
                for policy, k in (('First',min(1,W*p)),('Any',W*p)):
                    vals = [cell(budget,q1,mode,W,k) for mode in ('B1','B2','A')]
                    lines.append((exp,q1,policy,*vals))
                    print(exp,q1,policy,*vals)
        tables[name] = lines
    assert tables['envelope'][-1][3:] == ('1','4.194344E-4','4.194344E-4')
    assert tables['device'][-1][3:] == ('1','4.065041E-4','4.065041E-4')
    def texcell(value):
        return '1' if value=='1' else (r'\sci{' + value.replace('E','}{') + '}')
    for exp,q1,policy,*vals in tables['device']:
        qlabel = '16' if q1 == 16 else '2^{'+str(exp-1)+'}'
        row = ' & '.join([str(exp),qlabel,policy,*map(texcell,vals)])
        assert row in note, row

    print('\nlog2W: one-tuple liveness lower, liveness upper %, planning estimate %, Any B2/A')
    for exp in (26,27,28,29):
        w = 2**exp
        honest_budget = 2*N+1+(2*H+8)*w+9*H+13
        assert F(comb(honest_budget,2),U) < F(1,10**57)
        # Planning model uses uniform residues, counts assignments as disjoint,
        # ignores edge exclusions and substitutes the recorded tag frequency.
        model_p = F(ORDERS,q**H)*prod(4*width(d,'coarse') for d in LIMITS)*tag_fraction
        lower = scan_interval(single,w)[0]
        upper = percent(scan_interval(coarse,w),certified_upper=True)
        estimate = percent(scan_interval(model_p,w))
        b2,a = (cell(2**32,2**31,m,w,w*coarse) for m in ('B2','A'))
        assert a == b2
        print(exp,directed_decimal(lower,ROUND_FLOOR,9),upper,estimate,b2,a)
        assert ' & '.join([str(exp),estimate,upper,r'\('+texcell(a)+r'\)']) in note
    print('PASS: directed bounds, source gate checks, certificate, Q2 tables and scan table.')


if __name__ == '__main__':
    main()
