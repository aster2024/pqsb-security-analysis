"""Audit the serialized domains and the rounded entries of the companion article."""
from collections import Counter
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction as F
from functools import lru_cache
from hashlib import new, sha256
from math import comb, isqrt
from pathlib import Path
import re


U, V = 2**256, 2**160
ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
N, H, W = 113, 8, 2**28
R = 2**29 * (2**31 - 1)
SCALE = 2**512
CURVE_PRIME = 2**256 - 2**32 - 977
FIXED_R = 0x3b78ce563f89a0ed9414f5aa28ad0d96d6795f9c63


def root(x, up):
    x = F(x)
    a, b = x.numerator * SCALE**2, x.denominator
    k = isqrt(a // b)
    return F(k + (up and k*k*b < a), SCALE)


def tex_upper(value):
    if value == 1:
        return '1'
    with localcontext() as ctx:
        ctx.prec = 7
        ctx.rounding = ROUND_CEILING
        d = Decimal(value.numerator) / Decimal(value.denominator)
        mantissa, exponent = format(d, '.6E').split('E')
        rounded = F(mantissa) * F(10)**int(exponent)
        assert value <= rounded < value + F(10)**(int(exponent)-6)
        return rf'\sci{{{mantissa}}}{{{int(exponent)}}}'


def der_width(n):
    return (n.bit_length()+8)//8


def der_limit(w):
    return (1 << (8*w-1))-1 if w > 0 else 0


def exception(d):
    """Evaluate the note's coordinate-lift count in the Espresso elimination."""
    def count(width, top):
        return max(0, min(top, der_limit(width))-der_limit(width-1))
    pairs = wrapped = 0
    for a in range(1, 34):
        for b in range(1, min(33, d-7-a)+1):
            num_t = count(b, ORDER-1)
            pairs += count(a, ORDER-1) * num_t
            wrapped += count(a, CURVE_PRIME-ORDER-1) * num_t
    w = d-7-der_width(ORDER-FIXED_R)
    single, double = 4 * 2**2, 4 * 4**2
    assert (single, double, double-single) == (16, 64, 48)
    choices = single * (pairs-wrapped) + double * wrapped
    return F(4*der_limit(w), ORDER) + F(256*choices, ORDER**2)


@lru_cache(maxsize=1)
def model_inputs():
    # D-28 magnitude bytes, positive DER sign, both signs and both windows.
    def width(d):
        return 2**(8*(d-28)-1)
    m = ((ORDER-1)//2 - 2*width(59))//N - 2*width(59)-1
    assert m >= 2**240
    assert N*(F(1, 2**204) + F(2, m)) <= F(1, 2**197)
    assert (der_width(FIXED_R), der_width(ORDER-FIXED_R)) == (21,33)
    terms, prefix, ordered = F(0), F(1), 1
    for ell, d in enumerate([56]+[59]*7, start=1):
        ordered *= H-ell+1
        terms += F(2*ORDER, U)**(ell+1) * ordered * prefix * exception(d)
        prefix *= F(4*der_limit(d-28), ORDER)
    assert terms**50 * 2**5043 <= 1 and terms < F(1,2**100)
    product = F(4*width(56), ORDER) * F(4*width(59), ORDER)**7
    assert product == F(U, ORDER)**8 / 2**80
    delta = F(U-ORDER, ORDER)
    factor = (1+(2**(H+1)-1)*delta)/(1+delta)**(H+1)
    assert U//(4*V) >= 674 and 2**240//(2*V) >= 674
    assert F(3*V, 2**674) <= F(1, 2**512)
    assert F(1, 2**512) + F(4*N, V)**2 <= F(1, 2**302)
    assert F(3, 4)**4 <= F(1, 2)
    return factor * product + F(1, 2**100)


def presigning(q1, mode, up):
    if mode == 'B1':
        return 2*q1 * root(F(W, R), up)
    salt = F(4*q1, 2**128)
    if mode == 'B2':
        return salt
    assert mode == 'A'
    return salt + F(2*(q1+1), 2**151)


def row_search(q, up):
    return (root(6, up)*(q+3)+1)**2 * model_inputs()


def evaluate(q, q1, mode, k, up, adaptive=True):
    assert 0 <= q1 <= q
    def sqrt(x):
        return root(x, up)
    change = N if mode == 'A' else 0
    budget = q + N + (2*H+8)*W + 9*H+13 + change + int(mode == 'A')
    t = 2*q + H + 2*change
    e = comb(N, 2)*(F(1, U)+F(1, V)) + (
        (sqrt(6)*(t+1)+1)*sqrt(F(N, V)) + (2*t+1)*sqrt(F(1, 2**197)))**2
    collision = 8*((budget+2)*sqrt(budget+1)+1)**2 / U
    switch = F(128*budget**3, U)
    surcharge = presigning(q1, mode, up) if adaptive else F(0)
    return e + collision + switch + (sqrt(k*row_search(q, up)) + surcharge)**2, budget


def rounded_interval(lower, upper):
    assert 0 < lower <= upper
    printed = tex_upper(upper)
    assert printed == tex_upper(lower)
    return printed


def probability_cells(q, q1, k):
    cells = []
    for mode in ('B1', 'B2', 'A'):
        upper, budget = evaluate(q, q1, mode, k, True)
        lower, _ = evaluate(q, q1, mode, k, False)
        assert (upper >= 1) == (lower >= 1)
        change = N if mode == 'A' else 0
        target_calls = 2*(4*H+1) + 8 + H + 2 + 1
        assert budget == (q + N + change + int(mode == 'A') +
                          (6+2*(H+1))*W + target_calls)
        cells.append(rounded_interval(min(1, lower), min(1, upper)))
    return cells


def numeric_rows():
    main, differences, abstract_bounds = [], [], []
    for exponent in (20, 32):
        q = 2**exponent
        for q1, label in ((16, '16'), (q//2, rf'2^{{{exponent-1}}}')):
            for k, policy in ((1, 'First'), (W, 'Any')):
                cells = probability_cells(q, q1, k)
                main.append(f'{exponent} & ${label}$ & {policy} & $'
                            + '$ & $'.join(cells) + r'$ \\')
                if q1 == q//2 and k == 1:
                    assert cells[0] == '1' and cells[1] == cells[2] != '1'
                    abstract_bounds.append((cells[1], str(exponent)))
        fixed, baseline_k = evaluate(q, 16, 'B1', 1, False, adaptive=False)
        fixed_upper, _ = evaluate(q, 16, 'B1', 1, True, adaptive=False)
        overhead = []
        for mode in ('B2', 'A'):
            upper, budget = evaluate(q, 16, mode, 1, True)
            lower, _ = evaluate(q, 16, mode, 1, False)
            assert budget-baseline_k == (114 if mode == 'A' else 0)
            overhead.append(rounded_interval(lower-fixed_upper, upper-fixed))
        differences.append(f'{exponent} & {baseline_k} & {baseline_k+114} & $'
                           + '$ & $'.join(overhead) + r'$ \\')
    return main, differences, abstract_bounds


def check_presigning_regime():
    omega = F(W, R)
    assert omega == F(1, 2**32-2)
    threshold = 2**15
    assert 4*(threshold-1)**2*omega < 1 < 4*threshold**2*omega
    assert presigning(threshold-1, 'B1', True) < 1 < presigning(threshold, 'B1', False)

    # Both salted amplitudes increase with q1, so upper endpoints suffice.
    b2 = presigning(2**48, 'B2', True)
    a = presigning(2**48, 'A', True)
    assert b2**2 == F(1, 2**156)
    assert a == F(1, 2**78) + F(1, 2**102) + F(1, 2**150)
    assert b2**2 < a**2 < F(1, 2**150)
    b2 = presigning(2**120, 'B2', True)
    a = presigning(2**120, 'A', True)
    assert b2 == F(1, 2**6)
    assert a == b2 + F(1, 2**30) + F(1, 2**150)
    assert b2**2 < a**2 < F(1, 2**11)

    # At k=1, the level-80 search term alone saturates the full bound here.
    assert row_search(2**48, False) > 1


def compact(n):
    if n < 253:
        return bytes([n])
    if n <= 65535:
        return b'\xfd' + n.to_bytes(2, 'little')
    raise ValueError(n)


def dh(x):
    return sha256(sha256(x).digest()).digest()


def out(script, sats):
    return sats.to_bytes(8, 'little') + compact(len(script)) + script


def parse_outputs(x):
    result = []
    while x:
        assert len(x) >= 9 and x[8] < 253 and len(x) >= 9+x[8]
        end = 9+x[8]
        result.append(x[:end])
        x = x[end:]
    return result


def masks(flag, p, seq, full, selected):
    acp = bool(flag & 128)
    typ = flag & 31
    zero = bytes(32)
    return (zero if acp else p, zero if acp or typ in (2,3) else seq,
            {2: zero, 3: selected}.get(typ, full))


def preimage(hdr, script, flag):
    assert len(hdr) == 152
    return hdr[:104]+compact(len(script))+script+hdr[104:]+flag.to_bytes(4,'little')


# Fixed selection instructions from Espresso's three public script_of layouts.
# The commitment pool, drops, position gates and public key are assembled below.
SELECTION = {
    '422': ('028f007a01777a01737a6f94947a029b007aa6887a017379a9887a017579a988'
            '0286007a01787a6e94907a0295007aa6887a017879a988017f7a017b7a6e9490'
            '7a0291007aa6887a017b79a9887a017d79a9887a017f79a9887a02810079a988'
            '0283007a7a02840079a988'),
    '224': ('028f007a01727a6e94907a029b007aa6887a017279a98801797a01757a6e9490'
            '7a0297007aa6887a017579a9887a017779a9880283007a017f7a017b7a6f9494'
            '7a0291007aa6887a017b79a9887a017d79a9887a017f79a9887a02810079a988'
            '0283007a7a02840079a988'),
    '424': ('01757a01587a01547a6f94947a0281007aa6887a015479a9887a015679a988'
            '016c7a01597a6e94907a017b7aa6887a015979a98801657a01617a015d7a6f'
            '94947a01777aa6887a015d79a9887a015f79a9887a016179a9887a016379a988'
            '7a016579a98801677a7a016879a988'),
}


def fixture_script(layout):
    h, n = (9,82) if layout == '424' else (8,113)
    def integer(x):
        val = x.to_bytes(der_width(x), 'big')
        return bytes([2,len(val)]) + val
    def opening(x):
        fields = integer(FIXED_R)+integer(x)
        return bytes([0x30,len(fields)])+fields+b'\x01'
    assert {len(opening(2**bits)) for bits in (246,248)} == {59,60}
    margin = der_limit(31)
    cell = ((ORDER-1)//2-2*margin)//n
    roots = [opening(margin+1+(i+1)*cell-2*margin-2) for i in range(n)]
    tags = [sha256(x).digest() for x in roots]
    commitments = [new('ripemd160', t).digest() for t in tags]
    assert all(len(x) in (59,60) and x[7] == 0x56 and x[-1] == 1 for x in roots)
    assert len(set(tags)) == len(set(commitments)) == n
    pool = b''.join(b'\x14'+c for c in reversed(commitments))
    left = n-h-3
    drops = b'\x6d'*(left//2) + b'\x75'*(left%2)
    gates = b''.join(bytes.fromhex('785379ad53798201')+bytes([d])+
                     bytes.fromhex('8878adabadad') for d in [56]+[59]*(h-1))
    pub = bytes.fromhex('0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798')
    script = pool+bytes.fromhex(SELECTION[layout])+drops+gates+b'\x21'+pub+b'\xac'
    at, offsets, opcodes = 0, [0], []
    while at < len(script):
        op = script[at]
        at += 1 + (op if 1 <= op <= 75 else 0)
        assert op not in (0x4c,0x4d,0x4e) and at <= len(script)
        opcodes.append(op)
        if op == 0xab:
            offsets.append(at)
    assert len(offsets) == h+1 and opcodes.count(0xad)+opcodes.count(0xac) == 4*h+1
    assert opcodes.count(0xa9) == h and opcodes.count(0xa6) == 3
    assert [script[21*i+1:21*i+21] for i in range(n)] == list(reversed(commitments))
    return [script[i:] for i in offsets]


def geometry():
    key, salt = bytes(range(20)), bytes(range(32))
    scripts = [b'\x00\x14'+key, b'\xa9\x14'+key+b'\x87',
               b'\x76\xa9\x14'+key+b'\x88\xac', b'\x00\x20'+salt, b'\x51\x20'+salt]
    pay = [out(script, 1700) for script in scripts]
    anchor = out(bytes.fromhex('51024e73'), 330)
    assert [len(x) for x in pay] == [31,32,34,43,43] and len(anchor) == 13
    layouts = {8: (2686, [2845,299,284,269,254,239,224,209,194]),
               9: (2036, [2195,314,299,284,269,254,239,224,209,194])}
    lengths, cases, flags = set(), 0, Counter()
    prevbytes = bytes(range(36))
    seqbytes = (2**31+1).to_bytes(4,'little')
    program = sha256(fixture_script('422')[0]).digest()
    assert dh(pay[1]) == sha256(sha256(pay[1]).digest()).digest() and len(pay[1]) == 32
    for layout in SELECTION:
        h = 9 if layout == '424' else 8
        size, expected = layouts[h]
        suffixes = fixture_script(layout)
        assert len(suffixes[0]) == size
        assert [len(z) for z in suffixes[1:]] == list(range(37+15*(h-1),36,-15))
        assert len(suffixes) == h+1 and len(set(expected)) == h+1
        assert {2036,2686}.isdisjoint(expected)
        assert {4,20,31,32,34,36,43,59,60,152}.isdisjoint(expected)
        for item in pay:
            for tag, amount in ((b'\x00\x20', 700), (b'\x6a\x20',0)):
                payload = program if amount else salt
                salt_item = out(tag+payload, amount)
                assert len(salt_item) == 43
                for opt in ([], [anchor]):
                    txouts = [item, salt_item, *opt]
                    x = b''.join(txouts)
                    lengths.add(len(x))
                    assert parse_outputs(x) == txouts and parse_outputs(x)[1][11:] == payload
                    assert len(x) not in [4,20,32,36,59,60,152,2036,2686,*expected]
                    assert x[7] == 0 and len({x,prevbytes,seqbytes}) == 3
                    selections = [(txouts,i,'item') for i in range(len(txouts))]
                    selections += [([item],0,'full'), (txouts,len(txouts),'zero')]
                    for outputs, idx, policy in selections:
                        full = dh(b''.join(outputs))
                        selected = dh(outputs[idx]) if idx < len(outputs) else bytes(32)
                        single = {'item': selected, 'full': full, 'zero': bytes(32)}[policy]
                        if policy == 'item':
                            assert full != single
                        points = [bytes([j])*36 for j in range(idx)] + [prevbytes]
                        sequences = [j.to_bytes(4,'little') for j in range(idx)] + [seqbytes]
                        P, T = dh(b''.join(points)), dh(b''.join(sequences))
                        for flag in range(256):
                            acp = bool(flag & 128)
                            base = flag % 32
                            p = bytes(32) if acp else P
                            s = T if not acp and base not in (2,3) else bytes(32)
                            o = full
                            if base == 2 or (base == 3 and idx >= len(outputs)):
                                o = bytes(32)
                            elif base == 3:
                                o = dh(outputs[idx])
                            assert masks(flag,P,T,full,single) == (p,s,o)
                            hdr = (bytes([2,0,0,0])+p+s+prevbytes+bytes(8)+seqbytes+o
                                   +(500000000).to_bytes(4,'little'))
                            assert hdr[116:148] == o
                            for script, length in zip(suffixes, expected, strict=True):
                                pp = preimage(hdr,script,flag)
                                assert len(pp) == length and pp[-40:-8] == o
                                assert pp[-4:] == bytes([flag,0,0,0])
                                assert (pp[-4:] == bytes([1,0,0,0])) == (flag == 1)
                                end = 104+len(compact(len(script)))+len(script)
                                assert pp[:104]+pp[end:-4] == hdr
                            flags[acp, {2:'none',3:'single'}.get(base,'ordinary')] += 1
                        cases += 1
    assert lengths == {74,75,77,86,87,88,90,99}
    assert cases == 270
    for acp in (False, True):
        assert [flags[acp, branch] for branch in ('ordinary','none','single')] == [
            cases*120,cases*4,cases*4]
    for r in (0, 2**29-1, 2**29, R-1):
        j,i = divmod(r,2**29)
        lock,sequence = 500000000+i, 2**31+j+1
        assert lock < 2**32 and sequence < 2**32
        assert (sequence-2**31-1)*2**29+lock-500000000 == r
    print('Layouts 422/224 and 424: 9 and 10 distinct preimage lengths; header 152 bytes.')
    print('Salted output-vector lengths:', ', '.join(map(str, sorted(lengths))))
    print(f'Masks and context serialization: {cases} fixtures x 256 flags; per ACP half 120/4/4.')


def main():
    article = Path(__file__).resolve().parent.parent / 'papers' / 'qrom_salted_forward_header.tex'
    if not article.is_file():
        raise FileNotFoundError(f'Missing paper: {article}')
    source = article.read_text(encoding='utf-8')
    geometry()
    model_inputs()
    print('DER pair counts: level-80 multiplicative exception <= 2^(-5043/50).')
    check_presigning_regime()
    print('Pre-signing: B1 threshold 2^15; salted squares < 2^-150 at 2^48 and < 2^-11 through 2^120.')
    probabilities, overheads, abstract_bounds = numeric_rows()
    abstract = source.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
    quoted_bounds = re.findall(r'\$(\\sci\{[\d.]+\}\{-?\d+\})\$\s+at \$Q=2\^\{(\d+)\}\$', abstract)
    assert quoted_bounds == abstract_bounds
    for name, rows in (('probabilities', probabilities), ('overheads', overheads)):
        pattern = rf'^% BEGIN {name}\n(.*?)^% END {name}$'
        match = re.search(pattern, source, re.MULTILINE | re.DOTALL)
        assert match and match.group(1).splitlines() == rows, (name,rows)
        print(name)
        for row in rows:
            print(row)
    print(f'PASS ({article.name}): 24 probability bounds, 4 difference bounds, 4 budgets; directed rational checks.')


if __name__ == '__main__':
    main()
