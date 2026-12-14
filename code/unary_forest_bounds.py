#!/usr/bin/env python3
"""Check syntactic counts, witness-v0 fixtures, and two-row signature elimination using stdlib only."""
from functools import lru_cache
from hashlib import new, sha1, sha256
from itertools import product
from math import log2


IF, ELSE, END = 0x63, 0x67, 0x68
TO, FROM, DUP, OVER, SWAP = 0x6b, 0x6c, 0x76, 0x78, 0x7c
EQ, EV, ADD, AND, NUMEQUAL = 0x87, 0x88, 0x93, 0x9a, 0x9c
SEP, CS, CSVERIFY, MS = 0xab, 0xac, 0xad, 0xae
HASH = list(range(0xa6, 0xab))
ONE = 0x51


def ops(*values):
    return bytes(values)


def push(raw):
    assert 1 <= len(raw) <= 75
    return bytes([len(raw)]) + raw


def h256(raw):
    return sha256(sha256(raw).digest()).digest()


def chain(raw, word):
    for code in word:
        if code == 0xa6:
            raw = new("ripemd160", raw).digest()
        elif code == 0xa7:
            raw = sha1(raw).digest()
        elif code == 0xa8:
            raw = sha256(raw).digest()
        elif code == 0xa9:
            raw = new("ripemd160", sha256(raw).digest()).digest()
        elif code == 0xaa:
            raw = h256(raw)
        else:
            raise ValueError(code)
    return raw


def instructions(code):
    """Read program instruction boundaries. Push payloads are always data."""
    i = 0
    while i < len(code):
        op = code[i]
        i += 1
        length = 0
        if 1 <= op <= 75:
            length = op
        elif 0x4c <= op <= 0x4e:
            n = 1 << (op - 0x4c)
            assert i + n <= len(code)
            length = int.from_bytes(code[i:i+n], "little")
            i += n
        assert length <= 520 and i + length <= len(code)
        data = code[i:i+length]
        i += length
        yield i, op, data


def parsed_tree(code):
    stream = list(instructions(code))

    def read(i):
        seq = []
        while i < len(stream):
            _, op, _ = stream[i]
            if op in (ELSE, END):
                break
            if op != IF:
                seq.append(op)
                i += 1
                continue
            yes, i = read(i + 1)
            no = []
            if i < len(stream) and stream[i][1] == ELSE:
                no, i = read(i + 1)
            assert i < len(stream) and stream[i][1] == END
            seq.append((yes, no))
            i += 1
        return seq, i

    tree, end = read(0)
    assert end == len(stream)
    return tree


def paths(seq):
    count = 1
    for item in seq:
        if isinstance(item, tuple):
            count *= paths(item[0]) + paths(item[1])
    return count


def ledger(code):
    stream = list(instructions(code))
    return len(code), sum(op > 0x60 for _, op, _ in stream), paths(parsed_tree(code))


def mask_product(left, right):
    return {a | b for a in left for b in right}


def maximize(limit, binary_cost=3):
    # best[k][e] is the maximum name count for at most k ops and empty-name availability e.
    # arms[k] optimizes the union of two arms before multiplying by the condition to avoid a triple loop.
    best, arms = [], []
    for k in range(limit + 1):
        row = best[-1].copy() if best else [0, 1]
        if k >= 2:
            row[1] = max(row[1], 2)
        if k >= 4:
            row[0] = max(row[0], 1)
        for cost, choices in ((binary_cost, best), (3, arms)):
            for i in range(k - cost + 1):
                j = k - cost - i
                for e, m in enumerate(best[i]):
                    for f, n in enumerate(choices[j]):
                        row[e & f] = max(row[e & f], m * n)
        best.append(row)
        union = [0, 0]
        for i in range(k + 1):
            for e, m in enumerate(best[i]):
                for f, n in enumerate(best[k-i]):
                    if m and n:
                        union[e | f] = max(union[e | f], m + n - (e & f))
        arms.append(union)
    return best


def exhaustive_small(limit):
    # Independently enumerate all reachable (m, e) for small trees without pruning suboptimal states.
    @lru_cache(None)
    def at(k):
        rows = {(1, 1)}
        if k >= 2:
            rows.add((2, 1))
        if k >= 4:
            rows.add((1, 0))
        for i in range(k - 2):
            for m, e in at(i):
                for n, f in at(k-3-i):
                    rows.add((m*n, e & f))
                for j in range(k-2-i):
                    for n, f in at(j):
                        for t, g in at(k-3-i-j):
                            rows.add((m*(n+t-(f & g)), e & (f | g)))
        return rows
    return [[max((m for m, f in at(k) if f == e), default=0) for e in (0, 1)]
            for k in range(limit + 1)]


def guard(data, word):
    return bytes(word) + push(chain(data, word)) + ops(EQ)


def extremal_code():
    serial = iter(range(57))

    def atom():
        root = bytes([next(serial)]) * 8
        return guard(root, [0xa6])
    script = atom()
    for _ in range(2):
        script += ops(TO) + atom() + ops(FROM, AND)
    for _ in range(27):
        script += ops(IF) + atom() + ops(ELSE) + atom() + ops(END)
    assert list(serial) == []
    return script


P = 2**256 - 2**32 - 977
Q = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)


def add(a, b, p=P, coeff=0):
    if a is None or b is None:
        return b if a is None else a
    x, y = a
    u, v = b
    if x == u and (y+v) % p == 0:
        return None
    slope = ((3*x*x+coeff)*pow(2*y, -1, p) if a == b else (v-y)*pow(u-x, -1, p)) % p
    nx = (slope*slope-x-u) % p
    return nx, (slope*(x-nx)-y) % p


@lru_cache(None)
def mul(k, point=G):
    acc = None
    while k:
        if k & 1:
            acc = add(acc, point)
        point = add(point, point)
        k >>= 1
    return acc


def key(d):
    x, y = mul(d)
    return bytes([2 + y%2]) + x.to_bytes(32, "big")


def der(r, s):
    def integer(n):
        raw = n.to_bytes((n.bit_length()+8)//8, "big")
        return b"\x02" + push(raw)
    return b"\x30" + push(integer(r) + integer(s)) + b"\x01"


def check(sig, pub, z):
    if not sig:
        return False
    x = int.from_bytes(pub[1:], "big")
    assert len(pub) == 33 and pub[0] in (2, 3) and x < P
    y = pow((x**3+7) % P, (P+1)//4, P)
    assert (y*y-x**3-7) % P == 0
    point = (x, y if y%2 == pub[0]%2 else P-y)
    mid = 4 + sig[3]
    r = int.from_bytes(sig[4:mid], "big")
    s = int.from_bytes(sig[mid+2:-1], "big")
    assert 0 < s < Q and 0 < r < Q and sig == der(r, s)
    inv = pow(s, -1, Q)
    result = add(mul(z*inv % Q), mul(r*inv % Q, point))
    return result is not None and result[0] % Q == r


def number(n):
    if n == 0:
        return b""
    a = abs(n)
    raw = bytearray(a.to_bytes((a.bit_length()+8)//8, "little"))
    if n < 0:
        raw[-1] |= 0x80
    return bytes(raw)


def run(code, args, digests):
    stack, alt, active = list(args), [], []
    offset = cost = 0
    signs, decisions = [], []
    for pc, op, raw in instructions(code):
        cost += op > 0x60
        if op == IF:
            flag = False
            if all(active):
                value = stack.pop()
                assert value in (b"", b"\x01")
                flag = bool(value)
                decisions.append(flag)
            active.append(flag)
        elif op == ELSE:
            active[-1] = not active[-1]
        elif op == END:
            active.pop()
        elif not all(active):
            continue
        elif 1 <= op <= 75:
            stack.append(raw)
        elif op == ONE:
            stack.append(b"\x01")
        elif op in (DUP, OVER):
            stack.append(stack[-1 if op == DUP else -2])
        elif op == TO:
            alt.append(stack.pop())
        elif op == FROM:
            stack.append(alt.pop())
        elif op == SWAP:
            stack[-2:] = stack[-2:][::-1]
        elif op in HASH:
            stack.append(chain(stack.pop(), [op]))
        elif op in (EQ, EV):
            ok = stack.pop() == stack.pop()
            if op == EV:
                assert ok
            else:
                stack.append(number(ok))
        elif op in (AND, ADD, NUMEQUAL):
            # All arithmetic operands in the fixture are non-negative and minimally encoded.
            rawargs = [stack.pop(), stack.pop()]
            a, b = (int.from_bytes(x, "little") for x in rawargs)
            assert all(len(x) <= 4 for x in rawargs) and rawargs == [number(a), number(b)]
            stack.append(number({ADD: a+b, AND: bool(a and b), NUMEQUAL: a == b}[op]))
        elif op == SEP:
            offset = pc
        elif op in (CS, CSVERIFY):
            pub, sig = stack.pop(), stack.pop()
            ok = check(sig, pub, digests[offset])
            signs.append((offset, ok))
            if op == CSVERIFY:
                assert ok
            else:
                stack.append(number(ok))
        else:
            raise ValueError(op)
        assert len(stack) + len(alt) <= 1000 and cost <= 201
    assert not active and not alt and len(stack) == 1
    return stack[0] == b"\x01", decisions, signs, cost


def compact(n):
    return bytes([n]) if n < 253 else b"\xfd" + n.to_bytes(2, "little")


def bip143(code, offset, fee):
    def le(n, size):
        return n.to_bytes(size, "little")
    prev = bytes(range(32)) + le(0, 4)
    seq = le(0xfffffffd, 4)
    pay = b"\x00\x14" + chain(key(1), [0xa9])
    output = le(100000-fee, 8) + compact(len(pay)) + pay
    suffix = code[offset:]
    raw = (le(2, 4) + h256(prev) + h256(seq) + prev + compact(len(suffix)) + suffix
           + le(100000, 8) + seq + h256(output) + le(0, 4) + le(1, 4))
    return int.from_bytes(h256(raw), "big") % Q


def fixture(spilled):
    r = G[0]
    assert r+Q >= P
    sc, sj, tau = [der(r, n) for n in (11, 13, 17)]
    xa, xb, default = b"first private root", b"second private root", bytes(5)
    c = ops(DUP, 0xa9) + push(chain(sc, [0xa9])) + ops(EV, SWAP, CS)
    a = guard(xa, HASH)
    j = (ops(DUP, 0xa7, 0xa8) + push(chain(sj, [0xa7, 0xa8]))
         + ops(EV, OVER, CSVERIFY, SEP) + push(tau) + ops(SWAP, CS))
    b = guard(xb, [0xa8, 0xa6])
    ordinary = push(key(1)) + ops(CS)
    join = c + ops(TO) + a + ops(FROM, ADD) if spilled else c + ops(SWAP) + a + ops(ADD)
    code = (join + ops(ONE, NUMEQUAL, IF) + j + ops(ELSE)
            + b + ops(TO) + ordinary + ops(FROM, AND, END))
    size, cost, count = ledger(code)
    sep, = [pc for pc, op, _ in instructions(code) if op == SEP]
    expected = (218, 34, 2, 111) if spilled else (217, 33, 2, 110)
    assert (size, cost, count, sep) == expected
    assert chain(default, HASH) != chain(xa, HASH)
    assert chain(default, [0xa8, 0xa6]) != chain(xb, [0xa8, 0xa6])
    # Two genuinely serialized distinct payments and two controlled challenges intersecting on the specified rows.
    held = None
    for fee in (1000, 1001):
        z = bip143(code, 0, fee)
        # Second candidate takes only the three inputs B, A, C from the old disclosure; free fields are rebuilt.
        b_root, a_root, c_sig = (xb, xa, sc) if held is None else held
        mid = 4 + c_sig[3]
        c_r = int.from_bytes(c_sig[4:mid], "big")
        c_s = int.from_bytes(c_sig[mid+2:-1], "big")
        p0 = (c_s-z)*pow(c_r, -1, Q) % Q  # This known first scalar has lift +1.
        ord_s = (z+r) % Q
        args = [der(r, min(ord_s, Q-ord_s)), b_root, a_root, key(p0), c_sig]
        ok, path, signs, n = run(code, args, {0:z, sep:bip143(code, sep, fee)})
        assert ok and path == [False] and signs == [(0,True), (0,True)] and n == cost
        assert max(map(len, args)) <= 80
        held = args[1], args[2], args[4]
    for z in (101, 203):
        labels = {0:z, sep:z+4}
        ordinary_s = (z+r) % Q
        for abit, cbit in product((False, True), repeat=2):
            d = (11-z)*pow(r,-1,Q) % Q if cbit else 1
            args = ([key((13-z)*pow(r,-1,Q) % Q), sj] if abit != cbit else
                    [der(r, min(ordinary_s, Q-ordinary_s)), xb])
            args += [xa if abit else default, key(d), sc]
            ok, path, signs, n = run(code, args, labels)
            assert ok and path == [abit != cbit] and signs[0] == (0, cbit) and n == cost
            if path[0]:
                assert signs[1:] == [(0,True),(sep,True)]
                assert not run(code, args, {0:z, sep:z+5})[0]
    cond = mask_product({frozenset("C")}, {frozenset(), frozenset("A")})
    names = mask_product(cond, {frozenset("J"), frozenset(), frozenset("B")})
    assert len(names) == 6 and count == 2
    print("Branch fixture (bytes, ops, paths, post-sep offset, name bound)", size, cost, count, sep, len(names))


def default_across_arms():
    # One witness bit selects the arm, then HASH160 is applied to the canonical boolean string; old arm excludes new arm's root.
    default = bytes(5)
    branches = (guard(b"private left", [0xa8]), guard(b"private right", [0xa7, 0xa6]))
    suffix = ops(0xa9) + push(chain(b"", [0xa9])) + ops(EQ)
    code = ops(IF) + branches[0] + ops(ELSE) + branches[1] + ops(END) + suffix
    for old_arm in (False, True):
        old = [b"another nonmatching input", number(old_arm)]
        ok, path, _, _ = run(code, old, {})
        assert ok and path == [old_arm]
        ok, path, _, _ = run(code, [default, number(not old_arm)], {})
        assert ok and path == [not old_arm]
    assert paths(parsed_tree(code)) == 2


def toy():
    points = [None]
    for _ in range(18):
        points.append(add(points[-1], (5,1), 17, 2))
    assert len(set(points)) == 19 and add(points[-1], (5,1), 17, 2) is None
    r = 5
    lifts = {k for k in range(1,19) if points[k][0] % 19 == r}
    assert lifts == {1,18}
    checks = 0
    for u, v in product(range(19), repeat=2):
        predicted = []
        direct = []
        for z, s in ((u,2),(v,5)):
            predicted.append({(k*s-z)*pow(r,-1,19) % 19 for k in lifts} - {0})
            direct.append({d for d in range(1,19)
                           if (t := points[(z+r*d)*pow(s,-1,19) % 19]) and t[0] % 19 == r})
        for truth in product((False, True), repeat=2):
            want = set(range(1,19))
            for bit, group in zip(truth, predicted):
                want = want & group if bit else want - group
            assert want == {d for d in range(1,19) if tuple(d in g for g in direct) == truth}
            checks += 1
    print("Small curve (digest pairs, sign patterns checked)", 19**2, checks)


def main():
    if not __debug__:
        raise RuntimeError("Run with normal Python (without -O) so assertions are enabled")
    best = maximize(201)
    assert best[:16] == exhaustive_small(15)
    assert best[201] == [3**28, 8*3**27]
    assert ledger(extremal_code()) == (1398, 201, 2**27)
    print("201-op relaxation (no empty name, with empty name, max bits)", *best[201], f"{log2(max(best[201])):.9f}")
    print("Extremal syntactic skeleton (bytes, ops, paths)", *ledger(extremal_code()))
    relaxed = maximize(201, binary_cost=1)[201]
    assert relaxed == [2**65, 2**67]
    print("Fixed wiring, binary ops counted once (no empty, with empty)", *relaxed)
    assert number(2**31-1).hex() == "ffffff7f" and number(2**31).hex() == "0000008000"
    # CHECKMULTISIG in an unexecuted branch still pays its base cost; key count is added only when executed.
    multi = ops(IF, 0, 0) + push(key(1)) + ops(ONE, MS, ELSE, ONE, END)
    assert ledger(multi) == (42, 4, 2)
    for active in (False, True):
        st, charge, taking = [number(active)], 0, True
        for _, op, raw in instructions(multi):
            charge += op > 0x60
            if op == IF:
                taking = bool(st.pop())
            elif op == ELSE:
                taking = not taking
            elif op == END:
                taking = True
            elif taking:
                if op == MS:
                    n = int.from_bytes(st.pop(),"little")
                    charge += n
                    assert n == 1 and st.pop() == key(1)
                    signatures, dummy = st.pop(), st.pop()
                    assert signatures == dummy == b""
                    st.append(number(1))
                else:
                    st.append(raw if op == 33 else number(op == ONE))
        assert st == [number(1)] and charge == 4 + active
    assert ledger(ops(0, IF) + ops(DUP)*200 + ops(END, ONE))[1] == 202
    assert ledger(ops(ONE)*3601) == (3601, 0, 1)
    assert ledger(push(ops(IF, ELSE, END, SEP)) + ops(IF, IF, ELSE, END, ELSE, END))[2] == 3
    fixture(spilled=True)
    fixture(spilled=False)
    default_across_arms()
    toy()


if __name__ == "__main__":
    main()
