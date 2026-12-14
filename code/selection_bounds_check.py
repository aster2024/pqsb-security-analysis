"""Numerical and structural checks for selection_advantage_bounds.tex (stdlib only)."""

import ast
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from functools import lru_cache
from itertools import combinations, product
from math import comb, log2, perm
from pathlib import Path


def generator_source():
    path = (Path(__file__).resolve().parent / "helpers" / "p2wsh_tags.py").resolve()
    if path.is_file():
        return path
    raise FileNotFoundError(f"Missing helper: {path}")


SOURCE = generator_source()
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
POINT = bytes([2 + GY % 2]) + GX.to_bytes(32, "big")
MODELS = {
    "Magic pin": (15, 0, 0, "ordered"),
    "Tag checks": (15, 4, 0, "both"),
    "Pin macros": (16, 6, 1, "both"),
    "Without cosignature": (16, 6, 0, "both"),
    "Published join macros": (16, 7, 1, "both"),
    "Separator inside existing arm": (16, 6, 2, "both"),
    "One replaced separator": (16, 6, 3, "both"),
    "New complete conditional": (16, 6, 4, "both"),
    "Shared checks": (8, 0, 0, "sets"),
}


def integer_search(model):
    a, b, extra, counts = MODELS[model]
    best = (0, 0, 0, 0)
    per_h = {}
    for h in range(1, 201 // a + 1):
        cmax = (201 - a * h - extra) // b if b else 0
        for c in range(cmax + 1):
            spare = 201 - a * h - b * c - extra
            # Both counts increase with N. Ignore all script bytes except the pool.
            n = min(3600 // 21, h + c + 2 * spare)
            if n < h + c:
                continue
            orders = perm(n, h)
            sets = comb(n, h) * comb(n - h, c)
            w = {"both": min(orders, sets), "ordered": orders, "sets": sets}[counts]
            row = (w, h, c, n)
            best = max(best, row)
            per_h[h] = max(per_h.get(h, (0, 0, 0, 0)), row)
    return best, per_h


def independent_search(model):
    # An independent exhaustive search visits even the nonmaximal feasible pool sizes.
    a, b, extra, kind = MODELS[model]
    maximum = 0
    for n in range(1, 172):
        for h in range(1, min(n, 201 // a) + 1):
            for c in range(min(n - h, 201 // b) + 1 if b else 1):
                cost = a * h + b * c + extra + (n - h - c + 1) // 2
                if cost > 201:
                    continue
                order_count = comb(n, h) * perm(h)
                pair_count = comb(n, h + c) * comb(h + c, c)
                if kind == "both":
                    val = min(order_count, pair_count)
                else:
                    val = order_count if kind == "ordered" else pair_count
                maximum = max(maximum, val)
    return maximum


def graph_bounds():
    for j in (2, 3, None):
        results = []
        for h in range(1, 201 // 7 + 1):
            short = 2 if j is None else max(2, (2 * h + j - 1) // j)
            n = min(171, h + 2 * (201 - 7 * h - short))
            if h <= n:
                results.append((comb(n, h), h, n))
        w, h, n = max(results)
        # Invert the optimization, explicitly visiting all feasible N.
        exact = max(comb(m, k) for m in range(1, 172) for k in range(1, m + 1)
                    if 7 * k + max(2, (2 * k + j - 1) // j if j else 2)
                    + (m - k + 1) // 2 <= 201)
        assert exact == w
        print(f"sharing {j}: h={h}, N={n}, integer={w}, bits={log2(w):.9f}")


def encode_num(v):
    if 0 <= v <= 16:
        return bytes([0 if not v else 0x50 + v])
    assert v > 0
    payload = v.to_bytes((v.bit_length() + 8) // 8, "little")
    return direct_push(payload)


def direct_push(b):
    assert 1 <= len(b) <= 75
    return bytes([len(b)]) + b


def generator_fixture():
    # Load the supplied generator functions directly. Its sibling package imports
    # are absent from the material set. Pool commitments are layout fixtures.
    tree = ast.parse(SOURCE.read_text())
    ns = dict(push=direct_push, num=encode_num)
    opcodes = dict(OVER=0x78, PICK=0x79, ROLL=0x7A, HASH160=0xA9,
                   RIPEMD160=0xA6, EQUALVERIFY=0x88, SIZE=0x82,
                   CHECKSIGVERIFY=0xAD, CHECKSIG=0xAC, CODESEPARATOR=0xAB,
                   DROP=0x75, ADD=0x93)
    opcodes.update({"2DROP": 0x6D, "2DUP": 0x6E, "3DUP": 0x6F})
    ns.update({"OP_" + k: v for k, v in opcodes.items()})
    for node in tree.body:
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        needed_value = isinstance(node, ast.Assign) and bool(
            names & {"OP_ABS", "GROUPS", "JOINS", "DRAWS"}) and not any(
                isinstance(n, ast.Call) for n in ast.walk(node))
        needed_def = isinstance(node, ast.FunctionDef) and node.name in {"events", "script_of"}
        if needed_value or needed_def:
            exec(compile(ast.Module([node], []), str(SOURCE), "exec"), ns)
    script = ns["script_of"]([i.to_bytes(20, "big") for i in range(113)],
                             POINT, (56,) + (59,) * 7, "AllBlCllllf", "422")
    pos = 0
    ops = Counter()
    while pos < len(script):
        op = script[pos]
        ops[op] += 1
        assert op not in (76, 77, 78)
        pos += 1 + (op if 1 <= op <= 75 else 0)
    ledger = (len(script), sum(v for k, v in ops.items() if k > 0x60),
              ops[0x6D], ops[0xAB], ops[0xAC] + ops[0xAD], 5 * 8 + 3 + 1)
    assert pos == len(script) and ledger == (2686, 201, 51, 8, 33, 44)
    def rectangle(width):
        return (bytes.fromhex("785379ad537982") + encode_num(width)
                + bytes.fromhex("8878adabadad"))
    bodies = b"".join(rectangle(d) for d in (56,) + (59,)*7)
    assert script.endswith(bodies + direct_push(POINT) + bytes([0xAC]))
    assert len(rectangle(59)) == 15 and len(bytes.fromhex("937c") + rectangle(59)) == 17
    assert len(bytes.fromhex("300602010102010101")) == 9 > 4
    assert (21 * 113, 51, 15 * 8, 34 + 1) == (2373, 51, 120, 35)
    assert len(script) - 2373 - 51 - 120 - 35 == 107
    assert 5 * 8 + 7 * 3 == 61 and (113 - 8 - 3) // 2 == 51
    hist = ns["DRAWS"]["AllBlCllllf", "422", 113]
    kept = Fraction(hist[1], sum(hist))
    assert (hist[1], sum(hist)) == (19644, 60000)
    print("generator bytes/ops/2DROP/separators/sigchecks/witness items", ledger)
    raw = perm(113, 8)
    print("422 ordered, unfiltered two-set, estimated kept, reported proxy (bits)",
          *(f"{log2(x):.9f}" for x in
            (raw, comb(113, 8) * comb(105, 3), kept * raw, kept * raw * Fraction(255, 256)**8)))


def dsha(data):
    return sha256(sha256(data).digest()).digest()


def sighash_fixture():
    # Two inputs, one output. Distinct public byte patterns identify each field.
    outpoints = [bytes([n]) * 32 + n.to_bytes(4, "little") for n in (1, 2)]
    seqs = [n.to_bytes(4, "little") for n in (5, 6)]
    outputs = [bytes.fromhex("01000000000000000151")]
    zero = bytes(32)
    canonical = {1, 2, 3, 129, 130, 131}
    suffixes = [bytes.fromhex("63ab68ac"), bytes.fromhex("68ac")]
    for index in (0, 1):
        messages = set()
        for script in suffixes:
            for v in range(256):
                base = v & 31
                acp = bool(v & 128)
                hp = zero if acp else dsha(b"".join(outpoints))
                hs = zero if acp or base in (2, 3) else dsha(b"".join(seqs))
                ho = (zero if base == 2 or (base == 3 and index >= len(outputs))
                      else dsha(outputs[index] if base == 3 else b"".join(outputs)))
                msg = (bytes.fromhex("02000000") + hp + hs + outpoints[index] +
                       bytes([len(script)]) + script + (42).to_bytes(8, "little") +
                       seqs[index] + ho + bytes(4) + v.to_bytes(4, "little"))
                assert msg[-4:] == bytes([v, 0, 0, 0])
                assert (hp == zero) == (v >= 128)
                assert (hs == zero) == (v >= 128 or v % 32 in {2, 3})
                assert (ho == zero) == (v % 32 == 2 or (v % 32 == 3 and index == 1))
                messages.add(msg)
        assert len(messages) == 512
        assert len({dsha(m) for m in messages}) == 512
    assert len(canonical) == 6 and len(set(range(256)) - canonical) == 250
    print("sighash fixture:", 2 * 2 * 256, "serialized preimages checked")


def branch_fixture():
    for b in range(1, 9):
        paths = set()
        for bits in product((0, 1), repeat=b):
            last = 0
            contexts = []
            for i, bit in enumerate(bits, 1):
                if bit:
                    last = i
                contexts.append(last)
            paths.add(tuple(contexts))
        assert len(paths) == 2**b
    b = 50
    loop = bytes.fromhex("63ab68") + direct_push(POINT) + bytes([0xAD])
    old_separator = bytes.fromhex("ab")
    empty_arm = bytes.fromhex("6368")
    full_block = bytes.fromhex("63ab68")
    # Every byte in these fragments is one counted opcode.
    assert all(op > 0x60 for op in full_block)
    assert (len(full_block) - len(empty_arm), len(full_block) - len(old_separator),
            len(full_block)) == (1, 2, 3)
    assert (4 * b, b * len(loop) + 1, 2 * b, 2**b) == (200, 1901, 100, 1125899906842624)
    print("branch example: 200 ops, 1901 bytes, 100 arguments, 51 suffixes, 2^50 schedules")


def graph_fixture():
    # Additive prime-order model, one lift pair, three signature checks
    # under one variable key. Certificates are ideal authentic openings.
    q = 11
    values = (1, 2, 3)
    labels = list(product(range(q), repeat=3))
    sets = {}
    for s in values:
        direct = {z for z in labels if any(
            all((zi + d) % q in (s, q - s) for zi in z) for d in range(1, q))}
        via_lifts = {tuple((sign * s - d) % q for sign in signs)
                     for signs in product((-1, 1), repeat=3) for d in range(1, q)}
        assert direct == via_lifts
        sets[s] = direct
    released = Counter(next(s for s in values if z in sets[s]) for z in set.union(*sets.values()))
    success = sum(released.values())
    theta = Fraction(success, len(labels))
    a = {s: Fraction(len(points), len(labels)) for s, points in sets.items()}
    alpha = sum(Fraction(n, success) * a[s] for s, n in released.items())
    collision = sum(Fraction(n, success)**2 for n in released.values())
    assert alpha >= theta * collision and theta / alpha <= len(values)
    assert (theta, alpha, theta / alpha) == (Fraction(191, 1331), Fraction(71, 1331),
                                             Fraction(191, 71))
    print("toy shared-signature graph: counts", sorted(released.items()),
          "support sizes", [len(sets[s]) for s in values],
          "theta", theta, "optimal alpha", alpha, "ratio", theta / alpha, "collision", collision)


def shared_vertex_fixture():
    q = 11
    kappa = 6
    lifts = (kappa, -kappa)
    for s, t in product(range(1, q), repeat=2):
        for k, other in product(lifts, repeat=2):
            same_value = (k * s - other * t) % q == 0
            expected = s == (t if k == other else -t) % q
            assert same_value == expected
            if s == t:
                assert same_value == (k == other)
    for length in (3, 4):
        compatible = any(all((cycle[i - 1] + cycle[i]) % q == 0 for i in range(length))
                         for cycle in product(range(1, q), repeat=length))
        assert compatible == (length % 2 == 0)
    print("shared vertex: duplicate lifts, signed scalars, odd/even cycles checked over F_11")


def partitions(size):
    """Restricted growth strings encode every equality pattern exactly once."""
    labels = [()]
    for _ in range(size):
        labels = [row + (j,) for row in labels for j in range(max(row, default=-1) + 2)]
    return labels


def graph_rows(edges, key_ids, short_ids=None):
    """(digest, signature wire, key wire). Short rows cross the two endpoint keys."""
    rows = []
    for i, (left, right) in enumerate(edges):
        a, b = key_ids[2*i:2*i + 2]
        rows.extend(((left, i, a), (right, i, b)))
        if short_ids is not None:
            short = len(edges) + short_ids[i]
            rows.extend(((left, short, b), (right, short, a)))
    return rows


def graph_ledger(n, h, rows):
    """Emit a complete check program with a selectable pool. This lowering is not minimal."""
    checks = sorted(set(rows))
    signatures = 1 + max(s for _, s, _ in checks)
    keys = 1 + max(k for _, _, k in checks)
    m = signatures + keys
    program = bytearray()
    for i in reversed(range(n)):
        program.extend(direct_push((i + 1).to_bytes(20, "big")))

    def number(v):
        program.extend(encode_num(v))

    def cleanup(count):
        program.extend([0x6D] * (count // 2) + [0x75] * (count % 2))

    for i in range(h):
        number(n - i)
        program.extend((0x7A, 0x7A))
        number(n - i + h - i - 1 + m - 1 - i)
        program.extend((0x79, 0xA9, 0x88))
    cleanup(n - h)
    for s in range(h, signatures):
        number(m - 1 - s)
        program.extend((0x79, 0x82))
        number(59)
        program.extend((0x88, 0x75))
    last = 0
    for digest, s, k in checks:
        if digest != last:
            assert digest == last + 1
            program.append(0xAB)
            last = digest
        number(m - 1 - s)
        program.append(0x79)
        number(keys - k)
        program.extend((0x79, 0xAD))
    cleanup(m)
    program.append(0x51)

    # Symbolic stack readback under a concrete legal selection (depth zero each time).
    # All HASH160/EQUALVERIFY and ECDSA leaves here record operand identity only.
    operands = [("sig", s) for s in range(signatures)] + [("key", k) for k in range(keys)]
    stack = operands + [0] * h
    inspected, looked_up = [], []
    pc = operations = digest = 0
    while pc < len(program):
        op = program[pc]
        pc += 1
        operations += op > 0x60
        if 1 <= op <= 75:
            value = program[pc:pc + op]
            pc += op
            stack.append(("literal", int.from_bytes(value, "big") - 1) if op == 20
                         else int.from_bytes(value, "little"))
        elif op == 0 or 0x51 <= op <= 0x60:
            stack.append(0 if op == 0 else op - 0x50)
        elif op in (0x79, 0x7A):
            index = -1 - stack.pop()
            stack.append(stack[index] if op == 0x79 else stack.pop(index))
        elif op == 0xA9:
            kind, i = stack.pop()
            assert kind == "sig"
            looked_up.append(i)
            stack.append(("literal", i))
        elif op == 0x88:
            assert stack.pop() == stack.pop()
        elif op == 0x82:
            assert stack[-1][0] == "sig" and stack[-1][1] >= h
            stack.append(59)
        elif op in (0x6D, 0x75):
            del stack[-(2 if op == 0x6D else 1):]
        elif op == 0xAB:
            digest += 1
        else:
            assert op == 0xAD
            key, sig = stack.pop(), stack.pop()
            assert key[0] == "key" and sig[0] == "sig"
            inspected.append((digest, sig[1], key[1]))
    assert inspected == checks and looked_up == list(range(h)) and stack == [1]
    expected = 5*h + (n-h+1)//2 + 4*(signatures-h) + 3*len(checks) + last + (m+1)//2
    assert operations == expected
    return operations, len(program), m + h


def field_checker(p, vertices):
    """Two exact projections with nonzero keys. Each bit names one full digest vector."""
    vectors = list(product(range(p), repeat=vertices))
    universe = (1 << len(vectors)) - 1

    @lru_cache(None)
    def value(v, x):
        return sum(1 << i for i, z in enumerate(vectors) if z[v] == x)

    @lru_cache(None)
    def difference(v, u, x):
        return sum(1 << i for i, z in enumerate(vectors) if (z[v] - z[u]) % p == x)

    reflected = [sum((-x % p) * p**(vertices-j-1) for j, x in enumerate(z))
                 for z in vectors]

    @lru_cache(None)
    def block(rows):
        direct = eliminated = 0
        for key in range(1, p):
            mask = universe
            for v, s in rows:
                mask &= value(v, (s-key) % p) | value(v, (-s-key) % p)
            direct |= mask
        u, anchor = rows[0]
        for signed in (anchor, -anchor):
            mask = universe ^ value(u, signed % p)
            for v, s in rows[1:]:
                mask &= difference(v, u, (s-signed) % p) | difference(v, u, (-s-signed) % p)
            eliminated |= mask
        assert direct == eliminated
        # Intersection over independent key blocks then preserves the same symmetry.
        assert all((direct >> i & 1) == (direct >> j & 1) for i, j in enumerate(reflected))
        return direct

    def check(rows, scalars):
        groups = {}
        for v, s, k in rows:
            groups.setdefault(k, set()).add((v, scalars[s]))
        mask = universe
        for group in groups.values():
            mask &= block(tuple(sorted(group)))
        return mask
    return check, vectors


def topology_fixture():
    p = 7
    cases = {"chain": ((0, 1), (1, 2)), "path": ((0, 1), (1, 2), (2, 3)),
             "star": ((0, 1), (0, 2), (0, 3)), "triangle": ((0, 1), (1, 2), (0, 2))}
    for name, edges in cases.items():
        h = len(edges)
        vertices = 1 + max(v for pair in edges for v in pair)
        check, vectors = field_checker(p, vertices)
        alias_maps = partitions(vertices)
        scalars = tuple(range(1, h+1))
        layouts = compiled = assignments = 0
        for key_ids in partitions(2*h):
            for shorts in [None, *partitions(h)]:
                rows = graph_rows(edges, key_ids, shorts)
                for alias in alias_maps:
                    graph_ledger(8, h, [(alias[v], s, k) for v, s, k in rows])
                    compiled += 1
                layouts += 1
                t = 0 if shorts is None else max(shorts) + 1
                for short_values in product((1, 2), repeat=t):
                    mask = check(rows, scalars + short_values)
                    assignments += 1
                    if any(key_ids[2*i + a] == key_ids[2*j + b] and edges[i][a] == edges[j][b]
                           for i, j in combinations(range(h), 2) for a, b in product(range(2), repeat=2)):
                        assert mask == 0
                    if name == "chain" and shorts is None and key_ids == (0, 1, 2, 0):
                        expected = {z for z in vectors if any(
                            (z[2]-z[0]-f*2+e) % p == 0 and (e-z[0]) % p != 0
                            for e, f in product((-1, 1), repeat=2))}
                        assert {z for i, z in enumerate(vectors) if mask >> i & 1} == expected
                    if name == "chain" and shorts is None and key_ids == (0, 0, 1, 1):
                        same_difference = [z for i, z in enumerate(vectors) if mask >> i & 1
                                           and (z[2] - 2*z[1] + z[0]) % p == 0]
                        assert same_difference == [(x, x, x) for x in range(p)]
                        # Freeing the intermediate keeps only endpoint feasibility.
                        support = {z for i, z in enumerate(vectors) if mask >> i & 1}
                        endpoints = {(first, last) for first, _, last in support}
                        assert len(support) < len(endpoints)*p
        assert layouts == (45 if h == 2 else 1218)
        assert compiled == layouts * len(alias_maps)
        print(name, "key partitions", len(partitions(2*h)), "layouts", layouts,
              "including digest coalescings", compiled, "field assignments", assignments,
              "full digest vectors per test", len(vectors))
    for name, edges in cases.items():
        h = len(edges)
        keys = tuple(range(2*h))
        separate = graph_rows(edges, keys, tuple(range(h)))
        vertex = graph_rows(edges, tuple(v for pair in edges for v in pair), (0,)*h)
        print(name, "pool N=8 exact ops/bytes/args; separate, vertex keys and one short",
              graph_ledger(8, h, separate), graph_ledger(8, h, vertex))


def sum_fixture():
    p = 17
    window = (-1, 0, 1)
    windows = [sum(1 << ((s + w) % p) for w in window) for s in range(p)]
    pairs = list(combinations(range(4), 2))
    total = 0
    worst = 0
    for pool in product(range(p), repeat=4):
        union = 0
        for i, j in pairs:
            hit = windows[(pool[i] + pool[j]) % p]
            union |= hit
            worst = max(worst, hit.bit_count())
        total += union.bit_count()
    theta, alpha = Fraction(total, p**5), Fraction(worst, p)
    assert (theta, alpha, theta/alpha) == (Fraction(56955, 83521), Fraction(3, 17),
                                          Fraction(18985, 4913))
    # Exact two-row support on one key, both lift signs, no zero key.
    check, vectors = field_checker(p, 2)
    pair = (2, 5)
    common = check(((0, 0, 0), (1, 1, 0)), pair)
    split = check(((0, 0, 0), (1, 1, 1)), pair)
    centers = {(z[1]-z[0]) % p for i, z in enumerate(vectors) if common >> i & 1}
    assert centers == {3, 7, 10, 14} and common.bit_count() == 4*(p-1)
    assert split.bit_count() == p**2
    assert (windows[7] & windows[-7]) == 0
    print("ideal unordered sum", theta, alpha, theta/alpha,
          "two committed rows (fixed assignment) common/split key hits", common.bit_count(),
          split.bit_count(), "of", p**2)


def curve_fixture():
    """Exhaust an actual toy curve, including all first scalars of the short wire."""
    p, q = 17, 19
    base = (5, 1)  # y^2 = x^3 + 2x + 2 over F_17

    def add_base(point):
        if point is None:
            return base
        x, y = point
        if x == base[0]:
            if (y + base[1]) % p == 0:
                return None
            slope = (3*x*x + 2) * pow(2*y, -1, p)
        else:
            slope = (base[1] - y) * pow(base[0] - x, -1, p)
        u = (slope*slope - x - base[0]) % p
        return u, (slope*(x-u) - y) % p

    points = [None]
    for _ in range(q-1):
        points.append(add_base(points[-1]))
    affine = {(x, y) for x, y in product(range(p), repeat=2)
              if (y*y - x*x*x - 2*x - 2) % p == 0}
    assert add_base(points[-1]) is None and len(affine) == q-1
    assert set(points[1:]) == affine
    lifts = {r: {k for k in range(1, q) if points[k][0] % q == r} for r in range(1, q)}
    r, a, b = 5, 2, 5
    assert lifts[r] == {1, q-1}
    assert points[2] == (6, 3) and lifts[6] == {2, q-2}

    @lru_cache(None)
    def direct_keys(z, first, second):
        keys = set()
        for d in range(1, q):
            point = points[(z + first*d) * pow(second, -1, q) % q]
            if point is not None and point[0] % q == first:
                keys.add(d)
        return keys

    @lru_cache(None)
    def row_keys(z, first, second):
        return {(k*second - z) * pow(first, -1, q) % q for k in lifts[first]} - {0}

    assert row_keys(0, 6, 1) == direct_keys(0, 6, 1) == {6, 13}

    full, common = set(), set()
    for z0, z1 in product(range(q), repeat=2):
        for x in range(1, q):
            for t in (1, 2):
                def passes(keys):
                    return bool(keys(z1, r, a) & keys(z0, x, t)
                                and keys(z0, r, b) & keys(z1, x, t))
                hit = passes(direct_keys)
                assert hit == passes(row_keys)
                if hit:
                    full.add((z0, z1))
                    if x == r:
                        common.add((z0, z1))
    assert full == {(-u % q, -v % q) for u, v in full}
    assert common < full
    target = {(u, v) for u, v in product(range(q), repeat=2)
              if (u-v-a-b) % q in {0, 1, q-1}}
    assert (len(common), len(full), len(target), len(full & target)) == (0, 146, 57, 22)
    rows = ((1, 0, 0), (0, 1, 1), (0, 2, 0), (1, 2, 1))
    assert graph_ledger(8, 2, rows) == (33, 217, 7)
    print("toy curve F17/order 19 split rectangle; common r/all r/ideal window/intersection",
          len(common), len(full), len(target), len(full & target), "of", q*q)


def main():
    p_curve = 2**256 - 2**32 - 977
    assert 0 < GX < p_curve and 0 < GY < p_curve
    assert (GY**2 - GX**3 - 7) % p_curve == 0
    assert len(POINT) == 33 and POINT[0] == 2 and GY % 2 == 0
    print("generator source", SOURCE.relative_to(Path.cwd()), "compressed secp256k1 G verified")
    for label in MODELS:
        (maximum, h, c, n), _ = integer_search(label)
        assert independent_search(label) == maximum
        print(f"{label} & {h} & {c} & {n} & {maximum} & {log2(maximum):.6f} " + r"\\")
    assert integer_search("Pin macros")[0] == (perm(77, 9), 9, 4, 77)
    assert integer_search("Published join macros")[0] == (perm(113, 8), 8, 3, 113)
    for label, n, bits in (("Separator inside existing arm", 75, "55.339128"),
                           ("One replaced separator", 73, "54.967618"),
                           ("New complete conditional", 71, "54.585148")):
        assert integer_search(label)[0] == (perm(n, 9), 9, 4, n)
        assert f"{log2(perm(n, 9)):.6f}" == bits
    generator_fixture()
    sighash_fixture()
    branch_fixture()
    graph_fixture()
    shared_vertex_fixture()
    graph_bounds()
    sum_fixture()
    curve_fixture()
    topology_fixture()
    print("single-opening bound", log2(171))
    print("all checks passed")


if __name__ == "__main__":
    main()
