"""Exhaustive path and amplitude identities."""

from itertools import product


def check_rounds():
    # Entries are pairs (generated, tested), in bit-mask notation.
    ports = [(0, 0), (1, 0), (2, 1), (4, 2), (0, 5), (0, 2)]
    rounds = [(a | b, p | q) for a, p in ports for b, q in ports]
    total = simultaneous = checks = 0
    for term in product(rounds, repeat=3):
        total += 1
        simultaneous += int(any(a & p for a, p in term))
        seen = first = 0
        for a, p in term:
            first |= p & ~seen
            seen |= a
        suffix = 0
        for a, p in reversed(term):
            demand = p | (suffix & ~a)
            for i in range(8):
                rest = i & ~p
                assert (i & ~demand == 0) == (not a & rest and not rest & ~suffix)
                checks += 1
            suffix = demand
        assert first == suffix
    assert (total, simultaneous, checks) == (46656, 29080, 1119744)
    # 0 = background, 1 through 4 = core, 5 = exit.
    exits = 0
    for term in product(range(6), repeat=4):
        if 5 not in term:
            continue
        exits += 1
        demand = 0
        for a, b in (term[2:], term[:2]):
            generated = sum(1 << (i-1) for i in {a, b} if 1 <= i <= 4)
            parents = (1 << max(0, max(a,b)-1)) - 1
            demand = parents | (demand & ~generated)
        assert demand.bit_count() >= 3
    assert exits == 671
    print(f"terms={total} simultaneous={simultaneous} tests={checks} exit_terms={exits}")


def depth(parents, keep):
    heights = [0] * len(parents)
    for v, mask in enumerate(parents):
        if keep >> v & 1:
            heights[v] = 1 + max(
                (heights[u] for u in range(v) if mask >> u & 1), default=0
            )
    return max(heights)


def check_graphs():
    graphs = scales = pairs = full = 0
    for n in range(2, 6):
        nodes = (1 << n) - 1
        internal = (1 << (n - 1)) - 1
        # Each nonterminal has a nonempty set of successors.
        for choices in product(*(range(1, 1 << (n - 1 - i)) for i in range(n - 1))):
            graphs += 1
            parents = [0] * n
            for i, row in enumerate(choices):
                for v in range(i + 1, n):
                    if row >> (v - i - 1) & 1:
                        parents[v] |= 1 << i
            need = [0] * (nodes + 1)
            for a in range(1, nodes + 1):
                need[a] = need[a & (a - 1)] | parents[(a & -a).bit_length() - 1]
            remaining = [depth(parents, internal ^ r) for r in range(internal + 1)]
            whole = [depth(parents, nodes ^ r) for r in range(nodes + 1)]
            # Union of selected corrections at fixed demand.
            possible = {0: 0}
            for length in range(1, n):
                scales += 1
                new = {}
                for suffix, used in possible.items():
                    for a, p in enumerate(need):
                        r = p | (suffix & ~a)
                        new[r] = new.get(r, 0) | a | used
                possible = new
                tau = min(r.bit_count() for r, h in enumerate(remaining) if h < length)
                cut = min(r.bit_count() for r, h in enumerate(whole) if h < length + 1)
                assert tau >= cut
                for r, a in possible.items():
                    for s, b in possible.items():
                        pairs += 1
                        if a | b == nodes:
                            full += 1
                            assert remaining[r | s] < length
                            assert (r | s).bit_count() >= tau
    print(f"graphs={graphs} scales={scales} ordered_pairs={pairs} covering_pairs={full}")


def check_amplitudes():
    # Selected edges 0->1, 1->3, 2->3, 3->4 in a complete ordered graph.
    # Character phases followed by a two-bit Walsh transform.
    # Initial state (1,1,1,-1)/2. Common denominator 64. Cuts after 2 and 4.
    labels = [(0, 1), (1, 3), (0, 3), (2, 3), (0, 1)]
    tree = [(), (0,), (), (1, 2), (3,)]
    def sign(a, b):
        return (-1) ** ((a & b).bit_count())

    def layer(state, diagonal):
        return tuple(sum(sign(p, q) * diagonal[q] * state[q] for q in range(4))
                     for p in range(4))

    def run(diags, start=None):
        state = (1, 1, 1, -1) if start is None else tuple(int(q == start) for q in range(4))
        for diag in diags:
            state = layer(state, diag)
        return state

    def join(diags):
        # Sum both Bell indices after canceling the common 1/16 factor.
        a = run(diags[:2])
        b = [run(diags[2:4], i) for i in range(4)]
        c = [run(diags[4:], j) for j in range(4)]
        return tuple(sum(a[i] * b[i][j] * c[j][p] for i in range(4) for j in range(4))
                     for p in range(4))

    def demand(mask):
        r = 0
        for layer_mask in (0b01010, 0b10101):
            a = mask & layer_mask
            parents = (1 << (a.bit_length() - 1)) - 1 if a else 0
            r = parents | (r & ~a)
        return r

    probs = [[0] * 4 for _ in range(2)]
    raw = [[0] * 4 for _ in range(2)]
    groups = {}
    for x in product(range(2), repeat=5):
        truth = []
        base, special, delta = [], [], []
        for v in range(5):
            truth.append((x[v] + sum(truth[u] for u in tree[v])) % 2)
            h, f = [], []
            for q in range(4):
                slots = [(q + 2 * u + v) % 4 for u in range(v)]
                # Address choices on and off the special tuples.
                if q != 3:
                    slots = [labels[u][(q >> (u % 2)) & 1] for u in range(v)]
                y = (v + sum((u + 1) * a for u, a in enumerate(slots))) % 4
                h.append(sign(q, y))
                if all(a in labels[u] for u, a in enumerate(slots)):
                    bit = (x[v] + sum(labels[u].index(slots[u]) for u in tree[v])) % 2
                    y = labels[v][bit]
                f.append(sign(q, y))
            base.append(h)
            special.append(f)
            delta.append([a - b for a, b in zip(f, h)])
        parity = sum(x) % 2
        assert truth[-1] == parity
        actual = run(special)
        assert sum(a * a for a in actual) == 2**12
        assert actual == join(special)
        grouped = {}
        for mask in range(32):
            term = join([delta[v] if mask >> v & 1 else base[v] for v in range(5)])
            row = grouped.setdefault(demand(mask), [0] * 4)
            for p in range(4):
                row[p] += term[p]
        assert tuple(sum(row[p] for row in grouped.values()) for p in range(4)) == actual
        for r, row in grouped.items():
            groups.setdefault(r, {})[x] = row
        for p in range(4):
            low = sum(row[p] for r, row in grouped.items() if r.bit_count() <= 1)
            probs[parity][p] += low**2
            raw[parity][p] += actual[p]**2
    assert raw[0] != raw[1]
    assert probs[0] == probs[1]
    # Keep the signs in each cross term.
    checks = 0
    for r, left in groups.items():
        for s, right in groups.items():
            if (r | s).bit_count() >= 3:
                continue
            for p in range(4):
                checks += 1
                assert sum((-1)**sum(x) * left[x][p] * right[x][p] for x in left) == 0
    print(f"x=32 masks_per_x=32 signed_tests={checks} denominator={16 * 2**12}")
    print(f"full={raw} truncated={probs}")


if __name__ == "__main__":
    check_rounds()
    check_graphs()
    check_amplitudes()
