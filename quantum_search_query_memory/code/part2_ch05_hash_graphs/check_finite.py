"""Exact parity checks and exhaustive small XOR comparison blocks."""
from collections import Counter
from itertools import combinations, permutations, product
from math import sqrt
import numpy as np


def tracks():
    # For p=1/3, each x and each final ordered pair has relative
    # weight 1 for odd x and 2 for even x. Integrate out unused cells.
    pairs = list(permutations(range(3), 2))
    mass, shadow = Counter(), Counter()
    for x in product(range(2), repeat=3):
        bit = sum(x) % 2
        weight = 2-bit
        for a, b, c in product(pairs, pairs, [(1, 0), (2, 0)]):
            u, v = a[x[0]], b[x[0] ^ x[1]]
            assert b[a.index(u) ^ x[1]] == v
            assert c[b.index(v) ^ x[2]] == c[bit]
            assert (c[bit] == 0) == bool(bit)
            # H' retains only the three true entries.
            free = [j for j in range(9) if j not in (0, 3+u, 6+v)]
            for fill in product(range(3), repeat=6):
                h = [0]*9
                h[0], h[3+u], h[6+v] = u, v, c[bit]
                for j, value in zip(free, fill):
                    h[j] = value
                cell = tuple(h)
                mass[cell] += weight
                shadow[cell, 3+a[1-x[0]]] += weight
                shadow[cell, 6+b[1-(x[0]^x[1])]] += weight
    assert len(mass) == 3**9 and len(set(mass.values())) == 1
    total = next(iter(mass.values()))
    assert len(shadow) == 4*len(mass) and set(shadow.values()) == {total//2}
    assert total == 2*max(shadow.values())
    print("tables, weight, max shadow weight:", len(mass), total, total//2)
    count = 0
    for length in range(1, 6):
        for mask, bit in product(range(2**length), range(2)):
            s = sum((-1)**((x & mask).bit_count()) for x in range(2**length)
                    if x.bit_count() % 2 == bit)
            target = 1 if not mask else (-1)**bit if mask == 2**length-1 else 0
            assert s == 2**(length-1)*target
            count += 1
    print("Walsh averages:", count)


def graphs(g):
    edges = list(combinations(range(g), 2))
    for bits in product(range(2), repeat=len(edges)):
        adj = np.zeros((g, g), dtype=bool)
        for e, b in zip(edges, bits):
            adj[e] = b
        if adj[:-1].any(axis=1).all():
            yield adj


def norms(M, last):
    total = instances = blocks = 0
    excess = 0.
    signs = np.array([[(-1)**((x & h).bit_count()) for x in range(M)]
                      for h in range(1, M)])
    for g in range(1, last+1):
        l = g-1
        labels = np.array(list(product(range(M), repeat=l)), dtype=int)
        eq = labels[:, None, :] == labels[None, :, :]
        for adj in graphs(g):
            total += 1
            reach = adj.copy() | np.eye(g, dtype=bool)
            for k in range(g):
                reach |= reach[:, k, None] & reach[None, k, :]
            E = np.zeros((M**l, M**l))
            for desc in reach[:l, :l]:
                E += eq[:, :, ~desc].all(axis=2) / M**int(desc.sum())
            for mask in range(1, 2**M-1):
                instances += 1
                good = np.array([bool(mask & (1 << i)) for i in range(M)])
                a = sqrt((1-good.mean())/2)
                T = (E+a*np.eye(len(E)))/(l+a)
                A = np.kron(T, np.ones((good.sum(), (~good).sum()))
                            / sqrt(good.sum()*(~good).sum()))
                bound = (1+4*l/sqrt(M))/(l+a)
                for u in range(g):
                    pa = np.flatnonzero(adj[:, u])
                    for z in product(range(M), repeat=len(pa)):
                        hit = (labels[:, pa] == z).all(axis=1)
                        for sign, bg in product(signs, [-1, 1]):
                            if u < l:
                                left = right = np.where(hit, sign[labels[:, u]], bg)
                            else:
                                left = np.where(hit[:, None], sign[good], bg).ravel()
                                right = np.where(hit[:, None], sign[~good], bg).ravel()
                            block = (left[:, None]-right[None, :])*(T if u < l else A)
                            excess = max(excess, np.linalg.norm(block, 2)-bound)
                            blocks += 1
    print("M, max g, graphs, targets with graphs, blocks, excess:",
          M, last, total, instances, blocks, excess)
    assert excess < 1e-12
    return total, instances, blocks


if __name__ == "__main__":
    tracks()
    for m, g, expected in [(2, 5, (341, 682, 22372)), (4, 3, (5, 70, 4536)),
                           (8, 2, (2, 508, 35560))]:
        result = norms(m, g)
        assert result == expected
