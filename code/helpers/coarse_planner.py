"""Pure coarse-prefix planner definitions for any_pass_window_bounds.py."""
from bisect import bisect_left, bisect_right

def is_zero_key_edge_bucket(z0, z1, c_j, shift_bits, e):
    """Exact necessary & sufficient test for whether any s_j in [c_j<<P, (c_j<<P)+2^P-1] makes a==0 or b==0.

    Since s_j <= (q-1)/2 and (c_j<<P) + (2^P - 1) < q, canonical representatives
    (2*e*z1 mod q) and (-2*e*z0 mod q) lie in [s_hat, s_hat + Delta_P] iff their >> P equals c_j.
    """
    return ((((2 * e * z1) % Q) >> shift_bits) == c_j) or ((((-2 * e * z0) % Q) >> shift_bits) == c_j)


def coarse_sign_ok(z0, z1, c_j, shift_bits, D, e):
    """Exact conservative single-scalar predicate pass_c for (z0, z1), coarse prefix c_j, limit D, sign e."""
    if e not in (1, -1):
        raise ValueError(f'sign e must be 1 or -1 (got {e!r})')
    if is_zero_key_edge_bucket(z0, z1, c_j, shift_bits, e):
        return False
    a_D, L_D = pr.bounds(D)
    delta = (1 << shift_bits) - 1
    if L_D - a_D - delta < 0:
        return False
    d = ((z0 - z1) * pr.KINV) % Q
    t0 = (d + e * (c_j << shift_bits)) % Q
    if e == 1:
        return (a_D <= t0 <= L_D - delta) or (Q - L_D <= t0 <= Q - a_D - delta)
    return (a_D + delta <= t0 <= L_D) or (Q - L_D + delta <= t0 <= Q - a_D)


def assign_tags(n, sched, sizes, cutoff, cand):
    """Deterministic tag-lock assignment identical to TagLock.assign (original position order 0..h-1)."""
    h = len(cand)
    out = []

    def go(i):
        if i == h:
            entries = tuple(j for j, _ in out)
            got = p2wsh_tags.solve_tags(n, sched, sizes, entries)
            if not got:
                return False
            tags, _ = got
            left = p2wsh_tags.arrangements(n, sched, sizes, list(entries), list(tags.values()), cutoff)
            return 1 <= left <= cutoff
        for j, e in cand[i]:
            if all(j != x for x, _ in out):
                out.append((j, e))
                if go(i + 1):
                    return True
                out.pop()
        return False

    return list(out) if go(0) else None


class CoarseIndex:
    """Public coarse-prefix evaluator and fast modular-range query index (ZERO secret scalars)."""

    def __init__(self, prefixes, shift_bits, limits, sched, sizes, cutoff, script_bytes):
        p2wsh_tags.check_schedule(sched, sizes)
        _, _, h = p2wsh_tags.events(sched, sizes)
        if len(limits) != h:
            raise ValueError(f'schedule has {h} positions, got {len(limits)} limits')
        if not _is_strict_int(cutoff) or cutoff < 1:
            raise ValueError('cutoff must be a positive integer')
        if not prefixes:
            raise ValueError('prefixes must be non-empty')
        self.prefixes = list(prefixes)
        self.n = len(self.prefixes)
        self.shift_bits = int(shift_bits)
        self.delta = (1 << self.shift_bits) - 1
        self.limits = tuple(int(D) for D in limits)
        self.h = h
        self.sched = sched
        self.sizes = sizes
        self.cutoff = cutoff
        self.script = bytes(script_bytes)
        self.codes = [0] + separators_after(self.script)
        if len(self.codes) != self.h + 1:
            raise ValueError(f'script has {len(self.codes) - 1} OP_CODESEPARATORs, expected {self.h}')
        self._order = sorted(range(self.h), key=lambda i: self.limits[i])

        # Exact sorted modular tables for e=+1 and e=-1 (k = (e * s_hat) mod Q)
        pos_pairs = sorted((((c_j << self.shift_bits) % Q), j) for j, c_j in enumerate(self.prefixes))
        neg_pairs = sorted(((-(c_j << self.shift_bits) % Q), j) for j, c_j in enumerate(self.prefixes))
        self._pos_k = [k for k, _ in pos_pairs]
        self._pos_j = [j for _, j in pos_pairs]
        self._neg_k = [k for k, _ in neg_pairs]
        self._neg_j = [j for _, j in neg_pairs]

    @staticmethod
    def _range_lookup(keys, vals, lo, hi):
        """Return all vals[idx] with lo <= keys[idx] <= hi (handles modular wrap-around)."""
        if lo <= hi:
            a = bisect_left(keys, lo)
            b = bisect_right(keys, hi)
            return vals[a:b]
        # Wrap-around: [lo, Q-1] U [0, hi]
        a1 = bisect_left(keys, lo)
        b2 = bisect_right(keys, hi)
        return vals[a1:] + vals[:b2]

    def coarse_matches(self, z0, z1, D):
        """Exact modular-range binary search for all (j, e) passing coarse_sign_ok(z0, z1, c_j, P, D, e).

        Returns candidates in canonical order (j ascending, e=+1 before e=-1).
        """
        a_D, L_D = pr.bounds(D)
        delta = self.delta
        if L_D - a_D - delta < 0:
            return []
        d = ((z0 - z1) * pr.KINV) % Q
        hits = []

        # e = +1: t0 in [a_D, L_D - delta] U [Q - L_D, Q - a_D - delta]
        for u, v in ((a_D, L_D - delta), (Q - L_D, Q - a_D - delta)):
            if u <= v:
                lo = (u - d) % Q
                hi = (v - d) % Q
                for j in self._range_lookup(self._pos_k, self._pos_j, lo, hi):
                    if not is_zero_key_edge_bucket(z0, z1, self.prefixes[j], self.shift_bits, 1):
                        hits.append((j, 1))

        # e = -1: t0 in [a_D + delta, L_D] U [Q - L_D + delta, Q - a_D]
        for u, v in ((a_D + delta, L_D), (Q - L_D + delta, Q - a_D)):
            if u <= v:
                lo = (u - d) % Q
                hi = (v - d) % Q
                for j in self._range_lookup(self._neg_k, self._neg_j, lo, hi):
                    if not is_zero_key_edge_bucket(z0, z1, self.prefixes[j], self.shift_bits, -1):
                        hits.append((j, -1))

        hits.sort(key=lambda item: (item[0], -item[1]))
        # Deduplicate while preserving canonical order (e.g. if both intervals touched same j, impossible for disjoint I+/I-)
        if len(hits) > 1:
            dedup = [hits[0]]
            for item in hits[1:]:
                if item != dedup[-1]:
                    dedup.append(item)
            hits = dedup
        return hits

    def coarse_matches_bruteforce(self, z0, z1, D):
        """Reference O(N) full scan for differential testing against coarse_matches()."""
        out = []
        for j, c_j in enumerate(self.prefixes):
            for e in (1, -1):
                if coarse_sign_ok(z0, z1, c_j, self.shift_bits, D, e):
                    out.append((j, e))
        return out

    def coarse_near_keys(self):
        """Exact fast first-position pre-filter (0% false negatives relative to coarse_try_tx).

        Uses x = (z1 - z0) mod Q matching p2wsh.py:134. Because r_j = 0 is in [0, Delta_P],
        every coarse_sign_ok hit satisfies |t0|_Q <= L_{D_first}, so 2*(z1 - z0) lies within
        L_{D_first} of k = (e * s_hat) mod Q.
        """
        first = self._order[0]
        all_keys = sorted(self._pos_k + self._neg_k)
        n_bytes, near_prefixes = pr.near_keys(all_keys, pr.bounds(self.limits[first])[1], z0=0)
        shift = 256 - 8 * n_bytes
        return first, n_bytes, shift, near_prefixes

    def coarse_try_tx(self, tx, amount):
        """Canonical conservative planner pass_c(c, Z) + plan(c, Z) using ONLY public coarse prefixes."""
        dig = {}

        def D_of(i):
            if i not in dig:
                dig[i] = tx.bip143_digest(0, self.script[self.codes[i]:], amount)
            return dig[i]

        cand = [None] * self.h
        for i in self._order:
            cand[i] = self.coarse_matches(D_of(i + 1), D_of(i), self.limits[i])
            if not cand[i]:
                return None
        return assign_tags(self.n, self.sched, self.sizes, self.cutoff, cand)


