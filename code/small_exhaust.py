"""Exhaust the unordered groups with the listed Python reference at small N."""
import argparse
import ast
import collections
import itertools
import math
import multiprocessing
from pathlib import Path
import time

REFERENCE = Path(__file__).resolve().parent / 'helpers' / 'p2wsh_tags.py'
SCHEDULE = 'AllBlCllllf'
JOINS = '422'
EXPECTED = {11: (2916, 1, 470384),
            12: (35640, 25, 4683910),
            13: (244530, 237, 30140838)}


def reference(path):
    # Only the combinatorial functions and the two methods are used. Keep their
    # bodies unchanged, without importing the surrounding package.
    module = ast.parse(path.read_text(), filename=str(path))
    names = {'events', 'join', 'run', '_prep', 'solve_tags', 'arrangements'}
    nodes = []
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'GROUPS' for t in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == 'TagLock':
            node.bases = []
            node.body = [m for m in node.body
                         if isinstance(m, ast.FunctionDef) and m.name in ('plan', 'assign')]
            nodes.append(node)
    namespace = {}
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def rank_product(n):
    # Take three independent groups of lookup ranks and derive the tag ranks.
    a, b, c = [], [], []
    for p, q, u in itertools.product(range(n-1), range(n-2), range(n-9)):
        t = p - q + u - 2
        if 0 <= t < n:
            a.append((t, p, q, u))
    for p, q in itertools.product(range(n-4), range(n-8)):
        t = abs(q-p-1)-3
        if 0 <= t < n-3:
            b.append((t, p, q))
    for p, q in itertools.product(range(n-6), range(n-7)):
        t = abs(q-p-1)-4
        if 0 <= t < n-5:
            c.append((t, p, q))
    for (s, i, j, k), (t, l, m), (u, p, q), h in itertools.product(a, b, c, range(n-10)):
        pool = list(range(n))
        events = [pool.pop(r) for r in (s, i, j, t, l, u, p, q, m, k, h)]
        yield tuple(events[x] for x in (1, 2, 4, 6, 7, 8, 9, 10)), {
            0: events[0], 1: events[3], 2: events[5]}


def all_groups(n):
    for subset in itertools.combinations(range(n), 11):
        for tags in itertools.combinations(subset, 3):
            yield tuple(i for i in subset if i not in tags), tags


def evaluate(job):
    n, roots, tags, witness, check_cap = job
    # Exhaust all accepted orders, including all groups with zero arrangements.
    r = ref['arrangements'](n, SCHEDULE, JOINS, roots, tags, math.factorial(8)*6)
    if check_cap:
        assert ref['arrangements'](n, SCHEDULE, JOINS, roots, tags, 1) == min(r, 2)
    if witness is not None:
        order, expected_tags = witness
        lock = ref['TagLock']()
        lock.n, lock.sched, lock.sizes, lock.cutoff, lock.h = n, SCHEDULE, JOINS, 1, 8
        found, w, nr = lock.plan(order)
        assert found == expected_tags and nr == min(r, 2)
        assert ref['run'](n, SCHEDULE, JOINS, order, found) == (w, True)
        candidates = [[(v, idx)] for idx, v in enumerate(order)]
        assert bool(lock.assign(candidates)) == (r == 1)
    else:
        assert r == 0
    return r


def check(n, workers, cap):
    begin = time.monotonic()
    groups = collections.Counter()
    witnesses = {}
    tuples = set()
    for order, tags in rank_product(n):
        assert order not in tuples
        tuples.add(order)
        key = tuple(sorted(order)), tuple(sorted(tags.values()))
        groups[key] += 1
        witnesses.setdefault(key, (order, tags))
    if n == 11:
        singletons = [witnesses[key] for key, count in groups.items() if count == 1]
        assert singletons == [((10, 0, 9, 7, 1, 3, 6, 4), {0: 8, 1: 5, 2: 2})]
        print('N=11 unique order and tags:', singletons[0], flush=True)
    positions = list(all_groups(n))
    assert len(positions) == math.comb(n, 11)*165
    jobs = [(n, x, y, witnesses.get((x, y)), cap) for x, y in positions]
    if workers > 1:
        with multiprocessing.get_context('fork').Pool(workers) as pool:
            results = pool.map(evaluate, jobs, chunksize=4)
    else:
        results = list(map(evaluate, jobs))
    assert results == [groups[p] for p in positions]
    summary = sum(results), results.count(1), sum(r*(r-1) for r in results)
    assert summary == EXPECTED[n] and len(tuples) == summary[0]
    print(f'PASS N={n} sets={len(positions)} occupied={len(groups)} '
          f'V={summary[0]} unique={summary[1]} ordered_pairs={summary[2]} '
          f'max_mult={max(results)} sec={time.monotonic()-begin:.3f}', flush=True)


def direct_prefix(prefix):
    lock = ref['TagLock']()
    lock.n, lock.sched, lock.sizes, lock.cutoff, lock.h = 11, SCHEDULE, JOINS, 1, 8
    left = [j for j in range(11) if j not in prefix]
    no, yes, many = 0, 0, 0
    for tail in itertools.permutations(left, 6):
        entry = prefix + tail
        plan = lock.plan(entry)
        if plan is None:
            no += 1
        elif plan[2] == 1:
            assert entry == (10, 0, 9, 7, 1, 3, 6, 4)
            assert plan[0] == {0: 8, 1: 5, 2: 2}
            yes += 1
        else:
            assert plan[2] == 2
            many += 1
    return no, yes, many


def direct_11(workers):
    begin = time.monotonic()
    prefixes = list(itertools.permutations(range(11), 2))
    if workers == 1:
        counts = list(map(direct_prefix, prefixes))
    else:
        with multiprocessing.get_context('fork').Pool(workers) as pool:
            counts = pool.map(direct_prefix, prefixes, chunksize=1)
    no, yes, many = (sum(v) for v in zip(*counts))
    assert no + yes + many == math.perm(11, 8)
    assert (yes + many, yes) == (2916, 1)
    print(f'PASS direct N=11 tuples={no+yes+many} no_tags={no} unique={yes} '
          f'nonunique={many} sec={time.monotonic()-begin:.3f}', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Do not disable assertions')
    ap = argparse.ArgumentParser()
    ap.add_argument('sizes', nargs='*', type=int, default=[11, 12, 13])
    ap.add_argument('--workers', type=int, default=4, choices=range(1, 5))
    ap.add_argument('--cap', action='store_true')
    ap.add_argument('--tuples', action='store_true', help='also run plan on every ordered 8-tuple at N=11')
    ap.add_argument('--ref', type=Path, default=REFERENCE)
    args = ap.parse_args()
    ref = reference(args.ref)
    for size in args.sizes:
        if size not in EXPECTED:
            raise SystemExit('Use N=11, 12, or 13')
        check(size, args.workers, args.cap)
    if args.tuples:
        direct_11(args.workers)
