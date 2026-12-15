"""Read the JSON lines from all groups of trees.py and print the summary."""
import json
import math
import sys
from collections import defaultdict


def summarize(records):
    names = [
        ("cal", "Calibration", 6),
        ("bin", "Binary pairs of tasks", 351),
        ("tree", "Binary trees", 50),
        ("many", "Cyclic address pairs", 8),
        ("four", "Four-letter trees", 32),
        ("split", "Disjoint groups", 12),
        ("stress", "Disclosure times", 6),
    ]
    groups = defaultdict(list)
    for row in records:
        g = row['group']
        groups['four' if g.startswith('four') else g].append(row)
    assert set(groups) == {n for n, _, _ in names} | {'refine'}
    initial = []
    for name, label, count in names:
        rows = groups[name]
        assert len(rows) == len({r['case'][0] for r in rows}) == count
        initial.extend(rows)
        lo, hi = (max(r['ratio'][i] for r in rows) for i in (0,1))
        left = math.floor(lo*1e5)/1e5
        right = math.ceil(hi*1e5)/1e5
        if hi == right:
            right += 1e-5
        print(f"{label} & {count} & {left:.5f} & {right:.5f} " + r"\\")
    refined = groups['refine']
    assert len(refined) == 3 and {r['case'][0] for r in refined} == {'f15','f17','f29'}
    print("Initial solves",len(initial),"refinements",len(refined))
    print("Largest check residual",max(r['check_error'] for r in initial+refined))
    for tag in ('Q','Vcoh','V'):
        print("Largest initial gap",tag,max(r[tag]['hi']-r[tag]['lo'] for r in initial))
    for name, rows in sorted(groups.items()):
        limit = {'stress':750, 'refine':12000}.get(name,800)
        tol = {'cal':1.e-8, 'split':2.e-6, 'refine':1.e-7}.get(name,2.e-5)
        for tag in ('Q','Vcoh','V'):
            stats = [r[tag] for r in rows]
            assert all(0 < s['it'] <= limit for s in stats)
            unresolved = [s for s in stats if s['hi'] - s['lo'] >= tol]
            assert all(s['it'] == limit for s in unresolved)
            if unresolved:
                print(name, tag, "at iteration limit above tolerance",
                      len(unresolved), "of", len(rows))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    summarize(map(json.loads,sys.stdin))
