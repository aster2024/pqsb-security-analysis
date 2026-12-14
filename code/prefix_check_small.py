"""Write an input stream for ./exact small using only the listed Python script."""
import collections
import runpy
import sys
from pathlib import Path

s = runpy.run_path(str(Path(__file__).with_name('small_exhaust.py')))
for n, expected in s['EXPECTED'].items():
    freq = collections.Counter()
    tuples = set()
    for roots, tags in s['rank_product'](n):
        assert roots not in tuples
        tuples.add(roots)
        freq[tuple(sorted(roots)), tuple(sorted(tags.values()))] += 1
    got = sum(freq.values()), sum(r == 1 for r in freq.values()), sum(r*(r-1) for r in freq.values())
    assert got == expected
    print('rank_product', n, got, 'occupied', len(freq), 'max', max(freq.values()), file=sys.stderr)
    for roots, tags in s['all_groups'](n):
        vals = sorted(roots + tags)
        mask = sum(1 << vals.index(x) for x in tags)
        print(n, mask, freq[roots, tags], vals[0], *(b-a-1 for a,b in zip(vals, vals[1:])))
