"""Deterministic 34-shard schedule for the 136 bounded masks."""
from pathlib import Path
import csv
import runpy

HERE = Path(__file__).resolve().parent
CODE = HERE.parent

check = runpy.run_path(str(CODE / "count_cert.py"))["check"]
old = {}
for i in range(3):
    old.update(check((CODE / "logs" / f"count_part{i}.log").read_text())[2])

b = {
    int(r["mask"]): r
    for r in csv.DictReader((HERE / "base.tsv").open(), delimiter="\t")
    if r["status"] == "bounded"
}
order = sorted(b, key=lambda m: (old[m].tests, m))
assert len(order) == 136

if __name__ == "__main__":
    chunks = []
    for m in order:
        w = old[m].tests
        if not chunks or chunks[-1][0] + w > 640_000_000:
            chunks.append([0, []])
        chunks[-1][0] += w
        chunks[-1][1].append(m)
    for i, (tests, ms) in enumerate(chunks):
        print(i, tests, sum(old[m].kept for m in ms), *ms)
    assert max(row[0] for row in chunks) < 880_000_000
