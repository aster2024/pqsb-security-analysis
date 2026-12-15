"""Check page links, extracted text and the appearance of the source pages."""

import json
from collections import Counter
from pathlib import Path

import pymupdf as f

from contents import docs, page

traces, links = json.loads(Path("traces.json").read_text())
want = Counter((n, t) for n, t, k in traces)
want.update((n, d) for n, box, d in links if isinstance(d, int))
got = Counter()
d = f.open("joint.pdf")
assert len(d) == 673 and d.metadata["author"] == "aster2024"
o = d.get_toc()
assert all(1 <= x[2] <= 673 for x in o)
print("bookmarks", len(o), "size", len(d), flush=True)
urls = []
for pg in d:
    for a in pg.get_links():
        if a["kind"] == f.LINK_GOTO:
            got[pg.number + 1, a["page"] + 1] += 1
        elif a["kind"] == f.LINK_URI:
            urls.append(a.get("uri"))
        else:
            print("other link", pg.number, a.get("kind"))
assert got == want, (list((want - got).items())[:5], list((got - want).items())[:5])
assert all(u and u.startswith("https://") for u in urls)
print("all destinations OK", sum(got.values()), "external links", len(urls), flush=True)
changed = []
affected = []
missers = []


def draw(pg, mask):
    pix = pg.get_pixmap(
        matrix=f.Matrix(1, 1),
        colorspace=f.csGRAY,
        clip=f.Rect(0, 0, 612, 766),
        annots=False,
    )
    # Exclude the original position of the page number on P2, page 19.
    if mask:
        pix.set_rect(f.IRect(298, 738, 314, 755), (255,))
    return pix.digest


for k, title, path in docs:
    with f.open(path) as old:
        for num, p in enumerate(old, start=1):
            merged = d[page(k, num) - 1]
            if draw(p, (k, num) == ("P2", 19)) != draw(merged, (k, num) == ("P2", 19)):
                changed.append((k, num))
            if "Contents  /  6" not in merged.get_text():
                missers.append((k, num))
            if " ".join(p.get_text().split()) not in " ".join(
                merged.get_text().split()
            ):
                affected.append((k, num))
    print(k, "rendered", len(changed), "different", flush=True)
print(
    "CHANGES",
    len(changed),
    changed[:5],
    "TEXT",
    len(affected),
    affected[:3],
    "FOOTER",
    len(missers),
    missers[:3],
)
assert not changed and not affected and not missers
