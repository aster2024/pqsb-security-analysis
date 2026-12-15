"""Resolve links in each source before combining its pages and outlines."""

import json
import logging
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject as Arr
from pypdf.generic import DecodedStreamObject as Stream
from pypdf.generic import DictionaryObject as Dict
from pypdf.generic import Fit
from pypdf.generic import FloatObject as Fl
from pypdf.generic import NameObject as Name
from pypdf.generic import NullObject as Null
from pypdf.generic import NumberObject as Num
from pypdf.generic import TextStringObject as Text

from contents import TITLE, docs, page, starts

logging.disable(logging.WARNING)
sys.setrecursionlimit(8000)
titles, links = json.loads(Path("front.json").read_text())
w = PdfWriter()
w.add_metadata(
    {
        "/Title": TITLE,
        "/Author": "aster2024",
        "/Subject": "Information disclosure, quantum query complexity and outsourced signing in Bitcoin Script",
        "/Creator": "aster2024",
        "/Producer": "PDF",
    }
)
w.page_mode = "/UseOutlines"
w.page_layout = "/OneColumn"


def dictpdf(**kw):
    return Dict({Name("/" + k): v for k, v in kw.items()})


font = None
readers = {}
traces = []
pending = []


def pt(n):
    return w.pages[n - 1].indirect_reference


def pdf_dest(pg, xyz=None):
    if xyz:
        return Arr(
            [pt(pg), Name("/XYZ")]
            + [
                Null() if isinstance(a, Null) or a is None else Fl(float(a))
                for a in xyz
            ]
        )
    return Arr([pt(pg), Name("/Fit")])


for k, title, path in [("M", TITLE, "essay.pdf")] + docs:
    f = PdfReader(path)
    readers[k] = f
    dest = f.named_destinations
    for local, orig in enumerate(f.pages, start=1):
        p = w.add_page(orig)
        if k == "M" and local == 1:
            font = next(
                z
                for z in p["/Resources"]["/Font"].values()
                if str(z.get_object().get("/BaseFont", "")).endswith("+ArialMT")
            )
            assert font
        if k == "P2" and local == 19:
            # Move the page number clear of the part title in the combined copy.
            orig_stream = p.get_contents().get_data()
            cmd = b"228.54548 -677.88793 Td[(19)]TJ"
            assert orig_stream.count(cmd) == 1
            fixed = Stream()
            fixed.set_data(orig_stream.replace(cmd, b"228.54548 -706.00000 Td[(19)]TJ"))
            p[Name("/Contents")] = w._add_object(fixed)
        actual = page(k, local)
        assert len(w.pages) == actual
        for elem in p.get("/Annots", []):
            ann = elem.get_object()
            act = ann["/A"]
            if act.get("/S") == "/GoTo":
                name = str(act["/D"])
                d = dest[name]
                idx = f.get_destination_page_number(d)
                assert idx >= 0 and d.typ == "/XYZ"
                destnum = page(k, idx + 1)
                pending.append((act, destnum, d.dest_array[2:]))
                traces.append([actual, destnum, name])
            else:
                assert act.get("/S") == "/URI" and str(act["/URI"]).startswith("https:")
        if k == "M":
            continue
        x = 402 if (k == "P2" and local == 19) else 58
        res = p["/Resources"]
        if "/Font" not in res:
            res[Name("/Font")] = Dict()
        res["/Font"][Name("/FTnav")] = font
        b = Stream()
        txt = f"Contents  /  6      |      {k}    {local}      |      PDF    {actual}"
        b.set_data(
            (
                "q BT /FTnav 7.5 Tf 0.13 0.34 0.38 rg 1 0 0 1 %d 14 Tm (%s) Tj ET Q\n"
                % (x, txt)
            ).encode("ascii")
        )
        raw = p.raw_get("/Contents")
        z = raw.get_object()
        old = list(z) if isinstance(z, Arr) else [raw]
        p[Name("/Contents")] = Arr(old + [w._add_object(b)])
        links.append([actual, [x - 2, 10, x + 50, 24], 6])
# Convert local named destinations to unambiguous page references.
for act, n, coords in pending:
    act[Name("/D")] = pdf_dest(n, coords)
# The bibliography of P1 cites the theory manuscript in entry [5].
links.append([page("P1", 99), [129, 371, 355, 384], page("T", 1)])
for n, rect, d in links:
    p = w.pages[n - 1]
    a = dictpdf(
        Type=Name("/Annot"),
        Subtype=Name("/Link"),
        Rect=Arr([Fl(v) for v in rect]),
        Border=Arr([Num(0), Num(0), Num(0)]),
    )
    if isinstance(d, int):
        a[Name("/Dest")] = pdf_dest(d)
    else:
        a[Name("/A")] = dictpdf(S=Name("/URI"), URI=Text(d))
    if "/Annots" not in p:
        p[Name("/Annots")] = Arr()
    p["/Annots"].append(w._add_object(a))


def add(s, n, parent=None, bold=False, opened=False, fit=None):
    return w.add_outline_item(
        s, n - 1, parent=parent, bold=bold, is_open=opened, fit=fit or Fit.fit()
    )


lead = add("Main text", 1, bold=True, opened=True)
for i, t in enumerate(titles):
    add(("1   " if i == 0 else "") + t, i + 1, lead)
app = add("PQSB   /   Supporting papers", 7, bold=True, opened=True)


def rec(k, seq, parent):
    f = readers[k]
    last = None
    for o in seq:
        if isinstance(o, list):
            rec(k, o, last or parent)
        else:
            n = f.get_destination_page_number(o)
            assert n >= 0
            coords = o.dest_array
            fit = (
                Fit.xyz(
                    *[None if isinstance(x, Null) else float(x) for x in coords[2:]]
                )
                if o.typ == "/XYZ"
                else Fit.fit()
            )
            last = add(str(o.title), page(k, n + 1), parent, fit=fit)


for k, title, path in docs:
    parent = add(
        k + "   " + title,
        starts[k],
        app if k != "T" else None,
        bold=(k == "T"),
        opened=k == "T",
    )
    rec(k, readers[k].outline, parent)
with open("joint.pdf", "wb") as out:
    w.write(out)
Path("traces.json").write_text(json.dumps([traces, links]))
print(
    "volume",
    len(w.pages),
    "existing internal page links",
    len(traces),
    "new",
    len(links),
    "bytes",
    Path("joint.pdf").stat().st_size,
)
