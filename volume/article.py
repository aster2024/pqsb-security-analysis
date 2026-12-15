"""Typeset the main text and record the locations of cross-references."""

import json
from os import environ
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from contents import TITLE, docs, page, sizes

F = Path(environ.get("PQSB_FONT_DIR", "/System/Library/Fonts/Supplemental"))
for x, n in {
    "G": "Georgia",
    "GI": "Georgia Italic",
    "GB": "Georgia Bold",
    "GBI": "Georgia Bold Italic",
    "A": "Arial",
    "AB": "Arial Bold",
    "AI": "Arial Italic",
    "ABI": "Arial Bold Italic",
}.items():
    pm.registerFont(TTFont(x, str(F / (n + ".ttf"))))
pm.registerFontFamily("G", normal="G", bold="GB", italic="GI", boldItalic="GBI")
pm.registerFontFamily("A", normal="A", bold="AB", italic="AI", boldItalic="ABI")
ink = "#152F48"
textcol = "#1B2835"
muted = "#465F72"
teal = "#006C67"
line = "#BCD0D4"
rust = "#924521"
ash = "#EFF5F5"
shade = "#E2EFEB"
W, H = 612, 792
L, R = 58, 554
bw = R - L
c = canvas.Canvas("essay.pdf", pagesize=(W, H), invariant=1)
c.setAuthor("aster2024")
c.setTitle(TITLE)
links = []
titles = []


def txt(x, y, s, font="A", size=10, col=ink, align="left"):
    w = pm.stringWidth(s, font, size)
    if align == "right":
        x -= w
    if align == "center":
        x -= w / 2
    if x + w > 556:
        print("overshoot", round(x + w), s)
    c.setFont(font, size)
    c.setFillColor(HexColor(col))
    c.drawString(x, H - y, s)
    return w


def rule(y, x=L, end=R, col=line, sw=0.55):
    c.setLineWidth(sw)
    c.setStrokeColor(HexColor(col))
    c.line(x, H - y, end, H - y)


def rect(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def para(y, s, x=L, w=bw, size=11.3, lead=16.45, font="G", col=textcol, just=False):
    a = Paragraph(
        s,
        ParagraphStyle(
            "base",
            fontName=font,
            fontSize=size,
            leading=lead,
            textColor=HexColor(col),
            alignment=4 if just else 0,
            splitLongWords=False,
            spaceBefore=0,
            spaceAfter=0,
        ),
    )
    _, h = a.wrap(w, 1000)
    a.drawOn(c, x, H - y - h)
    return y + h


def target(x, t, w, h, d):
    links.append(
        [
            c.getPageNumber(),
            [round(x, 2), round(H - t - h, 2), round(x + w, 2), round(H - t, 2)],
            d,
        ]
    )


def cite(x, y, s, k, n=1, size=9.25):
    w = txt(x, y, s, "AB", size, teal)
    target(x, y - size - 2, w, 15, page(k, n))
    return x + w


def refs(y, items, x=L):
    for k, n, s in items:
        x = cite(x, y, s, k, n) + 18
    return y + 5


def header(title, subtitle):
    i = c.getPageNumber()
    titles.append(title)
    txt(L, 36, "QUANTUM SEARCH   /   BITCOIN SCRIPT", "AB", 8.5, teal)
    txt(R, 36, subtitle.upper(), "AB", 8.5, muted, "right")
    rule(47, col=ink, sw=1)
    rule(741)
    txt(L, 760, "aster2024    /    December 2026", "A", 9, muted)
    if i < 6:
        cite(263, 760, "Contents  /  6", "M", 6, 9.1)
    else:
        cite(262, 760, "Opening  /  1", "M", 1, 9.1)
    txt(R, 760, str(i), "GB", 10, ink, "right")
    if i > 1:
        txt(L, 89, title, "G", 23.5, ink)
    return 108


def section(y, s):
    txt(L, y + 14, s, "GB", 13.6, ink)
    return y + 23


def small(y, s):
    txt(L, y, s, "AB", 9.2, teal)


def finish(y):
    print("page", c.getPageNumber(), "bottom", round(y, 1), "space", round(741 - y, 1))
    c.showPage()


def cell(x, y, t, w, **kw):
    return para(y, t, x=x, w=w, size=10.3, lead=14.2, font="A", **kw)


def table(y, widths, head, rows, heights):
    assert sum(widths) == bw
    xs = [L + sum(widths[:i]) for i in range(len(widths))]
    rule(y, col=ink, sw=0.9)
    for x, t in zip(xs, head):
        txt(x + 6, y + 16, t, "AB", 9.5, ink)
    y += 24
    rule(y, col=ink, sw=0.65)
    for i, (row, h) in enumerate(zip(rows, heights)):
        if i % 2 == 0:
            rect(L, y, bw, h, ash)
        for x, w, t in zip(xs, widths, row):
            z = cell(x + 6, y + 7, t, w - 12, col=ink if x == L else textcol)
            if z > y + h - 1:
                print("crowding", round(z - y), h, t)
        y += h
        rule(y)
    rule(y, col=ink, sw=0.8)
    return y


header("Quantum search and the security of PQSB", "Security and disclosure")
txt(L, 98, "Quantum Search and the Security of", "G", 27.4)
txt(L, 133, "Practical Quantum Safe Bitcoin", "G", 27.4)
txt(L, 165, "aster2024", "AB", 12.2, teal)
txt(R, 165, "December 2026", "A", 10.6, muted, "right")
rule(181)
small(205, "ABSTRACT")
y = para(
    216,
    "When a hardware wallet delegates a search, the timing of disclosure determines what the searcher can prepare before the wallet approves a payment. We study this question for Practical Quantum Safe Bitcoin (PQSB). In a model with one independent disclosure and a single record to verify, a classical list preserves a constant fraction of the success attainable with quantum memory. The PQSB verifier combines several values that share a common function. We identify the extra estimates needed in that setting and compare two signing policies at the same search budget. In the level-80 example, the first policy permits a win probability above the specified limit. The second keeps it below that limit. Both give the same lower bound on the chance of completing an honest signing window.",
    size=11.55,
    lead=16.75,
)
rule(y + 14)
y = section(y + 30, "1   When does the searcher learn the task?")
y = para(
    y,
    "Practical Quantum Safe Bitcoin uses existing Bitcoin Script to implement one-time signatures. Signing involves a search over candidates. A hardware wallet can keep a signing secret on the device while a faster computer tests candidates. Suppose the computer eventually receives the same number of bits about the signing data under two policies. Under one it receives them at setup. Under the other it receives them once the wallet has committed to a particular payment and a fresh random value, called a salt. Do the two policies offer the same guarantee?",
)
y = para(
    y + 9,
    "The answer depends on what a useful computation looks like before disclosure. A record saved today might settle tomorrow’s question by itself. It might instead be useful only in combination with other records. This distinction determines which quantum search results apply to the wallet.",
)
y = para(
    y + 9,
    "We first isolate the one-record case. We then follow the change in the proof when the verifier checks several related values. Finally we compare the security guarantee with the probability that an honest signer completes the task.",
)
y = refs(
    y + 23,
    [
        ("M", 2, "Search model   2"),
        ("M", 3, "Transfer to PQSB   3"),
        ("M", 4, "Numerical comparison   4"),
        ("M", 5, "Scope   5"),
    ],
)
finish(y)

y = header("2   What information survives disclosure?", "Search model")
y = para(
    y,
    "Let <i>H</i> be a table of independent uniform values. A searcher makes <i>P</i> queries before learning which answers count. A public announcement, independent of the table and preprocessing, specifies a relation <i>R</i> between addresses and values. The searcher then has <i>T</i> more queries to return an address <i>x</i>. Verification reads one entry and accepts if the pair (<i>x</i>, <i>H</i>(<i>x</i>)) belongs to <i>R</i>.",
)
y += 22
small(
    y, "FIGURE 1     A single announcement independent of the table and preprocessing"
)
y += 22
for x, w, lab, desc in [
    (L, 153, "Before disclosure", "Query the table and retain a state or a list."),
    (L + 173, 142, "Disclosure", "Learn the relation that defines a valid answer."),
    (
        L + 335,
        161,
        "After disclosure",
        "Use the remaining queries and submit one address.",
    ),
]:
    rule(y, x, x + w, teal, 1.4)
    txt(x, y + 19, lab, "AB", 10.8, ink)
    cell(x, y + 27, desc, w - 5, col=muted)
for xx in [L + 162, L + 325]:
    c.setStrokeColor(HexColor(teal))
    c.setLineWidth(1.1)
    c.line(xx - 3, H - y - 30, xx + 1, H - y - 34)
    c.line(xx + 1, H - y - 34, xx - 3, H - y - 38)
y += 69
y = para(
    y + 3,
    "For example, suppose the announcement specifies a set of eligible addresses and a prefix that their values must match. A stored pair can be tested against both requirements as soon as the announcement arrives. The question is how much more an unmeasured quantum state could tell us.",
)
y = section(y + 12, "A list that works for every later question")
y = para(
    y,
    "For any preprocessing algorithm, Corollary 2.3 constructs a generator that spends at most the same <i>P</i> queries and retains at most <i>P</i> genuine address–value pairs. A decoder can use this list and the same online budget to attain a constant fraction of the success attainable from the original quantum state.",
)
y = para(
    y + 8,
    "The order of the choices matters. We can fix the list generator before choosing the relation, its distribution, or the online budget. Success is averaged over the table and the algorithms’ randomness. The generator itself may use quantum queries. The comparison concerns what survives between the two phases.",
)
y = refs(
    y + 18,
    [
        ("T", 27, "Theory, Corollary 2.3   /   p. 27"),
        ("T", 24, "Definitions and assumptions   /   p. 24"),
    ],
)
y = section(y + 12, "A change in timing can change the answer")
y = para(
    y,
    "Now let a public signal narrow the task before each query. In a family with <i>r</i> rounds and one query per round, quantum memory keeps success bounded away from zero. The best classical transcript succeeds with probability of order 1/<i>r</i>. This gives a linear separation in the number of rounds. The single-announcement result therefore cannot settle a protocol that reveals information in stages.",
)
y = refs(
    y + 18,
    [
        ("T", 77, "Theory, Corollary 3.11   /   p. 77"),
        ("T", 95, "Table-dependent disclosure   /   p. 95"),
    ],
)
finish(y)

y = header("3   From one record to a signing window", "Transfer to PQSB")
y = para(
    y,
    "In PQSB, a signer tests candidates from a finite window. A single candidate must satisfy several linked conditions. In the 422 layout studied here, the relevant test uses nine words, and different rows consult the same outer permutation. Replacing each row by a fresh independent table would change the experiment.",
)
y = section(y + 15, "How many distinct answers can preprocessing supply?")
y = para(
    y,
    "For a public target in the independent-row model, Chapters 9 and 10 of the theory manuscript count how many distinct qualifying rows a searcher can collect. Write <i>p</i> for the probability that a row qualifies and <i>N</i> for the number of rows. For a fixed acyclic graph with a single output and independent uniform XOR tables at each vertex and row, the optimal expected list size is",
)
y += 26
txt((L + R) / 2, y + 1, "(C + o(1)) P √p", "GI", 18, ink, "center")
y = para(
    y + 17,
    "as <i>p</i> tends to zero, <i>P</i>√<i>p</i> grows without bound and <i>P</i>√<i>p</i> is negligible relative to <i>Np</i>. The coefficient <i>C</i> depends on the graph and target. An expected number of distinct hits answers a different question from the probability of winning with one submitted candidate.",
)
y = refs(
    y + 18,
    [
        ("T", 351, "Theory, §9.5   /   p. 351"),
        ("T", 360, "General target sets   /   p. 360"),
    ],
)
y = section(y + 12, "Which parts of the argument transfer?")
y = table(
    y + 3,
    [129, 170, 197],
    ["Question", "General model", "PQSB calculation"],
    [
        (
            "<b>What is retained?</b>",
            "A list of genuine records, or a quantum state.",
            "The analysis tracks records that can enter the joint test.",
        ),
        (
            "<b>What is shared?</b>",
            "Independent row functions feed a single output.",
            "Nine words enter the test. Rows share the outer permutation.",
        ),
        (
            "<b>What is proved?</b>",
            "An asymptotic coefficient for the expected list size.",
            "Finite probability bounds for a specified signing experiment.",
        ),
    ],
    [44, 44, 44],
)
y = para(
    y + 13,
    "The application adapts the record representation from Chapter 2 and the list analysis from Chapter&#160;9. Its upper bound tracks subsets of the nine addresses separately. These finite estimates are the step that connects the abstract model to the numbers on the next page.",
)
y = refs(
    y + 18,
    [
        ("P1", 23, "Prefix study   /   p. 23"),
        ("P1", 27, "Comparison of models   /   pp. 27–28"),
        ("P1", 79, "Finite estimates   /   p. 79"),
    ],
)
finish(y)

y = header("4   Security and signing completion", "Quantitative comparison")
y = para(
    y,
    "Consider the level-80 example in the 422 layout. Fix a budget of 2<super>48</super> pre-salt queries, at most 2<super>20</super> online queries and one disclosure. The model charges one query per whole-string SHA-256 evaluation. A win requires a fresh submission that the verifier accepts. Honest completion means finding a valid candidate for the approved payment. The target for the searcher’s win probability is 2<super>−21</super>, approximately 4.77 × 10<super>−7</super>.",
)
y += 23
small(y, "TABLE 1     Two disclosure policies and two window lengths")
y = table(
    y + 11,
    [143, 61, 142, 150],
    ["Policy", "Window", "Win probability", "Honest completion¹"],
    [
        (
            "<b>Early disclosure</b><br/>First passing slot",
            "2<super>28</super>",
            "At least 5.74 × 10<super>−7</super>",
            "66.96%  /  76.47%",
        ),
        (
            "<b>Delayed disclosure</b><br/>Any passing slot",
            "2<super>28</super>",
            "At most 4.11 × 10<super>−9</super>",
            "66.96%  /  76.47%",
        ),
        (
            "<b>Delayed disclosure</b><br/>Any passing slot",
            "2<super>30</super>",
            "At most 1.65 × 10<super>−8</super>",
            "98.80%  /  99.69%",
        ),
    ],
    [45, 45, 45],
)
y = para(
    y + 9,
    "¹ Certified floor / sample estimate for one honest signing window. Probability bounds are rounded outward. The first row reports a lower bound. The other rows report upper bounds.",
    size=9.5,
    lead=13.5,
    font="A",
    col=muted,
)
y = section(y + 13, "Why the completion rate cannot decide the policy")
y = para(
    y,
    "Both policies eventually disclose 52 prefix bits per scalar. The first keeps the prefix public and requires the earliest passing slot. The second withholds the prefix until the device has committed to a payment and a one-time salt. It allows any passing slot and excludes a fresh-salt retry after a private test rejects the candidate.",
)
y = para(
    y + 8,
    "In the first row the lower bound alone exceeds the target. In the second row even the upper bound lies below it. These are two different policies with different selection rules. Their comparison establishes the guarantee for each policy, without attributing the entire difference to timing alone.",
)
y = para(
    y + 8,
    "Holding the delayed policy fixed and increasing the window fourfold raises the completion floor from 66.96% to 98.80%. The upper bound on the win probability increases but remains below target. This gain concerns the signing window. Transaction confirmation time depends on separate network and fee conditions.",
)
y = refs(
    y + 18,
    [
        ("S", 5, "Summary, Table 2   /   p. 5"),
        ("P1", 26, "Lower bound   /   p. 26"),
        ("P1", 53, "Theorem 19N   /   pp. 53–54"),
    ],
)
finish(y)

y = header("5   What the comparison establishes", "Scope and conclusions")
y = para(
    y,
    "For the two policies in Table 1, a wallet designer who looked only at the chance of completing a window would see a tie at the smaller window size. The security calculation distinguishes the policies. This distinction matters for a small device that can afford to verify only the returned candidate.",
)
y = section(y + 15, "Memory constraints change the resource question")
y = para(
    y,
    "A query bound counts access to an idealized function. A physical device must also retain information throughout the calculation. The theory studies two ways of charging for memory. Peak space measures the largest working state at any time. Cumulative memory adds the working space used over successive steps. A procedure may keep the same peak footprint yet use more cumulative memory by running longer.",
)
y = para(
    y + 8,
    "The hash-graph and collision results address specific input distributions and query models. A general bound for the PQSB pre-salt experiment against arbitrary algorithms with few qubits remains open. Estimating the cost of a particular computation leaves open whether another method could use less memory.",
)
y = refs(
    y + 18,
    [
        ("T", 151, "Cumulative memory   /   p. 151"),
        ("T", 178, "Peak space   /   p. 178"),
        ("P1", 68, "Open questions   /   p. 68"),
    ],
)
y = section(y + 13, "Where implementation evidence begins")
y = para(
    y,
    "The deployment study reports three transactions accepted and mined on a Bitcoin Core 28.1 regtest node. These tests check the script layout and transaction handling for those examples. The Lean proofs cover selected stack operations and dataflow properties. A full correspondence between execution in Bitcoin Core and the mathematical model remains open.",
)
y = para(
    y + 8,
    "A second payment from the same vault also changes the security experiment. The application papers treat reuse separately. Neither a successful test transaction nor a high single-window completion rate supplies a guarantee for a second spend.",
)
y = refs(
    y + 18,
    [
        ("P3", 8, "Regtest   /   p. 8"),
        ("P4", 1, "Stack model   /   p. 1"),
        ("S", 2, "Reuse   /   p. 2"),
        ("S", 7, "Open questions   /   p. 7"),
    ],
)
y = section(y + 15, "Conclusion")
y = para(
    y,
    "The route from a search theorem to a wallet decision has two steps. First identify which information can survive a disclosure. Then prove a finite bound for the verifier that will actually check the answer. In the example here, the second step changes the choice of signing policy even when the completion figures agree.",
)
finish(y)

y = header("Contents and source references", "Reading guide")
y = para(
    y,
    "The sections above form the main text. The supporting studies retain their own notation and printed page numbers. Select a title to open it. The right column gives the page range in this file. A link in the lower margin returns to this page.",
    size=10.9,
    lead=15.55,
)


def group(y, s, label):
    rule(y, col=ink, sw=0.8)
    txt(L, y + 16, s, "AB", 9, muted)
    txt(R, y + 16, label, "AB", 9, muted, "right")
    return y + 23


def jump(y, tag, t, k, n, m, light=False):
    txt(L, y + 13, tag, "AB", 9.1, muted)
    txt(L + 40, y + 13, t, "A" if light else "AB", 10.45, teal)
    b = page(k, n)
    e = page(k, m)
    txt(R, y + 13, str(b) + "–" + str(e), "A", 10.3, muted, "right")
    target(L, y, bw, 18, b)
    return y + 19.4


y = group(y + 16, "MAIN TEXT AND APPLICATION STUDIES", "PDF PAGES")
y = jump(y, "", "Quantum search and the security of PQSB", "M", 1, 5)
for k, title, path in docs[:-1]:
    y = jump(y, k, title, k, 1, sizes[k], k not in ("S", "P1"))
y = group(
    y + 11,
    "THEORY     /     QUANTUM SEARCH UNDER QUERY AND MEMORY CONSTRAINTS",
    "PDF PAGES",
)
for tag, n, m, t in [
    ("T", "1", "23", "Abstract, contents and introduction"),
    ("I", 24, 119, "Precomputation and disclosure   ·   Chapters 2–4"),
    ("II", 120, 177, "Iterated hashing and cumulative memory   ·   Chapters 5–6"),
    ("III", 178, 342, "Time and space for collision problems   ·   Chapters 7–8"),
    ("IV", 343, 400, "Enumeration and amortized queries   ·   Chapters 9–11"),
    ("", 401, 409, "Open problems and references"),
]:
    y = jump(y, tag, t, "T", int(n), int(m), True)
y += 15
rule(y)
y = para(
    y + 12,
    "<b>Sources.</b> S and P1–P9 are the ten documents in <i>Quantum Security, Deployment Hardening, and Script Limits for PQSB</i> (aster2024, v1.0.0). T is the separate December 2026 manuscript by the same author. The DOI below identifies the application collection alone.",
    size=9.85,
    lead=14.1,
    font="A",
    col=muted,
)
y += 17
dw = txt(
    L,
    y,
    "PQSB application collection   /   doi.org/10.5281/zenodo.25234454",
    "AB",
    9.55,
    teal,
)
target(L, y - 12, dw, 16, "https://doi.org/10.5281/zenodo.25234454")
y = para(
    y + 15,
    "<b>Acknowledgments.</b> The author used AI tools to develop the proofs and prepare this paper.",
    size=9.85,
    lead=14.1,
    font="A",
    col=muted,
)
finish(y)
c.save()
Path("front.json").write_text(json.dumps([titles, links], ensure_ascii=False))
