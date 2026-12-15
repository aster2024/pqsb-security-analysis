"""Page coordinates for the source documents and the combined PDF."""

import logging
from pathlib import Path

from pypdf import PdfReader

logging.disable(logging.WARNING)
TITLE = "Quantum Search and the Security of Practical Quantum Safe Bitcoin"
A = Path("../papers")
B = Path("../quantum_search_query_memory")
docs = [
    ("S", "PQSB results and deployment recommendations", A / "pqsb_summary.pdf"),
    ("P1", "Public prefixes and outsourced signing", A / "prefix_tiers_422.pdf"),
    ("P2", "Quantum security of one-time signatures", A / "pqsb_hardening.pdf"),
    ("P3", "Deployment and Bitcoin Core tests", A / "pqsb_deployment_hardening.pdf"),
    (
        "P4",
        "Selection advantage in witness-v0 Script",
        A / "selection_advantage_bounds.pdf",
    ),
    (
        "P5",
        "Queries before and after one BIP 143 window",
        A / "qrom_forward_header.pdf",
    ),
    (
        "P6",
        "One salt for a BIP 143 signing window",
        A / "qrom_salted_forward_header.pdf",
    ),
    ("P7", "Counting passing nonces", A / "any_pass_window_bounds.pdf"),
    (
        "P8",
        "Search–Pick–Publish with quantum oracle queries",
        A / "ssp_qrom_application_note.pdf",
    ),
    (
        "P9",
        "Pre-salt coverage in the 422 signing window",
        A / "ssp_beta_422_coverage.pdf",
    ),
    ("T", "Quantum Search under Query and Memory Constraints", B / "main.pdf"),
]
starts = {"M": 1}
sizes = {"M": 6}
idx = 7
for k, title, p in docs:
    starts[k] = idx
    sizes[k] = len(PdfReader(p).pages)
    idx += sizes[k]
assert idx == 674


def page(k, n=1):
    assert 1 <= n <= sizes[k], (k, n)
    return starts[k] + n - 1
