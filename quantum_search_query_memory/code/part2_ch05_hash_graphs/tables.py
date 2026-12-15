"""Print the LaTeX rows in the numerical appendix."""
import numpy as np
from math import sqrt, sin
from pathlib import Path
import runpy

_dag = runpy.run_path(str(Path(__file__).with_name("check_dag.py")))
GRAPHS = _dag["GRAPHS"]
block_norms = _dag["block_norms"]
reduced = _dag["reduced"]
test_orders = _dag["test_orders"]


def row(*cells):
    print(" & ".join(map(str, cells)), r"\\")


for graph in GRAPHS.values():
    name = ",".join("".join(map(str, p)) or "*" for p in graph)
    hits, count, err = test_orders(graph)
    row(r"\texttt{"+name+"}", *(f"{x:.8f}" for x in block_norms(graph)),
        f"{hits}/17", count, f"{err:.3e}")
print()
for g in range(1, 6):
    values = [1/(g-1+1/sqrt(2))**2]
    for q in (64, 4096, 262144):
        f = q**(-4)
        U, x, flag, n = reduced(g-1, f)
        y = np.linalg.matrix_power(U, q) @ x
        values.append((y[n:] @ y[n:]+flag)/((q+g)**2*f))
    row(g, *(f"{x:.9f}" for x in values))
print()
for g in (1, 2, 3, 8):
    values = []
    for j in (6, 10, 14):
        U, _, _, n = reduced(g-1, 2.**(-2*j))
        _, x, _, _ = reduced(g-1, 0.)
        for _ in range(g*2**j):
            x = U @ x
        values.append(np.linalg.norm(x[n:]))
    values.append(abs(sin(g/(g-1+1/sqrt(2)))))
    row(g, *(f"{x:.10f}" for x in values))
