"""Exact projection and Grover response checks (Python 3.10+)."""
from fractions import Fraction as F
from itertools import product
from math import comb


def binomial(m, p, r):
    return sum(comb(m, k)*p**k*(1-p)**(m-k) for k in range(min(r, m)+1))


def projection(m, p):
    mu = (1-p)**m
    norm = [F(0)]*(m+1)
    on_event = [F(0)]*(m+1)
    # Compute coefficients of the product of the row polynomials
    # (1-p) + z * (p - hit) at every binary mark pattern.
    for marks in product(range(2), repeat=m):
        mass = p**sum(marks)*(1-p)**(m-sum(marks))
        poly = [F(1)]
        for hit in marks:
            poly = [(1-p)*u + (p-hit)*v
                    for u, v in zip(poly+[0], [0]+poly, strict=True)]
        value = F(0)
        for r, coeff in enumerate(poly):
            value += coeff
            norm[r] += mass*value**2
            if not any(marks):
                on_event[r] += mass*value**2
    for r in range(m+1):
        w = binomial(m, p, r)
        assert norm[r] == mu*w
        assert on_event[r]/norm[r] == w
    return m+1


def grover(length):
    m = length**2
    # Use amplitudes relative to the uniform amplitude.
    marked = unmarked = F(1)
    for _ in range(length//2):
        mean = ((m-1)*unmarked-marked)/m
        marked, unmarked = 2*mean+marked, 2*mean-unmarked
        assert marked**2+(m-1)*unmarked**2 == m
    distance = ((marked-1)**2+(m-1)*(unmarked-1)**2)/m
    # cos(2 theta) = 1-2/m. Compute cos(2j theta) by recurrence.
    cosine = 1-F(2, m)
    cur, nxt = F(1), cosine
    for _ in range(length//2):
        cur, nxt = nxt, 2*cosine*nxt-cur
    assert distance == 2-2*cur and F(1, 2) <= distance <= 2
    return distance


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    cases = sum(projection(m, p) for m in range(1, 9)
                for p in (F(1, 8), F(1, 3), F(1, 2)))
    assert cases == 132
    print(f"projection cases={cases} binary patterns={3*sum(2**m for m in range(1,9))}")
    length = 16
    m, n = length**2, length**4
    cost = grover(length)
    for r in (16, 64, 256, 512):
        h = min(r, m)
        p = F(n*h//(8*m), n)
        assert F(h, 16*m) <= p <= F(h, 8*m)
        w = binomial(m, p, r)
        assert w >= F(7, 8)
        assert w*p*(m*cost)**2 >= F(7, 512)*h*m
        print(f"L={length} N={n} r={r} density={p} mass>=7/8 response checked")
