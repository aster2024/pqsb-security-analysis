"""Integer transport and spectral tests on weight slices."""
from fractions import Fraction
import itertools
import math

import numpy as np


def pulse(n, t, depth, r=10):
    # Double coordinates and round widths up for this integer test.
    s2 = [(4 * (t-j) * (n-t-j), (n-2*j)**2) for j in range(depth)]
    widths = [math.ceil(1.12 * math.sqrt(v/u)) for u, v in s2]
    half = 4*r*r*max(widths)
    total = 2*half**r

    def cumulative(u):
        if u <= 0:
            return 0
        if u <= half:
            return u**r
        if u < 2*half:
            return total-(2*half-u)**r
        return total

    cuts = [2*sum(widths[:j])+d for j, d in enumerate(widths)]
    masses = [total]+[0]*depth
    moves = 0
    for time in range(half+sum(widths)):
        updated = masses.copy()
        used = [0]*(depth+1)
        for j, (cut, width, (u, v)) in enumerate(zip(cuts, widths, s2)):
            c = 2*half+cut-2*time
            start, after, before, end = map(cumulative, (c-1-width, c-2, c, c-1+width))
            x, y, f = before-start, end-before, before-after
            assert 0 <= f <= x and y >= 0
            used[j] += x
            used[j+1] += y
            if f:
                # v f² <= u (sqrt(a)+sqrt(b))² after isolating the radical and squaring.
                a, b = x*(y+f), (x-f)*y
                assert max(0, v*f*f-u*(a+b))**2 <= 4*u*u*a*b
                moves += 1
            updated[j] -= f
            updated[j+1] += f
        assert all(a >= b for a, b in zip(masses, used))
        assert sum(updated) == total and min(updated) >= 0
        masses = updated
    assert masses == [0]*depth+[total]
    print(f"Integer transport N={n} t={t} J={depth}, nonzero transfers {moves}")


def conditional_chain(t, b, k):
    weights = np.ones(1)
    for t0 in range(t-k, t):
        step = np.zeros(len(weights)+1)
        for j, p in enumerate(weights):
            if p:
                r, l = t0-j, b-j
                assert min(r, l) >= 0
                step[j] += p*(r+1)/(r+l+1)
                step[j+1] += p*l/(r+l+1)
        weights = step
    return weights


def johnson():
    # Diagonalize the exchange adjacency matrix and test every cutoff.
    checks = slices = adv_checks = 0
    err = 0.0
    for n in range(2, 11):
        for t in range(1, n):
            slices += 1
            h = min(t, n-t)
            xs = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(n), t)])
            incidence = ((xs[:, None] >> np.arange(n)) & 1)
            matrix = (incidence @ incidence.T == t-1).astype(float)
            vals, vecs = np.linalg.eigh(matrix)
            projectors = []
            for j in range(h+1):
                sub = vecs[:, np.abs(vals-((t-j)*(n-t-j)-j)) < 1.e-7]
                assert sub.shape[1] == math.comb(n,j)-(math.comb(n,j-1) if j else 0)
                projectors.append(sub @ sub.T)
            for k in range(1, t+1):
                cond = np.where((xs & (2**k-1)) == (2**k-1))[0]
                law = conditional_chain(t,n-t,k)
                comp = np.zeros((len(cond),len(cond)))
                for j, E in enumerate(projectors):
                    comp += E[np.ix_(cond,cond)]
                    expected = law[:j+1].sum()
                    err = max(err, abs(np.linalg.eigvalsh(comp)[-1]-expected),
                              abs(comp.sum()/len(cond)-expected))
                    checks += 1
            if n in (8,10) and t <= n//2:
                s = [2*math.sqrt((t-j)*(n-t-j))/(n-2*j) for j in range(t)]
                value = sum((1-math.comb(n,j)/len(xs))*2/s[j] for j in range(t))
                lam = np.array([value]+[value-sum(2/z for z in s[:j]) for j in range(1,t+1)])
                gamma = sum(v*E for v,E in zip(lam,projectors))
                assert abs(np.linalg.norm(gamma,2)-value)<1.e-10
                assert np.max(np.abs(gamma.diagonal()))<1.e-10
                for bit in incidence.T:
                    cross = gamma[np.ix_(bit==0,bit==1)]
                    assert abs(np.linalg.norm(cross,2)-1)<1.e-10
                adv_checks += 1
    assert err < 1.e-10
    print(f"Johnson slices {slices}, conditional compressions {checks}, maximum error {err:.3g}")
    print(f"Adversary matrices {adv_checks}, all coordinates")


def rational_weights():
    """Compare insertion probabilities with the incidence-matrix spectrum."""
    triples = weights = zeros = 0
    for n in range(2, 35):
        for t in range(1, n):
            b = n-t
            for k in range(1, t+1):
                triples += 1
                law = [Fraction(1)]+[Fraction(0)]*min(t-k,b)
                for t0 in range(t-k, t):
                    step = [Fraction(0)]*(min(t0+1,b)+1)
                    for j, mass in enumerate(law):
                        l = b-j
                        denom = t0-j+l+1
                        up = mass*l/denom
                        step[j] += mass-up
                        if l:
                            step[j+1] += up
                    law = step
                assert sum(law) == 1 and len(law) == min(t,b)+1
                for j, mass in enumerate(law):
                    rank = math.comb(n,j)-(math.comb(n,j-1) if j else 0)
                    expected = Fraction(
                        rank*(math.comb(t-j,k-j) if j<=k else 0)*math.comb(n-k-j,t-k),
                        math.comb(n,t)*math.comb(t,k))
                    assert mass == expected, (n,t,k,j,mass,expected)
                    weights += 1
                    zeros += mass == 0
    print(f"Exact rational agreement for {triples} triples, {weights} masses ({zeros} zero)")


if __name__ == "__main__":
    for case in [(8,4,4), (17,13,4), (2000,7,7), (245,21,11)]:
        pulse(*case)
    johnson()
    rational_weights()
