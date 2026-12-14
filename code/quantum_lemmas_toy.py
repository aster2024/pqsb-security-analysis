"""Deterministic small quantum-query checks. Requires only NumPy."""

import os

# Small dense matrices are faster and more predictable with one BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from fractions import Fraction
from math import asin, comb, pi, prod, sin, sqrt
from time import perf_counter

import numpy as np


SIZES = (4, 8, 16, 32)
QUERIES = (1, 2, 3, 4)
TOL = 2e-10


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=TOL)


def density(states, weights=None):
    if weights is None:
        weights = np.full(len(states), 1 / len(states))
    return states.T @ (weights[:, None] * states.conj())


def trace_distance(difference):
    return np.abs(np.linalg.eigvalsh(difference)).sum() / 2


def diffuse(states, direction, phase):
    return states + (np.exp(1j * phase) - 1) * (states @ direction.conj())[:, None] * direction


def maximize(objective, seeds, rng, sweeps=3):
    """Reproducible multistart coordinate search, including all original seeds."""
    best = (-np.inf, None)
    for seed in seeds:
        point = np.array(seed, dtype=float)
        score = objective(point)
        for step in (pi / 2 ** np.arange(1, sweeps + 1)):
            for axis in rng.permutation(len(point)):
                delta = np.zeros_like(point)
                delta[axis] = step
                for candidate in (point + delta, point - delta):
                    value = objective(candidate)
                    if value > score + 1e-13:
                        point, score = candidate, value
        if score > best[0]:
            best = score, point
    return best


def slot_suite():
    print("[1] SLOT  M k  balanced_max unbalanced_max  plus_only minus_only  max/sqrt(p)")
    total = sharp_fail = negative_radicands = 0
    for m in SIZES:
        uniform = np.ones(m) / sqrt(m)
        swap = np.zeros((m + 1, m + 1))
        swap[:m, :m] = np.eye(m) - np.outer(uniform, uniform)
        swap[-1, :m] = swap[:m, -1] = uniform
        check(swap @ swap, np.eye(m + 1))
        spectrum = []
        for w in range(m):
            signs = np.array([(-1) ** ((w & v).bit_count() % 2) for v in range(m)])
            order = np.r_[np.flatnonzero(signs == 1), np.flatnonzero(signs == -1), m]
            operator = (swap * np.r_[signs, 1]) @ swap
            spectrum.append(operator[np.ix_(order, order)])
            check(operator @ operator, np.eye(m + 1))
        for operator in spectrum[1:]:
            check(operator, spectrum[1])
        check(spectrum[0], np.eye(m + 1))
        operator = spectrum[1]
        best_ratio = 0.0
        for k in range(1, m):
            p = k / m
            by_count = {}
            for a in range(max(0, k - m // 2), min(k, m // 2) + 1):
                b = k - a
                rows = np.r_[np.arange(a), m // 2 + np.arange(b)]
                cols = np.setdiff1d(np.arange(m + 1), rows)
                block = operator[np.ix_(rows, cols)]
                _, values, right = np.linalg.svd(block, full_matrices=False)
                sigma = values[0]
                phi = np.zeros(m + 1)
                phi[cols] = right[0]
                check(np.linalg.norm(phi), 1)
                check(np.linalg.norm((operator @ phi)[rows]), sigma)
                x, y = a / m, b / m
                reduced = np.array([
                    [-sqrt(x * (.5 - x)), sqrt(x * (.5 - y)), sqrt(x)],
                    [sqrt(y * (.5 - x)), 3 * sqrt(y * (.5 - y)), -sqrt(y)],
                ])
                check(sigma, np.linalg.svd(reduced, compute_uv=False)[0])
                if a == 0:
                    check(sigma ** 2, 6 * p - 9 * p ** 2)
                if b == 0:
                    check(sigma ** 2, 2 * p - p ** 2)
                assert sigma <= sqrt((4 + 2 * sqrt(2)) * p) + TOL
                assert sigma <= sqrt(6 * p) + TOL
                assert sigma <= sqrt((6 - 9 / m) * p) + TOL
                total += 1
                if 6 * p - 9 * p ** 2 < 0:
                    negative_radicands += 1
                elif sigma ** 2 > 6 * p - 9 * p ** 2 + TOL:
                    sharp_fail += 1
                by_count[a] = sigma
                if k == 1 and a == 0:
                    # A right singular vector with the sign fixed by the target row.
                    witness = operator[rows[0]] * (1 - np.eye(m + 1)[rows[0]]) / sigma
                    check(abs(witness @ phi), 1)
                    check((operator @ witness)[rows[0]], sigma)
                if (m, a, b) == (4, 1, 1):
                    check(sigma ** 2, (5 + sqrt(5)) / 8)
                    assert sigma ** 2 > 6 * p - 9 * p ** 2
            ratio = max(by_count.values()) / sqrt(p)
            best_ratio = max(best_ratio, ratio)
            balanced = max((s for a, s in by_count.items() if abs(2 * a - k) <= 1), default=np.nan)
            unbalanced = max((s for a, s in by_count.items() if abs(2 * a - k) > 1), default=np.nan)
            print(f"  {m:2d} {k:2d}  {balanced:12.8f} {unbalanced:14.8f}"
                  f"  {by_count.get(k, np.nan):9.6f} {by_count.get(0, np.nan):10.6f}  {ratio:11.8f}")

        # Independently build D (controlled XOR) D and verify Fourier diagonalization.
        xor = np.zeros((m, m + 1, m, m + 1))
        for y in range(m):
            for v in range(m + 1):
                xor[y ^ (v % m), v, y, v] = 1
        fourier = np.array([[(-1) ** ((y & w).bit_count() % 2) for y in range(m)]
                            for w in range(m)]) / sqrt(m)
        standard = np.einsum("wv,ai,viyj,bj,zy->wazb", fourier, swap, xor,
                             swap, fourier, optimize=True)
        expected = np.zeros_like(standard)
        for w in range(m):
            signs = np.array([(-1) ** ((w & v).bit_count() % 2) for v in range(m)])
            expected[w, :, w, :] = (swap * np.r_[signs, 1]) @ swap
        check(standard, expected)
        # Value-register witness: transform the maximizing slot vector back from Fourier w=1.
        target = 1
        full_operator = np.einsum("yw,wavb,zv->yazb", fourier, standard, fourier, optimize=True)
        row = expected[1, target, 1].copy()
        row[target] = 0
        sigma = np.linalg.norm(row)
        full_phi = fourier[:, 1, None] * (row / sigma)
        check(np.linalg.norm(np.einsum("yzb,zb->y", full_operator[:, target], full_phi)), sigma)
        check(best_ratio, sqrt(6 - 9 / m))
        witness_coeffs = np.array([1 / m, 3 / m, -1 / sqrt(m)]) / sigma
        c_plus, c_minus, c_bottom = witness_coeffs
        print(f"  M={m}: max_ratio={best_ratio:.10f}, singleton_phi_coeffs"
              f" (+,-,bottom)=({c_plus:.10f},{c_minus:.10f},{c_bottom:.10f})")
    assert (total, sharp_fail, negative_radicands) == (396, 129, 92), (total, sharp_fail, negative_radicands)
    print(f"  slot classes={total}; valid bound violations=0; sharper mixed-set failures={sharp_fail};"
          f" negative radicands={negative_radicands}")


def falling(n, j):
    return prod(n - i for i in range(j))


def lvalues(nodes, x):
    return [prod((x - y) / (z - y) for j, y in enumerate(nodes) if i != j)
            for i, z in enumerate(nodes)]


def partitions(length):
    """Each equality pattern once, with block labels in first-use order."""
    if length == 0:
        yield ()
        return
    for prefix in partitions(length - 1):
        for symbol in range(max(prefix, default=-1) + 2):
            yield (*prefix, symbol)


def monomial(x, ell, j, u):
    return x ** (ell - j) * prod(1 - i * x for i in range(j)) / falling(u, j)


def interpolation_suite():
    print("[2a] INTERPOLATION  K U  sum_i>=1(abs(L_i))       4A/U  in_range  coeff_ok")
    cases = outside_fail = 0
    for k in QUERIES:
        d = 2 * k
        a = 4 * d ** 3
        ranges = [a // i ** 2 for i in range(1, d + 1)]
        nodes = [Fraction(0), *(Fraction(1, r) for r in ranges)]
        assert len(set(nodes)) == d + 1
        derivative_sum = sum(abs(1 / z * prod(-y / (z - y) for y in nodes[1:] if y != z))
                             for z in nodes[1:])
        assert derivative_sum <= 4 * a
        print(f"  K={k}: nodes_r={ranges}  sum_abs_derivatives/A={float(derivative_sum / a):.10f}")
        for u in (4, 5, 6, 8, 16, a, a + 1, 2 * a, 100 * a):
            x = Fraction(1, u)
            coefficients = lvalues(nodes, x)
            assert sum(coefficients) == 1
            coefficient_sum = sum(map(abs, coefficients[1:]))
            valid = coefficient_sum <= 4 * a * x
            if u >= a:
                assert coefficient_sum <= x * derivative_sum
                assert valid
            elif not valid:
                outside_fail += 1
            print(f"  {k} {u:6d}  {float(coefficient_sum):20.10g}  {float(4*a*x):11.5g}"
                  f"     {int(u >= a)}         {int(valid)}")
            for ell in range(1, min(d, u) + 1):
                patterns = list(partitions(ell))
                blocks = np.bincount([max(pattern) + 1 for pattern in patterns])
                for j in range(1, ell + 1):
                    at_nodes = [monomial(z, ell, j, u) for z in nodes]
                    assert sum(c * v for c, v in zip(coefficients, at_nodes)) == monomial(x, ell, j, u)
                    assert monomial(Fraction(0), ell, j, u) == (Fraction(1, falling(u, j)) if ell == j else 0)
                    assert monomial(x, ell, j, u) == Fraction(1, u ** ell)
                    for r in {*ranges, 1, 2, u}:
                        # Select an ordered distinct bin tuple for the canonical pattern,
                        # then an ordered distinct output tuple for its block labels.
                        counted = Fraction(len(range(r)) * falling(r - 1, j - 1), r ** ell * falling(u, j))
                        assert counted == monomial(Fraction(1, r), ell, j, u)
                        cases += 1
                    if ell <= 5:
                        for r in (1, 2, 3):
                            draws = np.indices((r,) * ell).reshape(ell, -1).T
                            unique = np.array([len(set(draw)) for draw in draws])
                            assert int(np.count_nonzero(unique == j)) == int(blocks[j]) * falling(r, j)
                for r in {*ranges, 1, 2, u}:
                    assert sum(int(blocks[j]) * falling(r, j) for j in range(1, ell + 1)) == r ** ell
            # A concrete k-query acceptance polynomial: a repeated output on k fixed inputs.
            # Given distinct occupied bins, output labels are distinct by construction.
            accept = lambda z: 1 - prod(1 - i * z for i in range(k))
            assert accept(Fraction(0)) == 0
            assert accept(x) == 1 - Fraction(falling(u, k), u ** k)
            assert sum(c * accept(z) for c, z in zip(coefficients, nodes)) == accept(x)
            if u in (4, 5, 6, 8, 16):
                print(f"    collision witness: D_2-P={accept(Fraction(1, 2))};"
                      f" F-P={accept(x)}; D_2-F={accept(Fraction(1, 2)) - accept(x)}")
    assert outside_fail == 14
    print(f"  exact monomial cases={cases}; out-of-range coefficient failures={outside_fail}; in-range violations=0")


def rotate_response(states, angle, i, j):
    cosine, sine = np.cos(angle), np.sin(angle)
    left, right = states[:, :, i].copy(), states[:, :, j].copy()
    states[:, :, i] = cosine * left - sine * right
    states[:, :, j] = sine * left + cosine * right


class AdaptiveCircuit:
    """One anchor read, then adaptive centered phase queries and coherent mixing."""

    def __init__(self, u, active):
        values = np.indices((u,) * active).reshape(active, -1).T
        self.permutation = np.all(values != 0, axis=1) & np.all(np.diff(np.sort(values), axis=1) != 0, axis=1)
        self.phase = np.exp(2j * pi * values[:, :, None] * np.array([0, 1, -1]) / u)
        self.active = active
        assert self.permutation.sum() == falling(u - 1, active)

    def mixed(self, angles):
        states = np.zeros_like(self.phase)
        states[:, :, 0] = 1 / sqrt(self.active)
        for a, b, phase in angles.reshape(-1, 3):
            rotate_response(states, a, 0, 1)
            rotate_response(states, b, 1, 2)
            states *= self.phase
            states += (np.exp(1j * phase) - 1) * states.mean(axis=1, keepdims=True)
        states = states.reshape(len(states), -1)
        return density(states), density(states[self.permutation])

    def advantage(self, angles):
        rho_f, rho_p = self.mixed(angles)
        return trace_distance(rho_f - rho_p)


def switching_suite(rng):
    print("[2b] SWITCHING  U K  one_query adaptive_seed adaptive_best anchor_full classical  best_lower global_upper  K^3/U  raw_bound  best/raw")
    for u in (4, 5, 6, 8, 16):
        # Uniform address, one nonzero cyclic Fourier character.
        rho_f = np.eye(u) / u
        rho_p = (np.eye(u) - (np.ones((u, u)) - np.eye(u)) / (u - 1)) / u
        one = trace_distance(rho_f - rho_p)
        check(one, 1 / u)
        if u <= 6:
            values = np.indices((u,) * u).reshape(u, -1).T
            states = np.exp(2j * pi * values / u) / sqrt(u)
            mask = np.all(np.diff(np.sort(values), axis=1) != 0, axis=1)
            assert mask.sum() == falling(u, u)
            check(density(states), rho_f)
            check(density(states[mask]), rho_p)
        active = u - 1 if u <= 6 else 3
        circuit = AdaptiveCircuit(u, active)
        for k in QUERIES:
            classical = 1 - falling(u, k) / u ** k
            adaptive_seed = adaptive_best = anchor_full = np.nan
            if k > 1:
                seed = np.tile([pi / 2, 0, pi], k - 1)
                adaptive_seed = circuit.advantage(seed)
                seeds = [seed, np.zeros_like(seed), *(rng.uniform(-pi, pi, len(seed)) for _ in range(2))]
                adaptive_best, angles = maximize(circuit.advantage, seeds, rng, sweeps=2)
                f, p = circuit.mixed(angles)
                check(np.trace(f), 1)
                check(np.trace(p), 1)
                eig, vec = np.linalg.eigh(f - p)
                detector = vec[:, eig > TOL]
                check(np.trace(detector.conj().T @ (f - p) @ detector), adaptive_best)
                if k == 2:
                    print(f"  U={u}: adaptive addresses={active}; F/P conditional maps="
                          f"{len(circuit.phase)}/{int(circuit.permutation.sum())}; rho_dim={len(f)}")
                anchor_full = full_anchor_detector(u, k - 1)
                assert anchor_full >= classical - TOL
            best = max(one, classical, adaptive_best, anchor_full)
            upper = one if k == 1 else 1 - falling(u, u) / u ** u
            raw = 128 * k ** 3 / u
            assert best <= upper + TOL and upper <= min(raw, 1) + TOL
            print(f"  {u:2d} {k}  {one:9.6f} {adaptive_seed:13.6f} {adaptive_best:13.6f} {anchor_full:11.6f} {classical:9.6f}"
                  f"  {best:10.6f} {upper:12.6f} {k**3/u:8.4f} {raw:10.4f} {best/raw:9.6f}")


def full_anchor_detector(u, anchors):
    """Read anchors, then one full-address standard query and a Helstrom test."""
    n = u - anchors
    distinct = falling(u, anchors) / u ** anchors
    diagonal = np.eye(u) / u
    off_diagonal = np.ones((u, u)) / u ** 2
    f = (np.kron(np.eye(n), diagonal) + np.kron(np.ones((n, n)) - np.eye(n), off_diagonal)) / n
    allowed = np.diag(np.r_[np.zeros(anchors), np.ones(n)])
    p = np.kron(np.eye(n), allowed / n) / n
    if n > 1:
        cross = (np.outer(allowed.diagonal(), allowed.diagonal()) - allowed) / (n * (n - 1))
        p += np.kron(np.ones((n, n)) - np.eye(n), cross) / n
    check(np.trace(f), 1)
    check(np.trace(p), 1)
    positive = np.maximum(np.linalg.eigvalsh(distinct * f - p), 0).sum()
    return 1 - distinct + positive


def marked_states(signs, initial, phases):
    states = np.broadcast_to(initial, signs.shape).astype(complex).copy()
    ideal = initial.astype(complex)[None, :]
    for phase in phases:
        states = diffuse(signs * states, initial, phase)
        ideal = diffuse(ideal, initial, phase)
    return states, ideal


def angular_limit(queries, mass):
    return 2 * sin(min(queries * asin(sqrt(mass)), pi / 2))


def single_point_suite(rng):
    print("[3A] POINT  U Q  exact_global_RMS  raw_BBBV  ratio  Grover_accept optimized_accept")
    for u in SIZES:
        signs = 1 - 2 * np.eye(u)
        initial = np.ones(u) / sqrt(u)
        at_most_accept = 0
        for q in QUERIES:
            theta = asin(1 / sqrt(u))
            best_rms = best_accept = 0
            for rounds in range(1, q + 1):
                states, ideal = marked_states(signs, initial, np.full(rounds, pi))
                best_rms = max(best_rms, np.linalg.norm(states - ideal) / sqrt(u))
                advantage = trace_distance(density(states) - density(ideal))
                check(advantage, sin(2 * rounds * theta) ** 2)
                best_accept = max(best_accept, advantage)
            check(best_rms, angular_limit(q, 1 / u))

            def acceptance(phases):
                states, ideal = marked_states(signs, initial, phases)
                assert np.linalg.norm(states - ideal) / sqrt(u) <= best_rms + TOL
                return trace_distance(density(states) - density(ideal))

            optimum, _ = maximize(acceptance, [np.full(q, pi), np.zeros(q), rng.uniform(-pi, pi, q)], rng)
            at_most_accept = max(at_most_accept, optimum, best_accept)
            raw = 2 * q / sqrt(u)
            assert best_rms <= raw + TOL and optimum <= 1 + TOL
            print(f"  {u:2d} {q}  {best_rms:16.9f} {raw:9.6f} {best_rms/raw:7.5f}"
                  f" {best_accept:13.9f} {at_most_accept:16.9f}")


def branch_states(signs, phases):
    dim = signs.shape[-1]
    uniform = np.ones(dim) / sqrt(dim)
    states = np.broadcast_to(uniform, signs.shape).astype(complex).copy()
    ideal = uniform.astype(complex)[None, :]
    for local, global_phase in phases.reshape(-1, 2):
        states *= signs
        blocks = states.reshape(-1, 2, dim // 2)
        blocks += (np.exp(1j * local) - 1) * blocks.mean(axis=2, keepdims=True)
        states = diffuse(states, uniform, global_phase)
        ideal *= np.exp(1j * (local + global_phase))
    return states, ideal


def branch_projectors(states, ideal, u):
    deltas = states - ideal
    first, second = (density(part) for part in np.split(deltas, 2))
    eig, vectors = np.linalg.eigh(first - second)
    bases = (vectors[:, -u:], vectors[:, :u])
    rms_squared = np.trace(second).real + eig[-u:].sum()
    check(sum(np.linalg.norm(part @ basis.conj()) ** 2 / u
              for part, basis in zip(np.split(deltas, 2), bases)), rms_squared)
    return sqrt(max(0, rms_squared)), bases


def branching_suite(rng):
    print("[3B] BRANCH  U Q marks omega  block_Grover optimized_RMS raw_BBBV ratio  branch_accept normalized_accept")
    for u in SIZES:
        dim = 2 * u
        for marks in (1, 2):
            signs = np.ones((dim, dim))
            for branch in range(2):
                for s in range(u):
                    subset = branch * u + (s + np.arange(marks)) % u
                    signs[branch * u + s, subset] = -1
            omega = marks / u
            check(np.sum(signs == -1, axis=0) / u, np.full(dim, omega))
            best, phases = 0, np.empty(0)
            for q in QUERIES:
                raw = 2 * q * sqrt(omega)
                baseline = max(2 * abs(sin(r * asin(sqrt(omega)))) for r in range(1, q + 1))

                def objective(phases):
                    states, ideal = branch_states(signs, phases)
                    rms, _ = branch_projectors(states, ideal, u)
                    assert rms <= raw + TOL
                    assert rms <= sqrt(2) * angular_limit(len(phases) // 2, omega / 2) + TOL
                    return rms

                local = np.tile([pi, 0], q)
                states, ideal = branch_states(signs, local)
                native = sqrt(sum(np.linalg.norm((part - ideal)[:, m*u:(m+1)*u]) ** 2 / u
                                  for m, part in enumerate(np.split(states, 2))))
                check(native, 2 * abs(sin(q * asin(sqrt(omega)))))
                seeds = [local, np.tile([0, pi], q), rng.uniform(-pi, pi, 2 * q)]
                value, trial = maximize(objective, seeds, rng, sweeps=2)
                if value >= best:
                    best, phases = value, trial
                for rounds in range(1, q):
                    shorter = np.tile([pi, 0], rounds)
                    score = objective(shorter)
                    if score > best:
                        best, phases = score, shorter
                states, ideal = branch_states(signs, phases)
                rms, bases = branch_projectors(states, ideal, u)
                check(best, rms)
                branch_accept = 0
                for part, basis in zip(np.split(states, 2), bases):
                    difference = density(part @ basis.conj()) - density(ideal @ basis.conj())
                    branch_accept += np.maximum(np.linalg.eigvalsh(difference), 0).sum()
                assert baseline <= best + TOL and branch_accept / 2 <= 1 + TOL
                assert branch_accept <= 2 * best + TOL
                print(f"  {u:2d} {q} {marks:5d} {omega:5.3f} {baseline:12.9f} {best:13.9f} {raw:8.5f}"
                      f" {best/raw:7.5f} {branch_accept:14.9f} {branch_accept/2:17.9f}")


def weighted_suite(rng):
    print("[3C] WEIGHTED  U Q setup top_count p_max  hot_RMS Grover_seed optimized_RMS angular_upper raw_BBBV ratio accept")
    for u in SIZES:
        signs = 1 - 2 * np.eye(u)
        for top in (1, max(2, u // 4)):
            mass = .5 if top == 1 else .75
            weights = np.r_[np.full(top, mass / top), np.full(u - top, (1 - mass) / (u - top))]
            pmax = max(weights)
            check(weights.sum(), 1)
            best = (0, None)
            for q1 in QUERIES:
                n = q1 + 1
                upper, raw = angular_limit(n, pmax), 2 * n * sqrt(pmax)

                def states_for(parameters):
                    launch = np.sin(parameters[0]) ** 2
                    initial = np.r_[np.full(top, sqrt(launch / top)), np.full(u - top, sqrt((1 - launch) / (u - top)))]
                    return marked_states(signs, initial, parameters[1:])

                def objective(parameters):
                    states, ideal = states_for(parameters)
                    rms = sqrt(weights @ np.sum(np.abs(states - ideal) ** 2, axis=1))
                    assert rms <= upper + TOL and rms <= raw + TOL
                    return rms

                grover = np.r_[asin(sqrt(top / u)), np.full(n, pi)]
                hot = np.r_[pi / 2, pi]
                hot_score = objective(hot)
                if hot_score > best[0]:
                    best = (hot_score, hot)
                single = np.eye(u, dtype=complex)[0]
                hot_states, hot_ideal = marked_states(signs, single, [pi])
                hot_rms = sqrt(weights @ np.sum(np.abs(hot_states - hot_ideal) ** 2, axis=1))
                check(hot_rms, 2 * sqrt(pmax))
                seed_score = objective(grover)
                for rounds in range(2, n + 1):
                    seeds = [np.r_[grover[0], np.full(rounds, pi)], np.r_[pi / 2, np.full(rounds, pi)]]
                    if rounds == n:
                        seeds.extend(rng.uniform(-pi, pi, rounds + 1) for _ in range(2))
                    candidate = maximize(objective, seeds, rng, sweeps=2)
                    if candidate[0] > best[0]:
                        best = candidate
                assert best[0] >= max(seed_score, hot_rms) - TOL
                states, ideal = states_for(best[1])
                accept = trace_distance(density(states, weights) - density(ideal))
                print(f"  {u:2d} {q1}     1 {top:9d} {pmax:5.3f} {hot_rms:8.6f} {seed_score:11.8f}"
                      f" {best[0]:13.9f} {upper:13.9f} {raw:8.5f} {best[0]/raw:7.5f} {accept:8.6f}")


def grover_average(size, p, rounds):
    return sum(comb(size, j) * p ** j * (1 - p) ** (size - j)
               * sin((2 * rounds + 1) * asin(sqrt(j / size))) ** 2
               for j in range(size + 1))


def grover_with_phases(size, p, phases, readback=False):
    fraction = np.arange(size + 1) / size
    initial = np.column_stack((np.sqrt(fraction), np.sqrt(1 - fraction)))
    states = initial.astype(complex)
    for phase in phases:
        states[:, 0] *= -1
        states += (np.exp(1j * phase) - 1) * np.sum(states * initial, axis=1)[:, None] * initial
    weights = np.array([comb(size, j) * p ** j * (1 - p) ** (size - j) for j in range(size + 1)])
    success = np.abs(states[:, 0]) ** 2
    if readback:
        success += np.abs(states[:, 1]) ** 2 * np.arange(size + 1) / (size - 1)
    return weights @ success


def apply_slot(state, matrix, slot):
    view = state.reshape(-1, 2, 2 ** slot)
    low, high = view[:, 0].copy(), view[:, 1].copy()
    view[:, 0] = matrix[0, 0] * low + matrix[0, 1] * high
    view[:, 1] = matrix[1, 0] * low + matrix[1, 1] * high


def compressed_search(size, p, phases, audit=False, readback=False):
    """Simulate every amplitude in the exact 2-state invariant subspace of each slot."""
    root_p, root_no = sqrt(p), sqrt(1 - p)
    # Three states in order |unmarked class>, |marked class>, |bottom>.
    uniform = np.array([root_no, root_p, 0])
    bottom = np.array([0, 0, 1])
    eta = np.array([-root_p, root_no, 0])
    swap = np.eye(3) - np.outer(uniform - bottom, uniform - bottom)
    compression_basis = np.column_stack((bottom, eta))
    full_query = (swap * [1, -1, 1]) @ swap
    compressed_query = compression_basis.T @ full_query @ compression_basis
    check(full_query @ compression_basis, compression_basis @ compressed_query)
    decode = (swap @ compression_basis)[:2]
    check(compressed_query, decode.T @ np.diag([1, -1]) @ decode)
    states = np.zeros((size, 2 ** size), dtype=complex)
    states[:, 0] = 1 / sqrt(size)
    if audit:
        marks = (np.arange(2 ** size)[None, :] >> np.arange(size)[:, None]) & 1
        counts = marks.sum(axis=0)
        decomposed = np.broadcast_to(np.sqrt(p ** counts * (1 - p) ** (size - counts)) / sqrt(size), states.shape).astype(complex).copy()
    for phase in phases:
        for x, state in enumerate(states):
            apply_slot(state, compressed_query, x)
        states += (np.exp(1j * phase) - 1) * states.mean(axis=0, keepdims=True)
        if audit:
            decomposed *= 1 - 2 * marks
            decomposed += (np.exp(1j * phase) - 1) * decomposed.mean(axis=0, keepdims=True)
    check(np.vdot(states, states).real, 1)
    if audit:
        decoded = states.copy()
        for x in range(size):
            apply_slot(decoded, decode, x)
        check(decoded, decomposed)
    probability = 0
    for x, state in enumerate(states):
        views = state.reshape(-1, 2, 2 ** x)
        marked = root_p * views[:, 0] + root_no * views[:, 1]
        probability += np.vdot(marked, marked).real
        if readback:
            unmarked = root_no * views[:, 0] - root_p * views[:, 1]
            for other in range(size):
                if other != x:
                    bit = other - int(other > x)
                    cells = unmarked.reshape(-1, 2, 2 ** bit)
                    marked_other = root_p * cells[:, 0] + root_no * cells[:, 1]
                    probability += np.vdot(marked_other, marked_other).real / (size - 1)
    if audit:
        success = marks.copy().astype(float)
        if readback:
            success += (1 - marks) * counts / (size - 1)
        check(probability, np.sum(np.abs(decomposed) ** 2 * success))
    return probability


def end_to_end_suite(rng):
    print("[4a] FIND TARGET  U |R| Q  phase_Grover phase_best standard_best standard_calls  raw_bound capped  ratio_raw")
    for u in (8, 16):
        for targets in (1, 2):
            p = targets / u
            baseline = [grover_average(u, p, 0)]
            optimized = [baseline[0]]
            with_readback = []
            check(baseline[0], p)
            check(compressed_search(u, p, [], audit=u == 8), p)
            for q in (1, 2, 3):
                phases = np.full(q, pi)
                exact = grover_average(u, p, q)
                check(exact, compressed_search(u, p, phases, audit=u == 8))
                baseline.append(exact)

                def objective(angles):
                    return grover_with_phases(u, p, angles)

                best, angles = maximize(objective, [phases, np.zeros(q), rng.uniform(-pi, pi, q)], rng)
                check(best, compressed_search(u, p, angles, audit=u == 8))
                optimized.append(best)
                best_phase = max(optimized)
                if q % 2:
                    rounds = q // 2
                    angles = np.full(rounds, pi)
                    read = grover_with_phases(u, p, angles, readback=True)
                    check(read, compressed_search(u, p, angles, audit=u == 8, readback=True))
                    with_readback.append((read, q))
                standard_candidates = [(score, 2 * rounds) for rounds, score in enumerate(optimized[:1 + q // 2])]
                standard_candidates += with_readback + [(1 - (1 - p) ** (q + 1), q)]
                best_standard, calls = max(standard_candidates)
                bound = (sqrt(6) * (q + 3) + 1) ** 2 * p
                assert best_phase <= min(bound, 1) + TOL
                assert best_standard <= min(bound, 1) + TOL and calls <= q
                print(f"  {u:2d} {targets:3d} {q}  {max(baseline):12.9f} {best_phase:10.9f} {best_standard:13.9f}"
                      f" {calls:14d} {bound:10.5f} {min(bound, 1):6.3f} {best_standard/bound:10.6f}")

    print("[4b] FIND COLLISION  U K  predicate_toy standard_best cache rounds readback calls  raw_bound capped  ratio_raw")
    for u in (8, 16):
        scores = {}
        for cache in (1, 2, 3):
            for rounds in range(4):
                p = cache / u
                phases = np.full(rounds, pi)
                exact = grover_average(u - cache, p, rounds)
                check(exact, compressed_search(u - cache, p, phases, audit=u == 8))
                scores[cache, rounds] = exact
        for k in (1, 2, 3):
            # Predicate-query toy: one cached value is supplied separately.
            phase = max(scores[1, rounds] for rounds in range(k + 1))
            choices = []
            for cache in range(1, k + 1):
                distinct = falling(u, cache) / u ** cache
                for rounds in range((k - cache) // 2 + 1):
                    for readback in range(2):
                        calls = cache + 2 * rounds + readback
                        if calls <= k:
                            # Without a readback, name the first cache entry by symmetry.
                            identify = 1 if readback else 1 / cache
                            probability = 1 - distinct + distinct * scores[cache, rounds] * identify
                            choices.append((probability, -calls, cache, rounds, readback))
            value, neg_calls, cache, rounds, readback = max(choices)
            bound = 8 * ((k + 2) * sqrt(k + 1) + 1) ** 2 / u
            assert value <= min(bound, 1) + TOL and phase <= 1 + TOL
            assert -neg_calls == cache + 2 * rounds + readback <= k
            print(f"  {u:2d} {k}  {phase:13.9f} {value:13.9f} {cache:5d} {rounds:6d} {readback:8d}"
                  f" {-neg_calls:5d} {bound:10.5f} {min(bound, 1):6.3f} {value/bound:10.6f}")


def main():
    start = perf_counter()
    rng = np.random.default_rng(11209)
    slot_suite()
    interpolation_suite()
    switching_suite(rng)
    single_point_suite(rng)
    branching_suite(rng)
    weighted_suite(rng)
    end_to_end_suite(rng)
    elapsed = perf_counter() - start
    assert elapsed < 30, elapsed
    print(f"PASS: 4 suites; 0 violations of valid asserted bounds; runtime={elapsed:.3f}s")


if __name__ == "__main__":
    main()
