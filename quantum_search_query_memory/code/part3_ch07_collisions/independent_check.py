"""Direct calculations on small circuits for the address moment bound."""
from itertools import product
from math import comb, log
import numpy as np

rng = np.random.default_rng(20261213)
log2 = log(2)
errors = {}


def check(name, difference, equality=False):
    data = np.asarray(difference)
    assert np.all(np.isfinite(data)), name
    value = float(np.max(np.abs(data) if equality else data, initial=0.0))
    errors[name] = max(value, errors.get(name, 0.0))
    assert value < 2e-8, (name, value)


def adj(x):
    return x.conj().swapaxes(-1, -2)


def sq(x):
    return np.sum(np.abs(x)**2, axis=(-2, -1))


def random_isometry(m, d):
    z = rng.standard_normal((m, d)) + 1j * rng.standard_normal((m, d))
    return np.linalg.qr(z)[0]


def circuit(n, radix, d, length):
    # Little endian, two answer dimensions per address, then one idle block.
    tables = (np.arange(radix**n)[:, None] // radix**np.arange(n)) % radix
    dim = 2*(n+1)
    gates = [random_isometry(dim, d)] + [random_isometry(dim, dim) for _ in range(length)]
    queries = []
    w = np.broadcast_to(gates[0], (len(tables), dim, d))
    prefixes = []
    for step in range(length):
        op = np.zeros((len(tables), dim, dim), complex)
        for j in range(n):
            u = np.stack([random_isometry(2, 2) for _ in range(radix)])
            op[:, 2*j:2*j+2, 2*j:2*j+2] = u[tables[:, j]]
        op[:, -2:, -2:] = np.eye(2)
        queries.append(op)
        prefixes.append(w)
        w = gates[step+1] @ op @ w
    check("isometry", adj(w) @ w - np.eye(d), True)
    return tables, gates, queries, prefixes, w


def apply(op, state):
    return np.einsum("...ij,...j->...i", op, state)


def effects(w, n):
    return np.stack([adj(w[:, 2*j:2*j+2]) @ w[:, 2*j:2*j+2] for j in range(n)])


# Solve B AA* + t DD* B = (1+t) DA* in the two row spaces.
# Integrate residuals at all quadrature nodes and keep one solution for the circuit.
def row_basis(x):
    h, u = np.linalg.eigh(x @ adj(x))
    keep = h > 1e-13 * max(float(h.max()), 1e-25)
    return h[keep], u[:, keep]


def nodes(t):
    r, weight = np.polynomial.legendre.leggauss(48)
    h = (r+1)/2
    z = h**3/2
    mass = .75*weight*h*h
    return np.r_[t/(1+t), z, 1-z], np.r_[mass, mass]


def loss(b, a, t):
    d = a.reshape(-1, a.shape[-1])/np.sqrt(2)
    return sum(sq(y @ x - d) + t*sq(adj(y) @ d - x) for x, y in zip(a, b))


def optimum(a, z, mass):
    d = a.reshape(-1, a.shape[-1])/np.sqrt(2)
    v, V = row_basis(d)
    bs = []
    for x in a:
        u, U = row_basis(x)
        den = (1-z[:, None, None])*u + z[:, None, None]*v[:, None]
        b = V @ ((adj(V) @ d @ adj(x) @ U) / den) @ adj(U)
        bs.append(b)
        t = z[0]/(1-z[0])
        check("normal", b[0] @ x @ adj(x) + t*d @ adj(d) @ b[0] - (1+t)*d @ adj(x), True)
        check("order", np.linalg.eigvalsh((b[0] @ x) @ adj(b[0] @ x) - 8*d @ adj(d)))
        check("B", np.linalg.norm(b[0], 2)-2)
    costs = loss(bs, a, z/(1-z))
    return [b[0] for b in bs], costs[0], costs[1:] @ mass


def simulator(b):
    # The blocks have x_i=0,1. The flip already acts on the left.
    return np.stack([adj(b[1]) @ b[0], adj(b[0]) @ b[1]])


def entropy(w):
    e = np.linalg.eigvalsh(w @ adj(w))
    positive = e[e > 0]
    return -positive @ np.log(positive)


def audit_bits(n, d, length, law, a, t):
    x, gates, oracles, _, w = circuit(n, 2, d, length)
    count = len(x)
    ids = np.arange(count)
    all_bits = count-1
    flip = [ids ^ (1 << i) for i in range(n)]
    eig, vec = np.linalg.eigh(sum(e[flip[i]] for i, e in enumerate(effects(w, n))))
    mu = np.ones(count)
    if law == "correlated":
        mu = np.exp(.8*rng.standard_normal(count) + (x[:, 0] == x[:, 1]))
    elif law == "event":
        mu = (eig[:, -1] >= np.median(eig[:, -1])).astype(float)
    elif law == "parity":
        mu = (x.sum(axis=1) % 2 == 0).astype(float)
    mu /= mu.sum()
    kappa = n*log2 + mu[mu > 0] @ np.log(mu[mu > 0])
    start = (np.sqrt(mu)*np.exp(2j*np.pi*rng.random(count)))[:, None]*vec[:, :, -1]
    branch = apply(gates[0], start)
    pre, post = [], []
    for op, gate in zip(oracles, gates[1:]):
        pre.append(branch)
        post.append(apply(op, branch))
        branch = apply(gate, post[-1])
    out = branch
    psi = np.hstack((start/np.sqrt(2), np.hstack(pre + post)/np.sqrt(4*length)))
    check("history", np.sum(abs(psi)**2, axis=1)-mu, True)
    addr = np.r_[np.full(d, -1), np.tile(np.repeat(np.arange(n+1), 2), 2*length)]
    entry = addr == -1
    each = [addr == j for j in range(n)]
    z, mass = nodes(t)
    prob = 1.5*a
    average = np.zeros((n, count, count), complex)
    entry_rhs = np.zeros(n)
    comm_rhs = np.zeros((n, length, n))
    info_total = np.zeros(3)
    sets = []

    def groups(hidden):
        keys = ids & (all_bits ^ hidden)
        return [ids[keys == v] for v in np.unique(keys)]

    def S(hidden, cols):
        return sum(entropy(psi[np.ix_(rows, cols)]) for rows in groups(hidden))

    def H(hidden, i, cols):
        # Preserve the branch weights after revealing the outside bits.
        return S(hidden ^ (1 << i), cols) - S(hidden, cols)

    def partition(k):
        selected = [each[j] for j in range(n) if k >> j & 1]
        return selected + [~np.isin(addr, [j for j in range(n) if k >> j & 1])]

    def pinching_loss(k, blocks):
        return (sum(S(0, p)-S(k, p) for p in blocks)
                - S(0, np.ones(len(addr), bool)) + S(k, np.ones(len(addr), bool)))

    def commutators(m):
        return np.array([apply(op, m @ u)-m @ v for op, u, v in zip(oracles, pre, post)])

    def locations(c):
        return np.stack([sq(c[:, :, 2*j:2*j+2]) for j in range(n)], axis=-1)

    # Integrate the polynomial in p for every hidden subset.
    for k in range(count):
        chosen = [i for i in range(n) if k >> i & 1]
        size = len(chosen)
        weight = sum((-1)**r * comb(n-size, r) * a**(size+r)
                     * (2**(size+r+1)-1)/(size+r+1) for r in range(n-size+1))
        sets.append(weight)
        cols = partition(k)
        halves = [entry, ~entry]
        full = np.ones(len(addr), bool)
        deficit = 0.
        for i in chosen:
            h = H(k, i, full)
            losses = [sum(H(k, i, p) for p in blocks)-h for blocks in (halves, cols)]
            for delta, blocks, smaller in zip(losses, (halves, cols), (halves, partition(k ^ (1 << i)))):
                check("pinch", -delta)
                check("deletion", delta - pinching_loss(k, blocks)
                      + pinching_loss(k ^ (1 << i), smaller))
            deficit += .5*log2-H(k, i, entry)
            m = np.zeros_like(average[0])
            budgets = np.zeros(n)
            totals = np.zeros(4)
            reveal = np.zeros(n)
            for group in groups(k):
                zero = group[x[group, i] == 0]
                pair = np.stack([zero, flip[i][zero]])
                amp = psi[pair]
                b, value, integral = optimum(amp, z, mass)
                glob = simulator(b)
                for indices, matrix in zip(pair, glob):
                    m[np.ix_(indices, indices)] = matrix
                totals[0] += integral
                for num, blocks in enumerate((halves, cols), 1):
                    block_sum = 0.
                    for idx, p in enumerate(blocks):
                        part = amp[:, :, p]
                        c, val, integ = optimum(part, z, mass)
                        block_sum += val
                        totals[num] += integ
                        gap = loss(b, part, t)-val
                        check("pinching_cost", -gap)
                        local = simulator(c)
                        check("switch", sq((glob-local) @ part).sum()-16*gap)
                        if num == 1 and idx == 0:
                            totals[3] += integ
                            check("entry", sq((glob @ part)[::-1]-part).sum()-8*loss(b, part, t))
                        if num != 2 or idx == size or chosen[idx] == i:
                            continue
                        j = chosen[idx]
                        restricted = np.zeros_like(local)
                        split = 0.
                        for bit in range(2):
                            r = np.where(x[zero, j] == bit)[0]
                            sub, val2, int2 = optimum(part[:, r], z, mass)
                            restricted[:, r[:, None], r] = simulator(sub)
                            split += val2
                            reveal[j] += int2
                        reveal[j] -= integ
                        check("reveal_cost", val-split)
                        check("switch", sq((local-restricted) @ part).sum()-16*(split-val))
                        budgets[j] += 2*sq((glob-restricted) @ part).sum()
                        check("two_switches", 2*sq((glob-restricted) @ part).sum()-64*(gap+split-val))
                    check("block_cost", block_sum-value)
            check("entropy_integral", totals - [log2-h, log2-h-losses[0],
                  log2-h-losses[1], .5*log2-H(k, i, entry)], True)
            for j in chosen:
                if i == j:
                    continue
                cmi = H(k, i, each[j])-H(k ^ (1 << j), i, each[j])
                check("cmi", -cmi)
                check("posterior", reveal[j]-cmi, True)
                check("cmi_chain", cmi-H(k, j, each[j])+H(k ^ (1 << i), j, each[j]), True)
            info_total += weight*np.array([*losses, reveal.sum()])
            check("support", m * ((ids[:, None] ^ ids) & ((all_bits ^ k) | (1 << i))), True)
            check("M", np.linalg.norm(m, 2)-4)
            com = locations(commutators(m))
            check("commutator", com.sum(axis=0)/(4*length)-budgets)
            average[i] += weight*m/prob
            entry_rhs[i] += weight*sq(m @ start-start[flip[i]])/prob
            comm_rhs[i] += weight*com/prob
        check("deficit", 2*deficit-kappa-log(d))
    check("probability", sum(sets)-1, True)
    check("information", info_total - [2*log2, 4*a*log(np.e*n/(2*a)), 4*a*log2])
    terminal = direct = 0.
    actual = 0.
    for i, m in enumerate(average):
        check("Jensen", sq(m @ start-start[flip[i]])-entry_rhs[i])
        costs = locations(commutators(m))
        check("sparsity_gain", costs-(14*a/9)*comm_rhs[i])
        actual += costs.sum()
        check("telescoping", sq(apply(w, m @ start)-m @ out)-length*costs.sum())
        terminal += sq((m @ out)[:, 2*i:2*i+2])
        direct += sq(apply(w, start[flip[i]])[:, 2*i:2*i+2])
    check("terminal", terminal-16)
    check("flip", direct-mu @ eig[:, -1], True)
    check("three_terms", direct-3*(terminal+entry_rhs.sum()+length*actual))
    print(f"{law} n={n} d={d} L={length} a={a} t={t} Z={direct:.7g} "
          f"comm={actual:.7g} before_gain={comm_rhs.sum():.7g} info={info_total}")


def audit_labels():
    n = 3
    d = 2
    length = 3
    x, _, _, prefixes, w = circuit(n, n, d, length)
    ids = np.arange(len(x))
    powers = n**np.arange(n)
    rewrite = np.stack([ids[:, None] + (np.arange(n)-x[:, [i]])*powers[i] for i in range(n)])

    def address(block):
        return sum(e[rewrite[i]].mean(axis=1) for i, e in enumerate(effects(block, n)))

    # Keep coincident labels in both conditional averages.
    r = address(w)
    meas = effects(w, n)
    conditional = np.zeros((len(x), 2**n, d, d), complex)
    moments = np.zeros(4)
    orders = np.array([1., 1.25, 2., 7.5])
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    for nums in product(range(n), repeat=2*n):
        pairs = np.array(nums).reshape(n, 2)
        table = pairs[np.arange(n), bits] @ powers
        b = sum(meas[i, table[np.arange(2**n) ^ (1 << i)]] for i in range(n))
        conditional[table, np.arange(2**n)] += b/len(x)
        moments += (np.linalg.eigvalsh(b)[:, -1, None]**orders).mean(axis=0) / n**(2*n)
    check("conditional_R", conditional-r[:, None], True)
    check("convexity", (np.linalg.eigvalsh(r)[:, -1, None]**orders).mean(axis=0)-moments)
    delta = w[rewrite]-w[None, :, None]
    A = (adj(delta) @ delta).sum(axis=0)
    C = -adj(w)[:, None] @ delta.sum(axis=0)
    check("isometric_response", A-C-adj(C), True)
    check("contraction", np.linalg.eigvalsh(A)-4*length**2)
    rs = [address(prefix) for prefix in prefixes]
    check("R_to_C", np.linalg.eigvalsh((adj(C) @ C).mean(axis=1)-4*length*sum(rs)))
    # One query leaves two readable dimensions and an inaccessible environment.
    _, _, _, _, f = circuit(n, n, 1, 1)
    f = f.reshape(len(ids), d, -1)

    def mean_row(v, i):
        return v[rewrite[i]].mean(axis=1)

    def center(v, i):
        return v-mean_row(v, i)

    def diag(v, i):
        return v[ids, x[:, i]]

    def on_equal(v, i, j):
        return v*(x[:, i] == x[:, j])[:, None, None]

    J = J2 = J0 = record = revisit = comm = old = new = 0.
    for i in range(n):
        q = center(f, i)
        b = diag(mean_row(A, i), i)
        record += np.sum(np.conj(q)*(b @ q)).real/len(ids)
        for j in range(n):
            resampled = diag(mean_row(delta[j], i), i)
            J0 += sq(resampled @ q).mean()
            if i == j:
                continue
            single = diag(delta[j], i)
            J += sq(single @ q).mean()
            revisit += sq((single-resampled) @ q).mean()
            y = np.arange(n)
            double = delta[j, rewrite[i], y] - delta[j]
            J2 += sq(double @ f[:, None]).mean()
            p0 = on_equal(center(center(f, i), j), i, j)
            p1 = on_equal(center(center(w @ f, i), j), i, j)
            old += sq(p0).mean()
            new += sq(p1).mean()
            comm += sq(p1-w @ p0).mean()
    check("record", J0-record)
    check("revisit", J-2*(J0+revisit))
    check("block", np.sqrt(n*comm)-2*np.sqrt(J)-np.sqrt(J2))
    check("amplitude", np.sqrt(new)-np.sqrt(old)-np.sqrt(comm))
    print(f"labels n={n} tables={len(x)} pairs_times_bits={n**(2*n)*2**n} "
          f"J={J:.9g} J2={J2:.9g} J0={J0:.9g} record={record:.9g} comm={comm:.9g}")


if __name__ == "__main__":
    audit_bits(3, 2, 2, "correlated", .25, 1.)
    audit_bits(4, 1, 3, "event", .125, 1.43)
    audit_bits(4, 2, 3, "uniform", .2, 2.)
    audit_bits(3, 2, 2, "parity", .1, 1.1)
    audit_labels()
    print("max residuals or positive violations", errors)
