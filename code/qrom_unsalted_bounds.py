"""Recompute the eight B1 table bounds and check the one-output BIP 143 masks."""

from collections import Counter
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from hashlib import sha256
from math import comb, isqrt


# Exact inputs for the 422 level-80 example in the paper.
U, V = 2**256, 2**160
GROUP_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
N, H = 113, 8
W, R = 2**28, 2**29 * (2**31 - 1)  # One window, hence n = W and omega = W/R.
SQRT_SCALE = 2**400

# Column order in the paper: fixed arbitrary, fixed first, adaptive arbitrary,
# adaptive first. These strings are used only for comparison and reporting.
PAPER_ROWS = {
    20: ("0.00146486", "5.45702e-12", "0.00150248", "2.40706e-7"),
    32: ("1", "9.15529e-5", "1", "1.01136e-4"),
}


def upper_sqrt(value):
    """Smallest multiple of 2**-400 whose square is at least value."""
    value = Fraction(value)
    numerator = value.numerator * SQRT_SCALE**2
    root = isqrt(numerator // value.denominator)
    if root * root * value.denominator < numerator:
        root += 1
    return Fraction(root, SQRT_SCALE)


def decimal_upper(value):
    """Display a positive rational rounded up to 16 significant digits."""
    with localcontext() as ctx:
        ctx.prec = 16
        ctx.rounding = ROUND_CEILING
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def table_bounds(log_queries):
    queries = 2**log_queries
    t = 2 * queries + H  # Q_H = Q
    budget = queries + N + (2 * H + 8) * W + 9 * H + 13

    delta = Fraction(U - GROUP_ORDER, GROUP_ORDER)
    f_h = (1 + (2 ** (H + 1) - 1) * delta) / (1 + delta) ** (H + 1)
    alpha = f_h * Fraction(U, GROUP_ORDER) ** H / 2**80 + Fraction(1, 2**100)
    gamma = Fraction(1, 2**197)
    root_six = upper_sqrt(6)
    commitment = comb(N, 2) * (Fraction(1, U) + Fraction(1, V)) + (
        (root_six * (t + 1) + 1) * upper_sqrt(Fraction(N, V))
        + (2 * t + 1) * upper_sqrt(gamma)
    ) ** 2
    collision = 8 * ((budget + 2) * upper_sqrt(budget + 1) + 1) ** 2 / U
    switch = Fraction(128 * budget**3, U)
    common = commitment + collision + switch
    v = (root_six * (queries + 3) + 1) ** 2 * alpha
    surcharge = 2 * 16 * upper_sqrt(Fraction(W, R))

    # Use theta_bar <= 1. Fixed payments use kv for every pre-query split.
    fixed = [common + k * v for k in (W, 1)]
    adaptive = [common + (upper_sqrt(k * v) + surcharge) ** 2 for k in (W, 1)]
    return [min(Fraction(1), bound) for bound in fixed + adaptive]


def check_table():
    policies = ("fixed/any", "fixed/first", "adaptive/any", "adaptive/first")
    print("log2(Q)  payment/picker   computed upper bound     paper upper bound")
    for log_queries, published in PAPER_ROWS.items():
        bounds = table_bounds(log_queries)
        for policy, bound, entry in zip(policies, bounds, published, strict=True):
            printed = Fraction(entry)
            # Two entries were printed one unit above the usual upward
            # rounding. Check both their direction and their precision.
            unit = Fraction(10) ** Decimal(entry).as_tuple().exponent
            if not bound <= printed < bound + 2 * unit or (printed == 1 and bound != 1):
                raise ValueError(f"table mismatch for 2^{log_queries} {policy}: {entry}")
            print(f"{log_queries:7}  {policy:14}  {decimal_upper(bound):23}  {entry}")
    print("Table entries verified: 8/8")


def double_sha256(data):
    return sha256(sha256(data).digest()).digest()


def check_sighash_bytes():
    # A single input at index zero and one serialized P2SH CTxOut.
    outpoint = bytes(range(32)) + (0).to_bytes(4, "little")
    sequence = (0xFFFFFFFE).to_bytes(4, "little")
    script_pubkey = b"\xa9\x14" + bytes(range(20)) + b"\x87"
    output = (1).to_bytes(8, "little") + bytes([len(script_pubkey)]) + script_pubkey
    outputs = [output]
    prev, seq = double_sha256(outpoint), double_sha256(sequence)
    full = double_sha256(b"".join(outputs))  # No output-count prefix in BIP 143.
    zero = bytes(32)
    if len(output) != 32 or len({prev, seq, full, zero}) != 4:
        raise ValueError("invalid or indistinguishable test fields")

    # The theorem's reduced header: each entry keeps the original digest
    # or uses zero. Rows correspond to ANYONECANPAY off/on.
    masks = {
        False: {"other": (prev, seq, full), "none": (prev, zero, zero),
                "single": (prev, zero, full)},
        True: {"other": (zero, zero, full), "none": (zero, zero, zero),
               "single": (zero, zero, full)},
    }
    counts = Counter()
    suffixes = set()
    for flag in range(256):
        acp = bool(flag & 0x80)
        base = flag & 0x1F
        kind = {2: "none", 3: "single"}.get(base, "other")

        # BIP 143 selects one output by input index for SINGLE.
        # Evaluate that serialization separately from the all-outputs path.
        hash_outputs = zero
        if base == 3:
            hash_outputs = double_sha256(outputs[0])
        elif base != 2:
            hash_outputs = double_sha256(b"".join(outputs))
        fields = (zero if acp else prev, zero if acp or base in (2, 3) else seq,
                  hash_outputs)
        if fields != masks[acp][kind]:
            raise ValueError(f"incorrect header fields for sighash {flag:#04x}")
        suffix = flag.to_bytes(4, "little")
        if suffix != bytes([flag, 0, 0, 0]) or suffix in suffixes:
            raise ValueError(f"incorrect or repeated final word for sighash {flag:#04x}")
        suffixes.add(suffix)
        counts[acp, kind] += 1

    for acp in (False, True):
        totals = tuple(counts[acp, kind] for kind in ("other", "none", "single"))
        if totals != (120, 4, 4):
            raise ValueError(f"unexpected branch counts for ANYONECANPAY={acp}: {totals}")
        print(f"ANYONECANPAY={int(acp)}: ordinary={totals[0]} NONE={totals[1]} SINGLE={totals[2]}")
    print(f"Sighash bytes verified: {len(suffixes)}/256; 255 final words differ from le32(1)")


if __name__ == "__main__":
    check_table()
    check_sighash_bytes()
