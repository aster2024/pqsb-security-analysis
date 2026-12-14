Numerical certificates for the 422 signing window

Run the following commands in this directory with Python 3.10 or later
and mpmath 1.3.0. Leave assertions enabled. The two programs import
prefix_tradeoff.py from this directory. They use integer arithmetic,
fractions and 60-decimal-digit interval arithmetic. The displayed decimal
diagnostics are approximations. The assertions compare enclosures or
exact fractions before formatting.

    python3 -B prefix_walk.py
    python3 -B prefix_spectrum.py

prefix_walk.py checks the single-sector walk in Theorem 15 and the level-80
walk in Theorem 19. It evaluates all prefix lengths from 0 through 52 for
each interior, prints the seven interior rows of Table 8 in LaTeX, and
checks both budget crossings in Table 9 against the preceding integer
budgets. Floating point proposes an odd amplification count. The proof uses
the chosen integer and checks the resulting inequalities by intervals. Its
27-bit calculation checks the general formula in Theorem 17 and its
implication for the private test at that precision.

For the stronger level-80 results, run the following from this directory.

    python3 -B prefix_rational.py
    python3 -B prefix_weighted.py
    python3 -B prefix_wide.py
    python3 -B prefix_compression.py
    python3 -B prefix_fullwin.py
    python3 -B prefix_b32_upper.py
    python3 -B prefix_orthant_walk.py
    python3 -B prefix_acoustic_walk.py
    python3 -B prefix_ideal_cipher.py
    python3 -B prefix_postsalt.py
    python3 -B prefix_resources.py

Keep assertions enabled. The assertions use unformatted enclosures or exact
rational numbers.

prefix_rational.py computes the level-set and Cauchy--Schwarz bounds in
Theorem 17A using fractions and a directed 2^-512 square-root grid.
It also checks a looser conservative win bound from Theorem 16.

prefix_weighted.py uses 80 decimal digits for both interval and scalar
contexts in one process. It checks Theorem 16C, Corollary 16D, Lemma 16E,
Theorems 17A and 17B, Proposition 17C, Corollary 18 and Lemmas 24 and 25.
It checks the two integer budgets and their successors, evaluates 1034
count pieces, and prints the coverage bounds for 27 through 32 bits in
Table 8. At 26 bits the table uses the 27-bit upper bound. Discarding the
last public bit simulates that experiment. The weighted cost at 32 bits
bounds the specified upper-bound formula from below.

prefix_wide.py checks Theorem 19A with a lattice-point count and 90-digit
interval arithmetic. It computes the amplified sine by binary powering
of a complex number and the window probability by repeated squaring.
The lower bounds concern coverage. A useful mark can depend on a hidden
tail, whereas the nomination rule must act before disclosure.

prefix_compression.py checks the block counts, Proposition 19J, and the
single-query drift baseline for the 2686-byte script in the random
compression-function model, using fractions with outward rounding on a
2^-512 grid. The cold cost is specific to the stated walk with retained
workspace.

prefix_fullwin.py checks Lemma 16F and Theorem 16G using 80-digit interval
arithmetic and an independent standard-library rational check on a 2^-512
outward grid. It certifies the level-80 outsourced win upper bounds at 52
public bits for the private 88-bit conservative signer and the full-scalar
signer, together with both exact integer pre-salt cutoffs P_max.

prefix_b32_upper.py checks Theorem 17D and Proposition 17E in 80-digit
interval arithmetic (using up to 4 CPU workers). It certifies the tightened
exact-weight integrated upper bounds at 31 and 32 bits via dyadic Walsh
operator bounds and an explicit 30-row rational threshold table across the
1034 count pieces, the unconditional slice readout constant below 0.7165 for
b >= 31 (below 0.7170 for b >= 27), the single-row Hermitian progress-
operator barrier at 32 bits, its unimodality and exact integer crossing
range across [L_*, |V|] and [l_*, h_*], and the 12,000-draw uniform
rejection-sampling estimate on V.

prefix_orthant_walk.py checks Proposition 19B, Lemma 19C, and Theorem 19D
using exact integer arithmetic, numpy finite-matrix checks, and 90-digit
interval arithmetic. It certifies the closed-form single-list ceiling at
32 bits and the K=32 concentric-shell L^2-orthant walk lower bounds for 27
through 34 public bits in Table 10.

prefix_acoustic_walk.py checks Proposition 19E, Lemmas 19F and 19G,
Theorem 19H, and Proposition 19I (together with the improved full-scalar
coverage and device-win bound in Theorem 15) using numpy/scipy finite-matrix
checks and 120-digit interval arithmetic. It certifies the 308-dimensional
oracle-independent five-factor reflection circuit, the zero-query Dirichlet
dummy chain Schur dispersion and sqrt(R_1) telescoping Riesz overlap, the
odd-extended half-line sine-transform moments and Yukawa cross-term bound,
the exact conditional crossing window at 32 public bits, the unconditional
32-sector acoustic bipartite walk lower bounds for 27 through 34 and 52
public bits, and the zero-loss ideal and Belovs crossing windows for this
walk family.

prefix_ideal_cipher.py uses only the standard library with exact fractions
and outward rounding on a 2^-512 grid. It checks Theorems 19K and 19L,
including the common whole-row coverage bounds for the random compression
function and the bidirectional ideal cipher with eight-word modular
feed-forward, the wordwise modular outer spectral bound, the ideal-cipher
lower-bound transfer at P, 6P, and P_cold, the two-coordinate readout
non-inclusion example, and the two slotwise readout upper bounds.

prefix_postsalt.py uses only the standard library (exact fractions on a
2^-512 outward grid and 560-bit directed fixed-point interval arithmetic).
It checks Theorems 19M, 19N, 19P, and 19Q and Proposition 19O, including
800-byte commitment domain disjointness, level-80 post-salt prefix release
at W in {2^28, 2^30, 1107732586, 2^32}, late-leakage and pre-test abort
bounds, completeness-free Any-pass short-prefix bounds and batch overflow
tails through b = 29, and the level-88 256.25x search ratio, 1034-piece
shared-outer-table spectral bounds at cutoff 2^41, W = 2^38 Any-pass
expansion, and online query ceilings.

prefix_resources.py uses only the standard library (exact integer/rational
arithmetic on a 2^-512 outward square-root grid and finite-matrix singular
value checks). It reproduces Section 11 (Proposition 19R, Lemma 19S,
Theorem 19T, and Tables 12A--12D), including FIPS 180-4 reversible SHA-256
gate counts and level-80/level-88 pre-salt totals, 1-year hardware scaling
and matched-regime comparisons against Shor's algorithm on secp256k1, the
un-trimmed chunked coherent walk bounds on [l_*, h_*], heuristic trimmed-list
estimates, matrix verification of Lemma 19S, and strictly upward-rounded
10-minute post-broadcast online forgery bounds.

The eleven programs above use the count bounds of Theorem 8 as inputs.

prefix_spectrum.py checks the upper endpoint in Theorem 16 and the SDP
bounds in Proposition 16A. It computes the exceptional contribution,
enumerates the rank factors, checks both cosine means against direct
summation at every small frequency and evaluates all 1034 count pieces.
It also checks the two reference points and all 241920 arrangements
of the group in Proposition 16B. The limiting argument is in Appendix D.

The walk and spectrum calculations use the sums in Table 6. To verify the
refined counting receipts, Proposition 8A, and both three-arrangement
counterexamples from the supplied records in prefix_count/, run

    python3 -B prefix_count/combine.py

To reconstruct the rank-one baseline [l_1, h_1] and test all 154 rank-one
witnesses, run

    python3 -IB prefix_combine.py

The commands for compiling and replaying the full counting programs are in
prefix_count/README and Appendix B.
check_walk_level80.py supplies the four segmented rows of Table 7.
prefix_tradeoff.py and prefix_binomial.py supply the general upper
formulas and the level-88 walk. Their level-80 walk output uses the
width-500 sine packet and the wider count interval. For the width-3350
squared-sine packet use prefix_walk.py. The 1024-piece calculation in
prefix_gap.py uses the simpler matrix family of Lemma 22. For the
shared-table bound with occupancy weight use prefix_spectrum.py.
