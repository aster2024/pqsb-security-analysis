# Reproducing the finite calculations

Run the commands in Bash from the directory containing `main.tex` unless indicated otherwise. The 48 chapter scripts and the additional tradeoff calculation run on the CPU. Keep the directory structure intact. Scripts in Chapters 6 and 8 read `parts/ch06.tex` and `parts/ch08.tex`, respectively.

The calculations use Python 3.10.19 or 3.12.3 with assertions enabled, NumPy 1.26.4 and SciPy 1.15.2. Chapters 10 and 11 also use mpmath 1.3.0. Chapters 2 and 4 use only the Python standard library. Other library versions may change the last few digits of floating-point results and the iteration counts.

Run this setup once to limit each numerical library to one thread. Run the remaining commands in order in the same shell. Each Python process has a 600-second time limit.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Chapter 2. Classical lists before a random disclosure

For Theorem 2.14 (Appendix 2.E), `four_rows.py` enumerates all 16 equally weighted four-row tables. It checks the 16 deterministic classical decoders that stay inside the requested group and all 256 decoders when either address may be outside that group. The encoder chooses one message per table before either of the two equally likely disclosures. Both searches give 22 successful answers out of 32. For the computational and Hadamard measurements, exact top eigenvalues give the mean (10 + √2)/16. The theorem proves optimality over all measurements.

```bash
timeout 600s nice -n 19 python3 -I -B code/part1_ch02_advice/four_rows.py
```

## Chapter 3. Quantum memory under progressive revelation

For Theorem 3.1, Proposition 3.4 and Appendix 3.C, `verify.py` uses integer and rational arithmetic. It checks all 4,096 intervals of the continuous estimate, with a largest upper bound of 0.050862237906758034 (rounded). The reciprocal success factor is 8091157445537500/82835207589699, below 98. The rotation test checks 108 coherence identities on 36 inputs. The script also prints lower bounds for the sharpness example at eight budgets, exact values for one to three fully read rows and the limiting ratio for the specified sparse circuit. The last interval concerns that circuit on its chosen allocation.

```bash
timeout 600s nice -n 19 python3 -I -B code/part1_ch03_progressive_revelation/verify.py
```

Appendix 3.D reports the finite calculations. The first four scripts below check conditional norms, record updates, sparse updates and disclosure times. Randomized calculations use fixed seeds.

| Script | Results |
| --- | --- |
| `transcripts.py` | Checks 800 conditional norms across four graphs. The maximum ratios of norm to bound are 0.16404183, 0.17810541, 0.16197089 and 0.13842413, respectively. The maximum residual over 54,000 coordinates is 1.665 × 10⁻¹⁶. |
| `records.py` | Verifies the rational bounds at parameter 1/512. At 1/32, the 864 normalized increments range from 0.9996893853 to 1.0000000009. |
| `sparse.py` | Checks 2,400 pairs of reflections, 26,602 branches and 32,906 contiguous partitions. The minimum of 703 usable-slot probabilities is 1/16. |
| `timing.py` | Verifies the late and early disclosure bounds with integer arithmetic and prints the four fractions in the text. The two runs take 280 and 400 iterations and check 68 and 94 matrices, respectively. |
| `trees.py` | Generates 465 initial instances and 3 high-precision instances in groups. Checks the Gram matrices, feasibility and objective values for each instance and writes JSON lines to standard output. |
| `summary.py` | Reads all groups from `trees.py` and prints seven rows of intervals, the maximum residual (about 1.3931 × 10⁻¹²) and counts of runs that reached the iteration limit. |

```bash
timeout 600s nice -n 19 python3 -I code/part1_ch03_progressive_revelation/transcripts.py
timeout 600s nice -n 19 python3 -I code/part1_ch03_progressive_revelation/records.py
timeout 600s nice -n 19 python3 -I code/part1_ch03_progressive_revelation/sparse.py
timeout 600s nice -n 19 python3 -I code/part1_ch03_progressive_revelation/timing.py
```

Run the pipeline as a unit. It sends all 15 groups to `summary.py`, which waits for standard input when run alone.

```bash
for g in cal bin tree many four{0..7} split stress refine
do
  timeout 600s nice -n 19 python3 -I code/part1_ch03_progressive_revelation/trees.py "$g" || exit 1
done | timeout 600s nice -n 19 python3 -I code/part1_ch03_progressive_revelation/summary.py
```

The message `at iteration limit above tolerance` means that the interval was still wider than the tolerance at the last iteration. The manuscript retains these intervals. In the initial runs, this occurred for Q on binary trees (16/50), Vcoh on four-letter trees (22/32) and Vcoh in the disclosure timing tests (3/6). In the high-precision runs, 2/3 of the Vcoh instances reached the limit above tolerance.

## Chapter 4. Selection and delayed reprogramming

Appendix 4.F uses only the Python standard library.

| Script | Results |
| --- | --- |
| `checks.py` | Checks 6,846 scan atoms and 1,056 deletion coefficients. The witness event has a probability gap of 7/120 at N = 2 and 124928385/1509294488 at N = 3. Prints the stopping-time table for n = 32, 256, 2048 and 16384. |

```bash
timeout 600s nice -n 19 python3 -I code/part1_ch04_selection/checks.py
```

To export the table as LaTeX, pass a new filename to `--latex`. This command writes the table to a temporary directory.

```bash
out=$(mktemp -d /tmp/stopping.XXXXXXXX)
timeout 600s nice -n 19 python3 -I code/part1_ch04_selection/checks.py --latex "$out/stopping-table.tex"
```

## Chapter 5. Search on hash chains and graphs

Table 5.1 and Appendix 5.C report these results.

| Script | Results |
| --- | --- |
| `check_finite.py` | Enumerates 19,683 tables and checks 124 Walsh averages. For alphabet sizes 2, 4 and 8, the script checks 22,372, 4,536 and 35,560 matrix blocks, respectively. |
| `check_extensions.py` | Checks 640,000 pairs of output vectors and response maps, 1,822 sink blocks and four sets of Walsh deviations. |
| `check_concentration.py` | Checks 2,032 Walsh comparisons, 23,280 refinement and amplification cases and 37,794 ordered lists. The endpoint coefficients are 4/27 and 8/27. |
| `check_curve.py` | Prints all five rows of Table 5.1. At λ = 6, the optimal list fraction is 0.2894730967 and the collision coefficient is 0.2670354095. Also checks 4,096 lists and two sets of walks. |
| `check_dag.py` | Makes 738 comparisons across 8 graphs using 136 rows and 18 topological orders. Computes finite-query ratios for g from 1 to 5. |
| `tables.py` | Prints all 17 rows of the last three tables in Appendix 5.C (8, 5 and 4 rows, respectively). |

```bash
timeout 600s nice -n 19 python3 -I code/part2_ch05_hash_graphs/check_finite.py
timeout 600s nice -n 19 python3 -I code/part2_ch05_hash_graphs/check_extensions.py
timeout 600s nice -n 19 python3 -I code/part2_ch05_hash_graphs/check_concentration.py
timeout 600s nice -n 19 python3 -I code/part2_ch05_hash_graphs/check_curve.py
timeout 600s nice -n 19 python3 -I code/part2_ch05_hash_graphs/check_dag.py
timeout 600s nice -n 19 python3 -I code/part2_ch05_hash_graphs/tables.py
```

## Chapter 6. Cumulative memory on hash graphs

Appendix 6.E summarizes these calculations.

| Script | Results |
| --- | --- |
| `paths.py` | Checks 46,656 sequences and 1,119,744 demand conditions. Across 340 graphs, 208,122 of 225,394 ordered demand pairs cover the entire row. Also checks 48 signed cross terms. |
| `bounds.py` | Finds 40,226 changes of strict majority among 358,052 frequency pairs. The maximum rounded product over 1,184 interpolation nodes is 1.99005243251. |
| `collision.py` | Checks 65,536 assignments, 256 fibers, a uniform success probability of 5/12 and 511 deletion cases. Compares all nine rows of collision probabilities for N from 2 to 65,536 with the manuscript. |
| `disclosure.py` | Checks 131,072 choices of corrections, 6,408 active sets and 512 parallel matrices. The second moment at eight time points follows 1 + 3t² and ends at 4,801. |
| `operators.py` | Checks norm and commutator bounds for 68 scalar contractions under linear, pre-disclosure and post-disclosure weights. The tolerance for matrix inequalities is 10⁻¹⁰. |

```bash
timeout 600s nice -n 19 python3 -I code/part2_ch06_cumulative_memory/paths.py
timeout 600s nice -n 19 python3 -I code/part2_ch06_cumulative_memory/bounds.py
timeout 600s nice -n 19 python3 -I code/part2_ch06_cumulative_memory/collision.py
timeout 600s nice -n 19 python3 -I code/part2_ch06_cumulative_memory/disclosure.py
timeout 600s nice -n 19 python3 -I code/part2_ch06_cumulative_memory/operators.py
```

## Tradeoff calculations for Chapters 7 and 8

Run this command from `code/` with Python 3.10 or later and assertions enabled. The script uses the standard library and reads no files.

```bash
timeout 30s nice -n 19 python3 -I -B tradeoffs.py
```

The script prints the five rows of the breakpoint table in Section 7.18. It compares the rational recurrence with the closed forms at 120 positive depths, checks the two block balances and computes each crossing with the next depth. It also checks the endpoint powers for arities 2 through 40 and the triple collision construction at 302 rational query exponents. The compression calculation tests 1,024 combinations of a three-row table, a distinguished label and a multiplicity threshold. The path calculation uses all 16 binary tables on four addresses, with 15 nonempty address sets and 12 choices of a pair and a deleted row per table.

## Chapter 7. Collision finding and element distinctness

Appendix 7.G reports the finite calculations. The marked-pair calculation for Appendix 7.A and the two address moment checks use NumPy. The other checks in that appendix use rational and integer arithmetic.

The following four scripts can run independently. The address calculations concern Theorem 7.46 and Appendix 7.E. The path calculations concern Section 7.16 and Appendix 7.F.

| Script | Calculation |
| --- | --- |
| `check_matrix.py` | Uses seed 103 for 48 matrix pairs. Checks the normal equations, squared loss, entropy integral, operator order and changes of minimizer, with tolerance 1e-9. |
| `independent_check.py` | Uses seed 20261213. Solves in the row spaces, integrates the residuals and tests four Boolean circuits over 48 subsets, 88 choices of a subset and one hidden index, and 120 choices with two ordered hidden indices. Tests the conditional resampling identity over 27 ternary tables and 5,832 candidate and bit choices. Tolerance 2e-8. |
| `check_signed.py` | Enumerates all 27 three-row tables, six ordered pairs per table and three replacement labels. Counts visits directly and finds Z1 = 104320/1594323 and Z2 = 8672/1594323. The four-query identities also apply when T exceeds N. |
| `audit_signed.py` | Uses integer amplitudes and interpolation to check the same identities on the three-row circuit and on all 256 four-row tables, with 12 ordered pairs and four replacements. The four-row values are Z1 = 3/16, Z2 = -9/64 and Xi = 3/32. The script also evaluates the example of Proposition 7.52 at m = r = 2, 4 for each of u = 0, 1/2, 1. |

```bash
timeout 600s nice -n 19 python3 -I -B code/part3_ch07_collisions/check_matrix.py
timeout 600s nice -n 19 python3 -I -B code/part3_ch07_collisions/independent_check.py
timeout 600s nice -n 19 python3 -I -B code/part3_ch07_collisions/check_signed.py
timeout 600s nice -n 19 python3 -I -B code/part3_ch07_collisions/audit_signed.py
```

The remaining scripts cover the earlier identities and finite calculations in the chapter.

| Script | Results |
| --- | --- |
| `check_identities.py` | Checks four identities at two sizes. The numbers of equalities are 64, 24, 384 and 384 at the first size and 81, 18, 162 and 162 at the second. |
| `check_moments.py` | Verifies the fixed point and exponent of the second-moment recurrence. Checks 16 eigenvalues and 64 splits. Checks the exponents for separate and summed returns in the quadratic field with square root of two. The mean squared norm is 8 before averaging row b and 4 afterwards. The mean squared norm of the difference is 4/3. |
| `check_resampling.py` | Checks the resampling weights 43265127/216320000 and 82001583/432640000, squared norms at three degrees and an ordered expansion with eight terms. |
| `check_low_degree.py` | Checks 132 parameter sets and 1,530 binary patterns. At L = 16, the mass lower bound is 7/8 at each of four degrees. |
| `check_extensions.py` | Enumerates 136,905 tables across 24 parameter sets, reproduces the distribution errors 1/4, 11/27 and 13/32 and checks the partition for 18,434 combinations of schedule and length. |
| `check_labels.py` | Checks 130 combinations of type and record size. The remaining mass varies in 62 cases. |
| `check_support.py` | Checks the signed identity of Proposition 7.44 by exact row averaging and a separate support decomposition. The three values on 27, 27 and 256 equally weighted tables are 16/27, 272/81 and 75/16. |
| `check_return.py` | Simulates six queries on four rows with singleton groups and with two groups of size two. For each grouping it checks six projections, six reconstructions, and 35 triples of cut times for the extra directions and the cross term. Every residual must be below 1e-12. |
| `check_checksums.py` | Evaluates the four-table double commutator and the single commutator independently. For each of 256 assignments on A, the vectors sum to zero coordinate by coordinate. The three squared norms in Appendix 7.G are 675/1024, 675/256 and 76275/32768. The four search labels in B follow the specified construction for each assignment. |

```bash
timeout 600s nice -n 19 python3 -I code/part3_ch07_collisions/check_identities.py
timeout 600s nice -n 19 python3 -I code/part3_ch07_collisions/check_moments.py
timeout 600s nice -n 19 python3 -I code/part3_ch07_collisions/check_resampling.py
timeout 600s nice -n 19 python3 -I code/part3_ch07_collisions/check_low_degree.py
timeout 600s nice -n 19 python3 -I code/part3_ch07_collisions/check_extensions.py
timeout 600s nice -n 19 python3 -I code/part3_ch07_collisions/check_labels.py
timeout 600s nice -n 19 python3 -I -B code/part3_ch07_collisions/check_checksums.py
timeout 600s nice -n 19 python3 -I -B code/part3_ch07_collisions/check_return.py
timeout 600s nice -n 19 python3 -I -B code/part3_ch07_collisions/check_support.py
```

The following standard-library script covers the mean response and the three search constructions. It uses floating-point amplitudes and checks the group rotation formula. It enumerates the 336 binary tables of sizes 4, 6 and 8 at one and two iterations. The degree check tests the formula 2j − 1 for j iterations with an absolute threshold of 1e-7 on unnormalized Walsh coefficients. The script checks the row replacement inequality to tolerance 1e-10 and enumerates three-residue sums modulo 4, 16 and 64. The rare-set calculation uses the exact group probabilities. For each B in 2, 4, 8, 16, 32 and 64, the dictionary example samples one instance with seed B, k = B and M = 32 B². Its last two columns count the candidate contribution alone. The counting proof uses M = B⁵.

```bash
timeout 30s nice -n 19 python3 -I -B code/part3_ch07_collisions/check_responses.py
```

The permutation check for Propositions 7.70 and 7.71 uses NumPy. It enumerates all 40,320 permutations of eight labels and checks all 56 three-element input sets. For the two Fourier circuits it compares the path expansion with direct evolution on 625 and 117,649 tables. The partial trace keeps the final occupied row as an orthogonal block index. The largest eigenvalues of the projected averages are 1/24 and 1/480. The second example tests the finite projection estimate with twice the query count at most the alphabet size.

```bash
timeout 30s nice -n 19 python3 -I -B code/part3_ch07_collisions/check_symmetry.py
```

## Chapter 8. Claws, modular sums and multiple collisions

Table 8.1 and Appendix 8.F use exact arithmetic over the rationals and quadratic fields.

| Script | Results |
| --- | --- |
| `check.py` | Compares both rows of Table 8.1 with the manuscript and checks 415 partitions, 192 matching expansions, 225 Gram matrix entries and 320 inversion identities. Of 16,777,216 tables modulo 64, 15,752,961 have no solution and 1,000,188 have exactly one. |

```bash
timeout 600s nice -n 19 python3 -I code/part3_ch08_sums_and_claws/check.py
```

The batch and deletion calculations run independently with the Python standard library. The script checks the storage exponents on 5,673 pair and 3,131 triple parameter combinations by rational arithmetic, including repeated boundary points. For all 81 tables with four rows and three labels it checks 1,296 successive projections and 972 complex mask evaluations in a four-query Fourier circuit. The tolerance is 1e-12.

```bash
timeout 30s nice -n 19 python3 -I -B code/part3_ch08_sums_and_claws/check_multicollisions.py
```

The script for Theorems 8.39 and 8.41, Corollaries 8.40 and 8.42 and Proposition 8.43 checks six exponent pairs and the triple query exponent. For 2 ≤ N ≤ 159 it tests the rounded block sizes for 63,246 pair budgets and 1,477 triple budgets in the query ranges. With NumPy and seed 1209 it evolves four trajectories on all 81 tables with four rows and three labels. It checks the two deletion recurrences and two orthogonal norm identities over 1,296 updates with tolerance 1e-11. This script and the permutation check run independently of the manuscript.

```bash
timeout 30s nice -n 19 python3 -I -B code/part3_ch08_sums_and_claws/check_pair_bounds.py
```

## Chapter 9. Partial enumeration and lists of distinct hits

Appendix 9.C reports the numerical checks.

| Script | Results |
| --- | --- |
| `check.py` | Compares equation (9.2) with the primal and dual matrices for nine cases with N = 8 or 10 and 1 ≤ t ≤ N/2. The maximum absolute deviation is about 2.576 × 10⁻¹⁴. Prints 12 comparisons of enumeration costs and the value 1 − 2/π ≈ 0.363380227632. |

```bash
timeout 600s nice -n 19 python3 -I code/part4_ch09_enumeration/check.py
```

## Chapter 10. Exact enumeration and general target sets

Appendices 10.C through 10.E and 10.H describe the calculations. The integer transport test uses power 10 for the cumulative mass and rounds each window width up from 1.12 divided by the edge coupling. The proof uses real widths and rounds the total query count once. Counts of transfers refer to individual edges. Several edges can move mass in the same query.

| Script | Results |
| --- | --- |
| `verify_point.py` | Checks all 3,640 shifted laws and 16,016 level positions for 3 ≤ N ≤ 28, 1 ≤ t < N/2, 1 ≤ k ≤ t and 0 ≤ l ≤ t − k. Bounds the rational counterexample constants, then uses outward integer rounding and 909 chords for 0.49932986646 < 𝒯(0.499, 0.49895) < 0.49932986647. |
| `check_density.py` | Checks the same laws via Johnson adjacency moments. Uses 92-digit interval arithmetic for the fixed gap and covers the three continuous comparisons in 25, 279 and 11 pieces. With the sharper curvature bound, 33 chords give 0.49932986646617 < 𝒯(0.499, 0.49895) < 0.499329866467. |
| `enumeration.py` | Checks four transports with 3,200, 3,200, 70,004 and 13,211 nonzero transfers. On the 45 nontrivial slices through size 10 it compares 540 conditional compressions with the insertion chain and checks nine adversary matrices. For all 6,545 triples with 2 ≤ N ≤ 34 and 1 ≤ k ≤ t < N, it compares all 50,762 level masses with the incidence-matrix formula in (10.12) using exact rational arithmetic. This includes 13,056 zero masses. |
| `check_gamma.py` | Checks the three fixed-codimension constants, eight values of the single bias and the two-vertex coefficient 0.5086661900604996. Tests the walk for three graph sizes with eight value classes. |
| `independent_gamma.py` | Solves the compressed matrix inequalities by a log barrier with primal and dual residual checks. Tests the single-bias formula at eight biases and three graph sizes. For the two-bit law in Corollary 10.11 the numerical estimates for the list coefficient are 1.008548410156 and 1.008548410481. Checks the preparation and walk matrices, including the weighted readout when the hit and miss sets are interchanged. |

The two-bit estimates use floating-point arithmetic. Corollary 10.11 proves the strict separation analytically. The walk tests assign small artificial hit masses to the finite value classes to test the short-time dynamics.

For Theorem 10.3, `exact_partial.py` checks all 50,762 masses and 540 compressions above, 528 walk cases and six comparisons with numerical quadrature. With 45-digit interval arithmetic it covers [2⁻¹⁰, 8] by 215 intervals for the coarser curvature bound and 149 for the bound in Appendix 10.C. Including both tails gives 0.1857508876976299 < 𝒯(1/5, 7/50) < 0.1857508876976300. It also checks the density cutoff and the two opposite signs of the rate difference at high density.

```bash
timeout 600s nice -n 19 python3 -I -B code/part4_ch10_targets/enumeration.py
timeout 600s nice -n 19 python3 -I -B code/part4_ch10_targets/check_gamma.py
timeout 600s nice -n 19 python3 -I -B code/part4_ch10_targets/independent_gamma.py
timeout 600s nice -n 19 python3 -I -B code/part4_ch10_targets/exact_partial.py
timeout 600s nice -n 19 python3 -I -B code/part4_ch10_targets/verify_point.py
timeout 600s nice -n 19 python3 -I -B code/part4_ch10_targets/check_density.py
```

## Chapter 11. Amortized queries under a global error bound

Appendix 11.E describes the calculations.

| Script | Results |
| --- | --- |
| `zero_error.py` | Checks 5,456 fixed-slice laws, 4,960 shifts and 26,720 ratios using fractions. Checks the five-position stopping rule and its Gram matrices, the 12 to 5 mixture bound, and the maximizing parameter for the rate 1.0795926984455503… with 70-digit interval arithmetic. |
| `routing.py` | Checks the bit adversary, the success bound for interrogation of the first k bits, and OR stars for d from 1 to 8. Tests the middle conversions for all 16 four-bit inputs and five port capacities, with the auxiliary slot counted as correct after final readout. |
| `distribution.py` | Checks the biased-bit objective 0.4 and the Alberti quotient at four positive parameters. Simulates the complete three-block circuit for eight inputs and 16 pairs of capacities. Checks 54 success projections for a relation with overlapping answer sets. |

```bash
timeout 600s nice -n 19 python3 -I -B code/part4_ch11_amortization/routing.py
timeout 600s nice -n 19 python3 -I -B code/part4_ch11_amortization/distribution.py
timeout 600s nice -n 19 python3 -I -B code/part4_ch11_amortization/zero_error.py
```
