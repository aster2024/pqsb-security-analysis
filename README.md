# Quantum Search and the Security of Practical Quantum Safe Bitcoin

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25236540.svg)](https://doi.org/10.5281/zenodo.25236540)

[**Read the combined paper**](papers/PQSB-and-Quantum-Search.pdf) · [Download the PDF](https://github.com/aster2024/pqsb-security-analysis/releases/download/v1.1.0/PQSB-and-Quantum-Search.pdf) · [Source and build instructions](volume/README.md)

When a hardware wallet delegates a search, what can the searcher prepare
before the wallet approves a payment? We connect quantum search under
delayed disclosure to signing in Practical Quantum Safe Bitcoin (PQSB).
The opening argument compares two policies with the same lower bound on
honest completion. Only one meets the specified security target in the
example.

## Reading guide

| PDF pages | Contents |
| --- | --- |
| 1–5 | Main argument, model assumptions and the numerical comparison on page 4 |
| 6 | Linked contents and source references |
| 7–14 | [Eight-page guide to the PQSB results](papers/pqsb_summary.pdf) |
| 15–264 | Nine application studies, starting with [public prefixes and outsourced signing](papers/prefix_tiers_422.pdf) |
| 265–673 | [Quantum Search under Query and Memory Constraints](quantum_search_query_memory/main.pdf) |

The supporting studies retain their printed page numbers. Select *Contents*
in the lower margin to return to page 6. For the link between the theory and
the wallet example, see Chapters 2, 9 and 10 of the theory manuscript.

## Papers and Notes

- [papers/pqsb_hardening.pdf](papers/pqsb_hardening.pdf) ([TeX](papers/pqsb_hardening.tex)):
  Full manuscript covering QROM security for PQSB-segwit and PQSB-legacy,
  multi-use security collapse, concrete BIP 143 forward-header reductions,
  salted signing windows, and conservative coarse-prefix outsourcing (see
  `papers/prefix_tiers_422.pdf` for level-80 public-prefix bit limits).
- [papers/pqsb_deployment_hardening.pdf](papers/pqsb_deployment_hardening.pdf) ([TeX](papers/pqsb_deployment_hardening.tex)):
  20-page deployment-focused summary of reuse degradation, nonce-scanning
  exposure, salted counter windows, coarse-prefix outsourcing, and Bitcoin Core
  28.1 regtest consensus checks (see `papers/prefix_tiers_422.pdf` for level-80
  public-prefix bit limits).
- [papers/selection_advantage_bounds.pdf](papers/selection_advantage_bounds.pdf) ([TeX](papers/selection_advantage_bounds.tex)):
  Linear normal form and single-disclosure replay bounds for witness-v0
  introspection scripts (54.196 bits for join-macro layouts, 55.700 bits for
  arithmetic pin families, impossibility of super-linear shared-check gates,
  and Appendix A on unary-hash branch-replay scripts).
- [papers/qrom_forward_header.pdf](papers/qrom_forward_header.pdf) ([TeX](papers/qrom_forward_header.tex)):
  QROM obstruction analysis for whole-string double-SHA-256 lifting and a
  concrete single-SHA-256 QROM theorem for single-output unsalted BIP 143
  windows.
- [papers/qrom_salted_forward_header.pdf](papers/qrom_salted_forward_header.pdf) ([TeX](papers/qrom_salted_forward_header.tex)):
  Concrete single-SHA-256 QROM theorem for salted BIP 143 signing windows
  (both `OP_RETURN` salt and private change-vault script salt), removing the
  pre-signing query bottleneck of unsalted windows.
- [papers/any_pass_window_bounds.pdf](papers/any_pass_window_bounds.pdf) ([TeX](papers/any_pass_window_bounds.tex)):
  Exact first-moment pass-count bounds for a 2^28 salted 422 signing window,
  tightening the arbitrary-passing-slot QROM forgery bound at Q = 2^32 from 1
  to 0.0004065041.
- [papers/ssp_qrom_application_note.pdf](papers/ssp_qrom_application_note.pdf) ([TeX](papers/ssp_qrom_application_note.tex)):
  Reusable Search-Pick-Publish QROM proof template separating pre-salt and
  online query budgets for one signing disclosure.
- [papers/ssp_beta_422_coverage.pdf](papers/ssp_beta_422_coverage.pdf) ([TeX](papers/ssp_beta_422_coverage.tex)):
  Unconditional pre-salt coverage bound beta < 3.00725e-8 for hidden-prefix
  422 vaults (total forgery < 3.08882e-8 at 2^48 pre-salt and 2^20 online
  queries), public-prefix counterexample to the singleton density test with
  general public-prefix coverage bound beta < 6.60726e-6 and total forgery
  bound < 6.61927e-6, 72-entry parameter sensitivity table, and multi-target
  network bounds (public-prefix bounds tightened in
  `papers/prefix_tiers_422.pdf`).

- [papers/prefix_tiers_422.pdf](papers/prefix_tiers_422.pdf) ([TeX](papers/prefix_tiers_422.tex)):
  Pre-salt quantum search coverage for a fixed single-input payment in the
  422 layout. Each whole-string SHA-256 query costs one regardless of block
  count. An integer certificate places the count of ordered root tuples with a
  unique arrangement in [5,147,241,831,340,797, 7,907,044,076,170,321]. At
  level 80 with 2^48 pre-salt queries, the full-scalar coverage supremum in
  the switched experiment is at most 4.5953729e-7 through 31 public bits per
  scalar (below 2^-21) and at least 5.2608103e-7 at 33 bits. At 32 bits it
  lies in [4.7058461e-7, 5.7522796e-7]; a 32-sector acoustic bipartite
  Szegedy walk exceeds 2^-21 whenever the valid-tuple count is at most
  6,837,107,444,720,385 (or 6,828,846,504,023,367 without retuning
  preparation), while whether 32-bit coverage exceeds 2^-21 unconditionally
  remains open, so the shortest prefix above target has 32 or 33 bits.

  With up to 31 public bits, the device checks that all candidates were
  returned and uses private 52-bit prefixes to select the first conservative
  pass in window order. With at most one disclosure and no feedback on
  individual tests, the caller's win probability is at most 4.5953818e-7
  with no online queries and at most 4.6266140e-7 with up to 2^20, making
  31 bits the largest public prefix length certified below 2^-21.

  At 52 public bits, the full-scalar coverage supremum lies in
  [5.7706381e-7, 6.9547919e-7] (ratio below 1.20521), with the lower bound
  from the 32-sector weighted bipartite Szegedy walk. The public conservative
  policy accepts exactly the unambiguous-residue interiors of valid tuples and
  has coverage at most 6.9547782e-7. For either this policy or the full-scalar
  signer, a single-sector half-line walk wins the outsourced game with
  probability at least 5.7411343e-7 with one nomination and no online queries;
  under device disclosure with no online queries, the full-scalar win
  probability is at least 5.7411563e-7 for this single-sector walk and at least
  5.7706381e-7 for the 32-sector weighted bipartite Szegedy walk.

  The table bounds the caller's win probability in the standard outsourced
  game at 2^48 pre-salt queries. The last column lists the largest pre-salt
  budgets certified for a win probability of at most 2^-21 with up to 2^20
  online queries.

  | Signer at 52 public bits | `Q_on = 0` | `Q_on <= 2^20` | Certified budget |
  | --- | ---: | ---: | ---: |
  | Full-scalar | 6.9547920e-7 | 6.9932023e-7 | 191,703,030,128,000 |
  | Private 88-bit conservative | 6.9547920e-7 | 6.9932023e-7 | 191,703,030,166,251 |
  | Public conservative | 6.9547783e-7 | 6.9931885e-7 | 191,703,407,412,347 |

  At 52 public bits, the shared-table bound certifies full-scalar coverage
  of at most 2^-21 up to 192,986,317,785,641 pre-salt queries at level 80.
  At levels 88 and 96, coverage stays below 2^-21 even at 2^48 queries with
  52 public bits.

  At level 80, the random compression-function model counts each compression
  call. The bidirectional ideal-cipher model uses eight-word modular
  feed-forward and counts each forward or inverse call.
  Both models assume an independent signing tape, unrestricted coherent
  storage, free local computation and at most 2^20 setup calls. With
  whole-row readout (via a per-key isometry for the ideal cipher) and
  2^48 further calls, the full-scalar coverage supremum lies in
  [9.27886e-8, 1.471e-7] at 27 public bits (below 2^-21) and
  [5.49493e-7, 7.024e-7] at 52 (ratio below 1.279). At 27 bits a walk reusing
  chaining values exceeds 2^-21 with `6 * 2^48` calls. At 2^48 calls the
  slotwise upper bounds for nine inner paths and a complete physical witness
  are respectively 6.309e-7 and 9.052e-7 at 27 bits, and 2.856e-6 and
  3.130e-6 at 52 bits.

  Extending the split-budget reduction to adaptive payment announcements,
  zero-extra-byte hashed change-vault salting (Mode A), explicit `OP_RETURN`
  salting (Mode B2), and an optional 800-byte domain-separated resting prefix
  commitment, delaying 52-bit prefix export until the device durably records its
  single payment approval and one-time salt (one salt per lock, with no
  fresh-salt retries after a private-bit test refusal) removes the device
  completeness check at level 80. Under arbitrary passing-slot choice (`Any`) at
  2^48 pre-salt and up to 2^20 online whole-string queries, the outsourced win
  probability is at most 4.1045938e-9 at `W = 2^28` (certified below 2^-21 up to
  29,989,105,743,537,932 pre-salt queries with exact `gamma_52` (Mode A or B2)
  and 29,989,105,743,535,659 with the `2^-197` atom cap), 1.6418375e-8 at
  `W = 2^30` (liveness >= 98.80%),
  1.6938121e-8 at `W = 1,107,732,586`, and 6.5673498e-8 at `W = 2^32`. With a
  persistent resting public prefix and no completeness check, single-batch
  outsourcing keeps the level-80 win probability below 2^-21 through 28 public
  bits at `W = 2^28` (at most 4.307928e-7 for private 52-bit selection and
  4.307945e-7 for full-scalar selection) and at 26 bits with `W = 2^29` (at most
  4.639869e-7 and 4.639887e-7, liveness >= 89.08%, scanning all `4W` base
  compressions on the searcher), exceeds 2^-21 from 37 bits onward, and remains
  open for 29 to 36 bits.

  At level 88, expected search work increases by `261,119 / 1,019 ~= 256.25x`
  with unchanged on-chain size and 82-compression single-slot device
  verification; shifting the shared-table narrow-edge frequency cutoff to 2^41
  tightens the 52-bit first-pass win bound at `W = 2^36` to 4.323967e-8
  (`Int_*`) and 4.326146e-8 (full-scalar, certified up to 3,105,431,567,774,160
  pre-salt queries, within 1.2605x of the walk budget) and certifies 52-bit
  completeness-free `Any`-pass expansion to `W = 2^38` at 3.5182e-7 for the
  52-bit conservative policy (3.5216e-7 for the full-scalar signer, liveness
  at least 98.80%). For deployment at `Q_on <= 2^20`, post-salt 52-bit prefix export
  at level 80 (`W` in `[2^30, 2^32]`) is the primary route, alongside
  completeness-free resting short-prefix batching (`b <= 28` at `W = 2^28` or
  `b = 26` at `W = 2^29`), the completeness-checked `b <= 31` filter route at
  level 80, and level 88 (`W = 2^36` or `W = 2^38` with first-hit early
  stopping, or post-salt release at `Q_on = 2^32`). Section 11 translates the
  level-80 `P = 2^48` pre-salt walks at 52 public bits into fault-tolerant
  resource estimates (`6.39e18` to `4.17e20` SHA-256 Toffoli gates, `7.1e10`
  to `6.0e12` times Shor's algorithm on `secp256k1` under matched 2D
  superconducting surface-code assumptions, for single-vault win probability
  `5.74e-7` to `6.99e-7`; `1.78e9` to `5.56e9` logical qubits per core via
  proved un-trimmed chunking) and proves depth-bounded parallel SSP-QROM
  online bounds scaling as `M_on D_on^2 alpha` (capping 10-minute baseline
  superconducting pure-online forgery at `9.16e-10` for `10^6` parallel cores
  and `9.16e-8` for `10^8` cores).

## Reproducibility

The [volume build instructions](volume/README.md) cover the main text,
typesetting and cross-references. The [theory source](quantum_search_query_memory/main.tex)
and [chapter calculations](quantum_search_query_memory/code/README.md)
are in `quantum_search_query_memory/`. Run the chapter calculations from
that directory. The instructions below cover the PQSB studies.

The scripts in `code/` recompute the main numerical bounds, parameter tables,
and toy-model cross-checks of each paper, and the Lean development in `lean/`
proves the witness-v0 stack cleanup lower bound, working-number copy upper
bounds (with their `ceil((c + A) / 3)` copy-count corollaries), additive cost
combination, and taint erasure (51 theorems, standard axioms only).

Run the commands below from the repository root (Python 3.10+, CPU only, no
network access; `numpy`, `scipy`, and `mpmath` 1.3.0 are required where noted
below, and all other Python scripts use the standard library only):

```bash
python3 -I code/qrom_main_bounds.py
python3 -I code/legacy_0x30_multiuser.py
python3 -I code/bip143_classical_loss.py
python3 -I code/nonce_window_analysis.py
python3 -I code/salted_window_buckets.py
python3 -I code/classical_coupling_toy.py
python3 -I code/segwit_reuse_upper_bound.py
python3 -I code/selection_bounds_check.py
python3 -I code/unary_forest_bounds.py
python3 -I code/gate_family_enum.py
python3 -I code/qrom_unsalted_bounds.py
python3 -I code/qrom_salted_bounds.py
python3 -I code/quantum_lemmas_toy.py
python3 -I code/any_pass_window_bounds.py
python3 -I code/ssp_application_bounds.py
python3 -I code/ssp_beta_422_bounds.py
python3 -I code/check_levels.py
python3 -I code/check_walk_level80.py
python3 -I code/check_nomination.py
python3 -I code/count_cert.py --logs code/logs/count_part*.log
python3 -IB code/prefix_tradeoff.py
python3 -IB code/prefix_gap.py
python3 -IB code/prefix_binomial.py
python3 -B code/prefix_walk.py
python3 -B code/prefix_spectrum.py
python3 -IB code/prefix_combine.py
python3 -B code/prefix_rational.py
python3 -B code/prefix_weighted.py
python3 -B code/prefix_wide.py
python3 -B code/prefix_compression.py
python3 -B code/prefix_b32_upper.py
python3 -B code/prefix_fullwin.py
python3 -B code/prefix_ideal_cipher.py
python3 -B code/prefix_orthant_walk.py
python3 -B code/prefix_acoustic_walk.py
python3 -B code/prefix_postsalt.py
python3 -B code/prefix_resources.py
bash code/prefix_count/replay.sh verify
```

`code/qrom_main_bounds.py`, `code/quantum_lemmas_toy.py`, and
`code/check_walk_level80.py` use `numpy`.
See [code/prefix_README.txt](code/prefix_README.txt) for the prefix scripts
(which can also be run from inside `code/` as `python3 -B <script>.py`).
`code/prefix_walk.py`, `code/prefix_spectrum.py`, `code/prefix_weighted.py`,
`code/prefix_wide.py`, `code/prefix_b32_upper.py`, `code/prefix_fullwin.py`,
`code/prefix_orthant_walk.py`, and `code/prefix_acoustic_walk.py` require
`mpmath` 1.3.0 for interval arithmetic; `code/prefix_orthant_walk.py` also uses
`numpy`, and `code/prefix_acoustic_walk.py` also uses `numpy` and `scipy` for
finite-matrix checks.
`code/prefix_rational.py`, `code/prefix_compression.py`,
`code/prefix_ideal_cipher.py`, `code/prefix_postsalt.py`, and
`code/prefix_resources.py` use only the standard library.
Keep Python assertions enabled (do not pass `-O`), as the scripts verify their
certificates via `assert`. `code/prefix_walk.py` and `code/prefix_spectrum.py`
import sibling `code/prefix_tradeoff.py` and must run without `-I` (from the
repository root as shown or from inside `code/`). The other eleven `python3 -B`
prefix commands follow `code/prefix_README.txt` in omitting `-I` and import no
sibling modules in `code/`; the five standard-library scripts above can always
run with `-I`, and the remaining six (like the three `python3 -I` `numpy`
scripts above) can run with `-I` when `mpmath` 1.3.0, `numpy`, and `scipy` are
installed in system or virtual-environment `site-packages` (omit `-I` when a
required package is installed only in user `site-packages` or via
`PYTHONPATH`).
The refined arrangement-counting programs and receipts live in
`code/prefix_count/`: run `bash code/prefix_count/replay.sh verify` from the
repository root, or run `python3 -B prefix_count/combine.py` (without `-I`)
from inside `code/`.
Appendix B of `papers/prefix_tiers_422.pdf` and `code/prefix_count/README` list
the C++17/OpenMP commands that recount the baseline and refined arrangement
certificates from source.

To build the Lean 4 formalization (see [lean/README.md](lean/README.md)):

```bash
cd lean
lake exe cache get
lake build
```

## Links and Discussion

- Upstream PQSB repository: https://github.com/EspressoSystems/PQSB
- PQSB Issue #7 ("Question: is it safe to run the search with only the top bits of each scalar?"): https://github.com/EspressoSystems/PQSB/issues/7
- PQSB Issue #57 ("Security left after a second spend of one lock, and a replaced-funding case"): https://github.com/EspressoSystems/PQSB/issues/57
- PQSB Issue #58 ("PQSB under BIP-361 Phase B: ECDSA checks inside the script"): https://github.com/EspressoSystems/PQSB/issues/58
- Discussion: https://delvingbitcoin.org/t/practical-quantum-safe-bitcoin/3228

Questions and comments are welcome via GitHub issues.

## Citation

aster2024. (2026). *Quantum Search and the Security of Practical Quantum Safe Bitcoin* (v1.1.0). Zenodo. [https://doi.org/10.5281/zenodo.25236540](https://doi.org/10.5281/zenodo.25236540)

The [project DOI](https://doi.org/10.5281/zenodo.25234453) points to the latest
archived version. The [v1.0.0 DOI](https://doi.org/10.5281/zenodo.25234454)
identifies the original PQSB application collection. Citation metadata is in
[CITATION.cff](CITATION.cff).

## License

- The main text, supporting papers and their TeX sources are available under
  [CC BY 4.0](LICENSE-CC-BY-4.0).
- The numerical scripts, Lean development and PDF build code are available under
  the [MIT License](LICENSE-MIT). The helper modules in `code/helpers/` include
  MIT-licensed code adapted from Espresso Systems PQSB.

## Acknowledgments

The author used AI tools to develop the proofs and prepare this paper.
