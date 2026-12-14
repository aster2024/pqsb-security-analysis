# Witness-v0 Stack Cost Bounds in Lean 4

This Lean 4 development formalizes the witness-v0 Bitcoin Script stack machine
cleanup lower bound, working-number copy upper bounds, additive cost
combination, and taint erasure used in `papers/selection_advantage_bounds.tex`.

## Build

Requires Lean 4 (`lean-toolchain`: `leanprover/lean4:v4.36.0`) and Lake:

```bash
cd lean
lake exe cache get
lake build
```

## Proved Theorems

All 51 theorems in `StackBounds/Axioms.lean` compile without `sorry` and depend
only on the three standard Lean axioms (`propext`, `Classical.choice`,
`Quot.sound`):

- **Byte decoding (`Bytes.lean`)**: `length_le_of_decodeNum` proves that a
  valid 4-byte `CScriptNum` decoding implies a byte length of at most 4, so
  20-byte hashes and 59/60-byte witness items cannot pass arithmetic gates.
- **Cleanup lower bound (`Cleanup.lean`)**: `cleanup_lower_bound`,
  `cleanup_cleanstack`, `cleanup_cleanstack_fresh`, and `cleanup_overlap`
  prove that every two pool items pushed onto the stack require at least one
  priced cleanup operation under `CLEANSTACK`; `cleanup_tight` and
  `cleanup_tight_20` show the bound is achieved.
- **Working-number copy upper bounds (`Copy.lean`)**: `run_work`, `copy_bound`,
  and `copy_bound_eff` prove upper bounds on working-number supply under
  dataflow taint tracking (`W_f + U + A <= W_0 + sum cap`,
  `W_f + U + A <= W_0 + 3*D`, and `W_f + U + A <= W_0 + 3*D_c`), yielding the
  copy-count corollaries `copy_lower_bound` (`D >= ceil((c + A) / 3)`) and
  `copy_lower_bound_eff` (`D_c >= ceil((c + A) / 3)`).
- **Combined additive cost bound (`Combined.lean`)**: `combined_lower_bound`
  and `combined_with_copies` prove that copy, arithmetic, and cleanup costs add
  without overlap in the modeled witness-v0 semantics.
- **Taint erasure (`Erase.lean`)**: `run_erase` and `copy_bound_of_real`
  connect tainted executions back to untainted stack executions.
- **Concrete witnesses and tightness (`Examples.lean`)**: concrete schedules
  (`threeTag_counts`, `sharedCopy_counts`, `msig_example`, `alt_example`,
  `tight_example`) and counterexamples (`unpriced_counterexample`,
  `unpriced_counterexample_clean`, `dup_drop_example`, `pick_nip_example`).
