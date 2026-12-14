/-
Axiom audit: `#print axioms` for every main theorem.
-/
import StackBounds.Combined
import StackBounds.Erase
import StackBounds.Examples

open StackBounds StackBounds.Examples

-- Byte layer
#print axioms length_le_of_decodeNum

-- Part 2: Cleanup lower bound
#print axioms multisig_phi
#print axioms exec_phi
#print axioms step_phi
#print axioms run_phi
#print axioms cleanup_lower_bound
#print axioms phi_le_one_of_clean
#print axioms cleanup_cleanstack
#print axioms cleanup_cleanstack_fresh
#print axioms cleanup_overlap
#print axioms costOn_le
#print axioms cleanup_overlap'
#print axioms run_drop2s
#print axioms cleanup_tight
#print axioms cleanup_tight_20
#print axioms exec_ops_le
#print axioms step_ops_le
#print axioms run_ops_le

-- Part 3: Copy bounds
#print axioms multisig_work
#print axioms exec_work
#print axioms step_work
#print axioms run_work
#print axioms caps_le
#print axioms copy_bound
#print axioms copy_lower_bound
#print axioms step_work_eff
#print axioms copy_bound_eff
#print axioms copy_lower_bound_eff

-- Combined additive bounds
#print axioms exec_phi_mono
#print axioms step_ca
#print axioms step_combined
#print axioms parts_le_cost
#print axioms combined
#print axioms combined_lower_bound
#print axioms combined_with_copies

-- Taint erasure (non-interference)
#print axioms multisig_erase
#print axioms exec_erase
#print axioms ctrl_erase
#print axioms step_erase
#print axioms run_erase
#print axioms copy_bound_of_real

-- Concrete examples
#print axioms poolLong_demo
#print axioms threeTag_counts
#print axioms sharedCopy_counts
#print axioms msig_example
#print axioms alt_example
#print axioms unpriced_counterexample
#print axioms unpriced_counterexample_clean
#print axioms tight_example
#print axioms dup_drop_example
#print axioms pick_nip_example
