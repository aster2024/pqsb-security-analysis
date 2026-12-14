/-
Combined additive lower bound for copy, arithmetic, and cleanup costs.

Key observation: copy instructions (DUP, 2DUP, 3DUP, OVER, 2OVER, TUCK, PICK,
IFDUP, SIZE) and unary/binary arithmetic instructions never decrease the number
of marked pool items on the main stack (copies pop nothing; PICK depths and
arithmetic operands are at most 4-byte integers and cannot be marked items).
Hence they are disjoint from steps that remove marked items, and their costs add.
-/
import StackBounds.Copy

namespace StackBounds

/-- Unary or binary arithmetic opcodes (`OP_1ADD` .. `OP_MAX`, excluding `NUMEQUALVERIFY`, `WITHIN`). -/
def isArith : Instr → Bool
  | .un _ | .bin _ => true
  | _ => false

/-- Indicator for an executed copy or arithmetic step. -/
def caStep (i : Instr) (s : State) : Bool := s.fExec && (isCopy i || isArith i)

/-- Indicator for an executed arithmetic step. -/
def arithStep (i : Instr) (s : State) : Nat := if s.fExec && isArith i then 1 else 0

def ariths (env : Env) (p : List Instr) (s : State) : Nat :=
  runSum env (fun i s _ => arithStep i s) p s

variable {isPool : Bytes → Bool}

theorem ca_not_ctrl {i : Instr} (h : (isCopy i || isArith i) = true) :
    i.isCtrl = false ∧ i.baseCost = 1 ∧ ∀ ip, pushP ip i = 0 := by
  cases i <;> simp_all [isCopy, isArith, copyCap, Instr.isCtrl, Instr.baseCost, pushP]

/-- Copy and arithmetic opcodes never decrease the marked-item count on the main stack. -/
theorem exec_phi_mono (hP : PoolLong isPool) {env : Env} {i : Instr} {t t' : State}
    (hca : (isCopy i || isArith i) = true) (h : exec env i t = some t') :
    phi isPool t.main ≤ phi isPool t'.main := by
  cases i
  case pick =>
    simp only [exec] at h
    split at h
    · rename_i x r hm
      split at h
      · rename_i n hn
        split at h
        · simp only [Option.some.injEq] at h
          subst h
          simp only [phi, hm, List.countP_cons, not_pool_of_num4 hP hn]
          simp
        · contradiction
      · contradiction
    · contradiction
  case un op =>
    simp only [exec] at h
    split at h
    · rename_i a r hm
      split at h
      · rename_i x hx
        simp only [Option.some.injEq] at h
        subst h
        simp only [phi, hm, List.countP_cons, not_pool_of_num4 hP hx]
        simp
      · contradiction
    · contradiction
  case bin op =>
    simp only [exec] at h
    split at h
    · rename_i b a r hm
      split at h
      · rename_i x y hx hy
        simp only [Option.some.injEq] at h
        subst h
        simp only [phi, hm, List.countP_cons, not_pool_of_num4 hP hx, not_pool_of_num4 hP hy]
        simp
      · contradiction
    · contradiction
  all_goals simp [isCopy, isArith, copyCap] at hca
  all_goals simp only [exec] at h
  all_goals (repeat' split at h)
  all_goals (try contradiction)
  all_goals (simp only [Option.some.injEq] at h; subst h)
  all_goals (simp_all [phi, List.countP_cons])
  all_goals ((repeat' split) <;> omega)

theorem step_ca {env : Env} {i : Instr} {s s' : State} (hP : PoolLong isPool)
    (hca : caStep i s = true) (h : step env i s = some s') :
    phi isPool s.main ≤ phi isPool s'.main ∧ s.ops + 1 ≤ s'.ops := by
  simp only [caStep, Bool.and_eq_true] at hca
  obtain ⟨hex, hca⟩ := hca
  obtain ⟨hctrl, hb, _⟩ := ca_not_ctrl hca
  unfold step at h
  split at h
  · dsimp only at h
    simp only [hctrl, hex, Bool.false_eq_true, ite_false] at h
    split at h
    · contradiction
    · rename_i s2 hr
      split at h
      · simp only [Option.some.injEq] at h
        subst h
        have h1 := exec_phi_mono hP hca hr
        have h2 := exec_ops_le hr
        simp only [hb] at h1 h2
        exact ⟨h1, h2⟩
      · contradiction
  · contradiction

theorem copy_arith_split (i : Instr) (s : State) :
    (if caStep i s then 1 else 0) = copyStep i s + arithStep i s := by
  cases i <;> simp [caStep, copyStep, arithStep, isCopy, isArith, copyCap] <;> split <;> simp_all

theorem bin2E_le (i : Instr) (l : List Item) : bin2E i l ≤ if isArith i then 1 else 0 := by
  unfold bin2E
  split
  · simp only [isArith, ite_true]
    split <;> omega
  · exact Nat.zero_le _

theorem bin2_le_arith (i : Instr) (s : State) : bin2 i s ≤ arithStep i s := by
  have := bin2E_le i s.main
  unfold bin2 arithStep
  cases hx : s.fExec <;> cases ha : isArith i <;> simp_all

/-- Single-step potential combining core steps `G`, copy/arithmetic steps, and cleanup. -/
theorem step_combined (hP : PoolLong isPool) {env : Env} {i : Instr} {s s' : State}
    (G : Instr → State → Bool) (hpr : i.priced) (h : step env i s = some s') :
    phi isPool s.main + pushPool isPool i s + 2 * s.ops +
        2 * ((if (G i s && !caStep i s) then s'.ops - s.ops else 0) + (if caStep i s then 1 else 0))
      ≤ phi isPool s'.main + 2 * s'.ops +
        (if G i s then phi isPool s.main + pushPool isPool i s - phi isPool s'.main else 0) := by
  have h1 := step_phi hP hpr h
  by_cases hc : caStep i s = true
  · have h2 := step_ca hP hc h
    have hp : pushPool isPool i s = 0 := by
      simp only [caStep, Bool.and_eq_true] at hc
      simp [pushPool, (ca_not_ctrl hc.2).2.2]
    simp only [hc, Bool.not_true, Bool.and_false, ite_true, Bool.false_eq_true, ite_false, hp]
    split <;> omega
  · simp only [Bool.not_eq_true] at hc
    simp only [hc, Bool.not_false, Bool.and_true, Bool.false_eq_true, ite_false]
    split <;> omega

/-- Total op cost is at least the sum of disjoint parts (each step counted at most once). -/
theorem parts_le_cost {env : Env} {p : List Instr} {s₀ sf : State} (G : Instr → State → Bool)
    (hP : PoolLong isPool) (h : run env p s₀ = some sf) :
    costOn env (fun i s => G i s && !caStep i s) p s₀ + copies env p s₀ + ariths env p s₀
      ≤ sf.ops - s₀.ops := by
  have key := run_telescope_up (g := fun s => s.ops)
    (a := fun i s s' => (if (G i s && !caStep i s) then s'.ops - s.ops else 0) +
      (copyStep i s + arithStep i s)) (b := fun _ _ _ => 0)
    (fun i t t' _ ht => by
      have h0 := step_ops_le ht
      rw [← copy_arith_split]
      by_cases hc : caStep i t = true
      · have := (step_ca hP hc ht).2
        simp only [hc, Bool.not_true, Bool.and_false, Bool.false_eq_true, ite_false, ite_true]
        omega
      · simp only [Bool.not_eq_true] at hc
        simp only [hc, Bool.false_eq_true, ite_false]
        split <;> omega) h
  rw [runSum_zero, runSum_add, runSum_add] at key
  have := run_ops_le h
  unfold costOn copies ariths
  dsimp only
  omega

/-- Theorem K4 (combined bound): for any step predicate `G` (excluding copy/arithmetic overlap),
`R + 2 * (cost(G \ CA) + D + #arith) <= Phi(sf) + d_G + 2 * totalOps`, where `d_G` is the
net marked-item reduction on `G` steps. -/
theorem combined (hP : PoolLong isPool) {env : Env} {p : List Instr} {s₀ sf : State}
    (G : Instr → State → Bool) (hpr : ∀ i ∈ p, i.priced) (h : run env p s₀ = some sf) :
    phi isPool s₀.main + pushes isPool env p s₀ +
        2 * (costOn env (fun i s => G i s && !caStep i s) p s₀ + copies env p s₀ + ariths env p s₀)
      ≤ phi isPool sf.main + dropOn isPool env G p s₀ + 2 * (sf.ops - s₀.ops) := by
  have key := run_telescope_up (g := fun s => phi isPool s.main + 2 * s.ops)
    (a := fun i s s' => pushPool isPool i s +
      2 * ((if (G i s && !caStep i s) then s'.ops - s.ops else 0) + (copyStep i s + arithStep i s)))
    (b := fun i s s' =>
      if G i s then phi isPool s.main + pushPool isPool i s - phi isPool s'.main else 0)
    (fun i t t' hi ht => by
      have := step_combined hP G (hpr i hi) ht
      rw [copy_arith_split] at this
      omega) h
  rw [runSum_add, runSum_mul, runSum_add, runSum_add] at key
  have := run_ops_le h
  unfold pushes costOn copies ariths dropOn
  dsimp only
  omega

/-- Theorem K5: `totalOps >= cost(G \ CA) + D + #arith + ceil((R - e - d_G) / 2)`. -/
theorem combined_lower_bound (hP : PoolLong isPool) {env : Env} {p : List Instr} {s₀ sf : State}
    {e : Nat} (G : Instr → State → Bool) (hpr : ∀ i ∈ p, i.priced) (h : run env p s₀ = some sf)
    (he : phi isPool sf.main ≤ e) :
    costOn env (fun i s => G i s && !caStep i s) p s₀ + copies env p s₀ + ariths env p s₀
        + (phi isPool s₀.main + pushes isPool env p s₀ - e - dropOn isPool env G p s₀ + 1) / 2
      ≤ sf.ops - s₀.ops := by
  have := combined hP G hpr h
  have := parts_le_cost G hP h
  omega

/-- Corollary K6: assuming each original depth enters once (`W(s0) = h`), `U >= h + c`
working-number depth uses, `A` binary ops on two working numbers, and at most `e`
marked items remaining on the final main stack, every step predicate `G` satisfies
`totalOps >= cost(G \ CA) + A + ceil((c + A) / 3) + ceil((R - e - d_G) / 2)`. -/
theorem combined_with_copies (hP : PoolLong isPool) {env : Env} {p : List Instr} {s₀ sf : State}
    {e h c : Nat} (G : Instr → State → Bool) (hpr : ∀ i ∈ p, i.priced)
    (hrun : run env p s₀ = some sf) (he : phi isPool sf.main ≤ e)
    (hW : W s₀ = h) (hU : h + c ≤ uses env p s₀) :
    costOn env (fun i s => G i s && !caStep i s) p s₀ + bins env p s₀ + (c + bins env p s₀ + 2) / 3
        + (phi isPool s₀.main + pushes isPool env p s₀ - e - dropOn isPool env G p s₀ + 1) / 2
      ≤ sf.ops - s₀.ops := by
  have k5 := combined_lower_bound hP G hpr hrun he
  have k3 := copy_lower_bound hrun hW hU
  have ba : bins env p s₀ ≤ ariths env p s₀ :=
    runSum_le (fun i s _ _ => bin2_le_arith i s) p s₀
  omega

end StackBounds
