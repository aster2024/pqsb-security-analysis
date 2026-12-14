/-
Part 3: Working-number copy upper bounds (stack conservation) and copy-count corollaries.

Working numbers are tracked by the taint bit `work`: items marked initially
(e.g., `h` witness depths introduced once) and any value derived from them via
copies, moves, arithmetic, hashes, comparisons, or signature checks.
Propagation rules (see `exec`): copies preserve taint; multi-input operations
OR their inputs' taint bits; pushed constants and `OP_DEPTH` are untainted.

`W(s)` = total working numbers across main and alt stacks. Core lemma `step_work`:
`W(s') + [popped depth is working] + [binary op on two working operands] <= W(s) + cap(instr)`,
where `cap` is 3 for `3DUP`, 2 for `2DUP`/`2OVER`, 1 for `DUP`/`OVER`/`TUCK`/`PICK`/`IFDUP`/`SIZE`,
and 0 otherwise.
-/
import StackBounds.Cleanup

namespace StackBounds

/-- Count of working numbers in a stack list. -/
def wc (l : List Item) : Nat := l.countP (·.work)

/-- Total working numbers on main and alt stacks. -/
def W (s : State) : Nat := wc s.main + wc s.alt

/-- Copy capacity: maximum net new working numbers produced by one execution. -/
def copyCap : Instr → Nat
  | .dup3 => 3
  | .dup2 | .over2 => 2
  | .dup | .over | .tuck | .pick | .ifdup | .size => 1
  | _ => 0

/-- Copy-class instruction (`copyCap > 0`). -/
def isCopy (i : Instr) : Bool := 0 < copyCap i

theorem copyCap_le_three (i : Instr) : copyCap i ≤ 3 := by
  cases i <;> simp [copyCap]

/-- Indicator for a `PICK`/`ROLL` popping a working number as its depth. -/
def useE : Instr → List Item → Nat
  | .pick, x :: _ => if x.work then 1 else 0
  | .roll, x :: _ => if x.work then 1 else 0
  | _, _ => 0

/-- Indicator for a binary arithmetic op with two working-number operands. -/
def bin2E : Instr → List Item → Nat
  | .bin _, b :: a :: _ => if a.work && b.work then 1 else 0
  | _, _ => 0

/-- Active-branch step indicators. -/
def workUse (i : Instr) (s : State) : Nat := if s.fExec then useE i s.main else 0
def bin2 (i : Instr) (s : State) : Nat := if s.fExec then bin2E i s.main else 0
def capOf (i : Instr) (s : State) : Nat := if s.fExec then copyCap i else 0
/-- Indicator for an executed copy-class instruction. -/
def copyStep (i : Instr) (s : State) : Nat := if s.fExec && isCopy i then 1 else 0

theorem capOf_le (i : Instr) (s : State) : capOf i s ≤ 3 * copyStep i s := by
  have := copyCap_le_three i
  unfold capOf copyStep isCopy
  split <;> split <;> simp_all <;> omega

theorem ite_or_le (a b : Bool) :
    (if (a || b) = true then 1 else 0) ≤ (if a = true then 1 else 0) + (if b = true then 1 else 0) := by
  cases a <;> cases b <;> simp

theorem ite_any_le (l : List Item) :
    (if l.any (·.work) = true then 1 else 0) ≤ wc l := by
  split
  · rename_i h
    rw [List.any_eq_true] at h
    obtain ⟨x, hx, hw⟩ := h
    exact List.countP_pos_iff.mpr ⟨x, hx, hw⟩
  · omega

/-- `CHECKMULTISIG` does not increase working numbers (output taint is the OR of popped items). -/
theorem multisig_work {env : Env} {vf : Bool} {t t' : State} (h : multisig env vf t = some t') :
    wc t'.main ≤ wc t.main ∧ t'.alt = t.alt := by
  unfold multisig at h
  split at h
  · rename_i nk r1 hm
    split at h
    · contradiction
    · rename_i n hn
      split at h
      · rename_i hcond
        split at h
        · rename_i mk r3 hr1
          split at h
          · contradiction
          · rename_i m hmm
            split at h
            · rename_i hcond2
              split at h
              · rename_i dummy r5 hr3
                split at h
                · rename_i hd
                  dsimp only at h
                  have e1 := countP_split (·.work) r1 n.toNat
                  have e2 := countP_split (·.work) r3 m.toNat
                  rw [hr1] at e1
                  rw [hr3] at e2
                  simp only [List.countP_cons] at e1 e2
                  have a1 := ite_any_le (r1.take n.toNat)
                  have a2 := ite_any_le (r3.take m.toNat)
                  have o1 := ite_or_le
                    (nk.work || (r1.take n.toNat).any (·.work) || mk.work ||
                      (r3.take m.toNat).any (·.work)) dummy.work
                  have o2 := ite_or_le
                    (nk.work || (r1.take n.toNat).any (·.work) || mk.work)
                      ((r3.take m.toNat).any (·.work))
                  have o3 := ite_or_le (nk.work || (r1.take n.toNat).any (·.work)) mk.work
                  have o4 := ite_or_le nk.work ((r1.take n.toNat).any (·.work))
                  simp only [wc] at a1 a2
                  split at h
                  · split at h
                    · simp only [Option.some.injEq] at h
                      subst h
                      simp only [wc, hm, List.countP_cons]
                      constructor
                      · omega
                      · trivial
                    · contradiction
                  · simp only [Option.some.injEq] at h
                    subst h
                    simp only [wc, hm, List.countP_cons, boolItem, Bool.or_assoc] at *
                    constructor
                    · omega
                    · trivial
                · contradiction
              · contradiction
            · contradiction
        · contradiction
      · contradiction
  · contradiction

/-- Single executed non-control instruction working-number balance. -/
theorem exec_work {env : Env} {i : Instr} {t t' : State} (h : exec env i t = some t') :
    W t' + useE i t.main + bin2E i t.main ≤ W t + copyCap i := by
  cases i
  case checkMultiSig =>
    have := multisig_work h
    simp only [W, useE, bin2E, copyCap, this.2]; omega
  case checkMultiSigVerify =>
    have := multisig_work h
    simp only [W, useE, bin2E, copyCap, this.2]; omega
  case roll =>
    simp only [exec] at h
    split at h
    · rename_i x r hm
      split at h
      · rename_i n hn
        split at h
        · rename_i hc
          simp only [Option.some.injEq] at h
          subst h
          have e := countP_roll (·.work) r n.toNat hc.2
          simp only [List.countP_cons, List.countP_append] at e
          simp only [W, wc, hm, List.countP_cons, List.countP_append, useE, bin2E, copyCap]
          omega
        · contradiction
      · contradiction
    · contradiction
  case vfy k c =>
    simp only [exec] at h
    split at h
    · simp only [Option.some.injEq] at h
      subst h
      have e := countP_split (·.work) t.main k
      simp only [W, wc, useE, bin2E, copyCap]
      omega
    · contradiction
  all_goals simp only [exec] at h
  all_goals (repeat' split at h)
  all_goals (try contradiction)
  all_goals (simp only [Option.some.injEq] at h; subst h)
  all_goals (simp_all [W, wc, List.countP_cons, useE, bin2E, copyCap, numItem, boolItem])
  all_goals ((repeat' split) <;> (try simp_all) <;> omega)

/-- Single-step copy lemma: `W(s') + [working depth] + [two-working binary op] <= W(s) + cap`. -/
theorem step_work {env : Env} {i : Instr} {s s' : State} (h : step env i s = some s') :
    W s' + workUse i s + bin2 i s ≤ W s + capOf i s := by
  unfold step at h
  split at h
  · dsimp only at h
    split at h
    · contradiction
    · rename_i s2 hr
      split at h
      · simp only [Option.some.injEq] at h
        subst h
        split at hr
        · rename_i hc
          obtain ⟨hm, ha, _⟩ := ctrl_shape hr
          have h0 : useE i s.main = 0 ∧ bin2E i s.main = 0 := by
            cases i <;> simp_all [Instr.isCtrl, useE, bin2E]
          simp only [workUse, bin2, capOf, h0.1, h0.2, ite_self]
          simp only at ha hm
          rcases hm with hm | ⟨x, hm⟩
          · simp only [W, hm, ha]
            omega
          · simp only [W, wc, ha, hm, List.countP_cons]
            split <;> omega
        · split at hr
          · rename_i _ hex
            have := exec_work hr
            simp only [workUse, bin2, capOf, hex, ite_true]
            simp only [W] at this ⊢
            omega
          · rename_i _ hex
            simp only [Option.some.injEq] at hr
            subst hr
            simp [workUse, bin2, capOf, hex, W]
      · contradiction
  · contradiction

/-- `U`: number of `PICK`/`ROLL` steps popping a working number as depth. -/
def uses (env : Env) (p : List Instr) (s : State) : Nat := runSum env (fun i s _ => workUse i s) p s
/-- `A`: number of binary arithmetic ops whose two operands are both working numbers. -/
def bins (env : Env) (p : List Instr) (s : State) : Nat := runSum env (fun i s _ => bin2 i s) p s
/-- Total copy capacity `d1 + 2*d2 + 3*d3`. -/
def caps (env : Env) (p : List Instr) (s : State) : Nat := runSum env (fun i s _ => capOf i s) p s
/-- `D`: count of executed copy-class instructions. -/
def copies (env : Env) (p : List Instr) (s : State) : Nat := runSum env (fun i s _ => copyStep i s) p s

/-- Theorem K1 (weighted stack conservation): `W(sf) + U + A <= W(s0) + sum cap`. -/
theorem run_work {env : Env} {p : List Instr} {s sf : State} (h : run env p s = some sf) :
    W sf + uses env p s + bins env p s ≤ W s + caps env p s := by
  have := run_telescope_down (g := W) (a := fun i s _ => workUse i s + bin2 i s)
    (b := fun i s _ => capOf i s)
    (fun i t t' _ ht => by have := step_work ht; omega) h
  rw [runSum_add] at this
  unfold uses bins caps
  omega

theorem caps_le {env : Env} (p : List Instr) (s : State) : caps env p s ≤ 3 * copies env p s := by
  unfold caps copies
  rw [← runSum_mul]
  exact runSum_le (fun i s _ _ => capOf_le i s) p s

/-- Theorem K2 (copy upper bound): `W(sf) + U + A <= W(s0) + 3 * D` (each copy adds at most 3). -/
theorem copy_bound {env : Env} {p : List Instr} {s sf : State} (h : run env p s = some sf) :
    W sf + uses env p s + bins env p s ≤ W s + 3 * copies env p s :=
  Nat.le_trans (run_work h) (Nat.add_le_add_left (caps_le p s) _)

/-- Corollary K3: `D >= ceil((U + A - W0) / 3)`. When `W(s0) = h` and `U >= h + c`,
this gives `D >= ceil((c + A) / 3)`. -/
theorem copy_lower_bound {env : Env} {p : List Instr} {s₀ sf : State} {h c : Nat}
    (hrun : run env p s₀ = some sf) (hW : W s₀ = h) (hU : h + c ≤ uses env p s₀) :
    (c + bins env p s₀ + 2) / 3 ≤ copies env p s₀ := by
  have := copy_bound hrun
  omega

/-! ### Effective copy count D_c (copies that increase working numbers) -/

/-- Indicator that a step strictly increases working-number supply (accounting for consumed depth and binary merge). -/
def incStep (i : Instr) (s s' : State) : Nat :=
  if W s < W s' + workUse i s + bin2 i s then 1 else 0

/-- `D_c`: number of steps that strictly increase working-number supply. -/
def copiesEff (env : Env) (p : List Instr) (s : State) : Nat :=
  runSum env incStep p s

theorem step_work_eff {env : Env} {i : Instr} {s s' : State} (h : step env i s = some s') :
    W s' + workUse i s + bin2 i s ≤ W s + 3 * incStep i s s' ∧ incStep i s s' ≤ copyStep i s := by
  have h1 := step_work h
  have h2 := capOf_le i s
  have h3 : copyStep i s ≤ 1 := by unfold copyStep; split <;> omega
  unfold incStep
  split <;> omega

/-- Theorem K2': `W(sf) + U + A <= W(s0) + 3 * D_c`, and every step counted in `D_c` is an executed copy (`D_c <= D`). -/
theorem copy_bound_eff {env : Env} {p : List Instr} {s sf : State} (h : run env p s = some sf) :
    W sf + uses env p s + bins env p s ≤ W s + 3 * copiesEff env p s ∧
      copiesEff env p s ≤ copies env p s := by
  constructor
  · have := run_telescope_down (g := W) (a := fun i s _ => workUse i s + bin2 i s)
      (b := fun i s s' => 3 * incStep i s s')
      (fun i t t' _ ht => by have := (step_work_eff ht).1; omega) h
    rw [runSum_add, runSum_mul] at this
    unfold uses bins copiesEff
    omega
  · exact runSum_le (fun i s s' hs => (step_work_eff hs).2) p s

/-- Corollary K3': `D_c >= ceil((c + A) / 3)` under the hypotheses of K3. -/
theorem copy_lower_bound_eff {env : Env} {p : List Instr} {s₀ sf : State} {h c : Nat}
    (hrun : run env p s₀ = some sf) (hW : W s₀ = h) (hU : h + c ≤ uses env p s₀) :
    (c + bins env p s₀ + 2) / 3 ≤ copiesEff env p s₀ := by
  have := (copy_bound_eff hrun).1
  omega

end StackBounds
