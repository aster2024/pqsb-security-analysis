/-
Taint erasure (non-interference).

`run_erase`: clearing all taint bits before execution yields the exact same
result as running and then clearing taint bits. Hence taint bits are purely
bookkeeping: any real (byte-level) execution can be instrumented with arbitrary
initial working-number tags and then bounded via `copy_bound_of_real`.
-/
import StackBounds.Copy

namespace StackBounds


/-- Clear the taint bit of an item. -/
def Item.erase (x : Item) : Item := ⟨x.bytes, false⟩
/-- Clear taint bits on both stacks (the untainted real script state). -/
def State.erase (s : State) : State := { s with main := s.main.map Item.erase, alt := s.alt.map Item.erase }

theorem bytes_comp_erase : (fun x : Item => x.bytes) ∘ Item.erase = fun x => x.bytes := rfl

theorem num4_erase (x : Item) : num4 x.erase = num4 x := rfl

theorem any_false {α : Type} (l : List α) : l.any (fun _ => false) = false := by
  induction l <;> simp_all

theorem multisig_erase (env : Env) (vf : Bool) (t : State) :
    multisig env vf t.erase = (multisig env vf t).map State.erase := by
  obtain ⟨main, alt, cond, pc, sep, ops⟩ := t
  rcases main with _ | ⟨nk, r1⟩
  · simp [multisig, State.erase]
  simp only [multisig, State.erase, List.map_cons, num4_erase, List.length_map]
  cases hn : num4 nk with
  | none => simp
  | some n =>
    simp only
    by_cases hc : 0 ≤ n ∧ n ≤ 20 ∧ n.toNat ≤ r1.length
    · rw [ite_eq_left hc, ite_eq_left hc, ← List.map_drop]
      cases hd : List.drop n.toNat r1 with
      | nil => simp
      | cons mk r3 =>
        simp only [List.map_cons, num4_erase]
        cases hm : num4 mk with
        | none => simp
        | some m =>
          simp only [List.length_map]
          by_cases hc2 : 0 ≤ m ∧ m ≤ n ∧ m.toNat ≤ r3.length
          · rw [ite_eq_left hc2, ite_eq_left hc2, ← List.map_drop]
            cases hd2 : List.drop m.toNat r3 with
            | nil => simp
            | cons dummy r5 =>
              simp only [List.map_cons]
              by_cases hdm : dummy.bytes = []
              · cases vf <;> simp [hdm, Item.erase, State.erase, boolItem, ← List.map_take, List.any_map,
                  List.map_map, Function.comp_def, any_false]
              · simp [Item.erase, hdm]
          · rw [ite_eq_right hc2, ite_eq_right hc2]; rfl
    · rw [ite_eq_right hc, ite_eq_right hc]; rfl

theorem exec_erase (env : Env) (i : Instr) (t : State) :
    exec env i t.erase = (exec env i t).map State.erase := by
  obtain ⟨main, alt, cond, pc, sep, ops⟩ := t
  cases i
  case checkMultiSig => exact multisig_erase env false _
  case checkMultiSigVerify => exact multisig_erase env true _
  case pick =>
    rcases main with _ | ⟨x, r⟩
    · simp [exec, State.erase]
    · simp only [exec, State.erase, List.map_cons, num4_erase, List.length_map]
      (repeat' split) <;> simp_all [State.erase, Item.erase] <;> omega
  case roll =>
    rcases main with _ | ⟨x, r⟩
    · simp [exec, State.erase]
    · simp only [exec, State.erase, List.map_cons, num4_erase, List.length_map]
      (repeat' split) <;> simp_all [State.erase, Item.erase, ← List.map_drop, ← List.map_take] <;> omega
  case vfy =>
    simp only [exec, State.erase, List.length_map, ← List.map_take, List.map_map, bytes_comp_erase]
    (repeat' split) <;> simp_all [State.erase, List.map_drop]
  all_goals (rcases main with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _ | ⟨f, r⟩⟩⟩⟩⟩⟩)
  all_goals (try rcases alt with _ | ⟨x, alt⟩)
  all_goals (simp [exec, State.erase, Item.erase, num4, numItem, boolItem])
  all_goals ((repeat' split) <;> simp_all [State.erase, Item.erase])
theorem ctrl_erase (ex : Bool) (i : Instr) (t : State) :
    ctrl ex i t.erase = (ctrl ex i t).map State.erase := by
  obtain ⟨main, alt, cond, pc, sep, ops⟩ := t
  rcases main with _ | ⟨x, r⟩
  all_goals (cases i <;> cases ex <;> simp [ctrl, State.erase, Item.erase])
  all_goals ((repeat' split) <;> simp_all [State.erase, Item.erase])

theorem step_erase (env : Env) (i : Instr) (s : State) :
    step env i s.erase = (step env i s).map State.erase := by
  have h1 : ({ s.erase with pc := s.erase.pc + 1, ops := s.erase.ops + i.baseCost } : State)
      = State.erase { s with pc := s.pc + 1, ops := s.ops + i.baseCost } := rfl
  have h2 : s.erase.fExec = s.fExec := rfl
  unfold step
  rw [h1, h2]
  split
  · dsimp only
    have h3 : (if i.isCtrl = true then ctrl s.fExec i (State.erase { s with pc := s.pc + 1, ops := s.ops + i.baseCost })
          else if s.fExec = true then exec env i (State.erase { s with pc := s.pc + 1, ops := s.ops + i.baseCost })
          else some (State.erase { s with pc := s.pc + 1, ops := s.ops + i.baseCost }))
        = (if i.isCtrl = true then ctrl s.fExec i { s with pc := s.pc + 1, ops := s.ops + i.baseCost }
          else if s.fExec = true then exec env i { s with pc := s.pc + 1, ops := s.ops + i.baseCost }
          else some { s with pc := s.pc + 1, ops := s.ops + i.baseCost }).map State.erase := by
      split
      · exact ctrl_erase _ _ _
      · split
        · exact exec_erase _ _ _
        · rfl
    rw [h3]
    cases (if i.isCtrl = true then ctrl s.fExec i { s with pc := s.pc + 1, ops := s.ops + i.baseCost }
          else if s.fExec = true then exec env i { s with pc := s.pc + 1, ops := s.ops + i.baseCost }
          else some { s with pc := s.pc + 1, ops := s.ops + i.baseCost }) with
    | none => rfl
    | some s2 => simp [State.erase]
  · rfl

/-- Non-interference of taint bits: erasing taint before `run` commutes with erasing after `run`.
Any untainted execution can therefore be tagged arbitrarily and bounded by the copy theorems. -/
theorem run_erase (env : Env) : ∀ (p : List Instr) (s : State),
    run env p s.erase = (run env p s).map State.erase := by
  intro p
  induction p with
  | nil => intro s; rfl
  | cons i p ih =>
    intro s
    simp only [run, step_erase]
    cases step env i s with
    | none => rfl
    | some s' => exact ih s'

/-- Theorem K7: for any real execution from `s.erase` to `sf'`, running from the
tainted state `s` succeeds, erases to `sf'`, and satisfies `copy_bound` (K2). -/
theorem copy_bound_of_real {env : Env} {p : List Instr} {s sf' : State}
    (h : run env p s.erase = some sf') :
    ∃ sf, run env p s = some sf ∧ sf.erase = sf' ∧
      W sf + uses env p s + bins env p s ≤ W s + 3 * copies env p s := by
  rw [run_erase] at h
  cases hr : run env p s with
  | none => rw [hr] at h; simp at h
  | some sf =>
    rw [hr] at h
    simp only [Option.map_some, Option.some.injEq] at h
    exact ⟨sf, rfl, h, copy_bound hr⟩

end StackBounds
