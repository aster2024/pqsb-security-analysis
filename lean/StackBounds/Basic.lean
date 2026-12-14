/-
Generic lemmas: telescoping sums along execution and basic list-counting facts.
-/
import StackBounds.Semantics

namespace StackBounds

/-- Upward telescoping along execution (`g s + a <= g s' + b` per step). -/
theorem run_telescope_up {env : Env} {g : State → Nat} {a b : Instr → State → State → Nat} :
    ∀ {p : List Instr} {s sf : State},
    (∀ i s s', i ∈ p → step env i s = some s' → g s + a i s s' ≤ g s' + b i s s') →
    run env p s = some sf →
    g s + runSum env a p s ≤ g sf + runSum env b p s := by
  intro p
  induction p with
  | nil =>
    intro s sf _ h
    simp only [run, Option.some.injEq] at h
    subst h
    simp [runSum]
  | cons i p ih =>
    intro s sf hstep h
    simp only [run] at h
    split at h
    · contradiction
    · rename_i s' hs
      have h1 := hstep i s s' (by simp) hs
      have h2 := ih (fun j t t' hj ht => hstep j t t' (by simp [hj]) ht) h
      simp only [runSum, hs]
      omega

/-- Downward telescoping along execution (`g s' + a <= g s + b` per step). -/
theorem run_telescope_down {env : Env} {g : State → Nat} {a b : Instr → State → State → Nat} :
    ∀ {p : List Instr} {s sf : State},
    (∀ i s s', i ∈ p → step env i s = some s' → g s' + a i s s' ≤ g s + b i s s') →
    run env p s = some sf →
    g sf + runSum env a p s ≤ g s + runSum env b p s := by
  intro p
  induction p with
  | nil =>
    intro s sf _ h
    simp only [run, Option.some.injEq] at h
    subst h
    simp [runSum]
  | cons i p ih =>
    intro s sf hstep h
    simp only [run] at h
    split at h
    · contradiction
    · rename_i s' hs
      have h1 := hstep i s s' (by simp) hs
      have h2 := ih (fun j t t' hj ht => hstep j t t' (by simp [hj]) ht) h
      simp only [runSum, hs]
      omega

/-- Monotonicity of `runSum` under pointwise step inequalities. -/
theorem runSum_le {env : Env} {f g : Instr → State → State → Nat}
    (hfg : ∀ i s s', step env i s = some s' → f i s s' ≤ g i s s') :
    ∀ (p : List Instr) (s : State), runSum env f p s ≤ runSum env g p s := by
  intro p
  induction p with
  | nil => intro s; simp [runSum]
  | cons i p ih =>
    intro s
    simp only [runSum]
    split
    · exact Nat.le_refl _
    · rename_i s' hs
      have := hfg i s s' hs
      have := ih s'
      omega

theorem runSum_add {env : Env} (f g : Instr → State → State → Nat) :
    ∀ (p : List Instr) (s : State),
    runSum env (fun i s s' => f i s s' + g i s s') p s = runSum env f p s + runSum env g p s := by
  intro p
  induction p with
  | nil => intro s; simp [runSum]
  | cons i p ih =>
    intro s
    simp only [runSum]
    split
    · rfl
    · rename_i s' _
      rw [ih s']
      omega

theorem runSum_mul {env : Env} (k : Nat) (f : Instr → State → State → Nat) :
    ∀ (p : List Instr) (s : State),
    runSum env (fun i s s' => k * f i s s') p s = k * runSum env f p s := by
  intro p
  induction p with
  | nil => intro s; simp [runSum]
  | cons i p ih =>
    intro s
    simp only [runSum]
    split
    · simp
    · rename_i s' _
      rw [ih s', Nat.mul_add]

theorem runSum_zero {env : Env} :
    ∀ (p : List Instr) (s : State), runSum env (fun _ _ _ => 0) p s = 0 := by
  intro p
  induction p with
  | nil => intro s; simp [runSum]
  | cons i p ih =>
    intro s
    simp only [runSum]
    split
    · rfl
    · rename_i s' _
      rw [ih s']

theorem run_append {env : Env} :
    ∀ (p q : List Instr) (s : State), run env (p ++ q) s = (run env p s).bind (run env q) := by
  intro p
  induction p with
  | nil => intro q s; simp [run]
  | cons i p ih =>
    intro q s
    simp only [List.cons_append, run]
    split
    · rfl
    · rename_i s' _
      exact ih q s'

/-- Shape of control instructions: pops at most one main-stack item, leaving altstack and op count unchanged. -/
theorem ctrl_shape {ex : Bool} {i : Instr} {t t' : State} (h : ctrl ex i t = some t') :
    (t'.main = t.main ∨ ∃ x, t.main = x :: t'.main) ∧ t'.alt = t.alt ∧ t'.ops = t.ops := by
  unfold ctrl at h
  repeat' split at h
  all_goals (try contradiction)
  all_goals (simp only [Option.some.injEq] at h; subst h)
  all_goals simp_all

/-- Counting invariance under `OP_ROLL`: moving element `n` to the head preserves `countP`. -/
theorem countP_roll {α : Type} (p : α → Bool) (r : List α) (n : Nat) (h : n < r.length) :
    (r[n] :: (r.take n ++ r.drop (n + 1))).countP p = r.countP p := by
  conv => rhs; rw [← List.take_append_drop n r, List.drop_eq_getElem_cons h]
  simp only [List.countP_cons, List.countP_append]
  omega

/-- `countP` on `take n` is at most `n`. -/
theorem countP_take_le {α : Type} (p : α → Bool) (r : List α) (n : Nat) :
    (r.take n).countP p ≤ n :=
  Nat.le_trans List.countP_le_length (by simp [List.length_take]; omega)

theorem countP_split {α : Type} (p : α → Bool) (r : List α) (n : Nat) :
    r.countP p = (r.take n).countP p + (r.drop n).countP p := by
  conv => lhs; rw [← List.take_append_drop n r]
  exact List.countP_append

theorem ite_one_le (c : Prop) [Decidable c] : (if c then 1 else 0) ≤ 1 := by
  split <;> omega

end StackBounds
