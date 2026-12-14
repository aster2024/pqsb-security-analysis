/-
Part 2: Cleanup lower bound.

Marked pool items are identified by a byte predicate `isPool : Bytes -> Bool`
satisfying `PoolLong isPool`: every marked item has length > 4 bytes (20-byte
HASH160 values in the companion layouts). Hence a marked item cannot decode as
a 4-byte Script number (PICK/ROLL depth, arithmetic operand, or CHECKMULTISIG
count) and cannot be the empty NULLDUMMY element.

Potential `Phi` = number of marked items on the main stack (including copies).
Core lemma `step_phi`: each step satisfies
`Phi(s) + [executed marked push] + 2 * ops(s) <= Phi(s') + 2 * ops(s')`,
so each priced op reduces `Phi` by at most two.
-/
import StackBounds.Basic

namespace StackBounds

variable (isPool : Bytes → Bool)

/-- Marked pool items have byte length strictly greater than 4. -/
def PoolLong : Prop := ∀ b, isPool b = true → 4 < b.length

/-- Potential: count of marked items on the main stack. -/
def phi (l : List Item) : Nat := l.countP (fun x => isPool x.bytes)

/-- Indicator for whether an instruction pushes a marked item. -/
def pushP : Instr → Nat
  | .push b => if isPool b then 1 else 0
  | _ => 0

/-- Indicator for an executed push of a marked item (unexecuted branches do not push). -/
def pushPool (i : Instr) (s : State) : Nat := if s.fExec then pushP isPool i else 0

variable {isPool}

theorem not_pool_of_num4 (hP : PoolLong isPool) {x : Item} {n : Int} (h : num4 x = some n) :
    isPool x.bytes = false := by
  have hl := length_le_of_decodeNum h
  cases hb : isPool x.bytes
  · rfl
  · have := hP _ hb; omega

theorem not_pool_nil (hP : PoolLong isPool) {x : Item} (h : x.bytes = []) : isPool x.bytes = false := by
  cases hb : isPool x.bytes
  · rfl
  · have := hP _ hb; rw [h] at this; simp at this

/-- CHECKMULTISIG consumes `n + m + 3` items; two counts are 4-byte numbers and dummy is empty,
so at most `n + m <= 2 * n` marked items are consumed at op cost `1 + n`. -/
theorem multisig_phi (hP : PoolLong isPool) {env : Env} {vf : Bool} {t t' : State}
    (h : multisig env vf t = some t') :
    phi isPool t.main ≤ phi isPool t'.main + 2 + 2 * (t'.ops - t.ops) ∧ t.ops ≤ t'.ops := by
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
                  have e1 := countP_split (fun x : Item => isPool x.bytes) r1 n.toNat
                  have e2 := countP_split (fun x : Item => isPool x.bytes) r3 m.toNat
                  have k1 := countP_take_le (fun x : Item => isPool x.bytes) r1 n.toNat
                  have k2 := countP_take_le (fun x : Item => isPool x.bytes) r3 m.toNat
                  rw [hr1] at e1
                  rw [hr3] at e2
                  have pn := not_pool_of_num4 hP hn
                  have pm := not_pool_of_num4 hP hmm
                  have pd := not_pool_nil hP hd
                  simp only [List.countP_cons, pm, pd] at e1 e2
                  have hmn : m.toNat ≤ n.toNat := by omega
                  split at h
                  · split at h
                    · simp only [Option.some.injEq] at h
                      subst h
                      simp only [phi, hm, List.countP_cons, pn]
                      simp at e1 e2 ⊢
                      omega
                    · contradiction
                  · simp only [Option.some.injEq] at h
                    subst h
                    simp only [phi, hm, List.countP_cons, pn]
                    simp at e1 e2 ⊢
                    omega
                · contradiction
              · contradiction
            · contradiction
        · contradiction
      · contradiction
  · contradiction

/-- Single executed non-control instruction: marked-item drop is at most `2 * opCost`. -/
theorem exec_phi (hP : PoolLong isPool) {env : Env} {i : Instr} {t t' : State}
    (hpr : i.priced) (h : exec env i t = some t') :
    phi isPool t.main + pushP isPool i ≤ phi isPool t'.main + 2 * i.baseCost + 2 * (t'.ops - t.ops)
      ∧ t.ops ≤ t'.ops := by
  cases i
  case checkMultiSig =>
    have := multisig_phi hP h; simp only [Instr.baseCost, pushP]; omega
  case checkMultiSigVerify =>
    have := multisig_phi hP h; simp only [Instr.baseCost, pushP]; omega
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
          have e := countP_roll (fun x : Item => isPool x.bytes) r n.toNat hc.2
          have := ite_one_le (isPool x.bytes = true)
          simp only [List.countP_cons, List.countP_append] at e
          simp only [phi, hm, List.countP_cons, List.countP_append, pushP, Instr.baseCost]
          omega
        · contradiction
      · contradiction
    · contradiction
  case within =>
    simp only [exec] at h
    split at h
    · rename_i a b c r hm
      split at h
      · rename_i vx vmn vmx hx hmn hmx
        simp only [Option.some.injEq] at h
        subst h
        simp only [phi, hm, List.countP_cons, not_pool_of_num4 hP hx, not_pool_of_num4 hP hmn,
          not_pool_of_num4 hP hmx, pushP, Instr.baseCost]
        simp
        omega
      · contradiction
    · contradiction
  case vfy k c =>
    simp only [exec] at h
    split at h
    · simp only [Option.some.injEq] at h
      subst h
      simp only [Instr.priced] at hpr
      have e := countP_split (fun x : Item => isPool x.bytes) t.main k
      have := countP_take_le (fun x : Item => isPool x.bytes) t.main k
      simp only [phi, pushP, Instr.baseCost]
      omega
    · contradiction
  all_goals simp only [exec] at h
  all_goals (repeat' split at h)
  all_goals (try contradiction)
  all_goals (simp only [Option.some.injEq] at h; subst h)
  all_goals (simp_all [phi, List.countP_cons, Instr.baseCost, pushP])
  all_goals ((repeat' split) <;> omega)

/-- Single-step lemma: `Phi(s) + [marked push] + 2 * ops(s) <= Phi(s') + 2 * ops(s')`
and `ops` is non-decreasing. Each priced op removes at most 2 marked items. -/
theorem step_phi (hP : PoolLong isPool) {env : Env} {i : Instr} {s s' : State}
    (hpr : i.priced) (h : step env i s = some s') :
    phi isPool s.main + pushPool isPool i s + 2 * s.ops ≤ phi isPool s'.main + 2 * s'.ops
      ∧ s.ops ≤ s'.ops := by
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
          obtain ⟨hm, _, ho⟩ := ctrl_shape hr
          have hpush : pushP isPool i = 0 := by cases i <;> simp_all [Instr.isCtrl, pushP]
          have hb : i.baseCost = 1 := by cases i <;> simp_all [Instr.isCtrl, Instr.baseCost]
          simp only [pushPool, hpush, ite_self]
          rcases hm with hm | ⟨x, hm⟩
          · simp only [hm, ho, hb]
            omega
          · have := ite_one_le (isPool x.bytes = true)
            simp only [phi, ho, hb] at hm ⊢
            rw [hm, List.countP_cons]
            omega
        · split at hr
          · rename_i _ hex
            have := exec_phi hP hpr hr
            simp only [pushPool, hex, ite_true]
            simp only at this
            omega
          · rename_i _ hex
            simp only [Option.some.injEq] at hr
            subst hr
            simp [pushPool, hex]
            omega
      · contradiction
  · contradiction

/-- Op-count monotonicity (requires no pool or pricing hypotheses). -/
theorem exec_ops_le {env : Env} {i : Instr} {t t' : State} (h : exec env i t = some t') :
    t.ops ≤ t'.ops := by
  have hP0 : PoolLong (fun _ => false) := by intro b hb; simp at hb
  cases i
  case checkMultiSig => exact (multisig_phi hP0 h).2
  case checkMultiSigVerify => exact (multisig_phi hP0 h).2
  all_goals simp only [exec] at h
  all_goals (repeat' split at h)
  all_goals (try contradiction)
  all_goals (simp only [Option.some.injEq] at h; subst h)
  all_goals simp

theorem step_ops_le {env : Env} {i : Instr} {s s' : State} (h : step env i s = some s') :
    s.ops ≤ s'.ops := by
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
        · have := (ctrl_shape hr).2.2
          simp only at this
          omega
        · split at hr
          · have := exec_ops_le hr
            simp only at this
            omega
          · simp only [Option.some.injEq] at hr
            subst hr
            simp
      · contradiction
  · contradiction

theorem run_ops_le {env : Env} {p : List Instr} {s sf : State} (h : run env p s = some sf) :
    s.ops ≤ sf.ops := by
  have := run_telescope_up (g := fun s => s.ops) (a := fun _ _ _ => 0) (b := fun _ _ _ => 0)
    (fun _ _ _ _ ht => by have := step_ops_le ht; omega) h
  simpa [runSum_zero] using this

/-! ### Full-run theorems -/

variable (isPool) in
/-- Number of marked items actually pushed onto the stack during execution. -/
def pushes (env : Env) (p : List Instr) (s : State) : Nat :=
  runSum env (fun i s _ => pushPool isPool i s) p s

/-- Full-run potential inequality: `Phi(s0) + pushes + 2 * ops(s0) <= Phi(sf) + 2 * ops(sf)`. -/
theorem run_phi (hP : PoolLong isPool) {env : Env} {p : List Instr} {s sf : State}
    (hpr : ∀ i ∈ p, i.priced) (h : run env p s = some sf) :
    phi isPool s.main + pushes isPool env p s + 2 * s.ops ≤ phi isPool sf.main + 2 * sf.ops := by
  have := run_telescope_up (g := fun s => phi isPool s.main + 2 * s.ops)
    (a := fun i s _ => pushPool isPool i s) (b := fun _ _ _ => 0)
    (fun i t t' hi ht => by have := (step_phi hP (hpr i hi) ht).1; omega) h
  simp only [runSum_zero] at this
  unfold pushes
  omega

/-- Cleanup lower bound (Theorem C1): let `R = Phi(s0) + pushes` and suppose at most `e`
marked items remain on the final main stack with every abstract `vfy` priced.
Then total op cost is at least `ceil((R - e) / 2)`, written `(R - e + 1) / 2` in `Nat`. -/
theorem cleanup_lower_bound (hP : PoolLong isPool) {env : Env} {p : List Instr} {s₀ sf : State}
    {e : Nat} (hpr : ∀ i ∈ p, i.priced) (h : run env p s₀ = some sf)
    (he : phi isPool sf.main ≤ e) :
    (phi isPool s₀.main + pushes isPool env p s₀ - e + 1) / 2 ≤ sf.ops - s₀.ops := by
  have := run_phi hP hpr h
  omega

/-- A `CLEANSTACK` final state has a single main-stack item, hence at most one marked item. -/
theorem phi_le_one_of_clean {s : State} (h : s.cleanSuccess) : phi isPool s.main ≤ 1 := by
  obtain ⟨_, x, hx, _⟩ := h
  simp only [phi, hx, List.countP_cons, List.countP_nil]
  split <;> omega

/-- Corollary C2 (`CLEANSTACK`, `e = 1`): op cost >= `ceil((R - 1) / 2) = floor(R / 2)`. -/
theorem cleanup_cleanstack (hP : PoolLong isPool) {env : Env} {p : List Instr} {s₀ sf : State}
    (hpr : ∀ i ∈ p, i.priced) (h : run env p s₀ = some sf) (hc : sf.cleanSuccess) :
    (phi isPool s₀.main + pushes isPool env p s₀) / 2 ≤ sf.ops - s₀.ops := by
  have := cleanup_lower_bound hP hpr h (phi_le_one_of_clean hc)
  omega

/-- Corollary C3 (`e = 0`): if the final main stack contains no marked item (e.g., a fresh
boolean from a trailing CHECKSIG), op cost >= `ceil(R / 2)`. -/
theorem cleanup_cleanstack_fresh (hP : PoolLong isPool) {env : Env} {p : List Instr}
    {s₀ sf : State} (hpr : ∀ i ∈ p, i.priced) (h : run env p s₀ = some sf)
    (hx : ∀ x ∈ sf.main, isPool x.bytes = false) :
    (phi isPool s₀.main + pushes isPool env p s₀ + 1) / 2 ≤ sf.ops - s₀.ops := by
  have h0 : phi isPool sf.main ≤ 0 := by
    have : phi isPool sf.main = 0 := by
      unfold phi
      rw [List.countP_eq_zero]
      intro x hm
      simp [hx x hm]
    omega
  have := cleanup_lower_bound hP hpr h h0
  omega

/-! ### Overlap deduction (`cost(F) + ceil(max(0, R - e - d) / 2)`)

`F i s` selects a subset of steps (e.g., already-accounted core instructions,
indexed by `s.pc`). `costOn F` sums their op costs and `dropOn F` sums their
net marked-item reductions `d`. -/

variable (isPool) in
def costOn (env : Env) (F : Instr → State → Bool) (p : List Instr) (s : State) : Nat :=
  runSum env (fun i s s' => if F i s then s'.ops - s.ops else 0) p s

variable (isPool) in
def dropOn (env : Env) (F : Instr → State → Bool) (p : List Instr) (s : State) : Nat :=
  runSum env (fun i s s' =>
    if F i s then phi isPool s.main + pushPool isPool i s - phi isPool s'.main else 0) p s

/-- Theorem C4 (overlap deduction): `R + 2 * cost(F) <= Phi(sf) + d + 2 * totalOps`.
Equivalently, total op cost is at least `cost(F) + ceil((R - e - d) / 2)`. -/
theorem cleanup_overlap (hP : PoolLong isPool) {env : Env} {p : List Instr} {s₀ sf : State}
    (F : Instr → State → Bool) (hpr : ∀ i ∈ p, i.priced) (h : run env p s₀ = some sf) :
    phi isPool s₀.main + pushes isPool env p s₀ + 2 * costOn env F p s₀
      ≤ phi isPool sf.main + dropOn isPool env F p s₀ + 2 * (sf.ops - s₀.ops) := by
  have key := run_telescope_up (g := fun s => phi isPool s.main + 2 * s.ops)
    (a := fun i s s' => pushPool isPool i s + 2 * (if F i s then s'.ops - s.ops else 0))
    (b := fun i s s' =>
      if F i s then phi isPool s.main + pushPool isPool i s - phi isPool s'.main else 0)
    (fun i t t' hi ht => by
      have h1 := step_phi hP (hpr i hi) ht
      split <;> omega) h
  rw [runSum_add, runSum_mul] at key
  have := run_ops_le h
  unfold pushes costOn dropOn
  omega

theorem costOn_le {env : Env} {p : List Instr} {s₀ sf : State} (F : Instr → State → Bool)
    (h : run env p s₀ = some sf) : costOn env F p s₀ ≤ sf.ops - s₀.ops := by
  have key := run_telescope_up (g := fun s => s.ops)
    (a := fun i s s' => if F i s then s'.ops - s.ops else 0) (b := fun _ _ _ => 0)
    (fun i t t' _ ht => by
      have := step_ops_le ht
      split <;> omega) h
  rw [runSum_zero] at key
  unfold costOn
  omega

/-- Corollary: `totalOps >= cost(F) + ceil((R - e - d) / 2)`. -/
theorem cleanup_overlap' (hP : PoolLong isPool) {env : Env} {p : List Instr} {s₀ sf : State}
    {e : Nat} (F : Instr → State → Bool) (hpr : ∀ i ∈ p, i.priced) (h : run env p s₀ = some sf)
    (he : phi isPool sf.main ≤ e) :
    costOn env F p s₀ + (phi isPool s₀.main + pushes isPool env p s₀ - e
        - dropOn isPool env F p s₀ + 1) / 2 ≤ sf.ops - s₀.ops := by
  have := cleanup_overlap hP F hpr h
  have := costOn_le F h
  omega

/-! ### Tightness of the cleanup bound -/

theorem step_drop2 (env : Env) (s : State) (a b : Item) (r : List Item) (hm : s.main = a :: b :: r)
    (hc : s.cond = []) (ho : s.ops + 1 ≤ maxOps) (hs : r.length + s.alt.length ≤ maxStack) :
    step env .drop2 s = some { s with main := r, pc := s.pc + 1, ops := s.ops + 1 } := by
  simp [step, Instr.staticOk, Instr.isCtrl, State.fExec, hc, exec, hm, Instr.baseCost]
  omega

theorem run_drop2s (env : Env) : ∀ (k : Nat) (s : State), s.cond = [] →
    2 * k ≤ s.main.length → s.ops + k ≤ maxOps → s.main.length + s.alt.length ≤ maxStack →
    run env (List.replicate k .drop2) s =
      some { s with main := s.main.drop (2 * k), pc := s.pc + k, ops := s.ops + k } := by
  intro k
  induction k with
  | zero => intro s _ _ _ _; simp [run]
  | succ k ih =>
    intro s hc hl ho hs
    obtain ⟨main, alt, cond, pc, sep, ops⟩ := s
    simp only at hc hl ho hs
    subst hc
    match main, hl with
    | a :: b :: r, hl =>
      simp only [List.replicate_succ, run]
      rw [step_drop2 env _ a b r rfl rfl (by simp only; omega) (by simp at hs ⊢; omega)]
      simp only
      rw [ih _ rfl (by simp at hl ⊢; omega) (by simp only; omega) (by simp at hs ⊢; omega)]
      simp only [List.length_cons] at hl
      have : 2 * (k + 1) = 2 * k + 2 := by omega
      simp [this, Nat.add_assoc, Nat.add_comm 1 k]

/-- Theorem C5 (tightness): for `R <= 402` marked truthy items of length <= 520 bytes
(Bitcoin Core witness-entry check), `{ main := l }` is a valid witness-v0 entry state,
and `floor(R / 2)` executions of `OP_2DROP` (plus `push [1]` when `R` is even) achieve
`CLEANSTACK` with op cost `floor(R / 2)` and `e = R mod 2`, matching Theorem C1 and Corollary C2. -/
theorem cleanup_tight (hP : PoolLong isPool) (env : Env) (l : List Item)
    (hpool : ∀ x ∈ l, isPool x.bytes = true) (htrue : ∀ x ∈ l, castToBool x.bytes = true)
    (hlen : ∀ x ∈ l, x.bytes.length ≤ 520) (hR : l.length ≤ 402) :
    State.witnessEntry { main := l } ∧
    ∃ p sf, run env p { main := l } = some sf ∧ sf.cleanSuccess ∧ sf.ops = l.length / 2 ∧
      phi isPool sf.main = l.length % 2 ∧ (∀ i ∈ p, i.priced) := by
  refine ⟨⟨rfl, rfl, rfl, rfl, rfl, hlen⟩, ?_⟩
  refine ⟨List.replicate (l.length / 2) .drop2 ++
      (if l.length % 2 = 0 then [Instr.push [1]] else []), ?_⟩
  have hd := run_drop2s env (l.length / 2) { main := l } rfl (by simp; omega)
    (by simp [maxOps]; omega) (by simp [maxStack]; omega)
  rw [run_append, hd, Option.bind_some]
  have hlen : (l.drop (2 * (l.length / 2))).length = l.length % 2 := by simp; omega
  split
  · rename_i heven
    have hnil : l.drop (2 * (l.length / 2)) = [] := by
      apply List.eq_nil_of_length_eq_zero; omega
    have hpush : isPool [1] = false := by
      cases hb : isPool [1]
      · rfl
      · have := hP _ hb; simp at this
    refine ⟨{ main := [⟨[1], false⟩], pc := l.length / 2 + 1, ops := l.length / 2 }, ?_, ?_, ?_, ?_, ?_⟩
    · simp [run, step, Instr.staticOk, Instr.isCtrl, State.fExec, exec, Instr.baseCost,
        hnil, maxOps, maxStack]
      simp [show l.length / 2 ≤ 201 by omega]
    · exact ⟨rfl, _, rfl, rfl⟩
    · rfl
    · simp [phi, hpush]; omega
    · intro i hi; simp at hi; rcases hi with hi | hi
      · rw [hi.2]; trivial
      · rw [hi]; trivial
  · rename_i hodd
    obtain ⟨x, hx⟩ := List.length_eq_one_iff.mp (by omega : (l.drop (2 * (l.length / 2))).length = 1)
    have hxl : x ∈ l := List.mem_of_mem_drop (by rw [hx]; simp)
    refine ⟨_, rfl, ?_, ?_, ?_, ?_⟩
    · exact ⟨rfl, x, by simp [hx], htrue x hxl⟩
    · simp
    · simp [phi, hx, hpool x hxl]; omega
    · intro i hi; simp at hi; rw [hi.2]; trivial

/-- Corollary C5': specialization to 20-byte truthy pool items (`R <= 402`). -/
theorem cleanup_tight_20 (hP : PoolLong isPool) (env : Env) (l : List Item)
    (hpool : ∀ x ∈ l, isPool x.bytes = true) (htrue : ∀ x ∈ l, castToBool x.bytes = true)
    (h20 : ∀ x ∈ l, x.bytes.length = 20) (hR : l.length ≤ 402) :
    State.witnessEntry { main := l } ∧
    ∃ p sf, run env p { main := l } = some sf ∧ sf.cleanSuccess ∧ sf.ops = l.length / 2 ∧
      phi isPool sf.main = l.length % 2 ∧ (∀ i ∈ p, i.priced) :=
  cleanup_tight hP env l hpool htrue (fun x hx => by rw [h20 x hx]; omega) hR

end StackBounds
