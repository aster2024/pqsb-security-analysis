/-
Concrete examples: step through schedules under a concrete oracle and check counts
in the Lean kernel via `decide` / `rfl`. These show tightness on concrete schedules
and show that dropping the pricing hypothesis breaks the cleanup lower bound.
-/
import StackBounds.Combined

namespace StackBounds.Examples

open StackBounds

/-- Demo oracle: identity hash, all signature and timelock checks succeed. (Theorems hold for any oracle.) -/
def demoEnv : Env where
  hash := fun _ b => b
  checkSig := fun _ _ _ => true
  checkMultiSig := fun _ _ _ => true
  lockOk := fun _ _ => true
  vfyOk := fun _ _ => true

/-- The `i`-th pool item (20 bytes). -/
def poolBytes (i : Nat) : Bytes := List.replicate 19 0xAA ++ [UInt8.ofNat i]
def isPoolDemo (b : Bytes) : Bool := b.length == 20 && b.take 19 == List.replicate 19 0xAA

theorem poolLong_demo : PoolLong isPoolDemo := by
  intro b hb
  simp only [isPoolDemo, Bool.and_eq_true, beq_iff_eq] at hb
  omega

def poolItem (i : Nat) : Item := ⟨poolBytes i, false⟩
def pool (n : Nat) : List Item := (List.range n).map poolItem
/-- Working number (tainted Script integer). -/
def wnum (v : Int) : Item := ⟨encodeNum v, true⟩

/-- Selection placeholder: pop depth for `OP_ROLL`, then drop the selected pool item. -/
def sel : List Instr := [.roll, .drop]

/-! ### Example 1: Three-tag schedule (`3DUP ADD V1 3DUP ADD V2 ADD V3`)

Top-to-bottom `[z, y, x]` = `[5, 4, 3]` above a 10-item pool. Three tag depths
`y+z, z+x, x+y`, followed by opening selections `z, y, x`, and two `OP_2DROP`
instructions clearing the remaining 4 pool items. -/

def threeTagS0 : State := { main := [wnum 5, wnum 4, wnum 3] ++ pool 10 }
def threeTagProg : List Instr :=
  [.dup3, .add] ++ sel ++ [.dup3, .add] ++ sel ++ [.add] ++ sel ++ sel ++ sel ++ sel ++
  [.drop2, .drop2, .push [1]]

/-- Counts: `W0 = 3`, `U = 6` (3 tags + 3 openings), `A = 3`, `D = 2`, `sum cap = 6`, `Wf = 0`.
Tight for Theorem K1 (`0 + 6 + 3 = 3 + 6`) and Corollary K3 (`D = ceil(6 / 3) = 2`). -/
theorem threeTag_counts :
    (run demoEnv threeTagProg threeTagS0).map (fun s => (W s, s.main.length, s.ops)) = some (0, 1, 19) ∧
    W threeTagS0 = 3 ∧ uses demoEnv threeTagProg threeTagS0 = 6 ∧ bins demoEnv threeTagProg threeTagS0 = 3 ∧
    copies demoEnv threeTagProg threeTagS0 = 2 ∧ caps demoEnv threeTagProg threeTagS0 = 6 ∧
    copiesEff demoEnv threeTagProg threeTagS0 = 2 := by
  decide

/-! ### Example 2: Cross-group shared-copy schedule (3+3+2+1 groups, 3 copies, 4 additions)

Nine initial depths: the first group on the main stack, the remaining six placed
on the altstack and pulled via `FROMALTSTACK`. Four tags: `w1+w2, w4+w5, w0+w3, w6+w7`. -/

def sharedCopyMain : List Item := [wnum 10, wnum 8, wnum 5] ++ pool 40
def sharedCopyAlt : List Item := [wnum 6, wnum 7, wnum 9, wnum 3, wnum 4, wnum 2]
def sharedCopyS0 : State := { main := sharedCopyMain, alt := sharedCopyAlt }
def sharedCopyProg : List Instr :=
  [.dup3] ++ sel ++ sel ++ sel ++ [.add] ++ sel ++
  [.fromAlt, .fromAlt, .fromAlt, .dup3] ++ sel ++ sel ++ sel ++ [.add] ++ sel ++ [.add] ++ sel ++
  [.fromAlt, .fromAlt, .dup2] ++ sel ++ sel ++ [.add] ++ sel ++
  [.fromAlt] ++ sel ++ List.replicate 13 .drop2

/-- Counts: `W0 = 9`, `U = 13` (9 openings + 4 tags), `A = 4`, `D = 3` (`3DUP`, `3DUP`, `2DUP`), `sum cap = 8`.
Tight for Theorem K1 (`0 + 13 + 4 = 9 + 8`) and Corollary K3 (`D = ceil((4 + 4) / 3) = 3`). -/
theorem sharedCopy_counts :
    (run demoEnv sharedCopyProg sharedCopyS0).map (fun s => (W s, s.main.length, s.ops)) = some (0, 1, 52) ∧
    W sharedCopyS0 = 9 ∧ uses demoEnv sharedCopyProg sharedCopyS0 = 13 ∧ bins demoEnv sharedCopyProg sharedCopyS0 = 4 ∧
    copies demoEnv sharedCopyProg sharedCopyS0 = 3 ∧ caps demoEnv sharedCopyProg sharedCopyS0 = 8 ∧
    copiesEff demoEnv sharedCopyProg sharedCopyS0 = 3 := by
  decide

/-! ### Example 3: Zero-signature CHECKMULTISIG read-back

`0 0 <L0> ... <L15> 16 CHECKMULTISIG`: pushes 16 pool items; one `CHECKMULTISIG`
costs `1 + 16 = 17` and leaves one fresh true item (`e = 0`). Cleanup bound: `ceil(16 / 2) = 8 <= 17`. -/

def msigProg : List Instr :=
  [.push [], .push []] ++ (List.range 16).map (fun i => .push (poolBytes i)) ++
  [.push [16], .checkMultiSig]

theorem msig_example :
    (run demoEnv msigProg { main := [] }).map (fun s => (s.main.map (·.bytes), s.ops)) =
      some ([[1]], 17) ∧
    pushes isPoolDemo demoEnv msigProg { main := [] } = 16 := by
  decide

/-! ### Example 4: Altstack and unexecuted-branch example

`<L1> <L2> 2DROP 0 IF <L3> DROP ENDIF <L4> TOALTSTACK <L5>`: pushes 4 pool items
(`L3` is in an unexecuted branch and is not pushed); unexecuted `DROP` still costs 1;
total op cost is 5; final main stack holds `L5` (`e = 1`) and altstack holds `L4`. -/

def altProg : List Instr :=
  [.push (poolBytes 1), .push (poolBytes 2), .drop2, .push [], .if_, .push (poolBytes 3), .drop,
   .endif, .push (poolBytes 4), .toAlt, .push (poolBytes 5)]

theorem alt_example :
    (run demoEnv altProg { main := [] }).map
        (fun s => (s.main.length, s.alt.length, s.ops, phi isPoolDemo s.main)) = some (1, 1, 5, 1) ∧
    pushes isPoolDemo demoEnv altProg { main := [] } = 4 := by
  decide

/-! ### Example 5: Dropping the pricing rule breaks the cleanup lower bound

An abstract verifier consuming 3 items at cost 1 (violating `k <= 2 * c`) clears
3 pool items at op cost 1, whereas `ceil((3 - 0) / 2) = 2`. Theorem C1 therefore
requires the pricing hypothesis for abstract `vfy` instructions; real witness-v0
opcodes consuming > 2 items (`WITHIN`, `CHECKMULTISIG`) are modeled directly. -/

theorem unpriced_counterexample :
    run demoEnv [.vfy 3 1, .push [1]] { main := pool 3 } =
      some { main := [⟨[1], false⟩], pc := 2, ops := 1 } ∧
    phi isPoolDemo (pool 3) = 3 ∧
    ¬ (Instr.vfy 3 1).priced ∧
    ¬ ((phi isPoolDemo (pool 3) - 0 + 1) / 2 ≤ 1) := by
  refine ⟨rfl, by decide, by simp [Instr.priced], by decide⟩

theorem unpriced_counterexample_clean :
    State.cleanSuccess { main := [⟨[1], false⟩], pc := 2, ops := 1 } :=
  ⟨rfl, _, rfl, rfl⟩

/-! ### Example 6: Tightness instance (`R = 5`, two `OP_2DROP`, cost `2 = floor(5 / 2)`) -/

theorem tight_example :
    (run demoEnv [.drop2, .drop2] { main := pool 5 }).map
      (fun s => (s.main.length, s.ops, phi isPoolDemo s.main)) = some (1, 2, 1) := by
  decide

/-! ### Examples 7 and 8: Separating `caps` and `copiesEff` (`D_c`)

Example 7: executing `OP_1 OP_DUP OP_DROP` from an empty stack duplicates an untainted
constant, giving `sum cap = 1`, `D = 1`, and `D_c = 0`. Thus `sum cap <= 3 * D_c` fails
in general; the valid inequalities are `sum cap <= 3 * D` (`caps_le`) and
`W_f + U + A <= W0 + 3 * D_c` (`copy_bound_eff`). -/

def dupDropProg : List Instr := [.push [1], .dup, .drop]

theorem dup_drop_example :
    (run demoEnv dupDropProg { main := [] }).map (fun s => (s.main.length, s.ops)) = some (1, 2) ∧
    caps demoEnv dupDropProg { main := [] } = 1 ∧ copies demoEnv dupDropProg { main := [] } = 1 ∧
    copiesEff demoEnv dupDropProg { main := [] } = 0 := by
  decide

/-- Example 8: initial stack `[1*, 2, 0*]` (starred items are working numbers) running
`PICK NIP PICK PICK 2DROP OP_1`. `W` follows `2, 2, 2, 2, 2, 0, 0`, never strictly increasing,
yet each `PICK` pops a working depth and copies a working number, so `incStep` counts all three
(`D_c = 3`), with `W0 = 2`, `U = 3`, `A = 0`, cost 5. For `G = all steps`, `cost(G) = 5` while
`cost(G \ CA) = 2` (`NIP`, `2DROP`), showing why Corollary K6 uses `cost(G \ CA)`. -/
def pickNipS0 : State := { main := [wnum 1, ⟨encodeNum 2, false⟩, wnum 0] }
def pickNipProg : List Instr := [.pick, .nip, .pick, .pick, .drop2, .push [1]]

theorem pick_nip_example :
    (run demoEnv pickNipProg pickNipS0).map (fun s => (W s, s.main.length, s.ops)) =
      some (0, 1, 5) ∧
    W pickNipS0 = 2 ∧ uses demoEnv pickNipProg pickNipS0 = 3 ∧
    bins demoEnv pickNipProg pickNipS0 = 0 ∧ copies demoEnv pickNipProg pickNipS0 = 3 ∧
    copiesEff demoEnv pickNipProg pickNipS0 = 3 ∧
    costOn demoEnv (fun _ _ => true) pickNipProg pickNipS0 = 5 ∧
    costOn demoEnv (fun i s => true && !caStep i s) pickNipProg pickNipS0 = 2 := by
  decide

end StackBounds.Examples
