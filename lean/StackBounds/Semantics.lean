/-
Formal semantics of the witness-v0 Bitcoin Script stack machine.

* A stack element `Item` pairs a byte string with a working-number taint bit `work`.
  The taint bit is used only for Part 3 counting; execution inspects bytes only
  (non-interference is proved in `Erase.lean`).
* Marked pool items are not tracked by an extra bit; they are identified by a byte
  predicate `isPool : Bytes -> Bool`, so copies of a marked item are also marked.
* `State` holds main stack, altstack, condition stack `vfExec`, program counter `pc`,
  last executed `CODESEPARATOR` position `sep`, and op counter `nOpCount`.
* Every opcode pays its static base cost first (pushes and `OP_RESERVED` cost 0;
  all other opcodes cost 1, even in unexecuted branches); `CHECKMULTISIG[VERIFY]`
  adds the public-key count `n` when executed. Exceeding 201 ops or 1000 total
  stack items fails.
* Cryptography (hashes, signatures), timelocks, and abstract verification checks
  are parameterized by an oracle `Env`; all theorems hold for every `Env`.
-/
import StackBounds.Bytes

namespace StackBounds

/-- Stack item: byte payload and working-number taint bit. -/
structure Item where
  bytes : Bytes
  work : Bool := false
deriving Repr

inductive HashOp | ripemd160 | sha1 | sha256 | hash160 | hash256
deriving DecidableEq, Repr

/-- Unary numeric opcodes: `OP_1ADD`, `OP_1SUB`, `OP_NEGATE`, `OP_ABS`, `OP_NOT`, `OP_0NOTEQUAL`. -/
inductive UnOp | add1 | sub1 | negate | abs | not | nonzero
deriving DecidableEq, Repr

/-- Binary numeric opcodes: `OP_ADD`, `OP_SUB`, `OP_BOOLAND`, `OP_BOOLOR`, `OP_NUMEQUAL`, `OP_NUMNOTEQUAL`,
`OP_LESSTHAN`, `OP_GREATERTHAN`, `OP_LESSTHANOREQUAL`, `OP_GREATERTHANOREQUAL`, `OP_MIN`, `OP_MAX`. -/
inductive BinOp | add | sub | boolAnd | boolOr | numEq | numNe | lt | gt | le | ge | min | max
deriving DecidableEq, Repr

def boolNum (b : Bool) : Int := if b then 1 else 0

def UnOp.eval : UnOp → Int → Int
  | .add1, x => x + 1
  | .sub1, x => x - 1
  | .negate, x => -x
  | .abs, x => if x < 0 then -x else x
  | .not, x => boolNum (x == 0)
  | .nonzero, x => boolNum (x != 0)

/-- `eval a b`: `a` is second-from-top (pushed earlier), `b` is top, matching Bitcoin Core `bn1`, `bn2`. -/
def BinOp.eval : BinOp → Int → Int → Int
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .boolAnd, a, b => boolNum (a != 0 && b != 0)
  | .boolOr, a, b => boolNum (a != 0 || b != 0)
  | .numEq, a, b => boolNum (a == b)
  | .numNe, a, b => boolNum (a != b)
  | .lt, a, b => boolNum (decide (a < b))
  | .gt, a, b => boolNum (decide (a > b))
  | .le, a, b => boolNum (decide (a ≤ b))
  | .ge, a, b => boolNum (decide (a ≥ b))
  | .min, a, b => if a < b then a else b
  | .max, a, b => if a < b then b else a

/-- Instructions covering all opcodes that can appear in a succeeding witness-v0 execution
(disabled opcodes and `OP_VERIF`/`OP_VERNOTIF` fail even in unexecuted branches). -/
inductive Instr
  /-- Data push (`OP_0`, direct push, `PUSHDATA1/2/4`, `OP_1NEGATE`, `OP_1`..`OP_16`); op cost 0. -/
  | push (b : Bytes)
  /-- `OP_RESERVED` (`0x50`): op cost 0 (<= `OP_16`), fails if executed. -/
  | reserved
  /-- Priced opcodes that fail if executed: `OP_VER`, `OP_RETURN`, `OP_RESERVED1/2`, `0xba`..`0xff`. -/
  | invalid
  /-- `OP_NOP`, `OP_NOP1`, `OP_NOP4`..`OP_NOP10`. -/
  | nop
  | codesep
  /-- `OP_CHECKLOCKTIMEVERIFY` / `OP_CHECKSEQUENCEVERIFY`. -/
  | cltv | csv
  | if_ | notif | else_ | endif
  | verify
  | toAlt | fromAlt
  | drop2 | dup2 | dup3 | over2 | rot2 | swap2
  | ifdup | depth | drop | dup | nip | over | pick | roll | rot | swap | tuck
  | size
  | equal | equalVerify
  | un (op : UnOp)
  | bin (op : BinOp)
  | numEqualVerify
  | within
  | hash (op : HashOp)
  | checkSig | checkSigVerify | checkMultiSig | checkMultiSigVerify
  /-- Abstract verification opcode: consumes `k` top items, pays static cost `c`, checked by oracle, pushes nothing. -/
  | vfy (k c : Nat)
deriving Repr

/-- Shorthand for `OP_ADD`. -/
abbrev Instr.add : Instr := .bin .add

/-- Static op cost: Bitcoin Core charges 1 for every parsed opcode > `OP_16` (executed or not). -/
def Instr.baseCost : Instr → Nat
  | .push _ => 0
  | .reserved => 0
  | .vfy _ c => c
  | _ => 1

/-- Control-flow opcodes (processed even in unexecuted branches). -/
def Instr.isCtrl : Instr → Bool
  | .if_ | .notif | .else_ | .endif => true
  | _ => false

/-- Static push-size check: payloads must be <= 520 bytes (enforced even in unexecuted branches). -/
def Instr.staticOk : Instr → Bool
  | .push b => decide (b.length ≤ 520)
  | _ => true

/-- Pricing rule for abstract verifiers: at most two items consumed per op-cost unit; trivially true otherwise. -/
def Instr.priced : Instr → Prop
  | .vfy k c => k ≤ 2 * c
  | _ => True

/-- Oracle environment. -/
structure Env where
  hash : HashOp → Bytes → Bytes
  /-- `CHECKSIG`: `(last CODESEPARATOR pc, sig, pubkey) -> result` (transaction digest fixed inside). -/
  checkSig : Nat → Bytes → Bytes → Bool
  /-- `CHECKMULTISIG`: `(last CODESEPARATOR pc, sigs, pubkeys) -> result`. -/
  checkMultiSig : Nat → List Bytes → List Bytes → Bool
  /-- `CLTV` (`true`) / `CSV` (`false`) check on a non-negative locktime/sequence value. -/
  lockOk : Bool → Int → Bool
  /-- Oracle predicate for abstract `vfy k c`. -/
  vfyOk : Nat → List Bytes → Bool

/-- Machine state. Stacks are lists with the top element at the head. -/
structure State where
  main : List Item
  alt : List Item := []
  /-- Condition stack `vfExec` (innermost branch at the head). -/
  cond : List Bool := []
  /-- Index of the next instruction. -/
  pc : Nat := 0
  /-- Position after the last executed `CODESEPARATOR`. -/
  sep : Nat := 0
  /-- Op counter `nOpCount`. -/
  ops : Nat := 0
deriving Repr

/-- Whether execution is currently active (no `false` in `vfExec`). -/
def State.fExec (s : State) : Bool := s.cond.all id

def numItem (v : Int) (w : Bool) : Item := ⟨encodeNum v, w⟩
def boolItem (b : Bool) (w : Bool) : Item := ⟨boolBytes b, w⟩

/-- Control-flow step. `ex` is `fExec` before the instruction. -/
def ctrl (ex : Bool) (i : Instr) (s : State) : Option State :=
  match i with
  | .if_ | .notif =>
    if ex then
      match s.main with
      | x :: r =>
        let v := castToBool x.bytes
        let v := match i with | .notif => !v | _ => v
        some { s with main := r, cond := v :: s.cond }
      | [] => none
    else some { s with cond := false :: s.cond }
  | .else_ =>
    match s.cond with
    | c :: r => some { s with cond := (!c) :: r }
    | [] => none
  | .endif =>
    match s.cond with
    | _ :: r => some { s with cond := r }
    | [] => none
  | _ => none

/-- Script integer of at most 4 bytes. -/
def num4 (x : Item) : Option Int := decodeNum 4 x.bytes

/-- `CHECKMULTISIG[VERIFY]`. Stack (top-to-bottom): `n`, `n` pubkeys, `m`, `m` sigs, `dummy`.
Requires `0 <= n <= 20`, `0 <= m <= n`, empty `dummy` (BIP 147 `NULLDUMMY`); adds `n` to `ops`. -/
def multisig (env : Env) (vf : Bool) (s : State) : Option State :=
  match s.main with
  | nk :: r1 =>
    match num4 nk with
    | none => none
    | some n =>
      if 0 ≤ n ∧ n ≤ 20 ∧ n.toNat ≤ r1.length then
        match r1.drop n.toNat with
        | mk :: r3 =>
          match num4 mk with
          | none => none
          | some m =>
            if 0 ≤ m ∧ m ≤ n ∧ m.toNat ≤ r3.length then
              match r3.drop m.toNat with
              | dummy :: r5 =>
                if dummy.bytes = [] then
                  let keys := r1.take n.toNat
                  let sigs := r3.take m.toNat
                  let ok := env.checkMultiSig s.sep (sigs.map (·.bytes)) (keys.map (·.bytes))
                  let w := nk.work || keys.any (·.work) || mk.work || sigs.any (·.work) || dummy.work
                  if vf then
                    if ok then some { s with main := r5, ops := s.ops + n.toNat } else none
                  else some { s with main := boolItem ok w :: r5, ops := s.ops + n.toNat }
                else none
              | [] => none
            else none
        | [] => none
      else none
  | [] => none

/-- Effect of a non-control opcode when active (`ops` and `pc` are already incremented in `step`). -/
def exec (env : Env) : Instr → State → Option State
  | .push b, s => some { s with main := ⟨b, false⟩ :: s.main }
  | .reserved, _ => none
  | .invalid, _ => none
  | .nop, s => some s
  | .codesep, s => some { s with sep := s.pc }
  | .cltv, s =>
    match s.main with
    | x :: _ => match decodeNum 5 x.bytes with
      | some v => if 0 ≤ v ∧ env.lockOk true v then some s else none
      | none => none
    | [] => none
  | .csv, s =>
    match s.main with
    | x :: _ => match decodeNum 5 x.bytes with
      | some v => if 0 ≤ v ∧ env.lockOk false v then some s else none
      | none => none
    | [] => none
  | .verify, s =>
    match s.main with
    | x :: r => if castToBool x.bytes then some { s with main := r } else none
    | [] => none
  | .toAlt, s =>
    match s.main with
    | x :: r => some { s with main := r, alt := x :: s.alt }
    | [] => none
  | .fromAlt, s =>
    match s.alt with
    | x :: r => some { s with main := x :: s.main, alt := r }
    | [] => none
  | .drop2, s =>
    match s.main with
    | _ :: _ :: r => some { s with main := r }
    | _ => none
  | .dup2, s =>
    match s.main with
    | a :: b :: r => some { s with main := a :: b :: a :: b :: r }
    | _ => none
  | .dup3, s =>
    match s.main with
    | a :: b :: c :: r => some { s with main := a :: b :: c :: a :: b :: c :: r }
    | _ => none
  | .over2, s =>
    match s.main with
    | a :: b :: c :: d :: r => some { s with main := c :: d :: a :: b :: c :: d :: r }
    | _ => none
  | .rot2, s =>
    match s.main with
    | a :: b :: c :: d :: e :: f :: r => some { s with main := e :: f :: a :: b :: c :: d :: r }
    | _ => none
  | .swap2, s =>
    match s.main with
    | a :: b :: c :: d :: r => some { s with main := c :: d :: a :: b :: r }
    | _ => none
  | .ifdup, s =>
    match s.main with
    | a :: r => some { s with main := if castToBool a.bytes then a :: a :: r else a :: r }
    | [] => none
  | .depth, s => some { s with main := numItem s.main.length false :: s.main }
  | .drop, s =>
    match s.main with
    | _ :: r => some { s with main := r }
    | [] => none
  | .dup, s =>
    match s.main with
    | a :: r => some { s with main := a :: a :: r }
    | [] => none
  | .nip, s =>
    match s.main with
    | a :: _ :: r => some { s with main := a :: r }
    | _ => none
  | .over, s =>
    match s.main with
    | a :: b :: r => some { s with main := b :: a :: b :: r }
    | _ => none
  | .pick, s =>
    match s.main with
    | x :: r => match num4 x with
      | some n => if h : 0 ≤ n ∧ n.toNat < r.length then some { s with main := r[n.toNat] :: r } else none
      | none => none
    | [] => none
  | .roll, s =>
    match s.main with
    | x :: r => match num4 x with
      | some n =>
        if h : 0 ≤ n ∧ n.toNat < r.length then
          some { s with main := r[n.toNat] :: (r.take n.toNat ++ r.drop (n.toNat + 1)) }
        else none
      | none => none
    | [] => none
  | .rot, s =>
    match s.main with
    | a :: b :: c :: r => some { s with main := c :: a :: b :: r }
    | _ => none
  | .swap, s =>
    match s.main with
    | a :: b :: r => some { s with main := b :: a :: r }
    | _ => none
  | .tuck, s =>
    match s.main with
    | a :: b :: r => some { s with main := a :: b :: a :: r }
    | _ => none
  | .size, s =>
    match s.main with
    | a :: r => some { s with main := numItem a.bytes.length a.work :: a :: r }
    | [] => none
  | .equal, s =>
    match s.main with
    | b :: a :: r => some { s with main := boolItem (a.bytes == b.bytes) (a.work || b.work) :: r }
    | _ => none
  | .equalVerify, s =>
    match s.main with
    | b :: a :: r => if a.bytes = b.bytes then some { s with main := r } else none
    | _ => none
  | .un op, s =>
    match s.main with
    | a :: r => match num4 a with
      | some x => some { s with main := numItem (op.eval x) a.work :: r }
      | none => none
    | [] => none
  | .bin op, s =>
    match s.main with
    | b :: a :: r => match num4 a, num4 b with
      | some x, some y => some { s with main := numItem (op.eval x y) (a.work || b.work) :: r }
      | _, _ => none
    | _ => none
  | .numEqualVerify, s =>
    match s.main with
    | b :: a :: r => match num4 a, num4 b with
      | some x, some y => if x = y then some { s with main := r } else none
      | _, _ => none
    | _ => none
  | .within, s =>
    match s.main with
    | mx :: mn :: x :: r => match num4 x, num4 mn, num4 mx with
      | some vx, some vmn, some vmx =>
        some { s with main := boolItem (decide (vmn ≤ vx ∧ vx < vmx)) (x.work || mn.work || mx.work) :: r }
      | _, _, _ => none
    | _ => none
  | .hash op, s =>
    match s.main with
    | a :: r => some { s with main := ⟨env.hash op a.bytes, a.work⟩ :: r }
    | [] => none
  | .checkSig, s =>
    match s.main with
    | pk :: sig :: r =>
      some { s with main := boolItem (env.checkSig s.sep sig.bytes pk.bytes) (pk.work || sig.work) :: r }
    | _ => none
  | .checkSigVerify, s =>
    match s.main with
    | pk :: sig :: r => if env.checkSig s.sep sig.bytes pk.bytes then some { s with main := r } else none
    | _ => none
  | .checkMultiSig, s => multisig env false s
  | .checkMultiSigVerify, s => multisig env true s
  | .vfy k _, s =>
    if k ≤ s.main.length ∧ env.vfyOk k ((s.main.take k).map (·.bytes)) then
      some { s with main := s.main.drop k }
    else none
  | .if_, _ | .notif, _ | .else_, _ | .endif, _ => none

def maxOps : Nat := 201
def maxStack : Nat := 1000

/-- Single step: static check -> charge baseCost & advance `pc` -> ctrl / exec / skip -> enforce op & stack limits. -/
def step (env : Env) (i : Instr) (s : State) : Option State :=
  if i.staticOk then
    let s1 : State := { s with pc := s.pc + 1, ops := s.ops + i.baseCost }
    let r : Option State :=
      if i.isCtrl then ctrl s.fExec i s1
      else if s.fExec then exec env i s1
      else some s1
    match r with
    | none => none
    | some s2 => if s2.ops ≤ maxOps ∧ s2.main.length + s2.alt.length ≤ maxStack then some s2 else none
  else none

/-- Execute a program sequentially, returning `none` on failure. -/
def run (env : Env) : List Instr → State → Option State
  | [], s => some s
  | i :: p, s =>
    match step env i s with
    | none => none
    | some s' => run env p s'

/-- Sum a per-step quantity `f i s s'` along succeeding steps of a run. -/
def runSum (env : Env) (f : Instr → State → State → Nat) : List Instr → State → Nat
  | [], _ => 0
  | i :: p, s =>
    match step env i s with
    | none => 0
    | some s' => f i s s' + runSum env f p s'

/-- Witness-v0 acceptance condition: closed `vfExec`, single truthy item on main stack
(`CLEANSTACK`, BIP 141 consensus); altstack need not be empty. -/
def State.cleanSuccess (s : State) : Prop :=
  s.cond = [] ∧ ∃ x, s.main = [x] ∧ castToBool x.bytes = true

/-- Valid witness-v0 entry state: every initial witness item <= 520 bytes (`ExecuteWitnessScript`),
empty altstack and `vfExec`, and `ops = 0`. -/
def State.witnessEntry (s : State) : Prop :=
  s.alt = [] ∧ s.cond = [] ∧ s.pc = 0 ∧ s.sep = 0 ∧ s.ops = 0 ∧ ∀ x ∈ s.main, x.bytes.length ≤ 520

end StackBounds
