/-
Byte strings, Script integer (`CScriptNum`) encoding, and `CastToBool`.

Matches the definitions in Bitcoin Core `script.h` / `interpreter.cpp` so small
examples evaluate directly in the Lean kernel. The cost theorems use only one
property: any byte string decoding as a `k`-byte number has length at most `k`
(`length_le_of_decodeNum`).
-/
namespace StackBounds

/-- Byte payload of a stack item. -/
abbrev Bytes := List UInt8

/-- Little-endian unsigned integer value. -/
def leVal : Bytes → Nat
  | [] => 0
  | b :: bs => b.toNat + 256 * leVal bs

/-- `CScriptNum(vch, fRequireMinimal = false, maxLen)`: rejects length > `maxLen`;
little-endian sign-magnitude with bit `0x80` of the last byte as the sign bit.
Witness-v0 consensus does not require minimal encoding (`MINIMALDATA` is relay policy). -/
def decodeNum (maxLen : Nat) (b : Bytes) : Option Int :=
  if b.length ≤ maxLen then
    match b.getLast? with
    | none => some 0
    | some last =>
      if last.toNat < 128 then some (leVal b)
      else some (-(((leVal b - 128 * 256 ^ (b.length - 1) : Nat)) : Int))
  else none

theorem length_le_of_decodeNum {k : Nat} {b : Bytes} {v : Int} (h : decodeNum k b = some v) :
    b.length ≤ k := by
  unfold decodeNum at h
  split at h
  · assumption
  · simp at h

/-- Little-endian bytes via fueled structural recursion (`n + 1` fuel suffices for kernel evaluation). -/
def leBytesAux : Nat → Nat → Bytes
  | 0, _ => []
  | fuel + 1, n => if n = 0 then [] else UInt8.ofNat (n % 256) :: leBytesAux fuel (n / 256)

def leBytes (n : Nat) : Bytes := leBytesAux (n + 1) n

/-- Minimal `CScriptNum::serialize` encoding. -/
def encodeNum (v : Int) : Bytes :=
  let m := leBytes v.natAbs
  match m.getLast? with
  | none => []
  | some last =>
    if 128 ≤ last.toNat then m ++ [if v < 0 then 0x80 else 0x00]
    else if v < 0 then m.dropLast ++ [UInt8.ofNat (last.toNat + 128)]
    else m

/-- `CastToBool`: true iff any byte is nonzero, except negative zero (`0x80` in the last byte with all prior bytes zero). -/
def castToBool : Bytes → Bool
  | [] => false
  | b :: bs => if bs = [] then (b != 0 && b != 0x80) else (b != 0 || castToBool bs)

/-- `vchTrue` / `vchFalse` byte representation. -/
def boolBytes (b : Bool) : Bytes := if b then [1] else []

end StackBounds
