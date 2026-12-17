/-
  Theorem 1 — MCKP mixed-bit budget invariant.

  1-to-1 model of `src/mlx_qwen4_edge/alloc/mckp.py`:
  * `matrix_bytes`       ↦ `matrixBytes`
  * `tiered_index_bytes` ↦ `tieredIndexBytes`          (`2 * 4 * E`)
  * `_index_bytes`       ↦ `actualIndexBytes`          (rows with `min != max`)
  * reserve `n_layers * n_proj * tiered_index_bytes(E)` ↦ `maxIndexBytes`
  * `solve_allocation` greedy heap loop ↦ `upgradeStep` / `runUpgrades`

  `Nat` subtraction truncates at 0, so the Python guard
  `used + delta > budget - reserve` (signed `int`) is modelled in ADDITION form
  `used + delta + maxIndexBytes numProjs E ≤ budget`; `upgrade_guard_iff` proves
  equivalence with the subtraction form under `h_res : maxIndexBytes ≤ budget`, and
  `sub_guard_unsound_without_reserve` shows why that hypothesis cannot be dropped.
-/
namespace MlxQwen4Edge.MckpBudget

/-- Candidate bit widths (`CANDIDATE_BITS = (2, 3, 4)`). -/
inductive BitWidth where
  | b2
  | b3
  | b4
  deriving DecidableEq, Repr

def BitWidth.bits : BitWidth → Nat
  | .b2 => 2
  | .b3 => 3
  | .b4 => 4

/-- One greedy upgrade `b -> b + 1` (`2 -> 3`, `3 -> 4`); 4-bit is terminal. -/
def BitWidth.next? : BitWidth → Option BitWidth
  | .b2 => some .b3
  | .b3 => some .b4
  | .b4 => none

/-- `matrix_bytes(d_out, d_in, bits, group_size, scale_dtype)`. -/
def matrixBytes (dOut dIn : Nat) (bw : BitWidth) (groupSize scaleBytes : Nat) : Nat :=
  dOut * ((dIn * bw.bits) / 32) * 4 + 2 * dOut * (dIn / groupSize) * scaleBytes

/-- `tiered_index_bytes(E) = 2 * 4 * E` (int32 `bucket_id` + `local_idx`). -/
def tieredIndexBytes (E : Nat) : Nat := 8 * E

/-- Worst-case reserve: every `(layer, proj)` row tiered. -/
def maxIndexBytes (numProjs E : Nat) : Nat := numProjs * tieredIndexBytes E

/-! ## Theorem 1.1 — strict byte monotonicity in the bit width -/

theorem matrixBytes_mono (dOut dIn groupSize scaleBytes : Nat)
    (hOut : 0 < dOut) (hIn : 0 < dIn) (h32 : dIn % 32 = 0) (_hG : dIn % groupSize = 0) :
    matrixBytes dOut dIn .b2 groupSize scaleBytes < matrixBytes dOut dIn .b3 groupSize scaleBytes ∧
    matrixBytes dOut dIn .b3 groupSize scaleBytes < matrixBytes dOut dIn .b4 groupSize scaleBytes := by
  have hk : 0 < dIn / 32 := by omega
  have hX : 0 < dOut * (dIn / 32) := Nat.mul_pos hOut hk
  have e2 : dOut * (dIn * 2 / 32) = 2 * (dOut * (dIn / 32)) := by
    rw [show dIn * 2 / 32 = 2 * (dIn / 32) by omega, Nat.mul_left_comm]
  have e3 : dOut * (dIn * 3 / 32) = 3 * (dOut * (dIn / 32)) := by
    rw [show dIn * 3 / 32 = 3 * (dIn / 32) by omega, Nat.mul_left_comm]
  have e4 : dOut * (dIn * 4 / 32) = 4 * (dOut * (dIn / 32)) := by
    rw [show dIn * 4 / 32 = 4 * (dIn / 32) by omega, Nat.mul_left_comm]
  simp only [matrixBytes, BitWidth.bits]
  constructor <;> omega

/-! ## Allocation model -/

/-- Per-row cost table is monotone in the bit width (so `delta` never truncates). -/
abbrev CostMono (cost : BitWidth → Nat) : Prop :=
  cost .b2 ≤ cost .b3 ∧ cost .b3 ≤ cost .b4

/-- One `(layer, proj)` row: its per-expert cost table and the `E` expert bit widths. -/
structure Row where
  cost : BitWidth → Nat
  bits : List BitWidth
  mono : CostMono cost

/-- Production row: costs are exactly `matrix_bytes` of the projection shape. -/
def Row.ofDims (dOut dIn groupSize scaleBytes : Nat) (hOut : 0 < dOut) (hIn : 0 < dIn)
    (h32 : dIn % 32 = 0) (hG : dIn % groupSize = 0) (bits : List BitWidth) : Row where
  cost := fun bw => matrixBytes dOut dIn bw groupSize scaleBytes
  bits := bits
  mono := by
    have h := matrixBytes_mono dOut dIn groupSize scaleBytes hOut hIn h32 hG
    exact ⟨Nat.le_of_lt h.1, Nat.le_of_lt h.2⟩

/-- Sum of per-expert matrix bytes of one row. -/
def bitsBytes (cost : BitWidth → Nat) : List BitWidth → Nat
  | [] => 0
  | b :: bs => cost b + bitsBytes cost bs

/-- Exact routed-expert matrix bytes of an allocation (`used` in `solve_allocation`). -/
def totalUsed : List Row → Nat
  | [] => 0
  | r :: rs => bitsBytes r.cost r.bits + totalUsed rs

/-- All entries equal `b`. -/
def allEq (b : BitWidth) : List BitWidth → Bool
  | [] => true
  | x :: xs => decide (x = b) && allEq b xs

/-- Row uses at least two distinct widths (`bits.min(-1) != bits.max(-1)`). -/
def isMixed : List BitWidth → Bool
  | [] => false
  | b :: rest => !allEq b rest

/-- `_index_bytes(bits)`: one `tieredIndexBytes E` per mixed row. -/
def actualIndexBytes (E : Nat) : List Row → Nat
  | [] => 0
  | r :: rs => (if isMixed r.bits then tieredIndexBytes E else 0) + actualIndexBytes E rs

/-! ## Theorem 1.2 — actual index bytes never exceed the reserve -/

theorem actualIndexBytes_le_length (E : Nat) :
    ∀ alloc : List Row, actualIndexBytes E alloc ≤ alloc.length * tieredIndexBytes E
  | [] => by simp [actualIndexBytes]
  | r :: rs => by
    have ih := actualIndexBytes_le_length E rs
    simp only [actualIndexBytes, List.length_cons, Nat.add_mul, Nat.one_mul]
    split <;> omega

theorem actualIndexBytes_le_max (numProjs E : Nat) (alloc : List Row)
    (hlen : alloc.length = numProjs) :
    actualIndexBytes E alloc ≤ maxIndexBytes numProjs E := by
  unfold maxIndexBytes
  rw [← hlen]
  exact actualIndexBytes_le_length E alloc

/-! ## Theorem 1.3 — uniform allocations need no index tensors -/

theorem allEq_of_forall (b0 : BitWidth) :
    ∀ l : List BitWidth, (∀ b ∈ l, b = b0) → allEq b0 l = true
  | [], _ => rfl
  | x :: xs, h => by
    have hx : x = b0 := h x (by simp)
    have ih := allEq_of_forall b0 xs (fun b hb => h b (by simp [hb]))
    simp [allEq, hx, ih]

theorem isMixed_false_of_uniform (b0 : BitWidth) :
    ∀ l : List BitWidth, (∀ b ∈ l, b = b0) → isMixed l = false
  | [], _ => rfl
  | x :: xs, h => by
    have hx : x = b0 := h x (by simp)
    have ih := allEq_of_forall b0 xs (fun b hb => h b (by simp [hb]))
    simp [isMixed, hx, ih]

theorem uniform_actualIndexBytes_zero (E : Nat) (b0 : BitWidth) :
    ∀ alloc : List Row, (∀ r ∈ alloc, ∀ b ∈ r.bits, b = b0) → actualIndexBytes E alloc = 0
  | [], _ => rfl
  | r :: rs, hu => by
    have h1 := isMixed_false_of_uniform b0 r.bits (hu r (by simp))
    have h2 := uniform_actualIndexBytes_zero E b0 rs (fun r' hr' => hu r' (by simp [hr']))
    simp [actualIndexBytes, h1, h2]

/-! ## Theorem 1.4 — uniform start is feasible iff its plain bytes fit -/

/-- Bytes of a uniform-`b0` allocation: `Σ_rows E_row * cost_row(b0)`. -/
def totalUniformBytes (b0 : BitWidth) : List Row → Nat
  | [] => 0
  | r :: rs => r.bits.length * r.cost b0 + totalUniformBytes b0 rs

theorem bitsBytes_uniform (cost : BitWidth → Nat) (b0 : BitWidth) :
    ∀ l : List BitWidth, (∀ b ∈ l, b = b0) → bitsBytes cost l = l.length * cost b0
  | [], _ => by simp [bitsBytes]
  | x :: xs, h => by
    have ih := bitsBytes_uniform cost b0 xs (fun b hb => h b (by simp [hb]))
    have hx : x = b0 := h x (by simp)
    simp only [bitsBytes, List.length_cons, Nat.add_mul, Nat.one_mul, ih, hx] <;> omega

theorem totalUsed_uniform (b0 : BitWidth) :
    ∀ alloc : List Row, (∀ r ∈ alloc, ∀ b ∈ r.bits, b = b0) →
      totalUsed alloc = totalUniformBytes b0 alloc
  | [], _ => rfl
  | r :: rs, hu => by
    have h1 := bitsBytes_uniform r.cost b0 r.bits (hu r (by simp))
    have h2 := totalUsed_uniform b0 rs (fun r' hr' => hu r' (by simp [hr']))
    simp only [totalUsed, totalUniformBytes, h1, h2]

theorem uniform_init_feasible (E budget : Nat) (b0 : BitWidth) (_hmin : b0 = .b2 ∨ b0 = .b3)
    (alloc : List Row) (hu : ∀ r ∈ alloc, ∀ b ∈ r.bits, b = b0) :
    totalUsed alloc + actualIndexBytes E alloc ≤ budget ↔ totalUniformBytes b0 alloc ≤ budget := by
  rw [uniform_actualIndexBytes_zero E b0 alloc hu, totalUsed_uniform b0 alloc hu, Nat.add_zero]

/-! ## Greedy upgrade state machine -/

/-- Upgrade expert `e` of one row; returns the new row and the exact byte delta. -/
def upgradeBits (cost : BitWidth → Nat) : List BitWidth → Nat → Option (List BitWidth × Nat)
  | [], _ => none
  | b :: bs, 0 =>
    match b.next? with
    | none => none
    | some b' => some (b' :: bs, cost b' - cost b)
  | b :: bs, e + 1 =>
    match upgradeBits cost bs e with
    | none => none
    | some (bs', d) => some (b :: bs', d)

/-- Upgrade expert `e` of row `i` (`bits[li, pi, e] = b + 1`). -/
def upgradeAlloc : List Row → Nat → Nat → Option (List Row × Nat)
  | [], _, _ => none
  | r :: rs, 0, e =>
    match upgradeBits r.cost r.bits e with
    | none => none
    | some (bs', d) => some (⟨r.cost, bs', r.mono⟩ :: rs, d)
  | r :: rs, i + 1, e =>
    match upgradeAlloc rs i e with
    | none => none
    | some (rs', d) => some (r :: rs', d)

structure State where
  alloc : List Row
  used : Nat

/-- One heap pop: apply the upgrade only if the addition-form guard holds, else `continue`. -/
def upgradeStep (numProjs E budget : Nat) (s : State) (c : Nat × Nat) : State :=
  match upgradeAlloc s.alloc c.1 c.2 with
  | none => s
  | some (alloc', delta) =>
    if s.used + delta + maxIndexBytes numProjs E ≤ budget then ⟨alloc', s.used + delta⟩ else s

/-- Any finite candidate trace (abstracts the deterministic heap order). -/
def runUpgrades (numProjs E budget : Nat) : State → List (Nat × Nat) → State
  | s, [] => s
  | s, c :: cs => runUpgrades numProjs E budget (upgradeStep numProjs E budget s c) cs

/-- Guard equivalence with the Python subtraction form, under the reserve hypothesis. -/
theorem upgrade_guard_iff (used delta numProjs E budget : Nat)
    (h_res : maxIndexBytes numProjs E ≤ budget) :
    used + delta + maxIndexBytes numProjs E ≤ budget ↔
      used + delta ≤ budget - maxIndexBytes numProjs E := by
  omega

/-- Without `h_res`, the truncated `Nat` subtraction guard accepts an over-budget state. -/
theorem sub_guard_unsound_without_reserve :
    ∃ used delta numProjs E budget : Nat,
      used + delta ≤ budget - maxIndexBytes numProjs E ∧
        ¬ (used + delta + maxIndexBytes numProjs E ≤ budget) :=
  ⟨0, 0, 1, 1, 0, by decide, by decide⟩

theorem upgradeBits_spec (cost : BitWidth → Nat) (hm : CostMono cost) :
    ∀ (bs : List BitWidth) (e : Nat) (bs' : List BitWidth) (d : Nat),
      upgradeBits cost bs e = some (bs', d) →
        bitsBytes cost bs' = bitsBytes cost bs + d ∧ bs'.length = bs.length
  | [], _, _, _, h => by simp [upgradeBits] at h
  | b :: bs, 0, bs', d, h => by
    obtain ⟨h23, h34⟩ := hm
    cases b with
    | b2 =>
      simp [upgradeBits, BitWidth.next?] at h
      obtain ⟨rfl, rfl⟩ := h
      refine ⟨?_, by simp⟩
      simp only [bitsBytes]
      omega
    | b3 =>
      simp [upgradeBits, BitWidth.next?] at h
      obtain ⟨rfl, rfl⟩ := h
      refine ⟨?_, by simp⟩
      simp only [bitsBytes]
      omega
    | b4 => simp [upgradeBits, BitWidth.next?] at h
  | b :: bs, e + 1, bs', d, h => by
    cases hr : upgradeBits cost bs e with
    | none => simp [upgradeBits, hr] at h
    | some p =>
      obtain ⟨bs'', d'⟩ := p
      simp [upgradeBits, hr] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨ih1, ih2⟩ := upgradeBits_spec cost hm bs e _ _ hr
      refine ⟨?_, ?_⟩
      · simp only [bitsBytes]
        omega
      · simp [ih2]

theorem upgradeAlloc_spec :
    ∀ (alloc : List Row) (i e : Nat) (alloc' : List Row) (d : Nat),
      upgradeAlloc alloc i e = some (alloc', d) →
        totalUsed alloc' = totalUsed alloc + d ∧ alloc'.length = alloc.length
  | [], _, _, _, _, h => by simp [upgradeAlloc] at h
  | r :: rs, 0, e, alloc', d, h => by
    cases hr : upgradeBits r.cost r.bits e with
    | none => simp [upgradeAlloc, hr] at h
    | some p =>
      obtain ⟨bs', d'⟩ := p
      simp [upgradeAlloc, hr] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨h1, _⟩ := upgradeBits_spec r.cost r.mono r.bits e _ _ hr
      refine ⟨?_, by simp⟩
      simp only [totalUsed]
      omega
  | r :: rs, i + 1, e, alloc', d, h => by
    cases hr : upgradeAlloc rs i e with
    | none => simp [upgradeAlloc, hr] at h
    | some p =>
      obtain ⟨rs', d'⟩ := p
      simp [upgradeAlloc, hr] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨ih1, ih2⟩ := upgradeAlloc_spec rs i e _ _ hr
      refine ⟨?_, ?_⟩
      · simp only [totalUsed]
        omega
      · simp [ih2]

/-- Loop invariant of the greedy solver. -/
structure Inv (numProjs E budget : Nat) (s : State) : Prop where
  len : s.alloc.length = numProjs
  usedExact : s.used = totalUsed s.alloc
  feasible : s.used + actualIndexBytes E s.alloc ≤ budget

theorem upgradeStep_inv (numProjs E budget : Nat) (s : State) (c : Nat × Nat)
    (h : Inv numProjs E budget s) : Inv numProjs E budget (upgradeStep numProjs E budget s c) := by
  obtain ⟨hlen, hused, hfeas⟩ := h
  unfold upgradeStep
  cases hu : upgradeAlloc s.alloc c.1 c.2 with
  | none => exact ⟨hlen, hused, hfeas⟩
  | some p =>
    obtain ⟨alloc', delta⟩ := p
    obtain ⟨h1, h2⟩ := upgradeAlloc_spec s.alloc c.1 c.2 alloc' delta hu
    show Inv numProjs E budget
      (if s.used + delta + maxIndexBytes numProjs E ≤ budget then
        (⟨alloc', s.used + delta⟩ : State) else s)
    by_cases hg : s.used + delta + maxIndexBytes numProjs E ≤ budget
    · rw [ite_eq_left hg]
      have hl : alloc'.length = numProjs := h2.trans hlen
      have hmax := actualIndexBytes_le_max numProjs E alloc' hl
      refine ⟨hl, ?_, ?_⟩
      · show s.used + delta = totalUsed alloc'
        omega
      · show s.used + delta + actualIndexBytes E alloc' ≤ budget
        omega
    · rw [ite_eq_right hg]
      exact ⟨hlen, hused, hfeas⟩

theorem runUpgrades_inv (numProjs E budget : Nat) :
    ∀ (s : State) (cs : List (Nat × Nat)),
      Inv numProjs E budget s → Inv numProjs E budget (runUpgrades numProjs E budget s cs)
  | _, [], h => h
  | s, c :: cs, h =>
    runUpgrades_inv numProjs E budget (upgradeStep numProjs E budget s c) cs
      (upgradeStep_inv numProjs E budget s c h)

/-! ## Theorem 1.5 — the greedy never exceeds the budget -/

/-- From any feasible start (uniform `min_bits`, or with `min_hot_bits` promotions), any
finite trace of guarded upgrades ends with `finalUsed + actualIndexBytes ≤ budget`, and
`finalUsed` is the exact matrix-byte sum of the final allocation. -/
theorem greedy_preserves_budget (numProjs E budget : Nat) (init : List Row) (initUsed : Nat)
    (hlen : init.length = numProjs) (hused : initUsed = totalUsed init)
    (hfeas : initUsed + actualIndexBytes E init ≤ budget) (cs : List (Nat × Nat)) :
    (runUpgrades numProjs E budget ⟨init, initUsed⟩ cs).used +
        actualIndexBytes E (runUpgrades numProjs E budget ⟨init, initUsed⟩ cs).alloc ≤ budget ∧
      (runUpgrades numProjs E budget ⟨init, initUsed⟩ cs).used =
        totalUsed (runUpgrades numProjs E budget ⟨init, initUsed⟩ cs).alloc := by
  have h := runUpgrades_inv numProjs E budget ⟨init, initUsed⟩ cs ⟨hlen, hused, hfeas⟩
  exact ⟨h.feasible, h.usedExact⟩

end MlxQwen4Edge.MckpBudget
