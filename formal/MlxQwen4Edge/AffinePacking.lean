/-
  Theorem 3 — V4 branchless MSL affine-packing index arithmetic is in bounds.

  1-to-1 model of `src/mlx_qwen4_edge/runtime/fused_tiered_moe.py`
  (`FUSED_34B_SOURCE` / `FUSED_234B_SOURCE`, `group_size = 64`):

  * lane split: `g = g0 + (lane >> 3)` (`g < N_GROUPS`), `c_local = lane & 7` (`< 8`)
  * 3-bit: `ROW_U32 = (D_IN * 3) / 32`, `bit_pos = c_local * 24`, `w_off = bit_pos >> 5`,
           `b_s = bit_pos & 31`, `need_hi = (b_s > 8)`, `hi_sh = (32 - b_s) & 31`,
           `u0 = g * 6 + w_off`, `wo = lid * D_OUT * ROW_U32 + row * ROW_U32 + u0`,
           reads `w3[wo]` and `w3[wo + need_hi]`
  * 4-bit: `ROW_U32 = D_IN / 8`,  `u32_off = (g << 3) + c_local`
  * 2-bit: `ROW_U32 = D_IN / 16`, `u_off = (g << 2) + (c_local >> 1)`
  * scales / biases: `N_GROUPS = D_IN / 64`, `sbo = lid * D_OUT * N_GROUPS + row * N_GROUPS + g`

  Buffers hold `E_b` experts of `[D_OUT, ROW_U32]` uint32 words (resp. `[D_OUT, N_GROUPS]`).
-/
namespace MlxQwen4Edge.AffinePacking

/-! ## Generic flattened `[E_b, D_OUT, R]` index bound -/

theorem flat_index_lt (lid row off Eb dOut R : Nat)
    (hlid : lid < Eb) (hrow : row < dOut) (hoff : off < R) :
    lid * dOut * R + row * R + off < Eb * dOut * R := by
  have h1 : (row + 1) * R ≤ dOut * R := Nat.mul_le_mul (by omega) (Nat.le_refl R)
  have h2 : (lid + 1) * (dOut * R) ≤ Eb * (dOut * R) := Nat.mul_le_mul (by omega) (Nat.le_refl _)
  rw [Nat.add_mul, Nat.one_mul] at h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  rw [Nat.mul_assoc lid dOut R, Nat.mul_assoc Eb dOut R]
  omega

/-! ## 3-bit -/

def rowU32_3 (dIn : Nat) : Nat := (dIn * 3) / 32
def bitPos3 (c : Nat) : Nat := c * 24
def wOff3 (c : Nat) : Nat := bitPos3 c / 32
def bS3 (c : Nat) : Nat := bitPos3 c % 32
def needHi3 (c : Nat) : Nat := if bS3 c > 8 then 1 else 0
def hiSh3 (c : Nat) : Nat := (32 - bS3 c) % 32
def u0_3 (g c : Nat) : Nat := g * 6 + wOff3 c
def wo3 (lid dOut dIn row g c : Nat) : Nat :=
  lid * dOut * rowU32_3 dIn + row * rowU32_3 dIn + u0_3 g c

theorem lt8_cases (c : Nat) (hc : c < 8) :
    c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5 ∨ c = 6 ∨ c = 7 := by
  omega

/-- The 24-bit window of a lane never reaches past word `u0 + 5` of its group. -/
theorem wOff3_needHi3_le (c : Nat) (hc : c < 8) : wOff3 c + needHi3 c ≤ 5 := by
  rcases lt8_cases c hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

theorem packing3_global_in_bounds (dIn dOut Eb lid row g c : Nat)
    (hdin : dIn % 64 = 0) (hg : g < dIn / 64) (hc : c < 8)
    (hrow : row < dOut) (hlid : lid < Eb) :
    wo3 lid dOut dIn row g c < Eb * dOut * rowU32_3 dIn ∧
      wo3 lid dOut dIn row g c + needHi3 c < Eb * dOut * rowU32_3 dIn := by
  have hoff := wOff3_needHi3_le c hc
  have hR : g * 6 + 5 < rowU32_3 dIn := by
    unfold rowU32_3
    omega
  have h := flat_index_lt lid row (u0_3 g c + needHi3 c) Eb dOut (rowU32_3 dIn) hlid hrow
    (by unfold u0_3; omega)
  unfold wo3
  constructor <;> omega

/-- Shift amounts are UB-free (`< 32`, incl. `hi_sh = 0` at `b_s = 0`) and the
`need_hi` predicate selects exactly the windows that straddle a word boundary. -/
theorem packing3_bit_window_valid (c : Nat) (hc : c < 8) :
    bS3 c < 32 ∧ hiSh3 c < 32 ∧
      (bS3 c ≤ 8 → needHi3 c = 0 ∧ bS3 c + 24 ≤ 32) ∧
      (bS3 c > 8 → needHi3 c = 1 ∧ hiSh3 c = 32 - bS3 c ∧ hiSh3 c < 24 ∧
        (bS3 c + 24) - 32 ≤ 24) := by
  rcases lt8_cases c hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

/-! ## 4-bit -/

def rowU32_4 (dIn : Nat) : Nat := dIn / 8
def wo4 (lid dOut dIn row g c : Nat) : Nat :=
  lid * dOut * rowU32_4 dIn + row * rowU32_4 dIn + (g * 8 + c)

theorem packing4_global_in_bounds (dIn dOut Eb lid row g c : Nat)
    (hdin : dIn % 64 = 0) (hg : g < dIn / 64) (hc : c < 8)
    (hrow : row < dOut) (hlid : lid < Eb) :
    wo4 lid dOut dIn row g c < Eb * dOut * rowU32_4 dIn :=
  flat_index_lt lid row (g * 8 + c) Eb dOut (rowU32_4 dIn) hlid hrow
    (by unfold rowU32_4; omega)

/-! ## 2-bit -/

def rowU32_2 (dIn : Nat) : Nat := dIn / 16
def wo2 (lid dOut dIn row g c : Nat) : Nat :=
  lid * dOut * rowU32_2 dIn + row * rowU32_2 dIn + (g * 4 + c / 2)

theorem packing2_global_in_bounds (dIn dOut Eb lid row g c : Nat)
    (hdin : dIn % 64 = 0) (hg : g < dIn / 64) (hc : c < 8)
    (hrow : row < dOut) (hlid : lid < Eb) :
    wo2 lid dOut dIn row g c < Eb * dOut * rowU32_2 dIn :=
  flat_index_lt lid row (g * 4 + c / 2) Eb dOut (rowU32_2 dIn) hlid hrow
    (by unfold rowU32_2; omega)

/-! ## Scales / biases -/

def nGroups (dIn : Nat) : Nat := dIn / 64
def sbo (lid dOut dIn row g : Nat) : Nat :=
  lid * dOut * nGroups dIn + row * nGroups dIn + g

theorem scale_bias_in_bounds (dIn dOut Eb lid row g : Nat)
    (_hdin : dIn % 64 = 0) (hg : g < dIn / 64) (hrow : row < dOut) (hlid : lid < Eb) :
    sbo lid dOut dIn row g < Eb * dOut * nGroups dIn :=
  flat_index_lt lid row g Eb dOut (nGroups dIn) hlid hrow (by unfold nGroups; exact hg)

/-! ## Qwen4 MoE instantiations (`gate/up`: 2048 → 512, `down`: 512 → 2048) -/

theorem qwen4_row_words :
    rowU32_3 2048 = 192 ∧ rowU32_4 2048 = 256 ∧ rowU32_2 2048 = 128 ∧ nGroups 2048 = 32 ∧
    rowU32_3 512 = 48 ∧ rowU32_4 512 = 64 ∧ rowU32_2 512 = 32 ∧ nGroups 512 = 8 := by
  decide

theorem qwen4_gate_up_in_bounds (Eb lid row g c : Nat)
    (hlid : lid < Eb) (hrow : row < 512) (hg : g < 32) (hc : c < 8) :
    wo3 lid 512 2048 row g c < Eb * 512 * rowU32_3 2048 ∧
      wo3 lid 512 2048 row g c + needHi3 c < Eb * 512 * rowU32_3 2048 ∧
      wo4 lid 512 2048 row g c < Eb * 512 * rowU32_4 2048 ∧
      wo2 lid 512 2048 row g c < Eb * 512 * rowU32_2 2048 ∧
      sbo lid 512 2048 row g < Eb * 512 * nGroups 2048 := by
  have h3 := packing3_global_in_bounds 2048 512 Eb lid row g c (by decide) (by omega) hc hrow hlid
  exact ⟨h3.1, h3.2,
    packing4_global_in_bounds 2048 512 Eb lid row g c (by decide) (by omega) hc hrow hlid,
    packing2_global_in_bounds 2048 512 Eb lid row g c (by decide) (by omega) hc hrow hlid,
    scale_bias_in_bounds 2048 512 Eb lid row g (by decide) (by omega) hrow hlid⟩

theorem qwen4_down_in_bounds (Eb lid row g c : Nat)
    (hlid : lid < Eb) (hrow : row < 2048) (hg : g < 8) (hc : c < 8) :
    wo3 lid 2048 512 row g c < Eb * 2048 * rowU32_3 512 ∧
      wo3 lid 2048 512 row g c + needHi3 c < Eb * 2048 * rowU32_3 512 ∧
      wo4 lid 2048 512 row g c < Eb * 2048 * rowU32_4 512 ∧
      wo2 lid 2048 512 row g c < Eb * 2048 * rowU32_2 512 ∧
      sbo lid 2048 512 row g < Eb * 2048 * nGroups 512 := by
  have h3 := packing3_global_in_bounds 512 2048 Eb lid row g c (by decide) (by omega) hc hrow hlid
  exact ⟨h3.1, h3.2,
    packing4_global_in_bounds 512 2048 Eb lid row g c (by decide) (by omega) hc hrow hlid,
    packing2_global_in_bounds 512 2048 Eb lid row g c (by decide) (by omega) hc hrow hlid,
    scale_bias_in_bounds 512 2048 Eb lid row g (by decide) (by omega) hrow hlid⟩

end MlxQwen4Edge.AffinePacking
