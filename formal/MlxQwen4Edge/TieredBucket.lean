/-
  Theorem 2 — Tiered bucket mapping is a bit-preserving bijection.

  1-to-1 model of `src/mlx_qwen4_edge/alloc/mckp.py::build_bucket_mapping`:

  ```python
  active = tuple(sorted(set(int(b) for b in bits_per_expert)))   # activeBits
  by_bit = {b: [] for b in active}                                # FoldState.byBit
  slot = {b: i for i, b in enumerate(active)}                     # slotOf
  for e, b in enumerate(bits_per_expert):                         # foldMapping / enumFrom
      bucket_id.append(slot[b])
      local_idx.append(len(by_bit[b]))
      by_bit[b].append(e)
  ```

  `bucketExperts[k] = by_bit[active[k]]` (`expert_indices_by_bit` in `active` order).
  All properties hold for every `E`, in particular `E = 256` (Qwen4 MoE).
-/
namespace MlxQwen4Edge.TieredBucket

/-! ## `sorted(set(bits))` -/

/-- Insert into an ascending duplicate-free list. -/
def insertSorted (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x < y then x :: y :: ys else if x = y then y :: ys else y :: insertSorted x ys

/-- `tuple(sorted(set(bits)))`. -/
def activeBits : List Nat → List Nat
  | [] => []
  | b :: bs => insertSorted b (activeBits bs)

/-- Strictly ascending (hence duplicate-free). -/
def StrictAsc : List Nat → Prop
  | [] => True
  | x :: xs => (∀ y ∈ xs, x < y) ∧ StrictAsc xs

/-- `slot[b]`: position of `b` in `active`. -/
def slotOf (x : Nat) : List Nat → Nat
  | [] => 0
  | y :: ys => if y = x then 0 else slotOf x ys + 1

/-! ## Fold over `enumerate(bits_per_expert)` -/

structure FoldState where
  bucketId : List Nat
  localIdx : List Nat
  /-- `by_bit` dict, keyed by bit value. -/
  byBit : Nat → List Nat

def FoldState.init : FoldState := ⟨[], [], fun _ => []⟩

def foldStep (active : List Nat) (st : FoldState) (e b : Nat) : FoldState where
  bucketId := st.bucketId ++ [slotOf b active]
  localIdx := st.localIdx ++ [(st.byBit b).length]
  byBit := fun b' => if b' = b then st.byBit b ++ [e] else st.byBit b'

/-- `enumerate(bits, start=n)`. -/
def enumFrom : Nat → List Nat → List (Nat × Nat)
  | _, [] => []
  | n, b :: bs => (n, b) :: enumFrom (n + 1) bs

def foldMapping (active : List Nat) : FoldState → List (Nat × Nat) → FoldState
  | st, [] => st
  | st, (e, b) :: rest => foldMapping active (foldStep active st e b) rest

def foldOf (bits : List Nat) : FoldState :=
  foldMapping (activeBits bits) FoldState.init (enumFrom 0 bits)

structure BucketMapping where
  active : List Nat
  bucketId : List Nat
  localIdx : List Nat
  bucketExperts : List (List Nat)

def buildBucketMapping (bits : List Nat) : BucketMapping where
  active := activeBits bits
  bucketId := (foldOf bits).bucketId
  localIdx := (foldOf bits).localIdx
  bucketExperts := (activeBits bits).map (foldOf bits).byBit

/-- Executable sanity check mirroring `tests/` (`[3, 4, 3, 2]`). -/
example :
    (buildBucketMapping [3, 4, 3, 2]).active = [2, 3, 4] ∧
    (buildBucketMapping [3, 4, 3, 2]).bucketId = [1, 2, 1, 0] ∧
    (buildBucketMapping [3, 4, 3, 2]).localIdx = [0, 0, 1, 0] ∧
    (buildBucketMapping [3, 4, 3, 2]).bucketExperts = [[3], [0, 2], [1]] := by
  decide

/-! ## List index helpers (`l[i]?`) -/

theorem mem_of_getElem?_eq : ∀ (l : List Nat) (i x : Nat), l[i]? = some x → x ∈ l
  | [], _, _, h => by simp at h
  | y :: ys, 0, x, h => by
    rw [List.getElem?_cons_zero] at h
    have hyx : y = x := Option.some.inj h
    subst hyx
    simp
  | _ :: ys, i + 1, x, h => by
    rw [List.getElem?_cons_succ] at h
    exact List.mem_cons_of_mem _ (mem_of_getElem?_eq ys i x h)

theorem lt_of_getElem? : ∀ (l : List Nat) (i x : Nat), l[i]? = some x → i < l.length
  | [], _, _, h => by simp at h
  | _ :: _, 0, _, _ => by simp
  | _ :: ys, i + 1, x, h => by
    rw [List.getElem?_cons_succ] at h
    have := lt_of_getElem? ys i x h
    simp only [List.length_cons]
    omega

theorem exists_of_lt : ∀ (l : List Nat) (i : Nat), i < l.length → ∃ x, l[i]? = some x
  | [], _, h => by simp at h
  | y :: _, 0, _ => ⟨y, by rw [List.getElem?_cons_zero]⟩
  | _ :: ys, i + 1, h => by
    simp only [List.length_cons] at h
    obtain ⟨x, hx⟩ := exists_of_lt ys i (by omega)
    exact ⟨x, by rw [List.getElem?_cons_succ]; exact hx⟩

theorem getElem?_snoc_lt :
    ∀ (l : List Nat) (a i : Nat), i < l.length → (l ++ [a])[i]? = l[i]?
  | [], _, _, h => by simp at h
  | _ :: _, _, 0, _ => by simp only [List.cons_append, List.getElem?_cons_zero]
  | _ :: ys, a, i + 1, h => by
    simp only [List.length_cons] at h
    simp only [List.cons_append, List.getElem?_cons_succ]
    exact getElem?_snoc_lt ys a i (by omega)

theorem getElem?_snoc_length : ∀ (l : List Nat) (a : Nat), (l ++ [a])[l.length]? = some a
  | [], _ => by simp
  | _ :: ys, a => by
    simp only [List.cons_append, List.length_cons, List.getElem?_cons_succ]
    exact getElem?_snoc_length ys a

theorem getElem?_snoc_some : ∀ (l : List Nat) (a i x : Nat), (l ++ [a])[i]? = some x →
    (i < l.length ∧ l[i]? = some x) ∨ (i = l.length ∧ x = a)
  | [], a, 0, x, h => by
    right
    refine ⟨rfl, ?_⟩
    simp at h
    omega
  | [], _, _ + 1, _, h => by simp at h
  | y :: ys, _, 0, x, h => by
    left
    simp only [List.cons_append, List.getElem?_cons_zero] at h
    refine ⟨by simp, ?_⟩
    rw [List.getElem?_cons_zero]
    exact h
  | _ :: ys, a, i + 1, x, h => by
    simp only [List.cons_append, List.getElem?_cons_succ] at h
    rcases getElem?_snoc_some ys a i x h with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · left
      refine ⟨by simp only [List.length_cons]; omega, ?_⟩
      rw [List.getElem?_cons_succ]
      exact h2
    · right
      exact ⟨by simp only [List.length_cons]; omega, h2⟩

/-! ## `active` is ascending, duplicate-free and covers every bit -/

theorem mem_insertSorted_self (x : Nat) : ∀ l : List Nat, x ∈ insertSorted x l
  | [] => by simp [insertSorted]
  | z :: zs => by
    simp only [insertSorted]
    split
    · simp
    · split
      · rename_i h
        rw [h]
        simp
      · exact List.mem_cons_of_mem _ (mem_insertSorted_self x zs)

theorem mem_insertSorted_of_mem (x y : Nat) : ∀ l : List Nat, y ∈ l → y ∈ insertSorted x l
  | [], h => by simp at h
  | z :: zs, h => by
    simp only [insertSorted]
    split
    · exact List.mem_cons_of_mem _ h
    · split
      · exact h
      · rcases List.mem_cons.mp h with h | h
        · rw [h]
          simp
        · exact List.mem_cons_of_mem _ (mem_insertSorted_of_mem x y zs h)

theorem mem_of_mem_insertSorted (x y : Nat) :
    ∀ l : List Nat, y ∈ insertSorted x l → y = x ∨ y ∈ l
  | [], h => by
    simp [insertSorted] at h
    exact Or.inl h
  | z :: zs, h => by
    simp only [insertSorted] at h
    split at h
    · exact List.mem_cons.mp h
    · split at h
      · exact Or.inr h
      · rcases List.mem_cons.mp h with h | h
        · subst h
          exact Or.inr (by simp)
        · rcases mem_of_mem_insertSorted x y zs h with h | h
          · exact Or.inl h
          · exact Or.inr (List.mem_cons_of_mem _ h)

theorem asc_insertSorted (x : Nat) : ∀ l : List Nat, StrictAsc l → StrictAsc (insertSorted x l)
  | [], _ => by simp [insertSorted, StrictAsc]
  | z :: zs, h => by
    obtain ⟨hz, hzs⟩ := h
    simp only [insertSorted]
    split
    · rename_i hxz
      simp only [StrictAsc]
      refine ⟨?_, hz, hzs⟩
      intro y hy
      rcases List.mem_cons.mp hy with hy | hy
      · rw [hy]
        exact hxz
      · exact Nat.lt_trans hxz (hz y hy)
    · split
      · simp only [StrictAsc]
        exact ⟨hz, hzs⟩
      · rename_i h1 h2
        simp only [StrictAsc]
        refine ⟨?_, asc_insertSorted x zs hzs⟩
        intro y hy
        rcases mem_of_mem_insertSorted x y zs hy with hy | hy
        · omega
        · exact hz y hy

theorem asc_activeBits : ∀ bits : List Nat, StrictAsc (activeBits bits)
  | [] => trivial
  | b :: bs => asc_insertSorted b _ (asc_activeBits bs)

theorem mem_activeBits : ∀ (bits : List Nat) (b : Nat), b ∈ bits → b ∈ activeBits bits
  | [], _, h => by simp at h
  | x :: xs, b, h => by
    simp only [activeBits]
    rcases List.mem_cons.mp h with h | h
    · rw [h]
      exact mem_insertSorted_self _ _
    · exact mem_insertSorted_of_mem _ _ _ (mem_activeBits xs b h)

theorem slotOf_spec (x : Nat) :
    ∀ l : List Nat, x ∈ l → slotOf x l < l.length ∧ l[slotOf x l]? = some x
  | [], h => by simp at h
  | y :: ys, h => by
    simp only [slotOf]
    split
    · rename_i hy
      refine ⟨by simp, ?_⟩
      rw [List.getElem?_cons_zero, hy]
    · rename_i hy
      have hx : x ∈ ys := by
        rcases List.mem_cons.mp h with h | h
        · exact absurd h.symm hy
        · exact h
      obtain ⟨h1, h2⟩ := slotOf_spec x ys hx
      refine ⟨by simp only [List.length_cons]; omega, ?_⟩
      rw [List.getElem?_cons_succ]
      exact h2

theorem slotOf_unique (x : Nat) :
    ∀ (l : List Nat) (k : Nat), StrictAsc l → l[k]? = some x → slotOf x l = k
  | [], _, _, h => by simp at h
  | y :: _, 0, _, h => by
    rw [List.getElem?_cons_zero] at h
    simp only [slotOf]
    rw [ite_eq_left (Option.some.inj h)]
  | y :: ys, k + 1, hs, h => by
    rw [List.getElem?_cons_succ] at h
    obtain ⟨hlt, hs'⟩ := hs
    have hx := mem_of_getElem?_eq ys k x h
    have hne : y ≠ x := by
      have := hlt x hx
      omega
    simp only [slotOf]
    rw [ite_eq_right hne, slotOf_unique x ys k hs' h]

/-! ## Size bookkeeping over the `by_bit` dict -/

def sumLen (f : Nat → List Nat) : List Nat → Nat
  | [] => 0
  | a :: as => (f a).length + sumLen f as

theorem sumLen_nil : ∀ as : List Nat, sumLen (fun _ => ([] : List Nat)) as = 0
  | [] => rfl
  | _ :: as => by simp [sumLen, sumLen_nil as]

theorem sumLen_update_not_mem (f : Nat → List Nat) (b e : Nat) :
    ∀ as : List Nat, b ∉ as →
      sumLen (fun b' => if b' = b then f b ++ [e] else f b') as = sumLen f as
  | [], _ => rfl
  | a :: as, h => by
    have ha : a ≠ b := fun hab => h (by simp [hab])
    have ih := sumLen_update_not_mem f b e as (fun hm => h (List.mem_cons_of_mem _ hm))
    simp only [sumLen]
    rw [ite_eq_right ha, ih]

theorem sumLen_update (f : Nat → List Nat) (b e : Nat) :
    ∀ as : List Nat, StrictAsc as → b ∈ as →
      sumLen (fun b' => if b' = b then f b ++ [e] else f b') as = sumLen f as + 1
  | [], _, hm => by simp at hm
  | a :: as, hs, hm => by
    obtain ⟨hlt, hs'⟩ := hs
    simp only [sumLen]
    by_cases hab : a = b
    · have hnot : b ∉ as := fun hb => by
        have := hlt b hb
        omega
      rw [ite_eq_left hab, sumLen_update_not_mem f b e as hnot, hab]
      simp only [List.length_append, List.length_cons, List.length_nil] <;> omega
    · have hm' : b ∈ as := by
        rcases List.mem_cons.mp hm with h | h
        · exact absurd h.symm hab
        · exact h
      rw [ite_eq_right hab, sumLen_update f b e as hs' hm']
      omega

theorem sum_map_length (f : Nat → List Nat) :
    ∀ as : List Nat, ((as.map f).map List.length).sum = sumLen f as
  | [] => rfl
  | a :: as => by
    simp only [List.map_cons, List.sum_cons, sumLen]
    rw [sum_map_length f as]

/-! ## Fold invariant -/

structure FoldInv (bits active : List Nat) (st : FoldState) (n : Nat) : Prop where
  lenB : st.bucketId.length = n
  lenL : st.localIdx.length = n
  bid : ∀ e b, e < n → bits[e]? = some b → st.bucketId[e]? = some (slotOf b active)
  leftInv : ∀ e b, e < n → bits[e]? = some b →
    ∃ l, st.localIdx[e]? = some l ∧ (st.byBit b)[l]? = some e
  rightInv : ∀ b j x, (st.byBit b)[j]? = some x →
    x < n ∧ bits[x]? = some b ∧ st.localIdx[x]? = some j
  size : sumLen st.byBit active = n

theorem foldInit_inv (bits active : List Nat) : FoldInv bits active FoldState.init 0 where
  lenB := rfl
  lenL := rfl
  bid := fun e _ he _ => absurd he (Nat.not_lt_zero e)
  leftInv := fun e _ he _ => absurd he (Nat.not_lt_zero e)
  rightInv := fun _ _ _ hx => by simp [FoldState.init] at hx
  size := sumLen_nil active

theorem foldStep_inv (bits active : List Nat) (st : FoldState) (n b : Nat)
    (h : FoldInv bits active st n) (hb : bits[n]? = some b)
    (hasc : StrictAsc active) (hmem : b ∈ active) :
    FoldInv bits active (foldStep active st n b) (n + 1) := by
  obtain ⟨hlB, hlL, hbid, hleft, hright, hsize⟩ := h
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · show (st.bucketId ++ [slotOf b active]).length = n + 1
    simp [hlB]
  · show (st.localIdx ++ [(st.byBit b).length]).length = n + 1
    simp [hlL]
  · intro e b' he hb'
    show (st.bucketId ++ [slotOf b active])[e]? = some (slotOf b' active)
    by_cases hlt : e < n
    · rw [getElem?_snoc_lt _ _ _ (by rw [hlB]; exact hlt)]
      exact hbid e b' hlt hb'
    · have hen : e = n := by omega
      rw [hen, hb] at hb'
      have hbb : b = b' := Option.some.inj hb'
      rw [hen, ← hbb, ← hlB]
      exact getElem?_snoc_length _ _
  · intro e b' he hb'
    show ∃ l, (st.localIdx ++ [(st.byBit b).length])[e]? = some l ∧
      (if b' = b then st.byBit b ++ [n] else st.byBit b')[l]? = some e
    by_cases hlt : e < n
    · obtain ⟨l, hl1, hl2⟩ := hleft e b' hlt hb'
      refine ⟨l, ?_, ?_⟩
      · rw [getElem?_snoc_lt _ _ _ (by rw [hlL]; exact hlt)]
        exact hl1
      · by_cases hbb : b' = b
        · rw [ite_eq_left hbb]
          rw [hbb] at hl2
          rw [getElem?_snoc_lt _ _ _ (lt_of_getElem? _ _ _ hl2)]
          exact hl2
        · rw [ite_eq_right hbb]
          exact hl2
    · have hen : e = n := by omega
      rw [hen] at hb' ⊢
      rw [hb] at hb'
      have hbb : b' = b := (Option.some.inj hb').symm
      refine ⟨(st.byBit b).length, ?_, ?_⟩
      · rw [← hlL]
        exact getElem?_snoc_length _ _
      · rw [ite_eq_left hbb]
        exact getElem?_snoc_length _ _
  · intro b' j x hx
    change (if b' = b then st.byBit b ++ [n] else st.byBit b')[j]? = some x at hx
    show x < n + 1 ∧ bits[x]? = some b' ∧
      (st.localIdx ++ [(st.byBit b).length])[x]? = some j
    by_cases hbb : b' = b
    · rw [ite_eq_left hbb] at hx
      rw [hbb]
      rcases getElem?_snoc_some _ _ _ _ hx with ⟨_, hx'⟩ | ⟨hj, hxn⟩
      · obtain ⟨a1, a2, a3⟩ := hright b j x hx'
        refine ⟨by omega, a2, ?_⟩
        rw [getElem?_snoc_lt _ _ _ (by rw [hlL]; exact a1)]
        exact a3
      · refine ⟨by omega, by rw [hxn]; exact hb, ?_⟩
        rw [hxn, hj, ← hlL]
        exact getElem?_snoc_length _ _
    · rw [ite_eq_right hbb] at hx
      obtain ⟨a1, a2, a3⟩ := hright b' j x hx
      refine ⟨by omega, a2, ?_⟩
      rw [getElem?_snoc_lt _ _ _ (by rw [hlL]; exact a1)]
      exact a3
  · show sumLen (fun b' => if b' = b then st.byBit b ++ [n] else st.byBit b') active = n + 1
    rw [sumLen_update st.byBit b n active hasc hmem, hsize]

theorem foldMapping_inv (bits active : List Nat) (hasc : StrictAsc active)
    (hmem : ∀ b ∈ bits, b ∈ active) :
    ∀ (suf : List Nat) (n : Nat) (st : FoldState), FoldInv bits active st n →
      (∀ i, bits[n + i]? = suf[i]?) → n + suf.length = bits.length →
        FoldInv bits active (foldMapping active st (enumFrom n suf)) bits.length
  | [], n, st, h, _, hlen => by
    have hn : n = bits.length := by simpa using hlen
    rw [← hn]
    exact h
  | b :: suf, n, st, h, hsuf, hlen => by
    have hb : bits[n]? = some b := by
      have := hsuf 0
      simpa using this
    have hstep := foldStep_inv bits active st n b h hb hasc
      (hmem b (mem_of_getElem?_eq bits n b hb))
    exact foldMapping_inv bits active hasc hmem suf (n + 1) _ hstep
      (fun i => by
        have := hsuf (i + 1)
        rw [show n + 1 + i = n + (i + 1) by omega]
        simpa using this)
      (by simp only [List.length_cons] at hlen; omega)

theorem buildBucketMapping_inv (bits : List Nat) :
    FoldInv bits (activeBits bits) (foldOf bits) bits.length :=
  foldMapping_inv bits (activeBits bits) (asc_activeBits bits) (mem_activeBits bits) bits 0
    FoldState.init (foldInit_inv bits (activeBits bits)) (fun i => by simp) (by simp)

theorem bucketExperts_getElem? (bits : List Nat) (k : Nat) :
    (buildBucketMapping bits).bucketExperts[k]? =
      ((activeBits bits)[k]?).map (foldOf bits).byBit := by
  show ((activeBits bits).map (foldOf bits).byBit)[k]? = _
  rw [List.getElem?_map]

/-! ## Theorem 2.1 — in bounds -/

theorem bucket_mapping_in_bounds (bits : List Nat) (e : Nat) (he : e < bits.length) :
    ∃ k l es, (buildBucketMapping bits).bucketId[e]? = some k ∧
      (buildBucketMapping bits).localIdx[e]? = some l ∧
      (buildBucketMapping bits).bucketExperts[k]? = some es ∧
      k < (buildBucketMapping bits).active.length ∧ l < es.length := by
  have H := buildBucketMapping_inv bits
  obtain ⟨b, hb⟩ := exists_of_lt bits e he
  have hmem := mem_activeBits bits b (mem_of_getElem?_eq bits e b hb)
  obtain ⟨hk, hka⟩ := slotOf_spec b (activeBits bits) hmem
  obtain ⟨l, hl1, hl2⟩ := H.leftInv e b he hb
  refine ⟨slotOf b (activeBits bits), l, (foldOf bits).byBit b, H.bid e b he hb, hl1, ?_, hk,
    lt_of_getElem? _ _ _ hl2⟩
  simp [bucketExperts_getElem?, hka]

/-! ## Theorem 2.2 — bit-width preservation: `active[bucketId[e]] = bits[e]` -/

theorem bucket_mapping_preserves_bits (bits : List Nat) (e : Nat) (he : e < bits.length) :
    ∃ k, (buildBucketMapping bits).bucketId[e]? = some k ∧
      (buildBucketMapping bits).active[k]? = bits[e]? := by
  have H := buildBucketMapping_inv bits
  obtain ⟨b, hb⟩ := exists_of_lt bits e he
  have hmem := mem_activeBits bits b (mem_of_getElem?_eq bits e b hb)
  obtain ⟨_, hka⟩ := slotOf_spec b (activeBits bits) hmem
  refine ⟨slotOf b (activeBits bits), H.bid e b he hb, ?_⟩
  rw [hb]
  exact hka

/-! ## Theorem 2.3 — left inverse: `bucketExperts[bucketId[e]][localIdx[e]] = e` -/

theorem bucket_mapping_left_inv (bits : List Nat) (e : Nat) (he : e < bits.length) :
    ∃ k l es, (buildBucketMapping bits).bucketId[e]? = some k ∧
      (buildBucketMapping bits).localIdx[e]? = some l ∧
      (buildBucketMapping bits).bucketExperts[k]? = some es ∧ es[l]? = some e := by
  have H := buildBucketMapping_inv bits
  obtain ⟨b, hb⟩ := exists_of_lt bits e he
  have hmem := mem_activeBits bits b (mem_of_getElem?_eq bits e b hb)
  obtain ⟨_, hka⟩ := slotOf_spec b (activeBits bits) hmem
  obtain ⟨l, hl1, hl2⟩ := H.leftInv e b he hb
  refine ⟨slotOf b (activeBits bits), l, (foldOf bits).byBit b, H.bid e b he hb, hl1, ?_, hl2⟩
  simp [bucketExperts_getElem?, hka]

/-! ## Theorem 2.4 — right inverse (exhaustive, no foreign entries) -/

theorem bucket_mapping_right_inv (bits : List Nat) (b j e : Nat) (es : List Nat)
    (hb : (buildBucketMapping bits).bucketExperts[b]? = some es) (hj : es[j]? = some e) :
    b < (buildBucketMapping bits).active.length ∧ e < bits.length ∧
      (buildBucketMapping bits).bucketId[e]? = some b ∧
      (buildBucketMapping bits).localIdx[e]? = some j := by
  have H := buildBucketMapping_inv bits
  rw [bucketExperts_getElem?] at hb
  cases ha : (activeBits bits)[b]? with
  | none =>
    rw [ha] at hb
    simp at hb
  | some a =>
    rw [ha] at hb
    simp at hb
    rw [← hb] at hj
    obtain ⟨x1, x2, x3⟩ := H.rightInv a j e hj
    have hslot := slotOf_unique a (activeBits bits) b (asc_activeBits bits) ha
    refine ⟨lt_of_getElem? _ _ _ ha, x1, ?_, x3⟩
    rw [← hslot]
    exact H.bid e a x1 x2

/-! ## Theorem 2.5 — size conservation: `Σ_k |bucketExperts[k]| = E` -/

theorem bucket_sizes_sum (bits : List Nat) :
    ((buildBucketMapping bits).bucketExperts.map List.length).sum = bits.length := by
  show (((activeBits bits).map (foldOf bits).byBit).map List.length).sum = bits.length
  rw [sum_map_length]
  exact (buildBucketMapping_inv bits).size

end MlxQwen4Edge.TieredBucket
