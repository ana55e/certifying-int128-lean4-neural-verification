/-
  CertVerifier/Basic.lean

  Self-contained exact rational type Frac = { num : Int, den : Int, den_pos : 0 < den }
  with zero Mathlib dependencies and machine-checked algebraic/order lemmas.
-/

namespace CertVerifier

/-- Exact un-normalized rational number num / den with den > 0. -/
structure Frac where
  num : Int
  den : Int
  den_pos : 0 < den

namespace Frac

def ofInt (n : Int) : Frac := ⟨n, 1, Int.zero_lt_one⟩

def ofDyadic (n : Int) (D : Int) (hD : 0 < D) : Frac := ⟨n, D, hD⟩

def zero : Frac := ofInt 0
def one : Frac := ofInt 1

def neg (a : Frac) : Frac := ⟨-a.num, a.den, a.den_pos⟩

def add (a b : Frac) : Frac :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def sub (a b : Frac) : Frac := add a (neg b)

def mul (a b : Frac) : Frac :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def relu (a : Frac) : Frac :=
  if 0 ≤ a.num then a else zero

def le (a b : Frac) : Prop := a.num * b.den ≤ b.num * a.den
def lt (a b : Frac) : Prop := a.num * b.den < b.num * a.den
def eqv (a b : Frac) : Prop := a.num * b.den = b.num * a.den

instance : LE Frac := ⟨Frac.le⟩
instance : LT Frac := ⟨Frac.lt⟩
instance : Add Frac := ⟨Frac.add⟩
instance : Sub Frac := ⟨Frac.sub⟩
instance : Mul Frac := ⟨Frac.mul⟩
instance : Neg Frac := ⟨Frac.neg⟩

theorem le_def (a b : Frac) : (a ≤ b) = (a.num * b.den ≤ b.num * a.den) := rfl
theorem lt_def (a b : Frac) : (a < b) = (a.num * b.den < b.num * a.den) := rfl
theorem add_num (a b : Frac) : (a + b).num = a.num * b.den + b.num * a.den := rfl
theorem add_den (a b : Frac) : (a + b).den = a.den * b.den := rfl
theorem sub_num (a b : Frac) : (a - b).num = a.num * b.den + (-b.num) * a.den := rfl
theorem sub_den (a b : Frac) : (a - b).den = a.den * b.den := rfl
theorem mul_num (a b : Frac) : (a * b).num = a.num * b.num := rfl
theorem mul_den (a b : Frac) : (a * b).den = a.den * b.den := rfl
theorem neg_num (a : Frac) : (-a).num = -a.num := rfl
theorem neg_den (a : Frac) : (-a).den = a.den := rfl

theorem le_refl (a : Frac) : a ≤ a := Int.le_refl _
theorem eqv_refl (a : Frac) : eqv a a := rfl
theorem eqv_symm {a b : Frac} (h : eqv a b) : eqv b a := h.symm
theorem le_of_lt {a b : Frac} (h : a < b) : a ≤ b := Int.le_of_lt h
theorem le_of_eqv {a b : Frac} (h : eqv a b) : a ≤ b := Int.le_of_eq h

theorem lt_of_lt_of_le {a b c : Frac} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  rw [lt_def] at h1 ⊢
  rw [le_def] at h2
  have hb : 0 < b.den := b.den_pos
  have ha : 0 < a.den := a.den_pos
  have hc : 0 < c.den := c.den_pos
  have m1 : (a.num * b.den) * c.den < (b.num * a.den) * c.den :=
    Int.mul_lt_mul_of_pos_right h1 hc
  have m2 : (b.num * c.den) * a.den ≤ (c.num * b.den) * a.den :=
    Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt ha)
  have eqL : (a.num * c.den) * b.den = (a.num * b.den) * c.den := by ac_rfl
  have eqR : (c.num * a.den) * b.den = (c.num * b.den) * a.den := by ac_rfl
  have eqM : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by ac_rfl
  have hlt : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by
    rw [eqL, eqR]
    exact Int.lt_of_lt_of_le (by rw [← eqM]; exact m1) m2
  exact Int.lt_of_mul_lt_mul_right hlt (Int.le_of_lt hb)

theorem lt_of_le_of_lt {a b c : Frac} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rw [le_def] at h1
  rw [lt_def] at h2 ⊢
  have hb : 0 < b.den := b.den_pos
  have ha : 0 < a.den := a.den_pos
  have hc : 0 < c.den := c.den_pos
  have m1 : (a.num * b.den) * c.den ≤ (b.num * a.den) * c.den :=
    Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hc)
  have m2 : (b.num * c.den) * a.den < (c.num * b.den) * a.den :=
    Int.mul_lt_mul_of_pos_right h2 ha
  have eqL : (a.num * c.den) * b.den = (a.num * b.den) * c.den := by ac_rfl
  have eqR : (c.num * a.den) * b.den = (c.num * b.den) * a.den := by ac_rfl
  have eqM : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by ac_rfl
  have hlt : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by
    rw [eqL, eqR]
    exact Int.lt_of_le_of_lt m1 (by rw [eqM]; exact m2)
  exact Int.lt_of_mul_lt_mul_right hlt (Int.le_of_lt hb)

theorem le_trans {a b c : Frac} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := by
  rw [le_def] at h1 h2 ⊢
  have hb : 0 < b.den := b.den_pos
  have ha : 0 < a.den := a.den_pos
  have hc : 0 < c.den := c.den_pos
  have m1 : (a.num * b.den) * c.den ≤ (b.num * a.den) * c.den :=
    Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hc)
  have m2 : (b.num * c.den) * a.den ≤ (c.num * b.den) * a.den :=
    Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt ha)
  have eqL : (a.num * c.den) * b.den = (a.num * b.den) * c.den := by ac_rfl
  have eqR : (c.num * a.den) * b.den = (c.num * b.den) * a.den := by ac_rfl
  have eqM : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by ac_rfl
  have hle : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
    rw [eqL, eqR]
    exact Int.le_trans m1 (by rw [eqM]; exact m2)
  exact Int.le_of_mul_le_mul_right hle hb

theorem eqv_trans {a b c : Frac} (h1 : eqv a b) (h2 : eqv b c) : eqv a c :=
  Int.le_antisymm (le_trans (le_of_eqv h1) (le_of_eqv h2))
                  (le_trans (le_of_eqv (eqv_symm h2)) (le_of_eqv (eqv_symm h1)))

theorem add_le_add {a b c d : Frac} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  rw [le_def, add_num, add_num, add_den, add_den] at *
  have ha : 0 ≤ a.den := Int.le_of_lt a.den_pos
  have hb : 0 ≤ b.den := Int.le_of_lt b.den_pos
  have hc : 0 ≤ c.den := Int.le_of_lt c.den_pos
  have hd : 0 ≤ d.den := Int.le_of_lt d.den_pos
  have s1 : (a.num * c.den + c.num * a.den) * (b.den * d.den) =
      (a.num * b.den) * (c.den * d.den) + (c.num * d.den) * (a.den * b.den) := by
    rw [Int.add_mul]
    have t1 : (a.num * c.den) * (b.den * d.den) = (a.num * b.den) * (c.den * d.den) := by ac_rfl
    have t2 : (c.num * a.den) * (b.den * d.den) = (c.num * d.den) * (a.den * b.den) := by ac_rfl
    rw [t1, t2]
  have s2 : (b.num * d.den + d.num * b.den) * (a.den * c.den) =
      (b.num * a.den) * (c.den * d.den) + (d.num * c.den) * (a.den * b.den) := by
    rw [Int.add_mul]
    have t1 : (b.num * d.den) * (a.den * c.den) = (b.num * a.den) * (c.den * d.den) := by ac_rfl
    have t2 : (d.num * b.den) * (a.den * c.den) = (d.num * c.den) * (a.den * b.den) := by ac_rfl
    rw [t1, t2]
  rw [s1, s2]
  exact Int.add_le_add
    (Int.mul_le_mul_of_nonneg_right h1 (Int.mul_nonneg hc hd))
    (Int.mul_le_mul_of_nonneg_right h2 (Int.mul_nonneg ha hb))

theorem eqv_le_congr_left {a a' b : Frac} (heq : eqv a a') (h : a ≤ b) : a' ≤ b :=
  le_trans (le_of_eqv (eqv_symm heq)) h

theorem eqv_le_congr_right {a b b' : Frac} (heq : eqv b b') (h : a ≤ b) : a ≤ b' :=
  le_trans h (le_of_eqv heq)

theorem nonneg_iff {a : Frac} : (zero ≤ a) ↔ 0 ≤ a.num := by
  simp [le_def, zero, ofInt]

theorem mul_le_mul_of_nonneg_left {c a b : Frac} (hc : 0 ≤ c.num) (h : a ≤ b) :
    c * a ≤ c * b := by
  rw [le_def, mul_num, mul_num, mul_den, mul_den]
  rw [le_def] at h
  have h1 : (c.num * a.num) * (c.den * b.den) = (c.num * c.den) * (a.num * b.den) := by ac_rfl
  have h2 : (c.num * b.num) * (c.den * a.den) = (c.num * c.den) * (b.num * a.den) := by ac_rfl
  rw [h1, h2]
  exact Int.mul_le_mul_of_nonneg_left h (Int.mul_nonneg hc (Int.le_of_lt c.den_pos))

theorem neg_le_neg {a b : Frac} (h : a ≤ b) : -b ≤ -a := by
  rw [le_def, neg_num, neg_num, neg_den, neg_den]
  rw [le_def] at h
  simp only [Int.neg_mul]
  exact Int.neg_le_neg h

theorem add_comm_eqv (a b : Frac) : eqv (a + b) (b + a) := by
  simp only [eqv, add_num, add_den]
  rw [Int.add_comm (a.num * b.den) (b.num * a.den), Int.mul_comm a.den b.den]

theorem add_assoc_eqv (a b c : Frac) : eqv ((a + b) + c) (a + (b + c)) := by
  simp only [eqv, add_num, add_den, Int.add_mul]
  ac_rfl

theorem add_zero_eqv (a : Frac) : eqv (a + zero) a := by
  simp [eqv, zero, ofInt, add_num, add_den]

theorem zero_add_eqv (a : Frac) : eqv (zero + a) a := by
  simp [eqv, zero, ofInt, add_num, add_den]

theorem add_eqv_congr {a a' b b' : Frac} (h1 : eqv a a') (h2 : eqv b b') : eqv (a + b) (a' + b') :=
  Int.le_antisymm (add_le_add (le_of_eqv h1) (le_of_eqv h2))
                  (add_le_add (le_of_eqv (eqv_symm h1)) (le_of_eqv (eqv_symm h2)))

theorem mul_eqv_congr_left {c a a' : Frac} (hc : 0 ≤ c.num) (h : eqv a a') : eqv (c * a) (c * a') :=
  Int.le_antisymm (mul_le_mul_of_nonneg_left hc (le_of_eqv h))
                  (mul_le_mul_of_nonneg_left hc (le_of_eqv (eqv_symm h)))

theorem mul_add_eqv (c a b : Frac) : eqv (c * (a + b)) (c * a + c * b) := by
  simp only [eqv, mul_num, mul_den, add_num, add_den, Int.mul_add, Int.add_mul]
  ac_rfl

theorem mul_comm_eqv (a b : Frac) : eqv (a * b) (b * a) := by
  simp only [eqv, mul_num, mul_den]
  rw [Int.mul_comm a.num b.num, Int.mul_comm a.den b.den]

theorem mul_assoc_eqv (a b c : Frac) : eqv ((a * b) * c) (a * (b * c)) := by
  simp only [eqv, mul_num, mul_den]
  ac_rfl

theorem add_mul_eqv (a b c : Frac) : eqv ((a + b) * c) (a * c + b * c) := by
  exact eqv_trans (mul_comm_eqv (a + b) c)
    (eqv_trans (mul_add_eqv c a b) (add_eqv_congr (mul_comm_eqv c a) (mul_comm_eqv c b)))

theorem ofDyadic_mul_eqv (n1 D1 : Int) (hD1 : 0 < D1) (n2 D2 : Int) (hD2 : 0 < D2) :
    eqv (ofDyadic n1 D1 hD1 * ofDyadic n2 D2 hD2)
        (ofDyadic (n1 * n2) (D1 * D2) (Int.mul_pos hD1 hD2)) := rfl

theorem dyadic_add_same_eqv (n1 n2 D : Int) (hD : 0 < D) :
    eqv (ofDyadic n1 D hD + ofDyadic n2 D hD) (ofDyadic (n1 + n2) D hD) := by
  simp only [eqv, add_num, add_den, ofDyadic]
  rw [Int.add_mul, Int.mul_assoc, Int.mul_assoc, ← Int.add_mul]

theorem dyadic_rescale_eqv (n D : Int) (hD : 0 < D) (k : Int) (hk : 0 < k) :
    eqv (ofDyadic n D hD) (ofDyadic (n * k) (D * k) (Int.mul_pos hD hk)) := by
  simp only [eqv, ofDyadic]
  ac_rfl

theorem sub_le_iff_le_add {a b c : Frac} : (a - b ≤ c) ↔ (a ≤ c + b) := by
  simp only [le_def, sub_num, sub_den, add_num, add_den, Int.add_mul, Int.neg_mul]
  have e1 : a.num * (c.den * b.den) = a.num * b.den * c.den := by ac_rfl
  have e2 : c.num * b.den * a.den = c.num * (a.den * b.den) := by ac_rfl
  have e3 : b.num * c.den * a.den = b.num * a.den * c.den := by ac_rfl
  rw [e1, e2, e3]
  omega

def invNonzero (a : Frac) : Frac :=
  if h : 0 < a.num then ⟨a.den, a.num, h⟩
  else if h2 : a.num < 0 then ⟨-a.den, -a.num, by omega⟩
  else zero

theorem invNonzero_pos {a : Frac} (h : 0 < a.num) : 0 < (invNonzero a).num := by
  unfold invNonzero
  simp only [h, ↓reduceDIte]
  exact a.den_pos

theorem mul_invNonzero_eqv_one {a : Frac} (h : 0 < a.num) : eqv (a * invNonzero a) one := by
  unfold invNonzero
  simp only [h, ↓reduceDIte, eqv, one, ofInt, mul_num, mul_den, Int.mul_one, Int.one_mul]
  exact Int.mul_comm a.num a.den

theorem mul_one_eqv (a : Frac) : eqv (a * one) a := by
  simp [eqv, one, ofInt, mul_num, mul_den]

theorem one_mul_eqv (a : Frac) : eqv (one * a) a := by
  simp [eqv, one, ofInt, mul_num, mul_den]

theorem pos_of_pos_le {a b : Frac} (ha : 0 < a.num) (hab : a ≤ b) : 0 < b.num := by
  rw [le_def] at hab
  have h1 : 0 < a.num * b.den := Int.mul_pos ha b.den_pos
  have h2 : 0 < b.num * a.den := Int.lt_of_lt_of_le h1 hab
  by_cases hb : 0 < b.num
  · exact hb
  · have hle : b.num ≤ 0 := by omega
    have hnp : b.num * a.den ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg hle (Int.le_of_lt a.den_pos)
    omega

theorem mul_nonneg_of_nonneg {a b : Frac} (ha : 0 ≤ a.num) (hb : 0 ≤ b.num) : 0 ≤ (a * b).num :=
  Int.mul_nonneg ha hb

theorem sub_nonneg_of_le {a b : Frac} (h : a ≤ b) : 0 ≤ (b - a).num := by
  rw [le_def] at h
  simp only [sub_num, Int.neg_mul]
  omega

theorem mul_eqv_congr {a a' b b' : Frac} (h1 : eqv a a') (h2 : eqv b b') : eqv (a * b) (a' * b') := by
  simp only [eqv, mul_num, mul_den] at h1 h2 ⊢
  have e1 : a.num * b.num * (a'.den * b'.den) = (a.num * a'.den) * (b.num * b'.den) := by ac_rfl
  have e2 : a'.num * b'.num * (a.den * b.den) = (a'.num * a.den) * (b'.num * b.den) := by ac_rfl
  rw [e1, e2, h1, h2]

theorem invNonzero_le_antitone {a b : Frac} (ha : 0 < a.num) (hab : a ≤ b) :
    invNonzero b ≤ invNonzero a := by
  have hb : 0 < b.num := pos_of_pos_le ha hab
  unfold invNonzero
  simp only [ha, hb, ↓reduceDIte, le_def] at hab ⊢
  rw [Int.mul_comm b.den a.num, Int.mul_comm a.den b.num]
  exact hab

theorem sub_eqv_congr {a a' b b' : Frac} (h1 : eqv a a') (h2 : eqv b b') : eqv (a - b) (a' - b') := by
  simp only [eqv, sub_num, sub_den, Int.neg_mul, Int.add_mul] at h1 h2 ⊢
  have t1 : a.num * b.den * (a'.den * b'.den) = (a.num * a'.den) * (b.den * b'.den) := by ac_rfl
  have t2 : b.num * a.den * (a'.den * b'.den) = (b.num * b'.den) * (a.den * a'.den) := by ac_rfl
  have t3 : a'.num * b'.den * (a.den * b.den) = (a'.num * a.den) * (b.den * b'.den) := by ac_rfl
  have t4 : b'.num * a'.den * (a.den * b.den) = (b'.num * b.den) * (a.den * a'.den) := by ac_rfl
  rw [t1, t2, t3, t4, h1, h2]

theorem neg_eqv_congr {a b : Frac} (h : eqv a b) : eqv (-a) (-b) := by
  simp only [eqv, neg_num, neg_den] at h ⊢
  rw [Int.neg_mul, Int.neg_mul, h]

theorem mul_neg_eqv (a b : Frac) : eqv (a * (-b)) (-(a * b)) := by
  simp [eqv, mul_num, mul_den, neg_num, neg_den, Int.mul_neg]

theorem neg_mul_eqv (a b : Frac) : eqv ((-a) * b) (-(a * b)) := by
  simp [eqv, mul_num, mul_den, neg_num, neg_den, Int.neg_mul]

theorem neg_add_eqv (a b : Frac) : eqv (-(a + b)) (-a + (-b)) := by
  simp [eqv, neg_num, neg_den, add_num, add_den, Int.neg_add, Int.neg_mul]

theorem neg_neg_eqv (a : Frac) : eqv (-(-a)) a := by
  simp [eqv, neg_num, neg_den]

theorem add_neg_cancel_eqv (a : Frac) : eqv (a + (-a)) zero := by
  simp only [eqv, add_num, add_den, neg_num, neg_den, zero, ofInt, Int.neg_mul]
  omega

theorem sub_add_cancel_eqv (a b : Frac) : eqv ((a - b) + b) a := by
  have h1 : eqv ((a + (-b)) + b) (a + ((-b) + b)) := add_assoc_eqv a (-b) b
  have h2 : eqv ((-b) + b) zero := eqv_trans (add_comm_eqv (-b) b) (add_neg_cancel_eqv b)
  exact eqv_trans h1 (eqv_trans (add_eqv_congr (eqv_refl a) h2) (add_zero_eqv a))

theorem mul_sub_eqv (c a b : Frac) : eqv (c * (a - b)) (c * a - c * b) := by
  change eqv (c * (a + (-b))) (c * a + -(c * b))
  exact eqv_trans (mul_add_eqv c a (-b)) (add_eqv_congr (eqv_refl _) (mul_neg_eqv c b))

theorem sub_mul_eqv (a b c : Frac) : eqv ((a - b) * c) (a * c - b * c) := by
  change eqv ((a + (-b)) * c) (a * c + -(b * c))
  exact eqv_trans (add_mul_eqv a (-b) c) (add_eqv_congr (eqv_refl _) (neg_mul_eqv b c))

theorem add_swap_mid_eqv (a b c d : Frac) :
    eqv ((a + b) + (c + d)) ((a + c) + (b + d)) := by
  have h1 := add_assoc_eqv a b (c + d)
  have h2 := eqv_symm (add_assoc_eqv b c d)
  have h3 := add_eqv_congr (add_comm_eqv b c) (eqv_refl d)
  have h4 := add_assoc_eqv c b d
  have h5 := eqv_trans h2 (eqv_trans h3 h4)
  have h6 := eqv_trans h1 (add_eqv_congr (eqv_refl a) h5)
  exact eqv_trans h6 (eqv_symm (add_assoc_eqv a c (b + d)))

theorem add3_swap_eqv (a b c : Frac) : eqv ((a + b) + c) ((a + c) + b) := by
  exact eqv_trans (add_assoc_eqv a b c) (eqv_trans (add_eqv_congr (eqv_refl a) (add_comm_eqv b c)) (eqv_symm (add_assoc_eqv a c b)))

theorem cancel_pair_mid_eqv (a b c : Frac) : eqv ((a + b) + (c + (-b))) (a + c) := by
  have h1 := add_swap_mid_eqv a b c (-b)
  have h2 := add_eqv_congr (eqv_refl (a + c)) (add_neg_cancel_eqv b)
  exact eqv_trans h1 (eqv_trans h2 (add_zero_eqv _))

theorem invNonzero_secant_upper {gLo gHi g : Frac}
    (hLoPos : 0 < gLo.num) (h1 : gLo ≤ g) (h2 : g ≤ gHi) :
    invNonzero g ≤ (gLo + gHi - g) * (invNonzero gLo * invNonzero gHi) := by
  have hgPos : 0 < g.num := pos_of_pos_le hLoPos h1
  have hHiPos : 0 < gHi.num := pos_of_pos_le hgPos h2
  have h1' : 0 ≤ (g - gLo).num := sub_nonneg_of_le h1
  have h2' : 0 ≤ (gHi - g).num := sub_nonneg_of_le h2
  have hProd : zero ≤ (g - gLo) * (gHi - g) := nonneg_iff.mpr (mul_nonneg_of_nonneg h1' h2')
  have hId : eqv ((g - gLo) * (gHi - g) + gLo * gHi) (g * (gLo + gHi - g)) := by
    have p1 : eqv ((g - gLo) * (gHi - g)) ((g * gHi - g * g) + (gLo * g - gLo * gHi)) := by
      have s1 := sub_mul_eqv g gLo (gHi - g)
      have s2 := mul_sub_eqv g gHi g
      have s3 := mul_sub_eqv gLo gHi g
      have s4 : eqv (-(gLo * gHi - gLo * g)) (gLo * g + -(gLo * gHi)) :=
        eqv_trans (eqv_trans (neg_add_eqv (gLo * gHi) (-(gLo * g)))
          (add_eqv_congr (eqv_refl _) (neg_neg_eqv _))) (add_comm_eqv _ _)
      exact eqv_trans s1 (eqv_trans (sub_eqv_congr s2 s3) (add_eqv_congr (eqv_refl _) s4))
    have p2 : eqv ((g * gHi - g * g) + (gLo * g - gLo * gHi) + gLo * gHi)
        ((g * gHi - g * g) + gLo * g) := by
      have a1 := add_assoc_eqv (g * gHi - g * g) (gLo * g - gLo * gHi) (gLo * gHi)
      exact eqv_trans a1 (add_eqv_congr (eqv_refl _) (sub_add_cancel_eqv _ _))
    have p3 : eqv ((g * gHi - g * g) + gLo * g) (g * (gLo + gHi - g)) := by
      have a1 := add3_swap_eqv (g * gHi) (-(g * g)) (gLo * g)
      have a2 := eqv_trans a1 (sub_eqv_congr (add_comm_eqv (g * gHi) (gLo * g)) (eqv_refl (g * g)))
      have a3 := eqv_trans a2 (sub_eqv_congr (add_eqv_congr (mul_comm_eqv gLo g) (eqv_refl (g * gHi))) (eqv_refl (g * g)))
      have r1 : eqv (g * (gLo + gHi - g)) ((g * gLo + g * gHi) - g * g) :=
        eqv_trans (mul_sub_eqv g (gLo + gHi) g) (sub_eqv_congr (mul_add_eqv g gLo gHi) (eqv_refl _))
      exact eqv_trans a3 (eqv_symm r1)
    exact eqv_trans (add_eqv_congr p1 (eqv_refl _)) (eqv_trans p2 p3)
  have hMain : gLo * gHi ≤ g * (gLo + gHi - g) := by
    have hA := add_le_add hProd (le_refl (gLo * gHi))
    exact eqv_le_congr_right hId (eqv_le_congr_left (zero_add_eqv (gLo * gHi)) hA)
  let c := invNonzero g * (invNonzero gLo * invNonzero gHi)
  have hcPos : 0 ≤ c.num :=
    Int.le_of_lt (Int.mul_pos (invNonzero_pos hgPos) (Int.mul_pos (invNonzero_pos hLoPos) (invNonzero_pos hHiPos)))
  have hMul := mul_le_mul_of_nonneg_left hcPos hMain
  have hEqL : eqv (c * (gLo * gHi)) (invNonzero g) := by
    have e1 : eqv (c * (gLo * gHi)) (invNonzero g * ((gLo * invNonzero gLo) * (gHi * invNonzero gHi))) := by
      simp only [c, eqv, mul_num, mul_den]; ac_rfl
    have e2 := mul_eqv_congr (eqv_refl (invNonzero g))
      (mul_eqv_congr (mul_invNonzero_eqv_one hLoPos) (mul_invNonzero_eqv_one hHiPos))
    have e3 := mul_eqv_congr (eqv_refl (invNonzero g)) (mul_one_eqv one)
    exact eqv_trans e1 (eqv_trans e2 (eqv_trans e3 (mul_one_eqv _)))
  have hEqR : eqv (c * (g * (gLo + gHi - g))) ((gLo + gHi - g) * (invNonzero gLo * invNonzero gHi)) := by
    have e1 : eqv (c * (g * (gLo + gHi - g))) ((g * invNonzero g) * ((gLo + gHi - g) * (invNonzero gLo * invNonzero gHi))) := by
      simp only [c, eqv, mul_num, mul_den]; ac_rfl
    have e2 := mul_eqv_congr (mul_invNonzero_eqv_one hgPos)
      (eqv_refl ((gLo + gHi - g) * (invNonzero gLo * invNonzero gHi)))
    exact eqv_trans e1 (eqv_trans e2 (one_mul_eqv _))
  exact eqv_le_congr_right hEqR (eqv_le_congr_left hEqL hMul)

theorem invNonzero_tangent_lower {gMid g : Frac}
    (hMidPos : 0 < gMid.num) (hgPos : 0 < g.num) :
    (gMid + gMid - g) * (invNonzero gMid * invNonzero gMid) ≤ invNonzero g := by
  have hSq : zero ≤ (g - gMid) * (g - gMid) := by
    apply nonneg_iff.mpr
    simp only [mul_num]
    by_cases ht : 0 ≤ (g - gMid).num
    · exact Int.mul_nonneg ht ht
    · have hnt : 0 ≤ -(g - gMid).num := by omega
      have hn := Int.mul_nonneg hnt hnt
      rwa [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hn
  have hId : eqv (g * (gMid + gMid - g) + (g - gMid) * (g - gMid)) (gMid * gMid) := by
    have p1 : eqv (g * (gMid + gMid - g)) ((g * gMid + g * gMid) - g * g) :=
      eqv_trans (mul_sub_eqv g (gMid + gMid) g) (sub_eqv_congr (mul_add_eqv g gMid gMid) (eqv_refl _))
    have p2 : eqv ((g - gMid) * (g - gMid)) ((g * g - g * gMid) + (-(gMid * g) + gMid * gMid)) := by
      have s1 := sub_mul_eqv g gMid (g - gMid)
      have s2 := mul_sub_eqv g g gMid
      have s3 := mul_sub_eqv gMid g gMid
      have s4 : eqv (-(gMid * g - gMid * gMid)) (-(gMid * g) + gMid * gMid) :=
        eqv_trans (neg_add_eqv (gMid * g) (-(gMid * gMid))) (add_eqv_congr (eqv_refl _) (neg_neg_eqv _))
      exact eqv_trans s1 (eqv_trans (sub_eqv_congr s2 s3) (add_eqv_congr (eqv_refl _) s4))
    have p2' : eqv ((g - gMid) * (g - gMid)) ((g * g + gMid * gMid) + (-(g * gMid + g * gMid))) := by
      have hc := add_eqv_congr (eqv_refl (g * g - g * gMid))
        (add_eqv_congr (neg_eqv_congr (mul_comm_eqv gMid g)) (eqv_refl (gMid * gMid)))
      have s0 := eqv_trans p2 hc
      have sA := add_eqv_congr (eqv_refl (g * g + -(g * gMid))) (add_comm_eqv (-(g * gMid)) (gMid * gMid))
      have sB := add_swap_mid_eqv (g * g) (-(g * gMid)) (gMid * gMid) (-(g * gMid))
      have sw2 : eqv ((g * g + -(g * gMid)) + (-(g * gMid) + gMid * gMid))
          ((g * g + gMid * gMid) + (-(g * gMid + g * gMid))) :=
        eqv_trans sA (eqv_trans sB (add_eqv_congr (eqv_refl (g * g + gMid * gMid))
          (eqv_symm (neg_add_eqv (g * gMid) (g * gMid)))))
      exact eqv_trans s0 sw2
    let S := g * gMid + g * gMid
    let Q := g * g
    let M := gMid * gMid
    have pComb : eqv (g * (gMid + gMid - g) + (g - gMid) * (g - gMid)) ((S + (-Q)) + ((Q + M) + (-S))) :=
      add_eqv_congr p1 p2'
    have sw1 := add_swap_mid_eqv S (-Q) (Q + M) (-S)
    have sw2 := add_eqv_congr (add_comm_eqv S (Q + M)) (add_comm_eqv (-Q) (-S))
    have sw3 := eqv_trans (add_eqv_congr (eqv_refl (Q + M + S)) (add_comm_eqv (-S) (-Q)))
      (add_swap_mid_eqv (Q + M) S (-Q) (-S))
    have cS2 : eqv (((Q + M) + S) + ((-S) + (-Q))) M := by
      have c1 := add_eqv_congr (eqv_refl (Q + M + (-Q))) (add_neg_cancel_eqv S)
      have t1 := eqv_trans sw3 (eqv_trans c1 (add_zero_eqv (Q + M + (-Q))))
      have t2 := add_eqv_congr (add_comm_eqv Q M) (eqv_refl (-Q))
      have t3 := add_assoc_eqv M Q (-Q)
      have t4 := add_eqv_congr (eqv_refl M) (add_neg_cancel_eqv Q)
      exact eqv_trans t1 (eqv_trans t2 (eqv_trans t3 (eqv_trans t4 (add_zero_eqv M))))
    exact eqv_trans pComb (eqv_trans sw1 (eqv_trans sw2 cS2))
  have hMain : g * (gMid + gMid - g) ≤ gMid * gMid := by
    have hA := add_le_add (le_refl (g * (gMid + gMid - g))) hSq
    exact eqv_le_congr_right hId (eqv_le_congr_left (add_zero_eqv _) hA)
  let c := invNonzero g * (invNonzero gMid * invNonzero gMid)
  have hcPos : 0 ≤ c.num :=
    Int.le_of_lt (Int.mul_pos (invNonzero_pos hgPos) (Int.mul_pos (invNonzero_pos hMidPos) (invNonzero_pos hMidPos)))
  have hMul := mul_le_mul_of_nonneg_left hcPos hMain
  have hEqL : eqv (c * (g * (gMid + gMid - g))) ((gMid + gMid - g) * (invNonzero gMid * invNonzero gMid)) := by
    have e1 : eqv (c * (g * (gMid + gMid - g))) ((g * invNonzero g) * ((gMid + gMid - g) * (invNonzero gMid * invNonzero gMid))) := by
      simp only [c, eqv, mul_num, mul_den]; ac_rfl
    have e2 := mul_eqv_congr (mul_invNonzero_eqv_one hgPos)
      (eqv_refl ((gMid + gMid - g) * (invNonzero gMid * invNonzero gMid)))
    exact eqv_trans e1 (eqv_trans e2 (one_mul_eqv _))
  have hEqR : eqv (c * (gMid * gMid)) (invNonzero g) := by
    have e1 : eqv (c * (gMid * gMid)) (invNonzero g * ((gMid * invNonzero gMid) * (gMid * invNonzero gMid))) := by
      simp only [c, eqv, mul_num, mul_den]; ac_rfl
    have e2 := mul_eqv_congr (eqv_refl (invNonzero g))
      (mul_eqv_congr (mul_invNonzero_eqv_one hMidPos) (mul_invNonzero_eqv_one hMidPos))
    have e3 := mul_eqv_congr (eqv_refl (invNonzero g)) (mul_one_eqv one)
    exact eqv_trans e1 (eqv_trans e2 (eqv_trans e3 (mul_one_eqv _)))
  exact eqv_le_congr_right hEqR (eqv_le_congr_left hEqL hMul)

theorem mul_center_eqv (u v u0 v0 : Frac) :
    eqv (u * v) ((v0 * u + u0 * v - u0 * v0) + (u - u0) * (v - v0)) := by
  have p1 : eqv ((u - u0) * (v - v0)) ((u * v - u * v0) + (-(u0 * v) + u0 * v0)) := by
    have s1 := sub_mul_eqv u u0 (v - v0)
    have s2 := mul_sub_eqv u v v0
    have s3 := mul_sub_eqv u0 v v0
    have s4 : eqv (-(u0 * v - u0 * v0)) (-(u0 * v) + u0 * v0) :=
      eqv_trans (neg_add_eqv (u0 * v) (-(u0 * v0))) (add_eqv_congr (eqv_refl _) (neg_neg_eqv _))
    exact eqv_trans s1 (eqv_trans (sub_eqv_congr s2 s3) (add_eqv_congr (eqv_refl _) s4))
  have p2 : eqv ((v0 * u + u0 * v - u0 * v0) + (u - u0) * (v - v0))
      ((u * v0 + u0 * v - u0 * v0) + ((u * v - u * v0) + (-(u0 * v) + u0 * v0))) :=
    add_eqv_congr (sub_eqv_congr (add_eqv_congr (mul_comm_eqv v0 u) (eqv_refl _)) (eqv_refl _)) p1
  have p3 : eqv ((u * v0 + u0 * v - u0 * v0) + ((u * v - u * v0) + (-(u0 * v) + u0 * v0))) (u * v) := by
    let a := u * v0
    let b := u0 * v
    let c := u0 * v0
    let w := u * v
    have s1 := add_swap_mid_eqv (a + b) (-c) (w - a) (-b + c)
    have hL : eqv ((a + b) + (w - a)) (w + b) := by
      have l1 := add_comm_eqv (a + b) (w - a)
      have l2 := eqv_symm (add_assoc_eqv (w - a) a b)
      have l3 := add_eqv_congr (sub_add_cancel_eqv w a) (eqv_refl b)
      exact eqv_trans l1 (eqv_trans l2 l3)
    have hR : eqv (-c + (-b + c)) (-b) := by
      have r1 := add_eqv_congr (eqv_refl (-c)) (add_comm_eqv (-b) c)
      have r2 := eqv_symm (add_assoc_eqv (-c) c (-b))
      have r3 := eqv_trans (add_comm_eqv (-c) c) (add_neg_cancel_eqv c)
      have r4 := eqv_trans (add_eqv_congr r3 (eqv_refl (-b))) (zero_add_eqv (-b))
      exact eqv_trans r1 (eqv_trans r2 r4)
    have s2 := eqv_trans s1 (add_eqv_congr hL hR)
    have s3 := add_assoc_eqv w b (-b)
    have s4 := add_eqv_congr (eqv_refl w) (add_neg_cancel_eqv b)
    exact eqv_trans s2 (eqv_trans s3 (eqv_trans s4 (add_zero_eqv w)))
  exact eqv_symm (eqv_trans p2 p3)

theorem mul_abs_bounds {a b ha hb : Frac}
    (ha1 : -ha ≤ a) (ha2 : a ≤ ha) (hb1 : -hb ≤ b) (hb2 : b ≤ hb) :
    -(ha * hb) ≤ a * b ∧ a * b ≤ ha * hb := by
  rw [le_def] at ha1 ha2 hb1 hb2
  simp only [le_def, neg_num, neg_den, mul_num, mul_den, Int.neg_mul] at ha1 ha2 hb1 hb2 ⊢
  have h1 : 0 ≤ ha.num * a.den - a.num * ha.den := by omega
  have h2 : 0 ≤ a.num * ha.den + ha.num * a.den := by omega
  have h3 : 0 ≤ hb.num * b.den - b.num * hb.den := by omega
  have h4 : 0 ≤ b.num * hb.den + hb.num * b.den := by omega
  have p13 : 0 ≤ (ha.num * a.den - a.num * ha.den) * (hb.num * b.den - b.num * hb.den) := Int.mul_nonneg h1 h3
  have p24 : 0 ≤ (a.num * ha.den + ha.num * a.den) * (b.num * hb.den + hb.num * b.den) := Int.mul_nonneg h2 h4
  have p14 : 0 ≤ (ha.num * a.den - a.num * ha.den) * (b.num * hb.den + hb.num * b.den) := Int.mul_nonneg h1 h4
  have p23 : 0 ≤ (a.num * ha.den + ha.num * a.den) * (hb.num * b.den - b.num * hb.den) := Int.mul_nonneg h2 h3
  have hsumHi : (ha.num * a.den - a.num * ha.den) * (hb.num * b.den - b.num * hb.den) +
      (a.num * ha.den + ha.num * a.den) * (b.num * hb.den + hb.num * b.den) =
      2 * (ha.num * hb.num * (a.den * b.den) + a.num * b.num * (ha.den * hb.den)) := by
    simp only [Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add]
    have t1 : ha.num * a.den * (hb.num * b.den) = ha.num * hb.num * (a.den * b.den) := by ac_rfl
    have t2 : a.num * ha.den * (b.num * hb.den) = a.num * b.num * (ha.den * hb.den) := by ac_rfl
    have t3 : ha.num * a.den * (b.num * hb.den) = a.den * b.num * ha.num * hb.den := by ac_rfl
    have t4 : a.num * ha.den * (hb.num * b.den) = a.num * b.den * ha.den * hb.num := by ac_rfl
    omega
  have hsumLo : (ha.num * a.den - a.num * ha.den) * (b.num * hb.den + hb.num * b.den) +
      (a.num * ha.den + ha.num * a.den) * (hb.num * b.den - b.num * hb.den) =
      2 * (ha.num * hb.num * (a.den * b.den) - a.num * b.num * (ha.den * hb.den)) := by
    simp only [Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add]
    have t1 : ha.num * a.den * (hb.num * b.den) = ha.num * hb.num * (a.den * b.den) := by ac_rfl
    have t2 : a.num * ha.den * (b.num * hb.den) = a.num * b.num * (ha.den * hb.den) := by ac_rfl
    have t3 : ha.num * a.den * (b.num * hb.den) = a.den * b.num * ha.num * hb.den := by ac_rfl
    have t4 : a.num * ha.den * (hb.num * b.den) = a.num * b.den * ha.den * hb.num := by ac_rfl
    omega
  constructor <;> omega

end Frac
end CertVerifier
