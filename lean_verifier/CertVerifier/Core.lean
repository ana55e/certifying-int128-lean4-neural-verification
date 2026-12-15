/-
  CertVerifier/Core.lean

  Zero-dependency, zero-sorry Lean 4 proof kernel for pure-integer CROWN verification.
  Implements Lemma 1 (Endpoint-Convexity Upper-Chord Soundness, zero remainder loss),
  Theorem 1 (Directed Floor-Division Lower-Slope & Affine Rounding Soundness),
  exact pure-integer IBP & lazy progressive CROWN pre-activation verification,
  and end-to-end theorems `theorem_linear_lb_sound`, `theorem_box_cert_sound`,
  and `theorem_rhs_box_cert_sound`.
-/

import CertVerifier.Basic

namespace CertVerifier

/-! ## Integer Utilities & Powers of Two -/

/-- Exact floor division toward -infinity matching Python `//` and C `floor_div_pos` for `d > 0`. -/
def floorDiv (a d : Int) : Int :=
  if 0 < d then a.fdiv d else 0

/-- Exact ceiling division via floorDiv. -/
def ceilDiv (a d : Int) : Int :=
  -(floorDiv (-a) d)

def pow2Int (n : Nat) : Int := Int.ofNat (2 ^ n)

theorem pow2Int_pos (n : Nat) : 0 < pow2Int n := by
  unfold pow2Int
  have hp : 1 ≤ 2 ^ n := Nat.pow_pos (by decide : 0 < 2)
  exact Int.ofNat_le.mpr hp

theorem pow2Int_add (a b : Nat) : pow2Int (a + b) = pow2Int a * pow2Int b := by
  unfold pow2Int
  rw [Nat.pow_add]
  exact Int.natCast_mul (2 ^ a) (2 ^ b)

/-! ## Rational Vector Operations & Box Membership -/

def dotIntFrac : List Int → List Frac → Frac
  | [], _ => Frac.zero
  | _, [] => Frac.zero
  | w :: ws, x :: xs => Frac.ofInt w * x + dotIntFrac ws xs

def dotIntInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotIntInt as bs

def reluIntList : List Int → List Int
  | [] => []
  | v :: vs => (if 0 ≤ v then v else 0) :: reluIntList vs

def allTrue (p : α → Bool) : List α → Bool
  | [] => true
  | x :: xs => p x && allTrue p xs

def listsLeBool : List Int → List Int → Bool
  | [], [] => true
  | a :: as, b :: bs => decide (a ≤ b) && listsLeBool as bs
  | _, _ => false

def inBoxList : List Frac → List Int → List Int → (D_b : Int) → (0 < D_b) → Prop
  | [], [], [], _, _ => True
  | x :: xs, l :: ls, u :: us, D_b, hDb =>
      (Frac.ofDyadic l D_b hDb ≤ x ∧ x ≤ Frac.ofDyadic u D_b hDb) ∧
      inBoxList xs ls us D_b hDb
  | _, _, _, _, _ => False

theorem inBoxList_length_lo {x : List Frac} {lo hi : List Int} {D_b : Int} {hDb : 0 < D_b}
    (h : inBoxList x lo hi D_b hDb) : x.length = lo.length := by
  induction x generalizing lo hi with
  | nil => cases lo <;> cases hi <;> simp_all [inBoxList]
  | cons _ _ ih =>
    cases lo with
    | nil => cases hi <;> simp [inBoxList] at h
    | cons _ _ =>
      cases hi with
      | nil => simp [inBoxList] at h
      | cons _ _ => simp only [inBoxList] at h; simp [ih h.2]

theorem inBoxList_length_hi {x : List Frac} {lo hi : List Int} {D_b : Int} {hDb : 0 < D_b}
    (h : inBoxList x lo hi D_b hDb) : x.length = hi.length := by
  induction x generalizing lo hi with
  | nil => cases lo <;> cases hi <;> simp_all [inBoxList]
  | cons _ _ ih =>
    cases lo with
    | nil => cases hi <;> simp [inBoxList] at h
    | cons _ _ =>
      cases hi with
      | nil => simp [inBoxList] at h
      | cons _ _ => simp only [inBoxList] at h; simp [ih h.2]

theorem inBoxList_lo_getD {x : List Frac} {lo hi : List Int} {D_b : Int} {hDb : 0 < D_b}
    (h : inBoxList x lo hi D_b hDb) :
    ∀ (j : Nat), j < x.length → Frac.ofDyadic (lo.getD j 0) D_b hDb ≤ x.getD j Frac.zero := by
  induction x generalizing lo hi with
  | nil => intro j hj; cases hj
  | cons x0 xs ih =>
    cases lo with | nil => cases hi <;> simp [inBoxList] at h | cons l0 ls =>
    cases hi with | nil => simp [inBoxList] at h | cons u0 us =>
      simp only [inBoxList] at h
      intro j hj
      cases j with
      | zero => simp [List.getD, h.1.1]
      | succ j' => exact ih h.2 j' (Nat.lt_of_succ_lt_succ hj)

theorem inBoxList_hi_getD {x : List Frac} {lo hi : List Int} {D_b : Int} {hDb : 0 < D_b}
    (h : inBoxList x lo hi D_b hDb) :
    ∀ (j : Nat), j < x.length → x.getD j Frac.zero ≤ Frac.ofDyadic (hi.getD j 0) D_b hDb := by
  induction x generalizing lo hi with
  | nil => intro j hj; cases hj
  | cons x0 xs ih =>
    cases lo with | nil => cases hi <;> simp [inBoxList] at h | cons l0 ls =>
    cases hi with | nil => simp [inBoxList] at h | cons u0 us =>
      simp only [inBoxList] at h
      intro j hj
      cases j with
      | zero => simp [List.getD, h.1.2]
      | succ j' => exact ih h.2 j' (Nat.lt_of_succ_lt_succ hj)

theorem inBoxList_of_getD {z : List Frac} {lo hi : List Int} {D_b : Int} (hDb : 0 < D_b)
    (h1 : z.length = lo.length) (h2 : z.length = hi.length)
    (hc : ∀ (k : Nat), k < z.length →
      Frac.ofDyadic (lo.getD k 0) D_b hDb ≤ z.getD k Frac.zero ∧
      z.getD k Frac.zero ≤ Frac.ofDyadic (hi.getD k 0) D_b hDb) :
    inBoxList z lo hi D_b hDb := by
  induction z generalizing lo hi with
  | nil =>
    cases lo with | cons _ _ => simp at h1 | nil =>
    cases hi with | cons _ _ => simp at h2 | nil => trivial
  | cons z0 zs ih =>
    cases lo with | nil => simp at h1 | cons l0 ls =>
    cases hi with | nil => simp at h2 | cons u0 us =>
      simp only [inBoxList]
      have hc0 := hc 0 (by simp)
      simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at hc0
      refine ⟨hc0, ih (by simp at h1; exact h1) (by simp at h2; exact h2) ?_⟩
      intro k hk
      exact hc (k + 1) (Nat.succ_lt_succ hk)

theorem inBoxList_weaken_bool {x : List Frac} {l1 u1 l2 u2 : List Int} {D_b : Int} {hDb : 0 < D_b}
    (hx : inBoxList x l1 u1 D_b hDb)
    (hl : listsLeBool l2 l1 = true)
    (hu : listsLeBool u1 u2 = true) :
    inBoxList x l2 u2 D_b hDb := by
  induction x generalizing l1 u1 l2 u2 with
  | nil =>
    cases l1 <;> cases u1 <;> simp [inBoxList] at hx
    cases l2 <;> cases u2 <;> simp [listsLeBool] at hl hu
    simp [inBoxList]
  | cons x0 xs ih =>
    cases l1 with | nil => cases u1 <;> simp [inBoxList] at hx | cons a1 ls1 =>
    cases u1 with | nil => simp [inBoxList] at hx | cons b1 us1 =>
    cases l2 with | nil => simp [listsLeBool] at hl | cons a2 ls2 =>
    cases u2 with | nil => simp [listsLeBool] at hu | cons b2 us2 =>
      simp only [inBoxList] at hx ⊢
      simp only [listsLeBool, Bool.and_eq_true, decide_eq_true_eq] at hl hu
      have hla : Frac.ofDyadic a2 D_b hDb ≤ Frac.ofDyadic a1 D_b hDb := by
        simp only [Frac.le_def, Frac.ofDyadic]
        exact Int.mul_le_mul_of_nonneg_right hl.1 (Int.le_of_lt hDb)
      have hhb : Frac.ofDyadic b1 D_b hDb ≤ Frac.ofDyadic b2 D_b hDb := by
        simp only [Frac.le_def, Frac.ofDyadic]
        exact Int.mul_le_mul_of_nonneg_right hu.1 (Int.le_of_lt hDb)
      exact ⟨⟨Frac.le_trans hla hx.1.1, Frac.le_trans hx.1.2 hhb⟩, ih hx.2 hl.2 hu.2⟩

theorem relu_inBoxList {z : List Frac} {l u : List Int} {D_b : Int} {hDb : 0 < D_b}
    (h : inBoxList z l u D_b hDb) :
    inBoxList (z.map Frac.relu) (reluIntList l) (reluIntList u) D_b hDb := by
  induction z generalizing l u with
  | nil => cases l <;> cases u <;> simp_all [inBoxList, reluIntList]
  | cons z0 zs ih =>
    cases l with | nil => cases u <;> simp [inBoxList] at h | cons l0 ls =>
    cases u with | nil => simp [inBoxList] at h | cons u0 us =>
      simp only [inBoxList, List.map, reluIntList] at h ⊢
      rcases h with ⟨⟨hlo, hhi⟩, hrest⟩
      refine ⟨⟨?_, ?_⟩, ih hrest⟩
      · by_cases hzn : 0 ≤ z0.num
        · have hr : z0.relu = z0 := by simp [Frac.relu, hzn]
          rw [hr]
          by_cases hl : 0 ≤ l0
          · simp [hl, hlo]
          · simp [hl, Frac.le_def, Frac.ofDyadic]
            exact Int.mul_nonneg hzn (Int.le_of_lt hDb)
        · have hr : z0.relu = Frac.zero := by simp [Frac.relu, hzn]
          rw [hr]
          by_cases hl : 0 ≤ l0
          · rw [Frac.le_def] at hlo; simp only [Frac.ofDyadic] at hlo
            have h1 : 0 ≤ l0 * z0.den := Int.mul_nonneg hl (Int.le_of_lt z0.den_pos)
            have h2 : z0.num * D_b < 0 := Int.mul_neg_of_neg_of_pos (by omega) hDb
            omega
          · simp [hl, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt]
      · by_cases hzn : 0 ≤ z0.num
        · have hr : z0.relu = z0 := by simp [Frac.relu, hzn]
          rw [hr]
          by_cases hu : 0 ≤ u0
          · simp [hu, hhi]
          · rw [Frac.le_def] at hhi; simp only [Frac.ofDyadic] at hhi
            have h1 : 0 ≤ z0.num * D_b := Int.mul_nonneg hzn (Int.le_of_lt hDb)
            have h2 : u0 * z0.den < 0 := Int.mul_neg_of_neg_of_pos (by omega) z0.den_pos
            omega
        · have hr : z0.relu = Frac.zero := by simp [Frac.relu, hzn]
          rw [hr]
          by_cases hu : 0 ≤ u0
          · simp [hu, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt]
          · simp [hu, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt]

/-! ## Algebraic Transpose & Dot-Product Linearity -/

def addScaledVecAux (a : Int) : List Int → List Int → List Int
  | [], acc => acc
  | w :: ws, [] => (a * w) :: addScaledVecAux a ws []
  | w :: ws, s :: ss => (a * w + s) :: addScaledVecAux a ws ss

def addScaledVec (a : Int) (row acc : List Int) : List Int :=
  if a = 0 then
    match acc with
    | [] => row.map (fun _ => 0)
    | _ :: _ => acc
  else addScaledVecAux a row acc

def sumWeightedRows : List Int → List (List Int) → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, row :: rows => addScaledVec a row (sumWeightedRows as rows)

theorem dotIntFrac_zeros (ws : List Int) (x : List Frac) :
    Frac.eqv (dotIntFrac (ws.map (fun _ => (0 : Int))) x) Frac.zero := by
  induction ws generalizing x with
  | nil => simp [List.map, dotIntFrac, Frac.eqv_refl]
  | cons _ ws ih =>
    cases x with
    | nil => simp [List.map, dotIntFrac, Frac.eqv_refl]
    | cons x0 xs =>
      simp only [List.map, dotIntFrac]
      have h0 : Frac.eqv (Frac.ofInt 0 * x0) Frac.zero := by
        simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
      exact Frac.eqv_trans (Frac.add_eqv_congr h0 (ih xs)) (Frac.zero_add_eqv _)

theorem dotIntFrac_addScaledVecAux (a : Int) (row acc : List Int) (x : List Frac) :
    Frac.eqv (dotIntFrac (addScaledVecAux a row acc) x)
             (Frac.ofInt a * dotIntFrac row x + dotIntFrac acc x) := by
  induction row generalizing acc x with
  | nil =>
    simp only [addScaledVecAux, dotIntFrac]
    have h0 : Frac.eqv (Frac.ofInt a * Frac.zero) Frac.zero := by
      simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
    have h1 := Frac.add_eqv_congr h0 (Frac.eqv_refl (dotIntFrac acc x))
    exact Frac.eqv_trans (Frac.eqv_symm (Frac.zero_add_eqv (dotIntFrac acc x))) (Frac.eqv_symm h1)
  | cons w ws ih =>
    cases x with
    | nil =>
      cases acc <;> simp [addScaledVecAux, dotIntFrac, Frac.eqv, Frac.ofInt, Frac.zero, Frac.add_num, Frac.mul_num]
    | cons x0 xs =>
      cases acc with
      | nil =>
        simp only [addScaledVecAux, dotIntFrac]
        have hrec := ih [] xs
        have hm : Frac.eqv (Frac.ofInt (a * w) * x0) (Frac.ofInt a * (Frac.ofInt w * x0)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.mul_assoc]
        have hd : Frac.eqv (Frac.ofInt a * (Frac.ofInt w * x0 + dotIntFrac ws xs))
                           (Frac.ofInt a * (Frac.ofInt w * x0) + Frac.ofInt a * dotIntFrac ws xs) :=
          Frac.mul_add_eqv _ _ _
        have hs := Frac.add_eqv_congr hm (Frac.eqv_trans hrec (Frac.add_zero_eqv _))
        exact Frac.eqv_trans hs (Frac.eqv_trans (Frac.eqv_symm hd) (Frac.eqv_symm (Frac.add_zero_eqv _)))
      | cons s ss =>
        simp only [addScaledVecAux, dotIntFrac]
        have hrec := ih ss xs
        have h1 : Frac.eqv (Frac.ofInt (a * w + s) * x0)
                           (Frac.ofInt a * (Frac.ofInt w * x0) + Frac.ofInt s * x0) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den, Int.add_mul, Int.mul_assoc]
        have hsum := Frac.add_eqv_congr h1 hrec
        have r1 : Frac.eqv
            ((Frac.ofInt a * (Frac.ofInt w * x0) + Frac.ofInt s * x0) +
             (Frac.ofInt a * dotIntFrac ws xs + dotIntFrac ss xs))
            (Frac.ofInt a * (Frac.ofInt w * x0 + dotIntFrac ws xs) +
             (Frac.ofInt s * x0 + dotIntFrac ss xs)) := by
          simp only [Frac.eqv, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den,
                     Frac.ofInt, Int.add_mul, Int.mul_add]
          ac_rfl
        exact Frac.eqv_trans hsum r1

theorem dotIntFrac_addScaledVec (a : Int) (row acc : List Int) (x : List Frac) :
    Frac.eqv (dotIntFrac (addScaledVec a row acc) x)
             (Frac.ofInt a * dotIntFrac row x + dotIntFrac acc x) := by
  unfold addScaledVec
  by_cases ha : a = 0
  · subst ha
    simp only [↓reduceIte]
    have h0 : Frac.eqv (Frac.ofInt 0 * dotIntFrac row x) Frac.zero := by
      simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
    cases acc with
    | nil =>
      have hL := dotIntFrac_zeros row x
      have hR := Frac.add_eqv_congr h0 (Frac.eqv_refl (dotIntFrac [] x))
      have hZ : Frac.eqv (Frac.zero + dotIntFrac [] x) Frac.zero := by
        simp [dotIntFrac, Frac.eqv, Frac.zero, Frac.ofInt, Frac.add_num]
      exact Frac.eqv_trans hL (Frac.eqv_symm (Frac.eqv_trans hR hZ))
    | cons s ss =>
      have hR := Frac.add_eqv_congr h0 (Frac.eqv_refl (dotIntFrac (s :: ss) x))
      exact Frac.eqv_symm (Frac.eqv_trans hR (Frac.zero_add_eqv _))
  · simp only [ha, ↓reduceIte]
    exact dotIntFrac_addScaledVecAux a row acc x

theorem dotIntFrac_scale_eqv (c : Int) (as : List Int) (x : List Frac) :
    Frac.eqv (dotIntFrac (as.map (· * c)) x) (Frac.ofInt c * dotIntFrac as x) := by
  induction as generalizing x with
  | nil =>
    simp [List.map, dotIntFrac, Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
  | cons a as ih =>
    cases x with
    | nil =>
      simp [List.map, dotIntFrac, Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
    | cons x0 xs =>
      simp only [List.map, dotIntFrac]
      have hm : Frac.eqv (Frac.ofInt (a * c) * x0) (Frac.ofInt c * (Frac.ofInt a * x0)) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
        ac_rfl
      have hrec := ih xs
      have hd := Frac.mul_add_eqv (Frac.ofInt c) (Frac.ofInt a * x0) (dotIntFrac as xs)
      exact Frac.eqv_trans (Frac.add_eqv_congr hm hrec) (Frac.eqv_symm hd)

/-! ## Core Lemma 1 & Theorem 1 Per-Neuron Bounds -/

/-- **Lemma 1 (Endpoint-Convexity Upper-Chord Soundness, Zero Remainder Loss)** -/
theorem lemma1_upper_chord_sound
    {z : Frac} {l u a abs_a q delta D_b : Int} (hDb : 0 < D_b)
    (hlo : Frac.ofDyadic l D_b hDb ≤ z) (hhi : z ≤ Frac.ofDyadic u D_b hDb)
    (ha_neg : a + abs_a = 0)
    (hq0 : 0 ≤ q) (hq1 : q ≤ abs_a)
    (hd1 : -q * l ≤ delta) (hd2 : (abs_a - q) * u ≤ delta) :
    Frac.ofInt (-q) * z + Frac.ofDyadic (-delta) D_b hDb ≤ Frac.ofInt a * z.relu := by
  have hzden : 0 < z.den := z.den_pos
  by_cases hzn : 0 ≤ z.num
  · have hrelu : z.relu = z := by simp [Frac.relu, hzn]
    rw [hrelu]
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
               Frac.ofInt, Frac.ofDyadic, Int.one_mul]
    rw [Frac.le_def] at hhi; simp only [Frac.ofDyadic] at hhi
    have hdiff : 0 ≤ abs_a - q := by omega
    have m1 : (abs_a - q) * (z.num * D_b) ≤ (abs_a - q) * (u * z.den) :=
      Int.mul_le_mul_of_nonneg_left hhi hdiff
    have m2 : (abs_a - q) * u * z.den ≤ delta * z.den :=
      Int.mul_le_mul_of_nonneg_right hd2 (Int.le_of_lt hzden)
    have ha_eq : a = -abs_a := by omega
    rw [ha_eq]
    have t2 : (-abs_a * z.num) * (z.den * D_b) = (-abs_a * z.num * D_b) * z.den := by ac_rfl
    have eq1 : (abs_a - q) * (z.num * D_b) = abs_a * z.num * D_b - q * z.num * D_b := by
      rw [Int.sub_mul]; ac_rfl
    have eq2 : (abs_a - q) * (u * z.den) = (abs_a - q) * u * z.den := by ac_rfl
    rw [eq1, eq2] at m1
    have le1 : abs_a * z.num * D_b - q * z.num * D_b ≤ delta * z.den := Int.le_trans m1 m2
    have hneg1 : -q * z.num * D_b = -(q * z.num * D_b) := by simp [Int.neg_mul]
    have hneg2 : -abs_a * z.num * D_b = -(abs_a * z.num * D_b) := by simp [Int.neg_mul]
    have hneg3 : -delta * z.den = -(delta * z.den) := by simp [Int.neg_mul]
    have t3 : -q * z.num * D_b + -delta * z.den ≤ -abs_a * z.num * D_b := by omega
    rw [t2]
    exact Int.mul_le_mul_of_nonneg_right t3 (Int.le_of_lt hzden)
  · have hrelu : z.relu = Frac.zero := by simp [Frac.relu, hzn]
    rw [hrelu]
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
               Frac.ofInt, Frac.ofDyadic, Frac.zero, Int.mul_zero, Int.zero_mul, Int.one_mul, Int.mul_one]
    rw [Frac.le_def] at hlo; simp only [Frac.ofDyadic] at hlo
    have hneg : q * l * z.den ≤ q * z.num * D_b := by
      have m := Int.mul_le_mul_of_nonneg_left hlo hq0
      have e1 : q * (l * z.den) = q * l * z.den := by ac_rfl
      have e2 : q * (z.num * D_b) = q * z.num * D_b := by ac_rfl
      rw [e1, e2] at m; exact m
    have hfin : -q * z.num * D_b + -delta * z.den ≤ 0 := by
      have m2 : -delta * z.den ≤ -(-q * l) * z.den := by
        have := Int.mul_le_mul_of_nonneg_right (Int.neg_le_neg hd1) (Int.le_of_lt hzden)
        simpa [Int.neg_mul] using this
      have e3 : -q * z.num * D_b = -(q * z.num * D_b) := by simp [Int.neg_mul]
      have e4 : -(-q * l) * z.den = q * l * z.den := by simp [Int.neg_mul]
      omega
    exact hfin

/-- **Theorem 1a (Lower-Slope & Floor-Division Remainder Soundness, `a ≥ 0`)** -/
theorem lemma_lower_slope_sound
    {z : Frac} {l a kap a_tilde rem s_step D_lam D_b : Int}
    (hDlam : 0 < D_lam) (hDb : 0 < D_b)
    (hlo : Frac.ofDyadic l D_b hDb ≤ z)
    (ha0 : 0 ≤ a) (hkap0 : 0 ≤ kap) (hkap1 : kap ≤ D_lam)
    (hdiv : a * kap = a_tilde * D_lam + rem) (hrem0 : 0 ≤ rem)
    (hstep : s_step * D_lam ≤ rem * l) :
    Frac.ofInt a_tilde * z + Frac.ofDyadic s_step D_b hDb ≤ Frac.ofInt a * z.relu := by
  have hzden : 0 < z.den := z.den_pos
  rw [Frac.le_def] at hlo; simp only [Frac.ofDyadic] at hlo
  by_cases hzn : 0 ≤ z.num
  · have hrelu : z.relu = z := by simp [Frac.relu, hzn]
    rw [hrelu]
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
               Frac.ofInt, Frac.ofDyadic, Int.one_mul]
    suffices h : ((a_tilde * z.num * D_b + s_step * z.den) * z.den) * D_lam ≤
                 (a * z.num * (z.den * D_b)) * D_lam from
      Int.le_of_mul_le_mul_right h hDlam
    have hs : s_step * D_lam * z.den * z.den ≤ rem * l * z.den * z.den :=
      Int.mul_le_mul_of_nonneg_right (Int.mul_le_mul_of_nonneg_right hstep (Int.le_of_lt hzden)) (Int.le_of_lt hzden)
    have hrl : rem * l * z.den * z.den ≤ rem * z.num * D_b * z.den := by
      have m := Int.mul_le_mul_of_nonneg_right (Int.mul_le_mul_of_nonneg_left hlo hrem0) (Int.le_of_lt hzden)
      have e1 : rem * (l * z.den) * z.den = rem * l * z.den * z.den := by ac_rfl
      have e2 : rem * (z.num * D_b) * z.den = rem * z.num * D_b * z.den := by ac_rfl
      rw [e1, e2] at m; exact m
    have h_kap : a * kap * z.num * D_b * z.den ≤ a * D_lam * z.num * D_b * z.den :=
      Int.mul_le_mul_of_nonneg_right
        (Int.mul_le_mul_of_nonneg_right
          (Int.mul_le_mul_of_nonneg_right (Int.mul_le_mul_of_nonneg_left hkap1 ha0) hzn)
          (Int.le_of_lt hDb))
        (Int.le_of_lt hzden)
    have eL : ((a_tilde * z.num * D_b + s_step * z.den) * z.den) * D_lam =
              a_tilde * D_lam * z.num * D_b * z.den + s_step * D_lam * z.den * z.den := by
      rw [Int.add_mul, Int.add_mul]
      have p1 : a_tilde * z.num * D_b * z.den * D_lam = a_tilde * D_lam * z.num * D_b * z.den := by ac_rfl
      have p2 : s_step * z.den * z.den * D_lam = s_step * D_lam * z.den * z.den := by ac_rfl
      rw [p1, p2]
    have eMid : a_tilde * D_lam * z.num * D_b * z.den + rem * z.num * D_b * z.den =
                a * kap * z.num * D_b * z.den := by
      have hm : (a_tilde * D_lam + rem) * z.num * D_b * z.den = a * kap * z.num * D_b * z.den := by
        rw [← hdiv]
      rw [Int.add_mul, Int.add_mul, Int.add_mul] at hm
      exact hm
    have eR : (a * z.num * (z.den * D_b)) * D_lam = a * D_lam * z.num * D_b * z.den := by ac_rfl
    rw [eL, eR]; omega
  · have hrelu : z.relu = Frac.zero := by simp [Frac.relu, hzn]
    rw [hrelu]
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
               Frac.ofInt, Frac.ofDyadic, Frac.zero, Int.mul_zero, Int.zero_mul, Int.one_mul, Int.mul_one]
    suffices h : (a_tilde * z.num * D_b + s_step * z.den) * D_lam ≤ 0 by
      by_cases hp : a_tilde * z.num * D_b + s_step * z.den ≤ 0
      · exact hp
      · have : 0 < (a_tilde * z.num * D_b + s_step * z.den) * D_lam := Int.mul_pos (by omega) hDlam
        omega
    have hs : s_step * D_lam * z.den ≤ rem * l * z.den :=
      Int.mul_le_mul_of_nonneg_right hstep (Int.le_of_lt hzden)
    have hrl : rem * l * z.den ≤ rem * z.num * D_b := by
      have m := Int.mul_le_mul_of_nonneg_left hlo hrem0
      have e1 : rem * (l * z.den) = rem * l * z.den := by ac_rfl
      have e2 : rem * (z.num * D_b) = rem * z.num * D_b := by ac_rfl
      rw [e1, e2] at m; exact m
    have h_akz : a * kap * z.num * D_b ≤ 0 := by
      have hak : 0 ≤ a * kap := Int.mul_nonneg ha0 hkap0
      have hz0 : z.num * D_b ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (Int.le_of_lt hDb)
      have e := Int.mul_nonpos_of_nonneg_of_nonpos hak hz0
      have eq1 : a * kap * (z.num * D_b) = a * kap * z.num * D_b := by ac_rfl
      rw [eq1] at e; exact e
    have eL : (a_tilde * z.num * D_b + s_step * z.den) * D_lam =
              a_tilde * D_lam * z.num * D_b + s_step * D_lam * z.den := by
      rw [Int.add_mul]
      have p1 : a_tilde * z.num * D_b * D_lam = a_tilde * D_lam * z.num * D_b := by ac_rfl
      have p2 : s_step * z.den * D_lam = s_step * D_lam * z.den := by ac_rfl
      rw [p1, p2]
    have eMid : a_tilde * D_lam * z.num * D_b + rem * z.num * D_b = a * kap * z.num * D_b := by
      have hm : (a_tilde * D_lam + rem) * z.num * D_b = a * kap * z.num * D_b := by rw [← hdiv]
      rw [Int.add_mul, Int.add_mul] at hm
      exact hm
    rw [eL]; omega

/-- **Theorem 1b (Exact Backward Affine Remainder Rounding Soundness)** -/
theorem lemma_affine_round_sound
    {h : Frac} {l S a r s_step D_w D_b : Int}
    (hDw : 0 < D_w) (hDb : 0 < D_b)
    (hlo : Frac.ofDyadic l D_b hDb ≤ h)
    (hdiv : S = a * D_w + r) (hr0 : 0 ≤ r)
    (hstep : s_step * D_w ≤ r * l) :
    Frac.ofInt a * h + Frac.ofDyadic s_step D_b hDb ≤ Frac.ofDyadic S D_w hDw * h := by
  have hden : 0 < h.den := h.den_pos
  rw [Frac.le_def] at hlo; simp only [Frac.ofDyadic] at hlo
  simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
             Frac.ofInt, Frac.ofDyadic, Int.one_mul]
  have hs : s_step * D_w * h.den ≤ r * l * h.den :=
    Int.mul_le_mul_of_nonneg_right hstep (Int.le_of_lt hden)
  have hrl : r * l * h.den ≤ r * h.num * D_b := by
    have m := Int.mul_le_mul_of_nonneg_left hlo hr0
    have e1 : r * (l * h.den) = r * l * h.den := by ac_rfl
    have e2 : r * (h.num * D_b) = r * h.num * D_b := by ac_rfl
    rw [e1, e2] at m; exact m
  have hL : (a * h.num * D_b + s_step * h.den) * (D_w * h.den) =
            (a * D_w * h.num * D_b + s_step * D_w * h.den) * h.den := by
    rw [Int.add_mul]
    have p1 : a * h.num * D_b * (D_w * h.den) = (a * D_w * h.num * D_b) * h.den := by ac_rfl
    have p2 : s_step * h.den * (D_w * h.den) = (s_step * D_w * h.den) * h.den := by ac_rfl
    rw [p1, p2, ← Int.add_mul]
  have hR : S * h.num * (h.den * D_b) = (a * D_w * h.num * D_b + r * h.num * D_b) * h.den := by
    rw [hdiv, Int.add_mul, Int.add_mul]
    have p1 : a * D_w * h.num * (h.den * D_b) = a * D_w * h.num * D_b * h.den := by ac_rfl
    have p2 : r * h.num * (h.den * D_b) = r * h.num * D_b * h.den := by ac_rfl
    rw [p1, p2, ← Int.add_mul]
  rw [hL, hR]
  exact Int.mul_le_mul_of_nonneg_right (by omega) (Int.le_of_lt hden)

/-! ## Modular Backward ReLU & Affine Steps -/

def backwardReLUCoord (D_lam ai li ui kap : Int) : Int × Int × Bool :=
  if ai = 0 then
    (0, 0, true)
  else if 0 ≤ li then
    (ai, 0, true)
  else if ui ≤ 0 then
    (0, 0, true)
  else if 0 < ai then
    let kapOk := (0 ≤ kap) && (kap ≤ D_lam)
    let p := ai * kap
    let aTilde := floorDiv p D_lam
    let rem := p - aTilde * D_lam
    let remOk := 0 ≤ rem
    let stepD := floorDiv (rem * li) D_lam
    let stepOk := stepD * D_lam ≤ rem * li
    (aTilde, stepD, kapOk && remOk && stepOk)
  else
    let absA := -ai
    let denom := ui - li
    let kapU := if 0 < denom then floorDiv (ui * D_lam) denom else D_lam / 2
    let kapClamp := if kapU < 0 then 0 else if D_lam < kapU then D_lam else kapU
    let q := floorDiv (absA * kapClamp) D_lam
    let qOk := (0 ≤ q) && (q ≤ absA)
    let t1 := -q * li
    let t2 := (absA - q) * ui
    let delta := if t2 ≤ t1 then t1 else t2
    let dOk := (-q * li ≤ delta) && ((absA - q) * ui ≤ delta)
    (-q, -delta, qOk && dOk)

theorem backwardReLUCoord_sound {D_lam D_b ai li ui kap : Int}
    (hDlam : 0 < D_lam) (hDb : 0 < D_b)
    {z : Frac} (hlo : Frac.ofDyadic li D_b hDb ≤ z) (hhi : z ≤ Frac.ofDyadic ui D_b hDb)
    (hok : (backwardReLUCoord D_lam ai li ui kap).2.2 = true) :
    Frac.ofInt (backwardReLUCoord D_lam ai li ui kap).1 * z +
      Frac.ofDyadic (backwardReLUCoord D_lam ai li ui kap).2.1 D_b hDb
      ≤ Frac.ofInt ai * z.relu := by
  unfold backwardReLUCoord at hok ⊢
  by_cases h0 : ai = 0
  · subst h0
    simp only [↓reduceIte, Frac.le_def, Frac.add_num, Frac.add_den, Frac.ofInt, Frac.ofDyadic,
               Frac.mul_num, Frac.mul_den, Int.zero_mul, Int.add_zero]
    exact Int.le_refl 0
  · simp only [h0, ↓reduceIte] at hok ⊢
    by_cases hli : 0 ≤ li
    · simp only [hli, ↓reduceIte] at hok ⊢
      have hz0 : 0 ≤ z.num := by
        rw [Frac.le_def] at hlo; simp only [Frac.ofDyadic] at hlo
        have h1 : 0 ≤ li * z.den := Int.mul_nonneg hli (Int.le_of_lt z.den_pos)
        have h2 : 0 ≤ z.num * D_b := Int.le_trans h1 hlo
        by_cases hz : 0 ≤ z.num
        · exact hz
        · have h3 : z.num * D_b < 0 := Int.mul_neg_of_neg_of_pos (by omega) hDb
          omega
      have hrel : z.relu = z := by simp [Frac.relu, hz0]
      rw [hrel]
      simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.ofInt, Frac.ofDyadic,
                 Frac.mul_num, Frac.mul_den, Int.zero_mul, Int.add_zero]
      exact Int.le_of_eq (by ac_rfl)
    · simp only [hli, ↓reduceIte] at hok ⊢
      by_cases hui : ui ≤ 0
      · simp only [hui, ↓reduceIte] at hok ⊢
        have hzle : z.num ≤ 0 := by
          rw [Frac.le_def] at hhi; simp only [Frac.ofDyadic] at hhi
          have h1 : ui * z.den ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg hui (Int.le_of_lt z.den_pos)
          have h2 : z.num * D_b ≤ 0 := Int.le_trans hhi h1
          by_cases hz : z.num ≤ 0
          · exact hz
          · have h3 : 0 < z.num * D_b := Int.mul_pos (by omega) hDb
            omega
        by_cases hzn : 0 ≤ z.num
        · have hz0 : z.num = 0 := by omega
          have hrel : z.relu = z := by simp [Frac.relu, hzn]
          rw [hrel]; simp [Frac.le_def, Frac.ofInt, Frac.ofDyadic, Frac.add_num, Frac.mul_num, hz0]
        · have hrel : z.relu = Frac.zero := by simp [Frac.relu, hzn]
          rw [hrel]; simp [Frac.le_def, Frac.ofInt, Frac.ofDyadic, Frac.zero, Frac.add_num, Frac.mul_num]
      · simp only [hui, ↓reduceIte] at hok ⊢
        by_cases hai : 0 < ai
        · simp only [hai, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hok ⊢
          rcases hok with ⟨⟨⟨hkap0, hkap1⟩, hrem0⟩, hstep⟩
          exact lemma_lower_slope_sound hDlam hDb hlo (Int.le_of_lt hai) hkap0 hkap1
            (by omega) hrem0 hstep
        · simp only [hai, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hok ⊢
          rcases hok with ⟨⟨hq0, hq1⟩, ⟨hd1, hd2⟩⟩
          exact lemma1_upper_chord_sound hDb hlo hhi (by omega) hq0 hq1 hd1 hd2

def backwardReLUStep (D_lam : Int) :
    List Int → List Int → List Int → List Int → (List Int × Int × Bool)
  | [], [], [], [] => ([], 0, true)
  | ai :: as, li :: ls, ui :: us, kap :: kaps =>
      let (ap, d0, ok0) := backwardReLUCoord D_lam ai li ui kap
      let (rA, rD, rOk) := backwardReLUStep D_lam as ls us kaps
      (ap :: rA, d0 + rD, ok0 && rOk)
  | _, _, _, _ => ([], 0, false)

theorem backwardReLUStep_sound {D_lam D_b : Int} (hDlam : 0 < D_lam) (hDb : 0 < D_b)
    {A l u kap : List Int} {z : List Frac}
    (hz : inBoxList z l u D_b hDb)
    (hok : (backwardReLUStep D_lam A l u kap).2.2 = true) :
    dotIntFrac (backwardReLUStep D_lam A l u kap).1 z +
      Frac.ofDyadic (backwardReLUStep D_lam A l u kap).2.1 D_b hDb
      ≤ dotIntFrac A (z.map Frac.relu) := by
  induction A generalizing l u kap z with
  | nil =>
    cases l with | cons _ _ => simp [backwardReLUStep] at hok | nil =>
    cases u with | cons _ _ => simp [backwardReLUStep] at hok | nil =>
    cases kap with | cons _ _ => simp [backwardReLUStep] at hok | nil =>
    cases z with
    | cons _ _ => simp [inBoxList] at hz
    | nil => simp [backwardReLUStep, dotIntFrac, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt, Frac.add_num]
  | cons ai as ih =>
    cases l with | nil => cases u <;> cases kap <;> simp [backwardReLUStep] at hok | cons li ls =>
    cases u with | nil => cases kap <;> simp [backwardReLUStep] at hok | cons ui us =>
    cases kap with | nil => simp [backwardReLUStep] at hok | cons ki ks =>
    cases z with | nil => simp [inBoxList] at hz | cons z0 zs =>
      simp only [inBoxList] at hz
      rcases hz with ⟨⟨hlo0, hhi0⟩, hzrest⟩
      simp only [backwardReLUStep, Bool.and_eq_true] at hok ⊢
      rcases hok with ⟨hok0, hokrest⟩
      have hc := backwardReLUCoord_sound hDlam hDb hlo0 hhi0 hok0
      have hr := ih hzrest hokrest
      have hsum := Frac.add_le_add hc hr
      let rc := backwardReLUCoord D_lam ai li ui ki
      let rs := backwardReLUStep D_lam as ls us ks
      have heqvL : Frac.eqv
          (dotIntFrac (rc.1 :: rs.1) (z0 :: zs) + Frac.ofDyadic (rc.2.1 + rs.2.1) D_b hDb)
          ((Frac.ofInt rc.1 * z0 + Frac.ofDyadic rc.2.1 D_b hDb) +
           (dotIntFrac rs.1 zs + Frac.ofDyadic rs.2.1 D_b hDb)) := by
        simp only [dotIntFrac]
        have hd := Frac.dyadic_add_same_eqv rc.2.1 rs.2.1 D_b hDb
        have hs := Frac.add_eqv_congr (Frac.eqv_refl (Frac.ofInt rc.1 * z0 + dotIntFrac rs.1 zs)) (Frac.eqv_symm hd)
        have h4 : ∀ (p q r s : Frac), Frac.eqv ((p + q) + (r + s)) ((p + r) + (q + s)) := by
          intro p q r s
          simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]
          ac_rfl
        exact Frac.eqv_trans hs (h4 _ _ _ _)
      have heqvR : Frac.eqv
          (Frac.ofInt ai * z0.relu + dotIntFrac as (zs.map Frac.relu))
          (dotIntFrac (ai :: as) ((z0 :: zs).map Frac.relu)) :=
        Frac.eqv_refl _
      exact Frac.eqv_le_congr_right heqvR (Frac.eqv_le_congr_left (Frac.eqv_symm heqvL) hsum)

def backwardAffineRound (D_w : Int) : List Int → List Int → (List Int × Int × Bool)
  | [], [] => ([], 0, true)
  | sj :: sjs, lj :: ljs =>
      let aj := floorDiv sj D_w
      let rj := sj - aj * D_w
      let rOk := 0 ≤ rj
      let stepD := floorDiv (rj * lj) D_w
      let dOk := stepD * D_w ≤ rj * lj
      let (restA, restD, restOk) := backwardAffineRound D_w sjs ljs
      (aj :: restA, stepD + restD, rOk && dOk && restOk)
  | _, _ => ([], 0, false)

theorem backwardAffineRound_sound {D_w D_b : Int} (hDw : 0 < D_w) (hDb : 0 < D_b)
    {S prevLo : List Int} {h : List Frac}
    (hh : ∀ (j : Nat), j < S.length → Frac.ofDyadic (prevLo.getD j 0) D_b hDb ≤ h.getD j Frac.zero)
    (hlen : h.length = S.length)
    (hok : (backwardAffineRound D_w S prevLo).2.2 = true) :
    dotIntFrac (backwardAffineRound D_w S prevLo).1 h +
      Frac.ofDyadic (backwardAffineRound D_w S prevLo).2.1 D_b hDb
      ≤ Frac.ofDyadic 1 D_w hDw * dotIntFrac S h := by
  induction S generalizing prevLo h with
  | nil =>
    cases prevLo with | cons _ _ => simp [backwardAffineRound] at hok | nil =>
    cases h with | cons _ _ => simp at hlen | nil =>
      simp [backwardAffineRound, dotIntFrac, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt, Frac.add_num, Frac.mul_num]
  | cons sj sjs ih =>
    cases prevLo with | nil => simp [backwardAffineRound] at hok | cons lj ljs =>
    cases h with | nil => simp at hlen | cons h0 hs =>
      simp only [backwardAffineRound, Bool.and_eq_true, decide_eq_true_eq] at hok ⊢
      rcases hok with ⟨⟨hr0, hdOk⟩, hrestOk⟩
      have hh0 := hh 0 (by simp)
      simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at hh0
      have hdiv : sj = floorDiv sj D_w * D_w + (sj - floorDiv sj D_w * D_w) := by omega
      have hcoord := lemma_affine_round_sound hDw hDb hh0 hdiv hr0 hdOk
      have hrest := ih (fun j hj => hh (j + 1) (Nat.succ_lt_succ hj)) (by simp at hlen; exact hlen) hrestOk
      have hsum := Frac.add_le_add hcoord hrest
      have hmulS : Frac.eqv (Frac.ofDyadic sj D_w hDw * h0) (Frac.ofDyadic 1 D_w hDw * (Frac.ofInt sj * h0)) := by
        simp [Frac.eqv, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.mul_assoc]
      have heqvR : Frac.eqv
          (Frac.ofDyadic sj D_w hDw * h0 + Frac.ofDyadic 1 D_w hDw * dotIntFrac sjs hs)
          (Frac.ofDyadic 1 D_w hDw * dotIntFrac (sj :: sjs) (h0 :: hs)) := by
        simp only [dotIntFrac]
        have h1 := Frac.add_eqv_congr hmulS (Frac.eqv_refl (Frac.ofDyadic 1 D_w hDw * dotIntFrac sjs hs))
        exact Frac.eqv_trans h1 (Frac.eqv_symm (Frac.mul_add_eqv _ _ _))
      let rs := backwardAffineRound D_w sjs ljs
      let aj := floorDiv sj D_w
      let sd := floorDiv ((sj - aj * D_w) * lj) D_w
      have heqvL : Frac.eqv
          (dotIntFrac (aj :: rs.1) (h0 :: hs) + Frac.ofDyadic (sd + rs.2.1) D_b hDb)
          ((Frac.ofInt aj * h0 + Frac.ofDyadic sd D_b hDb) + (dotIntFrac rs.1 hs + Frac.ofDyadic rs.2.1 D_b hDb)) := by
        simp only [dotIntFrac]
        have hd := Frac.dyadic_add_same_eqv sd rs.2.1 D_b hDb
        have hs0 := Frac.add_eqv_congr (Frac.eqv_refl (Frac.ofInt aj * h0 + dotIntFrac rs.1 hs)) (Frac.eqv_symm hd)
        have h4 : ∀ (p q r s : Frac), Frac.eqv ((p + q) + (r + s)) ((p + r) + (q + s)) := by
          intro p q r s
          simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]
          ac_rfl
        exact Frac.eqv_trans hs0 (h4 _ _ _ _)
      exact Frac.eqv_le_congr_right heqvR (Frac.eqv_le_congr_left (Frac.eqv_symm heqvL) hsum)

/-! ## Dyadic MLP Evaluation & Full Backward Theorem -/

structure LayerSpec where
  weights : List (List Int)
  biases  : List Int

structure DyadicMLP where
  wBits  : Nat
  layers : List LayerSpec

def evalLinearLayerQ (W : List (List Int)) (b : List Int) (D_w : Int) (hDw : 0 < D_w)
    (h : List Frac) : List Frac :=
  match W, b with
  | [], _ => []
  | _, [] => []
  | row :: rows, bi :: bs =>
      (Frac.ofDyadic 1 D_w hDw * (Frac.ofInt bi + dotIntFrac row h)) ::
        evalLinearLayerQ rows bs D_w hDw h

def evalLayersQ : List LayerSpec → (D_w : Int) → (0 < D_w) → List Frac → List Frac
  | [], _, _, h => h
  | [lay], D_w, hDw, h => evalLinearLayerQ lay.weights lay.biases D_w hDw h
  | lay :: rest, D_w, hDw, h =>
      let z := evalLinearLayerQ lay.weights lay.biases D_w hDw h
      evalLayersQ rest D_w hDw (z.map Frac.relu)

def evalMLPQ (m : DyadicMLP) (x : List Frac) : List Frac :=
  evalLayersQ m.layers (pow2Int m.wBits) (pow2Int_pos m.wBits) x

theorem evalLinearLayerQ_length {W : List (List Int)} {b : List Int} {D_w : Int} {hDw : 0 < D_w}
    {h : List Frac} (hWb : W.length = b.length) :
    (evalLinearLayerQ W b D_w hDw h).length = W.length := by
  induction W generalizing b with
  | nil => cases b <;> simp [evalLinearLayerQ] at hWb ⊢
  | cons _ _ ih =>
    cases b with | nil => simp at hWb | cons _ _ =>
      simp [evalLinearLayerQ, ih (by simp at hWb; exact hWb)]

theorem evalLayersQ_append_single (pref : List LayerSpec) (lay : LayerSpec) (hne : pref ≠ [])
    (D_w : Int) (hDw : 0 < D_w) (x : List Frac) :
    evalLayersQ (pref ++ [lay]) D_w hDw x =
      evalLinearLayerQ lay.weights lay.biases D_w hDw ((evalLayersQ pref D_w hDw x).map Frac.relu) := by
  induction pref generalizing x with
  | nil => contradiction
  | cons p ps ih =>
    cases ps with
    | nil => simp [evalLayersQ]
    | cons p2 ps2 =>
      simp only [List.cons_append, evalLayersQ]
      exact ih (by intro h; cases h) _

theorem dotIntFrac_evalLinearLayerQ_eqv
    {A b : List Int} {W : List (List Int)} {D_w : Int} (hDw : 0 < D_w) (h : List Frac)
    (hLen : A.length = W.length ∧ A.length = b.length) :
    Frac.eqv (dotIntFrac A (evalLinearLayerQ W b D_w hDw h))
             (Frac.ofDyadic (dotIntInt A b) D_w hDw + Frac.ofDyadic 1 D_w hDw * dotIntFrac (sumWeightedRows A W) h) := by
  induction A generalizing W b with
  | nil =>
    cases W with | cons _ _ => simp at hLen | nil =>
    cases b with | cons _ _ => simp at hLen | nil =>
      simp [dotIntFrac, sumWeightedRows, dotIntInt,
            Frac.eqv, Frac.ofDyadic, Frac.zero, Frac.ofInt, Frac.add_num, Frac.mul_num]
  | cons a as ih =>
    cases W with | nil => simp at hLen | cons row rows =>
    cases b with | nil => simp at hLen | cons bi bs =>
      simp only [evalLinearLayerQ, dotIntFrac, sumWeightedRows, dotIntInt]
      have hLen' : as.length = rows.length ∧ as.length = bs.length := by simp at hLen; exact hLen
      have hrec := ih hLen'
      have hdot := dotIntFrac_addScaledVec a row (sumWeightedRows as rows) h
      have hsc := Frac.mul_eqv_congr_left (by simp [Frac.ofDyadic] : 0 ≤ (Frac.ofDyadic 1 D_w hDw).num) hdot
      have hl : Frac.eqv
          (Frac.ofInt a * (Frac.ofDyadic 1 D_w hDw * (Frac.ofInt bi + dotIntFrac row h)))
          (Frac.ofDyadic (a * bi) D_w hDw + Frac.ofDyadic 1 D_w hDw * (Frac.ofInt a * dotIntFrac row h)) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den]
        simp only [Int.mul_add, Int.add_mul, Int.one_mul]
        ac_rfl
      have hm := Frac.add_eqv_congr hl hrec
      have hcomb : Frac.eqv
          ((Frac.ofDyadic (a * bi) D_w hDw + Frac.ofDyadic 1 D_w hDw * (Frac.ofInt a * dotIntFrac row h)) +
           (Frac.ofDyadic (dotIntInt as bs) D_w hDw + Frac.ofDyadic 1 D_w hDw * dotIntFrac (sumWeightedRows as rows) h))
          (Frac.ofDyadic (a * bi + dotIntInt as bs) D_w hDw +
           Frac.ofDyadic 1 D_w hDw * (Frac.ofInt a * dotIntFrac row h + dotIntFrac (sumWeightedRows as rows) h)) := by
        have hda := Frac.dyadic_add_same_eqv (a * bi) (dotIntInt as bs) D_w hDw
        have hma := Frac.mul_add_eqv (Frac.ofDyadic 1 D_w hDw) (Frac.ofInt a * dotIntFrac row h) (dotIntFrac (sumWeightedRows as rows) h)
        have h4 : ∀ (p q r s : Frac), Frac.eqv ((p + q) + (r + s)) ((p + r) + (q + s)) := by
          intro p q r s
          simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]
          ac_rfl
        exact Frac.eqv_trans (h4 _ _ _ _) (Frac.add_eqv_congr hda (Frac.eqv_symm hma))
      exact Frac.eqv_trans hm (Frac.eqv_trans hcomb (Frac.add_eqv_congr (Frac.eqv_refl _) (Frac.eqv_symm hsc)))

def backwardOnFwd (D_w D_lam : Int) (shiftW : Nat) (xLo : List Int) :
    List LayerSpec → List (List Int) → List (List Int) → List (List Int) →
    List Int → (List Int × Int × Bool)
  | [], _, _, _, targetA => (targetA, 0, true)
  | [lay], _, _, _, targetA =>
      let okDim := (targetA.length == lay.weights.length) && (targetA.length == lay.biases.length) &&
                   allTrue (fun row => row.length == xLo.length) lay.weights
      let biasAcc := dotIntInt targetA lay.biases
      let dBias := biasAcc * pow2Int shiftW
      let S := sumWeightedRows targetA lay.weights
      let (A_in, dRem, okRem) := backwardAffineRound D_w S xLo
      (A_in, dBias + dRem, okDim && okRem)
  | lay :: restL, l0 :: ls, u0 :: us, k0 :: ks, targetA =>
      let (A_post, dRest, okRest) := backwardOnFwd D_w D_lam shiftW (reluIntList l0) restL ls us ks targetA
      let (A_pre, dRelu, okRelu) := backwardReLUStep D_lam A_post l0 u0 k0
      let okDim := (A_pre.length == lay.weights.length) && (A_pre.length == lay.biases.length) &&
                   allTrue (fun row => row.length == xLo.length) lay.weights
      let biasAcc := dotIntInt A_pre lay.biases
      let dBias := biasAcc * pow2Int shiftW
      let S := sumWeightedRows A_pre lay.weights
      let (A_0, dAff, okAff) := backwardAffineRound D_w S xLo
      (A_0, dRest + dRelu + dBias + dAff, okRest && okRelu && okDim && okAff)
  | _, _, _, _, targetA => (targetA, 0, false)

theorem length_sumWeightedRows {A : List Int} {W : List (List Int)} {d : Nat}
    (hne : A ≠ []) (hAW : A.length = W.length)
    (hrows : allTrue (fun row => row.length == d) W = true) :
    (sumWeightedRows A W).length = d := by
  have haddLen : ∀ (d0 : Nat) (a : Int) (v acc : List Int),
      v.length = d0 → (acc.length = d0 ∨ acc = []) → (addScaledVec a v acc).length = d0 := by
    intro d0 a v acc hv ha
    unfold addScaledVec
    by_cases ha0 : a = 0
    · simp only [ha0, ↓reduceIte]
      cases acc with
      | nil => simp [List.length_map, hv]
      | cons y ys =>
        cases ha with
        | inl h1 => exact h1
        | inr h2 => cases h2
    · simp only [ha0, ↓reduceIte]
      induction v generalizing d0 acc with
      | nil => cases hv; cases ha with | inl h1 => exact h1 | inr h2 => subst h2; rfl
      | cons x xs ihv =>
        cases d0 with
        | zero => simp at hv
        | succ d' =>
          cases acc with
          | nil => simp [addScaledVecAux]; exact ihv d' [] (by simp at hv; exact hv) (Or.inr rfl)
          | cons y ys =>
            cases ha with
            | inr hnil => cases hnil
            | inl hlen =>
              simp [addScaledVecAux]
              exact ihv d' ys (by simp at hv; exact hv) (Or.inl (by simp at hlen; exact hlen))
  induction A generalizing W with
  | nil => contradiction
  | cons a as ih =>
    cases W with
    | nil => simp at hAW
    | cons row rows =>
      simp only [allTrue, Bool.and_eq_true, beq_iff_eq] at hrows
      cases as with
      | nil =>
        cases rows with
        | nil => simp [sumWeightedRows]; exact haddLen d a row [] hrows.1 (Or.inr rfl)
        | cons _ _ => simp at hAW
      | cons _ _ =>
        simp only [sumWeightedRows]
        exact haddLen d a row _ hrows.1 (Or.inl (ih (by intro h; cases h) (by simp at hAW; exact hAW) hrows.2))

theorem backwardSingleAffine_sound
    {A : List Int} {W : List (List Int)} {b : List Int} {xLo : List Int} {h : List Frac}
    {wBits shiftW : Nat}
    (hh_len : h.length = xLo.length)
    (hh_lo : ∀ (j : Nat), j < h.length →
        Frac.ofDyadic (xLo.getD j 0) (pow2Int (wBits + shiftW)) (pow2Int_pos _) ≤ h.getD j Frac.zero)
    (hokDim : A.length = W.length ∧ A.length = b.length ∧ allTrue (fun row => row.length == xLo.length) W = true)
    (hokAff : (backwardAffineRound (pow2Int wBits) (sumWeightedRows A W) xLo).2.2 = true) :
    dotIntFrac (backwardAffineRound (pow2Int wBits) (sumWeightedRows A W) xLo).1 h +
      Frac.ofDyadic (dotIntInt A b * pow2Int shiftW +
        (backwardAffineRound (pow2Int wBits) (sumWeightedRows A W) xLo).2.1)
        (pow2Int (wBits + shiftW)) (pow2Int_pos _)
      ≤ dotIntFrac A (evalLinearLayerQ W b (pow2Int wBits) (pow2Int_pos wBits) h) := by
  let D_w := pow2Int wBits
  let D_s := pow2Int shiftW
  let D_b := pow2Int (wBits + shiftW)
  have hDw : 0 < D_w := pow2Int_pos wBits
  have hDb : 0 < D_b := pow2Int_pos (wBits + shiftW)
  have hDb_mul : D_b = D_w * D_s := pow2Int_add wBits shiftW
  have hEqvLayer := dotIntFrac_evalLinearLayerQ_eqv hDw h ⟨hokDim.1, hokDim.2.1⟩
  have hBiasScale : Frac.eqv
      (Frac.ofDyadic (dotIntInt A b * D_s) D_b hDb)
      (Frac.ofDyadic (dotIntInt A b) D_w hDw) := by
    simp only [Frac.eqv, Frac.ofDyadic]
    rw [hDb_mul]
    ac_rfl
  by_cases hAne : A = []
  · subst hAne
    cases W with | cons _ _ => simp at hokDim | nil =>
    cases b with | cons _ _ => simp at hokDim | nil =>
    have hS : sumWeightedRows [] [] = [] := rfl
    cases xLo with
    | cons _ _ => simp [hS, backwardAffineRound] at hokAff
    | nil =>
      cases h with
      | cons _ _ => simp at hh_len
      | nil =>
        simp [hS, backwardAffineRound, dotIntFrac, dotIntInt,
              Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt, Frac.add_num]
  · have hSLen : (sumWeightedRows A W).length = xLo.length :=
      length_sumWeightedRows hAne hokDim.1 hokDim.2.2
    have hh_S : h.length = (sumWeightedRows A W).length := hh_len.trans hSLen.symm
    have hAff := backwardAffineRound_sound hDw hDb
      (fun j hj => hh_lo j (by rw [hh_len, ← hSLen]; exact hj))
      hh_S hokAff
    have hSum := Frac.add_le_add hAff (Frac.le_of_eqv hBiasScale)
    have hReL : Frac.eqv
        (dotIntFrac (backwardAffineRound D_w (sumWeightedRows A W) xLo).1 h +
          Frac.ofDyadic (dotIntInt A b * D_s + (backwardAffineRound D_w (sumWeightedRows A W) xLo).2.1) D_b hDb)
        ((dotIntFrac (backwardAffineRound D_w (sumWeightedRows A W) xLo).1 h +
            Frac.ofDyadic (backwardAffineRound D_w (sumWeightedRows A W) xLo).2.1 D_b hDb) +
          Frac.ofDyadic (dotIntInt A b * D_s) D_b hDb) := by
      have hd := Frac.dyadic_add_same_eqv (dotIntInt A b * D_s) (backwardAffineRound D_w (sumWeightedRows A W) xLo).2.1 D_b hDb
      have hs := Frac.add_eqv_congr (Frac.eqv_refl (dotIntFrac (backwardAffineRound D_w (sumWeightedRows A W) xLo).1 h)) (Frac.eqv_symm hd)
      have h3 : ∀ (p q r : Frac), Frac.eqv (p + (q + r)) ((p + r) + q) := by
        intro p q r; simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]; ac_rfl
      exact Frac.eqv_trans hs (h3 _ _ _)
    have hReR : Frac.eqv
        (Frac.ofDyadic 1 D_w hDw * dotIntFrac (sumWeightedRows A W) h + Frac.ofDyadic (dotIntInt A b) D_w hDw)
        (dotIntFrac A (evalLinearLayerQ W b D_w hDw h)) :=
      Frac.eqv_trans (Frac.add_comm_eqv _ _) (Frac.eqv_symm hEqvLayer)
    exact Frac.eqv_le_congr_right hReR (Frac.eqv_le_congr_left (Frac.eqv_symm hReL) hSum)

def hiddenPreactInBoxes :
    List LayerSpec → List (List Int) → List (List Int) → (wBits B_work : Nat) → List Frac → Prop
  | [], [], [], _, _, _ => True
  | [_], [], [], _, _, _ => True
  | lay :: lay2 :: restL, l0 :: ls, u0 :: us, wBits, B_work, h =>
      let z := evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h
      inBoxList z l0 u0 (pow2Int B_work) (pow2Int_pos B_work) ∧
      hiddenPreactInBoxes (lay2 :: restL) ls us wBits B_work (z.map Frac.relu)
  | _, _, _, _, _, _ => False

theorem hiddenPreactInBoxes_snoc_direct
    {pref : List LayerSpec} {layCur layNext : LayerSpec}
    {prevLBs prevUBs : List (List Int)} {cl cu : List Int}
    {wBits B_work : Nat} {x : List Frac}
    (hne : pref ≠ [])
    (hPrev : hiddenPreactInBoxes (pref ++ [layCur]) prevLBs prevUBs wBits B_work x)
    (hCur : inBoxList (evalLayersQ (pref ++ [layCur]) (pow2Int wBits) (pow2Int_pos wBits) x) cl cu
        (pow2Int B_work) (pow2Int_pos B_work)) :
    hiddenPreactInBoxes ((pref ++ [layCur]) ++ [layNext]) (prevLBs ++ [cl]) (prevUBs ++ [cu]) wBits B_work x := by
  induction pref generalizing prevLBs prevUBs x with
  | nil => contradiction
  | cons p ps ih =>
    cases ps with
    | nil =>
      cases prevLBs with | nil => simp [hiddenPreactInBoxes] at hPrev | cons l0 ls =>
      cases prevUBs with | nil => simp [hiddenPreactInBoxes] at hPrev | cons u0 us =>
      have hls : ls = [] := by
        cases ls with | nil => rfl | cons _ _ => cases us <;> simp [hiddenPreactInBoxes] at hPrev
      have hus : us = [] := by
        subst hls; cases us with | nil => rfl | cons _ _ => simp [hiddenPreactInBoxes] at hPrev
      subst hls; subst hus
      simp only [List.cons_append, List.nil_append, hiddenPreactInBoxes, evalLayersQ] at hPrev hCur ⊢
      exact ⟨hPrev.1, ⟨hCur, trivial⟩⟩
    | cons p2 ps2 =>
      cases prevLBs with | nil => simp [hiddenPreactInBoxes] at hPrev | cons l0 ls =>
      cases prevUBs with | nil => simp [hiddenPreactInBoxes] at hPrev | cons u0 us =>
        simp only [List.cons_append, hiddenPreactInBoxes] at hPrev ⊢
        simp only [List.cons_append, evalLayersQ] at hCur
        exact ⟨hPrev.1, ih (by intro h; cases h) hPrev.2 hCur⟩

/-- **Theorem 1 (Full Multi-Layer Backward Soundness)** -/
theorem backwardOnFwd_sound
    {layers : List LayerSpec} {lBounds uBounds kappas : List (List Int)}
    {xLo targetA : List Int} {x : List Frac} {wBits B_work B_lam : Nat}
    (hShift : wBits ≤ B_work)
    (hxLen : x.length = xLo.length)
    (hxLo : ∀ (j : Nat), j < x.length →
        Frac.ofDyadic (xLo.getD j 0) (pow2Int B_work) (pow2Int_pos B_work) ≤ x.getD j Frac.zero)
    (hPreact : hiddenPreactInBoxes layers lBounds uBounds wBits B_work x)
    (hok : (backwardOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
              layers lBounds uBounds kappas targetA).2.2 = true) :
    dotIntFrac (backwardOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
                  layers lBounds uBounds kappas targetA).1 x +
      Frac.ofDyadic (backwardOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
                      layers lBounds uBounds kappas targetA).2.1 (pow2Int B_work) (pow2Int_pos B_work)
      ≤ dotIntFrac targetA (evalLayersQ layers (pow2Int wBits) (pow2Int_pos wBits) x) := by
  have hB : wBits + (B_work - wBits) = B_work := Nat.add_sub_cancel' hShift
  induction layers generalizing lBounds uBounds kappas xLo x with
  | nil =>
    simp only [backwardOnFwd, evalLayersQ]
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.ofDyadic]
    have h0 : 0 * (dotIntFrac targetA x).den = 0 := Int.zero_mul _
    rw [h0]
    simp only [Int.add_zero]
    exact Int.le_of_eq (by ac_rfl)
  | cons lay restL ih =>
    cases restL with
    | nil =>
      simp only [backwardOnFwd, Bool.and_eq_true, beq_iff_eq] at hok ⊢
      rcases hok with ⟨⟨⟨hAW, hAb⟩, hrows⟩, hAffOk⟩
      have hbw := backwardSingleAffine_sound (wBits := wBits) (shiftW := B_work - wBits)
        hxLen (by simpa [hB] using hxLo) ⟨hAW, hAb, hrows⟩ hAffOk
      simpa [hB, evalLayersQ] using hbw
    | cons lay1 rest1 =>
      cases lBounds with | nil => simp [backwardOnFwd] at hok | cons l0 ls =>
      cases uBounds with | nil => simp [backwardOnFwd] at hok | cons u0 us =>
      cases kappas with | nil => simp [backwardOnFwd] at hok | cons k0 ks =>
        simp only [hiddenPreactInBoxes] at hPreact
        rcases hPreact with ⟨hzBox, hRestPreact⟩
        simp only [backwardOnFwd, Bool.and_eq_true, beq_iff_eq] at hok ⊢
        rcases hok with ⟨⟨⟨hRestOk, hReluOk⟩, ⟨⟨hAW, hAb⟩, hrows⟩⟩, hAffOk⟩
        have hzReluBox := relu_inBoxList hzBox
        have hReluLen : ((evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x).map Frac.relu).length =
            (reluIntList l0).length := inBoxList_length_lo hzReluBox
        have hReluLo := inBoxList_lo_getD hzReluBox
        have hIH := ih hReluLen hReluLo hRestPreact hRestOk
        have hReL := backwardReLUStep_sound (pow2Int_pos B_lam) (pow2Int_pos B_work) hzBox hReluOk
        have hAf := backwardSingleAffine_sound (wBits := wBits) (shiftW := B_work - wBits)
          hxLen (by simpa [hB] using hxLo) ⟨hAW, hAb, hrows⟩ hAffOk
        simp only [hB] at hAf
        have hDb := pow2Int_pos B_work
        let bwR := backwardOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) (reluIntList l0) (lay1 :: rest1) ls us ks targetA
        let rlR := backwardReLUStep (pow2Int B_lam) bwR.1 l0 u0 k0
        let afR := backwardAffineRound (pow2Int wBits) (sumWeightedRows rlR.1 lay.weights) xLo
        have hStep1 : dotIntFrac afR.1 x +
            Frac.ofDyadic (bwR.2.1 + rlR.2.1 + dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1)
              (pow2Int B_work) hDb ≤
            dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
              Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb := by
          have s1 := Frac.add_le_add hAf (Frac.le_refl (Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb))
          have heq1 : Frac.eqv
              (dotIntFrac afR.1 x + Frac.ofDyadic (bwR.2.1 + rlR.2.1 + dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1) (pow2Int B_work) hDb)
              ((dotIntFrac afR.1 x + Frac.ofDyadic (dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1) (pow2Int B_work) hDb) +
                Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb) := by
            have ha := Frac.dyadic_add_same_eqv (dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1)
              (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb
            have he := Frac.add_eqv_congr (Frac.eqv_refl (dotIntFrac afR.1 x)) ha
            have hi : dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1 + (bwR.2.1 + rlR.2.1) =
                bwR.2.1 + rlR.2.1 + dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1 := by omega
            rw [hi] at he
            exact Frac.eqv_trans (Frac.eqv_symm he) (Frac.eqv_symm (Frac.add_assoc_eqv _ _ _))
          exact Frac.eqv_le_congr_left (Frac.eqv_symm heq1) s1
        have hStep2 : dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
              Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb ≤
            dotIntFrac bwR.1 ((evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x).map Frac.relu) +
              Frac.ofDyadic bwR.2.1 (pow2Int B_work) hDb := by
          have s2 := Frac.add_le_add hReL (Frac.le_refl (Frac.ofDyadic bwR.2.1 (pow2Int B_work) hDb))
          have heq2 : Frac.eqv
              (dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
                Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb)
              ((dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
                  Frac.ofDyadic rlR.2.1 (pow2Int B_work) hDb) +
                Frac.ofDyadic bwR.2.1 (pow2Int B_work) hDb) := by
            have ha := Frac.dyadic_add_same_eqv rlR.2.1 bwR.2.1 (pow2Int B_work) hDb
            have he := Frac.add_eqv_congr
              (Frac.eqv_refl (dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x))) ha
            have hi : rlR.2.1 + bwR.2.1 = bwR.2.1 + rlR.2.1 := by omega
            rw [hi] at he
            exact Frac.eqv_trans (Frac.eqv_symm he) (Frac.eqv_symm (Frac.add_assoc_eqv _ _ _))
          exact Frac.eqv_le_congr_left (Frac.eqv_symm heq2) s2
        exact Frac.le_trans hStep1 (Frac.le_trans hStep2 hIH)

/-! ## Box Minimum Soundness & Pure-Integer IBP -/

def minLinearSum : List Int → List Int → List Int → Int
  | [], _, _ => 0
  | aj :: as, lj :: ls, uj :: us => (if 0 ≤ aj then aj * lj else aj * uj) + minLinearSum as ls us
  | _, _, _ => 0

def evalLinearMinOnBox (A : List Int) (dInt : Int) (xLo xHi : List Int) : Int :=
  dInt + minLinearSum A xLo xHi

theorem minLinearSum_sound {A xLo xHi : List Int} {D_b : Int} (hDb : 0 < D_b)
    {x : List Frac} (hx : inBoxList x xLo xHi D_b hDb) (hALen : A.length = x.length) :
    Frac.ofDyadic (minLinearSum A xLo xHi) D_b hDb ≤ dotIntFrac A x := by
  induction A generalizing xLo xHi x with
  | nil =>
    cases x with | cons _ _ => simp at hALen | nil =>
      simp [minLinearSum, dotIntFrac, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt]
  | cons aj as ih =>
    cases x with | nil => simp at hALen | cons x0 xs =>
    cases xLo with | nil => cases xHi <;> simp [inBoxList] at hx | cons l0 ls =>
    cases xHi with | nil => simp [inBoxList] at hx | cons u0 us =>
      simp only [inBoxList] at hx
      simp only [minLinearSum, dotIntFrac]
      have hcoord : Frac.ofDyadic (if 0 ≤ aj then aj * l0 else aj * u0) D_b hDb ≤ Frac.ofInt aj * x0 := by
        by_cases haj : 0 ≤ aj
        · simp only [haj, ↓reduceIte, Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul]
          have hlo := hx.1.1; rw [Frac.le_def] at hlo; simp only [Frac.ofDyadic] at hlo
          have m := Int.mul_le_mul_of_nonneg_left hlo haj
          have e1 : aj * (l0 * x0.den) = aj * l0 * x0.den := by ac_rfl
          have e2 : aj * (x0.num * D_b) = aj * x0.num * D_b := by ac_rfl
          rw [e1, e2] at m; exact m
        · simp only [haj, ↓reduceIte, Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul]
          have hhi := hx.1.2; rw [Frac.le_def] at hhi; simp only [Frac.ofDyadic] at hhi
          have hna : 0 ≤ -aj := by omega
          have m := Int.mul_le_mul_of_nonneg_left hhi hna
          have e1 : -aj * (x0.num * D_b) = -(aj * x0.num * D_b) := by simp [Int.neg_mul]; ac_rfl
          have e2 : -aj * (u0 * x0.den) = -(aj * u0 * x0.den) := by simp [Int.neg_mul]; ac_rfl
          rw [e1, e2] at m; omega
      have hrec := ih hx.2 (by simp at hALen; exact hALen)
      have hadd := Frac.add_le_add hcoord hrec
      have heq := Frac.dyadic_add_same_eqv (if 0 ≤ aj then aj * l0 else aj * u0) (minLinearSum as ls us) D_b hDb
      exact Frac.eqv_le_congr_left heq hadd

theorem evalLinearMinOnBox_sound {A xLo xHi : List Int} {dInt D_b : Int} (hDb : 0 < D_b)
    {x : List Frac} (hx : inBoxList x xLo xHi D_b hDb) (hALen : A.length = x.length) :
    Frac.ofDyadic (evalLinearMinOnBox A dInt xLo xHi) D_b hDb ≤
      dotIntFrac A x + Frac.ofDyadic dInt D_b hDb := by
  unfold evalLinearMinOnBox
  have h1 := minLinearSum_sound hDb hx hALen
  have h2 := Frac.add_le_add h1 (Frac.le_refl (Frac.ofDyadic dInt D_b hDb))
  have heq : Frac.eqv (Frac.ofDyadic (dInt + minLinearSum A xLo xHi) D_b hDb)
      (Frac.ofDyadic (minLinearSum A xLo xHi) D_b hDb + Frac.ofDyadic dInt D_b hDb) := by
    have ha := Frac.dyadic_add_same_eqv (minLinearSum A xLo xHi) dInt D_b hDb
    rw [Int.add_comm] at ha
    exact Frac.eqv_symm ha
  exact Frac.eqv_le_congr_left (Frac.eqv_symm heq) h2

def ibpSum : List Int → List Int → List Int → Int × Int
  | [], _, _ => (0, 0)
  | w :: ws, l :: ls, u :: us =>
      let (rL, rU) := ibpSum ws ls us
      if 0 ≤ w then (w * l + rL, w * u + rU) else (w * u + rL, w * l + rU)
  | _, _, _ => (0, 0)

def ibpLayerCheck (W : List (List Int)) (b : List Int) (D_w : Int) (shiftW : Nat)
    (curLo curHi : List Int) : List Int × List Int × Bool :=
  match W, b with
  | [], [] => ([], [], true)
  | row :: rows, bi :: bs =>
      let okRowLen := (row.length == curLo.length) && (row.length == curHi.length)
      let (loNum, hiNum) := ibpSum row curLo curHi
      let bScaled := bi * pow2Int shiftW
      let loQ := floorDiv loNum D_w
      let hiQ := ceilDiv hiNum D_w
      let okDiv := (loQ * D_w ≤ loNum) && (hiNum ≤ hiQ * D_w)
      let (rLo, rHi, rOk) := ibpLayerCheck rows bs D_w shiftW curLo curHi
      ((loQ + bScaled) :: rLo, (hiQ + bScaled) :: rHi, okRowLen && okDiv && rOk)
  | _, _ => ([], [], false)

theorem ibpSum_sound {row curLo curHi : List Int} {h : List Frac} {D_b : Int} (hDb : 0 < D_b)
    (hh : inBoxList h curLo curHi D_b hDb) (hlen : row.length = h.length) :
    Frac.ofDyadic (ibpSum row curLo curHi).1 D_b hDb ≤ dotIntFrac row h ∧
      dotIntFrac row h ≤ Frac.ofDyadic (ibpSum row curLo curHi).2 D_b hDb := by
  induction row generalizing curLo curHi h with
  | nil =>
    cases h with | cons _ _ => simp at hlen | nil =>
      cases curLo with | cons _ _ => simp [inBoxList] at hh | nil =>
      cases curHi with | cons _ _ => simp [inBoxList] at hh | nil =>
        simp [ibpSum, dotIntFrac, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt]
  | cons w ws ih =>
    cases h with | nil => simp at hlen | cons h0 hs =>
    cases curLo with | nil => simp [inBoxList] at hh | cons l0 ls =>
    cases curHi with | nil => simp [inBoxList] at hh | cons u0 us =>
      simp only [inBoxList] at hh
      simp only [ibpSum, dotIntFrac]
      have hrec := ih hh.2 (by simp at hlen; exact hlen)
      by_cases hw : 0 ≤ w
      · simp only [hw, ↓reduceIte]
        have hmulL : Frac.ofDyadic (w * l0) D_b hDb ≤ Frac.ofInt w * h0 := by
          have hlo := hh.1.1; rw [Frac.le_def] at hlo
          simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at hlo ⊢
          have m := Int.mul_le_mul_of_nonneg_left hlo hw
          have e1 : w * (l0 * h0.den) = w * l0 * h0.den := by ac_rfl
          have e2 : w * (h0.num * D_b) = w * h0.num * D_b := by ac_rfl
          rw [e1, e2] at m; exact m
        have hmulU : Frac.ofInt w * h0 ≤ Frac.ofDyadic (w * u0) D_b hDb := by
          have hhi := hh.1.2; rw [Frac.le_def] at hhi
          simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at hhi ⊢
          have m := Int.mul_le_mul_of_nonneg_left hhi hw
          have e1 : w * (h0.num * D_b) = w * h0.num * D_b := by ac_rfl
          have e2 : w * (u0 * h0.den) = w * u0 * h0.den := by ac_rfl
          rw [e1, e2] at m; exact m
        exact ⟨Frac.eqv_le_congr_left (Frac.dyadic_add_same_eqv _ _ D_b hDb) (Frac.add_le_add hmulL hrec.1),
               Frac.eqv_le_congr_right (Frac.dyadic_add_same_eqv _ _ D_b hDb) (Frac.add_le_add hmulU hrec.2)⟩
      · simp only [hw, ↓reduceIte]
        have hnw : 0 ≤ -w := by omega
        have hmulL : Frac.ofDyadic (w * u0) D_b hDb ≤ Frac.ofInt w * h0 := by
          have hhi := hh.1.2; rw [Frac.le_def] at hhi
          simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at hhi ⊢
          have m := Int.mul_le_mul_of_nonneg_left hhi hnw
          have e1 : -w * (h0.num * D_b) = -(w * h0.num * D_b) := by simp [Int.neg_mul]; ac_rfl
          have e2 : -w * (u0 * h0.den) = -(w * u0 * h0.den) := by simp [Int.neg_mul]; ac_rfl
          rw [e1, e2] at m; omega
        have hmulU : Frac.ofInt w * h0 ≤ Frac.ofDyadic (w * l0) D_b hDb := by
          have hlo := hh.1.1; rw [Frac.le_def] at hlo
          simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at hlo ⊢
          have m := Int.mul_le_mul_of_nonneg_left hlo hnw
          have e1 : -w * (l0 * h0.den) = -(w * l0 * h0.den) := by simp [Int.neg_mul]; ac_rfl
          have e2 : -w * (h0.num * D_b) = -(w * h0.num * D_b) := by simp [Int.neg_mul]; ac_rfl
          rw [e1, e2] at m; omega
        exact ⟨Frac.eqv_le_congr_left (Frac.dyadic_add_same_eqv _ _ D_b hDb) (Frac.add_le_add hmulL hrec.1),
               Frac.eqv_le_congr_right (Frac.dyadic_add_same_eqv _ _ D_b hDb) (Frac.add_le_add hmulU hrec.2)⟩

theorem ibpLayerCheck_sound {W : List (List Int)} {b curLo curHi : List Int}
    {wBits shiftW : Nat} {h : List Frac}
    (hh : inBoxList h curLo curHi (pow2Int (wBits + shiftW)) (pow2Int_pos _))
    (hok : (ibpLayerCheck W b (pow2Int wBits) shiftW curLo curHi).2.2 = true) :
    inBoxList (evalLinearLayerQ W b (pow2Int wBits) (pow2Int_pos wBits) h)
      (ibpLayerCheck W b (pow2Int wBits) shiftW curLo curHi).1
      (ibpLayerCheck W b (pow2Int wBits) shiftW curLo curHi).2.1
      (pow2Int (wBits + shiftW)) (pow2Int_pos _) := by
  let D_w := pow2Int wBits
  let D_s := pow2Int shiftW
  let D_b := pow2Int (wBits + shiftW)
  have hDw := pow2Int_pos wBits
  have hDb := pow2Int_pos (wBits + shiftW)
  have hDb_mul : D_b = D_w * D_s := pow2Int_add wBits shiftW
  induction W generalizing b with
  | nil =>
    cases b with | cons _ _ => simp [ibpLayerCheck] at hok | nil =>
      simp [ibpLayerCheck, evalLinearLayerQ, inBoxList]
  | cons row rows ih =>
    cases b with | nil => simp [ibpLayerCheck] at hok | cons bi bs =>
      simp only [ibpLayerCheck, Bool.and_eq_true, decide_eq_true_eq] at hok ⊢
      rcases hok with ⟨⟨hRowLen, hDiv⟩, hrOk⟩
      have hRlen : row.length = curLo.length := by
        simp only [beq_iff_eq] at hRowLen; exact hRowLen.1
      have hLoQ : floorDiv (ibpSum row curLo curHi).1 D_w * D_w ≤ (ibpSum row curLo curHi).1 := hDiv.1
      have hHiQ : (ibpSum row curLo curHi).2 ≤ ceilDiv (ibpSum row curLo curHi).2 D_w * D_w := hDiv.2
      have hlen : row.length = h.length := hRlen.trans (inBoxList_length_lo hh).symm
      have hAcc := ibpSum_sound hDb hh hlen
      simp only [evalLinearLayerQ, inBoxList]
      refine ⟨⟨?_, ?_⟩, ih hrOk⟩
      · have hstep1 : Frac.ofDyadic (floorDiv (ibpSum row curLo curHi).1 (pow2Int wBits) * pow2Int wBits) D_b hDb ≤ dotIntFrac row h := by
          have hlq : Frac.ofDyadic (floorDiv (ibpSum row curLo curHi).1 (pow2Int wBits) * pow2Int wBits) D_b hDb ≤
              Frac.ofDyadic (ibpSum row curLo curHi).1 D_b hDb := by
            simp only [Frac.le_def, Frac.ofDyadic]
            exact Int.mul_le_mul_of_nonneg_right hLoQ (Int.le_of_lt hDb)
          exact Frac.le_trans hlq hAcc.1
        have hadd := Frac.add_le_add (Frac.le_refl (Frac.ofInt bi)) hstep1
        have hsc := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofDyadic 1 D_w hDw) (by simp [Frac.ofDyadic]) hadd
        have heq : Frac.eqv
            (Frac.ofDyadic (floorDiv (ibpSum row curLo curHi).1 (pow2Int wBits) + bi * pow2Int shiftW) (pow2Int (wBits + shiftW)) hDb)
            (Frac.ofDyadic 1 D_w hDw * (Frac.ofInt bi + Frac.ofDyadic (floorDiv (ibpSum row curLo curHi).1 (pow2Int wBits) * pow2Int wBits) D_b hDb)) := by
          dsimp only [D_w, D_s, D_b]
          simp only [Frac.eqv, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den]
          rw [pow2Int_add wBits shiftW]
          simp only [Int.mul_add, Int.add_mul, Int.one_mul, Int.mul_one]
          ac_rfl
        exact Frac.eqv_le_congr_left (Frac.eqv_symm heq) hsc
      · have hstep2 : dotIntFrac row h ≤ Frac.ofDyadic (ceilDiv (ibpSum row curLo curHi).2 (pow2Int wBits) * pow2Int wBits) D_b hDb := by
          have hhq : Frac.ofDyadic (ibpSum row curLo curHi).2 D_b hDb ≤
              Frac.ofDyadic (ceilDiv (ibpSum row curLo curHi).2 (pow2Int wBits) * pow2Int wBits) D_b hDb := by
            simp only [Frac.le_def, Frac.ofDyadic]
            exact Int.mul_le_mul_of_nonneg_right hHiQ (Int.le_of_lt hDb)
          exact Frac.le_trans hAcc.2 hhq
        have hadd := Frac.add_le_add (Frac.le_refl (Frac.ofInt bi)) hstep2
        have hsc := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofDyadic 1 D_w hDw) (by simp [Frac.ofDyadic]) hadd
        have heq : Frac.eqv
            (Frac.ofDyadic 1 D_w hDw * (Frac.ofInt bi + Frac.ofDyadic (ceilDiv (ibpSum row curLo curHi).2 (pow2Int wBits) * pow2Int wBits) D_b hDb))
            (Frac.ofDyadic (ceilDiv (ibpSum row curLo curHi).2 (pow2Int wBits) + bi * pow2Int shiftW) (pow2Int (wBits + shiftW)) hDb) := by
          dsimp only [D_w, D_s, D_b]
          simp only [Frac.eqv, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den]
          rw [pow2Int_add wBits shiftW]
          simp only [Int.mul_add, Int.add_mul, Int.one_mul, Int.mul_one]
          ac_rfl
        exact Frac.eqv_le_congr_right heq hsc

/-! ## Modular Lazy Pre-Activation Checker -/

def unitVecAt (k n : Nat) (val : Int) : List Int :=
  let rec go (idx : Nat) : Nat → List Int
    | 0 => []
    | r + 1 => (if idx = k then val else 0) :: go (idx + 1) r
  go 0 n

theorem dotIntFrac_unitVecAt (k : Nat) (val : Int) (z : List Frac) (hk : k < z.length) :
    Frac.eqv (dotIntFrac (unitVecAt k z.length val) z) (Frac.ofInt val * z.getD k Frac.zero) := by
  unfold unitVecAt
  suffices h : ∀ (idx : Nat) (zs : List Frac) (_ : idx ≤ k) (hbound : k < idx + zs.length),
      Frac.eqv (dotIntFrac (unitVecAt.go k val idx zs.length) zs)
               (Frac.ofInt val * zs.getD (k - idx) Frac.zero) by
    have hk2 : k < 0 + z.length := by omega
    simpa using h 0 z (Nat.zero_le k) hk2
  intro idx zs hk2 hbound
  induction zs generalizing idx with
  | nil => simp at hbound; omega
  | cons z0 zs ih =>
    simp only [List.length, unitVecAt.go, dotIntFrac]
    by_cases heq : idx = k
    · subst heq
      have hzeros : ∀ (j : Nat) (xs : List Frac), idx < j →
          Frac.eqv (dotIntFrac (unitVecAt.go idx val j xs.length) xs) Frac.zero := by
        intro j xs hj
        induction xs generalizing j with
        | nil => simp [unitVecAt.go, dotIntFrac, Frac.eqv_refl]
        | cons x0 xs' ihx =>
          have hne : j ≠ idx := by omega
          simp only [List.length, unitVecAt.go, hne, ↓reduceIte, dotIntFrac]
          have ihz := ihx (j + 1) (by omega)
          have h0 : Frac.eqv (Frac.ofInt 0 * x0) Frac.zero := by
            simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
          exact Frac.eqv_trans (Frac.add_eqv_congr h0 ihz) (Frac.zero_add_eqv _)
      have hz := hzeros (idx + 1) zs (by omega)
      have hres := Frac.add_eqv_congr (Frac.eqv_refl (Frac.ofInt val * z0)) hz
      have hk0 : idx - idx = 0 := Nat.sub_self idx
      rw [hk0]
      simp only [List.getD, List.getElem?_cons_zero, Option.getD_some]
      exact Frac.eqv_trans hres (Frac.add_zero_eqv _)
    · simp only [heq, ↓reduceIte]
      have ih1 := ih (idx + 1) (by omega) (by simp at hbound; omega)
      have h0 : Frac.eqv (Frac.ofInt 0 * z0) Frac.zero := by
        simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
      have hcomb := Frac.eqv_trans (Frac.add_eqv_congr h0 ih1) (Frac.zero_add_eqv _)
      have hdiff : k - idx = (k - (idx + 1)) + 1 := by omega
      rw [hdiff]
      simpa [List.getD] using hcomb

def heurKappaLayer (D_lam : Int) : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | l :: ls, u :: us => (if -l ≤ u then D_lam else 0) :: heurKappaLayer D_lam ls us

def heurKaps (D_lam : Int) : List (List Int) → List (List Int) → List (List Int)
  | [], _ => []
  | _, [] => []
  | ls :: lss, us :: uss => heurKappaLayer D_lam ls us :: heurKaps D_lam lss uss

def neuronPairOk (D_w D_a D_lam : Int) (shiftW : Nat) (xLo xHi : List Int)
    (prefixAndCur : List LayerSpec) (prevLBs prevUBs kaps : List (List Int))
    (k m : Nat) (il iu cl cu : Int) : Bool :=
  let okL :=
    if cl ≤ il then true
    else
      let cVec := unitVecAt k m D_a
      let (A0, d0, okB) := backwardOnFwd D_w D_lam shiftW xLo prefixAndCur prevLBs prevUBs kaps cVec
      let lbBig := evalLinearMinOnBox A0 d0 xLo xHi
      let lbI := floorDiv lbBig D_a
      okB && (A0.length == xLo.length) && (cl ≤ lbI) && (lbI * D_a ≤ lbBig)
  let okU :=
    if iu ≤ cu then true
    else
      let ncVec := unitVecAt k m (-D_a)
      let (A0, d0, okB) := backwardOnFwd D_w D_lam shiftW xLo prefixAndCur prevLBs prevUBs kaps ncVec
      let negUbBig := evalLinearMinOnBox A0 d0 xLo xHi
      let fDiv := floorDiv negUbBig D_a
      let ubI := -fDiv
      okB && (A0.length == xLo.length) && (ubI ≤ cu) && (fDiv * D_a ≤ negUbBig)
  okL && okU

theorem neuronPairOk_sound {k m wBits B_work B_a B_lam : Nat} (hShift : wBits ≤ B_work)
    {xLo xHi : List Int} {x : List Frac}
    (hxBox : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    {prefixLayers : List LayerSpec} {lay : LayerSpec}
    {prevLBs prevUBs : List (List Int)}
    (hPrevPreact : hiddenPreactInBoxes (prefixLayers ++ [lay]) prevLBs prevUBs wBits B_work x)
    {z : List Frac} (hk : k < z.length) (hm : z.length = m)
    (hzEq : z = evalLayersQ (prefixLayers ++ [lay]) (pow2Int wBits) (pow2Int_pos wBits) x)
    {il iu cl cu : Int}
    (hzIbp : Frac.ofDyadic il (pow2Int B_work) (pow2Int_pos B_work) ≤ z.getD k Frac.zero ∧
             z.getD k Frac.zero ≤ Frac.ofDyadic iu (pow2Int B_work) (pow2Int_pos B_work))
    (hok : neuronPairOk (pow2Int wBits) (pow2Int B_a) (pow2Int B_lam) (B_work - wBits) xLo xHi
      (prefixLayers ++ [lay]) prevLBs prevUBs (heurKaps (pow2Int B_lam) prevLBs prevUBs) k m il iu cl cu = true) :
    Frac.ofDyadic cl (pow2Int B_work) (pow2Int_pos B_work) ≤ z.getD k Frac.zero ∧
      z.getD k Frac.zero ≤ Frac.ofDyadic cu (pow2Int B_work) (pow2Int_pos B_work) := by
  let D_w := pow2Int wBits
  let D_a := pow2Int B_a
  let D_b := pow2Int B_work
  have hDa := pow2Int_pos B_a
  have hDb := pow2Int_pos B_work
  have hxLen := inBoxList_length_lo hxBox
  have hxLo := inBoxList_lo_getD hxBox
  simp only [neuronPairOk, Bool.and_eq_true] at hok
  rcases hok with ⟨hokL, hokU⟩
  constructor
  · by_cases hcl : cl ≤ il
    · have hle : Frac.ofDyadic cl D_b hDb ≤ Frac.ofDyadic il D_b hDb := by
        simp only [Frac.le_def, Frac.ofDyadic]; exact Int.mul_le_mul_of_nonneg_right hcl (Int.le_of_lt hDb)
      exact Frac.le_trans hle hzIbp.1
    · simp only [hcl, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hokL
      rcases hokL with ⟨⟨⟨hokB, hALen0⟩, hcl2⟩, hdivL⟩
      have hbw := backwardOnFwd_sound hShift hxLen hxLo hPrevPreact hokB
      have hALen : (backwardOnFwd D_w (pow2Int B_lam) (B_work - wBits) xLo (prefixLayers ++ [lay]) prevLBs prevUBs
          (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m D_a)).1.length = x.length :=
        hALen0.trans hxLen.symm
      have hmin := evalLinearMinOnBox_sound (dInt := (backwardOnFwd D_w (pow2Int B_lam) (B_work - wBits) xLo
          (prefixLayers ++ [lay]) prevLBs prevUBs (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m D_a)).2.1)
        hDb hxBox hALen
      have hunit := dotIntFrac_unitVecAt k D_a z hk
      rw [hm] at hunit
      rw [← hzEq] at hbw
      have hle_dot := Frac.eqv_le_congr_right hunit (Frac.le_trans hmin hbw)
      let zk := z.getD k Frac.zero
      let lbBig := evalLinearMinOnBox (backwardOnFwd D_w (pow2Int B_lam) (B_work - wBits) xLo
        (prefixLayers ++ [lay]) prevLBs prevUBs (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m D_a)).1
        (backwardOnFwd D_w (pow2Int B_lam) (B_work - wBits) xLo (prefixLayers ++ [lay]) prevLBs prevUBs
        (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m D_a)).2.1 xLo xHi
      have hcD : cl * D_a ≤ lbBig := by
        have m1 := Int.mul_le_mul_of_nonneg_right hcl2 (Int.le_of_lt hDa)
        exact Int.le_trans m1 hdivL
      have h1 : Frac.ofDyadic (cl * D_a) D_b hDb ≤ Frac.ofDyadic lbBig D_b hDb := by
        simp only [Frac.le_def, Frac.ofDyadic]; exact Int.mul_le_mul_of_nonneg_right hcD (Int.le_of_lt hDb)
      have h2 := Frac.le_trans h1 hle_dot
      simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at h2 ⊢
      -- Goal: cl * zk.den ≤ zk.num * D_b from (cl * D_a) * zk.den ≤ (D_a * zk.num) * D_b
      have hstep : (cl * zk.den) * D_a ≤ (zk.num * D_b) * D_a := by
        have e1 : (cl * zk.den) * D_a = cl * D_a * zk.den := by ac_rfl
        have e2 : (zk.num * D_b) * D_a = D_a * zk.num * D_b := by ac_rfl
        rw [e1, e2]; exact h2
      exact Int.le_of_mul_le_mul_right hstep hDa
  · by_cases hiu : iu ≤ cu
    · have hle : Frac.ofDyadic iu D_b hDb ≤ Frac.ofDyadic cu D_b hDb := by
        simp only [Frac.le_def, Frac.ofDyadic]; exact Int.mul_le_mul_of_nonneg_right hiu (Int.le_of_lt hDb)
      exact Frac.le_trans hzIbp.2 hle
    · simp only [hiu, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hokU
      rcases hokU with ⟨⟨⟨hokB, hALen0⟩, hcu2⟩, hdivU⟩
      have hbw := backwardOnFwd_sound hShift hxLen hxLo hPrevPreact hokB
      have hALen : (backwardOnFwd D_w (pow2Int B_lam) (B_work - wBits) xLo (prefixLayers ++ [lay]) prevLBs prevUBs
          (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m (-D_a))).1.length = x.length :=
        hALen0.trans hxLen.symm
      have hmin := evalLinearMinOnBox_sound (dInt := (backwardOnFwd D_w (pow2Int B_lam) (B_work - wBits) xLo
          (prefixLayers ++ [lay]) prevLBs prevUBs (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m (-D_a))).2.1)
        hDb hxBox hALen
      have hunit := dotIntFrac_unitVecAt k (-D_a) z hk
      rw [hm] at hunit
      rw [← hzEq] at hbw
      have hle_dot := Frac.eqv_le_congr_right hunit (Frac.le_trans hmin hbw)
      let negUbBig := evalLinearMinOnBox (backwardOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
        (prefixLayers ++ [lay]) prevLBs prevUBs (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m (-pow2Int B_a))).fst
        (backwardOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo (prefixLayers ++ [lay]) prevLBs prevUBs
        (heurKaps (pow2Int B_lam) prevLBs prevUBs) (unitVecAt k m (-pow2Int B_a))).snd.fst xLo xHi
      have hNegFlip : ∀ x y : Int, -x ≤ y → -y ≤ x := fun x y hxy => by omega
      have hcneg : -cu ≤ floorDiv negUbBig (pow2Int B_a) := hNegFlip _ cu hcu2
      have hcuD : (-cu) * pow2Int B_a ≤ negUbBig := by
        have m1 := Int.mul_le_mul_of_nonneg_right hcneg (Int.le_of_lt hDa)
        exact Int.le_trans m1 hdivU
      have h1 : Frac.ofDyadic (-cu * pow2Int B_a) (pow2Int B_work) hDb ≤ Frac.ofDyadic negUbBig (pow2Int B_work) hDb := by
        simp only [Frac.le_def, Frac.ofDyadic]; exact Int.mul_le_mul_of_nonneg_right hcuD (Int.le_of_lt hDb)
      have h2 := Frac.le_trans h1 hle_dot
      simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at h2 ⊢
      have hstep : (-cu * (z.getD k Frac.zero).den) * pow2Int B_a ≤ (-(z.getD k Frac.zero).num * pow2Int B_work) * pow2Int B_a := by
        have e1 : (-cu * (z.getD k Frac.zero).den) * pow2Int B_a = -cu * pow2Int B_a * (z.getD k Frac.zero).den := by ac_rfl
        have e2 : (-(z.getD k Frac.zero).num * pow2Int B_work) * pow2Int B_a = -pow2Int B_a * (z.getD k Frac.zero).num * pow2Int B_work := by
          simp [Int.neg_mul]; ac_rfl
        rw [e1, e2]; exact h2
      have hle0 := Int.le_of_mul_le_mul_right hstep hDa
      have hn1 : -cu * (z.getD k Frac.zero).den = -(cu * (z.getD k Frac.zero).den) := by simp [Int.neg_mul]
      have hn2 : -(z.getD k Frac.zero).num * pow2Int B_work = -((z.getD k Frac.zero).num * pow2Int B_work) := by simp [Int.neg_mul]
      omega

def checkNeuronList (D_w D_a D_lam : Int) (shiftW : Nat) (xLo xHi : List Int)
    (prefixAndCur : List LayerSpec) (prevLBs prevUBs kaps : List (List Int))
    (k m : Nat) : List Int → List Int → List Int → List Int → Bool
  | [], [], [], [] => true
  | il :: ils, iu :: ius, cl :: cls, cu :: cus =>
      neuronPairOk D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps k m il iu cl cu &&
      checkNeuronList D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps (k + 1) m ils ius cls cus
  | _, _, _, _ => false

theorem checkNeuronList_getD {D_w D_a D_lam : Int} {shiftW : Nat} {xLo xHi : List Int}
    {prefixAndCur : List LayerSpec} {prevLBs prevUBs kaps : List (List Int)}
    {k m : Nat} {ils ius cls cus : List Int}
    (hok : checkNeuronList D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps k m ils ius cls cus = true) :
    ils.length = ius.length ∧ ius.length = cls.length ∧ cls.length = cus.length ∧
    ∀ (t : Nat), t < ils.length →
      neuronPairOk D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps (k + t) m
        (ils.getD t 0) (ius.getD t 0) (cls.getD t 0) (cus.getD t 0) = true := by
  induction ils generalizing k ius cls cus with
  | nil =>
    cases ius with | cons _ _ => simp [checkNeuronList] at hok | nil =>
    cases cls with | cons _ _ => simp [checkNeuronList] at hok | nil =>
    cases cus with | cons _ _ => simp [checkNeuronList] at hok | nil =>
      refine ⟨rfl, rfl, rfl, fun t ht => by cases ht⟩
  | cons il ils ih =>
    cases ius with | nil => simp [checkNeuronList] at hok | cons iu ius =>
    cases cls with | nil => simp [checkNeuronList] at hok | cons cl cls =>
    cases cus with | nil => simp [checkNeuronList] at hok | cons cu cus =>
      simp only [checkNeuronList, Bool.and_eq_true] at hok
      have hrec := ih hok.2
      refine ⟨congrArg Nat.succ hrec.1, congrArg Nat.succ hrec.2.1, congrArg Nat.succ hrec.2.2.1, ?_⟩
      intro t ht
      cases t with
      | zero => simpa [List.getD] using hok.1
      | succ t' =>
        have hadd : k + (t' + 1) = (k + 1) + t' := by omega
        rw [hadd]
        exact hrec.2.2.2 t' (Nat.lt_of_succ_lt_succ ht)

def checkAllPreactAux (wBits B_work B_a B_lam : Nat) (xLo xHi : List Int) :
    List LayerSpec → List (List Int) → List (List Int) →
    List LayerSpec → List (List Int) → List (List Int) →
    List Int → List Int → Bool
  | [], [], [], _, _, _, _, _ => true
  | [_last], [], [], _, _, _, _, _ => true
  | lay :: lay2 :: restL, cl :: cls, cu :: cus, pref, prevLBs, prevUBs, curLo, curHi =>
      let D_w := pow2Int wBits
      let shiftW := B_work - wBits
      let (ibpL, ibpU, okIbp) := ibpLayerCheck lay.weights lay.biases D_w shiftW curLo curHi
      let okCur :=
        match pref with
        | [] => listsLeBool cl ibpL && listsLeBool ibpU cu
        | _ :: _ =>
            let D_a := pow2Int B_a
            let D_lam := pow2Int B_lam
            let kaps := heurKaps D_lam prevLBs prevUBs
            (ibpL.length == cl.length) && (ibpU.length == cl.length) && (cu.length == cl.length) &&
            checkNeuronList D_w D_a D_lam shiftW xLo xHi (pref ++ [lay]) prevLBs prevUBs kaps 0 cl.length ibpL ibpU cl cu
      okIbp && okCur &&
      checkAllPreactAux wBits B_work B_a B_lam xLo xHi (lay2 :: restL) cls cus (pref ++ [lay]) (prevLBs ++ [cl]) (prevUBs ++ [cu])
        (reluIntList cl) (reluIntList cu)
  | _, _, _, _, _, _, _, _ => false

theorem checkAllPreactAux_sound
    {wBits B_work B_a B_lam : Nat} (hShift : wBits ≤ B_work)
    {xLo xHi : List Int} {x : List Frac}
    (hxBox : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (remL : List LayerSpec) (hRemNe : remL ≠ []) (remLB remUB : List (List Int))
    (pref : List LayerSpec) (prevLBs prevUBs : List (List Int))
    (curLo curHi : List Int)
    (hHCur : match pref with
      | [] => inBoxList x curLo curHi (pow2Int B_work) (pow2Int_pos B_work)
      | _ :: _ => inBoxList ((evalLayersQ pref (pow2Int wBits) (pow2Int_pos wBits) x).map Frac.relu)
                    curLo curHi (pow2Int B_work) (pow2Int_pos B_work))
    (hPrev : match pref with
      | [] => prevLBs = [] ∧ prevUBs = []
      | _ :: _ => match remL with
        | [] => True
        | nextLay :: _ => hiddenPreactInBoxes (pref ++ [nextLay]) prevLBs prevUBs wBits B_work x)
    (hok : checkAllPreactAux wBits B_work B_a B_lam xLo xHi remL remLB remUB pref prevLBs prevUBs curLo curHi = true) :
    hiddenPreactInBoxes (pref ++ remL) (prevLBs ++ remLB) (prevUBs ++ remUB) wBits B_work x := by
  have hB : wBits + (B_work - wBits) = B_work := Nat.add_sub_cancel' hShift
  induction remL generalizing remLB remUB pref prevLBs prevUBs curLo curHi with
  | nil => contradiction
  | cons lay restL ih =>
    cases restL with
    | nil =>
      cases remLB with
      | cons _ _ => cases remUB <;> simp [checkAllPreactAux] at hok
      | nil =>
      cases remUB with
      | cons _ _ => simp [checkAllPreactAux] at hok
      | nil =>
      cases pref with
      | nil => simp [hPrev.1, hPrev.2, hiddenPreactInBoxes]
      | cons _ _ =>
        simp only [List.append_nil]
        exact hPrev
    | cons layNext restNext =>
      cases remLB with | nil => simp [checkAllPreactAux] at hok | cons cl cls =>
      cases remUB with | nil => simp [checkAllPreactAux] at hok | cons cu cus =>
        simp only [checkAllPreactAux, Bool.and_eq_true] at hok
        rcases hok with ⟨⟨hokIbp, hokCur⟩, hokRest⟩
        have hzBox : inBoxList (evalLayersQ (pref ++ [lay]) (pow2Int wBits) (pow2Int_pos wBits) x)
            cl cu (pow2Int B_work) (pow2Int_pos B_work) := by
          cases pref with
          | nil =>
            simp only at hHCur
            have hIbpBox := ibpLayerCheck_sound (by simpa [hB] using hHCur) hokIbp
            simp only [Bool.and_eq_true] at hokCur
            have hWk := inBoxList_weaken_bool hIbpBox hokCur.1 hokCur.2
            simpa [hB, evalLayersQ] using hWk
          | cons p ps =>
            simp only at hHCur
            have hIbpBox := ibpLayerCheck_sound (by simpa [hB] using hHCur) hokIbp
            have hIbpBox' : inBoxList (evalLayersQ ((p :: ps) ++ [lay]) (pow2Int wBits) (pow2Int_pos wBits) x)
                (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1
                (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).2.1
                (pow2Int B_work) (pow2Int_pos B_work) := by
              rw [evalLayersQ_append_single (p :: ps) lay (by intro h; cases h)]
              simpa [hB] using hIbpBox
            simp only [Bool.and_eq_true, beq_iff_eq] at hokCur
            rcases hokCur with ⟨⟨⟨h1, h2⟩, h3⟩, hNeur⟩
            have hG := checkNeuronList_getD hNeur
            let z := evalLayersQ ((p :: ps) ++ [lay]) (pow2Int wBits) (pow2Int_pos wBits) x
            have hzIbpL : z.length = (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1.length :=
              inBoxList_length_lo hIbpBox'
            have hzLenCL : z.length = cl.length := hzIbpL.trans h1
            have hzLenCU : z.length = cu.length := hzLenCL.trans h3.symm
            refine inBoxList_of_getD (pow2Int_pos B_work) hzLenCL hzLenCU ?_
            intro k hk
            have hkI : k < (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1.length :=
              hzIbpL ▸ hk
            have hpair := hG.2.2.2 k hkI
            simp only [Nat.zero_add] at hpair
            have hloIbp := inBoxList_lo_getD hIbpBox' k hk
            have hhiIbp := inBoxList_hi_getD hIbpBox' k hk
            exact neuronPairOk_sound hShift hxBox hPrev hk hzLenCL rfl ⟨hloIbp, hhiIbp⟩ hpair
        have hReluCur := relu_inBoxList hzBox
        have hPrevNext : hiddenPreactInBoxes ((pref ++ [lay]) ++ [layNext]) (prevLBs ++ [cl]) (prevUBs ++ [cu]) wBits B_work x := by
          cases pref with
          | nil =>
            rcases hPrev with ⟨hpL, hpU⟩
            subst hpL; subst hpU
            simpa [hiddenPreactInBoxes, evalLayersQ] using hzBox
          | cons p ps =>
            exact hiddenPreactInBoxes_snoc_direct (by intro h; cases h) hPrev hzBox
        have hReluCur' : match pref ++ [lay] with
            | [] => inBoxList x (reluIntList cl) (reluIntList cu) (pow2Int B_work) (pow2Int_pos B_work)
            | _ :: _ => inBoxList ((evalLayersQ (pref ++ [lay]) (pow2Int wBits) (pow2Int_pos wBits) x).map Frac.relu)
                          (reluIntList cl) (reluIntList cu) (pow2Int B_work) (pow2Int_pos B_work) := by
          cases pref <;> exact hReluCur
        have hIH := ih (by intro h; cases h) (remLB := cls) (remUB := cus) (pref := pref ++ [lay])
          (prevLBs := prevLBs ++ [cl]) (prevUBs := prevUBs ++ [cu])
          (curLo := reluIntList cl) (curHi := reluIntList cu) hReluCur' (by cases pref <;> exact hPrevNext) hokRest
        simpa [List.append_assoc, List.cons_append] using hIH

structure LinearLBCert where
  B_work  : Nat
  B_a     : Nat
  B_lam   : Nat
  lBounds : List (List Int)
  uBounds : List (List Int)
  kappas  : List (List Int)
  A_lo    : List Int
  d_lo    : Int
  lb_int  : Int

def checkLinearLBCert (m : DyadicMLP) (xLo xHi targetC : List Int) (cert : LinearLBCert) : Bool :=
  let notEmpty := !(m.layers.isEmpty)
  let okShift := m.wBits ≤ cert.B_work
  let okPre := checkAllPreactAux m.wBits cert.B_work cert.B_a cert.B_lam xLo xHi
                 m.layers cert.lBounds cert.uBounds [] [] [] xLo xHi
  let D_w := pow2Int m.wBits
  let D_a := pow2Int cert.B_a
  let D_lam := pow2Int cert.B_lam
  let targetA := targetC.map (· * D_a)
  let (A0, d0, okBw) := backwardOnFwd D_w D_lam (cert.B_work - m.wBits) xLo
                          m.layers cert.lBounds cert.uBounds cert.kappas targetA
  let lbCheck := evalLinearMinOnBox A0 d0 xLo xHi
  notEmpty && okShift && okPre && okBw && (A0 == cert.A_lo) && (d0 == cert.d_lo) &&
    (cert.A_lo.length == xLo.length) && (cert.lb_int ≤ lbCheck)

/--
  **Main Affine Soundness Theorem (`theorem_linear_lb_sound`)**
  Whenever `checkLinearLBCert m xLo xHi targetC cert = true`, for EVERY exact rational input
  `x` in `[xLo / 2^B_work, xHi / 2^B_work]`, the certified integer linear form `(A_lo, d_lo)`
  and scalar `lb_int` soundly lower bound `(targetC * 2^B_a)^T (evalMLPQ m x)`:
    1. `lb_int / 2^B_work ≤ A_lo · x + d_lo / 2^B_work ≤ (targetC * 2^B_a) · evalMLPQ m x`.
-/
theorem theorem_linear_lb_sound
    (m : DyadicMLP) (xLo xHi targetC : List Int) (cert : LinearLBCert)
    (hok : checkLinearLBCert m xLo xHi targetC cert = true)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int cert.B_work) (pow2Int_pos cert.B_work)) :
    Frac.ofDyadic cert.lb_int (pow2Int cert.B_work) (pow2Int_pos cert.B_work) ≤
      dotIntFrac cert.A_lo x + Frac.ofDyadic cert.d_lo (pow2Int cert.B_work) (pow2Int_pos cert.B_work) ∧
    dotIntFrac cert.A_lo x + Frac.ofDyadic cert.d_lo (pow2Int cert.B_work) (pow2Int_pos cert.B_work) ≤
      Frac.ofInt (pow2Int cert.B_a) * dotIntFrac targetC (evalMLPQ m x) := by
  simp only [checkLinearLBCert, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨hne, hShift⟩, hPre⟩, hBw⟩, hAeq⟩, hdeq⟩, hALen0⟩, hlb⟩
  have hmNe : m.layers ≠ [] := by
    intro hEmpty; simp [hEmpty] at hne
  have hPreOk := checkAllPreactAux_sound hShift hx m.layers hmNe cert.lBounds cert.uBounds [] [] [] xLo xHi hx ⟨rfl, rfl⟩ hPre
  have hPreMain : hiddenPreactInBoxes m.layers cert.lBounds cert.uBounds m.wBits cert.B_work x := by
    simpa using hPreOk
  have hxLen := inBoxList_length_lo hx
  have hxLo := inBoxList_lo_getD hx
  have hBwSound := backwardOnFwd_sound hShift hxLen hxLo hPreMain hBw
  have hALen : cert.A_lo.length = x.length := hALen0.trans hxLen.symm
  have hMin := evalLinearMinOnBox_sound (dInt := cert.d_lo) (pow2Int_pos cert.B_work) hx hALen
  rw [hAeq, hdeq] at hBwSound hlb
  have hLbLe : Frac.ofDyadic cert.lb_int (pow2Int cert.B_work) (pow2Int_pos cert.B_work) ≤
      Frac.ofDyadic (evalLinearMinOnBox cert.A_lo cert.d_lo xLo xHi) (pow2Int cert.B_work) (pow2Int_pos cert.B_work) := by
    simp only [Frac.le_def, Frac.ofDyadic]
    exact Int.mul_le_mul_of_nonneg_right hlb (Int.le_of_lt (pow2Int_pos cert.B_work))
  have hDotScale := dotIntFrac_scale_eqv (pow2Int cert.B_a) targetC (evalMLPQ m x)
  exact ⟨Frac.le_trans hLbLe hMin, Frac.eqv_le_congr_right hDotScale hBwSound⟩

def checkBoxCert (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int) (cert : LinearLBCert) : Bool :=
  checkLinearLBCert m xLo xHi targetC cert && (0 < cert.lb_int + rhsFloor)

/--
  **Main Safety Certificate Theorem (`theorem_box_cert_sound`)**
  Whenever `checkBoxCert m xLo xHi targetC rhsFloor cert = true`, for EVERY exact rational input `x`
  inside the box `[xLo / 2^B_work, xHi / 2^B_work]`:
    `0 < targetC · evalMLPQ m x + rhsFloor / 2^(B_a + B_work)`.
  (Setting `rhsFloor = 0` directly certifies `0 < targetC · evalMLPQ m x`!)
-/
theorem theorem_box_cert_sound
    (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int) (cert : LinearLBCert)
    (hok : checkBoxCert m xLo xHi targetC rhsFloor cert = true)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int cert.B_work) (pow2Int_pos cert.B_work)) :
    Frac.zero < dotIntFrac targetC (evalMLPQ m x) +
      Frac.ofDyadic rhsFloor (pow2Int (cert.B_a + cert.B_work)) (pow2Int_pos _) := by
  simp only [checkBoxCert, Bool.and_eq_true, decide_eq_true_eq] at hok
  have hLin := theorem_linear_lb_sound m xLo xHi targetC cert hok.1 x hx
  have hComb := Frac.le_trans hLin.1 hLin.2
  -- Divide out D_a > 0 after adding rhsFloor / D_total:
  let D_a := pow2Int cert.B_a
  let D_b := pow2Int cert.B_work
  let D_tot := pow2Int (cert.B_a + cert.B_work)
  have hDa := pow2Int_pos cert.B_a
  have hDb := pow2Int_pos cert.B_work
  have hDt := pow2Int_pos (cert.B_a + cert.B_work)
  have hMul : D_tot = D_a * D_b := pow2Int_add cert.B_a cert.B_work
  let y := dotIntFrac targetC (evalMLPQ m x)
  have hScaled : Frac.ofDyadic (cert.lb_int + rhsFloor) D_b hDb ≤
      Frac.ofInt D_a * (y + Frac.ofDyadic rhsFloor D_tot hDt) := by
    have hRhs : Frac.eqv (Frac.ofInt D_a * Frac.ofDyadic rhsFloor D_tot hDt) (Frac.ofDyadic rhsFloor D_b hDb) := by
      simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul]
      rw [hMul]; ac_rfl
    have hAdd := Frac.add_le_add hComb (Frac.le_of_eqv (Frac.eqv_symm hRhs))
    have heqL := Frac.dyadic_add_same_eqv cert.lb_int rhsFloor D_b hDb
    have heqR := Frac.mul_add_eqv (Frac.ofInt D_a) y (Frac.ofDyadic rhsFloor D_tot hDt)
    exact Frac.eqv_le_congr_right (Frac.eqv_symm heqR) (Frac.eqv_le_congr_left heqL hAdd)
  have hPosL : Frac.zero < Frac.ofDyadic (cert.lb_int + rhsFloor) D_b hDb := by
    simp only [Frac.lt_def, Frac.zero, Frac.ofInt, Frac.ofDyadic, Int.zero_mul, Int.mul_one]
    exact hok.2
  have hPosR := Frac.lt_of_lt_of_le hPosL hScaled
  simp only [Frac.lt_def, Frac.zero, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.zero_mul, Int.mul_one] at hPosR ⊢
  by_cases hs : 0 < (y + Frac.ofDyadic rhsFloor D_tot hDt).num
  · exact hs
  · have hle0 : (y + Frac.ofDyadic rhsFloor D_tot hDt).num ≤ 0 := by omega
    have hnp : D_a * (y + Frac.ofDyadic rhsFloor D_tot hDt).num ≤ 0 :=
      Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hDa) hle0
    omega

/-! ## Compositional Sharded Progressive-CROWN & ONNX Perturbation Soundness -/

theorem checkNeuronList_append {D_w D_a D_lam : Int} {shiftW : Nat} {xLo xHi : List Int}
    {prefixAndCur : List LayerSpec} {prevLBs prevUBs kaps : List (List Int)}
    {k m : Nat} {ils1 ils2 ius1 ius2 cls1 cls2 cus1 cus2 : List Int}
    (h1 : checkNeuronList D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps k m ils1 ius1 cls1 cus1 = true)
    (h2 : checkNeuronList D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps (k + ils1.length) m ils2 ius2 cls2 cus2 = true) :
    checkNeuronList D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps k m
      (ils1 ++ ils2) (ius1 ++ ius2) (cls1 ++ cls2) (cus1 ++ cus2) = true := by
  induction ils1 generalizing k ius1 cls1 cus1 with
  | nil =>
    cases ius1 with | cons _ _ => simp [checkNeuronList] at h1 | nil =>
    cases cls1 with | cons _ _ => simp [checkNeuronList] at h1 | nil =>
    cases cus1 with | cons _ _ => simp [checkNeuronList] at h1 | nil =>
      simpa using h2
  | cons il ils1' ih =>
    cases ius1 with | nil => simp [checkNeuronList] at h1 | cons iu ius1' =>
    cases cls1 with | nil => simp [checkNeuronList] at h1 | cons cl cls1' =>
    cases cus1 with | nil => simp [checkNeuronList] at h1 | cons cu cus1' =>
      simp only [checkNeuronList, List.cons_append, Bool.and_eq_true] at h1 ⊢
      have h2' : checkNeuronList D_w D_a D_lam shiftW xLo xHi prefixAndCur prevLBs prevUBs kaps
          ((k + 1) + ils1'.length) m ils2 ius2 cls2 cus2 = true := by
        have hk : (k + 1) + ils1'.length = k + (il :: ils1').length := by
          simp [List.length_cons]; omega
        rw [hk]; exact h2
      exact ⟨h1.1, ih h1.2 h2'⟩

theorem checkAllPreactAux_step_first {wBits B_work B_a B_lam : Nat} {xLo xHi : List Int}
    {lay lay2 : LayerSpec} {restL : List LayerSpec} {cl cu : List Int} {cls cus : List (List Int)}
    {curLo curHi : List Int}
    {ibpL ibpU : List Int}
    (hIbp : ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi = (ibpL, ibpU, true))
    (hLo : listsLeBool cl ibpL = true) (hHi : listsLeBool ibpU cu = true)
    (hRest : checkAllPreactAux wBits B_work B_a B_lam xLo xHi (lay2 :: restL) cls cus
               [lay] [cl] [cu] (reluIntList cl) (reluIntList cu) = true) :
    checkAllPreactAux wBits B_work B_a B_lam xLo xHi (lay :: lay2 :: restL) (cl :: cls) (cu :: cus)
      [] [] [] curLo curHi = true := by
  simp only [checkAllPreactAux, hIbp, hLo, hHi, Bool.and_true, List.nil_append]
  exact hRest

theorem checkAllPreactAux_step_mid {wBits B_work B_a B_lam : Nat} {xLo xHi : List Int}
    {lay lay2 : LayerSpec} {restL : List LayerSpec} {cl cu : List Int} {cls cus : List (List Int)}
    {p : LayerSpec} {ps : List LayerSpec} {prevLBs prevUBs : List (List Int)} {curLo curHi : List Int}
    {ibpL ibpU : List Int}
    (hIbp : ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi = (ibpL, ibpU, true))
    (hLen : ((ibpL.length == cl.length) && (ibpU.length == cl.length) && (cu.length == cl.length)) = true)
    (hNeur : checkNeuronList (pow2Int wBits) (pow2Int B_a) (pow2Int B_lam) (B_work - wBits) xLo xHi
               ((p :: ps) ++ [lay]) prevLBs prevUBs (heurKaps (pow2Int B_lam) prevLBs prevUBs)
               0 cl.length ibpL ibpU cl cu = true)
    (hRest : checkAllPreactAux wBits B_work B_a B_lam xLo xHi (lay2 :: restL) cls cus
               ((p :: ps) ++ [lay]) (prevLBs ++ [cl]) (prevUBs ++ [cu])
               (reluIntList cl) (reluIntList cu) = true) :
    checkAllPreactAux wBits B_work B_a B_lam xLo xHi (lay :: lay2 :: restL) (cl :: cls) (cu :: cus)
      (p :: ps) prevLBs prevUBs curLo curHi = true := by
  simp only [checkAllPreactAux, hIbp]
  simp only [Bool.and_eq_true] at hLen ⊢
  exact ⟨⟨by trivial, ⟨hLen, hNeur⟩⟩, hRest⟩

theorem checkLinearLBCert_of_parts {m : DyadicMLP} {xLo xHi targetC : List Int} {cert : LinearLBCert}
    (hPre : checkAllPreactAux m.wBits cert.B_work cert.B_a cert.B_lam xLo xHi
              m.layers cert.lBounds cert.uBounds [] [] [] xLo xHi = true)
    (hTail :
      let D_w := pow2Int m.wBits
      let D_a := pow2Int cert.B_a
      let D_lam := pow2Int cert.B_lam
      let targetA := targetC.map (· * D_a)
      let (A0, d0, okBw) := backwardOnFwd D_w D_lam (cert.B_work - m.wBits) xLo
                              m.layers cert.lBounds cert.uBounds cert.kappas targetA
      let lbCheck := evalLinearMinOnBox A0 d0 xLo xHi
      (!(m.layers.isEmpty) && (m.wBits ≤ cert.B_work) && okBw && (A0 == cert.A_lo) && (d0 == cert.d_lo) &&
        (cert.A_lo.length == xLo.length) && (cert.lb_int ≤ lbCheck)) = true) :
    checkLinearLBCert m xLo xHi targetC cert = true := by
  unfold checkLinearLBCert
  dsimp only at hTail ⊢
  simp only [Bool.and_eq_true] at hTail ⊢
  rcases hTail with ⟨⟨⟨⟨⟨⟨hne, hSh⟩, hBw⟩, hAeq⟩, hdeq⟩, hLen⟩, hLb⟩
  exact ⟨⟨⟨⟨⟨⟨⟨hne, hSh⟩, hPre⟩, hBw⟩, hAeq⟩, hdeq⟩, hLen⟩, hLb⟩

/--
  **Quantized-to-Original ONNX Perturbation Soundness (`theorem_perturbed_mlp_sound`)**
  Whenever `checkBoxCert m xLo xHi targetC (rhsFloor - epsOnnx) cert = true` on the quantized
  network `m`, and `fOrig` deviates from `evalMLPQ m` in direction `targetC` by at most
  `epsOnnx / 2^(B_a + B_work)`, the strict margin inequality holds on the unquantized `fOrig`.
-/
theorem theorem_perturbed_mlp_sound
    (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor epsOnnx : Int) (cert : LinearLBCert)
    (hok : checkBoxCert m xLo xHi targetC (rhsFloor - epsOnnx) cert = true)
    (fOrig : List Frac → List Frac)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int cert.B_work) (pow2Int_pos cert.B_work))
    (hPert : -Frac.ofDyadic epsOnnx (pow2Int (cert.B_a + cert.B_work)) (pow2Int_pos _) ≤
             dotIntFrac targetC (fOrig x) - dotIntFrac targetC (evalMLPQ m x)) :
    Frac.zero < dotIntFrac targetC (fOrig x) +
      Frac.ofDyadic rhsFloor (pow2Int (cert.B_a + cert.B_work)) (pow2Int_pos _) := by
  let D_tot := pow2Int (cert.B_a + cert.B_work)
  have hDt := pow2Int_pos (cert.B_a + cert.B_work)
  have hQ := theorem_box_cert_sound m xLo xHi targetC (rhsFloor - epsOnnx) cert hok x hx
  have hZeroLtAddLe : ∀ {a b : Frac}, Frac.zero < a → Frac.zero ≤ b → Frac.zero < a + b := by
    intro a b ha hb
    simp only [Frac.lt_def, Frac.le_def, Frac.zero, Frac.ofInt, Frac.add_num, Frac.add_den,
               Int.zero_mul, Int.mul_one] at ha hb ⊢
    have h1 : 0 < a.num * b.den := Int.mul_pos ha b.den_pos
    have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg hb (Int.le_of_lt a.den_pos)
    omega
  let yq := dotIntFrac targetC (evalMLPQ m x)
  let yo := dotIntFrac targetC (fOrig x)
  let E := Frac.ofDyadic epsOnnx D_tot hDt
  have hNonnegPert : Frac.zero ≤ E + (yo - yq) := by
    have hZ := Frac.add_le_add (Frac.le_refl E) hPert
    exact Frac.eqv_le_congr_left (Frac.add_neg_cancel_eqv E) hZ
  have hPosSum := hZeroLtAddLe hQ hNonnegPert
  have hRearr : Frac.eqv
      ((yq + Frac.ofDyadic (rhsFloor - epsOnnx) D_tot hDt) + (E + (yo - yq)))
      (yo + Frac.ofDyadic rhsFloor D_tot hDt) := by
    have hRdiff : Frac.eqv (Frac.ofDyadic (rhsFloor - epsOnnx) D_tot hDt + E) (Frac.ofDyadic rhsFloor D_tot hDt) := by
      simp only [Frac.eqv, E, Frac.ofDyadic, Frac.add_num, Frac.add_den]
      have h1 : (rhsFloor - epsOnnx) * D_tot + epsOnnx * D_tot = rhsFloor * D_tot := by
        rw [Int.sub_mul]; omega
      rw [h1]; ac_rfl
    have hSub : Frac.eqv (yq + (yo - yq)) yo := by
      have s1 := Frac.add_comm_eqv yq (yo - yq)
      exact Frac.eqv_trans s1 (Frac.sub_add_cancel_eqv yo yq)
    have hFinalSwap : Frac.eqv
        ((yq + Frac.ofDyadic (rhsFloor - epsOnnx) D_tot hDt) + (E + (yo - yq)))
        ((yq + (yo - yq)) + (Frac.ofDyadic (rhsFloor - epsOnnx) D_tot hDt + E)) := by
      have c0 := Frac.add_eqv_congr (Frac.eqv_refl (yq + Frac.ofDyadic (rhsFloor - epsOnnx) D_tot hDt))
        (Frac.add_comm_eqv E (yo - yq))
      exact Frac.eqv_trans c0 (Frac.add_swap_mid_eqv yq (Frac.ofDyadic (rhsFloor - epsOnnx) D_tot hDt) (yo - yq) E)
    exact Frac.eqv_trans hFinalSwap (Frac.add_eqv_congr hSub hRdiff)
  simp only [Frac.lt_def, Frac.zero, Frac.ofInt, Int.zero_mul, Int.mul_one] at hPosSum ⊢
  simp only [Frac.eqv] at hRearr
  let L := (yq + Frac.ofDyadic (rhsFloor - epsOnnx) D_tot hDt) + (E + (yo - yq))
  let R := yo + Frac.ofDyadic rhsFloor D_tot hDt
  change 0 < L.num at hPosSum
  change L.num * R.den = R.num * L.den at hRearr
  change 0 < R.num
  have hProdPos : 0 < R.num * L.den := by
    rw [← hRearr]
    exact Int.mul_pos hPosSum R.den_pos
  by_cases hr : 0 < R.num
  · exact hr
  · have hnp : R.num * L.den ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (Int.le_of_lt L.den_pos)
    omega

def replaceAtInt : List Int → Nat → Int → List Int
  | [], _, _ => []
  | _ :: xs, 0, v => v :: xs
  | x :: xs, k + 1, v => x :: replaceAtInt xs k v

/-- Splitting a single input box coordinate `dim` at dyadic coordinate `mid` partitions `inBoxList`. -/
theorem inBoxList_split_dim {x : List Frac} {lo hi : List Int} {D_b : Int} {hDb : 0 < D_b}
    (dim : Nat) (mid : Int) (hx : inBoxList x lo hi D_b hDb) :
    inBoxList x lo (replaceAtInt hi dim mid) D_b hDb ∨
    inBoxList x (replaceAtInt lo dim mid) hi D_b hDb := by
  induction x generalizing lo hi dim with
  | nil =>
    cases lo <;> cases hi <;> cases dim <;> simp [inBoxList, replaceAtInt] at hx ⊢
  | cons x0 xs ih =>
    cases lo with
    | nil => cases hi <;> simp [inBoxList] at hx
    | cons l0 ls =>
      cases hi with
      | nil => simp [inBoxList] at hx
      | cons u0 us =>
        simp only [inBoxList] at hx
        cases dim with
        | zero =>
          simp only [replaceAtInt, inBoxList]
          by_cases hle : x0 ≤ Frac.ofDyadic mid D_b hDb
          · exact Or.inl ⟨⟨hx.1.1, hle⟩, hx.2⟩
          · have hge : Frac.ofDyadic mid D_b hDb ≤ x0 := by
              simp only [Frac.le_def, Frac.ofDyadic] at hle ⊢
              omega
            exact Or.inr ⟨⟨hge, hx.1.2⟩, hx.2⟩
        | succ d' =>
          simp only [replaceAtInt, inBoxList]
          rcases ih d' hx.2 with hL | hR
          · exact Or.inl ⟨hx.1, hL⟩
          · exact Or.inr ⟨hx.1, hR⟩

/--
  **Two-Child Input-Split ONNX Perturbation Soundness (`theorem_input_split_perturbed_sound`)**
  Combines left and right child `LinearLBCert` certificates across an input coordinate split
  `(dim, mid)` under shared global `rhsFloor`, `epsOnnx`, and `hPert`.
-/
theorem theorem_input_split_perturbed_sound
    (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor epsOnnx : Int)
    (dim : Nat) (mid : Int)
    (certL certR : LinearLBCert)
    (hBw : certR.B_work = certL.B_work) (hBa : certR.B_a = certL.B_a)
    (hokL : checkBoxCert m xLo (replaceAtInt xHi dim mid) targetC (rhsFloor - epsOnnx) certL = true)
    (hokR : checkBoxCert m (replaceAtInt xLo dim mid) xHi targetC (rhsFloor - epsOnnx) certR = true)
    (fOrig : List Frac → List Frac)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int certL.B_work) (pow2Int_pos certL.B_work))
    (hPert : -Frac.ofDyadic epsOnnx (pow2Int (certL.B_a + certL.B_work)) (pow2Int_pos _) ≤
             dotIntFrac targetC (fOrig x) - dotIntFrac targetC (evalMLPQ m x)) :
    Frac.zero < dotIntFrac targetC (fOrig x) +
      Frac.ofDyadic rhsFloor (pow2Int (certL.B_a + certL.B_work)) (pow2Int_pos _) := by
  rcases inBoxList_split_dim dim mid hx with hxL | hxR
  · exact theorem_perturbed_mlp_sound m xLo (replaceAtInt xHi dim mid) targetC rhsFloor epsOnnx certL
      hokL fOrig x hxL hPert
  · have hxR' : inBoxList x (replaceAtInt xLo dim mid) xHi (pow2Int certR.B_work) (pow2Int_pos certR.B_work) := by
      simpa [hBw] using hxR
    have hPert' : -Frac.ofDyadic epsOnnx (pow2Int (certR.B_a + certR.B_work)) (pow2Int_pos _) ≤
                  dotIntFrac targetC (fOrig x) - dotIntFrac targetC (evalMLPQ m x) := by
      simpa [hBa, hBw] using hPert
    have hRes := theorem_perturbed_mlp_sound m (replaceAtInt xLo dim mid) xHi targetC rhsFloor epsOnnx certR
      hokR fOrig x hxR' hPert'
    simpa [hBa, hBw] using hRes

/-! ## Split-Aware Beta-CROWN, Infeasible Splits, and BaB Tree Soundness -/

def inSplitLayer : List Frac → List Int → Prop
  | [], [] => True
  | z0 :: zs, s0 :: ss =>
      (if s0 = 1 then Frac.zero ≤ z0 else if s0 = 0 then z0 ≤ Frac.zero else True) ∧
      inSplitLayer zs ss
  | _, _ => False

def inSplitRegion : List LayerSpec → List (List Int) → Nat → List Frac → Prop
  | [], [], _, _ => True
  | [_last], [], _, _ => True
  | lay :: lay2 :: restL, sp0 :: sps, wBits, h =>
      let z := evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h
      inSplitLayer z sp0 ∧ inSplitRegion (lay2 :: restL) sps wBits (z.map Frac.relu)
  | _, _, _, _ => False

def preactAt : List LayerSpec → Nat → Nat → List Frac → List Frac
  | lay :: _ :: _, wBits, 0, h =>
      evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h
  | lay :: lay2 :: restL, wBits, k + 1, h =>
      let z := evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h
      preactAt (lay2 :: restL) wBits k (z.map Frac.relu)
  | _, _, _, _ => []

def setSplitAt : List (List Int) → Nat → Nat → Int → List (List Int)
  | [], _, _, _ => []
  | row :: rows, 0, nIdx, v => replaceAtInt row nIdx v :: rows
  | row :: rows, lIdx + 1, nIdx, v => row :: setSplitAt rows lIdx nIdx v

def initSplits : List LayerSpec → List (List Int)
  | [] => []
  | [_] => []
  | lay :: lay2 :: restL => lay.biases.map (fun _ => (-1 : Int)) :: initSplits (lay2 :: restL)

theorem inSplitLayer_init {z : List Frac} {bs : List Int} (hLen : z.length = bs.length) :
    inSplitLayer z (bs.map (fun _ => (-1 : Int))) := by
  induction z generalizing bs with
  | nil => cases bs with | cons _ _ => simp at hLen | nil => trivial
  | cons z0 zs ih =>
    cases bs with | nil => simp at hLen | cons _ bs' =>
      simp only [List.map, inSplitLayer]
      refine ⟨?_, ih (by simp at hLen; exact hLen)⟩
      simp

theorem inSplitRegion_initSplits (layers : List LayerSpec) (wBits : Nat) (x : List Frac)
    (hShape : allTrue (fun lay => lay.weights.length == lay.biases.length) layers = true) :
    inSplitRegion layers (initSplits layers) wBits x := by
  induction layers generalizing x with
  | nil => trivial
  | cons lay restL ih =>
    cases restL with
    | nil => trivial
    | cons lay2 rest2 =>
      simp only [allTrue, Bool.and_eq_true, beq_iff_eq] at hShape
      simp only [initSplits, inSplitRegion]
      let z := evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x
      have hzLen : z.length = lay.biases.length :=
        (evalLinearLayerQ_length hShape.1).trans hShape.1
      have hRestSh : allTrue (fun lay => lay.weights.length == lay.biases.length) (lay2 :: rest2) = true := by
        simp only [allTrue, Bool.and_eq_true, beq_iff_eq]; exact hShape.2
      exact ⟨inSplitLayer_init hzLen, ih (z.map Frac.relu) hRestSh⟩

theorem inSplitLayer_replaceAtInt {z : List Frac} {sp : List Int} {nIdx : Nat} {val : Int}
    (hsp : inSplitLayer z sp)
    (hAt : if val = 1 then Frac.zero ≤ z.getD nIdx Frac.zero
           else if val = 0 then z.getD nIdx Frac.zero ≤ Frac.zero
           else True) :
    inSplitLayer z (replaceAtInt sp nIdx val) := by
  induction z generalizing sp nIdx with
  | nil =>
    cases sp with
    | nil => simp [replaceAtInt, inSplitLayer]
    | cons _ _ => simp [inSplitLayer] at hsp
  | cons z0 zs ih =>
    cases sp with
    | nil => simp [inSplitLayer] at hsp
    | cons s0 ss =>
      simp only [inSplitLayer] at hsp
      cases nIdx with
      | zero =>
        simp only [replaceAtInt, inSplitLayer]
        simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at hAt
        exact ⟨hAt, hsp.2⟩
      | succ n' =>
        simp only [replaceAtInt, inSplitLayer]
        refine ⟨hsp.1, ih hsp.2 ?_⟩
        simpa [List.getD] using hAt

theorem inSplitRegion_setSplitAt {layers : List LayerSpec} {splits : List (List Int)}
    {wBits lIdx nIdx : Nat} {val : Int} {x : List Frac}
    (hsp : inSplitRegion layers splits wBits x)
    (hAt : if val = 1 then Frac.zero ≤ (preactAt layers wBits lIdx x).getD nIdx Frac.zero
           else if val = 0 then (preactAt layers wBits lIdx x).getD nIdx Frac.zero ≤ Frac.zero
           else True) :
    inSplitRegion layers (setSplitAt splits lIdx nIdx val) wBits x := by
  induction layers generalizing splits lIdx x with
  | nil =>
    cases splits with
    | nil => simp [setSplitAt, inSplitRegion]
    | cons _ _ => simp [inSplitRegion] at hsp
  | cons lay restL ih =>
    cases restL with
    | nil =>
      cases splits with
      | nil => simp [setSplitAt, inSplitRegion]
      | cons _ _ => simp [inSplitRegion] at hsp
    | cons lay2 rest2 =>
      cases splits with
      | nil => simp [inSplitRegion] at hsp
      | cons sp0 sps =>
        simp only [inSplitRegion] at hsp
        cases lIdx with
        | zero =>
          simp only [setSplitAt, inSplitRegion]
          simp only [preactAt] at hAt
          exact ⟨inSplitLayer_replaceAtInt hsp.1 hAt, hsp.2⟩
        | succ l' =>
          simp only [setSplitAt, inSplitRegion]
          simp only [preactAt] at hAt
          exact ⟨hsp.1, ih hsp.2 hAt⟩

theorem inSplitLayer_getD {z : List Frac} {sp : List Int} (h : inSplitLayer z sp) :
    ∀ k, k < z.length →
      (sp.getD k (-1) = 1 → Frac.zero ≤ z.getD k Frac.zero) ∧
      (sp.getD k (-1) = 0 → z.getD k Frac.zero ≤ Frac.zero) := by
  induction z generalizing sp with
  | nil => intro k hk; cases hk
  | cons z0 zs ih =>
    cases sp with | nil => simp [inSplitLayer] at h | cons s0 ss =>
      simp only [inSplitLayer] at h
      intro k hk
      cases k with
      | zero =>
        simp only [List.getD, List.getElem?_cons_zero, Option.getD_some]
        constructor <;> intro hs
        · simp [hs] at h; exact h.1
        · simp [hs] at h; exact h.1
      | succ k' =>
        exact ih h.2 k' (Nat.lt_of_succ_lt_succ hk)

def backwardSplitReLUCoord (D_lam ai li ui kap spi bi : Int) : Int × Int × Bool :=
  if spi = 1 then
    (ai - bi, 0, decide (0 ≤ bi))
  else if spi = 0 then
    (bi, 0, decide (0 ≤ bi))
  else
    backwardReLUCoord D_lam ai li ui kap

theorem backwardSplitReLUCoord_sound {D_lam D_b ai li ui kap spi bi : Int}
    (hDlam : 0 < D_lam) (hDb : 0 < D_b)
    {z : Frac} (hlo : Frac.ofDyadic li D_b hDb ≤ z) (hhi : z ≤ Frac.ofDyadic ui D_b hDb)
    (hsp1 : spi = 1 → Frac.zero ≤ z) (hsp0 : spi = 0 → z ≤ Frac.zero)
    (hok : (backwardSplitReLUCoord D_lam ai li ui kap spi bi).2.2 = true) :
    Frac.ofInt (backwardSplitReLUCoord D_lam ai li ui kap spi bi).1 * z +
      Frac.ofDyadic (backwardSplitReLUCoord D_lam ai li ui kap spi bi).2.1 D_b hDb
      ≤ Frac.ofInt ai * z.relu := by
  unfold backwardSplitReLUCoord at hok ⊢
  by_cases h1 : spi = 1
  · simp only [h1, ↓reduceIte, decide_eq_true_eq] at hok ⊢
    have hz : Frac.zero ≤ z := hsp1 h1
    have hzn : 0 ≤ z.num := by
      simp only [Frac.le_def, Frac.zero, Frac.ofInt, Int.zero_mul] at hz
      omega
    have hrel : z.relu = z := by simp [Frac.relu, hzn]
    rw [hrel]
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
               Frac.ofInt, Frac.ofDyadic, Int.one_mul, Int.zero_mul, Int.add_zero]
    have hbn : 0 ≤ bi * z.num := Int.mul_nonneg hok hzn
    have hD : ai * z.num * D_b - bi * z.num * D_b ≤ ai * z.num * D_b := by
      have hDb0 : 0 ≤ bi * z.num * D_b := Int.mul_nonneg hbn (Int.le_of_lt hDb)
      omega
    have hF := Int.mul_le_mul_of_nonneg_right hD (Int.le_of_lt z.den_pos)
    have e2 : ai * z.num * D_b * z.den = ai * z.num * (z.den * D_b) := by ac_rfl
    have e3 : (ai - bi) * z.num * D_b = ai * z.num * D_b - bi * z.num * D_b := by
      rw [Int.sub_mul, Int.sub_mul]
    rw [e3, ← e2]; exact hF
  · simp only [h1, ↓reduceIte] at hok ⊢
    by_cases h0 : spi = 0
    · simp only [h0, ↓reduceIte, decide_eq_true_eq] at hok ⊢
      have hz : z ≤ Frac.zero := hsp0 h0
      have hzn : z.num ≤ 0 := by
        simp only [Frac.le_def, Frac.zero, Frac.ofInt, Int.zero_mul, Int.mul_one] at hz
        exact hz
      have hrel : Frac.eqv (Frac.ofInt ai * z.relu) Frac.zero := by
        by_cases hp : 0 ≤ z.num
        · have hz0 : z.num = 0 := by omega
          have hr : z.relu = z := by simp [Frac.relu, hp]
          rw [hr]; simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num, hz0]
        · have hr : z.relu = Frac.zero := by simp [Frac.relu, hp]
          rw [hr]; simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
      refine Frac.eqv_le_congr_right (Frac.eqv_symm hrel) ?_
      simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
                 Frac.ofInt, Frac.ofDyadic, Frac.zero, Int.one_mul, Int.mul_one, Int.zero_mul, Int.add_zero]
      have hm : 0 ≤ bi * (-z.num) * D_b :=
        Int.mul_nonneg (Int.mul_nonneg hok (by omega)) (Int.le_of_lt hDb)
      rw [Int.mul_neg, Int.neg_mul] at hm
      omega
    · simp only [h0, ↓reduceIte] at hok ⊢
      exact backwardReLUCoord_sound hDlam hDb hlo hhi hok

def backwardSplitReLUStep (D_lam : Int) :
    List Int → List Int → List Int → List Int → List Int → List Int → (List Int × Int × Bool)
  | [], [], [], [], [], [] => ([], 0, true)
  | ai :: as, li :: ls, ui :: us, kap :: kaps, spi :: sps, bi :: bs =>
      let (ap, d0, ok0) := backwardSplitReLUCoord D_lam ai li ui kap spi bi
      let (rA, rD, rOk) := backwardSplitReLUStep D_lam as ls us kaps sps bs
      (ap :: rA, d0 + rD, ok0 && rOk)
  | _, _, _, _, _, _ => ([], 0, false)

theorem backwardSplitReLUStep_sound {D_lam D_b : Int} (hDlam : 0 < D_lam) (hDb : 0 < D_b)
    {A l u kap sp beta : List Int} {z : List Frac}
    (hz : inBoxList z l u D_b hDb) (hsp : inSplitLayer z sp)
    (hok : (backwardSplitReLUStep D_lam A l u kap sp beta).2.2 = true) :
    dotIntFrac (backwardSplitReLUStep D_lam A l u kap sp beta).1 z +
      Frac.ofDyadic (backwardSplitReLUStep D_lam A l u kap sp beta).2.1 D_b hDb
      ≤ dotIntFrac A (z.map Frac.relu) := by
  induction A generalizing l u kap sp beta z with
  | nil =>
    cases l with | cons _ _ => simp [backwardSplitReLUStep] at hok | nil =>
    cases u with | cons _ _ => simp [backwardSplitReLUStep] at hok | nil =>
    cases kap with | cons _ _ => simp [backwardSplitReLUStep] at hok | nil =>
    cases sp with | cons _ _ => simp [backwardSplitReLUStep] at hok | nil =>
    cases beta with | cons _ _ => simp [backwardSplitReLUStep] at hok | nil =>
    cases z with
    | cons _ _ => simp [inBoxList] at hz
    | nil => simp [backwardSplitReLUStep, dotIntFrac, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt, Frac.add_num]
  | cons ai as ih =>
    cases l with | nil => cases u <;> cases kap <;> cases sp <;> cases beta <;> simp [backwardSplitReLUStep] at hok | cons li ls =>
    cases u with | nil => cases kap <;> cases sp <;> cases beta <;> simp [backwardSplitReLUStep] at hok | cons ui us =>
    cases kap with | nil => cases sp <;> cases beta <;> simp [backwardSplitReLUStep] at hok | cons ki ks =>
    cases sp with | nil => cases beta <;> simp [backwardSplitReLUStep] at hok | cons s0 sps =>
    cases beta with | nil => simp [backwardSplitReLUStep] at hok | cons b0 bs =>
    cases z with | nil => simp [inBoxList] at hz | cons z0 zs =>
      simp only [inBoxList] at hz
      simp only [inSplitLayer] at hsp
      simp only [backwardSplitReLUStep, Bool.and_eq_true] at hok ⊢
      rcases hz with ⟨⟨hlo0, hhi0⟩, hzrest⟩
      rcases hsp with ⟨hsp0, hsprest⟩
      rcases hok with ⟨hok0, hokrest⟩
      have hsp1' : s0 = 1 → Frac.zero ≤ z0 := fun hs => by simp [hs] at hsp0; exact hsp0
      have hsp0' : s0 = 0 → z0 ≤ Frac.zero := fun hs => by simp [hs] at hsp0; exact hsp0
      have hc := backwardSplitReLUCoord_sound hDlam hDb hlo0 hhi0 hsp1' hsp0' hok0
      have hr := ih hzrest hsprest hokrest
      have hsum := Frac.add_le_add hc hr
      let rc := backwardSplitReLUCoord D_lam ai li ui ki s0 b0
      let rs := backwardSplitReLUStep D_lam as ls us ks sps bs
      have heqvL : Frac.eqv
          (dotIntFrac (rc.1 :: rs.1) (z0 :: zs) + Frac.ofDyadic (rc.2.1 + rs.2.1) D_b hDb)
          ((Frac.ofInt rc.1 * z0 + Frac.ofDyadic rc.2.1 D_b hDb) +
           (dotIntFrac rs.1 zs + Frac.ofDyadic rs.2.1 D_b hDb)) := by
        simp only [dotIntFrac]
        have hd := Frac.dyadic_add_same_eqv rc.2.1 rs.2.1 D_b hDb
        have hs := Frac.add_eqv_congr (Frac.eqv_refl (Frac.ofInt rc.1 * z0 + dotIntFrac rs.1 zs)) (Frac.eqv_symm hd)
        have h4 : ∀ (p q r s : Frac), Frac.eqv ((p + q) + (r + s)) ((p + r) + (q + s)) := by
          intro p q r s; simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]; ac_rfl
        exact Frac.eqv_trans hs (h4 _ _ _ _)
      exact Frac.eqv_le_congr_left (Frac.eqv_symm heqvL) hsum

def backwardSplitOnFwd (D_w D_lam : Int) (shiftW : Nat) (xLo : List Int) :
    List LayerSpec → List (List Int) → List (List Int) → List (List Int) →
    List (List Int) → List (List Int) → List Int → (List Int × Int × Bool)
  | [], _, _, _, _, _, targetA => (targetA, 0, true)
  | [lay], _, _, _, _, _, targetA =>
      let okDim := (targetA.length == lay.weights.length) && (targetA.length == lay.biases.length) &&
                   allTrue (fun row => row.length == xLo.length) lay.weights
      let biasAcc := dotIntInt targetA lay.biases
      let dBias := biasAcc * pow2Int shiftW
      let S := sumWeightedRows targetA lay.weights
      let (A_in, dRem, okRem) := backwardAffineRound D_w S xLo
      (A_in, dBias + dRem, okDim && okRem)
  | lay :: restL, l0 :: ls, u0 :: us, k0 :: ks, sp0 :: sps, be0 :: bes, targetA =>
      let (A_post, dRest, okRest) := backwardSplitOnFwd D_w D_lam shiftW (reluIntList l0) restL ls us ks sps bes targetA
      let (A_pre, dRelu, okRelu) := backwardSplitReLUStep D_lam A_post l0 u0 k0 sp0 be0
      let okDim := (A_pre.length == lay.weights.length) && (A_pre.length == lay.biases.length) &&
                   allTrue (fun row => row.length == xLo.length) lay.weights
      let biasAcc := dotIntInt A_pre lay.biases
      let dBias := biasAcc * pow2Int shiftW
      let S := sumWeightedRows A_pre lay.weights
      let (A_0, dAff, okAff) := backwardAffineRound D_w S xLo
      (A_0, dRest + dRelu + dBias + dAff, okRest && okRelu && okDim && okAff)
  | _, _, _, _, _, _, targetA => (targetA, 0, false)

theorem backwardSplitOnFwd_sound
    {layers : List LayerSpec} {lBounds uBounds kappas splits betas : List (List Int)}
    {xLo targetA : List Int} {x : List Frac} {wBits B_work B_lam : Nat}
    (hShift : wBits ≤ B_work)
    (hxLen : x.length = xLo.length)
    (hxLo : ∀ (j : Nat), j < x.length →
        Frac.ofDyadic (xLo.getD j 0) (pow2Int B_work) (pow2Int_pos B_work) ≤ x.getD j Frac.zero)
    (hPreact : hiddenPreactInBoxes layers lBounds uBounds wBits B_work x)
    (hSplit : inSplitRegion layers splits wBits x)
    (hok : (backwardSplitOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
              layers lBounds uBounds kappas splits betas targetA).2.2 = true) :
    dotIntFrac (backwardSplitOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
                  layers lBounds uBounds kappas splits betas targetA).1 x +
      Frac.ofDyadic (backwardSplitOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
                      layers lBounds uBounds kappas splits betas targetA).2.1 (pow2Int B_work) (pow2Int_pos B_work)
      ≤ dotIntFrac targetA (evalLayersQ layers (pow2Int wBits) (pow2Int_pos wBits) x) := by
  have hB : wBits + (B_work - wBits) = B_work := Nat.add_sub_cancel' hShift
  induction layers generalizing lBounds uBounds kappas splits betas xLo x with
  | nil =>
    simp only [backwardSplitOnFwd, evalLayersQ]
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Frac.ofDyadic]
    have h0 : 0 * (dotIntFrac targetA x).den = 0 := Int.zero_mul _
    rw [h0]
    simp only [Int.add_zero]
    exact Int.le_of_eq (by ac_rfl)
  | cons lay restL ih =>
    cases restL with
    | nil =>
      simp only [backwardSplitOnFwd, Bool.and_eq_true, beq_iff_eq] at hok ⊢
      rcases hok with ⟨⟨⟨hAW, hAb⟩, hrows⟩, hAffOk⟩
      have hbw := backwardSingleAffine_sound (wBits := wBits) (shiftW := B_work - wBits)
        hxLen (by simpa [hB] using hxLo) ⟨hAW, hAb, hrows⟩ hAffOk
      simpa [hB, evalLayersQ] using hbw
    | cons lay1 rest1 =>
      cases lBounds with | nil => simp [backwardSplitOnFwd] at hok | cons l0 ls =>
      cases uBounds with | nil => simp [backwardSplitOnFwd] at hok | cons u0 us =>
      cases kappas with | nil => simp [backwardSplitOnFwd] at hok | cons k0 ks =>
      cases splits with | nil => simp [backwardSplitOnFwd] at hok | cons sp0 sps =>
      cases betas with | nil => simp [backwardSplitOnFwd] at hok | cons be0 bes =>
        simp only [hiddenPreactInBoxes] at hPreact
        simp only [inSplitRegion] at hSplit
        rcases hPreact with ⟨hzBox, hRestPreact⟩
        rcases hSplit with ⟨hzSp, hRestSp⟩
        simp only [backwardSplitOnFwd, Bool.and_eq_true, beq_iff_eq] at hok ⊢
        rcases hok with ⟨⟨⟨hRestOk, hReluOk⟩, ⟨⟨hAW, hAb⟩, hrows⟩⟩, hAffOk⟩
        have hzReluBox := relu_inBoxList hzBox
        have hReluLen : ((evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x).map Frac.relu).length =
            (reluIntList l0).length := inBoxList_length_lo hzReluBox
        have hReluLo := inBoxList_lo_getD hzReluBox
        have hIH := ih hReluLen hReluLo hRestPreact hRestSp hRestOk
        have hReL := backwardSplitReLUStep_sound (pow2Int_pos B_lam) (pow2Int_pos B_work) hzBox hzSp hReluOk
        have hAf := backwardSingleAffine_sound (wBits := wBits) (shiftW := B_work - wBits)
          hxLen (by simpa [hB] using hxLo) ⟨hAW, hAb, hrows⟩ hAffOk
        simp only [hB] at hAf
        have hDb := pow2Int_pos B_work
        let bwR := backwardSplitOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) (reluIntList l0)
          (lay1 :: rest1) ls us ks sps bes targetA
        let rlR := backwardSplitReLUStep (pow2Int B_lam) bwR.1 l0 u0 k0 sp0 be0
        let afR := backwardAffineRound (pow2Int wBits) (sumWeightedRows rlR.1 lay.weights) xLo
        have hStep1 : dotIntFrac afR.1 x +
            Frac.ofDyadic (bwR.2.1 + rlR.2.1 + dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1)
              (pow2Int B_work) hDb ≤
            dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
              Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb := by
          have s1 := Frac.add_le_add hAf (Frac.le_refl (Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb))
          have heq1 : Frac.eqv
              (dotIntFrac afR.1 x + Frac.ofDyadic (bwR.2.1 + rlR.2.1 + dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1) (pow2Int B_work) hDb)
              ((dotIntFrac afR.1 x + Frac.ofDyadic (dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1) (pow2Int B_work) hDb) +
                Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb) := by
            have ha := Frac.dyadic_add_same_eqv (dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1)
              (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb
            have he := Frac.add_eqv_congr (Frac.eqv_refl (dotIntFrac afR.1 x)) ha
            have hi : dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1 + (bwR.2.1 + rlR.2.1) =
                bwR.2.1 + rlR.2.1 + dotIntInt rlR.1 lay.biases * pow2Int (B_work - wBits) + afR.2.1 := by omega
            rw [hi] at he
            exact Frac.eqv_trans (Frac.eqv_symm he) (Frac.eqv_symm (Frac.add_assoc_eqv _ _ _))
          exact Frac.eqv_le_congr_left (Frac.eqv_symm heq1) s1
        have hStep2 : dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
              Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb ≤
            dotIntFrac bwR.1 ((evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x).map Frac.relu) +
              Frac.ofDyadic bwR.2.1 (pow2Int B_work) hDb := by
          have s2 := Frac.add_le_add hReL (Frac.le_refl (Frac.ofDyadic bwR.2.1 (pow2Int B_work) hDb))
          have heq2 : Frac.eqv
              (dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
                Frac.ofDyadic (bwR.2.1 + rlR.2.1) (pow2Int B_work) hDb)
              ((dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x) +
                  Frac.ofDyadic rlR.2.1 (pow2Int B_work) hDb) +
                Frac.ofDyadic bwR.2.1 (pow2Int B_work) hDb) := by
            have ha := Frac.dyadic_add_same_eqv rlR.2.1 bwR.2.1 (pow2Int B_work) hDb
            have he := Frac.add_eqv_congr
              (Frac.eqv_refl (dotIntFrac rlR.1 (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) x))) ha
            have hi : rlR.2.1 + bwR.2.1 = bwR.2.1 + rlR.2.1 := by omega
            rw [hi] at he
            exact Frac.eqv_trans (Frac.eqv_symm he) (Frac.eqv_symm (Frac.add_assoc_eqv _ _ _))
          exact Frac.eqv_le_congr_left (Frac.eqv_symm heq2) s2
        exact Frac.le_trans hStep1 (Frac.le_trans hStep2 hIH)

def splitIbpClampLists : List Int → List Int → List Int → List Int × List Int
  | [], _, _ => ([], [])
  | _, [], _ => ([], [])
  | _, _, [] => ([], [])
  | sp0 :: sps, l0 :: ls, u0 :: us =>
      let l' := if sp0 = 1 ∧ l0 < 0 then 0 else l0
      let u' := if sp0 = 0 ∧ 0 < u0 then 0 else u0
      let (rl, ru) := splitIbpClampLists sps ls us
      (l' :: rl, u' :: ru)

theorem splitIbpClampLists_sound {z : List Frac} {sp l u : List Int} {D_b : Int} (hDb : 0 < D_b)
    (hz : inBoxList z l u D_b hDb) (hsp : inSplitLayer z sp) :
    inBoxList z (splitIbpClampLists sp l u).1 (splitIbpClampLists sp l u).2 D_b hDb := by
  induction z generalizing sp l u with
  | nil =>
    cases sp with | cons _ _ => simp [inSplitLayer] at hsp | nil =>
    cases l with | cons _ _ => simp [inBoxList] at hz | nil =>
    cases u with | cons _ _ => simp [inBoxList] at hz | nil =>
      simp [splitIbpClampLists, inBoxList]
  | cons z0 zs ih =>
    cases sp with | nil => simp [inSplitLayer] at hsp | cons s0 sps =>
    cases l with | nil => simp [inBoxList] at hz | cons l0 ls =>
    cases u with | nil => simp [inBoxList] at hz | cons u0 us =>
      simp only [inBoxList] at hz
      simp only [inSplitLayer] at hsp
      simp only [splitIbpClampLists, inBoxList]
      refine ⟨⟨?_, ?_⟩, ih hz.2 hsp.2⟩
      · by_cases hcond : s0 = 1 ∧ l0 < 0
        · rcases hcond with ⟨h1, hl0⟩
          simp [h1, hl0] at hsp ⊢
          simp only [Frac.le_def, Frac.zero, Frac.ofInt, Frac.ofDyadic] at hsp ⊢
          have hz0 : 0 ≤ z0.num * D_b := Int.mul_nonneg (by omega) (Int.le_of_lt hDb)
          omega
        · simp [hcond]; exact hz.1.1
      · by_cases hcond : s0 = 0 ∧ 0 < u0
        · rcases hcond with ⟨h0, hu0⟩
          simp [h0, hu0] at hsp ⊢
          simp only [Frac.le_def, Frac.zero, Frac.ofInt, Frac.ofDyadic] at hsp ⊢
          have hz0 : z0.num * D_b ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (Int.le_of_lt hDb)
          omega
        · simp [hcond]; exact hz.1.2

def checkAllSplitPreactAux (wBits B_work : Nat) :
    List LayerSpec → List (List Int) → List (List Int) → List (List Int) →
    List Int → List Int → Bool
  | [], [], [], [], _, _ => true
  | [_last], [], [], [], _, _ => true
  | lay :: lay2 :: restL, cl :: cls, cu :: cus, sp0 :: sps, curLo, curHi =>
      let D_w := pow2Int wBits
      let shiftW := B_work - wBits
      let (ibpL, ibpU, okIbp) := ibpLayerCheck lay.weights lay.biases D_w shiftW curLo curHi
      let (cIbpL, cIbpU) := splitIbpClampLists sp0 ibpL ibpU
      okIbp && listsLeBool cl cIbpL && listsLeBool cIbpU cu &&
      checkAllSplitPreactAux wBits B_work (lay2 :: restL) cls cus sps (reluIntList cl) (reluIntList cu)
  | _, _, _, _, _, _ => false

theorem checkAllSplitPreactAux_sound {wBits B_work : Nat} (hShift : wBits ≤ B_work)
    {remL : List LayerSpec} {remLB remUB remSp : List (List Int)} {curLo curHi : List Int}
    {h : List Frac}
    (hCur : inBoxList h curLo curHi (pow2Int B_work) (pow2Int_pos B_work))
    (hSp : inSplitRegion remL remSp wBits h)
    (hok : checkAllSplitPreactAux wBits B_work remL remLB remUB remSp curLo curHi = true) :
    hiddenPreactInBoxes remL remLB remUB wBits B_work h := by
  have hB : wBits + (B_work - wBits) = B_work := Nat.add_sub_cancel' hShift
  induction remL generalizing remLB remUB remSp curLo curHi h with
  | nil =>
    cases remLB <;> cases remUB <;> cases remSp <;> simp [checkAllSplitPreactAux, hiddenPreactInBoxes] at hok ⊢
  | cons lay restL ih =>
    cases restL with
    | nil =>
      cases remLB with | cons _ _ => cases remUB <;> cases remSp <;> simp [checkAllSplitPreactAux] at hok | nil =>
      cases remUB with | cons _ _ => cases remSp <;> simp [checkAllSplitPreactAux] at hok | nil =>
      cases remSp with | cons _ _ => simp [checkAllSplitPreactAux] at hok | nil =>
      trivial
    | cons lay2 rest2 =>
      cases remLB with | nil => simp [checkAllSplitPreactAux] at hok | cons cl cls =>
      cases remUB with | nil => simp [checkAllSplitPreactAux] at hok | cons cu cus =>
      cases remSp with | nil => simp [checkAllSplitPreactAux] at hok | cons sp0 sps =>
        simp only [inSplitRegion] at hSp
        simp only [checkAllSplitPreactAux, Bool.and_eq_true] at hok
        rcases hok with ⟨⟨⟨hokIbp, hLo⟩, hHi⟩, hRest⟩
        have hIbp := ibpLayerCheck_sound (by simpa [hB] using hCur) hokIbp
        have hIbp' : inBoxList (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h)
            (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1
            (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).2.1
            (pow2Int B_work) (pow2Int_pos B_work) := by
          simpa [hB] using hIbp
        have hClamp := splitIbpClampLists_sound (pow2Int_pos B_work) hIbp' hSp.1
        have hZ := inBoxList_weaken_bool hClamp hLo hHi
        have hRelu := relu_inBoxList hZ
        exact ⟨hZ, ih hRelu hSp.2 hRest⟩

structure SplitBoxCert where
  infeasible : Bool
  infLayer   : Nat
  infNeuron  : Nat
  B_work     : Nat
  B_a        : Nat
  B_lam      : Nat
  splits     : List (List Int)
  lBounds    : List (List Int)
  uBounds    : List (List Int)
  kappas     : List (List Int)
  betas      : List (List Int)
  A_lo       : List Int
  d_lo       : Int
  lb_int     : Int

def checkSplitInfeasibleAt (wBits B_work : Nat) :
    List LayerSpec → List (List Int) → List Int → List Int → Nat → Nat → Bool
  | lay :: _ :: _, sp0 :: _, curLo, curHi, 0, infNeuron =>
      let D_w := pow2Int wBits
      let shiftW := B_work - wBits
      let (ibpL, ibpU, okIbp) := ibpLayerCheck lay.weights lay.biases D_w shiftW curLo curHi
      let (cL, cU) := splitIbpClampLists sp0 ibpL ibpU
      okIbp && (infNeuron < cL.length) && (infNeuron < cU.length) &&
        decide (cU.getD infNeuron 0 < cL.getD infNeuron 0)
  | lay :: lay2 :: restL, sp0 :: sps, curLo, curHi, k + 1, infNeuron =>
      let D_w := pow2Int wBits
      let shiftW := B_work - wBits
      let (ibpL, ibpU, okIbp) := ibpLayerCheck lay.weights lay.biases D_w shiftW curLo curHi
      let (cL, cU) := splitIbpClampLists sp0 ibpL ibpU
      okIbp && checkSplitInfeasibleAt wBits B_work (lay2 :: restL) sps (reluIntList cL) (reluIntList cU) k infNeuron
  | _, _, _, _, _, _ => false

theorem checkSplitInfeasibleAt_sound {wBits B_work : Nat} (hShift : wBits ≤ B_work)
    {layers : List LayerSpec} {splits : List (List Int)} {curLo curHi : List Int}
    {infL infN : Nat} {h : List Frac}
    (hCur : inBoxList h curLo curHi (pow2Int B_work) (pow2Int_pos B_work))
    (hSp : inSplitRegion layers splits wBits h)
    (hok : checkSplitInfeasibleAt wBits B_work layers splits curLo curHi infL infN = true) : False := by
  have hB : wBits + (B_work - wBits) = B_work := Nat.add_sub_cancel' hShift
  have hDb := pow2Int_pos B_work
  induction layers generalizing splits curLo curHi infL h with
  | nil => simp [checkSplitInfeasibleAt] at hok
  | cons lay restL ih =>
    cases restL with
    | nil => simp [checkSplitInfeasibleAt] at hok
    | cons lay2 rest2 =>
      cases splits with | nil => simp [checkSplitInfeasibleAt] at hok | cons sp0 sps =>
        simp only [inSplitRegion] at hSp
        cases infL with
        | zero =>
          simp only [checkSplitInfeasibleAt, Bool.and_eq_true, decide_eq_true_eq] at hok
          rcases hok with ⟨⟨⟨hokIbp, hLn⟩, hUn⟩, hContra⟩
          have hIbp := ibpLayerCheck_sound (by simpa [hB] using hCur) hokIbp
          have hIbp' : inBoxList (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h)
              (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1
              (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).2.1
              (pow2Int B_work) hDb := by
            simpa [hB] using hIbp
          have hCl := splitIbpClampLists_sound hDb hIbp' hSp.1
          have hzLen := inBoxList_length_lo hCl
          have hkZ : infN < (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h).length := by
            rw [hzLen]; exact hLn
          have hlo := inBoxList_lo_getD hCl infN hkZ
          have hhi := inBoxList_hi_getD hCl infN hkZ
          have hOrd := Frac.le_trans hlo hhi
          simp only [Frac.le_def, Frac.ofDyadic] at hOrd
          let D_b := pow2Int B_work
          have hgt : (splitIbpClampLists sp0 (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1
              (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).2.1).2.getD infN 0 * D_b <
              (splitIbpClampLists sp0 (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1
              (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).2.1).1.getD infN 0 * D_b :=
            Int.mul_lt_mul_of_pos_right hContra hDb
          dsimp only [D_b] at hgt
          omega
        | succ k' =>
          simp only [checkSplitInfeasibleAt, Bool.and_eq_true] at hok
          rcases hok with ⟨hokIbp, hRest⟩
          have hIbp := ibpLayerCheck_sound (by simpa [hB] using hCur) hokIbp
          have hIbp' : inBoxList (evalLinearLayerQ lay.weights lay.biases (pow2Int wBits) (pow2Int_pos wBits) h)
              (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).1
              (ibpLayerCheck lay.weights lay.biases (pow2Int wBits) (B_work - wBits) curLo curHi).2.1
              (pow2Int B_work) hDb := by
            simpa [hB] using hIbp
          have hCl := splitIbpClampLists_sound hDb hIbp' hSp.1
          have hRelu := relu_inBoxList hCl
          exact ih hRelu hSp.2 hRest

def checkSplitBoxCert (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int)
    (splits : List (List Int)) (cert : SplitBoxCert) : Bool :=
  let okShift := m.wBits ≤ cert.B_work
  let okSplits := cert.splits == splits
  if cert.infeasible then
    okShift && okSplits && checkSplitInfeasibleAt m.wBits cert.B_work m.layers splits xLo xHi cert.infLayer cert.infNeuron
  else
    let notEmpty := !(m.layers.isEmpty)
    let okPre := checkAllSplitPreactAux m.wBits cert.B_work m.layers cert.lBounds cert.uBounds splits xLo xHi
    let D_w := pow2Int m.wBits
    let D_a := pow2Int cert.B_a
    let D_lam := pow2Int cert.B_lam
    let targetA := targetC.map (· * D_a)
    let (A0, d0, okBw) := backwardSplitOnFwd D_w D_lam (cert.B_work - m.wBits) xLo
                            m.layers cert.lBounds cert.uBounds cert.kappas splits cert.betas targetA
    let lbCheck := evalLinearMinOnBox A0 d0 xLo xHi
    notEmpty && okShift && okSplits && okPre && okBw && (A0 == cert.A_lo) && (d0 == cert.d_lo) &&
      (cert.A_lo.length == xLo.length) && (cert.lb_int ≤ lbCheck) && (0 < cert.lb_int + rhsFloor)

theorem theorem_split_box_cert_sound
    (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int)
    (splits : List (List Int)) (cert : SplitBoxCert)
    (hok : checkSplitBoxCert m xLo xHi targetC rhsFloor splits cert = true)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int cert.B_work) (pow2Int_pos cert.B_work))
    (hSp : inSplitRegion m.layers splits m.wBits x) :
    Frac.zero < dotIntFrac targetC (evalMLPQ m x) +
      Frac.ofDyadic rhsFloor (pow2Int (cert.B_a + cert.B_work)) (pow2Int_pos _) := by
  unfold checkSplitBoxCert at hok
  cases hInf : cert.infeasible
  · simp only [hInf, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hShift⟩, _⟩, hPre⟩, hBw⟩, hAeq⟩, hdeq⟩, hALen0⟩, hLb⟩, hPos⟩
    have hPreMain := checkAllSplitPreactAux_sound hShift hx hSp hPre
    have hxLen := inBoxList_length_lo hx
    have hxLo := inBoxList_lo_getD hx
    have hBwSound := backwardSplitOnFwd_sound hShift hxLen hxLo hPreMain hSp hBw
    have hALen : cert.A_lo.length = x.length := hALen0.trans hxLen.symm
    have hMin := evalLinearMinOnBox_sound (dInt := cert.d_lo) (pow2Int_pos cert.B_work) hx hALen
    rw [hAeq, hdeq] at hBwSound hLb
    have hLbLe : Frac.ofDyadic cert.lb_int (pow2Int cert.B_work) (pow2Int_pos cert.B_work) ≤
        Frac.ofDyadic (evalLinearMinOnBox cert.A_lo cert.d_lo xLo xHi) (pow2Int cert.B_work) (pow2Int_pos cert.B_work) := by
      simp only [Frac.le_def, Frac.ofDyadic]
      exact Int.mul_le_mul_of_nonneg_right hLb (Int.le_of_lt (pow2Int_pos cert.B_work))
    have hLin := Frac.le_trans hLbLe hMin
    have hComb := Frac.le_trans hLin hBwSound
    have hDotScale := dotIntFrac_scale_eqv (pow2Int cert.B_a) targetC (evalMLPQ m x)
    have hComb2 := Frac.eqv_le_congr_right hDotScale hComb
    let D_a := pow2Int cert.B_a
    let D_b := pow2Int cert.B_work
    let D_tot := pow2Int (cert.B_a + cert.B_work)
    have hDa := pow2Int_pos cert.B_a
    have hDb := pow2Int_pos cert.B_work
    have hDt := pow2Int_pos (cert.B_a + cert.B_work)
    have hMul : D_tot = D_a * D_b := pow2Int_add cert.B_a cert.B_work
    let y := dotIntFrac targetC (evalMLPQ m x)
    have hScaled : Frac.ofDyadic (cert.lb_int + rhsFloor) D_b hDb ≤
        Frac.ofInt D_a * (y + Frac.ofDyadic rhsFloor D_tot hDt) := by
      have hRhs : Frac.eqv (Frac.ofInt D_a * Frac.ofDyadic rhsFloor D_tot hDt) (Frac.ofDyadic rhsFloor D_b hDb) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul]
        rw [hMul]; ac_rfl
      have hAdd := Frac.add_le_add hComb2 (Frac.le_of_eqv (Frac.eqv_symm hRhs))
      have heqL := Frac.dyadic_add_same_eqv cert.lb_int rhsFloor D_b hDb
      have heqR := Frac.mul_add_eqv (Frac.ofInt D_a) y (Frac.ofDyadic rhsFloor D_tot hDt)
      exact Frac.eqv_le_congr_right (Frac.eqv_symm heqR) (Frac.eqv_le_congr_left heqL hAdd)
    have hPosL : Frac.zero < Frac.ofDyadic (cert.lb_int + rhsFloor) D_b hDb := by
      simp only [Frac.lt_def, Frac.zero, Frac.ofInt, Frac.ofDyadic, Int.zero_mul, Int.mul_one]
      exact hPos
    have hPosR := Frac.lt_of_lt_of_le hPosL hScaled
    simp only [Frac.lt_def, Frac.zero, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.zero_mul, Int.mul_one] at hPosR ⊢
    by_cases hs : 0 < (y + Frac.ofDyadic rhsFloor D_tot hDt).num
    · exact hs
    · have hle0 : (y + Frac.ofDyadic rhsFloor D_tot hDt).num ≤ 0 := by omega
      have hnp : D_a * (y + Frac.ofDyadic rhsFloor D_tot hDt).num ≤ 0 :=
        Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hDa) hle0
      omega
  · simp only [hInf, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hok
    exact False.elim (checkSplitInfeasibleAt_sound hok.1.1 hx hSp hok.2)

inductive SplitBaBTree where
  | leaf (cert : SplitBoxCert)
  | splitNeuron (layerIdx neuronIdx : Nat) (negBranch posBranch : SplitBaBTree)

def checkSplitBaBTree (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int)
    (B_work B_a B_lam : Nat) : List (List Int) → SplitBaBTree → Bool
  | splits, .leaf cert =>
      (cert.B_work == B_work) && (cert.B_a == B_a) && (cert.B_lam == B_lam) &&
      checkSplitBoxCert m xLo xHi targetC rhsFloor splits cert
  | splits, .splitNeuron lIdx nIdx negBranch posBranch =>
      checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam (setSplitAt splits lIdx nIdx 0) negBranch &&
      checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam (setSplitAt splits lIdx nIdx 1) posBranch

theorem theorem_split_bab_tree_aux
    (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int)
    (B_work B_a B_lam : Nat) (splits : List (List Int)) (tree : SplitBaBTree)
    (hok : checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam splits tree = true)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (hSp : inSplitRegion m.layers splits m.wBits x) :
    Frac.zero < dotIntFrac targetC (evalMLPQ m x) +
      Frac.ofDyadic rhsFloor (pow2Int (B_a + B_work)) (pow2Int_pos _) := by
  induction tree generalizing splits with
  | leaf cert =>
    simp only [checkSplitBaBTree, Bool.and_eq_true, beq_iff_eq] at hok
    rcases hok with ⟨⟨⟨hBw, hBa⟩, hBlam⟩, hCert⟩
    have hx' : inBoxList x xLo xHi (pow2Int cert.B_work) (pow2Int_pos cert.B_work) := by
      simpa [← hBw] using hx
    have hRes := theorem_split_box_cert_sound m xLo xHi targetC rhsFloor splits cert hCert x hx' hSp
    simpa [hBw, hBa] using hRes
  | splitNeuron lIdx nIdx negBranch posBranch ihNeg ihPos =>
    simp only [checkSplitBaBTree, Bool.and_eq_true] at hok
    let z := (preactAt m.layers m.wBits lIdx x).getD nIdx Frac.zero
    have hTotal : z ≤ Frac.zero ∨ Frac.zero ≤ z := by
      simp only [Frac.le_def, Frac.zero, Frac.ofInt]; omega
    rcases hTotal with hNeg | hPos
    · have hSp0 := inSplitRegion_setSplitAt (lIdx := lIdx) (nIdx := nIdx) (val := 0) hSp hNeg
      exact ihNeg (setSplitAt splits lIdx nIdx 0) hok.1 hSp0
    · have hSp1 := inSplitRegion_setSplitAt (lIdx := lIdx) (nIdx := nIdx) (val := 1) hSp hPos
      exact ihPos (setSplitAt splits lIdx nIdx 1) hok.2 hSp1

/--
  **Main ReLU-Split Branch-and-Bound Soundness Theorem (`theorem_split_bab_tree_sound`)**
  Whenever `checkSplitBaBTree` succeeds on a ReLU-split BaB tree with arbitrary beta-CROWN
  multipliers and infeasible split witnesses, `0 < targetC · evalMLPQ m x + rhsFloor / D_tot`
  holds unconditionally for EVERY exact rational input `x` in the input box.
-/
theorem theorem_split_bab_tree_sound
    (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int)
    (B_work B_a B_lam : Nat) (tree : SplitBaBTree)
    (hShape : allTrue (fun lay => lay.weights.length == lay.biases.length) m.layers = true)
    (hok : checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam (initSplits m.layers) tree = true)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work)) :
    Frac.zero < dotIntFrac targetC (evalMLPQ m x) +
      Frac.ofDyadic rhsFloor (pow2Int (B_a + B_work)) (pow2Int_pos _) :=
  theorem_split_bab_tree_aux m xLo xHi targetC rhsFloor B_work B_a B_lam (initSplits m.layers) tree
    hok x hx (inSplitRegion_initSplits m.layers m.wBits x hShape)

theorem checkSplitBaBTree_leaf_ok (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int)
    (B_work B_a B_lam : Nat) (splits : List (List Int)) (cert : SplitBoxCert)
    (hHd : ((cert.B_work == B_work) && (cert.B_a == B_a) && (cert.B_lam == B_lam)) = true)
    (hCert : checkSplitBoxCert m xLo xHi targetC rhsFloor splits cert = true) :
    checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam splits (.leaf cert) = true := by
  simp only [checkSplitBaBTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hCert⟩

theorem checkSplitBaBTree_split_ok (m : DyadicMLP) (xLo xHi targetC : List Int) (rhsFloor : Int)
    (B_work B_a B_lam : Nat) (splits : List (List Int))
    (lIdx nIdx : Nat) (negBranch posBranch : SplitBaBTree)
    (hNeg : checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam (setSplitAt splits lIdx nIdx 0) negBranch = true)
    (hPos : checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam (setSplitAt splits lIdx nIdx 1) posBranch = true) :
    checkSplitBaBTree m xLo xHi targetC rhsFloor B_work B_a B_lam splits (.splitNeuron lIdx nIdx negBranch posBranch) = true := by
  simp only [checkSplitBaBTree, Bool.and_eq_true]
  exact ⟨hNeg, hPos⟩

end CertVerifier
