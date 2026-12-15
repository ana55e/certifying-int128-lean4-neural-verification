/-
  CertVerifier/Lyapunov.lean

  Zero-dependency, zero-sorry Lean 4 proof kernel for coupled nonlinear dynamical system
  certification (`V(f(x)) < V(x)`), dyadic kd-tree region covering (`checkDyadicTreeCover`),
  and discrete-time Control Barrier Function (`(1 - alpha) * h(x) <= h(f(x))`) certificates.

  Analytic trigonometric remainder bounds (degree-5 sin, degree-4 cos) and continuous
  plant dynamics transitions are factored cleanly into explicit structures (`TrigOracle`,
  `DynEnclosed`) so that `#print axioms` on every soundness theorem reveals ZERO custom
  axioms and ZERO `sorryAx`.
-/

import CertVerifier.Basic
import CertVerifier.Core

namespace CertVerifier

/-! ## Additional Fraction & Vector Helpers -/

def fracAbs (x : Frac) : Frac :=
  if x.num < 0 then -x else x

def fracMax (a b : Frac) : Frac :=
  if a.num * b.den ≤ b.num * a.den then b else a

theorem fracAbs_nonneg (a : Frac) : Frac.zero ≤ fracAbs a := by
  unfold fracAbs
  by_cases h : a.num < 0
  · simp [h, Frac.le_def, Frac.zero, Frac.ofInt, Frac.neg_num]
    omega
  · simp [h, Frac.le_def, Frac.zero, Frac.ofInt]
    omega

theorem neg_fracAbs_le (a : Frac) : -(fracAbs a) ≤ a := by
  unfold fracAbs
  by_cases h : a.num < 0
  · simp [h, Frac.le_def, Frac.neg_num, Frac.neg_den]
  · simp [h, Frac.le_def, Frac.neg_num, Frac.neg_den]
    have hm : (-a.num) * a.den ≤ a.num * a.den := by
      have ha : 0 ≤ a.num := by omega
      exact Int.mul_le_mul_of_nonneg_right (by omega) (Int.le_of_lt a.den_pos)
    exact hm

theorem le_fracAbs (a : Frac) : a ≤ fracAbs a := by
  unfold fracAbs
  by_cases h : a.num < 0
  · simp [h, Frac.le_def, Frac.neg_num, Frac.neg_den]
    exact Int.mul_le_mul_of_nonneg_right (by omega) (Int.le_of_lt a.den_pos)
  · simp [h, Frac.le_refl]

theorem fracMax_nonneg {a b : Frac} (ha : Frac.zero ≤ a) : Frac.zero ≤ fracMax a b := by
  unfold fracMax
  by_cases h : a.num * b.den ≤ b.num * a.den
  · simp only [h, ↓reduceIte]
    exact Frac.le_trans ha h
  · simp only [h, ↓reduceIte]
    exact ha

theorem frac_nonneg_mul {a b : Frac} (ha : Frac.zero ≤ a) (hb : Frac.zero ≤ b) :
    Frac.zero ≤ a * b := by
  rw [Frac.nonneg_iff] at ha hb ⊢
  exact Int.mul_nonneg ha hb

theorem frac_neg_self_le_pos {a : Frac} (ha : Frac.zero ≤ a) : -a ≤ a := by
  rw [Frac.nonneg_iff] at ha
  rw [Frac.le_def, Frac.neg_num, Frac.neg_den]
  exact Int.mul_le_mul_of_nonneg_right (by omega) (Int.le_of_lt a.den_pos)

theorem frac_mul_abs_scale {c a E : Frac} (hc : Frac.zero ≤ c)
    (ha1 : -E ≤ a) (ha2 : a ≤ E) : -(c * E) ≤ c * a ∧ c * a ≤ c * E := by
  rw [Frac.nonneg_iff] at hc
  have hm1 := Frac.mul_le_mul_of_nonneg_left hc ha1
  have hm2 := Frac.mul_le_mul_of_nonneg_left hc ha2
  have heq : Frac.eqv (c * (-E)) (-(c * E)) := Frac.mul_neg_eqv c E
  exact ⟨Frac.eqv_le_congr_left heq hm1, hm2⟩

theorem frac_abs_sub_le_half {a b x : Frac} (hax : a ≤ x) (hxb : x ≤ b) :
    -(Frac.ofDyadic 1 2 (by decide) * (b - a)) ≤ x - (Frac.ofDyadic 1 2 (by decide) * (a + b)) ∧
    x - (Frac.ofDyadic 1 2 (by decide) * (a + b)) ≤ Frac.ofDyadic 1 2 (by decide) * (b - a) := by
  let half := Frac.ofDyadic 1 2 (by decide)
  let m := half * (a + b)
  let h := half * (b - a)
  have hSubAdd : Frac.eqv (m - h) a := by
    simp only [m, h, half, Frac.eqv, Frac.ofDyadic, Frac.sub_num, Frac.sub_den,
               Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Frac.neg_num, Frac.neg_den, Int.one_mul]
    have q1 : (a.num * b.den + b.num * a.den) * (2 * (b.den * a.den)) =
        a.num * b.den * b.den * a.den * 2 + b.num * a.den * a.den * b.den * 2 := by
      rw [Int.add_mul]
      have x1 : a.num * b.den * (2 * (b.den * a.den)) = a.num * b.den * b.den * a.den * 2 := by ac_rfl
      have x2 : b.num * a.den * (2 * (b.den * a.den)) = b.num * a.den * a.den * b.den * 2 := by ac_rfl
      rw [x1, x2]
    have q2 : -((b.num * a.den + -(a.num * b.den)) * (2 * (a.den * b.den))) =
        a.num * b.den * b.den * a.den * 2 - b.num * a.den * a.den * b.den * 2 := by
      rw [Int.add_mul]
      have x1 : b.num * a.den * (2 * (a.den * b.den)) = b.num * a.den * a.den * b.den * 2 := by ac_rfl
      have x2 : -(a.num * b.den) * (2 * (a.den * b.den)) = -(a.num * b.den * b.den * a.den * 2) := by
        simp [Int.neg_mul]; ac_rfl
      rw [x1, x2]; omega
    have qR : a.num * (2 * (a.den * b.den) * (2 * (b.den * a.den))) =
        4 * (a.num * a.den * a.den * b.den * b.den) := by ac_rfl
    have qL : (a.num * b.den * b.den * a.den * 2 + b.num * a.den * a.den * b.den * 2 +
        (a.num * b.den * b.den * a.den * 2 - b.num * a.den * a.den * b.den * 2)) * a.den =
        4 * (a.num * a.den * a.den * b.den * b.den) := by
      have p0 : a.num * b.den * b.den * a.den * 2 + b.num * a.den * a.den * b.den * 2 +
          (a.num * b.den * b.den * a.den * 2 - b.num * a.den * a.den * b.den * 2) =
          4 * (a.num * b.den * b.den * a.den) := by omega
      rw [p0]; ac_rfl
    simp only [Int.neg_mul] at *
    rw [q1, q2, qL, qR]
  have hAddB : Frac.eqv (m + h) b := by
    simp only [m, h, half, Frac.eqv, Frac.ofDyadic, Frac.sub_num, Frac.sub_den,
               Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Frac.neg_num, Frac.neg_den, Int.one_mul]
    have q1 : (a.num * b.den + b.num * a.den) * (2 * (b.den * a.den)) =
        a.num * b.den * b.den * a.den * 2 + b.num * a.den * a.den * b.den * 2 := by
      rw [Int.add_mul]
      have x1 : a.num * b.den * (2 * (b.den * a.den)) = a.num * b.den * b.den * a.den * 2 := by ac_rfl
      have x2 : b.num * a.den * (2 * (b.den * a.den)) = b.num * a.den * a.den * b.den * 2 := by ac_rfl
      rw [x1, x2]
    have q2 : (b.num * a.den + -(a.num * b.den)) * (2 * (a.den * b.den)) =
        b.num * a.den * a.den * b.den * 2 - a.num * b.den * b.den * a.den * 2 := by
      rw [Int.add_mul]
      have x1 : b.num * a.den * (2 * (a.den * b.den)) = b.num * a.den * a.den * b.den * 2 := by ac_rfl
      have x2 : -(a.num * b.den) * (2 * (a.den * b.den)) = -(a.num * b.den * b.den * a.den * 2) := by
        simp [Int.neg_mul]; ac_rfl
      rw [x1, x2]; omega
    have qR : b.num * (2 * (a.den * b.den) * (2 * (b.den * a.den))) =
        4 * (b.num * a.den * a.den * b.den * b.den) := by ac_rfl
    have qL : (a.num * b.den * b.den * a.den * 2 + b.num * a.den * a.den * b.den * 2 +
        (b.num * a.den * a.den * b.den * 2 - a.num * b.den * b.den * a.den * 2)) * b.den =
        4 * (b.num * a.den * a.den * b.den * b.den) := by
      have p0 : a.num * b.den * b.den * a.den * 2 + b.num * a.den * a.den * b.den * 2 +
          (b.num * a.den * a.den * b.den * 2 - a.num * b.den * b.den * a.den * 2) =
          4 * (b.num * a.den * a.den * b.den) := by omega
      rw [p0]; ac_rfl
    simp only [Int.neg_mul] at *
    rw [q1, q2, qL, qR]
  constructor
  · have hm : m - h ≤ x := Frac.eqv_le_congr_left (Frac.eqv_symm hSubAdd) hax
    have h1 : m ≤ x + h := Frac.sub_le_iff_le_add.mp hm
    have h2 : Frac.sub (x + h) m = (x + h) - m := rfl
    have heqv1 : Frac.eqv (x - m + h) ((x + h) - m) := by
      simp only [Frac.eqv, Frac.sub_num, Frac.sub_den, Frac.add_num, Frac.add_den, Int.add_mul, Int.neg_mul]
      ac_rfl
    have hm2 : Frac.zero ≤ (x - m) + h := by
      have h0 : m + (-m) ≤ (x + h) + (-m) := Frac.add_le_add h1 (Frac.le_refl (-m))
      have h0' := Frac.eqv_le_congr_left (Frac.add_neg_cancel_eqv m) h0
      exact Frac.eqv_le_congr_right (Frac.eqv_symm heqv1) h0'
    have hfin := Frac.add_le_add (Frac.le_refl (-h)) hm2
    have hL := Frac.zero_add_eqv (-h)
    have hR : Frac.eqv (-h + ((x - m) + h)) (x - m) := by
      have e1 := Frac.add_comm_eqv (-h) ((x - m) + h)
      have e2 := Frac.add_assoc_eqv (x - m) h (-h)
      have e3 := Frac.add_eqv_congr (Frac.eqv_refl (x - m)) (Frac.add_neg_cancel_eqv h)
      exact Frac.eqv_trans e1 (Frac.eqv_trans e2 (Frac.eqv_trans e3 (Frac.add_zero_eqv _)))
    exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left (Frac.add_zero_eqv (-h)) hfin)
  · have hb' : x ≤ m + h := Frac.eqv_le_congr_right (Frac.eqv_symm hAddB) hxb
    exact Frac.sub_le_iff_le_add.mpr (Frac.eqv_le_congr_right (Frac.add_comm_eqv m h) hb')

theorem frac_le_total (a b : Frac) : a ≤ b ∨ b ≤ a := by
  simp only [Frac.le_def]
  omega

theorem frac_neg_eqv_congr {a b : Frac} (h : Frac.eqv a b) : Frac.eqv (-a) (-b) := by
  simp only [Frac.eqv, Frac.neg_num, Frac.neg_den] at h ⊢
  rw [Int.neg_mul, Int.neg_mul, h]

theorem frac_neg_neg_eqv (a : Frac) : Frac.eqv (-(-a)) a := by
  simp [Frac.eqv, Frac.neg_num, Frac.neg_den]

theorem frac_mul_neg_eqv (a b : Frac) : Frac.eqv (-(a * (-b))) (a * b) := by
  simp only [Frac.eqv, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den,
             Int.mul_neg, Int.neg_neg]

theorem frac_neg_mul_eqv (a b : Frac) : Frac.eqv (-(a * b)) ((-a) * b) := by
  simp only [Frac.eqv, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den, Int.neg_mul]

theorem frac_neg_add_eqv (a b : Frac) : Frac.eqv (-(a + b)) (-a + (-b)) := by
  simp only [Frac.eqv, Frac.neg_num, Frac.neg_den, Frac.add_num, Frac.add_den,
             Int.add_mul, Int.neg_mul, Int.neg_add]

theorem frac_sub_add_cancel_eqv (a b : Frac) : Frac.eqv ((a - b) + b) a := by
  simp only [Frac.eqv, Frac.sub_num, Frac.sub_den, Frac.add_num, Frac.add_den, Int.neg_mul, Int.add_mul]
  have e0 : a.num * (a.den * b.den * b.den) = a.num * b.den * b.den * a.den := by ac_rfl
  have h1 : (b.num * a.den) * b.den = b.num * (a.den * b.den) := by ac_rfl
  rw [← e0, ← h1]
  omega

theorem frac_add_sub_cancel_eqv (a b : Frac) : Frac.eqv ((a + b) - b) a := by
  simp only [Frac.eqv, Frac.sub_num, Frac.sub_den, Frac.add_num, Frac.add_den, Int.neg_mul, Int.add_mul]
  have e0 : a.num * (a.den * b.den * b.den) = a.num * b.den * b.den * a.den := by ac_rfl
  have h1 : (b.num * a.den) * b.den = b.num * (a.den * b.den) := by ac_rfl
  rw [e0, h1]
  omega

theorem frac_mul_eqv_congr_left_any (c : Frac) {a b : Frac} (h : Frac.eqv a b) : Frac.eqv (c * a) (c * b) := by
  simp only [Frac.eqv, Frac.mul_num, Frac.mul_den] at h ⊢
  have t1 : c.num * a.num * (c.den * b.den) = c.num * c.den * (a.num * b.den) := by ac_rfl
  have t2 : c.num * b.num * (c.den * a.den) = c.num * c.den * (b.num * a.den) := by ac_rfl
  rw [t1, t2, h]

theorem frac_dyadic_sub_same_eqv (n1 n2 D : Int) (hD : 0 < D) :
    Frac.eqv (Frac.ofDyadic n1 D hD - Frac.ofDyadic n2 D hD) (Frac.ofDyadic (n1 - n2) D hD) := by
  simp only [Frac.eqv, Frac.sub_num, Frac.sub_den, Frac.ofDyadic, Int.neg_mul]
  have hL : (n1 * D + -(n2 * D)) * D = n1 * D * D + -(n2 * D * D) := by
    rw [Int.add_mul, Int.neg_mul, Int.mul_assoc]
  have hR : (n1 - n2) * (D * D) = n1 * D * D + -(n2 * D * D) := by
    rw [Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul, Int.mul_assoc, Int.mul_assoc]
  rw [hL, hR]

theorem frac_dyadic_add_eqv_symm (n1 n2 D : Int) (hD : 0 < D) :
    Frac.eqv (Frac.ofDyadic (n1 + n2) D hD) (Frac.ofDyadic n1 D hD + Frac.ofDyadic n2 D hD) :=
  Frac.eqv_symm (Frac.dyadic_add_same_eqv n1 n2 D hD)

theorem frac_sub_lt_iff {a b c : Frac} : (a - b < c) ↔ (a < c + b) := by
  simp only [Frac.lt_def, Frac.sub_num, Frac.sub_den, Frac.add_num, Frac.add_den, Int.add_mul, Int.neg_mul]
  have e1 : a.num * (c.den * b.den) = a.num * b.den * c.den := by ac_rfl
  have e2 : c.num * b.den * a.den = c.num * (a.den * b.den) := by ac_rfl
  have e3 : b.num * c.den * a.den = b.num * a.den * c.den := by ac_rfl
  rw [e1, e2, e3]
  omega

theorem frac_lt_of_eqv_left {a a' b : Frac} (heq : Frac.eqv a a') (h : a < b) : a' < b := by
  simp only [Frac.eqv] at heq
  simp only [Frac.lt_def] at h ⊢
  have hp : 0 < a.den := a.den_pos
  have e1 : a'.num * b.den * a.den = (a.num * b.den) * a'.den := by
    have t1 : a'.num * b.den * a.den = (a'.num * a.den) * b.den := by ac_rfl
    have t2 : a.num * b.den * a'.den = (a.num * a'.den) * b.den := by ac_rfl
    rw [t1, t2, ← heq]
  have e2 : b.num * a'.den * a.den = b.num * a.den * a'.den := by ac_rfl
  by_cases hc : a'.num * b.den < b.num * a'.den
  · exact hc
  · have hge : b.num * a'.den ≤ a'.num * b.den := by omega
    have m2 := Int.mul_le_mul_of_nonneg_right hge (Int.le_of_lt hp)
    have hlt := Int.mul_lt_mul_of_pos_right h a'.den_pos
    rw [e1, e2] at m2
    omega

theorem frac_lt_of_eqv_right {a b b' : Frac} (heq : Frac.eqv b b') (h : a < b) : a < b' := by
  simp only [Frac.eqv] at heq
  simp only [Frac.lt_def] at h ⊢
  have hp : 0 < b.den := b.den_pos
  have e1 : a.num * b'.den * b.den = a.num * b.den * b'.den := by ac_rfl
  have e2 : b'.num * a.den * b.den = b.num * a.den * b'.den := by
    have t1 : b'.num * a.den * b.den = (b'.num * b.den) * a.den := by ac_rfl
    have t2 : b.num * a.den * b'.den = (b.num * b'.den) * a.den := by ac_rfl
    rw [t1, t2, ← heq]
  by_cases hc : a.num * b'.den < b'.num * a.den
  · exact hc
  · have hge : b'.num * a.den ≤ a.num * b'.den := by omega
    have m2 := Int.mul_le_mul_of_nonneg_right hge (Int.le_of_lt hp)
    have hlt := Int.mul_lt_mul_of_pos_right h b'.den_pos
    rw [e1, e2] at m2
    omega

theorem frac_lt_of_mul_pos_left {k : Int} (hk : 0 < k) {a b : Frac}
    (h : Frac.ofInt k * a < Frac.ofInt k * b) : a < b := by
  simp only [Frac.lt_def, Frac.mul_num, Frac.mul_den, Frac.ofInt, Int.one_mul] at h ⊢
  by_cases hlt : a.num * b.den < b.num * a.den
  · exact hlt
  · have hge : b.num * a.den ≤ a.num * b.den := by omega
    have hm := Int.mul_le_mul_of_nonneg_left hge (Int.le_of_lt hk)
    have e1 : k * (b.num * a.den) = k * b.num * a.den := by ac_rfl
    have e2 : k * (a.num * b.den) = k * a.num * b.den := by ac_rfl
    rw [e1, e2] at hm
    omega

theorem frac_le_of_mul_pos_left {k : Int} (hk : 0 < k) {a b : Frac}
    (h : Frac.ofInt k * a ≤ Frac.ofInt k * b) : a ≤ b := by
  simp only [Frac.le_def, Frac.mul_num, Frac.mul_den, Frac.ofInt, Int.one_mul] at h ⊢
  have e1 : k * (a.num * b.den) = k * a.num * b.den := by ac_rfl
  have e2 : k * (b.num * a.den) = k * b.num * a.den := by ac_rfl
  rw [← e1, ← e2] at h
  exact Int.le_of_mul_le_mul_left h hk

def vecNeg (v : List Int) : List Int := v.map (-·)

def vecScale (s : Int) (v : List Int) : List Int := v.map (s * ·)

def vecSub : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a - b) :: vecSub as bs

theorem vecSub_length {a b : List Int} (h : a.length = b.length) :
    (vecSub a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [vecSub]
  | cons _ _ ih =>
    cases b with | nil => simp at h | cons _ _ =>
      simp only [vecSub, List.length_cons]
      exact congrArg Nat.succ (ih (by simp at h; exact h))

def absInt (a : Int) : Int := if 0 ≤ a then a else -a

def absDotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, e :: es => absInt a * e + absDotInt as es

def replaceAt : List Int → Nat → Int → List Int
  | [], _, _ => []
  | _ :: xs, 0, v => v :: xs
  | x :: xs, k + 1, v => x :: replaceAt xs k v

def maxLinearSum (A xLo xHi : List Int) : Int :=
  match A, xLo, xHi with
  | [], _, _ => 0
  | _, [], _ => 0
  | _, _, [] => 0
  | aj :: as, l0 :: ls, u0 :: us =>
      (if 0 ≤ aj then aj * u0 else aj * l0) + maxLinearSum as ls us

theorem replaceAt_length (xs : List Int) (k : Nat) (v : Int) :
    (replaceAt xs k v).length = xs.length := by
  induction xs generalizing k with
  | nil => simp [replaceAt]
  | cons _ _ ih =>
    cases k with
    | zero => simp [replaceAt]
    | succ k' => simp [replaceAt, ih]

theorem inBoxList_replaceAt_left {x : List Frac} {xLo xHi : List Int} {D_b : Int} (hDb : 0 < D_b)
    (hx : inBoxList x xLo xHi D_b hDb) (k : Nat) (mid : Int)
    (hk : k < x.length) (hMid : x.getD k Frac.zero ≤ Frac.ofDyadic mid D_b hDb) :
    inBoxList x xLo (replaceAt xHi k mid) D_b hDb := by
  induction x generalizing xLo xHi k with
  | nil => cases hk
  | cons x0 xs ih =>
    cases xLo with | nil => cases xHi <;> simp [inBoxList] at hx | cons l0 ls =>
    cases xHi with | nil => simp [inBoxList] at hx | cons u0 us =>
      simp only [inBoxList] at hx
      cases k with
      | zero =>
        simp only [replaceAt, inBoxList]
        simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at hMid
        exact ⟨⟨hx.1.1, hMid⟩, hx.2⟩
      | succ k' =>
        simp only [replaceAt, inBoxList]
        refine ⟨hx.1, ih hx.2 k' (Nat.lt_of_succ_lt_succ hk) ?_⟩
        simpa [List.getD] using hMid

theorem inBoxList_replaceAt_right {x : List Frac} {xLo xHi : List Int} {D_b : Int} (hDb : 0 < D_b)
    (hx : inBoxList x xLo xHi D_b hDb) (k : Nat) (mid : Int)
    (hk : k < x.length) (hMid : Frac.ofDyadic mid D_b hDb ≤ x.getD k Frac.zero) :
    inBoxList x (replaceAt xLo k mid) xHi D_b hDb := by
  induction x generalizing xLo xHi k with
  | nil => cases hk
  | cons x0 xs ih =>
    cases xLo with | nil => cases xHi <;> simp [inBoxList] at hx | cons l0 ls =>
    cases xHi with | nil => simp [inBoxList] at hx | cons u0 us =>
      simp only [inBoxList] at hx
      cases k with
      | zero =>
        simp only [replaceAt, inBoxList]
        simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at hMid
        exact ⟨⟨hMid, hx.1.2⟩, hx.2⟩
      | succ k' =>
        simp only [replaceAt, inBoxList]
        refine ⟨hx.1, ih hx.2 k' (Nat.lt_of_succ_lt_succ hk) ?_⟩
        simpa [List.getD] using hMid

theorem dotIntFrac_vecNeg (v : List Int) (x : List Frac) :
    Frac.eqv (dotIntFrac (vecNeg v) x) (-dotIntFrac v x) := by
  unfold vecNeg
  induction v generalizing x with
  | nil => simp [List.map, dotIntFrac, Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den]
  | cons a as ih =>
    cases x with
    | nil => simp [List.map, dotIntFrac, Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den]
    | cons x0 xs =>
      simp only [List.map, dotIntFrac]
      have hrec := ih xs
      have h0 : Frac.eqv (Frac.ofInt (-a) * x0) (-(Frac.ofInt a * x0)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.neg_num, Frac.neg_den, Int.neg_mul]
      exact Frac.eqv_trans (Frac.add_eqv_congr h0 hrec) (Frac.eqv_symm (frac_neg_add_eqv (Frac.ofInt a * x0) (dotIntFrac as xs)))

theorem dotIntFrac_vecScale (s : Int) (v : List Int) (x : List Frac) :
    Frac.eqv (dotIntFrac (vecScale s v) x) (Frac.ofInt s * dotIntFrac v x) := by
  unfold vecScale
  induction v generalizing x with
  | nil => simp [List.map, dotIntFrac, Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
  | cons a as ih =>
    cases x with
    | nil => simp [List.map, dotIntFrac, Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
    | cons x0 xs =>
      simp only [List.map, dotIntFrac]
      have hm : Frac.eqv (Frac.ofInt (s * a) * x0) (Frac.ofInt s * (Frac.ofInt a * x0)) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
      have hrec := ih xs
      have hd := Frac.mul_add_eqv (Frac.ofInt s) (Frac.ofInt a * x0) (dotIntFrac as xs)
      exact Frac.eqv_trans (Frac.add_eqv_congr hm hrec) (Frac.eqv_symm hd)

theorem dotIntFrac_vecSub {a b : List Int} {x : List Frac} (hLen : a.length = b.length) :
    Frac.eqv (dotIntFrac (vecSub a b) x) (dotIntFrac a x - dotIntFrac b x) := by
  induction a generalizing b x with
  | nil =>
    cases b with | cons _ _ => simp at hLen | nil =>
      simp [vecSub, dotIntFrac, Frac.eqv, Frac.sub_num, Frac.sub_den, Frac.zero, Frac.ofInt]
  | cons a0 as ih =>
    cases b with | nil => simp at hLen | cons b0 bs =>
      cases x with
      | nil => simp [vecSub, dotIntFrac, Frac.eqv, Frac.sub_num, Frac.sub_den, Frac.zero, Frac.ofInt]
      | cons x0 xs =>
        simp only [vecSub, dotIntFrac]
        have hrec := ih (b := bs) (x := xs) (by simp at hLen; exact hLen)
        have hd : Frac.eqv (Frac.ofInt (a0 - b0) * x0) (Frac.ofInt a0 * x0 - Frac.ofInt b0 * x0) := by
          simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.sub_num, Frac.sub_den, Int.one_mul,
                     Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul]
          ac_rfl
        have hcomb := Frac.add_eqv_congr hd hrec
        have r : Frac.eqv ((Frac.ofInt a0 * x0 - Frac.ofInt b0 * x0) + (dotIntFrac as xs - dotIntFrac bs xs))
                          ((Frac.ofInt a0 * x0 + dotIntFrac as xs) - (Frac.ofInt b0 * x0 + dotIntFrac bs xs)) := by
          simp only [Frac.eqv, Frac.sub_num, Frac.sub_den, Frac.add_num, Frac.add_den, Int.add_mul, Int.neg_add, Int.neg_mul]
          ac_rfl
        exact Frac.eqv_trans hcomb r

theorem maxLinearSum_sound {A xLo xHi : List Int} {D_b : Int} (hDb : 0 < D_b)
    {x : List Frac} (hx : inBoxList x xLo xHi D_b hDb) (hALen : A.length = x.length) :
    dotIntFrac A x ≤ Frac.ofDyadic (maxLinearSum A xLo xHi) D_b hDb := by
  induction A generalizing xLo xHi x with
  | nil =>
    cases x with | cons _ _ => simp at hALen | nil =>
      simp [maxLinearSum, dotIntFrac, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt]
  | cons aj as ih =>
    cases x with | nil => simp at hALen | cons x0 xs =>
    cases xLo with | nil => cases xHi <;> simp [inBoxList] at hx | cons l0 ls =>
    cases xHi with | nil => simp [inBoxList] at hx | cons u0 us =>
      simp only [inBoxList] at hx
      simp only [maxLinearSum, dotIntFrac]
      have hcoord : Frac.ofInt aj * x0 ≤ Frac.ofDyadic (if 0 ≤ aj then aj * u0 else aj * l0) D_b hDb := by
        by_cases haj : 0 ≤ aj
        · simp only [haj, ↓reduceIte, Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul]
          have hhi := hx.1.2; rw [Frac.le_def] at hhi; simp only [Frac.ofDyadic] at hhi
          have m := Int.mul_le_mul_of_nonneg_left hhi haj
          have e1 : aj * (x0.num * D_b) = aj * x0.num * D_b := by ac_rfl
          have e2 : aj * (u0 * x0.den) = aj * u0 * x0.den := by ac_rfl
          rw [e1, e2] at m; exact m
        · simp only [haj, ↓reduceIte, Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul]
          have hlo := hx.1.1; rw [Frac.le_def] at hlo; simp only [Frac.ofDyadic] at hlo
          have hna : 0 ≤ -aj := by omega
          have m := Int.mul_le_mul_of_nonneg_left hlo hna
          have e1 : -aj * (l0 * x0.den) = -(aj * l0 * x0.den) := by simp [Int.neg_mul]; ac_rfl
          have e2 : -aj * (x0.num * D_b) = -(aj * x0.num * D_b) := by simp [Int.neg_mul]; ac_rfl
          rw [e1, e2] at m; omega
      have hrec := ih hx.2 (by simp at hALen; exact hALen)
      have hadd := Frac.add_le_add hcoord hrec
      have heq := Frac.dyadic_add_same_eqv (if 0 ≤ aj then aj * u0 else aj * l0) (maxLinearSum as ls us) D_b hDb
      exact Frac.eqv_le_congr_right heq hadd

/-! ## Explicit Analytic Trigonometric Oracle & Dynamics Enclosure Contract -/

/--
  Explicit analytic remainder oracle for degree-5 `sin` and degree-4 `cos`
  rationalized via Taylor linearization around interval midpoints `m = (a + b) / 2`.
  Matching `fast_verifier.py` (`exact_rational_sin_envelope`, `exact_rational_cos_envelope`).
-/
structure TrigOracle where
  sinFn : Frac → Frac
  cosFn : Frac → Frac
  sin_deg5_bound : ∀ (a b x : Frac), a ≤ x → x ≤ b →
    let half := Frac.ofDyadic 1 2 (by decide)
    let m := half * (a + b)
    let h := half * (b - a)
    let am := fracAbs m
    let mx := fracMax (fracAbs a) (fracAbs b)
    let m2 := m * m
    let m3 := m2 * m
    let m4 := m2 * m2
    let m5 := m4 * m
    let h2 := h * h
    let h3 := h2 * h
    let h4 := h2 * h2
    let h5 := h4 * h
    let mx7 := mx * mx * mx * mx * mx * mx * mx
    let slope := Frac.one - Frac.ofDyadic 1 2 (by decide) * m2 + Frac.ofDyadic 1 24 (by decide) * m4
    let const := Frac.ofDyadic 1 3 (by decide) * m3 - Frac.ofDyadic 1 30 (by decide) * m5
    let remCube := Frac.ofDyadic 1 6 (by decide) * (Frac.ofInt 3 * am * h2 + h3)
    let remQuint := Frac.ofDyadic 1 120 (by decide) *
      (Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3 + Frac.ofInt 5 * am * h4 + h5)
    let remLagr := Frac.ofDyadic 1 5040 (by decide) * mx7
    let err := remCube + remQuint + remLagr
    slope * x + const - err ≤ sinFn x ∧ sinFn x ≤ slope * x + const + err
  cos_deg4_bound : ∀ (a b x : Frac), a ≤ x → x ≤ b →
    let half := Frac.ofDyadic 1 2 (by decide)
    let m := half * (a + b)
    let h := half * (b - a)
    let am := fracAbs m
    let mx := fracMax (fracAbs a) (fracAbs b)
    let m2 := m * m
    let m3 := m2 * m
    let m4 := m2 * m2
    let h2 := h * h
    let h3 := h2 * h
    let h4 := h2 * h2
    let mx6 := mx * mx * mx * mx * mx * mx
    let slope := -m + Frac.ofDyadic 1 6 (by decide) * m3
    let const := Frac.one + Frac.ofDyadic 1 2 (by decide) * m2 - Frac.ofDyadic 1 8 (by decide) * m4
    let remSq := Frac.ofDyadic 1 2 (by decide) * h2
    let remQuart := Frac.ofDyadic 1 24 (by decide) *
      (Frac.ofInt 6 * m2 * h2 + Frac.ofInt 4 * am * h3 + h4)
    let remLagr := Frac.ofDyadic 1 720 (by decide) * mx6
    let err := remSq + remQuart + remLagr
    slope * x + const - err ≤ cosFn x ∧ cosFn x ≤ slope * x + const + err

/-! ## Concrete Rational Witness of `TrigOracle` (Non-Vacuity Proof) -/

section ConcreteTrigOracle

private def fPow (x : Frac) : Nat → Frac
  | 0 => Frac.one
  | k + 1 => fPow x k * x

private theorem fPow_zero (x : Frac) : fPow x 0 = Frac.one := rfl

private theorem fPow_add_eqv (x : Frac) (a b : Nat) :
    Frac.eqv (fPow x (a + b)) (fPow x a * fPow x b) := by
  induction b with
  | zero => exact Frac.eqv_symm (Frac.mul_one_eqv _)
  | succ b' ih =>
    simp only [Nat.add_succ, fPow]
    have h1 := Frac.mul_eqv_congr ih (Frac.eqv_refl x)
    exact Frac.eqv_trans h1 (Frac.mul_assoc_eqv (fPow x a) (fPow x b') x)

private inductive BExpr where
  | const (k : Int)
  | vM
  | vD
  | add (a b : BExpr)
  | sub (a b : BExpr)
  | neg (a : BExpr)
  | mul (a b : BExpr)

private def evalBE (m d : Frac) : BExpr → Frac
  | .const k => Frac.ofInt k
  | .vM => m
  | .vD => d
  | .add a b => evalBE m d a + evalBE m d b
  | .sub a b => evalBE m d a - evalBE m d b
  | .neg a => -(evalBE m d a)
  | .mul a b => evalBE m d a * evalBE m d b

private abbrev BPoly := List (Nat × Nat × Int)

private def evalBTerm (m d : Frac) : (Nat × Nat × Int) → Frac
  | (i, j, c) => Frac.ofInt c * (fPow m i * fPow d j)

private def evalBPoly (m d : Frac) : BPoly → Frac
  | [] => Frac.zero
  | t :: ts => evalBTerm m d t + evalBPoly m d ts

private def addBTerm (i j : Nat) (c : Int) : BPoly → BPoly
  | [] => if c == 0 then [] else [(i, j, c)]
  | (i', j', c') :: rest =>
    if (i == i') && (j == j') then
      let s := c + c'
      if s == 0 then rest else (i, j, s) :: rest
    else if (i < i') || ((i == i') && (j < j')) then
      if c == 0 then (i', j', c') :: rest else (i, j, c) :: (i', j', c') :: rest
    else
      (i', j', c') :: addBTerm i j c rest

private theorem evalBPoly_addBTerm (m d : Frac) (i j : Nat) (c : Int) (p : BPoly) :
    Frac.eqv (evalBPoly m d (addBTerm i j c p)) (evalBTerm m d (i, j, c) + evalBPoly m d p) := by
  induction p with
  | nil =>
    unfold addBTerm
    by_cases hc : c == 0
    · have hci : c = 0 := beq_iff_eq.mp hc
      simp [hc, hci, evalBPoly, evalBTerm, Frac.eqv, Frac.zero, Frac.ofInt, Frac.add_num, Frac.add_den, Frac.mul_num]
    · simp only [hc, ↓reduceIte, evalBPoly, Frac.add_zero_eqv]
      exact Frac.eqv_refl _
  | cons t rest ih =>
    rcases t with ⟨i', j', c'⟩
    unfold addBTerm
    by_cases heq : ((i == i') && (j == j')) = true
    · simp only [heq, ↓reduceIte]
      have hIJ : i = i' ∧ j = j' := by
        simp only [Bool.and_eq_true, beq_iff_eq] at heq; exact heq
      rw [hIJ.1, hIJ.2]
      have hCoef : Frac.eqv (evalBTerm m d (i', j', c + c'))
          (evalBTerm m d (i', j', c) + evalBTerm m d (i', j', c')) := by
        simp only [evalBTerm, Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den,
                   Frac.add_num, Frac.add_den, Int.one_mul, Int.add_mul]
        ac_rfl
      by_cases hs : (c + c' == 0) = true
      · have hs0 : c + c' = 0 := beq_iff_eq.mp hs
        simp only [hs, ↓reduceIte]
        have hZ : Frac.eqv (evalBTerm m d (i', j', c) + evalBTerm m d (i', j', c')) Frac.zero := by
          have fZ : ∀ (P : Frac), Frac.eqv (Frac.ofInt c * P + Frac.ofInt c' * P) Frac.zero := by
            intro P
            simp only [Frac.eqv, Frac.zero, Frac.ofInt, Frac.add_num, Frac.add_den,
                       Frac.mul_num, Frac.mul_den, Int.zero_mul, Int.one_mul, Int.mul_one]
            have h1 : c * P.num * P.den + c' * P.num * P.den = (c + c') * (P.num * P.den) := by
              rw [Int.add_mul]; ac_rfl
            rw [h1, hs0, Int.zero_mul]
          exact fZ (fPow m i' * fPow d j')
        have hComb := Frac.add_eqv_congr hZ (Frac.eqv_refl (evalBPoly m d rest))
        have hRHS := Frac.eqv_trans (Frac.eqv_symm (Frac.add_assoc_eqv _ _ _))
          (Frac.eqv_trans hComb (Frac.zero_add_eqv _))
        exact Frac.eqv_symm hRHS
      · simp only [hs, ↓reduceIte, evalBPoly]
        have h1 := Frac.add_eqv_congr hCoef (Frac.eqv_refl (evalBPoly m d rest))
        exact Frac.eqv_trans h1 (Frac.add_assoc_eqv _ _ _)
    · simp only [heq, ↓reduceIte]
      by_cases hlt : ((i < i') || ((i == i') && (j < j'))) = true
      · simp only [hlt, ↓reduceIte]
        by_cases hc : c == 0
        · have hci : c = 0 := beq_iff_eq.mp hc
          simp only [hc, ↓reduceIte]
          have hZ : Frac.eqv (evalBTerm m d (i, j, c)) Frac.zero := by
            simp [hci, evalBTerm, Frac.eqv, Frac.zero, Frac.ofInt, Frac.mul_num]
          have h1 := Frac.add_eqv_congr hZ (Frac.eqv_refl (evalBPoly m d ((i', j', c') :: rest)))
          exact Frac.eqv_symm (Frac.eqv_trans h1 (Frac.zero_add_eqv _))
        · simp only [hc, ↓reduceIte, evalBPoly]
          exact Frac.eqv_refl _
      · simp only [hlt, ↓reduceIte, evalBPoly]
        let t := evalBTerm m d (i, j, c)
        let t' := evalBTerm m d (i', j', c')
        let r := evalBPoly m d rest
        have h1 : Frac.eqv (t' + evalBPoly m d (addBTerm i j c rest)) (t' + (t + r)) :=
          Frac.add_eqv_congr (Frac.eqv_refl t') ih
        have h2 : Frac.eqv (t' + (t + r)) ((t' + t) + r) := Frac.eqv_symm (Frac.add_assoc_eqv t' t r)
        have h3 : Frac.eqv ((t' + t) + r) ((t + t') + r) := Frac.add_eqv_congr (Frac.add_comm_eqv t' t) (Frac.eqv_refl r)
        have h4 : Frac.eqv ((t + t') + r) (t + (t' + r)) := Frac.add_assoc_eqv t t' r
        exact Frac.eqv_trans h1 (Frac.eqv_trans h2 (Frac.eqv_trans h3 h4))

private def addBPoly : BPoly → BPoly → BPoly
  | [], q => q
  | (i, j, c) :: rest, q => addBTerm i j c (addBPoly rest q)

private theorem evalBPoly_add (m d : Frac) (p q : BPoly) :
    Frac.eqv (evalBPoly m d (addBPoly p q)) (evalBPoly m d p + evalBPoly m d q) := by
  induction p with
  | nil => simp only [addBPoly, evalBPoly]; exact Frac.eqv_symm (Frac.zero_add_eqv _)
  | cons t rest ih =>
    rcases t with ⟨i, j, c⟩
    simp only [addBPoly, evalBPoly]
    have h1 := Frac.eqv_trans (evalBPoly_addBTerm m d i j c (addBPoly rest q))
      (Frac.add_eqv_congr (Frac.eqv_refl _) ih)
    exact Frac.eqv_trans h1 (Frac.eqv_symm (Frac.add_assoc_eqv _ _ _))

private def negBPoly : BPoly → BPoly
  | [] => []
  | (i, j, c) :: rest => (i, j, -c) :: negBPoly rest

private theorem evalBPoly_neg (m d : Frac) (p : BPoly) :
    Frac.eqv (evalBPoly m d (negBPoly p)) (-(evalBPoly m d p)) := by
  induction p with
  | nil => simp [negBPoly, evalBPoly, Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num]
  | cons t rest ih =>
    rcases t with ⟨i, j, c⟩
    simp only [negBPoly, evalBPoly]
    have hT : Frac.eqv (evalBTerm m d (i, j, -c)) (-(evalBTerm m d (i, j, c))) := by
      simp [evalBTerm, Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.neg_num, Frac.neg_den, Int.neg_mul]
    have h1 := Frac.add_eqv_congr hT ih
    exact Frac.eqv_trans h1 (Frac.eqv_symm (frac_neg_add_eqv _ _))

private def mulTermBPoly (i j : Nat) (c : Int) : BPoly → BPoly
  | [] => []
  | (a, b, k) :: rest => addBTerm (i + a) (j + b) (c * k) (mulTermBPoly i j c rest)

private theorem evalBPoly_mulTerm (m d : Frac) (i j : Nat) (c : Int) (p : BPoly) :
    Frac.eqv (evalBPoly m d (mulTermBPoly i j c p))
      (evalBTerm m d (i, j, c) * evalBPoly m d p) := by
  induction p with
  | nil => simp [mulTermBPoly, evalBPoly, Frac.eqv, Frac.zero, Frac.ofInt, Frac.mul_num]
  | cons t rest ih =>
    rcases t with ⟨a, b, k⟩
    simp only [mulTermBPoly, evalBPoly]
    have h1 := evalBPoly_addBTerm m d (i + a) (j + b) (c * k) (mulTermBPoly i j c rest)
    have hT : Frac.eqv (evalBTerm m d (i + a, j + b, c * k))
        (evalBTerm m d (i, j, c) * evalBTerm m d (a, b, k)) := by
      simp only [evalBTerm]
      have hpm := fPow_add_eqv m i a
      have hpd := fPow_add_eqv d j b
      have hpow := Frac.mul_eqv_congr hpm hpd
      have hre : Frac.eqv ((fPow m i * fPow m a) * (fPow d j * fPow d b))
          ((fPow m i * fPow d j) * (fPow m a * fPow d b)) := by
        simp only [Frac.eqv, Frac.mul_num, Frac.mul_den]; ac_rfl
      have hmul1 := Frac.mul_eqv_congr (Frac.eqv_refl (Frac.ofInt (c * k))) (Frac.eqv_trans hpow hre)
      have hmul2 : Frac.eqv (Frac.ofInt (c * k) * ((fPow m i * fPow d j) * (fPow m a * fPow d b)))
          ((Frac.ofInt c * (fPow m i * fPow d j)) * (Frac.ofInt k * (fPow m a * fPow d b))) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
      exact Frac.eqv_trans hmul1 hmul2
    have hComb := Frac.add_eqv_congr hT ih
    exact Frac.eqv_trans (Frac.eqv_trans h1 hComb) (Frac.eqv_symm (Frac.mul_add_eqv _ _ _))

private def mulBPoly : BPoly → BPoly → BPoly
  | [], _ => []
  | (i, j, c) :: rest, q => addBPoly (mulTermBPoly i j c q) (mulBPoly rest q)

private theorem evalBPoly_mul (m d : Frac) (p q : BPoly) :
    Frac.eqv (evalBPoly m d (mulBPoly p q)) (evalBPoly m d p * evalBPoly m d q) := by
  induction p with
  | nil => simp [mulBPoly, evalBPoly, Frac.eqv, Frac.zero, Frac.ofInt, Frac.mul_num]
  | cons t rest ih =>
    rcases t with ⟨i, j, c⟩
    simp only [mulBPoly, evalBPoly]
    have h1 := evalBPoly_add m d (mulTermBPoly i j c q) (mulBPoly rest q)
    have h2 := Frac.add_eqv_congr (evalBPoly_mulTerm m d i j c q) ih
    exact Frac.eqv_trans (Frac.eqv_trans h1 h2) (Frac.eqv_symm (Frac.add_mul_eqv _ _ _))

private def normBE : BExpr → BPoly
  | .const k => addBTerm 0 0 k []
  | .vM => [(1, 0, 1)]
  | .vD => [(0, 1, 1)]
  | .add a b => addBPoly (normBE a) (normBE b)
  | .sub a b => addBPoly (normBE a) (negBPoly (normBE b))
  | .neg a => negBPoly (normBE a)
  | .mul a b => mulBPoly (normBE a) (normBE b)

private theorem evalBE_normBE (m d : Frac) (e : BExpr) :
    Frac.eqv (evalBE m d e) (evalBPoly m d (normBE e)) := by
  induction e with
  | const k =>
    unfold evalBE normBE
    have h0 := evalBPoly_addBTerm m d 0 0 k []
    have hZ : Frac.eqv (evalBTerm m d (0, 0, k) + evalBPoly m d []) (Frac.ofInt k) := by
      simp [evalBTerm, evalBPoly, fPow, Frac.one, Frac.zero, Frac.ofInt, Frac.eqv,
            Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den]
    exact Frac.eqv_symm (Frac.eqv_trans h0 hZ)
  | vM =>
    simp [evalBE, normBE, evalBPoly, evalBTerm, fPow, Frac.one, Frac.zero, Frac.ofInt,
          Frac.eqv, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den]
  | vD =>
    simp [evalBE, normBE, evalBPoly, evalBTerm, fPow, Frac.one, Frac.zero, Frac.ofInt,
          Frac.eqv, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den]
  | add a b iha ihb =>
    exact Frac.eqv_trans (Frac.add_eqv_congr iha ihb) (Frac.eqv_symm (evalBPoly_add m d _ _))
  | sub a b iha ihb =>
    have hnb := frac_neg_eqv_congr ihb
    have h1 := Frac.add_eqv_congr iha hnb
    exact Frac.eqv_trans h1 (Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _) (Frac.eqv_symm (evalBPoly_neg m d _)))
      (Frac.eqv_symm (evalBPoly_add m d _ _)))
  | neg a iha =>
    exact Frac.eqv_trans (frac_neg_eqv_congr iha) (Frac.eqv_symm (evalBPoly_neg m d _))
  | mul a b iha ihb =>
    exact Frac.eqv_trans (Frac.mul_eqv_congr iha ihb) (Frac.eqv_symm (evalBPoly_mul m d _ _))

private theorem frac_eqv_of_norm (m d : Frac) (e1 e2 : BExpr) (hNorm : normBE e1 = normBE e2) :
    Frac.eqv (evalBE m d e1) (evalBE m d e2) := by
  have h1 := evalBE_normBE m d e1
  have h2 := evalBE_normBE m d e2
  rw [hNorm] at h1
  exact Frac.eqv_trans h1 (Frac.eqv_symm h2)

private theorem frac_eqv_of_mul_pos_left {k : Int} (hk : 0 < k) {a b : Frac}
    (h : Frac.eqv (Frac.ofInt k * a) (Frac.ofInt k * b)) : Frac.eqv a b := by
  have h1 : a ≤ b := frac_le_of_mul_pos_left hk (Frac.le_of_eqv h)
  have h2 : b ≤ a := frac_le_of_mul_pos_left hk (Frac.le_of_eqv (Frac.eqv_symm h))
  exact Int.le_antisymm h1 h2

private def beX : BExpr := .add .vM .vD
private def beM2 : BExpr := .mul .vM .vM
private def beM3 : BExpr := .mul beM2 .vM
private def beM4 : BExpr := .mul beM2 beM2
private def beM5 : BExpr := .mul beM4 .vM
private def beD2 : BExpr := .mul .vD .vD
private def beD3 : BExpr := .mul beD2 .vD
private def beD4 : BExpr := .mul beD2 beD2
private def beD5 : BExpr := .mul beD4 .vD

private def beSin120Diff : BExpr :=
  let sin120 := .add (.sub (.mul (.const 120) beX)
    (.mul (.const 20) (.mul (.mul beX beX) beX)))
    (.mul (.mul (.mul (.mul beX beX) beX) beX) beX)
  let sl120 := .add (.sub (.const 120) (.mul (.const 60) beM2)) (.mul (.const 5) beM4)
  let co120 := .sub (.mul (.const 40) beM3) (.mul (.const 4) beM5)
  .sub sin120 (.add (.mul sl120 beX) co120)

private def beSin120Rem : BExpr :=
  let term3 := .neg (.mul (.const 20) (.add (.mul (.mul (.const 3) .vM) beD2) beD3))
  let term5 := .add (.add (.add (.mul (.mul (.const 10) beM3) beD2)
    (.mul (.mul (.const 10) beM2) beD3)) (.mul (.mul (.const 5) .vM) beD4)) beD5
  .add term3 term5

private def beCos24Diff : BExpr :=
  let cos24 := .add (.sub (.const 24) (.mul (.const 12) (.mul beX beX)))
    (.mul (.mul (.mul beX beX) beX) beX)
  let sl24 := .add (.mul (.const (-24)) .vM) (.mul (.const 4) beM3)
  let co24 := .sub (.add (.const 24) (.mul (.const 12) beM2)) (.mul (.const 3) beM4)
  .sub cos24 (.add (.mul sl24 beX) co24)

private def beCos24Rem : BExpr :=
  let term2 := .neg (.mul (.const 12) beD2)
  let term4 := .add (.add (.mul (.mul (.const 6) beM2) beD2)
    (.mul (.mul (.const 4) .vM) beD3)) beD4
  .add term2 term4

private theorem sin120_norm_eq : normBE beSin120Diff = normBE beSin120Rem := by decide
private theorem cos24_norm_eq : normBE beCos24Diff = normBE beCos24Rem := by decide

private theorem taylor_sin_eqv (m d : Frac) :
    let c2 := Frac.ofDyadic 1 2 (by decide)
    let c3 := Frac.ofDyadic 1 3 (by decide)
    let c6 := Frac.ofDyadic 1 6 (by decide)
    let c24 := Frac.ofDyadic 1 24 (by decide)
    let c30 := Frac.ofDyadic 1 30 (by decide)
    let c120 := Frac.ofDyadic 1 120 (by decide)
    let x := m + d
    let m2 := m * m
    let m3 := m2 * m
    let m4 := m2 * m2
    let m5 := m4 * m
    let d2 := d * d
    let d3 := d2 * d
    let d4 := d2 * d2
    let d5 := d4 * d
    let sinX := x - c6 * (x * x * x) + c120 * (x * x * x * x * x)
    let slope := Frac.one - c2 * m2 + c24 * m4
    let const := c3 * m3 - c30 * m5
    let remS := -(c6 * (Frac.ofInt 3 * m * d2 + d3)) +
      c120 * (Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5)
    Frac.eqv (sinX - (slope * x + const)) remS := by
  intro c2 c3 c6 c24 c30 c120 x m2 m3 m4 m5 d2 d3 d4 d5 sinX slope const remS
  have hNorm := frac_eqv_of_norm m d beSin120Diff beSin120Rem sin120_norm_eq
  have h120c1 : Frac.eqv (Frac.ofInt 120 * Frac.one) (Frac.ofInt 120) := by
    simp [Frac.eqv, Frac.ofInt, Frac.one, Frac.mul_num, Frac.mul_den]
  have h120c2 : Frac.eqv (Frac.ofInt 120 * c2) (Frac.ofInt 60) := by
    simp [c2, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h120c3 : Frac.eqv (Frac.ofInt 120 * c3) (Frac.ofInt 40) := by
    simp [c3, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h120c6 : Frac.eqv (Frac.ofInt 120 * c6) (Frac.ofInt 20) := by
    simp [c6, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h120c24 : Frac.eqv (Frac.ofInt 120 * c24) (Frac.ofInt 5) := by
    simp [c24, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h120c30 : Frac.eqv (Frac.ofInt 120 * c30) (Frac.ofInt 4) := by
    simp [c30, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h120c120 : Frac.eqv (Frac.ofInt 120 * c120) Frac.one := by
    simp [c120, Frac.eqv, Frac.ofInt, Frac.one, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have hL : Frac.eqv (Frac.ofInt 120 * (sinX - (slope * x + const))) (evalBE m d beSin120Diff) := by
    simp only [evalBE, beSin120Diff, beX, beM2, beM3, beM4, beM5]
    have hl1 : Frac.eqv (Frac.ofInt 120 * sinX)
        (Frac.ofInt 120 * x - Frac.ofInt 20 * (x * x * x) + (x * x * x * x * x)) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt 120) (x - c6 * (x * x * x)) (c120 * (x * x * x * x * x))
      have s2 := Frac.mul_sub_eqv (Frac.ofInt 120) x (c6 * (x * x * x))
      have s3 : Frac.eqv (Frac.ofInt 120 * (c6 * (x * x * x))) (Frac.ofInt 20 * (x * x * x)) := by
        have a := Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c6 (x * x * x))
        exact Frac.eqv_trans a (Frac.mul_eqv_congr h120c6 (Frac.eqv_refl _))
      have s4 : Frac.eqv (Frac.ofInt 120 * (c120 * (x * x * x * x * x))) (x * x * x * x * x) := by
        have a := Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c120 (x * x * x * x * x))
        exact Frac.eqv_trans a (Frac.eqv_trans (Frac.mul_eqv_congr h120c120 (Frac.eqv_refl (x * x * x * x * x))) (Frac.one_mul_eqv (x * x * x * x * x)))
      exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_trans s2 (Frac.sub_eqv_congr (Frac.eqv_refl _) s3)) s4)
    have hl2 : Frac.eqv (Frac.ofInt 120 * slope) (Frac.ofInt 120 - Frac.ofInt 60 * m2 + Frac.ofInt 5 * m4) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt 120) (Frac.one - c2 * m2) (c24 * m4)
      have s2 := Frac.mul_sub_eqv (Frac.ofInt 120) Frac.one (c2 * m2)
      have s3 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c2 m2))
        (Frac.mul_eqv_congr h120c2 (Frac.eqv_refl _))
      have s4 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c24 m4))
        (Frac.mul_eqv_congr h120c24 (Frac.eqv_refl _))
      exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_trans s2 (Frac.sub_eqv_congr h120c1 s3)) s4)
    have hl3 : Frac.eqv (Frac.ofInt 120 * const) (Frac.ofInt 40 * m3 - Frac.ofInt 4 * m5) := by
      have s1 := Frac.mul_sub_eqv (Frac.ofInt 120) (c3 * m3) (c30 * m5)
      have s2 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c3 m3))
        (Frac.mul_eqv_congr h120c3 (Frac.eqv_refl _))
      have s3 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c30 m5))
        (Frac.mul_eqv_congr h120c30 (Frac.eqv_refl _))
      exact Frac.eqv_trans s1 (Frac.sub_eqv_congr s2 s3)
    have hl4 : Frac.eqv (Frac.ofInt 120 * (slope * x + const))
        ((Frac.ofInt 120 - Frac.ofInt 60 * m2 + Frac.ofInt 5 * m4) * x + (Frac.ofInt 40 * m3 - Frac.ofInt 4 * m5)) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt 120) (slope * x) const
      have s2 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) slope x))
        (Frac.mul_eqv_congr hl2 (Frac.eqv_refl x))
      exact Frac.eqv_trans s1 (Frac.add_eqv_congr s2 hl3)
    exact Frac.eqv_trans (Frac.mul_sub_eqv (Frac.ofInt 120) sinX (slope * x + const)) (Frac.sub_eqv_congr hl1 hl4)
  have hR : Frac.eqv (Frac.ofInt 120 * remS) (evalBE m d beSin120Rem) := by
    simp only [evalBE, beSin120Rem, beM2, beM3, beD2, beD3, beD4, beD5]
    have s1 := Frac.mul_add_eqv (Frac.ofInt 120) (-(c6 * (Frac.ofInt 3 * m * d2 + d3)))
      (c120 * (Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5))
    have s2 : Frac.eqv (Frac.ofInt 120 * (-(c6 * (Frac.ofInt 3 * m * d2 + d3))))
        (-(Frac.ofInt 20 * (Frac.ofInt 3 * m * d2 + d3))) := by
      have a1 := Frac.mul_neg_eqv (Frac.ofInt 120) (c6 * (Frac.ofInt 3 * m * d2 + d3))
      have a2 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c6 (Frac.ofInt 3 * m * d2 + d3)))
        (Frac.mul_eqv_congr h120c6 (Frac.eqv_refl (Frac.ofInt 3 * m * d2 + d3)))
      exact Frac.eqv_trans a1 (Frac.neg_eqv_congr a2)
    have s3 : Frac.eqv (Frac.ofInt 120 * (c120 * (Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5)))
        (Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5) := by
      have a1 := Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 120) c120 (Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5))
      exact Frac.eqv_trans a1 (Frac.eqv_trans (Frac.mul_eqv_congr h120c120 (Frac.eqv_refl _)) (Frac.one_mul_eqv _))
    exact Frac.eqv_trans s1 (Frac.add_eqv_congr s2 s3)
  exact frac_eqv_of_mul_pos_left (by decide) (Frac.eqv_trans hL (Frac.eqv_trans hNorm (Frac.eqv_symm hR)))

private theorem taylor_cos_eqv (m d : Frac) :
    let c2 := Frac.ofDyadic 1 2 (by decide)
    let c6 := Frac.ofDyadic 1 6 (by decide)
    let c8 := Frac.ofDyadic 1 8 (by decide)
    let c24 := Frac.ofDyadic 1 24 (by decide)
    let x := m + d
    let m2 := m * m
    let m3 := m2 * m
    let m4 := m2 * m2
    let d2 := d * d
    let d3 := d2 * d
    let d4 := d2 * d2
    let cosX := Frac.one - c2 * (x * x) + c24 * (x * x * x * x)
    let slope := -m + c6 * m3
    let const := Frac.one + c2 * m2 - c8 * m4
    let remC := -(c2 * d2) + c24 * (Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4)
    Frac.eqv (cosX - (slope * x + const)) remC := by
  intro c2 c6 c8 c24 x m2 m3 m4 d2 d3 d4 cosX slope const remC
  have hNorm := frac_eqv_of_norm m d beCos24Diff beCos24Rem cos24_norm_eq
  have h24c1 : Frac.eqv (Frac.ofInt 24 * Frac.one) (Frac.ofInt 24) := by
    simp [Frac.eqv, Frac.ofInt, Frac.one, Frac.mul_num, Frac.mul_den]
  have h24c2 : Frac.eqv (Frac.ofInt 24 * c2) (Frac.ofInt 12) := by
    simp [c2, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h24c6 : Frac.eqv (Frac.ofInt 24 * c6) (Frac.ofInt 4) := by
    simp [c6, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h24c8 : Frac.eqv (Frac.ofInt 24 * c8) (Frac.ofInt 3) := by
    simp [c8, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have h24c24 : Frac.eqv (Frac.ofInt 24 * c24) Frac.one := by
    simp [c24, Frac.eqv, Frac.ofInt, Frac.one, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
  have hL : Frac.eqv (Frac.ofInt 24 * (cosX - (slope * x + const))) (evalBE m d beCos24Diff) := by
    simp only [evalBE, beCos24Diff, beX, beM2, beM3, beM4]
    have hl1 : Frac.eqv (Frac.ofInt 24 * cosX)
        (Frac.ofInt 24 - Frac.ofInt 12 * (x * x) + (x * x * x * x)) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt 24) (Frac.one - c2 * (x * x)) (c24 * (x * x * x * x))
      have s2 := Frac.mul_sub_eqv (Frac.ofInt 24) Frac.one (c2 * (x * x))
      have s3 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) c2 (x * x)))
        (Frac.mul_eqv_congr h24c2 (Frac.eqv_refl (x * x)))
      have s4 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) c24 (x * x * x * x)))
        (Frac.eqv_trans (Frac.mul_eqv_congr h24c24 (Frac.eqv_refl (x * x * x * x))) (Frac.one_mul_eqv (x * x * x * x)))
      exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_trans s2 (Frac.sub_eqv_congr h24c1 s3)) s4)
    have hl2 : Frac.eqv (Frac.ofInt 24 * slope) (Frac.ofInt (-24) * m + Frac.ofInt 4 * m3) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt 24) (-m) (c6 * m3)
      have s2 : Frac.eqv (Frac.ofInt 24 * (-m)) (Frac.ofInt (-24) * m) := by
        simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.neg_num, Frac.neg_den, Int.mul_neg, Int.neg_mul]
      have s3 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) c6 m3))
        (Frac.mul_eqv_congr h24c6 (Frac.eqv_refl _))
      exact Frac.eqv_trans s1 (Frac.add_eqv_congr s2 s3)
    have hl3 : Frac.eqv (Frac.ofInt 24 * const) (Frac.ofInt 24 + Frac.ofInt 12 * m2 - Frac.ofInt 3 * m4) := by
      have s1 := Frac.mul_sub_eqv (Frac.ofInt 24) (Frac.one + c2 * m2) (c8 * m4)
      have s2 := Frac.mul_add_eqv (Frac.ofInt 24) Frac.one (c2 * m2)
      have s3 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) c2 m2))
        (Frac.mul_eqv_congr h24c2 (Frac.eqv_refl _))
      have s4 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) c8 m4))
        (Frac.mul_eqv_congr h24c8 (Frac.eqv_refl _))
      exact Frac.eqv_trans s1 (Frac.sub_eqv_congr (Frac.eqv_trans s2 (Frac.add_eqv_congr h24c1 s3)) s4)
    have hl4 : Frac.eqv (Frac.ofInt 24 * (slope * x + const))
        ((Frac.ofInt (-24) * m + Frac.ofInt 4 * m3) * x + (Frac.ofInt 24 + Frac.ofInt 12 * m2 - Frac.ofInt 3 * m4)) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt 24) (slope * x) const
      have s2 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) slope x))
        (Frac.mul_eqv_congr hl2 (Frac.eqv_refl x))
      exact Frac.eqv_trans s1 (Frac.add_eqv_congr s2 hl3)
    exact Frac.eqv_trans (Frac.mul_sub_eqv (Frac.ofInt 24) cosX (slope * x + const)) (Frac.sub_eqv_congr hl1 hl4)
  have hR : Frac.eqv (Frac.ofInt 24 * remC) (evalBE m d beCos24Rem) := by
    simp only [evalBE, beCos24Rem, beM2, beD2, beD3, beD4]
    have s1 := Frac.mul_add_eqv (Frac.ofInt 24) (-(c2 * d2)) (c24 * (Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4))
    have s2 : Frac.eqv (Frac.ofInt 24 * (-(c2 * d2))) (-(Frac.ofInt 12 * d2)) := by
      have a1 := Frac.mul_neg_eqv (Frac.ofInt 24) (c2 * d2)
      have a2 := Frac.eqv_trans (Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) c2 d2))
        (Frac.mul_eqv_congr h24c2 (Frac.eqv_refl _))
      exact Frac.eqv_trans a1 (Frac.neg_eqv_congr a2)
    have s3 : Frac.eqv (Frac.ofInt 24 * (c24 * (Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4)))
        (Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4) := by
      have a1 := Frac.eqv_symm (Frac.mul_assoc_eqv (Frac.ofInt 24) c24 (Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4))
      exact Frac.eqv_trans a1 (Frac.eqv_trans (Frac.mul_eqv_congr h24c24 (Frac.eqv_refl _)) (Frac.one_mul_eqv _))
    exact Frac.eqv_trans s1 (Frac.add_eqv_congr s2 s3)
  exact frac_eqv_of_mul_pos_left (by decide) (Frac.eqv_trans hL (Frac.eqv_trans hNorm (Frac.eqv_symm hR)))

private theorem finish_interval_of_rem_bounds {L Y E R remL : Frac}
    (hEq : Frac.eqv (Y - L) R) (hRL : -E ≤ R) (hRU : R ≤ E) (hLag : Frac.zero ≤ remL) :
    L - (E + remL) ≤ Y ∧ Y ≤ L + (E + remL) := by
  have hLo : -(E + remL) ≤ R := by
    have h0 : -remL ≤ Frac.zero := by
      have hn := Frac.neg_le_neg hLag
      simpa [Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.le_def] using hn
    have hAdd := Frac.add_le_add hRL h0
    have h1 := Frac.eqv_le_congr_left (Frac.eqv_symm (frac_neg_add_eqv E remL)) hAdd
    exact Frac.eqv_le_congr_right (Frac.add_zero_eqv R) h1
  have hHi : R ≤ E + remL := by
    have hAdd := Frac.add_le_add hRU hLag
    exact Frac.eqv_le_congr_left (Frac.add_zero_eqv R) hAdd
  have hYL := Frac.eqv_le_congr_right (Frac.eqv_symm (Frac.add_eqv_congr (Frac.eqv_refl L) hEq))
    (Frac.add_le_add (Frac.le_refl L) hLo)
  have hYL' : L - (E + remL) ≤ Y := by
    have hSub : Frac.eqv (L + (Y - L)) Y := by
      exact Frac.eqv_trans (Frac.add_comm_eqv L (Y - L)) (frac_sub_add_cancel_eqv Y L)
    exact Frac.eqv_le_congr_right hSub hYL
  have hYU := Frac.eqv_le_congr_left (Frac.eqv_symm (Frac.add_eqv_congr (Frac.eqv_refl L) hEq))
    (Frac.add_le_add (Frac.le_refl L) hHi)
  have hYU' : Y ≤ L + (E + remL) := by
    have hSub : Frac.eqv (L + (Y - L)) Y := by
      exact Frac.eqv_trans (Frac.add_comm_eqv L (Y - L)) (frac_sub_add_cancel_eqv Y L)
    exact Frac.eqv_le_congr_left hSub hYU
  exact ⟨hYL', hYU'⟩

def taylorSinFn (x : Frac) : Frac :=
  x - Frac.ofDyadic 1 6 (by decide) * (x * x * x) + Frac.ofDyadic 1 120 (by decide) * (x * x * x * x * x)

def taylorCosFn (x : Frac) : Frac :=
  Frac.one - Frac.ofDyadic 1 2 (by decide) * (x * x) + Frac.ofDyadic 1 24 (by decide) * (x * x * x * x)

def taylorTrigOracle : TrigOracle where
  sinFn := taylorSinFn
  cosFn := taylorCosFn
  sin_deg5_bound := by
    intro a b x hax hxb
    dsimp only
    let half := Frac.ofDyadic 1 2 (by decide)
    let m := half * (a + b)
    let h := half * (b - a)
    let d := x - m
    let am := fracAbs m
    let mx := fracMax (fracAbs a) (fracAbs b)
    let m2 := m * m
    let m3 := m2 * m
    let m4 := m2 * m2
    let m5 := m4 * m
    let h2 := h * h
    let h3 := h2 * h
    let h4 := h2 * h2
    let h5 := h4 * h
    let d2 := d * d
    let d3 := d2 * d
    let d4 := d2 * d2
    let d5 := d4 * d
    let mx7 := mx * mx * mx * mx * mx * mx * mx
    let c2 := Frac.ofDyadic 1 2 (by decide)
    let c3 := Frac.ofDyadic 1 3 (by decide)
    let c6 := Frac.ofDyadic 1 6 (by decide)
    let c24 := Frac.ofDyadic 1 24 (by decide)
    let c30 := Frac.ofDyadic 1 30 (by decide)
    let c120 := Frac.ofDyadic 1 120 (by decide)
    let slope := Frac.one - c2 * m2 + c24 * m4
    let const := c3 * m3 - c30 * m5
    let remCube := c6 * (Frac.ofInt 3 * am * h2 + h3)
    let remQuint := c120 * (Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3 + Frac.ofInt 5 * am * h4 + h5)
    let remLagr := Frac.ofDyadic 1 5040 (by decide) * mx7
    have hdBnd : -h ≤ d ∧ d ≤ h := frac_abs_sub_le_half hax hxb
    have hmBnd : -am ≤ m ∧ m ≤ am := ⟨neg_fracAbs_le m, le_fracAbs m⟩
    have hm2NN : Frac.zero ≤ m2 := by
      rw [Frac.nonneg_iff]; simp only [m2, Frac.mul_num]
      by_cases hn : 0 ≤ m.num
      · exact Int.mul_nonneg hn hn
      · have : 0 ≤ -m.num := by omega
        have p := Int.mul_nonneg this this
        rwa [Int.neg_mul, Int.mul_neg, Int.neg_neg] at p
    have hm2Bnd : -m2 ≤ m2 ∧ m2 ≤ m2 := ⟨frac_neg_self_le_pos hm2NN, Frac.le_refl m2⟩
    have hd2Bnd := Frac.mul_abs_bounds hdBnd.1 hdBnd.2 hdBnd.1 hdBnd.2
    have hd3Bnd := Frac.mul_abs_bounds hd2Bnd.1 hd2Bnd.2 hdBnd.1 hdBnd.2
    have hd4Bnd := Frac.mul_abs_bounds hd2Bnd.1 hd2Bnd.2 hd2Bnd.1 hd2Bnd.2
    have hd5Bnd := Frac.mul_abs_bounds hd4Bnd.1 hd4Bnd.2 hdBnd.1 hdBnd.2
    have hmd2 := Frac.mul_abs_bounds hmBnd.1 hmBnd.2 hd2Bnd.1 hd2Bnd.2
    have hm3 := Frac.mul_abs_bounds hm2Bnd.1 hm2Bnd.2 hmBnd.1 hmBnd.2
    have hm3d2 := Frac.mul_abs_bounds hm3.1 hm3.2 hd2Bnd.1 hd2Bnd.2
    have hm2d3 := Frac.mul_abs_bounds hm2Bnd.1 hm2Bnd.2 hd3Bnd.1 hd3Bnd.2
    have hmd4 := Frac.mul_abs_bounds hmBnd.1 hmBnd.2 hd4Bnd.1 hd4Bnd.2
    -- Scale and match term shapes cleanly
    have h3md2 := frac_mul_abs_scale (c := Frac.ofInt 3) (by simp [Frac.nonneg_iff, Frac.ofInt]) hmd2.1 hmd2.2
    have h3md2' : -(Frac.ofInt 3 * am * h2) ≤ Frac.ofInt 3 * m * d2 ∧ Frac.ofInt 3 * m * d2 ≤ Frac.ofInt 3 * am * h2 := by
      have eqE : Frac.eqv (Frac.ofInt 3 * (am * h2)) (Frac.ofInt 3 * am * h2) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      have eqA : Frac.eqv (Frac.ofInt 3 * (m * d2)) (Frac.ofInt 3 * m * d2) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      exact ⟨Frac.eqv_le_congr_right eqA (Frac.eqv_le_congr_left (frac_neg_eqv_congr eqE) h3md2.1),
             Frac.eqv_le_congr_right eqE (Frac.eqv_le_congr_left eqA h3md2.2)⟩
    have hCubS := Frac.add_le_add h3md2'.1 hd3Bnd.1
    have hCubU := Frac.add_le_add h3md2'.2 hd3Bnd.2
    have hCubNeg := frac_mul_abs_scale (c := c6) (by simp [c6, Frac.nonneg_iff, Frac.ofDyadic])
      (Frac.eqv_le_congr_left (Frac.eqv_symm (frac_neg_add_eqv _ _)) hCubS) hCubU
    have hCubNeg' : -remCube ≤ -(c6 * (Frac.ofInt 3 * m * d2 + d3)) ∧ -(c6 * (Frac.ofInt 3 * m * d2 + d3)) ≤ remCube :=
      ⟨Frac.neg_le_neg hCubNeg.2, Frac.eqv_le_congr_right (frac_neg_neg_eqv remCube) (Frac.neg_le_neg hCubNeg.1)⟩
    have h10m3d2 := frac_mul_abs_scale (c := Frac.ofInt 10) (by simp [Frac.nonneg_iff, Frac.ofInt]) hm3d2.1 hm3d2.2
    have h10m3d2' : -(Frac.ofInt 10 * am * m2 * h2) ≤ Frac.ofInt 10 * m3 * d2 ∧ Frac.ofInt 10 * m3 * d2 ≤ Frac.ofInt 10 * am * m2 * h2 := by
      have eqE : Frac.eqv (Frac.ofInt 10 * (m2 * am * h2)) (Frac.ofInt 10 * am * m2 * h2) := by
        simp only [Frac.eqv, Frac.mul_num, Frac.mul_den]; ac_rfl
      have eqA : Frac.eqv (Frac.ofInt 10 * (m3 * d2)) (Frac.ofInt 10 * m3 * d2) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      exact ⟨Frac.eqv_le_congr_right eqA (Frac.eqv_le_congr_left (frac_neg_eqv_congr eqE) h10m3d2.1),
             Frac.eqv_le_congr_right eqE (Frac.eqv_le_congr_left eqA h10m3d2.2)⟩
    have h10m2d3 := frac_mul_abs_scale (c := Frac.ofInt 10) (by simp [Frac.nonneg_iff, Frac.ofInt]) hm2d3.1 hm2d3.2
    have h10m2d3' : -(Frac.ofInt 10 * m2 * h3) ≤ Frac.ofInt 10 * m2 * d3 ∧ Frac.ofInt 10 * m2 * d3 ≤ Frac.ofInt 10 * m2 * h3 := by
      have eqE : Frac.eqv (Frac.ofInt 10 * (m2 * h3)) (Frac.ofInt 10 * m2 * h3) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      have eqA : Frac.eqv (Frac.ofInt 10 * (m2 * d3)) (Frac.ofInt 10 * m2 * d3) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      exact ⟨Frac.eqv_le_congr_right eqA (Frac.eqv_le_congr_left (frac_neg_eqv_congr eqE) h10m2d3.1),
             Frac.eqv_le_congr_right eqE (Frac.eqv_le_congr_left eqA h10m2d3.2)⟩
    have h5md4 := frac_mul_abs_scale (c := Frac.ofInt 5) (by simp [Frac.nonneg_iff, Frac.ofInt]) hmd4.1 hmd4.2
    have h5md4' : -(Frac.ofInt 5 * am * h4) ≤ Frac.ofInt 5 * m * d4 ∧ Frac.ofInt 5 * m * d4 ≤ Frac.ofInt 5 * am * h4 := by
      have eqE : Frac.eqv (Frac.ofInt 5 * (am * h4)) (Frac.ofInt 5 * am * h4) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      have eqA : Frac.eqv (Frac.ofInt 5 * (m * d4)) (Frac.ofInt 5 * m * d4) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      exact ⟨Frac.eqv_le_congr_right eqA (Frac.eqv_le_congr_left (frac_neg_eqv_congr eqE) h5md4.1),
             Frac.eqv_le_congr_right eqE (Frac.eqv_le_congr_left eqA h5md4.2)⟩
    have hQ1L := Frac.add_le_add h10m3d2'.1 h10m2d3'.1
    have hQ2L := Frac.add_le_add hQ1L h5md4'.1
    have hQ3L := Frac.add_le_add hQ2L hd5Bnd.1
    have hQL : -(Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3 + Frac.ofInt 5 * am * h4 + h5) ≤
        Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5 := by
      have eqN : Frac.eqv ((-(Frac.ofInt 10 * am * m2 * h2) + -(Frac.ofInt 10 * m2 * h3)) + -(Frac.ofInt 5 * am * h4) + -h5)
          (-(Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3 + Frac.ofInt 5 * am * h4 + h5)) := by
        have n1 := frac_neg_add_eqv (Frac.ofInt 10 * am * m2 * h2) (Frac.ofInt 10 * m2 * h3)
        have n2 := frac_neg_add_eqv (Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3) (Frac.ofInt 5 * am * h4)
        have n3 := frac_neg_add_eqv (Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3 + Frac.ofInt 5 * am * h4) h5
        have c1 := Frac.add_eqv_congr (Frac.eqv_symm n1) (Frac.eqv_refl (-(Frac.ofInt 5 * am * h4)))
        have c2 := Frac.add_eqv_congr (Frac.eqv_trans c1 (Frac.eqv_symm n2)) (Frac.eqv_refl (-h5))
        exact Frac.eqv_trans c2 (Frac.eqv_symm n3)
      exact Frac.eqv_le_congr_left eqN hQ3L
    have hQU : Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5 ≤
        Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3 + Frac.ofInt 5 * am * h4 + h5 :=
      Frac.add_le_add (Frac.add_le_add (Frac.add_le_add h10m3d2'.2 h10m2d3'.2) h5md4'.2) hd5Bnd.2
    have hQPos := frac_mul_abs_scale (c := c120) (by simp [c120, Frac.nonneg_iff, Frac.ofDyadic]) hQL hQU
    have hRL : -(remCube + remQuint) ≤
        -(c6 * (Frac.ofInt 3 * m * d2 + d3)) + c120 * (Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5) :=
      Frac.eqv_le_congr_left (Frac.eqv_symm (frac_neg_add_eqv _ _)) (Frac.add_le_add hCubNeg'.1 hQPos.1)
    have hRU : -(c6 * (Frac.ofInt 3 * m * d2 + d3)) + c120 * (Frac.ofInt 10 * m3 * d2 + Frac.ofInt 10 * m2 * d3 + Frac.ofInt 5 * m * d4 + d5) ≤
        remCube + remQuint := Frac.add_le_add hCubNeg'.2 hQPos.2
    have hMxNN : Frac.zero ≤ mx := fracMax_nonneg (fracAbs_nonneg a)
    have hLagNN : Frac.zero ≤ remLagr :=
      frac_nonneg_mul (by simp [Frac.nonneg_iff, Frac.ofDyadic])
        (frac_nonneg_mul (frac_nonneg_mul (frac_nonneg_mul (frac_nonneg_mul (frac_nonneg_mul (frac_nonneg_mul hMxNN hMxNN) hMxNN) hMxNN) hMxNN) hMxNN) hMxNN)
    have hEqMD := taylor_sin_eqv m d
    have hEqX : Frac.eqv x (m + d) := Frac.eqv_symm (Frac.eqv_trans (Frac.add_comm_eqv m d) (frac_sub_add_cancel_eqv x m))
    have hEqY : Frac.eqv (taylorSinFn x - (slope * x + const))
        (taylorSinFn (m + d) - (slope * (m + d) + const)) := by
      have sX : Frac.eqv (taylorSinFn x) (taylorSinFn (m + d)) := by
        have p3 := Frac.mul_eqv_congr (Frac.mul_eqv_congr hEqX hEqX) hEqX
        have p5 := Frac.mul_eqv_congr (Frac.mul_eqv_congr p3 hEqX) hEqX
        exact Frac.add_eqv_congr (Frac.sub_eqv_congr hEqX (Frac.mul_eqv_congr (Frac.eqv_refl _) p3))
          (Frac.mul_eqv_congr (Frac.eqv_refl _) p5)
      exact Frac.sub_eqv_congr sX (Frac.add_eqv_congr (Frac.mul_eqv_congr (Frac.eqv_refl slope) hEqX) (Frac.eqv_refl const))
    exact finish_interval_of_rem_bounds (Frac.eqv_trans hEqY hEqMD) hRL hRU hLagNN
  cos_deg4_bound := by
    intro a b x hax hxb
    dsimp only
    let half := Frac.ofDyadic 1 2 (by decide)
    let m := half * (a + b)
    let h := half * (b - a)
    let d := x - m
    let am := fracAbs m
    let mx := fracMax (fracAbs a) (fracAbs b)
    let m2 := m * m
    let m3 := m2 * m
    let m4 := m2 * m2
    let h2 := h * h
    let h3 := h2 * h
    let h4 := h2 * h2
    let d2 := d * d
    let d3 := d2 * d
    let d4 := d2 * d2
    let mx6 := mx * mx * mx * mx * mx * mx
    let c2 := Frac.ofDyadic 1 2 (by decide)
    let c6 := Frac.ofDyadic 1 6 (by decide)
    let c8 := Frac.ofDyadic 1 8 (by decide)
    let c24 := Frac.ofDyadic 1 24 (by decide)
    let slope := -m + c6 * m3
    let const := Frac.one + c2 * m2 - c8 * m4
    let remSq := c2 * h2
    let remQuart := c24 * (Frac.ofInt 6 * m2 * h2 + Frac.ofInt 4 * am * h3 + h4)
    let remLagr := Frac.ofDyadic 1 720 (by decide) * mx6
    have hdBnd : -h ≤ d ∧ d ≤ h := frac_abs_sub_le_half hax hxb
    have hmBnd : -am ≤ m ∧ m ≤ am := ⟨neg_fracAbs_le m, le_fracAbs m⟩
    have hm2NN : Frac.zero ≤ m2 := by
      rw [Frac.nonneg_iff]; simp only [m2, Frac.mul_num]
      by_cases hn : 0 ≤ m.num
      · exact Int.mul_nonneg hn hn
      · have : 0 ≤ -m.num := by omega
        have p := Int.mul_nonneg this this
        rwa [Int.neg_mul, Int.mul_neg, Int.neg_neg] at p
    have hm2Bnd : -m2 ≤ m2 ∧ m2 ≤ m2 := ⟨frac_neg_self_le_pos hm2NN, Frac.le_refl m2⟩
    have hd2Bnd := Frac.mul_abs_bounds hdBnd.1 hdBnd.2 hdBnd.1 hdBnd.2
    have hd3Bnd := Frac.mul_abs_bounds hd2Bnd.1 hd2Bnd.2 hdBnd.1 hdBnd.2
    have hd4Bnd := Frac.mul_abs_bounds hd2Bnd.1 hd2Bnd.2 hd2Bnd.1 hd2Bnd.2
    have hm2d2 := Frac.mul_abs_bounds hm2Bnd.1 hm2Bnd.2 hd2Bnd.1 hd2Bnd.2
    have hmd3 := Frac.mul_abs_bounds hmBnd.1 hmBnd.2 hd3Bnd.1 hd3Bnd.2
    have hSqPos := frac_mul_abs_scale (c := c2) (by simp [c2, Frac.nonneg_iff, Frac.ofDyadic]) hd2Bnd.1 hd2Bnd.2
    have hSqNeg : -remSq ≤ -(c2 * d2) ∧ -(c2 * d2) ≤ remSq :=
      ⟨Frac.neg_le_neg hSqPos.2, Frac.eqv_le_congr_right (frac_neg_neg_eqv remSq) (Frac.neg_le_neg hSqPos.1)⟩
    have h6m2d2 := frac_mul_abs_scale (c := Frac.ofInt 6) (by simp [Frac.nonneg_iff, Frac.ofInt]) hm2d2.1 hm2d2.2
    have h6m2d2' : -(Frac.ofInt 6 * m2 * h2) ≤ Frac.ofInt 6 * m2 * d2 ∧ Frac.ofInt 6 * m2 * d2 ≤ Frac.ofInt 6 * m2 * h2 := by
      have eqE : Frac.eqv (Frac.ofInt 6 * (m2 * h2)) (Frac.ofInt 6 * m2 * h2) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      have eqA : Frac.eqv (Frac.ofInt 6 * (m2 * d2)) (Frac.ofInt 6 * m2 * d2) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      exact ⟨Frac.eqv_le_congr_right eqA (Frac.eqv_le_congr_left (frac_neg_eqv_congr eqE) h6m2d2.1),
             Frac.eqv_le_congr_right eqE (Frac.eqv_le_congr_left eqA h6m2d2.2)⟩
    have h4md3 := frac_mul_abs_scale (c := Frac.ofInt 4) (by simp [Frac.nonneg_iff, Frac.ofInt]) hmd3.1 hmd3.2
    have h4md3' : -(Frac.ofInt 4 * am * h3) ≤ Frac.ofInt 4 * m * d3 ∧ Frac.ofInt 4 * m * d3 ≤ Frac.ofInt 4 * am * h3 := by
      have eqE : Frac.eqv (Frac.ofInt 4 * (am * h3)) (Frac.ofInt 4 * am * h3) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      have eqA : Frac.eqv (Frac.ofInt 4 * (m * d3)) (Frac.ofInt 4 * m * d3) := Frac.eqv_symm (Frac.mul_assoc_eqv _ _ _)
      exact ⟨Frac.eqv_le_congr_right eqA (Frac.eqv_le_congr_left (frac_neg_eqv_congr eqE) h4md3.1),
             Frac.eqv_le_congr_right eqE (Frac.eqv_le_congr_left eqA h4md3.2)⟩
    have hQ1L := Frac.add_le_add h6m2d2'.1 h4md3'.1
    have hQ2L := Frac.add_le_add hQ1L hd4Bnd.1
    have hQL : -(Frac.ofInt 6 * m2 * h2 + Frac.ofInt 4 * am * h3 + h4) ≤ Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4 := by
      have eqN : Frac.eqv ((-(Frac.ofInt 6 * m2 * h2) + -(Frac.ofInt 4 * am * h3)) + -h4)
          (-(Frac.ofInt 6 * m2 * h2 + Frac.ofInt 4 * am * h3 + h4)) := by
        have n1 := frac_neg_add_eqv (Frac.ofInt 6 * m2 * h2) (Frac.ofInt 4 * am * h3)
        have n2 := frac_neg_add_eqv (Frac.ofInt 6 * m2 * h2 + Frac.ofInt 4 * am * h3) h4
        exact Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_symm n1) (Frac.eqv_refl _)) (Frac.eqv_symm n2)
      exact Frac.eqv_le_congr_left eqN hQ2L
    have hQU : Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4 ≤ Frac.ofInt 6 * m2 * h2 + Frac.ofInt 4 * am * h3 + h4 :=
      Frac.add_le_add (Frac.add_le_add h6m2d2'.2 h4md3'.2) hd4Bnd.2
    have hQPos := frac_mul_abs_scale (c := c24) (by simp [c24, Frac.nonneg_iff, Frac.ofDyadic]) hQL hQU
    have hRL : -(remSq + remQuart) ≤ -(c2 * d2) + c24 * (Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4) :=
      Frac.eqv_le_congr_left (Frac.eqv_symm (frac_neg_add_eqv _ _)) (Frac.add_le_add hSqNeg.1 hQPos.1)
    have hRU : -(c2 * d2) + c24 * (Frac.ofInt 6 * m2 * d2 + Frac.ofInt 4 * m * d3 + d4) ≤ remSq + remQuart :=
      Frac.add_le_add hSqNeg.2 hQPos.2
    have hMxNN : Frac.zero ≤ mx := fracMax_nonneg (fracAbs_nonneg a)
    have hLagNN : Frac.zero ≤ remLagr :=
      frac_nonneg_mul (by simp [Frac.nonneg_iff, Frac.ofDyadic]) (frac_nonneg_mul (frac_nonneg_mul (frac_nonneg_mul (frac_nonneg_mul (frac_nonneg_mul hMxNN hMxNN) hMxNN) hMxNN) hMxNN) hMxNN)
    have hEqMD := taylor_cos_eqv m d
    have hEqX : Frac.eqv x (m + d) := Frac.eqv_symm (Frac.eqv_trans (Frac.add_comm_eqv m d) (frac_sub_add_cancel_eqv x m))
    have hEqY : Frac.eqv (taylorCosFn x - (slope * x + const))
        (taylorCosFn (m + d) - (slope * (m + d) + const)) := by
      have sY : Frac.eqv (taylorCosFn x) (taylorCosFn (m + d)) := by
        have p2 := Frac.mul_eqv_congr hEqX hEqX
        have p3 := Frac.mul_eqv_congr p2 hEqX
        have p4 := Frac.mul_eqv_congr p3 hEqX
        exact Frac.add_eqv_congr (Frac.sub_eqv_congr (Frac.eqv_refl Frac.one) (Frac.mul_eqv_congr (Frac.eqv_refl _) p2))
          (Frac.mul_eqv_congr (Frac.eqv_refl _) p4)
      exact Frac.sub_eqv_congr sY (Frac.add_eqv_congr (Frac.mul_eqv_congr (Frac.eqv_refl slope) hEqX) (Frac.eqv_refl const))
    exact finish_interval_of_rem_bounds (Frac.eqv_trans hEqY hEqMD) hRL hRU hLagNN

theorem trigOracle_nonempty : Nonempty TrigOracle := ⟨taylorTrigOracle⟩

end ConcreteTrigOracle

/--
  Dyadic affine dynamics enclosure contract:
  For state `x` and next state `y = f_plant(x, pi(x))`, expresses that on every coordinate `k`:
  `(A_f[k] · x + b_f[k] - e_f[k]) / D_dyn ≤ y_k ≤ (A_f[k] · x + b_f[k] + e_f[k]) / D_dyn`.
-/
def DynEnclosed (A_f : List (List Int)) (b_f e_f : List Int) (D_dyn : Int)
    (x y : List Frac) : Prop :=
  y.length = A_f.length ∧ A_f.length = b_f.length ∧ b_f.length = e_f.length ∧
  ∀ (k : Nat), k < y.length →
    let row := A_f.getD k []
    let bk := b_f.getD k 0
    let ek := e_f.getD k 0
    let lin := dotIntFrac row x + Frac.ofInt bk
    0 ≤ ek ∧
    lin - Frac.ofInt ek ≤ Frac.ofInt D_dyn * y.getD k Frac.zero ∧
    Frac.ofInt D_dyn * y.getD k Frac.zero ≤ lin + Frac.ofInt ek

theorem dynEnclosed_dot_ub {A_hi : List Int} {A_f : List (List Int)} {b_f e_f : List Int}
    {D_dyn : Int} {x y : List Frac}
    (hLen : A_hi.length = y.length)
    (hDyn : DynEnclosed A_f b_f e_f D_dyn x y) :
    Frac.ofInt D_dyn * dotIntFrac A_hi y ≤
      dotIntFrac (sumWeightedRows A_hi A_f) x + Frac.ofInt (dotIntInt A_hi b_f + absDotInt A_hi e_f) := by
  rcases hDyn with ⟨hYAf, hAfB, hBE, hCoord⟩
  have hAux : ∀ (A : List Int) (ys : List Frac) (A_f' : List (List Int)) (b_f' e_f' : List Int),
      A.length = ys.length → ys.length = A_f'.length → A_f'.length = b_f'.length → b_f'.length = e_f'.length →
      (∀ k, k < ys.length →
        let row := A_f'.getD k []
        let bk := b_f'.getD k 0
        let ek := e_f'.getD k 0
        let lin := dotIntFrac row x + Frac.ofInt bk
        0 ≤ ek ∧ lin - Frac.ofInt ek ≤ Frac.ofInt D_dyn * ys.getD k Frac.zero ∧
          Frac.ofInt D_dyn * ys.getD k Frac.zero ≤ lin + Frac.ofInt ek) →
      Frac.ofInt D_dyn * dotIntFrac A ys ≤
        dotIntFrac (sumWeightedRows A A_f') x + Frac.ofInt (dotIntInt A b_f' + absDotInt A e_f') := by
    intro A
    induction A with
    | nil =>
      intro ys A_f' b_f' e_f' h1 h2 _ _ _
      cases ys with | cons _ _ => simp at h1 | nil =>
      cases A_f' with | cons _ _ => simp at h2 | nil =>
      simp [dotIntFrac, sumWeightedRows, dotIntInt, absDotInt, Frac.le_def, Frac.ofInt, Frac.zero, Frac.mul_num, Frac.add_num]
    | cons a as ih =>
      intro ys A_f' b_f' e_f' h1 h2 h3 h4 hc
      cases ys with | nil => simp at h1 | cons y0 ys' =>
      cases A_f' with | nil => simp at h2 | cons r0 rows' =>
      cases b_f' with | nil => simp at h3 | cons b0 bs' =>
      cases e_f' with | nil => simp at h4 | cons e0 es' =>
        have hc0 := hc 0 (by simp)
        simp only [List.getD, List.getElem?_cons_zero, Option.getD_some] at hc0
        have hcRest : ∀ k, k < ys'.length →
            let row := rows'.getD k []
            let bk := bs'.getD k 0
            let ek := es'.getD k 0
            let lin := dotIntFrac row x + Frac.ofInt bk
            0 ≤ ek ∧ lin - Frac.ofInt ek ≤ Frac.ofInt D_dyn * ys'.getD k Frac.zero ∧
              Frac.ofInt D_dyn * ys'.getD k Frac.zero ≤ lin + Frac.ofInt ek := by
          intro k hk
          have h := hc (k + 1) (Nat.succ_lt_succ hk)
          simpa [List.getD] using h
        have hrec := ih ys' rows' bs' es' (by simp at h1; exact h1) (by simp at h2; exact h2)
          (by simp at h3; exact h3) (by simp at h4; exact h4) hcRest
        have hterm : Frac.ofInt D_dyn * (Frac.ofInt a * y0) ≤
            Frac.ofInt a * dotIntFrac r0 x + Frac.ofInt (a * b0 + absInt a * e0) := by
          by_cases ha : 0 ≤ a
          · have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt a) (by simp [Frac.ofInt]; exact ha) hc0.2.2
            have hL : Frac.eqv (Frac.ofInt a * (Frac.ofInt D_dyn * y0)) (Frac.ofInt D_dyn * (Frac.ofInt a * y0)) := by
              simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
            have hR : Frac.eqv (Frac.ofInt a * ((dotIntFrac r0 x + Frac.ofInt b0) + Frac.ofInt e0))
                (Frac.ofInt a * dotIntFrac r0 x + Frac.ofInt (a * b0 + absInt a * e0)) := by
              have habs : absInt a = a := by simp [absInt, ha]
              rw [habs]
              simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den,
                         Int.one_mul, Int.mul_one, Int.mul_add, Int.add_mul]
              ac_rfl
            exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hm)
          · have hna : 0 ≤ -a := by omega
            have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (-a)) (by simp only [Frac.ofInt]; exact hna) hc0.2.1
            have hneg := Frac.neg_le_neg hm
            have hL : Frac.eqv (-(Frac.ofInt (-a) * (Frac.ofInt D_dyn * y0))) (Frac.ofInt D_dyn * (Frac.ofInt a * y0)) := by
              simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den, Int.one_mul,
                         Int.neg_mul, Int.neg_neg]
              ac_rfl
            have hR : Frac.eqv (-(Frac.ofInt (-a) * ((dotIntFrac r0 x + Frac.ofInt b0) - Frac.ofInt e0)))
                (Frac.ofInt a * dotIntFrac r0 x + Frac.ofInt (a * b0 + absInt a * e0)) := by
              have habs : absInt a = -a := by simp [absInt, ha]
              rw [habs]
              simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.sub_num, Frac.sub_den,
                         Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
              simp only [Int.mul_add, Int.add_mul, Int.neg_mul, Int.mul_neg, Int.neg_add, Int.neg_neg]
              ac_rfl
            exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hneg)
        have hsum := Frac.add_le_add hterm hrec
        have hSumL : Frac.eqv (Frac.ofInt D_dyn * (Frac.ofInt a * y0) + Frac.ofInt D_dyn * dotIntFrac as ys')
            (Frac.ofInt D_dyn * (Frac.ofInt a * y0 + dotIntFrac as ys')) :=
          Frac.eqv_symm (Frac.mul_add_eqv (Frac.ofInt D_dyn) (Frac.ofInt a * y0) (dotIntFrac as ys'))
        have hDotAdd := dotIntFrac_addScaledVec a r0 (sumWeightedRows as rows') x
        have hSumR : Frac.eqv ((Frac.ofInt a * dotIntFrac r0 x + Frac.ofInt (a * b0 + absInt a * e0)) +
              (dotIntFrac (sumWeightedRows as rows') x + Frac.ofInt (dotIntInt as bs' + absDotInt as es')))
            (dotIntFrac (addScaledVec a r0 (sumWeightedRows as rows')) x +
              Frac.ofInt (a * b0 + dotIntInt as bs' + (absInt a * e0 + absDotInt as es'))) := by
          have hI : Frac.eqv (Frac.ofInt (a * b0 + absInt a * e0) + Frac.ofInt (dotIntInt as bs' + absDotInt as es'))
              (Frac.ofInt (a * b0 + dotIntInt as bs' + (absInt a * e0 + absDotInt as es'))) := by
            simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den]; omega
          have hr : Frac.eqv ((Frac.ofInt a * dotIntFrac r0 x + Frac.ofInt (a * b0 + absInt a * e0)) +
                (dotIntFrac (sumWeightedRows as rows') x + Frac.ofInt (dotIntInt as bs' + absDotInt as es')))
              ((Frac.ofInt a * dotIntFrac r0 x + dotIntFrac (sumWeightedRows as rows') x) +
                (Frac.ofInt (a * b0 + absInt a * e0) + Frac.ofInt (dotIntInt as bs' + absDotInt as es'))) := by
            simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]; ac_rfl
          have hMid := Frac.add_eqv_congr (Frac.eqv_symm hDotAdd) hI
          exact Frac.eqv_trans hr hMid
        simp only [dotIntFrac, sumWeightedRows, dotIntInt, absDotInt]
        exact Frac.eqv_le_congr_right hSumR (Frac.eqv_le_congr_left hSumL hsum)
  exact hAux A_hi y A_f b_f e_f hLen hYAf hAfB hBE hCoord

theorem dynEnclosed_inBoxList {A_f : List (List Int)} {b_f e_f xLo xHi yLo yHi : List Int}
    {B_work : Nat} {D_dyn : Int} (hDd : 0 < D_dyn)
    {x y : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (hDyn : DynEnclosed A_f b_f e_f D_dyn x y)
    (hyLenLo : yLo.length = y.length) (hyLenHi : yHi.length = y.length)
    (hok : ∀ (k : Nat), k < y.length →
      let row := A_f.getD k []
      let bk := b_f.getD k 0
      let ek := e_f.getD k 0
      let D_b := pow2Int B_work
      row.length = xLo.length ∧
      yLo.getD k 0 * D_dyn ≤ minLinearSum row xLo xHi + (bk - ek) * D_b ∧
      maxLinearSum row xLo xHi + (bk + ek) * D_b ≤ yHi.getD k 0 * D_dyn) :
    inBoxList y yLo yHi (pow2Int B_work) (pow2Int_pos B_work) := by
  let D_b := pow2Int B_work
  have hDb := pow2Int_pos B_work
  have hxLen := inBoxList_length_lo hx
  rcases hDyn with ⟨_, _, _, hCoord⟩
  refine inBoxList_of_getD hDb hyLenLo.symm hyLenHi.symm ?_
  intro k hk
  have hkC := hCoord k hk
  have hkOk := hok k hk
  have hRowLen : (A_f.getD k []).length = x.length := hkOk.1.trans hxLen.symm
  have hmin := minLinearSum_sound hDb hx hRowLen
  have hmax := maxLinearSum_sound hDb hx hRowLen
  let yk := y.getD k Frac.zero
  let row := A_f.getD k []
  let bk := b_f.getD k 0
  let ek := e_f.getD k 0
  constructor
  · have hstep1 : Frac.ofDyadic (yLo.getD k 0 * D_dyn) D_b hDb ≤
        Frac.ofDyadic (minLinearSum row xLo xHi + (bk - ek) * D_b) D_b hDb := by
      simp only [Frac.le_def, Frac.ofDyadic]; exact Int.mul_le_mul_of_nonneg_right hkOk.2.1 (Int.le_of_lt hDb)
    have hstep2 : Frac.ofDyadic (minLinearSum row xLo xHi + (bk - ek) * D_b) D_b hDb ≤
        dotIntFrac row x + Frac.ofInt bk - Frac.ofInt ek := by
      have heq : Frac.eqv (Frac.ofDyadic (minLinearSum row xLo xHi + (bk - ek) * D_b) D_b hDb)
          (Frac.ofDyadic (minLinearSum row xLo xHi) D_b hDb + Frac.ofInt (bk - ek)) := by
        simp [Frac.eqv, Frac.ofDyadic, Frac.ofInt, Frac.add_num, Frac.add_den]
      have had := Frac.add_le_add hmin (Frac.le_refl (Frac.ofInt (bk - ek)))
      have heq2 : Frac.eqv (dotIntFrac row x + Frac.ofInt (bk - ek)) (dotIntFrac row x + Frac.ofInt bk - Frac.ofInt ek) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Frac.sub_num, Frac.sub_den, Int.mul_one,
                   Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul]
        ac_rfl
      exact Frac.eqv_le_congr_right heq2 (Frac.eqv_le_congr_left (Frac.eqv_symm heq) had)
    have hcomb := Frac.le_trans (Frac.le_trans hstep1 hstep2) hkC.2.1
    simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at hcomb ⊢
    have hcomb' : (yLo.getD k 0 * (y.getD k Frac.zero).den) * D_dyn ≤ ((y.getD k Frac.zero).num * D_b) * D_dyn := by
      have e1 : yLo.getD k 0 * (y.getD k Frac.zero).den * D_dyn = yLo.getD k 0 * D_dyn * (y.getD k Frac.zero).den := by ac_rfl
      have e2 : (y.getD k Frac.zero).num * D_b * D_dyn = D_dyn * (y.getD k Frac.zero).num * D_b := by ac_rfl
      rw [e1, e2]
      exact hcomb
    exact Int.le_of_mul_le_mul_right hcomb' hDd
  · have hstep1 : dotIntFrac row x + Frac.ofInt bk + Frac.ofInt ek ≤
        Frac.ofDyadic (maxLinearSum row xLo xHi + (bk + ek) * D_b) D_b hDb := by
      have had := Frac.add_le_add hmax (Frac.le_refl (Frac.ofInt (bk + ek)))
      have heq1 : Frac.eqv (dotIntFrac row x + Frac.ofInt bk + Frac.ofInt ek) (dotIntFrac row x + Frac.ofInt (bk + ek)) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Int.mul_one, Int.add_mul]
        ac_rfl
      have heq2 : Frac.eqv (Frac.ofDyadic (maxLinearSum row xLo xHi) D_b hDb + Frac.ofInt (bk + ek))
          (Frac.ofDyadic (maxLinearSum row xLo xHi + (bk + ek) * D_b) D_b hDb) := by
        simp [Frac.eqv, Frac.ofDyadic, Frac.ofInt, Frac.add_num, Frac.add_den]
      exact Frac.eqv_le_congr_right heq2 (Frac.eqv_le_congr_left (Frac.eqv_symm heq1) had)
    have hstep2 : Frac.ofDyadic (maxLinearSum row xLo xHi + (bk + ek) * D_b) D_b hDb ≤
        Frac.ofDyadic (yHi.getD k 0 * D_dyn) D_b hDb := by
      simp only [Frac.le_def, Frac.ofDyadic]; exact Int.mul_le_mul_of_nonneg_right hkOk.2.2 (Int.le_of_lt hDb)
    have hcomb := Frac.le_trans (Frac.le_trans hkC.2.2 hstep1) hstep2
    simp only [Frac.le_def, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul] at hcomb ⊢
    have hcomb' : ((y.getD k Frac.zero).num * D_b) * D_dyn ≤ (yHi.getD k 0 * (y.getD k Frac.zero).den) * D_dyn := by
      have e1 : (y.getD k Frac.zero).num * D_b * D_dyn = D_dyn * (y.getD k Frac.zero).num * D_b := by ac_rfl
      have e2 : yHi.getD k 0 * (y.getD k Frac.zero).den * D_dyn = yHi.getD k 0 * D_dyn * (y.getD k Frac.zero).den := by ac_rfl
      rw [e1, e2]
      exact hcomb
    exact Int.le_of_mul_le_mul_right hcomb' hDd

/-! ## Coupled Cell Certificate & Soundness Theorem -/

def checkDynYBoxAux (xLo xHi : List Int) (D_b D_dyn : Int) :
    List (List Int) → List Int → List Int → List Int → List Int → Bool
  | [], [], [], [], [] => true
  | row :: rows, bk :: bks, ek :: eks, yl :: yls, yh :: yhs =>
      (row.length == xLo.length) && (0 ≤ ek) &&
      (yl * D_dyn ≤ minLinearSum row xLo xHi + (bk - ek) * D_b) &&
      (maxLinearSum row xLo xHi + (bk + ek) * D_b ≤ yh * D_dyn) &&
      checkDynYBoxAux xLo xHi D_b D_dyn rows bks eks yls yhs
  | _, _, _, _, _ => false

theorem checkDynYBoxAux_sound {xLo xHi : List Int} {D_b D_dyn : Int}
    {A_f : List (List Int)} {b_f e_f yLo yHi : List Int}
    (hok : checkDynYBoxAux xLo xHi D_b D_dyn A_f b_f e_f yLo yHi = true) :
    yLo.length = A_f.length ∧ yHi.length = A_f.length ∧
    ∀ k, k < A_f.length →
      let row := A_f.getD k []
      let bk := b_f.getD k 0
      let ek := e_f.getD k 0
      row.length = xLo.length ∧
      yLo.getD k 0 * D_dyn ≤ minLinearSum row xLo xHi + (bk - ek) * D_b ∧
      maxLinearSum row xLo xHi + (bk + ek) * D_b ≤ yHi.getD k 0 * D_dyn := by
  induction A_f generalizing b_f e_f yLo yHi with
  | nil =>
    cases b_f with | cons _ _ => simp [checkDynYBoxAux] at hok | nil =>
    cases e_f with | cons _ _ => simp [checkDynYBoxAux] at hok | nil =>
    cases yLo with | cons _ _ => simp [checkDynYBoxAux] at hok | nil =>
    cases yHi with | cons _ _ => simp [checkDynYBoxAux] at hok | nil =>
      exact ⟨rfl, rfl, fun k hk => by cases hk⟩
  | cons r rs ih =>
    cases b_f with | nil => simp [checkDynYBoxAux] at hok | cons b0 bs =>
    cases e_f with | nil => simp [checkDynYBoxAux] at hok | cons e0 es =>
    cases yLo with | nil => simp [checkDynYBoxAux] at hok | cons yl yls =>
    cases yHi with | nil => simp [checkDynYBoxAux] at hok | cons yh yhs =>
      simp only [checkDynYBoxAux, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
      rcases hok with ⟨⟨⟨⟨hLen, _⟩, hLo⟩, hHi⟩, hrest⟩
      have hrec := ih hrest
      refine ⟨congrArg Nat.succ hrec.1, congrArg Nat.succ hrec.2.1, ?_⟩
      intro k hk
      cases k with
      | zero => simpa [List.getD] using ⟨hLen, hLo, hHi⟩
      | succ k' =>
        have hr := hrec.2.2 k' (Nat.lt_of_succ_lt_succ hk)
        simpa [List.getD] using hr

def CtrlCertsSound (ctrl : Option DyadicMLP) (x : List Frac) :
    List (List Int × LinearLBCert × LinearLBCert) → Prop
  | [] => True
  | (cVec, cLo, cNegHi) :: rest =>
      (match ctrl with
       | none => False
       | some cm =>
           (evalMLPQ cm x).length = cVec.length ∧
           dotIntFrac cLo.A_lo x + Frac.ofDyadic cLo.d_lo (pow2Int cLo.B_work) (pow2Int_pos cLo.B_work) ≤
             Frac.ofInt (pow2Int cLo.B_a) * dotIntFrac cVec (evalMLPQ cm x) ∧
           Frac.ofInt (pow2Int cNegHi.B_a) * dotIntFrac cVec (evalMLPQ cm x) ≤
             -(dotIntFrac cNegHi.A_lo x + Frac.ofDyadic cNegHi.d_lo (pow2Int cNegHi.B_work) (pow2Int_pos cNegHi.B_work))) ∧
      CtrlCertsSound ctrl x rest

theorem backwardOnFwd_outLen {layers : List LayerSpec} {lBounds uBounds kappas : List (List Int)}
    {xLo targetA : List Int} {wBits B_work B_lam : Nat} {x : List Frac}
    (hNe : layers ≠ [])
    (hok : (backwardOnFwd (pow2Int wBits) (pow2Int B_lam) (B_work - wBits) xLo
              layers lBounds uBounds kappas targetA).2.2 = true) :
    (evalLayersQ layers (pow2Int wBits) (pow2Int_pos wBits) x).length = targetA.length := by
  induction layers generalizing lBounds uBounds kappas xLo x with
  | nil => contradiction
  | cons lay restL ih =>
    cases restL with
    | nil =>
      simp only [backwardOnFwd, Bool.and_eq_true, beq_iff_eq] at hok
      have hW := evalLinearLayerQ_length (D_w := pow2Int wBits) (hDw := pow2Int_pos wBits) (h := x)
        (hok.1.1.1.symm.trans hok.1.1.2)
      simp only [evalLayersQ, hW]
      exact hok.1.1.1.symm
    | cons lay1 rest1 =>
      cases lBounds with | nil => simp [backwardOnFwd] at hok | cons l0 ls =>
      cases uBounds with | nil => simp [backwardOnFwd] at hok | cons u0 us =>
      cases kappas with | nil => simp [backwardOnFwd] at hok | cons k0 ks =>
        simp only [backwardOnFwd, Bool.and_eq_true] at hok
        simp only [evalLayersQ]
        exact ih (by intro h; cases h) hok.1.1.1

def checkCtrlPairListSynced (ctrl : DyadicMLP) (B_work : Nat) (xLo xHi : List Int) :
    List (List Int × LinearLBCert × LinearLBCert) → Bool
  | [] => true
  | (cVec, cLo, cNegHi) :: rest =>
      (cLo.B_work == B_work) && (cNegHi.B_work == B_work) &&
      checkLinearLBCert ctrl xLo xHi cVec cLo &&
      checkLinearLBCert ctrl xLo xHi (vecNeg cVec) cNegHi &&
      checkCtrlPairListSynced ctrl B_work xLo xHi rest

theorem checkCtrlPairListSynced_sound (ctrl : DyadicMLP) {B_work : Nat} {xLo xHi : List Int} {x : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (pairs : List (List Int × LinearLBCert × LinearLBCert))
    (hok : checkCtrlPairListSynced ctrl B_work xLo xHi pairs = true) :
    CtrlCertsSound (some ctrl) x pairs := by
  induction pairs with
  | nil => trivial
  | cons p ps ih =>
    rcases p with ⟨cVec, cLo, cNegHi⟩
    simp only [checkCtrlPairListSynced, Bool.and_eq_true, beq_iff_eq] at hok
    rcases hok with ⟨⟨⟨⟨hBL, hBH⟩, hLo⟩, hHi⟩, hRest⟩
    have hOutLen : (evalMLPQ ctrl x).length = cVec.length := by
      unfold checkLinearLBCert at hLo
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hLo
      have hne : ctrl.layers ≠ [] := fun he => by simp [he] at hLo
      have hbw : (backwardOnFwd (pow2Int ctrl.wBits) (pow2Int cLo.B_lam) (cLo.B_work - ctrl.wBits) xLo
          ctrl.layers cLo.lBounds cLo.uBounds cLo.kappas (cVec.map (· * pow2Int cLo.B_a))).2.2 = true :=
        hLo.1.1.1.1.2
      have hOL := backwardOnFwd_outLen (x := x) hne hbw
      simpa [evalMLPQ, List.length_map] using hOL
    refine ⟨⟨hOutLen, ?_, ?_⟩, ih hRest⟩
    · have hxL : inBoxList x xLo xHi (pow2Int cLo.B_work) (pow2Int_pos cLo.B_work) := by simpa [hBL] using hx
      exact (theorem_linear_lb_sound ctrl xLo xHi cVec cLo hLo x hxL).2
    · have hxH : inBoxList x xLo xHi (pow2Int cNegHi.B_work) (pow2Int_pos cNegHi.B_work) := by simpa [hBH] using hx
      have hNeg := (theorem_linear_lb_sound ctrl xLo xHi (vecNeg cVec) cNegHi hHi x hxH).2
      have hNegFlip := Frac.neg_le_neg hNeg
      have hV := dotIntFrac_vecNeg cVec (evalMLPQ ctrl x)
      have hSc := frac_mul_eqv_congr_left_any (Frac.ofInt (pow2Int cNegHi.B_a)) hV
      have heqv : Frac.eqv (-(Frac.ofInt (pow2Int cNegHi.B_a) * dotIntFrac (vecNeg cVec) (evalMLPQ ctrl x)))
          (Frac.ofInt (pow2Int cNegHi.B_a) * dotIntFrac cVec (evalMLPQ ctrl x)) :=
        Frac.eqv_trans (frac_neg_eqv_congr hSc) (frac_mul_neg_eqv _ _)
      exact Frac.eqv_le_congr_left heqv hNegFlip

structure CoupledCellCert where
  xLo        : List Int
  xHi        : List Int
  yLo        : List Int
  yHi        : List Int
  B_dyn      : Nat
  A_f        : List (List Int)
  b_f        : List Int
  e_f        : List Int
  certX      : LinearLBCert
  certNegY   : LinearLBCert
  ctrlCerts  : List (List Int × LinearLBCert × LinearLBCert)
  marginInt  : Int

def checkCoupledCellCert (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (cell : CoupledCellCert) : Bool :=
  let okScale := (cell.certX.B_work == cell.certNegY.B_work) && (cell.certX.B_a == cell.certNegY.B_a)
  let B_work := cell.certX.B_work
  let D_b := pow2Int B_work
  let D_dyn := pow2Int cell.B_dyn
  let okV_x := checkLinearLBCert V cell.xLo cell.xHi c_V cell.certX
  let okV_y := checkLinearLBCert V cell.yLo cell.yHi (vecNeg c_V) cell.certNegY
  let okYBox := checkDynYBoxAux cell.xLo cell.xHi D_b D_dyn cell.A_f cell.b_f cell.e_f cell.yLo cell.yHi
  let okCtrl :=
    match ctrl with
    | none => cell.ctrlCerts.isEmpty
    | some cm => checkCtrlPairListSynced cm B_work cell.xLo cell.xHi cell.ctrlCerts
  let A_hi := vecNeg cell.certNegY.A_lo
  let d_hi := -cell.certNegY.d_lo
  let A_lo := cell.certX.A_lo
  let d_lo := cell.certX.d_lo
  let sw := sumWeightedRows A_hi cell.A_f
  let okSwLen := (sw.length == A_lo.length) && (A_hi.length == cell.yLo.length) &&
                 (cell.yLo.length == cell.b_f.length) && (cell.b_f.length == cell.e_f.length) &&
                 (A_lo.length == cell.xLo.length)
  let A_diff := vecSub sw (vecScale D_dyn A_lo)
  let d_diff := (dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * (d_hi - d_lo)
  let okMarg := (0 ≤ cell.marginInt) && (maxLinearSum A_diff cell.xLo cell.xHi + d_diff < -cell.marginInt)
  okScale && okV_x && okV_y && okYBox && okCtrl && okSwLen && okMarg

/--
  **Main Coupled Neural Lyapunov Cell Soundness Theorem (`theorem_coupled_cell_sound`)**
  Whenever `checkCoupledCellCert V c_V ctrl cell = true`, for ANY exact state `x` in
  `[cell.xLo / 2^B_work, cell.xHi / 2^B_work]` and ANY next state `y` enclosed by `(cell.A_f, cell.b_f, cell.e_f)`:
    1. `y` lies inside `[cell.yLo / 2^B_work, cell.yHi / 2^B_work]`
    2. `V(y) + marginInt / 2^(B_dyn + B_a + B_work) < V(x)` strictly
    3. All controller certificates in `cell.ctrlCerts` hold on `x`.
-/
theorem theorem_coupled_cell_sound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (cell : CoupledCellCert)
    (hok : checkCoupledCellCert V c_V ctrl cell = true)
    (x y : List Frac)
    (hx : inBoxList x cell.xLo cell.xHi (pow2Int cell.certX.B_work) (pow2Int_pos cell.certX.B_work))
    (hDyn : DynEnclosed cell.A_f cell.b_f cell.e_f (pow2Int cell.B_dyn) x y) :
    inBoxList y cell.yLo cell.yHi (pow2Int cell.certX.B_work) (pow2Int_pos cell.certX.B_work) ∧
    dotIntFrac c_V (evalMLPQ V y) +
      Frac.ofDyadic cell.marginInt (pow2Int (cell.B_dyn + cell.certX.B_a + cell.certX.B_work)) (pow2Int_pos _)
      < dotIntFrac c_V (evalMLPQ V x) ∧
    CtrlCertsSound ctrl x cell.ctrlCerts := by
  simp only [checkCoupledCellCert, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨hB_work, hB_a⟩, hVx⟩, hVy⟩, hYBox⟩, hCtrlOk⟩, ⟨⟨⟨⟨hSwLen, hAHiy⟩, hYBf⟩, hBfEf⟩, hALoLen⟩⟩, ⟨_, hLt⟩⟩
  let B_work := cell.certX.B_work
  let B_a := cell.certX.B_a
  let D_b := pow2Int B_work
  let D_a := pow2Int B_a
  let D_dyn := pow2Int cell.B_dyn
  have hDb := pow2Int_pos B_work
  have hDa := pow2Int_pos B_a
  have hDd := pow2Int_pos cell.B_dyn
  have hDynRes := checkDynYBoxAux_sound hYBox
  have hyLenLo : cell.yLo.length = y.length := hDynRes.1.trans hDyn.1.symm
  have hyLenHi : cell.yHi.length = y.length := hDynRes.2.1.trans hDyn.1.symm
  have hyBox : inBoxList y cell.yLo cell.yHi D_b hDb := by
    refine dynEnclosed_inBoxList hDd hx hDyn hyLenLo hyLenHi ?_
    intro k hk
    exact hDynRes.2.2 k (hDyn.1 ▸ hk)
  refine ⟨hyBox, ?_, ?_⟩
  · have hxLen := inBoxList_length_lo hx
    have hLinX := (theorem_linear_lb_sound V cell.xLo cell.xHi c_V cell.certX hVx x hx).2
    have hyBox' : inBoxList y cell.yLo cell.yHi (pow2Int cell.certNegY.B_work) (pow2Int_pos cell.certNegY.B_work) := by
      simpa [← hB_work] using hyBox
    have hLinNegY := (theorem_linear_lb_sound V cell.yLo cell.yHi (vecNeg c_V) cell.certNegY hVy y hyBox').2
    let A_hi := vecNeg cell.certNegY.A_lo
    let d_hi := -cell.certNegY.d_lo
    let A_lo := cell.certX.A_lo
    let d_lo := cell.certX.d_lo
    have hVY_ub : Frac.ofInt D_a * dotIntFrac c_V (evalMLPQ V y) ≤
        dotIntFrac A_hi y + Frac.ofDyadic d_hi D_b hDb := by
      have hNeg := Frac.neg_le_neg hLinNegY
      have hL : Frac.eqv (-(Frac.ofInt (pow2Int cell.certNegY.B_a) * dotIntFrac (vecNeg c_V) (evalMLPQ V y)))
          (Frac.ofInt D_a * dotIntFrac c_V (evalMLPQ V y)) := by
        have hv := dotIntFrac_vecNeg c_V (evalMLPQ V y)
        have hSc := frac_mul_eqv_congr_left_any (Frac.ofInt (pow2Int cell.certNegY.B_a)) hv
        have he0 := Frac.eqv_trans (frac_neg_eqv_congr hSc) (frac_mul_neg_eqv _ _)
        simpa [← hB_a] using he0
      have hR : Frac.eqv (-(dotIntFrac cell.certNegY.A_lo y + Frac.ofDyadic cell.certNegY.d_lo (pow2Int cell.certNegY.B_work) (pow2Int_pos cell.certNegY.B_work)))
          (dotIntFrac A_hi y + Frac.ofDyadic d_hi D_b hDb) := by
        have hva := dotIntFrac_vecNeg cell.certNegY.A_lo y
        have hNegAdd := frac_neg_add_eqv (dotIntFrac cell.certNegY.A_lo y)
          (Frac.ofDyadic cell.certNegY.d_lo (pow2Int cell.certNegY.B_work) (pow2Int_pos cell.certNegY.B_work))
        have hNegD : Frac.eqv (-Frac.ofDyadic cell.certNegY.d_lo (pow2Int cell.certNegY.B_work) (pow2Int_pos cell.certNegY.B_work))
            (Frac.ofDyadic d_hi D_b hDb) := by
          rw [← hB_work]
          simp only [Frac.eqv, d_hi, D_b, Frac.neg_num, Frac.neg_den, Frac.ofDyadic]
          rfl
        exact Frac.eqv_trans hNegAdd (Frac.add_eqv_congr (Frac.eqv_symm hva) hNegD)
      exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hNeg)
    have hDynUb := dynEnclosed_dot_ub (hAHiy.trans hyLenLo) hDyn
    have hScaledY : Frac.ofInt D_dyn * (Frac.ofInt D_a * dotIntFrac c_V (evalMLPQ V y)) ≤
        dotIntFrac (sumWeightedRows A_hi cell.A_f) x +
          Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb := by
      have hm1 := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt D_dyn) (by simp [Frac.ofInt]; exact Int.le_of_lt hDd) hVY_ub
      have hAdd := Frac.add_le_add hDynUb (Frac.le_refl (Frac.ofInt D_dyn * Frac.ofDyadic d_hi D_b hDb))
      have hm2 := Frac.eqv_le_congr_right (Frac.mul_add_eqv (Frac.ofInt D_dyn) (dotIntFrac A_hi y) (Frac.ofDyadic d_hi D_b hDb)) hm1
      have hc := Frac.le_trans hm2 hAdd
      have hR : Frac.eqv
          ((dotIntFrac (sumWeightedRows A_hi cell.A_f) x + Frac.ofInt (dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f)) +
            Frac.ofInt D_dyn * Frac.ofDyadic d_hi D_b hDb)
          (dotIntFrac (sumWeightedRows A_hi cell.A_f) x +
            Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb) := by
        have hAs := Frac.add_assoc_eqv (dotIntFrac (sumWeightedRows A_hi cell.A_f) x)
          (Frac.ofInt (dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f))
          (Frac.ofInt D_dyn * Frac.ofDyadic d_hi D_b hDb)
        have hTail : Frac.eqv
            (Frac.ofInt (dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) +
              Frac.ofInt D_dyn * Frac.ofDyadic d_hi D_b hDb)
            (Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb) := by
          simp [Frac.eqv, Frac.add_num, Frac.add_den, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]
        exact Frac.eqv_trans hAs (Frac.add_eqv_congr (Frac.eqv_refl _) hTail)
      exact Frac.eqv_le_congr_right hR hc
    have hScaledX : dotIntFrac (vecScale D_dyn A_lo) x + Frac.ofDyadic (D_dyn * d_lo) D_b hDb ≤
        Frac.ofInt D_dyn * (Frac.ofInt D_a * dotIntFrac c_V (evalMLPQ V x)) := by
      have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt D_dyn) (by simp [Frac.ofInt]; exact Int.le_of_lt hDd) hLinX
      have hL : Frac.eqv (Frac.ofInt D_dyn * (dotIntFrac A_lo x + Frac.ofDyadic d_lo D_b hDb))
          (dotIntFrac (vecScale D_dyn A_lo) x + Frac.ofDyadic (D_dyn * d_lo) D_b hDb) := by
        have hsc := dotIntFrac_vecScale D_dyn A_lo x
        have hmAdd := Frac.mul_add_eqv (Frac.ofInt D_dyn) (dotIntFrac A_lo x) (Frac.ofDyadic d_lo D_b hDb)
        have hc := Frac.add_eqv_congr (Frac.eqv_symm hsc) (by simp [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den] :
          Frac.eqv (Frac.ofInt D_dyn * Frac.ofDyadic d_lo D_b hDb) (Frac.ofDyadic (D_dyn * d_lo) D_b hDb))
        exact Frac.eqv_trans hmAdd hc
      exact Frac.eqv_le_congr_left hL hm
    let A_diff := vecSub (sumWeightedRows A_hi cell.A_f) (vecScale D_dyn A_lo)
    let d_diff := (dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * (d_hi - d_lo)
    have hScaleLen : (vecScale D_dyn A_lo).length = A_lo.length := by simp [vecScale]
    have hDiffLen : A_diff.length = x.length := by
      have hSubEq := vecSub_length (hSwLen.trans hScaleLen.symm)
      exact hSubEq.trans (hSwLen.trans (hALoLen.trans hxLen.symm))
    have hSub := Frac.add_le_add hScaledY (Frac.neg_le_neg hScaledX)
    have hMax := maxLinearSum_sound hDb hx hDiffLen
    have hDiffBd : Frac.ofInt D_dyn * (Frac.ofInt D_a * dotIntFrac c_V (evalMLPQ V y)) -
        Frac.ofInt D_dyn * (Frac.ofInt D_a * dotIntFrac c_V (evalMLPQ V x)) ≤
        Frac.ofDyadic (maxLinearSum A_diff cell.xLo cell.xHi + d_diff) D_b hDb := by
      have hSubVec := dotIntFrac_vecSub (x := x) (hSwLen.trans hScaleLen.symm)
      have hTermEq : Frac.eqv
          (Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb -
            Frac.ofDyadic (D_dyn * d_lo) D_b hDb)
          (Frac.ofDyadic d_diff D_b hDb) := by
        have hs := frac_dyadic_sub_same_eqv ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi)
          (D_dyn * d_lo) D_b hDb
        have hdEq : ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) - D_dyn * d_lo = d_diff := by
          dsimp only [d_diff]; rw [Int.mul_sub]; omega
        rw [hdEq] at hs
        exact hs
      have hRearr : Frac.eqv
          ((dotIntFrac (sumWeightedRows A_hi cell.A_f) x +
              Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb) +
            (-(dotIntFrac (vecScale D_dyn A_lo) x + Frac.ofDyadic (D_dyn * d_lo) D_b hDb)))
          ((dotIntFrac (sumWeightedRows A_hi cell.A_f) x - dotIntFrac (vecScale D_dyn A_lo) x) +
            (Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb -
              Frac.ofDyadic (D_dyn * d_lo) D_b hDb)) := by
        have hNA := Frac.add_eqv_congr
          (Frac.eqv_refl (dotIntFrac (sumWeightedRows A_hi cell.A_f) x +
            Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb))
          (frac_neg_add_eqv (dotIntFrac (vecScale D_dyn A_lo) x) (Frac.ofDyadic (D_dyn * d_lo) D_b hDb))
        have hSwap : ∀ p q r s : Frac, Frac.eqv ((p + q) + (r + s)) ((p + r) + (q + s)) := by
          intro p q r s; simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]; ac_rfl
        exact Frac.eqv_trans hNA (hSwap _ _ _ _)
      have hSubEqvR : Frac.eqv
          ((dotIntFrac (sumWeightedRows A_hi cell.A_f) x +
              Frac.ofDyadic ((dotIntInt A_hi cell.b_f + absDotInt A_hi cell.e_f) * D_b + D_dyn * d_hi) D_b hDb) +
            (-(dotIntFrac (vecScale D_dyn A_lo) x + Frac.ofDyadic (D_dyn * d_lo) D_b hDb)))
          (dotIntFrac A_diff x + Frac.ofDyadic d_diff D_b hDb) :=
        Frac.eqv_trans hRearr (Frac.add_eqv_congr (Frac.eqv_symm hSubVec) hTermEq)
      have hCom := Frac.eqv_le_congr_right hSubEqvR hSub
      have hMax2 := Frac.add_le_add hMax (Frac.le_refl (Frac.ofDyadic d_diff D_b hDb))
      have hDyd := Frac.dyadic_add_same_eqv (maxLinearSum A_diff cell.xLo cell.xHi) d_diff D_b hDb
      exact Frac.le_trans hCom (Frac.eqv_le_congr_right hDyd hMax2)
    have hNegLt : Frac.ofDyadic (maxLinearSum A_diff cell.xLo cell.xHi + d_diff) D_b hDb <
        Frac.ofDyadic (-cell.marginInt) D_b hDb := by
      simp only [Frac.lt_def, Frac.ofDyadic]
      exact Int.mul_lt_mul_of_pos_right hLt hDb
    have hStrict := Frac.lt_of_le_of_lt hDiffBd hNegLt
    let D_tot := pow2Int (cell.B_dyn + B_a + B_work)
    have hDt := pow2Int_pos (cell.B_dyn + B_a + B_work)
    have hDtMul : D_tot = D_dyn * D_a * D_b := by
      unfold D_tot
      rw [pow2Int_add (cell.B_dyn + B_a) B_work, pow2Int_add cell.B_dyn B_a]
    let vx := dotIntFrac c_V (evalMLPQ V x)
    let vy := dotIntFrac c_V (evalMLPQ V y)
    have hMoved := frac_sub_lt_iff.mp hStrict
    have hScaledM : Frac.ofInt (D_dyn * D_a) * (vy + Frac.ofDyadic cell.marginInt D_tot hDt) <
        Frac.ofInt (D_dyn * D_a) * vx := by
      have hEqL : Frac.eqv (Frac.ofInt D_dyn * (Frac.ofInt D_a * vy))
          (Frac.ofInt (D_dyn * D_a) * (vy + Frac.ofDyadic cell.marginInt D_tot hDt) -
            Frac.ofDyadic cell.marginInt D_b hDb) := by
        have hAssocP : Frac.eqv (Frac.ofInt D_dyn * (Frac.ofInt D_a * vy)) (Frac.ofInt (D_dyn * D_a) * vy) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
        have hDist := Frac.mul_add_eqv (Frac.ofInt (D_dyn * D_a)) vy (Frac.ofDyadic cell.marginInt D_tot hDt)
        have hMarg : Frac.eqv (Frac.ofInt (D_dyn * D_a) * Frac.ofDyadic cell.marginInt D_tot hDt)
            (Frac.ofDyadic cell.marginInt D_b hDb) := by
          simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul]
          rw [hDtMul]; ac_rfl
        have hSumEqv := Frac.add_eqv_congr (Frac.eqv_refl (Frac.ofInt (D_dyn * D_a) * vy)) hMarg
        have hAll : Frac.eqv (Frac.ofInt (D_dyn * D_a) * (vy + Frac.ofDyadic cell.marginInt D_tot hDt) -
              Frac.ofDyadic cell.marginInt D_b hDb)
            ((Frac.ofInt (D_dyn * D_a) * vy + Frac.ofDyadic cell.marginInt D_b hDb) -
              Frac.ofDyadic cell.marginInt D_b hDb) :=
          Frac.add_eqv_congr (Frac.eqv_trans hDist hSumEqv) (Frac.eqv_refl (-Frac.ofDyadic cell.marginInt D_b hDb))
        exact Frac.eqv_trans hAssocP (Frac.eqv_symm (Frac.eqv_trans hAll (frac_add_sub_cancel_eqv _ _)))
      have hEqR : Frac.eqv (Frac.ofDyadic (-cell.marginInt) D_b hDb + Frac.ofInt D_dyn * (Frac.ofInt D_a * vx))
          (Frac.ofInt (D_dyn * D_a) * vx - Frac.ofDyadic cell.marginInt D_b hDb) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den,
                   Frac.add_num, Frac.add_den, Frac.sub_num, Frac.sub_den, Int.one_mul, Int.neg_mul]
        simp only [Int.add_mul]
        ac_rfl
      have hBoth : Frac.ofInt (D_dyn * D_a) * (vy + Frac.ofDyadic cell.marginInt D_tot hDt) -
            Frac.ofDyadic cell.marginInt D_b hDb <
          Frac.ofInt (D_dyn * D_a) * vx - Frac.ofDyadic cell.marginInt D_b hDb :=
        frac_lt_of_eqv_right hEqR (frac_lt_of_eqv_left hEqL hMoved)
      have hFinal := frac_sub_lt_iff.mp hBoth
      exact frac_lt_of_eqv_right (frac_sub_add_cancel_eqv _ _) hFinal
    exact frac_lt_of_mul_pos_left (Int.mul_pos hDd hDa) hScaledM
  · cases ctrl with
    | none =>
      have hempty : cell.ctrlCerts = [] := by
        cases hcc : cell.ctrlCerts with
        | nil => rfl
        | cons _ _ => simp [hcc] at hCtrlOk
      rw [hempty]; trivial
    | some cm =>
      exact checkCtrlPairListSynced_sound cm hx cell.ctrlCerts hCtrlOk

/-! ## Dyadic KD-Tree Full-Domain Safety Cover -/

inductive DyadicTree where
  | leaf (cell : CoupledCellCert)
  | eqBall
  | outsideROA (certGtRho : LinearLBCert)
  | split (dim : Nat) (mid : Int) (left right : DyadicTree)

def TreeHasLeaf : DyadicTree → CoupledCellCert → Prop
  | .leaf c, cell => c = cell
  | .eqBall, _ => False
  | .outsideROA _, _ => False
  | .split _ _ l r, cell => TreeHasLeaf l cell ∨ TreeHasLeaf r cell

def checkDyadicTreeCover (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (B_work B_a : Nat) (eqLo eqHi : List Int) (rhoInt : Int)
    (curLo curHi : List Int) : DyadicTree → Bool
  | .leaf cell =>
      (cell.xLo == curLo) && (cell.xHi == curHi) &&
      (cell.certX.B_work == B_work) &&
      checkCoupledCellCert V c_V ctrl cell
  | .eqBall =>
      listsLeBool eqLo curLo && listsLeBool curHi eqHi
  | .outsideROA certGtRho =>
      (certGtRho.B_work == B_work) && (certGtRho.B_a == B_a) &&
      checkBoxCert V curLo curHi c_V (-rhoInt) certGtRho
  | .split dim mid left right =>
      (dim < curLo.length) && (curLo.length == curHi.length) &&
      (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0) &&
      checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt curLo (replaceAt curHi dim mid) left &&
      checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt (replaceAt curLo dim mid) curHi right

theorem checkDyadicTreeCover_eqBall_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (B_work B_a : Nat) (eqLo eqHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (h : (listsLeBool eqLo curLo && listsLeBool curHi eqHi) = true) :
    checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt curLo curHi .eqBall = true := h

theorem checkDyadicTreeCover_outsideROA_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (B_work B_a : Nat) (eqLo eqHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (certGtRho : LinearLBCert)
    (hHd : ((certGtRho.B_work == B_work) && (certGtRho.B_a == B_a)) = true)
    (hBox : checkBoxCert V curLo curHi c_V (-rhoInt) certGtRho = true) :
    checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt curLo curHi (.outsideROA certGtRho) = true := by
  simp only [checkDyadicTreeCover, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hBox⟩

theorem checkDyadicTreeCover_leaf_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (B_work B_a : Nat) (eqLo eqHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (cell : CoupledCellCert)
    (hHd : ((cell.xLo == curLo) && (cell.xHi == curHi) && (cell.certX.B_work == B_work)) = true)
    (hCell : checkCoupledCellCert V c_V ctrl cell = true) :
    checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt curLo curHi (.leaf cell) = true := by
  simp only [checkDyadicTreeCover, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hCell⟩

theorem checkDyadicTreeCover_split_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (B_work B_a : Nat) (eqLo eqHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (dim : Nat) (mid : Int) (left right : DyadicTree)
    (hHd : ((dim < curLo.length) && (curLo.length == curHi.length) &&
            (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0)) = true)
    (hL : checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt curLo (replaceAt curHi dim mid) left = true)
    (hR : checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt (replaceAt curLo dim mid) curHi right = true) :
    checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt curLo curHi (.split dim mid left right) = true := by
  simp only [checkDyadicTreeCover, Bool.and_eq_true] at hHd ⊢
  exact ⟨⟨hHd, hL⟩, hR⟩

/--
  **Main Full-Domain Dyadic KD-Tree Lyapunov Certification Theorem (`theorem_dyadic_cover_sound`)**
  For every state `x` anywhere in the domain `[domLo / 2^B_work, domHi / 2^B_work]`:
    EITHER `x ∈ [eqLo, eqHi]` (inner equilibrium attractor ball),
    OR `rho / 2^(B_a + B_work) < V(x)` (strictly outside invariant ROA sublevel set),
    OR there exists a verified leaf `cell` in `tree` containing `x` such that
       `V(step x) + marginInt / 2^(B_dyn + B_a + B_work) < V(x)` and all controller bounds hold.
-/
theorem theorem_dyadic_cover_sound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int)
    (tree : DyadicTree)
    (hok : checkDyadicTreeCover V c_V ctrl B_work B_a eqLo eqHi rhoInt domLo domHi tree = true)
    (x : List Frac) (hx : inBoxList x domLo domHi (pow2Int B_work) (pow2Int_pos B_work))
    (step : List Frac → List Frac)
    (hDynFn : ∀ (cell : CoupledCellCert), TreeHasLeaf tree cell →
      inBoxList x cell.xLo cell.xHi (pow2Int B_work) (pow2Int_pos B_work) →
      DynEnclosed cell.A_f cell.b_f cell.e_f (pow2Int cell.B_dyn) x (step x)) :
    inBoxList x eqLo eqHi (pow2Int B_work) (pow2Int_pos B_work) ∨
    Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _) < dotIntFrac c_V (evalMLPQ V x) ∨
    ∃ (cell : CoupledCellCert),
      TreeHasLeaf tree cell ∧
      inBoxList x cell.xLo cell.xHi (pow2Int B_work) (pow2Int_pos B_work) ∧
      inBoxList (step x) cell.yLo cell.yHi (pow2Int B_work) (pow2Int_pos B_work) ∧
      dotIntFrac c_V (evalMLPQ V (step x)) +
        Frac.ofDyadic cell.marginInt (pow2Int (cell.B_dyn + cell.certX.B_a + B_work)) (pow2Int_pos _)
        < dotIntFrac c_V (evalMLPQ V x) ∧
      CtrlCertsSound ctrl x cell.ctrlCerts := by
  induction tree generalizing domLo domHi with
  | leaf cell =>
    simp only [checkDyadicTreeCover, Bool.and_eq_true, beq_iff_eq] at hok
    rcases hok with ⟨⟨⟨hxLoEq, hxHiEq⟩, hBw⟩, hCell⟩
    have hxCell : inBoxList x cell.xLo cell.xHi (pow2Int cell.certX.B_work) (pow2Int_pos cell.certX.B_work) := by
      rw [hxLoEq, hxHiEq, hBw]; exact hx
    have hLeaf : TreeHasLeaf (.leaf cell) cell := rfl
    have hDyn := hDynFn cell hLeaf (by rw [← hBw]; exact hxCell)
    have hSound := theorem_coupled_cell_sound V c_V ctrl cell hCell x (step x) hxCell hDyn
    right; right
    refine ⟨cell, hLeaf, ?_, ?_, ?_, hSound.2.2⟩
    · rw [← hBw]; exact hxCell
    · rw [← hBw]; exact hSound.1
    · rw [← hBw]; exact hSound.2.1
  | eqBall =>
    simp only [checkDyadicTreeCover, Bool.and_eq_true] at hok
    left
    exact inBoxList_weaken_bool hx hok.1 hok.2
  | outsideROA certGtRho =>
    simp only [checkDyadicTreeCover, Bool.and_eq_true, beq_iff_eq] at hok
    rcases hok with ⟨⟨hBw, hBa⟩, hBox⟩
    have hxC : inBoxList x domLo domHi (pow2Int certGtRho.B_work) (pow2Int_pos certGtRho.B_work) := by
      rw [hBw]; exact hx
    have hGt := theorem_box_cert_sound V domLo domHi c_V (-rhoInt) certGtRho hBox x hxC
    rw [hBa, hBw] at hGt
    right; left
    have hEqvR : Frac.eqv (Frac.zero - Frac.ofDyadic (-rhoInt) (pow2Int (B_a + B_work)) (pow2Int_pos _))
        (Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _)) := by
      simp [Frac.eqv, Frac.zero, Frac.ofInt, Frac.ofDyadic, Frac.sub_num, Frac.sub_den]
    have hSub : Frac.zero - Frac.ofDyadic (-rhoInt) (pow2Int (B_a + B_work)) (pow2Int_pos _) <
        dotIntFrac c_V (evalMLPQ V x) := by
      exact frac_sub_lt_iff.mpr hGt
    exact frac_lt_of_eqv_left hEqvR hSub
  | split dim mid left right ihL ihR =>
    simp only [checkDyadicTreeCover, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨hDimLt, _⟩, _⟩, _⟩, hOkL⟩, hOkR⟩
    have hXLen := inBoxList_length_lo hx
    have hDimX : dim < x.length := Nat.lt_of_lt_of_eq hDimLt hXLen.symm
    rcases frac_le_total (x.getD dim Frac.zero) (Frac.ofDyadic mid (pow2Int B_work) (pow2Int_pos B_work)) with hL | hR
    · have hxL := inBoxList_replaceAt_left (pow2Int_pos B_work) hx dim mid hDimX hL
      have hDynL : ∀ cell, TreeHasLeaf left cell →
          inBoxList x cell.xLo cell.xHi (pow2Int B_work) (pow2Int_pos B_work) →
          DynEnclosed cell.A_f cell.b_f cell.e_f (pow2Int cell.B_dyn) x (step x) :=
        fun cell hc hxc => hDynFn cell (Or.inl hc) hxc
      rcases ihL domLo (replaceAt domHi dim mid) hOkL hxL hDynL with h1 | h2 | ⟨cell, hl, hb, hy, hd, hct⟩
      · exact Or.inl h1
      · exact Or.inr (Or.inl h2)
      · exact Or.inr (Or.inr ⟨cell, Or.inl hl, hb, hy, hd, hct⟩)
    · have hxR := inBoxList_replaceAt_right (pow2Int_pos B_work) hx dim mid hDimX hR
      have hDynR : ∀ cell, TreeHasLeaf right cell →
          inBoxList x cell.xLo cell.xHi (pow2Int B_work) (pow2Int_pos B_work) →
          DynEnclosed cell.A_f cell.b_f cell.e_f (pow2Int cell.B_dyn) x (step x) :=
        fun cell hc hxc => hDynFn cell (Or.inr hc) hxc
      rcases ihR (replaceAt domLo dim mid) domHi hOkR hxR hDynR with h1 | h2 | ⟨cell, hl, hb, hy, hd, hct⟩
      · exact Or.inl h1
      · exact Or.inr (Or.inl h2)
      · exact Or.inr (Or.inr ⟨cell, Or.inr hl, hb, hy, hd, hct⟩)

/-! ## Discrete-Time Control Barrier Function (`(1 - alpha) * h(x) <= h(y)`) -/

theorem dynEnclosed_dot_lb {A_lo : List Int} {A_f : List (List Int)} {b_f e_f : List Int}
    {D_dyn : Int} {x y : List Frac}
    (hLen : A_lo.length = y.length)
    (hDyn : DynEnclosed A_f b_f e_f D_dyn x y) :
    dotIntFrac (sumWeightedRows A_lo A_f) x + Frac.ofInt (dotIntInt A_lo b_f - absDotInt A_lo e_f) ≤
      Frac.ofInt D_dyn * dotIntFrac A_lo y := by
  have hLenNeg : (vecNeg A_lo).length = y.length := by simp [vecNeg, hLen]
  have hub := dynEnclosed_dot_ub hLenNeg hDyn
  have hneg := Frac.neg_le_neg hub
  have hL : Frac.eqv
      (-(dotIntFrac (sumWeightedRows (vecNeg A_lo) A_f) x +
          Frac.ofInt (dotIntInt (vecNeg A_lo) b_f + absDotInt (vecNeg A_lo) e_f)))
      (dotIntFrac (sumWeightedRows A_lo A_f) x + Frac.ofInt (dotIntInt A_lo b_f - absDotInt A_lo e_f)) := by
    have hSW : ∀ (A : List Int) (M : List (List Int)),
        Frac.eqv (dotIntFrac (sumWeightedRows (vecNeg A) M) x) (-(dotIntFrac (sumWeightedRows A M) x)) := by
      intro A
      induction A with
      | nil => simp [vecNeg, sumWeightedRows, dotIntFrac, Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den]
      | cons a as ihA =>
        intro M
        cases M with
        | nil => simp [vecNeg, sumWeightedRows, dotIntFrac, Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den]
        | cons r rs =>
          simp only [vecNeg, List.map, sumWeightedRows]
          have hd1 := dotIntFrac_addScaledVec (-a) r (sumWeightedRows (vecNeg as) rs) x
          have hd2 := dotIntFrac_addScaledVec a r (sumWeightedRows as rs) x
          have ihRec := ihA rs
          have h0 : Frac.eqv (Frac.ofInt (-a) * dotIntFrac r x) (-(Frac.ofInt a * dotIntFrac r x)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.neg_num, Frac.neg_den, Int.neg_mul]
          have hc := Frac.add_eqv_congr h0 ihRec
          have h2 : Frac.eqv (-(Frac.ofInt a * dotIntFrac r x) + (-(dotIntFrac (sumWeightedRows as rs) x)))
              (-(Frac.ofInt a * dotIntFrac r x + dotIntFrac (sumWeightedRows as rs) x)) :=
            Frac.eqv_symm (frac_neg_add_eqv (Frac.ofInt a * dotIntFrac r x) (dotIntFrac (sumWeightedRows as rs) x))
          have hd2_neg := frac_neg_eqv_congr (Frac.eqv_symm hd2)
          exact Frac.eqv_trans hd1 (Frac.eqv_trans hc (Frac.eqv_trans h2 hd2_neg))
    have hDotInt : ∀ (A bs : List Int), dotIntInt (vecNeg A) bs = -dotIntInt A bs := by
      intro A
      induction A with
      | nil => intro bs; simp [vecNeg, dotIntInt]
      | cons a as ihA =>
        intro bs
        cases bs with
        | nil => simp [vecNeg, dotIntInt]
        | cons b0 bs' =>
          change (-a) * b0 + dotIntInt (vecNeg as) bs' = -(a * b0 + dotIntInt as bs')
          rw [ihA bs', Int.neg_mul]; omega
    have hAbsInt : ∀ (A es : List Int), absDotInt (vecNeg A) es = absDotInt A es := by
      intro A
      induction A with
      | nil => intro es; simp [vecNeg, absDotInt]
      | cons a as ihA =>
        intro es
        cases es with
        | nil => simp [vecNeg, absDotInt]
        | cons e0 es' =>
          change absInt (-a) * e0 + absDotInt (vecNeg as) es' = absInt a * e0 + absDotInt as es'
          rw [ihA es']
          have habs : absInt (-a) = absInt a := by
            unfold absInt
            by_cases ha : 0 ≤ a <;> by_cases hna : 0 ≤ -a <;> omega
          rw [habs]
    have hsw := hSW A_lo A_f
    rw [hDotInt A_lo b_f, hAbsInt A_lo e_f]
    have hNegAdd := frac_neg_add_eqv (dotIntFrac (sumWeightedRows (vecNeg A_lo) A_f) x)
      (Frac.ofInt (-dotIntInt A_lo b_f + absDotInt A_lo e_f))
    have h1 := Frac.eqv_trans (frac_neg_eqv_congr hsw) (frac_neg_neg_eqv (dotIntFrac (sumWeightedRows A_lo A_f) x))
    have h2 : Frac.eqv (-Frac.ofInt (-dotIntInt A_lo b_f + absDotInt A_lo e_f))
        (Frac.ofInt (dotIntInt A_lo b_f - absDotInt A_lo e_f)) := by
      simp [Frac.eqv, Frac.neg_num, Frac.neg_den, Frac.ofInt]; omega
    exact Frac.eqv_trans hNegAdd (Frac.add_eqv_congr h1 h2)
  have hR : Frac.eqv (-(Frac.ofInt D_dyn * dotIntFrac (vecNeg A_lo) y)) (Frac.ofInt D_dyn * dotIntFrac A_lo y) := by
    have hv := dotIntFrac_vecNeg A_lo y
    have hSc := frac_mul_eqv_congr_left_any (Frac.ofInt D_dyn) hv
    exact Frac.eqv_trans (frac_neg_eqv_congr hSc) (frac_mul_neg_eqv (Frac.ofInt D_dyn) (dotIntFrac A_lo y))
  exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hneg)

structure CBFCellCert where
  xLo        : List Int
  xHi        : List Int
  yLo        : List Int
  yHi        : List Int
  B_dyn      : Nat
  A_f        : List (List Int)
  b_f        : List Int
  e_f        : List Int
  oneMinusAlphaNum : Int
  B_alpha    : Nat
  certNegHiX : LinearLBCert
  certLoY    : LinearLBCert

def checkCBFCellCert (H : DyadicMLP) (c_h : List Int) (cell : CBFCellCert) : Bool :=
  let okScale := (cell.certNegHiX.B_work == cell.certLoY.B_work) &&
                 (cell.certNegHiX.B_a == cell.certLoY.B_a) &&
                 (0 ≤ cell.oneMinusAlphaNum)
  let B_work := cell.certLoY.B_work
  let D_b := pow2Int B_work
  let D_dyn := pow2Int cell.B_dyn
  let D_al := pow2Int cell.B_alpha
  let okHX := checkLinearLBCert H cell.xLo cell.xHi (vecNeg c_h) cell.certNegHiX
  let okHY := checkLinearLBCert H cell.yLo cell.yHi c_h cell.certLoY
  let okYBox := checkDynYBoxAux cell.xLo cell.xHi D_b D_dyn cell.A_f cell.b_f cell.e_f cell.yLo cell.yHi
  let A_hiX := vecNeg cell.certNegHiX.A_lo
  let d_hiX := -cell.certNegHiX.d_lo
  let A_loY := cell.certLoY.A_lo
  let d_loY := cell.certLoY.d_lo
  let sw := sumWeightedRows A_loY cell.A_f
  let okLen := (sw.length == A_hiX.length) && (A_loY.length == cell.yLo.length) &&
               (cell.yLo.length == cell.b_f.length) && (cell.b_f.length == cell.e_f.length) &&
               (A_hiX.length == cell.xLo.length)
  let A_diff := vecSub (vecScale (cell.oneMinusAlphaNum * D_dyn) A_hiX) (vecScale D_al sw)
  let d_diff := cell.oneMinusAlphaNum * D_dyn * d_hiX - D_al * D_dyn * d_loY -
                D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b
  okScale && okHX && okHY && okYBox && okLen && (maxLinearSum A_diff cell.xLo cell.xHi + d_diff ≤ 0)

theorem theorem_cbf_cell_sound
    (H : DyadicMLP) (c_h : List Int) (cell : CBFCellCert)
    (hok : checkCBFCellCert H c_h cell = true)
    (x y : List Frac)
    (hx : inBoxList x cell.xLo cell.xHi (pow2Int cell.certLoY.B_work) (pow2Int_pos cell.certLoY.B_work))
    (hDyn : DynEnclosed cell.A_f cell.b_f cell.e_f (pow2Int cell.B_dyn) x y) :
    inBoxList y cell.yLo cell.yHi (pow2Int cell.certLoY.B_work) (pow2Int_pos cell.certLoY.B_work) ∧
    Frac.ofDyadic cell.oneMinusAlphaNum (pow2Int cell.B_alpha) (pow2Int_pos cell.B_alpha) *
      dotIntFrac c_h (evalMLPQ H x) ≤ dotIntFrac c_h (evalMLPQ H y) := by
  simp only [checkCBFCellCert, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨hB_work, hB_a⟩, hAlpha0⟩, hHx⟩, hHy⟩, hYBox⟩, ⟨⟨⟨⟨hSwLen, hALoy⟩, hYBf⟩, hBfEf⟩, hAHiLen⟩⟩, hMaxLe⟩
  let B_work := cell.certLoY.B_work
  let B_a := cell.certLoY.B_a
  let D_b := pow2Int B_work
  let D_a := pow2Int B_a
  let D_dyn := pow2Int cell.B_dyn
  let D_al := pow2Int cell.B_alpha
  have hDb := pow2Int_pos B_work
  have hDa := pow2Int_pos B_a
  have hDd := pow2Int_pos cell.B_dyn
  have hDal := pow2Int_pos cell.B_alpha
  have hDynRes := checkDynYBoxAux_sound hYBox
  have hyLenLo : cell.yLo.length = y.length := hDynRes.1.trans hDyn.1.symm
  have hyLenHi : cell.yHi.length = y.length := hDynRes.2.1.trans hDyn.1.symm
  have hyBox : inBoxList y cell.yLo cell.yHi D_b hDb := by
    refine dynEnclosed_inBoxList hDd hx hDyn hyLenLo hyLenHi ?_
    intro k hk
    exact hDynRes.2.2 k (hDyn.1 ▸ hk)
  refine ⟨hyBox, ?_⟩
  have hxLen := inBoxList_length_lo hx
  have hx' : inBoxList x cell.xLo cell.xHi (pow2Int cell.certNegHiX.B_work) (pow2Int_pos cell.certNegHiX.B_work) := by
    simpa [hB_work] using hx
  have hLinNegX := (theorem_linear_lb_sound H cell.xLo cell.xHi (vecNeg c_h) cell.certNegHiX hHx x hx').2
  have hLinY := (theorem_linear_lb_sound H cell.yLo cell.yHi c_h cell.certLoY hHy y hyBox).2
  let A_hiX := vecNeg cell.certNegHiX.A_lo
  let d_hiX := -cell.certNegHiX.d_lo
  let A_loY := cell.certLoY.A_lo
  let d_loY := cell.certLoY.d_lo
  have hHX_ub : Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H x) ≤ dotIntFrac A_hiX x + Frac.ofDyadic d_hiX D_b hDb := by
    have hNeg := Frac.neg_le_neg hLinNegX
    have hL : Frac.eqv (-(Frac.ofInt (pow2Int cell.certNegHiX.B_a) * dotIntFrac (vecNeg c_h) (evalMLPQ H x)))
        (Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H x)) := by
      have hv := dotIntFrac_vecNeg c_h (evalMLPQ H x)
      have hSc := frac_mul_eqv_congr_left_any (Frac.ofInt (pow2Int cell.certNegHiX.B_a)) hv
      have he0 := Frac.eqv_trans (frac_neg_eqv_congr hSc) (frac_mul_neg_eqv _ _)
      simpa [hB_a] using he0
    have hR : Frac.eqv (-(dotIntFrac cell.certNegHiX.A_lo x + Frac.ofDyadic cell.certNegHiX.d_lo (pow2Int cell.certNegHiX.B_work) (pow2Int_pos cell.certNegHiX.B_work)))
        (dotIntFrac A_hiX x + Frac.ofDyadic d_hiX D_b hDb) := by
      have hva := dotIntFrac_vecNeg cell.certNegHiX.A_lo x
      have hNegAdd := frac_neg_add_eqv (dotIntFrac cell.certNegHiX.A_lo x)
        (Frac.ofDyadic cell.certNegHiX.d_lo (pow2Int cell.certNegHiX.B_work) (pow2Int_pos cell.certNegHiX.B_work))
      have hNegD : Frac.eqv (-Frac.ofDyadic cell.certNegHiX.d_lo (pow2Int cell.certNegHiX.B_work) (pow2Int_pos cell.certNegHiX.B_work))
          (Frac.ofDyadic d_hiX D_b hDb) := by
        rw [hB_work]
        simp only [Frac.eqv, d_hiX, D_b, Frac.neg_num, Frac.neg_den, Frac.ofDyadic]
        rfl
      exact Frac.eqv_trans hNegAdd (Frac.add_eqv_congr (Frac.eqv_symm hva) hNegD)
    exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hNeg)
  have hDynLb := dynEnclosed_dot_lb (hALoy.trans hyLenLo) hDyn
  let K := cell.oneMinusAlphaNum * D_dyn
  have hK0 : 0 ≤ K := Int.mul_nonneg hAlpha0 (Int.le_of_lt hDd)
  have hScaledX : Frac.ofInt K * (Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H x)) ≤
      dotIntFrac (vecScale K A_hiX) x + Frac.ofDyadic (K * d_hiX) D_b hDb := by
    have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt K) (by simp [Frac.ofInt]; exact hK0) hHX_ub
    have hR : Frac.eqv (Frac.ofInt K * (dotIntFrac A_hiX x + Frac.ofDyadic d_hiX D_b hDb))
        (dotIntFrac (vecScale K A_hiX) x + Frac.ofDyadic (K * d_hiX) D_b hDb) := by
      have hsc := dotIntFrac_vecScale K A_hiX x
      have hmAdd := Frac.mul_add_eqv (Frac.ofInt K) (dotIntFrac A_hiX x) (Frac.ofDyadic d_hiX D_b hDb)
      have hc := Frac.add_eqv_congr (Frac.eqv_symm hsc) (by simp [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den] :
        Frac.eqv (Frac.ofInt K * Frac.ofDyadic d_hiX D_b hDb) (Frac.ofDyadic (K * d_hiX) D_b hDb))
      exact Frac.eqv_trans hmAdd hc
    exact Frac.eqv_le_congr_right hR hm
  have hScaledY : dotIntFrac (vecScale D_al (sumWeightedRows A_loY cell.A_f)) x +
      Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb ≤
      Frac.ofInt (D_al * D_dyn) * (Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H y)) := by
    have hm1 := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt D_dyn) (by simp [Frac.ofInt]; exact Int.le_of_lt hDd) hLinY
    have hm1' := Frac.eqv_le_congr_left (Frac.mul_add_eqv (Frac.ofInt D_dyn) (dotIntFrac A_loY y) (Frac.ofDyadic d_loY D_b hDb)) hm1
    have hAdd := Frac.add_le_add hDynLb (Frac.le_refl (Frac.ofInt D_dyn * Frac.ofDyadic d_loY D_b hDb))
    have hm2 := Frac.le_trans hAdd hm1'
    have hm3 := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt D_al) (by simp [Frac.ofInt]; exact Int.le_of_lt hDal) hm2
    have hL : Frac.eqv (Frac.ofInt D_al * ((dotIntFrac (sumWeightedRows A_loY cell.A_f) x +
          Frac.ofInt (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f)) + Frac.ofInt D_dyn * Frac.ofDyadic d_loY D_b hDb))
        (dotIntFrac (vecScale D_al (sumWeightedRows A_loY cell.A_f)) x +
          Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb) := by
      have hsc := dotIntFrac_vecScale D_al (sumWeightedRows A_loY cell.A_f) x
      have hAssoc := Frac.add_assoc_eqv (dotIntFrac (sumWeightedRows A_loY cell.A_f) x)
        (Frac.ofInt (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f))
        (Frac.ofInt D_dyn * Frac.ofDyadic d_loY D_b hDb)
      have hS1 := frac_mul_eqv_congr_left_any (Frac.ofInt D_al) hAssoc
      have hDist := Frac.mul_add_eqv (Frac.ofInt D_al) (dotIntFrac (sumWeightedRows A_loY cell.A_f) x)
        (Frac.ofInt (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) + Frac.ofInt D_dyn * Frac.ofDyadic d_loY D_b hDb)
      have hC2 : Frac.eqv
          (Frac.ofInt D_al * (Frac.ofInt (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) +
            Frac.ofInt D_dyn * Frac.ofDyadic d_loY D_b hDb))
          (Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den, Int.one_mul, Int.mul_one]
        simp only [Int.add_mul, Int.mul_add]; ac_rfl
      exact Frac.eqv_trans (Frac.eqv_trans hS1 hDist) (Frac.add_eqv_congr (Frac.eqv_symm hsc) hC2)
    have hR : Frac.eqv (Frac.ofInt D_al * (Frac.ofInt D_dyn * (Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H y))))
        (Frac.ofInt (D_al * D_dyn) * (Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H y))) := by
      simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
    exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hm3)
  let sw := sumWeightedRows A_loY cell.A_f
  let A_diff := vecSub (vecScale K A_hiX) (vecScale D_al sw)
  let d_diff := K * d_hiX - D_al * D_dyn * d_loY - D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b
  have hDiffLen : A_diff.length = x.length := by
    have hL1 : (vecScale K A_hiX).length = A_hiX.length := by simp [vecScale]
    have hL2 : (vecScale D_al sw).length = sw.length := by simp [vecScale]
    have hSubEq := vecSub_length (hL1.trans (hSwLen.symm.trans hL2.symm))
    exact hSubEq.trans (hL1.trans (hAHiLen.trans hxLen.symm))
  have hSub := Frac.add_le_add hScaledX (Frac.neg_le_neg hScaledY)
  have hMax := maxLinearSum_sound hDb hx hDiffLen
  have hDiffBd : Frac.ofInt K * (Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H x)) -
      Frac.ofInt (D_al * D_dyn) * (Frac.ofInt D_a * dotIntFrac c_h (evalMLPQ H y)) ≤
      Frac.ofDyadic (maxLinearSum A_diff cell.xLo cell.xHi + d_diff) D_b hDb := by
    have hSubVec := dotIntFrac_vecSub (x := x) (by simp only [vecScale, List.length_map]; exact hSwLen.symm :
      (vecScale K A_hiX).length = (vecScale D_al sw).length)
    have hTermEq : Frac.eqv
        (Frac.ofDyadic (K * d_hiX) D_b hDb -
          Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb)
        (Frac.ofDyadic d_diff D_b hDb) := by
      have hs := frac_dyadic_sub_same_eqv (K * d_hiX)
        (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb
      have hdEq : K * d_hiX - (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) = d_diff := by
        dsimp only [d_diff]; omega
      rw [hdEq] at hs
      exact hs
    have hRearr : Frac.eqv
        ((dotIntFrac (vecScale K A_hiX) x + Frac.ofDyadic (K * d_hiX) D_b hDb) +
          (-(dotIntFrac (vecScale D_al sw) x +
              Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb)))
        ((dotIntFrac (vecScale K A_hiX) x - dotIntFrac (vecScale D_al sw) x) +
          (Frac.ofDyadic (K * d_hiX) D_b hDb -
            Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb)) := by
      have hNA := Frac.add_eqv_congr
        (Frac.eqv_refl (dotIntFrac (vecScale K A_hiX) x + Frac.ofDyadic (K * d_hiX) D_b hDb))
        (frac_neg_add_eqv (dotIntFrac (vecScale D_al sw) x)
          (Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb))
      have hSwap : ∀ p q r s : Frac, Frac.eqv ((p + q) + (r + s)) ((p + r) + (q + s)) := by
        intro p q r s; simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]; ac_rfl
      exact Frac.eqv_trans hNA (hSwap _ _ _ _)
    have hSubEqvR : Frac.eqv
        ((dotIntFrac (vecScale K A_hiX) x + Frac.ofDyadic (K * d_hiX) D_b hDb) +
          (-(dotIntFrac (vecScale D_al sw) x +
              Frac.ofDyadic (D_al * D_dyn * d_loY + D_al * (dotIntInt A_loY cell.b_f - absDotInt A_loY cell.e_f) * D_b) D_b hDb)))
        (dotIntFrac A_diff x + Frac.ofDyadic d_diff D_b hDb) :=
      Frac.eqv_trans hRearr (Frac.add_eqv_congr (Frac.eqv_symm hSubVec) hTermEq)
    have hCom := Frac.eqv_le_congr_right hSubEqvR hSub
    have hMax2 := Frac.add_le_add hMax (Frac.le_refl (Frac.ofDyadic d_diff D_b hDb))
    have hDyd := Frac.dyadic_add_same_eqv (maxLinearSum A_diff cell.xLo cell.xHi) d_diff D_b hDb
    exact Frac.le_trans hCom (Frac.eqv_le_congr_right hDyd hMax2)
  have hLe0 : Frac.ofDyadic (maxLinearSum A_diff cell.xLo cell.xHi + d_diff) D_b hDb ≤ Frac.zero := by
    simp only [Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt, Int.mul_one, Int.zero_mul]
    exact hMaxLe
  have hSub0 := Frac.le_trans hDiffBd hLe0
  have hMoved := Frac.sub_le_iff_le_add.mp hSub0
  have hZeroAdd := Frac.le_trans hMoved (Frac.le_of_eqv (Frac.zero_add_eqv _))
  let hxV := dotIntFrac c_h (evalMLPQ H x)
  let hyV := dotIntFrac c_h (evalMLPQ H y)
  have hPosMult : 0 < D_al * D_dyn * D_a := Int.mul_pos (Int.mul_pos hDal hDd) hDa
  have hEqL : Frac.eqv (Frac.ofInt (D_al * D_dyn * D_a) * (Frac.ofDyadic cell.oneMinusAlphaNum D_al hDal * hxV))
      (Frac.ofInt K * (Frac.ofInt D_a * hxV)) := by
    simp only [K, Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul]
    ac_rfl
  have hEqR : Frac.eqv (Frac.ofInt (D_al * D_dyn) * (Frac.ofInt D_a * hyV))
      (Frac.ofInt (D_al * D_dyn * D_a) * hyV) := by
    simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul]
    ac_rfl
  exact frac_le_of_mul_pos_left hPosMult (Frac.eqv_le_congr_right hEqR (Frac.eqv_le_congr_left (Frac.eqv_symm hEqL) hZeroAdd))

/-! ## Verified Internal Affine Dynamics Calculus (`PlantProgram`, `TrigOracle`, `DynTrace`) -/

def vecAdd : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: vecAdd as bs

theorem vecAdd_length {a b : List Int} (h : a.length = b.length) : (vecAdd a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [vecAdd]
  | cons _ _ ih =>
    cases b with | nil => simp at h | cons _ _ =>
      simp only [vecAdd, List.length_cons]
      exact congrArg Nat.succ (ih (by simp at h; exact h))

theorem dotIntFrac_vecAdd {a b : List Int} {x : List Frac} (hLen : a.length = b.length) :
    Frac.eqv (dotIntFrac (vecAdd a b) x) (dotIntFrac a x + dotIntFrac b x) := by
  induction a generalizing b x with
  | nil =>
    cases b with | cons _ _ => simp at hLen | nil =>
      simp [vecAdd, dotIntFrac, Frac.eqv, Frac.add_num, Frac.add_den, Frac.zero, Frac.ofInt]
  | cons a0 as ih =>
    cases b with | nil => simp at hLen | cons b0 bs =>
      cases x with
      | nil => simp [vecAdd, dotIntFrac, Frac.eqv, Frac.add_num, Frac.add_den, Frac.zero, Frac.ofInt]
      | cons x0 xs =>
        simp only [vecAdd, dotIntFrac]
        have hrec := ih (b := bs) (x := xs) (by simp at hLen; exact hLen)
        have hd : Frac.eqv (Frac.ofInt (a0 + b0) * x0) (Frac.ofInt a0 * x0 + Frac.ofInt b0 * x0) := by
          simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den, Int.one_mul, Int.add_mul]
          ac_rfl
        have hcomb := Frac.add_eqv_congr hd hrec
        have h4 : ∀ p q r s : Frac, Frac.eqv ((p + q) + (r + s)) ((p + r) + (q + s)) := by
          intro p q r s; simp only [Frac.eqv, Frac.add_num, Frac.add_den, Int.add_mul]; ac_rfl
        exact Frac.eqv_trans hcomb (h4 _ _ _ _)

theorem maxLinearSum_vecNeg {A xLo xHi : List Int} {D_b : Int} (hDb : 0 < D_b)
    {x : List Frac} (hx : inBoxList x xLo xHi D_b hDb) (hALen : A.length = x.length) :
    -dotIntFrac A x ≤ Frac.ofDyadic (maxLinearSum (vecNeg A) xLo xHi) D_b hDb := by
  have hLen : (vecNeg A).length = x.length := by simp [vecNeg, hALen]
  have hMax := maxLinearSum_sound hDb hx hLen
  exact Frac.eqv_le_congr_left (dotIntFrac_vecNeg A x) hMax

theorem mul_abs_frac_bounds {u u0 hu : Frac}
    (h1 : u0 - hu ≤ u) (h2 : u ≤ u0 + hu) :
    -hu ≤ u - u0 ∧ u - u0 ≤ hu := by
  constructor
  · have hA := Frac.add_le_add h1 (Frac.le_refl (-u0))
    have hL : Frac.eqv ((u0 - hu) + (-u0)) (-hu) := by
      have s1 := Frac.add_comm_eqv u0 (-hu)
      have s2 := Frac.add_assoc_eqv (-hu) u0 (-u0)
      have s3 := Frac.add_eqv_congr (Frac.eqv_refl (-hu)) (Frac.add_neg_cancel_eqv u0)
      exact Frac.eqv_trans (Frac.add_eqv_congr s1 (Frac.eqv_refl (-u0)))
        (Frac.eqv_trans s2 (Frac.eqv_trans s3 (Frac.add_zero_eqv (-hu))))
    exact Frac.eqv_le_congr_left hL hA
  · exact Frac.sub_le_iff_le_add.mpr (Frac.eqv_le_congr_right (Frac.add_comm_eqv u0 hu) h2)

theorem eqv_neg_add_sub {a b : Frac} : Frac.eqv (-a + b) (b - a) := Frac.add_comm_eqv (-a) b

structure AffForm where
  coeffs : List Int
  const  : Int
  err    : Int

structure TraceStep where
  form    : AffForm
  auxA    : Int := 0
  auxB    : Int := 0
  auxBits : Nat := 0

inductive PlantOp where
  | state (j : Nat)
  | ctrl (k : Nat)
  | linComb (scaleDen : Int) (terms : List (Int × Nat)) (constNum : Int)
  | sinStep (src : Nat)
  | cosStep (src : Nat)
  | mulStep (r1 r2 : Nat)
  | invStep (r1 : Nat)

structure PlantProgram where
  ops     : List PlantOp
  outRegs : List Nat

def evalPlantOp (oracle : TrigOracle) (ctrl : Option DyadicMLP) (x regs : List Frac) : PlantOp → Frac
  | .state j => x.getD j Frac.zero
  | .ctrl k =>
      match ctrl with
      | none => Frac.zero
      | some cm => (evalMLPQ cm x).getD k Frac.zero
  | .linComb scaleDen terms constNum =>
      if h : 0 < scaleDen then
        let acc := terms.foldl (fun s (w, r) => s + Frac.ofInt w * regs.getD r Frac.zero) (Frac.ofInt constNum)
        Frac.ofDyadic 1 scaleDen h * acc
      else Frac.zero
  | .sinStep src => oracle.sinFn (regs.getD src Frac.zero)
  | .cosStep src => oracle.cosFn (regs.getD src Frac.zero)
  | .mulStep r1 r2 => regs.getD r1 Frac.zero * regs.getD r2 Frac.zero
  | .invStep r1 => Frac.invNonzero (regs.getD r1 Frac.zero)

def evalPlantOps (oracle : TrigOracle) (ctrl : Option DyadicMLP) (x : List Frac) :
    List PlantOp → List Frac → List Frac
  | [], regs => regs
  | op :: rest, regs => evalPlantOps oracle ctrl x rest (regs ++ [evalPlantOp oracle ctrl x regs op])

def evalPlantProgram (prog : PlantProgram) (oracle : TrigOracle) (ctrl : Option DyadicMLP) (x : List Frac) : List Frac :=
  let regs := evalPlantOps oracle ctrl x prog.ops []
  prog.outRegs.map (fun r => regs.getD r Frac.zero)

def AffEnclosed (D_dyn : Int) (x : List Frac) (val : Frac) (f : AffForm) : Prop :=
  f.coeffs.length = x.length ∧
  0 ≤ f.err ∧
  (dotIntFrac f.coeffs x + Frac.ofInt f.const) - Frac.ofInt f.err ≤ Frac.ofInt D_dyn * val ∧
  Frac.ofInt D_dyn * val ≤ (dotIntFrac f.coeffs x + Frac.ofInt f.const) + Frac.ofInt f.err

def TraceEnclosed (D_dyn : Int) (x : List Frac) : List Frac → List AffForm → Prop
  | [], [] => True
  | v :: vs, f :: fs => AffEnclosed D_dyn x v f ∧ TraceEnclosed D_dyn x vs fs
  | _, _ => False

theorem TraceEnclosed_getD {D_dyn : Int} {x vals : List Frac} {forms : List AffForm}
    (hTr : TraceEnclosed D_dyn x vals forms) {r : Nat} (hr : r < forms.length) :
    AffEnclosed D_dyn x (vals.getD r Frac.zero) (forms.getD r ⟨[], 0, 0⟩) := by
  induction vals generalizing forms r with
  | nil => cases forms with | nil => cases hr | cons _ _ => simp [TraceEnclosed] at hTr
  | cons v0 vs ih =>
    cases forms with | nil => cases hr | cons f0 fs =>
      simp only [TraceEnclosed] at hTr
      cases r with
      | zero => simpa [List.getD] using hTr.1
      | succ r' => exact ih hTr.2 (Nat.lt_of_succ_lt_succ hr)

def zerosList : Nat → List Int
  | 0 => []
  | n + 1 => 0 :: zerosList n

theorem zerosList_length (n : Nat) : (zerosList n).length = n := by
  induction n <;> simp [zerosList, *]

theorem dotIntFrac_zerosList (n : Nat) (x : List Frac) :
    Frac.eqv (dotIntFrac (zerosList n) x) Frac.zero := by
  induction n generalizing x with
  | zero => simp [zerosList, dotIntFrac, Frac.eqv_refl]
  | succ _ ih =>
    cases x with
    | nil => simp [zerosList, dotIntFrac, Frac.eqv_refl]
    | cons x0 xs =>
      simp only [zerosList, dotIntFrac]
      have h0 : Frac.eqv (Frac.ofInt 0 * x0) Frac.zero := by
        simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.mul_num]
      exact Frac.eqv_trans (Frac.add_eqv_congr h0 (ih xs)) (Frac.zero_add_eqv _)

def trigSinEnvelopeFrac (a b : Frac) : Frac × Frac × Frac :=
  let half := Frac.ofDyadic 1 2 (by decide)
  let m := half * (a + b)
  let h := half * (b - a)
  let am := fracAbs m
  let mx := fracMax (fracAbs a) (fracAbs b)
  let m2 := m * m
  let m3 := m2 * m
  let m4 := m2 * m2
  let m5 := m4 * m
  let h2 := h * h
  let h3 := h2 * h
  let h4 := h2 * h2
  let h5 := h4 * h
  let mx7 := mx * mx * mx * mx * mx * mx * mx
  let slope := Frac.one - Frac.ofDyadic 1 2 (by decide) * m2 + Frac.ofDyadic 1 24 (by decide) * m4
  let const := Frac.ofDyadic 1 3 (by decide) * m3 - Frac.ofDyadic 1 30 (by decide) * m5
  let remCube := Frac.ofDyadic 1 6 (by decide) * (Frac.ofInt 3 * am * h2 + h3)
  let remQuint := Frac.ofDyadic 1 120 (by decide) *
    (Frac.ofInt 10 * am * m2 * h2 + Frac.ofInt 10 * m2 * h3 + Frac.ofInt 5 * am * h4 + h5)
  let remLagr := Frac.ofDyadic 1 5040 (by decide) * mx7
  (slope, const, remCube + remQuint + remLagr)

def trigCosEnvelopeFrac (a b : Frac) : Frac × Frac × Frac :=
  let half := Frac.ofDyadic 1 2 (by decide)
  let m := half * (a + b)
  let h := half * (b - a)
  let am := fracAbs m
  let mx := fracMax (fracAbs a) (fracAbs b)
  let m2 := m * m
  let m3 := m2 * m
  let m4 := m2 * m2
  let h2 := h * h
  let h3 := h2 * h
  let h4 := h2 * h2
  let mx6 := mx * mx * mx * mx * mx * mx
  let slope := -m + Frac.ofDyadic 1 6 (by decide) * m3
  let const := Frac.one + Frac.ofDyadic 1 2 (by decide) * m2 - Frac.ofDyadic 1 8 (by decide) * m4
  let remSq := Frac.ofDyadic 1 2 (by decide) * h2
  let remQuart := Frac.ofDyadic 1 24 (by decide) *
    (Frac.ofInt 6 * m2 * h2 + Frac.ofInt 4 * am * h3 + h4)
  let remLagr := Frac.ofDyadic 1 720 (by decide) * mx6
  (slope, const, remSq + remQuart + remLagr)

def sumLinTerms (dim : Nat) (forms : List AffForm) : List (Int × Nat) → (List Int × Int × Int × Bool)
  | [] => (zerosList dim, 0, 0, true)
  | (w, r) :: rest =>
      let res := sumLinTerms dim forms rest
      let okR := r < forms.length
      let fr := forms.getD r ⟨[], 0, 0⟩
      let okL := fr.coeffs.length == dim
      (vecAdd (vecScale w fr.coeffs) res.1, w * fr.const + res.2.1, absInt w * fr.err + res.2.2.1,
       okR && okL && res.2.2.2)

theorem sumLinTerms_sound {D_dyn : Int} {x vals : List Frac} {forms : List AffForm}
    (hTr : TraceEnclosed D_dyn x vals forms) {dim : Nat} (hDim : dim = x.length)
    (terms : List (Int × Nat)) (constNum : Int) :
    (sumLinTerms dim forms terms).2.2.2 = true →
    (sumLinTerms dim forms terms).1.length = x.length ∧
    0 ≤ (sumLinTerms dim forms terms).2.2.1 ∧
    (dotIntFrac (sumLinTerms dim forms terms).1 x + Frac.ofInt ((sumLinTerms dim forms terms).2.1 + constNum * D_dyn)) - Frac.ofInt (sumLinTerms dim forms terms).2.2.1 ≤
      Frac.ofInt D_dyn * (terms.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)) ∧
    Frac.ofInt D_dyn * (terms.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)) ≤
      (dotIntFrac (sumLinTerms dim forms terms).1 x + Frac.ofInt ((sumLinTerms dim forms terms).2.1 + constNum * D_dyn)) + Frac.ofInt (sumLinTerms dim forms terms).2.2.1 := by
  have hFoldSplit : ∀ (ts : List (Int × Nat)) (init : Frac),
      Frac.eqv (ts.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) init)
               (init + ts.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero) := by
    intro ts
    induction ts with
    | nil => intro init; exact Frac.eqv_symm (Frac.add_zero_eqv init)
    | cons p rest ih =>
      intro init
      simp only [List.foldl]
      have hL := ih (init + Frac.ofInt p.1 * vals.getD p.2 Frac.zero)
      have hR := ih (Frac.zero + Frac.ofInt p.1 * vals.getD p.2 Frac.zero)
      have hP : Frac.eqv (Frac.zero + Frac.ofInt p.1 * vals.getD p.2 Frac.zero) (Frac.ofInt p.1 * vals.getD p.2 Frac.zero) :=
        Frac.zero_add_eqv _
      have hAss := Frac.add_assoc_eqv init (Frac.ofInt p.1 * vals.getD p.2 Frac.zero)
        (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero)
      have hF : Frac.eqv
          (init + (Frac.zero + Frac.ofInt p.1 * vals.getD p.2 Frac.zero +
            rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero))
          ((init + Frac.ofInt p.1 * vals.getD p.2 Frac.zero) +
            rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero) := by
        exact Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl init) (Frac.add_eqv_congr hP (Frac.eqv_refl _)))
          (Frac.eqv_symm hAss)
      exact Frac.eqv_trans hL (Frac.eqv_trans (Frac.eqv_symm hF) (Frac.eqv_symm (Frac.add_eqv_congr (Frac.eqv_refl init) hR)))
  subst hDim
  induction terms with
  | nil =>
    intro _
    simp only [sumLinTerms, List.foldl]
    refine ⟨by rw [zerosList_length], Int.le_refl 0, ?_, ?_⟩
    · have hz := dotIntFrac_zerosList x.length x
      have h0 := Frac.sub_eqv_congr (Frac.add_eqv_congr hz (Frac.eqv_refl (Frac.ofInt (0 + constNum * D_dyn))))
        (Frac.eqv_refl (Frac.ofInt 0))
      have heL : Frac.eqv ((Frac.zero + Frac.ofInt (0 + constNum * D_dyn)) - Frac.ofInt 0)
          (Frac.ofInt (D_dyn * constNum)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.add_num, Frac.add_den, Frac.sub_num, Frac.sub_den, Int.mul_comm]
      have heR : Frac.eqv (Frac.ofInt D_dyn * Frac.ofInt constNum) (Frac.ofInt (D_dyn * constNum)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
      exact Frac.le_of_eqv (Frac.eqv_trans (Frac.eqv_trans h0 heL) (Frac.eqv_symm heR))
    · have hz := dotIntFrac_zerosList x.length x
      have h0 := Frac.add_eqv_congr (Frac.add_eqv_congr hz (Frac.eqv_refl (Frac.ofInt (0 + constNum * D_dyn))))
        (Frac.eqv_refl (Frac.ofInt 0))
      have heR : Frac.eqv ((Frac.zero + Frac.ofInt (0 + constNum * D_dyn)) + Frac.ofInt 0)
          (Frac.ofInt (D_dyn * constNum)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.zero, Frac.add_num, Frac.add_den, Int.mul_comm]
      have heL : Frac.eqv (Frac.ofInt D_dyn * Frac.ofInt constNum) (Frac.ofInt (D_dyn * constNum)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
      exact Frac.le_of_eqv (Frac.eqv_trans heL (Frac.eqv_symm (Frac.eqv_trans h0 heR)))
  | cons p rest ih =>
    rcases p with ⟨w, r⟩
    intro hok
    simp only [sumLinTerms, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok ⊢
    rcases hok with ⟨⟨hrLt, hFLen⟩, hRestOk⟩
    have hRec := ih hRestOk
    have hFr := TraceEnclosed_getD hTr hrLt
    let fr := forms.getD r ⟨[], 0, 0⟩
    have hwAbs : 0 ≤ absInt w := by unfold absInt; by_cases h : 0 ≤ w <;> omega
    have hLenVec : (vecAdd (vecScale w fr.coeffs) (sumLinTerms x.length forms rest).1).length = x.length := by
      have h1 : (vecScale w fr.coeffs).length = (sumLinTerms x.length forms rest).1.length := by
        simp only [vecScale, List.length_map]; rw [hFLen, hRec.1]
      rw [vecAdd_length h1]; simp only [vecScale, List.length_map]; exact hFLen
    have hErrNonneg : 0 ≤ absInt w * fr.err + (sumLinTerms x.length forms rest).2.2.1 :=
      Int.add_nonneg (Int.mul_nonneg hwAbs hFr.2.1) hRec.2.1
    refine ⟨hLenVec, hErrNonneg, ?_, ?_⟩
    · have hTerm : (Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) - Frac.ofInt (absInt w * fr.err) ≤
          Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero) := by
        by_cases hw : 0 ≤ w
        · have habs : absInt w = w := by simp [absInt, hw]
          rw [habs]
          have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt w) (by simp [Frac.ofInt]; exact hw) hFr.2.2.1
          have hL : Frac.eqv (Frac.ofInt w * ((dotIntFrac fr.coeffs x + Frac.ofInt fr.const) - Frac.ofInt fr.err))
              ((Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) - Frac.ofInt (w * fr.err)) := by
            have s1 := Frac.mul_sub_eqv (Frac.ofInt w) (dotIntFrac fr.coeffs x + Frac.ofInt fr.const) (Frac.ofInt fr.err)
            have s2 := Frac.mul_add_eqv (Frac.ofInt w) (dotIntFrac fr.coeffs x) (Frac.ofInt fr.const)
            have mC : Frac.eqv (Frac.ofInt w * Frac.ofInt fr.const) (Frac.ofInt (w * fr.const)) := by
              simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
            have mE : Frac.eqv (Frac.ofInt w * Frac.ofInt fr.err) (Frac.ofInt (w * fr.err)) := by
              simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
            exact Frac.eqv_trans s1 (Frac.sub_eqv_congr (Frac.eqv_trans s2 (Frac.add_eqv_congr (Frac.eqv_refl _) mC)) mE)
          have hR : Frac.eqv (Frac.ofInt w * (Frac.ofInt D_dyn * vals.getD r Frac.zero))
              (Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
          exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hm)
        · have hnw : w ≤ 0 := by omega
          have habs : absInt w = -w := by simp [absInt, hw]
          rw [habs]
          have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (-w)) (by simp [Frac.ofInt, hnw]) hFr.2.2.2
          have hneg := Frac.neg_le_neg hm
          have hL : Frac.eqv (-(Frac.ofInt (-w) * ((dotIntFrac fr.coeffs x + Frac.ofInt fr.const) + Frac.ofInt fr.err)))
              ((Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) - Frac.ofInt (-w * fr.err)) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.sub_num, Frac.sub_den,
                       Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
            simp only [Int.mul_add, Int.add_mul, Int.neg_mul, Int.mul_neg, Int.neg_add, Int.neg_neg]
            ac_rfl
          have hR : Frac.eqv (-(Frac.ofInt (-w) * (Frac.ofInt D_dyn * vals.getD r Frac.zero)))
              (Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero)) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den,
                       Int.one_mul, Int.neg_mul, Int.neg_neg]
            ac_rfl
          exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hneg)
      have hAdd := Frac.add_le_add hTerm hRec.2.2.1
      have hVec := dotIntFrac_vecAdd (x := x) (by simp only [vecScale, List.length_map]; rw [hFLen, hRec.1] :
        (vecScale w fr.coeffs).length = (sumLinTerms x.length forms rest).1.length)
      have hSc := dotIntFrac_vecScale w fr.coeffs x
      have hDot : Frac.eqv (dotIntFrac (vecAdd (vecScale w fr.coeffs) (sumLinTerms x.length forms rest).1) x)
          (Frac.ofInt w * dotIntFrac fr.coeffs x + dotIntFrac (sumLinTerms x.length forms rest).1 x) :=
        Frac.eqv_trans hVec (Frac.add_eqv_congr hSc (Frac.eqv_refl _))
      have hEqL : Frac.eqv
          ((dotIntFrac (vecAdd (vecScale w fr.coeffs) (sumLinTerms x.length forms rest).1) x +
              Frac.ofInt (w * fr.const + ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn))) -
            Frac.ofInt (absInt w * fr.err + (sumLinTerms x.length forms rest).2.2.1))
          (((Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) - Frac.ofInt (absInt w * fr.err)) +
           ((dotIntFrac (sumLinTerms x.length forms rest).1 x + Frac.ofInt ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn)) -
            Frac.ofInt (sumLinTerms x.length forms rest).2.2.1)) := by
        have hC := Frac.eqv_trans (Frac.sub_eqv_congr (Frac.add_eqv_congr hDot
          (by simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den] :
            Frac.eqv (Frac.ofInt (w * fr.const + ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn)))
                     (Frac.ofInt (w * fr.const) + Frac.ofInt ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn))))
          (by simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den] :
            Frac.eqv (Frac.ofInt (absInt w * fr.err + (sumLinTerms x.length forms rest).2.2.1))
                     (Frac.ofInt (absInt w * fr.err) + Frac.ofInt (sumLinTerms x.length forms rest).2.2.1)))
          (Frac.sub_eqv_congr (Frac.add_swap_mid_eqv _ _ _ _) (Frac.eqv_refl _))
        exact Frac.eqv_trans hC (Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _)
          (Frac.neg_add_eqv _ _)) (Frac.add_swap_mid_eqv _ _ _ _))
      have hInt : w * fr.const + (sumLinTerms x.length forms rest).2.1 + constNum * D_dyn =
          w * fr.const + ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn) := by omega
      have hFold : Frac.eqv
          (Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero) +
           Frac.ofInt D_dyn * (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)))
          (Frac.ofInt D_dyn * ((w, r) :: rest).foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)) := by
        have hm := Frac.eqv_symm (Frac.mul_add_eqv (Frac.ofInt D_dyn) (Frac.ofInt w * vals.getD r Frac.zero)
          (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)))
        have hF1 := hFoldSplit rest (Frac.ofInt constNum)
        have hF2 := hFoldSplit rest (Frac.ofInt constNum + Frac.ofInt w * vals.getD r Frac.zero)
        have hS : Frac.eqv
            (Frac.ofInt w * vals.getD r Frac.zero +
              rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum))
            (((w, r) :: rest).foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)) := by
          simp only [List.foldl]
          have g1 := Frac.add_eqv_congr (Frac.eqv_refl (Frac.ofInt w * vals.getD r Frac.zero)) hF1
          have g2 : Frac.eqv
              (Frac.ofInt w * vals.getD r Frac.zero + (Frac.ofInt constNum +
                rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero))
              ((Frac.ofInt constNum + Frac.ofInt w * vals.getD r Frac.zero) +
                rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero) := by
            have a1 := Frac.eqv_symm (Frac.add_assoc_eqv (Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)
              (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero))
            have a2 := Frac.add_eqv_congr (Frac.add_comm_eqv (Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum))
              (Frac.eqv_refl (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero))
            exact Frac.eqv_trans a1 a2
          exact Frac.eqv_trans g1 (Frac.eqv_trans g2 (Frac.eqv_symm hF2))
        exact Frac.eqv_trans hm (frac_mul_eqv_congr_left_any (Frac.ofInt D_dyn) hS)
      rw [hInt]
      exact Frac.eqv_le_congr_right hFold (Frac.eqv_le_congr_left (Frac.eqv_symm hEqL) hAdd)
    · have hTerm : Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero) ≤
          (Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) + Frac.ofInt (absInt w * fr.err) := by
        by_cases hw : 0 ≤ w
        · have habs : absInt w = w := by simp [absInt, hw]
          rw [habs]
          have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt w) (by simp [Frac.ofInt]; exact hw) hFr.2.2.2
          have hL : Frac.eqv (Frac.ofInt w * (Frac.ofInt D_dyn * vals.getD r Frac.zero))
              (Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
          have hR : Frac.eqv (Frac.ofInt w * ((dotIntFrac fr.coeffs x + Frac.ofInt fr.const) + Frac.ofInt fr.err))
              ((Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) + Frac.ofInt (w * fr.err)) := by
            have s1 := Frac.mul_add_eqv (Frac.ofInt w) (dotIntFrac fr.coeffs x + Frac.ofInt fr.const) (Frac.ofInt fr.err)
            have s2 := Frac.mul_add_eqv (Frac.ofInt w) (dotIntFrac fr.coeffs x) (Frac.ofInt fr.const)
            have mC : Frac.eqv (Frac.ofInt w * Frac.ofInt fr.const) (Frac.ofInt (w * fr.const)) := by
              simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
            have mE : Frac.eqv (Frac.ofInt w * Frac.ofInt fr.err) (Frac.ofInt (w * fr.err)) := by
              simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
            exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_trans s2 (Frac.add_eqv_congr (Frac.eqv_refl _) mC)) mE)
          exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hm)
        · have hnw : w ≤ 0 := by omega
          have habs : absInt w = -w := by simp [absInt, hw]
          rw [habs]
          have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (-w)) (by simp [Frac.ofInt, hnw]) hFr.2.2.1
          have hneg := Frac.neg_le_neg hm
          have hL : Frac.eqv (-(Frac.ofInt (-w) * (Frac.ofInt D_dyn * vals.getD r Frac.zero)))
              (Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero)) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den,
                       Int.one_mul, Int.neg_mul, Int.neg_neg]
            ac_rfl
          have hR : Frac.eqv (-(Frac.ofInt (-w) * ((dotIntFrac fr.coeffs x + Frac.ofInt fr.const) - Frac.ofInt fr.err)))
              ((Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) + Frac.ofInt (-w * fr.err)) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.sub_num, Frac.sub_den,
                       Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
            simp only [Int.mul_add, Int.add_mul, Int.neg_mul, Int.mul_neg, Int.neg_add, Int.neg_neg]
            ac_rfl
          exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left hL hneg)
      have hAdd := Frac.add_le_add hTerm hRec.2.2.2
      have hVec := dotIntFrac_vecAdd (x := x) (by simp only [vecScale, List.length_map]; rw [hFLen, hRec.1] :
        (vecScale w fr.coeffs).length = (sumLinTerms x.length forms rest).1.length)
      have hSc := dotIntFrac_vecScale w fr.coeffs x
      have hDot : Frac.eqv (dotIntFrac (vecAdd (vecScale w fr.coeffs) (sumLinTerms x.length forms rest).1) x)
          (Frac.ofInt w * dotIntFrac fr.coeffs x + dotIntFrac (sumLinTerms x.length forms rest).1 x) :=
        Frac.eqv_trans hVec (Frac.add_eqv_congr hSc (Frac.eqv_refl _))
      have hEqR : Frac.eqv
          (((Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const)) + Frac.ofInt (absInt w * fr.err)) +
           ((dotIntFrac (sumLinTerms x.length forms rest).1 x + Frac.ofInt ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn)) +
            Frac.ofInt (sumLinTerms x.length forms rest).2.2.1))
          ((dotIntFrac (vecAdd (vecScale w fr.coeffs) (sumLinTerms x.length forms rest).1) x +
              Frac.ofInt (w * fr.const + ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn))) +
            Frac.ofInt (absInt w * fr.err + (sumLinTerms x.length forms rest).2.2.1)) := by
        have hS1 := Frac.add_swap_mid_eqv
          (Frac.ofInt w * dotIntFrac fr.coeffs x + Frac.ofInt (w * fr.const))
          (Frac.ofInt (absInt w * fr.err))
          (dotIntFrac (sumLinTerms x.length forms rest).1 x + Frac.ofInt ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn))
          (Frac.ofInt (sumLinTerms x.length forms rest).2.2.1)
        have hS2 := Frac.add_swap_mid_eqv
          (Frac.ofInt w * dotIntFrac fr.coeffs x) (Frac.ofInt (w * fr.const))
          (dotIntFrac (sumLinTerms x.length forms rest).1 x) (Frac.ofInt ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn))
        have hC : Frac.eqv (Frac.ofInt (w * fr.const) + Frac.ofInt ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn))
            (Frac.ofInt (w * fr.const + ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn))) := by
          simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den]
        have hE : Frac.eqv (Frac.ofInt (absInt w * fr.err) + Frac.ofInt (sumLinTerms x.length forms rest).2.2.1)
            (Frac.ofInt (absInt w * fr.err + (sumLinTerms x.length forms rest).2.2.1)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den]
        exact Frac.eqv_trans hS1 (Frac.add_eqv_congr (Frac.eqv_trans hS2 (Frac.add_eqv_congr (Frac.eqv_symm hDot) hC)) hE)
      have hFold : Frac.eqv
          (Frac.ofInt D_dyn * (Frac.ofInt w * vals.getD r Frac.zero) +
           Frac.ofInt D_dyn * (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)))
          (Frac.ofInt D_dyn * ((w, r) :: rest).foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)) := by
        have hm := Frac.eqv_symm (Frac.mul_add_eqv (Frac.ofInt D_dyn) (Frac.ofInt w * vals.getD r Frac.zero)
          (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)))
        have hF1 := hFoldSplit rest (Frac.ofInt constNum)
        have hF2 := hFoldSplit rest (Frac.ofInt constNum + Frac.ofInt w * vals.getD r Frac.zero)
        have hS : Frac.eqv
            (Frac.ofInt w * vals.getD r Frac.zero +
              rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum))
            (((w, r) :: rest).foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)) := by
          simp only [List.foldl]
          have g1 := Frac.add_eqv_congr (Frac.eqv_refl (Frac.ofInt w * vals.getD r Frac.zero)) hF1
          have g2 : Frac.eqv
              (Frac.ofInt w * vals.getD r Frac.zero + (Frac.ofInt constNum +
                rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero))
              ((Frac.ofInt constNum + Frac.ofInt w * vals.getD r Frac.zero) +
                rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero) := by
            have a1 := Frac.eqv_symm (Frac.add_assoc_eqv (Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)
              (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero))
            have a2 := Frac.add_eqv_congr (Frac.add_comm_eqv (Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum))
              (Frac.eqv_refl (rest.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) Frac.zero))
            exact Frac.eqv_trans a1 a2
          exact Frac.eqv_trans g1 (Frac.eqv_trans g2 (Frac.eqv_symm hF2))
        exact Frac.eqv_trans hm (frac_mul_eqv_congr_left_any (Frac.ofInt D_dyn) hS)
      have hInt : w * fr.const + (sumLinTerms x.length forms rest).2.1 + constNum * D_dyn =
          w * fr.const + ((sumLinTerms x.length forms rest).2.1 + constNum * D_dyn) := by omega
      rw [hInt]
      exact Frac.eqv_le_congr_right hEqR (Frac.eqv_le_congr_left hFold hAdd)

def checkAffLower (xLo xHi : List Int) (D_b : Int)
    (K : Int) (A_l : List Int) (c_l : Int) (M : Int) (f : AffForm) : Bool :=
  (0 < K) && (0 < M) && (A_l.length == xLo.length) && (f.coeffs.length == xLo.length) &&
  let A_diff := vecSub (vecScale K f.coeffs) (vecScale M A_l)
  let c_diff := (K * (f.const - f.err) - M * c_l) * D_b
  decide (maxLinearSum A_diff xLo xHi + c_diff ≤ 0)

theorem checkAffLower_sound {xLo xHi : List Int} {B_work : Nat}
    {K : Int} {A_l : List Int} {c_l M : Int} {f : AffForm} {z : Frac} {x : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (hok : checkAffLower xLo xHi (pow2Int B_work) K A_l c_l M f = true)
    (hzL : dotIntFrac A_l x + Frac.ofInt c_l ≤ Frac.ofInt K * z) :
    (dotIntFrac f.coeffs x + Frac.ofInt f.const) - Frac.ofInt f.err ≤ Frac.ofInt M * z := by
  let D_b := pow2Int B_work
  have hDb := pow2Int_pos B_work
  have hxLen := inBoxList_length_lo hx
  simp only [checkAffLower, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨hK0, hM0⟩, hALen0⟩, hFLen0⟩, hLe0⟩
  have hALen : A_l.length = x.length := hALen0.trans hxLen.symm
  have hFLen : f.coeffs.length = x.length := hFLen0.trans hxLen.symm
  let A_diff := vecSub (vecScale K f.coeffs) (vecScale M A_l)
  let c_diff := (K * (f.const - f.err) - M * c_l) * D_b
  have hSc : (vecScale K f.coeffs).length = (vecScale M A_l).length := by
    simp [vecScale, hALen, hFLen]
  have hDiffLen : A_diff.length = x.length := (vecSub_length hSc).trans (by simp [vecScale, hFLen])
  have hMax := maxLinearSum_sound hDb hx hDiffLen
  have hZero : dotIntFrac A_diff x + Frac.ofDyadic c_diff D_b hDb ≤ Frac.zero := by
    have hD1 := Frac.add_le_add hMax (Frac.le_refl (Frac.ofDyadic c_diff D_b hDb))
    have hD2 := Frac.eqv_le_congr_right (Frac.dyadic_add_same_eqv (maxLinearSum A_diff xLo xHi) c_diff D_b hDb) hD1
    have hD3 : Frac.ofDyadic (maxLinearSum A_diff xLo xHi + c_diff) D_b hDb ≤ Frac.zero := by
      simp only [Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt, Int.mul_one, Int.zero_mul]; exact hLe0
    exact Frac.le_trans hD2 hD3
  have hSubVec := dotIntFrac_vecSub (x := x) hSc
  have hScF := dotIntFrac_vecScale K f.coeffs x
  have hScA := dotIntFrac_vecScale M A_l x
  have hKmul : Frac.ofInt K * ((dotIntFrac f.coeffs x + Frac.ofInt f.const) - Frac.ofInt f.err) -
      Frac.ofInt M * (dotIntFrac A_l x + Frac.ofInt c_l) ≤ Frac.zero := by
    have hRearr : Frac.eqv
        (Frac.ofInt K * ((dotIntFrac f.coeffs x + Frac.ofInt f.const) - Frac.ofInt f.err) -
          Frac.ofInt M * (dotIntFrac A_l x + Frac.ofInt c_l))
        (dotIntFrac A_diff x + Frac.ofDyadic c_diff D_b hDb) := by
      have hL : Frac.eqv
          (Frac.ofInt K * ((dotIntFrac f.coeffs x + Frac.ofInt f.const) - Frac.ofInt f.err))
          (dotIntFrac (vecScale K f.coeffs) x + Frac.ofInt (K * (f.const - f.err))) := by
        have s1 := Frac.mul_sub_eqv (Frac.ofInt K) (dotIntFrac f.coeffs x + Frac.ofInt f.const) (Frac.ofInt f.err)
        have s2 := Frac.mul_add_eqv (Frac.ofInt K) (dotIntFrac f.coeffs x) (Frac.ofInt f.const)
        have s3 : Frac.eqv (Frac.ofInt K * Frac.ofInt f.const - Frac.ofInt K * Frac.ofInt f.err)
            (Frac.ofInt (K * (f.const - f.err))) := by
          simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.sub_num, Frac.sub_den,
                     Int.mul_one, Int.one_mul]
          rw [Int.mul_sub]; simp only [Int.sub_eq_add_neg]
        have s4 := Frac.add_assoc_eqv (Frac.ofInt K * dotIntFrac f.coeffs x) (Frac.ofInt K * Frac.ofInt f.const) (-(Frac.ofInt K * Frac.ofInt f.err))
        exact Frac.eqv_trans s1 (Frac.eqv_trans (Frac.sub_eqv_congr s2 (Frac.eqv_refl _))
          (Frac.eqv_trans s4 (Frac.add_eqv_congr (Frac.eqv_symm hScF) s3)))
      have hR : Frac.eqv
          (Frac.ofInt M * (dotIntFrac A_l x + Frac.ofInt c_l))
          (dotIntFrac (vecScale M A_l) x + Frac.ofInt (M * c_l)) := by
        have s1 := Frac.mul_add_eqv (Frac.ofInt M) (dotIntFrac A_l x) (Frac.ofInt c_l)
        have s2 : Frac.eqv (Frac.ofInt M * Frac.ofInt c_l) (Frac.ofInt (M * c_l)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
        exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_symm hScA) s2)
      have hComb := Frac.sub_eqv_congr hL hR
      have hS1 := Frac.add_eqv_congr (Frac.eqv_refl (dotIntFrac (vecScale K f.coeffs) x + Frac.ofInt (K * (f.const - f.err))))
        (frac_neg_add_eqv (dotIntFrac (vecScale M A_l) x) (Frac.ofInt (M * c_l)))
      have hS2 := Frac.add_swap_mid_eqv (dotIntFrac (vecScale K f.coeffs) x) (Frac.ofInt (K * (f.const - f.err)))
        (-dotIntFrac (vecScale M A_l) x) (-Frac.ofInt (M * c_l))
      have hD : Frac.eqv (Frac.ofInt (K * (f.const - f.err)) - Frac.ofInt (M * c_l)) (Frac.ofDyadic c_diff D_b hDb) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.sub_num, Frac.sub_den, c_diff,
                   Int.mul_one, Int.one_mul, Int.sub_eq_add_neg, Int.add_mul]
      exact Frac.eqv_trans hComb (Frac.eqv_trans hS1 (Frac.eqv_trans hS2 (Frac.add_eqv_congr (Frac.eqv_symm hSubVec) hD)))
    exact Frac.eqv_le_congr_left (Frac.eqv_symm hRearr) hZero
  have hLe := Frac.le_trans (Frac.sub_le_iff_le_add.mp hKmul) (Frac.le_of_eqv (Frac.zero_add_eqv _))
  have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt M) (by simp [Frac.ofInt]; exact Int.le_of_lt hM0) hzL
  have hTr := Frac.le_trans hLe hm
  have hEqR : Frac.eqv (Frac.ofInt M * (Frac.ofInt K * z)) (Frac.ofInt K * (Frac.ofInt M * z)) := by
    simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
  exact frac_le_of_mul_pos_left hK0 (Frac.eqv_le_congr_right hEqR hTr)

def checkAffUpper (xLo xHi : List Int) (D_b : Int)
    (K : Int) (A_u : List Int) (c_u : Int) (M : Int) (f : AffForm) : Bool :=
  (0 < K) && (0 < M) && (A_u.length == xLo.length) && (f.coeffs.length == xLo.length) &&
  let A_diff := vecSub (vecScale M A_u) (vecScale K f.coeffs)
  let c_diff := (M * c_u - K * (f.const + f.err)) * D_b
  decide (maxLinearSum A_diff xLo xHi + c_diff ≤ 0)

theorem checkAffUpper_sound {xLo xHi : List Int} {B_work : Nat}
    {K : Int} {A_u : List Int} {c_u M : Int} {f : AffForm} {z : Frac} {x : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (hok : checkAffUpper xLo xHi (pow2Int B_work) K A_u c_u M f = true)
    (hzU : Frac.ofInt K * z ≤ dotIntFrac A_u x + Frac.ofInt c_u) :
    Frac.ofInt M * z ≤ (dotIntFrac f.coeffs x + Frac.ofInt f.const) + Frac.ofInt f.err := by
  let D_b := pow2Int B_work
  have hDb := pow2Int_pos B_work
  have hxLen := inBoxList_length_lo hx
  simp only [checkAffUpper, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨hK0, hM0⟩, hALen0⟩, hFLen0⟩, hLe0⟩
  have hALen : A_u.length = x.length := hALen0.trans hxLen.symm
  have hFLen : f.coeffs.length = x.length := hFLen0.trans hxLen.symm
  let A_diff := vecSub (vecScale M A_u) (vecScale K f.coeffs)
  let c_diff := (M * c_u - K * (f.const + f.err)) * D_b
  have hSc : (vecScale M A_u).length = (vecScale K f.coeffs).length := by
    simp [vecScale, hALen, hFLen]
  have hDiffLen : A_diff.length = x.length := (vecSub_length hSc).trans (by simp [vecScale, hALen])
  have hMax := maxLinearSum_sound hDb hx hDiffLen
  have hZero : dotIntFrac A_diff x + Frac.ofDyadic c_diff D_b hDb ≤ Frac.zero := by
    have hD1 := Frac.add_le_add hMax (Frac.le_refl (Frac.ofDyadic c_diff D_b hDb))
    have hD2 := Frac.eqv_le_congr_right (Frac.dyadic_add_same_eqv (maxLinearSum A_diff xLo xHi) c_diff D_b hDb) hD1
    have hD3 : Frac.ofDyadic (maxLinearSum A_diff xLo xHi + c_diff) D_b hDb ≤ Frac.zero := by
      simp only [Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt, Int.mul_one, Int.zero_mul]; exact hLe0
    exact Frac.le_trans hD2 hD3
  have hSubVec := dotIntFrac_vecSub (x := x) hSc
  have hScF := dotIntFrac_vecScale K f.coeffs x
  have hScA := dotIntFrac_vecScale M A_u x
  have hKmul : Frac.ofInt M * (dotIntFrac A_u x + Frac.ofInt c_u) -
      Frac.ofInt K * ((dotIntFrac f.coeffs x + Frac.ofInt f.const) + Frac.ofInt f.err) ≤ Frac.zero := by
    have hRearr : Frac.eqv
        (Frac.ofInt M * (dotIntFrac A_u x + Frac.ofInt c_u) -
          Frac.ofInt K * ((dotIntFrac f.coeffs x + Frac.ofInt f.const) + Frac.ofInt f.err))
        (dotIntFrac A_diff x + Frac.ofDyadic c_diff D_b hDb) := by
      have hL : Frac.eqv
          (Frac.ofInt M * (dotIntFrac A_u x + Frac.ofInt c_u))
          (dotIntFrac (vecScale M A_u) x + Frac.ofInt (M * c_u)) := by
        have s1 := Frac.mul_add_eqv (Frac.ofInt M) (dotIntFrac A_u x) (Frac.ofInt c_u)
        have s2 : Frac.eqv (Frac.ofInt M * Frac.ofInt c_u) (Frac.ofInt (M * c_u)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
        exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_symm hScA) s2)
      have hR : Frac.eqv
          (Frac.ofInt K * ((dotIntFrac f.coeffs x + Frac.ofInt f.const) + Frac.ofInt f.err))
          (dotIntFrac (vecScale K f.coeffs) x + Frac.ofInt (K * (f.const + f.err))) := by
        have s1 := Frac.mul_add_eqv (Frac.ofInt K) (dotIntFrac f.coeffs x + Frac.ofInt f.const) (Frac.ofInt f.err)
        have s2 := Frac.mul_add_eqv (Frac.ofInt K) (dotIntFrac f.coeffs x) (Frac.ofInt f.const)
        have s3 : Frac.eqv (Frac.ofInt K * Frac.ofInt f.const + Frac.ofInt K * Frac.ofInt f.err)
            (Frac.ofInt (K * (f.const + f.err))) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den]
          rw [Int.mul_add]
        have s4 := Frac.add_assoc_eqv (Frac.ofInt K * dotIntFrac f.coeffs x) (Frac.ofInt K * Frac.ofInt f.const) (Frac.ofInt K * Frac.ofInt f.err)
        exact Frac.eqv_trans s1 (Frac.eqv_trans (Frac.add_eqv_congr s2 (Frac.eqv_refl _))
          (Frac.eqv_trans s4 (Frac.add_eqv_congr (Frac.eqv_symm hScF) s3)))
      have hComb := Frac.sub_eqv_congr hL hR
      have hS1 := Frac.add_eqv_congr (Frac.eqv_refl (dotIntFrac (vecScale M A_u) x + Frac.ofInt (M * c_u)))
        (frac_neg_add_eqv (dotIntFrac (vecScale K f.coeffs) x) (Frac.ofInt (K * (f.const + f.err))))
      have hS2 := Frac.add_swap_mid_eqv (dotIntFrac (vecScale M A_u) x) (Frac.ofInt (M * c_u))
        (-dotIntFrac (vecScale K f.coeffs) x) (-Frac.ofInt (K * (f.const + f.err)))
      have hD : Frac.eqv (Frac.ofInt (M * c_u) - Frac.ofInt (K * (f.const + f.err))) (Frac.ofDyadic c_diff D_b hDb) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.sub_num, Frac.sub_den, c_diff,
                   Int.mul_one, Int.one_mul, Int.sub_eq_add_neg, Int.add_mul]
      exact Frac.eqv_trans hComb (Frac.eqv_trans hS1 (Frac.eqv_trans hS2 (Frac.add_eqv_congr (Frac.eqv_symm hSubVec) hD)))
    exact Frac.eqv_le_congr_left (Frac.eqv_symm hRearr) hZero
  have hLe := Frac.le_trans (Frac.sub_le_iff_le_add.mp hKmul) (Frac.le_of_eqv (Frac.zero_add_eqv _))
  have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt M) (by simp [Frac.ofInt]; exact Int.le_of_lt hM0) hzU
  have hEqL : Frac.eqv (Frac.ofInt K * (Frac.ofInt M * z)) (Frac.ofInt M * (Frac.ofInt K * z)) := by
    simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
  exact frac_le_of_mul_pos_left hK0 (Frac.le_trans (Frac.eqv_le_congr_left (Frac.eqv_symm hEqL) hm) hLe)

def checkAffCompare (xLo xHi : List Int) (D_b : Int)
    (K : Int) (A_s : List Int) (c_s e_s : Int)
    (M : Int) (f : AffForm) : Bool :=
  (0 ≤ e_s) && (0 ≤ f.err) &&
  checkAffLower xLo xHi D_b K A_s (c_s - e_s) M f &&
  checkAffUpper xLo xHi D_b K A_s (c_s + e_s) M f

theorem checkAffCompare_sound {xLo xHi : List Int} {B_work : Nat}
    {K : Int} {A_s : List Int} {c_s e_s M : Int} {f : AffForm} {z : Frac} {x : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (hok : checkAffCompare xLo xHi (pow2Int B_work) K A_s c_s e_s M f = true)
    (hzL : (dotIntFrac A_s x + Frac.ofInt c_s) - Frac.ofInt e_s ≤ Frac.ofInt K * z)
    (hzU : Frac.ofInt K * z ≤ (dotIntFrac A_s x + Frac.ofInt c_s) + Frac.ofInt e_s) :
    (dotIntFrac f.coeffs x + Frac.ofInt f.const) - Frac.ofInt f.err ≤ Frac.ofInt M * z ∧
    Frac.ofInt M * z ≤ (dotIntFrac f.coeffs x + Frac.ofInt f.const) + Frac.ofInt f.err := by
  simp only [checkAffCompare, Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨_, _⟩, hLo⟩, hHi⟩
  have hzL' : dotIntFrac A_s x + Frac.ofInt (c_s - e_s) ≤ Frac.ofInt K * z := by
    have hEqv : Frac.eqv (dotIntFrac A_s x + Frac.ofInt (c_s - e_s))
        ((dotIntFrac A_s x + Frac.ofInt c_s) - Frac.ofInt e_s) := by
      simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Frac.sub_num, Frac.sub_den,
                 Int.mul_one, Int.one_mul, Int.sub_eq_add_neg, Int.add_mul, Int.add_assoc]
    exact Frac.le_trans (Frac.le_of_eqv hEqv) hzL
  have hzU' : Frac.ofInt K * z ≤ dotIntFrac A_s x + Frac.ofInt (c_s + e_s) := by
    have hEqv : Frac.eqv ((dotIntFrac A_s x + Frac.ofInt c_s) + Frac.ofInt e_s)
        (dotIntFrac A_s x + Frac.ofInt (c_s + e_s)) := by
      simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Int.mul_one, Int.one_mul, Int.add_mul, Int.add_assoc]
    exact Frac.le_trans hzU (Frac.le_of_eqv hEqv)
  exact ⟨checkAffLower_sound hx hLo hzL', checkAffUpper_sound hx hHi hzU'⟩

def defaultLinearCert : LinearLBCert :=
  { B_work := 0, B_a := 0, B_lam := 0, lBounds := [], uBounds := [], kappas := [], A_lo := [], d_lo := 0, lb_int := 0 }

def checkDynStep (B_work B_dyn : Nat) (xLo xHi : List Int)
    (ctrlCerts : List (List Int × LinearLBCert × LinearLBCert))
    (forms : List AffForm) (op : PlantOp) (st : TraceStep) : Bool :=
  let D_b := pow2Int B_work
  let D_dyn := pow2Int B_dyn
  let dim := xLo.length
  let f := st.form
  (0 ≤ f.err) && (f.coeffs.length == dim) &&
  match op with
  | .state j =>
      (j < dim) && (f.coeffs == unitVecAt j dim D_dyn) && (f.const == 0)
  | .ctrl k =>
      let certIdx := st.auxA.toNat
      if certIdx < ctrlCerts.length then
        let (cVec, cLo, cNegHi) := ctrlCerts.getD certIdx ([], defaultLinearCert, defaultLinearCert)
        let D_aL := pow2Int cLo.B_a
        let D_aH := pow2Int cNegHi.B_a
        let A_hi := vecNeg cNegHi.A_lo
        let d_hi := -cNegHi.d_lo
        (0 ≤ st.auxA) && (k < cVec.length) && (cVec == unitVecAt k cVec.length 1) &&
        (cLo.B_work == B_work) && (cNegHi.B_work == B_work) &&
        checkAffLower xLo xHi D_b (D_b * D_aL) (vecScale (D_dyn * D_b) cLo.A_lo) (D_dyn * cLo.d_lo) 1 f &&
        checkAffUpper xLo xHi D_b (D_b * D_aH) (vecScale (D_dyn * D_b) A_hi) (D_dyn * d_hi) 1 f
      else false
  | .linComb scaleDen terms constNum =>
      let (A_sum, c_sum, e_sum, okSum) := sumLinTerms dim forms terms
      (0 < scaleDen) && okSum &&
      checkAffCompare xLo xHi D_b scaleDen A_sum (c_sum + constNum * D_dyn) e_sum 1 f
  | .sinStep src =>
      if src < forms.length then
        let fs := forms.getD src ⟨[], 0, 0⟩
        let D_tr := pow2Int st.auxBits
        let loNum := minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b
        let hiNum := maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b
        let a := Frac.ofDyadic st.auxA D_tr (pow2Int_pos st.auxBits)
        let b := Frac.ofDyadic st.auxB D_tr (pow2Int_pos st.auxBits)
        let (sl, cn, er) := trigSinEnvelopeFrac a b
        let K := sl.den * cn.den * er.den
        let S := cn.den * er.den * sl.num
        let cOff := sl.den * er.den * D_dyn * cn.num
        let eStep := cn.den * er.den * absInt sl.num * fs.err + sl.den * cn.den * D_dyn * er.num
        (fs.coeffs.length == dim) && (0 ≤ er.num) &&
        (st.auxA * D_dyn * D_b ≤ loNum * D_tr) &&
        (hiNum * D_tr ≤ st.auxB * D_dyn * D_b) &&
        checkAffCompare xLo xHi D_b K (vecScale S fs.coeffs) (S * fs.const + cOff) eStep 1 f
      else false
  | .cosStep src =>
      if src < forms.length then
        let fs := forms.getD src ⟨[], 0, 0⟩
        let D_tr := pow2Int st.auxBits
        let loNum := minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b
        let hiNum := maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b
        let a := Frac.ofDyadic st.auxA D_tr (pow2Int_pos st.auxBits)
        let b := Frac.ofDyadic st.auxB D_tr (pow2Int_pos st.auxBits)
        let (sl, cn, er) := trigCosEnvelopeFrac a b
        let K := sl.den * cn.den * er.den
        let S := cn.den * er.den * sl.num
        let cOff := sl.den * er.den * D_dyn * cn.num
        let eStep := cn.den * er.den * absInt sl.num * fs.err + sl.den * cn.den * D_dyn * er.num
        (fs.coeffs.length == dim) && (0 ≤ er.num) &&
        (st.auxA * D_dyn * D_b ≤ loNum * D_tr) &&
        (hiNum * D_tr ≤ st.auxB * D_dyn * D_b) &&
        checkAffCompare xLo xHi D_b K (vecScale S fs.coeffs) (S * fs.const + cOff) eStep 1 f
      else false
  | .mulStep r1 r2 =>
      if (r1 < forms.length) && (r2 < forms.length) then
        let f1 := forms.getD r1 ⟨[], 0, 0⟩
        let f2 := forms.getD r2 ⟨[], 0, 0⟩
        let u0 := st.auxA
        let v0 := st.auxB
        let uMin := minLinearSum f1.coeffs xLo xHi + (f1.const - f1.err) * D_b
        let uMax := maxLinearSum f1.coeffs xLo xHi + (f1.const + f1.err) * D_b
        let hu1 := uMax - u0 * D_b
        let hu2 := u0 * D_b - uMin
        let hu := if hu1 ≤ hu2 then hu2 else hu1
        let vMin := minLinearSum f2.coeffs xLo xHi + (f2.const - f2.err) * D_b
        let vMax := maxLinearSum f2.coeffs xLo xHi + (f2.const + f2.err) * D_b
        let hv1 := vMax - v0 * D_b
        let hv2 := v0 * D_b - vMin
        let hv := if hv1 ≤ hv2 then hv2 else hv1
        let Q := ceilDiv (hu * hv) (D_b * D_b)
        let A_s := vecAdd (vecScale v0 f1.coeffs) (vecScale u0 f2.coeffs)
        let c_s := v0 * f1.const + u0 * f2.const - u0 * v0
        let e_s := absInt v0 * f1.err + absInt u0 * f2.err + Q
        (f1.coeffs.length == dim) && (f2.coeffs.length == dim) &&
        (0 ≤ hu) && (0 ≤ hv) && (0 ≤ Q) && (hu * hv ≤ Q * (D_b * D_b)) &&
        checkAffCompare xLo xHi D_b D_dyn A_s c_s e_s 1 f
      else false
  | .invStep r1 =>
      if r1 < forms.length then
        let f1 := forms.getD r1 ⟨[], 0, 0⟩
        let gLo := minLinearSum f1.coeffs xLo xHi + (f1.const - f1.err) * D_b
        let gHi := maxLinearSum f1.coeffs xLo xHi + (f1.const + f1.err) * D_b
        let M := gLo + gHi
        let P := gLo * gHi
        let D_22 := D_dyn * D_dyn * D_b * D_b
        let D_21 := D_dyn * D_dyn * D_b
        (f1.coeffs.length == dim) && (0 < gLo) && (gLo ≤ gHi) &&
        checkAffLower xLo xHi D_b (M * M) (vecScale (-(4 * D_22)) f1.coeffs)
          (4 * D_21 * (M - D_b * (f1.const + f1.err))) 1 f &&
        checkAffUpper xLo xHi D_b P (vecScale (-D_22) f1.coeffs)
          (D_21 * (M - D_b * (f1.const - f1.err))) 1 f
      else false

theorem trigSinEnvelopeFrac_eq (t : TrigOracle) (a b x : Frac) (h1 : a ≤ x) (h2 : x ≤ b) :
    (trigSinEnvelopeFrac a b).1 * x + (trigSinEnvelopeFrac a b).2.1 - (trigSinEnvelopeFrac a b).2.2 ≤ t.sinFn x ∧
    t.sinFn x ≤ (trigSinEnvelopeFrac a b).1 * x + (trigSinEnvelopeFrac a b).2.1 + (trigSinEnvelopeFrac a b).2.2 :=
  t.sin_deg5_bound a b x h1 h2

theorem trigCosEnvelopeFrac_eq (t : TrigOracle) (a b x : Frac) (h1 : a ≤ x) (h2 : x ≤ b) :
    (trigCosEnvelopeFrac a b).1 * x + (trigCosEnvelopeFrac a b).2.1 - (trigCosEnvelopeFrac a b).2.2 ≤ t.cosFn x ∧
    t.cosFn x ≤ (trigCosEnvelopeFrac a b).1 * x + (trigCosEnvelopeFrac a b).2.1 + (trigCosEnvelopeFrac a b).2.2 :=
  t.cos_deg4_bound a b x h1 h2

theorem CtrlCertsSound_getD {ctrl : Option DyadicMLP} {x : List Frac}
    {pairs : List (List Int × LinearLBCert × LinearLBCert)}
    (h : CtrlCertsSound ctrl x pairs) {i : Nat} (hi : i < pairs.length) :
    let (cVec, cLo, cNegHi) := pairs.getD i ([], defaultLinearCert, defaultLinearCert)
    ∃ cm, ctrl = some cm ∧
      (evalMLPQ cm x).length = cVec.length ∧
      dotIntFrac cLo.A_lo x + Frac.ofDyadic cLo.d_lo (pow2Int cLo.B_work) (pow2Int_pos cLo.B_work) ≤
        Frac.ofInt (pow2Int cLo.B_a) * dotIntFrac cVec (evalMLPQ cm x) ∧
      Frac.ofInt (pow2Int cNegHi.B_a) * dotIntFrac cVec (evalMLPQ cm x) ≤
        -(dotIntFrac cNegHi.A_lo x + Frac.ofDyadic cNegHi.d_lo (pow2Int cNegHi.B_work) (pow2Int_pos cNegHi.B_work)) := by
  induction pairs generalizing i with
  | nil => cases hi
  | cons p ps ih =>
    rcases p with ⟨cVec, cLo, cNegHi⟩
    simp only [CtrlCertsSound] at h
    cases i with
    | zero =>
      simp only [List.getD, List.getElem?_cons_zero, Option.getD_some]
      cases ctrl with
      | none => exact False.elim h.1
      | some cm => exact ⟨cm, rfl, h.1⟩
    | succ i' =>
      exact ih h.2 (Nat.lt_of_succ_lt_succ hi)

theorem checkCoupledCellCert_ctrlSound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (cell : CoupledCellCert)
    (hok : checkCoupledCellCert V c_V ctrl cell = true)
    (x : List Frac)
    (hx : inBoxList x cell.xLo cell.xHi (pow2Int cell.certX.B_work) (pow2Int_pos cell.certX.B_work)) :
    CtrlCertsSound ctrl x cell.ctrlCerts := by
  simp only [checkCoupledCellCert, Bool.and_eq_true] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hCtrlOk⟩, _⟩, _⟩
  cases ctrl with
  | none =>
    cases hcs : cell.ctrlCerts with
    | nil => simp [CtrlCertsSound]
    | cons _ _ => simp [hcs] at hCtrlOk
  | some cm =>
    dsimp only at hCtrlOk
    exact checkCtrlPairListSynced_sound cm hx cell.ctrlCerts hCtrlOk

theorem aff_scaled_bounds {D_b D_dyn : Int} (hDb : 0 < D_b)
    {x : List Frac} {xLo xHi : List Int}
    (hx : inBoxList x xLo xHi D_b hDb) {vs : Frac} {fs : AffForm}
    (hFs : AffEnclosed D_dyn x vs fs) :
    Frac.ofDyadic (minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) D_b hDb ≤ Frac.ofInt D_dyn * vs ∧
    Frac.ofInt D_dyn * vs ≤ Frac.ofDyadic (maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) D_b hDb := by
  have hMin := minLinearSum_sound hDb hx hFs.1
  have hMax := maxLinearSum_sound hDb hx hFs.1
  constructor
  · have s1 := Frac.add_le_add hMin (Frac.le_refl (Frac.ofInt (fs.const - fs.err)))
    have eL : Frac.eqv (Frac.ofDyadic (minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) D_b hDb)
        (Frac.ofDyadic (minLinearSum fs.coeffs xLo xHi) D_b hDb + Frac.ofInt (fs.const - fs.err)) := by
      simp [Frac.eqv, Frac.ofDyadic, Frac.ofInt, Frac.add_num, Frac.add_den]
    have eR : Frac.eqv (dotIntFrac fs.coeffs x + Frac.ofInt (fs.const - fs.err))
        ((dotIntFrac fs.coeffs x + Frac.ofInt fs.const) - Frac.ofInt fs.err) := by
      simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Frac.sub_num, Frac.sub_den,
                 Int.mul_one, Int.one_mul, Int.sub_eq_add_neg, Int.add_mul, Int.add_assoc]
    exact Frac.le_trans (Frac.eqv_le_congr_right eR (Frac.eqv_le_congr_left (Frac.eqv_symm eL) s1)) hFs.2.2.1
  · have s1 := Frac.add_le_add hMax (Frac.le_refl (Frac.ofInt (fs.const + fs.err)))
    have eL : Frac.eqv ((dotIntFrac fs.coeffs x + Frac.ofInt fs.const) + Frac.ofInt fs.err)
        (dotIntFrac fs.coeffs x + Frac.ofInt (fs.const + fs.err)) := by
      simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Int.mul_one, Int.one_mul, Int.add_mul, Int.add_assoc]
    have eR : Frac.eqv (Frac.ofDyadic (maxLinearSum fs.coeffs xLo xHi) D_b hDb + Frac.ofInt (fs.const + fs.err))
        (Frac.ofDyadic (maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) D_b hDb) := by
      simp [Frac.eqv, Frac.ofDyadic, Frac.ofInt, Frac.add_num, Frac.add_den]
    exact Frac.le_trans hFs.2.2.2 (Frac.eqv_le_congr_right eR (Frac.eqv_le_congr_left (Frac.eqv_symm eL) s1))

theorem aff_interval_bounds {D_b D_dyn D_tr : Int} (hDb : 0 < D_b) (hDd : 0 < D_dyn) (hTr : 0 < D_tr)
    {x : List Frac} {xLo xHi : List Int} (hx : inBoxList x xLo xHi D_b hDb)
    {vs : Frac} {fs : AffForm} (hFs : AffEnclosed D_dyn x vs fs)
    {aNum bNum : Int}
    (hLoT : aNum * D_dyn * D_b ≤ (minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) * D_tr)
    (hHiT : (maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) * D_tr ≤ bNum * D_dyn * D_b) :
    Frac.ofDyadic aNum D_tr hTr ≤ vs ∧ vs ≤ Frac.ofDyadic bNum D_tr hTr := by
  have hSc := aff_scaled_bounds hDb hx hFs
  have hPosTot := Int.mul_pos (Int.mul_pos hTr hDd) hDb
  constructor
  · have h1 : Frac.ofDyadic (aNum * D_dyn * D_b) (D_tr * D_dyn * D_b) hPosTot ≤
        Frac.ofDyadic ((minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) * D_tr)
          (D_tr * D_dyn * D_b) hPosTot := by
      simp only [Frac.le_def, Frac.ofDyadic]
      exact Int.mul_le_mul_of_nonneg_right hLoT (Int.le_of_lt hPosTot)
    have hEqL : Frac.eqv (Frac.ofDyadic aNum D_tr hTr)
        (Frac.ofDyadic (aNum * D_dyn * D_b) (D_tr * D_dyn * D_b) hPosTot) := by
      simp [Frac.eqv, Frac.ofDyadic]; ac_rfl
    have hE3 : Frac.eqv
        (Frac.ofDyadic ((minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) * D_tr)
          (D_tr * D_dyn * D_b) hPosTot)
        (Frac.ofDyadic (minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) (D_dyn * D_b) (Int.mul_pos hDd hDb)) := by
      simp [Frac.eqv, Frac.ofDyadic]; ac_rfl
    have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt D_dyn) (by simp [Frac.ofInt]; exact Int.le_of_lt hDd)
      (Frac.le_trans (Frac.eqv_le_congr_left (Frac.eqv_symm hEqL) h1) (Frac.le_of_eqv hE3))
    have hMR : Frac.eqv
        (Frac.ofInt D_dyn * Frac.ofDyadic (minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) (D_dyn * D_b) (Int.mul_pos hDd hDb))
        (Frac.ofDyadic (minLinearSum fs.coeffs xLo xHi + (fs.const - fs.err) * D_b) D_b hDb) := by
      simp [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]; ac_rfl
    exact frac_le_of_mul_pos_left hDd (Frac.le_trans (Frac.eqv_le_congr_right hMR hm) hSc.1)
  · have h1 : Frac.ofDyadic ((maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) * D_tr)
        (D_tr * D_dyn * D_b) hPosTot ≤
        Frac.ofDyadic (bNum * D_dyn * D_b) (D_tr * D_dyn * D_b) hPosTot := by
      simp only [Frac.le_def, Frac.ofDyadic]
      exact Int.mul_le_mul_of_nonneg_right hHiT (Int.le_of_lt hPosTot)
    have hEqR : Frac.eqv (Frac.ofDyadic (bNum * D_dyn * D_b) (D_tr * D_dyn * D_b) hPosTot)
        (Frac.ofDyadic bNum D_tr hTr) := by
      simp [Frac.eqv, Frac.ofDyadic]; ac_rfl
    have hE3 : Frac.eqv
        (Frac.ofDyadic (maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) (D_dyn * D_b) (Int.mul_pos hDd hDb))
        (Frac.ofDyadic ((maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) * D_tr)
          (D_tr * D_dyn * D_b) hPosTot) := by
      simp [Frac.eqv, Frac.ofDyadic]; ac_rfl
    have hMR : Frac.eqv (Frac.ofDyadic (maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) D_b hDb)
        (Frac.ofInt D_dyn * Frac.ofDyadic (maxLinearSum fs.coeffs xLo xHi + (fs.const + fs.err) * D_b) (D_dyn * D_b) (Int.mul_pos hDd hDb)) := by
      simp [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den]; ac_rfl
    have h2' := frac_le_of_mul_pos_left hDd (Frac.le_trans hSc.2 (Frac.le_of_eqv hMR))
    exact Frac.le_trans h2' (Frac.le_trans (Frac.eqv_le_congr_left (Frac.eqv_symm hE3) h1) (Frac.le_of_eqv hEqR))

theorem aff_scale_signed_bounds {D_dyn s : Int} {x : List Frac} {val : Frac} {fm : AffForm}
    (hFm : AffEnclosed D_dyn x val fm) :
    (Frac.ofInt s * (dotIntFrac fm.coeffs x + Frac.ofInt fm.const)) - Frac.ofInt (absInt s * fm.err) ≤
      Frac.ofInt s * (Frac.ofInt D_dyn * val) ∧
    Frac.ofInt s * (Frac.ofInt D_dyn * val) ≤
      (Frac.ofInt s * (dotIntFrac fm.coeffs x + Frac.ofInt fm.const)) + Frac.ofInt (absInt s * fm.err) := by
  by_cases hs : 0 ≤ s
  · have habs : absInt s = s := by simp [absInt, hs]
    rw [habs]
    have hm1 := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt s) (by simp [Frac.ofInt]; exact hs) hFm.2.2.1
    have hm2 := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt s) (by simp [Frac.ofInt]; exact hs) hFm.2.2.2
    have hEqL : Frac.eqv (Frac.ofInt s * ((dotIntFrac fm.coeffs x + Frac.ofInt fm.const) - Frac.ofInt fm.err))
        (Frac.ofInt s * (dotIntFrac fm.coeffs x + Frac.ofInt fm.const) - Frac.ofInt (s * fm.err)) := by
      have s1 := Frac.mul_sub_eqv (Frac.ofInt s) (dotIntFrac fm.coeffs x + Frac.ofInt fm.const) (Frac.ofInt fm.err)
      have s2 : Frac.eqv (Frac.ofInt s * Frac.ofInt fm.err) (Frac.ofInt (s * fm.err)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
      exact Frac.eqv_trans s1 (Frac.sub_eqv_congr (Frac.eqv_refl _) s2)
    have hEqR : Frac.eqv (Frac.ofInt s * ((dotIntFrac fm.coeffs x + Frac.ofInt fm.const) + Frac.ofInt fm.err))
        (Frac.ofInt s * (dotIntFrac fm.coeffs x + Frac.ofInt fm.const) + Frac.ofInt (s * fm.err)) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt s) (dotIntFrac fm.coeffs x + Frac.ofInt fm.const) (Frac.ofInt fm.err)
      have s2 : Frac.eqv (Frac.ofInt s * Frac.ofInt fm.err) (Frac.ofInt (s * fm.err)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
      exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_refl _) s2)
    exact ⟨Frac.eqv_le_congr_left hEqL hm1, Frac.eqv_le_congr_right hEqR hm2⟩
  · have hns : s ≤ 0 := by omega
    have habs : absInt s = -s := by simp [absInt, hs]
    rw [habs]
    let d := dotIntFrac fm.coeffs x + Frac.ofInt fm.const
    constructor
    · have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (-s)) (by simp [Frac.ofInt, hns]) hFm.2.2.2
      have hn := Frac.neg_le_neg hm
      have hEL : Frac.eqv (-(Frac.ofInt (-s) * (d + Frac.ofInt fm.err)))
          (Frac.ofInt s * d - Frac.ofInt ((-s) * fm.err)) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.sub_num, Frac.sub_den,
                   Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
        simp only [Int.mul_add, Int.add_mul, Int.neg_mul, Int.neg_add, Int.neg_neg]; ac_rfl
      have hER : Frac.eqv (-(Frac.ofInt (-s) * (Frac.ofInt D_dyn * val)))
          (Frac.ofInt s * (Frac.ofInt D_dyn * val)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den, Int.neg_mul]
      exact Frac.eqv_le_congr_right hER (Frac.eqv_le_congr_left hEL hn)
    · have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (-s)) (by simp [Frac.ofInt, hns]) hFm.2.2.1
      have hn := Frac.neg_le_neg hm
      have hEL : Frac.eqv (-(Frac.ofInt (-s) * (Frac.ofInt D_dyn * val)))
          (Frac.ofInt s * (Frac.ofInt D_dyn * val)) := by
        simp [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den, Int.neg_mul]
      have hER : Frac.eqv (-(Frac.ofInt (-s) * (d - Frac.ofInt fm.err)))
          (Frac.ofInt s * d + Frac.ofInt ((-s) * fm.err)) := by
        simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.sub_num, Frac.sub_den,
                   Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
        simp only [Int.mul_add, Int.add_mul, Int.neg_mul, Int.mul_neg, Int.neg_add, Int.neg_neg]; ac_rfl
      exact Frac.eqv_le_congr_right hER (Frac.eqv_le_congr_left hEL hn)

theorem trig_step_envelope_sound {B_work B_dyn : Nat} {xLo xHi : List Int} {x : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    {vs outVal : Frac} {fs f : AffForm} (hFs : AffEnclosed (pow2Int B_dyn) x vs fs)
    {sl cn er : Frac}
    (hTrL : sl * vs + cn - er ≤ outVal) (hTrU : outVal ≤ sl * vs + cn + er)
    (hCmp : checkAffCompare xLo xHi (pow2Int B_work) (sl.den * cn.den * er.den)
      (vecScale (cn.den * er.den * sl.num) fs.coeffs)
      ((cn.den * er.den * sl.num) * fs.const + sl.den * er.den * pow2Int B_dyn * cn.num)
      (cn.den * er.den * absInt sl.num * fs.err + sl.den * cn.den * pow2Int B_dyn * er.num) 1 f = true) :
    (dotIntFrac f.coeffs x + Frac.ofInt f.const) - Frac.ofInt f.err ≤ Frac.ofInt (pow2Int B_dyn) * outVal ∧
    Frac.ofInt (pow2Int B_dyn) * outVal ≤ (dotIntFrac f.coeffs x + Frac.ofInt f.const) + Frac.ofInt f.err := by
  let D_dyn := pow2Int B_dyn
  have hDd := pow2Int_pos B_dyn
  let K := sl.den * cn.den * er.den
  let S := cn.den * er.den * sl.num
  let cOff := sl.den * er.den * D_dyn * cn.num
  let e1 := cn.den * er.den * absInt sl.num * fs.err
  let e2 := sl.den * cn.den * D_dyn * er.num
  let eStep := e1 + e2
  have hKpos : 0 < K := Int.mul_pos (Int.mul_pos sl.den_pos cn.den_pos) er.den_pos
  have hKDPos : 0 < K * D_dyn := Int.mul_pos hKpos hDd
  have hCePos : 0 ≤ cn.den * er.den := Int.mul_nonneg (Int.le_of_lt cn.den_pos) (Int.le_of_lt er.den_pos)
  have hAbsS : absInt S = cn.den * er.den * absInt sl.num := by
    by_cases hsl : 0 ≤ sl.num
    · have hS0 : 0 ≤ S := Int.mul_nonneg hCePos hsl
      simp [absInt, hsl, hS0, S]
    · have hS0 : ¬ 0 ≤ S := by
        intro hle
        have : sl.num < 0 := by omega
        have hn : S < 0 := Int.mul_neg_of_pos_of_neg (Int.mul_pos cn.den_pos er.den_pos) this
        omega
      simp only [absInt, hsl, hS0, ↓reduceIte, S]
      rw [Int.mul_neg]
  have hScB := aff_scale_signed_bounds (s := S) hFs
  rw [hAbsS] at hScB
  let L_s := Frac.ofInt S * (dotIntFrac fs.coeffs x + Frac.ofInt fs.const)
  have hLsEq : Frac.eqv L_s (dotIntFrac (vecScale S fs.coeffs) x + Frac.ofInt (S * fs.const)) := by
    have s1 := Frac.mul_add_eqv (Frac.ofInt S) (dotIntFrac fs.coeffs x) (Frac.ofInt fs.const)
    have s2 := dotIntFrac_vecScale S fs.coeffs x
    have s3 : Frac.eqv (Frac.ofInt S * Frac.ofInt fs.const) (Frac.ofInt (S * fs.const)) := by
      simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]
    exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_symm s2) s3)
  have hProdEq : Frac.eqv (Frac.ofInt (K * D_dyn) * (sl * vs)) (Frac.ofInt S * (Frac.ofInt D_dyn * vs)) := by
    simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul, K, S]
    ac_rfl
  have hCnEq : Frac.eqv (Frac.ofInt (K * D_dyn) * cn) (Frac.ofInt cOff) := by
    simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one, K, cOff]
    ac_rfl
  have hErEq : Frac.eqv (Frac.ofInt (K * D_dyn) * er) (Frac.ofInt e2) := by
    simp only [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one, K, e2]
    ac_rfl
  have hMulAssocOut : Frac.eqv (Frac.ofInt (K * D_dyn) * outVal) (Frac.ofInt K * (Frac.ofInt D_dyn * outVal)) := by
    simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
  have hzL : (dotIntFrac (vecScale S fs.coeffs) x + Frac.ofInt (S * fs.const + cOff)) - Frac.ofInt eStep ≤
      Frac.ofInt K * (Frac.ofInt D_dyn * outVal) := by
    have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (K * D_dyn))
      (by simp [Frac.ofInt]; exact Int.le_of_lt hKDPos) hTrL
    have hDistL : Frac.eqv (Frac.ofInt (K * D_dyn) * (sl * vs + cn - er))
        (Frac.ofInt S * (Frac.ofInt D_dyn * vs) + (Frac.ofInt cOff - Frac.ofInt e2)) := by
      have s1 := Frac.mul_sub_eqv (Frac.ofInt (K * D_dyn)) (sl * vs + cn) er
      have s2 := Frac.mul_add_eqv (Frac.ofInt (K * D_dyn)) (sl * vs) cn
      have s3 := Frac.sub_eqv_congr (Frac.eqv_trans s2 (Frac.add_eqv_congr hProdEq hCnEq)) hErEq
      have s4 := Frac.eqv_trans s1 s3
      exact Frac.eqv_trans s4 (Frac.add_assoc_eqv _ _ _)
    have hAdd := Frac.add_le_add hScB.1 (Frac.le_refl (Frac.ofInt cOff - Frac.ofInt e2))
    have hComb := Frac.le_trans hAdd (Frac.le_trans (Frac.le_of_eqv (Frac.eqv_symm hDistL)) hm)
    have hFinL : Frac.eqv ((dotIntFrac (vecScale S fs.coeffs) x + Frac.ofInt (S * fs.const + cOff)) - Frac.ofInt eStep)
        ((L_s - Frac.ofInt e1) + (Frac.ofInt cOff - Frac.ofInt e2)) := by
      have hSw := Frac.add_swap_mid_eqv L_s (-Frac.ofInt e1) (Frac.ofInt cOff) (-Frac.ofInt e2)
      have hLc : Frac.eqv (L_s + Frac.ofInt cOff) (dotIntFrac (vecScale S fs.coeffs) x + Frac.ofInt (S * fs.const + cOff)) := by
        have o1 : Frac.eqv (Frac.ofInt (S * fs.const) + Frac.ofInt cOff) (Frac.ofInt (S * fs.const + cOff)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den]
        exact Frac.eqv_trans (Frac.add_eqv_congr hLsEq (Frac.eqv_refl _)) (Frac.eqv_trans (Frac.add_assoc_eqv _ _ _)
          (Frac.add_eqv_congr (Frac.eqv_refl _) o1))
      have hEc : Frac.eqv (-Frac.ofInt e1 + (-Frac.ofInt e2)) (-Frac.ofInt eStep) := by
        have hE : -e1 + -e2 = -(e1 + e2) := by omega
        simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.add_num, Frac.add_den,
                   Int.mul_one, Int.one_mul, eStep]
        exact hE
      exact Frac.eqv_symm (Frac.eqv_trans hSw (Frac.add_eqv_congr hLc hEc))
    exact Frac.eqv_le_congr_right hMulAssocOut (Frac.eqv_le_congr_left (Frac.eqv_symm hFinL) hComb)
  have hzU : Frac.ofInt K * (Frac.ofInt D_dyn * outVal) ≤
      (dotIntFrac (vecScale S fs.coeffs) x + Frac.ofInt (S * fs.const + cOff)) + Frac.ofInt eStep := by
    have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (K * D_dyn))
      (by simp [Frac.ofInt]; exact Int.le_of_lt hKDPos) hTrU
    have hDistU : Frac.eqv (Frac.ofInt (K * D_dyn) * (sl * vs + cn + er))
        (Frac.ofInt S * (Frac.ofInt D_dyn * vs) + (Frac.ofInt cOff + Frac.ofInt e2)) := by
      have s1 := Frac.mul_add_eqv (Frac.ofInt (K * D_dyn)) (sl * vs + cn) er
      have s2 := Frac.mul_add_eqv (Frac.ofInt (K * D_dyn)) (sl * vs) cn
      have s3 := Frac.add_eqv_congr (Frac.eqv_trans s2 (Frac.add_eqv_congr hProdEq hCnEq)) hErEq
      have s4 := Frac.eqv_trans s1 s3
      exact Frac.eqv_trans s4 (Frac.add_assoc_eqv _ _ _)
    have hAdd := Frac.add_le_add hScB.2 (Frac.le_refl (Frac.ofInt cOff + Frac.ofInt e2))
    have hComb := Frac.le_trans hm (Frac.le_trans (Frac.le_of_eqv hDistU) hAdd)
    have hFinU : Frac.eqv ((L_s + Frac.ofInt e1) + (Frac.ofInt cOff + Frac.ofInt e2))
        ((dotIntFrac (vecScale S fs.coeffs) x + Frac.ofInt (S * fs.const + cOff)) + Frac.ofInt eStep) := by
      have hSw := Frac.add_swap_mid_eqv L_s (Frac.ofInt e1) (Frac.ofInt cOff) (Frac.ofInt e2)
      have hLc : Frac.eqv (L_s + Frac.ofInt cOff) (dotIntFrac (vecScale S fs.coeffs) x + Frac.ofInt (S * fs.const + cOff)) := by
        have o1 : Frac.eqv (Frac.ofInt (S * fs.const) + Frac.ofInt cOff) (Frac.ofInt (S * fs.const + cOff)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den]
        exact Frac.eqv_trans (Frac.add_eqv_congr hLsEq (Frac.eqv_refl _)) (Frac.eqv_trans (Frac.add_assoc_eqv _ _ _)
          (Frac.add_eqv_congr (Frac.eqv_refl _) o1))
      have hEc : Frac.eqv (Frac.ofInt e1 + Frac.ofInt e2) (Frac.ofInt eStep) := by
        simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, eStep]
      exact Frac.eqv_trans hSw (Frac.add_eqv_congr hLc hEc)
    exact Frac.eqv_le_congr_right hFinU (Frac.eqv_le_congr_left hMulAssocOut hComb)
  have hRes := checkAffCompare_sound hx hCmp hzL hzU
  exact ⟨Frac.le_trans hRes.1 (Frac.le_of_eqv (Frac.one_mul_eqv _)),
         Frac.le_trans (Frac.le_of_eqv (Frac.eqv_symm (Frac.one_mul_eqv _))) hRes.2⟩

theorem invNonzero_scale_pos {k : Int} (hk : 0 < k) {v : Frac} (hv : 0 < v.num) :
    Frac.eqv (Frac.invNonzero v) (Frac.ofInt k * Frac.invNonzero (Frac.ofInt k * v)) := by
  have hkv : 0 < k * v.num := Int.mul_pos hk hv
  simp only [Frac.eqv, Frac.invNonzero, Frac.ofInt, Frac.mul_num, Frac.mul_den, hv, hkv, ↓reduceDIte, Int.one_mul]
  ac_rfl

theorem checkDynStep_sound {B_work B_dyn : Nat} {xLo xHi : List Int} {x : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (oracle : TrigOracle) (ctrl : Option DyadicMLP)
    {ctrlCerts : List (List Int × LinearLBCert × LinearLBCert)}
    (hCtrl : CtrlCertsSound ctrl x ctrlCerts)
    {vals : List Frac} {forms : List AffForm}
    (hTr : TraceEnclosed (pow2Int B_dyn) x vals forms)
    (op : PlantOp) (st : TraceStep)
    (hok : checkDynStep B_work B_dyn xLo xHi ctrlCerts forms op st = true) :
    AffEnclosed (pow2Int B_dyn) x (evalPlantOp oracle ctrl x vals op) st.form := by
  let D_b := pow2Int B_work
  let D_dyn := pow2Int B_dyn
  have hDb := pow2Int_pos B_work
  have hDd := pow2Int_pos B_dyn
  have hxLen := inBoxList_length_lo hx
  unfold checkDynStep at hok
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨hErr0, hFLen0⟩, hBody⟩
  have hFLen : st.form.coeffs.length = x.length := hFLen0.trans hxLen.symm
  refine ⟨hFLen, hErr0, ?_⟩
  cases op with
  | state j =>
    simp only [evalPlantOp, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBody ⊢
    rcases hBody with ⟨⟨hj, hU⟩, hC⟩
    have hjx : j < x.length := Nat.lt_of_lt_of_eq hj hxLen.symm
    have hdot := dotIntFrac_unitVecAt j D_dyn x hjx
    rw [hxLen] at hdot
    rw [hU, hC]
    have hE0 : Frac.eqv (dotIntFrac (unitVecAt j xLo.length D_dyn) x + Frac.ofInt 0)
        (Frac.ofInt D_dyn * x.getD j Frac.zero) :=
      Frac.eqv_trans (Frac.add_zero_eqv _) hdot
    have hNonneg : Frac.zero ≤ Frac.ofInt st.form.err := by simp [Frac.le_def, Frac.zero, Frac.ofInt, hErr0]
    constructor
    · have hS := Frac.add_le_add (Frac.le_of_eqv hE0) (Frac.neg_le_neg hNonneg)
      have hZ : Frac.eqv (Frac.ofInt D_dyn * x.getD j Frac.zero + (-Frac.zero)) (Frac.ofInt D_dyn * x.getD j Frac.zero) := by
        simp [Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.add_num, Frac.add_den]
      exact Frac.le_trans hS (Frac.le_of_eqv hZ)
    · have hS := Frac.add_le_add (Frac.le_of_eqv (Frac.eqv_symm hE0)) hNonneg
      exact Frac.le_trans (Frac.le_of_eqv (Frac.eqv_symm (Frac.add_zero_eqv _))) hS
  | ctrl k =>
    simp only [evalPlantOp] at hBody ⊢
    by_cases hci : st.auxA.toNat < ctrlCerts.length
    · simp only [hci, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBody
      rcases hBody with ⟨⟨⟨⟨⟨⟨_, hkLen⟩, hU⟩, hBwL⟩, hBwH⟩, hCkL⟩, hCkU⟩
      have hPair := CtrlCertsSound_getD hCtrl hci
      rcases hPair with ⟨cm, hCtrlEq, hOutLen, hLB, hUB⟩
      subst hCtrlEq
      let p := ctrlCerts.getD st.auxA.toNat ([], defaultLinearCert, defaultLinearCert)
      let cVec := p.1
      let cLo := p.2.1
      let cNegHi := p.2.2
      have hkOut : k < (evalMLPQ cm x).length := Nat.lt_of_lt_of_eq hkLen hOutLen.symm
      have hDotU : Frac.eqv (dotIntFrac cVec (evalMLPQ cm x)) ((evalMLPQ cm x).getD k Frac.zero) := by
        have hu := dotIntFrac_unitVecAt k 1 (evalMLPQ cm x) hkOut
        have hVecEq : unitVecAt k (evalMLPQ cm x).length 1 = cVec := by
          dsimp only [cVec, p]
          rw [hOutLen]
          exact hU.symm
        rw [hVecEq] at hu
        exact Frac.eqv_trans hu (Frac.one_mul_eqv _)
      let D_aL := pow2Int cLo.B_a
      let D_aH := pow2Int cNegHi.B_a
      have hzL : dotIntFrac (vecScale (D_dyn * D_b) cLo.A_lo) x + Frac.ofInt (D_dyn * cLo.d_lo) ≤
          Frac.ofInt (D_b * D_aL) * (Frac.ofInt D_dyn * (evalMLPQ cm x).getD k Frac.zero) := by
        have hSc1 : dotIntFrac cLo.A_lo x + Frac.ofDyadic cLo.d_lo D_b hDb ≤
            Frac.ofInt D_aL * (evalMLPQ cm x).getD k Frac.zero := by
          have hLB' : dotIntFrac cLo.A_lo x + Frac.ofDyadic cLo.d_lo D_b hDb ≤
              Frac.ofInt D_aL * dotIntFrac cVec (evalMLPQ cm x) := by
            have hEqBw : cLo.B_work = B_work := hBwL
            dsimp only [cLo, cVec, p, List.getD, Option.getD] at hLB hEqBw ⊢
            rw [hEqBw] at hLB
            exact hLB
          exact Frac.eqv_le_congr_right (Frac.mul_eqv_congr_left (by simp [Frac.ofInt]; exact Int.le_of_lt (pow2Int_pos _)) hDotU) hLB'
        have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (D_dyn * D_b))
          (by simp [Frac.ofInt]; exact Int.mul_nonneg (Int.le_of_lt hDd) (Int.le_of_lt hDb)) hSc1
        have hEqL : Frac.eqv (Frac.ofInt (D_dyn * D_b) * (dotIntFrac cLo.A_lo x + Frac.ofDyadic cLo.d_lo D_b hDb))
            (dotIntFrac (vecScale (D_dyn * D_b) cLo.A_lo) x + Frac.ofInt (D_dyn * cLo.d_lo)) := by
          have s1 := Frac.mul_add_eqv (Frac.ofInt (D_dyn * D_b)) (dotIntFrac cLo.A_lo x) (Frac.ofDyadic cLo.d_lo D_b hDb)
          have s2 := dotIntFrac_vecScale (D_dyn * D_b) cLo.A_lo x
          have s3 : Frac.eqv (Frac.ofInt (D_dyn * D_b) * Frac.ofDyadic cLo.d_lo D_b hDb) (Frac.ofInt (D_dyn * cLo.d_lo)) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
            ac_rfl
          exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_symm s2) s3)
        have hEqR : Frac.eqv (Frac.ofInt (D_dyn * D_b) * (Frac.ofInt D_aL * (evalMLPQ cm x).getD k Frac.zero))
            (Frac.ofInt (D_b * D_aL) * (Frac.ofInt D_dyn * (evalMLPQ cm x).getD k Frac.zero)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
        exact Frac.eqv_le_congr_right hEqR (Frac.eqv_le_congr_left hEqL hm)
      have hzU : Frac.ofInt (D_b * D_aH) * (Frac.ofInt D_dyn * (evalMLPQ cm x).getD k Frac.zero) ≤
          dotIntFrac (vecScale (D_dyn * D_b) (vecNeg cNegHi.A_lo)) x + Frac.ofInt (D_dyn * (-cNegHi.d_lo)) := by
        have hV := dotIntFrac_vecNeg cNegHi.A_lo x
        have hSc1 : Frac.ofInt D_aH * (evalMLPQ cm x).getD k Frac.zero ≤
            dotIntFrac (vecNeg cNegHi.A_lo) x + Frac.ofDyadic (-cNegHi.d_lo) D_b hDb := by
          have hUB' : Frac.ofInt D_aH * dotIntFrac cVec (evalMLPQ cm x) ≤
              -(dotIntFrac cNegHi.A_lo x + Frac.ofDyadic cNegHi.d_lo D_b hDb) := by
            have hEqBw : cNegHi.B_work = B_work := hBwH
            dsimp only [cNegHi, cVec, p, List.getD, Option.getD] at hUB hEqBw ⊢
            rw [hEqBw] at hUB
            exact hUB
          have hR : Frac.eqv (-(dotIntFrac cNegHi.A_lo x + Frac.ofDyadic cNegHi.d_lo D_b hDb))
              (dotIntFrac (vecNeg cNegHi.A_lo) x + Frac.ofDyadic (-cNegHi.d_lo) D_b hDb) := by
            have na := frac_neg_add_eqv (dotIntFrac cNegHi.A_lo x) (Frac.ofDyadic cNegHi.d_lo D_b hDb)
            have nd : Frac.eqv (-Frac.ofDyadic cNegHi.d_lo D_b hDb) (Frac.ofDyadic (-cNegHi.d_lo) D_b hDb) := by
              simp [Frac.eqv, Frac.neg_num, Frac.neg_den, Frac.ofDyadic]
            exact Frac.eqv_trans na (Frac.add_eqv_congr (Frac.eqv_symm hV) nd)
          exact Frac.eqv_le_congr_left (frac_mul_eqv_congr_left_any (Frac.ofInt D_aH) hDotU)
            (Frac.eqv_le_congr_right hR hUB')
        have hm := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (D_dyn * D_b))
          (by simp [Frac.ofInt]; exact Int.mul_nonneg (Int.le_of_lt hDd) (Int.le_of_lt hDb)) hSc1
        have hEqL : Frac.eqv (Frac.ofInt (D_dyn * D_b) * (Frac.ofInt D_aH * (evalMLPQ cm x).getD k Frac.zero))
            (Frac.ofInt (D_b * D_aH) * (Frac.ofInt D_dyn * (evalMLPQ cm x).getD k Frac.zero)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
        have hEqR : Frac.eqv (Frac.ofInt (D_dyn * D_b) * (dotIntFrac (vecNeg cNegHi.A_lo) x + Frac.ofDyadic (-cNegHi.d_lo) D_b hDb))
            (dotIntFrac (vecScale (D_dyn * D_b) (vecNeg cNegHi.A_lo)) x + Frac.ofInt (D_dyn * (-cNegHi.d_lo))) := by
          have s1 := Frac.mul_add_eqv (Frac.ofInt (D_dyn * D_b)) (dotIntFrac (vecNeg cNegHi.A_lo) x) (Frac.ofDyadic (-cNegHi.d_lo) D_b hDb)
          have s2 := dotIntFrac_vecScale (D_dyn * D_b) (vecNeg cNegHi.A_lo) x
          have s3 : Frac.eqv (Frac.ofInt (D_dyn * D_b) * Frac.ofDyadic (-cNegHi.d_lo) D_b hDb) (Frac.ofInt (D_dyn * (-cNegHi.d_lo))) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
            ac_rfl
          exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_symm s2) s3)
        exact Frac.eqv_le_congr_right hEqR (Frac.eqv_le_congr_left hEqL hm)
      have hResL := checkAffLower_sound hx hCkL hzL
      have hResU := checkAffUpper_sound hx hCkU hzU
      exact ⟨Frac.le_trans hResL (Frac.le_of_eqv (Frac.one_mul_eqv _)),
             Frac.le_trans (Frac.le_of_eqv (Frac.eqv_symm (Frac.one_mul_eqv _))) hResU⟩
    · simp only [hci, ↓reduceIte] at hBody; cases hBody
  | linComb scaleDen terms constNum =>
    simp only [evalPlantOp, Bool.and_eq_true, decide_eq_true_eq] at hBody ⊢
    rcases hBody with ⟨⟨hSdPos, hOkSum⟩, hCmp⟩
    have hSum := sumLinTerms_sound hTr (dim := xLo.length) hxLen.symm terms constNum hOkSum
    simp only [hSdPos, ↓reduceDIte]
    let acc := terms.foldl (fun s (w, r) => s + Frac.ofInt w * vals.getD r Frac.zero) (Frac.ofInt constNum)
    have hScale : Frac.eqv (Frac.ofInt scaleDen * (Frac.ofInt D_dyn * (Frac.ofDyadic 1 scaleDen hSdPos * acc)))
        (Frac.ofInt D_dyn * acc) := by
      simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
      ac_rfl
    have hzL := Frac.le_trans hSum.2.2.1 (Frac.le_of_eqv (Frac.eqv_symm hScale))
    have hzU := Frac.le_trans (Frac.le_of_eqv hScale) hSum.2.2.2
    have hRes := checkAffCompare_sound hx hCmp hzL hzU
    exact ⟨Frac.le_trans hRes.1 (Frac.le_of_eqv (Frac.one_mul_eqv _)),
           Frac.le_trans (Frac.le_of_eqv (Frac.eqv_symm (Frac.one_mul_eqv _))) hRes.2⟩
  | sinStep src =>
    simp only [evalPlantOp] at hBody ⊢
    by_cases hSrc : src < forms.length
    · simp only [hSrc, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBody
      rcases hBody with ⟨⟨⟨⟨_, _⟩, hLoT⟩, hHiT⟩, hCmp⟩
      have hFs := TraceEnclosed_getD hTr hSrc
      have hBounds := aff_interval_bounds hDb hDd (pow2Int_pos st.auxBits) hx hFs hLoT hHiT
      have hTrig := trigSinEnvelopeFrac_eq oracle _ _ _ hBounds.1 hBounds.2
      exact trig_step_envelope_sound hx hFs hTrig.1 hTrig.2 hCmp
    · rw [if_neg hSrc] at hBody; cases hBody
  | cosStep src =>
    simp only [evalPlantOp] at hBody ⊢
    by_cases hSrc : src < forms.length
    · simp only [hSrc, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBody
      rcases hBody with ⟨⟨⟨⟨_, _⟩, hLoT⟩, hHiT⟩, hCmp⟩
      have hFs := TraceEnclosed_getD hTr hSrc
      have hBounds := aff_interval_bounds hDb hDd (pow2Int_pos st.auxBits) hx hFs hLoT hHiT
      have hTrig := trigCosEnvelopeFrac_eq oracle _ _ _ hBounds.1 hBounds.2
      exact trig_step_envelope_sound hx hFs hTrig.1 hTrig.2 hCmp
    · rw [if_neg hSrc] at hBody; cases hBody
  | mulStep r1 r2 =>
    simp only [evalPlantOp] at hBody ⊢
    by_cases hR : r1 < forms.length ∧ r2 < forms.length
    · rw [ite_eq_left_iff.mpr (fun hn => False.elim (hn hR))] at hBody
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBody
      rcases hBody with ⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hQ0⟩, hQLe⟩, hCmp⟩
      have hF1 := TraceEnclosed_getD hTr hR.1
      have hF2 := TraceEnclosed_getD hTr hR.2
      let f1 := forms.getD r1 ⟨[], 0, 0⟩
      let f2 := forms.getD r2 ⟨[], 0, 0⟩
      let u := vals.getD r1 Frac.zero
      let v := vals.getD r2 Frac.zero
      let u0 := st.auxA
      let v0 := st.auxB
      let U := Frac.ofInt D_dyn * u
      let V := Frac.ofInt D_dyn * v
      let U0 := Frac.ofInt u0
      let V0 := Frac.ofInt v0
      let uMin := minLinearSum f1.coeffs xLo xHi + (f1.const - f1.err) * D_b
      let uMax := maxLinearSum f1.coeffs xLo xHi + (f1.const + f1.err) * D_b
      let hu1 := uMax - u0 * D_b
      let hu2 := u0 * D_b - uMin
      let hu := if hu1 ≤ hu2 then hu2 else hu1
      let vMin := minLinearSum f2.coeffs xLo xHi + (f2.const - f2.err) * D_b
      let vMax := maxLinearSum f2.coeffs xLo xHi + (f2.const + f2.err) * D_b
      let hv1 := vMax - v0 * D_b
      let hv2 := v0 * D_b - vMin
      let hv := if hv1 ≤ hv2 then hv2 else hv1
      let Q := ceilDiv (hu * hv) (D_b * D_b)
      let A_s := vecAdd (vecScale v0 f1.coeffs) (vecScale u0 f2.coeffs)
      let c_s := v0 * f1.const + u0 * f2.const - u0 * v0
      let e_s := absInt v0 * f1.err + absInt u0 * f2.err + Q
      have hB1 := aff_scaled_bounds hDb hx hF1
      have hB2 := aff_scaled_bounds hDb hx hF2
      have hHu1 : hu1 ≤ hu := by dsimp only [hu]; split <;> omega
      have hHu2 : hu2 ≤ hu := by dsimp only [hu]; split <;> omega
      have hHv1 : hv1 ≤ hv := by dsimp only [hv]; split <;> omega
      have hHv2 : hv2 ≤ hv := by dsimp only [hv]; split <;> omega
      let hUf := Frac.ofDyadic hu D_b hDb
      let hVf := Frac.ofDyadic hv D_b hDb
      have hUBounds : -hUf ≤ U - U0 ∧ U - U0 ≤ hUf := by
        constructor
        · have h1 := Frac.add_le_add hB1.1 (Frac.le_refl (-U0))
          have hL : -hUf ≤ Frac.ofDyadic uMin D_b hDb + (-U0) := by
            simp only [Frac.le_def, hUf, U0, Frac.neg_num, Frac.neg_den, Frac.ofDyadic, Frac.ofInt,
                       Frac.add_num, Frac.add_den, Int.one_mul, Int.mul_one]
            have h0 : (-hu) ≤ (uMin - u0 * D_b) := by dsimp only [hu2] at hHu2; omega
            have h0m := Int.mul_le_mul_of_nonneg_right h0 (Int.le_of_lt hDb)
            simp only [Int.sub_mul, Int.add_mul, Int.neg_mul] at h0m ⊢
            exact h0m
          exact Frac.le_trans hL h1
        · have h1 := Frac.add_le_add hB1.2 (Frac.le_refl (-U0))
          have hR : Frac.ofDyadic uMax D_b hDb + (-U0) ≤ hUf := by
            simp only [Frac.le_def, hUf, U0, Frac.neg_num, Frac.neg_den, Frac.ofDyadic, Frac.ofInt,
                       Frac.add_num, Frac.add_den, Int.one_mul, Int.mul_one]
            have h0 : (uMax - u0 * D_b) ≤ hu := hHu1
            have h0m := Int.mul_le_mul_of_nonneg_right h0 (Int.le_of_lt hDb)
            simp only [Int.sub_mul, Int.add_mul, Int.neg_mul] at h0m ⊢
            exact h0m
          exact Frac.le_trans h1 hR
      have hVBounds : -hVf ≤ V - V0 ∧ V - V0 ≤ hVf := by
        constructor
        · have h1 := Frac.add_le_add hB2.1 (Frac.le_refl (-V0))
          have hL : -hVf ≤ Frac.ofDyadic vMin D_b hDb + (-V0) := by
            simp only [Frac.le_def, hVf, V0, Frac.neg_num, Frac.neg_den, Frac.ofDyadic, Frac.ofInt,
                       Frac.add_num, Frac.add_den, Int.one_mul, Int.mul_one]
            have h0 : (-hv) ≤ (vMin - v0 * D_b) := by dsimp only [hv2] at hHv2; omega
            have h0m := Int.mul_le_mul_of_nonneg_right h0 (Int.le_of_lt hDb)
            simp only [Int.sub_mul, Int.add_mul, Int.neg_mul] at h0m ⊢
            exact h0m
          exact Frac.le_trans hL h1
        · have h1 := Frac.add_le_add hB2.2 (Frac.le_refl (-V0))
          have hR : Frac.ofDyadic vMax D_b hDb + (-V0) ≤ hVf := by
            simp only [Frac.le_def, hVf, V0, Frac.neg_num, Frac.neg_den, Frac.ofDyadic, Frac.ofInt,
                       Frac.add_num, Frac.add_den, Int.one_mul, Int.mul_one]
            have h0 : (vMax - v0 * D_b) ≤ hv := hHv1
            have h0m := Int.mul_le_mul_of_nonneg_right h0 (Int.le_of_lt hDb)
            simp only [Int.sub_mul, Int.add_mul, Int.neg_mul] at h0m ⊢
            exact h0m
          exact Frac.le_trans h1 hR
      have hProdAbs := Frac.mul_abs_bounds hUBounds.1 hUBounds.2 hVBounds.1 hVBounds.2
      have hHVLeQ : hUf * hVf ≤ Frac.ofInt Q := by
        simp only [Frac.le_def, hUf, hVf, Frac.ofDyadic, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.mul_one]
        exact hQLe
      have hProdQ : -Frac.ofInt Q ≤ (U - U0) * (V - V0) ∧ (U - U0) * (V - V0) ≤ Frac.ofInt Q :=
        ⟨Frac.le_trans (Frac.neg_le_neg hHVLeQ) hProdAbs.1, Frac.le_trans hProdAbs.2 hHVLeQ⟩
      have hScV0 := aff_scale_signed_bounds (s := v0) hF1
      have hScU0 := aff_scale_signed_bounds (s := u0) hF2
      have hCenter := Frac.mul_center_eqv U V U0 V0
      have hUVScale : Frac.eqv (U * V) (Frac.ofInt D_dyn * (Frac.ofInt D_dyn * (u * v))) := by
        simp only [Frac.eqv, U, V, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
      have hLenSc : (vecScale v0 f1.coeffs).length = (vecScale u0 f2.coeffs).length := by
        have hLen1 : f1.coeffs.length = x.length := hF1.1
        have hLen2 : f2.coeffs.length = x.length := hF2.1
        simp only [vecScale, List.length_map]
        rw [hLen1, hLen2]
      have hDotAdd : Frac.eqv (V0 * (dotIntFrac f1.coeffs x + Frac.ofInt f1.const) +
          U0 * (dotIntFrac f2.coeffs x + Frac.ofInt f2.const))
          (dotIntFrac A_s x + Frac.ofInt (v0 * f1.const + u0 * f2.const)) := by
        have l1 : Frac.eqv (V0 * (dotIntFrac f1.coeffs x + Frac.ofInt f1.const))
            (dotIntFrac (vecScale v0 f1.coeffs) x + Frac.ofInt (v0 * f1.const)) := by
          have s1 := Frac.mul_add_eqv V0 (dotIntFrac f1.coeffs x) (Frac.ofInt f1.const)
          have s2 := dotIntFrac_vecScale v0 f1.coeffs x
          have s3 : Frac.eqv (V0 * Frac.ofInt f1.const) (Frac.ofInt (v0 * f1.const)) := by
            simp [Frac.eqv, V0, Frac.ofInt, Frac.mul_num, Frac.mul_den]
          exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_symm s2) s3)
        have l2 : Frac.eqv (U0 * (dotIntFrac f2.coeffs x + Frac.ofInt f2.const))
            (dotIntFrac (vecScale u0 f2.coeffs) x + Frac.ofInt (u0 * f2.const)) := by
          have s1 := Frac.mul_add_eqv U0 (dotIntFrac f2.coeffs x) (Frac.ofInt f2.const)
          have s2 := dotIntFrac_vecScale u0 f2.coeffs x
          have s3 : Frac.eqv (U0 * Frac.ofInt f2.const) (Frac.ofInt (u0 * f2.const)) := by
            simp [Frac.eqv, U0, Frac.ofInt, Frac.mul_num, Frac.mul_den]
          exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_symm s2) s3)
        have hSw := Frac.add_swap_mid_eqv (dotIntFrac (vecScale v0 f1.coeffs) x) (Frac.ofInt (v0 * f1.const))
          (dotIntFrac (vecScale u0 f2.coeffs) x) (Frac.ofInt (u0 * f2.const))
        have hAddC : Frac.eqv (Frac.ofInt (v0 * f1.const) + Frac.ofInt (u0 * f2.const))
            (Frac.ofInt (v0 * f1.const + u0 * f2.const)) := by
          simp [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den]
        exact Frac.eqv_trans (Frac.add_eqv_congr l1 l2) (Frac.eqv_trans hSw (Frac.add_eqv_congr (Frac.eqv_symm (dotIntFrac_vecAdd hLenSc)) hAddC))
      have hConstSub : Frac.eqv ((dotIntFrac A_s x + Frac.ofInt (v0 * f1.const + u0 * f2.const)) - Frac.ofInt (u0 * v0))
          (dotIntFrac A_s x + Frac.ofInt c_s) := by
        have s1 := Frac.add_assoc_eqv (dotIntFrac A_s x) (Frac.ofInt (v0 * f1.const + u0 * f2.const)) (-Frac.ofInt (u0 * v0))
        have s2 : Frac.eqv (Frac.ofInt (v0 * f1.const + u0 * f2.const) - Frac.ofInt (u0 * v0)) (Frac.ofInt c_s) := by
          simp [Frac.eqv, Frac.ofInt, Frac.sub_num, Frac.sub_den, c_s, Int.neg_mul]; omega
        exact Frac.eqv_trans s1 (Frac.add_eqv_congr (Frac.eqv_refl _) s2)
      let L1 := V0 * (dotIntFrac f1.coeffs x + Frac.ofInt f1.const)
      let L2 := U0 * (dotIntFrac f2.coeffs x + Frac.ofInt f2.const)
      let err1 := Frac.ofInt (absInt v0 * f1.err)
      let err2 := Frac.ofInt (absInt u0 * f2.err)
      have hzL : (dotIntFrac A_s x + Frac.ofInt c_s) - Frac.ofInt e_s ≤
          Frac.ofInt D_dyn * (Frac.ofInt D_dyn * (u * v)) := by
        have hS1 := Frac.add_le_add hScV0.1 hScU0.1
        have hS2 := Frac.add_le_add hS1 (Frac.le_refl (-(U0 * V0)))
        have hS3 := Frac.add_le_add hS2 hProdQ.1
        have hR : Frac.eqv (((V0 * U + U0 * V) - U0 * V0) + (U - U0) * (V - V0))
            (Frac.ofInt D_dyn * (Frac.ofInt D_dyn * (u * v))) :=
          Frac.eqv_trans (Frac.eqv_symm hCenter) hUVScale
        have hL : Frac.eqv ((dotIntFrac A_s x + Frac.ofInt c_s) - Frac.ofInt e_s)
            ((((L1 - err1) + (L2 - err2)) + (-(U0 * V0))) + (-Frac.ofInt Q)) := by
          have w1 := Frac.add_swap_mid_eqv L1 (-err1) L2 (-err2)
          -- Even simpler via 3 clean swaps:
          have sA : Frac.eqv (((L1 + (-err1)) + (L2 + (-err2))) + (-(U0 * V0)))
              (((L1 + L2) - U0 * V0) + ((-err1) + (-err2))) := by
            have p1 := Frac.add_eqv_congr w1 (Frac.eqv_refl (-(U0 * V0)))
            have p2 := Frac.add3_swap_eqv (L1 + L2) (-err1 + (-err2)) (-(U0 * V0))
            exact Frac.eqv_trans p1 p2
          have sB := Frac.add_eqv_congr sA (Frac.eqv_refl (-Frac.ofInt Q))
          have sC := Frac.eqv_trans sB (Frac.add_assoc_eqv ((L1 + L2) - U0 * V0) (-err1 + (-err2)) (-Frac.ofInt Q))
          have sUV : Frac.eqv (-(U0 * V0)) (-Frac.ofInt (u0 * v0)) := by
            simp [Frac.eqv, U0, V0, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den]
          have sMain := Frac.eqv_trans (Frac.sub_eqv_congr hDotAdd (Frac.eqv_refl _)) hConstSub
          have sMain' : Frac.eqv ((L1 + L2) - U0 * V0) (dotIntFrac A_s x + Frac.ofInt c_s) :=
            Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _) sUV) sMain
          have sErr : Frac.eqv ((-err1 + (-err2)) + (-Frac.ofInt Q)) (-Frac.ofInt e_s) := by
            simp [Frac.eqv, err1, err2, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.add_num, Frac.add_den, e_s]
            omega
          exact Frac.eqv_symm (Frac.eqv_trans sC (Frac.add_eqv_congr sMain' sErr))
        exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left (Frac.eqv_symm hL) hS3)
      have hzU : Frac.ofInt D_dyn * (Frac.ofInt D_dyn * (u * v)) ≤
          (dotIntFrac A_s x + Frac.ofInt c_s) + Frac.ofInt e_s := by
        have hS1 := Frac.add_le_add hScV0.2 hScU0.2
        have hS2 := Frac.add_le_add hS1 (Frac.le_refl (-(U0 * V0)))
        have hS3 := Frac.add_le_add hS2 hProdQ.2
        have hL : Frac.eqv (Frac.ofInt D_dyn * (Frac.ofInt D_dyn * (u * v)))
            (((V0 * U + U0 * V) - U0 * V0) + (U - U0) * (V - V0)) :=
          Frac.eqv_trans (Frac.eqv_symm hUVScale) hCenter
        have hR : Frac.eqv ((((L1 + err1) + (L2 + err2)) + (-(U0 * V0))) + Frac.ofInt Q)
            ((dotIntFrac A_s x + Frac.ofInt c_s) + Frac.ofInt e_s) := by
          have w1 := Frac.add_swap_mid_eqv L1 err1 L2 err2
          have sA : Frac.eqv (((L1 + err1) + (L2 + err2)) + (-(U0 * V0)))
              (((L1 + L2) - U0 * V0) + (err1 + err2)) := by
            have p1 := Frac.add_eqv_congr w1 (Frac.eqv_refl (-(U0 * V0)))
            have p2 := Frac.add3_swap_eqv (L1 + L2) (err1 + err2) (-(U0 * V0))
            exact Frac.eqv_trans p1 p2
          have sB := Frac.add_eqv_congr sA (Frac.eqv_refl (Frac.ofInt Q))
          have sC := Frac.eqv_trans sB (Frac.add_assoc_eqv ((L1 + L2) - U0 * V0) (err1 + err2) (Frac.ofInt Q))
          have sUV : Frac.eqv (-(U0 * V0)) (-Frac.ofInt (u0 * v0)) := by
            simp [Frac.eqv, U0, V0, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den]
          have sMain := Frac.eqv_trans (Frac.sub_eqv_congr hDotAdd (Frac.eqv_refl _)) hConstSub
          have sMain' : Frac.eqv ((L1 + L2) - U0 * V0) (dotIntFrac A_s x + Frac.ofInt c_s) :=
            Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _) sUV) sMain
          have sErr : Frac.eqv ((err1 + err2) + Frac.ofInt Q) (Frac.ofInt e_s) := by
            simp [Frac.eqv, err1, err2, Frac.ofInt, Frac.add_num, Frac.add_den, e_s]
          exact Frac.eqv_trans sC (Frac.add_eqv_congr sMain' sErr)
        exact Frac.eqv_le_congr_right hR (Frac.eqv_le_congr_left (Frac.eqv_symm hL) hS3)
      have hRes := checkAffCompare_sound hx hCmp hzL hzU
      exact ⟨Frac.le_trans hRes.1 (Frac.le_of_eqv (Frac.one_mul_eqv _)),
             Frac.le_trans (Frac.le_of_eqv (Frac.eqv_symm (Frac.one_mul_eqv _))) hRes.2⟩
    · rw [ite_eq_right_iff.mpr (fun hh => False.elim (hR hh))] at hBody
      cases hBody
  | invStep r1 =>
    simp only [evalPlantOp] at hBody ⊢
    by_cases hR1 : r1 < forms.length
    · simp only [hR1, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBody
      rcases hBody with ⟨⟨⟨⟨_, hgLoPos⟩, hgLe⟩, hCkL⟩, hCkU⟩
      have hF1 := TraceEnclosed_getD hTr hR1
      let f1 := forms.getD r1 ⟨[], 0, 0⟩
      let v := vals.getD r1 Frac.zero
      let G := Frac.ofInt D_dyn * v
      let gLo := minLinearSum f1.coeffs xLo xHi + (f1.const - f1.err) * D_b
      let gHi := maxLinearSum f1.coeffs xLo xHi + (f1.const + f1.err) * D_b
      let M := gLo + gHi
      let P := gLo * gHi
      let D_22 := D_dyn * D_dyn * D_b * D_b
      let D_21 := D_dyn * D_dyn * D_b
      have hgLo : 0 < gLo := hgLoPos
      have hgLoHi : gLo ≤ gHi := hgLe
      have hgHi : 0 < gHi := Int.lt_of_lt_of_le hgLo hgLoHi
      have hBnd := aff_scaled_bounds hDb hx hF1
      let gLoF := Frac.ofDyadic gLo D_b hDb
      let gHiF := Frac.ofDyadic gHi D_b hDb
      have hgLoFPos : 0 < gLoF.num := by simp [gLoF, Frac.ofDyadic]; exact hgLo
      have hGPos : 0 < G.num := Frac.pos_of_pos_le hgLoFPos hBnd.1
      have hvPos : 0 < v.num := by
        by_cases hvp : 0 < v.num
        · exact hvp
        · have hvn : v.num ≤ 0 := by omega
          have hGLe : G.num ≤ 0 := by
            simpa [G, Frac.ofInt, Frac.mul_num] using Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hDd) hvn
          omega
      have hInvScale := invNonzero_scale_pos hDd hvPos
      have hInvScale2 : Frac.eqv (Frac.ofInt D_dyn * Frac.invNonzero v) (Frac.ofInt (D_dyn * D_dyn) * Frac.invNonzero G) := by
        have s1 := frac_mul_eqv_congr_left_any (Frac.ofInt D_dyn) hInvScale
        have s2 : Frac.eqv (Frac.ofInt D_dyn * (Frac.ofInt D_dyn * Frac.invNonzero G))
            (Frac.ofInt (D_dyn * D_dyn) * Frac.invNonzero G) := by
          simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
        exact Frac.eqv_trans s1 s2
      have hMPos : 0 < M := Int.add_pos hgLo hgHi
      have hPPos : 0 < P := Int.mul_pos hgLo hgHi
      have h4 : (2 * D_b) * (2 * D_b) = 4 * (D_b * D_b) := by
        have h22 : (2 : Int) * 2 = 4 := rfl
        rw [← h22]; ac_rfl
      have hzL : dotIntFrac (vecScale (-(4 * D_22)) f1.coeffs) x +
          Frac.ofInt (4 * D_21 * (M - D_b * (f1.const + f1.err))) ≤
          Frac.ofInt (M * M) * (Frac.ofInt D_dyn * Frac.invNonzero v) := by
        have hTwoDbPos : 0 < 2 * D_b := by omega
        let gMid := Frac.ofDyadic M (2 * D_b) hTwoDbPos
        have hgMidPos : 0 < gMid.num := by simp [gMid, Frac.ofDyadic]; exact hMPos
        have hTan := Frac.invNonzero_tangent_lower hgMidPos hGPos
        have hCpos : 0 ≤ (Frac.ofInt (M * M * D_dyn * D_dyn)).num := by
          simp [Frac.ofInt]
          exact Int.mul_nonneg (Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt hMPos) (Int.le_of_lt hMPos)) (Int.le_of_lt hDd)) (Int.le_of_lt hDd)
        have hMulT := Frac.mul_le_mul_of_nonneg_left hCpos hTan
        have hEqR : Frac.eqv (Frac.ofInt (M * M * D_dyn * D_dyn) * Frac.invNonzero G)
            (Frac.ofInt (M * M) * (Frac.ofInt D_dyn * Frac.invNonzero v)) := by
          have s1 : Frac.eqv (Frac.ofInt (M * M * D_dyn * D_dyn) * Frac.invNonzero G)
              (Frac.ofInt (M * M) * (Frac.ofInt (D_dyn * D_dyn) * Frac.invNonzero G)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
          exact Frac.eqv_trans s1 (frac_mul_eqv_congr_left_any (Frac.ofInt (M * M)) (Frac.eqv_symm hInvScale2))
        have hEqL : Frac.eqv (Frac.ofInt (M * M * D_dyn * D_dyn) *
              ((gMid + gMid - G) * (Frac.invNonzero gMid * Frac.invNonzero gMid)))
            (Frac.ofInt (4 * D_21 * M) - Frac.ofInt (4 * D_22) * G) := by
          have hQuad : Frac.eqv (Frac.ofInt (M * M) * (Frac.invNonzero gMid * Frac.invNonzero gMid))
              (Frac.ofInt (4 * D_b * D_b)) := by
            simp only [Frac.eqv, gMid, Frac.ofDyadic, Frac.invNonzero, dif_pos hMPos, Frac.ofInt,
                       Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one]
            rw [h4]
            ac_rfl
          have hSumM : Frac.eqv (gMid + gMid) (Frac.ofDyadic M D_b hDb) := by
            simp only [Frac.eqv, gMid, Frac.ofDyadic, Frac.add_num, Frac.add_den]
            calc (M * (2 * D_b) + M * (2 * D_b)) * D_b
                = M * ((2 * D_b + 2 * D_b) * D_b) := by simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]
              _ = M * ((4 * D_b) * D_b) := by rw [show 2 * D_b + 2 * D_b = 4 * D_b by omega]
              _ = M * ((2 * D_b) * (2 * D_b)) := by rw [Int.mul_assoc, ← h4]
          have hAssoc1 : Frac.eqv (Frac.ofInt (M * M * D_dyn * D_dyn) * ((gMid + gMid - G) * (Frac.invNonzero gMid * Frac.invNonzero gMid)))
              ((Frac.ofInt (D_dyn * D_dyn) * (Frac.ofInt (M * M) * (Frac.invNonzero gMid * Frac.invNonzero gMid))) * (gMid + gMid - G)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
          have hFac := Frac.mul_eqv_congr (Frac.mul_eqv_congr (Frac.eqv_refl (Frac.ofInt (D_dyn * D_dyn))) hQuad)
            (Frac.sub_eqv_congr hSumM (Frac.eqv_refl G))
          have hD422 : Frac.eqv (Frac.ofInt (D_dyn * D_dyn) * Frac.ofInt (4 * D_b * D_b)) (Frac.ofInt (4 * D_22)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, D_22]; ac_rfl
          have hComb1 := Frac.eqv_trans (Frac.eqv_trans hAssoc1 hFac)
            (Frac.mul_eqv_congr hD422 (Frac.eqv_refl (Frac.ofDyadic M D_b hDb - G)))
          have hDist := Frac.mul_sub_eqv (Frac.ofInt (4 * D_22)) (Frac.ofDyadic M D_b hDb) G
          have hLeftTerm : Frac.eqv (Frac.ofInt (4 * D_22) * Frac.ofDyadic M D_b hDb) (Frac.ofInt (4 * D_21 * M)) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one, D_22, D_21]
            ac_rfl
          exact Frac.eqv_trans hComb1 (Frac.eqv_trans hDist (Frac.sub_eqv_congr hLeftTerm (Frac.eqv_refl _)))
        have hMidStep := Frac.eqv_le_congr_right hEqR (Frac.eqv_le_congr_left hEqL hMulT)
        have hScG := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt (4 * D_22))
          (by simp [Frac.ofInt]; exact Int.mul_nonneg (by omega) (Int.mul_nonneg (Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt hDd) (Int.le_of_lt hDd)) (Int.le_of_lt hDb)) (Int.le_of_lt hDb))) hF1.2.2.2
        have hNegG := Frac.neg_le_neg hScG
        have hSubG := Frac.add_le_add (Frac.le_refl (Frac.ofInt (4 * D_21 * M))) hNegG
        have hEqLL : Frac.eqv (dotIntFrac (vecScale (-(4 * D_22)) f1.coeffs) x +
              Frac.ofInt (4 * D_21 * (M - D_b * (f1.const + f1.err))))
            (Frac.ofInt (4 * D_21 * M) + -(Frac.ofInt (4 * D_22) * ((dotIntFrac f1.coeffs x + Frac.ofInt f1.const) + Frac.ofInt f1.err))) := by
          have sVec := dotIntFrac_vecScale (-(4 * D_22)) f1.coeffs x
          have hDist : Frac.eqv (-(Frac.ofInt (4 * D_22) * ((dotIntFrac f1.coeffs x + Frac.ofInt f1.const) + Frac.ofInt f1.err)))
              (dotIntFrac (vecScale (-(4 * D_22)) f1.coeffs) x + Frac.ofInt (-(4 * D_22 * (f1.const + f1.err)))) := by
            have a1 := Frac.mul_add_eqv (Frac.ofInt (4 * D_22)) (dotIntFrac f1.coeffs x) (Frac.ofInt f1.const + Frac.ofInt f1.err)
            have a2 := Frac.add_assoc_eqv (dotIntFrac f1.coeffs x) (Frac.ofInt f1.const) (Frac.ofInt f1.err)
            have a3 := frac_mul_eqv_congr_left_any (Frac.ofInt (4 * D_22)) a2
            have a4 := Frac.eqv_trans a3 a1
            have a5 := frac_neg_eqv_congr a4
            have a6 := frac_neg_add_eqv (Frac.ofInt (4 * D_22) * dotIntFrac f1.coeffs x) (Frac.ofInt (4 * D_22) * (Frac.ofInt f1.const + Frac.ofInt f1.err))
            have a7 : Frac.eqv (-(Frac.ofInt (4 * D_22) * dotIntFrac f1.coeffs x)) (dotIntFrac (vecScale (-(4 * D_22)) f1.coeffs) x) := by
              have n1 : Frac.eqv (-(Frac.ofInt (4 * D_22) * dotIntFrac f1.coeffs x)) (Frac.ofInt (-(4 * D_22)) * dotIntFrac f1.coeffs x) := by
                simp [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den, Int.neg_mul]
              exact Frac.eqv_trans n1 (Frac.eqv_symm sVec)
            have a8 : Frac.eqv (-(Frac.ofInt (4 * D_22) * (Frac.ofInt f1.const + Frac.ofInt f1.err))) (Frac.ofInt (-(4 * D_22 * (f1.const + f1.err)))) := by
              simp [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den, Frac.add_num, Frac.add_den]
            exact Frac.eqv_trans (Frac.eqv_trans a5 a6) (Frac.add_eqv_congr a7 a8)
          have hConst : Frac.eqv (Frac.ofInt (4 * D_21 * M) + Frac.ofInt (-(4 * D_22 * (f1.const + f1.err))))
              (Frac.ofInt (4 * D_21 * (M - D_b * (f1.const + f1.err)))) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Int.mul_one, D_22, D_21]
            have hT : 4 * (D_dyn * D_dyn * D_b) * (D_b * (f1.const + f1.err)) =
                4 * (D_dyn * D_dyn * D_b * D_b) * (f1.const + f1.err) := by ac_rfl
            rw [Int.mul_sub, hT]; omega
          exact Frac.eqv_symm (Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _) hDist)
            (Frac.eqv_trans (Frac.add_comm_eqv _ _) (Frac.eqv_trans (Frac.add_assoc_eqv _ _ _)
              (Frac.add_eqv_congr (Frac.eqv_refl _) (Frac.eqv_trans (Frac.add_comm_eqv _ _) hConst)))))
        exact Frac.le_trans (Frac.eqv_le_congr_left (Frac.eqv_symm hEqLL) hSubG) hMidStep
      have hzU : Frac.ofInt P * (Frac.ofInt D_dyn * Frac.invNonzero v) ≤
          dotIntFrac (vecScale (-D_22) f1.coeffs) x + Frac.ofInt (D_21 * (M - D_b * (f1.const - f1.err))) := by
        have hSec := Frac.invNonzero_secant_upper hgLoFPos hBnd.1 hBnd.2
        have hCpos : 0 ≤ (Frac.ofInt (P * D_dyn * D_dyn)).num := by
          simp [Frac.ofInt]
          exact Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt hPPos) (Int.le_of_lt hDd)) (Int.le_of_lt hDd)
        have hMulS := Frac.mul_le_mul_of_nonneg_left hCpos hSec
        have hEqL : Frac.eqv (Frac.ofInt (P * D_dyn * D_dyn) * Frac.invNonzero G)
            (Frac.ofInt P * (Frac.ofInt D_dyn * Frac.invNonzero v)) := by
          have s1 : Frac.eqv (Frac.ofInt (P * D_dyn * D_dyn) * Frac.invNonzero G)
              (Frac.ofInt P * (Frac.ofInt (D_dyn * D_dyn) * Frac.invNonzero G)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
          exact Frac.eqv_trans s1 (frac_mul_eqv_congr_left_any (Frac.ofInt P) (Frac.eqv_symm hInvScale2))
        have hEqR : Frac.eqv (Frac.ofInt (P * D_dyn * D_dyn) *
              ((gLoF + gHiF - G) * (Frac.invNonzero gLoF * Frac.invNonzero gHiF)))
            (Frac.ofInt (D_21 * M) - Frac.ofInt D_22 * G) := by
          have hQuad : Frac.eqv (Frac.ofInt P * (Frac.invNonzero gLoF * Frac.invNonzero gHiF))
              (Frac.ofInt (D_b * D_b)) := by
            simp only [Frac.eqv, gLoF, gHiF, Frac.ofDyadic, Frac.invNonzero, dif_pos hgLo, dif_pos hgHi,
                       Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one, P]
            ac_rfl
          have hSumM : Frac.eqv (gLoF + gHiF) (Frac.ofDyadic M D_b hDb) := by
            simp only [Frac.eqv, gLoF, gHiF, Frac.ofDyadic, Frac.add_num, Frac.add_den, M]
            rw [← Int.add_mul, Int.mul_assoc]
          have hAssoc1 : Frac.eqv (Frac.ofInt (P * D_dyn * D_dyn) * ((gLoF + gHiF - G) * (Frac.invNonzero gLoF * Frac.invNonzero gHiF)))
              ((Frac.ofInt (D_dyn * D_dyn) * (Frac.ofInt P * (Frac.invNonzero gLoF * Frac.invNonzero gHiF))) * (gLoF + gHiF - G)) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den]; ac_rfl
          have hFac := Frac.mul_eqv_congr (Frac.mul_eqv_congr (Frac.eqv_refl (Frac.ofInt (D_dyn * D_dyn))) hQuad)
            (Frac.sub_eqv_congr hSumM (Frac.eqv_refl G))
          have hD22 : Frac.eqv (Frac.ofInt (D_dyn * D_dyn) * Frac.ofInt (D_b * D_b)) (Frac.ofInt D_22) := by
            simp [Frac.eqv, Frac.ofInt, Frac.mul_num, Frac.mul_den, D_22]; ac_rfl
          have hComb1 := Frac.eqv_trans (Frac.eqv_trans hAssoc1 hFac)
            (Frac.mul_eqv_congr hD22 (Frac.eqv_refl (Frac.ofDyadic M D_b hDb - G)))
          have hDist := Frac.mul_sub_eqv (Frac.ofInt D_22) (Frac.ofDyadic M D_b hDb) G
          have hLeftTerm : Frac.eqv (Frac.ofInt D_22 * Frac.ofDyadic M D_b hDb) (Frac.ofInt (D_21 * M)) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Int.one_mul, Int.mul_one, D_22, D_21]
            ac_rfl
          exact Frac.eqv_trans hComb1 (Frac.eqv_trans hDist (Frac.sub_eqv_congr hLeftTerm (Frac.eqv_refl _)))
        have hMidStep := Frac.eqv_le_congr_right hEqR (Frac.eqv_le_congr_left hEqL hMulS)
        have hScG := Frac.mul_le_mul_of_nonneg_left (c := Frac.ofInt D_22)
          (by simp [Frac.ofInt]; exact Int.mul_nonneg (Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt hDd) (Int.le_of_lt hDd)) (Int.le_of_lt hDb)) (Int.le_of_lt hDb)) hF1.2.2.1
        have hNegG := Frac.neg_le_neg hScG
        have hSubG := Frac.add_le_add (Frac.le_refl (Frac.ofInt (D_21 * M))) hNegG
        have hEqRR : Frac.eqv (Frac.ofInt (D_21 * M) + -(Frac.ofInt D_22 * ((dotIntFrac f1.coeffs x + Frac.ofInt f1.const) - Frac.ofInt f1.err)))
            (dotIntFrac (vecScale (-D_22) f1.coeffs) x + Frac.ofInt (D_21 * (M - D_b * (f1.const - f1.err)))) := by
          have sVec := dotIntFrac_vecScale (-D_22) f1.coeffs x
          have hDist : Frac.eqv (-(Frac.ofInt D_22 * ((dotIntFrac f1.coeffs x + Frac.ofInt f1.const) - Frac.ofInt f1.err)))
              (dotIntFrac (vecScale (-D_22) f1.coeffs) x + Frac.ofInt (-(D_22 * (f1.const - f1.err)))) := by
            have a1 := Frac.mul_add_eqv (Frac.ofInt D_22) (dotIntFrac f1.coeffs x) (Frac.ofInt f1.const - Frac.ofInt f1.err)
            have a2 := Frac.add_assoc_eqv (dotIntFrac f1.coeffs x) (Frac.ofInt f1.const) (-Frac.ofInt f1.err)
            have a3 := frac_mul_eqv_congr_left_any (Frac.ofInt D_22) a2
            have a4 := Frac.eqv_trans a3 a1
            have a5 := frac_neg_eqv_congr a4
            have a6 := frac_neg_add_eqv (Frac.ofInt D_22 * dotIntFrac f1.coeffs x) (Frac.ofInt D_22 * (Frac.ofInt f1.const - Frac.ofInt f1.err))
            have a7 : Frac.eqv (-(Frac.ofInt D_22 * dotIntFrac f1.coeffs x)) (dotIntFrac (vecScale (-D_22) f1.coeffs) x) := by
              have n1 : Frac.eqv (-(Frac.ofInt D_22 * dotIntFrac f1.coeffs x)) (Frac.ofInt (-D_22) * dotIntFrac f1.coeffs x) := by
                simp [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den, Int.neg_mul]
              exact Frac.eqv_trans n1 (Frac.eqv_symm sVec)
            have a8 : Frac.eqv (-(Frac.ofInt D_22 * (Frac.ofInt f1.const - Frac.ofInt f1.err))) (Frac.ofInt (-(D_22 * (f1.const - f1.err)))) := by
              simp only [Frac.eqv, Frac.ofInt, Frac.neg_num, Frac.neg_den, Frac.mul_num, Frac.mul_den,
                         Frac.sub_num, Frac.sub_den, Int.mul_one]
              rw [← Int.sub_eq_add_neg, Int.mul_sub]
            exact Frac.eqv_trans (Frac.eqv_trans a5 a6) (Frac.add_eqv_congr a7 a8)
          have hConst : Frac.eqv (Frac.ofInt (D_21 * M) + Frac.ofInt (-(D_22 * (f1.const - f1.err))))
              (Frac.ofInt (D_21 * (M - D_b * (f1.const - f1.err)))) := by
            simp only [Frac.eqv, Frac.ofInt, Frac.add_num, Frac.add_den, Int.mul_one, D_22, D_21]
            have hT : (D_dyn * D_dyn * D_b) * (D_b * (f1.const - f1.err)) =
                (D_dyn * D_dyn * D_b * D_b) * (f1.const - f1.err) := by ac_rfl
            rw [Int.mul_sub (D_dyn * D_dyn * D_b) M (D_b * (f1.const - f1.err)), ← hT]
            omega
          exact Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _) hDist)
            (Frac.eqv_trans (Frac.add_comm_eqv _ _) (Frac.eqv_trans (Frac.add_assoc_eqv _ _ _)
              (Frac.add_eqv_congr (Frac.eqv_refl _) (Frac.eqv_trans (Frac.add_comm_eqv _ _) hConst))))
        exact Frac.le_trans hMidStep (Frac.eqv_le_congr_right hEqRR hSubG)
      have hResL := checkAffLower_sound hx hCkL hzL
      have hResU := checkAffUpper_sound hx hCkU hzU
      exact ⟨Frac.le_trans hResL (Frac.le_of_eqv (Frac.one_mul_eqv _)),
             Frac.le_trans (Frac.le_of_eqv (Frac.eqv_symm (Frac.one_mul_eqv _))) hResU⟩
    · rw [if_neg hR1] at hBody; cases hBody

theorem TraceEnclosed_append {D_dyn : Int} {x : List Frac}
    {vals : List Frac} {forms : List AffForm}
    (hTr : TraceEnclosed D_dyn x vals forms) {v : Frac} {f : AffForm}
    (hv : AffEnclosed D_dyn x v f) :
    TraceEnclosed D_dyn x (vals ++ [v]) (forms ++ [f]) := by
  induction vals generalizing forms with
  | nil =>
    cases forms with
    | nil => simp [TraceEnclosed, hv]
    | cons _ _ => simp [TraceEnclosed] at hTr
  | cons v0 vs ih =>
    cases forms with
    | nil => simp [TraceEnclosed] at hTr
    | cons f0 fs =>
      simp only [TraceEnclosed, List.cons_append] at hTr ⊢
      exact ⟨hTr.1, ih hTr.2⟩

theorem TraceEnclosed_length {D_dyn : Int} {x : List Frac} {vals : List Frac} {forms : List AffForm}
    (hTr : TraceEnclosed D_dyn x vals forms) : vals.length = forms.length := by
  induction vals generalizing forms with
  | nil => cases forms with | nil => rfl | cons _ _ => simp [TraceEnclosed] at hTr
  | cons _ vs ih => cases forms with | nil => simp [TraceEnclosed] at hTr | cons _ fs => simp [TraceEnclosed] at hTr; exact congrArg Nat.succ (ih hTr.2)

def checkDynOps (B_work B_dyn : Nat) (xLo xHi : List Int)
    (ctrlCerts : List (List Int × LinearLBCert × LinearLBCert)) :
    List PlantOp → List TraceStep → List AffForm → (Bool × List AffForm)
  | [], [], acc => (true, acc)
  | op :: ops, st :: sts, acc =>
      if checkDynStep B_work B_dyn xLo xHi ctrlCerts acc op st then
        checkDynOps B_work B_dyn xLo xHi ctrlCerts ops sts (acc ++ [st.form])
      else (false, acc)
  | _, _, acc => (false, acc)

theorem checkDynOps_sound {B_work B_dyn : Nat} {xLo xHi : List Int} {x : List Frac}
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (oracle : TrigOracle) (ctrl : Option DyadicMLP)
    {ctrlCerts : List (List Int × LinearLBCert × LinearLBCert)}
    (hCtrl : CtrlCertsSound ctrl x ctrlCerts)
    (ops : List PlantOp) (sts : List TraceStep)
    (regs : List Frac) (acc : List AffForm)
    (hAcc : TraceEnclosed (pow2Int B_dyn) x regs acc)
    (hok : (checkDynOps B_work B_dyn xLo xHi ctrlCerts ops sts acc).1 = true) :
    TraceEnclosed (pow2Int B_dyn) x (evalPlantOps oracle ctrl x ops regs)
      (checkDynOps B_work B_dyn xLo xHi ctrlCerts ops sts acc).2 := by
  induction ops generalizing sts regs acc with
  | nil =>
    cases sts with
    | nil => simpa [checkDynOps, evalPlantOps] using hAcc
    | cons _ _ => simp [checkDynOps] at hok
  | cons op rest ih =>
    cases sts with
    | nil => simp [checkDynOps] at hok
    | cons st sts' =>
      by_cases hSt : checkDynStep B_work B_dyn xLo xHi ctrlCerts acc op st = true
      · simp only [checkDynOps, hSt, ↓reduceIte, evalPlantOps] at hok ⊢
        have hStep := checkDynStep_sound hx oracle ctrl hCtrl hAcc op st hSt
        exact ih sts' (regs ++ [evalPlantOp oracle ctrl x regs op]) (acc ++ [st.form])
          (TraceEnclosed_append hAcc hStep) hok
      · simp [checkDynOps, hSt] at hok

def allIndicesLt (n : Nat) : List Nat → Bool
  | [] => true
  | r :: rs => (r < n) && allIndicesLt n rs

def extractOutForms (forms : List AffForm) : List Nat → List AffForm
  | [] => []
  | r :: rs => forms.getD r ⟨[], 0, 0⟩ :: extractOutForms forms rs

def formsMatchesOut : List AffForm → List (List Int) → List Int → List Int → Bool
  | [], [], [], [] => true
  | f :: fs, a :: as, b :: bs, e :: es =>
      (f.coeffs == a) && (f.const == b) && (f.err == e) && formsMatchesOut fs as bs es
  | _, _, _, _ => false

def checkDynTrace (prog : PlantProgram) (B_work B_dyn : Nat) (xLo xHi : List Int)
    (ctrlCerts : List (List Int × LinearLBCert × LinearLBCert))
    (trace : List TraceStep) (A_f : List (List Int)) (b_f e_f : List Int) : Bool :=
  let res := checkDynOps B_work B_dyn xLo xHi ctrlCerts prog.ops trace []
  let outForms := extractOutForms res.2 prog.outRegs
  res.1 && allIndicesLt res.2.length prog.outRegs && formsMatchesOut outForms A_f b_f e_f

theorem checkDynTrace_outAux {D_dyn : Int} {x : List Frac} {regs : List Frac} {forms : List AffForm}
    (hTr : TraceEnclosed D_dyn x regs forms)
    (outRegs : List Nat) (A_f : List (List Int)) (b_f e_f : List Int)
    (hIdx : allIndicesLt forms.length outRegs = true)
    (hMat : formsMatchesOut (extractOutForms forms outRegs) A_f b_f e_f = true) :
    DynEnclosed A_f b_f e_f D_dyn x (outRegs.map (fun r => regs.getD r Frac.zero)) := by
  induction outRegs generalizing A_f b_f e_f with
  | nil =>
    cases A_f <;> cases b_f <;> cases e_f <;> simp [formsMatchesOut, extractOutForms] at hMat
    simp [DynEnclosed]
  | cons r rs ih =>
    cases A_f with | nil => simp [extractOutForms, formsMatchesOut] at hMat | cons a as =>
    cases b_f with | nil => simp [extractOutForms, formsMatchesOut] at hMat | cons b bs =>
    cases e_f with | nil => simp [extractOutForms, formsMatchesOut] at hMat | cons e es =>
    simp only [allIndicesLt, Bool.and_eq_true, decide_eq_true_eq] at hIdx
    simp only [extractOutForms, formsMatchesOut, Bool.and_eq_true, beq_iff_eq] at hMat
    rcases hMat with ⟨⟨⟨hA, hB⟩, hE⟩, hRest⟩
    have hSub := ih as bs es hIdx.2 hRest
    have hAff := TraceEnclosed_getD hTr hIdx.1
    dsimp only [AffEnclosed] at hAff
    rw [hA, hB, hE] at hAff
    rcases hSub with ⟨hL1, hL2, hL3, hCoord⟩
    refine ⟨?_, by simp [hL2], by simp [hL3], ?_⟩
    · simp only [List.length_cons, List.length_map] at hL1 ⊢; omega
    · intro k hk
      cases k with
      | zero => simpa [List.getD] using hAff.2
      | succ k' =>
        simp only [List.length_cons, List.length_map] at hk
        exact hCoord k' (by simp only [List.length_map]; exact Nat.lt_of_succ_lt_succ hk)

theorem theorem_dyn_trace_sound
    (prog : PlantProgram) (B_work B_dyn : Nat) (xLo xHi : List Int)
    (ctrlCerts : List (List Int × LinearLBCert × LinearLBCert))
    (trace : List TraceStep) (A_f : List (List Int)) (b_f e_f : List Int)
    (hok : checkDynTrace prog B_work B_dyn xLo xHi ctrlCerts trace A_f b_f e_f = true)
    (oracle : TrigOracle) (ctrl : Option DyadicMLP) (x : List Frac)
    (hx : inBoxList x xLo xHi (pow2Int B_work) (pow2Int_pos B_work))
    (hCtrl : CtrlCertsSound ctrl x ctrlCerts) :
    DynEnclosed A_f b_f e_f (pow2Int B_dyn) x (evalPlantProgram prog oracle ctrl x) := by
  simp only [checkDynTrace, Bool.and_eq_true] at hok
  rcases hok with ⟨⟨hOps, hIdx⟩, hMat⟩
  have hTr := checkDynOps_sound hx oracle ctrl hCtrl prog.ops trace [] [] (by simp [TraceEnclosed]) hOps
  exact checkDynTrace_outAux hTr prog.outRegs A_f b_f e_f hIdx hMat

/-! ## End-to-End Verified Lyapunov ROA Invariance & CBF Safety Trees -/

structure VerifiedCoupledCellCert where
  base     : CoupledCellCert
  dynTrace : List TraceStep

def checkVerifiedCoupledCellCert (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (cell : VerifiedCoupledCellCert) : Bool :=
  checkCoupledCellCert V c_V ctrl cell.base &&
  checkDynTrace prog cell.base.certX.B_work cell.base.B_dyn cell.base.xLo cell.base.xHi
    cell.base.ctrlCerts cell.dynTrace cell.base.A_f cell.base.b_f cell.base.e_f

theorem checkCoupledCellCert_parts {V : DyadicMLP} {c_V : List Int} {ctrl : Option DyadicMLP}
    {cell : CoupledCellCert} (hok : checkCoupledCellCert V c_V ctrl cell = true) :
    checkLinearLBCert V cell.xLo cell.xHi c_V cell.certX = true ∧ 0 ≤ cell.marginInt := by
  simp only [checkCoupledCellCert, Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨_, hVx⟩, _⟩, _⟩, _⟩, _⟩, ⟨hMarg0, _⟩⟩
  exact ⟨hVx, hMarg0⟩

theorem theorem_verified_coupled_cell_sound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (cell : VerifiedCoupledCellCert)
    (hok : checkVerifiedCoupledCellCert V c_V ctrl prog cell = true)
    (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x cell.base.xLo cell.base.xHi (pow2Int cell.base.certX.B_work) (pow2Int_pos cell.base.certX.B_work)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList y cell.base.yLo cell.base.yHi (pow2Int cell.base.certX.B_work) (pow2Int_pos cell.base.certX.B_work) ∧
    dotIntFrac c_V (evalMLPQ V y) +
      Frac.ofDyadic cell.base.marginInt (pow2Int (cell.base.B_dyn + cell.base.certX.B_a + cell.base.certX.B_work)) (pow2Int_pos _)
      < dotIntFrac c_V (evalMLPQ V x) ∧
    CtrlCertsSound ctrl x cell.base.ctrlCerts := by
  simp only [checkVerifiedCoupledCellCert, Bool.and_eq_true] at hok
  have hCtrl := checkCoupledCellCert_ctrlSound V c_V ctrl cell.base hok.1 x hx
  have hDyn := theorem_dyn_trace_sound prog cell.base.certX.B_work cell.base.B_dyn cell.base.xLo cell.base.xHi
    cell.base.ctrlCerts cell.dynTrace cell.base.A_f cell.base.b_f cell.base.e_f hok.2 oracle ctrl x hx hCtrl
  exact theorem_coupled_cell_sound V c_V ctrl cell.base hok.1 x (evalPlantProgram prog oracle ctrl x) hx hDyn

structure EqBallCellCert where
  xLo        : List Int
  xHi        : List Int
  yLo        : List Int
  yHi        : List Int
  B_work     : Nat
  B_a        : Nat
  B_dyn      : Nat
  A_f        : List (List Int)
  b_f        : List Int
  e_f        : List Int
  ctrlCerts  : List (List Int × LinearLBCert × LinearLBCert)
  dynTrace   : List TraceStep
  certNegY   : LinearLBCert

def checkEqBallCellCert (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (domLo domHi : List Int) (rhoInt : Int) (cell : EqBallCellCert) : Bool :=
  let D_b := pow2Int cell.B_work
  let D_dyn := pow2Int cell.B_dyn
  (cell.certNegY.B_work == cell.B_work) && (cell.certNegY.B_a == cell.B_a) &&
  checkDynYBoxAux cell.xLo cell.xHi D_b D_dyn cell.A_f cell.b_f cell.e_f cell.yLo cell.yHi &&
  listsLeBool domLo cell.yLo && listsLeBool cell.yHi domHi &&
  (match ctrl with
   | none => cell.ctrlCerts.isEmpty
   | some cm => checkCtrlPairListSynced cm cell.B_work cell.xLo cell.xHi cell.ctrlCerts) &&
  checkDynTrace prog cell.B_work cell.B_dyn cell.xLo cell.xHi cell.ctrlCerts cell.dynTrace cell.A_f cell.b_f cell.e_f &&
  checkBoxCert V cell.yLo cell.yHi (vecNeg c_V) rhoInt cell.certNegY

theorem checkEqBallCellCert_sound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (domLo domHi : List Int) (rhoInt : Int) (cell : EqBallCellCert)
    (hok : checkEqBallCellCert V c_V ctrl prog domLo domHi rhoInt cell = true)
    (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x cell.xLo cell.xHi (pow2Int cell.B_work) (pow2Int_pos cell.B_work)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList y domLo domHi (pow2Int cell.B_work) (pow2Int_pos cell.B_work) ∧
    dotIntFrac c_V (evalMLPQ V y) < Frac.ofDyadic rhoInt (pow2Int (cell.B_a + cell.B_work)) (pow2Int_pos _) := by
  simp only [checkEqBallCellCert, Bool.and_eq_true, beq_iff_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨hBw, hBa⟩, hYBox⟩, hDomLo⟩, hDomHi⟩, hCtrlOk⟩, hTrace⟩, hBoxNeg⟩
  have hDb := pow2Int_pos cell.B_work
  have hDd := pow2Int_pos cell.B_dyn
  have hCtrl : CtrlCertsSound ctrl x cell.ctrlCerts := by
    cases ctrl with
    | none =>
      cases hcs : cell.ctrlCerts with
      | nil => simp [CtrlCertsSound]
      | cons _ _ => simp [hcs] at hCtrlOk
    | some cm =>
      dsimp only at hCtrlOk
      exact checkCtrlPairListSynced_sound cm hx cell.ctrlCerts hCtrlOk
  have hDyn := theorem_dyn_trace_sound prog cell.B_work cell.B_dyn cell.xLo cell.xHi
    cell.ctrlCerts cell.dynTrace cell.A_f cell.b_f cell.e_f hTrace oracle ctrl x hx hCtrl
  have hDynRes := checkDynYBoxAux_sound hYBox
  have hyLenLo : cell.yLo.length = (evalPlantProgram prog oracle ctrl x).length := hDynRes.1.trans hDyn.1.symm
  have hyLenHi : cell.yHi.length = (evalPlantProgram prog oracle ctrl x).length := hDynRes.2.1.trans hDyn.1.symm
  have hyBox : inBoxList (evalPlantProgram prog oracle ctrl x) cell.yLo cell.yHi (pow2Int cell.B_work) hDb := by
    refine dynEnclosed_inBoxList hDd hx hDyn hyLenLo hyLenHi ?_
    intro k hk; exact hDynRes.2.2 k (hDyn.1 ▸ hk)
  have hyDom := inBoxList_weaken_bool hyBox hDomLo hDomHi
  have hyBox' : inBoxList (evalPlantProgram prog oracle ctrl x) cell.yLo cell.yHi
      (pow2Int cell.certNegY.B_work) (pow2Int_pos cell.certNegY.B_work) := by
    rw [hBw]; exact hyBox
  have hLtNeg := theorem_box_cert_sound V cell.yLo cell.yHi (vecNeg c_V) rhoInt cell.certNegY hBoxNeg _ hyBox'
  rw [hBa, hBw] at hLtNeg
  have hVNeg := dotIntFrac_vecNeg c_V (evalMLPQ V (evalPlantProgram prog oracle ctrl x))
  have hL : Frac.eqv (dotIntFrac (vecNeg c_V) (evalMLPQ V (evalPlantProgram prog oracle ctrl x)) +
      Frac.ofDyadic rhoInt (pow2Int (cell.B_a + cell.B_work)) (pow2Int_pos _))
      (Frac.ofDyadic rhoInt (pow2Int (cell.B_a + cell.B_work)) (pow2Int_pos _) -
        dotIntFrac c_V (evalMLPQ V (evalPlantProgram prog oracle ctrl x))) :=
    Frac.eqv_trans (Frac.add_eqv_congr hVNeg (Frac.eqv_refl _)) (Frac.add_comm_eqv _ _)
  have hPos : Frac.zero < Frac.ofDyadic rhoInt (pow2Int (cell.B_a + cell.B_work)) (pow2Int_pos _) -
      dotIntFrac c_V (evalMLPQ V (evalPlantProgram prog oracle ctrl x)) :=
    frac_lt_of_eqv_right hL hLtNeg
  refine ⟨hyDom, ?_⟩
  simp only [Frac.lt_def, Frac.zero, Frac.ofInt, Frac.sub_num, Frac.sub_den, Frac.neg_num, Frac.neg_den,
             Int.zero_mul, Int.mul_one, Int.neg_mul] at hPos ⊢
  omega

inductive EqBallTree where
  | leaf (cell : EqBallCellCert)
  | split (dim : Nat) (mid : Int) (left right : EqBallTree)

def checkEqBallTree (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi : List Int) (rhoInt : Int) (curLo curHi : List Int) : EqBallTree → Bool
  | .leaf cell =>
      (cell.xLo == curLo) && (cell.xHi == curHi) &&
      (cell.B_work == B_work) && (cell.B_a == B_a) &&
      checkEqBallCellCert V c_V ctrl prog domLo domHi rhoInt cell
  | .split dim mid left right =>
      (dim < curLo.length) && (curLo.length == curHi.length) &&
      (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0) &&
      checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt curLo (replaceAt curHi dim mid) left &&
      checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt (replaceAt curLo dim mid) curHi right

theorem checkEqBallTree_sound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi eqLo eqHi : List Int) (rhoInt : Int) (tree : EqBallTree)
    (hok : checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt eqLo eqHi tree = true)
    (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x eqLo eqHi (pow2Int B_work) (pow2Int_pos B_work)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList y domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
    dotIntFrac c_V (evalMLPQ V y) < Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _) := by
  induction tree generalizing eqLo eqHi with
  | leaf cell =>
    simp only [checkEqBallTree, Bool.and_eq_true, beq_iff_eq] at hok
    rcases hok with ⟨⟨⟨⟨hxLo, hxHi⟩, hBw⟩, hBa⟩, hCell⟩
    have hxC : inBoxList x cell.xLo cell.xHi (pow2Int cell.B_work) (pow2Int_pos cell.B_work) := by
      rw [hxLo, hxHi, hBw]; exact hx
    have hRes := checkEqBallCellCert_sound V c_V ctrl prog domLo domHi rhoInt cell hCell oracle x hxC
    rw [hBw, hBa] at hRes
    exact hRes
  | split dim mid left right ihL ihR =>
    simp only [checkEqBallTree, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨hDimLt, _⟩, _⟩, _⟩, hOkL⟩, hOkR⟩
    have hXLen := inBoxList_length_lo hx
    have hDimX : dim < x.length := Nat.lt_of_lt_of_eq hDimLt hXLen.symm
    rcases frac_le_total (x.getD dim Frac.zero) (Frac.ofDyadic mid (pow2Int B_work) (pow2Int_pos B_work)) with hL | hR
    · exact ihL eqLo (replaceAt eqHi dim mid) hOkL (inBoxList_replaceAt_left (pow2Int_pos B_work) hx dim mid hDimX hL)
    · exact ihR (replaceAt eqLo dim mid) eqHi hOkR (inBoxList_replaceAt_right (pow2Int_pos B_work) hx dim mid hDimX hR)

inductive VerifiedDyadicTree where
  | leaf (cell : VerifiedCoupledCellCert)
  | eqBall
  | outsideROA (certGtRho : LinearLBCert)
  | split (dim : Nat) (mid : Int) (left right : VerifiedDyadicTree)

def checkVerifiedDyadicTree (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int)
    (curLo curHi : List Int) : VerifiedDyadicTree → Bool
  | .leaf cell =>
      (cell.base.xLo == curLo) && (cell.base.xHi == curHi) &&
      (cell.base.certX.B_work == B_work) && (cell.base.certX.B_a == B_a) &&
      (0 < cell.base.certX.lb_int) &&
      listsLeBool domLo cell.base.yLo && listsLeBool cell.base.yHi domHi &&
      checkVerifiedCoupledCellCert V c_V ctrl prog cell
  | .eqBall =>
      listsLeBool eqLo curLo && listsLeBool curHi eqHi
  | .outsideROA certGtRho =>
      (certGtRho.B_work == B_work) && (certGtRho.B_a == B_a) &&
      checkBoxCert V curLo curHi c_V (-rhoInt) certGtRho
  | .split dim mid left right =>
      (dim < curLo.length) && (curLo.length == curHi.length) &&
      (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0) &&
      checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt curLo (replaceAt curHi dim mid) left &&
      checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt (replaceAt curLo dim mid) curHi right

theorem checkVerifiedDyadicTree_sound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int)
    (curLo curHi : List Int) (tree : VerifiedDyadicTree)
    (hok : checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt curLo curHi tree = true)
    (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x curLo curHi (pow2Int B_work) (pow2Int_pos B_work))
    (hxROA : dotIntFrac c_V (evalMLPQ V x) ≤ Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList x eqLo eqHi (pow2Int B_work) (pow2Int_pos B_work) ∨
    (inBoxList y domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
     dotIntFrac c_V (evalMLPQ V y) < Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _) ∧
     Frac.zero < dotIntFrac c_V (evalMLPQ V x) ∧
     dotIntFrac c_V (evalMLPQ V y) < dotIntFrac c_V (evalMLPQ V x)) := by
  induction tree generalizing curLo curHi with
  | leaf cell =>
    simp only [checkVerifiedDyadicTree, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨⟨⟨hxLo, hxHi⟩, hBw⟩, hBa⟩, hLbPos⟩, hDomLo⟩, hDomHi⟩, hCell⟩
    have hxC : inBoxList x cell.base.xLo cell.base.xHi (pow2Int cell.base.certX.B_work) (pow2Int_pos cell.base.certX.B_work) := by
      rw [hxLo, hxHi, hBw]; exact hx
    have hRes := theorem_verified_coupled_cell_sound V c_V ctrl prog cell hCell oracle x hxC
    have hyBox : inBoxList (evalPlantProgram prog oracle ctrl x) cell.base.yLo cell.base.yHi (pow2Int B_work) (pow2Int_pos B_work) := by
      rw [← hBw]; exact hRes.1
    have hyDom := inBoxList_weaken_bool hyBox hDomLo hDomHi
    have hBaseParts := checkCoupledCellCert_parts (by
      simp only [checkVerifiedCoupledCellCert, Bool.and_eq_true] at hCell; exact hCell.1)
    have hPosBox : checkBoxCert V cell.base.xLo cell.base.xHi c_V 0 cell.base.certX = true := by
      simp only [checkBoxCert, Bool.and_eq_true, decide_eq_true_eq, Int.add_zero]
      exact ⟨hBaseParts.1, hLbPos⟩
    have hVPos0 := theorem_box_cert_sound V cell.base.xLo cell.base.xHi c_V 0 cell.base.certX hPosBox x hxC
    have hZ0 : Frac.eqv (dotIntFrac c_V (evalMLPQ V x) +
        Frac.ofDyadic 0 (pow2Int (cell.base.certX.B_a + cell.base.certX.B_work)) (pow2Int_pos _))
        (dotIntFrac c_V (evalMLPQ V x)) := by
      have h0 : Frac.eqv (Frac.ofDyadic 0 (pow2Int (cell.base.certX.B_a + cell.base.certX.B_work)) (pow2Int_pos _)) Frac.zero := by
        simp [Frac.eqv, Frac.ofDyadic, Frac.zero, Frac.ofInt]
      exact Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _) h0) (Frac.add_zero_eqv _)
    have hVPos : Frac.zero < dotIntFrac c_V (evalMLPQ V x) := frac_lt_of_eqv_right hZ0 hVPos0
    have hMargPosFrac : Frac.zero ≤ Frac.ofDyadic cell.base.marginInt
        (pow2Int (cell.base.B_dyn + cell.base.certX.B_a + cell.base.certX.B_work)) (pow2Int_pos _) := by
      simp [Frac.le_def, Frac.zero, Frac.ofInt, Frac.ofDyadic, hBaseParts.2]
    have hVLess : dotIntFrac c_V (evalMLPQ V (evalPlantProgram prog oracle ctrl x)) < dotIntFrac c_V (evalMLPQ V x) := by
      have hAdd := Frac.add_le_add (Frac.le_refl (dotIntFrac c_V (evalMLPQ V (evalPlantProgram prog oracle ctrl x)))) hMargPosFrac
      have hZ := Frac.eqv_le_congr_left (Frac.add_zero_eqv _) hAdd
      exact Frac.lt_of_le_of_lt hZ hRes.2.1
    exact Or.inr ⟨hyDom, Frac.lt_of_lt_of_le hVLess hxROA, hVPos, hVLess⟩
  | eqBall =>
    simp only [checkVerifiedDyadicTree, Bool.and_eq_true] at hok
    exact Or.inl (inBoxList_weaken_bool hx hok.1 hok.2)
  | outsideROA certGtRho =>
    simp only [checkVerifiedDyadicTree, Bool.and_eq_true, beq_iff_eq] at hok
    rcases hok with ⟨⟨hBw, hBa⟩, hBox⟩
    have hxC : inBoxList x curLo curHi (pow2Int certGtRho.B_work) (pow2Int_pos certGtRho.B_work) := by
      rw [hBw]; exact hx
    have hGt := theorem_box_cert_sound V curLo curHi c_V (-rhoInt) certGtRho hBox x hxC
    rw [hBa, hBw] at hGt
    have hEqvR : Frac.eqv (Frac.zero - Frac.ofDyadic (-rhoInt) (pow2Int (B_a + B_work)) (pow2Int_pos _))
        (Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _)) := by
      simp [Frac.eqv, Frac.zero, Frac.ofInt, Frac.ofDyadic, Frac.sub_num, Frac.sub_den]
    have hSub : Frac.zero - Frac.ofDyadic (-rhoInt) (pow2Int (B_a + B_work)) (pow2Int_pos _) <
        dotIntFrac c_V (evalMLPQ V x) := frac_sub_lt_iff.mpr hGt
    have hContra : Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _) <
        dotIntFrac c_V (evalMLPQ V x) := frac_lt_of_eqv_left hEqvR hSub
    have hNot : ¬ (Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _) <
        Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _)) := by
      simp only [Frac.lt_def]; omega
    exact False.elim (hNot (Frac.lt_of_lt_of_le hContra hxROA))
  | split dim mid left right ihL ihR =>
    simp only [checkVerifiedDyadicTree, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨hDimLt, _⟩, _⟩, _⟩, hOkL⟩, hOkR⟩
    have hXLen := inBoxList_length_lo hx
    have hDimX : dim < x.length := Nat.lt_of_lt_of_eq hDimLt hXLen.symm
    rcases frac_le_total (x.getD dim Frac.zero) (Frac.ofDyadic mid (pow2Int B_work) (pow2Int_pos B_work)) with hL | hR
    · exact ihL curLo (replaceAt curHi dim mid) hOkL (inBoxList_replaceAt_left (pow2Int_pos B_work) hx dim mid hDimX hL)
    · exact ihR (replaceAt curLo dim mid) curHi hOkR (inBoxList_replaceAt_right (pow2Int_pos B_work) hx dim mid hDimX hR)

def checkROACover (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int)
    (outerTree : VerifiedDyadicTree) (eqTree : EqBallTree) : Bool :=
  checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt domLo domHi outerTree &&
  checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt eqLo eqHi eqTree

theorem theorem_roa_forward_invariant
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int)
    (outerTree : VerifiedDyadicTree) (eqTree : EqBallTree)
    (hok : checkROACover V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt outerTree eqTree = true)
    (oracle : TrigOracle) (x : List Frac)
    (hxDom : inBoxList x domLo domHi (pow2Int B_work) (pow2Int_pos B_work))
    (hxROA : dotIntFrac c_V (evalMLPQ V x) ≤ Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList y domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
    dotIntFrac c_V (evalMLPQ V y) < Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _) ∧
    (inBoxList x eqLo eqHi (pow2Int B_work) (pow2Int_pos B_work) ∨
     (Frac.zero < dotIntFrac c_V (evalMLPQ V x) ∧
      dotIntFrac c_V (evalMLPQ V y) < dotIntFrac c_V (evalMLPQ V x))) := by
  simp only [checkROACover, Bool.and_eq_true] at hok
  rcases checkVerifiedDyadicTree_sound V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt
      domLo domHi outerTree hok.1 oracle x hxDom hxROA with hxEq | hDone
  · have hEq := checkEqBallTree_sound V c_V ctrl prog B_work B_a domLo domHi eqLo eqHi rhoInt eqTree hok.2 oracle x hxEq
    exact ⟨hEq.1, hEq.2, Or.inl hxEq⟩
  · exact ⟨hDone.1, hDone.2.1, Or.inr hDone.2.2⟩

structure VerifiedCBFCellCert where
  base      : CBFCellCert
  ctrlCerts : List (List Int × LinearLBCert × LinearLBCert)
  dynTrace  : List TraceStep

def checkVerifiedCBFCellCert (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (cell : VerifiedCBFCellCert) : Bool :=
  checkCBFCellCert H c_h cell.base &&
  (match ctrl with
   | none => cell.ctrlCerts.isEmpty
   | some cm => checkCtrlPairListSynced cm cell.base.certLoY.B_work cell.base.xLo cell.base.xHi cell.ctrlCerts) &&
  checkDynTrace prog cell.base.certLoY.B_work cell.base.B_dyn cell.base.xLo cell.base.xHi
    cell.ctrlCerts cell.dynTrace cell.base.A_f cell.base.b_f cell.base.e_f

theorem checkCBFCellCert_alpha_nonneg {H : DyadicMLP} {c_h : List Int} {cell : CBFCellCert}
    (hok : checkCBFCellCert H c_h cell = true) : 0 ≤ cell.oneMinusAlphaNum := by
  simp only [checkCBFCellCert, Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨_, _⟩, hA⟩, _⟩, _⟩, _⟩, _⟩, _⟩
  exact hA

theorem theorem_verified_cbf_cell_sound
    (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (cell : VerifiedCBFCellCert)
    (hok : checkVerifiedCBFCellCert H c_h ctrl prog cell = true)
    (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x cell.base.xLo cell.base.xHi (pow2Int cell.base.certLoY.B_work) (pow2Int_pos cell.base.certLoY.B_work)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList y cell.base.yLo cell.base.yHi (pow2Int cell.base.certLoY.B_work) (pow2Int_pos cell.base.certLoY.B_work) ∧
    Frac.ofDyadic cell.base.oneMinusAlphaNum (pow2Int cell.base.B_alpha) (pow2Int_pos cell.base.B_alpha) *
      dotIntFrac c_h (evalMLPQ H x) ≤ dotIntFrac c_h (evalMLPQ H y) := by
  simp only [checkVerifiedCBFCellCert, Bool.and_eq_true] at hok
  rcases hok with ⟨⟨hCbf, hCtrlOk⟩, hTrace⟩
  have hCtrl : CtrlCertsSound ctrl x cell.ctrlCerts := by
    cases ctrl with
    | none =>
      cases hcs : cell.ctrlCerts with
      | nil => simp [CtrlCertsSound]
      | cons _ _ => simp [hcs] at hCtrlOk
    | some cm =>
      dsimp only at hCtrlOk
      exact checkCtrlPairListSynced_sound cm hx cell.ctrlCerts hCtrlOk
  have hDyn := theorem_dyn_trace_sound prog cell.base.certLoY.B_work cell.base.B_dyn cell.base.xLo cell.base.xHi
    cell.ctrlCerts cell.dynTrace cell.base.A_f cell.base.b_f cell.base.e_f hTrace oracle ctrl x hx hCtrl
  exact theorem_cbf_cell_sound H c_h cell.base hCbf x (evalPlantProgram prog oracle ctrl x) hx hDyn

inductive DyadicCBFTree where
  | leaf (cell : VerifiedCBFCellCert)
  | outsideSafe (certNegH : LinearLBCert)
  | split (dim : Nat) (mid : Int) (left right : DyadicCBFTree)

def checkDyadicCBFTree (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (B_work : Nat) (domLo domHi : List Int)
    (curLo curHi : List Int) : DyadicCBFTree → Bool
  | .leaf cell =>
      (cell.base.xLo == curLo) && (cell.base.xHi == curHi) &&
      (cell.base.certLoY.B_work == B_work) &&
      listsLeBool domLo cell.base.yLo && listsLeBool cell.base.yHi domHi &&
      checkVerifiedCBFCellCert H c_h ctrl prog cell
  | .outsideSafe certNegH =>
      (certNegH.B_work == B_work) &&
      checkBoxCert H curLo curHi (vecNeg c_h) 0 certNegH
  | .split dim mid left right =>
      (dim < curLo.length) && (curLo.length == curHi.length) &&
      (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0) &&
      checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi curLo (replaceAt curHi dim mid) left &&
      checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi (replaceAt curLo dim mid) curHi right

theorem checkDyadicCBFTree_sound
    (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work : Nat) (domLo domHi curLo curHi : List Int) (tree : DyadicCBFTree)
    (hok : checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi curLo curHi tree = true)
    (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x curLo curHi (pow2Int B_work) (pow2Int_pos B_work))
    (hxSafe : Frac.zero ≤ dotIntFrac c_h (evalMLPQ H x)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList y domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
    Frac.zero ≤ dotIntFrac c_h (evalMLPQ H y) := by
  induction tree generalizing curLo curHi with
  | leaf cell =>
    simp only [checkDyadicCBFTree, Bool.and_eq_true, beq_iff_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨hxLo, hxHi⟩, hBw⟩, hDomLo⟩, hDomHi⟩, hCell⟩
    have hxC : inBoxList x cell.base.xLo cell.base.xHi (pow2Int cell.base.certLoY.B_work)
        (pow2Int_pos cell.base.certLoY.B_work) := by
      rw [hxLo, hxHi, hBw]; exact hx
    have hRes := theorem_verified_cbf_cell_sound H c_h ctrl prog cell hCell oracle x hxC
    have hyBox : inBoxList (evalPlantProgram prog oracle ctrl x) cell.base.yLo cell.base.yHi
        (pow2Int B_work) (pow2Int_pos B_work) := by
      rw [← hBw]; exact hRes.1
    have hyDom := inBoxList_weaken_bool hyBox hDomLo hDomHi
    have hAlpha0 : 0 ≤ cell.base.oneMinusAlphaNum := checkCBFCellCert_alpha_nonneg (by
      simp only [checkVerifiedCBFCellCert, Bool.and_eq_true] at hCell; exact hCell.1.1)
    have hPosProd : Frac.zero ≤ Frac.ofDyadic cell.base.oneMinusAlphaNum (pow2Int cell.base.B_alpha)
        (pow2Int_pos cell.base.B_alpha) * dotIntFrac c_h (evalMLPQ H x) := by
      apply Frac.nonneg_iff.mpr
      exact Frac.mul_nonneg_of_nonneg (by simp [Frac.ofDyadic, hAlpha0]) (Frac.nonneg_iff.mp hxSafe)
    exact ⟨hyDom, Frac.le_trans hPosProd hRes.2⟩
  | outsideSafe certNegH =>
    simp only [checkDyadicCBFTree, Bool.and_eq_true, beq_iff_eq] at hok
    have hxC : inBoxList x curLo curHi (pow2Int certNegH.B_work) (pow2Int_pos certNegH.B_work) := by
      rw [hok.1]; exact hx
    have hLtNeg := theorem_box_cert_sound H curLo curHi (vecNeg c_h) 0 certNegH hok.2 x hxC
    have hVNeg := dotIntFrac_vecNeg c_h (evalMLPQ H x)
    have hZero : Frac.eqv (dotIntFrac (vecNeg c_h) (evalMLPQ H x) +
        Frac.ofDyadic 0 (pow2Int (certNegH.B_a + certNegH.B_work)) (pow2Int_pos _))
        (-(dotIntFrac c_h (evalMLPQ H x))) := by
      have h0 : Frac.eqv (Frac.ofDyadic 0 (pow2Int (certNegH.B_a + certNegH.B_work)) (pow2Int_pos _)) Frac.zero := by
        simp [Frac.eqv, Frac.ofDyadic, Frac.zero, Frac.ofInt]
      exact Frac.eqv_trans (Frac.add_eqv_congr hVNeg h0) (Frac.add_zero_eqv _)
    have hNegPos := frac_lt_of_eqv_right hZero hLtNeg
    have hNegNonpos := Frac.neg_le_neg hxSafe
    have hZNeg : Frac.eqv (-Frac.zero) Frac.zero := by simp [Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den]
    have hContra := Frac.lt_of_lt_of_le hNegPos (Frac.eqv_le_congr_right hZNeg hNegNonpos)
    have hNot : ¬ (Frac.zero < Frac.zero) := by simp [Frac.lt_def]
    exact False.elim (hNot hContra)
  | split dim mid left right ihL ihR =>
    simp only [checkDyadicCBFTree, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨hDimLt, _⟩, _⟩, _⟩, hOkL⟩, hOkR⟩
    have hXLen := inBoxList_length_lo hx
    have hDimX : dim < x.length := Nat.lt_of_lt_of_eq hDimLt hXLen.symm
    rcases frac_le_total (x.getD dim Frac.zero) (Frac.ofDyadic mid (pow2Int B_work) (pow2Int_pos B_work)) with hL | hR
    · exact ihL curLo (replaceAt curHi dim mid) hOkL (inBoxList_replaceAt_left (pow2Int_pos B_work) hx dim mid hDimX hL)
    · exact ihR (replaceAt curLo dim mid) curHi hOkR (inBoxList_replaceAt_right (pow2Int_pos B_work) hx dim mid hDimX hR)

def boxObsGapSq (curLo curHi : List Int) (D_b D_obs : Int) : List (Nat × Int) → Bool × Int
  | [] => (true, 0)
  | (idx, cNum) :: rest =>
      let (okR, sumR) := boxObsGapSq curLo curHi D_b D_obs rest
      let loGap := curLo.getD idx 0 * D_obs - cNum * D_b
      let hiGap := cNum * D_b - curHi.getD idx 0 * D_obs
      let g := if 0 < loGap then loGap else if 0 < hiGap then hiGap else 0
      ((idx < curLo.length) && (curLo.length == curHi.length) && okR, g * g + sumR)

def boxOutsideBall (curLo curHi : List Int) (B_work : Nat)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int) : Bool :=
  let D_b := pow2Int B_work
  let D_obs := pow2Int B_obs
  let res := boxObsGapSq curLo curHi D_b D_obs centers
  res.1 && (rad2Num * (D_b * D_b) < res.2)

def distSqFrac (x : List Frac) (centers : List (Nat × Int)) (D_obs : Int) (hDo : 0 < D_obs) : Frac :=
  match centers with
  | [] => Frac.zero
  | (idx, cNum) :: rest =>
      let diff := x.getD idx Frac.zero - Frac.ofDyadic cNum D_obs hDo
      diff * diff + distSqFrac x rest D_obs hDo

def inBallObs (x : List Frac) (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int) : Prop :=
  let D_obs := pow2Int B_obs
  distSqFrac x centers D_obs (pow2Int_pos B_obs) ≤
    Frac.ofDyadic rad2Num (D_obs * D_obs) (Int.mul_pos (pow2Int_pos B_obs) (pow2Int_pos B_obs))

theorem frac_sq_nonneg (a : Frac) : Frac.zero ≤ a * a := by
  simp only [Frac.le_def, Frac.zero, Frac.ofInt, Frac.mul_num, Frac.mul_den, Int.zero_mul, Int.mul_one]
  by_cases ha : 0 ≤ a.num
  · exact Int.mul_nonneg ha ha
  · have hna : 0 ≤ -a.num := by omega
    have hn := Int.mul_nonneg hna hna
    rwa [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hn

theorem frac_sq_ge_of_abs_ge {a b : Frac} (ha : 0 ≤ a.num) (h : a ≤ b ∨ a ≤ -b) : a * a ≤ b * b := by
  have hAux : ∀ {u v : Frac}, 0 ≤ u.num → u ≤ v → u * u ≤ v * v := by
    intro u v hu huv
    simp only [Frac.le_def, Frac.mul_num, Frac.mul_den] at huv ⊢
    have hv : 0 ≤ v.num * u.den := Int.le_trans (Int.mul_nonneg hu (Int.le_of_lt v.den_pos)) huv
    have hProd := Int.mul_le_mul huv huv (Int.mul_nonneg hu (Int.le_of_lt v.den_pos)) hv
    have hL : (u.num * v.den) * (u.num * v.den) = (u.num * u.num) * (v.den * v.den) := by ac_rfl
    have hR : (v.num * u.den) * (v.num * u.den) = (v.num * v.num) * (u.den * u.den) := by ac_rfl
    rwa [hL, hR] at hProd
  rcases h with hb | hnb
  · exact hAux ha hb
  · have hNeg := hAux ha hnb
    have hEq : Frac.eqv ((-b) * (-b)) (b * b) := by
      simp [Frac.eqv, Frac.mul_num, Frac.mul_den, Frac.neg_num, Frac.neg_den, Int.neg_mul, Int.mul_neg]
    exact Frac.eqv_le_congr_right hEq hNeg

theorem boxObsGapSq_sound {curLo curHi : List Int} {B_work B_obs : Nat}
    {x : List Frac} (hx : inBoxList x curLo curHi (pow2Int B_work) (pow2Int_pos B_work))
    (centers : List (Nat × Int))
    (hOk : (boxObsGapSq curLo curHi (pow2Int B_work) (pow2Int B_obs) centers).1 = true) :
    Frac.ofDyadic (boxObsGapSq curLo curHi (pow2Int B_work) (pow2Int B_obs) centers).2
      (pow2Int B_work * pow2Int B_work * (pow2Int B_obs * pow2Int B_obs))
      (Int.mul_pos (Int.mul_pos (pow2Int_pos B_work) (pow2Int_pos B_work))
        (Int.mul_pos (pow2Int_pos B_obs) (pow2Int_pos B_obs))) ≤
      distSqFrac x centers (pow2Int B_obs) (pow2Int_pos B_obs) := by
  let D_b := pow2Int B_work
  let D_obs := pow2Int B_obs
  have hDb := pow2Int_pos B_work
  have hDo := pow2Int_pos B_obs
  have hxLenLo := inBoxList_length_lo hx
  induction centers with
  | nil =>
    simp [boxObsGapSq, distSqFrac, Frac.le_def, Frac.ofDyadic, Frac.zero, Frac.ofInt]
  | cons hd rest ih =>
    rcases hd with ⟨idx, cNum⟩
    simp only [boxObsGapSq, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hOk ⊢
    rcases hOk with ⟨⟨hIdxLt, _⟩, hRestOk⟩
    have hRest := ih hRestOk
    have hIdxX : idx < x.length := Nat.lt_of_lt_of_eq hIdxLt hxLenLo.symm
    have hxLo := inBoxList_lo_getD hx idx hIdxX
    have hxHi := inBoxList_hi_getD hx idx hIdxX
    let loGap := curLo.getD idx 0 * D_obs - cNum * D_b
    let hiGap := cNum * D_b - curHi.getD idx 0 * D_obs
    let g := if 0 < loGap then loGap else if 0 < hiGap then hiGap else 0
    let diff := x.getD idx Frac.zero - Frac.ofDyadic cNum D_obs hDo
    let gf := Frac.ofDyadic g (D_b * D_obs) (Int.mul_pos hDb hDo)
    have hDiffSq : gf * gf ≤ diff * diff := by
      by_cases h1 : 0 < loGap
      · have hgEq : g = loGap := by simp [g, h1]
        have hgNonneg : 0 ≤ gf.num := by simp [gf, Frac.ofDyadic, hgEq]; omega
        have hLe : gf ≤ diff := by
          have s1 := Frac.add_le_add hxLo (Frac.le_refl (-Frac.ofDyadic cNum D_obs hDo))
          have hEqL : Frac.eqv gf (Frac.ofDyadic (curLo.getD idx 0) D_b hDb - Frac.ofDyadic cNum D_obs hDo) := by
            simp only [Frac.eqv, gf, Frac.ofDyadic, Frac.sub_num, Frac.sub_den, hgEq, loGap]
            simp only [Int.add_mul, Int.neg_mul, Int.sub_eq_add_neg]
          exact Frac.eqv_le_congr_left (Frac.eqv_symm hEqL) s1
        exact frac_sq_ge_of_abs_ge hgNonneg (Or.inl hLe)
      · by_cases h2 : 0 < hiGap
        · have hgEq : g = hiGap := by simp [g, h1, h2]
          have hgNonneg : 0 ≤ gf.num := by simp [gf, Frac.ofDyadic, hgEq]; omega
          have hLeNeg : gf ≤ -diff := by
            have s1 := Frac.neg_le_neg (Frac.add_le_add hxHi (Frac.le_refl (-Frac.ofDyadic cNum D_obs hDo)))
            have hEqL : Frac.eqv gf (-(Frac.ofDyadic (curHi.getD idx 0) D_b hDb - Frac.ofDyadic cNum D_obs hDo)) := by
              simp only [Frac.eqv, gf, Frac.ofDyadic, Frac.sub_num, Frac.sub_den, Frac.neg_num, Frac.neg_den, hgEq, hiGap]
              simp only [Int.sub_mul, Int.add_mul, Int.neg_mul]; omega
            exact Frac.eqv_le_congr_left (Frac.eqv_symm hEqL) s1
          exact frac_sq_ge_of_abs_ge hgNonneg (Or.inr hLeNeg)
        · have hgEq : g = 0 := by simp [g, h1, h2]
          have hZero : Frac.eqv (gf * gf) Frac.zero := by
            simp [Frac.eqv, gf, Frac.ofDyadic, Frac.mul_num, Frac.mul_den, Frac.zero, Frac.ofInt, hgEq]
          exact Frac.eqv_le_congr_left (Frac.eqv_symm hZero) (frac_sq_nonneg diff)
    have hAdd := Frac.add_le_add hDiffSq hRest
    have hSumEq : Frac.eqv (Frac.ofDyadic (g * g + (boxObsGapSq curLo curHi D_b D_obs rest).2)
          (D_b * D_b * (D_obs * D_obs)) (Int.mul_pos (Int.mul_pos hDb hDb) (Int.mul_pos hDo hDo)))
        (gf * gf + Frac.ofDyadic (boxObsGapSq curLo curHi D_b D_obs rest).2
          (D_b * D_b * (D_obs * D_obs)) (Int.mul_pos (Int.mul_pos hDb hDb) (Int.mul_pos hDo hDo))) := by
      simp only [Frac.eqv, gf, Frac.ofDyadic, Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den]
      let S2 := (boxObsGapSq curLo curHi D_b D_obs rest).2
      let D4 := D_b * D_b * (D_obs * D_obs)
      have s1 : g * g * ((D_b * D_obs) * (D_b * D_obs) * D4) = D4 * (g * g * D4) := by
        dsimp only [D4]; ac_rfl
      have s2 : S2 * ((D_b * D_obs) * (D_b * D_obs) * D4) = D4 * (S2 * ((D_b * D_obs) * (D_b * D_obs))) := by
        dsimp only [D4]; ac_rfl
      rw [Int.add_mul, s1, s2, ← Int.mul_add, Int.mul_comm D4]
    exact Frac.eqv_le_congr_left (Frac.eqv_symm hSumEq) hAdd

theorem boxOutsideBall_sound {curLo curHi : List Int} {B_work B_obs : Nat}
    {centers : List (Nat × Int)} {rad2Num : Int}
    (hok : boxOutsideBall curLo curHi B_work centers B_obs rad2Num = true)
    {x : List Frac} (hx : inBoxList x curLo curHi (pow2Int B_work) (pow2Int_pos B_work)) :
    ¬ inBallObs x centers B_obs rad2Num := by
  intro hIn
  dsimp only [inBallObs] at hIn
  simp only [boxOutsideBall, Bool.and_eq_true, decide_eq_true_eq] at hok
  have hSum := boxObsGapSq_sound hx centers hok.1
  let D_b := pow2Int B_work
  let D_obs := pow2Int B_obs
  have hDb := pow2Int_pos B_work
  have hDo := pow2Int_pos B_obs
  have hLt : Frac.ofDyadic rad2Num (pow2Int B_obs * pow2Int B_obs) (Int.mul_pos hDo hDo) <
      Frac.ofDyadic (boxObsGapSq curLo curHi D_b D_obs centers).2
        (D_b * D_b * (D_obs * D_obs)) (Int.mul_pos (Int.mul_pos hDb hDb) (Int.mul_pos hDo hDo)) := by
    simp only [Frac.lt_def, Frac.ofDyadic]
    have hm := Int.mul_lt_mul_of_pos_right hok.2 (Int.mul_pos hDo hDo)
    have hL : rad2Num * (D_b * D_b) * (D_obs * D_obs) = rad2Num * (D_b * D_b * (D_obs * D_obs)) := by ac_rfl
    have hR : (boxObsGapSq curLo curHi D_b D_obs centers).2 * (pow2Int B_obs * pow2Int B_obs) =
        (boxObsGapSq curLo curHi D_b D_obs centers).2 * (D_obs * D_obs) := rfl
    rw [hL] at hm
    dsimp only [D_b, D_obs] at hm ⊢
    exact hm
  have hContra := Frac.lt_of_lt_of_le (Frac.lt_of_lt_of_le hLt hSum) hIn
  simp only [Frac.lt_def] at hContra
  omega

inductive DyadicObsTree where
  | insideObs (certNegH : LinearLBCert)
  | outsideBall
  | split (dim : Nat) (mid : Int) (left right : DyadicObsTree)

def checkDyadicObsTree (H : DyadicMLP) (c_h : List Int) (B_work : Nat)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int)
    (curLo curHi : List Int) : DyadicObsTree → Bool
  | .insideObs certNegH =>
      (certNegH.B_work == B_work) &&
      checkBoxCert H curLo curHi (vecNeg c_h) 0 certNegH
  | .outsideBall =>
      boxOutsideBall curLo curHi B_work centers B_obs rad2Num
  | .split dim mid left right =>
      (dim < curLo.length) && (curLo.length == curHi.length) &&
      (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0) &&
      checkDyadicObsTree H c_h B_work centers B_obs rad2Num curLo (replaceAt curHi dim mid) left &&
      checkDyadicObsTree H c_h B_work centers B_obs rad2Num (replaceAt curLo dim mid) curHi right

theorem checkDyadicObsTree_sound (H : DyadicMLP) (c_h : List Int) (B_work : Nat)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int)
    (curLo curHi : List Int) (tree : DyadicObsTree)
    (hok : checkDyadicObsTree H c_h B_work centers B_obs rad2Num curLo curHi tree = true)
    (x : List Frac) (hx : inBoxList x curLo curHi (pow2Int B_work) (pow2Int_pos B_work))
    (hxObs : inBallObs x centers B_obs rad2Num) :
    dotIntFrac c_h (evalMLPQ H x) < Frac.zero := by
  induction tree generalizing curLo curHi with
  | insideObs certNegH =>
    simp only [checkDyadicObsTree, Bool.and_eq_true, beq_iff_eq] at hok
    have hxC : inBoxList x curLo curHi (pow2Int certNegH.B_work) (pow2Int_pos certNegH.B_work) := by
      rw [hok.1]; exact hx
    have hLtNeg := theorem_box_cert_sound H curLo curHi (vecNeg c_h) 0 certNegH hok.2 x hxC
    have hVNeg := dotIntFrac_vecNeg c_h (evalMLPQ H x)
    have hZero : Frac.eqv (dotIntFrac (vecNeg c_h) (evalMLPQ H x) +
        Frac.ofDyadic 0 (pow2Int (certNegH.B_a + certNegH.B_work)) (pow2Int_pos _))
        (-(dotIntFrac c_h (evalMLPQ H x))) := by
      have h0 : Frac.eqv (Frac.ofDyadic 0 (pow2Int (certNegH.B_a + certNegH.B_work)) (pow2Int_pos _)) Frac.zero := by
        simp [Frac.eqv, Frac.ofDyadic, Frac.zero, Frac.ofInt]
      exact Frac.eqv_trans (Frac.add_eqv_congr hVNeg h0) (Frac.add_zero_eqv _)
    have hNegPos := frac_lt_of_eqv_right hZero hLtNeg
    have hLt := Frac.neg_le_neg (Frac.le_of_lt hNegPos)
    have hNegNeg := frac_neg_neg_eqv (dotIntFrac c_h (evalMLPQ H x))
    have hZ : Frac.eqv (-Frac.zero) Frac.zero := by simp [Frac.eqv, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den]
    -- Strictly `<`: `0 < -h(x)` gives `h(x) < 0` directly via `lt_def`
    simp only [Frac.lt_def, Frac.zero, Frac.ofInt, Frac.neg_num, Frac.neg_den, Int.zero_mul, Int.mul_one] at hNegPos ⊢
    omega
  | outsideBall =>
    exact False.elim (boxOutsideBall_sound hok hx hxObs)
  | split dim mid left right ihL ihR =>
    simp only [checkDyadicObsTree, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨hDimLt, _⟩, _⟩, _⟩, hOkL⟩, hOkR⟩
    have hXLen := inBoxList_length_lo hx
    have hDimX : dim < x.length := Nat.lt_of_lt_of_eq hDimLt hXLen.symm
    rcases frac_le_total (x.getD dim Frac.zero) (Frac.ofDyadic mid (pow2Int B_work) (pow2Int_pos B_work)) with hL | hR
    · exact ihL curLo (replaceAt curHi dim mid) hOkL (inBoxList_replaceAt_left (pow2Int_pos B_work) hx dim mid hDimX hL)
    · exact ihR (replaceAt curLo dim mid) curHi hOkR (inBoxList_replaceAt_right (pow2Int_pos B_work) hx dim mid hDimX hR)

def checkCBFFullSafety (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work : Nat) (domLo domHi : List Int)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int)
    (cbfTree : DyadicCBFTree) (obsTree : DyadicObsTree) : Bool :=
  checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi domLo domHi cbfTree &&
  checkDyadicObsTree H c_h B_work centers B_obs rad2Num domLo domHi obsTree

theorem theorem_cbf_cover_sound
    (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work : Nat) (domLo domHi : List Int)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int)
    (cbfTree : DyadicCBFTree) (obsTree : DyadicObsTree)
    (hok : checkCBFFullSafety H c_h ctrl prog B_work domLo domHi centers B_obs rad2Num cbfTree obsTree = true)
    (oracle : TrigOracle) (x : List Frac)
    (hxDom : inBoxList x domLo domHi (pow2Int B_work) (pow2Int_pos B_work))
    (hxSafe : Frac.zero ≤ dotIntFrac c_h (evalMLPQ H x)) :
    ¬ inBallObs x centers B_obs rad2Num ∧
    (let y := evalPlantProgram prog oracle ctrl x
     inBoxList y domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
     Frac.zero ≤ dotIntFrac c_h (evalMLPQ H y)) := by
  simp only [checkCBFFullSafety, Bool.and_eq_true] at hok
  constructor
  · intro hIn
    have hNeg := checkDyadicObsTree_sound H c_h B_work centers B_obs rad2Num domLo domHi obsTree hok.2 x hxDom hIn
    have hNot : ¬ (Frac.zero < Frac.zero) := by simp [Frac.lt_def]
    exact hNot (Frac.lt_of_le_of_lt hxSafe hNeg)
  · exact checkDyadicCBFTree_sound H c_h ctrl prog B_work domLo domHi domLo domHi cbfTree hok.1 oracle x hxDom hxSafe

-- =========================================================================
-- O(1) Structural Tree Composition Helpers for Sharded Verified Exports
-- =========================================================================

theorem checkEqBallTree_leaf_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi : List Int) (rhoInt : Int) (curLo curHi : List Int) (cell : EqBallCellCert)
    (hHd : ((cell.xLo == curLo) && (cell.xHi == curHi) && (cell.B_work == B_work) && (cell.B_a == B_a)) = true)
    (hCell : checkEqBallCellCert V c_V ctrl prog domLo domHi rhoInt cell = true) :
    checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt curLo curHi (.leaf cell) = true := by
  simp only [checkEqBallTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hCell⟩

theorem checkEqBallTree_split_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (dim : Nat) (mid : Int) (left right : EqBallTree)
    (hHd : ((dim < curLo.length) && (curLo.length == curHi.length) &&
            (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0)) = true)
    (hL : checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt curLo (replaceAt curHi dim mid) left = true)
    (hR : checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt (replaceAt curLo dim mid) curHi right = true) :
    checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt curLo curHi (.split dim mid left right) = true := by
  simp only [checkEqBallTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨⟨hHd, hL⟩, hR⟩

theorem checkVerifiedDyadicTree_eqBall_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (h : (listsLeBool eqLo curLo && listsLeBool curHi eqHi) = true) :
    checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt curLo curHi .eqBall = true := h

theorem checkVerifiedDyadicTree_outsideROA_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int) (curLo curHi : List Int) (certGtRho : LinearLBCert)
    (hHd : ((certGtRho.B_work == B_work) && (certGtRho.B_a == B_a)) = true)
    (hBox : checkBoxCert V curLo curHi c_V (-rhoInt) certGtRho = true) :
    checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt curLo curHi (.outsideROA certGtRho) = true := by
  simp only [checkVerifiedDyadicTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hBox⟩

theorem checkVerifiedDyadicTree_leaf_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (cell : VerifiedCoupledCellCert)
    (hHd : ((cell.base.xLo == curLo) && (cell.base.xHi == curHi) &&
            (cell.base.certX.B_work == B_work) && (cell.base.certX.B_a == B_a) &&
            (0 < cell.base.certX.lb_int) &&
            listsLeBool domLo cell.base.yLo && listsLeBool cell.base.yHi domHi) = true)
    (hCell : checkVerifiedCoupledCellCert V c_V ctrl prog cell = true) :
    checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt curLo curHi (.leaf cell) = true := by
  simp only [checkVerifiedDyadicTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hCell⟩

theorem checkVerifiedDyadicTree_split_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int) (curLo curHi : List Int)
    (dim : Nat) (mid : Int) (left right : VerifiedDyadicTree)
    (hHd : ((dim < curLo.length) && (curLo.length == curHi.length) &&
            (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0)) = true)
    (hL : checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt curLo (replaceAt curHi dim mid) left = true)
    (hR : checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt (replaceAt curLo dim mid) curHi right = true) :
    checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt curLo curHi (.split dim mid left right) = true := by
  simp only [checkVerifiedDyadicTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨⟨hHd, hL⟩, hR⟩

theorem checkROACover_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (eqLo eqHi domLo domHi : List Int) (rhoInt : Int)
    (outerTree : VerifiedDyadicTree) (eqTree : EqBallTree)
    (hO : checkVerifiedDyadicTree V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt domLo domHi outerTree = true)
    (hE : checkEqBallTree V c_V ctrl prog B_work B_a domLo domHi rhoInt eqLo eqHi eqTree = true) :
    checkROACover V c_V ctrl prog B_work B_a eqLo eqHi domLo domHi rhoInt outerTree eqTree = true := by
  simp only [checkROACover, Bool.and_eq_true]
  exact ⟨hO, hE⟩

theorem checkDyadicCBFTree_leaf_ok (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (B_work : Nat) (domLo domHi curLo curHi : List Int) (cell : VerifiedCBFCellCert)
    (hHd : ((cell.base.xLo == curLo) && (cell.base.xHi == curHi) &&
            (cell.base.certLoY.B_work == B_work) &&
            listsLeBool domLo cell.base.yLo && listsLeBool cell.base.yHi domHi) = true)
    (hCell : checkVerifiedCBFCellCert H c_h ctrl prog cell = true) :
    checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi curLo curHi (.leaf cell) = true := by
  simp only [checkDyadicCBFTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hCell⟩

theorem checkDyadicCBFTree_outsideSafe_ok (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (B_work : Nat) (domLo domHi curLo curHi : List Int) (certNegH : LinearLBCert)
    (hHd : (certNegH.B_work == B_work) = true)
    (hBox : checkBoxCert H curLo curHi (vecNeg c_h) 0 certNegH = true) :
    checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi curLo curHi (.outsideSafe certNegH) = true := by
  simp only [checkDyadicCBFTree, Bool.and_eq_true]
  exact ⟨hHd, hBox⟩

theorem checkDyadicCBFTree_split_ok (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP)
    (prog : PlantProgram) (B_work : Nat) (domLo domHi curLo curHi : List Int)
    (dim : Nat) (mid : Int) (left right : DyadicCBFTree)
    (hHd : ((dim < curLo.length) && (curLo.length == curHi.length) &&
            (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0)) = true)
    (hL : checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi curLo (replaceAt curHi dim mid) left = true)
    (hR : checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi (replaceAt curLo dim mid) curHi right = true) :
    checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi curLo curHi (.split dim mid left right) = true := by
  simp only [checkDyadicCBFTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨⟨hHd, hL⟩, hR⟩

theorem checkDyadicObsTree_insideObs_ok (H : DyadicMLP) (c_h : List Int) (B_work : Nat)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int) (curLo curHi : List Int) (certNegH : LinearLBCert)
    (hHd : (certNegH.B_work == B_work) = true)
    (hBox : checkBoxCert H curLo curHi (vecNeg c_h) 0 certNegH = true) :
    checkDyadicObsTree H c_h B_work centers B_obs rad2Num curLo curHi (.insideObs certNegH) = true := by
  simp only [checkDyadicObsTree, Bool.and_eq_true]
  exact ⟨hHd, hBox⟩

theorem checkDyadicObsTree_outsideBall_ok (H : DyadicMLP) (c_h : List Int) (B_work : Nat)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int) (curLo curHi : List Int)
    (hOut : boxOutsideBall curLo curHi B_work centers B_obs rad2Num = true) :
    checkDyadicObsTree H c_h B_work centers B_obs rad2Num curLo curHi .outsideBall = true := hOut

theorem checkDyadicObsTree_split_ok (H : DyadicMLP) (c_h : List Int) (B_work : Nat)
    (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int) (curLo curHi : List Int)
    (dim : Nat) (mid : Int) (left right : DyadicObsTree)
    (hHd : ((dim < curLo.length) && (curLo.length == curHi.length) &&
            (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0)) = true)
    (hL : checkDyadicObsTree H c_h B_work centers B_obs rad2Num curLo (replaceAt curHi dim mid) left = true)
    (hR : checkDyadicObsTree H c_h B_work centers B_obs rad2Num (replaceAt curLo dim mid) curHi right = true) :
    checkDyadicObsTree H c_h B_work centers B_obs rad2Num curLo curHi (.split dim mid left right) = true := by
  simp only [checkDyadicObsTree, Bool.and_eq_true] at hHd ⊢
  exact ⟨⟨hHd, hL⟩, hR⟩

theorem checkCBFFullSafety_ok (H : DyadicMLP) (c_h : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work : Nat) (domLo domHi : List Int) (centers : List (Nat × Int)) (B_obs : Nat) (rad2Num : Int)
    (cbfTree : DyadicCBFTree) (obsTree : DyadicObsTree)
    (hC : checkDyadicCBFTree H c_h ctrl prog B_work domLo domHi domLo domHi cbfTree = true)
    (hO : checkDyadicObsTree H c_h B_work centers B_obs rad2Num domLo domHi obsTree = true) :
    checkCBFFullSafety H c_h ctrl prog B_work domLo domHi centers B_obs rad2Num cbfTree obsTree = true := by
  simp only [checkCBFFullSafety, Bool.and_eq_true]
  exact ⟨hC, hO⟩

/-! ## Complete Sibling-Covering Boundary Cell Subtrees (`CellSubtree`) -/

inductive CellSubtree where
  | leaf (cell : VerifiedCoupledCellCert)
  | split (dim : Nat) (mid : Int) (left right : CellSubtree)

def checkCellSubtree (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi curLo curHi : List Int) : CellSubtree → Bool
  | .leaf cell =>
      (cell.base.xLo == curLo) && (cell.base.xHi == curHi) &&
      (cell.base.certX.B_work == B_work) && (cell.base.certX.B_a == B_a) &&
      (0 < cell.base.certX.lb_int) &&
      listsLeBool domLo cell.base.yLo && listsLeBool cell.base.yHi domHi &&
      checkVerifiedCoupledCellCert V c_V ctrl prog cell
  | .split dim mid left right =>
      (dim < curLo.length) && (curLo.length == curHi.length) &&
      (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0) &&
      checkCellSubtree V c_V ctrl prog B_work B_a domLo domHi curLo (replaceAt curHi dim mid) left &&
      checkCellSubtree V c_V ctrl prog B_work B_a domLo domHi (replaceAt curLo dim mid) curHi right

theorem checkCellSubtree_leaf_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi curLo curHi : List Int) (cell : VerifiedCoupledCellCert)
    (hHd : ((cell.base.xLo == curLo) && (cell.base.xHi == curHi) &&
            (cell.base.certX.B_work == B_work) && (cell.base.certX.B_a == B_a) &&
            (0 < cell.base.certX.lb_int) &&
            listsLeBool domLo cell.base.yLo && listsLeBool cell.base.yHi domHi) = true)
    (hCell : checkVerifiedCoupledCellCert V c_V ctrl prog cell = true) :
    checkCellSubtree V c_V ctrl prog B_work B_a domLo domHi curLo curHi (.leaf cell) = true := by
  simp only [checkCellSubtree, Bool.and_eq_true] at hHd ⊢
  exact ⟨hHd, hCell⟩

theorem checkCellSubtree_split_ok (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi curLo curHi : List Int)
    (dim : Nat) (mid : Int) (left right : CellSubtree)
    (hHd : ((dim < curLo.length) && (curLo.length == curHi.length) &&
            (curLo.getD dim 0 ≤ mid) && (mid ≤ curHi.getD dim 0)) = true)
    (hL : checkCellSubtree V c_V ctrl prog B_work B_a domLo domHi curLo (replaceAt curHi dim mid) left = true)
    (hR : checkCellSubtree V c_V ctrl prog B_work B_a domLo domHi (replaceAt curLo dim mid) curHi right = true) :
    checkCellSubtree V c_V ctrl prog B_work B_a domLo domHi curLo curHi (.split dim mid left right) = true := by
  simp only [checkCellSubtree, Bool.and_eq_true] at hHd ⊢
  exact ⟨⟨hHd, hL⟩, hR⟩

theorem theorem_cell_subtree_sound
    (V : DyadicMLP) (c_V : List Int) (ctrl : Option DyadicMLP) (prog : PlantProgram)
    (B_work B_a : Nat) (domLo domHi origLo origHi : List Int) (sub : CellSubtree)
    (hok : checkCellSubtree V c_V ctrl prog B_work B_a domLo domHi origLo origHi sub = true)
    (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x origLo origHi (pow2Int B_work) (pow2Int_pos B_work)) :
    let y := evalPlantProgram prog oracle ctrl x
    inBoxList y domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
    Frac.zero < dotIntFrac c_V (evalMLPQ V x) ∧
    dotIntFrac c_V (evalMLPQ V y) < dotIntFrac c_V (evalMLPQ V x) := by
  induction sub generalizing origLo origHi with
  | leaf cell =>
    simp only [checkCellSubtree, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨⟨⟨hxLo, hxHi⟩, hBw⟩, hBa⟩, hLbPos⟩, hDomLo⟩, hDomHi⟩, hCell⟩
    have hxC : inBoxList x cell.base.xLo cell.base.xHi (pow2Int cell.base.certX.B_work) (pow2Int_pos cell.base.certX.B_work) := by
      rw [hxLo, hxHi, hBw]; exact hx
    have hRes := theorem_verified_coupled_cell_sound V c_V ctrl prog cell hCell oracle x hxC
    have hyBox : inBoxList (evalPlantProgram prog oracle ctrl x) cell.base.yLo cell.base.yHi (pow2Int B_work) (pow2Int_pos B_work) := by
      rw [← hBw]; exact hRes.1
    have hyDom := inBoxList_weaken_bool hyBox hDomLo hDomHi
    have hBaseParts := checkCoupledCellCert_parts (by
      simp only [checkVerifiedCoupledCellCert, Bool.and_eq_true] at hCell; exact hCell.1)
    have hPosBox : checkBoxCert V cell.base.xLo cell.base.xHi c_V 0 cell.base.certX = true := by
      simp only [checkBoxCert, Bool.and_eq_true, decide_eq_true_eq, Int.add_zero]
      exact ⟨hBaseParts.1, hLbPos⟩
    have hVPos0 := theorem_box_cert_sound V cell.base.xLo cell.base.xHi c_V 0 cell.base.certX hPosBox x hxC
    have hZ0 : Frac.eqv (dotIntFrac c_V (evalMLPQ V x) +
        Frac.ofDyadic 0 (pow2Int (cell.base.certX.B_a + cell.base.certX.B_work)) (pow2Int_pos _))
        (dotIntFrac c_V (evalMLPQ V x)) := by
      have h0 : Frac.eqv (Frac.ofDyadic 0 (pow2Int (cell.base.certX.B_a + cell.base.certX.B_work)) (pow2Int_pos _)) Frac.zero := by
        simp [Frac.eqv, Frac.ofDyadic, Frac.zero, Frac.ofInt]
      exact Frac.eqv_trans (Frac.add_eqv_congr (Frac.eqv_refl _) h0) (Frac.add_zero_eqv _)
    have hVPos : Frac.zero < dotIntFrac c_V (evalMLPQ V x) := frac_lt_of_eqv_right hZ0 hVPos0
    have hMargPosFrac : Frac.zero ≤ Frac.ofDyadic cell.base.marginInt
        (pow2Int (cell.base.B_dyn + cell.base.certX.B_a + cell.base.certX.B_work)) (pow2Int_pos _) := by
      simp [Frac.le_def, Frac.zero, Frac.ofInt, Frac.ofDyadic, hBaseParts.2]
    have hVLess : dotIntFrac c_V (evalMLPQ V (evalPlantProgram prog oracle ctrl x)) < dotIntFrac c_V (evalMLPQ V x) := by
      have hAdd := Frac.add_le_add (Frac.le_refl (dotIntFrac c_V (evalMLPQ V (evalPlantProgram prog oracle ctrl x)))) hMargPosFrac
      have hZ := Frac.eqv_le_congr_left (Frac.add_zero_eqv _) hAdd
      exact Frac.lt_of_le_of_lt hZ hRes.2.1
    exact ⟨hyDom, hVPos, hVLess⟩
  | split dim mid left right ihL ihR =>
    simp only [checkCellSubtree, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨⟨⟨⟨hDimLt, _⟩, _⟩, _⟩, hOkL⟩, hOkR⟩
    have hXLen := inBoxList_length_lo hx
    have hDimX : dim < x.length := Nat.lt_of_lt_of_eq hDimLt hXLen.symm
    rcases frac_le_total (x.getD dim Frac.zero) (Frac.ofDyadic mid (pow2Int B_work) (pow2Int_pos B_work)) with hL | hR
    · exact ihL origLo (replaceAt origHi dim mid) hOkL (inBoxList_replaceAt_left (pow2Int_pos B_work) hx dim mid hDimX hL)
    · exact ihR (replaceAt origLo dim mid) origHi hOkR (inBoxList_replaceAt_right (pow2Int_pos B_work) hx dim mid hDimX hR)

/-! ## Computable Non-Emptiness Witness Checkers (`ROA` & `CBF Safe Set`) -/

def fracLeBool (a b : Frac) : Bool := a.num * b.den ≤ b.num * a.den

theorem fracLeBool_sound {a b : Frac} (h : fracLeBool a b = true) : a ≤ b := by
  simp only [fracLeBool, decide_eq_true_eq] at h
  exact h

def evalDyadicVec (pt : List Int) (D : Int) (hD : 0 < D) : List Frac :=
  pt.map (fun v => Frac.ofDyadic v D hD)

theorem inBoxList_of_listsLeBool {pt lo hi : List Int} {D : Int} (hD : 0 < D)
    (hL1 : listsLeBool lo pt = true) (hL2 : listsLeBool pt hi = true) :
    inBoxList (evalDyadicVec pt D hD) lo hi D hD := by
  induction pt generalizing lo hi with
  | nil =>
    cases lo <;> cases hi <;> simp [listsLeBool, inBoxList, evalDyadicVec] at hL1 hL2 ⊢
  | cons p ps ih =>
    cases lo with | nil => simp [listsLeBool] at hL1 | cons l ls =>
    cases hi with | nil => simp [listsLeBool] at hL2 | cons u us =>
      simp only [listsLeBool, Bool.and_eq_true, decide_eq_true_eq] at hL1 hL2
      simp only [evalDyadicVec, List.map, inBoxList, Frac.le_def, Frac.ofDyadic]
      have h1 : l * D ≤ p * D := Int.mul_le_mul_of_nonneg_right hL1.1 (Int.le_of_lt hD)
      have h2 : p * D ≤ u * D := Int.mul_le_mul_of_nonneg_right hL2.1 (Int.le_of_lt hD)
      exact ⟨⟨h1, h2⟩, ih hL1.2 hL2.2⟩

def checkROAPoint (V : DyadicMLP) (c_V : List Int) (B_work B_a : Nat)
    (domLo domHi : List Int) (rhoInt : Int) (pt : List Int) : Bool :=
  listsLeBool domLo pt && listsLeBool pt domHi &&
  fracLeBool
    (dotIntFrac c_V (evalMLPQ V (evalDyadicVec pt (pow2Int B_work) (pow2Int_pos B_work))))
    (Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _))

theorem checkROAPoint_sound (V : DyadicMLP) (c_V : List Int) (B_work B_a : Nat)
    (domLo domHi : List Int) (rhoInt : Int) (pt : List Int)
    (hok : checkROAPoint V c_V B_work B_a domLo domHi rhoInt pt = true) :
    let x := evalDyadicVec pt (pow2Int B_work) (pow2Int_pos B_work)
    inBoxList x domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
    dotIntFrac c_V (evalMLPQ V x) ≤ Frac.ofDyadic rhoInt (pow2Int (B_a + B_work)) (pow2Int_pos _) := by
  simp only [checkROAPoint, Bool.and_eq_true] at hok
  exact ⟨inBoxList_of_listsLeBool (pow2Int_pos B_work) hok.1.1 hok.1.2, fracLeBool_sound hok.2⟩

def checkCBFSafePoint (H : DyadicMLP) (c_h : List Int) (B_work : Nat)
    (domLo domHi : List Int) (pt : List Int) : Bool :=
  listsLeBool domLo pt && listsLeBool pt domHi &&
  fracLeBool Frac.zero
    (dotIntFrac c_h (evalMLPQ H (evalDyadicVec pt (pow2Int B_work) (pow2Int_pos B_work))))

theorem checkCBFSafePoint_sound (H : DyadicMLP) (c_h : List Int) (B_work : Nat)
    (domLo domHi : List Int) (pt : List Int)
    (hok : checkCBFSafePoint H c_h B_work domLo domHi pt = true) :
    let x := evalDyadicVec pt (pow2Int B_work) (pow2Int_pos B_work)
    inBoxList x domLo domHi (pow2Int B_work) (pow2Int_pos B_work) ∧
    Frac.zero ≤ dotIntFrac c_h (evalMLPQ H x) := by
  simp only [checkCBFSafePoint, Bool.and_eq_true] at hok
  exact ⟨inBoxList_of_listsLeBool (pow2Int_pos B_work) hok.1.1 hok.1.2, fracLeBool_sound hok.2⟩

end CertVerifier
