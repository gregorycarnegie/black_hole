module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/- Thin-shell wormhole networks of verification/network.md. Each region is flat space,
   ds² = -dt² + dX², with balls removed; paired mouths of radius a are glued by n_B = O n_A,
   O orthogonal. A past-directed ray with unit energy is X(s) = X₀ + s d, t = t₀ - s, |d| = 1.
   At a mouth with outward normal n, d becomes O (d - 2 (d·n) n). These are exact-real
   statements about the model; the binary32 event tests of `shared.rs` are not covered. -/
@[expose] public section
noncomputable section

namespace BlackHole.Network

open Matrix

abbrev V3 := Fin 3 → ℝ

/-! ## MN1: entering a sphere along a straight line -/

/-- |m + s d|² - a² for |d| = 1, with b = m·d and c = |m|² - a²: the quadratic of `entry`. -/
def sphereQuad (b c s : ℝ) : ℝ := s^2 + 2*b*s + c

theorem sphere_root_relation (m d : V3) (a s : ℝ) (hd : d ⬝ᵥ d = 1) :
    (m + s • d) ⬝ᵥ (m + s • d) - a^2 = sphereQuad (m ⬝ᵥ d) (m ⬝ᵥ m - a^2) s := by
  simp only [sphereQuad, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul,
    smul_eq_mul, hd, dotProduct_comm d m]
  ring

/-- The squared distance from the centre to the line, h² = |m|² - b², satisfies
    b² - c = a² - h²: `entry` computes the discriminant as (a - h)(a + h). -/
theorem discriminant_eq (b mm a h : ℝ) (hh : h^2 = mm - b^2) :
    b^2 - (mm - a^2) = (a - h) * (a + h) := by
  linear_combination hh

/-- h² = |m - b d|², the perpendicular part used in `entry`, for |d| = 1. -/
theorem perp_sq (m d : V3) (hd : d ⬝ᵥ d = 1) :
    (m - (m ⬝ᵥ d) • d) ⬝ᵥ (m - (m ⬝ᵥ d) • d) = m ⬝ᵥ m - (m ⬝ᵥ d)^2 := by
  simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, hd,
    dotProduct_comm d m]
  ring

/-- The near root -b - √(b² - c) equals c / (-b + √(b² - c)), the cancellation-free form. -/
theorem near_root_eq (b c : ℝ) (hD : 0 ≤ b^2 - c) (hden : -b + Real.sqrt (b^2 - c) ≠ 0) :
    -b - Real.sqrt (b^2 - c) = c / (-b + Real.sqrt (b^2 - c)) := by
  rw [eq_div_iff hden]
  have := Real.sq_sqrt hD
  linear_combination -this

theorem quad_factor (b c : ℝ) (hD : 0 ≤ b^2 - c) (s : ℝ) :
    sphereQuad b c s = (s - (-b - Real.sqrt (b^2 - c))) * (s - (-b + Real.sqrt (b^2 - c))) := by
  have := Real.sq_sqrt hD
  unfold sphereQuad
  linear_combination this

/-- From outside the ball (c ≥ 0) moving inwards (b < 0) the near root is ahead, s₋ ≥ 0. -/
theorem near_root_nonneg (b c : ℝ) (hc : 0 ≤ c) (hb : b < 0) :
    0 ≤ -b - Real.sqrt (b^2 - c) := by
  have hs : Real.sqrt (b^2 - c) ≤ -b := by
    rw [Real.sqrt_le_left (by linarith)]
    nlinarith
  linarith

/-- Before the near root the line is outside the sphere: s₋ is the first contact. -/
theorem outside_before_near_root (b c s : ℝ) (hD : 0 ≤ b^2 - c)
    (hs : s < -b - Real.sqrt (b^2 - c)) : 0 < sphereQuad b c s := by
  rw [quad_factor b c hD]
  have := Real.sqrt_nonneg (b^2 - c)
  apply mul_pos_of_neg_of_neg <;> linarith

/-- Moving away (b ≥ 0) from outside (c ≥ 0): no point ahead is inside the ball. -/
theorem no_entry_moving_away (b c s : ℝ) (hb : 0 ≤ b) (hc : 0 ≤ c) (hs : 0 ≤ s) :
    0 ≤ sphereQuad b c s := by
  unfold sphereQuad; positivity

/-- A line that passes closer than a (h < a) enters the open ball: its closest point -b is
    strictly inside. -/
theorem crossing_enters (b mm a h : ℝ) (hh : h^2 = mm - b^2) (h0 : 0 ≤ h) (ha : h < a) :
    sphereQuad b (mm - a^2) (-b) < 0 := by
  unfold sphereQuad; nlinarith

/-- A grazing line (h = a) touches the sphere but never enters the open ball. -/
theorem grazing_touches (b mm a h : ℝ) (hh : h^2 = mm - b^2) (ha : h = a) (s : ℝ) :
    0 ≤ sphereQuad b (mm - a^2) s ∧ sphereQuad b (mm - a^2) (-b) = 0 := by
  subst ha
  unfold sphereQuad
  constructor
  · nlinarith [sq_nonneg (s + b)]
  · linear_combination -hh

/-- A line that passes farther than a (h > a) never meets the sphere. -/
theorem miss_never_meets (b mm a h : ℝ) (hh : h^2 = mm - b^2) (h0 : 0 ≤ a) (ha : a < h)
    (s : ℝ) : 0 < sphereQuad b (mm - a^2) s := by
  unfold sphereQuad; nlinarith [sq_nonneg (s + b)]

/-- Escape in the flat chart: from outside an enclosing ball (|x|² ≥ ρ²) moving outwards
    (x·d ≥ 0), the ray never comes back inside it, so it meets no mouth there. -/
theorem enclosing_escape (x d : V3) (ρ s : ℝ) (hx : ρ^2 ≤ x ⬝ᵥ x) (hxd : 0 ≤ x ⬝ᵥ d)
    (hs : 0 ≤ s) : ρ^2 ≤ (x + s • d) ⬝ᵥ (x + s • d) := by
  simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul,
    dotProduct_comm d x]
  have : 0 ≤ d ⬝ᵥ d := Finset.sum_nonneg fun i _ => mul_self_nonneg (d i)
  nlinarith [mul_nonneg hs hxd, mul_nonneg (mul_nonneg hs hs) this]

/-! ## MN2: the gluing map -/

/-- The direction leaving the partner: O (d - 2 (d·n) n). -/
def crossDir (O : Matrix (Fin 3) (Fin 3) ℝ) (n d : V3) : V3 := O *ᵥ (d - (2 * (d ⬝ᵥ n)) • n)

theorem orthogonal_dot (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (v w : V3) :
    (O *ᵥ v) ⬝ᵥ (O *ᵥ w) = v ⬝ᵥ w := by
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, hO, one_mulVec]

/-- The reflection d ↦ d - 2 (d·n) n preserves dot products when |n| = 1. -/
theorem reflect_dot (n v w : V3) (hn : n ⬝ᵥ n = 1) :
    (v - (2 * (v ⬝ᵥ n)) • n) ⬝ᵥ (w - (2 * (w ⬝ᵥ n)) • n) = v ⬝ᵥ w := by
  simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, hn,
    dotProduct_comm n w, dotProduct_comm v w]
  ring

/-- Crossing preserves every dot product, so |d| and nullness (with the unchanged unit
    energy, -1 + |d|² = 0) are kept. -/
theorem cross_dot (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n v w : V3)
    (hn : n ⬝ᵥ n = 1) : crossDir O n v ⬝ᵥ crossDir O n w = v ⬝ᵥ w := by
  unfold crossDir; rw [orthogonal_dot O hO, reflect_dot n v w hn]

theorem cross_null (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n d : V3)
    (hn : n ⬝ᵥ n = 1) (hd : -1 + d ⬝ᵥ d = 0) : -1 + crossDir O n d ⬝ᵥ crossDir O n d = 0 := by
  rw [cross_dot O hO n d d hn, hd]

/-- The normal part turns over: entering A inwards (d·n < 0) leaves B outwards. -/
theorem normal_flip (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n d : V3)
    (hn : n ⬝ᵥ n = 1) : crossDir O n d ⬝ᵥ (O *ᵥ n) = -(d ⬝ᵥ n) := by
  unfold crossDir
  rw [orthogonal_dot O hO]
  simp only [sub_dotProduct, smul_dotProduct, smul_eq_mul, hn]
  ring

/-- Tangential vectors map by O, so the induced metrics a² dΩ² of the two spheres match:
    O keeps tangency and their dot products. -/
theorem tangent_maps (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n v w : V3)
    (hv : v ⬝ᵥ n = 0) :
    crossDir O n v = O *ᵥ v ∧ (O *ᵥ v) ⬝ᵥ (O *ᵥ n) = 0 ∧
      (O *ᵥ v) ⬝ᵥ (O *ᵥ w) = v ⬝ᵥ w := by
  refine ⟨?_, ?_, orthogonal_dot O hO v w⟩
  · simp [crossDir, hv]
  · rw [orthogonal_dot O hO, hv]

/-- The partner's map Oᵀ at its normal O n undoes the crossing: normal and direction return. -/
theorem cross_inverse (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n d : V3)
    (hn : n ⬝ᵥ n = 1) :
    Oᵀ *ᵥ (O *ᵥ n) = n ∧ crossDir Oᵀ (O *ᵥ n) (crossDir O n d) = d := by
  have back : ∀ v : V3, Oᵀ *ᵥ (O *ᵥ v) = v := fun v => by rw [mulVec_mulVec, hO, one_mulVec]
  refine ⟨back n, ?_⟩
  rw [crossDir, normal_flip O hO n d hn, crossDir]
  simp only [mulVec_sub, mulVec_smul, back]
  module

/-- O = R diag(-1, 1, 1) with det R = 1 has det O = -1. -/
theorem map_det (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R.det = 1) :
    (R * diagonal ![-1, 1, 1]).det = -1 := by
  rw [det_mul, hR, det_diagonal, Fin.prod_univ_three]
  norm_num

/-- O = R diag(-1, 1, 1) is orthogonal when R is. -/
theorem map_orthogonal (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : Rᵀ * R = 1) :
    (R * diagonal ![-1, 1, 1])ᵀ * (R * diagonal ![-1, 1, 1]) = 1 := by
  rw [transpose_mul, diagonal_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc Rᵀ, hR,
    Matrix.one_mul, diagonal_mul_diagonal]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [diagonal]

/-! ## MN2: time along a chain of legs -/

/-- A past-directed leg of length s ≥ 0 changes t by -s; a crossing changes it by 0. The
    total change of a chain is minus its total length. -/
def elapsed (legs : List ℝ) : ℝ := -legs.sum

theorem elapsed_nonpos (legs : List ℝ) (h : ∀ s ∈ legs, 0 ≤ s) : elapsed legs ≤ 0 := by
  unfold elapsed
  have := List.sum_nonneg h
  linarith

/-- A chain with a nonzero leg moves strictly into the past. -/
theorem elapsed_neg (legs : List ℝ) (h : ∀ s ∈ legs, 0 ≤ s) (s : ℝ) (hs : s ∈ legs)
    (hpos : 0 < s) : elapsed legs < 0 := by
  unfold elapsed
  have : s ≤ legs.sum := List.single_le_sum h s hs
  linarith

/-- A future-directed causal leg has Δt ≥ its length ≥ 0 (crossings: Δt = 0). A closed causal
    chain (ΣΔt = 0) therefore has zero total length: zero-time shells alone give no closed
    causal curve that moves. -/
theorem no_closed_causal_chain (legs : List (ℝ × ℝ)) (h : ∀ p ∈ legs, 0 ≤ p.2 ∧ p.2 ≤ p.1)
    (closed : (legs.map Prod.fst).sum = 0) : ∀ p ∈ legs, p.2 = 0 := by
  have hdt : ∀ x ∈ legs.map Prod.fst, 0 ≤ x := by
    simp only [List.mem_map]
    rintro x ⟨p, hp, rfl⟩
    exact (h p hp).1.trans (h p hp).2
  intro p hp
  have hle : p.1 ≤ (legs.map Prod.fst).sum := List.single_le_sum hdt _ (List.mem_map_of_mem hp)
  have := h p hp
  linarith

end BlackHole.Network
