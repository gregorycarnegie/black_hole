module

public import BlackHole.Network
public import BlackHole.Collar
public import BlackHole.Curvature
public import BlackHole.Transport
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- MN5 of the advanced wormhole plan: radiative transfer and polarization through the mouth
   network of verification/network.md, as exact-real statements about the model.

   * At a mouth the tangent map keeps t and sends the spatial part through
     `Network.crossDir`. It is a Lorentz map: it keeps every Minkowski pairing, so nullness,
     the transversality g(k, f) = 0 and the screen norm g(f, f) of a polarization f, and
     fixes the static observer ∂t, so the photon frequency ν = -g(k, ∂t), the gauge
     g(f, ∂t) = 0 and the invariant I_ν/ν³ carry over and intensity is not reset.
   * Along a leg, exact Levi-Civita parallel transport of any chart metric keeps every
     pairing of transported vectors (`Transport` supplies the ODE argument). These are
     statements about the exact flow; the renderer carries no polarization (plan item 276).
   * Continuity is not a flow equation: a stream through a join needs flux balance, the
     normal flux leaving one mouth entering its partner (`flux_balance`), not just equal
     values on both sides.
   * The collar's null energy condition: R_ab k^a k^b = -2R''/R for a radial null k,
     derived here from `Curvature.ricci` of the collar metric, which `Collar.lean` quoted. -/
@[expose] public section
noncomputable section

namespace BlackHole.NetworkTransfer

open Matrix BlackHole.Network

/-! ## The tangent map at a mouth -/

/-- A tangent vector of a flat region, ∂t component and spatial part. -/
abbrev T4 := ℝ × V3

/-- The flat metric -dt² + dX² on tangent vectors. -/
def mink (u v : T4) : ℝ := -(u.1 * v.1) + u.2 ⬝ᵥ v.2

/-- The tangent map of the gluing at a mouth with outward unit normal n and pair map O. -/
def mouthMap (O : Matrix (Fin 3) (Fin 3) ℝ) (n : V3) (u : T4) : T4 := (u.1, crossDir O n u.2)

/-- The static observer ∂t of every region. -/
def static : T4 := (1, 0)

theorem mouthMap_lorentz (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n : V3)
    (hn : n ⬝ᵥ n = 1) (u v : T4) : mink (mouthMap O n u) (mouthMap O n v) = mink u v := by
  simp only [mink, mouthMap, cross_dot O hO n u.2 v.2 hn]

theorem mouthMap_static (O : Matrix (Fin 3) (Fin 3) ℝ) (n : V3) :
    mouthMap O n static = static := by
  simp [mouthMap, static, crossDir]

/-- The frequency measured by static observers, ν = -g(k, ∂t), is the same on both sides. -/
theorem frequency_continuous (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n : V3)
    (hn : n ⬝ᵥ n = 1) (k : T4) : -mink (mouthMap O n k) static = -mink k static := by
  rw [← mouthMap_static O n, mouthMap_lorentz O hO n hn, mouthMap_static]

/-- A polarization f of a null k, transverse (g(k, f) = 0), unit (g(f, f) = 1) and in the
    static gauge (g(f, ∂t) = 0), stays so through the mouth, and k stays null. -/
theorem polarization_crosses (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n : V3)
    (hn : n ⬝ᵥ n = 1) (k f : T4) (hk : mink k k = 0) (hkf : mink k f = 0)
    (hf : mink f f = 1) (hgauge : mink f static = 0) :
    let k' := mouthMap O n k
    let f' := mouthMap O n f
    mink k' k' = 0 ∧ mink k' f' = 0 ∧ mink f' f' = 1 ∧ mink f' static = 0 := by
  have h := mouthMap_lorentz O hO n hn
  refine ⟨by rw [h, hk], by rw [h, hkf], by rw [h, hf], ?_⟩
  rw [← mouthMap_static O n, h, hgauge]

/-- With I_ν/ν³ conserved and ν unchanged at the mouth, the specific intensity is unchanged:
    the transfer has nothing to reset at a transition. -/
theorem intensity_continuous (I I' ν ν' : ℝ) (hν : ν ≠ 0) (hsame : ν' = ν)
    (hinv : I' / ν' ^ 3 = I / ν ^ 3) : I' = I := by
  subst hsame
  have : ν' ^ 3 ≠ 0 := pow_ne_zero 3 hν
  field_simp at hinv
  exact hinv

/-- Flux balance at a join: a current J's flux out through mouth A (J·n_A) is the flux into
    the partner across its outward normal O n_A (-(J'·O n_A)). Equal values on both sides
    alone would not say this; it is what a stream through a join needs. -/
theorem flux_balance (O : Matrix (Fin 3) (Fin 3) ℝ) (hO : Oᵀ * O = 1) (n J : V3)
    (hn : n ⬝ᵥ n = 1) : -(crossDir O n J ⬝ᵥ (O *ᵥ n)) = J ⬝ᵥ n := by
  rw [normal_flip O hO n J hn, neg_neg]

/-! ## Exact parallel transport along a leg -/

open BlackHole.Transport in
/-- Levi-Civita parallel transport along a path x(t) of any chart: with g(t) the metric at
    x(t), inv(t) its inverse, dg(t) b i j = ∂_b g_ij at x(t) and x' the path's tangent,
    vectors solving u' = -Γ(x', u) keep every pairing. With u = k (a geodesic transports its
    tangent) and v = f this is transversality and the screen norm. -/
theorem levi_civita_pairing_constant {n : Type*} [Fintype n] [DecidableEq n]
    (g inv : ℝ → Matrix n n ℝ) (hinv : ∀ t, g t * inv t = 1)
    (hsym : ∀ t i j, g t i j = g t j i)
    (dg : ℝ → n → n → n → ℝ) (hdsym : ∀ t d i j, dg t d i j = dg t d j i)
    (x' : ℝ → n → ℝ)
    (hg : ∀ t i j, HasDerivAt (fun s => g s i j) (∑ b, dg t b i j * x' t b) t)
    (u v : ℝ → n → ℝ)
    (hu : ∀ t i, HasDerivAt (fun s => u s i)
      (-(∑ k, contractedConnection (inv t) (dg t) (x' t) i k * u t k)) t)
    (hv : ∀ t i, HasDerivAt (fun s => v s i)
      (-(∑ k, contractedConnection (inv t) (dg t) (x' t) i k * v t k)) t)
    (a b : ℝ) : pairing (g a) (u a) (v a) = pairing (g b) (u b) (v b) := by
  refine transported_pairing_constant g
    (fun t => Matrix.of (contractedConnection (inv t) (dg t) (x' t))) u v ?_ hu hv a b
  intro t i j
  simp only [Matrix.of_apply]
  rw [contracted_metric_compatible (g t) (inv t) (hinv t) (hsym t) (dg t) (hdsym t)]
  exact hg t i j

/-! ## The collar's null energy condition, from its curvature -/

/-- The collar metric -dt² + ds² + R²(dθ² + sin²θ dφ²) at a point, coordinates (t, s, θ, φ),
    with R = R(s) and sn = sin θ. -/
def collarMetric (R sn : ℝ) : Matrix (Fin 4) (Fin 4) ℝ := diagonal ![-1, 1, R^2, R^2 * sn^2]

def collarInverse (R sn : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  diagonal ![-1, 1, 1 / R^2, 1 / (R^2 * sn^2)]

/-- ∂_e g with R' = R1 and cs = cos θ. -/
def collarD (R R1 sn cs : ℝ) : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ :=
  ![0, diagonal ![0, 0, 2 * R * R1, 2 * R * R1 * sn^2], diagonal ![0, 0, 0, 2 * R^2 * sn * cs], 0]

/-- ∂_e ∂_f g with R'' = R2. -/
def collarDD (R R1 R2 sn cs : ℝ) : Fin 4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ :=
  ![![0, 0, 0, 0],
    ![0, diagonal ![0, 0, 2 * (R1^2 + R * R2), 2 * (R1^2 + R * R2) * sn^2],
      diagonal ![0, 0, 0, 4 * R * R1 * sn * cs], 0],
    ![0, diagonal ![0, 0, 0, 4 * R * R1 * sn * cs],
      diagonal ![0, 0, 0, 2 * R^2 * (cs^2 - sn^2)], 0],
    ![0, 0, 0, 0]]

theorem collar_inverse (R sn : ℝ) (hR : R ≠ 0) (hsn : sn ≠ 0) :
    collarMetric R sn * collarInverse R sn = 1 := by
  rw [collarMetric, collarInverse, diagonal_mul_diagonal, ← diagonal_one]
  congr 1
  funext i
  fin_cases i <;> simp <;> field_simp

section Derivatives

/- Each entry is a constant or one of the listed products, up to `ring`; the closer tries
   them all on every entry, so some `try`s do nothing on some entries. -/
set_option linter.unusedTactic false

/-- `collarD` is the derivative of the metric along s (e = 1) for any differentiable R. -/
theorem collarD_s (R R' : ℝ → ℝ) (hR : ∀ x, HasDerivAt R (R' x) x) (s θ : ℝ) (i j : Fin 4) :
    HasDerivAt (fun x => collarMetric (R x) (Real.sin θ) i j)
      (collarD (R s) (R' s) (Real.sin θ) (Real.cos θ) 1 i j) s := by
  have h := (hR s).mul (hR s)
  fin_cases i <;> fin_cases j <;> simp [collarMetric, collarD] <;> first
    | exact hasDerivAt_const _ _
    | (convert h using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)
    | (convert h.mul_const (Real.sin θ ^ 2) using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)

/-- and along θ (e = 2). -/
theorem collarD_θ (R R' : ℝ → ℝ) (s θ : ℝ) (i j : Fin 4) :
    HasDerivAt (fun y => collarMetric (R s) (Real.sin y) i j)
      (collarD (R s) (R' s) (Real.sin θ) (Real.cos θ) 2 i j) θ := by
  have h := ((Real.hasDerivAt_sin θ).mul (Real.hasDerivAt_sin θ)).const_mul (R s ^ 2)
  fin_cases i <;> fin_cases j <;> simp [collarMetric, collarD] <;> first
    | exact hasDerivAt_const _ _
    | (convert h using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)

/-- `collarDD` differentiates `collarD` along s, given R'' = (R')', -/
theorem collarDD_s (R R' R'' : ℝ → ℝ) (hR : ∀ x, HasDerivAt R (R' x) x)
    (hR' : ∀ x, HasDerivAt R' (R'' x) x) (s θ : ℝ) (e i j : Fin 4) :
    HasDerivAt (fun x => collarD (R x) (R' x) (Real.sin θ) (Real.cos θ) e i j)
      (collarDD (R s) (R' s) (R'' s) (Real.sin θ) (Real.cos θ) 1 e i j) s := by
  have h1 := (hR s).mul (hR' s)
  have h2 := (hR s).mul (hR s)
  fin_cases e <;> fin_cases i <;> fin_cases j <;> simp [collarD, collarDD] <;> first
    | exact hasDerivAt_const _ _
    | (convert h1.const_mul 2 using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)
    | (convert h1.mul_const (2 * Real.sin θ ^ 2) using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)
    | (convert h2.mul_const (2 * Real.sin θ * Real.cos θ) using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)

/-- and along θ. -/
theorem collarDD_θ (R R' R'' : ℝ → ℝ) (s θ : ℝ) (e i j : Fin 4) :
    HasDerivAt (fun y => collarD (R s) (R' s) (Real.sin y) (Real.cos y) e i j)
      (collarDD (R s) (R' s) (R'' s) (Real.sin θ) (Real.cos θ) 2 e i j) θ := by
  have h1 := ((Real.hasDerivAt_sin θ).mul (Real.hasDerivAt_sin θ)).const_mul (2 * R s * R' s)
  have h2 := ((Real.hasDerivAt_sin θ).mul (Real.hasDerivAt_cos θ)).const_mul (2 * R s ^ 2)
  fin_cases e <;> fin_cases i <;> fin_cases j <;> simp [collarD, collarDD] <;> first
    | exact hasDerivAt_const _ _
    | (convert h1 using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)
    | (convert h2 using 1 <;> (try funext _) <;> (try simp only [Pi.mul_apply]) <;> ring1)

end Derivatives

/-- R_ab k^a k^b for k = ∂t + ∂s. k is null, so G_ab k^a k^b, the null energy condition's
    quantity, equals it: the g_ab term of G drops out. -/
def radialRicci (inv : Matrix (Fin 4) (Fin 4) ℝ) (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
    (ddg : Fin 4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) : ℝ :=
  Curvature.ricci inv dg ddg 0 0 + Curvature.ricci inv dg ddg 0 1 +
    Curvature.ricci inv dg ddg 1 0 + Curvature.ricci inv dg ddg 1 1

theorem radial_null (R sn : ℝ) :
    ∑ i, ∑ j, collarMetric R sn i j * ![1, 1, 0, 0] i * ![1, 1, 0, 0] j = 0 := by
  simp [collarMetric, Fin.sum_univ_four, diagonal_apply]

/-- For the collar it is -2R''/R. -/
theorem collar_radial_ricci (R R1 R2 sn cs : ℝ) (hR : R ≠ 0) (hsn : sn ≠ 0) :
    radialRicci (collarInverse R sn) (collarD R R1 sn cs) (collarDD R R1 R2 sn cs) =
      Collar.radialNullEnergy R R2 := by
  simp [radialRicci, Curvature.ricci, Curvature.christoffelD, Curvature.christoffel, Curvature.inverseD,
    Fin.sum_univ_four, collarInverse, collarD, collarDD, diagonal_apply, Collar.radialNullEnergy]
  field_simp
  ring

/-- So the null energy condition fails inside every collar of throat a > 0, now from the
    collar's own curvature rather than a quoted formula. -/
theorem collar_violates_nec (a L s θ : ℝ) (ha : 0 < a) (hL : 0 < L) (hs : s^2 < L^2)
    (hθ : Real.sin θ ≠ 0) :
    radialRicci (collarInverse (Collar.radius a L s) (Real.sin θ))
      (collarD (Collar.radius a L s) (Collar.slope L s) (Real.sin θ) (Real.cos θ))
      (collarDD (Collar.radius a L s) (Collar.slope L s) (Collar.curvature L s)
        (Real.sin θ) (Real.cos θ)) < 0 := by
  have hR := Collar.radius_pos a L s ha hL hs.le
  rw [collar_radial_ricci _ _ _ _ _ hR.ne' hθ]
  exact Collar.null_energy_violated a L s ha hL hs

end BlackHole.NetworkTransfer
