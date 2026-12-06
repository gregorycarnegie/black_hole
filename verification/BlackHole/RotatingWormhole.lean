module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.LinearAlgebra.CrossProduct
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

/- The prescribed rotating wormhole of verification/rotating-wormhole.md:
   ds² = -N² dt² + dl² + Q dθ² + S (dφ - ω dt)²,  S = Q sin²θ,  ω = 2J/R³,  R = √Q.
   Q, N and ω depend only on l. Coordinates are ordered (t, l, θ, φ); the rotation axis z is
   the third Cartesian axis here (+y in the renderer). These are exact-real statements about the
   model, not floating-point enclosures. -/
@[expose] public section
noncomputable section

namespace BlackHole.RotatingWormhole

open Matrix

/-! ## RW1: metric, inverse, determinant, time function, signature, no ergoregion -/

def metric (N Q s ω : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![-N^2 + Q*s^2*ω^2, 0, 0, -(Q*s^2*ω);
     0, 1, 0, 0;
     0, 0, Q, 0;
     -(Q*s^2*ω), 0, 0, Q*s^2]

def inverse (N Q s ω : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![-1/N^2, 0, 0, -ω/N^2;
     0, 1, 0, 0;
     0, 0, 1/Q, 0;
     -ω/N^2, 0, 0, 1/(Q*s^2) - ω^2/N^2]

theorem metric_mul_inverse (N Q s ω : ℝ) (hN : N ≠ 0) (hQ : Q ≠ 0) (hs : s ≠ 0) :
    metric N Q s ω * inverse N Q s ω = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [metric, inverse, Matrix.mul_apply, Fin.sum_univ_four] <;> field_simp <;> ring

/-- det g = -N² Q² sin²θ: nonzero off the axis, where the polar chart degenerates. -/
theorem metric_det (N Q s ω : ℝ) : (metric N Q s ω).det = -(N^2 * Q^2 * s^2) := by
  simp [metric, Matrix.det_succ_row_zero, Fin.sum_univ_succ, Fin.succAbove]
  ring

/-- g^tt = -1/N² < 0: t is a time function for every spin, ergoregion or not. -/
theorem time_function (N Q s ω : ℝ) (hN : N ≠ 0) : inverse N Q s ω 0 0 < 0 := by
  simp only [inverse, of_apply, cons_val', cons_val_zero, empty_val', cons_val_fin_one]
  have : 0 < N^2 := by positivity
  rw [neg_div]; exact neg_neg_of_pos (by positivity)

/-- The Eulerian (ZAMO) tetrad e₀ = (∂t + ω∂φ)/N, ∂l, ∂θ/R, ∂φ/(R sinθ), as matrix columns. -/
def tetrad (N R s ω : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![1/N, 0, 0, 0;
     0, 1, 0, 0;
     0, 0, 1/R, 0;
     ω/N, 0, 0, 1/(R*s)]

def minkowski : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![-1, 1, 1, 1]

/-- The tetrad is orthonormal, so g has Lorentzian signature (-,+,+,+) off the axis. -/
theorem tetrad_orthonormal (N R s ω : ℝ) (hN : N ≠ 0) (hR : R ≠ 0) (hs : s ≠ 0) :
    (tetrad N R s ω)ᵀ * metric N (R^2) s ω * tetrad N R s ω = minkowski := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [tetrad, metric, minkowski, Matrix.mul_apply, Fin.sum_univ_four] <;>
    field_simp
  all_goals first | ring1 | (left; ring1)

/-- With Q ≥ a², |j| < 1/2 and ω = 2 j a²/R³ there is no ergoregion: g_tt < 0 for N = 1. -/
theorem no_ergoregion (a j R s : ℝ) (ha : 0 < a) (hR : 0 < R) (hQ : a^2 ≤ R^2)
    (hj : |j| < 1/2) (hs : s^2 ≤ 1) :
    metric 1 (R^2) s (2*(j*a^2)/R^3) 0 0 < 0 := by
  simp only [metric, of_apply, cons_val', cons_val_zero, empty_val', cons_val_fin_one]
  have hR2 : 0 < R^2 := by positivity
  have key : R^2 * s^2 * (2*(j*a^2)/R^3)^2 = 4*j^2*s^2*(a^2/R^2)^2 := by
    field_simp; ring
  have hq : a^2/R^2 ≤ 1 := (div_le_one hR2).mpr hQ
  have hq0 : 0 ≤ a^2/R^2 := by positivity
  have hj2 : j^2 < 1/4 := by
    have := sq_abs j; nlinarith [abs_nonneg j]
  have hqq : (a^2/R^2)^2 ≤ 1 := by nlinarith
  rw [key]
  nlinarith [sq_nonneg s, sq_nonneg j, mul_nonneg (sq_nonneg j) (sq_nonneg s)]

/-- The production domain |j| ≤ 0.45 keeps 2|J| < a² ≤ Q, which the classifier needs. -/
theorem spin_domain (a j Q : ℝ) (ha : 0 < a) (hj : |j| ≤ 9/20) (hQ : a^2 ≤ Q) :
    2 * |j * a^2| < Q := by
  rw [abs_mul, abs_of_nonneg (sq_nonneg a)]
  have : 0 < a^2 := by positivity
  nlinarith

/-- Fixture: a = 4, no bumps, j = 1/5 gives ω(0) = 1/10 and equatorial g_tt = -21/25. -/
theorem fixture_a4 : 2*((1/5 : ℝ)*4^2)/4^3 = 1/10 ∧
    metric 1 (4^2) 1 (1/10) 0 0 = -21/25 := by
  refine ⟨by norm_num, ?_⟩
  simp [metric]; norm_num

/-- Spin zero is exactly the static diagonal metric of the multi-throat view. -/
theorem spin_zero (N Q s : ℝ) :
    metric N Q s 0 = Matrix.diagonal ![-N^2, 1, Q, Q*s^2] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [metric]

/-! ## RW2: Hamiltonian flow, conservation and the pole-free equations -/

/-- H = ½[p_l² + p_θ²/Q + L²/(Q sin²θ) - u²/N²], u = P + ωL; P = p_t and L = p_φ are
    constant because H has no t or φ argument. -/
def hamiltonian (Q ω N : ℝ → ℝ) (P L l θ pl pθ : ℝ) : ℝ :=
  (pl^2 + pθ^2/Q l + L^2/(Q l * Real.sin θ^2) - (P + ω l * L)^2/N l^2)/2

/-- p_l' = -∂H/∂l, with Q', ω', N' the radial derivatives at l. -/
def radialForce (Q ω N : ℝ → ℝ) (dQ dω dN P L l θ pθ : ℝ) : ℝ :=
  (pθ^2 + L^2/Real.sin θ^2) * dQ/(2*Q l^2) + (P + ω l * L)*dω*L/N l^2
    - (P + ω l * L)^2*dN/N l^3

/-- p_θ' = -∂H/∂θ. -/
def polarForce (Q : ℝ → ℝ) (L l θ : ℝ) : ℝ :=
  L^2 * Real.cos θ/(Q l * Real.sin θ^3)

/-- H is constant along every solution of Hamilton's equations, off the axis. -/
theorem hamiltonian_conserved (Q ω N : ℝ → ℝ) (dQ dω dN P L : ℝ) (l θ pl pθ : ℝ → ℝ) (x : ℝ)
    (hQ : HasDerivAt Q dQ (l x)) (hω : HasDerivAt ω dω (l x)) (hN : HasDerivAt N dN (l x))
    (hQ0 : Q (l x) ≠ 0) (hN0 : N (l x) ≠ 0) (hs : Real.sin (θ x) ≠ 0)
    (hl : HasDerivAt l (pl x) x) (hθ : HasDerivAt θ (pθ x / Q (l x)) x)
    (hpl : HasDerivAt pl (radialForce Q ω N dQ dω dN P L (l x) (θ x) (pθ x)) x)
    (hpθ : HasDerivAt pθ (polarForce Q L (l x) (θ x)) x) :
    HasDerivAt (fun y => hamiltonian Q ω N P L (l y) (θ y) (pl y) (pθ y)) 0 x := by
  have q := hQ.comp x hl
  have w := hω.comp x hl
  have n := hN.comp x hl
  have sn := (Real.hasDerivAt_sin (θ x)).comp x hθ
  have hS : Q (l x) * Real.sin (θ x)^2 ≠ 0 := mul_ne_zero hQ0 (pow_ne_zero 2 hs)
  have h := ((((hpl.pow 2).add ((hpθ.pow 2).div q hQ0)).add
    ((hasDerivAt_const x (L^2)).div (q.mul (sn.pow 2)) hS)).sub
    ((((hasDerivAt_const x P).add (w.mul_const L)).pow 2).div (n.pow 2)
      (pow_ne_zero 2 hN0))).div_const 2
  convert h using 1
  · funext y; simp [hamiltonian]
  · simp [radialForce, polarForce]
    field_simp
    ring

def zAxis : Fin 3 → ℝ := ![0, 0, 1]
def position (θ φ : ℝ) : Fin 3 → ℝ :=
  ![Real.sin θ * Real.cos φ, Real.sin θ * Real.sin φ, Real.cos θ]
def eTheta (θ φ : ℝ) : Fin 3 → ℝ :=
  ![Real.cos θ * Real.cos φ, Real.cos θ * Real.sin φ, -Real.sin θ]
def ePhi (φ : ℝ) : Fin 3 → ℝ := ![-Real.sin φ, Real.cos φ, 0]

/-- The angular-momentum vector A = n × π of a polar state, π = p_θ e_θ + (L/sinθ) e_φ. -/
def angular (θ φ pθ L : ℝ) : Fin 3 → ℝ :=
  crossProduct (position θ φ) (pθ • eTheta θ φ + (L / Real.sin θ) • ePhi φ)

theorem angular_eq (θ φ pθ L : ℝ) :
    angular θ φ pθ L = pθ • ePhi φ - (L / Real.sin θ) • eTheta θ φ := by
  have h1 := Real.sin_sq_add_cos_sq θ
  have h2 := Real.sin_sq_add_cos_sq φ
  ext i; fin_cases i
  · simp [angular, position, eTheta, ePhi, cross_apply]
    linear_combination (-pθ * Real.sin φ) * h1
  · simp [angular, position, eTheta, ePhi, cross_apply]
    linear_combination (pθ * Real.cos φ) * h1
  · simp [angular, position, eTheta, ePhi, cross_apply]
    linear_combination (L / Real.sin θ * Real.sin θ) * h2

/-- Off the axis, the polar state has |A|² = p_θ² + L²/sin²θ, A·z = L, n·A = 0 and |n| = 1. -/
theorem angular_invariants (θ φ pθ L : ℝ) (hs : Real.sin θ ≠ 0) :
    angular θ φ pθ L ⬝ᵥ angular θ φ pθ L = pθ^2 + L^2/Real.sin θ^2 ∧
    angular θ φ pθ L ⬝ᵥ zAxis = L ∧
    position θ φ ⬝ᵥ angular θ φ pθ L = 0 ∧
    position θ φ ⬝ᵥ position θ φ = 1 := by
  have h1 := Real.sin_sq_add_cos_sq θ
  have h2 := Real.sin_sq_add_cos_sq φ
  rw [angular_eq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp [position, eTheta, ePhi, zAxis, dotProduct, Fin.sum_univ_three]
  · field_simp
    linear_combination (pθ^2 * Real.sin θ^2 + L^2 * Real.cos θ^2) * h2 + L^2 * h1
  · field_simp
  · linear_combination (-(L / Real.sin θ) * Real.sin θ * Real.cos θ) * h2
  · linear_combination Real.sin θ^2 * h2 + h1

/-- The pole-free H = ½[p_l² + |A|²/Q - u²/N²], u = P + ω A·z, equals the polar H. -/
theorem pole_free_hamiltonian (Q ω N : ℝ → ℝ) (P L l θ φ pl pθ : ℝ) (hs : Real.sin θ ≠ 0) :
    (pl^2 + angular θ φ pθ L ⬝ᵥ angular θ φ pθ L/Q l
      - (P + ω l * (angular θ φ pθ L ⬝ᵥ zAxis))^2/N l^2)/2 =
      hamiltonian Q ω N P L l θ pl pθ := by
  obtain ⟨hK, hL, -, -⟩ := angular_invariants θ φ pθ L hs
  rw [hK, hL, hamiltonian]
  congr 1
  rw [add_div, div_div]
  ring

/-- B = A/Q - (ω u/N²) z, the angular velocity of the pole-free equations n' = B×n, A' = B×A. -/
def generator (Qv ωv Nv P L : ℝ) (A : Fin 3 → ℝ) : Fin 3 → ℝ :=
  (1/Qv) • A - (ωv * (P + ωv * L)/Nv^2) • zAxis

/-- Polar equivalence for n on the chart overlap: if θ' = p_θ/Q and φ' = L/S - ωu/N², then
    n(θ, φ) moves by n' = B × n. -/
theorem position_flow (Qv ωv Nv P L : ℝ) (θ φ pθ : ℝ → ℝ) (x : ℝ)
    (hQ : Qv ≠ 0) (hN : Nv ≠ 0) (hs : Real.sin (θ x) ≠ 0)
    (hθ : HasDerivAt θ (pθ x / Qv) x)
    (hφ : HasDerivAt φ (L/(Qv * Real.sin (θ x)^2) - ωv * (P + ωv * L)/Nv^2) x) (i : Fin 3) :
    HasDerivAt (fun y => position (θ y) (φ y) i)
      (crossProduct (generator Qv ωv Nv P L (angular (θ x) (φ x) (pθ x) L))
        (position (θ x) (φ x)) i) x := by
  have st := (Real.hasDerivAt_sin (θ x)).comp x hθ
  have ct := (Real.hasDerivAt_cos (θ x)).comp x hθ
  have sp := (Real.hasDerivAt_sin (φ x)).comp x hφ
  have cp := (Real.hasDerivAt_cos (φ x)).comp x hφ
  have h1 := Real.sin_sq_add_cos_sq (θ x)
  have h2 := Real.sin_sq_add_cos_sq (φ x)
  rw [angular_eq]
  fin_cases i
  · convert st.mul cp using 1
    · funext y; simp [position]
    simp [generator, position, eTheta, ePhi, zAxis, cross_apply]
    field_simp
    linear_combination (-L * Real.sin (φ x) * Nv^2) * h1
  · convert st.mul sp using 1
    · funext y; simp [position]
    simp [generator, position, eTheta, ePhi, zAxis, cross_apply]
    field_simp
    linear_combination (L * Nv^2 * Real.cos (φ x)) * h1
  · convert ct using 1
    · funext y; simp [position]
    simp [generator, position, eTheta, ePhi, zAxis, cross_apply]
    field_simp
    linear_combination (-pθ x * Real.sin (θ x)) * h2

/-- Polar equivalence for A: with the polar equations for θ, φ and p_θ, A moves by A' = B × A. -/
theorem angular_flow (Qv ωv Nv P L : ℝ) (θ φ pθ : ℝ → ℝ) (x : ℝ)
    (hQ : Qv ≠ 0) (hN : Nv ≠ 0) (hs : Real.sin (θ x) ≠ 0)
    (hθ : HasDerivAt θ (pθ x / Qv) x)
    (hφ : HasDerivAt φ (L/(Qv * Real.sin (θ x)^2) - ωv * (P + ωv * L)/Nv^2) x)
    (hp : HasDerivAt pθ (L^2 * Real.cos (θ x)/(Qv * Real.sin (θ x)^3)) x) (i : Fin 3) :
    HasDerivAt (fun y => angular (θ y) (φ y) (pθ y) L i)
      (crossProduct (generator Qv ωv Nv P L (angular (θ x) (φ x) (pθ x) L))
        (angular (θ x) (φ x) (pθ x) L) i) x := by
  have st := (Real.hasDerivAt_sin (θ x)).comp x hθ
  have ct := (Real.hasDerivAt_cos (θ x)).comp x hθ
  have sp := (Real.hasDerivAt_sin (φ x)).comp x hφ
  have cp := (Real.hasDerivAt_cos (φ x)).comp x hφ
  have hi := (hasDerivAt_const x L).div st hs
  have h1 := Real.sin_sq_add_cos_sq (θ x)
  have h2 := Real.sin_sq_add_cos_sq (φ x)
  simp only [angular_eq]
  fin_cases i
  · convert (hp.mul sp).neg.sub (hi.mul (ct.mul cp)) using 1
    · funext y; simp [ePhi, eTheta]
    simp [generator, eTheta, ePhi, zAxis, cross_apply]
    field_simp
    linear_combination (-(Real.sin (θ x) * pθ x * Real.cos (φ x) * L * Nv^2)) * h1
  · convert (hp.mul cp).sub (hi.mul (ct.mul sp)) using 1
    · funext y; simp [ePhi, eTheta]
    simp [generator, eTheta, ePhi, zAxis, cross_apply]
    field_simp
    linear_combination (-(Real.sin (θ x) * pθ x * Real.sin (φ x) * L * Nv^2)) * h1
  · convert (hi.mul st) using 1
    · funext y; simp [ePhi, eTheta]
    simp [generator, eTheta, ePhi, zAxis, cross_apply]
    field_simp
    ring1

theorem dot_rate (u v : ℝ → Fin 3 → ℝ) (u' v' : Fin 3 → ℝ) (x : ℝ)
    (hu : ∀ i, HasDerivAt (fun y => u y i) (u' i) x)
    (hv : ∀ i, HasDerivAt (fun y => v y i) (v' i) x) :
    HasDerivAt (fun y => u y ⬝ᵥ v y) (u' ⬝ᵥ v x + u x ⬝ᵥ v') x := by
  simp only [dotProduct, Fin.sum_univ_three]
  convert (((hu 0).mul (hv 0)).add ((hu 1).mul (hv 1))).add ((hu 2).mul (hv 2)) using 1
  ring

/-- Along n' = B×n, A' = B×A with B = cA + dz (B = generator has this form), |n|², n·A, |A|²
    and A·z are exact invariants. -/
theorem pole_free_invariants (n A : ℝ → Fin 3 → ℝ) (c d x : ℝ)
    (hn : ∀ i, HasDerivAt (fun y => n y i) (crossProduct (c • A x + d • zAxis) (n x) i) x)
    (hA : ∀ i, HasDerivAt (fun y => A y i) (crossProduct (c • A x + d • zAxis) (A x) i) x) :
    HasDerivAt (fun y => n y ⬝ᵥ n y) 0 x ∧ HasDerivAt (fun y => n y ⬝ᵥ A y) 0 x ∧
    HasDerivAt (fun y => A y ⬝ᵥ A y) 0 x ∧ HasDerivAt (fun y => A y ⬝ᵥ zAxis) 0 x := by
  have hz : ∀ i, HasDerivAt (fun _ : ℝ => zAxis i) ((0 : Fin 3 → ℝ) i) x :=
    fun i => hasDerivAt_const x _
  refine ⟨?_, ?_, ?_, ?_⟩
  · convert dot_rate n n _ _ x hn hn using 1
    simp [cross_apply, dotProduct, Fin.sum_univ_three, zAxis, vecHead, vecTail]; ring
  · convert dot_rate n A _ _ x hn hA using 1
    simp [cross_apply, dotProduct, Fin.sum_univ_three, zAxis, vecHead, vecTail]; ring
  · convert dot_rate A A _ _ x hA hA using 1
    simp [cross_apply, dotProduct, Fin.sum_univ_three, zAxis, vecHead, vecTail]; ring
  · convert dot_rate A (fun _ => zAxis) _ _ x hA hz using 1
    simp [cross_apply, dotProduct, Fin.sum_univ_three, zAxis, vecHead, vecTail]; ring

/-- The split used in production: B × A = d (z × A), so A turns about z at rate d (ψ' = -ωu/N²)
    while n turns about A at rate c|A| (χ' = √K/Q). -/
theorem generator_split (A : Fin 3 → ℝ) (c d : ℝ) :
    crossProduct (c • A + d • zAxis) A = d • crossProduct zAxis A := by
  simp [cross_self]

/-! ## RW3: Eulerian camera, null initialization, energies, retarded time -/

/-- k = -ε e₀ + ε (d_l e_l + d_θ e_θ + d_φ e_φ), a past-directed ray with measured energy ε. -/
def camera (N R s ω ε dl dθ dφ : ℝ) : Fin 4 → ℝ :=
  (tetrad N R s ω).mulVec ![-ε, ε*dl, ε*dθ, ε*dφ]

theorem camera_null (N R s ω ε dl dθ dφ : ℝ) (hN : N ≠ 0) (hR : R ≠ 0) (hs : s ≠ 0)
    (hd : dl^2 + dθ^2 + dφ^2 = 1) :
    camera N R s ω ε dl dθ dφ ⬝ᵥ (metric N (R^2) s ω).mulVec (camera N R s ω ε dl dθ dφ) = 0 := by
  simp [camera, tetrad, metric, mulVec, dotProduct, Fin.sum_univ_four]
  field_simp
  linear_combination (exp := 1) (ε^2 * N^2) * hd

/-- The covector p = g k: p_l = ε d_l, p_θ = ε R d_θ, L = p_φ = ε R sinθ d_φ and
    p_t = Nε - ωL, so u = p_t + ωL = Nε. The ray is past-directed (k^t = -ε/N = -u/N² = t'),
    and the Eulerian observer measures g(e₀, k) = u/N = ε. -/
theorem camera_momenta (N R s ω ε dl dθ dφ : ℝ) (hN : N ≠ 0) (hR : R ≠ 0) (hs : s ≠ 0) :
    let k := camera N R s ω ε dl dθ dφ
    let p := (metric N (R^2) s ω).mulVec k
    p 1 = ε*dl ∧ p 2 = ε*R*dθ ∧ p 3 = ε*R*s*dφ ∧ p 0 = N*ε - ω*p 3 ∧
    k 0 = -(p 0 + ω*p 3)/N^2 ∧ (tetrad N R s ω)ᵀ.mulVec p 0 = (p 0 + ω*p 3)/N := by
  simp [camera, tetrad, metric, mulVec, dotProduct, Fin.sum_univ_four]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> field_simp <;> ring

/-- The sign of p_t is not the time orientation: in an ergoregion (g_tt > 0) a past-directed
    camera ray can have p_t < 0 while u = p_t + ωL = Nε > 0. -/
theorem pt_sign_is_not_orientation :
    metric 1 1 1 2 0 0 > 0 ∧ (metric 1 1 1 2).mulVec (camera 1 1 1 2 1 0 0 1) 0 < 0 ∧
    (metric 1 1 1 2).mulVec (camera 1 1 1 2 1 0 0 1) 0 +
      2 * (metric 1 1 1 2).mulVec (camera 1 1 1 2 1 0 0 1) 3 > 0 := by
  simp [camera, tetrad, metric, mulVec, dotProduct, Fin.sum_univ_four]
  norm_num

/-- With N = 1, t' = -u = -(P + ωL), so τ = t + Pλ has τ' = -ωL: the production time variable. -/
theorem retarded_time (t : ℝ → ℝ) (P ωL x : ℝ) (ht : HasDerivAt t (-(P + ωL)) x) :
    HasDerivAt (fun y => t y + P * y) (-ωL) x := by
  convert ht.add ((hasDerivAt_id x).const_mul P) using 1
  · rfl
  · ring

/-! ## RW4: radial allowed function, barriers and circular orbits (N = 1, R = √Q)

These hold for any positive radius function R, so for every bump profile. They do not by
themselves classify all trapped sets: the classifier's completeness rests on the host-validated
extrema of Q (verification/rotating-wormhole.md). The static trapping proofs in `MultiThroat`
stay scoped to j = 0. -/

/-- ω = 2J/R³. -/
def spinRate (J R : ℝ) : ℝ := 2*J/R^3
/-- F = u² - K/Q, u = P + ωL: on a null ray p_l² = F. -/
def allowed (J K L P R : ℝ) : ℝ := (P + spinRate J R * L)^2 - K/R^2
/-- V = √K/R - ωL, the barrier height compared with P. -/
def potential (J K L R : ℝ) : ℝ := Real.sqrt K / R - spinRate J R * L

/-- On a null ray p_l² = F, so p_l = 0 (a turning point) exactly where F = 0. -/
theorem null_radial (J K L P R pl : ℝ) (hH : pl^2 + K/R^2 - (P + spinRate J R * L)^2 = 0) :
    pl^2 = allowed J K L P R ∧ (pl = 0 ↔ allowed J K L P R = 0) := by
  have h : pl^2 = allowed J K L P R := by unfold allowed; linarith
  exact ⟨h, by rw [← h]; constructor <;> intro h' <;> [simp [h']; exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h']⟩

theorem allowed_factor (J K L P R : ℝ) (hK : 0 ≤ K) (hR : R ≠ 0) :
    allowed J K L P R =
      (P - potential J K L R) * (P - potential J K L R + 2*(Real.sqrt K/R)) := by
  obtain ⟨k, hk, rfl⟩ : ∃ k, 0 ≤ k ∧ K = k^2 := ⟨√K, Real.sqrt_nonneg _, (Real.sq_sqrt hK).symm⟩
  unfold allowed potential
  rw [Real.sqrt_sq hk]
  field_simp
  ring

/-- With u > 0 the ray is allowed exactly where V ≤ P. -/
theorem allowed_iff (J K L P R : ℝ) (hK : 0 ≤ K) (hR : 0 < R) (hu : 0 < P + spinRate J R * L) :
    0 ≤ allowed J K L P R ↔ potential J K L R ≤ P := by
  rw [allowed_factor J K L P R hK hR.ne']
  have hpos : 0 < P - potential J K L R + 2*(Real.sqrt K/R) := by
    unfold potential
    have : 0 ≤ Real.sqrt K / R := by positivity
    linarith
  constructor
  · intro h; by_contra h'; push Not at h'
    linarith [mul_neg_of_neg_of_pos (by linarith : P - potential J K L R < 0) hpos]
  · intro h; exact mul_nonneg (by linarith) hpos.le

/-- u never vanishes where the ray is allowed and K > 0, so u keeps the camera's sign u = ε > 0. -/
theorem allowed_u_ne_zero (J K L P R : ℝ) (hK : 0 < K) (hR : R ≠ 0)
    (hF : 0 ≤ allowed J K L P R) : P + spinRate J R * L ≠ 0 := by
  intro hu
  unfold allowed at hF
  rw [hu] at hF
  have : 0 < K / R^2 := by positivity
  linarith [sq_nonneg (0:ℝ)]

/-- With L² ≤ K (L = A·z) and 2|J| < Q = R², the barrier is nonnegative. -/
theorem potential_nonneg (J K L R : ℝ) (hR : 0 < R) (hL : L^2 ≤ K) (hJ : 2*|J| < R^2) :
    0 ≤ potential J K L R := by
  have hK : 0 ≤ K := le_trans (sq_nonneg L) hL
  have hLs : |L| ≤ Real.sqrt K := by
    rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt hL
  have hw : |spinRate J R * L| ≤ 2*|J|/R^3 * Real.sqrt K := by
    rw [abs_mul, spinRate, abs_div, abs_mul, abs_of_pos (by positivity : (0:ℝ) < R^3)]
    simp only [abs_two]
    exact mul_le_mul_of_nonneg_left hLs (by positivity)
  have h1 : 2*|J|/R^3 ≤ 1/R := by
    rw [div_le_div_iff₀ (by positivity) hR]
    have : R^3 = R^2 * R := by ring
    rw [this]; nlinarith [mul_lt_mul_of_pos_right hJ hR]
  have hb : 2*|J|/R^3 * Real.sqrt K ≤ Real.sqrt K / R := by
    calc 2*|J|/R^3 * Real.sqrt K ≤ 1/R * Real.sqrt K :=
          mul_le_mul_of_nonneg_right h1 (Real.sqrt_nonneg K)
      _ = Real.sqrt K / R := by ring
  unfold potential
  linarith [le_abs_self (spinRate J R * L)]

/-- ω' = -3ωR'/R, i.e. -(3/2) ω Q'/Q with Q' = 2RR'. -/
theorem spinRate_deriv (J : ℝ) (R : ℝ → ℝ) (dR l : ℝ) (hR : HasDerivAt R dR l) (h0 : R l ≠ 0) :
    HasDerivAt (fun x => spinRate J (R x)) (-3 * spinRate J (R l) * dR / R l) l := by
  convert (hasDerivAt_const l (2*J)).div (hR.pow 3) (pow_ne_zero 3 h0) using 1
  · rfl
  · simp [spinRate]
    field_simp

/-- V' = -(R'/R²)(√K - 6JL/R²). -/
theorem potential_deriv (J K L : ℝ) (R : ℝ → ℝ) (dR l : ℝ) (hR : HasDerivAt R dR l)
    (h0 : R l ≠ 0) :
    HasDerivAt (fun x => potential J K L (R x))
      (-(dR / R l^2) * (Real.sqrt K - 6*J*L/R l^2)) l := by
  convert ((hasDerivAt_const l (Real.sqrt K)).div hR h0).sub
    ((spinRate_deriv J R dR l hR h0).mul_const L) using 1
  · rfl
  · simp [spinRate]
    field_simp
    ring

/-- Off the throats and anti-throats (R' ≠ 0), V is stationary only where Q = 6JL/√K. -/
theorem potential_critical (J K L R dR : ℝ) (hK : 0 < K) (hR : R ≠ 0) :
    -(dR / R^2) * (Real.sqrt K - 6*J*L/R^2) = 0 ↔ dR = 0 ∨ R^2 = 6*J*L/Real.sqrt K := by
  have hs : 0 < Real.sqrt K := Real.sqrt_pos.mpr hK
  have hR2 : R^2 ≠ 0 := pow_ne_zero 2 hR
  constructor
  · intro h
    rcases mul_eq_zero.mp h with h | h
    · left; field_simp at h; linarith
    · right; field_simp; field_simp at h; linarith
  · rintro (h | h)
    · simp [h]
    · have hJL : 6*J*L = R^2 * Real.sqrt K := by field_simp at h; linarith
      rw [hJL]; field_simp; ring

/-- Such a crossing needs J L > 0, and its barrier height is (2/3)√K/R. -/
theorem crossing (J K L R : ℝ) (hK : 0 < K) (hR : 0 < R) (h : R^2 = 6*J*L/Real.sqrt K) :
    0 < J * L ∧ potential J K L R = 2/3 * (Real.sqrt K / R) := by
  have hs : 0 < Real.sqrt K := Real.sqrt_pos.mpr hK
  have hJL : 6*J*L = R^2 * Real.sqrt K := by field_simp at h; linarith
  refine ⟨by nlinarith [mul_pos (pow_pos hR 2) hs], ?_⟩
  unfold potential spinRate
  field_simp
  linear_combination (-1:ℝ) * hJL

/-- F' = 2uω'L + 2KR'/R³, and at P = V it equals -2(√K/R)V'. -/
theorem allowed_deriv (J K L P : ℝ) (R : ℝ → ℝ) (dR l : ℝ) (hK : 0 ≤ K) (hR : HasDerivAt R dR l)
    (h0 : R l ≠ 0) (hP : P = potential J K L (R l)) :
    HasDerivAt (fun x => allowed J K L P (R x))
      (-2 * (Real.sqrt K / R l) * (-(dR / R l^2) * (Real.sqrt K - 6*J*L/R l^2))) l := by
  obtain ⟨k, hk, rfl⟩ : ∃ k, 0 ≤ k ∧ K = k^2 := ⟨√K, Real.sqrt_nonneg _, (Real.sq_sqrt hK).symm⟩
  convert (((hasDerivAt_const l P).add ((spinRate_deriv J R dR l hR h0).mul_const L)).pow 2).sub
    ((hasDerivAt_const l (k^2)).div (hR.pow 2) (pow_ne_zero 2 h0)) using 1
  · rfl
  · rw [hP]
    simp only [potential, spinRate, Real.sqrt_sq hk, Pi.pow_apply, Pi.add_apply]
    field_simp
    have hX : R l ^ 3 * (R l)⁻¹ ^ 3 = 1 := by field_simp
    linear_combination (12 * k * dR * J * L) * hX

/-- A circular orbit (F = F' = 0, K > 0, u > 0) is exactly an extremum of V at height P. -/
theorem circular_iff (J K L P R dR : ℝ) (hK : 0 < K) (hR : 0 < R)
    (hu : 0 < P + spinRate J R * L) :
    (allowed J K L P R = 0 ∧ -2 * (Real.sqrt K / R) * (-(dR / R^2) * (Real.sqrt K - 6*J*L/R^2)) = 0)
      ↔ (P = potential J K L R ∧ -(dR / R^2) * (Real.sqrt K - 6*J*L/R^2) = 0) := by
  have hs : 0 < Real.sqrt K / R := by positivity
  have hF : allowed J K L P R = 0 ↔ P = potential J K L R := by
    rw [allowed_factor J K L P R hK.le hR.ne']
    have hpos : 0 < P - potential J K L R + 2*(Real.sqrt K/R) := by
      unfold potential; linarith
    constructor
    · intro h
      rcases mul_eq_zero.mp h with h | h
      · linarith
      · linarith
    · intro h; rw [h]; ring
  rw [hF]
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨h1, by
      rcases mul_eq_zero.mp h2 with h | h
      · nlinarith
      · exact h⟩
  · rintro ⟨h1, h2⟩; exact ⟨h1, by rw [h2]; ring⟩

end BlackHole.RotatingWormhole
