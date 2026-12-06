module

public import BlackHole.Network
public import BlackHole.Collar
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Lean

/- MN4: exact rational fixtures for the mouth network (verification/network.md).
   `fixtures/network-crossing.csv` holds thin-shell rays: their input columns, then the
   exact status, region, distance, exit point and exit direction. Every hit has a rational
   √(b² - c) (the ray is built from its hit point), and each gluing O = R(k; c, s) diag(-1,1,1)
   has rational entries. `fixtures/network-collar.csv` holds collar samples (a, L, j, s) and
   R, R', W, W', ω, ω'. The kernel recomputes every output column from the row's inputs,
   and the theorems below tie those rational formulas to the real model of
   `Network.lean` and `Collar.lean`. The Rust tests compare host and GPU against the files. -/
@[expose] public section

namespace BlackHole.NetworkFixture

/-! ## Rational specification -/

/-- Column `i` of a fixture row. -/
def col (row : List ℚ) (i : Nat) : ℚ := row.getD i 0

def vec (row : List ℚ) (i : Nat) : Fin 3 → ℚ := fun j => col row (i + j)

def dotQ (u v : Fin 3 → ℚ) : ℚ := u 0 * v 0 + u 1 * v 1 + u 2 * v 2

/-- R(k; c, s) diag(-1, 1, 1), as `reference::pair_map`, for a unit axis k and c² + s² = 1. -/
def gluing (k : Fin 3 → ℚ) (c s : ℚ) : Fin 3 → Fin 3 → ℚ := fun i j =>
  let cross : ℚ :=
    if i = 0 ∧ j = 1 then -k 2 else if i = 0 ∧ j = 2 then k 1
    else if i = 1 ∧ j = 0 then k 2 else if i = 1 ∧ j = 2 then -k 0
    else if i = 2 ∧ j = 0 then -k 1 else if i = 2 ∧ j = 1 then k 0 else 0
  let r := (if i = j then c else 0) + s * cross + (1 - c) * k i * k j
  if j = 0 then -r else r

def transposeQ (o : Fin 3 → Fin 3 → ℚ) : Fin 3 → Fin 3 → ℚ := fun i j => o j i

def mulVecQ (o : Fin 3 → Fin 3 → ℚ) (v : Fin 3 → ℚ) : Fin 3 → ℚ :=
  fun i => o i 0 * v 0 + o i 1 * v 1 + o i 2 * v 2

/-- O (d - 2 (d·n) n): the crossing of `Network.crossDir`. -/
def crossQ (o : Fin 3 → Fin 3 → ℚ) (n d : Fin 3 → ℚ) : Fin 3 → ℚ :=
  mulVecQ o (fun j => d j - 2 * dotQ d n * n j)

def detQ (o : Fin 3 → Fin 3 → ℚ) : ℚ :=
  o 0 0 * (o 1 1 * o 2 2 - o 1 2 * o 2 1) - o 0 1 * (o 1 0 * o 2 2 - o 1 2 * o 2 0) +
    o 0 2 * (o 1 0 * o 2 1 - o 1 1 * o 2 0)

def orthogonalQ (o : Fin 3 → Fin 3 → ℚ) : Bool :=
  ([0, 1, 2] : List (Fin 3)).all fun i => ([0, 1, 2] : List (Fin 3)).all fun j =>
    dotQ (fun k => o k i) (fun k => o k j) == if i = j then 1 else 0

def list3 (v : Fin 3 → ℚ) : List ℚ := [v 0, v 1, v 2]

/-- Inputs: end e (start region), x, d, c_A, c_B, a, axis k, cos, sin, and the witness r of
    √(b² - c). Outputs: status (0 no event, 1 crossed, 2 tangent), region, distance, point,
    direction. -/
def crossing (row : List ℚ) : List ℚ :=
  let e := col row 0
  let x := vec row 1
  let d := vec row 4
  let (c, other) := if e = 0 then (vec row 7, vec row 10) else (vec row 10, vec row 7)
  let a := col row 13
  let r := col row 19
  let m : Fin 3 → ℚ := fun j => x j - c j
  let b := dotQ d m
  let cc := dotQ m m - a * a
  let h2 := dotQ m m - b * b
  if 0 ≤ b ∨ a * a < h2 then [0, e, 0] ++ list3 x ++ list3 d
  else if h2 = a * a then [2, e, 0] ++ list3 x ++ list3 d
  else
    let lam := cc / (r - b)
    let n : Fin 3 → ℚ := fun j => (x j + lam * d j - c j) / a
    let o := gluing (vec row 14) (col row 17) (col row 18)
    let map := if e = 0 then o else transposeQ o
    [1, 1 - e, lam] ++ list3 (fun j => other j + a * mulVecQ map n j) ++ list3 (crossQ map n d)

/-- The side conditions of a crossing row: unit d and k, c² + s² = 1, O orthogonal with
    det O = -1, and r ≥ 0 with r² = b² - c whenever the ray crosses. -/
def crossingValid (row : List ℚ) : Bool :=
  let e := col row 0
  let d := vec row 4
  let c := if e = 0 then vec row 7 else vec row 10
  let a := col row 13
  let k := vec row 14
  let r := col row 19
  let o := gluing k (col row 17) (col row 18)
  let m : Fin 3 → ℚ := fun j => col row (1 + j) - c j
  let b := dotQ d m
  row.length == 29 && (e == 0 || e == 1) && dotQ d d == 1 && dotQ k k == 1 && 0 < a &&
    col row 17 * col row 17 + col row 18 * col row 18 == 1 && orthogonalQ o && detQ o == -1 &&
    (col row 20 != 1 || (0 ≤ r && r * r == b * b - (dotQ m m - a * a) && r - b != 0))

/-- R, R', W, W', ω = 2 j a² W/R³ and ω' = 2 j a² (W' - 3 W R'/R)/R³ at (a, L, j, s). -/
def radiusQ (a L s : ℚ) : ℚ := a + 3 * s^2 / (4 * L) - s^4 / (8 * L^3)
def slopeQ (L s : ℚ) : ℚ := 3 * s / (2 * L) - s^3 / (2 * L^3)
def cutoffQ (L s : ℚ) : ℚ := (1 - s^2 / L^2)^3
def cutoffSlopeQ (L s : ℚ) : ℚ := -6 * s / L^2 * (1 - s^2 / L^2)^2

def collar (row : List ℚ) : List ℚ :=
  let (a, L, j, s) := (col row 0, col row 1, col row 2, col row 3)
  let (R, R', W, W') := (radiusQ a L s, slopeQ L s, cutoffQ L s, cutoffSlopeQ L s)
  [R, R', W, W', 2 * j * a^2 * W / R^3, 2 * j * a^2 * (W' - 3 * W * R' / R) / R^3]

def collarValid (row : List ℚ) : Bool :=
  row.length == 10 && 0 < col row 0 && 0 < col row 1 && col row 3 ^ 2 ≤ col row 1 ^ 2

/-! ## The fixture files, checked by the kernel -/

meta def parseRationalRows (contents : String) (columns : Nat) : Lean.MacroM Lean.Term := do
  let rows ← contents.trimAscii.toString.splitOn "\n" |>.toArray.mapM fun row => do
    let cells := row.splitOn ","
    unless cells.length == columns do Lean.Macro.throwError "wrong number of rational columns"
    let values ← cells.toArray.mapM fun number => do
      let [n,d] := number.splitOn "/" | Lean.Macro.throwError "expected numerator/denominator"
      let some n := n.toInt? | Lean.Macro.throwError "invalid numerator"
      let some d := d.toNat? | Lean.Macro.throwError "invalid denominator"
      if d == 0 then Lean.Macro.throwError "zero denominator"
      let magnitude := n.natAbs
      if n < 0 then `((-($(Lean.quote magnitude) : ℚ) / ($(Lean.quote d) : ℚ)))
      else `((($(Lean.quote magnitude) : ℚ) / ($(Lean.quote d) : ℚ)))
    `([$[$values],*])
  `([$[$rows],*])

private meta def crossingText : String := include_str "../fixtures/network-crossing.csv"
private meta def collarText : String := include_str "../fixtures/network-collar.csv"

macro "network_crossing_fixture" : term => parseRationalRows crossingText 29
macro "network_collar_fixture" : term => parseRationalRows collarText 10

def crossingFixture : List (List ℚ) := network_crossing_fixture
def collarFixture : List (List ℚ) := network_collar_fixture

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem crossing_fixture_checked : crossingFixture.length = 10 ∧
    crossingFixture.all (fun row => crossingValid row && row.drop 20 == crossing row) := by
  decide +kernel

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem collar_fixture_checked : collarFixture.length = 10 ∧
    collarFixture.all (fun row => collarValid row && row.drop 4 == collar row) := by
  decide +kernel

/-! ## The rational formulas are the model's -/

open Network in
/-- With the witness r = √(b² - c), the rational distance c/(r - b) is the near root
    -b - √(b² - c) of `Network.sphereQuad`, i.e. the first contact of MN1. -/
theorem rational_near_root (b c r : ℚ) (hr : 0 ≤ r) (h : r * r = b * b - c) (hden : r - b ≠ 0) :
    ((c / (r - b) : ℚ) : ℝ) = -(b : ℝ) - Real.sqrt ((b : ℝ)^2 - c) := by
  have hq : b^2 - c = r^2 := by rw [sq, sq]; linarith
  have hsq : (b : ℝ)^2 - c = (r : ℝ)^2 := by exact_mod_cast hq
  have hs : Real.sqrt ((b : ℝ)^2 - c) = r := by
    rw [hsq]; exact Real.sqrt_sq (by exact_mod_cast hr)
  have hD : (0 : ℝ) ≤ (b : ℝ)^2 - c := by rw [hsq]; positivity
  have hden' : -(b : ℝ) + Real.sqrt ((b : ℝ)^2 - c) ≠ 0 := by
    rw [hs, neg_add_eq_sub]; exact_mod_cast hden
  rw [near_root_eq _ _ hD hden', hs, neg_add_eq_sub]
  push_cast
  rfl

/-- The rational crossing is `Network.crossDir` applied to the cast O, n and d. -/
theorem crossQ_correspondence (o : Fin 3 → Fin 3 → ℚ) (n d : Fin 3 → ℚ) :
    (fun i => ((crossQ o n d i : ℚ) : ℝ)) =
      Network.crossDir (fun i j => (o i j : ℝ)) (fun i => (n i : ℝ)) (fun i => (d i : ℝ)) := by
  funext i
  simp [crossQ, mulVecQ, dotQ, Network.crossDir, Matrix.mulVec, dotProduct, Fin.sum_univ_three]

theorem radiusQ_correspondence (a L s : ℚ) :
    ((radiusQ a L s : ℚ) : ℝ) = Collar.radius a L s := by
  simp [radiusQ, Collar.radius]

theorem slopeQ_correspondence (L s : ℚ) : ((slopeQ L s : ℚ) : ℝ) = Collar.slope L s := by
  simp [slopeQ, Collar.slope]

theorem cutoffQ_correspondence (L s : ℚ) : ((cutoffQ L s : ℚ) : ℝ) = Collar.cutoff L s := by
  simp [cutoffQ, Collar.cutoff]

theorem cutoffSlopeQ_correspondence (L s : ℚ) :
    ((cutoffSlopeQ L s : ℚ) : ℝ) = Collar.cutoffSlope L s := by
  simp [cutoffSlopeQ, Collar.cutoffSlope]

/-- The collar's frame-dragging rate ω(s) = 2 J W(s)/R(s)³ with J = j a². -/
noncomputable def drag (a L j s : ℝ) : ℝ := 2 * j * a^2 * Collar.cutoff L s / Collar.radius a L s ^ 3

/-- ω' of the fixture is the derivative of ω wherever R ≠ 0 (so on the collar, a > 0). -/
theorem drag_deriv (a L j s : ℝ) (hL : L ≠ 0) (hR : Collar.radius a L s ≠ 0) :
    HasDerivAt (drag a L j)
      (2 * j * a^2 * (Collar.cutoffSlope L s - 3 * Collar.cutoff L s * Collar.slope L s /
        Collar.radius a L s) / Collar.radius a L s ^ 3) s := by
  have h := ((Collar.cutoff_deriv L s hL).const_mul (2 * j * a^2)).div
    ((Collar.radius_deriv a L s).pow 3) (pow_ne_zero 3 hR)
  unfold drag
  convert h using 1
  simp only [Pi.pow_apply]
  field_simp
  all_goals ring

theorem drag_correspondence (a L j s : ℚ) :
    ((2 * j * a^2 * cutoffQ L s / radiusQ a L s ^ 3 : ℚ) : ℝ) = drag a L j s := by
  simp [drag, cutoffQ, radiusQ, Collar.cutoff, Collar.radius]

end BlackHole.NetworkFixture
