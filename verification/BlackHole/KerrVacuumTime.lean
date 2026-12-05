module

public import BlackHole.KerrJetBridge

@[expose] public section
noncomputable section

namespace BlackHole.KerrVacuumJet

/- ricci 0 0 = (|l|^2-1)*timeResidual/S^6 as rational functions, with no use of
   S = r^2+c^2. curvature_certificates.py prints the residual; ring checks it. -/
def timeResidual (S r c m : ℝ) (l v : Cartesian.Space) : ℝ :=
  let N : ℝ := l 0^2+l 1^2+l 2^2;
  let W : ℝ := l 0*v 0+l 1*v 1+l 2*v 2;
  let V : ℝ := v 0^2+v 1^2+v 2^2;
  -m*(8*N^3*S*V*c^2*m^2*r^3 + 4*N^3*c^4*m^3*r^2 - 16*N^3*c^2*m^3*r^4 + 12*N^3*m^3*r^6 - 4*N^2*S^2*V*c^2*m*r^2 + 2*N^2*S*V*c^4*m^2*r - 12*N^2*S*V*c^2*m^2*r^3 + 2*N^2*S*V*m^2*r^5 - 8*N^2*S*W^2*c^2*m^2*r^3 - 4*N^2*S*c^4*m^2*r + 16*N^2*S*c^2*m^2*r^3 - 12*N^2*S*m^2*r^5 - 4*N^2*c^4*m^3*r^2 + 16*N^2*c^2*m^3*r^4 - 12*N^2*m^3*r^6 + 9*N*S^3*V*c^2*r - 3*N*S^3*V*r^3 - N*S^2*V*c^4*m + 2*N*S^2*V*c^2*m*r^2 - N*S^2*V*m*r^4 + 4*N*S^2*W^2*c^2*m*r^2 - N*S^2*c^4*m + 22*N*S^2*c^2*m*r^2 - 9*N*S^2*m*r^4 - 2*N*S*V*c^4*m^2*r + 4*N*S*V*c^2*m^2*r^3 - 2*N*S*V*m^2*r^5 - 2*N*S*W^2*c^4*m^2*r + 12*N*S*W^2*c^2*m^2*r^3 - 2*N*S*W^2*m^2*r^5 - 2*N*S*c^4*m^2*r + 2*N*S*m^2*r^5 - 9*S^3*W^2*c^2*r + 3*S^3*W^2*r^3 - 9*S^3*c^2*r + 3*S^3*r^3 + S^2*W^2*c^4*m - 2*S^2*W^2*c^2*m*r^2 + S^2*W^2*m*r^4 + 2*S*W^2*c^4*m^2*r - 4*S*W^2*c^2*m^2*r^3 + 2*S*W^2*m^2*r^5)

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 100000 in
theorem ricci_time_time_zero (S r c m : ℝ) (l v : Cartesian.Space)
    (hunit : l 0^2+l 1^2+l 2^2 = 1) (hS : S ≠ 0) :
    Curvature.ricci (inv S r m l) (dg S r c m l v) (ddg S r c m l v) 0 0 = 0 := by
  have hid : Curvature.ricci (inv S r m l) (dg S r c m l v) (ddg S r c m l v) 0 0 =
      (l 0^2+l 1^2+l 2^2-1)*timeResidual S r c m l v/S^6 := by
    dsimp only [timeResidual]
    simp only [Curvature.ricci, Curvature.christoffelD, inverseD_closed S r c m l v hunit]
    simp only [Curvature.christoffel, Fin.sum_univ_succ]
    simp only [di, KerrField.rankDerivative, inv, dg, ddg, Matrix.of_apply,
      Matrix.vecMulVec_apply, Matrix.neg_apply, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul]
    simp [KerrField.signature, Cartesian.eta, hh4, h4, dell4, ddell4, ell4, raised]
    simp [H, HD, HDD, ellD, radiusD, cosineD, twist, rDD, cDD,
      cross_apply, Cartesian.basis]
    field_simp
    ring
  rw [hid, hunit, sub_self, zero_mul, zero_div]

end BlackHole.KerrVacuumJet

namespace BlackHole.KerrField

/-- All spins and positions with positive exact Kerr radius, not an axial
    sample. The other fifteen Ricci components are separate obligations. -/
theorem ricci_time_time_zero (mass : ℝ) (a x : Cartesian.Space) (hr : 0 < Cartesian.radius a x) :
    ricci mass a x 0 0 = 0 := by
  have hu := spatialEll_unit a x hr
  simp [dotProduct, Fin.sum_univ_succ] at hu
  have hunit : Cartesian.spatialEll a x 0^2+Cartesian.spatialEll a x 1^2+
      Cartesian.spatialEll a x 2^2 = 1 := by nlinarith
  rw [ricci_eq_optical_jet mass a x hr 0 0]
  exact KerrVacuumJet.ricci_time_time_zero _ _ _ _ _ _ hunit
    (ne_of_gt (Cartesian.sigma_positive a x hr))

end BlackHole.KerrField
