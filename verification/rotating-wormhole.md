# Ray-traced rotating wormhole (prescribed)

The rotating view (`W`, after the multi-throat view) traces light through a stationary, axisymmetric wormhole. It adds frame dragging to the multi-throat geometry, has the same two-ended topology, and has no horizon. The metric is prescribed and Teo-inspired. It is not a solution for any stated matter model, its stability is not claimed, and j is not a Kerr spin. The static kernels and solvers are unchanged.

## Metric

```
ds² = -dt² + dl² + Q(l) [dθ² + sin²θ (dφ - ω(l) dt)²]
Q(l) = l² + a² + Σ_j C_j σ_j² / (σ_j² + (l - d_j)²)     (as in multi-throat.md)
ω(l) = 2 J / Q^(3/2),   J = j a²   (a length squared),   N = 1
```

- The rotation axis z is +y, the skies' poles.
- The inverse metric has g^tt = -1, so t is a global time function.
- Equatorial g_tt = -1 + Qω² ≤ -1 + 4j². The domain |j| ≤ `MAX_SPIN` = 0.45 therefore has no ergoregion. It also keeps 2|J| < a² ≤ Q, which the classifier needs.
- Fixture: a = 4 with no bumps and j = 0.2 gives ω(0) = 0.1 and g_tt = -0.84.

## Rays

Rays are past-directed, and the Eulerian (zero angular momentum) camera measures their energy as 1. The constants of motion are:

- P = p_t,
- L = A·z,
- K = |A|², where A is the angular-momentum vector on the unit sphere.

With u = P + ωL and H = (p² + K/Q - u²)/2, the pole-free equations (n' = B×n, A' = B×A, B = A/Q - ωu z) split exactly. Since A' = -ωu z×A, n first turns about A₀ by χ and then n and A together turn about z by ψ:

```
l' = p,  p' = K Q'/(2Q²) + u ω' L,  χ' = √K/Q,  ψ' = -ω u,  τ' = -ω L   (τ = t + P λ)
```

No 1/sin θ appears, so rays from and along the poles are regular. The binary32 solver (`src/wormhole/rotating/shared.rs`, included verbatim in the CUDA kernels) integrates these five scalars with the multi-throat RK4 step. It forms t = τ - Pλ once, at the end.

## Exact classification

V(l) = √K/R - ωL is the effective potential, and a ray is allowed where V ≤ P. Its derivative is

```
V' = -(R'/R²) (√K - 6 J L / Q)
```

With Q > 2|J|, V > 0 and u > 0 along the ray. The maxima of V are then:

- the throats with Q ≥ Q_x,
- the anti-throats with Q ≤ Q_x,
- when J L > 0, one point in each monotone piece of Q where Q = Q_x = 6JL/√K. Its height is exactly (2/3)√(K/Q_x).

Only the order of these maxima along l matters, never their positions. So the classifier walks the host-validated extrema and compares each barrier with P, using the multi-throat `CRITICAL_BAND`. At J = 0 it is exactly the static `classify`.

J L > 0 is the retrograde case for the physical (future-directed) photon. For an equatorial retrograde ray from far away, the critical impact moves from b = a to b = 1.5√(6J): 9.86 at a = 4 and j = 0.45.

Escaping rays are integrated only to give their sky direction. An end that contradicts the prediction is `UNRESOLVED_NUMERICAL`. Trapped and critical rays are not integrated. The view is vacuum only. Dust and polarization are not modelled, and their controls do nothing here.

## Checks

The f64 references are in `src/wormhole/rotating/reference.rs` and share no code with the binary32 solver:

- a full (n, A, l, p, t) Dormand–Prince solver that never renormalizes,
- the polar-chart equations,
- a first-integral quadrature. Its turning points are found by bisection between the extrema and Q = Q_x crossings, and it uses a cancellation-free F = (l - l_t) S(l) at each turning point.

| Check | Result (RTX 4090, driver 621.01) |
|---|---|
| A1 metric·inverse, det, Eulerian tetrad | ≤ 1e-11 scaled |
| A2 ω' vs Richardson differences | ≤ 1e-7 scaled |
| Pole-free vs polar equations; reduced binary32 vs full binary64 | 1e-12; 2e-5 |
| A3 reference drift of K, L, \|n\|², n·A and the null residual | ≤ 1e-9, including polar and axial rays |
| A4 quadrature vs ODE reference, 152 rays | direction 1.1e-11 rad, time 8.5e-13 |
| ODE reference at tolerance 1e-12 vs 5e-13, 57 escaped rays, 3 geometries | same end and turns; direction 6.6e-12 rad, time 3.7e-13 |
| A5 binary32 vs references: 1080 rays, 6 geometries/spins, all resolved, 64 trapped confirmed | direction median 4.3e-7, p99 6.2e-6, max 8.4e-5 rad; time max 1.6e-6; no wrong end |
| A6 j = 0 vs static solver and Ellis solver; spin reversal = mirror through the axis | same status ray for ray; Δφ < 1e-4; mirrored to 1e-5 |
| Radial frame dragging, closed form 2J/a² [l/√(l²+a²)] | 1e-9 (f64), 1e-5 (f32) |
| Displaced retrograde barrier b = 1.5√(6J) | classified on both sides, critical within the band |
| A11 proptest, 4000 cameras + 4000 malformed rays | no panic, valid statuses, finite escapes |
| GPU vs host, `rotating_cuda_matches_host_traces` | 17 942 escaped rays, 0 status mismatches, Δχ,Δψ ≤ 1.1e-4, time ≤ 1.4e-4 |
| GPU image vs host, `rotating_image_selects_skies_and_directions_like_the_host` | 60 609 labelled pixels, 0 mismatched |

Whole frame (`--profile-renderer --profile-view rotating`, Ellis profile, j = 0.15, l = 12): median 2.8 ms, p95 3.3 ms. Multi-throat in the same run: 2.6 ms, p95 3.0 ms. The existing PTX kernels are instruction-identical after the change; only their label and local-depot numbering moved.

## Lean

`BlackHole/RotatingWormhole.lean` proves obligations RW1–RW4 of [OBLIGATIONS.md](OBLIGATIONS.md) in exact real arithmetic:

- the metric's inverse and determinant, g^tt < 0, an orthonormal Eulerian tetrad (so the signature is Lorentzian), no ergoregion for |j| < 1/2, and the a = 4 fixture,
- conservation of H along the polar equations, and the equivalence of the polar and pole-free equations for n and A off the axis, with |n|², n·A, |A|² and A·z invariant,
- the camera's null ray, its momenta and energies, and τ' = -ωL,
- p_l² = F = (P - V)(P - V + 2√K/R), V' and its critical points, the height of the Q = Q_x crossing, and that circular orbits are the extrema of V.

These are statements about the exact model, not about the binary32 solver. Two gaps remain. Lean does not prove that the two rotations compose into the reduced (χ, ψ) solution; the f64 references check that. The classifier also relies on the host-validated extrema of Q, which Lean does not prove.

The module builds, passes `Audit.lean` (standard axioms only) and replays in the kernel: `lake env leanchecker -v BlackHole.RotatingWormhole BlackHole.Network BlackHole.Collar` exits 0.

## Not done

- Dust and polarization transport.
- An ergoregion mode (|j| ≥ 0.5).
- A general lapse N(l).
- A spin axis other than +y.
- Comparison with published Teo-class shadows, which use a different metric.
