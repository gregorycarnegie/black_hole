# Lean 4 verification

The full [proof-obligation list](OBLIGATIONS.md) tracks the remaining work,
counterexamples, specification dependencies and external trust boundaries.
The chosen reference systems, finite domains and error requirements are in
[TARGETS.md](TARGETS.md). The exact EHT comparison snapshot has been obtained;
[benchmark-data.md](benchmark-data.md) records its verified identity and the
standalone Zig reference-solver workflow. The benchmark executable has no
C sources, external solver, GSL, HDF5 library or libc dependency; the older
ipole measurements remain labeled as historical comparisons.

This package checks exact-real identities, concrete binary32 executions, RK4
error calculations, and an exact binary-metric counterexample. Read
[verification results](RESULTS.md) for the findings: the frozen binary model
fails the vacuum field equations in a supported nonspinning configuration.
This is not a proof of the entire renderer's physical accuracy. Specifications
are manually transcribed from Rust/WESL; source changes require reviewing their
correspondence. Shared bit fixtures connect the horizon specification to Rust
execution at nine inputs.

## Run

Install [Elan](https://lean-lang.org/install/manual/) and put its `bin` directory
on `PATH`. From the repository root:

```sh
cd verification
lake exe cache get
python check.py
```

On Windows, if Elan is not on `PATH`, first run
`$env:PATH = "$env:USERPROFILE\.elan\bin;$env:PATH"` in PowerShell.
`check.py` builds the large curvature and naga fixture modules one at a time,
including each of the eight plasma checks (four models for each of the WGSL
and SPIR-V fixtures) in its own module and process. `NagaFixturePlasma` combines
those checked results into the same two aggregate theorem statements. Likewise
`add_kerr`'s 81 outputs are checked four at a time, 21 kernel checks per
fixture in six modules (`NagaFixtureKerr0`–`5`, `NagaFixtureKerrSpirv0`–`5`),
which `NagaFixture.checkParts_sound` combines into `check_sound`'s conclusion,
and the thirteen `small` kernels are checked one at a time
(`NagaFixtureSmall`, `NagaFixtureSmallSpirv`). Use the script for a cold build;
building an aggregate directly can launch its expensive imports concurrently.
Never run a bare `lake build` on a cold or invalidated tree: it builds as many
modules at once as Lake chooses, whatever `LEAN_NUM_THREADS` says. To recheck
one changed module, build just that one (`lake build BlackHole.NetworkFixture`).
Each module that reads a fixture with `include_str` sits in its own small
`lean_lib` in `lakefile.toml` that `needs` only its own files. Lake mixes a
library's `needs` into the trace of every module in it, so a fixture listed on
`BlackHole` itself would make any edit to it rebuild the whole tree. A new
fixture gets an `[[input_file]]`, a library entry for its module and a CI path.
It then builds the complete project, audits all project declarations' axiom dependencies and independently
replays the compiled proofs (`--build` and `--replay` run the two phases
separately; CI runs them as separate jobs). `KerrVacuumTime` used to close its
identity with `grobner`, which peaked at 26 GB and took 2.7–3.5 hours on a 16 GB
hosted runner while swapping. It now checks a certificate with `ring`: R_00 is
(|l|²−1)·`timeResidual`/S⁶, which [`curvature_certificates.py`](curvature_certificates.py)
prints (`uv run --no-project --with-requirements requirements-scripts.txt python curvature_certificates.py 0 0`). That takes
about 4 minutes and 7.6 GB. `KerrVacuumSpatial11`–`13` used to be one large ring identity
each, peaking at about 22 GB and taking about 25 minutes each on CI (splitting the Ricci
sum makes the pieces larger than the whole). They now assemble R_ij from closed forms of
the Christoffel symbols and the derivatives each needs, reduced with |l|² = 1 and checked
by `ring` (`KerrVacuumChristoffel`), and close the sum with one `linear_combination`: about
1 minute and 6.5 GB each. `curvature_certificates.py christoffel` and `spatial 1 1` (`1 2`,
`1 3`) regenerate them. Total build time depends on the
cache. Concurrent naga fixture checks exhausted RAM and used about 32 GB of swap
before hitting CI's 330-minute timeout. A later serial run also timed out in
the monolithic plasma fixture after using roughly 16 GB RAM and 32 GB swap;
this is why its cases now build separately. The monolithic `add_kerr` checks
then took 70–100 minutes each at roughly 16 GB RAM and 13–16 GB swap, and the
kernel replay also thrashed past its 6-hour limit, so they were split too. The script also sets
`LEAN_NUM_THREADS=1`; an earlier concurrent
replay failed to resolve a Mathlib import. A parallel curvature build also
exhausted a 64 GB workstation's free memory.
The toolchain and mathlib are pinned to v4.35.0; `lake-manifest.json` locks
transitive dependencies. The first cache download requires network access and
substantial disk space. Subsequent proof builds work offline.

`lake build` checks proofs and treats warnings, including unfinished proofs, as
errors. The package uses no `sorry`, `admit`, custom axioms, or `native_decide`.
`leanchecker` separately rechecks the compiled proof environment. Standard Lean
and mathlib foundations (including classical choice) are trusted. CI repeats the
checks with `check.py`, using [lean-action](https://github.com/leanprover/lean-action)
for toolchain and Mathlib-cache setup.

## Correspondence and coverage

The [Einstein–Rosen bridge notes](einstein-rosen.md) map its paper equations to
the numerical profile, exact-real Lean proofs, and explicit numerical limits.
The [Ellis ray-tracing notes](ellis.md) cover the traversable metric, shared
Rust/CUDA solver, Lean-checked RHS fixture, and GPU image tests.
They also describe the evolving pressureless test-dust pulse, retarded emission,
and the continuity, timelike-flow, and density-fixture proofs in `EllisDust.lean`.
The [multi-throat notes](multi-throat.md) cover the rational-bump profiles,
host validation of their extrema, the exact outcome classification, the
`MultiThroat.lean` proofs (throats, equator, light-ring stability, cavity
confinement, dust continuity, fixtures), and the GPU parity and image tests.
The [rotating wormhole notes](rotating-wormhole.md) cover the frame-dragged
metric, the pole-free reduced solver, its exact classification, and the
`RotatingWormhole.lean` proofs (obligations RW1–RW4).
The [network notes](network.md) cover the flat regions glued at spherical
mouths by thin shells or smooth, optionally rotating, collars, the binary32
event tests and collar integration, the end decision and trapped rays of
rotating collars, and the `Network.lean`, `Collar.lean`, `NetworkFixture.lean` and
`NetworkTransfer.lean` proofs (obligations MN1–MN5).

All lengths below are in gravitational radii, with G = c = M = 1. Theorems state
their hypotheses explicitly; they do not establish that every runtime input
satisfies them.

`CudaGeodesic.lean` models the optimized CUDA geodesic contractions, proves
their exact equivalence to the original equations, and retains the `3e-4`
arithmetic error bound. It also checks the thermal intensity and power/reciprocal
identities used by the disk optimizations. Its kernel-checked
`fixtures/cuda-geodesic.sexp` is the oracle for
`cargo test --test rendering geodesic_rhs_meets_the_proved_bound -- --ignored --nocapture`.
Regenerate it with `lake env lean --run KernelFixtureGen.lean`. That bound now
covers `geodesic_rhs_matrix`, the reference form. Production uses the structured
`geodesic_rhs` (checklist P1.3), which forms each Kerr–Schild source's contractions
without building the derivative matrices. `CudaStructuredRhs.lean` proves the two
forms equal over ℝ. The structured form's rounding has no proved bound: on the GPU,
`structured_geodesic_rhs_matches_the_matrix_form` checks that it stays within 1e-4 of
the bounded form. The archived
WESL/naga fixtures remain checked separately; complete CUDA source/compiler
correspondence and full metric/plasma rounding bounds remain open obligations.

| Implementation | Lean declarations | What is established |
| --- | --- | --- |
| `src/physics.rs`: `kerr_horizon_radius_rg` | `horizon_*` | At zero spin r+ = 2; spin reversal symmetry; 1 ≤ r+ ≤ 2 and Δ(r+) = 0 when a² ≤ 1; shrinking radius as nonnegative spin increases; positive-mass scaling bounds. The specification takes spin after the runtime clamp. |
| `src/physics.rs`: `kerr_isco_radius_rg` | `Orbits.lean`, `KerrGeodesics.lean`, `KerrRadialStability.lean`, `Binary32Bounds.lean`, `isco_outside_horizon` | The actual Bardeen formula satisfies r²−6r+8a√r−3a²=0, uniquely for r >= 1. Its radius lies in [1,9], strictly decreases with signed spin, and lies outside the horizon for subextremal spin. The equatorial Kerr radial model admits a marginal timelike circle there, and linearized radial motion about a circular orbit is bounded exactly outside it. The production code evaluates the cancellation-free form `isco_stable`; in the IEEE binary32 model its relative error is at most 2048 u prograde and 256 u retrograde (`isco_error`), and the exhaustive test measures 17.2 u. |
| `assets/shaders/geodesic.wesl`: `kerr_radius` | `radialSquared_*` | The nonnegative squared radius solves u² − q u − (a·x)² = 0. For q < 0, the rationalized expression equals the direct positive root. Numerical floors are excluded. |
| `add_kerr`: `numerator`, `ell` | `kerr_ell_numerator`, `kerr_ell_null` | For r ≠ 0 satisfying the radial equation, the shader's spatial ell has unit Euclidean norm for an arbitrary spin axis. Thus (1, ell) is null in the Minkowski metric with signature (−,+,+,+). Excision clamps are excluded. |
| `add_kerr`: inverse update | `sherman_morrison`, `KerrInverse.lean`, `KerrRankDerivative.lean` | The rank-one update has a right inverse when the previous inverse is correct and 1 + 2H ell·(B ell) ≠ 0. For one exact source with r>0, the explicit Kerr inverse and metric nonsingularity are proved without an inverse hypothesis. The null rank-one inverse derivative is also checked. Repeated updates retain cross terms; this does not establish binary vacuum. |
| `add_kerr`: spatial metric derivatives | `Calculus.lean`, `KerrCartesian.lean` | Lean differentiates the explicit radius, H and ell along each Cartesian coordinate and obtains all 16 implemented component derivatives. Nonsingular-domain hypotheses exclude numerical floors. |
| `add_kerr`: metric Hessian and curvature | `KerrSecond.lean`, `MetricInverse.lean`, `Curvature.lean`, `KerrCurvature.lean`, `KerrJetBridge.lean`, `KerrVacuum.lean` | Lean differentiates the metric twice and the inverse/Christoffel symbols, giving actual Riemann and Ricci tensors. The optical and Cartesian inverse/first/second jets agree. `KerrField.ricci_zero` and `ricci_matrix_zero` prove all 16 Ricci components vanish for arbitrary real mass and spin at every point with positive exact Kerr radius. |
| `add_kerr`: optical geometry and guards | `KerrOptical.lean`, `KerrOpticalSecond.lean` | The actual source's optical coordinate identities, affine geodesic principal direction, first/second optical jets and radial gradient bound are proved. Real radius, excision and derivative floors are inactive in the normalized subextremal exterior. Floating-point evaluation remains separate. |
| Kerr ODE domain and bounds | `KerrSmoothness.lean`, `KerrBounds.lean`, `KerrCompact.lean`, `RayGrowth.lean` | The actual continuous Hamiltonian/screen RHS is infinitely differentiable and locally Lipschitz for positive Kerr radius, and admits local solutions. All derivative orders and one Lipschitz constant are uniformly bounded on compact exterior phase regions, including nonconvex regions. For unit mass and r>=1, metric/inverse components are bounded by three and the spatial metric lies between one and three times the Euclidean form. The complete field has the explicit maximum-norm bound max(12P, 41472P², 124416PF). Exact screen transport grows by at most exp(124416P times elapsed affine time) under the exterior/momentum hypotheses. Exact solutions extend past finite endpoints while contained in a compact nonsingular phase region (KerrContinuation). Numerical higher-derivative/Lipschitz constants, production error-controller and rounding bounds remain open. |
| Disk radius / equatorial orbital coordinates | `KerrEquatorial.lean` | The actual Cartesian metric pulls back to the equatorial orbital metric; exterior logarithmic shifts and their derivatives, radial first integral and circular angular velocity are proved. Single-hole disk profiles use the equatorial Kerr radial label extended through height, matching the ISCO coordinate; the binary prescription uses cylindrical radius. Floating-point execution and full orbital ODE/stability correspondence remain separate. |
| Snapshot MKS/Cartesian chart and interpolation | `SnapshotChart.lean` | Full spherical chart radius and ell identities, polar derivative/lower bound/monotonicity/range, and weighted trilinear convexity/constant reproduction. CPU/GPU indexing, bisection and finite-precision execution remain separate. Independent local snapshot, thermal and full polarized-transfer checks are documented in [benchmark-data.md](benchmark-data.md). |
| Benchmark ray conditioning and composition | `RayConditioning.lean` | Exact tangent/force homogeneity, energy-ratio and affine/fluid-distance compensation, gauge-rate time cancellation/bivector invariance, and full-matrix foreground composition. Eight checked lemmas; numerical execution/global errors remain open. The full hybrid EHT image benchmark and failed accuracy targets are recorded in [benchmark-data.md](benchmark-data.md). |
| `src/camera.rs`, `init_ray` | `ADM.lean`, `KerrCamera.lean`, `CameraFrame.lean`, `CameraPinhole.lean`, `OrbitalCamera.lean` | The spherical camera with clamped elevation yields an orthonormal basis for any positive radius. Scaled Gram–Schmidt, Euclidean pinhole normalization and dot-product reconstruction yield a unit Kerr direction and first screen for all finite real pixels. The inverse column gives the future unit observer, past null tangent and unit measured energy. Floating-point/source execution remains separate. |
| `geodesic_rhs` | `inverse_metric_derivative`, `hamiltonian_constraint_rate` | The differentiated inverse identity gives K′ = −K G′ K; the positive 1/2 in the momentum equation cancels the corresponding inverse-metric term in the null-constraint rate. These are algebraic ingredients, not a proof of the ODE solver or global trajectories. |
| `geodesic_rhs`: continuous screen transport | `Transport.lean`, `Hamiltonian.lean`, `KerrPath.lean` | The inverse-raised Christoffel expression is metric compatible. Hamiltonian momentum evolution implies the tangent geodesic equation. The full Kerr derivative chain along arbitrary differentiable paths is proved, giving zero derivatives of null norm, screen norm and transversality for exact Hamiltonian/transport solutions. These quantities are constant on connected open solution domains; discrete integration and floating execution remain separate. |
| `screen_frame` | `screen_gauge`, `ScreenFrame.lean`, `ScreenGauge.lean` | The time-component gauge reset preserves the polarization bivector. Given exact null/unit/transverse inputs, source projection and scaled normalization preserve the first screen; the second screen is unit, orthogonal to both inputs and positively oriented. Discrete transport errors and floating-point/source execution remain separate. |
| `faraday_rotation` | `faraday_generator_preserves_norm`, `rodrigues_preserves_norm`, `faraday_rotation_preserves_norm` | The cross-product generator has zero norm derivative; the Rodrigues operator preserves Q²+U²+V² for any unit axis and angle. Emission and absorption are excluded from this invariant. |
| `absorption_integral`, `polarized_cell`, `transfer_phi` | `Transfer.lean`, `TransferBounds.lean`, `TransferPhi.lean` | The exact coefficients solve the full source/absorption/Faraday ODE, with zero-distance and zero-Faraday cases and uniqueness. Both integrals are now ds·φ(z), φ(z) = (1 − e⁻ᶻ)/z with z = (α − iw)ds; `phi_closed_form` shows this equals the former closed form exactly, and the 11-term series used for \|z\| < 1/2 is within 10⁻¹¹ (`phi_series_error`). The former evaluation cancelled at small optical depth (`check_transfer_cell.py`). Omitting Faraday changes each component by at most (ws²/2) times the sum of its absolute perpendicular/turned source components; ws ≤ 0.00001 implies ws²/2 ≤ s/200000. `Transfer.absorptionTaylor_*` concern the former 3-term branch. Floating-point evaluation is separate. |
| `polarized_cell`, foreground accumulation | `Composition.lean`, `Stokes.lean` | Exact cells compose, foreground order agrees with camera-outward linear-operator multiplication, and nonnegative-opacity cells preserve the physical Stokes cone for admissible sources. The proof includes scalar zero-Faraday transfer and induction over finite cell sequences. Numerical approximations/floors are excluded. |
| `sample_plasma`, `projected_evpa` | `Frames.fluid_*`, `Plasma.lean`, `PlasmaEmission.lean`, `PlasmaFluid.lean` | Both actual Kerr fluid branches give future unit timelike vectors for any spatial candidate; fluid-frame energy is positive for arbitrary past null rays under spatial ADM positivity. Field/screen projections are orthogonal under normalization/energy hypotheses. All blackbody-color branches, hot weight, density, frequency and thermal/synchrotron prescriptions have nonnegative exact-real emission/opacity. The corrected source lies in the Stokes cone for every model index and arbitrary real projected fields. Physical redshift conservation, calibration and floating-point/source execution remain separate. |
| `src/simulation.rs`: Newtonian update and units | `Dynamics.lean`, `NewtonianLoop.lean` | The full exact three-dimensional pair loop, including self-pairs and coincident positions, preserves total momentum for any finite number of objects and updates. The mass-weighted position advances by step times total momentum. Exact energy conservation is false: a two-body symplectic-Euler step has drift −9/896. The scalar gravitational unit conversion is consistent for c != 0. Floating-point/source execution, timing and error bounds remain open. |
| `src/grid.rs`: single-source deformation | `Models.embedding_*`, `Models.clamped_embedding_*` | The exterior height is the Flamm embedding of the Schwarzschild spatial radial metric. The interior clamp gives constant height; a multi-source sum remains a visualization prescription. |
| `nt_temp`, disk height and warp | `Models.diskTemperature_*`, `temperature_*`, `disk_*`, `slim_height_weight`, `warp_height_bound` | The actual nested-root temperature profile peaks at r/r_in = 49/36. Transition and height weights have the expected bounds; the real warp displacement is bounded by radius times absolute tilt in radians. Full runtime branch correspondence and physical calibration remain open. |
| `src/physics.rs`: binary32 horizon bound | `Binary32.horizon_error` | Every clamped binary32 input, in the IEEE round-to-nearest model, has absolute error at most 32 u (u = 2⁻²⁴); `tests/exhaustive_binary32.rs` measures 6.2 u over all 2³² inputs. |
| `src/simulation.rs`: units, fixed step, binary clock | `Units.lean`, `EnergyDrift.lean` | Exact gravitational units for positive scales, an exactly representable 1/64 fixed step, a 21.16 s Sagittarius A* time unit, a superluminal prescribed binary, and no uniform energy-drift bound for the production update. |
| `polarized_transfer.wesl`: matrix exponential | `MatrixTransfer.lean`, `WgslTransferCell.lean` | The augmented exponential solves the full polarized ODE; the loop's closed form, the 10⁻¹⁹ per-step truncation bound, exact squaring and the squaring error amplification are proved for exact reals. Under the WGSL model (`WgslTransferCell`), every cell the shader accepts has ‖−h·k‖ ≤ 1/8 + 10⁻⁶ (`check_bound`). After the 12-term loop, the computed exponential is within 16u of the exact Taylor polynomial and 16u + 10⁻²⁰ of exp(−h·k), and the source is within 16u·h‖j‖ + 2⁻¹²¹(1+h)(1+‖j‖) of the exact loop's. Explicit running bounds carry the error through each squaring and into the returned Stokes vector (`transfer_cell_error`), given bounds on the exact powers' norms. |
| `geodesic.wesl`: `blackbody_color` | `check_color.py` | Numerical check: no peak temperature makes the colour stops a Planck sequence under CIE 1931/sRGB. |
| `src/physics.rs`: horizon arithmetic | `Numerics.horizon_binary32_replay`, `Numerics.horizon_sample_residual_bound`, `Numerics.binary32_horizon_has_roundoff` | Kernel-reduced binary32 operations match nine shared bit fixtures. Their exact-rational horizon polynomial residual is ≤ 10⁻⁶. A nonzero computed residual at spin 0.999 demonstrates roundoff. `tests/numerical.rs` checks the same fixtures against the production Rust function. This is finite input coverage, not an exhaustive proof. |
| `advance_ray`: adaptive acceptance | `AdaptiveStep.lean`, `KerrDerivativeBounds.lean`, `RayGrowth.lean` | The 1/15 step-doubling factor, conditional remainder/global-budget and separated-event bounds are proved. Exact rational checks reject the former radial counterexample and verify its halved position/momentum target; even the refined step is not exactly null. Explicit first metric-derivative and momentum-force bounds cover unit mass, |a|²≤1 and r≥1. Higher derivatives, global error, floating-point and execution correspondence remain open. |
| `step_ray` RK4 weights/stages | `Numerics.rk4_*`, `Numerics.accumulated_error_bound`, `RK4Consistency.lean` | Exact stages give the degree-four stability polynomial for y′=λy; z=−3 is unstable. The t⁵ test solution has a local defect h⁵/24. `rk4_local_error` proves fourth-order local consistency, ‖step − exact‖ ≤ Ch⁵, for every C⁴ field, and `kerr_rk4_local_error` applies it to the full Kerr geodesic/screen field at every positive-radius point (constants not explicit). Stage and accumulated-error bounds hold under stated error/growth hypotheses, which are not established for every production geodesic. |
| Nonlinear RK4 propagation and accumulated error | `RK4Stability.lean` | Perturbations grow by at most 1+z+z²/2+z³/6+z⁴/24 ≤ exp(z), z=K\|h\|, when both steps' stages stay in a region where the actual field is K-Lipschitz. A field bound and whole-ball clearance imply stage containment. The Kerr specialization derives a uniform K on bounded exterior phase regions. Variable-step accumulation includes separate local-defect, roundoff and initial-error budgets. With a supplied uniform C h⁵ defect, the fixed-step bound is (initial+n(C h⁵+roundoff)) exp(K n h). Uniform numerical defect constants, production stage/roundoff certificates and target accuracy remain open. |
| Uniform Kerr defects, finite duration and certified accumulation | `UniformRemainder.lean`, `RK4Uniform.lean`, `KerrContinuation.lean` | The source supplies one common C h⁵ local defect, a positive step threshold and nonsingular stage neighbourhood on each compact exterior starting region. Exact solutions extend beyond any finite endpoint while their phase states stay in such a region. Fixed- and variable-step certificates derive numerical-region containment from the accumulated budget. Constants remain existential; explicit numerical values, production roundoff certificates and target accuracy are not proved. See [N2 details](OBLIGATIONS.md#n2-details). |
| Certified Kerr rays (N2, F3) | `CheckedData.lean`, `StepField.lean`, `StepCheck.lean`, `TraceCheck.lean`, `RayEvents.lean`, `RayObserve.lean`, `CameraPhysics.lean`, `RayCertificate.lean` | `RayCertificate.certified_ray`: an accepted certificate implies that the exact camera ray is null with Eulerian energy one and a unit transverse screen. It also implies that the ray exists over the certified affine interval and that every solution staying where the equations are defined satisfies the capture/escape verdict, with an escaping direction within 10⁻⁶ rad and redshift within 10⁻⁶ relative. `lake exe certify` runs this checker as compiled Lean; see [n2-certificates.md](n2-certificates.md). |
| WGSL error frameworks (F2) | `WgslPoly.lean`, `WgslExpr.lean` | Every input, every admissible rounding: closed-form ((1+5u)^N − 1)·A bounds for polynomial programs. Running bounds for division, `sqrt`, `inverseSqrt`, `exp`/`exp2`, `log`/`log2`, inherited builtins (`pow`, `normalize`, `smoothstep`, `mix`), `tanh`, floors, clamps and branches, valid wherever no denominator, root or branch value is within its own error of its singularity or threshold. |
| WGSL kernels (F2) | `WgslGeodesic.lean`, `WgslAddKerr.lean`, `WgslScreen.lean`, `WgslPlasma.lean`, `WgslCounterexamples.lean` | `geodesic_rhs` (within 3·10⁻⁴ of the absolute evaluation), RK4 stage/combination arithmetic, `add_kerr`, `spatial_unit`, `screen_frame`, `sample_plasma` for all disk models, `polarization_color`, `tonemap`, `heatmap_color` and the object-intersection test. Most bounds hold under explicit `Safe` hypotheses. The skybox, polarization hue and warped disk formerly reached `atan2`/`acos` inputs where WGSL leaves accuracy unspecified. They now use `atan2_arith` (`WgslAtan2`: 128u; skybox texture coordinates within 25u and 52u) or angle-free identities. |
| WGSL safety domains (F2) | `WgslSafe.lean`, `WgslReassoc.lean`, `WgslReassocBound.lean`, `WgslDomain.lean`, `WgslSafeBoxes.lean`, `WgslSafeDomains.lean`, `WgslSafeSpin.lean`, `WgslSafeSpatial.lean`, `WgslSafeNear.lean` | `WgslDomain.ev_sound`: a checked interval evaluator decides `Safe` on input boxes in the kernel (`evLets_sound` for `let` programs); `ev_robust`, `evLets_robust`: also for every reassociation that WGSL permits of the sums and, keeping each factor in its role, of the products and quotients (`WgslReassoc.RA`, bounded by `sum_bound` and `prod_bound`). `polarization_safe`, `spin_scale_safe`, `spatial_unit_safe`: closed-form domains covered by boxes. `add_kerr_safe_near`, `screen_frame_safe_near`, `sample_plasma_safe_near`: boxes around a Kerr configuration, so these hypotheses are satisfiable. `heatmap_error_all`: `heatmap_color` is within its bound for every input; `tonemap_error_all`: so is `tonemap` whenever the input error is at most 1/10. `bound_ge_half_variation`: any bound valid for every admissible input is at least half the exact kernel's variation, so near a branch threshold it is at least half the jump (`polarization_branch_change`). |
| Kernel translation validation (F3) | `WgslLets.lean`, `KernelFixture.lean`, `WgslRAChk.lean`, `NagaFixture.lean`, `NagaFixtureSmall.lean`, `NagaFixtureSmallSpirv.lean`, `NagaFixtureKerr.lean`, `NagaFixtureKerrSpirv.lean`, `NagaFixturePlasma.lean`, `fixtures/kernels.sexp`, `fixtures/kernels-branching.sexp`, `fixtures/naga-raw.sexp`, `fixtures/naga-raw-spirv.sexp`, `../tests/translation.rs` | `NagaFixture.naga_small`, `naga_add_kerr`, `naga_sample_plasma`: naga's own trees for every compared kernel, recorded before any normalization from the WGSL front end and from the SPIR-V round trip, are `RA`-reassociations of the models (checker proved sound by `WgslRAChk.chkProg_sound`; models read with `std`'s exact rewrites). `KernelFixture.fixture_eq`, `branching_fixture_eq`: the fixtures are exactly the modeled `geodesic_rhs`, `atan_poly`, `tonemap`, `heatmap_color`, polarization hue, `spatial_unit`, `screen_frame`, `sample_plasma` (four disk models), `atan2_arith`, `kerr_radius`, `sincos`, `transfer_phi`, `faraday_rotation`, `polarized_cell`, `spin_scale` and `add_kerr`; `WgslAtan2Program.atan2_slots_error` connects the compared `atan2_arith` to its `128u` bound, `WgslKerrProgram.kerr_slots_error` the compared `kerr_radius` to its `160u` bound, and `WgslSinCosProgram.sincos_slots_error` the compared `sincos` to its `128u(1+|x|)` bound. The Rust test checks that naga's IR for `geodesic.wesl` computes the same trees, up to reassociation, commutation and exact branch rewrites. The same comparison runs on the SPIR-V naga writes, read back by naga's SPIR-V front end. The driver is not covered; `../tests/common/geodesic_gpu.rs` checks the proved `geodesic_rhs` bound on the GPU. |
| `add_kerr` nonspinning binary superposition | `Schwarzschild.lean`, `BinaryCurvature.lean`, `Binary.lean` | Lean differentiates the nonspinning real source, proves its equality to the zero-spin Cartesian Kerr formula, and checks every first/second derivative value against the rational calculation. Actual connection derivatives then give R_tt = 4/3087 at the equal-mass midpoint (sources ±7, masses 1/2), versus zero for the one-source control. Production GPU finite differences independently reproduce these values. The Rust/WESL-to-Lean transcription and execution remain trust boundaries. |

## Certified rays

`lake build certify` builds a command-line tool that certifies one camera ray
in exact dyadic arithmetic:

```sh
lake exe certify ray 0.2 -0.7 0.3  100 10 -20  1 0.4 0.2  0 1 0  2000
#                    spin          position     direction   screen hint  affine limit
```

It prints a verdict (`running`, `captured` or `escaped`), the final state box
and, for an escape, a binary32 direction and redshift. A ray it cannot certify
is reported as unresolved, with the reason. The search is untrusted. The
verdict comes from `RayCertificate.certify`, and `RayCertificate.certified_ray`
states what an accepted certificate means for the exact Kerr ray. The full
argument is in [n2-certificates.md](n2-certificates.md). A certified ray takes
minutes; this is a certification tool, not a renderer.

## Numerical checks and remaining physics

Run these from the repository root as well:

```sh
cargo test
cargo test headless_render -- --ignored --nocapture
```

The GPU test appends `tests/relativity.wesl` to the **production** shader. It checks
metric inverse and derivatives, null initialization, capture/escape, screen
transport, and Stokes/Faraday solutions at sampled inputs. The headless app
disables gamepad discovery so unrelated Windows controller failures do not
prevent physics checks. It also measures production RK4 step refinement against
an independent binary64 Schwarzschild reference, checks small-radius cancellation,
and compares single/binary vacuum residuals with the exact Lean calculations.
These complement the finite binary32 proofs without establishing whole-program
IEEE-754 bounds or source-to-specification equivalence.

Still outside the formal coverage:

- Finite-precision/source correspondence for the complete single-hole vacuum
  theorem: all 16 exact-real Kerr Ricci components are proved zero. The binary
  superposition has a checked nonvacuum counterexample, and the prescribed
  18-second orbit is not an evolved relativistic two-body solution.
- Unconditional convergence/error bounds for the nonlinear geodesic solver,
  all-input floating-point guarantees, adaptive rejection, excision/capture
  boundaries, and long-run conservation. Conditional error theorems and sampled
  refinement checks do not establish these stronger claims.
- Complete source/coordinate correspondence for the orbit and continuous transport
  models, all runtime frame nondegeneracy conditions, and Newtonian long-time drift.
- Floating-point polarized-cell branch errors, full plasma/redshift derivation,
  and disk geometry, emissivity and color calibration.
  In particular, `nt_temp` implements the simplified profile
  T ∝ r^(−3/4)(1−sqrt(r_in/r))^(1/4), rather than the full relativistic flux
  treatment of [Page and Thorne (1974)](https://articles.adsabs.harvard.edu/pdf/1974ApJ...191..499P).

For further verification, extend these statements alongside the corresponding
source functions and production-shader regression cases. A theorem about a
transcribed formula alone cannot certify the renderer's physical fidelity.
