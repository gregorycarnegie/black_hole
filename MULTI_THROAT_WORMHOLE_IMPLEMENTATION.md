# Multi-throat wormholes — implementation specification

**Target:** `gregorycarnegie/black_hole` — Rust 2024, Bevy, CUDA via cuda-oxide, optional OptiX, Lean verification.

**Repository:** https://github.com/gregorycarnegie/black_hole/

**Local checkout:** `C:\Users\grego\rust_projects\black_hole`

**Specification date:** 6 December 2026

## 0. Instructions for the implementing LLM

Implement this specification in the existing repository, not as a separate demo. The mandatory deliverable is a configurable, physically coherent, static, spherically symmetric **double-throat** wormhole mode with genuine null-geodesic rendering, camera traversal, numerical diagnostics, tests and documented limitations. Then add a configurable N-throat mode if the preceding stages pass and the geometry can be reliably validated. Keep existing modes intact.

- [ ] Read `README.md`, `CONTRIBUTING.md`, `Cargo.toml`, `build.rs`, `verification/README.md`, `verification/ellis.md`, `verification/OBLIGATIONS.md`, `verification/TARGETS.md`, `verification/RESULTS.md` and `RENDERING_PERFORMANCE.md`. Inspect actual CI workflows, source fingerprinting, PTX generation instructions and current Git status before changing anything.
- [x] Treat the current checkout as authoritative: this specification is based on an inspected GitHub `main` snapshot, not local uncommitted files. Adapt paths and APIs if the checkout has changed. Do not overwrite unrelated user work.
- [ ] Record a baseline of existing tests and rendering performance before modifying code. If CUDA, OptiX or Lean tooling is unavailable, record precisely which commands were not run and why. Do not present unexecuted tests as passing.
- [x] Implement in small, independently testable phases. Prefer minimal, idiomatic Rust, shared CPU/GPU equations, analytical derivatives and existing conventions. Avoid unnecessary dependencies or a renderer rewrite.
- [x] Do not merely implement portals or teleport rays between textured spheres. Follow the specified metric and integrate light paths through its smooth geometry.
- [x] Do not claim to have solved Einstein–matter dynamics, demonstrated physical wormhole stability, or certified GPU trajectories unless the corresponding work is actually completed.
- [ ] Use this document as an implementation checklist. At completion report modified files, tests executed, benchmarks, residual risks, and unchecked requirements. Preserve this document as a record; update checkboxes only when the corresponding requirements are verified.

## 1. Scope and architectural decisions

### 1.1 Required and optional scope

| Priority | Feature | Scope |
|---|---|---|
| P0 | Generalised static spherical metric and two-throat profile | Mandatory |
| P0 | Existing Ellis, Kerr/binary and Einstein–Rosen regressions | Mandatory |
| P0 | CUDA rendering, near/far sky selection, signed camera position | Mandatory |
| P0 | Escape, reflection, trapped and unresolved classifications | Mandatory |
| P0 | Independent f64 oracle, host/GPU parity, Lean coverage and fixtures | Mandatory |
| P1 | Generalised test-dust pulse and interior views | Required before calling the feature complete |
| P1 | Geometry controls and diagnostic views | Required before calling the feature complete |
| P2 | Asymmetric and configurable N-throat chain (initially 1–5 throats) | Subsequent milestone; do not sacrifice P0/P1 correctness |
| P3 | Additional published metrics, rotating geometries, physical source models | Separate research milestones |
| P3 | True multi-mouth networks / more than two asymptotic ends | Explicitly out of scope for the spherical engine |

A chain of two or more throats is not a branching wormhole. The topology of the proposed spacetime is `R_t × R_l × S²`, with exactly two asymptotic ends. A throat is a local minimum of the areal radius. A local maximum is an anti-throat or equator. The interior may contain several optical cavities, but it does not acquire extra universes or skyboxes simply by adding throats.

Do not replace the existing specialised spherical solver with the Cartesian Kerr–Schild tensor solver. Spherical symmetry lets each ray remain in a fixed orbital plane, so the physical ray state still needs only three scalars: signed radial position, radial momentum and orbital angle. Additional diagnostic counters or affine time may be carried separately.

OptiX currently accelerates swarm intersections rather than integrating curved null geodesics. Keep it out of the core wormhole path. A future segmented intersection path may be useful for arbitrary geometry, but is not necessary here.

### 1.2 Inspected repository baseline

- `src/ellis.rs`: shared Ellis RHS, RK4, trace, test dust, f32 checks and host tests. Existing constants include `THROAT_RADIUS = 4.0`, `DUST_SPEED = -0.5`, and `DUST_GAMMA`. Existing trace returns `Option<([f32; 3], u32, f32)>`, exits at `|l| >= 400a` on an outgoing leg, and marks a narrow band near `b=a` unresolved.
- `tools/cuda/kernels.rs`: includes `src/ellis.rs` directly; `bh_wormhole` currently constructs camera rays and samples one of two skyboxes; `bh_test_wormhole` exercises the shared solver. Current camera uses `cam.pos.length()` for `l`, so it is restricted to the positive side.
- `src/compute/pipeline.rs`: dispatches the wormhole kernel based on `wormhole_radius > 0`, packs `GpuCameraUniform`, supplies near/far sky buffers, and contains a GPU image regression test.
- `src/compute/mod.rs`: camera uniforms, `OtherSkyboxData`, scene synchronisation and temporal accumulation invalidation.
- `src/compute/cuda.rs`: kernel registration, loading and source fingerprint checks; any new shared source must be covered by fingerprinting.
- `src/bridge.rs`: `SimulationView::{BlackHoles, Ellis, EinsteinRosen}`, mode controls, saved camera, dust clock and smoke tests.
- `src/camera.rs`, `src/ui.rs`, `src/controller.rs`: orbital controls and UI integration; audit actual input routing and relevant exhaustive matches.
- `src/lib.rs`: exports shared library modules.
- `tests/common/wormhole.rs`: CPU/GPU fixtures and shared solver comparisons; `tests/numerical.rs`, `tests/rendering.rs`: test entry points to inspect.
- `verification/ellis.md` and existing Lean `BlackHole/Ellis.lean`, `BlackHole/EllisDust.lean`: proofs and rational fixtures for the original metric. Inspect their actual paths and build integration before adding new modules.

## 2. Mathematical model (authoritative)

### 2.1 Metric and conventions

Use geometrised units (`c=G=1`), signature `(-,+,+,+)`, signed proper radial distance `l ∈ R`, areal radius `R(l)>0` and `Q(l)=R(l)^2`:

```text
ds² = -dt² + dl² + Q(l)(dθ² + sin²θ dφ²)
```

This is a prescribed ultrastatic, asymptotically flat, spherical metric; the lapse is unity, there is no horizon, and the geometry is independent of time. It may be assigned an effective Einstein tensor, but no matter Lagrangian, dynamically stable matter configuration or self-consistent backreaction is assumed. Ordinary test dust does not support the wormhole.

Normalise the absolute conserved photon energy to one. Trace backwards in time with `dt/dλ = -1`, where the integration affine parameter `λ` increases along the backwards ray. In the orbital plane use `b ≥ 0` for conserved angular momentum magnitude divided by the energy; the orbital orientation is encoded by the basis. Let `p = dl/dλ`.

```text
H(l,p,b) = ½[p² + b²/Q(l) - 1] = 0

l'   = p
p'   = b² Q'(l) / (2 Q(l)²)
φ'   = b / Q(l)
t'   = -1

V(l) = b² / Q(l)
p²   = 1 - V(l)
```

`l`, `R`, `a`, `σ`, `b`, and normalized `λ` have length units; `Q`, `C` have length squared; `p` and `φ` are dimensionless. A length scale change must preserve dimensionless ray geometry.

### 2.2 Required rational double-throat profile

Use the following deliberately simple **prescribed test metric** (not claimed as a sourced exact field-theory solution):

```text
Q(l) = l² + a² + C σ²/(σ² + l²)
D    = σ² + l²
K    = C σ²
Q'/2 = l (1 - K/D²)
Q''  = 2(1 - K/D²) + 8 K l²/D³
```

Parameter validation: `a>0`, `σ>0`, `C≥0`; all finite. Constrain GPU/UI values to a documented, tested safe domain; suggested initial UI ranges `a,σ ∈ [1,8]`, `C ∈ [0,144]` in scene units, and default `a=4`, `σ=4`, `C=64`. Reject invalid or overflowing derived coefficients on the host. Avoid promising support for arbitrary f32 magnitudes. `C=0` reduces mathematically to the Ellis profile; preserve the legacy operation ordering if bit-for-bit compatibility is necessary. For UI it is useful to expose dimensionless expansion `k=C/σ²` and derive `C` from it.

For `C=0`, the second term is zero and no new singularity exists. For all validated parameters, `Q≥a²>0`, and `R(l)/|l|→1` at both ends.

Stationary surfaces and classification:

- `C<σ²`: one throat at `l=0`; `Q''(0)=2(1-C/σ²)>0`.
- `C=σ²`: one quartically degenerate throat at `l=0`; `Q''(0)=0`, with positive quartic leading term. Do not apply ordinary linear-stability or near-critical estimates here.
- `C>σ²`: central anti-throat at `l=0` and two throats at `l=±l_t`.

```text
l_t²   = σ√C - σ²
Q_t    = a² + 2σ√C - σ²
Q_eq   = a² + C
R_t    = √Q_t
R_eq   = √Q_eq
separation = 2 l_t
```

At nonzero throats, `Q''(l_t)=8l_t²/(σ²+l_t²)>0`. At the equator, `Q''(0)<0`. At a stationary surface the circular photon orbit satisfies `b²=Q(l*)`, `p=0`. Because `V''(l*)=-b² Q''(l*)/Q(l*)²`, a nondegenerate throat is a radially unstable light ring and a nondegenerate anti-throat is a radially stable light ring. This is radial geodesic stability, **not stability of the spacetime**.

Default analytical fixtures (`a=4, σ=4, C=64`):

| l | Q(l) | Q'(l)/2 | Q''(l) | Meaning |
|---:|---:|---:|---:|---|
| -4 | 64 | 0 | 4 | Throat |
| 0 | 80 | 0 | -6 | Anti-throat |
| +4 | 64 | 0 | 4 | Throat |
| +12 | 166.4 | 11.52 | 2.208 | Exterior sample |

Critical impact magnitudes are `b_t=8` and `b_eq=√80≈8.94427191`. The throat separation is 8, and the central areal radius is `√80`. For a camera at `l=12`, the critical throat cone has `sin α = 8/√166.4`, where `α` is the angle from the inward radial direction.

### 2.3 Shared Rust implementation sketch

Use this as guidance, adapting names, layout and operations to the existing CUDA-compatible Rust subset. Precompute `σ²` and `K` on the host if profiling indicates a benefit. Do not introduce heap allocation, dynamic dispatch or device-side root solving in the hot RHS.

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WormholeGeometry {
    pub a: f32,
    pub sigma: f32,
    pub expansion: f32, // C, length squared
}

impl WormholeGeometry {
    #[inline(always)]
    pub fn metric(self, l: f32) -> (f32, f32) {
        let s2 = self.sigma * self.sigma;
        let l2 = l * l;
        let d = s2 + l2;
        let k = self.expansion * s2;
        let q = l2 + self.a * self.a + k / d;
        let half_dq = l * (1.0 - k / (d * d));
        (q, half_dq)
    }
}

#[inline(always)]
pub fn spherical_rhs(
    state: [f32; 3],
    impact: f32,
    geometry: WormholeGeometry,
) -> [f32; 3] {
    let (q, half_dq) = geometry.metric(state[0]);
    let angular_rate = impact / q;
    [state[1], angular_rate * angular_rate * half_dq, angular_rate]
}
```

This sketch is not compiled code. Host-only validation, explicit error handling, verified ABI, derived extrema, and numerical tests are additional requirements. A separate shared `src/wormhole.rs` with compatibility wrappers in `ellis.rs` is preferable if it avoids changing the original verified code unnecessarily. Share the actual production equations between CPU and CUDA, not just copied implementations.

### 2.4 Optional general lapse (not required)

Published spherical wormholes may use `ds²=-A(l)dt²+dl²+Q(l)dΩ²`, with `A>0`. If implementing such a paper later, use the appropriate Hamiltonian, not the ultrastatic RHS unchanged:

```text
H = ½[p² + b²/Q - 1/A]
p' = b²Q'/(2Q²) - A'/(2A²)
φ' = b/Q
t' = -1/A
```

Here the magnitude of the conserved covariant time momentum is one. Camera initialisation, redshift, optical potential and matter equations must be rederived. A horizon or non-proper radial coordinate requires additional treatment. Do not silently run those metrics through the ultrastatic path.

## 3. Phase 1 — geometry and numerical reference (P0)

- [x] Introduce a validated geometry descriptor, analytic evaluation of `Q`, `Q'/2`, and host-side `Q''`, extrema and critical impacts. Keep existing Ellis API or supply backwards-compatible wrappers.
- [x] Define explicit geometry presets: legacy Ellis, rational double throat and optional degenerate/single-throat rational examples. Default double-throat parameters must reproduce the analytical fixtures above.
- [x] Classify extrema on the host. Distinguish near-degenerate parameters from ordinary throats; calculate using f64 where practical and validate the resulting f32 descriptor. Reject unsupported near-degenerate configurations or mark them explicitly, rather than guessing their classification.
- [x] Implement an independent f64 reference using analytic first-integral quadrature, with an independent adaptive ODE solver for degenerate/near-critical and turning-point cross-checks. Do not simply run the exact same f32 RK4 implementation with more iterations and call it independent.
- [x] For each monotone segment, integrate `dφ/dl = ± b/[Q sqrt(1-b²/Q)]` and `dλ/dl = ±1/sqrt(1-b²/Q)` with the sign of `p`. At an ordinary turning point use a substitution such as `l=l_turn±u²` to remove the integrable square-root singularity. Split the path at turning points, stationary surfaces and any integration boundaries as appropriate. Exact unstable separatrices require separate handling; do not integrate through a divergent critical endpoint.
- [x] Use f64 root bracketing on monotone intervals of `Q(l)` to identify `Q=b²` turning points. For the rational profile the quadratic in `x=l²`, `(x+a²-b²)(x+σ²)+Cσ²=0`, offers an independent analytic check (use stable root evaluation or high precision and discard negative roots). In degenerate cases, account for repeated roots and distinguish a barrier from an ordinary turning point.
- [x] Document and test the reference's own convergence by tightening integration tolerances and extending the far cutoff. Use reference error well below the target production error.

## 4. Phase 2 — production geodesics and ray classification (P0)

### 4.1 Integration

- [x] Generalise existing RK4 to accept a geometry descriptor. Keep the old Ellis solver or preserve its verified behaviour and image quality. Baseline the current `h=0.025(|l|+a)` step heuristic; this heuristic alone may not resolve narrow features far from the origin in new profiles.
- [ ] Add a geometry-aware maximum step near throats/turning points, using local feature scales, angular advance and distance to relevant extrema. Add an embedded error-controlled method or RK4 step doubling when necessary. Prefer reuse of existing controller patterns when compatible; do not automatically import the much larger Kerr ray state. Compare accuracy and runtime before selecting the default. *Evaluated, not adopted: the fixed step resolves every validated profile (worst 1.5e-4 rad); near-critical error is binary32 rounding, which finer steps worsen and compensated summation fixes only at 6–10% frame cost. See RENDERING_PERFORMANCE.md, "Step size".*
- [x] Reject nonfinite stages, nonpositive `Q`, excessive null residual, invalid initial states and failed adaptive steps. The existing `|p²+b²/Q-1| ≤ 1e-4` is an initial upper bound; use tighter criteria where required by reference comparisons. Never silently force energy conservation by resetting `p` each step across a turning point.
- [x] Resolve turning points without artificial reflection, discontinuities or sign snapping. Numerical integration should naturally reverse `p` at an ordinary turn. If using event detection, bracket and accurately locate the event and restart consistently. Prevent large steps from jumping across forbidden potential barriers.
- [x] Bound step count, step size, affine travel and accumulated angle where needed. Exceeding a numerical budget means unresolved unless an independent analytical classification has already established the outcome. Do not reuse a Kerr capture heuristic or interpret a winding limit as a horizon.
- [x] Monitor winding and consider a wrapped angle plus separate diagnostic winding counter if f32 angle growth harms trigonometric accuracy. Use f64 references for phase comparisons modulo `2π`, and also compare unwrapped winding where relevant. *Done: φ stays unwrapped; a binary64 sum moves it by <1e-5 rad (`binary32_winding_is_not_the_angle_error`), compared modulo 2π and unwrapped.*
- [x] Introduce explicit status/diagnostic codes (example: `EscapedPositive`, `EscapedNegative`, `Trapped`, `UnresolvedCritical`, `UnresolvedBudget`, `Invalid`). A reflected ray escaping the starting end is still an escaped ray; record reflection as a separate diagnostic where meaningful. For CUDA ABI, use a documented `u32` representation and avoid passing Rust `Option`/enum layout across raw GPU boundaries unless explicitly represented and verified.

### 4.2 Analytic classification (mandatory)

The allowed radial set is `{l : Q(l)≥b²}`. For ordinary noncritical initial data, the connected allowed interval containing the camera determines possible outcomes. If both endpoints are finite ordinary turning points, the ray remains confined; if one endpoint extends to infinity, the ray can escape that end after at most one ordinary reversal; if both extend to infinity, direction determines escape. At repeated roots, intervals require additional separatrix handling: a ray cannot cross an unstable circular orbit in finite affine time merely because the allowed set is connected at equality.

For the default symmetric profile:

| Impact b | Exterior camera, incoming ray | Interior camera, admissible ray |
|---|---|---|
| `0≤b<8` | Crosses both throats | Escapes in radial direction |
| `b=8` | Approaches a critical throat asymptotically | Critical/separatrix cases; not ordinary escape |
| `8<b<√80` | Reflects outside the first throat | Trapped between interior turning points |
| `b=√80` | Reflects outside the first throat | Central circular orbit only (within the interior) |
| `b>√80` | Reflects if initially admissible | No admissible ray in the central cavity |

For an exterior observer, identical throats do not automatically yield two separate visible critical rings. Also, static exterior rays cannot enter a cavity bounded by barriers higher than their conserved energy. Never invent trapped light by letting incoming rays cross classically forbidden regions.

- [x] Compute or bound `b_crit` for every relevant stationary surface. Preserve a conservative unresolved band (initially relative `1e-5` as in Ellis) where classification or angular integration is not robust. Apply the band to physically relevant extrema and distinguish trapped, circular and asymptotic trajectories. Test cases exactly at and immediately on both sides of each threshold. Handle `b=0` independently of divisions by `b`.
- [x] Determine trapping through the allowed interval and conservative numerical margins, not solely by step-budget exhaustion or observed oscillation. For the rational profile host-precomputed extrema enable cheap per-ray topology checks. Keep uncertainty distinct from proved-in-model trapping.
- [x] For trapped rays, support a diagnostic mode immediately. In normal intensity mode, a vacuum trapped ray has no asymptotic background source under the chosen boundary conditions; its emission requires a specified integration history, not an arbitrary sky lookup. If material integration reaches its limit, label it truncated/unresolved instead of claiming a complete radiative transfer solution. No black-hole horizon exists in this metric.

### 4.3 Escape and sky direction

- [x] Use a geometry-dependent far boundary (starting suggestion `L=400*max(a,σ,√C)` for the rational preset). Preserve the existing `400a` cutoff for legacy Ellis; for cameras already beyond the cutoff, handle valid outgoing states explicitly. Confirm the far boundary is outside all extrema and that the outgoing leg cannot turn again.
- [x] End only on an outward ray, `l*p>0`, outside the validated boundary; for N-throat also account for displaced features. Preserve actual asymptotic end sign.
- [x] Quantify error from the finite cutoff. The existing sky projection is a finite-radius direction approximation, not exact infinity data. Compare to independent quadrature to infinity or sufficiently large reference distance; optionally use an analytic/asymptotic tail correction if it improves accuracy without excessive cost.
- [x] For a ray with initial angular unit vectors `n0` and `u0` in its plane, reconstruct `n(φ)=cosφ*n0+sinφ*u0` and `u(φ)=-sinφ*n0+cosφ*u0`. On either end, outward spatial direction is `sign(l)*p*n + (b/R(l))*u` in that end's chosen Cartesian sky convention. Normalise and use the existing texture orientation/seam convention. Audit the current kernel for any additional texture-frame reflection or rotation and keep original positive/negative sky behaviour as a regression. At infinity this tends to `n(φ∞)` on either outgoing end.
- [x] Do not use the global Cartesian camera radius as the areal radius or signed `l`. Do not confuse the opposite end's outward radial basis with the increasing-`l` basis.

## 5. Phase 3 — CUDA and renderer integration (P0)

### 5.1 GPU data contract

- [x] Replace the use of `wormhole_radius > 0` as the sole render-mode discriminator with an explicit mode tag or equivalent validated configuration. Keep Kerr dispatch unchanged. A new wormhole kernel entry point is acceptable if retaining the original Ellis path simplifies regression verification.
- [x] Add a small `#[repr(C)]` GPU parameter block with fixed-width scalars and explicit padding, aligned consistently on host and device. Candidate fields: geometry tag, `a²`, `σ²`, `Cσ²`, signed camera `l`, escape distance, critical impacts/extrema, diagnostic mode and optional dust flags. Keep camera angular orientation in existing frame data or supply a dedicated frame. Document units and sentinel values.
- [x] Do not upload a `Vec`, pointer-owning Rust object, default enum layout or implicit bool layout as raw uniform bytes. Use `bytemuck` only for valid `Pod` layouts; add size, alignment and field-offset tests where available. Match the host block, CUDA struct and kernel parameter order exactly.
- [x] Validate parameters on host before uploading. Bounds-check device inputs where failure is possible. For N-throat, use a bounded fixed-capacity array or a separately uploaded packed profile, not dynamic allocation inside each CUDA thread.
- [x] Extend `src/compute/mod.rs` and `src/compute/pipeline.rs` to extract the geometry, upload only changed parameters, dispatch the intended kernel and pass both skyboxes. Preserve skybox asset-loading fallback and tone mapping. Confirm dust, diagnostic and geometry changes invalidate accumulation immediately, but idle frames and inactive binary motion do not.
- [x] Update `tools/cuda/kernels.rs` and the test kernel(s) to call shared production RHS and trace code. Use one thread per pixel as today. Initialise `b=√Q(l)*transverse_norm` from the orthonormal camera frame; use `p` as the local radial component, and verify the initial null residual. Handle purely radial rays with a deterministic perpendicular tangent and no division by zero.
- [x] Define a stable test output schema: status, end sign, final `l`, `p`, angle or direction, step count, null error, affine time, turning count, and intensity where applicable. Use separate diagnostic buffers or test kernels if the normal renderer does not need all these values. *Done: `bh_test_multi_throat` schema in verification/multi-throat.md; `Trace.null_error`.*
- [x] Update kernel registration, `src/compute/cuda.rs` source hashes/fingerprints, `build.rs` and the actual checked-in PTX generation workflow where required. Regenerate PTX using the repository's documented cuda-oxide toolchain; do not edit generated PTX by hand or commit stale PTX. Test on the actual compiled GPU path, not only CPU fallbacks.
- [x] OptiX-enabled builds must compile and retain their original routing. Do not send the new wormhole path through OptiX swarm processing inadvertently. *Done: `--features optix` builds with clippy clean; OptiX GPU tests pass; OptiX dispatch is limited to the black-hole view.*

### 5.2 Rendering policy

- [x] Select skybox by the final asymptotic end, not by initial ray direction or number of throat crossings. Both ends retain independent sky assets and orientation. Use distinct diagnostic skies for tests.
- [x] Retain HDR sampling, filmic lighting and temporal anti-aliasing. Average linear intensity as in the original renderer; diagnostic colours should be legible and must not be confused with physical intensity.
- [x] Add an optional ray-outcome view (escaped +, escaped −, confined, critical, unresolved/invalid), iteration heatmap and optionally winding/turning count. Document legend colours. In a diagnostic mode, explicitly show unresolved and trapped as different categories; preserve legacy Ellis magenta behaviour where required.
- [x] Add smoke scenes for a positive exterior, the central cavity, negative exterior, and near each throat. Include an asymmetric or labelled sky so accidental direction reversal is visible. *Done: labelled-sky GPU test at both exteriors, cavity, both throats and just outside them; bridge smoke PNGs for both throats.*
- [x] Do not render throats as solid opaque spheres; their appearance must result from ray integration. Do not insert decorative rings and describe them as photon rings.

## 6. Phase 4 — signed camera traversal and UI (P0/P1)

A signed radial coordinate is distinct from the current nonnegative orbital radius. At `l=0`, the angular sphere is perfectly regular because `Q(0)>0`; the old expression `cam.pos / cam.pos.length()` is not safe there.

- [x] Introduce dedicated wormhole camera state: `l: f64` (or appropriate precision), independent angular position/unit radial normal `n`, and a local orthonormal camera orientation. Use the increasing-`l` basis for radial momentum. Maintain the angular frame continuously at `l=0`; never reconstruct it from a zero or sign-flipped Cartesian position vector.
- [x] Preserve existing orbit controls for black-hole and Einstein–Rosen modes. Allow forward/back or scroll traversal through positive throat, interior equator, negative throat and both ends. Choose and document consistent facing behaviour when crossing `l=0`; crossing a coordinate value must not cause a spontaneous 180-degree camera flip. Provide a deliberate turn-around control.
- [x] Avoid angular-pole singularities via a stable local frame or quaternion; test orthonormality, continuity and finite rays at `l=0`, `l=±l_t` and poles. Define a camera preset for the cavity at `l=0` (all local directions remain well-defined there).
- [x] Extend `SimulationView`, mode cycling, status label, keyboard/controller bindings and help text in `src/bridge.rs` and relevant UI/control modules. Suggested mode cycle: Black holes → Ellis → Multi-throat → Einstein–Rosen → Black holes. Preserve existing keys or update help and tests consistently. *Done: mode cycle, help, keys and controller bindings (`apply_gamepad`).*
- [x] Add preset selector and bounded controls for `a`, `σ`, `C` or equivalent dimensionless controls, plus signed camera position, optional quick-jump buttons and diagnostic toggle. Show derived throat count, positions, areal radii, separation and critical impact values. Warn when controls approach the degenerate transition. Do not label `a` as the throat radius when `C>0`.
- [x] Preserve and restore original black-hole camera state when entering/leaving wormhole modes. Isolate inactive simulation clocks and make changes to view/geometry/camera invalidate temporal history.
- [x] Add an optional geometry profile or embedding view for debugging if practical. For an actual Euclidean equatorial embedding, `z'(l)=±sqrt(1-R'(l)^2)` with `R'=Q'/(2√Q)`. Check `|R'|≤1`; if it fails, label that region non-embeddable in Euclidean 3-space rather than clamping the radicand and claiming an exact embedding. A schematic areal-radius plot is always available. *Done: panel R(l) plot, orange where |R'| > 1.*

## 7. Phase 5 — test dust and time-dependent appearance (P1)

Preserve the existing Ellis matter mode. Extend its pressureless test-dust construction to the general ultrastatic spherical profile without adding exotic source evolution or pretending the dust sustains the metric.

For a radial velocity `v=-0.5`, `γ=1/sqrt(1-v²)`, the dust four-velocity is `u^μ=γ(1,v,0,0)`. Radial worldlines at constant `v` are geodesics in this ultrastatic proper-distance metric. Particle conservation reduces to:

```text
∂t(Q n) + v ∂l(Q n) = 0
Q(l)n(l,t) = F(l-vt)
n(l,t) = A/[Q(l)(1+((l-vt-l0)/w)²)²]
```

Here `w>0` is pulse width, `l0` is initial centre, and `A` is a chosen density normalization. Preserve the original Ellis case with `A=a²`, `w=a`, `l0=2a`. For the default double throat, choosing the same parameters puts the pulse centre at `l=8` initially; it reaches `+4` at `t=8`, `0` at `t=16`, and `-4` at `t=24`. A preset may place the pulse farther outside, but document the chosen values.

The total conserved particle number (up to units) is `4πγ∫Qn dl = 2π² γ A w` over the complete radial line. The density is not spatially constant and can peak at constrictions. Dust time is separate from the static geometry.

For the backwards ray, the physical future photon has the opposite radial tangent; the existing convention gives:

```text
t_emit = t_observer - λ
ν_emit = γ(1+v p)
dI_obs/dλ ∝ n(l,t_emit)/ν_emit
```

This is the existing illustrative optically thin, flat-spectrum prescription, not a general GR radiative transfer model. Keep original constants and colour weights where appropriate. `ν_emit` must remain positive; for null rays `|p|≤1` and `|v|<1` ensures this.

- [x] Generalise dust density to `Q(l)` and configurable pulse parameters. Verify `C=0` reproduces original Ellis dust results. Share host/device equations and verify density, positivity, continuity and total particle number.
- [x] Integrate retarded emission with midpoint or appropriately accurate quadrature using the actual accepted step length. Rejected steps must not contribute intensity or advance affine time. Compare to an independent f64 radial integral and nonradial examples. *Done: fixed-step midpoint, no rejected steps; radial and nonradial checks against binary64 (worst 2.1e-4 relative).*
- [x] Expose play/pause/reset and matter toggle for the multi-throat view. Keep time frozen in other modes. Changing time/visibility must invalidate accumulation; stable paused scenes must accumulate.
- [x] Do not assign an external sky to an analytically trapped ray. With dust enabled, integrate over a defined past-affine interval and explicitly mark finite-history/truncated results. A convergence criterion or analytic tail bound is required before calling trapped-ray intensity complete. If this is deferred, disable physical trapped-ray dust rendering with a clear diagnostic instead of silently inventing the missing intensity.
- [x] Document that dust does not supply the stress-energy required by the prescribed geometry, and no absorption, scattering, plasma polarization or gravitational backreaction is implemented unless separately validated.

## 8. Phase 6 — Lean proofs and formal verification (P0/P1)

Use the project's existing Lean build and fixture workflow. Introduce new modules (names such as `WormholeGeometry.lean` and `WormholeDust.lean` are suggestions), rather than weakening or deleting existing Ellis proofs. Match actual package paths/imports and update the obligation/target/result registries.

- [x] Prove `Q(l)>0` for `a>0`, `σ>0`, `C≥0` and its differentiability; derive `Q'` and `Q''` from the specified rational profile.
- [x] Prove exact reduction to Ellis at `C=0`, reflection symmetry, and stationary-surface locations, extrema and degeneracy cases. Prove nonzero throat radii and the stated critical impacts. For `C=σ²`, one can use `Q(l)-Q(0)=l⁴/(σ²+l²)` to show a quartic minimum without division by zero.
- [x] Prove the Hamiltonian equations, conservation of `p²+b²/Q` along a differentiable solution, and null initialisation from orthonormal camera components. Prove radial `b=0` motion is regular and crosses the geometry.
- [x] Prove the turning-point equation, sign of the effective potential's second derivative at nondegenerate stationary points and the resulting radial linearised light-ring stability conditions. State assumptions explicitly; a proof of a derivative's sign alone is not a global trajectory-existence proof.
- [x] Where tractable, prove subcritical no-turn behaviour and confinement criteria for the double-throat profile. Do not claim full global trapping proofs if only local potential properties were checked. Link any analytic early exit to its actual proof/validated assumptions.
- [x] Prove the generalised dust continuity equation, nonnegativity, regularity, four-velocity normalization and positive emitted photon energy under the stated assumptions. Keep original Ellis dust obligations passing.
- [x] Produce rational metric/RHS/dust fixtures checked by Lean's kernel and consumed by CPU and CUDA tests. Include negative `l`, both throats, central surface, exterior points, C=0, and nondefault rational parameters. Use squared quantities for exact rational cases when square roots are inconvenient.
- [x] Run the existing Lean build, axiom audit, kernel replay and verification checks. Do not introduce `sorry`, `admit`, new unjustified axioms or loosen the audit just to pass CI. *Done: `lake build` of all 3057 modules, axiom audit (5425 declarations, standard axioms only) and the full `check.py --replay` (44 min) pass.*
- [x] Distinguish exact-real proofs, checked fixtures, floating-point diagnostics and actual numerical certificates in documentation. Do not assert that existing certified Kerr solvers or proofs automatically certify the new wormhole integrator, compiler, entire trajectory, finite-distance sky error or GPU images.

## 9. Phase 7 — tests and acceptance criteria

### 9.1 Required automated tests

| Test | Acceptance condition |
|---|---|
| Metric fixtures | Match §2.2 in f64 to approximately `1e-12` relative/absolute for moderate values; f32 tolerance justified by rounding |
| Geometry reduction | C=0 reproduces Ellis equations, classifications, dust and original image behaviour; preserve existing regression thresholds |
| Positivity and asymptotics | All validated profiles have finite positive Q over the tested domain; verify `R/abs(l)→1`; analytical proof accompanies sampling |
| Derivatives | Analytic Q' and Q'' agree with independent f64 finite differences or symbolic fixtures over representative noncritical points; use scale-aware tolerances |
| Extrema | Cases C<σ², C=σ² and C>σ²; both signs and values at extrema agree with analytic predictions |
| Invalid inputs | Reject nonfinite values, zero/negative widths/radii, negative expansion, invalid camera frame, overflow and inconsistent initial null data |
| Radial crossing | b=0 crosses both throats in either direction; p stays ±1, φ stays 0, and affine length equals radial proper-distance difference |
| Exterior transmission | Default a=σ=4, C=64, camera l=12, inward b=0,4,7.2,7.992 all escape negative end (or unresolved only in a separately justified conservative near-critical band) |
| Exterior reflection | Same camera, inward b=8.008,8.4,9,11 all escape positive end, with no forbidden interval crossing |
| Critical cases | b=8 and b=√80, perturbations on each side, near-degenerate profile; classify as appropriate, never fabricate a horizon or force an escape |
| Interior confinement | l=0, b=8.4, p=±sqrt(1-b²/80) remain in the bounded allowed interval; explicit trapped classification |
| Stable light ring | l=0, b²=80, p=0: circular orbit; small radial perturbations tested with admissible null initial data and b slightly below √80 |
| Symmetry | Reflect initial `(l,p)` to `(-l,-p)`; end signs and final radial state reflect, angle and dust-free affine path agree |
| Scale invariance | Scale all lengths by s and C by s²; angular path and ray classification agree, affine duration scales by s |
| Null residual | Maximum accepted-step residual ≤1e-4 for supported profiles, with tighter local thresholds where required; report failures |
| Angular accuracy | Against independent f64 oracle: target ≤1e-3 rad for regular test rays, with a documented critical exclusion band and cutoff error budget |
| Affine-time accuracy | Target relative error ≤1e-3 for regular reference rays; specify whether comparison is at identical finite cutoff or infinity |
| GPU parity | Actual CUDA classifications match CPU/reference outside explicitly justified unresolved bands; direction error within agreed angular budget, no NaN/Inf on classified outputs |
| Camera | Finite orthonormal frames at l=0 and both throats; continuous traversal; no accidental sky swap or camera flip |
| Dust | Conservation error ≤2e-5 on the original fixtures or a separately justified tolerance for new profiles; retarded intensity agrees with independent reference to ≤1e-3 relative plus reasonable absolute tolerance |
| Accumulation | Geometry/camera/dust/diagnostic changes reset once; idle and inactive simulation updates do not reset |
| GPU image | Two solid distinctive skies: pixel classification follows critical cone; no NaNs; verify both exteriors and interior diagnostic regions |
| Existing modes | All pre-existing CPU, rendering, verification and supported GPU tests remain passing |

These numerical values are **initial engineering targets**, not measured performance or formal whole-trajectory error bounds. If a target is unreasonable for the supported f32 domain, quantify the error, improve the method or narrow the documented supported domain; do not silently relax a test. Exact critical equality with irrational values must be handled with tolerance-aware test initialisation rather than impossible f32 equality assumptions.

For reference cases, choose `p` from the null constraint, using the intended initial radial direction. Do not set `b>R(l_camera)` and expect an admissible null ray. For a scale/near-degeneracy sweep, include varied camera positions, impact ratios, and signed directions. Property-based tests should use deterministic seeds and report failing inputs.

### 9.2 Performance and profiling

- [x] Record baseline and after-change results on the same GPU, driver, resolution, render scale, iteration limit and camera configuration. Use release builds and stable clocks/warmup. The target system includes an RTX 4090, but no performance claims should be made until benchmarked on actual hardware. *Done: same RTX 4090 and driver, same-process A/B with `PINNED_PTX`.*
- [x] Benchmark original Ellis, original Kerr (single and binary), default double throat exterior, both throat close-ups, interior cavity, dust off/on, diagnostics off/on and optional N-throat scenes. Include the GPU-only trace time and end-to-end frame time separately. *Done, apart from a separate Kerr run: the Kerr and Ellis kernels are instruction-identical across the multi-throat commit.*
- [x] Report median and p95 frame time, rays/s, mean/p95 ray steps, unresolved/critical/trapped fractions, null violations, register pressure/occupancy where tools allow, and maximum observed angular/affine error. Note shader compilation and texture upload separately where relevant. *Done, except occupancy beyond register counts.*
- [x] Initial regression budget: no more than 5% median GPU trace-time regression in original Ellis and Kerr modes on matched baseline runs, allowing measurement uncertainty. For new double-throat exterior scenes, target no more than 2× the legacy Ellis per-ray cost on comparable noncritical cases; prioritise correctness for critical and trapped rays. Explain any unavoidable overhead with data rather than inventing FPS. *Ellis/Kerr: no regression. Double throat 1.93–2.30× Ellis, over the 2× target in some runs; the overhead is explained with step statistics.*
- [x] Keep per-pixel allocation at zero, avoid repeated host-to-device uploads for unchanged geometry, and use compact descriptors. Precompute extrema and coefficients once per geometry change. Measure whether replacing divisions with a shared reciprocal, specialisation of Ellis or adaptive step sizing actually helps; preserve numerical checks. *Done: descriptor uploaded on change, no per-pixel allocation, one reciprocal per bump; adaptive step measured (see 199).*
- [x] Avoid integrating known confined vacuum rays for thousands of pointless steps when analytical classification suffices; keep separate diagnostic and radiative-transfer requirements. Do not remove validity checks to improve frame rate. Consider warp divergence and use per-mode dispatch only if measured benefit warrants it.
- [x] Update `RENDERING_PERFORMANCE.md` with reproducible commands, scene parameters, hardware, actual timings and accuracy trade-offs. Use the repository's existing profiling path if practical; add a dedicated wormhole profile if not.

### 9.3 Build and verification gate

Follow actual repository commands in `CONTRIBUTING.md` and CI. Typical checks to adapt to the project:

```powershell
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release
```

- [x] Run existing ignored GPU tests using their documented filters and environment, plus new wormhole test kernels and render smoke tests. Do not assume `cargo test` runs ignored CUDA tests. *Done: ignored GPU suite, wormhole kernels and render smoke tests, also with `--features optix`.*
- [x] Regenerate/check PTX, verify the source fingerprint and run the real CUDA renderer. If OptiX SDK is available, build/test optional `optix` feature as documented; otherwise record the blocker. *Done: PTX regenerated and fingerprint test passing; OptiX build tested.*
- [x] Run Lean verification and fixture regeneration/checking using documented commands. Run existing Python numerical verification and lint tasks where the repo requires them. *Done: Lean build, fixtures and replay as above; `python -m unittest discover -s verification` passes (8 tests, with requirements-data.txt).*
- [x] Inspect saved images and compare against baseline or diagnostic expectations. Numerical tests are necessary but not sufficient to prove sky orientation and UI continuity.

## 10. Phase 8 — configurable N-throat and asymmetry (P2)

Only proceed after the symmetric rational double-throat implementation passes. An initial extension can use an analytic sum of shifted rational bumps:

```text
Q(l) = l² + a² + Σ_j C_j σ_j² / [σ_j² + (l-d_j)²]
Q'/2 = l - Σ_j C_j σ_j² (l-d_j) / [σ_j²+(l-d_j)²]²
```

All `C_j≥0`, `σ_j>0`; `d_j` is the signed centre of a bump. This remains positive and asymptotically flat for finitely many bounded terms. It does **not** guarantee that each bump creates a pair of extrema, nor that the number of throats equals the number of bumps plus one. Never expose an arbitrary requested N as the actual throat count without validating the resulting profile.

- [x] Initially constrain the number and magnitude of bumps, spacing, widths and supported throat count. Prefer prevalidated presets for 1, 2, 3, 4 and 5 throats; include an asymmetric double-throat example with different critical impacts.
- [x] Implement robust host root isolation for `Q'(l)=0` within a justified finite interval, including detection of repeated/near-degenerate roots. Use interval methods, polynomial isolation of the rational derivative with positive denominators, or an equivalent demonstrably reliable method. Simple fixed-grid sign-change sampling is insufficient because it can miss close/repeated roots.
- [x] Prove or conservatively bound the sign of Q' beyond the search domain (for example using analytic bounds on the individual rational derivative terms). Sort extrema, classify their signs and precompute all monotone intervals and critical impacts. Confirm ordinary minima/maxima alternate. Reject or mark unresolved geometries whose root structure cannot be established safely.
- [x] Extend the allowed-component classification, step limits, far boundary and critical bands to every validated extremum. For asymmetric throats, rays may cross the wider throat, reflect at the narrower one and escape back to the original end; test those outcomes and unequal critical impact magnitudes.
- [x] Use a small bounded uniform array for the coefficients and host-computed extrema. Specialise one-bump and legacy modes if profiling justifies it; do not impose an O(N) evaluation on existing Kerr or Ellis hot paths.
- [x] Update UI to display actual validated throat count and individual locations/radii. Provide presets, not an unrestricted topology editor as the first version. Add independent f64 tests, GPU parity, formal obligations and performance scaling measurements for each supported geometry. *Done: presets to five throats, validated counts and radii in the panel, f64 references, GPU parity, per-preset benchmarks; N-bump extrema are numerically validated, not proved (multi-throat.md).*
- [ ] Alternatively implement a published analytic family with a guaranteed throat count, after independently deriving and validating its metric, derivatives, parameter conditions and physical limitations. Record the source and explain any departure from the rational-bump model. Do not substitute a published metric without documenting how it differs from the required double-throat baseline. *Not pursued: the rational-bump chain of the previous item was used instead.*

## 11. Future research — true multi-mouth and rotating wormholes (P3, not part of this task)

A branching topology with three or more asymptotic regions cannot be represented by a single `l ∈ R` and one spherical areal-radius function. It needs a new geometry model: multiple coordinate charts or a mesh/atlas with physically specified transitions, a metric and derivatives per chart, general Hamiltonian ray state, covector transformation via the transition Jacobian, continuous affine/time evolution, and robust ray crossing/topological consistency tests. A network of glued approximate wormhole patches can be an illustrative model, but matching conditions, stress-energy at junctions and any approximation must be explicit. A graph of portal connections is not by itself a GR solution.

A rotating wormhole typically breaks spherical symmetry and invalidates the fixed orbital plane reduction; treat it as a separate axisymmetric/general geodesic project. Do not reuse Kerr horizon capture, separated Carter constants, or accretion disk prescriptions without deriving them for the selected metric.

## 12. Scientific references and source boundaries

1. O. James, E. von Tunzelmann, P. Franklin, K. S. Thorne (2015), *Visualizing Interstellar's Wormhole*, https://arxiv.org/abs/1502.03809 — camera-frame ray tracing, proper radial coordinate and two asymptotic skies. The repository's Ellis implementation cites equations (1), (2), (13) and (16).
2. *Field Sources for Wormholes With Multiple Throats/Anti-throats*, https://arxiv.org/abs/2412.05236 — geometries and possible stress-energy sources; some configurations may include horizons. Not the source of the custom rational profile in §2.2.
3. *Wormholes Threaded by Chiral Fields*, https://arxiv.org/abs/1302.5560 — examples of double-throat formation with a central expanded region in a matter-supported model.
4. *Two-throat asymptotically flat wormholes*, https://doi.org/10.1140/epjc/s10052-026-15704-1 — candidate research for a subsequent published two-throat metric.
5. *Traversable wormholes and light rings*, https://doi.org/10.1103/PhysRevD.109.124065 — broader light-ring analysis; do not conflate radial light-ring stability with spacetime stability.
6. *Exact ultrastatic multi-throat wormholes: Geometry, energy conditions, and optical cavities*, https://arxiv.org/abs/2611.24965 — recent preprint candidate for a later guaranteed-count family; review its assumptions and derivations before using it.
7. *Wormhole Shadows*, https://arxiv.org/abs/1704.07065 — existing repository reference for the test-dust model and null rays in Ellis geometry.
8. *Multi-mouth traversable wormholes*, https://doi.org/10.1007/JHEP05(2021)032 — a distinct multi-mouth problem, not solved by adding extrema to Q.

The literature motivates the model and future directions. The required rational profile and initial engineering thresholds are design choices in this specification, not values or equations attributed to those papers. Verify each paper's metric, coordinate and matter assumptions directly before implementing an additional published solution.

Repository references: [Ellis solver](https://github.com/gregorycarnegie/black_hole/blob/main/src/ellis.rs), [CUDA kernels](https://github.com/gregorycarnegie/black_hole/blob/main/tools/cuda/kernels.rs), [pipeline](https://github.com/gregorycarnegie/black_hole/blob/main/src/compute/pipeline.rs), [camera/view controls](https://github.com/gregorycarnegie/black_hole/blob/main/src/bridge.rs), [verification notes](https://github.com/gregorycarnegie/black_hole/blob/main/verification/ellis.md), [performance notes](https://github.com/gregorycarnegie/black_hole/blob/main/RENDERING_PERFORMANCE.md).

## 13. Definition of done and final handover

- [x] A user can select Ellis or double-throat mode and move the camera continuously from either exterior through both throats.
- [x] Geometry controls report the correct extrema, radii and critical impacts; the default matches the analytical example.
- [x] Actual GPU rays integrate the specified metric and correctly select the asymptotic sky, reflect, or receive explicit confined/unresolved status.
- [x] Retarded dust emission works in validated cases, and finite-history or unsupported confined emission is honestly identified.
- [x] Existing black-hole, Ellis, Einstein–Rosen, skybox, temporal accumulation and optional OptiX behaviour remain intact within verified regression coverage. *Done: the full CPU, GPU and Python suites pass, and the Ellis/Kerr kernels are unchanged.*
- [x] CPU/GPU/Lean tests, independent reference results, updated PTX, documentation and benchmark evidence are present; any unavailable hardware or tools are clearly identified.
- [x] The N-throat milestone is separately marked complete only when extrema validation, distinct profiles, classification, tests and performance evidence are delivered. Do not claim that multi-mouth topology or rotating wormholes have been implemented unless a separate project completes them. *Met: the N-throat work is documented as rational-bump chains only.*

Final implementation report should include:

1. Summary of changes and architectural decisions.
2. File-by-file list and any deviations from this specification, with rationale.
3. Exact commands executed, pass/fail/skip counts and reasons for skipped tests.
4. Benchmark and numerical-accuracy comparison against baseline, including unresolved fractions.
5. Screenshots or paths to rendered examples, plus instructions for controls and reproducing results.
6. Remaining risks, unsupported geometries, outstanding checkboxes and recommended next milestone.

**Do not stop at a plan or mock-up when implementing this file. Deliver working code, tests and verified evidence in the repository.**
