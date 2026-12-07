# Advanced wormholes — implementation specification

**Repository:** [gregorycarnegie/black_hole](https://github.com/gregorycarnegie/black_hole)  
**Baseline inspected:** `3d76e8b270ebaae23453e3fa9bfff78381812881` (main, 6 December 2026 research session).  
**Audience:** coding LLM / Rust, CUDA and Lean contributor.  
**Status:** Fresh, standalone implementation specification prepared from repository inspection and a renewed literature review after a failed research-panel download; not a byte-for-byte export of that report. No code has been changed or executed. Numerical targets below are proposed acceptance gates, not measured results.

## 0. Mission and operating rules

Implement advanced traversable wormhole visualization on top of the existing multi-throat work. First deliver stationary rotating wormholes with correct frame dragging, then spatially distinct mouths and a traversable network of regions. Combine them only after both foundations are independently verified. Preserve the existing Kerr, binary, Ellis, multi-throat, and nontraversable Einstein–Rosen modes. Preserve real-time GPU rendering and the distinction between exact-real proofs, finite-precision validation, and physical validity.

- [x] Read this whole document, `CONTRIBUTING.md`, `MULTI_THROAT_WORMHOLE_IMPLEMENTATION.md`, `verification/multi-throat.md` (if present), and verification policy. Inspect `git status`, actual HEAD, and current code; reconcile any changes since the inspected baseline before editing. Do not overwrite user work. Done (M0–M5): baseline HEAD 3d76e8b; all advanced work is additive and left uncommitted for review.
- [ ] Establish baseline tests, deterministic images, and GPU timings before changes. Record GPU, driver, build flags, scene parameters and commit. Keep an old PTX baseline if supported. Partial (M6): no baseline was recorded before M1. Recovered afterwards: per-kernel PTX at 3d76e8b vs now is instruction-identical for all 71 existing kernels and functions, and a same-run whole-frame A/B against a 3d76e8b build is in `RENDERING_PERFORMANCE.md` (Advanced wormholes). No deterministic baseline images were kept.
- [x] Implement each mandatory phase in order, with tests and documentation, not just stubs. Do not mark work complete because code compiles. Report commands, results, unsupported cases, and outstanding obligations. Never invent measurements, papers, Lean proofs, or GPU test success. Done (M1–M5) in order; commands, results and limits are in `verification/rotating-wormhole.md`, `verification/network.md` and `RENDERING_PERFORMANCE.md` (Advanced wormholes).
- [x] Do not replace specialized spherical or Kerr solvers with a slower universal solver merely to share abstractions. Prefer small, statically selected model-specific kernels and shared mathematical primitives. Keep OptiX optional. Done: new kernels `bh_rotating_wormhole` and `bh_wormhole_network`; existing kernels unchanged (PTX identical); j = 0 dispatches `bh_multi_throat`; OptiX untouched.
- [x] Units: `G=c=1`, lengths and times in scene units; angular momentum has units of length when energy is normalized to 1. Use signature `(-,+,+,+)`. Explicitly document past-directed ray convention and observer normalization. Avoid calling a dimensionless frame-dragging parameter Kerr spin. Done: conventions stated in `verification/rotating-wormhole.md` (past-directed rays, Eulerian camera energy 1, j not a Kerr spin) and `verification/network.md` (unit energy at the camera).

## 1. Existing architecture and new boundaries

At the inspected baseline README describes Rust 2024, Bevy 0.20.1, CUDA PTX (sm_80), and optional OptiX. The existing multi-throat mode already supports two to five throats, bounded cavities, signed proper distance camera, analytic classification of allowed radial intervals, evolving dust, and Lean-checked equations. It is still a *two-ended*, spherically symmetric manifold, not a multi-mouth network.

| Existing file | Current role / integration |
|---|---|
| `src/wormhole.rs` | Host-side `Profile`, rational bumps, validation, presets, extrema, GPU descriptor. Keep as spherical implementation. Reuse `Q` evaluator/validation for rotating baseline. |
| `src/wormhole/shared.rs` | Allocation-free CPU/CUDA shared code, `Geometry` (240-byte `repr(C)`), `MAX_BUMPS=4`, `MAX_EXTREMA=9`, `[l,p,phi]` integrator and status codes. Do not silently change its ABI or apply spherical classification to rotating rays. |
| `src/wormhole/reference.rs`, `src/wormhole/tests.rs` | Existing CPU reference and tests. Extend independent reference strategy, not just copy production equations. |
| `src/throats.rs` | Signed-l `Observer` with orthonormal local frame, UI presets, motion. Reuse concepts, not Cartesian radius assumptions. |
| `src/bridge.rs`, `src/camera.rs`, `src/controller.rs`, `src/ui.rs`, `src/main.rs`, `src/lib.rs` | Mode lifecycle, controls, camera, resources and registration. Add modes and isolate mode-specific state. |
| `src/compute/mod.rs`, `pipeline.rs`, `accumulate.rs` | Resource extraction, camera uniforms, geometry upload, kernel dispatch, texture accumulation. Add explicit model tags and scene revisions. |
| `src/compute/cuda.rs`, `tools/cuda/kernels.rs`, `tools/cuda/build.py`, `tools/cuda/oxide/` | Kernel symbols, shared includes, PTX source fingerprint, shader build, driver launch. Existing `bh_multi_throat` and `bh_test_multi_throat` remain valid. |
| `src/compute/optix.rs`, `tools/optix/programs.rs` | Optional swarm acceleration; do not assume RT cores can solve geodesic ODEs. |
| `src/certified/*`, `src/separated/*` | Existing validated and separated Kerr algorithms, not automatically valid for new metrics. Reuse generic math only with explicit hypotheses. |
| `tests/common/wormhole.rs`, `tests/numerical.rs`, `tests/rendering.rs` | Add CPU/GPU parity, fixtures, image regression, integration cases. |
| `verification/BlackHole/MultiThroat.lean`, `Ellis.lean`, `ADM.lean`, `Hamiltonian.lean`, `Frames.lean`, `RayEvents.lean`, `RayCertificate.lean` | Reuse appropriate general lemmas; add model-specific proofs. |
| `verification/OBLIGATIONS.md`, `TARGETS.md`, `RESULTS.md`, `check.py`, `Audit.lean`, `BlackHole.lean` | Track proof scopes, tests, fixtures, audits. Follow actual CI configuration. |

Proposed new paths (adapt to repository style): `src/wormhole/rotating/{mod,shared,reference,tests}.rs`, `src/wormhole/network/{mod,shared,reference,tests}.rs`, `src/advanced_wormholes.rs`, `verification/BlackHole/RotatingWormhole.lean`, `verification/BlackHole/MouthJunction.lean`, `verification/rotating-wormhole.md`, `verification/multi-mouth.md`. Prefer smaller modules if these become large. Proposed names are not claims that those files already exist.

## 2. Scientific model hierarchy

| Priority | Model | Status / limitations |
|---|---|---|
| P1 | Rotating rational-profile wormhole | Prescribed smooth stationary Lorentzian metric, Teo-inspired; not claimed to solve a specified matter model. |
| P2 | Multiple paired spherical mouths | Explicit cut-and-paste thin-shell spacetime: flat vacuum interiors of charts (outside removed balls), stress-energy at junctions. Not a smooth branched throat. |
| P3 | Smooth collar network | Prescribed ultrastatic geometry with nonoverlapping matching collars; stress-energy implied by curvature, not evolved. |
| P4 | Combined rotating multi-mouth | Prescribed matched rotating collars, only if junction continuity and time orientation are established. |
| Research/stretch | Numerical rotating Ellis solutions, Kerr-like wormholes, genuine multi-mouth semiclassical solution | Separate datasets/equations and physical assumptions; no false equivalence with P1/P2. |

A throat is a minimal-area cross-section; a mouth is an opening in an exterior region. Serial extrema of Q do not add asymptotic regions. A graph with ordinary pairwise handles may connect three or more regions, or two mouths in the same universe, but is not automatically the specific three-mouth semiclassical geometry in reference [5]. Never sum wormhole metrics as a shortcut to topology. No time-shifted or moving mouths in the mandatory network baseline. No claims of astrophysical existence, physical stability, or ordinary matter support.

## 3. Phase 1 — rotating wormhole (mandatory)

### 3.1 Metric and parameter choices

Use a simple regular Teo-inspired subset, initially with unit lapse and spherical spatial slices:

```text
Q(l) = l² + a² + sum_j C_j sigma_j²/(sigma_j²+(l-d_j)²)
R(l) = sqrt(Q(l))
omega(l) = 2 Jspin / Q(l)^(3/2)
Jspin = j a²                         # j dimensionless; Jspin length²
S = Q sin²(theta)
ds² = -N² dt² + dl² + Q dtheta² + S (dphi - omega dt)²
N=1 for the first implementation.
```

`Q` is the already implemented host-validated geometry; keep `a>0` and `C_j>=0`. `omega` has inverse-length units, and decays as `|l|^-3`. Set `j=0` to recover exactly the prescribed static model; with zero bumps also recover Ellis. `g_tt=-N²+S omega²`, `g_tphi=-S omega`, `g_phiphi=S`, `g_ll=1`, `g_thetatheta=Q`. Determinant in the polar chart is `-N² Q² sin²(theta)`; zeros on the axis are coordinate degeneracy. Inverse: `g^tt=-1/N²`, `g^tphi=-omega/N²`, `g^phiphi=1/S-omega²/N²`, `g^ll=1`, `g^thetatheta=1/Q`. The negative inverse time coefficient supplies a global time function for the prescribed topology with no time identifications. An ergoregion is `g_tt>0`, not a horizon. Do not use Kerr horizon/excision logic.

For the default `a=4`, zero bumps and `j=0.2`, omega at the throat is `0.1` in inverse scene lengths; equatorial `g_tt=-0.84`. With `j=0.6`, equatorial `g_tt=0.44` at l=0. Default UI range `j in [-0.45,0.45]`; optional explicitly labeled ergoregion toggle extends to `|j|<=0.8` after tests. More generally `sqrt(S)|omega|=2|Jspin|sin(theta)/Q`; for positive bumps, `Q>=a²`, so `|j|<0.5` excludes ergoregions everywhere. Use f64 host validation and f32 representability checks. Do not treat `j` as a measured mass-normalized spin.

### 3.2 Hamiltonian and signs

Choose past-directed covector `p_t` positive for unit-energy observer at rest at infinity, and evolve increasing affine parameter towards emission. Define `L=p_phi`, `u=p_t+omega L`. With arbitrary radial lapse `N(l)>0` (optional later):

```text
H = 1/2 [p_l² + p_theta²/Q + L²/S - u²/N²] = 0
 t' = -u/N²
 l' = p_l
 theta' = p_theta/Q
 phi' = L/S - omega u/N²
 p_l' = (p_theta²+L²/sin²(theta)) Q'/(2 Q²)
        + u omega' L/N² - u² N'/N³
 p_theta' = L² cos(theta)/(Q sin³(theta))
 p_t' = 0 ; L' = 0
 omega' = -(3/2) omega Q'/Q
```

These derivatives assume `Q,N,omega` depend only on l; never use them for a generic theta-dependent Teo metric. For future-directed tangent the measured positive energy is `-g(U,k)`; for the past-directed tangent `k` used here it is `g(U,k)`. For the Eulerian observer `e0=(partial_t+omega partial_phi)/N`, `g(e0,k)=u/N>0`. Future-directed photon in transfer calculations is `-k`. Maintain `p_t` and `L` exactly as constants where possible. Keep affine time and coordinate emission time separately; in rotation `t_emit=t_obs+integral t' dλ` is not generally `t_obs-λ`.

### 3.3 Pole-safe production formulation (preferred)

Avoid evaluating `1/sin(theta)` near polar rays. Represent the angular position by a unit Cartesian vector `n` on S² and angular momentum vector `A` tangent to the sphere (`n·A=0`), with `L=A·z` for normalized rotation axis z. In the unit sphere canonical embedding, `A=n×pi` and `pi=A×n`. Define

```text
H = 1/2 [p_l² + |A|²/Q - u²/N²]
u = p_t + omega (A·z)
B = A/Q - omega u z/N²
t' = -u/N²
l' = p_l
p_l' = |A|² Q'/(2 Q²) + u omega' L/N² - u² N'/N³
n' = B × n
A' = B × A
```

`|A|²`, `L`, `p_t`, `n·n` and `n·A` are exact invariants. This follows from the angular momentum Poisson algebra on the cotangent bundle of S². Check the RHS against an independent polar-coordinate implementation away from the poles. A zero angular momentum ray still undergoes coordinate frame dragging (`B=-omega u z/N²`), an essential regression test. Do not blindly normalize `n`/project `A` after each step to hide large integration errors; check pre-projection residuals, use bounded corrections with recorded magnitude or reject the step. Use `A=0` as a valid case. For arbitrary spin axis, transform z consistently, including scene camera and sky orientation.

### 3.4 Camera initialization, stepping and classification

Eulerian tetrad consists of `e0`, `e_l=partial_l` and two orthonormal angular basis vectors scaled by `1/R`. For a past ray in local spatial direction `(d_l,d_ang)` of unit norm and local measured energy `epsilon>0`:

```text
p_l = epsilon d_l
A = epsilon R (n × d_ang)   # d_ang is a unit-sphere tangent vector, not necessarily unit length
p_t = N epsilon - omega L
k = -epsilon e0 + epsilon d_l e_l + angular contribution
```

`p_t` can be negative inside an ergoregion; do not reject it merely on sign. Require `u/N>0`. Validate camera frame at l=0, at both poles, for reversed spin and arbitrary viewing directions. Use current signed-l observer concept, not `cam.pos.length()` to recover l. Keep free radial movement and orbit/look controls. A ZAMO-like camera may rotate in coordinate phi while at fixed local position; distinguish an instantaneous observer from an evolved worldline.

The rotating radial allowed function is `F(l)=u²/N²-|A|²/Q`. A root `F=0` is a candidate turning point; its derivative and allowed interval determine possible trapping. A circular orbit requires `F=F'=0`. The old `Q=b²` classifier is valid only at zero rotation and with normalized energy, not in general. Use reference root isolation (interval or conservative bracketed search) on the supported parameter domain. Sampled roots alone do not prove no roots were missed. Until certified, return `UNRESOLVED_CRITICAL`, `UNRESOLVED_NUMERICAL`, or `UNRESOLVED_BUDGET` instead of `TRAPPED`. `TRAPPED` requires an isolated bounded connected component and verified barriers, not repeated step count. Outgoing sky escape requires `|l|>=escape` plus outward radial velocity and a justified far-field bound (or convergence to a larger cutoff). Map angular direction from asymptotic tangent, not just position n; compare with longer integration.

- [x] Implement f64 reference with independent polar RHS (away from poles), analytic conservation checks and adaptive solver. Record tolerances and sample convergence at half tolerance. Done (M1): Dormand–Prince (n, A, l, p, t) reference at tolerance 1e-12, polar-chart equations and first-integral quadrature agree to 1.1e-11. At half tolerance (5e-13) 60 rays keep their end and turns and 57 escaped rays move by ≤ 6.6e-12 rad and 3.7e-13 in time (`reference_converges_at_half_tolerance`).
- [ ] Implement shared f32 allocation-free RHS and stepper; reuse the existing DP5(4) error controller/tableau if suitable or implement a dedicated embedded DP5(4) for the pole-free state. RK4 may serve as reference baseline, not default if convergence inadequate. Use rejection on invalid stages, scaled local error, invariant drift; step caps from `Q`, feature scale and angular advance. Bound retries, affine length and steps. Track null residual normalized by the sum of absolute Hamiltonian terms, not just a small unscaled number. Partial (M2): shared allocation-free RHS with the multi-throat fixed-step RK4 and scaled null residual; no embedded DP5(4). Accuracy is gated by tests (A5) instead.
- [x] Introduce explicit status/diagnostics: escaped end, certified trapped, critical/unresolved, budget, numerical, invalid; include steps, turns, affine, coordinate time, conservation drift and emission. No horizon status for this metric unless supported by a future distinct model. Done (M2): escaped end, trapped, critical, budget, numerical, invalid; `Trace` reports steps, turns, affine length, time and the null error. Emission does not apply (vacuum view).
- [x] Add two sky end selection, signed-l camera, spin control, spin reversal, optional ergoregion overlay, outcome/iteration view. Reset temporal history on spin, geometry, camera, sky, time, diagnostic and model changes. Keep existing modes untouched. Done (M2): two skies, signed-l camera, `A`/`S`/`C` spin controls, spin reversal, outcome view; history reset on spin is tested (`rotating_spin_changes_reset_accumulation`). No ergoregion overlay: the admitted domain |j| ≤ 0.45 has none.
- [x] Use `j=0` fast-path dispatch to old solver when semantics match, or demonstrate no measurable regression in old kernels. Avoid adding variable branches to all Kerr pixels. Done (M2): j = 0 dispatches the unchanged `bh_multi_throat`.

### 3.5 Transfer and polarization

Start with vacuum HDR rendering. If dust enabled, derive a valid prescribed emitter velocity and density before porting static pulse. For N=1, radial constant `v` relative to Eulerian observers and `U=gamma(e0+v e_l)` is a normalized timelike congruence. Axisymmetric density `n_d=A0/[Q(1+((l-vt-l0)/w)^2)^2]` obeys continuity because `sqrt(-g)=Q sin(theta)` and the azimuthal derivative vanishes. This is a *continuity* result; a rotating flow is not automatically pressureless geodesic dust. Verify `U^nu ∇_nu U^mu=0` or label forced test flow and do not claim pressureless Euler. For past-directed k, `nu_em=g(U,k)=gamma(u+v p_l)` (N=1); require positivity and sample at integrated retarded t. Match the static dust limit and existing radiative model.

For polarization, implement parallel transport `f'^mu=-Γ^mu_ab k^a f^b` (or equivalent tetrad connection), metric norm and transverse checks, observer gauge and handed screen. Derive Christoffel from metric derivatives or verify independent AD reference. Existing Kerr plasma prescriptions do not directly apply. Until transport is validated, disable unsupported Stokes controls explicitly, not fake polarization. Do not use Euclidean direction rotation as a replacement for parallel transport.

### 3.6 Independent rotating benchmarks and published comparison

For the N=1, radial-only omega model, |A|² is an extra conserved quantity. Define K=|A|², L=A·z, P=p_t. Derive independent quadrature on monotone radial legs: p_l=±sqrt(F), dt/dl=-u/(N² p_l), and integrate two commuting rotations. First rotate n about the initial A axis by integral sqrt(K)/(Q p_l) dl; then rotate both n and A about z by integral -omega u/(N² p_l) dl. This follows by using a frame rotating about z. Treat K=0 without normalizing A. For turning points split the integral and use l=l_turn±y² to remove the simple square-root singularity; reject critical/double roots rather than forcing a quadrature. This supplies an oracle independent of the production time integrator. Compare retarded t as well as direction.

- [x] For zero bumps, a=4, l=12, use static radial camera, compare j=0 rays to existing Ellis on both ends; for nonzero bumps compare to the spherical reference. Normalize measured energy consistently. Done (M2): A6 in `verification/rotating-wormhole.md`.
- [x] For a=4, j=±0.2, compare corresponding rays mirrored across a plane containing z (L changes sign). Match end, time, radial trajectory and mirrored sky direction. Test exact-axis and near-axis orientations without singular denominators. Done (M2): A6 spin reversal = mirror through the axis to 1e-5; polar and axial rays in A3.
- [x] For L=K=0, N=1 and p_t=1, an initially inward radial ray has p_l=-1, t=t0-λ. At zero bumps, angular frame-dragging phase for l decreasing from l0 to l1 is `2 Jspin/a² * [l1/sqrt(l1²+a²) - l0/sqrt(l0²+a²)]`. Test with n perpendicular to z, and with n parallel to z (no observable change). This is an analytic reference, not an assumption that all radial local camera rays behave this way for arbitrary lapse. Done (M2): radial frame dragging against the closed form, 1e-9 (f64) and 1e-5 (f32).
- [ ] For genuine nonseparable Teo models later, compare independently computed radial and throat critical curves against published figures after matching exact functions, observer distance, viewing inclination and impact conventions [1,3,4]. Do not assert a match between the prescribed rational model and a different paper's metric.

## 4. Phase 2 — multi-mouth thin-shell network (mandatory)

### 4.1 Definition and topology

Implement an actual region graph with geometrical junctions. A finite collection of exterior charts is not a collection of independent textured spheres: rays must travel continuously through a chart, enter the earliest mouth along their path, cross the identified boundary, and continue to interact with other mouths. A simple, mathematically transparent starting point is a cut-and-paste construction using static Minkowski exteriors with disjoint open balls removed. Pair boundary spheres of equal radius by isometries. The junction metric is continuous in shell-normal coordinates, not necessarily differentiable; it is a thin-shell spacetime supported by distributional stress-energy. The bulk is flat. This yields physical-model ray propagation on a prescribed shell geometry rather than lensing in a globally smooth vacuum solution. A mouth crossing is instantaneous in common coordinate time because the shell is the entire throat, not a finite-length tunnel. Curvature-induced optical effects from smooth throats arrive in Phase 3. Label this mode `Thin-shell network`, not `exact multi-mouth quantum wormhole`.

Define chart `r` as `R³ \ union_i B(c_i,a_i)` with `ds²=-dt²+dX²`. For every pair A,B, require same a>0, same common time t, and unit-sphere isometry n_B=O_AB n_A, where O is orthogonal, O_BA=O_AB^T. For an oriented spatial manifold require det(O)=-1 (reversing boundary orientation; the complete normal-flip map has det +1). Use explicit orthogonal matrices or unit quaternion plus fixed reflection. Do not use an unvalidated arbitrary 3×3 matrix. Nonorientable cases are out of scope. Paired mouths may be in one chart or different charts; never pair a mouth with itself. Each mouth has exactly one partner. A chart can have multiple mouths. A connected component can have multiple asymptotic ends. Different pairings may realize different topology even if the number of ends is the same. Emparan et al. [5] discuss a genuinely branching three-mouth construction and distinguish it from a three-pair network; this plan implements networks, not their semiclassical stress-energy solution.

At a spherical shell, the induced metric is `-dt²+a² dΩ²` on each side. For two flat exteriors and a static radius, the Israel junction conditions give surface energy density `σ=-1/(2π a)` and transverse surface pressure `P=1/(4π a)` in G=c=1, for the standard thin-shell convention [6,7]. Verify signs using a consistent common-normal convention (outward normals in the two charts point in opposite signed-normal directions). These are surface quantities, not volume densities. Exotic matter is required. Do not make claims about stability or actual construction; the shell geometry is fixed. At a chart collision or overlapping mouths, the manifold definition fails, so reject invalid descriptors before upload.

### 4.2 Data model and GPU ABI

Suggested host types (not final source; adapt to project conventions):

```rust
struct RegionId(u32);
struct MouthId(u32);
struct Region { id: RegionId, sky: SkyId, mouths: Vec<MouthId> }
struct Mouth {
    id: MouthId,
    region: RegionId,
    partner: MouthId,
    center: [f64; 3],
    radius: f64,
    // maps global angular normal in source chart to destination chart
    orientation: [[f64; 3]; 3],
}
struct Network { regions: Vec<Region>, mouths: Vec<Mouth> }
```

- [x] Separate editable descriptors from validated descriptors, as `Profile` and `Validated` do. Build and validate ID→index lookup once on CPU. Use indexed contiguous arrays on GPU with fixed capacities or checked offsets/counts. Start at 8 regions / 16 mouths / 32 crossings per ray; make supported caps explicit and report any rejected scene. No recursion, pointer chasing or heap allocation in device code.
- [x] Validate finite coordinates, positive radii, supported coordinate range, nonoverlap `|c_i-c_j|>a_i+a_j+margin` for each chart, f32 representability including the separation margin, pair radius equality, reciprocity, orthogonality, determinant, region membership, finite sky data and camera domain. Canonicalize pair data so independent rounding cannot make the inverse inconsistent. Ensure all offsets and indices are in range on both host and device. Support same-region paired mouths.
- [x] Provide ABI version, counts and byte lengths in an explicit `#[repr(C)]` descriptor. Prefer padded `[f32;4]` rows and `u32` IDs, avoid Rust `bool`, enum discriminants, `usize`, Option or implicit padding at the CUDA boundary. `bytemuck::Pod` only when justified; test sizes, alignment and offsets for every field on CPU and device. Use a test kernel that echoes descriptors and verifies dispatch arguments. Use generation counter to invalidate render history when the network changes. Done (M3–M5): `Network` header [ABI_VERSION 3, regions, mouths, 0], `Mouth` 112 B of `[f32; 4]` rows and `u32` ids, sizes and offsets tested; the kernel refuses another ABI version; `bh_test_wormhole_network` echoes traces; history resets on any scene change (tested by `network_changes_reset_accumulation_once_and_idle_frames_accumulate`) instead of a generation counter.
- [x] Keep sky storage independent of mouth count: one sky per region in initial scenes, later shared HDR texture atlas or packed contiguous pixel data with width, height, offset. Validate byte sizes and integer multiplication/overflow. Reuse existing HDR sampling conventions (including orientation and negative-side behavior); add region ID diagnostics. Handle incomplete async asset loading with a clearly labeled fallback; never sample out of bounds. Done (M6): region r shows skybox (current + r) mod n; regions 0/1 use the near/far buffers and other distinct skies are packed once into one buffer with a per-region [source | flags, pixel offset, width, height] table (`src/compute/network_sky.rs`), so storage grows with distinct skies, not mouths. Checked pixel counts, offsets (u32) and byte totals; byte size must equal w·h·16; `network_sky::within` turns any packed entry outside the uploaded buffer into a fallback and the kernel clamps the region index. Same `sample_skybox` as every view. A still-loading sky shows the near one tinted, labelled on the status line's Skies list with each region's sky; the outcome view colours by region. Tests: `network_sky` unit tests, `network_skies_pack_only_the_extra_regions_and_drop_them_outside_the_view`, and `network_image_selects_region_skies_like_the_host` (region 2's packed sky at offset 8, 0 of 49 370 pixels mismatched). `--profile-view three-ends` ran with the real HDR skies: median 3.27 / 2.06 ms still / moving.

### 4.3 Intersection and crossing algorithm

With a past-directed null tangent normalized to ε>0, `k=(-ε, ε d)` where |d|=1. Parameterize a flat leg by positive spatial distance s: `X(s)=X0+s d`, `t(s)=t0-s`. For sphere center c and radius a, m=X0-c, solve `s²+2 (m·d) s+|m|²-a²=0`. For a point outside, choose the first positive *entering* root, provided the incoming normal velocity is negative. Use stable roots (in f64 reference; scale and use cancellation-resistant expression in f32). In particular when B=m·d<0 and C=|m|²-a²>=0, near root `C/(-B+sqrt(B²-C))`; handle boundary and zero denominator cases explicitly. Use a scale-aware discriminant tolerance: a slightly negative discriminant is not automatically a hit, and an exactly tangent line does not enter. Choose the earliest event among all mouths in that region, the escape boundary, and any scene geometry whose interaction is defined. Tie-break only after a documented tolerance; if physically ambiguous classify unresolved, not a random mouth. No assumption that endpoint signs detect all intersections. If a segment starts outside and ends outside it can still pass through a sphere.

At a crossing of A, local outward normal n_A=(X_A-c_A)/a. For `d_A·n_A<0`:

```text
n_B = O_AB n_A
X_B = c_B + a n_B
d_B = O_AB (d_A - 2 (d_A·n_A) n_A)
t_B = t_A
ε_B = ε_A
```

The tangential component maps by O, normal component reverses sign because outgoing direction in chart B points into its exterior. This is the continuous tangent map in signed-normal coordinates on the glued manifold, not a reflection off a physical mirror. It preserves |d| and local nullness; the inverse map recovers the original boundary state. It is also the local screen-vector map for a static flat-shell spatial transition, provided the screen and propagation vector use the same map and temporal/gauge conventions. General shell tetrads or moving shells require additional derivation, not this shortcut. Derive map from shell-coordinate basis; never copy Cartesian components blindly between regions. Avoid double-applying a rotation to position and direction.

Ray state on GPU: chart ID, X, d, ε, t, total affine/spatial distance, crossing count, last mouth ID and event-side state, status, accumulated transfer (if implemented). For flat normalized unit-energy case affine increment is s/ε. Do not equate affine and distance for other normalizations. A ray can arrive precisely on the boundary with outward velocity. Handle that state symbolically (ignore its zero-distance exit root), not by adding a large epsilon jump that can skip another mouth. Use tightly bounded scale-aware displacement only if necessary and account for it in time and error bounds. Maintain event direction and entry/exit tags, allow a legitimate return to the same mouth after positive travel. A crossing budget is not a physics prediction of trapping. No arbitrary suppression of re-entry for the whole ray.

```text
trace_network(ray, scene):
    validate initial ray and region
    while total_budget remains:
        event = first_valid_event_in_region(ray)
        if unresolved_event: return UNRESOLVED_EVENT
        if no mouth before outward enclosing sphere:
            return ESCAPED(region, direction, time)
        advance exactly to event; update time, affine and transfer
        validate boundary, incoming normal and matched descriptor
        ray = map_to_partner(ray, event)
        validate local nullness, outward direction and time orientation
        if crossing budget exhausted: return UNRESOLVED_CROSSINGS
    return UNRESOLVED_BUDGET
```

- [x] Implement independent f64 reference that enumerates all mouths; test quadratic roots analytically. For flat regions no geodesic integration is needed. Use CPU/GPU identical geometric definitions, but independent oracle implementations.
- [x] Test one mouth pair, radial and oblique crossing, tangent miss, both signs of travel, camera exactly on surface, starting near surface, segment passing through with both endpoints outside, tiny positive crossing, same-region pair, three-region network, multiple candidates with different distances, invalid data, long loops. Validate reversal by tracing reversed spatial direction through the partner; both positions and directions recover. For a past-directed ray time decreases on every nonzero leg.
- [x] Escape boundary: define per-region enclosing sphere containing every mouth with margin; a ray leaving that sphere outward cannot return in a flat chart (prove using convexity/line). Sky samples use d at escape and correct region, not local n at the mouth. A camera beyond boundary directed inward must not escape immediately. For curved exteriors later, use a separate justified escape test. Done (M3) differently: a ray escapes when no mouth of its region lies ahead, decided against every mouth, so a camera beyond any boundary looking inwards still hits; `Network.lean` `enclosing_escape` proves the enclosing-ball statement. Sky samples use the escape direction and region.
- [x] Visual output: use a distinct HDR or procedural direction-labeled sky in each chart, finite colored geometry inside each region if useful, mouth outlines only as optional debug overlays. Add outcome colors distinguishing region, crossing count, invalid and unresolved. Do not paint all loops black or call them shadows. Provide picking/selection of mouths and editable location/orientation, preserving validation. The observer can walk through any paired mouth; use the same intersection/mapping routines and transform camera forward/up/right, maintain region ID, preserve orthonormality and handedness. A kinematic camera is not an evolved timelike geodesic; label its movement accordingly. Done (M3–M6): outcome view by region, crossings, unresolved kinds and trapped; regions 0 and 1 show the two HDR skies and later regions the same skies with a per-region tint (separate per-region skies are item 176); the camera walks through mouths and collars and is labelled as moved by hand. A left click picks the mouth under the cursor (the first entered along that pixel's ray in the camera's region) and selects its pair, as `Tab` does; each pair's twist, spin, spin axis, collar length and throat radius are editable, and `G`/`B` move its mouth in the camera's region along the view, all validated with the last valid scene kept (`mouths_move_along_the_view_and_regions_can_be_entered`).

### 4.4 Deterministic scenes and topology tests

Use identity camera world axes, each region's sky shows labeled ±X/±Y/±Z direction. For pairs, default O=diag(-1,1,1) (orthogonal, det=-1); adjust other angles through validated rotations. All units are scene lengths.

| Scene | Configuration | Expected result |
|---|---|---|
| No mouths | One region, camera origin | Identical unlensed sky, zero crossings. |
| Single pair | A: c=(0,0,0), a=2; B: c=(0,0,0), a=2; camera A=(0,0,8), looking -Z | Central ray crosses once to B, emerges toward +Z under default map; outer rays stay in A. Angular radius asin(2/8). |
| Three ends | A has two mouths c=(-5,0,0),(5,0,0), a=2; B and C each have one matching mouth at origin | Two visible separated openings from A; direct traversal to B/C and reversibility. Total four boundary mouths, three exterior ends. Not a single three-boundary throat. |
| Same-universe handle | Both mouths in A, c=(-6,0,0),(6,0,0), a=2 | All escaped rays sample A, but transport changes apparent directions and visible geometry. |
| Cycle | Three regions connected in a triangle, with two disjoint mouths in each; orient a selected radial ray along cycle | Finite budget yields unresolved crossing status unless ray actually exits; no infinite GPU loop. |
| Earliest event | Two spheres aligned along camera ray with separation | Near sphere always selected; sorting by ID alone must fail test. |

Ensure test cameras outside all removed balls. A ring in this flat-shell model is a boundary/aperture effect, not a smooth Ellis photon sphere. Do not claim smooth-lensing ring observables until Phase 3.

## 5. Phase 3 — smooth multi-mouth collar network (mandatory after thin shell)

### 5.1 Construct a well-defined continuous geometry

The flat-shell mode has zero tunnel length and discontinuous derivatives at the shell. To create a genuine finite-length smooth wormhole network, retain the flat exterior charts but remove larger balls, then attach explicit collars (edges of graph) modeled on signed proper distance. A collar connects boundary spheres at s=±L. It has the prescribed ultrastatic line element `ds_spacetime²=-dt²+ds²+R(s)² dΩ²`. Distinguish coordinate s from the spacetime interval. Use a simple C² matching baseline:

```text
x=s/L, -1<=x<=1, a>0, L>0
R(s)=a+L*(3*x²/4-x⁴/8)
R'(s)=3*x/2-x³/2
R''(s)=3*(1-x²)/(2*L)
R(±L)=a+5*L/8 = r_join
R'(±L)=±1; R''(±L)=0
```

In external normal coordinate ρ≥0, R_ext=r_join+ρ; match using s=L+ρ at positive end and s=-L-ρ at negative end. The metric and first two radial derivatives match exactly in exact arithmetic. This is a C² prescribed metric, not generally C³; do not call it C∞. Positive R, one regular minimum at s=0. Spatial topology can connect many independent regions, including same-region pairs, without summing metrics. Validate collar geometry and disjoint removed balls of radius r_join. Fixed common t gives a global time function (g^tt=-1). Curvature in collar determines an effective source by Einstein's equation; that does not establish a viable matter model or stability. At throat, radial null convergence is negative: for radial k with |k^s|=1, `R_{μν}k^μ k^ν=-2R''/R`, so NEC violation follows with ordinary GR (G=c=1). Verify independently from metric derivatives; do not interpret it as observed exotic matter.

Optional higher-smoothness variant: choose a smooth even positive R with R' transitioning from zero at center to ±1 and all higher derivatives at joins zero. The polynomial above is first; don't add arbitrary smoothing until it has been tested. Multi-throat collars can be introduced by compactly supported smooth perturbations of R respecting the join constraints. Do not simply truncate the existing asymptotic rational Q at ±L and assert a smooth match; its R' is generally not ±1 there.

### 5.2 Coordinate transitions and propagation

Use an explicit collar region with signed s, n∈S², p_s and angular A. Store a mapping of each exterior boundary unit vector to collar n via a fixed orthogonal frame T_end. Use normal sign τ=+1 at s=+L and τ=-1 at s=-L. At an exterior→collar crossing, given d=d_n n_ext+d_ang, set `n=T_end n_ext`, `p_s=τ ε d_n`, `A=ε r_join (n×T_end d_ang)`, `p_t=ε`. On exit, compute local spatial vector `d_col=(τ p_s/ε) n+(A×n)/(ε R)` expressed at the boundary, map by T_end^T to exterior d, and set X=center+r_join n_ext. The map preserves nullness; it preserves tangent component and signed normal orientation under the chosen frames. Choose T_end pair to implement the orientation convention of §4 (relative O has det=-1 if requiring spatial orientability); verify by explicit basis orientation tests. In flat joins normalize energy only at observer, not at every boundary. For a no-spin collar use pole-free angular equations §3 with Q=R² and omega=0. Keep chart ID and model tag in ray state.

Events: integrate within collar until earliest s=±L or a documented stop. Use adaptive DP5(4) and dense output/step subdivision; an accepted step that crosses the boundary is split at the event before changing charts. If a step goes out and back between endpoints, bracket using conservative bounds or subdivisions rather than rely solely on endpoint signs. At a join, re-evaluate both metric and invariant before and after map. Avoid smearing transfer across a chart transition. Turning point p_s=0 is not an event requiring an artificial bounce; integrate the Hamiltonian force smoothly, and use event localization only for diagnostics. No residual clipping to conceal instability.

- [x] Independent analytic check for zero angular momentum: flat + collar straight radial trajectory advances by 2L through collar, with t decreasing by 2L at ε=1; enters at one boundary and exits at other.
- [x] For b=|A|/ε<a, transmission; b>a reflects for an incoming exterior ray that enters collar (if b≤r_join); b=a is critical. For b>r_join, exterior ray misses the collar aperture. Test near all thresholds with guard bands and exact reference quadrature. Compare deflection to `dφ/ds=±b/(R² sqrt(1-b²/R²))` on monotone legs; add flat segments analytically. For b close to a, convergence and error reporting are essential. Done with binary32 RK4 at a fixed step 0.025·min(a, L) and status flags, not DP5(4); the f64 reference is tanh-sinh quadrature.
- [x] Render a two-region collar scene with a=2,L=4 (r_join=4.5) and observer at distance 12 from center. Compare to thin-shell scene with join radius 4.5, and to existing Ellis only qualitatively (different geometry). Use visible strong bending/ring structure; ensure background switching follows transmission, not aperture alone.
- [x] Extend the three-region scene to center positions (-12,0,0),(12,0,0) for collar joins; choose same a,L and disjoint exteriors. Verify independent sky mappings and travel through successive edges, camera travel inside a collar, turn around inside, return to original exterior. Add per-edge length/radius and visible topology editor. Partial (M4–M6): scene, travel, in-collar camera and turn-around done; per-edge collar length (`J`/`K`) and throat radius (`N`/`M`, L/a kept) are editable with the camera kept valid. Done (M6): the topology editor adds a pair ahead of the camera (`Insert`), removes the selected one (`Delete`), reconnects its far end to the next region where it fits (`C`) and adds or removes the last region (`PgUp`/`PgDn`), every edit validated with the camera like the others; the status line lists every pair as region-region with the selected one bracketed.
- [x] Track collar ID, signed coordinate and normal across observer motion; preserve camera orientation using local frames and proper angular scaling. For controls, define requested displacement in local orthonormal frame; integrate or split at joins. Do not interpret an exterior Cartesian displacement as raw angular coordinate change. Test camera continuity across both boundaries.

## 6. Phase 4 — combine rotation and multi-mouth topology (mandatory after phases 1–3)

Start with compactly supported frame dragging in each smooth collar, zero in the flat exteriors. This is an explicit prescribed stationary metric, not a superposition of rotating wormhole solutions. Use §5 R(s), N=1, arbitrary normalized collar spin axis z, and

```text
omega(s)= (2 j a² / R(s)^3) * (1-(s/L)^2)^3  for |s|<=L
omega=0 outside collar
```

The cutoff and its first two derivatives vanish at both joins, so the shift term and relevant metric derivatives match the flat region. For |j|<0.5, R>=a, |omega|R<1 ensures no ergoregion. At the throat, cutoff is 1; zero spin returns the smooth collar exactly. Analytic derivatives: let W=(1-x²)^3; W'=-6x(1-x²)^2/L. `omega'=2 j a² [W'/R³-3W R'/R⁴]`. Do not compute derivative as omega times W'/W at a join (division by zero). Use §3 pole-free Hamiltonian with collar Q and omega. All joined coordinates share global t; no time offsets, boosts, moving mouths or CTC feature. No exact matter or stability claim. Each collar may have independent spin and orientation; local L and K are conserved only within that collar. Global p_t is conserved by common stationary time and matching (up to numerical error). Do not transfer L from one differently oriented collar to another as though a global rotational Killing vector existed.

- [x] Prove/test rotation and collar metric matching, including omega=omega'=omega''=0, positivity, g^tt, orientation map, null and energy preservation. Use correct frame transformation at join; since omega=0 there, §5 map applies without modification. For more general nonzero shifts, match induced 3-metric and use shell-adapted tetrads; do not quietly use this zero-shift shortcut. Done (M5): `Collar.lean` `cutoff_joins`/`product_flat` (ω, ω′, ω″ = 0 at ±L) and `no_ergoregion` (|ω|R < 1, so g_tt < 0; g^tt = −1 with unit lapse); the join uses the unchanged §5 map since ω = 0 there (only this zero-shift case is implemented); null preservation tested by the scaled residual ≤ 1e-4, energy by P = 1 at entry.
- [x] Run combined rotating three-end scene with a=2,L=4, j=+0.2 and -0.2 in separate collars. Confirm zero-spin reduction, mirror/spin reversal for isolated collar, region selection, accumulated travel time, and directional sky mapping for multiple crossings. Include a ray crossing different spin axes, verify local constants recomputed from the new initial state. Add per-edge controls and explicit geometry label. Done (M5–M6): scene 10, zero-spin bit-for-bit, mirror reversal, region/time/direction parity over all scenes (proptest 2000, GPU 13 464 rays); `one_ray_crosses_collars_with_different_spin_axes` (rays turned back by one collar into the other match the reference, and changing pair 1's axis moves exactly the rays that reach pair 1); per-pair twist, spin and length controls (`Tab` selects); the status line labels the model and lists the spins.
- [x] Only after all preceding gates, implement optional retarded test emission in collars and transported polarization. Use t from Hamiltonian and flat legs; integrate transfer using segment-local frame. Do not reset intensity or frequency at transition. For curved collar, show stationarity and positive local photon frequency; derive test-flow continuity and geodesic condition separately. A finite graph with streams needs flux balance at joins, not independent density resets. For polarization, transport through each smooth chart and apply tangent map at a chart boundary, validate screen norms, transversality, gauge and handedness, and compare to flat-shell test. A general polarized plasma is not a mandatory first release feature; disable unsupported controls. Done (M6), see `verification/network.md` § Collar glow:
  - **Emission.** `D` in the network view turns on test dust n = 0.5·cutoff(s), at rest for the Eulerian U = ∂t + ω∂φ, in every smooth collar. It is sampled at each collar step's midpoint at the retarded time t = τ − λ from the Hamiltonian clock, with dI/dλ = j/u. I is never reset at a mouth or a join. Lean (`NetworkTransfer.lean`):
    - stationarity and the geodesic condition (`eulerian_unit`, `eulerian_geodesic`, `static_dust_geodesic`);
    - continuity, with no flux through joins (`dust_continuity`, `glow_joins`);
    - u > 0 from the null condition and |ω|R < 1 (`rotating_null`, `emitter_frequency_pos`).
  - **Polarization.** The screen axis goes through the tangent map at mouths. In static collars it is transported exactly by the orbit plane's reflection symmetry. It is checked against an independent binary64 parallel-transport integration in the static collar (24 rays, ≤ 2·10⁻⁴) and against the flat-shell map. The tests check screen norm, transversality and handedness. Through rotating collars polarization is disabled (`polarized = false`, shown grey), not faked.
  - **Parity and cost.** GPU parity on 12 696 rays (≤ 8.4·10⁻⁶). With the glow off, kernel time is within +1.7% of the previous kernel.

## 7. Additional published models — separate stretch milestones

These are intentionally not prerequisites for mandatory phases 1–4. Do not replace working modes or conflate model families. Each requires a new explicit metric implementation, oracle, parameters, tests and documented physical assumptions.

### 7.1 General Teo class and asymmetric spacetimes

Teo [1] uses a stationary, axisymmetric ansatz `-N²dt²+dr²/(1-b(r,θ)/r)+r²K²[dθ²+sin²θ(dφ-ωdt)²]`. In general the shape and other functions can depend on θ, so a simple signed proper distance substitution is not valid for every case. Begin with radial-only shape b(r), solve `dl/dr=±1/sqrt(1-b/r)` with correct throat boundary, then build signed regular chart. Use explicit positive N,K and regular axis. For θ-dependent metric, implement metric-specific regular charts (or two overlapping angular charts) and generic canonical Hamiltonian, rather than reuse the simplified pole-free constants from §3. In chart transitions apply coordinate Jacobian to vector and inverse transpose to covector, and verify H is invariant. Use a selected published parameter set from [3,4] to reproduce reference critical curves; include observer inclination and actual bright/dark boundary convention.

A useful next preset is an asymmetric lapse in the existing rational geometry, e.g. `N(l)=exp(α*tanh(l/L_n))` with α dimensionless and L_n>0. This is a prescribed two-ended metric, not the massive Ellis–Bronnikov exact solution. For |α|≤0.4, N bounded and positive; ends have different asymptotic clock normalization. In static case, photon frequency ratio measured by static observers is `ν_B/ν_A=N_A/N_B`; for radiation invariant Iν/ν³ and appropriate spectrum, account for redshift rather than just direction. The massive Ellis–Bronnikov/anti-Fisher family has a phantom scalar source and can be added separately using the published metric and normalization [10]. Do not call this lapse preset a physical scalar solution. For nonunit N check ray time, radial allowed intervals, camera energy and dust evolution again. Add f64 reference for radial rays and use exact asymptotic lapse limits in tests.

### 7.2 Rotating Ellis solutions (numerical spacetime)

Kleihaus and Kunz [2] solve Einstein–phantom-scalar equations for stationary rotating Ellis wormholes. Their functions depend on radial and polar coordinates and generally require numerical PDE solutions; a simple choice of omega alone does not reproduce them. Use the published conventions (e.g. signed radial η, a function h=η²+η0², stationary metric functions f,ν,ω; verify exact exponents in the paper before implementing). Obtain an openly licensed, provenance-tracked numerical dataset from authors or generate by independently solving the published PDE/boundary conditions; do not synthesize a table and claim it is a solution. Store resolution, coordinate domain, compactification, units, throat radius, asymptotic rotation frames, parameter branch, source checksum and solver residual. If opposite asymptotic ends have different rotation frames, derive and test each transformation, sky and energy convention. Do not assume a single nonrotating inertial frame applies to both ends.

- [ ] Use independent f64 interpolation reference; interpolate metric potentials with smooth differentiable scheme and derive derivatives from same interpolant. Verify regularity on axis, throat, symmetry conditions (only on branches with those symmetries), metric signature and causal properties.
- [ ] CPU/GPU shared interpolation, boundary handling with analytic axis/throat limits, derivative continuity, convergence under grid refinement, and f32 representability. Compare metric and null trajectories to independent data. Do not confuse a numerical PDE residual with a formal proof of exact solution. Require dataset availability and license before enabling preset.
- [ ] Optional: reproduce published mass/angular momentum asymptotics and photon orbits; report uncertainty from table interpolation and finite grid. Never assume a rotating solution is stable from its stationary appearance; see rotating perturbation literature [11].

### 7.3 Black-bounce and Kerr-like wormholes

Simpson–Visser [8] give a static metric with R=sqrt(r²+ell²), F=1-2M/R, `ds²=-Fdt²+dr²/F+R²dΩ²`. Begin only with ell>2M (F>0 for every signed r); at ell=2M there is a null throat and below it horizons. A throat is not automatically traversable. The rotating Mazza–Franzin–Liberati model [9] uses signed r, `R=sqrt(r²+ell²)`, `Σ=R²+a_K² cos²θ`, `Δ=R²-2MR+a_K²`, and a Boyer–Lindquist-like stationary metric with `g_rr=Σ/Δ`; consult exact published line element, not an automatic substitution in Cartesian Kerr–Schild implementation. For subextremal |a_K|≤M, ell>M+sqrt(M²-a_K²) is a sufficient horizon-free domain. Explicitly verify g^tt<0 and g_phiphi>0 away from axis, regularity, chart and sign conventions. Do not allow horizon-bearing cases in a traversable-only renderer. Implement pole-safe overlapping charts or regular Cartesian/tetrad approach, analytic derivatives with independent checks; compare a_K=0 to static model and M→0 only to the actual limit, not automatically to Ellis for nonzero a_K. Check separability from the actual metric before reusing Kerr's Carter routines. Any optional horizon/bounce extension requires horizon-regular charts and distinct causal classification. These are phenomenological metrics, not vacuum Kerr and not observed wormholes.

### 7.4 Genuine branched semiclassical models

Emparan et al. [5] present a different three-mouth topology built using quantum-field backreaction. It is not obtained by simply drawing three portals, or by superposing three Teo metrics. A genuine reproduction is a research milestone: identify exact/approximate solution domains, matched metric patches, stress-energy assumptions, magnetic flux/string and asymptotic structure, all transition maps, and validate causal accessibility. A practical intermediate is an explicitly prescribed compact hub region with three or more boundary spheres, connected by collars to three asymptotic charts; it is still a cut-and-paste geometry rather than reproduction of [5]. If using a compact hub, prove a valid spatial metric and all boundary matches; use a finite enclosing boundary with a defined continuation, not a fake sky in the hub. Compare graph topology/fundamental group to the chosen model. Do not let rays choose a branch randomly; propagate deterministic geodesics through geometry.

### 7.5 Other extensions and exclusions

Nonaxisymmetric and dynamical spacetimes remove conserved momenta; use full Hamiltonian, time-dependent metric interpolation and initial/boundary conditions. Prioritize only if an explicit metric or verified numerical dataset exists. Charged wormholes and optical properties depend on the actual field equations; ordinary light follows null geodesics in geometric optics for a neutral test ray unless a medium or nonminimal coupling is specified. No time-shifted or moving mouth pairing, boosts, closed timelike curves, quantum stress simulation, unsupported stability claims, or arbitrary topology-changing animation in mandatory releases. Future moving shell must match induced metric and satisfy junction conditions; Lorentz-frame matching is not alone a solution. Add tidal tensors/NEC diagnostics only from independent curvature derivatives with stated sign conventions, and distinguish scalar curvature, frame components and effective stress tensor.

## 8. Repository implementation sequence and integration contract

Work on separate commits per phase where the user's workflow permits; never push/merge without explicit authorization. Use the current checkout as authoritative. Existing `main` commit inspected via GitHub API is `3d76e8b270ebaae23453e3fa9bfff78381812881` (tree `182f257a07b667d6a5052957f9a68e8104c49cb6`), commit subject *Finish the multi-throat view: controller, R(l) plot, profiling, tests*. That commit reports whole-frame performance of 2.9–3.9 ms, p95 below 5 ms in its tested moving multithroat frames, and a double-throat overhead of 1.93–2.30× Ellis. These are historical commit-reported values, not new measurements or guarantees for another GPU. Reproduce baseline in the actual development environment. Record commit before work and report changes since this baseline.

### 8.1 Phase 0 — baseline and common types

- [ ] Inspect `git status --short`, `git rev-parse HEAD`, `Cargo.toml`, `CONTRIBUTING.md`, `build.rs`, `.github/workflows/`, `verification/README.md`, `verification/multi-throat.md`, prior implementation plan, and current CUDA build pipeline. Record baseline CPU tests, GPU tests, images, Lean audit and performance; explicitly list unavailable tools. Partial: as the baseline box above.
- [x] Add model-specific modules under `src/wormhole/` or `src/advanced_wormhole/`, with pure shared math, f64 independent reference, host-only validation, unit/property tests. Use explicit units, coordinate and frame types where beneficial. No dependency on Bevy in shared GPU math. No allocation/recursion/dynamic dispatch on GPU. Done: `src/wormhole/rotating/` and `src/wormhole/network/` (shared, reference, tests); shared code has no Bevy dependency and is included verbatim in the kernels.
- [x] Define model-independent outcome diagnostics with stable GPU `u32` codes, but avoid reinterpreting existing spherical codes. Prefer common diagnostic abstraction on host with versioned per-model GPU records. Distinguish `Escaped {region,end}` from `TrappedCertified`, `UnresolvedCritical`, `UnresolvedBudget`, `UnresolvedCrossings`, `UnresolvedEvent`, `UnresolvedNumerical`, `InvalidInput`. For flat/smooth network, `TrappedCertified` is not available unless a mathematically justified bound is implemented. A repeated region is not evidence of a periodic ray. Done: per-model `u32` codes (network: ESCAPED, REACHED, crossings, event, critical, budget, numerical, invalid, TRAPPED); network TRAPPED only from the proved barrier of a rotating collar (MN3 `barrier_bound`).
- [x] Provide a `MetricSample`/`MetricJet`-like type only where needed for generic metrics; for simple radial rotation use scalar Q, Q', omega, omega', N, N' and compact Hamiltonian. Share actual mathematical functions between host/device to avoid drift. Add dimensionless error scaling by geometry and energy; avoid multiplying unrelated large values before scaling. Done: scalar Q, Q′, ω, ω′ (rotating) and R, R′, ω, ω′ (collars), shared host/device; null residuals scaled by the sum of their terms.

### 8.2 File-by-file checklist

| Path | Required changes |
|---|---|
| `src/lib.rs`, `src/wormhole.rs` | Export new advanced modules without changing `Profile` / existing Geometry ABI. Document specialized spherical fast path. |
| New `src/wormhole/rotating/shared.rs` | `RotatingGeometry`, validated scalar metric evaluation, pole-free RHS, adaptive step, outcomes, tetrad initialization and escape direction. No hidden sign changes. |
| New `src/wormhole/rotating/{mod,reference,tests}.rs` | Host validation, parameter presets, independent f64 ODE/quadrature, critical curve diagnostics, invariants, property tests. |
| New `src/wormhole/network/{mod,shared,reference,tests}.rs` | Validated region graph, ABI descriptors, stable intersections, static mouth maps, collar joins, event loop, reference, tests. Modularize thin-shell/collar/rotating variants as complexity grows. |
| `src/throats.rs` | Keep signed-l spherical controls. Factor only reusable frame math; do not convert existing state to a general observer unnecessarily. |
| New `src/advanced_wormholes.rs` | Bevy advanced-view state, region/collar observer, presets, editor validation, status, controls, reset and integration with existing camera. |
| `src/bridge.rs`, `src/main.rs`, `src/ui.rs`, `src/controller.rs` | Add view variants e.g. `RotatingWormhole`, `MouthNetwork`; update mode cycling, input routing, save/restore, mutually exclusive UI. Decide key bindings after checking conflicts. Keep existing controls documented and tests adjusted. |
| `src/compute/mod.rs` | Extract validated advanced geometry, region skies, observer and scene revision to render world. Do not reuse `wormhole_radius>0` alone for multiple model selection. Ensure history resets correctly. |
| `src/compute/pipeline.rs` | Allocate/upload separate model buffers, bind correct sizes and args, use existing output texture/accumulation pipeline. New kernel dispatch for rotation/network. Support changing sky count and asset load/unload. Do not leak/reallocate every frame. |
| `src/compute/cuda.rs` | Add symbols (e.g. `bh_rotating_wormhole`, `bh_test_rotating_wormhole`, `bh_wormhole_network`, `bh_test_wormhole_network`) to required symbol/loading lists; extend PTX source fingerprint dependencies to all included shared files. Existing compiled kernels remain usable by design; if binary ABI must change, regenerate and fail fast on mismatch. |
| `tools/cuda/kernels.rs` | Include shared source verbatim, implement per-pixel camera ray generation and call appropriate solver, direction and region sky sampling, diagnostics; maintain bounds checks and CUDA thread coverage. Avoid adding dynamic branches to existing Kerr or spherical paths. |
| `tools/cuda/build.py`, `tools/cuda/oxide/`, `build.rs` | Update actual dependencies/checksum contract and regenerate PTX using repository workflow. Do not manually edit generated PTX as primary source. Update build-time symbol/fingerprint tests and pinned toolchains if necessary, not by default. |
| `src/compute/optix.rs`, `tools/optix/programs.rs` | Initially explicit unsupported/standard CUDA fallback for advanced modes; optional BVH/OptiX acceleration of many mouth/geometry intersections only after profiling and segment correctness proof. RT cores do not integrate geodesics. |
| `src/compute/profile.rs`, `RENDERING_PERFORMANCE.md` | Extend `--profile-view`/existing profiling to named advanced scenes. Record status distributions, p50/p95, mean steps, retries/crossings, register counts and occupancy. Use pinned PTX comparisons where supported. |
| `tests/common/wormhole.rs`, `tests/numerical.rs`, `tests/rendering.rs` | Add numerical fixtures, GPU parity (ignored only where requires GPU), full image/status tests. Existing ignored GPU tests must actually be executed on compatible hardware before claiming completion. |
| `verification/BlackHole/*.lean`, `verification/BlackHole.lean`, `verification/Audit.lean`, `verification/KernelFixtureGen.lean` | Add scoped proofs/fixtures, wire imports and audit, preserve no-sorry policy. Use current fixture generator conventions, not hand-written fake verified outputs. |
| `verification/OBLIGATIONS.md`, `verification/TARGETS.md`, `verification/RESULTS.md`, new model docs, `README.md`, `CHANGELOG.md` | Document models, assumptions, limitations, controls, status meanings, exact vs numerical claims, comparisons, commands and results. Do not mark unsupported physics as complete. |

### 8.3 Camera, UI and mode lifecycle

- [x] Keep per-mode state distinct: existing black-hole camera, Ellis camera, signed-l multithroat observer, rotating observer and network observer with chart ID. Mode switch saves/restores previous states or resets to documented preset. No negative radial norm assumptions in rotating camera. Handle local forward/up basis handedness and arbitrary spin-axis orientation. Done: `BridgeView` keeps the multi-throat, rotating and network observers separately, kept across view switches. The rotating view's axis is +y; network collars take any axis.
- [x] Add view selector with names `Rotating (prescribed)`, `Multi-mouth (thin-shell)`, `Multi-mouth (smooth collar)`, `Multi-mouth (rotating collars)`, plus existing modes. Labels must be physically precise. Make stretch models hidden until implemented/verified. Done (M6): `W` cycles the views; their status titles are `Rotating wormhole (prescribed)` and, by the most general join in the scene, `Multi-mouth (thin-shell)`, `Multi-mouth (smooth collar)` or `Multi-mouth (rotating collars)` (asserted in `edits_change_the_selected_pair_and_keep_the_camera_valid`). No stretch models exist to hide.
- [x] Expose spin j, geometry/preset, inclination/orbit/look, signed radial/collar position, region selection, aperture/throat parameters, spin axis, per-edge orientation, sky selection, play/pause/reset where meaningful. Validate before committing edit to render world; keep last valid scene on invalid input and show reason. Add debug `Region/End`, `Crossings`, `Iterations`, `Null error`, `Critical/Unresolved`, `Travel time`; don't conflate these with photometric intensity. Done: spin, presets, look, signed l / collar position, per-pair twist, spin, spin axis (`O`), collar length and throat radius, outcome view, debug statuses; region selection (`1`–`9`, refused with the reason if the start is inside a mouth there); the network scenes are static, so play/pause has nothing to act on there. Sky selection: `B`/gamepad A cycle the HDR skybox (`0` in the network view, where `B` moves mouths; `the_network_view_cycles_skyboxes_with_0_not_b`).
- [x] Accumulation invalidation when any contributing state changes: camera (position/frame/FOV), active view, metric params/spin, graph revision, model, sky pixels/dimensions, transfer/emission time, outcome view, render scale. Unrelated paused Kerr simulation must not continuously reset advanced wormhole history. Test both changes and unchanged frames. Done: tested for multi-throat, rotating spin, and network walk, look, turn, outcomes, twist, spin and scene, with idle frames accumulating (`src/compute/mod.rs` tests).
- [x] Preserve texture dimensions, HDR linear color, exposure, tone mapping and jitter rules. Compare deterministic unjittered or fixed-seed images separately from temporal accumulation. If a ray cannot be resolved, use a distinct diagnostic mask and never silently sample a destination sky based on guessed classification. Done: same output texture, HDR and accumulation path; image tests compare unjittered labelled skies; unresolved rays get their own colours and never a guessed sky.

## 9. Verification, tests and quantitative acceptance gates

Targets below are proposed engineering gates, not statements of current achieved accuracy. Reconcile with `verification/TARGETS.md`; do not weaken an existing stricter target. Define normalized error, domain, units, sample count, random seed and hardware in reports. If a gate fails, diagnose and report; do not relax it without evidence and explicit documentation. Critical/grazing bands must be declared up front, measured separately, and not widened to hide errors.

### 9.1 Exact and numerical model verification

| ID | Requirement | Proposed gate |
|---|---|---|
| A1 | Metric/inverse, tetrad inner products and coordinate transitions | f64 scaled max error ≤1e-11 on regular admissible sampled points; f32 ≤2e-5 for well-conditioned test fixtures. Include pole-near and signed-l=0 cases using regular coordinates. |
| A2 | Analytic derivatives | Independent f64 AD or central differences with step-refinement, scaled absolute/relative error ≤1e-7 away from chart singularities; use absolute metric for near-zero derivative; compare production f32 RHS ≤2e-5 scaled. |
| A3 | Null and angular invariants | f64 reference normalized null residual ≤1e-9, sphere norm/tangency and K,L drift ≤1e-9 on ordinary cases. f32 accepted steps normalized null residual ≤1e-4 (existing spherical gate), angular constraints ≤1e-4 scaled; explicitly log maxima before any projection. |
| A4 | Reference accuracy | Tighten f64 tolerance or quadrature order; ordinary escaped direction converges to ≤1e-7 rad, travel time ≤1e-7 relative with length-scale absolute floor. Report error near critical cases separately. |
| A5 | Production vs reference | No incorrect region/end classifications for resolved ordinary test rays; sky angular error ≤1e-3 rad at p99 and ≤3e-3 rad max outside declared critical bands, time ≤1e-3 relative, report median/p95/p99/max and excluded statuses. For close-up lens rings target improved error or mark unresolved rather than false classification. |
| A6 | Spin and static limits | Zero-spin ray outcomes match spherical oracle for every resolved test case; direction within A5. Existing original kernels and their regression images remain unchanged within original gates. Spin reversal/mirror gives same end and reflected direction within A5. |
| A7 | Flat shell map | f64 local norm/round-trip point and tangent errors ≤1e-12 scaled; f32 ≤2e-5 scaled for single crossing and ≤2e-4 accumulated over 32 crossings of well-conditioned cases. Exact radial and oblique fixtures, boundary/time/energy consistency. |
| A8 | Smooth collar joins | Exact identities for R,R',R'' and omega derivatives; numeric f64 continuity ≤1e-11 scaled, f32 ≤2e-5; round-trip transition and radial travel time satisfy analytic reference. |
| A9 | Events | Nearest mouth always wins in unambiguous cases; no missed crossing in analytic segment corpus. Root location f64 ≤1e-10 of local radius/scale, f32 ≤2e-5; require event bracketing and valid entering/exiting velocity. Ambiguous grazing cases flagged, no invalid repeated zero-distance crossing. |
| A10 | Topology | No invalid index, nonreciprocal pair, nonisometric or overlapping mouth accepted. 100% expected region routing and crossing sequence on analytic deterministic scenes. Bounded execution for adversarial loops. |
| A11 | Robustness | At least 10,000 deterministic valid randomized CPU cases per implemented metric family, 10,000 malformed/edge input cases across descriptors and ray initializers, and ≥4,096 representative device rays per family. No panic, OOB, unbounded loops, NaN propagation or false escape/trap. Invalid or unresolved reported distinctly. |
| A12 | Escape cutoff | Compare sky directions at cutoff and 2×/4× cutoff; ordinary cases change ≤1e-4 rad between final two cutoffs (or certified asymptotic bound). Include tail angular rotation; use exact analytic escape for flat exterior. |
| A13 | Transfer (if enabled) | Vacuum output parity; static dust limit consistent with existing oracle; retarded arrival and redshift analytic tests. Positive measured energy and finite nonnegative intensity. Screen norms/transversality bounded by same declared numerical standard; verify transfer separately from geodesics. |

Use `atan2(|d1×d2|, d1·d2)` for directional errors, not ill-conditioned acos of nearly parallel rounded vectors. Use length-scaled errors with absolute floors; document scale. Compare path/end/crossings before directional error. Report resolved coverage: the target on ordinary fixtures is ≥99% resolved and ≥99.9% where an analytic classifier is available; a low error obtained by marking nearly all rays unresolved is not a pass. Critical samples should be intentionally dense on both sides of boundaries; report their coverage and error separately. In test data store actual initial tetrad directions and parameters, not just screen coordinates.

### 9.2 Lean proof obligations (exact-real statements)

Follow existing policy in `verification/OBLIGATIONS.md` and `verification/TARGETS.md`. Add proof IDs, source links, hypotheses, exact statement, dependency, status and correspondence notes. Do not assert CUDA trajectory certification from a real-number theorem.

- [x] RW1: positivity of Q and N in admitted domain; metric inverse identity, determinant in regular polar chart, Lorentzian signature, time function (`g^tt<0`), no ergoregion for admitted j bound. Verify a=4 fixture and spin-zero reduction.
- [x] RW2: Hamiltonian derivatives and continuous conservation of H, p_t and L for stationary axisymmetric metric. Pole-free angular Poisson equations, invariants n·n=1, n·A=0, |A|² and A·z for radial-only potentials. Prove polar equivalence on chart overlap with explicit hypotheses.
- [x] RW3: Eulerian tetrad orthonormality and camera null initialization; positive observed past-directed energy; distinction between sign of p_t and local time orientation. General-lapse energy relations and retarded-time equations.
- [x] RW4: radial allowed function for rotating radial-only model; turning and circular-orbit conditions. Do not claim all rotating trapped sets classified unless root isolation/domain proof done. Existing spherical trapping proof remains scoped to spherical model.
- [x] MN1: sphere intersection root relation, entering-root selection conditions, convex enclosing-sphere escape in flat chart. Exact grazing condition distinguished from crossing. Floating-point event robustness requires additional numeric/source correspondence.
- [x] MN2: boundary isometry, induced metric match, tangent normal-flip, norm preservation, map involution with partner inverse, preservation of energy and time orientation. Orientation determinant if using oriented manifold. For finite graph with common t and stationary edges prove positive elapsed time on each nonzero future-directed leg, with corresponding past sign; no CTC from instantaneous zero-time shell alone under nondegenerate domain assumptions.
- [x] MN3: collar positivity, derivative formulas, minimum, C² join identities and radial analytic transit time. Tetrad maps preserve nullness and energy, and round-trip coordinates/tangents. For compact supported rotation, shift and first two derivatives vanish at joins; show metric match and j bound. Done in `Collar.lean` (round trips from MN2 `cross_inverse`; G(k,k) = −2R″/R quoted). Rotating clause: the cutoff W and W′, W″ vanish at ±L (`cutoff_joins`, `product_flat`), |ω|R < 1 for |j| < 1/2 (`no_ergoregion`), and the barrier's monotonicity and bound (`potential_antitone`, `barrier_bound`); the shift is the frame-dragging ω, no separate tetrad map.
- [x] MN4: exact fixtures from rational parameter examples wherever possible, then compare host and actual GPU results. Irrational values use interval enclosures or symbolic identities with proved bounds; never present rounded decimal fixture equality as an exact theorem. Done: `verification/BlackHole/NetworkFixture.lean` checks `fixtures/network-crossing.csv` (10 thin-shell rows, rational gluings, rational √(b² − c) by construction) and `fixtures/network-collar.csv` (10 collar rows) in the kernel and ties the rational formulas to `Network.lean`/`Collar.lean` (no irrational values occur, so no enclosures are needed). Host binary32 ≤ 6.4e-7, binary64 ≤ 1.5e-15 and GPU ≤ 6.1e-7 against the exact rows (`network_crossings_match_lean_checked_fixtures`, `network_collar_matches_lean_checked_fixtures`, `network_cuda_matches_lean_checked_fixtures`); the exact tangent is flagged by binary32 and passes in binary64, as `grazing_touches` predicts. Only `bh_test_wormhole_network` changed in the PTX.
- [x] MN5: optional transfer continuity and Lorentz/tetrad map proofs, transversality and screen norm under exact parallel transport. Distinguish physical flow equations from just continuity. Curvature/NEC diagnostics must have separate proof/validation if advertised. Done (M6) in `NetworkTransfer.lean`: the mouth's tangent map is a Lorentz map fixing ∂t, so nullness, transversality, screen norm, static gauge and frequency carry over and I is not reset (`polarization_crosses`, `frequency_continuous`, `intensity_continuous`); `flux_balance` is the flow condition at a join, separate from continuity; `levi_civita_pairing_constant` gives transversality and screen norm under exact parallel transport of any chart metric; the advertised NEC failure is now derived, R_ab k^a k^b = -2R''/R from `Curvature.ricci` of the collar metric with its derivative data proved (`collar_radial_ricci`, `collar_violates_nec`). Item 276 adds the collar glow and its polarization.
- [x] Run full Lean build, axiom audit, kernel replay and verification CI commands from actual repository. No `sorry`, `admit`, unchecked postulates or new axioms solely to make checks pass. If a goal remains unproved, leave it open and state exact limitations. Translation validation, finite precision, and global error bounds are separate obligations; record only what was established. Done (M6): `python check.py --build` (serial, under the memory guard) and `Audit.lean` pass (5652 declarations, standard axioms only, no `sorry`, `admit`, `axiom` or `native_decide` in the new modules). `lake env leanchecker -v BlackHole.RotatingWormhole BlackHole.Network BlackHole.Collar`, the replay `check.py --replay` runs restricted to the new modules, exits 0 in 98 s. Every other module is unchanged since 3d76e8b, whose `Lean verification` workflow (build, audit, full `leanchecker -v BlackHole` replay) passed in run 47674799621. The workflow needs no change: it triggers on `verification/**/*.lean`, and `BlackHole.lean` imports the new modules, so the next push builds, audits and replays them in CI too. No finite-precision or translation-validation claim is made (see `verification/network.md` and `rotating-wormhole.md`).

### 9.3 Test categories and execution commands

Use `rstest` for cases and `proptest` for bounded domains, as in repository conventions. Keep CPU tests runnable without GPU. Add ignored GPU tests through existing `shared_cuda()` and run on GPU. Add actual-image tests with direction-labelled skies and known outcome boundaries rather than image-only subjective inspection. Exercise Bevy lifecycle and invalidation. Use mutation testing for critical map signs, zero-spin reduction, earliest event and classifier guards; a test that passes even when destination direction is mirrored is insufficient.

Baseline and final commands from `CONTRIBUTING.md` (adapt only if actual checkout differs):

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
python tools/cuda/build.py
cargo test --release -- --ignored
cargo run --release -- --profile-renderer --profile-view multi-throat
```

Check whether `cargo fmt --all -- --check` needs CUDA-specific invocation; do not format generated artifacts unnecessarily. The current CUDA builder uses cuda-oxide with sm_80; contributing docs describe `cd tools/cuda/oxide && cargo oxide setup` and `cargo oxide build --arch sm_80`, including Windows CUDA Toolkit 13.0+, MSVC build tools, LLVM/libclang and libffi prerequisites. Follow the pinned checkout's exact setup and `cargo oxide doctor`; `python tools/cuda/build.py` is the repository-supported regeneration route. Verify source fingerprint and required symbols match. Test optional OptiX with its feature and prerequisites when available; report an unsupported environment honestly. For Lean, use the actual verification workflow under `verification/` and CI (including `lake build`, audit and Python checks where configured). Do not invent command flags or claim success merely because a command is listed.

## 10. Performance plan

This is a realtime renderer. Correctness first, optimize measured bottlenecks. Existing RTX CUDA and optional OptiX architecture remains authoritative. Initial implementation targets fixed scene sizes with one thread per pixel, matching current dispatch. Do not prematurely migrate to a generic GPU framework or rewrite Kerr. Use per-model kernel symbols so existing render modes retain current instruction paths.

- [x] Reproduce existing `multi_throat_benchmark`, `multi_throat_ray_statistics` and pinned-PTX A/B from `src/compute/pipeline.rs`; run full-frame profile in actual app. Capture compiler version, GPU model, driver, resolution, render scale, jitter, max steps/crossings, scene parameters, warmup and frame count. Record median and p95 of ≥100 timed frames after warmup, at 960×540 and one higher resolution. Distinguish kernel timing, CPU upload, accumulation and whole-frame timing. Do not compare moving and still accumulation frames without explanation. Done (M6): whole-frame medians and p95 of 120 frames after 12 warm-up, at 960×540 and 1920×1080 windows (render scale 0.5), same-run interleaved against a 3d76e8b build, plus per-kernel PTX comparison; GPU, driver, ptxas and scenes recorded in `RENDERING_PERFORMANCE.md` (Advanced wormholes). `multi_throat_benchmark` (pinned-PTX A/B within ±1%) and `multi_throat_ray_statistics` (identical rows) were rerun. Kernel-only CUDA-event times come from `advanced_wormhole_kernel_benchmark`, and an Nsight Systems CUDA trace of the app splits each phase's frame into render kernel, accumulation (≈2 µs), camera upload (<1 µs) and readback (≈19 µs), the rest being host frame work. Still (jittered) and moving phases are reported separately.
- [x] Initial targets on reference RTX-class hardware: preserve existing mode median within 5% and p95 within 10% of same-run baseline; if unchanged kernels prove identical PTX, still test dispatch/whole-frame overhead. For rotating baseline aim median ≤3× existing multi-throat kernel for comparable scene and error, and ≥30 FPS at 960×540 whole-frame (p95 ≤33.3 ms) on the chosen reference GPU. For small flat network ≤8 regions/16 mouths, target ≤2× existing multi-throat full-frame time for one/few crossings; smooth/rotating collar network target ≤4× comparable single rotating collar for ordinary 1–3 crossing scenes. These are optimization goals, not claimed hardware-independent guarantees. Log whether targets are met and actual limits. Done (M6), RTX 4090: existing modes within 5% median and 10% p95 of the same-run baseline (worst +4.9% median, multi-throat at 1920×1080) with identical PTX; rotating 0.9–1.2× multi-throat, p95 ≤ 5.4 ms; flat network ≤ 1× multi-throat; rotating collar 1.3–1.6× the rotating view and 1.8–2.1× the static collar. See `RENDERING_PERFORMANCE.md` (Advanced wormholes).
- [x] Count mean/p95 steps, retries, crossings, unresolved proportions and null errors, memory bandwidth, registers/thread, local-memory spills, occupancy and warp divergence. Use Nsight Compute/Systems where available and compare wall-clock frame times. Profile camera close to critical rings and inside cavities, not just easy far views. Done (M6): registers and stack (rotating 69, network 90 with a 344-byte stack, no spills); theoretical occupancy 67/50/33% (multi-throat/rotating/network) from `cuOccupancyMaxActiveBlocksPerMultiprocessor`; `advanced_wormhole_ray_statistics` records mean/p95/max steps, turns, crossings, outcome shares and null residuals for the rotating view (including the Ellis critical ring and double-throat cavity at l = 0) and every network scene, plus cameras inside collars at s = 0, all set against kernel-only times. Fixed-step RK4 has no retries. Nsight Compute (`--set full`, 27 scenes at 960×540 including the critical ring, the cavity and every in-collar camera): no local-memory spill requests, DRAM throughput under 4% of peak (compute-bound), achieved occupancy 80–98% of theoretical and 29.3–32 active threads per warp instruction wherever every ray integrates; collars seen from outside drop to 15–26% occupancy and 22.6–26.7 threads per warp instruction (long-ray tail). Wall-clock frame times are in the item above. See `RENDERING_PERFORMANCE.md` (Nsight Compute).
- [x] Use fixed-size arrays and packed scene descriptors, cache immutable geometry, no per-frame host/device allocation for unchanged topology. Keep `p_t`, spin axis, region descriptor and metric constants in registers where appropriate. Evaluate Q/Q' once per RHS; avoid generic matrix inversion and repeated transcendental calls. Pole-free n,A adds state vs planar solver; investigate exact rotation update or analytic monotone legs only after reference parity. Specialized zero-spin dispatch. Flat exteriors skip ODE entirely with analytic intersections. Done: fixed-capacity `Network` (16 mouths), `[f32; 4]` rows, descriptor uploaded on change only, j = 0 dispatch to `bh_multi_throat`, flat legs analytic.
- [x] Start linear intersection over small mouth lists. Only introduce per-region BVH/OptiX after measured crossover and prove earliest event ordering under exact/floating-point conditions. A geodesic step is curved; a straight segment approximation must have a justified conservative envelope or refinement. RT core hit is not proof of curved-ray intersection. Compare software reference and accelerated path including grazing events and same-region loops. Done: linear tests over at most 16 mouths; no BVH or OptiX path.
- [x] Consider wavefront continuation/compaction for expensive multi-crossing rays only after monolithic implementation. Measure queue memory, divergence and transfer overhead, preserve deterministic ray state. No silent reduction of precision, step budget or coverage to improve performance; report numerical quality jointly with time. Not needed so far: monolithic kernels meet the targets. Nsight Compute locates the only candidate: collars seen from outside, where the few rays that enter hold their blocks (occupancy 15–26% of a 33% limit, SM throughput 6–29%). Considered and not adopted (M6, user decision): those collars cost 0.68–4.96 ms of kernel time and whole frames 3–6 ms against 33.3 ms, so every target holds; compaction's queue memory and determinism work would buy back only part of a few milliseconds.

## 11. Implementation milestones and release gates

| Milestone | Deliverable | Exit requirement |
|---|---|---|
| M0 | Baseline audit, architecture and test fixtures | Current SHA, CPU/GPU/Lean status and baseline recorded; no untracked regressions. |
| M1 | CPU rotating prescribed metric | Derivatives, tetrad, pole-safe Hamiltonian, independent reference and A1–A6 tests. |
| M2 | CUDA rotating view | Real rendered two-ended sky, signed camera, spin presets, diagnostics; actual GPU parity, PTX, relevant proofs and regression gates. |
| M3 | CPU/GPU thin-shell network | Deterministic multi-region scenes, reciprocal oriented maps, event selection, camera crossing, sky atlas, loop guards; A7/A9–A11. |
| M4 | Smooth collar network | Verified joins and finite tunnel time, curved null geodesics, lensing, multi-end rendering, proofs/fixtures and A8/A12. |
| M5 | Rotating collar network | Independent per-edge spin, matching and exact zero-spin limits, multiple crossings, frame correctness, combined regression/performance. |
| M6 | Documentation, proofs, benchmark review | Mandatory features M1–M5 complete, relevant real proofs/audit and numeric gates recorded, release notes and controls. No unsupported stability claim. |
| M7+ | Stretch models §7 | One separately scoped model at a time, selected published reference and independent oracle, physical assumptions and data licensing. |

### Risk register

| Risk | Mitigation |
|---|---|
| Polar singularity / chart mirroring | Pole-free angular state for radial-only rotation; explicit overlap Jacobians for generic axisymmetry; direction-labelled skies and reversibility tests. |
| Incorrect sign conventions for past-directed rays | Single documented convention, tetrad measured energy checks, radial retarded-time analytic fixture, test spin reversal and negative p_t in permitted ergoregions. |
| False trapping or horizon classification | Distinguish unresolved statuses, proven allowed components only, no borrowed Kerr capture criteria. |
| Metric or tangent discontinuity | Validate matching induced metric, normal orientation and join derivatives; treat thin-shell stress correctly; reject arbitrary gluing. |
| GPU hang from graph cycles | Total steps, affine, crossings and event retry caps; positive-progress tests; explicit unresolved status. |
| CUDA ABI drift / stale PTX | Versioned POD layouts, test kernel, fingerprint coverage, regeneration and loading tests. |
| Overfitting numerical fixtures | Independent reference, property/fuzz tests, convergence, analytic cases and dense critical samples. |
| Research overclaim | Label prescribed/phenomenological/semiclassical models, sources and proof limits; don't pretend stationary geometry implies stability. |
| Unavailable numerical rotating Ellis data | Keep stretch phase blocked until provenance/licensing/PDE validation exists, no fabricated dataset. |

## 12. Scientific references and source-to-implementation mapping

These links were verified against the primary literature records or repository sources during preparation. The proposed rational rotating profile, polynomial collar and compact-support shift are engineering choices derived in this specification; do not attribute them verbatim to the cited papers.

1. Edward Teo (1998), **Rotating traversable wormholes**, Phys. Rev. D 58, 024014. [arXiv:gr-qc/9803098](https://arxiv.org/abs/gr-qc/9803098), [DOI](https://doi.org/10.1103/PhysRevD.58.024014). Stationary axisymmetric ansatz and traversability constraints; basis for §3 and general Teo stretch.
2. Burkhard Kleihaus and Jutta Kunz (2014), **Rotating Ellis Wormholes in Four Dimensions**, Phys. Rev. D 90, 121503. [arXiv:1409.1503](https://arxiv.org/abs/1409.1503), [DOI](https://doi.org/10.1103/PhysRevD.90.121503). Numerical rotating phantom-scalar solutions; do not mislabel the prescribed profile as this solution.
3. Petya G. Nedkova, Vassil K. Tinchev, and Stoytcho S. Yazadjiev (2013), **Shadow of a rotating traversable wormhole**, Phys. Rev. D 88, 124019. [arXiv:1307.7647](https://arxiv.org/abs/1307.7647), [DOI](https://doi.org/10.1103/PhysRevD.88.124019). Comparative rotating lensing tests after matching exact model.
4. Rajibul Shaikh (2018), **Shadows of rotating wormholes**, Phys. Rev. D 98, 024044. [arXiv:1803.11422](https://arxiv.org/abs/1803.11422), [DOI](https://doi.org/10.1103/PhysRevD.98.024044). Throat contributions to critical/shadow boundaries; avoid treating all critical structures as Kerr photon orbits.
5. Roberto Emparan, Brianna Grado-White, Donald Marolf, and Marija Tomašević (2021), **Multi-mouth traversable wormholes**, JHEP 05, 032. [arXiv:2012.07821](https://arxiv.org/abs/2012.07821), [DOI](https://doi.org/10.1007/JHEP05%282021%29032). Genuine multi-mouth topology with quantum backreaction; distinct from pairwise graph networks.
6. Matt Visser (1989), **Traversable wormholes: Some simple examples**, Phys. Rev. D 39, 3182–3184. [DOI](https://doi.org/10.1103/PhysRevD.39.3182). Cut-and-paste thin-shell motivation.
7. Eric Poisson and Matt Visser (1995), **Thin-shell wormholes: Linearization stability**, Phys. Rev. D 52, 7318. [arXiv:gr-qc/9506083](https://arxiv.org/abs/gr-qc/9506083), [DOI](https://doi.org/10.1103/PhysRevD.52.7318). Shell conditions and stability distinctions.
8. Alex Simpson and Matt Visser (2019), **Black-bounce to traversable wormhole**, JCAP 02, 042. [arXiv:1812.07114](https://arxiv.org/abs/1812.07114), [DOI](https://doi.org/10.1088/1475-7516/2019/02/042). Static mass and bounce/stretch model; horizon-free domain required.
9. Jacopo Mazza, Edgardo Franzin, and Stefano Liberati (2021), **A novel family of rotating black hole mimickers**, JCAP 04, 082. [arXiv:2102.01105](https://arxiv.org/abs/2102.01105), [DOI](https://doi.org/10.1088/1475-7516/2021/04/082). Use revised arXiv version (2024 corrections); rotating black-bounce causal regimes.
10. K. A. Bronnikov and collaborators (2019), **On gravitational lensing by symmetric and asymmetric wormholes**. [arXiv:1812.05704](https://arxiv.org/abs/1812.05704). Asymmetric anti-Fisher and other models; check normalization and exact metric before implementation.
11. Fech Scen Khoo et al. (2024), **Quasinormal modes of rapidly rotating Ellis-Bronnikov wormholes**, Phys. Rev. D 109, 084013. [DOI](https://doi.org/10.1103/PhysRevD.109.084013). Numerical backgrounds and perturbations; motivation for not assuming stability.
12. Oliver James, Eugenie von Tunzelmann, Paul Franklin, and Kip S. Thorne (2015), **Visualizing Interstellar's Wormhole**, Am. J. Phys. [arXiv:1502.03809](https://arxiv.org/abs/1502.03809). Camera tetrad, backward null integration and two-end sky rendering.
13. Michael S. Morris and Kip S. Thorne (1988), **Wormholes in spacetime and their use for interstellar travel: A tool for teaching general relativity**, Am. J. Phys. 56, 395. [DOI](https://doi.org/10.1119/1.15620). Traversability, energy conditions, throat geometry.

Repository sources: [pinned commit](https://github.com/gregorycarnegie/black_hole/tree/3d76e8b270ebaae23453e3fa9bfff78381812881), [README](https://github.com/gregorycarnegie/black_hole/blob/main/README.md), [prior multithroat spec](https://github.com/gregorycarnegie/black_hole/blob/main/MULTI_THROAT_WORMHOLE_IMPLEMENTATION.md), [host profiles](https://github.com/gregorycarnegie/black_hole/blob/main/src/wormhole.rs), [shared solver](https://github.com/gregorycarnegie/black_hole/blob/main/src/wormhole/shared.rs), [observer](https://github.com/gregorycarnegie/black_hole/blob/main/src/throats.rs), [pipeline](https://github.com/gregorycarnegie/black_hole/blob/main/src/compute/pipeline.rs), [kernel source](https://github.com/gregorycarnegie/black_hole/blob/main/tools/cuda/kernels.rs), [contributing](https://github.com/gregorycarnegie/black_hole/blob/main/CONTRIBUTING.md), [proof obligations](https://github.com/gregorycarnegie/black_hole/blob/main/verification/OBLIGATIONS.md). If any mutable main link changes, use pinned commit path or actual current checkout.

## 13. Definition of done and coding-agent handoff

Do not stop after creating a plan, adding placeholder modules or rendering one attractive image. Implement M0–M6 in order, with each mode usable in the existing executable. Preserve Kerr, binary, Ellis, multi-throat and Einstein–Rosen. Provide regenerated CUDA PTX, proof/fixture changes, real tests and documented benchmark results. If a tool or dataset is unavailable, implement/test everything possible and explicitly list incomplete gates instead of inventing success. Stretch models are separate follow-on work.

At final handoff provide: baseline and final commit/working-tree state; files changed; exact commands and outcomes; implemented geometry labels and parameter domains; reference/CPU/GPU error distributions, resolved coverage, critical bands, event tests; Lean theorem/axiom audit status; actual GPU benchmarks and regression comparisons; representative scene images or paths; unsupported features and remaining checklist items. Update checkboxes only when backed by evidence. Do not commit generated benchmark artifacts or unrelated changes unless appropriate for the repository and authorized. The specification is a plan, not evidence of implementation, physical stability or observed wormholes.
