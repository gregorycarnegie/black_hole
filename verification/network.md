# Ray-traced wormhole network: thin shells, smooth and rotating collars

The network view (`W`, after the rotating view) traces light through flat regions joined at spherical mouths. Each region is flat space with closed balls removed. The mouths are glued in pairs, either between two regions or within one region (a handle). A pair is joined either by a thin shell (L = 0) or by a smooth collar of length 2L (below). At a thin shell the joined metric is continuous but not differentiable: the shell is a thin layer of exotic matter. A collar spreads that matter over |s| < L. Neither is a vacuum wormhole, and no construction, stability or traversability of either is claimed.

## Model

```
ds² = -dt² + dX²                         in each region, outside its mouths
n_B = O n_A,  X_B = c_B + a n_B,  t_B = t_A   at a pair (A, B) of radius a
O = R diag(-1, 1, 1),  R a rotation,  det O = -1
```

- Both mouths of a pair have radius a, so the induced metrics a² dΩ² of the two spheres agree under n ↦ O n.
- The pair's rotation vector sets R (Rodrigues). The partner holds the exact transpose of the binary32 O, so the two directions of the gluing stay inverse in binary32 too.
- det O = -1 makes the joined space orientable: crossing turns the inward normal outward without a mirror image.
- A crossing takes no coordinate time.

For a static shell of radius a in flat space, the Israel junction conditions give surface energy density σ = -1/(2πa) and surface pressure P = 1/(4πa) (G = c = 1). σ < 0 is the exotic matter. Neither is used by the renderer; both follow from M = 0 in the standard thin-shell formulas.

## Rays

A past-directed ray with energy 1 is a straight line X(s) = X₀ + s d, t = t₀ - s, |d| = 1. At a mouth A with outward normal n and d·n < 0, it continues on B's side as

```
d_B = O (d - 2 (d·n) n)
```

so the tangential part maps by O and the normal part turns outward. The binary32 tracer (`src/wormhole/network/shared.rs`, included verbatim in the CUDA kernels) finds the first mouth of the region the ray enters, crosses it, skips the partner's exit root, and repeats.

- The entry distance uses the perpendicular distance h from the centre to the line: b² - c = (a - h)(a + h), and the near root is c / (-b + √(b² - c)), with no cancellation.
- A ray within a few binary32 ulps of tangent, or reaching two mouths at nearly the same distance, is `UNRESOLVED_EVENT` (magenta), not guessed.
- After 32 crossings the ray stops as `UNRESOLVED_CROSSINGS` (red in the outcome view). This is a budget, not a claim that the ray is trapped.
- A ray that enters no mouth is `ESCAPED` and takes its region's sky in its final direction.

## Smooth collars

A pair with L > 0 replaces the shell by a collar, |s| ≤ L, with throat radius a:

```
ds² = -dt² + ds² + R(s)² dΩ²,   R(s) = a + L x² (3/4 - x²/8),   x = s/L
R(±L) = r_join = a + 5L/8,   R'(±L) = ±1,   R''(±L) = 0
```

- The mouths' balls have radius r_join, and the collar continues the flat exterior r = r_join + |s| - L to second order, so the curvature is continuous at the join. R''' jumps there.
- R ≥ a, with its only minimum at the throat s = 0. R'' = 3(L² - s²)/(2L³) > 0 inside, so for a radial null vector G(k, k) = -2R''/R < 0: the null energy condition fails throughout the collar.
- L/a ∈ [0.25, 8]; validation checks the r_join balls for overlap.
- s = -L is end 0 of the pair, s = +L end 1. Collar vectors are end 0's exterior vectors; end 1's are mapped by Oᵀ after the same normal flip as a thin shell, so the thin shell is exactly L = 0.

A null ray with unit energy and impact b moves in the plane of n and its tangential direction e: p² + b²/R² = 1 with p = ds/dλ, p' = b² R'/R³ and φ' = b/R². Entering at a join, n_c = T n, v = T d (with the end-1 flip), p = -v·n_c and b = R |v - (v·n_c) n_c|. The binary32 tracer integrates [s, p, φ] by RK4 with step 0.025 min(a, L), stopping when |s| ≥ L moving outwards, then backs along the straight exterior ray to the r_join sphere. The exact outcome is set by b against a: b < a transmits, b > a turns at R(s) = b and returns through the same end.

- |b - a| ≤ 2·10⁻⁵ a is `UNRESOLVED_CRITICAL` (violet in the outcome view): too close to the throat's circular orbit to decide in binary32.
- More than 65 536 collar steps is `UNRESOLVED_BUDGET` (orange).
- |p² + b²/R² - 1| > 10⁻⁴, or leaving through the end the exact outcome rules out, is `UNRESOLVED_NUMERICAL` (yellow).
- The heatmap shows collar RK4 steps (2000 = full scale); thin-shell crossings cost none.

The f64 reference integrates the collar passage in closed form by tanh-sinh quadrature (Δφ and Δλ from turning point or end to end). The camera walk uses binary64 RK4 with step 0.002 min(a, L) and parallel-transports its frame: the plane of n and e is totally geodesic, so its normal n × e stays parallel. The camera may stop inside a collar; then the kernel starts its rays there (`region = COLLAR + pair`, the camera's unit n and its s).

## Rotating collars

A pair may also spin: spin j with |j| ≤ 0.45 about a unit axis (y by default), J = j a², and a collar of L > 0. Inside the collar the frame is dragged about the axis; outside it nothing changes:

```
ds² = -dt² + ds² + R² (dθ² + sin²θ (dφ - ω dt)²),   θ from the spin axis
ω(s) = 2 J W(s) / R(s)³,   W = (1 - x²)³ for |x| < 1,   ω = 0 for |s| ≥ L
```

- W, W' and W'' vanish at x = ±1, so ω meets the static exterior to second order. |ω| R ≤ 2|j| < 1, so g_tt < 0 everywhere: there is no ergoregion. The spatial metric is the static collar's, so the camera walk is unchanged.
- A ray keeps E = 1 at the camera's frame (its local energy is rescaled so the tracer's P = 1), the total angular momentum K and L_z about the axis. Then p² + K/R² = (1 + ω L_z)², and it reaches s only where V(s) = √K/R - ω L_z = √K/R - c W/R³ ≤ 1, c = 2 J L_z.
- The binary32 tracer integrates [s, p, χ, ψ, τ] by RK4: χ' = √K/R² is the angle in the co-rotating orbital plane, ψ' = -ω(1 + ω L_z) the turn about the axis and τ' = -ω L_z the coordinate-time lag. The exit position and direction are the static collar's, rotated by ψ about the axis (Rodrigues). `time` is -distance + Σ (τ - λ) over the collars, no longer -distance.
- The step is the static step divided by 1 + 2|J| |L_z|/a³, so rays co-rotating fast near the throat take smaller steps. With j = 0 it is the static step exactly, and the result is bit for bit the static collar's.
- Which end the ray leaves by is decided before integrating, from the maximum of V between the ray and each end. With c ≤ 0 (L_z against the spin) V decreases in |s|, so the maximum is V at the start. With c > 0 the range is halved depth first (at most 24 levels, 2048 refinements) under the bound V ≤ √K/R(lo) - c W(hi)/R(hi)³ on [lo, hi], until every piece is below 1 - 2·10⁻⁵ or a point is above 1 + 2·10⁻⁵. A maximum within that band, or a refinement budget spent, is `UNRESOLVED_CRITICAL`; p = 0 at the start is too.
- Blocked both ways is `TRAPPED` (status 8): the ray circles inside the collar for ever. It is possible only with the camera inside a fast co-rotating collar. The sky view shows it black and the outcome view green.

The f64 reference finds V's maximum by a 20 000-point scan refined by bisection, then integrates χ, ψ, λ and τ by tanh-sinh quadrature, with F linearised near a turning point.

The integrator is fixed-step RK4, not the adaptive DP5(4) the plan asks for (§6): the fixed step, with the L_z scaling above, keeps the null residual below 10⁻⁴ on every tested ray, and an error-controlled step has not been needed yet.

Region r shows skybox (current + r) mod n of the n loaded. Regions 0 and 1 use the near and far sky buffers; every other distinct sky is copied once into a packed buffer, and a per-region table holds [source | flags, pixel offset, width, height] (`src/compute/network_sky.rs`). The host refuses pixel counts, offsets and byte totals that overflow, and before upload turns any packed entry outside the buffer into a fallback (`network_sky::within`), so the kernel never reads outside it. A region past the n-th repeats a sky and a sky still loading shows the near one; both are tinted by `region_tint` and named on the status line's Skies list. `network_image_selects_region_skies_like_the_host` checks region 2's packed sky, at a non-zero offset, pixel by pixel against host traces. The outcome view (`V`) colours each ray by its final region, dimmer per crossing.

## Collar glow

`D` turns on an optional glow in every smooth collar (plan item 276): test dust of density n(s) = 0.5 (1 - (s/L)²)³, at rest for the collar's Eulerian observers U = ∂t + ω∂φ (∂t in a static collar). The density and its first two derivatives vanish at the joins, so the dust meets the empty exterior smoothly and nothing flows through a join. U is unit and geodesic and the dust is stationary, so the flow needs no evolution. Each step of the collar integrator adds j/u at its midpoint to the intensity, where j = n (1 + cos 2πt_e/8)/2 flashes with period 8 at the emission time t_e = τ - λ, the camera's clock minus the light's travel time. u = 1 + ωL_z is the frequency the dust measures, which stays positive because |ω|R < 1. Intensity is never reset at a mouth or a join. The glow is shown as 0.2 I (1, 0.45, 0.12) over the sky.

The light is linearly polarized along ∂s projected on the screen, with degree 0.6 K/(Ru)². The renderer carries the camera's screen axis e1 (its right, made orthogonal to the pixel's ray) back along the ray and reports Stokes Q and U on (e1, d × e1). At a mouth e1 goes through the same tangent map as the direction. Through a static collar the exact transport follows from the reflection symmetry of the ray's orbit plane: the parts of e1 along the plane's normal b and along b × v̂ are constant, so no transport ODE is integrated. A rotating collar has no such symmetry, so a ray that gathers glow there reports `polarized = false` and the polarization views show it grey. The spec allows disabling an unsupported control rather than faking it. The intensity is still exact there.

Tests (`glow_tests.rs`, and the GPU test `network_cuda_glow_matches_host`):
- The radial ray's glow matches the retarded-time integral, and differs from the instantaneous one.
- A thin shell carries e1 like the direction.
- In the static collar, 24 rays from the join agree within 2·10⁻⁴ with an independent binary64 integration of the geodesic and of parallel transport f' = -Γ(k, f).
- Rotating collars glow but report no polarization.
- 1000 random rays in every scene: the glow never changes the ray, intensities are finite and nonnegative, and the degree is at most 0.6.
- On the GPU, 12 696 rays (6 650 glowing) agree with the host within 8.4·10⁻⁶.
- In `network_image_selects_region_skies_like_the_host`, the kernel's pixels match host colours within 2·10⁻³ in the smooth and rotating collars, with the glow on over labelled skies and in the polarization-angle view: 6 864 glowing, 1 960 polarized and 1 992 grey pixels. Raising the host's glow factor from 0.2 to 0.25 fails it.

With the glow off the collar loop has no glow branch (a const-generic copy). `advanced_wormhole_kernel_benchmark` against the previous kernel, in the same session, measured static collars +0.6–1.7%, rotating collars unchanged and flat scenes about +3 µs at 1920×1080 for e1.

The benchmark also times each scene with the renderer's parallax markers (`render_descriptor`) beside the vacuum descriptor. At 1920×1080 markers cost the static collars 0–4% (smooth 1.541 → 1.567 ms, three ends 0.903 → 0.937 ms), the rotating collars under 1%, and the thin-shell scenes 25–70% of a small time (cycle of three 0.105 → 0.176 ms); a scene without mouths has no markers and is unchanged.

## Scenes and controls

The view opens on the smooth collar, whose curved throat lenses; a thin shell's exterior is exactly flat, so its mouth is a sharp disc holding the whole other sky, compressed toward the rim like a mirror ball.

Around every mouth the renderer places four checkered marker spheres, in its own region at 1.7 r_join along ±x (red, yellow) and ±y (green, blue), of radius 0.3 r_join, each kept only if it clears every ball and earlier marker by a tenth of the sum of radii (`Validated::render_descriptor`). They are opaque test objects with no gravity, there for parallax: seen through a mouth they sit at real depth behind the partner, on the straight continuation of the ray (`markers_behind_a_thin_shell_lie_on_the_continued_ray`). A ray that meets one first stops with status `HIT`; rays that miss them are traced exactly as without them (proptest, 1000 rays over every scene), and the GPU image matches the host shading on 1 248 marker pixels. The camera walk and mouse picking ignore them.

`L` cycles the deterministic scenes of the plan (§4.4):

| Scene | Regions | Mouths |
|---|---|---|
| Single pair | 2 | one pair at the origins, a = 2 |
| Three ends | 3 | region 0 at x = ±5 to regions 1 and 2 |
| Same-universe handle | 1 | x = -6 and x = +6 of region 0 |
| Cycle of three | 3 | 0 → 1 → 2 → 0 |
| Earliest event | 3 | the nearer mouth has the higher index |
| No mouths | 1 | none: the sky is unlensed |
| Smooth collar | 2 | one pair, a = 2, L = 4 (r_join = 4.5), camera at z = 12 |
| Thin shell of the collar's join radius | 2 | one thin pair, a = 4.5, for comparison |
| Three ends by collars | 3 | region 0 at x = ±12 to regions 1 and 2, camera at z = 30 |
| Rotating collar | 2 | the smooth collar with j = 0.2 about y |
| Three ends by counter-rotating collars | 3 | the three ends by collars, j = +0.2 about y at x = -12 and j = -0.2 about x at x = +12 |

`Tab` selects the pair to edit (RB on a controller); the status line shows it, its join and twist. `Y`/`U` twist it about z by ∓15°. `A`/`S` change its spin by ∓0.05, wrapping at ±0.45 (D-pad left steps it up); a thin shell refuses a spin. `J`/`K` step its collar length L/a through 0 (a thin shell), 0.5, 1, 2, 4 and 8, wrapping (the right-stick click steps it up). The status line lists the spins. `T` turns around. Up/Down or scroll walk the camera along its view, through any mouth or collar on the way; the frame crosses with the same map, so the camera stays upright and consistent. Inside a collar the status line shows the pair and s. The camera is moved by hand: it is not an evolved timelike geodesic. Right-drag looks around. A controller works too.

Every scene and every edit is validated on the host in binary64 and again after rounding to binary32: region and mouth counts, radii in [0.05, 100], collar lengths L/a in [0.25, 8] or 0, spins |j| ≤ 0.45 only on collars, unit spin axes, finite centres within ±1000, an orthogonal binary32 O with det -1, and disjoint balls in each region with a relative gap of 10⁻³. An edit must also leave the camera outside every ball and, inside a collar, at |s| < L. A refused edit keeps the last valid scene and shows the reason.

## Checks

The f64 reference (`src/wormhole/network/reference.rs`) shares no code with the binary32 tracer. It reads the binary64 scene, finds entries from each centre's closest approach, and maps with the binary64 pair maps.

| Check | Result (RTX 4090, driver 621.01) |
|---|---|
| Descriptor layout | `Mouth` 112 B, `Marker` 32 B, `Network` 2832 B, no padding; ABI version 4 |
| Every scene validates; maps orthogonal, det -1, partners exact transposes | yes |
| Hand-computed scenes (central ray, oblique crossing, three ends, handle, cycle budget, earliest event, no mouths) | exact distances and regions to ≤ 1e-5 |
| Grazing and on-sphere rays | flagged, or crossing only when pointing inwards |
| Invalid scenes: overlapping, touching or self-overlapping balls, bad radius, collar length or overlapping r_join balls, region or counts, NaN centre, infinite rotation, camera inside a ball | refused with the reason |
| Radial ray through a collar | Δλ = 2L to 1e-13, Δφ = 0 |
| Impact cases b = 0, 1, 1.99 (transmit), 2.01, 3, 4.45 (turn back), 4.6 (miss) at a = 2 | as predicted |
| b = a (1 ± 10⁻⁶) | `UNRESOLVED_CRITICAL` |
| Tanh-sinh quadrature vs the binary64 walk | ≤ 1e-8 (scaled by min(\|b - a\|/a, 1)) |
| Camera walk through a collar | frame orthonormal and right-handed to 1e-9; turning round at the throat returns |
| Binary32 rays started inside a collar vs the walk | position, s, direction ≤ 1e-4; `REACHED` at the requested distance |
| Proptest, 2000 crossings: isometry, orientation, outward exit, inverse | ≤ 1e-12 |
| Proptest, 2000 rays over all eleven scenes: binary32 vs reference | same status, region and crossings; direction, distance and time ≤ 2e-5 per crossing, divided by min(\|b - a\|/a, 1) |
| Zero spin | bit for bit the static collar; time = -distance |
| Radial ray through the rotating collar (j = 0.2) | turn ψ = -∫ω ds matches Simpson's rule to 1e-10 (reference), 2e-5 (binary32) |
| Spin reversed (mirror x → -x) | mirrored rays; time unchanged to 1e-4 |
| Proptest, 500 rays: the barrier vs a dense f64 scan of V | OPEN below 1 - 1e-4, BLOCKED above 1 + 1e-4 |
| Certified `TRAPPED` rays at j = 0.45 | integrated 200 affine units towards each end: never leave |
| 1 200 rays from the origin of the counter-rotating three ends | binary32 matches the reference (status, region, crossings, direction, time); rays that turn back from one collar into the other exist; changing pair 1's axis moves exactly the rays that reach pair 1 |
| Per-pair edits in the view | twist, spin and length change only the selected pair; a length that swallows the camera, or leaves it outside its collar, is refused |
| Proptest: arbitrary rays | no panic, ≤ 32 crossings, finite escapes |
| Unresolved events on ordinary views | ≤ 0.1 % |
| Mutation: a sign flipped in the pair map | caught |
| MN4 exact fixtures, `network-crossing.csv` (7 crossings at both ends under six rational gluings, a miss, a ray moving away, an exact tangent) | binary32 tracer ≤ 6.4e-7, binary64 reference ≤ 1.5e-15, GPU ≤ 6.1e-7 (relative to 1 + \|exact\|, over distance, time, exit point and direction); same status, region and crossings. The exact tangent touches without entering: the reference lets it pass and the binary32 tracer flags it `UNRESOLVED_EVENT` |
| MN4 exact fixtures, `network-collar.csv` (10 samples of R, R', ω, ω' over a, L, j, s, joins included) | binary32 host within 1e-6 relative; GPU R and ω within 1e-6 (`network_cuda_matches_lean_checked_fixtures`) |
| GPU vs host, `network_cuda_matches_host_traces` | 13 464 rays over every scene, including starts inside each collar (214 618 collar steps): same status, region and crossings, steps within 2; relative difference ≤ 8.5e-5; 0 reference mismatches |
| GPU image vs host, `network_image_selects_region_skies_like_the_host` | 49 370 labelled pixels over eight scene/flag cases (four with collars, two rotating), 0 mismatched, all three regions seen |

Whole frame (`--profile-renderer --profile-view network`, Single pair): median 1.78–2.29 ms, p95 ≤ 3.5 ms. It is the same at a 1920×1080 window, so this frame is bound by fixed per-frame work; the 1.65–1.78 ms measured before rotating collars is within that spread. Same-run A/B and register counts are in [RENDERING_PERFORMANCE.md](../RENDERING_PERFORMANCE.md) (Advanced wormholes). `--profile-view collar` (Smooth collar): median 2.38–2.81 ms, p95 ≤ 3.5 ms. `--profile-view rotating-collar` (Rotating collar): median 4.66–5.66 ms, p95 ≤ 6.9 ms, about twice the static collar (the plan allows 4×). Multi-throat in an earlier session: median 2.4–3.3 ms.

## Lean

`BlackHole/Network.lean` proves obligations MN1 and MN2, and `BlackHole/Collar.lean` MN3, and `BlackHole/NetworkTransfer.lean` MN5, of [OBLIGATIONS.md](OBLIGATIONS.md) in exact real arithmetic. All three build, pass `Audit.lean` (standard axioms only) and replay in the kernel with `lake env leanchecker -v BlackHole.Network BlackHole.Collar BlackHole.NetworkTransfer` (with `LEAN_NUM_THREADS=1`). They prove:

- the sphere quadratic, b² - c = (a - h)(a + h), the cancellation-free near root, that it is ahead and is the first contact, that a ray moving away never enters, that h < a enters the open ball, h = a only touches and h > a never meets, and that a ray leaving an enclosing ball never returns,
- that the crossing keeps every dot product (so |d| and nullness), turns inward into outward, maps tangent vectors by O, and is undone by the partner's Oᵀ, and that O = R diag(-1, 1, 1) is orthogonal with det -1,
- that t decreases along a past-directed chain (strictly with a nonzero leg), and that a closed future-directed causal chain with zero-time crossings has zero length,
- for the collar: R' and R'' as derivatives, the join values R(±L) = a + 5L/8, R'(±L) = ±1, R''(±L) = 0, R ≥ a with equality only at s = 0, R > 0, R'' > 0 inside, so -2R''/R < 0; that the ray equations conserve p² + b²/R²; that b < a never turns; that a radial ray crosses in 2L; and that a unit direction entering at the join satisfies the collar's null condition,
- for rotating collars: W, W' and W'' as derivatives, vanishing at ±L, and that a product W f then vanishes to second order (so ω, ω', ω'' do, f = 2J/R³ being differentiable there); 0 ≤ W ≤ 1 and W antitone in s²; |ω| R < 1 for |j| < 1/2 (no ergoregion); R(s₂) - R(s₁) = (s₂² - s₁²)(6L² - s₁² - s₂²)/(8L³), so R increases in s²; W/R³ decreases in s²; with c ≤ 0, V decreases in s² (the maximum is at the start); with c ≥ 0, V ≤ √K/R(lo) - c W(hi)/R(hi)³ on lo ≤ |s| ≤ hi (the barrier's bound).
- for transfer and polarization (MN5): the mouth's tangent map keeps t and sends d through the crossing, so it is a Lorentz map fixing the static observer: nullness, a polarization's transversality g(k, f) = 0, its screen norm g(f, f) = 1, its static gauge and the frequency ν = -g(k, ∂t) all carry over, and with I/ν³ conserved the intensity is unchanged at a mouth; a current's flux out of one mouth is the flux into its partner, which is the flow condition at a join rather than equality of values; exact Levi-Civita parallel transport of any chart metric keeps every pairing, so transversality and screen norm hold along legs and collars; and the collar's R_ab k^a k^b = -2R''/R for k = ∂t + ∂s, computed from the metric and its derivatives with `Curvature.ricci`, so the null energy condition's failure is derived, not quoted. These are statements about the exact flow.
- for the collar glow (item 276, also in `NetworkTransfer.lean`):
  - The rotating collar's metric has the stated inverse (`rotating_inverse`).
  - The Eulerian U = ∂t + ω∂φ is unit, with covector -dt (`eulerian_unit`).
  - Dust at rest for U is geodesic: Γ^a_bc U^b U^c = 0 from `Curvature.christoffel` with the metric's derivative data (`eulerian_geodesic`); at ω = 0 this is ∂t in the static collar (`static_dust_geodesic`).
  - The dust's current is divergence-free (`dust_continuity`).
  - The density vanishes to second order at the joins (`glow_joins`).
  - A null k with k_t = -1 has g⁻¹(k, k) = -u² + k_s² + k_θ²/R² + k_φ²/(R² sin²θ) (`rotating_null`).
  - The measured frequency u is positive wherever |ω|R < 1 (`emitter_frequency_pos`; `Collar.no_ergoregion` gives that bound).

`BlackHole/NetworkFixture.lean` covers MN4. The kernel recomputes every output column of `fixtures/network-crossing.csv` and `fixtures/network-collar.csv` from the row's input columns (`crossing_fixture_checked`, `collar_fixture_checked`). It also checks each row's side conditions: unit d and k, cos² + sin² = 1, O orthogonal with det O = -1, and a rational witness r ≥ 0 with r² = b² - c for every crossing. Every hit is built from its point, so √(b² - c) = a\|d·n\| is rational and no value is rounded. General theorems tie the rational formulas to the real ones: `rational_near_root` (c/(r - b) is the near root -b - √(b² - c) of MN1), `crossQ_correspondence` (the crossing is `Network.crossDir`), the casts of R, R', W and W', `drag_correspondence` (ω = 2ja²W/R³) and `drag_deriv` (the fixture's ω' is ω's derivative where R ≠ 0). The Rust tests compare the binary32 tracer, the binary64 reference and the GPU (`bh_test_wormhole_network` reports R and ω at a collar start) with the files, within stated tolerances; the fixtures are exact, the comparisons are not.

These are statements about the exact model. The binary32 rounding allowance of the event tests, the collar RK4 error and the host's Rodrigues matrix are tested, not proved. G(k, k) = -2R''/R for this metric is quoted, not derived in Lean, and so is the rotating ray's potential V from the metric; the binary32 evaluation of the barrier bound is tested, not proved.

## Not done

- The OptiX path, and an adaptive DP5(4) collar integrator (plan §6).
- Polarization through rotating collars (reported as unmeasured), and polarized plasma beyond the collar glow.
