# Changelog

## 0.8.0 - 2026-12-09

### Added

- A start menu over a turning black hole: the salvage game, four wormhole flights and the six simulator views, in one window. Switching keeps the window, the GPU context and the loaded skies; Backspace, pad Start (outside the simulator) or the on-screen Menu button returns to it.
- Salvage, a first game (`--game`): fly a ship from the cockpit, go out on EVA, and collect orbiting debris (the swarm) to sell for upgrades.
- Wormhole flights: the ship's keyboard and controller controls drive the Ellis, double-throat, rotating and network cameras, so you can fly through throats and mouths. The network flight is a ring of 2 to 5 regions chosen in the menu, each with its own sky.

### Changed

- The project is a Cargo workspace: the physics library `black_hole` at the root, then `black_hole_scene`, `black_hole_render`, `black_hole_play` and `black_hole_app` (the `black_hole` binary) under `crates/`. `.cargo/config.toml` sets `BEVY_ASSET_ROOT` so `cargo run` still finds `assets/`.
- Wormhole views open on the survey skies instead of the checker grid, so each flat region shows a distinct sky.
- Replaced the three synthetic `.hdr` space skyboxes in `assets/hdr/` with five real astronomical half-float OpenEXR (`.exr`) all-sky surveys (**Gaia Milky Way** 6K from ESA Gaia DR3, **H-alpha Nebula** 6K from WHAM/SHASSA/VTSS, **2MASS Infrared** 8K, **ESO Milky Way** 6K from GigaGalaxy `eso0932a`, and NASA SVS #4851 **Deep Star Map** 4K in J2000 celestial coordinates) and enabled Bevy's `exr` loader.

## 0.7.0 - 2026-12-07

### Added

- Network view: checkered marker spheres around every mouth (opaque test objects with no gravity), so the far side of a mouth shows parallax; seen through a mouth they lie on the straight continuation of the ray. The view now opens on the smooth collar scene. Descriptor ABI version 4 (`Network` 2832 B), with a new `HIT` status.
- Network view: `D` turns on a glow in every smooth collar (plan item 276). It is test dust at rest for the collar's Eulerian observers, fading to zero at the joins and flashing every 8 time units, seen at the retarded time along each ray. Its light is polarized along the collar's radial direction. The camera's screen axis is carried back through mouths and static collars exactly, so the polarization views show it. Rays that gather glow in a rotating collar are flagged unpolarized and shown grey. GPU parity on 12 696 rays (≤ 8.4e-6). With the glow off, static collars run at most 1.7% slower. `NetworkTransfer.lean` proves the dust geodesic, conserved and C² at the joins, and that the frequency it measures is positive when |ω|R < 1. 5668 declarations, standard axioms only.
- Each network region shows its own skybox: region r takes the one r after the current, up to the four loaded, named on the status line. Skies beyond the near and far ones are packed into one GPU buffer with a validated per-region offset table; a sky still loading shows the near one tinted and says so. `--profile-view three-ends` profiles a three-region scene.
- Network view: `G`/`B` move the selected pair's mouth in the camera's region one unit along the view or back, validated like the other edits, and `1`–`9` put the camera in region 0–8 at the scene's starting view. In the network view the skybox cycles with `0` instead of `B`.
- Clicking a mouth in the network view selects its pair: the window point becomes the same ray the kernel traces from that pixel, and the first mouth it enters in the camera's region is picked. A drag still looks around.
- The network view edits the selected pair's throat radius (`N`/`M`, left-stick click; a from 0.5 to 4.5 with L/a kept) and spin axis (`O`, cycling x, y, z), validated like the other edits. The status line shows both.
- Network view edits apply to a selected pair: `Tab` (RB) selects it, `Y`/`U` twist it, `A`/`S` spin it and the new `J`/`K` (right-stick click) step its collar length from a thin shell to L = 8a. An edit that would overlap balls, swallow the camera or leave it outside its collar is refused with the reason. The status line is titled Multi-mouth (thin-shell), (smooth collar) or (rotating collars) by the scene's most general join.
- `--profile-size WxH` sets the profiled window size, and each profile phase now times 120 frames instead of 60. The advanced-wormhole benchmark review (same-run A/B against 3d76e8b, register counts, spec §10 targets, and kernel-only times and occupancy from the new ignored `advanced_wormhole_kernel_benchmark`, step and outcome distributions from `advanced_wormhole_ray_statistics`, and an Nsight Systems split of the frame) is in `RENDERING_PERFORMANCE.md`.
- Rotating collars for the network view: each pair has a spin j (|j| ≤ 0.45) and an axis, and drags frames inside its collar with ω = 2ja²(1 − s²/L²)³/R³, which vanishes to second order at the joins. Rays carry [s, p, χ, ψ, τ] in binary32 RK4 and report coordinate time. The exit end is decided before integrating from the effective potential (exact when L_z opposes the spin, a bounded interval search otherwise); undecidable rays are `UNRESOLVED_CRITICAL`, and rays that can never leave are the new status `TRAPPED`. Two new scenes, `A`/`S` (D-pad left) to change pair 0's spin, and `--profile-view rotating-collar` (median 4.7–5.7 ms, about twice the static collar). GPU parity on 13 464 rays (≤ 8.5e-5) and 49 370 image pixels. The descriptor is ABI version 3 (`Mouth` 112 B). `Collar.lean` adds the rotating clause of MN3: the cutoff's join, no ergoregion for |j| < 1/2, and the potential's monotonicity and bound.
- Smooth collars for the network view: a pair may be joined by ds² = -dt² + ds² + R(s)² dΩ², R(s) = a + L x²(3/4 − x²/8), which meets the flat exterior to second order at r_join = a + 5L/8. Rays are integrated in binary32 RK4 on the GPU, with the throat orbit (|b − a| ≤ 2·10⁻⁵ a), the step budget and lost nullness flagged; the camera walks into and through collars with a parallel-transported frame and renders from inside. Three new scenes, an f64 tanh-sinh reference, `--profile-view collar` (median 2.1–2.2 ms on an RTX 4090), and GPU parity on 10 428 rays including starts inside collars. The descriptor is ABI version 2 (`Mouth` 96 B). `verification/BlackHole/Collar.lean` proves obligation MN3: the join, R ≥ a, the null energy condition's failure given G(k, k) = −2R″/R, conservation of p² + b²/R², and entry nullness.
- A thin-shell wormhole network view (`W`, after the rotating view): flat regions glued at spherical mouths by n_B = O n_A, det O = -1, rendered by the new `bh_wormhole_network` kernel that shares `src/wormhole/network/shared.rs` with the host. Six scenes (`L`), a twistable first pair (`Y`/`U`), a camera that walks through the mouths, and a ray-outcome view (`V`). Near-tangent events and the 32-crossing budget are flagged, not guessed. Every scene is validated in binary64 and binary32. The GPU matches the host on 6336 rays (relative ≤ 1.4e-6) and in a labelled-sky image test. See [verification/network.md](verification/network.md).
- `verification/BlackHole/Network.lean` proves obligations MN1–MN2: sphere entry, grazing and escape for straight rays, the gluing map's isometry, normal flip, inverse and determinant, and that time decreases along past-directed chains.
- `verification/BlackHole/RotatingWormhole.lean` proves the rotating wormhole's obligations RW1–RW4 in exact real arithmetic. They cover the metric, inverse, determinant, signature, the absence of ergoregions for |j| < 1/2, Hamiltonian conservation, the pole-free equations and their equivalence with the polar chart, the camera initialization, and the barrier potential the classifier uses.
- A rotating wormhole view (`W`, after multi-throat): the multi-throat Q(l) with prescribed frame dragging ω = 2J/Q^(3/2), |j| ≤ 0.45, rendered by the new `bh_rotating_wormhole` kernel. j = 0 dispatches the unchanged `bh_multi_throat`. Rays are classified exactly (escape to either end, trapped, or critical) from the maxima of the effective potential. `A`/`S`/`C` change j. See [verification/rotating-wormhole.md](verification/rotating-wormhole.md).

- An Nsight Compute profile of the three advanced-wormhole kernels in 27 scenes (`BH_KERNEL_ROUNDS=1` launches each benchmark scene once): no spills, under 4% DRAM throughput, and achieved occupancy close to the register limit except for collars seen from outside, where a long-ray tail leaves SMs idle. See `RENDERING_PERFORMANCE.md`.

### Fixed

- Lean fixtures are tracked per module. Each module that reads a fixture with `include_str` has its own `lean_lib` that `needs` only its files, so editing a fixture rebuilds that module instead of the whole proof tree. `cuda-geodesic.sexp`, `naga-raw.sexp` and `naga-raw-spirv.sexp` were read but not tracked, so editing them left stale proofs; they are tracked now and in the CI paths.
- The binary32 cube root of the ISCO calculation is now `libm::cbrtf`, the same on every platform. Before, `f32::cbrt` called the platform `cbrtf`. On Windows that is the UCRT's, which is 2.6 u out, so the 2 u assumed by `Binary32Bounds.lean` (obligation F1) failed and `tests/exhaustive_binary32.rs` measured ISCO errors of 21.4 u. Windows now measures 1.0 u, 6.2 u (horizon) and 17.2 u (ISCO), the same as x86_64 Linux.
- Vacuum legs (`separated::vacuum_leg` and the CUDA twin) carry the polar-motion phases in binary64. The binary32 phase recurrence drifted up to 4.5e-6 rad on a band leg starting near the pole, against the 1e-6 rad the proptests require.
- `band_legs_match_the_separated_solution` no longer fails on a vortical ray (η < 0) that the band legs reject by design, leaving the renderer to integrate it.

### Added

- A multi-throat wormhole view, after the Ellis view in the `W` cycle. Q(l) = l² + a² + Σ C_j σ_j²/(σ_j² + (l − d_j)²) gives two to five throats with optical cavities between them, still between two skies. The default is the double throat a = σ = 4, k = C/σ² = 4. Presets also cover a single rational throat, the degenerate quartic case, the Ellis limit, an asymmetric pair, and chains of three, four and five throats.
- Every geometry is validated on the host in binary64. Extrema are bracketed inside an analytic bound on Q', and minima and maxima must alternate. Cavities shallower than a 1e-3 relative gap are refused rather than guessed.
- The camera has a signed l and can move through the throats (`Up`/`Down`, `J`, `T`, right-drag). `V` shows ray outcomes.
- A controller drives the multi-throat camera: the sticks orbit and look around, RT/LT move along l, the D-pad changes k and the preset, RB/LB jump and turn around, and B shows ray outcomes.
- `--profile-renderer --profile-view multi-throat` (or `ellis`) times end-to-end frames in a wormhole view: still, moving, with dust and with the diagnostic view.
- The multi-throat image test uses skies labelled by direction, so a reversed or mirrored sky direction fails, and covers both throats. The nonradial dust emission is checked against a binary64 reference, and `Trace` reports its largest null residual.
- The new CUDA kernel `bh_multi_throat` shares its solver (`src/wormhole/shared.rs`) with the host. It classifies each ray exactly from the allowed set Q ≥ b² (escaped to either end, trapped, or critical band) before integrating it. Trapped rays are dark in vacuum.
- Two independent binary64 references check the solver: quadrature with analytic turning points, and Dormand–Prince. The worst angle error is 5.6e-6 rad away from the critical band, and the worst GPU–host error is 4.5e-5 rad with no status mismatches.
- `verification/BlackHole/MultiThroat.lean` proves for the one-bump family:
  - the throat and equator locations, values and curvatures, and that the throats are global minima;
  - the Ellis reduction at C = 0, and Hamilton's equations with null conservation;
  - the turning points, and crossing of both throats by subcritical rays;
  - that the throats are unstable light rings and the equator a stable one;
  - that light confined to the cavity stays there;
  - the dust continuity equation;
  - two kernel-checked rational fixtures.
- On an RTX 4090 at 960×540, an exterior double-throat frame takes 1.93–2.30× the Ellis frame time, and the Ellis limit 1.23–1.33×. The Ellis kernel is unchanged. Details are in `RENDERING_PERFORMANCE.md`.

## 0.6.2 - 2026-12-05

### Changed

- `KerrVacuumSpatial11`–`13` prove R_11, R_12 and R_13 = 0 from closed forms of the Christoffel symbols and their derivatives, each reduced with |l|² = 1 and checked by `ring`, then close the Ricci sum with one `linear_combination`. Each module took about 11 minutes and peaked at about 22 GB on a workstation, above CI's 16 GB runner, where each took about 25 minutes; they now take about 1 minute and 6.5 GB. The new `KerrVacuumChristoffel` module holds all 64 symbols (20 s, 2.8 GB), and `KerrVacuumSpatialCertificate` is gone. `verification/curvature_certificates.py christoffel` and `spatial b c` generate the modules.

## 0.6.1 - 2026-12-05

### Changed

- `KerrVacuumTime` proves R_00 = 0 by checking a certificate with `ring` instead of searching with `grobner`. The module peaked at 26 GB and took about 3 hours on CI's 16 GB runner; it now takes about 4 minutes and 7.6 GB on a workstation. `verification/curvature_certificates.py` regenerates the certificate from a sympy copy of the Kerr jets.
- `verification/requirements-scripts.txt` pins the packages for the optional checks (`check_color.py`, `check_transfer_cell.py`) and `curvature_certificates.py`, and `ty.toml` lets type checkers resolve the verification scripts' imports of each other.

## 0.6.0 - 2026-12-05

### Added

- `black_hole::separated`, a binary64 reference for null geodesics around an isolated Kerr hole, solved from E, L and Q. It computes each ray two independent ways, elliptic closed forms and quadrature, which agree with each other and with a binary64 integration. `gpu_escapes_match_the_separated_solution` checks every pixel of single-hole frames against it. There are no classification disagreements outside the near-critical band and the opaque disk. The median escape-direction error is 2e-7 rad and the 99th percentile is below 8e-6 rad (`RENDERING_PERFORMANCE.md`).
- `--profile-renderer` runs a windowed close-up benchmark and reports the median and 95th-percentile frame intervals for a still and an orbiting camera. It then writes per-ray diagnostics (steps, rejections, exit reason, sky direction, Stokes values) to `target/renderer-rays*.csv` and checks that the diagnostic image matches the normal kernel.
- Single-hole early capture ends inward rays once a binary64 check of the Kerr radial potential rules out a turning point before the horizon. The Lean lemmas in `verification/BlackHole/KerrCapture.lean` prove that check in exact arithmetic. It is on by default (see Changed); `--full-trace` turns it off. Far-field steps take larger outward steps outside a sphere enclosing the disk and the hole; they are on by default (see Changed). `RENDERING_PERFORMANCE.md` records the measurements.
- GPU regressions for early capture against the analytic equatorial Kerr potential at seven spins up to the ±0.995 guard edge, and for near-critical Schwarzschild classification with a disk inner edge.

- A swarm of up to 4096 small bodies on prescribed circular orbits (K, or the Swarm panel row), drawn where each was when the light reaching the camera passed it. A space-time BVH over 40 time slices renders the same image as brute force bit for bit. Together with a radial check that drops steps which cannot reach the belt, it cuts the 4096-body frame from 4.3 s to 0.13 s on an RTX 4090, the same as a frame without the swarm. GPU tests check the intersection against exact orbits and show that an empty swarm leaves the image unchanged bit for bit.
- Experimental RT-core swarm queries, switched with the RTX panel button (or `--optix` at startup) in builds with the `optix` cargo feature, which needs the OptiX 9.1 SDK headers at `OPTIX_ROOT`. The render pass queues each step that can reach the belt, one OptiX launch over a motion GAS tests them all, and a fix-up pass applies each pixel's earliest hit. The image matches brute force bit for bit. It is no faster than the BVH (145–199 ms per frame against 122–203 ms, from 256 to 16,384 bodies), so the BVH stays the default. Details are in `RENDERING_PERFORMANCE.md`.

### Changed

- Early capture now bounds the Kerr radial potential piecewise, from its exact Taylor expansion on 1, 2, 4 or 8 pieces between the horizon and the ray, instead of with one bound that held P at its smallest and Δ at its largest. Captured rays that skim the photon orbit were taking over 1,000 steps before the old bound could rule out a turning point; they now end as soon as they pass within 0.05 of the disk's inner edge. Frames are 31–37% faster in the default 400×300 views and 25–39% at 960×540, the windowed close-up drops from 22.1 to about 16.3 ms, and edge-on views are within noise or 8% faster. Images are bit-identical to the full trace. `null_radial_positive_near` in `verification/BlackHole/KerrCapture.lean` proves the bound, and the GPU certificate and its CPU twin check it in interval binary64.
- Large single-hole frames now render the tiles that were costliest in the previous frame first (checklist P1.5). The frame's tail is the latency of a few hundred near-critical rays of over 1,000 steps each, and starting them first overlaps that latency with the rest of the frame. The kernels record each tile's most iterations, and two small kernels sort the tiles on the GPU. This applies when the grid has at least 8 waves of resident blocks: on an RTX 4090, 640×480 and up. Frames are up to 10% faster at 640×480 (one of four scenes within noise), 6–24% faster at 960×540 and 13–22% at 1280×720; images are bit-identical. The default 400×300 view keeps row order: starting the slowest rays early made it up to 10% slower. A hybrid scheduler that suspended rays after N iterations and resumed the survivors in a second kernel was 7–43% slower at every N from 64 to 512, and was removed.
- Single-hole rays now travel analytically outside the disk's enclosing sphere (at least r = 16; checklist P1.8). The separated Kerr solution carries each ray from the camera back to that sphere or, through its radial turning point, to the sky sphere, and carries every ray that leaves the sphere to the sky. It uses Gauss–Legendre sums in 1/r, a t² substitution at radial turning points, and an exact great-circle polar motion with an RK4 spin correction, all with only square roots. Steps fall by 41–42% in thin-disk views. Production kernels are 8–14% faster at 960×540 and within −8.1% to +3.5% at 400×300, and the hot flow is within ±3.2%. Two photon-ring pixels per frame change by up to 0.01; 99.99% of the others change by less than 1e-4. The CPU twin `separated::vacuum_leg` is within 4.6e-7 rad of the binary64 reference, and on the GPU the reference errors and classification are unchanged. `--no-analytic-legs` (replacing `--no-analytic-escape`) restores the numerical trace for one release. Experimental `--band-legs` also runs legs inside the sphere until the band around a thin disk: steps fall by another 55–62%, but the frame is no faster, because each binary64 leg costs about as much as 20 steps.
- Single-hole rays now take far-field steps by default (checklist P1.8). Outside a sphere enclosing the disk and the hole, an outward ray's step may grow to 28% of its radius, up to 192 gravitational radii. Steps fall by 34–42% across six views. No ray changes its exit, disk emission is unchanged bit for bit, and sky directions move by at most 5.8e-7 rad; the error against the separated reference is unchanged. Production kernels are 8–21% faster at 960×540 and within −4.6% to +2.5% at 400×300. `--no-far-field` replaces `--experiment-far-field` and restores the capped steps for one release.
- Disk transfer no longer sets the geodesic step. Each step's plasma is split into constant cells of min(H/4, 0.05 r), up to 8 per step, and each cell samples a cubic Hermite interpolant of the Dormand–Prince step. Before, the disk limited the step itself to H/4 and each step took one midpoint sample. Accepted steps fall by 24–35%. Production kernels are 5–16% faster at 960×540 in a same-process A/B and within ±4.4% at 400×300. The exception is the hot flow at 400×300, which is 13–17% slower because its cells are now shorter. In exchange its p99 intensity error is 8 times smaller. Against a reference with cells 16 times shorter, the thin-disk Stokes errors match the coupled scheme. The p99 relative intensity error now meets the 1e-4 target in every tested scene, with no exit change and no pixel change above 1/255. Escape directions also improve: near the pole the p99 error against the separated solution halves. `--coupled-transfer` restores the old scheme for one release. Fixed-path tests check the renderer's cell compositing against a binary64 solution. They found and fixed a cutoff that skipped Faraday rotation inside cells with w·ds < 1e-5. Details are in `RENDERING_PERFORMANCE.md` (checklist P1.9).

- Single-hole scenes now render with specialised kernels. `bh_geodesic_single` computes only one source and has no register spills. It renders the same image bit for bit and makes the windowed close-up about 11% faster (18.3 / 16.9 to 16.3 / 15.0 ms, still / orbit). When neither the polarization view nor the hot flow is on, `bh_geodesic_scalar` also skips screen-vector transport, which thermal intensity never reads. Its ray kernel is 29–30% faster than the generic one on the thin-disk benchmark, with pixel values within 1/255 of it and the same step count to 0.01%. `specialised_kernels_match_bh_geodesic` checks both across spins, disk models, polarization views and elevations (`RENDERING_PERFORMANCE.md`).

- Binary-scene ray launches use 8×8 blocks instead of 16×16. That is 2.5–6.7% faster, and images are bit-identical. `launch_tuning_sweep` also shows that register caps, a maximum-L1 carveout and a different PTX target do not help the ray kernel (`RENDERING_PERFORMANCE.md`).

- The geodesic right-hand side now contracts each Kerr–Schild source's metric derivatives with the ray directly, without building three 4×4 derivative matrices. With one or two holes, each source is computed once per stage for both the metric and the right-hand side. The Dormand–Prince kernel is 8–12% faster in `dp45_controller_benchmark`, and the windowed close-up drops from about 20.0 / 18.3 ms to 18.4 / 16.8 ms (still / orbit) on an RTX 4090. Images are unchanged in every GPU image test. `structured_geodesic_rhs_matches_the_matrix_form` checks the new form against the matrix form and a binary64 reference. `verification/BlackHole/CudaStructuredRhs.lean` proves the two forms equal in exact arithmetic. The proved binary32 bound now covers only the matrix reference form.

- Guarded early capture is now the default in every render kernel. With Dormand–Prince, the windowed close-up drops from about 91 ms to 20 ms per frame on an RTX 4090, and the slowest 5% of rays fall from 56.9% to 7.8% of accepted steps. The guard still falls back to the full trace for binaries, |a| > 0.995, shifted or non-black holes and tilted spins. `--full-trace` replaces `--experiment-early-capture`. GPU tests require bit-identical images with and without it across 8 spins, all disk models, three camera elevations, three polarization views, the binary, and the swarm (brute force, BVH and OptiX at 256–4,096 bodies), and trace sampled early-captured pixels in binary64 on the CPU to confirm capture. Each capture must also pass an outward-rounded interval certificate of the guard's hypotheses for the exact stored state, with the inward direction taken from the state's momentum. `black_hole::certified::capture_certified` checks the same hypotheses on the CPU and confirms every GPU capture in the tests. The certificate costs about 2% of frame time.

- The ray controller is now an embedded Dormand–Prince 5(4) step in every scene, instead of step-doubling RK4. It needs 6 metric evaluations per accepted step instead of 11, and the windowed close-up benchmark drops from about 175 ms to 92 ms per frame on an RTX 4090. Near-critical Schwarzschild trajectory errors fall about threefold, and EHT snapshot Stokes I L2 error goes from 0.719% to 0.704%. `--rk4-controller` restores RK4 for one release. `verification/BlackHole/DormandPrince.lean` proves the tableau's order conditions, and `tests/dormand_prince_tableau.rs` checks the kernel's coefficients against it. `RENDERING_PERFORMANCE.md` records the image differences and the swarm timings. The EHT snapshot test writes `image-gpu.f32` with the new controller and `image-gpu-rk4.f32` with RK4.

- Near-critical rays now end unresolved, with no sky and diagnostic exit `near_critical`, once they have swept more than 14 rad around the hole, instead of being guessed captured or escaped. The Schwarzschild classification regression now checks RK4 and Dormand–Prince at step factors 0.11, 0.12 and 0.13. It requires zero wrong definitive answers, and it requires every ray with |margin| > 1e-4 to resolve. In the close-up benchmark 7 of 120,000 pixels fall in the band.

- The RK4 controller shares the initial derivative between the coarse step, the first half-step and every retry. It also returns the accepted endpoint metric to the renderer instead of recomputing it. Plasma samples and endpoint validity checks skip the metric derivatives they never read. Output is unchanged bit for bit.
- Single-source Kerr scenes launch with 32×4 CUDA blocks, so that each warp traces one scanline. With the RK4 reuse, the single-hole thin-disk ray kernel dropped from 184 to 123 ms at 400×300.
- Updated rstest to 0.29.1.
- The swarm's slice BVHs are now cached on a grid of absolute coordinate time, 2 r_g/c apart, instead of rebuilt every frame. Each tree spans 22 r_g/c instead of 20, so it holds every slice that ends in its last grid step. A frame builds and uploads only the trees new to it (about one every 6 frames at 60 fps) into fixed device slots, and builds several at once on Bevy's compute pool. The host cost of a 4096-body frame falls from 17.7 ms to 0.25 ms on average (0.8 ms on frames that build a tree). Turning the swarm on, or changing the body count or spin, builds all 40 trees in about 4 ms. The GPU render is within noise (10.7 ms against 10.1–10.5 ms) and still matches brute force bit for bit.
- The CUDA kernels and OptiX programs are built with cuda-oxide v0.5.0 (Rust 1.99.1) instead of a pre-release revision on nightly. It runs natively on Windows, so `tools/cuda/build.py` no longer goes through WSL. The geodesic kernels spill less (`bh_geodesic` 304 → 120 local bytes per thread) and are 6–12% faster in `specialised_kernel_benchmark`, with unchanged images.
- `bh_tile_histogram` and `bh_tile_order` take slices and are verified at compile time with cuda-oxide's `#[verify]`: Lean 4 proves every index in bounds, each `costs` slot written by its own thread, and the bucket counters and tile order race-free under their `#[launch_contract]`, and the proven bounds checks are removed. The tile order is now written with relaxed atomic stores. `costliest_tiles_first` still sees every tile once, in cost order. Building the kernels needs Lean (through elan).
- The OptiX any-hit program runs the exact space-time test as a direct callable, a Rust `.func` exported with cuda-oxide's `#[device(export_name)]`. cuda-oxide does not compile calls through function pointers, so the any-hit program calls it with inline PTX, as `optixDirectCall` does. Images match brute force bit for bit and the RT-core queries take the same time as before.
- CI checks formatting with `cargo fmt --check` and `rustfmt --check` on the tool crates (except `tools/cuda/kernels.rs`, whose hash pins the checked-in PTX). The Python verification job installs its dependencies with uv.

### Fixed

- The Mino time to the disk's band (`--band-legs`, and its CPU twin `separated::escape::band_time`) came from one 8-point Gauss–Legendre sum, which missed the near pole of the polar potential for nearly polar rays with small η by up to 5e-3 relative. It is now the closed form F(φ, k) / √D through Carlson's R_F in binary32, with the addition theorem for rays heading to the equator. Over 200,000 sampled rays the largest error against a binary64 reference falls to 3.2e-7, for disks down to H/R = 5e-4. `gpu_escapes_match_the_separated_solution` now also runs with band legs: no classification disagreements, median direction error 1.2–1.9e-7 rad and p99 at most 6.4e-6 rad. Default rendering does not use band legs and is unchanged.
- `bridge_scene_renders_and_switches_back` failed because its app had the UI but not the swarm resource it reads.
- The 2D background camera also drew the gizmos, in pixels, as a tiny copy of the spacetime grid at the screen centre; gizmos now draw only in the 3D camera.
- The OptiX programs build again. `bh_geodesic_single` and `bh_geodesic_scalar` reduce tile costs with a full-mask `shfl.sync`, which OptiX rejects (its masks must come from `activemask`). `tools/optix` compiles every kernel in `kernels.rs`, so rebuilding the OptiX module since those kernels were added gave one that failed to load; the checked-in PTX predated them. The `optix-programs` feature, on by default in `tools/optix`, now leaves them out of it.
- The FPS counter refreshes twice a second instead of every frame, so it can be read.

## 0.5.0 - 2026-11-08

### Added

- Wormhole views, cycled with W: a CUDA ray-traced Ellis wormhole between two skies with an evolving pressureless test-dust pulse, and an Einstein–Rosen bridge embedding diagram stepped in Kruskal time. Lean proofs cover the Ellis ray equations, the dust continuity solution, and the bridge embedding and its nontraversability; `verification/ellis.md` and `verification/einstein-rosen.md` list coverage and limits.
- Exact-rational property tests for certified arithmetic, table-driven certification cases, and GPU regression cases for redshift clamping in the truncated hot flow and slim disk.
- The translation-validation test also checks naga's SPIR-V backend for every compared kernel, by reading the written SPIR-V back with naga's SPIR-V front end. A GPU test checks the proved `geodesic_rhs` error bound on the driver, with exact values taken from the Lean fixture.
- Unconditional WGSL error bounds for `heatmap_color` (every input) and `tonemap` (input error at most 1/10): their safety conditions are now proved instead of assumed. A matching lower bound shows that near a branch threshold no all-input error bound can be smaller than half the branch jump.
- A checked interval evaluator in Lean decides the WGSL safety conditions on input boxes. It proves closed-form domains for `polarization_color`, `spin_scale` and `spatial_unit`, and neighbourhoods of a Kerr configuration for every output of `add_kerr`, `screen_frame` and all four `sample_plasma` models. These hold for every association of the sums, and of the products and quotients with each factor kept in its role, which WGSL lets an implementation choose.
- Translation validation of the naga front end for `geodesic_rhs`, `atan_poly`, `tonemap`, `heatmap_color`, the polarization hue, `spatial_unit`, `screen_frame`, `sample_plasma` (all disk models), `atan2_arith`, `kerr_radius`, `sincos` and `transfer_phi` (linked to their hand-proved bounds), `faraday_rotation`, `polarized_cell` and `add_kerr`: a Rust test symbolically executes naga's IR, including branches and loops, and compares it with fixtures that Lean proves equal to the modeled kernels. It corrected two models: `geodesic_rhs` had `-0.5*(m.inv*x)` where the shader computes `(-0.5*m.inv)*x`, `heatmap_color` channel 0 subtracted zero, and `add_kerr` associated `2h·ell_i·ell_j` differently from `outer`.
- Skybox, polarization hue and warped-disk shading no longer call `atan2`, `acos` or `cos`, whose WGSL accuracy is unspecified on inputs these paths reach. The skybox uses an arithmetic `atan2_arith` with a proved 128u bound and a GPU accuracy test.
- Certified Kerr rays: `verification/` proves (`RayCertificate.certified_ray`) that an accepted certificate fixes the exact ray from a camera. It covers physical initial data, existence and uniqueness over the certified interval, the capture/escape verdict, a final-state enclosure, and binary32 direction and redshift within 10⁻⁶. `lake exe certify` runs the proved checker as compiled Lean and reports uncertifiable rays as unresolved.
- WGSL error frameworks for polynomial and general programs (division, roots, floors, clamps, branches, `exp`/`log`/`pow`/`tanh` and inherited builtins), applied to `geodesic_rhs`, the RK4 arithmetic, `add_kerr`, `screen_frame`, `sample_plasma` and the display kernels. Most bounds hold under explicit safety hypotheses. Counterexamples show that the unspecified `atan2`/`acos` accuracy cases leave the unchanged skybox, polarization-hue and warped-disk paths without a useful bound.
- Uniform nonlinear Kerr RK4 defect bounds, automatic stage containment, finite-time continuation in compact nonsingular phase regions, and fixed/variable-step trajectory certificates that derive numerical-region containment from the error budget. Numerical constants and production roundoff certification remain open.
- Uniform higher-derivative and Lipschitz existence proofs on compact Kerr exterior phase regions; full-field and continuous screen-growth bounds; nonlinear RK4 stage-containment, perturbation-growth and accumulated-error proofs with explicit truncation/roundoff hypotheses. Production global accuracy remains open.
- Lean 4 verification package, pinned Mathlib dependencies, axiom audit, independent kernel replay, and a GitHub Actions proof workflow. Exact-real results cover single-source Kerr vacuum curvature, metric derivatives, ISCO properties, camera frames, continuous transport, selected transfer models, and numerical bounds. Checked counterexamples document limits of binary superposition and exact discrete conservation.
- Reproducible EHT snapshot acquisition/validation and pinned ipole reference workflows, with input hashes, physical conventions, measured results, and an explicit ledger of remaining proof obligations.
- Optional WESL kernels for MKS snapshot interpolation, thermal synchrotron coefficients, polarized absorption/Faraday transfer, and a full 160x160 hybrid CPU/GPU image benchmark. Binary64 outer-ray transport is checked independently before handing off to the GPU.
- Expanded numerical and shader regressions, including Schwarzschild trajectory refinement, adaptive-step rejection, local snapshot/transfer comparisons, and full-image diagnostics. Validation now includes 370 default Rust tests, seven Python tests, and separately enabled GPU checks.

- Lean proofs for binary32 horizon/ISCO error bounds, unit and timing consistency, the energy-drift counterexample, equatorial radial stability, the full polarized matrix-exponential cell, a reassociation-independent WGSL summation bound, the WGSL `kerr_radius` error bound, the stable Faraday-cell series, and fourth-order local consistency of RK4 for the full nonlinear Kerr geodesic/screen field. Exhaustive all-input binary32 tests for the horizon, ISCO and `cbrtf`. GPU tests (lavapipe-compatible) showing the adaptive controller misses the trajectory targets and misclassifies near-critical captured rays.
- WGSL floating-point bounds for `transfer_cell`'s matrix exponential (`polarized_transfer.wesl`). For every cell the shader accepts, the 12-term loop's exponential is within 16u + 10⁻²⁰ of exp(−h·k) and its source within 16u·h‖j‖ plus a flush-to-zero term. Running bounds cover the squarings and the returned Stokes vector.
- The Lean kernel now checks that naga's own expression trees, recorded before any normalization from the WGSL front end and from the SPIR-V round trip, are reassociations of the models for every translation-validated kernel (`NagaFixture`, with a checker proved sound). The domain theorems that hold for every reassociation therefore apply to the trees naga builds; the comparison's normalizing store is no longer trusted for that statement.

### Fixed

- Serialized the memory-heavy naga fixture proof builds alongside the curvature proofs to reduce swap pressure behind the Lean CI timeout.
- The WGSL safety conditions required both sides of a branch to be safe. Every `sample_plasma` error bound was therefore vacuous: `disk_radius`'s untaken branch divides by a floor that its own error exceeds everywhere on the disk. Only the branch taken is now required, which is all the error proof uses.
- `kerr_isco_radius_rg` lost up to 4731 binary32 units of relative accuracy near zero spin (about 2.8e-4 at |a| = 5e-4). It now uses a cancellation-free form of the Bardeen formula (maximum 17 units over all inputs).
- `polarized_cell` cancelled catastrophically for small optical depth with Faraday rotation (e.g. sin-component integral 1.3e-3 instead of 5.0e-6). Both cell integrals and `absorption_integral` now use one complex `(1 - exp(-z))/z` with a series branch.
- CI proof builds ran out of runner memory; the workflow now adds swap, logs memory, caches the project build and queues concurrent pushes.

### Changed

- Added GoogleTest matchers for clearer numerical assertion failures and documented GPU-dependent rounding differences in the fluid-energy sweep.
- Migrated production and test shaders from WGSL source files to WESL, updated Bevy asset paths, and added shared WESL compilation/validation helpers. Pinned verification files and WESL sources to LF endings for WSL scripts and stable provenance hashes.
- Replaced null-residual-only step acceptance with RK4 step doubling over position, momentum, and transported screen, retaining null checks and rejecting invalid intermediate stages.
- Updated Bevy to 0.20.1, proptest to 1.12.0, and rstest to 0.28.0; added WESL 0.6.0 for shader tests. Refreshed README shader references and the Bevy badge.

### Verification limits

- All 25,600 benchmark rays resolve, and the finest run's integrated intensity differs from the refined ipole reference by 0.077%. Its intensity image L2 error is 0.688%; the requested pixel-accuracy targets remain unmet, and refinement has not established convergence. The image comparison reports this failure explicitly.
- The interactive renderer still uses prescribed plasma. Exact-real theorems and sampled GPU comparisons do not establish all-input floating-point correctness, compiler equivalence, global numerical error bounds, or an evolved relativistic binary solution.

## 0.4.0 - 2026-10-10

### Added

- Screen-basis parallel transport, illustrative synchrotron Stokes emission, scalar absorption, and exact constant-cell Faraday rotation/conversion. Added `P` and panel controls for polarization views, observing frequency, and transfer strengths.
- GPU numerical regressions using the actual shader functions, plus intensity/polarization render smoke checks. Documented scientific limits and references in README.
- Test suite expanded from 34 to 273 tests, using `rstest` case tables and `proptest` properties (for example momentum conservation, binary orbit geometry, spin clamping, Halton jitter, and UI parameter bounds). Covers simulation input, uniform packing, accumulation resets, camera and gamepad input, and every panel button.
- cargo-mutants configuration (`.cargo/mutants.toml`); every surviving mutant is either equivalent or only changes log output.

### Changed

- Replaced separate Kerr and weak-field binary ray marchers with a shared Cartesian Kerr-Schild Hamiltonian RK4 solver, analytic metric derivatives, null-residual rejection, and physical horizon excision.
- Binary mode now uses a frozen, unboosted superposed metric and renders the circumbinary disk. This is an approximate separated-binary model, not a relativistic merger solution.
- Updated Bevy to 0.20.0: `ExtractResource` types declare `#[extract_app(RenderApp)]`, compute pipelines set `constants`, and panel buttons use `ui_widgets::Button` with `Hovered`/`Pressed` instead of the removed `Interaction` button.
- Orbital camera input now runs in `PreUpdate` and GPU uniform syncing in `PostUpdate`.

### Fixed

- Accumulation resets requested by the iteration, heatmap, skybox, disk and panel controls could be lost. The camera cleared `is_moving` in the same unordered `Update` set where those systems set it, so old frames could blend into the new view.
- Fixed both reported collapsible-if Clippy warnings and the current toolchain's array-chunk lints in the GPU smoke test.

## 0.3.0 - 2026-09-09

### Added

- Mass-independent `kerr_horizon_radius_rg` and `kerr_isco_radius_rg` library functions.
- Gravity timing regression checks at 30, 60, and 120 rendering FPS, WGSL validation, and an optional headless GPU test for single-hole and binary scenes.

### Changed

- Camera, scene objects, spacetime grid, and GPU ray tracing now use gravitational units (`G = c = M = 1`). Distances are in `r_g`; object masses are fractions of the total black-hole mass. Disk controls still use Schwarzschild radii (`r_s = 2 r_g`).
- Newtonian gravity advances one gravitational time unit per application second using Bevy's fixed 64 Hz timestep. Convert simulation time to physical seconds using `GM/c³`; binary motion retains its prescribed 18-second visual orbit.
- Replaced Reinhard tone mapping with an ACES filmic curve approximation, applied after combining disk and background lighting.
- Added bilinear HDR skybox filtering with longitude wrapping and pole clamping.
- Updated Bevy to 0.19.1 and adapted compute rendering and text sizes to its APIs. Updated bytemuck to 1.25.2 and added Naga 30.0.1 for shader validation.

### Fixed

- Newtonian gravity no longer depends on rendering framerate.
- Removed the mass multiplication that overflowed in the previous SI gravity calculation; massless test particles can also accelerate correctly.
- Corrected the documented extremal retrograde ISCO limit to `9 M = 4.5 r_s`.

### Compatibility

- Existing `kerr_horizon_radius` and `kerr_isco_radius` functions retain their Sagittarius A* metre-based results.
- Scene coordinates and simulation timing have changed. Code using internal scene values must use the new gravitational units.
