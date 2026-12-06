# Ray-traced multi-throat wormhole

The multi-throat view (`W`, after the Ellis view) traces light through a static, spherically symmetric wormhole whose areal radius has several local minima. It has the same topology as Ellis: R_t × R_l × S², two asymptotic ends, and two skies. Extra throats add optical cavities between the ends, not extra universes. As with Ellis, the geometry is prescribed and hypothetical. Supporting exotic matter, backreaction, stability and polarization transport are not modelled. The Ellis mode, its kernel `bh_wormhole` and its solver `src/ellis.rs` are unchanged.

## Metric and ray equations

```
ds² = -dt² + dl² + Q(l) dΩ²
Q(l) = l² + a² + Σ_j C_j σ_j² / (σ_j² + (l - d_j)²),   C_j ≥ 0, σ_j > 0
H = (p² + b²/Q - 1) / 2
dl/dλ = p,   dp/dλ = b² Q'(l) / (2 Q²),   dφ/dλ = b / Q
```

The required double throat is one bump at the origin with C = k σ²: `Profile::rational(a, σ, k)`.

- For k > 1 it has throats at l² = σ²(√k - 1), both with Q = a² + 2σ²√k - σ² (the AM–GM bound, so they are global minima). There is an anti-throat (equator) at l = 0 with Q = a² + C and Q''(0) = 2(1 - k).
- k = 1 is a single degenerate quartic minimum.
- k < 1 is a single throat at l = 0.
- k = 0 is Ellis.

General profiles have up to `MAX_BUMPS` = 4 bumps with signed centres d_j, so up to five throats and four anti-throats.

## Validation

`Profile::validate` (`src/wormhole.rs`) runs in binary64 on the host. Its steps:

1. Reject parameters outside `LENGTH_RANGE` (0.5–32), `EXPANSION_RANGE` (0–16 for k = C/σ²) and `MAX_CENTER` (32).
2. Bound |Q'/2 - l| analytically, so Q' has the sign of l beyond `slope_bound`.
3. Bracket every root of Q' inside that bound and refine it.
4. Check that minima and maxima alternate.
5. Reject any pair of adjacent extrema whose Q values differ by less than `MIN_RELATIVE_GAP` = 1e-3. This is 50 times the critical band, so a cavity is never thinner than the band that hides it.

A geometry that cannot be resolved returns `GeometryError` and is never guessed. The UI then keeps the last valid geometry and shows a notice.

The result is uploaded as a 240-byte `Geometry` descriptor:

- the bumps, as (Cσ², σ², d);
- the extrema, sorted by l, as (l, Q, ±1);
- the escape radius 400 × the largest length scale;
- the step scale, the smallest of a and the σ_j.

The descriptor's binary32 Q must reproduce each binary64 extremum to 1e-6.

## Classification and integration

`src/wormhole/shared.rs` is compiled into both the host and the CUDA kernel `bh_multi_throat`, and it is part of the PTX source hash.

A ray is first classified exactly from its allowed set Q(l) ≥ b². The barriers are the throats with Q < b² on each side of the camera, and the outcome follows from them alone:

- `ESCAPED_POSITIVE` or `ESCAPED_NEGATIVE`;
- `TRAPPED`: confined between two turning points inside a cavity;
- `UNRESOLVED_CRITICAL`: b² lies within `CRITICAL_BAND` = 2e-5 (relative) of the Q of a bounding throat. This matches the Ellis band of 1e-5 in b.

Rays that escape are then integrated backwards with fixed-step RK4:

- The step is h = 0.025 (|l| + scale).
- Integration stops once the ray is outgoing beyond the escape radius.
- The null residual is checked at the start and after every step. A residual above 1e-4, or a nonfinite state, gives `UNRESOLVED_NUMERICAL`. An end that contradicts the analytic outcome is also `UNRESOLVED_NUMERICAL`.
- A ray that exhausts `max_iter` steps is `UNRESOLVED_BUDGET`.
- φ is kept unwrapped in binary32. Summing it in binary64 instead changes the angle by under 1e-5 rad even for |φ| ≈ 14 rad over 800 steps, so there is no wrapped angle or separate winding counter.
- The step is fixed: no step is ever rejected, so the dust sum and the affine time only see accepted steps. Why no adaptive step: `RENDERING_PERFORMANCE.md`, "Step size".

`Trace` also reports the turning points passed and the largest null residual. The test kernel `bh_test_multi_throat` returns, per case (l, p, b, t): [Q' right-hand side, Q], [final l, p, φ, status], [steps, turns, affine time, intensity], [Q'/2, n(l, t), largest null residual, 0]. The end sign is the sign of the final l.

The sky direction is sign(l) p n(φ) + (b/√Q) u(φ) at the cutoff, and a negative end selects the second sky.

In vacuum, trapped rays are dark and are not integrated. With dust on, a trapped ray is integrated for the step budget, and its finite-history sum is shown. A test bounds the analytic tail that this sum omits.

`V` switches to the ray-outcome view:

| Colour | Outcome |
|--------|---------|
| Blue | Escaped to the positive end |
| Orange | Escaped to the negative end |
| Green | Trapped |
| Magenta | Critical band |
| Red | Step budget exhausted |
| Yellow | Numerical rejection |

Each colour is dimmed by 1/(1 + turns/2), where turns counts the turning points the ray passed.

## Observer

The camera stores a signed proper distance l, so it can stand anywhere, including inside a cavity or on a throat. The local frame is regular at l = 0 because Q(0) > 0. Controls:

- Drag to orbit, right-drag to look around.
- Scroll or Up/Down moves along l, at a rate of 2 + |l|/2 per second.
- `J` steps to the next extremum in decreasing l, wrapping from the far exterior (-3× the outermost extremum) back to the near one (+3×).
- `T` turns the camera around.
- `L` cycles the presets.
- `Y`/`U` lower or raise k.

On a controller, the left stick orbits, the right stick looks around, RT/LT move along l, the D-pad changes k (up/down) and the preset (right), RB jumps, LB turns around and B toggles the outcome view.

The panel lists the actual validated throat count and each extremum's l and radius √Q.

Below the buttons, the panel plots R(l) = √Q, with the camera as a blue line, throats as green ticks and anti-throats as yellow ones. An equatorial Euclidean embedding z'(l) = ±√(1 − R'²), with R' = Q'/(2√Q), exists only where |R'| ≤ 1. Where it does not, the curve is orange; the radicand is never clamped. The one- and two-throat presets embed everywhere, while the three-, four- and five-throat chains have orange stretches.

The presets are: double throat (a = σ = k = 4), single rational throat (k = 0.5), degenerate quartic (k = 1), the Ellis limit (k = 0), an asymmetric double throat, and three-, four- and five-throat chains.

## Dust

The pulse keeps the Ellis choices: A = a², w = a, l₀ = 2a, v = -1/2. Its density is

```
n(l, t) = A / [Q(l) (1 + ((l - vt - l₀)/w)²)²]
```

The weighted density Q n is transported unchanged along characteristics. Emission is sampled at retarded time with the fluid-frame Doppler factor γ(1 + v p), exactly as in `ellis.md`.

## Lean coverage

`BlackHole/MultiThroat.lean` covers the one-bump family over exact reals, with no `sorry` and only the standard axioms:

- **Basic properties of Q.** Positivity and the bound Q ≥ a², the derivatives Q' and Q'', and reflection symmetry. The reduction to the Ellis metric and its ray equations at C = 0 (`ellis_reduction`).
- **Extrema.** The stationary points (`stationary_iff`), the throat location, value and curvature (`throat_at`, `throat`), the equator (`equator`), global minimality (`areal_ge_throatValue`, `areal_ge_centre`) and the degenerate quartic case (`degenerate`).
- **Ray dynamics.** Hamilton's equations, conservation of the null constraint, null initialisation from camera components, and radial crossing at b = 0. Turning points as roots of a quadratic in l² (`turning_point`), the absence of turning when b² is below a lower bound on Q, and crossing of both throats by subcritical rays (`subcritical_no_turning`).
- **Light rings and trapping.** The throats are unstable light rings and the equator is a stable one (`potential_curvature`, `throat_unstable_equator_stable`). A continuous trajectory that starts in the cavity stays there (`cavity_confinement`).
- **Dust.** The weighted density, continuity ∂t(Q n) + v ∂l(Q n) = 0, nonnegativity, and the timelike four-velocity and Doppler factor.
- **Fixtures.** `fixtures/multi-throat-rhs.csv` (10 cases) and `fixtures/multi-throat-dust.csv` (8 cases) are checked by the kernel against rational specifications, and those specifications are proved equal to the real formulas.

Several things are not proved:

- extrema of the N-bump sum (validated numerically, with an analytic tail bound);
- the binary32 trajectory error;
- the finite sky cutoff;
- correctness of the CUDA compiler;
- existence or stability of a physical wormhole, or its source.

## Executed checks

Host tests in `src/wormhole/tests.rs` compare the production solver with two independent binary64 references in `src/wormhole/reference.rs`. The first is first-integral quadrature, using analytic turning points and the tanh-sinh rule. The second is an adaptive Dormand–Prince integration. Neither shares code with `shared.rs`. The tests cover:

- **Validation.** The specified extrema of the default double throat, the advertised throat counts of the presets, and rejection of near-degenerate cavities.
- **Ellis limit.** C = 0 reproduces `src/ellis.rs`.
- **Agreement with the references.** Across all presets, the worst |Δφ| against quadrature is 5.6e-6 rad, the worst relative Δλ 7.8e-7 and the worst null residual 1.9e-6. Cases within 1e-3 (relative) of a throat's b² are excluded. Closer in the error grows, because the unstable ring amplifies binary32 rounding of l and p: 2.1e-3 rad at |b/b_c − 1| = 1e-4, 2.0e-3 at 5e-5 and 4.8e-3 at 2e-5. The 1e-3 rad target does not cover that band. The binary64 RK4 at the same step is within 4e-5 rad there, so the error is not truncation. Across validated profiles with narrow or displaced bumps the worst error is 1.5e-4 rad.
- **Winding.** Phase is compared both modulo 2π and unwrapped, and the f32 sum of φ is checked against a binary64 sum of the same steps.
- **Sky direction.** The direction error of the finite cutoff is quantified and stays below 1e-3 rad.
- **Turning and trapping.** Turning points, interior trapping, the stable equatorial ring, and transmission against reflection at asymmetric barriers.
- **Dust.** Conservation of particle number, a retarded radial integral, and nonradial crossing, reflected and trapped rays against the binary64 Dormand–Prince reference, which also integrates the emission (worst relative error 2.1e-4). Also the tail bound of the trapped-dust sum.

Other checks:

- `tests/common/wormhole.rs` checks the host RHS and dust against the Lean-checked fixtures. On the GPU, it checks those fixtures and host traces: there are no status mismatches, the worst GPU–host Δφ is 4.5e-5 rad, and the GPU's largest null residual (at most 2.3e-6) matches the host's.
- `multi_throat_image_selects_skies_by_the_asymptotic_end` renders labelled skies, in which each colour channel is the sign of one component of the sky direction. Every pixel outside the critical band must match the allowed-set prediction for its end. Away from the octant edges, its colour must also match the direction from the host trace and sign(l) p n(φ) + (b/R) u(φ), so a reversed or mirrored direction fails; the test was checked by flipping that sign. Scenes: both exteriors, the cavity, on both throats and just outside them, in the image and outcome views.
- The bridge smoke test saves the scenes at both exteriors, both throats and the cavity to `target/multi-throat-*.png`, with the HDR skies.
- The `optix` feature builds, and its GPU tests pass. OptiX is used only in the black-hole view.
- `multi_throat_changes_reset_accumulation_once_and_idle_frames_accumulate` covers temporal accumulation.
- The offscreen bridge test cycles all four modes.

```sh
python tools/cuda/build.py
cargo test --locked --all-targets
cargo test --release --test rendering multi_throat -- --ignored --nocapture
cargo test --release --bin black_hole multi_throat -- --ignored --nocapture
cd verification
lake build BlackHole.MultiThroat
lake env leanchecker BlackHole.MultiThroat
```

Performance is recorded in `RENDERING_PERFORMANCE.md`, under "Multi-throat wormhole".
