use super::reference::{End, integrate, quadrature};
use super::shared::*;
use super::*;
use proptest::prelude::*;
use proptest::test_runner::RngSeed;
use rstest::rstest;

fn double() -> Validated {
    Profile::rational(4.0, 4.0, 4.0).validate().unwrap()
}

fn fixed(cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases,
        rng_seed: RngSeed::Fixed(0x7472_6f61_7473),
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

/// p from the null constraint, in binary64, with the sign of `direction`.
fn null_p(g: &Validated, l: f64, b: f64, direction: f64) -> f64 {
    direction * (1.0 - b * b / g.profile.q(l)).max(0.0).sqrt()
}

fn trace(g: &Validated, l: f64, b: f64, direction: f64) -> Trace {
    let p = null_p(g, l, b, direction);
    g.gpu.trace(l as f32, p as f32, b as f32, 200_000, None)
}

#[test]
fn descriptor_is_240_bytes_without_padding() {
    use std::mem::{align_of, offset_of, size_of};
    assert_eq!(size_of::<Geometry>(), 240);
    assert_eq!(align_of::<Geometry>(), 4);
    assert_eq!(offset_of!(Geometry, dust_center), 28);
    assert_eq!(offset_of!(Geometry, bumps), 32);
    assert_eq!(offset_of!(Geometry, extrema), 32 + 16 * MAX_BUMPS);
    let bytes = bytemuck::bytes_of(&double().gpu).to_vec();
    assert_eq!(bytes.len(), 240);
    assert_eq!(*bytemuck::from_bytes::<Geometry>(&bytes), double().gpu);
}

impl PartialEq for Geometry {
    fn eq(&self, other: &Self) -> bool {
        bytemuck::bytes_of(self) == bytemuck::bytes_of(other)
    }
}

/// §2.2 of the specification: a = σ = 4, C = 64.
#[rstest]
#[case::negative_throat(-4.0, 64.0, 0.0, 4.0)]
#[case::anti_throat(0.0, 80.0, 0.0, -6.0)]
#[case::positive_throat(4.0, 64.0, 0.0, 4.0)]
#[case::exterior(12.0, 166.4, 11.52, 2.208)]
fn metric_matches_the_analytic_fixtures(
    #[case] l: f64,
    #[case] q: f64,
    #[case] half_dq: f64,
    #[case] second: f64,
) {
    let g = double();
    let p = &g.profile;
    assert!((p.q(l) - q).abs() < 1e-12 * q);
    assert!((p.half_dq(l) - half_dq).abs() < 1e-12 * q);
    assert!((2.0 * p.half_second(l) - second).abs() < 1e-12 * q);
    let (q32, half32) = g.gpu.metric(l as f32);
    // Two binary32 roundings of terms of size Q, plus a cancellation in Q'/2.
    assert!((q32 as f64 - q).abs() < 4.0 * f32::EPSILON as f64 * q);
    assert!((half32 as f64 - half_dq).abs() < 8.0 * f32::EPSILON as f64 * q);
}

#[test]
fn default_double_throat_reproduces_the_specified_extrema() {
    let g = double();
    let summary: Vec<_> = g.extrema.iter().map(|e| (e.l, e.q, e.throat)).collect();
    assert_eq!(
        summary,
        [(-4.0, 64.0, true), (0.0, 80.0, false), (4.0, 64.0, true)]
    );
    assert_eq!(
        g.throats().map(Extremum::radius).collect::<Vec<_>>(),
        [8.0, 8.0]
    );
    assert!((g.extrema[1].radius() - 80.0_f64.sqrt()).abs() < 1e-15);
    assert_eq!(g.gpu.escape, 3200.0);
    assert_eq!(g.gpu.scale, 4.0);
    // Critical cone from l = 12: sin α = 8 / sqrt(166.4).
    assert!((8.0 / g.profile.q(12.0).sqrt() - 0.620_173_672_946_042_4).abs() < 1e-15);
}

#[rstest]
#[case::one_throat(0.5, 1)]
#[case::degenerate(1.0, 1)]
#[case::two_throats(2.0, 2)]
#[case::wide(9.0, 2)]
fn closed_form_extrema_classify_each_regime(#[case] k: f64, #[case] throats: usize) {
    for (a, sigma) in [(4.0, 4.0), (1.0, 3.0), (6.0, 1.5)] {
        let g = Profile::rational(a, sigma, k).validate().unwrap();
        assert_eq!(g.throats().count(), throats);
        assert_eq!(g.degenerate, k == 1.0);
        let c = k * sigma * sigma;
        let centre = g.extrema.iter().find(|e| e.l == 0.0).unwrap();
        assert!((centre.q - (a * a + c)).abs() < 1e-12 * centre.q);
        assert!((centre.second - 2.0 * (1.0 - k)).abs() < 1e-12);
        for e in &g.extrema {
            assert!(g.profile.half_dq(e.l).abs() < 1e-12 * g.profile.q(e.l));
            if e.l != 0.0 {
                let lt2 = sigma * c.sqrt() - sigma * sigma;
                assert!((e.l * e.l - lt2).abs() < 1e-12 * lt2.max(1.0));
                assert!(
                    (e.q - (a * a + 2.0 * sigma * c.sqrt() - sigma * sigma)).abs() < 1e-12 * e.q
                );
                assert!((e.second - 8.0 * lt2 / (sigma * sigma + lt2)).abs() < 1e-12);
                assert!(e.throat && e.second > 0.0);
            }
        }
        if k == 1.0 {
            // Q(l) - Q(0) = l⁴ / (σ² + l²): a quartic minimum, never a guessed one.
            for l in [0.1_f64, 1.0, 3.0] {
                let expected = l.powi(4) / (sigma * sigma + l * l);
                assert!((g.profile.q(l) - centre.q - expected).abs() < 1e-12 * centre.q);
            }
            assert_eq!(
                g.profile.isolated_extrema(),
                Err(GeometryError::NearDegenerate)
            );
        } else {
            // The interval isolation is an independent check of the closed form.
            let isolated = g.profile.isolated_extrema().unwrap();
            assert_eq!(isolated.len(), g.extrema.len());
            for (x, y) in isolated.iter().zip(&g.extrema) {
                assert!((x.l - y.l).abs() < 1e-9 && x.throat == y.throat);
            }
        }
    }
}

#[rstest]
#[case::nan_a(Profile { a: f64::NAN, ..Profile::rational(4.0, 4.0, 4.0) })]
#[case::zero_a(Profile::rational(0.0, 4.0, 4.0))]
#[case::negative_width(Profile::rational(4.0, -4.0, 4.0))]
#[case::negative_expansion(Profile::rational(4.0, 4.0, -1.0))]
#[case::huge_expansion(Profile::rational(4.0, 4.0, 1e30))]
#[case::infinite_centre(Profile { bumps: vec![Bump { expansion: 16.0, width: 4.0, center: f64::INFINITY }], ..Profile::rational(4.0, 4.0, 4.0) })]
#[case::too_many_bumps(Profile { bumps: vec![Bump { expansion: 16.0, width: 4.0, center: 0.0 }; 5], ..Profile::rational(4.0, 4.0, 4.0) })]
#[case::zero_pulse_width(Profile { pulse: Pulse { width: 0.0, ..Pulse::ellis(4.0) }, ..Profile::rational(4.0, 4.0, 4.0) })]
fn invalid_profiles_are_rejected(#[case] profile: Profile) {
    assert!(matches!(
        profile.validate(),
        Err(GeometryError::OutOfDomain(_))
    ));
}

#[test]
fn near_degenerate_cavities_are_rejected_not_guessed() {
    // C slightly above σ²: two throats and a cavity only (√C - σ)² deep.
    assert_eq!(
        Profile::rational(4.0, 4.0, 1.001).validate().unwrap_err(),
        GeometryError::NearDegenerate
    );
    assert!(Profile::rational(4.0, 4.0, 1.25).validate().is_ok());
}

#[rstest]
#[case::nan_l(f32::NAN, -1.0, 0.0)]
#[case::infinite_p(12.0, f32::INFINITY, 0.0)]
#[case::negative_impact(12.0, -1.0, -1.0)]
#[case::off_shell(12.0, -0.5, 0.0)]
#[case::outside_allowed_set(0.0, 0.0, 9.0)]
fn invalid_rays_are_rejected(#[case] l: f32, #[case] p: f32, #[case] b: f32) {
    assert_eq!(double().gpu.trace(l, p, b, 1000, None).status, INVALID);
}

#[test]
fn presets_validate_with_their_advertised_throat_counts() {
    let counts: Vec<usize> = presets()
        .iter()
        .map(|p| p.profile.validate().unwrap().throats().count())
        .collect();
    assert_eq!(counts, [2, 1, 1, 1, 2, 3, 4, 5]);
    for preset in presets() {
        let g = preset.profile.validate().unwrap();
        for e in &g.extrema {
            assert!(g.profile.half_dq(e.l).abs() < 1e-9 * e.q, "{}", preset.name);
            assert_eq!(e.throat, e.second >= 0.0, "{}", preset.name);
        }
        // Q' keeps the sign of l beyond the outermost extremum.
        let edge = g.extrema.last().unwrap().l;
        for l in [edge + 0.1, edge + 10.0, g.gpu.escape as f64] {
            assert!(g.profile.half_dq(l) > 0.0 && g.profile.half_dq(-l) < 0.0);
        }
    }
    let asymmetric = presets()[4].profile.validate().unwrap();
    let radii: Vec<f64> = asymmetric.throats().map(Extremum::radius).collect();
    assert!(
        radii[1] - radii[0] > 1.0,
        "unequal critical impacts {radii:?}"
    );
}

#[test]
fn ellis_limit_reproduces_the_original_solver() {
    let g = Profile::rational(4.0, 4.0, 0.0).validate().unwrap();
    for (l, p, b) in [
        (12.0, -1.0, 0.0),
        (12.0, -0.9, 6.0),
        (3.0, 0.8, 3.0),
        (-7.0, 0.3, 4.0),
    ] {
        let state = [l, p, 0.0];
        for (x, y) in g
            .gpu
            .rhs(state, b)
            .into_iter()
            .zip(crate::ellis::rhs(state, b, 4.0))
        {
            assert!((x - y).abs() <= 2e-7 * y.abs().max(1e-3));
        }
    }
    for ratio in [0.0, 0.1, 0.9, 0.999, 1.001, 1.2, 2.0] {
        let b = 4.0 * ratio;
        let p = -(1.0_f64 - b * b / 160.0).sqrt() as f32;
        let ours = g.gpu.trace(12.0, p, b as f32, 10_000, Some(16.0));
        let (state, steps, intensity) =
            crate::ellis::trace(12.0, p, b as f32, 4.0, 10_000, Some(16.0)).unwrap();
        assert_eq!(ours.steps, steps, "b/a={ratio}");
        assert_eq!(ours.status == ESCAPED_NEGATIVE, state[0] < 0.0);
        for (x, y) in ours.state.into_iter().zip(state) {
            assert!(
                (x - y).abs() < 1e-4 * y.abs().max(1.0),
                "b/a={ratio}: {x} vs {y}"
            );
        }
        assert!((ours.intensity - intensity).abs() < 1e-5 * intensity.max(1.0));
    }
    // The dust pulse is the Ellis one: A = a², w = a, l0 = 2a.
    for (l, t) in [(0.0, 16.0), (-8.0, 32.0), (5.0, 3.0)] {
        let q = g.gpu.metric(l).0;
        let ours = g.gpu.dust_density(l, t, q);
        let theirs = crate::ellis::dust_density(l, t, 4.0);
        assert!((ours - theirs).abs() < 1e-6 * theirs);
    }
    assert_eq!(
        (DUST_SPEED, DUST_GAMMA),
        (crate::ellis::DUST_SPEED, crate::ellis::DUST_GAMMA)
    );
}

#[rstest]
#[case::inward(12.0, -1.0, End::Negative)]
#[case::outward_from_negative(-12.0, 1.0, End::Positive)]
#[case::from_the_centre(0.0, -1.0, End::Negative)]
fn radial_rays_cross_both_throats(#[case] l: f64, #[case] p: f64, #[case] end: End) {
    let g = double();
    let ray = g.gpu.trace(l as f32, p as f32, 0.0, 100_000, None);
    assert_eq!(
        ray.status,
        if end == End::Positive {
            ESCAPED_POSITIVE
        } else {
            ESCAPED_NEGATIVE
        }
    );
    assert_eq!(ray.state[1], p as f32);
    assert_eq!(ray.state[2], 0.0);
    let distance = (ray.state[0] as f64 - l).abs();
    assert!((ray.affine as f64 - distance).abs() < 1e-5 * distance);
}

/// Angular and relative affine tolerance against the oracle, outside the near-critical
/// accuracy band |b²/Q_t - 1| < 1e-3 (classification is still checked inside it).
const ACCURACY: f64 = 1e-3;

fn check_against_quadrature(g: &Validated, l: f64, b: f64, direction: f64) -> (f64, f64) {
    compare_with_quadrature(g, l, b, direction, ACCURACY)
}

/// Compare the production trace with the quadrature at its own final |l|.
fn compare_with_quadrature(
    g: &Validated,
    l: f64,
    b: f64,
    direction: f64,
    tolerance: f64,
) -> (f64, f64) {
    let ray = trace(g, l, b, direction);
    let reference = quadrature(g, l, direction, b, ray.state[0].abs() as f64).unwrap();
    let expected = match reference.end {
        End::Positive => ESCAPED_POSITIVE,
        End::Negative => ESCAPED_NEGATIVE,
        End::Trapped { .. } => TRAPPED,
    };
    assert_eq!(ray.status, expected, "l={l} b={b}");
    assert_eq!(ray.turns, reference.turns, "l={l} b={b}");
    let angle_error = (ray.state[2] as f64 - reference.angle).abs();
    let affine_error = (ray.affine as f64 - reference.affine).abs() / reference.affine;
    assert!(
        angle_error < tolerance,
        "l={l} b={b}: φ {} vs {}",
        ray.state[2],
        reference.angle
    );
    assert!(
        affine_error < tolerance,
        "l={l} b={b}: λ {} vs {}",
        ray.affine,
        reference.affine
    );
    (angle_error, affine_error)
}

#[rstest]
#[case::radial(0.0)]
#[case::half(4.0)]
#[case::wide(7.2)]
#[case::near_critical(7.992)]
fn exterior_rays_below_the_throat_impact_cross_both_throats(#[case] b: f64) {
    let g = double();
    assert_eq!(trace(&g, 12.0, b, -1.0).status, ESCAPED_NEGATIVE);
    check_against_quadrature(&g, 12.0, b, -1.0);
}

#[rstest]
#[case::near_critical(8.008)]
#[case::between(8.4)]
#[case::above_equator(9.0)]
#[case::wide(11.0)]
fn exterior_rays_above_the_throat_impact_reflect(#[case] b: f64) {
    let g = double();
    let ray = trace(&g, 12.0, b, -1.0);
    assert_eq!(ray.status, ESCAPED_POSITIVE);
    assert_eq!(ray.turns, 1);
    // It never enters the forbidden region inside the first throat.
    let turn = match quadrature(&g, 12.0, -1.0, b, 100.0).unwrap().end {
        End::Positive => g.extrema.last().unwrap().l,
        end => panic!("{end:?}"),
    };
    assert!(turn >= 4.0);
    check_against_quadrature(&g, 12.0, b, -1.0);
}

#[test]
fn turning_points_solve_the_rational_quadratic() {
    // (x + a² - b²)(x + σ²) + C σ² = 0 with x = l², the larger root for an exterior turn.
    let g = double();
    let (a2, s2, c) = (16.0, 16.0, 64.0);
    for b in [8.4_f64, 9.0, 11.0] {
        let linear = a2 - b * b + s2;
        let constant = (a2 - b * b) * s2 + c * s2;
        // linear < 0 here, so the larger root has no cancellation.
        let x = 0.5 * (-linear + (linear * linear - 4.0 * constant).sqrt());
        let turn = super::reference::turning_point(&g, 12.0, b * b, -1.0).unwrap();
        assert!((turn - x.sqrt()).abs() < 1e-12 * turn, "b={b}");
        assert!(turn > 4.0 && turn < 12.0);
    }
}

#[rstest]
#[case::throat_exactly(8.0)]
#[case::inside_the_band(8.0 * (1.0 + 4e-6))]
#[case::inside_the_band_below(8.0 * (1.0 - 4e-6))]
fn critical_throat_impacts_stay_unresolved(#[case] b: f64) {
    let ray = trace(&double(), 12.0, b, -1.0);
    assert_eq!(ray.status, UNRESOLVED_CRITICAL);
    assert_eq!(
        ray.steps, 0,
        "no integration towards an unstable light ring"
    );
}

/// Inside the near-critical accuracy band the classification is exact but the unstable
/// ring amplifies binary32 rounding of l and p (the RK4 truncation there is only 4e-5
/// rad, and a smaller step makes the error worse); these are the measured bounds, not
/// the 1e-3 target. Compensated summation of l and p cut the 1e-4 case to 5e-4 rad but
/// cost 6–10% of every frame, so it is not used.
#[rstest]
#[case::below(8.0 * (1.0 - 1e-4), ESCAPED_NEGATIVE, 3e-3)]
#[case::above(8.0 * (1.0 + 1e-4), ESCAPED_POSITIVE, 3e-3)]
#[case::closer_below(8.0 * (1.0 - 5e-5), ESCAPED_NEGATIVE, 3e-3)]
#[case::closer_above(8.0 * (1.0 + 5e-5), ESCAPED_POSITIVE, 3e-3)]
#[case::band_edge_below(8.0 * (1.0 - 2e-5), ESCAPED_NEGATIVE, 1e-2)]
#[case::band_edge_above(8.0 * (1.0 + 2e-5), ESCAPED_POSITIVE, 1e-2)]
#[case::equator_impact(80.0_f64.sqrt(), ESCAPED_POSITIVE, ACCURACY)]
fn impacts_just_outside_the_band_are_classified(
    #[case] b: f64,
    #[case] status: u32,
    #[case] tolerance: f64,
) {
    let g = double();
    assert_eq!(trace(&g, 12.0, b, -1.0).status, status);
    let (angle, _) = compare_with_quadrature(&g, 12.0, b, -1.0, tolerance);
    println!("b={b}: |Δφ| = {angle:.2e}");
}

#[test]
fn interior_rays_between_the_throat_impacts_are_trapped() {
    let g = double();
    for direction in [1.0, -1.0] {
        let p = null_p(&g, 0.0, 8.4, direction);
        assert_eq!(g.gpu.classify(0.0, p as f32, 8.4), TRAPPED);
        assert_eq!(trace(&g, 0.0, 8.4, direction).status, TRAPPED);
        // Integrated anyway (dust on): it stays between the analytic turning points.
        let End::Trapped { left, right } = quadrature(&g, 0.0, direction, 8.4, 100.0).unwrap().end
        else {
            panic!()
        };
        assert!(left > -4.0 && right < 4.0 && (left + right).abs() < 1e-12);
        let mut state = [0.0_f32, p as f32, 0.0];
        for _ in 0..20_000 {
            state = g
                .gpu
                .rk4(state, 8.4, STEP_FRACTION * (state[0].abs() + g.gpu.scale));
            assert!(state[0] as f64 >= left - 1e-3 && state[0] as f64 <= right + 1e-3);
        }
        let ray = g.gpu.trace(0.0, p as f32, 8.4, 20_000, Some(0.0));
        assert_eq!((ray.status, ray.steps), (TRAPPED, 20_000));
        let ode = integrate(&g.profile, 0.0, p, 8.4, 1e9, 500.0, 1e-11, None);
        assert_eq!(ode.end, 0);
        // Accepted steps sample the oscillation: inside the turning points, close to them.
        assert!(ode.l_min >= left - 1e-9 && ode.l_min < left + 1e-2);
        assert!(ode.l_max <= right + 1e-9 && ode.l_max > right - 1e-2);
    }
    // Interior rays below the throat impact leave along their radial direction.
    assert_eq!(trace(&g, 0.0, 7.0, 1.0).status, ESCAPED_POSITIVE);
    assert_eq!(trace(&g, 0.0, 7.0, -1.0).status, ESCAPED_NEGATIVE);
}

#[test]
fn the_equator_is_a_stable_circular_light_ring() {
    let g = double();
    let b = 80.0_f32.sqrt();
    assert_eq!(g.gpu.classify(0.0, 0.0, b), TRAPPED);
    let ray = g.gpu.trace(0.0, 0.0, b, 5000, Some(0.0));
    assert_eq!(ray.status, TRAPPED);
    assert!(
        ray.state[0].abs() < 1e-2,
        "stays on the ring: {:?}",
        ray.state
    );
    // V'' = -b² Q''/Q² > 0 at the anti-throat; small perturbations oscillate.
    for scale in [1.0 - 1e-3, 1.0 - 1e-2] {
        let b = 80.0_f64.sqrt() * scale;
        let End::Trapped { left, right } = quadrature(&g, 0.0, 1.0, b, 100.0).unwrap().end else {
            panic!()
        };
        assert!(right < 1.0 && left > -1.0);
        assert_eq!(trace(&g, 0.0, b, 1.0).status, TRAPPED);
    }
}

#[test]
fn reference_quadrature_and_ode_agree_and_converge() {
    let g = double();
    for b in [0.0, 4.0, 7.992, 8.008, 9.0, 11.0] {
        let p = null_p(&g, 12.0, b, -1.0);
        let reference = quadrature(&g, 12.0, -1.0, b, 400.0).unwrap();
        for tolerance in [1e-10, 1e-12] {
            let ode = integrate(&g.profile, 12.0, p, b, 400.0, 1e7, tolerance, None);
            let expected = if matches!(reference.end, End::Positive) {
                1
            } else {
                -1
            };
            assert_eq!(ode.end, expected);
            assert_eq!(ode.turns, reference.turns);
            assert!(
                (ode.angle - reference.angle).abs() < 1e3 * tolerance,
                "b={b}"
            );
            assert!((ode.affine - reference.affine).abs() < 1e3 * tolerance * reference.affine);
            assert!(ode.residual < 1e3 * tolerance);
        }
        // Moving the cutoff out changes φ by about the tail b/L, and nothing else.
        let far = quadrature(&g, 12.0, -1.0, b, 4e5).unwrap();
        assert!(
            (far.angle - reference.angle - b / 400.0).abs() < 1e-4 * b.max(1.0),
            "b={b}"
        );
    }
}

#[test]
fn finite_cutoff_sky_direction_error_is_quantified() {
    // The kernel's direction sign(l) p n + (b/R) u at the cutoff against n(φ_∞).
    let g = double();
    let mut worst = 0.0_f64;
    for b in [0.5, 4.0, 7.9, 8.1, 9.0, 11.0] {
        let ray = trace(&g, 12.0, b, -1.0);
        let (l, p, phi) = (
            ray.state[0] as f64,
            ray.state[1] as f64,
            ray.state[2] as f64,
        );
        let radius = g.profile.q(l).sqrt();
        let direction = phi + (b / radius).atan2(l.signum() * p);
        let infinity = quadrature(&g, 12.0, -1.0, b, 1e9).unwrap().angle;
        worst = worst.max((direction - infinity).abs());
    }
    println!("worst sky direction error {worst:.2e} rad");
    assert!(worst < 1e-3);
}

#[test]
fn asymmetric_throats_transmit_or_reflect_by_the_narrower_barrier() {
    let g = presets()[4].profile.validate().unwrap();
    let [low, high] = [g.extrema[0].q.sqrt(), g.extrema[2].q.sqrt()];
    assert!(low < high);
    // From the positive side the higher throat at +4.7 decides; the lower one never matters.
    for (b, status) in [
        (0.5 * low, ESCAPED_NEGATIVE),
        (0.5 * (low + high), ESCAPED_POSITIVE),
    ] {
        assert_eq!(trace(&g, 20.0, b, -1.0).status, status);
        check_against_quadrature(&g, 20.0, b, -1.0);
    }
    // From the negative side, a ray between the two impacts crosses the lower throat,
    // reflects at the higher one and comes back out of the negative end.
    let b = 0.5 * (low + high);
    let ray = trace(&g, -20.0, b, 1.0);
    assert_eq!((ray.status, ray.turns), (ESCAPED_NEGATIVE, 1));
    check_against_quadrature(&g, -20.0, b, 1.0);
}

#[test]
fn production_matches_the_oracle_across_presets() {
    let mut worst = (0.0_f64, 0.0_f64, 0.0_f32);
    for preset in presets() {
        let g = preset.profile.validate().unwrap();
        let edge = g.extrema.last().unwrap().l.max(4.0);
        let start = 3.0 * edge;
        let limit = g.profile.q(start).sqrt();
        for fraction in [0.0, 0.2, 0.5, 0.7, 0.9, 0.98] {
            let b = fraction * limit;
            if g.throats().any(|t| (t.q - b * b).abs() < 1e-3 * t.q) {
                continue;
            }
            for (l, direction) in [(start, -1.0), (-start, 1.0), (start, 1.0)] {
                let (angle, affine) = check_against_quadrature(&g, l, b, direction);
                let null = trace(&g, l, b, direction).null_error;
                worst = (worst.0.max(angle), worst.1.max(affine), worst.2.max(null));
            }
        }
    }
    println!(
        "worst |Δφ| = {:.2e} rad, worst relative Δλ = {:.2e}, worst null residual {:.2e}",
        worst.0, worst.1, worst.2
    );
}

#[test]
fn dust_conserves_particle_number_and_matches_a_retarded_radial_integral() {
    use std::f64::consts::PI;
    let g = double();
    let pulse = g.profile.pulse;
    // ∫ Q n dl = π A w / 2 at every time; 4πγ times that is the particle number.
    for time in [0.0_f32, 8.0, 16.0, 24.0, 40.0] {
        let n = 200_000;
        let (lo, hi) = (-3000.0_f64, 3000.0_f64);
        let h = (hi - lo) / n as f64;
        let total: f64 = (0..n)
            .map(|i| {
                let l = lo + (i as f64 + 0.5) * h;
                let q = g.gpu.metric(l as f32).0;
                q as f64 * g.gpu.dust_density(l as f32, time, q) as f64 * h
            })
            .sum();
        let expected = PI * pulse.amplitude * pulse.width / 2.0;
        assert!(
            (total - expected).abs() < 2e-5 * expected,
            "t={time}: {total}"
        );
    }
    // Centre at l = 8 at t = 0, +4 at t = 8, 0 at t = 16, -4 at t = 24.
    for (time, centre) in [(0.0, 8.0), (8.0, 4.0), (16.0, 0.0), (24.0, -4.0)] {
        let q = g.gpu.metric(centre).0;
        let peak = q * g.gpu.dust_density(centre, time, q);
        assert!((peak - 16.0).abs() < 1e-5, "t={time}");
    }
    let gamma = 1.0 / 0.75_f64.sqrt();
    for time in [0.0_f32, 16.0, 32.0] {
        let ray = g.gpu.trace(12.0, -1.0, 0.0, 100_000, Some(time));
        let length = 12.0 - ray.state[0] as f64;
        let steps = 400_000;
        let h = length / steps as f64;
        let reference: f64 = (0..steps)
            .map(|i| {
                let s = (i as f64 + 0.5) * h;
                let l = 12.0 - s;
                let label = (l + 0.5 * (time as f64 - s) - 8.0) / 4.0;
                16.0 / (g.profile.q(l) * (1.0 + label * label).powi(2)) / (gamma * 1.5) * h
            })
            .sum();
        assert!(
            (ray.intensity as f64 - reference).abs() < 1e-3 * reference + 1e-5,
            "t={time}: {} vs {reference}",
            ray.intensity
        );
    }
}

/// Nonradial retarded emission against the independent binary64 Dormand–Prince
/// integral, over crossing, reflected and (finite-history) trapped rays.
#[test]
fn nonradial_dust_matches_the_binary64_reference() {
    let asymmetric = presets()[4].profile.validate().unwrap();
    let mut worst = 0.0_f64;
    for (g, l, direction, b) in [
        (double(), 12.0, -1.0, 4.0),
        (double(), 12.0, -1.0, 7.2),
        (double(), 12.0, -1.0, 8.4),
        (double(), 12.0, -1.0, 11.0),
        (double(), -12.0, 1.0, 6.0),
        (double(), 0.0, 1.0, 8.4),
        (asymmetric.clone(), 20.0, -1.0, 5.0),
    ] {
        let p = null_p(&g, l, b, direction);
        for time in [0.0_f32, 16.0, 32.0] {
            let ray = g
                .gpu
                .trace(l as f32, p as f32, b as f32, 10_000, Some(time));
            assert!(ray.status != UNRESOLVED_NUMERICAL && ray.status != UNRESOLVED_BUDGET);
            // Trapped: the same finite history; escaped: up to the same final |l|.
            let (cutoff, budget) = if ray.status == TRAPPED {
                (1e9, f64::from(ray.affine))
            } else {
                (f64::from(ray.state[0].abs()), 1e9)
            };
            let reference = integrate(
                &g.profile,
                l,
                p,
                b,
                cutoff,
                budget,
                1e-11,
                Some(time.into()),
            );
            let error = (f64::from(ray.intensity) - reference.intensity).abs();
            worst = worst.max(error / reference.intensity.max(1e-9));
            assert!(
                error < 1e-3 * reference.intensity + 1e-5,
                "l={l} b={b} t={time}: {} vs {}",
                ray.intensity,
                reference.intensity
            );
        }
    }
    println!("worst relative dust error {worst:.2e}");
}

#[test]
fn trapped_dust_history_carries_an_analytic_tail_bound() {
    // |l| <= l_t on a trapped ray, so for λ > Λ the pulse label is at least
    // (λ/2 - |t|/2 - l_t - l0)/w and n/ν <= A w⁴ / (Q_min (γ/2) u⁴) integrates to
    // 2 A w⁴ / (3 Q_min (γ/2) (Λ/2 - c)³).
    let g = double();
    let p = null_p(&g, 0.0, 8.4, 1.0) as f32;
    let time = 20.0_f32;
    let short = g.gpu.trace(0.0, p, 8.4, 10_000, Some(time));
    let long = g.gpu.trace(0.0, p, 8.4, 40_000, Some(time));
    let c = 0.5 * time as f64 + 4.0 + 8.0;
    let horizon = short.affine as f64;
    assert!(horizon / 2.0 > c);
    let bound = 2.0 * 16.0 * 4.0_f64.powi(4)
        / (3.0 * 64.0 * (DUST_GAMMA as f64 / 2.0) * (horizon / 2.0 - c).powi(3));
    assert!(bound < 1e-4 * short.intensity as f64);
    assert!(
        ((long.intensity - short.intensity) as f64).abs() <= bound + 1e-6 * long.intensity as f64
    );
}

proptest! {
    #![proptest_config(fixed(48))]

    #[test]
    fn analytic_derivatives_match_finite_differences(
        a in 0.5_f64..8.0, sigma in 0.5_f64..8.0, k in 0.0_f64..9.0, l in -30.0_f64..30.0,
    ) {
        let p = Profile::rational(a, sigma, k);
        let h = 1e-5 * (1.0 + l.abs());
        let dq = (p.q(l + h) - p.q(l - h)) / (2.0 * h);
        let d2 = (p.half_dq(l + h) - p.half_dq(l - h)) / (2.0 * h);
        let scale = p.q(l) / (1.0 + l.abs()) + 1.0;
        prop_assert!((2.0 * p.half_dq(l) - dq).abs() < 1e-6 * scale);
        prop_assert!((p.half_second(l) - d2).abs() < 1e-5 * (1.0 + k));
        let m = l * 0.5 + 1.0;
        if (l - m).abs() > 1e-3 {
            prop_assert!((p.slope(l, m) - (p.q(l) - p.q(m)) / (l - m)).abs() < 1e-9 * scale * (1.0 + l.abs()));
        }
        prop_assert!(p.q(l) >= a * a && (p.q(l) / (l * l + 1.0)).is_finite());
    }

    #[test]
    fn reflected_rays_mirror_the_original(
        k in 0.0_f64..9.0, l in 6.0_f64..40.0, fraction in 0.0_f64..1.0, inward in any::<bool>(),
    ) {
        let Ok(g) = Profile::rational(4.0, 4.0, k).validate() else { return Ok(()) };
        let b = fraction * g.profile.q(l).sqrt();
        let direction = if inward { -1.0 } else { 1.0 };
        let p = null_p(&g, l, b, direction) as f32;
        let (b, l) = (b as f32, l as f32);
        let ray = g.gpu.trace(l, p, b, 200_000, None);
        let mirror = g.gpu.trace(-l, -p, b, 200_000, None);
        let flipped = match ray.status {
            ESCAPED_POSITIVE => ESCAPED_NEGATIVE,
            ESCAPED_NEGATIVE => ESCAPED_POSITIVE,
            other => other,
        };
        prop_assert_eq!(mirror.status, flipped);
        prop_assert_eq!(mirror.state[0], -ray.state[0]);
        prop_assert_eq!(mirror.state[1], -ray.state[1]);
        prop_assert_eq!((mirror.state[2], mirror.affine, mirror.steps), (ray.state[2], ray.affine, ray.steps));
    }

    #[test]
    fn scaling_lengths_preserves_angles_and_scales_affine_time(
        s in 0.25_f64..4.0, k in 0.0_f64..9.0, fraction in 0.0_f64..1.0,
    ) {
        let base = Profile::rational(4.0, 4.0, k);
        let Ok(g) = base.validate() else { return Ok(()) };
        let scaled = Profile::rational(4.0 * s, 4.0 * s, k).validate().unwrap();
        let b = fraction * g.profile.q(12.0).sqrt();
        if g.throats().any(|t| (t.q - b * b).abs() < 1e-3 * t.q) {
            return Ok(());
        }
        let one = quadrature(&g, 12.0, -1.0, b, 400.0).unwrap();
        let other = quadrature(&scaled, 12.0 * s, -1.0, b * s, 400.0 * s).unwrap();
        prop_assert!((one.angle - other.angle).abs() < 1e-9 * (1.0 + one.angle));
        prop_assert!((one.affine * s - other.affine).abs() < 1e-9 * other.affine);
        let ray = trace(&g, 12.0, b, -1.0);
        let scaled_ray = trace(&scaled, 12.0 * s, b * s, -1.0);
        prop_assert_eq!(ray.status, scaled_ray.status);
        prop_assert!((ray.state[2] - scaled_ray.state[2]).abs() < 1e-4);
    }

    #[test]
    fn regular_rays_stay_on_shell_and_match_the_oracle_over_the_domain(
        a in 0.5_f64..16.0, sigma in 0.5_f64..16.0, k in 0.0_f64..9.0,
        start in 1.5_f64..6.0, fraction in 0.0_f64..0.99, inward in any::<bool>(),
    ) {
        let Ok(g) = Profile::rational(a, sigma, k).validate() else { return Ok(()) };
        let l = start * g.extrema.last().unwrap().l.abs().max(a);
        let b = fraction * g.profile.q(l).sqrt();
        if g.throats().any(|t| (t.q - b * b).abs() < 1e-3 * t.q) {
            return Ok(());
        }
        let direction = if inward { -1.0 } else { 1.0 };
        let ray = trace(&g, l, b, direction);
        prop_assert!(ray.status == ESCAPED_POSITIVE || ray.status == ESCAPED_NEGATIVE, "status {}", ray.status);
        check_against_quadrature(&g, l, b, direction);
    }
}

/// φ is accumulated unwrapped in binary32. Replaying the same steps with a binary64 sum
/// moves the error by under 1e-5 rad even at the band's edge (|φ| ≈ 14 rad, 800 steps),
/// so winding growth is not the angle error and no wrapped angle or separate winding
/// counter is needed. Phase is compared modulo 2π and unwrapped.
#[rstest]
#[case::band_edge_below(8.0 * (1.0 - 1e-4))]
#[case::band_edge_above(8.0 * (1.0 + 1e-4))]
#[case::below(8.0 * (1.0 - 1e-3))]
#[case::above(8.0 * (1.0 + 1e-3))]
#[case::regular(7.2)]
fn binary32_winding_is_not_the_angle_error(#[case] b: f64) {
    use std::f64::consts::{PI, TAU};
    let g = double();
    let ray = trace(&g, 12.0, b, -1.0);
    let reference = quadrature(&g, 12.0, -1.0, b, ray.state[0].abs() as f64).unwrap();
    // The production steps, but with φ summed in binary64.
    let mut state = [12.0_f32, null_p(&g, 12.0, b, -1.0) as f32, 0.0];
    let mut phi = 0.0_f64;
    for _ in 0..ray.steps {
        let h = STEP_FRACTION * (state[0].abs() + g.gpu.scale);
        let next = g.gpu.rk4([state[0], state[1], 0.0], b as f32, h);
        phi += f64::from(next[2]);
        state = [next[0], next[1], 0.0];
    }
    let unwrapped = f64::from(ray.state[2]) - reference.angle;
    let wrapped = (unwrapped + PI).rem_euclid(TAU) - PI;
    assert!((unwrapped - (phi - reference.angle)).abs() < 1e-5, "b={b}");
    assert!(
        (wrapped - unwrapped).abs() < 1e-12,
        "b={b}: same winding as the reference"
    );
    assert_eq!(
        (f64::from(ray.state[2]) / TAU).floor(),
        (reference.angle / TAU).floor(),
        "b={b}"
    );
}
