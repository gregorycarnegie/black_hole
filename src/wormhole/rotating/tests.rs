use super::reference::{
    self, Constants, V3, angle_between, camera, constants, cross, dot, full_rhs, integrate, n_of,
    path_direction, polar_normal, polar_rhs, quadrature,
};
use super::shared::*;
use super::*;
use crate::wormhole::reference::End;
use crate::wormhole::shared::{
    ESCAPED_NEGATIVE, ESCAPED_POSITIVE, INVALID, NULL_TOLERANCE, TRAPPED, UNRESOLVED_BUDGET,
    UNRESOLVED_CRITICAL, UNRESOLVED_NUMERICAL,
};
use crate::wormhole::{Profile, presets};
use proptest::prelude::*;
use proptest::test_runner::RngSeed;
use rstest::rstest;

fn spinning(profile: Profile, j: f64) -> Rotating {
    Rotating::new(profile.validate().unwrap(), j).unwrap()
}

fn ellis(j: f64) -> Rotating {
    spinning(Profile::rational(4.0, 4.0, 0.0), j)
}

fn double(j: f64) -> Rotating {
    spinning(Profile::rational(4.0, 4.0, 4.0), j)
}

fn fixed(cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases,
        rng_seed: RngSeed::Fixed(0x726f_7461_7465),
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

/// SplitMix64, for reproducible ray samples without a dependency.
struct Samples(u64);

impl Samples {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn unit(&mut self) -> V3 {
        let z = 2.0 * self.uniform() - 1.0;
        let phi = std::f64::consts::TAU * self.uniform();
        let r = (1.0 - z * z).sqrt();
        [r * phi.cos(), z, r * phi.sin()]
    }
}

fn to32(v: V3) -> [f32; 3] {
    v.map(|x| x as f32)
}

fn to64(v: [f32; 3]) -> V3 {
    v.map(f64::from)
}

/// The binary32 unit vector nearest a binary64 one, so both solvers start alike.
fn unit32(v: V3) -> V3 {
    let w = to64(to32(v));
    let n = dot(w, w).sqrt();
    w.map(|x| x / n)
}

#[test]
fn descriptor_is_292_bytes_without_padding() {
    use std::mem::{align_of, offset_of, size_of};
    assert_eq!(size_of::<Spinning>(), 292);
    assert_eq!(align_of::<Spinning>(), 4);
    assert_eq!(offset_of!(Spinning, spin), 240);
    assert_eq!(offset_of!(Spinning, axis), 244);
    assert_eq!(offset_of!(Spinning, omega), 256);
    let g = double(0.3);
    let bytes = bytemuck::bytes_of(&g.gpu).to_vec();
    assert_eq!(bytes.len(), 292);
    assert_eq!(
        bytemuck::bytes_of(bytemuck::from_bytes::<Spinning>(&bytes)),
        &bytes[..]
    );
    // The static descriptor is embedded unchanged.
    assert_eq!(&bytes[..240], bytemuck::bytes_of(&g.base.gpu));
}

#[rstest]
#[case::too_fast(0.46)]
#[case::ergoregion(-0.6)]
#[case::nan(f64::NAN)]
#[case::infinite(f64::INFINITY)]
fn out_of_domain_spins_are_rejected(#[case] j: f64) {
    let base = Profile::rational(4.0, 4.0, 4.0).validate().unwrap();
    assert!(matches!(
        Rotating::new(base, j),
        Err(GeometryError::OutOfDomain("j"))
    ));
}

#[test]
fn every_preset_validates_at_every_offered_spin() {
    for preset in presets() {
        for j in SPINS.into_iter().chain([MAX_SPIN, -MAX_SPIN]) {
            let g = spinning(preset.profile.clone(), j);
            for (e, &omega) in g.base.extrema.iter().zip(&g.gpu.omega) {
                let exact = g.omega(e.l);
                assert!((f64::from(omega) - exact).abs() <= 1e-6 * exact.abs().max(1e-30));
            }
        }
    }
}

/// §3.1 fixtures: a = 4, no bumps, j = 0.2 gives ω(0) = 0.1 and equatorial g_tt = -0.84.
#[test]
fn throat_frame_dragging_matches_the_specified_fixture() {
    let g = ellis(0.2);
    assert!((g.omega(0.0) - 0.1).abs() < 1e-15);
    assert!((g.g_tt_equator(0.0) + 0.84).abs() < 1e-14);
    // |j| < 1/2 leaves no ergoregion anywhere: Q ω² <= 4 j² < 1.
    for j in [MAX_SPIN, -MAX_SPIN] {
        let g = double(j);
        for i in -400..=400 {
            assert!(g.g_tt_equator(f64::from(i) * 0.1) < -0.18);
        }
    }
    // And j = 0.6 would have one: g_tt = -1 + 4 (0.6)² = 0.44 at the Ellis throat.
    assert!((-1.0_f64 + 4.0 * 0.36 - 0.44).abs() < 1e-15);
}

/// A1: the metric, its inverse and determinant, and the Eulerian tetrad, in (t, l, θ, φ).
#[test]
fn metric_inverse_and_eulerian_tetrad_are_exact() {
    let mut worst = 0.0_f64;
    for g in [ellis(0.45), double(-0.3), double(0.0)] {
        for l in [-30.0, -4.0, -0.5, 0.0, 1.0, 4.0, 12.0] {
            for theta in [1e-3, 0.3, 1.2, std::f64::consts::FRAC_PI_2, 2.9] {
                let q = g.base.profile.q(l);
                let omega = g.omega(l);
                let s2 = q * theta.sin().powi(2);
                let metric = [
                    [-1.0 + s2 * omega * omega, 0.0, 0.0, -s2 * omega],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, q, 0.0],
                    [-s2 * omega, 0.0, 0.0, s2],
                ];
                let inverse = [
                    [-1.0, 0.0, 0.0, -omega],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0 / q, 0.0],
                    [-omega, 0.0, 0.0, 1.0 / s2 - omega * omega],
                ];
                for (i, row) in metric.iter().enumerate() {
                    for j in 0..4 {
                        let product: f64 = (0..4).map(|k| row[k] * inverse[k][j]).sum();
                        let scale: f64 = (0..4)
                            .map(|k| (row[k] * inverse[k][j]).abs())
                            .sum::<f64>()
                            .max(1.0);
                        let expected = if i == j { 1.0 } else { 0.0 };
                        worst = worst.max((product - expected).abs() / scale);
                    }
                }
                // det g = -Q² sin²θ, from the 2×2 (t, φ) block times g_ll g_θθ.
                let block = metric[0][0] * metric[3][3] - metric[0][3] * metric[3][0];
                let det = block * q;
                worst = worst.max((det + q * s2).abs() / (q * s2 * (1.0 + s2 * omega * omega)));
                // e0 = ∂t + ω ∂φ, e_l, e_θ/R, e_φ/(R sin θ) are orthonormal.
                let r = q.sqrt();
                let tetrad = [
                    [1.0, 0.0, 0.0, omega],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0 / r, 0.0],
                    [0.0, 0.0, 0.0, 1.0 / s2.sqrt()],
                ];
                for a in 0..4 {
                    for b in 0..4 {
                        let inner: f64 = (0..4)
                            .flat_map(|i| (0..4).map(move |j| (i, j)))
                            .map(|(i, j)| metric[i][j] * tetrad[a][i] * tetrad[b][j])
                            .sum();
                        let eta = match (a, b) {
                            (0, 0) => -1.0,
                            (x, y) if x == y => 1.0,
                            _ => 0.0,
                        };
                        worst = worst.max((inner - eta).abs());
                    }
                }
            }
        }
    }
    assert!(worst <= 1e-11, "worst scaled error {worst:.2e}");
}

/// A2: ω' against central differences with step refinement.
#[test]
fn analytic_frame_dragging_derivative_matches_differences() {
    for g in [
        ellis(0.3),
        double(-0.45),
        spinning(presets()[6].profile.clone(), 0.2),
    ] {
        for i in -40..=40 {
            let l = f64::from(i) * 0.37 + 0.01;
            let exact = g.d_omega(l);
            let difference = |h: f64| (g.omega(l + h) - g.omega(l - h)) / (2.0 * h);
            let (coarse, fine) = (difference(1e-3), difference(5e-4));
            // Richardson: the O(h²) error drops by 4, so this is accurate to O(h⁴).
            let richardson = (4.0 * fine - coarse) / 3.0;
            let scale = g.omega(0.0).abs() / g.base.profile.a;
            assert!(
                (richardson - exact).abs() <= 1e-7 * scale,
                "l={l}: {richardson} vs {exact}"
            );
        }
    }
}

/// The pole-free (n, A) equations against the polar chart, where both are valid.
#[test]
fn pole_free_equations_match_the_polar_chart() {
    let mut s = Samples(7);
    for _ in 0..2000 {
        let g = [ellis(0.45), double(0.3), double(-0.2)][(s.uniform() * 3.0) as usize].clone();
        let l = 40.0 * s.uniform() - 20.0;
        let theta = 0.1 + (std::f64::consts::PI - 0.2) * s.uniform();
        let phi = std::f64::consts::TAU * s.uniform();
        let (p_theta, lz, p, energy) = (
            6.0 * s.uniform() - 3.0,
            6.0 * s.uniform() - 3.0,
            2.0 * s.uniform() - 1.0,
            0.5 + s.uniform(),
        );
        // π = p_θ ∂n/∂θ + p_φ/sin²θ ∂n/∂φ and A = n × π.
        let n = polar_normal(theta, phi);
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi.sin_cos();
        let d_theta = [ct * sp, -st, ct * cp];
        let d_phi = [st * cp, 0.0, -st * sp];
        let pi: V3 = std::array::from_fn(|i| p_theta * d_theta[i] + lz / (st * st) * d_phi[i]);
        let a = cross(n, pi);
        let y = [l, p, n[0], n[1], n[2], a[0], a[1], a[2], 0.0];
        assert!((constants(&y, energy).lz - lz).abs() < 1e-12 * (1.0 + lz.abs()));
        let full = full_rhs(&g, &y, energy);
        let polar = polar_rhs(&g, [l, p, theta, phi, p_theta], lz, energy);
        let dn: V3 = std::array::from_fn(|i| d_theta[i] * polar[2] + d_phi[i] * polar[3]);
        let scale = 1.0 + dot(pi, pi).sqrt();
        for i in 0..3 {
            assert!((full[2 + i] - dn[i]).abs() <= 1e-12 * scale);
        }
        assert!((full[0] - polar[0]).abs() <= 1e-15);
        assert!((full[1] - polar[1]).abs() <= 1e-12 * scale * scale);
    }
}

/// The reduced binary32 equations against the full binary64 ones at the camera, where
/// n' = χ' (Â₀ × n₀) + ψ' (z × n₀).
#[test]
fn reduced_binary32_equations_match_the_full_system() {
    let mut s = Samples(11);
    let mut worst = 0.0_f64;
    for _ in 0..2000 {
        let g = [ellis(0.45), double(0.3), double(-0.45)][(s.uniform() * 3.0) as usize].clone();
        let l = 40.0 * s.uniform() - 20.0;
        let normal = unit32(s.unit());
        let sight = unit32(s.unit());
        let (y, energy) = camera(&g, l, normal, sight);
        let full = full_rhs(&g, &y, energy);
        let (p, ray, tangent) = g.gpu.camera(
            l as f32,
            to32(normal),
            to32(sight),
            [1.0, 0.0, 0.0],
            f32::sqrt,
        );
        let reduced = g.gpu.rhs([l as f32, p, 0.0, 0.0, 0.0], ray, f32::sqrt);
        let c = constants(&y, energy);
        let k_hat = if c.k > 0.0 {
            cross(normal, to64(tangent))
        } else {
            [0.0; 3]
        };
        let along = cross(k_hat, normal);
        let around = cross(super::AXIS, normal);
        let dn: V3 = std::array::from_fn(|i| {
            f64::from(reduced[2]) * along[i] + f64::from(reduced[3]) * around[i]
        });
        let scale = 1.0 + c.k.sqrt() / g.base.profile.a;
        worst = worst
            .max((f64::from(reduced[0]) - full[0]).abs())
            .max((f64::from(reduced[1]) - full[1]).abs() / scale)
            // τ' = t' + P.
            .max((f64::from(reduced[4]) - energy - full[8]).abs() / scale);
        for i in 0..3 {
            worst = worst.max((dn[i] - full[2 + i]).abs() / scale);
        }
    }
    assert!(worst <= 2e-5, "worst scaled error {worst:.2e}");
}

/// A3: the reference keeps every invariant without renormalizing, including polar rays.
#[rstest]
#[case::equatorial([1.0, 0.0, 0.0], [-0.8, 0.0, 0.6])]
#[case::oblique([0.6, 0.48, 0.64], [-0.9, 0.1, 0.4243])]
#[case::from_the_pole([0.0, 1.0, 0.0], [0.3, -0.9, 0.3162])]
#[case::along_the_axis([0.0, 1.0, 0.0], [0.0, -1.0, 0.0])]
fn reference_conserves_every_invariant(#[case] normal: V3, #[case] sight: V3) {
    let unit = |v: V3| {
        let n = dot(v, v).sqrt();
        v.map(|x| x / n)
    };
    for g in [ellis(0.45), double(-0.3)] {
        let (y, energy) = camera(&g, 12.0, unit(normal), unit(sight));
        let out = integrate(&g, y, energy, 400.0, 1e5, 1e-12);
        assert!(out.end != 0);
        for drift in [
            out.drift_k,
            out.drift_lz,
            out.drift_norm,
            out.drift_tangency,
            out.residual,
        ] {
            assert!(drift <= 1e-9, "{out:?}");
        }
    }
}

/// §3.6: a radial ray (K = L = 0) is still dragged: n turns about z by
/// 2J/a² [l₁/√(l₁² + a²) - l₀/√(l₀² + a²)], and t = -λ.
#[test]
fn radial_rays_are_dragged_by_the_closed_form_angle() {
    let g = ellis(0.2);
    let (a, spin) = (4.0, g.spin());
    let (l0, cutoff) = (12.0, 400.0);
    let expected = |l1: f64| {
        2.0 * spin / (a * a) * (l1 / (l1 * l1 + a * a).sqrt() - l0 / (l0 * l0 + a * a).sqrt())
    };
    // n ⟂ z turns; n ∥ z cannot.
    for (normal, turns) in [([1.0, 0.0, 0.0], true), ([0.0, 1.0, 0.0], false)] {
        let sight = normal.map(|x: f64| -x);
        let (y, energy) = camera(&g, l0, normal, sight);
        assert_eq!((y[1], energy), (-1.0, 1.0));
        let out = integrate(&g, y, energy, cutoff, 1e5, 1e-12);
        assert_eq!(out.end, -1);
        let angle = expected(-cutoff);
        let n = n_of(&out.y);
        let wanted = if turns {
            // Rotation of x about +y by ψ: (cos ψ, 0, -sin ψ).
            [angle.cos(), 0.0, -angle.sin()]
        } else {
            normal
        };
        assert!(angle_between(n, wanted) < 1e-9, "{n:?} vs {wanted:?}");
        assert!((out.y[8] + out.affine).abs() < 1e-9 * out.affine);
        // The binary32 solver carries ψ itself.
        let (trace, _, _) = g.trace(l0 as f32, to32(normal), to32(sight), 100_000);
        assert_eq!(trace.status, ESCAPED_NEGATIVE);
        let l1 = f64::from(trace.state[0]);
        assert!((f64::from(trace.state[3]) - expected(l1)).abs() < 1e-5);
        assert!(
            (f64::from(trace.time) + f64::from(trace.affine)).abs()
                < 1e-4 * f64::from(trace.affine)
        );
    }
}

/// A6: at j = 0 the rotating solver is the static one, ray for ray.
#[test]
fn zero_spin_reproduces_the_static_solver() {
    let mut s = Samples(3);
    let mut worst = 0.0_f64;
    for preset in presets() {
        let g = spinning(preset.profile.clone(), 0.0);
        let edge = g.base.extrema.last().unwrap().l.max(4.0);
        for l in [3.0 * edge, 0.5, -2.0 * edge] {
            for _ in 0..150 {
                let normal = to32(s.unit());
                let sight = to32(s.unit());
                let (trace, ray, _) = g.trace(l as f32, normal, sight, 200_000);
                let p = shared::dot(sight, normal);
                let impact = ray.root_k;
                let fixed = g.base.gpu.trace(l as f32, p, impact, 200_000, None);
                assert_eq!(trace.status, fixed.status, "l={l} b={impact} p={p}");
                if trace.status == ESCAPED_POSITIVE || trace.status == ESCAPED_NEGATIVE {
                    assert_eq!(trace.state[3], 0.0);
                    worst = worst
                        .max(f64::from((trace.state[2] - fixed.state[2]).abs()))
                        .max(f64::from((trace.state[1] - fixed.state[1]).abs()));
                }
            }
        }
    }
    assert!(worst < 1e-4, "worst angle difference {worst:.2e}");
}

/// The Ellis limit also matches the original Ellis solver on both ends.
#[test]
fn zero_spin_zero_bumps_matches_the_ellis_solver() {
    let g = ellis(0.0);
    for b in [0.0_f32, 1.0, 3.9, 4.1, 8.0, 11.5] {
        for (l, side) in [(12.0_f32, -1.0_f32), (-12.0, 1.0)] {
            let normal = [1.0, 0.0, 0.0];
            let q = l * l + 16.0;
            let p = side * (1.0 - b * b / q).sqrt();
            let sight = [p, 0.0, b / q.sqrt()];
            let (trace, _, _) = g.trace(l, normal, sight, 200_000);
            let (state, _, _) = crate::ellis::trace(l, p, b, 4.0, 200_000, None).unwrap();
            let end = if state[0] > 0.0 {
                ESCAPED_POSITIVE
            } else {
                ESCAPED_NEGATIVE
            };
            assert_eq!(trace.status, end, "b={b} l={l}");
            assert!(
                (trace.state[2] - state[2]).abs() < 1e-3,
                "b={b}: {} vs {}",
                trace.state[2],
                state[2]
            );
        }
    }
}

/// A6: reversing the spin and mirroring in a plane through the axis gives the mirrored ray.
#[test]
fn spin_reversal_mirrors_rays_through_the_axis() {
    let mirror = |v: [f32; 3]| [-v[0], v[1], v[2]];
    let mut s = Samples(5);
    for profile in [
        Profile::rational(4.0, 4.0, 0.0),
        Profile::rational(4.0, 4.0, 4.0),
    ] {
        for j in [0.2, 0.45] {
            let (plus, minus) = (spinning(profile.clone(), j), spinning(profile.clone(), -j));
            for _ in 0..300 {
                let l = (24.0 * s.uniform() - 12.0) as f32;
                let (normal, sight) = (to32(s.unit()), to32(s.unit()));
                let (a, ray_a, t_a) = plus.trace(l, normal, sight, 200_000);
                let (b, ray_b, t_b) = minus.trace(l, mirror(normal), mirror(sight), 200_000);
                assert_eq!(a.status, b.status);
                assert_eq!(ray_a.energy, ray_b.energy);
                assert_eq!(ray_a.lz, -ray_b.lz);
                if a.status == ESCAPED_POSITIVE || a.status == ESCAPED_NEGATIVE {
                    assert!((a.time - b.time).abs() <= 1e-5 * a.time.abs());
                    let da = plus.direction(&a, ray_a, normal, t_a);
                    let db = minus.direction(&b, ray_b, mirror(normal), t_b);
                    assert!(angle_between(to64(mirror(da)), to64(db)) < 1e-5);
                }
            }
        }
    }
}

/// Distribution of |x| over the resolved cases, for the report.
fn percentile(values: &mut [f64], q: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * q).round() as usize]
}

/// A4: the two binary64 references agree with each other, on direction, time and end.
#[test]
fn quadrature_and_full_ode_references_agree() {
    let mut s = Samples(13);
    let (mut worst_angle, mut worst_time) = (0.0_f64, 0.0_f64);
    let mut compared = 0;
    for g in [
        ellis(0.45),
        ellis(-0.3),
        double(0.3),
        spinning(presets()[5].profile.clone(), -0.45),
    ] {
        for _ in 0..40 {
            let l = 30.0 * s.uniform() - 15.0;
            let (normal, sight) = (s.unit(), s.unit());
            let (y, energy) = camera(&g, l, normal, sight);
            let c = constants(&y, energy);
            let cutoff = 600.0;
            let Ok(path) = quadrature(&g, c, l, y[1], cutoff) else {
                continue;
            };
            if matches!(path.end, End::Trapped { .. }) {
                continue;
            }
            let out = integrate(&g, y, energy, cutoff, 1e6, 1e-12);
            let end = if matches!(path.end, End::Positive) {
                1
            } else {
                -1
            };
            assert_eq!(out.end, end);
            let p = y[1];
            let transverse: V3 = std::array::from_fn(|i| sight[i] - p * normal[i]);
            let norm = dot(transverse, transverse).sqrt();
            let tangent = if norm > 0.0 {
                transverse.map(|x| x / norm)
            } else {
                [0.0, 0.0, 1.0]
            };
            let from_path = path_direction(&g, c, &path, normal, tangent, cutoff);
            worst_angle =
                worst_angle.max(angle_between(from_path, reference::direction(&g, &out.y)));
            worst_time = worst_time.max((path.time - out.y[8]).abs() / path.time.abs().max(1.0));
            assert_eq!(path.turns, out.turns);
            compared += 1;
        }
    }
    println!("{compared} rays: worst direction {worst_angle:.2e} rad, worst time {worst_time:.2e}");
    assert!(compared > 100);
    assert!(worst_angle <= 1e-7 && worst_time <= 1e-7);
}

/// §3.4: halving the reference's tolerance (1e-12 → 5e-13) moves no end, turn count,
/// direction or time by more than the tolerance the A4/A5 comparisons rely on.
#[test]
fn reference_converges_at_half_tolerance() {
    let mut s = Samples(29);
    let (mut worst_angle, mut worst_time) = (0.0_f64, 0.0_f64);
    let mut compared = 0;
    for g in [
        ellis(0.45),
        double(-0.3),
        spinning(presets()[5].profile.clone(), 0.3),
    ] {
        for _ in 0..20 {
            let (normal, sight) = (s.unit(), s.unit());
            let (y, energy) = camera(&g, 30.0 * s.uniform() - 15.0, normal, sight);
            let full = integrate(&g, y, energy, 600.0, 1e6, 1e-12);
            let half = integrate(&g, y, energy, 600.0, 1e6, 5e-13);
            assert_eq!((full.end, full.turns), (half.end, half.turns));
            if full.end == 0 {
                continue;
            }
            let (a, b) = (
                reference::direction(&g, &full.y),
                reference::direction(&g, &half.y),
            );
            worst_angle = worst_angle.max(angle_between(a, b));
            worst_time = worst_time.max((full.y[8] - half.y[8]).abs() / half.y[8].abs().max(1.0));
            compared += 1;
        }
    }
    println!("{compared} rays: worst direction {worst_angle:.2e} rad, worst time {worst_time:.2e}");
    assert!(compared > 40);
    assert!(worst_angle <= 1e-9 && worst_time <= 1e-9);
}

/// A5: the binary32 solver against the binary64 references. Every resolved ray must reach
/// the same end; directions and times are compared at the solver's own final l.
#[test]
fn production_matches_the_references() {
    let mut s = Samples(17);
    let (mut angles, mut times) = (Vec::new(), Vec::new());
    let (mut total, mut resolved, mut trapped) = (0, 0, 0);
    let configs = [
        (Profile::rational(4.0, 4.0, 0.0), 0.15),
        (Profile::rational(4.0, 4.0, 0.0), 0.45),
        (Profile::rational(4.0, 4.0, 0.0), -0.45),
        (Profile::rational(4.0, 4.0, 4.0), 0.3),
        (presets()[4].profile.clone(), -0.3),
        (presets()[6].profile.clone(), 0.45),
    ];
    for (profile, j) in configs {
        let g = spinning(profile, j);
        let edge = g.base.extrema.last().unwrap().l.max(4.0);
        for l in [3.0 * edge, 0.25 * edge, -1.5 * edge] {
            for _ in 0..60 {
                let normal = unit32(s.unit());
                let sight = unit32(s.unit());
                let (trace, ray, tangent) = g.trace(l as f32, to32(normal), to32(sight), 400_000);
                total += 1;
                let (y, energy) = camera(&g, l, normal, sight);
                let c = constants(&y, energy);
                match trace.status {
                    UNRESOLVED_CRITICAL => continue,
                    TRAPPED => {
                        trapped += 1;
                        let path = quadrature(&g, c, l, y[1], 1e4).unwrap();
                        assert!(matches!(path.end, End::Trapped { .. }), "{path:?}");
                    }
                    ESCAPED_POSITIVE | ESCAPED_NEGATIVE => {
                        let cutoff = f64::from(trace.state[0]).abs();
                        let path = quadrature(&g, c, l, y[1], cutoff).unwrap();
                        let expected = if trace.status == ESCAPED_POSITIVE {
                            End::Positive
                        } else {
                            End::Negative
                        };
                        assert_eq!(path.end, expected, "l={l} {ray:?}");
                        let out = integrate(&g, y, energy, cutoff, 1e7, 1e-12);
                        let direction = g.direction(&trace, ray, to32(normal), tangent);
                        angles.push(angle_between(
                            to64(direction),
                            reference::direction(&g, &out.y),
                        ));
                        times.push((f64::from(trace.time) - out.y[8]).abs() / out.y[8].abs());
                    }
                    other => panic!("unexpected status {other} for l={l} {ray:?}"),
                }
                resolved += 1;
            }
        }
    }
    let count = angles.len();
    let report = |v: &mut Vec<f64>| {
        (
            percentile(v, 0.5),
            percentile(v, 0.95),
            percentile(v, 0.99),
            percentile(v, 1.0),
        )
    };
    let (a50, a95, a99, amax) = report(&mut angles);
    let (t50, t95, t99, tmax) = report(&mut times);
    println!(
        "{total} rays, {resolved} resolved ({trapped} trapped), {count} escaped compared\n\
         direction: median {a50:.1e} p95 {a95:.1e} p99 {a99:.1e} max {amax:.1e} rad\n\
         time: median {t50:.1e} p95 {t95:.1e} p99 {t99:.1e} max {tmax:.1e} relative"
    );
    assert!(resolved as f64 >= 0.99 * total as f64);
    assert!(a99 <= 1e-3 && amax <= 3e-3);
    assert!(tmax <= 1e-3);
}

/// Retrograde rays (J L > 0 for this past-directed covector) meet the displaced
/// maximum at Q = Q_x = 6 J L/√K instead of the throat. For an equatorial ray with
/// L = √K = b and P = 1, V_x = (2/3) b/√(6J) = 1 gives b = 1.5 √(6J).
#[rstest]
#[case::below(0.995, ESCAPED_NEGATIVE)]
#[case::above(1.005, ESCAPED_POSITIVE)]
fn retrograde_rays_meet_the_displaced_barrier(#[case] fraction: f64, #[case] status: u32) {
    let g = ellis(0.45);
    let critical = 1.5 * (6.0 * g.spin()).sqrt();
    assert!(critical > 9.0, "well outside the throat's b = a = 4");
    // Far away, so that P = 1 - ω L is 1 to within the band.
    let ray = Ray {
        energy: 1.0,
        k: (fraction * critical).powi(2) as f32,
        root_k: (fraction * critical) as f32,
        lz: (fraction * critical) as f32,
    };
    let l = 1000.0_f32;
    let (q, _, omega) = g.gpu.frame(l, f32::sqrt);
    let u = ray.energy + omega * ray.lz;
    let p = -(u * u - ray.k / q).sqrt();
    assert_eq!(g.gpu.classify(l, p, ray), status);
    assert_eq!(g.gpu.trace(l, p, ray, 400_000, f32::sqrt).status, status);
    // The prograde ray of the same b has its barrier at the throat, V = b/4 + ω₀ b.
    let prograde = Ray { lz: -ray.lz, ..ray };
    assert_eq!(g.gpu.classify(l, p, prograde), ESCAPED_POSITIVE);
    // And the binary64 reference agrees.
    let c = Constants {
        energy: f64::from(ray.energy),
        k: f64::from(ray.k),
        lz: f64::from(ray.lz),
    };
    let path = quadrature(&g, c, f64::from(l), -1.0, 2000.0).unwrap();
    let expected = if status == ESCAPED_NEGATIVE {
        End::Negative
    } else {
        End::Positive
    };
    assert_eq!(path.end, expected);
}

#[rstest]
#[case::exactly(1.0)]
#[case::just_below(1.0 - 5e-6)]
#[case::just_above(1.0 + 5e-6)]
fn displaced_critical_impacts_stay_unresolved(#[case] fraction: f64) {
    let g = ellis(0.45);
    let b = fraction * 1.5 * (6.0 * g.spin()).sqrt();
    let ray = Ray {
        energy: 1.0,
        k: (b * b) as f32,
        root_k: b as f32,
        lz: b as f32,
    };
    assert_eq!(g.gpu.classify(1000.0, -1.0, ray), UNRESOLVED_CRITICAL);
}

/// Rays from a pole, and along the axis, have no singular denominators.
#[test]
fn polar_rays_are_regular_and_match_the_reference() {
    let g = double(0.45);
    let mut s = Samples(23);
    for pole in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], unit32([1e-4, 1.0, 0.0])] {
        for k in 0..60 {
            let sight = if k == 0 {
                pole.map(|x: f64| -x)
            } else {
                unit32(s.unit())
            };
            let (trace, ray, tangent) = g.trace(12.0, to32(pole), to32(sight), 400_000);
            assert!(trace.status != INVALID && trace.status != UNRESOLVED_NUMERICAL);
            if trace.status == ESCAPED_POSITIVE || trace.status == ESCAPED_NEGATIVE {
                let direction = g.direction(&trace, ray, to32(pole), tangent);
                assert!(direction.iter().all(|x| x.is_finite()));
                let (y, energy) = camera(&g, 12.0, pole, sight);
                let cutoff = f64::from(trace.state[0]).abs();
                let out = integrate(&g, y, energy, cutoff, 1e7, 1e-12);
                assert!(angle_between(to64(direction), reference::direction(&g, &out.y)) < 1e-3);
            }
        }
    }
}

#[rstest]
#[case::nan_l(f32::NAN, 0.5, 1.0, 0.5, 0.5)]
#[case::infinite_p(12.0, f32::INFINITY, 1.0, 0.5, 0.5)]
#[case::negative_k(12.0, -0.5, -1.0, 0.5, 0.5)]
#[case::axial_exceeds_total(12.0, -0.5, 1.0, 1.0, 2.0)]
#[case::off_shell(12.0, -0.1, 1.0, 1.0, 0.5)]
#[case::negative_energy(12.0, -1.0, -1.0, 0.0, 0.0)]
fn invalid_rays_are_rejected(
    #[case] l: f32,
    #[case] p: f32,
    #[case] energy: f32,
    #[case] root_k: f32,
    #[case] lz: f32,
) {
    let ray = Ray {
        energy,
        k: if root_k >= 0.0 { root_k * root_k } else { -1.0 },
        root_k,
        lz,
    };
    assert_eq!(
        double(0.3).gpu.trace(l, p, ray, 1000, f32::sqrt).status,
        INVALID
    );
}

#[test]
fn a_tiny_budget_is_reported_not_guessed() {
    let (trace, _, _) = double(0.3).trace(12.0, [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 5);
    assert_eq!((trace.status, trace.steps), (UNRESOLVED_BUDGET, 5));
}

proptest! {
    #![proptest_config(fixed(4000))]

    /// A11: arbitrary cameras, frames and spins never panic, leave the valid statuses or
    /// put NaN into an escaped direction; on-shell rays stay within the null gate.
    #[test]
    fn arbitrary_rays_are_bounded_and_finite(
        preset in 0..8_usize,
        j in -MAX_SPIN..=MAX_SPIN,
        l in -60.0_f32..60.0,
        n in prop::array::uniform3(-1.0_f32..1.0),
        d in prop::array::uniform3(-1.0_f32..1.0),
    ) {
        let unit = |v: [f32; 3]| {
            let norm = shared::dot(v, v).sqrt();
            (norm > 1e-3).then(|| v.map(|x| x / norm))
        };
        let (Some(normal), Some(sight)) = (unit(n), unit(d)) else { return Ok(()) };
        let g = spinning(presets()[preset].profile.clone(), j);
        let (trace, ray, tangent) = g.trace(l, normal, sight, 20_000);
        prop_assert!(trace.status <= UNRESOLVED_NUMERICAL);
        prop_assert!(trace.status != INVALID, "the camera's own ray is always valid");
        prop_assert!(trace.null_error <= NULL_TOLERANCE);
        if trace.status == ESCAPED_POSITIVE || trace.status == ESCAPED_NEGATIVE {
            let direction = g.direction(&trace, ray, normal, tangent);
            prop_assert!(direction.iter().all(|x| x.is_finite()));
            prop_assert!(trace.time < 0.0, "past-directed");
        }
    }

    /// Malformed constants and states are refused or bounded, never a panic or a hang.
    #[test]
    fn malformed_rays_are_refused_or_bounded(
        l in prop::num::f32::ANY,
        p in prop::num::f32::ANY,
        energy in prop::num::f32::ANY,
        root_k in prop::num::f32::ANY,
        lz in prop::num::f32::ANY,
    ) {
        let ray = Ray { energy, k: root_k * root_k, root_k, lz };
        let trace = double(-0.45).gpu.trace(l, p, ray, 2_000, f32::sqrt);
        prop_assert!(trace.status <= UNRESOLVED_NUMERICAL);
        prop_assert!(trace.steps <= 2_000);
    }
}
