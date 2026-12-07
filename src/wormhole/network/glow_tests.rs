//! The collar glow and the carried screen vector of `shared.rs` (plan item 276), against an
//! independent binary64 integration of the geodesic and of parallel transport
//! f' = -Γ(k, f) in the static collar's (s, θ, φ) chart.

use proptest::prelude::*;

use super::reference::{Vec3, add, cross3, dot, mul, norm, sub};
use super::shared::{
    self, COLLAR, ESCAPED, GLOW_PERIOD, Glow, MAX_CROSSINGS, UNRESOLVED_NUMERICAL,
};
use super::*;

fn scene(name: &str) -> Validated {
    scenes()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap()
        .validate()
        .unwrap()
}

fn f32s(v: Vec3) -> [f32; 3] {
    v.map(|x| x as f32)
}

fn wide(v: [f32; 3]) -> Vec3 {
    v.map(f64::from)
}

fn unit(v: Vec3) -> Vec3 {
    mul(v, 1.0 / norm(v))
}

/// The part of w orthogonal to the unit d, normalised.
fn screen(w: Vec3, d: Vec3) -> Vec3 {
    unit(sub(w, mul(d, dot(w, d))))
}

fn trace(net: &Validated, region: u32, x: Vec3, d: Vec3, s: f64, glow: Glow) -> shared::Trace {
    net.gpu.trace(
        region,
        f32s(x),
        f32s(d),
        s as f32,
        MAX_CROSSINGS,
        f32::INFINITY,
        glow,
        f32::sqrt,
        f32::sin_cos,
    )
}

fn glow(time: f64, e1: Vec3) -> Glow {
    Glow {
        time: time as f32,
        basis: f32s(e1),
    }
}

/// The unit n, e_θ and e_φ of the collar's sphere at (θ, φ).
fn sphere_frame(theta: f64, phi: f64) -> [Vec3; 3] {
    let (st, ct, sp, cp) = (theta.sin(), theta.cos(), phi.sin(), phi.cos());
    [
        [st * cp, st * sp, ct],
        [ct * cp, ct * sp, -st],
        [-sp, cp, 0.0],
    ]
}

/// Derivative of [s, θ, φ, ṡ, θ̇, φ̇, f^s, f^θ, f^φ] for the spatial metric
/// ds² + R²(dθ² + sin²θ dφ²): the geodesic and parallel transport, with the Christoffel
/// symbols Γ^s_θθ = -RR', Γ^s_φφ = -RR' sin²θ, Γ^θ_sθ = Γ^φ_sφ = R'/R,
/// Γ^θ_φφ = -sinθ cosθ, Γ^φ_θφ = cotθ. Time decouples: the metric is ultrastatic.
fn transport_rhs(pair: &Pair, y: [f64; 9]) -> [f64; 9] {
    let (r, dr) = pair.collar_radius(y[0]);
    let (st, ct) = (y[1].sin(), y[1].cos());
    let (ds, dt, dp) = (y[3], y[4], y[5]);
    let (fs, ft, fp) = (y[6], y[7], y[8]);
    let h = dr / r;
    [
        ds,
        dt,
        dp,
        r * dr * (dt * dt + st * st * dp * dp),
        -2.0 * h * ds * dt + st * ct * dp * dp,
        -2.0 * h * ds * dp - 2.0 * ct / st * dt * dp,
        r * dr * (dt * ft + st * st * dp * fp),
        -h * (ds * ft + dt * fs) + st * ct * dp * fp,
        -h * (ds * fp + dp * fs) - ct / st * (dt * fp + dp * ft),
    ]
}

fn rk4(pair: &Pair, y: [f64; 9], h: f64) -> [f64; 9] {
    let shift = |a: [f64; 9], k: [f64; 9], c: f64| std::array::from_fn(|i| a[i] + c * k[i]);
    let k1 = transport_rhs(pair, y);
    let k2 = transport_rhs(pair, shift(y, k1, 0.5 * h));
    let k3 = transport_rhs(pair, shift(y, k2, 0.5 * h));
    let k4 = transport_rhs(pair, shift(y, k3, h));
    std::array::from_fn(|i| y[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0)
}

/// Collar vector V = -V^s n + R V^θ e_θ + R sinθ V^φ e_φ (its part along n is -ds/dλ).
fn to_vector(r: f64, theta: f64, phi: f64, c: [f64; 3]) -> Vec3 {
    let [n, et, ep] = sphere_frame(theta, phi);
    add(
        add(mul(n, -c[0]), mul(et, r * c[1])),
        mul(ep, r * theta.sin() * c[2]),
    )
}

fn to_components(r: f64, theta: f64, phi: f64, v: Vec3) -> [f64; 3] {
    let [n, et, ep] = sphere_frame(theta, phi);
    [-dot(v, n), dot(v, et) / r, dot(v, ep) / (r * theta.sin())]
}

/// Follow the static collar ray from s = -L at the unit n with collar vector v carrying f,
/// until it reaches s = ±L moving outwards: (s, n, v, f) there. The chart is turned so the
/// ray's orbit plane is the equator θ = π/2 and the start is φ = 0, away from the poles.
fn reference_leg(pair: &Pair, n: Vec3, v: Vec3, f: Vec3) -> (f64, Vec3, Vec3, Vec3) {
    let normal = unit(cross3(n, v));
    let axes = [n, cross3(normal, n), normal];
    let into = |w: Vec3| axes.map(|a| dot(w, a));
    let back = |w: Vec3| {
        add(
            add(mul(axes[0], w[0]), mul(axes[1], w[1])),
            mul(axes[2], w[2]),
        )
    };
    let (theta, phi) = (std::f64::consts::FRAC_PI_2, 0.0);
    let l = pair.length;
    let r0 = pair.collar_radius(-l).0;
    let cv = to_components(r0, theta, phi, into(v));
    let cf = to_components(r0, theta, phi, into(f));
    let mut y = [-l, theta, phi, cv[0], cv[1], cv[2], cf[0], cf[1], cf[2]];
    let out = |y: &[f64; 9]| y[0].abs() >= l && y[0] * y[3] > 0.0;
    for _ in 0..1_000_000 {
        let next = rk4(pair, y, 1e-3);
        if out(&next) {
            // Land on the join from the last state: correct the step by Newton on s.
            let target = l * next[0].signum();
            let mut h = (target - y[0]) / y[3];
            let mut landed = rk4(pair, y, h);
            for _ in 0..4 {
                h += (target - landed[0]) / landed[3];
                landed = rk4(pair, y, h);
            }
            y = landed;
            break;
        }
        y = next;
    }
    assert!(
        y[0].abs() >= l - 1e-9,
        "the reference ray did not leave: {y:?}"
    );
    let r = pair.collar_radius(y[0]).0;
    let [n, _, _] = sphere_frame(y[1], y[2]);
    let v = to_vector(r, y[1], y[2], [y[3], y[4], y[5]]);
    let f = to_vector(r, y[1], y[2], [y[6], y[7], y[8]]);
    (y[0], back(n), back(v), back(f))
}

/// Rays from the join at s = -L of the static collar (a = 2, L = 4, r_join = 4.5), with
/// impact b = r_join sin α away from the throat orbit b = a.
fn collar_rays() -> Vec<(f64, f64, Vec3, Vec3, Vec3)> {
    let mut rays = Vec::new();
    for (i, alpha) in [0.05_f64, 0.2, 0.35, 0.6, 0.9, 1.2].into_iter().enumerate() {
        for (j, beta) in [0.0_f64, 0.7, 1.9, 2.8].into_iter().enumerate() {
            let (theta, phi) = (0.6 + 0.2 * i as f64, 0.3 + 0.9 * j as f64);
            let [n, et, ep] = sphere_frame(theta, phi);
            let t = add(mul(et, beta.cos()), mul(ep, beta.sin()));
            // Inwards (ds/dλ > 0): the part along n is negative.
            let v = add(mul(n, -alpha.cos()), mul(t, alpha.sin()));
            let e1 = screen([0.3, -0.5, 0.8], v);
            let e2 = cross3(v, e1);
            rays.push((theta, phi, v, e1, e2));
        }
    }
    rays
}

#[test]
fn static_collar_transport_matches_binary64_parallel_transport() {
    let net = scene("Smooth collar");
    let pair = &net.scene.pairs[0];
    let mut checked = 0;
    for (theta, phi, v, e1, e2) in collar_rays() {
        let b = 4.5 * dot(v, sphere_frame(theta, phi)[0]).abs().acos().sin();
        if (b - 2.0).abs() < 0.2 {
            continue;
        }
        let n = sphere_frame(theta, phi)[0];
        let start = |e: Vec3| trace(&net, COLLAR, n, v, -4.0, glow(0.0, e));
        let (g1, g2) = (start(e1), start(e2));
        assert_eq!(g1.status, ESCAPED, "{theta} {phi} {v:?}");
        assert!(g1.polarized);
        let (s, n_end, v_end, f_end) = reference_leg(pair, n, v, e1);
        let (_, _, _, f2_end) = reference_leg(pair, n, v, e2);
        // The reference keeps |f| = 1 and f ⟂ v: transport is an isometry.
        assert!((norm(f_end) - 1.0).abs() < 1e-9 && dot(f_end, v_end).abs() < 1e-9);
        let end = u32::from(s > 0.0);
        let out = |e: Vec3| wide(net.gpu.carry_out(end, f32s(n_end), f32s(e), f32::sqrt));
        let (d, f, f2) = (out(v_end), out(f_end), out(f2_end));
        assert_eq!(
            g1.region as usize,
            net.scene.pairs[0].ends[end as usize].region
        );
        let close = |a: Vec3, b: Vec3| norm(sub(a, b)) < 2e-4;
        assert!(close(wide(g1.direction), d), "{:?} {d:?}", g1.direction);
        assert!(close(wide(g1.basis), f), "{:?} {f:?}", g1.basis);
        assert!(close(wide(g2.basis), f2), "{:?} {f2:?}", g2.basis);
        // Screen norm, transversality and handedness after the collar.
        let (b1, b2, dir) = (wide(g1.basis), wide(g2.basis), wide(g1.direction));
        assert!((norm(b1) - 1.0).abs() < 1e-5 && dot(b1, dir).abs() < 1e-5);
        assert!(norm(sub(cross3(b1, b2), dir)) < 1e-4);
        checked += 1;
    }
    assert!(checked >= 20, "{checked}");
}

#[test]
fn a_thin_shell_carries_the_screen_like_the_direction() {
    let net = scene("Single pair");
    let x = [0.0, 0.0, 8.0];
    for tilt in [0.0_f64, 0.08, 0.15, 0.22] {
        let d = unit([tilt, 0.3 * tilt, -1.0]);
        let e1 = screen([1.0, 0.2, 0.0], d);
        let g = trace(&net, 0, x, d, 0.0, glow(0.0, e1));
        assert_eq!((g.status, g.region, g.crossings), (ESCAPED, 1, 1));
        // Entry point on the sphere of radius 2 at the origin.
        let (b, c) = (dot(x, d), dot(x, x) - 4.0);
        let hit = add(x, mul(d, -b - (b * b - c).sqrt()));
        let (_, _, [dv, de]) = reference::cross(&net, 0, hit, [d, e1]);
        assert!(norm(sub(wide(g.direction), dv)) < 1e-5);
        assert!(norm(sub(wide(g.basis), de)) < 1e-5, "{:?} {de:?}", g.basis);
        // No collar, no glow.
        assert_eq!(g.stokes, [0.0; 3]);
    }
}

/// ∫ n(s) (1 + cos 2π t/T)/2 dλ along the radial ray of the static collar seen from z = 12:
/// the join is 7.5 away, s = -L + λ, and the light left at t = t_camera - 7.5 - λ.
fn radial_glow(camera_time: f64, retarded: bool) -> f64 {
    let (l, steps) = (4.0, 20_000);
    let h = 2.0 * l / steps as f64;
    (0..steps)
        .map(|i| {
            let lambda = (i as f64 + 0.5) * h;
            let s = -l + lambda;
            let g = 1.0 - (s / l).powi(2);
            let t = if retarded {
                camera_time - 7.5 - lambda
            } else {
                camera_time
            };
            let flash = 0.5 * (1.0 + (std::f64::consts::TAU * t / f64::from(GLOW_PERIOD)).cos());
            h * f64::from(shared::GLOW_DENSITY) * g.powi(3) * flash
        })
        .sum()
}

#[test]
fn the_glow_arrives_at_the_retarded_time() {
    let net = scene("Smooth collar");
    let (x, d) = ([0.0, 0.0, 12.0], [0.0, 0.0, -1.0]);
    for camera_time in [0.0, 1.5, 3.0, 5.25, 7.0] {
        let g = trace(&net, 0, x, d, 0.0, glow(camera_time, [1.0, 0.0, 0.0]));
        assert_eq!((g.status, g.region), (ESCAPED, 1));
        let expected = radial_glow(camera_time, true);
        let got = f64::from(g.stokes[0]);
        assert!(
            (got - expected).abs() < 1e-4 * (1.0 + expected),
            "{camera_time}: {got} {expected}"
        );
        // The instantaneous value differs: the delay is visible.
        assert!((radial_glow(camera_time, false) - expected).abs() > 1e-2);
        // A radial ray crosses ∂s along it: unpolarized, and e1 stays a unit screen vector.
        assert_eq!((g.stokes[1], g.stokes[2]), (0.0, 0.0));
        let b = wide(g.basis);
        assert!((norm(b) - 1.0).abs() < 1e-6 && dot(b, wide(g.direction)).abs() < 1e-6);
    }
}

#[test]
fn rotating_collars_glow_but_report_no_polarization() {
    let net = scene("Rotating collar");
    let x = [0.0, 0.0, 12.0];
    let through = trace(
        &net,
        0,
        x,
        [0.05, 0.0, -1.0],
        0.0,
        glow(2.0, [1.0, 0.0, 0.0]),
    );
    assert_eq!(through.status, ESCAPED);
    assert!(!through.polarized && through.stokes[0] > 0.0 && through.stokes[0].is_finite());
    // A ray that misses the mouth keeps its polarization (there is none to gather).
    let miss = trace(&net, 0, x, [0.0, 1.0, 0.0], 0.0, glow(2.0, [1.0, 0.0, 0.0]));
    assert!(miss.polarized && miss.stokes == [0.0; 3]);
}

fn ray_start() -> impl Strategy<Value = Vec3> {
    (-1.0..1.0f64, 0.0..std::f64::consts::TAU).prop_map(|(z, phi): (f64, f64)| {
        let r = (1.0 - z * z).sqrt();
        [r * phi.cos(), r * phi.sin(), z]
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1000))]

    /// The glow is read along the ray and never changes it; intensities are finite and
    /// nonnegative, the measured frequency stays positive, and a polarized ray ends with a
    /// unit screen vector orthogonal to it.
    #[test]
    fn the_glow_leaves_the_ray_alone(
        scene_index in 0usize..11,
        x in prop::array::uniform3(-20.0..20.0f64),
        d in ray_start(),
        w in ray_start(),
        time in -20.0..20.0f64,
    ) {
        let net = scenes()[scene_index].validate().unwrap();
        prop_assume!(net.check_camera(0, x).is_ok());
        prop_assume!(norm(sub(w, mul(d, dot(w, d)))) > 0.1);
        let e1 = screen(w, d);
        let off = trace(&net, 0, x, d, 0.0, Glow::OFF);
        let on = trace(&net, 0, x, d, 0.0, glow(time, e1));
        prop_assert!(on.status != UNRESOLVED_NUMERICAL || off.status == UNRESOLVED_NUMERICAL);
        prop_assert_eq!(
            (on.status, on.region, on.direction, on.distance, on.time, on.crossings, on.steps),
            (off.status, off.region, off.direction, off.distance, off.time, off.crossings, off.steps)
        );
        prop_assert_eq!(off.stokes, [0.0; 3]);
        prop_assert!(on.stokes[0] >= 0.0 && on.stokes[0].is_finite());
        let linear = (on.stokes[1].powi(2) + on.stokes[2].powi(2)).sqrt();
        prop_assert!(linear <= shared::GLOW_POLARIZATION * on.stokes[0] * (1.0 + 1e-5) + 1e-7);
        if on.status == ESCAPED && on.polarized {
            let (b, dir) = (wide(on.basis), wide(on.direction));
            prop_assert!((norm(b) - 1.0).abs() < 1e-4 && dot(b, dir).abs() < 1e-4);
        }
    }
}
