//! Independent binary64 references for rotating rays. None of them shares code with the
//! binary32 solver in `shared.rs`.
//!
//! - `integrate` steps the full pole-free state (l, p, n, A, t) with adaptive
//!   Dormand–Prince 5(4). It recomputes K, L and u from the state, so invariant drift
//!   stays visible.
//! - `polar_rhs` gives Hamilton's equations in the polar chart, away from the poles.
//! - `quadrature` integrates the first integrals along monotone radial legs. Its turning
//!   points come from bisection on V between the extrema of Q and the crossings of
//!   Q = Q_x, all found here in binary64.

use super::Rotating;
use crate::separated::tanh_sinh;
use crate::wormhole::reference::{DP_A, DP_E, End};

pub type V3 = [f64; 3];

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn axpy(a: f64, x: V3, y: V3) -> V3 {
    [a * x[0] + y[0], a * x[1] + y[1], a * x[2] + y[2]]
}

/// State [l, p, n, A, t] of `integrate`.
pub type State = [f64; 9];

pub fn n_of(y: &State) -> V3 {
    [y[2], y[3], y[4]]
}

pub fn a_of(y: &State) -> V3 {
    [y[5], y[6], y[7]]
}

/// The constants of a ray: P = p_t, K = |A|², L = A·z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    pub energy: f64,
    pub k: f64,
    pub lz: f64,
}

/// The camera's past-directed ray in binary64, with measured energy 1: the state and P.
pub fn camera(m: &Rotating, l: f64, normal: V3, sight: V3) -> (State, f64) {
    let p = dot(sight, normal);
    let transverse = axpy(-p, normal, sight);
    let radius = m.base.profile.q(l).sqrt();
    let a = cross(normal, transverse).map(|x| radius * x);
    let energy = 1.0 - m.omega(l) * dot(a, super::AXIS);
    (
        [l, p, normal[0], normal[1], normal[2], a[0], a[1], a[2], 0.0],
        energy,
    )
}

pub fn constants(y: &State, energy: f64) -> Constants {
    let a = a_of(y);
    Constants {
        energy,
        k: dot(a, a),
        lz: dot(a, super::AXIS),
    }
}

/// The scaled null residual |p² + K/Q - u²| / [(p² + K/Q + u²)/2].
pub fn null_residual(m: &Rotating, y: &State, energy: f64) -> f64 {
    let c = constants(y, energy);
    let q = m.base.profile.q(y[0]);
    let u = energy + m.omega(y[0]) * c.lz;
    let (radial, angular, measured) = (y[1] * y[1], c.k / q, u * u);
    (radial + angular - measured).abs() / (0.5 * (radial + angular + measured))
}

/// Hamilton's equations for H = (p² + |A|²/Q - u²)/2 with u = P + ω A·z, from the
/// angular momentum algebra on T*S²: n' = B × n, A' = B × A, B = A/Q - ω u z.
pub fn full_rhs(m: &Rotating, y: &State, energy: f64) -> State {
    let profile = &m.base.profile;
    let l = y[0];
    let (q, half_dq) = (profile.q(l), profile.half_dq(l));
    let (omega, d_omega) = (m.omega(l), m.d_omega(l));
    let (n, a) = (n_of(y), a_of(y));
    let c = constants(y, energy);
    let u = energy + omega * c.lz;
    let b = axpy(-omega * u, super::AXIS, a.map(|x| x / q));
    let (dn, da) = (cross(b, n), cross(b, a));
    [
        y[1],
        c.k * half_dq / (q * q) + u * d_omega * c.lz,
        dn[0],
        dn[1],
        dn[2],
        da[0],
        da[1],
        da[2],
        -u,
    ]
}

/// The polar chart with its pole on the rotation axis +y: n = (sin θ sin φ, cos θ,
/// sin θ cos φ), so that p_φ = A·z.
pub fn polar_normal(theta: f64, phi: f64) -> V3 {
    [
        theta.sin() * phi.sin(),
        theta.cos(),
        theta.sin() * phi.cos(),
    ]
}

/// Hamilton's equations in (l, p, θ, φ, p_θ) for constant p_φ = L and P, valid only
/// away from the poles: d/dλ of [l, p, θ, φ, p_θ].
pub fn polar_rhs(m: &Rotating, y: [f64; 5], lz: f64, energy: f64) -> [f64; 5] {
    let profile = &m.base.profile;
    let (l, p, theta, p_theta) = (y[0], y[1], y[2], y[4]);
    let (q, half_dq) = (profile.q(l), profile.half_dq(l));
    let (omega, d_omega) = (m.omega(l), m.d_omega(l));
    let (s, c) = theta.sin_cos();
    let u = energy + omega * lz;
    [
        p,
        (p_theta * p_theta + lz * lz / (s * s)) * half_dq / (q * q) + u * d_omega * lz,
        p_theta / q,
        lz / (q * s * s) - omega * u,
        lz * lz * c / (q * s * s * s),
    ]
}

/// The result of `integrate`.
#[derive(Clone, Copy, Debug)]
pub struct Integrated {
    /// +1 or -1 when it left |l| = cutoff outwards, 0 when the affine budget ran out.
    pub end: i8,
    pub y: State,
    pub affine: f64,
    pub turns: u32,
    /// Largest drift over accepted steps of K, L (both relative to the initial K), of
    /// |n|² - 1, of n·A (relative to √K), and the largest scaled null residual.
    pub drift_k: f64,
    pub drift_lz: f64,
    pub drift_norm: f64,
    pub drift_tangency: f64,
    pub residual: f64,
}

/// Adaptive Dormand–Prince 5(4) on the full state, stopping exactly at |l| = cutoff on
/// an outgoing leg or at affine length `budget`. Nothing is renormalized.
pub fn integrate(
    m: &Rotating,
    y0: State,
    energy: f64,
    cutoff: f64,
    budget: f64,
    tolerance: f64,
) -> Integrated {
    let step = |y: &State, h: f64| {
        let mut k = [[0.0; 9]; 7];
        for i in 0..7 {
            let mut stage = *y;
            for (j, kj) in k.iter().enumerate().take(i) {
                for c in 0..9 {
                    stage[c] += h * DP_A[i][j] * kj[c];
                }
            }
            k[i] = full_rhs(m, &stage, energy);
        }
        let mut next = *y;
        let mut error = 0.0_f64;
        for c in 0..9 {
            next[c] += h * (0..6).map(|i| DP_A[6][i] * k[i][c]).sum::<f64>();
            let e = h * (0..7).map(|i| DP_E[i] * k[i][c]).sum::<f64>();
            error = error.max(e.abs() / (tolerance * (1.0 + y[c].abs())));
        }
        (next, error)
    };
    let start = constants(&y0, energy);
    let scale_k = start.k.max(1e-300);
    let mut out = Integrated {
        end: 0,
        y: y0,
        affine: 0.0,
        turns: 0,
        drift_k: 0.0,
        drift_lz: 0.0,
        drift_norm: 0.0,
        drift_tangency: 0.0,
        residual: null_residual(m, &y0, energy),
    };
    let mut y = y0;
    let mut h = 1e-3 * (1.0 + y0[0].abs());
    while out.affine < budget {
        h = h.min(budget - out.affine);
        let (next, error) = step(&y, h);
        if error > 1.0 {
            h *= (0.9 * error.powf(-0.2)).max(0.2);
            continue;
        }
        let leaving = next[0].abs() >= cutoff && next[0] * next[1] > 0.0;
        if leaving {
            // Shorten the final step until it lands on |l| = cutoff.
            let (mut short, mut long) = (0.0, h);
            for _ in 0..100 {
                let mid = 0.5 * (short + long);
                if step(&y, mid).0[0].abs() < cutoff {
                    short = mid;
                } else {
                    long = mid;
                }
            }
            y = step(&y, long).0;
            out.affine += long;
            out.end = y[0].signum() as i8;
        } else {
            if next[1] * y[1] < 0.0 {
                out.turns += 1;
            }
            y = next;
            out.affine += h;
        }
        let c = constants(&y, energy);
        let (n, a) = (n_of(&y), a_of(&y));
        out.drift_k = out.drift_k.max((c.k - start.k).abs() / scale_k);
        out.drift_lz = out.drift_lz.max((c.lz - start.lz).abs() / scale_k.sqrt());
        out.drift_norm = out.drift_norm.max((dot(n, n) - 1.0).abs());
        out.drift_tangency = out
            .drift_tangency
            .max(dot(n, a).abs() / scale_k.sqrt().max(1.0));
        out.residual = out.residual.max(null_residual(m, &y, energy));
        if leaving {
            break;
        }
        h *= (0.9 * error.max(1e-10).powf(-0.2)).min(5.0);
    }
    out.y = y;
    out
}

/// The unit outgoing sky direction of an `integrate` state: sign(l) p n + (A × n)/R.
pub fn direction(m: &Rotating, y: &State) -> V3 {
    let radius = m.base.profile.q(y[0]).sqrt();
    let v = axpy(
        y[0].signum() * y[1],
        n_of(y),
        cross(a_of(y), n_of(y)).map(|x| x / radius),
    );
    let norm = dot(v, v).sqrt();
    v.map(|x| x / norm)
}

/// The angle between two directions, atan2(|d₁ × d₂|, d₁·d₂).
pub fn angle_between(a: V3, b: V3) -> f64 {
    let c = cross(a, b);
    dot(c, c).sqrt().atan2(dot(a, b))
}

/// Where `quadrature` takes a ray.
#[derive(Clone, Copy, Debug)]
pub struct Path {
    pub end: End,
    /// Rotation about A₀ and then about z, coordinate time and affine length from the
    /// camera to |l| = cutoff; for a trapped ray, over one radial period instead.
    pub chi: f64,
    pub psi: f64,
    pub time: f64,
    pub affine: f64,
    pub turns: u32,
}

/// Values of the potential at l: (Q, R, ω, u, F = u² - K/Q, V = √K/R - ω L).
fn local(m: &Rotating, c: Constants, l: f64) -> (f64, f64, f64, f64, f64, f64) {
    let q = m.base.profile.q(l);
    let r = q.sqrt();
    let omega = m.omega(l);
    let u = c.energy + omega * c.lz;
    (
        q,
        r,
        omega,
        u,
        u * u - c.k / q,
        c.k.sqrt() / r - omega * c.lz,
    )
}

/// Every l where V can turn: the extrema of Q, and the crossings of Q = 6 J L/√K on
/// each monotone piece of Q inside |l| < cutoff.
fn stops(m: &Rotating, c: Constants, cutoff: f64) -> Vec<f64> {
    let profile = &m.base.profile;
    let mut ends: Vec<f64> = m.base.extrema.iter().map(|e| e.l).collect();
    let mut out = ends.clone();
    let jl = m.spin() * c.lz;
    if jl > 0.0 && c.k > 0.0 {
        let level = 6.0 * jl / c.k.sqrt();
        ends.insert(0, -cutoff);
        ends.push(cutoff);
        for pair in ends.windows(2) {
            let (mut lo, mut hi) = (pair[0], pair[1]);
            let below = profile.q(lo) < level;
            if below == (profile.q(hi) < level) {
                continue;
            }
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                if (profile.q(mid) < level) == below {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            out.push(0.5 * (lo + hi));
        }
    }
    out.sort_by(f64::total_cmp);
    out
}

/// The first l beyond l0 in direction `side` with V(l) = P, by bisection on the
/// monotone piece of V that holds it.
fn turning_point(
    m: &Rotating,
    c: Constants,
    stops: &[f64],
    l0: f64,
    side: f64,
    cutoff: f64,
) -> Option<f64> {
    let mut ahead: Vec<f64> = stops
        .iter()
        .copied()
        .filter(|&l| side * (l - l0) > 0.0)
        .collect();
    ahead.sort_by(|x, y| (side * x).total_cmp(&(side * y)));
    ahead.push(side * cutoff);
    let open = |l: f64| local(m, c, l).5 <= c.energy;
    let mut from = l0;
    for to in ahead {
        if !open(to) {
            let (mut inside, mut outside) = (from, to);
            for _ in 0..200 {
                let mid = 0.5 * (inside + outside);
                if mid == inside || mid == outside {
                    break;
                }
                if open(mid) {
                    inside = mid;
                } else {
                    outside = mid;
                }
            }
            return Some(inside);
        }
        from = to;
    }
    None
}

/// Unscaled ∫ (√K/Q, -ω u, -u, 1) |dl| / √F from `from` to `to`, with no turning point
/// between, split at the stops, the origin and doubling radii.
fn regular(m: &Rotating, c: Constants, stops: &[f64], from: f64, to: f64) -> [f64; 4] {
    let mut cuts: Vec<f64> = stops.to_vec();
    cuts.push(0.0);
    let mut radius = f64::from(m.base.gpu.scale);
    while radius < from.abs().max(to.abs()) {
        cuts.extend([radius, -radius]);
        radius *= 2.0;
    }
    let (lo, hi) = (from.min(to), from.max(to));
    cuts.retain(|&l| l > lo && l < hi);
    cuts.extend([lo, hi]);
    cuts.sort_by(f64::total_cmp);
    let mut total = [0.0; 4];
    for pair in cuts.windows(2) {
        for (i, slot) in total.iter_mut().enumerate() {
            *slot += tanh_sinh(
                |l, _, _| {
                    let (q, _, omega, u, f, _) = local(m, c, l);
                    let weight = 1.0 / f.sqrt();
                    weight * [c.k.sqrt() / q, -omega * u, -u, 1.0][i]
                },
                pair[0],
                pair[1],
            );
        }
    }
    total
}

/// `regular` up to the last stop before `turn`, then l = turn - s y² on the final
/// monotone piece, where F = (l - turn) S(l) with S free of cancellation.
fn leg(m: &Rotating, c: Constants, stops: &[f64], from: f64, turn: f64) -> [f64; 4] {
    let profile = &m.base.profile;
    let s = (turn - from).signum();
    let start = stops
        .iter()
        .copied()
        .filter(|&l| s * (l - from) > 0.0 && s * (turn - l) > 0.0)
        .fold(from, |a, l| if s * (l - a) > 0.0 { l } else { a });
    let mut total = regular(m, c, stops, from, start);
    let (q_t, r_t, _, u_t, _, _) = local(m, c, turn);
    let two_jl = 2.0 * m.spin() * c.lz;
    // S = slope(l, turn) [K/(Q Q_t) - (u + u_t) 2 J L (R_t² + R_t R + R²)/((R_t + R) R³ R_t³)].
    let factor = |y: f64| {
        let l = turn - s * y * y;
        let (q, r, omega, u, _, _) = local(m, c, l);
        let bracket = c.k / (q * q_t)
            - (u + u_t) * two_jl * (r_t * r_t + r_t * r + r * r) / ((r_t + r) * q * r * q_t * r_t);
        let slope = profile.slope(l, turn) * bracket;
        (q, omega, u, 2.0 / (-s * slope).sqrt())
    };
    let reach = (turn - start).abs().sqrt();
    for (i, slot) in total.iter_mut().enumerate() {
        *slot += tanh_sinh(
            |y, _, _| {
                let (q, omega, u, weight) = factor(y);
                weight * [c.k.sqrt() / q, -omega * u, -u, 1.0][i]
            },
            0.0,
            reach,
        );
    }
    total
}

/// Quadrature of the first integrals along the monotone legs of the ray from l0 with
/// constants `c`. `direction` is the sign of the initial p, or 0 for a ray at rest.
pub fn quadrature(
    m: &Rotating,
    c: Constants,
    l0: f64,
    direction: f64,
    cutoff: f64,
) -> Result<Path, &'static str> {
    let (_, _, _, u0, f0, _) = local(m, c, l0);
    if !(c.k >= 0.0 && u0 > 0.0 && f0 >= -1e-12 * u0 * u0 && cutoff > l0.abs()) {
        return Err("inadmissible initial data");
    }
    let stops = stops(m, c, cutoff);
    if stops.iter().any(|&l| {
        let v = local(m, c, l).5;
        (v - c.energy).abs() <= 1e-12 * (v.abs() + c.energy.abs())
    }) {
        return Err("on a separatrix");
    }
    let s = if direction != 0.0 {
        direction.signum()
    } else {
        // At rest, the radial force F'/2 = u ω' L + K Q'/(2Q²) sets the way.
        let profile = &m.base.profile;
        let q = profile.q(l0);
        (u0 * m.d_omega(l0) * c.lz + c.k * profile.half_dq(l0) / (q * q)).signum()
    };
    if s == 0.0 {
        return Err("circular orbit");
    }
    let ahead = turning_point(m, c, &stops, l0, s, cutoff);
    let behind = turning_point(m, c, &stops, l0, -s, cutoff);
    let side = |sign: f64| {
        if sign > 0.0 {
            End::Positive
        } else {
            End::Negative
        }
    };
    let (end, sums, turns) = match (ahead, behind) {
        (None, _) => (side(s), regular(m, c, &stops, l0, s * cutoff), 0),
        (Some(turn), None) => {
            let back = leg(m, c, &stops, l0, turn);
            let out = regular(m, c, &stops, l0, -s * cutoff);
            (side(-s), std::array::from_fn(|i| 2.0 * back[i] + out[i]), 1)
        }
        (Some(first), Some(second)) => {
            let (a, b) = (leg(m, c, &stops, l0, first), leg(m, c, &stops, l0, second));
            let end = End::Trapped {
                left: first.min(second),
                right: first.max(second),
            };
            (end, std::array::from_fn(|i| 2.0 * (a[i] + b[i])), 2)
        }
    };
    Ok(Path {
        end,
        chi: sums[0],
        psi: sums[1],
        time: sums[2],
        affine: sums[3],
        turns,
    })
}

/// The unit sky direction of a `quadrature` path that escaped through |l| = cutoff,
/// from the camera's n₀ and unit tangent t₀: n₀ turns about A₀ by χ, then about z by ψ.
pub fn path_direction(m: &Rotating, c: Constants, path: &Path, n0: V3, t0: V3, cutoff: f64) -> V3 {
    let (_, r, _, _, f, _) = local(m, c, cutoff);
    let (s, co) = path.chi.sin_cos();
    let n = axpy(s, t0, n0.map(|x| x * co));
    let t = axpy(-s, n0, t0.map(|x| x * co));
    // Outgoing: the radial speed √F is along the escape side's outward normal.
    let v = axpy(f.max(0.0).sqrt(), n, t.map(|x| x * c.k.sqrt() / r));
    let z = super::AXIS;
    let (s, co) = path.psi.sin_cos();
    let turned = cross(z, v);
    let along = dot(z, v) * (1.0 - co);
    let w: V3 = std::array::from_fn(|i| v[i] * co + turned[i] * s + z[i] * along);
    let norm = dot(w, w).sqrt();
    w.map(|x| x / norm)
}
