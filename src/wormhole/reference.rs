//! Independent binary64 references for null rays in Q(l): first-integral quadrature
//! with analytic turning points, and an adaptive Dormand–Prince ODE solver. Neither
//! shares code with the binary32 RK4 in `shared.rs`.

use super::{Profile, Validated};
use crate::separated::tanh_sinh;

/// Where a backwards ray ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    Positive,
    Negative,
    /// Confined between two ordinary turning points.
    Trapped {
        left: f64,
        right: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Path {
    pub end: End,
    /// Orbital angle and affine length from the camera to |l| = cutoff on the way
    /// out; for a trapped ray, over one full radial period instead.
    pub angle: f64,
    pub affine: f64,
    pub turns: u32,
}

/// Quadrature of dφ/dl = ±b / sqrt(Q (Q - b²)) and dλ/dl = ±sqrt(Q / (Q - b²)) along
/// the monotone legs of the ray. A leg ending at a turning point l_t is integrated in
/// u with l = l_t ∓ u², where Q - b² = (l - l_t) S(l, l_t) leaves a smooth integrand.
/// `direction` is the sign of the initial p, or 0 for a ray at rest.
pub fn quadrature(
    g: &Validated,
    l0: f64,
    direction: f64,
    b: f64,
    cutoff: f64,
) -> Result<Path, &'static str> {
    let profile = &g.profile;
    let b2 = b * b;
    if !(b >= 0.0 && profile.q(l0) >= b2 && cutoff > l0.abs()) {
        return Err("inadmissible initial data");
    }
    if g.throats().any(|t| (t.q - b2).abs() <= 1e-12 * t.q) {
        return Err("on a separatrix");
    }
    let s = if direction != 0.0 {
        direction.signum()
    } else {
        profile.half_dq(l0).signum()
    };
    if s == 0.0 {
        return Err("circular orbit");
    }
    let ahead = turning_point(g, l0, b2, s);
    let behind = turning_point(g, l0, b2, -s);
    let path = match (ahead, behind) {
        (None, _) => {
            let (angle, affine) = regular(g, b2, l0, s * cutoff);
            Path {
                end: if s > 0.0 {
                    End::Positive
                } else {
                    End::Negative
                },
                angle: b * angle,
                affine,
                turns: 0,
            }
        }
        (Some(turn), None) => {
            let (angle_in, affine_in) = leg(g, b2, l0, turn);
            let (angle_out, affine_out) = regular(g, b2, l0, -s * cutoff);
            Path {
                end: if s > 0.0 {
                    End::Negative
                } else {
                    End::Positive
                },
                angle: b * (2.0 * angle_in + angle_out),
                affine: 2.0 * affine_in + affine_out,
                turns: 1,
            }
        }
        (Some(first), Some(second)) => {
            let (angle_a, affine_a) = leg(g, b2, l0, first);
            let (angle_b, affine_b) = leg(g, b2, l0, second);
            Path {
                end: End::Trapped {
                    left: first.min(second),
                    right: first.max(second),
                },
                angle: 2.0 * b * (angle_a + angle_b),
                affine: 2.0 * (affine_a + affine_b),
                turns: 2,
            }
        }
    };
    Ok(path)
}

/// The first l beyond l0 in direction `side` with Q(l) = b², by bisection on the
/// monotone piece that holds it.
pub(crate) fn turning_point(g: &Validated, l0: f64, b2: f64, side: f64) -> Option<f64> {
    let profile = &g.profile;
    let mut from = l0;
    let mut stops: Vec<f64> = g
        .extrema
        .iter()
        .map(|e| e.l)
        .filter(|&l| side * (l - l0) > 0.0)
        .collect();
    stops.sort_by(|x, y| (side * x).total_cmp(&(side * y)));
    for to in stops {
        if profile.q(to) < b2 {
            let (mut inside, mut outside) = (from, to);
            for _ in 0..200 {
                let mid = 0.5 * (inside + outside);
                if mid == inside || mid == outside {
                    break;
                }
                if profile.q(mid) >= b2 {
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

/// Unscaled (∫ dl / sqrt(Q (Q - b²)), ∫ sqrt(Q / (Q - b²)) dl) from `from` to `to`
/// with no turning point between, split at extrema, the origin and doubling radii.
fn regular(g: &Validated, b2: f64, from: f64, to: f64) -> (f64, f64) {
    let profile = &g.profile;
    let mut stops: Vec<f64> = g.extrema.iter().map(|e| e.l).collect();
    stops.push(0.0);
    let mut radius = g.gpu.scale as f64;
    while radius < from.abs().max(to.abs()) {
        stops.extend([radius, -radius]);
        radius *= 2.0;
    }
    let (lo, hi) = (from.min(to), from.max(to));
    stops.retain(|&l| l > lo && l < hi);
    stops.extend([lo, hi]);
    stops.sort_by(f64::total_cmp);
    let mut total = (0.0, 0.0);
    for pair in stops.windows(2) {
        let angle = tanh_sinh(
            |l, _, _| {
                let q = profile.q(l);
                1.0 / (q * (q - b2)).sqrt()
            },
            pair[0],
            pair[1],
        );
        let affine = tanh_sinh(
            |l, _, _| {
                let q = profile.q(l);
                (q / (q - b2)).sqrt()
            },
            pair[0],
            pair[1],
        );
        total = (total.0 + angle, total.1 + affine);
    }
    total
}

/// `regular` from `from` up to the last extremum before `turn`, then the
/// substitution l = turn - s u² on the final monotone piece.
fn leg(g: &Validated, b2: f64, from: f64, turn: f64) -> (f64, f64) {
    let profile = &g.profile;
    let s = (turn - from).signum();
    let start = g
        .extrema
        .iter()
        .map(|e| e.l)
        .filter(|&l| s * (l - from) > 0.0 && s * (turn - l) > 0.0)
        .fold(from, |a, l| if s * (l - a) > 0.0 { l } else { a });
    let (angle, affine) = regular(g, b2, from, start);
    let reach = (turn - start).abs().sqrt();
    // Q(l) - b² = (l - turn) S(l, turn) = -s u² S, positive on the allowed side.
    let factor = |u: f64| {
        let l = turn - s * u * u;
        (profile.q(l), (-s * profile.slope(l, turn)).abs())
    };
    let tail_angle = tanh_sinh(
        |u, _, _| {
            let (q, slope) = factor(u);
            2.0 / (q * slope).sqrt()
        },
        0.0,
        reach,
    );
    let tail_affine = tanh_sinh(
        |u, _, _| {
            let (q, slope) = factor(u);
            2.0 * (q / slope).sqrt()
        },
        0.0,
        reach,
    );
    (angle + tail_angle, affine + tail_affine)
}

/// Dormand–Prince 5(4): stage coefficients, with the fifth-order weights as the last
/// row (FSAL). The systems here are autonomous, so the nodes c_i are not needed.
pub(crate) const DP_A: [[f64; 6]; 7] = [
    [0.0; 6],
    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
    [
        19372.0 / 6561.0,
        -25360.0 / 2187.0,
        64448.0 / 6561.0,
        -212.0 / 729.0,
        0.0,
        0.0,
    ],
    [
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
        0.0,
    ],
    [
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    ],
];
/// Fifth-order minus fourth-order weights, for the error estimate.
pub(crate) const DP_E: [f64; 7] = [
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
];

/// Result of `integrate`: where the ray went, with the range of l it covered.
#[derive(Clone, Copy, Debug)]
pub struct Integrated {
    /// +1 or -1 when it left |l| = cutoff outwards, 0 when the affine budget ran out.
    pub end: i8,
    pub angle: f64,
    pub affine: f64,
    pub turns: u32,
    pub l_min: f64,
    pub l_max: f64,
    /// Largest |p² + b²/Q - 1| over accepted steps.
    pub residual: f64,
    /// Dust emission ∫ n(l, t - λ) / [γ(1 + v p)] dλ when an observer time was given.
    pub intensity: f64,
}

/// Adaptive Dormand–Prince 5(4) in binary64 on (l, p, φ, λ, I), stopping exactly at
/// |l| = cutoff on an outgoing leg or at affine length `budget`. With an observer time
/// t, I integrates the test-dust emission at retarded time t - λ (v = -1/2).
#[allow(clippy::too_many_arguments)]
pub fn integrate(
    profile: &Profile,
    l0: f64,
    p0: f64,
    b: f64,
    cutoff: f64,
    budget: f64,
    tolerance: f64,
    observer_time: Option<f64>,
) -> Integrated {
    const A: [[f64; 6]; 7] = DP_A;
    const E: [f64; 7] = DP_E;
    let speed = -0.5_f64;
    let gamma = 1.0 / (1.0 - speed * speed).sqrt();
    let pulse = profile.pulse;
    let f = |y: [f64; 5]| {
        let q = profile.q(y[0]);
        let rate = b / q;
        let emission = observer_time.map_or(0.0, |t| {
            let label = (y[0] - speed * (t - y[3]) - pulse.center) / pulse.width;
            let density = pulse.amplitude / (q * (1.0 + label * label).powi(2));
            density / (gamma * (1.0 + speed * y[1]))
        });
        [
            y[1],
            rate * rate * profile.half_dq(y[0]),
            rate,
            1.0,
            emission,
        ]
    };
    let step = |y: [f64; 5], h: f64| {
        let mut k = [[0.0; 5]; 7];
        for i in 0..7 {
            let mut stage = y;
            for (j, kj) in k.iter().enumerate().take(i) {
                for c in 0..5 {
                    stage[c] += h * A[i][j] * kj[c];
                }
            }
            k[i] = f(stage);
        }
        let mut next = y;
        let mut error = 0.0_f64;
        for c in 0..5 {
            // The last row of A holds the fifth-order weights (FSAL).
            next[c] += h * (0..6).map(|i| A[6][i] * k[i][c]).sum::<f64>();
            let e = h * (0..7).map(|i| E[i] * k[i][c]).sum::<f64>();
            error = error.max(e.abs() / (tolerance * (1.0 + y[c].abs())));
        }
        (next, error)
    };
    let mut y = [l0, p0, 0.0, 0.0, 0.0];
    let mut h = 1e-3 * (1.0 + l0.abs());
    let mut out = Integrated {
        end: 0,
        angle: 0.0,
        affine: 0.0,
        turns: 0,
        l_min: l0,
        l_max: l0,
        residual: 0.0,
        intensity: 0.0,
    };
    while y[3] < budget {
        h = h.min(budget - y[3]);
        let (next, error) = step(y, h);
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
                if step(y, mid).0[0].abs() < cutoff {
                    short = mid;
                } else {
                    long = mid;
                }
            }
            y = step(y, long).0;
            out.end = y[0].signum() as i8;
        } else {
            if next[1] * y[1] < 0.0 {
                out.turns += 1;
            }
            y = next;
        }
        out.l_min = out.l_min.min(y[0]);
        out.l_max = out.l_max.max(y[0]);
        out.residual = out
            .residual
            .max((y[1] * y[1] + b * b / profile.q(y[0]) - 1.0).abs());
        if leaving {
            break;
        }
        h *= (0.9 * error.max(1e-10).powf(-0.2)).min(5.0);
    }
    out.angle = y[2];
    out.affine = y[3];
    out.intensity = y[4];
    out
}
