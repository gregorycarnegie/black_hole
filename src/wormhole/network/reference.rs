//! Binary64 reference for wormhole networks. It shares no code with `shared.rs`: it reads
//! the scene's binary64 description, finds entries from the closest approach of the line
//! to each centre, maps vectors with the binary64 pair maps, and gives a collar passage by
//! quadrature of its first integrals instead of integrating the geodesic.

use super::{Validated, shared};
use crate::separated::tanh_sinh;

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn mul(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn apply(m: Mat3, v: Vec3) -> Vec3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

pub fn transpose(m: Mat3) -> Mat3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| m[j][i]))
}

/// O = R diag(-1, 1, 1), with R the rotation by |w| radians about w (Rodrigues).
pub fn pair_map(w: Vec3) -> Mat3 {
    let angle = norm(w);
    let k = if angle > 0.0 {
        mul(w, 1.0 / angle)
    } else {
        [0.0, 0.0, 1.0]
    };
    let (s, c) = angle.sin_cos();
    let rotation = [0, 1, 2].map(|i| {
        [0, 1, 2].map(|j| {
            let cross = match (i, j) {
                (0, 1) => -k[2],
                (0, 2) => k[1],
                (1, 0) => k[2],
                (1, 2) => -k[0],
                (2, 0) => -k[1],
                (2, 1) => k[0],
                _ => 0.0,
            };
            (if i == j { c } else { 0.0 }) + s * cross + (1.0 - c) * k[i] * k[j]
        })
    });
    rotation.map(|row| [-row[0], row[1], row[2]])
}

/// (region, centre, join radius, partner) of mouth `i` in the scene's binary64
/// description.
pub fn mouth(net: &Validated, i: usize) -> (usize, Vec3, f64, usize) {
    let pair = &net.scene.pairs[i / 2];
    let end = &pair.ends[i % 2];
    (
        end.region,
        end.center,
        pair.radius + 0.625 * pair.length,
        i ^ 1,
    )
}

/// The first mouth of `region` entered by X + s d (|d| = 1), as (mouth, s). A tangent
/// line does not enter. `skip` is the mouth just left.
pub fn first_entry(
    net: &Validated,
    region: usize,
    x: Vec3,
    d: Vec3,
    skip: Option<usize>,
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for i in 0..2 * net.scene.pairs.len() {
        let (r, c, a, _) = mouth(net, i);
        if r != region || Some(i) == skip {
            continue;
        }
        let m = sub(c, x);
        let along = dot(m, d);
        let closest = norm(sub(m, mul(d, along)));
        if along <= 0.0 || closest >= a {
            continue;
        }
        let s = along - (a * a - closest * closest).sqrt();
        if best.is_none_or(|(_, b)| s < b) {
            best = Some((i, s.max(0.0)));
        }
    }
    best
}

/// Cross mouth `i` at `hit`, carrying the vectors of `frame` (the first is the ray
/// direction): returns the partner's region, the point on its sphere and the frame.
pub fn cross<const N: usize>(
    net: &Validated,
    i: usize,
    hit: Vec3,
    frame: [Vec3; N],
) -> (usize, Vec3, [Vec3; N]) {
    let (_, c, a, partner) = mouth(net, i);
    let o = net.maps[i];
    let n = mul(sub(hit, c), 1.0 / norm(sub(hit, c)));
    let (region, c_to, _, _) = mouth(net, partner);
    let frame = frame.map(|v| apply(o, sub(v, mul(n, 2.0 * dot(v, n)))));
    (region, add(c_to, mul(apply(o, n), a)), frame)
}

/// A collar passage entered at an end with impact b ≥ 0: whether it transmits (b < a)
/// or turns back (a < b ≤ r_join), the angle Δφ it turns in its plane and the affine
/// length Δλ = -Δt, by tanh-sinh quadrature of dφ/ds = b/(R√(R² - b²)) and
/// dλ/ds = R/√(R² - b²) over the monotone legs. The bounce's turning point is at
/// x_t² = y_t = 3 - √(9 - 8(b - a)/L), where R - b = (s² - s_t²)/L (3/4 - (x² + y_t)/8)
/// is evaluated from the distance to s_t, without cancellation.
pub fn collar_passage(a: f64, l: f64, b: f64) -> (bool, f64, f64) {
    let radius = |s: f64| {
        let x2 = (s / l).powi(2);
        a + l * x2 * (0.75 - 0.125 * x2)
    };
    if b < a {
        let phi = tanh_sinh(
            |s, _, _| {
                let r = radius(s);
                b / (r * ((r - b) * (r + b)).sqrt())
            },
            0.0,
            l,
        );
        let lambda = tanh_sinh(
            |s, _, _| {
                let r = radius(s);
                r / ((r - b) * (r + b)).sqrt()
            },
            0.0,
            l,
        );
        return (true, 2.0 * phi, 2.0 * lambda);
    }
    let u = (b - a) / l;
    let yt = 8.0 * u / (3.0 + (9.0 - 8.0 * u).sqrt());
    let st = l * yt.sqrt();
    let gap = |s: f64, from_turn: f64| {
        let x2 = (s / l).powi(2);
        from_turn * (s + st) / l * (0.75 - 0.125 * (x2 + yt))
    };
    let phi = tanh_sinh(
        |s, from_turn, _| {
            let r = radius(s);
            b / (r * (gap(s, from_turn) * (r + b)).sqrt())
        },
        st,
        l,
    );
    let lambda = tanh_sinh(
        |s, from_turn, _| {
            let r = radius(s);
            r / (gap(s, from_turn) * (r + b)).sqrt()
        },
        st,
        l,
    );
    (false, 2.0 * phi, 2.0 * lambda)
}

/// A rotating collar's passage, entered at an end with P = 1 and constants K = |A|² and
/// Lz = A·z: whether it transmits, the turns χ (about A₀) and ψ (about z), the affine
/// length λ and the lag τ = t + λ. On each monotone leg dλ/ds = 1/√F with
/// F = u² - K/R², u = 1 + ω Lz, and dχ = √K/R² dλ, dψ = -ω u dλ, dτ = -ω Lz dλ. F is even
/// in s, so both legs are the same. The turning point is the outermost root of F, found by
/// a scan of 20 000 points and bisection: a test oracle, not a certified one. Also returns
/// |max V - 1| over the scan, V = √K/R - ω Lz, how near the ray comes to a circular orbit.
pub fn rotating_passage(pair: &super::Pair, k: f64, lz: f64) -> (bool, [f64; 4], f64) {
    let (a, l, spin) = (
        pair.radius,
        pair.length,
        pair.spin * pair.radius * pair.radius,
    );
    let radius = |s: f64| {
        let x = s / l;
        (
            a + l * x * x * (0.75 - 0.125 * x * x),
            0.5 * x * (3.0 - x * x),
        )
    };
    let omega = |s: f64| {
        let ((r, dr), x) = (radius(s), s / l);
        let g = 1.0 - x * x;
        let w = g.powi(3);
        let dw = -6.0 * x * g * g / l;
        (
            2.0 * spin * w / r.powi(3),
            2.0 * spin * (dw - 3.0 * w * dr / r) / r.powi(3),
        )
    };
    let f = |s: f64| {
        let ((r, _), (w, _)) = (radius(s), omega(s));
        (1.0 + w * lz).powi(2) - k / (r * r)
    };
    let df = |s: f64| {
        let ((r, dr), (w, dw)) = (radius(s), omega(s));
        2.0 * (1.0 + w * lz) * dw * lz + 2.0 * k * dr / r.powi(3)
    };
    const SCAN: usize = 20_000;
    let mut turn = None;
    let mut peak = f64::NEG_INFINITY;
    for i in 0..=SCAN {
        let s = l * (1.0 - i as f64 / SCAN as f64);
        let (r, _) = radius(s);
        peak = peak.max(k.sqrt() / r - omega(s).0 * lz);
        if turn.is_none() && f(s) <= 0.0 {
            let (mut lo, mut hi) = (s, l * (1.0 - (i - 1) as f64 / SCAN as f64));
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if !(mid > lo && mid < hi) {
                    break;
                }
                if f(mid) <= 0.0 { lo = mid } else { hi = mid }
            }
            turn = Some(hi);
        }
    }
    let from = turn.unwrap_or(0.0);
    let slope = df(from);
    // Near the turning point F = F'(s_t)(s - s_t) to relative O(s - s_t), without
    // the cancellation of F(s) - F(s_t).
    let rate = |s: f64, gap: f64| {
        if turn.is_some() && gap < 1e-6 * l {
            slope * gap
        } else {
            f(s)
        }
    };
    let leg =
        |g: &dyn Fn(f64) -> f64| 2.0 * tanh_sinh(|s, gap, _| g(s) / rate(s, gap).sqrt(), from, l);
    let chi = leg(&|s| k.sqrt() / radius(s).0.powi(2));
    let psi = leg(&|s| {
        let w = omega(s).0;
        -w * (1.0 + w * lz)
    });
    let lambda = leg(&|_| 1.0);
    let tau = leg(&|s| -omega(s).0 * lz);
    (turn.is_none(), [chi, psi, lambda, tau], (peak - 1.0).abs())
}

/// Pass through mouth `i` at `hit` along d by its collar (quadrature), or its thin shell:
/// returns the mouth the ray leaves by, its region, the point on that sphere, the
/// direction, the affine length spent inside, the lag τ and how near the throat's
/// circular orbit it came (|b - a|/a at j = 0; infinite for a thin shell).
pub fn pass(
    net: &Validated,
    i: usize,
    hit: Vec3,
    d: Vec3,
) -> (usize, usize, Vec3, Vec3, f64, f64, f64) {
    let pair = &net.scene.pairs[i / 2];
    if pair.length == 0.0 {
        let (region, x, [d]) = cross(net, i, hit, [d]);
        return (i ^ 1, region, x, d, 0.0, 0.0, f64::INFINITY);
    }
    if pair.spin != 0.0 {
        return rotating_pass(net, i, hit, d);
    }
    let (region, c, join, partner) = mouth(net, i);
    let n = mul(sub(hit, c), 1.0 / norm(sub(hit, c)));
    let dn = dot(d, n);
    let tangent = sub(d, mul(n, dn));
    let along = norm(tangent);
    let e = if along > 0.0 {
        mul(tangent, 1.0 / along)
    } else {
        [0.0; 3]
    };
    let closeness = (join * along - pair.radius).abs() / pair.radius;
    let (transmits, phi, lambda) = collar_passage(pair.radius, pair.length, join * along);
    let (sin, cos) = phi.sin_cos();
    let n = add(mul(n, cos), mul(e, sin));
    let e = sub(mul(e, cos), mul(sub(hit, c), sin / norm(sub(hit, c))));
    // Leaving outwards with the entering speeds, in mouth i's exterior frame.
    let out = add(mul(n, -dn), mul(e, along));
    if !transmits {
        return (i, region, add(c, mul(n, join)), out, lambda, 0.0, closeness);
    }
    let o = net.maps[i];
    let (region, c_to, _, _) = mouth(net, partner);
    (
        partner,
        region,
        add(c_to, mul(apply(o, n), join)),
        apply(o, out),
        lambda,
        0.0,
        closeness,
    )
}

/// `pass` through a rotating collar, in collar coordinates: n turns towards e by χ, then n
/// and the direction turn about the spin axis by ψ.
fn rotating_pass(
    net: &Validated,
    i: usize,
    hit: Vec3,
    d: Vec3,
) -> (usize, usize, Vec3, Vec3, f64, f64, f64) {
    let pair = &net.scene.pairs[i / 2];
    let (_, c, join, partner) = mouth(net, i);
    let n = mul(sub(hit, c), 1.0 / norm(sub(hit, c)));
    let flip = |w: Vec3, n: Vec3| sub(w, mul(n, 2.0 * dot(w, n)));
    let v = net.to_collar(i, if i % 2 == 1 { flip(d, n) } else { d });
    let n = net.to_collar(i, n);
    let z = mul(pair.axis, 1.0 / norm(pair.axis));
    let p = -dot(v, n);
    let tangent = sub(v, mul(n, -p));
    let along = norm(tangent);
    let e = if along > 0.0 {
        mul(tangent, 1.0 / along)
    } else {
        [0.0; 3]
    };
    let a = mul(cross3(n, tangent), join);
    let (transmits, [chi, psi, lambda, tau], closeness) =
        rotating_passage(pair, dot(a, a), dot(a, z));
    let (sin, cos) = chi.sin_cos();
    let n1 = add(mul(n, cos), mul(e, sin));
    let t1 = sub(mul(e, cos), mul(n, sin));
    let p1 = if transmits { p } else { -p };
    let v1 = add(mul(n1, -p1), mul(t1, along));
    let turn = |w: Vec3| {
        let (sin, cos) = psi.sin_cos();
        add(
            add(mul(w, cos), mul(cross3(z, w), sin)),
            mul(z, dot(z, w) * (1.0 - cos)),
        )
    };
    let (n1, v1) = (turn(n1), turn(v1));
    let exit = if transmits { partner } else { i };
    let n_out = net.from_collar(exit, n1);
    let v_out = net.from_collar(exit, if exit % 2 == 1 { flip(v1, n1) } else { v1 });
    let (region, c_out, _, _) = mouth(net, exit);
    (
        exit,
        region,
        add(c_out, mul(n_out, join)),
        v_out,
        lambda,
        tau,
        closeness,
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub region: usize,
    pub position: Vec3,
    pub direction: Vec3,
    pub distance: f64,
    /// t - t_camera: -distance plus the lag of rotating collars.
    pub time: f64,
    /// The mouths entered, in order.
    pub crossings: Vec<usize>,
    /// The smallest |b - a|/a of the collar passages: how near the throat's circular orbit
    /// the ray came.
    pub critical: f64,
    pub status: u32,
}

/// Follow a ray from x in `region` along d until it reaches a sky or has crossed
/// `max_crossings` times.
pub fn trace(net: &Validated, region: usize, x: Vec3, d: Vec3, max_crossings: usize) -> Trace {
    let mut out = Trace {
        region,
        position: x,
        direction: mul(d, 1.0 / norm(d)),
        distance: 0.0,
        time: 0.0,
        crossings: Vec::new(),
        critical: f64::INFINITY,
        status: shared::INVALID,
    };
    let mut skip = None;
    loop {
        let Some((i, s)) = first_entry(net, out.region, out.position, out.direction, skip) else {
            out.status = shared::ESCAPED;
            return out;
        };
        if out.crossings.len() >= max_crossings {
            out.status = shared::UNRESOLVED_CROSSINGS;
            return out;
        }
        let hit = add(out.position, mul(out.direction, s));
        let (exit, region, position, direction, inside, lag, closeness) =
            pass(net, i, hit, out.direction);
        out.critical = out.critical.min(closeness);
        out.distance += s + inside;
        out.time += lag - s - inside;
        out.region = region;
        out.position = position;
        out.direction = direction;
        out.crossings.push(i);
        skip = Some(exit);
    }
}
