// Rotating wormholes with radial-only frame dragging, shared verbatim by the host and
// the CUDA kernels (no allocation, no dynamic dispatch). The caller passes `sqrt`, so
// each side uses its own correctly rounded binary32 root. With N = 1:
//
//   ds² = -dt² + dl² + Q(l) [dθ² + sin²θ (dφ - ω(l) dt)²],   ω(l) = 2 J / Q(l)^(3/2),
//
// where Q(l) is the one in `shared.rs` and J = j a² (a length squared). The ray is
// past-directed, with locally measured energy 1 at the camera. The constants of motion
// are P = p_t, L = A·z and K = |A|², where A is the angular momentum vector on the
// unit sphere and z is the rotation axis. With u = P + ω L, Hamilton's equations for
// H = (p² + K/Q - u²)/2 split into exact rotations. n turns about the fixed A₀ by χ,
// and then n and A together turn about z by ψ:
//
//   l' = p,  p' = K Q'/(2Q²) + u ω' L,  χ' = √K / Q,  ψ' = -ω u,  t' = -u.
//
// The state carries τ = t + P λ (τ' = -ω L) instead of t, which grows like λ and would
// lose an ulp of |t| per step in binary32; t = τ - P λ is formed once at the end.
//
// No 1/sin θ appears anywhere, so polar rays are regular. See
// verification/rotating-wormhole.md.

use super::super::shared::{
    CRITICAL_BAND, ESCAPED_NEGATIVE, ESCAPED_POSITIVE, Geometry, INVALID, MAX_EXTREMA,
    NULL_TOLERANCE, STEP_FRACTION, TRAPPED, UNRESOLVED_BUDGET, UNRESOLVED_CRITICAL,
    UNRESOLVED_NUMERICAL,
};

/// Host-validated rotating geometry, uploaded as raw bytes (292 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Spinning {
    pub geometry: Geometry,
    /// J = j a², in length squared. 2|J| < min Q, so there is no ergoregion.
    pub spin: f32,
    /// The unit rotation axis z, in the same embedding as the camera's normal.
    pub axis: [f32; 3],
    /// ω at each extremum of `geometry`, in the same order. Unused entries are zero.
    pub omega: [f32; MAX_EXTREMA],
}

/// The constants of one ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// P = p_t. It is positive outside an ergoregion.
    pub energy: f32,
    /// K = |A|².
    pub k: f32,
    /// √K, the generalized impact parameter times the local energy.
    pub root_k: f32,
    /// L = A·z.
    pub lz: f32,
}

/// The result of `Spinning::trace`. `state` holds [l, p, χ, ψ] at the end.
#[derive(Clone, Copy)]
pub struct Trace {
    pub state: [f32; 4],
    /// Coordinate time t - t_camera. It is negative for a past-directed ray.
    pub time: f32,
    pub status: u32,
    pub steps: u32,
    /// Sign changes of p, i.e. radial turning points passed.
    pub turns: u32,
    pub affine: f32,
    /// Largest |p² + K/Q - u²| / [(p² + K/Q + u²)/2] over the integrated states.
    pub null_error: f32,
}

/// A barrier ahead: 0 none, 1 a maximum of V above P, 2 one within the critical band.
const OPEN: u32 = 0;
const BLOCKED: u32 = 1;
const CRITICAL: u32 = 2;

impl Spinning {
    /// (Q, Q'/2, ω) at l.
    #[inline(always)]
    pub fn frame(&self, l: f32, sqrt: impl Fn(f32) -> f32) -> (f32, f32, f32) {
        let (q, half_dq) = self.geometry.metric(l);
        (q, half_dq, 2.0 * self.spin / (q * sqrt(q)))
    }

    /// Camera at signed distance `l` with unit normal n (towards increasing l), looking
    /// along the unit `sight` of its local orthonormal frame. The camera is the Eulerian
    /// (zero angular momentum) observer and measures the ray's energy as 1. Returns p,
    /// the ray constants and the unit tangent t₀ = (sight - p n)/|sight - p n|, which
    /// is `fallback` for a radial ray.
    #[inline(always)]
    pub fn camera(
        &self,
        l: f32,
        normal: [f32; 3],
        sight: [f32; 3],
        fallback: [f32; 3],
        sqrt: impl Fn(f32) -> f32 + Copy,
    ) -> (f32, Ray, [f32; 3]) {
        let p = dot(sight, normal);
        let transverse = [
            sight[0] - p * normal[0],
            sight[1] - p * normal[1],
            sight[2] - p * normal[2],
        ];
        let norm = sqrt(dot(transverse, transverse));
        let tangent = if norm > 1e-8 {
            [
                transverse[0] / norm,
                transverse[1] / norm,
                transverse[2] / norm,
            ]
        } else {
            fallback
        };
        let (q, _, omega) = self.frame(l, sqrt);
        let radius = sqrt(q);
        // A = R n × (sight - p n) = R |transverse| n × t₀, so L = R |transverse| (n × t₀)·z.
        let root_k = radius * norm;
        let lz = root_k * dot(cross(normal, tangent), self.axis);
        let ray = Ray {
            energy: 1.0 - omega * lz,
            k: root_k * root_k,
            root_k,
            lz,
        };
        (p, ray, tangent)
    }

    /// Hamilton's equations: d/dλ of [l, p, χ, ψ, τ = t + P λ].
    #[inline(always)]
    pub fn rhs(&self, y: [f32; 5], ray: Ray, sqrt: impl Fn(f32) -> f32) -> [f32; 5] {
        let (q, half_dq, omega) = self.frame(y[0], sqrt);
        let inverse = 1.0 / q;
        let u = ray.energy + omega * ray.lz;
        // ω' = -(3/2) ω Q'/Q.
        let d_omega = -3.0 * omega * half_dq * inverse;
        [
            y[1],
            ray.k * half_dq * inverse * inverse + u * d_omega * ray.lz,
            ray.root_k * inverse,
            -omega * u,
            -omega * ray.lz,
        ]
    }

    #[inline(always)]
    pub fn rk4(&self, y: [f32; 5], ray: Ray, h: f32, sqrt: impl Fn(f32) -> f32 + Copy) -> [f32; 5] {
        let k1 = self.rhs(y, ray, sqrt);
        let mut next = y;
        for i in 0..5 {
            next[i] = y[i] + 0.5 * h * k1[i];
        }
        let k2 = self.rhs(next, ray, sqrt);
        for i in 0..5 {
            next[i] = y[i] + 0.5 * h * k2[i];
        }
        let k3 = self.rhs(next, ray, sqrt);
        for i in 0..5 {
            next[i] = y[i] + h * k3[i];
        }
        let k4 = self.rhs(next, ray, sqrt);
        for i in 0..5 {
            next[i] = y[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        }
        next
    }

    /// |p² + K/Q - u²| scaled by half the sum of its terms (1 for the camera's own ray at
    /// j = 0, as in the static solver).
    #[inline(always)]
    pub fn null_residual(&self, l: f32, p: f32, ray: Ray, sqrt: impl Fn(f32) -> f32) -> f32 {
        let (q, _, omega) = self.frame(l, sqrt);
        let u = ray.energy + omega * ray.lz;
        let (radial, angular, energy) = (p * p, ray.k / q, u * u);
        (radial + angular - energy).abs() / (0.5 * (radial + angular + energy))
    }

    /// How a maximum of V = √(K/Q) - ω L blocks a ray, from a quantity X that has the
    /// sign of P - V when compared with K. (At j = 0, X = Q_throat and K = b².)
    #[inline(always)]
    fn compare(x: f32, k: f32) -> u32 {
        if x < k * (1.0 - CRITICAL_BAND) {
            BLOCKED
        } else if x <= k * (1.0 + CRITICAL_BAND) {
            CRITICAL
        } else {
            OPEN
        }
    }

    /// The first maximum of V ahead of l in direction `side` that blocks the ray, or is
    /// critical. With V' = -(R'/R²)(√K - 6 J L / Q) and Q > 2|J|, the maxima of V are
    /// the throats with Q >= Q_x, the anti-throats with Q <= Q_x, and one point in each
    /// monotone piece of Q where Q crosses Q_x = 6 J L / √K (when J L > 0), whose height
    /// is exactly (2/3)√(K/Q_x). Only their order along l is needed, never the position.
    #[inline(always)]
    fn barrier(&self, l: f32, q_here: f32, ray: Ray, q_x: f32, side: f32) -> u32 {
        let g = &self.geometry;
        let m = g.extremum_count as usize;
        // Pieces and extrema in increasing l: piece 0, e_0, piece 1, ..., e_{m-1}, piece m.
        let mut step = 0;
        while step <= 2 * m && step <= 2 * MAX_EXTREMA {
            let s = if side > 0.0 { step } else { 2 * m - step };
            step += 1;
            let index = s / 2;
            let status = if s % 2 == 1 {
                let e = g.extrema[index];
                let throat = e[2] > 0.0;
                if side * (e[0] - l) < 0.0 || !(if throat { e[1] >= q_x } else { e[1] <= q_x }) {
                    continue;
                }
                let u = ray.energy + self.omega[index] * ray.lz;
                // V_e > P  <=>  √K/R_e > u_e  <=>  u_e <= 0 or Q_e u_e² < K.
                Self::compare(if u > 0.0 { e[1] * u * u } else { -1.0 }, ray.k)
            } else {
                // Piece `index` runs from e_{index-1} to e_index; Q is infinite at ±∞.
                let left = if index > 0 {
                    g.extrema[index - 1]
                } else {
                    [0.0; 4]
                };
                let right = if index < m {
                    g.extrema[index]
                } else {
                    [0.0; 4]
                };
                let rising = if index == 0 {
                    false
                } else if index == m {
                    true
                } else {
                    left[2] > 0.0
                };
                let (low, high) = if rising {
                    (left[1], if index < m { right[1] } else { f32::INFINITY })
                } else {
                    (right[1], if index > 0 { left[1] } else { f32::INFINITY })
                };
                if !(q_x > low && q_x < high) {
                    continue;
                }
                let starts_before = index == 0 || left[0] < l;
                let ends_after = index == m || right[0] > l;
                let ahead = if starts_before && ends_after {
                    // The camera's own piece: the crossing is ahead where Q is heading for Q_x.
                    if rising == (side > 0.0) {
                        q_x >= q_here
                    } else {
                        q_x <= q_here
                    }
                } else {
                    // A whole piece lies on one side of the camera.
                    if side > 0.0 {
                        !starts_before
                    } else {
                        !ends_after
                    }
                };
                if !ahead {
                    continue;
                }
                // V_x = (2/3)√(K/Q_x) > P  <=>  (9/4) P² Q_x < K.
                Self::compare(2.25 * ray.energy * ray.energy * q_x, ray.k)
            };
            if status != OPEN {
                return status;
            }
        }
        OPEN
    }

    /// Exact outcome of a valid ray from its connected allowed set {V <= P}: ESCAPED_*,
    /// TRAPPED or UNRESOLVED_CRITICAL. At J = 0 it is the static `Geometry::classify`.
    #[inline(always)]
    pub fn classify(&self, l: f32, p: f32, ray: Ray) -> u32 {
        let (q, _) = self.geometry.metric(l);
        let jl = self.spin * ray.lz;
        // Q_x = 6 J L / √K; zero puts every Q above it (no crossing, throats are maxima).
        let q_x = if jl > 0.0 && ray.root_k > 0.0 {
            6.0 * jl / ray.root_k
        } else {
            0.0
        };
        let ahead = self.barrier(l, q, ray, q_x, 1.0);
        let behind = self.barrier(l, q, ray, q_x, -1.0);
        let (first, second, first_end, second_end) = if p > 0.0 {
            (ahead, behind, ESCAPED_POSITIVE, ESCAPED_NEGATIVE)
        } else if p < 0.0 {
            (behind, ahead, ESCAPED_NEGATIVE, ESCAPED_POSITIVE)
        } else if ahead == OPEN && behind == BLOCKED {
            return ESCAPED_POSITIVE;
        } else if behind == OPEN && ahead == BLOCKED {
            return ESCAPED_NEGATIVE;
        } else if ahead == BLOCKED && behind == BLOCKED {
            return TRAPPED;
        } else {
            return UNRESOLVED_CRITICAL;
        };
        if first == OPEN {
            first_end
        } else if first == CRITICAL || second == CRITICAL {
            UNRESOLVED_CRITICAL
        } else if second == OPEN {
            second_end
        } else {
            TRAPPED
        }
    }

    /// Trace a past-directed ray from [l, p, χ = 0, ψ = 0, τ = 0] until it leaves
    /// |l| >= escape outwards. Trapped and critical rays are classified, not integrated.
    #[inline(always)]
    pub fn trace(
        &self,
        l: f32,
        p: f32,
        ray: Ray,
        max_steps: u32,
        sqrt: impl Fn(f32) -> f32 + Copy,
    ) -> Trace {
        let mut out = Trace {
            state: [l, p, 0.0, 0.0],
            time: 0.0,
            status: INVALID,
            steps: 0,
            turns: 0,
            affine: 0.0,
            null_error: 0.0,
        };
        let finite = l.is_finite()
            && p.is_finite()
            && ray.energy.is_finite()
            && ray.k.is_finite()
            && ray.root_k.is_finite()
            && ray.lz.is_finite();
        if !finite || ray.k < 0.0 || ray.root_k < 0.0 || ray.lz.abs() > ray.root_k {
            return out;
        }
        let (q, _, omega) = self.frame(l, sqrt);
        // The camera's own ray has u > 0 (a positive measured energy) and is on shell.
        if !(q > 0.0 && q.is_finite())
            || ray.energy + omega * ray.lz <= 0.0
            || self.null_residual(l, p, ray, sqrt) > NULL_TOLERANCE
        {
            return out;
        }
        let predicted = self.classify(l, p, ray);
        if predicted == UNRESOLVED_CRITICAL || predicted == TRAPPED {
            out.status = predicted;
            return out;
        }
        let mut y = [l, p, 0.0, 0.0, 0.0];
        for step in 0..max_steps {
            let residual = self.null_residual(y[0], y[1], ray, sqrt);
            if residual > out.null_error {
                out.null_error = residual;
            }
            if !(residual <= NULL_TOLERANCE
                && y[2].is_finite()
                && y[3].is_finite()
                && y[4].is_finite())
            {
                out.status = UNRESOLVED_NUMERICAL;
                return out;
            }
            if y[0].abs() >= self.geometry.escape && y[0] * y[1] > 0.0 {
                let end = if y[0] > 0.0 {
                    ESCAPED_POSITIVE
                } else {
                    ESCAPED_NEGATIVE
                };
                out.status = if end == predicted {
                    end
                } else {
                    UNRESOLVED_NUMERICAL
                };
                return out;
            }
            let h = STEP_FRACTION * (y[0].abs() + self.geometry.scale);
            let next = self.rk4(y, ray, h, sqrt);
            if next[1] * y[1] < 0.0 {
                out.turns += 1;
            }
            out.affine += h;
            y = next;
            out.state = [y[0], y[1], y[2], y[3]];
            out.time = y[4] - ray.energy * out.affine;
            out.steps = step + 1;
        }
        out.status = UNRESOLVED_BUDGET;
        out
    }
}

/// The outgoing sky direction, unnormalized, at the end of a ray that started at n₀
/// with unit tangent t₀. `chi` and `psi` hold (sin, cos) of the final χ and ψ. `radial`
/// is sign(l) p and `angular` is √K/R at the end. n turns about A₀ (the axis n₀ × t₀) by
/// χ, and then everything turns about z by ψ.
#[inline(always)]
pub fn sky_direction(
    normal: [f32; 3],
    tangent: [f32; 3],
    axis: [f32; 3],
    chi: (f32, f32),
    psi: (f32, f32),
    radial: f32,
    angular: f32,
) -> [f32; 3] {
    let (s, c) = chi;
    let mut v = [0.0; 3];
    for i in 0..3 {
        let n = normal[i] * c + tangent[i] * s;
        let t = tangent[i] * c - normal[i] * s;
        v[i] = radial * n + angular * t;
    }
    let (s, c) = psi;
    let along = dot(axis, v) * (1.0 - c);
    let turned = cross(axis, v);
    [
        v[0] * c + turned[0] * s + axis[0] * along,
        v[1] * c + turned[1] * s + axis[1] * along,
        v[2] * c + turned[2] * s + axis[2] * along,
    ]
}

#[inline(always)]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
