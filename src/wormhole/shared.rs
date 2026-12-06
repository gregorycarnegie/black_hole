// Static spherical wormholes with several throats, shared verbatim by the host and
// the CUDA kernels (no allocation, no square roots, no dynamic dispatch):
//
//   ds² = -dt² + dl² + Q(l) dΩ²,   Q(l) = l² + a² + Σ_j K_j / (σ_j² + (l - d_j)²),
//
// with K_j = C_j σ_j². No bumps is the Ellis metric. The host (`wormhole.rs`) validates
// the parameters and precomputes the extrema of Q; see verification/multi-throat.md.

pub const MAX_BUMPS: usize = 4;
/// Five throats and four anti-throats.
pub const MAX_EXTREMA: usize = 9;

/// `Trace::status` codes. A `u32`, not a Rust enum, crosses the CUDA boundary.
pub const INVALID: u32 = 0;
pub const ESCAPED_POSITIVE: u32 = 1;
pub const ESCAPED_NEGATIVE: u32 = 2;
/// Proved confined in the model by the allowed set {Q >= b²}; not a horizon.
pub const TRAPPED: u32 = 3;
/// b² within `CRITICAL_BAND` of a throat that bounds the ray's allowed interval.
pub const UNRESOLVED_CRITICAL: u32 = 4;
/// The step budget ran out before the ray escaped.
pub const UNRESOLVED_BUDGET: u32 = 5;
/// A nonfinite or off-shell state, or an end that contradicts the analytic outcome.
pub const UNRESOLVED_NUMERICAL: u32 = 6;

/// Relative half-width of the unresolved band in b² around each throat's Q.
/// The Ellis solver's band of 1e-5 in b is 2e-5 in b².
pub const CRITICAL_BAND: f32 = 2e-5;
/// Largest accepted |p² + b²/Q - 1| at the start and after every step.
pub const NULL_TOLERANCE: f32 = 1e-4;
/// Fraction of (|l| + scale) taken per RK4 step, as in the Ellis solver.
pub const STEP_FRACTION: f32 = 0.025;

/// Radial dust velocity v and γ = 1/sqrt(1-v²), as in the Ellis mode.
pub const DUST_SPEED: f32 = -0.5;
pub const DUST_GAMMA: f32 = 1.154_700_5;

/// Host-validated geometry, uploaded to the GPU as raw bytes (240 bytes, no padding).
/// Lengths are scene units; `bumps` hold (K = C σ², σ², d, 0), `extrema` hold
/// (l, Q, +1 throat or -1 anti-throat, 0) sorted by l. Unused entries are zero.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Geometry {
    pub a2: f32,
    /// Far boundary: a ray ends on an outgoing leg (l p > 0) once |l| >= escape.
    pub escape: f32,
    /// Feature length in the step size h = STEP_FRACTION (|l| + scale).
    pub scale: f32,
    pub bump_count: u32,
    pub extremum_count: u32,
    /// Test-dust pulse n = amplitude / [Q (1 + ((l - v t - center)/width)²)²].
    pub dust_amplitude: f32,
    pub dust_width: f32,
    pub dust_center: f32,
    pub bumps: [[f32; 4]; MAX_BUMPS],
    pub extrema: [[f32; 4]; MAX_EXTREMA],
}

/// Result of `Geometry::trace`. `state` is [l, p, φ] at the end of integration.
#[derive(Clone, Copy)]
pub struct Trace {
    pub state: [f32; 3],
    pub status: u32,
    pub steps: u32,
    /// Sign changes of p, i.e. radial turning points passed.
    pub turns: u32,
    pub affine: f32,
    pub intensity: f32,
    /// Largest |p² + b²/Q - 1| over the integrated states, start and end included.
    pub null_error: f32,
}

impl Geometry {
    /// (Q, Q'/2) at l.
    #[inline(always)]
    pub fn metric(&self, l: f32) -> (f32, f32) {
        let mut q = l * l + self.a2;
        let mut half_dq = l;
        for j in 0..MAX_BUMPS {
            if j as u32 >= self.bump_count {
                break;
            }
            let bump = self.bumps[j];
            let x = l - bump[2];
            let inverse = 1.0 / (bump[1] + x * x);
            let term = bump[0] * inverse;
            q += term;
            half_dq -= term * x * inverse;
        }
        (q, half_dq)
    }

    /// Hamilton's equations for H = (p² + b²/Q - 1)/2: [l', p', φ'].
    #[inline(always)]
    pub fn rhs(&self, state: [f32; 3], impact: f32) -> [f32; 3] {
        let (q, half_dq) = self.metric(state[0]);
        let rate = impact / q;
        [state[1], rate * rate * half_dq, rate]
    }

    #[inline(always)]
    pub fn rk4(&self, state: [f32; 3], impact: f32, h: f32) -> [f32; 3] {
        let k1 = self.rhs(state, impact);
        let mut next = state;
        for i in 0..3 {
            next[i] = state[i] + 0.5 * h * k1[i];
        }
        let k2 = self.rhs(next, impact);
        for i in 0..3 {
            next[i] = state[i] + 0.5 * h * k2[i];
        }
        let k3 = self.rhs(next, impact);
        for i in 0..3 {
            next[i] = state[i] + h * k3[i];
        }
        let k4 = self.rhs(next, impact);
        for i in 0..3 {
            next[i] = state[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        }
        next
    }

    /// Exact pressureless test-dust solution of ∂t(Q n) + v ∂l(Q n) = 0, given Q(l).
    #[inline(always)]
    pub fn dust_density(&self, l: f32, time: f32, q: f32) -> f32 {
        let label = (l - DUST_SPEED * time - self.dust_center) / self.dust_width;
        let shape = 1.0 + label * label;
        self.dust_amplitude / (q * shape * shape)
    }

    /// What blocks a ray of squared impact `b2` moving away from `l` in direction
    /// `side` (+1 or -1): 0 nothing (it escapes that end), 1 a throat with Q < b² (it
    /// turns back), 2 a throat within the critical band (unresolved). Only throats can
    /// block: an anti-throat beyond l sits above the throat between them.
    #[inline(always)]
    fn barrier(&self, l: f32, b2: f32, side: f32) -> u32 {
        let mut i = 0;
        while i < MAX_EXTREMA && i < self.extremum_count as usize {
            let index = if side > 0.0 {
                i
            } else {
                self.extremum_count as usize - 1 - i
            };
            let extremum = self.extrema[index];
            i += 1;
            if extremum[2] < 0.0 || side * (extremum[0] - l) < 0.0 {
                continue;
            }
            if extremum[1] < b2 * (1.0 - CRITICAL_BAND) {
                return 1;
            }
            if extremum[1] <= b2 * (1.0 + CRITICAL_BAND) {
                return 2;
            }
        }
        0
    }

    /// Analytic outcome of a valid null ray from its connected allowed interval:
    /// ESCAPED_*, TRAPPED or UNRESOLVED_CRITICAL.
    #[inline(always)]
    pub fn classify(&self, l: f32, p: f32, impact: f32) -> u32 {
        let b2 = impact * impact;
        let ahead = self.barrier(l, b2, 1.0);
        let behind = self.barrier(l, b2, -1.0);
        // A ray at rest (p = 0) can only be pushed towards an open side: Q(l) = b²
        // with Q falling towards a side would put a lower throat on that side.
        let (first, second, first_end, second_end) = if p > 0.0 {
            (ahead, behind, ESCAPED_POSITIVE, ESCAPED_NEGATIVE)
        } else if p < 0.0 {
            (behind, ahead, ESCAPED_NEGATIVE, ESCAPED_POSITIVE)
        } else if ahead == 0 && behind == 1 {
            return ESCAPED_POSITIVE;
        } else if behind == 0 && ahead == 1 {
            return ESCAPED_NEGATIVE;
        } else if ahead == 1 && behind == 1 {
            return TRAPPED;
        } else {
            return UNRESOLVED_CRITICAL;
        };
        if first == 0 {
            first_end
        } else if first == 2 || second == 2 {
            UNRESOLVED_CRITICAL
        } else if second == 0 {
            second_end
        } else {
            TRAPPED
        }
    }

    /// Trace a backwards null ray from [l, p, φ=0] with impact b >= 0, until it
    /// leaves |l| >= escape outwards. Trapped rays are integrated only when dust is
    /// on (`observer_time` is some): their intensity is then a finite-history sum
    /// over `max_steps` steps, and the status stays TRAPPED.
    #[inline(always)]
    pub fn trace(
        &self,
        l: f32,
        p: f32,
        impact: f32,
        max_steps: u32,
        observer_time: Option<f32>,
    ) -> Trace {
        let mut out = Trace {
            state: [l, p, 0.0],
            status: INVALID,
            steps: 0,
            turns: 0,
            affine: 0.0,
            intensity: 0.0,
            null_error: 0.0,
        };
        if !l.is_finite()
            || !p.is_finite()
            || !impact.is_finite()
            || impact < 0.0
            || observer_time.is_some_and(|time| !time.is_finite())
        {
            return out;
        }
        let (q, _) = self.metric(l);
        // b² <= Q(l) up to rounding: the camera must sit in the allowed set.
        if !(q > 0.0 && q.is_finite())
            || impact * impact > q * (1.0 + 1e-6)
            || (p * p + impact * impact / q - 1.0).abs() > NULL_TOLERANCE
        {
            return out;
        }
        let predicted = self.classify(l, p, impact);
        if predicted == UNRESOLVED_CRITICAL || (predicted == TRAPPED && observer_time.is_none()) {
            out.status = predicted;
            return out;
        }
        let mut state = out.state;
        for step in 0..max_steps {
            let (q, _) = self.metric(state[0]);
            let constraint = state[1] * state[1] + impact * impact / q;
            let residual = (constraint - 1.0).abs();
            if residual > out.null_error {
                out.null_error = residual;
            }
            if !(constraint.is_finite()
                && (constraint - 1.0).abs() <= NULL_TOLERANCE
                && state[2].is_finite())
            {
                out.status = UNRESOLVED_NUMERICAL;
                return out;
            }
            if state[0].abs() >= self.escape && state[0] * state[1] > 0.0 {
                let end = if state[0] > 0.0 {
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
            let h = STEP_FRACTION * (state[0].abs() + self.scale);
            let next = self.rk4(state, impact, h);
            if let Some(time) = observer_time {
                let middle = self.rk4(state, impact, 0.5 * h);
                let energy = DUST_GAMMA * (1.0 + DUST_SPEED * middle[1]);
                let (q_middle, _) = self.metric(middle[0]);
                // Optically thin, flat spectrum: dI/dλ = n / ν_emit at t_emit = t - λ.
                out.intensity +=
                    h * self.dust_density(middle[0], time - out.affine - 0.5 * h, q_middle)
                        / energy;
                if energy <= 0.0 || !out.intensity.is_finite() {
                    out.status = UNRESOLVED_NUMERICAL;
                    return out;
                }
            }
            if next[1] * state[1] < 0.0 {
                out.turns += 1;
            }
            out.affine += h;
            state = next;
            out.state = state;
            out.steps = step + 1;
        }
        out.status = if predicted == TRAPPED {
            TRAPPED
        } else {
            UNRESOLVED_BUDGET
        };
        out
    }
}
