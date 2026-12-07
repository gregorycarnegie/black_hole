// Wormhole networks, shared verbatim by the host and the CUDA kernels (no allocation, no
// recursion, no dynamic dispatch). The caller passes `sqrt` and `sin_cos`.
//
// Each region is flat space, ds² = -dt² + dX², with disjoint closed balls ("mouths")
// removed. Mouths are paired, and each pair is joined by a collar
//
//   ds² = -dt² + ds² + R(s)² dΩ²,   -L ≤ s ≤ L,   x = s/L,
//   R(s) = a + L (3x²/4 - x⁴/8),    R(±L) = a + 5L/8 = r_join,  R'(±L) = ±1,  R''(±L) = 0,
//
// whose ends are glued to the spheres of radius r_join: end 0 (s = -L) to the pair's first
// mouth, end 1 (s = +L) to its second. Outside a ball, R = r_join + ρ in normal distance ρ,
// so the metric matches to second order (C², not C³). L = 0 is a thin shell of exotic
// matter: the spheres are glued directly, and a crossing takes no time. Neither model
// claims a matter source, construction or stability.
//
// Collar points carry a unit vector n on the collar's sphere, in the coordinates of end 0's
// exterior; end 1's exterior normals map to them by T = Oᵀ, with O orthogonal and
// det O = -1. Collar vectors are 3-vectors v whose part along n is -ds/dλ, so n points
// towards end 0: entering at end 0 is the identity, entering at end 1 is
// v = T (d - 2 (d·n) n). Both are orientation-preserving, so a camera frame stays
// right-handed. With L = 0, crossing from the first mouth to the second gives
// d_B = O (d - 2 (d·n_A) n_A), the thin-shell rule.
//
// A collar may also rotate: with spin J = j a², unit axis z (collar coordinates) and N = 1,
//
//   ds² = -dt² + ds² + R² [dθ² + sin²θ (dφ - ω dt)²],   ω(s) = 2 J W / R³,  W = (1 - x²)³,
//
// and ω = 0 in the exteriors. W, W' and W'' vanish at x = ±1, so the shift matches the flat
// exteriors to second order; |j| < 1/2 and R ≥ a give |ω| R < 1, so there is no ergoregion.
//
// Rays are normalised to p_t = P = 1, so a ray in an exterior has unit spatial speed and
// its affine parameter is the distance travelled. Inside a collar, with A the angular
// momentum on the unit sphere, K = |A|², Lz = A·z and u = 1 + ω Lz, the equations of the
// rotating wormhole (`rotating/shared.rs`) apply with Q = R²: n turns about the fixed A₀ by
// χ, then n and A together turn about z by ψ, and
//
//   s' = p,  p' = K R'/R³ + u ω' Lz,  χ' = √K/R²,  ψ' = -ω u,  τ' = -ω Lz,  t = τ - λ.
//
// At j = 0 this is the plane motion with impact b = √K: b < a transmits, a < b ≤ r_join
// turns back, b = a is the unstable circular orbit at the throat. In general a ray turns
// where V(s) = √K/R - ω Lz reaches 1, and V is even in s. See verification/network.md.
//
// Optional collar glow (`Glow`): static test dust n(s) = GLOW_DENSITY (1 - x²)³ in every
// smooth collar, at rest for the Eulerian observers (∂t + ω ∂φ), which are geodesic with
// N = 1. It is stationary and vanishes at the joins, so nothing flows through a join. Its
// emissivity flashes as (1 + cos 2πt/GLOW_PERIOD)/2 at the emission time t = τ - λ of the
// sample, and an optically thin flat spectrum gives dI/dλ = j/ν_em with ν_em = u > 0.
// The glow is linearly polarized along ∂s projected on the screen, of degree
// GLOW_POLARIZATION times the squared sine of the angle between the ray and ∂s, K/(R u)².
// The camera's screen vector e1 is carried back along the ray: through a mouth by the same
// linear map as the direction, and through a static collar exactly, as reflection in the
// ray's orbital plane keeps its components along the plane's normal b and along b × v
// (`verification/network.md`). Frame dragging breaks that symmetry, so a ray that crosses
// a rotating collar with the glow on reports `polarized = false`.
//
// Markers are opaque test spheres in the flat regions, placed by the host around the mouths
// so the far side of a mouth shows parallax. They are a rendering aid with no stress-energy
// and no effect on the geometry: a ray that meets one before any mouth stops with `HIT`.
// Validation keeps them clear of every ball, and a ray starting inside one ignores it.

use super::super::rotating::shared::{cross, dot};

pub const MAX_REGIONS: usize = 8;
pub const MAX_MOUTHS: usize = 16;
/// Mouths entered per ray before giving up with `UNRESOLVED_CROSSINGS`.
pub const MAX_CROSSINGS: u32 = 32;
/// Collar RK4 steps per ray before giving up with `UNRESOLVED_BUDGET`.
pub const MAX_STEPS: u32 = 65_536;
/// Marker spheres per network.
pub const MAX_MARKERS: usize = 32;
/// Layout version of `Network`, the first header word.
pub const ABI_VERSION: u32 = 4;
/// No mouth: the ray reaches its region's sky.
pub const NONE: u32 = u32::MAX;
/// Region codes from `COLLAR` up place a point inside the collar of pair `code - COLLAR`.
pub const COLLAR: u32 = MAX_REGIONS as u32;

// Ray statuses. They are this model's own codes, not the spherical ones.
pub const INVALID: u32 = 0;
/// The ray leaves its region with no mouth ahead: it reaches that region's sky.
pub const ESCAPED: u32 = 1;
/// Binary32 cannot decide the event: a near-tangent entry, or two mouths at once.
pub const UNRESOLVED_EVENT: u32 = 2;
/// `MAX_CROSSINGS` crossings without escaping. This is a budget, not a trapping claim.
pub const UNRESOLVED_CROSSINGS: u32 = 3;
/// |b - a| ≤ `CRITICAL_BAND` a in a collar: too close to the throat's circular orbit.
pub const UNRESOLVED_CRITICAL: u32 = 4;
/// `MAX_STEPS` collar steps without escaping.
pub const UNRESOLVED_BUDGET: u32 = 5;
/// The collar integration lost the null condition, or left by the end the exact outcome
/// rules out.
pub const UNRESOLVED_NUMERICAL: u32 = 6;
/// The ray travelled the requested distance (camera moves only).
pub const REACHED: u32 = 7;
/// A ray inside a rotating collar with V > 1 on both sides: it never leaves.
pub const TRAPPED: u32 = 8;
/// The ray meets a marker sphere, `Trace::marker`, at `Trace::position`.
pub const HIT: u32 = 9;

/// Relative rounding allowance of the event tests, a few binary32 ulps.
const ROUNDING: f32 = 8.0 * f32::EPSILON;
/// Largest |coordinate| a ray may start from; validated scenes stay far inside it.
pub const COORDINATE_LIMIT: f32 = 1.0e4;
/// Relative band around b = a left unresolved.
pub const CRITICAL_BAND: f32 = 2e-5;
/// Largest |p² + K/R² - u²| / [(p² + K/R² + u²)/2] accepted along a collar leg.
pub const NULL_TOLERANCE: f32 = 1e-4;

/// Interval refinements of `Mouth::barrier` before a ray is left `UNRESOLVED_CRITICAL`.
pub const MAX_REFINEMENTS: u32 = 2048;
/// Halvings of `Mouth::barrier`'s interval; also its stack depth.
const MAX_DEPTH: usize = 24;

/// One mouth, uploaded as raw bytes (112 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mouth {
    /// Centre (x, y, z) and radius r_join.
    pub sphere: [f32; 4],
    /// Rows of T, which maps this mouth's exterior vectors to collar coordinates: the
    /// identity at end 0, Oᵀ at end 1. The fourth column is zero.
    pub map: [[f32; 4]; 3],
    /// [region, partner, end (0 or 1), 0].
    pub ids: [u32; 4],
    /// The pair's collar: [a, L, step, J]. L = 0 is a thin shell with a = r_join; J = j a²
    /// is the spin (zero for a thin shell).
    pub collar: [f32; 4],
    /// The pair's unit spin axis z in collar coordinates, and 0.
    pub axis: [f32; 4],
}

/// An opaque test sphere in a flat region (32 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Marker {
    /// Centre (x, y, z) and radius.
    pub sphere: [f32; 4],
    /// Linear RGB albedo.
    pub color: [f32; 3],
    pub region: u32,
}

/// A host-validated network (2832 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Network {
    /// [ABI_VERSION, regions, mouths, markers].
    pub header: [u32; 4],
    pub mouths: [Mouth; MAX_MOUTHS],
    pub markers: [Marker; MAX_MARKERS],
}

/// The first mouth a ray enters, at distance `s`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    /// `NONE` when nothing is entered.
    pub mouth: u32,
    pub s: f32,
    /// `ESCAPED` for a decided event (or none), else `UNRESOLVED_EVENT` or `INVALID`.
    pub status: u32,
}

/// Peak density of the collar glow, its flash period and its degree of polarization.
pub const GLOW_DENSITY: f32 = 0.5;
pub const GLOW_PERIOD: f32 = 8.0;
pub const GLOW_POLARIZATION: f32 = 0.6;

/// The collar glow seen by a ray: the camera's coordinate time, NaN for vacuum, and its first
/// screen vector e1 (unit, orthogonal to the ray) in the starting chart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glow {
    pub time: f32,
    pub basis: [f32; 3],
}

impl Glow {
    pub const OFF: Self = Self {
        time: f32::NAN,
        basis: [0.0; 3],
    };
}

/// The constants of a collar ray with P = 1: K = |A|², √K and Lz = A·z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollarRay {
    pub k: f32,
    pub root_k: f32,
    pub lz: f32,
}

/// The end of one collar leg.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leg {
    /// `ESCAPED` when the ray left through an end (then |s| ≥ L), `REACHED`, or an
    /// unresolved status.
    pub status: u32,
    pub s: f32,
    pub p: f32,
    /// The turn of n about A₀.
    pub chi: f32,
    /// The turn of n and A about z.
    pub psi: f32,
    /// τ = t + λ.
    pub tau: f32,
    pub affine: f32,
    pub steps: u32,
    pub null_error: f32,
    /// Glow intensity gathered on the leg, and its polarized part before the angle.
    pub glow: f32,
    pub polarized: f32,
}

/// Whether V exceeds 1 on a range: no, yes (at a point, beyond the critical band), or
/// undecided within the band or the refinement budget.
pub const OPEN: u32 = 0;
pub const BLOCKED: u32 = 1;
pub const CRITICAL: u32 = 2;

/// The end of `Network::trace`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trace {
    /// The exterior region, or `COLLAR + pair` for a `REACHED` point inside a collar.
    pub region: u32,
    /// The exterior position, or the collar's unit n.
    pub position: [f32; 3],
    /// The sky direction for `ESCAPED`; inside a collar the collar vector v.
    pub direction: [f32; 3],
    /// The collar coordinate inside a collar, else 0.
    pub s: f32,
    /// Distance travelled: the affine parameter for P = 1.
    pub distance: f32,
    /// t - t_camera: -distance, plus the frame-dragging lag τ of rotating collars.
    pub time: f32,
    /// Mouths entered.
    pub crossings: u32,
    /// Collar RK4 steps.
    pub steps: u32,
    pub null_error: f32,
    pub status: u32,
    /// Glow Stokes (I, Q, U) on the camera's screen (e1, d × e1); zero without glow.
    pub stokes: [f32; 3],
    /// e1 carried to the end of the ray, in the end's chart.
    pub basis: [f32; 3],
    /// Whether Q and U are known: false once a glowing ray crosses a rotating collar.
    pub polarized: bool,
    /// The marker met, for `HIT`, else `NONE`.
    pub marker: u32,
}

impl Mouth {
    #[inline(always)]
    pub fn center(&self) -> [f32; 3] {
        [self.sphere[0], self.sphere[1], self.sphere[2]]
    }

    /// T v: exterior to collar coordinates.
    #[inline(always)]
    pub fn apply(&self, v: [f32; 3]) -> [f32; 3] {
        [
            self.map[0][0] * v[0] + self.map[0][1] * v[1] + self.map[0][2] * v[2],
            self.map[1][0] * v[0] + self.map[1][1] * v[1] + self.map[1][2] * v[2],
            self.map[2][0] * v[0] + self.map[2][1] * v[1] + self.map[2][2] * v[2],
        ]
    }

    /// Tᵀ v: collar to exterior coordinates.
    #[inline(always)]
    pub fn apply_transpose(&self, v: [f32; 3]) -> [f32; 3] {
        [
            self.map[0][0] * v[0] + self.map[1][0] * v[1] + self.map[2][0] * v[2],
            self.map[0][1] * v[0] + self.map[1][1] * v[1] + self.map[2][1] * v[2],
            self.map[0][2] * v[0] + self.map[1][2] * v[1] + self.map[2][2] * v[2],
        ]
    }

    /// -1 at end 0 (s = -L), +1 at end 1.
    #[inline(always)]
    pub fn side(&self) -> f32 {
        if self.ids[2] == 0 { -1.0 } else { 1.0 }
    }

    /// (R, R') of the collar at s, continued past ±L by the flat exterior r_join + |s| - L.
    #[inline(always)]
    pub fn radius(&self, s: f32) -> (f32, f32) {
        let (a, l) = (self.collar[0], self.collar[1]);
        let sign = if s < 0.0 { -1.0 } else { 1.0 };
        if s.abs() >= l {
            return (self.sphere[3] + s.abs() - l, sign);
        }
        let x = s / l;
        let x2 = x * x;
        (a + l * x2 * (0.75 - 0.125 * x2), 0.5 * x * (3.0 - x2))
    }

    /// (ω, ω') of the collar at s; zero outside it and for J = 0.
    #[inline(always)]
    pub fn omega(&self, s: f32) -> (f32, f32) {
        let (l, spin) = (self.collar[1], self.collar[3]);
        if spin == 0.0 || s.abs() >= l {
            return (0.0, 0.0);
        }
        let (r, dr) = self.radius(s);
        let x = s / l;
        let g = 1.0 - x * x;
        let w = g * g * g;
        // W' = -6 x (1 - x²)² / L, never divided by W.
        let dw = -6.0 * x * g * g / l;
        let r3 = r * r * r;
        (
            2.0 * spin * w / r3,
            2.0 * spin * (dw - 3.0 * w * dr / r) / r3,
        )
    }

    /// Hamilton's equations: d/dλ of [s, p, χ, ψ, τ].
    #[inline(always)]
    pub fn rhs(&self, y: [f32; 5], ray: CollarRay) -> [f32; 5] {
        let (r, dr) = self.radius(y[0]);
        let (omega, d_omega) = self.omega(y[0]);
        let inverse = 1.0 / (r * r);
        let u = 1.0 + omega * ray.lz;
        [
            y[1],
            ray.k * dr * inverse / r + u * d_omega * ray.lz,
            ray.root_k * inverse,
            -omega * u,
            -omega * ray.lz,
        ]
    }

    #[inline(always)]
    pub fn rk4(&self, y: [f32; 5], ray: CollarRay, h: f32) -> [f32; 5] {
        let k1 = self.rhs(y, ray);
        let mut next = y;
        for i in 0..5 {
            next[i] = y[i] + 0.5 * h * k1[i];
        }
        let k2 = self.rhs(next, ray);
        for i in 0..5 {
            next[i] = y[i] + 0.5 * h * k2[i];
        }
        let k3 = self.rhs(next, ray);
        for i in 0..5 {
            next[i] = y[i] + h * k3[i];
        }
        let k4 = self.rhs(next, ray);
        for i in 0..5 {
            next[i] = y[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        }
        next
    }

    /// |p² + K/R² - u²| scaled by half the sum of its terms.
    #[inline(always)]
    pub fn null_residual(&self, s: f32, p: f32, ray: CollarRay) -> f32 {
        let (r, _) = self.radius(s);
        let (omega, _) = self.omega(s);
        let u = 1.0 + omega * ray.lz;
        let (radial, angular, energy) = (p * p, ray.k / (r * r), u * u);
        (radial + angular - energy).abs() / (0.5 * (radial + angular + energy))
    }

    /// V(s) = √K/R - ω Lz: the ray reaches s only if V(s) ≤ 1.
    #[inline(always)]
    pub fn potential(&self, s: f32, ray: CollarRay) -> f32 {
        let (r, _) = self.radius(s);
        let (omega, _) = self.omega(s);
        ray.root_k / r - omega * ray.lz
    }

    /// Whether V exceeds 1 somewhere on |s| ∈ [from, L]. On s ≥ 0, R increases and W
    /// decreases, so with c = 2 J Lz ≤ 0 V decreases and its maximum is V(from); a range
    /// starting at the ray's own |s| (`at_ray`) then has V ≤ 1, as the ray is there. With
    /// c > 0, V = √K/R - c W/R³ ≤ √K/R(lo) - c W(hi)/R(hi)³ on [lo, hi]: the range is halved
    /// depth first until every piece is below 1 - band, or a point is above 1 + band.
    #[inline(always)]
    pub fn barrier(&self, from: f32, at_ray: bool, ray: CollarRay) -> u32 {
        let (l, spin) = (self.collar[1], self.collar[3]);
        let c = 2.0 * spin * ray.lz;
        let (low, high) = (1.0 - CRITICAL_BAND, 1.0 + CRITICAL_BAND);
        if c <= 0.0 {
            if at_ray {
                return OPEN;
            }
            let v = self.potential(from, ray);
            return if v > high {
                BLOCKED
            } else if v >= low {
                CRITICAL
            } else {
                OPEN
            };
        }
        let bound = |lo: f32, hi: f32| {
            let (r_lo, _) = self.radius(lo);
            let (r_hi, _) = self.radius(hi);
            let g = 1.0 - (hi / l) * (hi / l);
            ray.root_k / r_lo - c * g * g * g / (r_hi * r_hi * r_hi)
        };
        let mut stack = [[0.0_f32; 2]; MAX_DEPTH + 1];
        let mut depth = [0_u32; MAX_DEPTH + 1];
        stack[0] = [from, l];
        let mut top = 1;
        let mut critical = false;
        let mut refinements = 0;
        while top > 0 {
            top -= 1;
            let [lo, hi] = stack[top];
            let level = depth[top];
            let mid = 0.5 * (lo + hi);
            if self.potential(lo, ray) > high
                || self.potential(mid, ray) > high
                || self.potential(hi, ray) > high
            {
                return BLOCKED;
            }
            if bound(lo, hi) < low {
                continue;
            }
            refinements += 1;
            if level as usize >= MAX_DEPTH
                || refinements > MAX_REFINEMENTS
                || !(mid > lo && mid < hi)
            {
                critical = true;
                continue;
            }
            stack[top] = [mid, hi];
            depth[top] = level + 1;
            stack[top + 1] = [lo, mid];
            depth[top + 1] = level + 1;
            top += 2;
        }
        if critical { CRITICAL } else { OPEN }
    }

    /// The exact end of a collar ray at s with radial momentum p: (`ESCAPED`, ±1) for
    /// the end at ±L, or (`TRAPPED` or `UNRESOLVED_CRITICAL`, 0). A range of |s| ahead of
    /// the ray runs from |s| outwards, or over the whole collar if it passes the throat.
    #[inline(always)]
    pub fn outcome(&self, s: f32, p: f32, ray: CollarRay) -> (u32, f32) {
        if p == 0.0 {
            return (UNRESOLVED_CRITICAL, 0.0);
        }
        let ahead = if p > 0.0 { 1.0 } else { -1.0 };
        let check = |toward: f32| {
            if s * toward >= 0.0 {
                self.barrier(s.abs(), true, ray)
            } else {
                self.barrier(0.0, false, ray)
            }
        };
        match check(ahead) {
            OPEN => return (ESCAPED, ahead),
            CRITICAL => return (UNRESOLVED_CRITICAL, 0.0),
            _ => {}
        }
        // Entering at an end the ray came from outside, where V ≤ 1.
        if s.abs() >= self.collar[1] {
            return (ESCAPED, -ahead);
        }
        match check(-ahead) {
            OPEN => (ESCAPED, -ahead),
            BLOCKED => (TRAPPED, 0.0),
            _ => (UNRESOLVED_CRITICAL, 0.0),
        }
    }

    /// Glow density n(s) = GLOW_DENSITY (1 - (s/L)²)³, zero outside the collar.
    #[inline(always)]
    pub fn glow_density(&self, s: f32) -> f32 {
        let x = s / self.collar[1];
        // max maps NaN (a thin shell's 0/0) and everything past the joins to 0.
        let g = (1.0 - x * x).max(0.0);
        GLOW_DENSITY * g * g * g
    }

    /// Follow a ray inside this mouth's collar from (s, p) until it leaves through the end
    /// at `end` · L (from `outcome`), has gone `max_affine`, or has used `max_steps` steps.
    /// Leaving through the other end is `UNRESOLVED_NUMERICAL`. With `time` (the coordinate
    /// time at the start) finite, it gathers the glow at each step's midpoint.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn leg(
        &self,
        s: f32,
        p: f32,
        ray: CollarRay,
        end: f32,
        max_affine: f32,
        max_steps: u32,
        time: f32,
        sin_cos: impl Fn(f32) -> (f32, f32),
    ) -> Leg {
        // Two loops, so the vacuum one carries no glow branch (3% on static collars).
        if time.is_finite() {
            self.leg_with::<true>(s, p, ray, end, max_affine, max_steps, time, sin_cos)
        } else {
            self.leg_with::<false>(s, p, ray, end, max_affine, max_steps, time, sin_cos)
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn leg_with<const GLOW: bool>(
        &self,
        s: f32,
        p: f32,
        ray: CollarRay,
        end: f32,
        max_affine: f32,
        max_steps: u32,
        time: f32,
        sin_cos: impl Fn(f32) -> (f32, f32),
    ) -> Leg {
        let mut out = Leg {
            status: INVALID,
            s,
            p,
            chi: 0.0,
            psi: 0.0,
            tau: 0.0,
            affine: 0.0,
            steps: 0,
            null_error: 0.0,
            glow: 0.0,
            polarized: 0.0,
        };
        let (a, l, spin) = (self.collar[0], self.collar[1], self.collar[3]);
        // The rates scale with u = 1 + ω Lz ≤ 1 + (2|J|/a³) |Lz|, as W ≤ 1 and R ≥ a.
        let step = self.collar[2] / (1.0 + 2.0 * spin.abs() / (a * a * a) * ray.lz.abs());
        let mut y = [s, p, 0.0, 0.0, 0.0];
        loop {
            let residual = self.null_residual(y[0], y[1], ray);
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
            if y[0].abs() >= l && y[0] * y[1] > 0.0 {
                out.status = if y[0] * end > 0.0 {
                    ESCAPED
                } else {
                    UNRESOLVED_NUMERICAL
                };
                return out;
            }
            if out.affine >= max_affine {
                out.status = REACHED;
                return out;
            }
            if out.steps >= max_steps {
                out.status = UNRESOLVED_BUDGET;
                return out;
            }
            let h = step.min(max_affine - out.affine);
            if GLOW {
                let middle = self.rk4(y, ray, 0.5 * h);
                let (r, _) = self.radius(middle[0]);
                let (omega, _) = self.omega(middle[0]);
                let u = 1.0 + omega * ray.lz;
                // Emitted at t = τ - λ; the Eulerian emitter measures ν = u.
                let emitted = time + middle[4] - (out.affine + 0.5 * h);
                let (_, cos) = sin_cos(core::f32::consts::TAU * emitted / GLOW_PERIOD);
                let light = h * self.glow_density(middle[0]) * 0.5 * (1.0 + cos) / u;
                out.glow += light;
                out.polarized += light * ray.k / (r * r * u * u);
                if !(u > 0.0 && out.glow.is_finite()) {
                    out.status = UNRESOLVED_NUMERICAL;
                    return out;
                }
            }
            y = self.rk4(y, ray, h);
            out.affine += h;
            out.steps += 1;
            out.s = y[0];
            out.p = y[1];
            out.chi = y[2];
            out.psi = y[3];
            out.tau = y[4];
        }
    }

    /// Entering distance of the line X + s d (|d| = 1) into this sphere, as
    /// (status, s): `ESCAPED` with s = +inf for no entry, `UNRESOLVED_EVENT` for a
    /// near-tangent line, `INVALID` when X is inside the ball.
    #[inline(always)]
    pub fn entry(&self, x: [f32; 3], d: [f32; 3], sqrt: impl Fn(f32) -> f32) -> (u32, f32) {
        sphere_entry(self.sphere, x, d, sqrt)
    }
}

/// `Mouth::entry` for the sphere (centre, radius).
#[inline(always)]
pub fn sphere_entry(
    sphere: [f32; 4],
    x: [f32; 3],
    d: [f32; 3],
    sqrt: impl Fn(f32) -> f32,
) -> (u32, f32) {
    let a = sphere[3];
    let m = [x[0] - sphere[0], x[1] - sphere[1], x[2] - sphere[2]];
    let b = dot(m, d);
    let mm = dot(m, m);
    let c = mm - a * a;
    let scale = sqrt(mm) + a;
    if c < -ROUNDING * scale * scale {
        return (INVALID, 0.0);
    }
    // Moving away or along the surface: both roots are behind (or at) X.
    if b >= 0.0 {
        return (ESCAPED, f32::INFINITY);
    }
    // Distance from the centre to the line, without the cancellation of B² - C.
    let perp = [m[0] - b * d[0], m[1] - b * d[1], m[2] - b * d[2]];
    let h = sqrt(dot(perp, perp));
    let gap = a - h;
    if gap <= -ROUNDING * scale {
        return (ESCAPED, f32::INFINITY);
    }
    if gap <= ROUNDING * scale {
        return (UNRESOLVED_EVENT, 0.0);
    }
    // The near root -B - √(B² - C) = C / (-B + √(B² - C)), with B² - C = (a - h)(a + h).
    let root = sqrt(gap * (a + h));
    (ESCAPED, (c / (root - b)).max(0.0))
}

/// v - 2 (v·n) n.
#[inline(always)]
fn reflect(v: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let vn = 2.0 * dot(v, n);
    [v[0] - vn * n[0], v[1] - vn * n[1], v[2] - vn * n[2]]
}

impl Network {
    #[inline(always)]
    pub fn regions(&self) -> u32 {
        self.header[1]
    }

    #[inline(always)]
    pub fn mouth_count(&self) -> u32 {
        self.header[2]
    }

    /// The first mouth of `region` that the ray X + s d enters, ignoring `skip` (the
    /// mouth the ray has just left, whose exit root is at s = 0).
    #[inline(always)]
    pub fn first_event(
        &self,
        region: u32,
        x: [f32; 3],
        d: [f32; 3],
        skip: u32,
        sqrt: impl Fn(f32) -> f32 + Copy,
    ) -> Event {
        let mut best = Event {
            mouth: NONE,
            s: f32::INFINITY,
            status: ESCAPED,
        };
        let mut tie = false;
        for i in 0..MAX_MOUTHS {
            let mouth = &self.mouths[i];
            if i as u32 >= self.mouth_count() || mouth.ids[0] != region || i as u32 == skip {
                continue;
            }
            let (status, s) = mouth.entry(x, d, sqrt);
            if status != ESCAPED {
                return Event {
                    mouth: i as u32,
                    s,
                    status,
                };
            }
            if s == f32::INFINITY {
                continue;
            }
            // Validated mouths are separated, so distinct entries differ by much more.
            let close = (s - best.s).abs() <= ROUNDING * (s + mouth.sphere[3]);
            if s < best.s {
                tie = close;
                best = Event {
                    mouth: i as u32,
                    s,
                    status: ESCAPED,
                };
            } else if close {
                tie = true;
            }
        }
        if tie {
            best.status = UNRESOLVED_EVENT;
        }
        best
    }

    #[inline(always)]
    pub fn marker_count(&self) -> u32 {
        self.header[3]
    }

    /// The nearest marker of `region` that the ray X + s d enters, and s (infinite for
    /// none). A start inside a marker, or a near-tangent line, does not count as a hit.
    #[inline(always)]
    pub fn first_marker(
        &self,
        region: u32,
        x: [f32; 3],
        d: [f32; 3],
        sqrt: impl Fn(f32) -> f32 + Copy,
    ) -> (u32, f32) {
        let mut best = (NONE, f32::INFINITY);
        #[allow(clippy::needless_range_loop)] // plain indexing for the CUDA build
        for i in 0..(self.marker_count() as usize).min(MAX_MARKERS) {
            let m = &self.markers[i];
            if m.region != region {
                continue;
            }
            let (status, s) = sphere_entry(m.sphere, x, d, sqrt);
            if status == ESCAPED && s < best.1 {
                best = (i as u32, s);
            }
        }
        best
    }

    /// Shaded colour of `marker` at the point x on it: a lit checkerboard of its albedo,
    /// fixed to the sphere, so its turning and the parallax behind a mouth show.
    #[inline(always)]
    pub fn marker_color(&self, marker: u32, x: [f32; 3], sqrt: impl Fn(f32) -> f32) -> [f32; 3] {
        let m = &self.markers[(marker as usize).min(MAX_MARKERS - 1)];
        let n = normalized(
            [x[0] - m.sphere[0], x[1] - m.sphere[1], x[2] - m.sphere[2]],
            sqrt,
        );
        let light = 0.36 * n[0] + 0.8 * n[1] + 0.48 * n[2];
        // n ≥ -1, so 2.5 n + 3 > 0 and truncation is floor.
        let cells =
            (2.5 * n[0] + 3.0) as i32 + (2.5 * n[1] + 3.0) as i32 + (2.5 * n[2] + 3.0) as i32;
        let shade = (0.3 + 0.7 * light.max(0.0)) * if cells % 2 == 0 { 1.0 } else { 0.45 };
        [m.color[0] * shade, m.color[1] * shade, m.color[2] * shade]
    }

    /// Enter `mouth` at the point x on its sphere along d: the collar's n and v.
    #[inline(always)]
    pub fn enter(
        &self,
        mouth: u32,
        x: [f32; 3],
        d: [f32; 3],
        sqrt: impl Fn(f32) -> f32,
    ) -> ([f32; 3], [f32; 3]) {
        let m = &self.mouths[mouth as usize];
        let c = m.center();
        let n = normalized([x[0] - c[0], x[1] - c[1], x[2] - c[2]], sqrt);
        let v = if m.ids[2] == 0 { d } else { reflect(d, n) };
        (m.apply(n), m.apply(v))
    }

    /// Carry the exterior vector e into `mouth` at the point x on its sphere, as `enter`
    /// carries the direction.
    #[inline(always)]
    pub fn carry_in(
        &self,
        mouth: u32,
        x: [f32; 3],
        e: [f32; 3],
        sqrt: impl Fn(f32) -> f32,
    ) -> [f32; 3] {
        let m = &self.mouths[mouth as usize];
        let c = m.center();
        let n = normalized([x[0] - c[0], x[1] - c[1], x[2] - c[2]], sqrt);
        m.apply(if m.ids[2] == 0 { e } else { reflect(e, n) })
    }

    /// Carry the collar vector e out through `mouth` from the collar point n, as `leave`
    /// carries the direction.
    #[inline(always)]
    pub fn carry_out(
        &self,
        mouth: u32,
        n: [f32; 3],
        e: [f32; 3],
        sqrt: impl Fn(f32) -> f32,
    ) -> [f32; 3] {
        let m = &self.mouths[mouth as usize];
        normalized(
            m.apply_transpose(if m.ids[2] == 0 { e } else { reflect(e, n) }),
            sqrt,
        )
    }

    /// Leave through `mouth` from the collar point n with collar vector v at radius
    /// r ≥ r_join (past the join by r - r_join, in the flat continuation): the point where
    /// the straight exterior ray crosses the sphere, the exterior direction, and the
    /// distance from that point on to radius r.
    #[inline(always)]
    pub fn leave(
        &self,
        mouth: u32,
        n: [f32; 3],
        v: [f32; 3],
        r: f32,
        sqrt: impl Fn(f32) -> f32 + Copy,
    ) -> ([f32; 3], [f32; 3], f32) {
        let m = &self.mouths[mouth as usize];
        let n_out = m.apply_transpose(n);
        let v = if m.ids[2] == 0 { v } else { reflect(v, n) };
        let d = normalized(m.apply_transpose(v), sqrt);
        // Back along the line from c + r n_out to the sphere: the small root of
        // |r n_out - t d|² = r_join², with r n_out·d ≥ 0 and r ≥ r_join.
        let a = m.sphere[3];
        let along = r * dot(n_out, d);
        let excess = (r - a) * (r + a);
        let back = if excess > 0.0 {
            excess / (along + sqrt((along * along - excess).max(0.0)))
        } else {
            0.0
        };
        let c = m.center();
        let x = [
            c[0] + r * n_out[0] - back * d[0],
            c[1] + r * n_out[1] - back * d[1],
            c[2] + r * n_out[2] - back * d[2],
        ];
        (x, d, back)
    }

    /// Follow a past-directed ray until it reaches a sky or has gone `max_distance`
    /// (infinite to render). It starts in exterior `region` at x along d, or, for
    /// `region = COLLAR + pair`, inside that pair's collar at coordinate `s`, with unit n = x
    /// and collar vector d. `glow` adds the collar glow (`Glow::OFF` for vacuum).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn trace(
        &self,
        region: u32,
        x: [f32; 3],
        d: [f32; 3],
        s: f32,
        max_crossings: u32,
        max_distance: f32,
        glow: Glow,
        sqrt: impl Fn(f32) -> f32 + Copy,
        sin_cos: impl Fn(f32) -> (f32, f32) + Copy,
    ) -> Trace {
        let mut out = Trace {
            region,
            position: x,
            direction: d,
            s: 0.0,
            distance: 0.0,
            time: 0.0,
            crossings: 0,
            steps: 0,
            null_error: 0.0,
            status: INVALID,
            stokes: [0.0; 3],
            basis: glow.basis,
            polarized: true,
            marker: NONE,
        };
        let glowing = glow.time.is_finite();
        let length = sqrt(dot(d, d));
        let start_ok = if region >= COLLAR {
            let pair = region - COLLAR;
            let l = self.mouths[(2 * pair.min(MAX_MOUTHS as u32 / 2 - 1)) as usize].collar[1];
            pair < self.mouth_count() / 2
                && l > 0.0
                && s.abs() <= l
                && (dot(x, x) - 1.0).abs() <= 1e-3
        } else {
            region < self.regions()
                && x[0].abs() <= COORDINATE_LIMIT
                && x[1].abs() <= COORDINATE_LIMIT
                && x[2].abs() <= COORDINATE_LIMIT
        };
        if self.header[0] != ABI_VERSION
            || !start_ok
            || !(length > 0.0 && length.is_finite())
            || max_distance.is_nan()
            || max_distance < 0.0
        {
            return out;
        }
        out.direction = [d[0] / length, d[1] / length, d[2] / length];
        if region >= COLLAR {
            out.position = normalized(x, sqrt);
            out.s = s;
        }
        let mut skip = NONE;
        loop {
            if out.region >= COLLAR {
                let pair = out.region - COLLAR;
                let m = &self.mouths[(2 * pair) as usize];
                let z = [m.axis[0], m.axis[1], m.axis[2]];
                let (n, v) = (out.position, out.direction);
                let radial = dot(v, n);
                let t = [
                    v[0] - radial * n[0],
                    v[1] - radial * n[1],
                    v[2] - radial * n[2],
                ];
                let along = sqrt(dot(t, t));
                let e = if along > 0.0 {
                    [t[0] / along, t[1] / along, t[2] / along]
                } else {
                    [0.0; 3]
                };
                let (r, _) = m.radius(out.s);
                let (omega, _) = m.omega(out.s);
                // A = R n × v_tan for the unit v. Its Eulerian energy ε gives
                // P = ε (1 - ω Lz), so ε = 1/(1 - ω Lz) makes P = 1 (ε = 1 at a join).
                let lz = r * along * dot(cross(n, e), z);
                let energy = 1.0 / (1.0 - omega * lz);
                let root_k = energy * r * along;
                let ray = CollarRay {
                    k: root_k * root_k,
                    root_k,
                    lz: energy * lz,
                };
                let p = -radial * energy;
                let (decided, end) = m.outcome(out.s, p, ray);
                if decided != ESCAPED {
                    out.status = decided;
                    return out;
                }
                let leg = m.leg(
                    out.s,
                    p,
                    ray,
                    end,
                    max_distance - out.distance,
                    MAX_STEPS - out.steps,
                    glow.time + out.time,
                    sin_cos,
                );
                out.steps += leg.steps;
                out.distance += leg.affine;
                out.time += leg.tau - leg.affine;
                out.null_error = out.null_error.max(leg.null_error);
                // n turns towards e by χ, then n and v turn about z by ψ.
                let (sin, cos) = sin_cos(leg.chi);
                let (r, _) = m.radius(leg.s);
                let rate = root_k / r;
                let mut n = [0.0; 3];
                let mut v = [0.0; 3];
                for i in 0..3 {
                    n[i] = cos * out.position[i] + sin * e[i];
                    v[i] = -leg.p * n[i] + rate * (cos * e[i] - sin * out.position[i]);
                }
                let turn = sin_cos(leg.psi);
                let (n, v) = (spin_about(n, z, turn), spin_about(v, z, turn));
                if glowing {
                    out.stokes[0] += leg.glow;
                    if m.collar[3] != 0.0 {
                        out.polarized = false;
                    } else if along > 0.0 {
                        // Static collar: e1 keeps its parts along b = n × e and along b × v̂,
                        // and the glow's polarization lies along b × v̂ (∂s on the screen).
                        let b = cross(out.position, e);
                        let e1 = out.basis;
                        let before = normalized(out.direction, sqrt);
                        let m0 = cross(b, before);
                        let (c, s) = (dot(e1, m0), dot(cross(before, e1), m0));
                        out.stokes[1] += GLOW_POLARIZATION * leg.polarized * (c * c - s * s);
                        out.stokes[2] += GLOW_POLARIZATION * leg.polarized * 2.0 * c * s;
                        let m1 = cross(b, normalized(v, sqrt));
                        let along_b = dot(e1, b);
                        for i in 0..3 {
                            out.basis[i] = along_b * b[i] + c * m1[i];
                        }
                    }
                }
                if leg.status != ESCAPED {
                    out.position = n;
                    out.direction = v;
                    out.s = leg.s;
                    out.status = leg.status;
                    return out;
                }
                let end = 2 * pair + u32::from(leg.s > 0.0);
                if glowing {
                    out.basis = self.carry_out(end, n, out.basis, sqrt);
                }
                let (x, d, back) = self.leave(end, n, v, r, sqrt);
                out.distance -= back;
                out.time += back;
                out.region = self.mouths[end as usize].ids[0];
                out.position = x;
                out.direction = d;
                out.s = 0.0;
                skip = end;
                continue;
            }
            let event = self.first_event(out.region, out.position, out.direction, skip, sqrt);
            if event.status != ESCAPED {
                out.status = event.status;
                return out;
            }
            let left = max_distance - out.distance;
            let (marker, at) = self.first_marker(out.region, out.position, out.direction, sqrt);
            if at < event.s && at <= left {
                let (p, d) = (out.position, out.direction);
                out.position = [p[0] + at * d[0], p[1] + at * d[1], p[2] + at * d[2]];
                out.distance += at;
                out.time -= at;
                out.marker = marker;
                out.status = HIT;
                return out;
            }
            if event.mouth == NONE || event.s > left {
                if left < f32::INFINITY {
                    let (p, d) = (out.position, out.direction);
                    out.position = [p[0] + left * d[0], p[1] + left * d[1], p[2] + left * d[2]];
                    out.distance = max_distance;
                    out.time -= left;
                    out.status = REACHED;
                } else {
                    out.status = ESCAPED;
                }
                return out;
            }
            if out.crossings >= max_crossings {
                out.status = UNRESOLVED_CROSSINGS;
                return out;
            }
            let d = out.direction;
            let hit = [
                out.position[0] + event.s * d[0],
                out.position[1] + event.s * d[1],
                out.position[2] + event.s * d[2],
            ];
            out.distance += event.s;
            out.time -= event.s;
            out.crossings += 1;
            let (n, v) = self.enter(event.mouth, hit, d, sqrt);
            if glowing {
                out.basis = self.carry_in(event.mouth, hit, out.basis, sqrt);
            }
            let m = &self.mouths[event.mouth as usize];
            if m.collar[1] > 0.0 {
                out.region = COLLAR + event.mouth / 2;
                out.position = n;
                out.direction = v;
                out.s = m.side() * m.collar[1];
                continue;
            }
            // A thin shell: straight out of the partner, at no cost in time.
            let partner = m.ids[1];
            if glowing {
                out.basis = self.carry_out(partner, n, out.basis, sqrt);
            }
            let (x, d, _) = self.leave(partner, n, v, m.sphere[3], sqrt);
            out.position = x;
            out.direction = d;
            out.region = self.mouths[partner as usize].ids[0];
            skip = partner;
        }
    }
}

/// v turned about the unit axis z by the angle with (sin, cos) `turn` (Rodrigues).
#[inline(always)]
pub fn spin_about(v: [f32; 3], z: [f32; 3], turn: (f32, f32)) -> [f32; 3] {
    let (sin, cos) = turn;
    let along = dot(z, v) * (1.0 - cos);
    let c = cross(z, v);
    [
        v[0] * cos + c[0] * sin + z[0] * along,
        v[1] * cos + c[1] * sin + z[1] * along,
        v[2] * cos + c[2] * sin + z[2] * along,
    ]
}

#[inline(always)]
pub fn normalized(v: [f32; 3], sqrt: impl Fn(f32) -> f32) -> [f32; 3] {
    let inv = 1.0 / sqrt(dot(v, v));
    [v[0] * inv, v[1] * inv, v[2] * inv]
}
