//! Static spherical wormholes with one or more throats: host-side validation,
//! extrema, presets and the GPU descriptor. The ray equations themselves are in
//! `shared.rs`, which the CUDA kernels include verbatim. See
//! `verification/multi-throat.md` for the model, its limits and the checks. The
//! rotating variant in `rotating` reuses `Validated` and keeps this ABI unchanged; with
//! j = 0 the renderer dispatches the static kernel.

pub mod network;
pub mod reference;
pub mod rotating;
pub mod shared;

use std::fmt;

// SAFETY: `shared::Geometry` is `repr(C)` with only f32/u32 fields and no padding
// (240 bytes, checked in the tests), so every bit pattern is valid.
unsafe impl bytemuck::Zeroable for shared::Geometry {}
unsafe impl bytemuck::Pod for shared::Geometry {}

impl fmt::Debug for shared::Geometry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Geometry")
            .field("a2", &self.a2)
            .field("escape", &self.escape)
            .field("scale", &self.scale)
            .field("bumps", &&self.bumps[..self.bump_count as usize])
            .field("extrema", &&self.extrema[..self.extremum_count as usize])
            .finish_non_exhaustive()
    }
}

/// One rational bump C σ² / (σ² + (l - d)²) added to Q.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bump {
    /// C, length squared.
    pub expansion: f64,
    /// σ > 0.
    pub width: f64,
    /// d, the signed centre.
    pub center: f64,
}

/// Test-dust pulse n = amplitude / [Q (1 + ((l - v t - center)/width)²)²].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    pub amplitude: f64,
    pub width: f64,
    pub center: f64,
}

/// Q(l) = l² + a² + Σ C_j σ_j² / (σ_j² + (l - d_j)²), before validation.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub a: f64,
    pub bumps: Vec<Bump>,
    pub pulse: Pulse,
}

/// Supported parameter domain, in scene units; validation rejects anything outside.
pub const LENGTH_RANGE: (f64, f64) = (0.5, 32.0);
/// Range of the dimensionless expansion k = C/σ².
pub const EXPANSION_RANGE: (f64, f64) = (0.0, 16.0);
pub const MAX_CENTER: f64 = 32.0;
/// Adjacent extrema whose Q differ by less than this relative gap are rejected:
/// 50 times the critical band, so every cavity is far wider than the band.
pub const MIN_RELATIVE_GAP: f64 = 1e-3;

impl Profile {
    /// The required double-throat family: one bump at the origin with C = k σ².
    /// The dust pulse keeps the Ellis choice A = a², w = a, l0 = 2a.
    pub fn rational(a: f64, sigma: f64, k: f64) -> Self {
        Self {
            a,
            bumps: vec![Bump {
                expansion: k * sigma * sigma,
                width: sigma,
                center: 0.0,
            }],
            pulse: Pulse::ellis(a),
        }
    }

    pub fn q(&self, l: f64) -> f64 {
        self.bumps.iter().fold(l * l + self.a * self.a, |q, bump| {
            let x = l - bump.center;
            let s2 = bump.width * bump.width;
            q + bump.expansion * s2 / (s2 + x * x)
        })
    }

    /// Q'(l) / 2.
    pub fn half_dq(&self, l: f64) -> f64 {
        self.bumps.iter().fold(l, |slope, bump| {
            let x = l - bump.center;
            let s2 = bump.width * bump.width;
            let d = s2 + x * x;
            slope - bump.expansion * s2 * x / (d * d)
        })
    }

    /// Q''(l) / 2.
    pub fn half_second(&self, l: f64) -> f64 {
        self.bumps.iter().fold(1.0, |curvature, bump| {
            let x = l - bump.center;
            let s2 = bump.width * bump.width;
            let d = s2 + x * x;
            curvature - bump.expansion * s2 * (s2 - 3.0 * x * x) / (d * d * d)
        })
    }

    /// (Q(l) - Q(m)) / (l - m) without cancellation, for l != m or l == m (then Q').
    pub fn slope(&self, l: f64, m: f64) -> f64 {
        self.bumps.iter().fold(l + m, |slope, bump| {
            let s2 = bump.width * bump.width;
            let (x, y) = (l - bump.center, m - bump.center);
            slope - bump.expansion * s2 * (x + y) / ((s2 + x * x) * (s2 + y * y))
        })
    }

    /// |Q'/2 - l| <= this bound everywhere, so Q' has the sign of l beyond it.
    fn slope_bound(&self) -> f64 {
        let peak = 3.0 * 3.0_f64.sqrt() / 16.0;
        self.bumps
            .iter()
            .map(|bump| bump.expansion * peak / bump.width)
            .sum()
    }
}

impl Pulse {
    pub fn ellis(a: f64) -> Self {
        Self {
            amplitude: a * a,
            width: a,
            center: 2.0 * a,
        }
    }
}

/// A stationary surface Q'(l) = 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extremum {
    pub l: f64,
    pub q: f64,
    /// Q''(l); zero only for the quartic throat of the degenerate preset.
    pub second: f64,
    /// A local minimum of Q (a throat), else an anti-throat.
    pub throat: bool,
}

impl Extremum {
    /// Areal radius R = sqrt(Q), which is also the critical impact b of its light ring.
    pub fn radius(&self) -> f64 {
        self.q.sqrt()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GeometryError {
    OutOfDomain(&'static str),
    /// Extrema too close in l or in Q to classify rays reliably.
    NearDegenerate,
    /// The root isolation hit its budget without separating the extrema.
    Unresolved,
    TooManyExtrema(usize),
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfDomain(what) => write!(f, "{what} is outside the supported domain"),
            Self::NearDegenerate => write!(f, "near-degenerate extrema"),
            Self::Unresolved => write!(f, "extrema could not be isolated"),
            Self::TooManyExtrema(n) => write!(f, "{n} extrema exceed the supported 9"),
        }
    }
}

/// A validated geometry, with its extrema and the descriptor the GPU receives.
#[derive(Clone, Debug)]
pub struct Validated {
    pub profile: Profile,
    /// Sorted by l; throats and anti-throats alternate, starting and ending with a throat.
    pub extrema: Vec<Extremum>,
    /// The single throat is quartic (C = σ²): Q''= 0 there.
    pub degenerate: bool,
    pub gpu: shared::Geometry,
}

impl Validated {
    pub fn throats(&self) -> impl Iterator<Item = &Extremum> {
        self.extrema.iter().filter(|e| e.throat)
    }

    pub fn anti_throats(&self) -> impl Iterator<Item = &Extremum> {
        self.extrema.iter().filter(|e| !e.throat)
    }
}

impl PartialEq for Validated {
    fn eq(&self, other: &Self) -> bool {
        self.profile == other.profile
    }
}

fn check(ok: bool, what: &'static str) -> Result<(), GeometryError> {
    if ok {
        Ok(())
    } else {
        Err(GeometryError::OutOfDomain(what))
    }
}

fn in_range(x: f64, (lo, hi): (f64, f64)) -> bool {
    x.is_finite() && x >= lo && x <= hi
}

impl Profile {
    pub fn validate(&self) -> Result<Validated, GeometryError> {
        check(in_range(self.a, LENGTH_RANGE), "a")?;
        check(self.bumps.len() <= shared::MAX_BUMPS, "bump count")?;
        for bump in &self.bumps {
            check(in_range(bump.width, LENGTH_RANGE), "σ")?;
            let k = bump.expansion / (bump.width * bump.width);
            check(in_range(k, EXPANSION_RANGE), "C/σ²")?;
            check(
                in_range(bump.center, (-MAX_CENTER, MAX_CENTER)),
                "bump centre",
            )?;
        }
        let pulse = self.pulse;
        check(in_range(pulse.amplitude, (0.0, 1e4)), "dust amplitude")?;
        check(in_range(pulse.width, LENGTH_RANGE), "dust width")?;
        check(in_range(pulse.center, (-1e3, 1e3)), "dust centre")?;

        let (extrema, degenerate) = match self.bumps.as_slice() {
            [bump] if bump.center == 0.0 => self.centered_extrema(bump),
            _ => (self.isolated_extrema()?, false),
        };
        if extrema.len() > shared::MAX_EXTREMA {
            return Err(GeometryError::TooManyExtrema(extrema.len()));
        }
        let alternating = extrema
            .iter()
            .enumerate()
            .all(|(i, e)| e.throat == (i % 2 == 0))
            && extrema.len() % 2 == 1;
        if !alternating {
            return Err(GeometryError::Unresolved);
        }
        for pair in extrema.windows(2) {
            let gap = (pair[1].q - pair[0].q).abs() / pair[0].q.max(pair[1].q);
            if gap < MIN_RELATIVE_GAP {
                return Err(GeometryError::NearDegenerate);
            }
        }

        let largest = self
            .bumps
            .iter()
            .map(|b| {
                b.width
                    .max(b.expansion.sqrt())
                    .max(b.center.abs() + b.width)
            })
            .fold(self.a, f64::max);
        let escape = 400.0 * largest;
        // Beyond the slope bound Q rises outwards, so an outgoing ray cannot turn again.
        assert!(escape > self.slope_bound() && extrema.iter().all(|e| e.l.abs() < escape));
        let scale = self.bumps.iter().map(|b| b.width).fold(self.a, f64::min);

        let mut gpu = shared::Geometry {
            a2: (self.a * self.a) as f32,
            escape: escape as f32,
            scale: scale as f32,
            bump_count: self.bumps.len() as u32,
            extremum_count: extrema.len() as u32,
            dust_amplitude: pulse.amplitude as f32,
            dust_width: pulse.width as f32,
            dust_center: pulse.center as f32,
            bumps: [[0.0; 4]; shared::MAX_BUMPS],
            extrema: [[0.0; 4]; shared::MAX_EXTREMA],
        };
        for (slot, bump) in gpu.bumps.iter_mut().zip(&self.bumps) {
            let s2 = bump.width * bump.width;
            *slot = [
                (bump.expansion * s2) as f32,
                s2 as f32,
                bump.center as f32,
                0.0,
            ];
        }
        for (slot, e) in gpu.extrema.iter_mut().zip(&extrema) {
            *slot = [
                e.l as f32,
                e.q as f32,
                if e.throat { 1.0 } else { -1.0 },
                0.0,
            ];
        }
        // The binary32 descriptor must reproduce the binary64 extrema well inside the band.
        for slot in &gpu.extrema[..extrema.len()] {
            let (q, _) = gpu.metric(slot[0]);
            // Written so a NaN fails the check.
            let close = (q - slot[1]).abs() <= 1e-6 * slot[1];
            if !close {
                return Err(GeometryError::Unresolved);
            }
        }
        Ok(Validated {
            profile: self.clone(),
            extrema,
            degenerate,
            gpu,
        })
    }

    fn extremum(&self, l: f64) -> Extremum {
        let second = 2.0 * self.half_second(l);
        Extremum {
            l,
            q: self.q(l),
            second,
            throat: second >= 0.0,
        }
    }

    /// Closed form for one centred bump: the throats sit at l² = σ√C - σ² when C > σ².
    fn centered_extrema(&self, bump: &Bump) -> (Vec<Extremum>, bool) {
        let s2 = bump.width * bump.width;
        let degenerate = bump.expansion == s2;
        if bump.expansion <= s2 {
            return (
                vec![Extremum {
                    throat: true,
                    ..self.extremum(0.0)
                }],
                degenerate,
            );
        }
        let lt = (bump.width * bump.expansion.sqrt() - s2).sqrt();
        (
            vec![self.extremum(-lt), self.extremum(0.0), self.extremum(lt)],
            false,
        )
    }

    /// Roots of Q' by interval branch and bound: an interval is dropped when an
    /// enclosure of Q'/2 excludes zero, and accepted with at most one root when an
    /// enclosure of Q''/2 excludes zero (Q' strictly monotone there). Anything that
    /// stays ambiguous down to a tiny width is reported, never guessed.
    fn isolated_extrema(&self) -> Result<Vec<Extremum>, GeometryError> {
        let reach = self.slope_bound() * (1.0 + 1e-9) + 1e-9;
        let tiny = 1e-9 * self.a;
        let mut stack = vec![(-reach, reach)];
        let mut roots = Vec::new();
        let mut budget = 200_000;
        while let Some((lo, hi)) = stack.pop() {
            budget -= 1;
            if budget == 0 {
                return Err(GeometryError::Unresolved);
            }
            let x = Interval::new(lo, hi);
            if !self.slope_enclosure(x).contains_zero() {
                continue;
            }
            if !self.curvature_enclosure(x).contains_zero() {
                let (f_lo, f_hi) = (self.half_dq(lo), self.half_dq(hi));
                // Count a root in [lo, hi); the next interval owns hi.
                if f_lo == 0.0 {
                    roots.push(lo);
                } else if f_hi != 0.0 && (f_lo < 0.0) != (f_hi < 0.0) {
                    let (mut lo, mut hi) = (lo, hi);
                    for _ in 0..200 {
                        let mid = 0.5 * (lo + hi);
                        if mid <= lo || mid >= hi {
                            break;
                        }
                        let f = self.half_dq(mid);
                        if f == 0.0 {
                            (lo, hi) = (mid, mid);
                        } else if (f < 0.0) == (f_lo < 0.0) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    roots.push(0.5 * (lo + hi));
                }
                continue;
            }
            if hi - lo < tiny {
                return Err(GeometryError::NearDegenerate);
            }
            let mid = 0.5 * (lo + hi);
            stack.push((mid, hi));
            stack.push((lo, mid));
        }
        roots.sort_by(f64::total_cmp);
        Ok(roots.into_iter().map(|l| self.extremum(l)).collect())
    }

    fn slope_enclosure(&self, x: Interval) -> Interval {
        self.bumps.iter().fold(x, |total, bump| {
            let s2 = bump.width * bump.width;
            let y = x.shift(-bump.center);
            let inverse = y.square().shift(s2).recip_positive();
            total.sub(y.mul(inverse).mul(inverse).scale(bump.expansion * s2))
        })
    }

    fn curvature_enclosure(&self, x: Interval) -> Interval {
        self.bumps
            .iter()
            .fold(Interval::new(1.0, 1.0), |total, bump| {
                let s2 = bump.width * bump.width;
                let y2 = x.shift(-bump.center).square();
                let inverse = y2.shift(s2).recip_positive();
                let numerator = y2.scale(-3.0).shift(s2);
                total.sub(
                    numerator
                        .mul(inverse)
                        .mul(inverse)
                        .mul(inverse)
                        .scale(bump.expansion * s2),
                )
            })
    }
}

/// A closed binary64 interval, widened outwards after every operation to cover rounding.
#[derive(Clone, Copy, Debug)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn new(lo: f64, hi: f64) -> Self {
        const ULPS: f64 = 4.0 * f64::EPSILON;
        Self {
            lo: lo - lo.abs() * ULPS - f64::MIN_POSITIVE,
            hi: hi + hi.abs() * ULPS + f64::MIN_POSITIVE,
        }
    }

    fn contains_zero(self) -> bool {
        self.lo <= 0.0 && self.hi >= 0.0
    }

    fn shift(self, c: f64) -> Self {
        Self::new(self.lo + c, self.hi + c)
    }

    fn scale(self, c: f64) -> Self {
        let (a, b) = (self.lo * c, self.hi * c);
        Self::new(a.min(b), a.max(b))
    }

    fn sub(self, other: Self) -> Self {
        Self::new(self.lo - other.hi, self.hi - other.lo)
    }

    fn mul(self, other: Self) -> Self {
        let corners = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        Self::new(
            corners.into_iter().fold(f64::INFINITY, f64::min),
            corners.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }

    fn square(self) -> Self {
        let (a, b) = (self.lo * self.lo, self.hi * self.hi);
        if self.contains_zero() {
            Self::new(0.0, a.max(b)).clamp_nonnegative()
        } else {
            Self::new(a.min(b), a.max(b)).clamp_nonnegative()
        }
    }

    fn clamp_nonnegative(self) -> Self {
        Self {
            lo: self.lo.max(0.0),
            hi: self.hi,
        }
    }

    fn recip_positive(self) -> Self {
        debug_assert!(self.lo > 0.0);
        Self::new(1.0 / self.hi, 1.0 / self.lo)
    }
}

/// Fixed geometries offered by the multi-throat view.
pub struct Preset {
    pub name: &'static str,
    pub profile: Profile,
}

pub fn presets() -> Vec<Preset> {
    let chain = |a: f64, bumps: &[(f64, f64, f64)]| Profile {
        a,
        bumps: bumps
            .iter()
            .map(|&(expansion, width, center)| Bump {
                expansion,
                width,
                center,
            })
            .collect(),
        pulse: Pulse::ellis(a),
    };
    vec![
        Preset {
            name: "Double throat",
            profile: Profile::rational(4.0, 4.0, 4.0),
        },
        Preset {
            name: "Single rational throat",
            profile: Profile::rational(4.0, 4.0, 0.5),
        },
        Preset {
            name: "Degenerate quartic throat",
            profile: Profile::rational(4.0, 4.0, 1.0),
        },
        Preset {
            name: "Ellis limit (C = 0)",
            profile: Profile::rational(4.0, 4.0, 0.0),
        },
        Preset {
            name: "Asymmetric double throat",
            profile: chain(4.0, &[(64.0, 4.0, 1.5)]),
        },
        Preset {
            name: "Three throats",
            profile: chain(3.0, &[(61.5, 2.0, -2.5), (61.5, 2.0, 2.5)]),
        },
        Preset {
            name: "Four throats",
            profile: chain(
                3.0,
                &[(61.5, 2.0, -5.0), (49.0, 2.0, 0.0), (61.5, 2.0, 5.0)],
            ),
        },
        Preset {
            name: "Five throats",
            profile: chain(
                3.0,
                &[
                    (141.25, 3.0, -9.0),
                    (123.25, 3.0, -3.0),
                    (123.25, 3.0, 3.0),
                    (141.25, 3.0, 9.0),
                ],
            ),
        },
    ]
}

#[cfg(test)]
mod tests;
