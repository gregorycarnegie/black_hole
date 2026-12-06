//! Prescribed rotating wormholes: the static Q(l) of `super` with frame dragging
//! ω(l) = 2 J / Q^(3/2), J = j a². This module holds the host-side validation and the
//! GPU descriptor. The ray equations are in `shared.rs`, which the CUDA kernels include
//! verbatim, and the independent binary64 references are in `reference.rs`. See
//! `verification/rotating-wormhole.md`. The metric is Teo-inspired and prescribed. It is
//! not a solution for any stated matter model, and j is not a Kerr spin.

pub mod reference;
pub mod shared;

use std::fmt;

use super::{GeometryError, Validated, shared::MAX_EXTREMA};

// SAFETY: `shared::Spinning` is `repr(C)` with only f32/u32 fields and no padding
// (292 bytes, checked in the tests), so every bit pattern is valid.
unsafe impl bytemuck::Zeroable for shared::Spinning {}
unsafe impl bytemuck::Pod for shared::Spinning {}

impl fmt::Debug for shared::Spinning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Spinning")
            .field("geometry", &self.geometry)
            .field("spin", &self.spin)
            .field("axis", &self.axis)
            .finish_non_exhaustive()
    }
}

/// Largest |j| offered. Any |j| < 1/2 keeps 2|J| < a² <= Q, which rules out an
/// ergoregion (g_tt < 0 everywhere) and keeps the exact classifier valid.
pub const MAX_SPIN: f64 = 0.45;
/// The rotation axis: the skies' poles (+y), as `sample_skybox` maps them.
pub const AXIS: [f64; 3] = [0.0, 1.0, 0.0];

/// A validated rotating geometry and the descriptor the GPU receives.
#[derive(Clone, Debug)]
pub struct Rotating {
    pub base: Validated,
    /// Dimensionless j, with J = j a².
    pub j: f64,
    pub gpu: shared::Spinning,
}

impl PartialEq for Rotating {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base && self.j == other.j
    }
}

impl Rotating {
    pub fn new(base: Validated, j: f64) -> Result<Self, GeometryError> {
        if !(j.is_finite() && j.abs() <= MAX_SPIN) {
            return Err(GeometryError::OutOfDomain("j"));
        }
        let a = base.profile.a;
        let spin = j * a * a;
        // Positive bumps keep Q >= a², so this holds by construction; it is what the
        // classifier needs, so check it rather than assume it.
        let q_min = base
            .throats()
            .map(|t| t.q)
            .fold(f64::INFINITY, f64::min)
            .min(a * a);
        assert!(2.0 * spin.abs() < q_min);
        let mut gpu = shared::Spinning {
            geometry: base.gpu,
            spin: spin as f32,
            axis: AXIS.map(|x| x as f32),
            omega: [0.0; MAX_EXTREMA],
        };
        let rotating = Self { base, j, gpu };
        for (slot, e) in gpu.omega.iter_mut().zip(&rotating.base.extrema) {
            *slot = rotating.omega(e.l) as f32;
        }
        // The binary32 descriptor must reproduce ω at every extremum, in the same way
        // that `Profile::validate` checks Q there.
        for (e, &omega) in rotating.base.extrema.iter().zip(&gpu.omega) {
            let (_, _, frame) = gpu.frame(e.l as f32, f32::sqrt);
            let scale = 2.0 * spin.abs() / (a * a * a);
            let close = (f64::from(frame) - f64::from(omega)).abs() <= 1e-6 * scale
                && (f64::from(omega) - rotating.omega(e.l)).abs() <= 1e-6 * scale;
            if !close {
                return Err(GeometryError::Unresolved);
            }
        }
        Ok(Self { gpu, ..rotating })
    }

    /// J = j a², in length squared.
    pub fn spin(&self) -> f64 {
        self.j * self.base.profile.a * self.base.profile.a
    }

    /// ω(l) = 2 J / Q^(3/2), in inverse length.
    pub fn omega(&self, l: f64) -> f64 {
        let q = self.base.profile.q(l);
        2.0 * self.spin() / (q * q.sqrt())
    }

    /// ω'(l) = -(3/2) ω Q'/Q.
    pub fn d_omega(&self, l: f64) -> f64 {
        let p = &self.base.profile;
        -3.0 * self.omega(l) * p.half_dq(l) / p.q(l)
    }

    /// Equatorial g_tt = -1 + Q ω², which stays below -1 + 4 j² < 0.
    pub fn g_tt_equator(&self, l: f64) -> f64 {
        let omega = self.omega(l);
        -1.0 + self.base.profile.q(l) * omega * omega
    }

    /// The binary32 ray from a camera at `l` with unit `normal` looking along unit
    /// `sight`, as the kernel builds it, and its trace.
    pub fn trace(
        &self,
        l: f32,
        normal: [f32; 3],
        sight: [f32; 3],
        max_steps: u32,
    ) -> (shared::Trace, shared::Ray, [f32; 3]) {
        let fallback = shared::cross(self.gpu.axis, normal);
        let (p, ray, tangent) = self.gpu.camera(l, normal, sight, fallback, f32::sqrt);
        (
            self.gpu.trace(l, p, ray, max_steps, f32::sqrt),
            ray,
            tangent,
        )
    }

    /// The unit sky direction where an escaped `trace` ends, as the kernel computes it.
    pub fn direction(
        &self,
        trace: &shared::Trace,
        ray: shared::Ray,
        normal: [f32; 3],
        tangent: [f32; 3],
    ) -> [f32; 3] {
        let [l, p, chi, psi] = trace.state;
        let (q, _) = self.gpu.geometry.metric(l);
        let side = if l > 0.0 { 1.0 } else { -1.0 };
        let v = shared::sky_direction(
            normal,
            tangent,
            self.gpu.axis,
            chi.sin_cos(),
            psi.sin_cos(),
            side * p,
            ray.root_k / q.sqrt(),
        );
        let norm = shared::dot(v, v).sqrt();
        v.map(|x| x / norm)
    }
}

/// Spins offered by the rotating view, as j = J / a².
pub const SPINS: [f64; 5] = [0.15, 0.3, 0.45, -0.3, 0.0];

#[cfg(test)]
mod tests;
