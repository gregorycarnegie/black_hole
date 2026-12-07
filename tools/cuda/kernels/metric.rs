// -- Geodesic ray-tracer & Kerr-Schild metric ---------------------------------

#[inline(always)]
fn outer(a: Vec4, b: Vec4) -> Mat4 {
    mat4(a * b.x, a * b.y, a * b.z, a * b.w)
}

#[cuda_device::device]
fn kerr_radius(x: Vec3, a: Vec3) -> f32 {
    let q = x.dot(x) - a.dot(a);
    let ax = a.dot(x);
    let root = sqrt(q * q + 4.0 * ax * ax);
    let mut r2 = 0.5 * (q + root);
    if q < 0.0 {
        r2 = 2.0 * ax * ax / (root - q).max(1.0e-20);
    }
    sqrt(r2.max(1.0e-12))
}

#[cuda_device::device]
fn disk_radius(pos: Vec3, spin: f32, binary: bool) -> f32 {
    if binary {
        return pos.xz().length();
    }
    kerr_radius(
        vec3(pos.x, 0.0, pos.z),
        vec3(0.0, clamp_f32(spin, -0.999, 0.999), 0.0),
    )
}

/// The scene metric and its inverse. Derivatives are not stored: `geodesic_rhs`
/// contracts them per source (checklist P1.3), and `MetricJet` materializes them for
/// the diagnostics that need whole matrices.
#[derive(Clone, Copy, Default)]
pub struct Metric {
    pub g: Mat4,
    pub inv: Mat4,
    pub clearance: f32,
    pub valid: bool,
}

#[inline(always)]
fn flat_metric() -> Metric {
    Metric {
        g: ETA,
        inv: ETA,
        clearance: ESCAPE_R,
        valid: true,
    }
}

/// One Kerr–Schild source at offset `x`: g += 2h l l with covariant l = (1, ell).
#[derive(Clone, Copy, Default)]
struct KerrSource {
    a: Vec3,
    a2: f32,
    ax: f32,
    raw_r: f32,
    horizon: f32,
    r: f32,
    r2: f32,
    inv_den: f32,
    inv_r: f32,
    inv_r2: f32,
    inv_r2_a2: f32,
    h: f32,
    ell: Vec3,
}

#[inline(always)]
fn kerr_source(x: Vec3, mass: f32, spin: Vec3) -> KerrSource {
    let inv_spin_scale = 1.0 / (spin.length() / 0.999).max(1.0);
    let a = mass * spin * inv_spin_scale;
    let a2 = a.dot(a);
    let ax = a.dot(x);
    let raw_r = kerr_radius(x, a);
    let horizon = mass + sqrt((mass * mass - a2).max(0.0));
    let r = raw_r.max(0.8 * horizon);
    let r2 = r * r;
    let den = r2 * r2 + ax * ax;
    let inv_r = 1.0 / r;
    let inv_r2 = 1.0 / r2;
    let inv_den = 1.0 / den;
    let inv_r2_a2 = 1.0 / (r2 + a2);
    let h = mass * r * r2 * inv_den;
    let numerator = r * x - a.cross(x) + (ax * inv_r) * a;
    KerrSource {
        a, a2, ax, raw_r, horizon, r, r2, inv_den, inv_r, inv_r2, inv_r2_a2, h,
        ell: numerator * inv_r2_a2,
    }
}

/// Gradient of the source's Kerr radius (with r clamped as in `kerr_source`).
#[inline(always)]
fn kerr_radius_gradient(s: KerrSource, x: Vec3) -> Vec3 {
    let inv_dr = 1.0 / (2.0 * s.r2 - x.dot(x) + s.a2).max(1.0e-12);
    (s.r * x + (s.ax * s.inv_r) * s.a) * inv_dr
}

#[cuda_device::device]
fn add_kerr(base: Metric, x: Vec3, mass: f32, spin: Vec3) -> Metric {
    if mass <= 0.0 {
        return base;
    }
    add_kerr_source(base, kerr_source(x, mass, spin))
}

#[inline(always)]
fn add_kerr_source(base: Metric, s: KerrSource) -> Metric {
    let mut m = base;
    m.clearance = m.clearance.min(s.raw_r - s.horizon);
    let ell = vec4_f_v3(1.0, s.ell);
    m.g += 2.0 * s.h * outer(ell, ell);
    let raised = m.inv * ell;
    let divisor = 1.0 + 2.0 * s.h * ell.dot(raised);
    if divisor <= 1.0e-6 {
        m.valid = false;
        return m;
    }
    m.inv -= (2.0 * s.h / divisor) * outer(raised, raised);
    m.valid = m.valid && m.inv[0][0] < -1.0e-6;
    m
}

/// The source's metric derivatives d_x g, d_y g, d_z g as whole matrices.
#[inline(always)]
fn kerr_metric_derivatives(x: Vec3, mass: f32, spin: Vec3) -> [Mat4; 3] {
    if mass <= 0.0 {
        return [Mat4::default(); 3];
    }
    let s = kerr_source(x, mass, spin);
    let (a, r, h) = (s.a, s.r, s.h);
    let ell = vec4_f_v3(1.0, s.ell);
    let ll = outer(ell, ell);
    let dr = kerr_radius_gradient(s, x);
    let derivative = |ej: Vec3, dr_j: f32, a_j: f32| {
        let dh = h * (3.0 * dr_j * s.inv_r - (4.0 * r * s.r2 * dr_j + 2.0 * s.ax * a_j) * s.inv_den);
        let dn = dr_j * x + r * ej - a.cross(ej) + (a_j * s.inv_r - s.ax * dr_j * s.inv_r2) * a;
        let dl = vec4_f_v3(0.0, (dn - s.ell * 2.0 * r * dr_j) * s.inv_r2_a2);
        2.0 * dh * ll + 2.0 * h * (outer(dl, ell) + outer(ell, dl))
    };
    [
        derivative(vec3(1.0, 0.0, 0.0), dr.x, a.x),
        derivative(vec3(0.0, 1.0, 0.0), dr.y, a.y),
        derivative(vec3(0.0, 0.0, 1.0), dr.z, a.z),
    ]
}

#[cuda_device::device]
fn scene_metric(pos: Vec3, objects: &Objects) -> Metric {
    let mut m = flat_metric();
    let mut i = 0i32;
    while i < objects.num_objects {
        let idx = i as usize;
        let x = pos - objects.pos_radius[idx].xyz();
        m = add_kerr(m, x, objects.mass[idx].x.max(0.0), objects.spin[idx].xyz());
        i += 1;
    }
    m
}

/// A metric with its first derivatives as whole matrices, for diagnostics and the
/// reference `geodesic_rhs_matrix`.
#[derive(Clone, Copy, Default)]
pub struct MetricJet {
    pub m: Metric,
    pub dx: Mat4,
    pub dy: Mat4,
    pub dz: Mat4,
}

#[inline(always)]
fn add_kerr_jet(base: MetricJet, x: Vec3, mass: f32, spin: Vec3) -> MetricJet {
    let [dx, dy, dz] = kerr_metric_derivatives(x, mass, spin);
    MetricJet {
        m: add_kerr(base.m, x, mass, spin),
        dx: base.dx + dx,
        dy: base.dy + dy,
        dz: base.dz + dz,
    }
}

#[cuda_device::device]
fn plasma_metric(pos: Vec3, objects: &Objects) -> (Mat4, Mat4) {
    let m = scene_metric(pos, objects);
    (m.g, m.inv)
}

#[inline(always)]
fn spatial_metric(m: Metric) -> Mat3 {
    mat3(m.g[1].yzw(), m.g[2].yzw(), m.g[3].yzw())
}

#[cuda_device::device]
fn spatial_unit(v: Vec3, gamma: Mat3) -> Vec3 {
    let scale = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if scale == 0.0 {
        return v;
    }
    let scaled = v / scale;
    scaled * inverse_sqrt(scaled.dot(gamma * scaled).max(1.0e-20))
}
