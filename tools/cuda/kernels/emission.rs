// -- Polarized transfer -------------------------------------------------------

#[derive(Clone, Copy, Default)]
pub struct TransferCoefficients {
    pub emission: Vec4,
    pub absorption: Vec4,
    pub faraday: Vec3,
}

#[derive(Clone, Copy, Default)]
pub struct TransferResult {
    pub stokes: Vec4,
    pub transmission: Mat4,
    pub valid: bool,
}

#[cuda_device::device]
fn transfer_cell(initial: Vec4, c: TransferCoefficients, ds: f32) -> TransferResult {
    let mut result = TransferResult::default();
    if !(ds >= 0.0 && ds < 1.0e10)
        || !initial.abs().all_lt(1.0e10)
        || !c.emission.abs().all_lt(1.0e10)
        || !c.absorption.abs().all_lt(1.0e10)
        || !c.faraday.abs().all_lt(1.0e10)
    {
        return result;
    }
    let a = c.absorption;
    let scale = a.x.max(a.y.abs()).max(a.z.abs().max(a.w.abs()));
    // Normalize before squaring: subnormal opacities otherwise spuriously fail passivity.
    if a.x < 0.0 || (scale > 0.0 && a.x / scale < (a.yzw() / scale).length()) {
        return result;
    }
    let r = c.faraday;
    let k = mat4(
        vec4(a.x, a.y, a.z, a.w),
        vec4(a.y, a.x, -r.z, r.y),
        vec4(a.z, r.z, a.x, -r.x),
        vec4(a.w, -r.y, r.x, a.x),
    );
    let bound = a.x.abs() + (a.yzw().abs() + r.abs()).dot(vec3_splat(1.0));
    let mut h = ds;
    let mut squares = 0u32;
    while bound * h > 0.125 && squares < 16 {
        h *= 0.5;
        squares += 1;
    }
    if bound * h > 0.125 {
        return result;
    }
    let m = -h * k;
    let mut exponential = IDENTITY4;
    let mut term = IDENTITY4;
    let mut source = h * c.emission;
    let mut i = 1u32;
    // With ||hK|| <= 1/8, the ninth-order remainder is below 2.4e-14.
    while i <= 8 {
        term = (1.0 / i as f32) * (m * term);
        exponential += term;
        source += (h / (i + 1) as f32) * (term * c.emission);
        i += 1;
    }
    let mut s = 0u32;
    while s < squares {
        source = exponential * source + source;
        exponential = exponential * exponential;
        s += 1;
    }
    result.stokes = exponential * initial + source;
    result.transmission = exponential;
    result.valid = result.stokes.abs().all_lt(1.0e20);
    result
}

// -- Thermal coefficients -----------------------------------------------------

#[derive(Clone, Copy, Default)]
pub struct ThermalResult {
    pub coefficients: TransferCoefficients,
    pub valid: bool,
}

#[cuda_device::device]
unsafe fn thermal_bessel_ratios(t: f32, thermal_bessel: *const Vec2) -> Vec2 {
    let b0 = unsafe { *thermal_bessel };
    let b1 = unsafe { *thermal_bessel.add(1) };
    if t < b1.x {
        return vec2_splat(1.0);
    }
    if t < 0.002 {
        let mut sum = vec3_splat(1.0);
        let mut term = vec3_splat(1.0);
        let mut k = 1u32;
        while k <= 4 {
            let odd = (2 * k - 1) as f32;
            term = term * (vec3(0.0, 4.0, 16.0) - vec3_splat(odd * odd)) * (t / (8.0 * k as f32));
            sum += term;
            k += 1;
        }
        return sum.xy() / sum.z;
    }
    let index = clamp_f32((log(t) - b0.x) / b0.y, 0.0, 8192.0);
    let low = (index as u32).min(8191);
    let lo_v = unsafe { *thermal_bessel.add((low + 2) as usize) };
    let hi_v = unsafe { *thermal_bessel.add((low + 3) as usize) };
    lo_v.mix(hi_v, index - low as f32)
}

#[cuda_device::device]
unsafe fn thermal_coefficients(
    physical: Vec3,
    frequency: f32,
    mu: f32,
    thermal_bessel: *const Vec2,
) -> ThermalResult {
    let mut result = ThermalResult::default();
    let ne = physical.x;
    let t = physical.y;
    let b = physical.z;
    if !(ne >= 0.0
        && ne <= 1.0e12
        && t >= 0.001
        && t <= 1000.0
        && b >= 0.0
        && b <= 1.0e5
        && frequency >= 1.0e8
        && frequency <= 1.0e20
        && mu.abs() <= 1.0)
    {
        return result;
    }
    result.valid = true;
    if ne == 0.0 || b == 0.0 {
        return result;
    }
    let nu = frequency;
    let ratios = unsafe { thermal_bessel_ratios(t, thermal_bessel) };
    let s = sqrt((1.0 - mu * mu).max(0.0));
    let nuc = 2_799_250.5_f32 * b;
    let xfar = t * sqrt(1.414_213_5_f32 * s * 1.0e3 * nuc / nu);
    let faraday_scale = 7_736_369_600_000.0_f32 * ne / nu;
    let rho_v =
        2.0 * faraday_scale * (nuc / nu) * ratios.x * (1.0 - 0.11 * log(1.0 + 0.035 * xfar)) * mu;
    result.coefficients.faraday.z = rho_v;
    if s == 0.0 {
        return result;
    }
    let mut extra = 0.0;
    if xfar > 1.0 {
        extra = (0.011 * exp(-xfar / 47.2)
            - 0.011_767_707_f32 * 3.141_592_7_f32 * 1.0e4 * pow(xfar + 1.0e-16, -8.0 / 3.0))
            * (0.5 + 0.5 * tanh((log(xfar) - log(120.0)) / 0.1));
    }
    let jf = 2.011 * exp(-pow(xfar, 1.035) / 4.7)
        - cos(xfar / 2.0) * exp(-pow(xfar, 1.2) / 2.73)
        - 0.011 * exp(-xfar / 47.2)
        + extra;
    result.coefficients.faraday.x =
        faraday_scale * (nuc / nu) * (nuc / nu) * jf * (ratios.y + 6.0 * t) * s * s;
    let x = nu / (1.5 * nuc * s * t * t + 1.0);
    let root = pow(x, 1.0 / 3.0);
    let inv = 1.0 / root;
    let cutoff = exp(-1.8899 * root);
    let fi = 2.5651 * (1.0 + 1.92 * inv + 0.9977 * inv * inv);
    let fq = 2.5651 * (1.0 + 0.93193 * inv + 0.499873 * inv * inv);
    let fv = 1.81384 / x + 3.42319 * inv * inv + 0.0292545 / sqrt(x) + 2.03773 * inv;
    let g = 2.3e11 / nu;
    let scale = (2.034_396_2e-15 * ne * nu / (t * t)) * g * g * g;
    // Cap the dimensionless polarization before the exponential can underflow.
    let mut polarization = vec3(fq / fi, 0.0, (4.0 / (3.0 * t)) * (mu / s) * fv / fi);
    let fraction = polarization.length();
    if fraction > 0.99 {
        polarization *= 0.99 / fraction;
    }
    let intensity = scale * fi * cutoff;
    let j = vec4_f_v3(intensity, intensity * polarization);
    let planck_x = 8.093_3e-21 * nu / t;
    let mut denominator = exp(planck_x) - 1.0;
    if planck_x < 0.002 {
        denominator = planck_x / 24.0 * (24.0 + planck_x * (12.0 + planck_x * (4.0 + planck_x)));
    }
    let planck = 1.794_023_3e-13 / denominator;
    result.coefficients.emission = j;
    if planck > 0.0 {
        let alpha = intensity / planck;
        result.coefficients.absorption = vec4_f_v3(alpha, alpha * polarization);
    }
    result.valid = j.abs().all_lt(1.0e30)
        && result.coefficients.absorption.abs().all_lt(1.0e30)
        && result.coefficients.faraday.abs().all_lt(1.0e30);
    result
}

// -- Snapshot sampling --------------------------------------------------------

#[derive(Clone, Copy, Default)]
pub struct SnapshotSample {
    pub velocity: Vec4,
    pub magnetic: Vec4,
    pub physical: Vec4,
    pub native: Vec3,
    pub emitting: bool,
    pub valid: bool,
}

#[inline(always)]
fn snapshot_theta(x2: f32, hslope: f32) -> f32 {
    3.141592653589793 * x2 + 0.5 * (1.0 - hslope) * sin(6.283185307179586 * x2)
}

#[inline(always)]
fn snapshot_index(ijk: UVec3, grid: Vec3) -> usize {
    let sx = grid.x as u32 + 2;
    let sy = grid.y as u32 + 2;
    let sz = grid.z as u32 + 2;
    let _ = sx;
    ((ijk.x * sy + ijk.y) * sz + ijk.z) as usize
}

#[inline(always)]
fn snapshot_to_world_vector(v: Vec4, r: f32, th: f32, phi: f32, dth: f32, a: f32) -> Vec4 {
    let sc_th = sincos(th);
    let s = sc_th.x;
    let c = sc_th.y;
    let sc_phi = sincos(phi);
    let sp = sc_phi.x;
    let cp = sc_phi.y;
    let dr = vec3(r * cp * s, r * c, -r * sp * s);
    let dt = dth * vec3((r * cp - a * sp) * c, -r * s, -(r * sp + a * cp) * c);
    let dp = vec3(-(r * sp + a * cp) * s, 0.0, -(r * cp - a * sp) * s);
    vec4_f_v3(v.x, dr * v.y + dt * v.z + dp * v.w)
}

#[cuda_device::device]
unsafe fn sample_snapshot(
    pos: Vec3,
    header: &SnapshotHeader,
    primitives0: *const Vec4,
    primitives1: *const Vec4,
    physical_grid: *const Vec4,
) -> SnapshotSample {
    let mut result = SnapshotSample::default();
    if !pos.abs().all_le(2000.0) {
        return result;
    }
    if pos.x == 0.0 && pos.z == 0.0 {
        return result;
    }
    let a = header.geometry.x;
    let hslope = header.geometry.y;
    let q = pos.dot(pos) - a * a;
    let root = sqrt(q * q + 4.0 * a * a * pos.y * pos.y);
    let mut r2 = 0.5 * (q + root);
    if q < 0.0 {
        r2 = 2.0 * a * a * pos.y * pos.y / (root - q).max(1.0e-20);
    }
    if r2 <= 0.0 {
        return result;
    }
    let r = sqrt(r2);
    let th = atan2_arith(sqrt(pos.xz().dot(pos.xz()) / (r2 + a * a)), pos.y / r);
    let mut lo = 0.0;
    let mut hi = 1.0;
    let mut iter = 0u32;
    while iter < 25 {
        let mid = 0.5 * (lo + hi);
        if snapshot_theta(mid, hslope) < th {
            lo = mid;
        } else {
            hi = mid;
        }
        iter += 1;
    }
    let mut phi = atan2_arith(-r * pos.z - a * pos.x, r * pos.x - a * pos.z);
    if phi < 0.0 {
        phi += 6.283185307179586;
    }
    let x = vec3(log(r), 0.5 * (lo + hi), phi);
    let start = header.start.xyz();
    let grid = header.grid.xyz();
    let spacing = header.spacing.xyz();
    let stop = start + grid * spacing;
    if x.x < start.x || x.y < start.y || x.x >= stop.x || x.y >= stop.y {
        return result;
    }
    let raw_base = ((x - start) / spacing - vec3_splat(0.5)).floor();
    let base = raw_base.clamp(vec3_splat(-1.0), grid - vec3_splat(1.0));
    let d = ((x - (start + (base + vec3_splat(0.5)) * spacing)) / spacing)
        .clamp(vec3_splat(0.0), vec3_splat(1.0));
    let ijk = uvec3(
        (base.x + 1.0) as u32,
        (base.y + 1.0) as u32,
        (base.z + 1.0) as u32,
    );
    let mut p0 = vec4_splat(0.0);
    let mut p1 = vec4_splat(0.0);
    let mut physical = vec4_splat(0.0);
    let mut k = 0u32;
    while k < 2 {
        let mut j = 0u32;
        while j < 2 {
            let mut i = 0u32;
            while i < 2 {
                let wx = if i == 1 { d.x } else { 1.0 - d.x };
                let wy = if j == 1 { d.y } else { 1.0 - d.y };
                let wz = if k == 1 { d.z } else { 1.0 - d.z };
                let w = wx * wy * wz;
                let index = snapshot_index(ijk + uvec3(i, j, k), grid);
                p0 += w * unsafe { *primitives0.add(index) };
                p1 += w * unsafe { *primitives1.add(index) };
                physical += w * unsafe { *physical_grid.add(index) };
                i += 1;
            }
            j += 1;
        }
        k += 1;
    }
    let sc_th = sincos(th);
    let s2 = sc_th.x * sc_th.x;
    let rho2 = r2 + a * a * sc_th.y * sc_th.y;
    let f = 2.0 * r / rho2;
    let dth = 3.141592653589793 * (1.0 + (1.0 - hslope) * cos(6.283185307179586 * x.y));
    let g = mat4(
        vec4(-1.0 + f, f * r, 0.0, -a * f * s2),
        vec4(f * r, (1.0 + f) * r2, 0.0, -a * s2 * (1.0 + f) * r),
        vec4(0.0, 0.0, rho2 * dth * dth, 0.0),
        vec4(
            -a * f * s2,
            -a * s2 * (1.0 + f) * r,
            0.0,
            s2 * (rho2 + a * a * s2 * (1.0 + f)),
        ),
    );
    let v = vec4(0.0, p0.z, p0.w, p1.x);
    let fac = sqrt((1.0 + v.dot(g * v).abs()) / (1.0 + f));
    let u = vec4(fac * (1.0 + f), v.y - fac * f / r, v.z, v.w);
    let b0 = p1.yzw().dot((g * u).yzw());
    let b = vec4_f_v3(b0, (p1.yzw() + u.yzw() * b0) / u.x);
    result.velocity = snapshot_to_world_vector(u, r, th, phi, dth, a);
    result.magnetic = snapshot_to_world_vector(b, r, th, phi, dth, a);
    physical.x = if physical.w < header.physical.y {
        physical.x
    } else {
        0.0
    };
    result.physical = physical;
    result.native = x;
    result.emitting = r > header.geometry.z
        && r < header.geometry.w
        && th > header.physical.z
        && th < 3.141592653589793 - header.physical.z;
    result.valid = true;
    result
}
