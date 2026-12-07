// -- Polarized transport along a step --------------------------------------

const PIO2_HI: f32 = 1.5707963705062866;
const PIO2_LO: f32 = -4.371138828673793e-8;
const TWO_OVER_PI: f32 = 0.6366197466850281;

#[cuda_device::device]
fn sincos(x: f32) -> Vec2 {
    let k = round_even(cuda_device::float::mul_rn_f32(x, TWO_OVER_PI));
    let x_hi = cuda_device::float::add_rn_f32(x, -cuda_device::float::mul_rn_f32(k, PIO2_HI));
    let r = clamp_f32(
        cuda_device::float::add_rn_f32(x_hi, -cuda_device::float::mul_rn_f32(k, PIO2_LO)),
        -1.0,
        1.0,
    );
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362880.0
                            + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0)))))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40320.0
                        + r2 * (-1.0 / 3628800.0
                            + r2 * (1.0 / 479001600.0 + r2 * (-1.0 / 87178291200.0)))))));
    let q = (k as i32) & 3;
    if q == 0 {
        return vec2(s, c);
    }
    if q == 1 {
        return vec2(c, -s);
    }
    if q == 2 {
        return vec2(-s, -c);
    }
    vec2(-c, s)
}

#[cuda_device::device]
fn faraday_rotation(rho: Vec3, ds: f32) -> Mat3 {
    let w = rho.length();
    let axis = rho * (1.0 / w.max(1.0e-20));
    let angle = w * ds;
    let sc = sincos(angle);
    let c = sc.y;
    let s = sc.x;
    let identity = mat3(
        vec3(1.0, 0.0, 0.0),
        vec3(0.0, 1.0, 0.0),
        vec3(0.0, 0.0, 1.0),
    );
    let cross_matrix = mat3(
        vec3(0.0, axis.z, -axis.y),
        vec3(-axis.z, 0.0, axis.x),
        vec3(axis.y, -axis.x, 0.0),
    );
    let aa = mat3(axis * axis.x, axis * axis.y, axis * axis.z);
    c * identity + s * cross_matrix + (1.0 - c) * aa
}

#[cuda_device::device]
fn transfer_phi(z: Vec2) -> Vec2 {
    if z.dot(z) < 0.25 {
        let c = [
            1.0_f32,
            0.5,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5040.0,
            1.0 / 40320.0,
            1.0 / 362880.0,
            1.0 / 3628800.0,
            1.0 / 39916800.0,
        ];
        let mut acc = vec2(c[10], 0.0);
        let mut k = 9i32;
        while k >= 0 {
            acc = vec2(
                c[k as usize] - (z.x * acc.x - z.y * acc.y),
                -(z.x * acc.y + z.y * acc.x),
            );
            k -= 1;
        }
        return acc;
    }
    let e = exp(-z.x);
    let sc = sincos(z.y);
    let num = vec2(1.0 - e * sc.y, e * sc.x);
    vec2(num.x * z.x + num.y * z.y, num.y * z.x - num.x * z.y) / z.dot(z)
}

#[inline(always)]
fn absorption_integral(alpha: f32, ds: f32) -> f32 {
    ds * transfer_phi(vec2(alpha * ds, 0.0)).x
}

#[cuda_device::device]
fn polarized_cell(j: Vec4, alpha: f32, rho: Vec3, ds: f32) -> Vec4 {
    let integral = absorption_integral(alpha, ds);
    let w = rho.length();
    // Skipping the in-cell turn costs w ds / 2 of the polarized emission.
    if w * ds < 1.0e-7 {
        return j * integral;
    }
    let axis = rho * (1.0 / w);
    let parallel = axis * axis.dot(j.yzw());
    let perpendicular = j.yzw() - parallel;
    let rotated = ds * transfer_phi(vec2(alpha * ds, -w * ds));
    let ic = rotated.x;
    let is = rotated.y;
    vec4_f_v3(
        j.x * integral,
        integral * parallel + ic * perpendicular + is * axis.cross(perpendicular),
    )
}

/// Decoupled transfer (checklist P1.9): most constant cells one geodesic step's plasma
/// is split into. Longer steps through the slab left the thin-disk Stokes error twice
/// the coupled scheme's at 32 cells; at 8 it matches, for 3% more steps.
const MAX_TRANSFER_CELLS: u32 = 8;

/// Longest decoupled transfer cell as a fraction of the radius, for emissivity and
/// Doppler variation along the orbit: the hot flow's quarter scale height (0.125 r) left
/// a p99 relative intensity error of 2.4e-4; 0.05 r brings it to 8.9e-5.
const ORBIT_CELL: f32 = 0.05;

/// Cubic Hermite dense output at fraction `u` of an accepted step of length `h`.
#[inline(always)]
fn hermite_ray(a: Ray, b: Ray, rates: [Derivs; 2], h: f32, u: f32) -> Ray {
    let u2 = u * u;
    let u3 = u2 * u;
    let (w0, w1) = (2.0 * u3 - 3.0 * u2 + 1.0, h * (u3 - 2.0 * u2 + u));
    let (w2, w3) = (3.0 * u2 - 2.0 * u3, h * (u3 - u2));
    let [r0, r1] = rates;
    Ray {
        pos: w0 * a.pos + w1 * r0.pos + w2 * b.pos + w3 * r1.pos,
        p: w0 * a.p + w1 * r0.p + w2 * b.p + w3 * r1.p,
        screen: w0 * a.screen + w1 * r0.screen + w2 * b.screen + w3 * r1.screen,
    }
}

/// Adds one constant-coefficient plasma cell of length `ds` behind the accumulated
/// foreground (front to back along the backward ray).
#[inline(always)]
fn composite_plasma(
    plasma: &Plasma,
    ds: f32,
    polarized: bool,
    rgb: &mut Vec3,
    stokes: &mut Vec4,
    transmission: &mut f32,
    foreground: &mut Mat3,
) {
    if polarized {
        let cell = polarized_cell(plasma.j, plasma.alpha, plasma.rho, ds);
        *stokes += *transmission * vec4_f_v3(cell.x, *foreground * cell.yzw());
        *foreground = *foreground * faraday_rotation(plasma.rho, ds);
    }
    *rgb += *transmission * plasma.rgb * absorption_integral(plasma.alpha, ds);
    *transmission *= exp(-plasma.alpha * ds);
}
