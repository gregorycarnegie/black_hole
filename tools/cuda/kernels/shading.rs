// -- Disk, colour and plasma sampling ----------------------------------------

#[inline(always)]
fn nt_temp(r_disk: f32, disk: &Disk) -> f32 {
    let ratio = disk.isco_r / r_disk;
    let sqrt_ratio = sqrt(ratio);
    let f = (1.0 - sqrt_ratio).max(0.0);
    sqrt_ratio * sqrt(sqrt_ratio) * sqrt(sqrt(f))
}

#[inline(always)]
fn blackbody_color(t: f32) -> Vec3 {
    let s = clamp_f32(t, 0.0, 1.0);
    if s < 0.4 {
        vec3(0.05, 0.0, 0.0).mix(vec3(1.0, 0.35, 0.02), s / 0.4)
    } else if s < 0.75 {
        vec3(1.0, 0.35, 0.02).mix(vec3(1.0, 0.95, 0.80), (s - 0.4) / 0.35)
    } else {
        vec3(1.0, 0.95, 0.80).mix(vec3(0.65, 0.80, 1.0), (s - 0.75) / 0.25)
    }
}

#[inline(always)]
fn disk_edge_fade(r_disk: f32, disk: &Disk) -> f32 {
    let edge_width = (0.06 * (disk.r2 - disk.r1)).max(0.35 * SCHWARZSCHILD_RADIUS);
    let inner = smoothstep(disk.r1, disk.r1 + edge_width, r_disk);
    let outer = 1.0 - smoothstep(disk.r2 - edge_width, disk.r2, r_disk);
    clamp_f32(inner * outer, 0.0, 1.0)
}

#[inline(always)]
fn get_h_over_r(r_disk: f32, disk: &Disk) -> f32 {
    if disk.model == 1 {
        let safe_r = r_disk.max(SCHWARZSCHILD_RADIUS * 1.0e-3);
        let safe_rt = disk.r_trunc.max(SCHWARZSCHILD_RADIUS * 1.0e-3);
        let t = clamp_f32((log(safe_r) - log(safe_rt)) / 0.4, -10.0, 10.0);
        let w = 0.5 * (1.0 + tanh(t));
        return w * disk.h_thin + (1.0 - w) * disk.h_hot;
    } else if disk.model == 2 {
        let r_puff = disk.r_trunc.max(SCHWARZSCHILD_RADIUS * 0.5);
        let ratio = r_disk / r_puff;
        return disk.h_thin + (disk.h_hot - disk.h_thin) / (1.0 + ratio * ratio);
    }
    disk.h_thin
}

#[inline(always)]
fn disk_midplane_y(r_disk: f32, horizontal: Vec2, disk: &Disk) -> f32 {
    if disk.model != 3 {
        return 0.0;
    }
    let r_bp_safe = disk.r_bp.max(SCHWARZSCHILD_RADIUS * 0.1);
    let ln_norm = clamp_f32(
        log(r_disk.max(SCHWARZSCHILD_RADIUS * 0.01) / r_bp_safe) / 0.5,
        -10.0,
        10.0,
    );
    let w = 0.5 * (1.0 + tanh(ln_norm));
    let beta = disk.tilt_deg * (PI / 180.0) * w;
    let gamma = disk.twist_deg * (PI / 180.0) * log(1.0 + r_disk / r_bp_safe);
    let rho2 = horizontal.dot(horizontal);
    if rho2 == 0.0 {
        return 0.0;
    }
    let g = sincos(gamma);
    let s = (horizontal.y * g.y - horizontal.x * g.x) / sqrt(rho2);
    r_disk * sincos(beta).x * s
}

#[inline(always)]
fn sub_keplerian_factor(h_r: f32) -> f32 {
    1.0 - 0.5 * clamp_f32(h_r * 2.0, 0.0, 1.0)
}

#[inline(always)]
fn hot_emissivity_t(r: f32, disk: &Disk) -> f32 {
    let r0 = disk.isco_r.max(disk.r1);
    pow(clamp_f32(r0 / r.max(r0), 0.0, 1.0), 0.6)
}

#[inline(always)]
fn tonemap(hdr: Vec3) -> Vec3 {
    let x = hdr.clamp(vec3_splat(0.0), vec3_splat(1.0e4));
    ((x * (2.51 * x + vec3_splat(0.03)))
        / (x * (2.43 * x + vec3_splat(0.59)) + vec3_splat(0.14)))
    .clamp(vec3_splat(0.0), vec3_splat(1.0))
}

const TAN_PI_8: f32 = 0.41421356237309503;

#[inline(always)]
fn atan_poly(u: f32) -> f32 {
    let u2 = u * u;
    u * (1.0
        + u2 * (-1.0 / 3.0
            + u2 * (1.0 / 5.0
                + u2 * (-1.0 / 7.0
                    + u2 * (1.0 / 9.0
                        + u2 * (-1.0 / 11.0
                            + u2 * (1.0 / 13.0
                                + u2 * (-1.0 / 15.0
                                    + u2 * (1.0 / 17.0
                                        + u2 * (-1.0 / 19.0
                                            + u2 * (1.0 / 21.0
                                                + u2 * (-1.0 / 23.0 + u2 * (1.0 / 25.0)))))))))))))
}

#[cuda_device::device]
fn atan2_arith(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let hi = ax.max(ay);
    if hi == 0.0 {
        return 0.0;
    }
    let t = ax.min(ay) / hi;
    let mut a = atan_poly(t);
    if t > TAN_PI_8 {
        a = 0.25 * PI + atan_poly((t - 1.0) / (t + 1.0));
    }
    if ay > ax {
        a = 0.5 * PI - a;
    }
    if x < 0.0 {
        a = PI - a;
    }
    if y < 0.0 {
        a = -a;
    }
    a
}

#[inline(always)]
unsafe fn sample_skybox(dir: Vec3, skybox: *const Vec4, sky_w: i32, sky_h: i32) -> Vec3 {
    let rho2 = dir.xz().dot(dir.xz());
    let mut rho = 0.0;
    if rho2 > 0.0 {
        rho = sqrt(rho2);
    }
    let uv = vec2(
        atan2_arith(dir.z, dir.x) / (2.0 * PI) + 0.5,
        atan2_arith(rho, dir.y) / PI,
    );
    let texel_x = uv.x * (sky_w as f32) - 0.5;
    let texel_y = uv.y * (sky_h as f32) - 0.5;
    let base_x = floor_f32(texel_x) as i32;
    let base_y = floor_f32(texel_y) as i32;
    let weight_x = fract_f32(texel_x);
    let weight_y = fract_f32(texel_y);
    let x0 = ((base_x % sky_w) + sky_w) % sky_w;
    let x1 = (x0 + 1) % sky_w;
    let y0 = base_y.max(0).min(sky_h - 1);
    let y1 = (base_y + 1).max(0).min(sky_h - 1);
    let load = |x: i32, y: i32| unsafe { (*skybox.add((y * sky_w + x) as usize)).xyz() };
    let top = load(x0, y0).mix(load(x1, y0), weight_x);
    let bottom = load(x0, y1).mix(load(x1, y1), weight_x);
    top.mix(bottom, weight_y)
}

#[inline(always)]
fn heatmap_color(t: f32) -> Vec3 {
    vec3(
        clamp_f32(t * 3.0, 0.0, 1.0),
        clamp_f32(t * 3.0 - 1.0, 0.0, 1.0),
        clamp_f32(t * 3.0 - 2.0, 0.0, 1.0),
    )
}

#[derive(Clone, Copy, Default)]
pub struct Plasma {
    pub rgb: Vec3,
    pub j: Vec4,
    pub alpha: f32,
    pub rho: Vec3,
    pub energy: f32,
}

#[inline(always)]
fn projected_evpa(bx: f32, by: f32) -> Vec2 {
    vec2(by * by - bx * bx, -2.0 * bx * by) / (bx * bx + by * by).max(1.0e-12)
}

#[cuda_device::device]
fn sample_plasma(ray: Ray, objects: &Objects, cam: &Camera, disk: &Disk) -> Plasma {
    let mut plasma = Plasma::default();
    let r = disk_radius(ray.pos, disk.spin, disk.binary_enabled != 0);
    if r <= disk.r1 || r >= disk.r2 {
        return plasma;
    }
    let h_r = get_h_over_r(r, disk);
    let height = (h_r * r).max(1.0e-4);
    let z = (ray.pos.y - disk_midplane_y(r, ray.pos.xz(), disk)) / height;
    if z.abs() >= 4.0 {
        return plasma;
    }
    let (g, inv) = plasma_metric(ray.pos, objects);
    let density = 0.4 * exp(-0.5 * z * z) * disk_edge_fade(r, disk) / height;
    let k = inv * ray.p;
    let omega = sub_keplerian_factor(h_r) / (r * sqrt(r) + disk.spin).max(1.0e-3);
    let tangent = vec3(ray.pos.z, 0.0, -ray.pos.x);
    let mut fluid = vec4_f_v3(1.0, omega * tangent);
    let norm = fluid.dot(g * fluid);
    if norm < -1.0e-4 {
        fluid *= inverse_sqrt(-norm);
    } else {
        let lapse = inverse_sqrt(-inv[0][0]);
        fluid = -lapse * inv[0];
    }
    plasma.energy = ray.p.dot(fluid).max(1.0e-5);
    let redshift = clamp_f32(1.0 / plasma.energy, 0.01, 20.0);
    let boost = redshift * redshift * redshift;
    plasma.alpha = 0.7 * density;
    // Thermal intensity does not depend on the magnetic field or polarization frame.
    if cam.polarization_view == 0 && disk.model != 1 {
        plasma.rgb = density * boost * blackbody_color(nt_temp(r, disk) / 0.488);
        return plasma;
    }
    let freq_ratio = 230.0 / (cam.frequency_ghz / redshift).max(1.0);
    let frame = screen_frame_at(ray, g, inv);
    let mut e1 = vec4_f_v3(0.0, frame[0]);
    let mut e2 = vec4_f_v3(0.0, frame[1]);
    e1 -= k * (e1.dot(g * fluid) / plasma.energy);
    e2 -= k * (e2.dot(g * fluid) / plasma.energy);
    let mut b = vec4_f_v3(0.0, tangent.normalize());
    b += fluid * b.dot(g * fluid);
    b *= inverse_sqrt(b.dot(g * b).max(1.0e-12));
    let bx = b.dot(g * e1);
    let by = b.dot(g * e2);
    let perpendicular2 = clamp_f32(bx * bx + by * by, 0.0, 1.0);
    let mut hot = 0.0;
    if disk.model == 1 {
        hot = 0.5
            * (1.0 - tanh(clamp_f32(log(r / disk.r_trunc.max(0.001)) / 0.4, -10.0, 10.0)));
    }
    let thermal = (1.0 - hot) * blackbody_color(nt_temp(r, disk) / 0.488);
    let synch =
        hot * hot_emissivity_t(r, disk) * perpendicular2 * freq_ratio * vec3(1.0, 0.65, 0.3);
    plasma.rgb = density * boost * (thermal + synch);
    if cam.polarization_view == 0 {
        return plasma;
    }
    let evpa = projected_evpa(bx, by);
    let bparallel = -b.dot(g * k) / plasma.energy;
    let luma = vec3(0.2126, 0.7152, 0.0722);
    let intensity = plasma.rgb.dot(luma);
    let synch_i = density * boost * synch.dot(luma);
    plasma.j = vec4_f_v2_f(intensity, 0.75 * synch_i * evpa, 0.0);
    let rotation = 2.0 * cam.faraday_depth * density * bparallel * freq_ratio * freq_ratio;
    let conversion = cam.conversion_depth * density * perpendicular2
        * (freq_ratio * freq_ratio * freq_ratio);
    plasma.rho = vec3_v2_f(conversion * evpa, rotation);
    plasma
}

#[inline(always)]
fn polarization_color(stokes: Vec4, cam: &Camera) -> Vec3 {
    if stokes.x <= 1.0e-8 {
        return vec3_splat(0.0);
    }
    let pol = (stokes.yzw() / stokes.x).clamp(vec3_splat(-1.0), vec3_splat(1.0));
    if cam.polarization_view == 1 {
        return vec3_splat(clamp_f32(pol.xy().length(), 0.0, 1.0));
    }
    if cam.polarization_view == 2 {
        let rho2 = pol.xy().dot(pol.xy());
        if rho2 == 0.0 {
            return vec3_splat(0.0);
        }
        let rho = sqrt(rho2);
        let unit = pol.xy() / rho;
        let hue = vec3_splat(0.5)
            + 0.5
                * vec3(
                    unit.x,
                    -0.5 * unit.x + SQRT3_2 * unit.y,
                    -0.5 * unit.x - SQRT3_2 * unit.y,
                );
        return hue * clamp_f32(rho, 0.0, 1.0);
    }
    let mut signed = pol.z;
    if cam.polarization_view == 3 {
        signed = pol.x;
    }
    if cam.polarization_view == 4 {
        signed = pol.y;
    }
    let color = if signed >= 0.0 {
        vec3(1.0, 0.25, 0.1)
    } else {
        vec3(0.15, 0.4, 1.0)
    };
    signed.abs() * color
}

#[inline(always)]
fn byte_u8(v: f32) -> u32 {
    (clamp_f32(v, 0.0, 1.0) * 255.0 + 0.5) as u32
}

#[inline(always)]
fn pack_rgba8(c: Vec4) -> u32 {
    byte_u8(c.x) | (byte_u8(c.y) << 8) | (byte_u8(c.z) << 16) | (byte_u8(c.w) << 24)
}
