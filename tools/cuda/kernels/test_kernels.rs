// -- Standalone Test Kernels -------------------------------------------------

#[cuda_device::kernel]
pub unsafe fn bh_test_atan2(points: *const Vec2, values: *mut f32, count: u32) {
    let i = gid_x();
    if i >= count {
        return;
    }
    let pt = unsafe { *points.add(i as usize) };
    unsafe {
        *values.add(i as usize) = atan2_arith(pt.x, pt.y);
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_sincos(angles: *const f32, values: *mut Vec2, count: u32) {
    let i = gid_x();
    if i >= count {
        return;
    }
    let a = unsafe { *angles.add(i as usize) };
    unsafe {
        *values.add(i as usize) = sincos(a);
    }
}

#[inline(always)]
unsafe fn read_matrix(inputs: *const f32, base: usize) -> Mat4 {
    let mut m = Mat4::default();
    let mut c = 0u32;
    while c < 4 {
        let mut r = 0u32;
        while r < 4 {
            m[c][r] = unsafe { *inputs.add(base + (4 * r + c) as usize) };
            r += 1;
        }
        c += 1;
    }
    m
}

#[inline(always)]
unsafe fn read_vec4(inputs: *const f32, base: usize) -> Vec4 {
    unsafe {
        vec4(
            *inputs.add(base),
            *inputs.add(base + 1),
            *inputs.add(base + 2),
            *inputs.add(base + 3),
        )
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_geodesic_rhs(inputs: *const f32, values: *mut f32, count: u32) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let b = (id * 72) as usize;
    let mut m = MetricJet::default();
    unsafe {
        m.m.inv = read_matrix(inputs, b);
        m.dx = read_matrix(inputs, b + 16);
        m.dy = read_matrix(inputs, b + 32);
        m.dz = read_matrix(inputs, b + 48);
        let d = geodesic_rhs_matrix(
            Ray {
                pos: vec3_splat(0.0),
                p: read_vec4(inputs, b + 64),
                screen: read_vec4(inputs, b + 68),
            },
            m,
        );
        let o = (id * 11) as usize;
        *values.add(o) = d.pos.x;
        *values.add(o + 1) = d.pos.y;
        *values.add(o + 2) = d.pos.z;
        let mut i = 0u32;
        while i < 4 {
            *values.add(o + 3 + i as usize) = d.p[i];
            *values.add(o + 7 + i as usize) = d.screen[i];
            i += 1;
        }
    }
}

/// Per state (pos, p, screen at stride 12): the matrix reference, the structured
/// `geodesic_rhs` and the fused `metric_and_rhs`, 11 values each, then 1 when the fused
/// metric has `scene_metric`'s bits (0 if not, -1 if the ray is invalid there).
#[cuda_device::kernel]
pub unsafe fn bh_test_rhs_forms(objects: *const Objects, inputs: *const f32, values: *mut f32, count: u32) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let objects = unsafe { &*objects };
    let b = (id * 12) as usize;
    unsafe {
        let ray = Ray {
            pos: read_vec4(inputs, b).xyz(),
            p: read_vec4(inputs, b + 4),
            screen: read_vec4(inputs, b + 8),
        };
        let mut jet = MetricJet { m: flat_metric(), ..MetricJet::default() };
        let mut i = 0i32;
        while i < objects.num_objects {
            let idx = i as usize;
            let x = ray.pos - objects.pos_radius[idx].xyz();
            jet = add_kerr_jet(jet, x, objects.mass[idx].x.max(0.0), objects.spin[idx].xyz());
            i += 1;
        }
        let m = scene_metric(ray.pos, objects);
        let (fused_m, fused) = metric_and_rhs(ray, false, objects);
        let o = (id * 34) as usize;
        let forms = [
            geodesic_rhs_matrix(ray, jet),
            geodesic_rhs(ray, m, objects),
            fused.unwrap_or_default(),
        ];
        let mut f = 0usize;
        while f < 3 {
            let d = forms[f];
            let base = o + 11 * f;
            let mut j = 0u32;
            while j < 4 {
                if j < 3 {
                    *values.add(base + j as usize) = d.pos[j];
                }
                *values.add(base + 3 + j as usize) = d.p[j];
                *values.add(base + 7 + j as usize) = d.screen[j];
                j += 1;
            }
            f += 1;
        }
        let mut same = true;
        let mut r = 0u32;
        while r < 4 {
            let mut c = 0u32;
            while c < 4 {
                same = same
                    && fused_m.g[r][c].to_bits() == m.g[r][c].to_bits()
                    && fused_m.inv[r][c].to_bits() == m.inv[r][c].to_bits();
                c += 1;
            }
            r += 1;
        }
        same = same && fused_m.clearance.to_bits() == m.clearance.to_bits() && fused_m.valid == m.valid;
        *values.add(o + 33) = if fused.is_none() { -1.0 } else if same { 1.0 } else { 0.0 };
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_energy(
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    extremes: *mut Vec4,
) {
    let n = 32u32;
    let gx = gid_x();
    let gy = gid_y();
    if gx >= n || gy >= n {
        return;
    }
    let cam = unsafe { &*cam };
    let disk = unsafe { &*disk };
    let objects = unsafe { &*objects };
    let u = (2.0 * (gx as f32 + 0.5) / n as f32 - 1.0) * cam.aspect * cam.tan_half_fov;
    let v = (1.0 - 2.0 * (gy as f32 + 0.5) / n as f32) * cam.tan_half_fov;
    let dir = (u * cam.right - v * cam.up + cam.forward).normalize();
    let mut metric = scene_metric(cam.pos, objects);
    let mut low = 1.0e30_f32;
    let mut high = -1.0e30_f32;
    let mut samples = 0.0_f32;
    if metric.valid && metric.clearance > 0.0 {
        let mut ray = init_ray(cam.pos, dir, metric, cam);
        let mut next_h = 1.0e8_f32;
        let mut i = 0u32;
        while i < cam.max_iter {
            if metric.clearance < 0.002 || !metric.valid {
                break;
            }
            let velocity = (metric.inv * ray.p).yzw();
            let mut distance = clamp_f32(0.12 * metric.clearance, 0.0002, 32.0);
            let radius = disk_radius(ray.pos, disk.spin, disk.binary_enabled != 0);
            let r_clamped = radius.max(disk.r1);
            let height = (get_h_over_r(r_clamped, disk) * r_clamped).max(0.001);
            if radius > disk.r1 - distance && radius < disk.r2 + distance {
                let mid = disk_midplane_y(radius.max(0.001), ray.pos.xz(), disk);
                let to_disk = ((ray.pos.y - mid).abs() - 4.0 * height).max(0.0);
                distance = distance.min((0.25 * height).max(0.5 * to_disk));
            }
            let step = advance_ray(
                ray,
                (distance / velocity.length().max(1.0e-6)).min(next_h),
                metric,
                objects,
            );
            if !step.accepted {
                break;
            }
            next_h = step.h
                * clamp_f32(
                    0.9 * pow(STEP_TOLERANCE / step.error.max(1.0e-20), 0.2),
                    0.5,
                    2.0,
                );
            ray = step.ray;
            metric = scene_metric(ray.pos, objects);
            ray.screen = vec4_f_v3(0.0, screen_frame(ray, metric)[0]);
            let plasma = sample_plasma(ray, objects, cam, disk);
            if plasma.alpha > 0.0 {
                low = low.min(plasma.energy);
                high = high.max(plasma.energy);
                samples += 1.0;
            }
            if ray.pos.length() > ESCAPE_R {
                break;
            }
            i += 1;
        }
    }
    unsafe {
        *extremes.add((gy * n + gx) as usize) = vec4(low, high, samples, 0.0);
    }
}

#[inline(always)]
fn controller_initial_ray(impact: f32, objects: &Objects) -> Ray {
    let pos = vec3(impact, 0.0, 100.0);
    let metric = scene_metric(pos, objects);
    let gamma = spatial_metric(metric);
    let n = spatial_unit(vec3(0.0, 0.0, -1.0), gamma);
    let lapse = inverse_sqrt(-metric.inv[0][0]);
    let shift = -metric.inv[0].yzw() / metric.inv[0][0];
    let k = vec4_f_v3(-1.0 / lapse, n + shift / lapse);
    let right = spatial_unit(
        vec3(1.0, 0.0, 0.0) - n * n.dot(gamma * vec3(1.0, 0.0, 0.0)),
        gamma,
    );
    Ray {
        pos,
        p: metric.g * k,
        screen: vec4_f_v3(0.0, right),
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_controller_classify(
    objects: *const Objects,
    cases: *const Vec4,
    results: *mut Vec4,
    count: u32,
) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let objects = unsafe { &*objects };
    let c = unsafe { *cases.add(id as usize) };
    let mut ray = controller_initial_ray(c.x, objects);
    let start = ray;
    let mut metric = scene_metric(ray.pos, objects);
    let mut capture_clearance = if c.y != 0.0 { capture_entry_clearance(c.y, objects.spin[0].y) } else { 0.0 };
    let mut next_h = 1.0e8_f32;
    let mut status = 0.0_f32;
    let mut steps = 0u32;
    let mut winding = 0.0_f32;
    // cases.w overrides the geometric step factor, for robustness sweeps.
    let step_factor = if c.w != 0.0 { c.w } else { 0.12 };
    let mut i = 0u32;
    while i < 10000 {
        if metric.clearance < 0.002 || !metric.valid {
            status = 1.0;
            break;
        }
        let velocity = (metric.inv * ray.p).yzw();
        if metric.clearance < capture_clearance {
            capture_clearance = 0.5 * metric.clearance;
            if inward_kerr_capture(ray, velocity, objects.spin[0].y, c.y) {
                status = 4.0;
                break;
            }
        }
        let distance = clamp_f32(step_factor * metric.clearance, 0.0002, 32.0);
        let wanted = (distance / velocity.length().max(1.0e-6)).min(next_h);
        // cases.z != 0 selects the Dormand–Prince controller.
        let step = if c.z != 0.0 {
            let mut m = metric;
            advance_ray_dp45::<false, GENERIC>(ray, wanted, &mut m, false, objects, &mut 0)
        } else {
            advance_ray(ray, wanted, metric, objects)
        };
        if !step.accepted {
            status = 3.0;
            break;
        }
        next_h = step.h
            * clamp_f32(
                0.9 * pow(STEP_TOLERANCE / step.error.max(1.0e-20), 0.2),
                0.5,
                2.0,
            );
        winding += swept_angle(ray.pos, step.ray.pos);
        ray = step.ray;
        metric = scene_metric(ray.pos, objects);
        ray.screen = vec4_f_v3(0.0, screen_frame(ray, metric)[0]);
        steps += 1;
        if ray.pos.length() > ESCAPE_R {
            status = 2.0;
            break;
        }
        i += 1;
    }
    // Captured (1), escaped (2) or early capture (4) inside the band: unresolved (5).
    if (status == 1.0 || status == 2.0 || status == 4.0) && winding > UNRESOLVED_WINDING {
        status = 5.0;
    }
    let base = (4 * id) as usize;
    unsafe {
        *results.add(base) = vec4_v3_f(start.pos, status);
        *results.add(base + 1) = start.p;
        *results.add(base + 2) = vec4_v3_f(ray.pos, steps as f32);
        *results.add(base + 3) = vec4_v3_f(ray.p.yzw(), winding);
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_controller_trace(
    objects: *const Objects,
    cases: *const Vec4,
    results: *mut Vec4,
    count: u32,
) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let objects = unsafe { &*objects };
    let c = unsafe { *cases.add(id as usize) };
    let mut ray = controller_initial_ray(c.x, objects);
    let start = ray;
    let mut metric = scene_metric(ray.pos, objects);
    let mut affine = 0.0_f32;
    let mut next_h = 1.0e8_f32;
    let mut steps = 0u32;
    let mut rejected = 0u32;
    let mut status = 1.0_f32;
    let mut i = 0u32;
    while i < 200000 && affine < c.y {
        if metric.clearance < 0.002 || !metric.valid {
            status = 2.0;
            break;
        }
        let velocity = (metric.inv * ray.p).yzw();
        let distance = clamp_f32(0.12 * metric.clearance, 0.0002, 32.0);
        let wanted = (distance / velocity.length().max(1.0e-6))
            .min(next_h)
            .min(c.y - affine);
        // cases.z != 0 selects the production Dormand–Prince controller; zero the legacy RK4 one.
        let mut m = metric;
        let step = if c.z != 0.0 {
            advance_ray_dp45::<true, GENERIC>(ray, wanted, &mut m, false, objects, &mut rejected)
        } else {
            advance_ray_counting::<true>(ray, wanted, &mut m, false, objects, &mut rejected)
        };
        if !step.accepted {
            status = 3.0;
            break;
        }
        affine += step.h;
        next_h = step.h
            * clamp_f32(
                0.9 * pow(STEP_TOLERANCE / step.error.max(1.0e-20), 0.2),
                0.5,
                2.0,
            );
        ray = step.ray;
        metric = scene_metric(ray.pos, objects);
        ray.screen = vec4_f_v3(0.0, screen_frame(ray, metric)[0]);
        steps += 1;
        i += 1;
    }
    let base = (5 * id) as usize;
    unsafe {
        *results.add(base) = vec4_v3_f(start.pos, status);
        *results.add(base + 1) = start.p;
        *results.add(base + 2) = vec4_v3_f(ray.pos, affine);
        *results.add(base + 3) = vec4_v3_f(ray.p.yzw(), steps as f32);
        *results.add(base + 4) = vec4(rejected as f32, 0.0, 0.0, 0.0);
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_snapshot(
    header: *const SnapshotHeader,
    primitives0: *const Vec4,
    primitives1: *const Vec4,
    physical_grid: *const Vec4,
    positions: *const Vec4,
    samples: *mut Vec4,
    count: u32,
) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let header = unsafe { &*header };
    let pos = unsafe { (*positions.add(id as usize)).xyz() };
    let result = unsafe { sample_snapshot(pos, header, primitives0, primitives1, physical_grid) };
    let flag = if result.valid {
        if result.emitting { 1.0 } else { 0.0 }
    } else {
        -1.0
    };
    let base = (4 * id) as usize;
    unsafe {
        *samples.add(base) = result.velocity;
        *samples.add(base + 1) = result.magnetic;
        *samples.add(base + 2) = result.physical;
        *samples.add(base + 3) = vec4_v3_f(result.native, flag);
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_thermal(
    thermal_bessel: *const Vec2,
    cases: *const Vec4,
    results: *mut Vec4,
    count: u32,
) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let c0 = unsafe { *cases.add((id * 2) as usize) };
    let c1 = unsafe { *cases.add((id * 2 + 1) as usize) };
    let result = unsafe { thermal_coefficients(c0.xyz(), c1.x, c1.y, thermal_bessel) };
    let base = (id * 3) as usize;
    unsafe {
        *results.add(base) = result.coefficients.emission;
        *results.add(base + 1) = result.coefficients.absorption;
        *results.add(base + 2) = vec4_v3_f(
            result.coefficients.faraday,
            if result.valid { 1.0 } else { 0.0 },
        );
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_transfer(cases: *const Vec4, results: *mut Vec4, count: u32) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let base_in = (id * 4) as usize;
    let c0 = unsafe { *cases.add(base_in) };
    let c1 = unsafe { *cases.add(base_in + 1) };
    let c2 = unsafe { *cases.add(base_in + 2) };
    let c3 = unsafe { *cases.add(base_in + 3) };
    let c = TransferCoefficients {
        emission: c0,
        absorption: c1,
        faraday: c2.xyz(),
    };
    let result = transfer_cell(c3, c, c2.w);
    let base_out = (id * 2) as usize;
    unsafe {
        *results.add(base_out) = result.stokes;
        *results.add(base_out + 1) = vec4(if result.valid { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0);
    }
}

const TEST_PATH_CELLS: usize = 8;

/// Checklist P1.9: composites a fixed path of constant-coefficient cells, camera side
/// first, with the renderer's own cell routine. Each cell is three vectors: the Stokes
/// emissivity, (alpha, rho) and (ds, scalar emissivity, -, -).
#[cuda_device::kernel]
pub unsafe fn bh_test_transfer_path(cases: *const Vec4, results: *mut Vec4, count: u32) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let mut rgb = vec3_splat(0.0);
    let mut stokes = vec4_splat(0.0);
    let mut transmission = 1.0_f32;
    let mut foreground = faraday_rotation(vec3_splat(0.0), 0.0);
    let mut cell = 0usize;
    while cell < TEST_PATH_CELLS {
        let base = id as usize * 3 * TEST_PATH_CELLS + 3 * cell;
        let (j, k, extent) = unsafe { (*cases.add(base), *cases.add(base + 1), *cases.add(base + 2)) };
        let plasma = Plasma {
            rgb: vec3_splat(extent.y),
            j,
            alpha: k.x,
            rho: k.yzw(),
            energy: 1.0,
        };
        composite_plasma(&plasma, extent.x, true, &mut rgb, &mut stokes, &mut transmission, &mut foreground);
        cell += 1;
    }
    unsafe {
        *results.add(2 * id as usize) = stokes;
        *results.add(2 * id as usize + 1) = vec4(rgb.x, transmission, 0.0, 0.0);
    }
}

#[inline(always)]
fn radius_rate(pos: Vec3, k: Vec3, r: f32) -> f32 {
    let a = vec3(0.0, 0.9375, 0.0);
    ((r * pos + (a.dot(pos) / r) * a) / (2.0 * r * r - pos.dot(pos) + a.dot(a))).dot(k)
}

#[inline(always)]
fn grid_step(
    pos: Vec3,
    k: Vec3,
    r: f32,
    dr: f32,
    header: &SnapshotHeader,
    settings_x: f32,
) -> f32 {
    let a = 0.9375_f32;
    let s = sqrt(pos.xz().dot(pos.xz()) / (r * r + a * a));
    let dtheta = -(k.y / r - pos.y * dr / (r * r)) / s.max(1.0e-8);
    let th = atan2_arith(s, pos.y / r);
    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let mut i = 0u32;
    while i < 25 {
        let mid = 0.5 * (lo + hi);
        let angle = 3.141592653589793 * mid + 0.35 * sin(6.283185307179586 * mid);
        if angle < th {
            lo = mid;
        } else {
            hi = mid;
        }
        i += 1;
    }
    let x2 = 0.5 * (lo + hi);
    let dth = 3.141592653589793 * (1.0 + 0.7 * cos(6.283185307179586 * x2));
    let aa = -r * pos.z - a * pos.x;
    let bb = r * pos.x - a * pos.z;
    let da = -dr * pos.z - r * k.z - a * k.x;
    let db = dr * pos.x + r * k.x - a * k.z;
    let dphi = (bb * da - aa * db) / (aa * aa + bb * bb).max(1.0e-20);
    let rates = vec3(dr / r, dtheta / dth, dphi).abs() / header.spacing.xyz();
    settings_x / rates.x.max(rates.y).max(rates.z.max(1.0e-8))
}

#[inline(always)]
fn camera_stokes(s: Vec4, j: Vec4) -> Vec4 {
    let n11 = j.x * j.x * (s.x + s.y) + j.y * j.y * (s.x - s.y) + 2.0 * j.x * j.y * s.z;
    let n22 = j.z * j.z * (s.x + s.y) + j.w * j.w * (s.x - s.y) + 2.0 * j.z * j.w * s.z;
    let u = j.x * j.z * (s.x + s.y) + j.y * j.w * (s.x - s.y) + (j.x * j.w + j.y * j.z) * s.z;
    vec4(
        0.5 * (n11 + n22),
        -0.5 * (n11 - n22),
        -u,
        (j.x * j.w - j.y * j.z) * s.w,
    )
}

#[cuda_device::kernel]
pub unsafe fn bh_test_image(
    objects: *const Objects,
    header: *const SnapshotHeader,
    primitives0: *const Vec4,
    primitives1: *const Vec4,
    physical_grid: *const Vec4,
    thermal_bessel: *const Vec2,
    seeds: *const ImageSeed,
    settings: *const Vec4,
    pixels: *mut Vec4,
    dormand_prince: u32,
) {
    let id = gid_x();
    let settings = unsafe { *settings };
    if id >= settings.z as u32 {
        return;
    }
    let objects = unsafe { &*objects };
    let header = unsafe { &*header };
    let seed = unsafe { *seeds.add(id as usize) };
    let mut ray = Ray {
        pos: seed.position.xyz(),
        p: seed.momentum,
        screen: seed.screen,
    };
    let mut foreground = IDENTITY4;
    let mut intensity = vec4_splat(0.0);
    let mut next_h = 500.0_f32;
    let mut affine = seed.position.w;
    let mut max_null = 0.0_f32;
    let mut status = 3u32;
    let mut steps = 0u32;
    let mut last_h = 0.0_f32;
    let mut last_actual = 0.0_f32;
    let mut last_error = 0.0_f32;
    let sin_00174 = 0.017_399_122_f32;
    let max_iterations = settings.y as u32;
    let mut iteration = 0u32;
    while iteration < max_iterations {
        steps = iteration;
        let mut m = scene_metric(ray.pos, objects);
        let k = m.inv * ray.p;
        let r = kerr_radius(ray.pos, vec3(0.0, 0.9375, 0.0));
        let dr = radius_rate(ray.pos, k.yzw(), r);
        if m.clearance <= 0.0001 {
            status = 1;
            break;
        }
        if r > 100.0 && dr > 0.0 {
            status = 2;
            break;
        }
        if affine > 21000.0 {
            break;
        }
        let mut h = next_h.min(
            (0.05 * r / k.yzw().length().max(1.0e-20))
                .min(0.25 * m.clearance / dr.abs().max(1.0e-20)),
        );
        if r < 101.0 {
            h = h.min(grid_step(ray.pos, k.yzw(), r, dr, header, settings.x));
        } else {
            h = h.min(0.5_f32.max((r - 100.0) / dr.abs().max(1.0e-8)));
        }
        last_h = h;
        let step = if dormand_prince != 0 {
            advance_ray_dp45::<false, GENERIC>(ray, h, &mut m, true, objects, &mut 0)
        } else {
            advance_ray_gauge(ray, h, &mut m, true, objects)
        };
        last_actual = step.h;
        last_error = step.error;
        if !step.accepted {
            status = 4;
            break;
        }
        let middle = Ray {
            pos: 0.5 * (ray.pos + step.ray.pos),
            p: 0.5 * (ray.p + step.ray.p),
            screen: 0.5 * (ray.screen + step.ray.screen),
        };
        let rm = kerr_radius(middle.pos, vec3(0.0, 0.9375, 0.0));
        let sm = sqrt(middle.pos.xz().dot(middle.pos.xz()) / (rm * rm + 0.9375 * 0.9375));
        if rm < 100.0 && sm > sin_00174 {
            let plasma = unsafe {
                sample_snapshot(middle.pos, header, primitives0, primitives1, physical_grid)
            };
            if !plasma.valid {
                status = 5;
                break;
            }
            if plasma.emitting && plasma.physical.x > 0.0 {
                let metric = scene_metric(middle.pos, objects);
                let normalization = seed.momentum.x / middle.p.x;
                let future = -(metric.inv * middle.p) * normalization;
                let energy = middle.p.dot(plasma.velocity) * normalization;
                let bcov = metric.g * plasma.magnetic;
                let bsq = plasma.magnetic.dot(bcov);
                let mu = clamp_f32(
                    future.dot(bcov) / (energy * sqrt(bsq.abs())).max(1.0e-20),
                    -1.0,
                    1.0,
                );
                let local = unsafe {
                    thermal_coefficients(plasma.physical.xyz(), 2.3e11 * energy, mu, thermal_bessel)
                };
                if !local.valid || !(energy > 0.0) {
                    status = 6;
                    break;
                }
                let mut c = local.coefficients;
                let frame = screen_frame(middle, metric);
                let e1 = vec4_f_v3(0.0, frame[0]);
                let e2 = vec4_f_v3(0.0, -frame[1]);
                let f1 = e1 + future * (e1.dot(metric.g * plasma.velocity) / energy);
                let f2 = e2 + future * (e2.dot(metric.g * plasma.velocity) / energy);
                let bproj = vec2(f1.dot(bcov), f2.dot(bcov));
                let b2 = bproj.dot(bproj);
                let mut rotation = vec2(1.0, 0.0);
                if b2 > 1.0e-20 {
                    rotation =
                        vec2(bproj.y * bproj.y - bproj.x * bproj.x, -2.0 * bproj.x * bproj.y) / b2;
                }
                c.emission = vec4_f_v2_f(c.emission.x, c.emission.y * rotation, c.emission.w);
                c.absorption =
                    vec4_f_v2_f(c.absorption.x, c.absorption.y * rotation, c.absorption.w);
                c.faraday = vec3_v2_f(c.faraday.x * rotation, c.faraday.z);
                let cell = transfer_cell(vec4_splat(0.0), c, energy * step.h / normalization);
                if !cell.valid {
                    next_h = 0.5 * step.h;
                    iteration += 1;
                    continue;
                }
                intensity += foreground * cell.stokes;
                foreground = foreground * cell.transmission;
            }
        }
        affine += step.h * ray.p.x / seed.momentum.x;
        ray = step.ray;
        ray.screen = vec4_f_v3(0.0, screen_frame(ray, m)[0]);
        let momentum_scale = ray
            .p
            .x
            .abs()
            .max(ray.p.y.abs())
            .max(ray.p.z.abs().max(ray.p.w.abs()));
        ray.p /= momentum_scale;
        max_null = max_null
            .max(ray.p.dot(m.inv * ray.p).abs() / ray.p.dot(ray.p).max(1.0e-10));
        next_h = momentum_scale
            * step.h
            * clamp_f32(0.9 * pow(5.0e-8 / step.error.max(1.0e-20), 0.2), 0.5, 2.0);
        iteration += 1;
    }
    let base = (4 * id) as usize;
    let final_metric = scene_metric(ray.pos, objects);
    unsafe {
        *pixels.add(base) = settings.w * camera_stokes(intensity, seed.jones);
        *pixels.add(base + 1) = vec4(steps as f32, status as f32, max_null, affine);
        *pixels.add(base + 2) = vec4_v3_f(ray.pos, final_metric.clearance);
        *pixels.add(base + 3) = vec4(last_h, last_actual, last_error, ray.p.x);
    }
}
