// -- GPU Physics & Numerical Verification Kernels ----------------------------

#[inline(always)]
fn matrix_error(a: Mat4, b: Mat4) -> f32 {
    let mut error = 0.0_f32;
    let mut i = 0u32;
    while i < 4 {
        let d = (a[i] - b[i]).abs();
        error = error.max(d.x.max(d.y).max(d.z.max(d.w)));
        i += 1;
    }
    error
}

#[inline(always)]
fn norm4(v: Vec4) -> f32 {
    v.x.abs().max(v.y.abs()).max(v.z.abs().max(v.w.abs()))
}

#[inline(always)]
fn verification_metric(pos: Vec3, binary: bool) -> MetricJet {
    let flat = MetricJet { m: flat_metric(), ..MetricJet::default() };
    if binary {
        return add_kerr_jet(
            add_kerr_jet(
                flat,
                pos + vec3(7.0, 0.0, 0.0),
                0.5,
                vec3_splat(0.0),
            ),
            pos - vec3(7.0, 0.0, 0.0),
            0.5,
            vec3_splat(0.0),
        );
    }
    add_kerr_jet(
        flat,
        pos + vec3(7.0, 0.0, 0.0),
        1.0,
        vec3_splat(0.0),
    )
}

#[inline(always)]
fn metric_derivative(m: MetricJet, i: u32) -> Mat4 {
    if i == 1 {
        return m.dx;
    }
    if i == 2 {
        return m.dy;
    }
    if i == 3 {
        return m.dz;
    }
    Mat4::default()
}

#[inline(always)]
fn connection(m: MetricJet, a: u32, b: u32, c: u32) -> f32 {
    let db = metric_derivative(m, b);
    let dc = metric_derivative(m, c);
    let mut value = 0.0_f32;
    let mut d = 0u32;
    while d < 4 {
        let dd = metric_derivative(m, d);
        value += 0.5 * m.m.inv[d][a] * (db[c][d] + dc[b][d] - dd[c][b]);
        d += 1;
    }
    value
}

#[cuda_device::device]
fn vacuum_ricci_tt(binary: bool, epsilon: f32) -> f32 {
    let m = verification_metric(vec3_splat(0.0), binary);
    let mut result = 0.0_f32;
    let mut a = 0u32;
    while a < 4 {
        if a > 0 {
            let mut delta = vec3_splat(0.0);
            delta[a - 1] = epsilon;
            let plus = verification_metric(delta, binary);
            let minus = verification_metric(-delta, binary);
            result += (connection(plus, a, 0, 0) - connection(minus, a, 0, 0)) / (2.0 * epsilon);
        }
        let mut b = 0u32;
        while b < 4 {
            result += connection(m, a, a, b) * connection(m, b, 0, 0)
                - connection(m, a, 0, b) * connection(m, b, 0, a);
            b += 1;
        }
        a += 1;
    }
    result
}

#[cuda_device::device]
unsafe fn convergence_sample(sample: u32, cam: &Camera, objects: &Objects, checks: *mut f32) {
    let pos = vec3(6.0, 0.0, 20.0);
    let mut metric = scene_metric(pos, objects);
    let mut ray = init_ray(pos, vec3(0.0, 0.0, -1.0), metric, cam);
    if sample > 0 {
        let steps = 10u32 << (sample - 1);
        let h = 40.0 / steps as f32;
        let mut i = 0u32;
        while i < steps {
            let step = step_ray(ray, h, metric, objects);
            if !step.valid {
                unsafe { *checks.add((40 + 12 * sample + 3) as usize) = -1.0 };
                return;
            }
            ray = step.ray;
            metric = scene_metric(ray.pos, objects);
            ray.screen = vec4_f_v3(0.0, screen_frame(ray, metric)[0]);
            i += 1;
        }
    }
    let base = (40 + 12 * sample) as usize;
    unsafe {
        *checks.add(base + 3) = 1.0;
        let k = (metric.inv * ray.p).yzw();
        let mut i = 0u32;
        while i < 3 {
            *checks.add(base + i as usize) = ray.pos[i];
            *checks.add(base + 8 + i as usize) = k[i];
            i += 1;
        }
        let mut j = 0u32;
        while j < 4 {
            *checks.add(base + 4 + j as usize) = ray.p[j];
            j += 1;
        }
        *checks.add(base + 11) = ray.p.dot(metric.inv * ray.p).abs() / ray.p.dot(ray.p);
    }
}

#[cuda_device::device]
fn trajectory(impact: f32, cam: &Camera, objects: &Objects) -> Vec4 {
    let mut metric = scene_metric(vec3(impact, 0.0, 100.0), objects);
    let mut ray = init_ray(vec3(impact, 0.0, 100.0), vec3(0.0, 0.0, -1.0), metric, cam);
    let energy = ray.p.x;
    let mut error = 0.0_f32;
    let mut screen_error = 0.0_f32;
    let mut i = 0u32;
    while i < 3000 {
        if metric.clearance < 0.002 {
            return vec4(1.0, error, screen_error, (ray.p.x - energy).abs());
        }
        let h = clamp_f32(0.08 * metric.clearance, 0.0001, 2.0)
            / (metric.inv * ray.p).yzw().length();
        let step = advance_ray(ray, h, metric, objects);
        if !step.accepted {
            return vec4(-1.0, error, screen_error, 1.0);
        }
        ray = step.ray;
        metric = scene_metric(ray.pos, objects);
        error = error.max(ray.p.dot(metric.inv * ray.p).abs() / ray.p.dot(ray.p));
        screen_error = screen_error.max((ray.screen.dot(metric.g * ray.screen) - 1.0).abs());
        screen_error = screen_error.max(ray.p.dot(ray.screen).abs() / ray.p.length());
        ray.screen = vec4_f_v3(0.0, screen_frame(ray, metric)[0]);
        if ray.pos.length() > 110.0 {
            return vec4(0.0, error, screen_error, (ray.p.x - energy).abs());
        }
        i += 1;
    }
    vec4(-1.0, error, screen_error, 1.0)
}

#[cuda_device::kernel]
pub unsafe fn bh_check_relativity(
    cam: *const Camera,
    objects: *const Objects,
    checks: *mut f32,
) {
    let i = gid_x();
    if i >= 36 {
        return;
    }
    let cam = unsafe { &*cam };
    let objects = unsafe { &*objects };
    if i >= 29 {
        let pos = vec3(4.0, 0.0, 0.0);
        let metric = scene_metric(pos, objects);
        let radial = Ray {
            pos,
            p: vec4(1.0, -3.0, 0.0, 0.0),
            screen: vec4(0.0, 0.0, 1.0, 0.0),
        };
        let mut passed = false;
        if i == 29 {
            let coarse = step_ray(radial, 0.24, metric, objects);
            let exact_r = 4.0 - 0.24;
            let residual = coarse
                .ray
                .p
                .dot(scene_metric(coarse.ray.pos, objects).inv * coarse.ray.p)
                .abs()
                / coarse.ray.p.dot(coarse.ray.p);
            let refined = advance_ray(radial, 0.24, metric, objects);
            let expected_r = 4.0 - refined.h;
            let expected_p = -(expected_r + 2.0) / (expected_r - 2.0);
            passed = coarse.valid
                && residual < 2.0e-4
                && (coarse.ray.pos.x - exact_r).abs() > 1.0e-6 * exact_r
                && refined.accepted
                && refined.h < 0.24
                && refined.error <= STEP_TOLERANCE
                && (refined.ray.pos.x - expected_r).abs() < 1.0e-6 * expected_r
                && (refined.ray.p.y - expected_p).abs() < 1.0e-6 * expected_p.abs();
        }
        if i == 30 {
            passed = !step_ray(radial, 4.0, metric, objects).valid;
        }
        if i == 31 {
            passed = !advance_ray(radial, 0.0, metric, objects).accepted
                && !advance_ray(radial, -1.0, metric, objects).accepted;
        }
        if i == 32 {
            let mut bad = radial;
            bad.screen.x = 1.0e30;
            passed = !advance_ray(bad, 0.24, metric, objects).accepted;
        }
        if i == 33 {
            let mut unchanged = true;
            let mut ray = radial;
            let mut remaining = 0.5_f32;
            let mut n = 0u32;
            while n < 100 && remaining > 1.0e-7 {
                let step = advance_ray(
                    ray,
                    remaining.min(0.24),
                    scene_metric(ray.pos, objects),
                    objects,
                );
                if !step.accepted {
                    unchanged = false;
                    break;
                }
                remaining -= step.h;
                ray = step.ray;
                n += 1;
            }
            let exact_r = 3.5 + remaining;
            let exact_p = -(exact_r + 2.0) / (exact_r - 2.0);
            passed = unchanged
                && remaining < 1.0e-7
                && (ray.pos.x - exact_r).abs() < 1.0e-6 * exact_r
                && (ray.p.y - exact_p).abs() < 1.0e-6 * expected_abs(exact_p)
                && ray.p.x == radial.p.x;
        }
        if i == 34 {
            let start = init_ray(
                vec3(6.0, 0.0, 20.0),
                vec3(0.0, 0.0, -1.0),
                scene_metric(vec3(6.0, 0.0, 20.0), objects),
                cam,
            );
            let mut ray = start;
            let mut elapsed = 0.0_f32;
            let mut valid = true;
            let mut max_screen_error = 0.0_f32;
            let mut n = 0u32;
            while n < 4000 && elapsed < 40.0 {
                let metric = scene_metric(ray.pos, objects);
                let step = advance_ray(ray, (40.0 - elapsed).min(1.0), metric, objects);
                if !step.accepted || elapsed + step.h == elapsed {
                    valid = false;
                    break;
                }
                ray = step.ray;
                elapsed += step.h;
                let m = scene_metric(ray.pos, objects);
                max_screen_error =
                    max_screen_error.max((ray.screen.dot(m.g * ray.screen) - 1.0).abs());
                max_screen_error =
                    max_screen_error.max(ray.p.dot(ray.screen).abs() / ray.p.length());
                ray.screen = vec4_f_v3(0.0, screen_frame(ray, m)[0]);
                n += 1;
            }
            let m = scene_metric(ray.pos, objects);
            let base = 112usize;
            let k = (m.inv * ray.p).yzw();
            unsafe {
                let mut j = 0u32;
                while j < 3 {
                    *checks.add(base + j as usize) = ray.pos[j];
                    *checks.add(base + 8 + j as usize) = k[j];
                    j += 1;
                }
                let mut j = 0u32;
                while j < 4 {
                    *checks.add(base + 4 + j as usize) = ray.p[j];
                    j += 1;
                }
                *checks.add(base + 3) = max_screen_error;
                *checks.add(base + 11) = elapsed;
            }
            passed = valid && elapsed == 40.0;
        }
        if i == 35 {
            let mut intensity_cam = *cam;
            intensity_cam.polarization_view = 0;
            intensity_cam.frequency_ghz = 230.0;
            let mut polarized_cam = intensity_cam;
            polarized_cam.polarization_view = 1;
            let mut disk = Disk {
                r1: 6.0, r2: 30.0, h_thin: 0.03, h_hot: 0.5,
                spin: 0.3, horizon_r: 2.0, isco_r: 6.0, r_trunc: 20.0,
                tilt_deg: 30.0, r_bp: 6.0, twist_deg: 15.0,
                model: 0, binary_enabled: 0, _pad0: 0.0, _pad1: 0.0, _pad2: 0.0,
            };
            passed = true;
            while disk.model < 4 {
                let mut pos = vec3(12.0, 0.0, 2.0);
                let r = disk_radius(pos, disk.spin, false);
                pos.y = disk_midplane_y(r, pos.xz(), &disk)
                    + 0.1 * get_h_over_r(r, &disk) * r;
                let ray = init_ray(pos, vec3(0.0, -1.0, 0.0),
                    scene_metric(pos, objects), &intensity_cam);
                let fast = sample_plasma(ray, objects, &intensity_cam, &disk);
                let full = sample_plasma(ray, objects, &polarized_cam, &disk);
                passed = passed && fast.energy == full.energy && fast.alpha == full.alpha
                    && full.rgb.length() > 0.0
                    && (fast.rgb - full.rgb).length() <= 1.0e-6 * full.rgb.length().max(1.0);
                disk.model += 1;
            }
        }
        unsafe { *checks.add((100 + i - 29) as usize) = if passed { 1.0 } else { 0.0 } };
        return;
    }
    if i >= 24 {
        unsafe { convergence_sample(i - 24, cam, objects, checks) };
        return;
    }
    let mut passed = false;
    let identity = ETA * ETA;
    let x = vec3(3.0, 2.0, 4.0);
    let spin = vec3(0.4, -0.5, 0.6);
    let jet = add_kerr_jet(MetricJet { m: flat_metric(), ..MetricJet::default() }, x, 0.7, spin);
    let m = jet.m;
    let j = vec4(1.0, 0.7, 0.1, 0.05);
    if i == 0 {
        passed = matrix_error(flat_metric().g, ETA) == 0.0;
    }
    if i == 1 {
        let s = add_kerr(flat_metric(), vec3(10.0, 0.0, 0.0), 1.0, vec3_splat(0.0));
        passed = (s.g[0][0] + 0.8).abs() < 1.0e-6 && (s.g[0][1] - 0.2).abs() < 1.0e-6;
    }
    if i == 2 {
        passed = matrix_error(m.g * m.inv, identity) < 2.0e-6;
    }
    if i == 3 {
        let b = add_kerr(m, x + vec3(8.0, 0.0, 0.0), 0.5, -spin);
        let reversed = add_kerr(
            add_kerr(flat_metric(), x + vec3(8.0, 0.0, 0.0), 0.5, -spin),
            x,
            0.7,
            spin,
        );
        passed = b.valid
            && matrix_error(b.g * b.inv, identity) < 2.0e-6
            && matrix_error(b.inv, reversed.inv) < 2.0e-6;
    }
    if i >= 4 && i <= 6 {
        let mut delta = vec3_splat(0.0);
        delta[i - 4] = 0.002;
        let plus = add_kerr(flat_metric(), x + delta, 0.7, spin);
        let minus = add_kerr(flat_metric(), x - delta, 0.7, spin);
        let mut analytic = jet.dx;
        if i == 5 {
            analytic = jet.dy;
        }
        if i == 6 {
            analytic = jet.dz;
        }
        passed = matrix_error((plus.g - minus.g) * 250.0, analytic) < 6.0e-5;
    }
    if i == 7 {
        let pro = add_kerr(
            flat_metric(),
            vec3(10.0, 0.0, 0.0),
            1.0,
            vec3(0.0, 0.0, 0.8),
        );
        let retro = add_kerr(
            flat_metric(),
            vec3(10.0, 0.0, 0.0),
            1.0,
            vec3(0.0, 0.0, -0.8),
        );
        passed = pro.g[0][2] < 0.0 && (pro.g[0][2] + retro.g[0][2]).abs() < 1.0e-7;
    }
    if i == 8 {
        let ray = init_ray(x, vec3(-1.0, 0.2, -1.0).normalize(), m, cam);
        passed = ray.p.dot(m.inv * ray.p).abs() < 2.0e-6
            && (m.inv * ray.p).x < 0.0
            && ray.p.dot(ray.screen).abs() < 2.0e-6
            && (ray.screen.dot(m.g * ray.screen) - 1.0).abs() < 2.0e-6;
    }
    if i == 9 {
        passed = norm4(polarized_cell(j, 0.0, vec3_splat(0.0), 2.0) - 2.0 * j) < 1.0e-6;
    }
    if i == 10 {
        passed = norm4(
            polarized_cell(j, 2.0, vec3_splat(0.0), 3.0) - j * ((1.0 - exp(-6.0)) / 2.0),
        ) < 1.0e-6;
    }
    if i == 11 {
        let rotated = faraday_rotation(vec3(0.0, 0.0, 1.0), PI * 0.5) * vec3(1.0, 0.0, 0.0);
        passed = (rotated - vec3(0.0, 1.0, 0.0)).length() < 1.0e-6;
    }
    if i == 12 {
        let converted = faraday_rotation(vec3(1.0, 0.0, 0.0), PI * 0.5) * vec3(0.0, 1.0, 0.0);
        passed = (converted - vec3(0.0, 0.0, 1.0)).length() < 1.0e-6;
    }
    if i == 13 {
        let cell = polarized_cell(vec4(1.0, 1.0, 0.0, 0.0), 0.0, vec3(0.0, 0.0, 1.0), PI * 0.5);
        passed = norm4(cell - vec4(PI * 0.5, 1.0, 1.0, 0.0)) < 1.0e-6;
    }
    if i == 14 {
        let rho = vec3(2.0, 3.0, 5.0);
        let whole = polarized_cell(j, 0.7, rho, 2.0);
        let half = polarized_cell(j, 0.7, rho, 1.0);
        let composed =
            half + exp(-0.7) * vec4_f_v3(half.x, faraday_rotation(rho, 1.0) * half.yzw());
        passed = norm4(whole - composed) < 2.0e-6;
    }
    if i == 15 {
        let cell = polarized_cell(j, 3.0, vec3(1000.0, 300.0, -800.0), 20.0);
        let source = vec4_f_v2_f(1.0, 0.75 * projected_evpa(2.0, 0.0), 0.0);
        let projected = polarized_cell(source, 0.7, vec3(2.0, 3.0, 5.0), 2.0);
        let gamma = spatial_metric(flat_metric());
        let tiny = spatial_unit(vec3(1.0e-12, 0.0, 0.0), gamma);
        let huge = spatial_unit(vec3(1.0e20, 0.0, 0.0), gamma);
        let zero = spatial_unit(vec3_splat(0.0), gamma);
        passed = cell.abs().all_lt(100.0)
            && cell.x >= cell.yzw().length()
            && source.x >= source.yzw().length()
            && projected.x >= projected.yzw().length()
            && (tiny.dot(gamma * tiny) - 1.0).abs() < 1.0e-6
            && (huge.dot(gamma * huge) - 1.0).abs() < 1.0e-6
            && zero == vec3_splat(0.0);
    }
    if i == 16 || i == 17 {
        let impact = if i == 17 { 5.6 } else { 4.8 };
        let ray = trajectory(impact, cam, objects);
        let mut c = 0u32;
        while c < 4 {
            unsafe { *checks.add((24 + 4 * (i - 16) + c) as usize) = ray[c] };
            c += 1;
        }
        let expected_x = if i == 17 { 0.0 } else { 1.0 };
        passed = ray.x == expected_x && ray.y < 2.0e-4 && ray.z < 0.002 && ray.w < 1.0e-7;
    }
    if i == 18 {
        let front = faraday_rotation(vec3(0.0, 0.0, 1.0), PI * 0.5);
        let back = faraday_rotation(vec3(1.0, 0.0, 0.0), PI * 0.5);
        passed = (front * (back * vec3(0.0, 1.0, 0.0)) - vec3(0.0, 0.0, 1.0)).length() < 1.0e-6;
    }
    if i == 19 {
        let r = sqrt(1.6 * 1.6 + 0.8 * 0.8);
        let pos = vec3(r, 0.0, 0.0);
        passed = (disk_radius(pos, 0.8, false) - 1.6).abs() < 1.0e-6
            && (disk_radius(pos, -0.8, false) - 1.6).abs() < 1.0e-6
            && (disk_radius(pos, 0.8, true) - r).abs() < 1.0e-6
            && (disk_radius(pos + vec3(0.0, 7.0, 0.0), 0.8, false) - 1.6).abs() < 1.0e-6
            && disk_radius(vec3(0.0, 10.0, 0.0), 0.8, false) < 0.001;
    }
    if i == 20 {
        passed =
            (kerr_radius(vec3(0.0, 0.0, 0.0001), vec3(0.0, 0.0, 0.8)) - 0.0001).abs() < 1.0e-8;
    }
    if i == 21 {
        let first = init_ray(x, vec3(0.0, 0.0, -1.0), flat_metric(), cam);
        let second = init_ray(x, vec3(1.0, 0.0, 0.0), flat_metric(), cam);
        passed = first.p.dot(ETA * first.p) == 0.0
            && second.p.dot(ETA * second.p) == 0.0
            && first.p.x == second.p.x
            && (first.p - second.p).length() > 1.0;
    }
    if i == 22 || i == 23 {
        let binary = i == 23;
        let coarse = vacuum_ricci_tt(binary, 0.02);
        let fine = vacuum_ricci_tt(binary, 0.01);
        unsafe {
            *checks.add((32 + 2 * (i - 22)) as usize) = coarse;
            *checks.add((33 + 2 * (i - 22)) as usize) = fine;
        }
        let expected = if binary { 4.0 / 3087.0 } else { 0.0 };
        passed = (coarse - expected).abs() < 2.0e-6 && (fine - expected).abs() < 2.0e-6;
    }
    unsafe { *checks.add(i as usize) = if passed { 1.0 } else { 0.0 } };
}

#[inline(always)]
fn expected_abs(x: f32) -> f32 {
    x.abs()
}
