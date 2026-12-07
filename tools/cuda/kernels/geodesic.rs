// -- Rays, right-hand sides and step controllers ----------------------------

#[derive(Clone, Copy, Default)]
pub struct Ray {
    pub pos: Vec3,
    pub p: Vec4,
    pub screen: Vec4,
}

#[cuda_device::device]
fn init_ray(pos: Vec3, dir: Vec3, m: Metric, cam: &Camera) -> Ray {
    let gamma = spatial_metric(m);
    let forward = spatial_unit(cam.forward, gamma);
    let right = spatial_unit(cam.right - forward * forward.dot(gamma * cam.right), gamma);
    let up = spatial_unit(
        cam.up - forward * forward.dot(gamma * cam.up) - right * right.dot(gamma * cam.up),
        gamma,
    );
    let n = spatial_unit(
        dir.dot(cam.forward) * forward + dir.dot(cam.right) * right + dir.dot(cam.up) * up,
        gamma,
    );
    let lapse = inverse_sqrt(-m.inv[0][0]);
    let shift = -m.inv[0].yzw() / m.inv[0][0];
    let k = vec4_f_v3(-1.0 / lapse, n + shift / lapse);
    let screen = spatial_unit(right - n * n.dot(gamma * right), gamma);
    Ray {
        pos,
        p: m.g * k,
        screen: vec4_f_v3(0.0, screen),
    }
}

#[derive(Clone, Copy, Default)]
pub struct Derivs {
    pub pos: Vec3,
    pub p: Vec4,
    pub screen: Vec4,
}

/// Reference right-hand side from whole derivative matrices. Its arithmetic is the
/// program `CudaGeodesic.geodesic_rhs_exact_inputs` bounds; `geodesic_rhs` must agree
/// with it (`bh_test_rhs_forms`).
#[inline(always)]
fn geodesic_rhs_matrix(ray: Ray, m: MetricJet) -> Derivs {
    let k = m.m.inv * ray.p;
    let dx_k = m.dx * k;
    let dy_k = m.dy * k;
    let dz_k = m.dz * k;
    let dx_f = m.dx * ray.screen;
    let dy_f = m.dy * ray.screen;
    let dz_f = m.dz * ray.screen;
    let contracted = vec4(
        0.0,
        k.dot(dx_f),
        k.dot(dy_f),
        k.dot(dz_f),
    );
    Derivs {
        pos: k.yzw(),
        p: 0.5 * vec4(0.0, k.dot(dx_k), k.dot(dy_k), k.dot(dz_k)),
        screen: -0.5
            * (m.m.inv
                * ((k.y * dx_f + k.z * dy_f + k.w * dz_f)
                    + (ray.screen.y * dx_k + ray.screen.z * dy_k + ray.screen.w * dz_k)
                    - contracted)),
    }
}

/// Geodesic and screen-transport right-hand side (checklist P1.3). Each source adds
/// d_i g = 2 d_i h l l + 2h (d_i l l + l d_i l) with l = (1, ell); only the contractions
/// with k = g^-1 p and the screen vector f are formed, never the matrices. The sum over
/// sources is the derivative of the superposed metric, and the inverse stays generic.
#[cuda_device::device]
fn geodesic_rhs(ray: Ray, m: Metric, objects: &Objects) -> Derivs {
    let k = m.inv * ray.p;
    // k . d_i g . k, and sum_i (k^i d_i g f + f^i d_i g k) - (0, k . d_i g . f).
    let mut force = vec3_splat(0.0);
    let mut transport = vec4_splat(0.0);
    let mut i = 0i32;
    while i < objects.num_objects {
        let idx = i as usize;
        let mass = objects.mass[idx].x.max(0.0);
        if mass > 0.0 {
            let x = ray.pos - objects.pos_radius[idx].xyz();
            let s = kerr_source(x, mass, objects.spin[idx].xyz());
            source_terms(s, x, k, ray.screen, &mut force, &mut transport);
        }
        i += 1;
    }
    rhs_from_terms(k, m, force, transport)
}

#[inline(always)]
fn rhs_from_terms(k: Vec4, m: Metric, force: Vec3, transport: Vec4) -> Derivs {
    Derivs {
        pos: k.yzw(),
        p: 0.5 * vec4_f_v3(0.0, force),
        screen: -0.5 * (m.inv * transport),
    }
}

/// The gradient of the source's h.
#[inline(always)]
fn kerr_h_gradient(s: KerrSource, dr: Vec3) -> Vec3 {
    s.h * (3.0 * s.inv_r * dr - (4.0 * s.r * s.r2 * dr + 2.0 * s.ax * s.a) * s.inv_den)
}

/// The gradient of ell . v at fixed v.
#[inline(always)]
fn ell_gradient(s: KerrSource, x: Vec3, dr: Vec3, v: Vec3) -> Vec3 {
    let av = s.a.dot(v);
    let grad_n = (x.dot(v) - s.ax * av * s.inv_r2) * dr + s.r * v - v.cross(s.a)
        + (av * s.inv_r) * s.a;
    (grad_n - (2.0 * s.r * s.ell.dot(v)) * dr) * s.inv_r2_a2
}

/// `source_terms`' force alone, for paths without screen transport.
#[inline(always)]
fn source_force(s: KerrSource, x: Vec3, k: Vec4) -> Vec3 {
    let ks = k.yzw();
    let dr = kerr_radius_gradient(s, x);
    let dh = kerr_h_gradient(s, dr);
    let u = k.x + s.ell.dot(ks);
    let gk = ell_gradient(s, x, dr, ks);
    2.0 * u * u * dh + 2.0 * (2.0 * s.h) * u * gk
}

/// One source's share of `geodesic_rhs`'s contractions.
#[inline(always)]
fn source_terms(s: KerrSource, x: Vec3, k: Vec4, f: Vec4, force: &mut Vec3, transport: &mut Vec4) {
    let (ks, fs) = (k.yzw(), f.yzw());
    let dr = kerr_radius_gradient(s, x);
    let dh = kerr_h_gradient(s, dr);
    // sum_j v_j d_j ell, with n = r x - a × x + (a.x / r) a = (r² + a²) ell.
    let along = |v: Vec3| {
        let dv_r = dr.dot(v);
        let dn = dv_r * x + s.r * v - s.a.cross(v)
            + (s.a.dot(v) * s.inv_r - s.ax * dv_r * s.inv_r2) * s.a;
        (dn - s.ell * (2.0 * s.r * dv_r)) * s.inv_r2_a2
    };
    let gradient = |v: Vec3| ell_gradient(s, x, dr, v);
    let u = k.x + s.ell.dot(ks);
    let w = f.x + s.ell.dot(fs);
    let (dk_l, df_l) = (along(ks), along(fs));
    let (gk, gf) = (gradient(ks), gradient(fs));
    let h2 = 2.0 * s.h;
    *force += 2.0 * u * u * dh + 2.0 * h2 * u * gk;
    let on_l = 2.0 * (w * dh.dot(ks) + u * dh.dot(fs) + s.h * (fs.dot(dk_l) + ks.dot(df_l)));
    let spatial = on_l * s.ell + h2 * (w * dk_l + u * df_l)
        - (2.0 * u * w * dh + h2 * (w * gk + u * gf));
    *transport += vec4_f_v3(on_l, spatial);
}

#[inline(always)]
fn rk_state(ray: Ray, d: Derivs, h: f32) -> Ray {
    Ray {
        pos: ray.pos + h * d.pos,
        p: ray.p + h * d.p,
        screen: ray.screen + h * d.screen,
    }
}

#[derive(Clone, Copy, Default)]
pub struct RayStep {
    pub ray: Ray,
    pub valid: bool,
}

#[inline(always)]
fn ray_valid(ray: Ray, m: Metric) -> bool {
    m.valid
        && m.clearance > 0.0
        && ray.pos.abs().all_lt(1.0e8)
        && ray.p.abs().all_lt(1.0e8)
        && ray.screen.abs().all_lt(1.0e8)
}

#[cuda_device::device]
fn ray_endpoint_valid(ray: Ray, objects: &Objects) -> bool {
    ray_valid(ray, scene_metric(ray.pos, objects))
}

#[inline(always)]
fn ray_rhs(ray: Ray, m: Metric, gauged: bool, objects: &Objects) -> Derivs {
    gauge(geodesic_rhs(ray, m, objects), m.inv * ray.p, gauged)
}

#[inline(always)]
fn gauge(d: Derivs, k: Vec4, gauged: bool) -> Derivs {
    let mut result = d;
    if gauged {
        if k.x.abs() > 1.0e-20 {
            result.screen -= k * (result.screen.x / k.x);
            result.screen.x = 0.0;
        }
    }
    result
}

#[cuda_device::device]
fn rk4_stages(ray: Ray, h: f32, k1: Derivs, gauged: bool, objects: &Objects) -> Option<Ray> {
    let r2 = rk_state(ray, k1, 0.5 * h);
    let m2 = scene_metric(r2.pos, objects);
    if !ray_valid(r2, m2) {
        return None;
    }
    let k2 = ray_rhs(r2, m2, gauged, objects);
    let r3 = rk_state(ray, k2, 0.5 * h);
    let m3 = scene_metric(r3.pos, objects);
    if !ray_valid(r3, m3) {
        return None;
    }
    let k3 = ray_rhs(r3, m3, gauged, objects);
    let r4 = rk_state(ray, k3, h);
    let m4 = scene_metric(r4.pos, objects);
    if !ray_valid(r4, m4) {
        return None;
    }
    let k4 = ray_rhs(r4, m4, gauged, objects);
    Some(rk_state(
        ray,
        Derivs {
            pos: k1.pos + 2.0 * k2.pos + 2.0 * k3.pos + k4.pos,
            p: k1.p + 2.0 * k2.p + 2.0 * k3.p + k4.p,
            screen: k1.screen + 2.0 * k2.screen + 2.0 * k3.screen + k4.screen,
        },
        h / 6.0,
    ))
}

#[inline(always)]
fn step_ray(ray: Ray, h: f32, m: Metric, objects: &Objects) -> RayStep {
    if ray_valid(ray, m)
        && let Some(next) = rk4_stages(ray, h, ray_rhs(ray, m, false, objects), false, objects)
    {
        return RayStep {
            ray: next,
            valid: ray_endpoint_valid(next, objects),
        };
    }
    RayStep { ray, valid: false }
}

#[inline(always)]
fn relative_difference(a: Vec4, b: Vec4) -> f32 {
    let d = (a - b).abs() / vec4_splat(1.0).max(a.abs().max(b.abs()));
    d.x.max(d.y).max(d.z.max(d.w))
}

#[derive(Clone, Copy, Default)]
pub struct AdaptiveStep {
    pub ray: Ray,
    pub h: f32,
    pub error: f32,
    pub accepted: bool,
    /// d/dλ of the state at the start and end of an accepted Dormand–Prince step, for
    /// Hermite dense output; zero from the other controllers.
    pub rates: [Derivs; 2],
}

#[cuda_device::device]
fn advance_ray_gauge(
    ray: Ray,
    requested_h: f32,
    m: &mut Metric,
    gauged: bool,
    objects: &Objects,
) -> AdaptiveStep {
    advance_ray_counting::<false>(ray, requested_h, m, gauged, objects, &mut 0)
}

#[inline(always)]
fn advance_ray_counting<const DIAGNOSTICS: bool>(
    ray: Ray,
    requested_h: f32,
    m: &mut Metric,
    gauged: bool,
    objects: &Objects,
    rejected: &mut u32,
) -> AdaptiveStep {
    if !(requested_h > 0.0 && requested_h < 1.0e8 && ray_valid(ray, *m)) {
        return AdaptiveStep {
            ray,
            h: 0.0,
            error: 1.0e30,
            accepted: false,
            rates: [Derivs::default(); 2],
        };
    }
    // The coarse step, the first half step and every retry start from the same state.
    let initial_rhs = ray_rhs(ray, *m, gauged, objects);
    let mut next_h = requested_h;
    for retry in 0..12 {
        let h = next_h;
        next_h = 0.5 * h;
        let Some(coarse) = rk4_stages(ray, h, initial_rhs, gauged, objects) else {
            continue;
        };
        if !ray_endpoint_valid(coarse, objects) {
            continue;
        }
        let Some(half) = rk4_stages(ray, next_h, initial_rhs, gauged, objects) else {
            continue;
        };
        let half_metric = scene_metric(half.pos, objects);
        if !ray_valid(half, half_metric) {
            continue;
        }
        let half_rhs = ray_rhs(half, half_metric, gauged, objects);
        let Some(fine) = rk4_stages(half, next_h, half_rhs, gauged, objects) else {
            continue;
        };
        let metric = scene_metric(fine.pos, objects);
        if !ray_valid(fine, metric) {
            continue;
        }
        let error = relative_difference(vec4_v3_f(coarse.pos, 0.0), vec4_v3_f(fine.pos, 0.0))
            .max(
                relative_difference(coarse.p, fine.p)
                    .max(relative_difference(coarse.screen, fine.screen)),
            )
            / 15.0;
        let null_error = fine.p.dot(metric.inv * fine.p).abs() / fine.p.dot(fine.p).max(1.0e-10);
        if error <= STEP_TOLERANCE
            && null_error < 2.0e-4
            && (fine.pos.x != ray.pos.x || fine.pos.y != ray.pos.y || fine.pos.z != ray.pos.z)
        {
            if DIAGNOSTICS {
                *rejected += retry;
            }
            *m = metric;
            return AdaptiveStep {
                ray: fine,
                h,
                error,
                accepted: true,
                rates: [Derivs::default(); 2],
            };
        }
    }
    if DIAGNOSTICS {
        *rejected += 12;
    }
    AdaptiveStep {
        ray,
        h: 0.0,
        error: 1.0e30,
        accepted: false,
        rates: [Derivs::default(); 2],
    }
}

#[inline(always)]
fn add_derivs(a: Derivs, w: f32, k: Derivs) -> Derivs {
    Derivs {
        pos: a.pos + w * k.pos,
        p: a.p + w * k.p,
        screen: a.screen + w * k.screen,
    }
}

#[inline(always)]
fn scale_derivs(w: f32, k: Derivs) -> Derivs {
    Derivs {
        pos: w * k.pos,
        p: w * k.p,
        screen: w * k.screen,
    }
}

/// The metric at `r` and, when the ray is valid there, its right-hand side. With one or
/// two holes each source is computed once for both (checklist P1.3); the metric is
/// built in `scene_metric`'s order, so it is the same bits.
#[cuda_device::device]
fn metric_and_rhs(r: Ray, gauged: bool, objects: &Objects) -> (Metric, Option<Derivs>) {
    if objects.num_objects <= 2 {
        let slot = |i: usize| {
            let live = objects.num_objects > i as i32 && objects.mass[i].x > 0.0;
            let x = r.pos - objects.pos_radius[i].xyz();
            let s = if live {
                kerr_source(x, objects.mass[i].x, objects.spin[i].xyz())
            } else {
                KerrSource::default()
            };
            (live, x, s)
        };
        let (live0, x0, s0) = slot(0);
        let (live1, x1, s1) = slot(1);
        let mut m = flat_metric();
        if live0 {
            m = add_kerr_source(m, s0);
        }
        if live1 {
            m = add_kerr_source(m, s1);
        }
        if !ray_valid(r, m) {
            return (m, None);
        }
        let k = m.inv * r.p;
        let (mut force, mut transport) = (vec3_splat(0.0), vec4_splat(0.0));
        if live0 {
            source_terms(s0, x0, k, r.screen, &mut force, &mut transport);
        }
        if live1 {
            source_terms(s1, x1, k, r.screen, &mut force, &mut transport);
        }
        return (m, Some(gauge(rhs_from_terms(k, m, force, transport), k, gauged)));
    }
    let m = scene_metric(r.pos, objects);
    if !ray_valid(r, m) {
        return (m, None);
    }
    (m, Some(ray_rhs(r, m, gauged, objects)))
}

/// Render paths (checklist P1.2). `SINGLE`: exactly one source. `SINGLE_SCALAR`: one
/// source and thermal intensity alone, which never reads the screen vector, so it is
/// not transported and the step error omits it.
const GENERIC: u8 = 0;
const SINGLE: u8 = 1;
const SINGLE_SCALAR: u8 = 2;

/// `metric_and_rhs` for exactly one source: the operations of its two-slot path with
/// slot 1 empty, so the same bits, without slot 1's live state.
#[cuda_device::device]
fn metric_and_rhs_one(r: Ray, gauged: bool, objects: &Objects) -> (Metric, Option<Derivs>) {
    single_metric_and_rhs::<false>(r, gauged, objects)
}

/// `metric_and_rhs_one` without screen transport: the screen derivative is zero.
#[cuda_device::device]
fn metric_and_rhs_scalar(r: Ray, objects: &Objects) -> (Metric, Option<Derivs>) {
    single_metric_and_rhs::<true>(r, false, objects)
}

#[inline(always)]
fn single_metric_and_rhs<const SCALAR: bool>(r: Ray, gauged: bool, objects: &Objects) -> (Metric, Option<Derivs>) {
    let live = objects.mass[0].x > 0.0;
    let x = r.pos - objects.pos_radius[0].xyz();
    let s = if live {
        kerr_source(x, objects.mass[0].x, objects.spin[0].xyz())
    } else {
        KerrSource::default()
    };
    let mut m = flat_metric();
    if live {
        m = add_kerr_source(m, s);
    }
    if !ray_valid(r, m) {
        return (m, None);
    }
    let k = m.inv * r.p;
    if SCALAR {
        let force = if live { source_force(s, x, k) } else { vec3_splat(0.0) };
        return (m, Some(scalar_rhs(k, force)));
    }
    let (mut force, mut transport) = (vec3_splat(0.0), vec4_splat(0.0));
    if live {
        source_terms(s, x, k, r.screen, &mut force, &mut transport);
    }
    (m, Some(gauge(rhs_from_terms(k, m, force, transport), k, gauged)))
}

#[inline(always)]
fn scalar_rhs(k: Vec4, force: Vec3) -> Derivs {
    Derivs {
        pos: k.yzw(),
        p: 0.5 * vec4_f_v3(0.0, force),
        screen: vec4_splat(0.0),
    }
}

#[inline(always)]
fn stage_metric_and_rhs<const PATH: u8>(r: Ray, gauged: bool, objects: &Objects) -> (Metric, Option<Derivs>) {
    match PATH {
        SINGLE => metric_and_rhs_one(r, gauged, objects),
        SINGLE_SCALAR => metric_and_rhs_scalar(r, objects),
        _ => metric_and_rhs(r, gauged, objects),
    }
}

/// The right-hand side at a ray whose metric `m` is already known.
#[inline(always)]
fn first_stage<const PATH: u8>(ray: Ray, m: Metric, gauged: bool, objects: &Objects) -> Derivs {
    if PATH == SINGLE_SCALAR {
        let k = m.inv * ray.p;
        let mass = objects.mass[0].x.max(0.0);
        let force = if mass > 0.0 {
            let x = ray.pos - objects.pos_radius[0].xyz();
            source_force(kerr_source(x, mass, objects.spin[0].xyz()), x, k)
        } else {
            vec3_splat(0.0)
        };
        return scalar_rhs(k, force);
    }
    ray_rhs(ray, m, gauged, objects)
}

#[inline(always)]
fn dp_stage<const PATH: u8>(ray: Ray, d: Derivs, h: f32, gauged: bool, objects: &Objects) -> Option<Derivs> {
    stage_metric_and_rhs::<PATH>(rk_state(ray, d, h), gauged, objects).1
}

#[inline(always)]
fn relative_size(e: Vec4, y: Vec4) -> f32 {
    let d = e.abs() / vec4_splat(1.0).max(y.abs());
    d.x.max(d.y).max(d.z.max(d.w))
}

/// Dormand–Prince 5(4) tableau: stage rows, fifth-order weights over k1–k6 and error
/// weights (fifth minus fourth order) over k1–k7. `verification/BlackHole/DormandPrince.lean`
/// proves the order conditions; `tests/dormand_prince_tableau.rs` checks these literals
/// against it.
const DP_A: [[f32; 5]; 5] = [
    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0],
    [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0],
    [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0],
];
const DP_B: [f32; 6] = [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0];
const DP_E: [f32; 7] = [
    71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0,
];

/// The renderer's controller (checklist P1.1/P1.1b): embedded Dormand–Prince 5(4), advancing the fifth-order
/// solution. Six metric evaluations per first-try step against eleven for step doubling.
/// No FSAL: callers rewrite `screen` between steps, and the endpoint metric is reused anyway.
#[inline(always)]
fn advance_ray_dp45<const DIAGNOSTICS: bool, const PATH: u8>(
    ray: Ray,
    requested_h: f32,
    m: &mut Metric,
    gauged: bool,
    objects: &Objects,
    rejected: &mut u32,
) -> AdaptiveStep {
    if !(requested_h > 0.0 && requested_h < 1.0e8 && ray_valid(ray, *m)) {
        return AdaptiveStep {
            ray,
            h: 0.0,
            error: 1.0e30,
            accepted: false,
            rates: [Derivs::default(); 2],
        };
    }
    let k1 = first_stage::<PATH>(ray, *m, gauged, objects);
    let mut next_h = requested_h;
    for retry in 0..12 {
        let h = next_h;
        next_h = 0.5 * h;
        let Some(k2) = dp_stage::<PATH>(ray, scale_derivs(DP_A[0][0], k1), h, gauged, objects) else {
            continue;
        };
        let d = add_derivs(scale_derivs(DP_A[1][0], k1), DP_A[1][1], k2);
        let Some(k3) = dp_stage::<PATH>(ray, d, h, gauged, objects) else {
            continue;
        };
        let d = add_derivs(
            add_derivs(scale_derivs(DP_A[2][0], k1), DP_A[2][1], k2),
            DP_A[2][2],
            k3,
        );
        let Some(k4) = dp_stage::<PATH>(ray, d, h, gauged, objects) else {
            continue;
        };
        let d = add_derivs(
            add_derivs(
                add_derivs(scale_derivs(DP_A[3][0], k1), DP_A[3][1], k2),
                DP_A[3][2],
                k3,
            ),
            DP_A[3][3],
            k4,
        );
        let Some(k5) = dp_stage::<PATH>(ray, d, h, gauged, objects) else {
            continue;
        };
        let d = add_derivs(
            add_derivs(
                add_derivs(
                    add_derivs(scale_derivs(DP_A[4][0], k1), DP_A[4][1], k2),
                    DP_A[4][2],
                    k3,
                ),
                DP_A[4][3],
                k4,
            ),
            DP_A[4][4],
            k5,
        );
        let Some(k6) = dp_stage::<PATH>(ray, d, h, gauged, objects) else {
            continue;
        };
        let d = add_derivs(
            add_derivs(
                add_derivs(
                    add_derivs(scale_derivs(DP_B[0], k1), DP_B[2], k3),
                    DP_B[3],
                    k4,
                ),
                DP_B[4],
                k5,
            ),
            DP_B[5],
            k6,
        );
        let next = rk_state(ray, d, h);
        let (metric, k7) = stage_metric_and_rhs::<PATH>(next, gauged, objects);
        let Some(k7) = k7 else {
            continue;
        };
        // Difference between the fifth- and fourth-order solutions, formed directly
        // from the stages so it is not lost to binary32 rounding of the two states.
        let e = scale_derivs(
            h,
            add_derivs(
                add_derivs(
                    add_derivs(
                        add_derivs(
                            add_derivs(scale_derivs(DP_E[0], k1), DP_E[2], k3),
                            DP_E[3],
                            k4,
                        ),
                        DP_E[4],
                        k5,
                    ),
                    DP_E[5],
                    k6,
                ),
                DP_E[6],
                k7,
            ),
        );
        let error = relative_size(vec4_v3_f(e.pos, 0.0), vec4_v3_f(next.pos, 0.0))
            .max(relative_size(e.p, next.p).max(relative_size(e.screen, next.screen)));
        let null_error = next.p.dot(metric.inv * next.p).abs() / next.p.dot(next.p).max(1.0e-10);
        if error <= STEP_TOLERANCE
            && null_error < 2.0e-4
            && (next.pos.x != ray.pos.x || next.pos.y != ray.pos.y || next.pos.z != ray.pos.z)
        {
            if DIAGNOSTICS {
                *rejected += retry;
            }
            *m = metric;
            return AdaptiveStep {
                ray: next,
                h,
                error,
                accepted: true,
                rates: [k1, k7],
            };
        }
    }
    if DIAGNOSTICS {
        *rejected += 12;
    }
    AdaptiveStep {
        ray,
        h: 0.0,
        error: 1.0e30,
        accepted: false,
        rates: [Derivs::default(); 2],
    }
}

/// Angle between two positions as seen from the origin.
#[inline(always)]
fn swept_angle(a: Vec3, b: Vec3) -> f32 {
    atan2_arith(a.cross(b).length(), a.dot(b))
}

/// Unresolved band (checklist P1.6): a ray that has swept more than this angle around
/// the origin ends unresolved rather than captured or escaped. Near the photon sphere
/// the winding grows like -ln|margin|, where margin = (E² - V_max)/E², so the band is
/// about |margin| < 6e-5 for escapes and 1.5e-5 for captures, whatever the controller.
/// In the Schwarzschild classification test, every wrong answer from either controller
/// at step factors 0.11-0.13 had swept at least 16.1 rad: e^2.1 ≈ 8 times inside the band.
/// shortcut: winding is measured about the origin, the hole in the single-source scenes
/// it was validated on; binaries get no calibrated band.
const UNRESOLVED_WINDING: f32 = 14.0;

#[inline(always)]
fn advance_ray(ray: Ray, requested_h: f32, mut m: Metric, objects: &Objects) -> AdaptiveStep {
    advance_ray_gauge(ray, requested_h, &mut m, false, objects)
}

#[cuda_device::device]
fn screen_frame(ray: Ray, m: Metric) -> Mat3 {
    screen_frame_at(ray, m.g, m.inv)
}

#[inline(always)]
fn screen_frame_at(ray: Ray, g: Mat4, inv: Mat4) -> Mat3 {
    let k = inv * ray.p;
    let shift = -inv[0].yzw() * (1.0 / inv[0][0]);
    let gamma = mat3(g[1].yzw(), g[2].yzw(), g[3].yzw());
    let n = spatial_unit(k.yzw() + shift * k.x, gamma);
    let f = ray.screen.yzw() - k.yzw() * (ray.screen.x / k.x);
    let e1 = spatial_unit(f - n * n.dot(gamma * f), gamma);
    let e2 = spatial_unit((gamma * n).cross(gamma * e1), gamma);
    mat3(e1, e2, n)
}
