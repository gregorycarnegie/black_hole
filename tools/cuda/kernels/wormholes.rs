// -- Wormhole kernels ---------------------------------------------------------

#[cuda_device::kernel]
pub unsafe fn bh_wormhole(
    out_image: *mut Vec4, cam: *const Camera,
    near_sky: *const Vec4, far_sky: *const Vec4,
    width: u32, height: u32, near_w: u32, near_h: u32, far_w: u32, far_h: u32,
    matter_time: f32, matter_enabled: u32,
) {
    let x = gid_x();
    let y = gid_y();
    if x >= width || y >= height { return; }
    let cam = unsafe { &*cam };
    let a = cam.wormhole_radius;
    let l = cam.pos.length();
    let normal = cam.pos / l;
    let u = (2.0 * (x as f32 + 0.5 + cam.jitter_x) / width as f32 - 1.0) * cam.aspect * cam.tan_half_fov;
    let v = (1.0 - 2.0 * (y as f32 + 0.5 + cam.jitter_y) / height as f32) * cam.tan_half_fov;
    let sight = (u * cam.right - v * cam.up + cam.forward).normalize();
    let p = sight.dot(normal);
    let transverse = sight - p * normal;
    let transverse_norm = transverse.length();
    let tangent = if transverse_norm > 1e-8 { transverse / transverse_norm } else { cam.right };
    // Local orthonormal camera components, not coordinate components.
    let impact = sqrt(l*l + a*a) * transverse_norm;
    let observer_time = if matter_enabled != 0 { Some(matter_time) } else { None };
    let output = match ellis::trace(l, p, impact, a, cam.max_iter, observer_time) {
        Some((state, steps, intensity)) => {
            let sc = sincos(state[2]);
            let radial = sc.y * normal + sc.x * tangent;
            let angular = -sc.x * normal + sc.y * tangent;
            // Asymptotic Cartesian velocity retains the finite-cutoff angular tail.
            let direction = (state[0] * state[1] * radial + impact * angular).normalize();
            let sky = unsafe {
                if state[0] < 0.0 { sample_skybox(direction, far_sky, far_w as i32, far_h as i32) }
                else { sample_skybox(direction, near_sky, near_w as i32, near_h as i32) }
            };
            if cam.debug_heatmap != 0 { heatmap_color(steps as f32 / cam.max_iter.max(1) as f32) }
            else { tonemap(sky + 0.2 * intensity * vec3(1.0, 0.45, 0.12)) }
        }
        None => vec3(1.0, 0.0, 1.0),
    };
    unsafe { *out_image.add((y * width + x) as usize) = vec4_v3_f(output, 1.0); }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_wormhole(cases: *const Vec4, results: *mut Vec4, count: u32) {
    let i = gid_x();
    if i >= count { return; }
    let input = unsafe { *cases.add(i as usize) };
    let rhs = ellis::rhs([input.x, input.y, 0.0], input.z, input.w);
    let ray = match ellis::trace(input.x, input.y, input.z, input.w, 10_000, None) {
        Some((s, steps, _)) => vec4(s[0], s[1], s[2], steps as f32),
        None => vec4(0.0, 0.0, 0.0, -1.0),
    };
    unsafe {
        *results.add(2 * i as usize) = vec4(rhs[0], rhs[1], rhs[2], 0.0);
        *results.add(2 * i as usize + 1) = ray;
    }
}

/// Legend of the ray-outcome view (verification/multi-throat.md), dimmed by turning points.
#[cuda_device::device]
fn outcome_color(status: u32, turns: u32) -> Vec3 {
    let color = match status {
        wormhole::ESCAPED_POSITIVE => vec3(0.2, 0.45, 1.0),
        wormhole::ESCAPED_NEGATIVE => vec3(1.0, 0.55, 0.1),
        wormhole::TRAPPED => vec3(0.1, 0.85, 0.3),
        wormhole::UNRESOLVED_CRITICAL => vec3(1.0, 0.0, 1.0),
        wormhole::UNRESOLVED_BUDGET => vec3(0.9, 0.1, 0.1),
        wormhole::UNRESOLVED_NUMERICAL => vec3(1.0, 1.0, 0.0),
        _ => vec3(1.0, 1.0, 1.0),
    };
    color / (1.0 + 0.5 * turns as f32)
}

/// Multi-throat wormhole of `src/wormhole/shared.rs`. `cam.pos` holds the unit normal n
/// of increasing l at the camera, whose signed proper radial distance is `camera_l`.
/// `flags`: bit 0 dust emission, bit 1 ray-outcome view.
#[cuda_device::kernel]
pub unsafe fn bh_multi_throat(
    out_image: *mut Vec4, cam: *const Camera, geometry: *const wormhole::Geometry,
    near_sky: *const Vec4, far_sky: *const Vec4,
    width: u32, height: u32, near_w: u32, near_h: u32, far_w: u32, far_h: u32,
    camera_l: f32, matter_time: f32, flags: u32,
) {
    let x = gid_x();
    let y = gid_y();
    if x >= width || y >= height { return; }
    let cam = unsafe { &*cam };
    let g = unsafe { &*geometry };
    let normal = cam.pos;
    let u = (2.0 * (x as f32 + 0.5 + cam.jitter_x) / width as f32 - 1.0) * cam.aspect * cam.tan_half_fov;
    let v = (1.0 - 2.0 * (y as f32 + 0.5 + cam.jitter_y) / height as f32) * cam.tan_half_fov;
    let sight = (u * cam.right - v * cam.up + cam.forward).normalize();
    // Local orthonormal components: p along increasing l, b = sqrt(Q) times the rest.
    let p = sight.dot(normal);
    let transverse = sight - p * normal;
    let transverse_norm = transverse.length();
    // A radial ray has b = 0 and keeps φ = 0, so any finite tangent will do.
    let tangent = if transverse_norm > 1e-8 { transverse / transverse_norm } else { cam.right };
    let (q, _) = g.metric(camera_l);
    let impact = sqrt(q) * transverse_norm;
    let observer_time = if flags & 1 != 0 { Some(matter_time) } else { None };
    let ray = g.trace(camera_l, p, impact, cam.max_iter, observer_time);
    let glow = 0.2 * ray.intensity * vec3(1.0, 0.45, 0.12);
    let output = if cam.debug_heatmap != 0 {
        heatmap_color(ray.steps as f32 / cam.max_iter.max(1) as f32)
    } else if flags & 2 != 0 {
        outcome_color(ray.status, ray.turns)
    } else if ray.status == wormhole::ESCAPED_POSITIVE || ray.status == wormhole::ESCAPED_NEGATIVE {
        let l = ray.state[0];
        let sc = sincos(ray.state[2]);
        let radial = sc.y * normal + sc.x * tangent;
        let angular = -sc.x * normal + sc.y * tangent;
        let (q_end, _) = g.metric(l);
        let side = if l > 0.0 { 1.0 } else { -1.0 };
        // Outward direction on the end it reached: sign(l) p n(φ) + (b/R) u(φ).
        let direction = (side * ray.state[1] * radial + impact * inverse_sqrt(q_end) * angular).normalize();
        let sky = unsafe {
            if ray.status == wormhole::ESCAPED_NEGATIVE { sample_skybox(direction, far_sky, far_w as i32, far_h as i32) }
            else { sample_skybox(direction, near_sky, near_w as i32, near_h as i32) }
        };
        tonemap(sky + glow)
    } else if ray.status == wormhole::TRAPPED {
        // No asymptotic source reaches a confined vacuum ray; dust is a finite history.
        tonemap(glow)
    } else {
        vec3(1.0, 0.0, 1.0)
    };
    unsafe { *out_image.add((y * width + x) as usize) = vec4_v3_f(output, 1.0); }
}

/// Per case (l, p, b, t): [Q' rhs, Q], [final l, p, φ, status], [steps, turns, affine,
/// intensity], [Q'/2, n(l, t), largest null residual, 0]. The end sign is that of the
/// final l. Traces carry dust at time t when `dust` != 0.
#[cuda_device::kernel]
pub unsafe fn bh_test_multi_throat(
    geometry: *const wormhole::Geometry, cases: *const Vec4, results: *mut Vec4, count: u32, dust: u32,
) {
    let i = gid_x();
    if i >= count { return; }
    let g = unsafe { &*geometry };
    let c = unsafe { *cases.add(i as usize) };
    let rhs = g.rhs([c.x, c.y, 0.0], c.z);
    let (q, half_dq) = g.metric(c.x);
    let ray = g.trace(c.x, c.y, c.z, 100_000, if dust != 0 { Some(c.w) } else { None });
    let out = 4 * i as usize;
    unsafe {
        *results.add(out) = vec4(rhs[0], rhs[1], rhs[2], q);
        *results.add(out + 1) = vec4(ray.state[0], ray.state[1], ray.state[2], ray.status as f32);
        *results.add(out + 2) = vec4(ray.steps as f32, ray.turns as f32, ray.affine, ray.intensity);
        *results.add(out + 3) = vec4(half_dq, g.dust_density(c.x, c.w, q), ray.null_error, 0.0);
    }
}

/// Rotating wormhole of `src/wormhole/rotating/shared.rs`, with the camera of
/// `bh_multi_throat`: `cam.pos` holds the unit normal n at signed distance `camera_l`.
/// The camera is the Eulerian observer, and the view is vacuum only (no dust).
/// `flags`: bit 1 ray-outcome view. The host dispatches `bh_multi_throat` when J = 0.
#[cuda_device::kernel]
pub unsafe fn bh_rotating_wormhole(
    out_image: *mut Vec4, cam: *const Camera, geometry: *const wormhole::rotating::shared::Spinning,
    near_sky: *const Vec4, far_sky: *const Vec4,
    width: u32, height: u32, near_w: u32, near_h: u32, far_w: u32, far_h: u32,
    camera_l: f32, flags: u32,
) {
    let x = gid_x();
    let y = gid_y();
    if x >= width || y >= height { return; }
    let cam = unsafe { &*cam };
    let g = unsafe { &*geometry };
    let u = (2.0 * (x as f32 + 0.5 + cam.jitter_x) / width as f32 - 1.0) * cam.aspect * cam.tan_half_fov;
    let v = (1.0 - 2.0 * (y as f32 + 0.5 + cam.jitter_y) / height as f32) * cam.tan_half_fov;
    let sight = (u * cam.right - v * cam.up + cam.forward).normalize();
    let normal = [cam.pos.x, cam.pos.y, cam.pos.z];
    let fallback = [cam.right.x, cam.right.y, cam.right.z];
    let (p, ray, tangent) = g.camera(camera_l, normal, [sight.x, sight.y, sight.z], fallback, sqrt);
    let trace = g.trace(camera_l, p, ray, cam.max_iter, sqrt);
    let output = if cam.debug_heatmap != 0 {
        heatmap_color(trace.steps as f32 / cam.max_iter.max(1) as f32)
    } else if flags & 2 != 0 {
        outcome_color(trace.status, trace.turns)
    } else if trace.status == wormhole::ESCAPED_POSITIVE || trace.status == wormhole::ESCAPED_NEGATIVE {
        let [l, p_end, chi, psi] = trace.state;
        let (q_end, _) = g.geometry.metric(l);
        let side = if l > 0.0 { 1.0 } else { -1.0 };
        let sc = sincos(chi);
        let sp = sincos(psi);
        let d = wormhole::rotating::shared::sky_direction(
            normal, tangent, g.axis, (sc.x, sc.y), (sp.x, sp.y),
            side * p_end, ray.root_k * inverse_sqrt(q_end),
        );
        let direction = vec3(d[0], d[1], d[2]).normalize();
        let sky = unsafe {
            if trace.status == wormhole::ESCAPED_NEGATIVE { sample_skybox(direction, far_sky, far_w as i32, far_h as i32) }
            else { sample_skybox(direction, near_sky, near_w as i32, near_h as i32) }
        };
        tonemap(sky)
    } else if trace.status == wormhole::TRAPPED {
        // No asymptotic source reaches a confined vacuum ray.
        vec3(0.0, 0.0, 0.0)
    } else {
        vec3(1.0, 0.0, 1.0)
    };
    unsafe { *out_image.add((y * width + x) as usize) = vec4_v3_f(output, 1.0); }
}

/// Hue of each network region, used by the outcome view and to tell regions past the
/// second apart on the two loaded skies.
#[cuda_device::device]
fn region_tint(region: u32) -> Vec3 {
    match region {
        0 => vec3(0.2, 0.45, 1.0),
        1 => vec3(1.0, 0.55, 0.1),
        2 => vec3(0.1, 0.85, 0.3),
        3 => vec3(0.75, 0.35, 1.0),
        4 => vec3(0.1, 0.9, 0.9),
        5 => vec3(1.0, 0.85, 0.2),
        6 => vec3(1.0, 0.4, 0.6),
        _ => vec3(0.6, 0.6, 0.6),
    }
}

/// Mouth network of `src/wormhole/network/shared.rs`. `cam.pos` is the camera's
/// position in region `region` with its frame, or for `region = COLLAR + pair` the unit n
/// inside that collar at coordinate `camera_s`, the frame in collar coordinates. Region 0
/// shows `near_sky`, region 1 `far_sky`, and further regions alternate between them,
/// tinted by `region_tint`. A ray that meets a marker shows its lit checkerboard
/// (`Network::marker_color`). `flags`: bit 0 collar glow seen at `glow_time`, bit 1
/// ray-outcome view.
#[cuda_device::kernel]
pub unsafe fn bh_wormhole_network(
    out_image: *mut Vec4, cam: *const Camera, network: *const wormhole::network::shared::Network,
    near_sky: *const Vec4, far_sky: *const Vec4, packed_skies: *const Vec4, sky_table: *const u32,
    width: u32, height: u32, near_w: u32, near_h: u32, far_w: u32, far_h: u32,
    region: u32, camera_s: f32, glow_time: f32, flags: u32,
) {
    use wormhole::network::shared as net;
    let x = gid_x();
    let y = gid_y();
    if x >= width || y >= height { return; }
    let cam = unsafe { &*cam };
    let network = unsafe { &*network };
    let u = (2.0 * (x as f32 + 0.5 + cam.jitter_x) / width as f32 - 1.0) * cam.aspect * cam.tan_half_fov;
    let v = (1.0 - 2.0 * (y as f32 + 0.5 + cam.jitter_y) / height as f32) * cam.tan_half_fov;
    let sight = (u * cam.right - v * cam.up + cam.forward).normalize();
    // Polarization is measured on (e1, sight × e1), e1 the screen's right in this pixel.
    let e1 = (cam.right - cam.right.dot(sight) * sight).normalize();
    let glow = if flags & 1 != 0 { net::Glow { time: glow_time, basis: [e1.x, e1.y, e1.z] } } else { net::Glow::OFF };
    let trace = network.trace(
        region, [cam.pos.x, cam.pos.y, cam.pos.z], [sight.x, sight.y, sight.z], camera_s, net::MAX_CROSSINGS,
        f32::INFINITY, glow, sqrt, |a| { let v = sincos(a); (v.x, v.y) },
    );
    let glow_color = 0.2 * trace.stokes[0] * vec3(1.0, 0.45, 0.12);
    let marker = if trace.status == net::HIT {
        let c = network.marker_color(trace.marker, trace.position, sqrt);
        vec3(c[0], c[1], c[2])
    } else {
        vec3(0.0, 0.0, 0.0)
    };
    let output = if cam.debug_heatmap != 0 {
        // Collar RK4 steps; thin-shell crossings cost none.
        heatmap_color((trace.steps as f32 / 2000.0).min(1.0))
    } else if flags & 2 != 0 {
        match trace.status {
            net::ESCAPED => region_tint(trace.region) / (1.0 + 0.5 * trace.crossings as f32),
            net::UNRESOLVED_EVENT => vec3(1.0, 0.0, 1.0),
            net::UNRESOLVED_CROSSINGS => vec3(0.9, 0.1, 0.1),
            net::UNRESOLVED_CRITICAL => vec3(0.8, 0.3, 1.0),
            net::UNRESOLVED_BUDGET => vec3(1.0, 0.25, 0.0),
            net::UNRESOLVED_NUMERICAL => vec3(1.0, 1.0, 0.0),
            net::TRAPPED => vec3(0.1, 0.85, 0.3),
            net::HIT => marker,
            _ => vec3(1.0, 1.0, 1.0),
        }
    } else if cam.polarization_view != 0
        && (trace.status == net::ESCAPED || trace.status == net::TRAPPED || trace.status == net::HIT)
    {
        // Only the glow is polarized; a rotating collar's light carries no measured basis.
        if trace.polarized {
            polarization_color(vec4(trace.stokes[0], trace.stokes[1], trace.stokes[2], 0.0), cam)
        } else {
            vec3_splat(if trace.stokes[0] > 1.0e-8 { 0.3 } else { 0.0 })
        }
    } else if trace.status == net::TRAPPED {
        // No sky reaches a ray confined to a rotating collar; only the collar's own glow.
        tonemap(glow_color)
    } else if trace.status == net::HIT {
        tonemap(2.5 * marker + glow_color)
    } else if trace.status == net::ESCAPED {
        let d = trace.direction;
        let direction = vec3(d[0], d[1], d[2]);
        // [source | flags, pixel offset, width, height] per region; the host checks every
        // packed entry lies inside the packed buffer (`network_sky::within`).
        let r = trace.region.min(net::MAX_REGIONS as u32 - 1) as usize;
        let entry = unsafe { [*sky_table.add(4 * r), *sky_table.add(4 * r + 1), *sky_table.add(4 * r + 2), *sky_table.add(4 * r + 3)] };
        let sky = unsafe {
            match entry[0] & 3 {
                1 => sample_skybox(direction, far_sky, far_w as i32, far_h as i32),
                2 if entry[2] > 0 && entry[3] > 0 => sample_skybox(
                    direction, packed_skies.add(entry[1] as usize), entry[2] as i32, entry[3] as i32,
                ),
                _ => sample_skybox(direction, near_sky, near_w as i32, near_h as i32),
            }
        };
        // A repeated or still-loading sky is tinted by region so regions stay distinct.
        let tint = if entry[0] & 12 == 0 { vec3(1.0, 1.0, 1.0) } else { 0.5 * (region_tint(trace.region) + vec3(1.0, 1.0, 1.0)) };
        tonemap(sky * tint + glow_color)
    } else {
        vec3(1.0, 0.0, 1.0)
    };
    unsafe { *out_image.add((y * width + x) as usize) = vec4_v3_f(output, 1.0); }
}

/// Per case, from (x, y, z, region), (dx, dy, dz, s) and the glow's (e1, time) (time NaN for
/// none): [position, region], [direction, status], [distance, crossings, steps, null error],
/// [s, time, R, ω], [I, Q, U, polarized], [carried e1, 0], with R and ω of the starting collar
/// at its s (0 outside a collar). Thread 0 also echoes the descriptor after the cases:
/// [header 0..3, partner of mouth 1], [sphere of the last mouth].
#[cuda_device::kernel]
pub unsafe fn bh_test_wormhole_network(
    network: *const wormhole::network::shared::Network, cases: *const Vec4, results: *mut Vec4, count: u32,
) {
    use wormhole::network::shared as net;
    let i = gid_x();
    if i >= count { return; }
    let network = unsafe { &*network };
    let start = unsafe { *cases.add(3 * i as usize) };
    let d = unsafe { *cases.add(3 * i as usize + 1) };
    let e = unsafe { *cases.add(3 * i as usize + 2) };
    let glow = net::Glow { time: e.w, basis: [e.x, e.y, e.z] };
    let t = network.trace(
        start.w as u32, [start.x, start.y, start.z], [d.x, d.y, d.z], d.w, net::MAX_CROSSINGS, f32::INFINITY, glow, sqrt,
        |a| { let v = sincos(a); (v.x, v.y) },
    );
    // A start inside a collar also reports R and ω at its s, for the MN4 fixtures.
    let region = start.w as u32;
    let probe = if region >= net::COLLAR && region - net::COLLAR < network.mouth_count() / 2 {
        let m = &network.mouths[(2 * (region - net::COLLAR)) as usize];
        (m.radius(d.w).0, m.omega(d.w).0)
    } else {
        (0.0, 0.0)
    };
    let out = 6 * i as usize;
    unsafe {
        *results.add(out) = vec4(t.position[0], t.position[1], t.position[2], t.region as f32);
        *results.add(out + 1) = vec4(t.direction[0], t.direction[1], t.direction[2], t.status as f32);
        *results.add(out + 2) = vec4(t.distance, t.crossings as f32, t.steps as f32, t.null_error);
        *results.add(out + 3) = vec4(t.s, t.time, probe.0, probe.1);
        *results.add(out + 4) = vec4(t.stokes[0], t.stokes[1], t.stokes[2], t.polarized as u32 as f32);
        *results.add(out + 5) = vec4(t.basis[0], t.basis[1], t.basis[2], 0.0);
        if i == 0 {
            let h = network.header;
            let last = network.mouths[(h[2].max(1) - 1) as usize].sphere;
            *results.add(6 * count as usize) = vec4(h[0] as f32, h[1] as f32, h[2] as f32, network.mouths[1].ids[1] as f32);
            *results.add(6 * count as usize + 1) = vec4(last[0], last[1], last[2], last[3]);
        }
    }
}

/// Per case, from (l, p, √K, L) and (P, 0, 0, 0): [l', p', χ', ψ'], [τ', Q, Q'/2, ω],
/// [final l, p, χ, ψ], [t, status, steps, turns], [affine, null error, classify, 0].
#[cuda_device::kernel]
pub unsafe fn bh_test_rotating_wormhole(
    geometry: *const wormhole::rotating::shared::Spinning, cases: *const Vec4, results: *mut Vec4, count: u32,
) {
    let i = gid_x();
    if i >= count { return; }
    let g = unsafe { &*geometry };
    let c = unsafe { *cases.add(2 * i as usize) };
    let e = unsafe { *cases.add(2 * i as usize + 1) };
    let ray = wormhole::rotating::shared::Ray { energy: e.x, k: c.z * c.z, root_k: c.z, lz: c.w };
    let rhs = g.rhs([c.x, c.y, 0.0, 0.0, 0.0], ray, sqrt);
    let (q, half_dq, omega) = g.frame(c.x, sqrt);
    let trace = g.trace(c.x, c.y, ray, 100_000, sqrt);
    let out = 5 * i as usize;
    unsafe {
        *results.add(out) = vec4(rhs[0], rhs[1], rhs[2], rhs[3]);
        *results.add(out + 1) = vec4(rhs[4], q, half_dq, omega);
        *results.add(out + 2) = vec4(trace.state[0], trace.state[1], trace.state[2], trace.state[3]);
        *results.add(out + 3) = vec4(trace.time, trace.status as f32, trace.steps as f32, trace.turns as f32);
        *results.add(out + 4) = vec4(trace.affine, trace.null_error, g.classify(c.x, c.y, ray) as f32, 0.0);
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_test_dust(cases: *const Vec4, results: *mut Vec4, count: u32) {
    let i = gid_x();
    if i >= count { return; }
    let c = unsafe { *cases.add(i as usize) };
    let density = ellis::dust_density(c.x, c.y, c.w);
    let energy = ellis::dust_photon_energy(c.z);
    let ray = match ellis::trace(c.x, c.z, 0.0, c.w, 10_000, Some(c.y)) {
        Some((s, _, intensity)) => vec4(s[0],s[1],s[2],intensity),
        None => vec4(0.0,0.0,0.0,-1.0),
    };
    unsafe {
        *results.add(2*i as usize) = vec4(density, (c.x*c.x+c.w*c.w)*density, energy*energy, 0.0);
        *results.add(2*i as usize+1) = ray;
    }
}
