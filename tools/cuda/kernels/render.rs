// -- Black-hole render, tiling, swarm and accumulate kernels ------------------

#[cuda_device::kernel]
pub unsafe fn bh_geodesic(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
) {
    unsafe {
        render_geodesic::<false, false, GENERIC, false, _>(
            out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
            core::ptr::null_mut(), true, true, true, true, true, 0,
            gid_x(), gid_y(), no_swarm,
        );
    }
}

#[cuda_device::kernel]
pub unsafe fn bh_geodesic_full_trace(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
) {
    unsafe {
        render_geodesic::<false, false, GENERIC, false, _>(
            out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
            core::ptr::null_mut(), false, true, true, true, true, 0,
            gid_x(), gid_y(), no_swarm,
        );
    }
}

/// `bh_geodesic` for a scene with exactly one source (checklist P1.2). With `order` not
/// null, block b (row-major) renders tile `order[b]` of the grid, so the costliest tiles
/// can start first (checklist P1.5); null renders block b's own tile. With `costs` not
/// null, each tile's most iterations go to `costs` (by `red.max`, so the caller zeroes
/// it) for `bh_tile_histogram` and `bh_tile_order`. Blocks must be 32 threads wide.
// OptiX rejects a `shfl.sync` mask that is not from `activemask`; it never launches these.
#[cfg(not(feature = "optix-programs"))]
#[cuda_device::kernel]
pub unsafe fn bh_geodesic_single(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
    order: *const u32,
    costs: *mut u32,
) {
    let (tile, pix_x, pix_y) = ordered_pixel(order, width);
    let iterations = unsafe {
        render_geodesic::<false, false, SINGLE, false, _>(
            out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
            core::ptr::null_mut(), true, true, true, true, true, 0,
            pix_x, pix_y, no_swarm,
        )
    };
    record_tile_cost(costs, tile, iterations);
}

/// `bh_geodesic_single` for thermal intensity alone: no polarization view and no hot
/// flow, so `sample_plasma` never reads the screen vector (checklist P1.2).
// OptiX rejects a `shfl.sync` mask that is not from `activemask`; it never launches these.
#[cfg(not(feature = "optix-programs"))]
#[cuda_device::kernel]
pub unsafe fn bh_geodesic_scalar(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
    order: *const u32,
    costs: *mut u32,
) {
    let (tile, pix_x, pix_y) = ordered_pixel(order, width);
    let iterations = unsafe {
        render_geodesic::<false, false, SINGLE_SCALAR, false, _>(
            out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
            core::ptr::null_mut(), true, true, true, true, true, 0,
            pix_x, pix_y, no_swarm,
        )
    };
    record_tile_cost(costs, tile, iterations);
}

/// The tile block b (row-major) renders, `order[b]` (b itself when `order` is null),
/// and this thread's pixel in it.
#[cfg(not(feature = "optix-programs"))]
#[inline(always)]
fn ordered_pixel(order: *const u32, width: u32) -> (u32, u32, u32) {
    use cuda_device::thread::*;
    let tiles_x = width.div_ceil(blockDim_x());
    let block = blockIdx_y() * tiles_x + blockIdx_x();
    let tile = if order.is_null() { block } else { unsafe { *order.add(block as usize) } };
    (
        tile,
        (tile % tiles_x) * blockDim_x() + threadIdx_x(),
        (tile / tiles_x) * blockDim_y() + threadIdx_y(),
    )
}

/// Raises `costs[tile]` to the warp's most iterations, unless `costs` is null; the warp
/// is one 32-wide row of the tile.
// OptiX rejects a `shfl.sync` mask that is not from `activemask`; it never launches these.
#[cfg(not(feature = "optix-programs"))]
#[inline(always)]
fn record_tile_cost(costs: *mut u32, tile: u32, iterations: u32) {
    if costs.is_null() {
        return;
    }
    // cuda-oxide refuses `redux.sync` below sm_100a, so reduce by butterfly shuffles.
    let mut most = iterations;
    let mut lane_mask = 16u32;
    while lane_mask > 0 {
        let other: u32;
        unsafe {
            cuda_device::ptx_asm!(
                "shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",
                out("=r") other, in("r") most, in("r") lane_mask
            )
        };
        most = most.max(other);
        lane_mask >>= 1;
    }
    if cuda_device::thread::threadIdx_x() == 0 {
        atomic_max_u32(unsafe { costs.add(tile as usize) }, most);
    }
}

/// Tile cost buckets, costliest first: half octaves of iterations, the last for none.
const TILE_BUCKETS: u32 = 32;

#[inline(always)]
fn tile_bucket(cost: u32) -> u32 {
    if cost == 0 {
        return TILE_BUCKETS - 1;
    }
    let octave = 31 - cost.leading_zeros();
    // The upper half of the octave starts at 1.5 * 2^octave.
    let upper = (octave > 0 && cost >= 3 << (octave - 1)) as u32;
    (TILE_BUCKETS - 2).saturating_sub(2 * octave + upper)
}

/// Counts the tiles in each cost bucket into `histogram` (zeroed by the caller). Lean
/// proves the indexing in bounds and the counts race-free; the host must keep the
/// `launch_contract` (`TileOrder::reorder`).
#[cuda_device::launch_contract(domain = 1, block = (128, 1, 1), requires = (histogram.len() >= 32))]
#[cuda_device::verify(no_oob_idx(costs, histogram), no_data_race(histogram))]
#[cuda_device::kernel]
pub fn bh_tile_histogram(costs: &[u32], histogram: &mut [DeviceAtomicU32]) {
    let tile = (cuda_device::thread::blockIdx_x() as usize) * (cuda_device::thread::blockDim_x() as usize)
        + (cuda_device::thread::threadIdx_x() as usize);
    if tile < costs.len() {
        // `& 31` changes nothing (buckets are below 32) but gives Lean the bound.
        let bucket = (tile_bucket(costs[tile]) & (TILE_BUCKETS - 1)) as usize;
        histogram[bucket].fetch_add(1, AtomicOrdering::Relaxed);
    }
}

/// Orders the tiles costliest bucket first from `bh_tile_histogram`'s counts, using
/// `cursors` (zeroed by the caller) to place tiles within a bucket, and zeroes `costs`
/// for the next frame. Order within a bucket follows the atomics, not the tile index.
/// Lean proves the indexing in bounds, each `costs` slot written by its own thread and
/// the atomics race-free. Slots come from an atomic counter, which Lean cannot see is
/// unique, so `order` takes atomic stores.
#[cuda_device::launch_contract(
    domain = 1,
    block = (128, 1, 1),
    requires = (histogram.len() >= 32, cursors.len() >= 32, order.len() >= costs.len()),
)]
#[cuda_device::verify(
    no_oob_idx(costs, histogram, cursors, order),
    disjoint_writes(costs),
    no_data_race(cursors, order)
)]
#[cuda_device::kernel]
pub fn bh_tile_order(
    costs: &mut [u32],
    histogram: &[u32],
    cursors: &mut [DeviceAtomicU32],
    order: &mut [DeviceAtomicU32],
) {
    let tile = (cuda_device::thread::blockIdx_x() as usize) * (cuda_device::thread::blockDim_x() as usize)
        + (cuda_device::thread::threadIdx_x() as usize);
    if tile < costs.len() {
        let bucket = (tile_bucket(costs[tile]) & (TILE_BUCKETS - 1)) as usize;
        let mut start = 0u32;
        let mut b = 0usize;
        while b < bucket {
            start += histogram[b];
            b += 1;
        }
        let slot = (start + cursors[bucket].fetch_add(1, AtomicOrdering::Relaxed)) as usize;
        if slot < order.len() {
            order[slot].store(tile as u32, AtomicOrdering::Relaxed);
        }
        costs[tile] = 0;
    }
}

/// Any combination of the ray options: bit 0 the full trace instead of guarded early
/// capture, bit 1 capped steps instead of far-field steps and analytic vacuum legs
/// (checklist P1.8), bit 2 the legacy step-doubling RK4 controller
/// instead of Dormand–Prince, bit 3 the legacy coupled transfer (one midpoint cell per
/// geodesic step, the step limited by the disk) instead of decoupled transfer (checklist
/// P1.9), bits 4-7 a shift that divides the disk transfer cell length by 2^shift, bit 8
/// numerical steps instead of analytic vacuum legs, bit 9 band legs inside the disk's
/// enclosing sphere as well (checklist P1.8).
#[cuda_device::kernel]
pub unsafe fn bh_geodesic_experiments(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
    experiments: u32,
) {
    unsafe {
        // Bit 9: band legs as well, compiled only into the experiment kernels.
        if experiments & 512 != 0 {
            render_geodesic::<false, false, GENERIC, true, _>(
                out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
                core::ptr::null_mut(), experiments & 1 == 0, experiments & 2 == 0, experiments & 4 == 0,
                experiments & 8 == 0, experiments & 256 == 0, (experiments >> 4) & 15,
                gid_x(), gid_y(), no_swarm,
            );
        } else {
            render_geodesic::<false, false, GENERIC, false, _>(
                out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
                core::ptr::null_mut(), experiments & 1 == 0, experiments & 2 == 0, experiments & 4 == 0,
                experiments & 8 == 0, experiments & 256 == 0, (experiments >> 4) & 15,
                gid_x(), gid_y(), no_swarm,
            );
        }
    }
}

/// The production renderer with a swarm of moving bodies, tested by brute force.
#[cuda_device::kernel]
pub unsafe fn bh_geodesic_swarm(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
    swarm: *const SwarmBody,
    swarm_count: u32,
    bvh_nodes: *const Vec4,
    bvh_items: *const u32,
    bvh_roots: *const u32,
    bvh_slices: u32,
    belt_inner: f32,
    belt_outer: f32,
    belt_spread: f32,
    experiments: u32,
) {
    unsafe {
        render_geodesic::<false, true, GENERIC, false, _>(
            out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
            core::ptr::null_mut(), experiments & 1 == 0, experiments & 2 == 0, experiments & 4 == 0, experiments & 8 == 0, false, 0,
            gid_x(), gid_y(),
            |start, end, t0, t1, _| swarm_bvh_hit(
                start, end, t0, t1, swarm, swarm_count, bvh_nodes, bvh_items, bvh_roots, bvh_slices,
                (belt_inner, belt_outer, belt_spread),
            ),
        );
    }
}

#[inline(always)]
fn atomic_add_u32(address: *mut u32, value: u32) -> u32 {
    let address = address as u64;
    let old: u32;
    unsafe {
        cuda_device::ptx_asm!("atom.global.add.u32 %0, [%1], %2;", out("=r") old, in("l") address, in("r") value)
    };
    old
}

#[inline(always)]
fn atomic_max_u32(address: *mut u32, value: u32) {
    let address = address as u64;
    unsafe { cuda_device::ptx_asm!("red.global.max.u32 [%0], %1;", in("l") address, in("r") value) };
}

/// First pass of the OptiX swarm renderer: renders rows from `row0` as
/// `bh_geodesic_swarm` would, except that steps which may meet the belt are queued
/// instead of tested. Entry e holds
/// the step in `queue[2e..2e + 2]` as (start, t0), (end, t1), and the pixel state
/// before it in `states[3e..3e + 3]` as (rgb, transmission), stokes, (pixel,
/// iterations) bits. Steps outside the belt miss. Steps outside OptiX's time window,
/// and steps past `capacity`, are tested here by brute force; `counter` still counts
/// every queued step.
#[cuda_device::kernel]
pub unsafe fn bh_geodesic_swarm_record(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
    row0: u32,
    swarm: *const SwarmBody,
    swarm_count: u32,
    queue: *mut Vec4,
    states: *mut Vec4,
    counter: *mut u32,
    capacity: u32,
    belt_inner: f32,
    belt_outer: f32,
    belt_spread: f32,
    experiments: u32,
) {
    let (x, y) = (gid_x(), gid_y() + row0);
    let pixel = y * width + x;
    unsafe {
        render_geodesic::<false, true, GENERIC, false, _>(
            out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h,
            core::ptr::null_mut(), experiments & 1 == 0, experiments & 2 == 0, experiments & 4 == 0, experiments & 8 == 0, false, 0,
            x, y,
            |start, end, t0, t1, state| {
                if beyond_belt(swarm_query(start, end, t0, t1), belt_inner, belt_outer, belt_spread) {
                    return vec4_splat(0.0);
                }
                let middle = -0.5 * (t0 + t1);
                if !(middle >= 0.0
                    && (t0 - t1).abs() <= SWARM_STEP_SPAN
                    && middle < SWARM_SLICE_WIDTH * SWARM_SLICES)
                {
                    return swarm_segment_hit(start, end, t0, t1, swarm, swarm_count);
                }
                let slot = atomic_add_u32(counter, 1);
                if slot >= capacity {
                    return swarm_segment_hit(start, end, t0, t1, swarm, swarm_count);
                }
                let e = slot as usize;
                *queue.add(2 * e) = vec4_v3_f(start, t0);
                *queue.add(2 * e + 1) = vec4_v3_f(end, t1);
                *states.add(3 * e) = vec4_v3_f(state.rgb, state.transmission);
                *states.add(3 * e + 1) = state.stokes;
                *states.add(3 * e + 2) =
                    vec4(f32::from_bits(pixel), f32::from_bits(state.iterations), 0.0, 0.0);
                vec4_splat(0.0)
            },
        );
    }
}

/// Marks each pixel's earliest queued hit: `first[pixel]` = u32::MAX - iterations,
/// so a zeroed buffer means none.
#[cuda_device::kernel]
pub unsafe fn bh_swarm_first_hit(results: *const Vec4, states: *const Vec4, first: *mut u32, count: u32) {
    let e = gid_x() as usize;
    if e >= count as usize || unsafe { (*results.add(e)).w } <= 0.0 {
        return;
    }
    let tag = unsafe { *states.add(3 * e + 2) };
    atomic_max_u32(unsafe { first.add(tag.x.to_bits() as usize) }, u32::MAX - tag.y.to_bits());
}

/// Rewrites each pixel whose earliest swarm hit was a queued step, as
/// `render_geodesic` would have finished it there.
#[cuda_device::kernel]
pub unsafe fn bh_swarm_apply(
    out_image: *mut Vec4,
    cam: *const Camera,
    results: *const Vec4,
    states: *const Vec4,
    first: *const u32,
    count: u32,
) {
    let e = gid_x() as usize;
    if e >= count as usize {
        return;
    }
    let body = unsafe { *results.add(e) };
    let tag = unsafe { *states.add(3 * e + 2) };
    let (pixel, iterations) = (tag.x.to_bits() as usize, tag.y.to_bits());
    if body.w <= 0.0 || unsafe { *first.add(pixel) } != u32::MAX - iterations {
        return;
    }
    let lit = unsafe { *states.add(3 * e) };
    let mut stokes = unsafe { *states.add(3 * e + 1) };
    let transmission = lit.w;
    // The same arithmetic as the hit in `render_geodesic`.
    let rgb = lit.xyz() + transmission * body.xyz();
    stokes.x += transmission * body.xyz().dot(vec3(0.2126, 0.7152, 0.0722));
    unsafe { *out_image.add(pixel) = vec4_v3_f(pixel_output(rgb, stokes, iterations, &*cam), 1.0) };
}

/// Each case is two Vec4s, (start, t0) and (end, t1); the result is the hit colour and flag.
#[cuda_device::kernel]
pub unsafe fn bh_test_swarm_segment(
    cases: *const Vec4,
    swarm: *const SwarmBody,
    swarm_count: u32,
    results: *mut Vec4,
    count: u32,
) {
    let i = gid_x();
    if i >= count {
        return;
    }
    let start = unsafe { *cases.add(2 * i as usize) };
    let end = unsafe { *cases.add(2 * i as usize + 1) };
    unsafe {
        *results.add(i as usize) =
            swarm_segment_hit(start.xyz(), end.xyz(), start.w, end.w, swarm, swarm_count);
    }
}

// The profile CSV uses the same field order.
#[repr(C)]
#[derive(Default)]
pub struct RayDiagnostics {
    iterations: u32,
    steps: u32,
    rejected_attempts: u32,
    near_horizon_steps: u32,
    far_field_steps: u32,
    disk_limited_steps: u32,
    controller_limited_steps: u32,
    exit: u32,
    wide_steps: u32,
    sky_direction: [f32; 3],
    plasma_steps: u32,
    vacuum_disk_steps: u32,
    stokes: [f32; 4],
}

#[repr(u32)]
enum RayExit {
    IterationLimit,
    InvalidCamera,
    InvalidMetric,
    Horizon,
    StepRejected,
    AffineStagnation,
    ObjectHit,
    Escaped,
    Opaque,
    EarlyCapture,
    /// Captured or escaped inside the unresolved band.
    NearCritical,
}

#[cuda_device::kernel]
pub unsafe fn bh_geodesic_diagnostics(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
    diagnostics: *mut RayDiagnostics,
    experiments: u32,
) {
    unsafe {
        if experiments & 512 != 0 {
            render_geodesic::<true, false, GENERIC, true, _>(
                out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h, diagnostics,
                experiments & 1 == 0, experiments & 2 == 0, experiments & 4 == 0,
                experiments & 8 == 0, experiments & 256 == 0, (experiments >> 4) & 15,
                gid_x(), gid_y(), no_swarm,
            );
        } else {
            render_geodesic::<true, false, GENERIC, false, _>(
                out_image, cam, disk, objects, skybox, width, height, sky_w, sky_h, diagnostics,
                experiments & 1 == 0, experiments & 2 == 0, experiments & 4 == 0,
                experiments & 8 == 0, experiments & 256 == 0, (experiments >> 4) & 15,
                gid_x(), gid_y(), no_swarm,
            );
        }
    }
}

#[inline(always)]
fn advance_render_ray<const DIAGNOSTICS: bool, const PATH: u8>(
    ray: Ray, h: f32, metric: &mut Metric, objects: &Objects, stats: &mut RayDiagnostics,
    dormand_prince: bool,
) -> AdaptiveStep {
    if dormand_prince {
        advance_ray_dp45::<DIAGNOSTICS, PATH>(ray, h, metric, false, objects, &mut stats.rejected_attempts)
    } else if DIAGNOSTICS {
        advance_ray_counting::<true>(ray, h, metric, false, objects, &mut stats.rejected_attempts)
    } else {
        advance_ray_gauge(ray, h, metric, false, objects)
    }
}

/// A swarm query that never hits, for kernels without a swarm.
#[inline(always)]
fn no_swarm(_: Vec3, _: Vec3, _: f32, _: f32, _: PixelState) -> Vec4 {
    vec4_splat(0.0)
}

/// A pixel's accumulated light before a step, which a swarm hit there would end.
#[derive(Clone, Copy)]
struct PixelState {
    rgb: Vec3,
    transmission: f32,
    stokes: Vec4,
    iterations: u32,
}

/// The pixel colour for the light a ray gathered.
#[inline(always)]
fn pixel_output(rgb: Vec3, stokes: Vec4, iterations: u32, cam: &Camera) -> Vec3 {
    let mut output = tonemap(rgb);
    if cam.polarization_view != 0 {
        output = polarization_color(stokes, cam);
    }
    if cam.debug_heatmap != 0 {
        output = heatmap_color(iterations as f32 / cam.max_iter.max(1) as f32);
    }
    output
}

/// The coordinate direction of pixel (`pix_x`, `pix_y`) before the camera tetrad.
#[inline(always)]
fn pixel_direction(cam: &Camera, pix_x: u32, pix_y: u32, width: u32, height: u32) -> Vec3 {
    let u = (2.0 * (pix_x as f32 + 0.5 + cam.jitter_x) / width as f32 - 1.0)
        * cam.aspect
        * cam.tan_half_fov;
    let v = (1.0 - 2.0 * (pix_y as f32 + 0.5 + cam.jitter_y) / height as f32) * cam.tan_half_fov;
    (u * cam.right - v * cam.up + cam.forward).normalize()
}

/// The initial ray `render_geodesic` traces for pixel (`x`, `y`) of a `z`×`w` image:
/// position, momentum and screen vector, so host references can start from it.
#[cuda_device::kernel]
pub unsafe fn bh_test_pixel_ray(
    cam: *const Camera,
    objects: *const Objects,
    pixels: *const Vec4,
    results: *mut Vec4,
    count: u32,
) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let cam = unsafe { &*cam };
    let objects = unsafe { &*objects };
    let c = unsafe { *pixels.add(id as usize) };
    let dir = pixel_direction(cam, c.x as u32, c.y as u32, c.z as u32, c.w as u32);
    let ray = init_ray(cam.pos, dir, scene_metric(cam.pos, objects), cam);
    let base = (3 * id) as usize;
    unsafe {
        *results.add(base) = vec4_v3_f(ray.pos, 0.0);
        *results.add(base + 1) = ray.p;
        *results.add(base + 2) = ray.screen;
    }
}

/// Runs `inward_kerr_capture` on arbitrary states around a unit-mass Kerr hole at the
/// origin, two `Vec4` per case: (position, spin) and p. Writes 1 where it captures.
#[cuda_device::kernel]
pub unsafe fn bh_test_capture_guard(
    cases: *const Vec4,
    disk_inner: f32,
    results: *mut u32,
    count: u32,
) {
    let id = gid_x();
    if id >= count {
        return;
    }
    let base = (2 * id) as usize;
    let (head, p) = unsafe { (*cases.add(base), *cases.add(base + 1)) };
    let ray = Ray { pos: head.xyz(), p, screen: vec4(0.0, 0.0, 0.0, 0.0) };
    let metric = add_kerr(flat_metric(), ray.pos, 1.0, vec3(0.0, head.w, 0.0));
    let velocity = (metric.inv * ray.p).yzw();
    unsafe {
        *results.add(id as usize) =
            if inward_kerr_capture(ray, velocity, head.w, disk_inner) { 1 } else { 0 };
    }
}

/// The inner radius and band of the analytic leg to take from `ray`, or zero for none:
/// outside the disk's enclosing sphere (squared radius `leg_sq`) a leg to that sphere
/// or the sky, and with `BAND` inside it, beyond r = 12 and clear of the band, a leg to
/// r = 12, the band or the sky. r² >= |x|² - a², so the margins keep the Kerr–Schild
/// radius outside the sphere, and a leg that ends on the sphere going in leaves
/// |x|² - a² <= r², below them. Recomputed after the loop rather than carried in
/// registers through it.
#[inline(always)]
fn leg_bounds<const BAND: bool>(ray: Ray, metric: &Metric, spin_sq: f32, leg_sq: f32, leg_band: f32) -> (f32, f32) {
    let length_sq = ray.pos.dot(ray.pos);
    let beyond = length_sq - spin_sq;
    if !(beyond < ESCAPE_R * ESCAPE_R) {
        return (0.0, 0.0);
    }
    if beyond > 1.0001 * leg_sq {
        let outward = ray.pos.dot((metric.inv * ray.p).yzw()) > 0.0;
        if outward || beyond > 1.0201 * leg_sq {
            return (sqrt(leg_sq), 0.0);
        }
    }
    // |cos θ| >= |y| / |x| clears the band by `LEG_BAND_MARGIN`.
    if BAND && leg_band > 0.0
        && beyond > 1.0201 * (LEG_INNER_MIN * LEG_INNER_MIN) as f32
        && ray.pos.y * ray.pos.y > (LEG_BAND_MARGIN * LEG_BAND_MARGIN * leg_band * leg_band) * length_sq
    {
        return (LEG_INNER_MIN as f32, leg_band);
    }
    (0.0, 0.0)
}

/// Renders pixel (`pix_x`, `pix_y`) and returns its iterations (0 outside the image or
/// for an invalid camera). With SWARM, `swarm_hit(start, end, t0, t1, state)` tests
/// each accepted step against the swarm, as `swarm_segment_hit` does.
#[inline(always)]
unsafe fn render_geodesic<
    const DIAGNOSTICS: bool,
    const SWARM: bool,
    const PATH: u8,
    const BAND: bool,
    F: Fn(Vec3, Vec3, f32, f32, PixelState) -> Vec4,
>(
    out_image: *mut Vec4,
    cam: *const Camera,
    disk: *const Disk,
    objects: *const Objects,
    skybox: *const Vec4,
    width: u32,
    height: u32,
    sky_w: u32,
    sky_h: u32,
    diagnostics: *mut RayDiagnostics,
    early_capture: bool,
    far_field: bool,
    dormand_prince: bool,
    decoupled: bool,
    analytic_leg: bool,
    refine: u32,
    pix_x: u32,
    pix_y: u32,
    swarm_hit: F,
) -> u32 {
    if pix_x >= width || pix_y >= height {
        return 0;
    }
    let cam = unsafe { &*cam };
    let disk = unsafe { &*disk };
    let objects = unsafe { &*objects };
    let idx = (pix_y * width + pix_x) as usize;
    // Hermite dense output needs the Dormand–Prince stage rates.
    let decoupled = decoupled && dormand_prince;

    let dir = pixel_direction(cam, pix_x, pix_y, width, height);
    let mut metric = scene_metric(cam.pos, objects);
    let mut stats = RayDiagnostics::default();
    let mut exit = RayExit::IterationLimit;
    if !metric.valid || metric.clearance <= 0.0 {
        if DIAGNOSTICS {
            stats.exit = RayExit::InvalidCamera as u32;
            unsafe { *diagnostics.add(idx) = stats };
        }
        unsafe { *out_image.add(idx) = vec4(0.0, 0.0, 0.0, 1.0) };
        return 0;
    }
    let mut ray = init_ray(cam.pos, dir, metric, cam);
    let mut rgb = vec3_splat(0.0);
    let mut stokes = vec4_splat(0.0);
    let mut transmission = 1.0_f32;
    let mut foreground = faraday_rotation(vec3_splat(0.0), 0.0);
    let mut iterations = 0u32;
    let mut affine = 0.0_f32;
    let mut next_h = 1.0e8_f32;
    let mut capture_clearance = if early_capture && supports_early_capture(objects, disk) {
        capture_entry_clearance(disk.r1, disk.spin)
    } else {
        0.0
    };
    let vacuum_sq = if far_field { vacuum_radius_sq(objects, disk, 64.0) } else { f32::INFINITY };
    // Analytic vacuum legs need an isolated Kerr hole with spin along +y, and no swarm.
    // They run outside a sphere enclosing the disk, of Kerr–Schild radius at least 16
    // (the CPU twin is tested from 12).
    let leg_sq = if far_field { vacuum_radius_sq(objects, disk, 16.0) } else { f32::INFINITY };
    let hole_spin = objects.spin[0];
    let mut analytic = analytic_leg && !SWARM && leg_sq < f32::INFINITY && hole_spin.x == 0.0 && hole_spin.z == 0.0;
    let spin_sq = hole_spin.y * hole_spin.y;
    // Inside the sphere, legs end where |cos θ| falls to `leg_band`, which contains the
    // emitting slab |y - mid| < 4H when H/R <= `aspect` and the midplane is flat.
    // Thick flows fill most polar angles, so legs would rarely save steps there.
    let aspect = match disk.model {
        0 => disk.h_thin,
        1 | 2 => disk.h_thin.max(disk.h_hot),
        _ => 0.0,
    };
    let aspect = if BAND && aspect <= 0.1 { aspect } else { 0.0 };
    let leg_band = 4.0 * aspect * inverse_sqrt(1.0 + 16.0 * aspect * aspect);
    // Coordinate time relative to the camera; it decreases along the backward ray.
    let mut ray_time = 0.0_f32;
    let mut winding = 0.0_f32;
    let mut i = 0u32;
    let mut sky = false;
    loop {
        let mut pending = false;
        while i < cam.max_iter {
            iterations = i + 1;
            if analytic && leg_bounds::<BAND>(ray, &metric, spin_sq, leg_sq, leg_band).0 > 0.0 {
                // Leave the loop so the warp's lanes run the f64 leg together.
                pending = true;
                break;
            }
            if metric.clearance < 0.002 || !metric.valid {
                if DIAGNOSTICS {
                    exit = if !metric.valid {
                        RayExit::InvalidMetric
                    } else if winding > UNRESOLVED_WINDING {
                        RayExit::NearCritical
                    } else {
                        RayExit::Horizon
                    };
                }
                break;
            }
            let velocity = (metric.inv * ray.p).yzw();
            let start_dt = if SWARM { (metric.inv * ray.p).x } else { 0.0 };
            if early_capture && metric.clearance < capture_clearance {
                // A tighter interval may rule out a turn even if the first check could not.
                capture_clearance = 0.5 * metric.clearance;
                if inward_kerr_capture(ray, velocity, disk.spin, disk.r1) {
                    if DIAGNOSTICS {
                        exit = if winding > UNRESOLVED_WINDING {
                            RayExit::NearCritical
                        } else {
                            RayExit::EarlyCapture
                        };
                    }
                    break;
                }
            }
            let mut distance = clamp_f32(0.12 * metric.clearance, 0.0002, 32.0);
            let clearance_limited_distance = distance;
            let radius = disk_radius(ray.pos, disk.spin, disk.binary_enabled != 0);
            // Decoupled transfer: the length of the constant cells this step's plasma is
            // split into, or zero for one midpoint cell.
            let mut cell_length = 0.0_f32;
            if radius > disk.r1 - distance && radius < disk.r2 + distance {
                let r_clamped = radius.max(disk.r1);
                let height_d = (get_h_over_r(r_clamped, disk) * r_clamped).max(0.001);
                let mid = disk_midplane_y(radius.max(0.001), ray.pos.xz(), disk);
                let to_disk = ((ray.pos.y - mid).abs() - 4.0 * height_d).max(0.0);
                let refinement = 1.0 / (1u32 << refine) as f32;
                let cell = 0.25 * height_d * refinement;
                if !decoupled {
                    distance = distance.min(cell.max(0.5 * to_disk));
                } else if 0.5 * to_disk < distance {
                    // The coupled scheme's margin: a chord shorter than half the vertical
                    // distance `to_disk` does not reach the emitting slab, tilted or not.
                    let length = cell.min(ORBIT_CELL * r_clamped * refinement);
                    distance = distance.min((MAX_TRANSFER_CELLS as f32 * length).max(0.5 * to_disk));
                    if distance > 0.5 * to_disk {
                        cell_length = length;
                    }
                }
            }
            let near_horizon = DIAGNOSTICS && metric.clearance < 1.0;
            let speed = velocity.length().max(1.0e-6);
            let geometric_h = distance / speed;
            let ordinary_h = geometric_h.min(next_h);
            let proposed_h = if far_field {
                let far_distance = far_field_distance(ray.pos, velocity, speed, vacuum_sq);
                ordinary_h.max((far_distance / speed).min(next_h))
            } else {
                ordinary_h
            };
            let mut step = advance_render_ray::<DIAGNOSTICS, PATH>(ray, proposed_h, &mut metric, objects, &mut stats, dormand_prince);
            if far_field && proposed_h > ordinary_h
                && (!step.accepted || ray.pos.dot(step.ray.pos - ray.pos) < 0.0)
            {
                // An outward chord stays outside the sphere, including its transfer midpoint.
                if step.accepted {
                    metric = scene_metric(ray.pos, objects);
                }
                step = advance_render_ray::<DIAGNOSTICS, PATH>(ray, ordinary_h, &mut metric, objects, &mut stats, dormand_prince);
            }
            // Stop when the affine parameter can no longer advance in binary32.
            if !step.accepted || affine + step.h == affine {
                if DIAGNOSTICS {
                    exit = if step.accepted { RayExit::AffineStagnation } else { RayExit::StepRejected };
                }
                break;
            }
            let disk_limited = DIAGNOSTICS && geometric_h <= next_h
                && distance < clearance_limited_distance && step.h <= ordinary_h;
            if DIAGNOSTICS {
                stats.steps += 1;
                stats.near_horizon_steps += near_horizon as u32;
                stats.far_field_steps += (ray.pos.dot(ray.pos) >= 64.0 * 64.0) as u32;
                stats.disk_limited_steps += disk_limited as u32;
                stats.controller_limited_steps += (next_h < geometric_h) as u32;
                stats.wide_steps += (step.h > ordinary_h) as u32;
            }
            affine += step.h;
            let h = step.h;
            let next = step.ray;
            next_h = h * clamp_f32(0.9 * pow(STEP_TOLERANCE / step.error.max(1.0e-20), 0.2), 0.5, 2.0);
            let hit = intersect_objects_segment(ray.pos, next.pos, objects);
            if hit.hit {
                let intensity = hit.color.xyz().dot(vec3(0.2126, 0.7152, 0.0722));
                rgb += transmission * hit.color.xyz();
                stokes.x += transmission * intensity;
                if DIAGNOSTICS {
                    exit = RayExit::ObjectHit;
                }
                break;
            }
            if SWARM {
                // Trapezoidal dt/dλ; `metric` now holds the accepted endpoint's metric.
                let end_time = ray_time + 0.5 * h * (start_dt + (metric.inv * next.p).x);
                let state = PixelState { rgb, transmission, stokes, iterations };
                let body = swarm_hit(ray.pos, next.pos, ray_time, end_time, state);
                ray_time = end_time;
                if body.w > 0.0 {
                    rgb += transmission * body.xyz();
                    stokes.x += transmission * body.xyz().dot(vec3(0.2126, 0.7152, 0.0722));
                    if DIAGNOSTICS {
                        exit = RayExit::ObjectHit;
                    }
                    break;
                }
            }
            let cells = if cell_length > 0.0 {
                clamp_f32(-floor_f32(-h * speed / cell_length), 1.0, MAX_TRANSFER_CELLS as f32) as u32
            } else {
                1
            };
            let mut sampled = false;
            let mut cell = 0u32;
            while cell < cells {
                let middle = if decoupled {
                    hermite_ray(ray, next, step.rates, h, (cell as f32 + 0.5) / cells as f32)
                } else {
                    Ray {
                        pos: 0.5 * (ray.pos + next.pos),
                        p: 0.5 * (ray.p + next.p),
                        screen: 0.5 * (ray.screen + next.screen),
                    }
                };
                let plasma = sample_plasma(middle, objects, cam, disk);
                let ds = h / cells as f32 * plasma.energy;
                if ds > 0.0 {
                    sampled = true;
                    composite_plasma(
                        &plasma,
                        ds,
                        cam.polarization_view != 0,
                        &mut rgb,
                        &mut stokes,
                        &mut transmission,
                        &mut foreground,
                    );
                }
                cell += 1;
            }
            if DIAGNOSTICS {
                stats.plasma_steps += sampled as u32;
                stats.vacuum_disk_steps += (disk_limited && !sampled) as u32;
            }
            winding += swept_angle(ray.pos, next.pos);
            ray = next;
            if PATH != SINGLE_SCALAR {
                let frame = screen_frame(ray, metric);
                ray.screen = vec4_f_v3(0.0, frame[0]);
            }
            if ray.pos.length() > ESCAPE_R && winding > UNRESOLVED_WINDING {
                // Unresolved: no sky, as for the iteration limit; captures already add none.
                if DIAGNOSTICS {
                    exit = RayExit::NearCritical;
                }
                break;
            }
            if ray.pos.length() > ESCAPE_R {
                sky = true;
                break;
            }
            if transmission < 0.001 {
                if DIAGNOSTICS {
                    exit = RayExit::Opaque;
                }
                break;
            }
            i += 1;
        }
        if pending {
            let (leg_inner, leg_polar) = leg_bounds::<BAND>(ray, &metric, spin_sq, leg_sq, leg_band);
            let end = if BAND && leg_polar > 0.0 {
                analytic_band_leg(ray, hole_spin.y, leg_inner, leg_polar)
            } else {
                analytic_vacuum_leg(ray, hole_spin.y, leg_inner)
            };
            if !end.ok {
                // Resume the numerical trace; the guards rarely fail.
                analytic = false;
                continue;
            }
            winding += end.arc;
            ray.pos = end.pos;
            ray.p = end.p;
            metric = scene_metric(ray.pos, objects);
            if !end.escaped {
                // On the sphere going in, or at the band: trace on from there.
                next_h = 1.0e8;
                if PATH != SINGLE_SCALAR {
                    let frame = screen_frame(ray, metric);
                    ray.screen = vec4_f_v3(0.0, frame[0]);
                }
                continue;
            }
            if winding > UNRESOLVED_WINDING {
                if DIAGNOSTICS {
                    exit = RayExit::NearCritical;
                }
            } else {
                sky = true;
            }
        }
        break;
    }
    if sky {
        let direction = (metric.inv * ray.p).yzw().normalize();
        let sample = unsafe {
            sample_skybox(
                direction,
                skybox,
                sky_w as i32,
                sky_h as i32,
            )
        };
        rgb += transmission * sample;
        stokes.x += transmission * sample.dot(vec3(0.2126, 0.7152, 0.0722));
        if DIAGNOSTICS {
            exit = RayExit::Escaped;
            stats.sky_direction = [direction.x, direction.y, direction.z];
        }
    }
    let output = pixel_output(rgb, stokes, iterations, cam);
    if DIAGNOSTICS {
        stats.iterations = iterations;
        stats.exit = exit as u32;
        stats.stokes = [stokes.x, stokes.y, stokes.z, stokes.w];
        unsafe { *diagnostics.add(idx) = stats };
    }
    unsafe {
        *out_image.add(idx) = vec4_v3_f(output, 1.0);
    }
    iterations
}

#[cuda_device::kernel]
pub unsafe fn bh_accumulate(
    display: *mut u32,
    new_frame: *const Vec4,
    prev_accum: *const Vec4,
    curr_accum: *mut Vec4,
    width: u32,
    height: u32,
    frame_count: u32,
) {
    let pix_x = gid_x();
    let pix_y = gid_y();
    if pix_x >= width || pix_y >= height {
        return;
    }
    let idx = (pix_y * width + pix_x) as usize;
    let new_c = unsafe { *new_frame.add(idx) };
    let out = if frame_count == 0 {
        new_c
    } else {
        let prev = unsafe { *prev_accum.add(idx) };
        prev.mix(new_c, 0.1)
    };
    unsafe {
        *curr_accum.add(idx) = out;
        *display.add(idx) = pack_rgba8(out);
    }
}
