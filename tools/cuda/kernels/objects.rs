// -- Object and swarm intersection -------------------------------------------

#[derive(Clone, Copy, Default)]
pub struct ObjectHit {
    pub hit: bool,
    pub color: Vec4,
    pub center: Vec3,
    pub radius: f32,
}

#[inline(always)]
fn intersect_objects_segment(start: Vec3, end: Vec3, objects: &Objects) -> ObjectHit {
    let mut result = ObjectHit::default();
    let segment = end - start;
    let segment_len2 = segment.dot(segment).max(1.0e-12);
    let mut i = 0i32;
    while i < objects.num_objects {
        let idx = i as usize;
        let center = objects.pos_radius[idx].xyz();
        let radius = objects.pos_radius[idx].w;
        let t = clamp_f32((center - start).dot(segment) / segment_len2, 0.0, 1.0);
        let closest = start + segment * t;
        let offset = closest - center;
        if radius >= 0.0 && offset.dot(offset) <= radius * radius {
            result.hit = true;
            result.color = objects.color[idx];
            result.center = center;
            result.radius = radius;
            return result;
        }
        i += 1;
    }
    result
}

/// Time slices of the swarm BVH, in camera-relative coordinate time. Slice k
/// covers [-(k+1) W, -k W]; its boxes also cover SWARM_STEP_SPAN / 2 on each side,
/// so any step no longer than SWARM_STEP_SPAN whose midpoint lies in the slice fits.
/// Must match `SLICE_WIDTH` and `STEP_SPAN` in `src/swarm.rs`.
const SWARM_SLICE_WIDTH: f32 = 8.0;
const SWARM_STEP_SPAN: f32 = 12.0;
/// Slices the host builds; must match `SLICES` in `src/swarm.rs`.
const SWARM_SLICES: f32 = 40.0;

/// Segment `start → end`, traversed between camera-relative times `t0 → t1`.
#[derive(Clone, Copy)]
struct SwarmQuery {
    start: Vec3,
    segment: Vec3,
    t0: f32,
    t1: f32,
    near_r: f32,
    far_r: f32,
}

#[inline(always)]
fn swarm_query(start: Vec3, end: Vec3, t0: f32, t1: f32) -> SwarmQuery {
    let segment = end - start;
    let segment_len2 = segment.dot(segment).max(1.0e-12);
    let nearest = clamp_f32(-start.dot(segment) / segment_len2, 0.0, 1.0);
    SwarmQuery {
        start,
        segment,
        t0,
        t1,
        near_r: (start + nearest * segment).length(),
        far_r: start.length().max(end.length()),
    }
}

/// Tests one body. Its motion over the step is linearized and its radius padded by
/// the arc's sagitta, so the test is conservative. Keeps the earliest hit in
/// `best` (segment parameter) and its lit colour in `result`.
#[cuda_device::device]
fn swarm_body_hit(q: SwarmQuery, body: SwarmBody, best: &mut f32, result: &mut Vec4) {
    let orbit_r = body.axis_a.w;
    let omega = body.orbit.y;
    let turn = omega * (q.t1 - q.t0);
    let radius = body.axis_b.w + 0.125 * orbit_r * turn * turn;
    // Each orbit lies on a sphere of radius orbit_r and in a fixed plane; skip
    // bodies the segment cannot reach before evaluating their positions.
    if orbit_r + radius < q.near_r || orbit_r - radius > q.far_r {
        return;
    }
    let end = q.start + q.segment;
    let normal = body.axis_a.xyz().cross(body.axis_b.xyz());
    let h0 = normal.dot(q.start);
    let h1 = normal.dot(end);
    if (h0 > radius && h1 > radius) || (h0 < -radius && h1 < -radius) {
        return;
    }
    let s0 = sincos(body.orbit.x + omega * q.t0);
    let s1 = sincos(body.orbit.x + omega * q.t1);
    let c0 = orbit_r * (s0.y * body.axis_a.xyz() + s0.x * body.axis_b.xyz());
    let c1 = orbit_r * (s1.y * body.axis_a.xyz() + s1.x * body.axis_b.xyz());
    // Relative motion: |rel + s d| = radius for s in [0, 1].
    let rel = q.start - c0;
    let d = q.segment - (c1 - c0);
    let dd = d.dot(d).max(1.0e-12);
    let half_b = rel.dot(d);
    let disc = half_b * half_b - dd * (rel.dot(rel) - radius * radius);
    if disc < 0.0 {
        return;
    }
    let root = sqrt(disc);
    let entry = (-half_b - root) / dd;
    let exit = (-half_b + root) / dd;
    let s = entry.max(0.0);
    if exit >= 0.0 && entry <= 1.0 && s < *best {
        *best = s;
        let center = c0 + s * (c1 - c0);
        let normal = (rel + s * d).normalize();
        // Lit by the inner disk: the hemisphere facing the hole is bright.
        let facing = normal.dot(-center.normalize()).max(0.0);
        let light = (10.0 / orbit_r) * (10.0 / orbit_r);
        *result = vec4_v3_f(
            body.orbit.z * vec3(0.62, 0.52, 0.44) * (0.03 + 4.0 * light * facing),
            1.0,
        );
    }
}

/// Brute force over every body. Returns the lit colour of the earliest hit in xyz
/// with w = 1, or w = 0 for a miss.
#[cuda_device::device]
fn swarm_segment_hit(
    start: Vec3,
    end: Vec3,
    t0: f32,
    t1: f32,
    swarm: *const SwarmBody,
    count: u32,
) -> Vec4 {
    let q = swarm_query(start, end, t0, t1);
    let mut best = 2.0_f32;
    let mut result = vec4_splat(0.0);
    let mut i = 0u32;
    while i < count {
        swarm_body_hit(q, unsafe { *swarm.add(i as usize) }, &mut best, &mut result);
        i += 1;
    }
    result
}

/// Whether the step stays outside the shell that holds every body over its duration
/// dt: radii [inner - pad, outer + pad] with pad = spread dt^2, the largest arc
/// sagitta `swarm_body_hit` adds. See `swarm_belt` in `src/swarm.rs`.
#[inline(always)]
fn beyond_belt(q: SwarmQuery, inner: f32, outer: f32, spread: f32) -> bool {
    let pad = spread * (q.t1 - q.t0) * (q.t1 - q.t0);
    q.far_r < inner - pad || q.near_r > outer + pad
}

#[inline(always)]
fn safe_reciprocal(v: f32) -> f32 {
    if v.abs() < 1.0e-20 { 1.0e20 } else { 1.0 / v }
}

/// Whether the segment meets the box [lo, hi].
#[inline(always)]
fn segment_meets_box(q: SwarmQuery, inv: Vec3, lo: Vec3, hi: Vec3) -> bool {
    let a = (lo - q.start) * inv;
    let b = (hi - q.start) * inv;
    let near = a.x.min(b.x).max(a.y.min(b.y)).max(a.z.min(b.z)).max(0.0);
    let far = a.x.max(b.x).min(a.y.max(b.y)).min(a.z.max(b.z)).min(1.0);
    near <= far
}

/// The same result as `swarm_segment_hit`, testing only the bodies whose swept box
/// in the step's time slice meets the segment. Node i is `nodes[2i]` (box minimum,
/// then the right child or the first item) and `nodes[2i + 1]` (box maximum, then
/// 0 for an internal node or the item count); an internal node's left child follows
/// it. Steps outside the belt miss; other steps that fit no slice fall back to
/// brute force. With no slices this is plain brute force, the unfiltered reference.
#[cuda_device::device]
fn swarm_bvh_hit(
    start: Vec3,
    end: Vec3,
    t0: f32,
    t1: f32,
    swarm: *const SwarmBody,
    count: u32,
    nodes: *const Vec4,
    items: *const u32,
    roots: *const u32,
    slices: u32,
    belt: (f32, f32, f32),
) -> Vec4 {
    let q = swarm_query(start, end, t0, t1);
    if slices > 0 && beyond_belt(q, belt.0, belt.1, belt.2) {
        return vec4_splat(0.0);
    }
    let middle = -0.5 * (t0 + t1);
    let slice = (middle / SWARM_SLICE_WIDTH) as u32;
    if !(middle >= 0.0 && (t0 - t1).abs() <= SWARM_STEP_SPAN && slice < slices) {
        return swarm_segment_hit(start, end, t0, t1, swarm, count);
    }
    let inv = vec3(
        safe_reciprocal(q.segment.x),
        safe_reciprocal(q.segment.y),
        safe_reciprocal(q.segment.z),
    );
    let mut best = 2.0_f32;
    let mut result = vec4_splat(0.0);
    let mut stack = [0u32; 32];
    let mut depth = 1usize;
    stack[0] = unsafe { *roots.add(slice as usize) };
    while depth > 0 {
        depth -= 1;
        let node = stack[depth];
        let lo = unsafe { *nodes.add(2 * node as usize) };
        let hi = unsafe { *nodes.add(2 * node as usize + 1) };
        if !segment_meets_box(q, inv, lo.xyz(), hi.xyz()) {
            continue;
        }
        let link = lo.w.to_bits();
        let leaf_count = hi.w.to_bits();
        if leaf_count == 0 {
            stack[depth] = link;
            stack[depth + 1] = node + 1;
            depth += 2;
        } else {
            let mut k = 0u32;
            while k < leaf_count {
                let index = unsafe { *items.add((link + k) as usize) };
                swarm_body_hit(q, unsafe { *swarm.add(index as usize) }, &mut best, &mut result);
                k += 1;
            }
        }
    }
    result
}
