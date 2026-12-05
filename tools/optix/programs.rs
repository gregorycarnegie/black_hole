// OptiX programs for swarm segment queries, compiled by cuda-oxide alongside the
// CUDA kernels so they share `swarm_body_hit`. Intrinsics are the inline PTX calls
// that OptiX's own device headers emit.

/// Read through the SBT record data of every program. Matches `SegmentQueries`
/// in `src/compute/optix.rs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SegmentQueries {
    /// Pairs (start, t0), (end, t1).
    pub segments: *const Vec4,
    pub bodies: *const SwarmBody,
    /// Hit colour and flag, as from `bh_test_swarm_segment`.
    pub results: *mut Vec4,
    pub handle: u64,
    pub count: u32,
    /// Twice the largest padded radius: rays start this far behind each segment,
    /// outside every sphere the segment touches.
    pub backoff: f32,
}

#[inline(always)]
fn sbt_queries() -> &'static SegmentQueries {
    let pointer: u64;
    unsafe {
        cuda_device::ptx_asm!("call (%0), _optix_get_sbt_data_ptr_64, ();", out("=l") pointer);
        // The record's data holds a pointer to the shared queries.
        &**(pointer as *const *const SegmentQueries)
    }
}

#[inline(always)]
fn launch_index_x() -> u32 {
    let index: u32;
    unsafe { cuda_device::ptx_asm!("call (%0), _optix_get_launch_index_x, ();", out("=r") index) };
    index
}

#[inline(always)]
fn get_payload(slot: u32) -> u32 {
    let value: u32;
    unsafe {
        cuda_device::ptx_asm!("call (%0), _optix_get_payload, (%1);", out("=r") value, in("r") slot)
    };
    value
}

#[inline(always)]
fn set_payload(slot: u32, value: u32) {
    unsafe {
        cuda_device::ptx_asm!("call _optix_set_payload, (%0, %1);", in("r") slot, in("r") value)
    };
}

#[inline(always)]
fn primitive_index() -> u32 {
    let index: u32;
    unsafe { cuda_device::ptx_asm!("call (%0), _optix_read_primitive_idx, ();", out("=r") index) };
    index
}

/// `optixTrace` with three payload values; the third is passed in only.
#[inline(always)]
fn trace3(
    handle: u64,
    origin: Vec3,
    direction: Vec3,
    tmax: f32,
    time: f32,
    p: [u32; 3],
) -> (u32, u32) {
    let (p0, p1): (u32, u32);
    unsafe {
        cuda_device::ptx_asm!(
            "{ .reg .b32 %%z, %%t, %%m, %%f, %%o, %%s, %%n, %%c, %%d<30>; .reg .f32 %%lo;
              mov.b32 %%z, 0; mov.b32 %%t, 0; mov.b32 %%m, 255; mov.b32 %%f, 0; mov.b32 %%o, 0;
              mov.b32 %%s, 1; mov.b32 %%n, 0; mov.b32 %%c, 3; mov.f32 %%lo, 0f00000000;
              call (%0, %1, %%d0, %%d1, %%d2, %%d3, %%d4, %%d5, %%d6, %%d7, %%d8, %%d9, %%d10, %%d11,
                    %%d12, %%d13, %%d14, %%d15, %%d16, %%d17, %%d18, %%d19, %%d20, %%d21, %%d22, %%d23,
                    %%d24, %%d25, %%d26, %%d27, %%d28, %%d29),
                   _optix_trace_typed_32,
                   (%%t, %2, %3, %4, %5, %6, %7, %8, %%lo, %9, %10, %%m, %%f, %%o, %%s, %%n, %%c,
                    %11, %12, %13, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z,
                    %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z, %%z); }",
            out("=r") p0,
            out("=r") p1,
            in("l") handle,
            in("f") origin.x,
            in("f") origin.y,
            in("f") origin.z,
            in("f") direction.x,
            in("f") direction.y,
            in("f") direction.z,
            in("f") tmax,
            in("f") time,
            in("r") p[0],
            in("r") p[1],
            in("r") p[2],
        );
    }
    (p0, p1)
}

/// One straight ray per segment at the segment's mid time; the any-hit program
/// applies the exact space-time test to every candidate the hardware reports.
#[cuda_device::kernel]
pub unsafe fn __raygen__segments() {
    let q = sbt_queries();
    let i = launch_index_x();
    if i >= q.count {
        return;
    }
    let a = unsafe { *q.segments.add(2 * i as usize) };
    let b = unsafe { *q.segments.add(2 * i as usize + 1) };
    let d = b.xyz() - a.xyz();
    let length = d.length().max(1.0e-12);
    let direction = d / length;
    let (_, body) = trace3(
        q.handle,
        a.xyz() - q.backoff * direction,
        direction,
        length + q.backoff,
        0.5 * (a.w + b.w),
        [2.0_f32.to_bits(), u32::MAX, i],
    );
    let mut result = vec4_splat(0.0);
    if body != u32::MAX {
        let mut best = 2.0_f32;
        swarm_body_hit(
            swarm_query(a.xyz(), b.xyz(), a.w, b.w),
            unsafe { *q.bodies.add(body as usize) },
            &mut best,
            &mut result,
        );
    }
    unsafe { *q.results.add(i as usize) = result };
}

/// Keeps the earliest exact hit, preferring the lower body index on ties as the
/// brute-force loop does, and ignores every candidate so traversal continues.
#[cuda_device::kernel]
pub unsafe fn __anyhit__swarm() {
    let body = primitive_index();
    // optixDirectCall: cuda-oxide rejects calls through function pointers, so call
    // the address OptiX returns with an indirect PTX call of `body_hit`'s signature.
    let s: f32;
    unsafe {
        cuda_device::ptx_asm!(
            "{ .reg .b64 %%dc; .param .b32 dc_segment; .param .b32 dc_body; .param .b32 dc_s;
              call (%%dc), _optix_call_direct_callable, (%1);
              st.param.b32 [dc_segment], %2; st.param.b32 [dc_body], %3;
              dc_proto: .callprototype (.param .b32 _) _ (.param .b32 _, .param .b32 _);
              call (dc_s), %%dc, (dc_segment, dc_body), dc_proto;
              ld.param.f32 %0, [dc_s]; }",
            out("=f") s, in("r") 0u32, in("r") get_payload(2), in("r") body
        )
    };
    let best = f32::from_bits(get_payload(0));
    if s < best || (s == best && body < get_payload(1)) {
        set_payload(0, s.to_bits());
        set_payload(1, body);
    }
    unsafe { cuda_device::ptx_asm!("call _optix_ignore_intersection, ();") };
}

#[cuda_device::kernel]
pub unsafe fn __miss__none() {}

/// Direct callable 0: the exact space-time test of `segment` against `body`, as the
/// segment's parameter at the earliest hit, or infinity for none.
#[cuda_device::device(export_name = "__direct_callable__body_hit")]
pub fn body_hit(segment: u32, body: u32) -> f32 {
    let q = sbt_queries();
    let a = unsafe { *q.segments.add(2 * segment as usize) };
    let b = unsafe { *q.segments.add(2 * segment as usize + 1) };
    let mut s = 2.0_f32;
    let mut colour = vec4_splat(0.0);
    swarm_body_hit(
        swarm_query(a.xyz(), b.xyz(), a.w, b.w),
        unsafe { *q.bodies.add(body as usize) },
        &mut s,
        &mut colour,
    );
    if colour.w > 0.0 { s } else { f32::INFINITY }
}
