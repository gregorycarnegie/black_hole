// -- Host/Device ABI structs -------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Camera {
    pub pos: Vec3,
    pub _pad0: f32,
    pub right: Vec3,
    pub _pad1: f32,
    pub up: Vec3,
    pub _pad2: f32,
    pub forward: Vec3,
    pub _pad3: f32,
    pub tan_half_fov: f32,
    pub aspect: f32,
    pub moving: u32,
    pub jitter_x: f32,
    pub jitter_y: f32,
    pub debug_heatmap: u32,
    pub max_iter: u32,
    pub polarization_view: u32,
    pub frequency_ghz: f32,
    pub faraday_depth: f32,
    pub conversion_depth: f32,
    pub wormhole_radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Disk {
    pub r1: f32,
    pub r2: f32,
    pub h_thin: f32,
    pub h_hot: f32,
    pub spin: f32,
    pub horizon_r: f32,
    pub isco_r: f32,
    pub r_trunc: f32,
    pub tilt_deg: f32,
    pub r_bp: f32,
    pub twist_deg: f32,
    pub model: u32,
    pub binary_enabled: u32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Objects {
    pub num_objects: i32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
    pub pos_radius: [Vec4; 16],
    pub color: [Vec4; 16],
    pub mass: [Vec4; 16],
    pub spin: [Vec4; 16],
}

/// A massless body on a prescribed circular orbit about the origin.
/// Position at camera-relative coordinate time `t`:
/// `axis_a.w * (cos(orbit.x + orbit.y t) axis_a.xyz + sin(orbit.x + orbit.y t) axis_b.xyz)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SwarmBody {
    /// Orbital axis at phase 0, then orbit radius.
    pub axis_a: Vec4,
    /// Direction of motion at phase 0, then body radius.
    pub axis_b: Vec4,
    /// Phase at the camera time, angular velocity, albedo, unused.
    pub orbit: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SnapshotHeader {
    pub start: Vec4,
    pub spacing: Vec4,
    pub grid: Vec4,
    pub geometry: Vec4,
    pub physical: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageSeed {
    pub position: Vec4,
    pub momentum: Vec4,
    pub screen: Vec4,
    pub jones: Vec4,
}

// -- Constants ---------------------------------------------------------------

const PI: f32 = 3.141592653589793;
const SQRT3_2: f32 = 0.8660254037844386;
const SCHWARZSCHILD_RADIUS: f32 = 2.0;
const ESCAPE_R: f32 = 1600.0;
const STEP_TOLERANCE: f32 = 5.0e-8;

const ETA: Mat4 = mat4(
    vec4(-1.0, 0.0, 0.0, 0.0),
    vec4(0.0, 1.0, 0.0, 0.0),
    vec4(0.0, 0.0, 1.0, 0.0),
    vec4(0.0, 0.0, 0.0, 1.0),
);

const IDENTITY4: Mat4 = mat4(
    vec4(1.0, 0.0, 0.0, 0.0),
    vec4(0.0, 1.0, 0.0, 0.0),
    vec4(0.0, 0.0, 1.0, 0.0),
    vec4(0.0, 0.0, 0.0, 1.0),
);
