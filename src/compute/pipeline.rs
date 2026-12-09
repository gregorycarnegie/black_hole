use bevy::{
    ecs::system::SystemParam,
    prelude::*,
    render::{render_asset::RenderAssets, texture::GpuImage},
};
use bytemuck::Zeroable;
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use super::{
    CameraUniform, DiskConfigUniform, GeodesicImage, NetworkSkyData, ObjectsUniform,
    OtherSkyboxData, RayExperiments, SkyboxData,
    cuda::shared_cuda,
    profile::{RAY_FIELDS, RayProfile, write_ray_profile},
};
use crate::{
    simulation::{
        BINARY_DISK_INNER_RS, SCHWARZSCHILD_RADIUS, kerr_horizon_radius, kerr_isco_radius,
    },
    swarm::{GpuSwarmBody, SLICES, Swarm, SwarmTrees, TREE_SLOTS, swarm_belt, swarm_bodies},
};

// ── GPU-layout structs (repr C, bytemuck) ───────────────────────────────────

/// Matches `GpuCameraUniform` in `tools/cuda/kernels.rs` (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCameraUniform {
    pos: [f32; 3],
    _pad0: f32,
    right: [f32; 3],
    _pad1: f32,
    up: [f32; 3],
    _pad2: f32,
    forward: [f32; 3],
    _pad3: f32,
    tan_half_fov: f32,
    aspect: f32,
    moving: u32,
    jitter_x: f32,
    jitter_y: f32,
    debug_heatmap: u32,
    max_iter: u32,
    polarization_view: u32,
    frequency_ghz: f32,
    faraday_depth: f32,
    conversion_depth: f32,
    wormhole_radius: f32,
}

/// Matches `GpuDiskUniform` in `tools/cuda/kernels.rs` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuDiskUniform {
    r1: f32,     // inner emitting radius (r_g)
    r2: f32,     // outer radius (r_g)
    h_thin: f32, // H/R for thin disk component
    h_hot: f32,  // H/R for hot / thick inner component
    spin: f32,
    horizon_r: f32,
    isco_r: f32,
    r_trunc: f32,   // truncation or puff radius (r_g)
    tilt_deg: f32,  // outer disk tilt (degrees)
    r_bp: f32,      // Bardeen-Petterson alignment radius (r_g)
    twist_deg: f32, // twist per ln(r/r_bp) (degrees)
    model: u32,     // 0=ThinNT 1=TruncHot 2=Slim 3=Warped
    binary_enabled: u32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

/// Matches `GpuObjectsUniform` in `tools/cuda/kernels.rs`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuObjectsUniform {
    num_objects: i32,
    _pad: [f32; 3],
    pos_radius: [[f32; 4]; 16],
    color: [[f32; 4]; 16],
    mass: [[f32; 4]; 16],
    spin: [[f32; 4]; 16],
}

// ── Pipeline resource ────────────────────────────────────────────────────────

#[derive(Resource)]
pub struct GeodesicPipeline {
    camera_buf: CudaSlice<u8>,
    disk_buf: CudaSlice<u8>,
    objects_buf: CudaSlice<u8>,
    pub(super) geodesic_buf: CudaSlice<f32>,
    skybox_buf: CudaSlice<u8>,
    other_skybox_buf: CudaSlice<u8>,
    pub(super) width: u32,
    pub(super) height: u32,
    sky_width: u32,
    sky_height: u32,
    other_sky_width: u32,
    other_sky_height: u32,
    bound_geo_handle: Option<Handle<Image>>,
    bound_sky_handle: Option<Handle<Image>>,
    bound_other_sky_handle: Option<Handle<Image>>,
    last_objects: Option<GpuObjectsUniform>,
    last_disk: Option<GpuDiskUniform>,
    /// Multi-throat geometry descriptor, uploaded only when it changes.
    geometry_buf: CudaSlice<u8>,
    last_geometry: Option<Vec<u8>>,
    /// The rotating view's `Spinning` descriptor, uploaded when j != 0.
    spinning_buf: CudaSlice<u8>,
    last_spinning: Option<Vec<u8>>,
    /// The thin-shell network's descriptor, uploaded when it changes.
    network_buf: CudaSlice<u8>,
    last_network: Option<Vec<u8>>,
    /// The network's skies beyond near and far, packed, and the handles packed.
    sky_atlas: CudaSlice<u8>,
    bound_atlas: Vec<Option<Handle<Image>>>,
    /// Per region `[source | flags, pixel offset, width, height]` (`network_sky`).
    sky_table: CudaSlice<u32>,
    last_sky_table: Option<Vec<u32>>,
    /// Costliest-tiles-first order for the single-hole kernels (checklist P1.5).
    tile_order: Option<TileOrder>,
    swarm: SwarmDevice,
    /// RT-core swarm queries: None until RTX is first switched on, then the started
    /// renderer, or None inside if OptiX could not start.
    #[cfg(feature = "optix")]
    optix: Option<Option<super::optix::OptixRender>>,
    /// This frame's bodies when the swarm renders through OptiX; empty otherwise.
    #[cfg(feature = "optix")]
    optix_bodies: Vec<GpuSwarmBody>,
}

impl GeodesicPipeline {
    /// Whether the swarm renders through OptiX this frame, starting it on first use.
    fn use_optix(&mut self, rtx: bool) -> bool {
        #[cfg(feature = "optix")]
        return rtx
            && self
                .optix
                .get_or_insert_with(|| {
                    super::optix::OptixRender::new()
                        .inspect_err(|e| warn!("OptiX unavailable, using the software BVH: {e}"))
                        .ok()
                })
                .is_some();
        #[cfg(not(feature = "optix"))]
        {
            let _ = rtx;
            false
        }
    }
}

/// Swarm bodies and their per-slice BVHs on the device.
pub(super) struct SwarmDevice {
    bodies: CudaSlice<u8>,
    nodes: CudaSlice<u8>,
    items: CudaSlice<u8>,
    roots: CudaSlice<u8>,
    count: u32,
    /// 0 selects the brute-force path.
    slices: u32,
    /// From `swarm_belt`.
    belt: (f32, f32, f32),
    trees: SwarmTrees,
}

impl SwarmDevice {
    fn new() -> Self {
        let cuda = shared_cuda();
        Self {
            bodies: cuda.alloc_zeros::<u8>(16),
            nodes: cuda.alloc_zeros::<u8>(16),
            items: cuda.alloc_zeros::<u8>(16),
            roots: cuda.alloc_zeros::<u8>(16),
            count: 0,
            slices: 0,
            belt: (0.0, 0.0, 0.0),
            trees: SwarmTrees::default(),
        }
    }

    /// Uploads the bodies at camera `time`, with their BVHs unless `brute_force`,
    /// and returns the bodies.
    fn upload(
        &mut self,
        (count, collected): (u32, &[bool]),
        spin: f32,
        time: f64,
        brute_force: bool,
    ) -> Vec<GpuSwarmBody> {
        fn write(buffer: &mut CudaSlice<u8>, bytes: &[u8]) {
            let cuda = shared_cuda();
            if buffer.len() == bytes.len() {
                cuda.memcpy_htod(bytes, buffer);
            } else {
                *buffer = cuda.clone_htod(bytes);
            }
        }
        let mut bodies = swarm_bodies(count, spin, time);
        crate::swarm::hide_collected(&mut bodies, collected);
        write(&mut self.bodies, bytemuck::cast_slice(&bodies));
        self.count = count;
        self.slices = 0;
        self.belt = swarm_belt(&bodies);
        if !brute_force && count > 0 {
            let (roots, fresh) = self.trees.update(count, spin, time);
            let cuda = shared_cuda();
            // One fixed slot per tree, resized only with the count, which rebuilds every tree.
            let node_bytes = self.trees.nodes_per_tree * size_of::<[[f32; 4]; 2]>();
            let item_bytes = count as usize * size_of::<u32>();
            if self.nodes.len() != TREE_SLOTS * node_bytes {
                self.nodes = cuda.alloc_zeros(TREE_SLOTS * node_bytes);
            }
            if self.items.len() != TREE_SLOTS * item_bytes {
                self.items = cuda.alloc_zeros(TREE_SLOTS * item_bytes);
            }
            for (slot, tree) in fresh {
                let nodes = slot * node_bytes..(slot + 1) * node_bytes;
                let items = slot * item_bytes..(slot + 1) * item_bytes;
                cuda.memcpy_htod(
                    bytemuck::cast_slice(&tree.nodes),
                    &mut self.nodes.slice_mut(nodes),
                );
                cuda.memcpy_htod(
                    bytemuck::cast_slice(&tree.items),
                    &mut self.items.slice_mut(items),
                );
            }
            write(&mut self.roots, bytemuck::cast_slice(&roots));
            self.slices = SLICES;
        }
        bodies
    }

    fn launch(
        &self,
        output: &mut CudaSlice<f32>,
        args: (
            &CudaSlice<u8>,
            &CudaSlice<u8>,
            &CudaSlice<u8>,
            &CudaSlice<u8>,
        ),
        size: (u32, u32, u32, u32),
        experiments: u32,
        cfg: LaunchConfig,
    ) {
        let cuda = shared_cuda();
        let mut builder = cuda.stream.launch_builder(&cuda.geodesic_swarm);
        builder.arg(output);
        builder.arg(args.0);
        builder.arg(args.1);
        builder.arg(args.2);
        builder.arg(args.3);
        builder.arg(&size.0);
        builder.arg(&size.1);
        builder.arg(&size.2);
        builder.arg(&size.3);
        builder.arg(&self.bodies);
        builder.arg(&self.count);
        builder.arg(&self.nodes);
        builder.arg(&self.items);
        builder.arg(&self.roots);
        builder.arg(&self.slices);
        builder.arg(&self.belt.0);
        builder.arg(&self.belt.1);
        builder.arg(&self.belt.2);
        builder.arg(&experiments);
        unsafe {
            builder
                .launch(cfg)
                .expect("CUDA bh_geodesic_swarm kernel launch failed");
        }
    }
}

pub fn init_geodesic_pipeline(mut commands: Commands) {
    let cuda = shared_cuda();
    let camera_buf = cuda.alloc_zeros::<u8>(std::mem::size_of::<GpuCameraUniform>());
    let disk_buf = cuda.alloc_zeros::<u8>(std::mem::size_of::<GpuDiskUniform>());
    let objects_buf = cuda.alloc_zeros::<u8>(std::mem::size_of::<GpuObjectsUniform>());
    let geodesic_buf = cuda.alloc_zeros::<f32>(4);
    let skybox_buf = cuda.alloc_zeros::<u8>(16);

    commands.insert_resource(GeodesicPipeline {
        camera_buf,
        disk_buf,
        objects_buf,
        geodesic_buf,
        skybox_buf,
        other_skybox_buf: cuda.alloc_zeros::<u8>(16),
        width: 0,
        height: 0,
        sky_width: 0,
        sky_height: 0,
        other_sky_width: 0,
        other_sky_height: 0,
        bound_geo_handle: None,
        bound_sky_handle: None,
        bound_other_sky_handle: None,
        last_objects: None,
        last_disk: None,
        geometry_buf: cuda.alloc_zeros::<u8>(size_of::<black_hole::wormhole::shared::Geometry>()),
        last_geometry: None,
        spinning_buf: cuda
            .alloc_zeros::<u8>(size_of::<black_hole::wormhole::rotating::shared::Spinning>()),
        last_spinning: None,
        network_buf: cuda
            .alloc_zeros::<u8>(size_of::<black_hole::wormhole::network::shared::Network>()),
        last_network: None,
        sky_atlas: cuda.alloc_zeros::<u8>(16),
        bound_atlas: Vec::new(),
        sky_table: cuda.alloc_zeros::<u32>(4 * black_hole::wormhole::network::shared::MAX_REGIONS),
        last_sky_table: None,
        tile_order: None,
        swarm: SwarmDevice::new(),
        // Started on demand: OptiX reserves a 512 MB queue.
        #[cfg(feature = "optix")]
        optix: None,
        #[cfg(feature = "optix")]
        optix_bodies: Vec::new(),
    });
}

/// Build a GPU disk uniform from runtime parameters.
fn build_disk_uniform(cfg: &DiskConfigUniform) -> GpuDiskUniform {
    let isco_r = kerr_isco_radius(cfg.spin);
    let horizon_r = kerr_horizon_radius(cfg.spin);
    let inner_r = if cfg.binary_enabled {
        (SCHWARZSCHILD_RADIUS * BINARY_DISK_INNER_RS).max(isco_r)
    } else {
        isco_r
    };
    GpuDiskUniform {
        r1: inner_r,
        r2: SCHWARZSCHILD_RADIUS * cfg.r_outer_rs,
        h_thin: cfg.h_thin,
        h_hot: cfg.h_hot,
        spin: cfg.spin,
        horizon_r,
        isco_r,
        r_trunc: SCHWARZSCHILD_RADIUS * cfg.r_trunc_rs,
        tilt_deg: cfg.tilt_deg,
        r_bp: SCHWARZSCHILD_RADIUS * cfg.r_bp_rs,
        twist_deg: cfg.twist_deg,
        model: cfg.model,
        binary_enabled: cfg.binary_enabled as u32,
        _pad0: 0.0,
        _pad1: 0.0,
        _pad2: 0.0,
    }
}

#[derive(SystemParam)]
pub struct GeodesicSources<'w> {
    pipeline: Option<ResMut<'w, GeodesicPipeline>>,
    geodesic_image: Option<Res<'w, GeodesicImage>>,
    camera_uniform: Option<Res<'w, CameraUniform>>,
    objects_uniform: Option<Res<'w, ObjectsUniform>>,
    disk_config: Option<Res<'w, DiskConfigUniform>>,
    skybox_data: Option<Res<'w, SkyboxData>>,
    other_skybox_data: Option<Res<'w, OtherSkyboxData>>,
    network_skies: Option<Res<'w, NetworkSkyData>>,
    swarm: Option<Res<'w, Swarm>>,
    view: Option<Res<'w, crate::bridge::BridgeView>>,
}

pub fn prepare_bind_group(sources: GeodesicSources, gpu_images: Res<RenderAssets<GpuImage>>) {
    let (
        Some(mut pipeline),
        Some(geodesic_image),
        Some(camera_uniform),
        Some(objects_uniform),
        Some(disk_config),
        Some(skybox_data),
    ) = (
        sources.pipeline,
        sources.geodesic_image,
        sources.camera_uniform,
        sources.objects_uniform,
        sources.disk_config,
        sources.skybox_data,
    )
    else {
        return;
    };

    let cuda = shared_cuda();

    // Camera changes every still frame (jitter) — always write.
    let gpu_cam = GpuCameraUniform {
        pos: camera_uniform.pos.into(),
        _pad0: 0.0,
        right: camera_uniform.right.into(),
        _pad1: 0.0,
        up: camera_uniform.up.into(),
        _pad2: 0.0,
        forward: camera_uniform.forward.into(),
        _pad3: 0.0,
        tan_half_fov: camera_uniform.tan_half_fov,
        aspect: camera_uniform.aspect,
        moving: camera_uniform.moving,
        jitter_x: camera_uniform.jitter_x,
        jitter_y: camera_uniform.jitter_y,
        debug_heatmap: camera_uniform.debug_heatmap,
        max_iter: camera_uniform.max_iter,
        polarization_view: camera_uniform.polarization_view,
        frequency_ghz: camera_uniform.frequency_ghz,
        faraday_depth: camera_uniform.faraday_depth,
        conversion_depth: camera_uniform.conversion_depth,
        wormhole_radius: camera_uniform.wormhole_radius,
    };
    cuda.memcpy_htod(bytemuck::bytes_of(&gpu_cam), &mut pipeline.camera_buf);

    // Objects buffer — write only when data actually changed.
    let mut gpu_objs = GpuObjectsUniform::zeroed();
    gpu_objs.num_objects = objects_uniform.num_objects;
    gpu_objs.pos_radius = objects_uniform.pos_radius;
    gpu_objs.color = objects_uniform.color;
    gpu_objs.mass = objects_uniform.mass;
    gpu_objs.spin = objects_uniform.spin;
    if pipeline.last_objects != Some(gpu_objs) {
        cuda.memcpy_htod(bytemuck::bytes_of(&gpu_objs), &mut pipeline.objects_buf);
        pipeline.last_objects = Some(gpu_objs);
    }

    // Disk/Kerr buffer — write only when any disk parameter changed.
    let gpu_disk = build_disk_uniform(&disk_config);
    if pipeline.last_disk != Some(gpu_disk) {
        cuda.memcpy_htod(bytemuck::bytes_of(&gpu_disk), &mut pipeline.disk_buf);
        pipeline.last_disk = Some(gpu_disk);
    }

    if let Some(throats) = sources.view.as_ref().and_then(|view| view.throat_view()) {
        // The static descriptor also serves the rotating view at j = 0.
        let bytes = bytemuck::bytes_of(&throats.geometry.gpu);
        if pipeline.last_geometry.as_deref() != Some(bytes) {
            cuda.memcpy_htod(bytes, &mut pipeline.geometry_buf);
            pipeline.last_geometry = Some(bytes.to_vec());
        }
        if throats.spin != 0.0 {
            let spinning = throats.rotating().gpu;
            let bytes = bytemuck::bytes_of(&spinning);
            if pipeline.last_spinning.as_deref() != Some(bytes) {
                cuda.memcpy_htod(bytes, &mut pipeline.spinning_buf);
                pipeline.last_spinning = Some(bytes.to_vec());
            }
        }
    }

    if let Some(view) = sources
        .view
        .as_ref()
        .filter(|view| view.mode == crate::bridge::SimulationView::MouthNetwork)
    {
        let descriptor = view.network.net.render_descriptor();
        let bytes = bytemuck::bytes_of(&descriptor);
        if pipeline.last_network.as_deref() != Some(bytes) {
            cuda.memcpy_htod(bytes, &mut pipeline.network_buf);
            pipeline.last_network = Some(bytes.to_vec());
        }
    }

    // Swarm phases move every frame, so upload them whenever bodies are shown.
    pipeline.swarm.count = 0;
    #[cfg(feature = "optix")]
    pipeline.optix_bodies.clear();
    if let Some(swarm) = sources.swarm.filter(|swarm| swarm.count > 0) {
        // OptiX builds its own motion GAS, so skip the software BVH then.
        let optix = pipeline.use_optix(swarm.rtx);
        #[cfg_attr(not(feature = "optix"), allow(unused_variables))]
        let bodies = pipeline.swarm.upload(
            (swarm.count, &swarm.collected),
            disk_config.spin,
            swarm.time,
            optix,
        );
        #[cfg(feature = "optix")]
        if optix {
            pipeline.optix_bodies = bodies;
        }
    }

    // Output geodesic buffer — reallocate when handle or resolution changes.
    if let Some(gpu_image) = gpu_images.get(&geodesic_image.0) {
        let w = gpu_image.texture_descriptor.size.width;
        let h = gpu_image.texture_descriptor.size.height;
        if pipeline.bound_geo_handle.as_ref() != Some(&geodesic_image.0)
            || pipeline.width != w
            || pipeline.height != h
        {
            pipeline.geodesic_buf = cuda.alloc_zeros::<f32>((w as usize) * (h as usize) * 4);
            pipeline.width = w;
            pipeline.height = h;
            pipeline.bound_geo_handle = Some(geodesic_image.0.clone());
        }
    }

    // Skybox buffer — upload when active skybox data is ready and changed.
    if pipeline.bound_sky_handle != skybox_data.handle
        && skybox_data.width > 0
        && skybox_data.height > 0
        && !skybox_data.bytes.is_empty()
    {
        pipeline.skybox_buf = cuda.clone_htod(&skybox_data.bytes);
        pipeline.sky_width = skybox_data.width;
        pipeline.sky_height = skybox_data.height;
        pipeline.bound_sky_handle = skybox_data.handle.clone();
    }
    if let Some(data) = sources.other_skybox_data {
        let data = &data.0;
        if pipeline.bound_other_sky_handle != data.handle
            && data.width > 0
            && data.height > 0
            && !data.bytes.is_empty()
        {
            pipeline.other_skybox_buf = cuda.clone_htod(&data.bytes);
            pipeline.other_sky_width = data.width;
            pipeline.other_sky_height = data.height;
            pipeline.bound_other_sky_handle = data.handle.clone();
        }
    }
    if let Some(skies) = sources.network_skies {
        let handles: Vec<_> = skies.packed.iter().map(|d| d.handle.clone()).collect();
        if pipeline.bound_atlas != handles {
            // Copy each sky into its slice; no packed copy is made on the host.
            let total: usize = skies.packed.iter().map(|d| d.bytes.len()).sum();
            let mut atlas = cuda.alloc_zeros::<u8>(total.max(16));
            let mut at = 0;
            for sky in &skies.packed {
                let end = at + sky.bytes.len();
                cuda.memcpy_htod(&sky.bytes, &mut atlas.slice_mut(at..end));
                at = end;
            }
            pipeline.sky_atlas = atlas;
            pipeline.bound_atlas = handles;
            pipeline.last_sky_table = None;
        }
        let pixels = skies.packed.iter().map(|d| d.bytes.len() / 16).sum();
        let table: Vec<u32> = super::network_sky::within(skies.entries, pixels)
            .as_flattened()
            .to_vec();
        if pipeline.last_sky_table.as_ref() != Some(&table) {
            cuda.memcpy_htod(&table, &mut pipeline.sky_table);
            pipeline.last_sky_table = Some(table);
        }
    }
}

// ── Render graph node ────────────────────────────────────────────────────────

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; checks transmission in the production image kernel"]
fn wormhole_image_selects_the_proved_critical_impact_sky() {
    let cuda = shared_cuda();
    let orbit = crate::camera::OrbitalCamera {
        radius: 12.0,
        ..default()
    };
    let camera = GpuCameraUniform {
        pos: orbit.position().into(),
        right: orbit.right().into(),
        up: orbit.up().into(),
        forward: orbit.forward().into(),
        aspect: 4.0 / 3.0,
        tan_half_fov: orbit.tan_half_fov(),
        wormhole_radius: black_hole::ellis::THROAT_RADIUS,
        max_iter: 10_000,
        ..GpuCameraUniform::zeroed()
    };
    let cam = cuda.clone_htod(bytemuck::bytes_of(&camera));
    let near = cuda.clone_htod(&[[4.0_f32, 0.0, 0.0, 1.0]]);
    let far = cuda.clone_htod(&[[0.0_f32, 0.0, 4.0, 1.0]]);
    let (width, height) = (128_u32, 96_u32);
    let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
    let mut launch = cuda.stream.launch_builder(&cuda.wormhole);
    launch.arg(&mut output);
    launch.arg(&cam);
    launch.arg(&near);
    launch.arg(&far);
    launch.arg(&width);
    launch.arg(&height);
    launch.arg(&1_u32);
    launch.arg(&1_u32);
    launch.arg(&1_u32);
    launch.arg(&1_u32);
    launch.arg(&0.0_f32);
    launch.arg(&0_u32);
    unsafe {
        launch
            .launch(LaunchConfig {
                grid_dim: (8, 6, 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    let pixels = cuda.clone_dtoh(&output);
    let normal = orbit.position().normalize();
    for y in 0..height {
        for x in 0..width {
            let u =
                (2.0 * (x as f32 + 0.5) / width as f32 - 1.0) * camera.aspect * camera.tan_half_fov;
            let v = (1.0 - 2.0 * (y as f32 + 0.5) / height as f32) * camera.tan_half_fov;
            let sight = (u * orbit.right() - v * orbit.up() + orbit.forward()).normalize();
            let transverse = sight - sight.dot(normal) * normal;
            let impact = (12.0_f32 * 12.0 + 16.0).sqrt() * transverse.length();
            let color = &pixels[((y * width + x) * 4) as usize..][..4];
            assert!(color.iter().all(|c| c.is_finite()));
            if (impact - 4.0).abs() > 4e-4 {
                if impact < 4.0 {
                    assert!(
                        color[2] > 0.9 && color[0] == 0.0,
                        "transmitted pixel ({x},{y})={color:?}"
                    );
                } else {
                    assert!(
                        color[0] > 0.9 && color[2] == 0.0,
                        "reflected pixel ({x},{y})={color:?}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; checks the rotating image kernel against host traces"]
fn rotating_image_selects_skies_and_directions_like_the_host() {
    use black_hole::wormhole::{Profile, rotating::Rotating, shared as statics};
    let cuda = shared_cuda();
    // Labelled skies as in the multi-throat test: each channel is the sign of one
    // component of the sky direction; near end + → 4, − → 0.25, far end + → 4, − → 0.
    let (sky_w, sky_h) = (64_u32, 32_u32);
    let level = |positive: bool, far: bool| match (positive, far) {
        (true, _) => 4.0_f32,
        (false, false) => 0.25,
        (false, true) => 0.0,
    };
    let sky = |far: bool| -> Vec<[f32; 4]> {
        (0..sky_h)
            .flat_map(|j| {
                (0..sky_w).map(move |i| {
                    let phi = ((i as f32 + 0.5) / sky_w as f32 - 0.5) * std::f32::consts::TAU;
                    let theta = (j as f32 + 0.5) / sky_h as f32 * std::f32::consts::PI;
                    let d = [
                        theta.sin() * phi.cos(),
                        theta.cos(),
                        theta.sin() * phi.sin(),
                    ];
                    [
                        level(d[0] > 0.0, far),
                        level(d[1] > 0.0, far),
                        level(d[2] > 0.0, far),
                        1.0,
                    ]
                })
            })
            .collect()
    };
    let (near, far) = (cuda.clone_htod(&sky(false)), cuda.clone_htod(&sky(true)));
    let aces = |x: f32| (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    // Bilinear blending reaches half a texel (0.049 rad) past an octant edge.
    let margin = 0.08_f32.sin();
    let (width, height) = (96_u32, 72_u32);
    let normal = Vec3::new(0.6, 0.48, 0.64);
    let along = normal.cross(Vec3::Y).normalize();
    let (mut checked, mut trapped, mut both_ends, mut mismatched) = (0, 0, [0, 0], 0);
    for (profile, j) in [
        (Profile::rational(4.0, 4.0, 0.0), 0.45),
        (Profile::rational(4.0, 4.0, 4.0), -0.3),
    ] {
        let g = Rotating::new(profile.validate().unwrap(), j).unwrap();
        let geometry = cuda.clone_htod(bytemuck::bytes_of(&g.gpu));
        for (l, forward, outcomes) in [
            (12.0_f32, -normal, 0_u32),
            (12.0, -normal, 2),
            (0.0, along, 0),
            (-6.0, normal, 0),
            (2.0, along, 2),
        ] {
            let right = forward.cross(Vec3::Y).normalize();
            let up = right.cross(forward);
            let camera = GpuCameraUniform {
                pos: normal.into(),
                right: right.into(),
                up: up.into(),
                forward: forward.into(),
                aspect: 4.0 / 3.0,
                tan_half_fov: (60.0_f32.to_radians() * 0.5).tan(),
                max_iter: 100_000,
                ..GpuCameraUniform::zeroed()
            };
            let cam = cuda.clone_htod(bytemuck::bytes_of(&camera));
            let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
            let mut launch = cuda.stream.launch_builder(&cuda.rotating_wormhole);
            launch.arg(&mut output);
            launch.arg(&cam);
            launch.arg(&geometry);
            launch.arg(&near);
            launch.arg(&far);
            launch.arg(&width);
            launch.arg(&height);
            for _ in 0..2 {
                launch.arg(&sky_w);
                launch.arg(&sky_h);
            }
            launch.arg(&l);
            launch.arg(&outcomes);
            unsafe {
                launch
                    .launch(block_launch_config(width, height, (16, 16)))
                    .unwrap();
            }
            let image = cuda.clone_dtoh(&output);
            for y in 0..height {
                for x in 0..width {
                    let c = &image[((y * width + x) * 4) as usize..][..3];
                    let u = (2.0 * (x as f32 + 0.5) / width as f32 - 1.0)
                        * camera.aspect
                        * camera.tan_half_fov;
                    let v = (1.0 - 2.0 * (y as f32 + 0.5) / height as f32) * camera.tan_half_fov;
                    let sight = (u * right - v * up + forward).normalize();
                    let (trace, ray, tangent) =
                        g.trace(l, normal.into(), sight.into(), camera.max_iter);
                    let close = |rgb: [f32; 3]| (0..3).all(|i| (c[i] - rgb[i]).abs() < 2e-3);
                    let expected = match trace.status {
                        _ if outcomes != 0 => {
                            // The legend, dimmed by turning points, as `outcome_color`.
                            let base = match trace.status {
                                statics::ESCAPED_POSITIVE => [0.2, 0.45, 1.0],
                                statics::ESCAPED_NEGATIVE => [1.0, 0.55, 0.1],
                                statics::TRAPPED => [0.1, 0.85, 0.3],
                                statics::UNRESOLVED_CRITICAL => [1.0, 0.0, 1.0],
                                statics::UNRESOLVED_BUDGET => [0.9, 0.1, 0.1],
                                _ => [1.0, 1.0, 0.0],
                            };
                            Some(base.map(|x: f32| x / (1.0 + 0.5 * trace.turns as f32)))
                        }
                        statics::ESCAPED_POSITIVE | statics::ESCAPED_NEGATIVE => {
                            let far_end = trace.status == statics::ESCAPED_NEGATIVE;
                            both_ends[usize::from(far_end)] += 1;
                            let d = g.direction(&trace, ray, normal.into(), tangent);
                            // Skip directions within the blend margin of an octant edge.
                            (d.iter().all(|x| x.abs() > margin))
                                .then(|| d.map(|x| aces(level(x > 0.0, far_end))))
                        }
                        statics::TRAPPED => {
                            trapped += 1;
                            Some([0.0; 3])
                        }
                        _ => Some([1.0, 0.0, 1.0]),
                    };
                    let Some(expected) = expected else { continue };
                    checked += 1;
                    if !close(expected) {
                        mismatched += 1;
                        assert!(
                            mismatched <= 4,
                            "j={j} l={l} pixel ({x}, {y}): {c:?} vs {expected:?} (status {})",
                            trace.status
                        );
                    }
                }
            }
        }
    }
    println!(
        "{checked} pixels checked, {trapped} trapped, ends {both_ends:?}, {mismatched} mismatched"
    );
    assert!(trapped > 0 && both_ends[0] > 0 && both_ends[1] > 0);
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; checks the network image kernel against host traces"]
fn network_image_selects_region_skies_like_the_host() {
    use black_hole::wormhole::network::{scenes, shared as net};
    let cuda = shared_cuda();
    // Labelled skies as in the rotating test: near + → 4, − → 0.25; far + → 4, − → 0;
    // region 2's packed sky + → 2, − → 0.5.
    let (sky_w, sky_h) = (64_u32, 32_u32);
    let level = |positive: bool, sky: u32| match (positive, sky) {
        (true, 2) => 2.0_f32,
        (false, 2) => 0.5,
        (true, _) => 4.0,
        (false, 0) => 0.25,
        (false, _) => 0.0,
    };
    let sky = |which: u32| -> Vec<[f32; 4]> {
        (0..sky_h)
            .flat_map(|j| {
                (0..sky_w).map(move |i| {
                    let phi = ((i as f32 + 0.5) / sky_w as f32 - 0.5) * std::f32::consts::TAU;
                    let theta = (j as f32 + 0.5) / sky_h as f32 * std::f32::consts::PI;
                    let d = [
                        theta.sin() * phi.cos(),
                        theta.cos(),
                        theta.sin() * phi.sin(),
                    ];
                    [
                        level(d[0] > 0.0, which),
                        level(d[1] > 0.0, which),
                        level(d[2] > 0.0, which),
                        1.0,
                    ]
                })
            })
            .collect()
    };
    let (near, far) = (cuda.clone_htod(&sky(0)), cuda.clone_htod(&sky(1)));
    // Region 2's sky packed after 8 unused pixels; later regions repeat the near sky.
    use super::network_sky::{FAR, NEAR, PACKED, REPEAT};
    let packed = cuda.clone_htod(&[vec![[9.0_f32; 4]; 8], sky(2)].concat());
    let mut table = [[NEAR | REPEAT, 0, 0, 0]; net::MAX_REGIONS];
    table[0] = [NEAR, 0, 0, 0];
    table[1] = [FAR, 0, 0, 0];
    table[2] = [PACKED, 8, sky_w, sky_h];
    let table = cuda.clone_htod(table.as_flattened());
    let aces = |x: f32| (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    // `region_tint` in the kernel.
    let tint = |region: u32| match region {
        0 => [0.2, 0.45, 1.0],
        1 => [1.0, 0.55, 0.1],
        2 => [0.1, 0.85, 0.3],
        3 => [0.75, 0.35, 1.0],
        4 => [0.1, 0.9, 0.9],
        5 => [1.0, 0.85, 0.2],
        6 => [1.0, 0.4, 0.6],
        _ => [0.6, 0.6, 0.6],
    };
    let margin = 0.08_f32.sin();
    let (width, height) = (96_u32, 72_u32);
    let (mut checked, mut crossed, mut regions, mut mismatched) = (0, 0, [0; 3], 0);
    // Pixels with glow, and polarized or unmeasured (grey) ones in the polarization view.
    let (mut glowing, mut hued, mut grey, mut hits) = (0, 0, 0, 0);
    let glow_time = 1.5_f32;
    // (scene, flags, polarization view): the single pair and three ends with skies, the
    // cycle's outcomes. Then the smooth and rotating collars and the three collar ends, with
    // skies and outcomes, and the smooth and rotating collars' glow over the sky and in the
    // polarization-angle view. Last, with the render descriptor's markers: the single pair,
    // the smooth collar with glow, and its outcomes.
    for (index, flags, view, markers) in [
        (0, 0_u32, 0_u32, false),
        (1, 0, 0, false),
        (1, 2, 0, false),
        (3, 2, 0, false),
        (6, 0, 0, false),
        (8, 2, 0, false),
        (9, 0, 0, false),
        (10, 2, 0, false),
        (6, 1, 0, false),
        (9, 1, 0, false),
        (6, 1, 2, false),
        (9, 1, 2, false),
        (0, 0, 0, true),
        (6, 1, 0, true),
        (6, 2, 0, true),
    ] {
        let scene = &scenes()[index];
        let g = scene.validate().unwrap();
        let gpu = if markers {
            g.render_descriptor()
        } else {
            g.gpu
        };
        let network = cuda.clone_htod(bytemuck::bytes_of(&gpu));
        let forward = Vec3::from_array(scene.start.forward.map(|v| v as f32)).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let pos = Vec3::from_array(scene.start.position.map(|v| v as f32));
        let region = scene.start.region as u32;
        let camera = GpuCameraUniform {
            pos: pos.into(),
            right: right.into(),
            up: up.into(),
            forward: forward.into(),
            aspect: 4.0 / 3.0,
            tan_half_fov: (60.0_f32.to_radians() * 0.5).tan(),
            polarization_view: view,
            ..GpuCameraUniform::zeroed()
        };
        let cam = cuda.clone_htod(bytemuck::bytes_of(&camera));
        let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
        let mut launch = cuda.stream.launch_builder(&cuda.wormhole_network);
        launch.arg(&mut output);
        launch.arg(&cam);
        launch.arg(&network);
        launch.arg(&near);
        launch.arg(&far);
        launch.arg(&packed);
        launch.arg(&table);
        launch.arg(&width);
        launch.arg(&height);
        for _ in 0..2 {
            launch.arg(&sky_w);
            launch.arg(&sky_h);
        }
        launch.arg(&region);
        launch.arg(&0.0_f32);
        launch.arg(&glow_time);
        launch.arg(&flags);
        unsafe {
            launch
                .launch(block_launch_config(width, height, (16, 16)))
                .unwrap();
        }
        let image = cuda.clone_dtoh(&output);
        for y in 0..height {
            for x in 0..width {
                let c = &image[((y * width + x) * 4) as usize..][..3];
                let u = (2.0 * (x as f32 + 0.5) / width as f32 - 1.0)
                    * camera.aspect
                    * camera.tan_half_fov;
                let v = (1.0 - 2.0 * (y as f32 + 0.5) / height as f32) * camera.tan_half_fov;
                let sight = (u * right - v * up + forward).normalize();
                let e1 = (right - right.dot(sight) * sight).normalize();
                let glow = if flags & 1 != 0 {
                    net::Glow {
                        time: glow_time,
                        basis: e1.into(),
                    }
                } else {
                    net::Glow::OFF
                };
                let t = gpu.trace(
                    region,
                    pos.into(),
                    sight.into(),
                    0.0,
                    net::MAX_CROSSINGS,
                    f32::INFINITY,
                    glow,
                    f32::sqrt,
                    f32::sin_cos,
                );
                let [i0, q, u_] = t.stokes;
                let glow_color = [1.0, 0.45, 0.12].map(|c| 0.2 * i0 * c);
                let marker = if t.status == net::HIT {
                    hits += 1;
                    gpu.marker_color(t.marker, t.position, f32::sqrt)
                } else {
                    [0.0; 3]
                };
                glowing += usize::from(i0 > 1e-3);
                let expected = match t.status {
                    _ if flags & 2 != 0 => Some(match t.status {
                        net::ESCAPED => {
                            tint(t.region).map(|x| x / (1.0 + 0.5 * t.crossings as f32))
                        }
                        net::UNRESOLVED_EVENT => [1.0, 0.0, 1.0],
                        net::UNRESOLVED_CROSSINGS => [0.9, 0.1, 0.1],
                        net::UNRESOLVED_CRITICAL => [0.8, 0.3, 1.0],
                        net::UNRESOLVED_BUDGET => [1.0, 0.25, 0.0],
                        net::UNRESOLVED_NUMERICAL => [1.0, 1.0, 0.0],
                        net::TRAPPED => [0.1, 0.85, 0.3],
                        net::HIT => marker,
                        _ => [1.0; 3],
                    }),
                    // `polarization_color` with view 2 (angle as hue), grey if unmeasured.
                    net::ESCAPED | net::TRAPPED if view != 0 => Some(if i0 <= 1e-8 {
                        [0.0; 3]
                    } else if !t.polarized {
                        grey += 1;
                        [0.3; 3]
                    } else {
                        let pol = [(q / i0).clamp(-1.0, 1.0), (u_ / i0).clamp(-1.0, 1.0)];
                        let rho = pol[0].hypot(pol[1]);
                        if rho == 0.0 {
                            [0.0; 3]
                        } else {
                            hued += usize::from(rho > 0.05);
                            let (x, y) = (pol[0] / rho, pol[1] / rho);
                            let root3 = 3.0_f32.sqrt() / 2.0;
                            [x, -0.5 * x + root3 * y, -0.5 * x - root3 * y]
                                .map(|h| (0.5 + 0.5 * h) * rho.min(1.0))
                        }
                    }),
                    net::ESCAPED => {
                        crossed += usize::from(t.crossings > 0);
                        regions[(t.region as usize).min(2)] += 1;
                        let (which, shade) = if t.region < 3 {
                            (t.region, [1.0; 3])
                        } else {
                            (0, tint(t.region).map(|x| 0.5 * (x + 1.0)))
                        };
                        let d = t.direction;
                        (d.iter().all(|x| x.abs() > margin)).then(|| {
                            [0, 1, 2]
                                .map(|i| aces(level(d[i] > 0.0, which) * shade[i] + glow_color[i]))
                        })
                    }
                    net::TRAPPED => Some(glow_color.map(aces)),
                    net::HIT => Some([0, 1, 2].map(|i| aces(2.5 * marker[i] + glow_color[i]))),
                    _ => Some([1.0, 0.0, 1.0]),
                };
                let Some(expected) = expected else { continue };
                checked += 1;
                if !(0..3).all(|i| (c[i] - expected[i]).abs() < 2e-3) {
                    mismatched += 1;
                    assert!(
                        mismatched <= 4,
                        "{} flags {flags} pixel ({x}, {y}): {c:?} vs {expected:?} (status {}, region {})",
                        scene.name,
                        t.status,
                        t.region
                    );
                }
            }
        }
    }
    println!(
        "{checked} pixels checked, {crossed} crossed, regions {regions:?}, {mismatched} mismatched; glow in {glowing}, {hued} polarized, {grey} unmeasured, {hits} on markers"
    );
    assert!(hits > 500);
    assert!(crossed > 0 && regions.iter().all(|&n| n > 0));
    assert!(glowing > 1000 && hued > 100 && grey > 100);
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; checks the multi-throat image kernel against the allowed set"]
fn multi_throat_image_selects_skies_by_the_asymptotic_end() {
    let cuda = shared_cuda();
    let g = black_hole::wormhole::Profile::rational(4.0, 4.0, 4.0)
        .validate()
        .unwrap();
    let geometry = cuda.clone_htod(bytemuck::bytes_of(&g.gpu));
    // Labelled equirectangular skies: each channel is the sign of one component of the
    // sky direction, so a reversed or mirrored direction changes the colour. Near end:
    // + → 4, − → 0.25; far end: + → 4, − → 0. Octant edges fall on texel edges.
    let (sky_w, sky_h) = (64_u32, 32_u32);
    let level = |positive: bool, far: bool| match (positive, far) {
        (true, _) => 4.0,
        (false, false) => 0.25,
        (false, true) => 0.0,
    };
    let sky = |far: bool| -> Vec<[f32; 4]> {
        (0..sky_h)
            .flat_map(|j| {
                (0..sky_w).map(move |i| {
                    let phi = ((i as f32 + 0.5) / sky_w as f32 - 0.5) * std::f32::consts::TAU;
                    let theta = (j as f32 + 0.5) / sky_h as f32 * std::f32::consts::PI;
                    let d = [
                        theta.sin() * phi.cos(),
                        theta.cos(),
                        theta.sin() * phi.sin(),
                    ];
                    [
                        level(d[0] > 0.0, far),
                        level(d[1] > 0.0, far),
                        level(d[2] > 0.0, far),
                        1.0,
                    ]
                })
            })
            .collect()
    };
    let near = cuda.clone_htod(&sky(false));
    let far = cuda.clone_htod(&sky(true));
    let aces = |x: f64| (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    // Bilinear blending reaches half a texel (0.049 rad) past an octant edge.
    let margin = 0.08_f64.sin();
    let (width, height) = (128_u32, 96_u32);
    let normal = crate::camera::OrbitalCamera::default()
        .position()
        .normalize();
    let dark = |c: &[f32]| c[..3].iter().all(|&x| x < 1e-3);
    let near_rgb = |rgb: [f32; 3]| move |c: &[f32]| (0..3).all(|i| (c[i] - rgb[i]).abs() < 1e-3);
    // From the cavity or a throat, look along the equator: in the cavity its edge holds
    // the trapped rays, and on a throat both ends are in view.
    let along = normal.cross(Vec3::Y).normalize();
    let mut labelled = 0;
    let mut octants = std::collections::HashSet::new();
    // (camera l, forward, outcome view)
    for (l, forward, outcomes) in [
        (12.0_f32, -normal, 0),
        (-12.0, normal, 0),
        (0.0, along, 0),
        (0.0, along, 2),
        (4.0, along, 0),
        (-4.0, along, 0),
        (4.5, along, 0),
        (-4.5, along, 0),
    ] {
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let camera = GpuCameraUniform {
            pos: normal.into(),
            right: right.into(),
            up: up.into(),
            forward: forward.into(),
            aspect: 4.0 / 3.0,
            tan_half_fov: (60.0_f32.to_radians() * 0.5).tan(),
            max_iter: 10_000,
            ..GpuCameraUniform::zeroed()
        };
        let cam = cuda.clone_htod(bytemuck::bytes_of(&camera));
        let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
        let mut launch = cuda.stream.launch_builder(&cuda.multi_throat);
        launch.arg(&mut output);
        launch.arg(&cam);
        launch.arg(&geometry);
        launch.arg(&near);
        launch.arg(&far);
        launch.arg(&width);
        launch.arg(&height);
        for _ in 0..2 {
            launch.arg(&sky_w);
            launch.arg(&sky_h);
        }
        launch.arg(&l);
        launch.arg(&0.0_f32);
        launch.arg(&outcomes);
        unsafe {
            launch
                .launch(block_launch_config(width, height, (16, 16)))
                .unwrap();
        }
        let pixels = cuda.clone_dtoh(&output);
        let mut counts = [0; 3];
        for y in 0..height {
            for x in 0..width {
                let u = (2.0 * (x as f32 + 0.5) / width as f32 - 1.0)
                    * camera.aspect
                    * camera.tan_half_fov;
                let v = (1.0 - 2.0 * (y as f32 + 0.5) / height as f32) * camera.tan_half_fov;
                let sight = (u * right - v * up + forward).normalize();
                let p = sight.dot(normal);
                let b2 = g.profile.q(l as f64) * (sight - p * normal).length_squared() as f64;
                let color = &pixels[((y * width + x) * 4) as usize..][..4];
                assert!(color.iter().all(|c| c.is_finite()));
                if (b2 / 64.0 - 1.0).abs() < 1e-3 {
                    continue;
                }
                let crosses = b2 < 64.0;
                // Below the throat impact the ray leaves along its radial direction;
                // above it an exterior ray reflects back to its own end, and a cavity
                // ray is trapped.
                let end = if crosses {
                    Some(p > 0.0)
                } else if l.abs() > 4.0 {
                    Some(l > 0.0)
                } else {
                    None
                };
                let ok = match (end, outcomes) {
                    (Some(positive), 0) => {
                        // Sky direction from the host trace and sign(l) p n(φ) + (b/R) u(φ).
                        let transverse = sight - p * normal;
                        let tangent = if transverse.length() > 1e-8 {
                            transverse.normalize()
                        } else {
                            right
                        };
                        let (q, _) = g.gpu.metric(l);
                        let impact = q.sqrt() * transverse.length();
                        let ray = g.gpu.trace(l, p, impact, camera.max_iter, None);
                        let [l_end, p_end, phi] = ray.state.map(f64::from);
                        let (sin, cos) = phi.sin_cos();
                        let (n, t) = (normal.as_dvec3(), tangent.as_dvec3());
                        let side = l_end.signum();
                        let d = (side * p_end * (cos * n + sin * t)
                            + f64::from(impact) / g.profile.q(l_end).sqrt() * (cos * t - sin * n))
                            .normalize();
                        let rho = d.x.hypot(d.z);
                        assert_eq!(l_end > 0.0, positive, "host trace end at ({x},{y})");
                        if d.y.abs() < margin
                            || rho < 0.05
                            || d.x.abs() < margin * rho
                            || d.z.abs() < margin * rho
                        {
                            continue;
                        }
                        labelled += 1;
                        octants.insert((positive, d.x > 0.0, d.y > 0.0, d.z > 0.0));
                        [d.x, d.y, d.z].iter().zip(color).all(|(&c, &got)| {
                            (aces(f64::from(level(c > 0.0, !positive))) - f64::from(got)).abs()
                                < 0.02
                        })
                    }
                    (None, 0) => dark(color),
                    (Some(false), _) => near_rgb([1.0, 0.55, 0.1])(color),
                    (Some(true), _) => near_rgb([0.2, 0.45, 1.0])(color),
                    (None, _) => near_rgb([0.1, 0.85, 0.3])(color),
                };
                assert!(
                    ok,
                    "l={l} outcomes={outcomes} ({x},{y}) b²={b2} p={p}: {color:?}"
                );
                counts[usize::from(crosses) + usize::from(crosses && p > 0.0)] += 1;
            }
        }
        // Off the throats every scene shows both classes, and the cavity view shows
        // trapped rays; on a throat almost every ray crosses, to both ends.
        let both = if l.abs() == 4.0 {
            counts[1] > 100 && counts[2] > 100
        } else {
            counts[0] > 100 && counts[1] + counts[2] > 100
        };
        assert!(both, "l={l}: {counts:?}");
    }
    // Both ends and most octants were checked, not skipped at the margins.
    assert!(
        labelled > 20_000 && octants.len() >= 12,
        "{labelled} labelled pixels, octants {octants:?}"
    );
}

/// Multi-throat spec, performance: `bh_multi_throat` against `bh_wormhole` at 960×540,
/// camera at |l| = 12 looking at the throat, vacuum, launches interleaved, CUDA events,
/// median of 20 after three warm-ups. Each preset is also timed from l = 0. With
/// `PINNED_PTX` set to an earlier PTX file, its `bh_multi_throat` is timed in the same
/// process in current, pinned, pinned, current order, for an A/B.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn multi_throat_benchmark() {
    let cuda = shared_cuda();
    let pinned = std::env::var("PINNED_PTX").ok().map(|path| {
        let ptx = cudarc::nvrtc::Ptx::from_src(std::fs::read_to_string(path).unwrap());
        let module = cuda.context.load_module(ptx).unwrap();
        module.load_function("bh_multi_throat").unwrap()
    });
    for (name, f) in [
        ("bh_wormhole", &cuda.wormhole),
        ("bh_multi_throat", &cuda.multi_throat),
    ] {
        println!(
            "{name}: {} registers, {} local bytes per thread",
            f.num_regs().unwrap(),
            f.local_size_bytes().unwrap()
        );
    }
    let (width, height) = (960_u32, 540_u32);
    let near = cuda.clone_htod(&[[4.0_f32, 0.0, 0.0, 1.0]]);
    let far = cuda.clone_htod(&[[0.0_f32, 0.0, 4.0, 1.0]]);
    let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
    let orbit = crate::camera::OrbitalCamera {
        radius: 12.0,
        ..default()
    };
    let normal = orbit.position().normalize();
    let camera = |forward: Vec3| {
        let right = forward.cross(Vec3::Y).normalize();
        GpuCameraUniform {
            pos: normal.into(),
            right: right.into(),
            up: right.cross(forward).into(),
            forward: forward.into(),
            aspect: width as f32 / height as f32,
            tan_half_fov: orbit.tan_half_fov(),
            wormhole_radius: black_hole::ellis::THROAT_RADIUS,
            max_iter: 10_000,
            ..GpuCameraUniform::zeroed()
        }
    };
    let ellis_camera = GpuCameraUniform {
        pos: orbit.position().into(),
        right: orbit.right().into(),
        up: orbit.up().into(),
        forward: orbit.forward().into(),
        ..camera(-normal)
    };
    let along = normal.cross(Vec3::Y).normalize();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let config = block_launch_config(width, height, (16, 16));
    let mut time = |launch: &mut dyn FnMut(&mut CudaSlice<f32>)| {
        let mut t = Vec::new();
        for round in 0..23 {
            let start = cuda.stream.record_event(timing).unwrap();
            launch(&mut output);
            let end = cuda.stream.record_event(timing).unwrap();
            end.synchronize().unwrap();
            if round >= 3 {
                t.push(start.elapsed_ms(&end).unwrap());
            }
        }
        t.sort_unstable_by(f32::total_cmp);
        t[t.len() / 2]
    };
    let ellis_cam = cuda.clone_htod(bytemuck::bytes_of(&ellis_camera));
    let mut ellis_launch = |output: &mut CudaSlice<f32>| {
        let mut launch = cuda.stream.launch_builder(&cuda.wormhole);
        launch.arg(output);
        launch.arg(&ellis_cam);
        launch.arg(&near);
        launch.arg(&far);
        launch.arg(&width);
        launch.arg(&height);
        for _ in 0..4 {
            launch.arg(&1_u32);
        }
        launch.arg(&0.0_f32);
        launch.arg(&0_u32);
        unsafe { launch.launch(config).unwrap() };
    };
    let ellis = time(&mut ellis_launch);
    println!("Ellis (bh_wormhole), l = 12: median {ellis:.3} ms");
    for preset in black_hole::wormhole::presets() {
        let g = preset.profile.validate().unwrap();
        let geometry = cuda.clone_htod(bytemuck::bytes_of(&g.gpu));
        let mut row = Vec::new();
        let mut ab = Vec::new();
        // Close-up: just outside the outermost throat, looking in.
        let close = g.throats().last().unwrap().l as f32 + 0.2;
        for (l, forward) in [(12.0_f32, -normal), (0.0, along), (close, -normal)] {
            let cam = cuda.clone_htod(bytemuck::bytes_of(&camera(forward)));
            let mut run = |kernel: &cudarc::driver::CudaFunction| {
                time(&mut |output| {
                    let mut launch = cuda.stream.launch_builder(kernel);
                    launch.arg(output);
                    launch.arg(&cam);
                    launch.arg(&geometry);
                    launch.arg(&near);
                    launch.arg(&far);
                    launch.arg(&width);
                    launch.arg(&height);
                    for _ in 0..4 {
                        launch.arg(&1_u32);
                    }
                    launch.arg(&l);
                    launch.arg(&0.0_f32);
                    launch.arg(&0_u32);
                    unsafe { launch.launch(config).unwrap() };
                })
            };
            row.push(run(&cuda.multi_throat));
            if let Some(pinned) = &pinned {
                let old = run(pinned) + run(pinned);
                let new = row[row.len() - 1] + run(&cuda.multi_throat);
                ab.push(100.0 * (new / old - 1.0));
            }
        }
        println!(
            "{}: l = 12 median {:.3} ms ({:.2}× Ellis), l = 0 median {:.3} ms, l = {close:.1} median {:.3} ms",
            preset.name,
            row[0],
            row[0] / ellis,
            row[1],
            row[2]
        );
        if let [exterior, centre, close] = ab[..] {
            println!(
                "  against PINNED_PTX: l = 12 {exterior:+.1}%, l = 0 {centre:+.1}%, close-up {close:+.1}%"
            );
        }
    }
    // Timed again last, so a GPU clock ramp cannot favour either kernel.
    println!(
        "Ellis (bh_wormhole), l = 12, again: median {:.3} ms",
        time(&mut ellis_launch)
    );
}

/// Advanced-wormhole spec §10, kernel only: `bh_rotating_wormhole` against
/// `bh_multi_throat` on the same profile, and `bh_wormhole_network` on every scene from
/// its start camera, at 960×540 and 1920×1080 rays, vacuum, 1×1 skies, 16×16 blocks.
/// Median and p95 of 100 CUDA-event timings after 10 warm-ups. No upload, accumulation
/// or window work is included, unlike `--profile-renderer`.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn advanced_wormhole_kernel_benchmark() {
    use black_hole::wormhole::{Profile, rotating::Rotating};
    let cuda = shared_cuda();
    let per_sm = cuda
        .context
        .attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
        )
        .unwrap() as u32;
    for (name, f) in [
        ("bh_multi_throat", &cuda.multi_throat),
        ("bh_rotating_wormhole", &cuda.rotating_wormhole),
        ("bh_wormhole_network", &cuda.wormhole_network),
    ] {
        // Theoretical occupancy of the 16×16 blocks the renderer launches.
        let blocks = f
            .occupancy_max_active_blocks_per_multiprocessor(256, 0, None)
            .unwrap();
        println!(
            "{name}: {} registers, {} local bytes per thread, {blocks} blocks of 256 per SM ({:.0}% occupancy)",
            f.num_regs().unwrap(),
            f.local_size_bytes().unwrap(),
            100.0 * (blocks * 256) as f32 / per_sm as f32
        );
    }
    let near = cuda.clone_htod(&[[4.0_f32, 0.0, 0.0, 1.0]]);
    let far = cuda.clone_htod(&[[0.0_f32, 0.0, 4.0, 1.0]]);
    // Regions 0 and 1 take near and far; later ones repeat near, tinted.
    let sky_table = {
        use super::network_sky::{FAR, NEAR, REPEAT};
        let mut table =
            [[NEAR | REPEAT, 0, 0, 0]; black_hole::wormhole::network::shared::MAX_REGIONS];
        table[0] = [NEAR, 0, 0, 0];
        table[1] = [FAR, 0, 0, 0];
        cuda.clone_htod(table.as_flattened())
    };
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let camera = |pos: Vec3, forward: Vec3, aspect: f32| {
        let right = forward.cross(Vec3::Y).normalize();
        GpuCameraUniform {
            pos: pos.into(),
            right: right.into(),
            up: right.cross(forward).into(),
            forward: forward.into(),
            aspect,
            tan_half_fov: (60.0_f32.to_radians() * 0.5).tan(),
            max_iter: 10_000,
            ..GpuCameraUniform::zeroed()
        }
    };
    let normal = Vec3::new(0.6, 0.48, 0.64);
    let along = normal.cross(Vec3::Y).normalize();
    for (width, height) in [(960_u32, 540_u32), (1920, 1080)] {
        println!("{width}×{height} rays, median / p95 ms:");
        let config = block_launch_config(width, height, (16, 16));
        let aspect = width as f32 / height as f32;
        let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
        // BH_KERNEL_ROUNDS=1 launches each scene once, in order, for Nsight Compute.
        let rounds: usize = std::env::var("BH_KERNEL_ROUNDS").map_or(110, |r| r.parse().unwrap());
        let warmup = if rounds > 10 { 10 } else { 0 };
        let mut time = |launch: &mut dyn FnMut(&mut CudaSlice<f32>)| {
            let mut t = Vec::new();
            for round in 0..rounds {
                let start = cuda.stream.record_event(timing).unwrap();
                launch(&mut output);
                let end = cuda.stream.record_event(timing).unwrap();
                end.synchronize().unwrap();
                if round >= warmup {
                    t.push(start.elapsed_ms(&end).unwrap());
                }
            }
            t.sort_unstable_by(f32::total_cmp);
            (t[t.len() / 2], t[t.len() * 95 / 100])
        };
        for (label, profile) in [
            ("Ellis limit", Profile::rational(4.0, 4.0, 0.0)),
            ("Double throat", Profile::rational(4.0, 4.0, 4.0)),
        ] {
            let still = cuda.clone_htod(bytemuck::bytes_of(&profile.validate().unwrap().gpu));
            for (l, forward) in [(12.0_f32, -normal), (0.0, along)] {
                let cam = cuda.clone_htod(bytemuck::bytes_of(&camera(normal, forward, aspect)));
                let (m, p) = time(&mut |output| {
                    let mut launch = cuda.stream.launch_builder(&cuda.multi_throat);
                    launch.arg(output);
                    launch.arg(&cam);
                    launch.arg(&still);
                    launch.arg(&near);
                    launch.arg(&far);
                    launch.arg(&width);
                    launch.arg(&height);
                    for _ in 0..4 {
                        launch.arg(&1_u32);
                    }
                    launch.arg(&l);
                    launch.arg(&0.0_f32);
                    launch.arg(&0_u32);
                    unsafe { launch.launch(config).unwrap() };
                });
                let mut row = format!("  {label}, l = {l}: multi-throat {m:.3} / {p:.3}");
                for j in [0.15, 0.45] {
                    let g = Rotating::new(profile.validate().unwrap(), j).unwrap();
                    let geometry = cuda.clone_htod(bytemuck::bytes_of(&g.gpu));
                    let (r, q) = time(&mut |output| {
                        let mut launch = cuda.stream.launch_builder(&cuda.rotating_wormhole);
                        launch.arg(output);
                        launch.arg(&cam);
                        launch.arg(&geometry);
                        launch.arg(&near);
                        launch.arg(&far);
                        launch.arg(&width);
                        launch.arg(&height);
                        for _ in 0..4 {
                            launch.arg(&1_u32);
                        }
                        launch.arg(&l);
                        launch.arg(&0_u32);
                        unsafe { launch.launch(config).unwrap() };
                    });
                    row += &format!(", j = {j} {r:.3} / {q:.3} ({:.2}×)", r / m);
                }
                println!("{row}");
            }
        }
        for (name, g, region, pos, forward, s) in network_cameras(normal, along) {
            let cam = cuda.clone_htod(bytemuck::bytes_of(&camera(pos, forward, aspect)));
            // Vacuum descriptor, then the renderer's one with parallax markers.
            let mut row = format!("  network, {name}:");
            for descriptor in [g.gpu, g.render_descriptor()] {
                let network = cuda.clone_htod(bytemuck::bytes_of(&descriptor));
                let (m, p) = time(&mut |output| {
                    let mut launch = cuda.stream.launch_builder(&cuda.wormhole_network);
                    launch.arg(output);
                    launch.arg(&cam);
                    launch.arg(&network);
                    launch.arg(&near);
                    launch.arg(&far);
                    launch.arg(&near);
                    launch.arg(&sky_table);
                    launch.arg(&width);
                    launch.arg(&height);
                    for _ in 0..4 {
                        launch.arg(&1_u32);
                    }
                    launch.arg(&region);
                    launch.arg(&s);
                    launch.arg(&0.0_f32);
                    launch.arg(&0_u32);
                    unsafe { launch.launch(config).unwrap() };
                });
                row += &format!(" {m:.3} / {p:.3}");
            }
            println!("{row} (vacuum, markers)");
        }
    }
}

/// Multi-throat spec, performance: per-ray step counts and outcome fractions behind the
/// benchmark, from the same shared trace code run on the host for every fourth pixel
/// of the benchmark's 960×540 rays. The legacy Ellis solver is the reference row.
#[cfg(test)]
#[test]
#[ignore = "host only but slow in debug builds; run with --release -- --ignored --nocapture"]
fn multi_throat_ray_statistics() {
    use black_hole::wormhole::shared::{
        ESCAPED_NEGATIVE, ESCAPED_POSITIVE, TRAPPED, UNRESOLVED_BUDGET, UNRESOLVED_CRITICAL,
        UNRESOLVED_NUMERICAL,
    };
    let (width, height, stride) = (960_u32, 540_u32, 4);
    let orbit = crate::camera::OrbitalCamera {
        radius: 12.0,
        ..default()
    };
    let normal = orbit.position().normalize();
    let along = normal.cross(Vec3::Y).normalize();
    let (aspect, tan) = (width as f32 / height as f32, orbit.tan_half_fov());
    // (p, b) of every fourth pixel in each direction, built as in the kernel.
    let rays = |forward: Vec3, q: f32| {
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let mut out = Vec::new();
        for y in (0..height).step_by(stride) {
            for x in (0..width).step_by(stride) {
                let u = (2.0 * (x as f32 + 0.5) / width as f32 - 1.0) * aspect * tan;
                let v = (1.0 - 2.0 * (y as f32 + 0.5) / height as f32) * tan;
                let sight = (u * right - v * up + forward).normalize();
                let p = sight.dot(normal);
                out.push((p, q.sqrt() * (sight - p * normal).length()));
            }
        }
        out
    };
    let report = |name: &str, mut steps: Vec<u32>, statuses: &[u32], null: f32| {
        let n = steps.len() as f64;
        let mean = steps.iter().map(|&s| f64::from(s)).sum::<f64>() / n;
        steps.sort_unstable();
        let p95 = steps[(steps.len() * 95).div_ceil(100) - 1];
        let share =
            |status: u32| 100.0 * statuses.iter().filter(|&&s| s == status).count() as f64 / n;
        println!(
            "{name}: steps mean {mean:.0} p95 {p95} | +end {:.1}% -end {:.1}% trapped {:.1}% critical {:.2}% budget {:.2}% numerical {:.2}% | max null residual {null:.1e}",
            share(ESCAPED_POSITIVE),
            share(ESCAPED_NEGATIVE),
            share(TRAPPED),
            share(UNRESOLVED_CRITICAL),
            share(UNRESOLVED_BUDGET),
            share(UNRESOLVED_NUMERICAL),
        );
    };
    // Legacy Ellis, l = 12, looking at the throat; None is unresolved.
    let (mut steps, mut statuses) = (Vec::new(), Vec::new());
    for (p, b) in rays(-normal, 160.0) {
        let ray = black_hole::ellis::trace(12.0, p, b, 4.0, 10_000, None);
        steps.push(ray.map_or(0, |(_, steps, _)| steps));
        statuses.push(ray.map_or(UNRESOLVED_CRITICAL, |(state, _, _)| {
            if state[0] > 0.0 {
                ESCAPED_POSITIVE
            } else {
                ESCAPED_NEGATIVE
            }
        }));
    }
    report("Ellis (bh_wormhole), l = 12", steps, &statuses, f32::NAN);
    for (index, preset) in black_hole::wormhole::presets().into_iter().enumerate() {
        let g = preset.profile.validate().unwrap();
        // Dust on only for the default double throat: trapped rays then run the budget.
        let times: &[Option<f32>] = if index == 0 {
            &[None, Some(16.0)]
        } else {
            &[None]
        };
        for &time in times {
            for (l, forward) in [(12.0_f32, -normal), (0.0, along)] {
                let (mut steps, mut statuses, mut null) = (Vec::new(), Vec::new(), 0.0_f32);
                for (p, b) in rays(forward, g.gpu.metric(l).0) {
                    let ray = g.gpu.trace(l, p, b, 10_000, time);
                    steps.push(ray.steps);
                    statuses.push(ray.status);
                    null = null.max(ray.null_error);
                }
                let dust = if time.is_some() { ", dust" } else { "" };
                report(
                    &format!("{}, l = {l}{dust}", preset.name),
                    steps,
                    &statuses,
                    null,
                );
            }
        }
    }
}

/// The network cameras of the advanced-wormhole benchmarks: every scene from its start,
/// and each collar scene again from s = 0 inside its first collar, at unit n `normal`
/// looking `along` the throat, where the critical rings are.
#[cfg(test)]
fn network_cameras(
    normal: Vec3,
    along: Vec3,
) -> Vec<(
    String,
    black_hole::wormhole::network::Validated,
    u32,
    Vec3,
    Vec3,
    f32,
)> {
    use black_hole::wormhole::network::{scenes, shared::COLLAR};
    let mut out = Vec::new();
    for scene in scenes() {
        let g = scene.validate().unwrap();
        let pos = Vec3::from_array(scene.start.position.map(|v| v as f32));
        let forward = Vec3::from_array(scene.start.forward.map(|v| v as f32)).normalize();
        let region = scene.start.region as u32;
        out.push((scene.name.to_string(), g.clone(), region, pos, forward, 0.0));
        if scene.pairs.first().is_some_and(|pair| pair.length > 0.0) {
            let name = format!("{}, inside the collar at s = 0", scene.name);
            out.push((name, g, COLLAR, normal, along, 0.0));
        }
    }
    out
}

/// Advanced-wormhole spec §10: the step, turn, crossing and outcome distributions behind
/// `advanced_wormhole_kernel_benchmark`, from the shared trace code run on the host for
/// every fourth pixel of its 960×540 cameras (the GPU runs the same code).
#[cfg(test)]
#[test]
#[ignore = "host only but slow in debug builds; run with --release -- --ignored --nocapture"]
fn advanced_wormhole_ray_statistics() {
    use black_hole::wormhole::{Profile, network, rotating::Rotating, shared as statics};
    let (width, height, stride) = (960_u32, 540_u32, 4);
    let (aspect, tan) = (
        width as f32 / height as f32,
        (60.0_f32.to_radians() * 0.5).tan(),
    );
    let sights = |forward: Vec3| {
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let mut out = Vec::new();
        for y in (0..height).step_by(stride) {
            for x in (0..width).step_by(stride) {
                let u = (2.0 * (x as f32 + 0.5) / width as f32 - 1.0) * aspect * tan;
                let v = (1.0 - 2.0 * (y as f32 + 0.5) / height as f32) * tan;
                out.push((u * right - v * up + forward).normalize());
            }
        }
        out
    };
    let summary = |mut values: Vec<u32>| {
        let mean = values.iter().map(|&s| f64::from(s)).sum::<f64>() / values.len() as f64;
        values.sort_unstable();
        let p95 = values[(values.len() * 95).div_ceil(100) - 1];
        format!("mean {mean:.2} p95 {p95} max {}", values[values.len() - 1])
    };
    let shares = |statuses: &[u32], names: &[(u32, &str)]| {
        let n = statuses.len() as f64;
        names
            .iter()
            .map(|&(status, name)| {
                let share = 100.0 * statuses.iter().filter(|&&s| s == status).count() as f64 / n;
                format!("{name} {share:.2}%")
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let normal = Vec3::new(0.6, 0.48, 0.64);
    let along = normal.cross(Vec3::Y).normalize();
    for (label, profile) in [
        ("Ellis limit", Profile::rational(4.0, 4.0, 0.0)),
        ("Double throat", Profile::rational(4.0, 4.0, 4.0)),
    ] {
        // `bh_multi_throat` on the same cameras, for the per-step comparison.
        let still = profile.validate().unwrap();
        for (l, forward) in [(12.0_f32, -normal), (0.0, along)] {
            let q = still.gpu.metric(l).0;
            let (mut steps, mut statuses) = (Vec::new(), Vec::new());
            for sight in sights(forward) {
                let p = sight.dot(normal);
                let b = q.sqrt() * (sight - p * normal).length();
                let t = still.gpu.trace(l, p, b, 10_000, None);
                steps.push(t.steps);
                statuses.push(t.status);
            }
            println!(
                "multi-throat {label}, l = {l}: steps {} | {}",
                summary(steps),
                shares(
                    &statuses,
                    &[
                        (statics::ESCAPED_POSITIVE, "+end"),
                        (statics::ESCAPED_NEGATIVE, "-end"),
                        (statics::TRAPPED, "trapped"),
                        (statics::UNRESOLVED_CRITICAL, "critical"),
                    ]
                )
            );
        }
        for j in [0.15, 0.45] {
            let g = Rotating::new(profile.validate().unwrap(), j).unwrap();
            for (l, forward) in [(12.0_f32, -normal), (0.0, along)] {
                let (mut steps, mut turns, mut statuses, mut null) =
                    (Vec::new(), Vec::new(), Vec::new(), 0.0_f32);
                for sight in sights(forward) {
                    let (t, _, _) = g.trace(l, normal.into(), sight.into(), 10_000);
                    steps.push(t.steps);
                    turns.push(t.turns);
                    statuses.push(t.status);
                    null = null.max(t.null_error);
                }
                println!(
                    "rotating {label}, j = {j}, l = {l}: steps {} | turns {} | {} | max null residual {null:.1e}",
                    summary(steps),
                    summary(turns),
                    shares(
                        &statuses,
                        &[
                            (statics::ESCAPED_POSITIVE, "+end"),
                            (statics::ESCAPED_NEGATIVE, "-end"),
                            (statics::TRAPPED, "trapped"),
                            (statics::UNRESOLVED_CRITICAL, "critical"),
                            (statics::UNRESOLVED_BUDGET, "budget"),
                            (statics::UNRESOLVED_NUMERICAL, "numerical"),
                        ]
                    )
                );
            }
        }
    }
    for (name, g, region, pos, forward, s) in network_cameras(normal, along) {
        let pos = pos.to_array();
        let (mut steps, mut crossings, mut statuses, mut null) =
            (Vec::new(), Vec::new(), Vec::new(), 0.0_f32);
        for sight in sights(forward) {
            let t = g.gpu.trace(
                region,
                pos,
                sight.into(),
                s,
                network::shared::MAX_CROSSINGS,
                f32::INFINITY,
                network::shared::Glow::OFF,
                f32::sqrt,
                f32::sin_cos,
            );
            steps.push(t.steps);
            crossings.push(t.crossings);
            statuses.push(t.status);
            null = null.max(t.null_error);
        }
        use network::shared as net;
        println!(
            "network {name}: collar steps {} | crossings {} | {} | max null residual {null:.1e}",
            summary(steps),
            summary(crossings),
            shares(
                &statuses,
                &[
                    (net::ESCAPED, "escaped"),
                    (net::TRAPPED, "trapped"),
                    (net::UNRESOLVED_EVENT, "event"),
                    (net::UNRESOLVED_CROSSINGS, "crossings"),
                    (net::UNRESOLVED_CRITICAL, "critical"),
                    (net::UNRESOLVED_BUDGET, "budget"),
                    (net::UNRESOLVED_NUMERICAL, "numerical"),
                ]
            )
        );
    }
}

pub fn dispatch_geodesic(
    pipeline: Option<ResMut<GeodesicPipeline>>,
    camera: Option<Res<CameraUniform>>,
    view: Option<Res<crate::bridge::BridgeView>>,
    experiments: Option<Res<RayExperiments>>,
) {
    let Some(mut pipeline) = pipeline else {
        return;
    };
    if pipeline.width == 0
        || pipeline.height == 0
        || pipeline.sky_width == 0
        || pipeline.sky_height == 0
    {
        return;
    }

    let cuda = shared_cuda();
    cuda.bind_to_thread();

    // An explicit mode tag picks the kernel; the camera's metric fields only feed it.
    let mode = view.as_ref().map(|view| view.mode).unwrap_or_default();
    // The rotating view at j = 0 is the static multi-throat geometry: same kernel.
    let spin = view
        .as_ref()
        .and_then(|view| view.throat_view())
        .map_or(0.0, |throats| throats.spin);
    let rotating = mode == crate::bridge::SimulationView::RotatingWormhole && spin != 0.0;
    let network = mode == crate::bridge::SimulationView::MouthNetwork;
    let wormhole =
        mode.wormhole() || mode == crate::bridge::SimulationView::RotatingWormhole || network;
    let single_source = pipeline
        .last_objects
        .as_ref()
        .is_some_and(|objects| objects.num_objects == 1);
    // Thermal intensity alone never reads the screen vector (checklist P1.2); this is
    // `sample_plasma`'s own shortcut condition.
    let scalar = single_source
        && camera
            .as_ref()
            .is_some_and(|camera| camera.polarization_view == 0)
        && pipeline
            .last_disk
            .as_ref()
            .is_some_and(|disk| disk.model != 1);
    #[cfg(feature = "optix")]
    if mode == crate::bridge::SimulationView::BlackHoles && !pipeline.optix_bodies.is_empty() {
        let experiments = active_experiments(single_source, experiments.as_deref());
        let cfg = ray_launch_config(pipeline.width, pipeline.height, single_source);
        render_swarm_with_optix(&mut pipeline, experiments, cfg);
        return;
    }
    let GeodesicPipeline {
        ref camera_buf,
        ref disk_buf,
        ref objects_buf,
        ref mut geodesic_buf,
        ref skybox_buf,
        ref other_skybox_buf,
        ref swarm,
        ref mut tile_order,
        ref geometry_buf,
        ref spinning_buf,
        ref network_buf,
        ref sky_atlas,
        ref sky_table,
        width,
        height,
        sky_width,
        sky_height,
        other_sky_width,
        other_sky_height,
        ..
    } = *pipeline;

    let cfg = if wormhole {
        block_launch_config(width, height, (16, 16))
    } else {
        ray_launch_config(width, height, single_source)
    };
    if wormhole {
        // Reuse the near sky until the second asynchronous asset has loaded.
        let (far_sky, far_w, far_h) = if other_sky_width > 0 && other_sky_height > 0 {
            (other_skybox_buf, other_sky_width, other_sky_height)
        } else {
            (skybox_buf, sky_width, sky_height)
        };
        let multi_throat = !rotating
            && view
                .as_ref()
                .is_some_and(|view| view.throat_view().is_some());
        let mut builder = cuda.stream.launch_builder(if network {
            &cuda.wormhole_network
        } else if rotating {
            &cuda.rotating_wormhole
        } else if multi_throat {
            &cuda.multi_throat
        } else {
            &cuda.wormhole
        });
        builder.arg(geodesic_buf);
        builder.arg(camera_buf);
        if network {
            builder.arg(network_buf);
        } else if rotating {
            builder.arg(spinning_buf);
        } else if multi_throat {
            builder.arg(geometry_buf);
        }
        builder.arg(skybox_buf);
        builder.arg(far_sky);
        if network {
            builder.arg(sky_atlas);
            builder.arg(sky_table);
        }
        builder.arg(&width);
        builder.arg(&height);
        builder.arg(&sky_width);
        builder.arg(&sky_height);
        builder.arg(&far_w);
        builder.arg(&far_h);
        // The rotating view is vacuum only, so it never sends dust.
        let (matter_time, matter_enabled) = view
            .as_ref()
            .filter(|view| view.mode.wormhole())
            .map_or((0.0_f32, 0_u32), |view| {
                (view.matter_time as f32, u32::from(view.matter_enabled))
            });
        let throats = view.as_ref().and_then(|view| view.throat_view());
        let camera_l = throats.map_or(0.0, |throats| throats.observer.l as f32);
        let outcomes = throats.map_or(0, |throats| u32::from(throats.outcomes) << 1);
        let flags = matter_enabled | outcomes;
        let (region, camera_s, glow_time, network_flags) = view
            .as_ref()
            .filter(|_| network)
            .map_or((0, 0.0_f32, 0.0_f32, 0), |view| {
                let n = &view.network;
                (
                    n.observer.region as u32,
                    n.observer.s as f32,
                    n.glow.unwrap_or(0.0) as f32,
                    u32::from(n.glow.is_some()) | u32::from(n.outcomes) << 1,
                )
            });
        if network {
            builder.arg(&region);
            builder.arg(&camera_s);
            builder.arg(&glow_time);
            builder.arg(&network_flags);
        } else if rotating {
            builder.arg(&camera_l);
            builder.arg(&outcomes);
        } else if multi_throat {
            builder.arg(&camera_l);
            builder.arg(&matter_time);
            builder.arg(&flags);
        } else {
            builder.arg(&matter_time);
            builder.arg(&matter_enabled);
        }
        unsafe {
            builder
                .launch(cfg)
                .expect("CUDA wormhole kernel launch failed");
        }
        return;
    }
    let enabled = active_experiments(single_source, experiments.as_deref());
    if swarm.count > 0 {
        swarm.launch(
            geodesic_buf,
            (camera_buf, disk_buf, objects_buf, skybox_buf),
            (width, height, sky_width, sky_height),
            enabled,
            cfg,
        );
        return;
    }
    let tiles = cfg.grid_dim.0 * cfg.grid_dim.1;
    if enabled == 0 && single_source && tiles >= ORDER_MIN_WAVES * cuda.ordered_resident_blocks {
        // Many waves: start the tiles that were costliest last frame first.
        let order = tile_order
            .take()
            .filter(|order| order.tiles == tiles)
            .unwrap_or_else(|| TileOrder::new(tiles));
        let order = tile_order.insert(order);
        let kernel = if scalar {
            &cuda.geodesic_scalar
        } else {
            &cuda.geodesic_single
        };
        let mut builder = cuda.stream.launch_builder(kernel);
        builder.arg(geodesic_buf);
        builder.arg(camera_buf);
        builder.arg(disk_buf);
        builder.arg(objects_buf);
        builder.arg(skybox_buf);
        builder.arg(&width);
        builder.arg(&height);
        builder.arg(&sky_width);
        builder.arg(&sky_height);
        builder.arg(&order.order);
        builder.arg(&mut order.costs);
        unsafe {
            builder
                .launch(cfg)
                .expect("CUDA bh_geodesic kernel launch failed");
        }
        order.reorder();
        return;
    }
    let kernel = match enabled {
        0 if scalar => &cuda.geodesic_scalar,
        0 if single_source => &cuda.geodesic_single,
        0 => &cuda.geodesic,
        1 => &cuda.geodesic_full_trace,
        _ => &cuda.geodesic_experiments,
    };
    let mut builder = cuda.stream.launch_builder(kernel);
    builder.arg(geodesic_buf);
    builder.arg(camera_buf);
    builder.arg(disk_buf);
    builder.arg(objects_buf);
    builder.arg(skybox_buf);
    builder.arg(&width);
    builder.arg(&height);
    builder.arg(&sky_width);
    builder.arg(&sky_height);
    if enabled > 1 {
        builder.arg(&enabled);
    } else if takes_tile_order(kernel) {
        builder.arg(&NO_TILE_ORDER);
        builder.arg(&NO_TILE_ORDER);
    }
    unsafe {
        builder
            .launch(cfg)
            .expect("CUDA bh_geodesic kernel launch failed");
    }
}

#[cfg(feature = "optix")]
fn render_swarm_with_optix(pipeline: &mut GeodesicPipeline, experiments: u32, cfg: LaunchConfig) {
    use cudarc::driver::DevicePtr;
    let stream = &shared_cuda().stream;
    let p = pipeline;
    let (out_image, _out) = p.geodesic_buf.device_ptr(stream);
    let (cam, _cam) = p.camera_buf.device_ptr(stream);
    let (disk, _disk) = p.disk_buf.device_ptr(stream);
    let (objects, _objects) = p.objects_buf.device_ptr(stream);
    let (skybox, _skybox) = p.skybox_buf.device_ptr(stream);
    let inputs = super::optix::RenderInputs {
        out_image,
        cam,
        disk,
        objects,
        skybox,
        size: (p.width, p.height, p.sky_width, p.sky_height),
        experiments,
        cfg,
    };
    if let Some(Some(optix)) = p.optix.as_mut() {
        optix.render(&inputs, &p.optix_bodies);
    }
}

fn active_experiments(single_source: bool, experiments: Option<&RayExperiments>) -> u32 {
    let Some(experiments) = experiments else {
        return 0;
    };
    // Early capture, far-field steps and analytic vacuum legs are on by default and their
    // kernel guards reject other scenes; bit 0 asks for the full trace, bit 1 for capped
    // steps (and no analytic legs), bit 8 for no analytic legs, bit 9 for band legs too.
    let single = if single_source {
        u32::from(experiments.full_trace)
            | (u32::from(experiments.no_far_field) << 1)
            | (u32::from(experiments.no_analytic_legs) << 8)
            | (u32::from(experiments.band_legs) << 9)
    } else {
        0
    };
    single | (u32::from(experiments.rk4) << 2) | (u32::from(experiments.coupled_transfer) << 3)
}

/// The order in which the single-hole kernels render their tiles (checklist P1.5). The
/// frame is latency-bound: a few hundred near-critical rays take over a thousand steps
/// each, so when the grid needs several waves, the tiles that were costliest in the last
/// frame start first and overlap their latency with the rest of the frame.
struct TileOrder {
    tiles: u32,
    /// Tile rendered by each block, costliest first; row order until a frame is measured.
    order: CudaSlice<u32>,
    /// Each tile's most iterations this frame; zeroed again by `bh_tile_order`.
    costs: CudaSlice<u32>,
    /// `bh_tile_histogram`'s counts, then `bh_tile_order`'s cursors.
    buckets: CudaSlice<u32>,
}

/// Waves of resident blocks from which `dispatch_geodesic` orders the tiles. In
/// `costliest_tiles_first` on an RTX 4090 (256 resident blocks), ordering cost 2–10%
/// at 400×300 (3.8 waves), where the slowest rays' own latency sets the frame, and
/// saved up to 13% at 640×480 (9.4 waves) and 8–23% at 960×540 (15.8 waves).
const ORDER_MIN_WAVES: u32 = 8;

/// A null `order` or `costs` argument: `bh_geodesic_single` and `bh_geodesic_scalar`
/// then render in row order and record no costs.
const NO_TILE_ORDER: u64 = 0;

/// Whether `kernel` takes the tile `order` and `costs` arguments.
fn takes_tile_order(kernel: &cudarc::driver::CudaFunction) -> bool {
    let cuda = shared_cuda();
    std::ptr::eq(kernel, &cuda.geodesic_single) || std::ptr::eq(kernel, &cuda.geodesic_scalar)
}

/// Cost buckets in `bh_tile_histogram` (`TILE_BUCKETS` in the CUDA kernels).
const TILE_BUCKETS: usize = 32;

impl TileOrder {
    fn new(tiles: u32) -> Self {
        let cuda = shared_cuda();
        Self {
            tiles,
            order: cuda.clone_htod(&(0..tiles).collect::<Vec<u32>>()),
            costs: cuda.alloc_zeros(tiles as usize),
            buckets: cuda.alloc_zeros(2 * TILE_BUCKETS),
        }
    }

    /// Orders the tiles by the costs the frame just recorded, for the next frame.
    fn reorder(&mut self) {
        let cuda = shared_cuda();
        let cfg = LaunchConfig {
            grid_dim: (self.tiles.div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        cuda.stream
            .memset_zeros(&mut self.buckets)
            .expect("CUDA memset failed");
        let (mut histogram, mut cursors) = self.buckets.split_at_mut(TILE_BUCKETS);
        // The kernels take slices as (pointer, length). Their Lean proofs assume the
        // `launch_contract`: 128-thread blocks, 32 buckets, an order slot for each tile.
        let tiles = self.costs.len() as u64;
        let buckets = TILE_BUCKETS as u64;
        assert!(self.order.len() as u64 >= tiles && cursors.len() == TILE_BUCKETS);
        let mut builder = cuda.stream.launch_builder(&cuda.tile_histogram);
        builder.arg(&self.costs);
        builder.arg(&tiles);
        builder.arg(&mut histogram);
        builder.arg(&buckets);
        unsafe {
            builder
                .launch(cfg)
                .expect("CUDA bh_tile_histogram launch failed")
        };
        drop(builder);
        let mut builder = cuda.stream.launch_builder(&cuda.tile_order);
        builder.arg(&mut self.costs);
        builder.arg(&tiles);
        builder.arg(&mut histogram);
        builder.arg(&buckets);
        builder.arg(&mut cursors);
        builder.arg(&buckets);
        builder.arg(&mut self.order);
        builder.arg(&tiles);
        unsafe {
            builder
                .launch(cfg)
                .expect("CUDA bh_tile_order launch failed")
        };
    }
}

fn ray_launch_config(width: u32, height: u32, single_source_kerr: bool) -> LaunchConfig {
    // Single Kerr: each warp on one scanline. Others: 8×8 tiles, 2.5–6.7% faster than
    // 16×16 for the binary in `launch_tuning_sweep` (checklist P1.4).
    let shape = if single_source_kerr { (32, 4) } else { (8, 8) };
    block_launch_config(width, height, shape)
}

fn block_launch_config(
    width: u32,
    height: u32,
    (block_width, block_height): (u32, u32),
) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            width.div_ceil(block_width),
            height.div_ceil(block_height),
            1,
        ),
        block_dim: (block_width, block_height, 1),
        shared_mem_bytes: 0,
    }
}

pub(super) fn capture_ray_profile(
    request: Res<RayProfile>,
    pipeline: Res<GeodesicPipeline>,
    experiments: Option<Res<RayExperiments>>,
) {
    if !request.requested() || pipeline.width == 0 || pipeline.sky_width == 0 {
        return;
    }
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let pixels = pipeline.width as usize * pipeline.height as usize;
    let mut image = cuda.alloc_zeros::<f32>(pixels * 4);
    let mut diagnostics = cuda.alloc_zeros::<u32>(pixels * RAY_FIELDS);
    let kernel = cuda
        .module
        .load_function("bh_geodesic_diagnostics")
        .expect("load ray diagnostic kernel");
    let single_source = pipeline
        .last_objects
        .as_ref()
        .is_some_and(|objects| objects.num_objects == 1);
    let cfg = ray_launch_config(pipeline.width, pipeline.height, single_source);
    let enabled = active_experiments(single_source, experiments.as_deref());
    let mut launch = cuda.stream.launch_builder(&kernel);
    launch.arg(&mut image);
    launch.arg(&pipeline.camera_buf);
    launch.arg(&pipeline.disk_buf);
    launch.arg(&pipeline.objects_buf);
    launch.arg(&pipeline.skybox_buf);
    launch.arg(&pipeline.width);
    launch.arg(&pipeline.height);
    launch.arg(&pipeline.sky_width);
    launch.arg(&pipeline.sky_height);
    launch.arg(&mut diagnostics);
    launch.arg(&enabled);
    unsafe { launch.launch(cfg).expect("launch ray diagnostic kernel") };
    let data = cuda.clone_dtoh(&diagnostics);
    write_ray_profile(pipeline.width, pipeline.height, &data, enabled)
        .expect("write ray diagnostic CSV");

    let reference = cuda.clone_dtoh(&pipeline.geodesic_buf);
    let diagnostic_image = cuda.clone_dtoh(&image);
    let largest_delta = reference
        .iter()
        .zip(diagnostic_image)
        .map(|(normal, diagnostic)| (normal - diagnostic).abs())
        .fold(0.0_f32, f32::max);
    println!("Diagnostic image maximum channel difference {largest_delta:.3e}");
    request.complete();
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with -- --ignored --nocapture"]
fn binary_render_stops_stagnating_rays() {
    let cuda = shared_cuda();
    let cam = crate::camera::OrbitalCamera::default();
    let camera = GpuCameraUniform {
        pos: cam.position().into(),
        right: cam.right().into(),
        up: cam.up().into(),
        forward: cam.forward().into(),
        tan_half_fov: cam.tan_half_fov(),
        aspect: 4.0 / 3.0,
        debug_heatmap: 1,
        max_iter: cam.max_iter,
        frequency_ghz: cam.frequency_ghz,
        faraday_depth: cam.faraday_depth,
        conversion_depth: cam.conversion_depth,
        ..GpuCameraUniform::zeroed()
    };
    let scene = crate::simulation::SimObjects::default();
    let mut objects = GpuObjectsUniform::zeroed();
    objects.num_objects = scene.0.len() as i32;
    for (i, object) in scene.0.iter().enumerate() {
        objects.pos_radius[i] = object.position.extend(object.radius).into();
        objects.color[i] = object.color.into();
        objects.mass[i][0] = object.mass;
        objects.spin[i] = object.spin.extend(0.0).into();
    }
    let disk = build_disk_uniform(&DiskConfigUniform::default());
    let d_camera = cuda.clone_htod(bytemuck::bytes_of(&camera));
    let d_disk = cuda.clone_htod(bytemuck::bytes_of(&disk));
    let d_objects = cuda.clone_htod(bytemuck::bytes_of(&objects));
    let d_skybox = cuda.clone_htod(&[1.0_f32; 4]);
    let (width, height) = (64u32, 48u32);
    let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
    cuda.stream.synchronize().unwrap();
    let start = std::time::Instant::now();
    let mut builder = cuda.stream.launch_builder(&cuda.geodesic);
    builder.arg(&mut output);
    builder.arg(&d_camera);
    builder.arg(&d_disk);
    builder.arg(&d_objects);
    builder.arg(&d_skybox);
    builder.arg(&width);
    builder.arg(&height);
    builder.arg(&1u32);
    builder.arg(&1u32);
    unsafe {
        builder
            .launch(LaunchConfig {
                grid_dim: (width.div_ceil(16), height.div_ceil(16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    drop(builder);
    let pixels = cuda.clone_dtoh(&output);
    assert!(pixels.iter().all(|value| value.is_finite()));
    // The heatmap's RGB sum is 3 * iterations / max_iter.
    let max_iterations = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| (pixel[0] + pixel[1] + pixel[2]) * camera.max_iter as f32 / 3.0)
        .fold(0.0_f32, f32::max);
    eprintln!(
        "binary render: {:?}, max {max_iterations:.0} iterations",
        start.elapsed()
    );
    assert!(max_iterations > 0.0 && max_iterations < 2_000.0);
}

#[cfg(test)]
pub(super) fn check_relativity() {
    let cuda = shared_cuda();
    cuda.bind_to_thread();

    let camera = GpuCameraUniform {
        right: [1.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, -1.0],
        ..GpuCameraUniform::zeroed()
    };
    let mut objects = GpuObjectsUniform::zeroed();
    objects.num_objects = 1;
    objects.mass[0][0] = 1.0;

    let d_cam = cuda.clone_htod(bytemuck::bytes_of(&camera));
    let d_obj = cuda.clone_htod(bytemuck::bytes_of(&objects));
    let mut d_results = cuda.alloc_zeros::<f32>(124);

    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (64, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = cuda.stream.launch_builder(&cuda.check_relativity);
    builder.arg(&d_cam);
    builder.arg(&d_obj);
    builder.arg(&mut d_results);
    unsafe {
        builder
            .launch(cfg)
            .expect("CUDA bh_check_relativity kernel launch failed");
    }

    let data = cuda.clone_dtoh(&d_results);
    for (i, value) in data.iter().take(24).enumerate() {
        assert_eq!(
            *value,
            1.0,
            "CUDA physics check {i} failed (tools/cuda/kernels.rs); capture/escape diagnostics: {:?}",
            &data[24..40]
        );
    }
    for (i, value) in data[100..106].iter().enumerate() {
        assert_eq!(
            *value,
            1.0,
            "adaptive CUDA physics check {i} failed; statuses: {:?}; trajectory: {:?}",
            &data[100..106],
            &data[112..124]
        );
    }
    assert_eq!(
        data[106], 1.0,
        "intensity fast path changed the disk RGB, energy or opacity"
    );
    super::verification::check_convergence(&data);
}

#[cfg(test)]
mod swarm_gpu {
    use super::*;
    use crate::{
        simulation::{KERR_SPIN, default_binary_spins, scene_objects},
        swarm::GpuSwarmBody,
    };

    const SPIN: f32 = KERR_SPIN;
    const WIDTH: u32 = 400;
    const HEIGHT: u32 = 300;

    struct Scene {
        camera: CudaSlice<u8>,
        disk: CudaSlice<u8>,
        objects: CudaSlice<u8>,
        sky: CudaSlice<u8>,
    }

    /// The default single-hole view.
    fn single_hole() -> Scene {
        let cuda = shared_cuda();
        let cam = crate::camera::OrbitalCamera::default();
        let camera = GpuCameraUniform {
            pos: cam.position().into(),
            right: cam.right().into(),
            up: cam.up().into(),
            forward: cam.forward().into(),
            tan_half_fov: cam.tan_half_fov(),
            aspect: 4.0 / 3.0,
            max_iter: cam.max_iter,
            frequency_ghz: cam.frequency_ghz,
            faraday_depth: cam.faraday_depth,
            conversion_depth: cam.conversion_depth,
            ..GpuCameraUniform::zeroed()
        };
        let mut objects = GpuObjectsUniform::zeroed();
        let scene = scene_objects(SPIN, false, false, 0.0, default_binary_spins());
        objects.num_objects = scene.len() as i32;
        for (i, object) in scene.iter().enumerate() {
            objects.pos_radius[i] = object.position.extend(object.radius).into();
            objects.color[i] = object.color.into();
            objects.mass[i][0] = object.mass;
            objects.spin[i] = object.spin.extend(0.0).into();
        }
        let disk = build_disk_uniform(&DiskConfigUniform {
            spin: SPIN,
            binary_enabled: false,
            ..DiskConfigUniform::default()
        });
        Scene {
            camera: cuda.clone_htod(bytemuck::bytes_of(&camera)),
            disk: cuda.clone_htod(bytemuck::bytes_of(&disk)),
            objects: cuda.clone_htod(bytemuck::bytes_of(&objects)),
            // A 2×1 sky, so the escape direction shows up in the image.
            sky: cuda.clone_htod(bytemuck::cast_slice(&[
                0.2_f32, 0.3, 0.9, 1.0, 0.9, 0.5, 0.2, 1.0,
            ])),
        }
    }

    /// Renders with `bh_geodesic`, or with `bh_geodesic_swarm` when bodies are given.
    fn render(scene: &Scene, swarm: Option<&SwarmDevice>) -> (Vec<f32>, f64) {
        render_with(scene, swarm, 0)
    }

    /// As `render`, with the experiment bits; without bodies, nonzero bits select
    /// `bh_geodesic_experiments`.
    fn render_with(
        scene: &Scene,
        swarm: Option<&SwarmDevice>,
        experiments: u32,
    ) -> (Vec<f32>, f64) {
        let cuda = shared_cuda();
        let mut output = cuda.alloc_zeros::<f32>((WIDTH * HEIGHT * 4) as usize);
        let cfg = ray_launch_config(WIDTH, HEIGHT, true);
        let args = (&scene.camera, &scene.disk, &scene.objects, &scene.sky);
        cuda.stream.synchronize().unwrap();
        let start = std::time::Instant::now();
        if let Some(swarm) = swarm {
            swarm.launch(&mut output, args, (WIDTH, HEIGHT, 2, 1), experiments, cfg);
        } else {
            let kernel = if experiments == 0 {
                &cuda.geodesic
            } else {
                &cuda.geodesic_experiments
            };
            let mut builder = cuda.stream.launch_builder(kernel);
            builder.arg(&mut output);
            builder.arg(args.0);
            builder.arg(args.1);
            builder.arg(args.2);
            builder.arg(args.3);
            builder.arg(&WIDTH);
            builder.arg(&HEIGHT);
            builder.arg(&2u32);
            builder.arg(&1u32);
            if experiments != 0 {
                builder.arg(&experiments);
            }
            unsafe { builder.launch(cfg).unwrap() };
        }
        cuda.stream.synchronize().unwrap();
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        (cuda.clone_dtoh(&output), elapsed)
    }

    /// The device holding `swarm_bodies(count, SPIN, 1000.0)`.
    fn device(count: u32, brute_force: bool) -> SwarmDevice {
        let mut device = SwarmDevice::new();
        device.upload((count, &[]), SPIN, 1000.0, brute_force);
        device
    }

    fn upload(bodies: &[GpuSwarmBody]) -> CudaSlice<u8> {
        shared_cuda().clone_htod(bytemuck::cast_slice(bodies))
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn an_empty_swarm_renders_the_ordinary_image() {
        let scene = single_hole();
        // The swarm kernels trace numerically to the sky sphere: compare with the ordinary
        // image without analytic vacuum legs (experiment bit 8, checklist P1.8).
        let (ordinary, _) = render_with(&scene, None, 256);
        let (swarm, _) = render(&scene, Some(&device(0, true)));
        assert!(
            ordinary
                .iter()
                .map(|v| v.to_bits())
                .eq(swarm.iter().map(|v| v.to_bits()))
        );
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn swarm_hits_match_exact_circular_orbits() {
        let cuda = shared_cuda();
        let bodies = swarm_bodies(4096, SPIN, 1234.5);
        let d_bodies = upload(&bodies);
        // Deterministic segments: half start next to a body, half anywhere in the belt.
        let mut seed = 0x2545_f491_u64;
        let mut uniform = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut cases = Vec::new();
        for i in 0..4000 {
            let t0 = -400.0 * uniform();
            let start: [f64; 3] = if i % 2 == 0 {
                let c = bodies[(uniform() * 4096.0) as usize].center(t0);
                std::array::from_fn(|k| c[k] + 1.2 * (uniform() - 0.5))
            } else {
                [
                    90.0 * (uniform() - 0.5),
                    16.0 * (uniform() - 0.5),
                    90.0 * (uniform() - 0.5),
                ]
            };
            let dir: [f64; 3] = std::array::from_fn(|_| uniform() - 0.5);
            let norm = dir.iter().map(|v| v * v).sum::<f64>().sqrt();
            let length = 0.5 + 5.5 * uniform();
            // Light moves backward in time at unit speed in the flat limit.
            let end: [f64; 3] = std::array::from_fn(|k| start[k] + length * dir[k] / norm);
            cases.push((start, end, t0, t0 - length));
        }
        let packed: Vec<[f32; 4]> = cases
            .iter()
            .flat_map(|(s, e, t0, t1)| {
                [
                    [s[0] as f32, s[1] as f32, s[2] as f32, *t0 as f32],
                    [e[0] as f32, e[1] as f32, e[2] as f32, *t1 as f32],
                ]
            })
            .collect();
        let d_cases = cuda.clone_htod(&packed);
        let count = cases.len() as u32;
        let mut d_results = cuda.alloc_zeros::<f32>(cases.len() * 4);
        let function = cuda.module.load_function("bh_test_swarm_segment").unwrap();
        let mut builder = cuda.stream.launch_builder(&function);
        builder.arg(&d_cases);
        builder.arg(&d_bodies);
        builder.arg(&4096u32);
        builder.arg(&mut d_results);
        builder.arg(&count);
        unsafe { builder.launch(LaunchConfig::for_num_elems(count)).unwrap() };
        drop(builder);
        let results = cuda.clone_dtoh(&d_results);

        let (mut hits, mut misses, mut ambiguous, mut wrong) = (0, 0, 0, Vec::new());
        for (case, gpu) in cases.iter().zip(results.as_chunks::<4>().0) {
            let (start, end, t0, t1) = *case;
            let gpu_hit = gpu[3] > 0.0;
            // Exact motion, sampled finely enough that the minimum is within 2e-3.
            let mut certain_hit = false;
            let mut near = false;
            for body in &bodies {
                let c = body.center(t0);
                let mid = (0..3)
                    .map(|k| (0.5 * (start[k] + end[k]) - c[k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if mid > 12.0 {
                    continue;
                }
                let radius = f64::from(body.axis_b[3]);
                let turn = f64::from(body.orbit[1]) * (t1 - t0);
                let pad = 0.125 * f64::from(body.axis_a[3]) * turn * turn;
                let gap = (0..=4096)
                    .map(|j| {
                        let s = j as f64 / 4096.0;
                        let c = body.center(t0 + s * (t1 - t0));
                        (0..3)
                            .map(|k| (start[k] + s * (end[k] - start[k]) - c[k]).powi(2))
                            .sum::<f64>()
                            .sqrt()
                            - radius
                    })
                    .fold(f64::INFINITY, f64::min);
                certain_hit |= gap < -0.01;
                near |= (-0.01..=pad + 0.01).contains(&gap);
            }
            if certain_hit {
                hits += 1;
                if !gpu_hit {
                    wrong.push(("missed", start, t0));
                }
            } else if near {
                ambiguous += 1;
            } else {
                misses += 1;
                if gpu_hit {
                    wrong.push(("false hit", start, t0));
                }
            }
        }
        println!(
            "{hits} hits, {misses} misses, {ambiguous} within the padding; {} wrong",
            wrong.len()
        );
        assert!(hits > 300 && misses > 500, "too few decisive cases");
        assert!(wrong.is_empty(), "{:?}", &wrong[..wrong.len().min(5)]);
    }

    /// Renders through OptiX with RT-core swarm queries; returns the image, the
    /// host GAS build time and the launch time.
    #[cfg(feature = "optix")]
    fn render_optix(
        optix: &mut crate::compute::optix::OptixRender,
        scene: &Scene,
        bodies: &[GpuSwarmBody],
        experiments: u32,
    ) -> (Vec<f32>, f64, crate::compute::optix::RenderStats) {
        use cudarc::driver::DevicePtr;
        let cuda = shared_cuda();
        let output = cuda.alloc_zeros::<f32>((WIDTH * HEIGHT * 4) as usize);
        let stream = &cuda.stream;
        cuda.stream.synchronize().unwrap();
        let start = std::time::Instant::now();
        let stats = {
            let (out_image, _a) = output.device_ptr(stream);
            let (cam, _b) = scene.camera.device_ptr(stream);
            let (disk, _c) = scene.disk.device_ptr(stream);
            let (objects, _d) = scene.objects.device_ptr(stream);
            let (skybox, _e) = scene.sky.device_ptr(stream);
            optix.render(
                &crate::compute::optix::RenderInputs {
                    out_image,
                    cam,
                    disk,
                    objects,
                    skybox,
                    size: (WIDTH, HEIGHT, 2, 1),
                    experiments,
                    cfg: ray_launch_config(WIDTH, HEIGHT, true),
                },
                bodies,
            )
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        (cuda.clone_dtoh(&output), elapsed, stats)
    }

    /// RT cores must pick exactly the hits brute force picks, in the full renderer.
    #[cfg(feature = "optix")]
    #[test]
    #[ignore = "requires an NVIDIA RTX driver and OPTIX_ROOT; run with --release -- --ignored --nocapture"]
    fn optix_renders_the_brute_force_image() {
        let scene = single_hole();
        let mut optix = crate::compute::optix::OptixRender::new().unwrap();
        render(&scene, None);
        let mut plain: Vec<f64> = (0..5).map(|_| render(&scene, None).1).collect();
        plain.sort_by(f64::total_cmp);
        println!("without a swarm: {:.1} ms", plain[2]);
        // The app only takes the OptiX path with bodies to trace.
        for count in crate::swarm::SWARM_COUNTS
            .into_iter()
            .skip(1)
            .chain([16384])
        {
            let bodies = swarm_bodies(count.max(1), SPIN, 1000.0);
            let bodies = &bodies[..count as usize];
            let bvh = device(count, false);
            render(&scene, Some(&bvh));
            let mut bvh_times: Vec<f64> = (0..5).map(|_| render(&scene, Some(&bvh)).1).collect();
            bvh_times.sort_by(f64::total_cmp);
            // The first frame sizes the queue.
            render_optix(&mut optix, &scene, bodies, 0);
            let mut runs: Vec<(f64, f64, u32)> = (0..5)
                .map(|_| {
                    let (_, total, stats) = render_optix(&mut optix, &scene, bodies, 0);
                    (total, stats.build_ms, stats.queued)
                })
                .collect();
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (image, _, _) = render_optix(&mut optix, &scene, bodies, 0);
            let differing = if count <= 1024 {
                let (brute, _) = render(&scene, Some(&device(count, true)));
                brute
                    .iter()
                    .zip(&image)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            } else {
                0
            };
            println!(
                "{count:>6} bodies: BVH {:7.1} ms, OptiX {:7.1} ms (of which host GAS build {:.1} ms, {} steps queued); {differing} channels differ from brute force",
                bvh_times[2], runs[2].0, runs[2].1, runs[2].2
            );
            assert_eq!(differing, 0);
        }
    }

    /// The BVH must pick exactly the hits brute force picks.
    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn the_bvh_renders_the_brute_force_image() {
        let scene = single_hole();
        let (brute, _) = render(&scene, Some(&device(1024, true)));
        let (bvh, _) = render(&scene, Some(&device(1024, false)));
        let differing = brute
            .iter()
            .zip(&bvh)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "{differing} channels differ");
    }

    /// Early capture (checklist P0.3) must not change swarm images: bodies orbit
    /// outside the capture radius. Brute force, the BVH and, with `--features optix`,
    /// OptiX against the full trace (bit 1).
    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn swarm_early_capture_matches_the_full_trace() {
        let scene = single_hole();
        #[cfg(feature = "optix")]
        let mut optix = crate::compute::optix::OptixRender::new().unwrap();
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for count in [256, 1024, 4096] {
            for brute_force in [true, false] {
                let swarm = device(count, brute_force);
                let early = render_with(&scene, Some(&swarm), 0).0;
                let full = render_with(&scene, Some(&swarm), 1).0;
                assert!(
                    same(&early, &full),
                    "{count} bodies, brute force {brute_force}"
                );
            }
            #[cfg(feature = "optix")]
            {
                let bodies = swarm_bodies(count, SPIN, 1000.0);
                render_optix(&mut optix, &scene, &bodies, 0);
                let early = render_optix(&mut optix, &scene, &bodies, 0).0;
                let full = render_optix(&mut optix, &scene, &bodies, 1).0;
                assert!(same(&early, &full), "{count} bodies, OptiX");
            }
        }
    }

    /// The swarm with the legacy RK4 controller (bit 2) and the default Dormand–Prince
    /// one, BVH and, with `--features optix`, OptiX; alternating launches, medians of
    /// five. The accelerated images must still match brute force under DP45.
    #[test]
    #[ignore = "requires a CUDA GPU; benchmark, run with --release -- --ignored --nocapture"]
    fn swarm_dp45_timing() {
        let scene = single_hole();
        #[cfg(feature = "optix")]
        let mut optix = crate::compute::optix::OptixRender::new().unwrap();
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for count in crate::swarm::SWARM_COUNTS.into_iter().chain([16384]) {
            let bvh = (count > 0).then(|| device(count, false));
            let mut times = [Vec::new(), Vec::new()];
            for sample in 0..6 {
                for (variant, experiments) in [4, 0].into_iter().enumerate() {
                    let ms = render_with(&scene, bvh.as_ref(), experiments).1;
                    if sample > 0 {
                        times[variant].push(ms);
                    }
                }
            }
            let [rk4, dp45] = times.map(median);
            #[cfg_attr(not(feature = "optix"), allow(unused_mut))]
            let mut row = format!("{count:>6} bodies: BVH rk4 {rk4:6.1} ms, dp45 {dp45:6.1} ms");
            if (1..=1024).contains(&count) {
                let brute = render_with(&scene, Some(&device(count, true)), 0).0;
                let fast = render_with(&scene, bvh.as_ref(), 0).0;
                assert!(
                    brute
                        .iter()
                        .zip(&fast)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            #[cfg(feature = "optix")]
            if count > 0 {
                let bodies = swarm_bodies(count, SPIN, 1000.0);
                let mut times = [Vec::new(), Vec::new()];
                for sample in 0..6 {
                    for (variant, experiments) in [4, 0].into_iter().enumerate() {
                        let ms = render_optix(&mut optix, &scene, &bodies, experiments).1;
                        if sample > 0 {
                            times[variant].push(ms);
                        }
                    }
                }
                let [rk4, dp45] = times.map(median);
                row += &format!("; OptiX rk4 {rk4:6.1} ms, dp45 {dp45:6.1} ms");
                if count <= 1024 {
                    let brute = render_with(&scene, Some(&device(count, true)), 0).0;
                    let image = render_optix(&mut optix, &scene, &bodies, 0).0;
                    assert!(
                        brute
                            .iter()
                            .zip(&image)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
            println!("{row}");
        }
    }

    /// Brute force against the space-time BVH, including the host build and upload.
    #[test]
    #[ignore = "requires a CUDA GPU; benchmark, run with --release -- --ignored --nocapture"]
    fn swarm_bvh_against_brute_force() {
        let scene = single_hole();
        for count in crate::swarm::SWARM_COUNTS.into_iter().chain([16384]) {
            let mut row = format!("{count:>6} bodies:");
            for brute_force in [true, false] {
                if brute_force && count > 4096 {
                    row += "  brute force skipped";
                    continue;
                }
                let start = std::time::Instant::now();
                let swarm = device(count, brute_force);
                let build = start.elapsed().as_secs_f64() * 1000.0;
                render(&scene, Some(&swarm));
                let mut times: Vec<f64> = (0..5).map(|_| render(&scene, Some(&swarm)).1).collect();
                times.sort_by(f64::total_cmp);
                let name = if brute_force { "brute force" } else { "BVH" };
                row += &format!("  {name} {:7.1} ms (upload {build:.1} ms)", times[2]);
                if !brute_force && count == 1024 {
                    let (image, _) = render(&scene, Some(&swarm));
                    std::fs::write("target/swarm-1024.rgba32f", bytemuck::cast_slice(&image))
                        .unwrap();
                }
            }
            println!("{row}");
        }
    }
}

/// Times the legacy RK4 controller (`bh_geodesic_experiments` with bit 2) against
/// the default Dormand–Prince `bh_geodesic`, alternating launches, and compares
/// their images.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn dp45_controller_benchmark() {
    use crate::simulation::{KERR_SPIN, default_binary_spins, scene_objects};
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    for (name, f) in [
        ("bh_geodesic", &cuda.geodesic),
        ("bh_geodesic_experiments", &cuda.geodesic_experiments),
    ] {
        println!(
            "{name}: {} registers, {} local bytes per thread",
            f.num_regs().unwrap(),
            f.local_size_bytes().unwrap()
        );
    }
    let cam = crate::camera::OrbitalCamera::default();
    let sky: CudaSlice<u8> = cuda.clone_htod(bytemuck::cast_slice(&[
        0.2_f32, 0.3, 0.9, 1.0, 0.9, 0.5, 0.2, 1.0,
    ]));
    for binary in [false, true] {
        let scene = scene_objects(KERR_SPIN, false, binary, 0.0, default_binary_spins());
        let mut objects = GpuObjectsUniform::zeroed();
        objects.num_objects = scene.len() as i32;
        for (i, object) in scene.iter().enumerate() {
            objects.pos_radius[i] = object.position.extend(object.radius).into();
            objects.color[i] = object.color.into();
            objects.mass[i][0] = object.mass;
            objects.spin[i] = object.spin.extend(0.0).into();
        }
        let disk = build_disk_uniform(&DiskConfigUniform {
            spin: KERR_SPIN,
            binary_enabled: binary,
            ..DiskConfigUniform::default()
        });
        let d_objects = cuda.clone_htod(bytemuck::bytes_of(&objects));
        let d_disk = cuda.clone_htod(bytemuck::bytes_of(&disk));
        for (width, height) in [(400u32, 300u32), (960, 540)] {
            let camera = GpuCameraUniform {
                pos: cam.position().into(),
                right: cam.right().into(),
                up: cam.up().into(),
                forward: cam.forward().into(),
                tan_half_fov: cam.tan_half_fov(),
                aspect: width as f32 / height as f32,
                max_iter: cam.max_iter,
                frequency_ghz: cam.frequency_ghz,
                faraday_depth: cam.faraday_depth,
                conversion_depth: cam.conversion_depth,
                ..GpuCameraUniform::zeroed()
            };
            let d_camera = cuda.clone_htod(bytemuck::bytes_of(&camera));
            let cfg = ray_launch_config(width, height, !binary);
            let mut outputs =
                [0, 1].map(|_| cuda.alloc_zeros::<f32>((width * height * 4) as usize));
            let mut times = [Vec::new(), Vec::new()];
            let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
            for sample in 0..23 {
                for (variant, output) in outputs.iter_mut().enumerate() {
                    let kernel = [&cuda.geodesic_experiments, &cuda.geodesic][variant];
                    let start = cuda.stream.record_event(timing).unwrap();
                    let mut builder = cuda.stream.launch_builder(kernel);
                    builder.arg(output);
                    builder.arg(&d_camera);
                    builder.arg(&d_disk);
                    builder.arg(&d_objects);
                    builder.arg(&sky);
                    builder.arg(&width);
                    builder.arg(&height);
                    builder.arg(&2u32);
                    builder.arg(&1u32);
                    if variant == 0 {
                        builder.arg(&4u32);
                    }
                    unsafe { builder.launch(cfg).unwrap() };
                    drop(builder);
                    let end = cuda.stream.record_event(timing).unwrap();
                    end.synchronize().unwrap();
                    // Three warm-up launches per variant.
                    if sample >= 3 {
                        times[variant].push(start.elapsed_ms(&end).unwrap());
                    }
                }
            }
            let [rk4, dp45] = outputs.map(|output| cuda.clone_dtoh(&output));
            assert!(dp45.iter().all(|v| v.is_finite()));
            let differing = rk4
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dp45.as_chunks::<4>().0)
                .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| (x - y).abs() > 1.0 / 255.0))
                .count();
            let largest = rk4
                .iter()
                .zip(&dp45)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let [rk4_t, dp45_t] = times.map(|mut t| {
                t.sort_unstable_by(f32::total_cmp);
                (t[t.len() / 2], t[(t.len() * 95).div_ceil(100) - 1])
            });
            println!(
                "{} {width}×{height}: rk4 median {:.1} / p95 {:.1} ms, dp45 median {:.1} / p95 {:.1} ms; \
                 {differing} pixels differ by more than 1/255, largest channel difference {largest:.3}",
                if binary { "binary" } else { "single" },
                rk4_t.0,
                rk4_t.1,
                dp45_t.0,
                dp45_t.1,
            );
        }
    }
}

/// Checklist P1.4: times `bh_geodesic` under a `.maxnreg` register cap, a maximum-L1
/// carveout (each a separate module) and launch shapes, and checks each image against
/// the shipped configuration bit for bit. Caps of 200, 168 and 128 were measured too:
/// they spill 440–792 bytes and run 6% to 3.7× slower.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn launch_tuning_sweep() {
    use crate::simulation::{KERR_SPIN, default_binary_spins, scene_objects};
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let header = ".visible .entry bh_geodesic(";
    let at = super::cuda::PTX.find(header).unwrap();
    let body = at + super::cuda::PTX[at..].find("\n{").unwrap();
    let caps = ["default", "cap 232", "max L1"];
    let kernels: Vec<_> = caps
        .iter()
        .map(|&variant| {
            if variant == "default" {
                return cuda.geodesic.clone();
            }
            let directive = if variant == "cap 232" { "\n.maxnreg 232" } else { "" };
            let ptx = format!(
                "{}{directive}{}",
                &super::cuda::PTX[..body],
                &super::cuda::PTX[body..]
            );
            let module = cuda.context.load_module(cudarc::nvrtc::Ptx::from_src(ptx)).unwrap();
            let f = module.load_function("bh_geodesic").unwrap();
            if variant == "max L1" {
                f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    0,
                )
                .unwrap();
            }
            f
        })
        .collect();
    for (variant, f) in caps.iter().zip(&kernels) {
        println!(
            "{variant}: {} registers, {} local bytes, SASS sm_{}",
            f.num_regs().unwrap(),
            f.local_size_bytes().unwrap(),
            f.binary_version().unwrap()
        );
    }
    let shapes = [(32u32, 4u32), (16, 8), (8, 8), (16, 16)];
    let cam = crate::camera::OrbitalCamera::default();
    let sky: CudaSlice<u8> = cuda.clone_htod(bytemuck::cast_slice(&[
        0.2_f32, 0.3, 0.9, 1.0, 0.9, 0.5, 0.2, 1.0,
    ]));
    for (binary, width, height) in [
        (false, 400u32, 300u32),
        (false, 960, 540),
        (true, 400, 300),
        (true, 960, 540),
    ] {
        let scene = scene_objects(KERR_SPIN, false, binary, 0.0, default_binary_spins());
        let mut objects = GpuObjectsUniform::zeroed();
        objects.num_objects = scene.len() as i32;
        for (i, object) in scene.iter().enumerate() {
            objects.pos_radius[i] = object.position.extend(object.radius).into();
            objects.color[i] = object.color.into();
            objects.mass[i][0] = object.mass;
            objects.spin[i] = object.spin.extend(0.0).into();
        }
        let disk = build_disk_uniform(&DiskConfigUniform {
            spin: KERR_SPIN,
            binary_enabled: binary,
            ..DiskConfigUniform::default()
        });
        let camera = GpuCameraUniform {
            pos: cam.position().into(),
            right: cam.right().into(),
            up: cam.up().into(),
            forward: cam.forward().into(),
            tan_half_fov: cam.tan_half_fov(),
            aspect: width as f32 / height as f32,
            max_iter: cam.max_iter,
            frequency_ghz: cam.frequency_ghz,
            faraday_depth: cam.faraday_depth,
            conversion_depth: cam.conversion_depth,
            ..GpuCameraUniform::zeroed()
        };
        let d_objects = cuda.clone_htod(bytemuck::bytes_of(&objects));
        let d_disk = cuda.clone_htod(bytemuck::bytes_of(&disk));
        let d_camera = cuda.clone_htod(bytemuck::bytes_of(&camera));
        let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
        let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let run = |output: &mut CudaSlice<f32>,
                   kernel: &cudarc::driver::CudaFunction,
                   cfg: LaunchConfig| {
            let start = cuda.stream.record_event(timing).unwrap();
            let mut builder = cuda.stream.launch_builder(kernel);
            builder.arg(output);
            builder.arg(&d_camera);
            builder.arg(&d_disk);
            builder.arg(&d_objects);
            builder.arg(&sky);
            builder.arg(&width);
            builder.arg(&height);
            builder.arg(&2u32);
            builder.arg(&1u32);
            unsafe { builder.launch(cfg).unwrap() };
            drop(builder);
            let end = cuda.stream.record_event(timing).unwrap();
            end.synchronize().unwrap();
            start.elapsed_ms(&end).unwrap()
        };
        run(
            &mut output,
            &cuda.geodesic,
            ray_launch_config(width, height, !binary),
        );
        let reference = cuda.clone_dtoh(&output);
        let name = if binary { "binary" } else { "single" };
        // Interleave configurations within each round so drift affects all alike.
        let configs: Vec<(usize, (u32, u32))> = (0..caps.len())
            .flat_map(|c| shapes.iter().map(move |&s| (c, s)))
            .collect();
        let mut times = vec![Vec::new(); configs.len()];
        let mut identical = vec![true; configs.len()];
        for round in 0..16 {
            for (n, &(c, (bw, bh))) in configs.iter().enumerate() {
                let cfg = LaunchConfig {
                    grid_dim: (width.div_ceil(bw), height.div_ceil(bh), 1),
                    block_dim: (bw, bh, 1),
                    shared_mem_bytes: 0,
                };
                let t = run(&mut output, &kernels[c], cfg);
                if round == 0 {
                    let image = cuda.clone_dtoh(&output);
                    identical[n] = image
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                } else {
                    times[n].push(t);
                }
            }
        }
        for (n, &(c, (bw, bh))) in configs.iter().enumerate() {
            let t = &mut times[n];
            t.sort_unstable_by(f32::total_cmp);
            println!(
                "{name} {width}×{height} {} block {bw}×{bh}: median {:.2} ms{}",
                caps[c],
                t[t.len() / 2],
                if identical[n] { "" } else { "  IMAGE DIFFERS" }
            );
        }
    }
}

/// Renders one single-hole frame with `kernel` (the `bh_geodesic` signature, followed by
/// the experiment bits when given) and returns the image and the launch time in
/// milliseconds.
#[cfg(test)]
fn render_single_hole(
    kernel: &cudarc::driver::CudaFunction,
    mode: (f32, crate::simulation::DiskModel, u32),
    elevation: f64,
    (width, height): (u32, u32),
    experiments: Option<u32>,
) -> (Vec<f32>, f32) {
    let cuda = shared_cuda();
    let cam = crate::camera::OrbitalCamera {
        elevation,
        ..Default::default()
    };
    let [d_camera, d_disk, d_objects, sky] = scene_buffers(mode, &cam, (width, height), false);
    let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let start = cuda.stream.record_event(timing).unwrap();
    let mut builder = cuda.stream.launch_builder(kernel);
    builder.arg(&mut output);
    builder.arg(&d_camera);
    builder.arg(&d_disk);
    builder.arg(&d_objects);
    builder.arg(&sky);
    builder.arg(&width);
    builder.arg(&height);
    builder.arg(&2u32);
    builder.arg(&1u32);
    if let Some(experiments) = &experiments {
        builder.arg(experiments);
    } else if takes_tile_order(kernel) {
        builder.arg(&NO_TILE_ORDER);
        builder.arg(&NO_TILE_ORDER);
    }
    unsafe {
        builder
            .launch(ray_launch_config(width, height, true))
            .unwrap()
    };
    drop(builder);
    let end = cuda.stream.record_event(timing).unwrap();
    end.synchronize().unwrap();
    (cuda.clone_dtoh(&output), start.elapsed_ms(&end).unwrap())
}

/// Renders one single-hole frame with `bh_geodesic_diagnostics` and the given experiment
/// bits; returns the image and the per-ray diagnostics.
#[cfg(test)]
fn diagnose_single_hole(
    experiments: u32,
    mode: (f32, crate::simulation::DiskModel, u32),
    cam: &crate::camera::OrbitalCamera,
    (width, height): (u32, u32),
) -> (Vec<f32>, Vec<u32>) {
    let cuda = shared_cuda();
    let kernel = cuda
        .module
        .load_function("bh_geodesic_diagnostics")
        .unwrap();
    let [d_camera, d_disk, d_objects, sky] = scene_buffers(mode, cam, (width, height), false);
    let pixels = (width * height) as usize;
    let mut output = cuda.alloc_zeros::<f32>(pixels * 4);
    let mut diagnostics = cuda.alloc_zeros::<u32>(pixels * RAY_FIELDS);
    let mut builder = cuda.stream.launch_builder(&kernel);
    builder.arg(&mut output);
    builder.arg(&d_camera);
    builder.arg(&d_disk);
    builder.arg(&d_objects);
    builder.arg(&sky);
    builder.arg(&width);
    builder.arg(&height);
    builder.arg(&2u32);
    builder.arg(&1u32);
    builder.arg(&mut diagnostics);
    builder.arg(&experiments);
    unsafe {
        builder
            .launch(ray_launch_config(width, height, true))
            .unwrap()
    };
    drop(builder);
    (cuda.clone_dtoh(&output), cuda.clone_dtoh(&diagnostics))
}

/// Camera, disk, objects and a two-texel sky for a single-hole frame, or the binary
/// when `binary` is set.
#[cfg(test)]
fn scene_buffers(
    (spin, model, polarization_view): (f32, crate::simulation::DiskModel, u32),
    cam: &crate::camera::OrbitalCamera,
    (width, height): (u32, u32),
    binary: bool,
) -> [CudaSlice<u8>; 4] {
    use crate::simulation::{DiskConfig, default_binary_spins, scene_objects};
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let scene = scene_objects(spin, false, binary, 0.0, default_binary_spins());
    let mut objects = GpuObjectsUniform::zeroed();
    objects.num_objects = scene.len() as i32;
    for (i, object) in scene.iter().enumerate() {
        objects.pos_radius[i] = object.position.extend(object.radius).into();
        objects.color[i] = object.color.into();
        objects.mass[i][0] = object.mass;
        objects.spin[i] = object.spin.extend(0.0).into();
    }
    let config = DiskConfig::for_model(model, spin);
    let disk = build_disk_uniform(&DiskConfigUniform {
        spin: config.spin,
        r_outer_rs: config.r_outer_rs,
        model: config.model.as_u32(),
        h_thin: config.h_thin,
        h_hot: config.h_hot,
        r_trunc_rs: config.r_trunc_rs,
        tilt_deg: config.tilt_deg,
        r_bp_rs: config.r_bp_rs,
        twist_deg: config.twist_deg,
        binary_enabled: binary,
    });
    let camera = GpuCameraUniform {
        pos: cam.position().into(),
        right: cam.right().into(),
        up: cam.up().into(),
        forward: cam.forward().into(),
        tan_half_fov: cam.tan_half_fov(),
        aspect: width as f32 / height as f32,
        max_iter: cam.max_iter,
        polarization_view,
        frequency_ghz: cam.frequency_ghz,
        faraday_depth: cam.faraday_depth,
        conversion_depth: cam.conversion_depth,
        ..GpuCameraUniform::zeroed()
    };
    let sky: CudaSlice<u8> = cuda.clone_htod(bytemuck::cast_slice(&[
        0.2_f32, 0.3, 0.9, 1.0, 0.9, 0.5, 0.2, 1.0,
    ]));
    [
        cuda.clone_htod(bytemuck::bytes_of(&camera)),
        cuda.clone_htod(bytemuck::bytes_of(&disk)),
        cuda.clone_htod(bytemuck::bytes_of(&objects)),
        sky,
    ]
}

/// Checklist P1.9: the default decoupled transfer (Hermite dense output, the step's
/// plasma split into constant cells, the geodesic step free of the disk limit) and the
/// legacy coupled stepping (experiment bit 3), each against a coupled reference whose
/// cells are 16 times shorter. A coupled run with cells 8 times shorter and a decoupled
/// run at the reference's refinement check that the reference has converged.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn decoupled_transfer_against_a_refined_reference() {
    use crate::simulation::{DiskModel, KERR_SPIN};
    const COUPLED: u32 = 8;
    const REFINED: u32 = 4 << 4;
    let size = (160u32, 120u32);
    let default = crate::camera::OrbitalCamera::default().elevation;
    let scenes = [
        ((KERR_SPIN, DiskModel::ThinNt, 2u32), default),
        ((KERR_SPIN, DiskModel::ThinNt, 0), 0.2),
        ((0.5, DiskModel::TruncatedHotFlow, 5), default),
        ((-0.9, DiskModel::WarpedThin, 0), 0.4),
    ];
    let stokes = |ray: &[u32]| -> [f64; 4] {
        std::array::from_fn(|k| f64::from(f32::from_bits(ray[14 + k])))
    };
    for (mode, elevation) in scenes {
        let cam = crate::camera::OrbitalCamera {
            elevation,
            max_iter: 200_000,
            ..Default::default()
        };
        let run = |experiments| diagnose_single_hole(experiments, mode.clone(), &cam, size);
        let reference = run(COUPLED | REFINED);
        let peak = reference
            .1
            .as_chunks::<RAY_FIELDS>()
            .0
            .iter()
            .map(|ray| stokes(ray)[0])
            .fold(0.0, f64::max);
        println!("{mode:?} elevation {elevation:.2}: reference peak intensity {peak:.3e}");
        for (name, experiments) in [
            ("decoupled", 0),
            ("coupled", COUPLED),
            ("coupled, cells / 8", COUPLED | 3 << 4),
            ("decoupled, cells / 16", REFINED),
        ] {
            let (image, rays) = run(experiments);
            let rays = rays.as_chunks::<RAY_FIELDS>().0;
            let reference_rays = reference.1.as_chunks::<RAY_FIELDS>().0;
            let (mut steps, mut plasma, mut exits, mut limited) = (0u64, 0u64, 0, 0);
            let (mut absolute, mut relative) = (Vec::new(), Vec::new());
            for (ray, exact) in rays.iter().zip(reference_rays) {
                steps += u64::from(ray[1]);
                plasma += u64::from(ray[12]);
                limited += usize::from(ray[7] == 0);
                if ray[7] != exact[7] {
                    exits += 1;
                    continue;
                }
                let (s, e) = (stokes(ray), stokes(exact));
                absolute.push((0..4).map(|k| (s[k] - e[k]).abs()).fold(0.0, f64::max) / peak);
                if e[0] > 1.0e-3 * peak {
                    relative.push((s[0] - e[0]).abs() / e[0]);
                }
            }
            let tail = |mut v: Vec<f64>| {
                v.sort_unstable_by(f64::total_cmp);
                let at = |q: f64| v.get(((v.len() as f64 * q) as usize).min(v.len().max(1) - 1));
                (
                    at(0.99).copied().unwrap_or(0.0),
                    v.last().copied().unwrap_or(0.0),
                )
            };
            let (a99, amax) = tail(absolute);
            let (r99, rmax) = tail(relative);
            let differences: Vec<f32> = image
                .iter()
                .zip(&reference.0)
                .map(|(a, b)| (a - b).abs())
                .collect();
            let pixels = differences
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|d| d.iter().any(|&x| x > 1.0 / 255.0))
                .count();
            let largest = differences.iter().copied().fold(0.0, f32::max);
            println!(
                "  {name}: {steps} steps, {plasma} plasma steps, {limited} at the iteration \
                 limit, {exits} exits differ; Stokes error / peak p99 {a99:.2e} max {amax:.2e}; \
                 relative intensity error p99 {r99:.2e} max {rmax:.2e}; {pixels} pixels differ \
                 by more than 1/255, largest channel {largest:.4}"
            );
        }
    }
}

/// Checklist P1.9: frame time of the decoupled and the legacy coupled transfer in the
/// same experiments kernel, with and without far-field steps (bit 1 turns them off).
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn decoupled_transfer_benchmark() {
    use crate::simulation::{DiskModel, KERR_SPIN};
    let cuda = shared_cuda();
    let kernel = &cuda.geodesic_experiments;
    let default = crate::camera::OrbitalCamera::default().elevation;
    let variants = [
        ("coupled, capped steps", 10u32),
        ("decoupled, capped steps", 2),
        ("coupled", 8),
        ("decoupled", 0),
    ];
    for (mode, elevation) in [
        ((KERR_SPIN, DiskModel::ThinNt, 0u32), default),
        ((KERR_SPIN, DiskModel::ThinNt, 2), default),
        ((0.5, DiskModel::TruncatedHotFlow, 5), default),
        ((KERR_SPIN, DiskModel::ThinNt, 0), 0.2),
    ] {
        for size in [(400u32, 300u32), (960, 540)] {
            let mut times = vec![Vec::new(); variants.len()];
            let mut images = vec![Vec::new(); variants.len()];
            for round in 0..20 {
                for (n, (_, experiments)) in variants.iter().enumerate() {
                    let (image, t) = render_single_hole(
                        kernel,
                        mode.clone(),
                        elevation,
                        size,
                        Some(*experiments),
                    );
                    if round >= 3 {
                        times[n].push(t);
                    }
                    images[n] = image;
                }
            }
            let medians: Vec<String> = variants
                .iter()
                .zip(times)
                .zip(&images)
                .map(|(((name, _), mut t), image)| {
                    t.sort_unstable_by(f32::total_cmp);
                    let largest = image
                        .iter()
                        .zip(&images[0])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    format!(
                        "{name} {:.2} ms (largest channel change {largest:.4})",
                        t[t.len() / 2]
                    )
                })
                .collect();
            println!(
                "{mode:?} elevation {elevation:.2} {}×{}: {}",
                size.0,
                size.1,
                medians.join("; ")
            );
        }
    }
}

/// Checklist P1.2: across spins, disk models (hot flow and warped disk included),
/// polarization views and camera elevations, the single-source kernel renders
/// `bh_geodesic`'s image bit for bit, and in every thermal-only mode the scalar kernel
/// stays within 1/255 of it in every channel.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn specialised_kernels_match_bh_geodesic() {
    use crate::simulation::DiskModel;
    let cuda = shared_cuda();
    let mut scalar_largest = 0.0_f32;
    for spin in [0.0_f32, 0.82, -0.99, 0.999] {
        for model in [
            DiskModel::ThinNt,
            DiskModel::TruncatedHotFlow,
            DiskModel::SlimFunnel,
            DiskModel::WarpedThin,
        ] {
            for polarization_view in [0u32, 2, 5] {
                for elevation in [0.15, std::f64::consts::FRAC_PI_2 + 0.5] {
                    let mode = (spin, model.clone(), polarization_view);
                    let size = (160, 120);
                    let (generic, _) =
                        render_single_hole(&cuda.geodesic, mode.clone(), elevation, size, None);
                    let (single, _) = render_single_hole(
                        &cuda.geodesic_single,
                        mode.clone(),
                        elevation,
                        size,
                        None,
                    );
                    assert!(
                        generic
                            .iter()
                            .zip(&single)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "spin {spin} {model:?} view {polarization_view} elevation {elevation}"
                    );
                    if polarization_view != 0 || model == DiskModel::TruncatedHotFlow {
                        continue;
                    }
                    let (scalar, _) =
                        render_single_hole(&cuda.geodesic_scalar, mode, elevation, size, None);
                    let largest = generic
                        .iter()
                        .zip(&scalar)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        largest <= 1.0 / 255.0,
                        "scalar: spin {spin} {model:?} elevation {elevation}: {largest}"
                    );
                    scalar_largest = scalar_largest.max(largest);
                }
            }
        }
    }
    println!("scalar kernel: largest channel difference {scalar_largest:.5}");
}

/// Checklist P1.2: register use and time of the specialised single-hole kernels against
/// `bh_geodesic`, launches interleaved.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn specialised_kernel_benchmark() {
    use crate::simulation::{DiskModel, KERR_SPIN};
    let cuda = shared_cuda();
    let kernels = [
        ("bh_geodesic", &cuda.geodesic),
        ("bh_geodesic_single", &cuda.geodesic_single),
        ("bh_geodesic_scalar", &cuda.geodesic_scalar),
    ];
    for (name, f) in kernels {
        println!(
            "{name}: {} registers, {} local bytes per thread",
            f.num_regs().unwrap(),
            f.local_size_bytes().unwrap()
        );
    }
    let elevation = crate::camera::OrbitalCamera::default().elevation;
    for size in [(400u32, 300u32), (960, 540)] {
        let mode = (KERR_SPIN, DiskModel::ThinNt, 0u32);
        let mut times = vec![Vec::new(); kernels.len()];
        let mut images = vec![Vec::new(); kernels.len()];
        for round in 0..20 {
            for (n, (_, f)) in kernels.iter().enumerate() {
                let (image, t) = render_single_hole(f, mode.clone(), elevation, size, None);
                if round >= 3 {
                    times[n].push(t);
                }
                images[n] = image;
            }
        }
        for (((name, _), mut t), image) in kernels.iter().zip(times).zip(&images) {
            t.sort_unstable_by(f32::total_cmp);
            let differing = image
                .as_chunks::<4>()
                .0
                .iter()
                .zip(images[0].as_chunks::<4>().0)
                .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| (x - y).abs() > 1.0 / 255.0))
                .count();
            let largest = image
                .iter()
                .zip(&images[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "{name} {}×{}: median {:.2} ms; {differing} pixels differ from bh_geodesic by \
                 more than 1/255, largest channel difference {largest:.4}",
                size.0,
                size.1,
                t[t.len() / 2]
            );
        }
    }
}

/// Checklist P1.7: every pixel of a single-hole frame, traced from the GPU's own
/// initial state by the separated binary64 solution (`black_hole::separated`), against
/// the diagnostics kernel's exit and sky direction. No pixel may escape on one side
/// and be captured on the other, except in the GPU's near-critical band and where the
/// opaque disk stops the GPU ray. The median direction error must stay below 1e-6 rad
/// and the 99th percentile below 2e-5 rad (measured: at most 2.3e-7 and 7.9e-6); the
/// maximum is printed, not gated.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn gpu_escapes_match_the_separated_solution() {
    use crate::simulation::{DiskConfig, DiskModel, default_binary_spins, scene_objects};
    use black_hole::separated::{Method, Outcome, Unresolved, direction, propagate};
    const ESCAPED: u32 = 7;
    const OPAQUE: u32 = 8;
    const NEAR_CRITICAL: u32 = 10;
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let (width, height) = (160u32, 120u32);
    let pixels = (width * height) as usize;
    let sky: CudaSlice<u8> = cuda.clone_htod(bytemuck::cast_slice(&[
        0.2_f32, 0.3, 0.9, 1.0, 0.9, 0.5, 0.2, 1.0,
    ]));
    let diagnostics_kernel = cuda
        .module
        .load_function("bh_geodesic_diagnostics")
        .unwrap();
    let pixel_kernel = cuda.module.load_function("bh_test_pixel_ray").unwrap();
    // Experiment bit 3 restores the coupled transfer, whose disk limit shortens the
    // geodesic step (checklist P1.9); bit 9 adds the legs that end at the disk's band.
    let runs = [0.0_f32, 0.5, -0.9, 0.99]
        .into_iter()
        .flat_map(|s| [(s, 0u32), (s, 8), (s, 512)]);
    for (spin, experiments) in runs {
        for elevation in [std::f64::consts::FRAC_PI_2 - 0.1, 0.4] {
            let scene = scene_objects(spin, false, false, 0.0, default_binary_spins());
            let mut objects = GpuObjectsUniform::zeroed();
            objects.num_objects = scene.len() as i32;
            for (i, object) in scene.iter().enumerate() {
                objects.pos_radius[i] = object.position.extend(object.radius).into();
                objects.color[i] = object.color.into();
                objects.mass[i][0] = object.mass;
                objects.spin[i] = object.spin.extend(0.0).into();
            }
            let config = DiskConfig::for_model(DiskModel::ThinNt, spin);
            let disk = build_disk_uniform(&DiskConfigUniform {
                spin: config.spin,
                binary_enabled: false,
                ..DiskConfigUniform::default()
            });
            let cam = crate::camera::OrbitalCamera {
                radius: 24.0,
                elevation,
                azimuth: 0.7,
                ..Default::default()
            };
            let camera = GpuCameraUniform {
                pos: cam.position().into(),
                right: cam.right().into(),
                up: cam.up().into(),
                forward: cam.forward().into(),
                tan_half_fov: cam.tan_half_fov(),
                aspect: width as f32 / height as f32,
                max_iter: cam.max_iter,
                frequency_ghz: cam.frequency_ghz,
                faraday_depth: cam.faraday_depth,
                conversion_depth: cam.conversion_depth,
                ..GpuCameraUniform::zeroed()
            };
            let d_objects = cuda.clone_htod(bytemuck::bytes_of(&objects));
            let d_disk = cuda.clone_htod(bytemuck::bytes_of(&disk));
            let d_camera = cuda.clone_htod(bytemuck::bytes_of(&camera));
            let mut image = cuda.alloc_zeros::<f32>(pixels * 4);
            let mut diagnostics = cuda.alloc_zeros::<u32>(pixels * RAY_FIELDS);
            let mut launch = cuda.stream.launch_builder(&diagnostics_kernel);
            launch.arg(&mut image);
            launch.arg(&d_camera);
            launch.arg(&d_disk);
            launch.arg(&d_objects);
            launch.arg(&sky);
            launch.arg(&width);
            launch.arg(&height);
            launch.arg(&2u32);
            launch.arg(&1u32);
            launch.arg(&mut diagnostics);
            launch.arg(&experiments);
            unsafe {
                launch
                    .launch(ray_launch_config(width, height, true))
                    .unwrap()
            };
            drop(launch);
            let rays = cuda.clone_dtoh(&diagnostics);
            let input: Vec<f32> = (0..pixels as u32)
                .flat_map(|i| {
                    [
                        (i % width) as f32,
                        (i / width) as f32,
                        width as f32,
                        height as f32,
                    ]
                })
                .collect();
            let d_pixels = cuda.clone_htod(&input);
            let mut d_states = cuda.alloc_zeros::<f32>(pixels * 12);
            let count = pixels as u32;
            let mut launch = cuda.stream.launch_builder(&pixel_kernel);
            launch.arg(&d_camera);
            launch.arg(&d_objects);
            launch.arg(&d_pixels);
            launch.arg(&mut d_states);
            launch.arg(&count);
            let cfg = LaunchConfig {
                grid_dim: (count.div_ceil(64), 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { launch.launch(cfg).unwrap() };
            drop(launch);
            let states = cuda.clone_dtoh(&d_states);
            let a = f64::from(spin);
            let mut errors = Vec::new();
            let (mut gpu_only, mut reference_only, mut unresolved) = (0, 0, 0);
            let (mut opaque, mut near_critical) = (0, 0);
            for (i, ray) in rays.as_chunks::<RAY_FIELDS>().0.iter().enumerate() {
                let v: Vec<f64> = states[12 * i..12 * i + 12]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let (pos, p) = ([v[0], v[1], v[2]], [v[4], v[5], v[6], v[7]]);
                let reference = match propagate(a, pos, p, 1600.0, Method::Elliptic) {
                    Err(Unresolved::Unsupported) => {
                        propagate(a, pos, p, 1600.0, Method::Quadrature)
                    }
                    other => other,
                };
                let escaped = ray[7] == ESCAPED;
                near_critical += usize::from(ray[7] == NEAR_CRITICAL);
                opaque += usize::from(ray[7] == OPAQUE);
                match reference {
                    Ok(Outcome::Arrived { position, momentum }) if escaped => {
                        let gpu = [ray[9], ray[10], ray[11]].map(|b| f64::from(f32::from_bits(b)));
                        let length = gpu.iter().map(|x| x * x).sum::<f64>().sqrt();
                        let exact = direction(a, position, momentum);
                        let dot: f64 = (0..3).map(|k| gpu[k] / length * exact[k]).sum();
                        let cross = [
                            gpu[1] * exact[2] - gpu[2] * exact[1],
                            gpu[2] * exact[0] - gpu[0] * exact[2],
                            gpu[0] * exact[1] - gpu[1] * exact[0],
                        ];
                        let sine = cross.iter().map(|x| x * x).sum::<f64>().sqrt() / length;
                        errors.push(sine.atan2(dot));
                    }
                    Ok(Outcome::Arrived { .. }) if ray[7] != NEAR_CRITICAL && ray[7] != OPAQUE => {
                        reference_only += 1;
                    }
                    Ok(Outcome::Captured) if escaped => gpu_only += 1,
                    Err(_) => unresolved += 1,
                    _ => {}
                }
            }
            errors.sort_unstable_by(f64::total_cmp);
            let at = |q: f64| errors[((errors.len() as f64 * q) as usize).min(errors.len() - 1)];
            println!(
                "spin {spin} elevation {elevation:.2} experiments {experiments}: {} escapes, \
                 direction error median {:.2e} \
                 p99 {:.2e} max {:.2e} rad, {} above 1e-6; escaped only on the GPU {gpu_only}, \
                 only in the reference {reference_only}; GPU opaque {opaque}, near-critical \
                 {near_critical}; reference unresolved {unresolved}",
                errors.len(),
                at(0.5),
                at(0.99),
                errors[errors.len() - 1],
                errors.iter().filter(|&&e| e > 1.0e-6).count(),
            );
            let scene = format!("spin {spin} elevation {elevation}");
            assert_eq!((gpu_only, reference_only, unresolved), (0, 0, 0), "{scene}");
            assert!(at(0.5) < 1.0e-6 && at(0.99) < 2.0e-5, "{scene}");
        }
    }
}

/// Escape directions of the pixels where the RK4 and Dormand–Prince controllers
/// disagree most in the `--profile-renderer` close-up, against a binary64 RK4
/// reference of the CPU Kerr field (`certified::Kerr`) started from the GPU's own
/// initial state. Diagnostic: prints which controller is closer.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn dp45_disagreements_against_a_binary64_reference() {
    use crate::simulation::{
        DiskConfig, DiskModel, KERR_SPIN, default_binary_spins, scene_objects,
    };
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let (width, height) = (400u32, 300u32);
    // The profile runner's close-up pose, without jitter.
    let cam = crate::camera::OrbitalCamera {
        radius: 24.0,
        elevation: std::f64::consts::FRAC_PI_2 - 0.1,
        azimuth: 0.0,
        ..Default::default()
    };
    let camera = GpuCameraUniform {
        pos: cam.position().into(),
        right: cam.right().into(),
        up: cam.up().into(),
        forward: cam.forward().into(),
        tan_half_fov: cam.tan_half_fov(),
        aspect: width as f32 / height as f32,
        max_iter: cam.max_iter,
        polarization_view: 2,
        frequency_ghz: cam.frequency_ghz,
        faraday_depth: cam.faraday_depth,
        conversion_depth: cam.conversion_depth,
        ..GpuCameraUniform::zeroed()
    };
    let config = DiskConfig::for_model(DiskModel::TruncatedHotFlow, KERR_SPIN);
    let disk = build_disk_uniform(&DiskConfigUniform {
        spin: config.spin,
        r_outer_rs: config.r_outer_rs,
        model: config.model.as_u32(),
        h_thin: config.h_thin,
        h_hot: config.h_hot,
        r_trunc_rs: config.r_trunc_rs,
        tilt_deg: config.tilt_deg,
        r_bp_rs: config.r_bp_rs,
        twist_deg: config.twist_deg,
        binary_enabled: false,
    });
    let scene = scene_objects(KERR_SPIN, false, false, 0.0, default_binary_spins());
    assert_eq!(scene.len(), 1);
    let mut objects = GpuObjectsUniform::zeroed();
    objects.num_objects = 1;
    objects.pos_radius[0] = scene[0].position.extend(scene[0].radius).into();
    objects.color[0] = scene[0].color.into();
    objects.mass[0][0] = scene[0].mass;
    objects.spin[0] = scene[0].spin.extend(0.0).into();
    let d_camera = cuda.clone_htod(bytemuck::bytes_of(&camera));
    let d_disk = cuda.clone_htod(bytemuck::bytes_of(&disk));
    let d_objects = cuda.clone_htod(bytemuck::bytes_of(&objects));
    let sky: CudaSlice<u8> = cuda.clone_htod(bytemuck::cast_slice(&[
        0.2_f32, 0.3, 0.9, 1.0, 0.9, 0.5, 0.2, 1.0,
    ]));

    // Escape direction per pixel, or None, for the RK4 (4) and default DP45 (0) controllers.
    let diagnostics_kernel = cuda
        .module
        .load_function("bh_geodesic_diagnostics")
        .unwrap();
    let directions = [4u32, 0].map(|experiments| {
        let pixels = (width * height) as usize;
        let mut image = cuda.alloc_zeros::<f32>(pixels * 4);
        let mut diagnostics = cuda.alloc_zeros::<u32>(pixels * RAY_FIELDS);
        let mut launch = cuda.stream.launch_builder(&diagnostics_kernel);
        launch.arg(&mut image);
        launch.arg(&d_camera);
        launch.arg(&d_disk);
        launch.arg(&d_objects);
        launch.arg(&sky);
        launch.arg(&width);
        launch.arg(&height);
        launch.arg(&2u32);
        launch.arg(&1u32);
        launch.arg(&mut diagnostics);
        launch.arg(&experiments);
        unsafe {
            launch
                .launch(ray_launch_config(width, height, true))
                .unwrap()
        };
        drop(launch);
        let data = cuda.clone_dtoh(&diagnostics);
        // RayDiagnostics: exit at field 7 (7 = escaped), sky direction at 9..12.
        data.as_chunks::<RAY_FIELDS>()
            .0
            .iter()
            .map(|d| (d[7] == 7).then(|| [9, 10, 11].map(|i| f64::from(f32::from_bits(d[i])))))
            .collect::<Vec<_>>()
    });
    let angle = |a: [f64; 3], b: [f64; 3]| {
        let dot: f64 = (0..3).map(|i| a[i] * b[i]).sum();
        let norm = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        (dot / (norm(a) * norm(b))).clamp(-1.0, 1.0).acos()
    };
    let mut disagreements: Vec<(f64, u32)> = (0..width * height)
        .filter_map(
            |i| match (directions[0][i as usize], directions[1][i as usize]) {
                (Some(a), Some(b)) => Some((angle(a, b), i)),
                _ => None,
            },
        )
        .collect();
    disagreements.sort_by(|a, b| b.0.total_cmp(&a.0));
    // The 16 largest disagreements, then four ordinary pixels as a set-up check.
    let mut chosen: Vec<u32> = disagreements.iter().take(16).map(|d| d.1).collect();
    let n = disagreements.len();
    chosen.extend([n / 5, 2 * n / 5, 3 * n / 5, 4 * n / 5].map(|k| disagreements[k].1));

    let pixel_input: Vec<f32> = chosen
        .iter()
        .flat_map(|&i| {
            [
                (i % width) as f32,
                (i / width) as f32,
                width as f32,
                height as f32,
            ]
        })
        .collect();
    let d_pixels = cuda.clone_htod(&pixel_input);
    let mut d_states = cuda.alloc_zeros::<f32>(chosen.len() * 12);
    let pixel_kernel = cuda.module.load_function("bh_test_pixel_ray").unwrap();
    let mut launch = cuda.stream.launch_builder(&pixel_kernel);
    launch.arg(&d_camera);
    launch.arg(&d_objects);
    launch.arg(&d_pixels);
    launch.arg(&mut d_states);
    let count = chosen.len() as u32;
    launch.arg(&count);
    unsafe {
        launch
            .launch(LaunchConfig {
                grid_dim: (count, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap()
    };
    drop(launch);
    let states = cuda.clone_dtoh(&d_states);

    let spin = scene[0].spin.as_dvec3().to_array();
    let kerr = black_hole::certified::Kerr::new(spin).unwrap();
    let horizon = 1.0 + (1.0 - spin.iter().map(|a| a * a).sum::<f64>()).sqrt();
    let reference = |start, factor| binary64_reference(&kerr, horizon, start, factor);
    let (mut rk4_closer, mut dp45_closer) = (0, 0);
    for (n, &i) in chosen.iter().enumerate() {
        let v: Vec<f64> = states[12 * n..12 * n + 12]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let start = [
            v[0], v[1], v[2], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11],
        ];
        let (rk4, dp45) = (
            directions[0][i as usize].unwrap(),
            directions[1][i as usize].unwrap(),
        );
        let (x, y) = (i % width, i / width);
        let (Some(coarse), Some(fine)) = (reference(start, 0.004), reference(start, 0.002)) else {
            println!("({x}, {y}): reference reached the horizon");
            continue;
        };
        let converged = angle(coarse, fine);
        let (e_rk4, e_dp45) = (angle(rk4, fine), angle(dp45, fine));
        println!(
            "({x:3}, {y:3}): controllers differ {:.2e} rad; error rk4 {e_rk4:.2e}, \
             dp45 {e_dp45:.2e}; reference step-halving change {converged:.1e}",
            angle(rk4, dp45)
        );
        assert!(converged < 1.0e-6, "reference not converged at ({x}, {y})");
        if n < 16 {
            if e_dp45 < e_rk4 {
                dp45_closer += 1;
            } else {
                rk4_closer += 1;
            }
        } else {
            // Ordinary pixels: both controllers agree with the reference.
            assert!(e_rk4.max(e_dp45) < 1.0e-3, "set-up mismatch at ({x}, {y})");
        }
    }
    println!("largest disagreements: dp45 closer at {dp45_closer}, rk4 closer at {rk4_closer}");
}

/// Binary64 RK4 on the CPU Kerr field with steps of `factor` times horizon clearance
/// over speed, until the coordinate radius passes 1600 as in the renderer. Returns the
/// escape direction, or None if the ray nears the horizon.
#[cfg(test)]
fn binary64_reference(
    kerr: &black_hole::certified::Kerr,
    horizon: f64,
    start: [f64; 11],
    factor: f64,
) -> Option<[f64; 3]> {
    let mut s = start;
    let add = |s: [f64; 11], d: [f64; 11], h: f64| std::array::from_fn(|i| s[i] + h * d[i]);
    for _ in 0..50_000_000 {
        let k1 = kerr.phase_rhs(s);
        if s[..3].iter().map(|x| x * x).sum::<f64>().sqrt() > 1600.0 {
            return Some([k1[0], k1[1], k1[2]]);
        }
        let clearance = kerr.radius([s[0], s[1], s[2]]) - horizon;
        if clearance < 1.0e-3 {
            return None;
        }
        let speed = k1[..3].iter().map(|x| x * x).sum::<f64>().sqrt();
        let h = factor * clearance / speed;
        let k2 = kerr.phase_rhs(add(s, k1, 0.5 * h));
        let k3 = kerr.phase_rhs(add(s, k2, 0.5 * h));
        let k4 = kerr.phase_rhs(add(s, k3, h));
        s = std::array::from_fn(|i| s[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    }
    None
}

/// Guarded early capture (checklist P0.3) must not change the image. Renders each
/// scene with the default kernel options and with the full trace (bit 0) through the
/// diagnostics kernel and requires bit-identical output, across spins up to the
/// |a| <= 0.995 guard edge and the 0.999 fallback, every disk model, intensity, EVPA
/// and circular-polarization views, cameras near the pole and just above and below
/// the disk, and the binary fallback. A sample of early-captured pixels is also traced
/// from the GPU's initial state in binary64 on the CPU Kerr field; none may escape.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn early_capture_matches_the_full_trace() {
    use crate::simulation::{DiskConfig, DiskModel, default_binary_spins, scene_objects};
    const EARLY_CAPTURE: u32 = 9;
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let (width, height) = (160u32, 120u32);
    let pixels = (width * height) as usize;
    let sky: CudaSlice<u8> = cuda.clone_htod(bytemuck::cast_slice(&[
        0.2_f32, 0.3, 0.9, 1.0, 0.9, 0.5, 0.2, 1.0,
    ]));
    let diagnostics_kernel = cuda
        .module
        .load_function("bh_geodesic_diagnostics")
        .unwrap();
    let pixel_kernel = cuda.module.load_function("bh_test_pixel_ray").unwrap();
    let models = [
        DiskModel::ThinNt,
        DiskModel::TruncatedHotFlow,
        DiskModel::SlimFunnel,
        DiskModel::WarpedThin,
    ];
    let elevations = [
        0.15,
        std::f64::consts::FRAC_PI_2 - 0.1,
        std::f64::consts::FRAC_PI_2 + 0.5,
    ];
    let mut checked = 0;
    for spin in [0.0_f32, 0.82, -0.82, 0.99, -0.99, 0.995, -0.995, 0.999] {
        let mut early_total = 0;
        for binary in [false, true] {
            if binary && spin != 0.82 {
                continue;
            }
            let scene = scene_objects(spin, false, binary, 0.0, default_binary_spins());
            let mut objects = GpuObjectsUniform::zeroed();
            objects.num_objects = scene.len() as i32;
            for (i, object) in scene.iter().enumerate() {
                objects.pos_radius[i] = object.position.extend(object.radius).into();
                objects.color[i] = object.color.into();
                objects.mass[i][0] = object.mass;
                objects.spin[i] = object.spin.extend(0.0).into();
            }
            let d_objects = cuda.clone_htod(bytemuck::bytes_of(&objects));
            let mut binary_early = 0;
            for model in &models {
                let config = DiskConfig::for_model(model.clone(), spin);
                let disk = build_disk_uniform(&DiskConfigUniform {
                    spin: config.spin,
                    r_outer_rs: config.r_outer_rs,
                    model: config.model.as_u32(),
                    h_thin: config.h_thin,
                    h_hot: config.h_hot,
                    r_trunc_rs: config.r_trunc_rs,
                    tilt_deg: config.tilt_deg,
                    r_bp_rs: config.r_bp_rs,
                    twist_deg: config.twist_deg,
                    binary_enabled: binary,
                });
                let d_disk = cuda.clone_htod(bytemuck::bytes_of(&disk));
                for elevation in elevations {
                    for polarization_view in [0u32, 2, 5] {
                        let cam = crate::camera::OrbitalCamera {
                            radius: 24.0,
                            elevation,
                            azimuth: 0.7,
                            ..Default::default()
                        };
                        let camera = GpuCameraUniform {
                            pos: cam.position().into(),
                            right: cam.right().into(),
                            up: cam.up().into(),
                            forward: cam.forward().into(),
                            tan_half_fov: cam.tan_half_fov(),
                            aspect: width as f32 / height as f32,
                            max_iter: cam.max_iter,
                            polarization_view,
                            frequency_ghz: cam.frequency_ghz,
                            faraday_depth: cam.faraday_depth,
                            conversion_depth: cam.conversion_depth,
                            ..GpuCameraUniform::zeroed()
                        };
                        let d_camera = cuda.clone_htod(bytemuck::bytes_of(&camera));
                        let [(early_image, early_rays), (full_image, _)] =
                            [0u32, 1].map(|experiments| {
                                let mut image = cuda.alloc_zeros::<f32>(pixels * 4);
                                let mut diagnostics = cuda.alloc_zeros::<u32>(pixels * RAY_FIELDS);
                                let mut launch = cuda.stream.launch_builder(&diagnostics_kernel);
                                launch.arg(&mut image);
                                launch.arg(&d_camera);
                                launch.arg(&d_disk);
                                launch.arg(&d_objects);
                                launch.arg(&sky);
                                launch.arg(&width);
                                launch.arg(&height);
                                launch.arg(&2u32);
                                launch.arg(&1u32);
                                launch.arg(&mut diagnostics);
                                launch.arg(&experiments);
                                let cfg = ray_launch_config(width, height, !binary);
                                unsafe { launch.launch(cfg).unwrap() };
                                drop(launch);
                                (cuda.clone_dtoh(&image), cuda.clone_dtoh(&diagnostics))
                            });
                        let differing = early_image
                            .iter()
                            .zip(&full_image)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        assert_eq!(
                            differing, 0,
                            "spin {spin}, binary {binary}, {model:?}, elevation {elevation}, view {polarization_view}"
                        );
                        let early: Vec<usize> = early_rays
                            .as_chunks::<RAY_FIELDS>()
                            .0
                            .iter()
                            .enumerate()
                            .filter(|(_, d)| d[7] == EARLY_CAPTURE)
                            .map(|(i, _)| i)
                            .collect();
                        if binary {
                            binary_early += early.len();
                            continue;
                        }
                        early_total += early.len();
                        if early.is_empty() || polarization_view != 0 {
                            continue;
                        }
                        // Independent check of four early-captured pixels.
                        let chosen: Vec<u32> =
                            (0..4).map(|k| early[k * early.len() / 4] as u32).collect();
                        let input: Vec<f32> = chosen
                            .iter()
                            .flat_map(|&i| {
                                [
                                    (i % width) as f32,
                                    (i / width) as f32,
                                    width as f32,
                                    height as f32,
                                ]
                            })
                            .collect();
                        let d_pixels = cuda.clone_htod(&input);
                        let mut d_states = cuda.alloc_zeros::<f32>(chosen.len() * 12);
                        let count = chosen.len() as u32;
                        let mut launch = cuda.stream.launch_builder(&pixel_kernel);
                        launch.arg(&d_camera);
                        launch.arg(&d_objects);
                        launch.arg(&d_pixels);
                        launch.arg(&mut d_states);
                        launch.arg(&count);
                        let one_thread_each = LaunchConfig {
                            grid_dim: (count, 1, 1),
                            block_dim: (1, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe { launch.launch(one_thread_each).unwrap() };
                        drop(launch);
                        let states = cuda.clone_dtoh(&d_states);
                        let kerr =
                            black_hole::certified::Kerr::new(scene[0].spin.as_dvec3().to_array())
                                .unwrap();
                        let a = f64::from(spin);
                        let horizon = 1.0 + (1.0 - a * a).sqrt();
                        for (n, &i) in chosen.iter().enumerate() {
                            let v: Vec<f64> = states[12 * n..12 * n + 12]
                                .iter()
                                .map(|&x| f64::from(x))
                                .collect();
                            let start = [
                                v[0], v[1], v[2], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11],
                            ];
                            assert!(
                                binary64_reference(&kerr, horizon, start, 0.004).is_none(),
                                "early-captured pixel {i} escapes in binary64 at spin {spin}, {model:?}, elevation {elevation}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
            assert_eq!(binary_early, 0, "the binary must keep the full trace");
        }
        println!("spin {spin}: {early_total} early captures; every image identical");
        if spin.abs() > 0.995 {
            assert_eq!(early_total, 0, "spin {spin} is outside the guard");
        } else {
            assert!(early_total > 0, "no early captures at spin {spin}");
        }
    }
    println!("{checked} early-captured pixels confirmed captured in binary64");
}

/// Every state the GPU early-capture guard accepts must pass the CPU certificate,
/// which evaluates the same bound with exact-dyadic-checked intervals. Null states at
/// random Kerr radii between the horizon and 3.9, polar angles with sine above 0.12
/// and random momentum directions, at seven spins up to the guard edge.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU"]
fn the_capture_guard_is_certified_on_the_cpu() {
    const CASES: usize = 20_000;
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let kernel = cuda.module.load_function("bh_test_capture_guard").unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut uniform = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for spin in [0.0_f32, 0.5, -0.5, 0.9, -0.9, 0.995, -0.995] {
        let a = f64::from(spin);
        let horizon = 1.0 + (1.0 - a * a).sqrt();
        let mut states = Vec::with_capacity(CASES);
        while states.len() < CASES {
            // Oblate spheroidal coordinates about +y have Kerr radius r.
            let r = horizon + 0.01 + (3.9 - horizon) * uniform();
            let cos = (2.0 * uniform() - 1.0) * (1.0 - 0.12_f64 * 0.12).sqrt();
            let sin = (1.0 - cos * cos).sqrt();
            let phi = std::f64::consts::TAU * uniform();
            let w = (r * r + a * a).sqrt() * sin;
            let (x, y, z) = (w * phi.cos(), r * cos, w * phi.sin());
            // Null p for g^-1 = eta - 2h l#l#^T, with the backward-ray root p_t > 0.
            let h = r * r * r / (r.powi(4) + a * a * y * y);
            let l = [
                (r * x - a * z) / (r * r + a * a),
                y / r,
                (r * z + a * x) / (r * r + a * a),
            ];
            // A random direction plus an inward pull, so that many states are captured.
            let norm = (x * x + y * y + z * z).sqrt();
            let pull = 6.0 * uniform();
            let p: [f64; 3] =
                std::array::from_fn(|i| 2.0 * uniform() - 1.0 - pull * [x, y, z][i] / norm);
            let s = p.iter().map(|v| v * v).sum::<f64>();
            let u = (0..3).map(|i| l[i] * p[i]).sum::<f64>();
            let pt = (2.0 * h * u + (s + 2.0 * h * (s - u * u)).sqrt()) / (1.0 + 2.0 * h);
            if pt > 1.0e-3 {
                states.push([[x, y, z, a], [pt, p[0], p[1], p[2]]].map(|v| v.map(|c| c as f32)));
            }
        }
        let flat: Vec<f32> = states.iter().flatten().flatten().copied().collect();
        let d_cases = cuda.clone_htod(&flat);
        let mut d_results = cuda.alloc_zeros::<u32>(CASES);
        let count = CASES as u32;
        let mut launch = cuda.stream.launch_builder(&kernel);
        launch.arg(&d_cases);
        launch.arg(&4.0_f32);
        launch.arg(&mut d_results);
        launch.arg(&count);
        let cfg = LaunchConfig {
            grid_dim: (count.div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { launch.launch(cfg).unwrap() };
        drop(launch);
        let gpu = cuda.clone_dtoh(&d_results);
        let (mut captured, mut cpu_only) = (0, 0);
        for (state, &accepted) in states.iter().zip(&gpu) {
            let [[x, y, z, _], p] = *state;
            let certified = black_hole::certified::capture_certified(spin, 4.0, [x, y, z], p);
            if accepted == 1 {
                assert!(
                    certified,
                    "spin {spin}: GPU capture of {state:?} is not certified"
                );
                captured += 1;
            } else if certified {
                cpu_only += 1;
            }
        }
        println!(
            "spin {spin}: GPU captures {captured}/{CASES}, all certified; {cpu_only} more certified only on the CPU (GPU margins)"
        );
        assert!(captured > CASES / 20, "too few captures at spin {spin}");
    }
}

/// Checklist P0.1: a baseline of the production kernels on a fixed scene set at 400×300
/// and 960×540. Each scene runs the kernel the app picks for it and, when `PINNED_PTX`
/// names the PTX of the checklist's pinned revision (e9ce1b95), that revision's
/// `bh_geodesic` in the same rounds, alternating which goes first. Prints the device
/// state, kernel resources, the median and p95 of 30 CUDA-event-timed launches after 10
/// warm-up rounds, and, from a separate diagnostics pass, step, exit and ray-cost counts.
/// Per-launch times go to `target/baseline-profile.csv`.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with -- --ignored --nocapture"]
fn baseline_profile() {
    use crate::{
        camera::OrbitalCamera,
        simulation::{DiskModel, KERR_SPIN},
    };
    use cudarc::driver::CudaFunction;
    use std::fmt::Write as _;
    const WARMUP: usize = 10;
    const SAMPLES: usize = 30;
    let cuda = shared_cuda();
    let device = || {
        std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used",
                "--format=csv,noheader",
            ])
            .output()
            .map_or_else(
                |error| format!("nvidia-smi failed: {error}"),
                |out| String::from_utf8_lossy(&out.stdout).trim().to_owned(),
            )
    };
    println!("device idle: {}", device());
    println!(
        "PTX source SHA256 {}",
        super::cuda::ptx_recorded_sha256().unwrap_or("unrecorded")
    );
    let pinned = std::env::var("PINNED_PTX").ok().map(|path| {
        let ptx = cudarc::nvrtc::Ptx::from_src(std::fs::read_to_string(path).unwrap());
        let module = cuda.context.load_module(ptx).unwrap();
        module.load_function("bh_geodesic").unwrap()
    });
    let current = [
        ("bh_geodesic", &cuda.geodesic),
        ("bh_geodesic_single", &cuda.geodesic_single),
        ("bh_geodesic_scalar", &cuda.geodesic_scalar),
    ];
    for (name, kernel) in current
        .into_iter()
        .chain(pinned.as_ref().map(|kernel| ("pinned bh_geodesic", kernel)))
    {
        println!(
            "{name}: {} registers, {} local bytes, {} resident 128-thread blocks per SM",
            kernel.num_regs().unwrap(),
            kernel.local_size_bytes().unwrap(),
            kernel
                .occupancy_max_active_blocks_per_multiprocessor(128, 0, None)
                .unwrap()
        );
    }

    let at = |elevation| OrbitalCamera {
        elevation,
        ..Default::default()
    };
    let default = OrbitalCamera::default().elevation;
    // The `--profile-renderer` close-up.
    let close_up = OrbitalCamera {
        radius: 24.0,
        elevation: std::f64::consts::FRAC_PI_2 - 0.1,
        ..Default::default()
    };
    let thin = (KERR_SPIN, DiskModel::ThinNt, 0);
    let scenes = [
        ("thin disk", thin.clone(), at(default), false),
        ("thin disk, elevation 0.20", thin.clone(), at(0.2), false),
        (
            "warped disk, spin -0.9, polarized, elevation 0.40",
            (-0.9, DiskModel::WarpedThin, 2),
            at(0.4),
            false,
        ),
        (
            "hot flow close-up, polarized",
            (KERR_SPIN, DiskModel::TruncatedHotFlow, 2),
            close_up,
            false,
        ),
        ("binary", thin, at(default), true),
    ];
    // The kernel `dispatch_geodesic` picks.
    let chosen: Vec<(&str, &CudaFunction)> = scenes
        .iter()
        .map(|(_, (_, model, view), _, binary)| {
            if *binary {
                current[0]
            } else if *view == 0 && *model != DiskModel::TruncatedHotFlow {
                current[2]
            } else {
                current[1]
            }
        })
        .collect();
    let diagnostics_kernel = cuda
        .module
        .load_function("bh_geodesic_diagnostics")
        .unwrap();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let mut csv = String::from("width,height,scene,kernel,round,ms\n");
    for (width, height) in [(400u32, 300u32), (960, 540)] {
        let pixels = (width * height) as usize;
        let buffers: Vec<_> = scenes
            .iter()
            .map(|(_, mode, cam, binary)| {
                scene_buffers(mode.clone(), cam, (width, height), *binary)
            })
            .collect();
        let mut output = cuda.alloc_zeros::<f32>(pixels * 4);
        let launch = |output: &mut CudaSlice<f32>,
                      kernel: &CudaFunction,
                      [camera, disk, objects, sky]: &[CudaSlice<u8>; 4],
                      cfg: LaunchConfig,
                      diagnostics: Option<&mut CudaSlice<u32>>| {
            let production = 0u32;
            let start = cuda.stream.record_event(timing).unwrap();
            let mut builder = cuda.stream.launch_builder(kernel);
            builder.arg(output);
            builder.arg(camera);
            builder.arg(disk);
            builder.arg(objects);
            builder.arg(sky);
            builder.arg(&width);
            builder.arg(&height);
            builder.arg(&2u32);
            builder.arg(&1u32);
            if let Some(diagnostics) = diagnostics {
                builder.arg(diagnostics);
                builder.arg(&production);
            } else if takes_tile_order(kernel) {
                builder.arg(&NO_TILE_ORDER);
                builder.arg(&NO_TILE_ORDER);
            }
            unsafe { builder.launch(cfg).unwrap() };
            drop(builder);
            let end = cuda.stream.record_event(timing).unwrap();
            end.synchronize().unwrap();
            start.elapsed_ms(&end).unwrap()
        };

        let mut times = vec![[Vec::new(), Vec::new()]; scenes.len()];
        for round in 0..WARMUP + SAMPLES {
            if round == WARMUP {
                println!("device under load: {}", device());
            }
            for (n, (scene, _, _, binary)) in scenes.iter().enumerate() {
                for variant in [round % 2, 1 - round % 2] {
                    let (name, kernel, cfg) = match (variant, &pinned) {
                        (0, _) => (
                            chosen[n].0,
                            chosen[n].1,
                            ray_launch_config(width, height, !binary),
                        ),
                        // The pinned revision launched binaries in 16×16 blocks.
                        (_, Some(kernel)) => (
                            "pinned bh_geodesic",
                            kernel,
                            block_launch_config(
                                width,
                                height,
                                if *binary { (16, 16) } else { (32, 4) },
                            ),
                        ),
                        (_, None) => continue,
                    };
                    let ms = launch(&mut output, kernel, &buffers[n], cfg, None);
                    if round >= WARMUP {
                        times[n][variant].push(ms);
                        writeln!(csv, "{width},{height},{scene},{name},{round},{ms}").unwrap();
                    }
                }
            }
        }

        for (n, (scene, _, _, binary)) in scenes.iter().enumerate() {
            let [now, before] = times[n].each_mut().map(|t| {
                t.sort_unstable_by(f32::total_cmp);
                (t.len() == SAMPLES).then(|| {
                    let median = 0.5 * (t[SAMPLES / 2 - 1] + t[SAMPLES / 2]);
                    (median, t[(SAMPLES * 95).div_ceil(100) - 1])
                })
            });
            let (median, p95) = now.unwrap();
            let mut line = format!(
                "{width}×{height} {scene} [{}]: median {median:.2} ms, p95 {p95:.2} ms",
                chosen[n].0
            );
            if let Some((old_median, old_p95)) = before {
                write!(
                    line,
                    "; pinned median {old_median:.2} ms, p95 {old_p95:.2} ms ({:+.1}%)",
                    100.0 * (median / old_median - 1.0)
                )
                .unwrap();
            }
            println!("{line}");

            // Counts come from a separate, untimed diagnostics pass.
            let mut diagnostics = cuda.alloc_zeros::<u32>(pixels * RAY_FIELDS);
            let shape = if *binary { (8, 8) } else { (32, 4) };
            launch(
                &mut output,
                &diagnostics_kernel,
                &buffers[n],
                block_launch_config(width, height, shape),
                Some(&mut diagnostics),
            );
            let data = cuda.clone_dtoh(&diagnostics);
            let (rays, _) = data.as_chunks::<RAY_FIELDS>();
            let attempts: Vec<u64> = rays.iter().map(|ray| u64::from(ray[1] + ray[2])).collect();
            let steps: u64 = rays.iter().map(|ray| u64::from(ray[1])).sum();
            let total: u64 = attempts.iter().sum();
            let mut exits = [0u32; super::profile::RAY_EXITS.len()];
            for ray in rays {
                exits[ray[7] as usize] += 1;
            }
            // A warp runs until its costliest lane finishes.
            let (block_width, block_height) = shape;
            let mut warp_work = 0u64;
            for block_y in 0..height.div_ceil(block_height) {
                for block_x in 0..width.div_ceil(block_width) {
                    for warp in 0..block_width * block_height / 32 {
                        let lanes = (32 * warp..32 * (warp + 1)).filter_map(|thread| {
                            let x = block_x * block_width + thread % block_width;
                            let y = block_y * block_height + thread / block_width;
                            (x < width && y < height).then(|| attempts[(y * width + x) as usize])
                        });
                        let (count, most) = lanes.fold((0, 0), |(c, m), a| (c + 1, m.max(a)));
                        warp_work += count * most;
                    }
                }
            }
            let mut sorted = attempts;
            sorted.sort_unstable();
            let quantile = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
            let top: u64 = sorted[sorted.len() - pixels.div_ceil(100)..].iter().sum();
            let exits: Vec<String> = exits
                .iter()
                .zip(super::profile::RAY_EXITS)
                .filter(|(count, _)| **count > 0)
                .map(|(count, name)| format!("{name} {count}"))
                .collect();
            println!(
                "    {steps} accepted steps, {} rejected attempts ({:.2}%); attempts per ray p50 {} p90 {} p99 {} max {}; costliest 1% of rays {:.1}% of attempts; warp lane efficiency {:.1}%; exits: {}",
                total - steps,
                100.0 * (total - steps) as f64 / total as f64,
                quantile(0.5),
                quantile(0.9),
                quantile(0.99),
                sorted[sorted.len() - 1],
                100.0 * top as f64 / total as f64,
                100.0 * total as f64 / warp_work as f64,
                exits.join(", ")
            );
        }
    }
    println!("device after: {}", device());
    std::fs::create_dir_all("target").unwrap();
    std::fs::write("target/baseline-profile.csv", csv).unwrap();
}

/// Checklist P1.5: the warp work a capped first pass plus compacted resume passes would
/// save, modelled from per-ray attempt counts (steps plus rejected attempts) of the
/// diagnostics kernel. Warps are the production 32-wide scanline rows; survivors are
/// packed in pixel order, 32 to a warp, and each pass resumes them for another `cap`.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn long_tail_model() {
    use crate::simulation::{DiskModel, KERR_SPIN};
    let default = crate::camera::OrbitalCamera::default().elevation;
    let scenes = [
        ("thin disk", (KERR_SPIN, DiskModel::ThinNt, 0u32), default),
        (
            "thin disk, view 2",
            (KERR_SPIN, DiskModel::ThinNt, 2),
            default,
        ),
        (
            "hot flow, view 5",
            (KERR_SPIN, DiskModel::TruncatedHotFlow, 5),
            default,
        ),
        (
            "thin disk, elevation 0.2",
            (KERR_SPIN, DiskModel::ThinNt, 0),
            0.2,
        ),
    ];
    for (width, height) in [(400u32, 300u32), (960, 540)] {
        for (name, mode, elevation) in &scenes {
            let cam = crate::camera::OrbitalCamera {
                elevation: *elevation,
                ..Default::default()
            };
            let (_, data) = diagnose_single_hole(0, mode.clone(), &cam, (width, height));
            let attempts: Vec<u64> = data
                .as_chunks::<RAY_FIELDS>()
                .0
                .iter()
                .map(|ray| u64::from(ray[1] + ray[2]).max(1))
                .collect();
            let warp = |lanes: &[u64]| 32 * lanes.iter().max().copied().unwrap_or(0);
            let rows: Vec<&[u64]> = attempts
                .chunks(width as usize)
                .flat_map(|row| row.chunks(32))
                .collect();
            let full: u64 = rows.iter().map(|w| warp(w)).sum();
            let total: u64 = attempts.iter().sum();
            let mut sorted = attempts.clone();
            sorted.sort_unstable();
            let q = |f: f64| sorted[((sorted.len() - 1) as f64 * f) as usize];
            println!(
                "{width}×{height} {name}: attempts p50 {} p90 {} p99 {} max {}; lane efficiency {:.1}%; longest warp {:.2}% of warp work",
                q(0.5),
                q(0.9),
                q(0.99),
                sorted[sorted.len() - 1],
                100.0 * total as f64 / full as f64,
                100.0 * warp(&sorted[sorted.len() - 1..]) as f64 / full as f64,
            );
            for cap in [32u64, 64, 128, 256, 512] {
                let first: u64 = rows
                    .iter()
                    .map(|w| warp(&w.iter().map(|a| (*a).min(cap)).collect::<Vec<_>>()))
                    .sum();
                let mut left: Vec<u64> = attempts
                    .iter()
                    .filter(|a| **a > cap)
                    .map(|a| a - cap)
                    .collect();
                let survivors = left.len();
                let (mut resumed, mut passes) = (0u64, 1);
                while !left.is_empty() {
                    resumed += left
                        .chunks(32)
                        .map(|w| warp(&w.iter().map(|a| (*a).min(cap)).collect::<Vec<_>>()))
                        .sum::<u64>();
                    left = left.iter().filter(|a| **a > cap).map(|a| a - cap).collect();
                    passes += 1;
                }
                // One final pass that runs the survivors to completion.
                let mut tail: Vec<u64> = attempts
                    .iter()
                    .filter(|a| **a > cap)
                    .map(|a| a - cap)
                    .collect();
                let once: u64 = tail.chunks(32).map(warp).sum();
                tail.sort_unstable();
                let sorted_once: u64 = tail.chunks(32).map(warp).sum();
                println!(
                    "    cap {cap}: survivors {:.2}%; repeated passes ({passes}) {:.1}% of warp work; one resume pass {:.1}% (cost-sorted {:.1}%)",
                    100.0 * survivors as f64 / attempts.len() as f64,
                    100.0 * (first + resumed) as f64 / full as f64,
                    100.0 * (first + once) as f64 / full as f64,
                    100.0 * (first + sorted_once) as f64 / full as f64,
                );
            }
        }
    }
}

/// Checklist P1.5: production-kernel time with the iteration limit cut to a first-pass
/// cap, against the full limit. The difference bounds what resuming only the survivors
/// could save, before the cost of the resume pass itself.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn long_tail_time() {
    use crate::simulation::{DiskModel, KERR_SPIN};
    const SAMPLES: usize = 30;
    let cuda = shared_cuda();
    let default = crate::camera::OrbitalCamera::default().elevation;
    let scenes = [
        (
            "thin disk",
            (KERR_SPIN, DiskModel::ThinNt, 0u32),
            default,
            &cuda.geodesic_scalar,
        ),
        (
            "thin disk, view 2",
            (KERR_SPIN, DiskModel::ThinNt, 2),
            default,
            &cuda.geodesic_single,
        ),
        (
            "hot flow, view 5",
            (KERR_SPIN, DiskModel::TruncatedHotFlow, 5),
            default,
            &cuda.geodesic_single,
        ),
        (
            "thin disk, elevation 0.2",
            (KERR_SPIN, DiskModel::ThinNt, 0),
            0.2,
            &cuda.geodesic_scalar,
        ),
    ];
    let caps = [10_000u32, 512, 256, 128, 64, 32, 1];
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    for (width, height) in [(400u32, 300u32), (960, 540)] {
        let mut output = cuda.alloc_zeros::<f32>((width * height * 4) as usize);
        for (name, mode, elevation, kernel) in &scenes {
            let buffers: Vec<_> = caps
                .iter()
                .map(|&max_iter| {
                    let cam = crate::camera::OrbitalCamera {
                        elevation: *elevation,
                        max_iter,
                        ..Default::default()
                    };
                    scene_buffers(mode.clone(), &cam, (width, height), false)
                })
                .collect();
            let mut times = vec![Vec::new(); caps.len()];
            for round in 0..SAMPLES + 5 {
                for n in 0..caps.len() {
                    let n = if round % 2 == 0 {
                        n
                    } else {
                        caps.len() - 1 - n
                    };
                    let [camera, disk, objects, sky] = &buffers[n];
                    let start = cuda.stream.record_event(timing).unwrap();
                    let mut builder = cuda.stream.launch_builder(kernel);
                    builder.arg(&mut output);
                    builder.arg(camera);
                    builder.arg(disk);
                    builder.arg(objects);
                    builder.arg(sky);
                    builder.arg(&width);
                    builder.arg(&height);
                    builder.arg(&2u32);
                    builder.arg(&1u32);
                    builder.arg(&NO_TILE_ORDER);
                    builder.arg(&NO_TILE_ORDER);
                    unsafe {
                        builder
                            .launch(ray_launch_config(width, height, true))
                            .unwrap()
                    };
                    drop(builder);
                    let end = cuda.stream.record_event(timing).unwrap();
                    end.synchronize().unwrap();
                    if round >= 5 {
                        times[n].push(start.elapsed_ms(&end).unwrap());
                    }
                }
            }
            let medians: Vec<String> = times
                .iter_mut()
                .zip(caps)
                .map(|(t, cap)| {
                    t.sort_unstable_by(f32::total_cmp);
                    format!("{cap}: {:.2}", 0.5 * (t[SAMPLES / 2 - 1] + t[SAMPLES / 2]))
                })
                .collect();
            println!(
                "{width}×{height} {name}: median ms by iteration cap {}",
                medians.join(", ")
            );
        }
    }
}

/// Checklist P1.5: the costliest rays of each scene, with their diagnostics.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn long_tail_rays() {
    use crate::simulation::{DiskModel, KERR_SPIN};
    let default = crate::camera::OrbitalCamera::default().elevation;
    let (width, height) = (400u32, 300u32);
    for (name, mode, elevation) in [
        ("thin disk", (KERR_SPIN, DiskModel::ThinNt, 0u32), default),
        (
            "hot flow",
            (KERR_SPIN, DiskModel::TruncatedHotFlow, 5),
            default,
        ),
    ] {
        let cam = crate::camera::OrbitalCamera {
            elevation,
            ..Default::default()
        };
        let (_, data) = diagnose_single_hole(0, mode, &cam, (width, height));
        let rays = data.as_chunks::<RAY_FIELDS>().0;
        let mut order: Vec<usize> = (0..rays.len()).collect();
        order.sort_unstable_by_key(|&i| std::cmp::Reverse(rays[i][1] + rays[i][2]));
        println!(
            "{name}: x y | iterations steps rejected near_horizon far disk controller exit wide plasma vacuum_disk"
        );
        for &i in &order[..24] {
            let r = &rays[i];
            println!(
                "  {} {} | {} {} {} {} {} {} {} {} {} {} {}",
                i % width as usize,
                i / width as usize,
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                super::profile::RAY_EXITS[r[7] as usize],
                r[8],
                r[12],
                r[13]
            );
        }
        let mut exits = std::collections::BTreeMap::new();
        for &i in &order[..rays.len() / 1000] {
            *exits
                .entry(super::profile::RAY_EXITS[rays[i][7] as usize])
                .or_insert(0) += 1;
        }
        println!("  exits of the costliest 0.1%: {exits:?}");
    }
}

/// Near-critical tail: for the rays past 128 iterations in the default view, the minimum
/// of the radial potential R(s) = P(s)^2 - Delta(s) K (E = 1) between the horizon and
/// the early-capture entry radius r1 - 0.05, from each ray's initial state in binary64.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn near_critical_capture_margin() {
    use crate::simulation::{DiskConfig, DiskModel, KERR_SPIN};
    let cuda = shared_cuda();
    let (width, height) = (400u32, 300u32);
    let pixels = (width * height) as usize;
    let cam = crate::camera::OrbitalCamera::default();
    let mode = (KERR_SPIN, DiskModel::ThinNt, 0u32);
    let (_, data) = diagnose_single_hole(0, mode.clone(), &cam, (width, height));
    let rays = data.as_chunks::<RAY_FIELDS>().0;
    let [d_camera, _, d_objects, _] = scene_buffers(mode, &cam, (width, height), false);
    let config = DiskConfig::for_model(DiskModel::ThinNt, KERR_SPIN);
    let r1 = f64::from(
        build_disk_uniform(&DiskConfigUniform {
            spin: config.spin,
            binary_enabled: false,
            ..DiskConfigUniform::default()
        })
        .r1,
    );
    let input: Vec<f32> = (0..pixels as u32)
        .flat_map(|i| {
            [
                (i % width) as f32,
                (i / width) as f32,
                width as f32,
                height as f32,
            ]
        })
        .collect();
    let d_pixels = cuda.clone_htod(&input);
    let mut d_states = cuda.alloc_zeros::<f32>(pixels * 12);
    let count = pixels as u32;
    let kernel = cuda.module.load_function("bh_test_pixel_ray").unwrap();
    let mut launch = cuda.stream.launch_builder(&kernel);
    launch.arg(&d_camera);
    launch.arg(&d_objects);
    launch.arg(&d_pixels);
    launch.arg(&mut d_states);
    launch.arg(&count);
    let cfg = LaunchConfig {
        grid_dim: (count.div_ceil(64), 1, 1),
        block_dim: (64, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe { launch.launch(cfg).unwrap() };
    drop(launch);
    let states = cuda.clone_dtoh(&d_states);
    let a = f64::from(KERR_SPIN);
    let horizon = 1.0 + (1.0 - a * a).sqrt();
    let entry = r1 - 0.05;
    println!("r1 {r1:.4} horizon {horizon:.4}");
    println!(
        "x y | iterations exit | lambda K | s_min R_min R_min/P(s_min)^2 | R(entry) loose(entry)"
    );
    let mut slow: Vec<usize> = (0..pixels).filter(|&i| rays[i][0] > 128).collect();
    slow.sort_unstable_by_key(|&i| std::cmp::Reverse(rays[i][0]));
    let (mut positive, mut total) = (0, 0);
    for &i in &slow {
        let v: Vec<f64> = states[12 * i..12 * i + 12]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let c = black_hole::separated::constants(a, [v[0], v[1], v[2]], [v[4], v[5], v[6], v[7]]);
        let lambda = c.angular / c.energy;
        let k = c.carter / (c.energy * c.energy) + (lambda - a) * (lambda - a);
        let radial = |s: f64| {
            let p = s * s + a * a - a * lambda;
            p * p - (s * s - 2.0 * s + a * a) * k
        };
        // The guard's bound P(horizon)^2 - Delta(s) K.
        let loose = |s: f64| {
            let p = horizon * horizon + a * a - a * lambda;
            p * p - (s * s - 2.0 * s + a * a) * k
        };
        let (mut s_min, mut r_min) = (horizon, f64::INFINITY);
        for j in 0..=100_000 {
            let s = horizon + (entry - horizon) * f64::from(j) / 100_000.0;
            if radial(s) < r_min {
                (s_min, r_min) = (s, radial(s));
            }
        }
        let p = s_min * s_min + a * a - a * lambda;
        total += 1;
        positive += usize::from(r_min > 0.0);
        if total <= 40 || r_min <= 0.0 {
            println!(
                "{} {} | {} {} | {lambda:.5} {k:.5} | {s_min:.4} {r_min:.3e} {:.3e} | {:.3e} {:.3e}",
                i % width as usize,
                i / width as usize,
                rays[i][0],
                super::profile::RAY_EXITS[rays[i][7] as usize],
                r_min / (p * p),
                radial(entry),
                loose(entry)
            );
        }
    }
    println!("{positive} of {total} rays past 128 iterations have R > 0 below r1 - 0.05");
}

/// Checklist P1.5: the single-hole kernels in row order against costliest tiles first,
/// as `dispatch_geodesic` runs them (the order from the previous launch's costs, and
/// the reordering kernels timed with the frame). Images must be bit-identical and the
/// order a permutation of the tiles, costliest half-octave first; prints medians of 30
/// alternating launches and whether the app would order the grid.
#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU; run with --release -- --ignored --nocapture"]
fn costliest_tiles_first() {
    use crate::simulation::{DiskModel, KERR_SPIN};
    const SAMPLES: usize = 30;
    let cuda = shared_cuda();
    let default = crate::camera::OrbitalCamera::default().elevation;
    let scenes = [
        (
            "thin disk",
            (KERR_SPIN, DiskModel::ThinNt, 0u32),
            default,
            true,
        ),
        (
            "thin disk, view 2",
            (KERR_SPIN, DiskModel::ThinNt, 2),
            default,
            false,
        ),
        (
            "hot flow, view 5",
            (KERR_SPIN, DiskModel::TruncatedHotFlow, 5),
            default,
            false,
        ),
        (
            "thin disk, elevation 0.2",
            (KERR_SPIN, DiskModel::ThinNt, 0),
            0.2,
            true,
        ),
    ];
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    println!("resident blocks: {}", cuda.ordered_resident_blocks);
    // `tile_bucket` in the CUDA kernels: half octaves of iterations, costliest first.
    let bucket = |cost: u32| {
        if cost == 0 {
            return 31;
        }
        let octave = cost.ilog2();
        30u32.saturating_sub(2 * octave + u32::from(octave > 0 && cost >= 3 << (octave - 1)))
    };
    for (width, height) in [
        (400u32, 300u32),
        (640, 480),
        (960, 540),
        (1280, 720),
        (1920, 1080),
    ] {
        let pixels = (width * height) as usize;
        let cfg = ray_launch_config(width, height, true);
        let tiles = cfg.grid_dim.0 * cfg.grid_dim.1;
        let mut output = cuda.alloc_zeros::<f32>(pixels * 4);
        for (name, mode, elevation, scalar) in &scenes {
            let cam = crate::camera::OrbitalCamera {
                elevation: *elevation,
                ..Default::default()
            };
            let [camera, disk, objects, sky] =
                &scene_buffers(mode.clone(), &cam, (width, height), false);
            let kernel = if *scalar {
                &cuda.geodesic_scalar
            } else {
                &cuda.geodesic_single
            };
            let mut order = TileOrder::new(tiles);
            let run = |ordering: bool, output: &mut CudaSlice<f32>, order: &mut TileOrder| -> f32 {
                let start = cuda.stream.record_event(timing).unwrap();
                let mut builder = cuda.stream.launch_builder(kernel);
                builder.arg(&mut *output);
                builder.arg(camera);
                builder.arg(disk);
                builder.arg(objects);
                builder.arg(sky);
                builder.arg(&width);
                builder.arg(&height);
                builder.arg(&2u32);
                builder.arg(&1u32);
                if ordering {
                    builder.arg(&order.order);
                    builder.arg(&mut order.costs);
                } else {
                    builder.arg(&NO_TILE_ORDER);
                    builder.arg(&NO_TILE_ORDER);
                }
                unsafe { builder.launch(cfg).unwrap() };
                drop(builder);
                if ordering {
                    order.reorder();
                }
                let end = cuda.stream.record_event(timing).unwrap();
                end.synchronize().unwrap();
                start.elapsed_ms(&end).unwrap()
            };
            run(false, &mut output, &mut order);
            let reference = cuda.clone_dtoh(&output);
            // The first ordered frame measures the costs; the second uses them.
            for _ in 0..2 {
                cuda.stream.memset_zeros(&mut output).unwrap();
                run(true, &mut output, &mut order);
                let image = cuda.clone_dtoh(&output);
                assert!(
                    image
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}: ordering changes the image"
                );
            }
            // The order the last frame left, and this frame's costs, the same as its own.
            let used = cuda.clone_dtoh(&order.order);
            let mut builder = cuda.stream.launch_builder(kernel);
            builder.arg(&mut output);
            builder.arg(camera);
            builder.arg(disk);
            builder.arg(objects);
            builder.arg(sky);
            builder.arg(&width);
            builder.arg(&height);
            builder.arg(&2u32);
            builder.arg(&1u32);
            builder.arg(&order.order);
            builder.arg(&mut order.costs);
            unsafe { builder.launch(cfg).unwrap() };
            drop(builder);
            let costs = cuda.clone_dtoh(&order.costs);
            let mut seen = vec![false; tiles as usize];
            for &tile in &used {
                assert!(
                    !std::mem::replace(&mut seen[tile as usize], true),
                    "{name}: tile {tile} twice"
                );
            }
            assert!(
                used.windows(2)
                    .all(|w| bucket(costs[w[0] as usize]) <= bucket(costs[w[1] as usize])),
                "{name}: tiles out of cost order"
            );
            order.reorder();
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..SAMPLES + 5 {
                for variant in [round % 2, 1 - round % 2] {
                    let ms = run(variant == 1, &mut output, &mut order);
                    if round >= 5 {
                        times[variant].push(ms);
                    }
                }
            }
            let [rows, first] = times.map(|mut t| {
                t.sort_unstable_by(f32::total_cmp);
                0.5 * (t[SAMPLES / 2 - 1] + t[SAMPLES / 2])
            });
            println!(
                "{width}×{height} ({tiles} tiles{}) {name}: row order {rows:.2} ms, costliest first {first:.2} ms ({:+.1}%)",
                if tiles >= ORDER_MIN_WAVES * cuda.ordered_resident_blocks {
                    ", ordered in the app"
                } else {
                    ""
                },
                100.0 * (first / rows - 1.0)
            );
        }
    }
}
