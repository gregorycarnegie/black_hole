//! The CUDA (and optional OptiX) geodesic renderer: Bevy plugin, pipelines and skies.

pub mod compute;

// The scene modules under their old crate paths, so `crate::bridge::…` still resolves.
use black_hole_scene::{bridge, camera, controller, network_view, simulation, swarm, throats};
