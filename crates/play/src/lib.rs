//! Interactive screens: the simulator's panels and grid, the salvage game and the
//! wormhole flights.

pub mod bridge_controls;
pub mod fly;
pub mod game;
pub mod grid;
pub mod ui;

// Lower layers under their old crate paths, so `crate::bridge::…` still resolves.
use black_hole_render::compute;
use black_hole_scene::{
    bridge, camera, controller, network_view, screen, simulation, swarm, throats,
};
