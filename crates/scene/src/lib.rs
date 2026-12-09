//! Scene state shared by the renderer, the simulator, the game and the menu: the
//! camera, the view (black holes or a wormhole), the bodies, the swarm, input helpers
//! and which screen is shown.

pub mod bridge;
pub mod camera;
pub mod controller;
pub mod network_view;
pub mod screen;
pub mod simulation;
pub mod swarm;
pub mod throats;
