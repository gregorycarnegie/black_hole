use bevy::{prelude::*, render::extract_resource::ExtractResource};
use black_hole::einstein_rosen::MAX_TIME;

use crate::camera::OrbitalCamera;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct BridgeInput;

#[derive(Resource, Clone, ExtractResource)]
#[extract_app(bevy::render::RenderApp)]
pub struct BridgeView {
    pub mode: SimulationView,
    pub time: f64,
    pub playing: bool,
    saved_camera: Option<[f64; 3]>,
    pub matter_enabled: bool,
    pub matter_time: f64,
    pub matter_playing: bool,
    pub throats: crate::throats::ThroatView,
    /// The rotating view's own geometry, spin and camera.
    pub rotating: crate::throats::ThroatView,
    /// The thin-shell network's scene and camera.
    pub network: crate::network_view::NetworkView,
}

impl Default for BridgeView {
    fn default() -> Self {
        Self {
            mode: SimulationView::default(),
            time: 0.0,
            playing: false,
            saved_camera: None,
            matter_enabled: true,
            matter_time: 0.0,
            matter_playing: true,
            throats: default(),
            rotating: crate::throats::ThroatView {
                preset: 3,
                geometry: black_hole::wormhole::presets()[3]
                    .profile
                    .validate()
                    .expect("the Ellis preset validates"),
                spin: 0.15,
                ..default()
            },
            network: default(),
        }
    }
}

impl BridgeView {
    /// The signed-l throat view that drives the current mode, if any.
    pub fn throat_view(&self) -> Option<&crate::throats::ThroatView> {
        match self.mode {
            SimulationView::MultiThroat => Some(&self.throats),
            SimulationView::RotatingWormhole => Some(&self.rotating),
            _ => None,
        }
    }

    pub fn throat_view_mut(&mut self) -> Option<&mut crate::throats::ThroatView> {
        match self.mode {
            SimulationView::MultiThroat => Some(&mut self.throats),
            SimulationView::RotatingWormhole => Some(&mut self.rotating),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum SimulationView {
    #[default]
    BlackHoles,
    Ellis,
    MultiThroat,
    /// Prescribed rotating wormhole (vacuum only).
    RotatingWormhole,
    /// Multi-mouth thin-shell network of flat regions.
    MouthNetwork,
    EinsteinRosen,
}

impl SimulationView {
    /// The ray-traced wormholes, which share the dust clock and controls.
    pub fn wormhole(self) -> bool {
        matches!(self, Self::Ellis | Self::MultiThroat)
    }
}

pub fn black_hole_view(view: Option<Res<BridgeView>>) -> bool {
    view.is_none_or(|view| view.mode == SimulationView::BlackHoles)
}

pub fn ray_traced_view(view: Option<Res<BridgeView>>) -> bool {
    view.is_none_or(|view| view.mode != SimulationView::EinsteinRosen)
}

#[derive(Component, Clone, Copy)]
pub enum BridgeAction {
    Toggle,
    Earlier,
    Later,
    Play,
    Reset,
    ToggleMatter,
}

/// Opens on `mode` as if the player had pressed W until it came up.
pub fn start_in(view: &mut BridgeView, cam: &mut OrbitalCamera, mode: SimulationView) {
    while view.mode != mode {
        apply_action(view, cam, BridgeAction::Toggle);
    }
}

pub fn apply_action(view: &mut BridgeView, cam: &mut OrbitalCamera, action: BridgeAction) {
    match action {
        BridgeAction::Toggle => {
            if view.mode == SimulationView::BlackHoles {
                view.saved_camera = Some([cam.radius, cam.elevation, cam.min_radius]);
            }
            view.mode = match view.mode {
                SimulationView::BlackHoles => SimulationView::Ellis,
                SimulationView::Ellis => SimulationView::MultiThroat,
                SimulationView::MultiThroat => SimulationView::RotatingWormhole,
                SimulationView::RotatingWormhole => SimulationView::MouthNetwork,
                SimulationView::MouthNetwork => SimulationView::EinsteinRosen,
                SimulationView::EinsteinRosen => SimulationView::BlackHoles,
            };
            match view.mode {
                SimulationView::Ellis => {
                    cam.radius = 12.0;
                    cam.min_radius = 0.05;
                }
                // Their own cameras (`throats::Observer`, `network_view::Observer`) drive
                // these views.
                SimulationView::MultiThroat
                | SimulationView::RotatingWormhole
                | SimulationView::MouthNetwork => {}
                SimulationView::EinsteinRosen => {
                    cam.radius = 48.0;
                    cam.elevation = 1.1;
                    cam.min_radius = 6.0;
                }
                SimulationView::BlackHoles => {
                    if let Some([radius, elevation, min_radius]) = view.saved_camera.take() {
                        cam.radius = radius;
                        cam.elevation = elevation;
                        cam.min_radius = min_radius;
                    }
                }
            }
            cam.is_moving = true;
        }
        BridgeAction::Earlier | BridgeAction::Later
            if view.mode == SimulationView::EinsteinRosen =>
        {
            let delta = if matches!(action, BridgeAction::Earlier) {
                -0.05
            } else {
                0.05
            };
            view.time = (view.time + delta).clamp(-MAX_TIME, MAX_TIME);
            view.playing = false;
        }
        BridgeAction::Play if view.mode == SimulationView::EinsteinRosen => {
            if view.time >= MAX_TIME {
                view.time = -MAX_TIME;
            }
            view.playing = !view.playing;
        }
        BridgeAction::Reset if view.mode == SimulationView::EinsteinRosen => {
            view.time = 0.0;
            view.playing = false;
        }
        BridgeAction::ToggleMatter if view.mode.wormhole() => {
            view.matter_enabled = !view.matter_enabled;
            cam.is_moving = true;
        }
        BridgeAction::Play if view.mode.wormhole() && view.matter_enabled => {
            view.matter_playing = !view.matter_playing;
            cam.is_moving = true;
        }
        BridgeAction::Reset if view.mode.wormhole() => {
            view.matter_time = 0.0;
            cam.is_moving = true;
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_in_reaches_every_menu_view() {
        for (_, _, scene) in crate::screen::ENTRIES {
            let crate::screen::Scene::Simulator(mode) = scene else {
                continue;
            };
            let (mut view, mut cam) = (BridgeView::default(), OrbitalCamera::default());
            start_in(&mut view, &mut cam, mode);
            assert_eq!(view.mode, mode);
        }
    }

    #[test]
    fn switching_preserves_black_hole_camera_and_resets_accumulation() {
        let mut view = BridgeView::default();
        let mut cam = OrbitalCamera {
            radius: 70.0,
            elevation: 2.0,
            min_radius: 3.0,
            ..default()
        };
        let original = [cam.radius, cam.elevation, cam.min_radius];
        apply_action(&mut view, &mut cam, BridgeAction::Toggle);
        assert_eq!(view.mode, SimulationView::Ellis);
        assert!(cam.is_moving);
        assert_eq!(cam.radius, 12.0);
        cam.is_moving = false;
        apply_action(&mut view, &mut cam, BridgeAction::Toggle);
        assert_eq!(view.mode, SimulationView::MultiThroat);
        assert!(cam.is_moving);
        apply_action(&mut view, &mut cam, BridgeAction::Toggle);
        assert_eq!(view.mode, SimulationView::RotatingWormhole);
        // Vacuum only: the dust actions do nothing here.
        let matter = (view.matter_enabled, view.matter_playing, view.matter_time);
        for action in [
            BridgeAction::ToggleMatter,
            BridgeAction::Play,
            BridgeAction::Reset,
        ] {
            apply_action(&mut view, &mut cam, action);
        }
        assert_eq!(
            (view.matter_enabled, view.matter_playing, view.matter_time),
            matter
        );
        assert_eq!(view.throat_view().map(|t| t.spin), Some(0.15));
        apply_action(&mut view, &mut cam, BridgeAction::Toggle);
        assert_eq!(view.mode, SimulationView::MouthNetwork);
        assert!(view.throat_view().is_none());
        apply_action(&mut view, &mut cam, BridgeAction::Toggle);
        assert_eq!(view.mode, SimulationView::EinsteinRosen);
        assert_eq!(cam.radius, 48.0);
        apply_action(&mut view, &mut cam, BridgeAction::Toggle);
        assert_eq!(view.mode, SimulationView::BlackHoles);
        assert!(cam.is_moving);
        assert_eq!([cam.radius, cam.elevation, cam.min_radius], original);
    }

    #[test]
    fn time_actions_clamp_pause_reset_and_ignore_the_black_hole_view() {
        let mut view = BridgeView::default();
        let mut cam = OrbitalCamera::default();
        apply_action(&mut view, &mut cam, BridgeAction::Later);
        assert_eq!(view.time, 0.0);
        for _ in 0..5 {
            apply_action(&mut view, &mut cam, BridgeAction::Toggle);
        }
        assert_eq!(view.mode, SimulationView::EinsteinRosen);
        for _ in 0..50 {
            apply_action(&mut view, &mut cam, BridgeAction::Later);
        }
        assert_eq!(view.time, MAX_TIME);
        apply_action(&mut view, &mut cam, BridgeAction::Play);
        assert_eq!(view.time, -MAX_TIME);
        assert!(view.playing);
        apply_action(&mut view, &mut cam, BridgeAction::Earlier);
        assert_eq!(view.time, -MAX_TIME);
        assert!(!view.playing);
        apply_action(&mut view, &mut cam, BridgeAction::Reset);
        assert_eq!(view.time, 0.0);
    }

    #[test]
    fn matter_actions_pause_toggle_and_rewind_with_accumulation_resets() {
        let mut view = BridgeView {
            mode: SimulationView::Ellis,
            matter_time: 28.0,
            ..default()
        };
        let mut cam = OrbitalCamera::default();
        apply_action(&mut view, &mut cam, BridgeAction::Play);
        assert!(!view.matter_playing && cam.is_moving);
        apply_action(&mut view, &mut cam, BridgeAction::Reset);
        assert_eq!(view.matter_time, 0.0);
        apply_action(&mut view, &mut cam, BridgeAction::ToggleMatter);
        assert!(!view.matter_enabled);
        apply_action(&mut view, &mut cam, BridgeAction::Play);
        assert!(!view.matter_playing);
    }
}
