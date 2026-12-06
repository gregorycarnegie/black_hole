//! Multi-throat wormhole view: geometry presets and controls, the signed-l camera and
//! the status panel. The geometry and rays live in `black_hole::wormhole`.

use bevy::{
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    math::{DQuat, DVec3},
    picking::hover::Hovered,
    prelude::*,
    ui::Pressed,
    ui_widgets::Button,
};
use black_hole::wormhole::{Extremum, Profile, Validated, presets};

use crate::{
    bridge::{BridgeView, SimulationView},
    camera::OrbitalCamera,
};

/// Largest |l| the camera may reach, well outside every preset's extrema.
const CAMERA_LIMIT: f64 = 160.0;
/// UI ranges of the rational family; C = k σ² is further capped at 144.
const UI_LENGTHS: (f64, f64) = (1.0, 8.0);
const UI_MAX_K: f64 = 9.0;
const UI_MAX_C: f64 = 144.0;

/// Camera of the multi-throat view: signed proper radial distance `l`, the unit
/// increasing-l direction `normal` and an orthonormal (forward, up) pair, all in the
/// local orthonormal frame. Nothing is rebuilt from a Cartesian position, so l = 0
/// and the poles are regular and crossing l = 0 never flips the view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    pub l: f64,
    pub normal: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
}

impl Observer {
    /// At `l`, looking towards decreasing l, from the orbital camera's default angle.
    pub fn new(l: f64) -> Self {
        let orbit = OrbitalCamera::default();
        let normal = orbit.position().as_dvec3().normalize();
        let forward = -normal;
        let right = forward.cross(DVec3::Y).normalize();
        Self {
            l,
            normal,
            forward,
            up: right.cross(forward),
        }
    }

    pub fn right(&self) -> DVec3 {
        self.forward.cross(self.up)
    }

    fn rotate(&mut self, rotation: DQuat, with_position: bool) {
        if with_position {
            self.normal = (rotation * self.normal).normalize();
        }
        self.forward = (rotation * self.forward).normalize();
        // Gram–Schmidt keeps the frame orthonormal against rounding drift.
        self.up =
            (rotation * self.up - self.forward * self.forward.dot(rotation * self.up)).normalize();
    }

    /// Orbit about the throat: position and view turn together about the camera axes.
    pub fn orbit(&mut self, yaw: f64, pitch: f64) {
        let rotation =
            DQuat::from_axis_angle(self.up, -yaw) * DQuat::from_axis_angle(self.right(), -pitch);
        self.rotate(rotation, true);
    }

    /// Turn the view only, keeping the position.
    pub fn look(&mut self, yaw: f64, pitch: f64) {
        let rotation =
            DQuat::from_axis_angle(self.up, -yaw) * DQuat::from_axis_angle(self.right(), -pitch);
        self.rotate(rotation, false);
    }

    pub fn turn_around(&mut self) {
        self.forward = -self.forward;
    }

    /// Move `distance` along the view's radial side (decreasing l when facing the
    /// throat on the positive side), continuously through l = 0.
    pub fn advance(&mut self, distance: f64) {
        let side = if self.forward.dot(self.normal) < 0.0 {
            -1.0
        } else {
            1.0
        };
        self.l = (self.l + side * distance).clamp(-CAMERA_LIMIT, CAMERA_LIMIT);
    }
}

#[derive(Clone)]
pub struct ThroatView {
    pub preset: usize,
    /// (a, σ, k) once the rational family has been edited.
    pub custom: Option<[f64; 3]>,
    pub geometry: Validated,
    pub observer: Observer,
    /// Show the ray-outcome legend colours instead of the skies.
    pub outcomes: bool,
    /// Why the last edit was refused.
    pub notice: Option<String>,
}

impl Default for ThroatView {
    fn default() -> Self {
        Self {
            preset: 0,
            custom: None,
            geometry: presets()[0]
                .profile
                .validate()
                .expect("default preset validates"),
            observer: Observer::new(12.0),
            outcomes: false,
            notice: None,
        }
    }
}

impl ThroatView {
    fn rational(&self) -> [f64; 3] {
        self.custom
            .unwrap_or(match self.geometry.profile.bumps.as_slice() {
                [bump] if bump.center == 0.0 => {
                    let k = bump.expansion / (bump.width * bump.width);
                    [self.geometry.profile.a, bump.width, k]
                }
                _ => [4.0, 4.0, 4.0],
            })
    }

    fn edit(&mut self, index: usize, delta: f64) {
        let mut params = self.rational();
        params[index] += delta;
        params[0] = params[0].clamp(UI_LENGTHS.0, UI_LENGTHS.1);
        params[1] = params[1].clamp(UI_LENGTHS.0, UI_LENGTHS.1);
        params[2] = params[2].clamp(0.0, UI_MAX_K.min(UI_MAX_C / (params[1] * params[1])));
        let [a, sigma, k] = params;
        match Profile::rational(a, sigma, k).validate() {
            Ok(geometry) => {
                self.geometry = geometry;
                self.custom = Some(params);
                self.notice = None;
            }
            Err(error) => {
                self.notice = Some(format!("a={a} sigma={sigma} k={k:.2} refused: {error}"));
            }
        }
    }

    fn select(&mut self, preset: usize) {
        self.preset = preset % presets().len();
        self.custom = None;
        self.notice = None;
        self.geometry = presets()[self.preset]
            .profile
            .validate()
            .expect("presets validate");
    }

    /// Jump stops from the positive exterior through every extremum to the negative one.
    fn landmarks(&self) -> Vec<f64> {
        let edge = self
            .geometry
            .extrema
            .last()
            .map_or(4.0, |e| e.l.abs())
            .max(4.0);
        let mut stops = vec![3.0 * edge];
        stops.extend(self.geometry.extrema.iter().rev().map(|e| e.l));
        stops.push(-3.0 * edge);
        stops
    }

    fn jump(&mut self) {
        let stops = self.landmarks();
        let l = self.observer.l;
        self.observer.l = stops
            .iter()
            .copied()
            .find(|&stop| stop < l - 1e-6)
            .unwrap_or(stops[0]);
    }

    pub fn status(&self, matter: &str) -> String {
        let name = if self.custom.is_some() {
            "Custom rational"
        } else {
            presets()[self.preset].name
        };
        let list = |items: Vec<&Extremum>| {
            items
                .iter()
                .map(|e| format!("{:+.2} (R={:.3})", e.l, e.radius()))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let throats: Vec<&Extremum> = self.geometry.throats().collect();
        let separation = match throats.as_slice() {
            [first, .., last] => format!(" | separation {:.2}", last.l - first.l),
            _ => String::new(),
        };
        let [a, sigma, k] = self.rational();
        let parameters = match self.geometry.profile.bumps.as_slice() {
            [bump] if bump.center == 0.0 => {
                format!(
                    "a={a} sigma={sigma} C={:.2} (k=C/sigma^2={k:.2})",
                    k * sigma * sigma
                )
            }
            bumps => format!("a={} with {} bumps", self.geometry.profile.a, bumps.len()),
        };
        let mut warnings = Vec::new();
        if self.geometry.degenerate {
            warnings.push("quartic throat: Q''=0, not a linear light ring".to_owned());
        } else if self.custom.is_some() && (k - 1.0).abs() < 0.15 {
            warnings.push("near the one/two-throat transition k=1".to_owned());
        }
        warnings.extend(self.notice.clone());
        let o = &self.observer;
        format!(
            "Multi-throat wormhole: {name} | camera l={:+.2} facing {} | Dust {matter}\n\
             Throats ({}): {} - R = critical impact b{separation}\n\
             Anti-throats: {} | {parameters}{}\n\
             Prescribed metric, no horizon. V outcomes: blue +end, orange -end, green trapped, magenta critical, red budget, yellow numerical",
            o.l,
            if o.forward.dot(o.normal) < 0.0 {
                "-l"
            } else {
                "+l"
            },
            throats.len(),
            list(throats.clone()),
            if self.geometry.anti_throats().count() == 0 {
                "none".to_owned()
            } else {
                list(self.geometry.anti_throats().collect())
            },
            if warnings.is_empty() {
                String::new()
            } else {
                format!(" | ! {}", warnings.join("; "))
            },
        )
    }
}

#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum ThroatAction {
    Preset,
    Edit(usize, f64),
    Jump,
    Turn,
    Outcomes,
}

pub fn spawn_buttons(panel: &mut ChildSpawnerCommands) {
    panel
        .spawn(Node {
            column_gap: Val::Px(6.0),
            row_gap: Val::Px(4.0),
            flex_wrap: FlexWrap::Wrap,
            ..default()
        })
        .with_children(|row| {
            for (label, action) in [
                ("Preset [L]", ThroatAction::Preset),
                ("a -", ThroatAction::Edit(0, -0.5)),
                ("a +", ThroatAction::Edit(0, 0.5)),
                ("sigma -", ThroatAction::Edit(1, -0.5)),
                ("sigma +", ThroatAction::Edit(1, 0.5)),
                ("k - [Y]", ThroatAction::Edit(2, -0.25)),
                ("k + [U]", ThroatAction::Edit(2, 0.25)),
                ("Jump [J]", ThroatAction::Jump),
                ("Turn [T]", ThroatAction::Turn),
                ("Outcomes [V]", ThroatAction::Outcomes),
            ] {
                row.spawn((
                    Button,
                    Hovered::default(),
                    action,
                    Node {
                        padding: UiRect::all(Val::Px(6.0)),
                        display: Display::None,
                        ..default()
                    },
                    BackgroundColor(Color::srgb(0.12, 0.18, 0.26)),
                ))
                .with_children(|button| {
                    button.spawn((
                        Text::new(label),
                        TextFont {
                            font_size: FontSize::Px(12.0),
                            ..default()
                        },
                        TextColor(Color::WHITE),
                    ));
                });
            }
        });
}

pub fn apply(view: &mut ThroatView, action: ThroatAction) {
    match action {
        ThroatAction::Preset => view.select(view.preset + 1),
        ThroatAction::Edit(index, delta) => view.edit(index, delta),
        ThroatAction::Jump => view.jump(),
        ThroatAction::Turn => view.observer.turn_around(),
        ThroatAction::Outcomes => view.outcomes = !view.outcomes,
    }
}

const ORBIT_SPEED: f64 = 0.005;

#[allow(clippy::too_many_arguments)] // Bevy system parameters
pub fn update_throat_controls(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    time: Res<Time>,
    mut view: ResMut<BridgeView>,
    cam: Res<OrbitalCamera>,
    buttons: Query<&ThroatAction, (Added<Pressed>, With<Button>)>,
) {
    if view.mode != SimulationView::MultiThroat {
        return;
    }
    let throats = &mut view.throats;
    for (key, action) in [
        (KeyCode::KeyL, ThroatAction::Preset),
        (KeyCode::KeyY, ThroatAction::Edit(2, -0.25)),
        (KeyCode::KeyU, ThroatAction::Edit(2, 0.25)),
        (KeyCode::KeyJ, ThroatAction::Jump),
        (KeyCode::KeyT, ThroatAction::Turn),
        (KeyCode::KeyV, ThroatAction::Outcomes),
    ] {
        if keys.just_pressed(key) {
            apply(throats, action);
        }
    }
    for action in &buttons {
        apply(throats, *action);
    }
    let delta = motion.delta.as_dvec2() * ORBIT_SPEED;
    if delta != bevy::math::DVec2::ZERO {
        if cam.dragging {
            throats.observer.orbit(delta.x, delta.y);
        } else if mouse.pressed(MouseButton::Right) {
            throats.observer.look(delta.x, delta.y);
        }
    }
    let rate = 2.0 + 0.5 * throats.observer.l.abs();
    let held = f64::from(u8::from(keys.pressed(KeyCode::ArrowUp)))
        - f64::from(u8::from(keys.pressed(KeyCode::ArrowDown)));
    let step = held * rate * time.delta_secs_f64() + 0.5 * f64::from(scroll.delta.y);
    if step != 0.0 {
        throats.observer.advance(step);
    }
    // `sync_camera_uniform` resets the accumulation when any of this changed.
}

pub fn draw_throat_controls(
    view: Res<BridgeView>,
    mut buttons: Query<(&Hovered, &mut Node, &mut BackgroundColor), With<ThroatAction>>,
) {
    for (hovered, mut node, mut color) in &mut buttons {
        node.display = if view.mode == SimulationView::MultiThroat {
            Display::Flex
        } else {
            Display::None
        };
        color.0 = if hovered.get() {
            Color::srgb(0.22, 0.32, 0.45)
        } else {
            Color::srgb(0.12, 0.18, 0.26)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn orthonormal(o: &Observer) -> bool {
        let r = o.right();
        [o.normal, o.forward, o.up, r]
            .iter()
            .all(|v| v.is_finite() && (v.length() - 1.0).abs() < 1e-12)
            && o.forward.dot(o.up).abs() < 1e-12
            && r.dot(o.up).abs() < 1e-12
    }

    #[test]
    fn traversal_crosses_both_throats_and_the_equator_without_flipping() {
        let mut o = Observer::new(12.0);
        let (forward, up) = (o.forward, o.up);
        let mut previous = o.l;
        for _ in 0..240 {
            o.advance(0.1);
            assert!(o.l < previous && orthonormal(&o));
            previous = o.l;
        }
        assert!(o.l < -11.9);
        assert_eq!(
            (o.forward, o.up),
            (forward, up),
            "no flip at l = 0 or the throats"
        );
        o.turn_around();
        o.advance(12.0);
        assert!((o.l - 0.0).abs() < 0.2 && orthonormal(&o));
    }

    #[test]
    fn landmarks_step_through_every_extremum_and_wrap() {
        let mut view = ThroatView::default();
        let mut seen = Vec::new();
        for _ in 0..6 {
            view.jump();
            seen.push(view.observer.l);
        }
        assert_eq!(seen, [4.0, 0.0, -4.0, -12.0, 12.0, 4.0]);
    }

    #[test]
    fn edits_validate_and_refuse_without_losing_the_geometry() {
        let mut view = ThroatView::default();
        apply(&mut view, ThroatAction::Edit(2, -0.25));
        assert_eq!(view.custom, Some([4.0, 4.0, 3.75]));
        assert_eq!(view.geometry.throats().count(), 2);
        for _ in 0..12 {
            apply(&mut view, ThroatAction::Edit(2, -0.25));
        }
        assert_eq!(view.geometry.throats().count(), 1, "k = 0.75");
        // A cavity shallower than the gap limit is refused, keeping the last geometry.
        let mut tight = ThroatView {
            custom: Some([4.0, 4.0, 1.0]),
            ..Default::default()
        };
        apply(&mut tight, ThroatAction::Edit(2, 0.01));
        assert!(tight.notice.is_some());
        assert_eq!(tight.geometry, ThroatView::default().geometry);
        // C never exceeds 144.
        let mut wide = ThroatView::default();
        for _ in 0..40 {
            apply(&mut wide, ThroatAction::Edit(2, 0.25));
        }
        assert_eq!(wide.custom, Some([4.0, 4.0, 9.0]));
        for _ in 0..8 {
            apply(&mut wide, ThroatAction::Edit(1, 0.5));
        }
        let [_, sigma, k] = wide.custom.unwrap();
        assert!(k * sigma * sigma <= UI_MAX_C + 1e-9);
        apply(&mut wide, ThroatAction::Preset);
        assert_eq!((wide.preset, wide.custom), (1, None));
        assert!(wide.status("off").contains("Single rational throat"));
    }

    #[test]
    fn status_reports_the_specified_double_throat() {
        let text = ThroatView::default().status("off");
        assert!(text.contains("Throats (2): -4.00 (R=8.000), +4.00 (R=8.000)"));
        assert!(text.contains("separation 8.00"));
        assert!(text.contains("+0.00 (R=8.944)"));
        assert!(text.contains("C=64.00"));
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            rng_seed: proptest::test_runner::RngSeed::Fixed(17),
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn frames_stay_orthonormal_through_poles_and_any_rotation(
            moves in prop::collection::vec((-3.0_f64..3.0, -3.0_f64..3.0, any::<bool>()), 1..40),
        ) {
            let mut o = Observer::new(0.0);
            for (yaw, pitch, orbit) in moves {
                if orbit { o.orbit(yaw, pitch) } else { o.look(yaw, pitch) }
                prop_assert!(orthonormal(&o));
            }
        }
    }
}
