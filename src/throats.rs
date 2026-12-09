//! Multi-throat and rotating wormhole views: geometry presets and controls, the signed-l
//! camera and the status panel. Each view keeps its own `ThroatView`. The geometry and
//! rays live in `black_hole::wormhole` and `black_hole::wormhole::rotating`.

use bevy::{
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    math::{DQuat, DVec3},
    picking::hover::Hovered,
    prelude::*,
    ui::Pressed,
    ui_widgets::Button,
};
use black_hole::wormhole::{
    Extremum, Profile, Validated, presets,
    rotating::{MAX_SPIN, Rotating, SPINS},
};

use crate::{
    bridge::{BridgeView, SimulationView},
    camera::OrbitalCamera,
    controller::{active_gamepad, axis, stick},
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

    /// Moves by the local-frame vector `step` along a geodesic of dl² + R(l)² dΩ²,
    /// to first order, given R and dR/dl here. The l part changes l; the rest turns the
    /// position about the throat by |step⊥| / R and transports the view with it: in
    /// the plane of motion the view turns (1 - R') times as far, so at a throat (R' = 0)
    /// it turns with the position and in flat space (R' = 1) it keeps its direction.
    pub fn fly(&mut self, step: DVec3, (radius, slope): (f64, f64)) {
        let along = step.dot(self.normal);
        let across = step - along * self.normal;
        let length = across.length();
        if length > 1e-12 {
            let axis = self.normal.cross(across / length);
            let angle = length / radius;
            self.normal = (DQuat::from_axis_angle(axis, angle) * self.normal).normalize();
            self.rotate(DQuat::from_axis_angle(axis, (1.0 - slope) * angle), false);
        }
        self.l = (self.l + along).clamp(-CAMERA_LIMIT, CAMERA_LIMIT);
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
    /// Dimensionless frame dragging j (J = j a²). Only the rotating view sets it.
    pub spin: f64,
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
            spin: 0.0,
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
        match Profile::rational(a, sigma, k)
            .validate()
            .and_then(|g| Rotating::new(g.clone(), self.spin).map(|_| g))
        {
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

    /// The rotating geometry of this view's profile and spin. Every geometry and spin
    /// the controls accept validates (edits are refused otherwise).
    pub fn rotating(&self) -> Rotating {
        Rotating::new(self.geometry.clone(), self.spin).expect("controls keep a valid spin")
    }

    fn set_spin(&mut self, spin: f64) {
        // Rounded to the step, so repeated presses land on exact presets.
        let spin = ((spin * 100.0).round() / 100.0).clamp(-MAX_SPIN, MAX_SPIN);
        match Rotating::new(self.geometry.clone(), spin) {
            Ok(_) => {
                self.spin = spin;
                self.notice = None;
            }
            Err(error) => self.notice = Some(format!("j={spin} refused: {error}")),
        }
    }

    /// Status of the rotating view.
    pub fn rotating_status(&self) -> String {
        let g = self.rotating();
        let name = if self.custom.is_some() {
            "Custom rational"
        } else {
            presets()[self.preset].name
        };
        let throat = self
            .geometry
            .throats()
            .map(|t| t.l)
            .min_by(|x, y| x.abs().total_cmp(&y.abs()))
            .unwrap_or(0.0);
        let o = &self.observer;
        format!(
            "Rotating wormhole (prescribed): {name} | j={:+.2} (J={:.2}) | omega at throat {:.4} | camera l={:+.2} facing {}\n\
             ds2 = -dt2 + dl2 + Q [dth2 + sin2 th (dph - omega dt)2], omega = 2J/Q^1.5; Teo-inspired, not a matter solution; j is not a Kerr spin\n\
             Camera: Eulerian (zero angular momentum) observer | vacuum only: no dust or polarization | no ergoregion for |j| < 0.5{}\n\
             V outcomes: blue +end, orange -end, green trapped, magenta critical, red budget, yellow numerical | j = 0 uses the static kernel",
            self.spin,
            g.spin(),
            g.omega(throat),
            o.l,
            if o.forward.dot(o.normal) < 0.0 {
                "-l"
            } else {
                "+l"
            },
            self.notice
                .as_ref()
                .map_or(String::new(), |notice| format!(" | ! {notice}")),
        )
    }

    pub(crate) fn select(&mut self, preset: usize) {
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
             Prescribed metric, no horizon. V outcomes: blue +end, orange -end, green trapped, magenta critical, red budget, yellow numerical\n\
             Plot: R(l), blue camera, green throats, yellow anti-throats, orange |dR/dl| > 1 (no Euclidean embedding)",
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
    /// Change j by this much (rotating view only).
    Spin(f64),
    /// Step through the offered spins (rotating view only).
    CycleSpin,
}

impl ThroatAction {
    fn rotating_only(self) -> bool {
        matches!(self, Self::Spin(_) | Self::CycleSpin)
    }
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
                ("j - [A]", ThroatAction::Spin(-0.05)),
                ("j + [S]", ThroatAction::Spin(0.05)),
                ("Spin preset [C]", ThroatAction::CycleSpin),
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
    panel.spawn((
        ThroatPlot,
        ImageNode::default(),
        Node {
            width: Val::Px(PLOT_SIZE.0 as f32),
            height: Val::Px(PLOT_SIZE.1 as f32),
            margin: UiRect::top(Val::Px(4.0)),
            display: Display::None,
            ..default()
        },
    ));
}

/// Pixel size of the areal-radius plot in the panel.
const PLOT_SIZE: (u32, u32) = (240, 72);

/// The panel's areal-radius plot.
#[derive(Component)]
pub struct ThroatPlot;

/// RGBA plot of R(l) = √Q over |l| <= `range`, R scaled to the plot height. The curve
/// is white where an equatorial Euclidean embedding exists, |dR/dl| = |Q'|/(2√Q) <= 1,
/// and orange where it does not: z'(l) = ±√(1 - R'²) has no real value there, so the
/// region is labelled rather than clamped. Throats are green ticks, anti-throats yellow,
/// and the camera's l a blue line. Returns the pixels and whether any column is
/// non-embeddable.
pub fn profile_plot(g: &Validated, camera_l: f64, range: f64) -> (Vec<u8>, bool) {
    let (width, height) = (PLOT_SIZE.0 as usize, PLOT_SIZE.1 as usize);
    let mut pixels = vec![0_u8; width * height * 4];
    let mut put = |x: usize, y: usize, rgba: [u8; 4]| {
        pixels[(y * width + x) * 4..][..4].copy_from_slice(&rgba);
    };
    let l_of = |x: usize| -range + (x as f64 + 0.5) / width as f64 * 2.0 * range;
    let column = |l: f64| ((l + range) / (2.0 * range) * width as f64) as usize;
    let top = (0..width)
        .map(|x| g.profile.q(l_of(x)).sqrt())
        .fold(0.0, f64::max);
    let row = |radius: f64| {
        let y = (height - 1) as f64 * (1.0 - radius / top);
        (y.round() as usize).min(height - 1)
    };
    if camera_l.abs() < range {
        for y in 0..height {
            put(column(camera_l), y, [40, 120, 255, 255]);
        }
    }
    let mut non_embeddable = false;
    let mut previous = None;
    for x in 0..width {
        let l = l_of(x);
        let q = g.profile.q(l);
        let slope = g.profile.half_dq(l) / q.sqrt();
        let embeddable = slope.abs() <= 1.0;
        non_embeddable |= !embeddable;
        let color = if embeddable {
            [235, 235, 235, 255]
        } else {
            [255, 140, 30, 255]
        };
        // Fill down to the previous column's row so steep parts stay connected.
        let y = row(q.sqrt());
        let (from, to) = previous.map_or((y, y), |p: usize| (y.min(p), y.max(p)));
        for yy in from..=to {
            put(x, yy, color);
        }
        previous = Some(y);
    }
    for extremum in &g.extrema {
        if extremum.l.abs() < range {
            let y = row(extremum.radius());
            let color = if extremum.throat {
                [60, 220, 90, 255]
            } else {
                [240, 220, 40, 255]
            };
            for yy in y.saturating_sub(4)..=(y + 4).min(height - 1) {
                put(column(extremum.l), yy, color);
            }
        }
    }
    (pixels, non_embeddable)
}

/// Redraws the plot when the geometry or the camera's l changes.
pub fn draw_throat_plot(
    view: Res<BridgeView>,
    mut images: ResMut<Assets<Image>>,
    mut plots: Query<(&mut ImageNode, &mut Node), With<ThroatPlot>>,
    mut drawn: Local<Option<(Profile, f64)>>,
    // The plot's own image. A node's initial handle is Bevy's shared transparent
    // image, which must never be written into.
    mut own: Local<Option<Handle<Image>>>,
) {
    let Some(throats) = view.throat_view() else {
        for (_, mut node) in &mut plots {
            node.display = Display::None;
        }
        return;
    };
    let visible = true;
    let key = (throats.geometry.profile.clone(), throats.observer.l);
    for (mut image, mut node) in &mut plots {
        node.display = if visible {
            Display::Flex
        } else {
            Display::None
        };
        if !visible || (drawn.as_ref() == Some(&key) && own.as_ref() == Some(&image.image)) {
            continue;
        }
        let (pixels, _) = profile_plot(
            &throats.geometry,
            throats.observer.l,
            // The camera always inside, with a margin.
            1.25 * throats.landmarks()[0].max(throats.observer.l.abs()),
        );
        if let Some(handle) = own.as_ref()
            && let Some(mut existing) = images.get_mut(handle)
        {
            existing.data = Some(pixels);
        } else {
            *own = Some(images.add(Image::new(
                bevy::render::render_resource::Extent3d {
                    width: PLOT_SIZE.0,
                    height: PLOT_SIZE.1,
                    depth_or_array_layers: 1,
                },
                bevy::render::render_resource::TextureDimension::D2,
                pixels,
                bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
                bevy::asset::RenderAssetUsages::default(),
            )));
        }
        image.image = own.clone().unwrap();
        *drawn = Some(key.clone());
    }
}

pub fn apply(view: &mut ThroatView, action: ThroatAction) {
    match action {
        ThroatAction::Preset => view.select(view.preset + 1),
        ThroatAction::Edit(index, delta) => view.edit(index, delta),
        ThroatAction::Jump => view.jump(),
        ThroatAction::Turn => view.observer.turn_around(),
        ThroatAction::Outcomes => view.outcomes = !view.outcomes,
        ThroatAction::Spin(delta) => view.set_spin(view.spin + delta),
        ThroatAction::CycleSpin => {
            let next = SPINS
                .iter()
                .position(|&j| j == view.spin)
                .map_or(0, |i| (i + 1) % SPINS.len());
            view.set_spin(SPINS[next]);
        }
    }
}

const ORBIT_SPEED: f64 = 0.005;
/// Stick turn rate in rad/s, as for the orbital camera.
const GAMEPAD_TURN_SPEED: f64 = 1.8;

/// Rate of travel along l, faster far from the throats.
fn travel_rate(l: f64) -> f64 {
    2.0 + 0.5 * l.abs()
}

/// Controller: left stick orbits, right stick looks, RT/LT move forward/back, D-pad
/// up/down and right change k and the preset, RB jumps, LB turns around, B shows outcomes.
pub fn apply_gamepad(view: &mut ThroatView, pad: &Gamepad, dt: f64) {
    for (button, action) in [
        (GamepadButton::DPadRight, ThroatAction::Preset),
        (GamepadButton::DPadDown, ThroatAction::Edit(2, -0.25)),
        (GamepadButton::DPadUp, ThroatAction::Edit(2, 0.25)),
        (GamepadButton::RightTrigger, ThroatAction::Jump),
        (GamepadButton::LeftTrigger, ThroatAction::Turn),
        (GamepadButton::East, ThroatAction::Outcomes),
    ] {
        if pad.just_pressed(button) {
            apply(view, action);
        }
    }
    let turn = GAMEPAD_TURN_SPEED * dt;
    let orbit = stick(pad.left_stick()).as_dvec2() * turn;
    if orbit != bevy::math::DVec2::ZERO {
        view.observer.orbit(orbit.x, orbit.y);
    }
    let look = stick(pad.right_stick()).as_dvec2() * turn;
    if look != bevy::math::DVec2::ZERO {
        view.observer.look(look.x, -look.y);
    }
    let travel = axis(pad.get(GamepadButton::RightTrigger2).unwrap_or(0.0))
        - axis(pad.get(GamepadButton::LeftTrigger2).unwrap_or(0.0));
    if travel != 0.0 {
        let rate = travel_rate(view.observer.l);
        view.observer.advance(f64::from(travel) * rate * dt);
    }
}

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
    gamepads: Query<&Gamepad>,
) {
    let rotating = view.mode == SimulationView::RotatingWormhole;
    let Some(throats) = view.throat_view_mut() else {
        return;
    };
    if let Some(pad) = active_gamepad(&gamepads) {
        apply_gamepad(throats, pad, time.delta_secs_f64());
        if rotating && pad.just_pressed(GamepadButton::DPadLeft) {
            apply(throats, ThroatAction::CycleSpin);
        }
    }
    for (key, action) in [
        (KeyCode::KeyL, ThroatAction::Preset),
        (KeyCode::KeyY, ThroatAction::Edit(2, -0.25)),
        (KeyCode::KeyU, ThroatAction::Edit(2, 0.25)),
        (KeyCode::KeyJ, ThroatAction::Jump),
        (KeyCode::KeyT, ThroatAction::Turn),
        (KeyCode::KeyV, ThroatAction::Outcomes),
        (KeyCode::KeyA, ThroatAction::Spin(-0.05)),
        (KeyCode::KeyS, ThroatAction::Spin(0.05)),
        (KeyCode::KeyC, ThroatAction::CycleSpin),
    ] {
        if keys.just_pressed(key) && (rotating || !action.rotating_only()) {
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
    let rate = travel_rate(throats.observer.l);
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
    mut buttons: Query<(&ThroatAction, &Hovered, &mut Node, &mut BackgroundColor)>,
) {
    let rotating = view.mode == SimulationView::RotatingWormhole;
    for (action, hovered, mut node, mut color) in &mut buttons {
        node.display = if view.throat_view().is_some() && (rotating || !action.rotating_only()) {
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
    fn gamepad_moves_turns_and_edits_like_the_keys() {
        let mut view = ThroatView::default();
        let start = view.observer;
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadButton::RightTrigger2, 0.75);
        pad.analog_mut().set(GamepadButton::LeftTrigger2, 0.25);
        apply_gamepad(&mut view, &pad, 0.1);
        let forward = 0.5 * travel_rate(start.l) * 0.1;
        assert!((view.observer.l - (start.l - forward)).abs() < 1e-12);
        assert_eq!(
            (view.observer.forward, view.observer.up),
            (start.forward, start.up)
        );

        // Right stick up looks up, keeping the position; the left stick orbits.
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadAxis::RightStickY, 1.0);
        apply_gamepad(&mut view, &pad, 0.1);
        assert!(view.observer.forward.dot(start.up) > 0.1 && orthonormal(&view.observer));
        assert_eq!(view.observer.normal, start.normal);
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadAxis::LeftStickX, 0.5);
        apply_gamepad(&mut view, &pad, 0.1);
        assert!(view.observer.normal != start.normal && orthonormal(&view.observer));

        // Inside the deadzone nothing moves.
        let before = view.observer;
        let mut idle = Gamepad::default();
        idle.analog_mut().set(GamepadAxis::LeftStickX, 0.1);
        idle.analog_mut().set(GamepadButton::RightTrigger2, 0.1);
        apply_gamepad(&mut view, &idle, 0.1);
        assert_eq!(view.observer, before);

        // Buttons: k up, outcomes, turn, jump, preset.
        let mut pad = Gamepad::default();
        for button in [
            GamepadButton::DPadUp,
            GamepadButton::East,
            GamepadButton::LeftTrigger,
        ] {
            pad.digital_mut().press(button);
        }
        apply_gamepad(&mut view, &pad, 0.0);
        assert_eq!(view.custom, Some([4.0, 4.0, 4.25]));
        assert!(view.outcomes);
        assert_eq!(view.observer.forward, -before.forward);
        let mut pad = Gamepad::default();
        pad.digital_mut().press(GamepadButton::RightTrigger);
        pad.digital_mut().press(GamepadButton::DPadRight);
        apply_gamepad(&mut view, &pad, 0.0);
        assert_eq!((view.preset, view.custom), (1, None));
    }

    #[test]
    fn profile_plot_marks_the_camera_throats_and_non_embeddable_regions() {
        let pixel = |pixels: &[u8], x: usize, y: usize| {
            let i = (y * PLOT_SIZE.0 as usize + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2]]
        };
        // The one- and two-throat presets embed; the steep chains have |R'| > 1 parts.
        let flags: Vec<bool> = presets()
            .iter()
            .map(|preset| profile_plot(&preset.profile.validate().unwrap(), 0.0, 36.0).1)
            .collect();
        assert_eq!(flags, [false, false, false, false, false, true, true, true]);
        // Ellis: R' = l/√(l² + a²) < 1 everywhere, so the whole curve embeds.
        let ellis = presets()[3].profile.validate().unwrap();
        let (pixels, non_embeddable) = profile_plot(&ellis, 12.0, 36.0);
        assert!(!non_embeddable);
        assert!(!pixels.chunks(4).any(|p| p[..3] == [255, 140, 30]));
        // The camera at l = 12 is a blue column at x = (12 + 36)/72 · 240 = 160.
        assert_eq!(pixel(&pixels, 160, 0), [40, 120, 255]);
        // The double throat's two throats are green ticks at l = ±4 (x = 106, 133).
        let double = ThroatView::default();
        let (pixels, _) = profile_plot(&double.geometry, 30.0, 36.0);
        for x in [106, 133] {
            assert!((0..PLOT_SIZE.1 as usize).any(|y| pixel(&pixels, x, y) == [60, 220, 90]));
        }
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
