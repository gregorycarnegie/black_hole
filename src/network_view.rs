//! Mouth network view: scene presets, a kinematic camera that walks through the mouths
//! and their collars, and the status text. The geometry and rays live in
//! `black_hole::wormhole::network`. The camera is moved by hand; it is not an evolved
//! timelike geodesic.

use bevy::{
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    math::{DQuat, DVec2, DVec3},
    prelude::*,
    window::PrimaryWindow,
};
use black_hole::wormhole::network::{
    End, NetworkError, Pair, Place, SPIN_LIMIT, Scene, Validated, reference::first_entry, scenes,
    shared::COLLAR,
};

use crate::{
    bridge::{BridgeView, SimulationView},
    camera::OrbitalCamera,
    controller::{active_gamepad, axis, stick},
};

/// Camera of the network view: a region, a position in its flat chart and an
/// orthonormal (forward, up) pair. Inside a collar (`region = COLLAR + pair`) the
/// position is the unit n, `s` the collar coordinate and the frame in collar coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    pub region: usize,
    pub position: DVec3,
    pub s: f64,
    pub forward: DVec3,
    pub up: DVec3,
}

impl Observer {
    fn start(net: &Validated) -> Self {
        let start = &net.scene.start;
        let forward = DVec3::from_array(start.forward).normalize();
        let right = forward.cross(DVec3::Y).normalize();
        Self {
            region: start.region,
            position: DVec3::from_array(start.position),
            s: 0.0,
            forward,
            up: right.cross(forward),
        }
    }

    /// The unit ray through the window point `cursor` of a `size` window, as
    /// `bh_wormhole_network` builds it from the pixel there.
    pub fn sight(&self, cursor: DVec2, size: DVec2, tan_half_fov: f64) -> DVec3 {
        let u = (2.0 * cursor.x / size.x - 1.0) * size.x / size.y * tan_half_fov;
        let v = (1.0 - 2.0 * cursor.y / size.y) * tan_half_fov;
        (u * self.right() - v * self.up + self.forward).normalize()
    }

    pub fn right(&self) -> DVec3 {
        self.forward.cross(self.up)
    }

    /// Turn the view about the camera axes, keeping the position.
    pub fn look(&mut self, yaw: f64, pitch: f64) {
        let rotation =
            DQuat::from_axis_angle(self.up, -yaw) * DQuat::from_axis_angle(self.right(), -pitch);
        self.forward = (rotation * self.forward).normalize();
        // Gram–Schmidt keeps the frame orthonormal against rounding drift.
        self.up =
            (rotation * self.up - self.forward * self.forward.dot(rotation * self.up)).normalize();
    }

    /// Move along the view, through any mouth on the way. A move that would end inside
    /// a mouth's margin is refused, leaving the camera where it was.
    pub fn walk(&mut self, net: &Validated, distance: f64) -> bool {
        let start = Place {
            region: self.region,
            position: self.position.to_array(),
            s: self.s,
            frame: [self.forward.to_array(), self.up.to_array()],
        };
        let Some(Place {
            region,
            position,
            s,
            frame: [forward, up],
        }) = net.walk(start, distance)
        else {
            return false;
        };
        self.region = region;
        self.position = DVec3::from_array(position);
        self.s = s;
        self.forward = DVec3::from_array(forward).normalize();
        self.up = (DVec3::from_array(up) - self.forward * self.forward.dot(DVec3::from_array(up)))
            .normalize();
        true
    }

    /// Walks `distance` towards `heading`, given in the camera's (right, up, forward)
    /// components, keeping the view: the frame turns onto the heading, walks (which
    /// transports it through any mouth), then turns back by the same camera-relative
    /// rotation. Refused moves leave the camera where it was.
    pub fn fly(&mut self, net: &Validated, heading: DVec3, distance: f64) -> bool {
        let world = |o: &Self, c: DVec3| c.x * o.right() + c.y * o.up + c.z * o.forward;
        let local =
            |o: &Self, v: DVec3| DVec3::new(v.dot(o.right()), v.dot(o.up), v.dot(o.forward));
        let direction = world(self, heading).normalize();
        let turn = DQuat::from_rotation_arc(self.forward, direction);
        let mut moved = Self {
            forward: direction,
            up: (turn * self.up - direction * direction.dot(turn * self.up)).normalize(),
            ..*self
        };
        let (forward, up) = (local(&moved, self.forward), local(&moved, self.up));
        if !moved.walk(net, distance) {
            return false;
        }
        let (forward, up) = (world(&moved, forward).normalize(), world(&moved, up));
        moved.up = (up - forward * forward.dot(up)).normalize();
        moved.forward = forward;
        *self = moved;
        true
    }
}

#[derive(Clone)]
pub struct NetworkView {
    pub scene: usize,
    pub net: Validated,
    pub observer: Observer,
    /// The pair that twist, spin and length edits change.
    pub selected: usize,
    /// Show region and status colours instead of the skies.
    pub outcomes: bool,
    /// The collars' test-dust glow and its clock, when shown (plan item 276).
    pub glow: Option<f64>,
    /// Why the last move or edit was refused.
    pub notice: Option<String>,
}

impl Default for NetworkView {
    /// The smooth collar: its curved throat lenses, unlike a thin shell's flat exterior.
    fn default() -> Self {
        Self::new(
            scenes()
                .iter()
                .position(|s| s.name == "Smooth collar")
                .expect("the smooth collar scene exists"),
        )
    }
}

impl NetworkView {
    pub fn new(scene: usize) -> Self {
        let scene = scene % scenes().len();
        Self {
            scene,
            ..Self::from_scene(scenes()[scene].clone())
        }
    }

    /// A view of `scene`, which must validate; L then steps on through the presets.
    pub fn from_scene(scene: Scene) -> Self {
        let net = scene.validate().expect("the network scene validates");
        Self {
            scene: 0,
            observer: Observer::start(&net),
            net,
            selected: 0,
            outcomes: false,
            glow: None,
            notice: None,
        }
    }

    /// Select the next pair for editing.
    pub fn select_next(&mut self) {
        let pairs = self.net.scene.pairs.len();
        if pairs == 0 {
            self.notice = Some("this scene has no mouths".to_owned());
            return;
        }
        self.selected = (self.selected + 1) % pairs;
        self.notice = None;
    }

    /// Apply `change` to the scene and keep the result only if it still validates and
    /// the camera is still outside every ball and inside its collar; otherwise keep the
    /// last valid scene and show the reason.
    fn edit_scene(&mut self, change: impl FnOnce(&mut Scene) -> Result<(), String>) {
        let mut scene = self.net.scene.clone();
        if let Err(reason) = change(&mut scene) {
            self.notice = Some(reason);
            return;
        }
        let o = &self.observer;
        let collar = COLLAR as usize;
        let checked = scene.validate().and_then(|net| {
            if o.region >= collar {
                let pair = net.scene.pairs.get(o.region - collar);
                if pair.is_none_or(|p| o.s.abs() >= p.length) {
                    return Err(NetworkError::OutOfDomain("the camera's collar position"));
                }
            } else {
                net.check_camera(o.region, o.position.to_array())?;
            }
            Ok(net)
        });
        match checked {
            Ok(net) => {
                self.net = net;
                self.notice = None;
            }
            Err(error) => self.notice = Some(error.to_string()),
        }
    }

    /// `edit_scene` for the selected pair.
    fn edit(&mut self, change: impl FnOnce(&mut Pair)) {
        let selected = self.selected;
        self.edit_scene(|scene| {
            change(
                scene
                    .pairs
                    .get_mut(selected)
                    .ok_or("this scene has no mouths")?,
            );
            Ok(())
        });
    }

    /// Add a pair whose end 0 is `NEW_DISTANCE` ahead of the camera and whose end 1 is at
    /// the same place in the next region (behind the camera if there is only one), and
    /// select it. Refused like the other edits, and past `MAX_MOUTHS`.
    pub fn add_pair(&mut self) {
        let o = self.observer;
        if o.region >= COLLAR as usize {
            self.notice = Some("add mouths from a flat region, not inside a collar".to_owned());
            return;
        }
        let regions = self.net.scene.regions;
        let there = (o.region + 1) % regions;
        let center = |sign: f64| (o.position + sign * NEW_DISTANCE * o.forward).to_array();
        let far = if there == o.region {
            center(-1.0)
        } else {
            center(1.0)
        };
        let added = self.net.scene.pairs.len();
        self.edit_scene(|scene| {
            scene.pairs.push(Pair {
                ends: [
                    End {
                        region: o.region,
                        center: center(1.0),
                    },
                    End {
                        region: there,
                        center: far,
                    },
                ],
                radius: 1.0,
                length: 1.0,
                rotation: [0.0; 3],
                spin: 0.0,
                axis: [0.0, 1.0, 0.0],
            });
            Ok(())
        });
        if self.net.scene.pairs.len() > added {
            self.selected = added;
        }
    }

    /// Remove the selected pair; refused while the camera is inside a collar, whose
    /// region number the removal could change.
    pub fn remove_pair(&mut self) {
        if self.observer.region >= COLLAR as usize {
            self.notice = Some("remove mouths from a flat region, not inside a collar".to_owned());
            return;
        }
        let selected = self.selected;
        let before = self.net.scene.pairs.len();
        self.edit_scene(|scene| {
            if selected >= scene.pairs.len() {
                return Err("this scene has no mouths".to_owned());
            }
            scene.pairs.remove(selected);
            Ok(())
        });
        let pairs = self.net.scene.pairs.len();
        if pairs < before {
            self.selected = selected.min(pairs.saturating_sub(1));
        }
    }

    /// Move the selected pair's end 1 to the next region where it fits, keeping its
    /// position there.
    pub fn reconnect(&mut self) {
        let regions = self.net.scene.regions;
        if regions == 1 {
            self.notice = Some("add a region first".to_owned());
            return;
        }
        for k in 1..regions {
            self.edit(|pair| pair.ends[1].region = (pair.ends[1].region + k) % regions);
            if self.notice.is_none() {
                return;
            }
        }
    }

    /// Add a region, or remove the last one if it holds no mouth and not the camera.
    pub fn change_regions(&mut self, step: isize) {
        let here = self.observer.region;
        self.edit_scene(|scene| {
            if step > 0 {
                scene.regions += 1;
                return Ok(());
            }
            let last = scene.regions.saturating_sub(1);
            if scene
                .pairs
                .iter()
                .any(|p| p.ends.iter().any(|e| e.region == last))
            {
                return Err(format!("region {last} still has mouths"));
            }
            if here == last || scene.start.region == last {
                return Err(format!(
                    "region {last} holds the camera or the scene's start"
                ));
            }
            scene.regions = last;
            Ok(())
        });
    }

    /// Turn the selected pair's gluing about the z axis by `angle`, keeping the camera.
    pub fn twist(&mut self, angle: f64) {
        self.edit(|pair| pair.rotation[2] += angle);
    }

    /// Change the selected pair's collar spin j by `delta`, wrapping past ±`SPIN_LIMIT`;
    /// a thin shell refuses it with the validator's reason.
    pub fn spin(&mut self, delta: f64) {
        self.edit(|pair| {
            let spin = ((pair.spin + delta) * 100.0).round() / 100.0;
            pair.spin = if spin.abs() > SPIN_LIMIT {
                -spin.signum() * SPIN_LIMIT
            } else {
                spin
            };
        });
    }

    /// Step the selected pair's collar length L/a through `LENGTHS`, wrapping at both
    /// ends; 0 is a thin shell. A longer collar has a larger join radius, so the edit is
    /// refused when its balls would overlap or swallow the camera.
    pub fn length(&mut self, step: isize) {
        self.edit(|pair| {
            let ratio = pair.length / pair.radius;
            let at = LENGTHS
                .iter()
                .position(|&l| l >= ratio - 1e-9)
                .unwrap_or(LENGTHS.len() - 1);
            let next = (at as isize + step).rem_euclid(LENGTHS.len() as isize) as usize;
            pair.length = LENGTHS[next] * pair.radius;
        });
    }

    /// Step the selected pair's throat radius a through `RADII`, wrapping at both ends and
    /// keeping L/a, so the join radius scales with it; refused like `length`.
    pub fn radius(&mut self, step: isize) {
        self.edit(|pair| {
            let at = RADII
                .iter()
                .position(|&r| r >= pair.radius - 1e-9)
                .unwrap_or(RADII.len() - 1);
            let next = RADII[(at as isize + step).rem_euclid(RADII.len() as isize) as usize];
            pair.length *= next / pair.radius;
            pair.radius = next;
        });
    }

    /// Turn the selected pair's spin axis to the next coordinate axis of end 0's region.
    pub fn axis(&mut self) {
        self.edit(|pair| {
            let at = AXES
                .iter()
                .position(|&a| a == pair.axis)
                .unwrap_or(AXES.len() - 1);
            pair.axis = AXES[(at + 1) % AXES.len()];
        });
    }

    /// Select the pair of the first mouth `sight` enters in the camera's region: the
    /// mouth seen directly, not one seen through another mouth.
    pub fn pick(&mut self, sight: DVec3) {
        let o = &self.observer;
        if o.region >= COLLAR as usize {
            self.notice = Some("pick a mouth from a flat region, not inside a collar".to_owned());
            return;
        }
        let hit = first_entry(
            &self.net,
            o.region,
            o.position.to_array(),
            sight.to_array(),
            None,
        );
        match hit {
            Some((mouth, _)) => {
                self.selected = mouth / 2;
                self.notice = None;
            }
            None => self.notice = Some("no mouth under the cursor".to_owned()),
        }
    }

    /// Move the selected pair's mouth in the camera's region by `distance` along the
    /// view (the nearer one if both ends are here), refused like the other edits when
    /// balls would overlap or swallow the camera.
    pub fn move_mouth(&mut self, distance: f64) {
        let o = self.observer;
        if o.region >= COLLAR as usize {
            self.notice = Some("move mouths from a flat region, not inside a collar".to_owned());
            return;
        }
        let Some(pair) = self.net.scene.pairs.get(self.selected) else {
            self.notice = Some("this scene has no mouths".to_owned());
            return;
        };
        let here = (0..2)
            .filter(|&e| pair.ends[e].region == o.region)
            .min_by(|&a, &b| {
                let d = |e: usize| DVec3::from_array(pair.ends[e].center).distance(o.position);
                d(a).total_cmp(&d(b))
            });
        let Some(end) = here else {
            self.notice = Some(format!(
                "pair {} has no mouth in region {}",
                self.selected, o.region
            ));
            return;
        };
        let shift = o.forward * distance;
        self.edit(|pair| {
            let c = &mut pair.ends[end].center;
            *c = (DVec3::from_array(*c) + shift).to_array();
        });
    }

    /// Put the camera in `region` at the scene's starting position and view, if that is
    /// outside every mouth there.
    pub fn enter_region(&mut self, region: usize) {
        let regions = self.net.scene.regions;
        if region >= regions {
            self.notice = Some(format!("this scene has {regions} regions"));
            return;
        }
        let mut o = Observer::start(&self.net);
        o.region = region;
        match self.net.check_camera(region, o.position.to_array()) {
            Ok(()) => {
                self.observer = o;
                self.notice = None;
            }
            Err(error) => self.notice = Some(format!("region {region}: {error}")),
        }
    }

    pub fn walk(&mut self, distance: f64) {
        self.notice = (!self.observer.walk(&self.net, distance))
            .then(|| "blocked: too many crossings in one step".to_owned());
    }

    pub fn status(&self) -> String {
        let o = &self.observer;
        let scene = &self.net.scene;
        let selected = scene.pairs.get(self.selected).map_or(String::new(), |p| {
            let join = if p.length > 0.0 {
                format!("collar L = {:.2}", p.length)
            } else {
                "thin shell".to_owned()
            };
            let axis = ["x", "y", "z"]
                .into_iter()
                .zip(AXES)
                .find(|&(_, a)| a == p.axis)
                .map_or("other", |(name, _)| name);
            format!(
                " | pair {} of {}: a = {:.2}, {join}, twist {:.0} deg, spin axis {axis}",
                self.selected,
                scene.pairs.len(),
                p.radius,
                p.rotation[2].to_degrees()
            )
        });
        let collar = COLLAR as usize;
        let at = if o.region >= collar {
            let pair = &scene.pairs[o.region - collar];
            format!(
                "in the collar of pair {} at s = {:.2} of ±{:.1}",
                o.region - collar,
                o.s,
                pair.length
            )
        } else {
            format!(
                "region {} of {} | camera ({:.1}, {:.1}, {:.1})",
                o.region, scene.regions, o.position.x, o.position.y, o.position.z
            )
        };
        let edges: Vec<String> = scene
            .pairs
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let edge = format!("{}-{}", p.ends[0].region, p.ends[1].region);
                if i == self.selected {
                    format!("[{edge}]")
                } else {
                    edge
                }
            })
            .collect();
        let edges = format!(" | pairs (region-region): {}", edges.join(" "));
        let spins: Vec<String> = scene
            .pairs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.spin != 0.0)
            .map(|(i, p)| format!("pair {i} j = {:+.2}", p.spin))
            .collect();
        let rotating = format!(
            "Flat regions joined by smooth collars of exotic matter, with prescribed frame dragging ω = 2ja²(1 - (s/L)²)³/R³ inside the collars only ({}); not a solution of any field equations.",
            spins.join(", ")
        );
        // Named by the most general join in the scene.
        let (title, model) = if !spins.is_empty() {
            ("Multi-mouth (rotating collars)", rotating.as_str())
        } else if scene.pairs.iter().any(|p| p.length > 0.0) {
            (
                "Multi-mouth (smooth collar)",
                "Flat regions joined by smooth collars R(s) of exotic matter (the null energy condition fails at each throat); not an exact vacuum wormhole.",
            )
        } else {
            (
                "Multi-mouth (thin-shell)",
                "Flat regions glued at spherical shells of exotic matter; not a smooth or exact vacuum wormhole.",
            )
        };
        format!(
            "{title}: {} | {at}{selected}{edges}{}\n\
             {model} The camera is moved by hand.\n\
             L: scene, click a mouth or Tab: select its pair, Y/U: twist, A/S: spin, O: spin axis, J/K: collar length, N/M: throat radius, G/B: move its mouth here away/closer, Ins/Del: add/remove a pair, C: reconnect its far end, PgUp/PgDn: add/remove a region, 1-9: go to region 0-8, T: turn, D: collar glow (flashes every 8; polarization views show its polarization, grey where a rotating collar leaves it unmeasured), V outcomes (region colour, dimmer per crossing; magenta undecided, red crossing budget, violet near a circular orbit, orange step budget, yellow numerical, green trapped)\n\
             Right-drag: look, scroll/Up/Down: walk through the mouths. The checkered spheres around each mouth are opaque test objects (no gravity), placed for parallax. Region r shows skybox (current + r), named on the Skies line; a repeated or still-loading sky is tinted. 0: next skybox.",
            scene.name,
            self.notice
                .as_ref()
                .map_or(String::new(), |n| format!(" | ! {n}")),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NetworkAction {
    Scene,
    NextPair,
    Length(isize),
    Radius(isize),
    Twist(f64),
    Spin(f64),
    Axis,
    Turn,
    Outcomes,
    Glow,
    Move(f64),
    Region(usize),
    AddPair,
    RemovePair,
    Reconnect,
    Regions(isize),
}

pub fn apply(view: &mut NetworkView, action: NetworkAction) {
    match action {
        NetworkAction::Scene => {
            let (outcomes, glow) = (view.outcomes, view.glow);
            *view = NetworkView::new(view.scene + 1);
            (view.outcomes, view.glow) = (outcomes, glow);
        }
        NetworkAction::NextPair => view.select_next(),
        NetworkAction::Length(step) => view.length(step),
        NetworkAction::Radius(step) => view.radius(step),
        NetworkAction::Twist(angle) => view.twist(angle),
        NetworkAction::Spin(delta) => view.spin(delta),
        NetworkAction::Axis => view.axis(),
        NetworkAction::Turn => view.observer.forward = -view.observer.forward,
        NetworkAction::Outcomes => view.outcomes = !view.outcomes,
        NetworkAction::Glow => view.glow = view.glow.xor(Some(0.0)),
        NetworkAction::Move(distance) => view.move_mouth(distance),
        NetworkAction::Region(region) => view.enter_region(region),
        NetworkAction::AddPair => view.add_pair(),
        NetworkAction::RemovePair => view.remove_pair(),
        NetworkAction::Reconnect => view.reconnect(),
        NetworkAction::Regions(step) => view.change_regions(step),
    }
}

const LOOK_SPEED: f64 = 0.005;
const GAMEPAD_TURN_SPEED: f64 = 1.8;
const WALK_SPEED: f64 = 4.0;
/// How far `G`/`B` move a mouth.
const MOVE_STEP: f64 = 1.0;
/// How far ahead of the camera `Insert` puts a new pair's mouth.
const NEW_DISTANCE: f64 = 5.0;
/// Largest cursor travel, in logical pixels, between press and release of a click.
const CLICK_SLOP: f64 = 4.0;
const TWIST: f64 = std::f64::consts::PI / 12.0;
const SPIN_STEP: f64 = 0.05;
/// Collar lengths L/a offered by `J`/`K`; 0 is a thin shell.
const LENGTHS: [f64; 6] = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0];
/// Throat radii a offered by `N`/`M`, including every scene's own.
const RADII: [f64; 6] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.5];
/// Spin axes offered by `O`, in end 0's exterior coordinates.
const AXES: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Controller: either stick looks, RT/LT walk forward/back, D-pad right changes the
/// scene, RB selects the next pair, D-pad up/down twist it, D-pad left steps its spin,
/// the right-stick click steps its collar length, the left-stick click its throat
/// radius, LB turns around, B shows outcomes.
pub fn apply_gamepad(view: &mut NetworkView, pad: &Gamepad, dt: f64) {
    for (button, action) in [
        (GamepadButton::DPadRight, NetworkAction::Scene),
        (GamepadButton::RightTrigger, NetworkAction::NextPair),
        (GamepadButton::RightThumb, NetworkAction::Length(1)),
        (GamepadButton::LeftThumb, NetworkAction::Radius(1)),
        (GamepadButton::DPadUp, NetworkAction::Twist(TWIST)),
        (GamepadButton::DPadDown, NetworkAction::Twist(-TWIST)),
        (GamepadButton::DPadLeft, NetworkAction::Spin(SPIN_STEP)),
        (GamepadButton::LeftTrigger, NetworkAction::Turn),
        (GamepadButton::East, NetworkAction::Outcomes),
    ] {
        if pad.just_pressed(button) {
            apply(view, action);
        }
    }
    let look =
        (stick(pad.left_stick()) + stick(pad.right_stick())).as_dvec2() * GAMEPAD_TURN_SPEED * dt;
    if look != bevy::math::DVec2::ZERO {
        view.observer.look(look.x, -look.y);
    }
    let travel = axis(pad.get(GamepadButton::RightTrigger2).unwrap_or(0.0))
        - axis(pad.get(GamepadButton::LeftTrigger2).unwrap_or(0.0));
    if travel != 0.0 {
        view.walk(f64::from(travel) * WALK_SPEED * dt);
    }
}

#[allow(clippy::too_many_arguments)] // Bevy system parameters
pub fn update_network_controls(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    time: Res<Time>,
    mut view: ResMut<BridgeView>,
    cam: Res<OrbitalCamera>,
    gamepads: Query<&Gamepad>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut press: Local<Option<DVec2>>,
) {
    if view.mode != SimulationView::MouthNetwork {
        return;
    }
    let network = &mut view.network;
    // A left click that barely moves picks a mouth; a drag looks around. `cam.dragging`
    // is false for a press that began on a panel.
    let window = windows.single().ok();
    let cursor = window
        .and_then(|w| w.cursor_position())
        .map(|c| c.as_dvec2());
    if mouse.just_pressed(MouseButton::Left) {
        *press = cursor.filter(|_| cam.dragging);
    }
    if mouse.just_released(MouseButton::Left)
        && let (Some(from), Some(at), Some(w)) = (press.take(), cursor, window)
        && from.distance(at) < CLICK_SLOP
    {
        let size = DVec2::new(f64::from(w.width()), f64::from(w.height()));
        network.pick(
            network
                .observer
                .sight(at, size, f64::from(cam.tan_half_fov())),
        );
    }
    if let Some(pad) = active_gamepad(&gamepads) {
        apply_gamepad(network, pad, time.delta_secs_f64());
    }
    for (key, action) in [
        (KeyCode::KeyL, NetworkAction::Scene),
        (KeyCode::Tab, NetworkAction::NextPair),
        (KeyCode::KeyJ, NetworkAction::Length(-1)),
        (KeyCode::KeyK, NetworkAction::Length(1)),
        (KeyCode::KeyN, NetworkAction::Radius(-1)),
        (KeyCode::KeyM, NetworkAction::Radius(1)),
        (KeyCode::KeyO, NetworkAction::Axis),
        (KeyCode::KeyY, NetworkAction::Twist(-TWIST)),
        (KeyCode::KeyU, NetworkAction::Twist(TWIST)),
        (KeyCode::KeyA, NetworkAction::Spin(-SPIN_STEP)),
        (KeyCode::KeyS, NetworkAction::Spin(SPIN_STEP)),
        (KeyCode::KeyT, NetworkAction::Turn),
        (KeyCode::KeyV, NetworkAction::Outcomes),
        (KeyCode::KeyD, NetworkAction::Glow),
        (KeyCode::KeyG, NetworkAction::Move(MOVE_STEP)),
        (KeyCode::KeyB, NetworkAction::Move(-MOVE_STEP)),
        (KeyCode::Insert, NetworkAction::AddPair),
        (KeyCode::Delete, NetworkAction::RemovePair),
        (KeyCode::KeyC, NetworkAction::Reconnect),
        (KeyCode::PageUp, NetworkAction::Regions(1)),
        (KeyCode::PageDown, NetworkAction::Regions(-1)),
    ] {
        if keys.just_pressed(key) {
            apply(network, action);
        }
    }
    for (region, key) in [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ]
    .into_iter()
    .enumerate()
    {
        if keys.just_pressed(key) {
            apply(network, NetworkAction::Region(region));
        }
    }
    let delta = motion.delta.as_dvec2() * LOOK_SPEED;
    if delta != bevy::math::DVec2::ZERO && (cam.dragging || mouse.pressed(MouseButton::Right)) {
        network.observer.look(delta.x, delta.y);
    }
    let held = f64::from(u8::from(keys.pressed(KeyCode::ArrowUp)))
        - f64::from(u8::from(keys.pressed(KeyCode::ArrowDown)));
    let step = held * WALK_SPEED * time.delta_secs_f64() + 0.5 * f64::from(scroll.delta.y);
    if step != 0.0 {
        network.walk(step);
    }
    if let Some(t) = &mut network.glow {
        *t += time.delta_secs_f64();
    }
    // `sync_camera_uniform` resets the accumulation when any of this changed.
}

#[cfg(test)]
mod tests {
    use super::*;

    fn orthonormal(o: &Observer) -> bool {
        let r = o.right();
        [o.forward, o.up, r]
            .iter()
            .all(|v| v.is_finite() && (v.length() - 1.0).abs() < 1e-12)
            && o.forward.dot(o.up).abs() < 1e-12
    }

    #[test]
    fn the_default_scene_is_the_smooth_collar() {
        assert_eq!(NetworkView::default().net.scene.name, "Smooth collar");
    }

    #[test]
    fn d_toggles_the_glow_from_zero_and_a_new_scene_keeps_it() {
        let mut view = NetworkView::new(0);
        apply(&mut view, NetworkAction::Glow);
        assert_eq!(view.glow, Some(0.0));
        view.glow = Some(3.0);
        apply(&mut view, NetworkAction::Scene);
        assert_eq!(view.glow, Some(3.0));
        apply(&mut view, NetworkAction::Glow);
        assert_eq!(view.glow, None);
    }

    #[test]
    fn the_camera_walks_into_the_other_region_and_back() {
        let mut view = NetworkView::new(0);
        assert_eq!(view.observer.region, 0);
        for _ in 0..100 {
            view.walk(0.1);
            assert!(orthonormal(&view.observer) && view.notice.is_none());
        }
        // 6 to the shell, then 4 out of the partner, facing away from it.
        assert_eq!(view.observer.region, 1);
        assert!((view.observer.position - DVec3::new(0.0, 0.0, 6.0)).length() < 1e-9);
        assert!((view.observer.forward - DVec3::Z).length() < 1e-9);
        apply(&mut view, NetworkAction::Turn);
        view.walk(10.0);
        assert_eq!(view.observer.region, 0);
        assert!((view.observer.position - DVec3::new(0.0, 0.0, 8.0)).length() < 1e-9);
    }

    #[test]
    fn the_camera_walks_through_a_smooth_collar() {
        let mut view = NetworkView::new(6);
        let pair = view.net.scene.pairs[0].clone();
        // 12 - r_join to the join sphere, then half a unit into the collar.
        let to_join = 12.0 - pair.join_radius();
        view.walk(to_join + 0.5);
        assert_eq!(view.observer.region, COLLAR as usize);
        assert!((view.observer.s + pair.length - 0.5).abs() < 1e-6);
        assert!(orthonormal(&view.observer) && view.status().contains("collar of pair 0"));
        // A radial transit is 2L, then out of the far end.
        view.walk(2.0 * pair.length);
        assert_eq!(view.observer.region, 1);
        assert!(orthonormal(&view.observer) && view.observer.s == 0.0);
    }

    #[test]
    fn a_walk_past_the_crossing_budget_is_refused() {
        let mut view = NetworkView::new(3);
        view.observer.position = DVec3::ZERO;
        view.observer.forward = DVec3::X;
        view.observer.up = DVec3::Y;
        let before = view.observer;
        view.walk(1000.0);
        assert_eq!(view.observer, before);
        assert!(view.notice.is_some());
    }

    #[test]
    fn twists_and_scenes_validate() {
        let mut view = NetworkView::new(0);
        apply(&mut view, NetworkAction::Twist(TWIST));
        assert!((view.net.scene.pairs[0].rotation[2] - TWIST).abs() < 1e-15);
        assert!(view.notice.is_none());
        for i in 1..=scenes().len() {
            apply(&mut view, NetworkAction::Scene);
            assert_eq!(view.scene, i % scenes().len());
            assert!(view.status().contains(view.net.scene.name));
        }
        // The no-mouth scene has nothing to twist.
        let mut empty = NetworkView::new(5);
        apply(&mut empty, NetworkAction::Twist(TWIST));
        assert!(empty.notice.is_some());
    }

    #[test]
    fn spin_edits_validate_and_wrap() {
        let mut view = NetworkView::new(6);
        for _ in 0..9 {
            apply(&mut view, NetworkAction::Spin(SPIN_STEP));
        }
        assert!((view.net.scene.pairs[0].spin - 0.45).abs() < 1e-12 && view.notice.is_none());
        assert!(view.status().contains("pair 0 j = +0.45"));
        apply(&mut view, NetworkAction::Spin(SPIN_STEP));
        assert!((view.net.scene.pairs[0].spin + 0.45).abs() < 1e-12);
        // A thin shell has nothing to rotate.
        let mut shell = NetworkView::new(0);
        apply(&mut shell, NetworkAction::Spin(SPIN_STEP));
        assert!(shell.notice.as_ref().is_some_and(|n| n.contains("spin")));
        assert_eq!(shell.net.scene.pairs[0].spin, 0.0);
    }

    #[test]
    fn edits_change_the_selected_pair_and_keep_the_camera_valid() {
        let named = |name: &str| scenes().iter().position(|s| s.name == name).unwrap();
        // Tab selects pair 1 of the counter-rotating ends; spin changes it alone.
        let mut view = NetworkView::new(named("Three ends by counter-rotating collars"));
        apply(&mut view, NetworkAction::NextPair);
        assert_eq!(view.selected, 1);
        apply(&mut view, NetworkAction::Spin(SPIN_STEP));
        let pairs = &view.net.scene.pairs;
        assert!((pairs[0].spin - 0.2).abs() < 1e-12 && (pairs[1].spin + 0.15).abs() < 1e-12);
        assert!(view.status().contains("pair 1 of 2"));
        assert!(view.status().starts_with("Multi-mouth (rotating collars)"));
        apply(&mut view, NetworkAction::NextPair);
        assert_eq!(view.selected, 0);
        // The smooth collar, a = 2, L/a = 2, camera at z = 12: L/a = 4 joins at 7, then
        // 8 would join at 12 and swallow the camera, so it is refused.
        let mut view = NetworkView::new(named("Smooth collar"));
        apply(&mut view, NetworkAction::Length(1));
        assert_eq!(
            (view.net.scene.pairs[0].length, view.notice.as_ref()),
            (8.0, None)
        );
        apply(&mut view, NetworkAction::Length(1));
        assert_eq!(view.net.scene.pairs[0].length, 8.0);
        assert!(view.notice.as_ref().is_some_and(|n| n.contains("camera")));
        // Down to a thin shell, which shows as one.
        for _ in 0..4 {
            apply(&mut view, NetworkAction::Length(-1));
        }
        assert_eq!(view.net.scene.pairs[0].length, 0.0);
        assert!(view.status().contains("thin shell"));
        assert!(view.status().starts_with("Multi-mouth (thin-shell)"));
        // A camera at s = -3 in the L = 4 collar refuses L = 2.
        let mut view = NetworkView::new(named("Smooth collar"));
        view.walk(8.5);
        assert!(view.observer.region >= COLLAR as usize && (view.observer.s + 3.0).abs() < 1e-6);
        apply(&mut view, NetworkAction::Length(-1));
        assert_eq!(view.net.scene.pairs[0].length, 4.0);
        assert!(
            view.notice
                .as_ref()
                .is_some_and(|n| n.contains("collar position"))
        );
        // No mouths: nothing to select.
        let mut empty = NetworkView::new(named("No mouths"));
        apply(&mut empty, NetworkAction::NextPair);
        assert!(empty.notice.is_some());
    }

    #[test]
    fn radius_and_axis_edits_validate() {
        let named = |name: &str| scenes().iter().position(|s| s.name == name).unwrap();
        let pair = |view: &NetworkView| {
            let p = &view.net.scene.pairs[0];
            (p.radius, p.length, p.axis)
        };
        // The smooth collar (a = 2, L = 4, camera at z = 12) keeps L/a = 2 and wraps.
        let mut view = NetworkView::new(named("Smooth collar"));
        apply(&mut view, NetworkAction::Radius(1));
        assert_eq!((pair(&view).0, pair(&view).1), (3.0, 6.0));
        apply(&mut view, NetworkAction::Radius(1));
        assert_eq!((pair(&view).0, pair(&view).1), (4.5, 9.0));
        assert!(view.status().contains("a = 4.50"));
        apply(&mut view, NetworkAction::Radius(1));
        assert_eq!(
            (pair(&view).0, pair(&view).1, view.notice.as_ref()),
            (0.5, 1.0, None)
        );
        apply(&mut view, NetworkAction::Radius(-1));
        assert_eq!(pair(&view).0, 4.5);
        // A camera at s = -3 in the L = 4 collar refuses a = 1.5 (L = 3).
        let mut view = NetworkView::new(named("Smooth collar"));
        view.walk(8.5);
        apply(&mut view, NetworkAction::Radius(-1));
        assert_eq!(pair(&view).0, 2.0);
        assert!(
            view.notice
                .as_ref()
                .is_some_and(|n| n.contains("collar position"))
        );
        // The rotating collar's axis cycles y → z → x → y.
        let mut view = NetworkView::new(named("Rotating collar"));
        for (axis, name) in [
            ([0.0, 0.0, 1.0], "z"),
            ([1.0, 0.0, 0.0], "x"),
            ([0.0, 1.0, 0.0], "y"),
        ] {
            apply(&mut view, NetworkAction::Axis);
            assert_eq!((pair(&view).2, view.notice.as_ref()), (axis, None));
            assert!(view.status().contains(&format!("spin axis {name}")));
        }
    }

    #[test]
    fn clicking_a_mouth_selects_its_pair() {
        let named = |name: &str| scenes().iter().position(|s| s.name == name).unwrap();
        let mut view = NetworkView::new(named("Three ends"));
        let at = view.observer.position;
        // Aim at each region-0 mouth's centre: pair 0 at x = -5, pair 1 at x = 5.
        for (center, pair) in [
            (DVec3::new(5.0, 0.0, 0.0), 1),
            (DVec3::new(-5.0, 0.0, 0.0), 0),
        ] {
            view.pick((center - at).normalize());
            assert_eq!((view.selected, view.notice.as_ref()), (pair, None));
        }
        // Looking away selects nothing and says so.
        view.pick((at - DVec3::new(-5.0, 0.0, 0.0)).normalize());
        assert_eq!(view.selected, 0);
        assert!(view.notice.as_ref().is_some_and(|n| n.contains("no mouth")));
        // The window centre is the forward ray; the right edge turns towards `right`.
        let o = view.observer;
        let size = DVec2::new(800.0, 600.0);
        assert!((o.sight(size / 2.0, size, 0.5) - o.forward).length() < 1e-12);
        let edge = o.sight(DVec2::new(800.0, 300.0), size, 0.5);
        assert!((edge.dot(o.right()) / edge.dot(o.forward) - 0.5 * 800.0 / 600.0).abs() < 1e-12);
        // Inside a collar picking is refused.
        let mut view = NetworkView::new(named("Smooth collar"));
        view.walk(8.5);
        view.pick(view.observer.forward);
        assert!(view.notice.as_ref().is_some_and(|n| n.contains("collar")));
    }

    #[test]
    fn mouths_move_along_the_view_and_regions_can_be_entered() {
        let named = |name: &str| scenes().iter().position(|s| s.name == name).unwrap();
        // Three ends: region 0 has pair 0's mouth at x = -5 and pair 1's at x = 5, a = 2.
        let mut view = NetworkView::new(named("Three ends"));
        view.observer.forward = DVec3::X;
        view.observer.up = DVec3::Y;
        let center = |view: &NetworkView, pair: usize| view.net.scene.pairs[pair].ends[0].center;
        apply(&mut view, NetworkAction::Move(MOVE_STEP));
        assert_eq!(
            (center(&view, 0), view.notice.as_ref()),
            ([-4.0, 0.0, 0.0], None)
        );
        // Five more units (to x = 1) would overlap pair 1's ball: refused, scene kept.
        view.move_mouth(5.0);
        assert_eq!(center(&view, 0), [-4.0, 0.0, 0.0]);
        assert!(view.notice.is_some());
        apply(&mut view, NetworkAction::Move(-MOVE_STEP));
        assert_eq!(center(&view, 0), [-5.0, 0.0, 0.0]);
        // Region 1 holds only pair 0's other end; pair 1 has no mouth there.
        apply(&mut view, NetworkAction::Region(1));
        assert_eq!((view.observer.region, view.notice.as_ref()), (1, None));
        apply(&mut view, NetworkAction::NextPair);
        apply(&mut view, NetworkAction::Move(MOVE_STEP));
        assert!(
            view.notice
                .as_ref()
                .is_some_and(|n| n.contains("no mouth in region 1"))
        );
        apply(&mut view, NetworkAction::Region(3));
        assert_eq!(view.observer.region, 1);
        assert!(
            view.notice
                .as_ref()
                .is_some_and(|n| n.contains("3 regions"))
        );
        assert!(orthonormal(&view.observer));
    }

    #[test]
    fn pairs_and_regions_can_be_added_reconnected_and_removed() {
        let named = |name: &str| scenes().iter().position(|s| s.name == name).unwrap();
        // Single pair: regions 0 and 1, a pair at the origin, camera at z = 8 looking -z.
        let mut view = NetworkView::new(named("Single pair"));
        let ends = |view: &NetworkView| -> Vec<[usize; 2]> {
            let pairs = &view.net.scene.pairs;
            pairs
                .iter()
                .map(|p| [p.ends[0].region, p.ends[1].region])
                .collect()
        };
        // Facing away from the pair, a new pair 5 ahead joins region 0 to region 1.
        apply(&mut view, NetworkAction::Turn);
        apply(&mut view, NetworkAction::AddPair);
        assert_eq!(
            (ends(&view), view.selected, view.notice.as_ref()),
            (vec![[0, 1], [0, 1]], 1, None)
        );
        assert_eq!(view.net.scene.pairs[1].ends[0].center, [0.0, 0.0, 13.0]);
        assert!(view.status().contains("pairs (region-region): 0-1 [0-1]"));
        // Facing the pair, the new mouth would overlap it: refused, scene kept.
        apply(&mut view, NetworkAction::Turn);
        apply(&mut view, NetworkAction::AddPair);
        assert_eq!(ends(&view).len(), 2);
        assert!(view.notice.as_ref().is_some_and(|n| n.contains("overlap")));
        // A third region; reconnect the new pair's far end to it.
        apply(&mut view, NetworkAction::Regions(1));
        apply(&mut view, NetworkAction::Reconnect);
        assert_eq!(
            (view.net.scene.regions, ends(&view)),
            (3, vec![[0, 1], [0, 2]])
        );
        // Region 2 has a mouth now, so it cannot go; once the pair is removed it can.
        apply(&mut view, NetworkAction::Regions(-1));
        assert!(
            view.notice
                .as_ref()
                .is_some_and(|n| n.contains("still has mouths"))
        );
        apply(&mut view, NetworkAction::RemovePair);
        assert_eq!((ends(&view), view.selected), (vec![[0, 1]], 0));
        apply(&mut view, NetworkAction::Regions(-1));
        assert_eq!((view.net.scene.regions, view.notice.as_ref()), (2, None));
        // Region 1 holds pair 0's other end, and region 0 the camera.
        apply(&mut view, NetworkAction::Regions(-1));
        assert_eq!(view.net.scene.regions, 2);
        apply(&mut view, NetworkAction::RemovePair);
        apply(&mut view, NetworkAction::RemovePair);
        assert!(
            view.notice
                .as_ref()
                .is_some_and(|n| n.contains("no mouths"))
        );
        // One region: a new pair's ends sit either side of the camera.
        apply(&mut view, NetworkAction::Regions(-1));
        apply(&mut view, NetworkAction::AddPair);
        assert_eq!((view.net.scene.regions, ends(&view)), (1, vec![[0, 0]]));
        apply(&mut view, NetworkAction::Reconnect);
        assert!(
            view.notice
                .as_ref()
                .is_some_and(|n| n.contains("add a region"))
        );
        // Inside a collar, adding and removing are refused.
        let mut view = NetworkView::new(named("Smooth collar"));
        view.walk(8.5);
        apply(&mut view, NetworkAction::RemovePair);
        assert!(view.notice.as_ref().is_some_and(|n| n.contains("collar")));
        assert_eq!(view.net.scene.pairs.len(), 1);
    }

    #[test]
    fn gamepad_walks_and_looks() {
        let mut view = NetworkView::new(0);
        let start = view.observer;
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadButton::RightTrigger2, 1.0);
        apply_gamepad(&mut view, &pad, 0.1);
        assert!((view.observer.position.z - (start.position.z - 0.4)).abs() < 1e-9);
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadAxis::RightStickY, 1.0);
        apply_gamepad(&mut view, &pad, 0.1);
        assert!(view.observer.forward.dot(start.up) > 0.1 && orthonormal(&view.observer));
    }
}
