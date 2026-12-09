//! Free flight through the wormhole scenes: the game's controls drive the
//! simulator's own wormhole cameras, so every move follows the scene's geometry and
//! crossing a throat or a mouth is just flying on.

use bevy::{
    input::mouse::AccumulatedMouseMotion,
    math::{DQuat, DVec3},
    prelude::*,
    window::{CursorOptions, PrimaryWindow},
};
use black_hole::wormhole::network::{ring, shared::COLLAR};

use crate::{
    bridge::{BridgeView, SimulationView},
    controller::{active_gamepad, flight, grab_cursor, mouse_captured},
    game::BRAKE_RATE,
    network_view::NetworkView,
    screen::{Choice, ENTRIES, Scene, Screen, fresh_scene, showing},
};

/// Thrust and top speed, in scene units (the Ellis throat radius is 4).
const THRUST: f64 = 3.0;
const TOP_SPEED: f64 = 6.0;

/// Flies the menu's chosen `Scene::Fly` entry.
pub struct FlyPlugin;

/// Velocity in the camera's (right, up, forward) components: walking transports the
/// frame, so these stay put; only turning the view re-expresses them.
#[derive(Resource, Default)]
struct Velocity(DVec3);

#[derive(Resource)]
struct Title(&'static str);

#[derive(Component)]
struct Hud;

impl Plugin for FlyPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Velocity>()
            .insert_resource(Title(""))
            .add_systems(OnEnter(Screen::Fly), setup.after(fresh_scene))
            .add_systems(
                Update,
                (grab_cursor, fly, hud).chain().run_if(showing(Screen::Fly)),
            );
    }
}

#[cfg_attr(test, mutants::skip)] // entity spawning only
fn setup(mut commands: Commands, choice: Res<Choice>, mut view: ResMut<BridgeView>) {
    let (title, _, Scene::Fly(mode, preset)) = ENTRIES[choice.entry] else {
        return;
    };
    view.mode = mode;
    if let (Some(preset), Some(throats)) = (preset, view.throat_view_mut()) {
        throats.select(preset);
    }
    if mode == SimulationView::MouthNetwork {
        view.network = NetworkView::from_scene(ring(choice.regions));
    }
    commands.insert_resource(Velocity::default());
    commands.insert_resource(Title(title));
    commands.spawn((
        DespawnOnExit(Screen::Fly),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(16.0),
            bottom: Val::Px(12.0),
            ..default()
        },
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(15.0),
            ..default()
        },
        TextColor(Color::srgb(0.6, 1.0, 0.8)),
        Hud,
    ));
}

fn to_world((forward, up): (DVec3, DVec3), c: DVec3) -> DVec3 {
    c.x * forward.cross(up) + c.y * up + c.z * forward
}
fn to_local((forward, up): (DVec3, DVec3), v: DVec3) -> DVec3 {
    DVec3::new(v.dot(forward.cross(up)), v.dot(up), v.dot(forward))
}

/// The frame turned by `turn` about its own axes, as `Transform::rotate_local_*`:
/// x pitch about right, y yaw about up, z roll about back.
fn turned((forward, up): (DVec3, DVec3), turn: Vec3) -> (DVec3, DVec3) {
    let turn = turn.as_dvec3();
    let rotation = DQuat::from_axis_angle(up, turn.y)
        * DQuat::from_axis_angle(forward.cross(up), turn.x)
        * DQuat::from_axis_angle(-forward, turn.z);
    let forward = (rotation * forward).normalize();
    let up = rotation * up;
    (forward, (up - forward * forward.dot(up)).normalize())
}

fn frame(view: &BridgeView) -> (DVec3, DVec3) {
    match view.throat_view() {
        Some(throats) => (throats.observer.forward, throats.observer.up),
        None => (view.network.observer.forward, view.network.observer.up),
    }
}

/// One frame of flight: turn, thrust, then move along the scene's geometry.
fn steer(
    view: &mut BridgeView,
    velocity: &mut DVec3,
    push: DVec3,
    turn: Vec3,
    brake: bool,
    dt: f64,
) {
    let before = frame(view);
    let after = turned(before, turn);
    *velocity = to_local(after, to_world(before, *velocity));
    *velocity += push * THRUST * dt;
    if brake {
        *velocity *= (1.0 - f64::from(BRAKE_RATE) * dt).max(0.0);
    }
    *velocity = velocity.clamp_length_max(TOP_SPEED);
    let step = *velocity * dt;
    if let Some(throats) = view.throat_view_mut() {
        let observer = &mut throats.observer;
        (observer.forward, observer.up) = after;
        let profile = &throats.geometry.profile;
        let radius = profile.q(observer.l).sqrt();
        let slope = profile.half_dq(observer.l) / radius;
        observer.fly(to_world(after, step), (radius, slope));
    } else {
        let network = &mut view.network;
        (network.observer.forward, network.observer.up) = after;
        let distance = step.length();
        // A move into a mouth's margin is refused: stop there, as against a wall.
        if distance > 0.0
            && !network
                .observer
                .fly(&network.net, step / distance, distance)
        {
            *velocity = DVec3::ZERO;
        }
    }
}

#[allow(clippy::too_many_arguments)] // Bevy system parameters
fn fly(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Res<AccumulatedMouseMotion>,
    cursor: Query<&CursorOptions, With<PrimaryWindow>>,
    gamepads: Query<&Gamepad>,
    mut view: ResMut<BridgeView>,
    mut velocity: ResMut<Velocity>,
) {
    let dt = time.delta_secs();
    let input = flight(
        &keys,
        &motion,
        mouse_captured(&cursor),
        active_gamepad(&gamepads),
        dt,
        true,
    );
    // The dust clock runs as in the simulator.
    if view.mode.wormhole() && view.matter_enabled {
        view.matter_time += f64::from(dt);
    }
    // `push` is in Bevy's local axes, z back.
    let push = DVec3::new(
        f64::from(input.push.x),
        f64::from(input.push.y),
        -f64::from(input.push.z),
    );
    steer(
        &mut view,
        &mut velocity.0,
        push,
        input.turn,
        input.brake,
        f64::from(dt),
    );
}

fn hud(
    view: Res<BridgeView>,
    velocity: Res<Velocity>,
    title: Res<Title>,
    gamepads: Query<&Gamepad>,
    mut text: Query<&mut Text, With<Hud>>,
) {
    let Ok(mut text) = text.single_mut() else {
        return;
    };
    let place = match view.throat_view() {
        Some(throats) => {
            let l = throats.observer.l;
            let radius = throats.geometry.profile.q(l).sqrt();
            let side = if l >= 0.0 {
                "first sky's side"
            } else {
                "second sky's side"
            };
            format!("l {l:+.1}   areal radius {radius:.1}   {side}")
        }
        None => match view.network.observer.region {
            region if region >= COLLAR as usize => "inside a collar".to_owned(),
            region => format!("region {region}"),
        },
    };
    let controls = if active_gamepad(&gamepads).is_some() {
        "L stick thrust  R stick look  RB/LB up/down  D-pad roll  LT brake  Start menu"
    } else {
        "Click to look  WASD thrust  Space/Ctrl up/down  Q/E roll  X brake  Esc free mouse  Backspace menu"
    };
    **text = format!(
        "{}   {place}   speed {:.1}\n{controls}",
        title.0,
        velocity.0.length()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::throats::Observer;
    use proptest::prelude::*;

    fn ellis(l: f64) -> (f64, f64) {
        let a = 4.0_f64;
        let radius = l.hypot(a);
        (radius, l / radius)
    }

    proptest! {
        /// In flat space (R = l, R' = 1) flying straight must trace a straight line in
        /// the Cartesian picture x = l n, with the view never turning.
        #[test]
        fn flat_space_flight_is_straight(
            heading in (-1.0..1.0_f64, -1.0..1.0_f64, -1.0..1.0_f64),
            turns in 0.0..std::f64::consts::TAU,
        ) {
            let heading = DVec3::from(heading);
            prop_assume!(heading.length() > 0.2);
            let mut observer = Observer::new(100.0);
            observer.normal = DQuat::from_rotation_y(turns) * observer.normal;
            let start = observer.l * observer.normal;
            let (forward, up) = (observer.forward, observer.up);
            let direction = to_world((forward, up), heading.normalize());
            // 50 units in 0.05 steps, about three seconds of flight at top speed.
            for _ in 0..1000 {
                observer.fly(to_world((observer.forward, observer.up), heading.normalize()) * 0.05, (observer.l, 1.0));
            }
            let end = observer.l * observer.normal;
            prop_assert!((end - (start + direction * 50.0)).length() < 0.05, "{end}");
            prop_assert!(observer.forward.dot(forward) > 1.0 - 1e-12 && observer.up.dot(up) > 1.0 - 1e-12);
        }
    }

    #[test]
    fn flying_round_the_throat_comes_back_to_the_start() {
        // At l = 0, R' = 0: a great circle of radius a, with a trivial holonomy.
        let mut observer = Observer::new(0.0);
        observer.forward = observer.normal.any_orthonormal_vector();
        observer.up = observer.normal.cross(observer.forward);
        let start = observer;
        let steps = 2000;
        let step = std::f64::consts::TAU * 4.0 / f64::from(steps);
        for _ in 0..steps {
            observer.fly(observer.forward * step, ellis(observer.l));
        }
        assert!((observer.normal - start.normal).length() < 1e-6);
        assert!((observer.forward - start.forward).length() < 1e-6);
        assert!(observer.l.abs() < 1e-9);
    }

    #[test]
    fn flying_into_the_ellis_throat_comes_out_the_other_side() {
        let mut view = BridgeView::default();
        view.mode = SimulationView::MultiThroat;
        view.throat_view_mut().unwrap().select(3);
        // Face the throat and thrust until well past it.
        let observer = &mut view.throat_view_mut().unwrap().observer;
        observer.forward = -observer.normal;
        observer.up = observer.normal.any_orthonormal_vector();
        let mut velocity = DVec3::ZERO;
        for _ in 0..600 {
            steer(
                &mut view,
                &mut velocity,
                DVec3::Z,
                Vec3::ZERO,
                false,
                1.0 / 60.0,
            );
        }
        let observer = view.throat_view().unwrap().observer;
        assert!(observer.l < -12.0, "l = {}", observer.l);
        assert!(observer.forward.dot(observer.normal) < -0.999);
    }

    #[test]
    fn turning_keeps_the_velocity_and_strafing_walks_the_network() {
        let mut view = BridgeView::default();
        view.mode = SimulationView::MouthNetwork;
        let start = view.network.observer;
        // A turn alone re-expresses the velocity without changing it.
        let mut velocity = DVec3::new(0.0, 0.0, 1.0e-9);
        let before = to_world(frame(&view), velocity);
        steer(
            &mut view,
            &mut velocity,
            DVec3::ZERO,
            Vec3::new(0.0, 0.5, 0.0),
            false,
            0.0,
        );
        assert!((to_world(frame(&view), velocity) - before).length() < 1e-15);
        // Strafe right: the position moves along the old right, the view stays turned.
        let (forward, up) = frame(&view);
        let mut velocity = DVec3::ZERO;
        steer(&mut view, &mut velocity, DVec3::X, Vec3::ZERO, false, 0.5);
        let moved = view.network.observer.position - start.position;
        assert!(moved.length() > 0.7, "refused: {moved}");
        assert!(moved.normalize().dot(forward.cross(up)) > 0.999, "{moved}");
        let (after_forward, after_up) = frame(&view);
        assert!((after_forward - forward).length() < 1e-12 && (after_up - up).length() < 1e-12);
    }
}
