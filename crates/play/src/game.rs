//! First playable slice, run with `cargo run --release -- --game`: fly a ship
//! through the debris belt around a single Kerr hole, sweep up small pieces with
//! the tractor beam, spacewalk for the big ones, and sell at the station for
//! upgrades. The belt is the renderer's swarm, so every piece is lensed.

use bevy::{
    input::mouse::AccumulatedMouseMotion,
    prelude::*,
    window::{CursorOptions, PrimaryWindow},
};

use crate::{
    camera::{OrbitalCamera, PerspectiveCamera},
    controller::{active_gamepad, flight, grab_cursor, held, mouse_captured, tapped},
    screen::{Screen, fresh_scene, lone_black_hole, showing},
    simulation::DiskConfig,
    swarm::{GpuSwarmBody, Swarm, swarm_bodies},
};

/// Coordinate time per real second, in r_g/c: light covers 5 r_g a second, so
/// every top speed below stays under c and the belt drifts at about 1 r_g/s.
const TIME_SCALE: f32 = 5.0;
const BODIES: u32 = 4096;
const STATION: Vec3 = Vec3::new(0.0, 6.0, 56.0);
const DOCK_RANGE: f32 = 5.0;
const BOARD_RANGE: f32 = 1.2;
/// Inside this radius the hole wins: well outside the horizon, so the camera never meets it.
const LOST_RADIUS: f32 = 4.0;
const MAX_LEVEL: u8 = 3;
pub(crate) const BRAKE_RATE: f32 = 3.0;
/// Jetpack thrust and top speed, and how far gloved hands reach past a piece's surface.
const SUIT_THRUST: (f32, f32) = (0.8, 1.2);
const HAND_REACH: f32 = 0.6;

const BEAM: usize = 0;
const HOLD: usize = 1;
const ENGINE: usize = 2;
const SUIT: usize = 3;
/// Name, key, and the D-pad direction that buys it while docked.
const UPGRADES: [(&str, KeyCode, GamepadButton, &str); 4] = [
    ("Beam", KeyCode::Digit1, GamepadButton::DPadUp, "Up"),
    ("Hold", KeyCode::Digit2, GamepadButton::DPadRight, "Right"),
    ("Engine", KeyCode::Digit3, GamepadButton::DPadDown, "Down"),
    ("Suit", KeyCode::Digit4, GamepadButton::DPadLeft, "Left"),
];

fn beam(level: u8) -> (f32, f32) {
    // Range past the surface, then the largest piece it can lift; level 3 lifts all.
    (1.5 + 0.5 * f32::from(level), 0.3 + 0.07 * f32::from(level))
}
fn hold_capacity(level: u8) -> usize {
    20 + 15 * usize::from(level)
}
fn engine(level: u8) -> (f32, f32) {
    (1.5 + 0.75 * f32::from(level), 2.0 + 0.8 * f32::from(level))
}
/// Seconds of oxygen, then bag slots.
fn suit(level: u8) -> (f32, usize) {
    (45.0 + 20.0 * f32::from(level), 3 + 2 * usize::from(level))
}
fn cost(level: u8) -> u32 {
    40 << level
}
/// Credits for a piece of this radius: 3 for the smallest, 10 for the largest.
fn value(radius: f32) -> u32 {
    (radius * 20.0).round() as u32
}

/// Newtonian pull of the unit-mass hole at game speed, in r_g/s².
fn gravity(at: Vec3) -> Vec3 {
    -TIME_SCALE * TIME_SCALE * at / at.length().powi(3)
}

fn start_pose() -> Transform {
    Transform::from_translation(STATION + Vec3::new(0.0, 0.0, -3.0)).looking_at(Vec3::ZERO, Vec3::Y)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Cockpit,
    Eva,
}

#[derive(Resource)]
struct Game {
    mode: Mode,
    ship: Transform,
    ship_velocity: Vec3,
    suit: Transform,
    suit_velocity: Vec3,
    oxygen: f32,
    /// Credit values of the pieces aboard and in the suit's bag.
    hold: Vec<u32>,
    bag: Vec<u32>,
    credits: u32,
    levels: [u8; 4],
    message: String,
}

impl Default for Game {
    fn default() -> Self {
        Self {
            mode: Mode::Cockpit,
            ship: start_pose(),
            ship_velocity: Vec3::ZERO,
            suit: start_pose(),
            suit_velocity: Vec3::ZERO,
            oxygen: 0.0,
            hold: Vec::new(),
            bag: Vec::new(),
            credits: 0,
            levels: [0; 4],
            message: "Take the controls (click, or any stick) and run the tractor beam.".into(),
        }
    }
}

impl Game {
    fn pose(&self) -> Transform {
        match self.mode {
            Mode::Cockpit => self.ship,
            Mode::Eva => self.suit,
        }
    }
    fn docked(&self) -> bool {
        self.mode == Mode::Cockpit && self.ship.translation.distance(STATION) <= DOCK_RANGE
    }
    /// Free slots for whatever is being picked up now.
    fn room(&self) -> usize {
        let hold = hold_capacity(self.levels[HOLD]).saturating_sub(self.hold.len());
        match self.mode {
            Mode::Cockpit => hold,
            // The bag empties into the hold on boarding, so it must fit there too.
            Mode::Eva => {
                let bag = suit(self.levels[SUIT]).1.saturating_sub(self.bag.len());
                bag.min(hold.saturating_sub(self.bag.len()))
            }
        }
    }
}

/// Marks and returns the radii of up to `room` uncollected bodies whose surface lies
/// within `reach` of `at`, ahead of `forward` and no larger than `max_radius`. Also
/// says whether a larger body was in reach.
fn pick_up(
    bodies: &[GpuSwarmBody],
    collected: &mut [bool],
    (at, forward): (Vec3, Vec3),
    (reach, max_radius): (f32, f32),
    room: usize,
) -> (Vec<f32>, bool) {
    let (mut taken, mut too_big) = (Vec::new(), false);
    for (body, done) in bodies.iter().zip(collected.iter_mut()) {
        let radius = body.axis_b[3];
        let [x, y, z] = body.center(0.0);
        let offset = Vec3::new(x as f32, y as f32, z as f32) - at;
        let distance = offset.length();
        if *done || distance - radius > reach || offset.dot(forward) < 0.5 * distance {
            continue;
        }
        if radius > max_radius {
            too_big = true;
        } else if taken.len() < room {
            *done = true;
            taken.push(radius);
        }
    }
    (taken, too_big)
}

pub struct GamePlugin;

impl Plugin for GamePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Game>()
            .add_systems(OnEnter(Screen::Salvage), setup.after(fresh_scene))
            .add_systems(
                Update,
                (grab_cursor, fly, act, collect, show)
                    .chain()
                    .run_if(showing(Screen::Salvage)),
            );
    }
}

#[derive(Component)]
struct CockpitFrame;
#[derive(Component)]
struct ShipModel;
#[derive(Component)]
struct Hud;

#[cfg_attr(test, mutants::skip)] // entity spawning only
fn setup(
    mut commands: Commands,
    swarm: Res<Swarm>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    lone_black_hole(&mut commands);
    commands.insert_resource(Swarm {
        count: BODIES,
        collected: vec![false; BODIES as usize],
        rtx: swarm.rtx,
        ..default()
    });
    commands.insert_resource(Game::default());
    let here = DespawnOnExit(Screen::Salvage);
    // Meshes draw over the ray-traced image unlensed: fine this far from the hole.
    let unlit = |color: Color| StandardMaterial {
        base_color: color,
        unlit: true,
        ..default()
    };
    commands.spawn((
        here.clone(),
        Mesh3d(meshes.add(Torus::new(1.2, 1.6))),
        MeshMaterial3d(materials.add(unlit(Color::srgb(0.35, 0.6, 0.9)))),
        Transform::from_translation(STATION).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        here.clone(),
        Mesh3d(meshes.add(Sphere::new(0.5))),
        MeshMaterial3d(materials.add(unlit(Color::srgb(0.9, 0.85, 0.5)))),
        Transform::from_translation(STATION),
    ));
    commands.spawn((
        here.clone(),
        Mesh3d(meshes.add(Cuboid::new(0.5, 0.2, 0.9))),
        MeshMaterial3d(materials.add(unlit(Color::srgb(0.7, 0.7, 0.75)))),
        start_pose(),
        Visibility::Hidden,
        ShipModel,
    ));

    let panel = Color::srgba(0.05, 0.06, 0.08, 0.94);
    let bar = |node: Node| (node, BackgroundColor(panel));
    commands
        .spawn((
            here.clone(),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                ..default()
            },
            CockpitFrame,
        ))
        .with_children(|frame| {
            let edge = |left, right, top, bottom, width, height| Node {
                position_type: PositionType::Absolute,
                left,
                right,
                top,
                bottom,
                width: Val::Percent(width),
                height: Val::Percent(height),
                ..default()
            };
            let (zero, auto) = (Val::Px(0.0), Val::Auto);
            frame.spawn(bar(edge(zero, auto, zero, auto, 100.0, 4.0)));
            frame.spawn(bar(edge(zero, auto, zero, auto, 3.0, 100.0)));
            frame.spawn(bar(edge(auto, zero, zero, auto, 3.0, 100.0)));
            frame.spawn(bar(edge(zero, auto, auto, zero, 100.0, 20.0)));
        });
    commands.spawn((
        here.clone(),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Percent(50.0),
            top: Val::Percent(50.0),
            ..default()
        },
        Text::new("+"),
        TextColor(Color::srgba(0.6, 1.0, 0.8, 0.7)),
    ));
    commands.spawn((
        here.clone(),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Percent(5.0),
            bottom: Val::Percent(3.0),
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

fn fly(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Res<AccumulatedMouseMotion>,
    cursor: Query<&CursorOptions, With<PrimaryWindow>>,
    gamepads: Query<&Gamepad>,
    mut game: ResMut<Game>,
    mut cam: ResMut<OrbitalCamera>,
) {
    let dt = time.delta_secs();
    // Docked, the D-pad shops instead of rolling.
    let input = flight(
        &keys,
        &motion,
        mouse_captured(&cursor),
        active_gamepad(&gamepads),
        dt,
        !game.docked(),
    );
    let game = &mut *game;
    let (pose, velocity, (thrust, top)) = match game.mode {
        Mode::Cockpit => (
            &mut game.ship,
            &mut game.ship_velocity,
            engine(game.levels[ENGINE]),
        ),
        Mode::Eva => (&mut game.suit, &mut game.suit_velocity, SUIT_THRUST),
    };
    pose.rotate_local_y(input.turn.y);
    pose.rotate_local_x(input.turn.x);
    pose.rotate_local_z(input.turn.z);
    *velocity += (pose.rotation * input.push * thrust + gravity(pose.translation)) * dt;
    if input.brake {
        *velocity *= (1.0 - BRAKE_RATE * dt).max(0.0);
    }
    *velocity = velocity.clamp_length_max(top);
    pose.translation += *velocity * dt;
    cam.pose = Some(*pose);
    cam.fov_degrees = 75.0;
    cam.is_moving = true;
}

fn act(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    gamepads: Query<&Gamepad>,
    mut game: ResMut<Game>,
    mut swarm: ResMut<Swarm>,
) {
    let dt = time.delta_secs();
    let pad = active_gamepad(&gamepads);
    swarm.time += f64::from(dt * TIME_SCALE);
    let game = &mut *game;
    let board = keys.just_pressed(KeyCode::KeyF) || tapped(pad, GamepadButton::West);
    match game.mode {
        Mode::Cockpit if board => {
            game.mode = Mode::Eva;
            game.ship_velocity = Vec3::ZERO;
            game.suit = game.ship;
            game.suit.translation += *game.ship.right() * 0.8;
            game.suit_velocity = Vec3::ZERO;
            game.oxygen = suit(game.levels[SUIT]).0;
            game.message =
                "Airlock open. Grab what's ahead; use the airlock again by the ship to board."
                    .into();
        }
        Mode::Cockpit => {}
        Mode::Eva => {
            game.oxygen -= dt;
            let near = game.suit.translation.distance(game.ship.translation) <= BOARD_RANGE;
            if game.oxygen <= 0.0 {
                game.bag.clear();
                game.mode = Mode::Cockpit;
                game.message = "Out of oxygen. The tether reeled you in; the bag is gone.".into();
            } else if board && near {
                let carried = game.bag.len();
                game.hold.append(&mut game.bag);
                game.mode = Mode::Cockpit;
                game.message = format!("Aboard. {carried} pieces into the hold.");
            } else if board {
                game.message = "Too far from the ship to board.".into();
            }
        }
    }
    if game.pose().translation.length() < LOST_RADIUS {
        *game = Game {
            credits: game.credits,
            levels: game.levels,
            message: "Too deep: the hole kept the cargo. Towed back to the station.".into(),
            ..default()
        };
    }
    if !game.docked() {
        return;
    }
    let sell = keys.just_pressed(KeyCode::KeyT) || tapped(pad, GamepadButton::South);
    if sell && !game.hold.is_empty() {
        let earned: u32 = game.hold.drain(..).sum();
        game.credits += earned;
        game.message = format!("Sold for {earned} credits.");
    }
    for (index, (name, key, button, _)) in UPGRADES.into_iter().enumerate() {
        let level = game.levels[index];
        if !keys.just_pressed(key) && !tapped(pad, button) {
            continue;
        }
        game.message = if level >= MAX_LEVEL {
            format!("{name} is fully upgraded.")
        } else if game.credits < cost(level) {
            format!("{name} {} needs {} credits.", level + 1, cost(level))
        } else {
            game.credits -= cost(level);
            game.levels[index] += 1;
            format!("{name} upgraded to level {}.", level + 1)
        };
    }
}

fn collect(
    mouse: Res<ButtonInput<MouseButton>>,
    gamepads: Query<&Gamepad>,
    disk: Res<DiskConfig>,
    mut game: ResMut<Game>,
    mut swarm: ResMut<Swarm>,
) {
    let trigger = held(active_gamepad(&gamepads), GamepadButton::RightTrigger2) > 0.0;
    if !mouse.pressed(MouseButton::Left) && !trigger {
        return;
    }
    let pose = game.pose();
    let reach = match game.mode {
        Mode::Cockpit => beam(game.levels[BEAM]),
        Mode::Eva => (HAND_REACH, f32::INFINITY),
    };
    let bodies = swarm_bodies(swarm.count, disk.spin, swarm.time);
    let (taken, too_big) = pick_up(
        &bodies,
        &mut swarm.collected,
        (pose.translation, *pose.forward()),
        reach,
        game.room(),
    );
    let values = taken.into_iter().map(value);
    match game.mode {
        Mode::Cockpit => game.hold.extend(values),
        Mode::Eva => game.bag.extend(values),
    }
    if game.room() == 0 {
        game.message = match game.mode {
            Mode::Cockpit => "Hold full: sell at the station.".into(),
            Mode::Eva => "Bag full: back to the ship.".into(),
        };
    } else if too_big {
        game.message = "Too massive for the beam: go outside and grab it.".into();
    }
}

#[allow(clippy::type_complexity)] // Bevy query filters
fn show(
    game: Res<Game>,
    cam: Res<OrbitalCamera>,
    mut frame: Query<&mut Visibility, (With<CockpitFrame>, Without<ShipModel>)>,
    mut ship: Query<
        (&mut Transform, &mut Visibility),
        (With<ShipModel>, Without<PerspectiveCamera>),
    >,
    mut view: Query<(&mut Transform, &mut Projection), With<PerspectiveCamera>>,
    mut hud: Query<&mut Text, With<Hud>>,
    gamepads: Query<&Gamepad>,
) {
    let eva = game.mode == Mode::Eva;
    let pad = active_gamepad(&gamepads).is_some();
    for mut visibility in &mut frame {
        *visibility = if eva {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
    }
    for (mut transform, mut visibility) in &mut ship {
        *transform = game.ship;
        *visibility = if eva {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
    // Mesh camera matches the ray tracer: same pose, same vertical field of view.
    for (mut transform, mut projection) in &mut view {
        *transform = game.pose();
        if let Projection::Perspective(perspective) = &mut *projection {
            perspective.fov = (cam.fov_degrees as f32).to_radians();
        }
    }
    let Ok(mut text) = hud.single_mut() else {
        return;
    };
    let pose = game.pose();
    let radius = pose.translation.length();
    let station = pose.translation.distance(STATION);
    let status = match game.mode {
        Mode::Cockpit => format!(
            "CREDITS {}   HOLD {}/{} ({} cr)   SPEED {:.2} c   r {radius:.1} r_g   STATION {station:.1} r_g",
            game.credits,
            game.hold.len(),
            hold_capacity(game.levels[HOLD]),
            game.hold.iter().sum::<u32>(),
            game.ship_velocity.length() / TIME_SCALE,
        ),
        Mode::Eva => format!(
            "OXYGEN {:.0} s   BAG {}/{}   SHIP {:.1} r_g   r {radius:.1} r_g",
            game.oxygen,
            game.bag.len(),
            suit(game.levels[SUIT]).1,
            pose.translation.distance(game.ship.translation),
        ),
    };
    let dock = if game.docked() {
        let shop: Vec<String> = UPGRADES
            .iter()
            .zip(game.levels)
            .enumerate()
            .map(|(i, ((name, _, _, direction), level))| {
                let button = if pad {
                    direction.to_string()
                } else {
                    (i + 1).to_string()
                };
                match level {
                    MAX_LEVEL => format!("{button} {name} max"),
                    _ => format!("{button} {name} {}cr", cost(level)),
                }
            })
            .collect();
        let sell = if pad { "A" } else { "T" };
        format!("\nDOCKED   {sell} sell   {}", shop.join("   "))
    } else {
        String::new()
    };
    let controls = if pad {
        "L stick thrust  R stick look  RB/LB up/down  D-pad roll  RT beam  LT brake  X airlock"
    } else {
        "Left mouse beam  WASD thrust  Space/Ctrl up/down  Q/E roll  X brake  F airlock  Esc free mouse"
    };
    **text = format!("{status}{dock}\n{}\n{controls}", game.message);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::KERR_SPIN;
    use proptest::prelude::*;
    use rstest::rstest;

    /// A body at rest at `at` with the given radius.
    fn body(at: Vec3, radius: f32) -> GpuSwarmBody {
        let r = at.length();
        let a = at / r;
        let b = a.any_orthonormal_vector();
        GpuSwarmBody {
            axis_a: a.extend(r).into(),
            axis_b: b.extend(radius).into(),
            orbit: [0.0, 0.0, 1.0, 0.0],
        }
    }

    const SHIP: Vec3 = Vec3::new(0.0, 0.0, 30.0);

    #[rstest]
    #[case::ahead_in_reach(Vec3::new(0.0, 0.0, -1.5), 0.2, true)]
    #[case::ahead_out_of_reach(Vec3::new(0.0, 0.0, -3.0), 0.2, false)]
    #[case::behind(Vec3::new(0.0, 0.0, 1.0), 0.2, false)]
    #[case::too_big(Vec3::new(0.0, 0.0, -1.0), 0.45, false)]
    #[case::surface_in_reach(Vec3::new(0.0, 0.0, -1.7), 0.3, true)]
    fn the_beam_lifts_small_pieces_ahead_within_reach(
        #[case] offset: Vec3,
        #[case] radius: f32,
        #[case] taken: bool,
    ) {
        let bodies = [body(SHIP + offset, radius)];
        let mut collected = [false];
        let (got, too_big) = pick_up(&bodies, &mut collected, (SHIP, Vec3::NEG_Z), beam(0), 10);
        assert_eq!(collected[0], taken);
        assert_eq!(got.len(), usize::from(taken));
        assert_eq!(too_big, radius > beam(0).1 && offset.z < 0.0);
    }

    proptest! {
        #[test]
        fn pick_up_respects_room_and_never_takes_twice(
            offsets in prop::collection::vec((-2.0f32..2.0, -2.0f32..2.0, -2.0f32..2.0), 1..40),
            room in 0usize..10,
        ) {
            let bodies: Vec<_> = offsets.iter().map(|&(x, y, z)| body(SHIP + Vec3::new(x, y, z), 0.2)).collect();
            let mut collected = vec![false; bodies.len()];
            let at = (SHIP, Vec3::NEG_Z);
            let (first, _) = pick_up(&bodies, &mut collected, at, (1.5, 0.5), room);
            prop_assert!(first.len() <= room);
            prop_assert_eq!(collected.iter().filter(|c| **c).count(), first.len());
            let (second, _) = pick_up(&bodies, &mut collected, at, (1.5, 0.5), usize::MAX);
            prop_assert_eq!(collected.iter().filter(|c| **c).count(), first.len() + second.len());
        }
    }

    #[test]
    fn every_top_speed_stays_below_light() {
        assert!(engine(MAX_LEVEL).1 < TIME_SCALE && SUIT_THRUST.1 < TIME_SCALE);
    }

    #[test]
    fn the_last_beam_level_lifts_the_largest_piece() {
        let largest = swarm_bodies(BODIES, KERR_SPIN, 0.0)
            .iter()
            .map(|b| b.axis_b[3])
            .fold(0.0, f32::max);
        assert!(beam(MAX_LEVEL).1 >= largest && beam(0).1 < largest);
    }

    #[rstest]
    #[case::cockpit(Mode::Cockpit, 0, 0, 20)]
    #[case::cockpit_full(Mode::Cockpit, 20, 0, 0)]
    #[case::eva_bag_limit(Mode::Eva, 0, 1, 2)]
    #[case::eva_hold_limit(Mode::Eva, 19, 0, 1)]
    #[case::eva_both_full(Mode::Eva, 18, 2, 0)]
    fn room_counts_the_bag_against_the_hold(
        #[case] mode: Mode,
        #[case] hold: usize,
        #[case] bag: usize,
        #[case] room: usize,
    ) {
        let game = Game {
            mode,
            hold: vec![1; hold],
            bag: vec![1; bag],
            ..default()
        };
        assert_eq!(game.room(), room);
    }

    #[test]
    fn the_left_stick_flies_forward_and_x_opens_the_airlock() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(100),
            ))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<OrbitalCamera>()
            .init_resource::<Swarm>()
            .init_resource::<Game>()
            .add_systems(Update, (fly, act).chain());
        let mut forward = Gamepad::default();
        forward.analog_mut().set(GamepadAxis::LeftStickY, 1.0);
        let pad = app.world_mut().spawn(forward).id();
        let ahead = *start_pose().forward();
        for _ in 0..3 {
            app.update();
        }
        let moved = app.world().resource::<Game>().ship.translation - start_pose().translation;
        assert!(moved.dot(ahead) > 0.9 * moved.length() && moved.length() > 0.0);
        assert_eq!(app.world().resource::<Game>().mode, Mode::Cockpit);

        let mut airlock = Gamepad::default();
        airlock.digital_mut().press(GamepadButton::West);
        app.world_mut().entity_mut(pad).insert(airlock);
        app.update();
        assert_eq!(app.world().resource::<Game>().mode, Mode::Eva);
    }

    #[test]
    fn falling_in_keeps_credits_and_upgrades_but_not_cargo() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Swarm>()
            .insert_resource(Game {
                ship: Transform::from_xyz(0.0, 0.0, 2.0),
                hold: vec![5, 5],
                credits: 70,
                levels: [1, 0, 2, 0],
                ..default()
            })
            .add_systems(Update, act);
        app.update();
        let game = app.world().resource::<Game>();
        assert!(game.hold.is_empty());
        assert_eq!((game.credits, game.levels), (70, [1, 0, 2, 0]));
        assert_eq!(game.ship.translation, start_pose().translation);
    }
}
