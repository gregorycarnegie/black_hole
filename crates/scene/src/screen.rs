//! What the window shows: the screens, the menu's entries, and the fresh state every
//! screen starts from. The menu itself lives in the app crate.

use bevy::{prelude::*, window::PrimaryWindow};

use crate::{
    bridge::{BridgeView, SimulationView},
    camera::OrbitalCamera,
    simulation::{
        BinaryBlackHoles, DiskConfig, KERR_SPIN, SimObjects, default_binary_spins, scene_objects,
    },
    swarm::Swarm,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scene {
    Salvage,
    /// Free flight through a wormhole view, with a multi-throat preset if given.
    Fly(SimulationView, Option<usize>),
    /// The simulator with its editing controls, opened on this view.
    Simulator(SimulationView),
}

/// Title, one line about it (none for simulator entries), and what it opens.
pub const ENTRIES: [(&str, &str, Scene); 11] = [
    (
        "Salvage",
        "The game: collect debris around a black hole",
        Scene::Salvage,
    ),
    (
        "Ellis wormhole",
        "Fly through one throat into another sky",
        // The multi-throat view's C = 0 preset is the Ellis throat, and it traverses.
        Scene::Fly(SimulationView::MultiThroat, Some(3)),
    ),
    (
        "Double throat",
        "Fly through two throats past trapped light",
        Scene::Fly(SimulationView::MultiThroat, Some(0)),
    ),
    (
        "Rotating wormhole",
        "Fly through a spinning throat that drags light",
        Scene::Fly(SimulationView::RotatingWormhole, None),
    ),
    (
        "Wormhole network",
        "Fly between flat regions joined by mouths",
        Scene::Fly(SimulationView::MouthNetwork, None),
    ),
    (
        "Black holes",
        "",
        Scene::Simulator(SimulationView::BlackHoles),
    ),
    (
        "Ellis wormhole",
        "",
        Scene::Simulator(SimulationView::Ellis),
    ),
    (
        "Multi-throat wormhole",
        "",
        Scene::Simulator(SimulationView::MultiThroat),
    ),
    (
        "Rotating wormhole",
        "",
        Scene::Simulator(SimulationView::RotatingWormhole),
    ),
    (
        "Wormhole network",
        "",
        Scene::Simulator(SimulationView::MouthNetwork),
    ),
    (
        "Einstein-Rosen bridge",
        "",
        Scene::Simulator(SimulationView::EinsteinRosen),
    ),
];
/// What the window shows. Every screen lives in this one app, so switching keeps the
/// window, the GPU context and the loaded skies.
#[derive(States, Clone, Copy, Default, Debug, PartialEq, Eq, Hash)]
pub enum Screen {
    #[default]
    Menu,
    Salvage,
    Fly,
    Simulator,
}

impl Screen {
    pub fn of(scene: Scene) -> Self {
        match scene {
            Scene::Salvage => Self::Salvage,
            Scene::Fly(..) => Self::Fly,
            Scene::Simulator(_) => Self::Simulator,
        }
    }
}

/// The menu entry last chosen, and the network flight's ring size.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub entry: usize,
    pub regions: usize,
}

/// Run condition: `screen` is shown, or the app has no screens (unit tests).
pub fn showing(screen: Screen) -> impl Fn(Option<Res<State<Screen>>>) -> bool + Clone {
    move |state| state.is_none_or(|state| *state.get() == screen)
}

/// Root of a simulator panel: spawned once and hidden outside the simulator.
#[derive(Component)]
pub struct SimulatorUi;

/// Each screen starts from the state a fresh process had: default camera, view,
/// bodies and swarm. A screen's own `OnEnter` systems run after this one.
pub fn fresh_scene(
    mut commands: Commands,
    swarm: Option<Res<Swarm>>,
    screen: Res<State<Screen>>,
    choice: Res<Choice>,
    mut window: Query<&mut Window, With<PrimaryWindow>>,
) {
    commands.insert_resource(OrbitalCamera {
        is_moving: true,
        ..default()
    });
    commands.insert_resource(BridgeView::default());
    commands.insert_resource(BinaryBlackHoles::default());
    commands.insert_resource(DiskConfig::default());
    commands.insert_resource(SimObjects::default());
    commands.insert_resource(Swarm {
        rtx: swarm.is_some_and(|swarm| swarm.rtx),
        ..default()
    });
    if let Ok(mut window) = window.single_mut() {
        window.title = match screen.get() {
            Screen::Menu => "Black Hole",
            _ => ENTRIES[choice.entry].0,
        }
        .into();
    }
}

/// The single Kerr hole without a companion, as the menu and the game show it.
pub fn lone_black_hole(commands: &mut Commands) {
    commands.insert_resource(SimObjects(scene_objects(
        KERR_SPIN,
        false,
        false,
        0.0,
        default_binary_spins(),
    )));
    commands.insert_resource(BinaryBlackHoles {
        enabled: false,
        ..default()
    });
}
