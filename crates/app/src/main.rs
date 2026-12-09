use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    prelude::*,
};

mod menu;

// The lower layers under their old crate paths, so `crate::bridge::…` still resolves.
use black_hole_play::{bridge_controls, fly, game, grid, ui};
use black_hole_render::compute;
use black_hole_scene::{bridge, camera, controller, screen, simulation, swarm};

fn main() -> AppExit {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `--entry N` opens the menu's entry N, `--game` the game, no flags (or `--menu`)
    // the menu, and any other flags the black-hole simulator.
    let entry = if let Some(i) = args.iter().position(|arg| arg == "--entry") {
        let entry = args.get(i + 1).and_then(|n| n.parse::<usize>().ok());
        Some(
            entry
                .filter(|&n| n < screen::ENTRIES.len())
                .expect("--entry takes a menu index"),
        )
    } else if args.iter().any(|arg| arg == "--game") {
        screen::ENTRIES
            .iter()
            .position(|e| e.2 == screen::Scene::Salvage)
    } else if args.first().is_none_or(|arg| arg == "--menu") {
        None
    } else {
        let black_holes = screen::Scene::Simulator(bridge::SimulationView::BlackHoles);
        screen::ENTRIES.iter().position(|e| e.2 == black_holes)
    };
    let profiling = std::env::args_os().any(|arg| arg == "--profile-renderer");
    // Turns off guarded single-Kerr early capture, which is on by default.
    let full_trace = std::env::args_os().any(|arg| arg == "--full-trace");
    // Capped steps far from the hole, kept for one release after far-field steps became
    // the default (checklist P1.8).
    let no_far_field = std::env::args_os().any(|arg| arg == "--no-far-field");
    // The step-doubling RK4 controller, kept for one release after Dormand–Prince became the default.
    let rk4 = std::env::args_os().any(|arg| arg == "--rk4-controller");
    // One midpoint transfer cell per geodesic step, kept for one release after decoupled
    // transfer became the default (checklist P1.9).
    let coupled_transfer = std::env::args_os().any(|arg| arg == "--coupled-transfer");
    // Numerical steps outside the disk's enclosing sphere, kept for one release after
    // analytic vacuum legs became the default (checklist P1.8).
    let no_analytic_legs = std::env::args_os().any(|arg| arg == "--no-analytic-legs");
    // Analytic legs inside that sphere too, up to the band around a thin disk: fewer
    // steps but no faster on the tested GPU (checklist P1.8).
    let band_legs = std::env::args_os().any(|arg| arg == "--band-legs");
    let mut window = Window {
        title: "Black Hole".into(),
        resolution: (1280u32, 720u32).into(),
        ..default()
    };
    if profiling {
        window.resolution = (800u32, 600u32).into();
        window.present_mode = bevy::window::PresentMode::AutoNoVsync;
        // `--profile-size 960x540` sets the timed image size (default 800x600).
        let args: Vec<_> = std::env::args().collect();
        if let Some(size) = args.iter().position(|a| a == "--profile-size").map(|i| {
            let size = args.get(i + 1).and_then(|s| s.split_once('x'));
            let parse = |s: &str| s.parse::<u32>().ok().filter(|&n| n > 0);
            size.and_then(|(w, h)| Some((parse(w)?, parse(h)?)))
                .expect("--profile-size takes WIDTHxHEIGHT, such as 960x540")
        }) {
            window.resolution = size.into();
        }
        window.resolution = window.resolution.with_scale_factor_override(1.0);
        window.resizable = false;
    }
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(window),
        ..default()
    }))
    .add_plugins(FrameTimeDiagnosticsPlugin::default())
    .add_plugins(camera::OrbitalCameraPlugin)
    .add_plugins(simulation::SimulationPlugin)
    .add_plugins(swarm::SwarmPlugin)
    .add_plugins(bridge_controls::BridgePlugin)
    .add_plugins(grid::GridPlugin)
    .add_plugins(compute::GeodesicComputePlugin)
    .add_plugins(ui::UiPlugin)
    .add_plugins((menu::MenuPlugin { entry }, game::GamePlugin, fly::FlyPlugin))
    .add_systems(Startup, setup_fps_ui)
    .add_systems(
        Update,
        update_fps_text.run_if(screen::showing(screen::Screen::Simulator)),
    );
    if profiling {
        compute::profile::install(&mut app);
    }
    if full_trace || no_far_field || rk4 || coupled_transfer || no_analytic_legs || band_legs {
        compute::enable_ray_experiments(
            &mut app,
            full_trace,
            no_far_field,
            rk4,
            coupled_transfer,
            no_analytic_legs,
            band_legs,
        );
    }
    app.run()
}

/// Marker for the on-screen FPS counter.
#[derive(Component)]
struct FpsText;

fn setup_fps_ui(mut commands: Commands) {
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            left: Val::Px(8.0),
            ..default()
        },
        Text::new("FPS: --"),
        TextFont {
            font_size: FontSize::Px(14.0),
            ..default()
        },
        TextColor(Color::WHITE),
        FpsText,
        screen::SimulatorUi,
    ));
}

/// Seconds between FPS counter refreshes, slow enough to read.
const FPS_REFRESH: f32 = 0.5;

fn update_fps_text(
    time: Res<Time>,
    mut since: Local<f32>,
    diagnostics: Res<DiagnosticsStore>,
    mut query: Query<&mut Text, With<FpsText>>,
) {
    *since += time.delta_secs();
    if *since < FPS_REFRESH {
        return;
    }
    *since = 0.0;
    let Ok(mut text) = query.single_mut() else {
        return;
    };
    if let Some(fps) = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
    {
        **text = format!("FPS: {fps:.0}");
    }
}
