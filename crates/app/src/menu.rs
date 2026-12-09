//! Start menu over a slowly turning black hole, and the screens it switches between in
//! one window: the game, the flights and the simulator.

use bevy::{
    picking::hover::Hovered,
    prelude::*,
    ui::Pressed,
    ui_widgets::Button,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

use crate::{
    bridge::{BridgeView, SimulationView, start_in},
    camera::OrbitalCamera,
    controller::active_gamepad,
    screen::{Choice, ENTRIES, Scene, Screen, SimulatorUi, fresh_scene, lone_black_hole},
};

/// Ring sizes the network flight offers: up to one distinct survey sky per region.
const REGIONS: std::ops::RangeInclusive<usize> = 2..=5;
const QUIT: usize = ENTRIES.len();

/// The "Menu" button shown on every screen but the menu.
#[derive(Component)]
struct MenuButton;
#[derive(Component)]
struct BackToMenu;
#[derive(Component)]
struct RegionStep(isize);
#[derive(Component)]
struct RegionsLabel;

/// Opens on `entry` (the menu when None).
pub struct MenuPlugin {
    pub entry: Option<usize>,
}

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        let start = self
            .entry
            .map_or(Screen::Menu, |i| Screen::of(ENTRIES[i].2));
        app.insert_state(start)
            .insert_resource(Choice {
                entry: self.entry.unwrap_or(0),
                regions: 3,
            })
            .init_resource::<Selected>()
            .add_systems(Startup, spawn_menu_button)
            .add_systems(OnEnter(Screen::Menu), (fresh_scene, setup).chain())
            .add_systems(OnEnter(Screen::Salvage), fresh_scene)
            .add_systems(OnEnter(Screen::Fly), fresh_scene)
            .add_systems(
                OnEnter(Screen::Simulator),
                (fresh_scene, open_simulator).chain(),
            )
            .add_systems(OnExit(Screen::Salvage), release_cursor)
            .add_systems(OnExit(Screen::Fly), release_cursor)
            .add_systems(
                Update,
                (
                    (navigate, highlight, turn)
                        .chain()
                        .run_if(in_state(Screen::Menu)),
                    back_to_menu.run_if(not(in_state(Screen::Menu))),
                    show_screen_ui,
                ),
            );
    }
}

fn open_simulator(
    choice: Res<Choice>,
    mut view: ResMut<BridgeView>,
    mut cam: ResMut<OrbitalCamera>,
) {
    if let Scene::Simulator(mode) = ENTRIES[choice.entry].2 {
        start_in(&mut view, &mut cam, mode);
    }
}

fn release_cursor(mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>) {
    if let Ok(mut cursor) = cursor.single_mut() {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
}

/// Backspace, the Menu button, or (outside the simulator, whose pad uses it) Start.
fn back_to_menu(
    keys: Res<ButtonInput<KeyCode>>,
    gamepads: Query<&Gamepad>,
    pressed: Query<(), (With<BackToMenu>, Added<Pressed>)>,
    screen: Res<State<Screen>>,
    mut next: ResMut<NextState<Screen>>,
) {
    let start = *screen.get() != Screen::Simulator
        && crate::controller::tapped(active_gamepad(&gamepads), GamepadButton::Start);
    if keys.just_pressed(KeyCode::Backspace) || start || !pressed.is_empty() {
        next.set(Screen::Menu);
    }
}

fn show_screen_ui(
    screen: Res<State<Screen>>,
    mut roots: Query<(&mut Visibility, Has<SimulatorUi>, Has<MenuButton>)>,
) {
    if !screen.is_changed() {
        return;
    }
    for (mut visibility, simulator, menu_button) in &mut roots {
        let shown = match (simulator, menu_button) {
            (true, _) => *screen.get() == Screen::Simulator,
            (_, true) => *screen.get() != Screen::Menu,
            _ => continue,
        };
        *visibility = if shown {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
}

#[cfg_attr(test, mutants::skip)] // entity spawning only
fn spawn_menu_button(mut commands: Commands) {
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            width: Val::Percent(100.0),
            top: Val::Px(6.0),
            justify_content: JustifyContent::Center,
            ..default()
        },
        Pickable::IGNORE,
        Visibility::Hidden,
        MenuButton,
        children![(
            Button,
            BackToMenu,
            Node {
                padding: UiRect::axes(Val::Px(12.0), Val::Px(4.0)),
                ..default()
            },
            BackgroundColor(CARD),
            children![(
                Text::new("Menu (Backspace)"),
                TextFont {
                    font_size: FontSize::Px(13.0),
                    ..default()
                },
                TextColor(DIM),
            )],
        )],
    ));
}

#[derive(Resource, Default)]
struct Selected(usize);

#[derive(Component)]
struct Entry(usize);

/// Dark charcoal cards and a gold selection edge: readable over any sky, even the
/// white checker tiles.
const CARD: Color = Color::srgba(0.063, 0.071, 0.094, 0.88);
const CARD_SELECTED: Color = Color::srgba(0.11, 0.13, 0.17, 0.95);
const EDGE: Color = Color::srgba(1.0, 1.0, 1.0, 0.09);
const GOLD: Color = Color::srgb(0.97, 0.76, 0.38);
const SUBTITLE: Color = Color::srgba(1.0, 1.0, 1.0, 0.78);
const DIM: Color = Color::srgba(1.0, 1.0, 1.0, 0.62);
/// Wide enough for every title; two columns leave the right third to the hole.
const CARD_WIDTH: f32 = 340.0;
/// How far the menu camera looks left of the hole, so it sits right of centre.
const LOOK_ASIDE: f32 = 0.47;

/// The border every card has; the selected one gets a thick gold left edge.
fn card_border() -> UiRect {
    UiRect {
        left: Val::Px(3.0),
        ..UiRect::all(Val::Px(1.0))
    }
}

fn card_colors(selected: bool, quit: bool) -> (Color, BorderColor) {
    match (selected, quit) {
        (true, _) => (
            CARD_SELECTED,
            BorderColor {
                left: GOLD,
                ..BorderColor::all(GOLD.with_alpha(0.45))
            },
        ),
        (false, true) => (Color::NONE, BorderColor::all(Color::NONE)),
        (false, false) => (CARD, BorderColor::all(EDGE)),
    }
}

#[cfg_attr(test, mutants::skip)] // entity spawning only
fn setup(mut commands: Commands, choice: Res<Choice>) {
    lone_black_hole(&mut commands);
    let text = |text: &str, size: f32, color: Color| {
        (
            Text::new(text),
            TextFont {
                font_size: FontSize::Px(size),
                ..default()
            },
            TextColor(color),
            TextShadow {
                offset: Vec2::splat(1.5),
                color: Color::BLACK.with_alpha(0.8),
            },
        )
    };
    let shade = Color::srgba(0.0, 0.0, 0.02, 0.86);
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                padding: UiRect::left(Val::Percent(6.0)),
                row_gap: Val::Px(8.0),
                ..default()
            },
            // A scrim behind the menu that fades out before the hole.
            BackgroundGradient::from(LinearGradient::to_right(vec![
                ColorStop::percent(shade, 0.0),
                ColorStop::percent(shade.with_alpha(0.7), 45.0),
                ColorStop::percent(shade.with_alpha(0.0), 72.0),
            ])),
            DespawnOnExit(Screen::Menu),
        ))
        .with_children(|menu| {
            menu.spawn(text("BLACK HOLE", 52.0, Color::WHITE));
            let column = || Node {
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            };
            let entry = |index: usize, title: &str, about: &str| {
                let (background, border) = card_colors(false, false);
                (
                    (
                        Button,
                        Hovered::default(),
                        Entry(index),
                        Node {
                            width: Val::Px(CARD_WIDTH),
                            padding: UiRect::axes(Val::Px(14.0), Val::Px(7.0)),
                            border: card_border(),
                            flex_direction: FlexDirection::Column,
                            ..default()
                        },
                        BackgroundColor(background),
                        border,
                    ),
                    Children::spawn((
                        Spawn(text(title, 20.0, Color::WHITE)),
                        SpawnIter(
                            (!about.is_empty())
                                .then(|| text(about, 13.0, SUBTITLE))
                                .into_iter(),
                        ),
                    )),
                )
            };
            menu.spawn(Node {
                column_gap: Val::Px(24.0),
                ..default()
            })
            .with_children(|columns| {
                // Play and fly on the left, ending with Quit; the simulator on the right.
                columns.spawn(column()).with_children(|left| {
                    left.spawn(text("PLAY AND FLY", 14.0, DIM));
                    for (index, (title, about, scene)) in ENTRIES.iter().enumerate() {
                        if matches!(scene, Scene::Simulator(_)) {
                            continue;
                        }
                        if !network_flight(index) {
                            left.spawn(entry(index, title, about));
                            continue;
                        }
                        // The region stepper docks under its card, as one block.
                        let step = |by: isize, label: &str| {
                            (
                                Button,
                                RegionStep(by),
                                Node {
                                    padding: UiRect::axes(Val::Px(10.0), Val::Px(0.0)),
                                    border: UiRect::all(Val::Px(1.0)),
                                    ..default()
                                },
                                BackgroundColor(CARD_SELECTED),
                                BorderColor::all(EDGE),
                                children![text(label, 16.0, Color::WHITE)],
                            )
                        };
                        left.spawn(Node {
                            flex_direction: FlexDirection::Column,
                            ..default()
                        })
                        .with_children(|block| {
                            block.spawn(entry(index, title, about));
                            block
                                .spawn((
                                    Node {
                                        width: Val::Px(CARD_WIDTH),
                                        column_gap: Val::Px(10.0),
                                        align_items: AlignItems::Center,
                                        padding: UiRect::axes(Val::Px(14.0), Val::Px(5.0)),
                                        border: UiRect {
                                            top: Val::Px(0.0),
                                            ..card_border()
                                        },
                                        ..default()
                                    },
                                    BackgroundColor(CARD),
                                    BorderColor::all(EDGE),
                                ))
                                .with_children(|row| {
                                    row.spawn(step(-1, "-"));
                                    row.spawn((
                                        text(&regions_label(choice.regions), 14.0, SUBTITLE),
                                        RegionsLabel,
                                    ));
                                    row.spawn(step(1, "+"));
                                });
                        });
                    }
                    // Quit: smaller, and without a card until it is selected.
                    let (background, border) = card_colors(false, true);
                    left.spawn((
                        Button,
                        Hovered::default(),
                        Entry(QUIT),
                        Node {
                            align_self: AlignSelf::FlexStart,
                            margin: UiRect::top(Val::Px(6.0)),
                            padding: UiRect::axes(Val::Px(14.0), Val::Px(4.0)),
                            border: card_border(),
                            ..default()
                        },
                        BackgroundColor(background),
                        border,
                        children![text("Quit", 16.0, DIM)],
                    ));
                });
                columns.spawn(column()).with_children(|right| {
                    right.spawn(text("SIMULATOR: EDITING CONTROLS", 14.0, DIM));
                    for (index, (title, about, scene)) in ENTRIES.iter().enumerate() {
                        if matches!(scene, Scene::Simulator(_)) {
                            right.spawn(entry(index, title, about));
                        }
                    }
                });
            });
            menu.spawn((
                Node {
                    max_width: Val::Px(2.0 * CARD_WIDTH + 24.0),
                    ..default()
                },
                children![text(
                    "Mouse, arrows + Enter, or D-pad + A; left/right sets the network's regions. Backspace, Start or the Menu button returns here.",
                    13.0,
                    DIM,
                )],
            ));
        });
}

fn network_flight(index: usize) -> bool {
    matches!(
        ENTRIES.get(index),
        Some((_, _, Scene::Fly(SimulationView::MouthNetwork, _)))
    )
}

fn regions_label(regions: usize) -> String {
    format!("{regions} regions, each its own sky")
}

#[allow(clippy::too_many_arguments)] // Bevy system parameters
fn navigate(
    keys: Res<ButtonInput<KeyCode>>,
    gamepads: Query<&Gamepad>,
    hovered: Query<(&Entry, &Hovered), Changed<Hovered>>,
    pressed: Query<&Entry, Added<Pressed>>,
    steps: Query<&RegionStep, Added<Pressed>>,
    mut labels: Query<&mut Text, With<RegionsLabel>>,
    mut selected: ResMut<Selected>,
    mut choice: ResMut<Choice>,
    mut next: ResMut<NextState<Screen>>,
    mut exit: MessageWriter<AppExit>,
) {
    let count = ENTRIES.len() + 1;
    for (entry, hovered) in &hovered {
        if hovered.0 {
            selected.0 = entry.0;
        }
    }
    let pad = active_gamepad(&gamepads);
    let tapped = |button| pad.is_some_and(|pad| pad.just_pressed(button));
    if keys.just_pressed(KeyCode::ArrowDown) || tapped(GamepadButton::DPadDown) {
        selected.0 = (selected.0 + 1) % count;
    }
    if keys.just_pressed(KeyCode::ArrowUp) || tapped(GamepadButton::DPadUp) {
        selected.0 = (selected.0 + count - 1) % count;
    }
    let mut step: isize = steps.iter().map(|step| step.0).sum();
    if network_flight(selected.0) {
        step +=
            isize::from(keys.just_pressed(KeyCode::ArrowRight) || tapped(GamepadButton::DPadRight))
                - isize::from(
                    keys.just_pressed(KeyCode::ArrowLeft) || tapped(GamepadButton::DPadLeft),
                );
    }
    if step != 0 {
        let regions = choice.regions.saturating_add_signed(step);
        choice.regions = regions.clamp(*REGIONS.start(), *REGIONS.end());
        for mut label in &mut labels {
            **label = regions_label(choice.regions);
        }
    }
    let confirmed = keys.just_pressed(KeyCode::Enter) || tapped(GamepadButton::South);
    let chosen = pressed
        .iter()
        .next()
        .map(|entry| entry.0)
        .or(confirmed.then_some(selected.0));
    match chosen {
        Some(QUIT) => {
            exit.write(AppExit::Success);
        }
        Some(index) => {
            choice.entry = index;
            next.set(Screen::of(ENTRIES[index].2));
        }
        None => {}
    }
}

fn highlight(
    selected: Res<Selected>,
    mut entries: Query<(&Entry, &mut BackgroundColor, &mut BorderColor)>,
) {
    for (entry, mut background, mut border) in &mut entries {
        let (wanted, edge) = card_colors(entry.0 == selected.0, entry.0 == QUIT);
        if background.0 != wanted {
            background.0 = wanted;
        }
        if *border != edge {
            *border = edge;
        }
    }
}

/// The background hole turns slowly, seen a little to the right of the view's centre
/// so the menu columns leave it clear. Still frames would blur nothing, so restart
/// history.
fn turn(time: Res<Time>, mut cam: ResMut<OrbitalCamera>) {
    cam.azimuth += 0.04 * time.delta_secs_f64();
    cam.radius = 30.0;
    cam.pose = None;
    let orbit = Transform::from_translation(cam.position()).looking_at(Vec3::ZERO, Vec3::Y);
    cam.pose = Some(orbit.with_rotation(orbit.rotation * Quat::from_rotation_y(LOOK_ASIDE)));
    cam.is_moving = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn menu_app() -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::state::app::StatesPlugin))
            .init_state::<Screen>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Selected>()
            .insert_resource(Choice {
                entry: 0,
                regions: 3,
            })
            .add_systems(Update, navigate);
        app
    }

    fn press(app: &mut App, key: KeyCode) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.update();
    }

    fn screen(app: &App) -> Screen {
        *app.world().resource::<State<Screen>>().get()
    }

    #[rstest]
    #[case::game(0, Screen::Salvage)]
    #[case::network_flight(4, Screen::Fly)]
    #[case::simulator(5, Screen::Simulator)]
    fn enter_opens_the_selected_entrys_screen(#[case] index: usize, #[case] wanted: Screen) {
        let mut app = menu_app();
        app.world_mut().resource_mut::<Selected>().0 = index;
        press(&mut app, KeyCode::Enter);
        assert_eq!(screen(&app), wanted);
        assert_eq!(app.world().resource::<Choice>().entry, index);
    }

    #[test]
    fn quit_exits_and_arrows_wrap_around_the_list() {
        let mut app = menu_app();
        press(&mut app, KeyCode::ArrowUp);
        assert_eq!(app.world().resource::<Selected>().0, QUIT);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        app.update();
        let messages = app.world().resource::<Messages<AppExit>>();
        let exits: Vec<_> = messages.iter_current_update_messages().cloned().collect();
        assert_eq!(exits, [AppExit::Success]);
    }

    #[test]
    fn clicking_an_entry_chooses_it() {
        let mut app = menu_app();
        app.world_mut().spawn((Entry(3), Pressed));
        app.update();
        app.update();
        assert_eq!(screen(&app), Screen::Fly);
    }

    #[test]
    fn left_and_right_set_the_regions_only_on_the_network_flight() {
        let mut app = menu_app();
        let regions = |app: &App| app.world().resource::<Choice>().regions;
        press(&mut app, KeyCode::ArrowRight);
        assert_eq!(regions(&app), 3, "another entry is selected");
        app.world_mut().resource_mut::<Selected>().0 = 4;
        for _ in 0..5 {
            press(&mut app, KeyCode::ArrowRight);
        }
        assert_eq!(regions(&app), *REGIONS.end());
        for _ in 0..5 {
            press(&mut app, KeyCode::ArrowLeft);
        }
        assert_eq!(regions(&app), *REGIONS.start());
        app.world_mut().spawn((RegionStep(1), Pressed));
        app.update();
        assert_eq!(regions(&app), REGIONS.start() + 1);
        assert_eq!(screen(&app), Screen::Menu);
    }

    #[test]
    fn every_simulator_view_has_one_entry_and_one_network_flight_exists() {
        let views: Vec<_> = ENTRIES
            .iter()
            .filter_map(|entry| match entry.2 {
                Scene::Simulator(view) => Some(view),
                _ => None,
            })
            .collect();
        for view in [
            SimulationView::BlackHoles,
            SimulationView::Ellis,
            SimulationView::MultiThroat,
            SimulationView::RotatingWormhole,
            SimulationView::MouthNetwork,
            SimulationView::EinsteinRosen,
        ] {
            assert_eq!(views.iter().filter(|&&v| v == view).count(), 1, "{view:?}");
        }
        assert_eq!(
            (0..ENTRIES.len())
                .filter(|&i| network_flight(i))
                .collect::<Vec<_>>(),
            [4]
        );
    }

    #[test]
    fn the_menu_button_shows_outside_the_menu_and_panels_only_in_the_simulator() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::state::app::StatesPlugin))
            .init_state::<Screen>()
            .add_systems(Update, show_screen_ui);
        let button = app.world_mut().spawn((Visibility::Hidden, MenuButton)).id();
        let panel = app
            .world_mut()
            .spawn((Visibility::Inherited, SimulatorUi))
            .id();
        let shown = |app: &App, entity| {
            app.world().get::<Visibility>(entity) == Some(&Visibility::Inherited)
        };
        app.update();
        assert!(!shown(&app, button) && !shown(&app, panel));
        for (screen, button_shown, panel_shown) in [
            (Screen::Fly, true, false),
            (Screen::Simulator, true, true),
            (Screen::Menu, false, false),
        ] {
            app.world_mut()
                .resource_mut::<NextState<Screen>>()
                .set(screen);
            app.update();
            assert_eq!(
                (shown(&app, button), shown(&app, panel)),
                (button_shown, panel_shown),
                "{screen:?}"
            );
        }
    }
}
