use bevy::{
    input::mouse::AccumulatedMouseMotion,
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

pub const GAMEPAD_DEADZONE: f32 = 0.16;
const LOOK_SPEED: f32 = 0.002;
/// Right-stick turn rate at full tilt, in rad/s.
const PAD_LOOK_SPEED: f32 = 2.0;
const ROLL_SPEED: f32 = 1.2;

pub(crate) fn held(pad: Option<&Gamepad>, button: GamepadButton) -> f32 {
    f32::from(pad.is_some_and(|pad| pad.pressed(button)))
}
pub(crate) fn tapped(pad: Option<&Gamepad>, button: GamepadButton) -> bool {
    pad.is_some_and(|pad| pad.just_pressed(button))
}
fn keys_axis(keys: &ButtonInput<KeyCode>, negative: KeyCode, positive: KeyCode) -> f32 {
    f32::from(keys.pressed(positive)) - f32::from(keys.pressed(negative))
}

/// One frame of six-axis flight input, in the camera's local axes (x right, y up,
/// z back, as Bevy's `Transform`).
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Flight {
    /// Thrust, each component in [-1, 1].
    pub push: Vec3,
    /// This frame's turn about x (pitch), y (yaw) and z (roll), in radians.
    pub turn: Vec3,
    pub brake: bool,
}

/// Keyboard and mouse (when the cursor is captured) plus the pad: left stick thrust,
/// right stick look, bumpers up/down, D-pad roll unless `pad_rolls` is off, LT brake.
pub(crate) fn flight(
    keys: &ButtonInput<KeyCode>,
    mouse: &AccumulatedMouseMotion,
    mouse_look: bool,
    pad: Option<&Gamepad>,
    dt: f32,
    pad_rolls: bool,
) -> Flight {
    let (left, right) = pad.map_or((Vec2::ZERO, Vec2::ZERO), |pad| {
        (stick(pad.left_stick()), stick(pad.right_stick()))
    });
    let mouse = if mouse_look { mouse.delta } else { Vec2::ZERO };
    let pad_roll = if pad_rolls {
        held(pad, GamepadButton::DPadLeft) - held(pad, GamepadButton::DPadRight)
    } else {
        0.0
    };
    let roll = keys_axis(keys, KeyCode::KeyE, KeyCode::KeyQ) + pad_roll;
    Flight {
        push: Vec3::new(
            keys_axis(keys, KeyCode::KeyA, KeyCode::KeyD) + left.x,
            keys_axis(keys, KeyCode::ControlLeft, KeyCode::Space)
                + held(pad, GamepadButton::RightTrigger)
                - held(pad, GamepadButton::LeftTrigger),
            keys_axis(keys, KeyCode::KeyW, KeyCode::KeyS) - left.y,
        )
        .clamp(Vec3::NEG_ONE, Vec3::ONE),
        turn: Vec3::new(
            -mouse.y * LOOK_SPEED + right.y * PAD_LOOK_SPEED * dt,
            -mouse.x * LOOK_SPEED - right.x * PAD_LOOK_SPEED * dt,
            roll.clamp(-1.0, 1.0) * ROLL_SPEED * dt,
        ),
        brake: keys.pressed(KeyCode::KeyX) || held(pad, GamepadButton::LeftTrigger2) > 0.0,
    }
}

/// A click captures the mouse for looking; Escape frees it.
pub(crate) fn grab_cursor(
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
) {
    let Ok(mut cursor) = cursor.single_mut() else {
        return;
    };
    if mouse.just_pressed(MouseButton::Left) {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
    if keys.just_pressed(KeyCode::Escape) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
}

pub(crate) fn mouse_captured(cursor: &Query<&CursorOptions, With<PrimaryWindow>>) -> bool {
    cursor
        .single()
        .is_ok_and(|cursor| cursor.grab_mode != CursorGrabMode::None)
}

pub fn active_gamepad<'w, 's>(gamepads: &'w Query<'w, 's, &Gamepad>) -> Option<&'w Gamepad> {
    gamepads.iter().next()
}

pub fn axis(value: f32) -> f32 {
    if value.abs() < GAMEPAD_DEADZONE {
        0.0
    } else {
        value
    }
}

pub fn stick(value: Vec2) -> Vec2 {
    if value.length() < GAMEPAD_DEADZONE {
        Vec2::ZERO
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use rstest::rstest;

    #[rstest]
    #[case::inside(0.15, 0.0)]
    #[case::inside_negative(-0.15, 0.0)]
    #[case::edge_counts_as_input(GAMEPAD_DEADZONE, GAMEPAD_DEADZONE)]
    #[case::outside(-0.7, -0.7)]
    fn axis_zeroes_values_inside_the_deadzone(#[case] input: f32, #[case] expected: f32) {
        assert_eq!(axis(input), expected);
    }

    #[rstest]
    #[case::inside(Vec2::new(0.1, -0.1), Vec2::ZERO)]
    // Each component is inside the deadzone but the length (≈0.17) is not.
    #[case::radial_not_per_axis(Vec2::new(0.12, -0.12), Vec2::new(0.12, -0.12))]
    #[case::edge_counts_as_input(
        Vec2::new(0.0, GAMEPAD_DEADZONE),
        Vec2::new(0.0, GAMEPAD_DEADZONE)
    )]
    #[case::outside(Vec2::new(0.0, -0.9), Vec2::new(0.0, -0.9))]
    fn stick_deadzone_is_radial(#[case] input: Vec2, #[case] expected: Vec2) {
        assert_eq!(stick(input), expected);
    }

    proptest! {
        #[test]
        fn axis_passes_through_or_zeroes(value in -1.0_f32..=1.0) {
            let expected = if value.abs() < GAMEPAD_DEADZONE { 0.0 } else { value };
            prop_assert_eq!(axis(value), expected);
        }

        #[test]
        fn stick_passes_through_or_zeroes(x in -1.0_f32..=1.0, y in -1.0_f32..=1.0) {
            let input = Vec2::new(x, y);
            let expected = if input.length() < GAMEPAD_DEADZONE { Vec2::ZERO } else { input };
            prop_assert_eq!(stick(input), expected);
        }
    }
}
