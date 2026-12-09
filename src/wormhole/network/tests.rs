use proptest::prelude::*;
use rstest::rstest;

use super::reference::{self, Vec3, add, apply, cross3, dot, mul, norm, sub};
use super::shared::{
    ESCAPED, INVALID, MAX_CROSSINGS, MAX_MOUTHS, Mouth, Network, UNRESOLVED_CROSSINGS,
    UNRESOLVED_EVENT,
};
use super::*;

fn scene(name: &str) -> Validated {
    scenes()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap()
        .validate()
        .unwrap()
}

fn f32s(v: Vec3) -> [f32; 3] {
    v.map(|x| x as f32)
}

fn wide(v: [f32; 3]) -> Vec3 {
    v.map(f64::from)
}

fn gpu_trace(net: &Validated, region: usize, x: Vec3, d: Vec3) -> shared::Trace {
    net.gpu.trace(
        region as u32,
        f32s(x),
        f32s(d),
        0.0,
        MAX_CROSSINGS,
        f32::INFINITY,
        shared::Glow::OFF,
        f32::sqrt,
        f32::sin_cos,
    )
}

fn close(a: Vec3, b: Vec3, tolerance: f64) -> bool {
    norm(sub(a, b)) <= tolerance
}

/// Angle between two directions, atan2(|a×b|, a·b).
fn angle(a: Vec3, b: Vec3) -> f64 {
    norm(cross3(a, b)).atan2(dot(a, b))
}

#[test]
fn descriptors_have_the_documented_layout() {
    assert_eq!(std::mem::size_of::<Mouth>(), 112);
    assert_eq!(std::mem::align_of::<Mouth>(), 4);
    assert_eq!(std::mem::size_of::<shared::Marker>(), 32);
    assert_eq!(
        std::mem::size_of::<Network>(),
        16 + 112 * MAX_MOUTHS + 32 * shared::MAX_MARKERS
    );
    assert_eq!(std::mem::size_of::<Network>(), 2832);
    assert_eq!(std::mem::offset_of!(Mouth, map), 16);
    assert_eq!(std::mem::offset_of!(Mouth, ids), 64);
    assert_eq!(std::mem::offset_of!(Mouth, collar), 80);
    assert_eq!(std::mem::offset_of!(Mouth, axis), 96);
    assert_eq!(std::mem::offset_of!(Network, mouths), 16);
}

#[test]
fn every_scene_validates_with_reciprocal_oriented_maps() {
    for s in scenes() {
        let net = s.validate().unwrap();
        let count = net.gpu.mouth_count() as usize;
        assert_eq!(count, 2 * s.pairs.len());
        for i in 0..count {
            let (m, p) = (net.gpu.mouths[i], net.gpu.mouths[i ^ 1]);
            assert_eq!(m.ids[1] as usize, i ^ 1, "{}: partner", s.name);
            assert_eq!(m.ids[2] as usize, i % 2, "{}: end", s.name);
            assert_eq!(m.sphere[3], p.sphere[3], "{}: equal radii", s.name);
            assert_eq!(m.collar, p.collar, "{}: one collar", s.name);
            // End 0 is the collar's own frame; end 1 maps by the exact transpose of the
            // binary32 O.
            let o = net.maps[i - i % 2];
            for r in 0..3 {
                for c in 0..3 {
                    let expected = if i % 2 == 0 {
                        f32::from(u8::from(r == c))
                    } else {
                        o[c][r] as f32
                    };
                    assert_eq!(m.map[r][c], expected, "{}: map", s.name);
                }
            }
        }
    }
}

#[test]
fn single_pair_sends_the_central_ray_through_and_keeps_the_outer_rays() {
    let net = scene("Single pair");
    let start = [0.0, 0.0, 8.0];
    let r = reference::trace(&net, 0, start, [0.0, 0.0, -1.0], 32);
    assert_eq!(
        (r.status, r.region, r.crossings.clone()),
        (ESCAPED, 1, vec![0])
    );
    assert!(close(r.position, [0.0, 0.0, 2.0], 1e-12));
    assert!(
        close(r.direction, [0.0, 0.0, 1.0], 1e-12),
        "emerges towards +z"
    );
    assert!((r.distance - 6.0).abs() < 1e-12);
    let g = gpu_trace(&net, 0, start, [0.0, 0.0, -1.0]);
    assert_eq!((g.status, g.region, g.crossings), (ESCAPED, 1, 1));
    assert!(close(wide(g.direction), [0.0, 0.0, 1.0], 1e-6) && (g.distance - 6.0).abs() < 1e-5);
    // The opening has angular radius asin(2/8).
    let edge = (2.0_f64 / 8.0).asin();
    for (offset, region) in [(-1e-3, 1), (1e-3, 0)] {
        let a = edge + offset;
        let d = [a.sin(), 0.0, -a.cos()];
        assert_eq!(reference::trace(&net, 0, start, d, 32).region, region);
        assert_eq!(gpu_trace(&net, 0, start, d).region as usize, region);
    }
}

#[test]
fn an_oblique_crossing_maps_tangential_and_normal_parts() {
    let net = scene("Single pair");
    // Enter at n = (sin 30°, 0, cos 30°) with direction -z.
    let n = [0.5, 0.0, 3f64.sqrt() / 2.0];
    let hit = mul(n, 2.0);
    let (region, x, [d]) = reference::cross(&net, 0, hit, [[0.0, 0.0, -1.0]]);
    assert_eq!(region, 1);
    // n_B = O n = (-1/2, 0, √3/2); d - 2(d·n)n = (√3/2, 0, 1/2), then O flips x.
    assert!(close(x, [-1.0, 0.0, 3f64.sqrt()], 1e-12));
    assert!(close(d, [-(3f64.sqrt()) / 2.0, 0.0, 0.5], 1e-12));
    assert!(dot(d, mul(x, 0.5)) > 0.0, "leaves B outwards");
}

#[test]
fn three_ends_route_each_opening_to_its_own_region_and_back() {
    let net = scene("Three ends");
    let start = [0.0, 0.0, 14.0];
    for (target, region) in [([-5.0, 0.0, 0.0], 1), ([5.0, 0.0, 0.0], 2)] {
        let d = mul(sub(target, start), 1.0 / norm(sub(target, start)));
        let r = reference::trace(&net, 0, start, d, 32);
        assert_eq!(
            (r.status, r.region, r.crossings.len()),
            (ESCAPED, region, 1)
        );
        let g = gpu_trace(&net, 0, start, d);
        assert_eq!(
            (g.status, g.region as usize, g.crossings),
            (ESCAPED, region, 1)
        );
        // Reversal: back through the partner recovers the start.
        let far = add(r.position, mul(r.direction, 5.0));
        let back = reference::trace(&net, region, far, mul(r.direction, -1.0), 32);
        assert_eq!(back.region, 0);
        let along = dot(sub(start, back.position), back.direction);
        assert!(close(
            add(back.position, mul(back.direction, along)),
            start,
            1e-12
        ));
        assert!(close(back.direction, mul(d, -1.0), 1e-12));
    }
    // Between the openings the ray stays in region 0.
    let r = reference::trace(&net, 0, start, [0.0, 0.0, -1.0], 32);
    assert_eq!((r.region, r.crossings.len()), (0, 0));
}

#[test]
fn a_same_universe_handle_stays_in_its_region_but_turns_rays() {
    let net = scene("Same-universe handle");
    let r = reference::trace(&net, 0, [-6.0, 0.0, 8.0], [0.0, 0.0, -1.0], 32);
    assert_eq!(
        (r.status, r.region, r.crossings.clone()),
        (ESCAPED, 0, vec![0])
    );
    assert!(close(r.position, [6.0, 0.0, 2.0], 1e-12));
    assert!(close(r.direction, [0.0, 0.0, 1.0], 1e-12));
    let g = gpu_trace(&net, 0, [-6.0, 0.0, 8.0], [0.0, 0.0, -1.0]);
    assert_eq!((g.status, g.region, g.crossings), (ESCAPED, 0, 1));
}

#[test]
fn a_cycle_ends_on_the_crossing_budget_not_in_a_loop() {
    let net = scene("Cycle of three");
    let r = reference::trace(&net, 0, [0.0; 3], [1.0, 0.0, 0.0], 32);
    assert_eq!((r.status, r.crossings.len()), (UNRESOLVED_CROSSINGS, 32));
    assert_eq!(&r.crossings[..4], &[0, 2, 4, 0], "around the triangle");
    let g = gpu_trace(&net, 0, [0.0; 3], [1.0, 0.0, 0.0]);
    assert_eq!(
        (g.status, g.crossings),
        (UNRESOLVED_CROSSINGS, MAX_CROSSINGS)
    );
    // Each leg is 2 long, from one sphere to the next: time only decreases.
    assert!((r.distance - 3.0 - 31.0 * 6.0).abs() < 1e-9);
}

#[test]
fn the_nearest_mouth_wins_whatever_its_index() {
    let net = scene("Earliest event");
    let r = reference::trace(&net, 0, [0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 32);
    assert_eq!((r.region, r.crossings.clone()), (1, vec![2]));
    let g = gpu_trace(&net, 0, [0.0, 0.0, 10.0], [0.0, 0.0, -1.0]);
    assert_eq!((g.region, g.crossings), (1, 1));
    assert!((g.distance - 9.0).abs() < 1e-5);
}

#[test]
fn no_mouths_leaves_the_sky_unlensed() {
    let net = scene("No mouths");
    let d = mul([0.3, -0.2, -1.0], 1.0 / norm([0.3, -0.2, -1.0]));
    let g = gpu_trace(&net, 0, [0.0, 0.0, 8.0], d);
    assert_eq!((g.status, g.region, g.crossings), (ESCAPED, 0, 0));
    assert!(close(wide(g.direction), d, 1e-7));
}

#[rstest]
#[case::tangent(2.0, UNRESOLVED_EVENT)]
#[case::just_inside(2.0 - 1e-3, ESCAPED)]
#[case::just_outside(2.0 + 1e-3, ESCAPED)]
fn grazing_rays_are_flagged_not_guessed(#[case] impact: f64, #[case] status: u32) {
    let net = scene("Single pair");
    let x = [impact, 0.0, 30.0];
    let g = gpu_trace(&net, 0, x, [0.0, 0.0, -1.0]);
    assert_eq!(g.status, status);
    let r = reference::trace(&net, 0, x, [0.0, 0.0, -1.0], 32);
    assert_eq!(
        r.crossings.len(),
        usize::from(impact < 2.0),
        "an exact tangent misses"
    );
    if g.status == ESCAPED {
        assert_eq!(g.crossings as usize, r.crossings.len());
    }
}

#[test]
fn a_ray_on_a_sphere_crosses_only_if_it_points_inwards() {
    let net = scene("Single pair");
    let on = [0.0, 0.0, 2.0];
    let out = gpu_trace(&net, 0, on, [0.0, 0.0, 1.0]);
    assert_eq!((out.region, out.crossings), (0, 0));
    let inward = gpu_trace(&net, 0, on, [0.0, 0.0, -1.0]);
    assert_eq!((inward.region, inward.crossings), (1, 1));
    assert!(inward.distance.abs() < 1e-6);
    // A start inside the ball is invalid.
    assert_eq!(
        gpu_trace(&net, 0, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]).status,
        INVALID
    );
}

#[test]
fn malformed_rays_are_invalid() {
    let net = scene("Three ends");
    let nan = f64::NAN;
    for (region, x, d) in [
        (3, [0.0, 0.0, 14.0], [0.0, 0.0, -1.0]),
        (0, [nan, 0.0, 14.0], [0.0, 0.0, -1.0]),
        (0, [0.0, 0.0, 14.0], [0.0, 0.0, 0.0]),
        (0, [0.0, 0.0, 14.0], [nan, 0.0, 0.0]),
    ] {
        assert_eq!(gpu_trace(&net, region, x, d).status, INVALID);
    }
    let mut stale = net.gpu;
    stale.header[0] = 0;
    assert_eq!(
        stale
            .trace(
                0,
                [0.0, 0.0, 14.0],
                [0.0, 0.0, -1.0],
                0.0,
                32,
                f32::INFINITY,
                shared::Glow::OFF,
                f32::sqrt,
                f32::sin_cos
            )
            .status,
        INVALID
    );
}

#[rstest]
#[case::overlap(|s: &mut Scene| s.pairs[1].ends[0].center = [-2.0, 0.0, 0.0], NetworkError::Overlap(0, 0, 2))]
#[case::touching(|s: &mut Scene| s.pairs[1].ends[0].center = [-1.0, 0.0, 0.0], NetworkError::Overlap(0, 0, 2))]
#[case::region(|s: &mut Scene| s.pairs[0].ends[1].region = 3, NetworkError::OutOfDomain("mouth region"))]
#[case::radius(|s: &mut Scene| s.pairs[0].radius = 0.0, NetworkError::OutOfDomain("mouth radius"))]
#[case::short_collar(|s: &mut Scene| s.pairs[0].length = 0.1, NetworkError::OutOfDomain("collar length"))]
#[case::long_collar(|s: &mut Scene| s.pairs[0].length = 17.0, NetworkError::OutOfDomain("collar length"))]
#[case::collar_overlap(|s: &mut Scene| s.pairs[0].length = 16.0, NetworkError::Overlap(0, 0, 2))]
#[case::nan(|s: &mut Scene| s.pairs[0].ends[0].center[1] = f64::NAN, NetworkError::OutOfDomain("mouth centre"))]
#[case::rotation(|s: &mut Scene| s.pairs[0].rotation[2] = f64::INFINITY, NetworkError::OutOfDomain("pair rotation"))]
#[case::regions(|s: &mut Scene| s.regions = 9, NetworkError::OutOfDomain("region count"))]
#[case::mouths(|s: &mut Scene| s.pairs = vec![s.pairs[0].clone(); 9], NetworkError::OutOfDomain("mouth count"))]
#[case::camera(|s: &mut Scene| s.start.position = [5.0, 0.0, 1.0], NetworkError::CameraInside(2))]
#[case::self_overlap(|s: &mut Scene| s.pairs[0].ends[1] = End { region: 0, center: [-4.0, 0.0, 0.0] }, NetworkError::Overlap(0, 0, 1))]
fn invalid_scenes_are_refused(#[case] edit: fn(&mut Scene), #[case] error: NetworkError) {
    let mut s = scenes()
        .into_iter()
        .find(|s| s.name == "Three ends")
        .unwrap();
    edit(&mut s);
    assert_eq!(s.validate().unwrap_err(), error);
}

#[test]
fn separation_survives_binary32_rounding() {
    // Two balls 1e-4 apart pass in neither precision.
    let mut s = scenes()
        .into_iter()
        .find(|s| s.name == "Three ends")
        .unwrap();
    s.pairs[1].ends[0].center = [-1.0 + 1e-4, 0.0, 0.0];
    assert!(matches!(s.validate(), Err(NetworkError::Overlap(..))));
}

fn place(region: usize, position: Vec3, frame: [Vec3; 2]) -> Place {
    Place {
        region,
        position,
        s: 0.0,
        frame,
    }
}

#[test]
fn walking_carries_the_frame_through_a_mouth_and_back() {
    let net = scene("Single pair");
    let frame = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let at = net.walk(place(0, [0.0, 0.0, 8.0], frame), 10.0).unwrap();
    assert_eq!(at.region, 1);
    assert!(close(at.position, [0.0, 0.0, 6.0], 1e-12));
    let f = at.frame;
    assert!(close(f[0], [0.0, 0.0, 1.0], 1e-12) && close(f[1], [0.0, 1.0, 0.0], 1e-12));
    // Right-handed: right = forward × up keeps its orientation relative to the frame.
    let turned = [mul(f[0], -1.0), f[1]];
    let at = net
        .walk(
            Place {
                frame: turned,
                ..at
            },
            10.0,
        )
        .unwrap();
    assert_eq!(at.region, 0);
    assert!(close(at.position, [0.0, 0.0, 8.0], 1e-12));
    assert!(close(at.frame[0], [0.0, 0.0, 1.0], 1e-12));
    // A step ending exactly on the shell lands on the partner's shell.
    let at = net
        .walk(
            place(0, [3.0, 0.0, 0.0], [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            1.0,
        )
        .unwrap();
    assert_eq!(at.region, 1);
    assert!(
        close(at.position, [-2.0, 0.0, 0.0], 1e-12) && close(at.frame[0], [-1.0, 0.0, 0.0], 1e-12)
    );
    // Around the cycle, more than MAX_CROSSINGS crossings are refused.
    let cycle = scene("Cycle of three");
    assert!(
        cycle
            .walk(
                place(0, [0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                1000.0
            )
            .is_none()
    );
}

fn rotated_pair(rotation: Vec3) -> Validated {
    let mut s = scenes()
        .into_iter()
        .find(|s| s.name == "Three ends")
        .unwrap();
    s.pairs[0].rotation = rotation;
    s.pairs[1].rotation = mul(rotation, -0.7);
    s.validate().unwrap()
}

fn unit(v: Vec3) -> Vec3 {
    mul(v, 1.0 / norm(v))
}

fn direction() -> impl Strategy<Value = Vec3> {
    (-1.0..1.0f64, 0.0..std::f64::consts::TAU).prop_map(|(z, phi): (f64, f64)| {
        let r = (1.0 - z * z).sqrt();
        [r * phi.cos(), r * phi.sin(), z]
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn crossing_is_an_orientation_preserving_isometry_with_an_inverse(
        rotation in prop::array::uniform3(-4.0..4.0f64),
        n in direction(),
        v in direction(),
        w in direction(),
    ) {
        let net = rotated_pair(rotation);
        let o = net.maps[0];
        // An inward v at n: flip it if needed.
        let v = if dot(v, n) > 0.0 { mul(v, -1.0) } else { v };
        let hit = add([-5.0, 0.0, 0.0], mul(n, 2.0));
        let (region, x, [dv, dw]) = reference::cross(&net, 0, hit, [v, w]);
        prop_assert_eq!(region, 1);
        let n_b = apply(o, n);
        prop_assert!(close(x, mul(n_b, 2.0), 1e-12));
        prop_assert!((norm(dv) - 1.0).abs() < 1e-12 && (dot(dv, dw) - dot(v, w)).abs() < 1e-12);
        prop_assert!(dot(dv, n_b) >= -1e-12, "leaves B outwards");
        // det +1: (v × w) maps to (v' × w').
        prop_assert!(close(cross3(dv, dw), reference::cross(&net, 0, hit, [cross3(v, w)]).2[0], 1e-12));
        // Back through the partner with the reversed direction recovers the state.
        let (back, y, [u]) = reference::cross(&net, 1, x, [mul(dv, -1.0)]);
        prop_assert_eq!(back, 0);
        prop_assert!(close(y, hit, 1e-12) && close(u, mul(v, -1.0), 1e-12));
    }

    #[test]
    fn binary32_traces_follow_the_reference(
        rotation in prop::array::uniform3(-4.0..4.0f64),
        scene_index in 0usize..12,
        x in prop::array::uniform3(-20.0..20.0f64),
        d in direction(),
    ) {
        let net = if scene_index == 0 {
            rotated_pair(rotation)
        } else {
            scenes()[scene_index - 1].validate().unwrap()
        };
        prop_assume!(net.check_camera(0, x).is_ok());
        let r = reference::trace(&net, 0, x, d, MAX_CROSSINGS as usize);
        let g = gpu_trace(&net, 0, x, d);
        prop_assert!(g.status != INVALID);
        if g.status == ESCAPED {
            prop_assert_eq!(r.status, ESCAPED);
            prop_assert_eq!((g.region as usize, g.crossings as usize), (r.region, r.crossings.len()));
            // Collar errors grow like 1/|b - a| near the throat's circular orbit.
            let tolerance = 2e-5 * (1.0 + g.crossings as f64) / r.critical.min(1.0);
            prop_assert!(angle(wide(g.direction), r.direction) <= tolerance);
            prop_assert!((f64::from(g.distance) - r.distance).abs() <= tolerance * (1.0 + r.distance));
            prop_assert!((f64::from(g.time) - r.time).abs() <= tolerance * (1.0 + r.distance));
        } else if g.status == UNRESOLVED_CROSSINGS {
            prop_assert_eq!(r.status, UNRESOLVED_CROSSINGS);
        }
    }

    #[test]
    fn arbitrary_rays_never_panic_or_loop(
        x in prop::array::uniform3(prop::num::f32::ANY),
        d in prop::array::uniform3(prop::num::f32::ANY),
        region in 0u32..12,
        s in prop::num::f32::ANY,
        collars in any::<bool>(),
    ) {
        // Region codes 8 and up start inside a collar (with any s), or are invalid.
        let net = scene(if collars { "Three ends by counter-rotating collars" } else { "Cycle of three" });
        let g = net.gpu.trace(region, x, d, s, MAX_CROSSINGS, f32::INFINITY, shared::Glow::OFF, f32::sqrt, f32::sin_cos);
        prop_assert!(g.crossings <= MAX_CROSSINGS && g.steps <= shared::MAX_STEPS);
        if g.status == ESCAPED {
            prop_assert!(g.direction.iter().all(|c| c.is_finite()));
        }
    }
}

#[test]
fn unresolved_events_are_rare_on_ordinary_views() {
    let net = scene("Three ends");
    let start = [0.0, 0.0, 14.0];
    let (mut unresolved, mut total) = (0, 0);
    for i in 0..200 {
        for j in 0..200 {
            let d = unit([
                (f64::from(i) - 99.5) / 200.0,
                (f64::from(j) - 99.5) / 200.0,
                -1.0,
            ]);
            total += 1;
            unresolved += usize::from(gpu_trace(&net, 0, start, d).status == UNRESOLVED_EVENT);
        }
    }
    assert!(unresolved * 1000 <= total, "{unresolved} of {total}");
}

// Smooth collars (plan §5): a = 2, L = 4, r_join = 4.5 unless stated.

/// A right-handed frame: forward d and an up orthogonal to it.
fn frame(d: Vec3, hint: Vec3) -> [Vec3; 2] {
    let d = unit(d);
    [d, unit(sub(hint, mul(d, dot(hint, d))))]
}

#[test]
fn a_radial_ray_crosses_the_collar_in_2l() {
    let net = scene("Smooth collar");
    let (x, d) = ([0.0, 0.0, 12.0], [0.0, 0.0, -1.0]);
    let r = reference::trace(&net, 0, x, d, 32);
    assert_eq!(
        (r.status, r.region, r.crossings.clone()),
        (ESCAPED, 1, vec![0])
    );
    // 7.5 to the join, 2L inside: t falls by 2L in the collar.
    assert!((r.distance - 15.5).abs() < 1e-12, "{}", r.distance);
    assert!(
        close(r.position, [0.0, 0.0, 4.5], 1e-12) && close(r.direction, [0.0, 0.0, 1.0], 1e-12)
    );
    let (transmits, phi, lambda) = reference::collar_passage(2.0, 4.0, 0.0);
    assert!(transmits && phi == 0.0 && (lambda - 8.0).abs() < 1e-13);
    let g = gpu_trace(&net, 0, x, d);
    assert_eq!((g.status, g.region, g.crossings), (ESCAPED, 1, 1));
    // 160 binary32 additions of the step.
    assert!(
        (f64::from(g.distance) - 15.5).abs() < 5e-5,
        "{}",
        g.distance
    );
    assert!(close(wide(g.position), [0.0, 0.0, 4.5], 1e-5));
    assert!(close(wide(g.direction), [0.0, 0.0, 1.0], 1e-6));
}

/// A ray parallel to the axis at `offset` has impact b = offset: below a it crosses,
/// between a and r_join it turns back in the collar, beyond r_join it misses.
#[rstest]
#[case::axis(0.0, 1, 1)]
#[case::through(1.0, 1, 1)]
#[case::near_throat(1.99, 1, 1)]
#[case::just_outside(2.01, 0, 1)]
#[case::bounce(3.0, 0, 1)]
#[case::rim(4.45, 0, 1)]
#[case::miss(4.6, 0, 0)]
fn impact_selects_transmission_reflection_or_miss(
    #[case] offset: f64,
    #[case] region: usize,
    #[case] crossings: usize,
) {
    let net = scene("Smooth collar");
    let (x, d) = ([offset, 0.0, 12.0], [0.0, 0.0, -1.0]);
    let r = reference::trace(&net, 0, x, d, 32);
    assert_eq!(
        (r.status, r.region, r.crossings.len()),
        (ESCAPED, region, crossings)
    );
    let g = gpu_trace(&net, 0, x, d);
    assert_eq!(
        (g.status, g.region as usize, g.crossings as usize),
        (ESCAPED, region, crossings)
    );
    // Errors grow like 1/|b - a| near the throat's circular orbit.
    let tolerance = 2e-5 / r.critical.min(1.0);
    assert!(
        angle(wide(g.direction), r.direction) <= tolerance,
        "{offset}"
    );
    assert!(
        (f64::from(g.distance) - r.distance).abs() <= tolerance * r.distance,
        "{offset}"
    );
    if region == 0 && crossings == 1 {
        // Turned back: it leaves the same sphere outwards.
        assert!(dot(r.direction, r.position) > 0.0 && (norm(r.position) - 4.5).abs() < 1e-12);
    }
}

#[rstest]
#[case(2.0 * (1.0 - 1e-6))]
#[case(2.0)]
#[case(2.0 * (1.0 + 1e-6))]
fn the_throat_orbit_is_left_unresolved(#[case] offset: f64) {
    let net = scene("Smooth collar");
    let g = gpu_trace(&net, 0, [offset, 0.0, 12.0], [0.0, 0.0, -1.0]);
    assert_eq!(g.status, shared::UNRESOLVED_CRITICAL);
}

#[test]
fn the_quadrature_matches_the_binary64_walk() {
    // Two independent methods: first integrals by tanh-sinh quadrature, and RK4 of the
    // geodesic with the frame (`Validated::walk`).
    let net = scene("Smooth collar");
    let mut worst = 0.0_f64;
    for offset in [0.0, 0.5, 1.0, 1.9, 1.99, 2.01, 2.1, 3.0, 4.0, 4.49] {
        for tilt in [0.0, 0.3] {
            let x = [offset, tilt, 12.0];
            let d = unit([0.0, -0.01 * tilt, -1.0]);
            let r = reference::trace(&net, 0, x, d, 32);
            let walked = net
                .walk(place(0, x, frame(d, [0.0, 1.0, 0.0])), 60.0)
                .unwrap();
            assert_eq!(walked.region, r.region);
            let expected = add(r.position, mul(r.direction, 60.0 - r.distance));
            let error = norm(sub(walked.position, expected)) + angle(walked.frame[0], r.direction);
            worst = worst.max(error * r.critical.min(1.0));
        }
    }
    assert!(worst < 1e-8, "{worst}");
}

#[test]
fn walking_through_a_collar_keeps_a_right_handed_frame() {
    let net = scene("Smooth collar");
    let d = unit([0.0, 0.0, -1.0]);
    // In-plane up (x) and out-of-plane right (y): the plane of motion is xz.
    let start = place(0, [1.0, 0.0, 12.0], [d, [1.0, 0.0, 0.0]]);
    let right = cross3(start.frame[0], start.frame[1]);
    let mut at = start;
    for _ in 0..400 {
        at = net.walk(at, 0.1).unwrap();
        let [f, u] = at.frame;
        assert!(
            (norm(f) - 1.0).abs() < 1e-9 && (norm(u) - 1.0).abs() < 1e-9 && dot(f, u).abs() < 1e-9
        );
    }
    assert_eq!(at.region, 1);
    // The plane normal is parallel along the geodesic and maps to itself (O = diag(-1, 1, 1)).
    assert!(
        close(cross3(at.frame[0], at.frame[1]), right, 1e-8),
        "{:?}",
        at.frame
    );
    // Small steps and one long step agree.
    let once = net.walk(start, 40.0).unwrap();
    assert!(close(once.position, at.position, 1e-8) && close(once.frame[1], at.frame[1], 1e-8));
}

#[test]
fn a_camera_inside_a_collar_turns_around_and_returns() {
    let net = scene("Smooth collar");
    let collar = shared::COLLAR as usize;
    let start = place(0, [0.0, 0.0, 12.0], [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]);
    let middle = net.walk(start, 11.5).unwrap();
    assert_eq!(middle.region, collar);
    assert!(middle.s.abs() < 1e-9 && close(middle.position, [0.0, 0.0, 1.0], 1e-12));
    // v·n = -ds/dλ: moving towards end 1, away from n.
    assert!(close(middle.frame[0], [0.0, 0.0, -1.0], 1e-12));
    let back = Place {
        frame: [mul(middle.frame[0], -1.0), middle.frame[1]],
        ..middle
    };
    let home = net.walk(back, 11.5).unwrap();
    assert_eq!(home.region, 0);
    assert!(
        close(home.position, [0.0, 0.0, 12.0], 1e-9)
            && close(home.frame[0], [0.0, 0.0, 1.0], 1e-12)
    );
}

#[test]
fn binary32_rays_from_inside_a_collar_follow_the_walk() {
    let net = scene("Three ends by collars");
    let collar = shared::COLLAR;
    let mut checked = 0;
    // Aimed past the centre of the mouth at (-12, 0, 0) by (x, y): three cross, one bounces.
    for (i, aim) in [[0.5, 0.0], [1.5, 0.5], [-1.0, 0.3], [0.0, 3.0]]
        .into_iter()
        .enumerate()
    {
        let x = [-12.0, 0.2, 14.0];
        let d = sub([-12.0 + aim[0], aim[1], 0.0], x);
        let start = place(0, x, frame(d, [0.0, 1.0, 0.0]));
        // Partway in: stop inside the collar, then continue from there in binary32.
        let inside = net.walk(start, 11.0).unwrap();
        assert!(inside.region >= collar as usize, "{i}: {inside:?}");
        let reached = net.gpu.trace(
            0,
            f32s(start.position),
            f32s(start.frame[0]),
            0.0,
            MAX_CROSSINGS,
            11.0,
            shared::Glow::OFF,
            f32::sqrt,
            f32::sin_cos,
        );
        assert_eq!(
            (reached.status, reached.region as usize),
            (shared::REACHED, inside.region)
        );
        assert!((f64::from(reached.s) - inside.s).abs() < 1e-4);
        assert!(close(wide(reached.position), inside.position, 1e-4));
        assert!(close(wide(reached.direction), inside.frame[0], 1e-4));
        let g = net.gpu.trace(
            inside.region as u32,
            f32s(inside.position),
            f32s(inside.frame[0]),
            inside.s as f32,
            MAX_CROSSINGS,
            f32::INFINITY,
            shared::Glow::OFF,
            f32::sqrt,
            f32::sin_cos,
        );
        let far = net.walk(inside, 100.0).unwrap();
        if g.status == ESCAPED && far.region < collar as usize {
            checked += 1;
            assert_eq!(g.region as usize, far.region);
            assert!(angle(wide(g.direction), far.frame[0]) < 1e-4);
            let ahead = add(
                wide(g.position),
                mul(wide(g.direction), 100.0 - f64::from(g.distance)),
            );
            assert!(
                close(ahead, far.position, 1e-2),
                "{ahead:?} vs {:?}",
                far.position
            );
        }
    }
    assert!(checked >= 3);
}

// Rotating collars (plan §6): a = 2, L = 4 and j = ±0.2 unless stated.

fn rotating(spin: f64, axis: Vec3) -> Validated {
    let mut s = scenes()
        .into_iter()
        .find(|s| s.name == "Smooth collar")
        .unwrap();
    s.pairs[0].spin = spin;
    s.pairs[0].axis = axis;
    s.validate().unwrap()
}

#[test]
fn zero_spin_is_the_smooth_collar_bit_for_bit() {
    let (still, zero) = (scene("Smooth collar"), rotating(0.0, [0.3, 0.4, 0.5]));
    for i in 0..40 {
        let x = [0.11 * f64::from(i), 0.05 * f64::from(i), 12.0];
        let (a, b) = (
            gpu_trace(&still, 0, x, [0.0, 0.0, -1.0]),
            gpu_trace(&zero, 0, x, [0.0, 0.0, -1.0]),
        );
        assert_eq!(a, b);
        assert_eq!(a.time, -a.distance);
    }
}

#[test]
fn a_radial_ray_is_dragged_about_the_axis() {
    // K = Lz = 0, so u = 1, t = -λ and n turns about z by ψ = -∫ω ds over the 2L passage.
    let net = rotating(0.2, [0.0, 1.0, 0.0]);
    let (a, l, spin) = (2.0, 4.0, 0.2 * 4.0);
    let omega = |s: f64| {
        let x = s / l;
        let r = a + l * x * x * (0.75 - 0.125 * x * x);
        2.0 * spin * (1.0 - x * x).powi(3) / r.powi(3)
    };
    let n = 20_000;
    let h = 2.0 * l / n as f64;
    let simpson: f64 = (0..=n)
        .map(|i| {
            let weight = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            weight * omega(-l + i as f64 * h)
        })
        .sum::<f64>()
        * h
        / 3.0;
    let psi = -simpson;
    assert!(psi.abs() > 0.05, "{psi}");
    let r = reference::trace(&net, 0, [0.0, 0.0, 12.0], [0.0, 0.0, -1.0], 32);
    assert_eq!((r.status, r.region), (ESCAPED, 1));
    assert!((r.distance - 15.5).abs() < 1e-10 && (r.time + r.distance).abs() < 1e-12);
    // n = +z enters at end 0; ψ about +y turns it to (sin ψ, 0, cos ψ); end 1's exterior
    // normal is O n with O = diag(-1, 1, 1).
    let exit = [-psi.sin(), 0.0, psi.cos()];
    assert!(close(r.position, mul(exit, 4.5), 1e-10), "{:?}", r.position);
    assert!(close(r.direction, exit, 1e-10));
    let g = gpu_trace(&net, 0, [0.0, 0.0, 12.0], [0.0, 0.0, -1.0]);
    assert_eq!((g.status, g.region), (ESCAPED, 1));
    assert!(close(wide(g.position), r.position, 2e-5) && close(wide(g.direction), exit, 2e-5));
    assert!((f64::from(g.time) + 15.5).abs() < 1e-4);
}

#[test]
fn reversing_the_spin_mirrors_the_rays() {
    // x → -x keeps the axis y and the pair map diag(-1, 1, 1), and reverses the rotation.
    let (plus, minus) = (
        rotating(0.2, [0.0, 1.0, 0.0]),
        rotating(-0.2, [0.0, 1.0, 0.0]),
    );
    let mirror = |v: Vec3| [-v[0], v[1], v[2]];
    let mut lagged = 0;
    for i in 0..60 {
        let t = f64::from(i) / 60.0 * std::f64::consts::TAU;
        let x = [1.5 * t.cos(), 0.7 * t.sin(), 12.0];
        let d = unit([0.02 * t.sin(), -0.01, -1.0]);
        let (a, b) = (
            gpu_trace(&plus, 0, x, d),
            gpu_trace(&minus, 0, mirror(x), mirror(d)),
        );
        assert_eq!(
            (a.status, a.region, a.crossings),
            (b.status, b.region, b.crossings),
            "{i}"
        );
        if a.status == ESCAPED {
            assert!(
                close(wide(a.position), mirror(wide(b.position)), 1e-5),
                "{i}"
            );
            assert!(
                close(wide(a.direction), mirror(wide(b.direction)), 1e-5),
                "{i}"
            );
            assert!((a.time - b.time).abs() < 1e-4);
            lagged += usize::from((a.time + a.distance).abs() > 1e-3);
        }
    }
    assert!(
        lagged > 0,
        "some rays carry angular momentum about the axis"
    );
}

/// The largest V on |s| ∈ [from, L] by a dense binary64 scan.
fn scanned_peak(pair: &Pair, k: f64, lz: f64, from: f64) -> f64 {
    let (a, l, spin) = (
        pair.radius,
        pair.length,
        pair.spin * pair.radius * pair.radius,
    );
    (0..=100_000)
        .map(|i| {
            let s = from + (l - from) * f64::from(i) / 100_000.0;
            let x = s / l;
            let r = a + l * x * x * (0.75 - 0.125 * x * x);
            k.sqrt() / r - 2.0 * spin * (1.0 - x * x).powi(3) / r.powi(3) * lz
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    #[test]
    fn the_barrier_agrees_with_a_dense_scan(
        spin in -0.45..0.45f64,
        root_k in 0.0..4.0f64,
        cos in -1.0..1.0f64,
        from in 0.0..4.0f64,
    ) {
        let net = rotating(spin, [0.0, 1.0, 0.0]);
        let pair = &net.scene.pairs[0];
        let lz = root_k * cos;
        let ray = shared::CollarRay { k: (root_k * root_k) as f32, root_k: root_k as f32, lz: lz as f32 };
        let got = net.gpu.mouths[0].barrier(from as f32, false, ray);
        let peak = scanned_peak(pair, root_k * root_k, lz, from);
        // The scan misses at most a sliver of the maximum; binary32 adds a few ulps.
        if peak < 1.0 - 1e-4 {
            prop_assert_eq!(got, shared::OPEN, "peak {}", peak);
        } else if peak > 1.0 + 1e-4 {
            prop_assert_eq!(got, shared::BLOCKED, "peak {}", peak);
        }
    }
}

#[test]
fn a_certified_trapped_ray_stays_in_the_collar() {
    // j = 0.45: co-rotating rays near the throat see V rise on both sides.
    let net = rotating(0.45, [0.0, 0.0, 1.0]);
    let m = &net.gpu.mouths[0];
    let collar = shared::COLLAR;
    let mut trapped = 0;
    for i in 0..200 {
        // At the throat, n = x, looking along y (co-rotating about z) and a little in s.
        let tilt = (f64::from(i) - 100.0) / 400.0;
        let v = unit([tilt, 1.0, 0.0]);
        let g = net.gpu.trace(
            collar,
            [1.0, 0.0, 0.0],
            f32s(v),
            0.0,
            MAX_CROSSINGS,
            f32::INFINITY,
            shared::Glow::OFF,
            f32::sqrt,
            f32::sin_cos,
        );
        if g.status != shared::TRAPPED {
            continue;
        }
        trapped += 1;
        // Integrate anyway, towards either end: it never gets out.
        let energy = 1.0 / (1.0 - m.omega(0.0).0 * 2.0 * v[1] as f32);
        let ray = shared::CollarRay {
            k: (energy * 2.0 * v[1] as f32).powi(2),
            root_k: energy * 2.0 * v[1] as f32,
            lz: energy * 2.0 * v[1] as f32,
        };
        for end in [-1.0, 1.0] {
            let leg = m.leg(
                0.0,
                -(v[0] as f32) * energy,
                ray,
                end,
                200.0,
                shared::MAX_STEPS,
                f32::NAN,
                f32::sin_cos,
            );
            assert_eq!(leg.status, shared::REACHED, "{i}: {leg:?}");
            assert!(leg.s.abs() < 4.0);
        }
    }
    assert!(trapped > 0);
}

#[test]
fn one_ray_crosses_collars_with_different_spin_axes() {
    // Pair 0 spins +0.2 about y at x = -12 and pair 1 spins -0.2 about x at x = +12, both
    // ending in region 0 at mouths 0 and 2. A ray from the origin that turns back from one
    // collar by about 180° enters the other, and must take K and L_z about the second axis
    // from its new state. Two fine lines of impact, in the planes y = 0 and z = 0, find them.
    let net = scene("Three ends by counter-rotating collars");
    let mut other = net.scene.clone();
    other.pairs[1].axis = [0.0, 1.0, 0.0];
    let other = other.validate().unwrap();
    let (mut both, mut moved) = (0, 0);
    for side in [-1.0, 1.0] {
        for (i, plane) in (0..300).flat_map(|i| [(i, 1), (i, 2)]) {
            let mut d = [12.0 * side, 0.0, 0.0];
            d[plane] = f64::from(i) * 0.015;
            let d = unit(d);
            let r = reference::trace(&net, 0, [0.0; 3], d, MAX_CROSSINGS as usize);
            if r.status != ESCAPED {
                continue;
            }
            let g = gpu_trace(&net, 0, [0.0; 3], d);
            assert_eq!(g.status, ESCAPED, "{d:?}");
            assert_eq!(
                (g.region as usize, g.crossings as usize),
                (r.region, r.crossings.len()),
                "{d:?}"
            );
            let tolerance = 2e-5 * (1.0 + g.crossings as f64) / r.critical.min(1.0);
            assert!(angle(wide(g.direction), r.direction) <= tolerance, "{d:?}");
            assert!((f64::from(g.time) - r.time).abs() <= tolerance * (1.0 + r.distance));
            // Turning pair 1's axis changes the rays that reach pair 1, and only those.
            let reaches_pair_1 = r.crossings.iter().any(|&m| m / 2 == 1);
            if reaches_pair_1 || i % 10 == 0 {
                let s = reference::trace(&other, 0, [0.0; 3], d, MAX_CROSSINGS as usize);
                if reaches_pair_1 {
                    moved += usize::from(angle(s.direction, r.direction) > 1e-6);
                } else {
                    assert!(angle(s.direction, r.direction) < 1e-12, "{d:?}");
                }
            }
            both += usize::from(r.crossings.contains(&0) && r.crossings.contains(&2));
        }
    }
    // 2 rays enter both collars when written; 600 reach pair 1.
    assert!(both > 0, "some rays enter both collars");
    assert!(moved > 0, "pair 1's axis matters");
}

#[rstest]
fn rings_validate_and_every_region_has_a_way_on_and_back(#[values(2, 3, 4, 5)] regions: usize) {
    let net = ring(regions).validate().unwrap();
    for region in 0..regions {
        let ends = net.scene.pairs.iter().flat_map(|p| &p.ends);
        assert_eq!(ends.filter(|e| e.region == region).count(), 2, "{region}");
    }
}
