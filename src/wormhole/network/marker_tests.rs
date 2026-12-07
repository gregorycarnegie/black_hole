//! Marker spheres (`Validated::render_descriptor`): placed clear of every ball, met where the
//! straight line meets them, seen through mouths along the continued ray, and invisible to
//! every ray that misses them.

use proptest::prelude::*;

use super::reference::{Vec3, add, dot, mul, norm, sub};
use super::shared::{self, ESCAPED, Glow, HIT, MAX_CROSSINGS, MAX_MARKERS};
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

fn unit(v: Vec3) -> Vec3 {
    mul(v, 1.0 / norm(v))
}

fn trace(gpu: &Network, region: u32, x: Vec3, d: Vec3) -> shared::Trace {
    gpu.trace(
        region,
        f32s(x),
        f32s(d),
        0.0,
        MAX_CROSSINGS,
        f32::INFINITY,
        Glow::OFF,
        f32::sqrt,
        f32::sin_cos,
    )
}

fn center(m: &shared::Marker) -> Vec3 {
    wide([m.sphere[0], m.sphere[1], m.sphere[2]])
}

#[test]
fn markers_clear_every_ball_and_each_other_in_every_scene() {
    for s in scenes() {
        let net = s.validate().unwrap();
        let d = net.render_descriptor();
        let count = d.header[3] as usize;
        assert!(count > 0 || s.pairs.is_empty(), "{}", s.name);
        assert!(count <= MAX_MARKERS);
        // Only the markers differ from the vacuum descriptor.
        assert_eq!(d.header[..3], net.gpu.header[..3]);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&d.mouths),
            bytemuck::cast_slice::<_, u8>(&net.gpu.mouths)
        );
        let markers = &d.markers[..count];
        for (i, m) in markers.iter().enumerate() {
            assert!(m.region < d.regions() && m.sphere[3] > 0.0, "{}", s.name);
            for o in &d.mouths[..d.mouth_count() as usize] {
                if o.ids[0] == m.region {
                    let gap = norm(sub(center(m), wide(o.center())));
                    assert!(gap > f64::from(m.sphere[3] + o.sphere[3]), "{}", s.name);
                }
            }
            for o in markers.iter().skip(i + 1).filter(|o| o.region == m.region) {
                assert!(norm(sub(center(m), center(o))) > f64::from(m.sphere[3] + o.sphere[3]));
            }
        }
    }
}

#[test]
fn a_marker_is_met_where_the_line_meets_it() {
    let net = scene("Smooth collar");
    let d = net.render_descriptor();
    let x = net.scene.start.position;
    let mut checked = 0;
    for (i, m) in d.markers[..d.header[3] as usize].iter().enumerate() {
        if m.region != 0 {
            continue;
        }
        let to = sub(center(m), x);
        let t = trace(&d, 0, x, unit(to));
        assert_eq!((t.status, t.marker, t.region), (HIT, i as u32, 0));
        let expected = norm(to) - f64::from(m.sphere[3]);
        assert!((f64::from(t.distance) - expected).abs() < 1e-5 * expected);
        assert!((norm(sub(wide(t.position), center(m))) - f64::from(m.sphere[3])).abs() < 1e-4);
        // Shaded, never black on the lit side or brighter than the albedo.
        let c = d.marker_color(t.marker, t.position, f32::sqrt);
        assert!((0..3).all(|k| c[k] >= 0.0 && c[k] <= m.color[k]));
        checked += 1;
    }
    assert_eq!(checked, 4);
}

/// Through a thin shell the far region's markers are met on the straight continuation of
/// the ray out of the partner mouth: real depth behind the mouth, so they show parallax.
#[test]
fn markers_behind_a_thin_shell_lie_on_the_continued_ray() {
    let net = scene("Single pair");
    let d = net.render_descriptor();
    let mut through = 0;
    for camera in [[0.0, 0.0, 8.0], [1.5, 0.5, 7.0]] {
        for i in 0..80 {
            for j in 0..80 {
                // Points of the mouth's plane z = 0 across and beyond its radius, 2.
                let aim = [
                    -3.0 + 6.0 * i as f64 / 79.0,
                    -3.0 + 6.0 * j as f64 / 79.0,
                    0.0,
                ];
                let dir = unit(sub(aim, camera));
                let on = trace(&d, 0, camera, dir);
                if on.status != HIT || on.region != 1 {
                    continue;
                }
                let off = trace(&net.gpu, 0, camera, dir);
                assert_eq!((off.status, off.region, on.crossings), (ESCAPED, 1, 1));
                // off ends at the partner's exit point with the outgoing direction.
                let along = f64::from(on.distance - off.distance);
                let expected = add(wide(off.position), mul(wide(off.direction), along));
                assert!(
                    norm(sub(wide(on.position), expected)) < 1e-4,
                    "{camera:?} {aim:?}"
                );
                through += 1;
            }
        }
    }
    assert!(through > 50, "{through}");
}

fn ray_start() -> impl Strategy<Value = Vec3> {
    (-1.0..1.0f64, 0.0..std::f64::consts::TAU).prop_map(|(z, phi): (f64, f64)| {
        let r = (1.0 - z * z).sqrt();
        [r * phi.cos(), r * phi.sin(), z]
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1000))]

    /// A ray that meets no marker is traced exactly as without markers; one that meets a
    /// marker stops on its sphere, no later and after no more crossings than the vacuum ray.
    #[test]
    fn markers_change_only_the_rays_that_meet_them(
        scene_index in 0usize..11,
        x in prop::array::uniform3(-20.0..20.0f64),
        d in ray_start(),
    ) {
        let net = scenes()[scene_index].validate().unwrap();
        prop_assume!(net.check_camera(0, x).is_ok());
        let markers = net.render_descriptor();
        let on = trace(&markers, 0, x, d);
        let off = trace(&net.gpu, 0, x, d);
        if on.status == HIT {
            let m = &markers.markers[on.marker as usize];
            prop_assert_eq!(on.region, m.region);
            let r = f64::from(m.sphere[3]);
            prop_assert!((norm(sub(wide(on.position), center(m))) - r).abs() < 1e-4 * (1.0 + r));
            prop_assert!(on.crossings <= off.crossings);
            prop_assert!((dot(wide(on.direction), wide(on.direction)) - 1.0).abs() < 1e-5);
        } else {
            prop_assert_eq!(on, off);
        }
    }
}
