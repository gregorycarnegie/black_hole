use black_hole::{cuda::shared_cuda, ellis, wormhole};

fn fixtures(text: &str) -> Vec<[f32; 7]> {
    text.lines()
        .map(|line| {
            let values: Vec<f32> = line
                .split(',')
                .map(|number| {
                    let (num, den) = number.split_once('/').unwrap();
                    num.parse::<f32>().unwrap() / den.parse::<f32>().unwrap()
                })
                .collect();
            values.try_into().unwrap()
        })
        .collect()
}

#[test]
fn wormhole_rhs_matches_lean_checked_fixtures() {
    let fixtures = fixtures(include_str!("../../verification/fixtures/ellis-rhs.csv"));
    assert_eq!(fixtures.len(), 8);
    for [l, p, b, a, dl, dp, dphi] in fixtures {
        let result = ellis::rhs([l, p, 0.0], b, a);
        for (actual, expected) in result.into_iter().zip([dl, dp, dphi]) {
            assert!((actual - expected).abs() < 1e-6 * expected.abs().max(1.0));
        }
    }
}

#[test]
#[ignore = "requires a CUDA GPU; tests the actual shared wormhole solver"]
fn wormhole_cuda_matches_lean_rhs_and_host_traces() {
    let cuda = shared_cuda();
    let fixtures = fixtures(include_str!("../../verification/fixtures/ellis-rhs.csv"));
    let mut inputs: Vec<[f32; 4]> = fixtures
        .iter()
        .map(|r| r[..4].try_into().unwrap())
        .collect();
    for ratio in [0.0, 0.1, 0.9, 0.999, 1.001, 1.2, 2.0] {
        let b = ellis::THROAT_RADIUS * ratio;
        let p = -(1.0 - b * b / 160.0).sqrt();
        inputs.push([12.0, p, b, ellis::THROAT_RADIUS]);
    }
    let results: Vec<[[f32; 4]; 2]> = cuda.run_1d(&cuda.test_wormhole, &inputs, 32);
    for (i, (&[l, p, b, a], result)) in inputs.iter().zip(&results).enumerate() {
        let expected = if i < fixtures.len() {
            fixtures[i][4..].try_into().unwrap()
        } else {
            ellis::rhs([l, p, 0.0], b, a)
        };
        for (actual, expected) in result[0][..3].iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6 * expected.abs().max(1.0));
        }
        match ellis::trace(l, p, b, a, 10_000, None) {
            None => assert_eq!(result[1][3], -1.0),
            Some((state, _, _)) => {
                assert!(result[1][3] > 0.0);
                assert_eq!(result[1][0] < 0.0, state[0] < 0.0);
                for (actual, expected) in result[1][..3].iter().zip(state) {
                    assert!(
                        (actual - expected).abs() < 2e-4 * expected.abs().max(1.0),
                        "case={i}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn dust_density_and_doppler_match_lean_checked_fixtures() {
    let cases = fixtures(include_str!("../../verification/fixtures/ellis-dust.csv"));
    assert_eq!(cases.len(), 8);
    for [l, t, p, a, n, weighted, energy_squared] in cases {
        let density = ellis::dust_density(l, t, a);
        let energy = ellis::dust_photon_energy(p);
        for (actual, expected) in [density, (l * l + a * a) * density, energy * energy]
            .into_iter()
            .zip([n, weighted, energy_squared])
        {
            assert!((actual - expected).abs() < 1e-6 * expected.abs().max(1.0));
        }
    }
}

#[test]
#[ignore = "requires a CUDA GPU; checks density, Doppler energy and retarded transfer"]
fn dust_cuda_matches_lean_fixtures_and_host_intensity() {
    let cases = fixtures(include_str!("../../verification/fixtures/ellis-dust.csv"));
    let inputs: Vec<[f32; 4]> = cases.iter().map(|r| r[..4].try_into().unwrap()).collect();
    let cuda = shared_cuda();
    let results: Vec<[[f32; 4]; 2]> = cuda.run_1d(&cuda.test_dust, &inputs, 32);
    for (case, result) in cases.iter().zip(results) {
        for (actual, expected) in result[0][..3].iter().zip(&case[4..]) {
            assert!((actual - expected).abs() < 1e-6 * expected.abs().max(1.0));
        }
        match ellis::trace(case[0], case[2], 0.0, case[3], 10_000, Some(case[1])) {
            Some((state, _, intensity)) => {
                assert!(result[1][3] >= 0.0);
                assert_eq!(result[1][0] < 0.0, state[0] < 0.0);
                assert!((result[1][3] - intensity).abs() < 2e-4 * intensity.max(1.0));
            }
            None => assert_eq!(result[1][3], -1.0),
        }
    }
}

/// Rows of exact rationals as binary64.
fn rationals<const N: usize>(text: &str) -> Vec<[f64; N]> {
    text.lines()
        .map(|line| {
            let values: Vec<f64> = line
                .split(',')
                .map(|number| {
                    let (num, den) = number.split_once('/').unwrap();
                    num.parse::<f64>().unwrap() / den.parse::<f64>().unwrap()
                })
                .collect();
            values.try_into().unwrap()
        })
        .collect()
}

fn rational_geometry(a: f64, sigma: f64, c: f64) -> wormhole::Validated {
    wormhole::Profile::rational(a, sigma, c / (sigma * sigma))
        .validate()
        .unwrap()
}

fn close(actual: f32, expected: f64, scale: f64) -> bool {
    (actual as f64 - expected).abs() <= 1e-6 * scale.max(expected.abs()).max(1.0)
}

#[test]
fn multi_throat_rhs_matches_lean_checked_fixtures() {
    let rows = rationals::<11>(include_str!(
        "../../verification/fixtures/multi-throat-rhs.csv"
    ));
    assert_eq!(rows.len(), 10);
    for [l, p, b, a, sigma, c, dl, dp, dphi, q, half] in rows {
        let g = rational_geometry(a, sigma, c);
        let rhs = g.gpu.rhs([l as f32, p as f32, 0.0], b as f32);
        let (q32, half32) = g.gpu.metric(l as f32);
        assert!(close(rhs[0], dl, 1.0) && close(rhs[1], dp, 1.0) && close(rhs[2], dphi, 1.0));
        assert!(
            close(q32, q, q) && close(half32, half, q),
            "l={l}: {half32} vs {half}"
        );
        assert!((g.profile.q(l) - q).abs() < 1e-12 * q);
        assert!((g.profile.half_dq(l) - half).abs() < 1e-12 * q);
    }
}

#[test]
fn multi_throat_dust_matches_lean_checked_fixtures() {
    let rows = rationals::<12>(include_str!(
        "../../verification/fixtures/multi-throat-dust.csv"
    ));
    assert_eq!(rows.len(), 8);
    for [
        l,
        t,
        p,
        a,
        sigma,
        c,
        amplitude,
        width,
        centre,
        n,
        qn,
        energy2,
    ] in rows
    {
        let mut profile = wormhole::Profile::rational(a, sigma, c / (sigma * sigma));
        profile.pulse = wormhole::Pulse {
            amplitude,
            width,
            center: centre,
        };
        let g = profile.validate().unwrap();
        let q = g.gpu.metric(l as f32).0;
        let density = g.gpu.dust_density(l as f32, t as f32, q);
        let energy = wormhole::shared::DUST_GAMMA * (1.0 + wormhole::shared::DUST_SPEED * p as f32);
        assert!(close(density, n, 0.0) && close(q * density, qn, 0.0));
        assert!(close(energy * energy, energy2, 0.0));
    }
}

/// Runs `bh_test_multi_throat` on (l, p, b, t) cases: four Vec4 per case.
fn run_multi_throat(
    g: &wormhole::shared::Geometry,
    cases: &[[f32; 4]],
    dust: bool,
) -> Vec<[[f32; 4]; 4]> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let geometry = cuda.clone_htod(bytemuck::bytes_of(g));
    let input = cuda.clone_htod(bytemuck::cast_slice::<[f32; 4], u8>(cases));
    let mut output = cuda.alloc_zeros::<u8>(cases.len() * 64);
    let count = cases.len() as u32;
    let dust = u32::from(dust);
    let mut launch = cuda.stream.launch_builder(&cuda.test_multi_throat);
    launch.arg(&geometry);
    launch.arg(&input);
    launch.arg(&mut output);
    launch.arg(&count);
    launch.arg(&dust);
    unsafe {
        launch
            .launch(LaunchConfig {
                grid_dim: (count.div_ceil(64), 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    bytemuck::cast_slice(&cuda.clone_dtoh(&output)).to_vec()
}

#[test]
#[ignore = "requires a CUDA GPU; compares the CUDA multi-throat solver with the host"]
fn multi_throat_cuda_matches_fixtures_and_host_traces() {
    let rows = rationals::<11>(include_str!(
        "../../verification/fixtures/multi-throat-rhs.csv"
    ));
    for [l, p, b, a, sigma, c, dl, dp, dphi, q, half] in rows {
        let g = rational_geometry(a, sigma, c);
        let [rhs, _, _, extra] =
            run_multi_throat(&g.gpu, &[[l as f32, p as f32, b as f32, 0.0]], false)[0];
        assert!(close(rhs[0], dl, 1.0) && close(rhs[1], dp, 1.0) && close(rhs[2], dphi, 1.0));
        assert!(close(rhs[3], q, q) && close(extra[0], half, q));
    }
    let mut mismatches = 0;
    let mut worst = 0.0_f32;
    let mut worst_null = 0.0_f32;
    for preset in wormhole::presets() {
        let g = preset.profile.validate().unwrap();
        let edge = g.extrema.last().unwrap().l.max(4.0);
        let mut cases = Vec::new();
        for l in [3.0 * edge, -3.0 * edge, 0.0, g.extrema[0].l, 0.5 * edge] {
            let r = g.profile.q(l).sqrt();
            for i in 0..=40 {
                let b = r * i as f64 / 40.0;
                for direction in [-1.0, 1.0] {
                    let p = direction * (1.0 - b * b / g.profile.q(l)).max(0.0).sqrt();
                    cases.push([l as f32, p as f32, b as f32, 30.0]);
                }
            }
        }
        for dust in [false, true] {
            let results = run_multi_throat(&g.gpu, &cases, dust);
            for (case, [rhs, end, counts, extra]) in cases.iter().zip(results) {
                let host = g
                    .gpu
                    .trace(case[0], case[1], case[2], 100_000, dust.then_some(case[3]));
                let expected = g.gpu.rhs([case[0], case[1], 0.0], case[2]);
                for (x, y) in rhs[..3].iter().zip(expected) {
                    assert!((x - y).abs() <= 1e-6 * y.abs().max(1.0));
                }
                assert!(end.iter().chain(&counts).all(|v| v.is_finite()));
                if end[3] as u32 != host.status {
                    mismatches += 1;
                    println!(
                        "{}: case {case:?} GPU {} host {}",
                        preset.name, end[3], host.status
                    );
                    continue;
                }
                if matches!(
                    host.status,
                    wormhole::shared::ESCAPED_POSITIVE | wormhole::shared::ESCAPED_NEGATIVE
                ) {
                    assert_eq!(end[0] < 0.0, host.state[0] < 0.0);
                    let error = (end[2] - host.state[2]).abs();
                    worst = worst.max(error);
                    assert!(
                        error < 2e-3,
                        "{}: case {case:?} φ {} vs {}",
                        preset.name,
                        end[2],
                        host.state[2]
                    );
                    assert!((counts[2] - host.affine).abs() < 1e-4 * host.affine);
                    assert!(extra[2] <= 1e-4 && (extra[2] - host.null_error).abs() < 1e-5);
                    worst_null = worst_null.max(extra[2]);
                    assert!((counts[3] - host.intensity).abs() < 1e-3 * host.intensity.max(1e-3));
                }
            }
        }
    }
    println!(
        "status mismatches {mismatches}, worst GPU-host |Δφ| {worst:.2e}, worst null residual {worst_null:.2e}"
    );
    assert_eq!(mismatches, 0);
}

/// Runs `bh_test_rotating_wormhole` on ((l, p, √K, L), (P, 0, 0, 0)) cases: five Vec4
/// per case.
fn run_rotating(
    g: &wormhole::rotating::shared::Spinning,
    cases: &[[[f32; 4]; 2]],
) -> Vec<[[f32; 4]; 5]> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let geometry = cuda.clone_htod(bytemuck::bytes_of(g));
    let input = cuda.clone_htod(bytemuck::cast_slice::<[[f32; 4]; 2], u8>(cases));
    let mut output = cuda.alloc_zeros::<u8>(cases.len() * 80);
    let count = cases.len() as u32;
    let mut launch = cuda.stream.launch_builder(&cuda.test_rotating_wormhole);
    launch.arg(&geometry);
    launch.arg(&input);
    launch.arg(&mut output);
    launch.arg(&count);
    unsafe {
        launch
            .launch(LaunchConfig {
                grid_dim: (count.div_ceil(64), 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    bytemuck::cast_slice(&cuda.clone_dtoh(&output)).to_vec()
}

#[test]
#[ignore = "requires a CUDA GPU; compares the CUDA rotating solver with the host"]
fn rotating_cuda_matches_host_traces() {
    use wormhole::rotating::{Rotating, shared::Ray};
    let mut mismatches = 0;
    let (mut worst, mut worst_time, mut count, mut split) = (0.0_f32, 0.0_f32, 0, 0);
    for preset in wormhole::presets() {
        for j in [0.45, 0.15, -0.3] {
            let g = Rotating::new(preset.profile.validate().unwrap(), j).unwrap();
            let edge = g.base.extrema.last().unwrap().l.max(4.0);
            let mut rays = Vec::new();
            for l in [3.0 * edge, -3.0 * edge, 0.0, 0.5 * edge] {
                for i in 0..=24 {
                    for k in 0..8 {
                        // Sights over a sphere, from a normal off the axis.
                        let z = -1.0 + 2.0 * i as f32 / 24.0;
                        let phi = std::f32::consts::TAU * k as f32 / 8.0 + 0.1;
                        let r = (1.0 - z * z).max(0.0).sqrt();
                        let sight = [r * phi.cos(), z, r * phi.sin()];
                        let normal = [0.6, 0.48, 0.64];
                        let (p, ray, _) =
                            g.gpu
                                .camera(l as f32, normal, sight, [1.0, 0.0, 0.0], f32::sqrt);
                        rays.push((l as f32, p, ray));
                    }
                }
            }
            let cases: Vec<[[f32; 4]; 2]> = rays
                .iter()
                .map(|&(l, p, ray): &(f32, f32, Ray)| {
                    [[l, p, ray.root_k, ray.lz], [ray.energy, 0.0, 0.0, 0.0]]
                })
                .collect();
            let results = run_rotating(&g.gpu, &cases);
            for (&(l, p, ray), [rhs, extra, end, counts, tail]) in rays.iter().zip(results) {
                let ray = Ray {
                    k: ray.root_k * ray.root_k,
                    ..ray
                };
                let host = g.gpu.trace(l, p, ray, 100_000, f32::sqrt);
                let expected = g.gpu.rhs([l, p, 0.0, 0.0, 0.0], ray, f32::sqrt);
                let device = [rhs[0], rhs[1], rhs[2], rhs[3], extra[0]];
                for (x, y) in device.iter().zip(expected) {
                    assert!((x - y).abs() <= 1e-6 * y.abs().max(1.0), "{x} vs {y}");
                }
                assert_eq!(tail[2] as u32, g.gpu.classify(l, p, ray));
                if counts[1] as u32 != host.status {
                    mismatches += 1;
                    println!(
                        "{} j={j}: l={l} p={p} {ray:?}: GPU {} host {}",
                        preset.name, counts[1], host.status
                    );
                    continue;
                }
                if matches!(
                    host.status,
                    wormhole::shared::ESCAPED_POSITIVE | wormhole::shared::ESCAPED_NEGATIVE
                ) {
                    count += 1;
                    assert_eq!(end[0] < 0.0, host.state[0] < 0.0);
                    for (x, y) in end[2..].iter().zip(&host.state[2..]) {
                        worst = worst.max((x - y).abs());
                    }
                    // Binary32 trajectories split by FMA contraction can cross |l| = escape
                    // one step apart (h ≈ 40 there); τ = t + P λ has converged by then.
                    let tau = |t: f32, affine: f32| t + ray.energy * affine;
                    let relative = if counts[2] as u32 == host.steps {
                        ((counts[0] - host.time) / host.time)
                            .abs()
                            .max(((tail[0] - host.affine) / host.affine).abs())
                    } else {
                        split += 1;
                        (tau(counts[0], tail[0]) - tau(host.time, host.affine)).abs()
                            / host.time.abs()
                    };
                    worst_time = worst_time.max(relative);
                    assert!(tail[1] <= 1e-4);
                }
            }
        }
    }
    println!(
        "{count} escaped rays ({split} ending a step apart): status mismatches {mismatches}, worst GPU-host |Δχ|, |Δψ| {worst:.2e}, relative time {worst_time:.2e}"
    );
    assert_eq!(mismatches, 0);
    assert!(worst < 2e-3 && worst_time <= 1e-3);
}

/// Runs `bh_test_wormhole_network` on ((x, y, z, region), (d, s)) cases without glow: four
/// Vec4 per case, then two echoing the header and the last mouth's sphere.
fn run_network(net: &wormhole::network::shared::Network, cases: &[[[f32; 4]; 2]]) -> Vec<[f32; 4]> {
    let off = [0.0, 0.0, 0.0, f32::NAN];
    let glowing: Vec<_> = cases.iter().map(|&[x, d]| [x, d, off]).collect();
    let raw = run_network_glow(net, &glowing);
    let mut out: Vec<_> = raw
        .chunks(6)
        .take(cases.len())
        .flat_map(|c| c[..4].to_vec())
        .collect();
    out.extend_from_slice(&raw[6 * cases.len()..]);
    out
}

/// Runs `bh_test_wormhole_network` on ((x, y, z, region), (d, s), (e1, glow time)) cases: six
/// Vec4 per case, then the two echoes.
fn run_network_glow(
    net: &wormhole::network::shared::Network,
    cases: &[[[f32; 4]; 3]],
) -> Vec<[f32; 4]> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    let cuda = shared_cuda();
    cuda.bind_to_thread();
    let network = cuda.clone_htod(bytemuck::bytes_of(net));
    let input = cuda.clone_htod(bytemuck::cast_slice::<[[f32; 4]; 3], u8>(cases));
    let mut output = cuda.alloc_zeros::<u8>((6 * cases.len() + 2) * 16);
    let count = cases.len() as u32;
    let mut launch = cuda.stream.launch_builder(&cuda.test_wormhole_network);
    launch.arg(&network);
    launch.arg(&input);
    launch.arg(&mut output);
    launch.arg(&count);
    unsafe {
        launch
            .launch(LaunchConfig {
                grid_dim: (count.div_ceil(64), 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    bytemuck::cast_slice(&cuda.clone_dtoh(&output)).to_vec()
}

/// Item 276 on the GPU: the collar glow's Stokes intensities, polarization flag and carried
/// screen vector from `bh_test_wormhole_network` against the host trace, over every scene.
#[test]
#[ignore = "requires a CUDA GPU; compares the CUDA network glow with the host"]
fn network_cuda_glow_matches_host() {
    use wormhole::network::{scenes, shared};
    let (mut count, mut glowing, mut worst) = (0, 0, 0.0_f32);
    for scene in scenes() {
        let net = scene.validate().unwrap();
        let p = scene.start.position.map(|v| v as f32);
        // (start, s): the scene's camera, then two places inside each collar.
        let mut starts = vec![([p[0], p[1], p[2], scene.start.region as f32], 0.0)];
        for (pair, length) in net.scene.pairs.iter().map(|p| p.length).enumerate() {
            let code = (shared::COLLAR + pair as u32) as f32;
            for f in [-0.6, 0.3].iter().filter(|_| length > 0.0) {
                starts.push(([0.36, 0.48, 0.8, code], (f * length) as f32));
            }
        }
        let mut cases = Vec::new();
        for &(start, s) in &starts {
            for i in 1..24 {
                for k in 0..24 {
                    let z = -1.0 + 2.0 * i as f32 / 24.0;
                    let phi = std::f32::consts::TAU * k as f32 / 24.0 + 0.1;
                    let r = (1.0 - z * z).sqrt();
                    let d = [r * phi.cos(), z, r * phi.sin()];
                    // e1: the horizontal screen axis, orthogonal to d.
                    let h = (d[0] * d[0] + d[2] * d[2]).sqrt();
                    let e1 = [-d[2] / h, 0.0, d[0] / h];
                    let time = 0.37 * (i + k) as f32;
                    cases.push([start, [d[0], d[1], d[2], s], [e1[0], e1[1], e1[2], time]]);
                }
            }
        }
        let results = run_network_glow(&net.gpu, &cases);
        for (n, c) in cases.iter().enumerate() {
            let [_, dir, _, _, stokes, basis] = [0, 1, 2, 3, 4, 5].map(|j| results[6 * n + j]);
            let host = net.gpu.trace(
                c[0][3] as u32,
                [c[0][0], c[0][1], c[0][2]],
                [c[1][0], c[1][1], c[1][2]],
                c[1][3],
                shared::MAX_CROSSINGS,
                f32::INFINITY,
                shared::Glow {
                    time: c[2][3],
                    basis: [c[2][0], c[2][1], c[2][2]],
                },
                f32::sqrt,
                f32::sin_cos,
            );
            assert_eq!(dir[3] as u32, host.status, "{} case {n}", scene.name);
            assert_eq!(stokes[3] != 0.0, host.polarized, "{} case {n}", scene.name);
            let scale = 1.0 + host.stokes[0];
            for j in 0..3 {
                worst = worst.max((stokes[j] - host.stokes[j]).abs() / scale);
                if host.status == shared::ESCAPED && host.polarized {
                    worst = worst.max((basis[j] - host.basis[j]).abs());
                }
            }
            count += 1;
            glowing += usize::from(host.stokes[0] > 0.0);
        }
    }
    println!("{count} rays, {glowing} glowing: worst GPU-host Stokes/basis difference {worst:.2e}");
    assert!(glowing > 100);
    assert!(worst < 1e-3);
}

#[test]
#[ignore = "requires a CUDA GPU; compares the CUDA network tracer with the host"]
fn network_cuda_matches_host_traces() {
    use wormhole::network::{reference, scenes, shared};
    let (mut count, mut worst, mut reference_mismatches, mut collar_steps) = (0, 0.0_f32, 0, 0);
    for scene in scenes() {
        let net = scene.validate().unwrap();
        let start = &net.scene.start;
        let sphere = |i: usize, k: usize| {
            let z = -1.0 + 2.0 * i as f32 / 32.0;
            let phi = std::f32::consts::TAU * k as f32 / 32.0 + 0.1;
            let r = (1.0 - z * z).max(0.0).sqrt();
            [r * phi.cos(), z, r * phi.sin()]
        };
        let p = start.position.map(|v| v as f32);
        // (start, direction, s): the scene's camera, then starts inside each collar.
        let mut rays = Vec::new();
        for i in 0..=32 {
            for k in 0..32 {
                rays.push(([p[0], p[1], p[2], start.region as f32], sphere(i, k), 0.0));
            }
        }
        let n = [0.36_f32, 0.48, 0.8];
        for (pair, length) in net
            .scene
            .pairs
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.length))
        {
            let code = (shared::COLLAR + pair as u32) as f32;
            for s in [-0.6, 0.0, 0.3, 1.0]
                .map(|f| (f * length) as f32)
                .iter()
                .filter(|_| length > 0.0)
            {
                for i in (1..32).step_by(5) {
                    for k in (0..32).step_by(3) {
                        rays.push(([n[0], n[1], n[2], code], sphere(i, k), *s));
                    }
                }
            }
        }
        let cases: Vec<[[f32; 4]; 2]> = rays
            .iter()
            .map(|&(x, d, s)| [x, [d[0], d[1], d[2], s]])
            .collect();
        let results = run_network(&net.gpu, &cases);
        let h = net.gpu.header;
        let echo = results[4 * cases.len()];
        assert_eq!(
            echo,
            [
                h[0] as f32,
                h[1] as f32,
                h[2] as f32,
                net.gpu.mouths[1].ids[1] as f32
            ]
        );
        assert_eq!(
            results[4 * cases.len() + 1],
            net.gpu.mouths[(h[2].max(1) - 1) as usize].sphere
        );
        for (n, &(x, d, s)) in rays.iter().enumerate() {
            let [end, dir, tail, at] = [0, 1, 2, 3].map(|j| results[4 * n + j]);
            let host = net.gpu.trace(
                x[3] as u32,
                [x[0], x[1], x[2]],
                d,
                s,
                shared::MAX_CROSSINGS,
                f32::INFINITY,
                shared::Glow::OFF,
                f32::sqrt,
                f32::sin_cos,
            );
            assert_eq!(
                (end[3] as u32, dir[3] as u32, tail[1] as u32),
                (host.region, host.status, host.crossings),
                "{}: ray {x:?} {d:?} s {s}",
                scene.name
            );
            count += 1;
            collar_steps += host.steps;
            // The GPU's sincos and the host's differ by ulps, so the step count may too.
            assert!(
                (tail[2] - host.steps as f32).abs() <= 2.0,
                "{}: steps {} vs {}",
                scene.name,
                tail[2],
                host.steps
            );
            worst = worst
                .max((tail[3] - host.null_error).abs())
                .max((at[0] - host.s).abs() / (1.0 + host.s.abs()))
                .max((at[1] - host.time).abs() / (1.0 + host.time.abs()));
            for (a, b) in end[..3]
                .iter()
                .chain(&dir[..3])
                .zip(host.position.iter().chain(&host.direction))
            {
                worst = worst.max((a - b).abs() / (1.0 + b.abs()));
            }
            worst = worst.max((tail[0] - host.distance).abs() / (1.0 + host.distance));
            if host.status == shared::ESCAPED && x[3] < shared::COLLAR as f32 {
                let r = reference::trace(
                    &net,
                    x[3] as usize,
                    x[..3]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap(),
                    d.map(f64::from),
                    shared::MAX_CROSSINGS as usize,
                );
                if (r.region, r.crossings.len()) != (end[3] as usize, tail[1] as usize) {
                    reference_mismatches += 1;
                }
            }
        }
    }
    println!(
        "{count} rays ({collar_steps} collar steps): worst GPU-host relative difference {worst:.2e}, reference mismatches {reference_mismatches}"
    );
    assert!(collar_steps > 0);
    assert!(worst <= 1e-4);
    assert_eq!(reference_mismatches, 0);
}

/// One MN4 crossing row of `network-crossing.csv`: a thin-shell pair from region 0 to
/// region 1, the start (region, x, d) and the exact outcome Lean's kernel checked.
struct CrossingFixture {
    scene: wormhole::network::Scene,
    region: u32,
    x: [f64; 3],
    d: [f64; 3],
    /// 0 no event, 1 crossed, 2 tangent.
    kind: u32,
    end_region: u32,
    distance: f64,
    position: [f64; 3],
    direction: [f64; 3],
}

fn crossing_fixtures() -> Vec<CrossingFixture> {
    use wormhole::network::{End, Pair, Scene, Start};
    rationals::<29>(include_str!(
        "../../verification/fixtures/network-crossing.csv"
    ))
    .into_iter()
    .map(|r| {
        let v = |i: usize| [r[i], r[i + 1], r[i + 2]];
        // O = R(k; cos, sin) diag(-1, 1, 1): the rotation vector is the angle times k.
        let angle = r[18].atan2(r[17]);
        let pair = Pair {
            ends: [
                End {
                    region: 0,
                    center: v(7),
                },
                End {
                    region: 1,
                    center: v(10),
                },
            ],
            radius: r[13],
            length: 0.0,
            rotation: v(14).map(|k| k * angle),
            spin: 0.0,
            axis: [0.0, 1.0, 0.0],
        };
        let region = r[0] as u32;
        CrossingFixture {
            scene: Scene {
                name: "MN4 crossing fixture",
                regions: 2,
                pairs: vec![pair],
                start: Start {
                    region: region as usize,
                    position: v(1),
                    forward: v(4),
                },
            },
            region,
            x: v(1),
            d: v(4),
            kind: r[20] as u32,
            end_region: r[21] as u32,
            distance: r[22],
            position: v(23),
            direction: v(26),
        }
    })
    .collect()
}

/// The status, region and crossings a tracer must report for a fixture row. An exact
/// tangent touches without entering (`Network.grazing_touches`): the binary64 reference
/// lets it pass, and the binary32 tracer, with its rounding band, leaves it unresolved.
fn crossing_expected(f: &CrossingFixture, binary32: bool) -> (u32, u32, u32) {
    use wormhole::network::shared::{ESCAPED, UNRESOLVED_EVENT};
    match f.kind {
        1 => (ESCAPED, f.end_region, 1),
        2 if binary32 => (UNRESOLVED_EVENT, f.end_region, 0),
        _ => (ESCAPED, f.end_region, 0),
    }
}

/// The largest error of (distance, time, position, direction) against the fixture, each
/// relative to 1 + |exact|.
fn crossing_error(f: &CrossingFixture, distance: f64, time: f64, out: [f64; 6]) -> f64 {
    let exact = [
        f.position[0],
        f.position[1],
        f.position[2],
        f.direction[0],
        f.direction[1],
        f.direction[2],
    ];
    let mut worst = ((distance - f.distance).abs() / (1.0 + f.distance))
        .max((time + f.distance).abs() / (1.0 + f.distance));
    for (a, e) in out.iter().zip(exact) {
        worst = worst.max((a - e).abs() / (1.0 + e.abs()));
    }
    worst
}

/// MN4: the binary32 tracer and the binary64 reference against the exact thin-shell
/// crossings, misses and tangent of `network-crossing.csv`.
#[test]
fn network_crossings_match_lean_checked_fixtures() {
    use wormhole::network::{reference, shared};
    let rows = crossing_fixtures();
    assert_eq!(rows.len(), 10);
    assert_eq!(rows.iter().filter(|f| f.kind == 1).count(), 7);
    let (mut worst32, mut worst64) = (0.0_f64, 0.0_f64);
    for f in &rows {
        let net = f.scene.validate().unwrap();
        let t = net.gpu.trace(
            f.region,
            f.x.map(|v| v as f32),
            f.d.map(|v| v as f32),
            0.0,
            shared::MAX_CROSSINGS,
            f32::INFINITY,
            shared::Glow::OFF,
            f32::sqrt,
            f32::sin_cos,
        );
        assert_eq!(
            (t.status, t.region, t.crossings),
            crossing_expected(f, true),
            "{:?}",
            f.x
        );
        let out: Vec<f64> = [t.position, t.direction]
            .concat()
            .into_iter()
            .map(f64::from)
            .collect();
        worst32 = worst32.max(crossing_error(
            f,
            f64::from(t.distance),
            f64::from(t.time),
            out.try_into().unwrap(),
        ));
        let r = reference::trace(&net, f.region as usize, f.x, f.d, 32);
        assert_eq!(
            (r.status, r.region as u32, r.crossings.len() as u32),
            crossing_expected(f, false),
            "reference {:?}",
            f.x
        );
        let out = [r.position, r.direction].concat();
        worst64 = worst64.max(crossing_error(
            f,
            r.distance,
            r.time,
            out.try_into().unwrap(),
        ));
    }
    println!("binary32 worst {worst32:.2e}, binary64 worst {worst64:.2e}");
    assert!(worst32 <= 2e-6 && worst64 <= 1e-13);
}

fn collar_fixture_scene(a: f64, length: f64, j: f64) -> wormhole::network::Validated {
    use wormhole::network::{End, Pair, Scene, Start};
    let end = |region| End {
        region,
        center: [0.0; 3],
    };
    Scene {
        name: "MN4 collar fixture",
        regions: 2,
        pairs: vec![Pair {
            ends: [end(0), end(1)],
            radius: a,
            length,
            rotation: [0.0; 3],
            spin: j,
            axis: [0.0, 1.0, 0.0],
        }],
        start: Start {
            region: 0,
            position: [0.0, 0.0, 50.0],
            forward: [0.0, 0.0, -1.0],
        },
    }
    .validate()
    .unwrap()
}

/// MN4: the binary32 collar R, R', ω and ω' against the exact samples of
/// `network-collar.csv` (W and W' enter through ω and ω').
#[test]
fn network_collar_matches_lean_checked_fixtures() {
    let rows = rationals::<10>(include_str!(
        "../../verification/fixtures/network-collar.csv"
    ));
    assert_eq!(rows.len(), 10);
    for [a, length, j, s, r, dr, _, _, omega, d_omega] in rows {
        let net = collar_fixture_scene(a, length, j);
        let m = &net.gpu.mouths[0];
        let (r32, dr32) = m.radius(s as f32);
        let (omega32, d_omega32) = m.omega(s as f32);
        assert!(
            close(r32, r, r) && close(dr32, dr, 1.0),
            "R at {s}: {r32}, {dr32}"
        );
        assert!(
            close(omega32, omega, 1.0) && close(d_omega32, d_omega, 1.0),
            "ω at {s}: {omega32} vs {omega}, {d_omega32} vs {d_omega}"
        );
    }
}

/// MN4 on the GPU: `bh_test_wormhole_network` against the same exact crossings, and its
/// R and ω at collar starts against the collar samples.
#[test]
#[ignore = "requires a CUDA GPU; compares the CUDA network tracer with the MN4 fixtures"]
fn network_cuda_matches_lean_checked_fixtures() {
    use wormhole::network::shared::COLLAR;
    let mut worst = 0.0_f64;
    for f in crossing_fixtures() {
        let net = f.scene.validate().unwrap();
        let x = f.x.map(|v| v as f32);
        let d = f.d.map(|v| v as f32);
        let case = [[x[0], x[1], x[2], f.region as f32], [d[0], d[1], d[2], 0.0]];
        let [end, dir, tail, at] = {
            let r = run_network(&net.gpu, &[case]);
            [r[0], r[1], r[2], r[3]]
        };
        assert_eq!(
            (dir[3] as u32, end[3] as u32, tail[1] as u32),
            crossing_expected(&f, true),
            "{:?}",
            f.x
        );
        let out = [end[0], end[1], end[2], dir[0], dir[1], dir[2]].map(f64::from);
        worst = worst.max(crossing_error(
            &f,
            f64::from(tail[0]),
            f64::from(at[1]),
            out,
        ));
    }
    let rows = rationals::<10>(include_str!(
        "../../verification/fixtures/network-collar.csv"
    ));
    for [a, length, j, s, r, _, _, _, omega, _] in rows {
        let net = collar_fixture_scene(a, length, j);
        let case = [[0.0, 1.0, 0.0, COLLAR as f32], [1.0, 0.0, 0.0, s as f32]];
        let at = run_network(&net.gpu, &[case])[3];
        assert!(
            close(at[2], r, r) && close(at[3], omega, 1.0),
            "s = {s}: {at:?}"
        );
    }
    println!("GPU worst crossing error {worst:.2e}");
    assert!(worst <= 2e-6);
}
