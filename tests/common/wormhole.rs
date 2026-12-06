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
