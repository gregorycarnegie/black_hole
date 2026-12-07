// -- Thread indexing & scalar math intrinsics --------------------------------

#[inline(always)]
fn gid_x() -> u32 {
    cuda_device::thread::blockIdx_x() * cuda_device::thread::blockDim_x()
        + cuda_device::thread::threadIdx_x()
}

#[inline(always)]
fn gid_y() -> u32 {
    cuda_device::thread::blockIdx_y() * cuda_device::thread::blockDim_y()
        + cuda_device::thread::threadIdx_y()
}

#[inline(always)]
fn sqrt(x: f32) -> f32 {
    cuda_device::float::sqrt_rn_f32(x)
}

#[inline(always)]
fn inverse_sqrt(x: f32) -> f32 {
    1.0 / cuda_device::float::sqrt_rn_f32(x)
}

#[inline(always)]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

#[inline(always)]
fn round_even(x: f32) -> f32 {
    const MAGIC: f32 = 8_388_608.0;
    if x.abs() < MAGIC {
        if x >= 0.0 {
            cuda_device::float::add_rn_f32(cuda_device::float::add_rn_f32(x, MAGIC), -MAGIC)
        } else {
            cuda_device::float::add_rn_f32(cuda_device::float::add_rn_f32(x, -MAGIC), MAGIC)
        }
    } else {
        x
    }
}

#[inline(always)]
fn floor_f32(x: f32) -> f32 {
    if x.abs() < 8_388_608.0 {
        let t = (x as i32) as f32;
        if x < t { t - 1.0 } else { t }
    } else {
        x
    }
}

#[inline(always)]
fn fract_f32(x: f32) -> f32 {
    x - floor_f32(x)
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    if x >= 88.722_84_f32 {
        return f32::INFINITY;
    }
    if x <= -103.972_08_f32 {
        return 0.0;
    }
    const LOG2_E: f32 = 1.442_695_040_888_963_4;
    const LN2_HI: f32 = 0.693_145_751_953_125;
    const LN2_LO: f32 = 1.428_606_765_330_187e-6;
    let k = round_even(x * LOG2_E);
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * ((1.0 / 6.0)
                    + r * ((1.0 / 24.0) + r * ((1.0 / 120.0) + r * (1.0 / 720.0))))));
    p * cuda_device::float::ex2_approx_f32(k)
}

#[inline(always)]
fn log(x: f32) -> f32 {
    if !(x > 0.0) {
        return if x == 0.0 {
            f32::NEG_INFINITY
        } else {
            f32::NAN
        };
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let mut val = x;
    let mut exp_adjust = 0i32;
    if val < f32::MIN_POSITIVE {
        val *= 8_388_608.0;
        exp_adjust = -23;
    }
    let bits = val.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127 + exp_adjust;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m > 1.414_213_56_f32 {
        m *= 0.5;
        e += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = 2.0
        * u
        * (1.0
            + u2 * ((1.0 / 3.0)
                + u2 * ((1.0 / 5.0)
                    + u2 * ((1.0 / 7.0) + u2 * ((1.0 / 9.0) + u2 * (1.0 / 11.0))))));
    const LN2_HI: f32 = 0.693_145_751_953_125;
    const LN2_LO: f32 = 1.428_606_765_330_187e-6;
    let ef = e as f32;
    ef * LN2_HI + (ef * LN2_LO + ln_m)
}

#[inline(always)]
fn pow(x: f32, y: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    exp(y * log(x))
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1.0e-3 {
        return x;
    }
    let clamped = ax.min(20.0);
    let e = exp(-2.0 * clamped);
    let t = (1.0 - e) / (1.0 + e);
    if x < 0.0 { -t } else { t }
}

#[inline(always)]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp_f32((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn sin(x: f32) -> f32 {
    sincos(x).x
}

#[inline(always)]
fn cos(x: f32) -> f32 {
    sincos(x).y
}
