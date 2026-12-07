// -- Production Kernels ------------------------------------------------------

/// The horizon clearance at which the early-capture guard is first tried: where the
/// ray comes within 0.05 of the disk's inner edge, the outermost place it can pass.
/// Each later try waits until the clearance has halved.
#[inline(always)]
fn capture_entry_clearance(disk_inner: f32, spin: f32) -> f32 {
    disk_inner - 0.05 - (1.0 + sqrt((1.0 - spin * spin).max(0.0)))
}

/// Most pieces of [horizon, r] on which the early-capture guard bounds the radial
/// potential. It tries 1, 2, 4 and then 8 equal pieces, so a ray far from a turning
/// point pays for one.
const CAPTURE_PIECES: u32 = 8;

/// Relative margin the fast capture estimate demands before the interval certificate.
const CAPTURE_MARGIN: f64 = 1.0e-3;

/// Lower bound on R(s) = (s^2 + A)^2 - Delta(s) K, with A = a^2 - a lambda, for
/// |s - c| <= w and c >= 0, from its exact Taylor expansion about c: the larger of
/// the two bounds of `null_radial_positive_near` (KerrCapture.lean).
#[inline(always)]
fn radial_piece_bound(c: f64, w: f64, aa: f64, k: f64, a2: f64) -> f64 {
    let p = c * c + aa;
    let r0 = p * p - (c * c - 2.0 * c + a2) * k;
    let r1 = 4.0 * c * p - (2.0 * c - 2.0) * k;
    let h = 6.0 * c * c + 2.0 * aa - k;
    let low = r0 - 4.0 * c * w * w * w;
    let linear = low - r1.abs() * w + h.min(0.0) * w * w;
    if h > 0.0 { linear.max(low - r1 * r1 / (4.0 * h)) } else { linear }
}

/// Whether `radial_piece_bound` exceeds `floor` on each of `n` equal pieces of [lo, hi].
#[inline(always)]
fn radial_pieces_exceed(lo: f64, hi: f64, n: u32, aa: f64, k: f64, a2: f64, floor: f64) -> bool {
    let width = (hi - lo) / f64::from(n);
    let mut j = 0u32;
    while j < n {
        let c = lo + (f64::from(j) + 0.5) * width;
        if !(radial_piece_bound(c, 0.5 * width, aa, k, a2) > floor) {
            return false;
        }
        j += 1;
    }
    true
}

/// Whether `radial_piece_certified` holds on each of `n` pieces of [lo, hi]. The
/// pieces share their knots, so they cover [lo, hi].
#[inline(always)]
fn radial_pieces_certified(lo: f64, hi: f64, n: u32, aa: Bound, k: Bound, a2: Bound) -> bool {
    let mut s0 = lo;
    let mut j = 1u32;
    while j <= n {
        let s1 = if j == n { hi } else { lo + (hi - lo) * (f64::from(j) / f64::from(n)) };
        if !radial_piece_certified(s0, s1, aa, k, a2) {
            return false;
        }
        s0 = s1;
        j += 1;
    }
    true
}

/// Interval twin of `radial_piece_bound` on the piece [s0, s1]: whether either bound
/// of `null_radial_positive_near` is certainly positive there.
#[inline(always)]
fn radial_piece_certified(s0: f64, s1: f64, aa: Bound, k: Bound, a2: Bound) -> bool {
    let half = Bound::point(0.5);
    let two = Bound::point(2.0);
    let four = Bound::point(4.0);
    let c = Bound::point(s0).add(Bound::point(s1)).mul(half);
    let w = Bound::point(s1).sub(Bound::point(s0)).mul(half);
    let c2 = c.sq();
    let p = c2.add(aa);
    let r0 = p.sq().sub(c2.sub(two.mul(c)).add(a2).mul(k));
    let r1 = four.mul(c).mul(p).sub(two.mul(c).sub(two).mul(k));
    let h = Bound::point(6.0).mul(c2).add(two.mul(aa)).sub(k);
    let w2 = w.sq();
    let low = r0.sub(four.mul(c).mul(w2.mul(w)));
    let linear = low.sub(r1.abs().mul(w)).add(h.min_zero().mul(w2));
    linear.lo > 0.0 || (h.lo > 0.0 && four.mul(h).mul(low).sub(r1.sq()).lo > 0.0)
}

#[inline(always)]
/// Squared radius of a sphere enclosing the disk and the hole, at least `floor`.
fn vacuum_radius_sq(objects: &Objects, disk: &Disk, floor: f32) -> f32 {
    let body = objects.pos_radius[0];
    if objects.num_objects != 1 || disk.binary_enabled != 0 || objects.mass[0].x != 1.0
        || body.x != 0.0 || body.y != 0.0 || body.z != 0.0
    {
        return f32::INFINITY;
    }
    // The projected Kerr disk radius obeys rho² <= r_disk² + spin².
    let radius_sq = disk.r2 * disk.r2 + disk.spin * disk.spin;
    let aspect = if disk.model == 1 || disk.model == 2 {
        disk.h_thin.max(disk.h_hot)
    } else {
        disk.h_thin
    };
    let warp = if disk.model == 3 { 1.01 * disk.r2 } else { 0.0 };
    let height = 4.0 * (aspect * disk.r2).max(1.0e-4) + warp;
    (1.02 * (radius_sq + height * height)).max(body.w * body.w).max(floor * floor)
}

#[inline(always)]
fn far_field_distance(pos: Vec3, velocity: Vec3, speed: f32, vacuum_sq: f32) -> f32 {
    let radius_sq = pos.dot(pos);
    if radius_sq <= vacuum_sq {
        return 0.0;
    }
    let radius = sqrt(radius_sq);
    if pos.dot(velocity) <= 0.95 * radius * speed {
        return 0.0;
    }
    // Return to the ordinary cap before the sampling sphere.
    (0.28 * radius).min(192.0).min((ESCAPE_R - 64.0 - radius).max(0.0))
}

#[inline(always)]
fn supports_early_capture(objects: &Objects, disk: &Disk) -> bool {
    let position = objects.pos_radius[0];
    let spin = objects.spin[0];
    let color = objects.color[0];
    objects.num_objects == 1
        && disk.binary_enabled == 0
        && objects.mass[0].x == 1.0
        && position.x == 0.0 && position.y == 0.0 && position.z == 0.0
        && color.x == 0.0 && color.y == 0.0 && color.z == 0.0
        && spin.x == 0.0 && spin.z == 0.0 && spin.y == disk.spin
        && disk.spin.abs() <= 0.995
}

/// The next binary64 value above `x`; NaN and +inf are returned unchanged.
#[inline(always)]
fn ulp_up(x: f64) -> f64 {
    if !(x < f64::INFINITY) {
        x
    } else if x == 0.0 {
        f64::from_bits(1)
    } else if x > 0.0 {
        f64::from_bits(x.to_bits() + 1)
    } else {
        f64::from_bits(x.to_bits() - 1)
    }
}

#[inline(always)]
fn ulp_down(x: f64) -> f64 {
    -ulp_up(-x)
}

/// Closed binary64 interval for the early-capture guard. Each operation rounds to
/// nearest with an explicit `_rn` intrinsic, so nothing is contracted into an FMA,
/// then steps one ulp outward. IEEE 754 round-to-nearest is within half an ulp, so
/// the result encloses the exact real value. `src/certified/capture.rs` repeats the
/// guard with exact-dyadic-checked intervals on the CPU.
#[derive(Clone, Copy)]
struct Bound {
    lo: f64,
    hi: f64,
}

impl Bound {
    #[inline(always)]
    fn point(x: f64) -> Self {
        Bound { lo: x, hi: x }
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Bound {
            lo: ulp_down(cuda_device::float::add_rn_f64(self.lo, o.lo)),
            hi: ulp_up(cuda_device::float::add_rn_f64(self.hi, o.hi)),
        }
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self.add(Bound { lo: -o.hi, hi: -o.lo })
    }

    #[inline(always)]
    fn hull(p: [f64; 4]) -> Self {
        Bound {
            lo: ulp_down(p[0].min(p[1]).min(p[2].min(p[3]))),
            hi: ulp_up(p[0].max(p[1]).max(p[2].max(p[3]))),
        }
    }

    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        use cuda_device::float::mul_rn_f64 as m;
        Self::hull([m(self.lo, o.lo), m(self.lo, o.hi), m(self.hi, o.lo), m(self.hi, o.hi)])
    }

    /// Requires a divisor that excludes zero; the guard checks that first.
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        use cuda_device::float::div_rn_f64 as d;
        // n / d = (-n) / (-d), so take a positive divisor; then two quotients suffice.
        let (n, o) = if o.lo > 0.0 { (self, o) } else { (Bound { lo: -self.hi, hi: -self.lo }, Bound { lo: -o.hi, hi: -o.lo }) };
        let lo = if n.lo >= 0.0 { d(n.lo, o.hi) } else { d(n.lo, o.lo) };
        let hi = if n.hi >= 0.0 { d(n.hi, o.lo) } else { d(n.hi, o.hi) };
        Bound { lo: ulp_down(lo), hi: ulp_up(hi) }
    }

    #[inline(always)]
    fn sq(self) -> Self {
        let a = cuda_device::float::mul_rn_f64(self.lo, self.lo);
        let b = cuda_device::float::mul_rn_f64(self.hi, self.hi);
        if self.lo >= 0.0 {
            Bound { lo: ulp_down(a).max(0.0), hi: ulp_up(b) }
        } else if self.hi <= 0.0 {
            Bound { lo: ulp_down(b).max(0.0), hi: ulp_up(a) }
        } else {
            Bound { lo: 0.0, hi: ulp_up(a.max(b)) }
        }
    }

    /// Exact: no rounding.
    #[inline(always)]
    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            Bound { lo: -self.hi, hi: -self.lo }
        } else {
            Bound { lo: 0.0, hi: (-self.lo).max(self.hi) }
        }
    }

    /// min(x, 0); exact.
    #[inline(always)]
    fn min_zero(self) -> Self {
        Bound { lo: self.lo.min(0.0), hi: self.hi.min(0.0) }
    }

    /// For an argument whose exact value is nonnegative.
    #[inline(always)]
    fn sqrt(self) -> Self {
        Bound {
            lo: ulp_down(cuda_device::float::sqrt_rn_f64(self.lo.max(0.0))).max(0.0),
            hi: ulp_up(cuda_device::float::sqrt_rn_f64(self.hi.max(0.0))),
        }
    }
}

// Kept out of line: inlined into the render loop it costs about 0.8 ms per frame.
#[cuda_device::device]
#[inline(never)]
fn inward_kerr_capture(ray: Ray, velocity: Vec3, spin: f32, disk_inner: f32) -> bool {
    // Fast binary64 estimate with margins; a ray it accepts must then pass the interval
    // certificate, which runs once per captured ray (f64 is slow on consumer GPUs).
    let a = f64::from(spin);
    let a2 = a * a;
    let horizon = 1.0 + cuda_device::float::sqrt_rn_f64(1.0 - a2);
    let x = f64::from(ray.pos.x);
    let y = f64::from(ray.pos.y);
    let z = f64::from(ray.pos.z);
    let rho2 = x * x + z * z;
    let q = rho2 + y * y - a2;
    let r2 = 0.5 * (q + cuda_device::float::sqrt_rn_f64(q * q + 4.0 * a2 * y * y));
    let r = cuda_device::float::sqrt_rn_f64(r2);
    // The projected disk radius is at most the Kerr radius. Keep a gap from the emissivity cutoff.
    if !(r > horizon && r + 0.05 < f64::from(disk_inner) && ray.p.x > 1.0e-5) {
        return false;
    }

    let sine = cuda_device::float::sqrt_rn_f64(rho2 / (r2 + a2));
    if !(sine > 0.1) {
        return false;
    }
    let cosine = y / r;
    let energy = -f64::from(ray.p.x);
    let px = f64::from(ray.p.y);
    let py = f64::from(ray.p.z);
    let pz = f64::from(ray.p.w);
    let lambda = (z * px - x * pz) / energy;
    // At fixed Kerr radius, the Kerr-Schild to Boyer-Lindquist shifts are constant.
    let polar = ((cosine / sine) * (x * px + z * pz) - r * sine * py) / energy;
    let azimuthal = lambda / sine - a * sine;
    let carter = polar * polar + azimuthal * azimuthal;
    let sigma_dr = r
        * (x * f64::from(velocity.x) + (1.0 + a2 / r2) * y * f64::from(velocity.y)
            + z * f64::from(velocity.z)) / energy.abs();
    let aa = a2 - a * lambda;
    let here_p = r2 + aa;
    let barrier = (r - horizon) * (r + horizon - 2.0) * carter;
    let scale = 1.0 + here_p * here_p + barrier;
    let radial = here_p * here_p - barrier;
    // Require a consistent inward tangent, then a positive lower bound on R on each
    // piece of [horizon, r].
    if !(sigma_dr < -0.05 * r2 && (sigma_dr * sigma_dr - radial).abs() < 0.004 * scale) {
        return false;
    }
    let mut pieces = 1u32;
    while !radial_pieces_exceed(horizon, r, pieces, aa, carter, a2, CAPTURE_MARGIN * scale) {
        if pieces == CAPTURE_PIECES {
            return false;
        }
        pieces *= 2;
    }
    kerr_capture_certified(ray, spin, disk_inner)
}

/// Gauss–Legendre nodes and weights on [-1, 1], positive half, for the vacuum legs.
const LEG_GL_NODES: [f64; 4] = [
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const LEG_GL_WEIGHTS: [f64; 4] = [
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];
const LEG_POLAR_STEPS: u32 = 16;
const LEG_RADIAL_FLOOR: f64 = 0.5;
const LEG_POLAR_FLOOR: f64 = 1.0e-6;
const LEG_INNER_MIN: f64 = 12.0;
const LEG_BAND_MARGIN: f32 = 2.0;


/// sin x and cos x in binary64 for |x| up to about 1e9 (`separated::sin_cos`).
#[inline(always)]
fn sin_cos_f64(x: f64) -> (f64, f64) {
    const PIO2_LO: f64 = 6.123_233_995_736_766e-17;
    let k = (x * core::f64::consts::FRAC_2_PI + if x >= 0.0 { 0.5 } else { -0.5 }) as i64;
    let kf = k as f64;
    let r = (x - kf * core::f64::consts::FRAC_PI_2) - kf * PIO2_LO;
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0
                                        + r2 / 355_687_428_096_000.0))))))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0
                                + r2 * (-1.0 / 87_178_291_200.0
                                    + r2 / 20_922_789_888_000.0)))))));
    match k & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[derive(Clone, Copy)]
struct LegEnd {
    ok: bool,
    /// Reached `ESCAPE_R` going out, rather than the inner sphere going in or the band.
    escaped: bool,
    /// Angle swept by the polar direction.
    arc: f32,
    pos: Vec3,
    p: Vec4,
}

#[inline(always)]
fn det3_f64(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The radial integrands at piece coordinate x (`separated::escape::radial_rate`):
/// x = u, or with `substituted` x = t and u = u1 - t². Returns u, dτ/dx and the
/// quantity that must stay above `LEG_RADIAL_FLOOR`.
#[inline(always)]
fn leg_radial_rate(x: f32, substituted: bool, u1: f32, q: [f32; 4], f: [f32; 3]) -> (f32, f32, f32) {
    if substituted {
        let u = u1 - x * x;
        let g = -(q[0] + u * (q[1] + u * (q[2] + u * q[3])));
        (u, 2.0 / sqrt(g), g * u1)
    } else {
        let fu = 1.0 + x * x * (f[0] + x * (f[1] + x * f[2]));
        (x, 1.0 / sqrt(fu), fu)
    }
}

/// Mino time and ∫ a(2r - aλ)/Δ dτ over piece coordinates `from` to `to`
/// (`separated::escape::piece_sum`).
#[inline(always)]
fn leg_piece_sum(
    from: f64,
    to: f64,
    substituted: bool,
    u1: f32,
    q: [f32; 4],
    f: [f32; 3],
    a: f32,
    lambda: f32,
) -> (bool, f64, f64) {
    let (mid, half) = (0.5 * (to + from), 0.5 * (to - from).abs());
    let (mid32, half32) = (mid as f32, half as f32);
    let (mut mino, mut phi, mut floor) = (0.0_f32, 0.0_f32, 1.0_f32);
    let mut i = 0;
    while i < 8 {
        let node = LEG_GL_NODES[i / 2] as f32;
        let x = mid32 + if i % 2 == 0 { -1.0 } else { 1.0 } * half32 * node;
        let (u, rate, size) = leg_radial_rate(x, substituted, u1, q, f);
        floor = floor.min(size);
        let w = LEG_GL_WEIGHTS[i / 2] as f32 * rate;
        mino += w;
        phi += w * a * u * (2.0 - a * lambda * u) / (1.0 - 2.0 * u + a * a * u * u);
        i += 1;
    }
    (f64::from(floor) > LEG_RADIAL_FLOOR, f64::from(mino) * half, f64::from(phi) * half)
}

/// Mino time until |cos θ| first falls to `band` (`separated::escape::band_time`);
/// negative where that function returns `None`.
#[inline(always)]
fn leg_band_time(cos: f64, rate: f64, band: f64, a2: f64, lambda: f64, eta: f64) -> f64 {
    use cuda_device::float::sqrt_rn_f64 as sqrt64;
    let beta = eta + lambda * lambda - a2;
    if !(eta > 0.0) {
        let root = sqrt64(beta * beta + 4.0 * a2 * eta);
        let low = -2.0 * eta / (root - beta);
        return if low >= band * band { f64::INFINITY } else { -1.0 };
    }
    let up = 2.0 * eta / (beta + sqrt64(beta * beta + 4.0 * a2 * eta));
    let top = sqrt64(up);
    let start = cos.abs().min(top);
    if !(start > band) {
        return -1.0;
    }
    // The elliptic form F(φ, k) / √D of `band_time`, with sin φ, cos φ and Δ in binary64.
    let (scale, d) = (eta / up, eta / up + a2 * up);
    let k2 = a2 * up / d;
    let (s1, c1, d1) = (sqrt64((top - band) * (top + band)) / top, band / top, sqrt64((scale + a2 * band * band) / d));
    let (s2, c2, d2) = (sqrt64((top - start) * (top + start)) / top, start / top, sqrt64((scale + a2 * start * start) / d));
    let elliptic = if cos * rate <= 0.0 {
        // Toward the equator: F(φ_band) - F(φ_start) = F(ψ) by the addition theorem.
        let s = (s1 * c2 * d2 - s2 * c1 * d1) / (1.0 - k2 * s1 * s1 * s2 * s2);
        let cos2 = ((1.0 - s) * (1.0 + s)).max(0.0);
        f64::from(s as f32 * leg_rf(cos2 as f32, (1.0 - k2 * s * s) as f32))
    } else {
        // Out to μ₊ and back.
        f64::from(s2 as f32 * leg_rf((c2 * c2) as f32, (d2 * d2) as f32))
            + f64::from(s1 as f32 * leg_rf((c1 * c1) as f32, (d1 * d1) as f32))
    };
    elliptic / sqrt64(d)
}

/// Duplication steps of `leg_rf` (`separated::escape::RF_STEPS`).
const LEG_RF_STEPS: i32 = 5;

/// Carlson's R_F(x, y, 1) for x, y in (0, 1] (`separated::escape::rf32`).
#[inline(always)]
fn leg_rf(x: f32, y: f32) -> f32 {
    let a0 = (x + y + 1.0) / 3.0;
    let (mut x_n, mut y_n, mut z_n, mut a) = (x, y, 1.0_f32, a0);
    let mut scale = 1.0_f32;
    let mut i = 0;
    while i < LEG_RF_STEPS {
        let (sx, sy, sz) = (sqrt(x_n), sqrt(y_n), sqrt(z_n));
        let lambda = sx * sy + sy * sz + sz * sx;
        a = 0.25 * (a + lambda);
        x_n = 0.25 * (x_n + lambda);
        y_n = 0.25 * (y_n + lambda);
        z_n = 0.25 * (z_n + lambda);
        scale *= 0.25;
        i += 1;
    }
    let dx = (a0 - x) * scale / a;
    let dy = (a0 - y) * scale / a;
    let dz = -dx - dy;
    let e2 = dx * dy - dz * dz;
    let e3 = dx * dy * dz;
    (1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0) / sqrt(a)
}

/// The polar perturbation's rates (`separated::escape::vacuum_leg`): with
/// n = (n0 + da) c + (dn0 + db) s, F = a² (n_z ẑ - (2 n_z² - n_z0²) n), the rates of
/// da and db are -F s and F c.
#[inline(always)]
fn leg_polar_rates(
    da: [f32; 3],
    db: [f32; 3],
    c: f32,
    s: f32,
    n0: [f32; 3],
    dn0: [f32; 3],
    a2: f32,
    nz0_2: f32,
) -> ([f32; 3], [f32; 3]) {
    let n = [
        (n0[0] + da[0]) * c + (dn0[0] + db[0]) * s,
        (n0[1] + da[1]) * c + (dn0[1] + db[1]) * s,
        (n0[2] + da[2]) * c + (dn0[2] + db[2]) * s,
    ];
    let k = a2 * (2.0 * n[2] * n[2] - nz0_2);
    let force = [-k * n[0], -k * n[1], a2 * n[2] - k * n[2]];
    (
        [-force[0] * s, -force[1] * s, -force[2] * s],
        [force[0] * c, force[1] * c, force[2] * c],
    )
}

#[inline(always)]
fn vacuum_leg<const BAND: bool>(ray: Ray, spin: f32, inner: f32, band: f32) -> LegEnd {
    use cuda_device::float::sqrt_rn_f64 as sqrt64;
    let fail = LegEnd { ok: false, escaped: false, arc: 0.0, pos: ray.pos, p: ray.p };
    let target = ESCAPE_R as f64;
    let inner = f64::from(inner);
    let a = f64::from(spin);
    let a2 = a * a;
    let (x, y, z) = (f64::from(ray.pos.x), f64::from(ray.pos.y), f64::from(ray.pos.z));
    let (big_x, big_y, big_z) = (z, x, y);
    let (p_x, p_y, p_z) = (f64::from(ray.p.w), f64::from(ray.p.y), f64::from(ray.p.z));
    let rho2 = big_x * big_x + big_y * big_y;
    let q = rho2 + big_z * big_z - a2;
    let r2 = 0.5 * (q + sqrt64(q * q + 4.0 * a2 * big_z * big_z));
    let r = sqrt64(r2);
    let cos = big_z / r;
    let sin2 = rho2 / (r2 + a2);
    if !(inner >= LEG_INNER_MIN && inner < r && r < target && sin2 > LEG_POLAR_FLOOR && a2 < 1.0) {
        return fail;
    }
    let sin = sqrt64(sin2);
    let norm = 1.0 / ((r2 + a2) * sin);
    let (cp, sp) = ((big_x * r + big_y * a) * norm, (big_y * r - big_x * a) * norm);
    let p_r = sin * (cp * p_x + sp * p_y) + cos * p_z;
    let p_theta = cos / sin * (big_x * p_x + big_y * p_y) - r * sin * p_z;
    let energy = -f64::from(ray.p.x);
    let angular = z * f64::from(ray.p.y) - x * f64::from(ray.p.w);
    let carter = p_theta * p_theta + cos * cos * (angular * angular / sin2 - a2 * energy * energy);
    let lambda = angular / energy;
    let eta = carter / (energy * energy);
    let e_abs = energy.abs();
    let delta = r2 - 2.0 * r + a2;
    let outward = p_r - (2.0 * r * energy - a * angular) / delta > 0.0;

    let (fa, fb, fc) = (a2 - eta - lambda * lambda, 2.0 * (eta + (lambda - a) * (lambda - a)), -a2 * eta);
    let (u_sky, u_start, u_inner) = (1.0 / target, 1.0 / r, 1.0 / inner);
    let f_inner = 1.0 + u_inner * u_inner * (fa + u_inner * (fb + u_inner * fc));
    let turning = !outward && !(f_inner > 0.0);
    let escaped = outward || turning;
    let hi = if outward { u_start } else { u_inner };
    let f_hi = 1.0 + hi * hi * (fa + hi * (fb + hi * fc));
    let substituted = turning || !(f_hi > LEG_RADIAL_FLOOR);
    let mut u1 = 0.0_f64;
    let mut q32 = [0.0_f32; 4];
    if substituted {
        let start = if turning { u_start } else { hi };
        let (fa32, fb32, fc32) = (fa as f32, fb as f32, fc as f32);
        let mut v = (1.0 / sqrt64((-fa).max(1.0e-30))).max(start) as f32;
        let mut k = 0;
        while k < 8 {
            let value = 1.0 + v * v * (fa32 + v * (fb32 + v * fc32));
            let slope = v * (2.0 * fa32 + v * (3.0 * fb32 + 4.0 * fc32 * v));
            v -= value / slope;
            k += 1;
        }
        u1 = f64::from(v);
        let mut k = 0;
        let mut f_u1 = 0.0;
        while k < 3 {
            f_u1 = 1.0 + u1 * u1 * (fa + u1 * (fb + u1 * fc));
            if k < 2 {
                u1 -= f_u1 / (u1 * (2.0 * fa + u1 * (3.0 * fb + 4.0 * fc * u1)));
            }
            k += 1;
        }
        let bracket = if turning { u_start <= u1 && u1 <= u_inner } else { hi < u1 };
        if !(bracket && f_u1.abs() < 1.0e-12) {
            return fail;
        }
        let q3 = fc;
        let q2 = fb + u1 * q3;
        let q1 = fa + u1 * q2;
        let q0 = u1 * q1;
        q32 = [q0 as f32, q1 as f32, q2 as f32, q3 as f32];
    }
    let f32s = [fa as f32, fb as f32, fc as f32];
    let (a32, lambda32, u1_32) = (a as f32, lambda as f32, u1 as f32);
    let coordinate = |u: f64| if substituted { sqrt64((u1 - u).max(0.0)) } else { u };
    // One piece, or in to the turning point (t = 0) and back out to the sky; scalars,
    // not arrays, which would go to local memory.
    let first_from = coordinate(u_start);
    let first_to = if turning { 0.0 } else { coordinate(if outward { u_sky } else { u_inner }) };
    let (ok, first_time, first_phi) =
        leg_piece_sum(first_from, first_to, substituted, u1_32, q32, f32s, a32, lambda32);
    if !ok {
        return fail;
    }
    let second_to = if turning { coordinate(u_sky) } else { 0.0 };
    let (mut second_time, mut second_phi) = (0.0, 0.0);
    if turning {
        let (ok, time, phi) = leg_piece_sum(0.0, second_to, substituted, u1_32, q32, f32s, a32, lambda32);
        if !ok {
            return fail;
        }
        (second_time, second_phi) = (time, phi);
    }
    let theta_rate = p_theta / e_abs;
    let band = f64::from(band);
    let polar = if BAND && band > 0.0 {
        leg_band_time(cos, -sin * theta_rate, band, a2, lambda, eta)
    } else {
        f64::INFINITY
    };
    if !(polar >= 0.0) {
        return fail;
    }
    let mut mino = first_time + second_time;
    let mut phi_radial = first_phi + second_phi;
    let mut u_end = if escaped { u_sky } else { u_inner };
    let mut outgoing_end = escaped;
    let mut at_band = false;
    if BAND && polar < mino {
        // The band comes first: Newton's method on the partial sums for the piece
        // coordinate where the Mino time is `polar`.
        let second = turning && polar > first_time;
        let (from, to) = if second { (0.0, second_to) } else { (first_from, first_to) };
        let wanted = polar - if second { first_time } else { 0.0 };
        let direction = if to > from { 1.0 } else { -1.0 };
        let mut x = from + (to - from) * (wanted / if second { second_time } else { first_time });
        let mut iteration = 0;
        while iteration < 4 {
            let (ok, time, _) = leg_piece_sum(from, x, substituted, u1_32, q32, f32s, a32, lambda32);
            if !ok {
                return fail;
            }
            let (_, rate, _) = leg_radial_rate(x as f32, substituted, u1_32, q32, f32s);
            x = (x - direction * (time - wanted) / f64::from(rate)).clamp(from.min(to), from.max(to));
            iteration += 1;
        }
        let (ok, _, phi) = leg_piece_sum(from, x, substituted, u1_32, q32, f32s, a32, lambda32);
        if !ok {
            return fail;
        }
        at_band = true;
        mino = polar;
        phi_radial = if second { first_phi } else { 0.0 } + phi;
        u_end = if substituted { u1 - x * x } else { x };
        outgoing_end = second || (outward && !turning);
    }
    let (mid, half) = ((0.5 * (u_start + u_end)) as f32, (0.5 * (u_start - u_end)) as f32);
    let mut ks_shift = 0.0_f32;
    let mut i = 0;
    while i < 8 {
        let u = mid + if i % 2 == 0 { -1.0 } else { 1.0 } * half * LEG_GL_NODES[i / 2] as f32;
        ks_shift += LEG_GL_WEIGHTS[i / 2] as f32 * a32 / (1.0 - 2.0 * u + (a2 as f32) * u * u);
        i += 1;
    }
    let ks_shift = f64::from(ks_shift * half);

    let n0 = [sin, 0.0, cos];
    let dn0 = [cos * theta_rate, angular / (e_abs * sin), -sin * theta_rate];
    let omega = sqrt64(dn0[0] * dn0[0] + dn0[1] * dn0[1] + dn0[2] * dn0[2]).max(1.0e-30);
    let h = mino / LEG_POLAR_STEPS as f64;
    // The stage phases advance in binary64; a binary32 recurrence drifts up to 4.5e-6 rad.
    let (step_s, step_c) = sin_cos_f64(0.5 * omega * h);
    let step_s = step_s / omega;
    let omega2 = omega * omega;
    let (a2_32, nz0_2) = (a2 as f32, (cos * cos) as f32);
    let n0_32 = [n0[0] as f32, n0[1] as f32, n0[2] as f32];
    let dn0_32 = [dn0[0] as f32, dn0[1] as f32, dn0[2] as f32];
    let h32 = h as f32;
    let mut da = [0.0_f32; 3];
    let mut db = [0.0_f32; 3];
    let (mut c0, mut s0) = (1.0_f64, 0.0_f64);
    let mut step = 0;
    while step < LEG_POLAR_STEPS {
        let (c1, s1) = (c0 * step_c - omega2 * s0 * step_s, s0 * step_c + c0 * step_s);
        let (c2, s2) = (c1 * step_c - omega2 * s1 * step_s, s1 * step_c + c1 * step_s);
        let (ka1, kb1) = leg_polar_rates(da, db, c0 as f32, s0 as f32, n0_32, dn0_32, a2_32, nz0_2);
        let (ka2, kb2) = leg_polar_rates(
            [da[0] + 0.5 * h32 * ka1[0], da[1] + 0.5 * h32 * ka1[1], da[2] + 0.5 * h32 * ka1[2]],
            [db[0] + 0.5 * h32 * kb1[0], db[1] + 0.5 * h32 * kb1[1], db[2] + 0.5 * h32 * kb1[2]],
            c1 as f32, s1 as f32, n0_32, dn0_32, a2_32, nz0_2,
        );
        let (ka3, kb3) = leg_polar_rates(
            [da[0] + 0.5 * h32 * ka2[0], da[1] + 0.5 * h32 * ka2[1], da[2] + 0.5 * h32 * ka2[2]],
            [db[0] + 0.5 * h32 * kb2[0], db[1] + 0.5 * h32 * kb2[1], db[2] + 0.5 * h32 * kb2[2]],
            c1 as f32, s1 as f32, n0_32, dn0_32, a2_32, nz0_2,
        );
        let (ka4, kb4) = leg_polar_rates(
            [da[0] + h32 * ka3[0], da[1] + h32 * ka3[1], da[2] + h32 * ka3[2]],
            [db[0] + h32 * kb3[0], db[1] + h32 * kb3[1], db[2] + h32 * kb3[2]],
            c2 as f32, s2 as f32, n0_32, dn0_32, a2_32, nz0_2,
        );
        let mut j = 0;
        while j < 3 {
            da[j] += h32 / 6.0 * (ka1[j] + 2.0 * ka2[j] + 2.0 * ka3[j] + ka4[j]);
            db[j] += h32 / 6.0 * (kb1[j] + 2.0 * kb2[j] + 2.0 * kb3[j] + kb4[j]);
            j += 1;
        }
        c0 = c2;
        s0 = s2;
        step += 1;
    }
    let arc = omega * mino;
    let (big_s, big_c) = sin_cos_f64(arc);
    let (s_end, w_s) = (big_s / omega, omega * big_s);
    let mut n = [0.0_f64; 3];
    let mut dn = [0.0_f64; 3];
    let mut j = 0;
    while j < 3 {
        let (base, rate) = (n0[j] + f64::from(da[j]), dn0[j] + f64::from(db[j]));
        n[j] = base * big_c + rate * s_end;
        dn[j] = -base * w_s + rate * big_c;
        j += 1;
    }
    let length = sqrt64(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    let c = n[2] / length;
    let rho = sqrt64(n[0] * n[0] + n[1] * n[1]);
    let sin = rho / length;
    // At the band, the polar sums and the RK4 motion must agree.
    if !(sin * sin > LEG_POLAR_FLOOR && (!at_band || (c.abs() - band).abs() < 1.0e-5)) {
        return fail;
    }
    let sign_e = if energy < 0.0 { -1.0 } else { 1.0 };
    let (sd, cd) = sin_cos_f64(sign_e * phi_radial + ks_shift);
    let (cp, sp) = (cp * cd - sp * sd, sp * cd + cp * sd);
    let (cpsi, spsi) = (n[0] / rho, n[1] / rho);
    let (cp, sp) = (cp * cpsi - sp * spsi, sp * cpsi + cp * spsi);

    let r = 1.0 / u_end;
    let v = dn[2] / length;
    let delta = r * r - 2.0 * r + a2;
    let f_end = 1.0 + u_end * u_end * (fa + u_end * (fb + u_end * fc));
    let radial = r * r * r * r * f_end.max(0.0);
    let p_theta = -e_abs * v / sin;
    let sign_r = if outgoing_end { 1.0 } else { -1.0 };
    let p_r = (sign_r * e_abs * sqrt64(radial) + 2.0 * r * energy - a * angular) / delta;
    let big_x = (r * cp - a * sp) * sin;
    let big_y = (r * sp + a * cp) * sin;
    let big_z = r * c;
    let j = [
        [cp * sin, sp * sin, c],
        [(r * cp - a * sp) * c, (r * sp + a * cp) * c, -r * sin],
        [-(r * sp + a * cp) * sin, (r * cp - a * sp) * sin, 0.0],
    ];
    let inv_det = 1.0 / det3_f64(j);
    let solve = |col: usize| {
        let mut m = j;
        m[0][col] = p_r;
        m[1][col] = p_theta;
        m[2][col] = angular;
        det3_f64(m) * inv_det
    };
    let (p_x, p_y, p_z) = (solve(0), solve(1), solve(2));
    LegEnd {
        ok: true,
        escaped: escaped && !at_band,
        arc: arc as f32,
        pos: vec3(big_y as f32, big_z as f32, big_x as f32),
        p: vec4(-energy as f32, p_y as f32, p_z as f32, p_x as f32),
    }
}

/// Analytic vacuum leg (checklist P1.8): from a single-hole state outside the sphere of
/// radius `inner` and, when `band` > 0, outside the polar band |cos θ| <= `band`, the
/// state where the separated solution first reaches Kerr–Schild radius `ESCAPE_R`
/// going out, `inner` going in, or the band, with only square roots. A line-for-line twin of `separated::vacuum_leg`, which is tested
/// against the binary64 reference; `ok` is false where its guards fail. Kept out of
/// line: it runs at most a few times per ray. Production kernels take only the legs
/// outside the sphere; `analytic_band_leg` is compiled into the experiment kernels.
#[cuda_device::device]
#[inline(never)]
fn analytic_vacuum_leg(ray: Ray, spin: f32, inner: f32) -> LegEnd {
    vacuum_leg::<false>(ray, spin, inner, 0.0)
}

#[cuda_device::device]
#[inline(never)]
fn analytic_band_leg(ray: Ray, spin: f32, inner: f32, band: f32) -> LegEnd {
    vacuum_leg::<true>(ray, spin, inner, band)
}

/// The capture guard's hypotheses for the exact real values of the stored binary32
/// state, in interval binary64: r between the horizon and `disk_inner`, a positive
/// radial potential on every piece of [horizon, r] (`null_radial_positive_near` in
/// KerrCapture.lean, on pieces that cover [horizon.lo, r.hi]) and an inward tangent
/// computed from the state's own momentum. Mirrors
/// `black_hole::certified::capture_certified`. Finite f32 inputs, with p_t > 1e-5,
/// sine > 0.1 and r > 1 before their divisions, keep every intermediate below 1e300,
/// so no endpoint overflows.
#[cuda_device::device]
fn kerr_capture_certified(ray: Ray, spin: f32, disk_inner: f32) -> bool {
    let finite = |v: f32| v.abs() < f32::INFINITY;
    if !(finite(ray.pos.x) && finite(ray.pos.y) && finite(ray.pos.z)
        && finite(ray.p.y) && finite(ray.p.z) && finite(ray.p.w) && finite(disk_inner)
        && ray.p.x < f32::INFINITY && ray.p.x > 1.0e-5)
    {
        return false;
    }
    let point = |v: f32| Bound::point(f64::from(v));
    let one = Bound::point(1.0);
    let a = point(spin);
    let a2 = a.sq();
    let horizon = one.add(one.sub(a2).sqrt());
    let (x, y, z) = (point(ray.pos.x), point(ray.pos.y), point(ray.pos.z));
    let rho2 = x.sq().add(z.sq());
    let y2 = y.sq();
    let q = rho2.add(y2).sub(a2);
    let r2 = q.add(q.sq().add(Bound::point(4.0).mul(a2).mul(y2)).sqrt()).mul(Bound::point(0.5));
    let r = r2.sqrt();
    if !(r.lo > horizon.hi && r.hi < f64::from(disk_inner)) {
        return false;
    }
    let r2a2 = r2.add(a2);
    let sine = rho2.div(r2a2).sqrt();
    if !(sine.lo > 0.1) {
        return false;
    }
    // E = -p_t < 0 for the backward ray, and |E| = p_t.
    let pt = point(ray.p.x);
    let energy = Bound::point(-f64::from(ray.p.x));
    let (px, py, pz) = (point(ray.p.y), point(ray.p.z), point(ray.p.w));
    let lambda = z.mul(px).sub(x.mul(pz)).div(energy);
    let polar = y.div(r).div(sine).mul(x.mul(px).add(z.mul(pz))).sub(r.mul(sine).mul(py)).div(energy);
    let azimuthal = lambda.div(sine).sub(a.mul(sine));
    let carter = polar.sq().add(azimuthal.sq());
    let aa = a2.sub(a.mul(lambda));
    // Pieces that cover [horizon.lo, r.hi] contain [horizon, r].
    let mut pieces = 1u32;
    let mut covered = radial_pieces_certified(horizon.lo, r.hi, 1, aa, carter, a2);
    while !covered && pieces < CAPTURE_PIECES {
        pieces *= 2;
        covered = radial_pieces_certified(horizon.lo, r.hi, pieces, aa, carter, a2);
    }
    // Sigma dr/dlambda: g^-1 = eta - 2h l#l#^T with l# = (-1, l), exact for the null l of
    // add_kerr with spin along +y.
    let h = r.mul(r2).div(r2.sq().add(a.mul(y).sq()));
    let lx = r.mul(x).sub(a.mul(z)).div(r2a2);
    let ly = y.div(r);
    let lz = r.mul(z).add(a.mul(x)).div(r2a2);
    let k = Bound::point(2.0).mul(h).mul(lx.mul(px).add(ly.mul(py)).add(lz.mul(pz)).sub(pt));
    let (vx, vy, vz) = (px.sub(k.mul(lx)), py.sub(k.mul(ly)), pz.sub(k.mul(lz)));
    let sigma_dr =
        r.mul(x.mul(vx).add(one.add(a2.div(r2)).mul(y).mul(vy)).add(z.mul(vz))).div(pt);
    covered && sigma_dr.hi < 0.0
}
