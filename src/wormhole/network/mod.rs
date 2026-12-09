//! Wormhole networks: flat regions with removed balls whose boundary spheres are joined in
//! pairs by thin shells or by smooth, optionally rotating, collars. This module holds the editable scenes, their validation and the
//! GPU descriptor. The ray map is in `shared.rs`, which the CUDA kernels include verbatim,
//! and the independent binary64 reference is in `reference.rs`. See
//! `verification/network.md`. The shells need exotic matter (surface energy density
//! -1/(2πa)), and no stability or construction is claimed.

pub mod reference;
pub mod shared;

use std::fmt;

use reference::{Mat3, Vec3, add, cross3, dot, mul, norm, sub};
use shared::{ABI_VERSION, MAX_MARKERS, MAX_MOUTHS, MAX_REGIONS, Marker, Mouth, Network};

// SAFETY: `Mouth`, `Marker` and `Network` are `repr(C)` with only f32/u32 fields and no
// padding (112, 32 and 2832 bytes, checked in the tests), so every bit pattern is valid.
unsafe impl bytemuck::Zeroable for Mouth {}
unsafe impl bytemuck::Pod for Mouth {}
unsafe impl bytemuck::Zeroable for Marker {}
unsafe impl bytemuck::Pod for Marker {}
unsafe impl bytemuck::Zeroable for Network {}
unsafe impl bytemuck::Pod for Network {}

impl fmt::Debug for Network {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Network")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

/// Supported |coordinate| of a mouth centre or camera, in scene lengths.
pub const COORDINATE_LIMIT: f64 = 1000.0;
/// Supported throat radii a.
pub const RADIUS_RANGE: (f64, f64) = (0.05, 100.0);
/// Supported collar half-lengths L / a, besides L = 0 (a thin shell). The bounds keep the
/// fixed collar step, a fraction of min(a, L), within the step budget.
pub const LENGTH_RANGE: (f64, f64) = (0.25, 8.0);
/// Largest |j| of a rotating collar. |j| < 1/2 keeps |ω| R < 1: no ergoregion.
pub const SPIN_LIMIT: f64 = 0.45;
/// Required gap between two balls of one region, relative to the sum of their radii.
pub const SEPARATION: f64 = 1e-3;

/// One side of a pair: a ball of the pair's radius removed from `region`.
#[derive(Clone, Debug, PartialEq)]
pub struct End {
    pub region: usize,
    pub center: Vec3,
}

/// Two mouths joined by a collar of throat radius `radius` (a) and half-length `length`
/// (L): balls of radius r_join = a + 5L/8 are removed, and end 1's normals are those of
/// end 0 mapped by O = R diag(-1, 1, 1), where R turns by |rotation| radians about
/// rotation/|rotation|. det O = -1 by construction. L = 0 is a thin shell of radius a.
/// A collar may rotate with spin j about `axis` (end 0's exterior coordinates):
/// ω = 2 j a² (1 - (s/L)²)³ / R³.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub ends: [End; 2],
    pub radius: f64,
    pub length: f64,
    pub rotation: Vec3,
    pub spin: f64,
    pub axis: Vec3,
}

impl Pair {
    /// Radius of the removed balls, R(±L) = a + 5L/8.
    pub fn join_radius(&self) -> f64 {
        self.radius + 0.625 * self.length
    }

    /// (R, R') of the collar at s, continued past ±L by the flat exterior.
    pub fn collar_radius(&self, s: f64) -> (f64, f64) {
        let (a, l) = (self.radius, self.length);
        if s.abs() >= l {
            return (self.join_radius() + s.abs() - l, s.signum());
        }
        let x = s / l;
        let x2 = x * x;
        (a + l * x2 * (0.75 - 0.125 * x2), 0.5 * x * (3.0 - x2))
    }
}

/// Where the camera starts, looking along `forward` with `up` roughly upwards.
#[derive(Clone, Debug, PartialEq)]
pub struct Start {
    pub region: usize,
    pub position: Vec3,
    pub forward: Vec3,
}

/// An editable network description.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub name: &'static str,
    pub regions: usize,
    pub pairs: Vec<Pair>,
    pub start: Start,
}

#[derive(Clone, Debug, PartialEq)]
pub enum NetworkError {
    OutOfDomain(&'static str),
    /// Two balls of one region overlap or nearly touch: (region, mouth, mouth).
    Overlap(usize, usize, usize),
    /// The camera is inside a removed ball.
    CameraInside(usize),
}

impl fmt::Display for NetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfDomain(what) => write!(f, "{what} is outside the supported domain"),
            Self::Overlap(region, a, b) => {
                write!(f, "mouths {a} and {b} of region {region} overlap or touch")
            }
            Self::CameraInside(mouth) => write!(f, "the camera is inside mouth {mouth}"),
        }
    }
}

impl std::error::Error for NetworkError {}

/// A validated network: the scene, its mouths in GPU order (pair i is mouths 2i and
/// 2i + 1) with their binary64 maps, and the descriptor the GPU receives.
#[derive(Clone, Debug)]
pub struct Validated {
    pub scene: Scene,
    /// The binary64 map of each mouth to its partner's normals.
    pub maps: Vec<Mat3>,
    pub gpu: Network,
}

impl PartialEq for Validated {
    fn eq(&self, other: &Self) -> bool {
        self.scene == other.scene
    }
}

fn check(ok: bool, what: &'static str) -> Result<(), NetworkError> {
    if ok {
        Ok(())
    } else {
        Err(NetworkError::OutOfDomain(what))
    }
}

fn finite_within(v: Vec3, limit: f64) -> bool {
    v.iter().all(|x| x.is_finite() && x.abs() <= limit)
}

impl Scene {
    pub fn validate(&self) -> Result<Validated, NetworkError> {
        check((1..=MAX_REGIONS).contains(&self.regions), "region count")?;
        check(2 * self.pairs.len() <= MAX_MOUTHS, "mouth count")?;
        let mut mouths = Vec::new();
        let mut maps = Vec::new();
        for pair in &self.pairs {
            check(
                pair.radius.is_finite() && (RADIUS_RANGE.0..=RADIUS_RANGE.1).contains(&pair.radius),
                "mouth radius",
            )?;
            check(
                pair.length == 0.0
                    || (LENGTH_RANGE.0..=LENGTH_RANGE.1).contains(&(pair.length / pair.radius)),
                "collar length",
            )?;
            check(finite_within(pair.rotation, 1e3), "pair rotation")?;
            check(
                pair.spin.abs() <= SPIN_LIMIT && (pair.spin == 0.0 || pair.length > 0.0),
                "collar spin",
            )?;
            check(
                finite_within(pair.axis, 1e3) && norm(pair.axis) > 1e-6,
                "spin axis",
            )?;
            let axis = mul(pair.axis, 1.0 / norm(pair.axis)).map(|x| x as f32);
            let join = pair.join_radius();
            for end in &pair.ends {
                check(end.region < self.regions, "mouth region")?;
                check(
                    finite_within(end.center, COORDINATE_LIMIT - join),
                    "mouth centre",
                )?;
            }
            // Round O once: end 0's collar coordinates are its own exterior's, and end 1
            // maps into them by the exact transpose, so the two directions of the gluing
            // stay mutually inverse in binary32 too.
            let map = reference::pair_map(pair.rotation);
            let rows = map.map(|row| row.map(|x| x as f32));
            let transposed = [0, 1, 2].map(|i| [0, 1, 2].map(|j| rows[j][i]));
            let identity = [0, 1, 2].map(|i| [0, 1, 2].map(|j| f32::from(u8::from(i == j))));
            check(orthogonal(rows), "binary32 pair map")?;
            let index = mouths.len() as u32;
            let (a, l) = (pair.radius as f32, pair.length as f32);
            let step = STEP_FRACTION * a.min(l);
            for (k, (end, rows)) in pair.ends.iter().zip([identity, transposed]).enumerate() {
                mouths.push(Mouth {
                    sphere: [
                        end.center[0] as f32,
                        end.center[1] as f32,
                        end.center[2] as f32,
                        join as f32,
                    ],
                    map: rows.map(|r| [r[0], r[1], r[2], 0.0]),
                    ids: [end.region as u32, index + 1 - k as u32, k as u32, 0],
                    collar: [a, l, step, (pair.spin * pair.radius * pair.radius) as f32],
                    axis: [axis[0], axis[1], axis[2], 0.0],
                });
            }
            maps.push(map);
            maps.push(reference::transpose(map));
        }
        // Disjoint closed balls, with a margin that survives binary32 rounding.
        for (i, a) in mouths.iter().enumerate() {
            for (j, b) in mouths.iter().enumerate().skip(i + 1) {
                if a.ids[0] != b.ids[0] {
                    continue;
                }
                let gap = |ca: Vec3, ra: f64, cb: Vec3, rb: f64| {
                    norm(sub(ca, cb)) - (ra + rb) * (1.0 + SEPARATION)
                };
                let wide = |m: &Mouth| (m.center().map(f64::from), f64::from(m.sphere[3]));
                let ((ca, ra), (cb, rb)) = (wide(a), wide(b));
                let (pa, pb) = (&self.pairs[i / 2], &self.pairs[j / 2]);
                let exact = gap(
                    pa.ends[i % 2].center,
                    pa.join_radius(),
                    pb.ends[j % 2].center,
                    pb.join_radius(),
                );
                if !(exact > 0.0 && gap(ca, ra, cb, rb) > 0.0) {
                    return Err(NetworkError::Overlap(a.ids[0] as usize, i, j));
                }
            }
        }
        let mut gpu = Network {
            header: [ABI_VERSION, self.regions as u32, mouths.len() as u32, 0],
            mouths: [Mouth {
                sphere: [0.0; 4],
                map: [[0.0; 4]; 3],
                ids: [0; 4],
                collar: [0.0; 4],
                axis: [0.0; 4],
            }; MAX_MOUTHS],
            markers: [bytemuck::Zeroable::zeroed(); MAX_MARKERS],
        };
        gpu.mouths[..mouths.len()].copy_from_slice(&mouths);
        let validated = Validated {
            scene: self.clone(),
            maps,
            gpu,
        };
        validated.check_camera(self.start.region, self.start.position)?;
        check(norm(self.start.forward) > 0.0, "camera direction")?;
        Ok(validated)
    }
}

fn orthogonal(o: [[f32; 3]; 3]) -> bool {
    let mut worst = 0.0_f32;
    for i in 0..3 {
        for j in 0..3 {
            let dot: f32 = (0..3).map(|k| o[i][k] * o[j][k]).sum();
            worst = worst.max((dot - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    let det = o[0][0] * (o[1][1] * o[2][2] - o[1][2] * o[2][1])
        - o[0][1] * (o[1][0] * o[2][2] - o[1][2] * o[2][0])
        + o[0][2] * (o[1][0] * o[2][1] - o[1][1] * o[2][0]);
    worst <= 1e-6 && (det + 1.0).abs() <= 1e-6
}

/// Marker albedos by direction from the mouth: +x red, -x yellow, +y green, -y blue.
const MARKER_COLORS: [[f32; 3]; 4] = [
    [0.9, 0.2, 0.15],
    [0.95, 0.8, 0.15],
    [0.2, 0.8, 0.3],
    [0.2, 0.45, 0.95],
];

impl Validated {
    /// `gpu` with marker spheres for the renderer: around every mouth, at 1.7 r_join from
    /// its centre along ±x and ±y of its region, of radius 0.3 r_join. A marker is kept only
    /// if it clears every ball and earlier marker of its region by a tenth of the sum of
    /// radii, up to `MAX_MARKERS`. The camera walk and mouse picking use `gpu` without them.
    pub fn render_descriptor(&self) -> Network {
        let mut gpu = self.gpu;
        let mouths = &self.gpu.mouths[..self.gpu.mouth_count() as usize];
        let mut markers: Vec<Marker> = Vec::new();
        for m in mouths {
            let (c, r) = (m.center().map(f64::from), f64::from(m.sphere[3]));
            let dirs = [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
            ];
            for (dir, color) in dirs.into_iter().zip(MARKER_COLORS) {
                let (center, radius) = (add(c, mul(dir, 1.7 * r)), 0.3 * r);
                let clear = |o: [f32; 4]| {
                    let oc = [o[0], o[1], o[2]].map(f64::from);
                    norm(sub(center, oc)) > 1.1 * (radius + f64::from(o[3]))
                };
                let region = m.ids[0];
                if markers.len() < MAX_MARKERS
                    && finite_within(center, COORDINATE_LIMIT - radius)
                    && mouths
                        .iter()
                        .filter(|o| o.ids[0] == region)
                        .all(|o| clear(o.sphere))
                    && markers
                        .iter()
                        .filter(|o| o.region == region)
                        .all(|o| clear(o.sphere))
                {
                    let s = [center[0], center[1], center[2], radius].map(|x| x as f32);
                    markers.push(Marker {
                        sphere: s,
                        color,
                        region,
                    });
                }
            }
        }
        gpu.markers[..markers.len()].copy_from_slice(&markers);
        gpu.header[3] = markers.len() as u32;
        gpu
    }

    /// Mouths of `region`, with their GPU index.
    pub fn mouths_of(&self, region: usize) -> impl Iterator<Item = (usize, &Mouth)> {
        let count = self.gpu.mouth_count() as usize;
        self.gpu.mouths[..count]
            .iter()
            .enumerate()
            .filter(move |(_, m)| m.ids[0] as usize == region)
    }

    /// Refuse a camera outside the supported domain or inside (or on) a removed ball.
    pub fn check_camera(&self, region: usize, position: Vec3) -> Result<(), NetworkError> {
        check(region < self.scene.regions, "camera region")?;
        check(finite_within(position, COORDINATE_LIMIT), "camera position")?;
        for (i, m) in self.mouths_of(region) {
            let radius = f64::from(m.sphere[3]);
            if norm(sub(position, m.center().map(f64::from))) <= radius * (1.0 + SEPARATION) {
                return Err(NetworkError::CameraInside(i));
            }
        }
        Ok(())
    }

    /// T v, from mouth `i`'s exterior to its collar's coordinates: the identity at end 0,
    /// Oᵀ at end 1 (binary64).
    pub fn to_collar(&self, i: usize, v: Vec3) -> Vec3 {
        if i.is_multiple_of(2) {
            v
        } else {
            reference::apply(self.maps[i], v)
        }
    }

    /// Tᵀ v, from the collar's coordinates to mouth `i`'s exterior.
    pub fn from_collar(&self, i: usize, v: Vec3) -> Vec3 {
        if i.is_multiple_of(2) {
            v
        } else {
            reference::apply(self.maps[i - 1], v)
        }
    }

    /// Move a camera `distance` along its forward direction, carrying its frame. In an
    /// exterior it moves straight. At a mouth every frame vector maps like a ray direction,
    /// an orientation-preserving isometry. Inside a collar it follows the spatial geodesic,
    /// which stays in the plane of n and its tangential direction e. That plane is totally
    /// geodesic, so its normal n × e is parallel along the geodesic and the in-plane
    /// normal turns with the tangent: the frame is parallel-transported. The camera may
    /// stop on a shell; rays from there are exact. Returns `None` if the move needs more
    /// than `MAX_CROSSINGS` crossings or rounding leaves it inside a ball.
    pub fn walk(&self, start: Place, distance: f64) -> Option<Place> {
        let collar = shared::COLLAR as usize;
        let mut at = start;
        let mut left = distance;
        let mut skip = None;
        let mut crossings = 0;
        loop {
            if at.region >= collar {
                let index = at.region - collar;
                let pair = &self.scene.pairs[index];
                let (n, [v, up]) = (at.position, at.frame);
                let radial = dot(v, n);
                let t = sub(v, mul(n, radial));
                let along = norm(t);
                let e = if along > 0.0 {
                    mul(t, 1.0 / along)
                } else {
                    [0.0; 3]
                };
                let b = pair.collar_radius(at.s).0 * along;
                let normal = cross3(n, e);
                let (alpha, beta) = (dot(up, cross3(normal, v)), dot(up, normal));
                let h = WALK_STEP * pair.radius.min(pair.length);
                let mut y = [at.s, -radial, 0.0];
                let mut travelled = 0.0;
                let exited = loop {
                    if y[0].abs() >= pair.length && y[0] * y[1] > 0.0 {
                        break true;
                    }
                    if travelled >= left {
                        break false;
                    }
                    let step = h.min(left - travelled);
                    y = collar_step(pair, y, b, step);
                    travelled += step;
                };
                left -= travelled;
                let (sin, cos) = y[2].sin_cos();
                let n = add(mul(n, cos), mul(e, sin));
                let e = sub(mul(e, cos), mul(at.position, sin));
                let r = pair.collar_radius(y[0]).0;
                let v = add(mul(n, -y[1]), mul(e, b / r));
                let up = if along > 0.0 {
                    add(mul(cross3(normal, v), alpha), mul(normal, beta))
                } else {
                    up
                };
                if !exited {
                    return Some(Place {
                        region: at.region,
                        position: n,
                        s: y[0],
                        frame: [v, up],
                    });
                }
                let mouth = 2 * index + usize::from(y[0] > 0.0);
                let out = |w: Vec3| {
                    let w = if mouth % 2 == 1 { reflect(w, n) } else { w };
                    self.from_collar(mouth, w)
                };
                let (d, up) = (out(v), out(up));
                let n_out = self.from_collar(mouth, n);
                let (region, c, join, _) = reference::mouth(self, mouth);
                // Back along the straight exterior ray to the sphere, as in `shared.rs`.
                let ahead = r * dot(n_out, d);
                let excess = (r - join) * (r + join);
                let back = if excess > 0.0 {
                    excess / (ahead + (ahead * ahead - excess).max(0.0).sqrt())
                } else {
                    0.0
                };
                left += back;
                at = Place {
                    region,
                    position: sub(add(c, mul(n_out, r)), mul(d, back)),
                    s: 0.0,
                    frame: [d, up],
                };
                skip = Some(mouth);
                continue;
            }
            let entry = reference::first_entry(self, at.region, at.position, at.frame[0], skip);
            match entry {
                Some((mouth, s)) if s <= left => {
                    crossings += 1;
                    if crossings > shared::MAX_CROSSINGS {
                        return None;
                    }
                    left -= s;
                    let hit = add(at.position, mul(at.frame[0], s));
                    let (_, c, _, partner) = reference::mouth(self, mouth);
                    let n = sub(hit, c);
                    let n = mul(n, 1.0 / norm(n));
                    let into = |w: Vec3| {
                        let w = if mouth % 2 == 1 { reflect(w, n) } else { w };
                        self.to_collar(mouth, w)
                    };
                    let (n, frame) = (self.to_collar(mouth, n), at.frame.map(into));
                    let pair = &self.scene.pairs[mouth / 2];
                    if pair.length > 0.0 {
                        let side = if mouth % 2 == 0 { -1.0 } else { 1.0 };
                        at = Place {
                            region: collar + mouth / 2,
                            position: n,
                            s: side * pair.length,
                            frame,
                        };
                        continue;
                    }
                    // A thin shell: straight out of the partner.
                    let out = |w: Vec3| {
                        let w = if partner % 2 == 1 { reflect(w, n) } else { w };
                        self.from_collar(partner, w)
                    };
                    let (region, c, join, _) = reference::mouth(self, partner);
                    at = Place {
                        region,
                        position: add(c, mul(self.from_collar(partner, n), join)),
                        s: 0.0,
                        frame: frame.map(out),
                    };
                    skip = Some(partner);
                }
                _ => {
                    let end = add(at.position, mul(at.frame[0], left));
                    let inside = self.mouths_of(at.region).any(|(_, m)| {
                        let radius = f64::from(m.sphere[3]);
                        norm(sub(end, m.center().map(f64::from))) < radius * (1.0 - 1e-9)
                    });
                    return (!inside && finite_within(end, COORDINATE_LIMIT)).then_some(Place {
                        position: end,
                        ..at
                    });
                }
            }
        }
    }
}

/// Collar step of the binary32 trace (`Mouth::collar[2]`), a fraction of min(a, L).
const STEP_FRACTION: f32 = 0.025;

/// Collar step of the host walk, a fraction of min(a, L).
const WALK_STEP: f64 = 0.002;

/// v - 2 (v·n) n.
fn reflect(v: Vec3, n: Vec3) -> Vec3 {
    sub(v, mul(n, 2.0 * dot(v, n)))
}

/// One binary64 RK4 step of the collar geodesic [s, p, φ] with impact b.
fn collar_step(pair: &Pair, y: Vec3, b: f64, h: f64) -> Vec3 {
    let rhs = |y: Vec3| {
        let (r, dr) = pair.collar_radius(y[0]);
        let rate = b / (r * r);
        [y[1], rate * rate * r * dr, rate]
    };
    let k1 = rhs(y);
    let k2 = rhs(add(y, mul(k1, 0.5 * h)));
    let k3 = rhs(add(y, mul(k2, 0.5 * h)));
    let k4 = rhs(add(y, mul(k3, h)));
    add(y, mul(add(add(k1, k4), mul(add(k2, k3), 2.0)), h / 6.0))
}

/// Where a camera is: an exterior region and position, or `COLLAR + pair` with the unit
/// n and the collar coordinate s; and its (forward, up) frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub region: usize,
    pub position: Vec3,
    pub s: f64,
    pub frame: [Vec3; 2],
}

fn pair(a: (usize, Vec3), b: (usize, Vec3), radius: f64) -> Pair {
    Pair {
        ends: [
            End {
                region: a.0,
                center: a.1,
            },
            End {
                region: b.0,
                center: b.1,
            },
        ],
        radius,
        length: 0.0,
        rotation: [0.0; 3],
        spin: 0.0,
        axis: [0.0, 1.0, 0.0],
    }
}

fn start(region: usize, position: Vec3) -> Start {
    Start {
        region,
        position,
        forward: [0.0, 0.0, -1.0],
    }
}

/// The deterministic scenes of the implementation plan (§4.4, §5), first the default.
pub fn scenes() -> Vec<Scene> {
    let origin = [0.0; 3];
    vec![
        Scene {
            name: "Single pair",
            regions: 2,
            pairs: vec![pair((0, origin), (1, origin), 2.0)],
            start: start(0, [0.0, 0.0, 8.0]),
        },
        Scene {
            name: "Three ends",
            regions: 3,
            pairs: vec![
                pair((0, [-5.0, 0.0, 0.0]), (1, origin), 2.0),
                pair((0, [5.0, 0.0, 0.0]), (2, origin), 2.0),
            ],
            start: start(0, [0.0, 0.0, 14.0]),
        },
        Scene {
            name: "Same-universe handle",
            regions: 1,
            pairs: vec![pair((0, [-6.0, 0.0, 0.0]), (0, [6.0, 0.0, 0.0]), 2.0)],
            start: start(0, [0.0, 0.0, 14.0]),
        },
        Scene {
            name: "Cycle of three",
            regions: 3,
            pairs: vec![
                pair((0, [5.0, 0.0, 0.0]), (1, [-5.0, 0.0, 0.0]), 2.0),
                pair((1, [5.0, 0.0, 0.0]), (2, [-5.0, 0.0, 0.0]), 2.0),
                pair((2, [5.0, 0.0, 0.0]), (0, [-5.0, 0.0, 0.0]), 2.0),
            ],
            start: start(0, [0.0, 0.0, 14.0]),
        },
        Scene {
            name: "Earliest event",
            regions: 3,
            // The far mouth comes first, so choosing by index would pick it.
            pairs: vec![
                pair((0, [0.0, 0.0, -6.0]), (2, origin), 2.0),
                pair((0, origin), (1, origin), 1.0),
            ],
            start: start(0, [0.0, 0.0, 10.0]),
        },
        Scene {
            name: "No mouths",
            regions: 1,
            pairs: Vec::new(),
            start: start(0, [0.0, 0.0, 8.0]),
        },
        // Plan §5: a = 2, L = 4 (r_join = 4.5) seen from 12, and the thin shell of the
        // same join radius for comparison.
        Scene {
            name: "Smooth collar",
            regions: 2,
            pairs: vec![collar((0, origin), (1, origin), 2.0, 4.0)],
            start: start(0, [0.0, 0.0, 12.0]),
        },
        Scene {
            name: "Thin shell of the collar's join radius",
            regions: 2,
            pairs: vec![pair((0, origin), (1, origin), 4.5)],
            start: start(0, [0.0, 0.0, 12.0]),
        },
        Scene {
            name: "Three ends by collars",
            regions: 3,
            pairs: vec![
                collar((0, [-12.0, 0.0, 0.0]), (1, origin), 2.0, 4.0),
                collar((0, [12.0, 0.0, 0.0]), (2, origin), 2.0, 4.0),
            ],
            start: start(0, [0.0, 0.0, 30.0]),
        },
        // Plan §6: the collar of scene 6 with frame dragging about the vertical, and the
        // three ends with opposite spins about different axes.
        Scene {
            name: "Rotating collar",
            regions: 2,
            pairs: vec![spinning(
                collar((0, origin), (1, origin), 2.0, 4.0),
                0.2,
                [0.0, 1.0, 0.0],
            )],
            start: start(0, [0.0, 0.0, 12.0]),
        },
        Scene {
            name: "Three ends by counter-rotating collars",
            regions: 3,
            pairs: vec![
                spinning(
                    collar((0, [-12.0, 0.0, 0.0]), (1, origin), 2.0, 4.0),
                    0.2,
                    [0.0, 1.0, 0.0],
                ),
                spinning(
                    collar((0, [12.0, 0.0, 0.0]), (2, origin), 2.0, 4.0),
                    -0.2,
                    [1.0, 0.0, 0.0],
                ),
            ],
            start: start(0, [0.0, 0.0, 30.0]),
        },
    ]
}

fn spinning(pair: Pair, spin: f64, axis: Vec3) -> Pair {
    Pair { spin, axis, ..pair }
}

fn collar(a: (usize, Vec3), b: (usize, Vec3), radius: f64, length: f64) -> Pair {
    Pair {
        length,
        ..pair(a, b, radius)
    }
}

/// `regions` flat regions in a ring: a collar joins each region's +x mouth to the next
/// region's -x mouth, so flying along +x visits every region and comes back.
pub fn ring(regions: usize) -> Scene {
    Scene {
        name: "Ring of regions",
        regions,
        pairs: (0..regions)
            .map(|i| {
                let next = (i + 1) % regions;
                collar((i, [12.0, 0.0, 0.0]), (next, [-12.0, 0.0, 0.0]), 2.0, 4.0)
            })
            .collect(),
        start: start(0, [0.0, 0.0, 24.0]),
    }
}

#[cfg(test)]
mod glow_tests;
#[cfg(test)]
mod marker_tests;
#[cfg(test)]
mod tests;
