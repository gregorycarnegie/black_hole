// -- Vector and matrix types -------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct UVec3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Mat3 {
    pub cols: [Vec3; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Mat4 {
    pub cols: [Vec4; 4],
}

#[inline(always)]
const fn vec2(x: f32, y: f32) -> Vec2 {
    Vec2 { x, y }
}

#[inline(always)]
const fn vec2_splat(v: f32) -> Vec2 {
    Vec2 { x: v, y: v }
}

#[inline(always)]
const fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3 { x, y, z }
}

#[inline(always)]
const fn vec3_splat(v: f32) -> Vec3 {
    Vec3 { x: v, y: v, z: v }
}

#[inline(always)]
const fn vec4(x: f32, y: f32, z: f32, w: f32) -> Vec4 {
    Vec4 { x, y, z, w }
}

#[inline(always)]
const fn vec4_splat(v: f32) -> Vec4 {
    Vec4 {
        x: v,
        y: v,
        z: v,
        w: v,
    }
}

#[inline(always)]
const fn vec4_f_v3(x: f32, v: Vec3) -> Vec4 {
    Vec4 {
        x,
        y: v.x,
        z: v.y,
        w: v.z,
    }
}

#[inline(always)]
const fn vec4_v3_f(v: Vec3, w: f32) -> Vec4 {
    Vec4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w,
    }
}

#[inline(always)]
const fn vec4_f_v2_f(x: f32, v: Vec2, w: f32) -> Vec4 {
    Vec4 {
        x,
        y: v.x,
        z: v.y,
        w,
    }
}

#[inline(always)]
const fn vec3_v2_f(v: Vec2, z: f32) -> Vec3 {
    Vec3 {
        x: v.x,
        y: v.y,
        z,
    }
}

#[inline(always)]
const fn uvec3(x: u32, y: u32, z: u32) -> UVec3 {
    UVec3 { x, y, z }
}

#[inline(always)]
const fn mat3(c0: Vec3, c1: Vec3, c2: Vec3) -> Mat3 {
    Mat3 { cols: [c0, c1, c2] }
}

#[inline(always)]
const fn mat4(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Mat4 {
    Mat4 {
        cols: [c0, c1, c2, c3],
    }
}

impl Vec2 {
    #[inline(always)]
    fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y
    }
    #[inline(always)]
    fn length(self) -> f32 {
        sqrt(self.dot(self))
    }
    #[inline(always)]
    fn mix(self, other: Self, t: f32) -> Self {
        self * (1.0 - t) + other * t
    }
}

impl Vec3 {
    #[inline(always)]
    fn xz(self) -> Vec2 {
        vec2(self.x, self.z)
    }
    #[inline(always)]
    fn xy(self) -> Vec2 {
        vec2(self.x, self.y)
    }
    #[inline(always)]
    fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }
    #[inline(always)]
    fn cross(self, rhs: Self) -> Self {
        vec3(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
    #[inline(always)]
    fn length(self) -> f32 {
        sqrt(self.dot(self))
    }
    #[inline(always)]
    fn normalize(self) -> Self {
        self * inverse_sqrt(self.dot(self))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        vec3(self.x.abs(), self.y.abs(), self.z.abs())
    }
    #[inline(always)]
    fn floor(self) -> Self {
        vec3(floor_f32(self.x), floor_f32(self.y), floor_f32(self.z))
    }
    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        vec3(
            clamp_f32(self.x, lo.x, hi.x),
            clamp_f32(self.y, lo.y, hi.y),
            clamp_f32(self.z, lo.z, hi.z),
        )
    }
    #[inline(always)]
    fn mix(self, other: Self, t: f32) -> Self {
        self * (1.0 - t) + other * t
    }
    #[inline(always)]
    fn all_lt(self, bound: f32) -> bool {
        self.x < bound && self.y < bound && self.z < bound
    }
    #[inline(always)]
    fn all_le(self, bound: f32) -> bool {
        self.x <= bound && self.y <= bound && self.z <= bound
    }
}

impl Vec4 {
    #[inline(always)]
    fn xyz(self) -> Vec3 {
        vec3(self.x, self.y, self.z)
    }
    #[inline(always)]
    fn yzw(self) -> Vec3 {
        vec3(self.y, self.z, self.w)
    }
    #[inline(always)]
    fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }
    #[inline(always)]
    fn length(self) -> f32 {
        sqrt(self.dot(self))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        vec4(self.x.abs(), self.y.abs(), self.z.abs(), self.w.abs())
    }
    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        vec4(
            self.x.max(rhs.x),
            self.y.max(rhs.y),
            self.z.max(rhs.z),
            self.w.max(rhs.w),
        )
    }
    #[inline(always)]
    fn mix(self, other: Self, t: f32) -> Self {
        self * (1.0 - t) + other * t
    }
    #[inline(always)]
    fn all_lt(self, bound: f32) -> bool {
        self.x < bound && self.y < bound && self.z < bound && self.w < bound
    }
}

impl Index<u32> for Vec3 {
    type Output = f32;
    #[inline(always)]
    fn index(&self, index: u32) -> &f32 {
        match index {
            0 => &self.x,
            1 => &self.y,
            _ => &self.z,
        }
    }
}

impl IndexMut<u32> for Vec3 {
    #[inline(always)]
    fn index_mut(&mut self, index: u32) -> &mut f32 {
        match index {
            0 => &mut self.x,
            1 => &mut self.y,
            _ => &mut self.z,
        }
    }
}

impl Index<u32> for Vec4 {
    type Output = f32;
    #[inline(always)]
    fn index(&self, index: u32) -> &f32 {
        match index {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => &self.w,
        }
    }
}

impl IndexMut<u32> for Vec4 {
    #[inline(always)]
    fn index_mut(&mut self, index: u32) -> &mut f32 {
        match index {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => &mut self.w,
        }
    }
}

impl Index<u32> for Mat3 {
    type Output = Vec3;
    #[inline(always)]
    fn index(&self, index: u32) -> &Vec3 {
        &self.cols[index as usize]
    }
}

impl IndexMut<u32> for Mat3 {
    #[inline(always)]
    fn index_mut(&mut self, index: u32) -> &mut Vec3 {
        &mut self.cols[index as usize]
    }
}

impl Index<u32> for Mat4 {
    type Output = Vec4;
    #[inline(always)]
    fn index(&self, index: u32) -> &Vec4 {
        &self.cols[index as usize]
    }
}

impl IndexMut<u32> for Mat4 {
    #[inline(always)]
    fn index_mut(&mut self, index: u32) -> &mut Vec4 {
        &mut self.cols[index as usize]
    }
}

macro_rules! impl_vec_ops {
    ($t:ident, $($f:ident),+) => {
        impl Add for $t {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self { $($f: self.$f + rhs.$f),+ }
            }
        }
        impl AddAssign for $t {
            #[inline(always)]
            fn add_assign(&mut self, rhs: Self) {
                $(self.$f += rhs.$f;)+
            }
        }
        impl Sub for $t {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self { $($f: self.$f - rhs.$f),+ }
            }
        }
        impl SubAssign for $t {
            #[inline(always)]
            fn sub_assign(&mut self, rhs: Self) {
                $(self.$f -= rhs.$f;)+
            }
        }
        impl Mul for $t {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self { $($f: self.$f * rhs.$f),+ }
            }
        }
        impl Mul<f32> for $t {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: f32) -> Self {
                Self { $($f: self.$f * rhs),+ }
            }
        }
        impl Mul<$t> for f32 {
            type Output = $t;
            #[inline(always)]
            fn mul(self, rhs: $t) -> $t {
                $t { $($f: self * rhs.$f),+ }
            }
        }
        impl MulAssign<f32> for $t {
            #[inline(always)]
            fn mul_assign(&mut self, rhs: f32) {
                $(self.$f *= rhs;)+
            }
        }
        impl Div for $t {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                Self { $($f: self.$f / rhs.$f),+ }
            }
        }
        impl Div<f32> for $t {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: f32) -> Self {
                Self { $($f: self.$f / rhs),+ }
            }
        }
        impl DivAssign<f32> for $t {
            #[inline(always)]
            fn div_assign(&mut self, rhs: f32) {
                $(self.$f /= rhs;)+
            }
        }
        impl Neg for $t {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self { $($f: -self.$f),+ }
            }
        }
    };
}

impl_vec_ops!(Vec2, x, y);
impl_vec_ops!(Vec3, x, y, z);
impl_vec_ops!(Vec4, x, y, z, w);

impl Add for UVec3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        uvec3(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl Add for Mat3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        mat3(
            self.cols[0] + rhs.cols[0],
            self.cols[1] + rhs.cols[1],
            self.cols[2] + rhs.cols[2],
        )
    }
}

impl Mul<f32> for Mat3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        mat3(self.cols[0] * rhs, self.cols[1] * rhs, self.cols[2] * rhs)
    }
}

impl Mul<Mat3> for f32 {
    type Output = Mat3;
    #[inline(always)]
    fn mul(self, rhs: Mat3) -> Mat3 {
        rhs * self
    }
}

impl Mul<Vec3> for Mat3 {
    type Output = Vec3;
    #[inline(always)]
    fn mul(self, v: Vec3) -> Vec3 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z
    }
}

impl Mul<Mat3> for Mat3 {
    type Output = Mat3;
    #[inline(always)]
    fn mul(self, rhs: Mat3) -> Mat3 {
        mat3(
            self * rhs.cols[0],
            self * rhs.cols[1],
            self * rhs.cols[2],
        )
    }
}

impl Add for Mat4 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        mat4(
            self.cols[0] + rhs.cols[0],
            self.cols[1] + rhs.cols[1],
            self.cols[2] + rhs.cols[2],
            self.cols[3] + rhs.cols[3],
        )
    }
}

impl AddAssign for Mat4 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Mat4 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        mat4(
            self.cols[0] - rhs.cols[0],
            self.cols[1] - rhs.cols[1],
            self.cols[2] - rhs.cols[2],
            self.cols[3] - rhs.cols[3],
        )
    }
}

impl SubAssign for Mat4 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul<f32> for Mat4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        mat4(
            self.cols[0] * rhs,
            self.cols[1] * rhs,
            self.cols[2] * rhs,
            self.cols[3] * rhs,
        )
    }
}

impl Mul<Mat4> for f32 {
    type Output = Mat4;
    #[inline(always)]
    fn mul(self, rhs: Mat4) -> Mat4 {
        rhs * self
    }
}

impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    #[inline(always)]
    fn mul(self, v: Vec4) -> Vec4 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z + self.cols[3] * v.w
    }
}

impl Mul<Mat4> for Mat4 {
    type Output = Mat4;
    #[inline(always)]
    fn mul(self, rhs: Mat4) -> Mat4 {
        mat4(
            self * rhs.cols[0],
            self * rhs.cols[1],
            self * rhs.cols[2],
            self * rhs.cols[3],
        )
    }
}
