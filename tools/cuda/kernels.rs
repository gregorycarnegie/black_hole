// CUDA device kernels and physics helpers compiled to PTX by `cuda-oxide`.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use core::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

mod ellis {
    include!("../../src/ellis.rs");
}

// Mirrors the host's `wormhole::{shared, rotating::shared}`, whose paths the rotating
// file uses.
mod wormhole {
    pub mod shared {
        include!("../../src/wormhole/shared.rs");
    }
    pub use shared::*;
    pub mod rotating {
        pub mod shared {
            include!("../../src/wormhole/rotating/shared.rs");
        }
    }
    pub mod network {
        pub mod shared {
            include!("../../src/wormhole/network/shared.rs");
        }
    }
}

// Every part is included in place, in this order, so the crate stays one flat
// namespace and the emitted PTX does not depend on the split.
// A new part also goes in SOURCE_FILES in build.py and kernels_source_sha256 in
// src/compute/cuda.rs, which fingerprint the PTX.
include!("kernels/math.rs");
include!("kernels/linalg.rs");
include!("kernels/abi.rs");
include!("kernels/emission.rs");
include!("kernels/metric.rs");
include!("kernels/geodesic.rs");
include!("kernels/transfer.rs");
include!("kernels/objects.rs");
include!("kernels/shading.rs");
include!("kernels/capture.rs");
include!("kernels/wormholes.rs");
include!("kernels/render.rs");
include!("kernels/verification.rs");
include!("kernels/test_kernels.rs");
