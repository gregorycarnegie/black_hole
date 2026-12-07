#!/usr/bin/env python3
"""Compile `tools/cuda/kernels.rs` with `cargo-oxide` and write `src/compute/kernels.ptx`."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OXIDE_DIR = ROOT / "tools" / "cuda" / "oxide"
OUT_PTX = ROOT / "src" / "compute" / "kernels.ptx"
SOURCE_FILES = [
    ROOT / "tools" / "cuda" / "kernels.rs",
    ROOT / "tools" / "cuda" / "kernels" / "math.rs",
    ROOT / "tools" / "cuda" / "kernels" / "linalg.rs",
    ROOT / "tools" / "cuda" / "kernels" / "abi.rs",
    ROOT / "tools" / "cuda" / "kernels" / "emission.rs",
    ROOT / "tools" / "cuda" / "kernels" / "metric.rs",
    ROOT / "tools" / "cuda" / "kernels" / "geodesic.rs",
    ROOT / "tools" / "cuda" / "kernels" / "transfer.rs",
    ROOT / "tools" / "cuda" / "kernels" / "objects.rs",
    ROOT / "tools" / "cuda" / "kernels" / "shading.rs",
    ROOT / "tools" / "cuda" / "kernels" / "capture.rs",
    ROOT / "tools" / "cuda" / "kernels" / "wormholes.rs",
    ROOT / "tools" / "cuda" / "kernels" / "render.rs",
    ROOT / "tools" / "cuda" / "kernels" / "verification.rs",
    ROOT / "tools" / "cuda" / "kernels" / "test_kernels.rs",
    ROOT / "src" / "ellis.rs",
    ROOT / "src" / "wormhole" / "shared.rs",
    ROOT / "src" / "wormhole" / "rotating" / "shared.rs",
    ROOT / "src" / "wormhole" / "network" / "shared.rs",
    OXIDE_DIR / "Cargo.toml",
    OXIDE_DIR / "Cargo.lock",
    OXIDE_DIR / "rust-toolchain.toml",
    OXIDE_DIR / "src" / "main.rs",
]


def source_sha256() -> str:
    digest = hashlib.sha256()
    for path in SOURCE_FILES:
        rel = path.relative_to(ROOT).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    subprocess.run(["cargo", "oxide", "build", "--arch", "sm_80"], cwd=OXIDE_DIR, check=True)

    emitted = OXIDE_DIR / "black_hole_cuda_kernels.ptx"
    if not emitted.is_file():
        raise FileNotFoundError(f"Expected PTX output at {emitted}")

    ptx_body = emitted.read_text(encoding="utf-8").replace("\r\n", "\n")
    emitted.unlink()
    for ll in OXIDE_DIR.glob("*.ll"):
        ll.unlink(missing_ok=True)

    sha = source_sha256()
    OUT_PTX.write_text(f"// Source SHA256: {sha}\n{ptx_body}", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_PTX.relative_to(ROOT)} (SHA256: {sha})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
