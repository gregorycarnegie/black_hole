# Contributing

Thanks for helping. This guide covers setting up, checking a change and opening a pull request. The [README](README.md#running) explains how to run the simulation.

## Before you start

- For a large change, open an issue first so the approach can be agreed before you write it.
- Pull requests go to `main`. Keep each one to a single change, and explain what it changes and how you checked it.
- Add a line under `## Unreleased` in [CHANGELOG.md](CHANGELOG.md) for anything a user or contributor would notice.

## Checks every pull request must pass

CI runs these without a GPU: the Rust checks on Linux and Windows, the Python checks on Linux. Run them locally first:

```bash
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
python -m pip install -r verification/requirements-data.txt
python -m unittest discover -s verification -v
```

`cargo test` runs the unit, `rstest` and `proptest` tests, which need no GPU. For new tests, prefer `rstest` case tables and `proptest` invariants where they fit.

Rustfmt is not enforced. Format only the code you change, so that the diff stays reviewable.

## GPU tests

Tests that need an NVIDIA GPU are marked `#[ignore = "requires a CUDA GPU"]`, and CI skips them. If you change the renderer, the CUDA kernels or the swarm, run them on a machine that meets the [requirements](README.md#requirements):

```bash
cargo test --release -- --ignored
```

Benchmark tests print their timings with `--nocapture`, for example `cargo test --release -p black_hole_render -- --ignored swarm_bvh_against_brute_force --nocapture`. Record measured speed changes in [RENDERING_PERFORMANCE.md](RENDERING_PERFORMANCE.md).

## Changing the CUDA kernels

The kernels are written in Rust in [`tools/cuda/kernels.rs`](tools/cuda/kernels.rs), which includes the parts in [`tools/cuda/kernels/`](tools/cuda/kernels/) in order, and compiled to PTX by [cuda-oxide](https://github.com/NVIDIA/cuda-rust). The generated [`src/compute/kernels.ptx`](src/compute/kernels.ptx) is committed, so that the simulation builds without cuda-oxide. After editing the kernels, regenerate it and commit it with your change:

```bash
python tools/cuda/build.py
```

The first line of the PTX records a hash of its sources. The `ptx_matches_cuda_oxide_kernel_sources` test fails if the kernels changed and the PTX was not regenerated.

cuda-oxide runs natively on Linux and on Windows (MSVC). Install it pinned to the release this project uses (v0.5.0), then build its codegen backend:

```bash
cargo install --locked --git https://github.com/NVIDIA/cuda-rust.git \
  --rev 32b93c104dc6e6445a9884f8e16f4862f2da951f cargo-oxide
cd tools/cuda/oxide && cargo oxide setup
```

On Windows it needs the CUDA Toolkit 13.0 or later, the Visual Studio Build Tools, LLVM (`libclang.dll`, with its `bin` folder on `PATH`) and `libffi:x64-windows` from vcpkg; see the [cuda-oxide Windows guide](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/cuda-oxide-book/getting-started/windows.md). `cargo oxide doctor` checks the setup. `bh_tile_histogram` and `bh_tile_order` carry `#[verify]` attributes, so every kernel build proves their bounds and race freedom in Lean 4. Install [elan](https://github.com/leanprover/elan) before `cargo oxide setup`; it fetches the Lean version that cuda-oxide pins. If you change those kernels or their launch in `TileOrder::reorder`, keep the host side within their `#[launch_contract]`. [`tools/cuda/oxide/rust-toolchain.toml`](tools/cuda/oxide/rust-toolchain.toml) pins the Rust toolchain that it needs.

## Changing the OptiX programs

The OptiX programs in [`tools/optix/programs.rs`](tools/optix/programs.rs) are also built with cuda-oxide. Build them from `tools/optix` and commit the regenerated `black_hole_optix_programs.ptx`:

```bash
cargo oxide build --arch sm_80
```

To check the result, build with `--features optix` (see the [README](README.md#optional-rtx-optix-build)) and run `optix_renders_the_brute_force_image` with `--ignored`. It compares the OptiX image with brute force bit for bit.

**Never commit the OptiX SDK headers, or files generated from them.** The OptiX licence allows building against the headers, but not redistributing them. `build.rs` writes the generated bindings to Cargo's `OUT_DIR`, outside the repository.

## Proofs and verification

The Lean 4 proofs and their numerical checks are in [`verification/`](verification/README.md). If you change a modelled kernel, a fixture or a proof, follow that README, which mainly means running `python check.py` there. A separate workflow rebuilds the proofs when `.lean` files or the Lean toolchain change. Some kernels have proofs about them, and changing their arithmetic can make the proofs or the fixture hashes out of date. [`verification/OBLIGATIONS.md`](verification/OBLIGATIONS.md) lists what is proved and what is still assumed.

## Mutation testing (optional)

`cargo mutants -j6` checks whether the tests catch deliberate changes to the code. Exclusions and their reasons are in `.cargo/mutants.toml`.
