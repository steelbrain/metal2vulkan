# metal2vulkan

[![License: GPL-2.0-or-later OR LGPL-3.0-or-later](https://img.shields.io/badge/License-GPL%202.0%20or%20later%20OR%20LGPL%203.0%20or%20later-blue.svg)](https://github.com/steelbrain/metal2vulkan/blob/HEAD/LICENSE)

metal2vulkan runs Metal shaders and Metal programs on Vulkan. It reads **Metal AIR** (a metallib,
or AIR bitcode) and compiles it into Vulkan pipelines, and it offers the Metal API itself on top
of a Vulkan device.

> **Beta.** The API, the command line, the pipeline JSON and the emitted SPIR-V may change during
> the `0.x` series. Version your cached outputs.

## Try it

From a clone, with [rustup](https://rustup.rs) installed (it fetches the Rust version the tree
pins):

```sh
git clone https://github.com/steelbrain/metal2vulkan
cd metal2vulkan
```

Compile a kernel to SPIR-V. This needs no GPU and no Vulkan:

```sh
cargo run -p metal2vulkan --features cli -- \
  crates/metal2vulkan-validation/fixtures/public/guide/add_arrays.air add_arrays.spv \
  --profile crates/metal2vulkan-validation/profiles/lavapipe.json --function add_arrays
```

The kernel is
[`add_arrays.metal`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-validation/fixtures/public/guide/add_arrays.metal), compiled
by Apple's compiler to the `.air` file beside it. The profile describes the Vulkan device to compile
for.

Run the same kernel, through the runtime. This needs a Vulkan 1.3 device and driver with what the
runtime's [floor](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/FLOOR.md) lists; lavapipe, Mesa's CPU driver, is one:

```sh
cargo run -p metal2vulkan-runtime --example add_arrays
```

To compile a shader of your own, make its AIR on a Mac with `xcrun metal -c shader.metal -o
shader.air`, or take a program's `.metallib`, and describe your device with `vulkaninfo --json`,
which writes the profile to a `VP_VULKANINFO_*.json` file.

## The crates

| Crate | What it is |
|---|---|
| [`metal2vulkan`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan) | The translator. A Metal-shaped API (device, library, pipeline descriptors) that compiles compute, render, tessellation, tile and mesh pipelines for a described Vulkan device: SPIR-V per stage, one pipeline layout, fixed-function state, and the interface each draw and dispatch is bound by. The `cli` feature builds the `metal2vulkan` command. |
| [`metal2vulkan-runtime`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-runtime) | The Metal API on Vulkan, with one path for every device: memory, textures, command queues, encoders and pipeline states, run on a Vulkan device through `ash`. It uses only the translator's public API. |
| [`metal2vulkan-air`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-air) | The AIR front end: the metallib container, the bitcode reader, a typed IR, AIR's metadata ABI, intrinsics and canonicalization. For tools that read AIR without translating it. |

From C, C++ or any language that calls C, use [the C package](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/C-API.md): a header, a shared and
a static library.

The other four are not published: [`metal2vulkan-validation`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-validation) (authored cases run on Metal and on
Vulkan and compared), [`metal2vulkan-conformance`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-conformance) (one case run on
Metal and on the runtime, compared field by field), [`metal2vulkan-harness`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-harness) (the
runtime's compute workloads, checked and timed on one GPU) and
[`metal2vulkan-devtools`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-devtools) (what the tests share).

The three published crates share one version and are released together: `metal2vulkan` pins
`metal2vulkan-air` exactly, and `metal2vulkan-runtime` pins `metal2vulkan` the same way.

What the crates hold to:

- **Typed refusals.** Input the device cannot run exactly fails with an error that names the Metal
  feature and what would make it work. It never returns a module that computes something else.
- **Recorded differences.** Where a pipeline gives a near-equivalent of Metal's answer, its
  artifact records a precision note with a stable code (`PrecisionNote::code`). The runtime exposes
  each state's notes; the caller announces them.
- **The GPU's native arithmetic.** Where the device has a native form (its maths, rounding,
  conversions and sampler), that form gives the answer, its difference from Metal's recorded.
- **Bounded work.** Every compile runs under a deadline, a cancellation token and deterministic
  work and memory caps.

## Install

0.2.0 is not on crates.io yet. crates.io has 0.1.0, an unrelated earlier design, which is what
`cargo add metal2vulkan` gives. Depend on a git revision:

```toml
[dependencies]
metal2vulkan = { git = "https://github.com/steelbrain/metal2vulkan", rev = "<sha>" }
# For the Metal API on Vulkan:
metal2vulkan-runtime = { git = "https://github.com/steelbrain/metal2vulkan", rev = "<sha>" }
```

The weekly releases on [GitHub](https://github.com/steelbrain/metal2vulkan/releases) are tagged
with the project version of their commit, `YYYY-MM-DD.abcdef0`: its committer date in UTC and the
first seven characters of its sha (`scripts/project-version`), usable as `tag = "<version>"`; the
crates' Cargo version, which `metal2vulkan --version` prints, does not follow it.

Features of `metal2vulkan`, none needed by the library:

- `serde`: serialization of the API's plain-data values.
- `ash`: conversions to and from `ash::vk`, and `DeviceDescription::query`, which reads a physical
  device.
- `cli`: the `metal2vulkan` command (enables `serde`).

Requirements: Rust 1.98 or newer. The libraries run no external tool. The runtime opens the Vulkan
loader at run time.

## Library

The flow follows Metal's object lifecycle: describe the device, parse a library, compile a
pipeline, then bind each dispatch or draw by the pipeline's interface.

```rust
// The Vulkan device to compile for, as a Khronos profiles JSON describes it.
let json = std::fs::read_to_string(repository(profile))?;
let description = DeviceDescription::from_khronos_json(&json, None)?;
let device = Device::from_queries(description)?;

// The library, from a metallib or AIR bitcode, and the functions it holds.
let library = Library::parse(&std::fs::read(repository(air))?)?;
for function in library.functions() {
    println!("{} ({:?})", function.name, function.stage);
}

// The pipeline of one kernel.
let kernel = FunctionDescriptor::new(library.function("add_arrays")?);
let descriptor = ComputePipelineDescriptor::new(StageSource::Function(kernel));
let pipeline = device.compile_compute_pipeline(&descriptor, &Budget::standard())?;

// Create the Vulkan objects from these, and bind each dispatch by the interface.
println!("{} SPIR-V words", pipeline.stage.spirv.len());
```

The whole program is
[`examples/compile_kernel.rs`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan/examples/compile_kernel.rs)
(`cargo run -p metal2vulkan --example compile_kernel`). [docs/API.md](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/API.md) walks the whole
API. For the runtime, start at [its README](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-runtime/README.md).

## Command line

```sh
cargo install --git https://github.com/steelbrain/metal2vulkan metal2vulkan --features cli
```

`metal2vulkan INPUT OUTPUT.spv --profile DEVICE.json --function NAME` compiles one pipeline of a
metallib, an AIR bitcode module or an LLVM text module (`.ll`). [The command
line](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/COMMAND-LINE.md) has render pipelines, the options, the exit codes and the repro
bundles.

## Documentation

[docs/README.md](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/README.md) lists every page. The ones to start with:

| Page | Read it when |
|---|---|
| [The API](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/API.md) | You use the translator |
| [Runtime README](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-runtime/README.md) | You use the Metal API on Vulkan |
| [Integrating](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/HOWTO.md) | You integrate: tools, caching, failures, isolation |
| [Metal API coverage](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/METAL-COVERAGE.md) | You ask whether a Metal API item is covered |
| [Refusals](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/REFUSALS.md) | You ask what Metal accepts that the code refuses |
| [CONTRIBUTING.md](https://github.com/steelbrain/metal2vulkan/blob/HEAD/CONTRIBUTING.md) | You build and test the repository |

`cargo doc --workspace --all-features --open` documents every public item; each runtime item names
its Metal counterpart.

## Shaders in this repository

The repository ships no third-party shaders. Tests use synthetic fixtures written for it. Passing
`spirv-val` shows a module is valid, not that it computes what Metal computes; that claim needs the
authored validation cases ([docs/VALIDATION.md](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/VALIDATION.md)).

## License

metal2vulkan is dual-licensed: you can redistribute it and/or modify it under the terms of either
of these licenses, at your choice ([LICENSE](https://github.com/steelbrain/metal2vulkan/blob/HEAD/LICENSE)):

- the [GNU General Public License, version 2](https://github.com/steelbrain/metal2vulkan/blob/HEAD/LICENSE-GPL-2.0), or (at your option) any later
  version;
- the [GNU Lesser General Public License, version 3](https://github.com/steelbrain/metal2vulkan/blob/HEAD/LICENSE-LGPL-3.0), or (at your option) any
  later version. It incorporates the terms of the
  [GNU General Public License, version 3](https://github.com/steelbrain/metal2vulkan/blob/HEAD/LICENSE-GPL-3.0).

As an SPDX expression: `GPL-2.0-or-later OR LGPL-3.0-or-later`. Each published crate carries the
notice and the three texts.

Metal is a trademark of Apple Inc. metal2vulkan is an independent project and is not affiliated
with, sponsored by, or endorsed by Apple Inc.
