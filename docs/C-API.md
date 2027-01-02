# The C interface

`metal2vulkan-capi` is the translator for programs that are not in Rust: a C header, a shared and a
static library, and the files pkg-config and CMake find them by. It compiles compute and render
pipelines of a metallib or an AIR module to SPIR-V for a described Vulkan device and says all a
program needs to make the Vulkan pipeline and to bind it. Mesh and tile pipelines, reflection and the
runtime are not in it yet; [C-API-COVERAGE.md](C-API-COVERAGE.md) lists every item of
[the translator's Rust API](API.md) it does not reach.

The header, `include/metal2vulkan.h`, documents each function: what it does, its counterpart in Metal,
who destroys what it gives, and which threads may call it. It is C99, and C++ takes it as it is.

## Install

Each weekly [release](https://github.com/steelbrain/metal2vulkan/releases) holds the package built for
Linux (x86-64 and ARM64, glibc 2.28 or later), macOS 11 or later (Apple silicon and Intel) and Windows
(x86-64, for MSVC): an archive a target, to unpack where you like, and `SHA256SUMS`. A target whose build
failed that week is named in the release's notes.

From the repository, with Rust (`rust-toolchain.toml` names the toolchain, which `rustup` fetches)
and a C compiler:

```sh
scripts/capi-install --prefix "$HOME/m2v"
```

On Windows, which has no `sh`, the same program:

```sh
cargo run --release -p metal2vulkan-capi --bin capi-install -- --prefix C:\m2v
```

Under the prefix, which can be moved as a whole:

| File | What it is |
|---|---|
| `include/metal2vulkan.h` | The header |
| `lib/libmetal2vulkan.so`, `.dylib`; `bin/metal2vulkan.dll` with `lib/metal2vulkan.dll.lib` | The shared library |
| `lib/libmetal2vulkan.a`; `lib/metal2vulkan.lib` | The static library |
| `lib/pkgconfig/metal2vulkan.pc` | For pkg-config |
| `lib/cmake/metal2vulkan/` | For CMake: the targets `metal2vulkan::metal2vulkan` and `metal2vulkan::static` |
| `share/metal2vulkan/` | The example below, the licenses, and the notices of what the libraries hold of others |

## A first program

[`examples/compute.c`](../crates/metal2vulkan-capi/examples/compute.c), installed as
`share/metal2vulkan/examples/compute.c`, translates a kernel and prints its SPIR-V's size, its
specialization constants, its descriptor sets and the values it pushes:

```sh
export PKG_CONFIG_PATH="$HOME/m2v/lib/pkgconfig"
cc "$HOME/m2v/share/metal2vulkan/examples/compute.c" \
    $(pkg-config --cflags --libs metal2vulkan) -Wl,-rpath,"$HOME/m2v/lib" -o compute
./compute crates/metal2vulkan-validation/fixtures/public/guide/add_arrays.air add_arrays \
    crates/metal2vulkan-validation/profiles/lavapipe.json
```

With CMake, `-DCMAKE_PREFIX_PATH="$HOME/m2v"` and:

```cmake
find_package(metal2vulkan 0.2 REQUIRED)
target_link_libraries(compute metal2vulkan::metal2vulkan)
```

Its steps are those of any program:

1. Describe the device: `m2v_device_description_create_from_vulkan` asks a `VkPhysicalDevice`, and
   `m2v_device_description_create_from_json` reads what `vulkaninfo --json` wrote.
2. Choose what to enable: `m2v_device_description_create_recommended_enables` gives the features and
   extensions by Vulkan's names. Enable them at `vkCreateDevice`, and say which with
   `m2v_device_description_set_enabled`.
3. `m2v_device_create`, `m2v_library_create`, `m2v_library_create_function`.
4. Fill an `M2VComputePipelineDescriptor` and call `m2v_device_create_compute_pipeline`, or an
   `M2VRenderPipelineDescriptor` and `m2v_device_create_render_pipeline`. Both give an
   `M2VPipeline`.
5. Read the pipeline: each stage's SPIR-V and entry point, the descriptor sets and push constant
   ranges of the pipeline layout, and the values to push; of a render pipeline also its fixed state
   and vertex input. `m2v_specialize` gives the words of a shader module for the values of its
   specialization constants.

What each push field and each fact in `m2v_pipeline_get_dependency` asks of the program is in
[API.md, section 5](API.md): the C names are the Rust ones.

## The rules

**Status and error.** A function that can fail returns an `M2VStatus`. Its last parameter, where it
has one of the type `M2VError **`, takes an object with the details: the kind, the refused feature,
the place in the input, what the device lacks, and a message for a person. It may be `NULL`. A
failure writes nothing but the error.

**Ownership.** What a function with `create` in its name writes at `out` is the caller's, who destroys
it once with the handle's own `m2v_..._destroy`. No handle needs another to stay alive, so they are
destroyed in any order. Text and memory a function gives belong to the handle it was asked of and
last as long as it does. Memory the caller gives is read during the call alone.

**Threads.** Libraries, functions, devices, pipelines, errors, blobs and cancel tokens never change,
and any number of threads may use one at once. A device description, an enable set and a set of
constant values are changed by one thread at a time. The library has no global state.

**Structures.** Set a structure to zeros and its first member to its size, which `M2V_INIT(&it)` does.
Zeros are Metal's defaults. A program runs unchanged with a later library of the same minor version,
whose structures may be longer.

**Mistakes.** `NULL` where an object is wanted is `M2VStatusInvalidArgument`. A handle that is
destroyed, or is none, is undefined behaviour, as it is in C. A fault of the library's own never ends
the program: it is `M2VStatusPanic`, and the objects of the call can still be destroyed.

**Enumerations.** Metal's have Metal's numbers and its names with `M2V` for `MTL`; Vulkan's are
numbers as Vulkan has them, and the header takes none of Vulkan's. Of the rest, 0 is `...Other`: a
value this version has no number for. Numbers never change or are reused.

## Versions

The C interface has the version of the crates. Before 1.0 a new minor version may change it, and
the shared library's name on Linux and macOS says so (`libmetal2vulkan.so.0.2`,
`libmetal2vulkan.0.2.dylib`), so that a program never loads another. `m2v_version()` is the
loaded library's version and `M2V_VERSION` the header's:

```c
if (m2v_version() >> 12 != M2V_VERSION >> 12 || m2v_version() < M2V_VERSION) { /* another library */ }
```

An artifact (`m2v_pipeline_create_artifact`) is read only by a library with the same
`m2v_semantics_version()` and `m2v_artifact_format_version()`. Any other refuses it with
`M2VStatusInvalidArtifact`.

## Shared or static

Use the shared library where you can. It exports the functions of the header and no other name. The
static library holds Rust's standard library, so a program that links it and another static library
made with Rust can have two copies of the same symbols, and the linker refuses them. Its own needs of
the system are in the `.pc` file's `Libs.private` and in the CMake target.
