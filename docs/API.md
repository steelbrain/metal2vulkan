# The API

`metal2vulkan` compiles Metal AIR into Vulkan pipelines through an API shaped like Metal's object
lifecycle. You hand it Metal-shaped inputs (a device description, a library, pipeline
descriptors, what a draw or dispatch binds) and get back plain data to create and record Vulkan
objects with: SPIR-V per stage, one pipeline layout, fixed-function state, and per-draw descriptor
writes and push-constant bytes. You never parse AIR, never patch SPIR-V, never derive binding
numbers from Metal indices, and never classify errors by message text.

This guide walks the flow on the repository's own fixtures. Every `rust` block is quoted from
[`examples/api_preview.rs`](../crates/metal2vulkan/examples/api_preview.rs), which the test suite
runs (`tests/api_preview_example.rs` fails when a block here stops matching it). [Precision notes](PRECISION-NOTES.md) and [Accepted differences](ACCEPTED-DIFFERENCES.md) also cover the runtime crate (`metal2vulkan-runtime`). The runtime's own guide is [its README](../crates/metal2vulkan-runtime/README.md).
For recovery after a refused commit, see
[queues, command buffers and events](runtime/QUEUES.md).
`CommandBuffer::give_up` retires just that buffer. `CommandQueue::abandon` can end other work too.

## Stability

- **No feature needed.** Feature `ash` adds conversions to `ash::vk` and
  `DeviceDescription::query`; `serde` serializes the plain-data values; `cli` builds the command.
- **Frozen names, additive changes.** The surface is the items at the roots of `error`, `device`,
  `library`, `reflection`, `pipeline`, `bind`, `cache`, `metal` (with `metal::{format, sampler,
  state, vertex}`), `vk` and `ash_interop`, plus `Budget` and `CancelToken` at the crate root.
  `tests/api_surface.rs` pins every name. Structs and enums are `#[non_exhaustive]` or opaque, so
  build values with `new`, `Default` or constants, assign fields, and match with a wildcard arm.
  The exceptions are exhaustive on purpose: keys and Vulkan structs (`SlotRef`, `ResourceSlot`,
  `ApiVersion`, ...), and the enums a consumer must interpret completely to bind and draw
  correctly (`StageSource`, `SlotClass`, `VertexStride`, `PrecisionNote`, and Metal's `PrimitiveType`, `IndexType`, `CullMode`, `Winding`
  and `TextureType`), where a new variant breaks your build on purpose.
- **Semver** covers this surface from 0.2.0 (still `0.x`: a breaking change bumps the minor
  version).
- **Not API**: anything the reference does not show. Hidden items, every submodule of `library`,
  `pipeline`, `bind` and `device` (write `pipeline::SlotRef`, never `pipeline::sym::SlotRef`), and
  the translator core are private.
- **The AIR front end** (container, bitcode reader, typed IR, metadata ABI, intrinsics,
  canonicalization) is the `metal2vulkan-air` crate, pinned exactly. The input and budget errors
  this crate re-exports are that crate's types.

`scripts/api-docs` renders the reference of exactly this surface (add `--open` to open it); it
fails when a page links to a hidden or internal item, and when a page of `docs/`, the README or the runtime's README names a lab job's id.

## Run the tour

```sh
PATH=/opt/homebrew/opt/llvm/bin:$PATH cargo run -p metal2vulkan --example api_preview
```

No GPU is involved. The fixtures are committed as LLVM text, so the example assembles them with
`llvm-as` first; the API itself reads bitcode only.

## 1. A device

A `DeviceDescription` states the Vulkan physical device as you create it: API version, enabled
features and extensions, limits, subgroup and float-controls properties, format support and the
driver's identity. Three ways to get one:

- `DeviceDescription::from_khronos_json(json, profile_name)` reads a Khronos profiles JSON. The
  tour uses the committed profiles under `crates/metal2vulkan-validation/profiles/`, from a bare
  Vulkan 1.2 device to desktop GPUs and MoltenVK.
- `unsafe DeviceDescription::query(&instance, physical_device, instance_api_version)` (feature
  `ash`) reads a physical device. That is what it supports: enable at least
  `description.recommended_enables()` at `vkCreateDevice`, then pass
  `with_enabled(&enabled)` so the description states what is enabled. `with_enabled` refuses a set
  that breaks one of Vulkan's co-enable rules, naming its VUID. The recommendation keeps those
  rules itself. It names neither `robustBufferAccess` nor `robustBufferAccess2`: the translator
  reads neither, and checks a buffer access at a run-time offset in the shader ([The forms](FORMS.md#the-forms)).
  If you enable `robustBufferAccess` yourself on a device that does not report
  `robustBufferAccessUpdateAfterBind`, leave out the buffer update-after-bind features the
  recommendation holds (VUID-VkDeviceCreateInfo-robustBufferAccess-10247); a device made without the
  texel-buffer ones refuses every texture buffer, naming the feature it lacks.
  `VkFeature::exposure()` and `VkExtension::requires(version)` say where each feature lives at the
  device's version, to chain the create info.
- Build one field by field.

No Vulkan query states a driver's faults. Those the translator can keep clear of are fields for the
consumer that knows its driver to have them: `quantize_to_f16_unusable`, false unless set, says that
a module holding `OpQuantizeToF16` may end the process in the driver's compiler (reported of
NVIDIA's 528.24 and 536.25 on a Tesla P4, [issue
154](https://github.com/steelbrain/metal2vulkan/issues/154)). A device without `shaderFloat16` then
rounds a `half` by integer arithmetic. `counter_sums_unusable`, false unless set, says that a loop
that only adds up 64-bit numbers which count up themselves (`s += i`) may end the process in the
driver's compiler (NVIDIA's 615.71.09 on an RTX 5080 Laptop GPU). The two halves of such a sum are
then added apart, to the same number. `integer_bounds_misread`, false unless set, says that the
driver's compiler takes the largest number a product by a constant can be too low and drops a mask or a
comparison by it (Mesa's Intel and Radeon drivers from 26.2.0 to 26.2.6 and at 26.3.0). A module then
computes such a product, where the low bound decides something wrongly, in a form without one, to the
same bits. `loop_bools_misread`, false unless set, says that the driver's compiler reads a `bool` that a
loop carries wrong in some shaders (Mesa's Intel driver, measured at 26.2.6 on an Iris Xe). A module
then keeps each `bool` that a loop carries as a 32-bit number. The runtime sets the four by its
driver-bug table.

Nor does one state where you keep your vertex buffers. `vertex_buffers_across_bus`, false unless set,
says that they may lie in memory the device reads across its bus, as Shared memory does where the
device has memory of its own. Fixed-function vertex input may read them there far slower than a
shader's loads do, so every vertex function then fetches all its attributes itself (`vertex_input`
in section 4). The runtime sets it where Vulkan's device type is neither integrated nor a CPU.

```rust
let description = DeviceDescription::from_khronos_json(&json, None)?;
let device = Device::from_queries(description)?;
```

`Device::from_queries` needs no Vulkan device: it derives the profile from the description's
queries alone, reading no vendor, device or driver identity. It refuses a device below Vulkan 1.2,
a description whose `maxPushConstantsSize` is below 128 bytes, Vulkan's least and the least push
window a stage is lowered for (`Unsupported{PushWindow}`, a `Limit` of `MaxPushConstantsSize`),
and an inconsistent description. The push window is the device's `maxPushConstantsSize`
up to 256 bytes (`DeviceProfile::push_window`, section 5). A
`Device` is cheap to clone; every compile takes it.

The guide's examples are quoted from `examples/api_preview.rs`. Its tour device compiles under
the identity domains, as every device does; the consumer pushes their fields itself (a texture's or sampler's resource ID in
`PushField::SlotGuestBase`, `PushField::ConstexprSampler`, `PushField::FetchedColor`,
`PushField::TessellationFactorAddress`, the indirect commands' `PushField::IndirectRange`,
`IndirectSequence`, `IndirectBase`, `IndirectRecords` and `IndirectLayout`, and `ZeroAddress`, `BicubicTexels`,
`PrivateArenaAddress` and `ConstantDataAddress`).

### What the device answers

```rust
let device = runtime_device("moltenvk-m3")?;
let enables = device.required_enables();
// ...
hex(&device.profile().fingerprint()),
// ...
println!("  Metal properties: {:?}", device.metal_properties());
```

- `required_enables()`: everything an artifact compiled for this device can need enabled.
- `metal_properties()`: the answers to the guest's device queries (thread execution width,
  threadgroup limits, argument-buffer and read-write texture tiers, ...).
- `profile().fingerprint()`: a hash of every profile field. Every cache key
  includes it, so an artifact never serves another device; `quantize_to_f16_unusable`,
  `counter_sums_unusable`, `integer_bounds_misread`, `loop_bools_misread` and
  `vertex_buffers_across_bus` each move it where they are true. Facts that follow the machine's memory
  (`DeviceDescription::allocation`: `maxMemoryAllocationSize`, `maxBufferSize`) are not profile
  fields, so two machines that differ only there share artifacts.
- `profile().spirv_validation()`: the `spirv-val` environments and relaxations every module for
  the device is valid under. The command line runs exactly these.
- The profile's facts: `enabled()`, `limits()`, `images()`, `fragment()`, `descriptors()`,
  its `subgroups()` model and `simd_tier(...)`, and the bytes of Function storage a thread holds
  (`function_storage()`: the 16 KiB floor on every device, past which a vertex,
  fragment, object or mesh function runs with `FunctionStorageAssumed` up to 192 KiB, and a kernel
  keeps its private memory in the runtime's).

### Driver behavior

Where Vulkan leaves an answer to the driver, the profile takes the device's own answer, recorded
as a precision note, or, where the answer decides a capability, its emulation or a refusal.
`Device::from_queries` reads no driver identity, so no answer is taken as Metal's because a driver
was measured to give it.

Metal semantics the translation keeps on every device, beyond Vulkan's: Metal's 32-lane
simdgroups. `fneg` and
`fabs` are the device's `OpFNegate` and `FAbs`, so a NaN's payload and a denormal are the
device's (`native-nan-encoding`, `device-denormals`). A NaN's bits, the
operand `fmin`, `fmax`, `min3`, `max3`, `clamp` and `saturate` pick beside a NaN or between two
zeros, a `half` read from its bits, which is the device's widening on every device (a NaN's
bits, and a denormal on a device that may flush 16-bit ones), and a `half` rounded from a value
below the smallest normal `half` on a device without `shaderFloat16` (its `OpQuantizeToF16`'s
zero; Metal's value where the description says that instruction is unusable) are the device's, each
recorded as a precision note.

## 2. A library

`Library::parse` takes a metallib, a bitcode wrapper or a raw AIR module; `Library::from_air`
takes the last two. LLVM text is not an input: assemble `.ll` with `llvm-as` first. Listing
functions decodes nothing. A module's intersection functions are listed
(`FunctionStage::Intersection`), and a pipeline of one is `Unsupported(Stage(6))`; so is loading a
module where one takes a buffer, a function table, a ray payload or an argument a function constant
gates, which are not read.

```rust
let sampling = Library::from_air(&fixture_bitcode("sampling")?)?;
for info in sampling.functions() {
    println!("library: {} ({:?})", info.name, info.stage);
}
```

- `library.function(name)` finds a function like `newFunctionWithName:`; a missing name is
  `Error::InvalidDescriptor(EntryNotFound)`.
- A metallib function's `info.air_hash` is the SHA-256 of its bitcode, its content key. In every
  library but a Core Image kernel library it is the function's `HASH` tag, checked against the
  bitcode: a mismatch is `InvalidInput(Container(HashMismatch))`, though Metal checks no `HASH`
  and loads such a library. A Core Image kernel library (file type 1, `metallib -cikernel`)
  lists its kernels as extern functions (`FunctionStage::Extern`, no stage) over one module, and
  Apple's toolchain writes them a `HASH` that, for some modules, is not that module's SHA-256
  (what it digests is not known); Core Image's own libraries are such. Its `HASH` is read as 32
  bytes and kept as read, and `air_hash` is the module's SHA-256, computed. The conformance
  crate's `probes/metallib_function_hashes.m` measures what Metal answers for both kinds of
  library.
- `function.reflection(&budget)` answers as `reflectionForFunctionWithName:` does: the function's
  arguments in declaration order with their types, access, indices and use, in Metal's shape
  (module `reflection`). It is `None` for a metallib function whose library carries no reflection,
  where Metal answers nil. An argument whose Metal answer was not measured is
  `Unsupported(Feature::Reflection)`.
- A buffer whose type AIR does not name, as Apple's OpenGL front end leaves them, answers
  everything else that is stated of it: place, access, use, size, alignment and, where it has them,
  a structure's members. Its data type is then `DataType::None`, as it is for `void`. Metal gives no
  answer for such a function.
- A size or an alignment that AIR does not state of a buffer or of threadgroup memory is 0, each
  without the other, whether or not its type is named (4 is the least alignment of a `constant`
  buffer). Apple's OpenGL front end states neither of a uniform block, which it names `uchar`; its
  length stands elsewhere in the metadata. Metal answers the same. Nothing says how long such a
  buffer has to be, so 0 is no length to bind it by.
- A buffer that describes a structure and states no size or no alignment, and a texture or an
  attribute whose type is not named, are `Unsupported(Feature::Reflection)`; the function
  translates, and a pipeline is made of it, all the same.
- A buffer whose elements are handles themselves (`constant texture2d<float> (&)[]`), a rate map's
  data (`constant rasterization_rate_map_data &`) and a structure the program only declares answer
  `DataType::None`, and a function table its own type, with the size and the alignment AIR states: 8
  of a handle, and 0 where it states none.
- A pipeline descriptor's `reflection(&budget)` answers what the `reflection:` out-parameter of
  Metal's creation call does.
- A struct that points to its own type, or to one that leads back to it (a list, a tree), answers
  at every depth, as Metal's `MTLStructType` does: a type borrows its binding, which holds each
  struct once, and a program that follows the pointers sets its own depth.
  `element_is_argument_buffer` is false for a pointer that leads back to a struct the walk came
  through, as Metal answers. A binding's `serde` form names such a struct by its place in the
  binding's list (`structs`), so it has an end too. A struct that holds itself by value is no
  layout, and metadata that states one is `AbiError::BadValue`.
- **Known gap: one member without a described type takes the whole reflection with it.** Where an
  argument buffer holds a member to which AIR gives no argument index, the answer for the function
  and for every pipeline made of it is `Unsupported(Feature::Reflection)`, naming the member's type:
  none of the function's other arguments is answered, nor the pipeline's other stages. Apple's
  compiler gave every member an index in each shape measured. A library's answer has the same gap
  where a function constant computes an argument's index; the pipeline's answer gives that one.
- A structure with pointers or resources in it that a function takes as a reference to an array of no
  length (`constant T (&)[]`) is plain data to AIR, which states each such member's place and the
  name of the type it leads to. The answer is Metal's: the member has that type where it is a
  number, a vector, a matrix or a function table (`device uint *` is `DataType::UInt`), and
  `DataType::None` where it is anything else, a tensor among them, and no pointer, texture or
  argument index.
- `function.argument_buffer_layout(index, &constants, &budget)` gives the layout of the argument
  buffer the function takes at a buffer index, as `newArgumentEncoderWithBufferIndex:` encodes it:
  its length, alignment, and each argument's offset and type by `[[id(n)]]`. A pointer to an
  argument buffer has that buffer's layout, but for one that leads back to a struct it was reached
  through, for which Metal makes no nested encoder either.
  `ArgumentBufferLayout::from_descriptors` gives the layout `newArgumentEncoderWithArguments:`
  makes of a list of `ArgumentDescriptor`s. Each argument is 8 bytes: a buffer's address plus
  offset, or a resource ID.
- `function.properties(&budget)` answers what `MTLFunction` states about the function.
- A library keeps each module in an allocation of its own, which its functions share, and every
  other loaded byte in one more. `library.bytes()` assembles them into an owned buffer equal to the
  loaded bytes (of a universal file, its AIR slice), and `library.content_hash()` is their SHA-256.
  A function keeps its own module and its library's function table, not its library, as Metal's
  `MTLFunction` names none: `function.library()` is the library while a `Library` value of it lives
  and `None` after, `function.library_content_hash()` is the library's content hash either way, and
  `function.bitcode()` is the function's own module (a metallib function's wrapped module, a bare
  module's whole module, a dynamic library's one module). A holder of functions, such as a pipeline
  state, therefore keeps their modules alone once the library is released, and the same allocation
  as the library while it lives. The bytes of `bitcode()` and `bytes()` are the guest's shaders: a
  file written from them is guest data, never committed or sent anywhere.

### One entry of a bare module

A tool that holds bitcode and an entry name, not a library, compiles through the profile:

```rust
let bitcode = fixture_bitcode("sampling")?;
let entry = EntryDescriptor::new(&bitcode, EntryRef::Name("sample_level"));
let profile = device.profile();
let (compiled, report) = profile.compile_entry(&entry, &LoweringInputs::new(), &budget);
let alone = profile.link_standalone(&compiled?)?;
```

`link_standalone` links the function with no partner stage. The report says what the compile cost
against its budget, whether it succeeded or not.

## 3. A compute pipeline

Descriptors mirror Metal's. Each stage is a `StageSource`: a `FunctionDescriptor` to compile (a
function, its constant values, the functions it links) or a `CompiledFunction` to link as it is.
Every compile takes a `Budget`:

```rust
let cancel = CancelToken::new();
let mut budget = Budget::standard();
budget.cancel = Some(cancel.clone());
let kernel = FunctionDescriptor::new(sampling.function("sample_level")?);
let descriptor = ComputePipelineDescriptor::new(StageSource::Function(kernel));
let pipeline = device.compile_compute_pipeline(&descriptor, &budget)?;
```

`Budget::standard()` is a 20-second deadline. `cancel.cancel()` from any thread ends the attempt
at its next poll point with `Error::Cancelled`; a passed deadline is `Error::Budget`. Both are
transient. Deterministic caps (work units, a memory ledger, structural limits) apply whatever the
budget, and exceeding one is `Error::LimitExceeded`, permanent for that input.

A `ComputePipeline` is immutable plain data:

- `stage`: a `StageModule` (SPIR-V 1.5 words valid for the device, the entry point, specialization
  constants, a required subgroup size and stage flags, precision notes, `private_bytes`, the
  private memory a thread keeps, as `StageInterface::private_bytes` states it too, `constant_data`,
  the constants the consumer holds for the stage, and `stats`, what the module contains);
- `layout`: the pipeline layout, dense and complete; create it as it is;
- `interface`, `dependencies`: what it binds and what bind-time state it depends on (section 5);
- `metal_info`: answers to Metal's per-pipeline queries (`maxTotalThreadsPerThreadgroup`, ...);
- `requirements`: what the device must have enabled.

Do not create the compute `VkPipeline` from `stage` alone: its specialization defaults are
placeholders (a kernel's local size is 1). Create each pipeline with the values its dispatch
gives the specialization constants' keys, and with the stage's `stage_flags` and
`required_subgroup_size`. Every key a kernel's threadgroup size decides comes from one call,
`pipeline::threadgroup_constants(size)`: `SpecKey::LocalSize` on each axis, `FlatLocalSize`,
`DeepThreadgroup` and the `WorkgroupSize` parts on each axis. Write each of them the stage
declares from it, never one alone: a kernel that declares `DeepThreadgroup` takes its Vulkan
workgroup from the `WorkgroupSize` parts only, so one given its `LocalSize` without them runs
workgroups of the parts' defaults. Hand the driver those values as fixed constants, not as a
`VkSpecializationInfo`: `pipeline::specialize(words, values)`, with `values` the `(SpecId, bits)`
of each constant, gives the stage's words with each specialization constant the plain constant of
its value (its default where `values` names none), each `OpSpecConstantOp` the constant it
computes, and a kernel's workgroup size its entry point's `LocalSize` literals in place of the
`WorkgroupSize` composite, which is what Vulkan defines specialization as
(VUID-VkPipelineShaderStageCreateInfo-pSpecializationInfo-06849). Make the shader module of those
words and create the pipeline with no specialization, so no driver sizes a workgroup or an array
from a constant's default. A required subgroup size needs `subgroupSizeControl` and the stage in
`requiredSubgroupSizeStages`; full subgroups need `computeFullSubgroups`; a size that varies
(`ALLOW_VARYING_SUBGROUP_SIZE`) needs `subgroupSizeControl`. A pipeline compiled for
one device pins only what that device can take; `DeviceProfile::check` tells whether another
device can.

An emulated kernel exchanges values through a scratch in threadgroup memory beside its own. Where
its static threadgroup array leaves no room for one simdgroup's scratch, each thread saves words of
that array, exchanges through them and restores them between workgroup barriers, four barriers more
an exchange. The array must hold the exchange at the device's maximum thread count, beside no
`[[threadgroup(n)]]` argument and no imageblock; any other such kernel is refused
(`ThreadgroupMemorySize`). Borrowed words add no bytes to a dispatch's threadgroup memory.

A kernel whose simdgroups run on 32-lane subgroups pins a required size of 32 with full subgroups.
On a device whose compiler chooses a kernel's SIMD width between a `minSubgroupSize` below 32 and a
`maxSubgroupSize` of 32 (ANV), that pin compiles the kernel in the device's widest mode, where each
lane's value takes four times the registers of the narrowest one. A kernel whose entry, inlined,
holds more than 256 AIR instructions and whose values are estimated to hold more than 36 32-bit
words at once (live intervals over the body in layout order, a value read in a loop held to the
loop's end) takes the emulated simdgroup tier there instead: each simdgroup is 32 consecutive
threads, its operations go through workgroup memory and workgroup barriers, and its module pins no
subgroup size, so the driver chooses the width. Both forms are exact. The compiled stage's strategy
census (`StageModule::strategies`) holds `simd.emulated.widest-pin` for such a kernel. A kernel
the emulated tier refuses (a 64-bit exchange, or a scratch that does not fit beside its threadgroup
memory) keeps the pin.

On such a device a kernel of 8x8 products takes that tier too, whatever its size: one whose only
simdgroup operations, barriers included, are 8x8 matrix or `agx2` multiply-adds that every thread of
the threadgroup makes together, and whose body and each of its loops hold a product, at most 2 memory
operations and calls for each beside the matrices' own loads and stores, and at most 128 instructions
for each. It does so where the device's shared memory holds the products' scratch (512 bytes for each
32 threads) for the most threads a threadgroup has beside the 32 KiB of threadgroup memory Metal
allows, 48 KiB in all, so no dispatch the pin runs is refused.

The bounds were measured on one card, an Iris Xe (RPL-P, ANV, Mesa 26.2.6), with authored kernels:
live `float` accumulators over a number of steps, each of which loads a `float` from a bound buffer
or through one of the pointers the kernel loaded first, applies its operation to one accumulator and
updates every one. The GPU time of a dispatch of 65,536 threads in threadgroups of 64, the median of
9 alternating rounds, averaged over two passes:

| each step | accumulators | loaded pointers | steps | instructions | words | GPU µs, pinned | emulated | the rule |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| shuffle | 16 | 0 | 32 | 1,284 | 25 | 118 | 92 | pinned |
| shuffle | 26 | 0 | 32 | 1,944 | 35 | 190 | 135 | pinned |
| shuffle | 30 | 0 | 32 | 2,208 | 39 | 3,525 | 149 | emulated |
| sum | 26 | 0 | 32 | 1,944 | 35 | 305 | 349 | pinned |
| sum | 32 | 0 | 32 | 2,340 | 41 | 2,980 | 368 | emulated |
| shuffle | 8 | 3 | 32 | 762 | 45 | 108 | 85 | emulated |
| three maxima | 4 | 3 | 16 | 322 | 43 | 84 | 565 | emulated |

The pinned form spills from an estimate of about 35 to 39 words. Creation
(`vkCreateComputePipelines`) took at most 40 ms in either form. The rule weighs neither the kind nor
the number of the simdgroup operations, so it does not always take the faster form: the last row is
one it slows, and the runtime's [Known gaps of pipeline states](runtime/COMPUTE-PIPELINE-GAPS.md) has the figures. The estimate
costs time linear in the body.

The bounds of the kernels of products were measured on the same card alone, with 307 cases of
kernels with `float` and `half` products, each at a threadgroup size of 32 to 1,024 threads. The
build timed took three memory operations for each product, where one case was level; the 95 cases
the rule takes at two run 1.11 to 4.6 times as fast emulated as pinned, computed from that run's
rows: one product 33.2 µs pinned and 12.4 emulated in threadgroups of 64, 33.4 and 25.1 in
threadgroups of 1,024, and 19 products 561.6 and 143.5 in threadgroups of 64. Past them other work
outweighs the products: one product and 32 loads take 56.8 µs pinned and 65.6 emulated in
threadgroups of 1,024.

The 32 lanes are needed only by operations that read outside a quad. A kernel whose every cross-lane
operation is a quad operation (no simdgroup operation, multiply-add, or simdgroup barrier or fence,
and no shuffle-and-fill by a constant modulo above 4, which Metal fills past the quad) pins nothing
where the kernel stage runs full subgroups, can take a size, and has a narrowest size below 32 lanes
and at least 4 and a widest of at most 32 (ANV's 8 to 32, lavapipe's 8): it takes its quads from the
subgroup at the size the device gives, with full subgroups, `ALLOW_VARYING_SUBGROUP_SIZE` and a
local size that is a multiple of `maxSubgroupSize`. A quad is four lanes of one subgroup at every
such size (Vulkan 9.27.9), so its answers do not change, and the widest mode is not weighed for it.
The pin to 32 stays where 32 is the device's narrowest size (NVIDIA's 32, RDNA's 32 to 64); a device
whose compute stage takes no size runs the API's `subgroupSize`.


On the emulated tier, a simdgroup operation or barrier in a block whose control flow differs
between threads is walked predicated: each thread carries a live flag, the threads that do not run
the block take part in its exchanges as inactive lanes, and a loop that holds one votes on its
exit. A block that the threads' positions alone make differ (`thread_position_in_threadgroup` or
`thread_position_in_grid`, read by lane) is walked predicated at every threadgroup size. On the
Iris Xe, an authored kernel of four shuffles each way and a simdgroup sum in a loop of 8 to 11
trips, in threadgroups of 8 x 1 x 16, ran 1.14 to 2.16 times the GPU time predicated (its trip
count read from `thread_position_in_grid.y`) as with the same trip counts read from
`threadgroup_position_in_grid.y`, over four sizes from 46 to 126 estimated words (one run each),
with the same bits.

### What the module contains

Every stage states the size and shape of its module, counted by the verifier that runs on every
translation, in every build: `stage.stats`, a `ModuleStats`. A function compiled on its own states
the same counts as `module_stats()`, before it is linked. Reading them is how a caller watches the
size of what it hands a driver, and what in it grew.

```rust
let stats = pipeline.stage.stats;
println!(
    "{} blocks, {} instructions",
    stats.blocks, stats.instructions
);
assert!(stats.reachable_blocks <= stats.blocks);
```

- `blocks` and `instructions` are the module's size: a larger module costs more to compile on the
  drivers measured. Canonicalization inlines every direct call before the module is emitted, so
  they count the whole program, not one function.
- `functions` -- the entry point and the functions left beside it -- says how far `blocks` stands
  for that program. A driver inlines before it charges, so a module of few functions is one whose
  blocks are the program's, while a module that calls a many-block function from many sites holds
  a program far larger than its own blocks; the two read alike in `blocks` alone.
- `entry_weight` is what the stage bound weighs: what a driver compiles once it has inlined every
  call, the entry's instructions with each call counted as its callee's body, after repeated
  regions are rolled into loops, with each subgroup instruction counted as 64 instructions, as a
  driver's compile grows with one many times faster than with any other instruction. A kernel
  past `pipeline::COMPILED_STAGE_WEIGHT` (39,014, the heaviest kernel
  measured to compile within 512 MiB of its creating process's resident growth on every driver
  measured) is one whose creation may take the host's memory: the translator makes it all the
  same, and `metal2vulkan-runtime` compiles such a kernel only in a helper process the consumer
  caps (its [Kernels past the stage bound](runtime/COMPUTE-PIPELINES.md#kernels-past-the-stage-bound), which gives the figures and the render
  stages' own bound). A kernel past the bound only because it emulates its SIMD groups is planned
  again keeping the device's widest subgroup mode pinned, as that section says.
- Compare one module against the next of the same shader, not one shader against another. Measured
  cost per block differed several-fold between a synthetic module and a real workload, so a
  per-block figure taken from one shader predicts nothing for the next; `instructions` is the
  second number for that reason.
- `constructs` (selection, switch and loop headers) and `loops` say whose blocks those are.
  Translation adds blocks of its own -- inlining, and the structurizer's layout of control flow as
  SPIR-V requires -- and the input has blocks of its own. The structurizer makes no loop the input
  does not have, so a `blocks` that has risen while `loops` holds still is translation's work or a
  changed shape of the same control flow, not new control flow in the shader.
- `reachable_blocks` is a bound, not a lever. It is never above `blocks`, and below it by the merge
  blocks SPIR-V requires a construct to declare that no path reaches -- both arms of a conditional
  inside a loop leaving the construct, say -- which the module terminates with `OpUnreachable`. The
  difference is blocks the driver still reads and no invocation runs.
- The AIR side of the comparison is yours, through `metal2vulkan-air`. For the counts the input
  itself holds, before inlining, decode it and count the blocks of each function's body
  (`metal2vulkan_air::decode`, then each `ir::Function`'s `body`); for the ones canonicalization
  produced, walk the entry `DeviceProfile::specialized_entry` gives, which is that AIR specialized
  and canonicalized. A decoded function's `ir::InstKind::Call` sites give each callee's call
  count, which is what turns its own blocks into the program inlining will make of it.

The counts are of the module `spirv` holds: the verifier counts the module it checked, and
serialization and relocation assign link numbers without adding or removing an instruction. They
are part of the encoded artifact, so a cache hit states them too, and they are left out of
`content_digest`, which already covers the words they describe.

### A kernel with `[[stage_in]]`

A kernel's `[[stage_in]]` attributes are fetched in the shader, as Metal does. The compile asks for
the stage-input descriptor it needs, and you supply it:

```rust
match device.compile_compute_pipeline(&descriptor, budget) {
    Err(Error::NeedsInput(RuntimeInput::StageInputDescriptor { attribute })) => {
        let mut stage_input = StageInputDescriptor::new();
        let fetch = StageInputAttributeDescriptor::new(AttributeFormat::Float, 0, 1);
        stage_input.attributes.insert(attribute, fetch);
        let mut layout = StageInputLayoutDescriptor::new(Some(4));
        layout.step_function = StepFunction::ThreadPositionInGridX;
        stage_input.layouts.insert(1, layout);
        descriptor.stage_input = Some(stage_input);
    }
// ...
let mut inputs = LoweringInputs::new();
inputs.stage_input = descriptor.stage_input.clone();
let compiled = device.compile_function(&kernel, &inputs, budget)?;
```

A fresh `StageInputLayoutDescriptor` steps per vertex at rate 1, as a fresh Metal layout does. A
layout stride of `None` is `MTLBufferLayoutStrideDynamic`: the stride comes from the encoder.

A kernel that takes a patch control-point input (`air.patch_control_point_input`, the input of a
post-tessellation vertex function) is refused, `InvalidInput(Abi(UnknownKey))` at that argument and
key. Metal's compiler writes that input for no kernel, and Metal makes no compute pipeline of a
kernel that takes one: on an M3 Max under macOS 27.0.1 it makes the library and the function, then
fails the pipeline with "Internal compiler error." under every compute step function. A kernel reads
vertices by index through `[[stage_in]]` under a stage-input descriptor (one element per thread), or
through buffer arguments it reads at any index.

## 4. A render pipeline

```rust
let mut vertex_descriptor = VertexDescriptor::new();
let layout = VertexBufferLayoutDescriptor::new(Some(24));
vertex_descriptor.layouts.insert(0, layout);
// ...
let mut descriptor = RenderPipelineDescriptor::new(StageSource::Function(vertex));
descriptor.fragment = Some(StageSource::Function(fragment));
descriptor.vertex_descriptor = Some(vertex_descriptor);
let color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
descriptor.color_attachments[0] = Some(color);
// ...
let pipeline = device.compile_render_pipeline(&descriptor, &Budget::standard())?;
```

A `RenderPipeline` holds:

- `stages`: vertex, then fragment when rasterization is enabled;
- `layout`: one pipeline layout for every stage;
- `vertex_input`: Vulkan bindings and attributes. Outside the identity domains every attribute is
  pulled in the shader through a checked descriptor view: nothing bounds fixed-function input
  without buffer robustness (VUID-vkCmdDraw-None-02721), which the translator never leaves an
  access to. Under the identity domains, fixed-function input fetches an unnormalized
  signed-integer format into an `int` variable and the constant step at vertex rate on a
  binding of stride 0. Where an attribute's offset or static stride exceeds the device's limit
  or breaks the format's alignment or a portability rule, the shader reads it from the buffer's
  device address. It also reads an unnormalized 8- or 16-bit integer attribute consumed as a
  float where the device lacks its `USCALED` or `SSCALED` vertex format, and a 32-bit one consumed as
  a float and a `FloatRGB9E5` one on every device. The module holds a static stride of a layout it
  reads so, and the consumer pushes one set per bind (`PushField::VertexBufferStride`). An attribute
  of 32-bit components whose offset and static stride are multiples of 4 is one aligned load, from
  the bind's address rounded down to a multiple of 4. A state made for indirect
  command buffers pulls every attribute, as every state does where the description says
  `vertex_buffers_across_bus`, and is refused for none of the device's vertex formats, divisors or
  attribute limits. For the rest link can refuse
  `Unsupported{VertexStepRate}` (a per-instance rate above 1, naming the missing
  `vertexAttributeInstanceRateDivisor` or the `maxVertexAttribDivisor` it passes; a device that
  lacks only `supportsNonZeroFirstInstance` takes the divisor, and the consumer refuses each draw
  through it at a base instance other than 0),
  `Unsupported{Format}` (a missing `VERTEX_BUFFER` format other than those scaled forms) or
  `Unsupported{VertexInputLayout}` (more fixed-function attributes or
  layouts than the device allows, or a fixed-function attribute past a nonzero static stride
  when strides are dynamic state);
- `graphics`: the fixed-function state (topology, attachment formats and blend states, sample
  count, dynamic states, input attachments, ...). Build
  `VkPipelineColorBlendStateCreateInfo::pAttachments` from `graphics.color_blend_attachments()`.

Where Metal's rules differ from Vulkan's, the pipeline gives Metal's answer:

- A color attachment no fragment output names keeps its texels (an empty write mask).
- What Metal refuses, the link refuses as `InvalidDescriptor(ColorAttachment)`: an output with
  fewer components than its attachment's channels, a blend that reads the second output without
  the first, alpha to coverage over an integer attachment 0. Function-constant values that put two
  outputs at one attachment are `InvalidDescriptor(DuplicateColorOutput)`, and values that put two
  arguments of one argument table (buffer, threadgroup memory, texture or sampler) on overlapping
  slots are `InvalidDescriptor(OverlappingArgument)`, naming the later argument, of any stage:
  Metal refuses both when it makes the function.
- `ColorAttachment`'s `metal` is how plain Metal answers the pipeline (measured on an Apple M3 Max
  under macOS 27.0.1): `MetalAnswer::NilWithError`, nil and an `NSError` (code 3), for an output or
  color input of another numeric class than its attachment, an output with fewer components, a
  blend of the second source without both outputs, and a color input or tile imageblock member of
  an attachment without a format; `MetalAnswer::EndsProcess`, Metal's descriptor validation
  asserting, for a blend into a bfloat attachment and for alpha to coverage over an integer
  attachment 0. A layer that answers as Metal does ends the process only for the second.
- On a device without `independentBlend`, attachments the function does not write copy the blend
  state of those it does; where those differ the pipeline is refused, naming the feature.
- A pipeline can name `R10Unorm_PACKED` or `RG10Unorm_PACKED` as a color output with or
  without blending. As on an Apple M4 Pro, the output must be floating point with at least one
  or two components respectively. For pipeline creation alone, `graphics` gives the attachment
  `R16_SFLOAT` or `R16G16_SFLOAT`. Neither describes the packed texels. A texture fetch of the
  attachment is refused and the runtime makes no image of either format.
- A packed 16-bit attachment (`A1BGR5Unorm`, `ABGR4Unorm`, `BGRA4Unorm`) of a format the device
  samples but does not render (the RTX 5080) renders through an `R16_UINT` view of its texture
  (`metal::format::WordAttachment`, `ColorForm::Word`; the runtime's texture is an
  image of the word's format that lists its own): the fragment function writes the word Metal
  stores and `graphics` gives the attachment that format; a pass clears it to the word of Metal's
  clear. Exact, for a write unblended (or blended one and zero). Another blend and a mask of some
  of its channels are refused as the device lacking the format. A color input of one reads the
  attachment through its texture's view of its own format, which the device decodes.
- An 8-bit sRGB attachment of one or two channels (`R8Unorm_sRGB`, `RG8Unorm_sRGB`) the device
  does not render renders through an `R8_UINT` or `R16_UINT` view of its texture the same way,
  where the device samples the format's own image (the RTX 5080 samples `R8_SRGB` and does not
  render it): the fragment function writes the bytes of the device's sRGB encode
  (`DevicePackConversion`), and a pass clears it to the codes of the sRGB transfer of the clear's
  channels in `f64`, where Metal's clear encodes through its twelve-bit table
  (`DeviceColorConversion`, which the runtime's render pass announces for every clear the device
  converts). Where the device does not sample the format's
  own image (the RTX 5080's `R8G8_SRGB`, lavapipe's `R8_SRGB` and `R8G8_SRGB`), no word serves it:
  the runtime makes no texture of the format (`Gap::TextureFormat`), and a pipeline into such an
  attachment is refused as the device lacking the format. A partial mask, and a blend of one other than one and zero, are refused as the device lacking the
  format. A color input of one reads it as any 8-bit sRGB attachment's.
- An `RGB9E5Float` attachment the device does not render (the RTX 5080) renders through an
  `R32_UINT` view of its texture: the fragment function writes Metal's word of a `float` output
  (each channel clamped to `[0, 65408]`, a NaN 0, the exponent of the largest, every mantissa
  truncated), and a pass clears it to the word of Metal's clear. Exact. Of a `half` output it
  writes the word whose mantissas are rounded half up, the exponent raised where the largest
  reaches 512, from the `float` a conversion to that `half` reads where nothing else reads the
  conversion (Metal's store rounds that `float`, with fast math and without it), and from the
  `half` otherwise: exact, but where the `half` reaches a conversion through a phi, a select, a
  lane's move, or a conversion read elsewhere too (`half-output-precision`). A blend, or a mask of
  some of its channels, is refused as the device lacking the format. A color input of one reads
  the word's value through the texture's view of its own format, exactly.
- A multisampled texture of one of these formats, on a device that samples the format but
  renders it at no count (the RTX 5080), is the runtime's `Gap::TextureFormat`: the device's image
  of a format without the colour attachment feature takes one sample alone, and the runtime holds
  no texture in its word's format, so no pass renders or resolves one.
- A `R32Float`, `RG32Float`, or `RGBA32Float` color attachment that the device can render to but
  cannot blend into can evaluate supported blend equations in the fragment stage
  (`ChannelWrite::FloatBlend`), over an ordered in-place read of the attachment. The output must
  be `float`, `half`, or a vector of up to four lanes. The attachment stays in its native 32-bit
  float format, the shader blends in 32-bit float (using IEEE 754 `NMin`/`NMax` for `Min`, `Max`,
  and `SourceAlphaSaturated`), and the pipeline disables fixed-function blending there. The
  function records `native-min-max` for those, and for a sum `device-denormals`,
  `native-nan-encoding` and, by a factor other than zero or one, `device-arithmetic`. Where native
  blending is available it stays in use.
  This path requires a non-arrayed float input at the attachment's index
  and primitive-ordered in-place reads: either `VariantKey::input_attachments` with
  `VK_EXT_rasterization_order_attachment_access` (without the feedback loop) or
  `VariantKey::tile_image_attachments` with `VK_EXT_shader_tile_image`'s coherent colour read. A
  missing or incompatible input gives `NeedsInput(OrderedColorInput)`. Blend factors that need
  constant blend color or dual-source outputs, `alphaToOneEnabled` when it affects written alpha
  or RGB factors, and `alphaToCoverageEnabled` on attachment 0 when alpha is written stay on the
  existing path. A copy between draws cannot replace the ordered read within a draw.
- A fragment function that reads a color attachment (framebuffer fetch) reads it as an input
  attachment, and the consumer records a barrier of the subpass's dependency on itself, by region,
  before each draw that reads input attachments after an earlier draw of the subpass, or its load
  operations, wrote a color, and, from the fragment shader to the color attachment output, before
  each draw that writes a color an earlier draw read so and wrote no color itself: a fetch reads
  what every earlier draw stored and nothing a later one does, Metal's answer. A reading draw that
  writes any color owes the second barrier to none: each fragment's shader runs before its own
  color writes, which rasterization order puts before a later draw's at the sample. The
  overlapping fragments of
  one draw are ordered only where the consumer gives the subpass
  `VK_SUBPASS_DESCRIPTION_RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_BIT_EXT` and the reading
  pipeline `VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT`
  (`VK_EXT_rasterization_order_attachment_access`), and the fragment stage records
  `PrecisionNote::UnorderedFetchWithinDraw` either way, unless the module requires that order (the
  runtime does all of this itself, the flags where its `floor::Capabilities::raster_order` holds).
  Under
  `VariantKey::tile_image_attachments` (dynamic rendering on a device with `VK_EXT_shader_tile_image`'s
  colour read) the read is the attachment's tile image instead, coherent, ordered as Metal's with
  no barrier, and undefined in a helper invocation where the device's
  `shaderTileImageReadFromHelperInvocation` is false (`PrecisionNote::UndefinedFetchInHelpers`). Under
  the identity domains the read is the pushed texture ([The forms](FORMS.md#the-forms)) instead, at the fragment's own
  pixel, with the same note: the consumer reads the attachment's texture there and orders each
  fetching draw after the earlier draws of its pass. Linking refuses an attachment the read
  cannot take: none attached, or one of another numeric class than the read's
  (`InvalidDescriptor` at the color attachment), or one of a Y'CbCr format, or a
  bfloat or two-plane `_sRGB` one held raw (`Unsupported{Format}` naming `FormatCause::VideoRead`
  or `ExtendedRangeRead`). A read of an `ARGB8Unorm` attachment gives Metal's channels, by the
  element's view or, in place, by the function's own shuffle. A read of a padded 10-bit attachment (`R10Unorm_X6`,
  `RG10Unorm_X12`, their `_sRGB` twins and `RGB10A2Unorm_sRGB`) takes the raw words of its unsigned
  image, through an element or an input of `uint` texels, and decodes them, a missing channel `0` and
  a missing alpha `1`; it records `PrecisionNote::ExtendedRangeFetch` too. Metal's tile holds an attachment of
  Apple's extended-range formats (`BGR10_XR`, `BGRA10_XR`, `RGB10A8_2P_XR10` and their `_sRGB`
  twins) as `half` through the render pass and rounds it to the codes only at the store, so a
  read or a blend after an earlier draw's write sees that draw's `half`, which the stored codes do
  not keep. A read of a `BGR10_XR`, `BGRA10_XR` or `RGB10A8_2P_XR10` attachment, or of one of the
  first two's `_sRGB` twins, decodes the stored code and records
  `PrecisionNote::ExtendedRangeFetch`. Reads and blends of `RGB10A8_2P_XR10_sRGB` are refused on
  every device
  (`Unsupported{Format}` at the color attachment, naming `FormatCause::ExtendedRangeRead` or
  `FormatCause::ExtendedRangeBlend`). A read of an
  `RGB10A8_2P_XR10` attachment whose function may use the input's alpha lane takes that lane from
  the attachment's alpha plane at the fragment's pixel, its byte's value rounded to `half`.
  With the attachment feedback loop the consumer pushes the second-plane array's element
  (`PushField::FetchedPlane`), which holds the plane in the feedback layout: the texture's own
  index where the plane is at home there, else an element of the consumer's own. Without it, `LoweringInputs::input_attachments` must name both planes as
  float inputs. The function reads alpha from the second input's
  red lane. With neither form the read is `Unsupported{FramebufferFetch}` needing
  `VkFeature::AttachmentFeedbackLoopLayout` at the color attachment.
  A read through a 2D array view is refused on every device (`Unsupported{Format}`,
  naming `FormatCause::TwoPlaneAlphaRead`). The function's structure decides whether the lane is
  used: any use of the input but an extract of lane 0, 1 or 2, a shuffle that takes none of lane
  3, or an insert over lane 3, of the input or of a value that carries it whole (a `phi`, `select`
  or `freeze` of it, or an insert over lane 0, 1 or 2 of it), uses it. An integer read of one is
  Metal's pipeline error (`InvalidDescriptor`). An unblended write, under any write mask, is
  built.
  Alpha to coverage over an extended-range attachment 0 is refused on every device
  (`Unsupported{Format}` at color attachment 0, naming its cause
  `FormatCause::ExtendedRangeCoverage`): the function writes raw texels or codes there, whose alpha
  the device's coverage cannot read.
  `RGBX8Unorm`, `RGBX16Float` and `RGBX32Float` (`metal::format::x_channel_renders`) render
  into their RGBA twins (`ColorForm::XChannel`). Stores and clears copy green to X (another X of a
  texel no draw covers stays: the runtime's [Known gaps of textures](runtime/TEXTURE-GAPS.md)); a mask of
  alpha alone writes nothing. A blend reads destination alpha as one. Where it needs source
  alpha, a second output supplies it (`dualSrcBlend`) at color 0 of a function that writes no other
  attachment, and elsewhere the function blends in its place (`HeldColor::blend`), as it does by the
  blend color's channels and, on the two float formats, by the saturated source alpha. An output of
  fewer than four components is the descriptor's error, as Metal makes no pipeline of it. A read of
  the attachment gives alpha one: the element's view holds one there, and a read in place puts one
  over X. A blend by a second output of the function's own is the function's too. The translator
  refuses alpha to coverage over color 0
  (`FormatCause::XChannelCoverage`) and a logic operation (`PrivateRenderState(LogicOperation)`).
  `alphaToOneEnabled` over a color attachment 0 whose image does not hold Metal's alpha as its own
  alpha (an extended-range format, a word attachment with an alpha field, `ARGB8Unorm`, `A8Unorm`
  held in red or a renderable RGBX format) is the fragment function's: `LoweringInputs::opaque_color` makes it take color 0's
  alpha as one before it converts, rotates or blends, the attachment's blend factors are those of a
  source alpha of one, `GraphicsState::alpha_to_one` is false, and the device needs no `alphaToOne`.
  A `BGR10_XR_sRGB` attachment uses the same UNORM image as `BGR10_XR`. Clears and stores
  encode the signed sRGB color channels. A fetch decodes them and clamps them to
  `[-0.7529, 1.2510]`, the values of `BGR10_XR`'s codes 0 and 1022, before rounding to `half`: the
  bounds Metal's tile holds a color to, so codes 947 and up read 1.2510.
  A blend clamps its source to the same bounds in linear light, a NaN to the lower, before the
  sRGB encode, so a blend of one and zero, added, stores no code past 947; a sum of source and
  destination is not clamped again and can store any code.
  Alpha reads as one regardless of the two padding bits. A `BGRA10_XR_sRGB` attachment does the
  same in `BGRA10_XR`'s image, with a linear alpha code that its blend's alpha equation reads and
  stores. The fragment function performs RGB addition, subtraction, reverse subtraction, minimum and maximum in linear light.
  With `alphaToOneEnabled`, only attachment zero takes source alpha as one for both
  RGB blend factors. Source-over then needs no destination read.
  It fetches the destination at the current pixel and sample only when the equation uses
  its color, sharing the fetch plan with any explicit color input. A mask of alpha alone
  or none adds no blend or destination read. Minimum and maximum ignore the factors. A factor of the
  blend color or its alpha is the encoder's, which the consumer pushes (`PushField::BlendColor`, its
  four floats as they were set) and the function clamps as it does the source. So it does a second
  output of the function's own, a value of the blend and no output there. The runtime refuses resolves that would average nonlinear
  codes. A linear `BGR10_XR` or `BGRA10_XR` attachment is the UNORM image of its bits: the function
  writes each channel as the code Metal stores (its `float` output rounded to `half`, nearest even,
  then a kernel write's code) as its field's value a little up over the field's maximum (a quarter
  of a 16-bit field's unit, 1/2000 of a 10-bit code), which a device's conversion to nearest, toward
  zero, or through 16 bits stores as the code (`BGRA10_XR`'s six low bits zero, `BGR10_XR`'s two
  top bits ones), Metal's mask applies to the image's color channels (`BGR10_XR`'s two top bits
  written with any color channel the mask holds, as Metal's store writes them under every color
  mask, full or partial), a clear stores the code of the clear color through `half` (Metal clears
  a plain private target of 16 by 16 in a pass with no draw from the `float`, another code at a
  tie and at a NaN), and a resolve averages the codes.
  A read of one fetches the image's texel and decodes each lane: its code taken whole, clamped to
  codes 0 and 1022 (alpha to the codes of `[0, 1]`, `BGR10_XR`'s alpha kept at 1), times the
  `f32` nearest `1/510`, rounded to `half` by the device's narrowing, six instructions on the
  texel (seven where the narrowing is a conversion and its widening). That is Metal's read of a
  loaded code (code 1023 reads code 1022's `half`; measured on an Apple M3 Max, every code), and
  within half a code of what Metal's tile holds after a draw or a clear
  (`PrecisionNote::ExtendedRangeFetch`).
  Where the pipeline blends there, the function first clamps the output as Metal's blend clamps its
  source (measured: each color channel to the values of codes 0 and 1022, a NaN to code 0's, alpha
  to `[0, 1]`); a blend of one and zero, added, then stores the clamped output's codes, as Metal's
  does. Where Vulkan can blend the codes it uses a source factor of one, the function
  writing `X = (Fs v + (1 - Fd) 384/510) 510/m` under an addition (`(1 + Fd)` under a
  subtraction, `v` alone under a minimum or a maximum), Metal's source factor folded and its
  destination factor Vulkan's: on `BGR10_XR`, the source's alpha from the first output's alpha lane
  (`SRC_ALPHA`), where the function writes the clamped source alpha; the source's colour, and
  `BGRA10_XR`'s source alpha, from a second output, which needs dual-source blending at attachment
  0; or a constant (`BGR10_XR`'s destination alpha, 1). A fade by the blend color, the source times
  it and the destination times one minus it, added, or the other way round, and either by its
  alpha, takes both factors from Vulkan's blend constants over the plain `X`, `(v + 384/510) 510/m`.
  The consumer sets the constants in the order `GraphicsState::blend_color_order` names: red and
  blue exchanged for a fade by the color's own channels, one order for all of a pipeline's
  attachments, so beside one whose blend needs another order the fragment function fades. The blend
  carries `PrecisionNote::ExtendedRangeBlend`, and `PrecisionNote::ExtendedRangeBlendWindow` where
  `X` can leave `[0, 1]` for a source in Metal's range.
  A second output is there at color attachment 0 of a function that writes no other attachment, and
  with the device's `dualSrcBlend`. Where the blend would need one and has none, the fragment
  function blends instead (`ExtendedUnormBlend::without_second_output`). This applies to a
  destination factor of the source's color or one minus it on either linear format, and of the
  source's alpha or one minus it on `BGRA10_XR`. On both formats a destination color factor or
  reverse subtraction also runs in the function, with or without `dualSrcBlend`. On `BGR10_XR` the
  destination alpha is one, so a saturated source alpha weighs RGB by zero. On `BGRA10_XR` a
  destination alpha factor or saturated source alpha can require a read of that field.
  The function blends in `float` with Vulkan blending off. It evaluates color and alpha
  separately and stores whole codes, 0 to 1023 for color and 384 to 894 for `BGRA10_XR` alpha.
  The alpha factor of saturated source alpha is one. On `BGR10_XR` the function writes the two
  top bits as ones.
  A source-only blend or a fully masked write needs no destination read. Otherwise the
  function reads the destination as a color input does (above), through the attachment
  feedback loop where enabled. Without the loop it requires an input attachment ordered
  within the draw (`VK_EXT_rasterization_order_attachment_access`). The consumer supplies
  that input in every variant (`NeedsInput(OrderedColorInput)` if missing). Without either
  feature the read is refused (`Unsupported{FramebufferFetch}` at the attachment).
  A shader blend carries `PrecisionNote::ExtendedRangeBlend`. A read adds
  `PrecisionNote::ExtendedRangeFetch` and the read's ordering note where applicable.
  `ExtendedRangeBlendWindow` applies only where Vulkan blends the codes.
  `BGR10_XR`'s two top bits are padding whose value
  is 0 by Apple's documentation of the format (`MTLPixelFormat.bgr10_xr`), and Metal's store on the
  measured device writes them as ones under every color mask, full or partial: a blend that reads
  the source's alpha from the first output writes them as zeros (alpha factors of zero), with
  `PrecisionNote::ExtendedRangeDocumentedPadding`. Every other store writes ones. A factor of the
  blend color or its alpha outside such a fade is the function's, over `PushField::BlendColor` as
  above, and so is a blend by a second output of the function's own.
  An `RGB10A8_2P_XR10` texture's own image is its color plane, `BGR10_XR`'s, and its second plane
  (`metal::format::second_plane`) an `R8_UNORM` image read with its byte in every lane, the element
  of set 2's array at the texture's index. A function lowered for it
  (`LoweringInputs::two_plane_slots` at a slot, `two_plane_handles` through a handle, whose
  `RGB10A8_2P_XR10` texture carries both the extended-range and the planes marks) reads its red,
  green and blue as `BGR10_XR`'s and its alpha from the plane: a read and a pixel fetch the plane's
  texel, a sample the plane's own sample with the site's coordinate and operands, and a gather of
  alpha the plane's gather. A function lowered without it reads alpha 1 from the color plane.
  An `RGB10A8_2P_XR10` attachment is two Vulkan color attachments. Its color plane, at the
  attachment's own index, uses `BGR10_XR` codes and Vulkan blending. It differs in its two
  top bits, which it stores as zeros, as Metal does. Its alpha plane is an `R8_UNORM` image at a
  color attachment past the pipeline's last (`metal::format::second_plane_attachments`: the `k`-th
  such attachment's plane at `n + k`, `n` one past the last attachment, as a render pass of the
  same formats places it), which the function writes, under the mask's alpha bit, with the alpha's
  byte over 255 (the output through `half`, clamped to `[0, 1]`, a NaN 0, `RoundHalfEven(a * 255)`);
  a clear stores the clear alpha's byte. A blend of the color plane reads the source's alpha from
  the first output's alpha lane (`SRC_ALPHA`: Vulkan takes no dual-source factor past color
  attachment 0) and blends the two top bits to zeros, with the notes above; the alpha plane blends
  Metal's alpha equation natively in red, a factor of the source's or the destination's colour
  reading its alpha and the blend colour's its alpha (`CONSTANT_ALPHA`), its byte rounded at every
  draw (`PrecisionNote::ExtendedRangeBlend`). For RGB factors `DestinationColor` and `Zero` with
  `Add`, the color output carries the complement of the source mask and the code for XR black in
  its alpha lane. This multiplies the destination by the mask, leaving the alpha plane's equation
  independent. Vulkan clamps that complement, so the mask, to `[0, 1]`, where Metal clamps the
  mask to the values of codes 0 and 1022, `[-0.7529, 1.2510]`
  (`PrecisionNote::ExtendedRangeBlendWindow`).
  Under any other equation of the color (a factor of the destination alpha or the saturated source
  alpha, the source's color as a destination factor, the destination color outside that product,
  the blend color, a reverse subtraction) the color plane takes no Vulkan blend: the function
  blends it, as it does a linear attachment above, over its read of the color plane and, for a
  destination alpha, of the alpha plane (`PushField::FetchedPlane` or its input attachment), with
  the same notes and refusals.
  Refused at the attachment: a blend by the function's second output (`Unsupported{Format}` naming
  `FormatCause::TwoPlaneBlend`); a pipeline of more than
  one raster sample (`FormatCause::TwoPlaneSamples`); and a plane past the device's
  `maxColorAttachments` (`Unsupported{InterfaceComponents}` naming the limit). A write the
  function would compute over its own read of the attachment, where no Vulkan blend or write mask
  gives Metal's, is built for blends alone (`HeldColor::blend`): one into `ARGB8Unorm` or an RGBX
  format that no Vulkan state gives over its image, and every one into a padded 10-bit attachment
  (`R10Unorm_X6`, `RG10Unorm_X12`, their `_sRGB` twins and `RGB10A2Unorm_sRGB`), whose words no
  device blends. That one takes the source, the second source and the blend color unclamped, as
  Metal does, over the `half`s of the codes the attachment holds, and stores the result's codes in
  the device's `float` (`PrecisionNote::DeviceArithmetic`, `PrecisionNote::ExtendedRangeFetch`). A
  write of some of the codes one word of an extended-range attachment holds is refused
  (`FormatCause::ExtendedRangeMask`), on every device. A raster order group on a color input, or on a color output of an
  attachment the function reads, orders that read alone and takes no interlock; a group on
  anything else needs the pixel interlock (`Unsupported{RasterOrderGroups}`). A `[[stencil]]` output uses
  `VK_EXT_shader_stencil_export`; on a device without it the function writes the value to a color
  location that is none of Metal's (`LoweringInputs::stencil_color`: the first past the pipeline's
  attachments, 1 at the least, or the first gap between them past 0; or, for a function that writes
  no color beside eight attachments, the place of the last it does not read, which its draws leave
  as it is), where the pipeline has an `R8_UNORM` attachment that blends by the value's alpha, and
  states `RuntimeFact::StencilValues`: the runtime draws with an image of its own there, says for
  each face which of the output's bits its fragments write or whether they leave the sample
  (`PushField::StencilFaces`), and stores what the image holds into the stencil behind the draw. A
  function that writes no color and no memory may run again for a state that leaves a sample more
  than one value (`metal2vulkan-degrade-stencil-output-overlap`).
  Refused (`Unsupported{StencilExport}` naming the extension): a pipeline made for indirect command
  buffers; and, of a function that writes a color, one with eight color attachments, one that blends
  two sources, one under a logic operation and, without `independentBlend`, one with a blend or a
  write mask.
- `[[barycentric_coord]]` reads `BaryCoordKHR` or `BaryCoordNoPerspKHR`, whose vertex order is
  Vulkan's first-vertex order and Metal's for every primitive type. A `float3` read takes the
  first two weights and computes the third as `1 - (x + y)` in `float`, as Metal does, not the
  device's own third lane. On a device without `fragmentShaderBarycentric` the function is
  refused, `Unsupported{Barycentrics}` needing the feature.
- A vertex function stores `Layer` or `ViewportIndex` as it writes the index, on a device with
  `shaderOutputLayer` or `shaderOutputViewportIndex`; on a device without the output it is
  refused needing it, as `Unsupported(LayeredRendering)`. Values that differ between the vertices
  of a primitive are in [Accepted differences](ACCEPTED-DIFFERENCES.md). An index the function declares and never writes (`undef` in
  every value it returns), which Metal gives no value, is stored as 0, the same at every vertex.
  The stored `Layer` is 0 at or past the pass's
  length, which each draw pushes, so in a pass of one layer every index renders slice 0, as
  Metal's does. A device without `multiViewport` draws through one viewport, so there the vertex
  function stores no viewport index at all; a draw that selects among more than one viewport
  there is refused at the draw, `Unsupported(LayeredRendering)` needing `multiViewport`. A
  fragment function that reads an index no stage writes, on a device that can declare neither
  builtin, reads 0, Metal's value with no vertex write.
- `[[primitive_id]]` counts the draw's primitives in each instance from 0; vertex start, base
  vertex and base instance do not move it. A fragment stage declares `PrimitiveId` through
  `geometryShader` or `tessellationShader`. On a device without both, a pipeline whose fragment
  function reads it is refused (`NotImplemented(PrimitiveId)`).
- A device draws to at most the lesser of its `maxColorAttachments` and
  `maxFragmentOutputAttachments` color attachments at once (eight at the runtime's floor), where
  Metal takes eight. A pipeline with an attachment at an index at or past the first is refused
  `InterfaceComponents` at `MaxColorAttachments`, and a fragment function with a color output at
  a location at or past the second at `MaxFragmentOutputAttachments`.
- `graphics` also states what the runtime needs to record draws correctly: whether the fragment
  function reads flat inputs, barycentrics or its position's depth, whether the vertex function
  writes memory or a layer or viewport index, and which colors the function may write.
- On a device with `VK_KHR_portability_subset` (MoltenVK), each of the subset's missing features
  is checked against what the pipeline uses.

`metal::state` maps the encoder-side Metal state a pipeline does not own (cull mode, winding,
depth/stencil state, ...) to Vulkan values.

### Tessellation

A post-tessellation vertex function makes a tessellation pipeline:

```rust
let vertex = FunctionDescriptor::new(library.function("tess_quad_buffer")?);
let mut descriptor = RenderPipelineDescriptor::new(StageSource::Function(vertex));
descriptor.tessellation = Some(TessellationDescriptor::default());
let pipeline = device.compile_render_pipeline(&descriptor, &Budget::standard())?;
```

Its `stages` are a synthesized vertex and tessellation control stage, the function as the
evaluation stage, and the fragment stage. It draws patches only (`drawPatches:` and its
indirect and indexed forms), with the factors from a tessellation factor buffer. The device's tessellator
orders the triangles (`PrecisionNote::TessellationTriangleOrder` where it is not Apple's).

Its SIMD-group and quad-group functions run as a vertex function's do
(`PrecisionNote::VertexSimdgroupGrouping`), in the subgroups of the evaluation stage. A device
whose `subgroupSupportedStages` does not list that stage refuses a function that uses one, naming
`VkProperty::SubgroupEvaluationStage`.

A device without `tessellationShader` refuses the function (`Unsupported{Tessellation}`, naming
the feature). A fragment function's `[[primitive_id]]` behind it is the patch's position in its
draw, which the evaluation stage writes to a flat varying the fragment stage reads
(`IoRole::PrimitiveId`), on every device: Metal's value, `patchStart` included, the same in every
instance and for every triangle of the patch, with or without a patch index buffer (measured on
an Apple M3 Max), where Vulkan's `PrimitiveId` counts the draw's patches from 0 and restarts in
each instance. A fragment function compiled to read Vulkan's `PrimitiveId` behind it is
`NeedsInput(PrimitiveId)`.

### Mesh pipelines

`Device::compile_mesh_pipeline` compiles a `MeshPipelineDescriptor` (an optional object function,
a mesh function and a fragment function). It draws mesh draws only (`drawMeshThreadgroups:`,
`drawMeshThreads:` and their indirect forms). The
stages are task and mesh shaders, which need `VK_EXT_mesh_shader` with `taskShader`, `meshShader`
and `multiDrawIndirect`, all enabled together, whether or not the pipeline has an object function
(an object grid's pieces past the task limits are one multi-draw). A device without any one of
them (MoltenVK, older ANV) refuses the pipeline and each of its object and mesh functions
(`Unsupported{MeshShading}`, naming what it lacks).

A pipeline without an object function draws through a launcher, a task stage the compile adds as
its first stage: one invocation that reads the draw's three group counts at the address its
draw pushes (`PushField::GroupCountsAddress`, Metal's `MTLDispatchThreadgroupsIndirectArguments`
layout, placed as the object stage's field) and launches that mesh grid, and nothing for a grid
past Metal's limits (below) or the device's mesh limits. Every draw of such a pipeline, direct or
indirect, is `vkCmdDrawMeshTasksEXT(1, 1, 1)`: the counts are the guest's indirect buffer where
the draw names one, so the draw reads it in its pass, in order, with nothing written before it.
Where the mesh function reads a payload, the launcher emits an arena of its size, never written.

The pipeline states each stage's thread maximum by Metal's rule, before any device limit
(`GraphicsState::max_total_threads_per_object_threadgroup` and
`max_total_threads_per_mesh_threadgroup`): the threads of the descriptor's required size where it
states one, else its maximum where it states one, else the function's
`[[max_total_threads_per_threadgroup(n)]]`, else 1024, each as an M3 recorded (an M3 Max, macOS
27.0.1, a first compile, the conformance probe `mesh_pipeline_limits.m`; Metal's headers state no
default); the object one is `None` without
an object function. A consumer answers the least of it and the stage's device limits
(`maxTaskWorkGroupInvocations` and `maxTaskWorkGroupSize[0]`, or the mesh stage's), and
specializes the stage's workgroup to that many threads in one row (`SpecKey::ObjectLocalSize` and
`ObjectFlatLocalSize`, or `LocalSize` and `FlatLocalSize`), rounded up to its
`RuntimeFact::LocalSizeConstraint`.

An object or mesh function's SIMD groups run on its stage's own subgroups, as a kernel's run on
the compute stage's, read from Vulkan's task and mesh stage facts: the stage in
`subgroupSupportedStages` with the operations' classes, full subgroups (`computeFullSubgroups`,
which Vulkan gives the compute, task and mesh stages), and either 32 lanes pinned (the stage in
`requiredSubgroupSizeStages` under `subgroupSizeControl`) or 64 or 128 lanes split into 32-lane
clusters. Its workgroup, the pipeline's stated maximum, is then made a multiple of that size,
rounded up (`RuntimeFact::LocalSizeConstraint`): the invocations past a draw's threadgroup are
not live, so a partial SIMD group has Metal's inactive lanes. A function whose only cross-lane operations stay inside their
quads runs at the size the stage gives, as such a kernel does. Where the stage pins no size and
runs subgroups below 32 lanes (lavapipe), a SIMD-group function is refused
(`Unsupported{SimdWidth}`, naming `subgroupSizeControl`, the stage's
`VkProperty::RequiredSubgroupSizeStage` and its `maxSubgroupSize`): object and mesh functions have
no emulated tier. A quad operation in either stage is a shuffle, never a quad instruction, so
neither stage needs `subgroupQuadOperationsInAllStages`. A SIMD-group matrix function in either
stage is refused as not implemented (`Unsupported{SimdgroupMatrix}`), as outside kernels.

The runtime makes mesh render pipeline states and draws them, and the conformance suite compares
its draws with Metal's recorded on an M3 Max (`mesh-grid-draws`, `mesh-object-draws`, `mesh-lines`
and their kin; the runtime's [Known gaps of render pipeline states](runtime/RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states) says how they compare).
What follows is what the lowering emits.

A grid Metal draws nothing for (an axis past 65,535 threadgroups, or more than 1,048,575 of them,
measured on the M3 Max) draws nothing: an object function's wrapper launches nothing for such a
grid.

An object grid runs at any count Metal runs, past the task stage's limits too: an object function
is always compiled folded, its one grid form, so a draw runs its grid in pieces within the task
limits. Its object stage reads the draw's three group counts at its `PushField::GroupCountsAddress`
(Metal's `MTLDispatchThreadgroupsIndirectArguments` layout, three `u32`s at a multiple of 4) and
its threadgroup size, and its threads per grid and partial flag where the draw states them, from
its own `PushField::DispatchRegion`: its threadgroups per grid are the counts, and its threads per
grid the counts times its threadgroup size, wrapping to 32 bits along each axis as Metal's
builtins report them, or the region's grid for a draw of threads. The lowering takes
a grid of up to 2^29 threadgroups on every device, the most Metal's GPU ran within its watchdog's
5 seconds; Metal's GPU discards a larger one and fails its command buffer with Metal's error.

### Tile pipelines

`Device::compile_tile_pipeline` compiles a `TileRenderPipelineDescriptor` (the tile function and the
render pass's color attachment formats) into a `ComputePipeline` that stands in for
`dispatchThreadsPerTile:`. Dispatch it as threadgroups over the render area, one threadgroup per
tile. A tile function that reaches its tile's memory is refused (`Unsupported{TileShading}`, not
implemented): a color attachment, an imageblock's cell or a `[[threadgroup(n)]]` argument.
Its threads are numbered as Metal's tile dispatch numbers them, for every threadgroup of even sides
up to 32x32 and the single thread; a threadgroup with an odd side, whose quads Metal leaves partly
empty, is refused. A tile function runs on a single-sample pass: a multisample
imageblock's operations (its sample count, the colors a pixel holds and their coverage masks, a
store to the samples a coverage mask selects) are refused as not implemented
(`Feature::Imageblocks`, naming the intrinsic).

## 5. The interface

The pipeline states what it binds and how:

```rust
for (slot, interface) in &pipeline.interface.slots {
    println!("  slot {slot:?}: {interface:?}");
}
for set in &pipeline.layout.sets {
    for binding in &set.bindings {
// ...
for dependency in &pipeline.dependencies {
    println!("  depends on {:?}", dependency.fact);
}
```

- `interface.slots` holds every statically used Metal slot (`SlotRef`: stage, table, index): how
  the shader accesses it, and for a buffer the byte window it can touch. A buffer slot's `kind`
  says whether Metal binds a buffer, a visible-function table or an intersection function table
  there, and its `attributes_alone` that the shader reads the slot for the attributes it fetches
  itself and for nothing else.
- Under the identity domains ([The forms](FORMS.md#the-forms)) a buffer slot's `PushField::SlotGuestBase` is its
  address, the bound buffer's `gpuAddress` plus the bind offset (or the address of its
  `setBytes` copy, or of the consumer's nil buffer where nothing is bound), less 2^31, modulo
  2^64. An access through the slot adds its 32-bit byte offset plus 2^31, modulo 2^32,
  zero-extended, to that word; a pointer compare, a pulled vertex fetch and an access from the
  word below it add the 2^31 back to read the address itself, and so does a slot pointer
  converted to an integer or stored, which is the slot's address plus its offset. A runtime
  writes the word so. A pointer loaded from memory (an argument buffer's pointer member, a `gpuAddress` the
  program stored) and a pointer made from an integer are the device address the word holds,
  unbiased and used directly, unchecked but for the null floor (below): there is no root table
  and no search. A texture's or sampler's `SlotGuestBase` is its `gpuResourceID`, unbiased.
- A kernel's bound buffer slot ([The forms](FORMS.md#the-forms), `DeviceProfile::binds_kernel_buffers`) is one
  storage buffer of set 0, its binding the slot's place among the kernel's bound slots in slot
  order, and pushes `PushField::SlotBindOffset`, a `u32`: the bytes from the descriptor's first
  byte to the slot's bind address (the buffer's first byte's distance past the descriptor's start,
  below the base alignment, plus the bind offset), or 0 for a `setBytes` copy, whose descriptor
  starts at its first byte, and for nothing bound, a null descriptor. An access through the slot
  reads its view at that word plus its 32-bit byte offset, read as signed. Its descriptor's bytes
  are congruent to their Metal addresses modulo 16, as the view's `uvec4` and `uvec2` units take
  them. A consumer writes a storage view's descriptor only where a slot's buffer changes: a changed
  bind offset alone is a new push word. A uniform view ([The forms](FORMS.md#the-forms), "A kernel's constant views")
  pushes no word: its descriptor starts at the slot's address, so a changed bind offset is a new
  descriptor, and its range is the bytes from there to the buffer's end rounded up to a multiple of
  4, since the view is read in words.
- Under the identity domains, a buffer slot that an access may reach at a byte offset that is not a
  translation-time constant (an index the memory plan does not prove one value, a looping `memcpy`
  or `memset`, a pulled fetch), or that a load reaches where the program did not run it ([The forms](FORMS.md#the-forms)), also reads `PushField::SlotBounds`: a `uvec2`, the bound buffer's bytes before
  the bind offset (the bind offset), then the buffer's length; 0 and the length of its `setBytes`
  copy (the runtime pushes a kernel's copy's bound, [Accepted differences](ACCEPTED-DIFFERENCES.md)); 0 and 0 where nothing is bound,
  and for a bind offset past 2^31, for which the check below is not exact.
  Each such access whose offset the module does not hold as a constant, and each such load, is
  checked against the buffer: for an `n`-byte access at its
  32-bit byte offset `m` from the bind offset, read as signed, the normative check `(len >= n) &&
  (m + before <= len - n)` in `u32`. The domain is the bound buffer, as Metal's is and as a storage view of a whole
  window's is (from the buffer's start): an offset before the bind offset is inside where the buffer
  holds it, and one before the buffer's start wraps to at least 2^31, outside. The module computes
  it as `m + before < limit`, the slot's limit for `n`-byte accesses `len - min(len, n - 1)` (0 for
  a slot shorter than one access), made once per slot and size in the function's first block: one
  add and one compare per access. A load outside reads each of its units at
  `PushField::ZeroAddress`, a `u64` the consumer pushes: the address of 64 bytes of zeros, a
  multiple of 16, that nothing writes. That is one select of each unit's address, with no select of
  the value and no branch, and the load touches nothing of the slot. A store or an atomic outside
  sits in the check's selection and runs nothing; an atomic's answer there is 0. Nil and a slot
  shorter than one access push a length that every such access past it fails. An access at a
  constant offset, and an access through a pointer loaded from memory or made from an integer, is
  not checked against a binding. The latter takes the null floor instead
  (`lower::access::dynamic::NULL_FLOOR`): in a function that dereferences such a pointer, an
  access at an address under 64 KiB, a null pointer or a member of one, loads each unit (or the
  up to 64 bytes several joined loads read together) at `ZeroAddress` and stores nothing, and an atomic there runs nothing and answers 0, on every
  device. A runtime writes `SlotBounds` from the bound buffer; `ZeroAddress` is the runtime's
  own memory, one block for the device's life that holds at least `pipeline::SEQ_CST_FENCE_WORD`
  bytes and 4 more: past the zeros, at that offset, lies the device's fence word, which every
  sequentially consistent fence adds 1 to at `Device` scope, so those fences are totally ordered
  (Vulkan's memory model has no sequentially consistent order); no load reads it, and it may start
  at any value. A function with such a fence reads `ZeroAddress` for it whether or not it checks
  an access. What the check costs, measured on the runtime against the same build with the check
  removed (release, no validation layer): in the compute harness's GPU time, `wide_bindings` 34.7%
  slower on a Radeon 780M, 38.5% on an RTX 3090 and 68% on an Iris Xe; `bind_2000` 17.9%, 32.1% and
  11.3%; `constant_managed` and `constant_private` 8.0% and 8.3% on the 780M, 22.2% and 25.8% on the
  3090, level on the Iris Xe; `row_cells` level on the 780M and the 3090, 9.5% on the Iris Xe. A
  recorded replay stream's GPU time a frame, measured the same way: 3.3% more on the 780M over 438
  frames (one round), level on the 3090 over 464 frames, and 5.5% more on the Iris Xe over 200
  frames. Making two recorded sessions' render pipelines cold takes 3.5% and 3.8% more driver time
  on two RTX 3090s with the check than without it.
- The layout numbers set 0 densely, in `ResourceSlot` order. Set 1 holds the heap arrays (the
  resources reached through argument buffers and resource IDs). A texture buffer reached so is an
  element of a texel-buffer class: a uniform texel buffer array where the function only reads it,
  a storage texel buffer array declared without a format where it writes it, each needing the
  texel buffer kind's non-uniform indexing and update-after-bind features (a storage one also
  `shaderStorageImageWriteWithoutFormat`, and where it is read `shaderStorageImageReadWithoutFormat`
  or, without it, the formats' own read bits, [Accepted differences](ACCEPTED-DIFFERENCES.md)). A texture atomic on a texture reached
  so, a texture buffer or not, goes through the `R32ui` or `R32i` class of its shape, declared
  with that format: a second variable of the same storage array, whose element is the texture's
  own view, while the texture's reads and writes stay on the class without a format. A heap set
  the consumer keeps for every command holds each live texture at its resource ID, texture
  buffers among them. Push constants carry the values the runtime writes per command.
- A layout whose stages sample or fetch a second plane through an element has set
  `pipeline::SECOND_PLANE_SET` (2). Binding 0 holds the second-plane array of sampled images.
  Element `i` is the view of the second plane of the
  texture at resource ID `i` whose format Metal holds in two planes, a null descriptor elsewhere.
  A layout with set 3 (below) and no second plane holds set 2 empty. The consumer allocates
  set 2 only once a texture of a two-plane format lives. Beside set 1 it
  needs 262,400 update-after-bind sampled images a stage
  and a set (the runtime's floor holds 196,608), 256 of them elements the consumer's array may hold
  past the textures' for views of its own, with the per-stage resources and the
  descriptors in all pools that go with them (`DeviceProfile::second_planes`); a device below
  that is refused such a layout and maps no texture of a two-plane format.
- A layout whose fragment function reads a colour attachment in place has set
  `pipeline::INPUT_ATTACHMENT_SET` (3), the input attachments: binding `c` the input attachment
  of colour attachment `c`, of input attachment index `c`, for each colour below
  the count `VariantKey::input_attachments` states (at most `pipeline::IN_PLACE_COLORS`, 8, every
  colour of a Metal pass; the device's `maxPerStageDescriptorInputAttachments` and
  `maxDescriptorSetInputAttachments` must hold them) the function may read in place, at the
  fragment stage. Only a
  variant made under `VariantKey::input_attachments` declares it, for a render pipeline made
  against a render pass object whose one subpass takes each colour attachment below
  that count as the input attachment of its own index too, in the general layout, with a
  by-region dependency of the subpass on itself. Sets 1 and 2 are present, each empty where
  the stages read no array of it. An `RGB10A8_2P_XR10` alpha input is bound at the index
  `metal::format::second_plane_attachments` gives it, after the last Metal colour.
  An ordered addition always reads its input attachment.
  For other reads the consumer selects the input per draw through the words it
  pushes (`StageInterface::in_place_colors`, `StageInterface::in_place_textures`,
  [RESOURCE-ID.md](RESOURCE-ID.md), "In-place reads"); a draw's reads after earlier draws of the
  subpass need the consumer's barrier of that self-dependency between them, and the overlapping
  fragments of one draw are ordered only under the consumer's rasterization-order color flags on
  the subpass and the reading pipeline (`PrecisionNote::UnorderedFetchWithinDraw`, recorded either
  way unless the module requires that order). A variant
  without the key, and one whose fragment function reads nothing in place, has no set 3, and so
  has a variant made under `VariantKey::tile_image_attachments`, for dynamic rendering: its
  in-place colour reads are the colours' tile images (`TileImageEXT` variables at `Location(c)`,
  which no descriptor holds), read coherently, in rasterization order, with no barrier
  (`PrecisionNote::UndefinedFetchInHelpers`), and it reads no texture slot in place.
- A heap texture sampled through one of several constexpr samplers, the one a sampler handle names
  at run time (a table of constexpr samplers read at a computed index), samples once through the
  set-1 sampler array of the use, at the index the consumer pushes for the candidate the handle
  names (one `PushField::ConstexprSampler` per candidate), where the candidates' handles are
  consecutive, each candidate's sampling is the same but for its sampler, the device indexes a
  sampler array by a value that may differ between invocations
  (`shaderSampledImageArrayNonUniformIndexing`, which heap textures already need), and the
  sampling reads a float class without comparison and in normalized coordinates; otherwise it
  switches over the candidates, each through the constexpr sampler the consumer pushes.
- A set-0 uniform or storage buffer binding may be created as its dynamic type
  (`VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC`, `..._STORAGE_BUFFER_DYNAMIC`), its descriptor
  written at offset 0 and its range's offset bound as the dynamic offset: the module reads the same
  bytes, and commands that differ only in offsets can bind one set. On MoltenVK 1.4.1 this fails
  for a buffer an entry point uses through several variables (a function that reaches it through
  several types): its SPIRV-Cross writes Metal that does not compile.
- On MoltenVK, push set 0 (a push descriptor set layout) for a pipeline whose fragment stage writes
  a storage buffer of set 0 inside its interlock (an interlock execution mode, and a `StorageBuffer`
  variable of set 0 not decorated `NonWritable`): binding through Metal argument buffers, MoltenVK
  packs a bound set 0 into one argument buffer, and Metal leaves such a buffer out of its raster
  order group where the function also reads another buffer of that argument buffer, so overlapping
  fragments of a draw read it unordered (measured on an M3 Max with 1.4.2). A pushed set's buffers
  are discrete arguments, which Metal orders. MoltenVK's pushed sets do not hold their buffers'
  sizes, so bind set 0 there for a pipeline a stage of which reads a buffer's length
  (`OpArrayLength`).
- `dependencies` lists what a runtime does for the pipeline that nothing else of it states
  (`RuntimeFact`: a multiple the threadgroup size keeps, an alignment the function takes of a
  buffer's address, memory of the runtime's own, draws repeated per stencil bit, ...). What the
  function takes as a push field, a specialization constant, a descriptor, a built-in or a pulled
  attribute is stated there alone.
- The format class of a bound texture is read by the shader as push data, not specialized, so binds
  that differ only in their textures' formats share one `VkPipeline`. On MoltenVK a slot read with a
  `half` result also specializes one bit of it: whether the class converts its texels to `half` by
  rounding to nearest even alone (every class but those with 32-bit float channels, 16-bit
  normalized ones and YCbCr fields on the grid `8192`), so a slot bound to both kinds of format
  takes two pipelines. Other bound values (a slot's presence, a sampler's word) are
  specialization constants. A buffer slot's storage view reads at its residual, its range from
  the buffer's start, so the bytes before a bind offset stay reachable.
- `interface.reaches_command_buffers` says, provably, which pipelines may touch an indirect command
  buffer.
- `interface.writes_memory` says, provably, whether a pipeline's functions write memory another
  invocation or a later command can read: a store to a buffer or through a device address, a
  texture write, or an atomic update. A compute pipeline without it has no effect a program can
  observe, so a runtime may run nothing for its dispatches.
- `interface.reads_unbound_resources` and `interface.writes_unbound_resources` say, provably,
  whether a pipeline's functions may read or write a resource through anything but their bound
  slots, and `interface.unbound_reading_stages` which stages' functions may read one so: through a
  pointer or texture they load from memory or make from an integer (an argument buffer's
  resources, an address stored in a buffer, a resource ID), an indirect command buffer,
  ray tracing, or a call the function cannot see into. Metal requires such resources to be
  declared with `useResource` or `useHeap`. With each slot's `access`, they are what a compute
  encoder needs to place a barrier only on a hazard. A post-tessellation vertex function's fetch
  of a control point reads its stage-in buffers, which are bound slots: it counts toward none of
  these facts, nor the three below.
- `interface.unbound_storage_textures` says, provably, whether a pipeline's functions may reach
  a texture through its storage image through anything but their bound slots: a texture write or
  atomic, or a read the operation does not declare `access::sample` or `access::read`, through a
  texture they load from memory or make from an integer (an argument buffer's texture,
  a resource ID), or an intersection or a call the function cannot see into. A runtime that
  gives some textures no storage image needs it to find such an access to one.
- `interface.writes_unbound_textures` says, provably, whether one of those accesses writes a
  texture: a texture write, an atomic other than a load, or an intersection or a call the function cannot see into. A
  read through a texture declared `access::read_write` is none, whatever else the function writes,
  and an interface that does not state the fact (one deserialized without it) writes them.
  `useResource` declares what a function may reach, so a runtime that keeps some textures' texels
  apart from the bytes they lie over needs it to know that a dispatch left a texture declared
  written as it was.
- `interface.reaches_unbound_handles` says, provably, whether a pipeline's functions may reach a
  resource through anything but their bound slots for any use, not only a read or a write: an
  operation of any kind that takes a resource's handle (a texture, a sampler, an acceleration
  structure, a function table, an indirect command buffer or a state it holds) or a device or
  constant pointer they may load from memory, make from an integer or take from a call. A query,
  a null test, a fence and a level-of-detail calculation through a handle loaded from an argument
  buffer count, which the two facts above leave out. The read sampler is the one call whose handle
  names no resource. An indirect command buffer, ray
  tracing, a call the function cannot see into and a value the analysis cannot follow count too,
  and an interface that does not state the fact (one deserialized without it) reaches beyond its
  slots. A runtime that frees a released resource once the command buffers that may reach it
  retire needs it to know which command buffers may reach what no encoder call named.
- A texture slot's `rows` (`TextureSlot::rows`) says, provably, that every use of the slot is a
  read, a write or a width or height query of a plain 2D texture: never sampled, gathered,
  compared, updated by an atomic, written an imageblock slice, read through a sampler or at its
  level views, of no 4:2:2,
  two-plane, extended-range, RGBX or in-place form and no `ulong` texel, on a profile that holds
  the set-1 texel-buffer arrays its rows reach (of run-time length, partially bound and updated
  after bind; for a storage slot, read and written without a format).
  Compiled under `LoweringInputs::texture_rows`, each such slot's reads, writes and queries also
  lower as the texture's rows: the element at the texture's index of set 1's uniform (a read of a
  `sample` or `read` texture) or storage (a `write` or `read_write` one, declared without a format)
  texel-buffer array of its texel class, a view of its buffer from its first texel, whose element
  `y * pitch + x` is texel `(x, y)`; a texture reached through a handle stays its image. A slot's
  numbers are its `PushField::TextureRows`, a `uvec2`: its pitch in texels, 0 where the bound
  texture is not rows, then its width in bits 0-15 and its height in bits 16-31, which hold Metal's
  largest 2D texture (16,384 by 16,384). The stage's `SpecKey::TextureRows`, default false, gates
  them: false, each access is its image's; true, an access whose pitch is not 0 is the rows'.
  Without the input a module has none of these. The rows decide out of bounds in the shader on
  every profile: past the width or the height, or for a sampled read at a level other than 0, a
  read answers Metal's out-of-bounds texel (zero, alpha 1 for a format without alpha, by the
  resource ID's word), which the image's read answers too, and a write is dropped; a width or
  height query at level `l` answers `max(1, e >> l)`, as the image's does. In the push order the
  field follows every texture field and `SlotGuestBase`, and comes before `AlphaTestReference`,
  `ConstexprSampler`, the tessellation and arena addresses and the checked fields: where a
  function's fields pass its window (256 bytes, or a device's smaller one) they are among the
  fields placed in the parameter block, read at `PushField::ArgumentTableAddress`.

### Binding

The translator plans no binding and calls no Vulkan to bind. A runtime binds each pipeline from
what it states: its layout's bindings by Metal slot (`ResourceSlot`, set 0 densely in that order
and set 1's heap arrays), the push fields its stages read (`PushField`), its specialization
constants (`SpecKey`), and its `dependencies`. The runtime crate, `metal2vulkan-runtime`, is that
runtime on every device; the pages of [its guide](README.md) state what it binds, pushes and refuses.

Textures follow Metal's texel rules: a texture's observed residency (`sparse_color::resident()`)
reads resident, as Metal's does over a texture that is not sparse on the M3 Max and the Radeon Pro
5300M (the UHD Graphics 630 answers not resident; both are Metal's), through a sampler too (MSL
4.1's `sparse_read(sampler, coord)`, resident on the M3 Max inside the texture and outside it),
and no texture the runtime makes is sparse, `Depth32Float` texels are the device's depth image's (a value it clamps or a
denormal it flushes is the device's, `PrecisionNote::DepthDenormals`), a `ulong` texture is an
`RG32` unsigned image whose two words the function joins and splits, but in a function that updates
its texels by `atomic_min` or `atomic_max`, which reaches them through `R64_UINT` views
(`shaderImageInt64Atomics`, else `ImageAtomics`, naming it), and `half` and sRGB reads give Metal's values or record their bound (an sRGB texel
is the device's own decode wherever the device samples its format, `srgb-texel-decode`). A read's,
sample's or gather's `{T, i8}` result (the texel and its residency word) may pass through phis,
selects, freezes and member insertions and extractions, Apple's GL code generator's swizzled read
among them. A function whose effects depend on a bit of the word other than bit 0 (`resident()`'s),
or that stores, passes or returns a value holding the word, is refused (`Lowering(Texture)`): Metal
establishes no other bit.

## 6. At bind time

A kernel's dispatch runs as one or more regions, each a group count with its specialization and
push constants, and each distinct specialization is one `VkPipeline`. A kernel whose simdgroups
run on subgroups states `RuntimeFact::LocalSizeConstraint { multiple }`: each region's local size
is a multiple of `multiple`, so every subgroup is full and, in a block every lane executes, a
simdgroup operation reads its sibling lanes by plain shuffles, none of them inactive. A dispatch
whose threadgroup size is not such a multiple runs the kernel's `EmulatedSimdgroups` variant, as
`metal2vulkan-runtime` does, which gives Metal's answers for the partial simdgroup. A kernel's
partial-threadgroups variant (`LoweringInputs::partial_threadgroups`) runs a grid that is not
whole threadgroups as the threadgroups its threads fill at the dispatch's threadgroup size, the
last along an axis Metal's partial threadgroup, so every remainder takes the same `VkPipeline`; a
kernel the variant cannot run exactly (a tile function, emulated simdgroups) is refused it, `Unsupported{PartialThreadgroups,
NotImplemented}`. On the identity domains the variant of a kernel that does not observe its
threadgroup partition (`KernelFacts::partition_oblivious`) runs its grid in tiles instead
(`RuntimeFact::GridTiles`): a direct dispatch's threads run in `pipeline::grid_tile`'s tiles, one
workgroup of `pipeline::GRID_TILE_THREADS` each with the tile as the region's nominal size
(`MultiRegion` 1), the region flagged `NONUNIFORM` where the tile does not divide the grid, and a
range of threadgroups at its own size (`MultiRegion` 0); the kernel runs the same positions with
the same answers: where the region is flagged `NONUNIFORM`, every invocation compares its
position with the region's grid and one past it returns before the body, a test inside one
branch on the flag; an unflagged region runs no such test, so a runtime flags every region of a
grid its workgroups do not divide. At `MultiRegion` 0 a runtime may run a direct dispatch of the
variant in workgroups of a size it picks, flagged where they do not divide the grid, whose
invocations past it return before the body as a tile's do; an indirect dispatch's region states
no grid and is unflagged, and all of its invocations run.
`Device::kernel_observes_partition(&kernel, &inputs, &budget, &entries)` answers, before any
lowering, what `CompiledFunction::observes_threadgroup_partition` answers for the compile under the
same inputs (from the specialized entry `entries` holds), so a runtime lowers only the variant a
creation needs.
`Device::kept_buffer_addresses(&function, &inputs, &budget, &entries)` answers, lowering nothing,
the buffer slots whose address a function of any stage may keep past its run, a bit a Metal buffer
index: it makes a pointer into the buffer an integer, stores one into `device` or `threadgroup`
memory, encodes one into an indirect command, or hands one to an operation that may keep it. A
pointer it only reads and writes through, compares, or holds in its own private memory and loads
back leaves the bit clear, and a clear bit is proven. It speaks of the buffers bound at the
function's slots alone, not of one an argument buffer or an address reaches. It analyzes the entry's
AIR, from what `entries` holds of it, and no compiled function holds the answer; where it returns an
error, take every slot as kept.
`CompiledFunction::is_image_only` (`KernelFacts::image_only`) states, from the AIR alone, a kernel
that samples, gathers or reads a texture and loads, stores and updates atomically nothing through
a `device` pointer (`constant` loads and texture writes allowed), which a runtime may run in
square workgroups. On that variant a grid of whole threadgroups, of `dispatchThreads` or
`dispatchThreadgroups`, takes the same regions unflagged (each `MultiRegion` 1, every thread
live), so one `VkPipeline` of a threadgroup size runs all of a kernel's direct dispatches. The
runtime lowers a kernel that does not observe its partition once, as that variant, and runs every
direct dispatch of it in its tiles; a kernel that observes its partition runs its whole grids,
threadgroup dispatches and indirect dispatches on its plain module at their own threadgroup size,
and a `dispatchThreads` grid that is not a whole number of threadgroups on its
partial-threadgroups variant. The variant answers what the plain module answers (Metal's limits,
the imageblock answer, the precision notes, the samplers, the slots' accesses, the threadgroup
arguments, the SIMD-group multiples and subgroup size, the buffer alignments), but for one
exception: on a device without maximal reconvergence its precision notes may add
`DeviceReconvergence` where the plain module's have none, since its invocations past the grid
return before the body and SPIR-V reconverges only over all invocations (section 2.2.5; the
note's entry in the precision-note catalogue).

### Indirect command buffers

An indirect command buffer's commands are records in ordinary buffer storage. A function writes
the render commands [the forms](FORMS.md#the-forms) name, into the records `pipeline::IndirectDrawLayout` states, a
kernel the compute commands too, and is
refused any other encoder operation, `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`. A
host and a kernel write a dispatch into the records `pipeline::IndirectDispatchLayout` states.

## 7. Caching

The crate keeps no cache; keys and encodings let you keep one across processes. Keys are SHA-256
hashes of the inputs, `cache::SEMANTICS_VERSION` and the profile fingerprint, known before
compiling (`device.compute_pipeline_key(&descriptor)`, `render_pipeline_key(&descriptor,
&budget)`, `function_compile_key`):

```rust
let bytes = pipeline.to_bytes();
let cached = ComputePipeline::from_bytes_for_key(&bytes, &pipeline.key, &device)?;
assert_eq!(cached, pipeline);
```

A decode checks the format and semantics versions, the key, the profile fingerprint and a
checksum. Every `ArtifactError` is a cache miss: compile again and replace the entry.

Functions cache on their own, so pipelines that share a function share its compile, and a
pipeline links a cached function without decoding it again:

```rust
let kernel = FunctionDescriptor::new(sampling.function("sample_level")?);
let inputs = LoweringInputs::new();
let key = device.function_compile_key(&kernel, &inputs);
let compiled = device.compile_function(&kernel, &inputs, &budget)?;
let bytes = compiled.to_bytes();
let function = CompiledFunction::from_bytes_for_key(&bytes, &key, &device)?;
let descriptor = ComputePipelineDescriptor::new(StageSource::Compiled(function));
let linked = device.compile_compute_pipeline(&descriptor, &budget)?;
assert_eq!(linked, pipeline);
```

- A compiled function states before linking what its stage will: `stage()`, `requirements()`
  (check it against another profile with `DeviceProfile::check`), `precision_notes()` (the
  pipeline's stage adds those of its own state: a fragment stage's attachment writes, a vertex
  stage's formats its fixed-function vertex input converts),
  `reconvergence()`, `required_subgroup_size()`, `requires_full_subgroups()`, `module_stats()`
  (section 3) and `writes_memory()` (stores or atomics, which a render pipeline drawn in more than
  one color group refuses).
  `DeviceProfile::compile_entry` (a bare module's entry) also returns a `CompileReport` of what
  the compile cost.
- A render pipeline's stages compile under inputs that a decode of its functions learns.
  `render_pipeline_key` returns `RenderPipelineKeys`: each stage's function key, and the inputs to
  compile a missing stage under. It plans the vertex function to learn where the fragment
  function's push fields start; a caller that compiles the vertex function anyway asks
  `render_stage_inputs`, which plans nothing, and sets the fragment inputs' `push_base` to the
  compiled function's `fragment_push_base()`. The fragment inputs' `held_colors` names only the
  attachments whose output the function itself rounds, blends or encodes. One the device converts,
  such as `RGBA8Unorm`, has no entry, and link refuses a fragment compiled with one that says
  `ChannelWrite::Device` (`NeedsInput(ColorWrites)`). A compute pipeline's kernel has the like:
  `kernel_inputs_read(&kernel, &inputs, &budget, &entries)` narrows the stage-input descriptor to
  the attributes its entry reads, and the kernel keys and compiles under those, so states that
  differ only in an attribute it never reads share one compiled function. Those are the plain
  module's inputs; `inputs.kernel_variant(variant)` gives each `KernelVariant`'s (`Plain`,
  `PartialThreadgroups`, `EmulatedSimdgroups`), so consumers that lower a kernel's variants on one
  device lower one module per variant. What a creation reads of
  the descriptor past the fetch -- its layout agreement, its reflection, and `compute_pipeline_key`
  -- reads it whole.
- A key names an artifact by its inputs and versions; a content digest names it by what it says.
  `pipeline.content_digest()` hashes everything but the key and profile. A cache of driver objects keyed on the digest survives a
  release that bumped `SEMANTICS_VERSION` without changing the output. A digest identifies
  content; it authenticates nothing.
- A compiled function keeps its last relocation beside it, so a sweep of pipeline states over
  one function pair takes the same `Arc<[u32]>` on every creation.
- A memo that holds pipelines in memory and bounds itself by bytes can weigh one it never encoded.
  `pipeline.footprint()` is the bytes a `RenderPipeline` or a `ComputePipeline` keeps live --
  every word of every stage, each stage's constant data and notes, and its own storage -- so a
  pipeline kept without
  `to_bytes()` is weighed by what it costs rather than by the zero length of an encoding that was
  not made.
- Versions move independently: the crate's (the API), `SEMANTICS_VERSION` (the output),
  `ARTIFACT_FORMAT_VERSION` (the encoding) and `RUNTIME_VERSION` (what the runtime does with an
  unchanged artifact).

## 8. Refusals, requested inputs, and precision

Every failure is typed; match variants, never messages. A refusal says what would change the
answer:

```rust
let floor = runtime_device("runtime-floor")?;
let min_lod = FunctionDescriptor::new(sampling.function("sample_min_lod")?);
match floor.compile_function(&min_lod, &LoweringInputs::new(), &Budget::standard()) {
    Err(Error::Unsupported(refusal)) => match (&refusal.feature, &refusal.needs) {
        (feature, Needs::AnyOf(alternatives)) => {
            println!("refused {feature:?}: needs any of {alternatives:?}");
        }
        (feature, needs) => println!("refused {feature:?}: {needs:?}"),
    },
```

`Error` has these variants:

| Variant | Means | Retry |
|---|---|---|
| `Unsupported` | The device cannot run this exactly. `feature` names the Metal feature, `needs` what would change it, and `cause`, where the feature covers more than one cause, the structure the translator met (`Cause::Access` names an access's: `AccessCause::PointerStore`, `AccessCause::UnderAligned`, ...; `Cause::Arith` the instruction that supplies an aggregate holding a pointer, or a value past the bounds on an aggregate: `ArithCause::PointerAggregateSelect`, `ArithCause::PointerAggregateLoad`, `ArithCause::PointerAggregateParameter`, `ArithCause::PointerAggregateOther` or `ArithCause::AggregateSize`; `Cause::Tessellation` a tessellation input's: `TessellationCause::AttributeStep`, `TessellationCause::Builtin`, ...; `Cause::Imageblocks` an imageblock's: `ImageblockCause::TwoImageblocks`, `ImageblockCause::DataOperands`, ...; `Cause::Identity` the form the identity domains do not lower: `IdentityCause::StorageTextureFormat`, `IdentityCause::TextureState`, ...; `Cause::StageIo` a stage input's or output's: `StageIoCause::AttributeClass`, `StageIoCause::BuiltinType`, ...; `Cause::UnmatchedVarying` how a fragment input differs from what its vertex or mesh function writes: `VaryingCause::KeyUnwritten`, `VaryingCause::NumericClass`, `VaryingCause::BitWidth` or `VaryingCause::ComponentCount`; `Cause::ArgumentBuffer` the structure an argument buffer's texture or sampler handle met: `ArgumentBufferCause::StaticAndHeap`, `ArgumentBufferCause::MemberOffset`, ..., and `ArgumentBufferCause::HeapFeatures` with the capabilities the device lacks); its `Display` prints the cause after the feature | No |
| `NeedsInput` | The compile needs a pipeline input you did not supply | After supplying it |
| `InvalidInput` | The AIR or container is malformed | No |
| `InvalidDescriptor` | The descriptor is invalid as Metal would refuse it, or names a missing entry | No |
| `LimitExceeded` | A deterministic cap (work units, ledger bytes, output size, structural limits) | No |
| `Budget` | The deadline passed | Later |
| `Cancelled` | The `CancelToken` was triggered | Later |
| `Internal` | A translator bug (a panic, a verifier failure) | No; report it |

`Needs` says what a refusal needs:

- `AnyOf`: alternative sets of device capabilities; a device that enables every capability of one
  set compiles it.
- `NotImplemented`: a gap of this version. `NotRepresentable`: no Vulkan mechanism exists.

`location` and `symbol` are diagnostics only. A render pipeline's refusal of one attachment's
state names it (`location.attachment()`). [REFUSALS.md](REFUSALS.md) lists every refusal in the
code, with its device condition.

A compile that needs an input asks for it (`Error::NeedsInput`) instead of guessing: a storage
texture's format, a linked function, a kernel's stage-input descriptor. Supply it and compile
again. A function-constant value is no such input: a constant the request leaves undefined
compiles, as plain Metal's does ([Accepted differences](ACCEPTED-DIFFERENCES.md), "Function constants").

A storage texture's format (`RuntimeInput::StorageTextureFormat { slot }`) comes from what is
bound: `metal::format::storage_image_choice(pixel_format, device.profile())`, placed in a
`VariantKey`'s `storage_images` and compiled as a variant.

**What to cache.** `error.retry()` says whether the same request can succeed later.

**Where a refusal comes from.** `error.basis()` (a `RefusalBasis`) says where the belief that the
input must be refused comes from: a refusal's follows from its `needs` (`Device` for what a
device lacks, `Ours` for `NotImplemented`), except an `UnmatchedVarying` that needs
`NotRepresentable`, which is Metal's own link error (`MetalMeasured`, measured on the M3 Max by
the conformance case `unmatched-varyings`; behind a mesh function Metal links any type, so there a
type that differs is `Ours`); a cap, the deadline and a translator bug are `Ours`;
malformed input, an invalid descriptor, a requested input and a cancellation are `None`. The
runtime's `Error::basis` answers a translation error so.

**Precision.** Where an output gives a near-equivalent of Metal's answer, its stage lists it in

`precision_notes` (a `PrecisionNote`, each documenting its bound). Among them is whether subgroup reconvergence after divergence is the
device's own (`DeviceReconvergence`, where the profile lacks maximal reconvergence and the
stage holds a group operation or barrier that depends on it; a fragment function's derivative,
implicit-LOD sample or LOD query, a threadgroup barrier, and a kernel's group operation in a block
the translator proves uniform for the threadgroup depend on it only in a loop that a back edge
re-enters from inside a selection). [Precision notes](PRECISION-NOTES.md) lists every note.

**The runtime's errors** are its own type, `metal2vulkan_runtime::Error`;

[REFUSALS.md](REFUSALS.md) lists its refusals with their basis, and the pages of [its guide](README.md) state each known gap.

## 9. Degrade notices

[Precision notes](PRECISION-NOTES.md).

## 10. Accepted differences

[Accepted differences](ACCEPTED-DIFFERENCES.md).
