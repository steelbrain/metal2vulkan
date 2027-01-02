# The API

`metal2vulkan` compiles Metal AIR into Vulkan pipelines through an API shaped like Metal's object
lifecycle. You hand it Metal-shaped inputs (a device description, a library, pipeline
descriptors, what a draw or dispatch binds) and get back plain data to create and record Vulkan
objects with: SPIR-V per stage, one pipeline layout, fixed-function state, and per-draw descriptor
writes and push-constant bytes. You never parse AIR, never patch SPIR-V, never derive binding
numbers from Metal indices, and never classify errors by message text.

This guide walks the flow on the repository's own fixtures. Every `rust` block is quoted from
[`examples/api_preview.rs`](../crates/metal2vulkan/examples/api_preview.rs), which the test suite
runs (`tests/api_preview_example.rs` fails when a block here stops matching it). Sections 9 and 10
also cover the runtime crate (`metal2vulkan-runtime`): the precision notes it carries and its deliberate
differences from Metal. The runtime's own guide is [its README](../crates/metal2vulkan-runtime/README.md).
For recovery after a refused commit, see
[queues, command buffers and events](../crates/metal2vulkan-runtime/README.md#queues-command-buffers-and-events).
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
fails when a page links to a hidden or internal item, and when this guide, `docs/VALIDATION.md`,
`docs/REPLAY-STREAM.md` or the runtime's README names a lab job's id.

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
  reads neither, and checks a buffer access at a run-time offset in the shader ("The forms" below).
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

### The forms

The description decides everything a compile does; nothing else chooses a form. Every compile,
the runtime's, the command line's, the compile worker's and every validation tool's, takes:

- **Bounds on a buffer-slot access at a run-time offset.** Such an access stays inside the range
  the consumer supplied: the shader checks it on every device, whatever buffer robustness the
  device enables.
- **The device's arithmetic.** The device's own maths library, divisions, fused multiply-adds,
  `float` denormals, rounding order of `dot`/`mix`/`fast::sqrt`, the grouping and fusion of
  fast-math sums and products (each operation in the AIR's order, its own fast-math flags its
  decoration), NaN bits, and the operand of `fmin`, `fmax`, `min3`, `max3`, `clamp` and
  `saturate`, on every device and with no exact form.
  Each records a precision note with its bound, on every device.
- **The device's native forms.** The device's own sampler (its filter, footprint, level,
  anisotropy, texel conversion and comparison, a cube's face and a two-plane YCbCr texture's filter
  among them),
  with no switch: the device's answer is the contract, recorded as `PrecisionNote::DeviceSampling`
  with its measured bound. The device's own `half` rounding and its blend of a `half` color have
  no switch either: each records its note.
- **The identity domains** (the only form): pointers are device addresses used directly and a
  texture's or sampler's handle is its `gpuResourceID` ([RESOURCE-ID.md](RESOURCE-ID.md)). They
  need `bufferDeviceAddress` and `shaderInt64`; `Device::from_queries` refuses a device without
  them (`Unsupported{IdentityDomains}`). Under
  them a buffer slot is reached at its own device address (`gpuAddress` plus the bind offset),
  pushed less 2^31 as `PushField::SlotGuestBase` (section 5), with no root table and no
  descriptor. The constant blob (the program-scope constants whose address merges, escapes or is
  compared, or that are read through another type than their own) is the module's own there: a
  `Private` array of its words, zero-padded to 16 bytes, which every load is checked against. A
  program-scope array read through its own type alone is a `Private` array of its elements, its last
  element again up to 16 bytes, since NVIDIA's compiler lays such arrays end to end and fetches four
  words side by side from 16-byte boundaries alone (615.71.09, an RTX 5080 Laptop GPU). A
  function's constants of 4 KiB or more together are the pipeline's instead, in every stage:
  the blob, with each of them in it, is `StageModule::constant_data`, a `ConstantData`, whose bytes
  for the address it lies at (`ConstantData::at`) the consumer keeps
  in memory nothing writes for as long as the pipeline runs, and whose address it pushes
  (`PushField::ConstantDataAddress`, a `u64`, a multiple of 16). Its loads are checked against its
  length the same way, so an index past a table's end reads no other memory. A function where one
  pointer may be either such a constant or an address loaded from memory has that constant there
  too, of any size, and reads through that pointer at the address, as through every loaded pointer,
  with no length checked. Constants that hold the addresses of others, which the function loads (a
  table of tables, a structure of a table and its length, a list), are there too, with those they
  name: `ConstantData::at` makes each address they hold from the one it is given. An access of the slot whose byte offset is not a
  translation-time constant is checked against the slot's buffer (`PushField::SlotBounds`), from
  the buffer's start to its end, as Metal's domain is the buffer: an offset before the bind
  offset reads and writes the buffer's bytes there. Outside the buffer, a load reads zero and a
  store or atomic does nothing (section 5). An access at a constant offset is not checked, but for
  a load the translator makes where the program did not run it, which is checked at any offset: a
  kernel's load of a `constant T&` parameter's object made in its entry block ahead of the branch
  it stood behind, and a load of a branch's arm that Metal's backend speculates. A pointer loaded
  from memory or made from an integer is used as given: no binding bounds its accesses, but for
  the null floor (section 5), where an access under 64 KiB, a null pointer or a member of one,
  reads zeros and writes nothing. A slot
  whose argument states an alignment of at least 4 (`air.arg_type_align_size`) is reached from
  that address as it is: each access is at the pushed word plus its 32-bit byte offset plus 2^31,
  modulo 2^32, zero-extended, which is the address plus the offset read as signed, exact as the
  runtime makes no buffer longer than 2 GiB (`MAX_BUFFER_LENGTH`); a constant part of the
  offset joins the 2^31 in one constant. An access of 8 or 16 bytes at an offset proven a multiple
  of its size is one `uvec2` or `uvec4`. The function states `RuntimeFact::AddressAlignment` with
  that alignment (at most 16), and the runtime refuses a dispatch whose bound address is not a
  multiple of it, as Metal's API validation refuses the bind offset (an accepted difference,
  section 10). Plain Metal reaches each element of an argument of 8- or 16-byte alignment bound at
  a multiple of 4 exactly where the program put it (an Apple M3 Max, macOS 27.0.1,
  `crates/metal2vulkan-conformance/probes/misaligned_buffer_binds.m`), so a function compiled with
  such a slot in `LoweringInputs::word_bound_buffers` states the argument's alignment up to what
  the slot's accesses need, 4, or 8 where a 64-bit atomic may reach it (any slot, where one goes
  through a pointer loaded from memory), and its accesses through the address claim no more
  `Aligned` than that; the runtime's dispatch or draw of such a bind runs that variant. A slot whose argument states an alignment below 4, or none, is reached the same way where each of
  its accesses is one 1- or 2-byte unit no wider than that alignment (an `i8` access of a `uchar`
  buffer, an `i16` one of a `ushort` buffer) on a device with that width's storage access. Any
  other slot is reached from the word below each access, its offset sign-extended, so an access
  before the bind offset reaches below the bind address as Metal's does. Fields past a
  function's push window go to a parameter block in memory, read at the device address
  `PushField::ArgumentTableAddress`, which the window always holds. The function reads the block
  16 bytes at a time at multiples of 16 (its size, `argument_table_size`, is a multiple of 16) and
  never writes it, so the consumer places it at a multiple of 16 and leaves it unchanged while
  the command reads it. Every stage's window is `W` bytes, the device's `maxPushConstantsSize` up
  to 256 (`DeviceProfile::push_window`; at least 128, Vulkan's least), the one value a consumer's
  pipeline layout holds as its push range; the profile's fingerprint holds the limit, so devices
  of two windows share no artifact. A kernel's window is `[0, W)`: a dispatch region and 24 buffer
  addresses below its tail at 256 bytes, 8 at 128. A render
  pipeline's two functions share one range `[0, W)`: the vertex function's window is
  `[0, W - 8)`, `[0, 248)` at 256 bytes and `[0, 120)` at 128, and the fragment function's runs
  from the vertex function's end to `W`. A post-tessellation
  vertex function's window is `[24, W - 8)`, or `[32, W - 8)` in a state made for indirect command
  buffers that reads no command's record, and its fragment function's starts there or past: the
  pipeline's control stage pushes its fields (8 to 28 bytes) at 0, so the pair's fields, which
  spill where they pass their windows, never take its bytes. A
  vertex function is lowered without knowing its fragment function, so it leaves the last 8
  bytes, where a fragment function whose fields spill always pushes its block's address; that
  costs only a vertex function whose own fields pass `W - 8` bytes, which spills where it would
  have filled them. The fields only a checked access reads
  (`PushField::ZeroAddress` and each `PushField::SlotBounds`) come last in the order, so they
  are the first to move to the block. Each function's push ends with its tail, 24 bytes or more above its other pushed fields: its highest
  `PushField::SlotBounds` or `PushField::ZeroAddress`, moved there, or where it pushes neither, the
  zero word `PushField::TailWord` at `PushPlacement::tail_word`, with which its `push_range` ends;
  a function that pushes one field of 8 bytes or fewer has none. A driver that uploads a stage's
  push bytes up to the highest one the stage reads then holds every load it widens from the other
  fields. The function reads its tail at its start, and each of its other pushed fields reads as
  null where the tail holds what the consumer never pushes there (a tail word other than zero,
  bounds whose two words are both all ones, a zero-range address of all ones), so the consumer
  pushes the tail word zero with the other fields; the bytes of the hole are not read. A kernel that reads a grid builtin reads `PushField::DispatchRegion` on
  every dispatch: a dispatch the host knows states Metal's grid and its piece's first threadgroup
  there, and an indirect dispatch a zero grid, whose kernel takes `NumWorkgroups` times its
  workgroup size. It reads its first threadgroup from every region (0 where the
  dispatch is not split, and for an indirect one) and declares `MultiRegion`, default 0: at 0
  Metal's threadgroup size is the pipeline's workgroup size; at 1 it is the region's, for a region
  whose workgroup size is not Metal's (an edge region). A kernel whose workgroup is its
  threadgroup (one outside the flattened SIMD-group tiers) also
  declares `SpecKey::DeepThreadgroup`, default false: at true its workgroup is one row of the
  threadgroup's threads, `(sx·sy·sz, 1, 1)`, each thread's position its `LocalInvocationIndex`
  unflattened in Metal's order, so a threadgroup deeper than a device's
  `maxComputeWorkGroupSize[2]` runs; a runtime sets it for a region deeper than
  `pipeline::DEEP_THREADGROUP` (64) alone, so every other pipeline specializes it away. Such a
  kernel's `WorkgroupSize` parts are the plain constants `SpecKey::WorkgroupSize`, one an axis:
  the threadgroup, or one row of it where it is deep (section 3 names the call that gives them);
  no module's `WorkgroupSize` part is an `OpSpecConstantOp`. A vertex function that writes a
  position and a `[[point_size]]` it computes declares `SpecKey::PointClass`, default false: at
  true a vertex whose size is not greater than 0 takes a position outside the clip volume, so its
  point draws nothing, as Metal draws a point of size 0. A runtime sets it for a pipeline of the
  point topology alone, since the same function's lines and triangles have no size. One that writes
  a `[[point_size]]` it does not state as 1 declares `SpecKey::PolygonPoints`, default false: at true
  it stores a size of 1, at which Metal draws a triangle's vertices as points whatever the function
  writes; a runtime sets it for a pipeline of a triangle topology that takes `VK_POLYGON_MODE_POINT`.
  `MetalDeviceProperties::max_threads_per_threadgroup` is
  the capped `maxComputeWorkGroupInvocations` on every axis. A texture slot's `gpuResourceID` is pushed as
  its `PushField::SlotGuestBase`, and its texture is the element at the ID's index of set 1's two
  fixed arrays, the same layout for every pipeline ([RESOURCE-ID.md](RESOURCE-ID.md)); it binds no
  descriptor of its own and declares no specialization constant. A storage cube or cube array slot
  is declared as the 2D array of its faces and written and read by face at layer `6 · cube + face`,
  so the storage element a consumer holds for a cube texture is that 2D-array view of its layers. A
  sampled cube or cube array slot read by face, a depth one's included, is its cube view, which the
  read samples through element 0 of its numeric type's sampler array (the default sampler, nearest
  with every level reached) at the texel's centre and the read's level, its operands tested in the
  shader ([RESOURCE-ID.md](RESOURCE-ID.md)). An argument buffer's texture is the element at the
  index of the `gpuResourceID` its member holds, with no handle table, so a slot and a member of one
  class index one array. A handle need lie in no member the metadata names, nor in one it declares
  of the handle's kind: the 8 bytes a function reads as one are its ID wherever they lie (an untyped
  or a plain buffer cast to an array of textures or of structures of them, at an index the run
  picks, through a pointer it reads or makes from an integer), and the operations on it say whether
  it is a sampled or a storage image. A query of its size says neither, and the handle may be
  another texture's where the function writes or samples through it, so the size is the greater of
  both elements' answers, of which the one the texture does not own is null and answers 0. No
  variant is chosen there: a
  texture reads through the plain form whatever texture its ID names, its `float` or `half` reads
  take the device's sRGB decode with `PrecisionNote::SrgbTexelDecode`, and no texture is sparse
  (the runtime makes none). A `BGR10_XR` or `BGRA10_XR` texture is held in the
  UNORM format of its bits (`FormatEmulation::ExtendedRangeUnorm`): `BGR10_XR` in
  `A2B10G10R10_UNORM_PACK32` with alpha read as one, `BGRA10_XR` in `R16G16B16A16_UNORM`, each
  viewed with red and blue exchanged to keep Metal blue in the low field. The format table holds
  `BGR10_XR_sRGB` and `BGRA10_XR_sRGB` in the images of `BGR10_XR` and `BGRA10_XR`, whose colors
  only a function lowered for the texture decodes (below). Every
  `float` or `half` sample, gather and read of a sampled colour image, at a slot or through an
  argument buffer, keeps the device's value, maps every lane, and selects the mapped lane where
  the texture's word (a slot's pushed ID's; a member's carried in its handle, bit 30 and the
  word's low bits) names one of those formats (one range test, raw values 550 to 554) and the lane holds a channel's code (by the word's
  border texels), with no branch: each lane is mapped from the field's normalized value `u` to
  Metal's value, `(u · m - 384) / 510` (`m` 1023, or `65535 / 64` for a 16-bit field), a read's and
  a gather's code first taken whole, alpha's clamped to `[384, 894]`, and the quotient formed as two
  products whose sum rounds once, the sum decorated `NoContraction` so no device factors it into one
  product: Metal's correctly rounded value at every code. A slot's word test, lane flags and
  constants are made once per binding in the function's first block. A read the device's
  robustness bounds tests its operands, at every such read, and reads a code lane outside as 0,
  Metal's out-of-bounds texel. A sample is the device's filter of the codes, which the map keeps. A
  sample of a `BGRA10_XR` texel whose fields' low 6 bits are not zero filters them in (within
  `63/64` of a code step), the runtime's known gap. A sample or gather past the edge through a
  border address mode reads the device's border in code space (opaque white `1.2529`, `BGRA10_XR`'s
  `1.2549`; black `-0.7529`) where Metal's is 0 or 1, but in a function lowered under
  `LoweringInputs::extended_borders`. It takes such a sample a second time through the sampler of
  another border colour at the same index of set 1's binding 7
  (`metal::sampler::SamplerUse::with_other_border` makes it, and
  `CombinedSampler::constexpr_border_sampler` a constexpr sampler's), whose difference is the
  border's weight, and takes the border's code out by it. Set the input where a texture of these
  formats and a sampler that reads a border (`SamplerWord::READS_BORDER`) may meet in one sample;
  `StageInterface::handle_samplers` says whether the function may sample through a sampler no slot
  names. It enters the compile key only where set, with an input that maps such textures. Where no
  slot of a function is bound to a `BGR10_XR`, `BGRA10_XR` or `RGB10A8_2P_XR10` texture, set
  `LoweringInputs::no_extended_slots`: its slots' samples, gathers and reads are then the device's
  texel with no such arithmetic, but at the slots `two_plane_slots` and `xr_srgb_slots` name, and a
  texture of those formats bound at one of the others would read as its raw UNORM fields. Where a
  function reaches none of them through a handle, `LoweringInputs::no_extended_handles` says the same
  of its handles, but under `two_plane_handles` or `xr_srgb_handles`, which map every one. Each input
  enters the compile key only where set, and a function lowered without them reads every texture as
  before.
  A `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture is decoded by a function lowered for it: name each slot bound to one in
  `LoweringInputs::xr_srgb_slots`, and set `LoweringInputs::xr_srgb_handles` for a function that may
  reach one through a handle (`StageInterface::handle_float_images`). There the range test reaches
  555, and each `float` or `half` sample, gather and read takes its mapped color lanes through the
  signed sRGB transfer, rounded to the nearest `1 / 8192`, where the word names either (alpha is
  linear): one
  routine for each lane count, which the function's sites call and whose division and `Pow` run
  only for such a texture. Metal filters the decoded values. A function of at most 16 samples
  that may filter textures named in `xr_srgb_slots` does too, where they are 2D or 2D array: each
  such site branches to a routine that reads the footprint's texels, decodes each by a polynomial
  and sums them in `f32`, a border texel a linear 0 or 1, where the word names either and the
  sampler filters (a level from derivatives is Vulkan's, `PrecisionNote::DeviceSampleLevel`).
  `LoweringInputs::xr_srgb_state` states what is bound there, and `XrSrgbState::of` answers it from
  the resource IDs' words and the textures' level counts: where no bound sampler filters, a sample
  through a slot holds no filter; where each that does is linear and isotropic, addresses the plane
  by no border and reads one level, of textures that read a channel in each color lane and 1 in
  alpha, the routine is a gather a channel; for
  any other state, which the default says, it is a loop of a fetch a texel. A constexpr sampler's
  state is the function's own. Every other sample (a handle's, one through an argument
  buffer's sampler, a 1D, 3D or cube texture's, one through an anisotropic sampler, any in a
  function of more) takes the transfer after the device's filter of the codes, so one that mixes texels of unlike codes lies far from Metal's
  (`PrecisionNote::SrgbTexelDecode` gives the size), and a border texel reads the transfer of the
  border's code. A function lowered without the inputs holds no transfer and
  reads such a texture's raw UNORM fields. The two inputs enter the compile key only where set, and
  a function that makes no such access compiles as without them.
  For a single-level 2D
  `R10Unorm_X6` or `RG10Unorm_X12` texture at a direct slot, supply the slot's
  `LoweringInputs::extended_range` entry and bind its unsigned image.
  `metal::format::ExtendedRange::linear_padded_plane` identifies these formats. Its
  `padded_plane_clear` gives the integer clear values with zero padding.
  For a `read_write` slot a function reads, bound to a texture that reads through a swizzle, supply
  the slot's `LoweringInputs::storage_swizzles` entry: Vulkan gives a storage image no component
  mapping, so the function applies the swizzle to each texel it reads there. Its writes and
  atomics are the same with the entry and without it.
  For a function that reads a texture buffer made with a swizzle, or may read one through a handle
  (`StageInterface::handle_texel_reads`), set `LoweringInputs::texel_swizzles`: a buffer view maps
  no swizzle either, and a texture buffer's resource ID names none. The function then looks up each
  texture buffer it reads in a table of 65,536 `u32`s at the address the consumer pushes
  (`PushField::TexelSwizzles`), entry `i` the `metal::resource_word::TexelSwizzle` of the texture
  buffer whose ID holds index `i`, 0 for each channel's own. A mesh pipeline takes it through
  `VariantKey::texel_swizzles` (`Device::compile_mesh_pipeline_variant`). A function that reads no
  texture buffer compiles as without it.
  For a function of any stage that may reach one through a handle, set
  `LoweringInputs::padded_handles` and supply the full texture resource ID, including its word
  (docs/RESOURCE-ID.md says what an ID without it does).
  `StageInterface::handle_float_images` says whether the function may read or sample a plain
  `float` texture so and `StageInterface::handle_float_writes` whether it may write a `float`
  texture; one that does neither compiles as without the input. The handle selects the unsigned image at the same
  index. A write needs storage writes without a format for that view. The runtime sets the input
  while a plane that shaders may reach lives on the device.
  For a function that may write, through a handle, a texture whose storage image is a view of
  another format (`StorageImageChoice::through_alias`, `ExtendedRange::of_codes`), set
  `LoweringInputs::alias_handles` and put that view at the texture's element: each `float` or
  `half` write then converts the texel as a slot's variant does, by the format the resource ID's
  word names. The runtime sets it in an encoder that declared a write of such a texture.
  A texture slot sampled through a runtime sampler slot
  samples set 1's element of the sampler arrays at the index of the sampler's pushed
  `gpuResourceID`, joined to the texture's element by `OpSampledImage`, and reads the sampler's
  word from that ID. One sampled through a constexpr sampler samples the element at the index the
  consumer pushes for it (`PushField::ConstexprSampler`), where the consumer places the device
  sampler `CombinedSampler::constexpr_sampler` describes, normalized: the shader scales a pixel
  sampler's coordinate. A texture slot's width and height, which a query answers and pixel
  coordinates are scaled by, are the word the consumer pushes for it (`PushField::TextureSize`: the
  width of the bound texture's first level in bits 0-15 and its height in bits 16-31, 0 for nil),
  but for a 3D texture's, a texture buffer's and an argument buffer's texture's, and those of a
  function the words would make spill into a parameter block: these the shader queries of the image.
  An integer write to a storage slot without a format saturates to the channel
  widths the consumer pushes (`PushField::TextureIntegerChannels`). A sample of a 1D or 2D
  texture slot through a bicubic constexpr sampler, at normalized or pixel coordinates, reads how
  Metal's bicubic filter treats the bound texture's texels (its inner taps, its clamp and its border
  texels) from the word the consumer pushes for that slot (`PushField::BicubicTexels`:
  `metal::format::bicubic_texels_word` of the bound texture's format and swizzle,
  `metal::format::BICUBIC_TEXELS_UNBOUND` for a slot bound to nothing). `bicubic_texels_word` has no word for a
  padded plane format (`R10Unorm_X6` and its kind), a stencil format or an integer one, so such a
  texture has no bicubic sample there (the runtime refuses the dispatch, `Gap::BicubicTexels`). A
  sample of an argument buffer's texture pushes nothing: the shader takes the same treatment from a
  table of its own by the format the texture's resource ID names, a padded plane format's texels
  as zero, as Metal's filter reads them. Its
  arithmetic is noted `PrecisionNote::BicubicFilterArithmetic`. The bicubic filter is not
  documented Metal, in 1D or in 2D: what the sample does is Metal's measured answer on an Apple M3
  Max. A 2D texture's is the Catmull-Rom filter (`a = -1/2`) of 4 by 4 taps, bilinear over the
  inner 2 by 2 for a 32-bit float format or a level under four texels; a 1D texture's is the
  bilinear filter of taps `i` and `i + 1` in every format. Both read the texel-space coordinate `x`
  as `q = floor(256 (x - 1/2) + 1/2)`: base tap `i = q >> 8`, fraction `(q & 255) / 256`, rounded
  half up. A 1D texture's taps clamp to the edge texel at both ends under `clamp_to_edge` (macOS
  27.0.1, `RGBA32Float`, `RGBA16Float` and `RGBA8Unorm`: the runtime's device test
  `bicubic_line`). A
  fragment function under the pipeline's private alpha test
  (`PrivateRenderState::alpha_test_enabled`, a compare function other
  than `Never` or `Always`) compares its color 0's alpha with the code the consumer pushes
  (`PushField::AlphaTestReference`): `bind::alpha_test_code` of the encoder's
  `setAlphaTestReferenceValue:`, 1 until the encoder sets it. It is Metal's 8-bit unorm code of the
  reference (a NaN taken as 0, clamped to `[0, 1]`, the exact product with 255 rounded to
  nearest), the form the function converts its alpha to, so a consumer that pushes it compares as
  Metal does. A fragment function that calls `get_sample_position()`
  reads the position from the words the consumer pushes (`PushField::SamplePositions`): the render pass's own positions, or Metal's default ones, in
  sixteenths of a pixel, 16 bits a sample. A fragment function that interpolates at a sample names
  the sample (`InterpolateAtSample`, `GraphicsState::interpolates_at_sample`), which Vulkan forbids
  in a pipeline drawn at custom sample locations: lowered under `LoweringInputs::placed_samples`, for
  a pass that sets its positions, it reads at the pushed one instead. A fragment function's read of a color attachment (framebuffer fetch, section 4) on a
  device with neither ordered form takes no input attachment: it reads, at the integer part of
  its position (its own sample where the pass is multisampled), level 0, the sampled-texture
  array's element at the index the consumer pushes for that attachment
  (`PushField::FetchedColor { color, texels }`, `texels` the read's numeric class), and a
  read-only signed-integer attachment joins `signed_color_attachments`. An attachment the
  consumer reads through an element holding a 2D array view, whose first layer is the slice the
  pass renders, joins `arrayed_fetches`: the function reads that element as an arrayed image at
  the layer the fragment renders, as it reads any other as a 2D image. One whose depth planes the
  pass renders, read through a 3D view of its level, joins `volume_fetches`: the pushed word holds
  the element in its bits 0-17 and the pass's first plane in its bits 18-30. A vertex function that
  writes `[[render_target_array_index]]` compiles in the variant that writes `Layer`, which stores
  0 for an index at or past the render pass's length the consumer pushes
  (`PushField::RenderTargetArrayLength`, `renderTargetArrayLength` at least 1), and one that writes
  `[[viewport_array_index]]` stores `ViewportIndex` 0 for an index at or past the draw's viewport
  count the consumer pushes (`PushField::ViewportCount`). A kernel whose
  private bytes pass the 16 KiB floor every device holds keeps its private memory in the
  consumer's device memory: every alloca it indexes at run time, the frames of its call stack
  among them, is in its private arena,
  whose words for an invocation are the slot of `RuntimeFact::PrivateArena { slot_bytes }` (the
  arena's bytes rounded up to 16) at the address the consumer pushes
  (`PushField::PrivateArenaAddress`, a `u64`, a multiple of 16) plus `i * slot_bytes`, `i` the
  invocation's index in its Vulkan dispatch, `((wz * ny + wy) * nx + wx) * n` plus its
  `LocalInvocationIndex` (`n` the workgroup's invocations), counted in 32 bits. The consumer
  supplies `count * slot_bytes` bytes for each dispatch of `count` invocations, and keeps a
  dispatch's invocations under `2^32`. Such a kernel declares `SpecKey::CountedGroups`, default
  false, which every dispatch whose counts the consumer knows runs under, its
  `PushField::GroupCountsAddress` 0. For an indirect one, whose counts it does not, it makes a
  pipeline with the constant true, dispatches `D` by 1 by 1 workgroups, `D` as many as its memory
  holds slots for and at most 65,535, and pushes the address of the three counts: workgroup `w`
  runs the threadgroups `w`, `w + D`, `w + 2D` and on. The two are apart so that a direct
  dispatch's pipeline has no loop around the kernel. The memory needs no zeros: Metal's private memory is
  undefined until the thread writes it. Every precision note is
  static there: no constant or variant decides one. So far they lower a kernel that reaches memory
  through its buffer slots and the device addresses it loads (an argument buffer's pointer
  member, a stored `gpuAddress`) or makes from integers, and reads, writes, sizes or tests for nil
  its texture slots and its argument buffers' textures, those of an argument buffer a pointer
  member reaches included, reads and writes its `ulong` texture slots (an `RG32` unsigned image,
  declared `Rg32ui` where it is a storage image, the element at its ID's index), updates its
  texture slots atomically (a slot declared `R32ui` or `R32i`, the storage-image array's element
  at its ID's index) and its argument buffers' textures (the `R32ui` or `R32i` class of the
  texture's shape, the same array's element at its handle's index, where the profile's format
  query offers that format the atomic usage; the texture's reads and writes stay on its class
  without a format), writes and reads its storage texture slots at a level other than the
  constant 0 (element `first + min(l, max(n, 1) - 1)` of set 1's storage-image array where the
  level `l` is below the bound texture's level count `n`, `PushField::TextureLevels`, and
  `first` its run's first element, `PushField::TextureLevelBase`:
  [RESOURCE-ID.md](RESOURCE-ID.md)) and its argument buffers' textures so (the same by the last level
  and the run in the texture's entry of the table at `PushField::HandleLevels`, which the consumer
  writes before it launches the function (`resource_word::HandleLevels`: the last level from bit
  `LAST_SHIFT`), but level 0, which is the element at the handle's index), updates `ulong` texels
  by `atomic_min` and `atomic_max` (each level a 64-bit view of the texture's: a slot's from element
  `PushField::TextureWordBase` of the same array on, a handle's by its entry of the table at
  `PushField::HandleWords`; a texture buffer's at a slot are the memory
  `PushField::TexelBufferMemory` names), reads, writes and updates atomically its texture buffers, slots and
  argument buffers' members alike (a uniform texel buffer where it reads one, a storage texel
  buffer where it writes one, the element of set 1's texel-buffer array at its ID's index; where
  the ID's word names a format the profile holds as words for the usage its bit 11 tells,
  `metal::format::texel_buffer_form`, that element is a view of `R32_UINT` and the function converts its texels itself, under the
  stage's `SpecKey::TexelBufferWords`, which a consumer sets true where such a texture buffer may
  be reached and under which, false, each access is the element's own view's:
  RESOURCE-ID.md, the texture buffer word), and
  samples its texture slots
  through its runtime sampler slots and its constexpr samplers and reads them, and an argument
  buffer's textures, through those (MSL 4.1's `read(sampler, coord)`, its border texel from bits
  0-11 of the ID's word, a slot's pushed and a member's in the argument buffer). Any other
  function is refused as `Unsupported{IdentityDomains}`, whose cause (`Cause::Identity`) names
  the family of the first such form the function holds and whose symbol names the form: one that samples through an argument buffer's sampler or samples an
  argument buffer's texture, uses a slot's swizzle, a two-plane, extended-range or sRGB-twin form, reads an
  argument buffer's texture
  through another numeric type or as raw texels, or uses any other state of a texture or sampler
  beyond its ID.
  An argument buffer's texture reads the element at its ID's index masked to its low 16 bits,
  so a bad ID reads an element of the arrays ([RESOURCE-ID.md](RESOURCE-ID.md)); the change that
  first lowers an argument buffer's sampler masks its index the same way.
  A function writes an indirect command buffer's render commands through the `gpuResourceID` an argument buffer's `command_buffer` member holds: the
  device address of the buffer's records, laid out as `pipeline::IndirectDrawLayout` states. Any
  other access that may reach the member's 8 bytes, such as an index past the structure that
  runs back into it, is a plain access of the argument buffer's memory there, reading or writing
  that word, as Metal's Tier 2 argument buffer is laid out as the equivalent C structure. A
  command's `set_vertex_buffer`, with an attribute stride or without, and `set_fragment_buffer`, its
  `draw_primitives` and `draw_indexed_primitives` of any primitive type (each at a place of its own,
  with a word of 1 for the type it names and of 0 for each other, `IndirectDrawLayout::draws`),
  its `draw_patches` (a plain draw's arguments of patches, the factors' and the patch
  indices' addresses in the index token's place, and the factor scale rounded to `half` beside the count of control points), its `draw_indexed_patches` (the same, and the
  control-point indices' address past that place), its `reset` and its `copy_command` (another
  command's record, where both buffers' commands hold the same slots) write them, each only where
  the command's index is below the buffer's capacity (a copy's source too); a function that copies
  states `RuntimeFact::CommandCopies`, as a record names its pipeline state by a number alone, and one
  that draws states each type it names, or that it finds one as it runs, and whether of an indexed
  draw (`RuntimeFact::EncodedDraw`), as a pipeline draws one topology, and the index buffer that says
  where a strip restarts is one the consumer binds. A kernel's
  `compute_command`, its `set_kernel_buffer`, `set_threadgroup_memory_length`,
  `concurrent_dispatch_threadgroups`, `concurrent_dispatch_threads`, `set_stage_in_region`,
  `set_barrier`, `clear_barrier`, `set_compute_pipeline_state`, `copy_command` and `reset` write the
  records `pipeline::IndirectDispatchLayout` states, and what a pipeline or the command stream holds of them
  the module states: each threadgroup size (`RuntimeFact::EncodedDispatch`), each threadgroup memory
  length (`RuntimeFact::EncodedThreadgroupMemory`), none where the kernel finds it as it runs, and a
  barrier (`RuntimeFact::EncodedBarrier`). The record holds the size and, in a layout of
  `IndirectDispatchLayout::with_lengths`, the lengths, `IndirectDispatchLayout::length` each, whether
  or not the module names them. A command's pipeline state is the low word of the 8 bytes
  a `compute_pipeline_state` member holds, written at `IndirectDispatchLayout::state`: a number the
  consumer gives each state, never 0, of which it finds the pipeline. A kernel that writes one
  states `RuntimeFact::EncodedDispatchState`. A kernel that copies dispatches states
  `RuntimeFact::DispatchCopies`: the consumer gives the copy what it keeps of the source beside its
  record. A function's `set_render_pipeline_state` writes the same of a `render_pipeline_state` member,
  at `IndirectDrawLayout::state`, or `IndirectMeshLayout::state` for a mesh draw, past the last
  command, and states `RuntimeFact::EncodedDrawState`, and its `set_barrier` states
  `RuntimeFact::EncodedDrawBarrier` alone. Any other
  indirect-command operation, a vertex or fragment function's compute command among them, is
  `Unsupported{GpuEncodedIndirectCommands}`. A render pipeline state made with
  `support_indirect_command_buffers` compiles its vertex function under
  `LoweringInputs::indirect_range`: it reads the execution's range at `PushField::IndirectRange`
  and its command, `PushField::IndirectSequence` (a part's sequence index) plus
  `PushField::IndirectBase` (the part's first command), a command outside the range draws nothing,
  and the function pulls every vertex attribute it reads. Where a layout's stride is set per bind
  (`MTLBufferLayoutStrideDynamic`), the function finds the stride its command bound the buffer with by
  `PushField::CommandStrides`, the address of the buffer's header, past which the commands lie: a
  header of zeros, which a direct draw pushes, and commands that inherit the encoder's buffers, leaves
  each stride the pushed one. Where the function's push window does not hold every buffer slot's word,
  it finds the words past it in its command's record too, by `PushField::CommandHeader`, the same
  address under the same rule, so a caller pushes a command's word only where the placement is a push
  offset.
  A caller that runs a buffer's commands as the draws of a multi-draw over their records compiles
  the state's functions under `VariantKey::indirect_records` (`Device::compile_render_variant`):
  each function reads what its command states in the command's record, found from
  `PushField::IndirectRecords` (command 0's record) and `PushField::IndirectLayout`
  (`IndirectDrawLayout::push_word`), and the sequence index is `DrawIndex`, so the device states
  `shaderDrawParameters`. An indexed command draws its index count without an index buffer, and the
  vertex function reads the indices. A direct draw pushes the address of 64 zero bytes and a layout
  of 0, or for patches the address of a record of its own addresses.
  Where the GPU writes the range, the parts' counts come from a kernel built from no Metal
  function, `pipeline::own_kernel(OwnKernel::ExecutionCounts, profile)`: one workgroup a part
  of a run of the buffer's neighbouring commands (all of them, where they inherit the encoder's
  pipeline state) reads the range and writes the part's count, the commands it runs through the
  range's last, into the parameter block `pipeline::ExecutionCounts` lays out, where each part's
  `sequenceCountAddress` reads it. Its interface is a compiled function's: the one push range,
  holding the block's device address at offset 0, and no descriptor.
  A buffer of dispatches holds the records `pipeline::IndirectDispatchLayout` states, which a host
  or a kernel (above) writes. A caller runs a command as a
  `vkCmdDispatchIndirect` of the counts its record holds, with a kernel compiled under
  `LoweringInputs::indirect_records`: it finds the buffers its command binds, its
  `PushField::DispatchRegion` and its `PushField::StageInRegionAddress` in the record at
  `PushField::IndirectRecords`, as `PushField::IndirectLayout`
  (`IndirectDispatchLayout::push_word`) says, a buffer the command does not bind being the pushed
  one. Where the GPU writes the range, `pipeline::own_kernel(OwnKernel::RangeDispatches, profile)`,
  one workgroup a command, writes each command's counts, or 0 for one outside the range, into the
  parameter block `pipeline::RangeDispatches` lays out; and where commands are of several
  threadgroup sizes, 0 too for a command whose record holds another size than the block's
  (`RangeDispatches::SIZE_AT`), and where they are of several pipeline states, for one that names
  another state than the block's (`RangeDispatches::STATE_AT`).
  A buffer of mesh draws holds the records `pipeline::IndirectMeshLayout` states, which a host
  writes, or a function of a `render_command`'s `draw_mesh_threadgroups`, `draw_mesh_threads`,
  `set_object_buffer`, `set_mesh_buffer`, `set_fragment_buffer` and `reset`: the header's mark tells
  a function the buffer from one of other draws, in which its mesh draws write nothing. The module
  states each threadgroup size a function names (`RuntimeFact::EncodedMeshThreadgroup`), none where
  it finds it as it runs, and each length it sets of the object threadgroup memory
  (`RuntimeFact::EncodedObjectMemory`), which no record holds. A mesh pipeline whose descriptor has `support_indirect_command_buffers` is compiled once,
  each `Function` stage under `LoweringInputs::mesh_records`: it finds the buffers its command binds
  and its `PushField::DispatchRegion` in the record at `PushField::IndirectRecords`, its own command's,
  as `PushField::IndirectLayout` (`IndirectMeshLayout::push_word`) says. A caller draws a command by
  one `vkCmdDrawMeshTasksIndirectEXT` of the counts its record holds, with
  `PushField::GroupCountsAddress` its grid's there, both of which depend on whether the state has an
  object function (`IndirectMeshLayout::draw`, `IndirectMeshLayout::grid`). A direct draw of such a
  pipeline is pushed a record of its regions alone (`IndirectMeshLayout::region_bytes`) and a layout
  word of 0. The range kernel above writes these counts over a range too, of any size.
- **A blit's copy between a buffer and a multisample texture's samples.** No Vulkan copy command
  takes a multisample image, so a runtime moves a colour's, a stencil's or a 16-bit depth's samples with
  modules built from no Metal function, in Metal's layout as measured (copy unit `i` of a row of
  the region is texel `i / n` of the row, sample `i % n`, for `n` samples). Out of the texture,
  `pipeline::own_kernel(OwnKernel::SamplesToBytes { aspect, arrayed }, profile)`: a compute
  stage of `SampleBytes::WORKGROUP` invocations a workgroup along x, one a unit, dispatched with
  `ceil(width * samples / 64)` workgroups along x and one a row of the region along y, which reads
  each sample through set 1's sampled-image array (binding 0) at the texture's element and stores
  its unit (a 16-bit depth as the code nearest its value) at a device address. Into it,
  `pipeline::own_draw(write, profile)`: a vertex stage that draws one triangle over the viewport
  from `VertexIndex` 0 to 2 and a fragment stage, run once a sample (it reads `SampleId`; the
  pipeline enables sample shading at 1), that reads its unit at a device address and writes it
  as `SampleWrite` says: `FragDepth` for a 16-bit depth (`PrecisionNote::RoundedSampleDepthCopy`),
  `FragStencilRefEXT`, or, on a device without stencil export, no output, the invocation demoted
  where the bit `SampleBytes::BIT_AT` names is clear in its unit, for a draw a bit. Both take
  `SampleBytes`' parameter block, its device address the one push field at offset 0
  (`PushField::ArgumentTableAddress`). A colour texel's bytes (`SampleAspect::Color` of a
  `TexelBytes`) both modules move as the unsigned integers of a view of the format that has them
  (`R8_UINT`, `R16_UINT`, `R32_UINT`, `R32G32_UINT` or `R32G32B32A32_UINT`), so that no conversion
  touches a NaN, a signed zero or an sRGB code. Two more units serve a consumer's own work with no
  Metal counterpart (the runtime's save and restore of a multisample texture's contents): a 24-bit
  depth's code in the low bits of its word (`SampleAspect::Depth24`), and a 32-bit float depth's bits
  (`SampleAspect::Depth32`, which a blit's copy out of such a depth takes too).
- **A pass's clear made by a draw**, for a consumer whose driver's own clear won't do.
  `pipeline::own_clear_draw(color, profile)`: the same vertex stage, and a fragment stage that
  writes one colour of four floats into color attachment `color` alone, whose format is no integer
  one. The colour itself is the push field at offset 0 (`ClearPush`, 16 bytes), and no address.
- **A kernel's bound buffers** (`DeviceProfile::binds_kernel_buffers`). Under the identity
  domains, on a device that answers this query, a kernel reaches each buffer argument through a
  storage buffer of set 0 bound over that buffer, not at its address. The descriptor covers the
  buffer's own bytes in the `VkBuffer` that holds them, from its first byte rounded down to the
  device's buffer base alignment (`DeviceProfile::buffer_base_alignment`,
  `max(minStorageBufferOffsetAlignment, 16)`) to its last, and the slot's bytes from there to its
  bind address are pushed (`PushField::SlotBindOffset`, section 5). The pipeline is made with
  `VkPipelineRobustnessCreateInfo` naming robust buffer access 2 for its storage buffers
  (`RuntimeFact::RobustStorageBuffers`): a load outside the descriptor's range reads zero and a
  store there does nothing, so no access is checked in the shader (no `PushField::SlotBounds`, no
  `PushField::ZeroAddress`) but an atomic, which keeps its check against the view's length and
  answers 0 outside it (Vulkan states an atomic outside the checked range a write with an
  undefined answer). The function requires `VkFeature::PipelineRobustness`, and states each
  slot's `RuntimeFact::AddressAlignment` as an address slot does. The query is Vulkan's alone:
  the features `pipelineRobustness` (enabled), `robustBufferAccess2` (supported, and not enabled)
  and `robustBufferAccessUpdateAfterBind`; then the limits set 0's layout reaches:
  `maxPerStageDescriptorStorageBuffers`, `maxPerStageDescriptorUpdateAfterBindStorageBuffers`,
  `maxDescriptorSetStorageBuffers`, `maxDescriptorSetUpdateAfterBindStorageBuffers` and
  `maxPerStageResources`, each at least its 31 bindings (`KERNEL_BUFFER_BINDINGS`), and
  `maxStorageBufferRange` at least `IDENTITY_BUFFER_BYTES` (2^31) plus the base alignment less
  1. The last limit that layout reaches, `maxPerStageUpdateAfterBindResources`, counts the set 1
  a runtime makes beside it, which the runtime checks before it enables `pipelineRobustness`.
  Where the lowering inputs ask for it (`LoweringInputs::stated_alignments`, false by default; a
  runtime that can lower a kernel again per dispatch sets it), such a kernel's buffer argument of
  alignment 4 or 8 is held to the 8 or 16 its loads and stores state, where each lies at a multiple
  of it from the bind address: a `float *`, or a structure of `float`s, read through a `float4 *`. Each such access is then one `uvec4` or `uvec2`,
  where it is four words or two otherwise, and `RuntimeFact::AddressAlignment` states the wider
  alignment. A bind below it, at a multiple of 4, takes the kernel lowered again with the slot
  in `LoweringInputs::word_bound_buffers`. A `packed_float4 *` and a `vload4` state their element's
  alignment and stay words.
  Four kinds of slot keep their device address by structure, on every device: a slot a wide
  pointer may reach (a pointer the function stores, converts to an integer, or merges with one
  loaded from memory or made from an integer), a slot a typed atomic reaches, a slot the
  stage-in fetch reads, and a slot the dispatch binds at a multiple of 4 below its argument's
  alignment (`LoweringInputs::word_bound_buffers`), as a view's `uvec4` and `uvec2` units take
  the bind offset to be a multiple of that alignment. Every render stage keeps addresses. Of the
  committed profiles, lavapipe's (a `maxStorageBufferRange` of 128 MiB) answers no.
- **A kernel's constant views** (`DeviceProfile::binds_constant_buffers`). On a device that binds
  a kernel's buffers, where the lowering inputs ask for it (`LoweringInputs::uniform_constant_buffers`,
  false by default; a runtime that can lower a kernel again per dispatch sets it), a kernel reads
  each constant-space buffer argument it only reads, with no ordered or atomic access, that is
  not a visible-function table, and that every access reaches at a translation-time constant
  offset at or past the argument's address, through a uniform buffer of set 0 at binding
  `31 + place` (std430, `u32[]` of `maxUniformBufferRange` words up to 2^31 bytes), and the pipeline takes robust buffer access 2 for uniform buffers too. The
  descriptor starts at the argument's address, a multiple of `DeviceProfile::uniform_base_alignment`
  (`max(minUniformBufferOffsetAlignment, robustUniformBufferAccessSizeAlignment, 16)`), so the slot
  pushes no `PushField::SlotBindOffset` and each load indexes the view by a constant, in words: a
  field of 16 or 8 bits is read from its word, so the descriptor's range is the binding's length
  rounded up to a multiple of 4. A load the translator makes speculative in the entry block (a `constant` reference read behind a bounds
  branch) is at its constant offset too, and the view's robust access contains it. An argument
  with an access at an offset the translator does not emit as a constant (an index the memory plan
  does not prove one value, a loop's or a thread's, a `select` or phi of pointers, a copy that
  loops), or at a constant offset before its address, keeps its storage buffer: on the Iris Xe,
  ANV compiles the first through a uniform view to more registers, with spills, and a uniform view
  holds none of the bytes before the bind address, which the buffer's storage view reaches as Metal
  does. A slot in `LoweringInputs::storage_constant_buffers` keeps
  its storage buffer too: the consumer's choice for a binding no uniform range holds, an address off
  the uniform base alignment included. The query is Vulkan's alone: `binds_kernel_buffers`; the
  uniform-buffer limits of set 0 (`maxPerStageDescriptorUniformBuffers`,
  `maxDescriptorSetUniformBuffers` and their update-after-bind twins) each at least 31;
  `maxPerStageResources` at least 62; and `minUniformBufferOffsetAlignment` and
  `robustUniformBufferAccessSizeAlignment` each at most `CONSTANT_COPY_ALIGNMENT` (64), where a
  runtime places each `setBytes` copy with its tail zeroed to the latter past the copy's bound,
  its length rounded up to a multiple of the larger of `robustStorageBufferAccessSizeAlignment`
  and 4, which is each of its views' range (section 10).

Loops run as written: no execution bound is translated in.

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
  `counter_sums_unusable`, `integer_bounds_misread` and `loop_bools_misread` each move it where they are
  true. Facts that follow the machine's memory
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
- `function.stitchable_reflection(&budget)` reads the signature a stitching graph uses.
  It gives the result type and the arguments in declaration order, with their optional names.
  A structure includes each member's byte offset and type. A packed vector has the data type
  of the corresponding vector and keeps its packed size and alignment. `StitchableKind::Other`
  covers types without a Metal data type and stops recursion after twelve nested descriptors.
  This query returns `None` for functions without stitching information and for older AIR
  signatures that supply only sizes and alignments. A malformed descriptor can fail this query
  independently of shader translation and ordinary library reflection.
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
one it slows, and the runtime's README has the figures (Known gaps of pipeline states). The estimate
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
  caps (its README, "Kernels past the stage bound", which gives the figures and the render
  stages' own bound). A kernel past the bound only because it emulates its SIMD groups is planned
  again keeping the device's widest subgroup mode pinned: the re-plan takes the pinned module
  where it weighs less than the emulated one by the stage weight; otherwise the emulated one goes
  on.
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

### Other compute features

- **Visible functions and recursion.** Linked visible functions and function tables compile. An
  intersection function table compiles in a stage that links no intersection function, where its
  entries are empty or Metal's opaque triangle function; an intersection through one in a stage
  that links an intersection function is refused, `IntersectionFunctionTable`. Recursion through
  visible functions runs on a stack of frames sized by `max_call_stack_depth`, a stack for each
  function of it where that takes fewer bytes. A call that finds the stack full returns zero. A
  table or a function pointer passed as an argument is, in the function called, the caller's, and a
  recursion may pass on another each time. A table may be chosen at run time between a bound one, an
  argument buffer's and the null table.
- **Linked functions: names and constants.** A visible-function reference resolves to the linked
  function whose `LinkedFunction::name` it names: its specialized name where it was made with one
  (`with_specialized_name`, Metal's `MTLFunctionDescriptor.specializedName`), else its library
  function's own; its body is still that library function's. A linked function whose module
  declares function constants is specialized with its own values before it is linked, its
  module's static initializer run over them. A function made specialized
  (`LinkedFunction::specialized`: with constant values, or by `newFunctionWithDescriptor:` with or
  without them) reads a constant it was given no value for as an entry's undefined constants read
  (section 10, "Function constants"). One made unspecialized (`newFunctionWithName:`) that reaches
  one of its module's constants refuses the pipeline at a call that survives specialization,
  `DescriptorError::LinkedFunction` with `LinkProblem::UnresolvedConstant { index }`, guarded by
  `is_function_constant_defined` or not, as Metal fails the creation ("cannot lower module with
  unresolved function constants"); one that reaches none links. The specialized name and the
  specialization are part of the compile key. A reference resolves against `functions` and
  `private_functions` (`LinkedList::resolves_references`), never against `binary_functions`,
  whose functions only a visible-function table calls: a reference only a binary function names
  is `NeedsInput(LinkedFunction)`, as Metal fails the creation ("unresolved visible function
  reference"). Two different functions of one name, one in `functions` and one in
  `binary_functions`, are two functions a table holds, each with its handle, and the reference
  calls the one of `functions`, as Metal links them.
- **Linked functions: types.** A reference resolves to the linked function of its name whatever
  the definition's type is, and Metal makes every such pipeline (the probe
  `linked_function_signatures.m`, an M3 Max under macOS 27.0.1). The call passes its arguments by
  position: one past the definition's last parameter is dropped, and a parameter past the
  reference's last argument reads zero. An argument of another plain-value type (an integer or
  floating-point scalar or vector, a `bool` as one bit) passes its bits: all of them at the same
  width, its low bits to a narrower parameter, its bits with zeros above to a wider one. The result
  passes back the same way; a definition returning nothing returns zero, and a reference returning
  nothing drops the result. A struct a `[[visible]]` function takes by value reaches it as its
  fields, so a reference passing the fields one by one is passing it. A pointer for a value or a
  value for a pointer, a pointer of another address space, and an aggregate of another type refuse
  the pipeline at a call that survives specialization, `Unsupported` with `Feature::Linking`
  (section 10, "Linked functions").
- **Stitched functions.** A function Metal's stitcher made (`newLibraryWithStitchedDescriptor:`)
  links like any other visible function, in `functions` or in `privateFunctions`: hand the
  stitched library's bytes to `Library::from_metallib`, and link its function. Each stitched
  function is a module of its own whose `!air.signature` describes the graph it was made from;
  the module's own code, the graph's nodes inlined, is what is linked. The translator makes no
  stitched library itself. A module whose linkage signature has no reading (a linked-constants
  signature on a module that still declares function constants) refuses the pipeline at a call
  that survives specialization, `Unsupported` with `Feature::Linking`.
- **Threadgroup memory.** Every access of a function's threadgroup memory stays inside the
  module's `Workgroup` memory. The threadgroup arena (declared threadgroup variables,
  `[[threadgroup(n)]]` arguments and an explicit imageblock) is laid out as Metal lays it out,
  offset for offset, each argument where the previous one ends, 16-aligned, and ends at Metal's
  size rounded up to 64 bytes, as Metal on Apple silicon keeps it without shader validation. A
  load, store, atomic, memory intrinsic, pointer cell or imageblock access of the arena whose offset
  the IR does not prove inside that end takes `umin(offset, sink)`, a sink of 32 bytes past the end
  (16 in an arena of `float`s): a store past the end meets the sink, and a load or an atomic past it
  reads the sink, which holds 0 or what the threadgroup's own accesses past the end left there, with
  no compare, select or branch (section 10, Threadgroup memory). The proof is the most the offset can be, read from the IR's
  own operations: constants, the thread's place in its threadgroup (below the threadgroup's
  size) and in its simdgroup, masks, shifts, sums, products, quotients and remainders by a constant,
  minima, choices, and a loop counter's own test. It takes nothing from a promise a run can break
  (`inbounds`, `nuw`, `!range`), so it holds in an undefined run too. An offset whose most ends
  inside an arena whose end is a plain constant (one without `[[threadgroup(n)]]` arguments or an
  imageblock) is the bare access; with arguments the end is a specialization constant, and a
  `bool` one, whether the most the offset is at the pipeline's lengths and threadgroup size ends
  inside, picks the bare access over the clamp when the pipeline is made. A load,
  store or atomic at a
  constant offset outside the arena is a zero load, no store, or an atomic that writes nothing and
  returns zero. A kernel-local threadgroup array that some access indexes at a run-time offset,
  and that the translator holds as a typed `Workgroup` object of its own (a nest of arrays over
  one scalar or vector of a power-of-two size), is flat: its variable is its leaves and one sink
  leaf after them, each access's index is its leaf (its byte offset over the leaf's size, so an
  index past an inner level reaches the next row's leaf, as in Metal's flat memory), which takes
  `umin(leaf, leaves)` where the same proof does not bound it, a load's as a store's, so an access past the object reaches the sink leaf
  (section 10, Threadgroup memory); the sink leaf counts in the function's workgroup memory, and an object whose sink does not fit, or of any other
  type, is held in the arena instead.
  The arena's array is its end and its sink, within the bytes the device's limit leaves it beside
  the function's other workgroup memory, so a length filling the limit runs (section 10, Threadgroup
  memory, says what an arena at the limit does past its end). A kernel whose every threadgroup
  access is a whole, aligned `float` (a scalar or a vector of two to four), with no atomic, memory
  intrinsic, imageblock or pointer kept in it, and whose SIMD groups are not emulated, holds its
  threadgroup memory as a `Workgroup` array of `float`: each access is one typed load or store a
  lane, with no branch and no bitcast, at the word `offset / 4` and the words after it, the offset
  clamped as any arena access is. The strategy census names its accesses
  `access.threadgroup.load.floats` and `access.threadgroup.store.floats`. Every other kernel holds
  `u32` words.
- **Threadgroup memory before the program writes it.** A function's threadgroup memory reads zero until the program writes it: the `Workgroup` variables
  that hold it, its threadgroup arena (declared threadgroup variables, `[[threadgroup(n)]]`
  arguments and an explicit imageblock) and its typed threadgroup objects, have a null
  initializer, in every threadgroup of every dispatch. That needs
  `shaderZeroInitializeWorkgroupMemory`, which Vulkan 1.3 requires; a function that uses
  threadgroup memory on a profile without it is `Unsupported` with
  `Feature::ZeroedThreadgroupMemory`. The translator's own `Workgroup` words have none: an
  emulated SIMD group's exchange scratch and vote word, an object function's mesh grid, a mesh
  function's primitive count and staged indices. Each is written
  before any read of it, and an object function's payload "is assumed uninitialized at the entry
  of the object function" (the Metal Shading Language Specification, the `payload` attribute). Metal's documents give
  threadgroup memory no first contents: `MTLComputeCommandEncoder.h`'s
  `setThreadgroupMemoryLength:atIndex:` reads "Set the threadgroup memory byte length at the
  binding point specified by the index. This applies to all compute kernels.", Apple's page for it
  "Configures the size of a block of threadgroup memory." and points to the specification's
  section 4.4, which says "Threadgroup variables in a kernel, mesh, or object function only exist
  for the lifetime of the threadgroup that executes the kernel." and nothing of what they hold
  first. An Apple M3 Max under macOS 27.0.1 reads zero there, a declared array and a
  `[[threadgroup(n)]]` argument alike, in the later threadgroups of a dispatch of 2048
  threadgroups of 16 KiB each, many more than its cores hold at once, and in a second dispatch
  (the conformance case `compute-threadgroup-memory-reads-zero`); recorded programs read entries of
  it they have not written.
- **Binary functions, required threadgroup sizes, buffer mutability.** Whether a binary function
  was compiled to a binary (`LinkedFunction::precompiled`), required threadgroup sizes and buffer
  mutability change no translation and are in no compile key. A compute or mesh descriptor's
  required size with an axis of 0, of more than Metal's 1024 threads or of more than the
  descriptor's maximum is refused (`ComputePipelineProblem`, `MeshPipelineProblem`); the runtime
  checks the binary functions and the mutability as Metal does.
- **Dynamic libraries.** `DynamicLibrary::new(library, &budget)` checks a dynamic metallib as
  Metal's `newDynamicLibrary:` does; pipelines link its exported functions.
- **OpenCL C kernels.** Metal compiles OpenCL C (`newLibraryWithSource` with the compile options'
  `sourceLanguage` 1, which the GL renderer's compute path uses), naming each kernel
  `__entry_<name>`, and its AIR has shapes MSL's does not:
  - A helper left out of line that passes its parameter on as an intrinsic's immediate operand:
    OpenCL C's `barrier(flags)` passes its flags to `air.wg.barrier`, and `mem_fence(flags)`
    computes `air.atomic.fence`'s flags from them with `llvm.bitreverse.i2`. Each inlined copy
    reads its own call site's constants, folded through the integer arithmetic between them. An
    immediate that is still not a constant after that is
    `InvalidInput(Intrinsic(ImmediateNotConstant))` at the call. `llvm.ctpop`, `llvm.bitreverse`,
    `llvm.bswap` and the scalar `llvm.umin`, `llvm.umax`, `llvm.smin` and `llvm.smax` are folded
    over constants, on a width no SPIR-V type has (`i2`) too; an integer `llvm.*` operation on such
    a width that is not folded is refused (`Lowering(Arith)`).
  - An argument passed by value (a kernel's scalar, vector or struct parameter, `air.constant`):
    the entry reads it from a constant-space pointer at its location, so it is a read-only
    constant buffer holding its own bytes, bound with `set_bytes` or a buffer at an offset. The
    reflection lists it as such a buffer of its own data type, size and alignment, a struct as
    `Struct` with its members, as the M3 Max answers: `float k` is `Float`, 4 bytes aligned to 4,
    and `struct { float a; int b; }` is `Struct`, 8 bytes aligned to 4.
  - A required work-group size (`reqd_work_group_size(x, y, z)`, `air.work_group_size`) caps
    the pipeline's `max_total_threads_per_threadgroup` at `x * y * z` threads, as the M3 Max
    answers (64 for `(64, 1, 1)`). A dispatch in smaller threadgroups runs, as it does there.
    OpenCL C's hints (`work_group_size_hint(x, y, z)`, `air.work_group_size_hint`, and
    `vec_type_hint(type)`, `air.vec_type_hint`) are read and change nothing, as there.
  - Argument passing. `BufferBinding::is_by_value()` identifies a scalar, vector or structure
    passed by value. `BufferBinding::is_constant()` reports the AIR address space. A value and a
    `__constant` pointer both use constant storage, but only the value returns true for
    `is_by_value()`. A read-only `__global` pointer returns false for both.
    For a decoded AIR module, `metal2vulkan_air::abi::by_value_arguments` returns the LLVM
    parameter indices before OpenCL assigns pipeline slots.
  - OpenCL mode. Metal makes a pipeline of such a kernel only with
    `ComputePipelineDescriptor::open_cl_mode_enabled` (`openCLModeEnabled`, Apple SPI), and the
    crate compiles the kernel as Metal links it then (`LoweringInputs::open_cl_mode`, part of the
    key). Three hidden buffers come before the kernel's own: `__global_offset_and_num_dims` at
    index 0, four `uint`s the dispatcher fills with the dispatch's global offset in each of its
    dimensions and its dimension count, `__printf_buffer` at 1 and
    `__image_order_data_type_table` at 2. Each argument the kernel binds at a buffer index sits 3
    past its own; threadgroup memory (`__local`), textures and samplers keep theirs. That holds
    past Metal's 31 buffer indices: the kernel takes up to 1,024 such arguments (pointers and
    arguments passed by value; as many `uint`s as Apple's OpenCL passes, whose
    `CL_DEVICE_MAX_PARAMETER_SIZE` is 4,096 bytes), so indices up to 1,026, and one of more is
    `AbiError::SlotPastTable`, as any index past 30 is of a function outside the mode. A slot past
    30 is always reached at its address (`PushField::SlotGuestBase`), never through a binding of
    set 0, and its accesses are held to the alignment they need. The
    reflection lists the kernel's arguments at those indices, then the three buffers (read-only
    `uint` 4 bytes, read-write `char` 1 byte, read-only `uint` 4 bytes), each used, as the M3 Max
    answers. OpenCL C's work-item functions read the dispatch: `get_global_id(d)` is the thread's
    position in the grid plus the offset in `d`, `get_global_offset(d)` and `get_work_dim()` read
    buffer 0, `get_local_id`, `get_group_id`, `get_local_size`, `get_global_size` and
    `get_num_groups` are the built-ins of those names, and a dimension the kernel reads from its
    data selects among the three. A dimension past 2 answers OpenCL's 0 for an id or an offset
    and 1 for a size or a count. OpenCL C's `barrier(flags)` passes OpenCL's
    `cl_mem_fence_flags` to `air.wg.barrier` unconverted, and Apple's `cl_kernel.h` defines them
    as `CLK_LOCAL_MEM_FENCE = 1U << 0` and `CLK_GLOBAL_MEM_FENCE = 1U << 1`, the bits Metal's
    `mem_flags` read as `mem_device` (1) and `mem_threadgroup` (2). In the mode each
    `air.wg.barrier`'s flags are read as OpenCL's, its call site's where the barrier is out of
    line: `CLK_LOCAL_MEM_FENCE` orders threadgroup memory and `CLK_GLOBAL_MEM_FENCE` device memory.
    A barrier whose flags set any other bit is refused (`Unsupported` with `UnknownIntrinsic`,
    naming `air.wg.barrier`), as one whose flags fall outside Metal's `mem_flags` is. The header
    declares no other barrier on these flags, so `air.simdgroup.barrier` and `air.atomic.fence`
    (which `mem_fence` reaches with flags Apple's compiler converts itself) keep Metal's. A
    compiled kernel serves only a pipeline of the mode it was compiled in
    (`RuntimeFact::OpenClMode`, `InvalidDescriptor(OpenClMode)` otherwise). Without the mode
    Metal refuses the pipeline ("Internal compiler error"); the crate compiles the AIR as
    Metal AIR, its buffers at their own indices, and refuses a read of `get_global_offset` or
    `get_work_dim` (`Unsupported` with `Lowering(Dispatch)`).
  - Images in OpenCL mode. `get_image_channel_order(image)` and
    `get_image_channel_data_type(image)` (`air.get_channel_order_texture_<kind>` and
    `air.get_channel_data_type_texture_<kind>`, `Query::ChannelOrder` and
    `Query::ChannelDataType`) read the third hidden buffer as it holds them: word `2t + 1` for the
    order and word `2t` for the data type of the image at texture index `t`, as an M3 Max (macOS
    27.0.1) and a Radeon Pro 5300M (macOS 26.7.1) answer. Metal refuses the queries of a buffer or
    a depth image, and the crate decodes none (`UnknownIntrinsic`); without the mode it refuses
    each query (`Unsupported` with `Lowering(Texture)`). Apple's OpenCL binds a 2D texture of
    height 1 for an `image1d_t`, which the AIR declares `texture1d`, and a 2D array texture of
    height 1 for an `image1d_array_t` (`texture1d_array`). In the mode the kernel's slot is that
    texture's type (`TextureType::Type2D`, `Type2DArray`), and each read, sample and write of the
    image, `get_image_width` and `get_image_array_size` is the 2D texture's at row 0 (a sampled
    coordinate at the row's centre), as both Macs answer. A real 1D texture bound for an
    `image1d_t`, or a 1D array texture for an `image1d_array_t`, which Apple's OpenCL never binds,
    is read differently by each Mac (a Radeon Pro 5300M, macOS 26.7.1, answers the 1D texture's
    values, an Intel UHD Graphics 630 layer 0 of the array, an M3 Max texel 0 at every
    coordinate): the kernel reads each 1D image as the 2D texture, and a consumer refuses a 1D
    texture bound for it (the runtime's `Gap::OpenClLineTexture`), since no reading of one is
    documented Metal. Apple's OpenCL binds an image of most
    channel orders as a swizzled view (on an M3 Max, macOS 27.0.1, with `CL_UNORM_INT8`: `CL_R`,
    `CL_RG`, `CL_A`, `CL_RA` and `CL_INTENSITY` as `R8Unorm` or `RG8Unorm` views, `CL_BGRA`,
    `CL_ARGB` and `CL_RGB` as `RGBA8Unorm` views). A read (with a sampler or without) answers the
    swizzled texel and a query answers the view's size and the hidden buffer's words, which no
    swizzle reaches, as plain Metal answers for the same view; the order is never applied twice. A
    write stores the value as written, where the M3 Max stores it with the swizzle undone (each
    channel from the first lane whose source it is; section 10, Kernels).
    A storage slot the kernel only queries binds the texture's view with no swizzle. The reflection
    states each image argument as the texture bound for it, an `image1d_t` `TextureType::Type2D`
    and an `image1d_array_t` `Type2DArray`, of data type `DataType::None` (the AIR names its component
    `unknown`) whatever the kernel reads it as, as an M3 Max (macOS 27.0.1) answers for 1D, 1D
    array, 2D and 3D images read as float, int, uint and half, written, only queried and unused.
  - OpenCL C's `native_<function>` and `half_<function>` of `float` types
    (`air.native_<stem>.<type>` and `air.half_<stem>.<type>`, for `cos`, `exp`, `exp10`, `exp2`,
    `log`, `log10`, `log2`, `powr`, `rsqrt`, `sin`, `sqrt` and `tan`, scalar and of every vector
    width) are the function's fast form, as `fast::<function>` is (`Precision::Fast`). OpenCL C
    leaves their precision to the implementation, and Metal's devices differ:
    `native_powr(100, 0.5)` is `0x1.400002p+3` on the M3 Max and `0x1.4p+3` on the Radeon Pro
    5300M.
  - OpenCL C's `mad(a, b, c)` of `float`, `float4` and `half` (`air.mad.f32`, `air.mad.v4f32` and
    `air.mad.f16`) is the product `a * b` and then the sum with `c`, each rounded on its own
    (`MathFn::Mad`). The module uses `fmul` and `fadd` without fast-math flags, each with
    `NoContraction`. The `float3`, `half3` and `half4` overloads observed in iOS OpenGL ES shaders
    (`air.mad.v3f32`, `air.mad.v3f16` and `air.mad.v4f16`) use the same expansion. Other
    overloads stay undecoded.
    OpenCL C leaves how `mad` rounds to the implementation; the M3 Max's GPU, run through the
    OpenCL framework (macOS 27.0.1), answers `mad(1 + 2^-12, 1 + 2^-12, -(1 + 2^-11))` as 0 on
    `float` and each lane of `float4` (`fma` answers `2^-24`), and of `half` at `1 + 2^-6` and
    `-(1 + 2^-5)` 0 (`fma` `2^-12`). On an M4 Pro (macOS 27.2.1), Metal running those inputs
    through `air.mad` and `air.fma` gives the same respective answers in every lane of `float3`,
    `half3` and `half4`.
  - OpenCL C's vector data functions (`vload<n>`, `vstore<n>`, `vload_half[<n>]`,
    `vloada_half<n>`, `vstore_half[<n>][_<rounding>]` and `vstorea_half<n>[_<rounding>]`, which
    the compiler spells `air.vload[a][_half].<space>.<type>` and
    `air.vstore[a][_half].<space>[.<rounding>].<type>`, `VectorData`) read and write `n` elements
    at `p + offset * n` (`offset * 4` for `vloada_half3` and `vstorea_half3`), each at its own
    element's alignment, in every address space and of every element type the compiler spells.
    `vload3` of a `uint` pointer one element past a buffer's start reads the three words that
    follow, as the M3 Max, a Radeon Pro 5300M and a UHD Graphics 630 (macOS 26.7.1) do.
    `vstorea_half3` writes three halves of each four, as the M3 Max and the UHD Graphics 630 do
    (the Radeon Pro 5300M's writes the fourth too). The `half` forms widen each `half` read to
    `float` and narrow each lane stored to `half`; a store's rounding is an accepted difference
    (section 10, Conversions).
  - OpenCL C's `shuffle` and `shuffle2` of a mask only the run knows (`air.shuffle.<T>.<T>.<mask>`
    and `air.shuffle2.<T>.<T>.<T>.<mask>`, `Shuffle`; the compiler makes one of a constant mask an
    IR shuffle) read, for each lane, the element the mask lane's low bits number. The higher bits
    are read by no lane, as OpenCL C defines.
  - OpenCL C's maths functions that Metal's shading language has not (`OpenClMath`: `acospi`,
    `asinpi`, `atan2pi`, `atanpi`, `cbrt`, `erf`, `erfc`, `expm1`, `hypot`, `lgamma`, `lgamma_r`,
    `log1p`, `logb`, `pown`, `remainder`, `remquo`, `rootn` and `tgamma`, of `float` and its
    vectors) are computed in the module, from the device's `+`, `-`, `*`, `/` and square root, by one
    form on every device. `logb`, `remainder`, `remquo` and the sign `lgamma_r` stores are exact;
    `remquo` stores the quotient's low seven bits with its sign. Each other answer is within the
    bound OpenCL C 1.2 states for a device (table 7.2: 2 units in the last place for `cbrt` and
    `log1p`, 3 for `expm1`, 4 for `hypot`, 5 for `acospi`, `asinpi` and `atanpi`, 6 for `atan2pi`,
    16 for the others; it states none for `lgamma`, which is within 16 above 0), and a module with
    one carries `PrecisionNote::DeviceArithmetic`.
    Four edges are OpenCL C's answer where an M3 Max (macOS 27.0.1) gives another: `lgamma(-inf)`
    is `inf` (Metal `-inf`), `tgamma(-0)` is `-inf` (Metal `inf`), and `atanpi(-0)` and
    `remquo(-0, y)` keep the zero's sign (Metal answers 0).
  - OpenCL C's work-group copies (`async_work_group_copy`, `async_work_group_strided_copy` and
    `wait_group_events`: `air.async_wg_copy.<to>.<from>`, `air.async_wg_strided_copy.<to>.<from>`,
    `air.get_null_wg_event` and `air.wait_wg_events`, `GroupCopy`) are plain accesses: each thread
    of the threadgroup copies its share of the elements, a wait is a threadgroup barrier over both
    memories, and every event is null. `prefetch` (`llvm.prefetch`) changes no answer and is
    dropped.
- **Packed numbers.** Metal 4.1's `pack`, `unpack` and `packed_numeric_type::extract`
  (`<metal_packed_numeric>`) compile, of every format, length, element type, rounding and saturation
  the header has: `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`, `metal_fp4_e2m1_format`,
  `int4b_format`, `uint4b_format`, `char` and `uchar`. Each is integer arithmetic on its lanes, alike on
  every device. An `extract` whose first number is no constant, or no multiple of the numbers it takes,
  is refused, as Metal refuses its pipeline.
- **Block reads.** Metal 4.1's `block_read` and `sparse_block_read` compile, of a `texture2d`,
  `texture2d_array` or `depth2d` with or without a sampler, and of any other texture type without
  one. Of those others through a sampler they are refused
  (`Unsupported` with `Lowering(Texture)`). An M3 Max (macOS 27.0.1) answers them so:
  - `texture1d` and `texture1d_array`: each texel is the read of its coordinate, zero outside the
    texture, or clamped into it through a `clamp_to_edge` sampler.
  - `texture_buffer`: the same without a sampler, but through a `clamp_to_edge` one an index past
    the end reads the first texel.
  - `depth2d_array`: as a `texture2d_array`'s, a sampler without a mip filter reading level 0
    whatever the level.
  - `texturecube`, `texturecube_array`, `depthcube` and `depthcube_array`: a texel past the edge of
    the face is zero, never another face's, through a `clamp_to_edge` sampler too; a level outside
    the texture reads zero, where a 2D texture's is clamped; and such a sampler without a mip filter
    reads level 0 at a coordinate that lies in the level asked for, zero at any other.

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
  a float and a `FloatRGB9E5` one on every device. A state made for indirect
  command buffers pulls every attribute, and is refused for none of the device's vertex formats, divisors or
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
  the identity domains the read is the pushed texture of section 1 instead, at the fragment's own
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
  texel no draw covers stays: the runtime README's known gaps of textures); a mask of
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
  of a primitive are section 10's. An index the function declares and never writes (`undef` in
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
and their kin; the runtime's README, known gaps of render pipeline states, says how they compare).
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
- Under the identity domains (section 1) a buffer slot's `PushField::SlotGuestBase` is its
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
- A kernel's bound buffer slot (section 1, `DeviceProfile::binds_kernel_buffers`) is one
  storage buffer of set 0, its binding the slot's place among the kernel's bound slots in slot
  order, and pushes `PushField::SlotBindOffset`, a `u32`: the bytes from the descriptor's first
  byte to the slot's bind address (the buffer's first byte's distance past the descriptor's start,
  below the base alignment, plus the bind offset), or 0 for a `setBytes` copy, whose descriptor
  starts at its first byte, and for nothing bound, a null descriptor. An access through the slot
  reads its view at that word plus its 32-bit byte offset, read as signed. Its descriptor's bytes
  are congruent to their Metal addresses modulo 16, as the view's `uvec4` and `uvec2` units take
  them. A consumer writes a storage view's descriptor only where a slot's buffer changes: a changed
  bind offset alone is a new push word. A uniform view (section 1, "A kernel's constant views")
  pushes no word: its descriptor starts at the slot's address, so a changed bind offset is a new
  descriptor, and its range is the bytes from there to the buffer's end rounded up to a multiple of
  4, since the view is read in words.
- Under the identity domains, a buffer slot that an access may reach at a byte offset that is not a
  translation-time constant (an index the memory plan does not prove one value, a looping `memcpy`
  or `memset`, a pulled fetch), or that a load reaches where the program did not run it (section
  1, "The forms"), also reads `PushField::SlotBounds`: a `uvec2`, the bound buffer's bytes before
  the bind offset (the bind offset), then the buffer's length; 0 and the length of its `setBytes`
  copy (the runtime pushes a kernel's copy's bound, section 10); 0 and 0 where nothing is bound,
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
  or, without it, the formats' own read bits, section 10). A texture atomic on a texture reached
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
runtime on every device; its README states what it binds, pushes and refuses.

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
the render commands section 1 names, into the records `pipeline::IndirectDrawLayout` states, a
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
compiles, as plain Metal's does (section 10, "Function constants").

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
re-enters from inside a selection). Section 9 lists every note.

**The runtime's errors** are its own type, `metal2vulkan_runtime::Error`;

[REFUSALS.md](REFUSALS.md) lists its refusals with their basis, and its
[README](../crates/metal2vulkan-runtime/README.md) states each known gap.

## 9. Degrade notices

Where an answer may differ from Metal's, the operation carries a precision note
(`metal2vulkan::pipeline::PrecisionNote`), fixed per operation and never decided at run time: by
the translated module, the pixel format, the descriptor or the state, on every device.
`metal2vulkan-runtime` gives them through these items:

- `ComputePipelineState::precision_notes` and `RenderPipelineState::precision_notes`: the
  translator's notes of the state's modules, with `SwizzledOpaqueBlackBorder` where a function
  samples through a constexpr sampler whose address mode reads an opaque-black border;
- `Texture::precision_note`: `CompressedTexelDecode` where the texture's own pixel format is
  block-compressed, `BicubicFilterArithmetic` for `GBGR422`, `BGRG422`, `R10Unorm_X6` and
  `RG10Unorm_X12`, and `PlaneSampleConversion` for a two-plane YCbCr format held as its planes;
- `Texture::FLOAT_DEPTH_UPLOAD_NOTE` (`RestrictedDepthUpload`, of an upload into a 32-bit float
  depth by `replace_region` or a blit's `copy_from_buffer`);
- `SamplerState::precision_note`: `SwizzledOpaqueBlackBorder` where an address mode reads an
  opaque-black border;
- `DepthStencilState::precision_note`: `DepthDenormals` where the state tests or writes depth;
- `RenderPassDescriptor::precision_notes` (a `PassNotes` value, which allocates nothing):
  `DeviceColorConversion` where a color attachment of a unorm, snorm, sRGB, half-float or
  small-float format, or a depth attachment of a unorm depth, loads by `Clear`, or one of `RGB8_444_2P` or `RGB8_420_2P` stores by an action other than `DontCare`, and
  `DeviceRoundedResolve` where a color attachment resolves;
- `BlitCommandEncoder::GENERATE_MIPMAPS_NOTE` (`DeviceFilteredMipmaps`, of `generate_mipmaps`, and
  of a tiled texture's levels past the first of a filterable format, `Buffer::new_tiled_texture`),
  `Buffer::TILED_LEVELS_NOTE` (`GpuDefinedTiledLevels`, of a tiled texture's levels past the first
  of an integer format or `RGB9E5Float`),
  `RenderCommandEncoder::DEPTH_BIAS_NOTE` (`DeviceDepthBias`, of a draw of triangles under a depth
  bias), `RenderCommandEncoder::DEPTH_RANGE_NOTE` (`DeviceArithmetic`, of every draw through a depth
  range twin: a draw under a viewport depth range past `[0, 1]` that its depth attachment or
  fragment function reads), `RenderCommandEncoder::VIEWPORT_NOTE` (`DeviceArithmetic`, of every draw
  through a viewport twin: a draw through a viewport of a negative width or past the bounds of 16384
  a side), `RenderCommandEncoder::LINE_NOTE` (`DeviceLineRasterization`, of a draw of lines or a line
  strip, of a draw of triangles under the `Lines` fill mode, and of a draw of a mesh function that
  emits lines, at every line width) and `RenderCommandEncoder::VISIBILITY_NOTE`
  (`DeviceOcclusionCount`, of a `Boolean` or `Counting` visibility result).

A note is never fatal: the work runs on every device. The runtime prints and sends no note; a
consumer reads them through these items. The translator's own API gives a stage's notes
(section 8).

Each entry below is named by a code (`PrecisionNote::code`), `metal2vulkan-degrade-` and the note's
name in kebab case (`PrecisionNote::NativeFma` is `metal2vulkan-degrade-native-fma`), with its
category, and says what makes an operation carry the note and what may differ. Each
`PrecisionNote`'s rustdoc states its bound.

- `metal2vulkan-degrade-device-rounded-resolve` (precision). `DeviceRoundedResolve`: A multisample
  color resolve averages through Vulkan's `AVERAGE` mode, which leaves the rounding of the average
  (and the sRGB encoding) to the device: any
  color attachment but an extended-range one held raw and one resolving into its format's sRGB
  twin (each resolved after the pass); an attachment of either `BGR10_XR` format or `BGRA10_XR`, held as the UNORM
  codes of its bits, averages its codes as the values average, a `BGRA10_XR` field keeping the
  average's fraction of a code in its six low bits, which Metal writes as zero (lavapipe: 146 of
  the 4,096 fields of `xr-gradient-bgra10xr-unblended-x4`, within 48 of a code's 64 steps); one of
  either's sRGB twin is resolved by the runtime's own draw, which averages the decoded values in
  `float` and encodes the average (lavapipe: 36 of the 4,096 fields of
  `xr-gradient-bgra10xr-srgb-unblended-x4`, one code from Metal's). Also, on every device, a resolve into an 8-bit UNORM attachment's
  sRGB twin where the device has
  the sRGB format: the crate-owned resolve decodes the samples and encodes their average by the
  device's own sRGB conversions, where Metal's resolve takes its own 12-bit tables (with correctly
  rounded conversions, 1,758 of the 65,536 pairs of codes at 2 samples land one code from
  Metal's; MoltenVK 1.4.2 on the M3 Max: 696 of 262,144 channels at 2 samples, one code below;
  lavapipe, Mesa 26.0.8: 57,865 of 524,288 at 4, within one code). Measured against Metal's rules
  at 2 and 4 samples on RADV (Mesa 26.0.8, the Radeon 780M and the RX
  7900 XTX), ANV (Mesa 26.2.4, the Iris Xe), NVIDIA (615.71, the RTX 5080 Laptop GPU) and lavapipe
  (Mesa 26.2.4, at 4 samples): every unorm, snorm and packed 16-bit unorm
  channel within one code of Metal's, an sRGB channel within two (NVIDIA's at 4 samples; one
  elsewhere). Each rounds an 8-bit unorm tie down (RADV and ANV: 32512 of `R8Unorm`'s 65536 pairs
  of samples one code below at 2 samples); an sRGB or packed channel lands above Metal's code in
  some texels and below in others. A float channel's average differs in its last bits, counted and
  not bounded (RADV: 8565 of `R32Float`'s 65536 channels at 2 samples). Cost: a resolved channel can
  differ from Metal's by one code (an sRGB channel by two) where the average lies near a rounding
  boundary, a float channel in its last bits, and wholly where a sample is a
  NaN or an infinity: Metal's resolve counts a half or small-float NaN as 0 and a half infinity as
  65536 of its sign, and makes any 32-bit float NaN 0x7fc00000, where the device's average may
  keep them. Metal's rounding of an average that lies exactly halfway between two codes is the
  GPU's own: an Apple M3 Max (macOS 27.0.1) rounds it up, as the conformance recordings
  `sample-positions-default-2x` and `-4x` hold (red 1/255 over half the samples resolves to 1), and
  an AMD Radeon Pro 5300M (macOS 26.7.1) rounds it to the even code (red 0 there, an alpha of 127.5
  to 128). Neither is an answer a guest can count on from Metal, so the device's own rounding stands
  and neither Mac's is emulated. On `metal2vulkan-runtime` it is the static note
  `PrecisionNote::DeviceRoundedResolve` of a render pass that resolves a color attachment
  (`RenderPassDescriptor::precision_notes`), by Vulkan's `AVERAGE` in the pass's own rendering, on
  every device: an extended-range, bfloat or YCbCr attachment's resolve is `Gap::RenderPass` of
  `RenderPassKind::Resolve`, and an integer one is `Refusal::ResolveFormat`.
- `metal2vulkan-degrade-device-filtered-mipmaps` (precision). `DeviceFilteredMipmaps`:
  `generate_mipmaps` of a filtered format (an integer format's texels are picked as plain Metal
  picks them), and a tiled texture's levels past the first of a filterable format, which each take
  of its buffer makes again (`Buffer::new_tiled_texture`; Metal's are a 2x2 mean of the level above,
  within 1, on the conformance crate's probe `linear_texture_pitches.m`), the static note
  `BlitCommandEncoder::GENERATE_MIPMAPS_NOTE` on every device: each level is the device's linear
  filter of the one above at the scaled texel centres, its blit chain (`vkCmdBlitImage` with
  `VK_FILTER_LINEAR`), or, of a view in another format than its image's or a format the device
  renders, as itself or through its word, but its blits do not filter, or of `BGR10_XR_sRGB` or
  `BGRA10_XR_sRGB`, a draw that weighs the same four texels in the fragment stage; one neither makes
  is `Gap::MipmapFilter`, which names the texture's usage, type, size and levels. The device's
  filter is not Apple's datapath, whose answers also differ between Apple's GPUs (an M3 Max's and an M4's by up to a unit in the
  last place). Against the M3 Max, 2 bytes of the four levels of an 8x8 `RGBA8Unorm` differ, each by
  1, on every device compared (the conformance case `blit-generated-mipmaps`: the Radeon 780M, the
  RX 7900 XTX, the RX 550, the Iris Xe and llvmpipe). The levels of a 64x64 `BGR10_XR` and of a
  64x64 `BGRA10_XR` differ on every device compared (`blit-generated-mipmaps-bgr10xr` and
  `-bgra10xr`). No other format or size is compared, and no bound is stated. Cost: a channel can
  differ from Metal's where the filtered value lies near a rounding boundary, by more at each
  further level, as each is made from the one above, and wholly where a box averages infinities,
  NaNs or a float format's extremes, or `BGRA10_XR` alphas beyond 0 or 1 beside others: Metal clamps
  each to 0 and 1 before it averages them, and the blit averages the codes. A `BGR10_XR` or
  `BGRA10_XR` texture is held as the UNORM codes of its bits, whose average is the values' (the map
  is affine), and a `BGRA10_XR` field keeps the average's fraction of a code in its six low bits.
  Where a level halves an even size, each sample falls between two texels on the axis, so the filter
  is a box of them at the device's filter precision; an sRGB format is filtered in linear space.
- `metal2vulkan-degrade-gpu-defined-tiled-levels` (precision). `GpuDefinedTiledLevels`: A tiled
  texture's levels past the first (`Buffer::new_tiled_texture`) of an integer format or of
  `RGB9E5Float`, which each take of its buffer makes again, the static note
  `Buffer::TILED_LEVELS_NOTE` on every device. Metal's GPUs make them each their own way (the
  conformance crate's probe `linear_texture_pitches.m`, group `tiledint`, macOS 26.7.1): of
  `RGBA8Uint` and `R32Uint`, an AMD Radeon Pro 5300M makes each texel the bottom-right one of the
  2x2 of the level above under it and an Intel UHD Graphics 630 their mean, rounded half up; of
  `RGB9E5Float`, the 5300M leaves every level past the first zero, and the UHD 630 makes texels that
  are neither zero nor within a unit of the last mantissa place of the 2x2's mean. So no answer is
  Metal's for every guest. Here an integer format's levels are the device's blit chain with the
  nearest filter (`vkCmdBlitImage` with `VK_FILTER_NEAREST`), each from a source region that
  starts a texel in and ends at twice the level's size (`1..2d` of a level `d` long, along each
  dimension the level above holds more than one texel of), so each sample lies strictly inside the
  bottom-right texel of its 2x2, at least `1/(2d)` of a texel from its edges, and each texel is
  that one, the 5300M's answer (over the whole level above, the sample falls on the corner the
  four share, and the device's rounding picks: lavapipe takes the left or the right column by
  column at a width that is no power of two). Vulkan still allows a blit's coordinates rounding
  errors (its note on `vkCmdBlitImage`), which a device could show at the far edge of a large
  level. A device whose blits do not take the format is `Gap::MipmapFilter`. `RGB9E5Float`'s are
  cleared to zero, on every device, its blits needed for none. Cost: a guest that reads such a
  level reads the 5300M's answer on every device, never the UHD 630's; an odd level's last column
  or row, which no 2x2 holds, has no measured Mac answer.
- `metal2vulkan-degrade-capped-lod-bias` (precision). `CappedLodBias`: A sampler state whose
  `lodBias` the consumer has the device add to every sample's level (`SamplerUse::lod_bias`, for
  a GPU that adds it, as a Mac with an Intel or AMD GPU does; the runtime sets it nowhere and
  samples as an Apple GPU does, with no bias), where the device's samplers cannot add it as it is
  (`metal::sampler::DeviceLodBias`): past the device's `maxSamplerLodBias` (an infinity included),
  a NaN, or a bias other than 0 where the device's portability subset withholds
  `samplerMipLodBias` (MoltenVK). Cost: its samples add the device's
  limit of the bias's sign where the bias is past it, and no bias where the device withholds it or
  the bias is NaN: a sample whose level with what the device adds has not reached the last level
  the sampler reads (a positive bias) or level 0 (a negative one) reads another level than Metal's,
  which adds the whole bias and then clamps the level into the texture's levels; what Metal samples
  for a NaN bias is not measured. The translator states the same difference as the sampler state's
  static note, `PrecisionNote::CappedLodBias` (`DeviceLodBias::note`). A pipeline stage records the
  note for a fragment's sample with a `bias` the run states, through a sampler without a bias of its
  own: the device stops that bias at `maxSamplerLodBias` too (at least 2 by Vulkan, 16 on a Radeon
  780M), and Metal does not (that card minifies where an Apple M3 Max magnifies, with a bias
  of -17.5, -100 or -1000 at a level of 17). A bias the shader states as a constant past the limit
  scales the derivatives instead (`PrecisionNote::GradFromBias`).
- `metal2vulkan-degrade-device-reconvergence` (precision). `DeviceReconvergence`: A stage holds a
  tangled instruction (a simdgroup or quad operation, or a barrier whose lanes depend on
  reconvergence) on a device without maximal reconvergence (`shaderMaximalReconvergence`): after
  divergent control flow the device decides which lanes run it together, where Metal's lanes
  reconverge maximally, so such an operation may see other lanes active than Metal's. Under
  subgroup-uniform control flow (`shaderSubgroupUniformControlFlow`) the lanes reconverge where
  control flow is uniform. Three kinds count only inside a loop that a back edge re-enters from
  inside a selection (a `continue` there, or two latches), where only maximal reconvergence
  rejoins the lanes for the next iteration; SPIR-V reconverges them wherever they rejoin at a
  merge:
  - a fragment function's derivatives, implicit-LOD samples and LOD queries, which Metal leaves
    undefined within nonuniform control flow;
  - a threadgroup barrier, which Metal requires every thread of the threadgroup to reach;
  - a kernel's group operation in a block the translator proves uniform for the threadgroup:
    every enclosing condition and every enclosing loop's exit is the same for every thread
    (literals, constants, `constant` buffer fields and per-threadgroup values, and what is
    computed from them), and no thread skips the block by a `break`, `continue` or `return`.
    A loop whose exit differs between threads is not proven uniform, even where a barrier on
    every path makes every thread run it as often. A kernel compiled for partial threadgroups
    has no such block: its invocations past the
    grid return before the body, and SPIR-V states
    reconvergence over all invocations, those that returned included (SPIR-V 1.6 section 2.2.5,
    "Dynamic Instance": "Invocations may only resume executing the same dynamic instances when
    all invocations reach the same static instruction"). Only `MaximallyReconvergesKHR` lets an
    invocation that returned escape reconvergence (`SPV_KHR_maximal_reconvergence`,
    "Reconvergence"), so such a module takes the device's mode, and on a device without maximal
    reconvergence records this note where its plain module records none.

  An entry whose every group operation stands in a block the pass proves uniform for the
  threadgroup, with no re-entered loop around it, states no mode and records
  no note; so does an entry whose other tangled instructions are of the first
  two kinds, none in such a loop. Static per stage: recorded for any such instruction in the entry.
- `metal2vulkan-degrade-snorm-minimum-kept` (precision). `SnormMinimumKept`: A draw in a render pass
  that loads a single-sampled color attachment of a signed normalized format (`R8Snorm`, `RG8Snorm`,
  `RGBA8Snorm`, `R16Snorm`, `RG16Snorm`, `RGBA16Snorm`) and does not discard it at the store. Cost:
  the texels the pass's draws do not write keep their bytes; Metal's pass rewrites a channel's
  minimum code (-128, or -32768 for 16 bits) as the code above it (-127, -32767) in each tile a draw
  reaches: a texel whose bytes no Metal write left (uploaded or copied bytes) keeps a code Metal's
  pass would change. It is the static note `PrecisionNote::SnormMinimumKept` of every
  single-sampled render pipeline that draws into such an attachment, whatever its passes load, on
  its fragment stage (its vertex stage where it has none), on every device. Metal was read on an
  Apple M3 Max under macOS 27.0.1: every such code of each 32 by 32 tile a draw reaches, none in
  other tiles, none in a pass that draws nothing.
- `metal2vulkan-degrade-shared-exponent-kept` (precision). `SharedExponentKept`: A draw in a render
  pass that loads a single-sampled `RGB9E5Float` color attachment and does not discard it at the
  store. Cost: the texels the pass's draws do not write keep their words; Metal's pass normalizes a
  word whose largest mantissa is below 256 (its exponent above 0) in each tile a draw reaches: a
  texel whose bytes no Metal write left (uploaded or copied words) keeps a word Metal would change,
  of the same value. It is the static note `PrecisionNote::SharedExponentKept` of every
  single-sampled render pipeline that draws into such an attachment, whatever its passes load, on
  its fragment stage (its vertex stage where it has none), on every device.
- `metal2vulkan-degrade-compressed-texel-decode` (precision). `CompressedTexelDecode`: The static
  note of every texture or view whose own pixel format is block-compressed (BC1 to BC7, ASTC LDR and
  sRGB, and the ASTC HDR, ETC2 and EAC formats where the device makes them;
  `Texture::precision_note`), on every device. The texture's image is its own image of that format,
  which the device samples through its own decode, but for an ASTC LDR or sRGB texture on a device
  without the format: there its blocks lie in a buffer, and shaders read an `R8G8B8A8` image beside
  them, which the runtime unpacks from the blocks each write leaves
  (`OwnKernel::AstcUnpack`). The bounds are the
  largest differences from Metal's texels measured on random blocks of every format; a driver not
  named is unmeasured. Validation derives no tolerance from them; the conformance suite's BC1 to
  BC5 decode cases hold each texel to its family's largest bound on any driver (an sRGB form's to
  the sRGB decode's largest step over 4/255), and its ASTC cases each linear (`_LDR`) texel to
  1/510, plus both values' rounding to `float`, each sRGB colour to Metal's own code, and an sRGB
  form's alpha to 255/65535, justified by the note alone: Metal keeps the top eight of the sixteen
  bits a channel decodes to, and a device may keep them all (an Iris Xe does).
  Cost: a read, sample or gather of its texels answers the device's decode of its blocks (an sRGB
  form's code through the device's sRGB decode), where Metal interpolates with 6-bit weights: a BC1
  to BC3 channel up to 4/255 off Metal's on NVIDIA (615.71.09, the RTX 3090 and RTX 5080 Laptop
  GPU; BC3's alpha 6/255), 3/255 on lavapipe, 1/255 on ANV; a BC4 or BC5 channel up to 7.4/255
  (signed 0.065) on NVIDIA, 1.3/255 (signed 0.013) on ANV, 2.4/255 (signed 0.022) on lavapipe, and on RADV
  (Mesa 26.2.4, the Radeon 780M) a signed texel with an endpoint of -128 up to 1.7/255; a BC7
  channel a `float` ulp on lavapipe; its blocks' bytes, copies and sizes are Metal's. An ASTC LDR
  channel is up to 1/2048 off Metal's on ANV (Mesa 26.2.6, the Iris Xe of Raptor Lake-P), over the
  fourteen footprints. An unpacked ASTC LDR channel is Metal's rounded to 8 bits, up to 1/510 off, a
  filtered one likewise beside the device's own filter; an unpacked sRGB texel holds Metal's code,
  which the device decodes. A view in the sibling format (`_LDR` of `_sRGB`, or the reverse) reads
  the codes the texture's own format gave, up to 1/255 off, as the two profiles widen a block's
  endpoints differently. Measured
  on more drivers: NVIDIA's 620.70.06 (the RTX 2080) a BC1 to BC3 channel 3/255 (BC3's alpha
  6/255) and a BC4 or BC5 channel 7.33/255 (signed 0.064); ANV (the Iris Xe of Raptor Lake-P) and
  Intel's Windows driver (the UHD 630) BC3's alpha 2/255 and a BC4 or BC5 channel 1.4/255 (signed
  0.0134), a BC4 or BC5 texel within 0.0001 of the specification's exact decode there, so what
  moves is Metal's 6-bit weights.
- `metal2vulkan-degrade-depth-denormals` (precision). `DepthDenormals`: A write that may store a
  denormal in the 32-bit float depth of a depth image (a pass's clear to one, a blit's copy into a
  `Depth32Float` or `Depth32Float_Stencil8` texture's depth, a `replace_region` whose bytes hold
  one): a driver may store one a write on the GPU gives it as a zero (RADV and ANV do; a host copy
  keeps it), and a depth test may compare one otherwise than Metal's (every driver measured but
  MoltenVK on an Apple M4). Cost: a denormal depth may read, sample and copy out as a
  zero, or the depth test may compare it as zero (a positive one) or below zero (a negative one),
  where Metal keeps it and compares a positive one above zero and a negative one not below it.
  On `metal2vulkan-runtime` it is the static note `PrecisionNote::DepthDenormals` of every
  depth-stencil state that tests or writes depth (`DepthStencilState::precision_note`), on every
  device.
- `metal2vulkan-degrade-f16-fma-double-rounding` (precision). `PrecisionNote::F16FmaDoubleRounding`:
  Widened half fma rounds twice.
- `metal2vulkan-degrade-grad-from-bias` (precision). `PrecisionNote::GradFromBias`: Bias sampling
  emulated with gradients may pick another level and another anisotropic footprint than Metal's:
  derivatives hoisted out of a per-fragment texture choice (among bound textures, or of an argument
  buffer's textures where the pixels of a quad may choose otherwise), which scale by `2^B` through
  every sampler, and, on every device, a bias whose sum with
  the sampler's own may lie beyond the device's `maxSamplerLodBias`, which Vulkan clamps, or that an
  anisotropic sampler applies to its footprint's minor axis alone. On a device without
  `maintenance8`, a fragment's implicit-level sample lowered to a switch over its dynamic texel
  offset samples with its derivatives too, taken before the switch. The gradients carry Metal's own
  reading of the bias, `B`; `Exp2`'s precision and the arithmetic of the level are the device's.
  Hoisted derivatives of a 2D color sample without a bias, a `min_lod_clamp` or an offset, through
  samplers without a bias of their own, go to the device's sampler whole
  (`PrecisionNote::DeviceSampling`) and record nothing here.
- `metal2vulkan-degrade-device-transcendentals` (precision). `PrecisionNote::DeviceTranscendentals`:
  Transcendentals answer within Apple's stated bound, not Metal's bits: the device's precision for a
  call no other note bounds. Apple states no answer at a NaN operand under fast math, and where the
  device's compiler takes one math mode for the whole entry (MoltenVK) a precise function of a
  fast-math entry answers by its fast form, so a NaN operand may answer a number (`precise::sin` and
  `precise::cos` of a NaN answer `0` on the Apple M3 Max through MoltenVK 1.4.2, where Metal answers
  the NaN). Precise `fmod`, whose answer is the one right value on every device, records nothing.
- `metal2vulkan-degrade-reduction-order` (precision). `PrecisionNote::ReductionOrder`: A float
  reduction's association order can differ from Metal's. A `float` or `double` simdgroup sum or
  product takes a pairwise tree of the lanes on every route, the order measured for Metal's `half`
  one; Metal's order for `float` is not measured. Every float simdgroup prefix sum or product adds
  block totals in five rounds on every route, and the multiply-adds of simdgroup matrices take the
  device's order. A `half` simdgroup sum or product does not record it: every route computes Metal's
  tree with `half` rounding at each step, the order measured on an Apple M3 Max over all 32 lanes
  and over masks of them. Metal's order for a `half` prefix sum is not measured: it matches none of
  the `float` sum rounded once per lane, a lane-order chain of `half` additions, or a Hillis-Steele
  scan of them.
- `metal2vulkan-degrade-device-denormals` (precision). `PrecisionNote::DeviceDenormals`: `float`
  denormals follow the device. Metal's answer at the denormal boundary is per operation (an Apple
  M3 Max): it flushes before rounding on some (a product, a fused multiply-add, `dot` and `mix`
  whose exact result lies just below `2^-126` answer a zero, where a device that rounds first
  answers `2^-126`) and keeps a denormal on others (`sin`, `tan`, `asin`, `sinh`, `asinh` and
  `atanh` of a denormal operand answer a denormal), where a Vulkan device keeps or flushes
  denormals by its own float controls (this translation declares no `DenormFlushToZero`): the
  device may answer either. Recorded where the module leaves an operation's denormals to the device,
  on every device: `+ - *`, the comparisons, `fma`, `dot`, `sqrt`, `rsqrt`, `trunc`, `rint` and
  `ldexp` on `float` (by the device's products); `fneg`, `fabs`, `floor` and `ceil` on `float`;
  the divisions and the remainder, the device's maths functions (`fast::fmod`'s fused
  multiply-add, `sign` and `fract` among them), `mix` by `FMix`, `fast::sqrt` by `Sqrt`, `dot` of
  vectors of other than two to four lanes, whose chunks' products the device sums where Metal
  flushes each one below `2^-126`, a conversion to or from `double`, where Metal's reading is
  not measured, and the sum of a fragment function's own blend into a 32-bit float attachment
  (`ChannelWrite::FloatBlend`), whose denormal terms and result Metal's blend flushes to the zero of
  their sign. The operations that read a denormal on its bits answer Metal on every device:
  `copysign` and `atan2`. Where the minimum and maximum
  functions and `saturate` are the device's `NMin`, `NMax` and `NClamp`, their pick of a denormal
  is `NativeMinMax`'s. Off MoltenVK the device's multiply and fused multiply-add, and `ldexp` on
  `float` by that multiply, round a result whose exact value is below `2^-126` up to `2^-126`, which
  Metal flushes. A nearest pixel-coordinate sample at its texel's
  centre `floor(x) + 0.5`, and a pixel fetch at `floor(x) + k` under an offset, records it for that
  `floor`: Metal's sampler reads a negative subnormal `x` as texel -1, where MoltenVK's `floor`
  reads it as the zero of its sign, texel 0 (an Apple M3 Max). An address mode that reads texel -1
  as texel 0 (clamp to edge, mirror clamp to edge, mirrored repeat) answers alike, so the sample
  records it only where its `s` or `t` mode is repeat, clamp to zero or clamp to the border: through
  a constexpr sampler of such a mode; through a runtime sampler slot wherever its word may state
  pixel coordinates, the bound state's modes not known at the compile; through an argument
  buffer's sampler
  `argument-pixel-sampler-scaling` records it instead. A pixel fetch under an offset and a
  nearest sample whose dynamic offset moves its texel's centre record it outright. The public cases
  `float-products-flushed-before-rounding` and `nan-model-float-denormals-per-operation` hold
  Metal's answers.
- `metal2vulkan-degrade-pixel-sampler-scaling` (precision). `PrecisionNote::PixelSamplerScaling`: A
  pixel-coordinate sampler's coordinate reaches the device's normalized sampler divided by the
  texture's level-0 size in the shader (through a runtime sampler slot, a texture slot's coordinate
  times the size's reciprocal, which the function makes once per slot pair), and the device reads
  its texels and weights from that coordinate in its own arithmetic: within a few units in the last
  place of the edge of a linear
  filter's pair of texels, a gather's block or one of the filter's sub-texel steps it may read the
  neighbouring pair, block or step, where Metal's sampler reads the coordinate as given. Recorded
  for a linear sample, a gather and a level query through a constexpr pixel sampler, whose device
  sampler the consumer makes normalized, and through a runtime sampler slot (where the bound state
  reads pixel coordinates, and for a sample or comparison where it is not a nearest one of one
  isotropic level). Measured: the device's normalized sampler's answer within one `f32` ulp of the
  quotient on MoltenVK and at the quotient on lavapipe (800 coordinates at and around each texel
  edge of a 5x3 texture, every filter and address mode); a linear downscale by 8 through a runtime
  sampler slot within 0.88/255 of Metal's on KosmicKrisp (Apple M3 Max) and RADV (RX 7900 XTX,
  Radeon 780M, RX 550), 0.95/255 on ANV (Iris Xe), 1.19/255 on NVIDIA (RTX 3090) and 1.375/255 on
  lavapipe. Nothing is recorded where Metal's texel or footprint follows from the coordinate itself:
  a nearest sample hands the device its texel's centre, where the device reads exactly Metal's
  texel; and a nearest constexpr sampler clamped to the edge fetches its texel. On MoltenVK a linear
  sample through a runtime or argument buffer's sampler, or of an array, reads another weight step
  than Metal's at under 1% of the coordinates at and around each texel edge of textures 258, 21 and
  37 texels wide (where `x - 0.5` lies at a half step of Metal's `1/256` grid). A cube's pixel
  sampler is a normalized one.
- `metal2vulkan-degrade-device-arithmetic` (precision). `PrecisionNote::DeviceArithmetic`: Float
  division, remainder, square root, fused multiply-add, and dot products use Vulkan's precision
  bounds (e.g. 2.5 ULP division, a possibly unfused `Fma`) rather than correct rounding. A
  vertex function compiled under `LoweringInputs::depth_range_fold` records it on every such
  compile, whatever the range: its position's z is `znear * w + (zfar - znear) * z`, which the
  device then divides by `w`, where Metal's viewport transform computes
  `znear + z / w * (zfar - znear)`; the two round differently, so the depth a draw of it stores,
  tests and reads in `[[position]].z` can differ from Metal's in its last bits. One compiled under
  `LoweringInputs::viewport_fold` records it on every such compile too: its position's x and y are
  scaled and offset into another viewport's clip space, which the device's viewport transform then
  maps, where Metal's maps them once, so a vertex can land a last bit off Metal's. A fragment function
  whose own blend into a 32-bit float attachment (`ChannelWrite::FloatBlend`) weighs a term by a
  factor other than zero or one records it too: it rounds each product and then the sum, where
  Metal's blend fuses the destination's product into the sum (for a `half` output, computed against
  an Apple M3 Max's recorded words, at most two units in the last place of a `float` at the largest
  operand). A kernel that calls one of OpenCL C's maths functions which is not exact (section 3
  lists them) records it too: the function is computed within OpenCL C's bound, not to Metal's bits.
  In
  `metal2vulkan-runtime` every draw through a depth range twin carries it, statically
  (`RenderCommandEncoder::DEPTH_RANGE_NOTE`), and every draw through a viewport twin
  (`RenderCommandEncoder::VIEWPORT_NOTE`). A fast (`arcp`) division is the device's `OpFDiv`, where
  Metal's is `x` times a reciprocal it rounds within about 0.64 ulp but not correctly. Precise
  `fmod`, whose answer is the one right value on every device, records nothing.
- `metal2vulkan-degrade-device-signed-zero-inf-nan` (precision).
  `PrecisionNote::DeviceSignedZeroInfNan`: Float operations LLVM requires to keep signed zeros,
  infinities, and NaNs, or a fragment function's own blend into a 32-bit float attachment, run
  without `SignedZeroInfNanPreserve`, which the device does not support at their width; or the
  module holds a `half` at 16 bits with such an operation on a device that does not support it there.
  Without the
  mode the device may answer such a zero with either sign, and Vulkan lets it assume that no operand
  or result is a NaN or an infinity: a NaN test and a NaN or infinite result are the device's own
  there. A float `simd_min` or `simd_max` whose active lanes all hold a NaN votes on that test, so on
  such a device its answer there is the device's too.
- `metal2vulkan-degrade-device-ray-intersection` (precision).
  `PrecisionNote::DeviceRayIntersection`: A ray intersection traversed by the device's ray query.
  The hit distance and the barycentrics are the device's arithmetic. The conventions no reading of
  Metal has settled are the translation's: forced opacity decides before the opacity cull, a miss or
  a skipped traversal reads zero in every field, an invalid ray (a negative `min_distance` among
  them) skips the traversal, a bounding-box candidate stays uncommitted without an intersection
  function, and facing is decided in object space by the winding. Through an intersection function
  table, a nil (unbound) table accepts every triangle candidate, an entry at or past the table's
  size is ignored like an entry never set (the candidate stays uncommitted), and the user instance
  id of an instance built from a default descriptor, which has no `userID`, is 0, which the consumer
  passes.
- `metal2vulkan-degrade-fast-math-rewrites` (precision). `PrecisionNote::FastMathRewrites`: Float
  arithmetic whose AIR lets a compiler rewrite it with a neighbouring operation: an addition or
  subtraction and the multiply feeding it both carry LLVM's `contract`, two chained additions,
  subtractions, or multiplies both carry `reassoc`, or an `llvm.fmuladd` (fused or not, as the
  implementation chooses). The module states each operation in the AIR's order with its own
  flags: one carrying both `contract` and `reassoc` is the device's compiler's to group and fuse,
  any other is kept apart (`NoContraction`); Metal's compiler groups and fuses by its own choice.
  On a device without `shaderFloat16`, a chain of such `half` additions, subtractions and products
  is held at `float` precision between the roundings where its values leave it. On
  MoltenVK a `half` addition, subtraction or product carrying both flags is the 16-bit instruction
  left undecorated, whose conversions Metal's fast compile folds away: the `float` result,
  unrounded. Cost: a sum of mixed signs grouped otherwise, or a multiply-add fused on one side
  alone, differs from Metal's by any amount relative to the result; a held `half` chain, or a
  MoltenVK `half` operation left to the compiler, by the roundings it skips, a value inside it past
  `half`'s range staying finite.
- `metal2vulkan-degrade-tessellation-winding` (precision). `PrecisionNote::TessellationWinding`: A
  tessellation pipeline's vertex order: Metal's clockwise output winding is declared
  `VertexOrderCcw` and its counter-clockwise one `VertexOrderCw`, as MoltenVK maps them under
  Vulkan's default upper-left domain origin. Measured for both windings against Metal's bytes
  (recorded on an Apple M3 Max) by a consumer's device test on RADV (Radeon 780M, RX 7900 XTX),
  NVIDIA Turing and MoltenVK; other drivers are not measured.
- `metal2vulkan-degrade-tessellation-factor-edge-cases` (precision).
  `PrecisionNote::TessellationFactorEdgeCases`: A tessellation pipeline's factors at the edges of
  Metal's stated rules: a subnormal edge factor is positive and does not cull (its level is the
  range's lower end), where a flush to zero would cull the patch; and a NaN inside factor's level is
  the range's lower end. Metal answers so under the `integer` partition (edges of `2^-24`, a NaN
  inside); under the others it is not read.
- `metal2vulkan-degrade-tessellation-factor-scale` (precision).
  `PrecisionNote::TessellationFactorScale`: A tessellation pipeline with
  `tessellationFactorScaleEnabled` multiplies each factor by the encoder's scale rounded to `half`,
  and one made with `support_indirect_command_buffers` by its command's (1 for a direct draw),
  exactly in `float`, after the cull. Metal rounds the scale so and does not round the product to
  nearest (factor `0x47F3` by `0x3007`, 1.000445, drew two `integer` segments, and a product below
  `half`'s least subnormal does not cull). Whether the fractional partitions' levels take the
  product in `float` or rounded up to `half` is not read. A scaled `integer` level is rounded up to
  an integer by the control stage, exact on every device; a scaled fractional level is the product,
  which a driver that hands the levels to Metal's `half` factors (MoltenVK) rounds to the nearest
  `half`.
- `metal2vulkan-degrade-tessellation-factor-instance` (precision).
  `PrecisionNote::TessellationFactorInstance`: A tessellation pipeline whose factor step function is
  per instance reads instance `i`'s factors at `i · instanceStride`, `i` counting the draw's base
  instance as `[[instance_id]]` does. Whether Metal's step counts from the base instance is not
  read; a base instance of 0 is exact.
- `metal2vulkan-degrade-tessellation-fractional-spacing` (precision).
  `PrecisionNote::TessellationFractionalSpacing`: A tessellation pipeline of a fractional partition
  (`fractionalOdd`, `fractionalEven`) drawn through the device's tessellation stages: Vulkan leaves
  where a fractional spacing places its vertices to the implementation (its two shorter segments'
  length need only fall monotonically with the rounded level less the level, and their place on the
  edge is the implementation's), where Metal's tessellator places them by its own rule. Measured
  equal to Metal's, at factors within the device's range, by a consumer's device tests on RADV
  (Radeon 780M, RX 7900 XTX), NVIDIA Turing, ANV (Intel Iris Xe) and MoltenVK; other drivers,
  lavapipe among them, and factors past the range are not measured. A device without
  `tessellationShader` draws Metal's tessellator through the emulation and records none.
- `metal2vulkan-degrade-tessellation-triangle-order` (precision).
  `PrecisionNote::TessellationTriangleOrder`: A tessellation pipeline drawn through the device's
  tessellation stages (a device with `tessellationShader`), on every device (no query tells
  Apple's tessellator apart): the device's
  tessellator orders each patch's triangles, picks each one's first corner, and joins the patch's
  rings where Vulkan leaves that to the implementation. The domain points are Metal's; a flat
  varying, a value interpolated across another triangulation, and the order a patch's triangles
  blend in may differ. Metal's tessellator draws the D3D11 reference's triangles in its own order,
  each triangle's first corner by its stitch step. Every patch measured differs on the RTX 3090,
  55-95% of them on RADV and lavapipe. MoltenVK on an Apple GPU hands the patches to Metal's own
  tessellator.
- `metal2vulkan-degrade-unmeasured-group-speculation` (precision).
  `PrecisionNote::UnmeasuredGroupSpeculation`: A function holds a branch whose arms hold a quad or
  simdgroup operation that answers over every lane of the branch's block when Metal's backend
  speculates the arms (a quad shuffle, broadcast or vote, a simdgroup shuffle, `simd_is_first`),
  where no measurement says whether Metal speculates them: an arm of an instruction, size or shape
  no probe covers, or a loop of a literal trip count that a `break` leaves, which Metal writes out
  and speculates in part. The branch keeps the AIR's lanes, so that operation may answer over the
  lanes that take the arm where Metal's answers over the block's. A branch Metal was measured to
  speculate is speculated, and one it was measured to keep is kept, with no note.
- `metal2vulkan-degrade-device-sample-level` (precision). `PrecisionNote::DeviceSampleLevel`: A
  raw extended-range texture's (a padded 10-bit plane's) fragment sample at an
  implicit level, or with explicit gradients, on every device: its texels are read in the shader, at
  Vulkan's level of detail computed there and Metal's level rule, where a constexpr sampler states a
  mip filter or a runtime sampler's word does. The device takes the level of detail by Vulkan's
  rules, whose scale factor may be approximated; Metal's level of detail from derivatives is not
  measured. The sample may read another level or filter than Metal's near a boundary. A
  `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture's filtered 2D sample at a slot (`LoweringInputs::xr_srgb_slots`) records
  it too. A bias past the limit and hoisted derivatives record `PrecisionNote::GradFromBias`
  instead.
- `metal2vulkan-degrade-unordered-fetch-within-draw` (precision).
  `PrecisionNote::UnorderedFetchWithinDraw`: A fragment function reads a color attachment
  (framebuffer fetch, or the destination of a blend the function itself makes, as of
  `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`) other than in place through its tile image
  (`LoweringInputs::tile_image_attachments`, ordered as Metal orders it). It reads the attachment
  as an input attachment, and the runtime records a barrier of the draws' subpass's dependency on
  itself, by region, before each draw that reads input attachments after an earlier draw of its
  render pass instance, or its load operations, wrote a color, and before each draw that writes a
  color an earlier draw read so and wrote no color itself: a fetch reads what every earlier draw
  stored at its pixel and nothing a later one does, Metal's answer. Under the identity domains it
  reads the attachment's texture at its own pixel instead (`PushField::FetchedColor`), and the
  consumer orders each fetching draw after the earlier draws of its pass, and each draw that
  writes a color after an earlier one that fetched it and wrote no color, by a barrier between
  them (the runtime's
  `Metrics::attachment_loop_reads`, or its copies into the attachment's shadow on a device without
  the attachment feedback loop). Vulkan orders nothing between the overlapping fragments of one
  draw there, where Metal orders them in primitive order, but for an input attachment read whose
  subpass and pipeline take the rasterization-order color flags
  (`VK_EXT_rasterization_order_attachment_access`, which the runtime sets where its
  `floor::Capabilities::raster_order` holds): elsewhere a fetch may read the texel from before its
  draw, so overlapping read-modify-writes of one draw may leave one application. The note is
  static, since the consumer chooses each draw's read as it records the draw, so it is recorded for
  the ordered reads too, but not where the module requires the ordering
  (`rasterizationOrderColorAttachmentAccess` among its requirements). For example, without
  the attachment feedback loop a `BGR10_XR` or `BGRA10_XR` shader blend that needs the
  destination always reads in order. Exact for a draw
  whose primitives do not overlap at a pixel. A raster order group on the color input, or on a
  color output of an attachment the function reads, takes the same form.
- `metal2vulkan-degrade-undefined-fetch-in-helpers` (precision).
  `PrecisionNote::UndefinedFetchInHelpers`: A fragment function's color input reads a colour
  attachment in place through its tile image (`VK_EXT_shader_tile_image`, `LoweringInputs::tile_image_attachments`, on
  a device whose attachment feedback loop and coherent tile-image colour reads the runtime takes),
  on every device it is lowered for. Vulkan makes the value the read returns in a helper
  invocation poison where the device's `shaderTileImageReadFromHelperInvocation` is false. Metal's
  helper threads run the fragment function to compute derivatives, which are defined outside
  non-uniform control flow (the Metal Shading Language specification, sections 6.11.1 and
  6.11.1.1): a derivative of a value computed from the read, or an implicit-level sample at a
  coordinate computed from it, may differ from Metal's at a primitive's edge, where a quad holds a
  helper. The read is coherent, in rasterization order, so it records no
  `unordered-fetch-within-draw`; the read through the attachment's texture or its input
  attachment, defined in a helper, records no `undefined-fetch-in-helpers`. Nor does the read a
  blend in the function makes of its destination, which reaches the function's color output alone:
  a helper invocation's output does not reach the framebuffer.
- `metal2vulkan-degrade-fp8-value` (precision). `PrecisionNote::Fp8Value`: An 8-bit float converts
  to an integer from the format's documented value with Metal's saturating float-to-integer rule,
  where Metal's device here answers otherwise: Metal on Apple M3 compiles these reads but extends
  the carrier byte as an integer, the same for every format, so the result is unverified on Metal.
  The documented values are MSL 4.1's fp8 format table for `f8e4m3fn` and `f8e5m2`, and LLVM's
  `Float8E4M3` for `f8e4m3`. The widening to a float records nothing: Metal on Apple M3 does not
  compile it.
- `metal2vulkan-degrade-multisample-position` (precision). `PrecisionNote::MultisamplePosition`: A
  fragment function of a render pipeline that rasterizes more than one sample reads a value Metal
  reads at the pixel center in every invocation and Vulkan evaluates at an implementation-defined
  position within the fragment: `[[position]]`'s z or w (the interpolated depth and `1/w`, whose
  position Vulkan does not state), a center-sampled varying on a device without its pixel form
  (interpolation functions whose `InterpolateAtOffset` reads from the pixel center: "an
  implementation-defined position within the fragment area being shaded"), a centroid varying or an
  `interpolant` read through `interpolate_at_centroid` (anywhere in the fragment's covered area,
  where Metal, measured on Apple M3 Max, moves it to the lowest covered sample's location only under
  partial coverage), an `interpolant` read through `interpolate_at_center` as a center varying,
  `[[point_coord]]` ("the fragment center, or the location of a sample"), or `[[barycentric_coord]]`
  (its builtin). A function that runs per sample under sample shading reads all but the center
  varying where Vulkan evaluates them for its sample, where Metal reads every one as the pixel's in
  each sample's run (Apple M3 Max at 4x, measured). Each is evaluated at a point of the pixel, so it
  differs from Metal's by at most its change over half the pixel's diagonal, and a centroid varying
  by at most its change across the pixel's covered area; exact where the device evaluates a read
  where Metal does. Measured per sample at 4x, lavapipe evaluates `[[position]]`'s z at the sample
  and the others at the pixel, and ANV (Intel UHD 770) `[[point_coord]]` and a centroid varying at
  the sample and `[[position]]`'s z and w at the pixel, where they equal Metal's to the last bit or
  two.
- `metal2vulkan-degrade-bicubic-filter-arithmetic` (precision).
  `PrecisionNote::BicubicFilterArithmetic`: a filter emulated by fetches (Metal's bicubic filter on
  every format, an extended-range texture's linear, 3D and linear-mip-filter samples, a padded
  10-bit plane's through a handle (`LoweringInputs::padded_handles`), and a 4:2:2
  texture's linear sample of its decoded texels, in a function lowered for it,
  `LoweringInputs::chroma_pairs` or `chroma_handles`) sums its
  taps in the device's arithmetic (a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture's filter at a slot of
  `LoweringInputs::xr_srgb_slots` is `PrecisionNote::SrgbTexelDecode`'s): the Catmull-Rom weights computed in `f32` from the fraction, the
  taps summed by the device's multiply and add, a bilinear, trilinear or level blend by its `FMix`
  at the `f32` fractions, and a `half` result the device's narrowing. The footprint, addressing,
  filter choice, level and clamps are Metal's. Anisotropy is not reproduced: a sampler whose
  `maxAnisotropy` is above 1 filters as one of 1. Metal's fixed-point weights, exact grid sums, float
  accumulators and sixty-fourth level fractions are not reproduced: a lane may differ by a few grid
  steps (`1/4080` at 8 bits), by up to `2.1e-3` on an extended-range sRGB texture's bicubic sample,
  by up to `4.5e-3` on another sRGB format's, whose texels the device decodes, by up to `3.2e-3` on
  one of 5-bit or 6-bit codes, which NVIDIA and Intel decode to 8 bits,
  and by up to `1/64` of the two levels' difference under a linear mip filter. An extended-range
  3D texture's linear mip filter blends its two levels' 3D filters as a 2D texture's do, where
  Metal's blend of a 3D texture's levels fits no rule tried (the XR mip probe, an Apple M3 Max on
  macOS 27.0.1: the closest rule 284 of 8,192 samples apart). The conformance crate's probe
  `extended_linear_mip_blends` (the M3 Max, 16,384 lanes per form, filter and shape) puts Metal's
  own two levels' samples, blended by `mix` at the fraction on sixty-fourths, within `0.031` of
  its linear-mip sample of a `BGR10_XR` or `BGRA10_XR` 2D texture, within `0.033` of a 3D one's,
  and within `0.0157` of a padded form's 2D one (`R10Unorm_X6`, `RG10Unorm_X12` and their `_sRGB`
  twins). Measured for the
  bicubic filter by the conformance case `bicubic-texel-classes` (Metal on an Apple M3 Max, macOS
  27.0.1): Metal's results lie on the format's grid, a sixteenth of a code for `RGBA8Unorm`,
  `R8Unorm` and `RGBA8Snorm`, a whole code for `RGBA16Unorm` and an exact `half` for
  `RGBA16Float`, and at the six `RGBA16Float` samples whose sum lies exactly halfway between two
  halves Metal rounds away from zero. Ours is the unrounded `f32` sum; `R32Float`'s samples
  compare exactly. The largest difference per format, `float` and `half` results together, over
  lavapipe, the M3 on KosmicKrisp and on MoltenVK, a Radeon 780M, an RTX 3090 and an Iris Xe:
  `RGBA8Unorm` `2.44e-4`, `R8Unorm` `1.53e-4`, `RGBA8Snorm` `4.88e-4`, `RGBA16Float` `3.74e-4`
  (`4.73e-4` on lavapipe in the authored bicubic edge cases, at values in `[1, 2)` where a `half`
  step is `9.77e-4`, at normalized and at pixel coordinates alike), `RGBA16Unorm` `2.16e-4` on lavapipe, KosmicKrisp and the 3090 and `7.8e-6` elsewhere (lavapipe's
  `half` results keep their `f32` values). Through a runtime sampler slot it holds only where the
  bound sampler filters (a linear minification or magnification filter, anisotropy or a linear
  mip filter): a nearest sampler's sample is the decoded texel at Metal's position.
  Through an argument buffer it holds only where the command can name a texture held by its raw
  texels in a form the function filters (the padded forms; not a bfloat one), and always in a
  function lowered under `padded_handles` that samples through one with a linear filter. The
  fraction is Metal's `1/256` of a texel, and Metal's table holds each weight within `4.83e-4` of
  the polynomial's, both axes together. A 32-bit float format's bicubic sample and a level under
  four texels are bilinear, as Metal's are. The conformance cases `bicubic-samples-of-each-format`
  and `bicubic-samples-of-surfaces` hold which clamp each other format takes. The footprint is exact for every coordinate within
  `[-2^23 + 1/2, 2^23]` texels; past it a coordinate below `2^120` texels saturates, the
  translation's choice, and a larger or non-finite one gives an unspecified footprint whose taps
  stay in bounds, where Metal's value is not measured.
- `metal2vulkan-degrade-device-nan-encoding` (precision). `PrecisionNote::DeviceNanEncoding`: A
  `float` NaN result's bit pattern follows the device: Metal answers the canonical `0x7fc00000` for
  the NaN results of its float arithmetic and functions, and Vulkan states no encoding, so a device
  may answer another sign or payload (llvmpipe: `0xffc00000`). A texture write records it where the stored NaN is the
  device's: a constant texel none of whose lanes is a NaN records nothing, and a `half` or
  `float` write through an argument buffer holds only where the command can name a texture of a
  format family whose stored NaN is the device's (for a `half` write, a texture of any format that
  holds a NaN; for a `float` write, a 16-bit float or `RG11B10Float` one). So does a render
  pipeline's fragment stage for a color output whose NaN its attachment's conversion stores, but
  not for one every return of which holds such a constant: link records it in the fragment
  stage's notes (`StageModule::precision_notes`), and the fragment function's own
  `CompiledFunction` does not list it. So does a fetch of a 16-bit float or `FloatRG11B10`
  attribute into `float` lanes: a render pipeline's vertex fetch, fixed-function or
  pulled, a kernel's `[[stage_in]]` fetch and a post-tessellation function's. Metal answers
  `0x7fc00000` for a field whose exponent is all ones; the device widens the field as a `half`'s
  bits, which can carry its mantissa into the payload (`0x7fe80000` on a Radeon 780M under RADV).
  `FloatRGB9E5` decodes every code to a finite value and records nothing. A read, sample, gather or
  pixel fetch of a 16-bit float texel records it too: Metal hands back the texel's own NaN, sign and
  payload, where MoltenVK answers the canonical NaN for every one. Of a write, Metal stores a 16-bit
  float texel's NaN from a `half` as the half's own bits, a NaN of a 32-bit or packed small float
  texel as its canonical one, and every NaN of a `float` write or color output as its canonical one,
  where RADV and NVIDIA keep a NaN's payload bits, and lavapipe stores `0xffc00000` as `0xfe00`, as
  ANV does every NaN. A `float` read of a heap's texture buffer on a device without Metal's sampler
  records it, since the handle carries no class to convert a half-float texel's NaN by.
  `metal2vulkan-runtime` records it for a GPU blit through an `RG11B10Float` texture Metal keeps
  losslessly compressed, whose compression makes a NaN field the quiet NaN (`0x7e0`, `0x3f0`) where
  the device's copy keeps its bits, and for a plain color fill to a NaN of a half or small float
  texture, where Metal's fill keeps a half NaN's sign and payload and makes a small float's all
  ones.
- `metal2vulkan-degrade-restricted-depth-range` (precision). `PrecisionNote::RestrictedDepthRange`:
  The device compares a depth texture's texels, on every device: without
  `VK_EXT_depth_range_unrestricted`, which no runtime enables, Vulkan gives a depth image no
  value outside `[0, 1]`, whatever its driver is measured to keep: an upload of one is the
  device's (`metal2vulkan-degrade-restricted-depth-upload`), and so is a render write past the
  viewport's depth range, but under the depth clip mode `Clamp`, which clamps it to that range. A
  comparison of a texel Metal holds outside `[0, 1]` can differ; one within it is exact. A copy may
  take none there (`VUID-vkCmdCopyBufferToImage-pRegions-07931`). A function that reads, samples or
  gathers a depth texture without comparing records nothing.
- `metal2vulkan-degrade-restricted-depth-upload` (precision).
  `PrecisionNote::RestrictedDepthUpload`: An upload into a 32-bit float depth (`Depth32Float`, or
  the depth of `Depth32Float_Stencil8`), the device's copy into the depth aspect
  (`vkCmdCopyBufferToImage`), on every device. On `metal2vulkan-runtime` it is the static note
  `Texture::FLOAT_DEPTH_UPLOAD_NOTE` of `replace_region`, a blit's `copy_from_buffer` and
  `Texture::import_contents` into one, decided by the format, never by the bytes; the
  samples of a texture that has more than one go in as a fragment's depth
  (`SampleWrite::Depth32`) under a viewport depth range of `[0, 1]`, past which Vulkan leaves
  what is stored undefined. Metal's copies keep every `float` there bit for bit while no pass
  has attached the texture, and a sampler's comparison takes it unclamped (measured on an Apple
  M3 Max under macOS 27.0.1, and an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 under
  macOS 26.7.1: negative values, values above 1, denormals, infinities and NaNs). What a pass
  makes of one is measured on the M3 Max alone. A pass that loads and stores the texture keeps
  every value from 0 to infinity, denormals included. Where a draw's state writes the depth it
  takes the sign off any other: `-0.0` leaves as `0.0`, -1 as 1, `-inf` as `+inf` and a negative
  NaN as a positive one; where none does, every bit stays. Its depth test orders by the bits
  without the sign in both: 0 to infinity unclamped, a denormal above 0, `-0.0` as 0, -1
  as 1, `-inf` as `+inf`, and a NaN of either sign above every number, so that a fragment passes
  `Less`, `LessEqual` and `NotEqual` against one and fails `Equal`, `Greater` and
  `GreaterEqual`. Those are that GPU's own. Under macOS 26.7.1 an AMD Radeon Pro 5300M
  has `-0.0` below 0 and a NaN past the infinity of its sign, and an Intel UHD Graphics 630 compares
  as IEEE 754 does: a NaN passes `NotEqual` and `Always` alone, and a denormal equals 0. Metal
  states no rule, so a compare with such a stored depth is the device's own on every device, and the
  runtime does no work for it. Vulkan takes no value outside `[0, 1]` into a depth aspect without
  `VK_EXT_depth_range_unrestricted` (`VUID-vkCmdCopyBufferToImage-pRegions-07931`), which no
  runtime enables. Measured on a
  Private 4 x 4 texture by a blit's copy (16 values: `-0.0`, three denormals of either sign, -1,
  -0.25, 2, the next float above 1, 1e30, both infinities, three NaNs, 0.25 and 0.5): NVIDIA's
  driver (620.70.06, an RTX 3090) keeps every value bit for bit and compares it unclamped, as
  Metal does; RADV (Mesa 26.2.6, the Radeon 780M) and ANV (Mesa 26.2.6, the Iris Xe) store a value
  below 0, `-inf` and a NaN of either sign as `+0.0`, one above 1 and `+inf` as 1.0, and a
  denormal and `-0.0` as `+0.0`, and compare what they stored; the validation layer reports none
  of these copies. RADV (Mesa 26.3.2, a Radeon RX 7900 XTX) clamps a colour copied into a
  multisample depth by `vkCmdCopyImage` under `maintenance8` alike, so that copy would keep nothing
  the fragment's depth loses. Cost: a depth uploaded outside `[0, 1]`, or a NaN, is the device's, and
  so is every read, sample, comparison and copy of it; one within it is copied exactly, except a
  denormal or `-0.0`, which a device may store as `+0.0` (`metal2vulkan-degrade-depth-denormals`).
- `metal2vulkan-degrade-stencil-output-overlap` (precision).
  `PrecisionNote::StencilOutputOverlap`: A fragment function that writes `[[stencil]]` and neither a
  color nor memory, on a device without `VK_EXT_shader_stencil_export`, recorded on its fragment
  stage on every such device. `metal2vulkan-runtime` takes the outputs of a draw of its pipeline in
  an image of its own, which holds one value a sample, that of the last fragment that passed and
  whose face replaces, and stores them behind the draw (`RuntimeFact::StencilValues`). Under a
  depth-stencil state that leaves a sample more than one value it draws again for the others, each
  time into an image of their own, under the depth from before the draw. Cost: under three kinds
  of state, where fragments of one draw meet at a sample, the stencil may hold the bits of two of
  them, or lack a change between them, where Metal's is the later one's: `Replace` as the stencil or
  the depth test fails; any change of the bits a `Replace` writes but `Replace` and `Zero` as a
  fragment passes; and faces that replace other bits, or one that zeroes some of those the other
  replaces, under a depth test that writes. Under every other state, and where a draw's fragments
  reach each sample at most once (a quad of two triangles, one fullscreen triangle), the stencil is
  Metal's: a model of 8,100 states over every three fragments of two faces and three depths holds
  it (`tests::stencil_values`).
- `metal2vulkan-degrade-rounded-sample-depth-copy` (precision).
  `PrecisionNote::RoundedSampleDepthCopy`: A copy of bytes into the 16-bit depth
  (`Depth16Unorm`) of a multisample texture by a blit's copy from a buffer, on every device. On
  `metal2vulkan-runtime` it is the static note `Texture::SAMPLE_DEPTH_COPY_NOTE` of
  `copy_from_buffer_with_options` into one, decided by the format, never by the bytes. No Vulkan
  copy command writes a multisample image, so the runtime draws the bytes in
  (`pipeline::own_draw` of `SampleWrite::Depth16`): each sample's fragment writes the code `c` it
  reads as `FragDepth`, `(c + 1/4) / 65535` (1 for 65535), and the device converts that `float` to
  a code, which Vulkan's fixed-point conversion lets be either of the two codes nearest it
  (`convertFloatToUint`). A device that rounds to nearest, as Vulkan says implementations should,
  or toward zero stores `c`, Metal's code: the `float`'s error is far below a quarter code. Cost:
  a device that rounded up would store `c + 1`, one code above Metal's, which a later depth test
  or read sees. The runtime's save and restore of a multisample texture's contents
  (`Texture::export_contents`, `Texture::import_contents`) carries it for a 16-bit and a 24-bit
  depth: a 24-bit depth's samples come out as the `float`s a fetch gives, whose steps past one half
  are as wide as the codes', so on a device whose fetch is not the `float` nearest `c / 16777215`
  a code saved may be `c + 1`. llvmpipe's (Mesa 26.3.2) is not: about one code in three of a noise
  came back one higher.
- `metal2vulkan-degrade-cube-gradient-footprint` (precision).
  `PrecisionNote::CubeGradientFootprint`: An explicit-gradient sample of a cube texture takes
  Metal's footprint in the form Vulkan's rule reads, in every stage on every device. Cost: the
  sample takes the device's logarithm of Metal's footprint and, if anisotropic, the device's taps,
  so a level or blend near a boundary can differ from Metal's. Metal (an Apple M3 Max under macOS
  27.0.1) drops each gradient's component on the direction's major axis `a` and reads the face's two
  tangent components over `2 |m_a|`, as a 2D sample of the face reads its gradients. Through an
  isotropic sampler the module passes each gradient's two tangent components combined by Metal's
  length rule (`max(M + 3m/16, 49M/64 + 21m/32)`) on one tangent, from which Vulkan's cube
  derivative rule reads that length exactly; through an anisotropic sampler, the face gradients
  without their normal component, mirrored on the `-x`, `-y` and `+z` faces as Metal mirrors them.
  Metal's piecewise-linear logarithm minifies only past a footprint of `1 + 3/2048` and blends
  levels in 256ths. The major axis is the one Vulkan recommends, `z` over `y` over `x` at equal
  magnitudes, where Metal's is `x` over `y` over `z` (measured on an Apple M4): at a tie the face is
  the device's (`PrecisionNote::DeviceSampling`).
- `metal2vulkan-degrade-half-texel-conversion` (precision). `PrecisionNote::HalfTexelConversion`:
  The module reads, gathers, or samples a texture with a `half` result, or reads an attachment for a
  `half` color input: the device's `float` texel rounded to nearest even on every device: within one
  `half` ulp of Metal's, but a 32-bit float texel past `±65504`, which Metal saturates in a sample
  and takes to the infinity in a read: the infinity of its sign in both, and `±65504` in both on a
  driver that converts a 2D image's fetched texel against the 16-bit float controls (AMD's open
  Linux driver, AMDVLK 2025.Q2.1, on a Radeon 780M). Recorded outright for every such access, a heap
  element's and a depth texture's included: the device's `float` texel is its own. What a filtered
  sample converts is the filter's value. Metal rounds a 32-bit float sample toward zero, a
  half-float linear sum with ties away from zero, and a normalized value onto its grid first. A NaN
  is the device's decode (`PrecisionNote::DeviceNanEncoding`).
- `metal2vulkan-degrade-srgb-texel-decode` (precision). `PrecisionNote::SrgbTexelDecode`: The module
  reads, samples, or gathers a texture with a `half` or `float` result through the device's sRGB
  decode, or decodes the device's filter of its codes, where the texture may be bound in an 8-bit
  sRGB format. The device's decode is the only form wherever it samples the format (an 8-bit sRGB
  format, or the sRGB form of a BC, PVRTC, ETC2, EAC or ASTC format, through the texture's or its
  decoded twin's sRGB view), so it holds where a command binds such a texture, at an argument
  buffer's texture access, and for a render pipeline that reads an sRGB color attachment as an
  input attachment, on every device. A `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture's image (Metal's pixel formats 555 and 553)
  holds UNORM codes, and a function lowered for one (`LoweringInputs::xr_srgb_slots`, `LoweringInputs::xr_srgb_handles`)
  takes the signed sRGB transfer, by the device's division and `Pow` to the nearest `1 / 8192`.
  Metal filters the decoded values, and so does a function of at most 16 samples that may
  filter such 2D and 2D array textures at slots: it decodes each texel by a polynomial within 4.3
  steps of `1 / 8192` of the transfer and 0.43 of the distance to the next code's value (codes 384
  and 894 give 0 and 1), and sums them in `f32`, each times its weight from fractions in 256ths of
  a texel. Metal sums whole steps, takes each texel's product with its weight down to `1 / 512` of
  a step and rounds the sum to a step: a lane of one level is within 5.5 steps of Metal's (the rule
  each of 9 million lanes on an Apple M3 Max follows). A sample at a texel's centre inside the
  texture is Metal's value of that texel. A `half` result of any read or gather, or of a sample at
  such a centre, is the value's nearest, a tie away from zero, as Metal's is; another sample's is
  the device's narrowing. A draw that samples between texels so takes 1.3 to 2.0 times the GPU time
  it takes with the device's filter, by the card and the number of samples (the runtime's README,
  Known gaps of textures, has the figures). A sample through a handle or an argument
  buffer's sampler, of a 1D, 3D or cube texture or through an anisotropic sampler, and each sample of a function of more, decodes the device's filter
  of the codes: one that mixes texels of unlike codes lies far from Metal's and can take the other
  sign (by up to 0.66, between a code near 93 and code 1023). A read, a gather and a nearest sample
  inside the texture mix none. Where a storage
  texture holds the format through its UNORM alias (at a slot), the module decodes the codes (or the
  device's filter of them) by the MSL transfer through the device's `Pow`, at every such access on
  every device. A `float` read of a texture buffer held as words decodes an 8-bit sRGB colour code
  the same way, and records the note where the profile holds an 8-bit sRGB format's texture
  buffers of some usage as words (`metal::format::texel_buffer_form`): its routine reads every
  format the profile holds so for some usage. Metal decodes an 8-bit texel's color channels through
  a twelve-bit table (`k / 4095` for the code's step `k`) and its alpha as `c / 255`, and its
  filters sum the decoded steps. Measured over every code of `RGBA8Unorm_sRGB`: MoltenVK on an Apple
  M3 Max decodes each as Metal does, bit for bit; lavapipe (LLVM 21.1.8, arm64) each color code
  within 5.25 table steps (0.00128, a third of a code's `1/255`) of Metal's value, alpha within one
  `f32` ulp; other devices are not measured. Through the UNORM alias, Metal's table lies up to half
  a step (`1 / 8190`) from the transfer, and MoltenVK's `Pow` read within `1.83e-7` of it. The
  random codes are the conformance case `extended-swizzles-bgr10xr-srgb`'s.
- `metal2vulkan-degrade-function-storage-assumed` (precision).
  `PrecisionNote::FunctionStorageAssumed`: A vertex, fragment, object or mesh function keeps
  more private memory (its `alloca`s, a call stack among them, and constants held as `Private` variables, which alone
  never pass it) than the floor, 16 KiB a thread, up to the 192 KiB a thread
  Metal was measured to hold (`device::function_storage`). The risk is the driver's: past what it
  holds it can answer wrongly or hang the GPU with no error.
Probed, the RTX 5080 Laptop GPU hung at 48 KiB and the RTX 3090 at
  192 KiB (Xid 109), and the Iris Xe answered wrongly at 48 KiB and the Radeon 780M at 128 KiB. A
  kernel's past the floor, its call stack's frames among it, lies in the runtime's memory instead; a
  tile function's memory past it is refused.
- `metal2vulkan-degrade-quads-counted-before-discard` (precision).
  `PrecisionNote::QuadsCountedBeforeDiscard`: A fragment function runs a non-quad simdgroup
  operation (a reduction, scan, ballot, broadcast, shuffle, vote, or simdgroup matrix) before a
  discard on a path to it, in a shape where Metal's placement of it is not known. An Apple M3 Max's
  and M4's compiler moves a simdgroup sum past an `if (c) discard_fragment();` when nothing between
  them reads it or has a side effect, so a quad whose every thread the discard drops is not among
  its lanes, and the module moves it there too; where the discard's condition reads the sum, or a
  store or an atomic lies between, Metal counts the quad as the module does. Every other shape keeps
  the operation ahead of the discard: another operation than a sum, a use of its result between, a
  nested discard (measured placed both ways). After the discard the module counts Metal's lanes: a
  discarded thread is a lane while its quad keeps a live thread, and a quad of discarded threads and
  helpers alone leaves.
- `metal2vulkan-degrade-view-base-texel-offset` (precision). `PrecisionNote::ViewBaseTexelOffset`:
  The module places a texel offset on an axis that may repeat or mirror as Metal does in a bicubic
  filter's footprint. Metal drops the offset on a
  repeating or mirrored axis whose level size lies in `[2, 7]` and whose texture's base-level size
  is not a power of two. So on a view whose first level lies above its parent's base level, an axis
  of view size 2 or 4 under such a parent keeps an offset Metal drops. Any other texture or view
  places it as Metal does.
- `metal2vulkan-degrade-device-color-conversion` (precision).
  `PrecisionNote::DeviceColorConversion`: A fragment function writes a float to a color channel
  whose conversion the device makes, on every device: a normalized, sRGB or small float channel,
  an attachment that blends with factors other than one and zero
  (`ChannelWrite::Device`), the alpha of attachment 0 under alpha-to-coverage, a format whose
  conversion Metal was not measured with (the packed 16-bit unorm formats, `A8Unorm`), an
  `RGB9E5Float` attachment the device renders itself, whose shared exponent no channel rule
  states. Near a tie between two codes the device may store the other one: the RTX 5080 Laptop
  GPU (NVIDIA 615.71.09) stores 0.5 in an 8-bit unorm channel as `0x7f`, and the lower code of
  every input up to two `f32` steps above a tie, where Metal stores `0x80` and rounds the exact
  product to nearest, a tie up; the RTX 3090 (NVIDIA 620.70.06) stores an `RGB8_444_2P` pass's
  0.5 as code 127 too, where Metal stores 128; ANV, RADV and lavapipe round the `f32` product with
  ties to even. For a color output the note is the render pipeline's: link records it in the
  fragment stage's notes (`StageModule::precision_notes`) from Metal's rule for that pipeline's
  attachment. The fragment function's own `CompiledFunction` does not list it, since its module
  serves every format whose writes lower to the same words.
  Also an integer past a channel's range, in a fragment function's integer output wider than a
  channel of its attachment or in a texel written to an argument buffer's integer texture: Metal
  stores the channel's nearest value (an M3 Max: the conformance cases `integer-color-outputs-wide`
  and `integer-storage-writes-held`), and Vulkan leaves what the device stores undefined. An RTX
  2080, an RTX 5080 Laptop GPU, a Radeon 780M, an RX 7900 XTX and lavapipe store Metal's.
  Also a `float` texel a function writes to a storage texture that may hold a normalized or
  half-float format, or `ARGB8Unorm`; an integer texel written into a storage texture of
  the float class that may hold a half-float or small-float format, which Metal rounds to nearest
  even and the device's store as it rounds a `float` (toward zero on every measured driver, one
  unit in the last place, a finite value past 65504 stored as 65504); a fragment function's
  `float` texel written, in a pipeline of `TextureWriteRoundingMode::NearestEven`, to a storage
  texture that may hold a half-float or `RG11B10Float` format, which Metal's mode 2 rounds to
  nearest even (`RG11B10Float` held at its largest finite value) and the device's store as at the
  default mode, with the same bound (a `half` texel's `RG11B10Float` channel too; measured on an
  Apple M3 Max, macOS 27.0.1, by the conformance crate's probe `texture_write_rounding_storage`:
  262,112 half-float channels and 196,583 `RG11B10Float` channels of each texel type, each within
  one code of the default's); and a render pipeline's private logic operation that the fragment function
  computes on a device without `logicOp` into an 8- or 16-bit unorm or snorm attachment, which
  converts the output to the codes it operates on by the device's `float` product rounded to
  nearest even where Metal rounds the exact product (the two differ only near a half-code tie).
  The recorded bound past one code, measured on
  lavapipe against plain Metal on an Apple M3 Max: a blend into an 8-bit unorm attachment
  (`RGBA8Unorm`, `ARGB8Unorm`) within 2 codes of Metal's; a fragment function that fetches an 8-bit
  sRGB attachment and writes it again, within 2 codes once a later draw reads an earlier one's code
  (with `srgb-texel-decode`); a blend into an 8-bit sRGB attachment, within 4 codes; a blend into a
  4-sample `A1BGR5Unorm` attachment the device renders itself (Mesa 26.2.4), within 2 codes, over a
  sample whose fill it stored a code from Metal's. RADV (Mesa 26.2.6 on the Radeon 780M) blends
  into an `RGB9E5Float` attachment it renders itself a source whose channels and alpha are halves
  rounded toward zero, a value past 65504 as 65504, where Metal blends the `float`s (Vulkan asks a
  blend for no more precision and range than the attachment's): at 2 and 4 samples, 30 of 96
  blended samples are not Metal's, up to 33 units of the larger value's last mantissa bit apart
  where the source passes 65504, and 7 where the half's alpha weighs a destination far larger than
  the source. Another device
  is not bounded past one code (an NVIDIA RTX 5080 Laptop GPU's blend into an 8-bit sRGB attachment
  stored up to 11 codes from Metal's). A `half` output into an `RGB9E5Float` attachment the device
  renders itself reaches the device widened to `float`, exactly, and the device stores its word with
  every mantissa truncated under the largest channel's exponent, Metal's rule for a `float` output,
  where Metal's word of a `half` output rounds each mantissa half up, raising the exponent where the
  largest reaches 512, from the `float` a conversion to that `half` read, or from the `half` the
  function loads. The device's word is one code below Metal's in a channel whose value lies at least
  half a code past its truncated code (for a converted `half`, the `float`'s, unless its `half`
  rounds up to the next code), and apart in the exponent and every mantissa where Metal's largest
  mantissa rounds up to 512 (5,956 of the 65,536 converted words below, 103 of the loaded ones).
  The device's word, read as an unsigned integer, is never above Metal's, nor is its largest
  channel's value; in another channel of a word whose exponent Metal raises, the device's value
  lies one mantissa step of its own exponent above Metal's where the `half` rounds that channel up
  to an odd number of those steps (2 of the 65,536 converted words, each in green; none of the
  loaded ones). Those bounds and counts rest on a model, the device's truncation of the `half`
  against Metal's half-up rounding, which the conformance crate's test of the native rows holds to
  Metal's recorded words, not on the device's words, which the replay keeps none of: the model's
  words match the count and the largest difference on both native venues below, and the first
  differing word on RADV, not word by word. The cases: `shared-exponent-draw-*` against plain
  Metal on an Apple M3 Max under macOS 27.0.1, on KosmicKrisp (Mesa 26.3.1) on that M3 Max and RADV
  (Mesa 26.2.6) on the Radeon 780M, 36,884 of 65,536 words apart for a `half` converted from a
  `float` and 31,621 for a `half` the function loads, with fast math and without it; a `float`
  output stores Metal's word at all 65,536.
  Also a render pass's `Clear` of a color attachment of a unorm, snorm, sRGB, half-float or
  small-float format, or of a `Depth16Unorm` or `Depth24Unorm_Stencil8` depth, a view in one
  included (`metal::format::clear_converted`; the runtime's
  `RenderPassDescriptor::precision_notes`, decided by the descriptor, never by the value): the
  device converts the clear value's `float`, which Vulkan lets store either code nearest the
  value (`convertFloatToUint`, `convertFloatToInt`, "Implementations should round to nearest"),
  treats as linear for an sRGB format, encoding it by the device's own transfer, and lets a
  half-float or small-float channel round its own way; a target
  rendered through its 8-bit sRGB word stores the codes of the sRGB transfer in `f64`. Metal's
  own codes, on an Apple M3 Max under macOS 27.0.1 (`clear_codes.m`), come of the value as a
  `float`: an 8-bit unorm stores the code nearest it; `RGB10A2Unorm`, `RGBA16Unorm` and
  `RGBA8Snorm` send a half of the `float` product up where no draw shaded the texel's tile (0.5 /
  1023 stores 1) and store the nearest code where one did (0); `Depth16Unorm` drops the fraction, so
  0.25, three quarters past code 16383, stores 16383 where a device that rounds stores 16384 (the
  conformance case `depth16-clear-codes`); a half and an `RG11B10Float` channel round a tie to
  even, the second never past 65024; and an sRGB value halfway between two codes, from 99 to 116,
  stores the lower one. An extended-range
  target's clear stores another code at a tie on one of its routes
  (`metal::format::extended_unorm_clear`).
  Also a render pass's store of an `RGB8_444_2P` or `RGB8_420_2P` attachment by an action other than
  `DontCare`, whatever its load (the runtime's `RenderPassDescriptor::precision_notes`): the pass
  holds the texture's values as `half`s (`FormatEmulation::YCbCrRendered`), as Metal's tile holds an
  `RGB8_444_2P` pass's (an M3 Max, macOS 27.0.1: a pass cleared to 0.5 that blends `2^-13`, a
  quarter of a `half`'s unit there, one and one 256 times stores what 0.5 stores, where `2^-10` adds
  up). The clear colour (`metal::format::ycbcr_clear`), the function's output and a loaded texel are
  each rounded to the nearest-even `half` before the device's conversion, which is then exact, as
  Metal's tile holds them; a blend's result is the device's: its fixed-function blending rounds the
  result into the `half` by its own rounding, which Vulkan leaves to the device (section 3.9.2),
  where Metal rounds to nearest even. A load writes an `RGB8_420_2P` texture's chroma into them by
  the 9, 3, 3 and 1 filter of the four nearest pairs a read takes (`YCbCrDraw::LoadRgb84202p`). Its
  end stores them into the texture's two planes, the device converting each channel, clamped to `[0,
  1]`, to its 8-bit code (`StoreRgb84202pLuma` writes an `RGB8_420_2P` texture's luma), either code
  nearest the value, where Metal re-encodes the texels into the planes by its own rule
  (`metal::format::ycbcr_renders`), the value rounded to nearest: of the 255 `float` ties of a
  channel it stores the higher code at 128, each but 0.5 off its tie once rounded to `half`, and
  0.5, the one tie among the `half`s, as 128. Each `RGB8_420_2P` chroma code is Metal's own rule,
  worked in the store's draw on every device (`StoreRgb84202pChroma`): each of its 2 x 2 group's
  four channels, clamped, rounded to its code, and the four codes' sum rounded half up, so the
  device converts an exact code; that rule alone, of nine, fits the 64 means of the conformance case
  `ycbcr-plane-targets-420-sweep` (an M3 Max, macOS 27.0.1), and the clamp before it is the case
  `ycbcr-plane-targets-420-clamp`'s. What stays the device's there is a blended texel's `half`. A
  device whose blending rounds its result into the `half` otherwise than to nearest even, whose
  conversion to the code is not to nearest, or that stores 127 at 0.5 (the RTX 3090, NVIDIA
  620.70.06), may store a code one apart from Metal's. Also a render pass's store of a
  `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P` or
  `YCBCR10_444_2P` attachment, or of an `_sRGB` twin of one, by an action other than `DontCare` (the
  runtime's `RenderPassDescriptor::precision_notes`): the store's kernel works each texel's
  codes by Metal's rule in integers (`OwnKernel::YCbCrStore`) and writes each to its plane's
  normalized storage view as a `float`, an 8-bit code over 255 or a 10-bit code's 16-bit word over
  65535. The code the plane stores is the device's rounding of that value to the plane's code, which
  Vulkan lets be either code nearest the value times the format's largest code
  (`convertFloatToUint`), and that product is seldom an integer in `f32`. The device test
  `every_device_stores_metal_s_codes_of_a_converted_pass_into_its_planes` found Metal's codes, with
  every 8-bit code of `YCBCR8_444_2P` and every 10-bit word of `YCBCR10_420_2P` round-tripped, on
  lavapipe (LLVM 23.1.7), the RX 7900 XTX (RADV, Mesa 26.3.2) and the RTX 5080 Laptop GPU (NVIDIA
  615.71.09). Elsewhere Metal rounds a value written to a half-float channel toward zero and encodes
  sRGB through its twelve-bit table, and ANV, RADV and lavapipe encode it by their own
  approximations. A function's write of a `YCBCR8_444_2P` texture, or its `_sRGB` twin, held as its planes
  (`StorageImageClass::Planes`) works its codes by that same rule from the written value and stores
  them the same way, and one of an `RGB8_444_2P` texture stores the code the device takes each
  channel to. The RTX 5080 Laptop GPU's codes were read against an Apple M3 Max's under macOS
  27.0.1 over every code's exact value and every tie with two `f32` steps either side, in
  `BGRA8Unorm` and `RGBA8Unorm`, a draw of an indirect command buffer's as a plain draw. A NaN
  stores as its conversion makes it (Metal stores a normalized channel's as 0, a blended snorm
  channel's as the code of -1.0). A 32-bit float attachment that blends stores the device's blend
  arithmetic (NVIDIA's 615.71.09 one `f32` ulp from Metal's in some source-over sums, a NaN as
  `0x7fffffff` where Metal stores `0x7fc00000`). A normalized channel of a storage texture's write
  is on Metal the exact product rounded with a tie away from zero, a 1-bit channel 1 only above one
  half. A blend into a packed 16-bit unorm attachment (`B5G6R5Unorm`, `A1BGR5Unorm`, `ABGR4Unorm`,
  `BGR5A1Unorm`) reads the codes the device's attachment holds, where Metal's tile memory holds the
  pass's clear and each earlier blend's result finer than those codes until the store (an Apple M3
  Max under macOS 27.0.1: in a pass that clears and blends, and over two blends in one pass, every
  channel where the two readings store different codes stored the finer one's, `half` precision
  fitting all of them, single-sampled and 4x alike; a pass that loads what an earlier pass stored
  blends against the codes), so it may store a code one apart. So does the blend the function
  computes into such an attachment the device renders through its word view
  (`metal::format::WordAttachment`), which under fast math also sums a few states otherwise than
  Metal (3,527 of 94,732,288 channels measured a code apart, none further). `RGBA8Unorm` and
  `RGB10A2Unorm` hold their codes there, as the device does. A plain color fill
  (`fillTexture…color:` without `pixelFormat:`) that the device's clear writes records it too:
  Metal's fill rounds a normalized tie half up and takes the sRGB code whose decoded value is
  nearest.
- `metal2vulkan-degrade-device-interpolation` (precision). `PrecisionNote::DeviceInterpolation`: A
  fragment function reads a varying the device interpolates (`center_perspective`, `centroid`,
  `sample` or `no_perspective`, not `flat`), on every device. Vulkan states no precision for
  interpolation, and RADV, ANV, lavapipe and NVIDIA's driver each round
  most interpolated lanes otherwise than Metal, up to about `1.5e-4` apart (`3e-4` on lavapipe) on
  the probes. RADV's read of a perspective input at a sample or an offset is further off, and
  records `extrapolated-interpolation`. The probes are a perspective triangle list, texcoords over a
  full-screen quad and a colour whose `w` varies: 31% to 45% of the lanes were Metal's bit for bit.
  Interpolating each varying in the shader by Metal's formula is not built: the formula is not
  known.
- `metal2vulkan-degrade-device-interpolation-offset` (precision).
  `PrecisionNote::DeviceInterpolationOffset`: A fragment function reads an `interpolant` through
  `interpolate_at_offset`, which Metal evaluates at the offset as given from the pixel's upper-left
  corner, at any distance and on no grid (an Apple M3 Max, macOS 27.0.1: 0.999 read at 0.999, `1e9`
  extrapolated, a NaN or infinite offset NaN). The device reads at the offset moved to its origin,
  the pixel center, and clamped to its `[minInterpolationOffset,
  maxInterpolationOffset]`, which Vulkan requires, a NaN to the minimum, and rounds it to its
  `subPixelInterpolationOffsetBits` (at least sixteenths): on a device that reads the offset from
  the pixel's center, as GLSL.std.450 states, the read lies within half a step of Metal's within the
  range, and past it at the range's nearer end. Metal was read at every step of a 1/512-pixel sweep,
  each a step of its own.
- `metal2vulkan-degrade-extrapolated-interpolation` (precision).
  `PrecisionNote::ExtrapolatedInterpolation`: A fragment function reads a perspective input at a
  sample or an offset (`interpolate_at_sample`, `interpolate_at_offset`, or a sample-qualified
  varying a function looping over its covered samples reads at each pass's sample), recorded on
  every device: a device may answer such a read with the value at the pixel center extrapolated
  along the quad's coarse derivatives, as RADV does, where Metal
  interpolates in perspective at the location itself. The answer is first-order, off by the
  value's curvature across the distance, which grows with the triangle's spread of clip `w`: on a
  triangle of `w` 1, 2 and 4 over a 6x6 target, up to about 1.0 in a lane whose vertices hand 3,
  -2 and 0.5 (the Radeon 780M, Mesa 26.2.6). A no-perspective input is exact there and records
  nothing. It is the device's own interpolation, which Vulkan states no precision for.
- `metal2vulkan-degrade-quads-split-by-clipping` (precision). `PrecisionNote::QuadsSplitByClipping`:
  A fragment function runs a quad or simdgroup operation, recorded on every device: a device may
  shade a triangle it clips as several triangles, and then a quad a seam between the pieces crosses
  runs once per piece, each run with the other piece's pixels as helper invocations, so a helper
  query in either run names the other piece's covered pixels as helpers, where Metal's quad,
  shaded once, names none. Metal permits a partly occupied quad, so the device's answer is one
  Metal's API allows. No Vulkan query tells such a device apart, and no Vulkan mechanism keeps the
  clipped triangle one primitive (a guard band emulated by scaling the viewport is exact only within
  the viewport limits).
- `metal2vulkan-degrade-fragment-simdgroup-grouping` (precision).
  `PrecisionNote::FragmentSimdgroupGrouping`: A fragment function runs a simdgroup operation (a
  reduction, scan, vote, ballot, shuffle, broadcast or AGX multiply-add) or reads its
  `[[thread_index_in_simdgroup]]`, or discards, asks `quad_is_helper_thread` or
  `simd_is_helper_thread` and runs a quad operation, on every device. A
  simdgroup operation runs over the pixels the device's rasterizer packs into a subgroup, so a sum,
  a ballot or a shuffle combines other pixels than on an Apple GPU, whose packing is measured, and
  the lane is the pixel's place in the device's subgroup, or in its aligned 32 lanes where the
  subgroup holds 64 or 128 (each such run of 32 lanes is one simdgroup, as
  `[[threads_per_simdgroup]]`'s 32 says). An Apple GPU also shades some quads of a
  function that discards as several partial quads from the function's start, each run holding the
  quad's other covered pixels as helpers, where the device shades them as one quad: a ballot of the
  helper query names covered pixels as helpers on the M3 Max (3 of the 16 quads of an 8x8 target, 2
  to 4 of the 12 of a 7x5 one, under the full-screen triangle with every third pixel discarded) and
  none on the device. A device whose fragment subgroup holds fewer than 32 lanes runs it as a
  partly occupied simdgroup, its upper lanes inactive: a fill from past the subgroup reads an
  inactive lane, which Metal leaves undefined (MSL 4.1 section 6.10.2: a thread needs to only read
  data from another active thread in the SIMD-group), and the device reads the calling lane in its
  place. Where the subgroup holds fewer than two quads, the device combines the one quad's pixels
  alone, so a reduction ahead of a `discard_fragment` counts no quad the discard
  drops, where an Apple GPU's simdgroup counts the dropped quads of its 8x4 pixel block; the
  device states one fragment subgroup size, so no required size widens it, and no exact form
  exists there. Metal does not fix which pixels share a simdgroup, nor which quads it splits.
  Elsewhere a quad is the same 2x2 pixels on every device, and a helper computes what its covered
  pixel would, so no other quad operation tells the runs apart. Measured on arm64 lavapipe, whose
  fragment stage states one subgroup size, 4: thirteen discard shapes all answer the survivors,
  where Metal's answer counts the dropped quads in four of them.
- `metal2vulkan-degrade-vertex-simdgroup-grouping` (precision).
  `PrecisionNote::VertexSimdgroupGrouping`: A vertex function, a post-tessellation
  one included, runs a simdgroup or quad operation (a reduction, scan, vote, ballot, shuffle,
  broadcast or AGX multiply-add), on every device.
  Metal's shading language defines its SIMD-group and quad-group functions for kernel and
  fragment functions (MSL 4.1 sections 6.10.2 and 6.10.3); in a vertex function the groups are the
  device's own. The operation runs over the vertices the device packs into a subgroup, in its
  lane order, so a sum, a vote or a shuffle can combine other vertices than on the M3 Max, whose
  answers group 32 consecutive vertices. Vulkan neither fills a vertex subgroup nor fixes which
  vertices share one: an Iris Xe (Mesa 26.2.6) whose vertex subgroup size is 32 runs 8 of 64
  points in each, the even or the odd vertices of a run of 16.
- `metal2vulkan-degrade-blended-write-rounding` (precision). `PrecisionNote::BlendedWriteRounding`:
  A fragment function writes a float to a half-float color channel of a render pipeline under
  `TextureWriteRoundingMode::NearestEven` that blends with factors other than one and zero
  (`ChannelWrite::BlendedNearestEven`): Metal rounds the blend's result to nearest even, and the
  device's blend converts it by its own rounding (MoltenVK's toward zero), so a blended value off
  the half grid may store the neighbouring half; under a constant factor Metal's result is neither
  rule's on 2,376 of 580,508 `RGBA16Float` channels near the half denormals. The note is the render
  pipeline's: link records it in the fragment stage's notes (`StageModule::precision_notes`), and
  the fragment function's own `CompiledFunction` does not list it. The exact path, the blend in the
  function over an ordered input attachment, is not built.
- `metal2vulkan-degrade-coverage-reads-rounded-alpha` (precision).
  `PrecisionNote::CoverageReadsRoundedAlpha`: A render pipeline covers by alpha
  (`alphaToCoverageEnabled`) under `TextureWriteRoundingMode::NearestEven`, and its fragment
  function writes a `float` alpha to a half-float attachment 0 that stores it as written: Metal
  stores the alpha rounded to the nearest-even half and reads the coverage from the alpha before
  rounding, which no device separates, so the function rounds the alpha and the coverage reads the
  rounded one. The stored alpha is Metal's; a fragment whose alpha lies within half a `half` step
  of a coverage threshold may cover one sample more or fewer (2 of 16,384 alphas on an Apple M3
  Max). Which samples an alpha covers is the device's own (`device-alpha-coverage`). Metal's order
  was read from the coverage of 16,384 alphas on the M3 Max, the same under either mode, and the 2
  that differ lie just past the midpoint between two halves. The exact path, Metal's coverage
  computed in the function, needs Metal's coverage pattern on a device that covers as Metal does.
- `metal2vulkan-degrade-device-alpha-coverage` (precision). `PrecisionNote::DeviceAlphaCoverage`: A
  render pipeline covers by alpha (`alphaToCoverageEnabled`, over a four-component float first
  output at attachment 0), on every device. The device converts the alpha to its coverage mask by
  its own algorithm, which Vulkan does not specify ("It is intended that the number of 1's in this
  value be proportional to the alpha value", and "The algorithm may be different at different
  framebuffer coordinates"). Metal, measured over 639 alphas a sample count on an Apple M3 Max under
  macOS 27.0.1, covers a pixel at one sample above an alpha of 1/2, and at two and four samples
  `ceil(alpha * n - t)` samples, `t` a 2x2 ordered dither of the pixel's window coordinates (1/8,
  5/8; 7/8, 3/8), either count within an `f32` ulp of a threshold. Metal's rule is the GPU's own: an
  AMD Radeon Pro 5300M under macOS 26.7.1 covers a pixel at one sample at an alpha of 1/2 or above,
  and at two, four and eight samples `floor(alpha * n + 1 - t)` samples (1/8, 3/8; 5/8, 3/8);
  on both, every pixel covers `floor(alpha * n)` or `ceil(alpha * n)`. Recorded bound, pixel by
  pixel against Metal's reading: on lavapipe (Mesa 26.0.8, arm64) every pixel covers `floor(alpha *
  n)` or `ceil(alpha * n)` samples, so within one sample of Metal's and Metal's where `alpha * n` is
  an integer; at one sample, where lavapipe dithers too, a whole fragment is stored or dropped where
  its alpha lies between its own threshold and 1/2 (2,560 of the sweep's 10,224 pixels); at four
  samples a pixel is one sample apart only within an `f32` ulp of a threshold (96 of 10,224). An
  NVIDIA RTX 5080 Laptop GPU stores a fragment of alpha 1/2 at one sample, where Metal drops it;
  every other device and count is unmeasured. At eight samples: the 5300M is measured (above); the
  M3 Max renders no eight samples, so it has no answer there; no device the runtime runs on is
  measured. The RTX 5080 Laptop GPU's row (NVIDIA 615.71.09) is the conformance case
  `a2c-on-1-alpha-50`.
- `metal2vulkan-degrade-rotated-blend-rounding` (precision). `PrecisionNote::RotatedBlendRounding`:
  A fragment function writes an attachment held with its channels rotated (`ARGB8Unorm`) whose blend
  is not exact by construction (`ColorForm::Rotated::inexact`): every blend but a minimum, a
  maximum, and one whose Vulkan factors are all `ZERO` or `ONE`. A blend may compute a factor pair
  apart in its color and alpha arithmetic, as Apple's does, and the rotation moves Metal's blue into
  the image's alpha and Metal's alpha into its red, so a channel may store one code apart from
  Metal's. Over 440 swept blend states on an M4, up to 1,767 of 65,536 tie-heavy texels did. No
  query states how a device's blend rounds. A blend by a source channel no Vulkan factor reaches
  takes a second output of the function at color 0 of a function that writes no other attachment;
  elsewhere the function computes it in `float` (`HeldColor::blend`, `DeviceArithmetic`) over its
  read of the attachment, through the feedback loop or in rasterization order.
- `metal2vulkan-degrade-extended-range-blend` (precision). `PrecisionNote::ExtendedRangeBlend`: A
  fragment function blends an XR color attachment by more than storing its source as it is
  (`ColorForm::Unorm`). The shader blends linear values in `float` for
  `BGR10_XR_sRGB` and `BGRA10_XR_sRGB`, for a linear XR blend that would need a second output on a device without
  `dualSrcBlend`, at an attachment other than 0 or beside another written one, and for equations on
  either linear target or of `RGB10A8_2P_XR10`'s color outside Vulkan's blend of codes. It clamps
  the source and destination colors to `[-0.7529, 1.2510]` and alpha to `[0, 1]` and encodes the
  result at each draw. A `BGRA10_XR` store writes whole codes with six low bits zero. A destination
  read decodes the quantized codes (`ExtendedRangeFetch`) and carries the usual fetch ordering note
  where applicable. On `BGR10_XR_sRGB` Metal rounds the decoded destination to its table's step (`1
  / 8192`) and then to `half`, ties away from zero, a factor of one minus the source's alpha to
  `half`, and the sum to `half`, which together give every texel an Apple M3 Max recorded; the
  shader rounds the destination alone, to `half` by the device's narrowing. Of the 8,192 texels of
  the conformance cases `xr-blend-bgr10xr-srgb-add` and `-premul`, 584 and 713 differ on lavapipe,
  the AMD and Intel GPUs and KosmicKrisp, the largest differences 3 and 4 codes of red, and 682 and
  741 on the NVIDIA GPUs. Overlapping fragments in a draw can see different results without ordered
  attachment reads. Otherwise on `BGR10_XR` and `BGRA10_XR`, and on `RGB10A8_2P_XR10`, the device
  blends the image's UNORM codes, with a source term the function corrects so the blend
  is Metal's blend of the values, in its own precision, and rounds the result to the field at every
  draw, where Metal blends `half` values and its tile keeps them through the pass;
  `RGB10A8_2P_XR10`'s alpha plane blends its byte so, uncorrected, rounded to the byte at every
  draw. Where the source term lies in the
  code range, a channel stores Metal's code or one beside it a draw: of 40,000 random single draws
  a blend, on `BGR10_XR`, straight alpha-over stored a code one from Metal's on 2,169 channels,
  destination-in on 1,296 and destination-out on 1,595; a `BGRA10_XR` field's six low bits, which
  Metal writes as zero and reads past, hold the blend's fraction of a code on about 98% of its
  channels. A destination code Metal's blend reads clamped (a color code 1023, an alpha code
  outside 384 to 894) is read as it is. Either way the function clamps its source by `NClamp`, which
  takes a NaN to the lower bound, as Metal's blend does (a colour channel to code 0's value, alpha
  to 0). But Vulkan assumes that no operand of `NClamp` is a NaN, in an entry that declares
  `SignedZeroInfNanPreserve` too ("Precision and Operation of SPIR-V Instructions" lists the
  operations the mode reaches, and it is none of them), so a NaN channel, and each channel a NaN
  alpha weighs, may store any code.
- `metal2vulkan-degrade-extended-range-blend-window` (precision).
  `PrecisionNote::ExtendedRangeBlendWindow`: A `BGR10_XR`, `BGRA10_XR` or `RGB10A8_2P_XR10` color
  attachment's blend (`RGB10A8_2P_XR10`'s color plane's) whose corrected source term can leave
  `[0, 1]` for a source in Metal's range, or whose
  destination factor Vulkan reads from a second output where Metal's value of it can leave
  `[0, 1]`, decided from the blend's factors and operations at the corners of the source's range,
  or that fades by the blend color's own channels from Vulkan's blend constants, which Vulkan clamps
  to `[0, 1]` too, where Metal clamps them to the values of codes 0 and 1022 (its alpha to `[0, 1]`,
  so a fade by that carries no such note). A color inside `[0, 1]` fades to Metal's code or one
  beside it; one outside it stores a code up to 439 from Metal's (the same model, over constants
  across Metal's range). For the first two,
  Vulkan clamps both to `[0, 1]`, so a source outside the window stores a code up to 770 from
  Metal's, under `OneMinusSourceAlpha` and `SourceColor`, subtracted, into `BGR10_XR`, the worst
  blend the note covers (a model of both blends' stores over a grid of sources and destination
  codes). An addition of one and one with a negative source, and premultiplied source-over with a
  source below `-0.7529` times its alpha, are outside it: on the conformance suite's random sources,
  12,450 of 32,768 `BGRA10_XR` channels and 8,421 of 24,576 `BGR10_XR` ones under the addition, and
  4,724 of 32,768 and 4,233 of 24,576 under premultiplied source-over, lie more than 32 codes from
  Metal's, up to 386 (a model of the blend whose count of differing elements is lavapipe's replay's
  to within 11 of 32,768; the conformance ledger's rows). Straight alpha-over, a
  source factor of zero, a minimum and a maximum hold by construction, and premultiplied
  source-over of a premultiplied extended-range source stays inside the window. An
  `RGB10A8_2P_XR10` multiply (`DestinationColor` and `Zero`, added) is outside it for a mask outside
  `[0, 1]`: the color output carries the mask's complement, which Vulkan clamps to `[0, 1]`, where
  Metal clamps the mask to the values of codes 0 and 1022, `[-0.7529, 1.2510]`, so a result lies up
  to 384 codes from Metal's; a mask inside `[0, 1]` stores Metal's code or one beside it (the
  conformance cases `xr-multiply-planes-*`, an Apple M3 Max, macOS 27.0.1).
- `metal2vulkan-degrade-extended-range-documented-padding` (precision).
  `PrecisionNote::ExtendedRangeDocumentedPadding`: A `BGR10_XR` color attachment's blend whose
  destination factor is the source's alpha or one minus it, added or subtracted (premultiplied and
  straight source-over among them), on every device, whatever the write mask. Vulkan reads that
  alpha from the first output's alpha lane, and the blend's alpha factors of zero write the format's
  two top bits as zeros wherever the mask holds a color channel. Apple's documentation page for
  `MTLPixelFormat.bgr10_xr` says "Bits 30 and 31 are padding, and their value is `0`." Metal's store
  on an Apple M3 Max (macOS 27.0.1) writes them as ones under this blend too, under every color
  mask, full or partial: 8,192 of 8,192 words in the conformance case `xr-blend-bgr10xr-premul` (the
  full mask) and in each of the cases `xr-masked-bgr10xr-raw-*` (red, red and alpha, and red, green
  and blue under source-over; red unblended), over destination words whose top bits held every value
  from 0 to 3. Every other store of the format here writes ones. No read of the format sees the two
  bits; the texture's bytes (`getBytes:`, a copy into a buffer) hold 0 there where that device's
  hold 3.
- `metal2vulkan-degrade-thread-pointer-bits` (precision). `PrecisionNote::ThreadPointerBits`: A thread
  pointer converted to an integer that the kernel stores or computes on, on every device. The integer
  is the pointer's offset in the thread's own memory, where Metal's is an address of its own. A
  pointer made again from the integer points where the first did, equal pointers give equal
  integers, two pointers into one object differ by their distance in bytes, an object's alignment
  divides its integer, and a null pointer's is 0, as Metal's (the conformance cases
  `kernel-words-pooled-spill` and `kernel-words-thread-pointer-bits`, an Apple M3 Max, macOS
  27.0.1); the number itself is not Metal's.
  Only an address in the thread's own memory has such an integer: a pointer made from any other one
  reads zeros or the thread's own variables, and stores to no other memory.
  A pointer to threadgroup memory that a kernel stores in threadgroup, device or constant memory is
  there the same kind of integer, its offset in the threadgroup's memory, which every thread of the
  threadgroup loads as the pointer it was (the conformance case
  `fixture-forms-threadgroup-pointers`).
- `metal2vulkan-degrade-extended-range-fetch` (precision). `PrecisionNote::ExtendedRangeFetch`: A
  fragment function reads a color input or shader blend destination of a
  `BGR10_XR`, `BGRA10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR_sRGB` or
  `RGB10A8_2P_XR10` color attachment, or a color input or a blend's destination of a padded 10-bit
  one (`R10Unorm_X6`, `RG10Unorm_X12`, their `_sRGB` twins and `RGB10A2Unorm_sRGB`). Of a padded one Metal's tile holds
  the `half` each draw or clear of the pass wrote, unclamped, and the read decodes the code stored
  of it: after a load it is Metal's for every code, after a draw or a clear a channel written
  inside `[0, 1]` reads within half a code (`1 / 2046`) of Metal's, and one written outside it reads
  `0` or `1` where Metal reads what was written (the conformance suite's `padded-fetch-*`). The rest
  of this entry is of the others. For an `_sRGB` one the device also computes the signed
  sRGB transfer (`PrecisionNote::DevicePackConversion`), whose value is clamped to
  `[-0.7529, 1.2510]`. The measurements below cover linear XR.
  The read decodes the code the attachment's image holds and rounds its value to
  `half`; an `RGB10A8_2P_XR10` read's alpha is its alpha plane's byte over 255, rounded to `half`.
  Metal's tile holds, through the render pass, the `half` each draw or clear wrote, its color
  clamped to the halves of codes 0 and 1022 and its alpha to `[0, 1]`, and rounds it to a code
  (and a byte) only at the store. So a function that reads and rewrites the attachment many times
  in one pass rounds to a code at each draw, where Metal rounds once at the store. Measured on an
  Apple M3 Max (macOS 27.0.1; the conformance suite's `xr-fetch-*`, 32,768 lanes a case): after a
  load the read is Metal's for every code; after one draw or clear of the same pass a channel
  reads within half a code (`1 / 1020`) of Metal's, and an `RGB10A8_2P_XR10` alpha within `1 /
  510 + 2^-11` (half a byte step and the roundings to `half`; 0.00244 the largest of the
  `xr-fetch-planes` draws' 8,192 alphas, and a clear's alpha reads Metal's), a value outside the
  codes' range reads Metal's clamp, a NaN color channel reads 0 where Metal reads code 0's value
  (`-0.7529`), and a negative zero reads `+0`. The conformance ledger's rows hold each venue's
  count of differing elements.
- `metal2vulkan-degrade-plane-sample-conversion` (precision).
  `PrecisionNote::PlaneSampleConversion`: A sample of a texture held as its planes
  (`YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P`,
  `YCBCR10_444_2P`, `RGB8_420_2P`, `RGB8_444_2P`, `RGB10_420_2P`, made with
  `Buffer::new_ycbcr_texture`) through a sampler that may filter
  linearly is the device's bilinear sample of its luma plane and of its chroma plane by the
  program's sampler (a texel offset moves both planes' coordinate by as many luma texels), the
  sampled codes converted by the surface's range and matrix in `f32` with nothing rounded, or for
  an `RGB*_2P` format taken as they are, an `RGB10_420_2P` one's 16-bit words scaled by
  `65535 / (64 · 1023)` and held to at most 1 (their low six bits, which Metal's texels do not
  read, are filtered with the rest). Metal filters its own texels: a 4:2:0 texel's chroma is the
  `9 / 3 / 3 / 1` filter of the four nearest chroma texels, a 4:2:2 texel's the `3 / 1` filter of
  its row's two nearest, and a converted texel lies on the grid
  of `1 / 2048`, clamped to `[0, 1]`, before the filter. The addressing is each format's own, as Metal's on an Apple M3 Max under every
  mode (`RGB8_420_2P` and `RGB10_420_2P` clamp to their edge under every mode, `RGB8_444_2P`
  under a border mode, `YCBCR8_444_2P` takes every mode, its border texel the border colour with
  alpha 1, and `YCBCR8_420_2P` and `YCBCR10_420_2P` take both border modes so and clamp to the edge under every
  other mode, both mirror modes among them; `YCBCR10_444_2P` is addressed as `YCBCR8_444_2P`, and
  `YCBCR8_422_2P` and `YCBCR10_422_2P` as `YCBCR8_420_2P`, on both axes though their chroma plane
  halves the width alone, as our own probe found on an Apple M4 and an M3 Max), and a nearest
  sample, a read inside the texture and a pixel fetch are Metal's texel exactly and record nothing
  (section 10 states a read outside). The bound is the largest difference from Metal's sample,
  recorded on an Apple M3 Max, over 12 x 6 texels of noise codes (the conformance suite's
  `ycbcr-plane-samples-*`) under edge, border and repeat addressing, on lavapipe, the RX 7900 XTX,
  RX 550 and 780M, the Iris Xe, the RTX 3090, 2080 and 5080, and KosmicKrisp on the M3:
  `RGB8_420_2P` 0.158 on each, where the device filters the half-size chroma plane on its own grid;
  `RGB8_444_2P` 0.0037 on lavapipe, 0.0015 on the NVIDIA cards, 0.00012 on the AMD cards and the
  Iris Xe, and none on KosmicKrisp; `YCBCR8_444_2P` 0.332 on each, where a neighbouring texel
  converts outside `[0, 1]`. Over a smooth gradient (`ycbcr-plane-samples-gradient`, a few codes a
  texel) the largest difference on the cards and KosmicKrisp is 0.0074 for `RGB8_420_2P`, 0.00013
  for `RGB8_444_2P` and 0.021 for `YCBCR8_444_2P` (on lavapipe 0.0083, 0.0027 and 0.0225). The
  mirror modes (the cases' `mirror` and `mirror-edge`, over the noise codes) are recorded on each of
  those venues but the Iris Xe, and each format's bound in this entry holds under them on each venue
  that records them: a 4:2:0 format's `mirror` and `mirror-edge` samples, which Metal answers alike,
  differ from Metal's in as many values as each other on each venue, and `RGB8_444_2P`'s mirror
  samples are Metal's on KosmicKrisp. At a texel's centre a linear sample is within one code, or
  `1.022 / 2048`, of Metal's for those three formats. `YCBCR8_420_2P`'s bound is recorded by surface
  on lavapipe, the RX 7900 XTX, RX 550 and 780M, the RTX 3090, 2080 and 5080, and KosmicKrisp on the
  M3, each over 12 x 6 texels of noise codes under edge, border, repeat and mirror addressing and
  over a smooth gradient: video range and BT.601 (a `420v` surface, `ycbcr-plane-samples-420v-*`) up
  to 0.2908 on the AMD cards, 0.2911 on KosmicKrisp, 0.2915 on lavapipe and 0.2927 on the NVIDIA
  cards, over the gradient up to 0.0250 on the cards and KosmicKrisp and 0.0291 on lavapipe; full
  range and BT.601 (a `420f` surface, `ycbcr-plane-samples-420f-*`) up to 0.2258 on KosmicKrisp,
  0.2260 on the AMD cards, 0.2273 on the NVIDIA cards and 0.2288 on lavapipe, over the gradient up
  to 0.0210 on the cards and KosmicKrisp and 0.0209 on lavapipe. Its nearest samples and reads are
  Metal's on each of them. `YCBCR10_420_2P`'s bound depends on the surface's range and matrix, which
  decide the texels whose conversion clamps. Three are recorded, the first two each over 12 x 6
  texels of 10-bit noise codes under edge, border and repeat addressing and over a smooth gradient (a
  few codes a texel), where the device filters the half-size chroma plane on its own grid. Full range
  and BT.601
  (an `xf20` surface with no matrix attached, `ycbcr-plane-samples-xf20-*`): up to 0.2735 on the RX
  7900 XTX, RX 550 and 780M, the Iris Xe, the RTX 3090, 2080 and 5080 and KosmicKrisp on the M3, and
  0.2732 on lavapipe; over the gradient up to 0.0211 on each. Video range and BT.2020 (an `x420`
  surface whose `IOSurfaceYCbCrMatrix` is `ITU_R_2020`, `ycbcr-plane-samples-x420-*`): up to 0.3320
  on lavapipe, the RX 7900 XTX, RX 550 and 780M, the Iris Xe, the RTX 3090, 2080 and 5080 and
  KosmicKrisp on the M3; over the gradient up to 0.0248 on each. Video range and BT.601 (an `x420`
  surface with no matrix attached) is recorded over 12 x 6 texels of 10-bit noise codes (the
  `ycbcr-gathers-*` cases) and over the 34,816 samples of each `ycbcr-minify-band-*` case: up to
  0.3867 and 0.4053 on the RTX 2080 and 5080, 0.3858 and 0.4053 on the RX 7900 XTX, RX 550 and 780M
  and the Iris Xe, and 0.3826 and 0.4053 on lavapipe. The `ycbcr-gathers-*` cases' texels of a
  `420v` surface differ by up to 0.3131 on the RTX 2080 and 5080, 0.3145 on the AMD cards and the
  Iris Xe and 0.3184 on lavapipe. No other range and matrix is recorded (video range with BT.709,
  full range with BT.709 or BT.2020): the cause is the same, and the size is not known.
  `YCBCR8_422_2P`'s, `YCBCR10_422_2P`'s and `YCBCR10_444_2P`'s are recorded over surfaces of noise
  codes of 7 x 5 to 13 x 6 texels, odd widths and heights among them (`ycbcr-layouts-*`: `422v`,
  `x422`, `xf22`, `x444` and `xf44`, under BT.601, BT.709 and BT.2020), by a kernel and a draw under
  edge addressing, and three of them past their edges under every other mode: up to 0.3511 on the
  RX 7900 XTX, RX 550 and 780M and the Iris Xe, 0.3500 on lavapipe and 0.3497 on the RTX 2080; their
  nearest samples, gathers and reads are Metal's on each of them.
  `RGB10_420_2P`'s bound over 12 x 6 texels of 10-bit noise codes
  under edge, border and mirror addressing (an `x420` surface, `ycbcr-plane-samples-x420-codes-*`)
  is up to 0.1424 on the RTX 2080 and 5080, 0.1418 on the RX 7900 XTX, RX 550 and 780M, the Iris
  Xe and KosmicKrisp on the M3, and 0.1408 on lavapipe; its nearest samples, gathers and reads are
  Metal's on each of them. Over odd widths and heights, 3 x 5 to 13 x 7 texels of noise codes under
  every address mode (`ycbcr-odd-sizes-*`), a linear sample differs by up to 0.3228 for
  `YCBCR8_420_2P`, 0.3741 for `YCBCR10_420_2P`, 0.3634 for `YCBCR8_422_2P`, 0.3439 for
  `YCBCR10_422_2P`, 0.1116 for `RGB8_420_2P` and 0.1507 for `RGB10_420_2P` on the RTX 2080, the
  Radeon 780M and lavapipe; nearest samples and gathers are Metal's there too. A linear sample of an
  `_sRGB` twin (of any of the six converted formats
  above) samples no plane: the shader mixes the four texels
  Metal reads there, each through the sRGB curve, by the coordinate's fractions in `f32`, where
  Metal mixes the same four by fractions to the nearest 256th and rounds to `1 / 8192`. The bound is
  `1 / 256 + 1 / 16384`, 0.00397 of a channel, by that arithmetic: a decoded texel lies in `[0, 1]`,
  so each fraction moves the mix by at most what it is off by, half a 256th on each axis, and the
  rounding by half a step. At the cases' positions, a third of a texel apart
  (`ycbcr-plane-samples-srgb-*`), the most it can be is 0.0018, and KosmicKrisp on the M3 reaches
  0.00179. A nearest sample of a twin is Metal's texel exactly as a `float`; as a `half`, a texel
  midway between two of them is rounded the device's way, where an M3 Max rounds it up: one step
  of a `half`, at most `1 / 2048` (`texture-routes-planes-*`). The conformance ledger holds each
  venue's differences.
- `metal2vulkan-degrade-linked-sampler-numbering` (precision).
  `PrecisionNote::LinkedSamplerNumbering`: The sampler resource IDs a pipeline state takes for the
  constexpr samplers of the visible functions its stage links may be other than Metal's: two or more
  linked functions bring constexpr samplers, which Metal numbers in an order the pipeline's inputs
  do not decide; or a function a table can hold that linking did not import could not be planned, so
  its samplers are not known; or a dynamic library's symbol, a binary function or a function-pointer
  group's function brings them, whose numbering is not measured. Metal's order differed between two
  M4s for the same program. The state numbers them in linking's order. Only the IDs of sampler
  states made while such a state lives can differ; no shader value does.
- `metal2vulkan-degrade-argument-pixel-sampler-scaling` (precision).
  `PrecisionNote::ArgumentPixelSamplerScaling`: A sample, gather or comparison through an argument
  buffer's sampler whose word the specialized module cannot read may hand the device a pixel
  coordinate scaled by the texture's size, where the sampler states pixel coordinates, with
  `pixel-sampler-scaling`'s bound. A sample through a state of nearest filters, one level and no
  anisotropy hands the device its texel's centre instead, where the device reads exactly Metal's
  texel but at a negative subnormal coordinate, whose `floor` is the device's
  (`device-denormals`' reading, which this note records for such a sampler). It is a note of its own
  because only the bound states decide whether an access takes it; `metal2vulkan-runtime` records it
  at the state's creation.
- `metal2vulkan-degrade-half-output-precision` (precision). `PrecisionNote::HalfOutputPrecision`: A
  fragment function returns a `half` color output (a scalar or vector of AIR's `half`) to an
  attachment the pipeline has, and either its module is compiled without fast math
  (`air.compile.fast_math_disable`) and that attachment blends, factors one and zero included, with
  some channel written (`StageIo::half_blend_colors`, which the pipeline's stage reads), or its
  module names no math mode (under fast math the pipeline's stage records
  `PrecisionNote::HalfOutputFastMathBlend` instead); or, in any math mode, the attachment is an
  `RGB9E5Float` word attachment and the output's `half` reaches a conversion of a `float` the
  module does not hold unrounded (through a phi, a select, a lane's move, or a conversion read
  elsewhere too). Metal's `RGB9E5Float` store rounds each mantissa half up from the `float` the
  `half` was converted from; the word of the `half` is one code apart in a channel whose `float`
  lies within half a `half` step of a tie of its mantissa (at the largest channel's tie of 511.5,
  the exponent and every mantissa). A conversion that nothing but the output reads is held as its
  `float`, and its word is Metal's. Without fast math Metal stores the `half` the function returns
  (a `half4` output and a `float4` of its `half` store alike under every blend and format but
  `RGB9E5Float`), so an unblended attachment stores Metal's value and records nothing. For a module
  naming no math mode Metal may hand the output's last operation to the attachment at `float`
  precision, as it does under fast math: on an Apple M4 (macOS 27.0.1) a `half` product reaches the
  blend unrounded, the blend's result alone rounded to the format (`h(s·t + d)`, where the function
  here rounds the output to `half` first, `h(h(s·t) + d)`; an exact fit of every channel of a 64x48
  and a 61x37 probe). Without fast math Metal blends a `half` output into a 16-bit float attachment
  in `half` arithmetic: the output's `half`, each factor, each product and the sum rounded to `half`
  to nearest even (every channel of 78 blended draws, 13 blends into `R16Float`, `RG16Float` and
  `RGBA16Float` over two sweeps, on an M3 Max under macOS 26.7), and into a 32-bit float one as a
  multiply-add of the `half` in `float`, each product rounded. A device whose blend is its own adds
  in `float` and rounds the sum once, so a blended channel may differ by at most 2.5 units in the
  last place of a `half` at the largest operand's magnitude (the source, the destination, a factor,
  or the two products' magnitudes summed) on NVIDIA, for the blend color and one minus it, and two
  on RADV, ANV and lavapipe, absolute, for a 16-bit float attachment; by two units in the last place
  of a `float` there (one on NVIDIA) for a 32-bit float one (an RTX 3090 and an RTX 5080 Laptop GPU
  on NVIDIA's 615.71.09, a Radeon 780M on RADV, an Iris Xe of RPL-P on ANV and lavapipe, Mesa
  26.2.4, the 14 blends Metal measured over the two sweeps); and by 1 or 2 codes of an 8-bit or
  extended-range format. A `float` color output of a module compiled without fast math to a 16-bit
  float attachment that blends by one and zero, added, for color and alpha
  (`StageIo::float_blend_colors`) records it too: Metal's blend keeps a zero factor's product, the
  destination's by zero there, so an infinite or NaN texel gives a NaN and a `-0` output over a
  texel of `+0` or above gives `+0` (plain Metal on the M3 Max under macOS 27.0.1, `half4` and
  `float4` outputs), and the pipeline blends the output by the device's blend, whose answer for
  those texels is the device's own. Of the 65,536 words of the conformance case
  `shared-exponent-draw-converted`, whose `float`s sit beside the ties of `RGB9E5Float`, the
  `half`'s rounding gives 29,601 apart from Metal's.
- `metal2vulkan-degrade-device-point-size` (precision). `PrecisionNote::DevicePointSize`: A vertex
  function writes `[[point_size]]`, or a mesh function that outputs points `set_point_size`, on a
  device whose `pointSizeRange` ends below Metal's largest point, 511 pixels
  (`Limits::max_point_size`: 255 on ANV, 256 on lavapipe). A line or triangle mesh's size draws
  nothing, and its function records no note. The render pipeline state carries the note whatever
  primitive a draw of it takes; a draw of lines or triangles of it is Metal's exactly. The module
  stores a size past 511 as 511, as Metal draws it. Drawing a point past the device's bound as two
  triangles is the exact path, not built.
- `metal2vulkan-degrade-clipped-coverage-split` (precision). `PrecisionNote::ClippedCoverageSplit`:
  A fragment function compiled for a multisampled pipeline reads `[[sample_mask]]`, or reads a
  centroid varying and runs once per pixel, on every device (no query tells Apple's rasterizer
  apart): Apple's GPU draws a triangle
  that extends past the viewport as pieces whose shared edges cross pixels, and such a pixel's
  fragments can run once per piece, each reading that piece's coverage, where the device hands the
  pixel's fragment its coverage by the whole primitive, or by pieces of its own: lavapipe's clipper
  draws the clipped polygon as a fan of triangles, so a pixel a seam of the fan crosses runs once
  per piece, each reading its piece's share where Metal can read the whole coverage once (a
  full-screen triangle into a target of one pixel at four samples reads 2 of the 4 bits in each of
  two runs on lavapipe (Mesa 26.2.4), all 4 in one run on an M3 Max). A centroid varying is read
  at the centroid of the whole coverage there. Apple's pieces were read on an M3 Max and an M4; no
  Vulkan mechanism follows its clipper. A function that runs per sample reads a centroid varying at
  its sample, which no split moves. The validation crate names it as the answer gap of a case that
  meets it (`ClippedPrimitiveSplit`).
- `metal2vulkan-degrade-looped-sample-outputs` (precision). `PrecisionNote::LoopedSampleOutputs`: A
  fragment function that reads `[[sample_mask]]`, runs once per covered sample on Metal and writes
  an output runs once per pixel in a multisampled pipeline, its body once per covered sample, on
  every device. The samples Metal writes are written, but each with the outputs of the last pass
  that did not discard, where Metal writes each sample's from that sample's run: equal where every pass
  computes the same outputs. Vulkan hands an invocation under sample shading only its own sample's
  bit of the coverage. Metal writes each covered sample's outputs from that sample's own run, which
  keeps the sample where its sample mask output has the sample's bit (an M3 Max under macOS 27.0.1).
- `metal2vulkan-degrade-half-output-fast-math-blend` (precision).
  `PrecisionNote::HalfOutputFastMathBlend`: A fragment function of a module compiled with fast math
  (`air.compile.fast_math_enable`, also where the module states `air.compile.fast_math_disable`
  beside it, which Metal takes as fast math) returns a `half` color output to an attachment the
  pipeline has that stores some channel (its write mask names one of its format's channels;
  `StageIo::half_fast_colors`, which the pipeline's stage reads), where
  `PrecisionNote::HalfOutputPrecision`'s conditions hold. Every device receives the output widened
  to `float`. Metal's compiler folds the attachment's blend and conversion into the function and,
  under fast math, fuses and regroups them per pipeline: it reads the output's `float` or its
  `half`, rounds each factor and product to `half` or keeps it, and takes a lerp or a common factor,
  by the attachment's channel count, the blend and the function's own arithmetic (an M3 Max under
  macOS 26.7, a sweep of a `half4` computed in `float` into `R16Float`, `RG16Float` and
  `RGBA16Float`: one and one reads the `float` into the one- and two-channel formats and the `half`
  into the four-channel one; source alpha and one minus it, destination color and one minus it, and
  the blend color and one minus it fit no single form; into `RGBA32Float` every channel reads the
  `half`, fused as `fma(d, Fd, h·Fs)` for most factor pairs, and Metal's compiler takes another
  fused form for the alpha lane of the function this module becomes on MoltenVK). No form the AIR
  and the blend state decide is Metal's. The device's blend of the output's `half` stores a value at
  most three units in the last place of a `half` at the largest operand's magnitude (the source, the
  destination, a factor, or the two products' magnitudes summed) apart from Metal's, absolute, into
  a 16-bit float attachment, and at most two units in the last place of a `float` there into a
  32-bit float one (MoltenVK on the M3 Max, handed the output widened to `float`, against plain
  Metal over every blended draw of the sweep). An attachment without a blend records it as well:
  Metal's compiler may keep the output's last operation at `float` and let the attachment's own
  conversion round once. Measured through a write that stores the output's `half`: into
  `BGRA8Unorm`, one code apart from Metal's in 2.2 to 2.5% of pixels for an output computed through
  one division or one `fwidth`, and in 2.1 to 4.5% for a coverage computed through both, where the
  same arithmetic with a `float` output stores Metal's codes (MoltenVK 1.4.2 on an Apple M3 Max,
  macOS 27.0.1). The 12 `xr-draw-*` conformance cases, through an output variable, store Metal's
  codes.
- `metal2vulkan-degrade-device-sampling` (precision). `PrecisionNote::DeviceSampling`: Native device
  sampler, on every device (the module requires `VkProperty::DeviceSampling`), its level clamp the
  descriptor's as given (a `lodMinClamp` past level 15, past every texture's last level, handed as
  15, which reads the same level; Metal holds it on a `1/64` grid, and its nearest mip filter reads
  the lower level at a clamp halfway between two, and at one less than `1/64` above the half, so
  under one a bound past `L + 31/64` and below `L + 33/64` is handed as `L + 31/64`) and a
  subnormal coordinate the device's to read (Metal reads a normalized one as a zero before
  addressing, and a negative pixel one as texel -1), and a cube's face along the direction as given:
  the device's at a tie (Vulkan recommends `z` over `y` over `x`, Metal takes `x` over `y` over `z`,
  so a device that follows the recommendation reads the neighbouring face's edge texel), along a
  direction whose components are all zero or subnormal (Metal reads face `+x`'s texel `(0, 0)`,
  Vulkan's face coordinates divide zero by zero), and near the top of the range (RADV read
  `(2^126, 2^125, 0)` at the face's centre, ANV and NVIDIA face `+z` at a major magnitude of `2^127`
  or more; Metal reads a face coordinate as zero past a major magnitude of `2^126`, and wherever its
  component is below `2^-125`). That includes a linear sample of a two-plane YCbCr texture, whose
  texels hold Metal's reads exactly: the device's filter of them lands within 1.183 codes (1/255) of
  Metal's sum on the format's grid, so a draw binding such a texture makes no pipeline of its own.
  Measured against an Apple M4 on 2D textures of one level (4,096 coordinates per case, a third near
  the 1/256 grid, under clamp to edge, repeat, mirrored repeat and clamp to zero, in `R8Unorm`,
  `RG8Unorm`, `RGBA8Unorm`, `BGRA8Unorm`, `RGBA8Unorm_sRGB`, `RGBA16Unorm` and `RGBA16Float`): a
  linear filter's largest difference of any channel, in codes of 1/255, is 0.919 on NVIDIA's
  615.71.09 (RTX 3090, RTX 5080 Laptop GPU), 0.548 on RADV (Mesa 26.2.4, Radeon 780M), 0.918 on ANV
  (Mesa 26.2.4, Iris Xe of RPL-P, UHD 770 of RPL-S) and 1.0 on lavapipe (Mesa 26.2.4); an sRGB
  texture's, 1.832, 0.764, 0.912 and 0.781. A nearest sample at a coordinate within the device's
  sub-texel precision of a texel boundary may read the neighbouring texel: 0.1% of the coordinates
  on NVIDIA and ANV, 0.02% on RADV, none on lavapipe. Level selection, anisotropy, cube maps, 3D
  textures, gathers and comparisons are not measured. A constant texel offset is added to the texel
  before the address mode places it, as Metal's documentation has it. An Apple M3 Max and an M4 drop
  it on an axis that repeats or mirrors and is 3, 5, 6 or 7 texels long (at a level above the base, 2
  to 7 texels under a base length that is no power of two): there a sample or a gather reads the
  texel the offset leads to, where those GPUs read the one it started from. The cube's faces were read on an
  Apple M4 under macOS 27.0.1 (`rgba32_float` cubes of 8x8 and 5x5 faces, nearest samples): authored
  case `914ba505`'s lane 239, `(-1, -0.885, -1)`, read the `-z` face on five Vulkan devices where
  Metal reads `-x`. The top of the range is the probe `wrg_cube_ties`'s: at `(2^126, 2^125, 0)`
  Metal reads `t = 1/4`, where RADV (Radeon 780M) read the face's centre; ANV is an Iris Xe and
  NVIDIA an RTX 5080 Laptop GPU. A direction with an infinite or NaN component is the device's to
  read too. Of a two-plane YCbCr texture Metal sums the texels' steps on the format's grid at its
  own weights, each term truncated: at 65,536 random coordinates on each of five `YCBCR8_420_2P`
  surfaces of both ranges and three matrices, `float` and `half` results, the largest difference of
  any channel, in codes of 1/255, is 1.183 on NVIDIA's 615.71.09 (RTX 3090), 0.877 on RADV (Mesa
  26.0.8, Radeon 780M and RX 7900 XTX), 1.058 on ANV (Mesa 26.2.4, Iris Xe of RPL-P) and 0.872 on
  lavapipe (Mesa 26.2.4); at coordinates on the 1/256 grid, 0.498, 0.125, 0.125 and 0.125, and 0.56
  on NVIDIA's RTX 5080 Laptop GPU over 10-bit and packed textures (615.71.09).
- `metal2vulkan-degrade-native-transcendentals` (precision). `PrecisionNote::NativeTranscendentals`:
  Native device maths: the module computes a `float` or `half` math-library function by the device's
  own `GLSL.std.450` instruction (`exp`, `log`, `pow`, `sinh`, `cosh` and `tanh` among them; a
  composition of the device's `Exp2` and `Log2` only for `exp10` and `log10`, which no instruction
  is); `fast::sqrt` the device's `Sqrt`, and a `half` `sqrt` its 16-bit `Sqrt` on a device with
  `shaderFloat16`; the fast `sin`, `cos`, `tan`, `sinh`,
  `cosh`, `tanh` and `atanh` the device's instructions, not MSL's fast-math formulas (`fast::sin` of
  `1e7` is the device's sine, where Metal answers `+0`; `fast::tanh(45)` is `1`, where Metal answers
  NaN); `fabs`, `sign` and `fract` the device's `FAbs`, `FSign` and `Fract`, their special operands
  the instruction's (Metal's `sign` of an `f32` denormal is `+0`, its `fract` of an infinity `+0`),
  but for `sign` of a NaN and of a zero, `+0` on every device in a call whose fast-math flags do not
  rule a NaN out: MSL states `0.0` of a NaN and `-0.0` of `-0.0`, and an Apple M3 Max answers `+0`
  to both, in `float` and `half` (the conformance cases `edge-functions-float` and
  `edge-functions-half`), so the module answers as the M3 does; a `half` function's signed zeros and
  NaN signs its `float` instruction's (`half` `sin(-0)` is `-0`, where Metal answers `+0`), and on
  every device a `half` `fmod`'s zero remainder its `float` remainder's (`half` `fmod(-2, 0.5)` is
  `-0`, where Metal answers `+0`);
  and `pow`, `powr` and `atan2` C99's special values by the device's comparisons around its
  instruction (`pow(x, 1)` the device's `Pow`, where Metal answers `x`; an `f32` denormal operand as
  the device reads it), `powr` of either zero to a negative exponent `+inf` among them, where
  `GLSL.std.450 Pow` is poison (the validation cases `precise-powr-of-either-zero` and
  `half-powr-of-either-zero`, an Apple M3 Max); a `powr` whose call carries the fast-math flags
  `nnan` and `ninf`, as every one of a function compiled with fast math does, is `exp2(y · log2(x))`
  and `+0` of a zero base, on `float` and `half`, as no operand and no answer of it is a NaN or an
  infinity (a base below zero, undefined there, is a NaN on an Apple M3 Max, and by the device's
  `Log2` here). `pow`, `fast::pow`, `powr` and `fast::powr` of a constant integer exponent
  from 2 to 16 keep this note though they are no device instruction: they are a chain of the
  device's products, each correctly rounded (a `half` one's in `float`, rounded once to `half`).
  Metal's fast `float` forms and its `half` ones answer those products at every word of the
  validation case `pow-and-powr-of-constant-integer-exponents-at-special-and-rounded-operands` (an
  Apple M3 Max); its precise `float` `pow` and `powr` are its own routine within MSL's 16 ulp, one
  ulp above the chain at 6 of the case's 100 `pow` words and 5 of its 100 `powr` words. `round` is
  not among them: it answers Metal's bits, a zero result `+0`
  (`round(-0.3)` and `round(-0.0)` are `+0`; the validation case
  `round-answers-the-sign-of-a-zero-it-rounds-to`), through a sum decorated `NoContraction` that
  no device may rearrange; where the entry does not declare `SignedZeroInfNanPreserve` at its width,
  that zero's sign is the device's, under `PrecisionNote::DeviceSignedZeroInfNan`. The bounds are
  Vulkan's precision table for the instruction, where Metal promises 4 to 6 ulp precise and its
  fast-math table fast (MSL Tables 8.1, 8.2): `Exp2` and `Exp` 3 + 2·|x| ulp; `Log2` and `Log` 3 ulp
  outside `[0.5, 2]` and `2^-21` absolute inside; `Pow` inherited from `Exp2(y · Log2(x))`; `Sqrt`
  inherited from `1 / InverseSqrt` (`fast::sqrt`'s too, where Metal's is `x · rsqrt(x)`; a `half`
  `sqrt` the device's 16-bit `Sqrt`, its bound in `half` ulp, with `shaderFloat16`, and the `float`
  one rounded to `half` elsewhere); `FAbs` and `FSign` the correct result, `Fract` and `Trunc`
  correctly rounded; `InverseSqrt` 2 ulp; `Sin` and `Cos` `2^-11` absolute in `[-π, π]` (both
  answers in `[-1, 1]` beyond); `Tan` inherited from `Sin / Cos`; `Asin`, `Acos`, `Atan` and `Atan2`
  4096 ulp; the hyperbolic functions inherited from their `Exp` and `Log` formulas. By MSL Table
  8.2's formulas `fast::sin` and `fast::cos` are `+0` past `float(π/2) · 2^22` and at an infinity or
  NaN. `FSign` keeps a zero's sign and leaves a NaN's answer undefined, and `Fract` of an infinity
  is a NaN. Metal's `half` `sin`, `tan` and `asin` of `-0` are `+0`, and its `half` `asin` NaN takes
  the operand's sign.
- `metal2vulkan-degrade-native-division` (precision). `PrecisionNote::NativeDivision`: Native device
  maths: a precise `float` or `half` division, or Metal's fast division or reciprocal, is the
  device's `OpFDiv`, on every device: within Vulkan's 2.5 ulp, where
  Metal's precise division is correctly rounded. A `half` one is the `float` quotient of the
  widened operands rounded to `half`, within one `half` ulp. A driver that folds that rounding's
  conversion may hand a comparison or an integer conversion the quotient unrounded
  (`metal2vulkan-degrade-native-half-conversion`).
- `metal2vulkan-degrade-native-fma` (precision). `PrecisionNote::NativeFma`: Native device maths: a
  `float` fused multiply-add, or a `half` one on a device without `shaderFloat16`, is the device's
  `GLSL.std.450 Fma` (on the
  `half` operands held in `float`, its result rounded to `half`), where Metal's rounds once. On a
  device with `shaderFloat16` a `half` one is the device's 16-bit `Fma` on the `half` operands.
  Metal's `fma` is "Correctly rounded" (Metal Shading Language Specification 4.1, tables 8.1 and
  8.3); Vulkan's `fma()` is "Inherited from OpFMul followed by OpFAdd", so one rounding is what a
  driver gives and not what Vulkan promises. Counted: of 15,253,137 triples of finite `half`s, an
  RTX 2080 (driver 620.85.02), RADV (Mesa 26.3.2) on a Radeon 780M and an RX 7900 XTX, and ANV (Mesa
  26.2.6) on an Iris Xe answer every one as rounded once, and so does KosmicKrisp (Mesa 26.3.1) on an
  M3 Max in a kernel of fast math. In a kernel without it KosmicKrisp writes a multiply and an add:
  1,442,024 answers differ from Metal's, 6,939 of them at an infinity, and of 16,777,216 triples of
  `float`s it rounds 4,714,612 otherwise than once, where the other four round every one once.
  Those counts are of one kernel each: Mesa takes an `Fma` without `NoContraction` apart to optimize
  it and need not fuse the pair again, and in the authored kernels
  `program-kernel-exact-convert-and-fma` and `program-kernel-convert-fma-fract` RADV (Mesa 26.3.2)
  on an RX 7900 XTX answers three `float`s and one `half` as a multiply and an add.
  Recorded bound: a `half` result
  held in `float` within one `half` ulp of Metal's; a `float` one, and a 16-bit one, within half an
  ulp of the product plus half an ulp of the result, in its own format, but where the unfused
  product overflows: an unfused `half` product can overflow where Metal's fused result is finite,
  and the overflow is the device's answer (a 16-bit product of magnitude `65520` or more is the
  infinity of its sign, so `fma(256.0h, 256.0h, -65504.0h)` answers `inf` on lavapipe where Metal
  answers 32). The product of two `half` values is exact in `float`, so a `half` result held in
  `float` differs by its two roundings alone. An overflowed product gives a NaN where the addend is
  the infinity of the other sign.
- `metal2vulkan-degrade-device-texel-conversion` (precision).
  `PrecisionNote::DeviceTexelConversion`: Native device sampling (a texel conversion): the module
  hands a read, sample or gather with a `float` result, and a fragment function's `float` color
  input, the device's own conversion of the texel's codes, on every device. Recorded bound, of a
  texel read from one texel of one level: an 8-, 10- or 16-bit normalized code within one `f32` ulp
  of Metal's `c / (2^b - 1)` where measured (lavapipe multiplies by the reciprocal: some 8-bit codes
  one ulp high; some 10-bit `BGR10A2Unorm`, a 16-bit and 512 `Depth16Unorm` codes one ulp low), and
  a 10-bit code within 0.015 of a code where the device widens it by replicating its bits to 16,
  `(c << 6 | c >> 4) / 65535` (NVIDIA's RTX 5080 Laptop GPU); a 4-, 5- or 6-bit channel of a packed
  format within one `f32` ulp where the device converts it by the reciprocal (lavapipe: some
  `ABGR4Unorm` codes one ulp high), and within 0.18 of a code where it widens a 5- or 6-bit channel
  by replicating its bits (ANV, NVIDIA; a 4-bit channel's replication is exact); a half-float or
  small-float texel's NaN in the device's encoding, where Metal answers `0x7fc00000`; a 32-bit float
  texel's NaN in a gather in the device's encoding, and its denormal in a gather a zero of its sign,
  where Metal hands back the texel's bits (NVIDIA's 615.71.09 on the RTX 5080 Laptop GPU gathers
  every NaN as `0x7fffffff` and every denormal as a zero); a 32-bit float texel's NaN in a nearest
  sample in the device's encoding, and its denormal there a zero of its sign on a device that
  flushes it there (ANV's Mesa 26.2.6 on the Iris Xe samples every NaN as `0xffc00000` and every
  denormal as a zero of its sign, and reads and gathers both as stored; RADV's Mesa 26.2.6 on the RX
  7900 XTX and the Radeon 780M samples a denormal as a zero and gathers it as stored); every other
  class Metal's value. The 10-bit codes were read of a two-plane YCbCr texture's
  `A2B10G10R10_UNORM_PACK32`; lavapipe reads some codes of `A1BGR5Unorm`, `B5G6R5Unorm` and
  `BGR5A1Unorm` one ulp apart too; the RTX 5080 Laptop GPU reads and samples both a NaN and a
  denormal as stored. A heap's texture buffer records `PrecisionNote::DeviceNanEncoding` instead. A
  filtered sample's value is the filter's.
- `metal2vulkan-degrade-device-vertex-conversion` (precision).
  `PrecisionNote::DeviceVertexConversion`: Native vertex input (a conversion): a render pipeline's
  vertex descriptor gives a normalized format (`UCharNormalized` through `Short4Normalized` of
  either sign, `UChar4Normalized_BGRA`, `Int1010102Normalized`, `UInt1010102Normalized`) to an
  attribute that fixed-function vertex input fetches, so the attribute is the device's `UNORM` or
  `SNORM` conversion of its codes, where Metal's fetch answers the code over its maximum correctly
  rounded (an `Int1010102Normalized` 10-bit field times `float(1/511)`): within one `f32` ulp where
  measured (lavapipe reads some 8-bit unsigned codes one ulp high), but lavapipe's per-instance
  fetch, which reads the most negative code of an 8- or 16-bit signed format unclamped (-128/127,
  -32768/32767) where Metal reads -1. Recorded on the pipeline's vertex stage on every device; one
  module serves every format the device fetches. A normalized attribute the shader pulls from its
  buffer instead (an offset, stride or step fixed-function input cannot fetch, a kernel's
  `[[stage_in]]` attribute) is one product of the module's, rounded once, the signed one clamped to
  -1, and Metal's value at every code of every format but an unsigned 16-bit one, which is within
  one `f32` ulp of Metal's quotient (0 and the maximum exact). The function records the note on
  every device, read as `float` for the unsigned 16-bit formats, and read as `half` for either
  sign's 16-bit ones (one `half` ulp at four codes). Metal's fetch was measured at every code on an
  Apple M3 Max under macOS 27.0.1: `c / (2^b - 1)` unsigned and `max(c / (2^(b-1) - 1), -1)` signed,
  correctly rounded, and to a `half` attribute the quotient rounded once to `half`. llvmpipe
  multiplies by the reciprocal: read at every code (Mesa 26.0.8 on LLVM 21.1.8, arm64), every
  normalized format is within one ulp of Metal's per vertex (some 8-bit unsigned codes one ulp high,
  127 as `0x3EFEFF00` where Metal reads `0x3EFEFEFF`; some 16-bit, signed and
  `UInt1010102Normalized` codes one ulp low; `Int1010102Normalized` Metal's). RADV's unsigned
  formats are Metal's at the sites measured, its signed ones unmeasured. A 16-bit format read as
  `half`, on a device whose `float` is Metal's, differs at codes 65455 and 65519 unsigned, 32759 and
  -32759 signed. The shader's product, computed exhaustively, is one `f32` ulp low of Metal's
  quotient at 512 of the 65,536 unsigned 16-bit codes and Metal's value at every other field's;
  read as `half`, one `half` ulp at the same four 16-bit codes.
- `metal2vulkan-degrade-native-half-conversion` (precision). `PrecisionNote::NativeHalfConversion`:
  Native half rounding (a conversion): the module rounds a `half` result it computes in `float` (a
  `half` operation's, a function's, a conversion from `float`'s, a texel's) by the device's
  conversion of the `float` to 16 bits and its widening, on every device with `shaderFloat16`.
  Without the float controls that make that conversion Metal's `half(float)` (`RoundingModeRTE`,
  `DenormPreserve` and `SignedZeroInfNanPreserve` for 16 bits; on a device without 16-bit
  `DenormPreserve`, the other two, with `metal2vulkan-degrade-device-half-denormals`) the conversion
  is the device's own. The conversion and its widening are each decorated `NoContraction` with or
  without those controls: Vulkan assumes `AllowTransform` on an operation without it ("Precision and
  Operation of SPIR-V Instructions"), which reaches a conversion though the SPIR-V specification
  words `NoContraction` for an arithmetic instruction, and Mesa's compiler folds an undecorated pair
  into the value it started from. A driver that folds a decorated pair leaves the device's own
  answer, within this note. Under them it is Metal's by the Vulkan spec, but a driver's compiler may
  fold the conversion's round trip into the value it started from (NVIDIA's does) or fuse the
  `float` addition, subtraction, multiply or fused multiply-add computing the value into the
  narrowing and round its exact result once (RADV's does, one `half` ulp from Metal's where the
  `float` result lies on a `half` midpoint), so a pipeline that rounds through the pair records the
  note there too, a static note of the rounding. With `shaderFloat16` a `half` `+`, `-`, `*`, `/`
  and `sqrt` are the device's 16-bit instructions between exact conversions. Under those controls
  they are Metal's by the Vulkan spec; without `RoundingModeRTE` the spec has the 16-bit `+`, `-`
  and `*` correctly rounded in a direction the device chooses, as it has the conversion. A driver's
  compiler may also compute them in `float` and leave them unrounded, so a pipeline
  holding a 16-bit `+`, `-`, `*`, `/` or fused multiply-add records the note too, on every device, a
  static note of the rounding (a `sqrt` alone only without those controls). Intel's Windows driver 101.2145 on a UHD
  Graphics 630 does so: a tree of three 16-bit `OpFAdd`s, or `Fma`s of a product, each decorated
  `NoContraction` under all three 16-bit controls, on 4,096 invocations, matched neither the `half`
  tree nor the `float` tree rounded once on 2,284 sums and 4,080 products, each printed one a
  `float` of more significant bits than a `half` holds (the Iris Xe under Mesa ANV 26.2.6 gave the
  `half` tree on every one). A chain the program then stores as `half` is the `float` chain rounded
  once: in the runtime's quad test there, 112 of its 1,536 compared halves, by 1 code at 100 of them
  and by up to 40 where the operands cancel. Also recorded where a `half` read from its bits is the
  device's widening, or a `half` encoded to its bits (where they are not the bits it was read from)
  is the device's narrowing, and that conversion is not under those controls: the device's
  conversion without them, and `GLSL.std.450 UnpackHalf2x16` and `PackHalf2x16` on every device
  without `shaderFloat16`. A half denormal may read or encode as the zero of its sign. On a device
  `Device::from_queries` made, which reads no driver identity, every device with those controls
  takes the pair and records the note. The bound, against Metal's `half(float)` (to nearest even on
  the half grid, half denormals kept, infinity from 65520 up, `0x7E00` for a NaN), is one of these.
  A finite result within one unit in the last place of the `half`: NVIDIA's 615.71.09 rounds to
  nearest even on the RTX 5080 Laptop GPU (every `float` pattern, loaded and computed) and toward
  zero on the RTX 3090; lavapipe (Mesa 26.0.8) a loaded value toward zero; Metal's compiler on
  MoltenVK folds the conversion into the instruction computing the value, which rounds toward zero
  (`a1_half_tanh_regimes`, case 27353187: 1,204 of its 16,384 halves one ulp toward zero on the M3
  Max). Or no rounding at all: NVIDIA's 615.71.09 on the RTX 3090 drops the conversion pair, with or
  without a `NoContraction` barrier, and 620.70.06 drops it under the 16-bit `RoundingModeRTE`,
  `DenormPreserve` and `SignedZeroInfNanPreserve` too (of all 2^32 inputs, every `float` that is no
  `half` comes back unchanged); lavapipe drops it in arithmetic on Mesa 26.2.4 with LLVM 23.1.1 and
  for a loaded texel on Mesa 26.0.8 with LLVM 21.1.8, barrier or not. The result is then the `float`
  computation itself: its differences from Metal's compound across operations, and a value past the
  `half`'s range stays finite until a `half` store narrows it by the device's conversion (to
  infinity, or to 65504 rounding toward zero). The RTX 5080 Laptop GPU on the same driver rounds a
  computed sum (8192 of 8192 sums Metal's) but drops the pair of a `half` color output converted
  from `float` that it stores unblended into a 32-bit float attachment (`R32Float`, `RG32Float` and
  `RGBA32Float`). On a device that rounds toward zero, a finite value from 65520 up is 65504 where
  Metal's is infinity. A result below the smallest normal `half` (`2^-14`) may be the zero of its
  sign on a device that flushes 16-bit denormals (the RTX 5080 keeps them). A NaN's encoding and the
  sign of a zero result are the device's (a computed `half` NaN is `0x7FFF` on the RTX 5080).
  Metal's `half` `tanh` answers 7 of the 65,536 `half`s otherwise than the conversion of its `float`
  `tanh`. Where Metal's `half` texel is not this rounding of the value, the access records its own
  note too (`PrecisionNote::HalfTexelConversion`, or `PrecisionNote::DevicePackConversion` for a
  texel the module decodes). The Vulkan specification lets a device flush a denormal "obtained via
  unpacking an integer" without `DenormPreserve` for 16 bits, and gives `UnpackHalf2x16` and
  `PackHalf2x16` implementation-defined precision.
- `metal2vulkan-degrade-device-half-denormals` (precision). `PrecisionNote::DeviceHalfDenormals`:
  half denormals may flush to zero where Metal preserves them. The module holds a `half` at 16 bits
  on a device with `shaderFloat16` whose entries declare no 16-bit `DenormPreserve`, so the Vulkan
  spec leaves a 16-bit denormal to the device: a `half` `+`, `-`, `*`, `/`, `sqrt` and fused
  multiply-add on the device's 16-bit instructions, a `half` value held at 16 bits, a `float`
  rounded to `half` through the conversion and its widening, and a `half` widened from its bits or
  narrowed to them may read or answer a half denormal (a magnitude below `2^-14`), operand or
  result, as the zero of its sign. An entry that does any of these declares the 16-bit float
  controls the device offers and Vulkan's independence rules allow, refuses nothing for a missing
  one, and records a note for it:
  - `RoundingModeRTE` missing (not offered, or tied by `roundingModeIndependence` to a width it is
    not offered for: MoltenVK and KosmicKrisp on the M3): the direction of each rounding to `half`
    is the device's, `metal2vulkan-degrade-native-half-conversion`, which a pipeline of 16-bit
    arithmetic records on every device;
  - `DenormPreserve` missing (not offered; tied by `denormBehaviorIndependence` to a 64-bit one not
    offered; or tied to `float`'s, whose denormals the translation leaves to the device): this note;
  - `SignedZeroInfNanPreserve` missing under an operation that is not fast: a zero's sign, an
    infinity and a NaN are the device's, `metal2vulkan-degrade-device-signed-zero-inf-nan`. Where
    `RoundingModeRTE` is missing, an entry whose every operation is fast does not declare the mode
    and records nothing for it: fast math leaves them open in Metal too.

  Recorded by every such module, and by no other: a device with 16-bit `DenormPreserve` declares it
  and records nothing, and a device without `shaderFloat16` computes `half` in `float`
  (`metal2vulkan-degrade-native-half-quantize`). Run on lavapipe (Mesa 26.2.4 in the pinned
  lavapipe image). Turnip on an Adreno GPU before the 8xx series
  reports the same controls (Mesa 26.3.1's `tu_device.cc`): not measured on a tile-based phone
  GPU; no such device in the lab.
- `metal2vulkan-degrade-native-half-quantize` (precision). `PrecisionNote::NativeHalfQuantize`:
  Native half rounding (a quantize): the module rounds a `half` result it computes in `float` (a
  `half` operation's, a function's, a conversion from `float`'s, a texel's) by the device's
  `OpQuantizeToF16` alone, on every device without `shaderFloat16`, its quantize measured or not,
  but one whose description says the instruction is unusable
  (`DeviceDescription::quantize_to_f16_unusable`), which rounds by integer arithmetic to Metal's
  value and records `native-nan-encoding` alone: a
  value below the smallest normal `half` may round to a zero where Metal answers the half denormal
  (or `2^-14`, from just below it). Where the rounding's input is a zero or too small for a normal
  `half`, the result may be either zero, so a negative zero may come out positive, as the SPIR-V
  specification lets the quantize answer: a program sees it in a reciprocal's or `atan2`'s sign
  and in the bits written to a `half` target or buffer. The form not taken, copying the input's
  sign bit into the result by integer operations, would keep Metal's sign at about 4 instructions
  per `half` rounding on every device without `shaderFloat16`. An integer's `half` rounds exactly
  instead. A finite result is within one unit in the last place of the `half`, but a value from
  65504 up to 65520 may be infinity where Metal's is 65504 (NVIDIA's 615.71.09 rounds `0x477FEFFF`
  to infinity). The quantize tests the value it rounds; NIR's `fquantize2f16` flushes every one
  below the smallest normal `half`, and SwiftShader's does too. RADV's on Polaris makes a negative
  zero positive. A NaN's encoding is the device's.
- `metal2vulkan-degrade-native-nan-encoding` (precision). `PrecisionNote::NativeNanEncoding`: Native
  device maths: a `float` or `half` operation's NaN result is the device's, its sign and payload
  unselected, where Metal answers a NaN, on every device: a `float`
  `fneg` and `fabs`, which keep a NaN operand's payload on Metal, a `half` `fract`, which returns
  it, and a precise `float` `pow` of a NaN base to the exponent one, which returns the base, among
  them. A `float` `ldexp`, which the module computes on the bits, returns a NaN operand itself as
  Metal does, on every device, and records nothing. Also
  recorded wherever a `half` is read from its bits, on every device, since the read is the
  device's widening (its conversion with `shaderFloat16`, `UnpackHalf2x16` without): a NaN's bits
  the device's, where Metal widens every `half` NaN to `0x7fc00000` and moves one it does not
  widen with its bits. And wherever a `half` is encoded to its bits (a store, a reinterpretation, a
  texel's bits) where they are not the bits it was read from (a `half` moved unchanged from its
  read keeps them, through a struct's member, a vector the translation joins from read lanes (a
  stage-in or pulled vertex attribute's fetch, a packed float's unpack, a bitcast's lanes), a
  containment check and the choice among a pointer's candidate buffers too), on every device,
  since the encode is
  the device's narrowing (its conversion with `shaderFloat16`, `PackHalf2x16` without): a NaN's
  bits the device's, where Metal keeps a `half` NaN's sign and payload. And wherever a `half` is
  rounded by integer arithmetic (`DeviceDescription::quantize_to_f16_unusable`): a NaN keeps its
  `float` bits, where Metal widens the `half` NaN to `0x7fc00000`. And wherever the entry
  reaches a `float` constant whose bits are a signalling NaN (every exponent bit set, the quiet bit
  clear, a nonzero payload), whether the program wrote it or Metal's compiler left it deciding an
  `fadd`, `fsub`, `fmul`, `fdiv` or fused multiply-add whose other operands only the run knows:
  Metal keeps its bits, and the device's move of it as a `float` may quiet it (an RTX 3090 stores
  `0x7fc00321` where Metal stores `0x7f800321`; the other cards in the runs so far kept the bits).
  A `half` constant moves as its bits and records nothing; `double` is not measured. The note
  covers a NaN's payload moved through loads, stores and selects as well as one an operation
  computes. A fragment function whose own blend into a 32-bit float attachment
  (`ChannelWrite::FloatBlend`) sums its terms records it too: Metal's blend answers `0x7fc00000`
  where the sum is a NaN (an Apple M3 Max), and the device's NaN is its own. Where Metal answers a
  NaN the device answers one (the module keeps `SignedZeroInfNanPreserve` where Metal's entry keeps
  NaNs), its sign and payload the device's own (llvmpipe: `0xffc00000`), where Metal answers its
  canonical `0x7fc00000` (`0x7e00` as `half`), an operand's bits (`round`, `fast::tan` and precise
  `pow` of a NaN base to the exponent one), or the canonical NaN with an operand's sign (`asin`,
  `atan`, `asinh`, `atanh`). Every non-NaN result is as without the note.
- `metal2vulkan-degrade-native-min-max` (precision). `PrecisionNote::NativeMinMax`: Native device
  maths: Metal's `fmin`, `fmax`, `min3`, `max3`, `clamp` or `saturate` (its `clamp(x, +0, 1)`) on
  `float` or `half` is the device's `GLSL.std.450` `NMin`, `NMax` or `NClamp`, and `median3`
  `min(max(c, min(a, b)), max(a, b))` of the device's `NMin` and `NMax`, on every device, whose pick
  of two NaNs and of an `f32` denormal is the device's. The result is one of the operands, Metal's
  but at three ties (of two NaNs a NaN of the device's bits, where Metal answers the second
  operand's; of `+0` and `-0` either zero; an `f32` denormal beside a zero or a denormal compared by
  its value, where Metal compares it as a zero and answers the second) and one undefined answer:
  `fast::median3` of two NaN first operands and a number answers the number, as precise `median3`
  does on Metal, where Metal's fast form answers the second NaN. MSL leaves a NaN operand under fast
  math undefined (section 8.1). Also recorded by every float `simd_min`, `simd_max`, `quad_min` and
  `quad_max` (`half` or `float`, the float types AIR spells them for), on every device: a simdgroup
  one on the subgroup tiers is the device's `OpGroupNonUniformFMin` or `OpGroupNonUniformFMax` over
  the active lanes, each NaN lane's operand replaced by the reduction's identity (`+inf` for the
  minimum, `-inf` for the maximum) where the call does not carry `nnan`, and a quad one, or a
  simdgroup one on the emulated tier, a fold of the device's `NMin` or `NMax`. The result is an
  active lane's operand, Metal's but at the same three ties: a NaN's bits, `+0` beside `-0` (either
  zero), and an `f32` denormal compared by its value. Where every active lane holds a NaN, SPIR-V
  makes the device's subgroup reduction poison, so the lanes vote on their NaN operands and each
  lane answers its own NaN; the quad and emulated folds answer the device's pick of two NaNs. Metal
  answers a NaN there, its bits not measured. A call that carries `nnan` takes no vote: MSL leaves
  its NaN operand undefined. A fragment function whose own blend into a 32-bit float attachment
  (`ChannelWrite::FloatBlend`) takes the minimum or the maximum, or weighs by the saturated source
  alpha, records it on every device: an Apple M3 Max's blend answers the number beside a NaN, as the
  device does, and the destination at the three ties (`probes/float_blend_runs_and_nans.m` in the
  conformance crate). The M3 Max's `fast::median3` under macOS 27.0.1 is read from the eight lanes
  of `nan_minmax_fast` whose first two operands are NaNs beside a `+0`; the blend, from twelve
  sources by twelve destinations.
- `metal2vulkan-degrade-native-dot` (precision). `PrecisionNote::NativeDot`: Native device maths:
  Metal's `dot` on `float` and `half` is the device's `OpDot` (a `half` one summed in `float` and
  rounded once to `half`, or the device's 16-bit `OpDot` where the module computes `half` in 16
  bits), not Metal's fused chain of its products, on every device. Recorded bound: a `float` `dot`
  of `n` lanes within `(3n - 1) * 2^-24 * sum |a_i * b_i|` of Metal's chain, plus `n * 2^-126` where
  a product is an `f32` denormal the device keeps (Vulkan's `OpDot` inherits `OpFMul`'s and
  `OpFAdd`'s rounding, `2n - 1` roundings, where Metal's chain rounds `n` times); a `half` one
  rounded from `float` within `(n + 3) * 2^-11 * sum |a_i * b_i| + (n + 2) * 2^-25` of Metal's chain
  of `half` fused multiply-adds, and a 16-bit one within `(3n - 1) * 2^-11 * sum |a_i * b_i| + (3n -
  1) * 2^-25` (`2n - 1` correctly rounded 16-bit roundings under the controls).
- `metal2vulkan-degrade-native-mix` (precision). `PrecisionNote::NativeMix`: Native device maths:
  Metal's `mix(x, y, t)` on `float` and `half` is the device's `FMix` (a `half` one computed in
  `float` and rounded once to `half`, or the device's 16-bit `FMix` where the module computes
  `half` in 16 bits), not Metal's `fma(t, y, fma(-t, x, x))`, on
  every device. Recorded bound: a `float` result within `2^-21 * (|x * (1 - t)| + |y * t|)` of
  Metal's (Vulkan's `FMix` inherits the rounding of `x * (1 - t) + y * t`, four roundings, where
  Metal's rounds twice); a `half` one rounded from `float` within `3 * 2^-10 * (|x * (1 - t)| + |y *
  t|) + 2^-23`, and a 16-bit one within `2^-8 * (|x * (1 - t)| + |y * t|) + 2^-22`.
- `metal2vulkan-degrade-native-logic-operation` (precision).
  `PrecisionNote::NativeLogicOperation`: A render pipeline's private logic operation (other than
  copy and no-op) is drawn by the device's `logicOp` into an `RGB10A2Unorm`, `BGR10A2Unorm` or
  signed normalized attachment the fragment function writes, with a channel its write mask keeps.
  Vulkan's operation takes the fragment's value converted to the channel's own code and the stored
  code as it is, and stores its result as it is; Metal widens a 10-bit (or 2-bit) code and the
  fragment's to 16-bit codes, operates, and narrows the result to the channel's code, rounded to
  nearest, and reads a signed channel's lowest code (`0x80`, or `0x8000`) as the code above it and
  stores a result of the lowest code as the code above (probe `logic_operation` on an Apple M3 Max,
  macOS 27.0.1). So a channel may store another code than Metal's (lavapipe's xor into
  `RGB10A2Unorm` stored green 938 where Metal's rule gives 937, and its xor of `0xe0` over an
  `RGBA8Snorm` channel's `0x80` stored `0x60` where Metal's gives `0x61`), by a distance the note
  does not bound: the result follows the codes' bits. The device's `logicOp` is its native form
  there, and no other form is built for it; a device without `logicOp` refuses the operation
  (`Unsupported{PrivateRenderState(LogicOperation)}` naming `logicOp`). A signed channel the draw does not write (outside the
  write mask, or every channel under no-op) keeps its lowest code where any draw's unwritten
  texel does (`snorm-minimum-kept`).
- `metal2vulkan-degrade-device-depth-bias` (precision). `PrecisionNote::DeviceDepthBias`: A draw
  of triangles under a depth bias (`setDepthBias:slopeScale:clamp:` with a bias or a slope scale
  other than 0) on `metal2vulkan-runtime`, whose render encoder carries it as a static note
  (`RenderCommandEncoder::DEPTH_BIAS_NOTE`): the biased depth is the device's. Vulkan biases by
  `m × slopeScale + r × depthBias`, where the maximum depth slope `m` is the device's (exact, or
  the larger of the two derivatives' magnitudes) and the unit `r` is `2^(e - n)` of the primitive's
  largest depth exponent for a float depth attachment and the device's for a fixed-point one (at
  most `2 × 2^-n`). Apple's documentation states neither the slope measure nor the unit. A draw of
  lines is not biased, as Metal biases triangles alone. A biased depth past the viewport's depth
  range is undefined in Vulkan ("Depth Clamping and Range Adjustment").
- `metal2vulkan-degrade-swizzled-opaque-black-border` (precision).
  `PrecisionNote::SwizzledOpaqueBlackBorder`: A sampler that reads its
  border (`ClampToZero` or `ClampToBorderColor` on an axis, both of which read the sampler's
  colour) with an opaque-black border colour. A sampler state carries it as a static note
  (`SamplerState::precision_note`), decided by its descriptor alone on every device; a compute or
  render pipeline whose function samples through such a constexpr sampler carries it among its
  notes (`precision_notes`), decided by the sampler's own constants. Sampled
  through a view whose Vulkan component mapping is not the identity (the texture's swizzle, or the
  mapping its pixel format takes), its border texel is the device's answer on a device without
  `borderColorSwizzleFromImage` (`VK_EXT_border_color_swizzle`): Vulkan leaves it undefined unless
  the sampler names the view's mapping, which a sampler that meets every view cannot, and the
  NVIDIA driver reads `(0, 0, 0, 1)`, where Metal reads the border colour in the format's channels
  through the swizzle. A device with the feature reads Metal's texel.
- `metal2vulkan-degrade-device-line-rasterization` (precision).
  `PrecisionNote::DeviceLineRasterization`: A draw of lines (a line or a line strip, a triangle's
  edges under the `Lines` fill mode, or a mesh function's lines), on every device, which carries it
  (`RenderCommandEncoder::LINE_NOTE`). At one sample a pixel, Metal covers the pixels whose diamond
  a line exits. Lines draw there by Vulkan's Bresenham mode (`bresenhamLines`, the runtime's floor),
  which lets an implementation's fragment lie up to one pixel in x or y from the diamond-exit
  rule's, and its fragment count differ by one (the Vulkan specification, "Bresenham Line Segment
  Rasterization"), and whose diamond is open, so no Vulkan control decides the pixel of a line that
  only touches a diamond's vertex: where a line of the conformance case
  `primitive-type-restart-indices` runs through the boundary point (3.5, 1.0), Metal on an Apple M3
  Max covers the lower pixel and NVIDIA's driver the upper (the accepted difference "A line's
  tie-break is the device's own", section 10). At more than one sample, Metal covers the samples
  inside the parallelogram described below, so a pixel the line crosses in part holds part of its
  samples; Vulkan has no line mode for that shape, and lines draw by the device's default rule,
  whose shape is the device's own and may differ from Metal's by a few samples along the line's
  sides and at its ends (the conformance cases `line-coverage-two-samples` and
  `line-coverage-four-samples`). A state that enables alpha to coverage or alpha to one draws its
  lines by the default rule at any sample count, as Vulkan's Bresenham mode takes neither
  (`VUID-VkGraphicsPipelineCreateInfo-lineRasterizationMode-02766`): a device whose `strictLines` is
  set (lavapipe, NVIDIA's driver) covers the rectangle of the line's width, so the pixels at a
  line's two ends, and on either side of a pixel boundary the line runs along, may differ from
  Metal's. The line width (`RenderCommandEncoder::set_line_width`) is one of these differences too.
  Measured on an Apple M3 Max (`crates/metal2vulkan-conformance/probes/line_widths.m`), Metal draws
  a width other than 1 as a parallelogram: that wide along the line's minor axis, centred on the
  line, its ends at the line's endpoints, the width a whole number of sixteenths from 1/16 to 16, a
  pixel covered where its centre lies inside. On a device with `wideLines`, at one sample, the line
  covers, at each step along its major axis, a run of whole pixels across it: the width, at most the
  widest of the device's `lineWidthRange`, rounded to a whole number, at least 1 (the specification,
  "Bresenham Line Segment Rasterization"), so a sloped line of 2.5 is as many pixels across at every
  step, where Metal's is two at some and three at others, and one narrower than a pixel is one
  across. Under the default rule a device whose `strictLines` is set draws the rectangle of the
  width, its ends perpendicular to the line. On a device without `wideLines` every line covers one
  pixel across.
- `metal2vulkan-degrade-device-pack-conversion` (precision). `PrecisionNote::DevicePackConversion`:
  Native device maths (a conversion): `air.pack` or `air.unpack` of a normalized format is the
  device's: `GLSL.std.450`'s `Pack`/`Unpack` `Unorm4x8`, `Snorm4x8`, `Unorm2x16` and `Snorm2x16`
  (the pixel types of fewer channels of 8 or 16 bits by the same instruction, the other channels 0,
  and `rgba16unorm` and `rgba16snorm` by two of them),
  their definition by the device's `NClamp`, multiply, `RoundEven` and reciprocal for `rgb10a2` and
  `rgb565`, and the MSL transfer functions by the device's `Pow` for `unorm4x8_srgb`'s colour. A
  pack to `rg11b10f` or `rgb9e5` (a store to a buffer's pixel of the type) is computed on the bits
  and records nothing: Metal's word (an Apple M3 Max, macOS 27.0.1, by the conformance crate's probe
  `packed_float_stores`: 65,536 pixels of `float3` and of `half3` each), which rounds an `rg11b10f`
  channel to nearest even held at the largest finite value and an `rgb9e5` mantissa half up. Metal
  rounds the exact product and divides correctly rounded (`unorm565` in `float`: the product
  rounded to `float` first, and the code times the `float` nearest the reciprocal, as the
  definition does), answers code 0 for a NaN channel, and
  takes an sRGB colour through its twelve-bit table; a packed code is within one of Metal's, an
  unpacked value within 2.5 ulp, a decoded sRGB colour within half a twelve-bit step (`1 / 8190`)
  of Metal's step beyond its `Pow`'s bound. Also a write of an 8-bit sRGB storage texture at a
  slot through its UNORM alias, which encodes by `unorm4x8_srgb`'s pack (an argument buffer's
  undeclared write of one is dropped: the runtime's README, Known gaps of textures). Recorded on
  every device. The same conversions
  serve an implicit imageblock access of a normalized attachment (a `half` load rounding the
  unpacked `float` once more), a fragment function's read and write of an 8-bit sRGB attachment
  through its word view. So does the code a fragment function stores to a `BGR10_XR`,
  `BGR10_XR_sRGB`, `BGRA10_XR`, `BGRA10_XR_sRGB` or `RGB10A8_2P_XR10` attachment held as UNORM codes, but where Vulkan
  blends those codes (`PrecisionNote::ExtendedRangeBlend`), and every conversion of
  an extended-range, padded 10-bit or bfloat texel (`BGR10_XR`, `BGRA10_XR`, `RGB10A8_2P_XR10`,
  `R10Unorm_X6`, `RG10Unorm_X12`, their sRGB twins, `RGB10A2Unorm_sRGB`, `R16Bfloat`, `RG16Bfloat`,
  `RGBA16Bfloat`), which no Vulkan format holds: a read is `float(c - 384)` (a padded code `c`)
  times the `f32` nearest `1 / 510` (`1 / 1023`), a write `RoundEven` of the clamped value's `f32`
  product plus 384, an sRGB twin's colour the MSL transfer by the device's `Pow` on the magnitude
  (an extended-range write's with the power of Metal's table, 0.41666, for `1 / 2.4`),
  a `half` result the device's narrowing, a bfloat code's NaN as it is (a write's kept a NaN by
  its quiet bit). Metal divides correctly rounded, rounds the exact product, rounds a `half` with
  ties away from zero, converts the sRGB twins through its own tables, makes a bfloat NaN
  `0x7fc00000` or `0x7fc0`, and rounds a bfloat sample's `half` toward zero: a linear value within
  one `f32` ulp, a code within one (an extended-range sRGB twin's is Metal's at every step of its
  table where the `Pow` is exact; `R10Unorm_X6_sRGB`'s and `RGB10A2Unorm_sRGB`'s colour within
  two below `0.0031308`, where Metal rounds the value to `2^-13` before its table, a step there
  spanning 1.6 codes), an sRGB twin's decoded value within half a `2^-13` step of Metal's table
  (`R10Unorm_X6_sRGB`'s and `RGB10A2Unorm_sRGB`'s colour 1.64 steps) beyond the `Pow`'s bound, a
  `half` result within one `half` ulp. An extended-range or padded write takes a NaN lane as 0,
  as Metal does, by `OpIsNan`; in an entry that declares no `SignedZeroInfNanPreserve` for 32 bits
  Vulkan lets a device assume that no value is a NaN or an infinity, so there a NaN lane's code may
  be any of the lane's, and a NaN explicit level of an extended-range sample, which Metal reads as
  0, may read any level. An extended-range output whose blend stores the source, and the alpha
  plane of `RGB10A8_2P_XR10`, clamp by `NClamp`, whose operands Vulkan assumes are no NaN in any
  entry (`PrecisionNote::ExtendedRangeBlend`): a NaN channel there may store any code. A function
  whose entry declares no such mode records this note for the same reason where it takes a NaN as 0
  in a conversion that is otherwise Metal's: a channel stored to a packed 16-bit attachment rendered
  through its word view, the alpha of the pipeline's private alpha test, and a depth reference
  `fragmentDepthCompareClampMask` clamps, whose comparison may then pass or fail. A texture buffer
  held as words converts its extended-range texels the same way, and encodes a write's 8-bit sRGB
  colour by `unorm4x8_srgb`'s pack; a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` write there takes the transfer alone, with
  the device's `Pow`, where a write to an attachment or a texture slot of the format rounds the
  magnitude to a step of Metal's table (0 to 2 in `1 / 8192`s) and holds Metal's code for the five
  steps that lie nearest a tie between two codes, which the transfer alone can store as the code
  beside Metal's; its `float` read and write record the note where
  the profile holds an extended-range format's texture buffers as words, and its write where it
  holds an 8-bit sRGB one's so, the routine converting every format the profile holds as words. Its
  other conversions are exact, but that in an entry without that mode a NaN channel of its
  normalized formats may store any code: a normalized code to its correctly rounded quotient, a
  value to the exact product's code rounded to nearest even, a half or small float exactly, and a
  write's half or small float toward zero, as Metal's kernel writes. A
  fragment function's write in a pipeline of `TextureWriteRoundingMode::NearestEven` rounds a half
  or small float to nearest even instead (a half-float channel's finite value past the largest to
  the infinity, an `RG11B10Float` channel's held at the largest finite value) and an `RGB9E5Float`
  word's mantissas half up, as Metal's texture buffer stores them at that mode (an Apple M3 Max,
  macOS 27.0.1, by the conformance crate's probe `texture_buffer_write_rounding`: every channel that
  is not a NaN, 262,112 half-float and 196,583 `RG11B10Float` channels of each texel type, and
  65,536 `RGB9E5Float` texels). Vulkan bounds the instructions by their definition (`round(clamp(c)
  * scale)` and `c / scale`): a packed code is apart only where `clamp(c) * scale` lies within its
  `float` rounding of a half-integer. An sRGB code is within one of Metal's, whose encode takes the
  byte of its table's step.
- `metal2vulkan-degrade-device-fragment-runs` (precision). `PrecisionNote::DeviceFragmentRuns`: A
  fragment function that writes memory (`StageInterface::writes_memory`) in a render pipeline of
  more than one sample, which the pipeline's compile records on its fragment stage, decided by the
  sample count and the function's writes alone. It runs as many times per pixel as the device runs
  it, each run reading the pixel's whole coverage as `[[sample_mask]]`, so its writes repeat as
  often as the device's runs, and whatever it derives from its own writes across runs follows the
  device's count too, its stored colours and `[[sample_mask]]` output included, not only memory.
  An Apple M3 Max was measured to run such a function once per covered sample: `a2c_report` at
  four samples (the conformance case `a2c-off-4-alpha-50`), which writes memory and reads
  `[[sample_mask]]` with none of section 5.5's attributes, and `multisample_counter` at two and
  four samples, which also declares a sample-qualified varying it never reads; and at four samples
  a function that counts its runs and takes no other input, into `R32Float` without a blend and
  under one of factors one and one (`probes/float_blend_runs_and_nans.m` in the conformance crate),
  every sample covered. Documented Metal names no count (MSL section 5.5 makes a function run per
  sample only for a sample-qualified input, `[[sample_id]]` or `[[color(m)]]`). Vulkan runs a
  fragment shader without sample shading at least once per pixel and more where the device chooses
  (vkspec 35.5).
- `metal2vulkan-degrade-device-occlusion-count` (precision). `PrecisionNote::DeviceOcclusionCount`:
  A `Boolean` or `Counting` visibility result (`set_visibility_result_mode`), the static note
  `RenderCommandEncoder::VISIBILITY_NOTE` on every device. The count is the device's occlusion
  query's, precise for `Counting`, where Metal documents "the number of samples that passed depth
  and stencil tests". Vulkan does not hold devices to one count ("Occlusion Queries"): a device may
  kill fragments before rasterization, which then count nothing, and may count the samples that pass
  once for each colour output (an Iris Xe under ANV does: the attached colours the fragment function
  writes decide it, a colour whose write mask is none among them); and where
  `earlyFragmentMultisampleCoverageAfterSampleCounting` is false, a fragment function with early
  fragment tests may shade and drop coverage before the samples are counted. No bound against
  Metal's count is measured. Cost: a count can differ from Metal's, and a `Boolean` result with it,
  where a sample is killed, dropped or counted once per colour output. Vulkan's words: "Setting
  VK_QUERY_CONTROL_PRECISE_BIT does not guarantee that different implementations return the same
  number of samples in an occlusion query."

## 10. Accepted differences

Where the runtime answers otherwise than Metal on purpose, the difference is listed here. Most
carry no degrade notice, since nothing is slower or approximate for them; an entry whose answer is
the device's own names the static note its stage records. Most are answers Metal leaves undefined
or ends the process for, and answers the runtime adds beyond Metal's API. The rustdoc of each item
named states the rule in full.

**Draws**

- **A vertex function's `[[render_target_array_index]]` and `[[viewport_array_index]]` are stored
  as the function writes them.** Metal requires the same value at every vertex of a primitive;
  where a program breaks that, the layer or viewport is the device's choice. Metal leaves such a
  primitive undefined ("If values differ, the behavior and value passed to the fragment function
  are undefined.", the Metal Shading Language specification), and Vulkan asks the same value
  of `Layer` and `ViewportIndex` at every vertex of a primitive
  (VUID-VkPipelineShaderStageCreateInfo-stage-02596 and -02597).
- **A point near the viewport's edge or the clip volume is clipped or culled by the device's own
  rule**: its `pointClippingBehavior` and the driver's handling of the viewport. Metal states no
  clipping rule for a point (`MTLPrimitiveType.point`; the MSL specification's `[[point_size]]`).
  Measured, Metal on an Apple M3 Max keeps a point whose centre lies within 1.5 w of the
  viewport's centre and covers its square whole, past the viewport's edge, where lavapipe covers
  no pixel whose centre lies on or past that edge and culls no point at the clip volume (the
  conformance case `point-viewport-coverage`).
- **A vertex without a place is the device's own clipper's.** A position of `w` 0, of four zeros
  or of an infinite `x` has no place in the target, and neither Apple's documentation nor
  Vulkan's specification says what its point, line or triangle covers. The runtime hands the
  device the position as the function wrote it. Measured (the conformance case
  `positions-at-no-place`), Metal on an Apple M3 Max draws nothing of a primitive with a vertex of
  four zeros, and so do a Radeon 780M, an RX 7900 XTX and an Iris Xe. NVIDIA's driver on an RTX
  2080, an RTX 3090 and an RTX 5080 draws such a point beside the viewport's centre and the line
  and the triangle towards it, and lavapipe the point at the target's first pixel and the line
  towards it. A line towards an infinite `x` reaches the target's edge on that Mac and covers
  nothing on these devices. A line towards a `w` of 0 covers the pixels beside Metal's on an Iris
  Xe, NVIDIA's cards and lavapipe. A NaN in any lane draws nothing on every one of them.
- **A filled primitive reaching past a viewport whose edge crosses a pixel is covered at that edge by
  the device's own rule.** Metal states only that "fragments that lie outside of the viewport are
  clipped" (`MTLRenderCommandEncoder.h`, `setViewport:`), not which a pixel the viewport's edge
  crosses is. Measured (the conformance case `fractional-viewport-coverage`), Metal on an Apple M3
  Max covers every pixel the viewport overlaps, a pixel it holds only part of included, and so do
  RADV on an RX 7900 XTX, two Radeon 780Ms (1002:15bf, 1002:1900) and an RX 550, and NVIDIA's driver
  on an RTX 3090, an RTX 2080 and an RTX 5080. Two devices differ. lavapipe covers such a pixel only
  where its sample lies in the primitive clipped to the viewport (344 elements). The Iris Xe (ANV)
  covers every pixel the viewport's near edges cross, as Metal does, and no pixel its far edges
  cross: where that pixel's sample lies outside the viewport or on its edge, this is the difference
  (240 elements); where the sample lies inside, it is a driver bug, a known gap of the runtime (its
  README, Known gaps of render encoders).
- **A line's tie-break is the device's own.** Lines draw at one sample a pixel by Bresenham's rule,
  which is Metal's (`bresenhamLines`, the runtime's floor): the pixels whose diamond the line exits,
  each within the one pixel Vulkan allows an implementation
  (`PrecisionNote::DeviceLineRasterization`). Vulkan's diamond is open (`|p - x| + |q - y| < 0.5`),
  so a line that only touches a diamond's vertex exits neither diamond the vertex joins, and no
  Vulkan control decides which pixel a conforming driver covers there. Measured, where a line of the
  conformance case `primitive-type-restart-indices` runs through the boundary point (3.5, 1.0),
  Metal on an Apple M3 Max covers the lower pixel and NVIDIA's driver on an RTX 5080 the upper.
- **The triangle fill mode of raw value 2 fills the triangle on a device without point polygons.**
  `MTLTriangleFillMode` declares `Fill` (0) and `Lines` (1) alone (`MTLRenderCommandEncoder.h`),
  and Apple's OpenGL renderer sends 2 for `glPolygonMode(GL_POINT)`. Measured, Metal draws a
  triangle's vertices as points of one pixel under it on an Apple M3 Max and an Intel UHD Graphics
  630, and fills the triangle on an AMD Radeon Pro 5300M. The runtime draws the points
  (`RenderCommandEncoder::set_triangle_fill_mode`; the conformance case
  `private-render-state-fill-points`) but on a device without `fillModeNonSolid`, or a
  portability-subset one without `pointPolygons`, where it fills, and says so
  (`Device::supports_triangle_fill_mode`); and, for a mesh function's triangles and for patches, on
  one without `maintenance5`, which gives a point no module sizes the size 1.
- **A memory-writing fragment function runs as many times as the device runs it.** An Apple M3
  Max was measured to run a memory-writing fragment once per covered sample (`a2c_report`, which
  reads `[[sample_mask]]`, and `multisample_counter`, which declares a sample-qualified varying it
  never reads; no measured one has neither); documented Metal names no count; here the count is the device's, for its memory writes and for anything it derives from
  them across runs, stored colours and sample mask included. The pipeline's fragment stage records
  `PrecisionNote::DeviceFragmentRuns` (section 9). The conformance case `a2c-off-4-alpha-50` records
  four runs of a fully covered pixel at four samples on an Apple M3 Max, and compares the runs word
  as nonzero alone.
- **A sample's run that discarded changes no memory behind its `discard_fragment()`.** The Metal
  Shading Language Specification, version 4.1, section 6.11.1.3: "The fragment will discard the
  fragment output and discard all writes to buffer or texture after discard_fragment." An Apple M3 Max
  (macOS 27.0.1) lands the atomics behind the discard of a function that reads `[[sample_id]]` and
  `[[sample_mask]]` and does nothing across its quad after it, one for each discarded sample, and
  drops them where a derivative follows the discard. Here they are dropped in both. The conformance
  case `draw-facts-sample-passes` compares the second, and writes ahead of its other discards.
- **Two mesh draws of an indirect command buffer with no barrier between them reach a buffer in the
  device's own order.** Metal orders the memory of two draws of a pass by a barrier alone
  (`MTLIndirectRenderCommand`'s `setBarrier`), so what the second one's object function reads of
  what the first one's mesh function stores is defined on neither side. An Apple M3 Max reads the
  words from before both in each of 30 runs, and a device that finishes the first draw first reads
  the first one's. The conformance case `mesh-commands-unordered-draws` compares every word but the
  target's under this entry; those with a barrier compare all of them.
- **A function that gives a command a pipeline state its pass does not take ends the execution, and
  nothing else.** Metal leaves a draw whose state has other attachment formats or another sample
  count than the pass undefined, and draws the execution's other commands. Here none of that
  execution draws, the rest of the pass and of the command buffer does, and
  `CommandBuffer::take_refused_executions` answers why. A word that names no live state draws
  nothing, where Metal reads a state that is gone.
- **A `Boolean` visibility result is any nonzero word.** Metal documents a
  nonzero result where a sample passed the depth and stencil tests and 0 where none did
  (`MTLVisibilityResultModeBoolean`); an Apple M3 Max writes 1. Here a `Boolean` mode writes what
  the device's occlusion query gives without `VK_QUERY_CONTROL_PRECISE_BIT`, nonzero exactly where
  a sample passed: often the count of samples, which no program can rely on
  (`RenderCommandEncoder::VISIBILITY_NOTE`, section 9). The conformance cases `visibility-boolean-*`
  compare its word as nonzero alone.
- **A pass whose `visibilityResultType` is `Accumulate` adds its results into their words, as
  an Apple M3 Max does, on every device.** Metal on a Radeon Pro 5300M and a UHD Graphics 630
  answers `Accumulate` as `Reset`, Metal on an M3 Max adds, and the runtime adds on every device.
  `MTLRenderPass.h` documents
  `MTLVisibilityResultTypeAccumulate` in one sentence: "Accumulate visibility results data across
  multiple render passes." Measured (the conformance cases `visibility-*-accumulate*`), Metal on
  an Apple M3 Max (macOS 27.0.1) adds a `Counting` result into the word's low 32 bits, wrapping
  there and keeping its high 32 bits, and ORs a `Boolean` one into it, while Metal on an AMD
  Radeon Pro 5300M and an Intel UHD Graphics 630 (macOS 26.7.1) writes the result in place of the
  word, as `Reset` does. The runtime adds and ORs as the M3 Max does, the documented accumulation,
  through a kernel of its own after the pass's rendering
  (`RenderCommandEncoder::set_visibility_result_mode`); a guest that expects the Intel Macs'
  answer reads the sum of its passes instead of the last pass's count. The
  `visibility-*-accumulate*` conformance rows are equal to the M3 Max's recordings.
- **`Disabled` leaves the word at its offset as it is.** Apple's documents do not say what the
  offset beside `MTLVisibilityResultModeDisabled` means. Observed on one GPU and one macOS version
  (an Apple M3 Max, macOS 27.0.1), a `Reset` pass that sets a mode and then, as its last, `Disabled`
  at a word it did not count ends with 0 in that word, over an older pass's count or the program's
  own bytes; in other passes of that shape, drawn by lot, most with a memory barrier right ahead of
  that `Disabled` and a draw behind it, Metal kept the word. We infer that the driver decides it and
  no rule of Metal's. The runtime writes nothing there (the runtime's README, visibility results).
  The conformance case `visibility-counts-beside-disabled` records 27 such rows and 48 in which
  Metal keeps every word.
- **A render pipeline state whose fragment function writes depth, with no depth attachment format,
  is made, and its depth output goes nowhere**, where the driver of an Apple M3 Max (macOS
  27.0.1) refuses it outside the private OpenGL mode with "depthAttachmentPixelFormat is not valid
  and shader writes to depth" (the probe `metal2vulkan-conformance/probes/opengl_mode.m`), a
  refusal no Metal document states (`MTLRenderPipeline.h`, `depthAttachmentPixelFormat`).
- **A fragment input wider than its vertex output reads 0 in the lanes past the output's**, behind
  a vertex function whose module states `agx.allow_mismatched_component_counts` as 1
  (`LoweringInputs::widened_varyings`). Metal makes that pipeline and leaves those lanes
  undefined: measured on an Apple M3 Max under macOS 27.0.1 (26A434), 150 such lanes
  read 147 distinct values, none of them written by the function.
- **`MTLDepthClipModeClamp` clamps every depth to the viewport's**, as Metal's header states it. An
  M3 Max under macOS 27.0.1 clamps the depth a plain fragment function leaves to the rasterizer and the
  one a function writes. Where the fragment function has a `discard_fragment()` or writes a
  `[[sample_mask]]`, or the pipeline enables alpha to coverage, it tests and stores the depth of a
  primitive outside the viewport's `znear` and `zfar` as it is, cut to 0 and 1 alone. Over a viewport
  from 0 to 1 the two are the same. Held by the conformance case
  `depths-past-both-ends-of-a-viewport`.
- **A sample a fragment leaves out touches neither depth nor stencil**, also where the fragment writes
  a depth. A fragment function leaves samples out by the `[[sample_mask]]` it writes, or by its alpha
  where the pipeline enables alpha to coverage. Such a sample keeps its colour, depth and stencil here,
  as Vulkan states it. Measured on an M3 Max, a function that also writes a `[[depth(any)]]` runs a
  stencil operation for such a sample: the stencil test's failure operation where that test fails, and
  the depth test's failure operation otherwise, also where the depth would pass. Colour and depth stay
  there too, and so does everything where the function writes no depth. With
  `[[early_fragment_tests]]` and a `discard_fragment()` in the function, the M3 Max also writes the
  samples that an alpha of 0 leaves out; here they stay. Neither Apple's page for
  `alphaToCoverageEnabled` nor the shading language's text says which it should be. Held by the
  conformance case `tests-of-samples-left-out`.

- **A fragment function's `threadgroup_barrier` waits for the fragments of the caller's SIMD-group
  alone.** A counter in device memory read behind the barrier may not hold the adds of fragments
  outside the caller's SIMD-group. The Metal Shading Language specification has every thread of a
  threadgroup that executes a fragment function reach the barrier before one goes on (table 6.12), and
  names nowhere which fragments a threadgroup holds. Vulkan has no wait between fragments of different
  subgroups. The memory it names is ordered among all fragments. On a device whose
  `subgroupSupportedStages` does not list the fragment stage there is no wait at all, and the function
  is refused (`SubgroupOperations`), as one with a `simdgroup_barrier` is.
- **A fragment that fails its stencil test changes no color attachment.** Apple's page for
  `MTLStencilDescriptor.stencilFailureOperation` says it: "When the stencil test fails for a pixel,
  its incoming color, depth, or stencil values are discarded." An Apple M3 Max does otherwise in one
  form: a fragment function that reads a color attachment (`[[color(0)]]`) and writes a buffer, in a
  pass of four samples and two color attachments. There the second attachment takes the failing
  fragment's color in each sample the fragment covers but the first, while the first attachment and
  the stencil hold what the test left. The runtime keeps the test's result in both. Without the read,
  without the write, or at one sample, Metal does too.

**Resource IDs and identifiers**

- **A nil, stale or forged texture or sampler ID reads a defined element.** A texture ID no live
  texture holds reads a null descriptor: zeros, 0 to its size and level queries, and its writes
  dropped. A sampler ID no live sampler state holds samples through its array's default sampler,
  nearest and clamped to the edge, and a comparison through it answers 0. The Metal Shading
  Language leaves every member function of a null texture undefined (section 6.13.18), and
  Metal's read through a stale or forged ID is undefined.
- **Two live textures with one ID: a function reads the holder**, the texture placed there last.

**Render passes**

- **The runtime's `DontCare` store writes what the pass rendered** (`metal2vulkan-runtime`'s
  render encoder stores a `DontCare` attachment as it stores a `Store` one, its README's render
  passes). Apple's page for
  `MTLStoreAction.dontCare`: "The GPU has permission to discard the rendered contents of the
  attachment at the end of the render pass, replacing them with arbitrary data." and "Some GPUs
  may still store the contents back to the texture, but you can't rely on that behavior. You need
  to assume that GPU discarded the texture's contents." `MTLRenderPass.h` states only that it is
  the default store action. An Apple M3 Max on macOS 27.0.1 leaves the texels of a texture over a
  buffer as they were before a clearing pass; the runtime stores the clear there. The bytes
  of the buffer outside the texels keep what they held on both.

- **A barrier over the render targets orders what it names, as a Mac2 GPU's does.** The Metal
  Feature Set Tables give `MTLBarrierScopeRenderTargets` to Mac2 GPUs, not to Apple GPUs, and an
  M3 Max (macOS 27.0.1) orders nothing with it: a draw after one that samples its own pass's color
  attachment's texture reads the texels from before the pass, whatever the pass's load action or
  draws wrote before the barrier. The runtime orders the draws before such a barrier ahead of the
  next draw that reads an attachment of the pass, which reads what they rendered (the runtime's
  README, Render encoders). A draw whose vertex, object or mesh function reads the attachment is
  ordered so too: the runtime pays the barrier before it by ending the rendering around one global
  barrier, as no barrier inside a rendering reaches a stage before the fragments'
  (`VUID-vkCmdPipelineBarrier2-srcStageMask-09556`). No conformance case holds the order, as no
  Apple GPU has such a barrier; the runtime's device tests do.
- **A draw that reads its own pass's color attachment with no barrier reads, at the pass's first
  such draw, what the load and the draws before it rendered**: the runtime orders them ahead of
  that draw (the runtime's README, Render encoders). Metal defines no answer here, and the Macs
  disagree: an M3 Max (macOS 27.0.1) read the texels from before the pass at every pixel, in a
  pass that clears too; an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 (macOS 26.7.1) read
  the earlier draw's texels at 98.6% and 99.99% of the pixels, and at all of them after a barrier
  over the render targets; the rest read the load's or the clear's texels. A draw whose vertex
  function reads the attachment reads so too, at the pass's first such draw; a texel a later draw
  of the pass writes with no barrier before a vertex function's read of it races that read, on
  Metal and in Vulkan alike, and neither defines what the read returns there.
- **A loaded pass into a converted two-plane YCbCr texture stores the box its draws cover.** A
  pass whose load action is `Load` into a texture of `YCBCR8_420_2P`, `YCBCR8_422_2P`,
  `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P`, `YCBCR10_444_2P` or an `_sRGB` twin of one
  held as its planes stores codes inside the box its draws' scissors cover, clipped to its area, a
  4:2:0 chroma plane over that box rounded out to even, and keeps every other code
  (`metal2vulkan-runtime`'s README, its known gaps
  of two-plane textures). Measured on an Apple M3 Max (macOS 27.0.1), Metal stores every texel of
  each 32 x 32 tile the draws touch: a texel of such a tile outside the box holds there Metal's
  store of the colour its load read, which can differ from the code it held (an `x420` word's six
  low bits are 0 after the store), and here its own code. The conformance cases
  `ycbcr-converted-targets-x420-601-partial` and
  `ycbcr-converted-targets-420v-601-partial`, which draw through a 4 x 4 scissor at (40, 40) over a
  loaded 128 x 128 texture, compare the codes inside the box exactly and hold each code of the rest
  of its tile to Metal's or to the loaded one under this entry, as the cases
  `ycbcr-converted-targets-*-load-draw` do the columns of their second tile past the 33 they draw. A texel outside every tile the draws touch
  keeps its code on both, and a loaded pass with no draw stores nothing on both (the conformance
  case `ycbcr-converted-targets-420v-601-load`). The box is the scissors', not the fragments': a
  texel inside it that no fragment wrote holds here the store of its loaded colour, which can
  differ from its code; every recorded loaded case draws a full-screen triangle through its
  scissor, so whether Metal stores a tile that a draw's scissor reaches and none of its fragments
  covers is not recorded.

**Heaps and memory**

- **A kernel's read up to 63 bytes past the end of a short-bound constant buffer argument may
  return that memory's own bytes instead of zero.** On a device that binds constant-space
  arguments as uniform buffers (`DeviceProfile::binds_constant_buffers`), robust buffer access 2
  checks a uniform view's range rounded up to the device's
  `robustUniformBufferAccessSizeAlignment` (at most 64 bytes there), so a read past the binding's
  end within that rounding returns the bytes that lie there in the same block or heap, another
  buffer's or texture's the program placed beside it, where the storage form reads at most 3 such
  bytes. Never another device's: a view in memory whose length is not a multiple of 64 bytes
  reads through a storage buffer. Metal leaves the read undefined.
- **The runtime answers as a Mac that keeps no texture compressed**, as a Mac with an Intel or
  AMD GPU keeps none, where an Apple silicon Mac's GPU keeps textures losslessly compressed: a new
  texture reads zero until written (the runtime's README, Textures), where an Apple silicon Mac's
  new `Private` texture reads zero or the compressed texture's fixed pattern, and a GPU blit
  through any texture keeps its bytes, where Apple's blit through a compressed texture writes some
  formats' canonical encoding. Metal leaves a new texture's contents undefined. The conformance
  suite's venue on the runtime presents no compression, so the answers such a Mac gives hold
  there.
- **The runtime's heap texture size and alignment are the device's own** (`metal2vulkan-runtime`'s
  `Device::heap_texture_size_and_align`, its README's textures): the device's own image
  requirements, not Metal's, the size rounded up to and the alignment raised to the device's
  `bufferImageGranularity`, so a buffer placed by the same answers never shares a granularity page
  with the texture. The answers differ by device, so the consumer places by this device's. A texture
  buffer's size is Metal's, its texels' bytes, the width times a texel's, at Metal's alignment of 16
  raised to the device's texel-buffer offset alignment for the format where that is larger
  (`Device::minimum_texture_buffer_alignment`). Every heap texture's alignment is raised to the
  device's `nonCoherentAtomSize` (64 on every lab card), so no two resources placed by the answers
  lie in one line of memory. The conformance suite does not compare the two
  numbers with Metal's; it holds each answer to three steps: (1) the alignment is a power of two;
  (2) a Private descriptor's texture is made at offset `align` in a heap of `align + size` bytes;
  (3) there, level 0's first slice written from a buffer reads back unchanged. A Shared descriptor
  is held to the same steps in a heap of a Shared block where the runtime makes it there (on a
  device without unified memory always, as an image of its own; on one with it where the
  device's image takes the Shared memory type), and to step 1 where its placement there is
  `Gap::HeapTexture`. A Managed or
  Memoryless descriptor is held to step 1 alone, as no heap of either mode is made. A descriptor
  whose bytes the runtime does not move (depth and stencil both, multisample, `Depth32Float`) is
  held to steps 1 and 2.
- **Apple's private texture usage bits are kept** in `TextureUsage` (`NO_CONCURRENT_ACCESS`,
  `VIDEO`, `BLOCK_WRITES_ONLY`).
- **A pipeline state's `allocatedSize` is the bytes of its translated SPIR-V**
  (`metal2vulkan-runtime`'s `ComputePipelineState::allocated_size` and
  `RenderPipelineState::allocated_size`): a compute state's kernel module, a render state's
  stages' modules summed, taken as a number when the state's content is made. It is our code's
  size, not the driver's compiled binary, which the runtime does not measure, so it is not Metal's
  number for the same state, and the conformance suite does not compare the two. No variant the
  runtime makes later for a dispatch or a pass counts, so a state's answer never changes once it
  is made.
- **A heap's buffer and texture over the same bytes alias them, in the device's layout**, not
  Apple's tiled or compressed one.
- **The runtime's Managed copies read the consumer's bytes when the GPU reaches them**
  (`metal2vulkan-runtime`'s `Buffer::did_modify_range`). A Managed buffer with a device copy (on a
  device that is neither integrated nor a CPU) takes its named ranges into that copy at the first
  commit, on any queue, of a command buffer whose encoders name it, by device copies ahead of that
  command buffer's commands. The copy reads the bytes as they are when the GPU runs it, so a write the
  consumer makes after the commit and before then may be seen. Metal leaves it undefined: an Apple
  M3 and an Intel UHD 630 take the bytes when the GPU reads them, an AMD Radeon Pro 5300M at the
  commit. That 5300M takes a named range at the first commit whose encoder binds its buffer (a
  dispatch of a zero grid included) and none at a commit that binds nothing, as the runtime does.
  For a range named, that 5300M uploads the whole buffer while the GPU has not written it;
  the runtime does so for a buffer of at most `WHOLE_COPY_IN` bytes, and takes the ranges named
  alone of a longer one (the runtime's README, Memory blocks and buffers).

**Function constants**

- **A function constant the request leaves undefined reads as zero.** A value computed from it
  alone is its type's zero (an `and`, `or` or `mul` with a constant that decides it is that
  constant), and a branch or `select` on one takes its false way; a value it meets with one the
  run computes is computed with that zero. A vector or struct it fills in part keeps every other
  lane and member: `float4(c, 0, 0, 1)` is `(0, 0, 0, 1)`, as Metal writes the lanes that have a
  value (an M3 Max under macOS 27.0.1, the probe `undefined_constant_parts.m`). So does a
  program-scope struct, array or vector: `constant S s = { a, b };` with no value for `b` keeps
  `s.x`. As Metal's, `is_function_constant_defined` is false for it and an argument gated on it,
  negated or not, is absent. Metal makes the same pipeline of a specialized function (made with
  constant values, none among them too, or by `newFunctionWithDescriptor:`), and its reads of the constant vary from read to read: on an M3
  Max under macOS 27.0.1 it read `u + 3` as 0, `u * 7 + 1` as 1, `u == 0 ? 111 : 222` as 222 and
  `b ? 5 : 6` as 5. The compile is the same for a function made by `newFunctionWithName:`, which
  Metal makes no pipeline state of where its function declares a constant: its creation ends the
  process at every stage ("function ko cannot be used to build a pipeline state. Use
  newFunctionWithName:constantValues:... to get the specialized function"), whether the constant
  is required, read only where `is_function_constant_defined` says, or only gates an argument.
  `FunctionDescriptor::needs_specialization` answers it (`FunctionDescriptor::specialized` and the
  function's `function_constants_dictionary`); the runtime does not ask it and makes the state,
  each constant without a value reading as above. A linked function keeps its own rule (section
  3, "Linked functions: names and constants").
- **A required constant the request leaves without a value is undefined, not emulated.** Apple's
  `MTLFunctionConstant.required` page says such a constant needs a value to specialize the
  function, yet Metal makes the function and its pipeline state without one, and runs it (an M3
  Max under macOS 27.0.1, the probe `undefined_function_constant_values.m`, cases `set0` and
  `ib/*`). What a program computes from that constant is undefined, and the translation does not
  emulate what Metal happens to compute: it reads the constant as above, so where a branch on a
  value derived from it decides the way, the way taken may differ from Metal's. Where the
  structure that reading leaves cannot be lowered, the request is a typed refusal. The case seen:
  a kernel whose explicit imageblock argument is gated on a bool derived from the constant, and
  whose body still reaches the imageblock on the way taken, is refused
  `Unsupported{Imageblocks}` with `ImageblockCause::Missing`. With a value, the same kernel
  compiles. The probe's `kib` is such a kernel: Metal, with no value, ran its other way.
- **A read through a buffer or argument buffer that a function constant removes reads as null.**
  Section 5.8.1.2 of the Metal Shading Language Specification says, in whole: "You can declare an
  argument to a graphics, kernel, or other user function with the [[function_constant(name)]]
  attribute to identify that the argument is optional. The name attribute refers to a function
  constant variable. If the value of the function constant variable given by name is nonzero or
  true (determined during creation of the pipeline state), the declaration of the argument is in
  the function signature. If the value of the function constant variable given by name is 0 or
  false, the argument is not declared in the function signature. If name refers to a function
  constant variable that has not been defined (determined during the creation of the pipeline
  state), the behavior is the same as if the value of is_function_constant_defined(name) is
  false." The specification defines no read of an argument that is not declared. The translation
  reads such an argument as the null reference, through which a load reads zero. A pointer member
  loaded through it is the null pointer. A texture or sampler member loaded through it, or through
  such a pointer, is the null handle: `is_null_texture` is true, a sample or read returns 0, and a
  write is dropped. A program on an M3 Max under macOS 27.0.1 observes otherwise:
  `is_null_texture` of such a texture member was false, a pointer member compared not equal to
  `nullptr`, and the store of a sample through the texture member was dropped, so its
  destination kept its earlier value. Both answers are outside what Metal defines.
- **A fast-math float operation of a NaN function constant and a value the run computes stores
  that NaN.** An `fadd`, `fsub`, `fmul` or `fdiv` that carries `nnan` (Metal's default fast math)
  and whose operand is a function constant bound to a NaN is `poison` in the AIR once the
  constants are bound, so any value is a correct answer for it. The translation answers the NaN
  operand, its bits unchanged, as it does for the same operation without fast math, where that NaN
  is Metal's answer. Metal answers a NaN for a fragment function's output of it on an Apple M3 Max,
  an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 under macOS 27.0.1. On the M3 Max a
  kernel's store of it writes nothing, `float` and `half` alike, and the memory keeps what it
  held, while the same kernel's store of the run value is written (the fixture
  `sfold_fast_poison`, case `2d9a7e3091e1f9d9`; the case stays out of the corpus, whose comparisons
  are exact).
- **A buffer a function reads only for an `fma` that a NaN function constant decides reflects as
  unused.** One NaN operand makes a fused multiply-add a NaN whatever the others hold, so the
  translation folds it, and the pipeline's reflection answers `isUsed` false for a buffer whose
  every read went into such an operation. Metal keeps the read, and answers true on an Apple M3 Max
  under macOS 27.0.1 (the conformance case `reflection-folded-operations`). No value the function
  computes differs by it.
- **A linked function's constant without a value reads as zero too**, where the function was made
  specialized (section 3, "Linked functions: names and constants"). Metal makes that pipeline,
  and its read is undefined: a kernel storing `x * scale + 1` of such a function stored nothing on
  an M3 Max under macOS 27.0.1.
- **A program-scope constant that the function constants make an integer division by zero reads as
  an undefined constant reads.** A static initializer's scalar integer division or remainder by
  zero (`udiv`, `sdiv`, `urem`, `srem`) has a result the AIR leaves undefined, and so does
  everything computed from it: the translation reads it as zero, and a branch or `select` on it
  takes its false way, as for a constant the request leaves undefined. Metal makes that pipeline
  on an M3 Max under macOS 27.0.1 and stores nothing of the quotient, nor of a value chosen by it;
  where a loop's trip count is computed from it, the kernel stores nothing at all (the probe
  `static_init_division.m`). A vector division with a zero lane is still
  `Unsupported{StaticInitializer}`, for the functions that read the constant and no other. A scalar float division by zero has its IEEE 754 value, as in
  Metal, in every math mode: `0 / 0` is the canonical NaN, where Metal's fast math, which leaves a
  NaN undefined, answers 0 (the probe `static_init_float_division.m`).

**Samplers**

- **A sampler of `minFilter` or `magFilter` 2 filters as nearest.** 2 is
  `MTLSamplerMinMagFilterCubic`, which the SDK headers, Apple's `MTLSamplerMinMagFilter` page and
  the Metal Shading Language specification do not declare, and no family, feature set or property
  tells a program about it. Metal makes a sampler state of it on every Mac measured, and what a
  sample through it reads is the Mac's: an Apple M3 Max (macOS 27.0.1) filters it over a footprint
  wider than one texel; a Radeon Pro 5300M and an Intel UHD Graphics 630 (macOS 26.7.1) read the
  nearest texel. No conformance case compares a value no document declares. The runtime makes the
  state and filters it as nearest on every device, the x86 Macs' answer: its device sampler and its
  sampler word are the nearest filter's (`SamplerMinMagFilter::Cubic`). A guest's raw 2 reaches the
  runtime as that variant. A constexpr sampler of `filter::bicubic` is another path, sampled
  through Metal's bicubic filter (section 1, `PushField::BicubicTexels`).
- **A constexpr sampler's own `bias(value)` is added to the level of every sample.** The Metal
  Shading Language specification (version 4.1, the table of sampler states) calls it "the
  level-of-detail (LOD) bias to apply before sampling", and Apple's feature set tables list
  "Sampler LOD bias" from the Apple10 family on. An Apple M3 Max, of the family before, was seen to
  make the pipeline and add nothing, which is no answer of Metal's. The translator adds the bias on
  every device, and the runtime's device tests hold the level.
- **A sampler state's `lodBias` is ignored.** It is the same row of Apple's tables, from the Apple10
  family on, and the runtime answers as an Apple9 GPU, which has no bias. Without Metal's validation
  layer an M3 Max (macOS 27.0.1) was seen to do the same: biases of 0.5, 1 and 2, and one of -1
  under a `lodMinClamp` of 1, moved no sample's level. The translator adds a state's bias where the
  consumer asks for it (`metal2vulkan-degrade-capped-lod-bias`).
- **A sampler state's `reductionMode` is read as the weighted average.** Apple's tables give
  "Sampler minimum and maximum reduction" from the Apple10 family on. Metal's validation layer
  refuses such a state on an M3 Max ("Use of minimum or maximum reductionMode requires device
  support"); without the layer that Mac (macOS 27.0.1) was seen to filter it as the weighted average,
  as the runtime does.

**Linked functions**

- **A reference of another type reads zero or its arguments' bits where Metal's read is
  undefined** (section 3, "Linked functions: types"). A parameter the reference passes nothing
  for reads zero, as Metal's read zero on an M3 Max under macOS 27.0.1 and on a Radeon Pro 5300M
  and a UHD Graphics 630 under macOS 26.7.1. An argument of another width passes its low bits to a
  narrower parameter, as the 5300M did for a `float` passed to a `half`, where the M3 Max and the
  UHD 630 left the parameter undefined (a kernel storing a value computed from it stored nothing);
  it passes its bits with zeros above to a wider parameter, and a result of another width or one a
  definition returning nothing gives passes the same way or reads zero, where the M3 Max stored
  nothing.
- **A reference passing a pointer for a value or a value for a pointer, a pointer of another
  address space, or an aggregate of another type is refused** (`Unsupported`,
  `Feature::Linking`), where Metal makes the pipeline: on the M3 Max each such read was undefined
  (the kernel stored nothing); on the 5300M a value for a pointer read the pointer's low 32 bits
  and a `constant` pointer for a `device` one read through it.

**Conversions**

- **A vertex attribute of a 32-bit integer format (`Int` to `Int4`, `UInt` to `UInt4`) read as
  `float` or `half` is each component's integer value.** Apple's documentation takes the cast
  ("Casting any `MTLVertexFormat` to a `float` or `half` is valid",
  `MTLVertexAttributeDescriptor.format`) and does not say what it reads: the value is our reading of
  a cast, and what Metal reads of the 8- and 16-bit formats. Metal on an Apple M3 Max (macOS
  27.0.1) makes no pipeline state of it; the runtime makes one. The device rounds a value `float`
  does not hold.
- **`air.convert` with a rounding (`.rte`, `.rtz`, `.rtp`, `.rtn`) and `.sat` after its types is
  honored in a compute pipeline of OpenCL mode and is the conversion its types name elsewhere.**
  Apple's OpenCL compiler spells these on every `convert_<type>[_sat][_<mode>]`.

  In OpenCL mode (`ComputePipelineDescriptor::open_cl_mode_enabled`) Metal honors them. Measured
  over OpenCL C of our own, one work-item per operand (probes on a Radeon Pro 5300M and a UHD
  Graphics 630, both macOS 26.7.1):

  | Form, OpenCL mode | Radeon Pro 5300M | UHD Graphics 630 | Runtime |
  |---|---|---|---|
  | integer of 8 to 64 bits to `float`, `.rtz`, `.rtp`, `.rtn` | rounded as named | rounded as named | rounded as named |
  | `float` to an integer of 8 to 64 bits, `.rte`, `.rtp`, `.rtn` | rounded as named, then clamped where `.sat` | as the 5300M, but a `uint` of 2^31 or more is `0x7fffffff` and a `uchar` with `.sat` above 127 is 127 | rounded as named, then saturated (the 5300M's answer) |
  | integer to integer, `.sat` | clamped to the destination's range | clamped to the destination's range | clamped to the destination's range |
  | a `half` side, any suffix | no pipeline | no pipeline | the conversion its types name |

  An integer to `float` by `.rte`, a `float` to an integer by `.rtz`, and an integer to an integer
  with a rounding and no `.sat` are the conversion their types name on both, as on the runtime.
  Neither creates a pipeline of OpenCL mode for a conversion with a `half` side (its library
  compiles), so no Metal answer exists for one, and the runtime makes the pipeline. The device has
  no directed conversion (Vulkan's integer-to-float conversion rounds in a direction of its own,
  its float-to-integer one truncates), so the runtime builds each exactly: a `float` is rounded to
  an integral value (`RoundEven`, `Ceil`, `Floor`) before the conversion, and the device's
  conversion of an integer to `float` moves one unit in the last place where it lies on the wrong
  side of the integer.

  Outside OpenCL mode Metal's compilers do not answer them alike. Measured over the owned fixture
  `kernel_convert_rounding_modes`'s edge values, one kernel per form (probes on a Radeon Pro 5300M
  and a UHD Graphics 630, both macOS 26.7.1, and on the M3 Max, macOS 27.0.1), the runtime differs
  from a Mac in three places:

  | Form | M3 Max | Radeon Pro 5300M | UHD Graphics 630 | Runtime |
  |---|---|---|---|---|
  | float to integer, `.rte` | rounds to nearest even | truncates | no pipeline | truncates |
  | float to `half`, `.rtz`, `.rtp`, `.rtn` | `.rtz` as named; no pipeline for the others | nearest even | as named | nearest even |
  | float to integer, `.sat` | an unsigned destination keeps a negative's wrapped bits; a `long` of an infinity is 0, past its range wraps | an 8-bit destination is not clamped; a `long` is clamped to `int`'s range | no pipeline | clamps, as its conversion without the suffix |

  Everywhere else every Mac that creates the pipeline answers the conversion without the suffix,
  which is no difference: an integer to `float` or `half` by any rounding is rounded to nearest
  even (the M3 Max creates no pipeline for a directed one), an integer to an integer with `.sat`
  wraps (the M3 Max creates none), and a float to an integer by `.rtp` or `.rtn` truncates on the
  5300M (the others create none). The M3 Max's compiler service exits on the forms it does not
  compile, where the runtime compiles them all.
- **`vstore_half` and `vstorea_half` with a rounding (`_rtz`, `_rtp`, `_rtn`) store each lane as the
  device converts a `float` to `half`, to nearest even.** Measured over 32 values among them ties,
  overflows past the largest `half`, subnormals and zeros, with the `vstore_half4` forms alike
  (probes on the M3 Max, macOS 27.0.1, and on a Radeon Pro 5300M and a UHD Graphics 630, macOS
  26.7.1):

  | Form | M3 Max | Radeon Pro 5300M | UHD Graphics 630 | Runtime |
  |---|---|---|---|---|
  | `vstore_half_rtz`, `_rtp`, `_rtn` (`70000.0` by `_rtz`) | as named (`0x7bff`) | nearest even (`0x7c00`) | nearest even (`0x7c00`) | nearest even (`0x7c00`) |
- **A float past an integer's range converts to the integer's nearest bound, a `long` of an infinity
  too, where Metal's is 0.** MSL states two answers of a conversion from a floating-point type to an
  integer (MSL 8.6): it rounds toward zero, and a NaN converts to 0. Metal's compiler spells every
  such conversion of MSL as an `air.convert` call (measured over `int`, `uint`, `static_cast` and
  two-lane vector forms of `float` and `half`, in a kernel and in fragment functions, with fast math
  on and off: a probe, Metal compiler 32023.922), which the runtime converts so, and which takes a
  value past the destination's range to its nearest bound. Metal on the M3 Max (macOS 27.0.1)
  answers the same at every width from `char` to `ulong`, from `float` and from `half`, but converts
  either infinity to a `long` as 0, where `ulong` of +inf is its maximum (conformance case
  `nan-to-integer-conversions`). A plain LLVM `fptosi` or `fptoui`, which Metal's compiler does not
  emit, is Vulkan's `OpConvertFToS` or `OpConvertFToU`, whose result for a NaN or a value its
  integer cannot hold SPIR-V leaves undefined: the device's own.
- **A vector of `long` or `ulong` converted to a vector of `bool` is false where a number is zero and
  true elsewhere, where Metal's answer does not depend on the numbers.** MSL converts zero to false and
  any other number to true. Metal on an Apple M3 Max (macOS 27.0.1) answers `bool2`, `bool3` and
  `bool4` of a `long` vector with true in every lane and of a `ulong` vector with false in every lane,
  zeros and others alike; its `bool` of one `long` or `ulong`, and its vectors from every other type
  of a number, are MSL's (conformance case `fixture-forms-number-conversions`).
- **A `bfloat` vector of eight or sixteen lanes made from `float` holds the numbers, where Metal's may
  hold other ones.** In a kernel that makes a `half` vector of the same numbers too, Metal on an Apple
  M3 Max (macOS 27.0.1) gives the `bfloat`s the `half`s' bits, so 0.5 reads as 2^-15. In a kernel that
  makes the `bfloat`s alone they hold the numbers (conformance case
  `fixture-forms-wide-conversions`).

**Inline assembly**

- **An empty `asm volatile("")` is no compiler barrier.** It is the one inline assembly MSL
  accepts (a template, an operand or a clobber is an "illegal asm statement"), and it assembles to
  no instruction: the translator drops its call, `asm sideeffect "", ""` of type `void ()`, with
  no notice. In Metal it acts on the compiler alone: no memory access moves across it, and a loop
  that holds it is kept. Only a racy spin loop over plain (non-atomic) memory can tell the
  difference, and MSL's memory model leaves that loop undefined; a loop with a visible effect runs
  every iteration either way. Any other inline assembly, which only hand-written AIR can hold, is
  refused where an entry reaches it (`Feature::InlineAsm`).

**Kernels**

- **A float reduction or scan inside a branch answers over the lanes in the branch**, also where the
  function already took it of the same value. The Metal Shading Language specification has a SIMD-group
  function answer over the active threads. Measured on an Apple M3 Max (macOS 27.0.1), Metal
  answers a repeat inside a branch or a loop of a `simd_sum`, a `simd_max`, a prefix sum or a
  `quad_sum` of the same float value with the first one's result, over every lane, with fast math
  and without it; a sum of integers, a vote, a ballot, `simd_broadcast_first` and a float sum of
  another value it answers over the lanes in the branch, as the translator does (the conformance
  cases `fixture-workloads-repeated-sums` and `fixture-sums-in-a-branch`).
- **A buffer argument a kernel only reads is read-only memory to the device** where the AIR
  declares the argument unaliased (the `air-buffer-no-alias` attribute, which the AIR of Metal's
  current compiler carries on every buffer argument) and no store, atomic, volatile or coherent
  access of the kernel reaches it, through the argument or through a pointer its address may come
  back as: its views are decorated `NonWritable`, and under the identity domains (the runtime)
  its device-address loads go through `NonWritable` places. Under the identity domains a `constant`
  buffer argument is read-only memory too, whether or not the AIR declares it unaliased: Metal's
  `constant` address space is read-only. So is the memory any function loads through a `constant`
  pointer it loaded from memory (a member of an argument buffer), by the type of the load's own
  pointer: such a load goes through a `NonWritable` place unless it is volatile, atomic or coherent.
  A dispatch that binds memory to such an argument, or reaches it through such a pointer, and
  writes it through another argument or pointer may read those bytes as they were before its own
  writes, where the device reads read-only memory through another path (RADV reads a uniform
  address of it with a scalar load). The attribute states that no other argument reaches that memory.
  An unaliased argument a kernel writes is taken at the same word where the device binds its buffers:
  the only view of such an argument is not decorated `Aliased` (the views of two element widths of
  one buffer are), so a dispatch that binds one memory to two arguments and writes it through one of
  them may read the other's bytes as they were before its own writes, unless the kernel loads or
  stores a pointer that may be the argument's own address. An argument the kernel does not write and
  reads with an atomic, a volatile or a coherent load keeps `Aliased`, since another dispatch or draw
  may write it meanwhile.
  Loads that one block of any function makes at neighbouring constant offsets of such an argument,
  reached by its device address, are read together, up to 64 bytes from one pointer: from the first
  word they read to the last, with any words between them. So are those at neighbouring offsets of
  one `constant` pointer loaded from memory, the fields of one element behind one index included
  (`materials[i]`), with one null check for all of them.
- **A dispatch that reaches a buffer bound off its argument's alignment is refused** (the
  alignment the kernel's AIR states for the argument, `air.arg_type_align_size`, at most 16;
  `RuntimeFact::AddressAlignment`): the runtime refuses the dispatch
  (`Refusal::BufferOffsetAlignment`) where the bound address, the buffer's `gpuAddress` plus the
  offset, is not a multiple of it, before anything is recorded, as Metal's API validation refuses
  such a bind offset ("must be a multiple of 4 but was set to 2" for a `uint *` argument).
  Without validation an Apple M3 Max (macOS 27.0.1) runs it, reaching each element at its address
  rounded down to the smaller of the element's alignment and 4, for loads, stores and pointers
  stored in a buffer alike (`crates/metal2vulkan-conformance/probes/misaligned_buffer_binds.m`).
  A function kernel's argument of 8- or 16-byte alignment bound at a multiple of 4 below it is not
  refused: that rule reaches each of its elements at its own address, and the dispatch runs a
  variant of the kernel that reaches them there (section 1, `LoweringInputs::word_bound_buffers`),
  though Metal's API validation refuses that bind offset too; a draw's vertex or fragment
  function bound so runs the state's content lowered the same way. So does an argument of alignment 4
  that a kernel reads through a `float4 *`, whose accesses state 16, on a device that binds its
  buffers (`LoweringInputs::stated_alignments`), where it is bound off a multiple of 16. Such a buffer that a 64-bit
  atomic may reach off a multiple of 8, and a consumer-compiled function's, are still refused.
- **A bound kernel buffer's out-of-bounds reach is its descriptor's, a few bytes wider than the
  buffer** on a device that binds a kernel's buffers (section 1,
  `DeviceProfile::binds_kernel_buffers`). Out-of-bounds accesses of a buffer are undefined in
  Metal; the runtime's contract elsewhere is zero for a read and nothing for a write outside the
  buffer. Under robust buffer access 2 that holds outside the descriptor's range, which is wider
  than the buffer on two sides, from the queries:
  - before the buffer: its first byte rounded down to the buffer base alignment, up to that
    alignment less 1 bytes (15 at 16, the alignment on every lab device). Only a buffer whose
    first byte is not a multiple of 16 has such bytes, which only a buffer over memory the
    consumer brought can be (Metal's no-copy buffer, which Apple's page asks for at a page-aligned
    pointer): a buffer the consumer places as `Device::heap_buffer_size_and_align` answers starts
    at a multiple of 256 of its block, and every block at a multiple of 64 KiB of its allocation;
  - past the buffer: its length rounded up to the device's `robustStorageBufferAccessSizeAlignment`,
    up to 3 bytes past a length that is not a multiple of 4 where that alignment is 4 (RADV, ANV,
    KosmicKrisp), and none where it is 1 (NVIDIA's driver). Apple's page asks a no-copy buffer
    for a length that ends on a page. A kernel's `setBytes` copy has no such bytes: its bound, its
    length rounded up to a multiple of the larger of that alignment and 4, is each of its views'
    range and its pushed length at its address, and the runtime zeroes its tail up to that bound,
    so each 32-bit word that holds a byte of the copy reads as the copy's bytes and zeros on every
    device, never an earlier command buffer's bytes. A 64-bit load that straddles the bound reads
    as the device checks it: robust buffer access 2 may check it as two 32-bit accesses, its low
    word the copy's and its high word zero, or as one; a kernel at the copy's address checks it as
    one and reads zero.
  A read of those bytes reads them and a write there lands in them. They are the same process's
  memory, its own or shared with it by name: memory the consumer brought lies on the pages it
  maps or was given; past a buffer the consumer placed in one of its blocks they are that block's,
  the padding before the next buffer at a multiple of 256, which no zeroing of the buffer
  reaches, so they read zero or the same device's earlier bytes there, never another device's (a
  device's blocks are ranges of its own allocations). A kernel on a device that does not bind
  its buffers, a render stage, and every slot that keeps its address (section 1) read zero and
  write nothing outside the buffer exactly.
- **A recursive call past the call stack yields zero**: the stack holds what Metal's byte model
  holds for the pipeline's `max_call_stack_depth`; a call that finds it full returns zero, where
  Metal's answer is corrupt.
- **The threads of a SIMD-group run in no order between barriers** under the identity domains (the
  runtime), where an Apple GPU runs them in lockstep: the Metal Shading Language orders their
  memory accesses only through barriers and atomics, and calls two of them that conflict between
  barriers a data race. The module keeps such a pair as the AIR states it, so the values it reads
  and leaves may be other than an Apple GPU's.
- **A simdgroup barrier in divergent code waits for its tangle**, as SPIR-V defines it. The Metal
  Shading Language requires every thread of the SIMD-group to execute a `simdgroup_barrier` that
  any of them executes in a conditional or a loop iteration, so Metal defines no answer there.
- **A state whose descriptor requires a threadgroup size answers that size's threads** as its
  `maxTotalThreadsPerThreadgroup`, lowered only to the device's own limit
  (`ComputePipelineState::max_total_threads_per_threadgroup`). A compute state compiled by Metal
  for the first time answers the same (M3 Max, macOS 27.0.1, each state of a source compiled
  once: 1 for 1x1x1, 21 for 7x3x1, 128 for 8x8x2, 1024 for 32x32x1). The runtime differs in
  that each state answers its own size: Metal hands a state of a function it has already
  compiled under another size the earlier state's limit, in the same process or a later one. A
  compute state of the same `MTLFunction` answered 16 after a 4x4x1 state, with an 8x8x1 size
  and with none, where the runtime's answers 64 and the compiled limit
  (`compute_pipeline_limits.m`).
- **A reset compute pipeline descriptor is a fresh one**, every field at its default:
  `ComputePipelineDescriptor::new` stands for `reset`, as `MTLComputePipeline.h` documents it
  ("Restore all compute pipeline descriptor properties to their default values", and of
  `maxTotalThreadsPerThreadgroup`, "If it is not set, returns zero"). Metal's `reset` on the M3
  Max (macOS 27.0.1) restores every other field and keeps three as the program set them:
  `threadGroupSizeIsMultipleOfThreadExecutionWidth`, `maxTotalThreadsPerThreadgroup` and
  `requiredThreadsPerThreadgroup` (true, 96 and 8 by 6 by 2 in `compute-descriptor-reset`, where
  the runtime answers false, 0 and 0 by 0 by 0). The tile and mesh render pipeline descriptors'
  resets restore every field on the same machine.
- **An OpenCL work-item read of a dimension past 2 answers OpenCL's value** in a pipeline of
  OpenCL mode: 0 for `get_global_id`, `get_local_id`, `get_group_id` and `get_global_offset`, 1
  for `get_local_size`, `get_global_size` and `get_num_groups`, as OpenCL C defines them. The M3
  Max (macOS 27.0.1) leaves unwritten the store of `get_global_id(3) + get_local_size(4) +
  get_global_size(5)`, where the runtime stores 2.
- **An OpenCL kernel of many arguments reflects each at an index of its own** in a pipeline of
  OpenCL mode, however many there are. Metal's pipeline packs a kernel of 26 or more
  buffer-indexed arguments (pointers and arguments passed by value) into one argument buffer of
  every pointer and one structure of every value, and its reflection shows those
  (`crates/metal2vulkan-conformance/probes/opencl_arguments.m` states the whole rule, measured on
  an M3 Max, macOS 27.0.1). No program can tell but by the reflection: a dispatcher binds what the
  reflection it reads names, and the kernel reads and writes the same arguments
  (the conformance cases `opencl-arguments-*`).
- **OpenCL C's maths functions answer within OpenCL C's bound, not Metal's bits.** The ones that
  the Metal Shading Language has not (section 3 lists them and the bounds) are computed in the
  module, by one form on every device, where Metal calls its own library. Here each answer is
  within the bound of the value; Metal's was measured within it too on an M3 Max (macOS 27.0.1) at
  the conformance cases' operands (`opencl-maths-*`), but for `erfc`, up to 61 units in the last
  place from the value, and `tgamma`, up to 192, where the bound is 16. The exact ones (`logb`,
  `remainder`, `remquo` and the sign that `lgamma_r` stores) are Metal's bit for bit but at section
  3's edges.
- **A view made with a swizzle reads through it over its texture's own swizzle**
  (`metal2vulkan-runtime`'s `Texture::new_texture_view_with_swizzle`), as Apple documents
  `newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:`: "The swizzle pattern of the
  view is combined with that of the parent texture to generate the final swizzle pattern", with the
  example of the table's third row. An Apple M3 Max (macOS 27.0.1; no Mac with an Intel GPU was
  asked) reads through the view's swizzle in the place of its texture's, a kernel's read and a
  fragment function's sample alike (the conformance case `texture-uses-swizzled`):

  | Texture's swizzle | View's swizzle | The runtime, as documented | M3 Max |
  |---|---|---|---|
  | `(G, B, A, R)` | `(A, R, G, B)` | `(R, G, B, A)` | `(A, R, G, B)` |
  | `(0, R, 1, G)` | `(G, 1, R, 0)` | `(R, 1, 0, 0)` | `(G, 1, R, 0)` |
  | `(R, 1, 1, G)` | `(R, G, A, B)` | `(R, 1, G, 1)` | `(R, G, A, B)` |

  So a view that states the identity over a swizzled texture reads the texture's swizzle in the
  runtime and the texel as it lies on the M3 Max. A view of the call that states no swizzle reads
  the texture's swizzle in both. A view of a swizzled view composes over it in the runtime, and
  reads through its own swizzle alone on the M3 Max.
- **A kernel's write through a texture view whose swizzle permutes its format's channels is
  stored as written** (`metal2vulkan-runtime`'s `Texture::new_texture_view_with_swizzle`), where
  an Apple M3 Max (macOS 27.0.1) stores it through the swizzle (a write of `(0x33, 0x66, 0xb3,
  0xcc)` through an `RGBA8Unorm` view of `(Blue, Green, Red, Alpha)` leaves `(0xb3, 0x66, 0x33,
  0xcc)`, `crates/metal2vulkan-conformance/probes/swizzled_view_stores.m`) and Metal's validation
  refuses the write, the view reporting no `ShaderWrite` usage. A write of a texture made with such a
  swizzle, of Metal's unknown usage, is the same.
- **A kernel's or vertex function's `calculate_clamped_lod` through a sampler argument answers
  from the sampler's resource ID word** under the identity domains (the runtime): 0 where the
  sampler has no mip filter, else the level a nearest mip filter reads at its `lodMinClamp`,
  bounded by the texture's last level; `calculate_unclamped_lod` there answers 0. A sampler of an
  argument buffer states its `lodMinClamp` in no table the function reads: both answer 0. The MSL
  specification leaves both undefined outside a fragment function (section 6.13, "otherwise, the
  behavior is undefined"). An Apple M3 Max and an M4 were measured to answer the same, except
  under a linear mip filter with an `lodMinClamp` between whole levels, where they answer the
  clamp truncated onto sixty-fourths of a level (0.3 reads 19/64).

**Textures**

- **`get_num_mip_levels` of a 1D texture or a 1D texture array answers 0**, as the Metal Shading
  Language specification states of both, which have no mipmaps. Measured, Metal on an Apple M3 Max
  (macOS 27.0.1) answers 1 (the conformance cases `fixture-forms-texture-functions` and
  `fixture-msl-texture-sizes`).
- **A depth texture read through a colour texture slot reads (d, 0, 0, 1)**, where `d` is the
  depth: Vulkan's answer for a view of the depth aspect (its conversion to RGBA and component
  substitution). Metal states no channels for a depth texture bound to a `texture2d<float>`
  argument, and its GPU families answer three ways; the red channel is the depth on every Mac.
  Measured with the owned fixture `dvw_depth_views` on a `Depth32Float` and a `Depth16Unorm`
  texture (an Apple M3 Max under macOS 27.0.1; an AMD Radeon Pro 5300M and an Intel UHD Graphics
  630 under macOS 26.7.1; the conformance case `depth-colour-reads`):

  | Read | M3 Max | Radeon Pro 5300M | UHD Graphics 630 | Runtime |
  |---|---|---|---|---|
  | a sample | `(d, d, d, 1)` | `(d, d, d, d)` | `(d, 0, 0, 1)` | `(d, 0, 0, 1)` |
  | a sample past the edge, opaque white border | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` | `(1, 0, 0, 1)` | `(1, 0, 0, 1)` |
  | a gather of green | `d` | `d` | `0` | `0` |
  | a gather of alpha | `1` | `d` | `1` | `1` |

  Each composes a view's swizzle over its own answer, as the runtime does: through a view
  swizzled `(Green, Red, One, Zero)` a sample reads `(d, d, 1, 0)` on the M3 Max and the 5300M and
  `(0, d, 1, 0)` on the 630. A `depth2d` sample and comparison of the same texture answer alike on
  all three and on the runtime. No one answer is every Mac's (the 5300M's alpha is the depth, the
  others' 1), and another base mapping of a depth view would be a non-identity component mapping,
  whose opaque black border Vulkan defines only with `borderColorSwizzle`, outside the runtime's
  floor.
- **A `read()` outside a 4:2:2 or two-plane YCbCr texture answers (0, 0, 0, 1)**, past its width or
  height or at a level it does not have, as MSL 4.1 (section 6.13) states for every read out of
  bounds. Measured, Metal on an Apple M3 Max answers that for a `YCBCR8_420_2P`, `YCBCR8_422_2P`,
  `YCBCR8_444_2P` or `YCBCR10_420_2P` texture past its width or height, and otherwise a colour: for
  `GBGR422`, `BGRG422`, `RGB8_420_2P` and `RGB10_420_2P` the nearest edge's texel, or one fixed
  texel at a coordinate of `0xffffffff`; and for each of the eight, at level 1 of a texture of one
  level, a colour at a coordinate inside
  (`crates/metal2vulkan-conformance/probes/ycbcr_reads_outside.m`).
- **A blit between two textures over two-plane YCbCr surfaces moves each chroma pair with the texels
  it colors.** Metal moves the chroma plane by the luma region's own bytes and rows (measured on an
  Apple M3 Max under macOS 27.0.1): of an 8-bit 4:2:0 texture a region of every row from an even
  column comes out whole there (the conformance case `ycbcr-plane-bytes`), a region that starts below
  the first row takes the chroma of other rows or of none, and of a 4:4:4 or a 10-bit texture half
  the region's pairs move. A region that covers a part of a pair's texels is `Gap::TextureBytes` of
  `TextureBytesCause::YCbCrPlanes`.
- **A copy or `replaceRegion:` of an `RGB10A8_2P_XR10` texture moves the region's color words as
  documented Metal lays out a region.** Metal describes the format at 2 bytes a texel, where its
  color words take 4, and its copies and `replaceRegion:` of a Shared texture of the format, alone
  or in a heap, at a width that is no multiple of 4 move other words than the region's (the
  conformance cases `two-plane-row-blits`, `two-plane-announced-row-blits` and
  `two-plane-heap-blits`, each word recorded on an Apple M3 Max under macOS 27.0.1). The recorded
  words show them to be texels inside the texture, which a program reads back, not padding past
  its width: a copy from a buffer into the 4 by 3 region at (2, 1) of a 7 by 4 texture
  (`two-plane-row-blits`' blit 7) writes 6 texels outside the region, (6, 0) and (0, 1) among
  them, and leaves 8 of the region's 12 as they were, as `getBytes:` reads them back; a copy of a
  whole 5 by 3 texture into a buffer (its blit 0) reads its second row as the first row's last
  texel, three zero words and the second row's first texel. No documented rule gives a copy any
  effect outside its region, so the runtime keeps the region's words as written. A layout of
  Metal's 2-byte texels that the words do not fill is `Gap::TwoPlaneUse` of
  `TwoPlaneGap::TexelPitch` (the runtime's README).

**Thread memory**

- **An index past the end of a local array of pointers or handles reads null and writes nothing;
  undefined in MSL.** Where a function indexes such an array of its own thread-space variable (a
  field of a struct, or the whole variable) at an index only the run knows, through a
  `getelementptr` whose run-time index steps over that array's elements and whose address is only
  loaded from or stored to, the translator takes the access to stay inside the array, as the Metal
  Shading Language leaves an index past an array's end undefined, and so keeps the array apart from
  the struct's other fields. Metal's own access past the end reaches whatever bytes follow the
  array. An index into an array of data may lead past it, as a walk of a structure's bytes through a
  `char` pointer does: it reaches the field its offset names, as in Metal's memory, a pointer's or
  a handle's own bytes among them.

**Threadgroup memory**

- **A store past a kernel's threadgroup memory changes no word the program holds there, and a load
  past it reads an unspecified value, where Metal on Apple silicon reads 0; undefined in Metal.**
  The Metal Shading Language, C++17 with extensions, leaves an access past an array undefined and
  states nothing of one past the threadgroup memory Metal allocates. Measured on an Apple M3
  Max (macOS 27.0.1, build 26A434; authored kernels of five `[[threadgroup(n)]]` arguments, and
  kernels of three local arrays beside one argument), Metal lays a kernel's local arrays and then its
  arguments out in one allocation, each argument where the previous one ends, so a write past one
  lands in the next; it keeps a write up to the allocation's total rounded up to 64 bytes and
  reads it back, and it drops a write past that, which reads 0, in every threadgroup and every
  run. Under shader validation the bound is the exact total. The translator keeps the same memory (section 3,
  Threadgroup memory): its arena is Metal's layout, its end the total rounded up to 64 bytes, and
  past it a store meets the arena's sink. The differences:
  - A load or an atomic past the end reads the sink: 0, or what this threadgroup's own accesses past
    the end stored there, never another threadgroup's or another pipeline's bytes, as every
    threadgroup's memory starts at zero. Metal's 0 would take a compare and a select on every
    load the IR does not bound, in range or not.
  - An arena that ends within one sink (32 bytes, 16 in an arena of `float`s) of the bytes the
    device's `maxComputeSharedMemorySize` leaves it beside the function's other workgroup memory
    (a 32,768-byte arena on a device whose limit is 32,768, lavapipe's and MoltenVK's) holds its
    sink in its own last 32 or 16 bytes: a store past its end may change them, and a load past it
    reads them. 32,768 is a multiple of 64, so the rounding adds nothing there.
  - `metal2vulkan-runtime` rounds each length set up to a multiple of 512 bytes where the device has
    room for all of them so rounded (its README, Limits), so a store past an argument's length may
    lie between it and the next argument, which Metal's store reaches.
  - Metal allocates nothing for an argument the function does not use (its reflection's `isUsed`
    is false: measured, a kernel that uses only a length-0 argument keeps no write at all), where
    the arena holds every argument the function declares at its length. A write past a used
    argument's end may read back here where Metal drops it.
  - A kernel-local array held as a typed object (section 3, Threadgroup memory) contains an
    access past its own end, which MSL leaves undefined and Metal lands in the neighbouring local
    array or argument (measured on the same Mac), to the object: a store is dropped and a load's value is
    unspecified.

**Queues and command buffers**

- **The runtime schedules a command buffer once its submit thread is free**
  (`metal2vulkan-runtime`'s `CommandBuffer::status`, `add_scheduled_handler` and
  `wait_until_scheduled`). Apple defines `MTLCommandBufferStatusScheduled` as "All dependencies have
  been resolved and the command buffer has been scheduled for execution", and promises no time
  between the two. The device's one submit thread schedules every queue's command buffers, each
  once its earlier driver calls have returned (the runtime's README, Queues,
  command buffers and events). So a command buffer whose wait an earlier submission's
  signal meets stays `Committed`, its scheduled handlers not run, for as long as that submission's
  driver call lasts, where an Apple M3 Max had scheduled it while the signalling command buffer
  still ran. A command buffer that waits for nothing, the signalling one among them, stays
  `Committed` from its commit until that thread reaches it, where the M3 Max had scheduled the
  signalling command buffer by the time the waiting one was read, in 5 of 5 runs (the conformance
  case `event-wait-behind-a-running-signal`).
- **A command buffer that waits for a shared event's value is `Scheduled` as it is submitted**
  (`metal2vulkan-runtime`'s `CommandBufferStatus::Scheduled`, `Device::new_shared_event`), its
  scheduled handlers run, while the GPU still waits for the value, as for an `MTLEvent`'s value.
  Apple's MTLCommandBuffer.h describes `MTLCommandBufferStatusScheduled` as "All dependencies
  have been resolved and the command buffer has been scheduled for execution" (lines 47-48), and
  `encodeWaitForEvent:value:` as a command that "pauses execution of this command buffer until
  the specified event reaches a given value" (lines 405-406): execution pauses after scheduling.
  An Apple M3 Max with macOS 27.0.1 holds a command buffer that waits for an `MTLSharedEvent`'s
  value not yet reached at `Committed`, with no scheduled handler run, and its queue's next
  command buffer with it, until the value lands, and holds none for an `MTLEvent` (the
  conformance case `event-wait-behind-a-running-signal`). No documented Metal states that hold,
  so the runtime keeps none but while the signal's own queue holds it for room: its waiter reads
  `Committed` until the signal is staged, which the M3 Max's hold covers. The GPU's order and
  when each command buffer completes are the same either way; what moves is when the program's
  threads and handlers see `Scheduled`.
- **A command buffer that ends with `InvalidResource` runs its other commands**
  (`metal2vulkan-runtime`'s `CommandBufferError::InvalidResource`). Which of such a command
  buffer's other commands take effect is undefined in Metal's documents: `MTLCommandBuffer.h`
  says of `MTLCommandBufferStatusError` only "Execution of the command buffer was aborted due to
  an error during execution", and of `MTLCommandBufferErrorInvalidResource` "The command buffer
  referenced an invalid resource." The runtime records nothing for the command that fails it (a
  blit of a `Memoryless` texture among them, the runtime's README, Textures) and runs every
  other command of it, its event signals included, as it runs a command buffer that completes.
  An Apple M3 Max with macOS 27.0.1 keeps the work and the signals up to the command buffer's
  last event signal before the failing encoder and drops the rest: with no signal before it, a
  fill in an earlier encoder leaves its buffer as it was; with a signal between that fill's
  encoder and the failing one, the fill lands and the event reaches the signal's value; a fill
  and a signal after the failing encoder do not land (the conformance cases
  `command-buffer-error-times` and `command-buffer-error-work`). Both report `Error` with
  `InvalidResource` and positive, ordered `GPUStartTime` and `GPUEndTime`, and the queue's next
  command buffer runs and completes as usual on both.

**Command queues**

- **A write whose queue holds nothing back is seen by another queue's command buffer committed
  after it** (`metal2vulkan-runtime`). A writer whose queue has room on the device's `VkQueue`
  (fewer than two submissions in flight always, the runtime's README) is submitted at once, ahead of every command buffer committed after it on any queue, so a later
  reader on another queue reads the write, on every device and every run: all 1024 words in the
  conformance case `fence-none-tracked-behind-one`, whose writer's queue has one busy command
  buffer in flight. That is the order Apple describes for a tracked resource: the framework
  prevents subsequent commands from running until write operations finish. Metal's 0 words there
  is measured, not documented: on an M3 Max with macOS 27.0.1, the copy on the other queue ran
  before the fill and read none of it in 5 runs of 5, and behind three busy command buffers
  likewise; Metal's tracking ordered the copy only against work it had already submitted. Behind
  three (`fence-none-tracked-behind-busy`) the runtime holds the writer until their completions
  leave its queue room, and the reader reads 0 words too; where that room came before the reader
  was committed, the queue holds nothing back and the reader reads all 1024, as on Metal with
  nothing ahead of the writer (`fence-none-tracked`). Both cases take 0 or 1024 and no other
  count. The runtime's README states what was measured
  (`crates/metal2vulkan-runtime/README.md`, "Queues, command buffers and events").
