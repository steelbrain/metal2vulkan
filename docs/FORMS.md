# What a compile makes of the code

## The forms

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
  pushed less 2^31 as `PushField::SlotGuestBase` ([docs/API.md section 5](API.md#5-the-interface)), with no root table and no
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
  store or atomic does nothing ([docs/API.md section 5](API.md#5-the-interface)). An access at a constant offset is not checked, but for
  a load the translator makes where the program did not run it, which is checked at any offset: a
  kernel's load of a `constant T&` parameter's object made in its entry block ahead of the branch
  it stood behind, and a load of a branch's arm that Metal's backend speculates. A pointer loaded
  from memory or made from an integer is used as given: no binding bounds its accesses, but for
  the null floor ([docs/API.md section 5](API.md#5-the-interface)), where an access under 64 KiB, a null pointer or a member of one,
  reads zeros and writes nothing. A slot
  whose argument states an alignment of at least 4 (`air.arg_type_align_size`) is reached from
  that address as it is: each access is at the pushed word plus its 32-bit byte offset plus 2^31,
  modulo 2^32, zero-extended, which is the address plus the offset read as signed, exact as the
  runtime makes no buffer longer than 2 GiB (`MAX_BUFFER_LENGTH`); a constant part of the
  offset joins the 2^31 in one constant. An access of 8 or 16 bytes at an offset proven a multiple
  of its size is one `uvec2` or `uvec4`. The function states `RuntimeFact::AddressAlignment` with
  that alignment (at most 16), and the runtime refuses a dispatch whose bound address is not a
  multiple of it, as Metal's API validation refuses the bind offset (an [accepted difference](ACCEPTED-DIFFERENCES.md)). Plain Metal reaches each element of an argument of 8- or 16-byte alignment bound at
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
  the threadgroup, or one row of it where it is deep ([docs/API.md section 3](API.md#3-a-compute-pipeline) names the call that gives them);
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
  while a plane that shaders may reach lives in the program of the draw's or dispatch's queue
  (`Device::for_program`).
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
  a pass that sets its positions, it reads at the pushed one instead. A fragment function's read of a color attachment (framebuffer fetch, [docs/API.md section 4](API.md#4-a-render-pipeline)) on a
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
  bind address are pushed (`PushField::SlotBindOffset`, [docs/API.md section 5](API.md#5-the-interface)). The pipeline is made with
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
  and 4, which is each of its views' range ([Accepted differences](ACCEPTED-DIFFERENCES.md)).

Loops run as written: no execution bound is translated in.

## Other compute features

- **Visible functions and recursion.** Linked visible functions and function tables compile. An
  intersection function table compiles in a stage that links no intersection function, where its
  entries are empty or Metal's opaque triangle function; an intersection through one in a stage
  that links an intersection function is refused, `IntersectionFunctionTable`, whose symbol names
  that function as a pipeline of it is refused. Recursion through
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
  ([Accepted differences](ACCEPTED-DIFFERENCES.md), "Function constants"). One made unspecialized (`newFunctionWithName:`) that reaches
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
  ([Accepted differences](ACCEPTED-DIFFERENCES.md), "Linked functions").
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
  no compare, select or branch ([Accepted differences](ACCEPTED-DIFFERENCES.md), Threadgroup memory). The proof is the most the offset can be, read from the IR's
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
  ([Accepted differences](ACCEPTED-DIFFERENCES.md), Threadgroup memory); the sink leaf counts in the function's workgroup memory, and an object whose sink does not fit, or of any other
  type, is held in the arena instead.
  The arena's array is its end and its sink, within the bytes the device's limit leaves it beside
  the function's other workgroup memory, so a length filling the limit runs ([Accepted differences](ACCEPTED-DIFFERENCES.md), Threadgroup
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
    channel from the first lane whose source it is; [Accepted differences](ACCEPTED-DIFFERENCES.md), Kernels).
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
    ([Accepted differences](ACCEPTED-DIFFERENCES.md), Conversions).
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
