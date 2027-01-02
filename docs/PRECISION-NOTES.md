# Precision notes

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
consumer reads them through these items. The translator's own API gives a stage's notes ([docs/API.md section 8](API.md#8-refusals-requested-inputs-and-precision)).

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
  operand). A kernel that calls one of OpenCL C's maths functions which is not exact ([What a compile makes of the code](FORMS.md#other-compute-features) lists them) records it too: the function is computed within OpenCL C's bound, not to Metal's bits.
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
  it takes with the device's filter, by the card and the number of samples (the runtime's
  [Known gaps of textures](runtime/TEXTURE-GAPS.md), has the figures). A sample through a handle or an argument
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
  ([Accepted differences](ACCEPTED-DIFFERENCES.md) states a read outside). The bound is the largest difference from Metal's sample,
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
  tie-break is the device's own", [Accepted differences](ACCEPTED-DIFFERENCES.md)). At more than one sample, Metal covers the samples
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
  undeclared write of one is dropped: the runtime's [Known gaps of textures](runtime/TEXTURE-GAPS.md)). Recorded on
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
