# Accepted differences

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
  [Known gaps of render encoders](runtime/RENDER-ENCODER-GAPS.md)).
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
  `PrecisionNote::DeviceFragmentRuns` ([Precision notes](PRECISION-NOTES.md)). The conformance case `a2c-off-4-alpha-50` records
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
  (`RenderCommandEncoder::VISIBILITY_NOTE`, [Precision notes](PRECISION-NOTES.md)). The conformance cases `visibility-boolean-*`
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
  no rule of Metal's. The runtime writes nothing there (the runtime's [Render encoders](runtime/RENDER-ENCODERS.md)).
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
  render encoder stores a `DontCare` attachment as it stores a `Store` one, [Render encoders](runtime/RENDER-ENCODERS.md)). Apple's page for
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
  [Render encoders](runtime/RENDER-ENCODERS.md)). A draw whose vertex, object or mesh function reads the attachment is
  ordered so too: the runtime pays the barrier before it by ending the rendering around one global
  barrier, as no barrier inside a rendering reaches a stage before the fragments'
  (`VUID-vkCmdPipelineBarrier2-srcStageMask-09556`). No conformance case holds the order, as no
  Apple GPU has such a barrier; the runtime's device tests do.
- **A draw that reads its own pass's color attachment with no barrier reads, at the pass's first
  such draw, what the load and the draws before it rendered**: the runtime orders them ahead of
  that draw (the runtime's [Render encoders](runtime/RENDER-ENCODERS.md)). Metal defines no answer here, and the Macs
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
  (the runtime's [Known gaps of textures](runtime/TEXTURE-GAPS.md)). Measured on an Apple M3 Max (macOS 27.0.1), Metal stores every texel of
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
  texture reads zero until written (the runtime's [Textures](runtime/TEXTURES.md#textures)), where an Apple silicon Mac's
  new `Private` texture reads zero or the compressed texture's fixed pattern, and a GPU blit
  through any texture keeps its bytes, where Apple's blit through a compressed texture writes some
  formats' canonical encoding. Metal leaves a new texture's contents undefined. The conformance
  suite's venue on the runtime presents no compression, so the answers such a Mac gives hold
  there.
- **The runtime's heap texture size and alignment are the device's own** (`metal2vulkan-runtime`'s
  `Device::heap_texture_size_and_align`, [Textures](runtime/TEXTURES.md#textures)): the device's own image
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
  alone of a longer one (the runtime's [Memory blocks and buffers](runtime/MEMORY.md)).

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
  each constant without a value reading as above. A linked function keeps its own rule ([What a compile makes of the code](FORMS.md#other-compute-features), "Linked functions: names and constants"). - **A required constant the request leaves without a value is undefined, not emulated.** Apple's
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
  specialized ([What a compile makes of the code](FORMS.md#other-compute-features), "Linked functions: names and constants"). Metal makes that pipeline,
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
  through Metal's bicubic filter ([The forms](FORMS.md#the-forms), `PushField::BicubicTexels`).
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
  undefined** ([What a compile makes of the code](FORMS.md#other-compute-features), "Linked functions: types"). A parameter the reference passes nothing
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
  variant of the kernel that reaches them there ([The forms](FORMS.md#the-forms), `LoweringInputs::word_bound_buffers`),
  though Metal's API validation refuses that bind offset too; a draw's vertex or fragment
  function bound so runs the state's content lowered the same way. So does an argument of alignment 4
  that a kernel reads through a `float4 *`, whose accesses state 16, on a device that binds its
  buffers (`LoweringInputs::stated_alignments`), where it is bound off a multiple of 16. Such a buffer that a 64-bit
  atomic may reach off a multiple of 8, and a consumer-compiled function's, are still refused.
- **A bound kernel buffer's out-of-bounds reach is its descriptor's, a few bytes wider than the
  buffer** on a device that binds a kernel's buffers ([The forms](FORMS.md#the-forms),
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
  its buffers, a render stage, and every slot that keeps its address ([The forms](FORMS.md#the-forms)) read zero and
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
  the Metal Shading Language has not ([What a compile makes of the code](FORMS.md#other-compute-features) lists them and the bounds) are computed in the
  module, by one form on every device, where Metal calls its own library. Here each answer is
  within the bound of the value; Metal's was measured within it too on an M3 Max (macOS 27.0.1) at
  the conformance cases' operands (`opencl-maths-*`), but for `erfc`, up to 61 units in the last
  place from the value, and `tgamma`, up to 192, where the bound is 16. The exact ones (`logb`,
  `remainder`, `remquo` and the sign that `lgamma_r` stores) are Metal's bit for bit but at the edges that page names.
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
  `TwoPlaneGap::TexelPitch` (the runtime's [Known gaps of textures](runtime/TEXTURE-GAPS.md)).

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
  run. Under shader validation the bound is the exact total. The translator keeps the same memory ([What a compile makes of the code](FORMS.md#other-compute-features), Threadgroup memory): its arena is Metal's layout, its end the total rounded up to 64 bytes, and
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
    room for all of them so rounded (its [Limits](runtime/FLOOR.md#limits)), so a store past an argument's length may
    lie between it and the next argument, which Metal's store reaches.
  - Metal allocates nothing for an argument the function does not use (its reflection's `isUsed`
    is false: measured, a kernel that uses only a length-0 argument keeps no write at all), where
    the arena holds every argument the function declares at its length. A write past a used
    argument's end may read back here where Metal drops it.
  - A kernel-local array held as a typed object ([What a compile makes of the code](FORMS.md#other-compute-features), Threadgroup memory) contains an
    access past its own end, which MSL leaves undefined and Metal lands in the neighbouring local
    array or argument (measured on the same Mac), to the object: a store is dropped and a load's value is
    unspecified.

**Queues and command buffers**

- **The runtime schedules a command buffer once its submit thread is free**
  (`metal2vulkan-runtime`'s `CommandBuffer::status`, `add_scheduled_handler` and
  `wait_until_scheduled`). Apple defines `MTLCommandBufferStatusScheduled` as "All dependencies have
  been resolved and the command buffer has been scheduled for execution", and promises no time
  between the two. The device's one submit thread schedules every queue's command buffers, each
  once its earlier driver calls have returned (the runtime's [Queues,
  command buffers and events](runtime/QUEUES.md)). So a command buffer whose wait an earlier submission's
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
  blit of a `Memoryless` texture among them, the runtime's [Textures](runtime/TEXTURES.md#textures)) and runs every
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
  (fewer than two submissions in flight always, the runtime's [Queues, command buffers and events](runtime/QUEUES.md)) is submitted at once, ahead of every command buffer committed after it on any queue, so a later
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
  count. The runtime's [Queues, command buffers and events](runtime/QUEUES.md) states what was measured.
