# Render encoders

- `CommandBuffer::render_command_encoder(&RenderPassDescriptor)` is
  `renderCommandEncoderWithDescriptor:`. While it is open it holds the command buffer's recording,
  as a compute encoder does. It begins one dynamic rendering (`vkCmdBeginRendering`, in the floor)
  into the pass's attachments, and `end_encoding` ends it (`vkCmdEndRendering`), or leaves it to the
  render encoder that goes on in it (next), with no render pass object or framebuffer. The rendering
  begins at the encoder's first command that needs it: its first draw, a visibility result mode's
  end, or `end_encoding` where the pass clears an attachment, resolves, or holds an open mode's
  query. Work recorded outside the rendering before then (a move to the feedback layout, a copy
  into a shadow or of a texture over a buffer) goes ahead of it, but where it reads or writes an
  image the pass's load clears or resolves into, for which the rendering begins first. An encoder
  that draws nothing, clears nothing, resolves nothing and holds no query records no rendering,
  its loads and stores changing nothing (`Metrics::renderings_not_begun`). The same counter
  includes a pass that resolves directly on a driver that drops a drawless resolve (below).
- One rendering for render encoders in a row. A program that updates a buffer between two draws ends
  its render encoder, copies the bytes in a blit encoder, and begins a render encoder on the same
  attachments, which loads them. Such encoders share one rendering, with no store, barrier or load
  between them (`Metrics::renderings_joined`), and the copies go ahead of it
  (`Metrics::copies_ahead`):
  - A render encoder goes on in the rendering of the one before it where it names the same
    attachments, each at the same level and slice, loads each or does not care for it, has the same
    `renderTargetWidth`, `renderTargetHeight` and `renderTargetArrayLength`, sets no sample position,
    has no visibility result buffer and resolves nothing, and where the one before it began its
    rendering, wrote nothing but its attachments, resolved nothing and had no visibility result
    buffer. Its draws come after the first one's as after a memory barrier inside one encoder: a draw
    that reads an attachment in place is ordered behind all of them and the clear by the barrier
    inside the rendering, or by the order the read has of itself ([Attachment reads](FLOOR.md#attachment-reads)), and one that
    reads it through the feedback loop ends the rendering and begins it again, once. So does the first
    draw that writes memory, and an execution of an indirect command buffer's commands, as an
    encoder before it may read what it writes. Between the two encoders the command buffer may
    encode copies between two buffers that go ahead, and empty blit encoders; anything else, an
    event's signal or wait among it, ends the rendering as the encoder's end would have.
  - A copy between two buffers goes ahead where no command before it in its segment (the commands
    between two events) reads or writes the bytes it writes, or writes those it reads. It is recorded
    in a `VkCommandBuffer` of its own, submitted right before the segment's in the same
    `vkQueueSubmit2`, so behind the end barrier of every command buffer before it; a barrier at its
    end orders it before the segment's commands, and copies there that meet one another have one
    between them. Every other copy stays in its place and ends the rendering.
  - The bytes a segment's commands reach are held as ranges of bytes, at most 128 of them
    (`RANGES`, dropped with the segment): those of each copy, and of a render encoder of one draw that
    is not indexed, its vertices' in the buffers that its vertex descriptor alone reads and steps
    once a vertex, whether vertex input fetches them or the shader, and every other buffer it bound
    whole. Any other command counts every buffer the segment names as read whole, and as written
    whole but for a render encoder's draws that write no memory; a texture over a buffer or in a heap
    counts its bytes. Past 128 ranges, one buffer's become the one that spans them, and past that no
    copy goes ahead. A command's ranges are noted as it is encoded, and looked up among the 128 only
    once a copy may go ahead, or 4,096 wait.
  - On an Iris Xe (Mesa 26.2.6), a frame of 19 command buffers of 16 render encoders of one draw on
    one colour and one depth target of 1024 x 768, a copy of 1 KiB before each draw, takes 0.60 ms of
    the GPU; as 304 renderings it took 2.00 ms, and with every copy first and one render encoder a
    command buffer 0.51 ms.
  - Both command buffers of a segment run, or neither: a segment whose end fails, or whose submission
    is withdrawn for want of memory (above), leaves the bytes of its copies as they were, those that
    went ahead among them.
- `RenderCommandEncoder::continue_in(&next)` has no Metal counterpart: it cuts the open pass in two
  between two command buffers of one queue, so the GPU can start on the first piece while the
  second is encoded. The pass so far ends in the encoder's command buffer, every attachment
  stored, and the encoder goes on in `next`, which loads them, with all it had set: its bindings,
  the bytes of `set_*_bytes`, its pipeline, dynamic and depth-stencil state, its `use_resource` and
  `use_heap` declarations, the visibility offsets taken and the fences of the first command buffer.
  The caller commits the first command buffer, then `next` once the encoder ended; the runtime
  submits nothing for it and cuts no pass by itself. It answers `PassCut::Cut`, or
  `PassCut::Whole` with a `KeptWhole` where the pass goes on as it was: a memoryless attachment or
  resolve texture, a visibility result mode set, a colour attachment read through a texture by a
  draw of the pass, an attachment rendered through another image (two YCbCr planes, or a stand-in),
  a command buffer that failed already, or a `next` of another queue. `pass_kept_whole` answers the
  same without one. The bytes are not copied: both command buffers hold the first one's part of
  the parameter ring until the later of the two retires. Each piece resolves as it ends, as Vulkan
  fixes a resolve where a rendering begins; the last holds the whole pass. A cut stores and loads
  every attachment, `DontCare` ones too, which costs most on a tile-based GPU.
- `RenderPassDescriptor` is `MTLRenderPassDescriptor`: eight color attachments
  (`MAX_COLOR_ATTACHMENTS`), a depth and a stencil attachment, `renderTargetWidth`,
  `renderTargetHeight`, `defaultRasterSampleCount` and `renderTargetArrayLength`. Each attachment is one level of its texture
  and, from its `slice`, the pass's layers (below): a 2D texture, a 2D
  array, a cube or a cube array, or a 2D multisample texture or array, of `RenderTarget` usage;
  or a colour attachment's `depthPlane` of a level of a 3D texture of that usage, in a pass of one
  layer, through a 2D view of that plane of its image (Vulkan's
  `VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT`, whose barriers name the image's layers as
  `VK_REMAINING_ARRAY_LAYERS` from 0 and move every plane of the level, and whose load, store and
  clear act on the plane alone: the level's other planes keep their texels);
  every attachment of a pass has one sample count, and a draw's pipeline state that count as its
  `rasterSampleCount` unless its rasterization is disabled (`DrawKind::AttachmentFormats`
  otherwise). The device's counts are `Device::supports_texture_sample_count`'s. A multisample attachment is stored as its samples:
  a shader reads them through `texture2d_ms` or `depth2d_ms`. The texture keeps an
  image view of that level and those layers with the identity swizzle (a 2D view of one layer, a
  2D array view of more), made at the first pass that renders into it and freed with the texture
  (`Gauges::attachment_views`). It keeps at most one view for each level and slice (each depth
  plane of a 3D texture's levels) and one more a level, so a cube's faces one by one and its six
  layered fit; past that, a new view first frees the least recently used one that no command
  buffer in flight holds, and where they all are held it frees none until they retire.
- A pass with no attachment is `renderTargetWidth` by `renderTargetHeight` pixels at
  `defaultRasterSampleCount` samples: one dynamic rendering of no attachment, whose draws'
  pipeline states have that `rasterSampleCount` and no attachment format, and write their answers
  to memory. Vulkan takes the samples from the pipeline (`framebufferNoAttachmentsSampleCounts`
  the translator's query for its state). A side of 0 or a count of 0, Metal's default, is
  `Refusal::NoAttachmentPass`, as plain Metal makes no encoder of either (an Apple M3 Max: nil for a
  side of 0, the process ended for a count of 0); a side past the device's `maxFramebufferWidth` or
  `maxFramebufferHeight`, `Gap::RenderPass` of `NoAttachment` (every venue dumped reports 16384 or
  more, Metal's largest side).
- A pass of `renderTargetArrayLength` N of 2 or more is one rendering of `layerCount` N: every
  attachment and every resolve texture renders N slices from its own `slice` (a cube's faces are
  its slices), and the rendering's load, store and resolve act on all N, so a layer no draw
  reaches carries the pass's clear. At 0 and 1 the pass renders the attachment's slice alone, as
  Metal's does. A vertex function's `[[render_target_array_index]]` has one form, in every pass:
  it stores `Layer`, its index where that is below the pass's length and 0 at or past it, the
  length each draw pushes (`renderTargetArrayLength`, at least 1); so at 0 and 1 every index
  renders the attachment's slice, as Metal's does. A fragment function reads the index as the
  vertex function wrote it, through a flat varying, so it reads 3 where the vertex function wrote
  3 into a pass of one layer. Device creation enables `shaderOutputLayer` ([Floor](FLOOR.md)). Metal's rules
  (the conformance case `layered-render-target-array-length`, recorded on an Apple M3 Max, macOS
  27.0.1): at 0 and 1 the index is ignored, at 2 or more index `i` renders slice `slice + i`, and
  the load and store cover every layer.
- Load actions are one to one: `Load`, `Clear` and `DontCare` are Vulkan's load operations of
  those names. `Store`, `DontCare` and `Unknown` store: a pass may end its rendering before the
  encoder ends and begin it again, loading what it stored (below), so a `DontCare` store keeps the
  texels, one of the outcomes Metal allows. Vulkan fixes the store as the rendering begins, so an
  `Unknown` store action stores, and the encoder's `set_color_store_action`,
  `set_depth_store_action` and `set_stencil_store_action` keep the texels even for a late
  `DontCare`. On a tile-based device this stores a target Metal could discard. A clear color is a `float` in a
  float, normalized or sRGB channel, which the device converts to the format by its own rules
  (Vulkan clamps a normalized value and asks for rounding to nearest; the code Metal stores at a
  tie is its own, [Known gaps of render encoders](RENDER-ENCODER-GAPS.md)); an integer channel's is truncated toward zero and
  saturated to the channel's width, NaN 0, as Metal's. A rotated format's clear color, and `A8Unorm`'s held in `R8_UNORM`, go through
  the format's rotation. A clear stencil keeps its low 8 bits.
- A pass that clears the whole of a depth attachment to a value other than 0, where the texture may
  still hold a clear to 0, clears it in a rendering of its own, which draws nothing, and then loads
  it in the one that draws: one barrier more (`Metrics::other_barriers`). Such a texture is a new
  one of one level and one layer, which the runtime zeroed, until the first command buffer with
  such a pass is submitted, and one a pass of the program's cleared to 0, from that pass's encoding
  on: a pass encoded before the program's first clear to 0 that runs behind it, held at an event or
  committed later, clears in the one that draws. RADV (Mesa
  26.3.2) on a Radeon RX 550 (Polaris 12) codes the hierarchical depth of the clearing rendering's
  own draws one way and reads it another in a later rendering that loads it, whose draws then lost
  whole tiles; a rendering that begins after the clear is right. The form is the same on every
  device with the attachment feedback loop; without it the pass is a render pass object, which
  clears as it begins.
- A store action that resolves (`MultisampleResolve`, `StoreAndMultisampleResolve`, and `Unknown`
  where the attachment names a resolve texture) uses Vulkan's own resolve. Except for the
  drawless colour resolve below, and a resolve into planes of a 3D texture, which the resolve
  command, on one driver the pass or a copy, makes behind the rendering ([Known gaps of textures](TEXTURE-GAPS.md)), the attachment's `VkRenderingAttachmentInfo` names a view
  of the resolve texture's `resolve_level` and `resolve_slice` and a resolve mode. This adds
  no extra pass, copy or barrier. A resolve texture whose home is shader-read-only moves to
  the attachment layout and back with the pass, as an attachment does (on a device with
  unified image layouts its home is
  general, which the pass resolves into). A rendering the encoder ends early stores all samples
  for the next rendering to load. Each rendering resolves as it ends, so the last resolve holds
  the whole pass. `Metrics::resolves` counts each resolve the GPU runs:
  one per attachment the pass resolves for each rendering that ends with the resolve, so 1 plus
  the encoder's rendering interrupts. A color attachment resolves by `AVERAGE`, the mode
  Vulkan requires of a float, normalized or sRGB format, under the static note
  `PrecisionNote::DeviceRoundedResolve` (`RenderPassDescriptor::precision_notes`) on every device:
  the device rounds the average, and decodes and encodes an sRGB channel, by its own rules. A
  depth attachment resolves by its `depth_resolve_filter`: `Sample0` by
  `VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`, which Vulkan requires, and `Min` and `Max` by their modes
  where `supportedDepthResolveModes` has them; a stencil attachment by `Sample0`, and by
  `DepthResolvedSample` beside a depth that resolves by `Sample0`, which keeps that sample. A depth
  and a stencil attachment that both resolve resolve into one view, paired as the device's
  `independentResolve` and `independentResolveNone` allow. One that resolves alone into a texture
  of both aspects leaves the other as it was. The resolve texture takes the
  attachment's pixel format and one sample, and its level the attachment level's width and
  height. Metal resolves into a texture of any usage, and so does the runtime into a one-sample
  colour texture, 2D, a 2D array, a cube or a cube array, whose image is optimal: such a texture
  takes the attachment usage on every device where its format renders, whatever Metal's usage.
  So does the linear image of a texture in place over a buffer of the runtime's own memory, where
  the device's linear tiling renders its format and its image format query makes the image with
  the usage and the backing fits. If the attachment does not fit, the runtime retries the linear
  image without that optional usage. The texture can stay in place and the resolve is a counted
  copy, a known gap. The
  pass resolves into the texture's resolve image, a one-sample optimal image of its format and
  size made at the first pass that resolves into it and freed with it (`Gauges::resolve_images`
  and `resolve_image_bytes`). Its renderable views share that image, with one attachment view per
  format used for resolves. The pass's end copies the render area's texels into the buffer
  at the texture's pitch, leaving the bytes past each row's texels as they were. That is one copy
  per resolve, 1,440,000 bytes for a 600 x 600 `BGRA8Unorm_sRGB` pass, and none on the texture's
  later uses (`Metrics::resolve_copies` and `resolve_copy_bytes`, in `bytes_copied` too); Metal
  makes no such copy. A linear image takes no attachment usage where the device's format query
  offers no linear image of the format with it (measured on the RTX 3090 and on KosmicKrisp, for
  every format, where a pitch of the row rounded up to the alignment answer, 128 and 16, lies in
  place), and where its attachment backing reaches past its own rows or its buffer, as a resolve "may
  read and write back any memory locations within the image subresource bound for that
  attachment" (Vulkan's multisample resolve operations; measured on every venue counted where a
  buffer ends at the texture's last texel and its rows are padded). A depth or stencil texture made
  without `RenderTarget` usage takes no attachment usage, which costs memory on an RX 7900 XTX
  whether or not a pass ever resolves into the texture (`RenderPassKind::ResolveUsage` has the
  measures): the pass resolves into a resolve image of the level, made at the first such pass, and
  its end copies the render area of the aspects it resolved into the texture, one copy more than
  Metal makes, a known gap. A resolve into a texture made
  without `RenderTarget` usage whose image has no attachment usage and that has no resolve image
  is a known gap (`RenderPassKind::ResolveUsage`): a colour texture of a format the device's optimal
  image does not render, a 3D texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, a texture in place over a dma-buf's import, and a view whose format is
  unavailable for rendering into the resolve image. Refused as Metal refuses it: a resolving action with no resolve texture (`Refusal::ResolveTexture`, also
  where an encoder sets it later) and an integer format's resolve (`Refusal::ResolveFormat`).
  `Metrics::resolves` counts the attachments passes resolved.
- On a device without the attachment feedback loop, a pass can resolve into persistent textures
  and discard the samples (`VK_ATTACHMENT_STORE_OP_DONT_CARE`). The pass has one layer and
  transient `Memoryless` colours, each with a `Clear` or `DontCare` load of the whole level and
  `MultisampleResolve`. It has no visibility results. Where a resolve uses a resolve image or a
  plane's stand-in, the copy at the end reads only the stored single-sample image.
  Depth and stencil may accompany the colours if each attached aspect is transient, clears
  or discards the whole level on load and has a `DontCare` store.
  The first draw starts a secondary command buffer. When the encoder ends, the primary begins
  a compatible render pass that stores only the resolve targets, then executes the secondary.
  A late store action or an interruption keeps every sample. The resumed rendering records
  inline, as does a pass with no draw. Generated commands execute in a primary command buffer
  alone: an execution as the pass's first draw keeps the pass inline, and one behind a draw
  interrupts it. If the secondary or the compatible render pass cannot
  be allocated, the pass keeps the usual stores.
- A depth attachment is loaded, cleared and stored as a color attachment is, its clear depth a
  `float`: an optimal image in its real layout, of the Vulkan format the translator's format table
  chooses by the device's format query (`Depth32Float` is `D32_SFLOAT`, `Depth32Float_Stencil8`
  `D32_SFLOAT_S8_UINT`). Draws test and write it as their depth-stencil state says, through
  dynamic state: a pipeline bakes the depth format alone, so a change of depth-stencil state or
  depth bias makes no pipeline. A state that tests or writes depth carries the static note
  `PrecisionNote::DepthDenormals` (`DepthStencilState::precision_note`): every driver measured but
  MoltenVK on an Apple M4 compares a denormal depth otherwise than Metal, and RADV and ANV store
  one a GPU write gives as a zero. A negative or NaN depth, which an Apple M3 Max compares by its
  magnitude and Macs of other GPUs otherwise, takes none: no clear, viewport or upload gives one,
  and Vulkan leaves a depth past the viewport's range undefined. In a pass without a depth
  attachment Vulkan skips the depth test, where Metal's documentation states no answer.
  `set_depth_bias` takes the bias, slope scale and clamp as given; a draw of triangles is biased
  where the bias or the slope scale is not zero and a draw of lines never, as Metal biases
  triangles alone, and the clamp bounds the bias as Metal's does (a positive clamp from above, a
  negative one from below, 0 not at all), under the static note `PrecisionNote::DeviceDepthBias`
  (`RenderCommandEncoder::DEPTH_BIAS_NOTE`): the slope measure, and a fixed-point attachment's
  unit, are the device's; Apple states neither. Where a pass has both a depth and a stencil
  attachment they are one texture's same level and slice, a format of depth and stencil, rendered
  through one view: Vulkan's rendering takes one view for both
  (`VUID-VkRenderingInfo-pDepthAttachment-06085`). A pipeline state's depth and stencil formats
  are the pass's, as its color formats are; the format query decides which depth and stencil
  formats a device renders, a texture of `RenderTarget` usage in one it does not is not made, and
  a pipeline state of one is the translator's refusal.
- A pass has two areas. Metal's render area is the smallest attachment's level, cut to
  `renderTargetWidth` and `renderTargetHeight` where they are set: every scissor, the default
  viewport and scissor, the areas a draw reads of its own attachments and the shadows are cut to
  it, so no draw rasterises past it. Vulkan's render area, where the load, store and resolve
  operations act, is Metal's rounded up to 32 pixels a side and cut to the smallest attachment's
  level, in every pass, with no call, barrier or pass of its own. A Mac clears that band too:
  Apple's page for the `Clear` load says "The GPU writes a value to every pixel in the attachment
  at the start of the render pass", and on an M3 Max and an M4 a `Clear` pass that draws cleared
  its area rounded up to 32 pixels a side, clipped to the attachment. So a `Clear` pass's band
  holds its clear value, a `Load` keeps the band, and a `DontCare` leaves it undefined, as Metal
  allows any value there. A resolving pass resolves the band too, from the samples its load left
  there ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)).
- A pass orders itself as a blit's copy does, with two barriers. The first runs it after every
  earlier command, makes their writes visible to it, and moves each attachment whose home layout is
  read-only to the attachment layout; one whose home is general or the attachment layout renders
  there. On a device with unified image layouts every attachment's home is general ([Floor](FLOOR.md): [Image
  layouts](FLOOR.md#image-layouts)), so no attachment moves for the pass, and a blit's or copy's image is copied at home with
  no move either; only a read through the feedback loop moves an image, to the feedback layout and
  home. It pays a barrier an encoder owed, and the hazard sets start again. It is recorded as the
  pass's rendering begins. Where the first draw reads an attachment the pass loads, the move to the
  feedback layout or the copy into the shadow goes ahead of the rendering, and its own barrier
  orders every earlier command and takes the attachment from home: with no other attachment to move,
  the pass records no first barrier. A pass that begins no rendering needs no first barrier unless
  it resolves an image directly. A pass that opens its command buffer (its command buffer's first
  command, or the first after an event's signal or wait) and moves no attachment records no first
  barrier: every command before it is in a command buffer that ended with a barrier ordering it
  before every later command on the queue. Nor does one right after a blit, whose last barrier did
  the same. The second, after the rendering ends, moves those attachments home and makes the pass's
  writes visible to every later command. Where no attachment moves, it is owed instead: the next
  command records it first, reaching every later command, and where the pass is the last command
  before the command buffer's end, the end's barrier is it. A command buffer of one pass whose
  attachments render at home has one barrier, its end's, one pass in `Metrics::passes`, and copies
  nothing.
- The barrier after a pass that wrote its attachments and resolve textures and nothing else names
  those images, not all memory: an image barrier each, from the attachment writes to every access of
  an image, from every stage to every stage. A driver whose attachments and shaders share a coherent
  cache then keeps it (on AMD, Mesa's RADV writes the whole second-level cache back and drops it for
  a global barrier after a write, and not for an image it knows is coherent there). It is a global
  barrier where the pass may have written anything else, or where the image's bytes are another
  resource's too: a draw whose functions write memory, an execution of an indirect command buffer,
  visibility results, a texture placed in a heap, over a buffer, of a surface or of an import, one
  rendered in a stand-in or an image of floats, a resolve into a buffer's bytes, resolves recorded
  with no rendering, a pass with no attachment, and more than 12 images since the last barrier. An
  image barrier of a depth or stencil texture names the level after the last one written too, and a
  write of the last of its several levels has a global one: on a Radeon 780M (RADV, Mesa 26.3.2) a
  barrier that named the first level of a `Depth32Float` texture's mip tail alone left every later
  read what the level held before the write. A copy into a texture ends the same way. A colour's
  barrier names what was written alone, which that GPU reads right in twelve formats. The barrier
  that ends each `VkCommandBuffer` names the images the same way. It is a global one where the
  buffer wrote Shared memory, signals an event, presents, or leaves nothing to name. The Khronos
  validation layer's silence in a recorded play is no proof of these barriers: over a whole play on
  a Radeon 780M (RADV, Mesa 26.3.2), with layer 1.4.363's synchronization checks asked for, a build
  that left out the barrier before every pass drew no message either. The runtime's own tests hold
  them: which images and writes each barrier names, and the values read after it.
- Before a pass, a barrier of images alone has only the pass's fragment and attachment stages wait,
  where nothing its earlier stages do could tell: its vertex work then runs beside the fragments
  of the passes before it. A copy, a dispatch or a pass that needs more waits for those images with
  every stage, in the first barrier before it. The pass waits with every stage where its first draw
  is of a render pipeline state that, in a stage before the fragments, uses a texture, writes memory
  or reads through something other than its slots, and where it starts with an execution of indirect
  commands. A later draw or execution that needs it ends the rendering once, for a barrier of every stage, but where a barrier of every stage
  already stands between the passes before and this one, as after a copy; the next pass that starts
  with the same state waits with every stage from its start, for as long as that state lives. The passes that
  waited so from their start are counted by cause (`Metrics::early_passes_vertex_texture` and the
  four after it). A visibility result buffer has no pass wait so: where the pass set a mode, one
  barrier of every stage goes ahead of the copy of its results where the pass's own had its fragment
  stages alone wait, and a pass that set none copies nothing.
  Without unified image layouts it gains nothing: there the end of each pass moves its images home
  by a barrier that has every stage wait.
  Measured against every stage waiting, in GPU time a frame. On an RX 7900 XTX (RADV, Mesa 26.3.2)
  0.955 and 0.964 ms against 1.076 and 1.077 ms, 10.8% less. On a Radeon 780M (the same driver)
  4.503 ms against 4.637 ms, 2.9% less, each side's 4 runs within 0.2%. On an RTX 2080 (620.85.02)
  and an Iris Xe (Mesa 26.2.6) no change past the runs' spread.
- A pass that touches nothing the passes since the last barrier touched begins with no barrier, and
  runs beside them (`Metrics::passes_apart`). It is one that moves no image and resolves nothing;
  whose attachments are images whose memory nothing else reaches, which no such pass rendered or
  bound as a texture; whose first draw's functions reach textures through their slots alone, none of them
  rendered by such a pass, and write no memory. Behind a pass that wrote memory or may have read
  through more than its slots every pass waits, as does one with `wait_for_fence` or
  `barrier_after_queue_stages`. A later draw that samples what such a pass rendered, or that may
  read through more than its slots, ends the rendering once for the barrier
  (`Metrics::rendering_interrupts`). The command buffer keeps 12 images rendered and 32 bound as
  textures since its last barrier; one more has the next pass wait. One bound and never sampled
  counts as read. Images are compared whole: a pass that
  samples another level or slice of one waits. Without unified image layouts it gains nothing, as
  each pass moves its attachments.
- On a driver of the driver-bug row `floor::DriverBug::UnblendedBetweenBlends`
  (`src/driver_bugs.rs`: RADV, every version), such a pass that clears a colour of one sample, where
  a draw since the last barrier blends, makes the clear itself: the attachment's load is
  `DONT_CARE`, and the first thing its rendering holds is a draw of the runtime's own that writes
  the clear colour over the whole render area into that attachment alone (`src/drawn_clears.rs`,
  `Metrics::clears_drawn`). There a blended draw can blend, at a few texels, over what lay under an
  unblended draw ahead of it, where an earlier blended draw over the same pixels, into any target,
  still runs, if the driver shades the unblended one 2x2 pixels at a time; and it makes the clear of
  an image of one sample and at most 512x512 texels by such a draw, as it keeps no compression for
  one (`radv_image_use_fast_clear_for_image_early`, `radv_image.c`, Mesa 26.3.2). The 512x512 is
  that bound and no measurement of ours. The runtime's draw declares the coverage mask, as below,
  and is shaded by the pixel. In a plain Vulkan program
  (`crates/metal2vulkan-devtools/examples/lost_clear_repro` holds the case) the driver's clear is
  lost on a Radeon 780M at Mesa 26.3.2 in 197 to 200 of 200 steps, and one drawn so in 0 of 32,000;
  on an RX 7900 XTX in 2 to 6 of 200; an RX 550 is right. No other driver takes such a draw, nor
  does a device without unified image layouts, an RX 550 among them: there each pass moves its
  target back by a barrier, which orders the blended draw. The draw costs less than the driver's
  clear up to 64 texels a side, and 0.1 to 0.2 µs of GPU time more at 256 and 512: 1.56, 23.3 and
  91.5 µs for a pass of 64, 256 and 512 texels a side with four blended draws, against 1.79, 23.1
  and 91.4, on that 780M at 800 MHz. Its pipelines, one for each set of attachment formats and each
  colour a state made for that set blends into, are made with that state's own `VkPipeline`, on the
  thread that makes it, at most 64 a device, so that no encoder makes one: a clear is lost only
  under a draw that blends.
- A pass whose clear that draw doesn't take begins behind a barrier in its place
  (`Metrics::pass_start_barriers`): an execution barrier between colour writes, which makes nothing
  visible and has no other stage wait. Those are a larger image, a pass of several layers, one whose
  format Metal holds in two planes, one on a device without the attachment feedback loop, a colour
  that no state of the pass's formats blends into (an integer format's, or a pass's with no such
  state), and one past the 64 pipelines. Behind the barrier the driver's own clear can still be
  lost, rarely ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)). Behind a barrier that makes writes visible, as a
  pass that shares an image with one before it has, none was in 70,000 steps on that 780M. A larger
  image waits because the driver makes a clear of any size by such a draw where it keeps no
  compression for the image, as for a linear one, or clears less than all of it
  (`radv_can_fast_clear_color` and `emit_color_clear`, `radv_meta_clear.c`), and Vulkan has no way
  to ask which it does.
- On such a driver every fragment function's module declares the coverage mask as an input that it
  does not read (`src/each_pixel.rs`), so that the three draws are right inside one pass. The
  unblended draw that is lost is one whose fragment function takes nothing that varies between
  fragments (no position, no interpolated value), as the driver's clear is: the driver shades such a
  draw 2x2 pixels at a time. It leaves the rate alone for a module that declares the mask, by its
  source and by the register it sets (Mesa 26.3.2). The declaration adds no instruction. Such a
  function then runs once a pixel and not once for four, as Metal's does: 20 full-screen fills of
  one colour at 2560x1440 take 1.35 ms of GPU time in place of 0.62 on that 780M at 2.2 GHz.
- The first mesh draw of a `VkCommandBuffer` has a barrier before it there, of every earlier command
  against the task stage and the indirect read, where none of all memory was recorded there yet;
  ahead of the rendering, and behind draws of vertex functions in one encoder the rendering ends
  once for it. By Vulkan's rules the barrier that ended the command buffer before, or the uploads,
  orders the draw already. Mesa's RADV runs the task stage on the compute engine, which waits for
  the graphics engine at a barrier of the draw's own command buffer alone (`radv_gang_barrier`,
  26.3.2): without one, an object function on a Radeon 780M read 0 from a texture whose upload led its
  submission. Every mesh draw has a task stage, the runtime's launcher where the program has no
  object function. A command buffer without a mesh draw records nothing for it.
- Refused, as Metal's validation stops them: an attachment's texture made without `RenderTarget`
  usage, but a colour texture of one sample whose image has the attachment usage
  (`Refusal::AttachmentUsage`, [Textures](TEXTURES.md#textures)), a level or slice past its texture's
  (`Refusal::AttachmentPlace`), a color attachment of a block-compressed, depth or stencil format, a
  depth attachment of a format without depth or a stencil attachment of a format without stencil
  (`Refusal::AttachmentFormat`). A refused descriptor leaves the command buffer open for another
  encoder. A pass may use all eight color attachments: the floor's `maxColorAttachments` is 8.
- An encoder holds Metal's render state: a pipeline state, the vertex and fragment functions'
  buffers (`set_vertex_buffer`, `set_vertex_bytes` and their offsets, the fragment's alike),
  textures (a draw whose function uses a texture slot whose texture lacks the usage its access
  there asks is `Refusal::TextureUsageAtSlot`, Textures: Texture slots and usage) and sampler
  states, up to 16 viewports and scissor rectangles, the cull mode, the
  front-facing winding, a depth-stencil state (`Device::new_depth_stencil_state`), the stencil
  references, the depth bias and the blend color, Metal's defaults where it set none. A vertex buffer slot serves
  the vertex function's buffer argument of its index and the vertex descriptor's layout of its
  index alike, a `set_vertex_bytes` copy too, read through the parameter ring's buffer.
- An encoder also holds the alpha test reference of OpenGL on Metal
  (`set_alpha_test_reference_value`, Apple's `setAlphaTestReferenceValue:` SPI): 1 until the
  encoder sets it, a reference set in an earlier encoder not kept, as an Apple M3 Max under macOS
  27.0.1 keeps it. A state with the private alpha test (`PrivateRenderState::alpha_test_enabled`,
  a compare function other than `Never` or `Always`) reads it at each draw, pushed as Metal's
  8-bit unorm code (`metal2vulkan::bind::alpha_test_code`), and its fragment function compares its
  color 0's alpha's code with it; a fragment that fails writes nothing.
- An encoder also holds the line width (`set_line_width`, Apple's `setLineWidth:` SPI): 1 until the
  encoder sets it, and every width is taken. On a device with `wideLines` ([Floor](FLOOR.md), [Chosen by a query](FLOOR.md#chosen-by-a-query))
  lines, a mesh function's among them, and the edges of triangles and patches in fill mode `Lines`
  draw at the width Metal draws (a whole number of sixteenths of a pixel, rounded down, up to 16),
  at most the widest of the device's `lineWidthRange`, and 1 pixel wide where Metal's is below 1; on
  any other they draw 1 pixel wide. What a line's pixels may differ by is its note's
  (`RenderCommandEncoder::LINE_NOTE`; [Accepted differences](../ACCEPTED-DIFFERENCES.md)). A draw of filled triangles or points
  runs alike at any width, as Metal's do. The width is dynamic state (`VK_DYNAMIC_STATE_LINE_WIDTH`)
  of the `VkPipeline`s that draw lines alone: the line class's, a mesh function's that emits lines,
  and the triangle and patch classes' under fill mode `Lines`. Every other's create info names no
  such state, and is the same on a device with the feature as on one without. A draw through a
  pipeline that takes the width records it (`vkCmdSetLineWidth`) where the command buffer holds
  another or none; the bind of a pipeline that does not take it leaves none.
- An encoder also holds the provoking vertex mode (`set_provoking_vertex_mode`, Apple's
  `setProvokingVertexMode:` SPI, which OpenGL on Metal sets): the first vertex until the encoder
  sets it, and then until it sets it again, whatever states and draws come between. For the last
  vertex a fragment function's flat inputs are read from a triangle's third vertex and a line's
  second, of strips, instances, indexed draws and a mesh function's primitives alike, and
  `[[barycentric_coord]]` weighs a strip's odd triangle `i` in the order `i + 1`, `i`, `i + 2`, not
  `i`, `i + 2`, `i + 1`, as Metal does on an Apple M3 Max under macOS 27.0.1. The commands of an
  indirect command buffer read the first vertex under both modes, as there. The mode is no command:
  a draw it shows in goes through the `VkPipeline` its state has for that vertex ([Render pipeline
  states](RENDER-PIPELINES.md)), `VkPipelineRasterizationProvokingVertexStateCreateInfoEXT` in its create info, and any
  other draw is the same under both, but that a strip drawn without an index buffer has restarts
  off, which act on indexed draws alone. `Device::supports_provoking_vertex_mode` answers whether the
  device has the last vertex ([Provoking vertex](FLOOR.md#provoking-vertex)); one without it refuses that mode
  ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)).
- An encoder also holds where its indexed strips and lists restart (`set_primitive_restart`):
  strips at the all-ones index of their index type (`PrimitiveRestart::AllOnes`), Metal's documented
  behaviour, until the encoder says another. `PrimitiveRestart::Index` is Apple's
  `setPrimitiveRestartEnabled:index:` SPI with `YES`, which OpenGL on Metal sets: a strip restarts
  at that index alone, or at its type's all-ones index where that is less, and every other index is
  a vertex, as on an Apple M3 Max under macOS 27.0.1 (`probes/primitive_restart.m` of the
  conformance suite). `PrimitiveRestart::Never` restarts no strip. A list restarts under none of
  them, and the commands of an indirect command buffer restart at all ones, their lists never,
  whatever their encoder holds, as on that Mac.
  Metal restarts lists of points, of lines and of triangles too, as it restarts strips, in a render
  pass whose descriptor has `setOpenGLModeEnabled:` with `YES`, an SPI that OpenGL on Metal sets; the
  same flag of a pipeline state changes nothing of it (the same probe). The flag of the runtime's
  pass descriptor (`RenderPassDescriptor::open_gl_mode_enabled`, the depth clip volume, below)
  changes no restart. The caller says at the encoder what the mode means there:
  `PrimitiveRestart::AllOnesInLists` at the encoder's start and for `setPrimitiveRestartEnabled:`
  with `YES`, `IndexInLists` for `setPrimitiveRestartEnabled:index:` with `YES`, and `Never` for a
  `NO` of either, whatever its index.
  An index is recorded (`vkCmdSetPrimitiveRestartIndexEXT`) at the first draw that restarts at it and
  after each later bind of an index buffer, which takes it away; a draw that restarts at all ones
  after one binds its index buffer again, and an encoder that sets nothing records nothing for it.
  `Never` clears the draw's primitive restart enable. `Device::supports_primitive_restart_index`
  answers whether the device takes an index, and `Device::supports_primitive_restart_in_lists`
  whether its lists restart too ([Restart index](FLOOR.md#restart-index)); one that does not refuses it ([Known
  gaps of render encoders](RENDER-ENCODER-GAPS.md)).
- `draw_primitives` and `draw_indexed_primitives` are one `vkCmdDraw` or `vkCmdDrawIndexed` each.
  A draw pushes its functions' fields in the one push range (the addresses of their buffer slots
  plus offsets, the resource IDs of their textures and sampler states, the state's constexpr
  sampler indices), binds the vertex buffers its vertex descriptor reads and the index buffer,
  each where the command buffer does not hold it bound so already, and sets the dynamic state the
  command buffer does not hold so already, whichever encoder set it.
  A draw or a dispatch whose push bytes the command buffer already holds pushes nothing: the push
  stays across pipelines, which share the one layout, so 2,000 draws of unchanged bindings are one
  push and 2,000 `vkCmdDraw`s, as Metal's bindings set once stay for the draws after them.
  `Counters::metrics`' `pushes` counts each push recorded and `pushes_held` each one skipped.
  A draw takes no barrier, as Metal orders none between the draws of one encoder, so a pass of
  any number of draws records the barriers a pass of one does. A draw of no vertices, indices or instances
  records nothing.
- A draw whose vertex or fragment function reaches a buffer bound where its address, its
  `gpuAddress` plus the offset, is not a multiple of the argument's alignment
  (`air.arg_type_align_size`, at most 16) is refused (`Refusal::BufferOffsetAlignment`) before
  anything is recorded, as a dispatch's is (compute encoders), but for a function the state lowers
  from its AIR whose argument of 8- or 16-byte alignment is bound at a multiple of 4 below it:
  plain Metal reaches each element at its own address there, and the draw draws through the
  state's content that holds those buffers to 4 (`LoweringInputs::word_bound_buffers`), kept
  in the device's map of contents under the state's key with the mask of those slots of both
  functions, and by the state among the last two it took. The first such draw lowers both functions again and makes
  the content's `VkPipeline` (a first-use wait); a draw after it finds the content. The encoder
  looks at its buffers again only after a change. A buffer a 64-bit atomic may reach is held to
  8 and refused off a multiple of 8. An execution of an indirect command buffer's commands
  draws through the state itself.
- `set_tessellation_factor_buffer` is `setTessellationFactorBuffer:offset:instanceStride:`, and
  `draw_patches` is `drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:`
  with a post-tessellation vertex function's state: one `vkCmdDraw` of `patchCount` vertices from
  `patchStart`, each patch one vertex of the state's patch list. The draw pushes the factor
  buffer's address plus its offset with the functions' fields, filled once per change of the
  state or a binding as every field is, so a patch draw records what a plain draw of the same
  bindings records. The factor buffer counts among the draw's reads as an index buffer does (a
  Managed one's device copy brought up to date first), and the command buffer keeps it until it
  retires. The draw's `numberOfPatchControlPoints` is each patch's count for a function that
  states none (`[[patch(quad)]]`), pushed with the addresses and taken as 1 below 1 and as 32 past
  it, and so is a command's, which its record holds; for any other it changes nothing: the function's own count is what Metal draws. A patch draw with a state that is not post-tessellation, or a draw of
  primitives with one that is, is `Refusal::PatchDraw`; a patch draw with no factor buffer
  `Refusal::NoTessellationFactorBuffer`; factors at an odd byte
  `Refusal::TessellationFactorOffset` (an offset 2 past a multiple of 4, which Metal's validation
  refuses, is read at that byte, as plain Metal reads it). A patch index buffer's address plus
  its offset is pushed the same way, 0 for a draw without one. A draw through a state of a
  per-instance factor step function with an odd `instanceStride` is
  `Refusal::TessellationFactorStride`.
- `set_tessellation_factor_scale` is `setTessellationFactorScale:`, which a patch draw through a
  state with `tessellationFactorScaleEnabled` pushes. Where Metal culls every patch (no scale set,
  0 or what rounds to it as a `half`, a negative scale, a NaN) such a draw records nothing.
- `draw_indexed_patches` is
  `drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:`,
  its index buffers a `PatchIndexBuffers`, with a state of a control-point index type (`UInt16`
  or `UInt32`): a draw as `draw_patches`'s that also pushes the control-point index buffer's
  address plus its offset. Each index buffer counts among the draw's reads as an index buffer
  does, and the command buffer keeps it until it retires. As Metal's validation refuses them
  (measured on an Apple M3 Max): `drawPatches` with a state of a control-point index type is
  `Refusal::PatchDrawWithIndexType`; `drawIndexedPatches` with a state of none
  `Refusal::IndexedPatchDrawWithoutIndexType`; a patch index buffer offset that is not a
  multiple of 4 `Refusal::PatchIndexBufferOffset`; a control-point index buffer offset that is
  not a multiple of the index size `Refusal::ControlPointIndexBufferOffset`; each direct and
  indirect.
- `draw_primitives_indirect` is `drawPrimitives:indirectBuffer:indirectBufferOffset:`,
  `draw_indexed_primitives_indirect` is
  `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:`
  `draw_patches_indirect` is
  `drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:` and
  `draw_indexed_patches_indirect` is
  `drawIndexedPatches:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:indirectBuffer:indirectBufferOffset:`: one
  `vkCmdDrawIndirect`, or `vkCmdDrawIndexedIndirect` for the indexed draw, on the buffer at its
  offset, which the GPU reads as Vulkan's own command, as Metal's
  `MTLDrawPrimitivesIndirectArguments`, `MTLDrawIndexedPrimitivesIndirectArguments` and
  `MTLDrawPatchIndirectArguments` lie as `VkDrawIndirectCommand` and `VkDrawIndexedIndirectCommand`
  do. A patch draw's patch count is the draw's vertex count unchanged, each patch one vertex as a
  direct patch draw's. The base instance is the device's own under the floor's
  `drawIndirectFirstInstance`. The arguments' buffer counts among the draw's reads as an index
  buffer does, and the command buffer keeps it until it retires; the pass's first barrier, and the
  encoder's memory barrier after a draw that wrote, make earlier writes visible to the GPU's read.
  The runtime never reads the arguments, so a count of 0 is recorded and draws nothing. An offset
  that is not a multiple of 4 is `Refusal::IndirectOffset`, as Metal's headers require; one that
  leaves fewer than the arguments' 16 bytes in the buffer (20 for an indexed draw) is
  `Refusal::IndirectArgumentsPastEnd`, the runtime's own check, as Vulkan's indirect draws read
  inside the buffer; arguments at a byte of the block's allocation that is not a multiple of 4 are
  `Refusal::ArgumentPlace`; an indexed draw's index offset that is not a multiple of the index size
  or is at or past the buffer's end is `Refusal::IndexBufferOffset`.
- A viewport is Vulkan's with its height negated (from `y + height`): framebuffer rows, the
  fragment position and derivatives follow Metal's clip space, whose y points up, and Metal's
  front-facing winding is Vulkan's front face of the same name. A viewport of no width or height,
  or with a NaN origin x, draws nothing, as Metal's. Metal clips a draw to the pixels its viewport
  covers, so the scissor is Metal's rectangle cut to them; a rectangle past Metal's render area,
  which Metal's validation stops, is cut to it, as plain Metal cuts it. A stencil reference
  saturates at 255, as Metal stores it.
- Vulkan takes no viewport of a negative width, through which Metal mirrors the draw, nor one past
  `maxViewportDimensions` and `viewportBoundsRange`, which the runtime takes as those of 16384 a
  side, Metal's largest texture's, on every device. A draw through one draws through the state's
  viewport twin: its content lowered again, its vertex function scaling and offsetting its
  position's x and y by the map each draw pushes, into the clip space of the viewport the draw
  records: the same pixels from their other end for a mirrored one, and for one past the bounds
  its part over the render area and as far around it as those bounds hold. So a draw covers,
  reads as its `[[position]]` and winds as Metal's does (the conformance suite's
  `mirrored-viewports` and `viewports-past-the-largest-target`), through the device's arithmetic
  (`RenderCommandEncoder::VIEWPORT_NOTE`). The twin folds the first viewport's map, or, for a
  function that writes `[[viewport_array_index]]`, that of the viewport each vertex selects, from
  the maps of every viewport set, which the draw's parameter block holds; it is made and
  held as the depth range twin below (`Metrics::viewport_twins`), and folds that range too where
  the draw needs both. Such a viewport that covers no pixel of Metal's render area, such as one
  whose origin lies far past it, draws nothing, as Metal's, and needs no twin: the draw records a
  viewport of no extent at the area's origin behind an empty scissor.
- On a driver of the driver-bug row `floor::DriverBug::WordsBesideTexels` (`src/driver_bugs.rs`:
  RADV, every version), a draw that reads bytes as words of a buffer that an earlier draw of its
  command buffer read as texels of a linear image over them, or the other way about, ends its
  rendering for a barrier and goes on behind it (`Metrics::rendering_interrupts`), once for each
  turn from one to the other. Vulkan asks for no barrier between two reads, and no other driver
  takes one here. A plain Vulkan program
  (`crates/metal2vulkan-devtools/examples/words_beside_texels_repro`) shows the fault on every
  Radeon run at Mesa 26.3.2, of 2,560 pairs of draws each: on an RX 550 (Polaris 12) words read by
  fragments behind texels read by fragments were wrong in 2,409 to 2,523, behind texels read by
  vertices in 320 and ahead of those in 217 to 255; on a Radeon 780M a vertex function's texels
  beside a fragment function's words in either order, in 106 to 147; on an RX 7900 XTX the same
  functions, 31 to 36 of them with the rendering ended between the draws. Two dispatches were right
  on all three, and so was every pair with a barrier from shader reads to shader reads between.
  Nothing is asked until an encoder binds such an image or a program declares one read; from there
  on the image counts as read as texels, and a draw whose resources or state changed is asked
  whether a buffer it reads lies over one held. Only behind the first that does, or where a buffer
  the command buffer used before lies over the image, does each such draw say what it reads. So one
  barrier too many can come where a draw reads words over an image that was bound and never read. A
  resource counts as read where `use_resource` declares it.
- A viewport depth range past `[0, 1]` (OpenGL's `[-1, 1]`) is set, as Metal and its API
  validation take it. Metal maps clip space's z through it unclamped into a fragment function's
  `[[position]].z`, a depth attachment stores that, and a `[[depth]]` output, clamped to
  `[0, 1]`, the depth test compares the clamped value, and clip space's `0 <= z <= w` clips
  whatever the range (an Apple M3 Max, macOS 27.0.1: the conformance crate's
  `probes/viewport_depth_past_unit.m`). The runtime enables no `VK_EXT_depth_range_unrestricted`,
  so it records the range cut to `[0, 1]`, which shows nowhere in a draw whose pass has no depth
  attachment and whose fragment function reads no `[[position]]` z or w, since clipping is in
  clip space; such a draw draws through the state's own content, as Metal's. Every other draw
  draws through the state's depth range twin: its content
  lowered again, its vertex function storing `znear * w + (zfar - znear) * z` as its position's
  z and its clip space's z bounds, `z` and `w - z`, as two clip distances after its own, drawn
  with the viewport at `[0, 1]` and the device's depth clamp (`depthClamp`, [Floor](FLOOR.md)). Under the
  `Clamp` depth clip mode the two distances clip nothing, by a word the draw pushes, and the
  viewport takes the range's part in `[0, 1]`, to which Metal clamps the depth there. So it clips,
  reads, stores and tests what Metal does, through the device's arithmetic
  (`RenderCommandEncoder::DEPTH_RANGE_NOTE`). The twin folds the first viewport's range, or,
  for a vertex function that writes `[[viewport_array_index]]`, that of the viewport each vertex
  selects (the conformance suite's `unlike-viewports-by-index`). A twin is made by the first draw of its content that needs it, on the encoding
  thread (`Metrics::depth_range_twins`, timed as a make at encode), and is kept in the device's
  map of contents, as any content, and by each state that drew through it. Whether a range is past `[0, 1]`
  is found when the viewports are set, and whether a draw is refused or goes through the twin
  when they, the pipeline state or the depth clip mode are set, so a draw reads one field for
  it.
- A pass whose descriptor has `RenderPassDescriptor::open_gl_mode_enabled`, Metal's
  `openGLModeEnabled` SPI, clips and maps clip space's z as OpenGL does. With `n` and `f` the
  viewport's near and far, the `Clip` depth clip mode keeps `-w <= z <= w`, and the depth is
  `n + z / w * (f - n)`, so `z = -w` comes to `2n - f`; the `Clamp` mode clips nothing and clamps the
  depth to `[2n - f, f]` (an Apple M3 Max, macOS 27.0.1: the conformance suite's
  `open-gl-pass-depth`). The draw's `VkPipeline` takes `negativeOneToOne`
  (`VK_EXT_depth_clip_control`, [Depth clip control](FLOOR.md#depth-clip-control)), and its viewports are recorded
  with depths `2n - f` to `f`. The mode is a baked state, as a pass's sample positions are, and part
  of the pre-rasterization library: a state's creation makes the `VkPipeline` of its own flag
  (`PrivateRenderState::open_gl_mode_enabled`), the pass decides at the draw, and the first draw of
  a state in a pass of the other mode makes that one, a front library and a link where the device
  has pipeline libraries. An encoder of any other pass does no more for it. A `2n - f` outside
  `[0, 1]`, which no `glDepthRange` gives, draws as Metal's where nothing shows the depth, and is a
  known gap elsewhere ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)).
- `set_viewports` and `set_scissor_rects` are `setViewports:count:` and
  `setScissorRects:count:`, 1 to 16 each, recorded with their count (`vkCmdSetViewportWithCount`,
  `vkCmdSetScissorWithCount`, so no pipeline is made for a count). A vertex function's
  `[[viewport_array_index]]` selects a viewport per primitive: the translator stores it to
  `ViewportIndex` ([Floor](FLOOR.md): `multiViewport`, `shaderOutputViewportIndex`), 0 for an index at or past
  the encoder's count, which a draw pushes, as Metal draws it through viewport 0. A draw of any
  other function draws through viewport 0. Vulkan takes as many scissors as viewports: each
  viewport's is the rectangle of its index, the one rectangle where one is set, and none past
  the rectangles set where several are, each cut to the pixels its viewport covers. The index is
  stored as the function writes it, as a layer index is (Layered rendering, below).
- A draw may read an attachment of its own pass through a texture, as Metal reads a render
  target ([Floor](FLOOR.md), [Attachment reads](FLOOR.md#attachment-reads)): through the attachment feedback loop where the device has it,
  else through a copy. The texture reaches the
  attachment's level and layer, the vertex function or the fragment function reads it and nothing
  writes it, and its image is a colour render target. Other attachments of the pass may render
  the same image at other levels or layers. Through the feedback loop, which moves the whole image
  and with it each attachment that renders it, a draw reads any of them; without the loop, only
  through a view of one level and one slice that is no cube and no 3D texture (a 2D texture, a 2D
  array of one slice, or a 2D multisample texture). Such a view reads its own slice, whichever
  layer the fragment writes. A slot a function of any stage only queries (its width,
  height, depth, array length, level count or sample count, which the translator lists with no
  access) reads no texel and is no such read:
  it moves nothing, copies nothing and is refused nothing, and its element names the texture's
  home, or the feedback layout once the pass moved the image. A
  texture in place over a buffer is read through the loop where its linear image took the
  feedback usage, else
  through a copy ([Memory blocks and buffers](MEMORY.md)); its home is general. Any other image's home is
  general where it has a storage view (made for shader writes, or of an
  unknown usage, where the device stores its format), shader-read-only where shaders read it,
  else the attachment layout, and its image takes the sampled and feedback usages where the
  device's image format query offers them beside the rest, the storage usage included, at the
  texture's sample count; where it refuses them, or offers fewer sample counts with them (the
  sampled usage's can be fewer than the attachment's), the image is made without them and a
  draw that reads it is `Gap::Draw`. A pass
  that reads no attachment through it records no move of it. Vulkan's feedback layout asks the attachment and sampled usages beside it and
  bars none (VUID-VkImageMemoryBarrier2-srcQueueFamilyIndex-07006); in it the image is only
  rendered and sampled. Through the feedback loop, at the pass's first such draw the rendering
  ends, one barrier moves the whole image to the feedback layout (the attachment's level and layer
  from the layout the pass renders it in, the rest from home), and the rendering begins again
  with the attachment in that layout; the pass's second barrier moves the whole image home, but
  where the image may stay for the next pass, below. Until then every draw of the
  pass reads the image's textures through their second elements (Set 1), a texture that reaches
  no rendered level among them. Vulkan asks a draw that reads an attachment in the feedback layout
  other than as an attachment to enable the loop for the colour aspect. Every render pipeline
  takes that enable as dynamic state (`VK_DYNAMIC_STATE_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT`) and
  no create flag of the loop's, so no draw makes a pipeline for the loop, and each draw sets it
  (`vkCmdSetAttachmentFeedbackLoopEnableEXT`): the colour aspect for a draw that reads an
  attachment through the loop (a texture that reaches the attachment's level and layer, a texture
  of an image the pass moved, through its second element, or a colour the fragment function
  fetches other than in place, below), none for every other draw. The enable is recorded before
  a command buffer's first draw and after that only where it changes, and set back to none before
  a rendering ends after a draw that set the colour aspect, so each rendering with a draw that
  reads through the loop records the colour aspect as a change, the rendering begun again after a
  move, or a barrier that ends it, among them. A read beyond a draw's slots (an argument buffer's texture, a
  resource ID) names the texture's own element, in its home layout, never the feedback layout, and
  sets nothing (`Metrics::unslotted_attachment_reads`, below). Each draw that reads an attachment
  through the loop, through a texture or by a fetch (below), counts in
  `Metrics::attachment_loop_reads`, its barriers in `Metrics::barriers`.
- An image a pass read through the feedback loop stays in the feedback layout at the pass's end,
  where nothing but the image reaches its memory (no heap placement, no texture over a buffer, no
  surface's plane, no import or export) and the pass rendered it as a colour attachment of its own.
  A later pass of the command buffer renders it there, and moves nothing where a draw reads it
  through the loop again (`Metrics::feedback_layouts_found`); one that samples it through its
  functions' slots reads its second element. It goes home before the rendering of a pass that clears
  it, or doesn't care what it held, and whose first draw reads none of it; at the end of the first
  pass that drew into it and read none of it through the loop; before a draw that may reach a texture
  past its slots or writes it; before a pass that resolves; before the first command of any other
  encoder; and always at its `VkCommandBuffer`'s end, so another command buffer finds it at home. A
  command buffer leaves 16 images there at a time, and one more goes home at its pass's end: a safety
  limit on what each draw compares, not a measured crossover.
- Beside what the pass renders, on a device without the feedback loop: a draw samples the image
  itself, with nothing copied, through a texture that reaches the attachment's level and layers and
  others of its image too, as each pass of a blur samples the whole of a pyramid one level of which
  it renders. Vulkan bars a draw from the level and layers its pass renders and from no other
  (VUID-vkCmdDraw-None-10795 and VUID-vkCmdDraw-None-12338; vkspec 1.4.366, 8.10.2), and asks one
  layout of all a view reaches (VUID-vkCmdDraw-imageLayout-00344): the general layout, in which
  the pass renders the attachment already (below). So one barrier moves the image's other levels
  and layers there before the pass's first such draw, the pass's second barrier moves them home,
  and until then every draw of the pass samples the image's textures through elements of set 1's
  fetch tail that name that layout ([Set 1 and index grants](SET-1.md)). An image whose home is the general
  layout moves nowhere, and its textures keep their own elements. The function may read any level,
  which a uniform can name, so nothing is asked of it but in what it may read of the attachment: a
  draw goes this way only where Metal leaves that undefined, as the pass's load wrote the level
  whole (`Clear` or `DontCare`, over the level's size) and no memory barrier came in the pass,
  whose encoder began its rendering itself. A function that reads the attachment there all the
  same has a data race under Metal, and makes an access Vulkan does not allow. A slot read only at
  its fragments' own pixels, of the attachment itself, goes in place or through a copy (below), and
  so does every read where the pass attaches or resolves into the image's bytes twice, where a read
  declaration (`use_resource`, `use_heap`) covers the image before the pass moved it, as a read
  beyond a draw's slots names the texture's home layout, where the pass renders the attachment in
  another layout, and where the fetch tail is absent or full.
- Beside the depth or the stencil a draw writes, on every device: a draw whose state writes the
  attached level samples the image itself through a texture that reaches that level and others, as
  each pass of a pyramid of depths, down or up, samples the whole of it and writes one level. It is
  the rule of the colours above, on devices with the feedback loop too, as a depth takes no feedback
  usage: the general layout (VUID-vkCmdDraw-None-10796 and -12339, -10797 and -12340 for the
  stencil), an image at home there moving nowhere, another once a pass and home at its end, and only
  where the pass's load wrote the level whole and no memory barrier came in the pass. Elsewhere Metal
  defines some of what the function reads there: of a level the pass loaded, the texels no draw of
  the pass writes, as they were before the pass; and behind a barrier over the render targets, which
  Apple's feature set tables give Mac2 GPUs and no Apple GPU, the texels the draws before it left,
  but for those the reading draw writes itself. No device reads them in a draw that writes the
  aspect, so the draw is refused in such a pass (`AttachmentReadCause::DepthStencil`, [Known gaps
  of render encoders](RENDER-ENCODER-GAPS.md)). A texture view of the levels the function reads, without the attached one, is
  no such read, and reads them in every pass.
- Through a copy, on a device without the feedback loop where the read is neither beside what the
  pass renders (above) nor in place (below),
  and for a surface plane or a texture in
  place over a buffer whose image took no feedback usage, a Direct3D 11 plane's on every device
  ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces); [Memory blocks and buffers](MEMORY.md)), the draw reads the image's shadow: an image of the same
  format, extent, levels and layers, made at the first draw that reads the image and freed with it
  (`Gauges::shadows` and `shadow_bytes`). A texture that reaches the attachment's level and layer
  reads the shadow through its second element. One that reaches neither reads the image at home.
  Fixed slices of a layered attachment and disjoint slices attached separately share the shadow
  image. Each rendered slice read this way has its own clear value and set of up-to-date areas.
  When consecutive render encoders in one command buffer segment read a mip chain on their
  first draw through a single shadow slot, they keep whole levels the shadow holds up to date.
  A view can start at any level and cover part of the chain. The next read refreshes the
  levels no view has copied or a pass has rendered since their last copy. The level a pass
  renders is one of those kept, unless the pass's load clears it.
  This holds for a single-layer 2D texture without shader writes, outside buffers and surfaces;
  a heap-placed texture with overlapping placements keeps it while no other placement is written
  and no alias move runs. A resolve, another shadow or a possible write outside the
  attachment drops that knowledge, as does an intervening encoder or segment boundary.
  Where the draw reads what the shadow does not hold, the rendering ends, one barrier orders every
  earlier command before the copies and moves what they copy to the transfer layouts, the copies
  are recorded (`Metrics::attachment_read_copies` and `attachment_read_copy_bytes`), one barrier
  moves it all back, and the rendering begins again. A memory barrier after draws, or a draw
  that fetches a colour attachment after draws, leaves what the shadow holds out of date only
  where those draws rendered since the last such barrier: the bounds of the scissors each draw
  records, on the attachment's level and layer, at most eight areas per rendered slice, then one
  area bounding them. The next draw that reads the image copies what it reads of those areas,
  beside what it reads past what the shadow holds. Until the next such barrier, a draw that
  reads inside what a copy since it brought up to date copies nothing of those areas there again
  (at most eight such areas per rendered slice, then the oldest is forgotten). Where a draw
  since the barrier may have written the image other than as its attachment (it writes memory,
  or executes an indirect command buffer), or the pass copied into memory outside its draws or
  resolves into the image,
  the barrier leaves the shadow holding nothing, and the next draw that reads the image copies
  all it reads again. Each draw records one rectangle for each rendered slice tracked in a
  shadow. A draw's copies into one shadow
  share no texel: where two would, the area bounding both is copied once. Their bytes are parted
  by read, at the fragment's own pixel or of all a texture reaches
  (`attachment_read_copy_bytes_own_pixel` and `attachment_read_copy_bytes_whole_texture`), and by
  when they come: the pass's first copy into the shadow, what a memory barrier left out of date
  (or, where it left the shadow holding nothing, all the next draw reads), or a read past what it
  holds (`attachment_read_copy_bytes_first_in_pass`, `attachment_read_copy_bytes_after_barrier`
  and `attachment_read_copy_bytes_beyond_held`). A slot the fragment
  function reads only at its own pixel reads the draw's scissor, a pixel wider each way, clamped
  into its level; any other slot, a vertex function's among them, reads every level and layer its
  texture reaches. What is new to the shadow is copied as one
  area where it is one (a wider scissor's band), else as the whole read, with no look-ahead. At the
  pass's first draw, where the pass cleared the attachment and every read of its level and layer
  lies in it alone and inside Metal's render area, and the shadow is of the attachment's format,
  the shadow's level and layer is cleared to the pass's clear colour between the same barriers
  instead of copied, so the clear writes the texels the pass's did. A draw of the pass before it,
  of any pipeline, leaves the copy, as does an attachment that is a view of another format than
  its texture's: the shadow keeps the texture's format, so a pass that clears such a view and
  reads it at its first draw and again after a memory barrier copies twice.
- A fragment function's read of a colour attachment (`[[color(n)]]`, framebuffer fetch) reads the
  attachment's texture at the fragment's own pixel, through its second element (or, for a swizzled
  attachment whose swizzle changes the format's read, through an unswizzled view in set 1's
  optional fetch tail; and through the feedback loop, where the pass renders another level or first
  slice than the texture's first, or a cube's faces, through a view of the level and layers it
  renders, in an element of that tail for each such part, kept for the texture's life), whose index
  the draw pushes (`PushField::FetchedColor`): in the feedback
  layout, in place through its input attachment or its tile image (below, which use identity
  attachment views directly), or through the image's shadow, copied at the draw's scissor a pixel
  wider each way, as above. Metal orders the read after every
  earlier fragment of the pass at the pixel, with no barrier from the program, so a fetching draw
  after a draw of the pass records a barrier first: through the loop in a pass of
  one sample, one by-region barrier inside the
  rendering (`memory_barrier`, below), and in place through an input attachment the same one,
  where a draw of the pass wrote a colour it reads with no barrier since; through the loop in a
  multisampled pass, the
  rendering ends, one global barrier is recorded and it begins again; and through a copy it copies
  what it reads into the shadow again: a pass of N draws that each fetch and write one colour
  over the pixels of the one before records N - 1 such barriers, or
  N - 1 copies, and in place one barrier more where the pass clears it, before the first. In place,
  a draw that fetches a colour no draw of the pass wrote records none after draws of the others,
  whose writes the next read of their own colours still waits on. Metal
  orders the read before every later fragment of the pass at the pixel too. A fetching draw that
  writes a colour, any colour, needs no barrier for it: its fragment's shader runs before the
  fragment's own colour writes, which Vulkan's rasterization order puts before a later draw's.
  After one that writes none (no colour output, or no channel in any write mask), the next draw
  that writes the colour it read records one barrier first, an execution dependency from the
  fragment shader to the colour attachment output, inside the rendering or around its end as the
  fetching draw's own; an execution of an indirect command buffer, whose commands may each set a
  pipeline, counts as writing every colour. So a texture's read at its fragments' own pixels, in
  place or through the loop, does once a memory barrier follows it. Without the barrier the Radeon
  RX 7900 XTX (Mesa 26.3.2) read the later draw's colour in whole passes. After a read through the
  loop beyond them, whatever its draw writes, and a memory barrier, the next draw that writes the
  colour ends the rendering for one global barrier, as no region of its writes holds the read's
  pixel. The reading draws count in
  `Metrics::colorless_attachment_reads`. A draw whose
  every fetch reads through a tile image pays none of these. The texture is a 2D
  texture (a 2D multisample one in a multisampled pass) whose first level and slice the pass
  renders, made with an index, of a colour render target's image, read by shaders or not, with a
  storage view or not: a texture of its own image, a surface plane's ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces)), or a
  texture's linear image in place over a buffer ([Memory blocks and buffers](MEMORY.md)). It
  may be a 2D array texture (a multisample one) too, whose first level the pass renders from its
  first slice, one layer or several: each fragment reads the layer it renders, as in Metal.
  Where the read is not in place (below), which takes an array at any slice with the state's own
  content, the draw without the feedback loop copies its scissor of each layer the pass renders, and
  the texture's second
  element holds a 2D array view, which Vulkan reads through an arrayed image alone, so
  `set_render_pipeline_state` binds, for a pass whose fetched attachment is such an array, the
  state's content whose fragment function fetches that colour as an arrayed image at Vulkan's
  `Layer` (`LoweringInputs::arrayed_fetches`), and, through the feedback loop, of a 3D texture as a
  3D image at the pass's first plane, which the draw pushes beside the element, and `Layer` past it
  (`LoweringInputs::volume_fetches`): made at the first such set and kept in the device's
  map of contents as any content, and by the state among the last two it took, which a later such
  set takes, as for a pass that lacks the state's colours (below). The state's own content is the
  same as without it.
- On a device without the feedback loop, every pass renders through a render pass object
  (`vkCmdBeginRenderPass2`), with a framebuffer of its views, in place of a dynamic rendering.
  In the own inputs form, the drawing subpass also takes its first colour attachments, as many
  as the device reads in place, as input attachments at the same indices:
  `floor::Capabilities::in_place_colors`, the least of the device's
  `maxPerStageDescriptorInputAttachments` and `maxDescriptorSetInputAttachments` and Metal's 8
  (Vulkan requires 4 of each limit). They include an `RGB10A8_2P_XR10` alpha plane below that
  count.
  These attachments use the general layout. The subpass has two by-region self-dependencies, from
  colour attachment writes to input attachment reads and from the fragment shader to the colour
  attachment output, the second with no access. A pass takes this form when each
  attachment below that count has the input attachment usage, is no depth plane of a 3D texture
  (which Vulkan takes as no input attachment), and the pass renders it in place.
  Every other pass takes the no inputs form, with no input attachment or self-dependency.
  Its draws read attachments by the copy form above where one exists.
  Where `floor::DriverBug::InputAttachmentReads` applies, a single-sample pass with a colour
  input references its inputs again in a second subpass. This subpass draws nothing and
  preserves the pass's other attachments, whose contents Vulkan leaves undefined otherwise. A
  by-region dependency orders it after the drawing subpass. On an Adreno 840 with Qualcomm's
  driver 0x8034a003 a single subpass can miss a write under a one-pixel scissor even with a
  by-region barrier before every read. The row starts at the first reported version,
  0x80320040. Other passes keep one subpass, including every pass with a resolve.
  To avoid the cost of the second subpass on passes that never read in place, a pass
  without transient attachments, second planes or a visibility result buffer starts in
  the no inputs form. It changes once, at a draw that needs inputs or an execution of
  indirect commands. If rendering has begun this costs one interruption to store and
  reload across a global barrier (`Metrics::rendering_interrupts`).
  A colour render target's image takes the input attachment usage where its image
  format query offers it beside the rest, a linear image in place (a texture over a buffer, a
  surface plane) where its linear tiling's features hold the colour attachment and its query
  offers it, its bytes still where they were, and its home is the general layout where it would
  be the attachment layout. A drawable takes it where its swapchain's images do. On lavapipe a
  pass of more than one layer has no inputs, by the driver-bug row
  `floor::DriverBug::LayeredInputReads`: at Mesa 26.2.4 the fragments of every layer read layer 0
  of one. A fragment
  function that needs an `RGB10A8_2P_XR10` alpha input has only the own inputs form.
  Every other render pipeline content can make its `VkPipeline`s against either form of its
  attachment formats and samples, and a draw takes the one of its pass's form: one
  `VkPipeline` of each form serves every pass of those formats, as Vulkan's render pass
  compatibility compares the subpass's attachment references by format and samples and ignores
  their layouts, the load and store operations and, of one subpass, the resolves. `finish_pipeline`
  makes the main pipelines of the own inputs form, which nearly every pass takes, and where passes
  may start in the no inputs form (above), which their attachments decide and no state tells, those
  of both forms at once. Any other pipeline is made by the first draw that takes it, which waits for
  it ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)). Where that was a main one of the no inputs form that
  `finish_pipeline` leaves to a draw, the cache directory keeps so (`renders/`, [The cache
  directory](COMPUTE-PIPELINES.md#the-cache-directory)), and `finish_pipeline` makes both forms' at once from the next device on. A depth or
  stencil format's aspect the pass does not attach is loaded, and stored with
  `VK_ATTACHMENT_STORE_OP_NONE`, so its texels stay. The device keeps the last 256 render pass
  objects its passes began, each command buffer those its passes began until it retires, and the
  render pass objects its live render pipeline contents were made against
  (`Gauges::render_passes`), and keeps the last 256 framebuffers in the same way
  (`Gauges::framebuffers`). A framebuffer names its views: one that names none (imageless) states
  each attachment image's format list, which a drawable's swapchain may make its images without.
  A `R32Float`, `RG32Float`, or `RGBA32Float` target with no native blend can evaluate supported
  blend equations in the fragment shader over its own ordered input attachment
  (`floor::Capabilities::raster_order`, without the feedback loop) or coherent tile image
  (`floor::Capabilities::tile_image_color_read`, with the feedback loop). The
  fragment shader blends in 32-bit float, and the Vulkan pipeline writes the
  result without fixed-function blending. It may be a 2D array texture, at any slice or several:
  either read is at the fragment's own layer. Without the feedback loop this content has only the
  own inputs form, and a draw in a pass without inputs gets `DrawKind::FetchedAttachment`. A copy
  between draws could lose contributions from earlier fragments of the same draw.
- In place, on a device without the feedback loop: a draw reads a colour attachment at the
  fragment's own pixel through the subpass's input attachment of that colour, with nothing
  copied, where the pass is of the own inputs form (above), the colour is one the device reads in
  place, and the read is a fragment function's colour read
  (`[[color(n)]]`) of the attachment's numeric class whose image holds its format itself (or an
  `A8Unorm`'s alpha in red, which the read moves to alpha), an `RGB10A8_2P_XR10` colour
  read with both planes among those colours, a colour input or blend destination of either `BGR10_XR`
  or `BGRA10_XR` format,
  whose red and blue the shader exchanges, or a texture slot the fragment function reads only at its
  own pixel, does not write, and binds a texture whose image, first
  level and layer, format held as itself, identity components, 2D type and single sample are the
  attachment's, and only that attachment renders the selected subresource. An input attachment
  follows the fragment's layer. A view of one slice in a layered pass therefore reads through the
  shadow. Such a pipeline's fragment
  function reads set 3, the input attachments, through the device's layout of them, the
  translator's in-place variant (`VariantKey::input_attachments`, which the runtime asks for every
  render content's own inputs form on such a device), and each read tests the word the draw
  pushes (`docs/RESOURCE-ID.md`, "In-place reads"), so one pipeline serves the draws whose texture
  is the attachment and those whose is not, and no draw makes a pipeline. For a colour read
  needing an `RGB10A8_2P_XR10` alpha input, the draw sets the in-place bit for the colour
  and the function takes alpha directly from the other input's red channel. Neither plane is
  selected by a texture slot. Where the no inputs form exists, it uses a second translation,
  lowered without the variant, whose slots, push fields and attachment reads are the first's
  (else the state is refused, `DrawInputCause::DescriptorSet`);
  the render record names its lowering too, so a later boot reads it with no lowering. A pass whose draws read in place writes one set 3, with the views of the
  colours it renders as their own inputs, taken from its command buffer's runs of the device's
  shared pools of 256 sets and given back as it retires (`Gauges::input_set_pools`, kept free as
  set 0's pools are). What Metal orders before such a read, draws of the pass before a memory
  barrier, draws that wrote a colour before that colour's read (`[[color(n)]]`), and the clear the
  rendering began with of a colour it reads, one
  barrier inside the subpass orders, by region, before the draw: the subpass's dependency on
  itself, from colour attachment writes to input attachment reads (`Metrics::in_pass_barriers`, of
  `Metrics::other_barriers`); the rendering does not end. The subpass's other dependency on itself
  orders such a read by a draw that writes no colour before the next draw that writes the colour
  (above). So a pass pays one at its first draw that
  reads a colour it cleared in place, and none for one it loaded: Vulkan names no read a clear is made
  visible to, and the UHD 630 under Intel's Windows driver, and earlier an RX 550 under Mesa's,
  read the texels from before the clear without it.
  Where `floor::Capabilities::raster_order` holds, the own inputs subpass also takes
  `VK_SUBPASS_DESCRIPTION_RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_BIT_EXT` and its
  pipelines that read input attachments take
  `VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT`; one that
  reads none takes no flag in that subpass. A fragment reading an input attachment then sees
  colour writes from earlier primitives of the same draw at its pixel, and from every earlier draw
  of the pass, so such a read records no barrier for them: a pass records one at its first draw
  that reads a colour it cleared, whose clear no fragment wrote, and no other. Qualcomm's driver
  is the exception, by the driver-bug row `floor::DriverBug::RasterOrderWrites`: on an Adreno 840
  (512.842.3) such a read missed what an earlier draw wrote through a pipeline without the flag,
  which Vulkan orders before it. There, where Metal orders the read after such a draw's write of
  the colour it reads, the pass records the by-region barrier before it. The row holds every
  version of that driver; Mesa's Turnip has none. The no inputs form takes neither flag.
  Each draw that reads so counts in `Metrics::attachment_in_place_reads`. Any other read of an
  attachment of the pass takes the copy form above: a slot read beyond the fragment's own pixel,
  of a view of another format, level, layer or components, of a format its image holds otherwise
  (single-plane XR's red and blue exchanged, `BGR10_XR`'s alpha read as one, through a texture
  slot, a channel order a view rearranges), of an array, cube, 3D or multisample texture, through
  a stand-in, or of a colour past those the device reads in place.
- In place through tile images, on a device with the feedback loop whose coherent tile-image
  colour reads the floor takes (`floor::Capabilities::tile_image_color_read`, [Attachment reads](FLOOR.md#attachment-reads)): every render content's fragment function is the translator's tile-image variant
  (`VariantKey::tile_image_attachments`), and a draw reads a colour attachment at the fragment's
  own pixel (and its sample, in a multisampled pass) through the attachment's tile image
  (`OpColorAttachmentReadEXT`), with no descriptor, no usage and no layout of its image asked,
  where the read is a fragment function's colour read (`[[color(n)]]`) of
  the attachment's numeric class whose image holds its format itself (or an `A8Unorm`'s alpha in
  red, or a colour input or blend destination of either `BGR10_XR` or `BGRA10_XR` format,
  decoded by the shader),
  and the pass renders the attachment itself, of one plane, not through a stand-in. The
  read is coherent: in rasterization order after the colour writes of every earlier fragment of
  the pixel, those of its own draw included, as Metal orders it, so no barrier goes before it, the
  rendering does not end, and the read records no `unordered-fetch-within-draw`; a
  color input's records `undefined-fetch-in-helpers` instead ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)). Each
  draw that reads so counts in `Metrics::attachment_in_place_reads`. The read tests the word the draw pushes, as the
  input attachment's does, so the draws whose read cannot go in place take the feedback loop with
  the same pipeline. No texture slot reads in place on such a device: a slot that reads an
  attachment of its pass takes the feedback loop, as does an `RGB10A8_2P_XR10` alpha plane.
- A draw that reads, through a texture, the depth or the stencil its own pass attaches, under a
  depth and stencil state that does not write that aspect, reads the attachment itself, from any
  function and on every device, with nothing copied: the pass attaches the aspect read-only, in
  the general layout under unified image layouts, else in the layout read-only in that aspect
  alone, loads it and stores nothing of it (`VK_ATTACHMENT_STORE_OP_NONE`), so the stencil may be
  written beside a depth that is read, and the depth beside a stencil. A pass that loads the
  aspect and never writes it begins so, and its rendering never ends for its reads. Where the load
  clears the aspect or an earlier draw of the pass wrote it, the rendering ends before the first
  draw that reads it, one barrier orders every earlier command before every later one, and the
  rendering begins again, read-only; so it does before the next draw that writes it, counted each
  in `Metrics::rendering_interrupts`. So a read sees what the load and the earlier draws of the
  pass wrote, where Metal leaves open which of the two it sees. A pass whose draws read neither
  records what it did. A draw that reads the depth or the stencil through an argument buffer
  (`use_resource`), and no slot, changes nothing: it reads the image as the pass holds it
  (`Metrics::unslotted_attachment_reads`).
- `memory_barrier`, `memory_barrier_with_scope` and `memory_barrier_with_resources` order alike,
  whatever the scope or the resources leave out. One after a draw of the encoder that wrote memory
  ends the rendering, records one barrier and begins the rendering again, loading what it stored.
  After draws that only rendered, in a pass that moved an image to the feedback layout, the barrier
  is owed to the next draw that reads an attachment through the loop. A draw whose every such read
  is at its fragments' own pixels (a slot the fragment function reads only at its own pixel, or a
  colour read; a vertex function's read is beyond them, as no barrier inside a rendering reaches the
  vertex stage, VUID-vkCmdPipelineBarrier2-srcStageMask-09556, and so is a pixel of another texture
  over other rows of the attachment's buffer), in a pass of one layer and one sample, records one
  global memory barrier inside the rendering, by region, from the colour attachments' writes to the
  fragment shader's sampled reads (`Metrics::in_pass_barriers`, of `Metrics::other_barriers`), which
  `dynamicRenderingLocalRead` allows ([Floor](FLOOR.md), [Attachment reads](FLOOR.md#attachment-reads)); the rendering does not end. So does
  a draw whose every such read is a colour read in a layered pass of one sample. Its regions are
  each one pixel of one layer, so it orders the pixels the draw reads and no other, and the memory
  barrier stays owed to a later draw that reads beyond its own pixels. Neither draw records it, and
  it stays owed, where the rectangle the draw covers, a pixel wider each way for its helper
  invocations, meets none that a draw since the last such barrier rendered: Vulkan's feedback loop
  holds reads and writes of an attachment apart pixel by pixel. From the pass's first read through
  the loop the encoder keeps the bounds of the scissors each draw that writes a colour records,
  whichever attachment it writes: at most eight, then the one rectangle bounding them ([Known gaps of
  render encoders](RENDER-ENCODER-GAPS.md)). A draw that reads beyond
  them, reads a slot in a layered pass or reads in a multisampled one pays it by ending the
  rendering: one global barrier is recorded and the rendering begins again, which orders every pixel
  the draw reads. Elsewhere it records nothing: everything before the pass is ordered before it, and
  a move orders everything before it. On a device without the feedback loop it records nothing
  either, and after draws every shadow holds nothing from then: the next draw that reads an
  attachment copies what it reads again, after what the earlier draws rendered, and the next draw
  that reads one in place records the in-pass barrier first (above). A draw that needs a copy first,
  of a texture over a buffer in an image of its own or over a Managed buffer's device copy, records
  it the same way, between the rendering's end and its new beginning. Each such end and new
  beginning inside one encoder counts in `Metrics::rendering_interrupts`. Fences record nothing, as
  in a compute encoder.
- Refused, as Metal's validation stops them: a draw with no pipeline state
  (`Refusal::NoPipeline`), a vertex buffer that vertex input fetches from and that is not bound
  (`Refusal::NoBufferAtIndex`) or bound at an offset past its length
  (`Refusal::VertexBufferOffset`), an index offset that is not a multiple of the index size or
  indices past the buffer (`Refusal::IndexBufferOffset`), a viewport field NaN or infinite but its
  origin's x (`Refusal::ViewportNotFinite`), and a stencil test in a pass without a stencil
  attachment (`Refusal::StencilAttachment`).
- A pipeline state that names colours past its pass's last colour attachment, its colour formats
  up to that attachment, its depth and stencil formats and its raster sample count all the pass's,
  which Metal's validation stops ("For color attachment 1, the renderPipelineState pixelFormat
  must be MTLPixelFormatInvalid, as no texture is set."), is drawn, as plain Metal draws it
  (`pass-pipeline-color-unattached`, an Apple M3 Max under macOS 27.0.1):
  `set_render_pipeline_state` binds the state of its descriptor without those colours, whose
  fragment function stores them nowhere. The first such set makes that state's content, which the
  device's map of contents keeps as any content, and its first draw makes its `VkPipeline`, a
  first-use wait (`first_use_unfinished_waits`): about 3.3 ms once per state and pass shape on an
  RTX 5080 Laptop card, from a proxy (a state of the same functions with colour 0 alone). The state
  keeps that content among the last two it took, so a later such set takes it with no key of the
  descriptor and no lookup of the map (`Metrics::content_lookups_at_encode`); only a state that
  meets a third such pass shape keys the descriptor and looks a content up again, about 14,500
  user-space instructions on lavapipe, where a set of a state that renders into its pass is 140
  and takes neither, nor do its draws. Every render state keeps its descriptor while it lives, and through it its functions' own
  modules, not their libraries ([Compute pipeline states](COMPUTE-PIPELINES.md)). Keeping it costs every render state's make
  the descriptor's copy, and its drop the copy's: a make of a content the device already holds takes
  about 13,500 user-space instructions on lavapipe against about 11,800 without it, once a state and
  never a draw. A state that names a colour its pass leaves unset between two colour attachments
  stays refused (`DrawKind::AttachmentFormats`): there plain Metal writes that colour's value into
  the next attachment (`pass-pipeline-color-unattached-between`).
- A draw of a pipeline state whose rasterization is disabled runs its vertex function in a pass of
  any attachments and any sample count, one with no attachment among them, as Metal runs it, its
  API validation silent (`crates/metal2vulkan-conformance/probes/unrasterized_draw_in_any_pass.m`,
  an Apple M3 Max under macOS 27.0.1): nothing of it reaches an attachment. Vulkan holds every
  draw's pipeline to its rendering's formats and samples, rasterizer discard or not, so where the
  state's are not the pass's, `set_render_pipeline_state` binds the state of its descriptor with
  the pass's and no fragment function, made, kept and counted as the state without a pass's lacked
  colours is.
