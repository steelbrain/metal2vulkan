# Known gaps of render encoders

- There is no parallel render command encoder (`MTLParallelRenderCommandEncoder`). A consumer writes
  its children's calls one after another into one render encoder, in the order the children were
  made, each from an encoder's default state. What a guest sees is the same (the conformance cases
  `parallel-render-encoders-draw-as-made` and `parallel-render-encoder-store-actions` compare that
  join with Metal), but encoding on several threads is no faster for it.
- Render encoders in a row, on one set of attachments, share a rendering only as [Render encoders](RENDER-ENCODERS.md) says (One rendering for render encoders in a row). Each ends in a store, and the next begins with a barrier
  and a load, where a copy between them writes bytes an earlier draw of the segment reads, as a
  program does that updates one range of one buffer between every two draws; where a command of the
  segment may reach a buffer through an address, an argument buffer or an indirect command buffer;
  where a side of the copy is placed in a heap, or is a Managed buffer with a texture over it; where a
  fill, a copy of a texture or a dispatch comes between; and where the pass renders a plane of a 3D
  texture, a memoryless texture, a YCbCr one, or in a stand-in. Metal encodes a pass for each such
  encoder too; what the runtime adds is Vulkan's barriers between them.
- Between passes a barrier has the fragment stages alone wait where that is enough ([Render encoders](RENDER-ENCODERS.md)).
  On an RX 550 (RADV, Mesa 26.3.2) the harness's `pass_chain`, 64 passes that each read the target of
  the one before, takes 2 to 3% more GPU time so than behind a barrier of every stage, where shaders
  may also write the targets; on an RX 7900 XTX (the same driver) the barrier of every stage takes
  20% more.
- On a device without the attachment feedback loop whose input attachment limits take fewer than 8
  (`floor::Capabilities::in_place_colors`), a fragment function's read of a color attachment past
  them, `[[color(7)]]` where they take 7, reads a copy of the attachment made before the draw: the
  rendering ends for it, and overlapping triangles of one draw read what the attachment held before
  the draw. Intel's Windows driver reports 7. A colour of a format the device does not blend, or an
  `RGB10A8_2P_XR10` alpha plane, past them is refused as it is on a device with neither read.
- On RADV (measured on a Radeon 780M at Mesa 26.3.2), a blended draw can still blend at a few texels
  over what its target held before the clear its pass began with, where the runtime leaves the clear
  to the driver and puts the barrier of the row `floor::DriverBug::UnblendedBetweenBlends` before it
  ([Render encoders](RENDER-ENCODERS.md)): in a plain Vulkan program 2 of 32,000 steps lost an 8x8 target's clear behind
  that barrier. It takes a clear the driver makes by a draw of its own, which it shades 2x2 pixels
  at a time: a pass of several layers, or a larger image the driver keeps no compression for. Vulkan
  has no way to ask it for another clear.
- The bound of 128 ranges of bytes a segment's commands are told apart by is fixed, the same on every
  device, as each copy between two such encoders is compared with every range held (a copy with no
  rendering open before it is compared with none). That comparing does not show in the time to
  encode a render encoder of one draw and its copy: on the host of an Iris Xe, the least of 60
  frames in each of two runs is 2.9 and 3.0 µs in command buffers of 16 such encoders, and 2.2 µs in
  both with 100, which hold up to 100 ranges. A larger bound is not measured.
- A mesh pipeline state draws only in a pass its own content renders into
  (`DrawKind::AttachmentFormats`), as a mesh state keeps no descriptor to make another from: one
  whose rasterization is disabled in a pass of its own formats and sample count, and any other in a
  pass that has each colour its descriptor names and, for a colour its fragment function fetches
  (`[[color(n)]]`) that the device does not read in place, whose attachment there is neither a 2D
  array rendered in layers nor a 3D texture.
- On a device without the attachment feedback loop, every pass renders through a render pass
  object ([Render encoders](RENDER-ENCODERS.md)). Each render pipeline content's `VkPipeline`s are made against a
  render pass object in place of dynamic rendering, so a pipeline cache a device without the loop
  wrote before holds none of them. The device keeps the last 256 framebuffers its passes began
  through, each for its views and render pass object while they live; a pass over views it keeps
  none for makes one, CPU work a dynamic rendering does not do.
  Encoding through render pass objects costs more on the
  encoding thread, measured on lavapipe (LLVM 23.1.1) in a release build through a device without
  the loop against dynamic rendering, by the runtime's stream-shaped encoder budget (each pass
  loads its target, sets its state and draws once): a pass took 20,112 to 20,211 instructions
  against 15,874 to 15,880 (+27%). Most of it is the driver's render pass begin and end, 1,957
  and 1,132 instructions against dynamic rendering's 262 and 175. Lavapipe emulates render passes on dynamic rendering, so a driver
  that implements them may cost otherwise; the UHD 630's figure is unmeasured. A content whose
  fragment function reads a colour in place is translated twice, the second time for the no inputs
  form: compile time at each first boot (kept in the device's caches, so a later boot reads it).
  The first draw of a content in a pass of the form `finish_pipeline` did not make waits for a
  `vkCreateGraphicsPipelines` call, once per content, class and raster state
  (`Metrics::first_use_waits`): the main ones with a cache directory in the first session alone, and
  none where `floor::DriverBug::InputAttachmentReads` applies, whose states have both forms made,
  the others, those of a mesh state and those of draws from an indirect command buffer in every
  session. Where `finish_pipeline` makes both forms' it makes them at once, the no inputs form's on
  one helper thread that lives only for the call (the creating threads, [Compute pipeline states](COMPUTE-PIPELINES.md)),
  so a wait for it is the longer create's rather than the two creates' sum. On lavapipe through a driver shim that hides the loop, in states-only plays of a recorded stream
  with every cache empty and each state made on one thread, alternated, the longest state make
  (its creation and its `finish_pipeline`) took 445 and 454 ms against 555 and 539 ms with the
  creates one after the other, and the states' makes 3.61 and 3.69 s against 4.00 and 4.02 s in
  all; the creates' own time, summed, grew from 2.65 and 2.64 s to 3.31 and 3.40 s, two creates of
  a make running at once. Those plays made every state's both forms. A draw that
  reads a colour attachment in place after draws of the pass that wrote the colour, after a memory
  barrier that follows a draw, or after the colour's
  clear the rendering began with, records one by-region barrier inside the subpass
  (`Metrics::in_pass_barriers`), and each fragment read that
  may go in place tests the word its draw pushed; a pass whose draws read in place writes one
  set 3 (`Gauges::input_set_pools`). A pass with a colour among those the device reads in place that is not its own input (a
  drawable whose swapchain's images take no input attachment usage, a linear image whose query
  refused it, a Direct3D 11 plane, a stand-in) takes the no inputs form, so its draws read every
  attachment by the copy form, its colours that take the input usage among them. A colour the device reads in place
  whose image takes the input attachment usage renders in the general layout, not the attachment
  layout, in passes of both forms: on the UHD 630 the measured result is a gain (more presents a
  second, no own-pixel copies), and on any other device without the loop that layout's cost is
  unmeasured. In a pass of either form, a fragment read of a colour the pass renders that is not
  at the fragment's own pixel (a sample, a gather, or a read at another coordinate, level or
  offset) still takes the copy form where Metal defines what the read finds in the attachment, of a
  loaded level or behind a memory barrier, and where the texture reaches the attachment alone
  ([Render encoders](RENDER-ENCODERS.md), "Beside what the pass renders"): Vulkan lets a draw read a colour attachment
  other than as an attachment only where neither that draw nor an earlier command of the subpass,
  nor its load, store or resolve, writes it (VUID-vkCmdDraw-None-10795 and
  VUID-vkCmdDraw-None-12338), and an input attachment reads the fragment's own pixel alone. On the
  UHD 630 under Intel's Windows driver, two boots with their plays copied about 8 GB each so
  (`attachment_read_copy_bytes_whole_texture`), at boot, at each program's launch and load and at
  its teardown, and 0 bytes a present in steady playback, from about 10 to 13 s into each play.

- A draw under a viewport depth range past `[0, 1]` that its depth attachment or fragment
  function reads draws through its state's depth range twin (`set_viewport`, [Render encoders](RENDER-ENCODERS.md)), whose
  lowering and `VkPipeline` compile are a stall of the first such draw of each content: 1.3 to
  1.5 ms on lavapipe (Mesa 26.2.6) and 5.1 to 5.5 ms on an RTX 3090 (NVIDIA 620.70.06), three runs
  each of release builds with the drivers' disk shader caches off, the twin's lowering up to
  1.4 ms of it. The twin holds `VkPipeline`s of its own beside its content's: at most 8 (the
  triangle class's 4, the line and the point class's 2 each) for each depth clip mode it draws
  under, and as many again for its words twin where the content has one, so a content and its twin
  hold at most 64 where the content alone holds 32, while a state or the device's map of contents
  holds them, and on a device without the attachment feedback loop twice as many, one of each
  render pass object form. Its two clip distances need the device's `maxClipDistances` and
  `maxCombinedClipAndCullDistances` to take the vertex function's own and 2 more: a draw of a
  function past them is refused with the translator's limit refusal (`Error::Translation`), kept
  with the state so its later draws answer it without lowering again. Under the `Clamp` depth clip
  mode a draw through a range all of which lies past `[0, 1]`, whose fragment function may read
  `[[position]]`'s z or w, is refused
  (`DrawKind::Viewport`): the viewport it takes maps every depth to one end. So is a draw of a
  vertex function the consumer compiled, which has no AIR to fold, and a mesh draw, which has no vertex function: the fold in a mesh
  function that writes no per-primitive viewport index is not built. A mesh state lowers none of
  its functions apart from its compile, so its fragment function, from its AIR, is taken to read
  `[[position]]`'s z or w, and its draws under such a range are refused with or without a depth
  attachment. A viewport twin (`set_viewport`, [Render encoders](RENDER-ENCODERS.md)) is as much a stall of the first draw through
  it of each content, unmeasured, and holds as many `VkPipeline`s; a content whose draws need its
  map, its range and both holds three twins.
- On a device with the attachment feedback loop, a draw sets the loop's enable to the colour
  aspect only where it reads an attachment through the loop: a texture that reaches the
  attachment's level and layer, a texture of an image the pass moved, or a colour the fragment
  function fetches other than in place. Every other draw sets none, so a driver that renders a
  rendering in system memory once a draw of it enables the loop keeps a rendering with no such
  draw on its tiled path. No tile GPU ran; the gain on one is unmeasured. The enable costs a draw
  a call where it changes, and a rendering one more before its end after a draw that set the
  colour aspect. On the M3 Max under KosmicKrisp the enable has no effect: KosmicKrisp's
  source (Mesa 26.3.1) reads no feedback-loop state of a pipeline or a command buffer.
- On a device with the attachment feedback loop, a draw that reads an attachment through the loop
  after draws Metal orders before it (a memory barrier after them, or a colour read) ends the
  rendering, records one global barrier and begins it again, storing and loading its attachments
  (`Metrics::rendering_interrupts`), where it reads beyond its fragments' own pixels, reads a
  slot in a layered pass or reads in a multisampled one; only a draw whose reads are at its own
  pixels, in a pass of one layer and one sample, or are colour reads, in a layered pass of one
  sample, takes the by-region barrier inside the rendering (`memory_barrier`, [Render encoders](RENDER-ENCODERS.md)). In a layered
  pass a slot may read another layer than its fragment's. In a multisampled pass a
  slot may read another sample, but a colour read (`[[color(n)]]`) reads its fragment's own sample,
  which a by-region barrier would order: Vulkan splits a by-region dependency between operations of
  the same sample count into regions of one sample each, and a device that lists
  `VK_KHR_dynamic_rendering_local_read` takes its multisampled attachments' local reads whole.
  Such a colour read still ends the rendering, as no test here orders a multisampled read through
  the loop after a barrier inside the rendering.
- A draw whose reads through the loop are at its own pixels records the by-region barrier where the
  rectangle it draws meets one that bounds what earlier draws rendered (`memory_barrier`, [Render encoders](RENDER-ENCODERS.md)),
  whether or not a pixel of the two does. The rectangles are the scissors', not the primitives', and
  name no attachment, so a draw that wrote another colour of the pass counts too. The encoder keeps
  at most eight, then the one bounding them, the same on every device: a fixed bound. On two desktop
  recordings, played on a Radeon 780M and on lavapipe, eight record within 3% of the barriers that
  keeping every rectangle and the attachments each draw wrote would.
- A pass whose first draw reads, through the loop, a target its load clears begins its rendering for
  the clear, ends it, moves the target and begins it again
  (`Metrics::renderings_before_first_draw`). Beginning in the feedback layout, with one by-region
  barrier for the clear, costs less in counts and more in time: on a Radeon RX 7900 XTX (Mesa
  26.3.2), whose colour compression is off in that layout, a target drawn over, then cleared and
  read by a small draw took 101 µs against 63 at 3840 × 2160 and 9 against 8 at 256 × 256, each
  the two passes' GPU time. Moved from the undefined layout, the large target took the same as now
  and the small one still 9.
- A draw that reads its own pass's attachment through an argument buffer or a resource ID reads a
  descriptor whose layout differs from the image's, which Vulkan leaves undefined
  (`VUID-vkCmdDraw-imageLayout-00344`); such draws count in
  `Metrics::unslotted_attachment_reads`, and the image is back in its home layout once the pass
  ends.
- An indexed indirect draw's index count is the GPU's to read, so a count that runs past the index
  buffer is not refused, as a direct draw's is (`Refusal::IndexBufferOffset`, which Metal's
  validation stops). The index buffer is bound from the indices to the end of the block's
  `VkBuffer`, so such a draw reads the block's later bytes as indices, and a count past the block's
  end is outside Vulkan's valid usage without `robustBufferAccess2`, which the floor does not
  require (`VUID-vkCmdDrawIndexedIndirect-robustBufferAccess2-08798`).
- On the Mac host (KosmicKrisp, Mesa 26.3.1, on an Apple M3 Max), a strip of 32-bit indices restarts
  at `0xffffffff` under `PrimitiveRestart::Never` too: the driver draws over Metal, whose strips
  always restart at the index type's all ones, and widens 8-bit and 16-bit indices alone to get out
  of it (`requires_unroll_index_promotion`). No draw of Metal's public API asks for `Never`: it is
  the answer to OpenGL mode's `setPrimitiveRestartEnabled:` with `NO`.
- On the Mac host (KosmicKrisp, Mesa 26.3.1, on an Apple M3 Max), each read through the loop after a
  draw ends the driver's Metal render encoder and begins another, as every barrier from attachment
  writes to texture reads does there: 16 full-screen draws at 1920 x 1080 that each read their own
  pixel of a `BGRA8Unorm` target take 1.03 ms of GPU time, and 0.17 ms through an input attachment,
  which the driver turns into Metal's framebuffer fetch (a plain Vulkan program; one such draw takes
  0.12 ms either way). The runtime keeps the loop: on RADV every input attachment read takes the
  fragment's layer too, which its fast-linked pipelines ([Floor](FLOOR.md), [Pipeline libraries](FLOOR.md#pipeline-libraries)) unpack in every
  fragment: the same 16 draws are 9 to 10% slower so on the RX 7900 XTX (171 against 186 and 190
  us), and no Vulkan query tells the two drivers apart. Coherent tile images ([Floor](FLOOR.md), [Attachment
  reads](FLOOR.md#attachment-reads)), which KosmicKrisp does not list, would give a `[[color(n)]]` read the fetch.
- On the Mac host (KosmicKrisp, Mesa 26.3.1, on an Apple M3 Max), an indirect patch draw
  (`draw_patches_indirect`, `draw_indexed_patches_indirect`) of more than one instance can draw a
  patch of an instance past the first from an earlier instance's data: the patch is missing where it
  belongs, and a patch at a position past the draw's last (`patch_start` plus the patch count or
  more) is drawn in its place with the earlier instance's index. It is a race, so which patches go
  wrong varies from one draw to the next, and a draw can be right. The runtime records the draw as
  one `vkCmdDrawIndirect` of Metal's arguments, as on every device, and keeps that one form on every
  device: every form that would hand the driver no such draw writes a new indirect command from the
  guest's arguments outside the render pass, so it would copy those arguments and end and restart
  the pass at every indirect patch draw on every device. The cause, read from the driver's source
  and from three kept runs of the runtime's tests: the driver runs a tessellated draw's vertex stage
  as a compute dispatch, and for an indirect draw it dispatches the vertex count as that many
  threadgroups of 64 threads, not as that many threads, with no bound on the vertex index. The
  invocations past the count of each instance store their outputs (a patch's position and instance
  index) over the vertex outputs of the instances after it, up to 63 of them, in the same dispatch
  as those instances' own invocations, and whichever store lands last is drawn. The runtime's
  control stage has one output vertex, so the driver's control-stage dispatch is a direct draw's
  size and overruns nothing, and the last instance's vertex overrun lands in the driver's memory
  past the draw's vertex outputs, which only work after it takes and writes: by the same source, an
  indirect patch draw of one instance is right. Measured with a bare Vulkan program of the runtime's
  shape, with no runtime code (3 patches of one control point from vertex 1, a control stage of one
  output vertex, 16 rounds of each draw): under KosmicKrisp each of the 16 indirect draws of 8
  instances was wrong, with vertex indices 4 to 18 of earlier instances drawn in place of later
  instances' patches (instance 2's reaching instance 7, the last), while every indirect draw of 1
  instance and every direct draw of 1 and of 8 instances was right, and the validation layer
  reported nothing; under MoltenVK on the same GPU every draw was right. Four of the runtime's
  device tests draw patches of two instances with `indirect` true, and each fails there in some runs
  and passes in others: `every_device_steps_the_tessellation_factors_per_instance`,
  `every_device_reads_a_patch_draw_s_base_instance_after_tessellation`,
  `every_device_reads_a_patch_s_position_as_its_primitive_id_under_a_patch_index_buffer` and
  `every_device_reads_control_points_and_patch_indices_through_their_index_buffers`, a failing run
  of the last leaving the second instance's two drawn patches missing and the first instance's
  positions 5 and 6 drawn in their place. The second and the third pass on RADV on the RX 7900 XTX
  and the Radeon 780M and on lavapipe, the last on RADV on the same two, and the first on lavapipe.
  The conformance cases `tessellation-factor-steps-indirect` and `shader-patch-draw-bases` make such
  draws too: on the Mac host their three sites of two instances match Metal in most replays and
  differ in some, so the ledger, whose rows hold one answer each, has no row for them.
- Refused by `Gap::Draw`, naming its `DrawKind`: the triangle fill mode `Lines` on a device without
  `fillModeNonSolid` (KosmicKrisp on the M3 Max, of the venues dumped) (`FillMode`,
  `set_triangle_fill_mode`), no viewport or scissor rectangle, or more than 16 (`Viewports`,
  `set_viewports`, `set_scissor_rects`), the last vertex as the provoking one
  (`ProvokingVertexMode::LastVertex`) on a device that does not answer
  `Device::supports_provoking_vertex_mode` (MoltenVK on an Apple M3 Max, of the devices read)
  (`ProvokingVertex`, `set_provoking_vertex_mode`), each refused where it is set, the encoder's state
  unchanged; the replay streams set Metal's defaults alone, which those setters take as nothing; a
  strip or a list that restarts at an index other than its type's all-ones one, on a device without
  `VK_EXT_primitive_restart_index` (a GTX 1060 under NVIDIA 580.178.04, of the devices read)
  (`PrimitiveRestartIndex`: `set_primitive_restart` refuses an index below `0xffff`, and the draw of
  32-bit indices any other); a restart of lists too, as in a Metal pass in OpenGL mode
  (`PrimitiveRestart::AllOnesInLists`, `PrimitiveRestart::IndexInLists`), on a device without
  `VK_EXT_primitive_topology_list_restart` (`PrimitiveRestartInLists`), refused where it is set, the
  encoder's restart unchanged; a draw through
  a viewport of a negative width or past the bounds of 16384 a side, or of a depth range past `[0,
  1]` where the draw's pass has a depth attachment or its fragment function may read
  `[[position]]`'s z or w, that no twin draws (for a vertex function the
  consumer compiled, for a mesh draw, or, under the `Clamp` mode, for a depth range all past
  `[0, 1]` whose `[[position]]`'s z or w is read: [Render encoders](RENDER-ENCODERS.md), and the depth range twin's known gap)
  (`Viewport`); a pipeline state whose formats are not the pass's
  attachments' (but for colours past the pass's last colour attachment, [Render encoders](RENDER-ENCODERS.md)), a draw that binds a
  texture whose image the pass renders, where neither the feedback loop nor a copy reads it
  (`AttachmentRead`, its `AttachmentReadCause` naming why): on every device, with the attachment
  feedback loop or without it, a written one, one of the
  depth or the stencil of the pass's attachment by a draw whose own depth and stencil state writes
  it, where the pass loaded it or a memory barrier came in the pass (`DepthStencil`; a draw that does
  not write it reads it, and one of a pass that cleared it samples the image's other levels and
  slices, [Render encoders](RENDER-ENCODERS.md); a texture view of the levels and slices the function reads, without the
  attached ones, reads them in every pass), one of a texture
  that shares its storage with another attachment (`SharedImage`): two planes of one surface, two
  textures in place over one buffer whose bytes meet (one over other bytes of the buffer than the
  attachments' reads its own, and none of them), two over one heap range, two depth planes of a 3D
  texture, two attachments of one image that overlap, and, without the feedback loop, two
  attachments of one image at different levels or layers read through a view of more than one level
  or slice, and an attachment over a buffer whose bytes meet the texture's but whose rows are not
  the texture's own; after a memory barrier over render targets that follows a draw of the pass
  (`memory_barrier`, `memory_barrier_with_scope` of `RENDER_TARGETS` or
  `memory_barrier_with_resources` of a texture the pass renders), one of a surface plane
  the pass renders in its stand-in (below) and one of a two-plane texture's plane the pass stores as
  it ends; on a device whose format query takes neither
  the feedback usage nor a shadow for the image (its format's image, or in place over a buffer its
  linear image), and for a drawable's texture, any read. A shadow read of a layered attachment
  requires a view of one level and one slice that is no cube, and no shadow holds a 3D texture's
  depth plane. On a device that does not report `supportsNonZeroFirstInstance` (lavapipe and the UHD
  630 among the lab's), a draw at a base instance other than 0 through a state that steps a layout
  per instance at a rate above 1 (`DividedBaseInstance`: Vulkan's divisor takes `firstInstance` 0
  alone there, VUID-vkCmdDraw-pNext-09461); the same draw from base instance 0 runs. An indirect
  draw through such a state, whose base instance the GPU reads, is refused alike. Every attachment
  the replay streams read through a texture is a colour render target of `Private` storage, read
  from the fragment function; and their stepped draws (a WebGL stream's, at rates 2 and 3) are all
  at base instance 0.
- On a device without `wideLines` ([Floor](FLOOR.md), [Chosen by a query](FLOOR.md#chosen-by-a-query); of the devices read, MoltenVK and
  KosmicKrisp on an Apple M3 Max) every line draws 1 pixel wide, whatever width the encoder's
  `set_line_width` was given, where Metal draws it at that width. On a device with it, at one sample
  a pixel, a line's width is a whole number of pixels by Vulkan's rule, at least 1, and at most the
  widest of the device's `lineWidthRange` (8 on RADV and on Intel's Mesa driver, 64 on NVIDIA's),
  where Metal's go from 1/16 to 16 in sixteenths. A width below 1, 0, a negative one and NaN among
  them, draws 1 pixel wide on every device: that is the runtime's choice, the least Vulkan's rule
  draws, and not Metal's answer, which on an Apple M3 Max is a line that narrow, down to 1/16 of a
  pixel (`crates/metal2vulkan-conformance/probes/line_widths.m`). Every draw of lines carries the
  note (`RenderCommandEncoder::LINE_NOTE`; [Accepted differences](../ACCEPTED-DIFFERENCES.md)).
- At more than one sample a pixel, a line covers the samples of the device's own shape, as Vulkan
  has no line mode for Metal's: the samples inside the parallelogram of the line's width along its
  minor axis, between its two ends along its major one. In samples that differ from Metal's, over
  the 17 lines the conformance cases `line-multisample-coverage`, `line-coverage-two-samples` and
  `line-coverage-four-samples` draw: on the RTX 3090 and the Iris Xe, none in a level or an upright
  line, 1 to 8 in a sloped one 1 pixel wide and 7 to 15 in a sloped one 3 pixels wide; on the RX
  7900 XTX, 2 to 11 in a line 1 pixel wide and 6 to 19 in one 3 pixels wide. Bresenham's rule, which
  covers a pixel's samples all or none, differed by 2 to 22 and by 6 to 30. It was nearer in one
  line alone: the steep one 3 pixels wide at two samples, 6 samples to the 9 of the RTX 3090 and the
  Iris Xe. Taking the default rule there too keeps one rule for each sample count.
- In a pass in OpenGL mode (`RenderPassDescriptor::open_gl_mode_enabled`), a draw through a viewport
  whose `2 * znear - zfar` lies outside `[0, 1]`, Metal's default viewport among them, goes as in
  a pass without the mode where its depth shows (the pass has a depth attachment, or the fragment
  function may read `[[position]]`'s z or w): the `Clip` mode clips it at `z = 0`, where Metal
  keeps it to `z = -w` and stores its depth cut to `[0, 1]`, and the `Clamp` mode clamps its depth to
  `znear`, where Metal clamps it to `2 * znear - zfar` cut to `[0, 1]`. Vulkan takes no viewport of
  such a depth without `VK_EXT_depth_range_unrestricted`, which the runtime does not enable. Where a
  vertex function selects its viewport, one such viewport of those set decides for all. No depth
  range OpenGL sets comes to one, `glDepthRange` cutting both its ends to `[0, 1]`. The conformance
  suite's `open-gl-pass-depth-past-unit` holds it.
- Which vertex of a tessellated patch's triangles or lines a flat input is read from under either
  provoking vertex mode is the device's own, which Vulkan leaves to it.
- On a device that reports `triStripVertexOrderIndependentOfProvokingVertex` (none of the devices
  read), `[[barycentric_coord]]` weighs a strip's odd triangles in one order under both provoking
  vertex modes, where Metal's order follows the mode; its flat inputs are Metal's.
- A fetch (`[[color(n)]]`) through the attachment feedback loop, through a copy into the image's
  shadow, or in place through an input attachment on a device where
  `floor::Capabilities::raster_order` does not hold, orders the fragments of earlier draws before
  it, not the fragments of its own draw that cover the same pixel, which Metal orders in primitive
  order: such a fetch may read the texel from before its draw, so overlapping read-modify-writes
  of one draw may leave one application. Exact for a draw whose primitives do not overlap at a
  pixel. In 22 minutes of a macOS 14 desktop, 5 of 59,985 draws that fetch had such an overlap, of
  at most 112 pixels each. A fetch in place through an input attachment where `raster_order` holds ([Attachment
  reads](FLOOR.md#attachment-reads)), and one through a tile image (below), are ordered as Metal's. The note
  (`PrecisionNote::UnorderedFetchWithinDraw`) is static: the translator records it for every
  fetch but a tile image's and one its module requires ordered (a `BGR10_XR` or `BGRA10_XR`
  shader blend without the feedback loop). Since the runtime chooses each draw's form as it records it,
  a state whose reads are ordered carries it too: a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` blend on such a device reads in
  order in a pass of the own inputs form alone, and through a copy in any other.
- A fetch through a tile image ([Render encoders](RENDER-ENCODERS.md), "In place through tile images") is undefined in a
  helper invocation where the device's `shaderTileImageReadFromHelperInvocation` is false, where
  the feedback loop's and the input attachment's reads are defined, so a derivative of a value
  computed from it, or an implicit-level sample at a coordinate computed from it, may differ from
  Metal's at a primitive's edge: every such read of a color input records `undefined-fetch-in-helpers`
  (`PrecisionNote::UndefinedFetchInHelpers`), whatever the device answers; the read of a blend the
  function makes reaches its color output alone, which reaches no framebuffer from a helper, and
  records nothing. And the form runs on no
  device the tests run on: none lists `VK_EXT_shader_tile_image` (the RTX 3090 under NVIDIA's
  620.70.06 driver, the RTX 5080 Laptop under its 615.71.09, the Iris Xe under Mesa 26.2.6,
  lavapipe in the CI image, Mesa 26.2.4, and KosmicKrisp on the M3, Mesa 26.3.1, each by its own
  query), so the device tests' tile-image arm (`tests::fetch`'s `Form::TileImage`) runs nowhere,
  CI included, and the read's lowering is checked by `spirv-val` alone. No kept replay stream
  reaches a fetching draw as translated: each colour input their fragment functions declare is gated
  off by the function constants their pipeline states set. A write the fragment function would
  compute over its own read of the attachment, where no Vulkan blend, write mask or logic operation
  gives Metal's, is built for the blends named above alone: the translator refuses each other such
  state at creation on every device, an `Error::Translation`, with a row in the conformance ledger
  where a case meets it. Each is built on the runtime's own fetch form, the attachment's pushed
  texture (`PushField::FetchedColor`), if a guest meets it:
  - a write of some of the codes one word of an extended-range attachment holds (the `_sRGB`
    twins', the two-plane one's colour word among them, under a mask of some of those codes), refused
    naming `FormatCause::ExtendedRangeMask`, not implemented;
  - on the three RGBX formats alpha to coverage at attachment 0, refused naming
    `FormatCause::XChannelCoverage`; and a logic operation, refused naming
    `PrivateRenderState(LogicOperation)`; none implemented;
  - a word attachment written under a mask of some of its channels, which takes its format's own
    attachment and is refused where the device lacks that format;
  - a logic operation on a device without `logicOp`, refused naming
    `PrivateRenderState(LogicOperation)` and `logicOp`.

  A raster order group on the colour it reads, or on a colour output of an attachment it reads,
  takes the same form on every device, the pixel interlock's included: the interlock cannot order
  the attachment's own write, which happens after the function. A fetch of an attachment the draw
  cannot read through is
  `Gap::Draw` of `FetchedAttachment`: a drawable's texture (its image has no feedback usage and no
  second element; no boot or replay stream fetched one), a texture made with no index, a depth plane
  of a 3D texture on a device with neither the feedback loop nor coherent tile-image reads, a level or first slice past the
  texture's first or a cube's faces where set 1's fetch tail is absent or full, on a device whose
  draws read the attachment through a copy, or of an `RGB10A8_2P_XR10` attachment's alpha, a
  texture whose storage another attachment of the pass shares (two planes of one surface; an
  `RGB10A8_2P_XR10` attachment's own alpha plane is not one, nor is an attachment of another level
  or layer of the same image, without the feedback loop where the texture is of one level and
  slice), an `RGB10A8_2P_XR10` attachment
  whose alpha the function needs where neither the feedback layout nor both inputs are
  available, a swizzled attachment whose feedback-loop or shadow fetch needs an unswizzled tail
  slot that the device does not hold or has exhausted, a surface plane the pass renders in its
  stand-in (below), and every attachment on a device without the attachment reads.
- A pass that mixes a surface plane that renders as a linear colour attachment alone ([Exported
  surfaces](SHARED-WITH-OTHERS.md#exported-surfaces): an opaque handle's plane in place through
  `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV`, every plane format measured on the RTX 3090
  and the RTX 5080 Laptop GPU) with another attachment (a colour attachment that is not such a
  plane, a depth or stencil attachment, or a multisample attachment resolving into the plane)
  renders or resolves the plane into its stand-in, an optimal image of the runtime's of the
  plane's format and size, and makes copies Metal does not make: at the pass's begin, where the
  plane's load action is `Load`, the pass's render area of the plane into the stand-in
  (`Metrics::plane_copies_in`, `plane_copy_in_bytes`), and at its end, where its store action
  stores or the pass resolves into it, the stand-in's render area into the plane
  (`plane_copies_out`, `plane_copy_out_bytes`), both in `bytes_copied` too. Measured on the
  RTX 3090: a guest's screen recording of 1676 frames renders one such pass a frame, a 3648x2038
  `R8Unorm` luma plane beside an ordinary 3648x2038 `RG8Unorm` colour attachment, both loaded and
  stored, and paid 1676 copies in and 1676 out of 7,434,624 bytes each, 12.46 GB each way. The
  stand-ins are memory Metal does not hold: one for each format a plane renders in through such a
  pass, made at the first and freed with the plane (`Gauges::plane_stand_ins`,
  `plane_stand_in_bytes`); that recording's eight rotating surfaces held at most 8 stand-ins,
  59,768,832 bytes. The plane holds what the pass rendered only after its end. So a draw of such a
  pass that reads the plane through a texture reads what it held before the pass, which is all
  Metal orders that read after until a memory barrier over render targets follows a draw; after
  one it is `Gap::Draw`
  of `AttachmentRead` (`StandIn`). A draw whose fragment function fetches the plane
  (`[[color(n)]]`) is `Gap::Draw` of `FetchedAttachment`. A device whose linear tiling offers the plane's format as a colour attachment
  renders it in place in every pass, with no copy and no stand-in.
- An attachment whose image cannot take the feedback usage is read by a draw of its own pass
  through its shadow, the copy a device without the feedback loop takes, which Metal does not make
  (`Metrics::attachment_read_copies` and `attachment_read_copy_bytes`, in `bytes_copied` too). On
  a device with the loop, three kinds of attachment are read so:
  - a surface plane whose texture's usage holds `ShaderRead` and `RenderTarget`, where the handle's
    image format query (`vkGetPhysicalDeviceImageFormatProperties2`: the plane's format, the
    handle's linear tiling, external as the handle, with the feedback usage added) refuses the
    feedback usage, or where the images with it do not hold the export's layout;
  - a Direct3D 11 plane (`Device::import_d3d11_surface`, on Windows) whose texture is a render
    target shaders read, on every device: its image takes the usage its Direct3D 11 texture's bind
    flags give and no other, and that description has no counterpart for the feedback usage
    ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces));
  - a colour render target in place over a buffer ([Memory blocks and buffers](MEMORY.md)), where the linear
    image query for the texture's format and usage, with the sampled and feedback usages added,
    refuses those usages, or where its linear image with them does not lie at the texture's pitch.
- A colour render target, on a device with the feedback loop whose image query
  (`vkGetPhysicalDeviceImageFormatProperties2`: the texture's format, usage, flags and listed
  formats in optimal tiling, with the sampled and feedback usages added) refuses those usages at
  its sample count, is not read through a shadow: only a device without the loop, and a target in
  place over a buffer (above), try the shadow's query. A draw that reads such a target as an
  attachment of its own pass is `Gap::Draw` of `AttachmentRead` (`ImageWithoutReads`). Under
  Linux, the RTX 2080 (NVIDIA 620.85.02), the RX 7900 XTX (RADV, Mesa 26.3.2), the Iris Xe (ANV,
  Mesa 26.2.6) and lavapipe each take the query for a 32 by 32 `RGBA8Unorm` target of `Managed`
  storage and shader-read, shader-write, render-target and pixel-format-view usage, whose image is
  mutable, listing every colour format of 4 bytes a texel (`tests::vertex_attachment_reads`, which
  prints each device's answers).
- A vertex fetch outside its buffer returns what the device gives: the floor enables no buffer
  robustness, so there is no bounds guarantee beyond the device's. A post-tessellation function's
  control points and a kernel's stage-in are fetched in the shader instead, checked as a buffer
  argument's access is (see "Known gaps").
- On the Iris Xe (ANV, Mesa 26.2.6) a viewport whose far edge lies inside a pixel loses that
  pixel's row or column even where its pixel centre is inside the viewport, which Metal draws (the
  conformance case `fractional-viewport-coverage`, recorded on an Apple M3 Max). ANV clamps the
  hardware scissor to the viewport and keeps the far edge as an integer: the last row is
  `MAX2(vp->y, vp->y + vp->height) - 1` and the last column `vp->x + vp->width - 1`, each
  truncated (`update_scissors` in Mesa's `src/intel/vulkan/genX_gfx_state.c`, lines 2164 to 2169),
  though the device reports 13 bits of viewport sub-pixel precision (`viewportSubPixelBits`). So a
  viewport ending at 7.7 draws through row 6, and row 7, whose centre 7.5 is inside it, is not
  drawn: a filled draw through a viewport from y -0.3 to 7.7 left row 7 undrawn on the Iris.
  Vulkan gives no allowance for it: a pixel is covered where its sample point lies inside the
  clipped primitive ("Basic Polygon Rasterization"), and the scissor test holds the application's
  rectangle ("Scissor Test"). No Vulkan control or query reaches that scissor; it is a driver bug,
  and the row stays undrawn on that driver.
- AMD's open Linux driver (AMDVLK 2025.Q2.1) on the RX 7900 XTX and the Radeon 780M differs from
  Metal in the same case as the Iris Xe, with the same count of differing elements (480), the
  same first texel and the same largest difference: where the far pixel's centre lies inside the
  viewport it is not drawn, which Metal draws and the two rules above require (the 780M reports 8
  bits of viewport sub-pixel precision); where the centre lies outside the viewport or on its edge,
  the difference is inside the [accepted difference](../ACCEPTED-DIFFERENCES.md). RADV on the same cards
  draws Metal's pixels. The driver's source was not read; it is a driver bug, and the pixels stay
  undrawn on that driver.
- AMD's open Linux driver (AMDVLK 2025.Q2.1) on the RX 7900 XTX resolves a colour attachment at a
  slice above 0 of a multisample array texture into the right slice of the resolve texture, but from
  the samples of the array's slice 0: in the conformance case `layered-resolve-places`, which
  renders slice 1 and resolves it into slice 1, all 64 texels of that slice read 0 where Metal holds
  the drawn and cleared values (on the RX 7900 XTX), and the resolve texture's other slices keep
  their values. RADV on the same card resolves it exactly. The runtime resolves a 2D view of the
  attachment's slice into a 2D view of the resolve slice, and Vulkan's resolve combines the samples
  of the attachment's own view ("Render Pass Multisample Resolve Operations"); a standalone Vulkan
  program with no runtime code gives the same slice-0 samples under that driver on the RX 7900 XTX
  and exact slices under RADV. No Vulkan query reaches it and the runtime has no other form: it is a
  driver bug, and the slice stays wrong on that driver.
- Visibility results (`set_visibility_result_mode`, Metal's `setVisibilityResultMode:offset:`):
  each `Boolean` or `Counting` mode set counts the samples its later draws pass, up to the next
  mode set or the encoder's end, in occlusion queries, a `Counting` mode's precise
  (`occlusionQueryPrecise`, the floor's) and a `Boolean` mode's not, each begun in the pass's
  rendering before a draw and ended in that rendering, as Vulkan's query must be; a mode with no
  draw counts none. Its first query begins before its first draw. A command that ends the rendering
  while a query counts ends that query first, and
  the mode's next draw begins another in the rendering begun again, counted in
  `Metrics::visibility_queries_split`: a memory barrier after a draw that wrote memory; a draw that
  writes memory behind a memory barrier that followed draws that wrote none; one that writes a
  colour behind a memory barrier that followed a read of it through the loop beyond its fragments'
  own pixels; an execution of an indirect command buffer over a range a buffer holds, whose count
  kernel runs outside the rendering; the cut of a pass at its command buffer's 256th multi-draw
  whose count a buffer holds ([Queues, command buffers and events](QUEUES.md)); a draw that moves an attachment
  to the feedback layout, pays the barrier
  owed before an attachment read, or copies into an attachment's shadow what it reads; and a draw
  that looks at textures over a buffer in images of their own, or reaches a Managed buffer with
  textures over its device copy. A query that counts ends inside the rendering too before a
  by-region barrier there (`memory_barrier`, [Render encoders](RENDER-ENCODERS.md)), the reading draw beginning the next, counted
  in `Metrics::visibility_queries_split`, so no query spans a barrier inside the rendering, on
  every device, at a query, 8 bytes of the ring and a summed result each. Vulkan's query counts
  across such a barrier ("When an occlusion query begins, the count of passing samples always
  starts at zero. For each drawing command, the count is incremented as described in Sample
  Counting.", Occlusion Queries). On the Apple M3 Max under KosmicKrisp (Mesa 26.3.1), whose
  `kk_CmdPipelineBarrier2` (`kk_cmd_buffer.c`, read) ends its Metal render encoder at a barrier
  inside a rendering from attachment writes to texture reads and begins another, a query across
  two such barriers reported 64 samples where Metal writes 192, the last of three draws' alone
  (the Metal conformance suite's `visibility-across-fetches`). The split exists for that alone; it
  is deleted, not switched, once the KosmicKrisp the tests run counts across such a barrier. The
  mode's count is the sum of its queries' counts, as Metal's one count is. After the rendering ends, the pass copies the count of each mode of one query in
  a `Reset` pass, 64 bits, into the visibility result buffer (`visibility_result_buffer`, Metal's
  `visibilityResultBuffer`) at its offset, one `vkCmdCopyQueryPoolResults` for each run of
  offsets 8 bytes apart whose queries lie in one pool of 256. Where two copies' results meet in one
  line of 256 bytes and one of the two takes several, a barrier stands between them, on every
  device, counted in `Metrics::other_barriers`: Vulkan asks none for bytes apart, but on an Iris Xe
  (Mesa 26.2.6) the second copy's word was lost where the first, made by a shader, had written its
  line. 256 is the most Vulkan lets `nonCoherentAtomSize` be; a pass of one copy, or of copies of
  one result each, has no such barrier. Every other mode, one of several queries and each mode of a pass whose
  `visibility_result_type` is `Accumulate`, is summed: its queries' counts are copied into pages
  of the parameter ring (64 KiB each, taken as the queries are, each counted in `ring_writes`),
  and the runtime's own kernel (`OwnKernel::VisibilityResults`), one dispatch a page, adds them
  and puts the sum into the mode's word, each mode counted in
  `Metrics::visibility_results_summed`. In a `Reset` pass the sum takes the word's place; in an
  `Accumulate` pass a `Counting` sum is added into the word's low 32 bits, wrapping there, its
  high 32 bits kept, and a `Boolean` one is ORed into the word, as Metal on an Apple M3 Max
  (macOS 27.0.1) does, where Metal on a Radeon Pro 5300M and a UHD Graphics 630 writes each count
  in place of its word, as a `Reset` pass does ([Accepted differences](../ACCEPTED-DIFFERENCES.md)). The copies
  and the dispatches come before the pass's second barrier, which orders them before every later
  command; the host sees the words once the command buffer completes, as a blit's write. Every
  other byte of the buffer keeps its value, as Metal's pass keeps it; a pass whose encoder
  enables no mode leaves the buffer as it was under either `visibility_result_type` (an Apple M3
  Max, macOS 27.0.1; the conformance cases `visibility-disabled-reset` and
  `visibility-disabled-accumulate`). `Disabled` takes any offset, with or without a buffer, and
  writes no word: the word at that offset keeps its value, whatever the pass did before. Metal keeps
  it too, observed on one GPU and one macOS version (an Apple M3 Max, macOS 27.0.1), in an
  `Accumulate` pass, where the pass itself counted into that word, where the `Disabled` stands ahead
  of the pass's mode, and in a pass that sets `Disabled` alone. It writes 0 there where a `Reset`
  pass sets a mode and then, as its last, `Disabled` at a word the pass did not count: an older
  pass's count is lost, and so is what the program wrote (the conformance case
  `visibility-counts-beside-disabled`, whose 27 rows of that shape are [accepted differences](../ACCEPTED-DIFFERENCES.md)). In other passes of that shape, drawn by lot, Metal kept the word, in all but one of
  them behind a memory barrier right ahead of that `Disabled`, with a draw behind it, so no program
  can rely on either answer; that the driver and no rule of Metal's decides it is our inference. A
  `Boolean` mode writes a nonzero word of the device's choice where a sample passed, else 0 (Metal
  documents a nonzero word; an Apple M3 Max writes 1). Which samples a device counts is its own
  (`RenderCommandEncoder::VISIBILITY_NOTE`, `PrecisionNote::DeviceOcclusionCount`). Metal's own
  refusals, each where the mode is set, the encoder's mode unchanged: a mode with no visibility
  result buffer (`Refusal::NoVisibilityResultBuffer`), at an offset that is not a multiple of 8
  or whose 8 bytes run past the buffer (`Refusal::VisibilityResultOffset`), and at an offset a
  mode of the encoder took before (`Refusal::VisibilityResultOffsetTaken`: Apple documents each
  offset as set once per pass). A command buffer takes its queries from pools of its own, 256
  queries each, which the device lends it and takes back as it retires, each query reset on the
  host (`hostQueryReset`); the device keeps at most 16 free and destroys the rest.
  `Gauges::occlusion_pools` counts the pools alive, the free ones and those command buffers hold,
  and reads 0 once the device drops. A command buffer gives its pools back before its
  `wait_until_completed` returns, so passes that set a mode, each waited for before the next,
  hold one pool between them however many run.
- `use_resource` is `useResource:usage:stages:`, its plural and their deprecated forms without
  stages: the command buffer keeps the buffer or the texture until it retires, and nothing is
  recorded. The stages are not read: every resource is resident to every function, and the pass's
  barriers order its draws after every earlier command and before every later one. Every later
  draw of the encoder reaches a declared resource with its declared access, as it reaches a bound
  one: a declared texture over a buffer in an image of its own takes its copies at the draw, and
  a declared write of a Shared buffer, or of a texture over one, reaches the host once the command
  buffer completes. A declared write of a texture with no storage element refuses the encoder's
  later draws that may reach one beyond their slots (the known gaps of textures).
  `useHeap:stages:` is `use_heap`, in the compute encoder's form: the command buffer keeps the
  block, declares no access, and moves each texture of the heap not yet moved from undefined.
- Not built, and so not methods: the store action options setters and tile functions.
- A draw at a stride its bind set for a layout of `MTLBufferLayoutStrideDynamic` that Vulkan's
  vertex input does not fetch at, through a state whose vertex function the consumer compiled, is
  refused, `Gap::Draw` of `DrawKind::VertexStride`, where Metal draws it: nothing lowers that
  function again to fetch in the shader ([Render pipeline states](RENDER-PIPELINES.md)).
- Refused by `Gap::RenderPass`, naming its `RenderPassKind`: a depth and a stencil attachment
  that are not one texture's same level and slice (`DepthStencilViews`: Vulkan's rendering takes
  one view for both; which GPUs Apple lists for it is said of `DepthStencilFormats`, [Known gaps of
  render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)), a `Clear` load of a depth attachment whose clear depth is outside `[0, 1]`
  or NaN (`ClearDepth`: Vulkan clears no such depth without `VK_EXT_depth_range_unrestricted`,
  `VUID-VkClearDepthStencilValue-depth-00022`, which the floor does not require), attachments of
  two sample counts (`SampleCounts`: Vulkan renders one count into every attachment of a pass,
  `VUID-VkRenderingInfo-multisampledRenderToSingleSampled-06857`), a resolve the runtime does not
  build (`Resolve`: into a resolve texture of another pixel format, of more than one sample, or
  whose level is not the attachment level's size; out of an attachment of one sample; of an
  bfloat or YCbCr format, whose image Vulkan's average would read in its own encoding; or of a
  `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` one where set 1 has no free element of its fetch tail), a resolve into a texture made
  without `RenderTarget` usage whose image has no attachment usage (`ResolveUsage`: Metal
  resolves into a texture of any usage; Vulkan only into a view with the attachment usage,
  `VUID-VkRenderingInfo-colorAttachmentCount-09476`, which a one-sample colour texture of an
  optimal image takes where its format renders, and a texture's linear image in place over a
  buffer of the runtime's own memory where the device's linear tiling renders its format (where
  it does not, or where its backing reaches past its own rows or its buffer, the pass resolves
  into the texture's resolve image and copies it into the buffer, [Render encoders](RENDER-ENCODERS.md)), and a texture in place
  over a dma-buf's import does not, nor a view whose format cannot render into the resolve image; a
  depth or stencil texture has its resolve images and their copies, [Render encoders](RENDER-ENCODERS.md)). The usage grows a 1920 x 1080 `RGBA8Unorm`
  optimal image of one level 1.0056 times on the Radeon 780M and changes no linear image's layout,
  `RenderPassKind::ResolveUsage` has the measures; on an RX 7900 XTX a recorded workload whose
  textures took it for resolves alone, and made none, ran in the same GPU time without it, 0.2%
  apart where its plays spread by 0.3%),
  a depth or stencil resolve the device's resolve modes do not offer (`ResolveFilter`: `Min` or
  `Max` where `supportedDepthResolveModes` lacks it, and two aspects paired where
  `independentResolve` or `independentResolveNone` does not allow it, which without the attachment feedback loop refuses
  one aspect alone of a texture of both as well), the stencil filter `DepthResolvedSample` beside a
  depth that resolves by `Min` or `Max` (`DepthResolvedSample`: no Vulkan resolve mode is it and no
  query says which sample the depth kept; a report that names a program that resolves so opens it),
  a store action an encoder sets that does not
  resolve an attachment whose pass left it `Unknown` with a resolve texture (`LateStore`: the
  rendering began resolving, as Vulkan fixes the resolve as it begins), a 1D texture's
  attachment, a 3D texture's depth or stencil attachment (`TextureType`), the
  `CustomSampleDepthStore` store action (it keeps the depth for a pass at other sample positions, and
  Vulkan leaves a depth attachment read at other positions than it was written at undefined), a pass
  in OpenGL mode on a device without
  `VK_EXT_depth_clip_control` or its feature (`OpenGlMode`; none of the devices read), a clear of a format only a shader clears (extended
  range but `BGR10_XR`, `BGRA10_XR`, their `_sRGB` twins and `RGB10A8_2P_XR10`, bfloat, YCbCr), a
  `renderTargetArrayLength` past the device's `maxFramebufferLayers`
  (`ArrayLength`: Vulkan renders at most that many layers,
  `VUID-VkRenderingInfo-layerCount-07817`, and requires 256 of it, where Metal's arrays hold 2048
  slices), and a pass with no attachment past the device's `maxFramebufferWidth` or
  `maxFramebufferHeight` (`NoAttachment`). The descriptor has no field for a
  rasterization rate map, tile sizes, imageblock and threadgroup memory, sample buffer
  attachments or store action options (`MTLStoreActionOptionCustomSamplePositions`, deprecated,
  changes nothing of a colour attachment, whose samples resolve to their average wherever they lie,
  so the program that uses the runtime leaves it out there). The replay
  streams' passes render into one or two color attachments and a stencil attachment or a
  `Depth32Float` depth attachment, each a level of a 2D texture of one sample, with `Load`,
  `Clear` and `DontCare` loads and `Store`, `DontCare` and `Unknown` stores.
- Programmable sample positions (`RenderPassDescriptor::sample_positions`) are built through
  `VK_EXT_sample_locations`, on a device whose properties hold Metal's grid at every sample count
  it renders and that has unified image layouts (`Device::programmable_sample_positions_supported`).
  A device without the extension or those layouts,
  or whose properties fall short of that (a sample count it renders missing from
  `sampleLocationSampleCounts`, a coordinate range short of 15/16, fewer than 4 sub-pixel bits,
  or no `variableSampleLocations`), answers no; a pass there that sets positions other than the
  defaults is refused (`Refusal::SamplePositions` of `Unsupported`), as Metal refuses positions on
  a device that does not support them, and a set that comes to the defaults rasterizes as none.
  A fragment function's `get_sample_position()` answers the pass's positions, or the default ones,
  on every device: Vulkan has no instruction that reads them, so a draw through a state whose
  fragment function calls it pushes them, 16 bytes; no other draw does. An index past the pass's
  samples, undefined in Metal, answers another sample's position or the pixel's corner.
  Such a pass renders a depth attachment too: a device that answers yes makes every multisample
  depth render target sample-locations-compatible, as
  Vulkan asks of the pass's: a move of such an image to another layout leaves its depth undefined
  unless it names the locations the depth was last rendered at, and under unified image layouts its
  image never moves.
  A device without them (the Iris Xe, the RX 550, and with Mesa 26.3.2 every Radeon before GFX11)
  answers no whatever its extension offers: there a blit's copy
  of the depth moves the image to a transfer layout and back, both moves would have to name the
  positions the depth was last drawn at, and a blit encoder is told none. What is lost there is the
  pass with no depth attachment, which Vulkan would run at its positions and which is refused with
  the rest. No program is known to ask for it; a report that names one opens it.
  Two shapes are not built. A pass that resolves its depth is `Gap::RenderPass` of
  `SamplePositions`: no command of a dynamic rendering names the locations a resolve
  reads the depth at. The other is a draw in such a pass whose fragment function interpolates at a
  sample (`interpolate_at_sample`, or a sample-qualified input read per covered sample) and which
  the runtime does not lower again: a mesh pipeline state's, one the consumer compiled, or a state a
  command of an indirect command buffer sets. It is `Gap::Draw` of `SamplePositions`, as Vulkan
  forbids `InterpolateAtSample` in a pipeline drawn at custom sample locations. Every other state's
  function is lowered once more for such passes, at the first `set_render_pipeline_state` there, and
  reads at the position the pass gives the sample (`LoweringInputs::placed_samples`): a content and
  a `VkPipeline` of its own beside the state's. A pass that sets none rasterizes at Vulkan's
  standard sample locations (`standardSampleLocations`, [Floor](FLOOR.md)), which are Metal's defaults at
  1, 2, 4 and 8 samples and what `Device::default_sample_positions` answers.
- Layered rendering refuses: in a pass of `renderTargetArrayLength` 2 or more, an attachment or a
  resolve texture with fewer slices from its own `slice` than the pass's length, or a 3D
  texture's colour attachment or resolve texture with fewer planes from its own depth plane
  (`Refusal::AttachmentPlace`, naming the last slice or plane the pass would render; Metal's
  validation layer stops the second, and plain Metal renders the planes in range and drops the
  layers past the depth), and a draw that needs a shadow read of a layered colour attachment
  through a cube or a view of more than one level or slice (`Gap::Draw`,
  `AttachmentRead` of `LayeredShadow`). A shadow cannot copy a 3D texture's depth plane even
  in a pass of one layer (`DepthPlaneShadow`). A vertex function's
  `[[render_target_array_index]]` and `[[viewport_array_index]]` are stored as the function writes
  them ([Accepted differences](../ACCEPTED-DIFFERENCES.md)). An index the function declares and never writes,
  which Metal gives no value, is stored as 0, the same at every vertex.
- A `Clear` pass of one layer that encodes no draw clears Metal's render area rounded up to 32
  pixels a side, where a Mac clears the whole level and slice of a texture it keeps losslessly
  compressed, which no Vulkan query tells. A pass whose attachments differ in size reaches the
  smallest attachment's level alone. A resolving pass resolves that band too, as a Mac's does:
  on an M3 Max, a `Load` pass of a 300 by 300 render area that encodes no draw, over a 600 by 600
  4-sample attachment, resolved its area and the band to 320 texels a side into the resolve
  texture and left every texel past them as it was (the conformance probe
  `resolve_band_past_render_area`), so after a `Load` pass the band of the resolve texture takes the
  resolve of the samples the attachment held there. The same pass under `Clear` resolved the clear
  value into the whole 600 by 600 resolve texture, where here it reaches the band alone, as with the
  whole-level clear above.
- A `Clear` load of an attachment that holds anything but 32-bit floats or integers stores the
  device's conversion of the clear value's `float`. Of a unorm or snorm colour, and a `Depth16Unorm`
  or `Depth24Unorm_Stencil8` depth, Vulkan lets it store either code nearest the value: KosmicKrisp
  (Mesa 26.3.1, on an Apple M3 Max) clears a `Depth16Unorm` texture to 0.25 as code 16383, where
  rounding to nearest gives 16384. An sRGB channel is encoded by the device's own transfer; and a
  half-float or small-float channel is narrowed by the device's own rounding. Metal stores its own
  clear's code at a tie between two codes, by the format and by whether a draw shaded the texel's
  tile, and through its twelve-bit sRGB table ([Precision notes](../PRECISION-NOTES.md);
  `PrecisionNote::DeviceColorConversion`, which `RenderPassDescriptor::precision_notes` announces
  for such a pass, decided by its descriptor).
- Outside the depth and stencil exception ([Render encoders](RENDER-ENCODERS.md)), a `DontCare` store action
  stores (`VK_ATTACHMENT_STORE_OP_STORE`), as `Store` does. An `Unknown` one always stores.
  Vulkan fixes a rendering's store operation as the rendering begins, and
  a pass may become several renderings: it ends its rendering before the encoder ends and begins
  it again, loading what it stored, for commands the encoder meets after the pass begins (a
  memory barrier with a draw that wrote memory before it, or one that writes memory behind it and
  draws before it, or a copy a draw needs first). So on a
  tile-based GPU the runtime writes back attachments Metal lets a program discard. We have not
  measured what that costs on a tile-based phone GPU; no such device is in the lab. Two replay
  streams of guest programs begin 5.74 and 4.72 passes a frame with a `DontCare` store (6,401 of
  80,906 passes over 1,115 frames, 7.9%, and 4,886 of 73,212 over 1,036 frames, 6.7%); each of
  those passes stores one colour attachment and does not care about a second one or its stencil
  attachment. The secondary command buffer ([Render encoders](RENDER-ENCODERS.md)) is confined to transient colour
  resolves, with or without transient depth and stencil. Its contributor measured it on an Adreno
  840; those figures are theirs, and we have not repeated them. A pass that resolves one
  `Memoryless` 4-sample `BGRA8Unorm_sRGB` colour of 1170 x 2532, with no depth or stencil,
  took 1.687 ms of GPU time against 2.986 ms with the samples stored for one draw, and 1.838
  ms against 3.127 ms for 100. At 128 x 192 one draw took 0.299 ms against 0.317 ms, and its
  encoding 47.2 us against 41.6 us. Resolved over a Private buffer through the resolve image and its
  copy, the 1170 x 2532 pass took 3.405 ms against 4.772 ms for one draw and 3.459 ms against 4.842
  ms for 100, its encoding 14 us and 45 us longer; at 127 x 192 the two forms took the same time
  within their runs' spread. With a `Memoryless` `Depth32Float` beside the colour, discarded too,
  the 1170 x 2532 pass took 2.454 ms against 5.035 ms for one draw and 2.250 ms against 4.821 ms
  for 100, and its encoding 161 us against 102 us and 450 us against 372 us. They measured no guest
  program, and none of those mixed passes takes the secondary. No driver in the lab takes this path by its own queries: each has the
  feedback loop or lists no lazily allocated memory type, so there the device tests reach it by a
  test option, with other device memory in the transient memory's place. Through a resolve image it
  ran so on lavapipe, the RX 550, the RX 7900 XTX, the Iris Xe and the RTX 2080, and through a
  plane's stand-in, which only NVIDIA's driver makes a pass take, on the RTX 2080. A late change of
  whether to resolve still gets `RenderPassKind::LateStore`.
- On Qualcomm's proprietary driver from `0x8034a003`
  (`floor::DriverBug::DrawlessResolve`), a pass that loads every attachment, draws nothing
  and resolves its colour can leave the resolve texture unchanged. On an Adreno 840 at that
  version both dynamic rendering and a render pass object dropped the resolve. Earlier
  versions are unmeasured. The encoder uses `vkCmdResolveImage` over the pass's Vulkan render
  area, levels and layers when the rendering has yet to begin and only colour resolves are
  owed. Its usual barriers take the images to transfer layouts and back, keeping the general
  layout where it is already in use. A resolve image's copy into the buffer follows as usual.
  An open visibility query, stand-in, second plane or converted attachment keeps the resolve
  in the rendering. So does a linked heap placement, an earlier move to a different rendering
  layout or a missing transfer usage. An image resolve uses the underlying format, so both
  images must have the format of their views. Outside these conditions the driver can still
  drop the resolve.
- On a device without unified image layouts (`unifiedImageLayouts`, `VK_KHR_unified_image_layouts`;
  Floor: [Image layouts](FLOOR.md#image-layouts)), an attachment whose home layout is read-only (a texture of
  shader-read and render-target usage) is moved to the attachment layout and back by every pass that
  renders into it, once for a level of a 3D texture whichever number of its depth planes the pass
  renders, and a blit, a copy or a staging write moves each image it reads or writes to a
  transfer layout and home (`Metrics::home_moves` counts those moves). Of the lab's drivers, RADV on
  the RX 550 (a GFX8 card; RADV lists the extension from GFX11) and AMD's open Linux driver (AMDVLK
  2025.Q2.1) list no such extension, and neither does ANV; those devices take that form, and the
  device tests run it on the RX 550. NVIDIA's drivers, RADV on the RX 7900 XTX and the Radeon 780M,
  and KosmicKrisp on an Apple M3 Max list it and take the general layout. Replaying recorded streams
  of guest programs on those cards (NVIDIA 620.85.02, Mesa 26.3.2; two streams on the RTX 2080, the
  RX 7900 XTX and the Radeon 780M, one on the RTX 3090), the moving form against the general layout,
  their runs alternated in one job, the general layout recorded fewer barriers a frame and fewer CPU
  instructions an encoder, drew the same pictures, and took less GPU time a frame on every card and
  stream, on one stream of the RX 7900 XTX by less than the runs' spread. On the devices that take
  the moving form the moves stay, and their cost there is not measured: those devices have no
  general form to replay against. Not run: no tile-based GPU is in the lab, and Turnip's source was
  not read, so whether it lists the extension, and how it renders an attachment at home in the
  general layout, are unknown. On every device, a pass that reads it through a texture moves the
  whole image to the feedback layout at its first reading draw, where no earlier pass left it there.
  A pass that loads it, draws into it and reads none of it draws in that layout once, without the
  image's compression on RADV, before it goes home: orders of passes made for it, each drawing over
  the whole target, took up to 17 % more GPU time at one sample and 51 % at four on an RX 7900 XTX,
  and 1 % on an RTX 2080, than with the image moved home at each pass's end. The moves' cost,
  measured in the harness (release; Mesa 26.2.6, NVIDIA 620.70.06): a pass that clears a
  `BGRA8Unorm` target of shader-read and render-target usage and draws over it once, the fragment
  function reading its own pixel of the target, against the same pass reading another texture of the
  same size; GPU time a pass, the median over four rounds of each round's median.
  The moves are timed alone by timestamps around their barriers: the move in, and how much more
  the pass's last barrier takes moving the image home from the feedback layout than from the
  attachment layout.

  | Device | 3648 × 2038: reading the target / another texture | 1920 × 1080: the same | The move in, 3648 × 2038 / 1920 × 1080 | The move home |
  |---|---|---|---|---|
  | RX 7900 XTX (RADV) | 54.3 / 20.3 µs (+34.0) | 20.4 / 13.9 µs (+6.5) | 19.6 / 8.0 µs | nothing more |
  | RTX 3090 | 66.6 / 59.4 µs (+7.2) | 37.9 / 30.9 µs (+7.0) | 7.3 / 7.3 µs | nothing more |
  | RX 550 (RADV) | 1,122.9 / 516.5 µs (+606.4) | 320.2 / 150.2 µs (+170.1) | 370.6 / 106.4 µs | nothing more |
  | Iris Xe (ANV) | 449.1 / 561.7 µs (−112.7) | 143.1 / 133.5 µs (+9.6) | 2.1 / 2.0 µs | 7.0 / 7.1 µs more |

  On RADV the cost is the move in; the rest of the difference, about 14 µs on the XTX and
  236 µs on the RX 550 at 3648 × 2038, is the draw's own, slower in the feedback layout. On the
  Iris Xe at 3648 × 2038 the pass reading another texture is the slower one, so that difference
  is not the moves'; their timed cost there is about 9 µs. On RADV the move in costs more the
  more the image's last rendering left compressed: at 3648 × 2038 it takes 203.3 µs on the
  RX 550 and 5.2 µs on the XTX in a pass that loads an image the last pass moved home from the
  feedback layout with no draw between, 370.6 and 19.6 µs after the pass's clear (the table's),
  and 477.3 and 22.7 µs after a draw over the image in the pass.
- Where the device has the feedback loop, a colour render target's image takes the feedback usage
  whether or not a draw reads it. Under AMD's open Linux driver (AMDVLK 2025.Q2.1) on the Radeon
  780M that usage costs draws that read no attachment GPU time: 64 draws over a 512 × 512
  `RGBA16Float` target of shader-read and shader-write usage (the harness's `draw_full`) take
  413.8 µs against 404.7 µs on an image without it (2.2%), and the same draws into a target of
  render-target usage alone take the same time either way.
- On a device that does not report `attachmentFeedbackLoopLayout`,
  `attachmentFeedbackLoopDynamicState` and `dynamicRenderingLocalRead`, all three (the UHD 630
  under Intel's Windows driver 101.2145), a draw reads an attachment it can neither read in place
  nor leave out of a sample of its image's other levels and layers ([Render encoders](RENDER-ENCODERS.md)) through a copy
  into the image's shadow, which Metal does not make: at
  the pass's first draw that reads the image, at the first after a memory barrier after draws, of
  what it reads of what those draws rendered (of all it reads where one may have written the
  image other than as its attachment), and where a draw reads what the shadow does not hold, the
  rendering ended and begun again
  around the copies and their two barriers; where the draw is the pass's first and reads only
  what its pass cleared, a clear of the shadow takes the copies' place, except through a view of
  another format than its texture's, whose shadow keeps the texture's format. Its cost, measured on the
  UHD 630 in the harness (release; GPU time a pass, the median over four rounds of each round's
  median) by a pass that loads its `BGRA8Unorm` target, ends for a copy of all of it and begins
  again, against the same pass without the copy: 39.0 µs a MiB at 1920 × 1080 and 53.5 µs a MiB
  at 3648 × 2038, and about 3 to 8 µs a copy beyond its bytes. A pass that clears its target and
  reads it at its first draw, through the shadow's clear, takes 1,095.3 µs at 1920 × 1080
  and 4,200.8 µs at 3648 × 2038, against 644.2 µs and 2,341.2 µs for the same pass reading
  another texture. At 3648 × 2038 a pass that reads its target after a barrier takes 4,836.4 µs,
  and one that loads its target and reads it at its first draw 3,849.6 µs.
- On a multisampled target whose blend the fragment function computes ([Render encoders](RENDER-ENCODERS.md)), the
  function runs per sample. One that writes device memory or uses atomics repeats those writes as
  often as it runs, which `PrecisionNote::DeviceFragmentRuns` states for every such pipeline of
  more than one sample, however it blends ([Precision notes](../PRECISION-NOTES.md)).
- The shader's blend into a 32-bit float target rounds each product and the sum to `float`, where
  Metal's blend fuses the destination's product into the sum. Computed for a `half` output against
  the words Metal recorded on the M3 Max (`half-output-blends-r32f`, `-rg32f` and `-rgba32f`,
  seventeen blends), the two part by at most two units in the last place of a `float` at the
  largest operand's magnitude. No device has run the shader's form of those cases.
