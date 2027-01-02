# Render pipeline states

- `Device::new_render_pipeline_state(&RenderPipelineDescriptor, sampler_ids)` is
  `newRenderPipelineStateWithDescriptor:error:` without reflection. The translator lowers the
  vertex and fragment functions on the calling thread, which waits for them, within its 20-second
  budget per lowering, for what device creation enabled and under its identity domains, as for a
  compute state. A refusal of the translator is `Error::Translation`, whose `functions` names the
  vertex function and then the fragment function, as for a compute state.
- The creation answers no reflection and takes no `MTLPipelineOption`, as for a compute state: the
  descriptor's `reflection` answers what `MTLRenderPipelineReflection` does.
- `RenderPipelineState::texture_accesses(stage)` answers each texture slot the vertex
  (`Stage::Vertex`) or fragment (`Stage::Fragment`) function uses, by index, with the access a
  draw of the state marks in its hazards for the texture bound there, as a compute state's
  `texture_accesses` answers a kernel's, and a mesh state's object (`Stage::Object`) and mesh
  (`Stage::Mesh`) functions'; nothing for another stage.
- `RenderPipelineState::buffer_accesses(stage)` answers each buffer slot the stage's function uses
  the same way, as a compute state's `buffer_accesses` answers a kernel's. The vertex function's
  hold the buffers its vertex descriptor's layouts fetch from, a patch's control points and
  inputs among them: `ReadOnly`, or `ReadWrite` where the function writes the buffer through an
  argument too. The draw's own buffers (indices, indirect arguments, tessellation factors) are in
  no slot. Metal's reflection answers the declared access of each stage's bindings.
- `RenderPipelineState::writes_unbound` answers whether a function of the state, of any stage, may
  write memory through something other than its bound slots, as a compute state's
  `writes_unbound` answers of its kernel. An attachment's write is its pass's, not the function's.
  These answers hold for every draw, whichever content of the state it takes.
- `RenderPipelineState::used_buffer_masks` and `writable_buffer_masks` answer two masks of slots:
  those of the functions that run before the fragments, and the fragment function's. A mesh state's
  first mask holds its object and mesh functions' slots together: a set bit says that one of the
  two uses its own slot of that index, and `buffer_accesses(stage)` says which.
- `RenderPipelineState::kept_addresses(stage)` answers the buffer slots whose address the stage's
  function may keep past a draw, as a compute state's `kept_addresses` answers a kernel's, each
  stage analyzed at its first call. A buffer only the vertex descriptor's layouts fetch from is
  clear, as no function sees its address. A mesh state keeps none of its functions and answers
  every slot for every stage.
- `RenderPipelineState::imageblock_sample_length` answers Metal's `imageblockSampleLength`: the
  color attachments' texels as Metal packs them, each set format's in index order at its
  component's alignment, depth and stencil excluded (measured on an M3 Max and an M4:
  `[R8Unorm, R32Float]` is 8). No explicit imageblock adds to it, as a state whose fragment
  function reaches one is not made. `imageblock_memory_length_for_dimensions` answers
  `imageblockMemoryLengthForDimensions:`: that length times the width, the height and the raster
  sample count, none rounded, the depth ignored. A color format with no measured place in Metal's
  record is `Gap::ImageblockLength`. The M3 measurement the rule rests on is the conformance
  suite's recordings `pipeline-facts-render-plain`, `pipeline-facts-render-two-attachments`,
  `pipeline-facts-render-multisampled`, `pipeline-facts-render-multisampled-direct`,
  `pipeline-facts-render-narrow-attachments` and `pipeline-facts-render-depth-stencil` (an Apple
  M3 Max, macOS 27.0.1 build 26A434, three runs each): `RGBA8Unorm` answers 4 and 128 at
  `[8, 4, 3]`; `RGBA8Unorm` then `RGBA16Float` 12 and 384; the same at four samples 12 and 1536,
  with indirect-command support or without; `R8Unorm` then `RG16Float` 6 and 192 (`RG16Float`
  at byte 2, its component's alignment, where packing tight would answer 5 and aligning to 4
  would answer 8); `RGBA8Unorm` then `RGBA16Float` with a `Depth32Float_Stencil8` depth and
  stencil attachment 12 and 384, as without it. `support_indirect_command_buffers` is the
  descriptor's: a state made with it pulls every vertex attribute its vertex function reads, and
  its commands run in an execution of an indirect command buffer ([Indirect command buffers](INDIRECT-COMMAND-BUFFERS.md)). The runtime makes no tile render state, so it has no tile getters
  (`maxTotalThreadsPerThreadgroup`, a tile threadgroup's, `threadgroupSizeMatchesTileSize`,
  `requiredThreadsPerTileThreadgroup`).
- A state numbers its functions' samplers as a compute state numbers its kernel's:
  `sampler_ids` takes the vertex function's, then the fragment function's, each in Metal's order,
  and answers the index the consumer gives each. Each constexpr sampler a function samples
  through takes its device samplers at its index before the call returns, and each draw pushes
  the index.
- What a state compiles is its content, never the state: its descriptor, with its functions'
  constant values and linked functions, and every field (the translator's
  `Device::queried_render_descriptor_key`). Every state of one content shares one compiled content: its
  translation, its shader modules and their `VkPipeline`s, and its precision notes. Render
  contents and compute kernels share the device's one map of the last 2,048 contents used, so a
  state of a content it holds costs the key, which reads no function, and a lookup.
  `Gauges::render_contents` counts the compiled render contents alive, and
  `Gauges::kernel_entries` the map's entries, compute and render together. Two descriptors that
  differ only in a field their compile does not read are two contents, each compiled.
- A render pipeline's two functions push their values (each buffer's address, each constexpr
  sampler's index) in one range of the device's push window (`W` bytes, 256 or 128, as for a
  kernel above), dense by link: the vertex function's
  from 0 (from 24 for a post-tessellation function, whose control stage pushes the factors'
  address at 0), ending by `W - 8` (248 or 120), the fragment function's from the vertex function's end, each value at
  the next offset aligned to it (a framebuffer fetch's element index, four bytes, before the
  eight-byte values, where the four bytes below one are free), so only the values the pair uses
  take space. Compute and render pipelines share the device's one pipeline layout and its one
  push range. A function whose values do not fit its share pushes the address of a parameter
  block first and reads the rest from the block, as a kernel does: a draw writes each such block
  into the parameter ring where it fills its pushed values anew (the state, a binding or a pushed
  value changed since the encoder's last draw), and `ring_writes` counts it. The values only a
  checked access reads (a checked slot's bounds and the zero range's address) come last, so they
  are the first to move to the block.
- A `VkPipeline` bakes what Vulkan 1.3 cannot leave dynamic: the content, the topology class
  (point, line or triangle) of the draws it serves, the depth clip and triangle fill modes, and,
  where its fragment function can show it, the provoking vertex mode. It
  takes as dynamic state the viewports and scissors with their count, cull mode, front face, primitive topology within its class, primitive restart, depth test, write and
  compare, stencil test, operations, masks and reference, depth bias and blend constants, and a
  state without rasterization its discard, which keeps its attachment formats and that state in
  the pipeline. Vertex buffer strides are the descriptor's, so the content's, and baked, but where
  a layout's stride is set per bind: such a content's pipelines take every binding's stride as
  dynamic state too (`VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`, Vulkan 1.3). It
  renders dynamically into its attachments' formats, with no render pass.
- A state made with `supportIndirectCommandBuffers` fetches every `[[stage_in]]` attribute in
  the shader ([Indirect command buffers](INDIRECT-COMMAND-BUFFERS.md)). A direct draw normally uses fixed-function
  vertex input, with the vertex descriptor's formats, offsets, strides and steps in the
  `VkPipeline`'s vertex input state. The shader fetches an attribute that needs a different
  layout from the buffer's device address, and on a device without unified memory
  (`Device::has_unified_memory`, by Vulkan's device type alone) it fetches every attribute so
  (`DeviceDescription::vertex_buffers_across_bus`): a Shared or imported vertex buffer is the
  host's memory there, which fixed-function vertex input may read across the bus far slower than
  the shader's loads do. On an RTX 4060 Laptop GPU (driver 581.57), vertices of two `float4`, GPU
  time by vertex input and in the shader (`tests::vertex_fetch_time`): each of 10,000 draws of one
  mesh of 138 vertices takes 1.7 to 2.0 µs and 0.013 µs from imported memory, and 0.012 µs either
  way from a Shared block of the runtime's own; each of 10,000 such meshes takes 0.47 and 0.37 µs
  from either, and one draw of 2,000,000 vertices 7.2 and 5.6 ms, and 6.8 and 5.3 ms. From Private
  memory the two take as long. What the form costs there: a draw behind a state whose functions read
  other buffers than the last one's takes 400 ns to encode, not 327, and up to 1.13 times the GPU's
  time (1.04 in the median of six processes) where its vertices are not imported. A fetch in the
  shader is checked against its buffer: from one that is not bound, or past a buffer's end, it reads
  zero, and no draw is refused for it. Of Metal's vertex descriptor:
  - layouts: Metal looks at them where some attribute is set, and so does the runtime: a
    descriptor that sets none is as no descriptor, whatever buffers it lays out and at whatever
    stride and step (a kernel's stage input descriptor alike), binds nothing and makes the same
    pipeline;
  - formats: each maps to the Vulkan format of its layout and conversion, taken where the
    device's format query reports `VERTEX_BUFFER` for it: an 8- or 16-bit integer format read
    into a `float` attribute in its `USCALED` or `SSCALED` form, an unnormalized signed-integer
    format into an attribute declared `int`, `UChar4Normalized_BGRA` as `B8G8R8A8_UNORM`, the
    10:10:10:2 formats as `A2B10G10R10`, `FloatRG11B10` as `B10G11R11_UFLOAT_PACK32`. The
    validation crate's device profiles of RADV, ANV, NVIDIA and lavapipe report the bit for
    every one of them but `FloatRGB9E5`, which only lavapipe's reports;
  - steps: per vertex, and per instance at rate 1, map to the vertex and instance input rates,
    and per instance at a rate above 1 to the instance input rate with the rate as its divisor
    where the device has the step rates ([Floor](FLOOR.md), [Step rates](FLOOR.md#step-rates)): Vulkan fetches element
    `firstInstance + (instanceIndex - firstInstance) / divisor`, counting from the draw's base
    instance as Metal does (the conformance case `vertex-step-rate-instances`); in fixed function
    the constant step is a vertex-rate binding of stride 0, with no divisor:
    Vulkan reads a vertex-rate attribute at `vertexIndex * stride` past the bound offset, so every
    vertex and instance reads the layout's first element, and no rule but the portability
    subset's bounds a binding's stride from below;
  - where the device lacks the scaled vertex format, the shader reads the attribute's own
    bytes and converts each signed or unsigned component to `float` exactly, then narrows it
    for a `half` input;
  - the shader reads a 32-bit integer format into a `float` or `half` attribute on every device, each
    component by its value ([Accepted differences](../ACCEPTED-DIFFERENCES.md), Conversions);
  - the shader reads a `FloatRGB9E5` attribute on every device: each of its three components is a
    `float` exactly, and the fourth is 1. Vulkan requires no device to fetch the format, and
    lavapipe, the only one of those profiles that reports it, answers 0 for the fourth;
  - the shader reads an attribute whose offset or static stride breaks the format's alignment,
    exceeds `maxVertexInputAttributeOffset` or `maxVertexInputBindingStride`, or breaks a
    portability-subset rule. This includes a constant step where its stride of 0 falls below
    `minVertexInputBindingStrideAlignment` and a field ending past a static stride without
    `vertexAttributeAccessBeyondStride`;
  - a fixed-function fetch at a displacement of 2^32 bytes or more can wrap back into a small
    buffer: Vulkan computes the displacement from 32-bit values (`vertexIndex * stride`). Metal
    documents no value for a vertex fetch past its buffer, so what such a fetch reads is the
    device's (rule 1). In `vertex-fetch-past-4gib-small-buffer` the vertex and instance fetches
    at strides 4 and 12 on llvmpipe and Adreno 840 read words of the binding where an M3 Max reads
    zero, and the case does not compare them. The shader fetch at stride 6 checks the
    displacement before reading;
  - a layout of `MTLBufferLayoutStrideDynamic` takes the stride its slot's last bind set:
    `set_vertex_buffer_with_attribute_stride` (`setVertexBuffer:offset:attributeStride:atIndex:`;
    the range call is a loop of it), `set_vertex_buffer_offset_with_attribute_stride` and
    `set_vertex_bytes_with_attribute_stride` keep the stride with the binding, and a plain bind of
    the slot (`set_vertex_buffer`, `set_vertex_buffer_offset`, `set_vertex_bytes`) binds a stride
    of 0, as an Apple M3 Max on macOS 27.0.1 read it (`vertex-stride-plain-binds`). Each draw
    binds such a binding through `vkCmdBindVertexBuffers2` with its stride, and the content's other
    bindings with their descriptor's. A layout of a stride of its own fetches at it whatever the
    bind's stride, as Metal does (`vertex-stride-fixed-layout`). Basis: the M3 Max's answers
    (`vertex-stride-*`) were recorded with Metal's API validation off; the validation layer stops
    a draw at `MTLAttributeStrideStatic` on a layout of `MTLBufferLayoutStrideDynamic` and a draw
    after any stride setter on a layout of a stride of its own, and the runtime draws both as
    plain Metal does. Vulkan's
    vertex input does not fetch at a stride past the device's `maxVertexInputBindingStride`
    (`VUID-vkCmdBindVertexBuffers2-pStrides-03362`), `MTLAttributeStrideStatic` among them; at one
    that is not a multiple of the component size of an attribute the layout holds, or of the whole
    format for a packed one (`VUID-vkCmdDraw-format-10390` and `-10389`); or at one other than 0
    below where an attribute ends (`VUID-vkCmdBindVertexBuffers2-pStrides-06209`). A draw at such
    a stride goes through the content's pulled twin (`VariantKey::pulled_attributes`,
    `Metrics::pulled_twins`), whose vertex function fetches every attribute in the shader at the
    stride the draw pushes, as a state made for indirect command buffers does ([Indirect command
    buffers](INDIRECT-COMMAND-BUFFERS.md)): Metal reads the bytes such a stride reaches (`vertex-stride-*-misaligned`: strides
    1, 2 and 6 of a `uint`), and at `MTLAttributeStrideStatic` the element at the bind offset and
    zeros past it (`vertex-stride-*-static`). The first such draw of a content makes its twin at
    encode; every other draw takes none and pays nothing, and neither does a draw on a device
    without unified memory, whose content is of that form itself. A bind offset that is not a
    multiple of a component's size, which Vulkan's vertex input does not fetch at either and on which Metal's
    documents are silent, is rounded down to one, as an M3 Max rounds it for each attribute
    (`vertex-offset-misaligned`: components of 4, 2 and 1 bytes at a stride of 4); a layout of
    several component sizes is rounded to its largest. The offset of a buffer whose attributes the
    shader fetches is rounded alike (`vertex-offset-misaligned-indirect-state`), but for a buffer
    the vertex function also takes as its argument, one an indirect command binds and a patch's: a
    fetch there reads the bytes at the offset itself, except that of 4-byte components at an offset
    and a stride of the descriptor's that are multiples of 4, which a vertex function rounds itself.
- The translator refuses these at creation, with `Error::Translation` naming what it needs. The
  first three are limits of the device's vertex input, so a state that fetches every attribute in
  the shader is refused for none of them: one made for indirect command buffers
  (`supportIndirectCommandBuffers`), and each on a device without unified memory:
  - a per-instance step rate above 1 on a device without the step rates, or past its
    `maxVertexAttribDivisor` (`VertexStepRate`, naming `vertexAttributeInstanceRateDivisor` or
    the limit): Vulkan divides the instance index only with that feature and a rate within that
    limit;
  - a format the device's query does not report for `VERTEX_BUFFER`, except the scaled forms
    above (`Format`, with the format);
  - more fixed-function attributes or layouts than `maxVertexInputAttributes` or
    `maxVertexInputBindings`, or a fixed-function attribute ending past a nonzero static
    stride when strides are dynamic state (`VertexInputLayout`);
  - the per-patch and per-patch-control-point steps for a vertex function that is not
    post-tessellation (`Tessellation`).
- The triangle class's `VkPipeline` is a main pipeline of the state, made through the device's
  pipeline cache by its `finish_pipeline` call or by the first draw that needs it before then
  ([Compute pipeline states](COMPUTE-PIPELINES.md), `finish_pipeline`), and so is the line or the point class's where the
  descriptor's `inputPrimitiveTopology` names `MTLPrimitiveTopologyClassLine` or
  `MTLPrimitiveTopologyClassPoint`; otherwise each is
  made by the content's first draw of lines or of points, which waits for it
  (`Metrics::first_use_waits`, `first_use_line_waits`, `first_use_point_waits`). A draw on
  another thread that needs the same `VkPipeline` while that make is in flight waits for it, a
  first-use wait counted at the same place; one that needs another of the content's `VkPipeline`s
  makes or takes its own and waits for no make but its own. Most render contents in the replay
  streams draw only triangles, and a few draw lines and triangles; a content drawn only as lines
  makes a triangle `VkPipeline` it never uses. A draw under the
  depth clip mode `Clamp` or the triangle fill mode `Lines` or `Points` takes its class's
  `VkPipeline` for that state, which the content's first such draw makes and waits for (`first_use_raster_waits`). The
  fill mode is a triangle's alone, in Metal and in Vulkan, so a draw of lines or points takes the
  clip mode alone, and a triangle's edges under `Lines` are drawn by the rule lines are.
  A triangle's vertices under `Points` are drawn one pixel wide, as Metal draws them: a vertex
  function that writes a `[[point_size]]` has a module for draws of points and one for every other
  draw, whose `PointSize` is 1 (`SpecKey::PointClass`, `SpecKey::PolygonPoints`).
  A draw of lines or triangles for the last provoking vertex takes a `VkPipeline` made for that
  vertex, in the same way, where the state's fragment function reads a flat input or
  `[[barycentric_coord]]`; any other state draws through one `VkPipeline` under both modes, and
  one made for the first vertex is created as on a device without the mode.
- A state with alpha to coverage or alpha to one says so in its fragment stage too, in both ways of
  making a `VkPipeline` below: the stage's create info gives two bytes to a specialization constant no
  module has, which Vulkan ignores. Mesa's KosmicKrisp (26.3.1 and 26.3.2) compiles both into the
  fragment shader and keeps its compiled shaders under a key that holds the stage and not them, so
  such a state drew with the shader of its equal without them, every sample covered. The report's
  title is "kosmickrisp: alphaToCoverageEnable and alphaToOneEnable are lowered into the fragment
  shader but are not in its cache key"; the entry goes once the oldest KosmicKrisp in use has the
  fix. Every other state is made without it.
- A blend that stores the alpha it read, alpha factors `Zero` and `One` under `Add` with the alpha
  channel written, is made as the same blend with that channel left out of the write mask, in a
  format whose alpha is unsigned normalized (the 8-bit and 16-bit RGBA ones, their sRGB forms and
  the 10:10:10:2 ones) and without a logic operation. Both store the same bits. NVIDIA's driver
  compiles a fragment shader again for each write mask it is made with, so a program that sets both
  for one function has it compiled once. RADV and ANV keep blend state out of their shader's key.
- How each `VkPipeline` is made is one query's choice ([Floor](FLOOR.md), [Pipeline libraries](FLOOR.md#pipeline-libraries)). On a device
  with graphics pipeline libraries, each of a content's `VkPipeline`s, the triangle class's
  included, is a link of two libraries with no link-time optimization
  (`Metrics::pipelines_linked`): a front, the vertex input interface and the pre-rasterization
  shaders, for each class, depth clip mode, fill mode and provoking vertex mode; and a back, the fragment shader and the
  fragment output interface, for each sample positions. A content without a fragment function
  holds its fragment shader state in its front, as Vulkan makes no fragment shader library
  without a stage, and its back holds the output alone. Each library is made by the first make
  that takes it (`Metrics::libraries_made`, and by part with its time, `front_libraries_made`
  and `back_libraries_made`), a make that meets another thread's make of it in flight waits for
  that one (a make that takes a library made counts it found, `front_libraries_found`,
  `back_libraries_found`), and each lives as long as its content (`Gauges::libraries`, at most
  84 a content), freed after every `VkPipeline` linked from it. So a content's first draw of lines
  or of points, under `Clamp`, `Lines` or `Points`, or for the last vertex, makes that front,
  which compiles the vertex stage
  alone, and a link, and compiles the fragment stage no more. Each library holds a stage with the
  state it meets, the vertex stage with its vertex input and the fragment stage with its
  attachments, since a stage compiled without its neighbour state's runs extra code at each draw;
  what the form gives up is what a whole compile learns across the vertex and fragment stages
  (Known gaps of render pipeline states). A failed make of a library or a link answers the draw
  or the `finish_pipeline` call as a failed whole make does, and keeps the libraries made before
  it. Words twins ([Textures](TEXTURES.md#textures)) and the no inputs form ([Render encoders](RENDER-ENCODERS.md)) take the same form with
  libraries of their own. Elsewhere each `VkPipeline` is made whole, with its own compile of every
  stage.
- A point is as wide as the `PointSize` the vertex module writes: the function's `[[point_size]]`,
  stored as Metal's largest point, 511 pixels, where it is past it, which the device draws through
  `largePoints` ([Floor](FLOOR.md)) and clamps to its `pointSizeRange` (`PrecisionNote::DevicePointSize` where
  the range ends below 511), or 1.0 for a function without one. A point whose size is not greater
  than 0 draws nothing, as Metal draws a point of size 0 (`point-sizes` and `mesh-point-sizes`, an
  Apple M3 Max; a negative or a NaN size: Known gaps of render pipeline states).
  Vulkan's `PointSize` takes no such size and a device clamps a small one up to its range, so the
  `VkPipeline`s of the point class take the vertex function's module for points
  (`SpecKey::PointClass`), which puts such a vertex outside the clip volume, 65536 widths of the
  viewport from it; the function's other outputs and its writes keep their values, and a line or a
  triangle of the same state keeps its vertices. A mesh function's threads set a vertex's size and
  its position in any order, so its module drops such a point by one clip distance past the
  function's own. A size between 0 and 1 is as wide as the device's
  smallest point, where Metal covers a pixel only where the smaller square holds its centre. Metal
  draws a point of a function without `[[point_size]]` only under a state whose descriptor names the
  point class, 1 pixel wide; under any other class it rasterizes nothing and runs the vertex function all the same (Metal
  probes, an M4), so such a draw records its points behind an empty scissor: the vertex function
  runs, its stores land, and no fragment runs. A state whose vertex function writes `[[point_size]]`
  under the line or the triangle class is refused at its make (`Refusal::PointSizeTopology`), as
  Metal's creation refuses it. A point near the viewport's edge or the clip volume is clipped or
  culled by the device's own rule (its `pointClippingBehavior` and the driver's handling of the
  viewport), as Metal states no rule for it ([Accepted differences](../ACCEPTED-DIFFERENCES.md)).
- At one sample a pixel, a line 1 pixel wide is drawn by Bresenham's rule, which is Metal's: the
  pixels whose diamond the line exits (`bresenhamLines`, [Floor](FLOOR.md)); one of another width by the same
  mode's rule for it ([Render encoders](RENDER-ENCODERS.md): the line width). The line class's `VkPipeline`, and that of a
  mesh function that emits lines, chains `VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT`. A state of more
  samples draws its lines by the device's default rule, since Metal covers those samples one by one,
  the ones inside the shape half the width to either side of the line, and Bresenham's rule all of a
  pixel's or none; and so does a state that enables alpha to coverage or alpha to one, which
  Vulkan's Bresenham mode does not take. The default rule is the rectangle of the line's width on a
  device whose `strictLines` is set ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md) has what it draws where).
  A draw of lines, of triangles under the `Lines` fill mode, or of a mesh function that emits lines,
  carries `PrecisionNote::DeviceLineRasterization` (`RenderCommandEncoder::LINE_NOTE`; [Accepted differences](../ACCEPTED-DIFFERENCES.md)).
- A post-tessellation vertex function's state draws its patches through the device's tessellator
  (`tessellationShader`, [Floor](FLOOR.md)). Its one `VkPipeline` is the patch class's, its main pipeline:
  the translator's synthesized vertex stage (each patch one vertex of a `PATCH_LIST` of one control
  point, at its position), its synthesized control stage, the function as the evaluation stage,
  and the fragment function. The control stage reads each patch's factors from the encoder's
  tessellation factor buffer through their device address, which a draw pushes beside the
  functions' values, at the patch's position; it binds no descriptor, and nothing about the
  factors happens on the CPU at a draw. A draw through a patch index buffer pushes its address
  too, and the control stage takes each patch's `[[patch_id]]` from the `uint` there at its
  position, its position without one; an indexed patch draw (`drawIndexedPatches`, through a state
  of a control-point index type) pushes its control-point index buffer's address, and control
  point `j` of a patch is the vertex the index there at `patch_id * N + j` names. Each index is
  read through the address unchecked, as the factors are. The evaluation stage reads its control
  points' and per-patch attributes from their buffers through the slots' pushed addresses, at the
  descriptor's layout strides, which the state fixes. Its `[[patch_id]]`, `[[instance_id]]` and
  `[[base_instance]]` are patch inputs the control stage writes from the patch index,
  `InstanceIndex` and `BaseInstance` (the draw's `baseInstance`, its first instance, direct or
  indirect). A fragment function's `[[primitive_id]]` behind it is a flat varying the evaluation
  stage writes from the patch's position in its draw, `patchStart` included, the same in every
  instance and with a patch index buffer or without (measured on an Apple M3 Max). The partition
  modes, windings and
  maximum factors are the control stage's own, each as Metal states it (the translator's control
  stage), with its precision notes.
- Under a per-instance factor step function (`PerInstance`, `PerPatchAndPerInstance`) a patch draw
  also pushes the factor buffer's instance stride, its low 32 bits, and the control stage reads the
  factors of the patch's instance, the draw's base instance counted, as Metal does (measured on an
  Apple M3 Max). Under an enabled factor scale it pushes the encoder's scale rounded to `half`
  (`metal2vulkan::bind::tessellation_factor_scale`), which multiplies each factor before the clamp.
  A state made for indirect command buffers multiplies them by its command's own scale, and by 1
  for a direct draw (`kernel-commands-patch-factor-scales`).
  A layout whose stride is set per bind is fetched at the low 32 bits of the stride its bind set,
  which a patch draw pushes.

## Known gaps of render pipeline states

- A render function whose recursive linked functions need more than 192 KiB of call stack a thread is
  refused (the translator's `Unsupported{Recursion}`). Metal makes such a state, but no test machine
  draws with one: Metal keeps a call stack for every thread its GPU can run at once, and at 18 KiB a
  thread (`a-recursion-of-a-draw-64-calls-deep`) the process on an Apple M3 Max was measured to hold
  4.2 GiB. In proportion, which is worked out and not run, 192 KiB a thread is about 45 GiB.
- The runtime makes four render pipeline states an Apple M3 Max (macOS 27.0.1) answers nil for: one
  whose fragment function returns `uint4` into a signed integer attachment or `int4` into an unsigned
  one, whose bits it stores; one whose function writes a depth the descriptor names no format for,
  which goes nowhere; and one whose vertex function writes `[[render_target_array_index]]` with no
  `inputPrimitiveTopology`. A program Metal gives no state has none to draw with
  (`render-pipelines-made-or-not`).
- A render pipeline state can name `R10Unorm_PACKED` or `RG10Unorm_PACKED` as a colour
  output, with or without blending. The state can be made ahead of any texture. The runtime
  cannot render into or sample either packed code stream. It refuses a memoryless texture of
  either as `Gap::TextureFormat` of `TextureFormatCause::Word`. No pass attaches either, so a
  draw of the state is `DrawKind::AttachmentFormats` in every pass that attaches a texture at
  that colour, one of `R16Float` or `RG16Float` included.
- A render pipeline whose fragment function returns `int` integers to an attachment of an unsigned
  integer format, or `uint` ones to one of a signed format, is made, and a draw of it stores the
  integers' bits. An Apple M3 Max under macOS 27.0.1 makes no pipeline of either
  (`color-outputs-a-pipeline-takes`). The same holds of a vertex attribute of `int` or `short`
  integers under a vertex format of unsigned ones, or of `uint` or `ushort` ones under a signed
  format: Metal makes no pipeline of it (`formats-an-attribute-takes`), and here the attribute reads
  the integer the format holds, cut to the attribute's width. A function's compiled form
  states an integer's sign in its type's name alone, which the translator reads for no decision.
- A render pipeline whose vertex or fragment stage weighs more than 99,109, the render stages'
  bound ([Kernels past the stage bound](COMPUTE-PIPELINES.md#kernels-past-the-stage-bound)), is refused (`Gap::StageSize`, `StageGap::RenderStage`)
  where Metal makes it: no helper compiles a render stage.
- A render pipeline whose heaviest stage weighs more than the kernels' bound
  (`COMPILED_STAGE_WEIGHT`, 39,014) and at most 99,109 compiles in the process that runs the
  program, with no cap, where a kernel that heavy compiles only in the consumer's capped helper
  (`Metrics::render_makes_past_kernel_bound` counts them). No render stage that heavy is measured.
  The heaviest render stage measured of a real program, of entry weight 35,063 beside a vertex
  stage of 431 (39,424 as lavapipe's profile weighs it), made cold and alone in a process of its
  own, grew the process by 316 MiB in 3.8 s on ANV (Mesa 26.2.6, the Iris Xe of RPL-P), 180 MiB in
  2.5 s on NVIDIA's driver (620.70.06, an RTX 3090) and 58 MiB in 0.6 s on RADV (Mesa 26.2.6, a
  Radeon 780M).
- A vertex or fragment function that repeats a large stretch of code, as one that applies the same
  large function several times does, has the repeats written once, as a loop, where its stage weighs
  more than 24,576 with them written out: the same bound as a kernel's, on every device. Frames that
  draw mostly with such a fragment function take somewhat more GPU time on an Iris Xe (ANV) than
  with the repeats written out. The loop stays because it saves a large part of the making of such
  a pipeline there, and most of the driver's compile of the function on an Apple M3 Max (KosmicKrisp),
  where the repeats written out pass the 5 seconds a creation may take.
- KosmicKrisp (Mesa 26.3.1, the Mac host's driver) compiles a fragment function again for every
  blend state, write mask, set of attachment formats and sample count it is drawn with, since it
  writes them into the Metal text it hands Apple's compiler: each such render pipeline state is a
  whole compile of its own.
- A point of a negative or a NaN size draws nothing. Metal documents no answer. An Apple M3 Max
  under macOS 27.0.1 drew a vertex function's of a negative size as a fixed four by four pixels
  and of a NaN size over the whole target, wherever the point lay, and a mesh function's of size
  -1 as a large square and of a NaN size not at all (`mesh-point-sizes`).
- A mesh function's point of a size not greater than 0 is drawn 1 pixel wide where the function
  declares as many clip distances as the device takes (`maxClipDistances`), or the device has none
  (`shaderClipDistance`): the module drops such a point by a clip distance of its own.
- Refused at creation by `Gap::RenderPipeline`, naming its `RenderPipelineKind`: depth and
  stencil attachment formats that differ, as of separate depth and stencil textures
  (`DepthStencilFormats`: Vulkan's pipeline takes one format for both,
  `VUID-VkGraphicsPipelineCreateInfo-renderPass-06589`; Apple's feature set tables of 23 October
  2026 list separate depth and stencil attachments for Apple GPUs, Apple2 and later, those of 31
  October 2023, which have a Mac2 column, have no such row, and an Apple M3 Max draws with them), a `rasterSampleCount` that is not a
  power of two from 1 to 64 (`SampleCount`: Vulkan's rasterization takes one of its sample
  count bits), vertex amplification, a post-tessellation vertex function's per-instance factor
  step function or enabled factor scale in a state made for indirect command buffers
  (`Tessellation`: no command carries an instance stride, and Metal makes no such state with the
  scale; a descriptor's tessellation
  state with any other vertex function is ignored, as Metal ignores it),
  stages the translator synthesizes beside the functions' and a tessellation's, a specialization
  other than the sample and
  amplification counts, dynamic state beyond what a draw sets (Vulkan 1.3's, and the vertex binding
  stride where a layout's stride is set per bind), a feature or extension device creation does not
  enable, a blend by a second output beside a colour not written on a driver that draws it wrong and
  offers no way round (`SecondOutput`: [Colour writes turned off](FLOOR.md#colour-writes-turned-off); no driver met is one),
  and a function that reads what a draw does not supply (`DrawInput`, its `DrawInputCause` naming
  what: an intersection function table, a visible function table at an object or mesh function's
  index, whose state Metal makes, with no call that binds the table (the conformance case
  `pipelines-of-a-function-table`), or in a state made for indirect command buffers (no command
  binds one), a pointer or handle translation table, a parameter block past the push range, a push
  field or bind-time fact the encoder does not fill). Of the replay streams' contents that
  translate, every one reads only its slots' addresses, resource IDs and constexpr sampler indices.
  The `completionHandler:` forms are not built.
- A post-tessellation vertex function that calls a SIMD-group or quad-group function is refused at
  creation on a device whose `subgroupSupportedStages` does not list the tessellation evaluation
  stage, as a vertex function that calls one is where it does not list the vertex stage: an
  `Error::Translation` naming the stage. Lavapipe lists neither.
- A fragment function with imageblock data, an input or an output declared `[[imageblock_data]]`, is
  refused at creation on every device, an `Error::Translation` naming `Imageblocks`
  (`NotImplemented`): the translator has no form for it.
- On a device that does not list `VK_EXT_shader_stencil_export`, the runtime stores a fragment
  function's `[[stencil]]` output into the stencil attachment behind the draw. The function writes
  the output's low 8 bits to one more colour location (`RuntimeFact::StencilValues`), the first past
  the state's colours, or the first gap among them where they reach the eighth: an `R8_UNORM`
  attachment of the runtime's own that the rendering clears, whose blend takes a fragment or leaves
  the sample as the fragment's face replaces the stencil or not (`PushField::StencilFaces`). The
  draw has its own blends, depth and stencil tests, depth writes, writes of memory and visibility
  counts, its `Replace` operations alone recorded as `Zero`, and the device's order of fragments
  leaves at each sample the value of the last fragment that passed and whose face replaces, or 0
  where its face zeroes the bits the other replaces. Behind it the runtime's own draws set the
  values' bits in the stencil attachment, a triangle for each bit `Replace` writes, at most 8 for
  each layer of the pass (`Metrics::stencil_bit_draws`). So the pass's rendering ends before such a
  draw, where one came before it, and behind it (`Metrics::rendering_interrupts`), which consecutive
  draws that replace the same bits share; behind the last of the pass it begins again only to
  resolve the stencil; and the stencil attachment's texture keeps an image of its level's size, a
  byte a sample, from the first such draw on. A `Boolean` or `Counting` visibility result counts
  none of the draws that store; its query ends with a rendering, and the draw behind begins the next
  (`Metrics::visibility_queries_split`).
  The image holds one value a sample. A function that writes the stencil, or the stencil and the
  depth, and no colour and no memory runs again where the state leaves a sample more: once for each
  other set of bits, where the faces replace other ones or one zeroes some of those the other
  replaces; once for the fragments the depth test fails, under its compare inverted, where a face
  replaces then; and once for those a stencil compare of `Never` fails, or for all where a face
  replaces both as the depth test passes and as it fails, under no test. The run is of the same
  functions through the same pipeline, so its discards, sample masks and depth outputs are the
  draw's; it has a rendering and a store of its own, changes neither depth nor stencil, and no
  visibility result counts it. Where such runs test against a depth the draw writes, one more goes
  first: it changes the stencil and takes the values of the fragments that pass against the depth
  from before the draw. The draw's own then goes last, for the depth, and for the values of those
  that pass against the depths the draw writes. The vertex function runs again with each, and what
  it writes to memory it writes again; an object or mesh function that writes memory takes no second
  run. The common state, both faces `Replace` on a pass alone under one write mask, takes the one
  run. The price is one of the pass, not of the draw: its rendering ends twice more, and one more
  image is cleared, written and read. Against a run of the draw for each replaced bit and one before
  them, a pass of one draw of two triangles takes 13 us more at 512x512 (17.9 us against 4.7 us) and
  29 to 57 us more at 1920x1080 (62.5 us against 33.4 us) on an RTX 2080 at a held clock, for one
  bit and for two, and one of 101,250 triangles from 11 us more to 156 us less (55.8 us against
  211.8 us, eight bits at 512x512). Such runs would leave the OR of the values where two fragments
  of one draw reach a sample, and nothing at the draw tells whether any two do.
  Three kinds of state do not keep the order of fragments of one draw that meet at a sample. The
  static note `PrecisionNote::StencilOutputOverlap`, on the fragment stage of every such function,
  names them and what the stencil holds there ([Precision notes](../PRECISION-NOTES.md)). Beside
  eight colours such a function writes its output in the place of the last of them it does not read,
  which the runtime's renderings of its draws leave out, and which no draw of the state changes. A
  function that writes a colour or memory runs once, as Metal's does. Refused at creation, an
  `Error::Translation` naming `StencilExport`: a state made for indirect command buffers, mesh ones
  included; one with eight colours whose function writes a colour, or reads all eight; and one whose
  function writes a colour with a blend of two sources or a logic operation. Refused at a draw,
  `Gap::Draw` of `DrawKind::StencilOutput`: a stencil compare other than `Always` and `Never` on a
  face, whose answer the output decides; and of a function that writes a colour or memory, or behind
  an object or mesh function that writes memory, a state that leaves a sample more than one value,
  or that changes the stencil otherwise beside a `Replace`. A blit's copy of bytes into a
  multisample texture's stencil goes there by bits: its draw is drawn 9 times, once under the
  reference 0 and the whole write mask, which clears the region's samples, then once for each of the
  8 bits, keeping the samples whose unit holds it (`Metrics::stencil_bit_draws` counts the 8 beyond
  the first); each sample is one fragment, so the copy stores Metal's values. Metal's feature set
  tables give stencil feedback to the Apple5 family and later and to Metal 3 and Metal 4. NVIDIA's
  615 and 620 drivers on the RTX 2080, RTX 3090 and RTX 5080 Laptop list none (`vulkaninfo`); RADV
  on the RX 7900 XTX, the 780Ms and the RX 550, ANV on the Iris Xe, lavapipe, KosmicKrisp and the
  UHD 630's Windows driver list it. A WebGL 2 page reaches it: a browser's GL-on-Metal layer copies
  stencil for `blitFramebuffer` with `STENCIL_BUFFER_BIT` by a draw whose fragment function writes
  `[[stencil]]`, on a Metal device that it does not take for an Intel or NVIDIA GPU.
- On a device without `shaderQuadControl` ([Quad control](FLOOR.md#quad-control)), a fragment function with
  group operations over other lanes is refused at creation (`SubgroupOperations`). Of the venues
  run, KosmicKrisp on the M3 Max and the UHD 630's Windows driver lack the feature.
- On a device whose `subgroupSupportedStages` does not list the fragment stage, a fragment function
  that calls `simdgroup_barrier` or `threadgroup_barrier` is refused at creation
  (`SubgroupOperations`): Vulkan has no other wait between fragments.
- On a device without `shaderResourceMinLod` ([Min-LOD clamps](FLOOR.md#min-lod-clamps)), a function that samples
  with a `min_lod_clamp` other than 0 is refused at creation (`MinLodClamp`). Of the venues run,
  the UHD 630's Windows driver alone lacks it.
- On a device without `alphaToOne` ([Alpha to one](FLOOR.md#alpha-to-one)), a render pipeline whose descriptor
  sets `alphaToOneEnabled` is refused at creation (`AlphaToOne`), except at the colour 0 formats
  whose fragment function writes the alpha itself: Metal has no query for it. AMD's own drivers
  lack it on a Radeon: its open Linux driver (AMDVLK 2025.Q2.1) on the Radeon 780M, and its Windows
  driver by a user's report.
- On a device without `dualSrcBlend` ([Chosen by a query](FLOOR.md#chosen-by-a-query)), a render pipeline that needs
  a fragment's second output is refused at creation, an `Error::Translation` naming
  `DualSourceBlending` and `dualSrcBlend`: a fragment function with a second output for colour
  attachment 0 (`[[color(0), index(1)]]`), whatever its blend; a blend of a `Source1` factor; a
  blend into `ARGB8Unorm` whose factors its rotated image gives only from a second output, straight
  and premultiplied source-over among them; and a blend into `RGBX8Unorm`, `RGBX16Float` or
  `RGBX32Float` that reads the source's alpha, both source-overs again among them, for the first
  output's fourth channel holds green there. A blend into `BGR10_XR` or `BGRA10_XR` that
  would read a factor from an output the translator adds runs in the fragment function there
  instead ([Known gaps of textures](TEXTURE-GAPS.md)). Metal has no query for dual-source
  blending. Every device the project runs on or holds a profile of reports the feature
  (`crates/metal2vulkan-validation/profiles`).
- On a device without `fragmentShaderBarycentric` ([Barycentrics](FLOOR.md#barycentrics)), a fragment function
  that reads `[[barycentric_coord]]` is refused at creation (`Barycentrics`). Of the venues run,
  lavapipe, ANV on the Iris Xe, RADV on the RX 550, the UHD 630's Windows driver and KosmicKrisp on
  the M3 Max lack it.
- On a device without `fragmentShaderPixelInterlock` ([Pixel interlock](FLOOR.md#pixel-interlock)), a fragment
  function's raster order group on memory it reads and writes is refused at creation
  (`RasterOrderGroups`). Of the venues run, KosmicKrisp on the M3 Max and RADV on the RX 550 lack
  it.
- In a pipeline of more than one sample, a fragment function that reads both `[[sample_mask]]` and
  its own sample (`[[sample_id]]`, a `sample_perspective` varying or a colour attachment), which Metal runs once per
  covered sample with the pixel's whole coverage, is refused at creation, an `Error::Translation`
  naming `PixelCoverageAtSampleRate`, where it also reads a colour attachment, runs a simdgroup
  operation or a barrier, or names `[[early_fragment_tests]]` without `post_depth_coverage`. Every
  other such function runs once per pixel and loops over the pixel's samples, as one Vulkan
  invocation sees the whole coverage only so: its outputs are then one pass's for every sample
  (`PrecisionNote::LoopedSampleOutputs`), which a colour made of the sample's own attachment value
  could not be; a simdgroup holds each sample's run on Metal; and under early tests the coverage
  from before them and the samples that pass them are never both one invocation's. Neither form that
  would give each sample its own outputs is Metal's: the other samples' bits worked out from the
  fragment's barycentrics are wrong where an edge runs through a sample's place and beside
  clipping, and a draw made once for each sample, with a mask of it alone, is N times the work and
  puts the overlapping triangles of a draw in another order. A program that needs one of the
  functions refused opens this again.
- On a device without `VK_EXT_post_depth_coverage`, a fragment function that reads
  `[[sample_mask, post_depth_coverage]]`, the coverage after the early depth and stencil tests, is
  refused at creation, an `Error::Translation` naming `PostDepthCoverage` and the extension. Of the
  venues run, the RX 550 lacks it.
- Intel's Windows driver 101.2140 on the UHD Graphics 630 runs a fragment function that interpolates
  at a sample (`interpolate_at_sample`) once for each covered sample of a pixel of four, each run's
  `[[sample_mask]]` holding that sample's bit alone, where Metal runs it once with the pixel's whole
  coverage. A function that reads both, such as one that averages an interpolant over the mask's
  samples, takes one sample's value in each run. This was read from the device test of a mask loop
  in a pixel alone in its quad, whose resolved colours were a quarter of Metal's at each sample
  index and Metal's own where the loop interpolated at an offset; no query tells it apart, and the
  draw runs.
- The depth clip mode `Clamp`, the triangle fill modes `Lines` and `Points` and the last
  provoking vertex, which
  Vulkan 1.3 bakes into a
  `VkPipeline`, are each a `VkPipeline` of the draw's class that a content's first draw under them
  makes (for the vertex, only a content whose fragment function reads a flat input or
  `[[barycentric_coord]]`), which Metal does not: that draw waits for it (`Metrics::first_use_raster_waits`).
- RADV answers `[[front_facing]]` true for every triangle drawn under the fill mode `Lines` or
  `Points` (Mesa 26.3.2), where Metal, and Vulkan's text, give the triangle's own facing. Culling
  is right: only a fragment function that reads the facing of a back face it draws differs, and
  the draw runs. No query tells it.
- Under the depth clip mode `Clamp`, the depth a fragment function writes is the device's depth
  clamp's, clamped to the viewport's range. Metal stores a negative NaN there as 0, below a range
  above 0.
- On a device without graphics pipeline libraries ([Pipeline libraries](FLOOR.md#pipeline-libraries)), a render
  pipeline state's first draw in a second topology class makes that class's `VkPipeline` whole.
  Where the driver keeps the topology class in a pipeline (`dynamicPrimitiveTopologyUnrestricted`
  false; RADV) and its cache is cold, that compiles every stage of the content again, and the draw
  waits for it. None is made once the driver's cache holds it, and a driver without the restriction
  serves it from its cache (0.1 ms on ANV). With the libraries, that draw makes the class's front,
  which compiles the vertex stage alone, and a link (Render pipeline states). Over a recorded
  stream with every cache cold, the line class's first-use waits come to 5.5 ms in all on an
  RX 7900 XTX (RADV, Mesa 26.3.2), against 278 ms with whole pipelines on the same card, the two
  forms alternated; over another, 6.1 ms against 303 ms on a Radeon 780M (1002:15bf, RADV, Mesa
  26.3.2). On that 780M the runtime's own heavy test content (`tests::line_first_draw_cost`, a
  fragment function of 320 texture samples) waits 0.46 to 0.48 ms at its first draw of lines,
  against 73.5 to 75.9 ms made whole.
- On AMD's open-source driver (AMDVLK, `VK_DRIVER_ID_AMD_OPEN_SOURCE`), at every version, every
  render pipeline is made whole, by the driver-bug row `floor::DriverBug::PipelineLibraries`
  ([Pipeline libraries](FLOOR.md#pipeline-libraries)). There a `VkPipeline` linked from graphics pipeline libraries
  writes the colour of fragments its fragment shader demoted where the shader needs the quad. In the
  row's repro, on a Radeon 780M (1002:1900) at AMDVLK 2025.Q2.1, the linked pipelines of the two
  shaders that take a derivative or an interpolation at an offset write all 32 demoted pixels, and
  their whole pipelines and both forms of the shader that needs no quad write none. A library's
  creation there also ended the process in the runtime's own tests. So the whole form's stall stays
  on AMDVLK: a state's first draw in a second topology class, lines or points, makes that class's
  `VkPipeline` whole and waits for it (the item above). AMD has ended the driver's releases, the
  last being 2025.Q2.1, so the row stays open. A second row applies the same
  `DriverBug::PipelineLibraries` workaround to AMD's proprietary driver
  (`VK_DRIVER_ID_AMD_PROPRIETARY`, Windows Vulkan and AMDGPU-PRO, which share the XGL/LLPC
  backend): on a Radeon RX 6750 XT (1002:73df) at driver 26.11.2 (`feedback_loop: false`),
  fast-linked graphics pipeline libraries hang the GPU queue on multi-pass render-pass-object
  UI blur/fetch workloads (filling the 64-CB in-flight queue), whereas whole pipelines complete
  without hangs. No fixed version is known, so that row also stays open.
- A content made as graphics pipeline libraries gives up what a whole compile learns across the
  vertex and fragment stages. A whole compile can drop a vertex output the fragment function never
  reads and compile each stage for the other; libraries compiled apart and linked without
  link-time optimization do neither. Over recorded streams, alternated with whole pipelines, the
  frames' Metal command buffers run longer on the GPU on both AMD cards, past the whole form's
  spread between its two plays (`Metrics::gpu_run_nanos`, summed over the frames): 0.20% on the
  RX 7900 XTX (spread 0.16%), and over the same stream 0.70% on a Radeon 780M (1002:15bf, spread
  0.61%), 0.26% over a lighter one (spread 0.04%). On an RTX 3090 (NVIDIA 620.85.02) they run
  1.02% shorter over the same stream as the XTX. The pipelines take 16.6% less creation time on
  the XTX, 12.9% and 22.6% less on the 780M over the two streams, and 1.5% less on the 3090. Not
  measured on an Intel device. On the CPU, on an RTX 3090 (NVIDIA 620.85.02), a command buffer
  segment that binds and draws a fast-linked `VkPipeline` retires about 305 to 350 more user-space
  instructions on the encoding thread than one that draws the same content's pipeline made whole
  (`tests::draw`'s plane segment lock test, its `PLANE-SEGMENT-ENCODE` line per added segment, one
  run of each form on that card under Linux). The libraries' feature enabled with every pipeline
  made whole measured 45 more than the feature off, within what one run resolves. Its share of a
  frame is a bound, not a measured frame figure: over the recorded stream that card plays, 312
  encoders a frame, at most about 109,000 instructions a frame, which at one instruction a
  nanosecond is about 0.06% of the frame's 195 ms of wall time.
- A render content's first make, whole or as libraries, compiles every stage of the content, so a
  cold make pays the content's whole compile. A recorded session's heaviest content, a fragment
  function of about 30,800 SPIR-V instructions, takes 1,408 ms of driver time cold on an RTX 3090
  (NVIDIA 620.70.06), and 1,335 ms on a second RTX 3090. Made without depth bias's enable and the
  feedback loop's enable as dynamic state, its time changes by under 1%. It is paid once per cold
  cache: warm, with the driver's disk cache on, that session's 383 render pipelines take 34.5 ms of
  driver time through rt's cache on the second RTX 3090. A warm make in a new process reads each
  render content's record ([The cache directory](COMPUTE-PIPELINES.md#the-cache-directory)), so it decodes and specializes no function: on
  lavapipe, a recorded session's warm render state creation is 31 to 44% faster with the records
  than without them.
  As libraries, the front and the back compile one after the other on the thread that asks. The
  back holds the fragment shader with the state it writes through, so NVIDIA's driver compiles the
  shader again for another blend enable or write mask (Render pipeline states names the one equal
  pair made alike). A third library, for that state alone, spares this on an RTX 2080, and is not
  used: on a Radeon 780M a fragment shader of about 200 operations, drawn without blending, runs 0.8%
  longer on the GPU with it. Making the front and the back side by side is not built: it gains only
  where no other make runs beside, and at most the shorter of the two compiles.
- Mesh render pipeline states are made and drawn. `Device::new_mesh_render_pipeline_state`
  (`newRenderPipelineStateWithMeshDescriptor:`) makes the state and its one `VkPipeline`, and the
  state answers its thread and grid maxima. The render encoder binds the object and mesh functions'
  tables (`set_object_*`, `set_mesh_*`) and draws `drawMeshThreadgroups:`, `drawMeshThreads:` and
  `drawMeshThreadgroupsWithIndirectBuffer:`; a draw
  of primitives or patches with a mesh state, or a mesh draw with a vertex function's, is
  `Refusal::MeshDraw`. A draw whose object or mesh threadgroup is within Metal's maximum and past
  the state's capped one (below) is `Limit::MeshThreadgroupThreads`, naming the stage's Vulkan limit
  and its value: Metal draws it. An object
  grid past the device's task limits runs in pieces of one multi-draw, whose records lie in one ring
  chunk, so a grid of more than 5,461 pieces (about 2.29 × 10^10 object threadgroups: a piece holds
  4,194,240 or 4,194,304 on the committed profiles with mesh shading) is
  `Limit::ObjectThreadgroups`; Metal states no limit there. A mesh function that writes
  `[[render_target_array_index]]` draws only in a pass of at most the device's `maxMeshOutputLayers`
  layers (8 on RADV, 9 on lavapipe, 2,048 on ANV and NVIDIA); in a longer one its draw is
  `Limit::MeshOutputLayers`, though the function may choose only layers below it, as the index is
  the GPU's and Vulkan leaves every layer undefined past the limit. Metal draws it. By their sources
  (Mesa 26.3.1), RADV on RDNA2 packs the layer into three bits below the viewport's, so layer 8
  would render layer 0 through viewport 1, while RADV on RDNA3 and lavapipe would take it. A mesh
  state whose mesh function's outputs take more than the device's `maxMeshOutputMemorySize` (32,768
  bytes on every committed profile with mesh shading), or with its payload more than its
  `maxMeshPayloadAndOutputMemorySize`, is refused as `MeshShading`, where Metal makes it: 16 bytes
  for each location its outputs take, at each vertex and each primitive its mesh type declares, so
  a mesh of 256 vertices and 256 primitives holds its position and six `float4`s. Its small outputs
  share locations, and it writes a primitive ID only where the fragment function reads one. An
  indirect mesh draw of a state with an object function is one `vkCmdDrawMeshTasksIndirectEXT` of
  the guest's arguments: its object grid is the GPU's to read, so one past the device's task limits
  (`maxTaskWorkGroupCount` along an axis, `maxTaskWorkGroupTotalCount` in all: 65,535 or more
  and 4,194,304 on every committed profile that states them) is not refused, and Vulkan leaves it
  undefined, as it does an indirect dispatch past `maxComputeWorkGroupCount`; Metal draws it. The
  arguments are read in place: Metal's three `u32` counts are Vulkan's record. An indirect draw of
  a state without an object function is drawn through the launcher. Each recorded draw is counted by its
  form (`Metrics::mesh_draws_launched`, `Metrics::mesh_object_grids_whole`,
  `Metrics::mesh_object_grids_in_pieces`). No guest has met any of these refusals: no replay stream
  or live session has used a mesh
  state. Each creation compiles its content: the translator gives no key of a mesh descriptor before
  its compile, so neither the device's map of contents nor the cache directory holds one, and a
  guest that makes one state many times compiles it each time. An object function's
  `[[threadgroup(n)]]` arguments take the lengths `setObjectThreadgroupMemoryLength:atIndex:` sets
  as constants of the `VkPipeline`, so a state's first draw with lengths it has not drawn with waits
  for the driver's create, and the state keeps the last 8 sets it drew with; Metal's waits for
  nothing. A mesh function with such an argument is refused at the creation (`Gap::RenderPipeline`):
  no call of Metal's sets its length, and its compiler takes no such argument. Each stage's thread maximum is Metal's (the descriptor's required size, else its
  maximum, else the function's, else 1024), capped by the stage's Vulkan limit
  (`maxTaskWorkGroupInvocations` and `maxTaskWorkGroupSize[0]`, or the mesh stage's), so a device
  whose limit is below Metal's answers less than an M3 Max. The conformance suite's 44 cases of mesh
  pipelines, recorded on an Apple M3 Max under macOS 27.0.1, are compared on lavapipe (Mesa 26.2.4),
  the RTX 5080 Laptop (NVIDIA 615.71.09), the RTX 3090 (NVIDIA 620.70.06), and the Radeon 780M and
  the RX 7900 XTX (RADV, Mesa 26.2.6). On each of them, 10 match Metal exactly, 5 match with their
  precision notes announced, and 29 are refused as the conformance ledger lists. No case puts a
  memory barrier after the fragment stage before a mesh draw, as Metal's feature set tables
  (note 3) do not support one on Apple3 through Apple11 GPUs; a device test holds that the draw
  behind it sees the words the fragment function wrote, as the header orders. An object grid past
  the task total, drawn in pieces, is drawn by a device test of 4,194,305 object threadgroups on
  lavapipe, the RTX 3090, the Radeon 780M and the RX 7900 XTX; no conformance case draws one. Each
  stage's workgroup is the state's maximum M, so a draw of a smaller threadgroup runs the rest of
  its workgroup idle, and a state without an object function launches its mesh grid from the
  launcher's one task invocation. On the RTX 3090 (NVIDIA 620.70.06), a draw of one group through
  the launcher took 10,720 ns of GPU time where a one-triangle draw of a vertex state on the same
  kind of pass took 12,704 ns, and 65,535 groups of 4 threads took 1.01 times as long at M 128 as at
  M 4 (149,504 and 148,672 ns; 2.12 ns a group). On the RX 7900 XTX (RADV, Mesa 26.2.6), the one
  group took 64,720 ns where the triangle took 7,920 ns, 8.2 times as long, and a one-group draw of
  a state with an object function, whose task stage is the function's, took 74,560 ns: the cost is a
  task stage's on that driver, not the launcher's. There the 65,535 groups took 1.39 times as long
  at M 256 as at M 4 (221,120 and 159,280 ns; 2.39 ns a group). Each time is the median of nine
  command buffers. A line or triangle mesh function keeps its indices in workgroup words and writes
  each primitive's indices whole after its body, as AMD's open driver (AMDVLK 2025.Q2.1) takes a
  store into one component of an index vector as the whole element. On the RTX 2080 (NVIDIA
  620.70.06), 65,535 groups of 4 threads of a mesh of one triangle (NP 1) at M 128 take 6.5%
  longer that way than with component stores (238,864 against 224,320 ns, the medians of eight
  alternated runs); no guest workload has been measured with it. Harvested guest functions declare
  object and mesh functions. Validation's
  engine candidate draws its committed object and mesh cases through these calls and compares
  them with Metal's.
- On a Vulkan driver built on Metal (Mesa's KosmicKrisp on the Mac), a fragment function that
  declares `[[early_fragment_tests]]` loses every texture write in a pipeline of more than one
  sample: it runs, and its buffer writes land, but none of its texture writes does. This is
  Metal's own defect, and the driver passes it on: it turns the module's `EarlyFragmentTests`
  into Metal's `[[early_fragment_tests]]`. Metal itself, on an Apple M3 Max under macOS 27.0.1,
  writes none of 512 texels at 2 or at 4 samples, while the same function without the attribute
  writes every one. Vulkan requires those writes, and no Vulkan query tells such a driver apart,
  so rt emits the mode on every device. The device test `tests::lost_writes` accepts exactly this
  outcome there and prints it.
- A kernel, a vertex function or a fragment function outside an interlock whose texture array is
  volatile (a read through it may meet an out-of-bounds write the device's robustness discards)
  takes the Vulkan memory model, every device having `vulkanMemoryModel` and its device scope
  ([Features](FLOOR.md#features)): each read and write of the array carries `VolatileTexel`, and no variable
  is decorated `Volatile`. A mobile GPU's driver was reported to fault in pipeline creation for
  kernels whose module decorates such an array `Volatile`; the Vulkan form is expected to avoid the
  fault; not verified, we have no such GPU and the contributor's run was on another. Two kinds of
  function keep the `GLSL450` model, and with it the decoration, on every device: a fragment
  function in an interlock (a raster order group), whose every shared access the Vulkan model makes
  available and visible at `Device` scope where `GLSL450` decorates its resources `Coherent`, and an
  object or mesh function, whose payload words the Vulkan model makes `Workgroup` atomics. Neither
  form change is measured, so on such a driver those functions may still meet the fault.
