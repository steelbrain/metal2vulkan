# Indirect command buffers

`Device::new_indirect_command_buffer` (`newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`)
makes a buffer of draw commands on a device that enables `VK_EXT_device_generated_commands` and
`VK_KHR_maintenance5` (in the Floor's extensions), whose executions
run the commands as generated commands, and on a device without them whose multi-draws can run the
commands' records (Draws over the records, below). What follows is of both, but where it names
generated commands. The runtime builds
the commands a kernel, a render pipeline state's function or the CPU encodes: plain triangle draws
(`MTLIndirectCommandTypeDraw`), indexed triangle draws (`MTLIndirectCommandTypeDrawIndexed`),
patch draws (`MTLIndirectCommandTypeDrawPatches`) and indexed patch draws
(`MTLIndirectCommandTypeDrawIndexedPatches`), one type or several in a buffer, that either
draw with the executing encoder's pipeline state (`inheritPipelineState`) or each with its own, and
either bind their own vertex and fragment buffers, at most 31 of each stage, or draw with the
encoder's (`inheritBuffers`). It builds the dispatches a kernel or the CPU encodes in a buffer of
dispatches alone, too, in one form on every device (Dispatches, below), and the mesh draws the CPU
encodes in a buffer of mesh draws alone, in one form on every device with the mesh stages (Mesh draw
commands, below). What a draw writes into the commands, an execution in a later encoder
of its command buffer reads: a render pass's end orders its writes before every later command.

- The floor enables the two extensions where the device reports both features, the Vulkan index
  buffer input mode, the vertex and fragment stages in `supportedIndirectCommandsShaderStages`,
  and a stride and a token offset of the largest record (688 bytes), and keeps the device's limits
  in `floor::IndirectCommandLimits`: `maxIndirectSequenceCount` (`sequences`, the most commands
  of a buffer), `maxIndirectCommandsTokenCount` (`tokens`), and whether
  `supportedIndirectCommandsShaderStages` holds the tessellation control and evaluation stages
  (`tessellation_stages`), which an execution of patch draws of either kind runs: without them a
  buffer of patch draws alone is refused at its making, and one that holds plain or indexed draws
  too at an execution of patches (`TessellationStages`, below). lavapipe and NVIDIA's 620.70.06 list both stages
  (`vulkaninfo`).
- Its records are a Private block in the layout `metal2vulkan::pipeline::IndirectDrawLayout` names:
  a 32-byte header (the capacity, the vertex and fragment slots a command holds, the stride, the
  index address a reset command and a plain draw bind, and the nil buffer's address), then one
  command a stride: an 8-byte word a slot, 4 bytes a vertex slot for its attribute stride in a
  buffer made with `supportDynamicAttributeStride` alone, the index buffer token's 16 bytes, 8 bytes for an
  indexed patch draw's control-point indices' address, 4 bytes for a patch draw's tessellation
  factor scale and its count of control points (`IndirectDrawLayout::patch_word`), whose place the sequence index token names too, the indexed
  draw's 20 bytes and a plain draw's 16 (176 bytes for 7 vertex
  and 7 fragment slots, 560 at most, 688 with strides), and past the last command 8 bytes of each
  for the types of its strips. Every field an execution reads as a token lies before the
  draw, as a command layout's token order asks
  (`VUID-VkIndirectCommandsLayoutCreateInfoEXT-pTokens-11103`), so every kind's command holds the
  8 bytes of the control-point indices' address, read only by indexed patch draws. Every kind
  takes the same records, so an encoding writes one shape whatever buffer it reaches: a plain draw
  writes its 16 bytes at a place of its own past the indexed draw's, an index count of 0 at the
  indexed draw's and a reset command's index token; an indexed draw writes a vertex count of 0 at
  the plain draw's place; so a layout of either kind reads a command of the other as a draw of
  nothing. Either writes a word for each primitive type, 1 for the one it names and 0 for the
  others: the lists' in the 12 bytes that patch draws hold the control-point indices' address
  and the factor scale in, the strips' in its 8 bytes past the last command. A patch draw writes its draw's 16 bytes (the patch count, the instances, the patch
  start and the base instance) where an indexed draw's go, a vertex count of 0 at the plain
  draw's place, and in the index token's 16 bytes the tessellation factors' address and the
  patch indices' (0 for none); an indexed patch draw writes the control-point indices' address
  too. Either writes its count of control points and the factor scale it states, rounded to `half`, or no instances under one
  Metal draws no patch by (0, one that rounds to it, a negative one or a NaN); the CPU's
  `draw_patches` and `draw_indexed_patches`, whose Metal calls state none, write 1.
  `gpu_resource_id` is the header's
  device address, which the consumer writes into an argument buffer's `command_buffer` member; a
  function's `set_vertex_buffer`, with an attribute stride or without, `set_fragment_buffer`,
  `draw_primitives`,
  `draw_indexed_primitives`, `draw_patches`, `draw_indexed_patches`, `reset` and `copy_command` of
  a `render_command` write the command's fields through it, under the identity domains. `size` is the `maxCommandCount`.
- A new buffer's commands are copies of the device's template of reset commands of its layout (up
  to 64 KiB of commands, each drawing nothing with every slot the nil buffer's; 16 layouts kept, the
  least recently used forgotten first), in the upload of the next commit.
  `BlitCommandEncoder::reset_commands_in_buffer` copies the same commands over its range, and
  `optimize_indirect_command_buffer` records nothing.
- `BlitCommandEncoder::copy_indirect_command_buffer`
  (`copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:`) copies the range's
  records over the destination's commands: one `vkCmdCopyBuffer`, so a copied command keeps its
  buffers, its indices and its draw. The two buffers' commands hold the same numbers of vertex and
  of fragment buffer slots, and both strides or neither, those of dispatches the same numbers of
  kernel buffer slots and of threadgroup memory indices, else the copy is `Refusal::CommandSlots`: Metal writes garbled commands
  between buffers of different descriptors. A copy within one buffer onto commands it reads writes
  each command as it stood before the copy, as an M3 Max does
  (`indirect-commands-copied-by-a-blit-up-over-their-source` and its twin down), in a
  `vkCmdCopyBuffer` a run of as many commands as lie between the two ranges' firsts, a barrier
  between each and the next. A function's `render_command::copy_command` copies one command's
  record the same way, and writes nothing where the two buffers' slots differ or either index is
  past its buffer.
- The CPU encodes a command through `IndirectCommandBuffer::indirect_render_command`
  (`indirectRenderCommandAtIndex:`), whose calls write the fields a kernel's do and leave the rest
  of the command as it was; `IndirectCommandBuffer::reset` is `resetWithRange:`. The records are
  Private, so the bytes wait on the device, at most one record a command, and the next commit of
  any command buffer writes them into the records in its upload, ahead of every command buffer
  committed after the call: one `vkCmdUpdateBuffer` for each run of bytes set, at most 64 KiB each.
  A commit that fails as it makes that upload leaves the bytes waiting, for that command buffer's
  commit again or any other's.
  A command named by an execution encoded before the call and committed after it draws what the
  call set, as with Metal's writes. A command buffer that uses the buffer keeps it until it
  commits. What was set of a buffer that nothing keeps by a commit is never written: the bytes its
  records had are the block's, and may be another resource's.
- Commands of a buffer made with `inheritBuffers` draw with the buffers the encoder has bound at the
  execution, each checked as a direct draw's are, and with the strides its binds stated. A buffer
  an encoding binds goes into the command's record, as the bind counts say, and no execution reads
  it. Such an execution takes no token for a buffer slot, so neither `Tokens` nor a slot in a
  parameter block refuses it.
- Each command of a buffer made without `inheritPipelineState`, Metal's default, draws with the
  render pipeline state the CPU set on it (`IndirectRenderCommand::set_render_pipeline_state`), which
  must be made with `supportIndirectCommandBuffers` (else `UnflaggedState`). The states lie beside
  the records, on the CPU, by command, each kept until the command is given another or the CPU
  resets it. An execution draws the range in runs of neighbouring commands of one state, in order:
  the parts of one execution a run, each with that state, which the command buffer keeps until it
  completes, and then the encoder's own state, or none, is set again. Commands that all hold one
  state are one run, recorded as commands that inherit it are. A command with no state ends no run
  and begins none: one with a draw, which Metal requires a state for, draws with its run's. Over a
  range a buffer holds, the count kernel runs once a run, for all of them in one end of the
  rendering. A function's encoding of a command, a function's reset and a
  blit's leave it its state, and a blit's copy carries its source's. `indirect_state_runs` counts
  the runs.
- A function gives a render command a pipeline state too (`render_command::set_render_pipeline_state`),
  by the `gpuResourceID` it reads of an argument buffer, and copies commands of several. Which state a
  command then has its record's word says (`IndirectDrawLayout::state`, `IndirectMeshLayout::state`),
  once the GPU ran the function, and a draw's pipeline is bound before it. So an execution of such
  commands has the submit thread read the words (`crate::later`), or, where one of the commands may be
  an indexed strip that a function encoded or copied, their records whole (below). The call ends the rendering where it
  stands, storing every attachment, copies the words into memory the CPU reads, leaves a place for the
  execution in the command buffer and goes on with the pass behind it. The submit thread, once it sees
  the command buffer's own part so far completed, records the execution there, in runs of neighbours of
  one state as above, and submits the rest. The commands draw in their order, and nothing blocks at a
  call or at the commit. The command buffer stays one: its status, its handlers and its GPU times are
  the whole's, and work of another queue goes on meanwhile, but for one that waits on a fence it
  updates. So it does while a pipeline is made for what the thread records: another thread takes its
  place as the submit thread before the make, and it ends once what it recorded is in the queue's
  list. One thread is out so at a time: where one is, a second queue's make holds up every queue.
  One wait serves every execution of the command buffer until something writes the commands again
  (`Metrics::indirect_state_trips`). The states found are the ones that live whose `gpu_resource_id`
  the program asked for, or that the CPU gave a command; the runtime keeps none alive for it. A
  command whose word names none draws nothing. Commands whose states the CPU alone set take no part
  of this, and their records name none: the words of those set so far are written once an encoder
  first lets a function give the buffer's commands states or copy them, or a blit copies commands to
  or from it, and each state set later is written with its call.
- A command of a buffer made with `supportDynamicAttributeStride` binds a vertex buffer at a stride of
  its own (`IndirectRenderCommand::set_vertex_buffer_with_attribute_stride`, or a function's
  `set_vertex_buffer` with a stride), which a layout of `MTLBufferLayoutStrideDynamic` fetches at. The
  stride lies in the command's record, where the vertex function reads it: a state made with
  `supportIndirectCommandBuffers` that has such a layout is pushed the address of the buffer's header
  (`PushField::CommandStrides`), for its direct draws one of zeros, and commands of several strides are
  one execution.
- A command the CPU encodes draws the primitive type its call names. A command given a barrier
  (`IndirectRenderCommand::set_barrier`, `setBarrier`, which Metal's API validation takes for mesh
  draws alone and plain Metal for any) draws after the encoder's `memory_barrier`. Both lie
  beside the records as the states do, and split an execution into runs as they do, of a buffer whose
  commands inherit the encoder's state too; a buffer of triangles without barriers keeps
  nothing.
- A function's draws name a primitive type too, and which command it gives one only the GPU knows. The
  translator states each type a function names, or that it finds one as it runs
  (`RuntimeFact::EncodedDraw`), and a dispatch or a draw of the function joins those to each buffer its
  encoder declares written (`use_resource`), for every execution encoded after it, whichever command
  buffer or queue that is of. An execution of commands that may each be of one type alone is what it
  is without: a buffer whose functions and whose CPU draw one type runs its commands together. Where a
  command may be of several, by what the CPU gave it and what the functions may have, it is an
  execution, or a multi-draw, of its own under each, in command order, of which its record's word of
  the type is the count: the one of its draw's type draws. The CPU's reset of every command of the
  buffer (`resetWithRange:`) takes the functions' types back, once no command buffer that lets one
  write it is still running. A function's draw of triangles into a buffer nothing gives another type
  keeps nothing.
- An indexed strip restarts at the all-ones index of its own index type, whatever the
  executing encoder's `set_primitive_restart` says, as Metal's do. In Vulkan a
  command's index token binds its buffer with the type the token holds, which names the restart index;
  RADV (Mesa 26.3.2) restarts no strip of a command layout with that token before GFX11, and from
  GFX11 on at the index of the last index buffer bound outside the commands. So an execution of
  indexed strips takes a command layout without that token, on every device, and reads the index
  buffer the runtime binds before it: the block that holds the commands' own indices, each command's
  draw starting at its first index there. Neighbouring strips of 16-bit and of 32-bit indices, or of
  indices in two blocks (or in two 4 GiB parts of one), are runs of their own. The command does not keep its index buffer, as Metal's does
  not: a strip whose indices' block is gone when the execution is encoded draws nothing, where Metal
  defines nothing. Giving an executed command's strip indices in another block before that command
  buffer commits is refused as another primitive type is (`IndirectCommandsKind::StateAfterExecution`).
  The buffer of an indexed strip that a function encoded, or copied, only the command's record names, so
  the CPU reads the records before it records such an execution, as it reads the states functions gave
  (above): it finds each strip's indices by their address among the device's buffers that hold a block
  in use, and binds the one they lie in, at the place where the draw's first index is theirs.
  Neighbours whose indices one binding reads are one run; each strip a function encoded is one of its
  own. An
  execution of indexed lists binds an index buffer first too, once in a command buffer that has bound
  none: from GFX11 on, RADV otherwise lets a list restart where a strip of the command buffer before
  it, in the same submission, did.
- `BlitCommandEncoder::copy_indirect_commands_to_buffer` copies the records of a range of commands
  into a buffer of the program's, and the `CommandRecords` it answers reads them there once the
  command buffer completed: each command's draw, the device addresses of its buffers, its strides,
  its barrier and its own pipeline state, whichever of the CPU, a function and a blit encoded it.
  `RenderPipelineState::is` says whether that state is an object the program holds, and
  `CommandRecord::render_pipeline_state_id` is its number: 0 where the command has none, and beside
  no state that of one that is gone, which a function gave the command.
  Of a buffer of dispatches it reads (`CommandRecords::dispatches`) each command's dispatch, stage-in
  region, threadgroup memory lengths and imageblock size beside its buffers, strides, barrier and
  state (`ComputePipelineState::is`), and a buffer encoded from the reading alone runs alike. The
  lengths and the barrier of dispatches a function encoded are those an execution runs
  every command of the buffer with: the largest length a function or the CPU gave an index, and a
  barrier where a function sets one.
  Metal has no such call. What Metal's calls take as a buffer and an offset is one address, and a
  patch draw's factors' instance stride is not read back: no record holds it.
- A slot no encoding bound, a nil buffer and the index token of a command that reads no index name
  the device's indirect command zeros: one Private block of 64 KiB of zeros, taken with the
  device's first indirect command buffer and kept for its life.
- `Device::new_indirect_command_buffer_in` takes the records' place from the consumer: an offset of
  a Private block of the pool, a multiple of 256. `Device::indirect_command_buffer_size_and_align`
  answers the records' bytes for a descriptor and a count, the same on every device, and refuses
  what the making refuses; a block of that size holds them at offset 0. The buffer is otherwise the
  one `Device::new_indirect_command_buffer` makes in a block of its own. A block of the other class,
  an imported or an exported one is `Refusal::PlacedBlock`, an offset off the alignment
  `Refusal::PlacedAlignment` and a range that leaves the block `Refusal::BufferPastBlock`.
- `RenderCommandEncoder::execute_commands_in_buffer` runs the range in parts, in order, the last
  part the rest: with generated commands, one `vkCmdExecuteGeneratedCommandsEXT` a part, a sequence a command, of the kind
  of draw the encoder's pipeline state draws, with that state and the encoder's render state. A
  state whose vertex function is post-tessellation draws its patch kind (patch draws for a
  control-point index type of none, else indexed patch draws); any other state draws plain and
  indexed draws, and where the buffer holds both kinds, each command is a part of its own, run
  through the plain draws' layout and then the indexed draws', two executions a command, in
  command order (known gaps, below). Each execution takes a push constant token for each slot word the state's
  functions read of a buffer the commands bind themselves, and, for patch draws, for the factors' and the patch indices' addresses (and an
  indexed patch draw's control-point indices') and factor scale, which the state's control stage reads, then,
  for indexed draws of anything but strips, whose index buffer is bound, the index buffer token, then a
  sequence index token and the draw token of the executed kind (a layout of draws that are not
  indexed holds no index buffer token, `VUID-VkIndirectCommandsLayoutCreateInfoEXT-pTokens-11095`). An
  execution of patch draws of either kind draws a patch list, each patch one vertex as a direct `draw_patches`
  draws it, with a state whose vertex function is post-tessellation (a state that is not, with a
  buffer of patch draws alone, is `Refusal::PatchDraw`, as is a post-tessellation state with a
  buffer of no patch draws; a state of a control-point index type with a buffer of patch draws and
  no indexed patch draws is `Refusal::PatchDrawWithIndexType`, and a state of none with a buffer
  of indexed patch draws and no patch draws `Refusal::IndexedPatchDrawWithoutIndexType`, as direct
  draws are). A command of a kind the state does not draw (a patch draw under a state that is not
  post-tessellation, or a plain or indexed draw under one that is), which Metal does not define
  either, is not checked: the execution reads its arguments as its own kind's. Its
  layout and its execution name the tessellation control and evaluation stages beside the vertex
  and fragment ones; it reads no tessellation factor buffer of the encoder's. A
  part is the most commands whose preprocess bytes, as
  `vkGetGeneratedCommandsMemoryRequirementsEXT` answers for them with the inherited pipeline, stay
  at or under 2 MiB, one rule on every device (known gaps, below): the device is asked from one
  command up, doubling while the answer stays at or under the bound, then again at fewer, in
  proportion to the last answer, until it is. Before each part the execution pushes the part's
  first command, which the vertex function adds to the sequence index. The device keeps 64 command
  layouts, one per shape of tokens, and 256 execution shapes, each with its part, one per state,
  pipeline the execution binds (the depth clip and triangle fill modes choose the state's
  pipeline, and so does a texture buffer held as words, its words twin's), layout, kind of draw
  and capacity.
- A command whose fragment function reads a colour of the pass (`[[color(n)]]`, [Attachment reads](FLOOR.md#attachment-reads))
  reads what every command before it left, as Metal orders the read. Where the device orders it
  (through a tile image, or in place through an input attachment where
  `floor::Capabilities::raster_order` holds), such commands are one execution, as any others are.
  Else each is a draw of its own, an execution of one command, and before it the encoder records
  what it records before a direct draw that reads the colour: a barrier or a copy. They share one
  preprocess region (known gaps, below).
- `execute_commands_in_buffer_with_range` reads the range (`MTLIndirectCommandBufferExecutionRange`)
  where a buffer holds it when the command runs, the one form for every range the GPU reads,
  location 0 included: the rendering ends, the device's count kernel (the translator's
  `OwnKernel::ExecutionCounts`, made at its first use and counted in `pipelines_created`) runs one
  workgroup a part (in dispatches of at most `maxComputeWorkGroupCount` parts), reads the range and
  writes each part's count into the command buffer's ring, one global barrier follows, and the
  rendering begins again, loading what it stored. The parts run from command 0, each through the
  range's last command (its `sequenceCountAddress`), none past it and none wholly before its
  location; in the part that holds the location, the vertex
  function returns before its body for each command before it. A range past the buffer's
  commands is clamped to them. A range the CPU gives (`execute_commands_in_buffer`) runs no
  kernel.
- A state made with `supportIndirectCommandBuffers` pulls every vertex attribute its vertex function
  reads, at its layout's stride from the descriptor, so a command binds no vertex buffer of its
  own. A layout of `MTLBufferLayoutStrideDynamic` reads the low 32 bits of the stride its direct
  draw's bind set, pushed at the draw, so every stride reads as an Apple M3 Max read it
  (`vertex-stride-pulled`: strides 0, 1, 2, 4, 6, 8 and 12, and `MTLAttributeStrideStatic`, whose
  2^32 - 1 reads the element at the bind offset and zeros past it, where Metal's API validation
  stops the draw); a plain bind binds 0. Its vertex function tests its command against the execution's range (a
  post-tessellation vertex function at each vertex it evaluates); a direct draw of the state tests
  it against a range of every command.
- A command's buffer slots are not bounds-checked: an execution pushes their bounds as 2^31 - 1
  bytes before the address and `u32::MAX` bytes after it. An access through one past the buffer's
  end reaches the memory there, as an access through a pointer loaded from memory does. An access
  at a negative offset that stays inside the buffer reads the buffer's own bytes.
- After an execution the push bytes and the index buffer are undefined, as Vulkan leaves them, and
  the next draw pushes and binds its own; the pipeline and the vertex buffers stay bound.
- Each execution takes a preprocess region when it is recorded, an idle one of the device's pool
  (the last to go idle of the size one made then would have, else the smallest that holds it, at
  most twice over) or one made then, its parts' preprocess one after another, each sized by
  `vkGetGeneratedCommandsMemoryRequirementsEXT` with the inherited pipeline at its part, and
  gives it back when its command buffer completes. Its sizes are those of a token per slot word
  (known gaps, below): on the 2080 a part of 64 commands of four slot words takes 69,888 bytes,
  1,092 a command, and 17 tokens take about 592 bytes a command at 1,024 commands or more. The
  pool keeps at most 64 MiB of idle regions,
  the oldest freed past that, and the block-maker thread frees each idle region by the idle rule
  of idle allocations, 250 ms and 1,024 events, or once the device is quiet: at rest the pool
  holds nothing.
  `Metrics::preprocess_regions_remade` counts the regions made within a second after one was freed
  past the bound. Nothing waits and no execution is refused for the pool's sake; a region whose
  allocation fails for want of memory has the pool's idle memory freed and is made once more, as an
  allocation of the pool is ([Memory blocks and buffers](MEMORY.md)). The gauges
  `indirect_command_buffers`, `preprocess_used_bytes` and `preprocess_idle_bytes` count them, each
  zero once the device is dropped.
- Of `VK_KHR_maintenance5` they use one structure, `VkBufferUsageFlags2CreateInfoKHR`, for
  the preprocess buffers' `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`.

## Draws over the records

A device that does not list both extensions runs an execution as multi-draws over the same
records where it reports `multiDrawIndirect` and `drawIndirectCount`, which creation then enables
([Indirect draws](FLOOR.md#indirect-draws); `floor::INDIRECT_DRAWS`, `floor::IndirectCommandForm`). The floor's
`shaderDrawParameters` and `drawIndirectFirstInstance` are the form's other two. The records, their encoding by a kernel, a
render function or the CPU, their resets, copies and places, the pipeline states kept beside them
and the count kernel are the same in both forms.

- Each part of an execution is one `vkCmdDrawIndirect`, or one `vkCmdDrawIndirectCount` over a
  range a buffer holds, whose arguments are the commands' own in their records, a stride apart: no
  layout, no preprocess region and no further copy of a command. A part is as many commands as
  `maxDrawIndirectCount` takes. A buffer of plain and indexed draws runs each command as two
  multi-draws of one draw, in command order, as generated commands do.
  `Metrics::indirect_record_draws` counts the multi-draws.
- A multi-draw changes no push constant and no index buffer between its draws. So the functions of a
  state made with `supportIndirectCommandBuffers` are lowered on such a device to read what a
  command states in its record (the translator's `VariantKey::indirect_records`): the vertex function
  finds its command by `DrawIndex` past the part's first command and loads its own slots' addresses
  from the record, the fragment function loads its own from the command the vertex function passes
  it, and a tessellation's control stage loads the factors' and the indices' addresses and the
  factor scale and count. An indexed
  command draws as many vertices as it has indices, with no index buffer, and the vertex function
  loads each index from the buffer the record names and adds the base vertex. Commands of indexed
  strips, whose index buffer the execution binds in either form, are `vkCmdDrawIndexedIndirect` or
  `vkCmdDrawIndexedIndirectCount` over the same arguments, as no other draw restarts.
- A direct draw of such a state runs the same functions, over a record of zeros, or for patches one
  the draw writes that holds its own addresses and count and a factor scale of 1.
- The two forms differ in what they take. This one takes no token, so
  `maxIndirectCommandsTokenCount` refuses no execution (`Tokens`), and a command's fragment slot may
  lie in a parameter block (`DrawInput`), since its function reads the record in its place; its
  device needs no `supportedIndirectCommandsShaderStages` for patch draws (`TessellationStages`),
  nor `maxIndirectSequenceCount` for a buffer's commands (`Capacity`). Every
  other refusal below is both forms'.

## Dispatches

A buffer whose `commandTypes` are `MTLIndirectCommandTypeConcurrentDispatch`,
`MTLIndirectCommandTypeConcurrentDispatchThreads` or both holds dispatches, which the CPU encodes
through `IndirectCommandBuffer::indirect_compute_command` (`indirectComputeCommandAtIndex:`) and a
kernel through the `compute_command` of the buffer's resource ID, and which a compute encoder
executes. Each command is one `vkCmdDispatchIndirect` over its record, after a push
of the record's address, on every device: no extension, and no kernel beside the program's.

- A command's record is `metal2vulkan::pipeline::IndirectDispatchLayout`: behind the header a
  buffer of draws has, a word a kernel buffer slot, then the dispatch's workgroup counts and its
  region, both in the tiles a kernel runs in that does not observe its threadgroups and in
  threadgroups of the command's own size, its stage-in region, and a threadgroup memory length for
  each index below `maxKernelThreadgroupMemoryBindCount` (496 bytes at most). The kernel of
  a state made with `supportIndirectCommandBuffers` is lowered a second time, at the state's making,
  to read its buffers' addresses and its regions there (the translator's
  `LoweringInputs::indirect_records`); an encoder's own dispatches of the state run the first.
- What the kernel's `VkPipeline` is made for lies beside the records, on the CPU, by command, as a
  draw's pipeline state does: the state, the threads per threadgroup, whether the grid ends in a
  partial threadgroup, the threadgroup memory lengths, the imageblock's size, the strides and the
  barrier. An execution binds a pipeline once for each run of neighbours alike in these
  (`indirect_state_runs`). A blit's reset and copy carry them in the command buffer's order, so an
  execution behind either runs what the command then is.
- The commands of an execution may run at once, as Metal's may. A command with a barrier
  (`IndirectComputeCommand::set_barrier`) runs after the encoder's `memory_barrier`, and nothing else
  puts a barrier between two commands. The execution as a whole waits in a serial encoder as one
  dispatch does that reaches memory through addresses, and its records' reads as arguments wait for
  whatever wrote them, a blit's reset or copy in an earlier encoder too.
- A command never encoded, reset, or of a count of 0 along an axis runs nothing.
- A command's record names its pipeline state by the state's `gpuResourceID`
  (`IndirectDispatchLayout::state`), which the CPU's `set_compute_pipeline_state` writes and a
  kernel's too (`compute_command::set_compute_pipeline_state`), from a `compute_pipeline_state` it
  reads of an argument buffer. An execution whose commands may be of several states runs them once
  under each, as it does for several sizes (below), and the range kernel leaves each run the counts
  of the commands whose record names its state. Those are the states the CPU set of the range's
  commands, those of the commands a kernel may have copied over them and, where a kernel that sets a
  state may have written them, each live state whose `gpu_resource_id` the program has asked for, or
  gave it. The program may ask between the call that executes the commands and the commit, so such an
  execution is recorded by the commit, as one of a command first encoded behind its call is (below).
  Where it asked for many, each command runs once instead, under the state its record names, read
  once the GPU has run the kernel (Known gaps of indirect command buffers).
- A command whose record names a state that is gone runs nothing (Metal leaves it undefined), and
  `CommandRecords::dispatches` answers its number with no state
  (`DispatchRecord::compute_pipeline_state_id`; 0 where none was ever set). Where a kernel may have
  set the states and one alone lives, an execution compares the records' numbers, by the same kernel
  in one run, only if the program may hold the ID of another: a state it asked for is gone, or it
  was granted numbers. The GPU then takes 2 to 2.5 us more on an RX 7900 XTX and a Radeon 780M and 4
  on an RTX 2080 for an execution of one command, which takes 7 to 20, and 2 to 7 more for one of
  1,024, which takes 113 to 316. Else every command with a dispatch runs under the one state, a
  command no call gave a state among them, which Metal leaves undefined too.
- A command first encoded behind the call that executes it, and before that command buffer's commit,
  runs as it is at the commit, as Metal runs it, and so does every other command of that call's range,
  whatever changed of it (`crate::deferred`). Its pipeline is not known at the call, so an execution
  over a range that holds a command with no dispatch, or with no state where its buffer's commands
  set their own, is recorded by the commit, into a `VkCommandBuffer` of its own between that of the
  commands before the call and that of those after it (`Metrics::indirect_deferred_executions`).
  Commands that inherit the encoder's buffers run there with what it had bound at the call, whatever
  it binds behind it. A
  copy over the buffer's commands in the same command buffer records it ahead of the copy. What the
  call would have refused of a command given since (a threadgroup of more threads than the kernel
  takes, no pipeline state where the commands inherit it, a known gap below) drops that execution
  alone, whole: every other command of the command buffer runs, the commit succeeds, and
  `CommandBuffer::take_refused_executions` answers the error the call would have
  (`Metrics::indirect_refused_executions`, `Metrics::indirect_unsupported_executions`). A failure of
  the driver or of memory still fails the commit, which can be made again. An execution whose every
  command holds a dispatch at the call is recorded there.
- Which commands a kernel encodes, and how, only the GPU knows, and a dispatch's threadgroup size,
  threadgroup memory and barrier belong to its `VkPipeline` or to the command stream. So the
  translator states of a kernel each threadgroup size it names as a constant, each length of
  threadgroup memory, and whether it sets a barrier (`RuntimeFact::EncodedDispatch` and the two
  beside it), and a dispatch of that kernel gives them to every indirect command buffer its encoder
  declares written (`use_resource` with `ResourceUsage::WRITE`), for each execution encoded after it
  of any command buffer or queue. An execution whose state observes its threadgroups then runs its
  commands once for each size its buffer was given: where there are several, the range
  kernel leaves each run the counts of the commands whose record holds its size, and no counts of
  the others. Threadgroup memory is of the largest length an index was given. A buffer given one
  size, and every buffer under a kernel that does not observe its threadgroups, runs its commands
  once and with no range kernel. The commands wait for each other where a function that was given
  the buffer sets a barrier, each command for those before it, and nowhere else.
- A threadgroup size that a kernel finds as it runs, such as one it reads from a buffer, no module
  states: the command's record alone holds it. So does a threadgroup memory length so found, or one
  given at an index so found. An execution whose state observes its threadgroups, or takes such
  memory, then runs the commands of the sizes that are named where it is called, as above, and
  leaves the rest: the command buffer copies the records, and the submit thread reads them once the
  GPU has run that part, and records each other command once, under a pipeline made for its size and
  its lengths (`Metrics::indirect_state_trips`; `crate::deferred`, `crate::later`). A command whose
  threadgroups hold more threads than the state's `maxTotalThreadsPerThreadgroup` runs nothing, as
  Metal defines none. Where a function that was given the buffer sets a barrier, or the CPU set one
  behind the range's first command, the commands have an order, and all of them wait. A kernel's
  pipelines for such sizes count among the 64 it keeps, the least recently used going first.
- A dispatch that would give a buffer a new size is refused (`StateAfterExecution`) where an
  execution of the buffer encoded without that size may run behind the dispatch: one of another
  command buffer not yet committed; one committed that waits for an event's value which neither the
  host has set nor any command buffer that can run signals, or that lies behind such a one, or behind
  an enqueued one not yet committed, in its queue; and one of the dispatch's own queue whose command
  buffer took its place there behind the dispatch's. How far the GPU is makes no difference: an
  execution that can run with what is committed runs first, on whichever queue.
  `IndirectCommandBuffer::reset` of every command
  takes the sizes back once no command buffer that lets a function write the buffer runs.
- Over a range a buffer holds (`execute_commands_in_buffer_with_range`), the device's range kernel
  (`OwnKernel::RangeDispatches`), one workgroup a command of the buffer, reads the range and each
  command's counts, and writes them, or none for a command outside it, into blocks of the command
  buffer's ring, which the dispatches read in the records' stead. The records keep theirs, so
  another execution of the buffer, over another range or in flight, runs its own commands. A block
  holds at most 5,458 commands (64 KiB), and a buffer of more takes several.
- 1,000 commands of one kernel of 64 threads take 107 us of GPU time on an RX 7900 XTX, 79 us on an
  RTX 5080 Laptop and 552 us on an Iris Xe, where 1,000 direct dispatches of it take 32, 59 and 413 us
  (medians of 41, a standalone program of the two forms' Vulkan calls).

## Mesh draw commands

A buffer whose `commandTypes` are `MTLIndirectCommandTypeDrawMeshThreadgroups`,
`MTLIndirectCommandTypeDrawMeshThreads` or both holds mesh draws, which the CPU encodes through
`IndirectCommandBuffer::indirect_render_command`, or a function through `render_command`, and a
render encoder executes, on every device with the mesh stages (`VK_EXT_mesh_shader`), whichever form its other draws take.

- A command's record is `metal2vulkan::pipeline::IndirectMeshLayout`: behind the header a buffer of
  draws has, the object and the mesh function's threadgroup sizes, a word a buffer slot of the
  object, the mesh and the fragment function, and the draw's group counts, for a state with an object
  function and for one without (872 bytes at most, and 8 a command past the last one).
- A mesh render pipeline state made with `supportIndirectCommandBuffers` has one set of functions,
  which read their buffers' addresses and threadgroup sizes in a record. An encoder's own draw of the
  state writes them such a record into the command buffer's ring, 76 bytes a draw, where a state
  made without the flag takes the counts alone there, 12 bytes, and the sizes as push bytes.
- An execution draws each command as a draw of its own, in the commands' order: a push of its
  record's address, then one `vkCmdDrawMeshTasksIndirectEXT` of the counts in the record. So a
  command's fragments are ordered after the earlier commands', and nothing else is, as Metal's: a
  command with a barrier (`IndirectRenderCommand::set_barrier`) is drawn after the encoder's
  `memory_barrier`.
- The state, the threads per threadgroup and the object threadgroup memory lengths lie beside the
  records, on the CPU, by command, as a draw's state does, and are checked at an execution, once for
  each run of neighbours alike in them (`indirect_state_runs`), as a direct draw's are.
- A function's draw writes the record the CPU's does, whichever commands the buffer holds of the
  CPU's: its draw, its threads per threadgroup and its object, mesh and fragment buffers. What an
  execution asks of the state goes to each buffer of mesh draws its encoder declares written
  (`useResource:usage:`), as a kernel's dispatches do: the threadgroup sizes the function names, each
  checked as a direct draw's is, and its object threadgroup memory lengths, of which every command
  takes the longest of each index.
- Over a range a buffer holds, the range kernel of the dispatches (above) writes each command's
  counts ahead of the draws, which read those: the rendering ends once for it.

## Known gaps of indirect command buffers

- A device that lists `VK_EXT_device_generated_commands` and `VK_KHR_maintenance5` and falls short of
  what an execution needs of them (a feature of either, the Vulkan index buffer token's input mode,
  the vertex and fragment stages, or a stride and a token offset of 688 bytes) refuses every indirect
  command buffer (`Extension`), where a device without them draws over the records.
- On a device that draws over the records (Draws over the records, above), and on no other, an
  indexed command draws without an index buffer, so its vertex function runs once for each
  index: no result is shared by the triangles that name one vertex. An indexed mesh takes about
  twice the GPU time of the same draws made directly: on an Iris Xe (ANV, Mesa 26.2.6) four commands
  of 6,144 indices each over a grid of 1,089 vertices take 27 us, where direct draws with a state
  not made for indirect command buffers take 13 us. An execution there costs about 6 us of GPU time
  beside its draws: 16 commands of a quad take 15 us against 9 us, and 1,024 take 76 us against 69
  us.
- On such a device a function of a state made with `supportIndirectCommandBuffers` loads each buffer
  address it reads from its command's record, in the fragment function too, where another draw
  pushes them, and the state's direct draws load theirs from a record of zeros first. Its content
  keeps no record in the cache directory, so a later process finds each function's lowering there
  by its own key.
- A buffer whose `commandTypes` holds both `MTLIndirectCommandTypeDraw` and
  `MTLIndirectCommandTypeDrawIndexed`, executed with a render pipeline state without tessellation,
  costs two executions a command, where Metal runs one execution for the whole range: an
  `executeCommandsInBuffer:withRange:` over 16 such commands took 175,549 user-space CPU
  instructions to encode, about 5,500 an execution, against 9,335 over 16 commands of a buffer of
  indexed draws alone, about 19 times as many (release build, RX 7900 XTX, medians of 3 runs of
  `every_device_counts_an_execution_s_instructions`). No other buffer pays it: a buffer of one draw
  type, and patch draws of either type with a post-tessellation state, run one execution a part.
  Serving both kinds costs every execution a little, a buffer of one kind included: over 16
  commands of indexed draws 9,335 instructions against 9,113 in a build without buffers of two
  kinds on the XTX (2.4% more), and 10,700 against 10,588 on an RTX 3090 (1.1%); over 1 command
  13,575 against 13,362 (1.6%) and 26,149 against 25,931 (0.8%), in the same runs.
  Such a buffer runs each command as a part of its own through each kind's layout, the plain
  draws' then the indexed draws': two `vkCmdExecuteGeneratedCommandsEXT` a command, each with the
  command pushed before it and its own preprocess in the execution's region, of which only the
  command's own kind draws (the other reads a count of 0). A command layout takes one draw token
  (`VUID-VkIndirectCommandsLayoutCreateInfoEXT-pTokens-11100`), and two executions over the whole
  range would draw every plain command before every indexed one. So such an execution of N
  commands also pays 2N execute calls' GPU time (about 28 us a call on an RTX 3090 and 4.0 on an RX
  7900 XTX, below). Its two shapes (each kind's, of one command) are kept among the device's 256,
  and its region, like every execution's, belongs to the command buffer that records it and goes
  back to the device's pool when that completes.
- An execution of N commands whose fragment function reads a colour of the pass costs, where the
  device does not order that read, what N direct draws of the state do between them, where Metal
  runs one execution: N executions or multi-draws, and N - 1 by-region barriers inside the rendering
  (in place through an input attachment, or through the feedback loop in a pass of one layer and one
  sample), or N - 1 ends of the rendering, each with a barrier (through the loop in any other pass)
  or a copy of the attachment (with neither). Over a range a buffer holds, N is the commands of the
  buffer, whatever the range: only the GPU reads it, so the barriers or copies are recorded for the
  commands outside it too. Commands whose function reads no colour pay none of this.
- An execution over a range a buffer holds runs its parts from command 0: each part wholly before
  the range's location runs no command but costs its execution (below), and the part that holds
  the location runs its commands before it, at most a part's less one, each costing its vertex
  work and drawing nothing.
- An execution over a range a buffer holds ends the rendering for its count kernel and begins it
  again: one more dispatch, one barrier, and the attachments stored and loaded. With the probe's
  form of the split, Apple's rendering sample's frame (11 such executions) took 1,003.4 us of GPU
  time against 931.8 without it on an RTX 2080, and 617.0 against 588.5 on a Radeon RX 7900 XTX
  (medians of 9). On an RTX 3090 (NVIDIA's 620.70.06) the splits and the parts at the bound cost
  164.0 us of the light frame's GPU time together (below): it took 1,862.8 us against 1,698.8 at one
  part an execution with each part's count written as the command buffer records and no split (a
  probe, medians of 9 turns at P0); timestamps around each split put it at 12.7 us. Running the
  count kernels instead ahead of each render encoder's rendering, in a Vulkan command buffer of
  their own before the rendering's (a form measured and not taken), made the light frame slower on
  the 3090: 1,793.2 and 1,880.5 us against 1,686.8 and 1,703.3, and the same draws direct, which run
  no execution, took 1,088.5 and 1,122.3 us against 1,070.1 and 1,070.1, so a command buffer
  boundary ahead of each of the frame's 6 render encoders' renderings added 18.4 to 52.2 us a frame
  (the two builds alternated, each pair at one clock state, medians of 9 turns). No form adds a
  command buffer boundary per render encoder. Such an execution while a visibility result's query
  counts the draws (after a draw under a `Boolean` or `Counting` mode) ends that query before its
  count kernel, and the mode counts its draws in the next (`Metrics::visibility_queries_split`).
- A kernel that encodes a command naming a nil buffer (a vertex or fragment buffer, an indexed
  draw's indices, a patch draw's factors or control-point indices) writes the nil buffer's address
  in its place, so the execution reads its 64 KiB of zeros rather than address 0. A read 64 KiB or
  more past that buffer reads past its zeros, and a write through it lands in them.
- A state made with `supportIndirectCommandBuffers` pays one 8-byte load a vertex on its direct
  draws too: its vertex function reads the execution range.
- A mesh render pipeline state made with `supportIndirectCommandBuffers` pays CPU work on an
  encoder's own draws too, each of which writes a record (Mesh draw commands, above): 3,492
  user-space instructions a draw against 3,352 without an object function, and 3,996 against 3,802
  with one (4.1 and 5.1% more); from an indirect buffer 3,560 against 3,379, and 4,102 against
  3,865 (5.4 and 6.1%). What it buys is one set of functions and one pipeline for the state's draws
  and commands, compiled once. A state made without the flag pays 12 instructions a mesh draw for
  there being a second kind of state (3,364 against 3,352, 0.4%). An execution takes 3,370 a
  command without an object function and 3,754 with one, the command's own encoding not counted. (A
  release build on a Radeon 780M, medians of 18 runs, against a build without mesh draw commands.)
- An execution over a range a buffer holds takes a preprocess region for the buffer's whole
  capacity, whatever the range, held until the command buffer completes: 17 tokens take about 592
  bytes a command on NVIDIA's driver (an RTX 2080) and 776 on RADV (a Radeon 780M), at 1,024
  commands or more.
- Every execution runs in parts of at most 2 MiB of preprocess bytes, on every device: half of about
  4 MiB, past which one execution did not draw where it was measured on RADV, a driver bug, and
  since a wrong guess loses the guest's device, the bound keeps that margin. On a Radeon RX 7900 XTX
  (Mesa 26.2.6) an execution of N commands whose generated commands pass about 4 MiB (296 bytes a
  command, 14,170 commands) drew only its first N - 14,170 commands, or none; on a Radeon 780M (Mesa
  26.2.6) one execution of 8,162 commands of 17 tokens (about 6.3 MB) lost the device. Mesa 26.3.1's
  source chains the generated commands into further command buffers by the count of sequences alone
  (65,536), not by their bytes. NVIDIA's driver draws one execution of a buffer's whole capacity
  right, so there each part past the first is paid for the other driver's limit, about 10.5 us of
  GPU time a part: Apple's rendering sample's frame (45,024 commands of 17 tokens in 11 executions,
  each run through its range's last command) took 2,598.9 us in 182 parts, 1,648.8 in 91, 1,175.6 in
  46, 907.2 in 16 and 870.5 in 11 (one part an execution), against 391.4 drawn directly (an RTX 2080
  on NVIDIA's 620.70.06, medians of 9). On the XTX a part costs about 2.4 us. The frame's parts at
  the bound took 931.8 us on the 2080 and 588.5 on the XTX. A part runs its execution whatever its
  count: on an RTX 3090 a part with count 0 (wholly past its range's last command) costs about 10
  us. There the light frame's 11 executions take 17 parts at the bound, 6 of them with count 0,
  which timestamps around each put at 62.7 us together (a probe).
- On NVIDIA's driver an execution costs GPU time beyond the draws it runs, each
  `vkCmdExecuteGeneratedCommandsEXT` call most of all, measured on one card, an RTX 3090 (NVIDIA's
  620.70.06), against a Radeon RX 7900 XTX (RADV, Mesa 26.2.6).
  - A guest's frame of this shape at a held camera pose took 3.446 ms of GPU time with its
    executions against 3.034 ms with the same draws direct on the 3090, 13.6% over, and 4.305 ms
    against 4.372 on the XTX, 1.5% under.
  - The light frame, a timing test's at its heaviest scale: 11 executions over ranges a buffer holds
    in 6 render passes, of buffers of 8,162, 785 and 289 commands, 2,132 commands in range, each
    command an indexed strip of 2,260 quads over a 32 by 16 pixel cell that binds 7 vertex and 7
    fragment buffers, 5 and 4, or 4 and none (17, 12 or 7 tokens). It took 1,868.8 us of GPU time
    against 1,105.9 with the same draws direct on the 3090, 69.0% over (every turn at P0, the SM at
    1,950 MHz), and 719.7 against 558.4 on the XTX, 28.9% over (every turn at about 3,000 MHz):
    medians of 9 alternated turns of two frames in flight, each pair at one clock state, both arms'
    targets equal to the CPU's texel for texel.
  - The 3090's 735.5 us over direct in that frame (a probe, medians of 9 turns, each pair at one
    clock state): about 300 us (41%) is each execute's own preprocessing inside the rendering: the
    same draws in 22 execute calls took 311.2 us more than in 11, about 28 us a call, and with each
    part preprocessed apart (`vkCmdPreprocessGeneratedCommandsEXT`) its executes took 294.9 us less
    while its preprocesses took 218.1. The splits and the parts at the bound take 164.0 us (22%),
    the commands' 17, 12 or 7 tokens against 7 for every command take 63.7 (9%), and the remaining
    about 190 us (26%) is per-draw cost inside the executes, which no piece measured isolates.
    Sizing each part by the buffer's capacity rather than its range costs 8.0 us. The same probe on
    the XTX (medians of the 2 to 7 of its 9 pairs at one clock state): about 4.0 us a call, about 80
    for the splits and the parts at the bound, and 40.3 for the tokens.
  - Explicit preprocessing gains on NVIDIA and loses on RADV: with each part preprocessed apart, in
    a rendering ended for it, the light frame took 1,896.7 us against 1,909.8 on the 3090 and 808.1
    against 745.1 on the XTX (5 and 3 of 9 pairs at one clock state), each with timestamps around
    each piece, so it is not the runtime's form.
- Commands that set their own pipeline state, or that the CPU gave several primitive types
  or, of indexed strips, index types or index buffers in several blocks, cost one execution a run
  of neighbouring commands alike in them, where Metal runs one for the range. A range whose every command sets another state than the
  one before it is an execution a command, each with the per-call cost above: about 28 us of GPU
  time a call on the RTX 3090 and about 4.0 us on the RX 7900 XTX (the probe's, of executions of the
  light frame under one state). Vulkan draws commands of several states in one execution through an
  indirect execution set of graphics pipelines, which of the drivers here NVIDIA's alone offers
  (`supportedIndirectCommandsShaderStagesPipelineBinding`), so the runtime has this one form.
- An execution of N commands that may each be of T primitive types is N times T executions of one
  command, where Metal runs one for the range: T is the types that the functions which may write the
  buffer name, and the one the CPU gave the command, at most 5, and all 5 where a function finds the
  type as it runs. Of a buffer of plain and indexed draws each under a list type is two, one a kind.
  Over a range a buffer holds, N is the commands of the buffer, whatever the range. On an RTX 2080
  each of the N times T takes 12,900 to 13,400 user-space CPU instructions with generated commands
  and 7,900 to 9,000 as a draw over the records: some 27 and 18 million for 1,000 commands of 2
  types, where 1,000 of one type take one execution's, 28,000 and 6,200. The GPU's part of 1,024
  commands is 24.3 ms with generated commands for 2 types and 49.0 for 5, where one type takes 0.06,
  and over the records 0.70 and 1.27 ms, where one type takes 0.02 (release build, medians of 3 runs
  of `every_device_measures_commands_of_several_types`). A program that keeps the commands of each
  type in a buffer of its own pays none of it, nor does one whose functions name one type.
- The states, primitive types, index types and index blocks of strips and barriers an
  execution draws with are the ones its commands have as it is encoded. Metal's rule is another: a
  command changed after the call that executes it, and before the commit, runs as it is when the GPU
  reaches it (the conformance cases `indirect-commands-changed-before-the-commit` and
  `indirect-dispatches-changed-before-the-commit`). The runtime builds that for dispatches where a
  command of the call's range held none (Dispatches, above), and for nothing else: what a command
  that held one is given cannot be seen coming, so every execution would have to be left for the
  commit, and every program that executes commands would pay for it: an execution of dispatches
  takes twice the CPU instructions there and more GPU time (its cost is below), and one of
  draws would split its render pass too. It refuses the
  change instead, so that no command runs as it was: a command that a command buffer executes, copies
  or copies over takes no other of these until that command buffer is dropped, or committed and waiting
  for nothing the program has not done yet (`IndirectCommandsKind::StateAfterExecution`): an event's
  value that neither the host has set nor a command buffer that can run signals, before the execution,
  or a command buffer ahead of it in its queue that waits so or is enqueued and not committed. The host
  that changes a command behind the commit and then sets the value the command buffer waits for, which
  Metal defines, meets that refusal (the conformance cases
  `indirect-commands-changed-behind-the-commit`, `indirect-dispatches-changed-behind-the-commit` and
  `indirect-commands-changed-together-behind-the-commit`). The state a command has, set again, is
  taken. A changed count, buffer, offset or attribute stride, and a reset, are read as the GPU reaches
  them. So a program that goes on past the refusal of a new state, and gave the command new buffers
  too, runs the state the command had with the buffers it holds as the GPU gets there, where Metal
  runs the new state with them. Two command buffers of which one copies commands and
  the other executes the copies are taken to run in the order they were encoded in.
- A function that copies render commands (`render_command::copy_command`) leaves out what no record
  holds of them: the pipeline state itself, the primitive type and the barrier the CPU set. The runtime
  takes those from the buffers the function's encoder declares (`useResource:usage:`): the ones it
  declares written may then hold any command of the ones it declares. Copies of commands of several
  pipeline states between them, the ones copied over included, have the state their records' words name
  (above), and copies of an indexed strip read the indices their records name (below); where one of the
  commands has a barrier, every command that
  may be a copy waits for the ones before it. An encoder that declares no buffer of draws written is
  refused the function (`UndeclaredCommands`) while an indirect command buffer lives in its queue's
  program ([`Device::for_program`](DEVICE.md#what-the-consumer-implements)) whose commands hold any of these.
- An execution of commands that may be indexed strips a function encoded or copied
  (`render_command::draw_indexed_primitives` of a strip, or of a primitive type the function finds as it
  runs; `render_command::copy_command`) parts its pass and waits for the GPU once, as one whose states
  a function chose does (below), where Metal draws on. Vulkan names the index that restarts a strip by
  the type of the index buffer bound, and RADV (Mesa 26.3.2) takes that from the last
  `vkCmdBindIndexBuffer` alone (above), so the runtime binds each strip's own once it knows it. A strip
  whose indices lie in no buffer in use draws nothing.
- A function that gives a command a primitive type no function before it could, while another command
  buffer that may run after it executes or copies the buffer's commands (one not yet committed, or
  held as a dispatch's new size says, below), is refused where its encoder declares or calls it
  (`StateAfterExecution`): that execution was encoded without the type. A type the buffer was given
  before is taken.
- A function whose draws name another type than triangles must have its buffer declared
  (`UndeclaredCommands`), as a kernel that encodes dispatches must, below. Where the encoder declares one buffer and the function
  writes another, which Metal does not allow, a command of a type that other was never given draws as
  the type it was given.
- A generated command's fragment buffer slots reach the fragment function through the push bytes
  alone, so each needs its word in the state's push window, `W` bytes (256, or 128 on a device whose
  `maxPushConstantsSize` is 128), which the vertex and fragment functions and all their other fields
  share: an execution whose fragment function has the word of a slot the commands bind in its parameter
  block is refused (`IndirectCommandsKind::DrawInput`), as that function does not know which command
  draws it. A vertex function does, so it reads the words its window does not hold in its command's
  record, and an execution takes every one of Metal's 31 vertex slots: two loads of the buffer's
  header and one a slot read so, each vertex. The translator places the vertex function's fields
  from byte 0 to byte `W - 8` (the last 8 bytes are kept for the fragment function's parameter block
  address), in a fixed order:
  1. its parameter block's address (8 bytes), where any of its fields spill;
  2. any other leading address (8 bytes, so each costs one slot word);
  3. the execution range's address (8 bytes), then the command's sequence word and its part's
     first command (4 bytes each), then any other leading word (4 bytes each);
  4. its buffer slots' words, in slot order (8 bytes each);
  5. its other fields, including, for each slot it reads at an offset that is not a
     translation-time constant or by a load made where the program did not run it, that slot's
     bounds and the zero range's address (8 bytes each), of a state with a layout whose stride
     is set per bind, the address its command's strides are found by, and where slot words spill,
     the address they are found by (8 bytes each);
  6. 24 bytes of gap and a 4-byte tail word, or its last bounds field as the tail.
  From the first field that does not fit, its fields sit in its parameter block. So a vertex
  function with no other leading address pushes 25 slot words ((248 - 16 - 28) / 8, rounded down)
  only where it pushes nothing past them but one 4-byte word or one bounds field. Anything more
  makes it spill, the block address joins, and it pushes 24: a slot read at a variable offset adds
  its bounds and the zero range's address after the slot words, so 25 no longer fit. The fragment
  function's fields run from where the vertex function's end to byte `W`, in the same order and with
  the same tail, except that a lone field of 8 bytes or less takes no tail. From code: a fragment
  function whose only field is one slot word fits beside a vertex function of 24 or 25 words. Its
  room past one slot is not measured.
- On a device whose push window is 128 bytes (its `maxPushConstantsSize` is 128), the vertex
  function's fields end by byte 120, so it pushes 9 slot words ((120 - 16 - 28) / 8,
  rounded down) where it pushes nothing past them but one 4-byte word or one bounds
  field, and 8 where its fields spill, against 25 and 24 at 256 bytes (from code: the translator's
  `lower::push` test `an_indirect_draw_s_vertex_function_pushes_25_or_9_slot_words`), and reads the
  rest in the record. A fragment
  function whose only field is one slot word fits beside a vertex function of 8 or 9 words. No lab
  card reports under
  256: this form runs on each device with its translator told of 128 bytes (the runtime's tests'
  `push_window_128`). The token count binds first only on lavapipe in a
  window of 256 bytes (13 slot words, below).
- Each slot word a command holds is a push constant token of its own, on every device, where a run
  of words at consecutive offsets could share one: on NVIDIA's driver (620.70.06, an RTX 2080) a
  24-byte push constant token in an execution of 96 commands or more carried command 31's bytes in
  every later command, and three 8-byte tokens of the same bytes carried each command's own (a
  standalone program, which draws right either way on RADV and lavapipe). The cost:
  - A command takes at most `maxIndirectCommandsTokenCount` less 3 slot words, refused past that
    (`IndirectCommandsKind::Tokens`). That binds before the push bytes only on lavapipe in a window
    of 256 bytes, at 13. On NVIDIA's driver (29) and RADV (125), and in a window of 128 bytes on
    every device, the push bytes above run out first.
  - That program's part of 64 commands of three vertex words and one fragment word takes 69,888
    preprocess bytes on the 2080, against 57,600 with the vertex words in one token (21% more);
    567,808 against 557,568 on lavapipe; and 19,712 either way on the XTX.
  - The execute call's user-space instructions and the command buffer's GPU time, against one
    token for each run of words, are not measured in an optimised build.
  - NVIDIA's driver has no right form to compare against.
- On Mesa's CPU device (lavapipe, Mesa 26.2.6) the size
  `vkGetGeneratedCommandsMemoryRequirementsEXT` reports for a draw layout is quadratic in the
  command count and wraps at 2^32 (8,519,680 bytes at 16,384 commands of four buffers), a driver
  bug. The part search asks from one command up, doubling, so it asks at no count the wrap
  reaches, and the parts are small: 64 commands of four buffers take 557,568 bytes (8,712 a
  command; 134,750,208 bytes at 1,024 commands).
- A device that offers neither generated commands nor both features of the draws over the records
  refuses an indirect command buffer (`Gap::IndirectCommandBuffers`,
  `IndirectCommandsKind::Extension`).
- Refused by `Gap::IndirectCommandBuffers`, naming its `IndirectCommandsKind`: no command type,
  or dispatches beside any other type, which Metal's header forbids (`CommandTypes`, which names the
  descriptor's types), draws and mesh draws in one buffer, which Metal takes (`DrawsAndMeshDraws`:
  the commands of a buffer have one record layout, and draws and mesh draws have each their own),
  mesh draws on a device without the mesh stages (`MeshStages`), patch draws of
  either kind on a device
  whose `supportedIndirectCommandsShaderStages` lacks the tessellation control or evaluation stage,
  or, as draws over the records, on KosmicKrisp, by the driver-bug row
  `floor::DriverBug::IndirectPatchInstances`: its indirect draws of patches run some of a later
  instance's patches on an earlier one's control points (Mesa 26.3.1, on an Apple M3 Max)
  (`TessellationStages`: a buffer of patch draws alone at its making, one of other draws too at an
  execution of patches), more than 31 buffers of a stage (`BindCount`), a count past
  `maxIndirectSequenceCount` (`Capacity`), an execution with a state made without `supportIndirectCommandBuffers`, or
  such a state set on a command (`UnflaggedState`), one whose slots take more tokens than `maxIndirectCommandsTokenCount`
  (`Tokens`, which only lavapipe's 16 reach before the push bytes run out, in a window of 256
  bytes), and one whose functions
  read what a command cannot carry: a fragment slot the command holds or a patch draw's address outside
  the push bytes (above), a fixed-function vertex binding, or a
  vertex layout that must draw from base instance 0 (`DrawInput`).
- Commands draw with the executing encoder's render states, their pipeline state apart, whatever the
  descriptor's other `inherit*` properties say. Not built: a function's
  `set_imageblock_width_and_height` of a dispatch, whose size a command's record does not hold and
  which would run the commands once more for each size a function names, and compute commands encoded by a vertex or fragment function: that is the
  translator's refusal (`Unsupported{GpuEncodedIndirectCommands, NotImplemented}`), as every other operation of a
  command is. No program is known to use either; one that does opens this again.
- A function's `set_barrier` of a render command is one no record holds, so each command of a buffer
  that a function with one may write draws after the one before it, whichever the function gave it to,
  until the CPU resets them all: a program that sets one runs its commands one behind the other here,
  where Metal waits at the commands that have one. An execution of N commands a function encoded is N,
  each behind a `memory_barrier`; the two commands of the conformance case
  `kernel-commands-mesh-draws`, of which one has a barrier, are two.
- An execution of commands a kernel may have given a pipeline state runs them once under each live
  state whose `gpu_resource_id` the program asked for, where those are at most 16 or the commands
  times the states at most 128: N commands and S such states are N times S dispatches, all but N of
  them of no workgroups, behind one dispatch of the range kernel, where Metal runs N. Of more, it
  waits for the command buffer's own part before it, as an execution of render commands does
  (below), and runs each command once, under the state its record's word names. A second execution
  of the commands with no write of them between waits for nothing. Both bounds are one for every
  device: on an RTX 2080, an RX 7900 XTX, a Radeon 780M and an Iris Xe, no execution measured past them (1 to
  1,024 commands, 24 to 1,000 states) took longer from its call to its end than it had under every
  state; 1,024 commands of 1,000 states took 3 to 6 ms, for 157 to 1,088 before. What they leave is
  the time of executions within them: 1,024 commands of 16 states take 8.8 to 9.2 ms on the RTX 2080,
  3.3 to 4.2 on the two Radeons, and would take 1.6 and 1.9 to 2.6 behind the wait, which with 4
  states loses on both Radeons, and on the RTX 2080 gains from 8 states on. Where another
  state that the runtime records at the call (below)
  holds, they run once under each of the states asked for by the call, however many.
- An execution of render commands whose states a function chose (above), or of which one may be an
  indexed strip a function encoded or copied, waits for the command
  buffer's own part before it, where Metal draws on: the GPU idles from that part's end until the
  CPU has recorded and submitted the rest, once for all executions that no write of their commands
  parts, and the pass is a rendering before it, one for it and one behind it. As every execution of
  indirect commands does, it makes the command buffer one that may read and write memory it names
  nowhere (`CommandBuffer::writes_unbound`): what is released from its commit on is freed once it has
  retired, and a synchronize of a Managed buffer it names copies. A visibility result
  that counts across them is summed from each, up to two dispatches of the sum kernel more for an
  execution. The other form, each command run under each state, costs the GPU more where they are
  many: 1,024 commands of 8 states take 3.9 ms on an RX 7900 XTX, 4.1 on a Radeon 780M and 6.7 on an
  Iris Xe as draws over the records, 0.05 to 0.1 where the CPU knows the states (a standalone
  program of the two forms' Vulkan calls, medians of 21). A set of graphics pipelines the commands
  index (`VkIndirectExecutionSetEXT`) is one that, of the drivers here, NVIDIA's and lavapipe alone
  offer.
- Such an execution is refused at its call (`ChosenStates`), with why its pass cannot be parted there: a
  draw of the pass read an attachment through a texture, in a layout the pass moved it to or from a copy
  that lies in the part before (`AttachmentRead`). Metal takes it. On a device without the attachment
  feedback loop a fragment function that reads a colour at its own pixel reads the pass's input
  attachment, which moves nothing, and on every device a depth or stencil attachment that no draw of
  the pass writes is read where it lies: such a pass is parted. So is one with an attachment drawn
  through another image, a texture of two planes or a linear plane beside another attachment: the
  image goes from part to part, and the planes take it once, as the pass ends.
- A command of such an execution to which the function gave a state the pass does not take, of other
  attachment formats or another sample count, has the whole execution refused as it is recorded, which
  `CommandBuffer::take_refused_executions` answers; the rest of the pass draws. Metal leaves such a
  command undefined and draws the others.
- An execution of commands to which a kernel gave a threadgroup size, or a threadgroup memory length
  their kernel takes, that it found as it ran waits for the command buffer's part before it, for the
  CPU to read the records, and records and submits the commands of such sizes behind it. Metal waits
  for nothing: the GPU reads the sizes itself. The runtime makes the pipelines of sizes it has not
  met there too, and other queues go on meanwhile. The wait is once for all executions that no write
  of the commands parts, but once for each while a texture over a buffer in an image of its own, or a
  heap placement whose bytes another shares, lives on the device. What the device lacks for a command
  of such a size, more threads or more threadgroup memory than it runs, refuses the commands left with
  it, which `CommandBuffer::take_refused_executions` answers.
- An execution of a buffer given N sizes runs each of its commands N times,
  N - 1 of them with no workgroups, behind one dispatch of the range kernel, where Metal runs each
  once. Of several sizes, those past the state's `maxTotalThreadsPerThreadgroup` are left out: Metal
  defines no command of such a size under that state.
- A kernel's `compute_command::copy_command` copies the command's record, its dispatch and the buffers
  of the slots both commands hold. Which command it copies only the GPU knows, so at the kernel's
  dispatch every buffer of dispatches its encoder declares written takes what the commands of all
  the encoder declares hold beside their records: the threadgroup sizes, the memory lengths, a
  barrier and the pipeline states. None of them, the commands copied over among them, may have a
  kernel buffer's stride, an imageblock size other than 1 by 1 or more workgroups than the device
  dispatches: an execution of the copies, and their copy into a buffer, are refused otherwise
  (`CommandCopies`). An execution of commands that may be of S states runs each S times, as above.
  Commands that inherit the encoder's state take
  none. From the dispatch to its commit the CPU changes no command of those buffers
  (`StateAfterExecution`). Where the encoder does not declare a buffer the kernel copies from, which
  Metal does not allow, a command of a size no other holds runs nothing.
- A kernel that encodes or copies dispatches must have its buffer declared: its dispatch by an encoder that
  declares no buffer of dispatches written is refused (`UndeclaredCommands`), one a residency set
  alone makes resident included, since the runtime has no residency set. Where the encoder declares
  one buffer and the kernel writes another, which Metal does not allow, a command whose size that
  other was never given runs nothing.
- A command of a dispatch carries no texture and no sampler, so an execution of commands that bind
  their own buffers refuses a state whose kernel has such an argument (`DispatchInput`); commands that
  inherit the encoder's buffers read its textures and samplers too.
- A command of more workgroups along an axis than `maxComputeWorkGroupCount` is refused at its
  execution (`DispatchCounts`), where the encoder's own dispatch of the grid is cut into several.
- A command that held a dispatch at the call that executes it, as every other of the range did, and
  is given another pipeline state, threadgroup size, threadgroup memory length or imageblock
  size between that call and the command buffer's commit is
  refused (`StateAfterExecution`), as a draw's state or type is, where Metal runs the command as it is
  when the GPU reaches it (the conformance case `indirect-dispatches-changed-in-a-whole-range`): the
  execution was recorded with the pipeline the command had. Its counts,
  where the grid then ends in a partial threadgroup or in none as it did, its buffers and a reset are
  read as the GPU reaches it. A command's first dispatch behind the call is refused so too
  where a function may have encoded some of them, and while a
  texture over a buffer in an image of its own, or a heap placement whose bytes another shares, lives
  on the device: the runtime records those executions at the call.
- An execution over a range that holds a command with no dispatch costs the split of its command
  buffer, whether or not the program encodes that command before the commit. In a release build, of
  three dispatches: 104,480 instructions of the CPU in place of 53,099 and 15 microseconds more of
  the GPU on an RTX 2080, and 89,351 in place of 45,948 and 3 microseconds more on an RX 7900 XTX. A
  program that executes the range it encoded pays none of it.
- With `supportIndirectCommandBuffers` Metal answers nil for a render, mesh or compute pipeline state
  whose linked functions read a direct texture or sampler argument, which no command can carry; the
  runtime makes the state (`command-pipelines-direct-arguments` and
  `command-pipelines-linked-arguments`, which record Metal's answer on an M3 Max). No program that
  ran on Metal can hold such a state.
- A kernel's `set_kernel_buffer` with an attribute stride other than the pipeline's own is the
  translator's refusal.
- An encoder whose functions copy render commands (`render_command::copy_command`) and that declares
  a buffer of mesh draws written (`useResource:usage:`) is refused as `CommandCopies`: no record holds
  a mesh draw's object threadgroup memory.
- An execution of mesh draws a function may have encoded is refused as `EncodedSizes` where the
  function finds a threadgroup size as it runs and the device's mesh stages run fewer threads than
  Metal's largest, or finds a length of the object threadgroup memory its state takes.
- A mesh draw command whose object threadgroups are more than one draw of the device launches
  (`maxTaskWorkGroupCount`, `maxTaskWorkGroupTotalCount`) is refused at its execution
  (`Limit::ObjectThreadgroups`), where an encoder's own draw runs them in pieces: its counts lie in
  its record, which one draw reads. A function's counts the runtime does not read: Vulkan leaves such
  a draw of one undefined.
- A mesh render pipeline state made with `supportIndirectCommandBuffers` of a function the consumer
  compiled draws no command (`UnflaggedState`): such a function reads no record.
