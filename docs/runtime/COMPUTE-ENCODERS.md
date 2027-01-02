# Compute encoders

- `CommandBuffer::compute_command_encoder(DispatchType)` is `computeCommandEncoderWithDispatchType:`.
  While it is open, the encoder holds the command buffer's recording: another encoder, an encode
  call and `commit` are refused (`Refusal::EncoderOpen`). Handlers, `enqueue` and
  `present_drawable` are taken, as Metal takes them: an Apple M3 Max on macOS 27.0.1, plain and
  under Metal's debug layer, took a scheduled and a completed handler and the three
  `presentDrawable:` calls with a blit, a compute or a render encoder open, and an `enqueue` with a
  blit encoder open, and each command buffer completed with no error. There a second encoder,
  `encodeSignalEvent:value:` and `encodeWaitForEvent:value:` end the program. `end_encoding`, or
  dropping the encoder, gives the recording back.
- `set_texture` (128 slots, `Refusal::TextureArgumentIndex` past them;
  `Refusal::TextureWithoutIndex` for a texture reached through its views alone, which has no
  index a slot could push) and `set_sampler_state` (16 slots, `Refusal::SamplerArgumentIndex`)
  bind as Metal's calls do; a dispatch whose kernel uses a texture slot whose texture lacks the
  usage the kernel's access there asks is `Refusal::TextureUsageAtSlot` ([Textures](TEXTURES.md#textures): Texture slots
  and usage); `use_resource` takes a
  texture as it takes a buffer. A dispatch pushes, for each texture and sampler slot its kernel
  reads, the bound object's `gpuResourceID` (0 for none), whose index names its elements of set
  1; for a texture slot an integer write saturates through, the channel widths of the bound
  texture's format (`metal::format::integer_channels_word`); and for each constexpr sampler it
  samples through, the index the consumer gave it at the state's creation. Nothing is written
  into set 1 at bind or dispatch time, and every texture stays in its home layout.
- `set_visible_function_table` (`setVisibleFunctionTable:atBufferIndex:`; the range call is a
  loop of it) binds a table's words at a buffer index, through the buffer path: the dispatch
  pushes their address, and the command buffer keeps them until it retires. `None` unbinds the
  slot, which then reads the nil buffer's zeros, a null table.
- `set_buffer`, `set_bytes` and `set_buffer_offset` take the 31 indices of Metal's table and, past
  them, those of a kernel of OpenCL mode (`open_cl_mode_enabled`), whose arguments sit 3 past their
  own index however many there are: 1,027 indices in all (`Refusal::BufferIndex` past them). A
  binding past index 30 is kept in a list beside the table and dropped with it; the next dispatch
  finds its hazards, its keeping and its parameters again, as after any change of the table. Such a
  slot is reached at its address, on a device that binds kernel buffers too. A command of an
  indirect command buffer holds 31 buffers at most, so none binds such a slot. Test:
  `tests::opencl_arguments`.
- `set_stage_in_region` (`setStageInRegion:`) sets the region a kernel's `[[grid_origin]]` and
  `[[grid_size]]` read at each later dispatch, and `set_stage_in_region_with_indirect_buffer`
  (`setStageInRegionWithIndirectBuffer:indirectBufferOffset:`) names the buffer the GPU reads it
  from as each runs. A kernel reads either at a pushed address: the first dispatch that reads a
  region set by value writes its 24 bytes into the ring. A buffer named so is read by every later
  dispatch of the encoder, as `use_resource` declares it, so one that writes it is ordered before
  those behind it. On an encoder that set none it is all zeros,
  as Metal's is (the recordings of `stage-in-region-unset` and `stage-in-region-reads`, Apple M3
  Max): an attribute takes the thread's own element. A kernel's `[[stage_in]]` attributes, under its descriptor's
  `stageInputDescriptor`, are fetched in the shader from the buffer bound at each layout's
  `bufferIndex`, at its pushed address, for every step function a kernel may use (`Constant`,
  `ThreadPositionInGridX` and `Y`, and their `Indexed` forms, whose indices are read from the
  buffer at `indexBufferIndex`). A thread-position step's element is the region's origin plus the
  thread's position over the step rate, clamped to the region's last element, so a thread past
  the region, whose fetch Metal leaves undefined, reads that element (the Metal recordings of
  `stage-in-region-clamps`, Apple M3 Max). An indexed step's element is the region's origin plus
  the index its index buffer holds at that clamped quotient, as an Apple M3 Max read it at step
  rates 1, 2 and 3. Each fetch keeps its reach check: an
  element past the first 2^32 bytes from its bind offset reads zero.
  A layout of `MTLBufferLayoutStrideDynamic` fetches at the stride its buffer was bound with:
  `set_buffer_with_attribute_stride` (`setBuffer:offset:attributeStride:atIndex:`; the range
  call is a loop of it), `set_buffer_offset_with_attribute_stride` and
  `set_bytes_with_attribute_stride` keep the stride's low 32 bits with the binding, pushed at
  each later dispatch, so `MTLAttributeStrideStatic` reads the element at the bind offset and
  zeros past it, as an Apple M3 Max read it (`attribute-stride-*`). A plain bind of the slot
  (`set_buffer`, `set_buffer_offset`, `set_bytes`) binds a stride of 0 and clears an earlier
  one: Metal documents no answer for it, and an Apple M3 Max on macOS 27.0.1 read 0.
- A kernel whose private memory passes the translator's 16 KiB floor (its arrays a thread
  indexes at run time and the frames of its call stack: Metal holds such a kernel's thread memory
  itself) keeps it in the runtime's
  device memory, the private arena (`RuntimeFact::PrivateArena`): one slot of the kernel's bytes,
  rounded up to 16, for each invocation of the dispatch, at the address the dispatch pushes
  (`PushField::PrivateArenaAddress`), its invocation's slot at its index in the Vulkan dispatch.
  The arena is one Private block of the pool, never zeroed (Metal's private memory is undefined
  until the thread writes it). The device keeps the last block it took while a command buffer
  keeps it, and a dispatch that needs no more takes it again; one that needs more takes a block of
  its need rounded up to a power of two. A dispatch's slots take at most a sixteenth of the
  device's largest device-local heap, within its longest block, or one threadgroup's slots where
  those are more: a dispatch past that runs as several, each of as many whole threadgroups as the
  budget holds, its region carrying its first threadgroup, as a count past
  `maxComputeWorkGroupCount` does. Each piece is ordered after the commands before it by a
  barrier, but the first in a block the dispatch took new, which nothing reached before; a
  dispatch of a kernel without an arena takes no such barrier. Those barriers leave the dispatch
  in the hazard sets, so a later dispatch that depends on it takes its barrier as after any other.
  `Metrics::private_arena_dispatches`, `private_arena_pieces` and `private_arena_blocks` count
  them, and `private_arena_allocations` the takes that allocated. An indirect dispatch of such a kernel,
  or a command of an indirect command buffer, whose counts the GPU alone reads, is one piece of as many workgroups as 256 MiB of slots hold,
  within that budget: the kernel reads the counts at the address the dispatch pushes
  (`PushField::GroupCountsAddress`), and workgroup `w` of `D` runs threadgroups `w`, `w + D` and on,
  each with its threadgroup memory at zero and its thread-local variables at their initializers.
  The 256 MiB bounds the memory a dispatch takes before any count is known, the same on every
  device. A larger grid runs in more rounds, and their time against a longer block is not measured.
  The rounds are a loop around the whole kernel, so they are in a `VkPipeline` of their own
  (`SpecKey::CountedGroups`), and a direct dispatch's has none. Known gap: the first indirect
  dispatch of such a kernel at a threadgroup size makes that second pipeline, and the thread that
  encodes it waits as long as the driver's compile of the kernel takes (`first_use_own_waits`),
  unless the consumer called `ComputePipelineState::prepare_dispatch` with the indirect dispatch
  before. Metal compiles it with the state. The commands of an indirect command buffer always run
  in rounds, on their state's content for commands, whose pipeline at a declared threadgroup size
  the state's `finish_pipeline` makes with its own.
- The program-scope constants of a function of any stage, where they are 4 KiB or more together,
  those that hold the addresses of others which the function loads, with the others, and
  a constant that one pointer may name where it may also hold an address loaded from memory, are not
  in its module: the pipeline content holds them once
  (`StageModule::constant_data`), in memory of the parameter ring's type, written at the first
  dispatch or draw that reads them, which the GPU reads in place at the address each dispatch and
  draw pushes (`PushField::ConstantDataAddress`). Data of up to 64 KiB takes a chunk of the ring,
  and longer data a block of its own; the content gives it back when it goes. A load outside the
  data reads zero, but through a pointer that may hold a loaded address, which is read as it is.
  The 4 KiB is a fixed bound, the same on every device. A kernel of a million threads that each
  read a table 32 times, every read at an index the one before gave, ran with its table in the
  module and in the pipeline's memory, 16 tables a size, caches off:

  | Table | Card | GPU time with the pipeline's table, against the module's | The driver's compile with the table in the module |
  |---|---|---|---|
  | 1 KiB | Iris Xe | 1.26 to 1.27 | 18 ms |
  | | RTX 2080 | 0.18 to 0.19 | 6 ms |
  | | Radeon 780M | 1.02 | 5 to 6 ms |
  | | RX 7900 XTX | 1.03 | 8 to 13 ms |
  | 2 KiB | Iris Xe | 1.03 to 1.06 | 30 to 31 ms |
  | | RTX 2080 | 0.22 to 0.23 | 7 ms |
  | | Radeon 780M | 0.99 to 1.00 | 16 ms |
  | | RX 7900 XTX | 1.00 to 1.01 | 32 to 37 ms |
  | 4 KiB | Iris Xe | 0.79 to 0.84 | 71 to 73 ms |
  | | RTX 2080 | 0.12 to 0.14 | 7 ms |
  | | Radeon 780M | 0.99 to 1.01 | 56 ms |
  | | RX 7900 XTX | 1.00 to 1.02 | 59 to 125 ms |
  | 8 KiB | Iris Xe | 0.70 | 234 to 242 ms |
  | | RTX 2080 | 0.07 | 7 ms |
  | | Radeon 780M | 0.98 to 0.99 | 214 to 215 ms |
  | | RX 7900 XTX | 0.99 | 272 to 481 ms |
  | 16 KiB | Iris Xe | 0.93 to 0.97 | 1,019 to 1,085 ms |
  | | RTX 2080 | 0.05 | 8 ms |
  | | Radeon 780M | 1.00 | 867 to 877 ms |
  | | RX 7900 XTX | 1.00 to 1.01 | 1,627 to 2,004 ms |

  Each GPU figure is the geometric mean over 8 tables, of two runs; each compile the middle of 8.
  Other work ran on the CPU beside the RX 7900 XTX's rows, so its compiles are upper readings.
  Single tables of 4 KiB and more spread from 0.54 to 1.13 on the Iris Xe. Known gap: below 4 KiB
  the table stays in the module, where the RTX 2080 reads it 4 to 7 times slower than the
  pipeline's, since the Iris Xe is 26 to 27% slower with the pipeline's at 1 KiB.

  Each such table in the module ends on a 16-byte boundary, its last element again up to it, at most
  15 bytes. NVIDIA's compiler (615.71.09, an RTX 5080 Laptop GPU) lays a module's constant arrays
  end to end and fetches four words side by side from 16-byte boundaries alone, so that behind a
  table of 165 words a kernel read each row of four one word low. An RTX 3090 reads them right, on
  that driver and on 620.85.02. Three words more on a table of 165 cost a kernel nothing that shows,
  a million threads that each read it 64 times, every read at an index the one before gave: as the
  mean of 48 pipelines a side, GPU time with them against without is 1.00 on the RTX 5080, 1.00 on
  the RX 7900 XTX and 1.01 on the Iris Xe, and 1.00, 1.00 and 0.98 where each read also takes a row
  of four words from a second table. On the Iris Xe the 48 pipelines of either side run from 12 to
  24 ms, by where the driver puts the table.
- `use_heap` is `useHeap:`, for the block a heap's memory is: the command buffer keeps the block
  until it retires, as it keeps a used buffer's block, so a heap given back while the work runs
  stays valid under it. It declares no access (Metal states no retention for it; keeping is the
  safe reading). It is a first use of each texture of the heap placed over another resource's
  bytes and not yet moved from undefined ([Textures](TEXTURES.md#textures)), which a kernel may reach next through an
  address: those move there. It is a declared read of each texture over a buffer of the heap that
  takes copies of the buffer's bytes ([Textures](TEXTURES.md#textures)).
- A dispatch of a kernel that writes no memory (the translator's `PipelineInterface::writes_memory`:
  no store to a buffer or through a device address, no texture write and no atomic update, in the
  kernel or any function it calls) records nothing, binds nothing and reads no indirect buffer,
  once its threadgroup size is checked: it has no effect a program can observe.
  `Metrics::dispatches_without_effects` counts them. Its GPU time and its command buffer's are
  then shorter than Metal's.
- Each dispatch records at once. What it touches is its pipeline's bound buffer and texture
  slots, with the access the translator states for each (a texture's sample and read are reads),
  the `use_resource` declarations, and an indirect dispatch's arguments buffer (a read). The
  hazard sets (resources read and resources written since the last barrier) are kept by resource,
  a buffer or a texture being one resource, whatever its tracking mode. Two resources placed in one
  heap (`Device::new_heap_buffer`, `Device::new_heap_texture`) conflict where the bytes they are
  placed at meet, taken out to whole 256 bytes, so a write through one orders every later use of
  another over any of its bytes. Metal tracks a heap's resources as one ("tracking is done at the
  granularity of the heap", `MTLHeap.h`'s `hazardTrackingMode`); two that share no byte see no
  difference, and a kernel that reaches one through an address alone conflicts with every write
  (below). The sets hold the bytes of 32 accesses of heap resources since the last barrier; past
  them every resource of a heap conflicts with the heap's others. Buffers in no heap whose
  bytes meet order each other: each has an id of its own, and an access through either depends on
  what was done through the other, so two buffers that share no byte stay apart though a third
  covers both. The bytes are those shaders reach, by block and offset. A buffer is looked up once,
  as a compute encoder first binds or declares it: it then keeps the ids of the live buffers over
  its bytes that one used before it, so of any two the one used later knows the other, whichever
  was made first, and one no dispatch uses is never looked up. A heap stands there as one buffer
  over all its bytes, from the first use of a buffer of it: a buffer in no heap over some of them
  and every resource of the heap order each other. The sets are a table indexed by
  a small resource id with a generation counter, so clearing them is one increment. They carry
  across the encoders of a command buffer until a barrier. A dispatch after one of the same
  pipeline, slots and declarations that finds them as that one's marks left them walks none of its
  resources: its accesses are marked already, and one that writes a slot or a declared resource
  depends on that write.
- A `Serial` encoder places one global memory barrier before a dispatch that reads or writes a
  resource in the written set, or writes one in the read set. A pipeline that reads through an
  address outside its slots conflicts with any write, before it or after it until a barrier; one
  that writes so conflicts with everything and owes a barrier before the next dispatch. Every resource takes part whatever its
  tracking mode: serial dispatch is serial order in Metal. A `Concurrent` encoder places barriers
  only at `memory_barrier`, and begins with one where anything was read or written since the last.
- An encoder that wrote anything owes one barrier at its end. The next command records it, or the
  segment's own end barrier pays it, so a command buffer of one writing encoder has one barrier.
- A barrier within a segment orders dispatches after dispatches: compute shader writes before it,
  compute shader reads (uniform reads among them) and writes after it, and indirect argument reads
  only where the dispatch after it is indirect. An indirect dispatch whose arguments buffer, or
  a buffer over its bytes or another resource of its heap, was written, or after a write through an
  address outside every resource, that no barrier since has ordered before indirect argument reads gets one that does, in
  either kind of encoder. So does one after a barrier owed to every write before it (a
  `memory_barrier`, an encoder's end) that a direct dispatch paid, whatever buffer the write
  named: a memory imported twice is two to the runtime. A write of anything else orders no indirect
  dispatch after it. The
  other commands a segment records that touch memory, blit copies, order themselves against everything
  before and after them; the barrier at a segment's end takes every command and the host.
- A dispatch whose kernel reaches a buffer bound where its address, its `gpuAddress` plus the
  offset, is not a multiple of the kernel argument's alignment (`air.arg_type_align_size`, at
  most 16) is refused (`Refusal::BufferOffsetAlignment`) before anything is recorded, as Metal's
  API validation refuses the bind offset. Plain Metal runs such a dispatch at addresses of its
  own; [Accepted differences](../ACCEPTED-DIFFERENCES.md) says which. A function kernel's argument of 8- or 16-byte
  alignment bound at a multiple of 4 is not refused: plain Metal reaches each element at its own
  address there, and the dispatch runs the state's variant that holds those buffers to 4
  (`LoweringInputs::word_bound_buffers`), lowered at its first such dispatch and kept in the
  device's map of contents under the state's key with the mask of those slots, and by the state
  among the last two it took. On a device that binds a kernel's
  buffers, an argument of alignment 4 that the kernel reads or writes through a `float4 *` is held
  to the 16 those accesses state, each one access of 16 bytes
  (`LoweringInputs::stated_alignments`), and one bound off a multiple of 16 runs that variant too.
  The variant
  holds a buffer a 64-bit atomic may reach to 8, and refuses it off a multiple of 8. A kernel the
  consumer compiled has no variant and refuses such a bind. A draw takes such a bind of its
  vertex or fragment function the same way (render encoders).
- Parameters: fields in the push window, `[0, W)`, are pushed, `W` the device's
  `maxPushConstantsSize` up to 256 bytes (`DeviceProfile::push_window`: 256 on every lab device,
  128 on a device that reports Vulkan's least): the dispatch region and up to 24 buffer addresses
  below the kernel's tail at 256 bytes, 8 at 128 ([docs/API.md section 5](../API.md#5-the-interface)), each
  kernel pushing only the bytes it reads.
  Fields past the window go to a 16-byte aligned block in the parameter ring, whose address is a
  field in the window. A kernel whose buffers' bounds do not all fit beside its addresses rings one:
  one of 12 buffers pushes all of its fields, and one of 24 or 30 pushes 22 addresses beside the
  block's. `Counters::metrics`' `ring_writes` counts each block and each `set_bytes` copy. A
  dispatch after one of the same pipeline and argument tables fills only its grid's region, its
  stage-in region's address and its private arena's again, and takes the block the last one wrote
  unless one of those is in it. One before which only a bound buffer's offset moved fills them all,
  and looks at that buffer's alignment, at every bound buffer's where several moved, and at nothing
  else bound, unless a variant of the kernel holds a buffer at an offset the kernel's own module
  does not take.
  `set_bytes` copies its bytes into the ring at the call, as Metal copies them. The ring is 2 MiB
  blocks of the floor's ring memory type (device-local, host-visible, coherent), split into 64 KiB
  chunks that a command buffer takes as it records and gives back when it retires; a block is made
  when no chunk is free and kept for the device's life. Each chunk starts at a multiple of 16 (of
  the device's buffer base alignment where that is larger) in the device address space, wherever
  Vulkan places the block's address: Vulkan places it only at a multiple of its memory requirements'
  alignment and its usages' offset alignments, which may be 4, and a block placed off 16 holds one
  chunk fewer.
- The command buffer keeps each pipeline state, buffer, texture and sampler state an encoder
  sets, binds, declares or copies, once, until it retires, as Metal's command buffer retains each
  object once, so their memory and their elements of set 1 stay theirs while work may read them.
  The first use of an object in a command buffer takes its one reference; a later bind of it, and
  every binding slot that holds it, borrows that one and changes no count. The completion thread
  releases them as the command buffer retires, and the lists keep their capacity for the queue's
  next command buffer.
