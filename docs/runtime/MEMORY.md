# Memory blocks and buffers

Memory comes in blocks the consumer takes and places buffers in, as a placement heap's buffers sit
in its memory.

- `Device::take_block(class, len)` gives a block of `MemoryClass::Private` (device-local, no host
  mapping) or `MemoryClass::Shared` (host-visible and host-cached, host-coherent too where the
  device has such a type, mapped for the block's life; Shared memory's coherence below) memory, as
  a `Block`: rt's own handle, with no Metal counterpart, which derefs to
  the block's `BlockInfo` (its number, class, length, device address and, for Shared, its host
  address, and the allocation it is a range of with its offset there). One `VkBuffer` spans each
  of the pool's allocations, with every buffer usage and a device address; a block is a range of
  it. Nothing in a block is exportable.
- `Device::take_buffer_block(class, len)` gives a block as `take_block` does, of which the consumer
  says that it places buffers alone in it, Managed buffers' device copies among them, and no heap
  (`BlockInfo::buffers_only`). Textures over those buffers are made as over any buffer. A heap in
  such a block, that is a `HeapRange` that names it, for a heap's texture, texture buffer or buffer,
  is refused on every device (`Refusal::BuffersOnlyBlock`), so a wrong word shows on every device
  and not on some. The word costs nothing and changes nothing but on the drivers of the driver-bug
  row `floor::DriverBug::AliasCompression` (NVIDIA's, from 580): there, where the device's
  host-visible device memory is of the Private type's heap, as it is where the host reaches the
  card's whole memory (resizable BAR), a Private block taken with it is of that host-visible type,
  whose memory the driver never compresses, and the pool keeps those blocks' allocations apart, with
  a unit made ahead and a reserve of their own, freed by the same rules. No optimal image takes that
  type: on an RTX 5080 Laptop GPU the 21 kinds of optimal image asked list the first two memory
  types alone, so a block a heap may lie in stays in the Private type.
  `Device::keeps_buffer_blocks_apart` answers whether the device does so. Where it is false the word
  changes no memory, so a consumer that pools blocks needs no pool apart for buffers there. [Known
  gaps of memory blocks](MEMORY-GAPS.md) says what the word is for. A consumer that knows what a block will hold says
  it; the runtime's own buffers are in such blocks too.
- A block is a range of one of the device's allocations of its class: the length asked rounded up
  to 64 KiB (to `bufferImageGranularity` where that is larger), at an offset that is a multiple of
  that length rounded up to a power of two, up to 2 MiB. A take is the first free range of the
  class's allocations that fits it, in the order the allocations were made: under the pool's lock, with no Vulkan call and no call to the
  consumer's hook (`Metrics::takes_from_free_ranges`). A long allocation, which a take longer than
  16 MiB made for itself, serves only later takes of exactly its length:
  `Metrics::shared_long_reuses` and `private_long_reuses` count them, and
  `Gauges::shared_long_reused_bytes` and `private_long_reused_bytes` the bytes of long allocations
  that hold such a block. Before reserving a new allocation the take checks again for a stop
  and returns `Error::Quiesced` if the pool stopped. A texture block can still use a matching
  allocation returned since the first search, or a unit the block-maker just made. Where no
  range fits and the block-maker thread is making a unit of the class, or makes it next, a take of
  up to 16 MiB waits for the rest of that make and lands in it
  (`Metrics::take_unit_waits`). Else the take starts an allocation made in the call, of
  `MemoryClass::block_len` (16 MiB of either class) or the block's length where that is longer, up
  to the device's `maxMemoryAllocationSize` and `maxBufferSize` (`Limit::BlockLen` past them). Its
  rest serves later takes.
- Every allocation of the pool, and so every block and the first buffer of a block, has a device
  address that is a multiple of 16: Metal's offset rule for a device buffer (the offset aligned to
  the data type's size, at most 16) asks such a base, and the translator's accesses take it.
  Vulkan places a buffer's address only at a multiple of the largest of its memory requirements'
  alignment and its usages' minimum offset alignments, none of which has a lower bound of 16, and a
  block's images sit beside its buffers in the same allocation, so no offset in it serves both. An
  allocation the device places off 16 is freed and none of its blocks goes out: a take that made
  it returns `Limit::AllocationAddress`, and one made ahead of need (in `Device::new` or on the
  block-maker thread) is not kept, so the next take that no free range fits makes its own.
- `Device::new` makes one allocation of each class before it returns, and one more on a device that
  keeps the blocks for buffers alone apart (above), a class of their own in what follows. After that
  the block-maker thread makes a class's next allocation of 16 MiB, off every caller's path, while
  the class holds no wholly free unit (an allocation of 16 MiB that no block holds), and at no other
  time. It makes none while as many units hold a block as when it made the last one that the idle
  rule (below) freed before any take landed in it: a program that gives a unit back and takes one
  again, seconds apart, has none made and none freed for it. When the program then takes more than
  those units hold, that take makes the next unit on its own thread, and the thread makes ahead
  again. So a take of up to 16 MiB lands in memory made ahead once the block-maker thread has made it,
  and the trade is that a small take that breaks a class's last whole unit sets off an allocation
  beside the consumer's next calls. A take of up to 16 MiB that comes while that thread makes the next
  unit waits for it: an allocation of the take's own beside it would take longer, as a driver may
  hold one for the other. The thread makes a unit a take waits for before its other
  work and beside any submit call, and a class's next unit before it frees any memory: on an RTX
  2080 in a Thunderbolt enclosure (620.85.02) an allocation of 16 MiB begun beside the free of one
  took 15 to 18 ms at the median, and 3 ms alone. Where the thread is inside a free or another make, or its make
  fails, and for a longer take, the take allocates on the calling thread. A driver may hold the
  device's other calls for the whole of an allocation, longer for more bytes:
  on an RTX 3090 (NVIDIA's Linux driver) a pipeline state's creation beside a Shared allocation's
  making took 6 to 8 ms at 16 MiB and 40 to 45 ms at 256 MiB; on an RTX 2080 a compute
  pipeline's creation waited out the whole 3.4 ms of a 16 MiB Shared allocation made beside it.
  It holds another thread's `vkAllocateMemory` too: on the RTX 3090 (620.70.06, a standalone
  program), a 2,621,440-byte exported block's allocation begun 1 ms into a 547 MiB Shared
  allocation took 85.3 ms (57.8 µs alone), begun 1 ms into that allocation's free 111.4 ms, and
  begun 1 ms into a 547 MiB Private allocation 15.3 ms; two exported blocks' allocations begun
  together took 1.7 to 3.0 times their two times alone.
  `Metrics::consumer_allocation_nanos` and `consumer_allocation_max_nanos` count the time of
  allocations made on the consumer's threads, and `maker_allocation_nanos` those of the
  block-maker thread. Seven of the consumer's sites are
  counted apart, each as a `SiteAllocations` (calls, bytes, the longest call and its bytes):
  `texture_allocations` (a texture's allocation of its own), `texture_block_allocations`,
  `ring_block_allocations`, `staging_region_allocations`, `zero_source_allocations`, and
  `shared_take_allocations` and `private_take_allocations` (a take of each class that no free range
  fits). At the three sites of takes from the pool, `SiteAllocations::takes_ahead` and
  `takes_ahead_bytes` count the takes
  that landed instead in a unit the block-maker thread made ahead, each the first to land in it:
  takes that would otherwise have allocated there. A take's parts are timed apart, each as a `Timed` (calls, bytes, total
  and longest time, the longest call's bytes and whether it made an allocation of its own, and
  the calls over 1, 5 and 20 ms): `Metrics::takes` (each take whole, a
  texture block's among them), `take_lock_waits` (its wait for the pool's lock), `take_makes`
  (an allocation it made for itself on the caller's thread: the buffer, `vkAllocateMemory`, the
  bind, the address and a Shared one's map), `take_maps` (the consumer's `BlockMappings::map` of
  it), `take_unit_waits` (a take's wait for the unit the block-maker thread was making) and
  `maker_makes` (the allocations made ahead of need, off every take); `zero_writes` times
  `Device::new_buffer`'s host writes of zeros (`memset` through the block's mapping), and
  `long_take_zero_writes` those of them into a take past the 16 MiB unit. A texture's make is timed
  by step: `texture_plans` (its plan: its formats and usage from the device's profile and its
  `vkGetPhysicalDeviceImageFormatProperties2` queries, up to seven, twice that for a texture
  extended for its views' storage, each answered from what the device keeps where it was asked
  before (below); a heap's size and alignment answer plans too), `image_creates` (`vkCreateImage`, a
  surface plane's too), `image_view_creates` (every `vkCreateImageView`) and `texture_elements` (its
  placement at an index: the wait for the arrays' lock and its elements' writes). A texture block it
  takes is among the `takes`; its place in a block, found under the texture blocks' lock, is not
  timed. What a plan asks the device is kept for the device's life, in two maps that each forget the
  least recently used entry past their capacity: the image format query's answer, by everything the
  query reads (format, image type, tiling, usage, flags and the formats the image lists; at most
  4,096), and the part of a plan the device's profile alone decides, by pixel format, texture type,
  usage, swizzle and sample count (at most 1,024; a refusal is asked again), a texture's and a
  view's apart. So a descriptor of a class made before asks the device nothing; its extent, levels and layers are compared at each plan
  against the kept limits, and its memory requirements are asked per image. `Gauges::texture_facts`
  counts both maps' entries, and they go with the device. A lookup holds its map's lock for a hash
  lookup and a copy of the entry, and a miss asks with no lock held. Vulkan states no sentence that
  the query's answer is constant for a physical device; the runtime takes it so, as it already took
  the answer to hold between a plan and the `vkCreateImage` that follows it.
- The runtime's fixed-size internals but the staging regions are made by the block-maker thread,
  never inside `Device::new`: its first work once `Device::new` starts it is the zero source
  (64 KiB of zeros, then 8 bytes of each other byte value, which a fill
  off whole words copies; in the ring's memory type, so a copy of it crosses no host link on a
  discrete GPU) and the parameter ring's first block (2 MiB). The staging regions (16 MiB
  each) are made by the copies that need them, on their threads (below). The ring's next block is
  made one ahead: when a take leaves fewer free chunks than a block holds (32 of 64 KiB), the
  block-maker thread makes the next, so the ring holds at most one block more than the most chunks
  in use at once need. A ring take that finds no chunk free while the block-maker thread has not yet
  taken up a take's ask for the next block (it is freeing, or making something else) makes the block
  itself, on its own thread, counted at its site; it waits only where that thread is already making
  the block. A call that needs the ring's first block before it is made waits for the make, and one
  that needs the zero source while it is being made waits for that make. `Metrics::maker_waits`
  counts those waits and `maker_wait_max_nanos` the longest. Where the zero source's make had not
  begun, or the block-maker thread's make failed, or the thread had stopped, the call makes it on
  its own thread with the same function, counted at its site. Every device holds the zero source
  and the ring's first block from its start, used or not (but a replay may give the ring's up:
  Replaying a
  block's address), and the ring's second block of 2 MiB from its first take of a chunk (a parameter
  write, or a buffer argument bound to nothing). A take takes a chunk of the oldest block with one
  free, so the newest blocks fall idle first. A ring block past the first goes on the block-maker
  thread once every chunk of it has been free for the idle rule's 250 ms and 1,024 events (below),
  where the ring, at its fewest free chunks since, kept more than a block's chunks free without it,
  so no take would have asked for a block, or once it has been free for 10 seconds where it
  spilled; the first block stays, and so does a block that holds the
  nil buffer, the zero range or the whole execution range. So a burst's blocks go once the device's
  parameter writes fall back, down to what the writes since need and a block's chunks ahead of them,
  and a ring in steady use frees no block it would make again. Once the device is quiet (below),
  every idle block past the first goes.
- A Metal command buffer, and an upload, records with a recorder: a command pool and its command
  buffers, with the hazard table of what the command buffer's work touched, and, from its first
  secondary command buffer (a transient resolve's), a second pool that holds those alone and is
  reset only where one was recorded or where the first pool's reset releases memory. A submission's
  hand-overs of memory another API shares (its making's release, each part's acquire and release)
  record in one recorder for them all, taken at the first and reset once the submission
  completes, each still a command buffer of its own.
  `Gauges::recorder_command_buffers` counts the `VkCommandBuffer`s of every recorder, and
  `Gauges::idle_recorder_command_buffers` those of the idle ones. A recorder
  whose work completed goes idle for the next. The device keeps at most 64 idle, and destroys one given back
  past them. While fewer than 48 idle recorders kept their pools' memory, the reset that idles
  one keeps its pool's memory and its table for its next use; past them the recorder drops its
  table and the reset asks the driver to release the pool's memory, which Mesa's RADV does not do
  (Mesa 26.3.2, by its source: it keeps a buffer of 80 KiB and one of 16 KiB or more, or what they
  grew to, for each command buffer), nor its ANV, NVK and lavapipe.
  A take takes one that kept its memory first. The 48 is the most recorders measured idle at once
  in a steady play, 36, plus a third: 36 on an RTX 5080, 31 on a Radeon RX 7900 XTX and 28 on an
  Iris Xe, so in those plays no recorder of steady use took the releasing reset. Its CPU cost per
  frame is not resolved: on the Iris Xe the instructions per frame moved less than the plays' own
  spread of 22%.
  A recorder keeps a command buffer for each segment of its largest use while the device is in
  use. Once the device is quiet (below), the block-maker thread cuts the idle recorders to 32
  command buffers past the first of each pool, over all of them, from the ones the next work would
  take last, and trims their pools (`vkTrimCommandPool`), so the driver's memory behind the rest
  goes back too. The 32 is one bound for every device. With none kept, the first frame after a
  quiet second made its command buffers again at 42 to 62 µs each on a Radeon 780M, a Radeon RX
  7900 XTX (Mesa 26.3.2) and an RTX 2080 (NVIDIA 620.85.02): a frame of one recorder's 32 took 1.6
  to 2.0 ms on the two Radeons in place of 0.07 to 0.13 ms, and 2.7 to 2.8 ms on the RTX 2080 in
  place of 1.3 ms, where frames of four or eight recorders took the same either way. With 32 kept,
  a frame of up to 32 command buffers, from one recorder, four or eight, took what it takes with
  none cut, on all three. A frame of more makes those past the bound again.
  A driver may keep the memory that commands are encoded into with the pool rather than behind each
  command buffer: Mesa's KosmicKrisp does (26.3.2, by its source), at the most the pool ever needed,
  and only a reset that releases memory, or the pool's end, gives it back. So an idle recorder that
  kept its pools' memory gives it back 10 to 20 seconds after its last use: the block-maker thread
  watches windows of 10 seconds, in use and on a quiet device alike, and resets the pools of each
  recorder that nothing took through one so that they release their memory, its table dropped with
  it. The command buffers stay. The thread then begins and ends the first of them once, so that the
  pool holds what a begin takes: on an RTX 2080 (NVIDIA 620.85.02) a pool with no memory waits, at its
  begin, for the whole of any `vkAllocateMemory` or `vkFreeMemory` another thread is in, 1 to 4 ms
  beside those of 64 MiB in 798 of 800 begins, where a pool begun once waited in none of 600. That is
  0.33 MiB of host memory a recorder there, 16 MiB for the 48 that can be warm, where one whose
  command buffers had recorded 3,000 passes held 5.7 MiB; on a Radeon RX 7900 XTX (Mesa 26.3.2) it is
  nothing more, as the release gives nothing back. A pause of less than 10 seconds costs nothing, nor
  does a program that needs as many recorders at least once in each window. The first frame after a
  longer pause has the driver allocate the rest of that memory again, about 0.1 ms a command buffer on
  an Apple M3 Max (KosmicKrisp 26.3.1, beside other work, before the begin was there): a frame of 8
  command buffers took 4.2 to 5.0 ms in place of 3.2 to 3.5 ms, one of 20 took 7.7 to 9.0 ms in place
  of 5.2 to 5.6 ms, and one of 32, from one recorder, four or eight, 7.2 to 10.2 ms in place of 3.3 to
  4.8 ms (medians of two runs of 40). On an RTX 2080 (NVIDIA 620.85.02) it costs nothing that shows: a
  frame of 40 command buffers, 32 of whose recorders had released, took 2.30 ms in place of 2.31 ms.
  `Metrics::recorder_releases` counts the recorders reset so, those of a burst past the 48
  included.
- An allocation (one of the pool, a texture's own, a parameter ring block, a staging region, the
  zero source or an execution's preprocess region ([Indirect command buffers](INDIRECT-COMMAND-BUFFERS.md)), or an import of host
  memory) whose call in its own memory type fails for want of memory (out of device memory; one the
  host maps, out of host memory too; or the device's `maxMemoryAllocationCount` reached, below)
  first has the pool free its idle allocations whose work completed, at once, whatever their age,
  each class's reserve kept and no work waited for, and what textures, surface imports, the
  parameter ring and the consumer's imported and exported blocks gave back that no work uses and the
  block-maker thread has not taken up (an import's `release` is left to that thread). An import and
  an export free what was given back alone, and nothing idle of the pool's, whose
  `BlockMappings::unmap` may take a lock their caller holds: one of host memory where its call
  failed so, one of a dma-buf or a texture handle and an export, whose call is made once, ahead of
  it, where the device's count of allocations is reached. The call frees them itself, on its own
  thread: on the consumer's thread, inside the consumer's call (a take, a new texture, a
  `set_bytes`, a draw, a `replace_region`), and the block-maker thread's in its own pass for its own
  makes; then it waits for the frees of the pool's that another thread had begun to end, of idle
  memory or of memory given back to the block-maker thread. Where any free of the pool's ended after
  the first call began (its own pass's, one in flight as it failed, or one that ended between), the
  call is made once more in the same type (`Metrics::allocation_retries`, and
  `allocation_retries_made` for those that went); only where that fails too does a Private
  allocation, a parameter ring block or the zero source, out of device memory, spill (below), and
  any other fail with the call's error. Where none did, no second call is made. The consumer's call
  so spends its own thread on those frees, each idle allocation's `BlockMappings::unmap` and
  `vkFreeMemory`, each free after the submits it waits out as the block-maker thread's do ([Known
  gaps of memory blocks](MEMORY-GAPS.md)), and only where its allocation already failed.
- A Private allocation takes the first device-local type. It moves to the parameter ring's type
  (below), which the host can map too, only where nothing Vulkan answers tells the two apart but
  that map: on an integrated GPU or a CPU (`Device::has_unified_memory`) with exactly one memory
  heap, where the two types' flags differ in `HOST_VISIBLE` and `HOST_COHERENT` alone and every kind
  of image the runtime makes, one shared with another device among them, takes both types or
  neither. Vulkan has no answer that says two types are one memory, so a difference it does not show
  costs speed there, never a wrong picture. On such a device of one heap, where the host can map the
  Private type, by this rule or as its first, the block-maker thread reads the first byte of each
  Private allocation once it is made, ahead of the submission: of its own makes, and of a long
  block's or a texture's own memory that another thread made and went on with. Intel's kernel driver
  gathers and clears an allocation's pages at its first use, a submission's or a host read's,
  whichever comes first, and a submission that does it holds each one after it: on an Iris Xe (Mesa
  26.2.6, i915) 11 ms for 64 MiB. A submission that comes before that read waits as it would without
  it. One heap does not prove that a driver gathers pages late: where it gathers them at the make,
  the read costs one touch for each allocation and finds its page there. It reads none while another
  `vkAllocateMemory` of the device is inside the driver: a kernel driver may hold the lock of all
  the process's memory for such a call, and a page fault beside it can wait there with the process's
  own memory lock held. The thread that makes the memory maps one page of it, which stays mapped as
  long as the memory lives, and the free waits for a read under way. So a unit made ahead of need
  holds its 16 MiB of host memory from its make, not from its first use; one is kept while the
  device holds a block, and none once it holds none. Where a Private allocation itself fails out of
  device memory (never a budget poll), it takes the next memory type the resource allows, in the
  device's order: `BlockInfo::device_local` is false for such a block, and `Gauges::spilled_bytes`
  counts the bytes until they are freed. A spilled allocation is freed once its last block is given
  back, so the next tries device-local memory again; one that the block-maker thread made ahead of
  need on a full device, and that no block landed in, goes by the idle rule once a device-local
  allocation of 16 MiB of its class is idle beside it. Textures are not placed in a spilled block: a
  texture then takes an allocation of its own, which spills in the same way where the image allows
  another type. A Managed buffer's device copy that the consumer places in a spilled block is still
  its second copy, so `did_modify_range` and a GPU write keep Metal's two-copy rule.
- The parameter ring's blocks (2 MiB, and a longer one for `set_bytes` data past 64 KiB) and the
  zero source lie in the first memory type that is device-local, host-visible and host-coherent.
  Where a card's resizable BAR is off, that type is a heap of 246 MiB (an RTX 2080 and an RTX
  3090), which every program on the machine shares, so another can fill it. Where such an
  allocation fails out of device memory (never a budget poll) it is made in the Shared type
  (`Metrics::ring_spills`), and the GPU reads those parameters across the host's link. A take takes
  a chunk of such a block only where no other block has one free, and the block goes once it has
  been idle for 10 seconds, so that the ring tries its own type again. Where the Shared type is not
  host-coherent, or is the ring's type itself, the allocation fails with the call's error.
- The consumer's host-memory limit, `DeviceOptions::host_memory_limit`, bounds the bytes the
  runtime holds in host memory (`Gauges::host_bytes`): the pool's Shared allocations and Private
  memory, a block's allocation or a texture's own, where the device's memory is the host's
  (`Device::has_unified_memory`: an integrated or CPU device) or where it spilled out of the
  Private type. Each call of such an allocation takes its bytes in one atomic step before the
  driver is called and gives them back where it fails, and the allocation's free gives them back;
  a call that would take them past the limit is `Limit::HostMemory`, refused before the driver
  is called. An allocation so refused first has the pool free its idle allocations and is
  made once more where a free ended, as for want of memory (above); it waits for no work in
  flight, a texture's no more than a buffer's. On a device without unified memory a Private
  allocation meets the limit only on its spill, once its own type is out of device memory. A
  texture block the limit refuses is no texture block, so the texture takes memory of its own,
  under the same limit. A make ahead of need that the limit refuses is not made and does
  not mark its class failed: the block-maker thread makes it once the charge falls below what it
  met, or after the class's next take or give-back. Outside the limit: the staging regions (16 MiB
  each, at most four) of copies between textures and the CPU (`replace_region` and `get_bytes` have no failure in
  Metal), the parameter ring's blocks, the zero source, indirect commands' preprocess memory,
  imported and exported memory, a memoryless texture's lazily allocated memory, and Private memory
  in the Private type of a device without unified memory. On an integrated GPU whose Private type
  lies in memory set aside for it at boot, that memory counts too.
- Every `VkDeviceMemory` the runtime holds counts against the device's `maxMemoryAllocationCount`:
  each block (texture blocks among them), each imported block, each texture's own allocation, each
  staging region, the parameter ring's blocks and the zero source. Vulkan leaves an
  allocation past the count undefined and does not promise `VK_ERROR_TOO_MANY_OBJECTS` for it, so
  the runtime counts its own: one more past it is `Limit::MemoryAllocations`, refused before the
  driver is called; `Gauges::blocks` counts those live. An idle allocation counts against it too,
  so an allocation but an import's or an export's that meets it is refused only where the count is
  still reached after the pool's idle allocations are freed (above). The limit is about 4.29 billion
  on RADV, NVIDIA's Linux driver and ANV, 8,401,685 on Intel's Windows driver for the UHD Graphics
  630, and 4,096, Vulkan's minimum, on Mesa's Mac driver.
- A block's bytes are undefined, new or taken again: the runtime zeroes nothing ahead of need, and
  asks the driver for no zeroed memory. A buffer reads zero where
  `Device::new_buffer` zeroes its range (below), as Metal zeroes a buffer from
  `newBufferWithLength:options:`, and Metal owes zeros for that call's buffers alone: not for a
  heap's memory, whose bytes are undefined, as Metal is silent on them. The consumer passes
  `zero_from` for a buffer Metal zeroes, or zeroes the range at its own carve, once.
- A texture the runtime places reads zero until written: `Device::new_texture`'s and
  `new_texture_for_views`'s. The upload of the next commit clears every
  subresource of its image once, ahead of every command buffer committed after the call: a colour
  clear, a depth-stencil clear, or copies from the zero source: for a block-compressed format, which
  no clear writes, and for both planes of a depth and stencil texture that is no render target, whose
  clear on a Polaris card (RADV, Mesa 26.3.2) left other bytes. A multisample one, which no buffer
  copies into, has an image a pass could render to, and is cleared. The blocks of a texture the
  runtime unpacks ([Textures](TEXTURES.md#textures)) are filled with zeros and its image cleared to what those unpack to,
  as Metal reads a block of zeros: opaque magenta of ASTC. This is the runtime's answer, not Metal's
  rule: Metal does not say what a new texture holds (`newTextureWithDescriptor:` is "Allocate a new
  texture with privately owned storage."). The runtime answers zero because programs read textures
  they never wrote, an Apple M3 Max answered zero for new Shared and Managed textures, and zero is
  the one answer that cannot show a program bytes something else left in the device's memory. The
  clear runs on every device, and its cost stays visible: `Metrics::texture_clears` and
  `texture_clear_bytes` count the clears. A texture in a heap's memory, over a buffer, of a
  surface's plane, or a drawable's is not cleared: it reads its memory's bytes, or the swapchain's.
  A view reads its parent's image.
- `Device::zero_block_range(block, offset, length)` zeroes a range of a Private block the
  consumer holds, where it places a buffer Metal zeroes: by a GPU fill in the upload, ahead of
  every command buffer committed after the call, as a zeroed Private buffer's fill is. The
  consumer asks; the runtime infers nothing and zeroes no Private block at a take. The call
  never waits for the GPU. `Metrics::block_zero_fills` and `block_zero_fill_bytes` count the
  fills. A range past the block (`Refusal::ZeroRangePastBlock`) and a Shared block, whose bytes
  the consumer zeroes through the mapping (`Refusal::ZeroRangeShared`), are refused.
- `Device::block_addresses` gives a reader that says which block a GPU address lies in, for a
  program that binds by address alone, as Metal 4's argument tables do. `BlockAddresses::find`
  answers the block's number, the offset in it and the bytes left to its end, for every block the
  consumer holds, imports and exported blocks included, and `None` for any other address. It finds
  the blocks of every program the device serves, so the consumer checks that the asking program may
  use the block, and then binds the address through a `Buffer` of its own: the buffer's, where its
  records hold one, else one over the whole block. A call takes no lock but the first after a block
  was taken or given back.
- Dropping a block's last handle gives the block back; `Device::release_block` consumes a handle,
  that drop made explicit. Clones of a handle share one claim, so dropping one of two gives nothing
  back. It takes effect once no buffer, command buffer or upload using the block remains: its
  bytes are then a free range of its allocation at once, as written. A later take that lands
  there has a new number.
  An allocation that holds no block anyone holds is idle. Its idle time starts when its last block
  comes back, and only a take that lands in it again ends it. The idle rule is one on every
  device: the block-maker thread frees an allocation once it has been idle for both 250 ms and
  1,024 of the device's events, the events being the program's takes of blocks, its copies' spans
  of the staging regions and its command buffers committed (one per `commit`). Both bounds must
  pass, so the rule frees nothing sooner than 250 ms alone would, and a program that takes a
  length again within 1,024 events keeps its allocation however slowly the device runs each
  frame. Once the device is quiet, with no command buffer in flight and no event for a second,
  the thread frees everything idle at once, the staging regions past the first, the ring's idle
  blocks past the first, the idle preprocess regions and the idle recorders' command buffers over
  their bound (above) included, and the texels `get_bytes` read ahead (at most 4 MiB a device between
  calls, of host memory the Vulkan device is not asked for), and makes nothing ahead of need
  until the next event. While the device holds a block of the pool (a block the consumer took, a
  texture block, or one of the runtime's own) it keeps each class's reserve (below) and the first
  staging region: at most 16 MiB a class and 16 MiB of staging, 48 MiB a
  device, kept through the quiet, and 16 MiB more where a driver-bug row keeps the Private blocks
  taken for buffers alone apart from the rest. So the take that ends a quiet second, of up to 16
  MiB, lands in memory made ahead, the first of its class among them, and the copy that ends it
  finds the first region. A device that holds no block gives the reserves and the first region
  back; the first take of each class and the first copy after a quiet second
  with no block held make their memory on their own thread: on a Radeon 780M (RADV, Mesa
  26.3.2), in one guest session, such a make took 30.7 ms for a 16 MiB Shared unit and 34.3 ms
  for a staging region. Each free is made
  one at a time, after `BlockMappings::unmap` of it, once every command buffer committed before it
  went idle that may reach past what it keeps has retired. A command buffer may reach past what
  it keeps where it dispatches or draws with a pipeline state whose functions may reach a
  resource through something other than their bound slots, for any use
  (`PipelineInterface::reaches_unbound_handles`: an argument buffer's resources, an address
  stored in a buffer, a resource ID, ray tracing, a call the translator cannot see into), or
  executes an indirect command buffer's commands; which
  resource it reaches nothing names, so every free waits for each such command buffer committed
  before it, wherever its memory lies. Any other command buffer reaches only what it keeps: the
  buffers, textures, sampler states, heaps' blocks and pipeline states its encoders bound, declared
  or copied, none of which goes before it retires, so no free waits for it. Memory a command
  buffer reaches by address alone (a heap's buffers through an argument buffer, with no handle of
  them) is so never freed while work committed before its release that may reach it is
  unretired; a range of it taken again meanwhile still gives such a reader the new block's bytes.
  "Committed before" is the order the runtime is handed: a consumer that forwards a guest's
  releases (of memory, textures or samplers) hands each one over after every commit the guest made
  before it, or the guest's earlier work can meet memory and objects already freed.
  So a program that keeps committing gives back what it stopped using once 250 ms and 1,024
  events have passed, plus the frees ahead of it and the work in flight at its release that may
  reach past what it keeps, and a program that stops gives back what it held within a second of
  its last call and its work's end; while it holds a block, the reserve of each class
  and the first staging region stay (at most 48 MiB, or 64 as above). A command
  buffer that may reach past what it keeps and waits at an event
  (`CommandBuffer::encode_wait_for_event`) holds every such free released after its commit until it
  retires, as a free waits for those command buffers committed before it in commit order; one that
  reaches only what it keeps holds none ([Known gaps of memory blocks](MEMORY-GAPS.md)). The harness's own rows
  hold the rule: `idle_frees`, with no commits, the first free to begin within 25 ms past the
  quiet second after the last take, none before it; `idle_frees_under_commits`, with a commit
  every 2 ms, so the device is never quiet, each free to begin only once 1,024 events have passed,
  within 12 more; and `slow_reuse`, long lengths given back and taken again every 300 ms, then
  with a command buffer in flight for 1.2 s, to make each length once and free none. It
  frees between the allocations it makes, never beside one. While the device is in use, and
  through a quiet second while it holds a block, each class keeps a reserve that the idle
  rule does not free: its last idle 16 MiB allocation in the
  order the allocations were made, its wholly free unit, one that did not spill where it has one,
  and one that held a block before one that never did.
  Takes land in the first allocation with
  room, so they reach the reserve last, and a class whose other idle allocations are due holds
  that one wholly free unit and no other, or none while it needs no unit made ahead (above). A long
  allocation, which a take longer than 16 MiB made
  for itself, is never the reserve. Idle long allocations of a class hold at most 256 MiB while the
  device is in use: past it the block-maker thread frees the oldest of them once the work
  committed before it went idle retired, whatever its age, one a pass, and never the newest, so a
  program that takes one long length again each frame keeps it (`IdleFrees::over_bound`). One whose
  every frame takes several that come to more than 256 MiB makes one of them again in each frame.
  `Metrics::allocations_freed` counts the frees,
  `Metrics::idle_frees_by_age` their idle times and `Metrics::idle_frees_by_cause` why each went
  (passed over, quiet, short of memory, a spilled allocation that emptied, or over the long
  bound);
  `Metrics::private_makes_by_len` counts the Private allocations made by length, the unit's and a
  long one's in buckets up to 32, 64, 128 and 256 MiB and past it; `Metrics::idle_reuses_by_age`
  counts idle allocations taken again, by how long they were idle. `Gauges::shared_idle_bytes` and
  `Gauges::private_idle_bytes` count the idle bytes, the reserve's included, and
  `Gauges::shared_idle_age_nanos` and `Gauges::private_idle_age_nanos` the age of the oldest idle
  allocation the rule will free; `Gauges::shared_reserve_bytes` and `Gauges::private_reserve_bytes`
  count the reserve's bytes (these four as the block-maker thread set them in its last pass, which
  follows each allocation that goes idle or is taken again: a take or a give-back sorts no
  allocations, and sets the other gauges with no walk of them), and `Gauges::shared_allocation_bytes` and
  `Gauges::private_allocation_bytes` the bytes of each class's live allocations, idle ones
  included; `Gauges::allocations_in_use` counts the allocations of both classes that hold a block,
  and `Gauges::ring_blocks` the parameter ring's blocks. `Gauges::frees_in_flight` counts the
  pool's frees from where the memory left the pool to its `vkFreeMemory`'s return, and a quiet
  device's cuts of its idle recorders' command buffers: an idle
  allocation leaves the idle bytes as its free begins and `Gauges::blocks` as it ends, so a read
  that waits for no idle bytes waits for no free in flight too. `Gauges::shared_placed_bytes` and `private_placed_bytes` count the bytes of the blocks
  taken and not given back, so a class's allocation bytes less its placed and idle bytes are the
  free ranges between blocks; `shared_buffer_bytes` and `private_buffer_bytes` count live buffers'
  lengths by their block's class, `texture_block_bytes` the placed textures' image sizes, each
  rounded up to 256 bytes, and `texture_own_bytes` textures' allocations of their own, and `import_bytes`, `export_bytes` and
  `surface_import_bytes` the imports', the exports' (exported blocks, and an opaque handle's
  surfaces in place) and the surface plane imports' bytes; `releases_waiting`
  counts the releases not yet done: those of textures and sampler states that wait for work in
  flight ([Set 1 and index grants](SET-1.md)), a released texture's image while an upload or a command buffer
  still holds it (one its buffer keeps for a copy back counts in `managed_overs_released` until an
  upload takes it), then each object until the reaper thread has freed it, and
  each imported or exported block given back until the block-maker thread has freed it. So once
  it reads 0 with no command buffer live, every release made before is done. `unfreed_bytes`
  counts the bytes of what that thread has been handed to free and has not yet freed (textures'
  and shadows' allocations of their own, surface plane imports, preprocess regions past the idle
  bound, the parameter ring's idle blocks and those of long `set_bytes` data, and imported and
  exported blocks given back), from the give-back to its `vkFreeMemory`: the thread frees one at a
  time, so give-backs it does not keep up with show there. `Metrics::unfreed_bytes_max` keeps the
  most it counted at once, so a burst freed between two reads still shows.
  `unsubmitted_command_buffers` counts the
  command buffers committed and not yet scheduled (held at an event's wait, behind one, or for
  room), `releases_behind_unsubmitted` the
  releases waiting behind such a one that may reach past what it keeps, and
  `Metrics::longest_unsubmitted_nanos` the longest such wait from a commit, with
  `Metrics::longest_unsubmitted_at` the host time of that commit and
  `Metrics::longest_unsubmitted_cause` what took the most of it: an event no committed command
  buffer was to signal, an event whose signaller was committed and waited itself, a command buffer
  enqueued ahead and not committed, an earlier submission, or memory. The
  texture blocks
  and the allocations holding the consumer's Private blocks are counted apart, as nothing moves
  a live texture or block and a block or allocation goes back only once it holds nothing:
  `texture_block_held_bytes` counts the texture blocks whole and
  `texture_block_bytes` what is placed in them; `private_take_held_bytes` counts the Private
  allocations holding a block the consumer took, whole, and `private_take_bytes` those blocks.
  `texture_block_sparse_bytes` with `texture_block_sparse_blocks`, and
  `private_take_sparse_bytes` with `private_take_sparse_allocations`, count the sparse ones among
  each, those holding something that is less than a sixteenth of their length. Both kinds
  together, `private_units` counts the 16 MiB Private units that hold a block (a texture block or
  the consumer's blocks; idle units and long allocations are not counted) and
  `private_unit_used_bytes` the bytes in use inside them, the consumer's blocks' lengths and the
  placed textures' image sizes: against 16 MiB per unit, the rest is free bytes held by what
  lives beside them. Once the last handle
  is gone the block's
  number names nothing
  (`Error::NoSuchBlock`), and numbers are never reused during the device's life. The device's
  teardown frees every allocation, blocks still claimed included, each after the consumer's
  `BlockMappings::unmap` of it returned; a handle dropped after that does nothing.
- The block-maker thread frees what was given back (an imported or an exported block's memory, a
  released texture's own, a surface plane's import) at a moment when no command buffer records and
  none committed is due to be submitted, as a driver may hold a submission made during a free for
  the rest of it ([Known gaps of memory blocks](MEMORY-GAPS.md)): right behind a submission in a program that draws
  without a pause, and at once in one that records nothing. It frees one at a time and asks for the
  moment again before each. The wait is bounded: a block whose last holder went a second ago, or any
  while more than 64 MiB or more than 32 pieces wait, is freed at any moment
  (`Metrics::frees_past_moment` counts them): the blocks first, then the rest, the oldest of each
  first. The count is bounded as each live import costs every submission host time on Mesa's AMD
  driver: 32 dma-bufs about 16 µs on a Radeon 780M, and 32 host pointers of 1 MiB each about 105 µs
  (the table under [Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)).
  **An import's pages so stay pinned, and its `release` waits, for up to a second after the block's
  last holder went (a handle, a buffer or a command buffer that keeps it).** Where work that may
  reach past what it keeps runs on past that second, they go as it ends, at any moment.
  `Device::free_given_back()` ends the wait: from any thread, it frees what was given back and no
  work uses, runs the releases on that thread, and waits for no GPU work. The device's drop and
  `Device::quiesce` do too, and so does an allocation that fails for want of memory or meets the
  device's count of allocations (above). What waits stays in the gauges of live memory
  (`texture_own_bytes`, `import_bytes`, `host_bytes`, `blocks`) until its free, and
  `Gauges::unfreed_bytes` is that part of them. The rule is one on every device and for every kind
  of handle: the free of a host pointer costs by the byte on NVIDIA's driver (a median 0.5 ms for
  1 MiB and 1.9 ms for 4 MiB on an RTX 2080), a dma-buf's of 4 MiB 0.26 ms there, and on a Radeon
  RX 7900 XTX both take under 0.2 ms up to 64 MiB, so where a free is cheap the rule changes when it
  happens and nothing else.
- `Device::new_buffer(block, offset, length, zero_from)` makes a `Buffer`: a view of the range,
  with no Vulkan object of its own. Its `gpu_address` is the block's address plus the offset, and
  its `contents` the block's mapping plus the offset, or `None` in a Private block. `zero_from`
  zeroes the buffer's bytes from that offset in it to its end: `Some(0)` all of them, as
  `newBufferWithLength:options:` does, and `None` none, for a buffer placed in a heap (Metal does
  not zero heap memory) or one whose bytes the consumer writes itself; an offset at or past the
  length zeroes nothing. A Shared range is zeroed through the mapping, before the call returns, and
  one in an imported dma-buf, which the consumer alone maps, is refused
  (`Refusal::ZeroRangeShared`), as a fill of the next commit's would run over what the consumer's
  CPU wrote after the call; a Private one by a GPU fill of exactly the range, recorded into the
  upload of the next commit, which goes ahead of every command buffer committed after the call; the
  last upload of its submission ends with a barrier that orders the fill before every later command
  (a copy into the buffer among them), and the upload holds the block until it completes.
  `Metrics::bytes_zeroed` counts the bytes. A length of 0, a length past `MAX_BUFFER_LENGTH` (2 GiB)
  and a range past the block are refused, as Metal answers nil for each.
- `Device::heap_buffer_size_and_align(length, options)` is `heapBufferSizeAndAlignWithLength:options:`:
  the length itself at a multiple of 256, whatever the options, as an Apple M3 Max answers under
  macOS 27.0.1, and the same on every device. The alignment is the runtime's placement rule: the
  runtime takes a buffer at any byte of a block, and every rule a use of a buffer has (an
  argument's alignment, indirect arguments' and indices' places, a fill's words, a copy's texel
  blocks) holds for one at a multiple of 256, which is also no less than Vulkan lets any device
  ask of a buffer's offset.
- A shader reaches a buffer argument's bytes by 32-bit offsets from its bind address, which the
  translator may read as signed, so the consumer states a maximum buffer length (Metal's
  `maxBufferLength`) no larger than `MAX_BUFFER_LENGTH`, and places no buffer longer than that in
  a block, whether Metal's `newBufferWithLength:`, a heap's or a no-copy buffer stands behind it.
- `Device::new_managed_buffer(bytes, copy, length, copied)` makes a Managed buffer whose bytes are
  `length` bytes at `bytes`, a block the consumer holds and an offset in it: the consumer's bytes,
  which `contents` answers where the runtime maps the block (one taken from the pool), and `None`
  where it does not (an imported block, whose pages the consumer reaches through its own mapping).
  The block is a Shared one (`Refusal::ManagedBlockPrivate` for a Private one, whose pages the
  consumer cannot write). Vulkan's device type picks its form, as `Device::has_unified_memory`
  answers it. On an integrated or CPU device the buffer is its bytes, as a Shared buffer is, its
  `gpu_address` theirs, `did_modify_range` does nothing, and `copy` is `None`
  (`Refusal::ManagedCopyOnUnified` otherwise); a texture over it reports the Managed storage mode,
  as Metal's texture over a buffer takes the buffer's. Elsewhere shaders reach a device copy at
  `gpu_address`, always: `length` bytes at `copy`, a Private block the consumer holds and an offset
  in it, placed by the consumer as it places a Private buffer (`Refusal::ManagedCopyMissing` for
  none, `Refusal::ManagedCopyNotPrivate` for a Shared block, `Refusal::ManagedCopyExported` for an
  exported one). Either offset is any byte, and `gpu_address` is the block's address plus it. The
  copy's rest past its first `copied` bytes is zeroed in the upload, and those bytes are copied in
  at the first commit whose encoders name the buffer, as a range named is (below), so the bytes a
  program writes after the making and names no range of, which Metal's header leaves undefined,
  reach the GPU whatever other commits came between. Metal's device copy holds a buffer's bytes from
  its making, for a shader that reaches it at its address too: the next commit whose commands may
  reach a resource so (an argument buffer's, an address loaded from memory, an indirect command
  buffer's) copies the first bytes of every buffer made since the last such commit, and the commit
  that names a buffer copies its again, unless a commit since its making had commands that may write
  a resource so, as a copy after them could overwrite what they wrote. A buffer made again by
  `Device::restore_managed_buffer` owes no first bytes. `Buffer::did_modify_range(start, length)`
  names a range changed
  (`Refusal::ModifiedRange` past the buffer), merged with the buffer's others where they overlap or
  touch, and submits and allocates nothing. The first commit, on any queue, of a command buffer
  whose encoders name the buffer (a slot of any stage, `use_resource`, a blit, an index, indirect,
  tessellation factor or visibility result buffer, a texture over it) takes its ranges named since,
  once each: GPU copies from the consumer's block into the device copy, recorded at the commit into
  a command buffer of their own, which goes in the submission of the first command buffer committed
  at or after that commit that the device submits, whichever queue and whichever waits held the
  committing one, as a part of its own ahead of that command buffer's commands and outside its
  waits, after every earlier command on the device, which the barrier ending each earlier command
  buffer orders; the copies record one barrier, after them. A commit that does not name the buffer
  takes nothing of it, so a shader that reaches it through its address alone reads the bytes the
  device copy last took, as Metal on an AMD Radeon Pro 5300M does; Metal's contract has such a
  resource declared by `useResource:`. A command buffer with nothing for the GPU (no commands, or
  only dispatches that record none: a kernel that writes no memory, or a grid with no thread) that
  reaches the submit thread while the copies wait for it takes a submission of them alone, and
  completes once they have run, its GPU start and end one time as for any command buffer with
  nothing for the GPU. A command buffer committed before it never takes it. Copies of more than 16
  MiB in all are cut into pieces of at most that, each but the last a submission of its own ahead of
  that command buffer, and a command buffer submitted before the committing one takes them only
  where its own encoders name one of the buffers copied (Known gaps, below). The copy runs when that
  submission reaches the GPU, so every command buffer that names the buffer, committed after a range
  is named, reads the bytes the consumer wrote before the naming, as Metal's `didModifyRange:` asks,
  and those written after the naming and before its commit, as the 5300M answers where Metal leaves
  the range undefined for the GPU; a write made after the commit may reach it, and so may a command
  buffer committed before that runs after a later one, where Metal leaves the range undefined for
  the GPU. While no command recorded so far may have written the device copy, the copies take the
  whole buffer in place of the ranges named, for a buffer of at most `WHOLE_COPY_IN` bytes: a byte
  the program changed and never named, which Metal's contract leaves undefined for the GPU, is then
  the consumer's too. A Radeon Pro 5300M uploads the whole of a buffer of 4 KiB and of 64 MiB for
  256 bytes named, and the named bytes alone once the GPU wrote the buffer, and a program Apple
  ships leaves its node matrices unnamed between the ranges it names. A command may write the device
  copy through a slot its function writes, a `use_resource` for writing, a blit's destination, the
  visibility result buffer or a texture over the buffer that it writes or renders, and a command
  buffer that writes through an address or executes an indirect command buffer may write every
  buffer its encoders name. From the first such command recorded, committed or not, the copies take
  the ranges named alone for the buffer's life, so the GPU's bytes beside them stay, and they do
  while a texture over the buffer in an image of its own lives. Nothing in flight reads a byte the
  whole copy takes early: it runs after every command submitted before it, and bytes the consumer
  changed and has not named are undefined to every command buffer until it names them, when they are
  taken again. A consumer that cuts staging chunks of its own from a Managed buffer (the bytes of
  its guests' `setBytes:` calls, say) names what it wrote of them with
  `Buffer::did_modify_range_only`, which takes the range alone: it knows every byte it changed, and
  with `did_modify_range` each commit would copy the whole chunk for the part of it written.
  `Texture::replace_region` and `Texture::did_modify_data` take the texture's rows alone. A consumer
  that brings the bytes into its block itself asks first: `Buffer::modified_range` answers which
  bytes the copies may read for a range (`ModifiedRange::range`) and names nothing, and
  `ModifiedRange::did_modify` names the range once they are there; the commit takes those bytes or
  fewer, never others. `Metrics::managed_bytes_captured` counts the bytes the copies take. After
  them, the same copy-in copies each live texture over the buffer in an image of its own whose range
  meets those ranges in from the device copy, whether or not a command buffer of its submission uses
  the texture ([Textures](TEXTURES.md#textures)), counted in `Metrics::over_copies` and `Metrics::over_copies_captured`. A
  command buffer keeps each device copy it uses, and the consumer's blocks its copies read, until it
  retires. A range named and not yet taken keeps neither block: once the buffer's last handle is
  gone (a command buffer, an encoder or a texture that could read the copy would hold the buffer),
  its ranges are forgotten and its blocks go at once, an imported block's release among them, as
  Metal runs a no-copy buffer's deallocator when it deallocates the buffer. A live buffer's ranges
  never overlap or touch, so they are bounded by the buffer.

The consumer's ranges follow Metal's retention: it reuses a range only once the work that named
the buffer there before has completed. A command buffer keeps each buffer it uses, and so its
block, until it retires, so a block released meanwhile goes back to the pool only then. Placement is the consumer's, and so
is the slack past a buffer's length: the runtime writes no byte of a block outside the ranges of
the buffers placed in it (a zero fill, a Managed buffer's copy-in and its device copy's zeroing
each cover exactly the buffer's bytes), so what lies between and after them is as the consumer
left it. Vulkan reads an indirect dispatch's arguments only at a multiple of 4 of the block, and an
indexed draw's indices only at a multiple of their size; a dispatch or draw whose arguments or
indices start at a byte that misses that multiple is refused (`Refusal::ArgumentPlace`, in the
known gaps below).

## Replaying a block's address

A device address a guest holds outlives nothing on a Mac: Metal gives no way to ask for a
buffer's `gpuAddress` again in a later process. For a consumer that ends its process and starts
another under the same guest (a VM's suspend and resume), rt takes a block of the pool again at
the device address it had, and imports dma-bufs again at the address an import had, through
Vulkan's `bufferDeviceAddressCaptureReplay`, on a device that
enables it ([Chosen by a query](FLOOR.md#chosen-by-a-query), [Capture and replay](FLOOR.md#capture-and-replay)):
`Device::buffer_device_address_capture_replay` answers true there.

- On such a device every allocation of the pool, and the `VkBuffer` that spans it, is made with
  the capture-replay flags (`VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT`,
  `VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT`), from the device's start, and keeps its
  opaque capture addresses: Vulkan answers an address of memory made with the flags alone, so
  memory made without them cannot be captured later. An exported block, an allocation
  of its own outside the pool, and every allocation of the runtime's own (a texture's, the staging
  region, the parameter ring) are made without them.
- Vulkan takes no opaque capture address for imported memory
  (`VUID-VkMemoryAllocateInfo-pNext-03332`, `-opaqueCaptureAddress-03333`), but a sparse buffer's
  address is the buffer's own, whatever memory is bound into it. So where the device's external
  buffer query offers a sparse buffer made with the capture-replay flag for a dma-buf, an import of
  dma-bufs is bound into such a buffer: several behind one buffer (`Device::import_dma_bufs`), as on
  any device that takes them, and one (`Device::import_dma_buf`) whose length is a multiple of
  `Device::dma_buf_replay_granule()`. That call answers `None` on a device that replays no import's
  address, so a consumer pads nothing there. An import of one dma-buf of another length, and every
  import of host memory, is made as on a device without the feature.
- `Block::capture_info` reads a block's `BlockCaptureInfo`: its class, its allocation's length, its
  offset there, its length, its device address, its allocation's two opaque capture addresses,
  whether it is an import, whose memory has no such address, whether it was taken for buffers alone,
  which the block taken again is too, and whether it is Private memory the host can map
  (`BlockCaptureInfo::host_mapped`), which decides the memory type an allocation made for the block
  taken again is made in. A capture kept by a build before either word has none and reads false: a
  block for anything, in the Private type that build took, as that build's were. It is plain data,
  which the consumer keeps across the process's end. A block whose address is not taken again is
  refused naming why (`Refusal::Unreplayable`): an exported block (`Unreplayable::Exported`), a
  dma-buf's import off the granule (`Unreplayable::ImportLength`), one that found the device's
  sparse address space full (`Unreplayable::AddressSpace`), and any other import
  (`Unreplayable::Imported`). So a consumer learns that one lives while the guest still runs. Every
  block's is refused on a device without capture and replay (`Limit::NoCaptureReplay`).
- `Device::replay_identity` answers opaque bytes that name the version of what a capture means, the
  physical device (its `deviceUUID`, `vendorID` and `deviceID`) and its driver (its `driverUUID` and
  `driverVersion`). That version is apart from the runtime's others and moves only where a capture's
  fields change, what a replay makes from them, or the bytes the runtime writes into a block the
  consumer named (below): so a guest suspended before the runtime was updated resumes after it,
  unless the update says so by name (`ReplayDiffers::Version`), and one suspended before its driver
  was updated does not (`ReplayDiffers::Driver`). The consumer keeps them once, beside its captures.
  They are the same bytes in every run of one build on one card and driver version, and on a device
  with capture and replay `Device::take_block_replayed` refuses with `Refusal::ReplayIdentity`
  exactly where they differ from the device's own, so a consumer may compare them itself before it
  ends a process. Equal bytes do not promise that the driver gives every address back.
- `Device::take_block_replayed(capture, identity)` takes a block of the capture's class and length
  at the capture's offset in an allocation of the capture's length: in an allocation of this device
  already at that device address, or in one it makes with the capture's opaque addresses
  (`VkMemoryOpaqueCaptureAddressAllocateInfo`, `VkBufferOpaqueCaptureAddressCreateInfo`), having
  given up what the runtime holds at the device addresses that one takes and nothing uses. An
  identity of another version, device or driver is refused naming which (`Refusal::ReplayIdentity`),
  a capture with no opaque address of its memory (0) is refused (`Refusal::Unreplayable`), a device
  without capture and replay refuses every call saying why (`Limit::NoCaptureReplay`), and a block
  is answered at the capture's device address or not at all (`Limit::ReplayAddress`, or the device's
  `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`; Mesa's Intel driver answers a taken address with
  `VK_ERROR_OUT_OF_DEVICE_MEMORY`).
- `Device::import_dma_bufs_replayed(chunks, capture, identity, release)` (unix) imports dma-bufs at
  the device address of an import's capture, into a sparse buffer made with its opaque address,
  having given up what the runtime holds there and nothing uses. The dma-bufs are the consumer's to
  make again over the guest's pages. They are the capture's allocation length together
  (`Refusal::ReplayLength`), each a multiple of the granule, and may be cut elsewhere than the first
  import's were; the block has the capture's length. The identity, the opaque address and the
  block's address are checked as a taken block's are, a pool block's capture is refused
  (`Refusal::ReplayKind`), as `take_block_replayed` refuses an import's, and a failed call imports
  nothing and closes every fd as `import_dma_bufs` does.
- A consumer takes all its captured blocks and imports again first, in any order among themselves:
  before any other take or import, any texture, any copy or fill, any encoder and any commit on the
  device. A driver may place captured memory among all other memory with a device address (Mesa's
  Intel driver does), so what the consumer makes first may lie at a captured address, and that
  replay fails as above. What the runtime itself made since the device's making is never in the way:
  an allocation of the pool that holds no block, and the parameter ring's first block, are freed
  where a replay needs their addresses; and from a replay on, the block-maker thread makes nothing
  with a device address until the consumer's first take that is no replay, copy through the staging
  regions or commit, or its first encoder that needs a ring block a replay gave up. After that it
  makes the ring's block and the pool's allocations again, off the consumer's threads. No replay
  depends on the order in which either device made its memory.
- A block's bytes are not kept: the consumer copies them out before the process ends and back
  in after the replay, but an import's, which are its own pages. Nor is anything but these blocks: a
  texture's image, a sampler state and every other object is made again by the consumer. A texture or
  a sampler state made at the index it had, of the same grant (`Device::grant_indices`), with the
  same descriptor has its resource ID again, and so has an object made in a block (next). What a
  texture's image held is saved and given back by its own calls ([A texture's contents, saved and
  restored](TEXTURES.md#a-textures-contents-saved-and-restored)).
- A pipeline state's `gpuResourceID` is a number of the process, one set for compute and render
  states and for every device. A consumer that makes a program's states again gives each the number
  it had: `Device::grant_pipeline_state_ids(ids)` grants its whole list, in any order and with gaps,
  before it asks for any state's ID, and answers a `PipelineStateId` for each, which
  `ComputePipelineState::set_gpu_resource_id` or `RenderPipelineState::set_gpu_resource_id` takes.
  The argument buffers whose bytes it puts back then name the states they named, and a
  `DispatchRecord` read before by its number does too. A state that was given none takes a number
  past every one granted, and no later state is handed a granted number. A number a state has is
  `Refusal::PipelineStateId` (`Taken`) for as long as anything holds the state: a handle, a command
  of an indirect command buffer it was set on, a `CommandRecords`, or a command buffer that has not
  completed. A grant ends with its state, or as its `PipelineStateId` is dropped, and the number can
  then be granted again.
- An import made anew by the plain calls, as on Mesa's Intel driver, which replays none, has another
  address, so the consumer rewrites every address of it that its guest kept; a texture made over it
  at the index it had keeps its resource ID.
- An indirect command buffer and a visible function table made in a block the consumer names
  (`Device::new_indirect_command_buffer_in`, `ComputePipelineState::new_visible_function_table_in`)
  have their `gpuResourceID` at the block's address plus the offset, so they come back with the
  block. The consumer makes the object again at its place, with the same descriptor, and then puts
  its bytes back: making it writes null entries, or reset commands in the upload of the next commit.
  The version above says which layout those bytes are of: a build that lays commands out otherwise
  refuses the captures of the one before (`ReplayDiffers::Version`).
  A table's bytes hold no address, and call the same functions in a state of the same linked
  functions in the same order. An indirect command buffer's hold device addresses and, where a
  function gives its commands their pipeline states or something copies them, the number of each
  one's, and nothing else of the device: its commands draw as they did where every buffer they name
  is at its address, where the consumer gives each command that sets its own state that state again
  before the commit that puts the bytes back, one made with the number it had
  (`CommandRecords::commands` names the state of each, whoever set it, and tells the number of one
  that is gone), and the device's indirect command zeros are at theirs, which a slot nothing is
  bound to and a command that reads no index name. `Device::indirect_command_zeros` answers the
  capture of the zeros (`None` for a device that made no indirect command buffer, which makes
  nothing), and `Device::replay_indirect_command_zeros(capture, identity)` takes them again, with
  the captured blocks and before the device's first indirect command buffer
  (`Refusal::IndirectCommandZeros` otherwise); they read zero in every command buffer committed
  after it.
- Nothing clears the number of a state that is gone from the bytes of commands put back: a state
  that has that number in the later process, granted it or taking it as the next past every one
  granted, is the one the command then runs. So a consumer saves no buffer with such a command
  (`CommandRecord::render_pipeline_state_id` or `DispatchRecord::compute_pipeline_state_id` other
  than 0 beside no state).
- A Managed buffer with a device copy owes that copy what waits for a commit that names the
  buffer: the ranges `didModifyRange:` named and no commit took, or one took whose command buffer
  ended without running, the first bytes of a new buffer no commit has named, and the copies back
  of the GPU's writes to textures over the buffer in images of their own.
  `Device::settle_managed_copies`, after `wait_idle` and before the blocks are read, makes them by
  one commit of its own that names every such buffer, waited for; it submits nothing where none is
  owed, and is refused while a command buffer is in flight (`Refusal::ContentsInFlight`). The device
  copy's block then holds what a command that names the buffer reads. On the later device
  `Device::restore_managed_buffer` makes the buffer over the two blocks' bytes given back, writing
  neither and owing nothing, where `new_managed_buffer` would write the copy's bytes from the
  consumer's. It takes the answer the consumer kept beside the bytes, read once the command
  buffers that use the buffer are committed (`Buffer::device_copy_written`): where a command may
  have written the device copy, a copy-in takes the ranges named alone, and where none did it may
  take the whole buffer, as before the save (`Buffer::did_modify_range`).
- Nothing else of a buffer's or a texture's bytes waits past `wait_idle`: a texture over a Shared or
  Private buffer goes back to it in the segment that wrote it, a zero fill and a `replace_region`
  are uploads it waits for, a visibility result is in its buffer once its command buffer completed,
  and a tiled texture's fill is owed from its buffer again (`Texture::contents_info` answers `None`).
  Three objects keep bytes of their own that no call reads out: an indirect command buffer its
  commands, those a kernel encoded among them, and a visible-function table its entries, each where
  it is made in no block the consumer names (above), and an event its value; the consumer sets them
  again.
- `Device::wait_idle(timeout)` is the wait before a consumer reads its blocks out: true once
  every command buffer committed is no longer in flight and every upload recorded has completed
  on the GPU, waited on the runtime's own completion with nothing stopped; false where the
  timeout passed first, a command buffer still held (on an event's value, or for room in its
  queue), running, or behind a completed handler or listener that has not returned. It is refused in
  a handler or a listener while work is in flight, a scheduled handler's own among it; it answers
  the loss on a lost device, and `Error::Quiesced` after a quiesce.

## The consumer's mappings

A consumer that maps the pool's memory itself, into a guest for instance, passes
`DeviceOptions::block_mappings`. Its hooks run per allocation, not per block:

- `BlockMappings::map(allocation)` runs once for every allocation of the pool, before any block of
  it goes out, with the allocation's number, class, length, device address and host mapping, the
  host time its make began with the make's length (`make_start`, `make_nanos`), what asked for it
  (`make_cause`: the device's making, a make ahead of need, a take that waits for the block-maker
  thread, a take on its own thread, a replay), and how many allocations of its class, of how many
  bytes, the pool held as the make began (`held`, `held_len`). It runs where
  the allocation is made: in `Device::new` for each class's first, on the block-maker thread for
  one made ahead of need (`Metrics::allocations_mapped`), and inside the take, on the consumer's
  thread, for a take that no free range fits (`Metrics::allocations_mapped_on_takes`).
  It answers false where the consumer has no place for the allocation: the runtime frees it and
  hands out none of its blocks, and a take that made it returns `Limit::AllocationNotMapped`
  (`Metrics::allocation_map_refusals`). Where it panics, the runtime frees the allocation and the
  panic goes on: out of the consumer's call on a take's thread, or to the end of the block-maker
  thread. That end stops the pool as `Device::quiesce` does: every take of the pool's memory is
  `Error::Quiesced` from then on, the block-maker thread makes and frees nothing more (what it
  would have freed is freed at teardown), and no call waits for it (the ring's next block and the
  runtime's other memory it was asked for are made on the thread that needs them).
- `BlockMappings::unmap(allocation)` runs once for every allocation `map` accepted, before the
  allocation is freed, and returns once every mapping the consumer made of it is gone and none of
  its threads touches it. The memory stays mapped and valid until then. It runs before an idle
  allocation's free: on the block-maker thread, or on the consumer's thread inside a call whose own
  allocation failed for want of memory and frees the idle allocations ahead of its second call
  (Memory blocks and buffers above), or on the submit thread, ahead of the retry of a submission or
  a recording that failed so, so it waits for no command buffer, for no event's value and for no
  lock held through such a wait; in `Device::quiesce`, on the calling thread, for every
  allocation still mapped; or at teardown, on the thread that tears down, after the runtime's other
  threads are joined. Where it panics before an idle allocation's free, the runtime keeps the
  allocation, whose mappings may stand, and frees it at teardown with no second unmap, and the pool
  stops as a panic of `map` on the block-maker thread stops it; the panic goes on, to the end of
  the block-maker thread or out of the consumer's call; the submit thread catches it and goes on to
  its retry.
- Neither runs under the pool's lock, calls into the runtime or drops a runtime handle. [Imported
  blocks](SHARED-WITH-OTHERS.md#imported-blocks) are not the pool's, and neither runs for them. An allocation made after a quiesce is
  neither mapped nor unmapped.
- A handler or a listener that panics (`add_scheduled_handler`, `add_submitted_handler`,
  `add_completed_handler`, `notify_listener`) has returned as far as the runtime goes: the panic
  ends at the call, once the process's panic hook has run on that thread, and the thread goes on
  with the next handler, so no later command buffer stays unsubmitted or unretired. A consumer that
  ends its process at a panic does so in that hook, where the thread still has its name.

The pool's allocations are in the guest's range whole, their free ranges and the runtime's own
staging blocks included; the consumer hands the guest blocks only. A block given back stays mapped
with its allocation: from a block's give-back to the next take that lands on its bytes, they are
the runtime's. A guest kernel that writes a free range damages only its own later buffers.

## Shared memory's coherence

Shared memory is the first host-visible, host-cached memory type a buffer can use, a
host-coherent one first (`floor::MemoryTypes::shared`). Some devices have no type with all
three: Mesa's Intel driver over the i915 kernel driver, on a GPU without a cache it shares with
the CPU, lists a device-local, host-visible, host-coherent type and a device-local, host-visible,
host-cached one. On a type without `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`, the host's writes
reach the GPU only through `vkFlushMappedMemoryRanges`, and the GPU's writes reach the host only
through `vkInvalidateMappedMemoryRanges`. `Device::new` reads that flag of the Shared type once.
Where the type has it, as on every device of ours, the device keeps no ranges and makes neither
call, which Vulkan calls "unnecessary" there. Where the type lacks it, the device makes both calls
at these points:

- Before each submission, it flushes the Shared memory the submission's command buffers reach, as
  each commit found it: every buffer the command buffer keeps (bound, declared with `use_resource`,
  a blit's or a pass's; a buffer reached only through ranged blits counts as the byte spans those
  blits touch, or whole where more than 64 of them lie apart), the buffer under every texture over a
  Shared buffer it keeps, the image's bytes of every texture placed in a Shared heap's block it
  keeps, every heap it uses, every block declared with `CommandBuffer::declare_read_block`, and the
  bytes each Managed copy-in it carries reads. A Managed buffer with a device copy is not among
  them: its commands reach the copy, and only its copy-ins (which flush the bytes they read) and its
  synchronize (a write, below) touch the block of its bytes.
- Before the host can see the GPU's progress, it flushes the Shared memory a command buffer may
  write, then invalidates it. That happens as the command buffer completes, before its status reads
  completed, a wait for it returns or its completed handlers run, unless its final submission was
  already settled. It also happens before a shared event's value that a GPU signal raised reaches
  a listener, `SharedEvent::signaled_value` or `SharedEvent::wait_until_signaled_value`, over
  every command buffer not yet completed whose submitted segment has completed since its last
  settle. And it happens before `CommandBuffer::reached_end` first answers true ahead of the
  status, over that command buffer alone unless already settled, after which its completion does
  not settle it again. A command buffer may write: a blit's destination (the written byte span for
  ranged buffer blits and fills, or the whole buffer where more than 64 of them lie apart), a
  binding its function's interface writes, a resource it declares with `use_resource` for writing,
  a render pass's attachments and resolve targets, a visibility result buffer, a synchronize's
  buffer, and the whole Shared memory of every heap it uses; where a command may write through
  something other than its bound slots (`CommandBuffer::writes_unbound`), also every texture over
  a Shared buffer in an image of its own that it keeps. A texture over a Shared buffer among these
  counts as the whole buffer it lies over, not only its own bytes in it, and one placed in a
  Shared heap's block as its image's bytes there. A texture over a Shared buffer in an image of
  its own goes back to its buffer by a copy that the command buffer which wrote it records, so
  that command buffer is the one that may write the buffer. A block declared with
  `CommandBuffer::declare_read_block` is not written. The flush comes first because Vulkan leaves
  a range undefined when the host wrote it and it is invalidated without a flush.
- Around its own host accesses: the bytes `Texture::replace_region` stages are flushed before
  their copy; the bytes a copy stages for `Texture::get_bytes` are flushed and
  invalidated before it reads them.

Four calls of a command buffer, none with a Metal counterpart, answer what its commands reach,
on every device, whether or not its Shared memory is host-coherent. Before its commit,
`CommandBuffer::reads_unbound` and `writes_unbound` say whether a command recorded may read or
write through something other than its bound slots (an argument buffer, an address, a resource
ID, an indirect command buffer), as each pipeline state answers for its own functions
(`ComputePipelineState::writes_unbound`, `RenderPipelineState::writes_unbound`);
`CommandBuffer::wrote_block` says whether one may write a block,
by the rules above (a heap's block named by `use_heap` counts whatever its class, and every block
counts where a command may write past its bound slots); each answers true once the command
buffer is committed, or while an encoder is open. `CommandBuffer::declare_read_block` declares a
block the commands may read through no binding and write none of: the command buffer keeps it
until it retires, and where the Shared type is not host-coherent its submissions flush it and
its completion settles none of it. Unlike `use_heap`, it orders no hazard and moves no heap
texture an alias's write left stale.

Each range is widened to whole multiples of the device's `nonCoherentAtomSize`, inside the
pool's allocation, which the runtime maps whole. `Metrics::shared_flushes` and
`shared_invalidates` count the calls, `shared_flushed_bytes` and `shared_invalidated_bytes` their
bytes, and `shared_coherence_failures` the calls that did not return success; the work goes on
after one. `shared_reach_flushed_bytes`, `shared_retire_flushed_bytes`,
`shared_event_flushed_bytes` and `shared_staging_flushed_bytes` count each flush's bytes again by
the point that made it (before a submission, as a command buffer completes or its end is seen,
before a shared event's value is seen, around the runtime's own host accesses), a settle's flush at its settle's
point, so they sum to `shared_flushed_bytes`; `shared_invalidated_bytes` is the completions' and
the events' plus what `get_bytes` settled. `shared_flush_nanos` and `shared_invalidate_nanos` are
the host time inside the calls, read at each call and its return. These are the runtime's own
measures; Metal has no counterpart. On a device whose Shared type is host-coherent all eleven stay
0, and no clock is read for them.

On a device whose Shared type is not host-coherent, a range that a command buffer reaches only
through an address, with no binding or `use_resource` declaration naming its buffer, is neither
flushed nor invalidated: the consumer declares what its commands reach. The consumer's own host
reads and writes, through its own mappings (The consumer's mappings) or between those points, are
its own. [Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks) (below) take no call: a pointer import is host-coherent memory by its
type's flag, and such a device imports no dma-buf (`Limit::ImportCoherence`), whose pages the
consumer writes through its own cached mapping, which no flush reaches. [Exported blocks](SHARED-WITH-OTHERS.md#exported-blocks) and
surfaces are Private memory with no host mapping, and take none either.
