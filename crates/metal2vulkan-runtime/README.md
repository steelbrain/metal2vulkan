# metal2vulkan-runtime

The Metal API on Vulkan, with one path for every device.

Its public API holds the instance and the device; memory blocks, taken or imported from the
consumer's memory, and the buffers and heaps in them; textures, sampler states and their indices;
exported surfaces, and drawables' textures and their presents; command queues, command buffers,
events and fences; compute, blit and render encoders, with mesh draws, function tables and
indirect command buffers, and their pipeline states; the device's counters; and `floor`, the check
of a Vulkan device against the floor below.

Every fallible call returns an `Error`, and `Error::basis` says where a refusal's belief comes from:
Metal's own refusal, measured or in Apple's words, the device's lack, or this crate's own gap or cap.

## The macOS release

The runtime answers as the Metal of one macOS release, 27.3 (26C62), on every device and every
host. It reads no host's release.

### Known gaps of the macOS release

- The Metal answers in this tree are not yet re-taken on 27.3. Those of an Apple M3 Max are
  answers of macOS 27.0.1 (26A434): the conformance suite's recordings, the measurements this
  README, docs/API.md and the refusals cite, and the tables taken from them,
  `Device::pixel_format_info`'s among them. A measurement on another Mac names that Mac's release
  beside it. Where 27.3's Metal answers otherwise, the runtime answers as the measured release
  does.

## What the consumer implements

Ten of Metal's objects and getters have no counterpart here by design. The consumer implements
them over this crate's items:

- `MTLRenderPassDescriptor`'s read-back of its own fields. `RenderPassDescriptor` is a value the
  consumer fills, so what Metal's descriptor answers after its setters is the consumer's to keep.
- `MTLHeap` and its getters. A heap is a range of a block the consumer took (`HeapRange`); the
  size and alignment of a resource placed in a heap (`Device::heap_texture_size_and_align`,
  `Device::heap_buffer_size_and_align`) are this crate's.
- `MTLComputeCommandEncoder`'s `dispatchType`. `CommandBuffer::compute_command_encoder` takes it
  as its argument and keeps no getter.
- `MTLTexture`'s `cpuCacheMode`, `hazardTrackingMode` and `allowGPUOptimizedContents`.
  `TextureDescriptor` states none of them.
- The options a pipeline creation takes: `MTLPipelineOptionFailOnBinaryArchiveMiss`,
  `MTLPipelineOptionArgumentInfo`, `MTLPipelineOptionBufferTypeInfo` and
  `MTLPipelineOptionBindingInfo`. rt takes no option. Metal answers a
  reflection under every word but `MTLPipelineOptionNone`; the consumer asks the descriptor it
  makes the state of (`ComputePipelineDescriptor::reflection`,
  `RenderPipelineDescriptor::reflection`, `MeshPipelineDescriptor::reflection`), which answers
  what `MTLComputePipelineReflection` or `MTLRenderPipelineReflection` does.
- `MTLTexture`'s `parentTexture`, `parentRelativeLevel`, `parentRelativeSlice` and `shareable`.
  `Texture::new_texture_view` keeps the texture whose image the view reads and no getter, and no
  texture here is shareable; the consumer keeps the texture it made a view of and what it shared.
  A view's descriptor (its type, format, levels, slices and combined swizzle) is this crate's.
- The `label` of every object and descriptor. Nothing here keeps a label; the consumer keeps the
  label it set.
- The `device` of a library, of a function and of a visible function table. The first two are the
  translator's, which keep no device, and a table here answers none; the consumer knows which
  device it made each on.
- `MTLFunctionHandle`'s `name` and `device`. A `FunctionHandle` is the word a table's entry holds;
  the consumer keeps the function it asked with.
- A `stage` that is no one stage of a drawing or a mesh state. Metal's calls take
  `MTLRenderStages`, a set; the calls here take one `Stage`, and the consumer answers the tile
  stage and more than one stage: Metal answers nil for a handle at either, and for a table of more
  than one.
- `MTLSharedTextureHandle` and the texture opened from one. The consumer's handle names the texture
  it shared.
- `MTLBinaryArchive` and a pipeline descriptor's `binaryArchives`. The consumer keeps its archives
  in its own bundle; nothing of an archive reaches this crate.
- `MTLResource`'s `label`, `device`, `cpuCacheMode`, `hazardTrackingMode`, `resourceOptions`,
  `heap`, `heapOffset` and `isAliasable`. No buffer or texture here keeps any of them, and the
  consumer answers each from what it holds: `label` echoes the label the program set;
  `cpuCacheMode`, `hazardTrackingMode` and `resourceOptions` echo the options or descriptor the
  program made the resource with, each default resolved by the consumer; `device` and `heap` are
  the consumer's own objects, the device it made the resource on and the heap it placed it in;
  `heapOffset` is where the consumer's own placement put the resource, and `isAliasable` is what
  the consumer's own record of `makeAliasable` holds. A resource's `storageMode` is this crate's:
  a texture's descriptor states it, and a buffer's is its block's class. A memoryless texture
  takes none of its heap: plain Metal answers its `heapOffset` 0, wherever a placement heap was
  asked to put it, past the heap's end too, its `isAliasable` NO in an automatic heap and YES in
  a placement one, its `allocatedSize` 0, and leaves the heap's `usedSize` as it was (an Apple
  M3 Max, macOS 27.0.1, probe `memoryless_load_heap.m` in the conformance crate).

## Instance and device

- `Instance::new` loads the Vulkan loader, the first of the platform's standard names that the
  system's library search finds (`vulkan-1.dll` on Windows, `libvulkan.dylib` then
  `libvulkan.1.dylib` on macOS, `libvulkan.so.1` then `libvulkan.so` elsewhere), and creates the
  instance at the floor's version, with the floor's instance extensions and each extension the
  consumer names that the loader offers: the window system's, and any other it uses. Where the
  loader offers `VK_KHR_portability_enumeration`, it is enabled and portability devices are listed
  too, each checked against the floor as any other. `Instance::extensions` lists those enabled.
  `Instance::physical_devices` lists the physical devices in the loader's order.
- `Instance::with_drivers` (unsafe) is `Instance::new` with the consumer's own Vulkan loader, its
  own Vulkan drivers, or both, for a consumer that ships them (on macOS, the loader and Mesa's Mac
  driver in its bundle). The loader is given by its path and is the one loaded, with no search of
  the standard names. Each driver is given by its `vkGetInstanceProcAddr`: for a driver built for
  the Vulkan loader, the `vk_icdGetInstanceProcAddr` it exports. The instance enables
  `VK_LUNARG_direct_driver_loading` and gives the loader the list in its exclusive mode, so the
  loader loads those drivers alone, none the system installed or its variables name; where the
  loader does not offer the extension, it refuses with `Error::NoDirectDriverLoading`. An
  extension is enabled where the loader or one of the drivers lists it. The runtime searches no
  directory for a loader or a driver, reads no variable and names no driver: the consumer loads
  each driver's library and keeps it loaded while the instance lives.
- `Device::new` checks a physical device against the floor and makes one `VkDevice`. Every
  command queue, every guest process and the compositor share it. It takes one queue of the
  floor's queue family, the first that does graphics and compute, on every device: the runtime
  submits on it and the consumer presents on it, under one lock (see "Presenting").
  `DeviceOptions` carries what the consumer adds: its `BlockMappings` hook,
  and the device extensions it uses beyond the floor's. Each `DeviceExtension` names one and,
  with `DeviceExtension::with_features`, its feature structure: the members the consumer needs,
  and a test of the device's answer. The device enables it where it lists the extension and its
  answer passes, and passes over it otherwise; `Device::extensions` lists those enabled, the
  floor's first. The consumer names an extension's dependencies too. It names the core Vulkan
  features its own work needs as `ConsumerFeature`s (`SamplerYcbcrConversion` for now): the device
  enables each one it reports, once, and `Device::features` lists those enabled. It names the
  directory the device keeps its lowered functions and its pipeline cache in,
  `pipeline_cache_dir`, and the most bytes the lowerings take, `pipeline_cache_cap` (see "The
  cache directory"). With `None`, every boot lowers every function and compiles every pipeline
  cold, so a consumer should pass a directory. It states the memory ceiling it gives its helper
  for a kernel past the stage bound, `stage_memory_ceiling` (see "Kernels past the stage bound").
  It may state the most host memory the runtime holds for it, `host_memory_limit` (see "Memory
  blocks and buffers"); `None`, the default, is no limit.
- `Device::raw` gives the instance, physical device, device and queue family handles, and
  `Device::with_present_queue` runs the consumer's presents on the runtime's queue under its lock
  (see "Presenting"). The runtime keeps owning every handle.
- `Device::has_unified_memory` is true where Vulkan's device type is integrated or CPU.
- `Device::programmable_sample_positions_supported` answers `programmableSamplePositionsSupported`:
  true where the device lists `VK_EXT_sample_locations` with locations at every sample count above
  1 that `Device::supports_texture_sample_count` answers, one set for every pixel, every sixteenth
  of a pixel from 0 to 15/16, and `variableSampleLocations`. A pass then rasterizes at the
  positions its descriptor sets (`RenderPassDescriptor::sample_positions`), each coordinate taken
  to the nearest sixteenth (a tie up, at most 15/16) and each sample past the positions given at
  the pixel's corner, as an Apple M4 takes them.
- `Device::default_sample_positions` answers `getDefaultSamplePositions:count:`: the positions a
  pass of that many samples that sets none rasterizes at, Vulkan's standard sample locations,
  which are Metal's at 1, 2, 4 and 8 samples (plain Metal's answers on an Apple M3 Max, and at 8
  on an AMD Radeon Pro 5300M). A count
  `Device::supports_texture_sample_count` does not answer is `Refusal::DefaultSamplePositions`,
  where plain Metal ends the process.
- `Device::max_threadgroup_memory_length` answers `maxThreadgroupMemoryLength`: the device's
  `maxComputeSharedMemorySize` less the 4-byte vote word a kernel's partial-threadgroups variant
  may take beside its threadgroup memory, rounded down to 16, and at most Metal's 32,768. A kernel
  whose threadgroup memory, its own and the lengths set, is within it runs every dispatch, ragged
  grids included. On a device of 32,768 bytes it is 32,752, where a Mac reads 32,768. Every
  dispatch is still checked against the device's own limit, so one past the answer and within
  that limit runs as before. Unaudited: a guest that rounds the answer down to a power of two
  gets 16 KiB there, where a Mac's answer gives it 32 KiB.
- `Device::supports_function_pointers` and `Device::supports_function_pointers_from_render` are
  true on every device: a kernel's, a vertex or a fragment function's call through a
  visible-function table is a switch over the functions its state links, known when the state is
  made, and needs no Vulkan feature (see "Visible-function tables").
- `Device::read_write_texture_support` is `MTLReadWriteTextureTier2` on every device above the
  floor: Vulkan requires storage images of tier 2's four-channel and 32-bit formats, and the
  floor's `shaderStorageImageExtendedFormats` its six 8- and 16-bit single-channel ones. The
  device test `read_write_tier` reads and writes each of the 18 through `access::read_write`.
- `Device::argument_buffers_support` is `MTLArgumentBuffersTier2` on every device above the
  floor, which holds buffer device addresses and the set-1 arrays' runtime descriptor arrays,
  partial binding and update-after-bind of sampled and storage images. The device tests
  `argument_tier` read and write the writable textures an argument buffer holds, read through
  an argument buffer a kernel wrote and a Private one, read the texture of an argument buffer a
  pointer member reaches, read buffers through an argument buffer's pointer members and through a
  `gpuAddress` the CPU wrote into a buffer, and answer a buffer argument's pointer converted to
  an integer as its `gpuAddress` plus the offsets. Some forms both tiers promise are
  refused at the making of a state (the known gaps of pipeline states).

### Teardown

The runtime runs five threads per device: the block-maker, which makes the pool's allocations
ahead of need and the runtime's fixed-size internals off every caller's thread (Memory blocks and
buffers) and frees device memory, the submit thread, the completion thread, the host thread, which
runs the completion thread's rounds for what the host makes due while that thread waits on the GPU
(Queues, command buffers and events), and the reaper, which
frees the command pools the others give up, one at a time in the order given, so no
driver free runs on the completion thread. On macOS the submit, completion and host threads run at
the user-initiated quality-of-service class; elsewhere, and for the other two, a thread runs as the
system starts it. A job given wakes the reaper only while it waits, and woken it takes every job
queued. The device memory of a texture's allocation of its own and a surface plane's import goes
from the reaper to the block-maker, so every free of device memory but a call's
undo of what it made and did not use, and the teardown's, is the block-maker's, and a submission
waits behind at most one. The reaper
also makes the device's pipeline cache when it starts, writes it to the cache directory once
pipeline creation is quiet, and writes the lowerings handed to it there. While an old
generation of the cache directory is removed, a thread of the store's own does it, and ends with
the removal; the teardown waits for it. `Gauges::threads` holds the OS id of each of these threads while it runs, so a tool
can tell the runtime's own work from the threads a driver starts for itself.
A device is torn down when its last handle, and the last handle of every object made from
it, is dropped; a committed command buffer and the blocks the consumer holds do not keep it alive.
Nothing the runtime keeps for itself counts as a handle of the device: what a command buffer keeps
until it retires of the buffers, textures and sampler states it used is the object alone, without
the device's handle, so the consumer's last drop is the device's last whatever work is in flight.
Teardown stops the submit thread, which submits what is ready and ends what it holds with
`CommandBufferError::NotRun`; the completion thread retires the rest as the GPU completes it and
runs the handlers; the threads are joined and the GPU goes idle; `BlockMappings::unmap` runs for
each of the pool's allocations the consumer mapped. Teardown runs on the thread that drops the
last handle, or,
where that is a handler (scheduled or completed) or a listener, on the reaper once the handler
returns. The reaper joins every other thread before anything of the device goes; where its own
reference is the runtime's last, it frees the blocks and destroys the `VkDevice` on its own
thread, then ends, touching nothing of the device after. A call that holds a
handle of its own gives it up before another thread can drop the last: `commit` gives up the
command buffer's before the command buffer can complete. Then every block is freed and the
`VkDevice` destroyed, once the runtime's last internal reference is gone: on the thread that tore
down, or where a call still held one as it returned, in that call, which runs no consumer code
there. A last handle dropped on the consumer's thread, with no object made from the device still
held, tears the device down in that drop: every gauge reads zero as it returns. A physical device
and a device each hold their instance. Nothing relies on a static destructor or an `atexit`
handler: the consumer drops every handle before the process exits, or, where a handle is still
out, calls `Device::quiesce` and ends with `_exit` (Quiesce and exit).

`Instance::wait_until_devices_torn_down(timeout)` waits for the teardowns that run on the reaper.
It answers true once every device made from the instance has destroyed its `VkDevice`, dropped
everything it held and had the thread that tore it down joined; at once where nothing is pending;
false once the timeout passes first, and at once on a runtime thread (in a handler or a
listener). A consumer whose last handle may drop in a handler or a listener calls it before it
drops the instance or exits. The gauges are no such signal: they read zero once the `VkDevice` is
destroyed, before the instance's handle and the cache store the device held are dropped, and
before the thread that tore it down ends. After a false answer the consumer reads the device's
`Counters`, which it took before its drops: `Gauges::handles_out` is 1 while a handle of the device
is still out (its own, or one a handler or a listener holds) and 0 once the last has dropped; with
0, a thread in `Gauges::threads` is the teardown still running there.

A device the consumer dropped is never handed out again: only `Device::new` makes a `Device`, and
the runtime's threads hold the device's core, never a handle. A call that configures what has
started refuses typed, never answering Ok for nothing: every call of a committed command buffer
(`Refusal::Committed`), a call naming a block whose last handle is gone (`Error::NoSuchBlock`),
and a call that needs a runtime thread after `Device::quiesce` (`Error::Quiesced`).
`DeviceOptions` are read once, by `Device::new`.

### Counters

`Device::counters` returns a handle that stays readable after the device is gone. Its `metrics()`
are cumulative: counts, bytes and times in nanoseconds, each a total from the device's making on, so
the difference of two reads is what happened between them. A field with `max` or `longest` in its
name is the most so far, and a difference of two of those says nothing. Its `gauges()` are what is
live or held at the read, by kind of resource; every gauge is zero after teardown, and
`handles_out` is 1 while a handle of the device is out (Teardown).

The counters are relaxed atomics and are always on. An encoder counts its commands by itself and
adds them when it ends. The Rustdoc of `Metrics` and `Gauges` says what each field counts.

## Memory blocks and buffers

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
- `Device::new` makes one allocation of each class before it returns. After that the block-maker
  thread makes a class's next allocation of 16 MiB, off every caller's path, while the class holds
  no wholly free unit (an allocation of 16 MiB that no block holds), and at no other time. So a
  take of up to 16 MiB lands in memory made ahead once the block-maker thread has made it, and the
  trade is that a small take that breaks a class's last whole unit sets off an allocation beside
  the consumer's next calls. A take of up to 16 MiB that comes while that thread makes the next
  unit waits for it: an allocation of the take's own beside it would take longer, as a driver may
  hold one for the other. The thread makes a unit a take waits for before its other
  work and beside any submit call. Where the thread is inside a free or another make, or its make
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
  usage, swizzle and sample count (at most 1,024; a refusal is asked again). So a descriptor of a
  class made before asks the device nothing; its extent, levels and layers are compared at each plan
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
  so no take would have asked for a block; the first block stays, and so does a block that holds the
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
  it. The command buffers stay. A pause of less than 10 seconds costs nothing, nor does a program
  that needs as many recorders at least once in each window. The first frame after a longer pause
  has the driver allocate that memory again, about 0.1 ms a command buffer on an Apple M3 Max
  (KosmicKrisp 26.3.1, beside other work): a frame of 8 command buffers took 4.2 to 5.0 ms in place
  of 3.2 to 3.5 ms, one of 20 took 7.7 to 9.0 ms in place of 5.2 to 5.6 ms, and one of 32, from one
  recorder, four or eight, 7.2 to 10.2 ms in place of 3.3 to 4.8 ms (medians of two runs of 40).
  On an RTX 2080 (NVIDIA 620.85.02) it costs nothing that shows: a frame of 40 command buffers, 32
  of whose recorders had released, took 2.30 ms in place of 2.31 ms.
  `Metrics::recorder_releases` counts the recorders reset so, those of a burst past the 48
  included.
- An allocation (one of the pool, a texture's own, a parameter ring block, a staging region, the
  zero source or an execution's preprocess region (Indirect command buffers); an import or an export
  makes its call once) whose call in its own memory type fails for want of memory (out of device
  memory; one the host maps, out of host memory too; or the device's `maxMemoryAllocationCount`
  reached, below) first has the pool free its idle allocations whose work completed, at once,
  whatever their age, each class's reserve kept and no work waited for, and what textures, surface
  imports and the parameter ring gave back that the block-maker thread has not taken up. The call
  frees them itself, on its own thread: on the consumer's thread, inside the consumer's call (a
  take, a new texture, a `set_bytes`, a draw, a `replace_region`), and the block-maker thread's in
  its own pass for its own makes; then it waits for the frees of the pool's that another thread had
  begun to end, of idle memory or of memory given back to the block-maker thread. Where any free of
  the pool's ended after the first call began (its own pass's, one in flight as it failed, or one
  that ended between), the call is made once more in the same type (`Metrics::allocation_retries`,
  and `allocation_retries_made` for those that went); only where that fails too does a Private
  allocation out of device memory spill (below), and any other fail with the call's error. Where
  none did, no second call is made. The consumer's call so spends its own thread on those frees,
  each idle allocation's `BlockMappings::unmap` and `vkFreeMemory`, each free after the submits it
  waits out as the block-maker thread's do (Known gaps of memory blocks), and only where its
  allocation already failed.
- A Private allocation takes the device-local Private type. Where that allocation itself fails
  out of device memory (never a budget poll), it takes the next memory type the resource allows,
  in the device's order: `BlockInfo::device_local` is false for such a block, and
  `Gauges::spilled_bytes` counts the bytes until they are freed. A spilled allocation is freed
  once its last block is given back, so the next tries device-local memory again; one that the
  block-maker thread made ahead of need on a full device, and that no block landed in, goes by the
  idle rule once a device-local allocation of 16 MiB of its class is idle beside it. Textures are not
  placed in a spilled block: a texture then takes an allocation of its own, which spills in the
  same way where the image allows another type. A Managed buffer's device copy that the consumer
  places in a spilled block is still its second copy, so `did_modify_range` and a GPU write keep
  Metal's two-copy rule.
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
  copies into, has an image a pass could render to, and is cleared. This is the runtime's answer, not Metal's rule: Metal does not say what a new
  texture holds (`newTextureWithDescriptor:` is "Allocate a new texture with privately owned
  storage."). The runtime answers zero because programs read textures they never wrote, an Apple
  M3 Max answered zero for new Shared and Managed textures, and zero is the one answer that cannot
  show a program bytes something else left in the device's memory. The clear runs on every device,
  and its cost stays visible: `Metrics::texture_clears` and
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
  their bound (above) included, and makes nothing ahead of need
  until the next event. It keeps the reserve (below) of a class that holds a block, and the first
  staging region while the device holds a block of the pool (a block the consumer took, a texture
  block, or one of the runtime's own): at most 16 MiB a class and 16 MiB of staging, 48 MiB a
  device, kept through the quiet. So the take that ends a quiet second, of up to 16 MiB in a class
  that holds a block, lands in memory made ahead, and the copy that ends it finds the first
  region. A class that holds no block gives its reserve back, and a device that holds none its
  first region; the first take of such a class after a quiet second, and the first copy after one
  with no block held, make their memory on their own thread: on a Radeon 780M (RADV, Mesa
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
  its last call and its work's end; while it holds a block, the reserve of each class it holds
  one of and the first staging region stay (at most 48 MiB). A command
  buffer that may reach past what it keeps and waits at an event
  (`CommandBuffer::encode_wait_for_event`) holds every such free released after its commit until it
  retires, as a free waits for those command buffers committed before it in commit order; one that
  reaches only what it keeps holds none (Known gaps of memory blocks). The harness's own rows
  hold the rule: `idle_frees`, with no commits, the first free to begin within 25 ms past the
  quiet second after the last take, none before it; `idle_frees_under_commits`, with a commit
  every 2 ms, so the device is never quiet, each free to begin only once 1,024 events have passed,
  within 12 more; and `slow_reuse`, long lengths given back and taken again every 300 ms, then
  with a command buffer in flight for 1.2 s, to make each length once and free none. It
  frees between the allocations it makes, never beside one. While the device is in use, and
  through a quiet second while the class holds a block, each class keeps a reserve that the idle
  rule does not free: its last idle 16 MiB allocation in the
  order the allocations were made, its wholly free unit, one that did not spill where it has one.
  Takes land in the first allocation with
  room, so they reach the reserve last, and a class whose other idle allocations are due holds
  that one wholly free unit and no other. A long allocation, which a take longer than 16 MiB made
  for itself, is never the reserve. Idle long allocations of a class hold at most 256 MiB while the
  device is in use: past it the block-maker thread frees the oldest of them once the work
  committed before it went idle retired, whatever its age, one a pass, and never the newest, so a
  program that takes one long length again each frame keeps it (`IdleFrees::over_bound`).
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
  flight (Set 1 and index grants), a released texture's image while an upload or a command buffer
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
  enqueued ahead and not committed, scheduled handlers, an earlier submission, or memory. The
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
- `Device::new_buffer(block, offset, length, zero_from)` makes a `Buffer`: a view of the range,
  with no Vulkan object of its own. Its `gpu_address` is the block's address plus the offset, and
  its `contents` the block's mapping plus the offset, or `None` in a Private block. `zero_from`
  zeroes the buffer's bytes from that offset in it to its end: `Some(0)` all of them, as
  `newBufferWithLength:options:` does, and `None` none, for a buffer placed in a heap (Metal does
  not zero heap memory) or one whose bytes the consumer writes itself; an offset at or past the
  length zeroes nothing. A Shared range is zeroed through the mapping, before the call returns; a
  Private one by a GPU fill of exactly the range, recorded into the upload of the next commit,
  which goes ahead of every command buffer committed after the call; the last upload of its
  submission ends with a barrier that orders the fill before every
  later command (a copy into the buffer among them), and the upload holds the block until it
  completes. `Metrics::bytes_zeroed` counts the bytes. A length of 0, a length
  past `MAX_BUFFER_LENGTH` (2 GiB) and a range past the block are refused, as Metal answers nil for
  each.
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
  at the next commit, whatever its encoders name, as Metal's device copy holds a buffer's bytes from
  its making. `Buffer::did_modify_range(start, length)` names a range changed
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
  the texture (Textures), counted in `Metrics::over_copies` and `Metrics::over_copies_captured`. A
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

### Replaying a block's address

A device address a guest holds outlives nothing on a Mac: Metal gives no way to ask for a
buffer's `gpuAddress` again in a later process. For a consumer that ends its process and starts
another under the same guest (a VM's suspend and resume), rt takes a block of the pool again at
the device address it had, and imports dma-bufs again at the address an import had, through
Vulkan's `bufferDeviceAddressCaptureReplay`, on a device that
enables it (Chosen by a query, "Capture and replay"):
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
- `Block::capture_info` reads a block's `BlockCaptureInfo`: its class, its allocation's length,
  its offset there, its length, its device address, its allocation's two opaque capture
  addresses, and whether it is an import, whose memory has no such address. It is plain data, which
  the consumer keeps across the process's end. A block whose address is not taken again is refused
  naming why (`Refusal::Unreplayable`): an exported block (`Unreplayable::Exported`), a dma-buf's
  import off the granule (`Unreplayable::ImportLength`), one that found the device's sparse address
  space full (`Unreplayable::AddressSpace`), and any other import (`Unreplayable::Imported`). So a
  consumer learns that one lives while the guest still runs. Every block's is refused on a device
  without capture and replay (`Limit::NoCaptureReplay`).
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
  texture's image held is saved and given back by its own calls (A texture's contents, saved and
  restored).
- An import made anew by the plain calls, as on Mesa's Intel driver, which replays none, has another
  address, so the consumer rewrites every address of it that its guest kept; a texture made over it
  at the index it had keeps its resource ID.
- An indirect command buffer and a visible function table made in a block the consumer names
  (`Device::new_indirect_command_buffer_in`, `ComputePipelineState::new_visible_function_table_in`)
  have their `gpuResourceID` at the block's address plus the offset, so they come back with the
  block. The consumer makes the object again at its place, with the same descriptor, and then puts
  its bytes back: making it writes null entries, or reset commands in the upload of the next commit.
  A table's bytes hold no address, and call the same functions in a state of the same linked
  functions in the same order. An indirect command buffer's hold device addresses and nothing else
  of the device: its commands draw as they did where every buffer they name is at its address, and
  the device's indirect command zeros are at theirs, which a slot nothing is bound to and a command
  that reads no index name. `Device::indirect_command_zeros` answers the capture of the zeros
  (`None` for a device that made no indirect command buffer, which makes nothing), and
  `Device::replay_indirect_command_zeros(capture, identity)` takes them again, with the captured
  blocks and before the device's first indirect command buffer (`Refusal::IndirectCommandZeros`
  otherwise); they read zero in every command buffer committed after it.
- A Managed buffer with a device copy owes that copy what waits for a commit that names the
  buffer: the ranges `didModifyRange:` named and no commit took, or one took whose command buffer
  ended without running, a new buffer's first bytes, and the copies back of the GPU's writes to
  textures over the buffer in images of their own.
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
  a scheduled handler, and in a completed handler or a listener while work is in flight; it answers
  the loss on a lost device, and `Error::Quiesced` after a quiesce.

### The consumer's mappings

A consumer that maps the pool's memory itself, into a guest for instance, passes
`DeviceOptions::block_mappings`. Its hooks run per allocation, not per block:

- `BlockMappings::map(allocation)` runs once for every allocation of the pool, before any block of
  it goes out, with the allocation's number, class, length, device address and host mapping, and
  the host time its make began with the make's length (`make_start`, `make_nanos`). It runs where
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
- Neither runs under the pool's lock, calls into the runtime or drops a runtime handle. Imported
  blocks are not the pool's, and neither runs for them. An allocation made after a quiesce is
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

### Shared memory's coherence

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
  each commit found it: every buffer the command buffer keeps (bound, declared with
  `use_resource`, a blit's or a pass's), the buffer under every texture over a Shared buffer it
  keeps, the image's bytes of every texture placed in a Shared heap's block it keeps, every heap
  it uses, every block declared with `CommandBuffer::declare_read_block`, and the bytes each
  Managed copy-in it carries reads. A Managed buffer with a device copy is not among them: its
  commands reach the copy, and only its copy-ins (which flush the bytes they read) and its
  synchronize (a write, below) touch the block of its bytes.
- Before the host can see the GPU's progress, it flushes the Shared memory a command buffer may
  write, then invalidates it. That happens as the command buffer completes, before its status reads
  completed, a wait for it returns or its completed handlers run. It also happens before a shared
  event's value that a GPU signal raised reaches a listener, `SharedEvent::signaled_value` or
  `SharedEvent::wait_until_signaled_value`, and then it covers every command buffer committed and
  not yet completed. A command buffer may write: a blit's destination, a binding its function's
  interface writes, a resource it declares with `use_resource` for writing, a render pass's
  attachments and resolve targets, a visibility result buffer, a synchronize's buffer, and the
  whole Shared memory of every heap it uses; where a command may write through something other
  than its bound slots (`CommandBuffer::writes_unbound`), also every texture over a Shared buffer
  in an image of its own that it keeps. A texture over a Shared buffer among these counts as the
  whole buffer it lies over, not only its own bytes in it, and one placed in a Shared heap's block
  as its image's bytes there. A texture over a Shared buffer in an image of its own goes back to
  its buffer by a copy that the command buffer which wrote it records, so that command buffer is
  the one that may write the buffer. A block declared with `CommandBuffer::declare_read_block` is
  not written. The flush comes first because Vulkan leaves a range undefined when the host wrote
  it and it is invalidated without a flush.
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
the point that made it (before a submission, as a command buffer completes, before a shared
event's value is seen, around the runtime's own host accesses), a settle's flush at its settle's
point, so they sum to `shared_flushed_bytes`; `shared_invalidated_bytes` is the completions' and
the events' plus what `get_bytes` settled. `shared_flush_nanos` and `shared_invalidate_nanos` are
the host time inside the calls, read at each call and its return. These are the runtime's own
measures; Metal has no counterpart. On a device whose Shared type is host-coherent all eleven stay
0, and no clock is read for them.

On a device whose Shared type is not host-coherent, a range that a command buffer reaches only
through an address, with no binding or `use_resource` declaration naming its buffer, is neither
flushed nor invalidated: the consumer declares what its commands reach. The consumer's own host
reads and writes, through its own mappings (The consumer's mappings) or between those points, are
its own. Imported blocks (below) take no call: a pointer import is host-coherent memory by its
type's flag, and such a device imports no dma-buf (`Limit::ImportCoherence`), whose pages the
consumer writes through its own cached mapping, which no flush reaches. Exported blocks and
surfaces are Private memory with no host mapping, and take none either.

### Imported blocks

A no-copy buffer (`newBufferWithBytesNoCopy:length:options:deallocator:`) is the memory it was made
over. The consumer imports that memory as a block and places the buffer in it with
`Device::new_buffer`, as in a block it took. There are three calls: one per handle, and one for
pages that take several dma-bufs; which to try first, and what to do where they refuse, is the
consumer's.

- `Device::import_host_memory(pointer, len, release)` (unsafe) imports host memory by its address
  (`VK_EXT_external_memory_host`), at a multiple of the device's
  `minImportedHostPointerAlignment`, into the first memory type the pointer's query offers that is
  host-visible and host-coherent and that the buffer's requirements list. The block's `contents`
  is the pointer. The pages are pinnable host memory: anonymous memory, or a mapping of a file (a
  memfd's among them). Pages the consumer maps through a dma-buf's fd go through `import_dma_buf`
  instead. On NVIDIA's Linux driver (620.70.06, an RTX 3090), a pointer into a mapping of a
  udmabuf is refused with `VK_ERROR_OUT_OF_DEVICE_MEMORY` in each type its query offers, and the
  process's later allocations fail too: a device-local one after either refusal, and a host-cached
  one after the refusal in the host-cached type. Its memory is freed, and `release` runs, only once
  a submission begun after the import was made has completed (Settled imports, below).
- `Device::import_dma_buf((fd, bytes), length, release)` (unix) imports `bytes` of a dma-buf as a
  block of `length` bytes (Padding, below)
  (`VK_EXT_external_memory_dma_buf`) only on a device whose Shared memory type is host-coherent,
  and only into a host-visible, host-coherent type the buffer's requirements list, chosen once
  from the fd's query (`vkGetMemoryFdPropertiesKHR`). The query's first type is the driver's word
  for where such an import lives. Where it is a host-visible, host-coherent type the requirements
  list, the import takes it. Where it is device-local, the import takes the first type the query
  offers that the requirements list and that is device-local, host-visible and host-coherent, in
  that first type's own heap. Anything else is refused. A device whose Shared type is not
  host-coherent (Shared memory's coherence) refuses every dma-buf with `Limit::ImportCoherence`,
  whatever its query offers; anything else is `Limit::ImportType`; nothing is imported after
  either. It takes the fd (the consumer's
  dup): after `Ok` the driver owns it; after a refusal or a failed query the runtime closes it, as
  no driver was given it; after a failed import it closes it only where it still names the same
  file, as a driver may have closed it and the number may name another file since. The block's
  `contents` is `None`: the consumer reaches the pages through its own mappings.
- `Device::import_dma_bufs(chunks, length, release)` (unix) imports several dma-bufs, each fd with
  its length, as one block of `length` bytes over them in order, for pages more than one dma-buf holds (a udmabuf takes
  a bounded number of a memfd's ranges). Each length is a multiple of `Device::dma_buf_granule()`,
  where the consumer cuts the pages, the last padded; the granule is `None` where the call refuses
  (`Limit::NoImport`). The block's buffer is one sparse buffer (`VK_BUFFER_CREATE_SPARSE_BINDING_BIT`)
  with each dma-buf's import bound at its offset, so the block's `gpu_address` and its buffers run
  across the dma-bufs as over one range, and its `contents` is `None` as for one dma-buf. Each fd
  takes the dma-buf rule's type of the sparse buffer's types, and every fd the same one; a device
  whose Shared type is not host-coherent refuses them with `Limit::ImportCoherence`. One
  `vkQueueBindSparse` on the runtime's queue binds the imports (`Metrics::sparse_binds`); the call
  does not wait for it. Vulkan orders no sparse bind against command buffers, so the runtime's next
  `vkQueueSubmit2` waits for it, once: a semaphore wait orders every later command in submission
  order. A block given back waits in the block-maker thread's queue until the bind's timeline
  reads its value (`vkGetSemaphoreCounterValue`, read again each millisecond while it waits, as no
  retirement follows a bind that no submission waited for; `Metrics::sparse_bind_reads` counts
  the reads that found it waiting) or that read answers `VK_ERROR_DEVICE_LOST`, and the thread
  frees other things meanwhile; a loss the runtime only learned of (the consumer's report, a
  submission's failure for want of memory) ends no wait, as the driver may still run the bind.
  Then the buffer goes, each import is freed, and `release` runs after the last. The
  longest such wait is recorded in `Metrics::sparse_bind_pending_max_nanos`. Each dma-buf's import is one allocation, counted
  in `Gauges::imports` and `Gauges::blocks`. The fds are taken as `import_dma_buf` takes its one.
  While it lives, each import adds to every submission's host time what one `import_dma_buf`
  block adds: on the Radeon 780M (RADV, Mesa 26.2.6, without the validation layer) an empty
  submission took 7.09 µs with no import, 22.18 µs beside one block over 40 dma-bufs (0.377 µs a
  dma-buf) and 22.12 µs beside 40 blocks of one (0.376 µs an import); on the RX 550, 0.353 and
  0.354 µs; on lavapipe none measured. That cost is the driver's: the runtime's own part is the
  next submission's one wait for each bind, and one atomic read a submission on a device that
  offers the call, with blocks live or not.

Each call returns the block and the index of the memory type it imported into, and refuses before
any allocation is attempted.

On Windows, nothing may store to the pages while `import_host_memory` runs: no CPU store, through
any mapping of them, and no write by a command buffer that reaches them through an earlier import.
The import rewrites byte 0 of each 4 KiB page it covers with the value it read there a moment
before, so a write to that byte in between is lost, and no error says so. The consumer holds its
writers, a guest's CPUs among them, from before the call until it returns, at a second import of the
same pages too. Writes before the call, and from its return on, are kept. The runtime adds no
write of its own to pages it is importing; what it writes through an earlier import of them is what
the consumer's calls and command buffers ask for (a zeroed `Device::new_buffer`,
`Texture::replace_region` of a texture over a buffer), and is held with them. Measured with Vulkan
alone on a UHD 630 (Intel's Windows driver 101.2140): CPU and GPU writes to byte 0 were lost during
the import, and no CPU write was lost at the pointer's query, while the import lived, used and
idle, or at its free. Under Linux the same program lost no write, CPU or GPU, on a Radeon 780M
(RADV) or an RTX 2080 (NVIDIA 620.85.02).

Padding: the memory a guest names seldom ends at a multiple of the granule, so the calls for
dma-bufs take the block's own `length` apart from the dma-bufs' bytes. The bytes past it, fewer than
a granule, are the consumer's, which backs them with pages the guest does not own. The block's
length ends every buffer placed in it (`Refusal::BufferPastBlock`), so it ends every descriptor and
every length the runtime pushes: a shader's read past a buffer over the whole block reads zero, not
the padding (Bound kernel buffers has the bytes a rounding admits, none where the block's length is
a multiple of 4). A length of 0, past the dma-bufs' bytes, or a granule or more below them is
refused (`Refusal::ImportLength`). The memory gauges count the bytes imported.

On a device that replays an import's address (Replaying a block's address), one dma-buf's import of
a multiple of the granule is bound into a sparse buffer too, by one bind the call does not wait for,
as several's are. All else of it is as with a plain buffer: its memory is the one import, a texture
over it lies in place where it did, and its copies are the same (`import_overs`). It costs
the call and the drop more, once each an import. Timed in the runtime itself, the build before the
sparse form against the one with it, in arms that took turns in one job a card with nothing beside
it, the medians of 300 imports a round over 6 or 8 rounds, in microseconds, plain and then sparse, on
RADV of Mesa 26.3.2; a drop is timed until the consumer's `release` runs:

| Dma-buf | RX 7900 XTX | RX 550 | 780M (Phoenix) |
|---|---|---|---|
| 64 KiB, imported | 17.0, 25.2 | 17.1, 30.9 | 19.0, 29.9 |
| 64 KiB, dropped | 7.6, 11.2 | 7.6, 11.2 | 7.8, 11.2 |
| 1 MiB, imported | 16.6, 30.0 | 17.1, 32.0 | 18.0, 28.3 |
| 1 MiB, dropped | 7.4, 14.4 | 7.4, 11.8 | 7.5, 11.5 |
| 16 MiB, imported | 20.5, 30.2 | 20.8, 45.5 | 21.6, 31.2 |
| 16 MiB, dropped | 15.7, 22.1 | 15.7, 22.9 | 15.6, 22.2 |

Nothing else moved past the rounds' spread on any of the three: an empty command buffer's and a
small fill's commit, their time to completion and bursts of them, beside 0, 1 and 40 live imports;
and the GPU's copies of 16 and 64 MiB out of an import and its scattered and in-order shader reads
of one, within 1%.

On Linux 6.11 to 7.1 a udmabuf made over the pages of a large folio is malformed: one of its entries
is a 4 KiB page at an offset past that page's size, and the AMD kernel driver's import of it then
binds other pages than the buffer's. Linux 7.2 fixes it. So a consumer hands `import_dma_buf` or
`import_dma_bufs` a udmabuf over such pages only on Linux 7.2 or later. The runtime does not check
this, and cannot: it reads no kernel version.

The granule is the alignment in which the device binds a sparse buffer's memory, rounded up to the
host's page, offered where the device has `sparseBinding`, the runtime's queue family binds sparse
memory, a sparse buffer of the floor's usage imports a dma-buf with no dedicated allocation, and
such a buffer takes every host-visible, host-coherent type a plain one takes, so that wherever
`import_dma_buf` takes a type for an fd, `import_dma_bufs` takes the same. Measured: 64 KiB on the
Radeon 780M and the RX 550 (RADV, Mesa 26.2.6) and 4 KiB on lavapipe; none on the Iris Xe (ANV,
Mesa 26.2.6) and the RTX 3090 (NVIDIA 620.70.06), whose sparse buffers import no dma-buf. A
device's live sparse buffers stay within its `sparseAddressSpaceSize` (2 GiB on lavapipe), past
which the call is `Limit::SparseAddressSpace`.

The no-copy imports have no read-only form: `import_host_memory` takes pages mapped readable and
writable, and Vulkan defines no read-only import. Metal's private read-only option (bit 24 of
`MTLResourceOptions`, not in the public header) so has no counterpart here: over pages a consumer
imports, a GPU write reaches them, where Metal drops it.

The two rules differ because a failed dma-buf import is not harmless: on NVIDIA's Linux driver
(620.70.06, an RTX 3090) one failed dma-buf import into a later type the query offered broke every
later allocation of that type, the Shared type among them, so the dma-buf rule makes one choice and
one import, never trying a type after another, and takes a later type only of the first type's own
device memory. On the RTX 2080 and the RTX 3090 (620.70.06, and the 2080 on 620.85.02) a udmabuf's
query offers type 0, which has no property flag, and type 4, host-visible, host-coherent and
host-cached, both of the host heap; the RTX 5080 Laptop (615.71.09) offers its type 0, with no flag,
and its type 3, host-visible, host-coherent and host-cached, both of the host heap. The first is
neither a coherent type nor device memory, so the import is refused there. An import into that
first type itself was measured: on the RTX 2080 (620.85.02) it took at 4 KiB and at 64 KiB, and on
the RTX 5080 Laptop (615.71.09) it took at 64 KiB and failed at 4 KiB with
`VK_ERROR_OUT_OF_DEVICE_MEMORY`, the kernel logging nothing of it. No query tells the lengths the
driver imports into that type from those it fails, so the rule does not take it either.

They differ in coherence too. A type's `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` speaks only for the
mappings Vulkan makes (`vkMapMemory`); Vulkan promises nothing for writes outside them, and the
consumer writes a dma-buf's pages through its own cached mapping. No Vulkan query says whether a
driver's GPU mapping of a dma-buf from another driver sees the CPU's caches. So the dma-buf rule's
coherence condition is a proxy: the Shared type's flag, which tells whether the device's
host-cached memory is coherent. Where it is not, the rule refuses every dma-buf
(`Limit::ImportCoherence`), which errs to the safe side: there the pointer import of the same pages
(`import_host_memory`) is coherent by its type's flag. On one such device, a Meteor Lake GPU under
Mesa's Intel driver and the i915 kernel driver (read in the sources of Mesa 26.3.1 and Linux 7.3,
not run), the fd's query offers a write-combined, host-coherent type first, and the kernel driver
maps a dma-buf from another driver with no cache coherency, so the GPU can read bytes older than
host writes still in the CPU's cache; its pointer import is snooped. The rule is verified by its
unit test over that device's memory types; on a device of that shape the refusal is expected, and
no device of ours has that shape, so none meets it. Where the Shared type is coherent, as on every
device of ours, the proxy refuses nothing, and a dma-buf's coherence there rests on the driver.
rt takes a write to an imported dma-buf's pages, made through another mapping of the same pages,
as a host write to that memory. rt imports a dma-buf only into a host-visible, host-coherent
memory type, on a device whose Shared type is host-coherent, and refuses otherwise
(`Limit::ImportCoherence`, `Limit::ImportType`), so no flush or invalidate is owed.

The host-memory rule takes the first host-visible, host-coherent type offered:
where RADV (Mesa 26.2, an RX 7900 XTX) refused the pages of a shared mapping of a memfd at the
import, its Shared allocations and a dma-buf import still worked after it. A device that does not
list a handle's extensions, or whose buffers do not import it, refuses that call with
`Limit::NoImport`, and an address or length off the device's alignment is `Limit::ImportAlignment`.

An imported block is Shared, and is the whole of an allocation of its own, whose number
(`BlockInfo::allocation`) no hook is told of. Each import is one `VkDeviceMemory` allocation and
counts against the device's allocations; `Gauges::imports` counts those live. The block lives
until its last handle and its last buffer, command buffer or upload are gone, and every command
buffer committed before then that may reach past what it keeps has retired (one may reach it by
address alone; Memory blocks and buffers); then the block-maker thread frees its memory, which
ends the import, and runs `release`, Metal's deallocator, after it (at teardown, on the thread
that tears down). Neither `BlockMappings` hook runs for an imported block.

Settled imports: an import of host memory is freed, and its `release` runs, only once a submission
with a command buffer, begun after the import was made, has completed. The submission of the work
that used the block is one, and so is any other of the device's, so an import the GPU used waits
for nothing more. For one given back that no submission followed, the block-maker thread makes a
submission of its own as it meets it, one command buffer with one barrier, counted in
`Metrics::import_settles` and not in `Metrics::submissions`. Imports given back together share it,
no handler runs for it, and the thread looks for its completion each millisecond without waiting
in the driver. `Metrics::imports_held` counts the imports given back before any such submission had
completed, and `Metrics::imports_held_max` and `Metrics::imports_held_bytes_max` the most of them,
and of their bytes, held at once. The submission completes behind the work already on the queue, so
a `release` can wait for work committed after its block was given back; a consumer signals no event
that such work waits for only from the `release`. Where that submission fails for want of memory,
the thread makes it again at its next look; the teardown makes it a hundred times at most, a
millisecond apart. Where the device is lost, the memory is freed and `release` runs at once.
`Device::quiesce` frees what was given back before it, and the device's teardown the rest, so no
`release` is left once the last handle's drop returned. The rule is the same on every device, as no
Vulkan query names the drivers that need it: Intel's driver for Windows (101.2140, on a UHD Graphics
630) loses the device where the pages of an import that no completed submission followed are
unmapped within some tens of microseconds of its making, with other work in flight or before the
queue's first submission, though `vkFreeMemory` has returned.

Each live import costs every submission host time in the driver, whether that submission uses it
or not. On Mesa's AMD driver (RADV), every imported or exportable allocation is on a device-wide
list that each `vkQueueSubmit2` hands to the kernel, and the kernel checks every entry at every
submission. The runtime's own pooled blocks are not exportable, so they are not on that list. On
Mesa's Intel driver with i915 (ANV), every allocation, pooled or imported, is in every submission's
list; that is read from Mesa's source, not measured. Measured with 1 MiB imports held idle beside a
recorded play, without the validation layer:

| Device | None added | 450 dma-bufs added (`import_dma_buf`) | 450 host pointers added (`import_host_memory`) |
|---|---|---|---|
| Radeon 780M (RADV, Mesa 26.2.6, Linux 7.3.3) | 20.6 µs | 243.1 µs | 1,458.5 µs |
| A second Radeon 780M, same driver | 48.8 µs | 273.7 µs | 1,583.0 µs |
| RTX 2080 (NVIDIA 620.70.06) | 24.9 µs | not imported | 27.5 µs |

Each figure is the time of one `vkQueueSubmit2` call. On the 780M a dma-buf costs about 0.5 µs a
submission, almost all of it in the kernel. A host-pointer import costs 3.2 to 3.4 µs a submission
for 1 MiB, as the kernel walks its pages at each submission. On the RTX 2080, 450 host-pointer
imports add about 0.006 µs each, inside the spread of the runs with none, and its dma-bufs are
refused by the dma-buf rule above. A buffer placed at an offset in a block it shares with others
(`Device::new_buffer`) adds nothing to a submission. So a consumer keeps its imports few and large.
Not measured: the RX 7900 XTX, the Iris Xe, and imports of other sizes.

On a guest's own work the cost shows in the wall time and the submitting thread's CPU time, not in
the score. A guest's compute benchmark ran on a Radeon 780M (RADV, Mesa 26.2.6) twice in each of
two arms. On the device's own answer, unified memory (it is an integrated GPU), the guest makes
no-copy buffers over its own memory, and about 800 imports are live at the most, about 310 of them
dma-bufs. On the other answer, given by a probe for this measurement alone, the guest makes Managed
buffers instead, and about 120 imports are live at the most, one of them a dma-buf. First run, then
second:

| Guest's buffers | Imports live at most | Time in each `vkQueueSubmit2` | Submitting thread's CPU time | Scored pass | Score | The runtime's Shared and Private memory at peak, by its gauges |
|---|---|---|---|---|---|---|
| No-copy | 802, 795 | 0.832, 0.803 ms | 12.99, 12.74 s | 174.4, 172.9 s | 21,711, 21,996 | 988, 821 MiB |
| Managed | 118, 148 | 0.119, 0.114 ms | 2.34, 2.29 s | 162.4, 163.3 s | 22,164, 22,003 | 3.31, 3.34 GiB |

Between the arms' means, the submitting thread's CPU time differs by about 10.5 s and the scored
pass by about 10.8 s; the score differs by 1.1%. By the runtime's gauges the Managed arm holds about
2.3 to 2.5 GiB more Shared and Private memory at its peak; that is new host memory, since the
no-copy arm's imports are the guest's own pages. The driver's own total of device memory counts
those imports, and reads 2.36 and 2.25 GiB against 3.66 and 3.69 GiB, about 1.4 GiB more.

A texture over a buffer in a dma-buf's one import (`import_dma_buf`) is in place, as over a
Shared block of the runtime's own (Textures), on a device that offers a linear image for a
dma-buf import without asking a dedicated allocation. Of the devices run, that is lavapipe alone;
the Radeon 780M and the RX 7900 XTX (RADV) take the explicit image below, and the others are in
Known gaps of memory blocks. Its image is the device's linear image made for
the dma-buf (`VkExternalMemoryImageCreateInfo`), bound in the import's memory at the texture's
place, in the import's memory type. It needs three things. First, the external image query
(`vkGetPhysicalDeviceImageFormatProperties2` with `VkPhysicalDeviceExternalImageFormatInfo` for the
dma-buf, of the linear tiling, format, usage and flags) answers the handle importable, compatible
and not dedicated-only, at the texture's extent. Second, the image meets the layout, alignment and
feature tests of any texture over a buffer in place. Third, the device enables
`VK_EXT_queue_family_foreign`. Such an image is made undefined, as Vulkan requires of an image for
imported memory (`VUID-VkImageCreateInfo-pNext-01443`). Its move home, in the upload ahead of the
next commit, is the acquire from the foreign queue family (`VK_QUEUE_FAMILY_FOREIGN_EXT`) of the
image, from the general layout to the general layout, and of the buffer's range under it, in one
barrier. It is counted in `Metrics::external_acquires`, and the texture in
`Metrics::textures_in_place_over_imports` at its making. Vulkan's external resource sharing keeps
the bytes through it: "To make the contents of the underlying memory accessible in the destination
instance or API, applications must ... Acquire exclusive ownership in the destination instance or
API". The acquire's old layout is the general layout, the one the runtime's own hand-overs name (The
hand-over contract), in which a linear image and the buffer are host-accessible aliases that read
the bytes alike (section 12.11), because Vulkan's note on such an acquire says "the layout specified
as part of this transition will be the true initial layout of the image. The undefined layout
specified when creating it is a placeholder", and no layout is implied for a dma-buf (Table 17 lists
Direct3D 11 handles alone). The first acquire names the general layout although the runtime has
released nothing yet and the image was made undefined: for a Direct3D 11 plane, section 12.10.1 with
Table 17 gives that layout, but no sentence of the spec names one for a dma-buf, so the first
acquire's old layout is general by the same convention as the later ones (Known gaps of memory
blocks); the undefined layout there would discard the bytes. No command names an image made with
external memory info in the preinitialized layout: Vulkan names that layout as one an image is made
in, which such an image may not be (`VUID-VkImageCreateInfo-pNext-01443`), and, under its memory
aliasing, as the old layout of a move after host writes through an alias. The buffer's range is in
the barrier because an acquire of the image alone would leave undefined "the contents of any portion
of another resource which aliases memory that is bound to" it. From then on, the image stays in the
general layout, a host-accessible alias of the buffer, as in place over a Shared block. A second
texture over the same bytes acquires them again at its own move home.

Where the device makes no such linear image for the texture (the external image query refuses the
dma-buf handle with linear tiling, answers it dedicated-only, or falls short of the texture's
extent, or the linear tiling lacks a feature the texture's uses need), the texture is in place as
an explicit `DRM_FORMAT_MOD_LINEAR` image on an import of its own of the same dma-buf. That takes
four things more. First, the device enables `VK_EXT_image_drm_format_modifier`. Second, its
modifier list for each format the image takes (`VkDrmFormatModifierPropertiesList2EXT`) holds
`DRM_FORMAT_MOD_LINEAR` with one memory plane, whose tiling features keep each use the texture's
optimal tiling holds. Third, the external image query for the dma-buf with that modifier
(`VkPhysicalDeviceImageDrmFormatModifierInfoEXT`) answers the handle importable and compatible at
the texture's extent; an answer of dedicated-only is no bar, since the image always has an import
of its own. The block holds a duplicate of the dma-buf's fd: `import_dma_buf` keeps one while the
block lives on a device that enables both that extension and `VK_EXT_queue_family_foreign`, so
each such block holds one more open fd of the process, closed when its import is freed after its
last texture. The image's one plane is the texture's place in the dma-buf, its rows
`bytes_per_row` apart (`VkImageDrmFormatModifierExplicitCreateInfoEXT`). A plane that ends past the
dma-buf (its place plus its height of rows at that pitch), though the texture's last row ends
within it, is the counted copy (`OverCause::PlaneLayout`) before the image is made. The driver
judges the layout when the image is made, and one it refuses
(`VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`) is the counted copy too. Once made, the
image's plane is read as the driver laid it (`vkGetImageSubresourceLayout` of
`VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT`), once, at the making: where its offset or row pitch is
not the one asked, the image is destroyed and the texture is the counted copy as well, as Vulkan
has a driver refuse a plane layout it does not take, and a driver that reads the plane's offset
alone lays the rows at a pitch of its own. Where the driver-bug row
`floor::DriverBug::LinearPlanePitch` applies (RADV, `src/driver_bugs.rs`), a plane laid as asked
whose pitch in texels times its rows is no multiple of 64 texels, nor of 256 bytes' texels where
those are more, is destroyed and the texture is the counted copy too, as the Radeon RX 550 reads
such a plane's rows at a larger pitch (Known gaps of memory blocks). The cause's
`PlaneLayoutCause` says which of the four (`PastDmaBuf`, `Refused`, `Moved`, `Misread`) took the
copy, in each copied kind's `OverCause` (Counters).
The texture's
import takes a duplicate of the block's fd, of the
dma-buf's whole length, dedicated to the image (`VkMemoryDedicatedAllocateInfo`), with device
addresses as the block's own import asks (each allocation of one payload in one device asks one set
of flags; Vulkan has an import fail with `VK_ERROR_INVALID_EXTERNAL_HANDLE` where its payload does
not give a valid memory object as its allocation parameters ask), into the block's memory type
where the fd's query (`vkGetMemoryFdPropertiesKHR`) and the image's memory requirements both take
it, else the first type both take, and the image is bound at its start.
That import is one allocation, counted in `Gauges::blocks` and `Gauges::over_imports`, and its
pages count in no bytes gauge, since the dma-buf's one import counts them in
`Gauges::import_bytes`. The over-imports are bounded at half the device's
`maxMemoryAllocationCount`, a share of the limit that leaves the other half to the runtime's own
blocks, and a texture past that bound is the counted copy under `OverCause::Allocations`. Where
that half is live in `Gauges::over_imports`, where the device's live allocations have reached its
`maxMemoryAllocationCount`, or where the process has no fd to spare for the duplicate (the
block's, where its import found none, or the texture's own), no such import is made, and the
texture is the counted copy (`OverCause::Allocations`). Where the import fails, the duplicate is
closed only where its number still names the dma-buf, as `import_dma_buf` closes the fd it was
given. The image is made undefined and moves home as the linear one does, by
one acquire from the foreign queue family of the image and of the buffer's range of its rows,
counted in `Metrics::external_acquires`, and the texture counts in
`Metrics::textures_in_place_over_imports`. A CPU write to the dma-buf's pages after a use reaches
the next use with no copy, as through the linear image. The texture's import is freed with the
texture. Its cost is in Known gaps of memory blocks.

A texture over a buffer in host memory's import (`import_host_memory`) is in place too on an
integrated or CPU device (`Device::has_unified_memory`, Vulkan's device type), where the external
image query for host memory's handle (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`, of
the linear tiling, format, usage and flags) answers it importable, compatible and not dedicated-only
at the texture's extent, and the image meets the layout, alignment and feature tests of any texture
over a buffer in place. Its image is the device's linear image made for that handle, bound in the
import's memory at the texture's place, in the import's memory type. Vulkan's rule for such an image
is two sentences: an image bound in imported memory names the import's handle type when it is made
(`VUID-vkBindImageMemory-memory-02989`), and an image made with a handle type starts in the
undefined layout (`VUID-VkImageCreateInfo-pNext-01443`). A move out of the undefined layout may
discard the bytes ("If the old layout is VK_IMAGE_LAYOUT_UNDEFINED, the contents of that range may
be discarded", section 7.1.1), and host memory has no other side whose release an acquire could
match ("Importing memory from a host pointer shares ownership of the memory between the host and the
Vulkan implementation", section 11.2.6). So the image's one move home goes between a copy of the
bytes bound under it into a Private block of the runtime's and a copy of them back, inside the
make: the make has the upload that holds them go at once, in the submit thread's next submission,
and returns once that upload completed. That submission is the runtime's own where no queue's group
goes at that turn; otherwise it is a group's, the upload in a batch of its own ahead of the group's
command buffers (of its first part, where the group goes member by member), in the same
`vkQueueSubmit2`, which signals a progress value of its own, so the make waits for none of those
command buffers. Where an upload that goes with it uses memory another API shares (an exported
block or a surface), that batch is a part of its own in the same call, which acquires that memory
at its head and releases at its end, ahead of its signal of the batch's value, what the group's
first part does not use; that part acquires only what the batch did not. So the make again waits
for none of the group's command buffers. The upload
records a barrier from every earlier
command's writes (earlier submissions on the runtime's one queue among them) to the save, the save,
the move in a barrier that waits for the save's reads, the write-back, and a barrier from it to
every later command and the host. Nothing of the consumer's runs between the save and the
write-back. The bytes the host wrote before the make, and those the commands submitted before it
wrote, are what the image holds after it (the save runs on the GPU after the submission, section
7.9), and a host write once the make returns is the program's, which no later submission from any
queue touches. Metal's make touches no bytes, and a CPU write to a Shared buffer that no pending GPU
command uses is defined; a save and write-back at a later submission would let one thread's commit
revert another thread's write. The make waits for the GPU work already submitted, so it is refused
in a scheduled handler, which runs on the submit thread (`Refusal::InScheduledHandler`). Its wait
for the batch returns only once the batch completed or the device is lost: a `vkWaitSemaphores` that
fails for want of memory or with `VK_ERROR_UNKNOWN` leaves the batch pending, so the call is made
again, and no write-back runs after the make returns, with an error or without. The two
copies count under `OverCause::HostMemoryRestore` (a cause of their own, so that
`OverCause::HostMemory` counts a copied texture's copies at its uses alone),
each of the bytes bound under the image (and in `over_copies`, `over_copies_imported` and
`bytes_copied`), the block goes back once the upload retires, and the texture counts in
`Metrics::textures_in_place_over_imports` at its making. From then on the image stays in the general
layout, a host-accessible alias of the buffer (section 12.11): a later use copies nothing, and the
host and the device see each other's writes through it as through the buffer. While the make runs,
a host write to those bytes from another thread may be lost and a host read of them may see them
undefined (Known gaps of memory blocks). On a discrete or virtual device the texture is the counted
copy below, since
its shaders would read the host's memory across the device's link at each use, slower there than the
copy (Known gaps of memory blocks).

The caller's fence. `Buffer::new_texture_in_place_fenced` makes the texture as
`new_texture_in_place` does, and takes a `RestoreFence`, two calls of the caller's that the runtime
makes on this make alone, the one that restores, on the make's thread. In order: the make waits for
the GPU work already submitted, calls `before`, adds the image's move home to the upload, flushes
it, waits for the batch that carries it, and calls `after`. Between `before` and `after` the runtime
saves, moves and writes back the block's bytes, so a host write to them in that span is lost, and a
host read of them then may see them undefined. The span holds the upload's batch and the GPU work
submitted ahead of it since the make's first wait. It holds no command buffer of a group that goes
in the same submission. Each restoring make counts in `Metrics::restoring_makes` once its wait
returns, with its two waits apart: `restoring_make_drain_nanos`, the fenced make's wait for the GPU
work already submitted, before `before`, and `restoring_make_wait_nanos`, its wait for the batch,
inside the span, with the runtime's submissions not yet seen complete as that wait began in
`restoring_make_wait_submissions` (more than one for a make: work submitted ahead of its batch). A
make whose batch went ahead of a group's command buffers with an upload that uses memory another API
shares, and so as a part of its own that acquires that memory, also counts in
`restoring_makes_shared`, its wait in `restoring_make_shared_wait_nanos`. A caller that can have
such a writer fences it there; a caller without one passes nothing, through the calls without a
fence. Vulkan documents no form that keeps the bytes without the write-back: an acquire keeps a
resource's bytes only after a release by their other owner (section 12.10.1, "Release exclusive
ownership from the source instance or API", and section 7.7.6, the release and acquire of an
ownership transfer), and the other owner of host memory is the host itself, whose accesses Vulkan
leaves to host access synchronization ("it is the application's responsibility to synchronize device
and non-device access to the payload", section 11.2.6). `before` may refuse the make with a reason
(`Refusal::RestoreFenceRefused`): then nothing is saved, moved or written back, no texture is made,
and `after` is not called. Once `before` returned, `after` is called on every exit of the make: the
texture made, the make failed (`Error::Quiesced`, or `Error::Vulkan` where the device is lost), or a
panic unwinding through it. No other make calls either, a refusal ahead of the restore
(`Refusal::InScheduledHandler`, `Refusal::TextureNotInPlace`, the descriptor's) included, and the
make is the same with a fence or without one: an unused seam costs one branch. Metal's make touches
no bytes, so Metal has no such span.

Anything else is the counted copy of a texture over a buffer: an image of its own, which the
device copies the buffer's bytes into before the submissions that use it and back after a
command writes it (`Metrics::over_copies`, `Metrics::over_copies_imported`). That covers a
texture over several dma-bufs, a texture over host memory's import on a discrete or virtual
device, or where a query does not take it (Known gaps of memory blocks).
In every form the buffer stays the import itself.

### Exported blocks

Metal has no counterpart, as it has none of presenting: this is the consumer's own path for
sharing memory with another API, a video decoder that writes decoded frames into it for one.
`Device::new_exported_block(handle, len)` makes a Private block of `len` bytes rounded up to 64
KiB and returns it with an `Export`: a new handle of its memory, the consumer's to close, the
allocation's size and its memory type index, which an import of the handle names.

- `ExportHandle::OpaqueFd` (unix): an opaque fd, which another API of the same device and driver
  imports (`VK_KHR_external_memory_fd`).
- `ExportHandle::DmaBuf` (unix): a dma-buf, which another driver imports
  (`VK_EXT_external_memory_dma_buf`). It also needs `VK_EXT_queue_family_foreign`, the queue
  family that ownership transfers with another driver name; a device without it refuses with
  `Limit::ExportType`.
- `ExportHandle::OpaqueWin32` (Windows): an NT handle (`VK_KHR_external_memory_win32`).

The block is one form on every device: an allocation of its own in the device's Private memory
type, dedicated to the one buffer that spans it (`VkMemoryDedicatedAllocateInfo`), never a range
of a pooled allocation. Vulkan lets a driver require a dedicated allocation for an export
(`VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT`), so this is the form every driver takes, and
what exportable memory costs each submission falls on these allocations alone. That cost grows
with the exports live, and the consumer's picture set bounds it: the consumer keeps at most 64 of
its device caches exported at once, a few decoders' output pools. On RADV each live export adds
about 0.37 µs to every submission's host time (the Radeon RX 7900 XTX, without the validation
layer: 6.7 µs with none, 30.1 µs with 64); under the validation layer the RTX 2080, the RTX 3090
and the Iris Xe added at most 1.6 µs with 64. The harness's own row `export_submit_cost` times
it alone, without the layer. A handle is offered where the device lists its
extensions, which device creation enables where listed, and its buffers export it
(`vkGetPhysicalDeviceExternalBufferProperties`); elsewhere the call refuses with
`Limit::NoExport`, before anything is allocated.

Each export is one `VkDeviceMemory` allocation and counts against the device's allocations;
`Gauges::exports` counts those live and `Gauges::export_bytes` their allocations' bytes. The block
lives until its last handle and its last buffer, command buffer or upload are gone; then the
block-maker thread frees its memory. An import of the
handle may outlive the block, unused. Neither `BlockMappings` hook runs for an exported block, and
its bytes are undefined until written, as a taken block's are. No image is made in its memory,
which is dedicated to its buffer (`VUID-vkBindImageMemory-memory-10926`): a texture over a buffer
in it is the counted copy, as over several dma-bufs' import, and a heap texture's image in it is
`Gap::HeapTexture` (a heap's texture buffer, which has no image, is made there). The `Block`
handle states no address (`BlockInfo::gpu_address` is `None`): an address of the block's memory
goes out only as `Buffer::gpu_address` of a buffer in it, which counts in
`Metrics::exported_blocks_addressed` (Textures over a buffer, the exported block's rule).

**The making and the ready point.** The block is the runtime's until its making: the release of
its buffer from the runtime's queue family to the other API's (`VK_QUEUE_FAMILY_EXTERNAL` for an
opaque handle, `VK_QUEUE_FAMILY_FOREIGN_EXT` for a dma-buf), one buffer barrier counted in
`Metrics::external_releases`, in a command buffer of the runtime's own at the head of the
runtime's submission that carries the next commit, ahead of every command buffer committed after
the make. The make submits nothing and waits for nothing. Before the other API's first access,
the consumer calls `Block::wait_until_ready()` on its own thread: it has that submission go at once
where it is not yet made, so it returns with no command buffer committed, and returns once the
making has completed. Where the submission went before the call, that is once the submission has;
where the call sends it, once the batch at its head that carries the making and the uploads has,
ahead of the command buffers of a group that goes in it, which the call does not wait for (where an
upload in that batch uses memory another API shares, the batch is a part of its own, which
acquires that memory). It counts in `Metrics::surface_waits` as a surface's wait does (Exported
surfaces). A block that is not exported is `Refusal::NotExported`.

**Each submission hands it over.** From its making the other API owns the block between the
runtime's submissions. Each `vkQueueSubmit2` whose command buffers or uploads use the block
acquires it from the other API's queue family in a command buffer of the runtime's own ahead of
everything in the call, after a global barrier from and to every stage, and releases it to that
family in another after everything in the call, which takes the call's last signals, its progress
value among them: one barrier each, counted in `Metrics::external_acquires` and
`Metrics::external_releases`, and the two command buffers in `Metrics::runtime_command_buffers`.
Everything one call uses of memory another API shares goes in those two barriers. No submission,
`VkSubmitInfo2` or semaphore wait is added, and a command buffer that uses the block is seen
complete only once the release has run. A group rt sends member by member, one `vkQueueSubmit2` a
member, hands over in each member's call what that member uses; the uploads' copies go with the
first. Uploads the host waits for (a restoring make's, `Texture::get_bytes` of a texture not over
a buffer, a ready wait's, and a call's wait for room in the uploads or the staging regions) that
go ahead of a group's command buffers and use the block hand it over in a part of their own at
the head of the call: an acquire, the uploads, and, where the group's first part does not use the
block, a release that takes their own signal, the progress value the host waits for; then the
group's first part, which acquires what the uploads did not and releases everything it uses at
its end. A block both use so stays the runtime's from the uploads' acquire to that part's release,
one acquire and one release, as in a submission of both. The host's wait ends with none of the
group's command buffers in it, and with a block the uploads alone used the other API's again. So every acquire has a release before it, the making's or a submission's of the runtime's
or the other API's own (`VUID-vkQueueSubmit2-commandBuffer-03879`), whatever order the consumer's
calls arrive in.

**The consumer's calls.** Once the other API's work that wrote the block has completed (the
consumer's own wait on the decoder), the consumer calls `Block::external_writes_done()` before it
commits the command buffers that read what that work wrote. The call records nothing and waits for
nothing: it marks the other API's writes on the host side alone, so a texture over a buffer in the
block in an image of its own takes the block's bytes again before its next use. A block that is
not exported is `Refusal::NotExported`. There is no release call: each submission that uses the
block releases it at its end. The contract is below (The hand-over contract).

### Exported surfaces

Metal has no counterpart: this is the consumer's own path for sharing a picture's planes with
another API, a video decoder that writes decoded pictures or an encoder that reads rendered ones.
`Device::new_exported_surface(&spec)`, of a spec `SurfaceSpec::new(handle, planes)` makes with
multiples of 1 and no modifiers and whose `pitch_multiple`, `start_multiple` and `modifiers` the
consumer sets after, makes a `Surface`, whose `planes()` are textures as each `PlaneSpec`'s descriptor makes them, and
a `SurfaceExport`: the memory's `Export` (handle, size, memory type), each plane's `PlaneLayout`
(offset and row pitch) and the `SurfaceForm` it took. A plane is what `Buffer::new_texture`
takes: 2D, of one level, sample and slice, of a color format of one texel an element; the call
refuses the rest as that call does. A spec of no plane, more than four, or a multiple of 0 is
`Refusal::SurfacePlanes`.

The layout is one rule in both forms. The planes share one pitch, a multiple of `pitch_multiple`
and of every plane's texel. Plane 0 is at offset 0; each next plane starts at the first multiple
of `start_multiple` and of its texel at or past the previous plane's start plus its rows and its
`rows_below` at the pitch. A start multiple of 1 with no rows below puts each plane directly below
the one before, at the same pitch. A VA-API import asks `pitch_multiple: 256,
start_multiple: 256`, each plane holding the coded picture's rows: the luma's `rows_below` is its
height rounded up to 16 less its height, the chroma's half that rounded height less its own (8 and
4 at 1080p, none at 720p and 2160p). The layout is linear: a dma-buf's import names
`DRM_FORMAT_MOD_LINEAR`, except where the consumer names its modifiers (Modifiers, below).

**In place**, each plane's texture is a linear image in the shared memory, which the other API's
writes reach with no copy. What a consumer passes to get it, by handle:

- `ExportHandle::DmaBuf`: a device with `VK_EXT_image_drm_format_modifier` (an optional extension
  device creation enables where listed) whose `DRM_FORMAT_MOD_LINEAR` entry for each plane's
  format offers sampling, rendering and both copies, exportable and importable as a dma-buf. The
  pitch is the widest of the planes' pitches the driver chooses for an image of the implicit list,
  rounded up to the multiples; each plane's image states its start and that pitch, and the driver
  must take both. Each plane's image lies on its own dedicated import of the surface's dma-buf,
  bound at its first byte, sized to the larger of its requirement and its stated offset plus its
  subresource; the allocation the dma-buf came from is freed once the imports and the consumer's
  handle exist, so a surface is two allocations, counted in `Gauges::surface_imports`. That
  allocation and every import of it take device addresses, as an import a buffer lies on needs them:
  one payload's allocations in one device take one set of flags (ANV, of Mesa 26.2, refused a
  buffer's import with device addresses beside plane imports without them).
- `ExportHandle::OpaqueFd` and `ExportHandle::OpaqueWin32`: each plane's format's `LINEAR` tiling
  offers sampling, rendering and both copies, exportable and importable as the handle, not only
  in an allocation of its own. Rendering there is the colour attachment feature, or, where device
  creation enabled `linearColorAttachment` (Floor, Linear attachments),
  `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV`: such a plane renders as a linear colour
  attachment alone (below). The pitch is the driver's own for each plane's `LINEAR` image: the
  planes' pitches must be equal and a multiple of `pitch_multiple` and of the texels, and each
  start a multiple of its image's alignment, past the plane before's requirement. The images are
  bound in one exportable allocation that holds no buffer, counted in `Gauges::exports` and its
  bytes in `Gauges::export_bytes`. Measured for NV12 and P010 at 1080p and 2160p: the RTX 3090
  (NVIDIA 620.70.06) lays a `LINEAR` image's rows at the row rounded up to 128 bytes, at an
  alignment of 128, so those surfaces are in place at a pitch multiple of 1 or 4 with a start
  multiple of 1, and at multiples of 256 the 1080p NV12 surface is copied (`SurfaceCopy::Pitch`:
  its rows are 1,920 bytes) while the 2160p and P010 ones are in place. The Radeon 780M and RX 550 (RADV, Mesa 26.2.6) round rows up to 256, at an
  alignment of 256, and take every one of them in place at either.

A tiling offers a plane's usage where the handle's image format query
(`vkGetPhysicalDeviceImageFormatProperties2` of the plane's format in that tiling, external as the
handle) offers it, and the tiling's own format features (`LINEAR`'s, or the
`DRM_FORMAT_MOD_LINEAR` modifier's) hold what the device's optimal image of the format has for
it: both copies; sampling and its linear filter; storage, its reads and writes without a format,
and its atomics in an `R32_UINT` or `R32_SINT` plane alone, the formats a texture atomic reaches;
rendering and blending, as a texture over a buffer in place is tested. Rendering
is the colour attachment feature itself, for which
`VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` stands only in a `LINEAR` image's features on
a device that enabled `linearColorAttachment`: Vulkan sets that bit "for renderable color formats
in the linearTilingFeatures" alone, so it holds no dma-buf plane in place.

A plane in place through that bit renders as a linear colour attachment alone, and its image is
marked: Vulkan renders such a format "as long as all the color attachments in the render pass
instance have VK_IMAGE_TILING_LINEAR tiling". A pass whose colour attachments are all marked
planes, both planes of a picture as two colour attachments of one pass among them, with no depth
or stencil attachment and no resolve into one, renders them in place. A pass that mixes a marked
plane with another attachment renders or resolves it into its stand-in, an optimal image of the
runtime's of the plane's format and size, with a copy into the plane at the pass's end and, where
the plane's load action is `Load`, a copy into the stand-in at its begin, each counted (Known
gaps of render encoders): beside a colour attachment that is not a marked plane, beside a depth or
stencil attachment (not Vulkan's rule but the driver's fault: an RTX 3090 lost the device
rendering a linear colour attachment beside one), and a multisample attachment resolving into the
plane. A plane whose tiling has the colour attachment feature itself is not marked, and renders in
place in every pass.

**Modifiers.** A consumer whose other API takes DRM format modifiers (a Wayland compositor's
`zwp_linux_dmabuf_feedback_v1` tranches, for one) names them in `SurfaceSpec::modifiers`, in its
order, for a dma-buf of one plane; modifiers with another handle or more planes are
`Refusal::SurfaceModifiers`. A modifier is a candidate where the device lists it for the plane's
format (`VkDrmFormatModifierPropertiesList2EXT`), its tiling features hold the plane's usages as
an image in place holds them (above), and the image format query of that modifier makes its image
of each usage, exportable and importable as a dma-buf, at least as large as the plane. One image
is made of every candidate (`VkImageDrmFormatModifierListCreateInfoEXT`), and the driver chooses
among them (RADV of Mesa 26.3.2 by its own order, radv_image.c:1327), so the image's usage and
view-format list are what every candidate holds: storage, the feedback usage and the input
attachment usage join where every candidate takes them, and the list holds the texture's formats
every candidate samples. The image is bound at the first byte of one exportable allocation
dedicated to it, with device addresses, counted in `Gauges::exports`: every device takes an
allocation of its own for such an image, NVIDIA's query answering
`VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT` for its block-linear modifiers and RADV requiring
one of an external image that is not `LINEAR` (radv_device.c:1802-1803 of Mesa 26.3.2). The
answer's `SurfaceExport::modifier` is the modifier the driver chose
(`vkGetImageDrmFormatModifierPropertiesEXT`), and its `planes` each memory plane of that modifier
in order, its metadata planes among them, at the offset and row pitch the driver laid it
(`vkGetImageSubresourceLayout` of `VK_IMAGE_ASPECT_MEMORY_PLANE_i_BIT_EXT`), all in the one
dma-buf; the multiples are not read. RADV of Mesa 26.3.2 states a DCC metadata plane's row pitch
as one more than its DCC pitch (ac_surface.c:4881-4899). Where no modifier is a candidate, or no
memory type holds the image, the surface takes the form it takes with no modifiers, and its
`modifier` is `DRM_FORMAT_MOD_LINEAR`, as every dma-buf surface made without modifiers answers,
in place or copied: a modifier outside the consumer's list says none was taken. An opaque handle
answers no modifier. `Texture::get_bytes` and `Texture::replace_region` reach such a plane through
their staging copies, as they reach an optimal image.
The Radeon 780M (Phoenix and Hawk Point) and the RX 7900 XTX (RADV, Mesa 26.3.2) list, for
`B8G8R8A8`, `R8G8B8A8`, `A2R10G10B10` and `A2B10G10R10`, DCC modifiers of two and three memory
planes beside single-plane ones; the RTX 3090, the RTX 2080 (NVIDIA 620.85.02) and the RTX 5080
Laptop GPU (615.71.09) six single-plane block-linear modifiers; lavapipe `DRM_FORMAT_MOD_LINEAR`
alone. No compositor has taken such an image in the tests: a second device of the same physical
device stands in for it.

Storage joins an image's usage where its tiling offers it; a plane whose texture asks a usage its
tiling lacks takes the copy form (`SurfaceCopy::Usage`). A plane given no index whose usage reaches shaders is reached
through its views alone, each with an index of its own, as `Device::new_texture_for_views` makes
a texture: the textures a consumer makes over a plane are its views. A plane's image lists, for views of another format, the
formats of the texture's own list that its tiling samples, and none where the device refuses that
list; a view of another format it does not list is `Gap::TextureView` of
`TextureViewKind::SurfacePixelFormat`. The make submits nothing and waits for nothing: the
images move out of the undefined layout into the general one at the surface's making (below), and
stay in it through every copy.

A plane whose texture's usage holds both `ShaderRead` and `RenderTarget` takes, on a device with
the attachment feedback loop, the feedback usage beside the rest where the handle's image format
query (`vkGetPhysicalDeviceImageFormatProperties2` of the plane's format in the handle's tiling,
external as the handle, with the feedback usage added) offers it with the same export features,
and the layout checks above then run on the images with it. A draw reads such a plane as an
attachment of its own pass through the loop, as it reads a texture of an image of its own (Render
encoders): the pass moves the plane's image from the general layout to the feedback layout and
back. Where the query refuses the feedback usage, or the images with it do not hold the layout
and the images without it do, the plane takes none, and a draw reads it through its shadow, the
counted copy a device without the loop takes (Known gaps of render encoders). The image stays a
linear image on the surface's own memory, at the pitch and starts the export states.

**The making and the ready point.** The surface is the runtime's until its making: in place, each
plane's image moves out of the undefined layout into the general one within the runtime's queue
family, in one barrier of the planes counted in `Metrics::upload_barriers`, and is then released
to the other API's queue family from and to the general layout, as every later release and
acquire names it (a release's layouts are its acquire's, Vulkan 1.4 section 7.7.6), in one barrier
of the planes counted in `Metrics::external_releases`; in the copy form the block's buffer is
released, as an exported block's is (above). The making goes in a
command buffer of the runtime's own at the head of the runtime's submission that carries the next
commit, ahead of every command buffer committed after the make and of any acquire. That move may
discard what the memory holds, so the other API accesses the surface's memory only once the
making has completed: before the other API's first access, the consumer calls
`Surface::wait_until_ready()` on its own thread, which has the making's submission go at once where
it is not yet made and returns once the making has completed, as `Block::wait_until_ready()` does
(above). The runtime's own commands need no wait. Each call that waits, in either form, is counted in `Metrics::surface_waits`, with
its time in `surface_wait_nanos`, the longest in `surface_wait_max_nanos`, and in
`surface_wait_submissions` the runtime's submissions it waited for: those not yet complete as it
began, the one that carries the making among them unless it completed first (a submission made
after the make, for any command buffer, takes the making). A wait far longer than those
submissions' GPU times waited behind work the runtime did not submit. `Block::wait_until_ready()`
counts in the same metrics.

**The copy form** is taken where any of that fails, and the answer's `SurfaceForm::Copy` names
why (`SurfaceCopy`): `NoModifier`, `Tiling`, `Usage`, `Dedicated`, `Pitch`, `Start` or
`MemoryType`. The
surface is then an exported block (as above) laid by the same rule at the tightest pitch the
multiples allow, and each plane's texture is a texture over a buffer in it, an image of its own
that the submissions copy the bytes into and back (`Metrics::over_copies`): in, once after each
`external_writes_done` or other change of the bytes (Textures over a buffer, the exported block's
rule). A start or pitch the
driver cannot take falls to the copy form with no error: the answer's `form` is the only sign.
`Metrics::surfaces_in_place` and `Metrics::surfaces_copied` count each form made.

One contract for both forms, the exported block's, after the ready point (The hand-over
contract). Each `vkQueueSubmit2` whose command buffers or uploads use the surface acquires it from
the other API's queue family at its head and releases it at its end, as an exported block's
submission does (above): in place, each plane's image, the general layout kept, all of them
whichever of them the submission uses, as they alias one memory and Vulkan leaves "the contents of
any other resource aliasing the transferred memory" undefined after a release or an acquire (section
7.7.6), in one barrier each way; in the copy form, the block, the planes' images copied back into it
at each segment's end, before the release. Once the other API's work that wrote the surface has
completed, the consumer calls `Surface::external_writes_done()` before it commits the command
buffers that read what it wrote: in the copy form it is the block's call, and in place it records
nothing and changes nothing. There is no release call. The surface's memory is freed once the
surface, its planes' handles and every command buffer that used it are gone; the making's upload
holds none of it, so a surface let go of before its making's submission is freed with no submission.

**Completion is the other API's point.** A command buffer that used the surface completes only
after the release at the end of each part of its submission: the release takes the part's last
signals, its progress value among them, which the completion thread waits for before it runs the
command buffer's completed handlers and returns its waits. So the other API may access the
surface as soon as the completed handler runs or `CommandBuffer::wait_until_completed()` returns,
with no fence of the runtime's to wait for. A presenter that shows the surface from its completed
handler needs nothing more. The runtime's tests start the other API's read of a modifier plane from
the completed handler of the command buffer that wrote it, and read the write exactly.

The surface, its planes and their views are one resource in rt's ordering of reads and writes, as a
heap's resources are.

On Windows, `Device::import_d3d11_surface(&[D3d11Plane])` takes a picture's planes the other API
made as Direct3D 11 textures, each by its NT handle (`IDXGIResource1::CreateSharedHandle`), its
own format and the texture rt makes over it, and returns a `Surface` whose planes rt's shaders
read and write in place. Each plane is an optimal image of the Direct3D 11 texture's format, of
the descriptor's width and height, on a dedicated import of its handle, counted in
`Gauges::surface_imports`. The plane's VkImage takes the usage the texture's BindFlags give
(`D3d11Plane::bind_flags`, as the consumer made the texture), and no other: copied from and into,
as Direct3D 11 copies any texture of default usage; sampled for `D3D11_BIND_SHADER_RESOURCE`,
rendered for `D3D11_BIND_RENDER_TARGET`, storage for `D3D11_BIND_UNORDERED_ACCESS`; each where
the descriptor's format holds it and the import query
(`vkGetPhysicalDeviceImageFormatProperties2`) offers it: the handle importable and among the
image's compatible handle types (`VUID-VkImageCreateInfo-pNext-00990`). Vulkan states no rule for an image over
memory another API made with other parameters: its rule for an import of Vulkan's own export is
the same image (`VUID-VkMemoryDedicatedAllocateInfo-image-01876`), and its memory aliasing
promises a consistent reading to images of the same creation parameters. A texture whose uses
ask more (`ShaderWrite` on a texture made without `D3D11_BIND_UNORDERED_ACCESS`) is
`Gap::SurfaceUsage`. So the image never takes the attachment feedback loop's usage, which Direct3D
11's description has no counterpart for: a draw that reads a plane as an attachment of its own
pass reads it through a copy into the plane's shadow on every device, with the loop or without it
(Known gaps of render encoders). The image is mutable where it lists more than its own format, and
it lists at most two more, the two places it asks beyond the texture Direct3D 11 made: the
descriptor's format where it differs (a chroma plane of `R16Uint` under an `RG8Unorm` texture, the
same bytes per texel in Metal's same view class), and the descriptor's sRGB sibling, which a guest
may view the plane through (`R8Unorm_sRGB` of an 8-bit luma), where the device holds it and the
import query takes the list. A 10-bit luma (`R16Unorm`) lists none and is not mutable. A view of
any other format has no in-place form on the import: it is `Gap::TextureView` of
`TextureViewKind::SurfacePixelFormat`, and the consumer answers it with a counted copy of the
plane (Known gaps of memory blocks). The consumer keeps and closes the handles.

The import submits nothing and waits for nothing. Vulkan 1.4's section 12.5.2 says "When images
created with external memory handle types listed in the external image implied layouts table are
accessed outside of Vulkan, they must be in the layout specified in the table, and can be assumed
to be in that layout when they are accessed in Vulkan after external access", and the table's row
for `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT` is `VK_IMAGE_LAYOUT_GENERAL`. A plane's
image is made in the undefined layout, and no upload moves it: section 12.10.1 says the image "is
not usable until it acquires ownership of its memory from the existing owner. Therefore, the layout
specified as part of this transition will be the true initial layout of the image. The undefined
layout specified when creating it is a placeholder to simplify valid usage requirements."
Direct3D 11 made the memory, so every acquire, the first included, names the general layout as its
old layout, and what Direct3D 11 wrote is kept whatever order the consumer's calls arrive in. Each
`vkQueueSubmit2` whose command buffers or uploads use a plane acquires it from
`VK_QUEUE_FAMILY_EXTERNAL` in a command buffer of rt's own ahead of everything in it, and releases
it to that family in another after everything in it, both from and to the general layout: one
barrier each, counted in `Metrics::external_acquires` and `Metrics::external_releases`. The acquire
follows a global barrier from and to every stage, so an earlier submission's release on rt's one
queue happens before it (Vulkan 1.4, section 7.7.6). The call counts in
`Metrics::d3d11_plane_submissions` and the two command buffers in
`Metrics::runtime_command_buffers`. The release takes the call's last signals, its progress value
among them, so it adds no `VkSubmitInfo2`, no submission or semaphore wait is added, and a command
buffer that uses a plane is seen complete only once the plane's release has run. A group of
command buffers rt sends member by member, one `vkQueueSubmit2` a member, each signalling its own
progress value, hands each member's planes over in that member's call, so a member ahead of the
last is seen complete after its own planes' release and not before it; each such call counts in
`Metrics::d3d11_plane_parts` too. Uploads the host waits for that go ahead of a group's command
buffers hand their planes over in a part of their own at the head of the group's first call, as an
exported block's are (Each submission hands it over, above), and that call still counts once.
Direct3D 11 thus owns the planes' memory between rt's
submissions. `Surface::external_writes_done()` records nothing and changes nothing for such a
surface. So the consumer's precondition is that Direct3D 11's work that accesses a plane has
completed before the consumer commits the command buffers that use it, and that rt's command
buffers that use a plane have completed before Direct3D 11 accesses it again. No keyed mutex is used, by rt or on the textures: each is made with
`D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, not
`D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX`, whose mutex the device that makes the texture and each
device that opens it must acquire before rendering to it; the consumer orders the two APIs' work
by its waits. A plane nothing wrote has undefined contents, as a Metal texture nothing wrote does.
`Surface::handle()` is `None`. Direct3D 11 made the planes' memory, so the import has no making and
`Surface::wait_until_ready()` returns at once. The planes' imports are freed as an exported
surface's memory is (above); rt keeps no handle of its own, and each import holds the Direct3D 11
texture's payload until it is freed.

### The hand-over contract

Metal has no counterpart: an IOSurface needs no hand-over between APIs. What follows holds for an
exported block, an exported surface in either form, and a Direct3D 11 import.

- Nothing another API writes may be handed memory of ours before that memory's ready point: the
  other API's first access of an exported block or surface comes after `Block::wait_until_ready()`
  or `Surface::wait_until_ready()` has returned. A Direct3D 11 import has no ready point, as
  Direct3D 11 made its memory.
- The other API's next write must not begin before the submissions that used the memory have
  completed: the consumer waits for the runtime's command buffers that used it, and the release at
  each submission's end, which those command buffers complete only after, hands the memory back.
- The runtime's commands read what the other API wrote once the work that wrote it has completed
  before the consumer commits them, and the consumer has called `external_writes_done` (a host
  mark for an exported block and a copy-form surface; nothing in place and on a Direct3D 11
  import).
- Who waits, by kind. An exported block: the consumer waits for the ready point before the other
  API's first access, for the other API's work before the runtime's commit, and for the runtime's
  command buffers before the other API's next access; where no write landed, either side reads
  undefined bytes, as a taken block's are until written. An exported surface in place: the same
  waits; the making's move out of the undefined layout leaves the planes' texels undefined until
  written, as a Metal texture nothing wrote is. An exported surface in the copy form: the block's
  waits; the planes' images take the block's bytes at their next use after
  `external_writes_done`, undefined where no write landed. A Direct3D 11 import: no ready point;
  the consumer waits for Direct3D 11's work before the runtime's commit and for the runtime's
  command buffers before Direct3D 11 accesses the planes again; a plane nothing wrote has
  undefined contents.
- No path places an optimal image in memory another API writes in place. A surface's planes in
  place take their tiling from one type (`InPlaceTiling`): `VK_IMAGE_TILING_LINEAR`, or the
  `DRM_FORMAT_MOD_LINEAR` modifier for a dma-buf, linear images that section 12.11 takes as
  host-accessible aliases, which "interpret the contents of the memory in consistent ways", or for
  a dma-buf of the consumer's modifiers one of them, whose layout the modifier and the memory
  planes the export states give both APIs, and which no other alias of the runtime's reaches (its
  surface has no buffer); an exported block holds no image. The Direct3D 11 import is the documented import case: its planes
  are images of the texture Direct3D 11 made, in the layout Table 17 gives the handle type
  outside Vulkan, `VK_IMAGE_LAYOUT_GENERAL` (section 12.5.2), which each acquire, the first
  included, takes as the image's true initial layout (section 12.10.1).

### Known gaps of memory blocks

- Two blocks imported from one memory (the same host pages, or one dma-buf, imported twice) are
  two memories to the runtime, so a dispatch does not wait for one of the same encoder that reached
  the bytes through the other, nor a copy between buffers for such a copy: a program imports the
  memory once and places both buffers in that block, or states a memory barrier between the two
  dispatches, or ends the encoder between the two copies. An Apple M3 Max (macOS 27.0.1) was seen
  to keep two such buffers apart too: of two made over the same pages
  (`newBufferWithBytesNoCopy:length:options:deallocator:`), a serial encoder's dispatch through one
  read nothing the dispatches before it wrote through the other, in eight rounds of eight.
- A free waits for every command buffer committed before it that may reach past what it keeps (a
  pipeline state whose functions may reach a resource through something other than their bound
  slots, an execution of an indirect command buffer), whatever memory or object it frees: such a
  command buffer reaches resources no encoder call named, so nothing says which. A guest that
  holds such a command buffer uncompleted (a long job, a wait on an event it does not signal) pins
  every free and release made on the device after its commit, and its memory grows until that
  command buffer completes. Every command buffer completes on one progress timeline, so a free
  that waits for such a command buffer submitted behind a long one that reaches only what it
  keeps waits for that one too.
- An import of host memory that no submission followed is freed only behind a small submission of
  the runtime's own, which completes behind the work already on the queue (Settled imports): its
  `release` runs later than Metal runs the deallocator of a no-copy buffer nothing used.
- Vulkan promises host access only; a write by another device into host-pointer memory is taken as a host write once that API reports the copy complete.
- Vulkan defines host access only through its own mapping and through host-pointer imports. For an aliased write to an imported dma-buf, the order rests on the pages being the same and the type being host-coherent, measured on the Radeon 780M (RADV), not on a sentence of the spec.
- The first acquire of a texture in place over a dma-buf's import names the general layout as its old one, though the runtime has released nothing yet and the image was made undefined. Table 17 implies a layout for Direct3D 11 handles alone, so the first acquire's old layout is by the same convention as later ones, not by a sentence.
- Vulkan 1.4 section 7.7.6 notes, of a resource used after a release with no acquire: "Executing
  an acquire operation after this without another release is invalid." The other side's release
  is not an operation the APIs that share this memory have (VA-API, NVDEC, Direct3D 11), so the
  runtime acquires at each submission that uses the memory and relies on the consumer's wait for
  the other side's work (The hand-over contract). Where the other side did nothing between two
  of the runtime's submissions, the pair is a release and an acquire with no external operation
  between them, which the note calls invalid; no validation layer message and no device shows
  it. This is reopened on a layer message, on a device that shows it, or on an API that offers a
  real release.

- On a device whose Shared type is not host-coherent (Shared memory's coherence), the flushes and
  invalidates are that device's cost: before each submission over what its command buffers reach,
  and at each completion and each shared event's GPU-raised value seen over what they may write, on
  the submit and completion threads and in the calls that read an event's value. A submission's
  flush names every Shared range its command buffers reach, written or not, merged, so its cost
  grows with the Shared bytes a submission reaches, not with what its commands wrote. Every device
  of ours has a host-visible, host-coherent, host-cached type, which Shared takes, so none makes
  these calls, and none can show a flush the runtime missed: only a device whose Shared type is
  cached and not coherent can. The device tests run the calls on our devices through a view that
  reads their cached types as not coherent (devtools' driver shim `cached_types_incoherent_icd`,
  which any test build takes; docs/VALIDATION.md), on memory that is coherent in fact; neither
  the calls' time nor their effect has been measured on a device whose memory is not. On a device
  that makes the calls, `Metrics::shared_reach_flushed_bytes`,
  `shared_retire_flushed_bytes`, `shared_event_flushed_bytes` and `shared_staging_flushed_bytes`
  measure which of those points carries their bytes, and `shared_flush_nanos` and
  `shared_invalidate_nanos` the host time inside them.
- On a device whose Shared type is not host-coherent, every dma-buf import is refused
  (`Limit::ImportCoherence`, Imported blocks), so pages that only a dma-buf imports there (a
  mapping no pointer import takes) have no no-copy route. The refusal is a proxy, and where the
  Shared type is coherent a dma-buf's coherence rests on the driver (Imported blocks).
- On such a device, a host write to a range a command buffer may write, made while the command
  buffer runs, may be lost, and so may the GPU's writes to the same atoms. The runtime flushes
  each such range just before it invalidates it, and Vulkan states: "If a range of non-coherent
  memory is written by the host and then invalidated without first being flushed, its contents
  are undefined." A host write that lands between the flush and the invalidate is such a write.
  Vulkan's `nonCoherentAtomSize` is "the size and alignment in bytes that bounds concurrent access
  to host-mapped device memory", so the same holds where the host's write and the GPU's touch
  different bytes of one atom.
- On such a device, a Shared buffer that a command buffer reaches only through a residency set is
  neither flushed nor invalidated: the runtime has no residency set, and such a buffer is one the
  commands reach through an address with no declaration naming it. On every device, a buffer in
  an exported block that a command buffer reaches only through an address, never bound, declared
  or kept, gives its submission nothing to hand over: its part neither acquires nor releases the
  block (The hand-over contract).
- On the Iris Xe (ANV, Mesa 26.2.6) a GPU write puts back the whole 64-byte line of memory its
  bytes end in: what the CPU stores into the line's other bytes while the GPU works can be replaced
  by what they held before. Every kind of write does it, into Shared memory, host memory's import
  and a dma-buf's alike: a kernel's stores into a buffer, a blit's fill or copy, and a pass's, a
  kernel's or a blit's writes of a texture over a buffer, in place or copied. A read does not, nor
  does a write touch a line that holds none of its bytes. Vulkan states the host's and the device's
  accesses of host-coherent memory apart by the byte ("If the device memory was allocated without
  the `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` set, these guarantees must be made for an extended
  range"), so the loss is the driver's, and since a kernel's plain store has it, no form of the
  runtime's avoids it. The UHD 630 under Windows (Intel's driver 101.2140) does it for a shader's
  stores alone: in four runs of `tests::line_bytes`, eight command buffers over 64 places at a time,
  a kernel's stores into a buffer put back 3,690 to 5,656 of the CPU's bytes in each of 16 cases,
  and a kernel's writes of a texture in place over a buffer 1,333 to 1,763 in each of 8, in Shared
  memory and host memory's import alike. A blit's copies and fills, a texture copied back over its
  buffer and a kernel's reads put back none, nor did any write in a line that held none of its
  bytes. A pass that draws into a texture in place is not measured there, since that driver took
  none of the test's render targets in place. The RTX 2080, RTX 5080, Radeon 780M and lavapipe lost
  no byte (`tests::line_bytes`). Metal promises the bytes to no program: "Ensure that all changes you
  schedule on either the CPU or GPU for a resource that uses shared memory complete before
  accessing that resource on the other processor" (`MTLStorageMode.shared`); an Intel UHD Graphics
  630 under macOS 26.7.1 put older values back into the rows' padding of a texture over a buffer
  under a kernel's writes, and an M3 Max did not. Two resources never share a line: blocks lie at
  64 KiB or more, a heap's buffers and objects at 256, and every heap texture at the device's
  `nonCoherentAtomSize` or more. Textures over one buffer are that buffer's bytes, one resource, and
  may share one, since `Device::minimum_linear_texture_alignment` answers the device's own row
  rounding, 4 bytes for `RGBA8Unorm` on the Iris Xe, where a Mac's UHD 630 answers 256. A caller that
  writes one such texture on the CPU while the GPU writes the next starts each at a multiple of
  `nonCoherentAtomSize` (64 on the Iris Xe) and leaves the rest of each one's last line unused.
- On a discrete device, Shared memory is the host's, as on a discrete Mac, so a kernel's reads of a
  Shared buffer cross the bus at every dispatch (Queue family and memory types, in the Floor, has
  the measured rates). Shared keeps that memory because the program's CPU reads and writes it
  directly, and a discrete card's device-local, host-visible types are not host-cached. A program
  that wants a kernel's reads at the card's own speed keeps its data Private or Managed, there and
  here.
- On the Radeon 780M and the RX 7900 XTX (RADV of Mesa 26.3.2) a texture over a buffer in a
  dma-buf's one import is in place as an explicit `DRM_FORMAT_MOD_LINEAR` image on an import of its
  own (Imported blocks): the external image query offers no `LINEAR` image for the dma-buf handle
  that binds in the import (on the 780M it answers `VK_ERROR_FORMAT_NOT_SUPPORTED`), and the
  modifier's image requires a dedicated allocation.
  That form costs three things. First, each such texture's making imports the dma-buf once more,
  dedicated to its image. On the 780M of Phoenix (1002:15bf) and of Hawk Point (1002:1900), at the
  median of 5 rounds, an `A8Unorm` 96x24 took 28.7 and 28.6 µs to make, against 6.7 and 7.1 µs for
  the counted copy's texture, and a `BGRA8Unorm` 1024x1024 took 50.2 and 48.9 µs, against 9.9 and
  9.7 µs. Each use then cost what a Private texture of the runtime's own costs, within 2% in wall
  and GPU time, where each use of the counted copy cost 1.2 to 1.5 times that; by wall time the
  form was ahead after 2.3 and 2.8 uses of the `A8Unorm` texture and 1.6 and 1.1 of the
  `BGRA8Unorm` one. Each such texture also holds one of the device's allocations while it lives
  (`Gauges::over_imports`); such textures take at most half the device's allocation count
  (`maxMemoryAllocationCount`, 4,294,967,295 on both 780Ms), and past it, or where the process has
  no fd to spare, a texture is the counted copy (`OverCause::Allocations`). Second, each
  block over a dma-buf holds one duplicate of its fd while it lives, on every device that enables
  the modifier and foreign queue family extensions, whether or not a texture over it takes the
  explicit image. Third, a texture whose place the driver does not take as the image's plane,
  that the driver lays at another offset or pitch, or whose plane ends past the dma-buf, stays the
  counted copy (`OverCause::PlaneLayout`): on that
  driver an `A8Unorm` 96x24 at its tight
  pitch of 96 bytes, and one at a pitch of 256 at an offset of 64, are refused, where a pitch of
  256 at an offset of 0 or 4,608 is taken. AMDVLK 2025.Q2.1 on the Phoenix 780M takes every such
  plane and reads it back at offset 0 and a pitch of 256 bytes, whatever offset and pitch were
  asked (an `A8Unorm` 96x24, an `RG8Unorm` 84x24 and a `BGRA8Unorm` 64x16, asked at offsets 0, 64,
  256 and 4,608 and pitches 96, 256 and 512): only a texture at the dma-buf's first byte at a
  pitch of 256 is in place there, and every other one whose plane ends within the dma-buf is the
  counted copy under `PlaneLayoutCause::Moved`.
- On the Radeon RX 550 (RADV of Mesa 26.3.2) the driver takes an explicit `DRM_FORMAT_MOD_LINEAR`
  plane whose pitch in texels times its rows is no multiple of 64 texels, nor of 256 bytes' texels
  where those are more, lays it where asked, and reads its rows at a larger pitch, in a copy, a
  fetch, a sample and a draw alike. At 4 rows an `R16G16B16A16_UINT` 1831 wide at 14,656 and 14,912
  bytes read 14,720 and 14,976 bytes apart, and an `R32G32B32A32_UINT` 1831 wide at 29,312 and
  29,568 bytes read 29,440 and 29,696 apart, where every 1-, 2- and 4-byte texel read right at each
  pitch the driver took (`crates/metal2vulkan-devtools/examples/linear_pitch_repro`). At 7 rows a
  `BGRA8Unorm` 3662 wide at 14,656 and 14,720 bytes read 14,848 apart, a `BGRA8Unorm` 1831 wide at
  7,360 read 7,424 apart, and an `RGBA16Unorm` 1831 wide at 14,720 and 15,104 read 14,848 and 15,360
  apart, the second a multiple of 256 bytes, each at the dma-buf's first byte, where the same planes
  at multiples of 64 texels read right (the `dma_buf_modifier` pitches test). By Mesa's source, the
  driver lays its own linear images on the GPUs it lays out as GFX6 to GFX8 so that the pitch times
  the rows is a multiple of that slice (`SiLib::HwlGetSizeAdjustmentLinear` in addrlib), and checks
  an asked plane's pitch only against `MAX2(8, 64 / bpe)` texels, 256 bytes on GFX9 to GFX11 and 128
  bytes on GFX12 (`ac_surface_get_pitch_align`); it reports the asked pitch back
  (`vkGetImageSubresourceLayout`), so the layout query does not show the misread. The driver-bug row
  `floor::DriverBug::LinearPlanePitch` makes a texture over such a plane the counted copy
  (`PlaneLayoutCause::Misread`) on RADV at every version, as no fixed driver exists. On GFX9 to
  GFX11, whose pitches are multiples of 256 bytes, the row copies a plane of 1-, 2- or 4-byte texels
  never, of 8-byte texels at an odd multiple of 32 texels with an odd count of rows, and of 16-byte
  texels at a pitch times rows no multiple of 64 texels; whether those GPUs misread such a plane is
  not measured. A surface's plane reaches the row only over imported pages: where the consumer keeps
  the surface's GPU copy in a buffer the runtime makes (a device cache in a block of the runtime's
  own), the plane takes no explicit image, and so no copy. Over imported pages, the surface planes
  the row copies there are `RGBA16Float` planes of 8-byte texels at such pitches, each copied in the
  frames that use it, in bursts. On GFX12, whose pitches are multiples of 128 bytes, the row copies
  a plane of any texel size whose pitch times rows breaks that slice (of 4-byte texels, an odd
  multiple of 128 bytes with an odd count of rows), and so the same surface planes over imported
  pages under that wider condition; whether GFX12 misreads such a plane is not measured. A card's
  measurement of either revisits the row, and only a narrower condition on the plane's structure may
  narrow it, never a key on the GPU's generation.
- On the Iris Xe of RPL-P (ANV, Mesa 26.2.6, the i915 kernel driver) a udmabuf's query offers types
  0 to 6, the first device-local only, and the buffer lists 0 to 2, all of one heap: the dma-buf
  rule takes type 1, device-local, host-visible and host-coherent. There the GPU read 65,536 bytes
  the guest's side wrote through its own mapping after the import, none stale, and the guest's side
  read a GPU fill of them, none stale, with no flush or invalidate call, in the same run. That run
  and the Shared type's flag are all that stand for the import's coherence on that device: no Vulkan
  query says whether a driver's GPU mapping of another driver's dma-buf sees the CPU's caches
  (Imported blocks), and a stale read would show only as a wrong value. On an Xe2 device under the
  xe kernel driver the same table as the lab's Iris Xe on types 0 to 2 was read from a reporter's
  log, so the rule takes type 1 there too; it was not run on that chip. Under xe, Mesa's Intel
  driver binds an imported object with its cached-coherent caching entry
  (`anv_device_get_pat_entry`, as read in Mesa's source). The Iris Xe's sparse buffers import no
  dma-buf, so `Device::import_dma_bufs` refuses there, as it does on the RTX 3090 (NVIDIA
  620.70.06).
- Under AMD's open Linux driver (AMDVLK 2025.Q2.1, LLPC) on a Radeon 780M (1002:15bf, and the
  same on a 1002:1900), `Device::import_host_memory` of a guest's pages fails in the driver, an
  `Error::Vulkan` of `vkAllocateMemory` with `VK_ERROR_INVALID_EXTERNAL_HANDLE`: both AMD Linux
  drivers on that card import a pointer to private anonymous pages only, and refuse shared or
  file-backed pages such as the guest's, which are shared mappings of memfds.
  `Device::dma_buf_granule` is `None` there, so pages that span more than one dma-buf holds have
  no dma-buf route, and the consumer copies them. Under RADV (Mesa 26.2.6) on the same card the
  same pages import as dma-bufs (`import_dma_buf`, and `import_dma_bufs` where they span more
  than one holds). On a Radeon 780M (1002:1900) under AMD's Windows driver (26.11.2, LLPC), in a
  guest session, all 998 of the consumer's host-pointer imports took the pages in place, none
  refused, and its 97 copies were the read-only ones.
- An exported surface takes the copy form, its planes copied into their images after each change
  of the block's bytes and back after each write of a plane, in five cases the build found. A
  copy form's planes are textures over a buffer in the exported block, which is Private, so the
  CPU's `replace_region` and `get_bytes` on them are refused (`Refusal::TextureBytesPrivate`):
  - A dma-buf surface on a device without `VK_EXT_image_drm_format_modifier`, or whose
    `DRM_FORMAT_MOD_LINEAR` entry lacks a plane's format or one of its four usages
    (`SurfaceCopy::NoModifier`, `SurfaceCopy::Tiling`): the device offers no in-place form for it.
    On the Radeon RX 550 (Polaris 12, RADV of Mesa 26.2.6) the driver lists no modifier extension,
    and it offers no dma-buf image in `LINEAR` tiling either: its image format query refuses the
    dma-buf handle with `LINEAR` tiling for every usage, though the `LINEAR` format features of
    R8, RG8, R16 and RG16 hold sampling, the colour attachment, both copies and storage. So neither
    in-place form exists there; the Radeon 780M and the RX 7900 XTX answer that query alike. Each
    plane is copied in once a change of its bytes, the other API's writes that
    `external_writes_done` marks among them (the exported block's rule, Textures over a buffer).
  - A dma-buf surface on NVIDIA (`SurfaceCopy::Tiling`): on the RTX 3090 and the RTX 2080 (NVIDIA
    620.85.02) and the RTX 5080 Laptop GPU (615.71.09) the `DRM_FORMAT_MOD_LINEAR` modifier's
    features carry `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV`, not the colour attachment
    feature, for every format asked: `B8G8R8A8` and `R8G8B8A8` in UNORM and sRGB,
    `A2R10G10B10_UNORM_PACK32`, `A2B10G10R10_UNORM_PACK32`, `R16G16B16A16_SFLOAT`, R8, RG8, R16 and
    RG16. That bit holds no modifier's image in place (Exported surfaces), and a plane's image in
    place takes the colour attachment usage whatever its texture's usage, so every dma-buf surface
    takes the copy form there, a window-sized `BGRA8Unorm` one among them, unless the consumer names
    modifiers: the same drivers list six block-linear modifiers for each of those formats whose
    features hold the colour attachment, and a dma-buf of one plane whose spec names them lies in
    place in one of them (Exported surfaces, Modifiers). The opaque fd surface of the same planes is
    in place where its pitch multiple divides the driver's pitch (above), its planes marked.
  - A plane whose texture asks a usage its image in place does not hold (`SurfaceCopy::Usage`):
    storage, for a `ShaderWrite` plane, where the tiling's format features lack what the optimal
    image has for it or the external image format query does not offer it with the handle. The
    plane's texture over the block's buffer is then an optimal image of that usage, and a kernel's
    writes through it reach the exported bytes by the copy back. No device measured takes it for
    an R8 plane: storage is in the `LINEAR` features of R8 and R8_UINT, and in the
    `DRM_FORMAT_MOD_LINEAR` modifier's where the device lists one, on the RTX 5080 Laptop GPU, the
    RTX 2080, the Iris Xe, the Radeon 780M, the RTX 3090, the RX 550 and the RX 7900 XTX.
  - A layout the device cannot meet (`SurfaceCopy::Pitch`, `SurfaceCopy::Start`): a pitch or
    start the consumer asks that the driver's linear images do not take. A pitch multiple of
    4,096 takes `SurfaceCopy::Pitch` on every device measured: the Radeon 780M, the RTX 3090,
    the Iris Xe, the RX 550 and lavapipe.
  - A plane whose image the device exports only in an allocation of its own
    (`SurfaceCopy::Dedicated`): the external image format query answers
    `VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT` for the plane's tiling and usage, or, on the
    opaque handle's route, the plane's image requires a dedicated allocation. Under AMD's open
    Linux driver (AMDVLK 2025.Q2.1) every route the runtime tries takes it, on the RX 7900 XTX
    and the Radeon 780M (the runtime's surface test), so the conformance cases `surface-textures-*`
    are refused at `replace_region` there; RADV on the same cards answers all ten exactly.
- RADV writes an image's displayable DCC (a retile) at each release of a writable image that has
  it to the foreign queue family (`radv_image_need_retile`, radv_cmd_buffer.c lines 16484-16500 of
  Mesa 26.3.2), so each part that uses a modifier plane with displayable DCC pays that write at
  its release, which no test measured. Which of the DCC modifiers the RX 7900 XTX and the Radeon
  780M list give an image displayable DCC is unread (Exported surfaces, Modifiers).
- A plane of a Direct3D 11 import (`Device::import_d3d11_surface`) is viewed in place only in the
  image's own format, the descriptor's and the descriptor's sRGB sibling, as its image lists no
  other format (Exported surfaces). A view in another format, which `PixelFormatView` usage lets
  a Metal texture over an IOSurface's plane take, is `Gap::TextureView` of
  `TextureViewKind::SurfacePixelFormat`: the import has no in-place form for it. The consumer
  takes the copy form of the same call for such a texture, a copy of the plane in a texture of
  its own, which it counts.
- On the Iris Xe (ANV, Mesa 26.2.6) a 4K dma-buf surface takes 3.05 ms for P010 and 1.80 ms for
  NV12 from the start of its make to the return of `Surface::wait_until_ready()` (medians of ten),
  where the M3 Max takes 1.62 and 1.22 ms to create an IOSurface of the same planes, make its two
  plane textures and clear both in one waited render pass. The make is 0.25 and 0.21 ms of it; the
  rest is the wait for the submission that moves the planes, the first command buffer to use the
  new memory, which the runtime records and submits on its own thread. That submission reaches
  its first GPU timestamp 2.94 ms after it is submitted for P010 and 1.43 ms for NV12, against
  0.26 and 0.32 ms without the moves, and the delay grows with the size. A fill of a newly
  allocated block of P010's size takes 8.50 ms at its first submission and 4.34 ms at its second,
  3.52 ms of GPU time in both. The device lacks the zero-initialize feature and the runtime writes
  no zeros there. The time is consistent with the kernel making the memory's pages resident at
  their first submission; which kernel work it is was not measured.
- On the UHD 630 under Intel's Windows driver (101.2145) a 4K surface exported as an opaque Win32
  handle takes 8.45 ms for P010 and 4.28 ms for NV12 from the start of its make to the return of
  `Surface::wait_until_ready()` (medians of ten), against the M3 Max's 1.62 and 1.22 ms. The
  driver's `vkAllocateMemory` of the planes' memory, 24,903,680 and 12,451,840 bytes, is 6.99 and
  3.40 ms of it. Of the same size and memory type, in another run, that allocation takes 0.23 and
  0.11 ms without `VkExportMemoryAllocateInfo` and 10.15 and 6.41 ms with it (8.07 and 4.92 ms
  without device addresses): 0.27 to 0.51 ms a MB across the runs. A buffer in the exported
  allocation takes the same GPU time at its first fill as at its second, 14.15 and 14.09 ms at
  P010's size. The ready wait is 1.12 and 0.61 ms.
- A shader uses a buffer's `gpuAddress` directly, unchecked, wherever the program holds one: a
  pointer member of an argument buffer, an address it wrote into a buffer, a pointer it made from
  an integer. The stored word must be a buffer's `gpu_address` plus an offset inside that buffer,
  and a buffer the consumer did not place at the address its guest asked for has a `gpu_address`
  other than that one. A stale address, of a released buffer, can still fault the device. An
  address in an exported block is one the consumer read from rt before the commit of the command
  buffer that writes through it (`Buffer::gpu_address` of a buffer in the block, whose
  `BlockInfo` states no address): a write through an address made any other way does not reach
  the textures over the block, whose copies in owe nothing for it (Textures over a buffer).
- rt caps a buffer at 2 GiB (`MAX_BUFFER_LENGTH`), where the M3's Metal allows 38.88 GiB
  (`maxBufferLength`, 41,747,087,360 bytes), about twenty times as much: shaders reach a buffer's
  bytes by 32-bit offsets from its bind address, and lifting the cap would put 64-bit offset
  arithmetic on every buffer access. The word rt pushes for a buffer slot is the slot's address
  less 2^31; an access adds its 32-bit offset plus 2^31 to that word, zero-extended, which is the
  offset read as signed in one 32-bit add. In a probe of one particle kernel that form was within
  0.7% of a zero-extended offset (inexact below the bind address) on the RX 7900 XTX and two
  Radeon 780Ms, at the kernel's grid and at four times it, where a sign-extended offset was 6.8
  to 9.5% slower. On the Intel UHD 630's Windows driver the compute harness
  measured three of its 38 workloads slower in this form than in the sign-extended one:
  image_filter by 3.4%, dispatch_chain by 2.6% and burst_160 by 2.2%, the median moving 0.05%.
  Each reaches a buffer through a computed index. On that device (Gen9) the cause is inferred, not
  measured: one more 32-bit add per access, which it does not fold into the index's shift. On the
  Iris Xe (Gen12, Mesa's ANV) the form's median over the harness's 38 workloads is +0.03%, with
  three rows up (alu and long_4cb 14%, image_filter 7.6%) and three down (zero_products 18%,
  vote_loop 9%, frame_5cb 7%). There a change in the code that runs before an otherwise identical
  loop moves the kernel by -18% to +14%, by a mechanism not shown: not the code's placement, not
  the instruction count, not the thread payload and not register numbers. ANV's compiler has no
  64-bit integer add on Gen12, so each access through an address costs, beyond a binding-table
  access, a compare for the carry, an add of the high word and four moves that pack the address
  into the message, and the bias one 32-bit add more: the particle kernel's loop, which reads
  once an iteration, is 31 instructions there. That kernel alone, back to back, takes 1.26 times
  as long per dispatch as a native Vulkan program of the same work (502.0 against 397.0
  microseconds), its output bytes equal to the native program's. Intel's Windows driver on Gen12
  is unaudited. In a probe of constant reads, 32-bit offsets bought 4.3 to 6.6% on AMD cards and
  more on the RTX 3090, where a 64-bit sum was 8.9% slower on the RX 7900 XTX. Mesa's compilers do
  not follow an address whose two words were added apart, so they do not join neighbouring reads
  made so. A function therefore reads the neighbouring words that one block of it loads at
  constant offsets of an argument nothing writes from one address (docs/API.md, section 10).
  Against an address for each load, over recorded frames with the two forms alternated, that takes
  15.1% off the GPU time of the Iris Xe (4,771 to 4,783 against 5,625 to 5,636 ms), where ANV on
  Gen12 reads fewer than four words at a uniform address once for each lane and four or more once
  for all lanes. RADV reads such an address with a scalar load in either form: 1.7% on the
  Radeon 780M (2,011 to 2,017 against 2,047 to 2,050 ms) and 0.3% on the RX 7900 XTX (5,469 to
  5,478 against 5,486 to 5,489 ms). On the RTX 2080 the two are inside one another's spread. A load
  at an offset known only at run time, of an argument something writes, or with no neighbour in its
  block still makes an address of its own. A longer buffer is `Refusal::BufferTooLong`.
- A dispatch whose indirect arguments, an execution of indirect commands whose range, or an indexed
  draw whose indices, start at a byte of their block that is not a multiple of 4, or of the index
  size, is refused (`Refusal::ArgumentPlace`).
  Metal's offset rules keep both at that multiple of the buffer's start, so only a buffer that
  starts off it meets this: a no-copy buffer over a pointer that is not a multiple of 4 (indirect
  arguments) or of the index size (indexed draws), which documented Metal does not allow, its
  pointer being page-aligned. The consumer places every other buffer at an aligned byte. Such a
  buffer is still made and its other uses run; only the dispatch or draw is refused.
- A texture over a buffer in host memory's import (`Device::import_host_memory`) is in place on
  an integrated or CPU device alone (`Device::has_unified_memory`, Vulkan's device type, the query
  that keeps one copy of a Managed buffer), and on a discrete or virtual device the counted copy at
  each use (`OverCause::HostMemory`), its bytes copied into an image of its own before
  the submissions that use it and back after a command writes it, where Metal copies nothing. Each
  such copy took 9.58 µs of GPU time for an `A8Unorm` 96x24 (2,304 bytes) and 633.5 µs for a
  `BGRA8Unorm` 1024x1024 (4 MiB) on the RX 7900 XTX (RADV, Mesa 26.3.2), and 25.6 µs and 2132.2 µs
  on the RTX 3090 (NVIDIA 620.85.02): the GPU time of the runtime's own command buffers, which
  carry the copies, over 64 uses of one texture, each a command buffer of one dispatch that samples
  every texel, divided by 64, at the median of 5 rounds.

  No size and no usage puts such a texture in place on a discrete device. Four cards were measured
  with textures over imports of their own: `RGBA8Unorm` at each power of two of bytes from 1 KiB to
  4 MiB and `A8Unorm` at 16 and 64 KiB, in place (a measurement build that took them so) and as the
  counted copy. Each was used 1 and 16 times, a use being a command buffer, committed and waited for,
  of one dispatch that samples every texel (`r1`), of sixteen (`r16`), or of one dispatch that writes
  every texel followed by the host's read of them (`w`). A texture's cost was the GPU time of its
  uses' command buffers and of the runtime's own, which carry the copies and the in-place texture's
  restore pair, at the median of 5 rounds, without the validation layer.
  - Read alone, in place costs more at every size on the RX 7900 XTX (RADV, Mesa 26.3.2) under
    repeated reads: with `r16`, each use from the second on took 76.7 µs in place against 68.9
    copied at 1 KiB, and 103.3 against 64.0 at 16 KiB. Each of its sixteen dispatches reads host
    memory across the device's link, where the copy's reads are local. The NVIDIA cards gain in
    place up to a size, and that gain is given up for the XTX's loss. Counting every workload from
    the second use on, the gain runs up to 64 KiB on the RTX 2080 (NVIDIA 620.85.02; at 16 KiB with
    `r1`, 63.0 µs for two uses in place against 83.9 copied) and up to 16 KiB on the RTX 3090
    (620.85.02; 93.9 against 105.4) and on the RTX 5080 Laptop GPU (615.71.09; 39.3 against 44.1).
  - Written (`w`, sixteen uses), in place costs less on the XTX at every size (11411 µs against
    20937 at 4 MiB), but more past a size on each NVIDIA card: from 512 KiB on the RTX 2080 (6868.6
    against 6796.7), from 2 MiB on the RTX 3090 (36293 against 35843) and from 128 KiB on the RTX 5080
    Laptop GPU (742.6 against 389.1).
  - A make that ran the restore pair on such a device would wait for the frames in flight. Each
    frame ran a card's dispatches over a 2048 by 2048 Private texture (their count doubled until one
    frame took 3 ms of GPU time), made a 64 by 64 `RGBA8Unorm` texture over host memory and sampled
    it once, with two frames in flight. Over 195 frames, the make took a median of 1740 µs against 48
    copied on the RX 7900 XTX, 3653 against 102 on the RTX 2080 and 6773 against 47 on the RTX 5080
    Laptop GPU. Each frame's wall time grew by 8.7, 17.6 and 14.2%. Leaving the pair to the texture's
    first use kept the make at the copy's (47, 64 and 40 µs), but would let that submission revert
    a host write landing between its save and its write-back.

  The RX 550 was not run.

  In place (Imported blocks) it costs one pair of counted copies in its life, where Metal copies
  nothing: the save and the write-back of the bytes bound under its image around its move out of
  the undefined layout, the layout Vulkan makes such an image start in
  (`VUID-vkBindImageMemory-memory-02989`, `VUID-VkImageCreateInfo-pNext-01443`) and lets that move
  discard the bytes. The make runs the pair in the submit thread's next submission, its own or, in a
  batch of its own ahead of the group's command buffers, a group's, and returns once that batch
  completed (Imported blocks), so a host write before the make, or after it returns, holds. A
  host write to those bytes from another thread while the make runs may be lost, and a host read
  of them then may see them undefined, where Metal's make touches no bytes; the make waits for the
  GPU work already submitted, as well as for its own. A caller that can have such a writer gives
  the make a `RestoreFence` (Imported blocks) and fences the writer between its `before` and
  `after`, which hold the save, the move and the write-back. The pair copies the texture's bytes
  out and back, so the make's time grows with its size. A make of a 1920 by 1080 BGRA8Unorm texture in
  place takes, in microseconds (the median of 16 makes, then the largest), 848 and 1149 on the
  Apple M3 Max (KosmicKrisp 26.3.1), 720 and 1426 on the Radeon 780M (RADV, Mesa 26.2.6) and 3499
  and 3927 on the Iris Xe (ANV, Mesa 26.2.6); one of 16 by 4 texels takes 436, 278 and 420, and a
  make that is the counted copy 25 to 60. The span a `RestoreFence` holds, from its `before`
  returning to its `after` being called, is most of the make: in microseconds (the median of 16
  fenced makes, then the largest, without the validation layer), 455 and 645 for 1920 by 1080
  BGRA8Unorm on the Apple M3 Max (KosmicKrisp 26.3.1), 603 and 877 on the Radeon 780M (RADV PHOENIX,
  Mesa 26.2.6) and 3267 and 3504 on the Iris Xe (ANV, Mesa 26.2.6); for 16 by 4 RGBA8Unorm texels
  328 and 396, 120 and 169, and 507 and 934. The span holds the batch that carries the restore and
  the GPU work submitted ahead of it since the make's first wait, so another thread's command
  buffers submitted in that time lengthen it. A group's command buffers that go in the same
  submission, behind the restore's batch, do not. In a guest's colour-grading benchmark on the Iris
  Xe (ANV, Mesa 26.2.6), with the host kernel's udmabuf at its stock list limit of 1024 ranges, the
  restoring makes' first waits took 2.86 and 3.15 s and their spans 2.01 and 2.56 s of a 153 s run
  (1.3 to 1.7%); with the limit at 32768 the first waits took 0.054 and 0.081 s and the spans 0.060
  and 0.110 s. The make cannot wait for less: the device has one queue, and a wait for the restore's
  batch returns only once every batch submitted before it completed (Vulkan section 7.2, "Implicit
  Synchronization Guarantees", and a semaphore signal's first synchronization scope). In place,
  every read of the texture is a read of a linear image, as of any
  texture over a Shared buffer in place, where the copy's image is optimal. The device type chooses
  because of what a frame costs each way. Measured with a 1920 by 1080 RGBA8Unorm texture over host
  memory that the CPU writes whole each frame and a 1080p pass of 1 or 4 draws that read its every
  texel, the per-use copy against in place, in microseconds a frame (median of six alternating runs
  of 300 frames each):
  - Apple M3 Max, integrated (KosmicKrisp 26.3.1): 1016 against 843 at one draw, 1043 against 888 at
    four (in place 0.829 and 0.852 of the copy).
  - Intel Iris Xe (RPL-P), integrated (ANV, Mesa 26.2.6): 3069 against 2630 at one draw, 4810
    against 5381 at four. A full 1080p read of the linear image costs about 360 more than a read of
    the copy's optimal image, and the copy it replaces about 480 to 500 a frame, so in place costs
    more from about two full reads a frame.
  - AMD Radeon 780M (Phoenix), integrated (RADV, Mesa 26.2.6): 696 against 536 at one draw, 1025
    against 793 at four (in place 0.770 and 0.774 of the copy).
  - AMD Radeon RX 7900 XTX, discrete on OCuLink (RADV, Mesa 26.2.6): 1602 against 1561 at one draw,
    1743 against 1579 at four, within the runs' spread: its shaders read host memory in place at the
    copy's own rate, about 6.7 GB/s.
  - NVIDIA RTX 3090, discrete behind Thunderbolt (620.70.06): 5219 against 12522 at one draw, 5291
    against 12564 at four: its copy moves the bytes at about 1.98 GB/s and its shaders read them in
    place at about 0.72 GB/s.

  Where the device's external image query offers no linear image of the texture's format and usage
  for host memory's handle, the texture is the counted copy at each use on any device. Asked of
  lavapipe, RADV and ANV of Mesa 26.2.6, NVIDIA's 620.70.06 and Mesa 26.3.1's Mac driver over 13
  colour formats, read, written and rendered, the query offers host memory's handle a linear image
  of every format and usage it offers one of without a handle. So that copy stays where the linear
  tiling offers no image of the format and usage at all, as over a Shared block, and on the Mac
  driver (KosmicKrisp) for every texture with render-target usage, since it makes no linear colour
  attachment with or without a handle. On the Apple M3 Max (KosmicKrisp, Mesa 26.3.1), the query for
  a linear image with the runtime's own usage, colour attachment among it, and flags answers
  `VK_ERROR_FORMAT_NOT_SUPPORTED`, with host memory's handle and without it, for the four kinds of
  texture with render-target usage that a consumer's walk made over host memory: R8Unorm at 1920 by
  1080 and RG8Unorm at 960 by 540, read and rendered; RGBA8Unorm at 18, 24, 36 and 48 pixels, read,
  written and rendered; RGBA16Float at 16 to 1024 pixels, read and rendered. Without
  colour-attachment usage it answers each of the four formats importable, compatible and not
  dedicated-only, up to 16384 by 16384. So each such texture is the counted copy at each use there,
  chosen by that query alone, at the uses that do not attach it too. For those an image without the
  attachment usage could lie in place, but its make would run the restore pair above, and a host
  write to the bytes while it ran could be lost, where the counted copy's make touches no byte of
  the buffer. Moving the image on the host (`vkTransitionImageLayout`) asks for the same write-back:
  the image starts in the undefined layout all the same, and the move may discard the bytes. The
  copies at those uses could go if Vulkan let a linear image over a host-pointer import start in
  `VK_IMAGE_LAYOUT_PREINITIALIZED`, whose move out keeps the bytes. In a consumer's walk on the
  Apple M3 Max at this form, 29 textures over host memory lay in place, and host memory's 2,327
  counted copies, 982.3 MB with the in-place textures' restore pairs among them, were at least 906
  MB (92%) of textures with render-target usage; six kinds read by shaders alone, of at most 32 KB
  each, carry the rest, at most 76 MB. Those pages are the Mac and Windows hosts' imports by address
  and, on Linux, pages not imported as a dma-buf (on the RTX 3090, all of them; on the Iris Xe,
  those one dma-buf cannot hold, Imported blocks). Documented Metal asks for no call before a CPU
  write to a Shared buffer reaches a texture over it, so the runtime has no call to hold a copy for.
- A texture over a buffer in a dma-buf's one import is the counted copy too on a device that
  offers no linear image for a dma-buf import without a dedicated allocation and no explicit
  `DRM_FORMAT_MOD_LINEAR` image for it, where the driver refuses that image's plane or lays it
  at another offset or pitch than the one asked, and where
  the device's allocations are spent (Imported blocks). On the Radeon 780M (RADV) the external
  image query refuses the dma-buf handle with linear tiling, and each image of a DRM format
  modifier it offers requires a dedicated allocation, which cannot be bound in the buffer's import:
  "If image requires a dedicated allocation (as reported by vkGetImageMemoryRequirements2 in
  VkMemoryDedicatedRequirements::requiresDedicatedAllocation for image), memory must have been
  created with VkMemoryDedicatedAllocateInfo::image equal to image"
  (`VUID-vkBindImageMemory-image-01445`); such a texture takes the explicit image on an import of
  its own instead (above). On the RTX 3090 (NVIDIA) the runtime imports no
  guest dma-buf: the first type the fd's query offers there is neither a coherent type nor device
  memory (Imported blocks), so its pages take the host-memory import above. On the Iris Xe (ANV)
  a dma-buf is imported into type 1, and a texture over a buffer in that import is in place, its
  move home one acquire and no copy, at a pitch of 256 bytes and as a render target at 32. There the
  consumer's no-copy pages that one dma-buf cannot hold take the host-memory import above: one
  dma-buf holds only what udmabuf's stock limit of 1,024 runs allows (about 4 MiB of a guest
  buffer), and the runtime binds several dma-bufs behind one buffer only where the device has a
  granule, which the Iris Xe has not (Imported blocks). Each of these is a known gap, reopened only
  by a measured copied share above 5% of a frame on that card.
- A texture over a buffer in an import over several dma-bufs (`Device::import_dma_bufs`) is the
  counted copy too: the block's buffer is sparse, bound to one import per dma-buf.
- A texture over a buffer in an exported block is the counted copy of a texture over a buffer on
  every device (`Metrics::over_copies`). The runtime makes no image in an exported block's memory,
  which is dedicated to its buffer. A decoded picture in an exported block is then one copy a plane
  into the plane's image, made by the first submission that uses the picture after the consumer's
  `external_writes_done`; later submissions that only read it copy nothing, and a picture the
  decoder writes over before any use is not copied. In the video decodes we replay (two planes a
  picture: 3,110,400 bytes for an 8-bit 1920x1080 picture, 24,883,200 for a 16-bit 3840x2160 one),
  that is 2 copies and about 8.6 MB a picture used, and a picture's copies take 0.288 ms of GPU time
  on the Radeon 780M, 0.294 ms on the RX 550, 0.520 ms on the Iris Xe (Raptor Lake) and 0.653 ms on
  the RTX 3090. In a 336-second guest walk on an RTX 3090 (a build of the runtime that copied a
  texture over any import), all 13,613 such copies (228.6 MiB) were of textures over imported
  memory, 1.05 copies and 16 KB a frame on average over 13,005 frames and 78 copies in the worst
  one; no texture over a block of the runtime's own was copied.
- A texture over a Private buffer in the counted copy form is copied in once after each event that
  changes its bytes (Textures over a buffer), where Metal copies nothing. A write through an
  address outside a command's bound slots and declared resources may reach any Private block the
  consumer took, whose address its `BlockInfo` states, so each submission that makes one owes
  every such texture its copy in, written or not. A Private block that holds a heap texture's image
  or a Managed buffer's device copy keeps the Shared rule for its textures, a copy in each
  submission that uses one, since those writes are not tracked by the bytes they land in.
- A driver may hold every other thread's submits for the length of a make or free of memory.
  NVIDIA's Linux driver does (620.70.06, an RTX 3090 and an RTX 2080): a submit made while another
  thread is inside `vkAllocateMemory` or `vkFreeMemory` waits until that call returns, device-local
  memory included, and calls made back to back hold it through all of them. The longest submission
  beside one call, against 1.76 ms for an empty submission on the RTX 3090 and 2.08 ms on the
  RTX 2080:

  | Memory | Length | Beside a make | Beside a free |
  |---|---|---|---|
  | device-local | 16 MiB | an empty submission's | an empty submission's |
  | | 256 MiB | 6.6 to 8 ms | about 5 ms |
  | host-visible, coherent and cached (Shared) | 16 MiB | 3.3 ms at the median, 4.5 ms at most | 4.1 ms at the median, up to 19 ms on the 3090 and 15.4 ms on the 2080 |
  | | 64 MiB | 15.2 ms on the 2080 | 69.5 ms on the 2080 |
  | | 256 MiB | 51 ms on the 3090, 58 ms on the 2080 | 93 ms at the median, up to 207 ms on the 3090 and 242 ms on the 2080 |

  A free of a host-pointer import (`Device::import_host_memory`) took a median 0.65 to 0.77 ms and
  up to about 22 ms on the RTX 3090, a median 1.9 to 2.9 ms from 4 MiB up.

  rt frees one idle allocation at a time, once the idle rule finds it due, whatever the queues are
  doing. As each of its allocations and frees returns, the block-maker thread marks the
  `vkQueueSubmit2` calls of rt's inside the driver then, and starts its next one only once all of
  them have returned; with none left inside it goes straight on, and what it made is handed on as
  its call returns. So a submit waits out at most one of its calls, the one it met. Its calls are
  the makes of the pool's 16 MiB units and of the runtime's fixed-size internals, and the frees of
  idle allocations, of the imported and exported blocks given back, of textures' allocations of
  their own and of surface planes' imports. The frees an allocation whose first call failed for
  want of memory makes in its own pass, on the consumer's thread too (Memory blocks and buffers),
  follow the same rule. On the RTX 3090, giving back 1 GiB of Shared memory in 16 MiB frees held
  the worst submit for 75.3 ms made back to back, and for 20.6 ms with this wait between them.

  A single call still holds a submit for its own length: a take longer than a unit allocates its
  own length on the consumer's thread, with no wait, and that allocation goes back to the driver in
  one free of its whole length. A take that leaves its class no wholly free unit sets the
  block-maker making the class's next allocation at once, so the take's own first submission can
  wait out that allocation, about 0.6 ms for a 16 MiB Private one on either card.

  `Metrics::allocations_freed` counts the frees, `Metrics::submissions_during_frees` the submit
  calls that met one of the block-maker thread's, or one of an allocation's own pass, and
  `Metrics::submit_call_nanos_during_frees` their time; `Metrics::maker_memory_calls` counts the
  thread's calls, `maker_yields` the ones after which it waited, and `maker_yield_nanos` the time.
- Under AMD's open Linux driver (AMDVLK 2025.Q2.1) on a Radeon 780M, a 16 MiB allocation takes over
  5 ms about one time in eight. In one 591-second guest desktop session, 60 of the block-maker
  thread's 502 allocations took over 5 ms, the longest 129.1 ms, and 8 of the 62 made on a caller's
  thread did, the longest 35.5 ms. The pool keeps one wholly free 16 MiB unit per class made ahead,
  so textures made in a burst, faster than one allocation each, take their blocks on the call, and
  that `Device::new_texture` waits for the allocation: 49 of the session's 350 texture blocks were
  made so, the longest in 29.06 ms. The pool holds no more memory ahead to avoid it. A take that
  waits for the unit that thread is making (`Metrics::take_unit_waits`) waits out that make's tail.
- NVIDIA's Linux driver allocates host-visible memory at about 0.14 ms per MiB on an RTX 3090 and
  0.2 ms per MiB on an RTX 2080, in every form we tried (plain, with a device address, dedicated,
  cached or not), against about 0.03 ms per MiB for device-local memory on the 3090. Device-local
  memory made dedicated to its buffer allocates 7 to 30 times as fast there and frees 5 to 20 times
  as fast, with nothing moved to its first use (547 MiB in 0.51 ms against 15.48 ms, freed in 0.81
  against 15.95 ms). The runtime's pool allocations are plain: they hold textures, which Vulkan
  keeps out of memory dedicated to a buffer (`VUID-vkBindImageMemory-memory-10926`), and on a Radeon
  780M and an Iris Xe a dedicated allocation with its first fill was not faster (up to 8.7% slower).
  A take longer than the pool's 16 MiB allocations allocates on the calling thread and pays it
  there: in one consumer's replay stream on the 3090, six Shared takes of 547 MiB took about 70 ms
  each, and its Shared takes past 16 MiB took 1.46 s of the stream's 210 s; on an RTX 5080 Laptop
  GPU (NVIDIA 615.71.09) one Shared take of 547.2 MiB took 92.1 ms in one guest session and 74.1 ms
  in another, each begun with empty caches. The pool keeps no memory to avoid it, so a program
  that gives a long allocation back and takes one again after a pause, once the idle rule has
  freed it, pays the driver's make each time; `Metrics::consumer_allocation_nanos` counts it.
  On the 3090 (driver 620.70.06), 64
  MiB of rt's Shared memory type costs about 12.5 ms in `vkAllocateMemory`, with or without a device
  address, and 2.75 ms more for rt to zero it through its mapping. Host pages a process maps itself
  and imports by host pointer cost about 5.8 ms for 64 MiB there, 5.4 ms of it the import, and
  importing fresh pages so takes 0.35 to 0.54 times as long as allocating them, from 16 to 256 MiB
  on both cards. No host-visible type outside the card's 246 MiB device-local heap is cheaper, and a
  Shared allocation is the driver's own memory on every device, so the import is not open to it. A
  view of guest pages, one mapping a page and none populated (29.7 MB in 7,261 mappings), imports by
  host pointer in 6.6 to 6.8 ms median and 10.8 ms at most there, on the CPU in the driver with one
  page fault a page (3.4 to 5.1 ms with the pages present), and its free takes 30 to 31 ms, about
  1.03 ms per MiB (a standalone program). Beside another thread's allocation or free such an import
  waited up to 100 ms on the driver's own lock, which the runtime does not choose. A longer import
  holds the lock longer: on the RTX 2080 the free of one of 547 MiB (73,000 to 87,000 runs of
  pages) held other threads' imports for 305 to 431 ms, in 23 of 29 sessions of one consumer. It is
  one call, so no wait between the runtime's calls shortens it. In another
  consumer's replay stream on the 2080 (the same driver), the first 1138 frames make 304 Shared
  takes of 9.5 GiB, whose allocations took 0.90 to 0.93 s in two plays, under 1% of the play. On
  three loading frames of 1.3 to 3.6 s they are 6 to 8.3% of the frame (at most 301 ms of 3.64 s);
  in the play that listed every frame, they are at most 1.7% of any other.
- On the AMD kernel driver (amdgpu) a Shared allocation's make gathers its pages inside the driver's
  create, under the reservation of the device's page tables, which every submit, import, map and
  close on the device also takes. With the host's free memory low the kernel compacts memory first,
  and those calls wait behind it. On a Radeon 780M (RADV of Mesa 26.2.6, Linux 7.3.3), with the
  host's free memory at 303 to 318 MiB before each set of makes, beside 8 GiB of resident shared
  memory and 20.5 to 21.0 GiB of page cache, 16 MiB makes met 5.2 and 6.9 compaction stalls each on
  average in two passes, and the longest submit held behind one took 13.87 ms (a standalone
  program). In a guest walk on a 780M the long 16 MiB makes met 5 to 18 compaction stalls each, and
  8 of the 9 submits of 5.3 to 22.6 ms waited behind a make. In another walk there two makes
  back to back took 680 and 756 ms, and nothing was presented for 1.49 s; one of 549 ms was met on
  an RX 7900 XTX. The runtime keeps its one unit length on every device, since a shorter unit would
  move makes onto the take path (a take longer than a unit allocates on the caller's thread), and it
  keeps no memory to avoid the call.
- An allocation, a submission or a recording that fails for want of memory frees only the pool's idle
  allocations whose work completed, and what was given back with no work to wait for, before its
  second call, and an allocation waits for no work: memory that a command buffer in flight
  still holds (an allocation idle since a block given back under it, a release waiting for it) is
  not given back first, so such an allocation spills or fails as it does with nothing idle. Each
  class's reserve, one idle 16 MiB unit, stays too.
- On a full discrete card a Private block the consumer takes goes to another memory type, host
  memory where the card has no other device-local type, and the kernels that read a Managed
  buffer's device copy placed there read it across the host link:
  `Gauges::managed_spilled_bytes` counts those buffers' bytes while they live.
- On a device that keeps a device copy of a Managed buffer, each commit that takes a copy-in
  records its copies into a command buffer of the runtime's own, beside the committing command
  buffer's: one more command buffer in the submission that takes it
  (`Metrics::runtime_command_buffers`), and the barrier after its copies, a pair where textures
  over the ranges in images of their own take copies in (`Metrics::upload_barriers`). A commit
  takes the ranges of the buffers its own encoders name, and the first bytes of the buffers made
  since the last commit, so a program that names ranges of several buffers and commits command
  buffers that each name some of them pays that command buffer and its barrier at each of those
  commits, where one copy-in for all the ranges would take the same bytes.
- For a range of a Managed buffer named with `Buffer::did_modify_range`, a copy-in copies more than
  the range: the whole buffer, up to `WHOLE_COPY_IN` bytes (64 KiB, the same on every device), while
  no command may have written its device copy (Memory blocks and buffers). Metal's documentation
  promises the range named alone, and a program that relies on more is one whose bytes Metal leaves
  undefined; a Radeon Pro 5300M gives it the whole buffer, at 64 MiB too. So a longer buffer's
  bytes that a program changed and never named stay old here and are new on that Mac, and so are
  those of a buffer the GPU wrote once and the program then synchronized, which takes the ranges
  named alone for the rest of its life.
  The whole buffer adds no copy, only bytes to one. A copy-in of so many bytes and the one small
  dispatch after it take, in GPU time, medians of 200:

  | Card | 256 bytes | 64 KiB | 256 KiB | 1 MiB | 4 MiB |
  |---|---|---|---|---|---|
  | RTX 5080 Laptop | 4.2 us | 6.8 us | 17 us | 45 us | 162 us |
  | RX 7900 XTX | 3.8 us | 13 us | 40 us | 150 us | 591 us |
  | RTX 2080 | 9.5 us | 35 us | 110 us | 409 us | 1.6 ms |

  The time follows the bytes on each card, with no size where it turns, so the bound is a choice,
  not a crossover. The copies go ahead of the frame's first pass, which waits for them, so a frame
  pays the bus for them. A recorded web page that draws in 3D and names a little of a few 256 KiB
  buffers each frame, played as fast as it goes, takes a frame (the mean of the plays' means, and
  their range):

  | Card | Ranges alone | 64 KiB | 1 MiB | 4 MiB |
  |---|---|---|---|---|
  | RTX 2080, two plays | 8.16 (8.06 to 8.25) ms | 8.22 (8.14 to 8.30) ms | 8.81 (8.66 to 8.96) ms | 8.75 (8.70 to 8.80) ms |
  | RX 7900 XTX, six plays | 6.47 (6.41 to 6.55) ms | 6.51 (6.39 to 6.56) ms | 6.67 (6.63 to 6.71) ms | 6.66 (6.47 to 6.73) ms |

  The RTX 2080 is in an external box on a Thunderbolt link, which carries 1 MiB in the 0.41 ms
  above, about 2.6 GB/s; the RX 7900 XTX's link carries about 7 GB/s and the RTX 5080 Laptop's
  about 23 GB/s. So the bound is 64 KiB, which costs neither card played time outside its plays'
  range, and which holds the buffer of node matrices that showed the need, of tens of kilobytes. A
  program that leaves bytes of a longer buffer unnamed is right on the 5300M, which shows no bound,
  and may be wrong here. A comparison of both copies' bytes at every commit of three recorded
  programs found none reading an unnamed byte of a buffer longer than 64 KiB; it follows the CPU's
  writes, the ranges named and the blits, not what a shader writes.
- A new buffer's zeros are the runtime's on every device: a Shared buffer's are written through
  the mapping inside `Device::new_buffer`, which pulls the first touch of every page into the
  call, where Metal pays it at the program's first write. On the Iris Xe a new Shared buffer of
  144 MiB takes 24 to 34 ms to make, almost all of it that zeroing: the driver's
  `vkAllocateMemory` of it takes 0.01 ms. Into the fresh pages of a new allocation the write runs
  at 7.9 to 8.5 GB/s under RADV (Mesa 26.2.6) on the Radeon 780M (Phoenix and Hawk Point), the
  RX 550 and the RX 7900 XTX, against 25.5 to 27.4 GB/s under NVIDIA's driver (620.70.06) on the
  RTX 3090 and RTX 2080, and 24 to 27 GB/s for the same `memset` into fresh pages of the host's
  own memory on those hosts; into pages written before, 73 to 97 GB/s on every one of them.
  So a new long Shared buffer costs at its make what a Mac pays at its first write. In a guest
  on the runtime, making a new 547 MiB Shared buffer and writing it once took 191.2, 152.6 and
  146.3 ms for the first three in a process on an RTX 3090, and 252.3, 110.0 and 106.7 ms on a
  Radeon 780M. On a Mac with a Radeon Pro 5300M the make took 0.179 ms, its first write pass 221.27
  ms and a second pass 18.99 ms. A make plus its first write is at or under the Mac's on both cards,
  except the 780M's first in a process. `Metrics::long_take_zero_writes` counts the zeroing of takes
  past the 16 MiB unit. The runtime does not use `VK_EXT_zero_initialize_device_memory`: under RADV
  (Mesa 26.2.6) an RX 7900 XTX's memory allocated with its flag read other processes' bytes.
- rt takes no block of the pool again at its device address (Replaying a block's address) on Intel's
  driver for Windows, at any version, by the driver-bug row `floor::DriverBug::CaptureReplay`:
  while one device of a process lives, `vkCreateBuffer` with the capture-replay flag fails on every
  other device of it (`VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, with no address asked for), so the
  second would hold no memory. Measured on a UHD Graphics 630 at 101.2140, where one device alone,
  and one made after another was destroyed, makes such buffers and takes them again at their
  addresses. ANV, Intel's driver under Linux, is not of the row.
- rt takes no block of the pool again at its device address (Replaying a block's address) on AMD's
  proprietary driver (`VK_DRIVER_ID_AMD_PROPRIETARY`), at any version, by the driver-bug row
  `floor::DriverBug::CaptureReplay`: `Limit::NoCaptureReplay`, no allocation made with a
  capture-replay flag. Three reporters lost a device there under Windows, on Radeon RX 6000 cards
  and a Radeon 780M (at 26.11.2), at an invalid read of an address whose low 40 bits look like
  ordinary memory's and whose bits 40 to 47 are those of the range at the top of the address space
  that memory made with the flag has to itself. It was reported only with memory so made. That one
  half of an address is paired with another's is inferred, not proven: no machine here has the
  driver, no minimal repro shows the fault and no fixed version is known,
  so the row holds every version. RADV, which drives the same cards under Linux, is not of the row.
- rt takes no block of the pool again at its device address (Replaying a block's address) on
  NVIDIA's driver, at any version, by the driver-bug row `floor::DriverBug::CaptureReplay`
  (`src/driver_bugs.rs`): `Limit::NoCaptureReplay`, no allocation made with a capture-replay flag. A
  replay needs `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` on every allocation a guest's
  buffer lies in, and a texture over a buffer is a linear image bound over that buffer's memory.
  There, where a linear image and a buffer are bound over the same range of memory allocated with
  that flag, and the range is written through the buffer, a copy out of the image can read bytes
  other than the buffer holds. Iterations read wrong with the flag, in a program that writes, binds
  and copies as the row's repro does; without it, none in 51,200 on the same cards, and the
  buffer's own copy right in all:

  | Card and driver | Wrong, of iterations with the flag |
  |---|---|
  | RTX 2080, 620.70.06 | 64 of 28,800 |
  | RTX 3090, 620.70.06 | 2 of 19,200 |
  | RTX 2080, 620.85.02 | 0 of 20,800 |
  | RTX 3090, 620.85.02 | 5 of 44,000; 2,663 of 38,400 with four processes of the repro at once |
  | RTX 5080 Laptop, 615.71.09 | 0 of 48,800 |

  No other version is measured, and at 615.71.09 no RTX 20 or RTX 30 card, so whether that version
  or that card is without the fault is not known: the row holds every version until such a card is
  measured on an older driver. In whole runs of the conformance replay on the RTX 2080 at 620.70.06,
  the case fresh-texture-over-buffer-private read other bytes in none of 6 with the device feature
  `bufferDeviceAddressCaptureReplay` enabled and no flag on any allocation, in 4 of 6 with the
  memory's flag on every allocation of the pool, and in 4 of 6 with
  `VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` on their buffers as well.
- An exported block is not taken again at its device address on any device, nor an import of host
  memory, nor any import on a device whose external buffer query offers no sparse buffer with the
  capture-replay flag for a dma-buf (`Refusal::Unreplayable`). On the Iris Xe Mesa's Intel driver
  (26.2.6) offers a dma-buf import for no buffer made with a flag, though such a buffer took its
  address again there in each of 3 new processes; what the query refuses is not used. Host
  memory has the same way on RADV, unbuilt: its consumer imports dma-bufs there. A
  no-copy buffer over a guest's own pages is an import, so a guest that holds its `gpuAddress` finds
  the buffer elsewhere after a resume there; the consumer asks each block (`Block::capture_info`)
  and decides.
- A device that replays an import's address binds one dma-buf's import into a sparse buffer whether
  or not its consumer ever suspends, which costs host time at each import and each free (Imported
  blocks has the figures).
- A device that does not report `bufferDeviceAddressCaptureReplay` takes no block again either
  (`Limit::NoCaptureReplay`): Mesa's lavapipe and KosmicKrisp do not.
- Where capture and replay is on (Chosen by a query, "Capture and replay"), a device whose
  consumer never suspends makes its memory with the flags too. One measured row pays for them: on a
  Radeon 780M (Phoenix, RADV 26.3.2) the harness's `draw_full`, a synthetic test of 64 draws that
  each cover a 512 by 512 target, takes 216.5 us of GPU time against 215.9 without the flags (0.25%),
  in each of two sets of six runs a side. Every other harness row measured there, and every one on an
  RX 7900 XTX, an RX 550 and an Iris Xe, stays inside its own runs' spread.

## Set 1 and index grants

Shaders reach textures and samplers by index (`docs/RESOURCE-ID.md`). Every pipeline takes set 1,
one descriptor set the device makes at creation, of seven arrays whose element `i` is the object
whose `gpuResourceID` holds index `i`: 65,536 sampled textures and then 65,536 second elements
(binding 0, plus an optional 4,096-element fetch tail past `2 * 65,536` when the device's
update-after-bind limits fit it beside set 1, set 2, set 3 input attachments, colour attachments
and set 0, for unswizzled `[[color(n)]]` fetches of swizzled attachments on feedback-loop and
shadow paths and unswizzled blit readback of swizzled multisample depth/stencil textures and of
multisample colours as their bytes), 65,536 storage textures and then 65,536 level elements
(binding 1), 8,000 samplers of
each use, plain, depth comparison and integer texture (bindings 2, 3 and 4), and 65,536 uniform and
65,536 storage texel buffers, the texture buffers (bindings 5 and 6). A texture's index is the same element of both
texture arrays: one with a storage view takes both, any other the sampled one alone, and its storage
element stays null. A texture buffer's index is the same element of both texel-buffer arrays: the
uniform one where shaders read it, the storage one where they write it, the other null; its texture
elements stay null, as a texture's texel-buffer elements do. Every binding is partially bound,
updated after bind and updated while unused elements are pending, so an object's element is written
once, as it is made, with no lock, and never rewritten for layouts.

Set 2 is the second-plane array, on a device whose update-after-bind limits hold it beside set 1
(`DeviceProfile::second_planes`: 262,400 sampled images a stage and a set, with the per-stage
resources and the descriptors in all pools that go with them; the floor holds 196,608): binding 0,
65,536 sampled images whose element `i` is the second plane of texture `i` where Metal holds its
format in two planes, a null descriptor elsewhere, and 256 elements past them, one for the life of
each texture over a surface's two planes whose alpha a draw reads as its own attachment's through
the feedback loop (Known gaps of textures). The device makes its layout and no set of it.
The first texture with a second plane makes its pool and its one set, every element null, which
stay until the device drops (`Gauges::second_plane_sets`, 0 until then), so a device on which no
such texture lives holds no descriptor of it, and only a pipeline whose functions read a second
plane takes set 2 in its layout. Set 2's pool and set take, measured as their growth (the medians
of three makes, `VK_EXT_memory_budget` heap usage for the device and the process's resident bytes
for the host): on an RX 7900 XTX and a Radeon 780M (RADV, Mesa 26.2.6), 2,097,152 device bytes (32
a descriptor) and no host growth; on an RX 550 (RADV, Mesa 26.2.6), 4,194,304 device bytes (64 a
descriptor) and no host growth; on an RTX 3090 (NVIDIA 620.70.06), neither device bytes the budget
counts nor host growth; on an Iris Xe (RPL-P, ANV, Mesa 26.2.6), no device bytes and 8,323,072
host bytes; on llvmpipe (Mesa 26.2.6, LLVM 23.1.4), whose device memory is the host's and whose
budget's heap usage is the whole system's, 4,194,304 host bytes. A device
below those limits, or one that does not support set 2's layout, has no set 2 and makes no
texture of a format held in two planes. A pipeline that reads set 2 is made with the device's
second pipeline layout, sets 0, 1 and 2 under the one layout's push range, and a command buffer
binds set 2 once at each bind point, before its first draw or dispatch of such a pipeline. Such a
pipeline is a state's content lowered for the textures held in two planes it reaches
(`LoweringInputs::two_plane_slots` and `two_plane_handles`), made at the first draw or dispatch
that binds one at a slot its functions read, or, while one lives (`Gauges::two_plane_textures`),
that may reach one through a handle (`Metrics::two_plane_contents`,
`Metrics::two_plane_launches`); a function compiled outside the runtime that would read one is
`Gap::TwoPlaneUse` of `CompiledFunction`.

- Binding 0's elements 65,536 to 131,071 are second elements: element `i + 65,536` is texture
  `i`'s second element, which a draw pushes in place of
  the texture's own index while it reads an attachment of its pass through the texture. Through
  the attachment feedback loop it is the texture's view in the feedback layout, written with
  element `i` for a texture whose image a pass may move there (a colour render target not in place
  over a buffer); on a device without the loop it is the texture's view of its image's
  shadow (Render encoders), written at the first draw that reads through it where the texture
  still owns index `i`. It is a null descriptor otherwise, and no grant reaches it.
- Three elements hold no object and stay null, and no shader reads them: element 65,536 of binding
  0, element 131,071 of binding 1 (a texture takes at most 15 of its run's 16 level elements,
  below) and element 0 of set 2. A write that names a view in one of those arrays ends with a null
  at its array's (Known gaps of textures).
- Binding 1's elements 65,536 to 131,071 are level elements, in 4,096 runs of 16. A function that
  writes or reads a storage texture at a level other than the constant 0 (MSL
  `write(color, coord, lod)` or `read(coord, lod)` at a level it computes or reads) indexes a
  run: the first dispatch or draw that binds a texture of more than one level to such a slot
  gives the texture a run and writes the run's elements, each a single-level storage view of one
  of the texture's levels, in order from its first (a cube's level as the 2D array of its faces, a
  texture view's from its own first level). A texture written through its storage alias (Known
  gaps of textures) takes a run whatever its level count, at the first dispatch or draw that binds
  it to a slot a function writes or reads through `access::read_write`, each element a view of
  the alias, as its variant reaches such a slot through the run alone. The dispatch or draw pushes
  the texture's level count and the run's first element, and an access at level `l` reads or
  writes element `first + min(l, count - 1)` only where `l < count`: a write past the count is
  dropped and a read there answers zeros, and no level reaches another texture's elements. Any
  other texture of one level pushes its own index, and nil pushes count 0, so its writes are
  dropped. A later bind of the texture makes nothing: it takes the texture's lock and
  pushes the same two words. The run goes back once the texture is released and its work has
  retired: its views are destroyed and its elements are null again
  (`Gauges::level_elements`). A texture bound so when every run is held, or one of more than 15
  levels, past the 16,384 texels a side every device answers, is `Limit::LevelElements`, and the
  dispatch or draw does not run. No grant and no resource ID reaches the level elements.
  `Metrics::level_field_commands` counts the dispatches and draws that push a texture's level
  count, these and those of a function that asks `get_num_mip_levels` of a storage texture.
- A `get_num_mip_levels` of a `read_write` texture a function loads from an argument buffer is the
  level count of the sampled view the sampled array holds at the same element, a texture view's
  own over the view's levels. Every texture such a member may hold is made with `ShaderRead`
  usage, as Metal requires of `read_write` (Apple's `MTLTextureUsage.shaderWrite` documentation;
  an unknown usage is every usage), and every texture made with it has that view: one of a format
  the device does not sample is refused at its making (`Gap::TextureFormat` of
  `TextureFormatCause::FormatQuery`), as is a view of it. An element no texture owns, a null
  descriptor, answers 0. The same query of a `write` texture from an argument buffer is refused
  (`Unsupported{Lowering(Texture)}`): such a texture need not have a sampled view.
- A shader masks the index of a texture ID it reads from an argument buffer to its low 16 bits,
  so a bad ID there reads the element at `index & 0xFFFF`, never one outside the arrays. A slot's
  index is the runtime's own push, unmasked, and no argument buffer's ID reaches the feedback
  elements.
- Every element no object owns is defined. A texture or texel-buffer element is a null descriptor
  (`nullDescriptor`): it reads zeros, sizes 0 and drops writes, as Metal's nil texture does. A
  sampler element is its array's default sampler, nearest, clamped to the edge and reaching
  every level (`maxLod` `VK_LOD_CLAMP_NONE`); the comparison array's compares with `NEVER`, so a
  comparison through it answers 0, as Metal's default compare function does. Vulkan has no null
  sampler. Element 0, which no grant reaches, is where a sampled cube's read by face samples its
  cube view (docs/RESOURCE-ID.md). The device writes every element so
  at creation and holds two `VkSampler`s for the defaults (`Gauges::device_samplers`).
- `Device::grant_indices(class, first, count)` grants the consumer the range it names, so the IDs
  it chooses from it on the guest's side reproduce in replay. There are two classes
  (`IndexClass::range`): textures of every usage take 1 to 65,535, one index valid in both
  texture arrays, so a texture of any usage can be made at any index of a texture grant; samplers
  take 1 to 3,999. Index 0 is nil and never granted. A range that is empty or leaves its class's is
  `Limit::IndexRange`, and one holding an index granted already `Refusal::IndicesGranted`. A
  grant lasts as long as the device.
- An index has one owner: the object placed there last, in each class. Making an object at an
  index another object holds, a live one or one the program released that a command buffer not
  yet retired still holds, takes the index at once, as Metal's later texture at a resource ID
  takes the ID: the new object writes its elements (a texture with no storage view writes its
  storage element null where it took the index from another, so nothing stale answers there),
  and the earlier object's going, at its release or once its command buffers retire, touches
  neither the index nor its elements. Taking an index that a released object still holds for a
  command buffer not yet retired writes elements that work in flight may use, a write Vulkan does
  not define (an element of these bindings may change while a command buffer that uses the set is
  pending only where no shader invocation uses it). Not asking for one is the consumer's duty, not
  the program's: Metal hands a released ID out again at once (seen on a Radeon Pro 5300M), so a
  program can be given the ID of an object that work in flight still reads. A consumer keeps a
  released ID back from the program until every command buffer committed before the release has
  retired. The runtime does not check it, and does not refuse the placement: from that retirement
  until the vacate below, the index is still the released object's and a placement is defined;
  the displaced form is for that window. Work in flight may read a released object that still
  holds its index: a texture's index, elements, views and image, a texture view's views, and a
  sampler state's index and device samplers go once every command buffer committed before the
  release that may reach past what it keeps (through a resource ID or an address, Memory blocks
  and buffers) has retired, so that work reads them as they were. With no such work in flight an
  index is vacated at once. Views still follow their index if it is waiting or being vacated
  (`Gauges::releases_waiting` counts what waits). An image that an upload (its move home, a copy)
  or a command buffer still holds then goes once that holder retired too, counted as waiting until
  then, and waits for no command buffer committed after the release. Work committed after the
  release holds none of them: the harness's own row `releases_under_work` holds what waits, the live textures and the
  texture blocks' bytes flat from its 100th iteration to its 200th, each releasing 16 textures and
  views while three command buffers that write 1 GiB each keep the GPU running, read with that
  work in flight. Metal leaves that read undefined: a program that
  released textures a frame in flight still sampled finished every run with no command buffer
  error on two Macs, with the answer it gave with the textures held on a Radeon Pro 5300M, and one
  a few channel levels off it, differing from run to run, on an Apple M3 Max. The runtime gives
  the first answer. As with memory, a command buffer that may reach past what it keeps and waits
  at an event holds every such release after its commit until it retires. A
  sampler state or constexpr sampler whose device samplers equal the displaced one's is safe under
  work in flight: equal create infos share the device's `VkSampler`s, the arrays keep the samplers last written at each index, and
  an element that holds its sampler already is not written, so the placement changes no
  descriptor that pending work reads (`Metrics::sampler_element_writes` counts the elements
  written). A different sampler state stays the consumer's duty.
  Making one at an index not granted is `Refusal::IndicesNotGranted`. Where nothing took it, the
  index is free again once its owner's last handle is gone, and with it the last command buffer
  that used it: at once where nothing was in flight then, and otherwise once every command buffer
  committed before that has retired and the block-maker thread has vacated it, on its first pass
  after the completion thread's round that retired them, behind the frees ahead of it there
  (`Gauges::releases_waiting` reads 0 only after that). Its elements read their default again
  from then, and `Gauges::descriptor_slots` no longer counts it.

## Textures

- `Device::new_texture(descriptor, index)` is `newTextureWithDescriptor:` at `index`: an
  optimal-tiling image of the descriptor in device-local memory, which reads zero until written
  (Memory blocks and buffers, above). The image is placed in a texture block: a Private block the
  device takes from its pool. An image of 16 MiB or less goes at the first place with room at its
  alignment in the 16 MiB texture blocks, in the order they were taken; a longer one in a texture
  block of its own length, which holds no other image, so its memory goes back to the pool with
  it. A place's length is the image's size rounded up to a multiple of 256 bytes, on every device,
  so no image starts in the 256 bytes another ends in: Mesa's ANV (26.2.6, on an Iris Xe) keeps a
  compressed image's compression data right after its texels, answers a size that ends with it, and
  the GPU writes that data by the whole 64-byte line, over what a neighbour wrote to the rest of the
  line. A texture block holds images alone, and a heap's answers round the same way (below). So a
  texture makes no allocation of its own. It has one only where the device requires one
  for it (`requiresDedicatedAllocation`; preferring one is no reason), where the blocks' memory
  type does not serve it, or where device-local memory has no texture block left. A place is free
  again once the image is freed, and a texture block that empties goes back to the pool, whose
  idle rule keeps its allocation for the next take while the device is in use; a block taken while
  a place came free in another goes back at once, with no image. Nothing moves a live image, so a 16 MiB texture block goes back only once
  its last image is freed (`Gauges::texture_block_sparse_bytes` counts the blocks holding less
  than a sixteenth of their length). `index` is given exactly where shaders reach the texture (`Refusal::TextureIndex`
  otherwise): shader-read or shader-write usage, or render-target usage of a colour pixel format
  (one with no depth or stencil), which a fragment function reads through its attachment, as
  Metal gives every texture a `gpuResourceID`; from a live `IndexClass::Texture` grant, whatever
  the usage. `TextureUsage` with no bits is Metal's unknown usage: shader read and write, render
  target and pixel-format view.
- The image's usage is the descriptor's plus transfer source and destination, and, for a colour
  render target, sampled, with the feedback usage where it has
  the attachment feedback loop (Render encoders). Its home layout is general where it has a storage
  element, shader-read-only where shaders only read it (depth and stencil read-only for a depth or
  stencil render target, a layout a pass attaches it in while its draws read it), and the attachment
  layout where only render passes use it; on a device with unified image layouts (Floor: Image layouts) it is general
  whatever its usage, except an alpha plane that is at home in the feedback layout on a device
  with the attachment feedback loop (Render encoders).
  Its elements of set 1 are written before the call returns, with that layout, and
  never rewritten; a colour render target shaders neither read nor write leaves both null, so a
  slot that binds it reads Metal's nil texture, and writes only its second element (Set 1). The
  image moves from undefined to home in the upload of the next commit, ahead of every command
  buffer committed after the call, or ahead of its first copy; until then nothing holds it, so a
  texture released first is freed at once, with nothing submitted. A heap texture placed over
  another resource's bytes is the exception (below): its first use moves it.
- A texture's image lists the formats Metal views the texture as that the device holds in a
  viewed form of the image format's compatibility class, and is then mutable
  (`VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` with a `VkImageFormatListCreateInfo`, its own format
  first): its sRGB sibling whatever its usage, as Metal views a texture as its sibling without
  `PixelFormatView` usage, and with that usage every uncompressed colour format of the same bytes
  a texel. A texture of no such format is not mutable. A view of another format takes the image's
  usage that its format's features hold (`VkImageViewUsageCreateInfo`), and a pass's attachment
  view of it the attachment usages of those, with, where the image has the feedback usage, the
  feedback and sampled usages, which Vulkan asks of an attachment in the feedback layout
  (`VUID-VkRenderingAttachmentInfo-imageView-10780`). On a device with the attachment feedback
  loop no pass's attachment view takes the input attachment usage, whatever its image's (a
  drawable's image takes the usage its swapchain gives it): no read goes through an input
  attachment there, and under `dynamicRenderingLocalRead` a rendering takes an attachment whose
  layout and view usage hold input attachment reads as one a read and a write of the rendering
  share (Vulkan's `VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR`, implied where the
  rendering does not state it), which a driver may prepare as each rendering begins: RADV
  (Mesa 26.2.6) decompresses such an image. A texture made for shader
  writes whose own format the device does not store, where a format it lists does (an 8-bit sRGB
  texture and its unorm sibling), takes the storage usage for those views
  (`VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`), where the device's image format query makes that image
  with every usage, flag and sample count it makes the plain one with; in place over a buffer, its
  linear image too where the linear query makes it and the format's linear tiling holds the
  storage, else, where the plain linear image would hold, the texture is the counted copy
  (`OverCause::ViewStorage`, Known gaps of textures), whose optimal image is extended. Its home is
  then the general layout, and its own format's views take the usage that format holds. So its
  view of the stored format has a storage element, and `Metrics::extended_view_dispatches` counts
  the dispatches that write such a view at a slot; where the optimal query makes no such image it
  has none (`StorageElementCase::Unextended`), the one query that leaves a view so. A texture
  written through its storage alias (Known gaps of textures) is extended for the alias in the same
  way, and its own resource ID's storage element stays null.
- The sampled element's view is the format's, through its component mapping with the
  descriptor's swizzle composed over it; a depth or stencil format's view takes its depth, else
  its stencil. The storage element is written where the usage has shader write and the device
  stores the format through a storage image declared without a format, which no sRGB format is
  on any device; its view maps each channel to itself. A cube's or a cube array's storage view is the 2D array of its faces,
  layer `6 · cube + face`, which a kernel's storage cube writes and reads by face. A multisampled
  texture has no storage element on any device, as Metal's shaders only read one (the Metal
  Shading Language: "Multisampled textures only support the read attribute"). Its image takes no
  storage usage, so its sample counts are the device's for its other usages, whether or not the
  device has `shaderStorageImageMultisample`.
- A format is made where the translator's format table maps it for the usage on the device
  (`vk_format`) to the format itself or to one whose view gives Metal's values (a swizzled or
  rotated view, alpha held in red, an RGBX format, a depth or stencil aspect of a combined
  format), and the device's image format query takes the image. Both `BGR10_XR` formats and
  `BGRA10_XR` use the UNORM format of their bits (`A2B10G10R10_UNORM_PACK32` and
  `R16G16B16A16_UNORM`). Their views exchange red and blue, keeping blue in the low field
  for raw storage accesses. An identity function maps the codes of a `float` sample, gather
  or read to Metal's values where the texture's word names them, in a content that holds the map
  (`LoweringInputs::no_extended_slots` and `no_extended_handles` off). A state's own content holds
  it where a texture that needs it lives as the state is made: one of `BGR10_XR` or `BGRA10_XR`, or
  a view of `RGB10A8_2P_XR10` without its second plane, that shaders may read through its index. A
  draw or dispatch that binds such a texture at a slot its functions read as `float`, or, while one
  lives on the device, that runs a function that may reach a `float` colour texture through a
  handle, runs a content that holds the map whatever the state's own holds (Known gaps of textures,
  below). A mesh
  state, a state for indirect command buffers and a function compiled outside the runtime hold it
  from the start. A fragment function writes the codes and a pass clears to them. For linear XR a
  pass can resolve the codes, and a blend whose source the function can correct is Vulkan's blend of
  the codes (docs/API.md). `BGR10_XR_sRGB` shares `BGR10_XR`'s UNORM image. A draw or dispatch that
  binds a texture or view of it that shaders may read at a slot its functions read, or, while one
  lives on the device, that runs a function that may reach a `float` colour texture through a
  handle, runs the state's content lowered for it (`LoweringInputs::xr_srgb_slots`,
  `xr_srgb_handles`), which takes the signed sRGB transfer after the device's sample, gather or
  read, or filters the decoded texels itself (Known gaps of textures says at which samples). What is
  bound at that draw or dispatch picks the filter its content holds
  (`LoweringInputs::xr_srgb_state`, `XrSrgbState::of`), for a vertex, a fragment and a kernel
  function alike:
  - no sampler at a sampler slot the function uses filters (each is nearest or anisotropic): none,
    the device's sample decoded;
  - each that filters is isotropic, linear for `minFilter` and `magFilter`, addresses `s` and `t` by
    neither `ClampToZero` nor `ClampToBorderColor`, and has no `mipFilter` or every texture of the
    format bound has one level; and each such texture reads a
    channel in each colour lane and 1 in alpha, as one of no swizzle does: a gather a channel;
  - anything else: a loop of a fetch a texel, which holds for every state.
  So a state drawn through samplers of more than one of these makes a content for each, once a
  device, at the first draw that needs it; and a constexpr sampler's filter is picked when the
  content is made, from the function. The state's own content, which every other
  draw and dispatch runs, holds no transfer. Clears, stores and blends of its attachments encode by
  the same transfer (docs/API.md), and a pass that resolves one is refused
  (`RenderPassKind::Resolve`), as averaging the codes would mix nonlinear values.
  `RGB10A8_2P_XR10` uses `A2R10G10B10_UNORM_PACK32` with the two top bits zero, beside an
  `R8_UNORM` alpha plane of its own, made for a 2D texture that shaders read or a pass renders, in
  memory of the runtime's own (over a surface's two planes, a texture of its own, below) or, in a
  heap, past the texture's image in the range the size and alignment
  answer holds (`Device::heap_texture_size_and_align`), zeroed where the texture's image is. A pass
  renders the plane as a colour attachment of its own past its last
  (`metal::format::second_plane_attachments`, as the pipeline places it), loaded, stored and
  cleared as its attachment is, the clear the alpha's byte, and a blend's alpha equation blends
  there natively; a pass without such an attachment has none. Shaders read the plane through set
  2 (below): a function the runtime lowers for the texture (`LoweringInputs::two_plane_slots`,
  `two_plane_handles`) reads, samples and fetches its alpha from the plane, with the site's own
  coordinate and operands, its byte over 255, and its red, green and blue as `BGR10_XR`'s; a
  texture of the format is 2D, else `Gap::TextureFormat`, and one that shaders read is
  unswizzled, else `Gap::TwoPlaneUse` of `TwoPlaneGap::Swizzle`. On a device whose format query
  lacks that format for the usage the texture is `Gap::TextureFormat`, and one made for shader
  writes has no storage element (below).
- A linear `R10Unorm_X6` or `RG10Unorm_X12` plane must be an unswizzled 2D texture with one
  level. The runtime holds the bytes in `R16_UINT` or `R16G16_UINT`. At direct texture slots,
  functions the runtime lowers decode the high ten bits per channel before filtering. Storage
  writes and attachment clears leave the low six bits zero. A runtime sampler reads level zero
  for every mip filter, through the minification or the magnification filter Metal takes there.
  Reads and filtered samples use device arithmetic
  (`DevicePackConversion` and `BicubicFilterArithmetic`, docs/API.md), without anisotropy; the
  texture states the filter's as its static note (`Texture::precision_note`).
  Functions of every stage also read, sample, gather and write these planes through argument
  buffers. Write each plane's full [resource ID](../../docs/RESOURCE-ID.md#the-texture-word): the
  function finds the format in its word, and an ID that holds the index alone is read as a `float`
  image, undefined and not reported. While a plane that shaders may reach through an index lives
  on the device, every draw and dispatch whose functions may read or write a plain 2D `float`
  texture through a handle runs its content lowered for the planes
  (`LoweringInputs::padded_handles`), whatever the encoder declares; with none alive none does. A
  write through a handle needs storage writes without a format for the unsigned view. A function
  the runtime did not lower has no such content: while a plane lives, a draw or dispatch of one
  that may reach a `float` texture through a handle, or that binds a plane at its slot, is
  `Gap::TextureFormat` of the plane's format, cause `Conversion`.
- Other formats requiring conversion (`BGRA10_XR_sRGB`, `RGB10A8_2P_XR10_sRGB`, bfloat, YCbCr,
  decoded, copies-only, 24-bit depth held as 32-bit float) are
  `Gap::TextureFormat`. Past the query's extent, layers or sample counts it is
  `Limit::TextureSize` or `Limit::TextureSamples`.
- Refused as Metal refuses each descriptor (`Refusal::TextureZeroExtent`,
  `TextureExtentForType`, `TextureCubeNotSquare`, `TextureArrayLength`, `TextureLevelCount`,
  `TextureSampleCount`, `TextureSwizzleWithWrites`, and `DepthStencilTextureType` for a depth or
  stencil format of a 1D, 1D array or 3D type). A standalone texture of `Memoryless` storage
  (`Device::new_texture`, `Device::new_texture_for_views`) whose usage is `RenderTarget` alone,
  with the default swizzle and a single-plane format held without views of another format or a
  storage alias, is backed as a transient attachment (`VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT`)
  in dedicated lazily allocated memory (`VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT`, without
  `HOST_VISIBLE` or `PROTECTED`) where the device offers such a memory type and its image format
  query takes the usage: depth and stencil targets on every such device, and colour targets whose
  format is read in place (`BGR10_XR`, `BGR10_XR_sRGB` and `BGRA10_XR` among them) where the device reads colours in place (through input attachments
  without the feedback loop, or through coherent tile-image colour reads for single-sample 2D
  targets), with no `TRANSFER_DST` home clear. Where a pass attaches a transient colour target at
  colour 4 or past, or in a pass without the own inputs form, the texture lazily creates a
  non-transient Private fallback image that borrows its index's second element for attachment
  reads. Otherwise, or where the transient creation fails for want of memory or unfit memory
  types, a texture of `Memoryless` storage is made as a Private one is, an image in device memory
  of its own (Known gaps of textures), and in a heap of either class it is such an image too, at
  any offset, past the heap's end included, in the heap's use and aliasing nothing there, as plain
  Metal makes one taking none of its heap (`MTLHeap.h` lets a heap of any mode make one; probe
  `memoryless_load_heap.m` in the conformance crate). Metal fails a command buffer that blits it (a copy into or out of it, of any
  size, and mipmaps of more than one level), that draws or dispatches a function using a texture
  slot it is bound at, or whose encoder uses it as a resource: the call answers `Ok` and records
  nothing, and the command buffer ends in `CommandBufferError::InvalidResource` (probes
  `memoryless_uses.m`, `memoryless_more.m` and `memoryless_bind.m` in the conformance crate, an
  Apple M3 Max, macOS 27.0.1). A render pass that resolves into it runs, resolving into its
  image, and fails its command buffer the same way, as Metal's (the header of probe
  `memoryless_late_store_action.m`). Metal makes no view of it (`Refusal::MemorylessView`). A texture buffer's descriptor is
  `Refusal::TextureBufferNotOverBuffer` at every make but `Buffer::new_texture` and the heap's
  (`Device::new_heap_texture`, `Device::new_heap_texture_for_views`), which make texture buffers
  (below). A cube array texture's image
  is cube-compatible with six layers a cube, and its view is a cube array view (`imageCubeArray`,
  in the floor). A 3D texture of `RenderTarget` usage and a colour format is made
  2D-array-compatible (`VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT`, in its image format query too),
  so that a pass renders into one depth plane of a level through a 2D view of it (Render
  encoders).
- `Texture::gpu_resource_id` is its index (0 without one) and the translator's `TextureWord` of
  its format and swizzle (`docs/RESOURCE-ID.md`), so the guest computes the ID itself. An ID of
  index 0 that a shader reads from bytes (an argument buffer's texture) reads the null descriptor,
  as Metal's nil texture; nothing refuses it there.
- `Texture::replace_region` and `Texture::get_bytes` take a Shared or Managed texture
  (`Refusal::TextureBytesPrivate` otherwise), a region inside a level and slice on the format's
  block grid (`Refusal::TextureRegion`), whole blocks ending inside the level's last block past
  its edge too (the one 4 x 4 block of a level of 4 x 2 texels, which Metal copies whole, where
  Apple's pages ask for a size clamped to the edge), and rows and images apart as Metal's calls
  take them, a compressed format's rows being rows of blocks (`Refusal::TextureBytesLayout` where they
  overlap or the bytes are too few). `replace_region` copies the bytes into the staging regions
  before it returns, and the upload copies them into the image, leaving home for the transfer
  layout and coming back, ahead of every command buffer committed after the call. It takes the
  bytes as `HostBytes`: from a slice, or from a pointer and a length (`HostBytes::from_raw`, for
  memory another party may write meanwhile, such as a guest's RAM), and reads them in place, each
  byte of the region once, by raw copies, deciding nothing from their values and keeping no
  pointer past the call: the CPU copies the region's bytes once, at the call, as Metal's does.
  `get_bytes` records the copy out into the upload, submits it at once, waits for it and copies
  the bytes out, a read past 4 MiB band by band (the staging regions, below); as in Metal, the
  program has waited for the work that writes the texture.
- A heap is a range of a Private or Shared block the consumer took at the heap's creation
  (`HeapRange`: block, offset, length), of the heap's storage mode. An exported block holds no
  heap texture's image (`Gap::HeapTexture`, Exported blocks).
  `Device::heap_texture_size_and_align(descriptor)` answers Metal's
  `heapTextureSizeAndAlignWithDescriptor:` with the device's own image requirements, not Metal's:
  the size rounded up to, and the alignment raised to, the device's `bufferImageGranularity`, so
  a buffer placed by the same answers never shares a granularity page with the texture, the size
  rounded up to a multiple of 256 bytes too, as a texture's place in a texture block is, and the
  alignment raised to its `nonCoherentAtomSize` too, so no two resources placed by the answers
  share a line of memory the CPU and the GPU may write at once (Known gaps of memory blocks). The
  answers differ by device, so the consumer places by this device's, and are the same for every
  storage mode. An image the device requires an allocation of its own for, or whose memory types
  leave out the heap's (`VkMemoryRequirements::memoryTypeBits`), is `Gap::HeapTexture`: at the
  size query, the Private type; at the placement, the block's class's type (a Shared heap's on a
  device without unified memory, below: the size query's answer).
  `Device::new_heap_texture(descriptor, index, heap, offset)` binds the texture's image at that
  offset in the heap, where the consumer's own placement put it: no allocation and no texture
  block, the bytes those the memory holds, as Metal does not zero heap textures. In a Shared
  block on a device with unified memory (`Device::has_unified_memory`, Vulkan's device type
  integrated or CPU) the image is the device's optimal image, bound in the Shared type's memory
  as one in a Private block is in the Private type's. On a device without it, whose Shared memory
  is system memory it reaches across its link, a Shared heap's texture is an optimal image of
  its own in device memory, made as `Device::new_texture` makes one but not zeroed, and its range
  in the heap is left unused: it takes a place in a texture block or an allocation of its own,
  which spills as a texture's does, it aliases no other resource of the heap, and no write of
  another moves it from undefined. Its placement is checked against
  `heap_texture_size_and_align`'s answers as one in the heap is, its uses take the heap's id in
  the hazard sets, a `use_heap` of its heap covers it, and it holds the block, as one in the heap
  does (the known gaps of textures). The host reaches its texels as any texture's, through
  `Texture::replace_region` and `Texture::get_bytes`, whose copies go through the GPU and flush or
  invalidate only their own staging bytes. The block's mapping over the image holds the device's
  own layout, which Metal's texture states nothing of, so the image's range needs no flush or
  invalidate of its own (Shared memory's coherence). Textures may alias one another and the
  heap's buffers. A heap texture whose bytes another resource of its
  heap wrote since its last write moves from undefined before its next write, a GPU command's or
  `Texture::replace_region`'s copy (`Metrics::heap_moves`), as Vulkan's memory aliasing asks. A
  heap texture placed over another resource's bytes moves from undefined at its first use, and no
  upload moves it, as the move may write its memory, which the other's earlier reads still need:
  a GPU command that reads or writes it, after every earlier command of its command buffer that
  read those bytes; a `use_heap` of its heap, where that use is; or a `replace_region` or
  `get_bytes` copy (`Metrics::heap_moves`). A
  placement past the heap's end, an offset in the block off the image's alignment, or a heap
  range past its block is refused
  (`Refusal::HeapTexturePlace`); the image is never bound outside its heap. The texture holds
  the block, so a released block goes back to the pool only once its textures' images are gone.
- A heap makes a texture buffer (`MTLTextureTypeTextureBuffer`) in place in its bytes, as Metal's
  heap does, in either class and in an exported block too. `heap_texture_size_and_align` answers
  its texels' bytes, the width times a texel's, unrounded, at the largest of Metal's alignment of
  16, `Device::minimum_texture_buffer_alignment(pixel_format)` and the device's
  `nonCoherentAtomSize`.
  `new_heap_texture` places a buffer of those bytes at `offset` as `Device::new_heap_buffer` places
  one, and makes the texture buffer over it from its first byte as `Buffer::new_texture` makes one
  (below): its texels lie one after another from `offset`, the bytes the heap's buffers placed over
  them read and write, nothing is zeroed, and its uses take the heap's id in the hazard sets. A
  placement past the heap's end or off that alignment is `Refusal::HeapTexturePlace`. Where Metal
  answers its `buffer` with nil, it is no buffer of the consumer's (`TextureBacking::Texture`); the
  buffer it is over counts in `Gauges::buffers` while it lives.
  `Device::new_heap_buffer(heap, offset, length)` is `newBufferWithLength:options:offset:` of a
  heap: `Device::new_buffer` at the heap's offset plus `offset` in its block, none of its bytes
  zeroed, and a range past the heap's end refused (`Refusal::HeapBufferPlace`). The heap is the
  one at its offset in its block, and every buffer and texture placed in it takes its id in the
  compute encoders' hazard sets (below). A buffer the consumer places with `Device::new_buffer`
  is no heap's, and keeps its own. Placing costs the runtime a look at what already lives in the
  heap: a new heap buffer looks at the heap's live textures, a new heap texture at all its live
  placements, and a release takes out only its own entry.
- `Buffer::new_texture(descriptor, index, offset, bytes_per_row)` is
  `newTextureWithDescriptor:offset:bytesPerRow:`: a texture whose texels are the buffer's bytes
  from `offset`, rows `bytes_per_row` apart, of the buffer's storage mode. Any pitch of whole texels at least a row long is taken; rows closer than a row or not a
  whole number of texels apart, an offset that is not a whole number of texels, or texels past
  the buffer are refused (`Refusal::BufferTextureLayout`). A compressed, depth or stencil format,
  a texture buffer's too, is refused ahead of every other check, its class named
  (`Refusal::BufferTextureFormat`), as Apple's page for the call takes a colour format alone.
  Its image is the device's own linear
  image, bound at the texture's place in the bytes shaders reach (a Managed buffer's device copy,
  where it has one), made preinitialized so its move home keeps the bytes (in a dma-buf's import,
  made undefined for the dma-buf and acquired from the general layout by its move home: Imported
  blocks), and kept in the general
  layout through every use, copies included, so that it and the buffer stay host-accessible
  aliases, which Vulkan's memory aliasing says interpret their bytes alike: a write through the
  image touches only its texels' bytes, and nothing is copied that the buffer does not copy. The
  one exception is a pass that reads its render target through a texture or a fetch (Render
  encoders): it moves the image out of the general layout for those reads, to the feedback layout
  or, for a copy into its shadow, to the transfer source layout, and back before any later
  command. A colour render target's linear image takes the sampled and feedback usages for
  those reads where the device has the attachment feedback loop, the linear tiling's features
  sample the format and the device's linear image query makes the image with them. Where the
  image made with them does not meet the conditions below for lying in place (its rows at
  `bytes_per_row`, its attachment backing within the texture's rows and the buffer, its memory
  alignment, its memory type), it is made again without them; where that image meets them, the
  texture is in place and a draw reads it through its shadow, and where it does not, the texture
  is copied.
  The bytes of a render-target texture's rows that are not texels may be rewritten with their
  earlier values while a pass renders it: an attachment's store, clear or resolve may read and
  write back any byte of the subresource bound for it. It is made so where the device's linear image of the texture's extent,
  format and usage lays its rows at `bytes_per_row` from the image's start
  (`vkGetImageSubresourceLayout`), the place meets the image's memory alignment and memory type,
  the format's linear tiling has every feature of its optimal tiling that the usage uses
  (copies, which a blit encoder's copies and fills are, sampling and linear filtering, a
  shader's reads and writes without a format, its atomics in an `R32Uint` or `R32Sint` format
  alone, as Metal's texture atomics need one of those, rendering and blending), and so does the
  linear tiling of each format the image lists for its views of another format
  (`PixelFormatView`, an 8-bit sRGB texture's sibling), as a view of a linear image has its own
  format's linear tiling's features (a texture atomic through an `R32Uint` view of an
  `RGBA8Unorm` texture takes `R32_UINT`'s; no other listed format is held to the atomic), and, for a
  texture with render-target usage, both the advertised subresource and its required memory
  end at or before the texture's own rows' end (`offset` plus `height` rows of
  `bytes_per_row`) and the buffer's end. For an explicit dma-buf plane the memory requirement
  includes its offset from the start of the import. Other usages write only texels,
  so the image may end past them inside the buffer's block. `replace_region` writes the buffer's bytes, and copies the
  rows' span into a Managed buffer's device copy as `did_modify_range_only` does; `get_bytes` reads
  the buffer's bytes, with no submission; a dispatch's use of the texture is a use of the buffer in the
  hazard sets, and a write to it reaches the host as a write to a Shared buffer does. The texture
  holds the buffer.
- A texture buffer (`MTLTextureTypeTextureBuffer`) is made over a buffer or in a heap:
  `Buffer::new_texture` of its descriptor is one `VkBufferView` of the bytes shaders reach from
  `offset`, its width's texels long, with no image and no copy. Metal's device's
  `newTextureWithDescriptor:` of a texture buffer's descriptor allocates the bytes itself; here it
  is `Refusal::TextureBufferNotOverBuffer`, and the consumer places a buffer of the texels' bytes,
  as it places every buffer, and makes the texture buffer over it. A heap makes one in place in
  its bytes, as Metal's heap does (the heap paragraph above). `offset` is a multiple of
  `Device::minimum_texture_buffer_alignment(pixel_format)`, `minimumTextureBufferAlignmentForPixelFormat:`
  (`Refusal::TextureBufferAlignment` otherwise): the device's texel-buffer offset alignment for
  the element of the format's view, the larger of the uniform and the storage texel buffer's
  (Vulkan 1.3's `…TexelBufferOffsetAlignmentBytes`, or the element's bytes where the device's
  `…TexelBufferOffsetSingleTexelAlignment` says one element suffices), at most 256, so it divides
  the multiple of 256 every buffer starts at. Metal's query names no usage: where a texture
  buffer of the format made both to be read and to be written is held as words and one made
  otherwise is its own view (below), it answers the larger of the two views' alignments. Metal documents the alignment for the row's bytes
  too; a texture buffer's one row reads no other, so any `bytes_per_row` that covers the row is
  taken (`Refusal::BufferTextureLayout` below it, or for texels past the buffer). The view is of a
  buffer of both usages, so its format takes both. One answer per format and usage per device
  decides its form (`metal::format::texel_buffer_form`): where the device holds the format
  directly, of one colour texel an element, as a uniform texel buffer, a storage texel buffer and
  a storage texel buffer written without a format, and, for a texture buffer made both to be read
  and to be written (`MTLTextureUsageShaderRead` with `MTLTextureUsageShaderWrite`, or
  `MTLTextureUsageUnknown`), as a storage texel buffer read without a format, the view is of the
  format's own Vulkan format. Where it lacks any of those and the format has a word layout, 39 formats (docs/RESOURCE-ID.md, the texture
  buffer word), the texture buffer is held as words: the view is of `R32_UINT` over the same
  bytes, its last word ending inside the buffer's block past the last texel, and shaders convert
  each texel themselves; a texel of one or two bytes shares its word with its neighbours, and a
  write of it is an atomic AND that clears its bits and an atomic OR that sets them, which keep
  the neighbours' bits. On a device that holds any format so, a function that reaches a texture
  buffer declares the stage constant `SpecKey::TexelBufferWords`, false by default, under which
  each access is the texture's own view's and the word arms are dead code at pipeline creation;
  each `VkPipeline` of its state has a words twin, specialized with it true, made in the same make
  (`Metrics::word_contents` counts such contents, `Gauges::word_pipelines` the live twins and
  `Metrics::word_pipelines_created` their makes). A draw or dispatch runs the twin
  where a texture buffer held as words is bound at a texture buffer slot a function declares, or,
  for a function that reaches a texture buffer through an argument buffer, while any texture
  buffer held as words lives on the device (`Gauges::word_texture_buffers`). Where none does and
  its encoder declared a heap with `use_heap`, in which one may be made before the draw or dispatch
  runs, it is recorded with both pipelines, two indirect commands of which its submission leaves
  one its counts: the twin's where a texture buffer held as words lives by then, else the plain
  pipeline's (`Metrics::heap_word_runs` counts such draws and dispatches, and
  `Metrics::tested_word_runs` those of them that ran the twin). Every other draw or dispatch runs
  the plain pipeline. A format without a word layout (those Vulkan requires as a storage texel
  buffer) is its own view where the device holds it for the first two, and `Gap::TextureFormat`
  otherwise. The resource ID's word is the same on every device either way: it carries the
  format's code wherever the format has a word layout, and whether the texture buffer was made
  both to be read and to be written (bit 11), and the shader holds the device's answers, testing
  that bit only where they differ for some format.
  A width whose view's elements pass `maxTexelBufferElements` is `Limit::TextureSize`. Its view is
  the element of the uniform texel-buffer array at its index
  where shaders read it, and of the storage one where they write it (the known gaps say where a
  write or a read through it without a format is refused). Its texels are the
  buffer's bytes: the host, a blit or a shader writing the buffer writes them, `replace_region`
  and `get_bytes` write and read them there, a blit's copy between it and a buffer
  (`copy_from_buffer`, `copy_from_texture_to_buffer`), checked as any texture's, is the region's
  bytes copied between the two buffers as `copy_from_buffer_to_buffer` copies them, a blit's copy
  between it and another texture (`copy_from_texture`) is that copy between two texture buffers'
  buffers and, with any other texture, one between its buffer and that texture, and its uses
  are uses of the buffer in the hazard sets. Its storage mode is the buffer's. The view goes once
  the texture buffer is gone and its elements are null.
- Where the device's linear image does not take the texture (another pitch, an offset off the
  image's alignment, a format or usage the linear tiling lacks, a spilled block), the texture is
  an optimal image of its own, and the device copies the bytes shaders reach into it and back,
  one `vkCmdCopyBufferToImage` or `vkCmdCopyImageToBuffer` region a texture, the buffer's rows
  `bytes_per_row` apart, with no CPU copy. Each copy counts in `Metrics::over_copies` and its
  bytes in `Metrics::over_copy_bytes` and `Metrics::bytes_copied`; one over a buffer in an
  imported block counts in `Metrics::over_copies_imported` and `Metrics::over_copy_bytes_imported`
  too, and its bytes count in `Metrics::over_copy_bytes_private` or
  `Metrics::over_copy_bytes_shared` by the memory class the buffer's bytes are in (neither over a
  Managed buffer's device copy). Each copy also counts, with its bytes, under the cause the
  texture's making found (`Metrics::over_by_cause`, an `OverCopies` a cause, which
  `Metrics::over(cause)` reads and `OverCause::name` names in a report), the first that
  holds: the buffer's memory (`HostMemory`, `DmaBuf`, `DmaBufs`, `Dedicated`
  for an exported block's), a spilled block
  (`Spilled`), no linear image of the format, usage and size (`Linear`), a format feature the
  linear tiling lacks (`LinearFeatures`), a linear image made plain alone where the texture's
  image is extended for its views' storage (`ViewStorage`), then the linear image as made: its
  row pitch or
  start (`Pitch`), a render target's reach (`RenderReach`), the place off its memory
  alignment (`Alignment`) and its other memory requirements (`ImageMemory`), and of an explicit
  `DRM_FORMAT_MOD_LINEAR` image over a dma-buf (Imported blocks) the plane that ends past the
  dma-buf, that its driver refuses, that its driver lays elsewhere or that a driver-bug row says
  its driver misreads (`PlaneLayout`, the four together; each kind's cause
  names its `PlaneLayoutCause`) and its own import
  past half the device's
  allocation count, past that count, or with no fd to spare (`Allocations`). A texture in place
  over host memory's import counts its one restore pair under `HostMemoryRestore` (Imported
  blocks). `Counters::over_copy_kinds(from)` names each kind of copied texture
  once, at its first copy (an `OverCopyKind`: its `OverCause`, pixel format, width, height, usage
  and `bytes_per_row`, the pitch it was made at), the first 256 kinds in that order; once it holds 256, a copy of a kind not among them
  counts in `Metrics::over_copies_unkept_kind`, and in its cause's `OverCopies::unkept`. When is decided by the buffer's
  storage:
  - Over a Shared buffer (or a Managed one without a device copy), once a submission: the upload
    that leads it copies the bytes into every such texture a segment of it uses before any command
    of the segment wrote the buffer, between one pair of barriers. Inside a segment a command that
    uses the texture after a command wrote the buffer copies them in again first; a segment that
    leans on the leading copy for a buffer an earlier segment of the held group wrote leads a new
    group. A render pass whose load action writes the texture whole (`Clear` or `DontCare` over
    its one level and slice), or a blit that does, from another texture or a buffer, takes neither
    copy in, the write overwriting what either would bring, and the leading copy is not made for a
    later segment of the submission either, as it would go ahead of that write. A blit within one
    texture takes them, and so does one into a texture over two planes, whose second plane it
    leaves as it is.
    A command that wrote the texture leaves it to go back to the buffer before the next
    command of the segment that reaches the buffer, and at the segment's end, whose end barrier
    then reaches the host. A draw that reads through an address outside its slots and declared
    resources may reach any buffer, so it takes back every such texture, but for the attachments
    of its own pass: Metal orders its read after what earlier draws rendered only by a memory
    barrier, so it takes those back only after one. Metal reads Shared memory when the command
    buffer executes; every member of a group was committed before the group was submitted and none
    has been seen complete, so a CPU write between two members' commits races an uncompleted command
    buffer, and Metal does not define which bytes it sees; the bytes at the group's execution are
    one of the allowed outcomes.
    A guest that waits for a completion before writing has, by that fact, a command buffer not in
    a held group. A Managed buffer without a device copy is copied in as often, though Metal's
    contract asks the program to name each host write (`didModifyRange:`): a Mac with one copy of
    the buffer shows a write no range names at the next use (an M3 Max does,
    `crates/metal2vulkan-conformance/probes/managed_texture_stale_write.m`), so a program written
    there may leave one unnamed and look right, and copying at named ranges alone would show it old
    texels.
  - Over a buffer whose bytes no host write reaches, in a Private block the consumer took
    (`Device::take_block`) or in an exported block (`Device::new_exported_block`), the Shared rules
    inside a segment, and the leading copy only once after each event that changes the bytes: the
    texture's making, a zero fill of its range (`Device::zero_block_range`, or `Device::new_buffer`'s
    zeroing of a buffer there), for an exported block the mark of the other API's writes
    (`Block::external_writes_done`, which `Surface::external_writes_done` makes in the copy form;
    the acquire and release each submission part makes change no byte), each ahead of every
    command buffer committed after it, and a submitted command's write of the texture's bytes or
    another texture's copy back over them. A write through an address outside the command's
    bound slots and declared resources changes the bytes of every such texture over a Private
    block the consumer took, whose `BlockInfo` states its address from the take, and of every such
    texture over an exported block whose address a public call handed out before that
    submission: `Buffer::gpu_address` of a buffer whose bytes shaders reach in the block, and a
    texture buffer's storage element at an index over the block's bytes; an exported block's own
    `BlockInfo` states no address. An exported surface's block in the copy form is the surface's
    own, and no call hands its address out; the planes' resource IDs reach their own images. Each
    such exported block counts once in
    `Metrics::exported_blocks_addressed`. A command recorded while no texture over a buffer in an
    image of its own lived is untracked, and changes every such texture's bytes. The upload that
    leads the next submission that uses the texture makes the copy; a submission that only reads
    the texture copies nothing. A submission whose only write of the bytes is the texture's own copy
    back settles what an event ahead of it owed: a pass that clears the texture whole leans on no
    copy in, and its image then holds what the bytes do. No host write reaches either block: the
    runtime maps no Private allocation and hands out no handle of its memory (`BlockInfo::contents`,
    `AllocationInfo::contents` and `Buffer::contents` are `None` there), and the other API's writes
    are the consumer's to announce by the acquire. Once a heap texture's image
    (`Device::new_heap_texture`) or a Managed buffer's device copy is placed in a Private block the
    consumer took, the textures over its buffers take the Shared rule above for the block's life,
    each submission that uses one copying it in: those write the block's bytes unseen by the
    events, which track a write by the bytes of the buffer it names (a heap texture's texels lie as
    the device lays them, and a write of a Managed buffer names the block of its own bytes). An
    exported block takes neither (`Gap::HeapTexture`, `Refusal::ManagedCopyExported`).
  - Over a Managed buffer's device copy, only at Metal's own Managed events, each texture, and each
    plane of a texture over a surface's two, keeping one flag of each kind, a resource declared
    with `use_resource` counting as a binding of each kernel or draw whose functions may reach it
    past their slots as it is declared (both the buffer and the texture declared written, and
    functions that may write both past their slots: the texture's bytes go over the buffer's in its
    range): in, after a `did_modify_range` over its range, by the commit that captures the range,
    after its copies into the device copy; and at its making, or where device work wrote the buffer
    (a binding whose compiled interface writes it, a blit or fill into it, a write of a texture in
    place over it by a slot, a blit or a pass), before the next command that uses it. A user in the
    write's own command buffer, recorded after the write with no event signalled between them,
    makes the copy in its own commands, once however many use it before the next write, and none
    where it is a render pass or a blit that writes the texture whole. A user in a later command
    buffer that goes in the write's submission has the copy made ahead of its commands, in a
    command buffer the submit thread records. Any other user takes it in
    the upload that leads its submission, in the order submissions go to the
    device's one `VkQueue`: a command buffer of another queue that passes a group held takes the
    copy ahead of that group. That upload makes none for a command buffer whose first use of the
    texture is a render pass or a blit that writes it whole, as above, but where another submission
    carries a segment of the command buffer. A capture over its range settles that copy only for the
    command buffers committed at or after the capture; one committed before it takes its own. Both
    copy from the device copy. Back, where device work wrote the texture, before the next reader of
    the device copy (a binding that reaches the buffer, an indirect dispatch whose arguments lie in
    it, a blit from or into it, a slot, a blit or a pass that reaches a texture in place over it, a
    copy into another texture over a range that meets its, a use of one, a `synchronize_resource`, a
    capture of a range over it, ahead of its copies): a reader in the write's own command buffer,
    recorded after the write with no event signalled between them, makes it in its own commands; a
    reader in a later command buffer that goes in the write's submission has it made ahead of its
    commands, as a copy in is; any other reader, whichever was encoded first, takes it in the upload
    that leads its submission, which runs before the submission's commands, only once the write's
    segment was submitted, so a reader committed before the write on its queue runs ahead of it and
    leaves it owed. A capture whose ranges cover the texture's whole range, its copy-in going first
    in its submission, ahead of every command buffer of it, settles that copy back with none:
    nothing reads the device copy between the upload and the capture's copies, which overwrite every
    byte it would write, and the texture's copy in after them takes the consumer's bytes. The write
    also owes each other texture over a range that meets its a copy in, which it takes as it takes
    one a write of the buffer owes. A texture released while its copy back is owed leaves its image
    with the buffer for that copy alone, which the upload that leads the next submission makes,
    whatever that submission reads, unless a reader took it first; then the image goes. The buffer's
    release drops it uncopied. So the buffer keeps only the textures released since the last
    submission: `Gauges::managed_overs_released` counts them, and `Gauges::textures` their images. A
    write by a command buffer never committed, or ended before it was submitted, never runs and owes
    nothing.
    A host write the program does not tell with `did_modify_range` reaches such a texture only
    at a later event that copies it in; Metal leaves what the texture shows then undefined. An M3
    Max on macOS 27.0.1 shows the untold write
    (`crates/metal2vulkan-conformance/probes/managed_texture_stale_write.m`), and the macOS 27
    SDK says Managed storage has no effect on Apple silicon; the documented contract, not that
    answer, is the rule here.
- Where the copy's cause is the texture's pitch (`OverCause::Pitch`, or
  `PlaneLayoutCause::Refused` or `Misread` of an explicit layout over a dma-buf), a kernel reads,
  writes and sizes the texture as rows of the bytes shaders reach of its buffer, with no copy, at
  each slot that takes them. Such a texture is 2D, of one level, slice and sample, with no swizzle, of a
  format and usage the device holds as a texture buffer of the format's own view
  (`metal::format::texel_buffer_form`), its pitch whole texels, its width and height each below
  65,536, its texels from the first to the last no more than `maxTexelBufferElements`, and its
  first texel at the device's texel-buffer offset alignment. Its making makes one texel-buffer
  view of those bytes, which its index's uniform texel-buffer element holds where shaders read
  it and its storage one where they write it (`Gauges::rows_views`). A slot takes the rows where
  the kernel's function may (`TextureSlot::rows`: a plain 2D slot read, written or sized, never
  sampled, gathered, compared, updated by an atomic or reached at a level other than 0), where a
  `write` or `read_write` slot's format writes and reads its storage texel buffer without a format
  as the slot does, and where the memory shaders reach is of a device-local memory type or the
  device's memory is unified (rule 2's query): a Private buffer, a Managed buffer's device copy,
  any buffer on an integrated or CPU device. Over a Shared buffer in host memory on another
  device, a slot that writes alone takes them and one that reads keeps the copy; over a Managed
  buffer's device copy, one that writes keeps the copy (Known gaps of textures). One form a
  command a texture: where the dispatch reaches the texture at another slot that does not take
  the rows, or a view of it at any slot, or `use_resource` declares it, every slot of it keeps the
  copy; so does a texture over a heap's buffer where the encoder declared a heap with `use_heap` and
  the kernel reaches textures through handles, as a handle may name it. The content that runs is the state's function lowered under
  `LoweringInputs::texture_rows`, made at the first dispatch that takes rows and kept among the
  state's last two variants and the device's map of contents, as the state's other variants are;
  each of its rows-capable slots pushes the texture's pitch in texels, width and height, or 0
  where it reaches the image (`PushField::TextureRows`), and its reads past the width or the
  height are zero and its writes there dropped, in the shader. A slot that takes the rows reaches
  the texture's bytes as a buffer slot reaches its buffer: its hazards are the buffer's, the
  copies over buffers count it as a use of those bytes, and over a Managed buffer's device copy it
  is a reader of the device copy, which takes the texture's copy back first where a write of its
  image owes one. `Metrics::rows_dispatches` counts the dispatches that took rows,
  `Metrics::rows_contents` the contents made (counted in `Metrics::translations_at_encode` too),
  with `Metrics::rows_content_nanos` and `Metrics::rows_content_max_nanos`.
- `Device::minimum_linear_texture_alignment(pixel_format)` answers
  `minimumLinearTextureAlignmentForPixelFormat:` with the device's linear row rounding: the smallest
  power of two from the format's texel bytes to 4,096 at which the device lays the rows of a 3-row
  linear image of each width of 1, 3, 17, 64, 65, 100, 129, 1,000 and 1,920 texels at the row
  rounded up to it; the largest over shader read, read and render, and read and write, where the
  device makes such images; 16 where no candidate holds, and a texture of that format over a buffer
  is then never in place. Each image is made, read and destroyed, never bound, once per format for
  the device's life. The answer leaves out the image's memory alignment
  (`VkMemoryRequirements::alignment`): a texture whose pitch is its row rounded up to the answer is
  in place, at the widths tried, only where its place in the buffer's memory is a multiple of that
  alignment too, and copied elsewhere. NVIDIA gives the same number for both, as RADV (Mesa 26.2.6)
  on the RX 550 does for texels of up to 4 bytes (256), where it answers 512 and 1,024 for 8- and
  16-byte texels over a 256-byte alignment; the UHD 630 rounds rows to 64 bytes and aligns its
  linear images' memory to 4,096; ANV (Mesa 26.2.6) on the Iris Xe of RPL-P lays each row at the row
  itself with its memory aligned to the texel, so it answers the texel's bytes (4 for `RGBA8Unorm`,
  1 for `R8Unorm`), below Metal's 16. The answer promises nothing for widths not tried.
- `Buffer::texture_copy_cause(descriptor, offset, bytes_per_row)` answers, with no texture made,
  whether `Buffer::new_texture` of the same arguments over the buffer makes the texture in place:
  `None` where it does, else the `OverCause` its copies count under. It takes `new_texture`'s own
  checks and makes the image `new_texture` would bind (its linear image, or over a dma-buf the
  explicit `DRM_FORMAT_MOD_LINEAR` one), reads its layout and memory requirements and destroys it,
  never bound, so the answer is the form `new_texture` makes, for the life of the buffer's block,
  `Allocations` excepted. `HostMemory`, `DmaBuf`, `DmaBufs`, `Dedicated`, `Surface`, `Linear`,
  `LinearFeatures` and `ViewStorage` come from the device's queries of the descriptor alone (pixel
  format, usage and size) and the kind of memory the buffer's bytes lie in: each holds for every
  buffer of that kind of memory at every place, so a caller may keep it per descriptor and kind of
  memory and import no further buffer to ask. `Pitch` depends on those and the pitch, on no place
  and no length; `RenderReach` on those, the pitch and the buffer's length less the texture's
  offset; `Alignment` on those and the texture's place in its allocation, modulo the image's memory
  alignment. `ImageMemory` depends on the memory's type, that place and the block's length too,
  `PlaneLayout` on the pitch, that place and the dma-buf's length, `Spilled` on the block, and
  `Allocations` on the device's live allocations and textures' own imports of dma-bufs when it is
  asked, and on the process's spare fds when it is asked or when the buffer's block was imported. A
  texture at offset 32 with rows 3648 bytes
  apart (`R8Unorm` 3648 wide, or `RGBA8Unorm`, `BGRA8Unorm` or `R32Uint` 912 wide) is in place on
  the Iris Xe (ANV, Mesa 26.2.6), which lays those rows at 3648 and aligns their memory to the
  texel. The RTX 3090 (NVIDIA 620.70.06) and the RX 7900 XTX (RADV, Mesa 26.2.6) lay them at 3712
  and 3840, the row rounded up to 128 and 256 bytes, so they copy for the pitch
  (`OverCause::Pitch`); lavapipe (Mesa 26.2.6) lays them at 3648 but aligns their memory to 64
  bytes, which 32 is not a multiple of, so it copies for the place (`OverCause::Alignment`). Each
  device's alignment was the same for every width from 1 to 4096, height of 1, 2038 and 2048 and
  usage `minimum_linear_texture_alignment` asks (probes on the RTX 3090, the Iris Xe, lavapipe and
  the RX 7900 XTX, over a Shared buffer).
- `Device::texture_copy_cause(buffer, descriptor, offset, bytes_per_row)` answers the same before
  the buffer or its memory exists, by the same code: `buffer` is a `PlannedBuffer`, its offset and
  length in a block and the `PlannedMemory` that block would be. A caller that would import a
  surface's pages for one texture asks first, and imports nothing where the answer is a cause. The
  one kind of memory it answers for is an import of host memory
  (`PlannedMemory::HostMemory { len }`), whose block starts at its allocation's first byte. A block
  of the runtime's own has its place only once it is taken, and a dma-buf its memory type only from
  its fd, so neither is a kind. After `None`, `new_texture_in_place` over the import refuses for
  `ImageMemory` alone, where the driver offers that very pointer no memory type the image takes.
  Each cause depends there on what it depends on above, the block's place being its first byte. The
  row pitch, which `Pitch` compares, is the driver's alone to say, and the floor has no query of it
  without an image, so a `Pitch` answer makes and destroys an unbound image too, up to three where
  the runtime asks again without an optional usage of its own.
- `Buffer::new_texture_in_place(descriptor, index, offset, bytes_per_row)` makes the texture
  `Buffer::new_texture` makes where that texture is in place, and makes none where `new_texture`
  would make the counted copy: there it refuses with `Refusal::TextureNotInPlace`, naming the
  `OverCause` the copies would count under, with no texture made and no copy counted. Both calls
  take that decision in the same code, so a consumer that keeps a texture of its own where the
  runtime would copy gets the runtime's in-place texture everywhere else. With `index` None, for
  any usage, the texture takes no index of its own and shaders reach it through its views alone,
  as they reach an image `Device::new_texture_for_views` makes, each view at an index of its own.
- `Buffer::new_texture_in_place_fenced` makes the texture `Buffer::new_texture_in_place` makes, and
  takes the caller's `RestoreFence`, which the runtime calls around the save, move and write-back of
  a texture in place over host memory's import, and on no other make (Imported blocks).
- `Buffer::new_tiled_texture(descriptor, index, offset, bytes_per_row)` is
  `newTiledTextureWithDescriptor:offset:bytesPerRow:`, a form of Metal's buffer that is not in
  Metal's public headers. Metal's answers here are those the conformance crate's probe
  `linear_texture_pitches.m` records on an Intel Mac (an AMD Radeon Pro 5300M and an Intel UHD
  Graphics 630, macOS 26.7.1). It takes the rows `Buffer::new_texture` takes, over a Shared
  buffer, or a Managed buffer with unified memory, as Metal makes one over a Managed buffer on the
  UHD 630 (`Refusal::TiledTextureNotShared` over a Private buffer, or a Managed buffer with a
  device copy, where Metal answers nil: the 5300M), of a 2D texture of one sample and slice and
  any number of levels (`Gap::TextureOverBuffer` otherwise), of a colour format
  (`Refusal::BufferTextureFormat` for a compressed, depth or stencil one, whose make Metal's API
  validation ends on both devices). The buffer's rows hold its first
  level. Each level past the first is made at every take, recorded with it: of a filterable
  format from the one above by one `vkCmdBlitImage` with the linear filter, under the static note
  `BlitCommandEncoder::GENERATE_MIPMAPS_NOTE`, where Metal's are a 2x2 mean of the level above,
  within 1; of an integer format from the one above by one `vkCmdBlitImage` with the nearest
  filter from a source region a texel in, each texel the bottom-right one of its 2x2, and of
  `RGB9E5Float` by a clear to zero, both under the static note
  `Buffer::TILED_LEVELS_NOTE`, where Metal's are each GPU's own (Known gaps of textures)
  (`Gap::MipmapFilter` for another format `generate_mipmaps` refuses or the device's blits do not
  filter, and for an integer format the device's blits do not take);
  `get_bytes` and `replace_region` of such a level reach the image's level, not the buffer, where
  Metal's `getBytes:` returns bytes of the buffer (Known gaps of textures).
  Its texels are a copy, in an optimal image of its own placed as
  `Device::new_texture` places one. It owes a fill from the buffer from its make, and again from
  each `Texture::did_modify_data` and `Texture::replace_region` (which writes the region into the
  buffer first). A command buffer that keeps it notes it in the segment its last event wait opened,
  its first where it has none, and the submit thread, staging that segment in the device's queue
  order, takes the fill it owes: one `vkCmdCopyBufferToImage` from the buffer's own bytes, in a
  command buffer of the runtime's ahead of the segment's, so after the segment's event waits are met
  and every command submitted before it, and ahead of the commands encoded since the last such wait.
  So the first use in queue order takes it, a command buffer never committed takes nothing, a use
  encoded before a call and committed after it takes the new bytes, and a blit into the buffer ahead
  of the first use with no wait between is not in it, each as Metal answers. The probe has no row
  with an event signal between the blit and the use: the blit is not in the fill there either, by
  the same rule. Nothing is copied at the make or at the calls. A GPU write into the texture stays
  in its image, never reaching the buffer, and `Texture::get_bytes` reads the buffer, as on Metal;
  Metal's validation layer refuses a render pass into the texture, while Metal itself runs it. The
  fills count in `Metrics::tiled_fills`, their bytes in `Metrics::tiled_fill_bytes` and
  `Metrics::bytes_copied`, apart from `Metrics::over_copies`, as Metal's tiled texture is the same
  copy. A command buffer that keeps a tiled texture owing no fill costs its thread what one keeping
  a plain texture does, within a tenth (test `tiled_copies`,
  `every_device_keeps_a_tiled_texture_owing_nothing_at_no_cost`).
- The staging regions are 16 MiB each of the Shared type, each in an allocation of its own, at
  most four, 64 MiB in all. The first is made by the device's first copy that needs it, on that
  copy's thread (a copy that comes during a make waits for it, so one region is made at a time),
  and kept while the device is in use, so a copy that finds room in it allocates no memory. A
  copy that finds no room in the regions made makes a further region on its thread, while fewer
  than four are made, and goes on without a wait; where that make fails, as on a device short of
  memory, it waits for room in the regions made, so a copy fails for want of staging only where the
  first region cannot be made. A further region is given back once no span of it has been live for a
  second, whether or not the device is in use, and at once for a call short of memory; once the
  device is quiet, every further region with no span live is given back, and the first too where the
  device holds no block of the pool (a block the consumer took, a texture block, or one of the
  runtime's own), and the next copy makes one again (`Metrics::staging_region_allocations` counts
  each make). While the device holds such a block, the first region stays through the quiet, so the
  copy after it allocates no memory. Their bytes are never zeroed: each copy's span is written, by
  the host or by the copy, before anything reads it. Each region is a ring: each copy takes a span
  at a multiple of 256 bytes in the first region with room, free again once the submission that
  carries the copy completes and no `get_bytes` reads it. The uploads not yet submitted go, without
  a wait, once their copies' spans take 8 MiB, so the GPU copies while the host writes the next.
  Where the four regions have no room, the call waits for the earliest submission that carries a
  region's oldest span, submitting the uploads first where none is submitted
  (`Metrics::upload_waits`); where other calls still write the bytes of every region's oldest span,
  or hold them for a `get_bytes` to read, it sleeps until a call releases one
  (`Metrics::staging_sleeps`). A copy takes its span under the staging regions' own lock, and the
  work lock once a band, to record the band's copy into the upload; a call that finds no room takes
  the work lock too, to submit the uploads it waits for. A copy longer than 4 MiB goes through the
  regions in bands of whole rows of at most 4 MiB, each a span of its own and a copy command of its
  own between two layout moves of the subresource of its own, so no copy of any length allocates
  memory past the regions: a `replace_region`'s bands are recorded as they are written, the GPU
  copying earlier ones while the host writes later ones, and a `get_bytes`'s band is submitted,
  waited for and copied out before the next. The trade, against a Shared staging buffer of the
  copy's own length made and freed per call: a burst of copies with more than 16 MiB in flight holds
  up to 64 MiB of host memory until a second after its last use of each further region, and makes
  each further region it needs once, on the thread of the copy that first finds no room; since a
  further region is given back a second after its last use, a program whose bursts past 16 MiB in
  flight come less often than once a second makes it again at each burst, about 1 ms more a burst
  than that form on an RTX 2080, the price of holding no 64 MiB idle; a large read takes several
  short waits, one a band, where that form takes one allocation and one wait; and with 64 MiB in
  flight, a write's call waits for room where the GPU copies slower than the host writes. That
  form's `vkAllocateMemory` alone took 88 ms in the longest call measured on a Radeon 780M and 30
  and 39 ms in the two longest on an RTX 2080. `Gauges::staging_bytes` counts the regions made.
- `Texture::new_texture_view(pixel_format, texture_type, levels, slices, index)` is
  `newTextureViewWithPixelFormat:textureType:levels:slices:`, and with the texture's own type and
  every level and slice `newTextureViewWithPixelFormat:`. A view is a texture over the parent's
  image with image views and elements of set 1 of its own, at its own index: no image, no memory
  and no copy (no submission, block or copied byte). It keeps its parent, and its descriptor is
  what Metal's view reports: the extent of its first level, its levels and its slices. Copies,
  `replace_region` and `get_bytes` through it reach the parent's levels and slices under it, and a
  view of a texture over a buffer names the parent's bytes in it; its hazards are its parent's. Built:
  the parent's own pixel format, over every slice in the parent's type, a slice subrange of a 1D,
  2D or 2D multisample array or of a cube array's cubes, one slice of a 1D, 2D or 2D multisample array as a 1D,
  2D or 2D multisample texture respectively, a 2D texture as a 2D array of its one slice, a cube's
  or a cube array's faces as
  a 2D texture (one face) or a 2D array (any faces), six of a cube array's faces as a cube, and a
  cube as a cube array of one cube, each over any level subrange. A view of a view is a view of
  the first parent. `Texture::retarget_views` makes views again as views of another texture, each
  at its index and so with its resource ID, for a surface whose image changes; no work that reads
  one through its index may be in flight then. Metal's validation stops an empty range of levels or slices or one past the
  parent's (`Refusal::TextureViewRange`), a slice count the view's type does not take
  (`Refusal::TextureViewSlices`), and another pixel format of a texture made without
  `PixelFormatView` usage (`Refusal::TextureViewFormat`). Every view of a texture of `Memoryless`
  storage is `Refusal::MemorylessView`, as plain Metal answers nil for each (probe
  `memoryless_uses.m`). A view of another format of a texture
  without `PixelFormatView` usage that the image's own Vulkan format holds, its component mapping
  alone another (an `A8Unorm` view of an `R8Unorm` texture, both `R8_UNORM`), which Metal's
  validation stops, is made, as plain Metal makes it; one that needs another Vulkan format stays
  refused, as making every image mutable for it would cost every texture.
- `Device::new_texture_for_views(descriptor)` has no Metal counterpart of its own: a texture as
  `new_texture` makes it, of any usage, with no index. Shaders reach it only through its views,
  each at an index of its own, which a view of a texture shaders reach takes as above. It is the
  one image under textures the consumer makes as its views: the textures Metal makes over one
  IOSurface plane (`newTextureWithDescriptor:iosurface:plane:`), each with a `gpuResourceID` of
  its own, are its views at their own indices, two such textures two views. Copies,
  `replace_region` and `get_bytes` reach it as they reach any texture. What differs: Metal gives
  every texture an index, and this one has none, so its `gpu_resource_id` answers index 0, which
  a shader reads as Metal's nil texture, and where its usage reaches shaders a bind of it to a
  function's texture slot (`set_texture`, `set_vertex_texture`, `set_fragment_texture`) is
  `Refusal::TextureWithoutIndex`: bind a view. `new_texture` still refuses a texture shaders
  reach made without an index (`Refusal::TextureIndex`).
  `Device::new_heap_texture_for_views(descriptor, heap, offset)` is the same texture placed in a
  heap, as `newTextureWithDescriptor:offset:` places one: its image is bound at `offset` in the
  heap by `new_heap_texture`'s rule, with no allocation and no texture block, the bytes those the
  heap's memory holds, and its views take the heap's id in the hazard sets. It differs from
  Metal's heap texture as `new_texture_for_views` differs from Metal's texture: no index of its
  own.
- A texture or view whose own pixel format is block-compressed (BC1 to BC7, and the ASTC, ETC2
  and EAC formats where the device makes them) holds its blocks in an image of that format, and a
  read, sample or gather of its texels is the device's decode of them (an sRGB form's code through
  the device's sRGB decode), where Metal interpolates a block's endpoints with 6-bit weights: the
  static note `PrecisionNote::CompressedTexelDecode` (`Texture::precision_note`), decided by the
  pixel format alone on every device. Its blocks' bytes, copies and sizes are Metal's. The
  largest differences measured are in docs/API.md's catalogue
  (`metal2vulkan-degrade-compressed-texel-decode`). Metal accepts `RenderTarget` in the usage of
  a block-compressed texture. The texture keeps that bit, but its image needs no attachment usage.
  A render pass that names it as a colour attachment is refused (`Refusal::AttachmentFormat`).
- `Device::pixel_format_info(raw)` is `MTLPixelFormatGetInfoForDevice` (Apple SPI): Metal's
  description of a raw pixel format value, its name, Apple's flags word, cast class and four
  words (a block's bytes and extent for a format of blocks), as an Apple M3 Max answers it under
  macOS 27.0.1, `PixelFormatInfo::INVALID` for a value it describes no format for.
  `Device::texture_level_info(query)` is `MTLGetTextureLevelInfoForDeviceWithOptions`: Metal's
  layout of one level of a texture, its 13 words, computed from that description. Both answer the
  same on every device and ask Vulkan nothing: a format described there may be one this device
  makes no texture of (`Gap::TextureFormat`), and the flags are Apple's GPU's and promise nothing
  about this device (a write to a texture with no storage element here is `Gap::StorageElement`).
- A texture's handle holds the device; what a command buffer keeps of it does not (Teardown).
  Once its last handle and the last command buffer that used it are gone, its elements read null
  and its index is free at once; the reaper frees its image once the last upload that moves or
  copies it has retired, and a view's image views once the view is gone. `Gauges::textures`
  counts images and views until then, `Gauges::descriptor_slots` the indices held.
- Texture slots and usage. A function's access at a texture slot asks a usage of the texture bound
  there: `ShaderRead` for a `sample` or `read` slot, whatever the function does there (a size query
  alone included), `ShaderWrite` for a `write` or `read_write` slot, and both for a `read_write`
  slot it reads, a texture atomic included. Metal's validation asks the same, but asks both at every
  `read_write` slot, by the declared access, one the function only writes or only asks the size of
  included (M3 Max, macOS 27.0.1); the runtime asks `ShaderWrite` alone at such a slot, as its write
  reaches the storage element alone, so a texture of `ShaderWrite` alone runs there, as plain Metal
  runs it. The usage is the texture's: Metal's unknown usage takes every access; the private bit
  `BlockWritesOnly` (`0x10000`), which the public header does not define, takes a write as
  `ShaderWrite` does, with the storage element and an index, so a texture of the bit alone made
  without an index is `Refusal::TextureIndex` (a kernel's write to an `RGBA8Unorm` texture of
  `ShaderRead | RenderTarget | BlockWritesOnly` lands, Shared and Private, and Metal's validation
  passes it where it stops the same write without the bit: M3 Max, macOS 27.0.1; so does one to a
  texture of the bit alone); and a view's is its texture's, a view made with a swizzle included
  (Known gaps of textures: its write runs, where Metal's validation stops it). Any texture binds, as
  Metal's does; a dispatch or a draw whose function uses a slot whose texture lacks the usage is
  `Refusal::TextureUsageAtSlot` (the stage, the slot and the usage), found when the pipeline state
  or a binding changes, and records nothing. Without the usage the slot reaches no element of the
  texture's: a texture no shader reaches has no index, one not made for shader reads has a null
  sampled element, and one not made for shader writes has no storage element. Plain Metal reads such
  a texture all the same, and a kernel's writes to one land in some and not in others (none in a
  Private `BGRA8Unorm`, `RGBA16Float` or `R32Float` texture of `ShaderRead` or of `RenderTarget`
  usage, all in a Shared `BGRA8Unorm` one); its validation asserts (M3 Max, macOS 27.0.1).
- A colour render target made without `ShaderRead` usage is read as plain Metal reads it, at a slot
  and through its resource ID, where it has one sample and its image holds its format as itself or
  as the codes of `BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` or `RGB10A8_2P_XR10`: its
  image has the sampled usage already, for the draws that read an attachment of their own pass. A
  device without unified image layouts keeps such an image in the attachment layout, which no
  sampled element may name, so the encoder that samples it (a function's slot, or a `use_resource`
  that declares a read) moves the image to the shader-read-only layout first and home at its end
  (`Metrics::home_moves`); a draw that finds it in the middle of a pass ends the rendering and
  begins it again. A target nothing samples pays nothing. An extended-range one reads as one made
  with `ShaderRead` usage does, `RGB10A8_2P_XR10`'s alpha from its alpha plane, through the same
  contents: at a slot, the content for the texture bound there; through a handle, the content each
  function that may reach a `float` colour texture so runs from the first `use_resource` that
  declares a read of such a target until the target goes (`Gauges::two_plane_textures` counts one
  held in two planes from there). So too a pass renders into a colour
  texture made without `RenderTarget` usage whose image has the attachment usage, which it takes for
  the passes that resolve into it (Metal's validation stops both; `Refusal::AttachmentUsage` names
  why another is refused).

### A texture's contents, saved and restored

For the consumer that ends a device and makes its textures again on a later one (Replaying a
block's address), `Texture::contents_info`, `Texture::export_contents` and
`Texture::import_contents` move what a texture's image holds, which no block's bytes show. Metal
has no counterpart. A program that never calls them pays nothing: no pipeline, set, image or memory
of theirs exists before the first call.

- **What moves.** Every level, slice, cube face and sample of a texture of the runtime's own
  image, Shared, Managed or Private, in a heap or not, a tiled one included: colour, compressed
  blocks, depth, stencil, and both planes of a format held in two. The bytes are the texels' bits in
  the format the image holds them in, never an optimally tiled image's memory, whose layout is the
  driver's. A `TextureContentsInfo` is plain data: the form (the format, the type, the size, the
  levels, slices and samples, and the Vulkan formats that hold them), the bytes, the pieces and the
  longest piece. An import into a texture of another form is refused naming what differs
  (`Refusal::TextureContentsDiffer`); the usage, the storage mode and the swizzle may differ. A
  Managed texture has one image, which holds what `replace_region` gave it and what the GPU wrote.
- **In pieces.** A piece is whole rows (of a level whose row alone is longer, part of one), at
  most 4 MiB, one cut for one form. The consumer names pieces by number, in any order. Each call
  is one submission through one span of the staging regions, waited for, so a save of any length
  holds one piece beside the consumer's own bytes.
- **Asked before.** `contents_info` submits nothing and waits for nothing, and refuses all that a
  save of the texture would be refused for (`Refusal::NoTextureContents`): a view (its parent is
  what is saved), a texture over a buffer (its buffer's block holds its texels), a surface's plane
  (another API's memory), a drawable's texture (the swapchain's image), and a multisample texture whose
  samples the device has no image to pass through (`Limit::TextureContentsSamples`), which is also
  the answer for a multisample texture with a stencil on Intel's driver for Windows from 101.2140
  on (Known gaps of textures).
- **Nothing to save.** It answers `None` for a texture that holds nothing a program may rely on: a
  Memoryless one; a tiled one that owes a fill from its buffer, made or announced since its last
  use; and a heap's texture whose bytes another resource of the heap wrote last, or that was placed
  over another's bytes and never written. Metal leaves the next read of the last undefined too, so
  nothing a program relies on is lost.
- **Work in flight.** An export and an import are refused while a command buffer is
  (`Refusal::ContentsInFlight`): a consumer calls them once `Device::wait_idle` answered
  true. Every `replace_region` before the call goes ahead of it.
- **Restoring a heap.** Its textures are made first, then the bytes of its block are given back,
  then each texture's contents, or `Texture::import_nothing` for one whose answer was `None`. A
  texture's making and its import may write its bytes in the block, so neither may follow the bytes
  of a live buffer it lies under. `import_nothing` makes the restored texture answer `None` as the
  first did, and a tiled one owe its fill.
- **After an import** the texture is as after a `replace_region` of it: the same copy commands wrote
  it, its image is at home, and nothing is owed that would write over it later.
- **How.** A texture of one sample goes through `vkCmdCopyImageToBuffer` and
  `vkCmdCopyBufferToImage`, which move a colour's bits as they are. No Vulkan command copies
  between a buffer and a multisample image, so a piece of one passes through an image of the
  runtime's own, of the texture's format and samples and the piece's size, by `vkCmdCopyImage`; the
  runtime's own kernel fetches each sample out of it and its own draw writes each into it, a
  colour's through a view of the unsigned integer format of its bytes. The texture needs no usage
  for that, and the piece's image and its device memory live for the call alone. Of a format of
  depth and stencil both, that image takes the box's texels before the draw and both aspects go
  back. An import into a depth moves every slice to the copies' source and home again first, for
  the driver's resolve that writes into the next slice (Known gaps of textures).

What is not kept: a 32-bit float depth below the least normal `float`, or `-0.0`, may come back as
`+0.0`, and one outside `[0, 1]` (which only an upload leaves there) as the device's own
(`Texture::FLOAT_DEPTH_UPLOAD_NOTE`). Both routes in have those bounds: the device's copy into the
depth aspect of one sample, a fragment's depth for more. A 24-bit depth's samples, of more than
one a texel, come out as the `float`s a fetch gives, so a code may come back one higher on a device
whose fetch is not the nearest `float` (`Texture::SAMPLE_DEPTH_COPY_NOTE`). And a texel may come
back as another code of the same value where the device's own copy commands change it: RADV (Mesa
26.3.2) copies an image it compresses (DCC, from a size on) as the values of its format, in a
program's blits as here, so on a Radeon 780M a NaN of `RGBA16Float` came back as the NaN `0xfe00`,
an `R8Snorm` sample of `0x80` as `0x81`, both -1, and an `RGB9E5Float` sample as the word of the
same colour with the larger mantissas.

### Known gaps of textures

- Intel's driver for Windows copies part of a multisample stencil between two images
  (`vkCmdCopyImage`, on a UHD Graphics 630 at 101.2140: half its texels at 2 samples, a sixteenth at
  16), which a save and a restore of such a texture's contents pass through. So there
  `Texture::contents_info`, `export_contents` and `import_contents` of a multisample `Stencil8`,
  `X32_Stencil8`, `X24_Stencil8`, `Depth24Unorm_Stencil8` or `Depth32Float_Stencil8` texture are
  `Limit::TextureContentsSamples` with no counts, by the driver-bug row
  `floor::DriverBug::MultisampleStencilCopy`. The row starts at 101.2140, the version measured, and
  is open at the end, as no fixed driver is known; an older driver is not measured, and a save there
  is not refused. A blit's copy between two such textures is that command too, and is
  `Gap::TextureCopy` there. A program's own copies of such a stencil to and from
  a buffer use no such command and are whole there.
- A multisample `Depth32Float_Stencil8` texture that is no render target, whose image takes the
  attachment usage for its zeroing (Memory blocks and buffers), holds the depth compression's
  metadata too on a device that then keeps some. At 4 samples and sizes from 16 x 16 to
  2048 x 2048 that is 128 to 256 KiB more on an RX 7900 XTX (RADV, Mesa 26.3.2) and 60 KiB to
  2.25 MiB more on an Iris Xe (ANV, Mesa 26.2.6). One sample takes no more.
- On RADV (Mesa 26.3.2) an RDNA3 card can lose a few colour writes of a draw of many small triangles
  into a colour target the driver compresses: for that frame a few texels beside one another keep
  the clear or an earlier triangle's colour where a later one won.
  - Into a one-sample target of more than 512 x 512 texels a plain Vulkan program shows it. It draws
    one frame of 115,200 triangles of about 256 texels each, eight deep, over and over. At
    `RGBA8Unorm` 21 of 299 frames came out different from the first on a Radeon 780M and 9 of 599 on
    an RX 7900 XTX, by about 3 texels each; at `RG8Unorm`, 30 of 299 and 85 of 149. Triangles of
    65,536 texels lose none, nor does an RX 550. Mesa's OpenGL driver loses them too. AMD's own
    Vulkan driver lost none in 24,999 frames on the 780M: it sets a field of the target's registers,
    `LIMIT_COLOR_FETCH_TO_256B_MAX`, that Mesa leaves clear and no Vulkan state reaches.
  - Into a 4-sample target it was seen in one recorded scene alone: 14 of 39,248 presents on the two
    cards, by 1 to 13 of 4.3 million texels, no two presents in a row. None of 35,680 differed with
    the driver's colour compression off, nor of 12,488 on an RTX 2080. The program above loses none
    at 4 samples in 2,999 frames.

  The runtime keeps the driver's compression, for what turning it off costs. Off for one-sample
  targets alone (`VK_IMAGE_COMPRESSION_DISABLED_EXT`), a recorded desktop's median GPU frame took
  28% more on the 780M and 16% more on an RX 550. Off for every colour image, the 4-sample scene's
  took about 39% more on the 780M and 6% more on the RX 7900 XTX (plays not timed alone).
- On a Radeon 780M a `Depth32Float` target of 4 samples can hold a block of 8 x 8 pixels in another
  state than its compression entry says, for one frame: a shader then reads an earlier triangle's
  depth there, or compressed words as depths, infinities and NaNs among them. A plain Vulkan program
  shows it under RADV (Mesa 26.3.2) and under AMD's own driver (2025.Q2.1): one frame of 2,000
  crossing triangles, with a 4-sample colour target beside the depth, came out different from the
  first in 1 to 8 of 100,000 frames. None of 100,000 did at 1 sample or at 2, nor with the depth
  target uncompressed, where the frame took three times as long, nor on an RX 7900 XTX; none of
  120,000 did with no colour target; and none of 150,000 frames of the runtime's own 4-sample scene
  did on an RTX 2080. The runtime keeps the driver's compression.

  The long tests of `repeated_frames` draw what meets these two faults, and can fail on such a card.
- On KosmicKrisp (Mesa 26.3.1, an M3 Max) no colour texture is compressed, where Metal compresses a
  render target of render-target and shader-read usage without loss. The driver turns compression
  off for an image of the transfer destination usage, which every texture's image has, as Metal may
  copy into any texture; for one that lists formats for its views, as a texture with an sRGB sibling
  does; and for one of the feedback usage, as a colour render target has. A plain Vulkan program that
  blends 20 full-screen layers of `BGRA8Unorm` at 3648 x 2038, a rendering for each, takes 2.04 ms of
  GPU time a frame on images with none of the three, 5.41, 5.41 and 5.44 ms with one of them, and
  5.40 ms with all three (the least and the most of 12 rounds: 1.98 to 2.11 ms with none, 5.19 to
  5.51 ms with any). For the same `BGRA8Unorm` image RADV, and ANV on the Iris Xe's generation, keep
  their colour compression with all three (read in the source of Mesa 26.3.1, not timed).
- On ANV (Mesa 26.2.6, an Iris Xe) a depth array of 16 samples whose height is one or two past a
  multiple of four can lose the first two rows of a slice: where a pass cleared the slice before
  it, the driver's resolve of that one, at its first use as a copy's source after the pass, writes
  the clear on into the next slice (plain Vulkan shows it, with no shader: clears, layout moves and
  a copy). A program's own passes and copies meet it, and `Texture::export_contents` then reads the
  slice as damaged; an import restores such an array whole. Of the other heights to 33, and of 1,
  2, 4 and 8 samples, none did.
- Eligible standalone `Memoryless` textures take transient lazily allocated memory (Textures
  above). On devices without a lazily allocated memory type (lavapipe, the RX 550, the RX 7900
  XTX, the Radeon 780M, the Iris Xe and the RTX 3090), for heap-placed memoryless textures, for
  textures with other usages or views, or after a transient allocation fallback, it holds device
  memory, a Private texture's image, where Metal's on an Apple GPU holds none: Metal keeps its
  contents in tile memory for its render pass. A rendering interrupted mid-encoder stores every
  attachment so the next rendering can load it. Even a transient lazily allocated attachment
  may then need backing. An uninterrupted colour resolve can omit the final store of the
  transient colours, depth and stencil (Render encoders below). Each non-transient memoryless
  texture alive holds its image's bytes. At 1920 x 1080, one sample and `RenderTarget`
  usage, `RG16Float` and `BGRA8Unorm` take 7.9 MiB (lavapipe) to 8.5 MiB (the RX 7900 XTX),
  `RGBA16Float` 15.8 MiB (lavapipe) to 16.9 MiB (the RTX 3090), and `Depth32Float_Stencil8`
  10.7 MiB (the RX 550) to 16.9 MiB (the RTX 3090); at 3840 x 2160 about four times as much
  (test `memoryless`, `every_device_holds_a_memoryless_texture_in_a_private_texture_s_bytes`).
  A `Load` on a non-transient image reads what it last held, while a `Load` across encoders that
  switch from a transient image to its lazy non-transient fallback reads undefined contents as in
  Metal (`MTLResource.h`: they do not persist; an Apple M3 Max reads zeros, in a later render
  encoder and in its first, probe `memoryless_load_heap.m`). A command buffer that uses one as
  Metal fails it for (Textures above) runs the rest of its work: Metal documents nothing of what a
  failed command buffer ran.
- A `float` or `half` sample, gather and read of a sampled colour image maps its lanes as
  `BGR10_XR` and `BGRA10_XR` codes and selects the mapped lanes where its texture's word names one
  of them (docs/API.md), with no branch: on a texture of any other format the read pays the map's
  arithmetic and the select, and a read the device's robustness bounds pays its in-range test.
  A state's content without the map pays none of it (the entry after the next).
- A function with many `float` samples pays that map at each in a content that holds it: one guest
  fragment function of 318 of them is first created, with every driver cache off, in 23 s on
  KosmicKrisp (Mesa 26.3.1, an Apple M3 Max, macOS 27.0.1; two runs) and 9.2 s on ANV (Mesa 26.2.6,
  an Iris Xe, Linux), where the same function without the map took 14 to 18 s and 4.0 s. Both are
  past the 5 s creation ceiling the corpus tools check, as the function was without the map.
- A state made while no texture whose codes need the map lives (Textures, above) has none, so it
  makes a second content, and waits for it, at its first draw or dispatch that binds
  such a texture at a slot, or, where a function of its may reach a `float` colour texture through a
  handle, at its first while one lives, whichever texture the handle names: no draw can tell. Metal
  makes none. It is a translation and the driver's make of one pipeline, once a state. The state
  holds it for its life, and a draw that needs no map keeps the first.
  `Metrics::extended_contents` and `extended_content_nanos` count those contents and their time. A
  consumer spares its draws that wait by calling `finish_pipeline` again for its live states once it
  has made such a texture where none lived: the contents are made there, on the calling thread, and
  only a draw that comes before its state's is made waits, for that make. A state made while one
  lives is made once, with the map, and keeps it, and its cost at each sample, when none lives any
  more.
- A sample of a `BGR10_XR` or `BGRA10_XR` texture past its edge through a sampler's
  `ClampToBorderColor` or `ClampToZero` reads the device's border colour as a code (opaque white
  as `1.2529`, `BGRA10_XR`'s `1.2549`; black as `-0.7529`) where Metal reads 0 or 1, and a linear
  sample across the edge blends toward it; a `BGR10_XR_sRGB` texture's sample that takes the
  device's filter of the codes (below) reads the sRGB decode of
  `BGR10_XR`'s two values, `1.6749` and `-0.5271`. A sample of a `BGRA10_XR` texel whose fields'
  low 6 bits, which Metal neither reads nor writes, hold ones (bytes a CPU copy or a blit wrote)
  filters them in, within `63/64` of a code step (`1 / 510`) of Metal's.
- A function compiled outside the runtime, and a mesh state's, has no content lowered for
  `BGR10_XR_sRGB`: a draw or dispatch that binds a texture of it that shaders may read at a slot of
  such a function, or, while one lives on the device, that runs a state with such a function whose
  functions may reach a `float` colour texture through a handle, is `Gap::TextureFormat` of the
  format, cause `Conversion`. Trigger: a guest's walk or kept stream that meets one.
- A dispatch or draw encoded while no texture of a form below lives on the device runs its
  functions' content lowered without that form, so a texture of it made after the work was encoded
  and reached by it through a handle (a heap's texture under `useHeap:`, its resource ID written
  into an argument buffer before the commit) is not read as Metal reads it. A texture bound at a
  slot is bound when the work is encoded, so a slot meets no such edge. By form:
  - `BGR10_XR_sRGB` that shaders may read (`LoweringInputs::xr_srgb_handles`): read undecoded, as
    its image's raw UNORM fields;
  - a padded 10-bit plane (`LoweringInputs::padded_handles`): read through a `float` view of its
    unsigned image, which Vulkan leaves undefined;
  - a texture with a second plane, a two-plane YCbCr format held as its planes or
    `RGB10A8_2P_XR10` (`LoweringInputs::two_plane_handles`, `Gauges::two_plane_textures` 0): read
    through its first plane alone, where Metal reads both, so an `RGB10A8_2P_XR10` texture's alpha
    reads 1.
- While a padded 10-bit plane lives, a function that may reach a `float` texture through a handle
  tests each such texture's word, and its first draw or dispatch makes the content for the planes
  and waits for it (`Metrics::translations_at_encode`), where Metal makes none. The GPU time of one
  linear sample a pixel of a 1920 by 1080 `RGBA8Unorm` texture went from 2.01 to 2.05 ms on an Iris
  Xe (Mesa 26.2.6), and stayed within 1% on an RTX 3090 (NVIDIA 620.85.02) and a Radeon 780M
  (RADV, Mesa 26.3.2); a sample of a plane itself takes 1.9 to 2.6 times as long, its four texels
  fetched and filtered in the function. With none alive the function runs its own content.
- A filtered sample of a `BGR10_XR_sRGB` texture (Metal's pixel format 555) through a handle or an
  argument buffer's sampler, of a 1D, 3D or cube one, through an anisotropic sampler, or in a
  function of more than 16 samples that may filter such textures at slots, decodes the device's
  filter of the codes, where Metal filters the
  decoded values. Between texels of unlike codes the two lie far apart, by up to 0.66
  (between a code near 93 and code 1023), and can differ in sign (`PrecisionNote::SrgbTexelDecode`,
  docs/API.md). A read, a gather
  and a nearest sample inside the texture mix no texels. Every other such sample reads and decodes
  its footprint in the function and filters the decoded values, a lane of one level within 5.5
  steps of `1 / 8192` of Metal's, and Metal's own value at a texel's centre; a lod bias and the
  fraction of a level clamp of a sampler state are not applied there. Through a handle the function
  would hold the filter at every sample it makes through one, and the module of a function of many
  passes the stage bound. Trigger: a guest's walk or kept stream that draws such a texture so.
- A sample of a `BGR10_XR_sRGB` texture that filters its decoded texels costs the draw 1.3 to 2.0
  times the GPU time of the device's filter. Draws of 1280 by 720 pixels, each pixel 1, 4 or 16
  samples between texels (40, 20 and 10 draws), took with the device's filter and with this one:

  | | 1 | 4 | 16 |
  |---|---|---|---|
  | Iris Xe (ANV, Mesa 26.2.6) | 4.31, 7.28 ms | 7.18, 14.3 ms | 13.5, 26.2 ms |
  | RX 7900 XTX (RADV, Mesa 26.3.2) | 0.42, 0.68 ms | 0.70, 1.30 ms | 1.32, 2.29 ms |
  | RTX 3090 (NVIDIA 620.85.02) | 0.42, 0.53 ms | 0.58, 0.97 ms | 1.04, 1.94 ms |
  | RTX 2080 (NVIDIA 620.85.02) | 0.66, 0.95 ms | 0.97, 1.88 ms | 1.78, 3.45 ms |

  A draw at texel centres, and one no bound sampler of which filters, took no more than with the
  device's filter on each. A driver compiles the filter again at each sample, so a function past 16
  keeps the device's: a fixed bound. The first draw of a state of nothing else, every driver cache
  off, took, translated and compiled:

  | Samples | 1 | 4 | 16 | 32 |
  |---|---|---|---|---|
  | Radeon 780M (RADV, Mesa 26.3.2): none bound filters | 1.8 ms | 2.8 ms | 7 ms | 13 ms |
  | linear | 3.2 ms | 7.7 ms | 29 ms | 56 ms |
  | any other | 4.8 ms | 14 ms | 50 ms | 100 ms |
  | RX 550 (RADV, Mesa 26.3.2): none bound filters | 1.7 ms | 2.7 ms | 6.5 ms | 12 ms |
  | linear | 3.1 ms | 7.1 ms | 27 ms | 53 ms |
  | any other | 4.5 ms | 12 ms | 46 ms | 93 ms |
  | RTX 2080 (NVIDIA 620.85.02): none bound filters | 7.6 ms | 11 ms | 24 ms | 47 ms |
  | linear | 14 ms | 20 ms | 43 ms | 85 ms |
  | any other | 28 ms | 39 ms | 77 ms | 142 ms |
  | RTX 5080 (NVIDIA 615.71.09): none bound filters | 12 ms | 18 ms | 43 ms | 70 ms |
  | linear | 22 ms | 31 ms | 67 ms | 138 ms |
  | any other | 42 ms | 60 ms | 106 ms | 184 ms |
  | Iris Xe (ANV, Mesa 26.2.6): none bound filters | 8 ms | 18 ms | 75 ms | 174 ms |
  | linear | 19 ms | 74 ms | 482 ms | |
  | any other | 26 ms | 61 ms | 319 ms | |

  Each is the least of two runs, the RTX 5080's beside other work of its host; the Iris Xe's are of
  the bound as it stands, so 32 samples hold no filter there. Sixteen samples add 63 ms on the RTX
  5080 at most, and 32 add 115 ms. The Iris Xe's driver takes longest: the filter adds 56 ms at 4
  samples, 131 ms at 8, 256 ms at 12 and 407 ms at 16, once for each such content. The bound
  stays at 16 there too, as past it the colours between texels are wrong, by up to 0.66 (above), in
  every frame; no recording of ours makes a texture of the format. A texture of another format at
  the same slot runs the content without the filter.
- The first draw or dispatch of a state that may reach a `BGR10_XR_sRGB` texture makes the state's
  content for it and waits for it, where Metal makes none (`Metrics::translations_at_encode`), and
  so does the first that needs another of the three filters its samplers and textures may ask
  (Textures says which): at most three for what else is bound, in a state whose functions hold no
  constexpr sampler. The device's map of contents keeps each. Of the times above, translating
  16 samples with the filter for any other state took 0.8 ms on the Radeon 780M's host and 1.4 ms
  on the RTX 5080's.
- A `BGR10_XR_sRGB` shader blend decodes any required destination, clamps it and the source to
  `[-0.7529, 1.2510]` in linear light as Metal does, blends in `float`
  and stores the encoded result at each draw. Metal rounds the terms and the sum to `half` and keeps
  `half` values through the pass (`PrecisionNote::ExtendedRangeBlend`, docs/API.md, has the
  bound). A shader that rounds the source, the terms and the sum so stores Metal's code on every
  texel of the recorded blends over a stored image, but a blend that reads its destination then
  took 9 to 11% more GPU time on the Iris Xe and 7 to 8% on the RTX 3090 (20 full-target draws of
  1280×720), so the shader does not. The destination uses the colour input path,
  with its precision and ordering limits (`PrecisionNote::ExtendedRangeFetch`).
  Without ordered reads, overlapping fragments of one draw can miss earlier writes.
  An RGB equation that needs a blend constant or second source is refused
  (`NotImplemented(Format)` naming `FormatCause::ExtendedRangeBlend`). Minimum and maximum ignore the factors.
- A `BGR10_XR` blend whose colour's destination factor is the source's colour or one minus it
  (screen: `One` and `OneMinusSourceColor`) reads that factor from a second output, Vulkan's
  dual-source blend (below), on a device with `dualSrcBlend` (Chosen by a query, under Floor). On a
  device without it, the blend is the fragment function's own over its read of the destination
  (docs/API.md), within one code of Metal's on every texel of the runtime's device tests, which open
  each device without the feature: through the attachment feedback loop, else in place in
  rasterization order. A device with neither refuses the state, an `Error::Translation` naming
  `FramebufferFetch`.
  A destination colour factor or a reverse subtraction uses the fragment function even
  with `dualSrcBlend`. Destination alpha is one. A saturated source alpha therefore
  weighs RGB by zero, so as a destination factor it needs no destination value.
- On `BGRA10_XR` a blend that would take a second output for a destination factor (the
  source's colour or alpha, or one minus either) also runs in the fragment function without
  `dualSrcBlend`. Equations that use the destination colour or alpha as a factor, saturated
  source alpha or reverse subtraction run there even with `dualSrcBlend`. The function blends
  colour and alpha independently in `float` and writes whole codes at every draw, where Metal's
  tile can keep `half` values through the pass (`PrecisionNote::ExtendedRangeBlend`).
  A source-only blend and a fully masked write need no read. Otherwise it decodes the
  destination through the attachment feedback loop or an ordered colour input as above.
  Without ordered reads, overlapping fragments in a draw can miss earlier writes.
- Where Vulkan blends `BGR10_XR` or `BGRA10_XR` codes it rounds to the field at every draw.
  Within the blend window (`PrecisionNote::ExtendedRangeBlendWindow`, docs/API.md),
  a channel stores Metal's code or one beside it a draw, and a `BGRA10_XR` field's six low bits
  hold the fraction (`PrecisionNote::ExtendedRangeBlend`, docs/API.md). Where the blend's corrected
  source term can leave the code range (an addition with a negative source; premultiplied
  source-over with a source below `-0.7529` times its alpha), Vulkan clamps it, and a channel stores
  a code up to 386 from Metal's under those two, and up to 770 under the worst blend outside the
  window, `OneMinusSourceAlpha` and `SourceColor`, subtracted, into `BGR10_XR`
  (`PrecisionNote::ExtendedRangeBlendWindow`). The exact form, an ordered read of the
  attachment where the device has the pixel interlock, is not built.
  A blend that needs the blend colour or a second output of the function's own is refused
  (`NotImplemented(Format)` naming `FormatCause::ExtendedRangeBlend`). With `dualSrcBlend` a Vulkan blend whose destination factor
  reads the source's colour, or `BGRA10_XR`'s source alpha, reads it from a second output at
  attachment 0. Such a blend at another attachment, or beside another written one, is refused where
  it passes the device's `maxFragmentDualSrcAttachments` (`DualSourceBlending`, naming the limit),
  premultiplied source-over into `BGRA10_XR` among them, though the fragment function could blend
  it. A `BGR10_XR` blend whose destination factor reads the source's alpha reads it from
  the first output, beside any other attachment, and writes the format's two top bits as zeros,
  the padding's value Apple's documentation gives, where Metal's measured store writes ones under
  every color mask, full or partial (`PrecisionNote::ExtendedRangeDocumentedPadding`).
- An `RGB10A8_2P_XR10` attachment's colour plane uses Vulkan blending, reading the source's
  alpha from the first output (Vulkan takes no dual-source factor past colour attachment 0), and
  its alpha plane blends its byte in the device's precision, rounded at every draw
  (`PrecisionNote::ExtendedRangeBlend`). Refused, at the attachment, on every device: a blend
  whose colour terms read the destination alpha, which the other plane holds (a factor of it, or
  the saturated source alpha), the source's colour as a destination factor, the destination or
  blend colour, a second output, or a reverse subtraction (`NotImplemented(Format)` naming
  `FormatCause::TwoPlaneBlend`); a pipeline of more than one raster sample
  (`FormatCause::TwoPlaneSamples`: Metal makes such a pipeline, but no texture of the format with
  more than one sample, so none could draw into one); and one whose planes pass the device's
  `maxColorAttachments` (`InterfaceComponents`, naming the limit). A view of such a texture in the
  format reads and renders the texture's alpha plane of its own levels and slices, including
  a surface's alpha plane. One that shaders read or a pass renders in another format, or of a
  texture that holds no alpha plane, is `Gap::TextureView` of `SecondPlane`, as it would read one
  plane of the two, and one that shaders read through a swizzle other than each channel from
  itself is `Gap::TwoPlaneUse` of `Swizzle`, as such a texture's own is; an attachment of the
  format whose texture holds no plane that renders is `Gap::RenderPass` of `SecondPlane`. A pass
  whose colours, up to the last one set, and alpha planes are more than eight is `Gap::RenderPass`
  of `ColorAttachments`, whether it draws or only clears: Metal gives it all eight colours.
  Trigger: a guest's walk or kept stream that meets one.
- A fragment function's read (`[[color(n)]]`) of a `BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` or `RGB10A8_2P_XR10`
  attachment decodes the code the image holds, where Metal's tile holds the `half` each draw or
  clear of the pass wrote and rounds it to a code only at the store: a function that reads and
  rewrites the attachment many times in one pass rounds to a code at each draw, where Metal rounds
  once at the store. After one draw or clear a channel reads within half a code (`1 / 1020`) of
  Metal's, a NaN colour channel reads 0 where Metal reads `-0.7529`, and a negative zero reads
  `+0`; a loaded code reads Metal's value (`PrecisionNote::ExtendedRangeFetch`, docs/API.md). A
  read of an `RGB10A8_2P_XR10` attachment whose function may use the input's alpha lane reads it
  from the attachment's alpha plane, within `1 / 510 + 2^-11` of Metal's (half a byte step and
  the roundings to `half`), under the same note. On a device with the attachment
  feedback loop, every `RGB10A8_2P_XR10` render target the device makes (`Device::new_texture`,
  `Device::new_heap_texture`) has its alpha plane at home in the feedback layout, read or not, and its pass renders
  it there; RADV keeps an image in that layout uncompressed (no DCC), so a pass that renders such
  a plane may cost more there than one in the attachment layout. A texture over a surface's
  two planes (`Buffer::new_ycbcr_texture`) keeps its alpha plane at home in its own layout: a
  draw that reads its alpha moves both planes to the feedback layout for the rest of the pass, as
  a read of any attachment through the loop moves its image, and the texture holds one of set 2's
  256 elements for such reads from then on. A draw on that device whose plane's image did not take
  the feedback usage, or whose texture finds none of those elements free, is `Gap::Draw` of
  `FetchedAttachment`.
  Without the loop, the read needs the colour and alpha planes as input attachments.
  Both Vulkan colour indices must be below 4. The alpha planes follow the last Metal colour
  in attachment order. A pipeline past that bound still needs
  `VkFeature::AttachmentFeedbackLoopLayout`. A draw in a pass without inputs is
  `Gap::Draw` of `FetchedAttachment`. The runtime makes no shadow of the alpha plane.
  Trigger for the refusals: a guest's walk or kept stream that meets one.
- The runtime makes no texture of a padded 10-bit `_sRGB` format, `RGB10A2Unorm_sRGB`,
  a bfloat format or an extended-range `_sRGB` twin
  (`BGRA10_XR_sRGB`, `RGB10A8_2P_XR10_sRGB`) (`Gap::TextureFormat`, above), and
  the translator refuses a fragment function's read (`[[color(n)]]`) of these attachments
  and the linear `R10Unorm_X6` and `RG10Unorm_X12` planes on
  every device (`NotImplemented(Format)` naming `FormatCause::ExtendedRangeRead`). Metal's read of
  the padded formats is measured (the conformance ledger's eleven `padded-fetch-*` rows), with no
  lane until a guest meets it; Metal's read of the bfloat formats and the `_sRGB` twins is
  unmeasured.
- A single-sample colour render target of a format that has a word layout
  (`metal::format::WordAttachment::layout`: `RGB9E5Float`, the packed 16-bit `B5G6R5Unorm`,
  `A1BGR5Unorm`, `ABGR4Unorm`, `BGRA4Unorm` and `BGR5A1Unorm`, and the 8-bit sRGB `R8Unorm_sRGB`
  and `RG8Unorm_sRGB`), on a device that samples the format's own Vulkan format, offers no colour
  attachment of it and renders the word's unsigned integer format (`WordAttachment::of`), renders
  through a view of its word. Its image is of the word's format (`R32_UINT`, `R16_UINT` or
  `R8_UINT`, of the same compatibility class), which holds every usage the image takes, made with
  `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` and listing the texture's own format, whose views (sampled,
  storage) take only the usage that format holds; a pass's attachment of it is a view of the word,
  into which the translator's pipeline writes Metal's word and a `Clear` writes the word of
  Metal's clear. Copies move its bytes, the two formats' texels being the same size. On such a
  device every single-sample texture of the format whose usage has `RenderTarget` (Metal's
  unknown usage among them) is made so, sampled or not. The mutable flag's cost on its sampled
  reads, against an image of its own format without the flag: on an RTX 3090, 4096x4096 RG16Unorm,
  200 runs, one sequential pass: +0.05% at the median, inside the runs' spread; not measured on
  other cards. An
  `R8Unorm_sRGB` clear stores the 8-bit codes of the sRGB transfer of each channel in `f64`, where
  Metal's clear encodes through its twelve-bit table: the two may store different codes near the
  half between two of them, where an Apple M3 Max stored the lower one
  (`PrecisionNote::DeviceColorConversion`, which
  `RenderPassDescriptor::precision_notes` announces for a pass that clears such a target). On such a device these stay refused, each by its typed cause:
  - a multisampled texture of such a format, and so its resolve: `Gap::TextureFormat` (the
    device's image of a format without the colour attachment feature takes one sample alone);
  - `BlitCommandEncoder::generate_mipmaps` of such a target: `Gap::MipmapFilter`, as a blit
    filters the image's own format, an unsigned integer one (no committed profile offers a blit
    into a format it renders through its word either);
  - an 8-bit sRGB texture on a device that does not sample its own Vulkan format, which holds it
    in no other format (`R8G8_SRGB` on every NVIDIA venue and on the Iris Xe under ANV; `R8_SRGB`
    and `R8G8_SRGB` on lavapipe and on the UHD 630 under Intel's Windows driver):
    `Gap::TextureFormat` of `TextureFormatCause::FormatQuery`, and as `WordAttachment::of` then
    serves it with no word, a render pipeline into it is the translator's refusal of the device's
    lack of the format;
  - an `R8Unorm_sRGB` view of an `R8Unorm` render target the device renders in its own format:
    `Gap::TextureView` of `PixelFormat`, as its image lists no format its attachment would not
    render (`Gap::TextureFormat` where the device holds no `R8_SRGB` image);
  - a render pipeline that blends into a word attachment, but with factors one and zero, added,
    writes some of its channels, or covers by its alpha at attachment 0: the translator's refusal
    of the device's lack of the format (`Error::Translation`, `Unsupported` of `Format`);
  - a fragment function's read (`[[color(n)]]`) of a word attachment: the translator's
    `NotImplemented(Format)` naming `FormatCause::WordRead`;
  - a shader write of such a texture where the device does not store its own format:
    `Gap::StorageElement` (below); no storage view is made of the word;
  - an imported, exported or surface plane of such a format that would render through its word,
    which no plane's image lists: `Gap::TextureFormat`.
  Trigger: a guest's walk or kept stream on such a device that meets one of them.
- Every `float` or `half` sample, gather and read under the identity domains runs the
  extended-range decode's test for `RGB10A8_2P_XR10`: four instructions at a texture slot, once a
  binding in the function's first block, and five at each heap element's site. On a recorded
  stream of 1,050 frames with no `RGB10A8_2P_XR10` texture or pipeline, its GPU time against the
  same tree without it, alternated, two runs each: +0.31% on the Radeon 780M, -0.02% on the
  RX 7900 XTX and +1.91% on the RTX 3090, whose two runs with the test lie 1.0% apart.
- A copy between a buffer and an `RGB10A8_2P_XR10` texture moves its 4-byte colour words, laid out
  as documented Metal lays a region's rows. Metal describes the format at 2 bytes a texel
  (`Device::pixel_format_info`, and the rows of `Device::texture_level_info`), so a layout of
  Metal's own takes an offset or a row stride of no whole word, or rows closer together than the
  region's words are long, which then overlap: that layout is `Gap::TwoPlaneUse` of `TexelPitch`
  (one Vulkan copy region takes no row stride below its width). The words Metal's own copies move
  outside the region are not emulated (docs/API.md, accepted differences).
- A texture buffer made with a swizzle, or a view of one made with one, whose swizzle changes its
  format's read is `Gap::TextureBufferSwizzle`, which names the swizzle: Metal applies a texture
  buffer's swizzle to every read, past its width included, a view's in place of its parent's, and
  neither a buffer view nor a `gpuResourceID` carries one. A swizzle that leaves the read
  unchanged is built on both, as the texture buffer's own read: each channel from itself, or from
  a source that reads the same constant where the format lacks the channel
  (`metal::format::swizzle_reads_unchanged`; for `R32Sint`, red from red, green and blue each
  from zero, green or blue, alpha from one or alpha; for a format of four channels, the identity
  alone). A swizzle that changes the read would take the shader's texture-buffer read applying
  it, carried in the resource ID's word, at every such read on every device, or a second shader
  form; neither is built.
- A view of a texture buffer (`newTextureViewWithPixelFormat:` and its kin) as a texture buffer is
  a second texture buffer over the same bytes, in the form the view's format takes, with its own
  buffer view and index and nothing copied, whatever the texture buffer's usage: Metal makes one
  without `PixelFormatView` too, though its validation layer stops it. One of another texture type
  is `Gap::TextureView` of `TextureViewKind::TextureBuffer`; Metal makes no 1D one either.
- A texture buffer's answer, a heap's size and alignment of one included, follows the format's
  texel-buffer features, so devices differ by that query, not by form: `BGRA4Unorm`
  (`A4R4G4B4_UNORM_PACK16`), which has no word layout, is one on the Iris Xe's ANV, whose buffer
  features hold both texel buffers, and `Gap::TextureFormat` on RADV, NVIDIA and lavapipe, whose
  hold no storage texel buffer of it.
- Metal makes a texture buffer of formats the runtime refuses. Plain Metal on an Apple M3 Max under
  macOS 27.0.1, asked for each of the 300 formats the runtime names, over a buffer and from the
  device, for reading, writing and both, made one of 99, ended the process for 125 (the compressed
  formats, the depth and stencil ones, and 36 that device does not take) and answered nil for 71
  (the two-plane ones among them). The runtime makes a texture buffer of each format with a word
  layout and of each Vulkan requires as a storage texel buffer, on every device. Of the rest Metal
  makes, the two-plane `RGB10A8_2P` ones, the `YCBCR` ones, the `RGBX` ones, the `Bfloat` ones,
  `BGRA4Unorm`, `ARGB8Unorm`, `ARGB8Unorm_sRGB`, and the `_X4`, `_X6`, `_X8`, `_X12`, `_PACKED`,
  `_PQ`, `_HLG` and `_sRGB` forms of `R10`, `RG10`, `R12`, `RG12`, `RGB10A2` and `BGR10A2`, it holds
  no word layout, and refuses each as `Gap::TextureFormat` where the device does not hold the format
  directly as both texel buffers. Its refusal of a compressed or a depth or stencil texture buffer
  matches Metal, which ends the process for one.
- A texture buffer held as words costs a shader more than the format's own view: each access
  converts its texel in an out-of-line routine, and a write of a texel of one or two bytes is
  two device-scope atomics on its word. An `R8Unorm` texture buffer of 2^24 texels written one
  texel a thread took 7.3 times the GPU time of the format's own view on an RTX 3090 (p50 658 us
  against 90.3 us; harness row `texel_buffer_r8_write`). A device holds a format so only where it
  lacks the format's own view for one of the accesses a texture buffer of its usage makes;
  `metal::format::texel_buffer_form` says, for each format and usage, which a device's profile holds
  so. On such a device each pipeline of a function that reaches a texture buffer is made twice, its
  words twin beside it, in the same make: a second driver compile and a second `VkPipeline` held
  while the first is. The twin compiles longer than the plain pipeline, whose word arms the driver
  folds away: a program that binds a texture buffer pays it at each such state's make. On lavapipe
  (llvmpipe) a kernel state of the fixture `tb_word_formats` spent 16.9 to 23.5 ms making its twin
  (specialization and driver create) against at least 2.9 to 5.3 ms creating its plain pipeline,
  about 4 to 7 times as long, over five formats. The twin's words read a `B5G6R5Unorm` texture
  buffer held as words in 2.3% more GPU time than the same words compiled with no stage constant, in
  the function's only pipeline, on an RTX 3090 (p50 167.6 us against 163.8 us, harness row
  `texel_buffer_b5g6r5_read`) and 2.1% more on an RX 7900 XTX (93.1 us against 91.2 us); they write
  it within 0.4% of those words on both.
- A texture buffer held as words is read (through a sampler too, and where the function observes
  its residency), written and asked its width through the words. Its other accesses have no own
  view to take: the translator refuses, on a device that holds some format as words, a function
  that reads an sRGB texture buffer's codes or writes fewer than four lanes; MSL reaches
  neither.
- A draw or dispatch whose function reaches a texture buffer through an argument buffer runs the
  words twin where a texture buffer held as words lives on the device as it is recorded
  (`Gauges::word_texture_buffers`) or, where its encoder declared a heap with `use_heap`, as it is
  submitted, every event its command buffer waits for reached. On a device that holds some format as
  words, a texture buffer held as words that is made after such a draw or dispatch is recorded and
  before it runs, in no heap the encoder declared, and that the draw or dispatch reaches through an
  argument buffer because a residency set holds it, is accessed by the plain pipeline, which takes
  its `R32_UINT` view as the format's own: the values it reads and writes are not Metal's. Metal
  reads a texture buffer made in the heap after the draw or dispatch is encoded, and its shader
  validation takes the texture as resident where it was made before the commit; one made after the
  commit, behind a shared event, Metal reads too, and its validation reports as not resident (probe
  `texture_buffer_made_after_use_heap.m` in the conformance crate, an Apple M3 Max).
- A draw or dispatch that may come to need the words twin only for a heap its encoder declared is
  recorded twice, one of the two running nothing: a second pipeline bind and two indirect commands
  in place of one direct one. The encoding thread retires more instructions for it (llvmpipe, an
  optimised build): 2,027 a dispatch against 1,542 for one recorded with one pipeline, and 1,852 a
  draw against 1,100, so 485 and 752 more a call, where the twin recorded alone took 104 us more GPU
  time for the one large dispatch below on an RTX 2080. GPU time against the plain pipeline alone,
  over four processes a side (harness rows `texel_buffer_heap_r8_512`, 512 dispatches of 256 threads
  that each read 16 texels, and `texel_buffer_heap_r8_read`, one dispatch of 2^20 threads): on an
  RTX 2080 the small dispatches took 5.4% more (1,216.4 us, 1,215.8 to 1,217.6, against 1,153.7 us,
  1,146.4 to 1,154.4), 122 ns each, and the large one the same (79.8 us both, 79.4 to 80.4); on a
  Radeon 780M 3.7% more (835.5 us, 834.6 to 836.7, against 805.7 us, 805.0 to 807.5), 58 ns each,
  and 0.1% less (240.2 us, 239.9 to 240.6, against 240.5 us, 240.3 to 241.2). No other card was
  measured.
- One whose counts lie in a buffer (an indirect draw or dispatch), a mesh draw, a draw that writes
  its stencil by bits and an execution of an indirect command buffer has no count for its submission
  to take away, so in an encoder that declared a heap it runs the words twin alone, each access
  testing whether its texture buffer is held as words (`Metrics::tested_word_runs` counts these
  too). So does a draw of patches in more than one instance, which KosmicKrisp draws wrong from
  indirect arguments (an Apple M3 Max, Mesa 26.3.1) and right as the direct draw it stays. The
  dispatch of `texel_buffer_heap_r8_read`, which does nothing but read, took 130% more GPU time so
  than its plain pipeline on the RTX 2080 (183.7 us, 183.5 to 184.1), and 6.6% more on the Radeon
  780M (256.3 us, 256.0 to 259.7), 35% more in runs while other programs kept all of its processor's
  threads busy (465.0 us, 454.9 to 469.0, against 343.8 us, 338.8 to 348.4).
- `replace_region` and `get_bytes` of a texture not over a buffer go through the staging regions:
  a copy Metal does not make, counted in `Metrics::bytes_copied`.
- A blit copy between textures of a compressed region of whole blocks that ends inside one
  level's last block past its edge and not inside the other's (the one 4 x 4 block of a level of
  4 x 2 texels into the second block of a level of 8 x 4, or the reverse) is `Gap::TextureCopy`.
  Metal takes it, with its validation layer and without, and copies the block whole (probe
  `compressed_copies_of_small_levels.m` in the conformance crate, an Apple M3 Max); one
  `vkCmdCopyImage` region has one extent, which stops at an image's edge only where that image's
  region does ("Copy regions for each image must be aligned to a multiple of the texel block extent
  in each dimension, except at the edges of the image").
- A texture made for shader writes whose format the device does not store through a storage
  image without a format, or holds through a view of another (`A8Unorm` held in red, an RGBX
  format, either `BGR10_XR` format and `BGRA10_XR` held as the UNORM codes of their bits), has no storage
  element at its resource ID. Where its format has a storage alias on the device, a function the
  runtime lowers writes it at a slot, and reads it there through `access::read_write`, through a
  view of the alias (`metal::format::storage_image_choice`, `ExtendedRange::of_codes`):
  `BGRA8Unorm` and `BGR10A2Unorm` through `R8G8B8A8_UNORM` and `A2B10G10R10_UNORM_PACK32` with
  red and blue exchanged; an 8-bit sRGB format through its unorm twin, encoded by the Metal
  Shading Language's transfer (8.7.7, alpha linear) through the device's conversion under the
  static note `PrecisionNote::DevicePackConversion`, which a compute state whose kernel, or a
  render state whose vertex or fragment function, is a function writing a texture slot (read or
  not) records from its creation; `RGB9E5Float` through `R32_UINT` holding Metal's word, each
  mantissa truncated, where the device does not store the format itself (one that does converts
  the write and rounds each mantissa half up); `A8Unorm` through its red byte; an RGBX format
  through its RGBA twin, alpha read as 1 and green stored in the X field; both `BGR10_XR`
  formats through `R32_UINT` and `BGRA10_XR` through `R16G16B16A16_UINT`, encoded and decoded
  as Metal's codes under the same note. Such a texture's image lists the alias among its view
  formats and takes the storage usage for it (extended, Textures above) only where its usage has
  shader write, and only where the device's image format query makes that image. The alias's
  views lie in the texture's run of level elements (Set 1 and index grants), and a dispatch or a
  draw that binds such a texture at such a slot runs a variant of its state's content that
  declares each such slot as its texture's alias and converts there, lowered at the first such
  dispatch or draw and kept in the device's map of contents (2,048 entries, the least recently
  used forgotten past them) and by the state, which keeps the last two such contents it took.
- A draw or dispatch whose function writes a texture with no storage element and no storage alias
  (above) bound to a slot, or reads it there through its storage image (`access::read_write`), is
  `Gap::StorageElement`, and so is one whose function the consumer compiled, which has no
  variant, at a slot bound to a texture written through its alias. A function that chooses at run
  time between a slot's texture and an argument buffer's, and writes the choice or reads it there,
  reaches either by its resource ID, so a dispatch or draw with a texture written through its alias
  bound at that slot is refused, whichever texture the choice takes: `Error::Translation`, its
  cause `ArgumentBufferCause::StaticAndHeap`. `Gap::StorageElement` is also, with no slot, a
  dispatch whose kernel, or a draw whose vertex or fragment function, may reach a texture through
  its storage image beyond its slots (an argument buffer's `access::write` or `access::read_write`
  texture, a resource ID) after the compute or render encoder's `use_resource` declared a write of
  such a texture in its encoder: `StorageElementCase::SlotAlias` for one written through its
  alias, whose views no resource ID reaches. A write through a resource ID with no such
  declaration is dropped, an 8-bit sRGB texture's among them, and a storage read there answers
  zeros. Where the program declares nothing, or calls `useHeap:` alone, that write is outside
  documented Metal: Apple's page for `useHeap:` says it ignores a texture with render target or
  shader write usage, and that a write needs `useResource:usage:`. Where the texture is in a
  residency set of the command buffer or its queue, Metal documents the write: its article on
  residency sets says an allocation of such a set needs neither call. The runtime has no residency
  set and no other sign of the texture as it records or commits, so it drops that write too, with
  no refusal. Metal's feature set tables give residency sets to the Apple6 family and later alone.
  Trigger: a guest whose device answers such a family.
- The storage alias's costs: each variant's compile at its first dispatch or draw; the
  conversion's, an `RGB9E5Float` write 45% slower than a store of the same words on an RTX 2080 (a
  kernel that only writes, so the encode is all of its work); and the mutable image's cost: on an
  RTX 3090, 4096x4096 RG16Unorm, 200 runs, one sequential pass: sampled reads +0.05% and texel loads
  +0.8% at the median, inside the runs' spread; not measured on other cards. A `BGRA8Unorm`
  texture's on a device that aliases it (one whose
  `B8G8R8A8_UNORM` lacks the storage write without a format) is unmeasured, no such card in
  the lab. A texture written through its alias holds one of the 4,096 runs of level elements while
  it lives, so a dispatch or draw that binds one more when every run is held is
  `Limit::LevelElements`.
- Intel's Windows driver 101.2145 on the UHD Graphics 630 makes no such extended image for an
  8-bit sRGB texture made for shader writes. Its image format query for `R8G8B8A8_SRGB`, optimal
  tiling, `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`, a format
  list of that format and `R8G8B8A8_UNORM`, and the plain image's usage with the storage usage
  answers no. So such a texture has no storage alias there, and a dispatch whose kernel writes
  it at a slot is `Gap::StorageElement` (`StorageElementCase::Absent`). This was read from the
  runtime's test that asserts the image is extended exactly where that query takes it (it passed
  there) and from the conformance case `srgb-storage-writes`, not probed apart: whether that query
  takes the image without the plain image's resolve attachment usage was not asked. Its driver
  101.2140 makes none for a `BGR10A2Unorm` texture made for shader writes either (an image of
  `A2R10G10B10_UNORM_PACK32`, which it does not store, that lists `A2B10G10R10_UNORM_PACK32`), read
  from the runtime's device tests of storage aliases: a write of such a texture there is the same
  refusal.
- A texture whose storage element the device cannot read without a format (its format lacks
  `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`, which a device without
  `shaderStorageImageReadWithoutFormat` answers per format: on ANV before Gfx12.5, `BGRA8Unorm`,
  `BGR10A2Unorm` and `RG11B10Float` among others) is written as any other. A draw or dispatch
  whose function reads it at a slot through its storage image (`access::read_write`) is
  `Gap::StorageElement`. Such a format is outside Metal's read-write tiers, whose reads Metal's
  documentation defines. Metal on Apple silicon runs such a texture all the same: a `BGRA8Unorm`
  texture read and written through `access::read_write` reads and stores each texel right, with
  Metal's API validation and shader validation silent, though its read-write tiers do not list the
  format. A read of one through an argument buffer or a resource ID is not refused,
  as no declaration tells it from a sample: it reads the texture's storage element without a
  format, outside Vulkan's valid usage (`VUID-vkCmdDispatch-OpTypeImage-07028`), and Vulkan does
  not define what that read returns.
- Intel's Windows driver 101.2145 on the UHD Graphics 630 lists
  `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT` for `B8G8R8A8_UNORM` while its
  `shaderStorageImageReadWithoutFormat` is false, so a `BGRA8Unorm` texture's storage element is
  read without a format there, at a slot through `access::read_write` and through an argument
  buffer. Those reads differed from Metal's in 256 and 1,024 elements of the conformance cases
  `read-write-tier-held` and `read-write-tier-round-trip-float` (the largest difference,
  1055846127, is what a read of zero gives against a Metal answer of 0.46667), read from that run
  and not reproduced outside the runtime. `BGRA8Unorm` is outside Metal's read-write tiers, so
  documented Metal defines no answer for that read; no Vulkan query tells the driver's answer apart,
  and the runtime follows the per-format bit on every device.
- A texture buffer's storage texel buffer is declared without a format too, but at a slot a
  texture atomic updates and for a texture atomic through an argument buffer (`R32ui` or `R32i`),
  and where the texture buffer is held as words (`R32ui`, which asks neither bit below), and its
  answers are its format's buffer features, of which Vulkan requires neither
  `VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT` nor the read bit, whatever the device's
  features and the format. A draw or dispatch whose function writes it at a slot declared
  without a format where they lack the write bit, or reads it there through `access::read_write`
  where they lack the read bit, is `Gap::StorageElement`
  (`VUID-vkCmdDispatch-OpTypeImage-07029`, `-07030`), whatever its format; so is, with no slot,
  one that may reach it beyond its slots after `use_resource` declared a write of it where they
  lack the write bit. The slot's declaration without a format is made on every device, whatever
  its formats' buffer features: the floor's Vulkan 1.3 enables the SPIR-V capabilities
  `StorageImageReadWithoutFormat` and `StorageImageWriteWithoutFormat` whatever
  `shaderStorageImageReadWithoutFormat` answers, so a state over such a function is made, and the
  refusal is the draw's or dispatch's, per texture buffer it binds. A nil texture at the slot
  reads a texel-buffer element no object owns, a null descriptor (the floor's `nullDescriptor`),
  which is no view and asks no format's bit. A write through an argument buffer or a resource ID with no
  such declaration is outside documented Metal, but for a texture buffer in a residency set (above),
  and is not refused: where they lack the write bit
  it writes the texture buffer's storage element without a format, outside Vulkan's valid usage
  (`VUID-vkCmdDispatch-OpTypeImage-07029`), as such a read is (`-07030`), and Vulkan does not
  define what it does. The UHD Graphics 630's Windows
  driver (101.2145) answers neither bit for any format: there it holds every format with a word
  layout as words, which a function writes and reads through `access::read_write` at a slot
  through the words (the device test `texture_buffer_words`'
  `every_device_reads_and_writes_texture_buffers_of_formats_held_as_words`), and a texture buffer
  of a format without one (those Vulkan requires as a storage texel buffer) that a function writes
  or reads through `access::read_write` is refused at that draw or dispatch, but at a slot a
  texture atomic updates, and one it reads through `access::read` runs. On any device whose
  buffer features lack `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT` for a format without
  a word layout, a read of a texture buffer of that format through `access::read_write` at a slot
  is refused at the draw or dispatch alike. A format with a word layout whose own view lacks that
  bit is held as words for a texture buffer made both to be read and to be written (below), so
  its read through `access::read_write` runs; one made to be read or written alone, which Metal
  does not let a function reach through `access::read_write`, keeps its own view and that refusal.
  No further form is built for these; that changes on a second device
  above the floor whose formats lack those buffer features, or on a guest's walk that meets the
  refusal on any device.
- ANV on an Intel Iris Xe Graphics (RPL-P) serves `BGRA8Unorm`, `B5G6R5Unorm`, `BGR5A1Unorm` and
  `BGR10A2Unorm` in their own views' buffer features as a uniform texel buffer, a storage texel
  buffer and `VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT`, but lacks
  `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT` for them, and its committed profile
  (`intel-irisxe-rplp-anv`) answers the same for `RG11B10Float`, `RGB10A2Unorm` and `RGB10A2Uint`,
  as do `intel-irisxe-anv` and `intel-uhd770-rpls-anv` for all seven. There a texture buffer of one
  of the seven made both to be read and to be written (or with unknown usage) is held as words,
  which a function reads through `access::read_write` at a slot with no format's bit, and one made
  to be read or written alone keeps its own view (`metal::format::texel_buffer_form` of its format
  and usage). A texture buffer made to be read and written pays the words' cost on every access,
  read and write alike: on that Iris Xe (ANV, Mesa 26.2.6) the harness rows
  `texel_buffer_bgra8_read` and `texel_buffer_b5g6r5_read` take a GPU p50 of 11857.1 us and 12133.8
  us as words against 9007.0 us and 9215.2 us as their own views, 31.6% and 31.7% more (the median
  of 8 rounds of 500 runs each, the two forms' builds alternating, the own views' build against
  itself within 0.1%).
- An upload into a 32-bit float depth (`Depth32Float`, or the depth of `Depth32Float_Stencil8`)
  by `replace_region` or a blit's `copy_from_buffer` is the device's copy into
  the depth aspect, on every device, under the static note `PrecisionNote::RestrictedDepthUpload`
  (`Texture::FLOAT_DEPTH_UPLOAD_NOTE`). A value within `[0, 1]` is copied exactly, except a
  denormal or `-0.0`, which a device may store as `+0.0`. A value outside `[0, 1]`, which Metal
  keeps bit for bit, is the device's own, and so is every read, sample, comparison and copy of it:
  the runtime enables `VK_EXT_depth_range_unrestricted` on no device and reads no uploaded value.
  docs/API.md, section 9, has the measured answers.
- Their bytes are not copied (`Gap::TextureBytes`, its `TextureBytesCause` naming why) for a
  format of depth and stencil both in a copy of both (`replace_region`, `get_bytes`, a blit's
  copy without a plane option), for the depth of `Depth24Unorm_Stencil8` held in a 24-bit depth,
  and for a multisample texture by `replace_region` or `get_bytes`; what a blit's copy of a
  multisample texture refuses is in the known gaps of blit encoders.
- `Device::pixel_format_info` answers as an Apple M3 Max under macOS 27.0.1, not yet re-taken on
  27.3 (the known gaps of the macOS release), which describes none of the values from 630 to 645
  (`BGRA10Unorm`, its packed, sRGB, PQ and HLG forms, `R10UintX6`, `RG10UintX12` and the rest); an
  Apple M4 under 27.0.1 describes them.
- On a device with unified memory, a texture in a Shared heap is placed only where the device's
  optimal image of it takes the Shared memory type with no allocation of its own; elsewhere its
  placement is `Gap::HeapTexture`, which the consumer counts. lavapipe, the Radeon 780M and the
  Iris Xe (Mesa 26.2.6) take it. A device without unified memory makes it as an image of its own
  (below), whether or not its images take the Shared type.
- On a device without unified memory, a Shared heap's texture is an image of its own in device
  memory, and its range in the heap is left unused, where a Mac whose Metal makes Shared heap
  textures has unified memory and the heap's memory is the textures'. So the device memory a
  program's Shared heaps' textures take is the sum of their images' sizes, on top of the heaps'
  blocks, which are system memory the consumer took: their bytes are held twice, once unused.
  Where device memory runs out, such an image spills as any texture's does (a Private allocation's
  rule, above): it takes the next memory type the image allows, in the device's order, and its
  make fails out of device memory only once each of those types is out too, where Metal's
  placement in a heap whose memory it already holds takes no memory. A kernel samples such a
  texture as fast as one in a Private heap (measured on an RX 7900 XTX under RADV, Mesa 26.2.6, and
  an RTX 3090 under NVIDIA 620.70.06). On an integrated device the texture stays in its heap.
- A heap texture whose bytes another resource of its heap wrote moves out of
  `VK_IMAGE_LAYOUT_UNDEFINED` before its next use that writes it (`Metrics::heap_moves`), as
  Vulkan's memory aliasing asks: "each of those image subresources must have its layout
  transitioned from `VK_IMAGE_LAYOUT_UNDEFINED` to a valid layout before it is used"; a texture
  placed over another's bytes moves out of it at its first use, read or write. What remains: a
  read of such a texture before its next write takes no move, but for its first use; a write rt
  cannot name, through a resource ID or an address outside the encoder's slots and `use_resource`
  declarations, leaves no texture stale, nor does a write through a texture over a heap's buffer in
  an image of its own, whose copy back writes the bytes (through one in place it counts as a write
  of the buffer); a first use rt cannot name (no slot, `use_resource` or `use_heap` reaches the
  texture) does not move a texture placed over another's bytes; a declared write (`use_resource`
  with a usage that writes) counts as a write of the whole resource; a move is of the whole image,
  so where an alias's write met only part of it, the move takes the rest too; and a draw's first
  use of a
  texture placed over another's bytes, or its write of a texture that nothing earlier in its
  command buffer wrote, nor an alias of it, is checked where the pass's part of the command buffer
  starts, so its move may go ahead of a read of an alias there. A move from undefined may write
  the texture's memory, as AMDVLK's does on a Radeon 780M (RADV's and ANV's left an alias's texels
  as written), so an older texture's bytes may change where a newer texture placed over them is
  read before it is ever written, and where the older one is read through a heap declaration
  (`use_heap`, which moves the heap's unmoved textures ahead of its segment, but for one whose
  bytes another resource wrote since it was placed) after the newer one was made and before that
  one is written.
- A heap buffer's write over bytes that a texture was written in takes a barrier that reaches every
  write of memory, in place of the one between dispatches, which reaches a shader's writes and is
  what Vulkan asks there. On the Iris Xe of RPL-P (ANV, Mesa 26.2.6) a shader's writes to a
  compressed image stay in the GPU's caches past that one, and may be written back over what the
  buffer's write left: a 64 by 64 `RGBA32Float` texture written and then a buffer over it, in one
  encoder, left the buffer with the texture's lines in every run. Two dispatches of a serial encoder
  owe a barrier there already, so none is added; where a blit wrote the texture, the first dispatch
  that writes the buffer takes one more. The form is the same on every device, as no query tells one
  that needs it. Within a pass, a draw that writes such a buffer after a draw that wrote the texture
  interrupts the rendering for it. A write rt cannot name, through a resource ID or an address
  outside the encoder's slots and `use_resource` declarations, takes the barrier between dispatches
  alone, so on that device such a buffer may lose bytes to a texture written before it in the same
  segment.
- A heap buffer's use that may write it (a bound slot its kernel or draw does not read only, or a
  declared write) makes every heap texture over its bytes stale, though the use wrote other bytes
  or none: that texture's next write moves its whole image from undefined, so on a device whose
  move resets an image, what the texture held where that write does not reach is lost.
- A texture's memory is device-local; where the device has none left, the call fails
  (`Error::Vulkan`).
- A texture over a buffer other than 2D of one level, sample and slice is not made
  (`Gap::TextureOverBuffer`). A tiled texture is made of any number of levels (Textures).
- A tiled texture's levels past the first of an integer format are the bottom-right texel of
  each 2x2 of the level above, the device's nearest blit from a source region a texel in, whose
  every sample lies strictly inside that texel, within the rounding errors Vulkan allows a blit's
  coordinates; and of `RGB9E5Float`
  zero on every device, decided by the format alone (one form, whichever blits the device
  offers); both under `Buffer::TILED_LEVELS_NOTE`, where Metal's differ between its GPUs (the conformance
  crate's probe `linear_texture_pitches.m`, group `tiledint`, `RGBA8Uint`, `R32Uint` and
  `RGB9E5Float` of two and three levels, macOS 26.7.1): an AMD Radeon Pro 5300M makes an integer
  format's each texel the bottom-right one of its 2x2 and leaves `RGB9E5Float`'s zero; an Intel
  UHD Graphics 630 makes an integer format's the 2x2's mean, rounded half up, and `RGB9E5Float`'s
  texels that are neither zero nor within a unit of the last mantissa place of the mean. A guest
  that reads such a level reads the 5300M's answer, not the UHD 630's. The last column or row of
  a level of odd size, which no 2x2 holds, is no Mac's measured answer (the probe's sizes were
  even down to its last level).
  An integer format whose blits the device's format query does not offer is `Gap::MipmapFilter`.
- `Texture::get_bytes` of a tiled texture's level past the first returns the level's contents,
  where Metal's `getBytes:` returns bytes of the buffer, not the level's contents (the conformance
  crate's probe `linear_texture_pitches.m`, group `tiledlevels`, on an AMD Radeon Pro 5300M and an
  Intel UHD Graphics 630). Where in the buffer Metal reads them is not measured.
- A tiled texture over a Shared buffer placed in a heap is made as over any other Shared buffer,
  and takes the fill it owes in a command buffer that names it: a slot, a blit, a render pass or
  `use_resource`. `use_heap` of its heap names none of the heap's tiled textures, so a use that
  reaches one only through that declaration (an argument buffer, with no slot or `use_resource`
  of it) takes no fill. Noting a heap's tiled textures at `use_heap` is not built; Metal's answer
  for such a use is not measured.
- A texture over a buffer placed in a heap, in an image of its own, takes its copies in a command
  buffer that names it: a slot, a blit, a render pass or `use_resource`. `use_heap` of its heap names
  none of them, so a function that reaches such a texture through an argument buffer with that
  declaration alone reads the texels of its last copy, or undefined ones before the first.
- A texture over a buffer that shaders write through a view of another format the device stores,
  whose own format it does not store (`PixelFormatView` with `ShaderWrite`, or an 8-bit sRGB
  texture with `ShaderWrite` through its unorm sibling), is copied between the buffer and an image
  of its own where the device's linear image query makes the plain linear image but not the one
  extended for that view's storage (`VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`, for the buffer's import
  handle where it has one), or the view format's linear tiling lacks the storage its optimal tiling
  has: `OverCause::ViewStorage`. In place, plain, the
  write through the view would have no storage element and would not land; the copy's optimal
  image is extended, and the write lands. `Buffer::new_texture_in_place` refuses such a texture
  (`Refusal::TextureNotInPlace`, `ViewStorage`), and `Buffer::texture_copy_cause` and
  `Device::texture_copy_cause` answer the same. No card the runtime's tests ran on answers so for a 2 by 2 `RGBA8Unorm_sRGB` texture
  written through its `RGBA8Unorm` view, of `PixelFormatView` usage or not: the RTX 3090 and the
  RTX 2080 (NVIDIA 620.70.06), the RX 7900 XTX, the RX 550 and the Radeon 780M, Phoenix and Hawk
  Point (RADV, Mesa 26.2.6), the Iris Xe (ANV, Mesa 26.2.6) and lavapipe (Mesa 26.2.6) make its extended linear image
  over a Shared block of the runtime's, the integrated and CPU devices over host memory's import
  too, and the Iris Xe and lavapipe over a dma-buf's import too, which the RX 550 and the 780M copy
  for `DmaBuf` whether or not the image is extended, as the RX 7900 XTX does, and on which NVIDIA's driver takes no memory
  type for a udmabuf. The runtime's tests reach the copy through a stand-in for such a query.
- A texture over a buffer whose pitch, place, memory type or format features the device's
  linear image does not meet is copied between the buffer and an image of its own: the copies
  Metal does not make, counted (`Metrics::over_copies`). A program that rounds its pitch past the
  device's own (`Device::minimum_linear_texture_alignment`), or offsets its texture off the
  image's memory alignment, takes them: NVIDIA lays a linear image's rows at the row
  rounded to 128 bytes, AMD to 256, so a pitch rounded to 256 is copied on NVIDIA; the Iris Xe
  lays them at the row itself (the answer is the texel's bytes), so a pitch rounded past the row
  is copied there. An image at any pitch in place takes an explicit `DRM_FORMAT_MOD_LINEAR` layout
  over exportable memory, which the Iris Xe's driver (ANV, Mesa 26.2.6) maps uncached: the CPU's
  loads of 3800 by 2160 `RGBA8Unorm` texels took 146.4 ms there against 6.1 ms from Shared memory,
  so the runtime does not build it. In a recorded play of a compute workload on the RTX 5080 Laptop, 80 textures of
  2448x3264 RGBA8 at 9,984 bytes a row, against the device's linear row of 9,856, took 206 copies
  of 3,835,938,720 bytes in three frames, 95.2% of the play's pitch-copy bytes; their cost on those
  frames was not resolved: the means read 0.9% more GPU busy time and 2.2% more wall time, with
  the two pairs of opposite sign. In a recorded play of a compute benchmark on the Radeon 780M, with
  the no-copy buffers the program may own imported as udmabufs over a memfd, the copies of textures
  over those imports cost each workload this share of its timed GPU time, against the same play over
  the runtime's own Shared memory: the leading uploads' own GPU time exactly, and the copies inside
  a command buffer at most the time those command buffers lose against the other play. A background
  blur: 600 copies of 4,976,640,000 bytes, at most 1.94% of 5.238 s. An image workload: 240 copies
  of 11,955,164,160 bytes, 2.99% exactly and at most 6.94% of 5.044 s. A second image workload: 60
  copies of 3,150,950,400 bytes, at most 2.68% of 5.294 s. A path tracer: 83 copies of 174,063,616
  bytes, at most 2.23% of 5.221 s. The benchmark's other workloads took none. A render target over a
  buffer is copied on NVIDIA, whose linear tiling does not take it in place. So is a render target
  over a buffer that renders through a view of its word (above) on a device whose linear tiling of
  the word's format lacks `VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT`, whether or not that tiling
  states `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV`: its image lists the word's format
  for its attachment views, and a view of a linear image has its own format's linear tiling's
  features (`LinearFeatures`). A render target whose advertised subresource or required backing
  ends past its own rows or its buffer is copied too. For example, llvmpipe (lavapipe)
  advertises a linear image's height rounded up to 4 rows and stores whole blocks of 4 by 4 texels,
  so a render target over a buffer whose height is not a multiple of 4 is copied there. So is one
  that ends at its buffer's last texel with a pitch wider than its row, on the devices we measured
  but the Iris Xe: their subresource ends at the last row's pitch. So is one on a UHD Graphics 630
  under Intel's driver for Windows whose rows end inside a 4 KiB page: that driver asks for memory in
  whole pages, though the 180 images we asked about all end at their rows' end. A 1920 by 1080
  `BGRA8Unorm` target fits there and a 600 by 600 one does not. The required memory counts all the
  same, since a clear on a Mali-G925 was reported to write four bytes past the advertised
  subresource, and no Vulkan query tells a driver's rounding from bytes it writes. In the replay
  streams we counted, every render target over a buffer starts at its buffer's first byte and its
  rows end at the buffer's end.
- A program whose pitch the device's linear image does not take has its textures over a buffer
  copied (`OverCause::Pitch`) at every use the rows (Textures) do
  not serve. RADV lays a linear image's rows on GFX9 to GFX11 GPUs at a multiple of 256 bytes
  (Mesa's `ac_surface.c`, the linear pitch's alignment of 256 bytes in elements, and
  `radv_image.c`'s explicit layouts), so `Device::minimum_linear_texture_alignment` answers 256
  on the Radeon 780M for `A8Unorm`, `RG8Unorm`, `BGRA8Unorm`, `RGBA8Unorm` and `RGBA16Float`,
  and a program that pads its rows to less copies there. It is the driver's documented layout, not
  a driver bug. What keeps the copy:
  - a use that samples, gathers or compares, a draw's use of any kind, and a texture a dispatch
    reaches both at a slot that takes the rows and through its image (Textures): the rows are
    built for kernels' slots alone, and a render pipeline's functions are not lowered for them;
  - a read over a Shared buffer in host memory on a device without unified memory, where the
    texel-buffer read of host memory measured slower than the copy and the image read;
  - on a device that gives a Managed buffer a device copy (one without unified memory), a slot
    that writes a texture over it keeps the copy. The texture's image takes its copies in only at
    Metal's Managed events (below), so after a write as rows, a later command of the same command
    buffer that uses the image would read its older texels; a copy in inside the command buffer
    is not built. A slot that reads it takes the rows and reads the device copy, so its command
    buffer takes no copy in of the image for it;
  - on such a device, each `did_modify_range` capture copies in every texture over the ranges it
    names, those kernels reach as rows included (`Metrics::over_copies_captured`), as the capture
    cannot tell whether a later command buffer uses the image. A capture that leaves the copy in to the first command buffer
    after it that uses the image is not built;
  - a texture a function reaches through a handle (an argument buffer, declared through
    `use_resource`): a handle reads its image, with its copies, whatever the kernel's slots take.
- A command buffer that wrote such a texture over a Managed buffer's device copy and is
  never committed leaves the texture's entry with the buffer until the buffer is released.
- A `replace_region` on a Managed texture made after a commit and before the GPU reaches that
  command buffer's upload is seen by it; Metal on a two-copy GPU sees it only until the command
  buffer is scheduled.
- Texture views that change what the replay streams' views keep are not built
  (`Gap::TextureView`, naming the kind): another pixel format the texture's image does not list,
  another texture type than the casts built above, and a
  cube view of a 2D array whose image is not cube-compatible (`TextureViewKind::CubeOfArray`): a
  square 2D array of six slices or more is made cube-compatible where the device's image format
  query takes the flag for its format and usage, and its cube views of six slices and cube array
  views of a multiple of six are built; a non-square array's image is not. A view of a pixel
  format Metal does not
  view the texture as is `Refusal::TextureViewFormat`.
- A texture made without `ShaderRead` usage has a null sampled element, or no index at all, but for
  the colour render targets above (Textures): a depth or stencil texture, a multisample or
  memoryless one, one held in another format than its own but an extended-range one of those above
  (`A8Unorm` held as red, `ARGB8Unorm`), an `RGB10A8_2P_XR10` target with a swizzle or, on a
  device with neither the attachment feedback loop nor input attachments of `R8_UNORM`, any (no
  such device is known), one that is no render target, and a render target whose image the device does not make with the
  sampled usage. A function that reads it through an argument buffer or a resource ID reads zeros
  and nothing refuses it, where plain Metal reads its texels. A slot that reads one is refused
  (`Refusal::TextureUsageAtSlot`). `Metrics::unread_texture_declarations` counts the
  `use_resource` calls that declare such a read; a read no call declares is not seen.
- On a device with the attachment feedback loop and without unified image layouts (the RX 550 and
  the Iris Xe), whose colour targets are at home in the attachment layout, a colour render target
  made without `ShaderRead` usage that lies in a heap where another resource's bytes meet its, in an
  image of its own over a buffer or over an import, or is tiled, reads so too, as other uses of its
  bytes may come between an encoder's commands. Of any other, a function that reads it through a resource ID no `use_resource` of the
  encoder declares, or through a `use_heap`, finds the image in the attachment layout where its
  element names the shader-read-only one, which Vulkan leaves undefined; Metal asks for the
  declaration too.
- On every device, an extended-range render target made without `ShaderRead` usage that a function
  reads through a resource ID with no `use_resource` declaring a read of it may run a content
  without the map of its codes, which reads the device's texel of them: colours off Metal's scale
  and, of `RGB10A8_2P_XR10`, alpha 1. A `use_heap` declares no read, and neither does a residency
  set, which alone makes a layer's drawables resident. Metal's documentation asks for `ShaderRead`
  usage of every texture a shader reads, and one made with it needs no declaration for the map: but
  every function that may reach a texture through a handle then runs the longer content while it
  lives, which a target made without it costs no program that never reads one.
- A swizzle reaches a texture's sampled element alone, as Apple defines it for reads and
  samples. A swizzled texture, or a view made with a swizzle or of a swizzled texture, has a
  storage element and attachment views that map each channel to itself, as Vulkan requires of
  a storage image and an attachment: a write and a render pass store the texels unswizzled.
  A draw or dispatch whose function declares `access::read_write` at a slot it reads, bound to
  such a texture, is `Gap::SwizzledReadWrite`, found when the pipeline state or a binding
  changes: its read would answer the texel unswizzled, where Metal reads it through the swizzle. A texture's
  own descriptor takes a swizzle without shader-write usage (`Refusal::TextureSwizzleWithWrites`;
  texture buffers also refuse render-target usage with a swizzle). A render pass stores a swizzled
  render target unswizzled; in-place input-attachment and tile-image reads use identity attachment
  views, while feedback-loop and shadow `[[color(n)]]` attachment fetches use set 1's optional
  fetch tail (Set 1 and index grants) when the swizzle changes the format's read (reusing the
  second element when it does not). A view's descriptor reports
  its base texture's usage, which is what the view may be used with, so a draw into such a view
  and a kernel's write through it run, where Metal reports only `ShaderRead` and
  `PixelFormatView` of a base of those, `ShaderWrite` and `RenderTarget`, for a view made with a
  swizzle other than the identity and for every view of such a view (M3 Max, macOS 27.0.1,
  `metal2vulkan-conformance/probes/swizzled_view_stores.m`).
- A kernel, a vertex function or a fragment function samples a 1D or 2D texture slot through a
  bicubic constexpr sampler, at normalized or at pixel coordinates, by the arm its slot's pushed
  word selects, which the runtime writes from the bound texture's format and swizzle
  (`metal2vulkan::metal::format::bicubic_texels_word`), the same word for a dispatch and for a draw.
  A dispatch or a draw whose slot holds a texture of a format with no such word (a compressed, YUV,
  stencil, integer or extended-range format, or one of 8-bit sRGB codes such as `RGBA8Unorm_sRGB`,
  whose taps Metal filters decoded) is `Gap::BicubicTexels`, naming the slot and the format, found
  when the pipeline state or a binding changes: each such format's arm is built when a guest binds
  one. Only a render state whose functions sample through a bicubic sampler lists a slot to
  check and fill; a draw of any other state does neither. Basis: this is NOT documented Metal. The
  MSL spec lists only nearest and linear filters, and 'bicubic' appears nowhere in the spec or the
  feature-set tables. It is built because a guest already uses the bicubic constexpr sampler in
  kernels, which is why the kernel half exists. Filling the field for a draw completes that one form
  and adds none.
- An opaque-black border sampled through a view whose component mapping is not the identity (a
  swizzle, or the mapping a pixel format takes: `A8Unorm` is held in `R8_UNORM` read through
  `(0, 0, 0, r)` on every device, as rt uses Vulkan 1.3 and takes no format of
  `VK_KHR_maintenance5`, so `A8_UNORM` is not used; where device creation enables
  `VK_KHR_maintenance5`, that changes nothing here) is the device's answer on a device that
  does not report `borderColorSwizzleFromImage`
  (`VkPhysicalDeviceBorderColorSwizzleFeaturesEXT`, `VK_EXT_border_color_swizzle`): Vulkan leaves
  that texel undefined, and the NVIDIA driver reads `(0, 0, 0, 1)` through such a view, where
  Metal reads the border through the swizzle. A sampler in the arrays meets every view, so no
  sampler's create info names a view's mapping, and no exact form exists on such a device. The
  sampler state carries the static note `PrecisionNote::SwizzledOpaqueBlackBorder`
  (`SamplerState::precision_note`), on every device (Sampler states); so does a pipeline whose
  function samples through a constexpr sampler of such a border, among its `precision_notes`.
- A drawable's texture (see "Presenting") has no view of another pixel format
  (`Gap::TextureView`), and a draw that reads it as an attachment of its own pass is `Gap::Draw`
  of `AttachmentRead` (`ImageWithoutReads`): the swapchain's image lists no other format and has
  no feedback usage.
- A texture of Metal's 4:2:2 chroma-pair formats, `GBGR422` and `BGRG422`, is held as its bytes,
  an `R8G8_UNORM` image at its full width, since Vulkan's 4:2:2 formats (`G8B8G8R8_422_UNORM`,
  `B8G8R8G8_422_UNORM`) are viewed only through a sampler Y′CbCr conversion, whose chroma
  reconstruction is the implementation's. Only a function lowered for the texture reads its texels
  as Metal's (`LoweringInputs::chroma_pairs`, `LoweringInputs::chroma_handles`): a draw or
  dispatch that binds one at a texture slot its functions read, or that runs a function that may
  reach a `float` colour texture through a handle while one lives on the device
  (`Gauges::chroma_textures`), runs the state's content lowered for it. That content is made at
  the first such draw or dispatch, a translation and its pipelines' compiles on the encoding thread
  (`Metrics::chroma_contents`, within `Metrics::translations_at_encode`), kept in the device's map
  of contents, and run by every such draw or dispatch (`Metrics::chroma_launches`); a state never
  used with such a texture makes none, and its own module is the one it was. The content's make
  is the translator's bounded lowering, as a state's is; on an RTX 3090 it took 4.7 ms.
- The first draw or dispatch that binds a 4:2:2 texture at a state's slot makes that state's
  content and waits for it, where Metal makes none. On a Radeon 780M (RADV, Mesa 26.2.6), with the
  driver's shader cache empty and then warm, a fragment content that decodes 40 sample sites in
  line took 251 to 256 ms cold and 0.4 ms warm to create, after a 94 to 97 ms translation, where
  the state's own pipeline took 78 to 83 ms cold; one sample site took 4.0 ms cold and 0.1 ms
  warm. A camera preview's first open on that card, with the driver's shader cache empty, held
  its frames for about a second (989 ms at the 99th percentile): its content, whose fragment
  decodes 41 sample sites in line, took 111 ms to translate and its pipeline 870 ms to create. A
  second open in the same session waited for nothing, as the device keeps the content.
- The content's read inside the texture, nearest sample and gather are Metal's values exactly; a
  read outside it is the accepted difference docs/API.md section 10 lists. A
  decoded texel reads its own pair and the pair beside it, four fetches, and the two taps of a
  footprint row share six, so a linear sample or a gather reads twelve texels where the device's
  own access reads four, and a bicubic sample sixty-four. A sample through a constexpr sampler
  holds its filter's decode alone; through any other sampler it holds the linear and the nearest
  decode behind a branch on the sampler's filter, sixteen fetches. A linear sample through such a
  sampler at each texel of a 1920 by 1080 frame took about 91 µs of an RTX 3090's time, 1.12 times
  the 81 µs of the same kernel over an `RGBA8Unorm` texture of that size. Every tap is clamped to
  the edge, whatever the sampler's address modes: Metal's `MTLPixelFormat.h` says of both formats
  "When sampling, ClampToEdge is the only usable wrap mode". In a content lowered for handles,
  each read, sample and gather through a handle tests whether its texture is such a texture; a
  state whose functions reach textures through handles makes that content at its first draw or
  dispatch while one lives on the device; in a consumer's session in which a camera preview opened,
  0 such makes were seen. A linear or bicubic sample carries
  `PrecisionNote::BicubicFilterArithmetic`, which the texture states as its static note
  (`Texture::precision_note`). Shader-write and render-target usage, a swizzle, and a function
  compiled outside the runtime that would read such a texture are `Gap::ChromaPairsUse`; a type
  other than 2D, an odd width, more than one level and a view are `Refusal::ChromaPairs`, as Metal
  refuses them. A copy between a buffer and such a texture of more than one row whose buffer rows
  lie closer together than the region's rows are long, which Metal takes, is `Gap::ChromaPairsUse`
  of `CloseRows`: one Vulkan copy region takes no row stride below its width, and one region a
  row, each at its row's own buffer offset, would build it with no extra copy.
- A texture of a two-plane YCbCr format held as its planes (`Buffer::new_ycbcr_texture`:
  `YCBCR10_420_2P`, `RGB10_420_2P`, `YCBCR8_420_2P`, `RGB8_420_2P`, `RGB8_444_2P` and
  `YCBCR8_444_2P`) is two images over its surface's bytes. Its luma plane is at its index's
  element of set 1 and its chroma plane at the same element of set 2. Each is the image
  `Buffer::new_texture` makes of the plane's own format
  (`R16Unorm` and `RG16Unorm`, or `R8Unorm` and `RG8Unorm`) at the plane's start and pitch: in place
  where the device's linear image lies there, and otherwise that plane's counted copy
  (`Metrics::over_copies`, of its cause). Only a function lowered for the texture reads its texels
  as Metal's (`LoweringInputs::two_plane_slots`, `two_plane_handles`, made as the set 2 paragraph
  above says): a read inside the texture, a pixel fetch and a nearest sample are Metal's texel
  exactly, under each format's own addressing (a read outside it, docs/API.md section 10); a linear
  sample is the device's sample of each plane converted or taken as it is, under `PrecisionNote::PlaneSampleConversion`; a gather is Metal's texel at each of its
  footprint's four texels, exactly; a bicubic sample is refused (`Feature::TwoPlaneBicubic`), as is,
  by `Gap::YCbCrPlanes`, a device whose limits hold no set 2, a swizzle and a view. A copy of its
  bytes (`Texture::get_bytes`, `Texture::replace_region`, a blit copy) is `Gap::TextureBytes`. The
  texture is made of any usage and answers it, as Metal's is (the conformance cases
  `two-plane-usage-*`: `RGB8_420_2P` and `YCBCR8_420_2P` over a `420f` surface, made for shader
  read, write and render target, for write and render target, for render target alone and for
  write alone, an Apple M3 Max, macOS 27.0.1). Its planes hold no storage element, so a shader
  write through a slot is `Gap::StorageElement` at its dispatch. Metal's API validation stops that
  dispatch ("Non-writeable texture format"), but plain Metal runs it, completes the command buffer
  and leaves the texels as they were, where the runtime returns the error at the dispatch. An
  `RGB8_420_2P` or `RGB10_420_2P` texture of an odd width or height is refused at its making where
  its usage has render target or is Metal's unknown usage (`Refusal::YCbCrTargetExtent`), as Metal
  makes neither and makes it for shader read alone (the conformance cases
  `ycbcr-plane-targets-odd-makes` and `ycbcr-plane-targets-odd-makes-codes10`, an Apple M3 Max,
  macOS 27.0.1).
- A render pass into an `RGB10_420_2P` texture is refused at its start
  (`YCbCrPlanesGap::RenderTarget`), its store not built. Metal makes such a texture of an even size
  with render-target usage, and what a pass stores into one is not recorded. Its reads, samples and gathers are built: red, green and blue are Cr, Y and Cb, each the high ten
  bits of its 16-bit word over 1023, alpha 1, whatever the surface's range and matrix (the
  conformance cases `ycbcr-ten-bit-codes-*`, every luma code, the words' low six bits noise, an
  Apple M3 Max, macOS 27.0.1).
- A texture of `RGB8_444_2P` or `RGB8_420_2P` held as its planes, of render-target usage or
  Metal's unknown usage, renders through an image of floats of the runtime's: an
  `R16G16B16A16_SFLOAT` image of its size, 8 bytes a texel, whose `half`s hold the pass's values
  as Metal's tile holds them: the clear colour, a fragment function's output and a loaded texel
  each rounded to the nearest-even `half` before the device's conversion, which is then exact (a
  fragment function's rounding is its own instructions: `rt6_fill_rgba32float`, which writes a
  `float4`, compiled for the lavapipe profile into `RGB8_420_2P` is 191 instructions in its
  function and 267 in its module, where into `RGBA32Float`, which stores the output as written,
  it is 87 and 152), and a blend's result rounded into the `half` by the device's fixed-function
  blending, which Vulkan leaves to the device where Metal rounds to nearest even, made private at
  the first pass that attaches the texture and kept for the texture's life
  (`Gauges::ycbcr_float_images` and
  `Gauges::ycbcr_float_image_bytes`), its view at the texture's second element of set 1, which no
  consumer index takes. A pass that loads the texture first draws its planes' texels into the
  image, before its rendering (`Metrics::ycbcr_load_draws`): green from the luma plane, blue and
  red from the chroma plane, an `RGB8_420_2P` texture's chroma by the 9, 3, 3 and 1 filter of the
  four nearest pairs a read of the texture takes, at the plane's edges as at every texel. A pass
  that stores it, by an action other than `DontCare`, and begins its rendering draws the image into
  the planes at its end (`Metrics::ycbcr_store_draws`): one draw writes both planes of an
  `RGB8_444_2P` texture, and two write an `RGB8_420_2P` texture's, its luma plane and then its
  chroma plane at half size. Each luma code and each `RGB8_444_2P` code is the device's
  conversion of its `half`, clamped to `[0, 1]`, to its 8-bit code, either code nearest the value,
  which Vulkan leaves to the device where Metal rounds to nearest, 0.5, its one tie among the
  `half`s, to 128 (`PrecisionNote::DeviceColorConversion`). Each `RGB8_420_2P` chroma code is the
  mean of the codes of its 2 x 2 group's blues or reds, each clamped to `[0, 1]` and rounded to its
  code, the four codes' sum rounded half up, as Metal stores it: that rule alone, of nine, fits the
  64 means of the conformance case `ycbcr-plane-targets-420-sweep`. The store reaches the pass's area rounded up to 32
  pixels a side and clipped to the texture's own size, keeping the planes past it; where a smaller
  attachment cuts the pass's rendering short of that band, a `Clear` the pass stores first clears
  the band in the image, in a rendering of its own. A pass that never begins its rendering stores
  nothing, its image holding the texels it loaded, so both planes keep their codes. Metal stores
  the same codes in each render case of the conformance family `ycbcr-plane-targets-*` (an Apple
  M3 Max, macOS 27.0.1): a clear, a scissored draw over loaded codes, the clamp before the mean, a
  load's resample where a smaller attachment begins the rendering and no fragment runs, the
  32-pixel band of a pass that attachment cuts, for each format, and the surface untouched where no
  rendering begins. The
  image of floats, the load's draw, the store's draws (one for `RGB8_444_2P`, two for
  `RGB8_420_2P`) and the band's clear are copies Metal does not make. A draw's read of the
  planes inside the pass is refused (`Gap::Draw` of `AttachmentRead`, `StoredPlane`), and so is a
  pass into the texture once a texture made later took its index (`YCbCrPlanesGap::Displaced`).
- A texture of `YCBCR8_420_2P`, `YCBCR8_444_2P` or `YCBCR10_420_2P` held as its planes, of
  render-target usage or Metal's unknown usage, renders through an image of floats as a two-plane
  RGB texture does (above), its planes made for shader read and write, never as attachments. A
  pass that loads it draws each texel's colour into the image as a read of the texture gives it:
  the planes' codes converted by the texture's range and matrix to a step of 1/2048, which a
  `half` holds exactly, a 4:2:0 texel's chroma by the 9, 3, 3 and 1 filter
  (`Metrics::ycbcr_load_draws`). A pass that stores it, by an action other than `DontCare`, and
  begins its rendering ends with one dispatch of the runtime's store kernel
  (`Metrics::ycbcr_store_dispatches`), which reads the image and writes both planes through
  storage views of their own, out of every resource ID's reach, each plane at home in the general
  layout. A plane already in the counted copy for another cause is at home in the general layout
  too, and that layout's cost on its image is not measured. The kernel works each texel's codes by Metal's rule, in integers: each
  channel's `half` clamped to `[0, 1]` and taken to its step of 1/2048, each code a fixed-point
  row of the three steps rounded half up and clamped, a 4:2:0 chroma code the mean of its 2 x 2
  group's sums rounded half up, a 10-bit code the high ten bits of its word
  (`metal2vulkan::pipeline::OwnKernel::YCbCrStore`). It writes each code to its plane's
  normalized storage view as a `float`, the code over 255 or the word over 65535, which the
  device rounds to the plane's code, either code nearest the value times the format's largest
  code (`PrecisionNote::DeviceColorConversion`, which the pass carries). That rule, fitted to the conformance family
  `ycbcr-converted-targets` (33 cases over `420v`, `420f`, `444v`, `444f`, `x420` and `xf20`
  surfaces under BT.601, BT.709 and BT.2020: every step of each channel alone and of gray, the
  values a store clamps, random colours, and colours chosen where another table that fits the
  sweeps stores another code; an Apple M3 Max, macOS 27.0.1), stores every code Metal stored
  there; the device test `every_device_stores_metal_s_codes_of_a_converted_pass_into_its_planes`
  checks the codes each device it runs on stores against it, under each range and matrix, its full-range BT.601
  planes holding every 8-bit code of `YCBCR8_444_2P` and every 10-bit word of `YCBCR10_420_2P` in
  each channel. A pass whose load action is not
  `Load` stores the store's reach, the pass's area rounded up to 32 pixels a side and clipped to
  the texture's size, as the two-plane RGB formats' does. A pass that loads stores the box its
  draws' scissors cover, clipped to its area, a 4:2:0 chroma plane over that box rounded out to
  even and the luma past the box keeping its codes; a draw through an empty scissor or one past
  the area adds nothing, and a pass whose draws add nothing stores nothing (the device test
  `every_device_stores_a_loaded_converted_pass_inside_its_draws_box_alone`), where Metal stores
  whole 32 x 32 tiles (docs/API.md, accepted differences). A
  blend's result is the device's rounding into the `half`, which its pipeline notes
  (`PrecisionNote::DeviceColorConversion`). The image of floats, the load's draw and the store's
  dispatch are work Metal does not do. A pass into such a texture made for shader write alone, or
  into a 4:2:0 one of an odd width or height, which is made, is `Gap::YCbCrPlanes` of
  `RenderTarget` at the pass's start; Metal's answer to an odd 4:2:0 one is not recorded. On a
  device whose linear tiling of a plane's format lacks what the store's storage view asks of it
  that its optimal tiling has (the storage image, and its reads and writes without a format),
  a texture made with explicit `RenderTarget` usage takes the counted copy for that plane
  (`Metrics::over_copies`). Its store writes the optimal image and the submission copies the
  result back to the buffer. A plane that can be written in place stays in place. That copy is
  a known gap: a store drawn into the plane's linear image as a colour attachment, as the
  two-plane RGB formats' passes store, would need none, and is not built. It is reopened when a
  guest's device is seen to take the copy; on the RTX 3090, Iris Xe and Radeon 780M no plane's
  linear tiling lacks the storage. For unknown
  usage both planes omit storage so a sampled texture avoids a copy for a store it may never
  need. The device counts these textures (`Metrics::ycbcr_unstored_textures`) and refuses a
  pass into one with `Gap::YCbCrPlanes` of `LinearStorage` at the pass's start. The validation
  crate's rdna2, ARL and Pascal profiles (`amd-rdna2-apu-radv`, `intel-arl-anv`,
  `nvidia-pascal-linux`) are unaudited, as their records hold the storage image in each plane
  format's linear tiling but no `VkFormatProperties3`, which carries the reads and writes without a
  format.
- A texture of `RGB10A8_2P_XR10` over a `b3a8` surface's two planes (`Buffer::new_ycbcr_texture`)
  is the format's own image over the first plane, its colour words, and an `R8Unorm` texture over
  the second, its alpha bytes, whose view with its byte in every lane is the texture's element of
  set 2 where its usage has `ShaderRead`, and of a texture of `RenderTarget` usage alone where
  both planes are at home in a layout an element names (Textures): in place, and as copies on a
  device with unified image layouts, or without the attachment feedback loop, whose colour targets
  are input attachments at home in the general layout. As copies on another device it is null, and
  so is the element of its colour words. Each is the image `Buffer::new_texture` makes at its
  plane's start and pitch: in place
  where the device's linear image lies there, and otherwise that plane's counted copy
  (`Metrics::over_copies`, of its cause), an image of the runtime's that the submissions copy the
  surface's bytes into and back, copies Metal does not make. A pass renders both planes as two
  colour attachments. A device whose linear tiling renders neither `A2R10G10B10_UNORM_PACK32` nor
  `R8_UNORM` (NVIDIA's 620.70.06 on the RTX 2080 and the RTX 3090, which offers only
  `VK_NV_linear_color_attachment`'s linear rendering) copies both planes of a texture made with
  `RenderTarget` usage for `LinearFeatures`: the RTX 2080 counted 10 copies for an 8 x 8 texture
  that a kernel read, a pass cleared and a draw blended into, where the RX 7900 XTX lays both
  planes in place and copies nothing. A view in the same format shares the surface's two
  planes, including their copies where needed. A view in another format that shaders read or
  a pass renders is `Gap::TextureView` of `SecondPlane`. `ShaderWrite` usage is
  `Gap::TextureOverBuffer`.
- A two-plane surface whose rows are not at the device's linear pitch is copied: the 3840 x 2160
  `444f` surface of `YCBCR8_444_2P` a consumer's walk met, rows 4,096 and 8,192 bytes apart, is
  copied for `Pitch` on every device measured (llvmpipe, RX 7900 XTX, Radeon 780M, RX 550,
  RTX 3090, RTX 2080, Iris Xe, RTX 5080), whose linear images of those widths take rows of 3,840
  and 7,680 bytes; the walk met one such texture. The 1024 x 1024 `420f` surfaces of `RGB8_420_2P`
  (216 textures) and the 512 x 512 `444f` ones of `RGB8_444_2P` (39) it met lie in place on each of
  those devices.
- A null write ends every `vkUpdateDescriptorSets` call of set 1 or set 2 that leaves a view the
  last write of an image array: the sampled textures', the storage textures' or the second
  planes', each at an element of its own that no shader reads (Set 1 and index grants), at one
  descriptor write for each such array of a call. On NVIDIA (an RTX 2080 at 620.85.02 and an RTX
  5080 Laptop at 615.71.09, Linux) a precise occlusion query over several draws counts the samples
  of its last draw alone in a command buffer that binds a set whose image array was last written
  with a view since the command buffer before, in bursts of about 0.2 s every 2 to 2.5 s of the
  device's first 10 s; with a null last it counts them all. The texel-buffer and sampler arrays do
  not matter. The null is a workaround, on every device, held by the test
  `no_call_leaves_a_view_an_image_array_s_last_write` (`tests::arrays`), until the driver is
  fixed.

## Sampler states

- `Device::new_sampler_state(descriptor, index)` is `newSamplerStateWithDescriptor:` at `index`
  of a live `IndexClass::Sampler` grant. `SamplerDescriptor` is the translator's, and so is each
  device sampler: `metal::sampler::vk_sampler` of the use, its create info
  `ash_interop::sampler_create_info`'s. A state takes a device sampler for each array it can be
  read through: the plain array always, the comparison array where its compare function is not
  `Never` (else that element keeps the array's default), and the integer-texture array, nearest
  with the integer border colour. All three are written at `index` before the call returns.
- Device samplers are shared: equal create infos, across uses and states, are one `VkSampler`,
  and a border colour no address mode reads is left out of a create info, so a nearest state
  clamped to the edge takes one sampler for its plain and integer-texture uses. They count
  against the device's `maxSamplerAllocationCount`, the arrays' two defaults among them; past it
  a state is `Limit::DeviceSamplers`. None is made at bind time. `Gauges::device_samplers` counts
  them, `Gauges::samplers` the states.
- `SamplerState::gpu_resource_id` is its index and the translator's `SamplerWord` of its
  descriptor (`docs/RESOURCE-ID.md`).
- A state whose descriptor reads the border (an address mode of `ClampToZero` or
  `ClampToBorderColor`, both of which read the descriptor's colour) with an opaque-black border
  carries the static note `PrecisionNote::SwizzledOpaqueBlackBorder` (`SamplerState::precision_note`),
  decided by its descriptor alone on every device: sampled through a view whose component mapping
  is not the identity, its border is the device's answer where the device does not report
  `borderColorSwizzleFromImage` (Known gaps of textures; Floor, Border swizzle). Other states
  carry none.
- A state's handle holds the device; what a command buffer keeps of it does not (Teardown).
  Once its last handle and the last command buffer that used it are gone, its elements read the
  defaults again and its index is free; a device sampler no other state holds goes to the reaper.
- Anisotropy is the device's own filter (`samplerAnisotropy` is in the floor). A cubic filter
  (`SamplerMinMagFilter::Cubic`, Metal's undeclared raw value 2) is made and filters as nearest, an
  x86 Mac's answer, where an Apple-silicon Mac filters it over a wider footprint (`docs/API.md`,
  accepted differences): its device samplers and its word are the nearest filter's. A descriptor
  the translator makes no device sampler of is `Error::Translation`.
- A state bound with LOD clamps (`set_sampler_state_with_lod_clamps`, and the render encoder's
  `set_vertex_sampler_state_with_lod_clamps` and `set_fragment_sampler_state_with_lod_clamps`:
  Metal's `lodMinClamp:lodMaxClamp:` forms, whose range forms are loops of them) samples as Metal
  answers on an Apple M3 Max (conformance cases `sampler-bind-lod-clamps-kernel` and `-fragment`):
  the pair replaces the state's clamps, a lower bound above the upper reads every sample at the
  upper's level, as the clamps `(max, max)`, and a plain bind afterwards reads the state's own
  clamps again. A NaN bound, which Metal documents no answer for, binds the state as it is.
- Where the pair reads alike with the state's own (each bound held to `[0, 15]` is the state's own
  so held, `metal::sampler::lod_clamps_read_alike`, as a clamp of 1000 over a state's `FLT_MAX`
  is), the state itself is bound. Otherwise the slot takes the state's variant of the pair: the
  state's descriptor with the pair as its clamps, its device samplers from the same shared
  samplers (`Limit::DeviceSamplers` bounds them), at one of 4,000 variant elements past the 4,000
  indices of each sampler array (Set 1 and index grants), whose `gpuResourceID` the slot pushes.
  No grant and no argument buffer's index reaches a variant element. A state keeps its 16 most
  recently bound variants for its later binds; a new one past them takes the place of the least
  recently bound one no command buffer holds, and where command buffers hold all 16, the new one
  is held by the binding command buffer alone and goes when it retires. Past 4,000 live variants
  device-wide a bind is `Limit::LodClampVariants`, and nothing is bound. The
  `lod_clamp_variants` gauge counts the live variants.

## Queues, command buffers and events

- `Device::new_command_queue(max)` is `newCommandQueueWithMaxCommandBufferCount:`
  (`newCommandQueue` is 64). Every queue submits to the device's one `VkQueue`.
  `CommandQueue::command_buffer` waits, as Metal does, while `max` of the queue's command buffers
  are made and not yet completed. Whatever `max` is, a queue keeps the emptied lists of at most 64
  retired command buffers for its next ones.
- A `CommandBuffer` records at once, with no replay log. Event waits and signals split it into
  segments, one `VkCommandBuffer` each where it has commands. Each ends with one global memory
  barrier: its writes are visible to every later command, and later commands run after its own,
  as Metal orders a queue's command buffers. The barrier also reaches the host where the segment
  wrote Shared memory (a Shared buffer bound or declared for writing, a write through an address
  outside the dispatch's resources, or a blit copy or fill into a Shared buffer) or signals an
  event, so the host reads those writes once the
  command buffer completes or it sees the event, after the flushes and invalidates of Shared
  memory's coherence (Memory blocks and buffers); a segment that wrote only Private memory leaves
  the host out. No segment starts with a barrier of its own; a blit copy records its own two
  (see "Blit encoders").
  `enqueue` takes the command buffer's place in its queue, which one dropped with no commit keeps,
  as Metal keeps it, holding no handle of the device: what is behind it waits until an `abandon`
  or the device's teardown ends it. `commit` hands a command buffer to the submit
  thread and returns. A commit ends its command buffer's commands before it takes the device's
  work lock, which it holds only to take its number in the commit order and to capture the
  ranges named of the Managed buffers its encoders name; a commit refused after that end (the
  device quiesced, or its copy-in not made) leaves the command buffer refusing encoders as a
  committed one does, and a commit again submits it as it is. A committed command buffer holds no
  device handle.
- The submit thread passes what is ready to `vkQueueSubmit2` in the device's commit order, each
  queue's command buffers in groups: a submission holds at most sixteen command buffers of one
  queue, ahead of them the uploads of their commits (zero fills, texture copies and new textures'
  moves to their home layouts), and only its last submit info signals the progress semaphore. The
  calls made between two commits record into an upload of their own, which goes in the first
  submission whose last command buffer was committed after them: ahead of every command buffer
  committed after the call, and not in a submission whose command buffers were all committed before
  it, whenever the submit thread runs, but for one that goes after the host raised an event's value
  behind the call (`SharedEvent::set_signaled_value`): a command buffer that waits for that value
  runs after the call, whichever came first, its commit or the call, and the commands the CPU set of
  indirect command buffers go ahead of it with the uploads. A commit only takes its number; the
  first call after it begins the next upload, and the submission ends the last upload it carries
  with the one barrier that makes their writes visible and records the moves home of every texture
  they keep in one barrier, off the work lock. Consecutive command buffers that no event signal
  separates share one submit info, the
  uploads with the first: the GPU runs them in order either way, and a driver may pay for each info
  (the UHD 630's paid about 160 us apiece). `Metrics::submit_infos` counts them. The uploads not yet
  submitted record at most 4,096 calls and keep at most 64 MiB on their own account: the textures
  and blocks released while they held them. A call that finds them past either submits them and
  waits for them to complete before recording, so nothing grows without a commit. The release of a
  texture or a block they hold
  submits them at once, with no wait, so its memory goes back once they complete, with no later
  call, as Metal frees a released resource once no work uses it: at most one submission more for
  each upload that holds a released object. `Metrics::held_releases` and `held_release_bytes` count
  every release they held, and `held_release_starts` those that were the first since they came to
  hold the object, each a submission it started. While a queue has room on the device's `VkQueue`,
  each of its command buffers goes at once, in one submission with the command buffers of its
  queue already committed behind it whose waits are all met, each the next in commit order over
  every queue, as many as a group takes (below; no more than four while none of the queue's
  command buffers retires); none waits for a commit that has not come. It has room while fewer than
  two of its submissions are not yet seen complete, and while fewer than three are whose expected
  GPU runs (below) behind the oldest, with the next's, sum to 16 ms or less; a run not yet known
  counts as past 16 ms. So a queue whose run is not yet known (none of its command buffers has
  retired with its GPU times) has room for two submissions, and its third command buffer waits for
  one seen complete. A queue keeps on the `VkQueue` no more than about 16 ms of work behind what
  runs, and one behind it always, and a command buffer of another queue committed later waits behind
  no more of it: for work within the 16 ms bound, about 16 ms of it; behind longer command buffers,
  up to two whole command buffers of it (Known gaps, below). Without room, the ones committed
  meanwhile are held in one group of at most sixteen, each scheduled as it joins; one the group does
  not take is held too, not yet in a group, scheduled as it would be in one (its waits met, in its
  queue's order, its scheduled handlers run: `Metrics::held_for_room`), and so are its queue's later
  command buffers. The held work goes when a completion leaves room (the completion thread wakes the
  submit thread as it retires; no commit or wait is needed), when the host is to wait for one of
  them (`wait_until_completed`, or `CommandQueue::send_now`, the hint for a wait the runtime does
  not see), or at teardown. Where nothing on the device completes for 15 s while a queue holds work
  so, the held work committed first goes without room, and more of it after each further 15 s: a
  driver may tell a lost device to a later submission alone (Known gaps, below).
  Waiting for a place in the queue sends nothing. A segment that signals
  an event ends its group, which goes at once as it is staged, and so does a presenting command
  buffer's last (see "Presenting"); so a command buffer that signals an event, in any segment, is
  staged only once its queue has room for it, as one held for room behind it is, and a wait for its
  signal waits with it, while a presenting one has its queue go at once, through to it. The driver
  runs a submission's command buffers as one kernel job, which a job timeout ends as a whole
  (Linux's amdgpu ends a job past its timeout and resets the ring), so a group is bounded by its
  expected GPU run: a queue's expected run follows its command buffers' own GPU times as each
  retires (a longer one raises it at once, a shorter one halves the way toward it), and a command
  buffer joins a group only while the group's expected runs, summed, stay within 16 ms. One whose
  queue has no run yet, or that would take the sum past the bound, goes alone, the group held going
  first. The copies a commit makes into Managed buffers' device copies (Memory blocks and buffers)
  are in no command buffer's GPU times, so their bytes add to the run expected of the command buffer
  they go ahead of, 16 MiB as 16 ms, here and in the room above (a fixed bound, Known gaps,
  below). The bound is tested again as the group goes, with the expected run as it then stands: a
  group past it goes member by member, one `vkQueueSubmit2` each, each signalling its own progress
  value, so each completes at its own end, not the last's. At most four command buffers join a group
  while none of the queue's retires, since they join on an expected run no completion has updated:
  in a replay stream on an RTX 3090, the most GPU time over four consecutive command buffers of a
  queue was 385.1 ms, within a quarter of amdgpu's default job timeout of 2,000 ms, and over sixteen
  1,536.6 ms. The thread holds a segment whose event waits are not met, and its queue's later
  command buffers behind it, while the segments before it run, so the host can see a signal the
  command buffer makes before its wait. Other queues go on. Each queue groups on its own count: a
  command buffer of a queue with nothing running is submitted at once, ahead of every command buffer
  committed after it on any queue, its part before an event wait included (of the groups that go at
  once, the one committed first goes first: on an M3 Max, a copy on another queue, committed after a
  command buffer that fills, waits for the event the copy then signals, and fills again, read the
  first fill and not the second), while one its queue holds, in a group or for room, may be passed
  by another queue's command buffer committed after it, which only a fence or an event then orders
  after it. Metal's hazard tracking orders such a pair against work already submitted, and no more.
  Recorded on an M3 Max with macOS 27.0.1, with tracked buffers and no fence, a blit fill on one
  queue and a copy of what it filled on another, committed after it, five runs each: where the
  fill's queue had nothing ahead of it, the copy read the fill, starting 0.004 to 0.065 ms after the
  fill ended (and likewise with compute dispatches); where the fill was committed behind one command
  buffer of long work on its queue or three, the copy read none of it, and behind one it reached the
  GPU about 1 ms before any of that queue's work. On a 2019 MacBook Pro, on its Radeon Pro 5300M, a
  second process's unrelated read completed 0.99 to 1.97 ms after its commit, beside about 160 ms of
  another process's work already submitted (8 busy command buffers, and a ninth committed by the
  call that submitted them), about 167 ms before that ninth; and a read of that process's shared
  surface completed after the surface's writer and 19.06 to 19.26 ms before the first of 4 command
  buffers the writer's process had committed after its write (committed: their `commit` had
  returned, which does not show Metal had submitted them). On the same Mac's Intel UHD 630 the two
  processes' command buffers ran first in, first out in all 18 rounds, controls included, so a read
  after its writer there is not told apart from that order (its busy command buffers ran 16.6
  falling to 10.8 ms, short of the 20 ms aimed at). The room above follows the 5300M's order, which
  these two GPUs alone were measured for: where Macs differ, the runtime takes the faster.
  `Scheduled` means the last segment is in a submission: passed to `vkQueueSubmit2`, or held, in a
  group or for room; a command buffer that presents a drawable is never held, and is scheduled once
  its submission has passed `vkQueueSubmit2` (see "Presenting"). One that waits for an event's value
  whose signal is submitted, of an `Event` or a `SharedEvent`, is scheduled so too, while its
  commands wait on the GPU for the signaller's: every queue submits on the device's one `VkQueue`,
  so the signal's submission is earlier in its submission order, and the barrier ending each segment
  orders every later command after the signaller's, so no semaphore wait is submitted for an event's
  value. Apple's MTLCommandBuffer.h describes `Scheduled` as "All dependencies have been resolved
  and the command buffer has been scheduled for execution" (lines 47-48), and
  `encodeWaitForEvent:value:` as a command that "pauses execution of this command buffer until the
  specified event reaches a given value" (lines 405-406): execution pauses after scheduling. The M3
  Max does more for a shared event: recorded there, a command buffer behind a signal still running
  reads `Committed` with no handler where it waits for an `MTLSharedEvent`, and its queue's next
  command buffer with it, and `Scheduled` with its handler run where it waits for an `MTLEvent`. No
  documented Metal states that hold, and rt keeps none, so do not bring it back from a recording: it
  is an accepted difference (docs/API.md). A wait for a value that neither the host has set nor a
  submitted signal promises is held by the submit thread, its command buffer `Committed`, until one
  does: on the one `VkQueue` every queue submits to, a wait submitted ahead of its signal would hold
  the signal too. `Metrics::event_holds` counts those holds by length. A command buffer whose
  segments hold no commands, no event wait and no event signal takes no submission: the submit
  thread schedules it as it reaches it, and it completes with its queue's command buffer before it,
  in flight, or at once where that one has completed. Where that one is in a group held, it joins
  the group, which goes at once, so its completion waits only on submitted work. One that a Managed
  buffer's copy-in waits for as it reaches it ("Memory blocks and buffers" above) takes the copy-in
  as its submission instead, and completes after it.
- `CommandBuffer::add_submitted_handler` has no Metal counterpart. A consumer that wants
  to commit a read on another queue can use it to learn when a writer's last segment has
  passed `vkQueueSubmit2`. The device has one Vulkan queue and each segment ends with a
  barrier that orders all it wrote before every later command of that queue. A scheduled
  writer can still be held for room. A submitted writer may still be running, so host reads
  still need completion.
  Submitted handlers run on the submit thread after the scheduled handlers and before
  the completed handlers. The same calls are refused as in a scheduled handler. Hand off
  work to the consumer's own thread. A buffer without GPU work runs these handlers at
  scheduling. One that ends before its final segment is submitted drops them uncalled.
- A command buffer's scheduled handlers run on the submit thread, once it is scheduled and before
  its submission goes to the driver (one that presents a drawable: after, before the completion
  thread learns of it; one that ends without a submission: once it ends, before it retires), with
  no lock of the runtime's held. In the handler its status is `Scheduled` and its kernel times are
  set, and it runs before the command buffer's completed handlers. `wait_until_scheduled` returns
  once the scheduled handlers have returned, as Metal's does: Apple's page for
  `waitUntilScheduled` names both events, the command buffer scheduled and its scheduled
  handlers invoked. Every queue's later submissions wait while it runs, those of command buffers
  held in a group or for room included, so a scheduled handler that blocks outside the runtime
  until such a command buffer completes, or on a lock held by a thread inside a call that waits for
  a submission (an upload, a readback, `wait_until_completed`), never returns, where Metal, running
  it on a thread of its own, would go on: a known gap. While the completion thread runs a round it
  sees no completion, so work held for room waits for the round's end, or until nothing was seen
  complete for 15 seconds: a completed handler or listener that runs longer than the work in flight
  leaves the GPU idle until then, and one that blocks outside the runtime until another handler or
  listener has run, or until any command buffer of the device completes, never returns, and nothing
  of the device completes after it, where Metal, running each queue's handlers on threads of their
  own, would go on: a known gap. A scheduled handler may run
  while another command buffer's completed handler runs on the completion thread. A scheduled
  handler may read the command buffer's status and times, enqueue command buffers, make objects that
  take no upload, and do the consumer's own work. Each call that may wait for the submit thread is
  `Refusal::InScheduledHandler` in it, on every device: `commit`, the waits (`wait_until_scheduled`,
  `wait_until_completed`, `wait_until_signaled_value`), the uploads and readbacks (`replace_region`,
  `get_bytes`, `zero_block_range`), and the objects that take an upload (`new_managed_buffer`, and
  `new_buffer` zeroing a buffer in a Private block). Metal runs a scheduled handler on a thread of
  its own, where those calls run. The submit thread wakes no other thread for a scheduled handler.
- The completion thread retires command buffers as the progress semaphore reaches them, a
  submission's in commit order: each one's status, the blocks it kept and its place in the queue,
  then its completed handlers, then what it used goes back: its timestamp queries are reset, and its
  parameter ring chunks, occlusion query pools and descriptor sets go back. A wait for its
  completion (`wait_until_completed`) returns after that, before the later ones' handlers begin. The
  round's command pools, those of the runtime's own uploads and copy-ins too, are reset once its
  last handler and listener returned: the reset of a long command buffer's takes as long as its
  commands are many (with 2 MiB of them 0.15 to 0.18 ms on a Radeon 780M and 0.06 to 0.09 ms on an
  RX 7900 XTX, RADV, Mesa 26.3.2), and no wait and no handler of the round stands behind it. The
  next round begins after it. So a program that commits one command buffer at a time and waits for
  each takes two recorders in turn, where a later commit finds the earlier one's pool not yet reset.
  Completed handlers and listeners run on it, in turn, so a slow completed handler delays the later
  command buffers' retirement, status and handlers, in that order, and the held work their
  completions would send (above). With work in flight the thread waits for the progress semaphore to
  reach the oldest of it, one semaphore in one `vkWaitSemaphores`, a tenth of a second at a time: a
  wait for any of several, which could end for the host too, spins in a driver that has no such wait
  of its own. What the host makes due meanwhile (a listener a host value reaches, a command buffer
  with nothing for the GPU and nothing ahead of it, a loss) the host thread, `m2v-host`, runs at
  once in its place. The two run a round each at a time under one lock, a round's completed handlers
  in commit order and then its
  listeners, so no handler or listener runs beside another. In this section "the completion thread"
  is whichever runs the round. A wait in one for what that thread has not yet done is `Refusal::WaitOnOwnThread`, and one
  already met answers at once: `wait_until_completed` for a command buffer not yet completed (its
  own handler's command buffer has), `wait_until_scheduled` for one not yet scheduled,
  `wait_until_signaled_value` for a value not yet reached (a timed wait too: it is refused, never
  false at its timeout, since the thread that would observe the value is the one waiting), and
  `CommandQueue::command_buffer` on a queue whose maximum count are made and not yet completed,
  which a scheduled handler answers the same way. No wait of the runtime's hangs by construction.
  A command buffer of a group is seen complete with the group's last: up to the GPU time of the
  fifteen after it late. Only a queue without room holds a group; one with room sends its next
  command buffer with those already committed and ready behind it, at most four while none of
  its command buffers retires. Without a wait or a hint, the lateness grows only while the queue
  has no room, and the completion that leaves room sends the group (the measured lateness is
  under "Known gaps"). A command buffer ended while its queue holds a group joins it, and retires in
  its place; the group goes at once.
- A command buffer's times, its GPU times included, are nanoseconds of one host clock,
  `host_time()`: `CLOCK_MONOTONIC` on Linux and other Unix systems, `CLOCK_MONOTONIC_RAW` on
  macOS and the performance counter on Windows, each the host time domain a device with clock
  calibration reads with its own clock (`HOST_DOMAIN`). On macOS that clock counts while the system sleeps, where
  Metal's (`mach_absolute_time`) does not. Metal gives seconds. `kernel_start_time` is the commit, or
  the `kernel_end_time` of its queue's command buffer before it where that is later, as Metal
  schedules a queue's command buffers in order, and reads 0 until the command buffer is scheduled,
  as Metal's does; `kernel_end_time` is the time it was scheduled: as its last segment joined a
  submission, or for one that presents a drawable, just before the `vkQueueSubmit2` calls that
  schedule it. `gpu_start_time` and `gpu_end_time` are two timestamp queries, one written where
  its first commands begin (its first segment's copies that go ahead of its commands, where it has
  any: Render encoders) and one as the last command of its last segment, after the copies back of
  the images its commands wrote and its end barrier,
  so the two span all the GPU work done for it, read once it completes with no wait, and placed
  on the host clock by the device's last pairing of a GPU tick with a host time. A device with
  clock calibration (`VK_KHR_calibrated_timestamps`, else `VK_EXT_calibrated_timestamps`, whose
  query holds both time domains: Floor, Chosen by a query) pairs by one calibrated timestamps call
  reading the GPU's clock and the host's together, made as the device starts and again at a
  completion once 100 ms have passed since the last, never for each command buffer. A device
  without it pairs by the completion itself: the latest end timestamp of the command buffers the
  completion thread saw complete together, at the host time it saw them, taken at its first
  completion, whose command buffers it places, and again at a completion once 100 ms have passed;
  the tests run the GPU times' tests on each device a second time through a view without it
  (`DeviceOptions`'s test-only `without`). Neither time is ever later than the host
  time the completion thread observed the command buffer complete: where the pairing would place
  the end after it, the pairing's host time moves earlier by the excess, for that command buffer
  and every later one, so the two times move together and `gpu_end_time - gpu_start_time` stays
  the two timestamps' own span. The pairing moves so by the latest end of all the command buffers
  the completion thread saw complete together before it places any of them, so those keep the
  GPU's order and the gaps between them. Nor is `gpu_end_time` ever earlier than
  `kernel_end_time`, after which the last of the command buffer's work goes to the GPU, or
  `gpu_start_time` than `kernel_start_time`, before which none does, nor than `kernel_end_time`
  where its commands are one segment (an event's wait or signal parts them, and so does a texture
  placed over heap memory the commands before used): where the pairing would place either
  earlier, the pairing's host time moves later by the deficit, in the same way. Metal's
  documentation states no order between the kernel times and the GPU times. An Apple M3 Max
  (macOS 27.0.1) reported this one for each of 7,840 command buffers, 80 of them presenting, and
  began the 40 whose commands an event's wait parted before their `kernelEndTime` (probe
  `command_buffer_time_order.m` in the conformance crate). A span longer than the host time from
  the earliest such start to the completion observed, which no run between the two takes on the
  host clock, fits neither bound: its start is that earliest one and its end that completion.
  Mesa's drivers read the two clocks of a calibration in turn, in
  the order asked, the GPU's first, so a calibration's host time trails its GPU tick by the time
  between the reads; a pairing by a completion trails it by the time the thread took to see the
  completion; and each completion bounds either from above. A command buffer placed before a move
  keeps its times, so a later one keeps its order against it only where the move is no larger
  than the gap between them on the GPU, or where the two were seen complete together: with clock
  calibration a move needs a calibration that trails its tick by more than a completion's
  latency, and without it each later completion seen sooner after its end than the pairing's makes
  one (Known gaps). Over 2,000 calibrated timestamps
  calls on each card, read as the runtime reads them, the GPU's domain first, 1,000 of them 1 ms
  apart with the GPU idle and 1,000 right after a completion, the host clock read around the calls
  showed the host value taken after the GPU tick it pairs in 557 of them on an Iris Xe with Mesa
  26.2.6 (i915), in one at least 142.6 µs after it, and the call's median maxDeviation was 7.2 µs
  on an RTX 3090 (NVIDIA 620.70.06), 2.6 µs on an RTX 5080 Laptop GPU (NVIDIA 615.71.09) and
  72.6 µs on the Iris Xe with its GPU idle. A command
  buffer with nothing for the GPU, whether it took no submission or a Managed copy-in's, writes no
  query: its `gpu_start_time` and `gpu_end_time` are one time, never 0: the latest `gpu_end_time`
  of its queue's command buffers before it, or its `kernel_end_time` where that is later, the shape Metal
  reports for a command buffer that does no work. A command buffer's GPU times so fall between its
  `kernel_start_time`, so `host_time()` before its commit, and `host_time()` in its completed
  handlers. A GPU time is placed to within the calibration's deviation plus the GPU tick's drift
  since the pairing, so it can sit up to that much before a host time read after its commit, just
  before its work began or ended. The two queries, and a third for the start of copies that go ahead
  of its commands, are from the device's timestamp pools, which a command buffer takes as it records
  its first commands and gives back as they are read at its completion, or as it is dropped
  uncommitted. A pool holds 4,096 queries, those of 1,365 command buffers; the device makes one only
  once all of its pools' are taken, and
  keeps it until the device drops (`Gauges::timestamp_pools`), so a queue makes no Vulkan object
  and `new_command_queue` fails on nothing but a count of 0. Each pool is reset on the host as it
  is made (`hostQueryReset`), and a command buffer's as it retires, those its submissions wrote, so
  no command buffer the GPU runs resets a query. A command buffer with no
  commands, or whose last segment has none, records a `VkCommandBuffer` for its timestamps. One
  that ends with an error after the GPU ran it (a command of it used a memoryless texture) has the
  times its timestamps place, as Metal reports the run of a command buffer that ended with an
  error: observed on an Apple M3 Max under macOS 27.0.1, and on a Radeon Pro 5300M and a UHD
  Graphics 630 under macOS 26.7.1, for command buffers that ended with an error (a protection
  violation, or an invalid input) after the GPU ran some or all of their encoders, whose
  `GPUStartTime` and `GPUEndTime` were positive and spanned the work that ran (`MTLCommandBuffer.h`:
  `GPUStartTime` "Returns zero if it has not started"). One that ends with
  `CommandBufferError::InvalidResource` with nothing else for the GPU has the times of a command
  buffer that does no work (above). One that ends with any other error before its timestamps are
  read (the device lost, out of memory, or ended before its work was submitted) has GPU times of 0.
  The runtime's own command buffers, which no Metal
  command buffer is (the uploads that lead a submission or go alone, and the Managed buffers'
  copy-ins), write no timestamps, and no Metal command buffer's GPU times hold their run:
  `Metrics::runtime_command_buffers` counts them.
- `Event` and `SharedEvent` have no semaphore of their own. A GPU signal goes in the submission that
  ends its segment, and the event keeps the signal's Metal value with that submission's value of the
  device's one progress timeline until it completes, so Metal's value may jump any distance: no
  limit of the device's, `maxTimelineSemaphoreValueDifference` among them, bears on it. A host set
  (`SharedEvent::set_signaled_value`) raises a floor beside the GPU's signals. A wait submits no
  semaphore wait: it is held until the floor meets it or a signal of its value is submitted, earlier
  on the one `VkQueue`, whose segment's end barrier orders the waiter's commands after the
  signaller's. A GPU signal not above the highest value submitted or set is left out (Metal keeps
  the higher of two signals in either order: the conformance case `event-highest-signal`), so it
  never races a host set. No event is exported: another process or API has none to wait on.
  `signaled_value` is the higher of the value of the last signal whose submission completed and the
  floor. `notify_listener` runs its
  listener on the completion thread when the value is reached, at a signal in the middle of a
  command buffer as well as at its end; `wait_until_signaled_value` wakes then too, by a wait
  of its own on that submission's progress value, so no completed handler or listener still running
  holds it back; while the GPU has that submission it looks each 10 ms for the host's own set of
  the value and for a loss. A value the
  host sees that a GPU signal raised (`signaled_value`, `wait_until_signaled_value`, a
  listener's value) is one a host wait on the progress timeline (`vkWaitSemaphores`) confirmed,
  never its counter read alone; a read with no signal pending makes no Vulkan call.
- `Fence` is `MTLFence`, and `update_fence` and `wait_for_fence` on compute and blit encoders are
  `updateFence:` and `waitForFence:`, on one queue or across queues. They record nothing: every
  queue's command buffers go to the device's one `VkQueue`, and each encoder's writes reach every
  command submitted after it through the barrier at its end or at its segment's end, so a wait
  sees every update submitted before it. A command buffer the submit thread holds in a group while
  its queue's submissions run is submitted before a command buffer of another queue that waits on
  a fence it updates, as Metal would have submitted it at its commit. Metal evaluates a wait at
  its kernel submission against the updates already submitted: an update in a command buffer held
  at an event wait, or behind one held so or enqueued and not committed, is not waited for, and a
  waiter on another queue runs at once, without its writes, as on an M3 Max (the conformance
  crate's `probes/cross_queue_fence_held_update.m`, untracked buffers). A waiter with nothing for
  the GPU (an encoder that only waits) completes no sooner than the last submission that updates its
  fence, as Metal's does; its GPU times are one time, as for any command buffer with nothing for the
  GPU, where Metal reports a span over the update's run. Work with no fence between it is ordered as
  well, where Metal may run it at once.
- `barrier_after_queue_stages` on compute, render and blit encoders is
  `barrierAfterQueueStages:beforeStages:`, taking no stages. It closes a blit encoder's run of
  fills or of copies between buffers and adds no barrier of its own. Every encoder already runs
  after all the queue's earlier work, all stages after all stages. An encoder that wrote owes a
  barrier at its end. A `Serial` dispatch takes one at a hazard and a `Concurrent` encoder begins
  with one. A render pass, a run of fills or of copies between buffers and each other blit command
  that reads or writes memory run after every earlier command and before every later one, through
  barriers of their own or a command buffer's end barrier. Each Vulkan command buffer ends with a
  barrier, which orders it before the later ones on the device's one `VkQueue`.
- `CommandQueue::abandon` ends every command buffer of the queue held at an event wait or not yet
  scheduled with `NotRun` and runs its handlers, as a Mac drops a dead process's held work, each
  retiring in the queue's order. Segments already submitted still complete, and so does a group
  held, which those it ended join and which goes at once; the queue stays usable.
- A `vkQueueSubmit2` that answers out of host or device memory leaves everything it names as it
  was (Vulkan 1.4, `vkQueueSubmit2`), and the device lives. The submit thread drops the queue's
  lock, waits for the work submitted before the part that failed (a host wait on the progress
  semaphore, polled for a loss as the completion thread's waits are), frees every idle allocation
  itself, as an allocation short of memory does (Memory blocks and buffers), and calls once more
  for that part and each after it (`Metrics::submit_retries`).
  Where a call of the retry answers out of memory too, that part and each after it go with rt's
  work alone: the uploads, the copy-ins, the makings and hand-overs of memory another API shares,
  the moves of heap textures from undefined that the command buffers' checks found owed, and every
  progress value. Each command buffer of the guest's with a segment there ends
  `CommandBufferError::OutOfMemory` (`Metrics::command_buffers_out_of_memory`), and those segments
  and its later ones never run: no commands, no GPU times (they stay 0), no signal. Its event
  signals are withdrawn, so each event keeps its value and the submit thread holds its waiters
  until a later signal; a presenting one is never scheduled and signals nothing, its drawable left
  acquired (see Presenting). Its segments in an earlier submission ran. Where its commands moved
  heap textures from undefined in place, a command buffer of rt's makes those moves in its place,
  so the next use finds each in its home layout; such a texture's bytes are undefined. A texture
  over a buffer in an image of its own that one was to write whole still holds the buffer's bytes:
  its next use copies them in. Any other failed result, or a failure of that last call of rt's
  work or of recording its moves, is a loss.
- A recording of rt's own command buffers on the submit thread whose `vkCreateCommandPool`,
  `vkAllocateCommandBuffers`, `vkBeginCommandBuffer` or `vkEndCommandBuffer` answers out of host
  or device memory is made again once, from a new begin: the submit thread frees every idle
  allocation at once, as before a `vkQueueSubmit2`'s retry, and records the same commands into a
  new command buffer
  (`Metrics::record_retries`), never ending one command buffer twice (a failed end leaves it
  invalid, Vulkan 1.4, `vkEndCommandBuffer`). Its sites: an upload begun for the copies of
  textures over a buffer in an image of their own, the hand-overs and makings of memory another
  API shares, and the moves of heap textures a withdrawn command buffer made in place. What
  a recording thrown away recorded counts in no metric. A second failure, or any other failed result,
  is a loss. Two recordings are not made again, so their first failure is a loss (Known
  gaps): an upload's `vkEndCommandBuffer`, whose commands came from many earlier calls, which the
  submit thread does not hold; and the moves a segment's checks find owed as it is staged, which
  the submit thread records under the work lock, which the free of idle allocations takes.
- At a loss of the device (or a submission that failed other than for want of memory, or a
  recording of rt's own that failed, either of which the runtime takes as one), the submit thread ends what it holds, the completion thread ends what is in flight once the device is idle
  (at once on a lost device), and what waited for that work goes as at its completion (memory given
  back is freed, and an import's release runs), host waits for pending signals end false, and every
  later commit ends at once. Idle is the driver's answer: its idle wait returning, a call that
  fails for want of memory made again, never the loss alone, since a loss the runtime only learned
  of leaves the driver running what it was given. A host wait for the runtime's own work, such as
  a read's copy, ends the same way once the submit thread has ended its work: as the loss where
  that work was dropped or its submission failed, so no call answers bytes no copy wrote. Once an
  upload is dropped that a call recorded into, or that only a texture's making waits for, every
  such wait begun after it fails, that of a call whose own upload ran before the loss among them:
  as the loss, or on a device that stopped and is not lost as `Error::Quiesced`.
  `Device::wait_idle` and `Device::quiesce` end then too, once the completion thread has ended what
  was in flight, whatever time they were given. `CommandBufferError::DeviceLost { in_flight }`
  tells the command buffers that had passed `vkQueueSubmit2` from the rest. `Device::loss()` names
  the first loss's cause, a `DeviceLoss` of the Vulkan call that failed and its `VkResult`, from
  before any command buffer ends `DeviceLost`; a later loss does not change it. A lost device's
  driver may answer a wait with success and read any value from a semaphore's counter (2^64-1, on
  one driver): a value above every one rt's submissions were given is a loss too, not progress, so
  work that never ran ends `DeviceLost`, an event it signals keeps its value, and a host wait for
  it answers the loss.
  A loss that the consumer's own Vulkan
  call on the device returns (an acquire, a present or another swapchain call) can come before any
  call of the runtime's meets it: the consumer reports it with `Device::report_loss`, a
  `DeviceLoss` of its call's name and result, which the runtime takes as given and which ends the
  device's work by the same path at once, rather than at the runtime's next submission or wait;
  `Device::loss()` then names the reported call, unless a loss came first. Teardown then completes,
  and a new device can be made on the same instance.

### Quiesce and exit

`Device::quiesce(timeout)` is for a process that must end while a handle of the device is still
out. With every wait bounded by the timeout, it stops the submit thread (ready work is submitted,
held work ends `NotRun`) and the block-maker, waits for the GPU to complete what was submitted, lets the
completion thread retire it and end, lets the reaper write the pipeline cache's open part where it
changed since its last write and end, and then runs `BlockMappings::unmap` on the calling
thread for every allocation still mapped. The reaper's write waits for a pipeline creation still
running until the same deadline, and no write begins past it, whether a creation or quiesce's
earlier waits took the time: it is skipped (`Metrics::pipeline_cache_writes_skipped`). A write
begun before the deadline runs to its end, and where it ends past it quiesce answers false. The
imported and exported blocks given back before it are freed in it, and the imports' `release`s run
on the calling thread, before that `unmap`. It frees nothing else: every other block's memory and
mapping stays valid until the process ends. After it, no runtime thread touches a block; later
calls that need a thread return `Error::Quiesced`, and so does a thread waiting in
`CommandQueue::command_buffer` for a place in its queue. It answers true once the GPU went idle and
every thread ended in time, and false at once in a handler or a listener, whose thread cannot wait
for itself. A second call returns at once, with the first call's answer, or false while the first
still runs. After a true answer, the last handle dropped on the consumer's thread tears the device
down in that drop: every gauge reads zero as it returns. After a false answer a runtime thread can
still be in the driver (the completion
thread in its `vkWaitSemaphores` for the GPU where that did not go idle, which on NVIDIA's
driver lasts until a later submission, the thread's own each 5 s among them, or in its
retirement calls once a handler that held it returns, and the reaper or the block-maker in a
pipeline creation or a memory call that outlasted the timeout). Quiesce leaves such a thread
running and keeps its handle: the device's last handle joins it, with no deadline, before it
destroys anything the thread can reach, so a drop after a false answer waits for that thread.
After a false answer the consumer keeps the device and ends with `_exit`, or drops its last handle
on its own thread, which joins with no deadline; a handle still held by a handler is then freed
only by the process's end, as the reaper that would tear the device down may have ended.

The consumer drops the device's last handle before the process exits. A process that cannot,
because a handle is still out, quiesces and ends with `_exit`, whatever quiesce answered: `exit()`
with a live device is supported on no device. The evidence: on an RTX 3090 (driver 620.70.06), 3 of
9 of a consumer's power-offs that called `exit()` after quiesce answered true ended in a
segmentation fault inside `exit()`, in a thread of the driver's own reading near a null pointer
while the driver's exit handler waited on a lock, with every runtime thread already ended (an RTX
2080: 0 of 4).

### Known gaps

- On a UHD Graphics 630 under Intel's driver for Windows, 101.2140, a submission now and then reads
  another 4 KiB page's bytes for a page, from some point to its end: a shader gets them, and a copy
  leaves them in its target. So by the driver-bug row `floor::DriverBug::WrongPages` each submit info
  the runtime gives that driver waits, on the GPU, for the one before it, over all its queues, on a
  timeline semaphore of the runtime's (`turns`).
  - What it does was measured by a plain Vulkan program whose eight threads share one queue and only
    read. Without the wait 52 turns read a wrong page in 4,805 million pages (4.69 million
    submissions), with it none in 3,623 million (3.54 million), which puts its rate at a tenth or less
    (95 %). It is no proof of a cure. The runs with the wait were a lighter load too, and one
    submission at a time by fences met one wrong page in 785 million. The cause is not known: the
    chip, the driver's page tables or Windows' remapping of the device's memory.
  - Its price is the GPU's pause between two submissions: that program, which does little else than
    submit, read 2.0 million pages a second with the wait and 8.0 million without. In a macOS guest,
    a loop of small draws made 15% fewer a second at 1,000 draws a command buffer and 14% fewer at
    10,000, against the build before the row, which differs from it in more than the row (two boots
    of each); a full-screen shader and a dragged window kept their frame rates within the boots'
    spread.
  - The row covers the driver branch of the 6th to 10th generation chips, 101.2111 to below 101.3000.
    Of it 101.2140 is measured, on one machine; no other version or chip is, and no fixed version is
    known. Intel's newer chips have drivers of higher numbers, which take no row.
  - It does not reach what the consumer submits to the device's queue itself, its presents among it
    (`Device::with_present_queue`), nor the GPU work of other programs on the machine; whether a wrong
    page comes beside those is not measured.
  - The device was lost there seven times in programs with several submissions waiting, once in one
    whose shaders only read. That the wrong pages are its cause is not shown, and neither is that the
    wait prevents it.
- A lost device whose driver answers every wait with success can have the command buffers of a
  submission alone in flight end `Completed` though their work never ran: those that have no
  timestamps (`Metrics::untimed_command_buffers`), and all of them where that driver also answers
  the read of their timestamps with success. The next submission meets the loss.
- A lost device is not recovered. After a loss, the device and everything made on it stay dead:
  its buffers, textures, heaps, pipeline states, queues and events, and every device address and
  resource ID it handed out. Every later commit ends `DeviceLost`. The consumer may make a new device
  on the same instance and make its resources again there; nothing carries over by itself, and an
  address or resource ID from the lost device names nothing on the new one. The one way to take a
  block at a recorded address is a device's capture and replay (Replaying a block's address), for
  the blocks that hold a `Block::capture_info`. A failed `vkQueueSubmit2` ends the
  device, but for an out-of-memory one whose retry or rt's own call after it goes, and so does a
  failed recording of rt's own, but for one out of memory once where rt records it again (see
  Queues, command buffers and events); `Device::loss()` names the call and result, and, at the
  runtime's own `ERROR_DEVICE_LOST` on a device that lists `VK_EXT_device_fault`, the driver's
  fault report as given (`DeviceLoss::fault`), each address placed among the runtime's own
  ranges (`DeviceFault::places`, under Fault reports), with each queue's last command buffers, how
  each retired and the pipeline states they set (`DeviceFault::recent`; on any device,
  `Device::recent_command_buffers`), and the consumer places the addresses among its own blocks and
  buffers. `Device::loss_timing` names when the loss came against the completion thread's last
  completion before it, how long the failing call was inside the driver where the runtime timed
  it, the frees in flight, and the ranges freed in the second before it, with or without a fault
  report.
- A recording call of rt's own command buffers that fails for want of memory twice still loses the
  device, and two do at their first such failure, where Metal would end one command buffer
  `OutOfMemory`: an upload's `vkEndCommandBuffer`, since rt holds no record of an upload's
  commands, which earlier calls recorded, to record them again, or to end only the command buffers
  they serve; and a call recording the moves a segment's checks find owed as the submit thread
  stages it, since it runs under the work lock, which the free of idle allocations takes, so the
  free cannot run before a retry.
- Command buffers of one queue that go in one submission, those committed while an earlier one of
  their queue runs and those committed and ready together as the submit thread stages the first,
  are reported complete together, at the last one's end, where Metal reports each at its own.
  Measured with the harness row `long_4cb` (four command buffers committed together, two runs in
  flight): on an RTX 2080, at about 12 ms of GPU time each, the third was reported with the fourth,
  about 12 ms after its own end, and the second 0.8 ms after its own at the median (25 ms at the
  90th percentile); on an RX 550, at about 7 ms each, the third about 7.7 ms late and the second
  0.9-1.4 ms at the median (15 ms at the 90th). The last command buffer's own report is not late: on
  the 2080 it came 97.2-97.5 ms after its commit. The harness prints each command buffer's lateness,
  from its `gpu_end_time` to its completed handler (`late_us`).
- Every queue's command buffers go to the device's one `VkQueue`, which takes one
  `vkQueueSubmit2` call at a time (Vulkan requires a queue's host access to be externally
  synchronized), all of them made by the device's one submit thread. A command buffer is
  scheduled (its status, its scheduled handlers, `wait_until_scheduled`) by that thread once it
  is free: its earlier calls have returned, whichever queue they were for, and so have the
  scheduled handlers it runs. So one long driver call, or one long scheduled handler, delays
  every queue's scheduling by its length (docs/API.md, accepted differences). Measured on an Iris Xe
  (RPL-P, Mesa's ANV): the device's first submission, one command buffer filling a new 256 MiB block
  192 times, spent 27 to 30 ms in the call, and another queue's command buffer whose wait that
  submission's signal met, committed 0.05 ms after it, was scheduled 0.02 ms after the call
  returned, where an Apple M3 Max schedules it while the signalling command buffer still runs. The
  call's time grows with the new block it is the first to use: 2.1 and 2.5 ms with a 1 MiB block,
  9.1 ms with 64 MiB and 28.4 ms with 256 MiB; the probe's later submissions spent at most 0.18 ms
  each.
- On the Mac host (KosmicKrisp, Mesa 26.3.1, on an Apple M3 Max under macOS 27.0.1), the first
  command buffer committed after an idle pause starts later the more memory the device holds,
  and the time it adds is spent in the driver's `vkQueueSubmit2`. Measured with a bare Vulkan
  program on a device of its own (no runtime code), one 256-byte fill committed after a 2 s pause,
  arms alternating, as p50 / p90 / max of commit to GPU start: with nothing held beyond its own
  objects, 8.49 / 10.74 / 11.06 ms, 0.18 / 0.31 / 0.71 ms of it in the call; holding 6
  allocations of 64 MiB, 18.45 / 23.88 / 24.44 ms, 12.32 / 14.66 / 14.68 ms of it in the call
  (14 each). An earlier run read 5.75 / 8.62 / 9.32 ms with nothing held, 8.12 to 9.43 ms at the
  median with 48 MiB held as 6 x 8, 48 x 1 or 1 x 48 MiB, and 20.55 / 25.73 / 28.43 ms with 6 x 64
  MiB, 14.03 / 20.80 / 22.27 ms of it in the call (12 each). After a 0.1 s pause the held 6 x 64 MiB
  cost nothing measurable: 0.77 / 0.85 / 0.86 ms against 0.79 / 0.86 / 0.87 ms with nothing held (12
  each). Read from the driver's source, not instrumented: each `VkDeviceMemory` is a Metal heap in
  one residency set of the device, added to the device's Metal queue, and every `vkQueueSubmit2`
  commits that set and calls its `requestResidency`. Metal itself pays a like delay for 384 MiB in a
  residency set added to a queue. In the same job, a Metal program holding 6 x 64 MiB in such a set,
  committed once and never requested, started the same fill 19.44 / 26.15 / 26.25 ms after its
  commit, whose call took 0.03 ms; requesting residency before each commit put 13.18 / 15.53 / 17.49
  ms in the calls and left the start at 20.96 / 23.74 / 26.46 ms; the same buffers in no set read
  7.85 / 9.29 / 11.52 ms, and an empty set 8.37 / 10.07 / 10.12 ms (14 each). A Metal 4 queue, the
  kind the driver uses, read alike: 18.86 / 23.09 / 23.35 ms with the set added, and 19.96 / 21.44 /
  25.25 ms with the request, 12.94 ms of it in the calls at the median. So at this size and pause
  the delay is Metal's own for bytes in a queue's residency set, where the driver keeps all of a
  device's memory; the driver's request in each submission moves it into `vkQueueSubmit2`, on the
  runtime's one submit thread (above). The machine was shared during every run: other sessions were
  active on it.
- A command buffer committed while another queue's long command buffers run waits behind up to
  two whole command buffers of that queue. A queue always has room for two submissions, whatever
  their GPU runs (Queues, above), and the runtime never cuts a command buffer, so the room's 16 ms
  bounds only work shorter than that. Counted, not timed, on lavapipe: a queue that commits three
  command buffers of 30 ms each holds two of them, 60 ms, on the `VkQueue` when an idle queue's
  command buffer is committed. The runtime takes no queue priority. On an Intel Mac (macOS 26.7.1),
  Metal's UHD 630 also runs the later command buffer after the running ones in commit order (167 to
  222 ms later) when no queue is marked, and starts it 0.4 ms after its commit beside the running
  command buffer when the busy queue is marked to a lower GPU priority (8 of 8); its Radeon Pro
  5300M ran both queues' work at once.
- A commit copies the ranges named of Managed buffers, and new buffers' first bytes, into their
  device copies in pieces of at most 16 MiB, on every device: a fixed bound. Each piece but the last
  is a submission of its own ahead of the command buffer, two of them in flight, and counts as 16 ms
  of GPU run; the last goes with the command buffer. So another queue's command buffer waits on the
  GPU behind two pieces at most, but for one that names a buffer of the copy, or waits on a fence
  that the copying queue updates: ahead of that one the whole copy goes. A command buffer of another
  queue that reaches such a buffer at its address and names it to no encoder (`use_resource`) may run
  before the bytes arrive. A 1 ms frame committed every 16 ms waited, from its commit to its end on
  the GPU, at worst, and the copies ran beside it and with no frame beside them (the middle of 12
  blocks, with the lowest and the highest):

  | 256 MiB named again and again, two command buffers in flight | the frame's worst wait | the copies beside frames | the copies alone |
  |---|---|---|---|
  | RTX 2080 (NVIDIA 620.85.02), whole | 203.3 ms (202.8 to 330.6) | 2.64 GB/s (2.49 to 2.65) | 2.65 GB/s (2.64 to 2.65) |
  | the same, pieces of 16 MiB | 13.9 ms (13.5 to 54.6) | 2.51 GB/s (2.29 to 2.52) | 2.63 GB/s (2.63 to 2.64) |
  | RX 7900 XTX (RADV, Mesa 26.3.2), whole | 75.7 ms (73.9 to 75.8) | 7.11 GB/s (7.10 to 7.12) | 7.15 GB/s (7.15 to 7.16) |
  | the same, pieces of 16 MiB | 5.5 ms (5.0 to 6.3) | 6.84 GB/s (6.77 to 6.91) | 7.06 GB/s (6.98 to 7.12) |

  So for the frame's shorter wait a large copy alone pays about one percent of its speed (0.7 on the
  RTX 2080, 1.3 on the RX 7900 XTX), and one beside frames four to five percent (4.9 and 3.8), on
  the two cards measured. The longest waits on the RTX 2080 are all in the first copies after four
  seconds without any: 54 ms behind pieces and 307 to 331 ms behind whole copies, for a cause not
  found. In a program that cuts its copies itself, three or four pieces in flight, two of 32 MiB or
  one of 64 MiB copied at most 2.6 percent faster than two of 16 MiB, and the frame waited at least
  1.4 times as long.
- A command buffer that waits for an event's value runs after the whole command buffer that
  signals it, not just after the signal. The signaller's later segments reach the one `VkQueue`
  ahead of the waiter, and the barrier ending each segment orders every later command after them.
  So a wait that a signal early in another queue's long command buffer meets, or that a host set
  meets while such a command buffer runs, stalls for the rest of that command buffer. Metal's
  documented order asks only that the waiter run after the signal. Measured with a command
  buffer on one queue that runs a short dispatch, signals an `Event` and then dispatches for about
  100 ms, and a command buffer on another queue, committed after it, that waits for the signal
  and then runs one short dispatch over buffers of its own, five rounds each. The waiter started
  this long after the signal, in every round within 0.11 ms of the signalling command buffer's
  end:
  - 99.2 to 100.8 ms on an RTX 2080;
  - 99.6 to 99.7 ms on a Radeon 780M with RADV;
  - 28.8 to 46.0 ms on an Iris Xe with ANV, where the signalling command buffer ran 28 to 46 ms;
  - 110.5 to 110.9 ms on lavapipe, with the waiter over the signaller's buffers.

  Waiting instead for a `SharedEvent` that the host set just after both commits, the waiter
  started when the other command buffer ended: 100.9 to 101.0 ms after the set on the RTX 2080,
  100.5 to 101.4 ms on the 780M, 28.5 to 29.0 ms on the Iris Xe and 110.3 to 111.0 ms on lavapipe.

  An Apple M3 Max (macOS 27.0.1) runs the waiter beside the signalling command buffer instead. In
  the same two shapes, with about 100 ms of spins after the signal, the waiter ended 0.01 to 0.08
  ms after the signalling command buffer started, and 0.13 to 0.15 ms after the host's set
  (`crates/metal2vulkan-conformance/probes/cross_queue_event_stall.m`).
- A `set_signaled_value` made inside a command buffer's scheduled handler, or one that cannot
  allocate the memory for them, does not send the commands the CPU set of indirect command buffers
  since the last commit: a command buffer committed before they were set, which the value lets go,
  runs the commands as they stood at its commit. They go with the next commit.
- On NVIDIA each submission pays the driver's latency per submission. The runtime submits each
  command buffer as soon as it can, with those of its queue already committed and ready behind
  it, so short command buffers committed back to back reach the GPU in several submissions where
  the submit thread stages one before the next is committed, and each submission boundary leaves
  the GPU idle for about 20-25 µs on an RTX 2080 (harness row `frame_5cb`: five short command
  buffers a run, two runs in flight).
- One command buffer whose own GPU run passes the driver's job timeout still ends there: the
  runtime does not cut a command buffer's work into shorter jobs, and joins none to it (the
  grouping bound above). Linux's amdgpu ends a job past its timeout, 2 s by default (Linux 7.3.3),
  and resets the ring, where Metal runs the command buffer within its own watchdog's longer bound.
- On a device without clock calibration, GPU times are placed by its completions, each later than
  the GPU's own by up to the time the completion thread took to see a completion, and earlier by
  no more than the clocks' drift over 100 ms, never before the command buffer's kernel times allow
  (Queues, command buffers and events). Two command buffers of one queue that the runtime saw
  complete apart can then be reported overlapping, or a later one starting before an earlier one's
  end, though the GPU ran them in turn, by up to the difference of two completions' latencies; each
  span is exact (`gpu_end_time - gpu_start_time`).
- With clock calibration, too, two command buffers of one queue that the runtime saw complete apart
  can be reported so, by up to the error of the pairing that placed the earlier one: a completion
  that shows the pairing late moves it for the command buffers placed from then on alone. On a
  Radeon 780M (Mesa 26.3.2) one of three command buffers of one submission, which each signal a
  progress value of its own, was reported starting 114.9 µs before the one ahead of it ended. On
  the GPU's own counter each starts no earlier than the one before it ends. Metal's headers state
  no order between two command buffers' `GPUStartTime` and `GPUEndTime`. An Apple M3 Max (macOS
  27.0.1) reported none of 2,760 neighbours on one queue that wrote one buffer overlapping, and
  1,255 of 1,840 that shared no resource, by up to 3.4 ms (probe `command_buffer_time_order.m` in
  the conformance crate); it ran a queue's later command buffer, which shared nothing with the 64
  before it, ahead of 34 of them (probe `cross_queue_burst_turns.m`, `same-queue`).
- A command buffer that ends with `CommandBufferError::InvalidResource` and has nothing for the
  GPU (its commands are those the runtime records nothing for, with no event wait and no event
  signal) reports the GPU times of a command buffer that does no work: its start and end one time,
  the later of its queue's last GPU end and its kernel end. Metal's answer for such a command
  buffer is not measured: every command buffer measured to end with an error reported positive,
  ordered GPU times (a protection violation and an invalid input, after the GPU ran some or all of
  their encoders; a memoryless texture's blit, none of whose command buffer's fills landed, in the
  conformance case `command-buffer-error-times`), and `MTLCommandBuffer.h` gives 0 for one that
  "has not started".
- A command buffer can complete with no GPU times, its `gpu_start_time` and `gpu_end_time` 0,
  where Metal reports the times of every command buffer that completes.
  `Metrics::stamps_not_available` counts those whose timestamps are not available when the
  submission signals: one the device cancelled at a reset, or a driver that makes timestamps
  available only after the signal. A signal says nothing about a query's availability: Vulkan
  defines a dependency on the timestamp writes only for a read with `VK_QUERY_RESULT_WAIT_BIT`,
  and the completion thread reads without it, so it never waits on a query.
  `Metrics::untimed_command_buffers` counts those that found every pair of the device's
  timestamp pools taken where the device then refused a new pool; once it refuses one the
  runtime asks for none for a second. A caller that reads no GPU time of a command buffer can make it
  so itself (`CommandQueue::untimed_command_buffer`, which has no Metal counterpart), and spares
  the two timestamps' cost (below). Its queue learns no expected GPU run from an untimed command
  buffer (Queues, command buffers and events): it counts at the run the queue last learned, or
  at 4 ms where the queue has learned none, and at most four join one submission while no timed
  one of the queue retires. The device tests, the harness and the replay player report both
  counts. Vulkan states no most queries a pool may hold or most pools a device may make; the
  runtime's 4,096 a pool is the smallest met: Mesa's Apple-GPU driver makes each pool a Metal
  counter heap, of at most 4,096 entries and at most 32 live in a process, so there at most
  43,680 command buffers of a process are timed at once, fewer where other devices of the
  process hold heaps.
- GPU start and end times are the device's timestamps. On Mesa's Apple-GPU driver a timestamp
  reads the end of the Metal encoder that holds it: the driver writes it with Metal's relaxed
  timestamp granularity into the compute encoder open there, which holds the compute and blit
  work up to the next render pass. So a command buffer's `gpu_start_time` is the end of its
  compute and blit work before its first render pass: one with no render pass reports
  `gpu_start_time` equal to its `gpu_end_time`, a length of zero, and one that dispatches before
  its first render pass reports a start after those dispatches; so too does one whose copies go
  ahead of its first render pass (Render encoders). Its `gpu_end_time` is its work's end. Measured
  on an M3 Max with Mesa 26.3.1, in Vulkan alone, around a 16 ms dispatch: two timestamps read one
  value with a pipeline barrier or a buffer fill between them too, 43-56 µs apart with an empty
  render pass after the dispatch, and the end one came 51-213 µs before the host's calibration
  after its fence wait. Vulkan allows it: a timestamp may be latched at any logically later stage.
  The two timestamps
  also cost each committed command buffer about 93 µs there: on an M3 Max with Mesa 26.3.1, a
  burst of command buffers of two dispatches each took 122-124 µs a command buffer with them and
  29.5-29.8 µs without. The driver writes a timestamp outside a render pass with a one-thread
  dispatch in a compute encoder, making the encoder where none is open, and resolves each on the
  GPU as the encoder ends. On NVIDIA's driver 620.70.06 the start timestamp costs a command
  buffer about 2.6 µs and the end one about 0.3 µs: on an RTX 2080, a burst of 2,000 command
  buffers of one dispatch each took 23.88 µs a command buffer with the start alone, 21.57 with
  the end alone and 21.29 with neither, medians of 40 runs. Writing the start at the
  bottom-of-pipe stage costs the same, 23.68.
- On lavapipe a command buffer's completion waits for all the device's later work, of every
  queue: the driver's read of query results waits for the whole device to idle
  (`lvp_GetQueryPoolResults`, with or without `VK_QUERY_RESULT_WAIT_BIT`), and the completion
  thread reads each command buffer's two timestamps before its completed handlers run, and each
  upload's and copy-in's as it retires. A short
  command buffer committed beside another queue's long one completes once the long one ends.
  Measured with Vulkan alone on Mesa 26.2.6: a read of a completed submission's timestamps
  returned 500.4 ms later, once a later batch that waited on the host could run. It delays and
  never hangs: the runtime submits no wait that only the host can meet (it holds such a segment
  on the host), so the device always reaches idle. A command buffer waiting on an event that
  another queue's completed handler set completed 2.2 ms after its commit there.
- A command buffer retires only once a host wait has seen its submission's progress value: with one
  value pending the completion thread asks only that wait, and with more, where the semaphore's
  counter read runs ahead of the wait, `Metrics::waits_behind_counter` counts the round, and nothing
  retires until the wait agrees.
- On NVIDIA's Linux driver 620.70.06 (an RTX 3090), a process that makes and destroys a Vulkan
  instance and a device over and over gets `VK_ERROR_INCOMPATIBLE_DRIVER` from its 27th
  `vkCreateInstance`, with no runtime in the process: a bare loop made and destroyed 26, twice
  alike. `Instance::new` fails there too. The runtime destroys each instance and device it makes:
  under the validation layer on lavapipe, 36 device tests in one process made 34 instances and
  destroyed 34, made 36 devices, and left no object undestroyed.
- Values the runtime reads back from GPU-written memory decide nothing beyond the reading command
  buffer's own results (`src/readback.rs`; a rule test holds every such read there). The sites:
  the two timestamp queries of a command buffer, which decide only its `gpu_start_time`, through
  arithmetic defined for every value and never later than its `gpu_end_time`, read with no wait
  once a host wait has seen its submission's progress value, so a pair the device never
  wrote (a submission it cancelled at a reset) reads as no times at once; and
  `Texture::get_bytes`'s copy out of its staging span, whose bytes reach only the caller's
  buffer, at offsets and lengths from the call's checked region. The parameter ring
  and an indirect dispatch's arguments are read only by the GPU: the runtime writes the ring and
  never reads it back, and never reads the arguments.
- Guest processes are not isolated from each other. One device serves every guest process, and
  shaders use raw device addresses, so a guest shader can read and write any memory on the
  device: other processes' buffers and textures, and the host's own resources there. The runtime
  does not isolate processes: one guest process can read and overwrite another's Shared buffer,
  Private buffer and texture through addresses and resource IDs it makes up, with no fault. The
  consumer treats every byte on the device as
  guest-writable and keeps nothing there that it parses or trusts.
- On NVIDIA, a GPU fault in a guest's kernel hangs that command buffer's completion, where Metal
  ends it with an error. A fault (an access to an address nothing maps) loses the device on NVIDIA's
  driver and on RADV, and one device serves every guest process, so every guest's later work ends
  `DeviceLost`; a second Vulkan device, such as another process's, keeps running. NVIDIA's driver
  (620.70.06; an RTX 2080 and an RTX 3090) tells only a later submission or `vkDeviceWaitIdle`: the
  faulting submission's semaphore never signals, and an unbounded wait for it had not returned after
  60 s. A wait on the faulting work returns only after something submits on the device: a later
  submission meets the loss, the completion thread wakes, and everything ends as a loss, so every
  guest process sees the device lost. A submission soon after the fault may still succeed: where
  the fault leaves a context hung, a submission can succeed until the driver's own context-switch
  timeout, which on an RTX 3090 came 4.3 s after the fault in one play and 10.1 s in another. The
  runtime does not leave that to the guests. When the oldest work in flight has completed nothing
  for 5 s, the completion thread sends one command buffer that does no work (one barrier), and
  another each 5 s until something completes; while the device completes work it sends none. A loss
  its call answers ends the work as any other does. `Metrics::loss_asks` counts them, and work that
  runs longer than 5 s takes one behind it for each. This is the one check that runs beside the
  program's work (ruled 12-23), on every device. Work a queue holds for room goes too, after
  15 s with nothing completed (Queues, above). RADV (a 780M and an RX 7900 XTX)
  signals the semaphore within about 2 s and refuses the next submission; Intel's Windows driver (a
  UHD 630) does so at once; ANV (an Iris Xe) takes the store with no fault. On RADV (a 780M), the
  command buffers of the submission a reset cut can report completed, since the reset signals its
  semaphore before any call reports the loss: the loss is reported by the next call, where Metal
  ends the faulting command buffer with an error. On a device whose driver reports no loss for
  such a read, it can stall the device with no error, and the runtime's waits end only on a loss
  the driver reports: on an RTX 3090 a read of freed memory hung its context (Xid 109) for 10
  minutes with no loss reported until its process was killed. The runtime refuses a kernel that
  stores through a pointer to an address nothing maps, and took a store 64 TiB past a buffer without
  a fault. A bad address that faults ends the GPU's work for every guest process on NVIDIA and RADV:
  the consequence of one device and direct addresses.
- A pointer the guest supplies, loaded from memory or made from an integer, is a device address
  used as given: no binding bounds its accesses. A null pointer, and a member of one up to 64 KiB
  past it, is the exception on every device (docs/API.md, section 5): a load there reads zeros
  and a store or an atomic does nothing (an atomic answers 0). Its measured cost, frame GPU time
  of two card replays alternated with the form before it, is -0.33% to +0.88% a stream (+1.80%
  the worst run, an Iris Xe) on an RTX 3090, an Iris Xe, a Radeon 780M and an RX 7900 XTX. Metal
  leaves an access through one that names no live buffer undefined; past 64 KiB here it reads or
  writes whatever the device holds at that address, or faults, and a fault ends as the device
  ends it, up to a device loss that every guest process shares (above). What is bounded is a
  buffer argument's access at a byte offset that is not a translation-time constant, and a load
  the translator makes where the program did not run it: outside its buffer a load reads zero and
  a store does nothing (below). Any other access at a constant offset is not checked.
- No guest word indexes a set 1 array past its length. A slot's texture or sampler, and a
  constexpr sampler, are read at the runtime's own placement (texture indices 1 to 65,535, sampler
  indices 1 to 3,999; a placement outside them is refused). An argument buffer's texture is read at
  its resource ID's index masked to its low 16 bits, read or sampled, and an argument buffer's
  sampler at its resource ID's index where that is below 4,000 and at element 0 (the default
  sampler) otherwise, so a bad ID reads an element of the arrays, never one past them. Metal leaves
  a resource ID that names no live resource of the access undefined: an index within an array that
  no live object owns reads its null descriptor or default sampler, with no fault.
- An indirect dispatch's threadgroup counts are the GPU's to read, so a count above the device's
  `maxComputeWorkGroupCount` is not refused; Vulkan leaves such a dispatch undefined. A direct
  dispatch past it is split into dispatches of at most that many, each told its first
  threadgroup, all recorded in the call. One of more than 1,048,576 such pieces is
  `Limit::DispatchPieces`, before anything of it is recorded: without a bound, a grid of 32-bit
  counts along two axes is 4.3 × 10^9 of them. Any count along one axis is within it (65,537
  pieces at 65,535 threadgroups each, the least Vulkan lets a device take), and so is a kernel
  whose private arena leaves one threadgroup a piece (below), up to 1,048,576 threadgroups. Metal
  states no limit there.
- `setBytes` data up to 64 KiB is copied into one ring chunk. Metal documents the call for data
  under 4 KB; an Apple M3 Max takes 16 KiB and ends the process from 32 KiB on. Here longer data
  works too, and past 64 KiB takes a block of the ring's memory type of its own, allocated in the
  call (`Metrics::ring_block_allocations`) and freed by the block-maker thread once its command
  buffer retired; a kernel on a device that binds constant buffers reads such a copy through its
  storage-buffer variant, as it reads any copy past 64 KiB. Data longer than a buffer
  (`MAX_BUFFER_LENGTH`) is `Refusal::BufferTooLong`.
- A buffer argument bound to nothing reads the nil buffer: 64 KiB of zeros, one ring chunk the
  device keeps from its first such dispatch or draw, its address the argument's pushed value, as
  Metal's nil buffer reads zeros. Its pushed buffer is 0 bytes long, so every checked access of
  it (below) is outside. Reads past the 64 KiB and writes through a nil argument at a constant
  offset aren't covered, but for a load the translator makes where the program did not run it
  (below), which is checked.
- A buffer argument's access at a byte offset that is not a translation-time constant is checked
  against its buffer, from the buffer's start to its end, as Metal's domain is the buffer: a
  dispatch or draw pushes, beside the argument's address, the bind offset and the buffer's length
  (a draw's `set_bytes` copy: 0 and its length; a kernel's: 0 and its bound, Bound kernel buffers;
  nil, and a bind offset past `MAX_BUFFER_LENGTH`: 0 and 0). An offset before the bind offset reads
  and writes the buffer's bytes there. Outside the buffer, a load reads zero, from zeros the
  device keeps in a ring chunk of their own, taken at the first dispatch or draw that checks a
  load, which nothing is bound to and nothing writes; a store or an atomic does nothing, and an
  atomic answers 0. The offset checked and reached is the access's low 32 bits, read as signed, so
  one that does not fit them may reach another byte of the buffer, and none outside it. This holds
  on every device, but not for the buffer slots an indirect command holds of its own, whose accesses
  are checked against nothing, as those through a pointer loaded from memory are (below). A load the
  translator makes where the program did not run it is checked too, at any offset: a kernel's load
  of a `constant T&` argument's object made in its entry block, ahead of the branch it stood behind,
  and a load of a branch's arm that Metal's backend speculates, each of which a thread may run where
  the guest bound the argument short or not at all. Any other access at a constant offset is not
  checked, before the bind offset or past it: a draw or dispatch that binds a buffer shorter than
  the function's constant-offset accesses to it meets the device's own out-of-bounds behaviour, and
  where nothing maps there that is a fault, which loses the device on NVIDIA's driver and on RADV
  (above). An access through a pointer loaded from memory or made from an integer is not checked
  against a binding either: no binding bounds it, and only the null floor (above) holds it. The
  check's measured cost, in GPU time and in cold pipeline makes, is in docs/API.md, section 5
  (`PushField::SlotBounds`). A kernel on a device that binds its buffers (Bound kernel buffers)
  carries no such check on its views, which its pipeline's robust buffer access 2 contains; the
  check stays, by structure and not by device, on four kinds of its slots, which keep their
  addresses: one a wide pointer may reach, one a typed atomic reaches, one the stage-in fetch reads,
  and one the dispatch binds at a multiple of 4 below its argument's alignment, and on its views'
  atomics. Every render stage pays it, and so does every kernel on a device without the form:
  lavapipe, the UHD 630's Windows driver and the 780M under AMDVLK 2025.Q2.1 among the lab's.
- A dispatch's threadgroup memory, the kernel's own and the lengths set, each rounded up to 16
  bytes, is at most the device's `maxComputeSharedMemorySize` (`Limit::ThreadgroupMemory`), where
  Metal's is its `maxThreadgroupMemoryLength`, which `Device::max_threadgroup_memory_length`
  answers with room for a partial threadgroup's vote word. A kernel's access past its threadgroup
  memory stays inside the module's workgroup memory: a store past it meets the arena's sink, or,
  past a local array the translator holds as a typed object, that object's, and a load's value is
  unspecified (docs/API.md, "Threadgroup memory", in section 3 and in the accepted differences).
- Each threadgroup memory length set is then rounded up to a multiple of 512 bytes, where the
  device's limit holds every one so rounded, and else none is; 0 stays 0. A program may set a
  threadgroup memory length a little below what its kernel reaches. AMD's GFX7 to GFX12 hand the
  memory out in steps of 512 bytes (LLVM 23.1.5, `LDS_SIZE`), so there the kernel reaches the rest
  of the step, where past the length it would meet the sink here. The rounding changes no refusal
  and no answer: the limit above counts the lengths rounded to 16. A length whose step passes the limit
  runs at its own bytes, and a function's own threadgroup variables are not rounded, as no call sets
  their sizes. Tests: `tests::threadgroup_step`.
- A threadgroup access whose index the translation does not prove in range at the dispatch's
  threadgroup size and threadgroup memory lengths (docs/API.md, "Threadgroup memory", names what
  it reads the proof from) is contained, and the containment costs GPU time. A typed threadgroup
  object's flat index takes one `umin` to the object's sink leaf, and an arena access one `umin` to
  the arena's sink; a proven index stays bare. Against
  the same kernels without containment, on the harness's `threadgroup_scan` row (`block_scan`'s
  `sums[256]`, a typed object) and its `group_sums` kernel run as a one-off row at a 1,024-byte
  `[[threadgroup(0)]]` length (the arena), GPU p50 over three alternated rounds: the RTX 2080
  +1.1 to +2.0% and -8.5 to -9.2%, the Radeon 780M within 0.1% in two rounds and +5.4% in one,
  whose p10 is +0.3%, and within 0.1%, the Iris Xe +4.0 to +4.3% and +13.3 to +13.4%, and the
  RX 7900 XTX +5.2 to +8.3% and +16.9 to +19.6%. On the `threadgroup_scan` row alone, against
  the build before containment, the lower GPU p50 of two harness processes each: the RTX 3090
  +3.2% (NVIDIA 620.70.06, Linux) and the RX 550 +5.3% (RADV, Mesa 26.2.6, Linux). The XTX's
  compiled code shows the cause: the clamp sits in each access's address chain, and the arena's
  clamped loads no longer pair into the driver's two-address LDS loads.
- Threadgroup memory, a function's declared threadgroup variables and its `[[threadgroup(n)]]`
  arguments, reads zero in every threadgroup until the program writes it, as an Apple GPU reads it
  (the translator's null initializers, docs/API.md, "Threadgroup memory before the program writes
  it").
- On the Intel UHD 630 under Windows (driver 101.2145), a kernel whose thread memory is in the
  private arena can return 1 or 2 wrong results in 512 from one long dispatch of its whole grid,
  intermittently: 2 failing runs of 31 alone at one build and 0 of 31 at the next, and 1 failing
  suite run of 11. No other device the suites run on shows it, no split dispatch has shown it, and a
  kernel that checks each of its reads met no wrong one in 5 runs. The cause is not found.

## Compute encoders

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
  usage the kernel's access there asks is `Refusal::TextureUsageAtSlot` (Textures: Texture slots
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
  slot is reached at its address, on a device that binds kernel buffers too. An indirect command
  buffer of dispatches is refused at its making, so none holds such a slot. Test:
  `tests::opencl_arguments`.
- `set_stage_in_region` (`setStageInRegion:`) sets the region a kernel's `[[grid_origin]]` and
  `[[grid_size]]` read, pushed at each later dispatch. A dispatch of a kernel that reads it on an
  encoder that set none is `Gap::NoStageInRegion`: what Metal's kernel reads then is not
  established. A kernel's `[[stage_in]]` attributes, under its descriptor's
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
  indexes at run time: Metal holds such a kernel's thread memory itself) keeps it in the runtime's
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
  them, and `private_arena_allocations` the takes that allocated. An indirect dispatch of such a kernel
  is `Gap::IndirectPrivateArena`: the GPU reads its counts, so the runtime can neither size its
  arena nor split it.
- The program-scope constants of a function of any stage, where they are 4 KiB or more together, and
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
- `use_heap` is `useHeap:`, for the block a heap's memory is: the command buffer keeps the block
  until it retires, as it keeps a used buffer's block, so a heap given back while the work runs
  stays valid under it. It declares no access (Metal states no retention for it; keeping is the
  safe reading). It is a first use of each texture of the heap placed over another resource's
  bytes and not yet moved from undefined (Textures), which a kernel may reach next through an
  address: those move there.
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
  own; `docs/API.md` section 10 says which. A function kernel's argument of 8- or 16-byte
  alignment bound at a multiple of 4 is not refused: plain Metal reaches each element at its own
  address there, and the dispatch runs the state's variant that holds those buffers to 4
  (`LoweringInputs::word_bound_buffers`), lowered at its first such dispatch and kept in the
  device's map of contents under the state's key with the mask of those slots, and by the state
  among the last two it took. The variant
  holds a buffer a 64-bit atomic may reach to 8, and refuses it off a multiple of 8. A kernel the
  consumer compiled has no variant and refuses such a bind. A draw takes such a bind of its
  vertex or fragment function the same way (render encoders).
- Parameters: fields in the push window, `[0, W)`, are pushed, `W` the device's
  `maxPushConstantsSize` up to 256 bytes (`DeviceProfile::push_window`: 256 on every lab device,
  128 on a device that reports Vulkan's least): the dispatch region and up to 24 buffer addresses
  below the kernel's tail at 256 bytes, 8 at 128 (`docs/API.md` section 5), each
  kernel pushing only the bytes it reads.
  Fields past the window go to a 16-byte aligned block in the parameter ring, whose address is a
  field in the window. A kernel whose buffers' bounds do not all fit beside its addresses rings one:
  one of 12 buffers pushes all of its fields, and one of 24 or 30 pushes 22 addresses beside the
  block's. `Counters::metrics`' `ring_writes` counts each block and each `set_bytes` copy. A
  dispatch after one of the same pipeline and argument tables fills only its grid's region, its
  stage-in region and its private arena's address again, and takes the block the last one wrote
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

## Blit encoders

- `CommandBuffer::blit_command_encoder` is `blitCommandEncoder`. While it is open it holds the
  command buffer's recording, as a compute encoder does.
- `copy_from_texture` is `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:`
  `toTexture:destinationSlice:destinationLevel:destinationOrigin:`, a `TexturePlace` holding each
  side's slice, level and origin. It records one `vkCmdCopyImage` between the two images, at once,
  with nothing staged and no byte copied beyond the region. Both textures have one pixel format
  and one sample count, as Metal's validation requires; a compressed region is whole blocks or
  reaches the level's edge on both sides, and whole blocks may end inside the level's last block
  past its edge, as Metal copies the one 4 x 4 block of a level of 4 x 2 texels whole where
  Apple's page asks for the size clamped to the edge (probe `compressed_copies_of_small_levels.m`
  in the conformance crate): the command's extent stops at the edge, both sides' at the same
  one. A 3D texture's image copies into or out of a 2D slice. A format of depth and stencil both
  copies its pixels whole, as Metal's copy takes no plane option: each region names both
  aspects. A size of 0 on an axis a texture lacks copies one
  texel there; on another axis the copy copies nothing.
- `copy_from_texture_slices_and_levels` is `copyFromTexture:sourceSlice:sourceLevel:toTexture:`
  `destinationSlice:destinationLevel:sliceCount:levelCount:`, the source's slices and levels two
  ranges, and `copy_from_texture_to_texture` is `copyFromTexture:toTexture:`: every slice and
  level both textures have, the first level of one paired with the other's level of its size, as
  `MTLBlitCommandEncoder.h` computes them, and a cube's six faces counted as slices, as an Apple
  M3 Max copies them (probe `whole_surface_copies.m` in the conformance crate). Each is one
  `vkCmdCopyImage` of a region a level, its layers the slices, between one copy's two barriers,
  which move every slice and level: a cube of ten levels takes 2 barriers, where a copy of each
  face and level takes 120. Within one image, of one level and slice, and, where either texture
  lies in a heap, while two resources of one heap share memory on the device, each level and
  slice is a `copy_from_texture`. Slices
  of one texture onto its own hold what their source held before the call, as the M3 Max leaves
  them. Counts of 0 copy nothing, wherever they start, as plain Metal does. Every slice and level
  is checked before one is recorded. Refused, as Metal's header and its validation layer rule
  them out: a slice or level past either texture's (`Refusal::TextureRegion`), two formats or two
  sample counts (`Refusal::TextureCopyMismatch`), and two levels of unlike sizes or two textures
  of which neither has a level of the other's first size (`Refusal::TextureCopySize`, whose doc
  has what plain Metal does there).
- A copy records two barriers. The first moves each texture's level and slice from its home
  layout to the transfer layout after every earlier command, and makes every earlier write visible
  to every later command; it pays a barrier an encoder owed, and the hazard sets start again. The
  second moves them home once the copy has run. Where the copy wrote an image whose memory is its
  own, it names the copy's images alone, moved or not, as the barrier after a pass does (Render
  encoders). Where it wrote a buffer, or a texture placed in a heap, over a buffer in place, of a
  surface or of an import, it holds one global memory barrier beside the image barriers, so its
  writes are visible to every later command through any resource over the
  same bytes, a heap's aliases among them, not through the image alone (Vulkan's memory aliasing
  asks a barrier between two aliases' uses to reach every byte they share). A copy so needs no
  hazard tracking and leaves none: a command buffer of one copy that moves a texture has three
  barriers, the segment's end among them. Where the first would move no image and every earlier
  command is ordered already, behind another copy's second barrier or as the command buffer's first
  command, it is not recorded: N copies in a row have N + 1 barriers after other work. Copies
  between buffers that share no byte any of them writes run between one pair (below). The encoder
  owes nothing at its end.
- A texture of `Memoryless` storage on either side of any blit, of any size, and its mipmaps of
  more than one level, record nothing and fail the command buffer with
  `CommandBufferError::InvalidResource`, as plain Metal fails it (`MTLResource.h`: "Blit
  operations are disallowed"; Textures above).
- Refused: textures of two
  pixel formats or two sample counts, which Apple's page for the copy rules out and whose copy the Macs answer apart (`Refusal::TextureCopyMismatch`, whose doc has
  the measured rows), and what Metal's validation refuses, a region outside either texture or off
  its block grid (`Refusal::TextureRegion`), a size past the block the level's edge rounds up to
  among them (8 x 4 at a level of 4 x 2, which the validation layer stops and plain Metal answers
  differently by each call). A size of no whole blocks that stops at the source level's edge
  and inside the destination's level is off the destination's grid too: 4 x 2 texels of a
  compressed level of 4 x 2 into the second block of a level of 8 x 4, the size Apple's page
  asks for. It stays refused for three facts:
  - the validation layer stops it ("size.height(2) must be a multiple of MTLPixelFormatBC1_RGBA
    blockHeight(4)"), though Apple's page asks for the clamped size;
  - plain Metal lands the block by no one rule: from a level of 4 x 2 at the block the copy
    names, from a level of 2 x 1 at the level's first block (probe
    `compressed_copies_of_small_levels.m`, an Apple M3 Max);
  - Vulkan's prose asks a region of no whole blocks to match each image's edge ("Copy regions
    for each image must be aligned to a multiple of the texel block extent in each dimension,
    except at the edges of the image, where region extents must match the edge of the image"),
    though in Vulkan 1.4.366 only the source's extent has a valid usage of that
    (`VUID-vkCmdCopyImage-srcImage-01728`), and the destination's extent is bounded only by its
    level (`VUID-vkCmdCopyImage-dstOffset-00150`).
- A copy between two multisample textures copies every sample of the region's texels, by one
  `vkCmdCopyImage` between two images of one sample count.
- Not built (`Gap::TextureCopy`): what one `vkCmdCopyImage` in the floor does not make (one
  pixel format held in two Vulkan formats by the textures' usages, a 1D
  texture with another type, and whole blocks that end inside one level's last block past its
  edge and not inside the other's, as the 4 x 4 block of a level of 4 x 2 texels into a level of
  8 x 4, which plain Metal copies whole: one extent stops at one image's edge alone).
- Within one level and slice of one image (a texture into itself, or a texture and its view,
  which shares its image), regions apart copy with one `vkCmdCopyImage`, that subresource in the
  general layout: one barrier moves it there and one home, the same three barriers as any copy.
  The same region copies nothing and records no command, every texel already its own.
- Overlapping regions there, which Metal leaves undefined (Apple's `copy(from:...to:...)` page:
  "unexpected behavior"), copy as if the source were read whole before any texel is written,
  which is what an Apple M3 Max gives. No `vkCmdCopyImage` reads a texel it writes, so the region
  is cut into slabs along one axis it is shifted on, the axis that takes the fewest. Each slab is
  no thicker than the shift there, and the slab at the far end of the shift goes first. Each slab
  is one `vkCmdCopyImage`, with a barrier between two slabs. A shift of one texel takes
  one slab and one barrier per texel of the region's extent on that axis.
- Regions of two textures in place over one buffer whose bytes meet copy the same way, each shift
  that from a destination row to a source row on its bytes, by the row pitch the device reports
  for the linear images: in rows along y, in whole texels along x. Regions on the same bytes copy
  nothing. Where the rows meet shifted both ways, or not shifted, along each axis (a destination
  row across the end of its own source row and the start of the next, or rows of two pitches),
  no cut along one axis keeps the order, and the rows go one at a time: each before every row
  whose source its destination lies on, the last row first where each destination row lies on a
  source row after its own, else the first. A row whose destination meets its own source is cut
  across in slabs no wider than the shift between the two, the far end first; a row on its own
  bytes copies nothing. Each row's slab is one `vkCmdCopyImage`, with a barrier between two.
  Where one destination row lies on a source row before its own and another on one after its own
  (rows of two pitches that cross), no such order is taken, and the copy is
  `Gap::OverlappingCopy` (below).
- Two textures whose memory meets where one is placed in a heap (`Device::new_heap_texture`) are
  aliases. Metal's validation layer takes a copy between aliases in a placement heap only of
  entire texture surfaces (`copyFromTexture:toTexture:`, `copy_from_texture_to_texture`), or
  between two linear textures of one row stride, which are the textures in place above. So a copy between two heap textures that is not a whole level into a whole level, and
  any copy between a heap texture and a texture in place over a buffer, is refused
  (`Refusal::AliasingCopy`), as Metal's validation stops it: "blitting between aliasing resources
  is defined on a placement heap only when using a blit method copying entire texture surfaces,
  or when copying between buffers", and "... only when both textures are linear and have the same
  bufferBytesPerRow value" (an Apple M3 Max, macOS 27.0.1, probe `overlapping_alias_copies.m` in the
  conformance crate). A whole level into a whole level between two heap textures is
  `Gap::OverlappingCopy` (below). Two slices or levels of one heap texture are one image's, and copy
  as any texture's.
- `copy_from_buffer` is `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:`
  `sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:` and
  `copy_from_texture_to_buffer` is `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:`
  `sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:`, a
  `BufferLayout` holding the offset and the two strides. `copy_from_buffer_with_options` and
  `copy_from_texture_to_buffer_with_options` are their options forms, a `BlitOption` naming the
  aspect a copy of a depth and stencil format moves (`MTLBlitOptionDepthFromDepthStencil` or
  `MTLBlitOptionStencilFromDepthStencil`, which Metal takes of a format of that aspect alone too),
  one region of that aspect; the forms without an option are those of `None`. A compressed
  region takes whole blocks ending inside the level's last block past its edge as
  `copy_from_texture` does, each way: plain Metal copies the block of a level of 4 x 2 texels at
  4 x 4 from a buffer too, where Metal's validation layer stops it (`(destinationOrigin.y +
  sourceSize.height)(4) must be <= height(2)`), and the runtime does what plain Metal does.
- A copy between a buffer and a multisample texture's colour, stencil or 16-bit depth, and one out
  of its 32-bit float depth, which no Vulkan copy command takes (a buffer copy's image is
  single-sample), is the runtime's own work, in Metal's layout: copy unit `i` of a row of the
  region (a colour's texel, a stencil's byte, a 16-bit depth's two, a 32-bit float depth's four) is
  texel `i / n` of the row, sample `i % n`, for `n` samples, rows `bytesPerRow` apart; the samples
  outside the region keep theirs; and the copy back out returns the bytes bit for bit (but a
  colour's that pass through an image of the runtime's own, a known gap below).
  Apple's pages for the two calls say nothing of a multisample texture; the layout of a depth and a
  stencil is as measured
  on an Apple M3 Max under macOS 27.0.1, and on a Radeon Pro 5300M and an Intel UHD Graphics 630
  under macOS 26.7.1, each plainly and under Metal's API validation layer, which reported nothing,
  and a colour's (`R8Uint` and `RGBA8Unorm`) on the Apple M3 Max alone. A plane option of a colour,
  of one sample or more, which that layer refuses (`option ... is not a valid MTLBlitOption for pixel
  format`), plain Metal ignores, copying the colour both ways, and so does the runtime.
  Into the texture: one rendering of its attachment view over the region, loaded and stored, of
  the runtime's own draw, each sample shaded once, each fragment reading its unit at the buffer's
  device address and writing it, a 16-bit depth as `FragDepth` under the static note
  `PrecisionNote::RoundedSampleDepthCopy` (`Texture::SAMPLE_DEPTH_COPY_NOTE`), a stencil as
  `FragStencilRefEXT`, and on a device without `VK_EXT_shader_stencil_export` by bits (the known
  gaps of render encoders). Out of it: one dispatch of the runtime's own kernel, an invocation a
  sample, which reads it through the texture's element of set 1's sampled-image array, its image
  at home, and stores its unit at the buffer's device address, a 16-bit depth as the code nearest
  its value, a 32-bit float depth as the bits of the `float` a fetch reads. The stencil beside a
  depth is read through the index's second element, which names a view of it from the first such
  copy on. A colour of any format whose texel is 1, 2, 4, 8 or 16 bytes is written and read as the
  unsigned integers of those bytes (`R8_UINT`, `R16_UINT`, `R32_UINT`, `R32G32_UINT` or
  `R32G32B32A32_UINT`), so that no conversion touches a NaN, a signed zero or an sRGB code: through
  a view of its image where that is of the format or lists it, as one made with `PixelFormatView`
  usage does, and has the usage of the way the copy goes (`RenderTarget` in, `ShaderRead` out); read
  through its own element, or one of the fetch tail for a view of another format or a swizzled
  texture, made at the first such copy. Any other colour's samples pass through a texture between
  (the known gaps); no image or buffer of the runtime's lies between any other copy's. Each copy counts in
  `Metrics::sample_copies`, and its pipelines, each made once a device at its first use, in
  `Metrics::pipelines_created`. What of a multisample texture's bytes is not copied is in the
  known gaps of blit encoders.
  `MTLBlitOptionRowLinearPVRTC` is not offered, as no PVRTC texture is made. Each records
  `vkCmdCopyBufferToImage` or `vkCmdCopyImageToBuffer` against the bytes shaders reach (a Managed
  buffer's device copy, where the device keeps one), one region an image of the region, each at its
  own offset, so an image stride of no whole number of rows copies too. The bytes between the
  region's rows and images are kept. Every copy of a colour aspect from a texture to bytes (these, a
  synchronize, `get_bytes` and a texture over a buffer's copy back) whose row stride in bytes is not
  a multiple of M, the largest power of two up to 16 dividing its row's bytes, is two regions, every
  block column but the last and then the last, on every device: the UHD 630's Windows driver
  (101.2145) writes such a copy's rows floor(stride / M) × M bytes apart as one region where its
  offset is a multiple of M. It records the same two barriers as a copy between textures, the
  second making a write into either visible to every later command, and a
  write into a Shared buffer marks the segment, whose end barrier then reaches the host.
- A region whose bytes meet those of a texture in place over the buffer (`Buffer::new_texture`),
  either way, copies as two textures over one buffer do: in slabs, each shift that from a
  destination row to a source row on its bytes, the region's rows its `bytes_per_row` apart and
  the texture's at the row pitch the device reports, as from the source before the copy, a
  barrier between two slabs. The region on the texture's own texels copies nothing.
  Where the rows meet in no order a cut along one axis keeps, they go one at a time, as between
  two textures over one buffer. An Apple M3 Max gives the source's bytes from before the copy
  between an IOSurface's no-copy buffer and its own plane's texture, a row on each way and 8
  texels along, into the plane and out of it, its validation layer passing each (probe
  `overlapping_alias_copies.m`). Where rows of two pitches cross, the copy
  is `Gap::OverlappingCopy` (below). Where the region's bytes meet the memory of a texture placed in
  a heap, the two are aliases in a placement heap, and the copy is refused
  (`Refusal::AliasingCopy`), as Metal's validation stops it, in the words quoted for two textures
  above; with the layer off an Apple M3 Max gives the source's bytes. Metal leaves a copy between a
  buffer and a texture over its bytes undefined; the answer between a buffer and its texture was not
  recorded on a Mac, and is the one an Apple M3 Max gives between two textures over one buffer.
- Refused (`Refusal::BufferCopyLayout`), as Metal's validation stops them: an offset or row stride
  of no whole number of a format's texels, rows or images closer than the region's, and a region
  past the buffer's end. Metal reads no row stride of a region one row high and no image stride of a
  region one image deep, and neither does the runtime. Not built (`Gap::BufferCopyAlignment`),
  though Metal takes them: an image's offset in the `VkBuffer` shaders reach that is no multiple of
  a texel block's bytes, or of 4 for a depth or stencil aspect, and a row stride of no whole number
  of a compressed format's blocks; also what `replace_region` and `get_bytes` refuse
  (`Gap::TextureBytes`), but for a plane option's copy of a format of depth and stencil both.
- `copy_from_buffer_to_buffer` is `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`:
  one `vkCmdCopyBuffer` region between the bytes shaders reach (a Managed buffer's device copy,
  where the device keeps one), between the same two barriers as a fill, a copy into a Shared
  buffer marking the segment as a copy into one does. A size of 0 copies nothing. Any offsets and
  any size copy, each byte of the range and no other: Apple's page for the call asks for
  multiples of 4 on macOS, and plain Metal copies such a range exactly (an Apple M3 Max on macOS
  27.0.1, its validation layer on as well, which took the copies without a word; an AMD Radeon Pro
  5300M and an Intel UHD Graphics 630 on macOS 26.7.1; probe `blit_buffer_copy_unaligned.m` in the
  conformance crate). Refused, as Metal's validation stops it: a range past either buffer's end
  (`Refusal::BufferCopyRange`). Refused too: one buffer's ranges that share bytes
  (`Refusal::BufferCopyOverlap`), as Apple's page for the call allows the same buffer only "if size
  is less than the distance between sourceOffset and destinationOffset". Two buffers whose ranges
  share bytes (placed over each other in a heap, or in one block) are aliases, which Metal's
  validation names among the defined copies between aliases in a placement heap ("... or when
  copying between buffers"): the copy leaves the source's bytes from before it, as memmove does and
  as an Apple M3 Max does between two buffers at offset 0 of a placement heap, 64 KiB with the
  destination 4 or 4096 bytes past the source and the reverse (probe `overlapping_alias_copies.m` in
  the conformance crate; the validation layer ends that process inside its own aliasing check,
  "-[MTLDebugBuffer width]: unrecognized selector"). No `vkCmdCopyBuffer` reads a byte it writes
  (`VUID-vkCmdCopyBuffer-pRegions-00117`), so the copy goes in chunks no longer than the shift
  between the two ranges, one `vkCmdCopyBuffer` a chunk, the chunk at the end the shift points to
  first, a barrier between two: a shift of n bytes takes the size over n commands,
  rounded up, and a copy that takes more than 65,536 is `Limit::OverlappingCopy` (Known gaps of blit
  encoders). Two ranges on the same bytes copy nothing. Copies in a row, each writing no byte
  another of them reads or writes, share one pair of barriers and may run at once: the first that
  meets one of them, or any other command, waits for them all. Such a run holds 32 ranges, those
  that go on where another ends counted as one, and the copy past them starts the next run (Known
  gaps of blit encoders). Two ranges meet where they share a byte of one block, through one buffer
  or two. A copy between two render encoders goes ahead of both where its order does not matter
  (Render encoders, "One rendering for render encoders in a row").
- `fill_buffer` is `fillBuffer:range:value:`: one `vkCmdFillBuffer` of the byte in each whole 4-byte
  word of the range in the bytes shaders reach (in one shape the first word by a
  `vkCmdUpdateBuffer`, in the known gaps below), and, where the range starts or ends off a word, one
  `vkCmdCopyBuffer` of the up to 3 bytes before those words and the up to 3 after them (up to 6
  where no whole word lies inside) from the zero source's 8 bytes of that value, so it writes each
  byte of the range and no other. Ascending disjoint fills of one buffer share the same two
  barriers unless the buffer is placed in a heap or its device copy lies under a texture in an
  image of its own. Adjacent ranges of whole words filled with the same value become one fill.
  The last fill waits until the next call that cannot extend it or the encoder's end. A fill of a
  Shared buffer marks the segment as a copy into one does. Refused (`Refusal::FillRange`), as
  Metal's validation stops them: an empty range and one past the buffer's end.
- `synchronize_resource` is `synchronizeResource:`, counted in `Metrics::synchronizations` and
  never a submission of its own. Of a Managed buffer with a device copy it is one
  `vkCmdCopyBuffer` of the copy into the consumer's bytes; where nothing may have written the
  device copy since the buffer's last synchronize, the host has those bytes and it is none
  (`Metrics::synchronizations_spared`). The submit thread decides that as the command buffer goes,
  when the order of the device's work is known, for the synchronizes a command buffer ends in:
  their copies go ahead of its end barrier, behind one barrier. Every use counts as a write: a
  command buffer that names the buffer in any way but by its synchronize, one that may write
  through an address or runs an indirect command buffer (`CommandBuffer::writes_unbound`), whatever
  it names, and a range named with `did_modify_range`. Synchronizes that more commands follow in
  their command buffer, or that precede an event it waits for, copy always, between a barrier
  before and one after, and so do those of a buffer with a texture over it in an image of its own.
  Bytes the CPU wrote and did not name, which such a copy would have overwritten, stay: Metal's
  header leaves them undefined for the GPU's accesses (`MTLBuffer.h`, `didModifyRange:`). Of a
  texture over such a buffer (`Buffer::new_texture`), whose texels are the buffer's bytes as in
  Metal, the same copy of the bytes its texels lie in, from its offset through its last texel,
  after its image of its own, where it has one, goes back to the copy. Each marks the segment so
  its end barrier reaches the host: the host reads the GPU's writes before the call once the
  command buffer completes or it sees an event signaled after it. Of any other buffer, which the host reads where shaders
  write it, of a texture over one, and of a texture over no buffer, which has no bytes the host
  reads apart from its image, it records nothing. Metal's validation stops it on a resource
  that is not Managed; the runtime does not refuse it.
- `generate_mipmaps` is `generateMipmapsForTexture:`: each level below the texture's first made
  from the level above it, over each slice, by one `vkCmdBlitImage` a level with the linear
  filter, the device's filter under the static note `PrecisionNote::DeviceFilteredMipmaps`
  (`BlitCommandEncoder::GENERATE_MIPMAPS_NOTE`; Apple states no filter). A view's levels and
  slices are its own. The levels leave home behind the copy's first barrier, with one barrier
  between each level and the next, and come back in the last, a copy's second barrier. A texture
  of one level records nothing. Refused (`Refusal::MipmapFormat`), as Apple defines mipmaps of
  colour-renderable, filterable formats alone: a depth or stencil, compressed, YCbCr or integer
  format. Not built (`Gap::MipmapFilter`): an image the device's blits do not filter linearly (its
  format query), one that holds its pixel format through a conversion that is not linear (`BGR10_XR_sRGB`, the
  extended-range formats held raw, YCbCr) or beside a second plane (`RGB10A8_2P_XR10`), and a
  render target held through a word view, whose image is of the word's unsigned integer format
  (`WordAttachment::of`). A `BGR10_XR` or `BGRA10_XR` texture's levels are the device's filter of
  its codes, which are linear in its values; Metal's differ (Known gaps of blit encoders). A view in
  another format than its image's (an sRGB view of a `RGBA8Unorm` texture), whose values a blit of
  the image would not average, has its levels drawn: each slice of a level by the runtime's own
  draw, which weighs the four texels the linear filter does, reads them through the view and writes
  through an attachment view of the view's format, one barrier between each level and the next. So
  has a 2D texture or 2D array whose format the device renders but does not filter in a blit (Known
  gaps of blit encoders names the rest). An Apple M3 Max averages the values of such an sRGB view
  too (the conformance recording `blit-generated-mipmaps-srgb-view`).
- The blit commands that are not built, `synchronizeTexture:slice:level:` among them, are those
  marked missing in [docs/METAL-COVERAGE.md](../../docs/METAL-COVERAGE.md), under
  `MTLBlitCommandEncoder.h`.

### Known gaps of blit encoders

- A run of copies between buffers holds at most 32 byte ranges, on every device: a fixed bound, as
  each copy is compared with every range held. The copy past them waits for the run, where Metal
  may run it at once. The GPU time of 2,000 copies of 256 bytes in one encoder, out of bytes in a
  row, with a barrier behind each copy and in runs, and the barriers recorded for the runs:

  | | behind each | into bytes in a row, 1 barrier | into bytes with gaps, 65 barriers |
  |---|---|---|---|
  | Radeon 780M (RADV, Mesa 26.3.2) | 3.64 ms | 0.10 ms | 0.21 ms |
  | Iris Xe (ANV, Mesa 26.2.6) | 5.23 ms | 1.86 ms | 1.99 ms |
  | RTX 5080 (NVIDIA 615.71.09) | 4.25 ms | 2.01 ms | 1.99 ms |

  With gaps the bound costs at most 0.13 ms (the Iris Xe), where the runs save 2.2 to 3.5 ms.
  Copies with gaps on both sides fill a run after 16.
- A copy between two buffers whose ranges meet, or of an indirect command buffer's commands onto its
  own, that takes more than 65,536 `vkCmdCopyBuffer`s is refused (`Limit::OverlappingCopy`), where
  Metal copies the bytes: such a copy takes one for each shift's length of its range, so 64 KiB
  moved by one byte go and one byte more does not. Trigger: a guest's copy the limit counts.
- `generate_mipmaps` draws a level (above) of a 2D texture or 2D array that shaders read
  (`ShaderRead`, or a render target, which this runtime samples), through no swizzle, and whose
  image is a colour attachment: a render target's, or one of a format the device renders. A cube, a
  1D or a 3D view in another format than its image's, and any other the draw does not take, is
  `Gap::MipmapFilter`, where Metal makes the levels.
- `generate_mipmaps` of a `BGRA10_XR` texture averages the codes of alpha, where Metal clamps each
  alpha to 0 and 1 first (an M3 Max, the conformance recording `blit-generated-mipmaps-bgra10xr`).
  A texel of a level differs where some of the four alphas above it lie beyond 0 or 1. Only bytes a
  program uploads hold such an alpha: a pass and a function's write clamp it.
- The levels `generate_mipmaps` makes of a `BGRA10_XR` texture keep the average's fraction of a
  code in each field's six low bits, where Metal rounds to a code and leaves them zero. Metal also drops the level above's low bits before it averages, and the
  blit averages them. A sample then answers the unrounded average; a read drops the bits, so it
  can answer the code below Metal's. Each level is made from the one above, so the difference
  carries down, and a colour can lie more than a code from Metal's. A program that copies a
  level's bytes out sees the bits.
- Each level `generate_mipmaps` makes of a `BGR10_XR` texture is within one code of the average of
  the level above it, by the device's own filter and rounding, and Metal's is that average rounded.
  Each level is made from the one above, so the difference carries down: at the sixth level of a 64
  by 64 texture a colour is two codes from Metal's on an RX 7900 XTX, a Radeon 780M, an Iris Xe and
  on an RTX 2080, 3090 and 5080 (`blit-generated-mipmaps-bgr10xr`).
- The levels `generate_mipmaps` makes of a `BGR10_XR` texture hold in each word's two top bits the
  average of the level above's, where an M3 Max writes ones (`blit-generated-mipmaps-bgr10xr`).
  No shader reads them: a program sees them only in a level's bytes it copies out.
- A fill whose whole words are fewer than 64 KiB and start at a nonzero multiple of 64 KiB of the
  `VkBuffer` its bytes lie in, a blit's `fill_buffer` or a zero fill in the upload, writes its first
  word by one `vkCmdUpdateBuffer` of four inline bytes and the rest by `vkCmdFillBuffer`, one
  command and four bytes of command-buffer data more than the fill alone, on every device: such a
  fill was observed on one device to leave the range untouched; the cause is not identified.
- A blit's copy between a buffer and a multisample colour texture whose image has no view of its
  texel's bytes as unsigned integers passes through a texture of the runtime's own of that format,
  of the region's size and the texture's samples, which the command buffer keeps until it retires:
  one `vkCmdCopyImage` between the two, and its two barriers, more than Metal copies, on every
  device. It is so of every format but `R8Uint`, `R16Uint`, `R32Uint`, `RG32Uint` and `RGBA32Uint`
  in a texture made without `PixelFormatView` usage, and of those too where the copy goes in without
  `RenderTarget` usage or out without `ShaderRead`. An image whose format list held the integer
  format beside its own would need no copy, but a multisample render target would then lose its
  delta colour compression on AMD's GFX10 and GFX10.3 under Mesa's radv (26.3.2, as its source
  reads) wherever the two formats differ in channels or one is a float, in every pass of a program
  that never makes the copy. That device copy may write another code of the same value, as it does
  in a program's own blits (A texture's contents, saved and restored): on a Radeon RX 7900 XTX (RADV, Mesa 26.3.2)
  an `R8Snorm` sample of `0x80` came in as `0x81`, both -1.
- A blit's copy between a buffer and a multisample texture is refused (`Gap::TextureBytes`,
  its cause each): of a colour held in two planes (`Multisample`); into a 32-bit float depth's depth
  (`Depth32Float`, `Depth32Float_Stencil8`; `MultisampleFloatDepth`), as the draw that would write
  it takes no value outside `[0, 1]` through `FragDepth`, and Metal's copy of `-0.0`, values
  outside `[0, 1]`, NaNs and infinities into one is to be read on a Mac first; into a depth or
  stencil texture made without `RenderTarget` usage (`MultisampleUnrendered`), whose image takes no
  attachment usage for the draw to write through; and out of one made without `ShaderRead` usage
  (`MultisampleUnread`), which has no element of set 1's sampled-image array for the kernel to
  read through, or out of a colour of another format than the five above where the device has no
  fetch tail for one.
- A copy whose source and destination share memory in no order a copy command keeps is not
  built (`Gap::OverlappingCopy`): no Vulkan copy command reads bytes it writes
  (`VUID-vkCmdCopyImage-pRegions-00124`, `VUID-vkCmdCopyBufferToImage-pRegions-00173`,
  `VUID-vkCmdCopyImageToBuffer-pRegions-00184`). Rows in place over one buffer, between two
  textures or a buffer and a texture, that neither a cut along one axis nor the rows one at a
  time from one end order are refused: rows of two pitches that cross, one destination row on a
  source row before its own and another on one after its own. An order of rows from where they
  cross is built when a replay stream or a walk counts one.
- A command buffer that ends in the synchronize of a Managed buffer with a device copy costs more
  instructions than one that records the copy as it is encoded, on a device without unified memory
  alone: the submit thread ends its Vulkan command buffer, once it knows which copies are needed. In
  user-space instructions on lavapipe with two copies asked for, the committing thread's and the
  runtime threads' medians summed: 29,332 to 29,544 for a fill and a synchronize, against 28,419 to
  28,423, and 27,707 to 27,920 for a synchronize alone, whose copy is spared, against 26,987 to
  26,990. Recording a copy there costs about 1,550. One that ends in none costs what it did, but for
  about 50 instructions of 11,300 where it is empty.
  What the spared copies give back: in a recorded session, less GPU time on an RTX 2080 and on a
  Radeon RX 7900 XTX in the frames that synchronize, and neither card slower.
- A copy of a whole level into a whole level between two textures placed in a heap whose memory
  meets is refused alike (`Gap::OverlappingCopy`). Metal's validation takes it as a copy of entire
  texture surfaces, and an Apple M3 Max gives the source's bytes from before the copy with the
  two textures 0, 128 and 8320 bytes apart. No direct form exists: the two images' memory overlaps
  and the device lays each one's texels out as it chooses, so no copy command, nor any cut of the
  copy into several, is known to read no byte it writes (`VUID-vkCmdCopyImage-pRegions-00124`). The
  form through an image of the runtime's, copied in and then out, counted, is built once a guest's
  run counts this gap.
- Measured on R8Unorm at 1920 x 1080 on a Radeon 780M under RADV (Mesa 26.2.6 and 26.3.2): a copy
  from a buffer into part of a one-sample colour texture (`copy_from_buffer`; `replace_region` of
  part of a texture records the same copy, not measured) can leave one aligned 4 x 2 cell of the
  texture's earlier contents, in 2 to 4 of 1,000 copies whose region covers the texture's last
  56 rows; refilling rows 864 to 1079, the cells lay in rows 1026 to 1067. A copy of a whole
  level and slice does not, as it discards the earlier contents first: a blit encoder's, and the
  runtime's own copy of a texture over a buffer (`Buffer::new_texture`) into the image of its own
  that the texture takes where the device's linear image does not hold it. A driver fault: the same
  copy in plain Vulkan does it, and the validation layer, with its synchronization checks, reports
  nothing on the same calls refilling the whole texture. At 1920 x 1088 and 1024 x 1024, refills
  of the bottom 216 rows left such a cell 10 to 18 rows below the band's top in 4 and 3 of 4,000;
  at 2048 x 2048, in none of 4,000 (the plain Vulkan repro). Other sizes and formats of partial
  copies are not measured.

## Compute pipeline states

- `Device::new_compute_pipeline_state(&ComputePipelineDescriptor, sampler_ids)` is
  `newComputePipelineStateWithDescriptor:options:reflection:error:` without reflection. The
  translator compiles the kernel on the calling thread, which waits for it, within its 20-second
  budget per lowering, for what device creation enabled and under its identity domains: each
  buffer argument is the guest address of the bound buffer plus its offset, and each texture and
  sampler argument the bound object's resource ID, pushed; set 1 is the only descriptor set a
  kernel reads. A refusal of the translator is `Error::Translation`, whose `functions` names the
  kernel by its own name in its library and whose text prints it, for the program's log as the
  text of Metal's `NSError` is; nothing decides by it. A kernel the consumer compiled has no name
  there.
- The creation answers no reflection and takes no `MTLPipelineOption`: the descriptor's
  `reflection` answers what `MTLComputePipelineReflection` does, and the options are the
  consumer's (`MTLPipelineOptionFailOnBinaryArchiveMiss`, `MTLPipelineOptionArgumentInfo`,
  `MTLPipelineOptionBufferTypeInfo` and `MTLPipelineOptionBindingInfo`).
- `Device::translator` (no Metal counterpart) is the translator device creation built. A state of
  a kernel function lowers each module, the plain one and its variants, on it under
  `LoweringInputs::kernel_variant` of the inputs its `kernel_inputs_read` gives the descriptor's,
  so a consumer that lowers a variant there gets the module the state runs.
- What a state compiles is its content, never the state: its descriptor's kernel with its
  constant values, linked functions and dynamic libraries, the descriptor's fields that change
  the compile (the translator's `Device::compute_pipeline_key`), and its
  `requiredThreadsPerThreadgroup`. Every state of one content shares one compiled kernel: its
  translation, its modules' words and their `VkPipeline`s (each made through a shader module of
  its own, gone once the create returns), its variants and its precision notes.
  The device's map holds the last 2,048 contents used, so a state of a content it holds costs a
  lookup and its samplers' numbering, and compiles nothing. Past them the map forgets the least
  recently used content, which every state that took it keeps; a compiled kernel goes once its last
  state and the map have let it go. Each state numbers its own samplers. `Gauges::kernels` counts
  the compiled kernels alive and `Gauges::kernel_entries` the map's entries.
- A state of a kernel function keeps its descriptor, which its later variants are lowered from,
  and its content keeps the kernel's linked functions, which number its function handles. A
  function (the translator's `Function`) keeps its own module and its library's function table,
  not its library: the library keeps each module in an allocation of its own, which its functions
  share, so while the library lives each module is held once, and once the guest releases it a
  state keeps its functions' modules alone. A render state keeps its functions the same way.
- `Device::forget_idle_contents(idle)` (x86Sim's, no Metal counterpart) forgets the map's entries,
  compute and render, that nothing else holds (no state, and no command buffer that has not
  retired) and whose last lookup or keep is at least `idle` old, and answers how many: for a
  long-lived consumer whose programs come and go, whose map otherwise holds the contents of
  programs that ended, with their `VkPipeline`s, up to the 2,048 for the device's life. Each goes
  at once; a later state of its content compiles it again, from the cache directory's lowerings
  where it holds them. An entry a live state holds stays, so a later state of its content shares
  it rather than compiling a second.
- A content the map does not hold is lowered from the device's stage entries (the translator's
  `StageEntries`), which every compute and render creation of the device reads: a module is
  decoded once for the device and a stage specialized once for its function, constants, links
  and call-stack depth, not once a content. Functions whose constants alone differ and leave them
  the same code share one entry and one lowering of it, each content keeping its own key. They hold
  at most 128 specialized entries in 64 MiB and 64 module decodes in 32 MiB, and forget the least
  recently used past them;
  `Gauges::stage_entries` counts what they hold and `Gauges::stage_entry_bytes` its bytes.
- A state numbers samplers as Metal's pipeline creation does (`NumberedSampler`, in Metal's
  order): each constexpr sampler its kernel uses, then one where it reads a texture and one where
  it writes one. `sampler_ids` takes that list once the kernel is lowered and answers an index
  for each, which the consumer numbers as Metal does, from its sampler grants
  (`Refusal::SamplerIds` for another count; an error it answers is the call's). A constexpr
  sampler the kernel samples through takes, before the call returns, the device sampler of each
  use the kernel has (`CombinedSampler::constexpr_sampler`, normalized; a pixel sampler's
  coordinate is scaled in the shader) at its index of the three sampler arrays, shared by create
  info with the sampler states'. States that number one constexpr sampler at one index share its
  elements; a constexpr sampler of other state words, or a sampler state, made at that index takes
  it, as any object made at a held index does (above), and a later state that numbers the
  constexpr sampler there takes it back, with every element the constexpr sampler holds. The last
  of its states to go writes the arrays' defaults back and frees the index, where the constexpr
  sampler still owns it. The consumer keeps a constexpr sampler's index from the program's sampler
  states while a state numbering it there lives; rt does not check it. The read and write samplers
  take nothing at their indices. Once `sampler_ids` has answered, a call that fails holds none of
  the indices.
- Every kernel is lowered at creation, and each of its variants at its first need (below). The translator answers, lowering nothing
  (`Device::kernel_observes_partition`), whether it observes its threadgroup partition (it holds
  threadgroup memory, a barrier, fence or atomic of threadgroup or SIMD-group scope, a SIMD-group
  or quad function, or reads a builtin of the partition; the translator decides from its AIR),
  unless the cache directory holds the kernel's partial-threadgroups variant or the answer a
  device before it kept there, either of which answers it. A
  kernel that does not observe it is lowered as that variant, which runs a direct dispatch in
  workgroups of the runtime's, whatever its threadgroup size:
  - a grid of a kernel that is image-only (`CompiledFunction::is_image_only`: it samples,
    gathers or reads a texture, and loads, stores and updates atomically nothing through a
    `device` pointer; `constant` loads and texture writes are allowed) in workgroups of 16 by 16
    by 1 where it is one deep, on one `VkPipeline`, the state's main one (below), and of its
    tile (below) where it is deeper, on one `VkPipeline` per tile, made at the kernel's first
    dispatch at that tile, which waits for it, each thread's position the workgroup's origin plus
    its place in it, with no decode. Those pipelines are kept with the kernel's others, at most
    one per tile of the 45 a rule's tile can be. A tile deeper than 64 runs as one row of its 256
    threads (below);
  - a grid of any other such kernel in tiles: workgroups of 256 threads on one `VkPipeline`, the
    state's main one, each one tile of the grid, which its region carries. A thread's position is
    the tile's origin plus its index masked and shifted by the tile's sides, with no division.

  A tile has power-of-two sides whose product is 256. The translator's `pipeline::grid_tile`
  picks a tiling kernel's from the grid's extents alone: launching the fewest threads past the
  grid, then with the fewest tiles partly past it, then the shallowest, then (where the grid has
  two rows or more) the height nearest 2, then the widest. An image-only kernel's tile is picked
  from the grid and the call's threadgroup size: the fewest threads launched past the grid, then
  the fewest tiles partly past it, then the depth nearest the threadgroup's (the shallower of two
  as near), then the most square in `x` and `y`, then the wider. So threadgroups of 8x8x4 over a
  grid that 8x8x4 tiles divide run in 8x8x4, and threadgroups one deep in the square 16x16x1,
  the state's main pipeline, wherever 16x16x1 tiles divide the grid. Where the workgroups
  do not divide the grid, the dispatch's regions are flagged ragged (the translator's
  `NONUNIFORM`), and an invocation past the grid returns before the kernel's body: only there does
  a thread compare its position with the grid's last thread, inside one branch on the flag. Every
  other dispatch, on the same pipeline, branches past that test. An indirect dispatch runs at its
  own threadgroup size, unflagged. A kernel that observes its partition is lowered plainly: its
  whole `dispatch_threads` grids, `dispatch_threadgroups` and
  `dispatch_threadgroups_with_indirect_buffer` run the plain module at their own size, and a
  `dispatch_threads` grid that is not a whole number of threadgroups runs its partial-threadgroups
  variant at its size, its regions flagged ragged (`Metrics::partial_variant_ragged_grids` counts those dispatches;
  `Metrics::partial_variant_whole_grids` stays 0). A ragged grid whose threadgroup memory, the
  lengths set with the variant's own, passes the device's `maxComputeSharedMemorySize` once the
  variant's predicated walk adds its 4-byte vote word (a barrier in a loop; the plain module holds
  none) is refused as `Limit::ThreadgroupMemory`. The translator gives a kernel no order of the
  accesses Apple's SIMD-group lockstep orders (docs/API.md, accepted differences), so only the
  kernel's own barriers, fences, atomics of threadgroup or SIMD-group scope, SIMD-group and quad
  functions, threadgroup memory and builtins of the partition observe it.
- A threadgroup deeper than 64, the floor's `maxComputeWorkGroupSize[2]`, runs as one row of its
  threads, a workgroup of `x·y·z` by 1 by 1, each thread's position its index unflattened in
  Metal's order (the translator's `SpecKey::DeepThreadgroup`), on every device alike; any other
  threadgroup is its own workgroup. A kernel's threadgroup memory, barriers, SIMD groups and grid
  are the same either way, an indirect dispatch's included. So every threadgroup Metal allows,
  up to 1,024 threads on any axis, runs on every device, and `MetalDeviceProperties` on the
  runtime's profile reports 1,024 on each axis of `max_threads_per_threadgroup`. The form follows
  from the size, which keys a `VkPipeline` already, so it adds none, and the most a kernel makes
  is the same with it or without: for its direct dispatches, one for the tiles of a kernel that
  runs its grid in tiles, 46 for an image-only one (the square one and one per tile, three of
  whose tiles are deeper than 64), and for one that observes its partition one per threadgroup
  size and threadgroup memory lengths; for any kernel's indirect dispatches, one per size and
  lengths.
- A kernel whose SIMD groups run one per subgroup of 32 (pinned where the device lists compute in
  `requiredSubgroupSizeStages` with 32 between its sizes, or the device's own 32), or one per
  32-lane cluster of a 64- or 128-lane subgroup, runs only workgroups of whole subgroups. So does
  a kernel whose every cross-lane operation is a quad operation, on a device that lists compute in
  `requiredSubgroupSizeStages`, whose narrowest subgroup is below 32 lanes and at least 4 and whose
  widest is at most 32: it pins no size, takes its quads from the subgroup at the size the device gives
  (`ALLOW_VARYING_SUBGROUP_SIZE`), and runs only workgroups of whole subgroups of
  `maxSubgroupSize`.
- Such a kernel also has an emulated-SIMD-group variant, whose SIMD groups exchange through
  threadgroup memory between workgroup barriers. A threadgroup that is not whole subgroups (one of
  80 or of 1 thread, or of 32 on a device of 64-lane subgroups) runs it at its own size, the last
  SIMD group partly filled, as Metal runs it. In a threadgroup of one thread the module's
  exchanges pass no barrier. `Metrics::emulated_simdgroup_dispatches` counts the dispatches that
  ran it.
- A kernel that observes its threadgroup partition and runs only whole subgroups has a fourth
  module, its partial-threadgroups variant on emulated SIMD groups
  (`KernelVariant::EmulatedPartialThreadgroups`), which runs a `dispatchThreads` grid that is not
  whole threadgroups at a threadgroup that is not whole subgroups. Its dispatches count in
  `emulated_simdgroup_dispatches` and `partial_variant_ragged_grids`. The translator's refusal of
  it is the dispatch's `Gap::PartialThreadgroups` (site `SimdGroups`), and any other failure is
  reported as itself.
- Each of these three variants is lowered at its first need, once, through the cache directory: by
  the first `prepare_dispatch` call (below) or dispatch that needs it, on its calling thread, and a
  thread that needs it meanwhile waits for that one. Of a state that declares its threadgroup size
  (its main pipeline's, below), the creation lowers the partial-threadgroups variant, and the
  emulated-SIMD-group one where that size is not whole subgroups. A dispatch's lowering is counted
  in `Metrics::translations_at_encode` (Known gaps of pipeline states, below), which a consumer
  whose pre-pass prepares every dispatch keeps at 0. Its lowering is the same bounded translation as
  any other, and what it is refused for is the dispatch's refusal, never the creation's.
- The dispatch region (two `uvec4`) gives every direct dispatch's kernel Metal's grid: its first
  threadgroup (0, or a split piece's), the threadgroup size packed as
  `(x-1) | (y-1) << 10 | (z-1) << 20`, and Metal's threads per grid; an indirect dispatch pushes a
  zero grid, and its kernel takes the grid from its threadgroup count. Outside the tiles the packed
  size is the pipeline's own workgroup size, so the kernel's `MultiRegion` constant stays at its
  default, 0, and the kernel takes the size from its workgroup size, with no decode.
- What a state's creation is given it makes there, as Metal compiles a state when it is made, up
  to the driver's create of its main pipeline: the kernel's whole module, and the variants the
  threadgroup size it declares needs (above), with every refusal of the whole module and Metal's own
  errors, and the samplers' numbering; then it answers. The main pipeline is the one `VkPipeline`
  whose key the descriptor holds: a tiling kernel's tiles' or an image-only kernel's square
  workgroups', or, where the kernel takes no threadgroup memory length from the encoder, an
  observing kernel's two, its plain module's of a whole grid and its partial-threadgroups
  variant's of a ragged grid, at the descriptor's
  `requiredThreadsPerThreadgroup`, or, where it sets none and the state declares a bound of
  threads (the descriptor's `maxTotalThreadsPerThreadgroup` or the kernel's
  `[[max_total_threads_per_threadgroup(n)]]`), at `[N, 1, 1]`, `N` the state's
  `maxTotalThreadsPerThreadgroup`. The device's own limit is no declared bound, and a kernel's
  bound of Metal's own 1024 is not told apart from none. The consumer's `finish_pipeline` call
  makes it after the answer (below); a kernel past the stage bound makes it at the creation, but
  for an observing kernel's at a declared bound of threads, which names no size the program
  dispatches, and for its ragged grids', a fill of its own: the first `prepare_dispatch` or dispatch
  that needs one asks for it, and its refusal is that dispatch's (Kernels past the stage bound, below). A kernel's `VkPipeline` at a threadgroup size,
  threadgroup memory lengths and an explicit imageblock's size only a dispatch gives is made at
  the consumer's `prepare_dispatch` call (below) or at the dispatch: one per module, threadgroup
  size, threadgroup memory lengths (each rounded up, Compute encoders above) and imageblock
  size, of which a module keeps 64 (Known gaps of pipeline states, below), on the encoding thread
  that first dispatches any of its states with them, which waits for it. Nothing the runtime records depends on when a compile finishes: there is one recorded
  form, made after the wait. Each such wait is counted in `Metrics::first_use_waits`, with its
  time in `first_use_wait_nanos` and the longest in `first_use_wait_max_nanos`, and again by where
  it waited, each with its count, time and longest: `first_use_variant_waits` (a kernel's pipeline
  for a new workgroup size, threadgroup memory lengths, imageblock size or tiles), `first_use_line_waits` (a
  render content's line-class pipeline), `first_use_point_waits` (its point-class pipeline),
  `first_use_raster_waits` (its pipeline under the depth clip mode `Clamp` or the triangle fill
  mode `Lines`), `first_use_unfinished_waits` (a state's main pipeline, compute or render,
  before its `finish_pipeline` made it, and the pipeline of a render state drawn without the
  colours its pass lacks, which no `finish_pipeline` makes) and `first_use_own_waits` (a kernel or
  a draw of the runtime's own: visibility results summed, a YCbCr attachment loaded or stored, a
  multisample texture copied to or from a buffer).
  `Counters::variant_makes(from)` answers the kept makes of
  kernels' `VkPipeline`s numbered `from` or later, the last 256 to end on the device, each a
  `VariantMake`: its key (the `DispatchVariant` its dispatches answer), who started it
  (`VariantStart`: a `finish_pipeline` call, the state's creation for a kernel past the stage
  bound, a `prepare_dispatch` call, or a dispatch's first use), when it began and ended in
  `host_time`, whether it made the pipeline, and the first-use waits that waited for it, with
  when the earliest began. A wait on a make another thread started found that make in flight.
  `Counters::slow_pipelines()` answers the 8 slowest driver calls that made a pipeline since the
  device was made, the slowest first, each a `SlowPipeline`: the `air_hash` of its state's
  functions, a render state's colour formats, the time of the runtime's own work before it (the
  translation, the cache directory's lookups), the call's time and when it began, whether the
  driver says it took the pipeline from its cache, how many other such calls the driver was
  running then, and the longest a draw or a dispatch waited for it. One row is one
  `vkCreateComputePipelines` or `vkCreateGraphicsPipelines` call, of which a state may take
  several; the time of a stage helper process is in none.
  None of these types has a Metal counterpart.
- `ComputePipelineState::finish_pipeline()` and `RenderPipelineState::finish_pipeline()` have no
  Metal counterpart. Metal compiles a state when it is made, and the program waits for that
  answer. Here the creation answers once everything that can refuse is done, and the driver's
  create of the state's main pipelines is this call's, so a consumer can answer the program first
  and let the driver's compile run beside the program's own work. rt starts no standing thread for
  it: the consumer calls it on a thread of its own once it has answered (a render state's make on a
  device without the attachment feedback loop uses one helper thread for its span, below). It makes each main pipeline
  through the device's pipeline cache where it is neither made nor being made, so a second call
  makes nothing, and so does a call for a state with no main pipeline or for a kernel past the
  stage bound. One call after the first has something to make: once the device has its first
  texture whose codes need a map (Textures, below), a call for a state made before it whose
  functions read a `float` texture at a slot or through a handle makes the state's second content
  and its main pipelines (`extended_contents`), from any thread while draws use the state. A
  dispatch or a draw that needs a main pipeline first waits for the make in flight, or makes the
  pipeline itself where none is, a first-use wait (`first_use_unfinished_waits`), and records what
  it would have recorded with it made: a state never finished runs the same, its first use making
  the pipeline. `Metrics::finished_pipelines` counts what the calls made, with their time in
  `finished_pipeline_nanos`, the driver's side of a state's make, which the consumer reads beside
  the time of its own two calls; `failed_finishes` counts the calls whose make failed (Known gaps of
  pipeline states, below). Its only error is `Error::Vulkan`.
- `ComputePipelineState::prepare_dispatch(Dispatch, threads_per_threadgroup,
  threadgroup_memory_lengths, imageblock_size)` has no Metal counterpart: it is a hook for a
  consumer's pre-pass. Metal compiles a compute state whole when the state is made; here a
  kernel's variants wait for the dispatch that needs them (above), which the call lowers where the
  dispatch runs one, and a kernel's `VkPipeline`, but for the state's main one, waits for the dispatch's threadgroup size, threadgroup memory lengths and
  imageblock size. A
  consumer that reads a command buffer's dispatches before it encodes them may pass each one's own
  arguments: its grid as its call took it (`Dispatch::Threads` for `dispatchThreads:`,
  `Dispatch::Threadgroups` for `dispatchThreadgroups:`, `Dispatch::Indirect` for the indirect
  form), its threadgroup size, the encoder's `setThreadgroupMemoryLength:atIndex:` settings, in
  stream order, and the encoder's last `setImageblockWidth:height:` size, `[1, 1]` where it set
  none, on threads of its own; rt
  starts none. The call decides what the dispatch runs as the dispatch decides it (one function
  serves both), then makes that module's `VkPipeline`. It returns at once where that is made, or
  another thread is making it. A make runs outside the kernel's lock, its variant marked
  pending, so makes of different variants run at once; only a dispatch waits, and only for its
  own variant's make, a first-use wait. The call makes nothing where the dispatch would refuse
  its threadgroup size, its variant or its threadgroup memory, where the imageblock size is one
  the encoder refuses (`Refusal::ImageblockSize`) for a kernel that reaches an imageblock, or
  where the dispatch would record nothing (a grid
  with no threads, a kernel that writes no memory), and reports no error: the dispatch reports
  its own. The one error it reports is a make refused for the stage bound (`Error::StageUnfilled`,
  or `Gap::StageSize`; Kernels past the stage bound, below), which the dispatch reports too until
  the consumer's helper fills the entry. What the dispatch checks of the encoder's bindings is not checked. A make that failed
  is made again by the next call or dispatch that needs it. What a dispatch records is the same
  whether or not its pipeline was made ahead. `Metrics::made_ahead_variants` counts what the
  calls made, with their time in `made_ahead_variant_nanos`. The call answers whether a variant was
  lowered during it, so a consumer that keeps the state's `precision_notes` reads them again.
- `ComputePipelineState::dispatch_variant`, beside it with the same arguments, has no Metal
  counterpart either: it answers a `DispatchVariant`, the key of the `VkPipeline` the dispatch
  runs, decided by the same function, so a pre-pass can call `prepare_dispatch` once for each key
  it has not met. Two keys are equal exactly when their dispatches run one `VkPipeline`: of one
  compiled content (the states of one content share theirs), the same module, workgroup size,
  threadgroup memory lengths and, for a kernel that reaches an explicit imageblock, imageblock
  size. What the decision does not read does not change the key: an observing kernel's grid
  beyond whether its last threadgroups are partial, a tiling kernel's direct grid and threadgroup
  size, the imageblock size of a kernel that reaches none. Keys of different contents never compare equal. With the
  key it answers whether that `VkPipeline` is made, so a pre-pass can leave a made one alone:
  read from the kernel's first eight variants with no lock, and past them under the short lock of
  the kernel's list, which no make holds while the driver compiles. It may answer false for a key
  whose make ends after the read, and never answers true for one not made. It answers None where
  `prepare_dispatch` makes nothing whatever was made before, makes nothing, and allocates nothing
  where it answers a key. A ragged grid's key names one module, whether its threadgroup size runs
  the partial-threadgroups variant or that variant on emulated SIMD groups: the size decides which.
  Before the variant a dispatch runs is lowered, its key is the one it has after, and reads not
  made; what the variant is refused for, and the vote word and the scratch it adds to the
  threadgroup memory, are not known then, so a key may be answered for a dispatch the lowered
  variant refuses (`Limit::ThreadgroupMemory` among them), for which `prepare_dispatch` then makes
  nothing, and the key moves where those bytes leave no room to round a length up to 512 bytes. A kernel holds at most 31
  threadgroup memory lengths, the indices `setThreadgroupMemoryLength:atIndex:` sets; a module
  with more is refused at the state's creation (`KernelInputKind::Specialization`).
- Each lowering of a state's creation is one translation within its own 500 MiB ceiling, one
  after another, so the width of the consumer's creating threads multiplies the bound:
  creations on 4 threads at once hold at most 2 GiB of translation.
- A make of a render content's `VkPipeline`s on a device without the attachment feedback loop (a
  `finish_pipeline` call, or the draw that makes one) uses one more thread for its span: it makes
  the no inputs form's pipeline on one helper thread that lives only for that make, beside the own
  inputs form's on the calling thread. The helper runs driver creates only, no lowering, so no
  translation ceiling moves; there a consumer's creating threads run up to twice as many driver
  creates at once. A device with the loop makes one form, on the calling thread alone.
- That ceiling is on the bytes a translation holds live, and the high-water of what it freed can
  stay resident under the process's allocator once it returns, which is the consumer's to return:
  on glibc 2.44, resident memory stayed within about 10 MiB of the live bytes while an attempt ran,
  and about 140 MiB of an attempt that peaked near 250 MiB stayed resident after it until
  `malloc_trim(0)` returned it.
- `ComputePipelineState::precision_notes` carries the translator's notes of where the kernel's
  answers may differ from Metal's on this device, fixed per operation: those of the modules lowered
  so far, so the list may grow when a variant is lowered, as by `DeviceReconvergence` of a
  partial-threadgroups variant on a device without maximal reconvergence. A kernel compiled
  with fast math carries `FastMathRewrites`: a driver may fold its arithmetic differently per
  `VkPipeline`, so its answers in a tile and at another size may differ in the last place. A
  kernel that is a function writing a texture slot (`access::write` or `access::read_write`)
  carries `DevicePackConversion`, for an 8-bit sRGB, `BGR10_XR`, `BGR10_XR_sRGB` or
  `BGRA10_XR` texture a dispatch may bind there, whose writes its variant encodes through the texture's storage alias (the known
  gaps of textures): the note is fixed at creation and never
  decided at dispatch. `RenderPipelineState::precision_notes` carries it likewise where the
  state's vertex or fragment function is a function writing a texture slot, fixed at creation and never decided at a draw.
- `ComputePipelineState::texture_accesses` answers each texture slot the kernel uses, by index,
  with the access a dispatch of the state marks in its hazards for the texture bound there, read
  from the same interface, as a `BindingAccess` (`MTLBindingAccess`): `ReadOnly` where the
  kernel samples, reads or only queries the texture, `WriteOnly` where it writes it and does not
  read it, `ReadWrite` where it does both, an atomic included. Each variant the state lowers
  takes those slots and accesses or is refused, so no dispatch marks others. The access is what the kernel's operations do, not the argument's `access::`
  qualifier, which Metal's reflection answers (`MTLBinding.access`): a `read_write` slot the
  kernel only writes is `WriteOnly`. A texture an argument buffer, a heap or a resource ID
  reaches is in no slot.
- `ComputePipelineState::buffer_accesses` answers each buffer slot the kernel uses, by index,
  with the access a dispatch of the state marks in its hazards for the buffer bound there, read
  from the same interface, as a `BindingAccess`: `WriteOnly` where the kernel writes the buffer
  and does not read it, `ReadWrite` where it does both (an atomic, or a store of part of a word,
  which reads the word), `ReadOnly` otherwise. The access is what the kernel's operations do, not
  the argument's declaration, which Metal's reflection answers (`MTLBinding.access`: `ReadOnly`
  for a `constant` or `const device` buffer, `ReadWrite` for a `device` one): a `device` buffer
  the kernel only writes is `WriteOnly`. A slot not answered as written is written by no
  dispatch: what a function writes is read from its specialized AIR, which every variant of the
  state is lowered from. A dispatch that binds a buffer below its argument's alignment may read a
  `WriteOnly` slot too, where a store merges part of a word.
  A buffer an argument buffer, a heap or an address reaches is in no slot, and neither is a
  function table.
- `ComputePipelineState::writes_unbound` answers whether the kernel may write memory through
  something other than its bound slots: an argument buffer's buffer or texture, an address, a
  resource ID, or an indirect command buffer it encodes. False is proven for every dispatch of the
  state, and a dispatch of a state that answers true makes `CommandBuffer::writes_unbound` true, by
  the same fact. A resource no slot answers as written is not written by a state that answers
  false. Metal has no counterpart: the program declares such resources with `useResource:usage:`
  and `useHeap:`.
- `ComputePipelineState::kept_addresses` answers the buffer slots whose address the kernel may
  keep past a dispatch, a bit a slot: it makes a pointer into the buffer an integer, stores one into
  `device` or `threadgroup` memory, encodes one into an indirect command, or hands one to an
  operation that may keep it. A clear bit is proven for every dispatch of the state, so a consumer
  that moves a buffer to another address knows that no dispatch which bound it at that slot left an
  address of it behind. It speaks of the bound slots alone, not of a buffer an argument buffer, a
  heap or an address reaches. Every bit is set where that is not proven: for a kernel the consumer
  compiled, and where the translator does not analyze the kernel. The state's first call decodes and
  analyzes the kernel's AIR on the calling thread, which costs about half of what compiling the
  kernel does, and later calls answer at once. Any number of threads may ask at once, and no lock of
  the runtime is held while the AIR is read; ask it where you hold no lock that your own commits
  need. Metal has no counterpart.
- A state answers Metal's `staticThreadgroupMemoryLength`
  (`ComputePipelineState::static_threadgroup_memory_length`), rounded up to 16 bytes as Metal
  reports it, without the threadgroup memory the runtime adds beside it, and `threadExecutionWidth`
  (`thread_execution_width`), 32 on every device: a kernel that observes its SIMD group runs it 32
  wide, and one that does not cannot tell its width. `imageblockMemoryLengthForDimensions:`
  (`imageblock_memory_length_for_dimensions`) answers 0 for a kernel that declares no imageblock, as
  Metal does; one that declares an imageblock, or whose compile kept no reflection to tell, answers
  `Gap::ImageblockLength`: the one recording of Metal's answer for such a kernel
  (`pipeline-facts-compute-imageblock`, 256 bytes at 8 by 4 by 3) settles no rule.
  `requiredThreadsPerThreadgroup` (`required_threads_per_threadgroup`) is
  the descriptor's size, `[0, 0, 0]` where it set none, as the M3 recordings
  `pipeline-facts-compute-plain` and `pipeline-facts-compute-described` answer, and
  `supportIndirectCommandBuffers` (`support_indirect_command_buffers`) is the descriptor's: such a
  state is the same content as one without it and dispatches as any other. A buffer of compute
  commands is refused at its own making (Known gaps of indirect command buffers).

### The cache directory

Every `VkPipeline` of a device, compute or render, is made through the device's pipeline cache: a
few `VkPipelineCache`s, its parts, each internally synchronized, which threads that create at once
share.
`DeviceOptions::pipeline_cache_dir` names a directory, made where it is missing, that keeps it and
the lowerings from one device to the next:

- `pipelines-<header>-<number>`: one part of the pipeline cache: the keys of the pipelines made
  through it, 8 bytes each, then its data as `vkGetPipelineCacheData` gave it, after a magic and the
  length and the checksum of both. `<header>` is the hex of the whole 32-byte pipeline cache header
  the device's driver writes, opaque bytes: a device or driver version whose header differs in any
  byte, its `pipelineCacheUUID` included, has parts of its own. `<number>` is the host's time as the
  part was begun, so a later part has a larger one. Devices with one header, in one process or
  several, start from the same parts. One device never writes over what another wrote since: it puts
  what it made in a part of a new number. The directory keeps the parts of at most four devices: a
  device's seed removes those of the others written longest ago. A write is a temporary file renamed
  over the part, so a process killed in it leaves the part as it was and the temporary file beside
  it, which a device's seed removes once it is a minute old. Taking a part writes nothing to it. A
  device whose driver's data of an empty cache does not begin with a version-one header (a driver may
  cache nothing; lavapipe in Mesa 26.2.4 gives 20 bytes) keeps no parts: it reads none and writes
  none, and its cache lives with the device. A file named `pipelines-<header>` alone, an earlier
  version's whole cache, is removed.
- `recent-<header>`: the numbers of the full parts by last use, and how many of the first the last
  device to end made pipelines through: under a kilobyte, written at a device's end where it changed.
- `translations/`: each function's lowering, a kernel's or a render pipeline's vertex or fragment
  function's, named by its `FunctionCompileKey`, which covers everything that changes the
  lowering: the function's AIR, entry, constants and linked functions, its lowering inputs (a
  kernel's variant, or what its use in the render pipeline gives), the device profile's
  fingerprint and the translator's semantics version. A state whose lowering is there reads it in
  place of lowering (`Metrics::translations_loaded`, beside `Metrics::translations`); a kernel
  variant the translator refused is kept too, and so is its answer that a kernel observes its
  threadgroup partition, which a state on the directory reads in place of asking it again.
- `renders/`: each render content's record, 122 bytes, named by the hex of the translator's key of
  its descriptor (`Device::queried_render_descriptor_key`), which reads no function: the
  `FunctionCompileKey` of its vertex and fragment functions' lowerings. A state of a content the
  device does not hold reads its record and the two lowerings it names
  (`Metrics::render_records_read`), so neither function is decoded or specialized. The name covers
  everything that changes either lowering: every field of the descriptor, the fields the functions'
  specialization reads among them; each function by its library's AIR hash (its content), its entry,
  its constant values as supplied, its linked functions and dynamic libraries; the device profile's
  fingerprint; and the translator's semantics version. The record holds the translator's semantics
  and artifact format versions and the descriptor's key again under a checksum, so one of another
  version or another content is a miss and is removed. A record naming a lowering the directory no
  longer holds is a miss too, counted (`Metrics::render_records_stale`): the state decodes,
  specializes and lowers as with no record, and keeps the record again. Records are written and
  counted as lowerings are, within the cap below.
- `stages/`: the cache data of each `VkPipeline` of a kernel past the stage bound, one file per
  pipeline, which the consumer's helper compiled (Kernels past the stage bound, below). At most
  256 MiB and 32 files, apart from the pipeline cache's parts and the lowerings' cap.

**The pipeline cache.** One part is open: new pipelines are made through it, and it alone grows and
is written. The others are full, at 16 MiB of data. A part lists the key of each pipeline made
through it, a hash of the pipeline's SPIR-V and of the states its create names, and a pipeline is
made through the part that lists its key. The number and the size of the parts are the same on every
device. What that gives: a run writes the part it adds to and no other; the parts no pipeline of the
run is in are not read, and take no host memory; and past the bound the parts used longest ago go,
not everything. What it costs: a stage already compiled for a pipeline in a full part is compiled
again for a new pipeline that shares it, where the driver keeps no cache of its own beside this one;
and the words of each shader are hashed for the key, a render function's once, as its module is made,
and a kernel's at each `VkPipeline` it makes.

The reaper makes the open part empty first when it starts, which a creation that comes before it
waits for (microseconds). Then, off every guest thread, it reads the keys of the parts the directory
holds, takes the latest one that is not full up again as the open part, and reads the full parts the
last device to end made pipelines through. A creation meanwhile goes through the part that lists it,
or, until the open part is taken up, through the empty one (`Metrics::creations_before_seed` counts
those), and what those compiled is in no part: a later run compiles those pipelines again, once. A
creation whose full part is not read yet reads it, and waits for that part alone. A part that does
not check, whose data does not begin with the device's pipeline cache header (whole, the
`pipelineCacheUUID` a new driver version changes included), or that the driver refuses, is removed. A
pipeline the driver does not find in the part that lists it is listed in the open part from then on,
so one that a part lost costs a compile in at most two runs. A pipeline library that takes no shader
stage stays where it is listed: ANV answers for one each time that the cache did not hold it.

Once pipeline creation has been quiet for 20 ms (no creation running and none ending) after a
creation, the reaper looks at the open part: it reads its size (`vkGetPipelineCacheData` with no
buffer), and where the size at least doubled since the last write, writes the part: a temporary file
renamed over it, never appended to. Where the part is full it is written, is closed, and a new empty
part is open from then on. Where the part's file lacks a second of compile time or more (the time of
the creation calls the cache did not answer since the last write), the reaper wakes once more after
10 s with no creation and writes the part where it grew at all: a late write. So the reaper writes at
most twice a quiet period, each time one part, and a run that makes no new pipeline writes nothing. A
process killed loses the pipelines made since the last write, which a later run compiles again: less
than a second of compile time and what was made since creation was last quiet for 10 s. The look's
reads run under a lock every creation holds shared, which the look takes exclusive by a try, so none
of them runs during a creation (which Vulkan allows, and during which Intel's Windows driver
101.2145 for the UHD 630 has faulted reading the data): a look that finds a creation begun since
creation was quiet is skipped until creation is quiet again
(`Metrics::pipeline_cache_looks_skipped`), and a creation that begins during a look waits for that
look alone (`Metrics::pipeline_cache_lock_waits` counts those waits,
`pipeline_cache_lock_wait_nanos` their time and `pipeline_cache_lock_wait_max_nanos` the longest).
The process's first creation runs alone, on whichever device: one that begins on another thread
meanwhile waits for it, counted the same way, and every later one runs beside others. Vulkan lets
threads create at once, but NVIDIA's Linux driver (615.71.09 and 620.85.02) has faulted inside
`vkCreateGraphicsPipelines` where a process's first ones ran at once.
The device's drop writes the open part once more where its size changed at all, and so does a quiesce
before it, so a process that ends with `_exit` after a quiesce keeps what it made (Quiesce and
exit). No creation waits for a write.

The parts hold at most 256 MiB of data when the reaper looks, in memory and on disk, and at most 32
are full, about one and a half times the largest set measured: one boot of a compute benchmark makes
1022 pipelines, whose data is 177.1 MB on ANV (Mesa's Intel driver, on an Iris Xe), 22.8 MB on
NVIDIA's driver and 5.5 MB on RADV; one long recorded session's 448 pipelines write 62.6 MB of data on
KosmicKrisp (the Mac host's driver) and 1.5-11.1 MB on NVIDIA's, RADV's and ANV's drivers. Past it,
as a part fills or as a device starts, the parts used longest ago go, their files with them, each one
a look removed counted in `Metrics::pipeline_caches_replaced`. Compiling faster than creation is
quiet for 20 ms can take a part past 16 MiB; one past 256 MiB is not written, which
`Metrics::pipeline_cache_writes_skipped` counts, once for that data. A directory keeps the parts of
at most four kinds of device or driver version, so they take at most 1 GiB of disk. A part in memory
costs host memory: on KosmicKrisp, 59.6 MiB of data raised the process's footprint by 119.3 MiB, about
twice the data. `Gauges::pipeline_cache_bytes` is the size of the parts in memory at the reaper's last
look, and is zero once the device is torn down. With no directory the cache is the same, made empty,
its full parts in memory alone, and nothing is written.

**The lowerings** live in two generations, `g<N>/` (young) and `g<N-1>/` (old), each holding at most
half of `DeviceOptions::pipeline_cache_cap` (128 MiB where it is `None`: half of it is about seven
times the 9.16 MB a long recorded session's 282 lowerings fill). A lookup tries young, then old, and
a hit in old has the reaper move the file into young by a rename, before its next write, and with
young where that moves on first. No thread that makes a state changes the directory. A new file goes
into young, written by the reaper off every guest thread: a state hands its lowering over and
returns, and where it would take the lowerings waiting for the reaper past 8 MiB it is dropped and
counted (`Metrics::cache_writes_dropped`), never waited for, and lowered again by a later device. A
lowering larger than 8 MiB by itself is queued where none waits, so the heaviest kernels are kept
too. The write that takes young past half the cap starts the next generation: young becomes old, and
the old one is removed whole, by a thread the store starts for it. So a file stays for at least half
the cap, and at most the whole cap, of files written or moved after its last use, until a device of
a newer translator opens the directory (below). Half the cap is what the store is sure to keep: a
set of functions used over and over that is larger than half the cap is partly removed at each new
generation and lowered again. On disk the lowerings take at most the cap, and while a removal runs,
also what is left of the generation it removes; the pipeline cache's parts are beside them. A file larger than half
the cap is not kept. `Metrics::cache_bytes_written` counts the bytes the device wrote there,
lowerings and parts.

The bytes young holds are counted in `state`, a file of 40 bytes beside the generations, read and
written under its lock, so devices open on one directory, in one process or several, share its
files and one count; they should pass one cap, since each starts a generation at half its own.
After the count, `state` records the newest translator semantics and artifact format versions a
device opened the directory under. Every file's name holds the semantics version, and a lowering
decodes under its own format version alone, so a device under a newer translator reads no file
an older one wrote. So a device whose translator is newer than the recorded one, in either
version, retires both generations at its open: young moves two generations on, counted empty, the
store's thread removes the two it found, and `state` records the higher of each version. A device
at the recorded versions or older ones retires nothing and records nothing. So two builds of
different versions on one directory, at once or in turn, keep each other's files after the newer
one's first open. A `state` of 24 bytes, as an earlier version of the runtime wrote it, reads as
older than every translator: its first open retires both generations once. An earlier version
writes only those 24 bytes and leaves the recorded versions as they are.
Opening the directory reads `state` and checks for a generation a removal left unfinished, and for
the `pipelines/` directories under young and old in which an earlier version kept one file of
pipeline data per `VkPipeline`, which the store's thread then removes; it lists no directory.
The reaper then reads the names of the files under young and old once, off every guest thread, and
the device keeps them in memory: eight bytes a file and the room of a hash set, for at most 65,536
files a generation. So a state of a kernel no device lowered before learns that without a system
call, where a lookup of an absent file could wait in the kernel for the reaper's writes to the same
directory. A generation the device itself starts, as both are in a new directory and at a newer
translator's first open, begins empty and is not read. Until the names are there, and in a
generation of more files, a lookup asks the disk. A file another device on the directory writes
after this one read the names is a miss for this one until it is made again: a lowering made
twice, never a wrong one.

The costs a guest thread meets do not grow with the number of files. Measured with 100,000 and 1,000,000 files of 100
bytes (release build, btrfs on Linux / NTFS on Windows): opening the directory 10-11 µs / 106-129
µs, with no resident growth on Linux; a hit in young 1.8-2.0 µs / 49-50 µs; a miss 3.6-4.4 µs /
30-35 µs; a hit in old and its move into young, 15-21 µs / 244-249 µs; a write 15-17
µs / 253-330 µs. The store's own thread removes a dead generation of 49,800 / 499,800 files in
0.42 / 4.6 s on btrfs and 4.0 / 43 s on NTFS.

Each write is a temporary file renamed over its name, a lowering's made in a directory of its own
under its generation (`g<N>/new/`), so a state's lookup never waits for one to be made; the rename
still changes the directory lookups read. Each file checks itself (the translator's self-checking
encoding, a part's checksums), so a file cut short, by a crash or a power loss, is a miss and is
removed: nothing unchecked reaches the driver. A failed read or write, a full disk included, is a
miss too, and never fails a call; in a directory the device can read and not write, its hits stay
where they are and it writes nothing. A `state` that is missing or does not check is rebuilt from
the generations' names, with young counted full.

### Kernels past the stage bound

A driver's compiler takes memory that grows faster than the stage, in the process that creates the
pipeline. The translator states each module's weight (`ModuleStats::entry_weight`: the entry's
instructions, each call counted as its callee's body and each subgroup instruction as 64), and the
stage bound is `COMPILED_STAGE_WEIGHT`, 39,014: the heaviest kernel measured to compile in its creating process
within 512 MiB of that process's resident growth on every driver measured. Made cold (no pipeline
cache, the driver's shader cache off) and alone in a process of its own, a real program's kernel
of that weight grew the process by 350 MiB in 6.8 s on ANV (Mesa 26.2.6, the Iris Xe of RPL-P), 148
MiB in 1.8 s on NVIDIA's driver (620.70.06, an RTX 3090) and 80 MiB in 0.55 s on RADV (Mesa 26.2.6,
a Radeon 780M). Above it, on the same Iris Xe, an older build's kernels of entry weights 73,814,
75,886 and 99,109 took peak resident sets of 1.76, 2.24 and 3.65 GiB in 45 s, 47 s and 132 s. No
Vulkan query states how large a stage a device's compiler takes, so the bound is one for every
device; it rises when a heavier kernel is measured to compile within 512 MiB. A subgroup instruction
counts as 64 because a driver's compile grows with one many times faster than with any other
instruction: a kernel of entry weight 24,814 holding 3,772 subgroup instructions passed 6 GiB
compiling on an RTX 3090 (NVIDIA 620.70.06), where the kernel of 39,014 above grew the process by
148 MiB. A kernel past the bound is never compiled in the process that runs the program: each of its
`VkPipeline`s is compiled in a helper process the consumer starts, caps and times, and is created
here from that compile's cache data alone.

A kernel past the bound only because it emulates its SIMD groups in place of the device's widest
subgroup mode is planned again keeping that mode pinned: the re-plan takes the pinned module where
it weighs less than the emulated one by the stage weight; otherwise the emulated one goes on. The
one taken compiles in the process where it is under the bound, and in the helper where it is not.

A fill's memory follows the threadgroup size its pipeline is made at, as the workgroup size is part
of what the driver compiles. On the Iris Xe of RPL-P (ANV, Mesa 26.2.6) one emulated module of
weight 46,491 took 794 MiB in 18.5 s at 1 thread a threadgroup and 2,630 MiB in 57.7 s at 32, the
state's execution width; at 1,024, its `max_total_threads_per_threadgroup`, the helper passed the
consumer's 3,072 MiB cap after 46 s and the pipeline was refused (twice of two). So a kernel whose
fill fits at its execution width can be refused at a larger threadgroup.

What the heaviest kernel measured takes, filled once in the helper from empty caches under a
3,072 MiB cap (the helper's peak resident set), at 32 and at 1,024 threads a threadgroup: at a
weight of 213,304, 1,350 MiB in 32.8 s and 1,991 MiB in 48.5 s on an RTX 3090 (NVIDIA 620.70.06),
and 1,192 MiB in 15.7 s and 1,401 MiB in 17.9 s on an RX 7900 XTX (RADV, Mesa 26.2.6). On the Iris
Xe of RPL-P (ANV, Mesa 26.2.6) neither it nor a kernel of weight 59,259 is made at either width:
their helpers pass the cap, or end on a fault in the driver's compiler, which is kept as
`StageBreach::Ended` (below).

Render stages have a bound of their own, 99,109, as no helper compiles a render stage: a render
pipeline with a stage past it is refused (Known gaps of render pipeline states), and one at or
under it compiles in the process that runs the program with no cap, past the kernels' bound too.
The two numbers measure two things: where a kernel leaves the process, and where a render stage is
refused because nothing else can compile it. They are one number again when a helper compiles
render stages. `Metrics::render_makes_past_kernel_bound` counts the render pipelines translated
with a stage past the kernels' bound, and `Metrics::render_weight_past_kernel_bound_max` holds the
heaviest such stage's weight.

- The make of such a `VkPipeline` (at the state's creation, a `prepare_dispatch` call or a
  dispatch) reads the pipeline's entry under `stages/` in the cache directory. With data, it
  makes a `VkPipelineCache` of that entry alone and a shader module of the kernel's words,
  creates the pipeline through them with
  `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`, and destroys both: the device's own
  pipeline cache and its files never hold the pipeline, and the kernel holds no shader module,
  only its words, of which each make, two at once included, makes its own. Vulkan lets a module
  go while pipelines made of it are in use. A driver may keep a copy of a module's code for the
  module's life: destroying the module of a kernel of 7,966,928 bytes of words, its pipeline
  kept, gave back 7.6 MiB of heap on an RTX 3090 (NVIDIA 620.70.06).
  `Metrics::pipelines_from_stage_fills` counts these creates, which `pipelines_created` counts too.
- With no entry, the make is refused with `Error::StageUnfilled`, carrying a `StageRequest`. Two
  requests of one pipeline compare equal and hash alike (by the pipeline's stage key, the name of
  its entry), so a consumer joins the makes, the `prepare_dispatch` calls and the dispatches that
  meet one pipeline into one helper run. The consumer starts its helper process, whose main calls
  `serve_stage` with an instance made as its own process's and the `DeviceOptions` the device was
  opened with, and hands the helper's two pipes to `Device::fill_stage` on a thread of its own.
  That call writes the request, reads the helper's cache data and keeps it as the entry
  (`Metrics::stage_fills`), and answers the helper's own times, from its host clock
  (`StageSpans`: its device's creation and its `vkCreateComputePipelines` calls); the make
  then succeeds when asked again. A kernel that reaches a texture buffer, on a device that holds a
  format of them as words, has a pipeline and its words twin (Textures, above), made in one make:
  they are one request, one entry and one helper run, which compiles both. A request holds the module's
  words specialized for the pipeline (its specialization constants fixed at their values, as
  every compute pipeline's module is), the pipeline's entry point and pinned subgroup size, and the device's
  `deviceUUID`, `driverUUID`, pipeline cache header and enables, so the helper opens the same
  device with the same features. The enables are a digest of the device's extensions, the consumer's
  features and the translator's profile, and are part of the stage key; they leave out
  `VK_KHR_present_id`, `VK_KHR_present_wait`, `VK_KHR_present_id2` and `VK_KHR_present_wait2`, which
  only number a present or wait for one, and `VK_KHR_present_mode_fifo_latest_ready` and
  `VK_EXT_present_mode_fifo_latest_ready`, which only add a present mode. None of the six adds
  anything to a shader or a pipeline, so a consumer that comes to enable them compiles no kept stage
  again, and its helper may open its device without them.
  A helper whose device differs is answered `StageFill::NoDevice` or `StageFill::Enables`, and one
  of another build of the runtime `StageFill::Version`.
- rt starts, caps, times and kills no process, and asks no helper again. A consumer that ends its
  helper for its memory cap or its time limit keeps that with `Device::record_stage_breach`
  (`StageBreach::Memory`, `StageBreach::Time`), and one whose helper ended before its reply
  (`StageFill::Ended`) with no end of the consumer's, as a helper whose driver faults in the
  compile does, keeps that as `StageBreach::Ended`. A compile the driver failed is kept as
  `StageBreach::Compile` by `fill_stage`; one that ended with `VK_ERROR_OUT_OF_HOST_MEMORY`,
  `VK_ERROR_OUT_OF_DEVICE_MEMORY` or `VK_ERROR_DEVICE_LOST` is the host's state and not the
  kernel's, so nothing is kept of it and the pipeline's next make asks for a fill again. A driver
  that answers one of the three for a kernel it cannot compile (Mesa 26.2.6's ANV answers the first
  where its compiler gives no message) is therefore asked again by each make, which the consumer
  bounds by asking once in its run. A breach is an entry of the same directory, and refuses the pipeline's makes (`Gap::StageSize`,
  `StageGap::Breach`) with no helper asked again (a time or an ended breach of one device life, in
  that life alone: below). Cache data the driver answers compile-required for refuses them too
  (`StageBreach::CompileRequired`), on that device alone: its entry stays, the device remembers the
  last 32 such pipelines and refuses them with no entry read, and a new device, as after the
  program's next start, tries the entry again. No helper is asked for it. The stage key holds the
  driver's pipeline cache header, so a new driver version asks again.
- A time breach and an ended one hold the count of the device lives that met either, 1 or 2, and
  the id of the last of them (a `Device` is one life; each made gets an id of its own), as a busy
  host can cause the one, and a driver that faults on an allocation that failed the other. Kept once, it refuses the
  pipeline's makes in that device's life alone: a later device's make is refused with
  `Error::StageUnfilled` again, and the entry stays, so the consumer's helper is asked once more
  and a breach it keeps there counts a second life, which refuses in every life, as the other
  breaches do, until the driver's version changes. A fill takes the breach's place, so a fill
  after the first clears the count. The count's record holds a version of its format; a time or
  an ended breach kept before the count is a miss and is removed.
- A memory breach also holds the memory ceiling the consumer gives its helper,
  `DeviceOptions::stage_memory_ceiling` (bytes, 0 by default), as the device that kept it was
  given. That ceiling is a fact about the consumer's helper: rt only stores it with a memory breach
  and compares it at a make, and takes no other path by it, on any device. On a device given a
  higher ceiling than the breach's, its entry is a miss and is removed, and the make is refused
  with `Error::StageUnfilled` again: the consumer runs its helper under the higher ceiling, and the
  fill, or a breach kept under that ceiling, takes the entry's place. At the breach's ceiling or
  below, it refuses as before. A memory breach entry that holds the breach's byte alone, with no
  ceiling after it, counts as kept under 0. Time and compile breaches hold no ceiling.
- An ended breach also holds the version of rt's helper code it was kept under (4 bytes), which rises
  with each change to what `serve_stage` does. Under a later version its entry is a miss and is
  removed, and the make is refused with `Error::StageUnfilled` again, so a fix of rt's helper asks
  the helper again; a driver's fix asks again through the driver's header in the key.
- The entries are files of the cache directory: nothing of an entry stays in memory past the call
  that reads or writes it. A fill whose entry the directory does not take (a full disk, or a
  directory another user owns) still holds, on its device alone: the device keeps the data of the
  last 4 such fills in memory (about 30 MB at the largest entry measured), each make from one
  tries the directory again and lets the memory go once it takes the entry, and a later device
  asks the helper again. `Metrics::stage_fills_unwritten` counts them. Each entry holds its key again under a magic, its length and its
  checksum; one that does not check, names another key or holds data that does not begin with the
  device's header is a miss and is removed. A hit marks its file used. `stages/` holds at most
  256 MiB and 32 entries; each write removes the entries past that, the least recently used first,
  and the temporary files over a minute old that writes cut short left.
- A device with no cache directory, and one whose driver writes no pipeline cache header
  (lavapipe in Mesa 26.2.4), keeps no entry: the make is refused (`Gap::StageSize`,
  `StageGap::NoCacheDirectory` or `StageGap::NoPipelineCache`).

Measured with one kernel of entry weight 842,031, whose request is 15,969,892 bytes, each step in a
process of its own with the drivers' own disk caches off. The helper's fill (its instance, its
device and the compile) took 53.6 s on a Radeon 780M (RADV, Mesa 26.2.6) and 129.3 s on an RTX
2080 (NVIDIA 620.70.06), and kept an entry of 5,866,121 and 7,594,869 bytes. A make in a new
process, the device's pipeline cache removed, created the pipeline from the entry alone in 3 ms and 33 ms;
with the entry removed too, the make was refused unfilled. A create with the flag through an empty
cache is answered compile-required on both.

### Visible-function tables

- `ComputePipelineState::function_handle` is `functionHandleWithFunction:`: the handle of a
  function the descriptor's `linked` lists in `functions` or `binary_functions`, the
  translator's `FunctionHandle`, numbered as `LinkedFunctions::function_handle` numbers them;
  `None`, Metal's nil, for a private function or one the state does not link.
- `ComputePipelineState::new_visible_function_table` is `newVisibleFunctionTableWithDescriptor:`
  (`VisibleFunctionTableDescriptor::function_count`): a table of null entries, its words laid out
  as the translator states (`bind::function_table_header`, then one word per entry at
  `bind::function_table_entry_offset`) in a Shared block of its own, which the runtime writes
  through its mapping. `VisibleFunctionTable::set_function` and `set_functions`
  (`setFunction:atIndex:`, `setFunctions:withRange:`) write the handles' words there, so a
  dispatch calls the entries as they stand when it runs: an entry set after the dispatch is
  encoded and before its command buffer is committed is the one it calls. An index at or past the
  table's size is `Refusal::FunctionTableIndex`, and nothing is written. `gpu_resource_id`
  (`gpuResourceID`) is the device address of the words: a function reads a table whose ID an
  argument buffer holds there, needing no `use_resource`, and reads the ID 0 as a null table.
- `RenderPipelineState::function_handle` is `functionHandleWithFunction:stage:`, over the functions
  the state's function of that stage links, and `RenderPipelineState::new_visible_function_table`
  and `new_visible_function_table_in` make the same table a compute state's do: Metal's `stage`
  changes nothing of a table. Metal answers nil to both for more than one stage, which the
  consumer answers. A render encoder binds a table at a vertex or a fragment function's buffer
  index (`set_vertex_visible_function_table`, `set_fragment_visible_function_table`; the range
  calls are loops of them) as `set_vertex_buffer` binds a buffer, and a draw calls through it as a
  dispatch does.
- `ComputePipelineState::new_visible_function_table_in` takes the words' place from the consumer:
  an offset of a Shared block of the pool, a multiple of 256, of the bytes
  `ComputePipelineState::visible_function_table_size_and_align` answers, refused as an indirect
  command buffer's place is (Indirect command buffers).
- A call through an entry calls the function with that word among the linked functions of the
  dispatch's state, or of its draw's state's stage; a null entry, a table of no entries and an unbound slot are what the kernel's
  `is_null_visible_function_table`, `size` and null-pointer checks read. A table or handle another
  state answered calls whichever function has the word in the dispatch's state, or nothing, and
  yields zero.
- The device test `function_tables` dispatches through tables of two orders, one with a null
  entry, one of no entries, an unbound slot and an entry set after encoding, and compares every
  word the kernel writes; it draws through a vertex and a fragment function's tables the same way.

### Known gaps of pipeline states

- The process's first pipeline creation, a kernel's or a render pipeline's, runs alone, and one
  begun meanwhile on another thread waits until it has ended (the pipeline cache, above). Metal
  promises neither order nor time there. It costs about one creation's time, once for a process, and
  only where several threads create at its start; behind a first pipeline that takes long to compile
  the others wait as long. From the first device's making to the first and the tenth pipeline of ten
  small kernels, in a new process with an empty driver cache, medians with and without the rule: on
  an RTX 2080 (620.85.02), four threads 10.8 and 37.3 ms against 9.5 and 27.2 ms, one thread 11.8
  and 77.2 ms against 12.0 and 77.4 ms; on an RX 7900 XTX (RADV, Mesa 26.3.2), four threads 3.2 and
  8.7 ms against 2.9 and 6.1 ms, one thread 3.4 and 17.2 ms against 3.6 and 17.4 ms.
- On an AMD Radeon RX 7900 XTX (RADV, Mesa 26.2.6, Linux 7.3.3), one guest compute kernel whose two
  small constant-space arguments are read through uniform buffers (Constant views) runs 4.0% slower
  in GPU time than through storage buffers (7.400 against 7.118 µs a dispatch); its compiled code is
  the same in both forms but for four scalar instructions fewer in the uniform form, so the cause is
  outside the kernel's code and not identified. The variant a dispatch lowers where no uniform range
  holds a binding (Constant views) is a compile at that dispatch.
- A state of a kernel whose function was specialized with a required function constant left
  without a value is refused (`Error::Translation`) where the translator's reading of that
  constant leaves a structure it cannot lower, and Metal makes and runs the state: a kernel whose
  explicit imageblock argument that constant gates, and whose body still reaches the imageblock,
  carries the translator's `Unsupported{Imageblocks}` with `ImageblockCause::Missing`. What Metal
  computes from such a constant is undefined (docs/API.md, "Function constants").
- A simdgroup sum, product, prefix sum or prefix product is a tree of shuffles with ordinary
  arithmetic on every device, never the device's subgroup arithmetic, which is slower than the tree
  on every NVIDIA card measured (an RTX 3090, an RTX 2080 and an RTX 5080 Laptop GPU) and faster on
  the AMD and Intel cards measured; no Vulkan query tells them apart, and no form is taken at a loss
  on one card for a gain on another. In each of five
  rounds a lane reads the partial of the other block of its aligned lanes and combines it with its
  own, each `float` round an operation of its own. Where every lane of the SIMD group takes part it
  reads the lane across the block: in rounds one and two by a quad swap where the stage takes quad
  instructions (a shuffle-xor elsewhere), in the others by a shuffle-xor. Where part of the SIMD
  group may take part it reads that block's first lane found by a ballot, by an indexed shuffle. A
  `half` sum or product is Metal's tree of rounded `half` operations: held at 16 bits with
  `shaderFloat16` (the 16-bit floats query), and in `float`
  rounded to `half` each round elsewhere; the emulated tier keeps its workgroup tree. Where the
  device's reduction was faster the tree costs GPU time, most where part of the SIMD group takes
  part: the device's reduction fills the lanes that do not with the identity, and a shader cannot
  read them. GPU time at the 50th percentile over three rounds, the tree's and the reduction's it
  replaced each from one job on the same card, for the harness's `simd_fsum` (16 `float` sums a
  thread, half of them with part of the SIMD group taking part) and `simd_fscan` (16 inclusive and
  exclusive prefix sums a thread, the same way): an Iris Xe (ANV, Mesa 26.2.6) 2559.2-2559.9 us
  against 2512.5-2512.8 us (+1.9% between the medians) and 3286.1-3286.7 us against
  2512.0-2513.5 us (+30.8%), a Radeon 780M (RADV, Mesa 26.2.6) 892.7-893.4 us against
  857.7-859.9 us (+4.1%) and 1040.5-1043.2 us against 858.2-859.0 us (+21.3%), an RX 7900 XTX
  (RADV, Mesa 26.2.6) 164.9-165.7 us against 153.8-154.4 us (+7.3%) and 174.0-175.0 us against
  154.0-155.0 us (+12.8%), and an RTX 3090 (NVIDIA 620.70.06) 131.7-132.7 us against
  164.2-165.6 us (-20.1%) and 151.2-153.6 us against 170.9-172.1 us (-12.0%). The harness's
  integer `simd_reduce` is within 1.7% on the four.
- A `float` or `half` `simd_min` or `simd_max` whose call does not carry `nnan` hands the device's
  subgroup minimum or maximum the reduction's identity (`+inf` for the minimum, `-inf` for the
  maximum) in place of each NaN lane's operand, on every device: SPIR-V picks the number of a NaN
  and a number there, yet under `SignedZeroInfNanPreserve` a device can answer a NaN or another
  lane's number. That select costs GPU time where the reductions are nearly all of a kernel's work.
  For dependent `float` `simd_min`s and `simd_max`s without `nnan`, 128 a thread and little else,
  against the same kernel without the select, the median of five alternated rounds' GPU time at the
  50th percentile: an RX 7900 XTX (RADV, Mesa 26.2.6, Linux 7.3.3) 133.4 µs against 125.1 µs
  (+6.6%), an Iris Xe of RPL-P (ANV, Mesa 26.2.6, Linux 7.3.1) 2455.6 µs against 2369.6 µs
  (+3.6%), and an RTX 3090 (NVIDIA 620.70.06, Linux 7.3.1) 567.3 µs against 566.7 µs (+0.1%).
- A kernel's four word stores at consecutive words of one 16-byte block are one 16-byte store where
  the invocation's address is a multiple of 16. Elsewhere, on a device whose compute stage runs the
  subgroup ballot and shuffle classes, a kernel that binds its buffers stores the aligned 16-byte
  unit a lane's last words share with the first words of its subgroup neighbour (the next lane,
  storing the 16 bytes after its own) as one store, the neighbour's words read by a shuffle, where
  the kernel's IR shows that nothing else of the invocation reaches those words: the argument
  declared unaliased, its address not escaping, the stores' block in no cycle, and no other access
  of the buffer and no fence or barrier on a path through that block. Each such block of four
  stores adds a ballot, two shuffles and about 70 other instructions to the kernel, and 192 to its
  weight against the stage bound below. The four word stores stay where the IR does not show that,
  among them every block of four stores inside a loop (the block must be in no cycle, so that each
  invocation runs it at most once), on a buffer reached at its device address, on a device without
  those classes, and for the words of a lane whose neighbour does not store the 16 bytes after its
  own (the last lane of a subgroup, a lane whose neighbour takes another way). Into a Shared buffer,
  which is host memory on a discrete NVIDIA card, word stores are slow: a word took 27-219 ns of
  GPU time on an RTX 5080 Laptop GPU and 8-28 ns on an RTX 2080, by row and by process (the cause
  of the 5080's cost is not identified). The harness's `row_tail` rows store contiguous rows of
  floats four a thread, so a row starts at a multiple of 16 bytes every row for rows of 224 floats,
  every other row for 27,730 floats and one row in four for 27,729 and 49 floats; at the 50th
  percentile of their GPU time in processes of 200 timed runs (100 for the RTX 5080 Laptop GPU's
  lower figures), with every row that does not start at a multiple of 16 stored by word stores (a
  build without the exchange):
  - rows of 27,729 floats take 26-28 ms on an RTX 2080 in some processes and 9.4-9.6 ms in others,
    142-249 ms on an RTX 5080 Laptop GPU and 0.9 ms on an RX 7900 XTX (RADV); on an RTX 3090 they
    take 3.5-4.1 ms in some processes and 55.7-57.7 ms in others (the cause of either card's levels
    is not identified);
  - rows of 27,730 floats take 18-20.6 ms on the RTX 2080, 96-156 ms on the RTX 5080 Laptop GPU
    and 19.1-21.9 ms on the RTX 3090, whose 10th percentile is 2.4-2.6 ms in the same processes;
  - rows of 49 floats take 13-30 ms on the RTX 2080, 30-200 ms on the RTX 5080 Laptop GPU and
    3.3 ms or 32-36 ms by process on the RTX 3090, and 0.2-0.5 ms on the three NVIDIA cards when
    they are stored into Private memory;
  - rows of 224 floats, every one at a multiple of 16, take 3.3 ms, 0.24 ms, 0.9 ms and 2.1 ms on
    the RTX 2080, the RTX 5080 Laptop GPU, the RX 7900 XTX and the RTX 3090.
  With the exchange, against a build without it on the same card (four alternated rounds, the
  median of their 50th percentiles; release; NVIDIA 620.70.06 on the RTX 2080 and the RTX 3090,
  615.71.09 on the RTX 5080 Laptop GPU, Mesa 26.2.6 on the RX 7900 XTX and an Iris Xe (RPL-P)):
  - rows of 27,730 floats take 3.6 ms against 20.5 ms on the RTX 2080, 2.6 ms against 21.2 ms on
    the RTX 3090, 2.1 ms against 97.5 ms on the RTX 5080 Laptop GPU, 91 us against 104 us on the
    Iris Xe, and 0.92 ms either way on the RX 7900 XTX;
  - rows of 27,729 floats take 3.8 ms against 9.6 ms, 2.8 ms against 3.9 ms, 3.1 ms against 145 ms,
    94 us against 116 us, and 0.92 ms either way, on the same five;
  - rows of 49 floats take 6.6 ms against 13.1 ms on the RTX 2080, 19.5 ms against 45.2 ms on the
    RTX 5080 Laptop GPU, 104 us against 119 us on the Iris Xe and 0.88 ms against 0.87 ms on the
    RX 7900 XTX; on an RTX 3090, rows of 49 floats take one level with the exchange (5.3 ms) where
    the word stores take two by run (3.3 ms, and 10 to 86 ms with a mean of 38 ms, in 61 to 73% of
    runs), cause not identified: over 800 runs of each the exchange's mean is 5.3 ms against
    25.8 ms, and where the word stores' 50th percentile is their faster level it reads 3.3 ms
    against the exchange's 5.4 ms;
  - the Private rows take 1.6-2.1% more on the RTX 2080, 0.8-1.2% more on the RTX 3090, 0.1-2.6%
    more on the RTX 5080 Laptop GPU and within 1.2% either way on the RX 7900 XTX, and on the Iris
    Xe 15% and 14% less for rows of 27,730 and 49 floats and the same for 224;
  - rows of 224 and 27,732 floats, every one at a multiple of 16, are within 0.1%.
  On the RTX 5080 Laptop GPU, word stores into Shared memory vary in time from run to run: in one
  process of 200 timed runs of the harness's rows of 49 floats with the exchange, the dispatch's
  GPU time ranged from 7.5 to 21.6 ms (median 13.6 ms), with stretches of eight runs at 7.5-8.5 ms
  both before and after the harness's idle wait, though the module and its work were the same in
  every run; aligned and Private rows run at one level, and the RTX 3090 runs the same module at
  one level, 5.4 ms. No cause is identified.
  In place of the word stores, two 8-byte stores took 21.9 ms on an RTX 3090 for rows of 27,728
  floats bound 8 bytes past a multiple of 16, and one 16-byte store at the first word's own offset
  made no difference to rows of 27,730 floats there, and left rows of 27,729 and 27,730 floats
  within 4% on an RTX 2080; on the RTX 5080 Laptop GPU it took rows of 49 floats from 45.2 ms to
  3.5 ms and left rows of 27,729 and 27,730 floats within 1%.
- A kernel bound below its argument's alignment (an argument of 8 or 16 bytes at a multiple of 4)
  runs a relaxed form of the kernel, whose accesses of that buffer claim 4-byte alignment. A build
  that took that form for every such argument, bound so or not, ran the harness's four `constant_*`
  rows on an RTX 3090 in 234-252 us against 99-122 us.
- On a device that binds a kernel's buffers (Bound kernel buffers), a dispatch whose buffers
  differ from those its command buffer bound last writes a descriptor set for them and binds it,
  and a kernel whose accesses through a bound storage buffer cost the device more than through an
  address runs slower than at its addresses. The harness's rows, GPU time of a build with the form
  over a build that reaches every buffer argument at its address, on the same device (two
  alternated pairs a job, so two ratios; release; Mesa 26.2.6, NVIDIA 620.70.06), and the CPU
  instructions the form adds to a dispatch (user space, a run's over its dispatches):
  - the sets, in rows of many small dispatches: 2,000 command buffers of one dispatch each, each
    binding its two buffers (`burst_2000`), 1.07x-1.08x and +2,951 instructions on the Iris Xe,
    1.09x and +1,685 on the Radeon 780M, 1.13x-1.19x and +2,089 on the RX 7900 XTX, and 1.00x and
    +3,772 on the RTX 3090; 2,000 command buffers of five such dispatches, each in its own compute
    encoder (`burst_2000x5`), in the same order, 0.94x and +1,161, 1.13x-1.14x and +821, 1.08x-1.09x
    and +780, and 1.00x and +1,217; a chain of 512 dependent dispatches, each with its own
    `setBytes` (`dispatch_chain`), 1.02x and +1,842, 1.26x-1.27x and +490, 1.29x and +489, and
    0.99x-1.00x and +2,422;
  - the kernel's access, in a row of one large dispatch whose buffers are bound once: a 3x3 filter
    over a 1920x1080 image (`image_filter`) takes 1.07x-1.08x on the Iris Xe, and 1.00x on the 780M,
    the RX 7900 XTX and the RTX 3090; a plain Vulkan program of that filter, holding none of the
    runtime's code and with no robustness enabled, takes 1.07x with its buffers bound against the
    same program reaching them by address on the Iris Xe (two alternated pairs at p50);
  - a recorded stream with compute dispatches took 7.98% more GPU time a frame on the Iris Xe,
    41.528 ms against 38.460 ms over its 1,050 frames, its four checked frames equal.
    How much of that is the sets' and how much the kernels' slower access is not measured.

  A load wider than 32 bits that crosses a kernel's `set_bytes` copy's bound (its length rounded
  up to a multiple of 4) reads its in-bound bytes, zero past them, or zero, by the device's
  robustness, which may check it as 32-bit accesses (lavapipe, RADV) or as one access (the RTX
  2080, and the address form's check in the shader), as the `set_bytes` tail tests in
  `tests::compute` record; Metal defines nothing there.
- On a device without the bound form (Bound kernel buffers: lavapipe, the UHD 630's Windows driver
  and the 780M under AMDVLK 2025.Q2.1 among the lab's, each with the query it fails), on a kernel's
  slots that keep their addresses by structure, and on every render stage, a buffer argument is
  reached at its device address, with its accesses at an offset that is not a constant checked in
  the shader (Compute encoders, above), where a native Vulkan program binds the buffer as a storage
  buffer and the device's own range check applies. A build that reached every kernel's buffer
  arguments at their addresses took, over a native Vulkan build of the same kernel on the same
  device (device-local buffers, release, two runs each):
  - a particle kernel whose inner loop makes one 8-byte load: 1.15x on an RTX 3090, 1.35x on an RX
    7900 XTX, 1.37x on an Iris Xe and 1.48x-1.50x on a Radeon 780M;
  - a vertical and a horizontal convolution: 1.86x-2.02x and 1.83x on the RTX 3090,
    1.23x-1.28x and 1.22x on the RX 7900 XTX, 1.05x and 1.11x on the Radeon 780M.

  A build that bound those arguments as storage buffers under the pipeline's robust buffer access
  2 ran the particle kernel at 1.01x-1.02x of the native build on the 780M, 1.02x-1.03x on the RX
  7900 XTX, 1.05x on the RTX 3090 and 1.09x on the Iris Xe, so that much of the difference is the
  address form's.
- A driver's create of a state's main pipeline can fail after the state has answered, where Metal
  compiles the state before it answers and a program never meets a state it was given that cannot
  run. Vulkan lets `vkCreateComputePipelines` and `vkCreateGraphicsPipelines` fail with
  `VK_ERROR_OUT_OF_HOST_MEMORY`, `VK_ERROR_OUT_OF_DEVICE_MEMORY`, `VK_ERROR_UNKNOWN` or
  `VK_ERROR_VALIDATION_FAILED` (and `VK_ERROR_INVALID_SHADER_NV`, of an extension the runtime does
  not enable). `finish_pipeline` returns the failure as `Error::Vulkan`, keeps nothing and counts
  it (`Metrics::failed_finishes`); the first dispatch or draw that needs the pipeline makes it
  again, and where that make fails too, that dispatch or draw returns the `Error::Vulkan`. A
  kernel past the stage bound makes its main pipeline at the state's creation (Kernels past the
  stage bound, above): a make the stage bound refuses fails the creation, and any other failure
  there is the first dispatch's in the same way, uncounted by `failed_finishes`.
- A set of pipelines past the pipeline cache's 256 MiB is not kept whole. KosmicKrisp (the Mac host's
  driver) takes about 140 KB of data a pipeline against 3-25 KB on NVIDIA's, RADV's and ANV's drivers
  for the same pipelines, so about 1,900 fill it there; ANV took about 173 KB a pipeline for a
  compute benchmark's 1022, so about 1,550 of those fill it there. Pipelines an earlier translator
  version's SPIR-V made count too until their parts are the ones used longest ago. A guest boot's set
  (32.3 MB after one boot on that host) and one long recorded session's 448 pipelines (62.6 MB) fit.
  Past the bound a program that needs more than the parts that stay makes the rest again at each
  launch: on an M3 Max (KosmicKrisp in Mesa 26.3.1) the driver compiled those 448 in 1,669-2,370 ms,
  and made them in 80.4-81.0 ms where the cache held them.
- Ray tracing's bound acceleration structure is not built (ray tracing is out of scope,
  docs/REFUSALS.md's `RayTracing` row). The runtime makes no acceleration structure, no encoder
  binds one (`setAccelerationStructure:atBufferIndex:`), and nothing supplies the instance count
  of a bound instance structure that the translator's intersection reads. Device creation enables
  neither `rayQuery` nor `accelerationStructure`, so a function that takes an acceleration
  structure is refused when its state is made, as the translator refuses it on a device without
  them (`Unsupported{RayTracing}` naming the two features, the translator's
  `tests::engine_ray_tracing`).
- A sample at a texel offset the shader computes, on a device without `maintenance8` (Chosen by a
  query): the sample branches over the offset's values, one branch per combination of the 16
  values of each lane the shader computes (256 for a 2D offset), each with its value as
  `ConstOffset`, where a
  device with the feature takes the offset as the sample's own `Offset` operand. The branch costs
  compile time: on NVIDIA's driver one fragment function's 255 branches took 193 s to create on an
  RTX 3090, against 80 ms with the operand. Intel's Windows driver for the UHD 630 (101.2145)
  does not list `VK_KHR_maintenance8`, so it takes the branch; its compile time there is not
  measured. For a nearest sample through a constexpr pixel sampler with no mip filtering or
  anisotropy, the shader moves the texel by the offset on every device. It uses the clamped
  texel in a fetch or samples at the moved texel's centre. Test: `tests::filter_nest`.
- A narrow integer's high bits (an 8- or 16-bit value held in a 32-bit word) are cleared by
  `OpBitwiseAnd` by the width's mask on every device. NVIDIA's driver 615.71.09 on Ampere GA10x
  dropped that mask after a signed clamp to exactly the narrow range, so such a kernel answered the
  clamp's sign-extended words there; 620.70.06 answers right, and no card the runtime is run on has
  that driver on that architecture. The other form, `OpBitFieldUExtract(x, 0, N)`, loses the
  device on Intel's Windows driver 101.2145 (UHD 630) at a desktop's first pipelines, so it is not
  used. Test: `tests::narrow`'s `every_device_zero_extends_a_narrow_clamped_sum`.
- A fragment function over its tile's threadgroup memory (a `[[threadgroup(n)]]` argument of a
  fragment function) is `Error::Translation` of `Unsupported{TileShading}`, not implemented, as the
  translator's tile pipelines are for a tile function that reaches its tile's memory: the golden
  table holds both refusals (`engine/cfit_fragment_tile_memory`, `engine/k10ts_*`), and the device
  test `tests::reflection_answers` compares the text of `engine/k10ts_tile_grid`'s across every
  make. No guest of the consumer's can ask for one: Metal's feature set tables give tile shaders
  and imageblocks from the Apple4 family, and both its guests, x86-64 and arm64, answer no Apple
  family.
- Some forms are not lowered by the translator's identity domains, which every state is translated
  under, among them forms argument buffers take under `MTLArgumentBuffersTier1` or
  `MTLArgumentBuffersTier2`, which `Device::argument_buffers_support` answers. A state over a
  function that holds one is `Error::Translation` of `Unsupported{IdentityDomains}`, not
  implemented, whose symbol names the first form it holds:
  - a value of the encoder's ("an encoder value the function reads as F", `F` the `PushField`):
    a bound instance acceleration structure's `InstanceCount`; and, on a device whose kernels do
    not bind their buffers, `SlotBindOffset`;
  - a buffer argument not reached through its device address;
  - a texture argument of a type the identity arrays hold no element of, or whose bound texture's
    state beyond its resource ID the function reads, a storage texture declared with a format of
    its own among them;
  - a texture argument sampled through a sampler the identity sampling does not take;
  - other state of a bound texture or sampler beyond its resource ID, `F` the `RuntimeFact`: a
    cube's view shape, `ImageViewShape`, and a storage texture's numeric type that nothing in the
    function states, `StorageTextureNumericType`;
  - a resource bound through a descriptor;
  - with no symbol, a storage texture's access without a format, not a texture buffer's, that
    neither the device's `shaderStorageImageReadWithoutFormat` or
    `shaderStorageImageWriteWithoutFormat` nor the formats' own bits grant;
  - a bicubic sample of an extended-range texture through `address::repeat` with a constant texel
    offset;
  - an argument buffer's texture of a type the identity arrays hold no element of (a cube read as
    an array, level views, a two-plane, extended-range, RGBX or `ulong` form, or a storage texture
    with a format), one read through another numeric type than its own or as the raw texels of an
    extended-range member, a read of one that decodes an extended-range member, and a handle that
    reads its table entry beyond its element.
- A sequentially consistent fence (`atomic_thread_fence` of `memory_order_seq_cst` beyond the
  thread, at any scope, an LLVM `fence seq_cst`, or a `seq_cst` barrier whose memory scope is the
  device) costs one contended atomic: Vulkan has no sequentially consistent order, so each such
  fence keeps its acquire-release barrier and then adds 1 to one `u32` that every such fence of
  the device shares (`metal2vulkan::pipeline::SEQ_CST_FENCE_WORD` bytes past the zero range the
  runtime pushes as `PushField::ZeroAddress`), at `Device` scope, which totally orders them. A
  threadgroup or simdgroup fence takes the same device word, so it pays the same contention,
  though Metal orders it only within its threadgroup or simdgroup. A `seq_cst` atomic operation on
  device or threadgroup memory takes the same barrier and add, after a store, a read-modify-write
  or a compare-exchange, and before a load (so that no two loads of one thread see two other
  threads' stores in the order another thread's two loads invert). Every non-explicit atomic of
  MSL 4.1 (`atomic_store`, `atomic_load`, `atomic_fetch_add` and the rest) is one, as is an
  `_explicit` atomic of `memory_order_seq_cst` and an LLVM atomic of `seq_cst`: a function built
  for MSL 4.1 pays one contended add for each such atomic it executes. Measured on device fences (a
  synthetic kernel of 1,048,576 invocations, each doing N rounds of integer work, a relaxed
  atomic store, the fence and a relaxed atomic load; median of 9 alternated rounds, the fence
  alone against the fence and its add), the add costs a fixed time per fence executed: on an RTX
  3090 0.0158 against 0.0331 ms at N = 0 (2.09 times) and 0.0188 against 0.0344 ms at 64 (1.83
  times); on a Radeon RX 7900 XTX 0.0143 against 0.0205 ms at 0 (1.43 times) and 1.005 times at
  64; on an Iris Xe 1.015 times at 0 and 1.032 at 64; within 1% on all three from N = 1024. A
  kernel that does little but such fences runs slower by that much; the threadgroup and simdgroup
  fences' cost, and the atomic operations', is read from these device rows, not measured apart. The add is a memory write of
  the function's (`StageInterface::writes_memory`), so a function whose only write it is counts as
  one that writes memory: a dispatch of such a kernel runs where a kernel without writes runs
  nothing, such a fragment function in a pipeline of more than one sample carries
  `PrecisionNote::DeviceFragmentRuns` and takes the sample mask a function with writes takes, and
  on a device that draws a `[[stencil]]` output by bits its pipeline is refused
  (`Feature::StencilExport`).
- Some pointers a kernel makes are refused on every device, as `Error::Translation`. A generic
  pointer (MSL 4.1's, of no address space) that points into one of two or three spaces as the run
  decides is read, written, stepped, compared for equality, asked its space and cast to a named one;
  one that is stored, held in an aggregate, passed to a function the compiler keeps, made an integer
  or ordered against another is `Unsupported{GenericPointer(TwoSpaces)}`. An atomic through any
  generic pointer (`air.atomic.generic.*`) is an intrinsic the translator does not know; Metal
  compiles one and adds where the pointer points, in threadgroup or device memory as the run decides
  (`crates/metal2vulkan-conformance/probes/generic_pointer_atomic.m`, an Apple M3 Max). A thread
  pointer's bits pass through an integer (`PrecisionNote::ThreadPointerBits`: the number is not
  Metal's; the round trip, equality, distances inside an object and its alignment are), but not a
  threadgroup pointer's, nor a thread pointer's in a kernel whose recursion keeps its variables on a
  call stack (`AccessCause::PointerInteger`).
- A 64-bit texture atomic (`atomic_min` or `atomic_max` on a `ulong` texture), which Metal's
  feature set tables give the Apple8 family and later ("GPU devices in the Apple8 family support
  64-bit atomic minimum and maximum using ulong, on both buffers and textures, only on macOS"),
  is refused on every device: a state over a function that calls one is `Error::Translation` of
  `Unsupported{ImageAtomics}`, not implemented. Its one exact form is a 64-bit image atomic
  (`shaderImageInt64Atomics`), which device creation does not enable; no form over 32-bit
  atomics is exact.
- A kernel that calls `mpp::tensor_ops::matmul2d` and was compiled for a deployment target of macOS
  27.3 is refused (`Tensors`, not implemented): that target's header calls the `_v3` forms of
  the functions, which the translator does not read. Of the forms of 27.0 and before it takes a
  product into a cooperative tensor, of `tensor_inline` or cooperative inputs, with a constant `k`,
  of `float`, `half`, `bfloat`, `metal_fp8_e4m3_format` or `metal_fp8_e5m2_format` elements into
  `float` or of `int8_t` ones into `int`, at the shapes and simdgroup counts Metal's layout was
  measured at (32 x 32 x 32 on one simdgroup for the 8-bit floats); any other product, and a
  kernel's `tensor` argument, is refused.
- A derivative in a kernel (`dfdx`, `dfdy`, `fwidth` and their `fast_` spellings) is refused on
  every device: a state over a function that calls one is `Error::Translation` of
  `Unsupported{ComputeDerivatives}`, needing `computeDerivativeGroupLinear`. The translator lowers
  it on a device that enables that feature (`VK_KHR_compute_shader_derivatives`, whose linear
  quads are Metal's four consecutive threads), and device creation does not enable it (Not
  enabled, below), so the lowering does not run under rt.
- Every `VkPipeline` is made through the device's `VkPipelineCache` (The cache directory, above),
  which is empty on a host's first run. Cold, the driver's time for a recorded session's render
  pipelines made through it, against the same pipelines made past any cache (states-only plays):
  5.8% slower on an RTX 3090 (NVIDIA 620.70.06) and 6.8% slower on a second RTX 3090 with a second
  session; 9.8% faster on an Iris Xe (ANV), whose driver shares compiled stages between the
  pipelines made through one cache; level on a Radeon 780M (RADV), 0.4% slower, within the plays'
  spread. Warm, in a second process on the directory a first one filled, with the driver's own disk
  cache on: the second session's 274 render pipelines took 21.4 against 21.0 ms through the cache
  against past it on the second RTX 3090, 5.5 against 21.5 ms on the Iris Xe and 3.6 against 8.1 ms
  on the Radeon 780M; with the driver's disk cache off, 5.6 against 4,280.6 ms on the Iris Xe and
  3.7 against 845.8 ms on the Radeon 780M.
- What a state's creation is given is made there, as Metal compiles a state when it is made:
  every lowering, a kernel's variants among them. Each `VkPipeline` whose key the descriptor
  holds (a kernel's, Compute pipeline states above; a render content's triangle class, and its
  line or point class where `inputPrimitiveTopology` names that class) is made after the answer,
  by the consumer's `finish_pipeline` call, or by the first dispatch or draw that needs it before
  that call has made it. What only a dispatch or a draw gives waits for it: a kernel's
  `VkPipeline` at a threadgroup size, threadgroup memory lengths and an explicit imageblock's size
  is made at the consumer's `prepare_dispatch` call or at the dispatch, a render content's line or point class, unless its
  descriptor names that class, at its first draw of it (one `VkPipeline` for every class needs
  `dynamicPrimitiveTopologyUnrestricted`, which the floor does not require, and no second form is
  chosen by it; on a device with graphics pipeline libraries that make is the class's front
  library, which compiles the vertex stage alone, and a link, Render pipeline states), and its `VkPipeline` under the depth clip mode `Clamp` or the triangle fill mode
  `Lines` or `Points`, or for the last provoking vertex, at its first draw under it (Known gaps of
  render pipeline states). Each such make at a dispatch or a draw is a first-use wait, and on a
  cold cache it compiles in that call, where Metal changes these with no compile: on a cold play,
  `Metrics::first_use_waits` against `Metrics::made_ahead_variants` reads what the consumer's
  pre-pass left to the encoding threads.
- Each compute `VkPipeline` is created from a shader module of its own, made of the kernel's
  words with every specialization constant the fixed constant of its value
  (`metal2vulkan::pipeline::specialize`) and destroyed once the create returns: the driver is
  handed no `VkSpecializationInfo`, every array length is a plain constant, and the workgroup's
  size is the entry point's `LocalSize` literals, so no driver can size a workgroup or an array
  from a constant's default. A render pipeline's stages are made the same way once, with the
  content: each stage's module holds its sample count and amplification count fixed, and no
  graphics `VkPipeline` takes a specialization either. Tests: `tests::deep_threadgroups`, and
  every draw test for the render stages.
- A kernel's module keeps 64 `VkPipeline`s of the threadgroup sizes, threadgroup memory lengths,
  imageblock sizes and tiles its dispatches give: the first 8 it made, and past them the 56
  dispatched last. A make past them evicts the least recently dispatched ones no command buffer not
  yet retired dispatched, and none where work holds every one, so a command buffer that dispatches
  more keys keeps each variant until it retires, and the kernel's next make after that evicts the
  idle ones past 64. A variant evicted and dispatched again is made again, through the device's
  pipeline cache, a first-use wait where Metal makes nothing. One small kernel's variant, made,
  evicted and made again (release build, no validation layer, the drivers' disk caches off): 313 µs
  and then 104 µs on lavapipe (llvmpipe, LLVM 23.1.4), 2,727 µs and then 5.1 µs on an RTX 3090.
  `Gauges::kernel_variants` counts the live variants. A dispatch's threadgroup memory length is
  rounded up to a multiple of 512 bytes where the device has room (Compute encoders, above), so the
  lengths of one step, 32 multiples of 16, run one variant; each threadgroup size is a variant of its own, as a `VkPipeline` fixes its
  workgroup size (30,343 sizes at 1,024 threads), and so is each imageblock size. Tests:
  `tests::kernel_variants`.
- A compute kernel with an explicit imageblock runs at the size the compute encoder's
  `set_imageblock_size` (`setImageblockWidth:height:`) set last, 1 by 1 where it set none, as
  Metal's does. The size is a specialization of the kernel's `VkPipeline`, as a threadgroup memory
  length is, so each size a kernel runs at is one more `VkPipeline`, made at the consumer's
  `prepare_dispatch` call or at the dispatch, a first-use wait (`first_use_variant_waits`), and
  `finish_pipeline` makes none for such a kernel. Metal changes the size with no compile: on an
  Apple M3 Max, a dispatch's first use of a size cost what its second did (medians of 25 runs at 4
  by 4, 16 by 16 and 32 by 32: 202, 228 and 312 µs against 205, 207 and 228 µs, a dispatch at a size
  already used 222 µs). Metal's rule for the size, powers of two of at most 1024 cells, holds a
  kernel to 66 sizes. The Metal Shading Language specification supports imageblocks on macOS for
  Apple silicon only (sections 5.6 and 6.14), so a device that answers `supportsImageBlocks` NO
  gives a guest no imageblock to use. The conformance case `compute-imageblock-sizes` holds one encoder's
  dispatches before any size and at two sizes equal to Metal's.
- A kernel that writes an integer slice of an explicit imageblock to a texture slot no earlier
  operation of the kernel gives a type is refused at its state's creation
  (`NeedsInput(StorageTextureFormat)`): Metal compiles it for whichever integer format is bound,
  and the runtime states a slot's format for a texture's storage alias alone. Metal gives
  imageblocks from the Apple4 family, which no device of the consumer's guests answers.
- An image-only kernel's first dispatch over a grid more than one deep at a tile no state of its
  content has run makes that tile's `VkPipeline` on the calling thread, which waits for it
  (`Metrics::first_use_waits`), through the device's pipeline cache. In each of the two recorded
  streams measured, on a device that holds 1,024 threads along `z`, that made 50 pipelines, all in
  one frame: the frame where the stream's image-only dispatches over such grids start (frame 224
  of one stream and 312 of the other). The 50th, of tile 1x1x256, runs as one row, so a device
  that holds 64 makes the same 50.
- A kernel's variants are lowered at their first need, where Metal compiles a state whole when it is
  made: the partial-threadgroups variant a ragged grid runs, the emulated-SIMD-group variant a
  threadgroup that is not whole subgroups runs, and the two in one. A dispatch that no
  `prepare_dispatch` call came before (Compute pipeline states, above) waits for that translation
  on the encoding thread, once a content and variant, beside the driver's create it waits for
  already, and meets the variant's refusal there. For the observing kernel the device tests run, a
  grid template over threadgroup memory, one lowering took 0.61 to 0.63 ms on an RX 7900 XTX in a
  release build; a larger kernel's lowering takes longer. A state that declares its threadgroup size
  lowers up to two of them at its creation, which its program may never dispatch.
- On a device whose compiler chooses a kernel's SIMD width between a `minSubgroupSize` below 32 and
  a `maxSubgroupSize` of 32, a kernel that reads across its SIMD group runs pinned to 32 lanes, or
  on emulated SIMD groups where it holds more than 256 instructions and is estimated to hold more
  than 36 32-bit words at once, or where it is a kernel of 8x8 matrix products (docs/API.md). The
  first of the two rules does not weigh the kind or the number of the SIMD-group operations, so it
  does not always take the faster form. Measured on one card, an Iris Xe of RPL-P (ANV, Mesa
  26.2.6), with 565 authored kernels run in both forms: of the 176 the rule emulates, 71 are slower
  than pinned (1.8 times the GPU time on the mean, 11.6 times for the worst, a small kernel of many
  `simd_max` calls), and of the 389 it pins, 103 are slower than emulated (1.14 times on the mean,
  1.45 times or less but for one of 32 `simd_prefix_exclusive_sum` calls, 4.8 times). The bounds of
  the second rule (2 memory operations and 128 instructions for each product) were measured on that
  card alone, the Iris Xe; every other card whose compiler chooses the width is unaudited. There 307
  cases, each a kernel at a threadgroup size, ran in both forms in a build whose first bound was 3,
  where one case the rule took was level; the 95 the rule takes at a bound of 2 are 1.11 to 4.6
  times as fast emulated. That figure is computed from that run's rows: a build with the bound of 2
  was run for its choices and its answers, and not timed. The rule leaves faster forms untaken, up
  to 4.8 times for a kernel of products with three memory operations for each, 1.6 to 1.8 times for
  products in a branch some SIMD groups skip, 2.7 times for one product beside one SIMD shuffle. On
  a device with less than 48 KiB of shared memory (the UHD Graphics 630 under Intel's Windows driver
  has 32) the second rule takes no kernel, and small kernels of products run pinned; their emulated
  form was not measured there.
- A draw or dispatch waits on the encoding thread for each translation made at encode, where Metal
  compiled the state whole at its creation: a kernel's variant that neither the state's creation nor
  a `prepare_dispatch` call lowered first; a compute state's content for
  a dispatch's buffers bound at a multiple of 4 below their alignment, or for its textures written
  through their storage alias; a render state's content for a draw's buffers bound so, or for its
  textures written through their storage alias; and a render state's content for a pass it does not
  render into as made (a colour attachment the pass lacks, or a fetched colour in a 2D array); a
  compute or render state's content for the 4:2:2 textures, those held in two planes, those of
  `BGR10_XR_sRGB` or the padded 10-bit planes a dispatch or draw reaches; a compute or render
  state's second content, for a texture whose codes need a map (Known gaps of textures); and a render content's twin for a
  viewport or a vertex stride. Each is made once and kept in the device's map of contents, so a
  reuse makes nothing; a content the map forgot is made again where its state does not keep it. Each
  state keeps the last two contents it took for its passes, draws or dispatches (a 4:2:2 texture
  alive and none, say), so taking one of them again neither keys the descriptor nor looks the map
  up, and the map's bound decides only for a third. A render state's content for a pass keeps the
  last two contents it took for its draws the same way, so a render state keeps up to six contents
  alive beside its own while it lives (two for its passes, each with two for its draws), and a
  compute state up to two; and either its second content for extended-range textures, once made.
  `Metrics::content_lookups_at_encode` counts the lookups of the map at encode.
  `Metrics::translations_at_encode` counts these makes, made or refused,
  `translation_at_encode_nanos` sums their time and `translation_at_encode_max_nanos` holds the
  longest one. Only the first kind has a pre-pass that moves it off the encoding thread.
- On Intel's Windows driver (101.2145) for the UHD 630, the driver's compile of a tiling kernel's
  `VkPipeline`, the state's main one, took medians of 6,680 to 6,853 µs for the harness's
  `create_state` kernel, in three processes of 40 compiles each with no driver cache hit. The
  workgroup accounts for 1.1 to 1.3 ms of it: the runtime makes the pipeline at 256 threads, the
  tile it runs every grid of such a kernel in, against a pipeline at the dispatch's threadgroup,
  here one thread. The decode of the pushed tile accounts for 0.4 to 0.55 ms, and the module's
  device addresses, against storage-buffer descriptors, for 0.37 to 0.47 ms. The runtime's pipeline
  layout and its pipeline cache cost nothing measurable there. The cost is paid once per driver
  cache: the driver keeps compiled pipelines across processes, and the same modules compiled again
  in a new process took 45 to 48 µs.
- A kernel that reads anything the encoder does not supply yet, an intersection-function table, or a
  sampler or texture state the translator would take from the bound object rather than from its
  resource ID, is refused (`Gap::KernelInput`, whose `KernelInputKind` names what the runtime found:
  `Slot` for an intersection-function table).
- A kernel of OpenCL mode (`open_cl_mode_enabled`) reads a 1D image (`image1d_t` or
  `image1d_array_t`) as the 2D texture of height 1, or the 2D array texture of that height, that
  Apple's OpenCL binds for it. A dispatch with a 1D or 1D array texture bound at any of its texture
  slots, which Apple's OpenCL never binds, is `Gap::OpenClLineTexture`: no reading of it is
  documented Metal, and Macs answer differently (a Radeon Pro 5300M, macOS 26.7.1, reads the 1D
  texture's texels, an Intel UHD Graphics 630 layer 0 of an array, an M3 Max texel 0 at every
  coordinate). Test: `tests::opencl_lines`.
- A visible-function table's words take a Shared block of their own, 64 KiB at the least, for a
  table of any size.
- On a device whose Shared type is not host-coherent, the entries of a table a command buffer reaches
  only through its resource ID are flushed where the consumer made the table in a block it names
  (`new_visible_function_table_in`) and declares that block (`CommandBuffer::declare_read_block`). A
  table in a block of its own is flushed only where the command buffer also binds it (Shared
  memory's coherence).
- A state whose kernel the consumer compiled (`StageSource::Compiled`), and a render state's stage
  the consumer compiled, holds no linked functions and answers no handle (`function_handle` is
  `None` for every function), so its tables hold only null entries.
- A stage-in region the GPU reads, `set_stage_in_region_with_indirect_buffer`
  (`setStageInRegionWithIndirectBuffer:indirectBufferOffset:`), is refused as `Gap::StageIn` of
  `StageInKind::IndirectRegion`.
  A kernel that encodes plain or indexed triangle draws or plain or indexed patch draws into an
  indirect command buffer is built (Indirect command buffers, below); one that encodes anything else the translator
  refuses
  (`Unsupported{GpuEncodedIndirectCommands, NotImplemented}`).
- A threadgroup that is not whole SIMD groups of a kernel whose SIMD groups run one per subgroup
  of 32 is refused (`Gap::PartialSimdgroups`) where the kernel has no emulated-SIMD-group module:
  for a kernel the consumer compiled (`StageSource::Compiled`), and where the translator refuses
  the emulated variant. Any other failure of a variant's lowering, this one's or the
  partial-threadgroups one's, is reported as itself (`Error::Translation`, or `Gap::KernelInput`
  for an input the compute encoder does not supply). The emulated module's scratch counts in the
  dispatch's threadgroup memory (`Limit::ThreadgroupMemory`).
- `dispatch_threads` with a grid that is not a whole number of threadgroups on some axis is
  refused (`Gap::PartialThreadgroups`) at a threadgroup that is not whole subgroups of a kernel
  that runs only whole subgroups where the translator refuses its partial-threadgroups variant on
  emulated SIMD groups (site `SimdGroups`), and for a kernel that observes its threadgroup
  partition and whose partial-threadgroups variant the translator refuses, the site naming why:
  the vote word below (`VoteWord`), a structure of the kernel's the variant does not take
  (`Structure`, its `PartialThreadgroupsCause`: compute derivatives or a tile function), or another
  refusal of the variant's (`Translator`).
  The cache directory keeps the site with the refusal. It refuses the variant of a kernel whose
  barriers in a
  loop need a vote word that does not fit beside its threadgroup memory in
  `maxComputeSharedMemorySize`, which `Device::max_threadgroup_memory_length` leaves room for: a
  kernel that takes more threadgroup memory than that answer, as one built for a Mac's 32,768
  bytes does on a device of 32,768, keeps this refusal for its ragged grids. The answer does not
  count an emulated SIMD group's scratch, whose bytes vary by kernel, so a kernel at the answer
  whose SIMD groups are emulated can still pass the device's limit (`Limit::ThreadgroupMemory`).
- A kernel on emulated SIMD groups whose static threadgroup memory leaves no room for one SIMD
  group's scratch exchanges through words of that memory, which each thread saves before the
  exchange and restores after it: four workgroup barriers more an exchange than beside a scratch,
  and a load and a store more for each word a lane publishes. Of the committed profiles only
  lavapipe's and the floor's reach it in a kernel's main module, and MoltenVK's in its
  emulated-SIMD-group variant. The memory must
  hold the exchange of the device's most threads in a workgroup, and the kernel take no threadgroup
  argument and no imageblock; any other such kernel is refused (`ThreadgroupMemorySize`). Test:
  `tests::deep_threadgroups`.
- A kernel that observes its threadgroup partition makes a `VkPipeline` per threadgroup size it
  is dispatched at: the state's main pipeline at the descriptor's
  `requiredThreadsPerThreadgroup` where the kernel takes no threadgroup memory length from the
  encoder, and otherwise at a `prepare_dispatch` call or its first dispatch at that size.
- A kernel that observes its threadgroup partition runs in workgroups of its own threadgroup
  size, never in tiles. On Intel's Windows driver (101.2145) for the UHD 630, a kernel that
  touches a buffer per thread through its device address runs slower in narrow square workgroups
  than in tiles or in wide workgroups. Over a 2048x2048 grid of `RGBA16Float` texels, a kernel
  reading one texel and storing 16 bytes per thread took 7,775 µs in 16x16 workgroups, against
  3,721 µs in tiles and 3,735 µs in 128x2 workgroups; one reading 16 bytes and writing one texel
  took 6,554 µs, against 4,634 and 4,735 µs. That driver does not offer the bound form (Bound kernel
  buffers).
- A kernel that does not observe its threadgroup partition and is not image-only runs every grid,
  one more than one deep and one a single line alike, in the tiles its regions carry, not in
  workgroups of the threadgroup size the dispatch gives: its position comes from the pushed tile
  in all three dimensions and is tested against the grid in all three. On an RX 550 (RADV, Mesa
  26.2.6), with buffers reached by address, a pipeline that held its tile as a constant took 0.83
  to 0.92 of the pushed tiles' GPU time over three grids more than one deep, and workgroups of the
  kernel's own 256x1 threadgroup 0.90 over a line of 2^20 threads.
- A dispatch of a size other than the descriptor's `requiredThreadsPerThreadgroup`, which Metal's
  validation stops, runs at the size it gives.
- A kernel past the stage bound is made only from its helper's compile (Kernels past the stage
  bound, above). On a device with no cache directory, or whose driver writes no pipeline cache
  header (lavapipe in Mesa 26.2.4), on a driver that answers compile-required for its helper's
  cache data, and where the helper passed the consumer's cap, or its time in two device lives, it
  is refused (`Gap::StageSize`) where Metal makes it. A dispatch of it waits for the consumer's
  helper, where Metal compiles in the program's process. A kernel whose helper passed the
  consumer's time in one device life is asked of the helper once more by the next device, which
  waits up to that time again, and is refused in every life once that helper passes it too.
- On a host whose Vulkan driver is ANV, Mesa's Intel driver, a guest's kernels of entry weight
  186,065 to 424,132 are refused (`Gap::StageSize`) where Metal makes them: their helper's compile
  passes the consumer's 3 GiB cap. On the Iris Xe of RPL-P under the packaged Mesa 26.2.6, the cold
  launch of a 3D modelling program made 2 of its 8 heavy kernels (entry weights 121,523 and
  128,372, helper peaks 2,620 and 2,763 MiB) and refused 6 (186,065 to 424,132, helper peaks 3,091
  to 3,334 MiB). Each refused make returns its error to the guest's Metal call: the synchronous form
  answers nil with the error, the asynchronous forms call their handler with it. A program that
  waits for a kernel with no exit for a failed make waits forever: that program showed its first
  sample line 143 s after launch and never advanced, with no error shown, while the guest stayed
  usable. Under an 8 GiB cap, the helpers of the two heaviest (355,578 and 424,132) passed 8 GiB 34
  s and 51 s into their compiles. A Mesa 26.2.6 build that adds count prints and a heap census let
  the lighter one run on: it was past 18 GiB resident and unfinished at 840 s. The stock driver's
  time past 8 GiB is not measured. Both costs are in Mesa's Intel compiler and grow with the product
  of two of the kernel's sizes (source lines of Mesa 26.3.1). Its liveness analysis gives every
  block six bitsets over all virtual registers (`src/intel/compiler/brw/brw_analysis_liveness.cpp`,
  lines 240-247): 4,972 MiB for the heavier kernel's first dead-code pass and 9,549 MiB for its
  next. Its register allocator's interference graph holds a bit for each pair of nodes and doubles
  its node capacity once spill nodes pass it (`src/util/register_allocate.c`, lines 504-508 and
  633-639): 3,124 MiB for the lighter kernel's 228,938 nodes, then 12,498 MiB.
- A loop asks the driver nothing about unrolling unless its AIR does (`#pragma unroll`,
  `#pragma nounroll`) or the translator wrote the loop itself (`DontUnroll`), so the driver's
  choice decides, and it can differ from Metal's compiler's. RADV (Mesa 26.2.6) unrolls a
  128-iteration loop of one 16-byte device read fully. On an RX 7900 XTX, with neighbouring
  threads 976 bytes apart in a 64 KiB table, that loop took 207 to 209 µs unrolled against 105 to
  113 µs rolled; over 16 KiB and 256 KiB tables the unrolled loop was 7 to 17% faster.
- A `half` `fma` on a device with `shaderFloat16` is the device's 16-bit `Fma`
  (`PrecisionNote::NativeFma`), whichever 16-bit float controls the device offers. Vulkan
  gives `Fma` the precision of a multiply followed by an add, each rounded, where Metal's rounds
  once. KosmicKrisp (Mesa 26.3.1, an M3 Max) splits it into the two in a kernel without fast math:
  of 15,253,137 triples of finite `half`s 1,442,024 answers differ from Metal's, none in a kernel of
  fast math. An RTX 2080, a Radeon 780M, an RX 7900 XTX and an Iris Xe round every one once, and
  each step of a chain of 1,024 (driver 620.85.02 on the RTX 2080, Mesa 26.3.2 on the Radeons, Mesa
  26.2.6 on the Iris Xe). Elsewhere a `half` `fma` is the device's `float` `Fma` on the operands,
  rounded to `half`, within one `half` ulp.
- A compute or render pipeline state answers no `gpuResourceID`
  (`MTLComputePipelineState.gpuResourceID`, `MTLRenderPipelineState.gpuResourceID`): neither type
  has the call, so the runtime gives no word for a program to write into an argument buffer's
  `compute_pipeline_state` or `render_pipeline_state` member, and the consumer answers the
  property itself. A function that reads such a member is refused at its state's making
  (`Error::Translation`): the only use of the member the translator admits is an indirect
  command's pipeline setter, which is `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`
  (`tests::engine_indirect_commands`).
- A kernel keeps the reconvergence mode (`MaximallyReconvergesKHR`, where the device lists
  `shaderMaximalReconvergence`) when one of its SIMD-group operations stands in a block the
  translator does not prove uniform for the threadgroup, as in a loop whose trip count is a count
  read from a buffer at run time less a per-thread offset. AMD's open Linux driver (AMDVLK
  2025.Q2.1, LLPC) on a Radeon 780M runs such kernels slower with the mode than the same modules
  without it. Mesa's RADV (26.2.6) on the same chip runs the session below in the same compute time
  with the mode on such kernels alone as with it on every kernel (21.05 s against 21.03 s and
  21.06 s to frame 349). In one recorded session on that card, five kernels of that shape keep the
  mode. Under AMDVLK the play's compute GPU time to frame 349 was 59.22 s, 5.8% above the 55.98 s of
  the same play with the mode removed from every kernel, a measurement and not a form the runtime
  has. In one span of that play, where the five took 4.40 s timed per dispatch with the same five
  modules, compute was 11.67 s against 9.03 s without the mode. Test: the translator's
  `tests::engine_reconvergence_together::a_shuffle_outside_uniform_control_flow_keeps_the_mode`.
- AMD's open Linux driver (AMDVLK 2025.Q2.1, LLPC) on a Radeon 780M may compile a kernel whose
  thread-local array of 256 or 512 bytes is indexed at run time with that array in scratch memory,
  where Mesa's RADV (26.2.6) on the same chip keeps it in registers. In one recorded session on
  that card, one kernel's module came to 148 VGPRs, 528 bytes of scratch and 512 scratch
  instructions under AMDVLK, against 224 VGPRs and no scratch under RADV. Per dispatch, the kernel's
  states that AMDVLK compiled with scratch ran 2 to 9 times as long as under RADV, and those it
  compiled without scratch ran at 0.86 to 0.93 times. The array's storage class does not change it:
  the same modules with every such array a `Function` variable instead of a `Private` one compiled
  to the same registers and scratch. Neither the array's size nor the module's register count
  separates the modules AMDVLK spills from those it does not: a module holding the same 512-byte
  array, all eight of its access chains indexed at run time, compiled to 174 VGPRs and no scratch.

## Render pipeline states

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
  its commands run in an execution of an indirect command buffer (Indirect command buffers,
  below). The runtime makes no tile render state, so it has no tile getters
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
  the shader (Indirect command buffers, below). A direct draw normally uses fixed-function
  vertex input, with the vertex descriptor's formats, offsets, strides and steps in the
  `VkPipeline`'s vertex input state. The shader fetches an attribute that needs a different
  layout from the buffer's device address. Of Metal's vertex descriptor:
  - formats: each maps to the Vulkan format of its layout and conversion, taken where the
    device's format query reports `VERTEX_BUFFER` for it: an 8- or 16-bit integer format read
    into a `float` attribute in its `USCALED` or `SSCALED` form, an unnormalized signed-integer
    format into an attribute declared `int`, `UChar4Normalized_BGRA` as `B8G8R8A8_UNORM`, the
    10:10:10:2 formats as `A2B10G10R10`, `FloatRG11B10` as `B10G11R11_UFLOAT_PACK32`. The
    validation crate's device profiles of RADV, ANV, NVIDIA and lavapipe report the bit for
    every one of them but `FloatRGB9E5`, which only lavapipe's reports;
  - steps: per vertex, and per instance at rate 1, map to the vertex and instance input rates,
    and per instance at a rate above 1 to the instance input rate with the rate as its divisor
    where the device has the step rates (Floor, Step rates): Vulkan fetches element
    `firstInstance + (instanceIndex - firstInstance) / divisor`, counting from the draw's base
    instance as Metal does (the conformance case `vertex-step-rate-instances`); in fixed function
    the constant step is a vertex-rate binding of stride 0, with no divisor:
    Vulkan reads a vertex-rate attribute at `vertexIndex * stride` past the bound offset, so every
    vertex and instance reads the layout's first element, and no rule but the portability
    subset's bounds a binding's stride from below;
  - where the device lacks the scaled vertex format, the shader reads the attribute's own
    bytes and converts each signed or unsigned component to `float` exactly, then narrows it
    for a `half` input;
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
    stride the draw pushes, as a state made for indirect command buffers does (Indirect command
    buffers): Metal reads the bytes such a stride reaches (`vertex-stride-*-misaligned`: strides
    1, 2 and 6 of a `uint`), and at `MTLAttributeStrideStatic` the element at the bind offset and
    zeros past it (`vertex-stride-*-static`). The first such draw of a content makes its twin at
    encode; every other draw takes none and pays nothing. A bind offset that is not a multiple of a
    component's size, which Vulkan's vertex input does not fetch at either and on which Metal's
    documents are silent, is rounded down to one, as an M3 Max rounds it for each attribute
    (`vertex-offset-misaligned`: components of 4, 2 and 1 bytes at a stride of 4); a layout of
    several component sizes is rounded to its largest, and a fetch in the shader reads the bytes
    at the offset itself.
- The translator refuses these at creation, with `Error::Translation` naming what it needs. The
  first three are limits of the device's vertex input, so a state made for indirect command
  buffers (`supportIndirectCommandBuffers`), which fetches every attribute in the shader, is
  refused for none of them:
  - a per-instance step rate above 1 on a device without the step rates, or past its
    `maxVertexAttribDivisor` (`VertexStepRate`, naming `vertexAttributeInstanceRateDivisor` or
    the limit): Vulkan divides the instance index only with that feature and a rate within that
    limit;
  - a format the device's query does not report for `VERTEX_BUFFER`, except the scaled forms
    above (`Format`, with the format), and `FloatRGB9E5` on every device (`FormatCause::SharedExponentVertex`, not implemented:
    of those profiles only lavapipe's reports the format, and its fetch answers 0 for the fourth
    component, where Metal and Vulkan give 1);
  - more fixed-function attributes or layouts than `maxVertexInputAttributes` or
    `maxVertexInputBindings`, or a fixed-function attribute ending past a nonzero static
    stride when strides are dynamic state (`VertexInputLayout`);
  - the per-patch and per-patch-control-point steps for a vertex function that is not
    post-tessellation (`Tessellation`).
- The triangle class's `VkPipeline` is a main pipeline of the state, made through the device's
  pipeline cache by its `finish_pipeline` call or by the first draw that needs it before then
  (Compute pipeline states, `finish_pipeline`), and so is the line or the point class's where the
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
  clip mode alone, and a triangle's edges under `Lines` are drawn by Bresenham's rule as lines are.
  A triangle's vertices under `Points` are drawn one pixel wide, as Metal draws them: a vertex
  function that writes a `[[point_size]]` has a module for draws of points and one for every other
  draw, whose `PointSize` is 1 (`SpecKey::PointClass`, `SpecKey::PolygonPoints`).
  A draw of lines or triangles for the last provoking vertex takes a `VkPipeline` made for that
  vertex, in the same way, where the state's fragment function reads a flat input or
  `[[barycentric_coord]]`; any other state draws through one `VkPipeline` under both modes, and
  one made for the first vertex is created as on a device without the mode.
- How each `VkPipeline` is made is one query's choice (Floor, Pipeline libraries). On a device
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
  it. Words twins (Textures) and the no inputs form (Render encoders) take the same form with
  libraries of their own. Elsewhere each `VkPipeline` is made whole, with its own compile of every
  stage.
- A point is as wide as the `PointSize` the vertex module writes: the function's `[[point_size]]`,
  stored as Metal's largest point, 511 pixels, where it is past it, which the device draws through
  `largePoints` (Floor) and clamps to its `pointSizeRange` (`PrecisionNote::DevicePointSize` where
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
  viewport), as Metal states no rule for it (docs/API.md, section 10).
- A line 1 pixel wide is drawn by Bresenham's rule, which is Metal's: the pixels whose diamond the
  line exits (`bresenhamLines`, Floor); one of another width by the same mode's rule for it (Render
  encoders: the line width). The line class's `VkPipeline`, and that of a mesh function that emits
  lines, chains `VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT`, except for a state that enables alpha to
  coverage or alpha to one, which Vulkan's Bresenham mode does not take: its lines are drawn by the
  device's default rule, the rectangle of the line's width on a device whose `strictLines` is set.
  A draw of lines, of triangles under the `Lines` fill mode, or of a mesh function that emits lines,
  carries `PrecisionNote::DeviceLineRasterization` (`RenderCommandEncoder::LINE_NOTE`; docs/API.md,
  section 10).
- A post-tessellation vertex function's state draws its patches through the device's tessellator
  (`tessellationShader`, Floor). Its one `VkPipeline` is the patch class's, its main pipeline:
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
  A layout whose stride is set per bind is fetched at the low 32 bits of the stride its bind set,
  which a patch draw pushes.

### Known gaps of render pipeline states

- A render pipeline state can name `R10Unorm_PACKED` or `RG10Unorm_PACKED` as a colour
  output, with or without blending. The state can be made ahead of any texture. The runtime
  cannot render into or sample either packed code stream. It refuses a memoryless texture of
  either as `Gap::TextureFormat` of `TextureFormatCause::Word`. No pass attaches either, so a
  draw of the state is `DrawKind::AttachmentFormats` in every pass that attaches a texture at
  that colour, one of `R16Float` or `RG16Float` included.
- A render pipeline whose vertex or fragment stage weighs more than 99,109, the render stages'
  bound (Kernels past the stage bound), is refused (`Gap::StageSize`, `StageGap::RenderStage`)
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
  `VUID-VkGraphicsPipelineCreateInfo-renderPass-06589`), a `rasterSampleCount` that is not a
  power of two from 1 to 64 (`SampleCount`: Vulkan's rasterization takes one of its sample
  count bits), vertex amplification, a post-tessellation vertex function's per-instance factor
  step function or enabled factor scale in a state made for indirect command buffers
  (`Tessellation`: no command carries an instance stride or a scale; a descriptor's tessellation
  state with any other vertex function is ignored, as Metal ignores it),
  stages the translator synthesizes beside the functions' and a tessellation's, a specialization
  other than the sample and
  amplification counts, dynamic state beyond what a draw sets (Vulkan 1.3's, and the vertex binding
  stride where a layout's stride is set per bind), a feature or extension device creation does not enable, and a function
  that reads what a draw does not supply (`DrawInput`, its `DrawInputCause` naming what: an intersection function table, a visible function table at an object or mesh
  function's index or in a state made for indirect command buffers (no command binds one), a pointer or handle translation table,
  a parameter block past the push range, a push field or bind-time fact the encoder does not
  fill). Of the replay streams' contents that translate, every one
  reads only its slots' addresses, resource IDs and constexpr sampler indices. The
  `completionHandler:` forms are not built.
- A post-tessellation vertex function's state of a control-point index type with a per-instance
  factor step function or an enabled factor scale is refused at creation on every device, an
  `Error::Translation` naming `Tessellation` of `IndexedPatchFactors`: the control stage's 24 push
  bytes hold the addresses of the factors, the patch indices and the control-point indices, and
  leave no room for the instance stride or the scale. Metal draws both.
- A fragment function with imageblock data, an input or an output declared `[[imageblock_data]]`, is
  refused at creation on every device, an `Error::Translation` naming `Imageblocks`
  (`NotImplemented`): the translator has no form for it.
- On a device that does not list `VK_EXT_shader_stencil_export`, a fragment function's `[[stencil]]`
  output is drawn by bits (`RuntimeFact::StencilBitDraws`). Each draw through its state is drawn
  once under the stencil reference 0, then once for each bit of the low 8 of the write masks of the
  faces whose operations replace, each keeping only the fragments whose output holds that bit
  (`PushField::StencilBit`), under the reference 255, that bit's write mask, `Replace` kept and
  every other operation `Keep`, and no depth write; where the state writes the depth under a compare
  other than `Always` and `Never`, the first draw writes none and a last draw writes it. That is up
  to 10 draws where Metal draws once (`Metrics::stencil_bit_draws`), and a draw whose state replaces
  no bit, or tests no stencil, is drawn once. A blit's copy of bytes into a multisample texture's
  stencil takes the same form there: its draw is drawn 9 times, once under the reference 0 and the
  whole write mask, which clears the region's samples, then once for each of the 8 bits, keeping
  the samples whose unit holds it (`Metrics::stencil_bit_draws` counts the 8 beyond the first);
  each sample is one fragment, so the copy stores Metal's values. Two fragments of one draw on one
  sample store the OR of their outputs where Metal stores the later one, and under a depth test that writes, each
  fragment's stencil operation is chosen against the depth from before the draw: the static note
  `PrecisionNote::StencilOutputOverlap` on the fragment stage of every such function. Refused at
  creation there, an `Error::Translation` naming `StencilExport`: a function that also writes a
  colour or memory, one whose returns cannot discard, a mesh pipeline, and a state made for indirect
  command buffers. Refused at a draw, `Gap::Draw` of `DrawKind::StencilOutput`: a stencil compare
  other than `Always` and `Never` on a face, whose answer the output decides. A `Boolean` or
  `Counting` visibility result counts one of the draws alone, which passes the samples Metal's one
  draw passes: the last, which writes the depth, where there is one, else the first. Its query ends
  after the first draw, or, where the last is counted while a query counts, before the first, the
  last beginning a new one, inside the one rendering; each such end and begin is counted in
  `Metrics::visibility_queries_split`, and costs a query, 8 bytes of the ring and, for its mode, a
  summed result (a record, and its pass's sum dispatch and barrier after the rendering), where
  Metal counts in one draw. A draw whose counted last draw is its mode's first ends nothing. A
  colour beside the output can be built under this form when a guest needs it: every draw through the one pipeline, the colour written the same each time, with blending off
  on every attachment, the logic operation off and no colour input. Metal's feature set tables give
  stencil feedback to the Apple5 family and later and to Metal 3 and Metal 4. NVIDIA's 615 and 620
  drivers on the RTX 2080, RTX 3090 and RTX 5080 Laptop list none (`vulkaninfo`); RADV on the RX
  7900 XTX, the 780Ms and the RX 550, ANV on the Iris Xe, lavapipe, KosmicKrisp and the UHD 630's
  Windows driver list it. A WebGL 2 page reaches it: a browser's GL-on-Metal layer copies stencil
  for `blitFramebuffer` with `STENCIL_BUFFER_BIT` by a draw whose fragment function writes
  `[[stencil]]`, on a Metal device that it does not take for an Intel or NVIDIA GPU.
- On a device without `shaderQuadControl` (Quad control, under Floor), a fragment function with
  group operations over other lanes is refused at creation (`SubgroupOperations`). Of the venues
  run, KosmicKrisp on the M3 Max and the UHD 630's Windows driver lack the feature.
- On a device without `shaderResourceMinLod` (Min-LOD clamps, under Floor), a function that samples
  with a `min_lod_clamp` other than 0 is refused at creation (`MinLodClamp`). Of the venues run,
  the UHD 630's Windows driver alone lacks it.
- On a device without `alphaToOne` (Alpha to one, under Floor), a render pipeline whose descriptor
  sets `alphaToOneEnabled` is refused at creation (`AlphaToOne`), except at the colour 0 formats
  whose fragment function writes the alpha itself: Metal has no query for it. AMD's own drivers
  lack it on a Radeon: its open Linux driver (AMDVLK 2025.Q2.1) on the Radeon 780M, and its Windows
  driver by a user's report.
- On a device without `dualSrcBlend` (Chosen by a query, under Floor), a render pipeline that needs
  a fragment's second output is refused at creation, an `Error::Translation` naming
  `DualSourceBlending` and `dualSrcBlend`: a fragment function with a second output for colour
  attachment 0 (`[[color(0), index(1)]]`), whatever its blend; a blend of a `Source1` factor; a
  blend into `ARGB8Unorm` whose factors its rotated image gives only from a second output, straight
  and premultiplied source-over among them. A blend into `BGR10_XR` or `BGRA10_XR` that
  would read a factor from an output the translator adds runs in the fragment function there
  instead (Known gaps of textures). Metal has no query for dual-source
  blending. Every device the project runs on or holds a profile of reports the feature
  (`crates/metal2vulkan-validation/profiles`).
- On a device without `fragmentShaderBarycentric` (Barycentrics, under Floor), a fragment function
  that reads `[[barycentric_coord]]` is refused at creation (`Barycentrics`). Of the venues run,
  lavapipe, ANV on the Iris Xe, RADV on the RX 550, the UHD 630's Windows driver and KosmicKrisp on
  the M3 Max lack it.
- On a device without `fragmentShaderPixelInterlock` (Pixel interlock, under Floor), a fragment
  function's raster order group on memory it reads and writes is refused at creation
  (`RasterOrderGroups`). Of the venues run, KosmicKrisp on the M3 Max and RADV on the RX 550 lack
  it.
- A fragment function that reads `[[sample_mask, post_depth_coverage]]`, the coverage after the
  early depth and stencil tests, is refused at creation on every device, an `Error::Translation`
  naming `PostDepthCoverage` (`NotImplemented`). Vulkan's one form for it is
  `VK_EXT_post_depth_coverage`, which the floor does not enable, and the translator keeps no
  lowering for it.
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
- On a device without graphics pipeline libraries (Pipeline libraries, under Floor), a render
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
  (Pipeline libraries, under Floor). There a `VkPipeline` linked from graphics pipeline libraries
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
  render content's record (The cache directory), so it decodes and specializes no function: on
  lavapipe, a recorded session's warm render state creation is 31 to 44% faster with the records
  than without them.
- Mesh render pipeline states are made and drawn. `Device::new_mesh_render_pipeline_state`
  (`newRenderPipelineStateWithMeshDescriptor:`) makes the state and its one `VkPipeline`, and the
  state answers its thread and grid maxima. The render encoder binds the object and mesh functions'
  tables (`set_object_*`, `set_mesh_*`) and draws `drawMeshThreadgroups:`, `drawMeshThreads:` and
  `drawMeshThreadgroupsWithIndirectBuffer:` (of a state without an object function, below); a draw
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
  indirect mesh draw of a state with an object function is refused at the draw (`Gap::Draw` of
  `DrawKind::IndirectObjectGrid`), where Metal draws it: its object grid is the GPU's, and one past
  the device's task limits runs in pieces whose number only the counts decide, which the runtime
  never reads on the host and no command inside the pass can write. An indirect draw of a state
  without an object function is drawn through the launcher. Each recorded draw is counted by its
  form (`Metrics::mesh_draws_launched`, `Metrics::mesh_object_grids_whole`,
  `Metrics::mesh_object_grids_in_pieces`). No guest has met any of these refusals: no replay stream
  or live session has used a mesh
  state. Each creation compiles its content: the translator gives no key of a mesh descriptor before
  its compile, so neither the device's map of contents nor the cache directory holds one, and a
  guest that makes one state many times compiles it each time. An object or mesh function with a
  `[[threadgroup(n)]]` argument is refused at the creation (`Gap::RenderPipeline`), as
  `setObjectThreadgroupMemoryLength:atIndex:` and its mesh form are not built; they are built when
  the first replay stream, consumer walk or guest makes a mesh state whose object or mesh function
  declares one. Each stage's thread maximum is Metal's (the descriptor's required size, else its
  maximum, else the function's, else 1024), capped by the stage's Vulkan limit
  (`maxTaskWorkGroupInvocations` and `maxTaskWorkGroupSize[0]`, or the mesh stage's), so a device
  whose limit is below Metal's answers less than an M3 Max. The conformance suite's 44 cases of mesh
  pipelines, recorded on an Apple M3 Max under macOS 27.0.1, are compared on lavapipe (Mesa 26.2.4),
  the RTX 5080 Laptop (NVIDIA 615.71.09), the RTX 3090 (NVIDIA 620.70.06), and the Radeon 780M and
  the RX 7900 XTX (RADV, Mesa 26.2.6). On each of them, 9 match Metal exactly, 5 match with their
  precision notes announced, 29 are refused as the conformance ledger lists, and
  `mesh-barrier-readers` differs: behind its four barriers with the fragment stage in their after
  stages, the reader draw sees the fragment writer's words, as the header orders, where the M3's
  reader did not; Metal's feature set tables (note 3) do not support such a barrier on Apple3
  through Apple11 GPUs, so that recording is outside what Metal documents. An object grid past the
  task total, drawn in pieces, is drawn by a device test of 4,194,305 object threadgroups on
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
  them with Metal's, but for the case whose object function declares threadgroup memory, which
  qualifies on Metal alone (its `mesh_threadgroup_memory` requirement).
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
  (Features, under Floor): each read and write of the array carries `VolatileTexel`, and no variable
  is decorated `Volatile`. A mobile GPU's driver was reported to fault in pipeline creation for
  kernels whose module decorates such an array `Volatile`; the Vulkan form is expected to avoid the
  fault; not verified, we have no such GPU and the contributor's run was on another. Two kinds of
  function keep the `GLSL450` model, and with it the decoration, on every device: a fragment
  function in an interlock (a raster order group), whose every shared access the Vulkan model makes
  available and visible at `Device` scope where `GLSL450` decorates its resources `Coherent`, and an
  object or mesh function, whose payload words the Vulkan model makes `Workgroup` atomics. Neither
  form change is measured, so on such a driver those functions may still meet the fault.

## Render encoders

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
    inside the rendering, or by the order the read has of itself (Attachment reads), and one that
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
    is not indexed, its vertices' in the buffers its vertex descriptor steps once a vertex and every
    other buffer it bound whole. Any other command counts every buffer the segment names as read
    whole, and as written whole but for a render encoder's draws that write no memory; a texture over
    a buffer or in a heap counts its bytes. Past 128 ranges, one buffer's become the one that spans
    them, and past that no copy goes ahead. A command's ranges are noted as it is encoded, and looked
    up among the 128 only once a copy may go ahead, or 4,096 wait.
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
  3 into a pass of one layer. Device creation enables `shaderOutputLayer` (Floor). Metal's rules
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
  tie is its own, Known gaps of render encoders); an integer channel's is truncated toward zero and
  saturated to the channel's width, NaN 0, as Metal's. A rotated format's clear color, and `A8Unorm`'s held in `R8_UNORM`, go through
  the format's rotation. A clear stencil keeps its low 8 bits.
- A pass that clears the whole of a depth attachment to a value other than 0, where the texture may
  still hold a clear to 0, clears it in a rendering of its own, which draws nothing, and then loads
  it in the one that draws: one barrier more (`Metrics::other_barriers`). Such a texture is a new
  one of one level and one layer, which the runtime zeroed, until the first command buffer with
  such a pass commits, and one a pass of the program's cleared to 0, from then on. RADV (Mesa
  26.3.2) on a Radeon RX 550 (Polaris 12) codes the hierarchical depth of the clearing rendering's
  own draws one way and reads it another in a later rendering that loads it, whose draws then lost
  whole tiles; a rendering that begins after the clear is right. The form is the same on every
  device with the attachment feedback loop; without it the pass is a render pass object, which
  clears as it begins.
- A store action that resolves (`MultisampleResolve`, `StoreAndMultisampleResolve`, and `Unknown`
  where the attachment names a resolve texture) uses Vulkan's own resolve. Except for the
  drawless colour resolve below, the attachment's `VkRenderingAttachmentInfo` names a view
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
  where `supportedDepthResolveModes` has them; a stencil attachment by `Sample0` alone. A depth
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
  buffer ends at the texture's last texel and its rows are padded). A resolve into a texture made
  without `RenderTarget` usage whose image has no attachment usage and that has no resolve image
  is a known gap (`RenderPassKind::ResolveUsage`): a depth or stencil texture, a colour texture of
  another type or of a format the device's optimal image does not render, a texture in place over
  a dma-buf's import, and a view whose format is unavailable for rendering into the resolve
  image. Refused as Metal refuses it: a resolving action with no resolve texture (`Refusal::ResolveTexture`, also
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
  one a GPU write gives as a zero. A negative or NaN depth, which Metal's test compares by its
  magnitude, takes none: no clear, viewport or upload gives one, and Vulkan leaves a depth past
  the viewport's range undefined. In a pass without a depth attachment Vulkan skips the depth
  test, where Metal's documentation states no answer. `set_depth_bias` takes the bias, slope
  scale and clamp as given; a draw of triangles is biased where the bias or the slope scale is not
  zero and a draw of lines never, as Metal biases triangles alone, and the clamp bounds the bias as
  Metal's does (a positive clamp from above, a negative one from below, 0 not at all), under the
  static note `PrecisionNote::DeviceDepthBias`
  (`RenderCommandEncoder::DEPTH_BIAS_NOTE`): the slope measure, and a fixed-point attachment's
  unit, are the device's; Apple states neither. Where a pass
  has both a depth and a stencil attachment they are one texture's same level and slice, a
  format of depth and stencil, rendered through one view: Vulkan's rendering takes one view for
  both (`VUID-VkRenderingInfo-pDepthAttachment-06085`). A pipeline state's depth and stencil
  formats are the pass's, as its color formats are; the format query decides which depth and
  stencil formats a device renders, a texture of `RenderTarget` usage in one it does not is not
  made, and a pipeline state of one is the translator's refusal.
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
  there (Known gaps of render encoders).
- A pass orders itself as a blit's copy does, with two barriers. The first runs it after every
  earlier command, makes their writes visible to it, and moves each attachment whose home layout is
  read-only to the attachment layout; one whose home is general or the attachment layout renders
  there. On a device with unified image layouts every attachment's home is general (Floor: Image
  layouts), so no attachment moves for the pass, and a blit's or copy's image is copied at home with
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
  with no rendering, a pass with no attachment, and more than 12 images since the last barrier. The
  barrier that ends each `VkCommandBuffer` names the images the same way. It is a global one where
  the buffer wrote Shared memory, signals an event, presents, or leaves nothing to name. The Khronos
  validation layer's silence in a recorded play is no proof of these barriers: over a whole play on
  a Radeon 780M (RADV, Mesa 26.3.2), with layer 1.4.363's synchronization checks asked for, a build
  that left out the barrier before every pass drew no message either. The runtime's own tests hold
  them: which images and writes each barrier names, and the values read after it.
- Before a pass, a barrier of images alone has only the pass's fragment and attachment stages wait,
  where nothing its earlier stages do could tell: its vertex work then runs beside the fragments
  of the passes before it. A copy, a dispatch or a pass that needs more waits for those images with
  every stage, in the first barrier before it. The pass waits with every stage where its first draw
  is of a render pipeline state that, in a stage before the fragments, uses a texture, writes memory
  or reads through something other than its slots, where it starts with an execution of indirect
  commands, and where it writes visibility results. A later draw or execution that
  needs it ends the rendering once, for a barrier of every stage, but where a barrier of every stage
  already stands between the passes before and this one, as after a copy; the next pass that starts
  with the same state waits with every stage from its start, for as long as that state lives. The passes that
  waited so from their start are counted by cause (`Metrics::early_passes_vertex_texture` and the
  five after it).
  Without unified image layouts it gains nothing: there the end of each pass moves its images home
  by a barrier that has every stage wait.
  Measured against every stage waiting, in GPU time a frame. On an RX 7900 XTX (RADV, Mesa 26.3.2)
  0.955 and 0.964 ms against 1.076 and 1.077 ms, 10.8% less. On a Radeon 780M (the same driver)
  4.503 ms against 4.637 ms, 2.9% less, each side's 4 runs within 0.2%. On an RTX 2080 (620.85.02)
  and an Iris Xe (Mesa 26.2.6) no change past the runs' spread.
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
  (`Refusal::AttachmentUsage`, Textures), a level or slice past its texture's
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
  encoder sets it, and every width is taken. On a device with `wideLines` (Floor, Chosen by a query)
  lines, a mesh function's among them, and the edges of triangles and patches in fill mode `Lines`
  draw at the width Metal draws (a whole number of sixteenths of a pixel, rounded down, up to 16),
  at most the widest of the device's `lineWidthRange`, and 1 pixel wide where Metal's is below 1; on
  any other they draw 1 pixel wide. What a line's pixels may differ by is its note's
  (`RenderCommandEncoder::LINE_NOTE`; docs/API.md, section 10). A draw of filled triangles or points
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
  a draw it shows in goes through the `VkPipeline` its state has for that vertex (Render pipeline
  states), `VkPipelineRasterizationProvokingVertexStateCreateInfoEXT` in its create info, and any
  other draw is the same under both. `Device::supports_provoking_vertex_mode` answers whether the
  device has the last vertex (Provoking vertex, under Floor); one without it refuses that mode
  (Known gaps of render encoders).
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
  retires. The draw's `numberOfPatchControlPoints` changes nothing: the function's own count is
  what Metal draws. A function that states no count (`[[patch(quad)]]`) and reads
  `patch_control_point<T>::size()` is the translator's refusal (`UnknownIntrinsic`, naming
  `air.get_num_patch_control_points`). A patch draw with a state that is not post-tessellation, or a draw of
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
  (`RenderCommandEncoder::VIEWPORT_NOTE`). The twin folds the first viewport's map, is made and
  held as the depth range twin below (`Metrics::viewport_twins`), and folds that range too where
  the draw needs both. Such a viewport that covers no pixel of Metal's render area, such as one
  whose origin lies far past it, draws nothing, as Metal's, and needs no twin: the draw records a
  viewport of no extent at the area's origin behind an empty scissor.
- A viewport depth range past `[0, 1]` (OpenGL's `[-1, 1]`) is set, as Metal and its API
  validation take it. Metal maps clip space's z through it unclamped into a fragment function's
  `[[position]].z`, a depth attachment stores that, and a `[[depth]]` output, clamped to
  `[0, 1]`, the depth test compares the clamped value, and clip space's `0 <= z <= w` clips
  whatever the range (an Apple M3 Max, macOS 27.0.1: the conformance crate's
  `probes/viewport_depth_past_unit.m`). The runtime enables no `VK_EXT_depth_range_unrestricted`,
  so it records the range cut to `[0, 1]`, which shows nowhere in a draw whose pass has no depth
  attachment and whose fragment function reads no `[[position]]` z or w, since clipping is in
  clip space; such a draw draws through the state's own content, as Metal's. Every other draw
  under the `Clip` depth clip mode draws through the state's depth range twin: its content
  lowered again, its vertex function storing `znear * w + (zfar - znear) * z` as its position's
  z and its clip space's z bounds, `z` and `w - z`, as two clip distances after its own, drawn
  with the viewport at `[0, 1]` and the device's depth clamp (`depthClamp`, Floor). So it clips,
  reads, stores and tests what Metal does, through the device's arithmetic
  (`RenderCommandEncoder::DEPTH_RANGE_NOTE`). The twin folds the first viewport's range: a vertex
  function that writes `[[viewport_array_index]]` draws through it where every viewport set has
  that range. A twin is made by the first draw of its content that needs it, on the encoding
  thread (`Metrics::depth_range_twins`, timed as a make at encode), and is kept in the device's
  map of contents, as any content, and by each state that drew through it. Whether a range is past `[0, 1]`
  is found when the viewports are set, and whether a draw is refused or goes through the twin
  when they, the pipeline state or the depth clip mode are set, so a draw reads one field for
  it.
- `set_viewports` and `set_scissor_rects` are `setViewports:count:` and
  `setScissorRects:count:`, 1 to 16 each, recorded with their count (`vkCmdSetViewportWithCount`,
  `vkCmdSetScissorWithCount`, so no pipeline is made for a count). A vertex function's
  `[[viewport_array_index]]` selects a viewport per primitive: the translator stores it to
  `ViewportIndex` (Floor: `multiViewport`, `shaderOutputViewportIndex`), 0 for an index at or past
  the encoder's count, which a draw pushes, as Metal draws it through viewport 0. A draw of any
  other function draws through viewport 0. Vulkan takes as many scissors as viewports: each
  viewport's is the rectangle of its index, the one rectangle where one is set, and none past
  the rectangles set where several are, each cut to the pixels its viewport covers. The index is
  stored as the function writes it, as a layer index is (Layered rendering, below).
- A draw may read an attachment of its own pass through a texture, as Metal reads a render
  target (Floor, Attachment reads): through the attachment feedback loop where the device has it,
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
  through a copy (Memory blocks and buffers); its home is general. Any other image's home is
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
  with the attachment in that layout; the pass's second barrier moves the whole image home. Until then every draw of the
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
- Through a copy, on a device without the feedback loop where the read is not in place (below),
  and for a surface plane or a texture in
  place over a buffer whose image took no feedback usage, a Direct3D 11 plane's on every device
  (Exported surfaces; Memory blocks and buffers), the draw reads the image's shadow: an image of the same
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
  optional fetch tail), whose index the draw pushes (`PushField::FetchedColor`): in the feedback
  layout, in place through its input attachment or its tile image (below, which use identity
  attachment views directly), or through the image's shadow, copied at the draw's scissor a pixel
  wider each way, as above. Metal orders the read after every
  earlier fragment of the pass at the pixel, with no barrier from the program, so a fetching draw
  after a draw of the pass records a barrier first: through the loop in a pass of
  one sample, and in place through an input attachment, one by-region barrier inside the
  rendering (`memory_barrier`, below); through the loop in a multisampled pass, the
  rendering ends, one global barrier is recorded and it begins again; and through a copy it copies
  what it reads into the shadow again: a pass of N fetching draws records N - 1 such barriers, or
  N - 1 copies, and in place one barrier more where the pass clears it, before the first. Metal
  orders the read before every later fragment of the pass at the pixel too. A fetching draw that
  writes a colour, any colour, needs no barrier for it: its fragment's shader runs before the
  fragment's own colour writes, which Vulkan's rasterization order puts before a later draw's.
  After one that writes none (no colour output, or no channel in any write mask), the next draw
  that writes the colour it read records one barrier first, an execution dependency from the
  fragment shader to the colour attachment output, inside the rendering or around its end as the
  fetching draw's own; an execution of an indirect command buffer, whose commands may each set a
  pipeline, counts as writing every colour. So a texture's read at its fragments' own pixels, in
  place or through the loop, does once a memory barrier follows it. Without the barrier the Radeon
  RX 7900 XTX (Mesa 26.3.2) read the later draw's colour in whole passes. The reading draws count in
  `Metrics::colorless_attachment_reads`. A draw whose
  every fetch reads through a tile image pays none of these. The texture is a 2D
  texture (a 2D multisample one in a multisampled pass) whose first level and slice the pass
  renders, made with an index, of a colour render target's image, read by shaders or not, with a
  storage view or not: a texture of its own image, a surface plane's (Exported surfaces), or a
  texture's linear image in place over a buffer (Memory blocks and buffers). It
  may be a 2D array texture (a multisample one) too, whose first level the pass renders from its
  first slice, one layer or several: each fragment reads the layer it renders, as in Metal.
  Where the read is not in place (below), which takes an array at any slice with the state's own
  content, the draw without the feedback loop copies its scissor of each layer the pass renders, and
  the texture's second
  element holds a 2D array view, which Vulkan reads through an arrayed image alone, so
  `set_render_pipeline_state` binds, for a pass whose fetched attachment is such an array, the
  state's content whose fragment function fetches that colour as an arrayed image at Vulkan's
  `Layer` (`LoweringInputs::arrayed_fetches`): made at the first such set and kept in the device's
  map of contents as any content, and by the state among the last two it took, which a later such
  set takes, as for a pass that lacks the state's colours (below). The state's own content is the
  same as without it.
- On a device without the feedback loop, every pass renders through a render pass object
  (`vkCmdBeginRenderPass2`), with a framebuffer of its views, in place of a dynamic rendering.
  In the own inputs form, the drawing subpass also takes each colour attachment below
  index 4 as an input attachment at the same index. This includes an `RGB10A8_2P_XR10`
  alpha plane below that bound. The translator's `IN_PLACE_COLORS` is 4, Vulkan's minimum
  for both `maxPerStageDescriptorInputAttachments` and `maxDescriptorSetInputAttachments`.
  These attachments use the general layout. The subpass has two by-region self-dependencies, from
  colour attachment writes to input attachment reads and from the fragment shader to the colour
  attachment output, the second with no access. A pass takes this form when each
  attachment below 4 has the input attachment usage and the pass renders it in place.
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
  Every other render pipeline content makes its `VkPipeline`s against both forms of its
  attachment formats and samples, each make of one form's making the other form's of the same
  class and raster state, so `finish_pipeline` makes both forms' main pipelines and no draw makes
  one a draw of the other form would not, and a draw takes the one of its pass's form: one
  `VkPipeline` of each form serves every pass of those formats, as Vulkan's render pass
  compatibility compares the subpass's attachment references by format and samples and ignores
  their layouts, the load and store operations and, of one subpass, the resolves. A depth or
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
  (`floor::Capabilities::tile_image_color_read`, with the feedback loop). The target must be one of the first
  four colours, the fragment shader blends in 32-bit float, and the Vulkan pipeline writes the
  result without fixed-function blending. It may be a 2D array texture, at any slice or several:
  either read is at the fragment's own layer. Without the feedback loop this content has only the
  own inputs form, and a draw in a pass without inputs gets `DrawKind::FetchedAttachment`. A copy
  between draws could lose contributions from earlier fragments of the same draw.
- In place, on a device without the feedback loop: a draw reads a colour attachment at the
  fragment's own pixel through the subpass's input attachment of that colour, with nothing
  copied, where the pass is of the own inputs form (above), the colour is below 4, and the read
  is a fragment function's colour read
  (`[[color(n)]]`) of the attachment's numeric class whose image holds its format itself (or an
  `A8Unorm`'s alpha in red, which the read moves to alpha), an `RGB10A8_2P_XR10` colour
  read with both planes below 4, a colour input or blend destination of either `BGR10_XR`
  format or `BGRA10_XR`,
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
  shared pools of 256 sets and given back as it retires (`Gauges::input_set_pools`, at most 16
  pools kept free). What Metal orders before such a read, draws of the pass before a memory
  barrier or before a colour read, and the clear the rendering began with of a colour it reads, one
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
  a stand-in, or of a colour from 4 on.
- In place through tile images, on a device with the feedback loop whose coherent tile-image
  colour reads the floor takes (`floor::Capabilities::tile_image_color_read`, Attachment reads
  below): every render content's fragment function is the translator's tile-image variant
  (`VariantKey::tile_image_attachments`), and a draw reads a colour attachment at the fragment's
  own pixel (and its sample, in a multisampled pass) through the attachment's tile image
  (`OpColorAttachmentReadEXT`), with no descriptor, no usage and no layout of its image asked,
  where the colour is below 4, the read is a fragment function's colour read (`[[color(n)]]`) of
  the attachment's numeric class whose image holds its format itself (or an `A8Unorm`'s alpha in
  red, or a colour input or blend destination of either `BGR10_XR` format or `BGRA10_XR`,
  decoded by the shader),
  and the pass renders the attachment itself, of one plane, not through a stand-in. The
  read is coherent: in rasterization order after the colour writes of every earlier fragment of
  the pixel, those of its own draw included, as Metal orders it, so no barrier goes before it, the
  rendering does not end, and the read records no `unordered-fetch-within-draw`; a
  color input's records `undefined-fetch-in-helpers` instead (Known gaps of render encoders). Each
  draw that reads so counts in `Metrics::attachment_in_place_reads`. The read tests the word the draw pushes, as the
  input attachment's does, so the draws whose read cannot go in place take the feedback loop with
  the same pipeline. No texture slot reads in place on such a device: a slot that reads an
  attachment of its pass takes the feedback loop, as do a colour from 4 on and an
  `RGB10A8_2P_XR10` alpha plane.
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
- `memory_barrier` after a draw of the encoder that wrote memory ends the rendering, records one
  barrier and begins the rendering again, loading what it stored. After draws that only rendered,
  in a pass that moved an image to the feedback layout, the barrier is owed to the next draw that
  reads an attachment through the loop. A draw whose every such read is at its fragments' own
  pixels (a slot the fragment function reads only at its own pixel, or a colour read; a vertex
  function's read is beyond them, as no barrier inside a rendering reaches the vertex stage,
  VUID-vkCmdPipelineBarrier2-srcStageMask-09556), in a pass
  of one layer and one sample, records one global memory barrier inside the rendering, by region,
  from the colour attachments' writes to the fragment shader's sampled reads
  (`Metrics::in_pass_barriers`, of `Metrics::other_barriers`), which `dynamicRenderingLocalRead`
  allows (Floor, Attachment reads); the rendering does not end. So does a draw whose every such read
  is a colour read in a layered pass of one sample. Its regions are each one pixel of one layer, so
  it orders the pixels the draw reads and no other, and the memory barrier stays owed to a later
  draw that reads beyond its own pixels. A draw that reads beyond them, reads a slot in a layered
  pass or reads in a multisampled one pays it by ending the rendering: one global barrier is
  recorded and the rendering begins again, which orders every pixel the draw reads. Elsewhere it
  records nothing: everything before the pass is ordered before it, and a move orders everything
  before it. On a device without the feedback loop it records nothing either, and after draws every
  shadow holds nothing from then: the next draw that reads an attachment copies what it reads again,
  after what the earlier draws rendered, and the next draw that reads one in place records the
  in-pass barrier first (above). A draw that needs a copy first, of a texture over a buffer in an
  image of its own or over a Managed buffer's device copy, records it the same way, between the
  rendering's end and its new beginning. Each such end and new beginning inside one encoder counts
  in `Metrics::rendering_interrupts`. Fences record nothing, as in a compute encoder.
- Refused, as Metal's validation stops them: a draw with no pipeline state
  (`Refusal::NoPipeline`), a vertex buffer the vertex descriptor reads that is not bound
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
  modules, not their libraries (Compute pipeline states). Keeping it costs every render state's make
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

### Known gaps of render encoders

- Render encoders in a row, on one set of attachments, share a rendering only as said above (One
  rendering for render encoders in a row). Each ends in a store, and the next begins with a barrier
  and a load, where a copy between them writes bytes an earlier draw of the segment reads, as a
  program does that updates one range of one buffer between every two draws; where a command of the
  segment may reach a buffer through an address, an argument buffer or an indirect command buffer;
  where a side of the copy is placed in a heap, or is a Managed buffer with a texture over it; where a
  fill, a copy of a texture or a dispatch comes between; and where the pass renders a plane of a 3D
  texture, a memoryless texture, a YCbCr one, or in a stand-in. Metal encodes a pass for each such
  encoder too; what the runtime adds is Vulkan's barriers between them.
- The bound of 128 ranges of bytes a segment's commands are told apart by is fixed, the same on every
  device, as each copy between two such encoders is compared with every range held (a copy with no
  rendering open before it is compared with none). That comparing does not show in the time to
  encode a render encoder of one draw and its copy: on the host of an Iris Xe, the least of 60
  frames in each of two runs is 2.9 and 3.0 µs in command buffers of 16 such encoders, and 2.2 µs in
  both with 100, which hold up to 100 ranges. A larger bound is not measured.
- A mesh pipeline state whose rasterization is disabled draws only in a pass of its own formats and
  sample count (`DrawKind::AttachmentFormats`): a mesh state keeps no descriptor to make another
  from.
- On a device without the attachment feedback loop, every pass renders through a render pass
  object (Render encoders). Each render pipeline content's `VkPipeline`s are made against a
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
  that implements them may cost otherwise; the UHD 630's figure is unmeasured. Each render
  pipeline content makes every `VkPipeline` twice, one against each form's render pass object,
  and a content whose fragment function reads a colour in place is translated twice, the second
  time for the no inputs form: the second make and translation are compile time at each first
  boot (both kept in the device's caches, so a later boot reads them), and the second pipeline's
  memory lasts as long as the content. A make makes a state's two `VkPipeline`s at once, the no
  inputs form's on one helper thread that lives only for the make (the creating threads, Compute
  pipeline states), so a wait for it is the longer create's rather than the two creates' sum. On
  lavapipe through a driver shim that hides the loop, in states-only plays of a recorded stream
  with every cache empty and each state made on one thread, alternated, the longest state make
  (its creation and its `finish_pipeline`) took 445 and 454 ms against 555 and 539 ms with the
  creates one after the other, and the states' makes 3.61 and 3.69 s against 4.00 and 4.02 s in
  all; the creates' own time, summed, grew from 2.65 and 2.64 s to 3.31 and 3.40 s, two creates of
  a make running at once. That form of the make has run only there, on no real device without the
  loop (the UHD 630 has not run it). A draw that
  reads a colour attachment in place after draws of the pass Metal orders before it, or after its
  clear the rendering began with, records one by-region barrier inside the subpass
  (`Metrics::in_pass_barriers`), and each fragment read that
  may go in place tests the word its draw pushed; a pass whose draws read in place writes one
  set 3 (`Gauges::input_set_pools`). A pass with a colour below 4 that is not its own input (a
  drawable whose swapchain's images take no input attachment usage, a linear image whose query
  refused it, a Direct3D 11 plane, a stand-in) takes the no inputs form, so its draws read every
  attachment by the copy form, its colours that take the input usage among them. A colour below 4
  whose image takes the input attachment usage renders in the general layout, not the attachment
  layout, in passes of both forms: on the UHD 630 the measured result is a gain (more presents a
  second, no own-pixel copies), and on any other device without the loop that layout's cost is
  unmeasured. In a pass of either form, a fragment read of a colour the pass renders that is not
  at the fragment's own pixel (a sample, a gather, or a read at another coordinate, level or
  offset) still takes the copy form: Vulkan lets a draw read a colour attachment other than as an
  attachment only where neither that draw nor an earlier command of the subpass, nor its load,
  store or resolve, writes it (VUID-vkCmdDraw-None-10795 and VUID-vkCmdDraw-None-12338), and an
  input attachment reads the fragment's own pixel alone. On the UHD 630 under Intel's Windows
  driver, two boots with their plays copied about 8 GB each so
  (`attachment_read_copy_bytes_whole_texture`), at boot, at each program's launch and load and at
  its teardown, and 0 bytes a present in steady playback, from about 10 to 13 s into each play.

- A draw under a viewport depth range past `[0, 1]` that its depth attachment or fragment
  function reads draws through its state's depth range twin (`set_viewport`, above), whose
  lowering and `VkPipeline` compile are a stall of the first such draw of each content: 1.3 to
  1.5 ms on lavapipe (Mesa 26.2.6) and 5.1 to 5.5 ms on an RTX 3090 (NVIDIA 620.70.06), three runs
  each of release builds with the drivers' disk shader caches off, the twin's lowering up to
  1.4 ms of it. The twin holds `VkPipeline`s of its own beside its content's: at most 8 (the
  triangle class's 4, the line and the point class's 2 each, as the `Clamp` mode never reaches
  it), and as many again for its words twin where the content has one, so a content and its twin
  hold at most 48 where the content alone holds 32, while a state or the device's map of contents
  holds them, and on a device without the attachment feedback loop twice as many, one of each
  render pass object form. Its two clip distances need the device's `maxClipDistances` and
  `maxCombinedClipAndCullDistances` to take the vertex function's own and 2 more: a draw of a
  function past them is refused with the translator's limit refusal (`Error::Translation`), kept
  with the state so its later draws answer it without lowering again. Under the `Clamp` depth clip
  mode, which stores the depth clamped to the range's part in `[0, 1]` (the probe above), such a
  draw is refused
  (`DrawKind::Viewport`), as is a draw of a vertex function that writes `[[viewport_array_index]]`
  while the viewports set have different ranges, one of them past `[0, 1]` (the twin folds one
  range, as a viewport twin folds one map), a draw of a vertex function the consumer compiled,
  which has no AIR to fold, and a mesh draw, which has no vertex function: the fold in a mesh
  function that writes no per-primitive viewport index is not built. A mesh state lowers none of
  its functions apart from its compile, so its fragment function, from its AIR, is taken to read
  `[[position]]`'s z or w, and its draws under such a range are refused with or without a depth
  attachment. A viewport twin (`set_viewport`, above) is as much a stall of the first draw through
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
  sample, takes the by-region barrier inside the rendering (`memory_barrier`, above). In a layered
  pass a slot may read another layer than its fragment's. In a multisampled pass a
  slot may read another sample, but a colour read (`[[color(n)]]`) reads its fragment's own sample,
  which a by-region barrier would order: Vulkan splits a by-region dependency between operations of
  the same sample count into regions of one sample each, and a device that lists
  `VK_KHR_dynamic_rendering_local_read` takes its multisampled attachments' local reads whole.
  Such a colour read still ends the rendering, as no test here orders a multisampled read through
  the loop after a barrier inside the rendering.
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
- On the Mac host (KosmicKrisp, Mesa 26.3.1, on an Apple M3 Max), each read through the loop after a
  draw ends the driver's Metal render encoder and begins another, as every barrier from attachment
  writes to texture reads does there: 16 full-screen draws at 1920 x 1080 that each read their own
  pixel of a `BGRA8Unorm` target take 1.03 ms of GPU time, and 0.17 ms through an input attachment,
  which the driver turns into Metal's framebuffer fetch (a plain Vulkan program; one such draw takes
  0.12 ms either way). The runtime keeps the loop: on RADV every input attachment read takes the
  fragment's layer too, which its fast-linked pipelines (Floor, Pipeline libraries) unpack in every
  fragment: the same 16 draws are 9 to 10% slower so on the RX 7900 XTX (171 against 186 and 190
  us), and no Vulkan query tells the two drivers apart. Coherent tile images (Floor, Attachment
  reads), which KosmicKrisp does not list, would give a `[[color(n)]]` read the fetch.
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
  The conformance case `tessellation-factor-steps-indirect` makes such draws too: on the Mac host its
  two sites of two instances match Metal in most replays and differ in some, so the ledger, whose
  rows hold one answer each, has no row for them.
- Refused by `Gap::Draw`, naming its `DrawKind`: the triangle fill mode `Lines` on a device without
  `fillModeNonSolid` (KosmicKrisp on the M3 Max, of the venues dumped) (`FillMode`,
  `set_triangle_fill_mode`), no viewport or scissor rectangle, or more than 16 (`Viewports`,
  `set_viewports`, `set_scissor_rects`), the last vertex as the provoking one
  (`ProvokingVertexMode::LastVertex`) on a device that does not answer
  `Device::supports_provoking_vertex_mode` (MoltenVK on an Apple M3 Max, of the devices read)
  (`ProvokingVertex`, `set_provoking_vertex_mode`), each refused where it is set, the encoder's state
  unchanged; the replay streams set Metal's defaults alone, which those setters take as nothing; a
  draw through
  a viewport of a negative width or past the bounds of 16384 a side, or of a depth range past `[0,
  1]` where the draw's pass has a depth attachment or its fragment function may read
  `[[position]]`'s z or w, that no twin draws (for a vertex function that writes
  `[[viewport_array_index]]` under viewports of different maps or ranges, for a vertex function the
  consumer compiled, for a mesh draw, or, for the depth range, under the `Clamp` mode: above, and
  the depth range twin's known gap) (`Viewport`); a pipeline state whose formats are not the pass's
  attachments' (but for colours past the pass's last colour attachment, above), a draw that binds a
  texture whose image the pass renders, where neither the feedback loop nor a copy reads it
  (`AttachmentRead`, its `AttachmentReadCause` naming why): on every device, with the attachment
  feedback loop or without it, a read of a colour attachment from a mesh draw's object or mesh
  function at the rendered level and layer (`ObjectRead`, `MeshRead`), a written one, one of the
  depth or the stencil of the pass's attachment by a draw whose own depth and stencil state writes
  it (`DepthStencil`; a draw that does not write it reads it, Render encoders), one of a texture
  that shares its storage with another attachment (`SharedImage`): two planes of one surface, two
  textures in place over one buffer whose bytes meet (one over other bytes of the buffer than the
  attachments' reads its own, and none of them), two over one heap range, two depth planes of a 3D
  texture, two attachments of one image that overlap, and, without the feedback loop, two
  attachments of one image at different levels or layers read through a view of more than one level
  or slice, and an attachment over a buffer whose bytes meet the texture's but whose rows are not
  the texture's own; one of a surface plane the pass renders in its stand-in (below) and one of a
  two-plane texture's plane the pass stores as it ends; on a device whose format query takes neither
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
- On a device without `wideLines` (Floor, Chosen by a query; of the devices read, MoltenVK and
  KosmicKrisp on an Apple M3 Max) every line draws 1 pixel wide, whatever width the encoder's
  `set_line_width` was given, where Metal draws it at that width. On a device with it, a line's
  width is a whole number of pixels by Vulkan's rule, at least 1, and at most the widest of the
  device's `lineWidthRange` (8 on RADV and on Intel's Mesa driver, 64 on NVIDIA's), where Metal's go
  from 1/16 to 16 in sixteenths. A width below 1, 0, a negative one and NaN among them, draws 1
  pixel wide on every device: that is the runtime's choice, the least Vulkan's rule draws, and not
  Metal's answer, which on an Apple M3 Max is a line that narrow, down to 1/16 of a pixel
  (`crates/metal2vulkan-conformance/probes/line_widths.m`). Every draw of lines carries the note
  (`RenderCommandEncoder::LINE_NOTE`; docs/API.md, section 10).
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
  pixel. A fetch in place through an input attachment where `raster_order` holds (Attachment
  reads), and one through a tile image (below), are ordered as Metal's. The note
  (`PrecisionNote::UnorderedFetchWithinDraw`) is static: the translator records it for every
  fetch but a tile image's and one its module requires ordered (a `BGR10_XR` or `BGRA10_XR`
  shader blend without the feedback loop). Since the runtime chooses each draw's form as it records it,
  a state whose reads are ordered carries it too: a `BGR10_XR_sRGB` blend on such a device reads in
  order in a pass of the own inputs form alone, and through a copy in any other.
- A fetch through a tile image (Render encoders, "In place through tile images") is undefined in a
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
  gives Metal's, is not built: the translator refuses each such state at creation on every device,
  an `Error::Translation` (the conformance ledger's 22 such rows). Each is built on the runtime's
  own fetch form, the attachment's pushed texture (`PushField::FetchedColor`), if a guest meets it:
  - a padded extended-range attachment's blend (`R10Unorm_X6`, `RG10Unorm_X12`, their `_sRGB`
    twins and `RGB10A2Unorm_sRGB`), refused naming `FormatCause::ExtendedRangeBlend`, not
    implemented;
  - a write of some of the codes one word of an extended-range attachment holds (the `_sRGB`
    twins', the two-plane one's colour word among them, under a mask of some of those codes), refused
    naming `FormatCause::ExtendedRangeMask`, not implemented;
  - a blend no Vulkan state gives on an attachment whose image holds its channels rotated
    (`ARGB8Unorm` reading destination alpha), refused naming `FormatCause::RotatedBlend`, not
    implemented;
  - a word attachment written under a mask of some of its channels, which takes its format's own
    attachment and is refused where the device lacks that format;
  - a logic operation on a device without `logicOp`, refused naming
    `PrivateRenderState(LogicOperation)` and `logicOp`.

  A raster order group on the colour it reads, or on a colour output of an attachment it reads,
  takes the same form on every device, the pixel interlock's included: the interlock cannot order
  the attachment's own write, which happens after the function. A fetch of an attachment the draw
  cannot read through is
  `Gap::Draw` of `FetchedAttachment`: a drawable's texture (its image has no feedback usage and no
  second element; no boot or replay stream fetched one), a texture made with no index, one that is
  neither a 2D nor a 2D array texture at its first level and slice (a cube, a 3D texture, a view
  whose first slice is not the one the pass renders, a slice past an array's first), a
  texture whose storage another attachment of the pass shares (two planes of one surface; an
  `RGB10A8_2P_XR10` attachment's own alpha plane is not one, nor is an attachment of another level
  or layer of the same image, without the feedback loop where the texture is of one level and
  slice), an `RGB10A8_2P_XR10` attachment
  whose alpha the function needs where neither the feedback layout nor both inputs are
  available, a swizzled attachment whose feedback-loop or shadow fetch needs an unswizzled tail
  slot that the device does not hold or has exhausted, a surface plane the pass renders in its
  stand-in (below), and every attachment on a device without the attachment reads.
- A pass that mixes a surface plane that renders as a linear colour attachment alone (Exported
  surfaces: an opaque handle's plane in place through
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
  59,768,832 bytes. A draw of such a pass that reads the plane
  through a texture is `Gap::Draw` of `AttachmentRead` (`StandIn`), and one whose fragment function
  fetches it (`[[color(n)]]`) of `FetchedAttachment`: the plane holds what the pass rendered only
  after its end. A device whose linear tiling offers the plane's format as a colour attachment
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
    (Exported surfaces);
  - a colour render target in place over a buffer (Memory blocks and buffers), where the linear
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
  the difference is inside the accepted difference of docs/API.md section 10. RADV on the same cards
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
  `Metrics::visibility_queries_split`: a memory barrier after a draw that wrote memory; an
  execution of an indirect command buffer over a range a buffer holds, whose count kernel runs
  outside the rendering; a draw that moves an attachment to the feedback layout, pays the barrier
  owed before an attachment read, or copies into an attachment's shadow what it reads; and a draw
  that looks at textures over a buffer in images of their own, or reaches a Managed buffer with
  textures over its device copy. A query that counts ends inside the rendering too before a
  by-region barrier there (`memory_barrier`, above), the reading draw beginning the next, counted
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
  offsets 8 bytes apart. Every other mode, one of several queries and each mode of a pass whose
  `visibility_result_type` is `Accumulate`, is summed: its queries' counts are copied into pages
  of the parameter ring (64 KiB each, taken as the queries are, each counted in `ring_writes`),
  and the runtime's own kernel (`OwnKernel::VisibilityResults`), one dispatch a page, adds them
  and puts the sum into the mode's word, each mode counted in
  `Metrics::visibility_results_summed`. In a `Reset` pass the sum takes the word's place; in an
  `Accumulate` pass a `Counting` sum is added into the word's low 32 bits, wrapping there, its
  high 32 bits kept, and a `Boolean` one is ORed into the word, as Metal on an Apple M3 Max
  (macOS 27.0.1) does, where Metal on a Radeon Pro 5300M and a UHD Graphics 630 writes each count
  in place of its word, as a `Reset` pass does (docs/API.md, accepted differences). The copies
  and the dispatches come before the pass's second barrier, which orders them before every later
  command; the host sees the words once the command buffer completes, as a blit's write. Every
  other byte of the buffer keeps its value, as Metal's pass keeps it; a pass whose encoder
  enables no mode leaves the buffer as it was under either `visibility_result_type` (an Apple M3
  Max, macOS 27.0.1; the conformance cases `visibility-disabled-reset` and
  `visibility-disabled-accumulate`). `Disabled` takes any offset, with
  or without a buffer. A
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
  function again to fetch in the shader (Render pipeline states).
- Refused by `Gap::RenderPass`, naming its `RenderPassKind`: a depth and a stencil attachment
  that are not one texture's same level and slice (`DepthStencilViews`: Vulkan's rendering takes
  one view for both), a `Clear` load of a depth attachment whose clear depth is outside `[0, 1]`
  or NaN (`ClearDepth`: Vulkan clears no such depth without `VK_EXT_depth_range_unrestricted`,
  `VUID-VkClearDepthStencilValue-depth-00022`, which the floor does not require), attachments of
  two sample counts (`SampleCounts`: Vulkan renders one count into every attachment of a pass,
  `VUID-VkRenderingInfo-multisampledRenderToSingleSampled-06857`), a resolve the runtime does not
  build (`Resolve`: into a resolve texture of another pixel format, of more than one sample, or
  whose level is not the attachment level's size; out of an attachment of one sample; of an
  extended-range format but `BGR10_XR` and `BGRA10_XR`, or of a bfloat or YCbCr format, whose
  image Vulkan's average would read in its own encoding; or of a depth and a stencil attachment into two views), a resolve into a texture made
  without `RenderTarget` usage whose image has no attachment usage (`ResolveUsage`: Metal
  resolves into a texture of any usage; Vulkan only into a view with the attachment usage,
  `VUID-VkRenderingInfo-colorAttachmentCount-09476`, which a one-sample colour texture of an
  optimal image takes where its format renders, and a texture's linear image in place over a
  buffer of the runtime's own memory where the device's linear tiling renders its format (where
  it does not, or where its backing reaches past its own rows or its buffer, the pass resolves
  into the texture's resolve image and copies it into the buffer, above), and a depth or stencil
  texture does not, nor a texture in place over a dma-buf's import, nor a view whose format
  cannot render into the resolve image. The usage grows a 1920 x 1080 `RGBA8Unorm`
  optimal image of one level 1.0056 times on the Radeon 780M and changes no linear image's layout,
  `RenderPassKind::ResolveUsage` has the measures; on an RX 7900 XTX a recorded workload whose
  textures took it for resolves alone, and made none, ran in the same GPU time without it, 0.2%
  apart where its plays spread by 0.3%),
  a depth or stencil resolve the device's resolve modes do not offer (`ResolveFilter`: `Min` or
  `Max` where `supportedDepthResolveModes` lacks it, the stencil filter `DepthResolvedSample`,
  which no Vulkan resolve mode is, and two aspects paired where `independentResolve` or
  `independentResolveNone` does not allow it, which without the attachment feedback loop refuses
  one aspect alone of a texture of both as well), a store action an encoder sets that does not
  resolve an attachment whose pass left it `Unknown` with a resolve texture (`LateStore`: the
  rendering began resolving, as Vulkan fixes the resolve as it begins), a 1D texture's
  attachment, a 3D texture's depth or stencil attachment, a 3D resolve texture whatever its
  `resolveDepthPlane` (`TextureType`; a resolve texture of another type is resolved into as at
  plane 0, as Metal with its validation layer off does, probe `resolve_depth_planes.m`), the
  `CustomSampleDepthStore` store action, a clear of a format only a shader clears (extended
  range but `BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` and `RGB10A8_2P_XR10`, bfloat, YCbCr), a
  `renderTargetArrayLength` past the device's `maxFramebufferLayers`
  (`ArrayLength`: Vulkan renders at most that many layers,
  `VUID-VkRenderingInfo-layerCount-07817`, and requires 256 of it, where Metal's arrays hold 2048
  slices), and a pass with no attachment past the device's `maxFramebufferWidth` or
  `maxFramebufferHeight` (`NoAttachment`). The descriptor has no field for a
  rasterization rate map, tile sizes, imageblock and threadgroup memory, sample buffer
  attachments or store action options. The replay
  streams' passes render into one or two color attachments and a stencil attachment or a
  `Depth32Float` depth attachment, each a level of a 2D texture of one sample, with `Load`,
  `Clear` and `DontCare` loads and `Store`, `DontCare` and `Unknown` stores.
- Programmable sample positions (`RenderPassDescriptor::sample_positions`) are built through
  `VK_EXT_sample_locations`, on a device whose properties hold Metal's grid at every sample count
  it renders (`Device::programmable_sample_positions_supported`). A device without the extension,
  or whose properties fall short of that (a sample count it renders missing from
  `sampleLocationSampleCounts`, a coordinate range short of 15/16, fewer than 4 sub-pixel bits,
  or no `variableSampleLocations`), answers no; a pass there that sets positions other than the
  defaults is refused (`Refusal::SamplePositions` of `Unsupported`), as Metal refuses positions on
  a device that does not support them, and a set that comes to the defaults rasterizes as none.
  A fragment function's `get_sample_position()` answers the pass's positions, or the default ones,
  on every device: Vulkan has no instruction that reads them, so a draw through a state whose
  fragment function calls it pushes them, 16 bytes; no other draw does. An index past the pass's
  samples, undefined in Metal, answers another sample's position or the pixel's corner.
  Two shapes are not built. A pass that sets other positions and has a depth attachment is
  `Gap::RenderPass` of `SamplePositions`: Vulkan takes such a pass only into a depth image made
  sample-locations-compatible, whose depth its layout transitions leave undefined unless each
  names the locations the image was last rendered at. A draw in such a pass whose fragment
  function interpolates at a sample (`interpolate_at_sample`, or a sample-qualified input read
  per covered sample) is `Gap::Draw` of `SamplePositions`: Vulkan forbids `InterpolateAtSample` in
  a pipeline drawn at custom sample locations. A pass that sets none rasterizes at Vulkan's
  standard sample locations (`standardSampleLocations`, under Floor), which are Metal's defaults
  at 1, 2, 4 and 8 samples and what `Device::default_sample_positions` answers.
- Layered rendering refuses: in a pass of `renderTargetArrayLength` 2 or more, an attachment or a
  resolve texture with fewer slices from its own `slice` than the pass's length, or a 3D
  texture's colour attachment with fewer planes from its own `depthPlane`
  (`Refusal::AttachmentPlace`, naming the last slice or plane the pass would render; Metal's
  validation layer stops the second, and plain Metal renders the planes in range and drops the
  layers past the depth), and a draw that needs a shadow read of a layered colour attachment
  through a cube or a view of more than one level or slice (`Gap::Draw`,
  `AttachmentRead` of `LayeredShadow`). A shadow cannot copy a 3D texture's depth plane even
  in a pass of one layer (`DepthPlaneShadow`). A vertex function's
  `[[render_target_array_index]]` and `[[viewport_array_index]]` are stored as the function writes
  them (docs/API.md, section 10). An index the function declares and never writes,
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
  tile, and through its twelve-bit sRGB table (docs/API.md, section 9;
  `PrecisionNote::DeviceColorConversion`, which `RenderPassDescriptor::precision_notes` announces
  for such a pass, decided by its descriptor).
- Outside the depth and stencil exception above (Render encoders), a `DontCare` store action
  stores (`VK_ATTACHMENT_STORE_OP_STORE`), as `Store` does. An `Unknown` one always stores.
  Vulkan fixes a rendering's store operation as the rendering begins, and
  a pass may become several renderings: it ends its rendering before the encoder ends and begins
  it again, loading what it stored, for commands the encoder meets after the pass begins (a
  memory barrier after a draw that wrote memory, or a copy a draw needs first). So on a
  tile-based GPU the runtime writes back attachments Metal lets a program discard. We have not
  measured what that costs on a tile-based phone GPU; no such device is in the lab. Two replay
  streams of guest programs begin 5.74 and 4.72 passes a frame with a `DontCare` store (6,401 of
  80,906 passes over 1,115 frames, 7.9%, and 4,886 of 73,212 over 1,036 frames, 6.7%); each of
  those passes stores one colour attachment and does not care about a second one or its stencil
  attachment. The secondary command buffer above (Render encoders) is confined to transient colour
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
  Floor: Image layouts), an attachment whose home layout is read-only (a texture of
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
  whole image to the feedback layout at its first reading draw and home at its end, also
  where the next pass over it reads it so again. Their cost, measured in the harness (release;
  Mesa 26.2.6, NVIDIA 620.70.06): a pass that clears a `BGRA8Unorm` target of shader-read and
  render-target usage and draws over it once, the fragment function reading its own pixel of the
  target, against the same pass reading another texture of the same size; GPU time a pass, the
  median over four rounds of each round's median.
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
  under Intel's Windows driver 101.2145), a draw reads an attachment it cannot read in place
  (Render encoders) through a copy into the image's shadow, which Metal does not make: at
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
- On a multisampled target whose blend the fragment function computes (Render encoders), the
  function runs per sample. One that writes device memory or uses atomics repeats those writes as
  often as it runs, which `PrecisionNote::DeviceFragmentRuns` states for every such pipeline of
  more than one sample, however it blends (docs/API.md, section 9).
- The shader's blend into a 32-bit float target rounds each product and the sum to `float`, where
  Metal's blend fuses the destination's product into the sum. Computed for a `half` output against
  the words Metal recorded on the M3 Max (`half-output-blends-r32f`, `-rg32f` and `-rgba32f`,
  seventeen blends), the two part by at most two units in the last place of a `float` at the
  largest operand's magnitude. No device has run the shader's form of those cases.

## Indirect command buffers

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
encoder's (`inheritBuffers`). What a draw writes into the commands, an execution in a later encoder
of its command buffer reads: a render pass's end orders its writes before every later command.

- The floor enables the two extensions where the device reports both features, the Vulkan index
  buffer input mode, the vertex and fragment stages in `supportedIndirectCommandsShaderStages`,
  and a stride and a token offset of the largest record (560 bytes), and keeps the device's limits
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
  command a stride: an 8-byte word a slot, the index buffer token's 16 bytes, 8 bytes for an
  indexed patch draw's control-point indices' address, 4 bytes for the sequence index, the indexed
  draw's 20 bytes and a plain draw's 16 (176 bytes for 7 vertex and 7 fragment slots, 560 at
  most). Every field an execution reads as a token lies before the
  draw, as a command layout's token order asks
  (`VUID-VkIndirectCommandsLayoutCreateInfoEXT-pTokens-11103`), so every kind's command holds the
  8 bytes of the control-point indices' address, read only by indexed patch draws. Every kind
  takes the same records, so an encoding writes one shape whatever buffer it reaches: a plain draw
  writes its 16 bytes at a place of its own past the indexed draw's, an index count of 0 at the
  indexed draw's and a reset command's index token; an indexed draw writes a vertex count of 0 at
  the plain draw's place; so a layout of either kind reads a command of the other as a draw of
  nothing. A patch draw writes its draw's 16 bytes (the patch count, the instances, the patch
  start and the base instance) where an indexed draw's go, a vertex count of 0 at the plain
  draw's place, and in the index token's 16 bytes the tessellation factors' address and the
  patch indices' (0 for none); an indexed patch draw writes the control-point indices' address
  too. `gpu_resource_id` is the header's
  device address, which the consumer writes into an argument buffer's `command_buffer` member; a
  function's `set_vertex_buffer`, `set_fragment_buffer`, `draw_primitives`,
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
  of fragment buffer slots, else the copy is `Refusal::CommandSlots`: Metal writes garbled commands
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
- A command the CPU encodes draws the primitive type its call names, and one of a buffer made with
  `supportDynamicAttributeStride` binds a vertex buffer at a stride of its own
  (`IndirectRenderCommand::set_vertex_buffer_with_attribute_stride`), which a layout of
  `MTLBufferLayoutStrideDynamic` fetches at. A command given a barrier
  (`IndirectRenderCommand::set_barrier`, `setBarrier`, which Metal's API validation takes for mesh
  draws alone and plain Metal for any) draws after the encoder's `memory_barrier`. All three lie
  beside the records as the states do, and split an execution into runs as they do, of a buffer whose
  commands inherit the encoder's state too; a buffer of triangles without strides or barriers keeps
  nothing. An indexed strip restarts at the all-ones index of its own index type. In Vulkan a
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
- `BlitCommandEncoder::copy_indirect_commands_to_buffer` copies the records of a range of commands
  into a buffer of the program's, and the `CommandRecords` it answers reads them there once the
  command buffer completed: each command's draw, the device addresses of its buffers, its strides,
  its barrier and its own pipeline state, whichever of the CPU, a function and a blit encoded it.
  `RenderPipelineState::is` says whether that state is an object the program holds.
  Metal has no such call. What Metal's calls take as a buffer and an offset is one address, and a
  patch draw's control points per patch and its factors' instance stride are not read back: no
  record holds them.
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
  indexed patch draw's control-point indices'), which the state's control stage reads, then,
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
- A command whose fragment function reads a colour of the pass (`[[color(n)]]`, Attachment reads)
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
  allocation of the pool is (Memory blocks and buffers). The gauges
  `indirect_command_buffers`, `preprocess_used_bytes` and `preprocess_idle_bytes` count them, each
  zero once the device is dropped.
- Of `VK_KHR_maintenance5` they use one structure, `VkBufferUsageFlags2CreateInfoKHR`, for
  the preprocess buffers' `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`.

### Draws over the records

A device that does not list both extensions runs an execution as multi-draws over the same
records where it reports `multiDrawIndirect` and `drawIndirectCount`, which creation then enables
(Indirect draws, in the Floor; `floor::INDIRECT_DRAWS`, `floor::IndirectCommandForm`). The floor's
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
  it, and a tessellation's control stage loads the factors' and the indices' addresses. An indexed
  command draws as many vertices as it has indices, with no index buffer, and the vertex function
  loads each index from the buffer the record names and adds the base vertex. Commands of indexed
  strips, whose index buffer the execution binds in either form, are `vkCmdDrawIndexedIndirect` or
  `vkCmdDrawIndexedIndirectCount` over the same arguments, as no other draw restarts.
- A direct draw of such a state runs the same functions, over a record of zeros, or for patches one
  the draw writes that holds its own addresses.
- The two forms differ in what they take. This one takes no token, so
  `maxIndirectCommandsTokenCount` refuses no execution (`Tokens`), and a command's slot may lie in
  a parameter block (`DrawInput`), since its function reads the record in its place; its
  device needs no `supportedIndirectCommandsShaderStages` for patch draws (`TessellationStages`),
  nor `maxIndirectSequenceCount` for a buffer's commands (`Capacity` is then a count of 0 alone). Every
  other refusal below is both forms'.

### Known gaps of indirect command buffers

- A device that lists `VK_EXT_device_generated_commands` and `VK_KHR_maintenance5` and falls short of
  what an execution needs of them (a feature of either, the Vulkan index buffer token's input mode,
  the vertex and fragment stages, or a stride and a token offset of 560 bytes) refuses every indirect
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
- Commands that set their own pipeline state, or that the CPU gave several primitive types, strides
  or, of indexed strips, index types or index buffers in several blocks, cost one execution a run
  of neighbouring commands alike in them, where Metal runs one for the range. A range whose every command sets another state than the
  one before it is an execution a command, each with the per-call cost above: about 28 us of GPU
  time a call on the RTX 3090 and about 4.0 us on the RX 7900 XTX (the probe's, of executions of the
  light frame under one state). Vulkan draws commands of several states in one execution through an
  indirect execution set of graphics pipelines, which of the drivers here NVIDIA's alone offers
  (`supportedIndirectCommandsShaderStagesPipelineBinding`), so the runtime has this one form.
- The states, primitive types, index types and index blocks of strips, strides and barriers an
  execution draws with are the ones its commands have as it is encoded, where Metal draws with the ones they have as the
  GPU reaches them. So a command that a command buffer not yet committed executes, copies or copies
  over takes no other until that command buffer is committed or dropped
  (`IndirectCommandsKind::StateAfterExecution`): the state it has, set again, is taken. Two command
  buffers of which one copies commands and the other executes the copies are taken to run in the
  order they were encoded in.
- A function that copies render commands (`render_command::copy_command`) is refused at its dispatch
  or draw while an indirect command buffer lives on the device whose commands set their own state, or
  that ever held one of another primitive type than triangles, of a stride or of a barrier
  (`IndirectCommandsKind::CommandCopies`), whichever buffers it copies between: those are the
  CPU's, and which command it copies only the GPU reads.
- A function may write no buffer that holds a command the CPU gave another primitive type than
  triangles or a stride: `use_resource` of one with a write is refused
  (`IndirectCommandsKind::WrittenByFunction`), as are such a type or stride set while a command
  buffer not yet committed declares the buffer so. A function encodes triangles without strides
  alone, and which commands it encodes only the GPU knows, so a function that only resets commands
  of lines is refused with the rest. A program that lets a function write the buffer without
  declaring it, which Metal does not allow, draws the function's draw as the type the CPU gave.
- A command's buffer slots reach its functions through the push bytes alone, so each slot a
  command binds needs its word in the state's push window, `W` bytes (256, or 128 on a device
  whose `maxPushConstantsSize` is 128), which the vertex and fragment
  functions and all their other fields share. The translator places the vertex function's fields
  from byte 0 to byte `W - 8` (the last 8 bytes are kept for the fragment function's parameter block
  address), in a fixed order:
  1. its parameter block's address (8 bytes), where any of its fields spill;
  2. any other leading address (8 bytes, so each costs one slot word);
  3. the execution range's address (8 bytes), then the command's sequence word and its part's
     first command (4 bytes each), then any other leading word (4 bytes each);
  4. its buffer slots' words, in slot order (8 bytes each);
  5. its other fields, including, for each slot it reads at an offset that is not a
     translation-time constant or by a load made where the program did not run it, that slot's
     bounds and the zero range's address (8 bytes each);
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
  function's fields end by byte 120, so a command reaches 9 vertex slots ((120 - 16 - 28) / 8,
  rounded down) where the vertex function pushes nothing past them but one 4-byte word or one bounds
  field, and 8 where its fields spill, against 25 and 24 at 256 bytes (from code: the translator's
  `lower::push` test `an_indirect_draw_s_vertex_function_pushes_25_or_9_slot_words`). A fragment
  function whose only field is one slot word fits beside a vertex function of 8 or 9 words. A state
  whose vertex function reads more slots than that is refused at its execution
  (`IndirectCommandsKind::DrawInput`), where at 256 bytes it executes. No lab card reports under
  256: this form runs on lavapipe with its translator told of 128 bytes (the runtime's tests'
  `push_window_128`), and on no card. An execution whose command binds a slot whose word sits in a
  parameter block is refused (`IndirectCommandsKind::DrawInput`). Measured on an RTX 3090 and a
  Radeon RX 7900 XTX: a vertex function reading N buffer slots with a fragment function reading 1
  draws for N up to 24, and is refused as `DrawInput` for N from 25 to 29; with 28 slots read,
  commands that bind up to 24 vertex slots draw. The token count binds first only on lavapipe in a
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
- Refused by `Gap::IndirectCommandBuffers`, naming its `IndirectCommandsKind`: command types other
  than the four draws, or none (`CommandTypes`, which names the descriptor's types), patch draws of
  either kind on a device
  whose `supportedIndirectCommandsShaderStages` lacks the tessellation control or evaluation stage,
  or, as draws over the records, on KosmicKrisp, by the driver-bug row
  `floor::DriverBug::IndirectPatchInstances`: its indirect draws of patches run some of a later
  instance's patches on an earlier one's control points (Mesa 26.3.1, on an Apple M3 Max)
  (`TessellationStages`: a buffer of patch draws alone at its making, one of other draws too at an
  execution of patches), more than 31 buffers of a stage (`BindCount`), a count of 0 or one past
  `maxIndirectSequenceCount` (`Capacity`), an execution with a state made without `supportIndirectCommandBuffers`, or
  such a state set on a command (`UnflaggedState`), one whose slots take more tokens than `maxIndirectCommandsTokenCount`
  (`Tokens`, which only lavapipe's 16 reach before the push bytes run out, in a window of 256
  bytes), and one whose functions
  read what a command cannot carry: a slot the command holds or a patch draw's address outside the
  push bytes (at most 24
  vertex slots once the vertex function spills, 8 in a window of 128 bytes, above), a fixed-function vertex binding, or a
  vertex layout that must draw from base instance 0 (`DrawInput`).
- Commands draw with the executing encoder's render states, their pipeline state apart, whatever the
  descriptor's other `inherit*` properties say. Not built: compute commands and a function's copies of
  them, and a function's encoding of points, lines and strips, plain or indexed, since an execution
  draws one topology, which its caller names before the function runs: that is the translator's
  refusal (`Unsupported{GpuEncodedIndirectCommands, NotImplemented}`), as every other operation of a
  command is.
- Mesh draw commands (`MTLIndirectCommandTypeDrawMeshThreadgroups` and
  `MTLIndirectCommandTypeDrawMeshThreads`, alone or beside other types) are refused as
  `CommandTypes`. They take a
  command layout of their own (the `VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT` token),
  with each draw's group counts and threadgroup sizes, as a direct mesh draw pushes them.

## Presenting

The consumer presents on the runtime's own device, in its process: it owns the surface, the
swapchain, the acquires, the presents, their pacing and the window's recovery, and the runtime
renders into the swapchain's images. Nothing is exported, imported or copied.

- `Device::new_drawable_texture` (unsafe) is the texture a `CAMetalDrawable` answers, over one of
  the swapchain's images, which the runtime never destroys. The consumer gives the swapchain's
  create info and a texture descriptor: a 2D texture of one level of the swapchain's image extent
  (else `Refusal::DrawableDescriptor`, as for a swapchain of more than one array layer), of a pixel
  format the runtime holds in the swapchain's image format (`Refusal::DrawableFormat`;
  `BGRA8Unorm` in `B8G8R8A8_UNORM`), and of a usage whose image usage the swapchain's images have:
  transfer source and destination always, as the CPU and blits reach any Metal texture, and
  sampled, storage and colour attachment for shader-read, shader-write and render-target usage
  (`Refusal::DrawableUsage`, naming what they lack). Its home layout, views, elements of set 1 at
  its index and hazards are a texture's of its usage. That the image is the swapchain's is the
  call's safety contract: the runtime cannot check it.
- `Texture::drawable_acquired` (unsafe) is the runtime's part of `nextDrawable`, called once the
  consumer has acquired the image with a fence (`vkAcquireNextImageKHR`) and waited for the fence.
  The image moves to its home layout in the upload of the next commit, ahead of every command buffer
  committed after the call, as a new texture's does: from undefined the first time, and from the
  present layout after a present, which keeps its texels as Vulkan keeps a presented image's. A
  second acquire before a present is `Refusal::DrawableAcquired`.
- `CommandBuffer::acquire_drawable` (unsafe) is the GPU-waited form of `vkAcquireNextImageKHR`
  with a binary semaphore. It marks the drawable acquired, waits on `wait` at
  `COLOR_ATTACHMENT_OUTPUT | TRANSFER` in the current segment's own `VkSubmitInfo2` (earlier
  segments do not stall on it), and moves the image home inside that segment
  (`Metrics::other_barriers`, same undefined or present-layout rules as
  `Texture::drawable_acquired`). Commit this command buffer ahead of dependent uses or presents
  (host copies do not wait for it); dropping it uncommitted restores the prior turn. Refusals:
  `Refusal::DrawableSemaphoreRepeated`, `Refusal::DrawableAcquired`, `Refusal::NotDrawable`.
- `CommandBuffer::binary_wait_submitted(wait)` reports per semaphore whether `wait`'s segment was
  submitted by a succeeding `vkQueueSubmit2` (including an empty `OutOfMemory` withdrawal retry).
  Read after `wait_until_completed`: `true` proves submission (still await GPU completion before
  reusing or destroying `wait`); `false` means no succeeding `vkQueueSubmit2` took `wait` (neither
  a completed WSI signal nor `vkDeviceWaitIdle` unsignals it, and a genuine `VK_ERROR_DEVICE_LOST`
  from `vkQueueSubmit2` leaves `wait` potentially in use until `vkDeviceWaitIdle` or teardown).
- `CommandBuffer::present_drawable` (unsafe) is the runtime's part of `presentDrawable:`: once
  every command of the command buffer has run, wherever it was encoded, the image is in the present
  layout, moved in the last segment's end barrier, and the consumer's binary semaphore is
  signalled, in that segment's submit info beside the progress semaphore. The group with it goes
  to the driver at once. The command buffer is scheduled once that submission has passed
  `vkQueueSubmit2`: its status, its kernel times, its scheduled handlers and `wait_until_scheduled`
  all follow the call, so a present made from then waits on a signal already submitted, as Vulkan
  requires. A present from the command buffer's own scheduled handler is valid, but that handler
  runs on the submit thread, whose later submissions wait while a present blocks: the consumer
  presents from its own thread. The drawable is presented at the commit, the presentation engine's
  until the next acquire. A command buffer may present several drawables, each with a semaphore of
  its own; the same semaphore twice is `Refusal::DrawableSemaphoreRepeated`. A present of a
  drawable not acquired since its last present, or that a command buffer (this one too) already
  presents, is `Refusal::DrawableNotAcquired`; of a texture not over a swapchain's image,
  `Refusal::NotDrawable`. A command buffer dropped uncommitted leaves its drawable acquired. That
  the semaphore is unsignalled with no signal or wait pending is the call's safety contract.
- The presenting queue is the runtime's own, the device's one queue, on every device:
  `Device::with_present_queue` runs the consumer's call with it under the lock every submission of
  the runtime takes. The runtime makes one `VkQueue` and submits and presents on it on every device
  because presenting on a second queue of the same family lost the device within seconds on GTX
  10-series cards under NVIDIA's Windows drivers 581 and 582, as a user reported, and the one-queue
  form was confirmed to fix it on a GTX 1070 Max-Q; its cost is the wait for the queue's lock in
  "Known gaps of presenting". The consumer's presents and the runtime's submissions never reach the
  queue at once, and the runtime's submissions wait while the call runs, a wait counted in
  `Metrics::queue_lock_wait_nanos`; a present that blocks holds them while it blocks. Inside the
  call the consumer waits for nothing that needs a thread of the runtime's or the lock, such as a
  command buffer committed and not yet scheduled. A wait for work already submitted to the queue
  ends, `vkQueueWaitIdle` included: no batch the runtime submits waits on a signal that only a later
  submission gives.
- The consumer's order: one drawable texture per swapchain image; each frame either acquire with a
  fence, wait and call `drawable_acquired`, or acquire with a binary semaphore and call
  `CommandBuffer::acquire_drawable` on the frame's command buffer (committed ahead of any dependent
  submission); then encode into the texture, call `present_drawable` with the ready semaphore,
  `commit`, `wait_until_scheduled`, and where the status is not `Error`, call `vkQueuePresentKHR`
  waiting on the ready semaphore inside `with_present_queue`. On `Error` on the binary-semaphore
  path, wait for completion and check `CommandBuffer::binary_wait_submitted` per acquire semaphore.
  Encoders may also be recorded into the texture before `drawable_acquired`, with other command
  buffers committed in between: the call then comes before `present_drawable` and before the commit
  of every command buffer that uses the texture. The runtime does not check that order, and a
  command buffer committed ahead of the call runs on an image that is not in its home layout. A CPU
  copy (`Texture::replace_region`, `Texture::get_bytes`) is not recorded, and follows the acquire.

### Destroying a swapchain

`vkDestroySwapchainKHR` needs every use of the swapchain's images complete. The runtime uses an
image in the command buffers that encode into, acquire (`CommandBuffer::acquire_drawable`) or
present its drawable, and in the move home each `Texture::drawable_acquired` queues for the
runtime's submission of the next commit. Before the consumer destroys a swapchain:

1. Every command buffer that encoded into, acquired or presented one of its drawables has completed
   (`wait_until_completed` has returned for it), and so has each of the consumer's presents.
2. A drawable acquired with `Texture::drawable_acquired` since the commit of the last command
   buffer that presented it (one whose presenting command buffer was dropped uncommitted): a
   command buffer with commands committed after the acquire has completed. Its submission, or an
   earlier one, carried the move home. (For `CommandBuffer::acquire_drawable`, the move home lives
   in that command buffer itself, so dropping it uncommitted queues nothing and step 1 covers a
   committed one.)
3. The drawables' textures over its images are dropped: the runtime records nothing more for
   their images. Their views go once the runtime frees them, which may be after the swapchain:
   Vulkan lets a view outlive its image, as a view's parent is the device.

### Known gaps of presenting

- `Texture::drawable_acquired` waits on a CPU fence first; `CommandBuffer::acquire_drawable` waits
  on the GPU in its segment's submit info, so earlier segments do not stall while later segments
  merged into that submit info share the wait.
- A presenting command buffer that ends without running (`NotRun`, `DeviceLost`) before its
  submission, or that its submission withdrew for want of memory (`OutOfMemory`), is never
  scheduled and signals nothing: its status goes to `Error`, its scheduled handlers run as it
  retires, and the image stays acquired, possibly not in the present layout. The consumer presents
  nothing and makes its swapchain again (checking `CommandBuffer::binary_wait_submitted` on the
  binary-semaphore path).
- The runtime's submissions wait for the queue's lock while a present holds it
  (`Device::with_present_queue`), a wait counted in `Metrics::queue_lock_wait_nanos`; a present
  that blocks in the driver holds them for as long as it blocks. Measured under a macOS guest on
  NVIDIA's Linux driver (620.70.06, Linux 7.3), against presenting on a queue of its own: in a 3D
  benchmark that presents every frame, 0.054 against 0.042 ms of waits a second on an RTX 2080 and
  0.152 against 0.074 on an RTX 3090, the longest single wait 1.0 ms; while dragging windows on the
  desktop, up to 0.52 ms a second on the RTX 3090 with single waits of 7.2 and 12.3 ms, and one of
  33.3 ms in a cold run on the RTX 2080, each in the interval that held the longest present call.
  None showed as a missed frame: the frame rate and the 99th-percentile frame gap were the same or
  better on both cards.

## One path for every device

Every difference between devices comes from a Vulkan query: a feature, a property, a format, a
limit or a memory type. The crate holds:

- no vendor, device or driver identity but the driver-bug table's rows (`src/driver_bugs.rs`);
- no environment gate;
- no runtime policy switch;
- no check that runs beside the program's work.

The test `tests::one_path` reads the crate's sources and fails on the first three.

## Encoder calls

An encoder call executes no locked instruction on its success path: no atomic read-modify-write,
no mutex and no reference count change. There is one exception, a fence: the first time a
command buffer's encoders update or wait on a fence, the command buffer keeps it, which is one
reference count change. A texture or buffer in memory another API shares (an exported surface's
plane, an exported block, a Direct3D 11 plane) is noted for its segment's hand-over as
one pointer that takes no count, in a list that keeps its room from one recording to the next;
the commit lists what each segment hands over, taking each exported surface's living resources
under a lock once for the commit, whatever the segments that use it, and a command buffer that
used none pays one length test there. Each encoder holds the device once; a command borrows it,
the pipeline state and the bound resources, and counts into the encoder's own tally, which the
device's counters take once, at the encoder's end. What a draw or a dispatch learns from its
bindings (the vertex buffers it binds, the alignments it checks, whether it reads an attachment,
reaches a Managed buffer's device copy or writes what the host reads) it works out again only
after the pipeline state or a binding changes. Whether a declaration of the encoder covers an
attachment its pass holds out of its home layout (`Metrics::unslotted_attachment_reads`) is
settled as each declaration and each move of an attachment is made, and a draw tests that answer
alone. On RADV a recorded command lies in write-combining memory, and a locked instruction between
two of them flushes it: a draw took about 490 ns more on a Radeon RX 7900 XTX with one.

## Floor

The runtime requires Vulkan 1.3 and every extension, feature, limit, queue family and memory type
below, of the instance and of every device. `PhysicalDevice::check` decides for one physical
device, with no unsafe call: it returns what the device offers above the floor
(`floor::Capabilities`), or `floor::BelowFloor`, a typed refusal that names every item the device
lacks (`floor::Missing`: the version, an extension, a feature, a limit, the queue family, a
memory type or a set layout). `Device::new` makes the last choice, of memory
types, on the created device, and asks the last item there: that the device supports both of the
runtime's descriptor set layouts, the empty set 0 and set 1 of the arrays
(`vkGetDescriptorSetLayoutSupport`, which Vulkan answers only for a created device; the limits
alone do not promise it). A device that does not is refused with `Error::BelowFloor`,
`Missing::SetLayout`.

On macOS the driver that meets the floor is Mesa's Vulkan driver for Apple GPUs (KosmicKrisp):
Mesa 26.3.1 on an Apple M3 Max offers every item, `nullDescriptor` and both set layouts among them,
`VK_EXT_line_rasterization`'s `bresenhamLines` too, and the conformance suite's rt side runs on
it. A consumer ships it and loads it through `Instance::with_drivers`. MoltenVK is below the floor:
it reports no `nullDescriptor`, and its `vkGetDescriptorSetLayoutSupport`, which answers by a count
of descriptors alone, refuses set 1 (`Missing::SetLayout`; MoltenVK 1.4.2).

### Extensions

Presenting runs on the runtime's own device.

| Extension | Where | Used for |
|---|---|---|
| `VK_KHR_surface` | instance | presenting |
| `VK_KHR_swapchain` | device | presenting |
| `VK_EXT_robustness2` | device | null descriptors, and image reads out of range answered by the device |
| `VK_KHR_calibrated_timestamps` | device, the first listed whose query holds both time domains | GPU times on the host clock: the device reads its own clock (`VK_TIME_DOMAIN_DEVICE_KHR`) and the host's (`floor::TIME_DOMAINS`) together; a device whose query qualifies neither extension places them by its completions (Chosen by a query) |
| `VK_EXT_calibrated_timestamps` | device, the first listed whose query holds both time domains | the same, where the KHR, which was promoted from it with the same commands and structures, does not qualify |
| `VK_EXT_line_rasterization` | device | lines drawn by Bresenham's rule, through `bresenhamLines` below; every venue's driver lists this name (RADV, ANV, lavapipe, NVIDIA's, KosmicKrisp, and the UHD 630's Windows driver, a Vulkan 1.3 device) |
| `VK_KHR_shader_maximal_reconvergence` | device, where listed | SIMD groups that reconverge as Metal's do |
| `VK_KHR_shader_subgroup_uniform_control_flow` | device, where listed | SIMD groups' reconvergence where maximal reconvergence is not offered |
| `VK_KHR_shader_quad_control` | device, where listed | a fragment function's group operations over other lanes, through the quad-control feature below |
| `VK_EXT_fragment_shader_interlock` | device, where listed | a fragment function's raster order groups on memory it reads and writes, through the pixel-interlock feature below |
| `VK_EXT_shader_stencil_export` | device, where listed | a fragment function's `[[stencil]]` output as the fragment's stencil reference (`FragStencilRefEXT`); a device without it draws the output, and a blit's copy into a multisample texture's stencil, by bits (the known gaps); RADV, ANV, lavapipe, KosmicKrisp and the UHD 630's Windows driver list it, NVIDIA's 615 and 620 drivers do not |
| `VK_KHR_portability_enumeration` | instance, where offered | listing portability devices, each checked against the floor as any other |
| `VK_KHR_portability_subset` | device, where listed | Vulkan requires it enabled where a device lists it; the device is asked for the portability features below |
| `VK_EXT_attachment_feedback_loop_layout` | device, with the feedback loop | a draw's read of an attachment of its own pass through a texture, in the feedback layout (Render encoders) |
| `VK_EXT_attachment_feedback_loop_dynamic_state` | device, with the feedback loop | the loop's enable as every render pipeline's dynamic state, which each draw sets to the colour aspect where it reads an attachment through the loop and to none elsewhere (Render encoders) |
| `VK_KHR_dynamic_rendering_local_read` | device, with the feedback loop | a by-region barrier inside a dynamic rendering, which orders a draw's read through the loop at its fragments' own pixels after the draws before it, and before a later draw's write where the reading draw writes no colour, the rendering not ended (Render encoders) |
| `VK_EXT_rasterization_order_attachment_access` | device, without the feedback loop, where colour access is reported | the own inputs subpass's and its input-reading pipelines' rasterization-order colour flags, which order an in-place read after the colour writes of earlier primitives of its own draw (Attachment reads, below) |
| `VK_EXT_shader_tile_image` | device, with the feedback loop, where listed with its colour read and coherent reads accelerated | a fragment function's colour read (`[[color(n)]]`) in place through the attachment's tile image, coherent, through the colour read feature below (Attachment reads, below) |
| `VK_KHR_unified_image_layouts` | device, where listed with its feature | every image kept in the general layout, through the unified-layout feature below (Image layouts, below) |
| `VK_KHR_vertex_attribute_divisor` | device, where listed | a vertex layout stepped per instance at a rate above 1, through the step-rate feature below |
| `VK_EXT_vertex_attribute_divisor` | device, where listed | the same, on a device that lists only this extension, which the KHR was promoted from with the same feature and pipeline structures |
| `VK_EXT_external_memory_host` | device, where listed | importing host memory by its address (`Device::import_host_memory`) |
| `VK_KHR_external_memory_fd` | device, where listed | importing a dma-buf by its fd, with the extension below, and exporting a block as an opaque fd or, with it, a dma-buf (`Device::new_exported_block`) |
| `VK_EXT_external_memory_dma_buf` | device, where listed | importing a dma-buf (`Device::import_dma_buf`) or several behind one buffer (`Device::import_dma_bufs`), and exporting a block as one |
| `VK_KHR_external_memory_win32` | device, where listed | exporting a block as an NT handle (`Device::new_exported_block`) |
| `VK_EXT_queue_family_foreign` | device, where listed | the foreign queue family that a dma-buf export's ownership transfers name |
| `VK_EXT_image_drm_format_modifier` | device, where listed | a dma-buf surface's planes in place, as `DRM_FORMAT_MOD_LINEAR` images, or a plane as an image of one of the consumer's modifiers (`Device::new_exported_surface`) |
| `VK_NV_linear_color_attachment` | device, where listed | an opaque handle's surface planes in place whose `LINEAR` tiling renders as a linear colour attachment alone, through the linear-attachment feature below |
| `VK_EXT_device_fault` | device, where listed | a lost device's fault report, read once at its first loss (`DeviceLoss::fault`), with each queue's last command buffers (`DeviceFault::recent`), through the fault-report feature below |
| `VK_EXT_pipeline_robustness` | device, where listed | a kernel's buffers bound as storage buffers of set 0, contained by its pipeline's robust buffer access 2, through the pipeline-robustness feature below (Bound kernel buffers) |
| `VK_KHR_maintenance5` | device, where listed | the granularity of a render pass's area (`Device::render_area_granularity`), and the usage flag of an indirect command buffer's preprocess buffers (`VkBufferUsageFlags2CreateInfoKHR`), through the maintenance feature below (Render area granularity) |
| `VK_KHR_maintenance8` | device, where listed | a sample at a texel offset the shader computes, with the offset as the sample's own `Offset` operand, through the optional feature `maintenance8` below |
| `VK_EXT_extended_dynamic_state` | device, where listed | no state and no form of the runtime's: every render pipeline's dynamic state is Vulkan 1.3's. Enabled, with the extended-dynamic-state feature below, for a driver that keys work of its own on it (Extended dynamic state, below) |
| `VK_EXT_sample_locations` | device, where listed | a render pass's sample positions (`RenderPassDescriptor::sample_positions`), as the dynamic sample locations of pipelines made for them, where its properties hold what `Device::programmable_sample_positions_supported` asks; it has no feature |
| `VK_EXT_custom_border_color` | device, where reported from the image | Vulkan requires it of a device that enables the border swizzle below; none of its features is enabled |
| `VK_EXT_border_color_swizzle` | device, where reported from the image | an opaque-black border sampled through a view whose component mapping is not the identity, defined and read through that mapping (Border swizzle, below) |
| `VK_EXT_device_generated_commands` | device, with indirect command buffers | an indirect command buffer's execution, through `deviceGeneratedCommands`, enabled where the device reports it with the limits an execution needs (Indirect command buffers, above) |
| `VK_KHR_fragment_shader_barycentric` | device, where reported | a fragment function's `[[barycentric_coord]]`, through the barycentric feature below; `Device::extensions` names it only where that feature is enabled |
| `VK_EXT_mesh_shader` | device, with the mesh stages | Metal's object and mesh functions, as task and mesh shaders, through the mesh-stage features below (Mesh stages, below); `Device::extensions` names it only with all three |
| `VK_KHR_pipeline_library` | device, with pipeline libraries | pipeline libraries, which the extension below requires (Pipeline libraries, below) |
| `VK_EXT_graphics_pipeline_library` | device, with pipeline libraries | every render content's `VkPipeline`s as fast links of the content's graphics pipeline libraries, through the pipeline-library feature below (Pipeline libraries, below); `Device::extensions` names both only with the feature and both properties |
| `VK_EXT_provoking_vertex` | device, where listed with its last vertex, chosen per pipeline | a primitive's flat inputs read from its last vertex (`RenderCommandEncoder::set_provoking_vertex_mode`), through the provoking-vertex feature below (Provoking vertex, below); `Device::extensions` names it only with the feature and its property |

### Features

| Feature | Structure | Used for |
|---|---|---|
| `bufferDeviceAddress` | `VkPhysicalDeviceVulkan12Features` | a buffer's `gpuAddress` is its device address, used directly by shaders |
| `shaderInt64` | `VkPhysicalDeviceFeatures` | 64-bit addresses in shaders |
| `runtimeDescriptorArray` | `VkPhysicalDeviceVulkan12Features` | one descriptor array per image class: sampled textures, read-write textures, samplers |
| `descriptorBindingPartiallyBound` | `VkPhysicalDeviceVulkan12Features` | array slots that hold nothing |
| `descriptorBindingUpdateUnusedWhilePending` | `VkPhysicalDeviceVulkan12Features` | writing a new slot while work that uses the array runs |
| `descriptorBindingSampledImageUpdateAfterBind` | `VkPhysicalDeviceVulkan12Features` | the sampled-texture and sampler arrays |
| `descriptorBindingStorageImageUpdateAfterBind` | `VkPhysicalDeviceVulkan12Features` | the read-write texture array |
| `shaderSampledImageArrayDynamicIndexing` | `VkPhysicalDeviceFeatures` | indexing the sampled-texture and sampler arrays by a `gpuResourceID` |
| `shaderStorageImageArrayDynamicIndexing` | `VkPhysicalDeviceFeatures` | indexing the read-write texture array by a `gpuResourceID` |
| `shaderSampledImageArrayNonUniformIndexing` | `VkPhysicalDeviceVulkan12Features` | a `gpuResourceID` that differs between threads |
| `shaderStorageImageArrayNonUniformIndexing` | `VkPhysicalDeviceVulkan12Features` | a `gpuResourceID` that differs between threads |
| `descriptorBindingUniformTexelBufferUpdateAfterBind` | `VkPhysicalDeviceVulkan12Features` | the read texture-buffer array |
| `descriptorBindingStorageTexelBufferUpdateAfterBind` | `VkPhysicalDeviceVulkan12Features` | the written texture-buffer array |
| `shaderUniformTexelBufferArrayDynamicIndexing` | `VkPhysicalDeviceVulkan12Features` | indexing the read texture-buffer array by a `gpuResourceID` |
| `shaderStorageTexelBufferArrayDynamicIndexing` | `VkPhysicalDeviceVulkan12Features` | indexing the written texture-buffer array by a `gpuResourceID` |
| `shaderUniformTexelBufferArrayNonUniformIndexing` | `VkPhysicalDeviceVulkan12Features` | a texture buffer's `gpuResourceID` that differs between threads |
| `shaderStorageTexelBufferArrayNonUniformIndexing` | `VkPhysicalDeviceVulkan12Features` | a texture buffer's `gpuResourceID` that differs between threads |
| `shaderStorageImageWriteWithoutFormat` | `VkPhysicalDeviceFeatures` | writes to array elements of any pixel format |
| `nullDescriptor` | `VkPhysicalDeviceRobustness2FeaturesEXT` | every texture element no texture owns: a nil, freed or unowned index reads zeros, sizes 0 and drops writes, as Metal's nil texture does. The robust buffer access beside it stays off |
| `samplerAnisotropy` | `VkPhysicalDeviceFeatures` | a sampler state's `maxAnisotropy`, which the device's own filter takes |
| `shaderStorageImageExtendedFormats` | `VkPhysicalDeviceFeatures` | a read-write texture of a format Vulkan lists among the storage image extended formats (`RG16Float`, `RG11B10Float`, `R8Unorm` and the rest), declared with its format where a shader reads it; Vulkan 1.4 and Roadmap 2022 require it |
| `samplerMirrorClampToEdge` | `VkPhysicalDeviceVulkan12Features` | a sampler state's `MTLSamplerAddressModeMirrorClampToEdge`; Vulkan 1.4 and Roadmap 2022 require it |
| `shaderImageGatherExtended` | `VkPhysicalDeviceFeatures` | a gather at an offset the shader computes; Vulkan 1.4 requires it |
| `shaderInt16` | `VkPhysicalDeviceFeatures` | `short` and `ushort` in shaders |
| `shaderInt8` | `VkPhysicalDeviceVulkan12Features` | `char` and `uchar` in shaders |
| `storageBuffer16BitAccess` | `VkPhysicalDeviceVulkan11Features` | 16-bit values in buffers |
| `storageBuffer8BitAccess` | `VkPhysicalDeviceVulkan12Features` | 8-bit values in buffers |
| `scalarBlockLayout` | `VkPhysicalDeviceVulkan12Features` | buffer and push-constant blocks laid out as Metal lays them, where std430 cannot |
| `uniformBufferStandardLayout` | `VkPhysicalDeviceVulkan12Features` | uniform blocks in std430 layout |
| `vulkanMemoryModel` | `VkPhysicalDeviceVulkan12Features` | the translator's atomics and barriers |
| `vulkanMemoryModelDeviceScope` | `VkPhysicalDeviceVulkan12Features` | atomics and barriers of device scope |
| `subgroupSizeControl` | `VkPhysicalDeviceVulkan13Features` | a kernel's SIMD groups at Metal's width of 32, where the device lists compute in `requiredSubgroupSizeStages` |
| `computeFullSubgroups` | `VkPhysicalDeviceVulkan13Features` | a kernel's subgroups required full, so each SIMD group is one subgroup |
| `robustImageAccess` | `VkPhysicalDeviceVulkan13Features` | an image write or atomic out of range dropped and a read out of range zero, with no guard in the shader |
| `robustImageAccess2` | `VkPhysicalDeviceRobustness2FeaturesEXT` | an image read or fetch out of range, past the view's levels included, answering Metal's texel (zero, alpha 1 for a format without alpha), with no check in the shader; a texel buffer's read is still checked in the shader |
| `independentBlend` | `VkPhysicalDeviceFeatures` | each color attachment of a render pipeline blended by its own state, as Metal's are |
| `fragmentStoresAndAtomics` | `VkPhysicalDeviceFeatures` | a fragment function's writes and atomics on device memory |
| `logicOp` | `VkPhysicalDeviceFeatures` | a render pipeline's logic operation (private render state), the device's own; without it the state is refused (Known gaps of render encoders) |
| `bresenhamLines` | `VkPhysicalDeviceLineRasterizationFeaturesEXT` | a line drawn by Metal's rule, the pixels whose diamond it exits (`VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT`), where Vulkan's default rule is the device's own: the rectangle of the line's width on a device whose `strictLines` is set (lavapipe, NVIDIA's driver); Vulkan 1.4 requires it |
| `fullDrawIndexUint32` | `VkPhysicalDeviceFeatures` | an indexed draw's 32-bit indices past `2^24 - 1`; Vulkan 1.4 and Roadmap 2022 require it |
| `imageCubeArray` | `VkPhysicalDeviceFeatures` | a cube array texture and a view as one, a cube array image view; Vulkan 1.4 and Roadmap 2022 require it |
| `depthBiasClamp` | `VkPhysicalDeviceFeatures` | a depth bias's clamp (`set_depth_bias`), the device's own; Vulkan 1.4 and Roadmap 2022 require it |
| `drawIndirectFirstInstance` | `VkPhysicalDeviceFeatures` | an indirect draw's base instance, which the GPU reads from Metal's arguments; Vulkan 1.4 requires it |
| `depthClamp` | `VkPhysicalDeviceFeatures` | the depth clip mode `Clamp` (`set_depth_clip_mode`), a pipeline's depth clamp, the device's own; Vulkan 1.4 and Roadmap 2022 require it |
| `shaderClipDistance` | `VkPhysicalDeviceFeatures` | a vertex or post-tessellation vertex function's `[[clip_distance]]` |
| `tessellationShader` | `VkPhysicalDeviceFeatures` | a post-tessellation vertex function's patches, drawn through the device's tessellator |
| `shaderTessellationAndGeometryPointSize` | `VkPhysicalDeviceFeatures` | a post-tessellation vertex function's `[[point_size]]`; without it the device draws every such point at size 1 |
| `shaderOutputLayer` | `VkPhysicalDeviceVulkan12Features` | a vertex function's `[[render_target_array_index]]`, stored to `Layer` in every pass; every venue's driver reports it (RADV on the 780M, the RX 550 and the RX 7900 XTX, NVIDIA's on the RTX 3090 and RTX 2080, lavapipe, KosmicKrisp on the M3 Max, and the UHD 630's Windows driver, a Vulkan 1.3 device) |
| `multiViewport` | `VkPhysicalDeviceFeatures` | several viewports and scissor rectangles (`set_viewports`, `set_scissor_rects`); every venue's driver reports it |
| `shaderOutputViewportIndex` | `VkPhysicalDeviceVulkan12Features` | a vertex function's `[[viewport_array_index]]`, stored to `ViewportIndex`; every venue's driver reports it |
| `largePoints` | `VkPhysicalDeviceFeatures` | a draw of points at the `[[point_size]]` its vertex function writes, up to the device's `pointSizeRange`; without it a device draws only points of size 1.0; Vulkan 1.4 and Roadmap 2022 require it |
| `sampleRateShading` | `VkPhysicalDeviceFeatures` | a fragment function that reads its `[[sample_id]]`, or an interpolant at a sample, run once per covered sample as Metal runs it; Vulkan 1.4 requires it |
| `vertexPipelineStoresAndAtomics` | `VkPhysicalDeviceFeatures` | a vertex or post-tessellation vertex function's writes and atomics on device memory |
| `occlusionQueryPrecise` | `VkPhysicalDeviceFeatures` | a `Counting` visibility result (`set_visibility_result_mode`), a precise occlusion query's count; Roadmap 2022 requires it, and every venue's device profile reports it |
| `multiview` | `VkPhysicalDeviceVulkan11Features` | Vulkan 1.1 requires it; the translator's multiview forms |
| `shaderDrawParameters` | `VkPhysicalDeviceVulkan11Features` | a vertex function's `[[base_vertex]]` and `[[base_instance]]` as the draw's own `BaseVertex` and `BaseInstance`, and a post-tessellation vertex function's `[[base_instance]]` as the synthesized vertex stage's `BaseInstance`, which the control stage hands on, so no draw pushes its bases; Vulkan 1.1 requires it where the device lists `VK_KHR_shader_draw_parameters`, Roadmap 2024 of every device |
| `shaderSubgroupExtendedTypes` | `VkPhysicalDeviceVulkan12Features` | SIMD-group operations on 8-, 16- and 64-bit values; Vulkan 1.2 requires it |
| `shaderDemoteToHelperInvocation` | `VkPhysicalDeviceVulkan13Features` | a discarded fragment demoted to a helper, so its quad's derivatives stay defined; Vulkan 1.3 requires it |
| `shaderTerminateInvocation` | `VkPhysicalDeviceVulkan13Features` | a fragment's termination; Vulkan 1.3 requires it |
| `shaderZeroInitializeWorkgroupMemory` | `VkPhysicalDeviceVulkan13Features` | threadgroup memory zeroed at its declaration where the translator zeroes it; Vulkan 1.3 requires it |
| `timelineSemaphore` | `VkPhysicalDeviceVulkan12Features` | submission and completion |
| `hostQueryReset` | `VkPhysicalDeviceVulkan12Features` | a command buffer's timestamp and occlusion queries reset on the host as it retires |
| `synchronization2` | `VkPhysicalDeviceVulkan13Features` | barriers, layout changes and submission |
| `maintenance4` | `VkPhysicalDeviceVulkan13Features` | nothing of the runtime's own; Vulkan 1.3 requires it, and the translator's description states it enabled, so its modules are valid under it (`spirv-val --allow-localsizeid`) |
| `dynamicRendering` | `VkPhysicalDeviceVulkan13Features` | render passes |
| `pipelineCreationCacheControl` | `VkPhysicalDeviceVulkan13Features` | a kernel past the stage bound created from its helper's cache data alone, never compiled in the process (Kernels past the stage bound); Vulkan 1.3 requires it |

### Portability features

A device that lists `VK_KHR_portability_subset` may offer less than Vulkan defines. The floor asks
such a device for these, and device creation enables them; a device that does not list the
extension offers each of them by Vulkan's definition and is not asked.

| Portability feature | Structure | Used for |
|---|---|---|
| `imageViewFormatSwizzle` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | a texture view's component mapping: its format's and Metal's swizzle |
| `imageViewFormatReinterpretation` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | a texture view (`newTextureViewWithPixelFormat:`) in a format of other components, or of other bits in each, than its image's |
| `mutableComparisonSamplers` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | the comparison sampler array, which takes each sampler state's sampler as it is made |
| `multisampleArrayImage` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | `MTLTextureType2DMultisampleArray` |
| `imageView2DOn3DImage` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | a 3D texture's depth plane as a colour attachment: a 2D view of a 2D-array-compatible 3D image |

The floor asks for none of the portability features below. Device creation enables each where a
device that lists the extension states it, and the translator's description states it enabled. A
device that lists the extension and does not state one has it withheld, and the translator takes
its form without it.

| Stated portability feature | Structure | Used for |
|---|---|---|
| `constantAlphaColorBlendFactors` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | a colour channel's `BlendAlpha` or `OneMinusBlendAlpha` blend factor |
| `vertexAttributeAccessBeyondStride` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | a vertex attribute whose offset and size pass its layout's stride, fetched by the device's vertex input |
| `samplerMipLodBias` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | a sampler state's nonzero level-of-detail bias, added by the device's sampler |
| `shaderSampleRateInterpolationFunctions` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | a fragment input interpolated by Metal's interpolant functions (`InterpolationFunction`) |
| `separateStencilMaskRef` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | unequal front and back stencil reference values with culling off (`setStencilFrontReferenceValue:backReferenceValue:`) |
| `pointPolygons` | `VkPhysicalDevicePortabilitySubsetFeaturesKHR` | triangles filled as points |

### Step rates

Metal's per-instance step at a rate above 1 has one form, a vertex binding's divisor. Where the
device lists `VK_KHR_vertex_attribute_divisor` or `VK_EXT_vertex_attribute_divisor` and reports
the feature below, device creation enables them, and the translator builds the step where the rate is within
`maxVertexAttribDivisor`. Elsewhere it refuses the step at creation (`VertexStepRate`), but for
a state made for indirect command buffers, whose shader divides the instance index itself. Where
the device does not report `supportsNonZeroFirstInstance` (the EXT has no such property, and
its devices take `firstInstance` 0 alone), a draw through a state with such a divisor at a base
instance other than 0 is refused (render encoders' known gaps); no other feature or answer
changes.

| Step-rate feature | Structure | Used for |
|---|---|---|
| `vertexAttributeInstanceRateDivisor` | `VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR` | a vertex binding's divisor other than 1 |

### Min-LOD clamps

A sample's `min_lod_clamp` other than 0 has one form, SPIR-V's `MinLod` image operand. Where the
device reports the feature below, device creation enables it, and the translator builds the
sample; elsewhere it refuses the function at creation, an `Error::Translation` naming
`MinLodClamp` and `shaderResourceMinLod` (Known gaps of render pipeline states).

| Min-LOD feature | Structure | Used for |
|---|---|---|
| `shaderResourceMinLod` | `VkPhysicalDeviceFeatures` | a sample's `min_lod_clamp`, the device's own level-of-detail clamp |

### Fill modes

The triangle fill mode `Lines` has one form, a pipeline's `polygonMode` `LINE`, and the one of raw
value 2 (`TriangleFillMode::Points`), which no SDK header declares and Apple's OpenGL sends, one
form, `POINT`. Where the device reports the feature below, device creation enables it, and the
render encoder sets either mode; on a portability-subset device `POINT` also asks its
`pointPolygons`, and a mesh function's triangles and a patch's ask `maintenance5`, which sizes a
point whose module writes no size 1 pixel. Elsewhere `set_triangle_fill_mode` refuses `Lines`,
`Gap::Draw` of `DrawKind::FillMode` (Known gaps of render encoders), and draws raw value 2 as `Fill`
(docs/API.md, accepted differences). `Device::supports_triangle_fill_mode` answers for each mode.

| Fill-mode feature | Structure | Used for |
|---|---|---|
| `fillModeNonSolid` | `VkPhysicalDeviceFeatures` | the triangle fill mode `Lines`, each triangle's edges drawn as lines, and the one of raw value 2, its vertices drawn as points |

### Alpha to one

A render pipeline's `alphaToOneEnabled` is the pipeline's own `alphaToOneEnable`, which replaces
the image's alpha channel after the fragment function has run. Colour 0's format decides alone
where that is not Metal's alpha: the extended-range formats and the formats held as an integer
word, whose texel the function computes, `ARGB8Unorm`, whose alpha the image holds in red, and
`A8Unorm` held in `R8_UNORM`. There the fragment function takes its alpha as 1 before it converts,
rotates or blends, the blend factors are those of a source alpha of 1, and the pipeline needs no
feature. At every other format, where
the device reports the feature below, device creation enables it, and the translator builds the
state; elsewhere it refuses the state at creation, an `Error::Translation` naming `AlphaToOne` and
`alphaToOne` (Known gaps of render pipeline states).

| Alpha-to-one feature | Structure | Used for |
|---|---|---|
| `alphaToOne` | `VkPhysicalDeviceFeatures` | a render pipeline's `alphaToOneEnabled`, each sample's alpha 1 after the coverage is taken |

### Quad control

A fragment function whose group operations read, combine or count other lanes has one form: its
quads run whole under `RequireFullQuadsKHR`, helpers included, as Metal runs them. Where the
device lists `VK_KHR_shader_quad_control` and reports the feature below, device creation enables
both, and the translator builds the function; elsewhere it refuses the function at creation, an
`Error::Translation` naming `SubgroupOperations` (Known gaps of render pipeline states).

| Quad-control feature | Structure | Used for |
|---|---|---|
| `shaderQuadControl` | `VkPhysicalDeviceShaderQuadControlFeaturesKHR` | a fragment function's quads run whole for its group operations over other lanes |

### Pixel interlock

A fragment function's raster order group on memory the function reads and writes (a buffer, a
texture or an argument buffer's member) has one form: its body runs inside the ordered pixel
interlock (`PixelInterlockOrderedEXT`), after every earlier fragment of its pixel, as Metal orders
the group. Where the device lists `VK_EXT_fragment_shader_interlock` and reports the feature below,
device creation enables both, and the translator builds the function; elsewhere it refuses the
function at creation, an `Error::Translation` naming `RasterOrderGroups` (Known gaps of render
pipeline states). The interlock chooses no other form: a framebuffer fetch, a stencil output, an
imageblock and a blend the function computes take the forms, or the refusals, they take on a device
without it, and a group on a colour attachment alone takes the fetch's own ordering (Known gaps of
render encoders). No other feature of the extension is enabled.

| Pixel-interlock feature | Structure | Used for |
|---|---|---|
| `fragmentShaderPixelInterlock` | `VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT` | a fragment function's raster order groups on memory it reads and writes |

### Barycentrics

A fragment function that reads `[[barycentric_coord]]` has one form: it reads the device's own
weights, `BaryCoordKHR` or `BaryCoordNoPerspKHR`. Where the device lists
`VK_KHR_fragment_shader_barycentric` and reports the feature below, device creation enables both,
and the translator builds the function; elsewhere it enables neither, and the translator refuses
the function at creation, an `Error::Translation` naming `Barycentrics` (Known gaps of render
pipeline states). So `Device::extensions` names the extension only with its feature.

| Barycentric feature | Structure | Used for |
|---|---|---|
| `fragmentShaderBarycentric` | `VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR` | a fragment function's `[[barycentric_coord]]`, read from the device's own weights |

### Limits

The descriptor limits are what the runtime's fixed arrays need: 65,536 sampled textures with their
65,536 second elements, 65,536 storage textures and 65,536 level elements, 65,536 read and 65,536
written texture buffers, and three arrays of 8,000 samplers, one per use (plain, depth comparison,
integer texture): 4,000 indices and 4,000 variant elements each (Set 1 and index grants). A read
texture buffer (a uniform texel buffer) counts against the sampled-image limits and a written one (a
storage texel buffer) against the storage-image limits. Vulkan requires at least 500,000 of each
texture and sampler limit and of the two resource totals on a device that supports
`descriptorIndexing`, as every lab device does. 4,000 is Vulkan's minimum
`maxSamplerAllocationCount`. Of the lab's devices, the least
`maxUpdateAfterBindDescriptorsInAllPools` is 1,048,576 (Intel UHD Graphics 630 on Windows). The
compute limits let a threadgroup take Metal's 1,024 threads in any shape up to 1,024 by 1,024 by 64.
`maxColorAttachments` holds Metal's eight color attachments on every device; Vulkan 1.3 requires 4
of it, and Vulkan 1.4 8. `maxFragmentOutputAttachments` holds a fragment function's output to each
of them; Vulkan 1.3 and 1.4 require 4 of it, and Roadmap 2026 8. A Boolean limit's minimum is 1,
`VK_TRUE`; `timestampValidBits` is the queue family's. No `maxPushConstantsSize` is asked: the push
window, and the pipeline layout's one push range, is the device's `maxPushConstantsSize` up to 256
bytes (`metal2vulkan::device::DeviceProfile::push_window`), at least Vulkan's least, 128, and a
function's fields past it go to a parameter block whose address the window holds. On a device below
256 an indirect command reaches fewer vertex slots (Known gaps of indirect command buffers).

| Limit | Minimum | Used for |
|---|---|---|
| `maxPerStageDescriptorUpdateAfterBindSampledImages` | `196608` | the sampled-texture array with its second elements, and the read texture-buffer array |
| `maxDescriptorSetUpdateAfterBindSampledImages` | `196608` | the sampled-texture array with its second elements, and the read texture-buffer array |
| `maxPerStageDescriptorUpdateAfterBindStorageImages` | `196608` | the storage-texture array with its level elements, and the written texture-buffer array |
| `maxDescriptorSetUpdateAfterBindStorageImages` | `196608` | the storage-texture array with its level elements, and the written texture-buffer array |
| `maxPerStageDescriptorUpdateAfterBindSamplers` | `24000` | the three sampler arrays; the lab's least is 500,000 |
| `maxDescriptorSetUpdateAfterBindSamplers` | `24000` | the three sampler arrays; the lab's least is 500,000 |
| `maxSamplerAllocationCount` | `4000` | Vulkan's minimum: live samplers |
| `maxPerStageUpdateAfterBindResources` | `393216` | the four texture and texture-buffer arrays, the second and level elements among them, in one stage; a fragment stage needs its `maxColorAttachments` more |
| `maxUpdateAfterBindDescriptorsInAllPools` | `417216` | all seven arrays; the lab's least is 1,048,576 |
| `maxComputeWorkGroupInvocations` | `1024` | Metal's most threads per threadgroup |
| `maxComputeWorkGroupSize[0]` | `1024` | a threadgroup's width |
| `maxComputeWorkGroupSize[1]` | `1024` | a threadgroup's height |
| `maxComputeWorkGroupSize[2]` | `64` | a threadgroup's depth; a deeper one runs as one row |
| `timestampComputeAndGraphics` | `1` | GPU times of command buffers |
| `standardSampleLocations` | `1` | Metal's sample positions: those of 1, 2, 4 and 8 samples are Vulkan's standard locations |
| `timestampValidBits` | `36` | GPU times of command buffers |
| `maxColorAttachments` | `8` | every color attachment of a render pass descriptor |
| `maxFragmentOutputAttachments` | `8` | a fragment function's output to every color attachment |

### Queue family and memory types

The runtime submits to the first queue family with `VK_QUEUE_GRAPHICS_BIT` and
`VK_QUEUE_COMPUTE_BIT` (`floor::Capabilities::queue_family`). It allocates buffers from three memory
types, each the first with its flags that a buffer of `floor::BUFFER_USAGE` can use: every buffer
usage Vulkan 1.3 defines, and device addresses. Of the types with Shared's flags, the first that is
also host-coherent is taken where the device has one; where the type taken is not, the runtime
flushes and invalidates Shared memory (Shared memory's coherence). Vulkan guarantees such a buffer a device-local
type, so of the three only Shared and the ring can be missing on a conforming device. Vulkan answers which memory types a buffer can use
only for a created device, so `PhysicalDevice::check` finds a type with each set of flags, and
`Device::new` chooses on the device (`Device::memory_types` answers `floor::MemoryTypes`). A device
without one is refused with `floor::Missing::MemoryType`, which names the flags it lacks and every
memory type the device offers buffers, by index and flags: from `PhysicalDevice::check`, every type
the device lists.

| Memory type | Flags | Used for |
|---|---|---|
| Private | `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` | Private storage, which only the GPU reads and writes |
| Shared | `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`, `VK_MEMORY_PROPERTY_HOST_CACHED_BIT` | Shared storage, which the host maps and reads |
| ring | `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`, `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`, `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` | the parameter ring and the zero source, which the host writes with no flush and the GPU reads |

Where the device also lists a memory type carrying `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT`
without `HOST_VISIBLE` or `PROTECTED`, eligible standalone `Memoryless` render-target attachments
take a dedicated allocation from that type, preferring a device-local one (Textures, Known gaps of
textures).

Vulkan's device type, not the Shared type's flags, decides a Managed buffer's form: on a device
that is neither integrated nor a CPU, shaders reach a device copy in Private memory (Memory blocks
and buffers). A 780M's Shared type lacks `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`, and its Managed
buffers are their Shared ranges all the same.

On a discrete GPU the Shared type is system memory, as Metal keeps a shared resource on a discrete
Mac's GPU: shaders read a Shared buffer across the host link, and Private and Managed storage put
the GPU's bytes in device-local memory. A kernel reading 64 MiB of a buffer once, in order, took
this GPU time (the median of 10 runs, in each of two passes):

| GPU | Shared | Private |
|---|---|---|
| RTX 3090 | 33,720 µs (2.0 GB/s) | 160 µs |
| RTX 2080 | 33,783 µs (2.0 GB/s) | 340 µs |
| RX 550 | 23,117 µs (2.9 GB/s) | 1,654 µs |
| RX 7900 XTX | 9,320 µs (7.2 GB/s) | 162 to 249 µs |

A kernel reading 64 MiB and writing 64 MiB once, in order (`scale_offset`, one thread a
16-byte vector each way), with both buffers Shared or both Private, took this GPU time (the
mean of two processes' median runs), the rate counting the bytes read and written:

| GPU | Shared | Private | Shared over Private |
|---|---|---|---|
| RX 7900 XTX | 11,528 µs (11.6 GB/s) | 167 µs | 69 times |
| RTX 3090, two hosts | 40,201 and 50,426 µs (3.3 and 2.7 GB/s) | 160 µs | 252 and 316 times |
| RTX 2080 | 50,383 µs (2.7 GB/s) | 343 µs | 147 times |
| RX 550 | 33,172 µs (4.0 GB/s) | 1,653 µs | 20 times |

A 3x3 filter over a 1920x1080 image of `float4` texels in a buffer (`binomial3x3`, one thread a
texel, nine reads and one write) took 2.8 ns a thread with Shared buffers on the RX 7900 XTX, 8.3
on the RX 550, 10.0 and 12.5 on the RTX 3090 and 12.3 on the RTX 2080, against 0.015 to 0.40 ns
with Private: 20 times (RX 550) to 305 times (RTX 3090) the Private time.

Scattered reads widen the gap (RTX 3090: 2.9 s against 5.1 ms for the same 64 MiB). The
device-local host-visible type is no alternative: the host reads it at 18 MB/s (RX 7900 XTX) and
37 MB/s (RX 550), against about 5,500 MB/s from the Shared type, and where resizable BAR is off it
is a 246 MiB heap (both NVIDIA boards above).

The replay streams recorded on a discrete GPU bind no Shared buffer. Their buffers are Managed,
apart from 1.8 to 3% Private, so the host link's rate above is not on their path.

### Chosen by a query

A device's answer chooses one of two forms for each of these: 16-bit floats, storage-image reads
without a format, 64-bit atomics, 64-bit floats, SIMD groups, run-time texel offsets, dual-source
blending, the width of lines, clock calibration, and unified image layouts (every image at home in
the general layout where the device has them, else in its use's layout, with the moves between;
Image layouts, below). Beside them, a device without the attachment feedback loop reads an
attachment of its own pass in place through an input attachment where the read is at the fragment's
own pixel, and through a copy otherwise, which is a known gap (Known gaps of render encoders); its
in-place colour reads see the colour writes of earlier primitives of their own draw where the device
lists `VK_EXT_rasterization_order_attachment_access` and reports
`rasterizationOrderColorAttachmentAccess`, and those of earlier draws alone elsewhere (Attachment
reads, below). A kernel reaches its buffers through storage buffers of set 0 where the device
answers that form's query and at their addresses elsewhere (Bound kernel buffers below), and a
render content's `VkPipeline`s are fast links of a front and a back library where the device answers
that form's query and whole elsewhere (Pipeline libraries below). `floor::Capabilities` holds each
answer the floor reads, and the features and extensions to enable: the floor's, and each optional
one the device has.

| Feature | Queries | Used for |
|---|---|---|
| Clock calibration | `VK_KHR_calibrated_timestamps`, else `VK_EXT_calibrated_timestamps`, listed, with its own `vkGetPhysicalDeviceCalibrateableTimeDomainsKHR` (or the EXT's) holding both of `floor::TIME_DOMAINS` | GPU times placed by a calibration read as the device starts and again at a completion once 100 ms have passed; on a device whose query qualifies neither, by its completions, whose times may trail the GPU's and cross (Queues, command buffers and events: Known gaps) |
| SIMD groups | `minSubgroupSize`, `maxSubgroupSize` and `requiredSubgroupSizeStages` (`VkPhysicalDeviceVulkan13Properties`); `subgroupSupportedStages` and `subgroupSupportedOperations` (`VkPhysicalDeviceVulkan11Properties`); `shaderMaximalReconvergence` (`VK_KHR_shader_maximal_reconvergence`) and `shaderSubgroupUniformControlFlow` (`VK_KHR_shader_subgroup_uniform_control_flow`) | the translator's choice of how a kernel's SIMD groups run (its tier), and their reconvergence mode: maximal where offered, else subgroup-uniform control flow where offered |

The others, but unified image layouts, are one feature each:

| Optional feature | Structure | Used for |
|---|---|---|
| `shaderFloat16` | `VkPhysicalDeviceVulkan12Features` | `half` arithmetic on the device's 16-bit instructions. The entry declares those of 16-bit `RoundingModeRTE`, `DenormPreserve` and `SignedZeroInfNanPreserve` the device offers (`VkPhysicalDeviceVulkan12Properties`) and its independence properties allow, the third without the first only for an operation that is not fast; without the first the rounding's direction is the device's (`PrecisionNote::NativeHalfConversion`), without the second a half denormal may flush to zero (`PrecisionNote::DeviceHalfDenormals`), without the third a zero's sign, an infinity and a NaN are the device's under an operation that is not fast (`PrecisionNote::DeviceSignedZeroInfNan`) |
| `shaderStorageImageReadWithoutFormat` | `VkPhysicalDeviceFeatures` | reads of read-write textures of any format; where it is false, each format's `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT` answers |
| `shaderBufferInt64Atomics` | `VkPhysicalDeviceVulkan12Features` | 64-bit atomics on buffers |
| `shaderSharedInt64Atomics` | `VkPhysicalDeviceVulkan12Features` | 64-bit atomics on threadgroup memory |
| `shaderFloat64` | `VkPhysicalDeviceFeatures` | 64-bit floats |
| `shaderMaximalReconvergence` | `VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR` | SIMD groups that reconverge as Metal's do |
| `shaderSubgroupUniformControlFlow` | `VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR` | SIMD groups' reconvergence where maximal reconvergence is not offered |
| `maintenance8` | `VkPhysicalDeviceMaintenance8FeaturesKHR` | a sample at a texel offset the shader computes, with the offset as the sample's own `Offset` operand; where it is false, the sample branches over the offset's values, each branch with its value as `ConstOffset`, which costs compile time (Known gaps of pipeline states) |
| `dualSrcBlend` | `VkPhysicalDeviceFeatures` | a fragment's second output for colour attachment 0, either Metal's `[[color(0), index(1)]]` for `Source1` factors or an output the translator adds for `ARGB8Unorm`, `BGR10_XR` or `BGRA10_XR`. Without it, a blend requiring that added output on either linear XR format runs in the fragment function (Known gaps of textures). Other states that require a second output are refused (Known gaps of render pipeline states) |
| `wideLines` | `VkPhysicalDeviceFeatures` | lines at the encoder's line width (`set_line_width`), at most the widest of `lineWidthRange`, as dynamic state of the pipelines that draw lines; without it every line draws 1 pixel wide (Render encoders) |

`sparseBinding` (`VkPhysicalDeviceFeatures`) chooses no form: device creation enables it only
where the device offers imports over several dma-bufs (`Device::import_dma_bufs`, Imported
blocks), and only the imports of dma-bufs make a sparse buffer. Elsewhere that call refuses.

### Attachment reads

A draw that reads, through a texture, an attachment its own pass renders (Metal's read of a render
target) is built on every device: the floor's limits above hold the sampled-texture array's second
elements (`floor::Capabilities::attachment_reads` is always true). The draw reads through the
attachment feedback loop where the device also lists the three extensions marked "with the feedback
loop" above and reports the three features below, which device creation then enables, and none of
them otherwise (`floor::Capabilities::feedback_loop`). A device without them, one that lists the
layout's extension alone, or the loop's two without `VK_KHR_dynamic_rendering_local_read`,
included, renders every pass through a render pass object, and reads an attachment of its pass in
place through the subpass's input attachment where the read is at the fragment's own pixel
(Render encoders, "In place, on a device without the feedback loop"), and through a copy of the
image into its shadow otherwise (Render encoders), a known gap. No Windows driver was read for the
three extensions.

| Attachment-read feature | Structure | Used for |
|---|---|---|
| `attachmentFeedbackLoopLayout` | `VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT` | the feedback layout and usage |
| `attachmentFeedbackLoopDynamicState` | `VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT` | the loop's enable as dynamic state, set by each draw |
| `dynamicRenderingLocalRead` | `VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR` | a barrier inside a dynamic rendering, by region, before a read through the loop at the fragments' own pixels, and before a write after one |

On a device without the feedback loop that lists `VK_EXT_rasterization_order_attachment_access`
and reports the feature below, device creation enables the extension and that feature, never the
extension's depth and stencil features (`floor::Capabilities::raster_order`): the own inputs
subpass takes `VK_SUBPASS_DESCRIPTION_RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_BIT_EXT` and its
pipelines the matching colour-blend flag, so an in-place colour read sees the colour writes of
earlier primitives of its own draw at its pixel, as Metal orders a `[[color(n)]]` read (Render
encoders, "In place, on a device without the feedback loop"). A device without them orders such a
read after earlier draws alone (Known gaps of render encoders).

| Rasterization-order feature | Structure | Used for |
|---|---|---|
| `rasterizationOrderColorAttachmentAccess` | `VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT` | order reads of colour input attachments within a draw |

On a device with the feedback loop that lists `VK_EXT_shader_tile_image`, reports its colour read
feature and reports `shaderTileImageCoherentReadAccelerated` (that device's preference for
coherent tile-image reads), device creation enables the extension and the feature
(`floor::Capabilities::tile_image_color_read`), and a fragment function's colour read takes the
attachment's tile image (Render encoders, "In place through tile images"); a device without one
of them, or without the loop, enables neither and reads as above. Neither
`shaderTileImageReadFromHelperInvocation` nor `shaderTileImageReadSampleFromPixelRateInvocation`
chooses anything: every such read notes its helper invocations alike, and a multisampled read is
per sample.

| Tile-image query | Structure | Used for |
|---|---|---|
| `shaderTileImageColorReadAccess` | `VkPhysicalDeviceShaderTileImageFeaturesEXT` | the `TileImageColorReadAccessEXT` capability, enabled where the device takes the form |
| `shaderTileImageCoherentReadAccelerated` | `VkPhysicalDeviceShaderTileImagePropertiesEXT` | read, never enabled: a device that answers false keeps the feedback loop's form |

### Image layouts

Where the device lists `VK_KHR_unified_image_layouts` and reports `unifiedImageLayouts`, device
creation enables the extension and that feature, never `unifiedImageLayoutsVideo`
(`floor::Capabilities::unified_layouts`), and every image's home is the general layout, except an
`RGB10A8_2P_XR10` render target's alpha plane at home in the feedback layout on a device with the
attachment feedback loop (Render encoders): a pass, a blit, a copy and a staging write use an image
in its home, with no move out and back (Textures). A device
without either enables neither, and each image's home is its use's own layout (shader-read-only,
depth and stencil read-only, the attachment layout or general), with those moves (`Metrics::home_moves` counts them). On both,
a read through the attachment feedback loop moves the image to the feedback layout, never through
`VkAttachmentFeedbackLoopInfoEXT`, a drawable moves to the present layout, and an image moves from
the undefined layout at its first use and where its contents are discarded. The barriers that order
an image's uses stay where nothing moves, of the general layout alone: among them the barrier at a
pass's end that orders what the pass rendered before the pass's own copies, draws and dispatches
after its rendering (a resolve image's copy into its bytes, a stand-in's copy into its plane, the
store of an `RGB8_444_2P` or `RGB8_420_2P` attachment into its planes, the latter's two
renderings, luma then chroma, both after it, and the store kernel's dispatch of a `YCBCR8_420_2P`,
`YCBCR8_444_2P` or `YCBCR10_420_2P` attachment into its planes), and the barrier after each of a pass's own renderings into such an
attachment's image of floats before its rendering (a `Load`'s draw, and a stored `Clear`'s clear of
the band past the pass's smaller attachment).

| Unified-layout feature | Structure | Used for |
|---|---|---|
| `unifiedImageLayouts` | `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR` | the general layout as every image's home |

### Capture and replay

Where the device reports `bufferDeviceAddressCaptureReplay` and its driver is not one of the
driver-bug row `floor::DriverBug::CaptureReplay`, device creation enables the feature
(`floor::Capabilities::buffer_device_address_capture_replay`), every allocation of the pool and its
buffer are made with the capture-replay flags, and a block of the pool can be taken again at its
device address in a later process (Replaying a block's address). A device without either makes its
memory without the flags, and refuses a replay.

Where it is enabled, the device's external buffer query
(`vkGetPhysicalDeviceExternalBufferProperties`) for a dma-buf and a buffer with
`VK_BUFFER_CREATE_SPARSE_BINDING_BIT` and
`VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` decides the same for imports of dma-bufs: where
it answers importable and not dedicated-only, and the granule of such buffers holds (Imported
blocks), `Device::dma_buf_replay_granule` is `Some`, and an import can be made again at its address.
RADV answers so (Mesa 26.2.6, on every card measured); Mesa's Intel driver does not.

The row (`src/driver_bugs.rs`) holds NVIDIA's driver (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`) at every
version. At 620.70.06 and 620.85.02 memory made with the flag was read wrong through a linear image;
the other versions are off because the fault is not ruled out there (Known gaps of memory blocks
has the counts). A second row holds Intel's driver for Windows
(`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`) at every version, where a process's second live device
makes no buffer with the flag. A third holds AMD's proprietary driver
(`VK_DRIVER_ID_AMD_PROPRIETARY`) at every version, where devices are reported lost at addresses that
join ordinary memory's low bits to the flagged memory's high ones; the cause is inferred, and no
minimal repro shows it (Known gaps of memory blocks). `floor::Capabilities::driver_bugs` names the
row. The minimal repro of the first two is
`crates/metal2vulkan-devtools/examples/capture_replay_repro/`, whose `makes` mode is the second
row's.

| Capture-replay feature | Structure | Used for |
|---|---|---|
| `bufferDeviceAddressCaptureReplay` | `VkPhysicalDeviceVulkan12Features` | the pool's allocations, and the sparse buffers dma-bufs are bound into, made so that their device addresses can be asked for again |

### Pipeline libraries

Where the device lists `VK_KHR_pipeline_library` and `VK_EXT_graphics_pipeline_library`, reports
the feature below, and answers `graphicsPipelineLibraryFastLinking` and
`graphicsPipelineLibraryIndependentInterpolationDecoration`
(`VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT`), device creation enables both extensions
and the feature, and none of them otherwise (`floor::PIPELINE_LIBRARY_EXTENSIONS`,
`floor::Capabilities::pipeline_libraries`). That answer chooses the form of every render content's
`VkPipeline`s (Render pipeline states): with it, a content is made as two graphics pipeline
libraries for each `VkPipeline`, a front (the vertex input interface and the pre-rasterization
shaders) and a back (the fragment shader and the fragment output interface), and each
`VkPipeline` is a link of a front and a back with no link-time optimization; without it, each is
made whole. Fast linking is what makes a link cheap ("comparable in cost to recording a command
in a command buffer"), and independent interpolation decorations let a vertex function's outputs
and a fragment function's inputs carry their decorations apart, as the translator states them. It
is not part of the floor: a device without it keeps the whole form. The translator is told of
neither extension nor the feature.

Two rows of the driver-bug table (`src/driver_bugs.rs`, the runtime's one key on a driver's
identity) keep the whole form on drivers that answer yes: AMD's open-source driver (AMDVLK,
`VK_DRIVER_ID_AMD_OPEN_SOURCE`), at every version, where linked libraries draw fragments their
fragment shader demoted, and AMD's proprietary driver (`VK_DRIVER_ID_AMD_PROPRIETARY`), at every
version, where fast-linked libraries hang the GPU queue on multi-pass render-pass-object
workloads (Known gaps of render pipeline states). There
`floor::Capabilities::pipeline_libraries` is false, device creation enables neither extension nor
the feature, and `floor::Capabilities::driver_bugs` names the row
(`floor::DriverBug::PipelineLibraries`). Its minimal repro is
`crates/metal2vulkan-devtools/examples/pipeline_library_repro/`, a Vulkan program with its
shaders' SPIR-V and GLSL.

| Pipeline-library feature | Structure | Used for |
|---|---|---|
| `graphicsPipelineLibrary` | `VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT` | every render content's `VkPipeline`s as fast links of its libraries |

### Provoking vertex

Flat inputs read from a primitive's last vertex have one form, a pipeline's
`provokingVertexMode` `LAST_VERTEX`. Where the device lists `VK_EXT_provoking_vertex`, reports the
feature below and answers `provokingVertexModePerPipeline`
(`VkPhysicalDeviceProvokingVertexPropertiesEXT`), by which pipelines of both modes draw in one
render pass, device creation enables the extension and the feature, never the extension's transform
feedback one, and `Device::supports_provoking_vertex_mode` answers yes. Elsewhere it enables
neither, and `set_provoking_vertex_mode` refuses the last vertex, `Gap::Draw` of
`DrawKind::ProvokingVertex` (Known gaps of render encoders). A pipeline for the first vertex names
no mode, on every device. The translator is told of neither.

| Provoking-vertex feature | Structure | Used for |
|---|---|---|
| `provokingVertexLast` | `VkPhysicalDeviceProvokingVertexFeaturesEXT` | a primitive's flat inputs read from its last vertex |

### Bound kernel buffers

Where the device lists `VK_EXT_pipeline_robustness`, reports the feature below, and its
`maxPerStageUpdateAfterBindResources` holds set 1's arrays of the compute stage with set 0's 31
storage buffers (`floor::kernel_buffers_fit`), device creation enables the feature, and none of
it otherwise. The translator's profile then answers its query from the rest
(`DeviceProfile::binds_kernel_buffers`, docs/API.md section 1): `robustBufferAccess2` and
`robustBufferAccessUpdateAfterBind` supported (`robustBufferAccess2` is not enabled), the
storage-buffer limits of set 0 at 31 or more, and `maxStorageBufferRange` at least
`MAX_BUFFER_LENGTH` plus the buffer base alignment less 1. Where it answers yes:

- every pipeline layout of the device has set 0 of 31 storage buffers, for the compute stage
  (`arrays::buffer_bindings`), which render pipelines share and read none of;
- a kernel reaches each buffer argument through its binding there, but the four kinds of slot that
  keep their address by structure (docs/API.md section 1: a slot a wide pointer, a typed atomic
  or the stage-in fetch reaches, and one bound at a multiple of 4 below its argument's
  alignment). Its compute pipeline is made with `VkPipelineRobustnessCreateInfo` naming robust
  buffer access 2 for storage buffers, under which a load outside a descriptor's range reads
  zero and a store does nothing, so its accesses carry no check in the shader but an atomic's;
- a dispatch describes each bound slot's buffer by its block's `VkBuffer`, from the buffer's
  first byte rounded down to the buffer base alignment through its last (no `VkBuffer` of its
  own, and no copy), and pushes the slot's bytes from there to its bind address
  (`PushField::SlotBindOffset`). A dispatch whose slots' descriptors begin those of the set its
  command buffer wrote last writes none and binds that set only where the Vulkan command buffer
  does not hold it, so a changed bind offset alone is a push word; any other takes a set, writes
  it and binds it. The device's sets are in pools of 256, allocated as the pool is
  made, which command buffers share: a command buffer takes its sets from the pool the device
  hands out from in runs, the first of one set and each next as long as all it took before, up to
  32, so it holds no more sets unused than it wrote and at most 31; it gives them back as it
  retires or drops uncommitted. A pool is free again once every set taken from it is back. The
  device keeps at most 16 free pools besides the one it hands out from and destroys the rest, and
  counts every pool alive (the `buffer_set_pools` gauge). So a device with no pending command
  buffer holds at most 17 pools: 4,352 sets of 31 storage-buffer descriptors, 134,912
  descriptors; on RADV (Mesa's source: 16 bytes of device memory a descriptor, 128 bytes of host
  memory a set) 2.06 MiB of device memory and 0.53 MiB of host memory, and the runtime's own
  4 KiB a pool for its sets' handles and the bindings each names. Pending command buffers hold,
  besides, the pools their sets are of. One lock orders a pool's making, its sets' allocation, the
  takes and give-backs, and a pool's destruction; a set is written only while no pending work
  names it, by the one command buffer that holds it. A write of a set taken again nulls each
  binding the set's last write named a buffer at and it does not write, so a bound set names a
  buffer only where its command buffer keeps it: set 0's bindings are not partially bound, so
  Vulkan counts every buffer a bound set names as used, and the destruction of an earlier command
  buffer's buffer would otherwise leave the command buffer that bound the set invalid
  (`VUID-vkQueueSubmit2-commandBuffer-03874`).

The dispatches by form, and the sets written and held, are counted (Counters). The containment
differs from the address form's by bytes the queries state: before a buffer whose first byte is not
a multiple of 16 (a no-copy buffer), up to 15; past a length that is not a multiple of 4, up to 3
where `robustStorageBufferAccessSizeAlignment` is 4 (RADV, ANV, AMDVLK, KosmicKrisp), none where it
is 1 (NVIDIA). A read there reads those bytes and a write lands in them: the same process's memory,
its own or shared with it by name; past a buffer the consumer placed in a block as
`Device::heap_buffer_size_and_align` answers, the block's padding before the next buffer, zero or
the same device's earlier bytes, never another device's (docs/API.md section 10). A kernel's
`set_bytes` copy has no such bytes past it: its bound, its length rounded up to a multiple of the
larger of `robustStorageBufferAccessSizeAlignment` and 4, is its descriptor's range in this form
and its pushed length in the address form, and the ring zeroes its tail up to that bound, so each
32-bit word that holds a byte of the copy reads as the copy's bytes and zeros on every device, and
nothing past them reads the bytes an earlier command buffer left in its ring chunk. That costs up
to 3 bytes zeroed a copy and a range up to 3 bytes longer. A 64-bit load that straddles the bound
reads as the device checks it: robust buffer access 2 may check it as two 32-bit accesses, its
low word the copy's, or as one, and the address form checks it as one, which reads zero. The test
`pool_reach` reads and writes before and past a buffer between two neighbours of one block, past
those bytes, and finds zero and no write on the Iris Xe (ANV), the Radeon 780M and RX 7900 XTX
(RADV), the RTX 3090 (NVIDIA 620.70.06) and the M3 Max (KosmicKrisp 26.3.1) in this form, and on
the 780M under AMDVLK in the address form.

The Radeon 780M under AMDVLK 2025.Q2.1 reports Vulkan 1.4, where the feature is core, and lists no
`VK_EXT_pipeline_robustness`; the runtime's instance asks Vulkan 1.3, so the device keeps addresses
there. lavapipe (`maxStorageBufferRange` 128 MiB; no dispatch bound in a run there) and the UHD
630's Windows driver 101.2145 (no `VK_EXT_pipeline_robustness`) keep addresses too.

| Pipeline-robustness feature | Structure | Used for |
|---|---|---|
| `pipelineRobustness` | `VkPhysicalDevicePipelineRobustnessFeaturesEXT` | a compute pipeline's robust buffer access 2 for its storage buffers, whatever the device enables |

### Constant views

Where a device binds kernel buffers, a kernel the runtime lowers reads its constant-space buffer
arguments through uniform buffers of set 0 (`Core::constant_views`) where the translator's profile
answers `DeviceProfile::binds_constant_buffers` (docs/API.md section 1: the uniform-buffer limits
of set 0 at 31 or more, `maxPerStageResources` at 62 or more, and
`minUniformBufferOffsetAlignment` and `robustUniformBufferAccessSizeAlignment` each at most 64
bytes) and `maxPerStageUpdateAfterBindResources` holds set 1's arrays with set 0's 31 storage
buffers and 31 uniform buffers past them (`Capabilities::constant_views`). There:

- set 0 has 62 bindings, the 31 storage buffers and a uniform buffer at `31 + place` for each;
  a kernel reads through a uniform buffer each constant-space argument it only reads, with no
  ordered or atomic access, that is not a visible-function table, and that every access reaches
  at a constant offset at or past the argument's address
  (`LoweringInputs::uniform_constant_buffers`), and its pipeline takes robust buffer access 2
  for uniform buffers too;
- a kernel reads a uniform buffer in words, a field of 16 or 8 bits from its word: its descriptor
  starts at the argument's address and runs through the word its buffer's last byte lies in;
- the slot pushes no bind offset, so a changed bind offset is a new descriptor; a `set_bytes` copy
  lies in the ring at a multiple of 64 bytes, its descriptor's range its bound (above), its tail
  zeroed past its bound up to the next multiple of `robustUniformBufferAccessSizeAlignment`;
- a dispatch that binds such an argument at an address that is not a multiple of the larger of
  `minUniformBufferOffsetAlignment`, `robustUniformBufferAccessSizeAlignment` and 16, to a buffer
  whose range from that address passes `maxUniformBufferRange`, to a copy whose rounded length
  passes it or a ring chunk (64 KiB), or to a buffer in memory whose length is not a multiple of 64
  bytes, runs a variant of the kernel that reads that argument through its storage buffer, lowered
  at that dispatch and counted in `Metrics::translations_at_encode`;
- a kernel the consumer compiled (`StageSource::Compiled`) under the descriptor's lowering inputs
  reads every argument through a storage buffer, and one compiled with
  `LoweringInputs::uniform_constant_buffers` is refused at its state's make
  (`KernelInputKind::UniformConstantBuffer`), since no storage variant can be lowered without its
  function.

A read past a short binding's end reads zero but within its range rounded up to
`robustUniformBufferAccessSizeAlignment`, up to 63 bytes past it, where it reads the bytes there:
the binding's own block's, never past it, since a view in memory of a length off 64 bytes takes the
storage variant (docs/API.md section 10). A device where `Core::constant_views` is false reads
every buffer argument as the section above does.

An argument with an access at an offset the translator does not emit as a constant (a loop's or a
thread's index, a `select` or phi of pointers, a copy that loops) or at a constant offset before
its address keeps its storage buffer, on every device: on the Iris Xe, ANV compiles an index into a
uniform view to more registers, with spills, and a uniform view holds none of the bytes before its
address. A load the translator makes speculative in the entry block, a `constant` reference read
behind a bounds branch, is at its constant offset and keeps the uniform view.

Three guest compute kernels whose constant-space arguments are all read at constant offsets
(kernel 1 reads 5 of them, kernel 2 3, kernel 3 2), in the compute harness's GPU time a dispatch
(medians of three runs of 40, each of 20 dispatches, alternated with the same kernels read with
every argument through its storage buffer):

| Device | Kernel | Uniform views | Storage buffers | Difference |
|---|---|---|---|---|
| Iris Xe (ANV, Mesa 26.2.6) | 1 | 797.487 µs | 1,244.424 µs | -35.9% |
| Iris Xe | 2 | 1,792.182 µs | 1,935.049 µs | -7.4% |
| Iris Xe | 3 | 207.951 µs | 245.271 µs | -15.2% |
| RTX 3090 (NVIDIA 620.70.06) | 1 | 61.587 µs | 66.630 µs | -7.6% |
| RTX 3090 | 2 | 88.653 µs | 94.854 µs | -6.5% |
| RTX 3090 | 3 | 17.419 µs | 19.309 µs | -9.8% |
| RX 7900 XTX (RADV, Mesa 26.2.6) | 1 | 27.266 µs | 27.532 µs | -1.0% |
| RX 7900 XTX | 2 | 51.638 µs | 51.998 µs | -0.7% |
| RX 7900 XTX | 3 | 7.400 µs | 7.118 µs | +4.0% (Known gaps of pipeline states) |

Each kernel's outputs are the same in both forms, and a dispatch writes the same sets in both.

### Border swizzle

Where the device lists `VK_EXT_border_color_swizzle` and reports `borderColorSwizzleFromImage`,
device creation enables the extension and both its features, with `VK_EXT_custom_border_color`,
which the extension requires (none of its features), and none of them otherwise
(`floor::BORDER_SWIZZLE_EXTENSIONS`). No form differs: no sampler's create info chains
`VkSamplerBorderColorComponentMappingCreateInfoEXT` on any device, since a sampler in the arrays
meets every view and that structure names one mapping. With the feature, an opaque-black border
sampled through a view whose component mapping is not the identity (a texture's swizzle, or the
mapping its pixel format takes) reads through that mapping, as Metal's border reads through the
swizzle. Without it Vulkan leaves that texel undefined (Known gaps of textures).

| Border-swizzle feature | Structure | Used for |
|---|---|---|
| `borderColorSwizzle` | `VkPhysicalDeviceBorderColorSwizzleFeaturesEXT` | Vulkan requires it of a device that lists the extension; enabled with the one below |
| `borderColorSwizzleFromImage` | `VkPhysicalDeviceBorderColorSwizzleFeaturesEXT` | an opaque-black border through a swizzled view, read through the view's mapping with no mapping on the sampler |

### Linear attachments

Where the device lists `VK_NV_linear_color_attachment`, device creation enables it, and its
feature below where the device reports it, which Vulkan requires of a device that lists it. An
exported surface's plane takes one of the surface's two forms by the device's queries, and with
the feature an opaque handle's `LINEAR` image whose format's linear tiling features carry
`VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` in place of the colour attachment bit holds
the plane in place, marked (Exported surfaces). The format query then chooses one of two forms for
a pass over the plane: a device whose linear tiling offers the format as a colour attachment
renders the plane in place in every pass; on one that offers it only through that bit, a pass of
marked planes alone renders them in place, and a pass that mixes one with another attachment
renders it through its stand-in, an optimal image of the runtime's, with a counted copy into the
plane at the pass's end and, where the pass loads the plane, a counted copy out of it at its
begin (Known gaps of render encoders). The RTX 3090 and the RTX 5080 Laptop GPU list it; their
linear tiling carries that bit, not the colour attachment bit, for every plane format measured, and
so does their `DRM_FORMAT_MOD_LINEAR` modifier for each of those formats it is listed for.

| Linear-attachment feature | Structure | Used for |
|---|---|---|
| `linearColorAttachment` | `VkPhysicalDeviceLinearColorAttachmentFeaturesNV` | a `LINEAR` surface plane rendered as a linear colour attachment |

### Fault reports

Where the device lists `VK_EXT_device_fault`, device creation enables it, and its feature below,
which Vulkan requires of a device that lists it. It adds no form and nothing beside the work: at
the device's first loss of its own whose result is `ERROR_DEVICE_LOST`, the runtime reads the
driver's report once (`vkGetDeviceFaultInfoEXT`) into `DeviceLoss::fault`. The RTX 3090 (NVIDIA
620.70.06) lists it; after an MMU fault (Xid 13) of a read through a freed buffer's address it
reported the read's page and an instruction pointer.

The report places each address it gives (`DeviceFault::places`, one line each by `FaultPlace`'s
`Display`) among the runtime's own ranges a shader reaches by device address: the pool's
allocations, the parameter ring's blocks, imports, exports, surfaces' buffers and imports over
several dma-bufs, and indirect command buffers' preprocess regions. It names the ranges that meet the address, live or among the last 1,024 freed
(each free's time, the command buffers then in flight and, for the pool, the submission its free
waited for), and the nearest range below and above. Each range is noted as it is made and as it
is freed; nothing else runs before the loss. Images, which Vulkan gives no device address, and the
zero source and staging memory, which only copies reach, are not placed.

The report also names each live queue's last 8 command buffers committed (`DeviceFault::recent`, one
line each by `RecentCommandBuffer`'s `Display`), in commit order. Each is named by the tag the
consumer gave it (`CommandBuffer::set_tag`, 0 where none), with its commit's host time, how it
had retired (its line says "completed", "ended" with the `CommandBufferError` it ended with, such as
"ended DeviceLost { in_flight: true }", or "not retired"; `RecentCommandBuffer::retired` and
`::error`), how many pipeline states its encoders set, and the first 4 states and the last 4 after
them, each by its kind and the tag the consumer gave the state (`ComputePipelineState::set_tag`,
`RenderPipelineState::set_tag`). A tag changes no behaviour; it is only reported, and read back by
each type's `tag()`. Setting the state an encoder already has is not counted. The record is fixed
memory: an encoder's state set writes a word and a count into its command buffer, with no lock; a
commit writes its command buffer into one of its queue's 8 slots under the work lock it already
holds; a retirement marks the slot with its mark and its error's code in one word. The report reads
them under the same lock, and so does
`Device::recent_command_buffers`, which the consumer may call at any time; nothing else reads them.
Not recorded: a command buffer committed after the loss, which ends at once; one ended before it
ran; and a queue dropped before the loss. Its cost, measured on a Radeon 780M (RADV, Mesa 26.2.6)
with the harness against the runtime without it, two runs of each: about 130 more user-space
instructions a command buffer in `burst_2000` (2,000 command buffers of one dispatch, 0.5% of its
count), and none a draw or a dispatch past the noise of the two runs (`draw_2000`, `bind_2000`,
`dispatch_chain`); the lock budget's three counts did not change.

A device that does not list `VK_EXT_device_fault` gives no fault report (`DeviceLoss::fault` is
None). Its record of recent command buffers is kept all the same, and
`Device::recent_command_buffers` reads it; after a loss, it names the command buffers committed up
to the loss. Lavapipe (Mesa 26.2.4) lists none.

On every device, `Device::loss_timing` names when the first loss came against the last time the
completion thread saw the GPU complete the device's work, how long the failing call was inside the
driver, and what the runtime was freeing and had freed just before the loss (`LossTiming`, one line
by its `Display`). The line has four parts, joined by "; ":

- "the completion thread last saw a completion 2.345 s before the loss, with 0 command buffers in
  flight then", or "the completion thread saw no completion before the loss";
- "the failing call returned it after 0.000125 s in the driver" (`LossTiming::call_nanos`), with
  ", while a free of the runtime's ran" or ", while no free of the runtime's ran" after it for a
  `vkQueueSubmit2` (`LossTiming::call_met_free`), or "the runtime did not time the failing call";
- "1 frees in flight at the loss" (`LossTiming::frees_in_flight`: `Gauges::frees_in_flight` as the
  loss came);
- "2 ranges freed in the 1 s before the loss, oldest first: " and each range as a fault report
  names it, its ages counted back from the loss (`LossTiming::freed`), or "no range freed in the
  1 s before the loss".

The runtime times two calls. One is a `vkQueueSubmit2` of the submit thread's, timed by the clock
reads around each call that `Metrics::submit_call_nanos` already sums; whether a free ran beside it
is what `Metrics::submissions_during_frees` already counts (one of the runtime's paced
`vkFreeMemory` calls inside the driver as it entered, or begun before it returned). The other is
the completion thread's wait on the GPU, a `vkWaitSemaphores` made again each tenth of a second
until its work completes, timed from a clock
read before the first call of each such wait to one at its failure. The runtime does not time its reads of the GPU's
progress that do not wait, its recordings, or a loss the consumer reports. The ranges freed come
from the book of the last 1,024 freed that a fault report places its addresses among, read on every
device, with or without a fault report.

The loss's host time, the failing call's time, the frees in flight and the ranges freed are read
once, as the runtime learns of the loss, before `Device::loss` answers it. The completion side
keeps the rest under the lock it already takes: a count of the command buffers submitted and not
yet seen complete, one add per submission; and in each round that sees work complete, one
subtraction of the command buffers the round took, and that count stored with the host time the
round already reads. The one clock read added before the loss is the completion thread's before
each of its waits on the GPU, kept in a local of that thread, with no atomic or allocation. It is
None while the device is not lost.

| Fault-report feature | Structure | Used for |
|---|---|---|
| `deviceFault` | `VkPhysicalDeviceFaultFeaturesEXT` | the fault report of a lost device |

### Extended dynamic state

Where the device lists `VK_EXT_extended_dynamic_state`, device creation enables it, and its feature
below where the device reports it, and the translator's description states both. It adds no form
and changes no state: the depth and stencil test enables and the other dynamic state every render
pipeline takes are Vulkan 1.3's, which need no feature, and at Vulkan 1.3 the translator answers
as it does without them. The profile's fingerprint covers what the description states, so on a
device that lists the extension the fingerprint differs from a build that did not enable it.

A driver may key work of its own on the feature. RADV in Mesa 26.3.1 creates its cache of fragment
epilogs only on a device that enables this feature, graphics pipeline libraries, shader objects or
one of five extended dynamic state 3 features. It draws a fragment function's `[[depth]]` or
`[[stencil]]` output into a pass with a depth or stencil attachment through such an epilog when
the pipeline takes the depth or stencil test enable as dynamic, as every render pipeline here
does. With no cache, that draw's epilog lookup calls through a null pointer inside `vkCmdDraw*`
and ends the process. Every other epilog of RADV's goes through the same cache, so the feature
covers them all. This was read in the release's source, not reproduced in the lab.

| Extended-dynamic-state feature | Structure | Used for |
|---|---|---|
| `extendedDynamicState` | `VkPhysicalDeviceExtendedDynamicStateFeaturesEXT` | no state of the runtime's; RADV 26.3.1's cache of fragment epilogs, which a depth or stencil output under a dynamic test enable draws through |

### Render area granularity

Where the device lists `VK_KHR_maintenance5`, device creation enables it, and its feature below,
which Vulkan requires of a device that lists it. `Device::render_area_granularity` gives the
driver's answer to `vkGetRenderingAreaGranularityKHR`, asked once at the device's making for a pass
of one `BGRA8Unorm` colour attachment: the width and height a render pass's area is best a multiple
of, which is a tiled GPU's tile and `[1, 1]` where the driver prefers none. It is `None` on a
device that does not list the extension. The runtime's own passes do not read it. Vulkan 1.0's
`vkGetRenderAreaGranularity`, which needs no extension, is not asked instead: Mesa's shared answer
to it is 1 by 1, which KosmicKrisp gives too, whose answer to the other is the Apple GPU's tile
(read in Mesa's source).

The feature chooses no form. Of what else it changes, `vkGetDeviceProcAddr` answers null for a core
command past the asked Vulkan 1.3, of which the runtime loads none, and a point whose shader writes
no size is one pixel wide.

| Maintenance feature | Structure | Used for |
|---|---|---|
| `maintenance5` | `VkPhysicalDeviceMaintenance5FeaturesKHR` | the granularity of a render pass's area, and the usage flag of an indirect command buffer's preprocess buffers |

### Indirect draws

Where the device does not list both `VK_EXT_device_generated_commands` and `VK_KHR_maintenance5`
and reports both features below, device creation enables the two, and an indirect command buffer's commands run as
multi-draws over their records (Draws over the records, above); where it lacks either, creation
enables neither for them, and an indirect command buffer is refused
(`IndirectCommandsKind::Extension`).

| Indirect-draw feature | Structure | Used for |
|---|---|---|
| `multiDrawIndirect` | `VkPhysicalDeviceFeatures` | an execution's commands as the draws of one `vkCmdDrawIndirect` over their records |
| `drawIndirectCount` | `VkPhysicalDeviceVulkan12Features` | the same over a range a buffer holds, each part's count the count kernel's (`vkCmdDrawIndirectCount`) |

### Mesh stages

Where the device lists `VK_EXT_mesh_shader` and reports all three features below, device creation
enables the extension and the three, and none of them otherwise (`floor::MESH_EXTENSIONS`). An
object function is a task shader and a mesh function a mesh shader, and an object grid past the
task limits runs in pieces of one multi-draw, so a device that lacks any one of the three takes no
mesh render pipeline state: the translator refuses it, `Unsupported{MeshShading}` naming what the
device lacks. No answer chooses a second form.

| Mesh-stage feature | Structure | Used for |
|---|---|---|
| `taskShader` | `VkPhysicalDeviceMeshShaderFeaturesEXT` | an object function, as a task shader |
| `meshShader` | `VkPhysicalDeviceMeshShaderFeaturesEXT` | a mesh function, as a mesh shader |
| `multiDrawIndirect` | `VkPhysicalDeviceFeatures` | an object grid past the task stage's limits, drawn as pieces of one multi-draw of host-written records |

Of the venues run, three list no `VK_EXT_mesh_shader`, so a mesh render pipeline state is refused
there (vulkaninfo on each): the Radeon RX 550 (RADV, Mesa 26.2.6), the Iris Xe (ANV, Mesa 26.2.6)
and the M3 Max under KosmicKrisp (Mesa 26.3.1). The others list it with
all three features, under these limits (vulkaninfo on each):

| Card (driver) | `maxTaskWorkGroupCount`; total | Task invocations and width | Mesh invocations and width | `maxTaskPayloadAndSharedMemorySize` |
|---|---|---|---|---|
| RTX 3090, RTX 2080 (NVIDIA 620.70.06); RTX 5080 Laptop (NVIDIA 615.71.09) | (4,194,304, 65,535, 65,535); 4,194,304 | 128 | 128 | 32,768 |
| RX 7900 XTX, Radeon 780M (RADV, Mesa 26.2.6) | (65,535, 65,535, 65,535); 4,194,304 | 1,024 | 256 | 65,536 |
| lavapipe (Mesa 26.2.4 and 26.2.6) | (65,536, 65,536, 65,536); 4,194,304 | 1,024 | 1,024 | 32,768 |

A stage's thread maximum is Metal's capped by its invocations and width, so on the NVIDIA cards a
state answers at most 128 for each stage where Metal answers up to 1,024, and a draw of a larger
threadgroup is `Limit::MeshThreadgroupThreads`; on the AMD cards the mesh stage's cap is 256. An
object grid past the task count or total is drawn in pieces (Known gaps of render pipeline states).

### Not enabled

The translator's profile reads each feature below where a device enables it, and device creation
never enables it, so the translator takes the form without it on every device: one form, or a
typed refusal. Every other feature the profile reads is enabled where the device reports it, and
the translator's description of the device states every feature and extension device creation
enables that the translator names.

| Feature | Structure | Without it |
|---|---|---|
| `computeDerivativeGroupLinear` | `VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR` | a derivative in a kernel is refused (`ComputeDerivatives`) |

The test `tests::feature_enables` holds this to the code: on every committed device profile, and
under `--cfg m2v_cpu_icd` on the machine's CPU device, it derives the translator's profile with and
without each feature the device reports that creation does not enable, and fails on one that
changes the profile and is in neither this table nor `Enabled, not stated`, and on a row whose
feature creation enables.

### Enabled, not stated

Device creation enables each item below where its own rule says, and the translator's description
of the device never states it, though the translator names it. Every other feature and extension
creation enables that the translator names, the description states.

| Item | Kind | Why it is not stated |
|---|---|---|
| `maintenance5` | feature (`VkPhysicalDeviceMaintenance5FeaturesKHR`) | enabled where the device lists the extension (Render area granularity). Stated, the translator would hold `A8Unorm` in `A8_UNORM` where a device has it and in `R8_UNORM` read as `(0, 0, 0, r)` where it does not, a second form chosen by a query; it is held in `R8_UNORM` on every device (Known gaps of textures) |
| `VK_KHR_maintenance5` | extension | as `maintenance5` |

`tests::feature_enables` holds this table to the code: an item creation enables that the
translator names reaches the description unless a row here names it, and a row names an item
creation enables, that the translator names, and that the description does not state.

The test `tests::floor` holds these tables equal to the code, checks that each missing item is
named, and, under `--cfg m2v_gpu` or `--cfg m2v_cpu_icd`, checks every device the machine's
Vulkan loader lists.
