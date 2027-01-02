# The runtime's device and the consumer's part

## The macOS release

The runtime answers as the Metal of one macOS release, 27.3 (26C62), on every device and every
host. It reads no host's release.

### Known gaps of the macOS release

- The Metal answers in this tree are not yet re-taken on 27.3. Those of an Apple M3 Max are
  answers of macOS 27.0.1 (26A434): the conformance suite's recordings, the measurements the pages of docs/ and the refusals cite, and the tables taken from them,
  `Device::pixel_format_info`'s among them. A measurement on another Mac names that Mac's release
  beside it. Where 27.3's Metal answers otherwise, the runtime answers as the measured release
  does.

## What the consumer implements

Eleven of Metal's objects and getters have no counterpart here by design. The consumer implements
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
- The `device` of a library, of a function, of a pipeline state, of a visible function table, of an
  argument encoder and of a rasterization rate map. The translator's objects keep no device, and the
  others here answer none; the consumer knows which device it made each on. A queue's and an event's
  are this crate's (`Queue::device`, `Event::device`).
- `MTLLogicalToPhysicalColorAttachmentMap`, `setColorAttachmentMap:` and a pass's
  `supportColorAttachmentMapping`. A map changes nothing for a pipeline a device makes from its
  descriptor, whatever the map (one Mac's answer: an Apple M3 Max, macOS 27.0.1, the conformance
  case `color-attachment-maps-over-a-device-pipeline`), so the consumer keeps the map and drops the
  call. It moves the outputs only of a pipeline a Metal 4 compiler makes with
  `MTL4LogicalToPhysicalColorAttachmentMappingStateInherited` (probe `color_attachment_map.m`), and
  this crate has no Metal 4 compiler.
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
  too, each checked against the floor as any other. `Instance::extensions` lists those enabled. The
  instance is created with all of them at once; only where the loader refuses one it does not offer
  (`VK_ERROR_EXTENSION_NOT_PRESENT`) are the offered ones listed and the instance created with those.
  `Instance::physical_devices` lists the physical devices in the loader's order. Instances may be made
  and dropped on any threads: the calls in which the loader loads and unloads drivers (the listing of
  the instance extensions, `vkCreateInstance` and `vkDestroyInstance`) run one at a time among the
  runtime's instances in the process, since processes that made and dropped instances on several
  threads at once have crashed inside them on NVIDIA's Linux driver (620.85.02). It costs an instance
  a wait for another's calls at its start and at its end, and nothing between. An instance the
  consumer makes itself is not among them.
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
  submits on it and the consumer presents on it, under one lock (see [Presenting](PRESENTING.md)).
  `DeviceOptions` carries what the consumer adds: its `BlockMappings` hook,
  and the device extensions it uses beyond the floor's. Each `DeviceExtension` names one and,
  with `DeviceExtension::with_features`, its feature structure: the members the consumer needs,
  and a test of the device's answer. The device enables it where it lists the extension and its
  answer passes, and passes over it otherwise; `Device::extensions` lists those enabled, the
  floor's first. The consumer names an extension's dependencies too. It names the core Vulkan
  features its own work needs as `ConsumerFeature`s (`SamplerYcbcrConversion` for now): the device
  enables each one it reports, once, and `Device::features` lists those enabled. It names the
  directory the device keeps its lowered functions and its pipeline cache in,
  `pipeline_cache_dir`, and the most bytes the lowerings take, `pipeline_cache_cap` (see [The
  cache directory](COMPUTE-PIPELINES.md#the-cache-directory)). With `None`, every boot lowers every function and compiles every pipeline
  cold, so a consumer should pass a directory. It states the memory ceiling it gives its helper
  for a kernel past the stage bound, `stage_memory_ceiling` (see [Kernels past the stage bound](COMPUTE-PIPELINES.md#kernels-past-the-stage-bound)).
  It may state the most host memory the runtime holds for it, `host_memory_limit` (see [Memory
  blocks and buffers](MEMORY.md)); `None`, the default, is no limit.
- `Device::raw` gives the instance, physical device, device and queue family handles, and
  `Device::with_present_queue` runs the consumer's presents on the runtime's queue under its lock
  (see [Presenting](PRESENTING.md)). The runtime keeps owning every handle.
- `Device::for_program` answers a handle of the device for one program: the counterpart of the
  `MTLDevice` each process makes, for a consumer that serves many guest processes by one device. In
  Metal a handle in an argument buffer or a resource ID names only what its own process made. Some
  kinds of texture are read through a handle only by a content lowered for them ([Known gaps of
  textures](TEXTURE-GAPS.md)), and a draw or dispatch runs such a content while one of the kind
  lives in the program of its command buffer's queue, so one process's video plane has no other
  process's states lowered, compiled and run again. What is made through the handle (textures, views
  and texture buffers, those of its buffers and heaps among them, samplers and queues) is the
  program's, and clones of the handle are one program. It is the same device in every other respect:
  indices, addresses, memory, the maps of contents and the counters are shared. What is made
  through the device's own handle counts for every program, and its queues look at every program's
  textures: a consumer that calls neither this nor `for_host` has one program.
- `Device::for_host` answers the handle for the consumer's own objects, which no guest's handle
  names, such as a cache's textures, and for storage that programs share: they count for no program
  that took none of them (below). A function that reaches one through a handle, not at a slot, in
  such a program reads it right only where its kind asks no content.
- `Buffer::in_program` and `Texture::in_program` answer the same object for another program of the
  device: a texture or a view made through the answer belongs to the program that makes it, as the
  texture a process makes over an `IOSurface` is its own. `Texture::in_program` is the counterpart
  of `newSharedTextureWithHandle:`: the texture itself, a `GBGR422` one of which Metal makes no view
  among them, counts for the program that took it too, whose functions read it right through its
  resource ID, until the texture's last handle is gone. A texture bound at a slot is read right
  whoever made it. Equal states of two programs share one content, and a state may run in any
  program's queues.
- `Device::has_unified_memory` is true where Vulkan's device type is integrated or CPU.
- `Device::programmable_sample_positions_supported` answers `programmableSamplePositionsSupported`:
  true where the device lists `VK_EXT_sample_locations` with locations at every sample count above
  1 that `Device::supports_texture_sample_count` answers, one set for every pixel, every sixteenth
  of a pixel from 0 to 15/16, and `variableSampleLocations`, and has unified image layouts ([Floor](FLOOR.md):
  [Image layouts](FLOOR.md#image-layouts)), which a depth attachment of such a pass needs. A pass then rasterizes at the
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
  made, and needs no Vulkan feature (see [Visible-function tables](COMPUTE-PIPELINES.md#visible-function-tables)).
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

The runtime runs six threads per device, and more only while handlers that stay hold some or a
pipeline is made for what the submit thread records ([Queues, command buffers and events](QUEUES.md)): the
block-maker, which makes the pool's allocations ahead of need and the runtime's fixed-size internals
off every caller's thread ([Memory blocks and buffers](MEMORY.md)) and frees device memory, the submit thread,
the completion thread, the host thread, which runs the completion thread's rounds for what the host
makes due while that thread waits on the GPU or is inside a handler that stays ([Queues, command
buffers and events](QUEUES.md)), the reaper, which frees the command pools the others give up, one at a time
in the order given, so no driver free runs on the completion thread, and the cache thread, which
does the cache directory's work ([The cache directory](COMPUTE-PIPELINES.md#the-cache-directory)). On macOS the submit thread and
the completion side's threads run at the user-initiated quality-of-service class; elsewhere, and for
the others, a thread runs as the system starts it. A job given wakes the reaper only while it
waits, and woken it takes every job
queued. The device memory of a texture's allocation of its own and a surface plane's import goes
from the reaper to the block-maker, so every free of device memory but a call's
undo of what it made and did not use, and the teardown's, is the block-maker's, and a submission
waits behind at most one. The cache thread
makes the device's pipeline cache when it starts, writes it to the cache directory once
pipeline creation is quiet, writes the lowerings handed to it there, reads the files the last device
used ahead of their lookups, and removes an old generation
of the directory, a few files at a time between its writes. The reaper touches no file, so a disk
that holds a read or a write back holds back no memory the program dropped, and no command buffer.
The teardown waits for the writes handed over, but begins none later than 5 s after it stopped the
thread (one dropped then is counted, `Metrics::cache_writes_dropped`), so a disk that holds each
write back holds the teardown for that long and the one write under way; the rest of a removal is
the next device's on the directory. `Gauges::threads` holds the OS id of each of these threads
while it runs, so a tool can tell the runtime's own work from the threads a driver starts for
itself.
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
out, calls `Device::quiesce` and ends with `_exit` ([Quiesce and exit](QUEUES.md#quiesce-and-exit)).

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
