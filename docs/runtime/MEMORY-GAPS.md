# Known gaps of memory blocks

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
  the other side's work ([The hand-over contract](SHARED-WITH-OTHERS.md#the-hand-over-contract)). Where the other side did nothing between two
  of the runtime's submissions, the pair is a release and an acquire with no external operation
  between them, which the note calls invalid; no validation layer message and no device shows
  it. This is reopened on a layer message, on a device that shows it, or on an API that offers a
  real release.

- On a device whose Shared type is not host-coherent ([Shared memory's coherence](MEMORY.md#shared-memorys-coherence)), the flushes and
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
  (`Limit::ImportCoherence`, [Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)), so pages that only a dma-buf imports there (a
  mapping no pointer import takes) have no no-copy route. The refusal is a proxy, and where the
  Shared type is coherent a dma-buf's coherence rests on the driver ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)).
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
  block ([The hand-over contract](SHARED-WITH-OTHERS.md#the-hand-over-contract)).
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
  Shared buffer cross the bus at every dispatch ([Queue family and memory types](FLOOR.md#queue-family-and-memory-types), has
  the measured rates). Shared keeps that memory because the program's CPU reads and writes it
  directly, and a discrete card's device-local, host-visible types are not host-cached. A program
  that wants a kernel's reads at the card's own speed keeps its data Private or Managed, there and
  here.
- On the Radeon 780M and the RX 7900 XTX (RADV of Mesa 26.3.2) a texture over a buffer in a
  dma-buf's one import is in place as an explicit `DRM_FORMAT_MOD_LINEAR` image on an import of its
  own ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)): the external image query offers no `LINEAR` image for the dma-buf handle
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
- Under Linux's amdgpu kernel driver without its commit 2d5be782e120 ("drm/amdgpu: unlink userptr
  bo_vas under the notifier_lock"), the free of a host-memory import (`Device::import_host_memory`)
  can fault the kernel, after which every program that uses the GPU hangs until a reboot. The fault
  needs a change of the import's pages in the process's page tables while the free runs, and the
  kernel makes such changes by itself: seen once as it compacted memory, on Linux 7.3.8 with an
  RX 7900 XTX. So no order of the runtime's or the consumer's calls, and no later or rarer free,
  avoids it. As read in the kernel's sources, Linux 7.4 and 7.3.10 hold the commit; 7.3 to 7.3.9,
  7.2, 7.1, 7.0.14 and 6.18 up to 6.18.71 have the fault and not the commit; 6.12 and 6.6 have no such
  fault. The runtime cannot tell them apart, as Vulkan reports Mesa's version and not the kernel's,
  so `import_host_memory` neither refuses nor warns there. A consumer on such a kernel keeps the
  memory in a memfd and hands over a dma-buf of its pages, from `/dev/udmabuf`
  (`Device::import_dma_buf`, `Device::import_dma_bufs`): the kernel holds those pages in place while
  the dma-buf lives. RADV imports nothing but private anonymous memory by its address, for which
  udmabuf makes no dma-buf.
- On the Iris Xe of RPL-P (ANV, Mesa 26.2.6, the i915 kernel driver) a udmabuf's query offers types
  0 to 6, the first device-local only, and the buffer lists 0 to 2, all of one heap: the dma-buf
  rule takes type 1, device-local, host-visible and host-coherent. There the GPU read 65,536 bytes
  the guest's side wrote through its own mapping after the import, none stale, and the guest's side
  read a GPU fill of them, none stale, with no flush or invalidate call, in the same run. That run
  and the Shared type's flag are all that stand for the import's coherence on that device: no Vulkan
  query says whether a driver's GPU mapping of another driver's dma-buf sees the CPU's caches
  ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)), and a stale read would show only as a wrong value. On an Xe2 device under the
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
  of the block's bytes and back after each write of a plane, in six cases the build found. A
  copy form's planes are textures over a buffer in the exported block, which is Private, so the
  CPU's `replace_region` of one goes through the staging regions into the block's bytes, one GPU
  copy of the region's rows that Metal's write of the surface's memory does not make
  (`Metrics::bytes_copied`), before the plane's own copy in; `get_bytes` copies them out of the
  block and waits for that copy, as of a plane in place:
  - A dma-buf surface on a device without `VK_EXT_image_drm_format_modifier`, or whose
    `DRM_FORMAT_MOD_LINEAR` entry lacks a plane's format or one of its four usages
    (`SurfaceCopy::NoModifier`, `SurfaceCopy::Tiling`): the device offers no in-place form for it.
    On the Radeon RX 550 (Polaris 12, RADV of Mesa 26.2.6) the driver lists no modifier extension,
    and it offers no dma-buf image in `LINEAR` tiling either: its image format query refuses the
    dma-buf handle with `LINEAR` tiling for every usage, though the `LINEAR` format features of
    R8, RG8, R16 and RG16 hold sampling, the colour attachment, both copies and storage. So neither
    in-place form exists there; the Radeon 780M and the RX 7900 XTX answer that query alike. Each
    plane is copied in once a change of its bytes, the other API's writes that
    `external_writes_done` marks among them (the exported block's rule, [Textures](TEXTURES.md#textures) over a buffer).
  - A dma-buf surface on NVIDIA (`SurfaceCopy::Tiling`): on the RTX 3090 and the RTX 2080 (NVIDIA
    620.85.02) and the RTX 5080 Laptop GPU (615.71.09) the `DRM_FORMAT_MOD_LINEAR` modifier's
    features carry `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV`, not the colour attachment
    feature, for every format asked: `B8G8R8A8` and `R8G8B8A8` in UNORM and sRGB,
    `A2R10G10B10_UNORM_PACK32`, `A2B10G10R10_UNORM_PACK32`, `R16G16B16A16_SFLOAT`, R8, RG8, R16 and
    RG16. That bit holds no modifier's image in place ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces)), and a plane's image in
    place takes the colour attachment usage whatever its texture's usage, so every dma-buf surface
    takes the copy form there, a window-sized `BGRA8Unorm` one among them, unless the consumer names
    modifiers: the same drivers list six block-linear modifiers for each of those formats whose
    features hold the colour attachment, and a dma-buf of one plane whose spec names them lies in
    place in one of them ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces), Modifiers). The opaque fd surface of the same planes is
    in place where its pitch multiple divides the driver's pitch ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces)), its planes marked.
  - An opaque handle's surface on NVIDIA's driver from 580.178.04 to below 615.71.09
    (`SurfaceCopy::DriverBug`, the driver-bug row `floor::DriverBug::OpaqueSurfaceCompression`). A
    linear image over exported device-local memory reads other bytes there than CUDA copied into that
    memory from device memory: on an RTX 4060 Laptop GPU at 580.196.07 none of the 8,294,400 texels of
    a 3840x2160 `R16_UNORM` image were right, of a picture that compresses, where CUDA read every one
    back. An RTX 5080 Laptop GPU at 615.71.09 and an RTX 2080 at 620.85.02 read such a surface right
    in place; no version between was measured, so the row ends at the first that was right. The
    surface's block there, and every opaque handle's exported block, is in the Shared memory type: on
    a card with memory of its own that is the host's, which NVIDIA's open kernel module of 580.196.07
    never compresses on such a card. The price on those drivers is a copy of each picture into the
    planes' images, and one back for a plane the runtime wrote, each over the card's link to the host,
    as the other API's own copy is: an RTX 5080 Laptop GPU at 615.71.09 took 0.72 ms for CUDA to write
    a plane of 3840x2160 texels of 2 bytes there and 1.04 ms for the copy into its image, against 0.10
    ms and 0.30 ms in device-local memory. A block the runtime alone writes, an encoder's input,
    crosses it too, as no call says who writes one. No read through a buffer was measured on an
    affected driver, neither of this block nor of a device-local one.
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
  780M list give an image displayable DCC is unread ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces), Modifiers).
- A plane of a Direct3D 11 import (`Device::import_d3d11_surface`) is viewed in place only in the
  image's own format, the descriptor's and the descriptor's sRGB sibling, as its image lists no
  other format ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces)). A view in another format, which `PixelFormatView` usage lets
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
  the textures over the block, whose copies in owe nothing for it ([Textures](TEXTURES.md#textures) over a buffer).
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
  constant offsets of an argument nothing writes from one address ([Accepted differences](../ACCEPTED-DIFFERENCES.md)).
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

  A CPU write beside a shader's can be lost. The copy back writes the least box that holds what
  blits wrote and the render areas of passes, and the texture's whole level behind a function that
  writes the texture, whose texels nothing tells. What the CPU, or another device, wrote to those
  bytes of the buffer after the copy in and before the copy back is overwritten with what the copy
  in read, also where no command wrote those texels. Metal copies nothing, so there it stays. So it
  is with every texture over host memory's import on a discrete or virtual device, and on every
  device with any other copied texture over a Shared buffer (`Metrics::over_by_cause`). The bytes
  between two rows, and those of the buffer outside the texture's rows, are not written. Other
  command buffers' writes are kept: the copies are ordered with them.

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

  In place ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)) it costs one pair of counted copies in its life, where Metal copies
  nothing: the save and the write-back of its texels' bytes around its image's move out of
  the undefined layout, the layout Vulkan makes such an image start in
  (`VUID-vkBindImageMemory-memory-02989`, `VUID-VkImageCreateInfo-pNext-01443`) and lets that move
  discard the bytes. The make runs the pair in the submit thread's next submission, its own or, in a
  batch of its own ahead of the group's command buffers, a group's, and returns once that batch
  completed ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)), so a host write before the make, or after it returns, holds. A
  host write to a texel from another thread while the make runs may be lost, and a host read of
  one then may see it undefined, where Metal's make touches no bytes; the make waits for the
  GPU work already submitted, as well as for its own. A caller that can have such a writer gives
  the make a `RestoreFence` ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)) and fences the writer between its `before` and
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
  those one dma-buf cannot hold, [Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)). Documented Metal asks for no call before a CPU
  write to a Shared buffer reaches a texture over it, so the runtime has no call to hold a copy for.
- A texture over a buffer in a dma-buf's one import is the counted copy too on a device that
  offers no linear image for a dma-buf import without a dedicated allocation and no explicit
  `DRM_FORMAT_MOD_LINEAR` image for it, where the driver refuses that image's plane or lays it
  at another offset or pitch than the one asked, and where
  the device's allocations are spent ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)). On the Radeon 780M (RADV) the external
  image query refuses the dma-buf handle with linear tiling, and each image of a DRM format
  modifier it offers requires a dedicated allocation, which cannot be bound in the buffer's import:
  "If image requires a dedicated allocation (as reported by vkGetImageMemoryRequirements2 in
  VkMemoryDedicatedRequirements::requiresDedicatedAllocation for image), memory must have been
  created with VkMemoryDedicatedAllocateInfo::image equal to image"
  (`VUID-vkBindImageMemory-image-01445`); such a texture takes the explicit image on an import of
  its own instead (above). On the RTX 3090 (NVIDIA) the runtime imports no
  guest dma-buf: the first type the fd's query offers there is neither a coherent type nor device
  memory ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)), so its pages take the host-memory import above. On the Iris Xe (ANV)
  a dma-buf is imported into type 1, and a texture over a buffer in that import is in place, its
  move home one acquire and no copy, at a pitch of 256 bytes and as a render target at 32. There the
  consumer's no-copy pages that one dma-buf cannot hold take the host-memory import above: one
  dma-buf holds only what udmabuf's stock limit of 1,024 runs allows (about 4 MiB of a guest
  buffer), and the runtime binds several dma-bufs behind one buffer only where the device has a
  granule, which the Iris Xe has not ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)). Each of these is a known gap, reopened only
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
  changes its bytes ([Textures](TEXTURES.md#textures) over a buffer), where Metal copies nothing. A write through an
  address outside a command's bound slots and declared resources may reach any Private block the
  consumer took, whose address its `BlockInfo` states, so each submission that makes one owes
  every such texture its copy in, written or not. One whose bytes meet those a heap texture's image
  or a Managed buffer's device copy was placed at keeps the Shared rule, a copy in each submission
  that uses it, since those writes are not tracked.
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
  up to about 22 ms on the RTX 3090, a median 1.9 to 2.9 ms from 4 MiB up. On an RTX 2080
  (620.85.02) it took a median 0.49 ms for 1 MiB, 1.9 ms for 4 MiB, 7.8 ms for 16 MiB and 36 ms for
  64 MiB, and a submit made meanwhile as long. Such a free waits for a moment behind a submit
  ([Memory blocks and buffers](MEMORY.md)), so it still holds a submit where the program's next one comes sooner
  than the free ends, as one of 64 MiB in a drawing program does, or where a command buffer always
  records.

  A free of Shared memory costs by the byte on an RTX 2080 in a Thunderbolt enclosure (620.85.02).
  In one consumer's sessions with a game it took a median 0.4 ms for 0.5 MiB, 1.9 ms for 4.5 MiB,
  11.8 ms for 16 MiB (one in ten over 18 ms, 32.4 ms at most) and 24.7 ms for 32 MiB, against 0.7 ms
  for 16 MiB of Private memory, and 0.8 and 0.6 ms for the two on an RTX 5080 Laptop GPU. Linux runs
  that card behind an IOMMU domain that flushes at each unmap (its group's `type` reads `DMA`); on
  an RTX 3090, also in an enclosure, whose domain flushes later (`DMA-FQ`), a free of 16 MiB took 2
  to 3 ms. That the flushes are what a free pays for is a guess. A submit made meanwhile waits the
  free out, so one unit of Shared memory given back can cost a frame there: in six plays, 28 of the
  30 frames over 40 ms that were looked at held a free. 19 to 39 allocations go back a play. A
  recording of the game shows what they hold: buffers it replaces with ones twice as long, 4 MiB
  each at first and 32 MiB in the end, in memory that live buffers fill to 92 to 96%. So no other
  placing frees fewer bytes; a buffer of 16 MiB needs one allocation, so no shorter unit splits its
  free; a longer pause between two frees left 31 such frames in four plays, against 36 in four; and
  keeping up to 256 MiB for 5 s would have spared 3 of a play's frees at most.

  rt frees one idle allocation at a time, once the idle rule finds it due, whatever the queues are
  doing. As each of its allocations and frees returns, the block-maker thread marks the
  `vkQueueSubmit2` calls of rt's inside the driver then, and starts its next one only once all of
  them have returned; with none left inside it goes straight on, and what it made is handed on as
  its call returns. So a submit waits out at most one of its calls, the one it met. Its calls are
  the makes of the pool's 16 MiB units and of the runtime's fixed-size internals, and the frees of
  idle allocations, of the imported and exported blocks given back, of textures' allocations of
  their own and of surface planes' imports. The frees an allocation whose first call failed for
  want of memory makes in its own pass, on the consumer's thread too ([Memory blocks and buffers](MEMORY.md)),
  follow the same rule. On the RTX 3090, giving back 1 GiB of Shared memory in 16 MiB frees held
  the worst submit for 75.3 ms made back to back, and for 20.6 ms with this wait between them.

  A single call still holds a submit for its own length: a take longer than a unit allocates its
  own length on the consumer's thread, with no wait, and that allocation goes back to the driver in
  one free of its whole length. A take that leaves its class no wholly free unit sets the
  block-maker making the class's next allocation at once, so the take's own first submission can
  wait out that allocation, about 0.6 ms for a 16 MiB Private one on either card.

  `Metrics::allocations_freed` counts the frees, `Metrics::submissions_during_frees` the submit
  calls that met one of the block-maker thread's, or one of an allocation's own pass, and
  `Metrics::submit_call_nanos_during_frees` their time and
  `Metrics::submit_call_during_frees_max_nanos` the longest; `Metrics::frees_past_moment` counts the
  frees of memory given back made at no moment clear of a submit, and
  `Metrics::maker_memory_calls` counts the
  thread's calls, `maker_yields` the ones after which it waited, and `maker_yield_nanos` the time.
- On AMD cards under Linux (RADV, Mesa 26.3.2, Linux 7.3.8) a submit waits while the kernel moves
  pages together for an allocation of Shared memory. The kernel driver asks for a buffer's host
  memory in pages of 2 MiB while it holds what submissions take; where the free memory lies in
  small pieces, the kernel compacts for them, and since Linux 7.3 it tries that again and again and
  reclaims memory for it before the driver goes on to smaller pages. Beside makes of 16 MiB, three runs of 10 a card, the
  longest wait of a submit in each run was 16.3, 16.1 and 3.6 ms on an RX 7900 XTX and 12.8, 5.5 and
  40.1 ms on an RX 550. On a Radeon 780M it was 11.2 ms with the memory in pieces, and with whole
  memory no make took over 1.3 ms. A host short of memory makes it longer: in a consumer's session on
  a 780M, on a machine with 4 GiB free, one make of 16 MiB took 204 ms and held a submit for 198 ms,
  and the 13 command buffers committed behind it for up to as long. The block-maker thread makes a
  class's next unit off every caller's path, which spares the takes and not the submits. A program
  that gives a unit back and takes one again meets no make for it ([Memory blocks and buffers](MEMORY.md)); one
  that grows meets one for each unit.

  Having the kernel gather the large pages ahead of the call, outside the driver, made the makes
  faster and a consumer's game no smoother: as many frames over 20 ms on the RX 7900 XTX, a page
  that took up to 239 ms, and 44,000 of the host's pages reclaimed against 8,000. Taking only the
  large pages that are free would change nothing, since the driver finds those without compacting.
  A unit made as exportable memory is gathered under a lock of its own: on a Radeon 780M, makes that
  took up to 17 ms held a submit for 1.6 ms at most, where plain ones held it for up to 24 ms. It is
  not built either. A take that waits for the unit would wait as long, and every submission then
  locks and checks each such unit the device has: a submission took 8 to 12 µs beside any number of
  plain blocks, 45 µs beside 100 exportable ones and 450 µs beside 1,000, so about 0.36 µs for each,
  or 3 µs for a program whose Shared memory fills eight units.
  A unit in pieces of 1 MiB behind a sparse buffer held a submit for 0.8 ms at most on the first two
  cards. It is not built: an RTX 2080 and an RTX 5080 offer a sparse buffer no host-cached memory,
  and a linear texture over a buffer needs its bytes in one allocation.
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
  keeps no memory to avoid the call; it makes no unit ahead that its last make showed the program
  does not need ([Memory blocks and buffers](MEMORY.md)).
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
  takes the ranges of the buffers its own encoders name, with the first bytes of the new ones among
  them (and, where its commands may reach a resource at an address, those of every buffer made since
  the last such commit, which the commit that names each copies a second time), so a program that
  names ranges of several buffers and commits command buffers that each name some of them pays that
  command buffer and its barrier at each of those commits, where one copy-in for all the ranges
  would take the same bytes.
- For a range of a Managed buffer named with `Buffer::did_modify_range`, a copy-in copies more than
  the range: the whole buffer, up to `WHOLE_COPY_IN` bytes (64 KiB, the same on every device), while
  no command may have written its device copy ([Memory blocks and buffers](MEMORY.md)). Metal's documentation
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
- rt takes no block of the pool again at its device address ([Replaying a block's address](MEMORY.md#replaying-a-blocks-address)) on Intel's
  driver for Windows, at any version, by the driver-bug row `floor::DriverBug::CaptureReplay`:
  while one device of a process lives, `vkCreateBuffer` with the capture-replay flag fails on every
  other device of it (`VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, with no address asked for), so the
  second would hold no memory. Measured on a UHD Graphics 630 at 101.2140, where one device alone,
  and one made after another was destroyed, makes such buffers and takes them again at their
  addresses. ANV, Intel's driver under Linux, is not of the row.
- rt takes no block of the pool again at its device address ([Replaying a block's address](MEMORY.md#replaying-a-blocks-address)) on AMD's
  proprietary driver (`VK_DRIVER_ID_AMD_PROPRIETARY`), at any version, by the driver-bug row
  `floor::DriverBug::CaptureReplay`: `Limit::NoCaptureReplay`, no allocation made with a
  capture-replay flag. Three reporters lost a device there under Windows, on Radeon RX 6000 cards
  and a Radeon 780M (at 26.11.2), at an invalid read of an address whose low 40 bits look like
  ordinary memory's and whose bits 40 to 47 are those of the range at the top of the address space
  that memory made with the flag has to itself. It was reported only with memory so made. That one
  half of an address is paired with another's is inferred, not proven: no machine here has the
  driver, no minimal repro shows the fault and no fixed version is known,
  so the row holds every version. RADV, which drives the same cards under Linux, is not of the row.
- rt takes no block of the pool again at its device address ([Replaying a block's address](MEMORY.md#replaying-a-blocks-address)) on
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
- A texture over a buffer in Private memory may read scrambled texels on NVIDIA's driver from 580
  (the driver-bug row `floor::DriverBug::AliasCompression`, `src/driver_bugs.rs`), where the buffer's
  block was taken without the word for buffers alone. Reported by a user, not reproduced by us: on
  an RTX 4070 Ti at 620.85.02, over buffers of 48 MiB, a slow gradient written through the buffer
  reads scrambled through the texture and the other way round, noise reads right, and so does every
  picture in Shared memory or of 2048x2048 texels and fewer. That the driver keeps such memory
  compressed under one of the two and not under the other is inferred, from an RTX 2080 at 620.85.02:
  there memory made for capture and replay, which the runtime makes none of on that driver, reads
  wrong in the same pictures, and is so mapped. An RTX 2080's ordinary memory and an RTX 5080 Laptop
  GPU's (615.71.09) read right. A buffer in a block taken with the word is kept from it. What is not,
  each texture counted at its making under the first cause that holds
  (`Metrics::textures_over_compressible_memory()` their sum, 0 on every other driver):
  - `Metrics::textures_over_compressible_no_type`: the card's host-visible device memory is a small
    heap of its own (an RTX 2080's is 246 MiB; a card or a system without resizable BAR), so no type
    fits the guest's buffers. Turning resizable BAR on closes it where the card has it. A form for
    such a card is known and not built: on the RTX 2080 memory for capture and replay that is
    allocated as exportable too, with nothing exported or imported, reads right with its textures in
    place, where without that pictures down to 256x256 texels read wrong. But that card's ordinary
    memory, which reads right, is slower as exportable: fills of 46 MiB took 0.53 ms against
    0.49, and a kernel's writes of a gradient, over exported memory, 8.9 % longer. No Vulkan answer
    tells a card that needs it from one that does not.
  - `Metrics::textures_over_compressible_heap`: the buffer was placed in a heap, whose block may hold
    optimal images and so stays in the Private type. A consumer that gives a heap's buffers and its
    textures blocks of their own closes it for the buffers.
  - `Metrics::textures_over_compressible_block`: the consumer took the block without the word.

  The memory's price was measured on the RTX 5080 Laptop GPU, over 128 MiB by turns: fills, copies,
  kernels' reads and writes and vertex fetches took the same time in either type within 2.1 %,
  inside the runs' own spread.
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
  or not its consumer ever suspends, which costs host time at each import and each free ([Imported
  blocks](SHARED-WITH-OTHERS.md#imported-blocks) has the figures).
- A device that does not report `bufferDeviceAddressCaptureReplay` takes no block again either
  (`Limit::NoCaptureReplay`): Mesa's lavapipe and KosmicKrisp do not.
- Where capture and replay is on ([Chosen by a query](FLOOR.md#chosen-by-a-query), [Capture and replay](FLOOR.md#capture-and-replay)), a device whose
  consumer never suspends makes its memory with the flags too. One measured row pays for them: on a
  Radeon 780M (Phoenix, RADV 26.3.2) the harness's `draw_full`, a synthetic test of 64 draws that
  each cover a 512 by 512 target, takes 216.5 us of GPU time against 215.9 without the flags (0.25%),
  in each of two sets of six runs a side. Every other harness row measured there, and every one on an
  RX 7900 XTX, an RX 550 and an Iris Xe, stays inside its own runs' spread.
