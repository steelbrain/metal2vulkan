# Memory shared with other APIs

## Imported blocks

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
  a submission begun after the import was made has completed (Settled imports, below). Under
  Linux's amdgpu before 7.3.10 that free can stop the whole machine, so there a consumer hands over
  a dma-buf of a memfd's pages instead ([Known gaps of memory blocks](MEMORY-GAPS.md)).
- `Device::import_dma_buf((fd, bytes), length, release)` (unix) imports `bytes` of a dma-buf as a
  block of `length` bytes (Padding, below)
  (`VK_EXT_external_memory_dma_buf`) only on a device whose Shared memory type is host-coherent,
  and only into a host-visible, host-coherent type the buffer's requirements list, chosen once
  from the fd's query (`vkGetMemoryFdPropertiesKHR`). The query's first type is the driver's word
  for where such an import lives. Where it is a host-visible, host-coherent type the requirements
  list, the import takes it. Where it is device-local, the import takes the first type the query
  offers that the requirements list and that is device-local, host-visible and host-coherent, in
  that first type's own heap. A dma-buf of a device's own memory is the one other case (Device
  memory, below). Anything else is refused. A device whose Shared type is not
  host-coherent ([Shared memory's coherence](MEMORY.md#shared-memorys-coherence)) refuses every other dma-buf with
  `Limit::ImportCoherence`,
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
- `Device::move_blocks(onto, moves)` (unix) takes that cost off a consumer with many small imports:
  it moves blocks of dma-bufs into `onto`, one more block the consumer made by `import_dma_buf` over
  one dma-buf that holds the same pages, each block's at an offset that is a multiple of the
  granule (Moved blocks, below).

Each import returns the block and the index of the memory type it imported into, and refuses before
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

Device memory: a dma-buf of memory the host does not map, as a video decoder's driver exports its
pictures, offers only device-local types that are not host-visible, and `import_dma_buf` and
`import_dma_bufs` take the first of them, on a device with `VK_EXT_queue_family_foreign`, whether or
not its Shared type is host-coherent. Its block is `MemoryClass::Private`, so its buffers and
textures are Private, and a zeroed buffer in it is zeroed by a GPU fill. Another API writes it, so
each `vkQueueSubmit2` part that uses it acquires it from `VK_QUEUE_FAMILY_FOREIGN_EXT` and releases
it after, a texture in place over it with it (`Metrics::external_acquires`,
`Metrics::external_releases`), as an exported block's does. The consumer orders the two sides: the
runtime waits for no work of the other API, and reads no fence the dma-buf carries. It commits the
command buffers that read a picture once the decoder has completed it, after
`Block::external_writes_done()`, and has the decoder write the picture again once they have
completed. The bytes are read as they lie, so the consumer asks the decoder for a linear layout and
names its offsets and pitches. A type with no property flag beside those counts for nothing, as
NVIDIA's Linux driver offers one for every dma-buf. Where the query offers any other type, the
memory is imported by the rule for the consumer's pages, or refused (`Limit::ImportType`).

Padding: the memory a guest names seldom ends at a multiple of the granule, so the calls for
dma-bufs take the block's own `length` apart from the dma-bufs' bytes. The bytes past it, fewer than
a granule, are the consumer's, which backs them with pages the guest does not own. The block's
length ends every buffer placed in it (`Refusal::BufferPastBlock`), so it ends every descriptor and
every length the runtime pushes: a shader's read past a buffer over the whole block reads zero, not
the padding ([Bound kernel buffers](FLOOR.md#bound-kernel-buffers) has the bytes a rounding admits, none where the block's length is
a multiple of 4). A length of 0, past the dma-bufs' bytes, or a granule or more below them is
refused (`Refusal::ImportLength`). The memory gauges count the bytes imported.

On a device that replays an import's address ([Replaying a block's address](MEMORY.md#replaying-a-blocks-address)), one dma-buf's import of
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

Moved blocks: a driver may name every import of the device to the kernel with every submission, as
RADV does, whatever the submission uses. A consumer whose guest keeps many small no-copy buffers
brings their number down with `Device::move_blocks`. It makes one dma-buf of all their pages (a
udmabuf takes runs of any pages, a spare page named again and again for the padding), imports it
with `import_dma_buf` on any thread and beside any work, and then moves the blocks, by their
numbers, a few a call.

- A move binds a block's sparse buffer, whole, to the new import, by `vkQueueBindSparse`: the same
  buffer at the same device address, so its number, its length, its `gpu_address`, every
  `Buffer` in it and its capture are what they were, and nothing is copied. That the dma-buf holds
  the block's pages in its order is the consumer's word: the runtime cannot read which pages a
  dma-buf names, and a block moved over others reads those.
- It is refused, with nothing moved, while any submission of the runtime's has not completed
  (`BlockMoveRefused::InFlight`): Vulkan leaves it to the application to order a change of a
  sparse binding against the accesses through it, and a shader may reach any block by its address.
  The consumer calls it when its queue has run empty, for one from the completed handler of the last
  command buffer in flight, and again at the next such moment where it was refused. The runtime's
  own submissions count, an upload's among them.
- The check and the bind hold the runtime's queue lock. A commit that comes meanwhile makes its
  `vkQueueSubmit2` after the bind, and that submission waits on the GPU for the bind's timeline
  value, as it does after an import over several dma-bufs. The call waits for nothing on the GPU.
- The bind takes the host longer the more blocks it moves: one to four a call fit a short idle gap.
- The imports a block leaves are freed on the block-maker thread once nothing holds them. A
  texture in place over a buffer of the block is bound in the import it was made in, and holds it
  until it goes; it and the buffer stay two views of the same pages, ordered by the same global
  memory barriers as before the move. A texture made later takes the new import.
- Each block's `release` still runs at that block's end, never at the move. `onto`'s runs once
  `onto` and every block moved into it are gone; the consumer drops its handle of `onto` as soon as
  it has moved what it wants there. Until then all of that dma-buf's pages stay imported, those of
  blocks already gone too, so it is for blocks that live long.
- Any other refusal is `Refusal::BlockMove` too and names the block: gone, an offset off the
  granule or past the dma-buf's end, another memory type, named twice, or a buffer that is not a
  sparse one. A block over several dma-bufs always has a sparse one, and a block over one dma-buf
  where its address can be taken again ([Replaying a block's address](MEMORY.md#replaying-a-blocks-address)). A device without a granule
  refuses the call with `Limit::NoImport`.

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
address alone; [Memory blocks and buffers](MEMORY.md)); then the block-maker thread frees its memory, which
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
millisecond apart. Where the device is lost, the memory is freed and `release` runs at once, as
Vulkan has every wait on a lost device return. That does not say that the GPU stopped writing: work
submitted before the loss may still run, and the content of imported memory is undefined from then
on (Vulkan 1.4, "Lost Device"). So a consumer hands pages whose `release` ran on a lost device to
nobody else while the process lives. `Device::quiesce` frees what was given back before it, and the
device's teardown the rest, so no `release` is left once the last handle's drop returned. The rule
is the same on every device, as no Vulkan query names the drivers that need it: Intel's driver for
Windows (101.2140, on a UHD Graphics 630) loses the device where the pages of an import that no
completed submission followed are unmapped within some tens of microseconds of its making, with
other work in flight or before the queue's first submission, though `vkFreeMemory` has returned.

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
Shared block of the runtime's own ([Textures](TEXTURES.md#textures)), on a device that offers a linear image for a
dma-buf import without asking a dedicated allocation. Of the devices run, that is lavapipe alone;
the Radeon 780M and the RX 7900 XTX (RADV) take the explicit image below, and the others are in
[Known gaps of memory blocks](MEMORY-GAPS.md). Its image is the device's linear image made for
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
acquire's old layout is general by the same convention as the later ones ([Known gaps of memory
blocks](MEMORY-GAPS.md)); the undefined layout there would discard the bytes. No command names an image made with
external memory info in the preinitialized layout: Vulkan names that layout as one an image is made
in, which such an image may not be (`VUID-VkImageCreateInfo-pNext-01443`), and, under its memory
aliasing, as the old layout of a move after host writes through an alias. The buffer's range is in
the barrier because an acquire of the image alone would leave undefined "the contents of any portion
of another resource which aliases memory that is bound to" it. From then on, the image stays in the
general layout, a host-accessible alias of the buffer, as in place over a Shared block. A second
texture over the same bytes acquires them again at its own move home.

Where the device makes no such linear image for the texture (the external image query refuses the
dma-buf handle with linear tiling, answers it dedicated-only, or falls short of the texture's
extent, or the linear tiling lacks a feature the texture's uses need), or makes it but lays its rows
at another pitch than the texture's or needs an alignment the texture's place does not meet, the
texture is in place as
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
such a plane's rows at a larger pitch ([Known gaps of memory blocks](MEMORY-GAPS.md)). The cause's
`PlaneLayoutCause` says which of the four (`PastDmaBuf`, `Refused`, `Moved`, `Misread`) took the
copy, in each copied kind's `OverCause` ([Counters](DEVICE.md#counters)). Where the linear image was made first and
missed, the explicit one is asked after it, and where that is not in place either, for any of these
causes or the import's below, the copy keeps the linear image's cause, `OverCause::Pitch` or
`OverCause::Alignment`: a kernel may then still take the rows of a texture copied for its pitch with
no copy.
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
texture. Its cost is in [Known gaps of memory blocks](MEMORY-GAPS.md).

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
texture's texels into a Private block of the runtime's and a copy of them back, inside the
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
write-back. Both copy the texels alone, row by row: no byte between two rows and none behind the
last one, which are the program's, and a CPU that writes them while the make runs loses nothing.
(Vulkan lets the move write "all memory bound to the image subresource range", section 7.6, and so
those bytes too, where the image's memory holds them.) The bytes the host wrote before the make,
and those the commands submitted before it wrote, are what the image holds after it (the save runs
on the GPU after the submission, section 7.9), and a host write once the make returns is the
program's, which no later submission from any queue touches. Metal's make touches no bytes, and a
CPU write to a Shared buffer that no pending GPU command uses is defined; a save and write-back at a
later submission would let one thread's commit revert another thread's write. The make waits for the
GPU work already submitted. Its wait for the batch returns only once the batch completed or the
device is lost: a `vkWaitSemaphores` that fails for want of memory or with `VK_ERROR_UNKNOWN` leaves
the batch pending, so the call is made again, and no write-back runs after the make returns, with an
error or without. The two copies count under `OverCause::HostMemoryRestore` (a cause of their own,
so that `OverCause::HostMemory` counts a copied texture's copies at its uses alone), each of the
texels' bytes (and in `over_copies`, `over_copies_imported` and `bytes_copied`), the block goes back
once the upload retires, and the texture counts in `Metrics::textures_in_place_over_imports` at its
making. From then on the image stays in the general layout, a host-accessible alias of the buffer
(section 12.11): a later use copies nothing, and the host and the device see each other's writes
through it as through the buffer. While the make runs, a host write to a texel from another thread
may be lost and a host read of one may see it undefined ([Known gaps of memory blocks](MEMORY-GAPS.md)). On a discrete
or virtual device the texture is the counted copy below, since its shaders would read the host's
memory across the device's link at each use, slower there than the copy ([Known gaps of memory
blocks](MEMORY-GAPS.md)).

The caller's fence. `Buffer::new_texture_in_place_fenced` makes the texture as
`new_texture_in_place` does, and takes a `RestoreFence`, two calls of the caller's that the runtime
makes on this make alone, the one that restores, on the make's thread. In order: the make waits for
the GPU work already submitted, calls `before`, adds the image's move home to the upload, flushes
it, waits for the batch that carries it, and calls `after`. Between `before` and `after` the runtime
saves, moves and writes back the texels, so a host write to one in that span is lost, and a
host read of one then may see it undefined. The span holds the upload's batch and the GPU work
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
(`Refusal::TextureNotInPlace`, the descriptor's) included, and the
make is the same with a fence or without one: an unused seam costs one branch. Metal's make touches
no bytes, so Metal has no such span.

Anything else is the counted copy of a texture over a buffer: an image of its own, which the
device copies the buffer's bytes into before the submissions that use it and back after a
command writes it (`Metrics::over_copies`, `Metrics::over_copies_imported`). That covers a
texture over several dma-bufs, a texture over host memory's import on a discrete or virtual
device, or where a query does not take it ([Known gaps of memory blocks](MEMORY-GAPS.md)).
In every form the buffer stays the import itself.

## Exported blocks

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
type (an opaque handle's in its Shared type where the driver-bug row
`floor::DriverBug::OpaqueSurfaceCompression` applies, [Known gaps of memory blocks](MEMORY-GAPS.md)), dedicated to the
one buffer that spans it (`VkMemoryDedicatedAllocateInfo`), never a range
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
`Gap::HeapTexture` (a heap's texture buffer, which has no image, is made there, and a `Stencil8`
one, whose image is one of its own). The `Block`
handle states no address (`BlockInfo::gpu_address` is `None`): an address of the block's memory
goes out only as `Buffer::gpu_address` of a buffer in it, which counts in
`Metrics::exported_blocks_addressed` ([Textures](TEXTURES.md#textures) over a buffer, the exported block's rule).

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

## Exported surfaces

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
  creation enabled `linearColorAttachment` ([Floor](FLOOR.md), [Linear attachments](FLOOR.md#linear-attachments)),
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
the plane's load action is `Load`, a copy into the stand-in at its begin, each counted ([Known
gaps of render encoders](RENDER-ENCODER-GAPS.md)): beside a colour attachment that is not a marked plane, beside a depth or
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
attachment of its own pass through the loop, as it reads a texture of an image of its own ([Render
encoders](RENDER-ENCODERS.md)): the pass moves the plane's image from the general layout to the feedback layout and
back. Where the query refuses the feedback usage, or the images with it do not hold the layout
and the images without it do, the plane takes none, and a draw reads it through its shadow, the
counted copy a device without the loop takes ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)). The image stays a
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
`MemoryType`, or `DriverBug`, a driver-bug row's ([Known gaps of memory blocks](MEMORY-GAPS.md)). The
surface is then an exported block (as above) laid by the same rule at the tightest pitch the
multiples allow, and each plane's texture is a texture over a buffer in it, an image of its own
that the submissions copy the bytes into and back (`Metrics::over_copies`): in, once after each
`external_writes_done` or other change of the bytes ([Textures](TEXTURES.md#textures) over a buffer, the exported block's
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
([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)). The image is mutable where it lists more than its own format, and
it lists at most two more, the two places it asks beyond the texture Direct3D 11 made: the
descriptor's format where it differs (a chroma plane of `R16Uint` under an `RG8Unorm` texture, the
same bytes per texel in Metal's same view class), and the descriptor's sRGB sibling, which a guest
may view the plane through (`R8Unorm_sRGB` of an 8-bit luma), where the device holds it and the
import query takes the list. A 10-bit luma (`R16Unorm`) lists none and is not mutable. A view of
any other format has no in-place form on the import: it is `Gap::TextureView` of
`TextureViewKind::SurfacePixelFormat`, and the consumer answers it with a counted copy of the
plane ([Known gaps of memory blocks](MEMORY-GAPS.md)). The consumer keeps and closes the handles.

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

## The hand-over contract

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
