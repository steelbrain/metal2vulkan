# Blit encoders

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
- A copy of any kind into level 0 of slice 0 of a texture whose depth or stencil passes render
  records an empty rendering before it: one texel of that level and slice, loaded and stored
  nowhere, so no texel changes. NVIDIA's driver (620.85.02 and 615.71.09) keeps a coarse depth of
  that level and slice, and renews it at a copy only where they are what the Vulkan command buffer
  attached last of the image. Without the rendering a draw is tested against the depths from before the copy, behind
  a pass over another slice or level (a cascade's kept casters copied under the moving ones) and
  behind an earlier command buffer of the submission that cleared or drew them. On an RTX 2080
  (620.85.02) an image of a stencil alone is tested so too, behind an earlier command buffer that
  drew it. The other levels and slices need none, and no other copy records one.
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
  own, it names the copy's images alone, moved or not, as the barrier after a pass does ([Render
  encoders](RENDER-ENCODERS.md)). Where it wrote a buffer, or a texture placed in a heap, over a buffer in place, of a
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
  operations are disallowed"; [Textures](TEXTURES.md#textures)).
- A region between two textures that starts inside the destination and ends past its edge lands the
  texels inside it and changes no other, along each axis: past the bottom, the right, the images of
  a 3D texture, and the one image of a 2D slice. The edge of a compressed level is its last block's.
  Plain Metal does so where its validation layer stops the call ("(destinationOrigin.y +
  destinationSize.height)(2176) must be <= height(2160)."), and macOS makes such a call: its viewer
  of High Performance Screen Sharing puts a display of 2160 rows together from strips of 544 (probe
  `copies_past_an_edge.m` in the conformance crate, an Apple M2 Max: 2,800 copies of random regions
  between textures of twelve formats).
- Refused: textures of two
  pixel formats or two sample counts, which Apple's page for the copy rules out and whose copy the Macs answer apart (`Refusal::TextureCopyMismatch`, whose doc has
  the measured rows), and what Metal's validation refuses, a region past the source's edge, where
  plain Metal repeats the texels of that edge, one that starts past the destination's, or one off
  its block grid (`Refusal::TextureRegion`), a size past the block the source level's edge rounds up
  to among them (8 x 4 from a level of 4 x 2), and a size of no whole blocks past either edge. A
  size of no whole blocks that stops at the source level's edge and inside the destination's level
  is off the destination's grid too: 4 x 2 texels of a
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
- Whole blocks that end inside one level's last block past its edge and not inside the other's, as
  the 4 x 4 block of a level of 4 x 2 texels into a level of 8 x 4, or back, which plain Metal copies
  whole: one extent stops at one image's edge alone, so they go through a Private block of the
  runtime's, out of the source by one command and into the destination by another, a barrier
  between the two. Counted in `Metrics::aside_copies` and `Metrics::aside_copy_bytes`; a known gap
  below.
- A row of a 1D texture into a row of one of another type, or back, is one `vkCmdCopyImage` on a
  device with `maintenance5` (`VUID-vkCmdCopyImage-srcImage-07743`).
- Not built (`Gap::TextureCopy`): one pixel format held in two Vulkan formats by the textures'
  usages, and a 1D texture with another type on a device without `maintenance5`.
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
  (rows of two pitches that cross), no such order is taken, and the copy goes through a Private
  block of the runtime's, every row out of the source before any is written, counted in
  `Metrics::aside_copies` (a known gap below).
- Two textures whose memory meets where one is placed in a heap (`Device::new_heap_texture`) are
  aliases. Metal's validation layer takes a copy between aliases in a placement heap only of
  entire texture surfaces (`copyFromTexture:toTexture:`, `copy_from_texture_to_texture`), or
  between two linear textures of one row stride, which are the textures in place above. So a copy between two heap textures that is not a whole level into a whole level, and
  any copy between a heap texture and a texture in place over a buffer, is refused
  (`Refusal::AliasingCopy`), as Metal's validation stops it: "blitting between aliasing resources
  is defined on a placement heap only when using a blit method copying entire texture surfaces,
  or when copying between buffers", and "... only when both textures are linear and have the same
  bufferBytesPerRow value" (an Apple M3 Max, macOS 27.0.1, probe `overlapping_alias_copies.m` in the
  conformance crate). Whole levels between two heap textures whose memory meets go through a
  Private texture of the runtime's, of the source's format, usage and sample count and as many
  levels and slices as the call names: all of them out of the source, then all into the
  destination, so that each holds the source's texels from before the copy, as an Apple M3 Max
  leaves them. Counted in `Metrics::aside_copies` (a known gap below). Two slices or levels of one heap texture are one image's, and copy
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
- A copy between a buffer and a multisample texture's colour, stencil, 16-bit depth or 32-bit float
  depth, which no Vulkan copy command takes (a buffer copy's image is single-sample), is the
  runtime's own work, in Metal's layout: copy unit `i` of a row of the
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
  `PrecisionNote::RoundedSampleDepthCopy` (`Texture::SAMPLE_DEPTH_COPY_NOTE`), a 32-bit float
  depth as `FragDepth` too, under the note of every upload into one
  (`Texture::FLOAT_DEPTH_UPLOAD_NOTE`; the known gaps of textures), a stencil as
  `FragStencilRefEXT`, and on a device without `VK_EXT_shader_stencil_export` by bits (the known
  gaps of render pipeline states). Out of it: one dispatch of the runtime's own kernel, an
  invocation a sample, which reads it through the texture's element of set 1's sampled-image array,
  its image at home, and stores its unit at the buffer's device address, a 16-bit depth as the code
  nearest its value, a 32-bit float depth as the bits of the `float` a fetch reads. The stencil
  beside a depth is read through the index's second element, which names a view of it from the first
  such copy on. The samples of a depth or stencil made without the usage of the way the copy goes
  pass through a texture between (the known gaps). A colour of any format whose texel is 1, 2, 4, 8
  or 16 bytes is written and read as the unsigned integers of those bytes (`R8_UINT`, `R16_UINT`,
  `R32_UINT`, `R32G32_UINT` or `R32G32B32A32_UINT`), so that no conversion touches a NaN, a signed
  zero or an sRGB code: through a view of its image where that is of the format or lists it, as one
  made with `PixelFormatView` usage does, and has the usage of the way the copy goes (`RenderTarget`
  in, `ShaderRead` out); read through its own element, or one of the fetch tail for a view of
  another format or a swizzled texture, made at the first such copy. Any other colour's samples pass
  through a texture between (the known gaps); no image or buffer of the runtime's lies between any
  other copy's. Each copy counts in `Metrics::sample_copies`, and its pipelines, each made once a
  device at its first use, in `Metrics::pipelines_created`. What of a multisample texture's bytes is
  not copied is in the known gaps of blit encoders.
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
  `overlapping_alias_copies.m`). Where rows of two pitches cross, the region goes through a
  Private block of the runtime's, as between two textures. Where the region's bytes meet the memory of a texture placed in
  a heap, the two are aliases in a placement heap, and the copy is refused
  (`Refusal::AliasingCopy`), as Metal's validation stops it, in the words quoted for two textures
  above; with the layer off an Apple M3 Max gives the source's bytes. Metal leaves a copy between a
  buffer and a texture over its bytes undefined; the answer between a buffer and its texture was not
  recorded on a Mac, and is the one an Apple M3 Max gives between two textures over one buffer.
- Refused (`Refusal::BufferCopyLayout`), as Metal's validation stops them: an offset or row stride
  of no whole number of a format's texels, rows or images closer than the region's, and a region
  past the buffer's end. Metal reads no row stride of a region one row high and no image stride of a
  region one image deep, and neither does the runtime. What no copy command reaches where it lies in
  the buffer, though Metal copies it, goes aside: from the buffer to a Private block of the
  runtime's and from there to the texture, or the other way, a barrier between the two copies. That
  is, of an image whose offset in the `VkBuffer` shaders reach is no multiple of 4, the first column
  of a 16-bit depth and up to three of a stencil, the rest of its rows copied in place; and the whole
  of an image of any other format at an offset of no whole number of its texel blocks, or whose rows
  lie no whole number of a compressed format's blocks apart. Counted in `Metrics::aside_copies` and
  `Metrics::aside_copy_bytes`; a known gap below. Not built: what `replace_region` and `get_bytes`
  refuse (`Gap::TextureBytes`), but for a plane option's copy of a format of depth and stencil both.
- A copy of a texture whose blocks the runtime unpacks ([Textures](TEXTURES.md#textures)) moves them between buffers, so none
  goes aside for its offset or its stride; one onto blocks of its own source does, through a Private
  block (`Metrics::aside_copies`). Copies into such textures that meet no block of one another
  share their barriers, as copies between buffers do.
- `copy_from_buffer_to_buffer` is `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`:
  one `vkCmdCopyBuffer` region between the bytes shaders reach (a Managed buffer's device copy,
  where the device keeps one), between the same two barriers as a fill, a copy into a Shared
  buffer marking the segment as a copy into one does. A size of 0 copies nothing. Any offsets and
  any size copy, each byte of the range and no other: Apple's page for the call asks for
  multiples of 4 on macOS, and plain Metal copies such a range exactly (an Apple M3 Max on macOS
  27.0.1, its validation layer on as well, which took the copies without a word; an AMD Radeon Pro
  5300M and an Intel UHD Graphics 630 on macOS 26.7.1; probe `blit_buffer_copy_unaligned.m` in the
  conformance crate). Refused, as Metal's validation stops it: a range past either buffer's end
  (`Refusal::BufferCopyRange`). A copy whose two ranges share bytes leaves the source's bytes from
  before it, as memmove does. Within one buffer, Apple's page for the call allows it only "if size
  is less than the distance between sourceOffset and destinationOffset", yet Metal runs any such
  copy, its validation layer on as well, and leaves memmove's bytes on an Apple M3 Max (macOS
  27.0.1; the conformance case `buffer-blit-overlapping-copies`) and an AMD Radeon Pro 5300M (macOS
  26.7.1), 64 bytes to 16 MiB, forward and backward, Shared and Private; on an Intel UHD Graphics
  630 there it leaves others where the destination lies past the source and the size is 64 KiB or
  more, and memmove's in every other form tried. Two buffers whose ranges share bytes (placed over
  each other in a heap, or in one block) are aliases, which Metal's validation names among the
  defined copies between aliases in a placement heap ("... or when copying between buffers"): an
  Apple M3 Max leaves memmove's bytes between two buffers at offset 0 of a placement heap, 64 KiB
  with the destination 4 or 4096 bytes past the source and the reverse (probe
  `overlapping_alias_copies.m` in the conformance crate; the validation layer ends that process
  inside its own aliasing check, "-[MTLDebugBuffer width]: unrecognized selector"). No
  `vkCmdCopyBuffer` reads a byte it writes
  (`VUID-vkCmdCopyBuffer-pRegions-00117`), so the copy goes in chunks no longer than the shift
  between the two ranges, one `vkCmdCopyBuffer` a chunk, the chunk at the end the shift points to
  first, a barrier between two: a shift of n bytes takes the size over n commands,
  rounded up (1 MiB moved by 4 KiB takes 256, with 255 barriers between them, and 1 MiB moved by 64
  bytes takes 16,384), and a copy that takes more than 65,536 is `Limit::OverlappingCopy` (Known gaps of blit
  encoders). Two ranges on the same bytes copy nothing. Copies in a row, each writing no byte
  another of them reads or writes, share one pair of barriers and may run at once: the first that
  meets one of them, or any other command, waits for them all. Such a run holds 32 ranges, those
  that go on where another ends counted as one, and the copy past them starts the next run (Known
  gaps of blit encoders). Two ranges meet where they share a byte of one block, through one buffer
  or two. A copy between two render encoders goes ahead of both where its order does not matter
  ([Render encoders](RENDER-ENCODERS.md), "One rendering for render encoders in a row").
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
  that is not Managed; the runtime does not refuse it. `synchronize_texture` is
  `synchronizeTexture:slice:level:`, the same of one slice of one level.
- `optimize_contents_for_gpu_access`, `optimize_contents_for_cpu_access` and the form of each for
  one slice of one level (`..._of_level`) are Metal's four layout hints. They change no texel and
  record nothing.
- `generate_mipmaps` is `generateMipmapsForTexture:`: each level below the texture's first made
  from the level above it, over each slice, by one `vkCmdBlitImage` a level with the linear
  filter, the device's filter under the static note `PrecisionNote::DeviceFilteredMipmaps`
  (`BlitCommandEncoder::GENERATE_MIPMAPS_NOTE`; Apple states no filter). A view's levels and
  slices are its own. The levels leave home behind the copy's first barrier, with one barrier
  between each level and the next, and come back in the last, a copy's second barrier. A texture
  of one level records nothing. Refused (`Refusal::MipmapFormat`), as Apple defines mipmaps of
  colour-renderable, filterable formats alone: a depth or stencil, compressed, YCbCr or integer
  format. Not built (`Gap::MipmapFilter`): an image the device's blits do not filter linearly (its
  format query), one that holds its pixel format through a conversion that is not linear (the
  extended-range formats held raw, YCbCr) or beside a second plane (`RGB10A8_2P_XR10`). A `BGR10_XR` or `BGRA10_XR` texture's levels are the device's filter of
  its codes, which are linear in its values; Metal's differ (Known gaps of blit encoders). A view in
  another format than its image's (an sRGB view of a `RGBA8Unorm` texture), whose values a blit of
  the image would not average, has its levels drawn: each slice of a level by the runtime's own
  draw, which weighs the four texels the linear filter does, reads them through the view and writes
  through an attachment view of the view's format, one barrier between each level and the next. So
  has a texture whose format the device renders but does not filter in a blit (Known gaps of blit
  encoders names the rest), and one that renders through its word (`WordAttachment::of`), read as its
  own format, the word of each mean stored, an `RGB9E5Float`'s mantissas truncated, as an M3 Max's
  are (the conformance recording `mipmaps-of-drawn-words`). So have a `BGR10_XR_sRGB` and a
  `BGRA10_XR_sRGB` texture, whose codes the draw decodes and encodes itself. A cube's faces are read as a 2D array's
  slices, and a 3D texture's level is drawn a depth plane at a time, each between two planes of the
  level above. An Apple M3 Max averages the values of such an sRGB view
  too (the conformance recording `blit-generated-mipmaps-srgb-view`).
- The blit commands that are not built are those marked missing in [docs/METAL-COVERAGE.md](../METAL-COVERAGE.md), under
  `MTLBlitCommandEncoder.h`.

## Known gaps of blit encoders

- A copy between a buffer and a texture copies the part of its region that no copy command reaches
  in the buffer (above) twice, where Metal copies it once: Vulkan takes an image's first byte in a
  buffer only at a multiple of its texel block's bytes, and of 4 for a depth or stencil aspect, on
  every device (`VUID-VkCopyBufferToImageInfo2-dstImage-07975` and `-07978`), and no feature lifts
  it for a queue that draws. Two bytes a row of a 16-bit depth, up to three of a stencil, and the
  whole region of compressed blocks: `Metrics::aside_copy_bytes`.
- A copy between two textures of compressed blocks that end past one level's edge and not past the
  other's copies them twice, where Metal copies them once (above): no one extent of Vulkan's copy
  command names both regions, on any device. `Metrics::aside_copy_bytes` counts the bytes.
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
- A copy between buffers whose ranges meet, or of an indirect command buffer's commands onto its
  own, that takes more than 65,536 `vkCmdCopyBuffer`s is refused (`Limit::OverlappingCopy`), where
  Metal copies the bytes: such a copy takes one for each shift's length of its range, so 64 KiB
  moved by one byte go and one byte more does not. Trigger: a guest's copy the limit counts.
- `generate_mipmaps` draws a level (above) of a texture that shaders read (`ShaderRead`, or a render
  target, which this runtime samples) and whose image is a colour attachment: a render target's, or
  one of a format the device renders, a 3D texture's of more than one level where it was made with
  `PixelFormatView` usage, or one the device renders through its word (`WordAttachment::of`), of
  every type. Any other is `Gap::MipmapFilter`, where Metal makes the levels; and so, on
  a device whose set 1 has no fetch tail, or a full one, is one its own view does not read so: a
  cube, a swizzled texture, and a target made without `ShaderRead`.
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
- A pass that loads a `BGR10_XR` target leaves the two top bits of a word no draw writes as they
  were, where a pass of Metal's writes them as ones in texels it only loads (an Apple M3 Max, macOS
  27.0.1, `surface-targets-of-each-format`, which compares the other thirty). A draw's store writes
  them as ones on both. No channel holds them and no shader reads them: only the host, or a copy,
  that reads the target's raw bytes sees them.
- A fill whose whole words are fewer than 64 KiB and start at a nonzero multiple of 64 KiB of the
  `VkBuffer` its bytes lie in, a blit's `fill_buffer` or a zero fill in the upload, writes its first
  word by one `vkCmdUpdateBuffer` of four inline bytes and the rest by `vkCmdFillBuffer`, one
  command and four bytes of command-buffer data more than the fill alone, on every device: such a
  fill was observed on one device to leave the range untouched; the cause is not identified.
- A blit's copy between a buffer and a multisample colour texture whose image has no view of its
  texel's bytes as unsigned integers passes through a texture of the runtime's own of the texture's
  format, whose image lists that one, of the region's size and the texture's samples, which the
  command buffer keeps until it retires:
  one `vkCmdCopyImage` between the two, and its two barriers, more than Metal copies, on every
  device. It is so of every format but `R8Uint`, `R16Uint`, `R32Uint`, `RG32Uint` and `RGBA32Uint`
  in a texture made without `PixelFormatView` usage, and of those too where the copy goes in without
  `RenderTarget` usage or out without `ShaderRead`. An image whose format list held the integer
  format beside its own would need no copy, but a multisample render target would then lose its
  delta colour compression on AMD's GFX10 and GFX10.3 under Mesa's radv (26.3.2, as its source
  reads) wherever the two formats differ in channels or one is a float, in every pass of a program
  that never makes the copy. That device copy may write another code of the same value, as it does
  in a program's own blits ([A texture's contents, saved and restored](TEXTURES.md#a-textures-contents-saved-and-restored)): on a Radeon RX 7900 XTX (RADV, Mesa 26.3.2)
  an `R8Snorm` sample of `0x80` came in as `0x81`, both -1.
- So does one into a multisample depth or stencil texture made without `RenderTarget` usage, whose
  image takes no attachment usage for the draw to write through, and one out of a texture made
  without `ShaderRead` usage, which has no element of set 1's sampled-image array for the kernel to
  read through: a texture of its own format, on every device. A depth image that took both usages
  beside its own would need no copy, but Metal's usage says which the program needs, and on some
  devices a sampled depth is compressed less.
- A copy between bytes and a multisample texture is refused (`Gap::TextureBytes`,
  its cause each): of a colour held in two planes (`Multisample`); and out of a texture whose
  samples pass through one between, or a swizzled one, where the device has no fetch tail for the
  kernel's element, or it is full (`MultisampleUnread`).
- A copy whose source and destination share memory in no order a copy command keeps copies its
  bytes once more than Metal does, as no Vulkan copy command reads bytes it writes
  (`VUID-vkCmdCopyImage-pRegions-00124`, `VUID-vkCmdCopyBufferToImage-pRegions-00173`,
  `VUID-vkCmdCopyImageToBuffer-pRegions-00184`): out of the source into memory of the runtime's
  own, and out of it into the destination, counted in `Metrics::aside_copies`. Two shapes do:
  - rows of two pitches that cross over one buffer, between two textures in place or a buffer and
    one, which neither a cut along one axis nor the rows one at a time from one end order. An order
    of rows from where they cross would spare the copy; it is built when a replay stream or a walk
    counts one;
  - whole levels between two textures placed in a heap whose memory meets. The device lays each
    one's texels out as it chooses, so no cut of the copy into several is known to read no byte it
    writes. The texture between is made at each such copy and freed once the command buffer
    retires.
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
