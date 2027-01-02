# Textures and samplers

## Textures

- `Device::new_texture(descriptor, index)` is `newTextureWithDescriptor:` at `index`: an
  optimal-tiling image of the descriptor in device-local memory, which reads zero until written
  ([Memory blocks and buffers](MEMORY.md)). The image is placed in a texture block: a Private block the
  device takes from its pool. An image of 16 MiB or less goes at the first place with room at its
  alignment in the 16 MiB texture blocks, in the order they were taken; a longer one in a texture
  block of its own length, which holds no other image, so its memory goes back to the pool with
  it. A place's length is the image's size rounded up to a multiple of 256 bytes, on every device,
  so no image starts in the 256 bytes another ends in: Mesa's ANV (26.2.6, on an Iris Xe) keeps a
  compressed image's compression data right after its texels, answers a size that ends with it, and
  the GPU writes that data by the whole 64-byte line, over what a neighbour wrote to the rest of the
  line. A texture block holds images alone, and a heap's answers round the same way (below). An image
  of a depth or stencil format takes the last room of a texture block and one of a colour format the
  first, and in an allocation of the pool no byte that held an image of the first kind ever holds
  anything else, nor the other way about, until the allocation is freed: so no depth or stencil
  image lies where a freed colour image or buffer lay (the known gaps say what a driver does there).
  Where the two kinds have used up an allocation between them, an image takes another one. A heap's
  `Stencil8` texture takes such a place too, and no byte of its heap (below).
  So a texture makes no allocation of its own. It has one only where the device requires one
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
  the attachment feedback loop ([Render encoders](RENDER-ENCODERS.md)). Its home layout is general where it has a storage
  element, shader-read-only where shaders only read it (depth and stencil read-only for a depth or
  stencil render target, a layout a pass attaches it in while its draws read it), and the attachment
  layout where only render passes use it; on a device with unified image layouts ([Floor](FLOOR.md): [Image layouts](FLOOR.md#image-layouts)) it is general
  whatever its usage, except an alpha plane that is at home in the feedback layout on a device
  with the attachment feedback loop ([Render encoders](RENDER-ENCODERS.md)).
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
  a texel, and the signed form of an unsigned BC4, BC5 or BC6H texture and the unsigned of a signed
  one, which Apple's page for the call does not list and Metal takes, its validation layer on as
  well (an Apple M3 Max, macOS 27.0.1). A texture of no such format is not mutable. A view of another format takes the image's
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
  (`OverCause::ViewStorage`, [Known gaps of textures](TEXTURE-GAPS.md)), whose optimal image is extended. Its home is
  then the general layout, and its own format's views take the usage that format holds. So its
  view of the stored format has a storage element, and `Metrics::extended_view_dispatches` counts
  the dispatches that write such a view at a slot; where the optimal query makes no such image it
  has none (`StorageElementCase::Unextended`), the one query that leaves a view so. A texture
  written through its storage alias ([Known gaps of textures](TEXTURE-GAPS.md)) is extended for the alias in the same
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
  format), and the device's image format query takes the image. Both `BGR10_XR` and both
  `BGRA10_XR` formats use the UNORM format of their bits (`A2B10G10R10_UNORM_PACK32` and
  `R16G16B16A16_UNORM`). Their views exchange red and blue, keeping blue in the low field
  for raw storage accesses. An identity function maps the codes of a `float` sample, gather
  or read to Metal's values where the texture's word names them, in a content that holds the map
  (`LoweringInputs::no_extended_slots` and `no_extended_handles` off). A state's own content holds
  it where a texture that needs it lives as the state is made: one of `BGR10_XR` or `BGRA10_XR`, or
  a view of `RGB10A8_2P_XR10` without its second plane, that shaders may read through its index. A
  draw or dispatch that binds such a texture at a slot its functions read as `float`, or, while one
  lives in its queue's program ([The runtime's device](DEVICE.md)), that runs a function that may reach a `float` colour texture through a
  handle, runs a content that holds the map whatever the state's own holds ([Known gaps of textures](TEXTURE-GAPS.md)). A mesh
  state, a state for indirect command buffers and a function compiled outside the runtime hold it
  from the start. A fragment function writes the codes and a pass clears to them. For linear XR a
  pass can resolve the codes, and a blend whose source the function can correct is Vulkan's blend of the codes ([Precision notes](../PRECISION-NOTES.md)). `BGR10_XR_sRGB` shares `BGR10_XR`'s UNORM image, and `BGRA10_XR_sRGB`
  `BGRA10_XR`'s. A draw or dispatch that binds a texture or view of either that shaders may read at a slot its functions read, or, while one
  lives in its queue's program, that runs a function that may reach a `float` colour texture through a
  handle, runs the state's content lowered for it (`LoweringInputs::xr_srgb_slots`,
  `xr_srgb_handles`), which takes the signed sRGB transfer after the device's sample, gather or
  read, or filters the decoded texels itself ([Known gaps of textures](TEXTURE-GAPS.md) says at which samples). What is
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
  draw and dispatch runs, holds no transfer. Clears, stores and blends of its attachments encode by the same transfer ([Precision notes](../PRECISION-NOTES.md)). A pass that resolves one averages linear values: the resolve is a
  draw of the runtime's own behind the pass's rendering, one for each layer, with two barriers
  (`Metrics::other_barriers`), which reads the samples through an element of set 1's fetch tail; on
  a device without that tail, or with a full one, it is refused (`RenderPassKind::Resolve`). Such
  samples take the sampled usage, and so no transient memory where the texture is `Memoryless`.
  Its levels are drawn from the level above in the same way ([Known gaps of textures](TEXTURE-GAPS.md)).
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
  (`DevicePackConversion` and `BicubicFilterArithmetic`, [Precision notes](../PRECISION-NOTES.md)), without anisotropy; the
  texture states the filter's as its static note (`Texture::precision_note`).
  Functions of every stage also read, sample, gather and write these planes through argument
  buffers. Write each plane's full [resource ID](../RESOURCE-ID.md#the-texture-word): the
  function finds the format in its word, and an ID that holds the index alone is read as a `float`
  image, undefined and not reported. While a plane that shaders may reach through an index lives
  on the device, every draw and dispatch whose functions may read or write a plain 2D `float`
  texture through a handle runs its content lowered for the planes
  (`LoweringInputs::padded_handles`), whatever the encoder declares; with none alive none does. A
  write through a handle needs storage writes without a format for the unsigned view. A function
  the runtime did not lower has no such content: while a plane lives, a draw or dispatch of one
  that may reach a `float` texture through a handle, or that binds a plane at its slot, is
  `Gap::TextureFormat` of the plane's format, cause `Conversion`.
- Other formats requiring conversion (`RGB10A8_2P_XR10_sRGB`, bfloat, YCbCr,
  decoded, copies-only, 24-bit depth held as 32-bit float) are
  `Gap::TextureFormat`. Past the query's extent, layers or sample counts it is
  `Limit::TextureSize` or `Limit::TextureSamples`.
- Refused as Metal refuses each descriptor (`Refusal::TextureZeroExtent`,
  `TextureExtentForType`, `TextureCubeNotSquare`, `TextureArrayLength`, `TextureLevelCount`,
  `TextureSampleCount`, `TextureSwizzleWithWrites`, and `DepthStencilTextureType` for a depth or
  stencil format of a 1D, 1D array or 3D type). A standalone texture of `Memoryless` storage
  (`Device::new_texture`, `Device::new_texture_for_views`) whose usage is `RenderTarget` alone,
  with the default swizzle and a single-plane format held without views of another format or a
  storage alias, but for multisample `BGR10_XR_sRGB` and `BGRA10_XR_sRGB` ones, whose resolve reads them, is backed as a transient attachment (`VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT`)
  in dedicated lazily allocated memory (`VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT`, without
  `HOST_VISIBLE` or `PROTECTED`) where the device offers such a memory type and its image format
  query takes the usage: depth and stencil targets on every such device, and colour targets whose
  format is read in place (both `BGR10_XR` and both `BGRA10_XR` formats among them) where the device reads colours in place (through input attachments
  without the feedback loop, or through coherent tile-image colour reads for single-sample 2D
  targets), with no `TRANSFER_DST` home clear. Where a pass attaches a transient colour target at
  colour 4 or past, or in a pass without the own inputs form, the texture lazily creates a
  non-transient Private fallback image that borrows its index's second element for attachment
  reads. Otherwise, or where the transient creation fails for want of memory or unfit memory
  types, a texture of `Memoryless` storage is made as a Private one is, an image in device memory
  of its own ([Known gaps of textures](TEXTURE-GAPS.md)), and in a heap of either class it is such an image too, at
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
  so that a pass renders into one depth plane of a level through a 2D view of it ([Render
  encoders](RENDER-ENCODERS.md)).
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
  layout and coming back, ahead of every command buffer committed after the call. The copies of
  calls with nothing else recorded in the upload between them, over any textures, share the barrier
  that leaves home and the one that comes back, up to 64 of them and until one writes a texel
  another of them wrote; a copy into a heap's texture or over memory another resource names has two
  of its own. It takes the
  bytes as `HostBytes`: from a slice, or from a pointer and a length (`HostBytes::from_raw`, for
  memory another party may write meanwhile, such as a guest's RAM), and reads them in place, each
  byte of the region once, by raw copies, deciding nothing from their values and keeping no
  pointer past the call: the CPU copies the region's bytes once, at the call, as Metal's does.
  Metal's call synchronizes with no GPU work on the texture, and the program has waited for what
  uses it: one committed before the call and not complete may read the bytes from before it or from
  after it, as the upload may go ahead of it in one submission.
  `get_bytes` records the copy out into the upload, submits it at once, waits for it and copies the
  bytes out, a read past 4 MiB band by band (the staging regions, below); as in Metal, the program
  has waited for the work that writes the texture. Programs read a picture a row a call, as WebKit
  does for `gl.readPixels`, so a call beside the last one copies more than it asks for, four times
  the last call's rows and at most 4 MiB, and keeps it for the calls that follow
  (`src/rows_ahead.rs`): they take it while the device was given nothing since, no submission and no
  upload, and only of an image in memory of its own, which no heap's bytes, buffer or other API
  names. A picture of 600 rows takes 6 copies in place of 600. Metal copies no texel a program does
  not ask for; here a call beside the last one may, which spares submissions and adds none: a box
  read beside the last one in its rows copies those rows whole, for two texels at most 256 KiB
  (16,384 texels of 16 bytes). Rows kept answer a call on a device lost since, with the texels read
  before the loss, where a call that copies answers the loss. A device keeps one such box between
  calls, in an allocation of at most 4 MiB (`Gauges::read_ahead_bytes`), until a call reads
  elsewhere or the device is quiet; calls made at the same time hold one each while they run, and
  the last to return leaves its own.
- A heap is a range of a Private or Shared block the consumer took at the heap's creation
  (`HeapRange`: block, offset, length), of the heap's storage mode. An exported block holds no
  heap texture's image (`Gap::HeapTexture`, [Exported blocks](SHARED-WITH-OTHERS.md#exported-blocks)).
  `Device::heap_texture_size_and_align(descriptor)` answers Metal's
  `heapTextureSizeAndAlignWithDescriptor:` with the device's own image requirements, not Metal's:
  the size rounded up to, and the alignment raised to, the device's `bufferImageGranularity`, so
  a buffer placed by the same answers never shares a granularity page with the texture, the size
  rounded up to a multiple of 256 bytes too, as a texture's place in a texture block is, and the
  alignment raised to its `nonCoherentAtomSize` too, so no two resources placed by the answers
  share a line of memory the CPU and the GPU may write at once ([Known gaps of memory blocks](MEMORY-GAPS.md)). The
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
  is system memory it reaches across its link, a Shared heap's texture, and in either class on
  every device a `Stencil8` one of any sample count, is an optimal image of
  its own in device memory, made as `Device::new_texture` makes one but not zeroed, and its range
  in the heap is left unused: it takes a place in a texture block or an allocation of its own,
  which spills as a texture's does, it aliases no other resource of the heap, so of two such
  textures alive at one offset neither holds what the other was given, which Metal's documentation
  nowhere promises of aliases, and no write of another moves it from undefined. Its placement is checked against
  `heap_texture_size_and_align`'s answers as one in the heap is, its uses take the heap's id in
  the hazard sets, a `use_heap` of its heap covers it, and it holds the block, as one in the heap
  does (the known gaps of textures). The host reaches its texels as any texture's, through
  `Texture::replace_region` and `Texture::get_bytes`, whose copies go through the GPU and flush or
  invalidate only their own staging bytes. The block's mapping over the image holds the device's
  own layout, which Metal's texture states nothing of, so the image's range needs no flush or
  invalidate of its own ([Shared memory's coherence](MEMORY.md#shared-memorys-coherence)). Textures may alias one another and the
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
  (`Refusal::BufferTextureFormat`), as Apple's page for the call takes a colour format alone and
  Metal's API validation ends the make of a compressed one ("Textures with compressed pixel formats
  cannot be created from a buffer"): a block-compressed texture over a buffer, a Private one
  included, is outside documented Metal and is no gap.
  Its image is the device's own linear
  image, bound at the texture's place in the bytes shaders reach (a Managed buffer's device copy,
  where it has one), made preinitialized so its move home keeps the bytes (in a dma-buf's import,
  made undefined for the dma-buf and acquired from the general layout by its move home: [Imported
  blocks](SHARED-WITH-OTHERS.md#imported-blocks)), and kept in the general
  layout through every use, copies included, so that it and the buffer stay host-accessible
  aliases, which Vulkan's memory aliasing says interpret their bytes alike: a write through the
  image touches only its texels' bytes, and nothing is copied that the buffer does not copy. The
  one exception is a pass that reads its render target through a texture or a fetch ([Render
  encoders](RENDER-ENCODERS.md)): it moves the image out of the general layout for those reads, to the feedback layout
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
  region's rows into a Managed buffer's device copy, with the bytes between them only while no
  command that may write the device copy was recorded; `get_bytes` reads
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
  buffer held as words lives in its queue's program (`Gauges::word_texture_buffers` counts every
  program's). Where none does and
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
  `DRM_FORMAT_MOD_LINEAR` image over a dma-buf ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)) the plane that ends past the
  dma-buf, that its driver refuses, that its driver lays elsewhere or that a driver-bug row says
  its driver misreads (`PlaneLayout`, the four together; each kind's cause
  names its `PlaneLayoutCause`) and its own import
  past half the device's
  allocation count, past that count, or with no fd to spare (`Allocations`). A texture in place
  over host memory's import counts its one restore pair under `HostMemoryRestore` ([Imported
  blocks](SHARED-WITH-OTHERS.md#imported-blocks)). `Counters::over_copy_kinds(from)` names each kind of copied texture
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
    command of the segment that reaches the buffer, before one that writes a texture of the
    buffer's heap whose bytes meet its own, and at the segment's end, whose end barrier then
    reaches the host. A draw that reads through an address outside its slots and declared
    resources may reach any buffer, so it takes back every such texture, but for the attachments
    of its own pass: Metal orders its read after what earlier draws rendered only by a memory
    barrier, so it takes those back only after one. Where one command may write the texture and
    writes, by an address, bytes of the same rows, the texture's image stands and what it wrote by
    the address is lost: a command's writes past its slots name no bytes. It may write the texture
    where one of its functions writes it at a slot, or where the encoder declares the texture
    written (`use_resource`) and one of them can write a texture through a handle, whether or not it
    did. A function that writes no texture leaves the texture as it was, whatever is declared, and
    so does each command of an indirect command buffer whose own state's functions write none. Metal
    reads Shared memory when the command buffer executes; every member of a group was committed
    before the group was submitted and none has been seen complete, so a CPU write between two
    members' commits races an uncompleted command buffer, and Metal does not define which bytes it
    sees; the bytes at the group's execution are one of the allowed outcomes.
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
    (`Device::new_heap_texture`) or a Managed buffer's device copy is placed over a texture's bytes
    in a Private block the consumer took, the texture takes the Shared rule above for the block's
    life, each submission that uses it copying it in: those write their bytes unseen by the
    events, which track a write by the bytes of the buffer it names (a heap texture's texels lie as
    the device lays them, and a write of a Managed buffer names the block of its own bytes). The
    block keeps 16 spans of such bytes, each out to whole pages of the device's
    `bufferImageGranularity`; past them the two nearest count as one with what lies between. An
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
  buffer's device copy, one that writes keeps the copy ([Known gaps of textures](TEXTURE-GAPS.md)). One form a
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
  a texture in place over host memory's import, and on no other make ([Imported blocks](SHARED-WITH-OTHERS.md#imported-blocks)).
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
  `Buffer::TILED_LEVELS_NOTE`, where Metal's are each GPU's own ([Known gaps of textures](TEXTURE-GAPS.md))
  (`Gap::MipmapFilter` for another format `generate_mipmaps` refuses or the device's blits do not
  filter, and for an integer format the device's blits do not take);
  `get_bytes` and `replace_region` of such a level reach the image's level, not the buffer, where
  Metal's `getBytes:` returns bytes of the buffer ([Known gaps of textures](TEXTURE-GAPS.md)).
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
- `Device::new_tiled_texture(descriptor, index)` makes the same texture before its bytes are at hand
  on the device, and `Texture::set_tiled_source(buffer, offset, bytes_per_row)` names them, before
  the commit of the first command buffer that uses it and again after each change
  (`didModifyData`). A guest makes many small tiled textures at once, each over a buffer of a page
  or two of its own memory; with these calls a consumer imports nothing as they are made, and at
  the commit that first uses them maps the pages of all of them side by side and imports that view
  once: one import and one free where a page each would take as many as there are pages. The naming
  owes the fill, which runs as every tiled texture's does; the runtime holds the buffer from the
  naming until the command buffer that took the fill has retired, and a naming that replaces one no
  submission took lets that one go at once. A commit is refused while a tiled texture its encoders
  name was given no bytes (`Refusal::TiledTextureSource`), and leaves the command buffer as it was:
  `CommandBuffer::tiled_textures_without_source` lists them. What Metal reads and writes in the
  texture's buffer is the consumer's to do: `Texture::get_bytes` and `Texture::replace_region` of
  its first level and `Texture::did_modify_data` are refused, each by its cause
  (`TiledSourceCause`). A fill sees every write of the command buffers that went before
  it, also one through another import of the same pages, as each ends with a barrier over all
  memory. A texture reached by its resource ID alone, which no encoder names, is not listed, and
  takes no fill, as no tiled texture does.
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
  2D or 2D multisample texture respectively, a 1D, 2D or 2D multisample texture as an array of its
  one slice, a cube's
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
  largest differences measured are in [Precision notes](../PRECISION-NOTES.md)
  (`metal2vulkan-degrade-compressed-texel-decode`). Metal accepts `RenderTarget` in the usage of
  a block-compressed texture. The texture keeps that bit, but its image needs no attachment usage.
  A render pass that names it as a colour attachment is refused (`Refusal::AttachmentFormat`).
- An ASTC texture of 8 bits a channel, linear or sRGB, and an ETC2 or EAC one, is made on a device
  whose format query offers no such format too, and one of ASTC's footprints 4 x 2 and 8 x 4, which
  no Vulkan format has, on every device. Each format's own query decides: where the device samples
  it, its own format holds it (the paragraph above). Else it is held twice. Its blocks lie in one
  Private allocation of its own, every level and slice
  tight, a cube's faces and a 3D texture's planes each a slice, and are its contents:
  `replace_region`, `get_bytes`, each copy of a blit encoder, a view's
  among them, and its saved contents move them, exactly. Shaders sample an optimal image of
  `R8G8B8A8_UNORM`, or of `R8G8B8A8_SRGB` for an sRGB format, and for EAC's 11-bit channels of
  `R16_UNORM`, `R16_SNORM` or their two-channel forms, whose texels the GPU works out of the
  blocks behind each copy into them (`metal2vulkan::pipeline::OwnKernel::AstcUnpack` and
  `EtcUnpack`): the codes Metal decodes of ETC2, of `EAC_RGBA8` and of an sRGB ASTC format; of a
  linear ASTC one the codes nearest Metal's values, at most 1/510 from them; and of an 11-bit
  channel the 16-bit codes nearest them, at most 1/131070 from an unsigned one and 1/65534 from a
  signed one. The texels pass to the image through a Private block of the runtime's, the one
  its private arena has, at most 16 MiB of them at once, which goes back once the command buffers
  that reached it have retired; one that cannot be taken fails the command buffer, or the
  `replace_region` call that asks for it. The copies of one blit encoder share the barriers around
  their unpacks, which stand at its end or before its next command that is no such copy, and the
  `replace_region` calls one commit takes share theirs; at most 64 copies share them.
  `Metrics::texture_unpacks` counts the dispatches. It is a 2D texture, a cube, an array of either or,
  of ASTC, a 3D texture, every type Metal makes one in, of any usage and storage mode, in memory of
  its own or in a heap. In a heap its image lies first in its range and its blocks behind it, and
  `Device::heap_texture_size_and_align` answers the two's bytes. It is one placement: a write over
  either by way of another resource leaves the texture's contents undefined, as Metal leaves any
  heap texture's. One of any other compressed format the device does not hold stays
  `Gap::TextureFormat`.
- `Device::pixel_format_info(raw)` is `MTLPixelFormatGetInfoForDevice` (Apple SPI): Metal's
  description of a raw pixel format value, its name, Apple's flags word, cast class and four
  words (a block's bytes and extent for a format of blocks), as an Apple M3 Max answers it under
  macOS 27.0.1, `PixelFormatInfo::INVALID` for a value it describes no format for.
  `Device::texture_level_info(query)` is `MTLGetTextureLevelInfoForDeviceWithOptions`: Metal's
  layout of one level of a texture, its 13 words, computed from that description. Both answer the
  same on every device and ask Vulkan nothing: a format described there may be one this device
  makes no texture of (`Gap::TextureFormat`), and the flags are Apple's GPU's and promise nothing
  about this device (a write to a texture with no storage element here is `Gap::StorageElement`).
- A texture's handle holds the device; what a command buffer keeps of it does not ([Teardown](DEVICE.md#teardown)).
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
  ([Known gaps of textures](TEXTURE-GAPS.md): its write runs, where Metal's validation stops it). Any texture binds, as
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
  as the codes of `BGR10_XR`, `BGRA10_XR`, an `_sRGB` twin of either or `RGB10A8_2P_XR10`: its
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
  the passes that resolve into it, or renders through its word ([Known gaps of textures](TEXTURE-GAPS.md)) (Metal's
  validation stops both; `Refusal::AttachmentUsage` names why another is refused).

### A texture's contents, saved and restored

For the consumer that ends a device and makes its textures again on a later one ([Replaying a
block's address](MEMORY.md#replaying-a-blocks-address)), `Texture::contents_info`, `Texture::export_contents` and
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
  on ([Known gaps of textures](TEXTURE-GAPS.md)).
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
  first did, and a tiled one owe its fill (one of `Device::new_tiled_texture` needs its bytes named
  again; after an import of contents it needs none).
- **After an import** the texture is as after a `replace_region` of it: the same copy commands wrote
  it, its image is at home, and nothing is owed that would write over it later.
- **How.** A texture of one sample goes through `vkCmdCopyImageToBuffer` and
  `vkCmdCopyBufferToImage`, which move a colour's bits as they are. One held as its blocks
  (Textures) moves those, in the form a device that holds the format writes, so either takes the
  other's, and its image is unpacked from them again. No Vulkan command copies
  between a buffer and a multisample image, so a piece of one passes through an image of the
  runtime's own, of the texture's format and samples and the piece's size, by `vkCmdCopyImage`; the
  runtime's own kernel fetches each sample out of it and its own draw writes each into it, a
  colour's through a view of the unsigned integer format of its bytes. The texture needs no usage
  for that, and the piece's image and its device memory live for the call alone. Of a format of
  depth and stencil both, that image takes the box's texels before the draw and both aspects go
  back. An import into a depth moves every slice to the copies' source and home again first, for
  the driver's resolve that writes into the next slice ([Known gaps of textures](TEXTURE-GAPS.md)).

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

## Sampler states

- `Device::new_sampler_state(descriptor, index)` is `newSamplerStateWithDescriptor:` at `index`
  of a live `IndexClass::Sampler` grant. `SamplerDescriptor` is the translator's, and so is each
  device sampler: `metal::sampler::vk_sampler` of the use, its create info
  `ash_interop::sampler_create_info`'s. A state takes a device sampler for each array it can be
  read through: the plain array always, the comparison array where its compare function is not
  `Never` (else that element keeps the array's default), the integer-texture array, nearest with the
  integer border colour, and the border array, the plain sampler with another border colour
  (`SamplerUse::with_other_border`: opaque white for a black one, transparent black for a white
  one), through which a sample of an extended-range texture past its edge takes the border's weight
  ([Known gaps of textures](TEXTURE-GAPS.md)). A state that reads no border has its plain sampler there. All are
  written at `index` before the call returns.
- Device samplers are shared: equal create infos, across uses and states, are one `VkSampler`,
  and a border colour no address mode reads is left out of a create info, so a nearest state
  clamped to the edge takes one sampler for its plain and integer-texture uses. They count
  against the device's `maxSamplerAllocationCount`, the arrays' two defaults among them; past it
  a state is `Limit::DeviceSamplers`. None is made at bind time. `Gauges::device_samplers` counts
  them, `Gauges::samplers` the states.
  A state that reads a border holds one device sampler more than one that reads none, its border
  array's, unless another use or state holds that create info: a black-bordered state's is the plain
  sampler of the same state with the opaque white border. So on a device of 4,000, Vulkan's least
  and what NVIDIA's driver answers, of which the defaults leave 3,998, 1,332 linear states that read
  a border can live at once where no two share a create info, and 999 with a compare function; of
  states that read none, 1,999 and 1,332.
- `SamplerState::gpu_resource_id` is its index and the translator's `SamplerWord` of its
  descriptor (`docs/RESOURCE-ID.md`).
- A state whose descriptor reads the border (an address mode of `ClampToZero` or
  `ClampToBorderColor`, both of which read the descriptor's colour) with an opaque-black border
  carries the static note `PrecisionNote::SwizzledOpaqueBlackBorder` (`SamplerState::precision_note`),
  decided by its descriptor alone on every device: sampled through a view whose component mapping
  is not the identity, its border is the device's answer where the device does not report
  `borderColorSwizzleFromImage` ([Known gaps of textures](TEXTURE-GAPS.md); [Floor](FLOOR.md), [Border swizzle](FLOOR.md#border-swizzle)). Other states
  carry none.
- A state's handle holds the device; what a command buffer keeps of it does not ([Teardown](DEVICE.md#teardown)).
  Once its last handle and the last command buffer that used it are gone, its elements read the
  defaults again and its index is free; a device sampler no other state holds goes to the reaper.
- Anisotropy is the device's own filter (`samplerAnisotropy` is in the floor). A cubic filter
  (`SamplerMinMagFilter::Cubic`, Metal's undeclared raw value 2) is made and filters as nearest, an
  x86 Mac's answer, where an Apple-silicon Mac filters it over a wider footprint ([Accepted differences](../ACCEPTED-DIFFERENCES.md)): its device samplers and its word are the nearest filter's. A descriptor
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
  indices of each sampler array ([Set 1 and index grants](SET-1.md)), whose `gpuResourceID` the slot pushes.
  No grant and no argument buffer's index reaches a variant element. A state keeps its 16 most
  recently bound variants for its later binds; a new one past them takes the place of the least
  recently bound one no command buffer holds, and where command buffers hold all 16, the new one
  is held by the binding command buffer alone and goes when it retires. Past 4,000 live variants
  device-wide a bind is `Limit::LodClampVariants`, and nothing is bound. The
  `lod_clamp_variants` gauge counts the live variants.
