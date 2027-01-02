# Set 1 and index grants

Shaders reach textures and samplers by index (`docs/RESOURCE-ID.md`). Every pipeline takes set 1,
one descriptor set the device makes at creation, of eight arrays whose element `i` is the object
whose `gpuResourceID` holds index `i`: 65,536 sampled textures and then 65,536 second elements
(binding 0, plus an optional 4,096-element fetch tail past `2 * 65,536` when the device's
update-after-bind limits fit it beside set 1, set 2, set 3 input attachments, colour attachments
and set 0, for unswizzled `[[color(n)]]` fetches of swizzled attachments on feedback-loop and
shadow paths, a texture's view in the general layout for draws that sample its image beside what
their pass renders ([Render encoders](RENDER-ENCODERS.md)) and unswizzled blit readback of swizzled multisample
depth/stencil textures and of multisample colours as their bytes), 65,536 storage textures and then
65,536 level elements (binding 1), 8,000 samplers of each use, plain, depth comparison, integer
texture and plain with another border colour (bindings 2, 3, 4 and 7), and 65,536 uniform and 65,536
storage texel buffers, the texture buffers (bindings 5 and 6). A texture's index is the same element
of both texture arrays: one with a storage view takes both, any other the sampled one alone, and its
storage element stays null. A texture buffer's index is the same element of both texel-buffer
arrays: the uniform one where shaders read it, the storage one where they write it, the other null;
its texture elements stay null, as a texture's texel-buffer elements do. Every binding is partially
bound, updated after bind and updated while unused elements are pending, so an object's element is
written once, as it is made, with no lock, and never rewritten for layouts. A command buffer binds
the set for compute before its first kernel that reads one of its arrays, and a render pass before
its first draw.

Set 2 is the second-plane array, on a device whose update-after-bind limits hold it beside set 1
(`DeviceProfile::second_planes`: 262,400 sampled images a stage and a set, with the per-stage
resources and the descriptors in all pools that go with them; the floor holds 196,608): binding 0,
65,536 sampled images whose element `i` is the second plane of texture `i` where Metal holds its
format in two planes, a null descriptor elsewhere, and 256 elements past them, one for the life of
each texture over a surface's two planes whose alpha a draw reads as its own attachment's through
the feedback loop ([Known gaps of textures](TEXTURE-GAPS.md)). The device makes its layout and no set of it.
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
that binds one at a slot its functions read, or, while one lives in its queue's program
([`Device::for_program`](DEVICE.md#what-the-consumer-implements); `Gauges::two_plane_textures` counts every program's),
that may reach one through a handle (`Metrics::two_plane_contents`,
`Metrics::two_plane_launches`); a function compiled outside the runtime that would read one is
`Gap::TwoPlaneUse` of `CompiledFunction`.

- Binding 0's elements 65,536 to 131,071 are second elements: element `i + 65,536` is texture
  `i`'s second element, which a draw pushes in place of
  the texture's own index while it reads an attachment of its pass through the texture. Through
  the attachment feedback loop it is the texture's view in the feedback layout, written with
  element `i` for a texture whose image a pass may move there (a colour render target not in place
  over a buffer); on a device without the loop it is the texture's view of its image's
  shadow ([Render encoders](RENDER-ENCODERS.md)), written at the first draw that reads through it where the texture
  still owns index `i`. It is a null descriptor otherwise, and no grant reaches it.
- Three elements hold no object and stay null, and no shader reads them: element 65,536 of binding
  0, element 131,071 of binding 1 (the last of the one run that holds it, of which a texture takes
  at most 15 of 16 elements, below) and element 0 of set 2. A write that names a view in one of
  those arrays ends with a null at its array's ([Known gaps of textures](TEXTURE-GAPS.md)).
- Binding 1's elements 65,536 to 131,071 are level elements, in runs of 1, 2, 4, 8 and 16. A
  function that writes or reads a storage texture at a level other than the constant 0 (MSL
  `write(color, coord, lod)` or `read(coord, lod)` at a level it computes or reads) indexes a
  run: the first dispatch or draw that binds a texture of more than one level to such a slot
  gives the texture the shortest run that holds its levels and writes the run's elements, each a
  storage view of one of the texture's levels, in order from its first (a cube's level
  as the 2D array of its faces, a texture view's from its own first level). The first is the
  texture's own storage view, the one its element at index `i` holds. A texture written
  through its storage alias ([Known gaps of textures](TEXTURE-GAPS.md)) takes a run whatever its level count, at the
  first dispatch or draw that binds it to a slot a function writes or reads through
  `access::read_write`, each element a view of the alias, as its variant reaches such a slot through
  the run alone. A 4:4:4 two-plane YCbCr texture a slot writes takes a run of two, its luma plane's
  view and its chroma plane's, which its variant writes both of; a render pass's store of a
  converted one writes through the same run. The dispatch or draw pushes the texture's level count and the run's first element,
  and an access at level `l` reads or writes element `first + min(l, count - 1)` only where `l <
  count`: a write past the count is dropped and a read there answers zeros, and no level reaches
  another texture's elements. Any other texture of one level pushes its own index, and nil pushes
  count 0, so its writes are dropped. A later bind of the texture makes nothing: it takes the
  texture's lock and pushes the same two words. The run goes back once the texture is released and
  its work has retired: its views are destroyed and its elements are null again
  (`Gauges::level_elements`), and it joins the free run beside it that it was cut from. So 32,760
  textures of two levels hold runs at once, 16,380 of three or four, 8,190 of five to eight and
  4,096 of nine to fifteen, or a mix. A texture bound so where no free run holds its levels, or one
  of more than 15 levels, past the 16,384 texels a side every device answers, is
  `Limit::LevelElements`, and the dispatch or draw does not run. No grant and no resource ID reaches
  the level elements. The levels of an `RG32Uint` texture made with `ShaderAtomic` usage have 64-bit
  views too (`R64_UINT`), on a device with `shaderImageInt64Atomics`, in a run of their own whatever
  the level count, held in the same way from the first dispatch or draw that binds the texture to a
  slot whose `ulong` texels its function updates by a texture atomic: every access of the function
  at that slot takes the run, whose first element is pushed (`PushField::TextureWordBase`). A
  texture made without that usage is refused at such a slot (`Refusal::TextureUsageAtSlot`), and so
  is one whose image lists no such format, a view of a texture of another format
  (`Gap::StorageElement` of `StorageElementCase::WholeWords`), and on ANV a texture view that starts
  at a later level (`StorageElementCase::LowerLevelWords`, [Known gaps of pipeline states](COMPUTE-PIPELINE-GAPS.md)).
  `Metrics::level_field_commands` counts the dispatches and draws that push a
  texture's level count, these and those of a function that asks `get_num_mip_levels` of a storage
  texture.
- A function that reads or writes a storage texture at such a level through a handle (an argument
  buffer's texture, a resource ID) finds the texture's last level and run by the ID's index in a
  table of the device, 256 KiB made with the first dispatch or draw of such a function
  (`PushField::HandleLevels`), and takes the same element under the same test, but for level 0, which
  it takes from the element at the index: the function's writes at the constant level 0 and its
  atomics go there, and Vulkan's memory model has a shader's barrier order the accesses made through
  one descriptor alone. That dispatch or draw
  gives each texture the encoder declared (`useResource:usage:`), or bound at a slot the function
  uses, a run where it has more than one level and storage views and holds none, writes its entry, and
  is `Limit::LevelElements` where no free run holds its levels: Metal asks that declaration of a
  program that writes a texture through an argument buffer, `useHeap:` declares none of a texture made
  with `ShaderWrite` usage, and the runtime cannot tell which of the declared textures the function
  reaches. Making a texture or a pipeline takes no run, and no other function looks at the table. The
  entry goes back to 0 as the texture leaves its index, once its work has retired. An entry of 0 is a
  texture of one level, its own element, so an access at another level of a texture no encoder
  declared is dropped, or reads zeros. A function that updates `ulong` texels through a handle finds
  the run of a texture's 64-bit views in a second such table (`PushField::HandleWords`), made and
  written in the same way, and takes every level from it, level 0 too. An entry of 0 there is a
  texture without those views, one made without `ShaderAtomic` usage: the function's reads and writes
  go to its own element, and an update of it is dropped.
- A `get_num_mip_levels` of a `read_write` texture a function loads from an argument buffer is the
  level count of the sampled view the sampled array holds at the same element, a texture view's
  own over the view's levels. Every texture such a member may hold is made with `ShaderRead`
  usage, as Metal requires of `read_write` (Apple's `MTLTextureUsage.shaderWrite` documentation;
  an unknown usage is every usage), and every texture made with it has that view: one of a format
  the device does not sample is refused at its making (`Gap::TextureFormat` of
  `TextureFormatCause::FormatQuery`), as is a view of it. An element no texture owns, a null
  descriptor, answers 0. The same query of a `write` texture from an argument buffer is answered
  there too: a texture made with `ShaderWrite` usage and not `ShaderRead` has a sampled view where it
  has more than one level, for this query alone, and one without it, whose storage view has a size,
  has one level. A `ShaderWrite` texture of several levels in a format the device stores and does not
  sample would answer 1.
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
  release that may reach past what it keeps (through a resource ID or an address, [Memory blocks
  and buffers](MEMORY.md)) has retired, so that work reads them as they were. With no such work in flight an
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
