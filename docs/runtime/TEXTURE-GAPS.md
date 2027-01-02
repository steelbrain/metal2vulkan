# Known gaps of textures

- A texture whose blocks the runtime unpacks ([Textures](TEXTURES.md#textures)) takes the memory of its blocks and of
  an image of 4 bytes a texel, where Metal's takes the blocks' alone: of ASTC 5 times it for blocks of
  4 x 4 texels, 17 times for 8 x 8 and 37 times for 12 x 12; of `ETC2_RGB8` and `ETC2_RGB8A1` 9
  times; of every EAC format 5 times, one of a single channel having 2 bytes a texel. A program meets
  this as memory, not as
  slowness: its shaders sample a plain image of 8-bit codes, made with the colour attachment usage
  any other texture of its format has, as some drivers compress no image without it: on an RX 550 a
  linear sample over 1920 x 1080 of a 4096 x 4096 picture took 1.55 times an uploaded texture's time
  without that usage, on an RTX 2080 and a Radeon 780M 1.6 times, and
  takes the same on all three with it. The runtime states no texture's size
  (`allocatedSize`), so a consumer that answers one counts both. A copy into it costs a dispatch
  over the blocks it wrote and a copy of their texels too, where Metal's costs the copy, and a texel
  of a linear ASTC format reads the nearest of 256 codes, where Metal's reads 12 bits. A 3D texture's
  image is made without the colour attachment usage, as any 3D texture shaders read alone is: with it
  the image would have to serve 2D views of its planes, and be laid out for them. Nor has an image of
  16-bit channels that usage, as Vulkan lets a device not render into one. ASTC's half-float
  formats are not built (`Gap::TextureFormat`). Nor is a view of a signed EAC texture in its unsigned
  format, or the reverse, which Metal makes of a texture of `PixelFormatView` usage: its texels are
  another decode of the blocks (`Gap::TextureView` of `TextureViewKind::PixelFormat`).
  An ETC2 or EAC texture's view in its sRGB or linear sibling is made whatever the texture's usage:
  Metal's API validation asks `PixelFormatView` usage for it (an `ETC2_RGB8_sRGB` texture viewed as
  `ETC2_RGB8`), as it does not for an ASTC texture's, and plain Metal's answer without the usage is
  not recorded.
- In a heap such a texture takes its image's bytes and its blocks', and `heapTextureSizeAndAlign`
  answers both, so the answer is as many times Metal's on an Apple GPU as the memory above. A program
  that sizes its heap and its places by the query fits them. One that takes its sizes from elsewhere,
  a table made on a Mac or a sum of blocks, may find that a texture does not fit where it puts it:
  the call is refused (`Refusal::HeapTexturePlace`, which names the bytes the texture takes and the
  heap's), and nothing is laid over its neighbour. A `replace_region` into one in a Shared heap, on a
  device with unified memory, records its unpack at once, between barriers of its own, where those
  into other textures share theirs.
- Open and ranked last, as each takes work in every reader of the format and no program is known that
  asks for one. Metal's answers are in the conformance cases `texture-forms-read` and
  `texture-forms-copied`:
  - a swizzle of a 4:2:2 texture (`Gap::ChromaPairsUse`), of an `RGB10A8_2P_XR10` one
    (`Gap::TwoPlaneUse`) and of a two-plane YCbCr one (`Gap::YCbCrPlanes`);
  - an `RGB10A8_2P_XR10` texture viewed as its sRGB twin (`Gap::TextureFormat`), and one over a
    buffer that is no surface, in which Metal lays both planes (`Gap::TextureOverBuffer`);
  - a blit between two two-plane YCbCr textures of a region that covers a part of a chroma pair's
    texels (`Gap::TextureBytes`).
- A `memory_coherence_device` texture that a function declares `access::read` is a sampled image.
  Its reads carry `NonPrivateTexel` and `VolatileTexel`, so by Vulkan's memory model a read behind
  an acquire fence answers what a second dispatch wrote before its release. Mesa's SPIR-V front end
  passes both operands over for a fetch, and RADV then makes one fetch of a function's two: a
  Radeon 780M and an RX 550 (Mesa 26.3.2) answer behind the fence the texel read before it
  (`two-kernels-side-by-side`, `read-only-texels`), and Metal the texel written. A texture declared
  `access::read_write` is a storage image and is read as Metal reads it.
- `generate_mipmaps` refuses an `RGB10A8_2P_XR10` texture (`Gap::MipmapFilter`). Metal takes the call
  (`texture-levels-of-two-planes`), but on an Apple M3 Max (macOS 27.0.1) a view of the second or
  third level of such a texture reads what no program wrote, even behind a clear of that level alone,
  and differs from run to run. So Metal gives no levels to compare with.
- NVIDIA's driver (620.85.02, on an RTX 2080) leaves values no command wrote (128, 130 and 132) in a
  stencil image whose pass only clears it, where it lies on the bytes of a freed colour image of
  storage usage whose channels a clear or a draw set to 1. Measured with `S8_UINT` images of 36 to
  1,024 texels a side after `R8_UNORM`, `R8G8_UNORM`, `R8G8B8A8_UNORM` or `B8G8R8A8_UNORM`, in
  programs of their own that wait for the queue after each: nearly every time, with every stage and
  access in the barriers too, and never where the colour image has no storage usage, holds another
  value or lies elsewhere, right beside the stencil among it (0 of 1,280 cases, none of its bytes
  between), or where the last image is first written by a copy. `D32_SFLOAT`, `D32_SFLOAT_S8_UINT`
  and `D16_UNORM` showed none, nor did an RTX 5080 (615.71.09), an RX 7900 XTX, a Radeon 780M or an
  Iris Xe. The runtime places images of every depth and stencil format on no byte that held anything
  else in its allocations, a heap's `Stencil8` textures' among them ([Textures](TEXTURES.md#textures)). A heap's textures of
  the other depth and stencil formats lie where the consumer puts them, on what lay there before,
  and the bytes they held count as the other kind's once the heap is gone.
- Intel's driver for Windows copies part of a multisample stencil between two images
  (`vkCmdCopyImage`, on a UHD Graphics 630 at 101.2140: half its texels at 2 samples, a sixteenth at
  16), which a save and a restore of such a texture's contents pass through. So there
  `Texture::contents_info`, `export_contents` and `import_contents` of a multisample `Stencil8`,
  `X32_Stencil8`, `X24_Stencil8`, `Depth24Unorm_Stencil8` or `Depth32Float_Stencil8` texture are
  `Limit::TextureContentsSamples` with no counts, by the driver-bug row
  `floor::DriverBug::MultisampleStencilCopy`. The row starts at 101.2140, the version measured, and
  is open at the end, as no fixed driver is known; an older driver is not measured, and a save there
  is not refused. A blit's copy between two such textures is that command too, and is
  `Gap::TextureCopy` there, as is a copy of such a stencil from a buffer into a texture made without
  `RenderTarget` usage, or to one out of a texture made without `ShaderRead`, whose samples pass
  through a texture between ([Known gaps of blit encoders](BLIT-ENCODERS.md#known-gaps-of-blit-encoders)). Every other copy of such a stencil to and
  from a buffer uses no such command and is whole there.
- Intel's driver for Windows loses the device at a `vkCmdCopyImage` between two multisample images
  of two formats of 4 bytes a texel: `R32_UINT` into `R8G8B8A8_UNORM` and into `B8G8R8A8_UNORM`, on
  a UHD Graphics 630 at 101.2140. That it is this command is found by elimination, as a run of it
  alone would lose the device again: the same draw before it and the same copy between two images of
  one format are right there, and so are copies between two formats of 1 and of 2 bytes a texel;
  longer texels were not reached. The runtime makes no such copy of its own. A program's blit makes
  one where it copies between two multisample textures, one of them a view of a texture of another
  format. It is `Gap::TextureCopy` there at 4 bytes a texel and more, the longer ones unmeasured, by
  the driver-bug row `floor::DriverBug::MultisampleFormatCopy`, and is made at 1 and 2 bytes. The
  row starts at 101.2140, the version met, and is open at the end, as no fixed driver is known; an
  older driver is not measured, and a copy there is not refused.
- On KosmicKrisp (Mesa 26.3.1, an M3 Max) such a copy between two multisample textures of two
  formats, at 2 bytes a texel and at 4, leaves wrong bytes: the driver takes it through a buffer it
  lays out for one sample (`copy_through_buffer`). It is not refused there. A copy between two
  textures of one format is right.
- On an RTX 5080, NVIDIA's driver writes and tests the stencil of a level past the first of a
  `Depth32Float_Stencil8` or `Depth24Unorm_Stencil8` texture at level 0's place in a render pass,
  beside a depth attachment or without one. Measured on an RTX 5080 Laptop GPU under Linux at
  615.71.09, with programs of plain Vulkan; under Windows it is reported of an RTX 5080 at 621.47
  and not measured here. An RTX 2080 at 620.85.02 is right, with those programs and in all 180
  shapes of the test `every_device_tests_a_draw_against_the_stencil_copied_before_it`, and an RTX
  3090 at 620.85.02 with one of the programs. No RTX 50 card was measured at 620.85.02 or later, and
  none of the older cards at 615.71.09 or under Windows, so whether the card or the version decides
  it is not known. After a pass on a level past the first, by its clear or by a draw, level 0's
  texels from its corner to that level's width and height hold the pass's stencil in place of their
  own (a quarter of level 0 after one on level 1), until a pass writes them again; the level itself
  keeps what it held before the pass, 0 in a new texture. A blit's copy and a function that reads or
  samples the stencil answer that. A pass's stencil test on a level past the first reads level 0's
  place too, so it finds the level's own stencil only where a pass on that level wrote it and no
  pass on another level has since, and never the stencil a blit copied into the level. The depths of
  every level are right, and so are every slice of a texture of one level, `Stencil8` at every
  level, a blit's copy and a function's read of a stencil that a copy into the level wrote, and
  level 0 beside passes on other levels with no stencil attachment. No usage or creation flag of the
  image changes it, and no Vulkan query tells it. Nothing is refused and nothing stands in.
- Mesa's RADV reads the depths of some small levels from the wrong place on a Radeon RX 550 (26.3.2,
  GFX8): those of a `Depth32Float_Stencil8` texture that is a render target and has several levels,
  where a function reads them through a texture or a texture view of several levels. In the first
  slice, if that one's first level is 16 texels wide or wider, the levels 4, 2 and 1 texels wide are
  wrong; if it is 8 wide, those of 2 and 1; if it is 4 wide, that of 1. In a later slice of an array
  every level 8 texels wide or less is wrong, but for that one's own first level. A function gets
  there the bytes that memory held before. The levels of 16 texels and wider are right, and so are a
  texture view of the one level, a blit's copy, the stencil, a depth without a stencil, and a
  texture that is no render target. It makes no difference whether a pass drew the level or only
  cleared it, nor whether it had a stencil attachment. The driver's source names the limit, for
  every generation up to GFX8 and every format of depth and stencil; no other card of those
  generations and no `Depth24Unorm_Stencil8` was run. No Vulkan query tells such a card, so nothing
  is refused and nothing stands in: a function that needs these levels there can read each through a
  texture view of its own.
- On a Radeon (RADV of Mesa 26.3.2) a draw can read some bytes in the wrong order where one draw
  reads a buffer and another a texture over the same bytes of it (`Buffer::new_texture`), though
  nothing wrote them between: 8-byte parts of one cache line come out exchanged. The driver-bug row
  `floor::DriverBug::WordsBesideTexels` mends what a render encoder is told its draws read ([Render
  encoders](RENDER-ENCODERS.md)). Not mended: words or texels a draw reaches through a resource ID or an address that no
  `use_resource` declared; a pass whose draws read the bytes both ways by turns through such IDs and
  addresses, as a declaration orders them once, where it is made; the factors and the index buffers
  of a draw of patches; a draw that reads the same bytes both ways itself, as no barrier stands
  inside a draw; and a dispatch behind a draw that read the same bytes the other way, which no
  program here has measured. A program that does one of these there can read some of the bytes in
  the wrong place.
- A multisample `Depth32Float_Stencil8` texture that is no render target, whose image takes the
  attachment usage for its zeroing ([Memory blocks and buffers](MEMORY.md)), holds the depth compression's
  metadata too on a device that then keeps some. At 4 samples and sizes from 16 x 16 to
  2048 x 2048 that is 128 to 256 KiB more on an RX 7900 XTX (RADV, Mesa 26.3.2) and 60 KiB to
  2.25 MiB more on an Iris Xe (ANV, Mesa 26.2.6). One sample takes no more.
- On RADV (Mesa 26.3.2) an RDNA3 card can lose a few colour writes of a draw into a colour target the
  driver compresses: for that frame a few texels beside one another keep the clear or an earlier
  triangle's colour where a later one won. A program sees a spot of up to 64 bytes, 4 x 4 pixels of a
  32-bit target, in the wrong colour until the target is drawn there again.
  - Into a one-sample target of more than 512 x 512 texels plain Vulkan programs show it. One draws
    a frame of 115,200 triangles of about 256 texels each, eight deep, over and over. At
    `RGBA8Unorm` 21 of 299 frames came out different from the first on a Radeon 780M and 9 of 599 on
    an RX 7900 XTX, by about 3 texels each; at `RG8Unorm`, 30 of 299 and 85 of 149. Large triangles
    lose fewer: 70 rectangles of up to 400 x 300 texels over a clear that is not black, at 1600 x 900,
    differ in 2 of 19,999 frames on the 780M and in 10 on the RX 7900 XTX, by 16 and by 10 texels a
    frame; cleared to black they differ in none. An
    RX 550 loses none. Mesa's OpenGL driver loses them too. AMD's own
    Vulkan driver lost none in 24,999 frames on the 780M: it sets a field of the target's registers,
    `LIMIT_COLOR_FETCH_TO_256B_MAX`, that Mesa leaves clear and no Vulkan state reaches.
  - The conformance suite's cases of a screen's size draw such rectangles and show it: a word of
    `large-targets-in-one-place-of-a-heap` differed in 27 of 120 batches of 20 replays on the 780M and
    in 31 of 120 on the RX 7900 XTX, and in none of 150 with the driver's colour compression off. One
    replay of the 17 such cases loses a write in about 1 of 17 on the 780M (37 of 614) and 1 of 21 on
    the RX 7900 XTX (35 of 730). The suite's ledger names the cases that did (`loses`), and a replay
    counts what they lose.
  - Into a 4-sample target it was seen in one recorded scene alone: 14 of 39,248 presents on the two
    cards, by 1 to 13 of 4.3 million texels, no two presents in a row. None of 35,680 differed with
    the driver's colour compression off, nor of 12,488 on an RTX 2080. The program of small triangles
    loses none at 4 samples in 2,999 frames.

  The runtime keeps the driver's compression, for what turning it off costs. Off for one-sample
  targets alone (`VK_IMAGE_COMPRESSION_DISABLED_EXT`), a recorded desktop's median GPU frame took
  28% more on the 780M and 16% more on an RX 550. Off for every colour image, the 4-sample scene's
  took about 39% more on the 780M and 6% more on the RX 7900 XTX (plays not timed alone).
- On a Radeon RX 550 (Polaris 12, GFX8, RADV of Mesa 26.3.2) a 2D texture 4 to 8 texels wide and 1
  high reads wrong in its smaller levels: level 1 from its third texel, every later level whole, by
  a copy, a read and a sample alike. A plain Vulkan program shows it on `RGBA8Unorm`, the
  conformance suite on `RGB10A2Unorm` at a width of 7. Level 0, such a texture of one level, height 2
  and the other widths up to 20 are right in that program. In the source of Mesa 26.2.6 the driver
  lays level 0 out linear and the others tiled, and reads them all as level 0. Other formats and
  other GFX8 cards are not measured. No query tells it.
- A pass's colour resolve into planes of a 3D texture is the resolve command (`vkCmdResolveImage`)
  behind its rendering: on an RTX 5080 Laptop GPU under NVIDIA's driver 615.71.09 a rendering that
  resolves into plane 1 leaves the plane as it was, as a plain Vulkan program shows. Two barriers go
  with it (`Metrics::other_barriers`). Under Intel's driver for Windows from 101.2140 the command
  writes plane 0 whichever plane is asked for, as another shows on a UHD Graphics 630, and a
  rendering is right, so there the pass's rendering resolves what the command takes elsewhere
  (`floor::DriverBug::PlaneResolve`). What the command does not take, the rendering resolves into a
  texture of the runtime's own, made anew at each such pass and freed once the command buffer
  retires, and its end copies the render area into the planes (`Metrics::resolve_copies` and `resolve_copy_bytes`), which Metal does not: samples or a 3D
  texture seen through a view of another format, held through a word, or in a heap over bytes
  another resource holds; the samples of a `Memoryless` texture on transient memory, which no
  command reads; and a 3D texture made without `RenderTarget` usage. Of a `BGR10_XR_sRGB` or
  `BGRA10_XR_sRGB` texture without that usage it is `RenderPassKind::ResolveUsage`.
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
- On KosmicKrisp (Mesa 26.3.1, an M3 Max) `a - ((a + b) - b)` can answer 0 where a program states it
  without fast maths, though the translator decorates each operation `NoContraction`: the driver
  hands Metal the outer subtraction as the addition of a negation, and Apple's compiler takes a
  negation as fast maths wherever it stands. The translator's own functions avoid that form.
- On ANV (Mesa 26.2.6, an Iris Xe) a depth array of 16 samples whose height is one or two past a
  multiple of four can lose the first two rows of a slice: where a pass cleared the slice before
  it, the driver's resolve of that one, at its first use as a copy's source after the pass, writes
  the clear on into the next slice (plain Vulkan shows it, with no shader: clears, layout moves and
  a copy). A program's own passes and copies meet it, and `Texture::export_contents` then reads the
  slice as damaged; an import restores such an array whole. Of the other heights to 33, and of 1,
  2, 4 and 8 samples, none did.
- Eligible standalone `Memoryless` textures take transient lazily allocated memory ([Textures](TEXTURES.md#textures)). On devices without a lazily allocated memory type (lavapipe, the RX 550, the RX 7900
  XTX, the Radeon 780M, the Iris Xe and the RTX 3090), for heap-placed memoryless textures, for
  textures with other usages or views, or after a transient allocation fallback, it holds device
  memory, a Private texture's image, where Metal's on an Apple GPU holds none: Metal keeps its
  contents in tile memory for its render pass. A rendering interrupted mid-encoder stores every
  attachment so the next rendering can load it. Even a transient lazily allocated attachment
  may then need backing. An uninterrupted colour resolve can omit the final store of the
  transient colours, depth and stencil ([Render encoders](RENDER-ENCODERS.md)). Each non-transient memoryless
  texture alive holds its image's bytes. At 1920 x 1080, one sample and `RenderTarget`
  usage, `RG16Float` and `BGRA8Unorm` take 7.9 MiB (lavapipe) to 8.5 MiB (the RX 7900 XTX),
  `RGBA16Float` 15.8 MiB (lavapipe) to 16.9 MiB (the RTX 3090), and `Depth32Float_Stencil8`
  10.7 MiB (the RX 550) to 16.9 MiB (the RTX 3090); at 3840 x 2160 about four times as much
  (test `memoryless`, `every_device_holds_a_memoryless_texture_in_a_private_texture_s_bytes`).
  A `Load` on a non-transient image reads what it last held, while a `Load` across encoders that
  switch from a transient image to its lazy non-transient fallback reads undefined contents as in
  Metal (`MTLResource.h`: they do not persist; an Apple M3 Max reads zeros, in a later render
  encoder and in its first, probe `memoryless_load_heap.m`). A command buffer that uses one as
  Metal fails it for ([Textures](TEXTURES.md#textures)) runs the rest of its work: Metal documents nothing of what a
  failed command buffer ran.
- Metal lets a program filter an `R32Float`, `RG32Float` or `RGBA32Float` texture only where
  `supports32BitFloatFiltering` answers yes, which
  `MetalDeviceProperties::supports_32bit_float_filtering` does where the device filters all three. A
  program that filters one after a no is not refused and gets the device's own sampling: the nearest
  texel on the one such GPU measured, a Raspberry Pi 4's (Mesa's V3DV), which is below the runtime's
  floor.
- A `float` or `half` sample, gather and read of a sampled colour image maps its lanes as
  `BGR10_XR` and `BGRA10_XR` codes and selects the mapped lanes where its texture's word names one of them ([The forms](../FORMS.md#the-forms)), with no branch: on a texture of any other format the read pays the map's
  arithmetic and the select, and a read the device's robustness bounds pays its in-range test.
  A state's content without the map pays none of it (the entry after the next).
- A function with many `float` samples pays that map at each in a content that holds it: one guest
  fragment function of 318 of them is first created, with every driver cache off, in 23 s on
  KosmicKrisp (Mesa 26.3.1, an Apple M3 Max, macOS 27.0.1; two runs) and 9.2 s on ANV (Mesa 26.2.6,
  an Iris Xe, Linux), where the same function without the map took 14 to 18 s and 4.0 s. Both are
  past the 5 s creation ceiling the corpus tools check, as the function was without the map.
- A state made while no texture whose codes need the map lives ([Textures](TEXTURES.md#textures)) has none, so it
  makes a second content, and waits for it, at its first draw or dispatch that binds
  such a texture at a slot, or, where a function of its may reach a `float` colour texture through a
  handle, at its first while one lives in its queue's program, whichever texture the handle names: no draw can tell. Metal
  makes none. It is a translation and the driver's make of one pipeline, once a state. The state
  holds it for its life, and a draw that needs no map keeps the first.
  `Metrics::extended_contents` and `extended_content_nanos` count those contents and their time. A
  consumer spares its draws that wait by calling `finish_pipeline` again for its live states once it
  has made such a texture where none lived: the contents are made there, on the calling thread, and
  only a draw that comes before its state's is made waits, for that make. A state made while one
  lives is made once, with the map, and keeps it, and its cost at each sample, when none lives any
  more.
- A sample or gather of an extended-range texture (`BGR10_XR`, `BGRA10_XR`, their sRGB forms and
  `RGB10A8_2P_XR10`) past its edge through a sampler's `ClampToBorderColor` or `ClampToZero` reads
  the border Metal reads, 0 or 1 a channel, and a linear one across the edge blends toward it. The
  device blends its border colour in as a code, so the functions' content for such a sample
  (`LoweringInputs::extended_borders`) takes each a second time through the sampler of another
  border colour and takes the border's code out by the difference. A state makes that content, and
  waits for it, at its first draw or dispatch that may sample a border of such a texture; Metal
  makes none. For a texture and a sampler at slots, and for a constexpr sampler, what is bound says
  so: a draw with no sampler that reads a border, or with no such texture, keeps the content it has.
  No draw can say what an argument buffer holds: a function that reads a `float` texture through a
  handle runs that content while such a texture lives and a sampler it is bound reads a border, and
  one that samples through a handle's sampler while both such a texture and a sampler state that
  reads a border live. There the function itself tests the texture's and the sampler's words, and a
  sample at the fragment's own level is taken twice whatever they say, since a branch would leave
  its level undefined. Left open: alpha is told from an opaque black border by the color lanes
  beside it, so a linear sample across that border of a view whose swizzle reads no color blends
  alpha toward the device's code, past Metal's 1, and clamps the sum to 1; and a function compiled
  outside the runtime and a mesh state's have no such content, and read the device's code (opaque
  white as `1.2529`, `BGRA10_XR`'s `1.2549`; black as `-0.7529`; through the sRGB curve in the sRGB
  forms).
- A sample of a `BGRA10_XR` texel, or, through the device's filter of the codes (below), of a
  `BGRA10_XR_sRGB` one, whose fields' low 6 bits, which Metal neither reads nor writes, hold ones
  (bytes a CPU copy or a blit wrote) filters them in, within `63/64` of a code step (`1 / 510`) of
  Metal's; a pass and a function's write store none.
- A linear sample of a `BGRA10_XR` texture, or, through the device's filter of the codes, of a
  `BGRA10_XR_sRGB` one, filters its texels' alphas as they are and clamps the sum to 0 and 1, where
  Metal clamps each texel's alpha and then filters. The two differ where a texel of the footprint
  holds an alpha code below 384 or above 894 (an alpha below 0 or above 1), by up to 0.36 of alpha
  in a texture of random bytes (the conformance recording `extended-swizzles-bgra10xr`). Only bytes
  a program wrote itself hold such a code, through a CPU copy, a blit, or a surface's or buffer's
  memory: a pass and a function's write clamp it. The exact form reads and filters the footprint in
  the function, as a filtered sample of a `BGRA10_XR_sRGB` texture at a slot does at 1.3 to 2.0
  times the GPU time of the draw (below), and would do so for every texture of the format whose
  bytes a program wrote, well-formed ones too. Trigger: a guest's walk or kept stream that filters
  such a texel.
- A function compiled outside the runtime, and a mesh state's, has no content lowered for
  `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`: a draw or dispatch that binds a texture of one that shaders may read at a slot of
  such a function, or, while one lives in its queue's program, that runs a state with such a function whose
  functions may reach a `float` colour texture through a handle, is `Gap::TextureFormat` of the
  format, cause `Conversion`. Trigger: a guest's walk or kept stream that meets one.
- A state finished while a texture of a form below lived goes on, once the last such texture is
  gone, through the content that asks each handle what kind it meets, for as long as its own main
  pipeline is not made: it reads every texture right, at the cost of a larger module, and no draw
  or dispatch waits for a make (`Metrics::kept_asking_runs`). `finish_pipeline`, called again, makes
  the main pipeline and ends it.
- Which kinds live is counted by program ([The runtime's device](DEVICE.md)): a function that
  reaches through a handle a texture of a form below that its program neither made nor took
  (`Texture::in_program`) does not read it as Metal does. In Metal a handle names no other process's
  texture. One a program took counts for it until the texture is gone, where Metal's process may
  have released its own sooner: that program's states run the larger contents meanwhile.
- A dispatch or draw encoded while no texture of a form below lives in its queue's program runs its
  functions' content lowered without that form, so a texture of it made after the work was encoded
  and reached by it through a handle (a heap's texture under `useHeap:`, its resource ID written
  into an argument buffer before the commit) is not read as Metal reads it. A texture bound at a
  slot is bound when the work is encoded, so a slot meets no such edge. By form:
  - `BGR10_XR_sRGB` that shaders may read (`LoweringInputs::xr_srgb_handles`): read undecoded, as
    its image's raw UNORM fields, and `BGRA10_XR_sRGB` as those or as `BGRA10_XR`;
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
- A filtered sample of a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture (Metal's pixel formats 555 and
  553) through a handle or an
  argument buffer's sampler, of a 1D, 3D or cube one, through an anisotropic sampler, or in a
  function of more than 16 samples that may filter such textures at slots, decodes the device's
  filter of the codes, where Metal filters the
  decoded values. Between texels of unlike codes the two lie far apart, by up to 0.66
  (between a code near 93 and code 1023), and can differ in sign (`PrecisionNote::SrgbTexelDecode`,
  [Precision notes](../PRECISION-NOTES.md)). A read, a gather
  and a nearest sample inside the texture mix no texels. Every other such sample reads and decodes
  its footprint in the function and filters the decoded values, a lane of one level within 5.5
  steps of `1 / 8192` of Metal's, and Metal's own value at a texel's centre; a lod bias and the
  fraction of a level clamp of a sampler state are not applied there. Through a handle the function
  would hold the filter at every sample it makes through one, and the module of a function of many
  passes the stage bound. Trigger: a guest's walk or kept stream that draws such a texture so.
- A sample of a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture that filters its decoded texels costs the draw 1.3 to 2.0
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
- The first draw or dispatch of a state that may reach a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture makes the state's
  content for it and waits for it, where Metal makes none (`Metrics::translations_at_encode`), and
  so does the first that needs another of the three filters its samplers and textures may ask
  ([Textures](TEXTURES.md#textures) says which): at most three for what else is bound, in a state whose functions hold no
  constexpr sampler. The device's map of contents keeps each. Of the times above, translating
  16 samples with the filter for any other state took 0.8 ms on the Radeon 780M's host and 1.4 ms
  on the RTX 5080's.
- A `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` shader blend decodes any required destination, clamps it and the source to
  `[-0.7529, 1.2510]` in linear light as Metal does, blends in `float`
  and stores the encoded result at each draw. Metal rounds the terms and the sum to `half` and keeps
  `half` values through the pass (`PrecisionNote::ExtendedRangeBlend`, [Precision notes](../PRECISION-NOTES.md), has the
  bound). A shader that rounds the source, the terms and the sum so stores Metal's code on every
  texel of the recorded blends over a stored image, but a blend that reads its destination then
  took 9 to 11% more GPU time on the Iris Xe and 7 to 8% on the RTX 3090 (20 full-target draws of
  1280×720), so the shader does not. The destination uses the colour input path,
  with its precision and ordering limits (`PrecisionNote::ExtendedRangeFetch`).
  Without ordered reads, overlapping fragments of one draw can miss earlier writes.
  A factor of the blend colour is the encoder's, clamped to the same range, its alpha to `[0, 1]`,
  and one of the function's own second output is that output, clamped alike. Minimum and maximum ignore the factors.
- A `BGR10_XR` blend whose colour's destination factor is the source's colour or one minus it
  (screen: `One` and `OneMinusSourceColor`) reads that factor from a second output, Vulkan's
  dual-source blend (below), on a device with `dualSrcBlend` ([Chosen by a query](FLOOR.md#chosen-by-a-query)), at
  colour attachment 0 of a fragment function that writes no other attachment. On a device without
  it, and on every device at another attachment or beside another written one, the blend is the
  fragment function's own over its read of the destination ([docs/API.md section 4](../API.md#4-a-render-pipeline)), within one code of Metal's
  on every texel of the runtime's device tests, which open each device without the feature: through
  the attachment feedback loop, else in place in rasterization order. A device with neither refuses
  the state, an `Error::Translation` naming `FramebufferFetch`.
  A destination colour factor or a reverse subtraction uses the fragment function even
  with `dualSrcBlend`. Destination alpha is one. A saturated source alpha therefore
  weighs RGB by zero, so as a destination factor it needs no destination value.
  A fade by the blend colour (`BlendColor` and `OneMinusBlendColor`, added, either way round, or
  the same two of its alpha) is Vulkan's blend into `BGR10_XR` and `BGRA10_XR`, by the blend
  constants, which take red and blue exchanged as the image holds them. Vulkan clamps a constant to
  `[0, 1]`, so a fade by a colour outside that range is the fade by the clamped one, where Metal
  clamps the colour to the format's own range, `[-0.7529, 1.2510]`: a channel stores a code up to
  439 from Metal's (`PrecisionNote::ExtendedRangeBlendWindow`). Any other factor of the blend colour
  or its alpha is computed in the function, and so is a fade by the colour beside an attachment
  whose blend needs the constants in another order: the draw pushes the encoder's colour, and the
  function clamps it as it does the source.
- A blend into `ARGB8Unorm`, `RGBX8Unorm` or `RGBX16Float` that weighs by the source's alpha, which
  their images do not hold where Vulkan's blend looks for it (source-over among them), reads it from
  a second output at colour attachment 0 of a fragment function that writes no other attachment. At
  another attachment, or beside another written one, it is the fragment function's own on every
  device with `dualSrcBlend`, over its read of the attachment as a `BGR10_XR` screen is (above):
  through the attachment feedback loop, where overlapping fragments of one draw have no order, else
  in rasterization order; a device with neither refuses the state, naming `FramebufferFetch`. It is
  computed in the device's `float`, so a channel may lie a code from Metal's
  (`PrecisionNote::DeviceArithmetic`, `PrecisionNote::RotatedBlendRounding`). So is, at every
  attachment, a blend no Vulkan state gives over such an image: into `ARGB8Unorm` by the
  destination's alpha in a colour factor, by the saturated source alpha, by another operation of the
  alpha than of the colour, and by the blend colour beside an attachment that reads it in its own
  order; into the RGBX formats by the blend colour's channels, and into the two float ones by the
  saturated source alpha; and into any of the four by a second output of the function's own, beside
  a factor the image does not answer.
- A blend into `R10Unorm_X6` or `RG10Unorm_X12`, whose image holds raw words no device blends, is the
  fragment function's own on every device, over its read of the attachment, ordered as the blends
  above and refused where they are. It takes the source, a second output of the function's own and
  the blend colour unclamped, as Metal does, and stores the codes of the result, computed in the
  device's `float` where Metal rounds each step to `half`: over 8,192 texels of random codes a
  blend, 4 to 12 of 100 words lie a code from Metal's, and under a second output some two codes
  (`PrecisionNote::DeviceArithmetic`). A word the write mask leaves out keeps its six low bits, which no
  read returns, where Metal clears them. Metal's tile holds what an earlier draw of the pass blended as a `half`, not clamped to `[0, 1]`, where the
  image holds its code (`PrecisionNote::ExtendedRangeFetch`).
- On `BGRA10_XR` a blend that would take a second output for a destination factor (the
  source's colour or alpha, or one minus either) also runs in the fragment function without
  `dualSrcBlend`, and on every device at an attachment other than 0 or beside another written one,
  premultiplied source-over among them. Equations that use the destination colour or alpha as a
  factor, saturated source alpha or reverse subtraction run there even with `dualSrcBlend`. The
  function blends colour and alpha independently in `float` and writes whole codes at every draw,
  where Metal's tile can keep `half` values through the pass (`PrecisionNote::ExtendedRangeBlend`).
  A source-only blend and a fully masked write need no read. Otherwise it decodes the
  destination through the attachment feedback loop or an ordered colour input as above.
  Without ordered reads, overlapping fragments in a draw can miss earlier writes.
- Where Vulkan blends `BGR10_XR` or `BGRA10_XR` codes it rounds to the field at every draw.
  Within the blend window (`PrecisionNote::ExtendedRangeBlendWindow`, [Precision notes](../PRECISION-NOTES.md)),
  a channel stores Metal's code or one beside it a draw, and a `BGRA10_XR` field's six low bits
  hold the fraction (`PrecisionNote::ExtendedRangeBlend`, [Precision notes](../PRECISION-NOTES.md)). Where the blend's corrected
  source term can leave the code range (an addition with a negative source; premultiplied
  source-over with a source below `-0.7529` times its alpha), Vulkan clamps it, and a channel stores
  a code up to 386 from Metal's under those two, and up to 770 under the worst blend outside the
  window, `OneMinusSourceAlpha` and `SourceColor`, subtracted, into `BGR10_XR`
  (`PrecisionNote::ExtendedRangeBlendWindow`). The exact form, an ordered read of the
  attachment where the device has the pixel interlock, is not built.
  A blend by a second output of the function's own is the fragment function's on every device, which
  takes it as a value and declares no such output. With `dualSrcBlend` a Vulkan blend whose destination factor
  reads the source's colour, or `BGRA10_XR`'s source alpha, reads it from a second output at
  attachment 0 of a function that writes no other attachment. Such a blend at another attachment,
  or beside another written one, is the fragment function's on every device, whatever its
  `maxFragmentDualSrcAttachments`, which is 1 on each GPU we have read. A `BGR10_XR` blend whose
  destination factor reads the source's alpha reads it from the first output, beside any other
  attachment, and writes the format's two top bits as zeros, the padding's value Apple's
  documentation gives, where Metal's measured store writes ones under every color mask, full or
  partial (`PrecisionNote::ExtendedRangeDocumentedPadding`).
- An `RGB10A8_2P_XR10` attachment's colour plane uses Vulkan blending where the colour's
  destination factor is zero, one, the source's alpha or one minus it, and for the multiply,
  reading the source's alpha from the first output (Vulkan takes no dual-source factor past colour
  attachment 0), and its alpha plane blends its byte in the device's precision, rounded at every
  draw (`PrecisionNote::ExtendedRangeBlend`). Every other equation of the colour is the fragment
  function's own on every device: one that weighs by the destination alpha, which the other plane
  holds (a factor of it, or the saturated source alpha), by the source's colour as a destination
  factor, by the destination colour outside the multiply or by the blend colour, and a reverse
  subtraction. The function reads the colour plane, and the alpha plane beside it for a destination
  alpha, through the attachment feedback loop or as the subpass's ordered inputs, as the blends
  above do, and a device with neither refuses the state (`FramebufferFetch`). Vulkan blends the
  alpha plane still. Through the loop, which orders no two fragments of one draw, a fragment over
  an earlier one of its draw can read the colour from before the earlier one and the alpha it
  left, or the other way about, as the planes are two images read apart: such a blend can mix an
  older colour with a newer alpha (`PrecisionNote::UnorderedFetchWithinDraw`). Refused, at the
  attachment, on every device: a blend by a second output of the function's own
  (`NotImplemented(Format)` naming `FormatCause::TwoPlaneBlend`); a pipeline of more than one raster
  sample (`FormatCause::TwoPlaneSamples`: Metal makes such a pipeline, but no texture of the format
  with more than one sample, so none could draw into one); and one whose planes pass the device's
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
- A fragment function's read (`[[color(n)]]`) of a `BGR10_XR`, `BGRA10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR_sRGB` or `RGB10A8_2P_XR10`
  attachment decodes the code the image holds, where Metal's tile holds the `half` each draw or
  clear of the pass wrote until the store; a loaded code reads Metal's value.
  `PrecisionNote::ExtendedRangeFetch` has what each read gives ([Precision
  notes](../PRECISION-NOTES.md)). A read of an `RGB10A8_2P_XR10` attachment whose function may use
  the input's alpha lane reads it from the attachment's alpha plane. On a device with the attachment
  feedback loop, every `RGB10A8_2P_XR10` render target the device makes (`Device::new_texture`,
  `Device::new_heap_texture`) has its alpha plane at home in the feedback layout, read or not, and
  its pass renders it there; RADV keeps an image in that layout uncompressed (no DCC), so a pass
  that renders such a plane may cost more there than one in the attachment layout. A texture over a
  surface's two planes (`Buffer::new_ycbcr_texture`) keeps its alpha plane at home in its own
  layout: a draw that reads its alpha moves both planes to the feedback layout for the rest of the
  pass, as a read of any attachment through the loop moves its image, and the texture holds one of
  set 2's 256 elements for such reads from then on. A draw on that device whose plane's image did
  not take the feedback usage, or whose texture finds none of those elements free, is `Gap::Draw` of
  `FetchedAttachment`.
  Without the loop, the read needs the colour and alpha planes as input attachments.
  Both Vulkan colour indices must be below the colours the device reads in place
  (`floor::Capabilities::in_place_colors`). The alpha planes follow the last Metal colour
  in attachment order. A pipeline past that bound still needs
  `VkFeature::AttachmentFeedbackLoopLayout`. A draw in a pass without inputs is
  `Gap::Draw` of `FetchedAttachment`. The runtime makes no shadow of the alpha plane.
  Trigger for the refusals: a guest's walk or kept stream that meets one.
- A fragment function's read (`[[color(n)]]`) of an `R10Unorm_X6` or `RG10Unorm_X12` attachment
  decodes the code the image holds, where Metal's tile holds the `half` each draw or clear of the
  pass wrote, not clamped to `[0, 1]`: after a load the read is Metal's for every code, after a draw
  or a clear a value inside `[0, 1]` reads within half a code (`1 / 2046`) and one outside it reads
  `0` or `1` (`PrecisionNote::ExtendedRangeFetch`, [Precision notes](../PRECISION-NOTES.md)).
- The runtime makes no texture of a padded 10-bit `_sRGB` format, `RGB10A2Unorm_sRGB`,
  a bfloat format or `RGB10A8_2P_XR10_sRGB` (`Gap::TextureFormat`, above), and
  the translator refuses a fragment function's read (`[[color(n)]]`) of the last two kinds on
  every device (`NotImplemented(Format)` naming `FormatCause::ExtendedRangeRead`), which are
  unmeasured on Metal. Metal's read of the padded `_sRGB` formats is measured (the conformance
  ledger's `padded-fetch-*` rows), with no lane until a guest meets it.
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
  unknown usage among them) is made so, sampled or not, and so is one without it, but a 3D
  one of one level: a pass renders into it as into a target, as plain Metal does (the conformance
  case `passes-over-read-words`; Metal's validation layer calls the missing usage an error), and
  `generate_mipmaps` draws its levels (`mipmaps-of-read-words`). Over a buffer or a surface's
  plane one without the usage keeps an image of its own format, and a pass over it is refused
  (`Refusal::AttachmentUsage` of `AttachmentUsageCause::Image`), where plain Metal renders into
  it. The mutable flag's cost on a
  target's sampled reads, against an image of its own format without the flag: on an RTX 3090,
  4096x4096 RG16Unorm, 200 runs, one sequential pass: +0.05% at the median, inside the runs'
  spread; not measured on other cards. The cost of the word's image on the sampled reads of a
  texture without the usage, of one level and of several, against an image of its own format:
  4096x4096, one linear sample for each four texels of level 0, medians of 31 dispatches by turns,
  five rounds. On an RTX 2080 (NVIDIA, its clock held), `RGB9E5Float`, `A1BGR5Unorm`,
  `ABGR4Unorm`, `BGRA4Unorm` and `R8Unorm_sRGB`: from -1.5% to +0.7% where the texels are noise,
  inside the runs' spread, and 8% to 40% less where they are flat. On an RX 550 (RADV),
  `RGB9E5Float`: within 0.13% on both. The bytes are the same, but for one level on the RX 550,
  whose image takes 128 KiB more beside its 64 MiB. An
  `R8Unorm_sRGB` clear stores the 8-bit codes of the sRGB transfer of each channel in `f64`, where
  Metal's clear encodes through its twelve-bit table: the two may store different codes near the
  half between two of them, where an Apple M3 Max stored the lower one
  (`PrecisionNote::DeviceColorConversion`, which
  `RenderPassDescriptor::precision_notes` announces for a pass that clears such a target). On such a device these stay refused, each by its typed cause:
  - a multisampled texture of such a format, a view as one, and so its resolve:
    `Gap::TextureFormat` (the device's image of a format without the colour attachment feature
    takes one sample alone). A form of it would cost a second read of every multisampled read, by
    the word, and a resolve draw of its own; a program that makes such a texture opens it again;
  - `BlitCommandEncoder::generate_mipmaps` of such a texture read through a swizzle, or of a cube
    where set 1 has no fetch tail, or a full one, and of the `R8Unorm_sRGB` view of an `R8Unorm`
    texture made without `PixelFormatView` usage, whose image lists no word: `Gap::MipmapFilter`
    (another's levels are drawn, as a target's passes are);
  - an 8-bit sRGB texture on a device that does not sample its own Vulkan format, which holds it
    in no other format (`R8G8_SRGB` on every NVIDIA venue and on the Iris Xe under ANV; `R8_SRGB`
    and `R8G8_SRGB` on lavapipe and on the UHD 630 under Intel's Windows driver):
    `Gap::TextureFormat` of `TextureFormatCause::FormatQuery` (its UNORM twin with a decode in the
    shader is right for reads, gathers and nearest samples alone: a linear filter would average the
    encoded codes, and no texture's making says which sampler will read it), and as
    `WordAttachment::of` then
    serves it with no word, a render pipeline into it is the translator's refusal of the device's
    lack of the format;
  - a render pipeline that blends into a word attachment, but with factors one and zero, added,
    writes some of its channels, or covers by its alpha at attachment 0: the translator's refusal
    of the device's lack of the format (`Error::Translation`, `Unsupported` of `Format`);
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
  outside the region are not emulated ([Accepted differences](../ACCEPTED-DIFFERENCES.md)).
- A texture buffer made with a swizzle, or a view of one made with one, whose swizzle changes its
  format's read is read through it at a texture slot and through a handle (an argument buffer's
  texture, a resource ID): a buffer view maps no swizzle and a `gpuResourceID` carries none, so the
  function looks the swizzle up by the ID's index in a table of the device
  (`LoweringInputs::texel_swizzles`), 256 KiB made with the first such texture buffer. A draw or
  dispatch runs that content of its function, made at the first such call, where it binds such a
  texture buffer, and, where the function may read a texture buffer through a handle, while one lives
  on the device, whichever program made it: each read of a texture buffer there costs a load of four
  bytes and the choice of its channels, and with no such texture buffer nothing. Such a read of a
  texture buffer made behind the call that reads it, whose ID the program writes afterwards, applies
  no swizzle. A function the consumer compiled without the input is not lowered again: it is
  `Gap::TextureBufferSwizzle` in those calls. A swizzle that leaves the
  read unchanged asks nothing of a function (`metal::format::swizzle_reads_unchanged`): each channel
  from itself, or from a source that reads the same constant where the format lacks the channel.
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
  words twin where a texture buffer held as words lives in its queue's program as it is recorded
  (`Gauges::word_texture_buffers` counts every program's) or, where its encoder declared a heap with `use_heap`, as it is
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
- One whose counts lie in a buffer (an indirect draw or dispatch), a mesh draw and an execution of
  an indirect command buffer has no count for its submission to take away, so in an encoder that
  declared a heap it runs the words twin alone, each access
  testing whether its texture buffer is held as words (`Metrics::tested_word_runs` counts these
  too). So does a draw of patches in more than one instance, which KosmicKrisp draws wrong from
  indirect arguments (an Apple M3 Max, Mesa 26.3.1) and right as the direct draw it stays. The
  dispatch of `texel_buffer_heap_r8_read`, which does nothing but read, took 130% more GPU time so
  than its plain pipeline on the RTX 2080 (183.7 us, 183.5 to 184.1), and 6.6% more on the Radeon
  780M (256.3 us, 256.0 to 259.7), 35% more in runs while other programs kept all of its processor's
  threads busy (465.0 us, 454.9 to 469.0, against 343.8 us, 338.8 to 348.4).
- X of `RGBX8Unorm`, `RGBX16Float` and `RGBX32Float`, whose every read gives alpha one. A draw, a
  clear and a resolve store the bits of green there, as Metal's do. A copy or the CPU may put others
  there, and two calls then leave them where Metal makes them green's: a pass that loads such a
  texel and draws nothing to it, and `generateMipmaps`, whose levels hold the average of the X above.
  Only the bytes show it, or a view as another format. The conformance cases `rgbx8-targets`,
  `rgbx16-float-targets` and `rgbx32-float-targets` hold Metal's answers.
- `replace_region` and `get_bytes` of a texture not over a buffer go through the staging regions:
  a copy Metal does not make, counted in `Metrics::bytes_copied`.
- A texture made for shader writes whose format the device does not store through a storage
  image without a format, or holds through a view of another (`A8Unorm` held in red, an RGBX
  format, either `BGR10_XR` format and either `BGRA10_XR` one held as the UNORM codes of their bits), has no storage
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
  formats through `R32_UINT` and both `BGRA10_XR` ones through `R16G16B16A16_UINT`, encoded and decoded
  as Metal's codes under the same note. Such a texture's image lists the alias among its view
  formats and takes the storage usage for it (extended, [Textures](TEXTURES.md#textures)) only where its usage has
  shader write, and only where the device's image format query makes that image. The alias's
  views lie in the texture's run of level elements ([Set 1 and index grants](SET-1.md)), and a dispatch or a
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
  such a texture in its encoder, but for one written through its alias: the function then runs a
  content that tells such a texture by its resource ID's word and converts the texel as a slot's
  variant does (`LoweringInputs::alias_handles`), and the texture's storage element holds the
  alias's view. `StorageElementCase::SlotAlias` stays for a function the consumer compiled, for a
  slice of an imageblock written so, for a padded 10-bit plane the device does not write
  without a format, and for a 4:4:4 two-plane YCbCr texture held as its planes. The commands of an indirect command buffer run their states' own contents, so
  their writes of such a texture by resource ID store the texel unconverted, or nothing where no
  encoder declared one before. A write through a resource ID with no such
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
  the lab. A texture written through its alias holds a run of level elements while
  it lives, so a dispatch or draw that binds one more where no free run holds its levels is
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
  whose function reads it at a slot through its storage image (`access::read_write`) runs a
  variant of its state's content, made and kept as a storage alias's, that declares the slot's
  image with a format, as Vulkan then asks of a read: the texture's own (`Rg11b10f`, `Rgb10A2`),
  or, where SPIR-V names none for it, its storage alias's (`R8G8B8A8_UNORM` for `BGRA8Unorm`,
  `A2B10G10R10_UNORM_PACK32` for `BGR10A2Unorm`), red and blue exchanged. A texture made for
  shader reads and writes lists that alias among its view formats, and holds a run of level
  elements for the alias's views from the first such dispatch or draw, whatever its count of
  levels. The read stays `Gap::StorageElement` for a function the consumer compiled, which has no
  variant, for a format with no such declaration (`B5G6R5Unorm`), and for a view whose alias the
  image under it does not list. These formats are outside Metal's read-write tiers, whose reads
  Metal's documentation defines; Metal on Apple silicon runs such a texture all the same, and the
  conformance case `read-write-tier-round-trip-float` holds its answers. A read of one through an
  argument buffer or a resource ID is not refused, as no declaration tells it from a sample: it
  reads the texture's storage element without a format, outside Vulkan's valid usage
  (`VUID-vkCmdDispatch-OpTypeImage-07028`), and Vulkan does not define what that read returns.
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
- A function that takes a texture's resource ID from memory twice, where it may write that memory
  itself or the memory is `volatile` or `coherent`, and accesses the texture through both, loads the
  texture's storage image twice: the two IDs may differ. Otherwise the accesses of one read-write
  texture read one load of its image; two of an argument buffer's texture that stand in branches of
  their own keep a load each. On the UHD Graphics 630, Intel's Windows driver 101.2140 compiled an
  access after a branch that holds the other load with the image taken from a lane that may not run:
  a kernel that wrote a texture in a branch and read it after, with a load at each, hung that GPU.
  It compiles two accesses in branches of their own without that fault. Trigger: a guest whose
  shader writes a texture in a branch and reads it after through an argument buffer it writes.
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
- An upload into a 32-bit float depth (`Depth32Float`, or the depth of `Depth32Float_Stencil8`) by
  `replace_region` or a blit's `copy_from_buffer` is the device's copy into the depth aspect, and
  into a multisample texture the runtime's own draw of the same `float`s as `FragDepth`, on every
  device, under the static note `PrecisionNote::RestrictedDepthUpload`
  (`Texture::FLOAT_DEPTH_UPLOAD_NOTE`). A value within `[0, 1]` is copied exactly, except a denormal
  or `-0.0`, which a device may store as `+0.0`. A value outside `[0, 1]` or a NaN, which Metal
  keeps bit for bit, is the device's own, and so is every read, sample, comparison and copy of it:
  the runtime enables `VK_EXT_depth_range_unrestricted` on no device and reads no uploaded value.
  [Precision notes](../PRECISION-NOTES.md) has the measured answers.
- Their bytes are not copied (`Gap::TextureBytes`, its `TextureBytesCause` naming why) for a
  format of depth and stencil both in a copy of both (`replace_region`, `get_bytes`, a blit's
  copy without a plane option), and for the depth of `Depth24Unorm_Stencil8` held in a 24-bit depth.
  `replace_region` and `get_bytes` of a multisample texture are a blit's copy, in a command buffer
  of the call's own that it waits for, where Metal's CPU copies the bytes: a call submits once and
  takes a block for them. What a copy of a multisample texture's bytes refuses is in the known gaps of
  blit encoders.
- `Device::pixel_format_info` answers as an Apple M3 Max under macOS 27.0.1, not yet re-taken on
  27.3 (the known gaps of the macOS release), which describes none of the values from 630 to 645
  (`BGRA10Unorm`, its packed, sRGB, PQ and HLG forms, `R10UintX6`, `RG10UintX12` and the rest); an
  Apple M4 under 27.0.1 describes them.
- On a device with unified memory, a texture in a Shared heap is placed only where the device's
  optimal image of it takes the Shared memory type with no allocation of its own; elsewhere its
  placement is `Gap::HeapTexture`, which the consumer counts. lavapipe, the Radeon 780M and the
  Iris Xe (Mesa 26.2.6) take it. A device without unified memory makes it as an image of its own
  (below), whether or not its images take the Shared type.
- A `Stencil8` texture of any heap is an image of its own in device memory, a byte a sample on top
  of the heap's range for it, which is left unused, for the driver's fault that values are left in
  a cleared stencil (above). Its make takes memory, as a Shared heap's texture's does in the next
  entry.
- On a device without unified memory, a Shared heap's texture is an image of its own in device
  memory, and its range in the heap is left unused, where a Mac whose Metal makes Shared heap
  textures has unified memory and the heap's memory is the textures'. So the device memory a
  program's Shared heaps' textures take is the sum of their images' sizes, on top of the heaps'
  blocks, which are system memory the consumer took: their bytes are held twice, once unused.
  Where device memory runs out, such an image spills as any texture's does (a Private allocation's rule, [Memory blocks and buffers](MEMORY.md)): it takes the next memory type the image allows, in the device's order, and its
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
  of the buffer); a write encoded before another resource was placed over its bytes takes no move,
  though a command buffer that goes ahead of it wrote the other one, and leaves no texture placed
  since stale (no wrong texel was seen of it on llvmpipe, an RTX 2080 under NVIDIA's driver or an
  RX 7900 XTX under RADV; to note each such write took a plain dispatch 17 CPU instructions more on
  868); a first use rt cannot name (no slot, `use_resource` or `use_heap` reaches the
  texture) does not move a texture placed over another's bytes; a declared write (`use_resource`
  with a usage that writes) counts as a write of the whole resource where a function of the command
  can write such a resource so, a texture through a handle or a buffer through an address, and where
  nothing else the encoder declares written, or the command writes by name, lies over its bytes.
  Where two resources over the same bytes are declared written, the declarations do not say which of
  them holds what the program wrote, and neither counts as written, so that neither loses its texels
  to a move; a program that turns from one of the two to the other through handles or addresses alone
  gets a barrier of every write of memory between the two, and not the move from the undefined layout
  that Vulkan asks for, as nothing tells the turn, so Vulkan promises nothing of what the second then
  holds (without that barrier an Iris Xe under ANV lost texels of it); a move is of the whole image,
  so where an alias's write met only part of it, the move takes the rest too. Where a draw is the
  first use of a texture placed over another's bytes, or writes a texture that nothing earlier in
  its command buffer wrote, nor an alias of it, and an earlier command there used those bytes, the
  move goes between the two: the rendering ends and begins again in another `VkCommandBuffer`, a
  store and a load of its attachments that Metal does not make (counted in
  `Metrics::rendering_interrupts`), as at a `use_heap` between two draws. A move from undefined may write
  the texture's memory, as AMDVLK's does on a Radeon 780M (RADV's and ANV's left an alias's texels
  as written), so an older texture's bytes may change where a newer texture placed over them is
  read before it is ever written, and where the older one is read through a heap declaration
  (`use_heap`, which moves the heap's unmoved textures ahead of its segment, but for one whose
  bytes another resource wrote since it was placed) after the newer one was made and before that
  one is written. RADV's (Mesa 26.3.2) writes a depth texture's metadata on an RX 7900 XTX: a read of
  a heap texture whose place another has taken, a copy out of it among them, moves it from undefined
  where that is its first use, and changed texels of the depth texture that holds the place now,
  where Metal leaves undefined only what is read. Nothing stands in: a program reads no texture whose
  place it gave to another.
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
  (`Gap::TextureOverBuffer`). A tiled texture is made of any number of levels ([Textures](TEXTURES.md#textures)).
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
- `Texture::get_bytes` of a tiled texture's level past the first returns the level's contents, as
  Metal documents `getBytes:`. Metal's own returned bytes of the buffer there, not the level's
  contents (the conformance crate's probe `linear_texture_pitches.m`, group `tiledlevels`, on an AMD
  Radeon Pro 5300M and an Intel UHD Graphics 630): the runtime does not copy that.
- A tiled texture over a Shared buffer placed in a heap is made as over any other Shared buffer,
  and takes the fill it owes in a command buffer that names it: a slot, a blit, a render pass,
  `use_resource`, or a `use_heap` of its heap after it was made. Metal's answer for a use that
  the heap's declaration alone names is not measured.
- A texture over a buffer placed in a heap, in an image of its own, takes its copies in a command
  buffer that names it: a slot, a blit, a render pass, `use_resource` or `use_heap` of its heap. One
  made after the encoder's `use_heap` is not named by it, so a function that reaches it through an
  argument buffer with that declaration alone reads the texels of its last copy, or undefined ones
  before the first.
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
  copied (`OverCause::Pitch`) at every use the rows ([Textures](TEXTURES.md#textures)) do
  not serve. RADV lays a linear image's rows on GFX9 to GFX11 GPUs at a multiple of 256 bytes
  (Mesa's `ac_surface.c`, the linear pitch's alignment of 256 bytes in elements, and
  `radv_image.c`'s explicit layouts), so `Device::minimum_linear_texture_alignment` answers 256
  on the Radeon 780M for `A8Unorm`, `RG8Unorm`, `BGRA8Unorm`, `RGBA8Unorm` and `RGBA16Float`,
  and a program that pads its rows to less copies there. It is the driver's documented layout, not
  a driver bug. What keeps the copy:
  - a use that samples, gathers or compares, a draw's use of any kind, and a texture a dispatch
    reaches both at a slot that takes the rows and through its image ([Textures](TEXTURES.md#textures)): the rows are
    built for kernels' slots alone, and a render pipeline's functions are not lowered for them. In
    the programs we saw, a draw samples such a texture, and its sampler needs an image;
  - over a Shared buffer the copy in is made at each submission that uses the texture, also where
    no byte changed since the last one: no call of Metal's tells a CPU write to Shared memory;
  - a read over a Shared buffer in host memory on a device without unified memory, where the
    texel-buffer read of host memory measured slower than the copy and the image read;
  - on a device that gives a Managed buffer a device copy (one without unified memory), a slot
    that writes a texture over it keeps the copy: it writes the texture's image, which goes back
    to the device copy before the next command that reaches the buffer. A slot that reads it takes
    the rows and reads the device copy, so its command buffer takes no copy in of the image for it;
  - on such a device, each `did_modify_range` capture copies in every texture over the ranges it
    names, those kernels reach as rows included (`Metrics::over_copies_captured`), as the capture
    cannot tell whether a later command buffer uses the image. A capture that leaves the copy in to the first command buffer
    after it that uses the image is not built;
  - a texture a function reaches through a handle (an argument buffer, declared through
    `use_resource`): a handle reads and writes its image, with its copies, whatever the kernel's
    slots take. So a command that may write such a texture and writes its rows' bytes by an
    address loses the second (above), though a program that writes the one or the other, by what
    it finds as it runs, loses nothing on Metal, where the two are the same bytes.
- A command buffer that wrote such a texture over a Managed buffer's device copy and is
  never committed leaves the texture's entry with the buffer until the buffer is released.
- A `replace_region` on a Managed texture made after a commit and before the GPU reaches that
  command buffer's upload is seen by it; Metal on a two-copy GPU sees it only until the command
  buffer is scheduled. One of a plane of an exported surface in the copy form is seen by a command
  buffer committed before it only where one submission carries both; Metal's CPU writes the
  surface's memory itself, and every command buffer the GPU has not reached reads it.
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
  the colour render targets ([Textures](TEXTURES.md#textures)): a depth or stencil texture, a multisample or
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
  A function that reads a slot it declares `access::read_write`, bound to such a texture, runs a
  content lowered for it, which takes each channel of the texel it reads as the swizzle names it,
  as Metal does; a texture atomic there answers red unswizzled, as Metal's does. A function the
  consumer compiled, and an object or mesh function, has no such content: the draw or dispatch is
  `Gap::SwizzledReadWrite`, found when the pipeline state or a binding changes. Metal's validation
  layer refuses every one of these binds, as a swizzled texture has no shader-write usage. A texture's
  own descriptor takes a swizzle without shader-write usage (`Refusal::TextureSwizzleWithWrites`;
  texture buffers also refuse render-target usage with a swizzle); one of Metal's unknown usage is
  made, as Metal makes it, and takes every use as such a view does. A render pass stores a swizzled
  render target unswizzled; in-place input-attachment and tile-image reads use identity attachment
  views, while feedback-loop and shadow `[[color(n)]]` attachment fetches use set 1's optional
  fetch tail ([Set 1 and index grants](SET-1.md)) when the swizzle changes the format's read (reusing the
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
  A dispatch or a draw whose slot holds a texture of a format with no such word (a padded plane
  format such as `R10Unorm_X6`, whose texels Metal's own bicubic filter reads as zero on an M3 Max,
  or a stencil or integer format, which no filter samples) is
  `Gap::BicubicTexels`, naming the slot and the format, found when the pipeline state or a binding
  changes. An argument buffer's texture is sampled by the format its resource ID names, with nothing
  pushed or checked. Only a render state whose functions sample through a bicubic sampler lists a slot to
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
  (`SamplerState::precision_note`), on every device ([Sampler states](TEXTURES.md#sampler-states)); so does a pipeline whose
  function samples through a constexpr sampler of such a border, among its `precision_notes`.
- A drawable's texture (see [Presenting](PRESENTING.md)) has no view of another pixel format
  (`Gap::TextureView`), and a draw that reads it as an attachment of its own pass is `Gap::Draw`
  of `AttachmentRead` (`ImageWithoutReads`): the swapchain's image lists no other format and has
  no feedback usage.
- A texture of Metal's 4:2:2 chroma-pair formats, `GBGR422` and `BGRG422`, is held as its bytes,
  an `R8G8_UNORM` image at its full width, since Vulkan's 4:2:2 formats (`G8B8G8R8_422_UNORM`,
  `B8G8R8G8_422_UNORM`) are viewed only through a sampler Y′CbCr conversion, whose chroma
  reconstruction is the implementation's. Only a function lowered for the texture reads its texels
  as Metal's (`LoweringInputs::chroma_pairs`, `LoweringInputs::chroma_handles`): a draw or
  dispatch that binds one at a texture slot its functions read, or that runs a function that may
  reach a `float` colour texture through a handle while one lives in its queue's program
  (`Gauges::chroma_textures` counts every program's), runs the state's content lowered for it. That content is made at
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
  read outside it is an [accepted difference](../ACCEPTED-DIFFERENCES.md). A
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
  dispatch while one lives in its queue's program; in a consumer's session in which a camera preview opened,
  0 such makes were seen. A linear or bicubic sample carries
  `PrecisionNote::BicubicFilterArithmetic`, which the texture states as its static note
  (`Texture::precision_note`). A texture of any usage is made and read, as Metal makes and reads
  it: one whose usage names shader writes or a render target has no storage element, so a function's
  write of it is `Gap::StorageElement`, and a pass that attaches it is `Gap::ChromaPairsUse`. So are
  a swizzle and a function compiled outside the runtime that would read such a texture; a type
  other than 2D, an odd width, more than one level and a view are `Refusal::ChromaPairs`, as Metal
  refuses them. Metal takes a copy between a buffer and such a texture whose buffer rows lie closer
  together than the region's rows are long, so that they overlap. A copy into the texture reads
  each row through a region of its own, with no extra copy, as one Vulkan region takes no row
  stride below its width. One into the buffer goes through a block of the runtime's own
  (`Metrics::aside_copies`), and what the bytes that two rows share hold is the device's own, as
  Metal states no order for them.
- A texture of a two-plane YCbCr format held as its planes (`Buffer::new_ycbcr_texture`:
  `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P`,
  `YCBCR10_444_2P`, the `_sRGB` twins of these, `RGB8_420_2P`, `RGB8_444_2P` and `RGB10_420_2P`) is
  two images over its surface's bytes. Its luma plane is at its index's
  element of set 1 and its chroma plane at the same element of set 2. Each is the image
  `Buffer::new_texture` makes of the plane's own format
  (`R16Unorm` and `RG16Unorm`, or `R8Unorm` and `RG8Unorm`) at the plane's start and pitch: in place
  where the device's linear image lies there, and otherwise that plane's counted copy
  (`Metrics::over_copies`, of its cause). Only a function lowered for the texture reads its texels
  as Metal's (`LoweringInputs::two_plane_slots`, `two_plane_handles`, made as the set 2 paragraph
  above says): a read inside the texture, a pixel fetch and a nearest sample are Metal's texel
  exactly, under each format's own addressing (a read outside it, [Accepted differences](../ACCEPTED-DIFFERENCES.md)); a linear
  sample is the device's sample of each plane converted or taken as it is, under `PrecisionNote::PlaneSampleConversion`; a gather is Metal's texel at each of its
  footprint's four texels, exactly; a bicubic sample reads its sixteen texels from both planes, each
  converted before the sum (the conformance case `bicubic-samples-of-surfaces`). Refused by
  `Gap::YCbCrPlanes` are a device whose limits hold no set 2, a swizzle, a view that is neither 2D
  nor a 2D array of 8-bit codes, and a pass into any view. A view in the sRGB twin of a converted
  texture, or in the format the twin is of, reads the same planes; one in any other format is refused
  as Metal refuses it. A view as a 2D array of the texture's slice reads its luma plane's codes alone,
  `(Y, 0, 0, 1)`, and `(0, Y, 0, 1)` of an `RGB8_*` format, as Metal's does (the conformance case
  `ycbcr-plane-views`; in an `_sRGB` format
  Metal's luma is the same and its green and blue are stray, here 0); one of 10-bit codes, which a
  function decodes from their words in a 2D texture alone, is refused, where Metal makes it. It is a
  view of that plane's image, and a blit between it and another texture is refused (`TextureBytesCause::YCbCrPlanes`).
  `Texture::get_bytes`, `Texture::replace_region` and a blit between the texture and a buffer
  move the luma plane's bytes, a code a texel, as Metal's do (the conformance case
  `ycbcr-plane-bytes`), and a blit between two such textures both planes'
  ([Accepted differences](../ACCEPTED-DIFFERENCES.md) names where Metal's differs). The
  texture is made of any usage and answers it, as Metal's is (the conformance cases
  `two-plane-usage-*`: `RGB8_420_2P` and `YCBCR8_420_2P` over a `420f` surface, made for shader
  read, write and render target, for write and render target, for render target alone and for
  write alone, `RGB8_444_2P` and `YCBCR8_444_2P` over a `444f` one likewise, and `RGB10_420_2P` and
  `YCBCR10_420_2P` over an `xf20` one for shader read and write, an Apple M3 Max, macOS 27.0.1).
  Its planes hold no storage element, so a shader's write of a 4:2:0 one through a slot leaves its
  texels as they were and the command buffer completes, as on plain Metal, whose API validation
  stops that dispatch ("Non-writeable texture format"). A write of an `RGB8_444_2P`,
  `YCBCR8_444_2P` or `YCBCR8_444_2P_sRGB` one, or of a view of one, at a slot of a function the runtime
  lowers stores into both planes, as Metal's does: the function's variant
  (`StorageImageClass::Planes`) writes each texel's luma code through the luma plane's storage view
  and its Cb and Cr codes through the chroma plane's, the codes a pass's store works
  (`PrecisionNote::DeviceColorConversion`). Those views lie in a run of two level elements
  ([Set 1 and index grants](SET-1.md)), never at the texture's index. Both planes of a texture made for shader
  writes so take the storage usage, and a plane whose linear tiling lacks it is the counted copy;
  of Metal's unknown usage they go without it there, and a write is `Gap::StorageElement`. So is,
  of any of these textures, a slot declared `access::read_write`, any write of a 4:2:2 or a 10-bit
  4:4:4 one, not built (Metal leaves the texels of a 4:2:2 one as they are and stores the codes of a
  4:4:4 one), and a write declared by
  `use_resource`, which reaches the texture by its resource ID. An
  `RGB8_420_2P` or `RGB10_420_2P` texture of an odd width or height is refused at its making where
  its usage has render target or is Metal's unknown usage (`Refusal::YCbCrTargetExtent`), as Metal
  makes neither and makes it for shader read alone (the conformance cases
  `ycbcr-plane-targets-odd-makes` and `ycbcr-plane-targets-odd-makes-codes10`, an Apple M3 Max,
  macOS 27.0.1).
- A render pass into a `YCBCR8_422_2P_sRGB` or `YCBCR10_422_2P_sRGB` texture is refused at its start
  (`YCbCrPlanesGap::RenderTarget`), its store not built: what Metal stores into one is not measured.
  A texture of a 4:2:2 format is made of every usage and every size, one of an odd width or height
  for rendering among them, as Metal makes a converted 4:2:0 one; its answer for these is not
  recorded.
- A texture of `RGB8_422_2P`, `RGB10_422_2P` or `RGB10_444_2P`, whose texels are their codes, and of
  a packed two-plane format (`_PACKED`) is refused at its making (`Gap::TextureFormat`), as is one
  of a two-plane format read through another curve (`_PQ`, `_HLG`, `_XR`).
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
  planes inside the pass reads what they held before it, and is refused after a memory barrier
  over render targets that follows a draw of the pass (`Gap::Draw` of `AttachmentRead`,
  `StoredPlane`). A pass into the texture is refused once a texture made later took its index
  (`YCbCrPlanesGap::Displaced`).
- A texture of `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`,
  `YCBCR10_422_2P` or `YCBCR10_444_2P` held as its planes, of render-target usage or Metal's unknown
  usage, renders through an image of floats as a
  two-plane RGB texture does (above), but that a `float` a fragment function writes into one of the
  three 10-bit formats goes to its `half` toward zero, as Metal's tile takes it (an Apple M4, macOS
  27.0.1, and into the `_sRGB` twins of the 4:2:0 and the 4:4:4 one an Apple M3 Max), its planes
  made for shader read and write, never as attachments. A pass that loads it draws each texel's
  colour into the image as a read of the texture gives it: the planes' codes converted by the
  texture's range and matrix to a step of 1/2048, which a `half` holds exactly, a 4:2:0 texel's
  chroma by the 9, 3, 3 and 1 filter (`Metrics::ycbcr_load_draws`). A pass that stores it, by an
  action other than `DontCare`, and begins its rendering ends with one dispatch of the runtime's
  store kernel (`Metrics::ycbcr_store_dispatches`), which reads the image and writes both planes
  through storage views of their own, out of every resource ID's reach, each plane at home in the
  general layout. A plane already in the counted copy for another cause is at home in the general
  layout too, and that layout's cost on its image is not measured. The kernel works each texel's
  codes by Metal's rule, in integers: each channel's `half` clamped to `[0, 1]` and taken to its
  step of 1/2048, each code a fixed-point row of the three steps rounded half up and clamped, a
  4:2:0 chroma code the mean of its 2 x 2 group's sums rounded half up, a 10-bit code the high ten
  bits of its word (`metal2vulkan::pipeline::OwnKernel::YCbCrStore`). It writes each code to its
  plane's normalized storage view as a `float`, the code over 255 or the word over 65535, which the
  device rounds to the plane's code, either code nearest the value times the format's largest
  code (`PrecisionNote::DeviceColorConversion`, which the pass carries). That rule, fitted to the conformance family
  `ycbcr-converted-targets` (44 cases over `420v`, `420f`, `422v`, `444v`, `444f`, `x420`, `xf20`,
  `x422`, `xf22`, `x444` and `xf44` surfaces under BT.601, BT.709 and BT.2020: every step of each
  channel alone and of gray, the values a store clamps, random colours, and colours chosen where
  another table that fits the sweeps stores another code; an Apple M3 Max, macOS 27.0.1), stores
  every code Metal stored there. Of `YCBCR8_422_2P` and `YCBCR10_422_2P` it stores every code of our
  probe's draws over `422v`, `x422` and `xf22`, a pair the mean of its 2 x 1 texels' sums, and of
  `YCBCR10_444_2P` of its draws and clears over `x444` under BT.601 and `xf44` under BT.709 (an
  Apple M4, macOS 27.0.1: random colours, most beside a tie, and a gray ramp; the translator's test
  `the_rule_stores_every_code_of_our_probes_passes`); among the cases are draws over a loaded `x422`
  and a loaded `x444` texture and a blend over `x444`, none of a blend into a 4:2:2 one. The device
  test `every_device_stores_metal_s_codes_of_a_converted_pass_into_its_planes`
  checks the codes each device it runs on stores against it, under each range and matrix, its full-range BT.601
  planes holding every 8-bit code of `YCBCR8_444_2P` and every 10-bit word of `YCBCR10_420_2P`,
  `YCBCR10_422_2P` and
  `YCBCR10_444_2P` in each channel. A pass whose load action is not
  `Load` stores the store's reach, the pass's area rounded up to 32 pixels a side and clipped to
  the texture's size, as the two-plane RGB formats' does. A pass that loads stores the box its
  draws' scissors cover ([Accepted differences](../ACCEPTED-DIFFERENCES.md) says how the box lies
  and what Metal stores past it), the luma past the box keeping its codes; a draw through an empty
  scissor or one past the area adds nothing, and a pass whose draws add nothing stores nothing (the
  device test `every_device_stores_a_loaded_converted_pass_inside_its_draws_box_alone`). A blend's
  result is the device's rounding into the `half`, which its pipeline notes
  (`PrecisionNote::DeviceColorConversion`). The image of floats, the load's draw and the store's
  dispatch are work Metal does not do. A pass into such a texture made for shader write alone, or
  into a 4:2:0 one of an odd width or height or a 4:2:2 one of an odd width, which is made, is
  `Gap::YCbCrPlanes` of `RenderTarget` at the pass's start; Metal's answer to an odd one is not
  recorded. On a device whose linear tiling of a plane's format lacks what the store's storage view
  asks of it that its optimal tiling has (the storage image, and its reads and writes without a
  format), a texture made with explicit `RenderTarget` usage takes the counted copy for that plane
  (`Metrics::over_copies`). Its store writes the optimal image and the submission copies the result
  back to the buffer. A plane that can be written in place stays in place. That copy is a known gap:
  a store drawn into the plane's linear image as a colour attachment, as the two-plane RGB formats'
  passes store, would need none, and is not built. It is reopened when a guest's device is seen to
  take the copy; on the RTX 3090, Iris Xe and Radeon 780M no plane's linear tiling lacks the
  storage. For unknown
  usage both planes omit storage so a sampled texture avoids a copy for a store it may never
  need. The device counts these textures (`Metrics::ycbcr_unstored_textures`) and refuses a
  pass into one with `Gap::YCbCrPlanes` of `LinearStorage` at the pass's start. The validation
  crate's rdna2, ARL and Pascal profiles (`amd-rdna2-apu-radv`, `intel-arl-anv`,
  `nvidia-pascal-linux`) are unaudited, as their records hold the storage image in each plane
  format's linear tiling but no `VkFormatProperties3`, which carries the reads and writes without a
  format.
- A texture of `YCBCR8_420_2P_sRGB`, `YCBCR8_444_2P_sRGB`, `YCBCR10_420_2P_sRGB` or
  `YCBCR10_444_2P_sRGB` over a surface's two planes is held and read as its base format's is
  (above), by functions lowered for one (`LoweringInputs::two_plane_srgb`), so that no other
  function's module carries the curve: each texel's converted steps go through the sRGB curve as
  Metal reads them, exactly, at a read, a nearest sample and a gather, and a linear sample mixes
  four of those texels by the coordinate's fractions in the shader's arithmetic
  (`PrecisionNote::PlaneSampleConversion`). It renders as its
  base format does, its image of floats holding linear `half`s: a pass that loads it takes each
  texel's codes through the inverse sRGB curve as a read of the format on Metal does, to the nearest
  `half`, a tie up, a blend is the device's of the linear `half`s, and the store takes each
  channel's step of 1/8192 through the curve and then the same rows. That curve is the inverse of
  the one Metal's read decodes by, 512 straight segments; it gives every code Metal stored in the
  conformance cases `ycbcr-converted-targets-*-srgb*` but the blended ones (an Apple M3 Max, macOS
  27.0.1: every step of each channel alone and of gray over `444v`, `420f`, `x420` and `x444`
  surfaces, every `half` below 1/8, loads, a clear). A load and a blend of `YCBCR10_444_2P_sRGB` are
  not measured.
- A texture of `RGB10A8_2P_XR10` over a `b3a8` surface's two planes (`Buffer::new_ycbcr_texture`)
  is the format's own image over the first plane, its colour words, and an `R8Unorm` texture over
  the second, its alpha bytes, whose view with its byte in every lane is the texture's element of
  set 2 where its usage has `ShaderRead`, and of a texture of `RenderTarget` usage alone where
  both planes are at home in a layout an element names ([Textures](TEXTURES.md#textures)): in place, and as copies on a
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
  planes', each at an element of its own that no shader reads ([Set 1 and index grants](SET-1.md)), at one
  descriptor write for each such array of a call. On NVIDIA (an RTX 2080 at 620.85.02 and an RTX
  5080 Laptop at 615.71.09, Linux) a precise occlusion query over several draws counts the samples
  of its last draw alone in a command buffer that binds a set whose image array was last written
  with a view since the command buffer before, in bursts of about 0.2 s every 2 to 2.5 s of the
  device's first 10 s; with a null last it counts them all. The texel-buffer and sampler arrays do
  not matter. The null is a workaround, on every device, held by the test
  `no_call_leaves_a_view_an_image_array_s_last_write` (`tests::arrays`), until the driver is
  fixed.
- A block compressed texture over a Private buffer is refused as one over any other buffer is
  (`Refusal::BufferTextureFormat` of `Buffer::new_texture`). Metal on an M3 Max (macOS 27.0.1) makes
  one there of BC1, BC3, BC4, BC5, BC6H and BC7, and answers nil over a Shared buffer. That is one
  Apple GPU's answer: a Mac with an AMD or an Intel GPU was not asked, and may answer nil. No program
  seen makes one.
