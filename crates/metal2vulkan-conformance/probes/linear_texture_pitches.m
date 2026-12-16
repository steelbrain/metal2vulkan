// What the x86 Macs' Metal answers for a texture's rows off the device's linear texture alignment,
// and when a texture made by a buffer's tiled form takes the buffer's bytes.
//
// Thirteen groups of cases, each case in a process of its own (`posix_spawn` of this binary; a case
// Metal ends ends its process alone, and its END line says how, with the step it was at and
// Metal's words from its standard error; after the first case whose command buffer ends in an
// error, whose child times out or whose Metal words name a GPU fault, no further case runs, and
// DONE counts the cases skipped):
//
//   align    `minimumLinearTextureAlignmentForPixelFormat:` and
//            `minimumTextureBufferAlignmentForPixelFormat:` for A8Unorm, RG8Unorm, BGRA8Unorm,
//            RGBA8Unorm and RGBA16Float.
//   buftex   `-[MTLBuffer newTextureWithDescriptor:offset:bytesPerRow:]` over a Shared buffer, a
//            2D texture 96 bytes of texels wide and 8 rows high, ShaderRead, at a bytesPerRow of
//            96, 128, 192 and 256 (and the row rounded up to the alignment, where that is none of
//            them) at offset 0, and at offset 64 with the aligned row. A texture it makes is read
//            by a kernel's `sample()` (nearest, at each texel's centre) and by a blit into a
//            buffer, and each read is compared with the buffer's bytes: `match` (every texel the
//            bytes at the case's offset and row), `as(pitch=Q,off=O)` (every texel the bytes at
//            another offset and row) or `none(k/N)` (k texels of N at the case's).
//   devtex   A texture of the device (`newTextureWithDescriptor:`), filled at each of those rows
//            by `replaceRegion:mipmapLevel:withBytes:bytesPerRow:` (Managed) or by a blit from a
//            Shared buffer, `copyFromBuffer:...sourceBytesPerRow:...toTexture:` (Private), then
//            read and compared as above.
//   tiled    A one-level texture made by the buffer's tiled form,
//            `newTiledTextureWithDescriptor:offset:bytesPerRow:` (SPI, reached by its selector
//            after `respondsToSelector:`), and by the public form as the control, over a Shared
//            or Managed buffer (the descriptor of the buffer's mode; and, for the tiled form over
//            a Shared buffer, a Managed descriptor, the mode the validation layer asks of the
//            tiled form): BGRA8Unorm at the aligned row and A8Unorm at a row of 96 bytes. Bytes A
//            are in the buffer before the make (a Managed buffer's sent by `didModifyRange:`).
//            Read 1; the CPU writes bytes B over the whole buffer with no call; read 2; then one
//            of `didModifyRange:` of the whole buffer (Managed only), the texture's
//            `didModifyData` (SPI) or a `replaceRegion:` of row 0 with bytes C; read 3. Each read
//            is a kernel's `sample()`, then a blit, and counts the texels that hold A, B, C or
//            none of them. After `replaceRegion:` the buffer's row 0 as the CPU sees it is
//            counted the same way.
//   tiledmake  Whether the tiled form takes the bytes at the make or at the first use: over a
//            Shared buffer, with a Shared and with a Managed descriptor, the two tiled shapes
//            above, bytes A, the make, bytes B written by the CPU before any GPU use and with no
//            call, then reads 1 and 2 as above (A: taken at the make; B: at the first use). The
//            control calls `didModifyData` after B's write.
//   tiledpriv  The tiled form over a Private buffer, the two tiled shapes with a Private and with
//            a Managed descriptor, and the public form (BGRA8Unorm, aligned row, Private
//            descriptor) as the control: the buffer filled with bytes A by a blit from a Shared
//            buffer, then the make and, where it is made, read 1.
//   tiledx   The tiled form in the shape validation takes (a Shared buffer holding A, a Managed
//            descriptor), BGRA8Unorm at the aligned row and A8Unorm at a row of 96 bytes:
//            p4blit, p4kernel, p8rt  read 1 (the first use); a GPU write of the whole texture
//                     (G by a blit from a buffer; K by a kernel's write(), usage ShaderWrite; R by
//                     a render pass, usage RenderTarget, that clears it and draws a triangle over
//                     it, each texel's colour from a buffer); the buffer as the CPU sees it after
//                     waitUntilCompleted; read 2; `didModifyData`; read 3; the buffer again.
//            p2       read 1; B written with `didModifyData`; read 2; D written with no call;
//                     read 3.
//            p5before, p5after  `getBytes:` of the texture before its first use, or after read 1
//                     and a CPU write of B with no call, against the buffer's bytes then.
//            p7       a blit of G into the buffer after the make and before the first use, then
//                     read 1.
//            p9bare, p9used  B written with no call, then the first use: a kernel's sample() of
//                     the texture reached only through an argument buffer, without and with
//                     `useResource:`; then a read with the texture bound directly.
//            p6l2, p6l3  two or three levels: each level read by a blit, matched against the
//                     buffer's bytes (the start and row that match the most texels) and against
//                     the 2x2 mean of the level above it (within 1).
//            Reads count the texels holding A, B, C, D, G, K or R, every byte zero (`zero`), a
//            sample the kernel never stored (`unwritten`), or none of these (`other`).
//   tiledtake  When the tiled form takes the buffer's bytes, and what its lower levels are made
//            of; the same shapes as tiledx, over a Shared buffer holding A:
//            q3run, q3commit  the first use (a kernel's sample() and a blit) in a command buffer
//                     whose first command waits on a shared event: encoded, committed, B written
//                     by the CPU with no call, then the event signalled (q3commit: B written
//                     between the encoding and the commit); then a read.
//            q4dmd, q4rr  three levels: every level read (the first use); B written with no
//                     call; `didModifyData` (q4dmd) or a `replaceRegion:` of level 0's row 0 with
//                     C (q4rr); every level read again.
//            q5make   three levels; B written with no call after the make, before any GPU use;
//                     every level read.
//            q2rtfirst  RenderTarget usage; a render pass as the first use; the buffer as the CPU
//                     sees it; a sample and a blit by later command buffers.
//            q1priv   a Private descriptor: made or nil, and where made, read 1.
//            A level read compares level 0 with the buffer's bytes as they are then (`now`) and
//            with A, exactly, and a level below with the 2x2-mean chain of each (within 2) and
//            with the 2x2 mean of the level read above it (`above`, within 1).
//   tiledorder  The order of GPU and CPU writes around a use; the same shapes, over a Shared
//            buffer holding A:
//            o_a_same, o_a_apart  before any GPU use, a blit of B into the buffer and then the
//                     first use (a kernel's sample() and a blit), in one command buffer or in two.
//            o_b_encfirst, o_b_callfirst  after read 1, a use encoded, then C written by the CPU
//                     and `didModifyData`, then the commit (o_b_callfirst: C and the call before
//                     the encoding); then a later read.
//            o_c_midwait, o_c_waitfirst  before any GPU use, one command buffer: a blit of B into
//                     the buffer, a wait on a shared event, the first use (o_c_waitfirst: the wait
//                     first); committed; about 200 ms later the buffer as the CPU sees it and C
//                     written by the CPU; then the event signalled; then a later read.
//   tiledmanaged  The tiled form over a Managed buffer and, as the control, over a Shared one,
//            each with a Managed and with a Shared descriptor, on both devices, in the tiled
//            shapes: made (its storage mode) or nil, and where made, the tiled group's reads
//            with `didModifyData` as the call.
//   tiledlevels  The levels past the first of a tiled texture of two levels (v2) and of three
//            (v3), over a Shared buffer with a Managed descriptor, in the same shapes, in the
//            conformance case's contents (`solid`: one BGRA8Unorm texel over every byte, as the
//            conformance crate's `tiled_textures::Content`, of which A8Unorm takes the first
//            byte) and in the patterns (`pattern`). A in the buffer at the make; B written by the
//            CPU before any GPU use; read 1 (the first use); C written; read 2; `didModifyData`;
//            read 3; A written; then `getBytes:` of every level. Only the call is a call: the
//            CPU's writes make none. A read is a blit of every level, the blits in one command
//            buffer. Each level is compared with the 2x2-mean chains of A, B and C (`exact`: the
//            texels equal in every byte; `near`: within 2, below level 0) and with the 2x2 mean
//            of the level above it as read (`above`: within 1; `maxdev`: the largest difference
//            of a byte), and named by `word`: the content whose chain it holds exactly,
//            `means-of-` the one it holds within 2, `zero` or `other`. A getBytes level is also
//            compared with the level as read 3 read it (`as-read`).
//   tiledint  The levels past the first of a tiled texture of two and of three levels in formats
//            no linear filter makes levels of: RGBA8Uint and R32Uint (integer formats), and
//            RGB9E5Float (which Vulkan does not require a device to blit into,
//            `E5B9G9R9_UFLOAT_PACK32`). Over a Shared buffer with a
//            Managed descriptor, at the format's aligned row, ShaderRead: A in the buffer at the
//            make; B written by the CPU before any GPU use; read 1 (the first use); C written and
//            `didModifyData`; read 2. A read is a blit of every level into a buffer, the blits in
//            one command buffer, so every texel is read as the word it stores. Level 0 is counted
//            against A, B and C laid at the row; a level below, texel by texel, against each class:
//            `zero`; `pick-TL`, `pick-TR`, `pick-BL`, `pick-BR` (the word of that texel of the 2x2
//            of the level above under it); `corner0` (level 0's texel at the same place); `box`
//            (within 1 of the 2x2 mean of the level above in every component; RGB9E5Float's within
//            1 unit of the texel's last mantissa place, its colours decoded), with the texels that
//            are exactly the mean rounded down (`box-floor`) or half up (`box-round`), or
//            RGB9E5Float's mean encoded by the shading language's rule (`box-enc`), and the largest
//            deviation (`maxdev`); `buf-` the content taken or A, the buffer's bytes at the start
//            and row (after the levels above, at the row, the row halved per level or packed) that
//            match the most; and at read 2 `prev` (the level as read 1 read it). `class` names the
//            first of these that every texel holds, `zero` then `prev` then the rest as listed,
//            else `other`. Two texels of each level are printed as words beside the four they would
//            come from. The case line says each device's `supports32BitFloatFiltering`.
//   tiledfmt A tiled texture of one and of three levels in a block-compressed format, BC1_RGBA
//            (48 by 8 texels, 12 by 2 blocks), two depth formats, Depth32Float (24 by 8) and
//            Depth16Unorm (48 by 8), and a stencil format, Stencil8 (96 by 8): each texture's rows
//            96 bytes of units (a texel, or of BC1_RGBA a block of 4x4 texels), 256 bytes apart,
//            over a Shared buffer holding A, with a Managed and with a Private descriptor,
//            ShaderRead. Whether it is made (MADE, or RESULT made=nil); where made, as tiledint:
//            B written by the CPU before any GPU use; read 1 (the first use); C written and
//            `didModifyData`; read 2, a read a blit of every level into a buffer. Depth32Float's
//            contents are floats of 2^-5 to 1, Depth16Unorm's the tag over 13 bits of a hash, the
//            others' the pattern's bytes. Level 0 is counted against A, B and C laid at the row, a
//            unit at a time; a level below, a unit at a time, against `zero`, the four picks of the
//            2x2 above it (a coordinate past the level above clamped to its last unit), `corner0`,
//            `box` (of Depth16Unorm and Stencil8 within 1 of the 2x2 mean, with the exact floor and
//            round-half-up counts; of Depth32Float within a float step of it, `box-round` its float
//            exactly), the buffer's bytes as tiledint finds them, and at read 2 `prev`; `class` as
//            tiledint's. Two units of each level are printed beside the four they would come from.
//
// buftex, devtex, tiledmake and tiledpriv run twice, with Metal's API validation off
// (MTL_DEBUG_LAYER removed from the child's environment) and on (MTL_DEBUG_LAYER=1); the case
// line's `layer` says whether the device the child made is the validation layer's (its class is
// an MTLDebug one), and the END line's `banner` whether Metal printed its validation banner.
// align, tiled, tiledorder, tiledmanaged and tiledlevels run with it off, tiledx with it off but
// for p4 and p8, which run both, tiledtake with it off but for q1priv, which runs both, and
// tiledint and tiledfmt with it off and on.
//
// The devices are told apart by their flags alone, never by a name: `5300M` is the one neither
// low-power nor removable, `UHD630` the low-power one. A device line says whether the name holds
// what the label expects (`name_check`), and prints no name or identifier.
//
// Build (no GPU needed to build), for an Intel Mac:
//
//   xcrun clang -arch x86_64 -mmacosx-version-min=13.0 -O1 -fobjc-arc -Wall -Werror \
//       -framework Metal -framework Foundation -o linear_texture_pitches linear_texture_pitches.m
//
// Run (with no group named it runs every group, about 400 processes):
//
//   ./linear_texture_pitches [align] [buftex] [devtex] [tiled] [tiledmake] [tiledpriv] [tiledx]
//       [tiledtake] [tiledorder] [tiledmanaged] [tiledlevels] [tiledint] [tiledfmt]
//
// **What it answered** (an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 under macOS 26.7.1,
// 25G241; one run of the first four groups, 283 cases, none timed out, every command buffer
// completed):
//
//   * align: `minimumLinearTextureAlignmentForPixelFormat:` is 256 on both devices for all five
//     formats; `minimumTextureBufferAlignmentForPixelFormat:` is the texel's size on both (A8 1,
//     RG8 2, BGRA8 and RGBA8 4, RGBA16Float 8).
//   * buftex: no row or offset off 256 is taken, in any format, on either device. At rows of 96,
//     128 and 192 bytes, and at offset 64 with a row of 256: with validation off the 5300M answers
//     nil, and the UHD 630 ends the process at the make (SIGABRT in
//     `_mtlValidateStrideTextureParameters`: "Linear texture: bytesPerRow (96) must be aligned to
//     256 bytes", and "Linear texture: offset (...) must be aligned to 256 bytes"); with it on,
//     both end the process at the make ("BytesPerRow of a buffer-backed texture with
//     pixelFormat(MTLPixelFormatA8Unorm) must be aligned to 256 bytes, found bytesPerRow(96)",
//     and "Offset of a buffer-backed texture ... found offset(64)"). So no texture off the
//     alignment was made to read back. At offset 0 with a row of 256, every format is made on
//     both, validation off and on, and its sample and its blit read the buffer's bytes at that row
//     (`match`). These 60 ends are the only cases that did not return.
//   * devtex: every row is taken. On both devices, in every format, at rows of 96, 128, 192 and
//     256 bytes, validation off and on, `replaceRegion:` and the blit return, the blit's command
//     buffer completes, and the sample and the blit read the texels back as laid at that row
//     (`match`, 160 of 160).
//   * tiled, over a Shared buffer: the tiled form makes the texture on both devices, the A8 one at
//     its row of 96 bytes too (storageMode Shared, `buffer` the buffer, `bufferBytesPerRow` as
//     asked, one level). Read 1 holds A (written before the make, so the make and the first use
//     are not told apart). After the CPU's write of B with no call, read 2 still holds A in every
//     texel, sample and blit alike. After `didModifyData`, read 3 holds B in every texel. After a
//     `replaceRegion:` of row 0 with C (which puts C in the buffer's row 0), read 3 holds C in
//     row 0 and B in every other row: the call takes the whole buffer again, the CPU's earlier
//     write included. The UHD 630, whose memory is unified, answers as the 5300M. So a one-level
//     tiled texture is a copy of the buffer's bytes, taken again only after `didModifyData` or
//     `replaceRegion:`, as the consumer's oracle measured for mipmapped ones. The public form over
//     a Shared buffer is not a copy: its read 2 holds B with no call on both devices, as its
//     header says ("Create a 2D texture or texture buffer that shares storage with this buffer").
//   * tiled, over a Managed buffer (the 5300M): the tiled form answers nil for both shapes, so
//     Metal makes no tiled texture over a Managed buffer with the buffer's own (Managed)
//     descriptor. The public form makes a Managed linear texture over it: read 2 holds A
//     (`didModifyRange:`'s header: a CPU write is undefined for the GPU until that call), and each
//     of `didModifyRange:` of the whole buffer, `didModifyData` and `replaceRegion:` of row 0
//     brings B to read 3 (C in row 0 after the last).
//
//
// **What it answered next** (the same two devices and macOS; one run of align, tiled, tiledmake
// and tiledpriv, 83 cases, none timed out, every command buffer completed):
//
//   * tiledmake: the tiled form takes the bytes at the first GPU use, not at the make. With A in
//     the buffer at the make and B written by the CPU before any GPU use, read 1 and read 2 hold B
//     in every texel, sample and blit alike, on both devices, in both shapes, with a Shared and a
//     Managed descriptor (and with the Managed one under validation too). The `didModifyData`
//     control reads B as well. With the tiled group's rows: the texture follows the buffer's bytes
//     until its first GPU use, and is a copy from then on, taken again only after `didModifyData`
//     or `replaceRegion:`.
//   * tiledpriv: the tiled form answers nil over a Private buffer on both devices, in both shapes,
//     with a Private and with a Managed descriptor. The public form over the same buffer is made
//     (storageMode Private) and reads the bytes the blit put there.
//   * Validation states the tiled form's terms: a make with a Shared or Private descriptor ends
//     with "newTiledTextureWithDescriptor:descriptor.storageMode (0x0) must be
//     MTLStorageModeManaged." (0x2 for Private), and one over a Private buffer with "The buffer's
//     storage mode must be MTLResourceStorageModeShared." A Managed descriptor over a Shared
//     buffer passes, and is made with storageMode Shared.
//   * tiled, over a Shared buffer with a Managed descriptor (the shape validation takes): the same
//     reads as with a Shared descriptor, on both devices. Read 2 holds A after the CPU's write of
//     B with no call; `didModifyData` brings B; a `replaceRegion:` of row 0 brings C in row 0
//     and B in every other row. The first run's rows read the same again.
//
// **What tiledx answered** (the same two devices and macOS; one run of align and tiledx, 58
// cases, none timed out, every command buffer completed, no case stopped the run). Every row
// below holds on both devices, in both shapes, sample and blit alike, in every texel:
//
//   * p4: ShaderWrite usage is taken. The blit's G and the kernel's K complete, and the buffer
//     the CPU reads after `waitUntilCompleted` still holds A: a GPU write does not reach the
//     buffer. Read 2 holds G or K. After `didModifyData`, read 3 holds A: the call takes the
//     buffer's bytes over the GPU's write, and the buffer still holds A. Validation on reads the
//     same, with no complaint.
//   * p8: RenderTarget usage is taken. With validation off the render pass completes, the buffer
//     still holds A, a sample and a blit in later command buffers read R, and `didModifyData`
//     brings A back, as p4. With it on, the make passes and the render pass ends the process:
//     "MTLRenderPassAttachmentDescriptor texture at attachment 0 must not be buffer-backed."
//     These four ends are the only cases that did not return.
//   * p2: after the first use, B written with `didModifyData` reads B; D written then with no
//     call still reads B.
//   * p5: `getBytes:` reads the buffer, not the texture's copy: A before the first use, and B
//     after the first use and the CPU's write of B with no call, while the sample and the blit
//     after it still read A.
//   * p7: a blit of G into the buffer before the first use is what the first use takes: the CPU
//     sees G in the buffer, and read 1 holds G.
//   * p9: with no `useResource:`, the kernel's read through the argument buffer completes and
//     reads zero on the 5300M, and bytes that are none of A, B or zero on the UHD 630; with it,
//     B on both. The direct read after either holds B.
//   * p6: the tiled form makes two and three levels. Level 0 holds the buffer's bytes at the
//     asked row from offset 0. Levels 1 and 2 hold no run of the buffer's bytes, and are the 2x2
//     mean of the level above, within 1, in every texel, with no `generateMipmaps` in the probe:
//     Metal makes them from level 0.
//
// So a tiled texture is the GPU's own copy of the buffer from its first use: GPU writes stay in
// the copy, `didModifyData` replaces the copy with the buffer's bytes, and `getBytes:` reads the
// buffer.
//
// **What tiledtake answered** (the same two devices and macOS; one run of align and tiledtake, 34
// cases, none timed out, every command buffer completed, no case stopped the run). Every row
// below holds on both devices, in both shapes, sample and blit alike, in every texel:
//
//   * q3run, q3commit: read 1 holds B. The command buffer is Committed (2) before the signal,
//     and B, written after `commit` returned, is what its first use reads: the bytes are taken
//     when the GPU runs the use, not at the encoding or the commit.
//   * q4dmd: after `didModifyData`, level 0 holds B and levels 1 and 2 the means of B (none the
//     means of A), each within 1 of the mean of the level above.
//   * q4rr: the `replaceRegion:` puts C in the buffer's row 0. Level 0 then holds the buffer as it
//     is (C in row 0, the CPU's B in every other row), and levels 1 and 2 the means of that level
//     0. So both calls take the whole buffer again and make every lower level from it.
//   * q5make: level 0 holds B and levels 1 and 2 the means of B: the lower levels are made at the
//     first use, from the bytes taken then, not at the make.
//   * q2rtfirst: a render pass as the first use completes; the buffer still holds A, and later
//     command buffers read R.
//   * q1priv: with validation off the tiled form makes the texture with a Private descriptor
//     too, as a Shared one (storageMode 0), and read 1 holds A. With it on, the make ends the
//     process: "newTiledTextureWithDescriptor:descriptor.storageMode (0x2) must be
//     MTLStorageModeManaged." These four ends are the only cases that did not return.
//
// **What tiledorder answered** (the same two devices and macOS; a run of align and tiledorder's
// a and b rows, 18 cases, then a run of all its rows, 26 cases, the a and b rows answering the
// same; none timed out, every command buffer completed, no case stopped either run).
// Every row below holds on both devices, in both shapes, sample and blit alike, in every texel:
//
//   * o_a_same: the first use reads A, though a blit of B into the buffer comes before it in the
//     same command buffer; the buffer then holds B, and a later read still A.
//   * o_a_apart: with the blit in its own earlier command buffer, the first use and a later read
//     hold B.
//   * o_b_encfirst, o_b_callfirst: a use encoded before the CPU's write of C and `didModifyData`
//     reads C when committed after them, as one encoded after them does; a later read holds C.
//   * o_c_midwait: the blit of B before the wait has run 200 ms after the commit (the CPU sees
//     B), and the first use, after the wait, reads the CPU's later C; a later read holds C.
//   * o_c_waitfirst: nothing has run 200 ms after the commit (the CPU sees A); the first use reads
//     C, the CPU's write before the signal, not the blit of B between the wait and the use (the
//     buffer holds B after it); a later read holds C.
//
// So the bytes are taken at the head of the stretch of the command buffer that holds the first
// use, after the event wait that opens it and ahead of its own commands, GPU writes included. A
// later read holds the bytes taken then.
//
// **What tiledmanaged answered** (the same two devices and macOS; one run of align and
// tiledmanaged, 18 cases, none timed out, every command buffer completed):
//
//   * Over a Managed buffer the tiled form answers nil on the 5300M, with a Managed and with a
//     Shared descriptor, in both shapes. On the UHD 630 it makes the texture with either
//     descriptor, in both shapes, as a Managed one (storageMode 1, `buffer` the buffer,
//     `bufferBytesPerRow` as asked, one level).
//   * Over a Shared buffer it makes the texture on both devices with either descriptor, as a
//     Shared one (storageMode 0). Where made, the storage mode is the buffer's, not the
//     descriptor's.
//   * Every texture made reads as the tiled group's copy: A at read 1, still A after the CPU's
//     write of B with no call, and B after `didModifyData`, the UHD 630's Managed ones included.
//
// **What tiledlevels answered** (the same two devices and macOS; one run of align and
// tiledlevels, 18 cases, none timed out, every command buffer completed). Every row below holds on
// both devices, in both shapes, in every texel:
//
//   * Read 1 (the first use, B written after the make): every level holds B, the solid contents
//     exactly, and the patterns' lower levels the means of B within 2, each within 1 of the 2x2
//     mean of the level above it. The lower levels are made at the first use, from the bytes
//     taken then.
//   * Read 2 (C written with no call): every level still holds B: no level is made again.
//   * Read 3 (after `didModifyData`): every level holds C (the patterns' lower levels the means
//     of C), each within 1 of the mean of the level above: the call takes level 0 again and
//     makes every lower level from it.
//   * getBytes, after A written with no call: every level of the solid contents is A, none the C
//     the reads hold (`as-read` 0). With the patterns level 0 is A, the buffer's bytes, and the
//     lower levels are no mean of A, B, C or the level above (BGRA8Unorm: no texel; A8Unorm: at
//     most 29 of 192 texels within 2 of A's chain). So `getBytes:` of a level past the first
//     reads the buffer's bytes too, not the level the GPU reads, at a place in the buffer this
//     group does not measure.
//
// **What tiledint answered** (the same two devices and macOS; one run of tiledint, 24 cases, none
// timed out, every command buffer completed). Every texture is made, of the levels asked, as a
// Shared one at the row of 256 bytes (the alignment both devices state for the three formats), and
// every row below holds at two and at three levels, with Metal's validation layer off and on
// alike:
//
//   * Level 0 holds B at read 1 and C at read 2, every texel, on both devices in every format.
//   * RGBA8Uint and R32Uint on the 5300M: every texel of every level past the first is the
//     bottom-right texel of the 2x2 of the level above (`pick-BR`, 48 of 48 at level 1, 12 of 12
//     at level 2), at both reads: the levels are made again at the call's take.
//   * RGBA8Uint and R32Uint on the UHD 630: every texel is the 2x2 mean of the level above with
//     each component rounded half up (`box-round`, 48 of 48 and 12 of 12; rounded down, 3 and 1
//     texels in RGBA8Uint, 27 and 8 in R32Uint), at both reads.
//   * RGB9E5Float on the 5300M: every level past the first is zero at both reads.
//   * RGB9E5Float on the UHD 630: the levels past the first are none of the classes (the largest
//     deviation from the 2x2 mean of a colour 1834.09 and 2954.12 at level 1, 387.38 and 542.50 at
//     level 2, in units of the texel's last mantissa place), nor the level as read 1 read it.
//
// **What tiledfmt answered** (the same two devices and macOS; one run of tiledfmt, 64 cases, none
// timed out). With Metal's validation layer on, every case ends at the make, on both devices, of
// one and of three levels, with either descriptor: "Textures with compressed pixel formats cannot
// be created from a buffer and must be created as a standalone texture." for BC1_RGBA, and the
// same with "depth" for Depth32Float and Depth16Unorm and with "stencil" for Stencil8 (8 cases
// each). With it off:
//
//   * Depth32Float, Depth16Unorm and Stencil8 with a Managed descriptor end in Metal's descriptor
//     check on both devices: "Depth, Stencil, DepthStencil textures cannot be allocated with
//     MTLStorageModeShared or MTLStorageModeManaged on this device."
//   * Every other case is made, a Shared texture, at the row of 256 bytes but for the 5300M's
//     Stencil8 (below).
//   * BC1_RGBA: level 0 holds B at read 1 and C at read 2, every block, on both devices, but for
//     the UHD 630's of three levels, whose level 0 still holds B at read 2. Every level past the
//     first is zero at both reads on both devices.
//   * Depth32Float: level 0 holds B and then C on both devices. Past it, the 5300M's levels are the
//     top-left texel of each 2x2 above (`pick-TL`, 48 of 48 and 12 of 12), the UHD 630's the 2x2
//     mean as a float exactly (`box-round`, 48 of 48 and 12 of 12), at both reads.
//   * Depth16Unorm: on the 5300M every level reads zero at both reads, level 0 included (384 of
//     384). On the UHD 630 level 0 holds B and then C, and each level past it is within 1 of the
//     2x2 mean (96 of 96 and 24 of 24; rounded half up 83 and 21 at read 1).
//   * Stencil8: on the 5300M the texture's `buffer` is nil and its `bufferBytesPerRow` 0, level 0
//     holds B at read 1 and C at read 2 in 33 of 768 texels, and each level past it holds level
//     0's texel at its own place (`corner0`, 192 of 192 and 48 of 48); on the UHD 630 level 0
//     holds B and then C in 8 of 768 and zero in 512, level 1 is none of the classes (184 of 192
//     zero) and level 2 is zero.
//
// On an Apple M3 Max under macOS 27.0.1 (this x86_64 binary under Rosetta) both alignments are 16
// for every format, so every row here is taken, and its buffers do not answer the tiled form.
// Under validation the M3's checks are the ones above; a make that passes them ends in an
// unrecognized selector, as its buffers do not answer the tiled form.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

enum {
    kRows = 8,
    kRowBytes = 96,
    kReadPitch = 256,
    kBufferLength = 16384,
    kChildSeconds = 45,
    kParentSeconds = 1500,
};

/// KindRaw: a tiledint format, whose texels are only read as stored words.
typedef enum { KindA8, KindRG8, KindRGBA8, KindBGRA8, KindRGBA16F, KindRaw } Kind;

typedef struct {
    const char *name;
    MTLPixelFormat format;
    unsigned bpp;
    Kind kind;
} Format;

static const Format kFormats[] = {
    {"A8Unorm", MTLPixelFormatA8Unorm, 1, KindA8},
    {"RG8Unorm", MTLPixelFormatRG8Unorm, 2, KindRG8},
    {"BGRA8Unorm", MTLPixelFormatBGRA8Unorm, 4, KindBGRA8},
    {"RGBA8Unorm", MTLPixelFormatRGBA8Unorm, 4, KindRGBA8},
    {"RGBA16Float", MTLPixelFormatRGBA16Float, 8, KindRGBA16F},
};
static const int kFormatCount = sizeof kFormats / sizeof kFormats[0];

/// tiledint's formats, which no other group takes.
static const Format kIntFormats[] = {
    {"RGBA8Uint", MTLPixelFormatRGBA8Uint, 4, KindRaw},
    {"R32Uint", MTLPixelFormatR32Uint, 4, KindRaw},
    {"RGB9E5Float", MTLPixelFormatRGB9E5Float, 4, KindRaw},
};
static const int kIntFormatCount = sizeof kIntFormats / sizeof kIntFormats[0];

static const char *const kLabels[] = {"5300M", "UHD630"};

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void sample_all(texture2d<float> t [[texture(0)]],\n"
     "                       device float4 *o [[buffer(0)]],\n"
     "                       uint2 g [[thread_position_in_grid]]) {\n"
     "    uint w = t.get_width(), h = t.get_height();\n"
     "    if (g.x >= w || g.y >= h) return;\n"
     "    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);\n"
     "    o[g.y * w + g.x] = t.sample(s, (float2(g) + 0.5f) / float2(w, h), level(0));\n"
     "}\n"
     "kernel void write_all(texture2d<float, access::write> t [[texture(0)]],\n"
     "                      constant float4 *v [[buffer(0)]],\n"
     "                      uint2 g [[thread_position_in_grid]]) {\n"
     "    uint w = t.get_width(), h = t.get_height();\n"
     "    if (g.x >= w || g.y >= h) return;\n"
     "    t.write(v[g.y * w + g.x], g);\n"
     "}\n"
     "struct Held { texture2d<float> t [[id(0)]]; };\n"
     "kernel void sample_held(constant Held &held [[buffer(1)]],\n"
     "                        device float4 *o [[buffer(0)]],\n"
     "                        uint2 g [[thread_position_in_grid]]) {\n"
     "    texture2d<float> t = held.t;\n"
     "    uint w = t.get_width(), h = t.get_height();\n"
     "    if (g.x >= w || g.y >= h) return;\n"
     "    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);\n"
     "    o[g.y * w + g.x] = t.sample(s, (float2(g) + 0.5f) / float2(w, h), level(0));\n"
     "}\n"
     "struct Out { float4 p [[position]]; };\n"
     "vertex Out full_tri(uint vid [[vertex_id]]) {\n"
     "    float2 xy = float2((vid << 1) & 2, vid & 2);\n"
     "    Out o; o.p = float4(xy * 2.0f - 1.0f, 0.0f, 1.0f); return o;\n"
     "}\n"
     "fragment float4 paint(Out in [[stage_in]], constant float4 *v [[buffer(0)]],\n"
     "                      constant uint &w [[buffer(1)]]) {\n"
     "    uint2 g = uint2(in.p.xy);\n"
     "    return v[g.y * w + g.x];\n"
     "}\n";

static const Format *format_named(const char *name) {
    for (int i = 0; i < kFormatCount; i++) {
        if (!strcmp(kFormats[i].name, name)) {
            return &kFormats[i];
        }
    }
    for (int i = 0; i < kIntFormatCount; i++) {
        if (!strcmp(kIntFormats[i].name, name)) {
            return &kIntFormats[i];
        }
    }
    return NULL;
}

static uint32_t mix(uint32_t i) {
    i ^= i >> 16;
    i *= 0x7feb352du;
    i ^= i >> 15;
    i *= 0x846ca68bu;
    i ^= i >> 16;
    return i;
}

/// The byte at buffer offset `i` of pattern `tag`: 0 is the plain pattern, unique enough to its
/// offset that a read at another row or offset shows; 1 to 7 are A, B, C, D and the GPU's writes
/// G (a blit), K (a kernel) and R (a render pass), whose tag no other pattern's byte (or half's
/// exponent) shares. RGBA16Float's halves are all finite and normal.
static uint8_t pattern_byte(const Format *f, uint32_t i, unsigned tag) {
    if (f->kind == KindRGBA16F) {
        uint32_t h = mix(i / 2 + tag * 0x100000u);
        uint32_t exponent = tag ? 15 + 2 * tag + ((h >> 10) & 1) : 15 + ((h >> 10) & 7);
        uint16_t word = (uint16_t)((exponent << 10) | (h & 0x3ff));
        return (i & 1) ? (uint8_t)(word >> 8) : (uint8_t)word;
    }
    uint32_t h = mix(i);
    return tag ? (uint8_t)((tag << 5) | (h & 0x1f)) : (uint8_t)h;
}

static void fill(const Format *f, uint8_t *bytes, uint32_t length, unsigned tag) {
    for (uint32_t i = 0; i < length; i++) {
        bytes[i] = pattern_byte(f, i, tag);
    }
}

static int unorm8(float v) {
    float s = v * 255.0f;
    long r = lroundf(s);
    if (fabsf(s - (float)r) > 0.01f || r < 0 || r > 255) {
        return -1;
    }
    return (int)r;
}

/// The half whose value `v` is, where it is a normal half exactly; -1 otherwise.
static int half_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    uint32_t sign = u >> 31, e = (u >> 23) & 0xff, m = u & 0x7fffff;
    if (e < 113 || e > 142 || (m & 0x1fff)) {
        return -1;
    }
    return (int)((sign << 15) | ((e - 112) << 10) | (m >> 13));
}

/// A sampled texel as the bytes it was read from (-1 for a component that is no byte).
static void sampled_bytes(const Format *f, const float *c, int *out) {
    switch (f->kind) {
    case KindA8:
        out[0] = unorm8(c[3]);
        break;
    case KindRG8:
        out[0] = unorm8(c[0]);
        out[1] = unorm8(c[1]);
        break;
    case KindRGBA8:
        for (int k = 0; k < 4; k++) {
            out[k] = unorm8(c[k]);
        }
        break;
    case KindBGRA8:
        out[0] = unorm8(c[2]);
        out[1] = unorm8(c[1]);
        out[2] = unorm8(c[0]);
        out[3] = unorm8(c[3]);
        break;
    case KindRGBA16F:
        for (int k = 0; k < 4; k++) {
            int h = half_bits(c[k]);
            out[2 * k] = h < 0 ? -1 : (h & 0xff);
            out[2 * k + 1] = h < 0 ? -1 : (h >> 8);
        }
        break;
    case KindRaw:
        break;
    }
}

/// What one read gave: each texel's bytes, -1 where a component was no byte.
typedef struct {
    int ok;
    long cb_error;
    int bytes[kRowBytes * kRows];
} Read;

static uint32_t width_of(const Format *f) { return kRowBytes / f->bpp; }

static int texel_is(const Format *f, const Read *r, uint32_t x, uint32_t y, uint32_t off,
                    uint32_t pitch, unsigned tag) {
    const int *got = &r->bytes[(y * width_of(f) + x) * f->bpp];
    for (unsigned b = 0; b < f->bpp; b++) {
        if (got[b] != pattern_byte(f, off + y * pitch + x * f->bpp + b, tag)) {
            return 0;
        }
    }
    return 1;
}

static uint32_t texels_at(const Format *f, const Read *r, uint32_t off, uint32_t pitch,
                          unsigned tag) {
    uint32_t n = 0;
    for (uint32_t y = 0; y < kRows; y++) {
        for (uint32_t x = 0; x < width_of(f); x++) {
            n += (uint32_t)texel_is(f, r, x, y, off, pitch, tag);
        }
    }
    return n;
}

/// `match`, `as(pitch=Q,off=O)` or `none(k/N)` for a read of the plain pattern.
static void describe(const Format *f, const Read *r, uint32_t off, uint32_t pitch,
                     uint32_t aligned, char *out, size_t length) {
    if (!r->ok) {
        snprintf(out, length, "cb-error(%ld)", r->cb_error);
        return;
    }
    uint32_t all = width_of(f) * kRows;
    uint32_t at = texels_at(f, r, off, pitch, 0);
    if (at == all) {
        snprintf(out, length, "match");
        return;
    }
    const uint32_t pitches[] = {pitch, kRowBytes, 128, 192, 256, 384, 512, aligned};
    const uint32_t offs[] = {off, 0, 64, 128, 256};
    for (unsigned o = 0; o < sizeof offs / sizeof offs[0]; o++) {
        for (unsigned p = 0; p < sizeof pitches / sizeof pitches[0]; p++) {
            if (texels_at(f, r, offs[o], pitches[p], 0) == all) {
                snprintf(out, length, "as(pitch=%u,off=%u)", pitches[p], offs[o]);
                return;
            }
        }
    }
    snprintf(out, length, "none(%u/%u)", at, all);
}

static const char *const kTagNames[] = {"other", "A", "B", "C", "D", "G", "K", "R", "zero",
                                         "unwritten"};
enum { TagA = 1, TagB, TagC, TagD, TagG, TagK, TagR, TagZero, TagUnwritten };

/// The texels of a read by pattern, `A=n B=n ...` (only those that occur): A to R, `zero` (every
/// byte 0), `unwritten` (a sample the kernel never stored) and `other`.
static void tally(const Format *f, const Read *r, uint32_t off, uint32_t pitch, char *out,
                  size_t length) {
    if (!r->ok) {
        snprintf(out, length, "cb-error(%ld)", r->cb_error);
        return;
    }
    uint32_t counts[10] = {0};
    for (uint32_t y = 0; y < kRows; y++) {
        for (uint32_t x = 0; x < width_of(f); x++) {
            const int *got = &r->bytes[(y * width_of(f) + x) * f->bpp];
            int zero = 1, unwritten = 0;
            for (unsigned b = 0; b < f->bpp; b++) {
                zero &= got[b] == 0;
                unwritten |= got[b] == -2;
            }
            unsigned which = unwritten ? TagUnwritten : zero ? TagZero : 0;
            for (unsigned tag = TagA; tag <= TagR && !which; tag++) {
                which = texel_is(f, r, x, y, off, pitch, tag) ? tag : 0;
            }
            counts[which]++;
        }
    }
    size_t n = 0;
    out[0] = 0;
    for (unsigned i = 1; i <= 10; i++) {
        unsigned k = i % 10;
        if (counts[k] && n < length) {
            n += (size_t)snprintf(out + n, length - n, "%s%s=%u", n ? " " : "", kTagNames[k],
                                  counts[k]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// A child: one case.

static void step(const char *name) {
    printf("STEP %s\n", name);
    fflush(stdout);
}

static void on_fatal(int sig) {
    char line[] = "SIGNAL 00\n";
    line[7] = (char)('0' + (sig / 10) % 10);
    line[8] = (char)('0' + sig % 10);
    write(2, line, sizeof line - 1);
    _exit(128 + sig);
}

/// A child ends on Metal's assert by an exit of its own, so no crash report is written.
static void catch_fatal_signals(void) {
    const int sigs[] = {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE, SIGSYS};
    for (unsigned i = 0; i < sizeof sigs / sizeof sigs[0]; i++) {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_handler = on_fatal;
        sigaction(sigs[i], &sa, NULL);
    }
}

static id<MTLDevice> pick(const char *label) {
    for (id<MTLDevice> d in MTLCopyAllDevices()) {
        if (!strcmp(label, "5300M") && !d.lowPower && !d.removable) {
            return d;
        }
        if (!strcmp(label, "UHD630") && d.lowPower) {
            return d;
        }
    }
    return nil;
}

static const char *layer_of(id<MTLDevice> d) {
    return [NSStringFromClass([d class]) hasPrefix:@"MTLDebug"] ? "on" : "off";
}

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> sampler;
} Gpu;

static int gpu_open(const char *label, Gpu *g) {
    g->device = pick(label);
    if (!g->device) {
        printf("NODEVICE %s\n", label);
        return 0;
    }
    g->queue = [g->device newCommandQueue];
    step("compile");
    NSError *error = nil;
    g->library = [g->device newLibraryWithSource:kSource options:nil error:&error];
    id<MTLFunction> fn = [g->library newFunctionWithName:@"sample_all"];
    g->sampler = fn ? [g->device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!g->sampler) {
        printf("NOPIPELINE\n");
        return 0;
    }
    return 1;
}

static int finish(id<MTLCommandBuffer> cb, Read *r) {
    [cb commit];
    [cb waitUntilCompleted];
    r->ok = cb.status == MTLCommandBufferStatusCompleted;
    r->cb_error = cb.error ? (long)cb.error.code : 0;
    return r->ok;
}

/// Samples as bytes; a texel whose four floats are still the 0xff fill was never stored (-2).
static void decode_sampled(const Format *f, const float *c, uint32_t texels, Read *r) {
    for (uint32_t i = 0; i < texels; i++) {
        uint32_t bits[4];
        memcpy(bits, &c[4 * i], sizeof bits);
        if (bits[0] == 0xffffffffu && bits[1] == 0xffffffffu && bits[2] == 0xffffffffu &&
            bits[3] == 0xffffffffu) {
            for (unsigned b = 0; b < f->bpp; b++) {
                r->bytes[i * f->bpp + b] = -2;
            }
            continue;
        }
        sampled_bytes(f, &c[4 * i], &r->bytes[i * f->bpp]);
    }
}

/// A kernel's `sample()` of every texel.
static void read_sampled(Gpu *g, const Format *f, id<MTLTexture> t, Read *r) {
    uint32_t w = width_of(f);
    id<MTLBuffer> out = [g->device newBufferWithLength:w * kRows * 16
                                               options:MTLResourceStorageModeShared];
    memset(out.contents, 0xff, w * kRows * 16);
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:g->sampler];
    [ce setTexture:t atIndex:0];
    [ce setBuffer:out offset:0 atIndex:0];
    [ce dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (kRows + 7) / 8, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding];
    if (!finish(cb, r)) {
        return;
    }
    decode_sampled(f, out.contents, w * kRows, r);
}

/// A blit of every texel into a buffer at a row of 256 bytes.
static void read_blitted(Gpu *g, const Format *f, id<MTLTexture> t, Read *r) {
    uint32_t w = width_of(f);
    id<MTLBuffer> out = [g->device newBufferWithLength:kReadPitch * kRows
                                               options:MTLResourceStorageModeShared];
    memset(out.contents, 0xee, kReadPitch * kRows);
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromTexture:t
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(w, kRows, 1)
                    toBuffer:out
           destinationOffset:0
      destinationBytesPerRow:kReadPitch
    destinationBytesPerImage:kReadPitch * kRows];
    [be endEncoding];
    if (!finish(cb, r)) {
        return;
    }
    const uint8_t *b = out.contents;
    for (uint32_t y = 0; y < kRows; y++) {
        for (uint32_t i = 0; i < w * f->bpp; i++) {
            r->bytes[y * w * f->bpp + i] = b[y * kReadPitch + i];
        }
    }
}

static MTLTextureDescriptor *descriptor(const Format *f, MTLStorageMode mode) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f->format
                                                                                  width:width_of(f)
                                                                                 height:kRows
                                                                              mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = mode;
    return d;
}

static MTLStorageMode storage_named(const char *name) {
    return !strcmp(name, "managed")   ? MTLStorageModeManaged
           : !strcmp(name, "private") ? MTLStorageModePrivate
                                      : MTLStorageModeShared;
}

static int child_align(const char *label) {
    id<MTLDevice> d = pick(label);
    if (!d) {
        printf("NODEVICE %s\n", label);
        return 1;
    }
    for (int i = 0; i < kFormatCount; i++) {
        step(kFormats[i].name);
        NSUInteger linear = [d minimumLinearTextureAlignmentForPixelFormat:kFormats[i].format];
        NSUInteger texbuf = [d minimumTextureBufferAlignmentForPixelFormat:kFormats[i].format];
        printf("ALIGN dev=%s fmt=%s linear=%lu texbuf=%lu\n", label, kFormats[i].name,
               (unsigned long)linear, (unsigned long)texbuf);
    }
    return 0;
}

static int child_buftex(const char *label, const Format *f, uint32_t off, uint32_t pitch) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    uint32_t aligned = (uint32_t)[g.device minimumLinearTextureAlignmentForPixelFormat:f->format];
    uint32_t control = (kRowBytes + aligned - 1) / aligned * aligned;
    id<MTLBuffer> buffer = [g.device newBufferWithLength:kBufferLength
                                                 options:MTLResourceStorageModeShared];
    fill(f, buffer.contents, kBufferLength, 0);
    printf("BUFTEX dev=%s layer=%s fmt=%s w=%u h=%u off=%u pitch=%u align=%u off_aligned=%s "
           "pitch_aligned=%s\n",
           label, layer_of(g.device), f->name, width_of(f), kRows, off, pitch, aligned,
           off % aligned ? "no" : "yes", pitch % aligned ? "no" : "yes");
    step("make");
    id<MTLTexture> t = [buffer newTextureWithDescriptor:descriptor(f, MTLStorageModeShared)
                                                 offset:off
                                            bytesPerRow:pitch];
    if (!t) {
        printf("RESULT made=nil\n");
        return 0;
    }
    step("read");
    Read sampled, blitted;
    char s[64], b[64];
    read_sampled(&g, f, t, &sampled);
    read_blitted(&g, f, t, &blitted);
    describe(f, &sampled, off, pitch, control, s, sizeof s);
    describe(f, &blitted, off, pitch, control, b, sizeof b);
    printf("RESULT made=yes buffer=%s bufferBytesPerRow=%lu sample=%s blit=%s\n",
           t.buffer ? "yes" : "no", (unsigned long)t.bufferBytesPerRow, s, b);
    return 0;
}

static int child_devtex(const char *label, const Format *f, uint32_t pitch, const char *how) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    uint32_t aligned = (uint32_t)[g.device minimumLinearTextureAlignmentForPixelFormat:f->format];
    uint32_t control = (kRowBytes + aligned - 1) / aligned * aligned;
    int replace = !strcmp(how, "replace");
    MTLStorageMode mode = replace ? MTLStorageModeManaged : MTLStorageModePrivate;
    printf("DEVTEX dev=%s layer=%s fmt=%s w=%u h=%u fill=%s storage=%s pitch=%u align=%u "
           "pitch_aligned=%s\n",
           label, layer_of(g.device), f->name, width_of(f), kRows, how,
           replace ? "managed" : "private", pitch, aligned, pitch % aligned ? "no" : "yes");
    step("make");
    id<MTLTexture> t = [g.device newTextureWithDescriptor:descriptor(f, mode)];
    if (!t) {
        printf("RESULT made=nil\n");
        return 0;
    }
    uint8_t *bytes = malloc(kBufferLength);
    fill(f, bytes, kBufferLength, 0);
    Read filled = {0};
    if (replace) {
        step("replaceRegion");
        [t replaceRegion:MTLRegionMake2D(0, 0, width_of(f), kRows)
             mipmapLevel:0
               withBytes:bytes
             bytesPerRow:pitch];
        filled.ok = 1;
    } else {
        id<MTLBuffer> source = [g.device newBufferWithBytes:bytes
                                                     length:kBufferLength
                                                    options:MTLResourceStorageModeShared];
        step("blit-in");
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be copyFromBuffer:source
                   sourceOffset:0
              sourceBytesPerRow:pitch
            sourceBytesPerImage:pitch * kRows
                     sourceSize:MTLSizeMake(width_of(f), kRows, 1)
                      toTexture:t
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        [be endEncoding];
        finish(cb, &filled);
    }
    free(bytes);
    step("read");
    Read sampled, blitted;
    char s[64], b[64];
    read_sampled(&g, f, t, &sampled);
    read_blitted(&g, f, t, &blitted);
    describe(f, &sampled, 0, pitch, control, s, sizeof s);
    describe(f, &blitted, 0, pitch, control, b, sizeof b);
    printf("RESULT fill_cb=%s sample=%s blit=%s\n", filled.ok ? "ok" : "error", s, b);
    return 0;
}

static void tiled_read(Gpu *g, const Format *f, id<MTLTexture> t, uint32_t pitch, int n) {
    char line[16];
    snprintf(line, sizeof line, "read%d", n);
    step(line);
    Read sampled, blitted;
    char s[80], b[80];
    read_sampled(g, f, t, &sampled);
    read_blitted(g, f, t, &blitted);
    tally(f, &sampled, 0, pitch, s, sizeof s);
    tally(f, &blitted, 0, pitch, b, sizeof b);
    printf("READ %d sample: %s | blit: %s\n", n, s, b);
}

static int child_tiled(const char *label, const char *storage, const char *desc, const char *form,
                       const Format *f, uint32_t pitch, const char *call) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    int managed = !strcmp(storage, "managed");
    MTLResourceOptions options =
        managed ? MTLResourceStorageModeManaged : MTLResourceStorageModeShared;
    id<MTLBuffer> buffer = [g.device newBufferWithLength:kBufferLength options:options];
    fill(f, buffer.contents, kBufferLength, 1);
    if (managed) {
        [buffer didModifyRange:NSMakeRange(0, kBufferLength)];
    }
    printf("TILED dev=%s layer=%s storage=%s desc=%s form=%s fmt=%s w=%u h=%u pitch=%u "
           "call=%s\n",
           label, layer_of(g.device), storage, desc, form, f->name, width_of(f), kRows, pitch,
           call);
    MTLTextureDescriptor *d = descriptor(f, storage_named(desc));
    id<MTLTexture> t = nil;
    step("make");
    if (!strcmp(form, "tiled")) {
        SEL sel = NSSelectorFromString(@"newTiledTextureWithDescriptor:offset:bytesPerRow:");
        if (![buffer respondsToSelector:sel]) {
            printf("RESULT tiled_form=not-answered\n");
            return 0;
        }
        typedef id __attribute__((ns_returns_retained)) (*NewTiled)(id, SEL, id, NSUInteger,
                                                                    NSUInteger);
        t = ((NewTiled)objc_msgSend)(buffer, sel, d, 0, pitch);
    } else {
        t = [buffer newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
    }
    if (!t) {
        printf("RESULT made=nil\n");
        return 0;
    }
    printf("MADE storageMode=%lu buffer=%s bufferBytesPerRow=%lu levels=%lu\n",
           (unsigned long)t.storageMode, t.buffer ? "yes" : "no",
           (unsigned long)t.bufferBytesPerRow, (unsigned long)t.mipmapLevelCount);
    tiled_read(&g, f, t, pitch, 1);
    step("cpu-write-B");
    fill(f, buffer.contents, kBufferLength, 2);
    tiled_read(&g, f, t, pitch, 2);
    step(call);
    if (!strcmp(call, "modrange")) {
        [buffer didModifyRange:NSMakeRange(0, kBufferLength)];
        printf("CALL didModifyRange: whole buffer\n");
    } else if (!strcmp(call, "moddata")) {
        SEL sel = NSSelectorFromString(@"didModifyData");
        if (![t respondsToSelector:sel]) {
            printf("CALL didModifyData not-answered\n");
        } else {
            ((void (*)(id, SEL))objc_msgSend)(t, sel);
            printf("CALL didModifyData\n");
        }
    } else {
        uint32_t row = width_of(f) * f->bpp;
        uint8_t c[kRowBytes];
        for (uint32_t i = 0; i < row; i++) {
            c[i] = pattern_byte(f, i, 3);
        }
        [t replaceRegion:MTLRegionMake2D(0, 0, width_of(f), 1)
             mipmapLevel:0
               withBytes:c
             bytesPerRow:pitch];
        const uint8_t *now = buffer.contents;
        uint32_t counts[4] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < row; i++) {
            unsigned which = 0;
            for (unsigned tag = 1; tag <= 3 && !which; tag++) {
                which = now[i] == pattern_byte(f, i, tag) ? tag : 0;
            }
            counts[which]++;
        }
        printf("CALL replaceRegion row 0; the buffer's row 0 bytes now A=%u B=%u C=%u other=%u\n",
               counts[1], counts[2], counts[3], counts[0]);
    }
    tiled_read(&g, f, t, pitch, 3);
    return 0;
}

/// The tiled form's make against its first use: bytes A, the make, bytes B written with no GPU use
/// between and no call (or `didModifyData`, the control), then two reads.
static int child_tiledmake(const char *label, const char *desc, const Format *f, uint32_t pitch,
                           const char *call) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    id<MTLBuffer> buffer = [g.device newBufferWithLength:kBufferLength
                                                 options:MTLResourceStorageModeShared];
    fill(f, buffer.contents, kBufferLength, 1);
    printf("TILEDMAKE dev=%s layer=%s storage=shared desc=%s fmt=%s w=%u h=%u pitch=%u call=%s\n",
           label, layer_of(g.device), desc, f->name, width_of(f), kRows, pitch, call);
    SEL sel = NSSelectorFromString(@"newTiledTextureWithDescriptor:offset:bytesPerRow:");
    if (![buffer respondsToSelector:sel]) {
        printf("RESULT tiled_form=not-answered\n");
        return 0;
    }
    step("make");
    typedef id __attribute__((ns_returns_retained)) (*NewTiled)(id, SEL, id, NSUInteger,
                                                                NSUInteger);
    id<MTLTexture> t =
        ((NewTiled)objc_msgSend)(buffer, sel, descriptor(f, storage_named(desc)), 0, pitch);
    if (!t) {
        printf("RESULT made=nil\n");
        return 0;
    }
    printf("MADE storageMode=%lu buffer=%s bufferBytesPerRow=%lu levels=%lu\n",
           (unsigned long)t.storageMode, t.buffer ? "yes" : "no",
           (unsigned long)t.bufferBytesPerRow, (unsigned long)t.mipmapLevelCount);
    step("cpu-write-B");
    fill(f, buffer.contents, kBufferLength, 2);
    if (!strcmp(call, "moddata")) {
        step("moddata");
        SEL modified = NSSelectorFromString(@"didModifyData");
        if ([t respondsToSelector:modified]) {
            ((void (*)(id, SEL))objc_msgSend)(t, modified);
            printf("CALL didModifyData\n");
        } else {
            printf("CALL didModifyData not-answered\n");
        }
    }
    tiled_read(&g, f, t, pitch, 1);
    tiled_read(&g, f, t, pitch, 2);
    return 0;
}

/// A texture over a Private buffer, by the tiled form or the public one: the buffer filled with
/// bytes A by a blit from a Shared one, then the make and, where it is made, a read.
static int child_tiledpriv(const char *label, const char *form, const char *desc, const Format *f,
                           uint32_t pitch) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    id<MTLBuffer> buffer = [g.device newBufferWithLength:kBufferLength
                                                 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> staging = [g.device newBufferWithLength:kBufferLength
                                                  options:MTLResourceStorageModeShared];
    fill(f, staging.contents, kBufferLength, 1);
    printf("TILEDPRIV dev=%s layer=%s storage=private desc=%s form=%s fmt=%s w=%u h=%u pitch=%u\n",
           label, layer_of(g.device), desc, form, f->name, width_of(f), kRows, pitch);
    step("blit-fill");
    Read filled = {0};
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:staging
             sourceOffset:0
                 toBuffer:buffer
        destinationOffset:0
                     size:kBufferLength];
    [be endEncoding];
    finish(cb, &filled);
    printf("FILL cb=%s\n", filled.ok ? "ok" : "error");
    MTLTextureDescriptor *d = descriptor(f, storage_named(desc));
    id<MTLTexture> t = nil;
    step("make");
    if (!strcmp(form, "tiled")) {
        SEL sel = NSSelectorFromString(@"newTiledTextureWithDescriptor:offset:bytesPerRow:");
        if (![buffer respondsToSelector:sel]) {
            printf("RESULT tiled_form=not-answered\n");
            return 0;
        }
        typedef id __attribute__((ns_returns_retained)) (*NewTiled)(id, SEL, id, NSUInteger,
                                                                    NSUInteger);
        t = ((NewTiled)objc_msgSend)(buffer, sel, d, 0, pitch);
    } else {
        t = [buffer newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
    }
    if (!t) {
        printf("RESULT made=nil\n");
        return 0;
    }
    printf("MADE storageMode=%lu buffer=%s bufferBytesPerRow=%lu levels=%lu\n",
           (unsigned long)t.storageMode, t.buffer ? "yes" : "no",
           (unsigned long)t.bufferBytesPerRow, (unsigned long)t.mipmapLevelCount);
    tiled_read(&g, f, t, pitch, 1);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// tiledx: the tiled form's valid shape (a Shared buffer, a Managed descriptor) under GPU writes,
// CPU reads, writes after didModifyData, a blit into the buffer, an argument buffer and levels.

/// The texels of a byte image laid at `pitch` (the buffer as the CPU sees it, or getBytes).
static void read_bytes(const Format *f, const uint8_t *base, uint32_t pitch, Read *r) {
    r->ok = 1;
    r->cb_error = 0;
    uint32_t row = width_of(f) * f->bpp;
    for (uint32_t y = 0; y < kRows; y++) {
        for (uint32_t i = 0; i < row; i++) {
            r->bytes[y * row + i] = base[y * pitch + i];
        }
    }
}

/// The colour whose store writes a texel's bytes (the inverse of sampled_bytes; 8-bit formats).
static void texel_color(const Format *f, const uint8_t *b, float *c) {
    c[0] = c[1] = c[2] = 0.0f;
    c[3] = 1.0f;
    switch (f->kind) {
    case KindA8:
        c[3] = b[0] / 255.0f;
        break;
    case KindRG8:
        c[0] = b[0] / 255.0f;
        c[1] = b[1] / 255.0f;
        break;
    case KindRGBA8:
        for (int k = 0; k < 4; k++) {
            c[k] = b[k] / 255.0f;
        }
        break;
    case KindBGRA8:
        c[0] = b[2] / 255.0f;
        c[1] = b[1] / 255.0f;
        c[2] = b[0] / 255.0f;
        c[3] = b[3] / 255.0f;
        break;
    case KindRGBA16F:
    case KindRaw:
        break;
    }
}

/// The colours of pattern `tag` at each texel of a texture laid over a buffer at `pitch`.
static id<MTLBuffer> pattern_colors(Gpu *g, const Format *f, uint32_t pitch, unsigned tag) {
    uint32_t w = width_of(f);
    id<MTLBuffer> v = [g->device newBufferWithLength:w * kRows * 16
                                             options:MTLResourceStorageModeShared];
    float *c = v.contents;
    for (uint32_t y = 0; y < kRows; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint8_t b[8];
            for (unsigned k = 0; k < f->bpp; k++) {
                b[k] = pattern_byte(f, y * pitch + x * f->bpp + k, tag);
            }
            texel_color(f, b, &c[4 * (y * w + x)]);
        }
    }
    return v;
}

/// The tiled form's make over `buffer` of `d` at offset 0, rows `pitch` apart: the texture, or
/// nil (a RESULT line says which, and whether the buffer answers the selector at all).
static id<MTLTexture> make_tiled_from(id<MTLBuffer> buffer, MTLTextureDescriptor *d,
                                      uint32_t pitch) {
    MTLTextureUsage usage = d.usage;
    NSUInteger levels = d.mipmapLevelCount;
    SEL sel = NSSelectorFromString(@"newTiledTextureWithDescriptor:offset:bytesPerRow:");
    if (![buffer respondsToSelector:sel]) {
        printf("RESULT tiled_form=not-answered\n");
        return nil;
    }
    step("make");
    typedef id __attribute__((ns_returns_retained)) (*NewTiled)(id, SEL, id, NSUInteger,
                                                                NSUInteger);
    id<MTLTexture> t = ((NewTiled)objc_msgSend)(buffer, sel, d, 0, pitch);
    if (!t) {
        printf("RESULT made=nil usage=%lu levels=%lu\n", (unsigned long)usage,
               (unsigned long)levels);
        return nil;
    }
    printf("MADE storageMode=%lu usage=%lu buffer=%s bufferBytesPerRow=%lu levels=%lu\n",
           (unsigned long)t.storageMode, (unsigned long)t.usage, t.buffer ? "yes" : "no",
           (unsigned long)t.bufferBytesPerRow, (unsigned long)t.mipmapLevelCount);
    return t;
}

static id<MTLTexture> make_tiled(id<MTLBuffer> buffer, const Format *f, uint32_t pitch,
                                 MTLTextureUsage usage, NSUInteger levels, MTLStorageMode mode) {
    MTLTextureDescriptor *d = descriptor(f, mode);
    d.usage = usage;
    d.mipmapLevelCount = levels;
    return make_tiled_from(buffer, d, pitch);
}

static void read_both(Gpu *g, const Format *f, id<MTLTexture> t, uint32_t pitch,
                      const char *name) {
    step(name);
    Read sampled, blitted;
    char s[160], b[160];
    read_sampled(g, f, t, &sampled);
    read_blitted(g, f, t, &blitted);
    tally(f, &sampled, 0, pitch, s, sizeof s);
    tally(f, &blitted, 0, pitch, b, sizeof b);
    printf("READ %s sample: %s | blit: %s\n", name, s, b);
}

static void show_bytes(const char *what, const Format *f, const uint8_t *base, uint32_t pitch) {
    Read r;
    char s[160];
    read_bytes(f, base, pitch, &r);
    tally(f, &r, 0, pitch, s, sizeof s);
    printf("%s %s\n", what, s);
}

static void did_modify_data(id<MTLTexture> t) {
    SEL sel = NSSelectorFromString(@"didModifyData");
    if (![t respondsToSelector:sel]) {
        printf("CALL didModifyData not-answered\n");
        return;
    }
    ((void (*)(id, SEL))objc_msgSend)(t, sel);
    printf("CALL didModifyData\n");
}

/// A GPU write of the whole texture: G by a blit from a buffer, K by a kernel's write(), or R
/// by a render pass that clears it and draws one triangle over it, a texel's colour each.
static void gpu_write(Gpu *g, const Format *f, id<MTLTexture> t, uint32_t pitch,
                      const char *how) {
    step(how);
    uint32_t w = width_of(f);
    Read done = {0};
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    if (!strcmp(how, "blit")) {
        id<MTLBuffer> source = [g->device newBufferWithLength:kBufferLength
                                                      options:MTLResourceStorageModeShared];
        fill(f, source.contents, kBufferLength, TagG);
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be copyFromBuffer:source
                   sourceOffset:0
              sourceBytesPerRow:pitch
            sourceBytesPerImage:pitch * kRows
                     sourceSize:MTLSizeMake(w, kRows, 1)
                      toTexture:t
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        [be endEncoding];
    } else if (!strcmp(how, "kernel")) {
        NSError *error = nil;
        id<MTLFunction> fn = [g->library newFunctionWithName:@"write_all"];
        id<MTLComputePipelineState> ps = [g->device newComputePipelineStateWithFunction:fn
                                                                                  error:&error];
        if (!ps) {
            printf("WRITE kernel pipeline=nil\n");
            return;
        }
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:ps];
        [ce setTexture:t atIndex:0];
        [ce setBuffer:pattern_colors(g, f, pitch, TagK) offset:0 atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (kRows + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    } else {
        MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
        rp.vertexFunction = [g->library newFunctionWithName:@"full_tri"];
        rp.fragmentFunction = [g->library newFunctionWithName:@"paint"];
        rp.colorAttachments[0].pixelFormat = f->format;
        NSError *error = nil;
        id<MTLRenderPipelineState> ps = [g->device newRenderPipelineStateWithDescriptor:rp
                                                                                  error:&error];
        if (!ps) {
            printf("WRITE render pipeline=nil error=%ld\n", (long)error.code);
            return;
        }
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = t;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass];
        [re setRenderPipelineState:ps];
        [re setFragmentBuffer:pattern_colors(g, f, pitch, TagR) offset:0 atIndex:0];
        [re setFragmentBytes:&w length:sizeof w atIndex:1];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re endEncoding];
    }
    finish(cb, &done);
    printf("WRITE %s cb=%s\n", how, done.ok ? "ok" : "error");
}

/// A kernel's sample() of a texture reached only through an argument buffer, with or without
/// useResource:.
static void read_held(Gpu *g, const Format *f, id<MTLTexture> t, uint32_t pitch, int used) {
    step(used ? "held-used" : "held-bare");
    NSError *error = nil;
    id<MTLFunction> fn = [g->library newFunctionWithName:@"sample_held"];
    id<MTLComputePipelineState> ps = [g->device newComputePipelineStateWithFunction:fn
                                                                              error:&error];
    if (!ps) {
        printf("READ held pipeline=nil\n");
        return;
    }
    id<MTLArgumentEncoder> encoder = [fn newArgumentEncoderWithBufferIndex:1];
    id<MTLBuffer> args = [g->device newBufferWithLength:encoder.encodedLength
                                                options:MTLResourceStorageModeShared];
    [encoder setArgumentBuffer:args offset:0];
    [encoder setTexture:t atIndex:0];
    uint32_t w = width_of(f);
    id<MTLBuffer> out = [g->device newBufferWithLength:w * kRows * 16
                                               options:MTLResourceStorageModeShared];
    memset(out.contents, 0xff, w * kRows * 16);
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    [ce setBuffer:out offset:0 atIndex:0];
    [ce setBuffer:args offset:0 atIndex:1];
    if (used) {
        [ce useResource:t usage:MTLResourceUsageRead];
    }
    [ce dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (kRows + 7) / 8, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding];
    Read r = {0};
    if (finish(cb, &r)) {
        decode_sampled(f, out.contents, w * kRows, &r);
    }
    char s[160];
    tally(f, &r, 0, pitch, s, sizeof s);
    printf("READ held-%s sample: %s\n", used ? "used" : "bare", s);
}

/// Each level by a blit: the buffer's bytes (pattern A) it matches best, by start and row, and
/// how many texels are within 1 of the 2x2 mean of the level above it.
static void read_levels(Gpu *g, const Format *f, id<MTLTexture> t, uint32_t pitch) {
    uint32_t bpp = f->bpp, w0 = width_of(f);
    static uint8_t level[4][kReadPitch * kRows];
    uint32_t ws[4], hs[4], starts_pitch = 0, starts_tight = 0, starts_half = 0;
    for (NSUInteger l = 0; l < t.mipmapLevelCount && l < 4; l++) {
        uint32_t w = w0 >> l ? w0 >> l : 1, h = kRows >> l ? kRows >> l : 1;
        ws[l] = w;
        hs[l] = h;
        char name[16];
        snprintf(name, sizeof name, "level%lu", (unsigned long)l);
        step(name);
        id<MTLBuffer> out = [g->device newBufferWithLength:kReadPitch * kRows
                                                   options:MTLResourceStorageModeShared];
        memset(out.contents, 0xee, kReadPitch * kRows);
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:l
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(w, h, 1)
                        toBuffer:out
               destinationOffset:0
          destinationBytesPerRow:kReadPitch
        destinationBytesPerImage:kReadPitch * kRows];
        [be endEncoding];
        Read done = {0};
        if (!finish(cb, &done)) {
            printf("LEVEL %lu cb-error(%ld)\n", (unsigned long)l, done.cb_error);
            return;
        }
        memcpy(level[l], out.contents, kReadPitch * kRows);
        // The buffer's bytes: starts after the levels above at each of three rows, rows the
        // level's own pitch, the pitch halved per level, or packed.
        const uint32_t starts[] = {0, starts_pitch, starts_tight, starts_half};
        const uint32_t rows[] = {pitch, pitch >> l, w * bpp};
        uint32_t best = 0, best_start = 0, best_row = 0;
        for (unsigned a = 0; a < 4; a++) {
            for (unsigned b = 0; b < 3; b++) {
                uint32_t n = 0;
                for (uint32_t y = 0; y < h; y++) {
                    for (uint32_t x = 0; x < w; x++) {
                        int same = 1;
                        for (uint32_t k = 0; k < bpp; k++) {
                            same &= level[l][y * kReadPitch + x * bpp + k] ==
                                    pattern_byte(f, starts[a] + y * rows[b] + x * bpp + k, TagA);
                        }
                        n += (uint32_t)same;
                    }
                }
                if (n > best) {
                    best = n;
                    best_start = starts[a];
                    best_row = rows[b];
                }
            }
        }
        uint32_t near = 0;
        if (l > 0) {
            for (uint32_t y = 0; y < h; y++) {
                for (uint32_t x = 0; x < w; x++) {
                    int within = 1;
                    for (uint32_t k = 0; k < bpp; k++) {
                        const uint8_t *up = level[l - 1];
                        uint32_t r = kReadPitch, c = (2 * x) * bpp + k, o = (2 * y) * r;
                        int mean = (up[o + c] + up[o + c + bpp] + up[o + r + c] +
                                    up[o + r + c + bpp] + 2) / 4;
                        int got = level[l][y * kReadPitch + x * bpp + k];
                        within &= abs(got - mean) <= 1;
                    }
                    near += (uint32_t)within;
                }
            }
        }
        printf("LEVEL %lu %ux%u buffer-best(start=%u,row=%u) %u/%u | mean-of-level-above+-1 "
               "%u/%u\n",
               (unsigned long)l, w, h, best_start, best_row, best, w * h, near, l ? w * h : 0);
        starts_pitch += pitch * h;
        starts_tight += w * bpp * h;
        starts_half += (pitch >> l) * h;
    }
}

// ---------------------------------------------------------------------------------------------
// tiledtake: when the tiled form takes the buffer's bytes, and what its lower levels are made of.

enum { kChainLevels = 3 };

/// The 2x2-mean chain of a level 0 laid at `pitch` in `base`: level 0 is the bytes, and each
/// level below holds, per byte, the rounded mean of the four under it in the level above.
static void mean_chain(const Format *f, const uint8_t *base, uint32_t pitch,
                       int chain[kChainLevels][kRowBytes * kRows]) {
    uint32_t w = width_of(f), bpp = f->bpp;
    for (uint32_t y = 0; y < kRows; y++) {
        for (uint32_t i = 0; i < w * bpp; i++) {
            chain[0][y * w * bpp + i] = base[y * pitch + i];
        }
    }
    for (uint32_t l = 1; l < kChainLevels; l++) {
        uint32_t wl = w >> l, hl = kRows >> l, up_row = (w >> (l - 1)) * bpp;
        const int *up = chain[l - 1];
        for (uint32_t y = 0; y < hl; y++) {
            for (uint32_t x = 0; x < wl; x++) {
                for (uint32_t k = 0; k < bpp; k++) {
                    uint32_t o = 2 * y * up_row, c = 2 * x * bpp + k;
                    chain[l][y * wl * bpp + x * bpp + k] =
                        (up[o + c] + up[o + c + bpp] + up[o + up_row + c] +
                         up[o + up_row + c + bpp] + 2) /
                        4;
                }
            }
        }
    }
}

/// The texels of `got` (level `l`, packed rows) whose every byte is within `slack` of `want`.
static uint32_t texels_near(const Format *f, uint32_t l, const int *got, const int *want,
                            int slack) {
    uint32_t w = width_of(f) >> l, h = kRows >> l, n = 0;
    for (uint32_t i = 0; i < w * h; i++) {
        int near = 1;
        for (uint32_t k = 0; k < f->bpp; k++) {
            near &= abs(got[i * f->bpp + k] - want[i * f->bpp + k]) <= slack;
        }
        n += (uint32_t)near;
    }
    return n;
}

/// Every level by a blit, each against the mean chain of the buffer's bytes as they are now
/// (`now`), the mean chain of pattern A (`A`), and the 2x2 mean of the level read above it
/// (`above`). Level 0 must match exactly; a level below, within 2 of a chain and within 1 of the
/// level above.
static void read_chains(Gpu *g, const Format *f, id<MTLTexture> t, id<MTLBuffer> buffer,
                        uint32_t pitch, const char *name) {
    static int now[kChainLevels][kRowBytes * kRows], was[kChainLevels][kRowBytes * kRows],
        got[kChainLevels][kRowBytes * kRows], above[kRowBytes * kRows];
    static uint8_t a[kBufferLength];
    mean_chain(f, buffer.contents, pitch, now);
    fill(f, a, kBufferLength, TagA);
    mean_chain(f, a, pitch, was);
    printf("LEVELS %s\n", name);
    uint32_t bpp = f->bpp;
    for (NSUInteger l = 0; l < t.mipmapLevelCount && l < kChainLevels; l++) {
        uint32_t w = width_of(f) >> l, h = kRows >> l;
        char label[32];
        snprintf(label, sizeof label, "%s-level%lu", name, (unsigned long)l);
        step(label);
        id<MTLBuffer> out = [g->device newBufferWithLength:kReadPitch * kRows
                                                   options:MTLResourceStorageModeShared];
        memset(out.contents, 0xee, kReadPitch * kRows);
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:l
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(w, h, 1)
                        toBuffer:out
               destinationOffset:0
          destinationBytesPerRow:kReadPitch
        destinationBytesPerImage:kReadPitch * kRows];
        [be endEncoding];
        Read done = {0};
        if (!finish(cb, &done)) {
            printf("LEVEL %lu cb-error(%ld)\n", (unsigned long)l, done.cb_error);
            return;
        }
        const uint8_t *b = out.contents;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t i = 0; i < w * bpp; i++) {
                got[l][y * w * bpp + i] = b[y * kReadPitch + i];
            }
        }
        int slack = l ? 2 : 0;
        uint32_t near_now = texels_near(f, (uint32_t)l, got[l], now[l], slack);
        uint32_t near_was = texels_near(f, (uint32_t)l, got[l], was[l], slack);
        if (l == 0) {
            printf("LEVEL 0 %ux%u now=%u/%u A=%u/%u\n", w, h, near_now, w * h, near_was, w * h);
            continue;
        }
        uint32_t up_row = (w * 2) * bpp;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                for (uint32_t k = 0; k < bpp; k++) {
                    const int *up = got[l - 1];
                    uint32_t o = 2 * y * up_row, c = 2 * x * bpp + k;
                    above[y * w * bpp + x * bpp + k] =
                        (up[o + c] + up[o + c + bpp] + up[o + up_row + c] +
                         up[o + up_row + c + bpp] + 2) /
                        4;
                }
            }
        }
        printf("LEVEL %lu %ux%u means-of-now=%u/%u means-of-A=%u/%u above=%u/%u\n",
               (unsigned long)l, w, h, near_now, w * h, near_was, w * h,
               texels_near(f, (uint32_t)l, got[l], above, 1), w * h);
    }
}

/// A use of the texture encoded into a command buffer: a kernel's sample() of every texel into
/// `sampled` and a blit of every texel into `blitted`.
typedef struct {
    id<MTLBuffer> sampled, blitted;
} Use;

static Use encode_use(Gpu *g, const Format *f, id<MTLTexture> t, id<MTLCommandBuffer> cb) {
    uint32_t w = width_of(f);
    Use u;
    u.sampled = [g->device newBufferWithLength:w * kRows * 16 options:MTLResourceStorageModeShared];
    memset(u.sampled.contents, 0xff, w * kRows * 16);
    u.blitted = [g->device newBufferWithLength:kReadPitch * kRows
                                       options:MTLResourceStorageModeShared];
    memset(u.blitted.contents, 0xee, kReadPitch * kRows);
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:g->sampler];
    [ce setTexture:t atIndex:0];
    [ce setBuffer:u.sampled offset:0 atIndex:0];
    [ce dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (kRows + 7) / 8, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromTexture:t
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(w, kRows, 1)
                    toBuffer:u.blitted
           destinationOffset:0
      destinationBytesPerRow:kReadPitch
    destinationBytesPerImage:kReadPitch * kRows];
    [be endEncoding];
    return u;
}

/// What a use read once its command buffer completed, as `READ name sample: ... | blit: ...`.
static void report_use(const Format *f, id<MTLCommandBuffer> cb, Use u, uint32_t pitch,
                       const char *name) {
    uint32_t w = width_of(f);
    Read s = {0}, b = {0};
    s.ok = b.ok = cb.status == MTLCommandBufferStatusCompleted;
    s.cb_error = b.cb_error = cb.error ? (long)cb.error.code : 0;
    if (s.ok) {
        decode_sampled(f, u.sampled.contents, w * kRows, &s);
        const uint8_t *bytes = u.blitted.contents;
        for (uint32_t y = 0; y < kRows; y++) {
            for (uint32_t i = 0; i < w * f->bpp; i++) {
                b.bytes[y * w * f->bpp + i] = bytes[y * kReadPitch + i];
            }
        }
    }
    char st[160], bt[160];
    tally(f, &s, 0, pitch, st, sizeof st);
    tally(f, &b, 0, pitch, bt, sizeof bt);
    printf("READ %s sample: %s | blit: %s\n", name, st, bt);
}

/// The first use in a command buffer whose first command waits on a shared event: encoded; B
/// written by the CPU with no call after the commit (or, with `before_commit`, between the
/// encoding and the commit); then the event signalled. B read means the bytes are taken when the
/// GPU runs the use, A at commit or encode.
static void take_timing(Gpu *g, const Format *f, id<MTLTexture> t, id<MTLBuffer> buffer,
                        uint32_t pitch, int before_commit) {
    id<MTLSharedEvent> event = [g->device newSharedEvent];
    step("encode");
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    [cb encodeWaitForEvent:event value:1];
    Use u = encode_use(g, f, t, cb);
    if (before_commit) {
        fill(f, buffer.contents, kBufferLength, TagB);
        printf("CPU wrote B after the encoding, before the commit, no call\n");
    }
    step("commit");
    [cb commit];
    if (!before_commit) {
        fill(f, buffer.contents, kBufferLength, TagB);
        printf("CPU wrote B after the commit, no call\n");
    }
    printf("STATUS before the signal: %lu\n", (unsigned long)cb.status);
    step("signal");
    event.signaledValue = 1;
    [cb waitUntilCompleted];
    report_use(f, cb, u, pitch, "1-first-use-after-event");
}

/// A blit of the whole of `source` into `buffer`, encoded into `cb`.
static void encode_buffer_blit(id<MTLCommandBuffer> cb, id<MTLBuffer> source,
                               id<MTLBuffer> buffer) {
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:source
             sourceOffset:0
                 toBuffer:buffer
        destinationOffset:0
                     size:kBufferLength];
    [be endEncoding];
}

/// tiledorder: a GPU write of the buffer and the first use in one command buffer (o_a_same) or in
/// two (o_a_apart); a use encoded before the CPU's write of C and `didModifyData`, all before the
/// commit (o_b_encfirst), or encoded after them (o_b_callfirst); in one command buffer a blit of
/// B, a wait on a shared event and the first use (o_c_midwait), or the wait first (o_c_waitfirst),
/// with C written by the CPU about 200 ms after the commit and before the signal.
static void tiled_order(Gpu *g, const Format *f, id<MTLTexture> t, id<MTLBuffer> buffer,
                        uint32_t pitch, const char *kind) {
    if (!strcmp(kind, "o_c_midwait") || !strcmp(kind, "o_c_waitfirst")) {
        int wait_first = !strcmp(kind, "o_c_waitfirst");
        id<MTLBuffer> source = [g->device newBufferWithLength:kBufferLength
                                                      options:MTLResourceStorageModeShared];
        fill(f, source.contents, kBufferLength, TagB);
        id<MTLSharedEvent> event = [g->device newSharedEvent];
        step("encode");
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        if (wait_first) {
            [cb encodeWaitForEvent:event value:1];
        }
        encode_buffer_blit(cb, source, buffer);
        if (!wait_first) {
            [cb encodeWaitForEvent:event value:1];
        }
        Use u = encode_use(g, f, t, cb);
        printf("ENCODED %s\n", wait_first ? "the wait, a blit of B, the first use"
                                           : "a blit of B, the wait, the first use");
        step("commit");
        [cb commit];
        usleep(200000);
        Read before = {0};
        read_bytes(f, buffer.contents, pitch, &before);
        char seen[160];
        tally(f, &before, 0, pitch, seen, sizeof seen);
        fill(f, buffer.contents, kBufferLength, TagC);
        printf("BUFFER 200 ms after the commit (CPU): %s; CPU wrote C; STATUS %lu\n", seen,
               (unsigned long)cb.status);
        step("signal");
        event.signaledValue = 1;
        [cb waitUntilCompleted];
        report_use(f, cb, u, pitch, "1-first-use");
        show_bytes("BUFFER after (CPU):", f, buffer.contents, pitch);
        read_both(g, f, t, pitch, "2-later");
        return;
    }
    if (!strcmp(kind, "o_a_same") || !strcmp(kind, "o_a_apart")) {
        id<MTLBuffer> source = [g->device newBufferWithLength:kBufferLength
                                                      options:MTLResourceStorageModeShared];
        fill(f, source.contents, kBufferLength, TagB);
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        step("blit-into-buffer");
        encode_buffer_blit(cb, source, buffer);
        if (!strcmp(kind, "o_a_apart")) {
            Read done = {0};
            finish(cb, &done);
            printf("WRITE blit-into-buffer, own command buffer, cb=%s\n", done.ok ? "ok" : "error");
            cb = [g->queue commandBuffer];
        } else {
            printf("WRITE blit-into-buffer, then the first use, in one command buffer\n");
        }
        step("first-use");
        Use u = encode_use(g, f, t, cb);
        [cb commit];
        [cb waitUntilCompleted];
        report_use(f, cb, u, pitch, "1-first-use");
        show_bytes("BUFFER after (CPU):", f, buffer.contents, pitch);
        read_both(g, f, t, pitch, "2-later");
        return;
    }
    read_both(g, f, t, pitch, "1-first-use");
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    Use u;
    int encode_first = !strcmp(kind, "o_b_encfirst");
    if (encode_first) {
        step("encode");
        u = encode_use(g, f, t, cb);
        printf("ENCODED the use\n");
    }
    fill(f, buffer.contents, kBufferLength, TagC);
    printf("CPU wrote C\n");
    did_modify_data(t);
    if (!encode_first) {
        step("encode");
        u = encode_use(g, f, t, cb);
        printf("ENCODED the use\n");
    }
    step("commit");
    [cb commit];
    [cb waitUntilCompleted];
    report_use(f, cb, u, pitch, "2-the-use");
    read_both(g, f, t, pitch, "3-later");
}

// ---------------------------------------------------------------------------------------------
// tiledlevels: what the levels past the first hold at the first use, after a CPU write with no
// call and after `didModifyData`, in the conformance case's contents and in the patterns.

/// The byte at offset `i` of content `tag` (A, B or C): the pattern, or (`solid`) the conformance
/// case's content, one BGRA8Unorm texel over every byte (`tiled_textures::Content`), of which
/// A8Unorm takes the first byte.
static uint8_t content_byte(const Format *f, uint32_t i, unsigned tag, int solid) {
    static const uint8_t texels[3][4] = {
        {0x11, 0x22, 0x33, 0xff}, {0x44, 0x55, 0x66, 0xff}, {0x77, 0x88, 0x99, 0xff}};
    if (!solid) {
        return pattern_byte(f, i, tag);
    }
    return texels[tag - TagA][f->bpp == 4 ? i % 4 : 0];
}

static void fill_content(const Format *f, uint8_t *bytes, uint32_t length, unsigned tag,
                         int solid) {
    for (uint32_t i = 0; i < length; i++) {
        bytes[i] = content_byte(f, i, tag, solid);
    }
}

/// The levels as last read or got, packed rows, and the 2x2-mean chains of A, B and C.
static int gLevel[kChainLevels][kRowBytes * kRows];
static int gChain[3][kChainLevels][kRowBytes * kRows];
static const char *const kContentNames[] = {"A", "B", "C"};

static void make_chains(const Format *f, uint32_t pitch, int solid) {
    static uint8_t bytes[kBufferLength];
    for (unsigned c = 0; c < 3; c++) {
        fill_content(f, bytes, kBufferLength, TagA + c, solid);
        mean_chain(f, bytes, pitch, gChain[c]);
    }
}

/// Level `l` of `got` against the chains: texels equal to each in every byte (`exact`) and, below
/// level 0, within 2 (`near`); against the 2x2 mean of `up`, the level above as `got` holds it,
/// where it is given (`above`, within 1, and `maxdev`, the largest difference of a byte); and the
/// word: the content whose chain it holds exactly, `means-of-` the one it holds within 2, `zero`
/// where every byte is zero, or `other`.
static void level_line(const Format *f, uint32_t l, const int *got, const int *up,
                       const char *what) {
    uint32_t w = width_of(f) >> l, h = kRows >> l, n = w * h, bpp = f->bpp;
    uint32_t exact[3], near[3];
    for (unsigned c = 0; c < 3; c++) {
        exact[c] = texels_near(f, l, got, gChain[c][l], 0);
        near[c] = texels_near(f, l, got, gChain[c][l], 2);
    }
    char word[16] = "other";
    int zero = 1;
    for (uint32_t i = 0; i < n * bpp; i++) {
        zero &= got[i] == 0;
    }
    if (zero) {
        snprintf(word, sizeof word, "zero");
    }
    for (int c = 2; c >= 0; c--) {
        if (l > 0 && near[c] == n) {
            snprintf(word, sizeof word, "means-of-%s", kContentNames[c]);
        }
    }
    for (int c = 2; c >= 0; c--) {
        if (exact[c] == n) {
            snprintf(word, sizeof word, "%s", kContentNames[c]);
        }
    }
    char tail[96] = "";
    if (l > 0) {
        static int above[kRowBytes * kRows];
        uint32_t up_row = (w * 2) * bpp;
        int maxdev = 0;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                for (uint32_t k = 0; k < bpp; k++) {
                    uint32_t o = 2 * y * up_row, c = 2 * x * bpp + k;
                    uint32_t i = y * w * bpp + x * bpp + k;
                    above[i] = (up[o + c] + up[o + c + bpp] + up[o + up_row + c] +
                                up[o + up_row + c + bpp] + 2) /
                               4;
                    int dev = abs(got[i] - above[i]);
                    maxdev = dev > maxdev ? dev : maxdev;
                }
            }
        }
        snprintf(tail, sizeof tail, " near A=%u B=%u C=%u above=%u maxdev=%d", near[0], near[1],
                 near[2], texels_near(f, l, got, above, 1), maxdev);
    }
    printf("%s %u %ux%u word=%s exact A=%u B=%u C=%u%s of %u\n", what, l, w, h, word, exact[0],
           exact[1], exact[2], tail, n);
}

/// Every level by a blit, the blits in one command buffer, each level against the chains.
static void read_level_words(Gpu *g, const Format *f, id<MTLTexture> t, const char *name) {
    uint32_t bpp = f->bpp, levels = (uint32_t)t.mipmapLevelCount, part = kReadPitch * kRows;
    levels = levels < kChainLevels ? levels : kChainLevels;
    step(name);
    id<MTLBuffer> out = [g->device newBufferWithLength:part * kChainLevels
                                               options:MTLResourceStorageModeShared];
    memset(out.contents, 0xee, part * kChainLevels);
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    for (uint32_t l = 0; l < levels; l++) {
        [be copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:l
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(width_of(f) >> l, kRows >> l, 1)
                        toBuffer:out
               destinationOffset:l * part
          destinationBytesPerRow:kReadPitch
        destinationBytesPerImage:part];
    }
    [be endEncoding];
    Read done = {0};
    if (!finish(cb, &done)) {
        printf("LEVELS %s cb-error(%ld)\n", name, done.cb_error);
        return;
    }
    printf("LEVELS %s\n", name);
    for (uint32_t l = 0; l < levels; l++) {
        const uint8_t *b = (const uint8_t *)out.contents + l * part;
        uint32_t w = width_of(f) >> l, h = kRows >> l;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t i = 0; i < w * bpp; i++) {
                gLevel[l][y * w * bpp + i] = b[y * kReadPitch + i];
            }
        }
        level_line(f, l, gLevel[l], l ? gLevel[l - 1] : NULL, "LEVEL");
    }
}

/// `getBytes:` of every level, each against the chains and against the level as last read
/// (`as-read`, texels equal in every byte).
static void get_level_words(const Format *f, id<MTLTexture> t, const char *name) {
    uint32_t bpp = f->bpp, levels = (uint32_t)t.mipmapLevelCount;
    levels = levels < kChainLevels ? levels : kChainLevels;
    printf("GETBYTES %s\n", name);
    static uint8_t bytes[kRowBytes * kRows];
    static int got[kChainLevels][kRowBytes * kRows];
    for (uint32_t l = 0; l < levels; l++) {
        uint32_t w = width_of(f) >> l, h = kRows >> l;
        char label[32];
        snprintf(label, sizeof label, "%s-level%u", name, l);
        step(label);
        memset(bytes, 0xee, sizeof bytes);
        [t getBytes:bytes
            bytesPerRow:w * bpp
             fromRegion:MTLRegionMake2D(0, 0, w, h)
            mipmapLevel:l];
        for (uint32_t i = 0; i < w * h * bpp; i++) {
            got[l][i] = bytes[i];
        }
        level_line(f, l, got[l], l ? got[l - 1] : NULL, "GOT");
        printf("GOT %u as-read=%u of %u\n", l, texels_near(f, l, got[l], gLevel[l], 0), w * h);
    }
}

/// A tiledlevels case over `buffer` holding A: B written before any GPU use; read 1; C written;
/// read 2; `didModifyData`; read 3; A written; getBytes. No write makes a call.
static void tiled_levels(Gpu *g, const Format *f, id<MTLTexture> t, id<MTLBuffer> buffer,
                         uint32_t pitch, int solid) {
    make_chains(f, pitch, solid);
    fill_content(f, buffer.contents, kBufferLength, TagB, solid);
    printf("CPU wrote B after the make, no call, before any GPU use\n");
    read_level_words(g, f, t, "1-first-use");
    fill_content(f, buffer.contents, kBufferLength, TagC, solid);
    printf("CPU wrote C, no call\n");
    read_level_words(g, f, t, "2-after-C");
    did_modify_data(t);
    read_level_words(g, f, t, "3-after-didModifyData");
    fill_content(f, buffer.contents, kBufferLength, TagA, solid);
    printf("CPU wrote A, no call\n");
    get_level_words(f, t, "4-after-A");
}

// ---------------------------------------------------------------------------------------------
// tiledint: the levels past the first of a tiled texture in two integer formats and in
// RGB9E5Float, at the first use and after a CPU write and `didModifyData`, each texel classified.

/// The byte at offset `i` of tiledint content `tag`: the pattern's, but in RGB9E5Float the top
/// byte of each word, whose shared exponent is held in 12 to 19, so every word is an ordinary value
/// (a mantissa times 2^-12 to 2^-5).
static uint8_t int_byte(const Format *f, uint32_t i, unsigned tag) {
    uint8_t b = pattern_byte(f, i, tag);
    if (f->format == MTLPixelFormatRGB9E5Float && i % 4 == 3) {
        return (uint8_t)(((12 + ((mix(i + tag * 0x100000u) >> 8) & 7)) << 3) | (b & 7));
    }
    return b;
}

static void int_fill(const Format *f, uint8_t *bytes, uint32_t length, unsigned tag) {
    for (uint32_t i = 0; i < length; i++) {
        bytes[i] = int_byte(f, i, tag);
    }
}

/// The little-endian word of texel `i` of packed bytes.
static uint32_t word_at(const int *bytes, uint32_t i) {
    return (uint32_t)bytes[4 * i] | (uint32_t)bytes[4 * i + 1] << 8 |
           (uint32_t)bytes[4 * i + 2] << 16 | (uint32_t)bytes[4 * i + 3] << 24;
}

/// The word of content `tag` at buffer offset `o`.
static uint32_t content_word(const Format *f, uint32_t o, unsigned tag) {
    return (uint32_t)int_byte(f, o, tag) | (uint32_t)int_byte(f, o + 1, tag) << 8 |
           (uint32_t)int_byte(f, o + 2, tag) << 16 | (uint32_t)int_byte(f, o + 3, tag) << 24;
}

/// An RGB9E5Float word's red, green and blue: mantissa times 2^(exponent - 24).
static void rgb9e5_decode(uint32_t w, double *c) {
    double scale = ldexp(1.0, (int)(w >> 27) - 24);
    c[0] = (double)(w & 0x1ff) * scale;
    c[1] = (double)((w >> 9) & 0x1ff) * scale;
    c[2] = (double)((w >> 18) & 0x1ff) * scale;
}

/// The RGB9E5Float word of a colour by the shading language specification's rule (section
/// 8.7.5): the shared exponent of the largest component, each mantissa rounded to nearest.
static uint32_t rgb9e5_encode(const double *c) {
    const double most = 511.0 / 512.0 * 65536.0;
    double rc[3], maxc = 0.0;
    for (int k = 0; k < 3; k++) {
        rc[k] = c[k] > 0.0 ? (c[k] < most ? c[k] : most) : 0.0;
        maxc = rc[k] > maxc ? rc[k] : maxc;
    }
    int expp = (maxc > 0.0 ? (int)floor(log2(maxc)) : -16);
    expp = (expp > -16 ? expp : -16) + 1 + 15;
    int exps = expp;
    if (floor(maxc / ldexp(1.0, expp - 24) + 0.5) == 512.0) {
        exps = expp + 1;
    }
    uint32_t w = (uint32_t)exps << 27;
    for (int k = 0; k < 3; k++) {
        uint32_t m = (uint32_t)floor(rc[k] / ldexp(1.0, exps - 24) + 0.5);
        w |= (m > 511 ? 511 : m) << (9 * k);
    }
    return w;
}

/// The levels of each tiledint read, packed rows: [read][level][byte].
static int gTi[2][kChainLevels][kRowBytes * kRows];

/// Every level by a blit into a buffer (the texels' stored bytes), the blits in one command
/// buffer, into gTi[read]. 0 where the command buffer ended in an error.
static int int_read(Gpu *g, const Format *f, id<MTLTexture> t, int read, const char *name) {
    uint32_t levels = (uint32_t)t.mipmapLevelCount, part = kReadPitch * kRows;
    levels = levels < kChainLevels ? levels : kChainLevels;
    step(name);
    id<MTLBuffer> out = [g->device newBufferWithLength:part * kChainLevels
                                               options:MTLResourceStorageModeShared];
    memset(out.contents, 0xee, part * kChainLevels);
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    for (uint32_t l = 0; l < levels; l++) {
        [be copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:l
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(width_of(f) >> l, kRows >> l, 1)
                        toBuffer:out
               destinationOffset:l * part
          destinationBytesPerRow:kReadPitch
        destinationBytesPerImage:part];
    }
    [be endEncoding];
    Read done = {0};
    if (!finish(cb, &done)) {
        printf("LEVELS %s cb-error(%ld)\n", name, done.cb_error);
        return 0;
    }
    printf("LEVELS %s\n", name);
    for (uint32_t l = 0; l < levels; l++) {
        const uint8_t *b = (const uint8_t *)out.contents + l * part;
        uint32_t w = width_of(f) >> l, h = kRows >> l;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t i = 0; i < w * f->bpp; i++) {
                gTi[read][l][y * w * f->bpp + i] = b[y * kReadPitch + i];
            }
        }
    }
    return 1;
}

/// The 2x2 box of `up`'s words under texel (x, y) of a level `w` wide, in `f`: whether `got` is
/// within 1 of the mean in every component (an RGB9E5Float one: within 1 unit of `got`'s last
/// mantissa place), whether it is the mean rounded down and rounded half up (integers) or encoded
/// by the specification's rule (RGB9E5Float), the largest deviation in those units, and the
/// rounded-half-up (or encoded) word.
typedef struct {
    int within, floor_exact, round_exact;
    double dev;
    uint32_t word;
} Box;

static Box box_of(const Format *f, const int *up, uint32_t w, uint32_t x, uint32_t y,
                  uint32_t got) {
    uint32_t q[4];
    for (unsigned k = 0; k < 4; k++) {
        q[k] = word_at(up, (2 * y + (k >> 1)) * (2 * w) + 2 * x + (k & 1));
    }
    Box b = {1, 1, 1, 0.0, 0};
    if (f->format == MTLPixelFormatRGB9E5Float) {
        double mean[3] = {0, 0, 0}, c[3], g[3];
        for (unsigned k = 0; k < 4; k++) {
            rgb9e5_decode(q[k], c);
            for (int j = 0; j < 3; j++) {
                mean[j] += c[j] / 4.0;
            }
        }
        rgb9e5_decode(got, g);
        double unit = ldexp(1.0, (int)(got >> 27) - 24);
        for (int j = 0; j < 3; j++) {
            double dev = fabs(g[j] - mean[j]) / unit;
            b.dev = dev > b.dev ? dev : b.dev;
        }
        b.within = b.dev <= 1.0;
        b.word = rgb9e5_encode(mean);
        b.floor_exact = 0;
        b.round_exact = got == b.word;
        return b;
    }
    int lanes = f->format == MTLPixelFormatR32Uint ? 1 : 4;
    unsigned bits = 32 / (unsigned)lanes;
    uint64_t mask = lanes == 1 ? 0xffffffffull : 0xffull;
    for (int j = 0; j < lanes; j++) {
        uint64_t sum = 0;
        for (unsigned k = 0; k < 4; k++) {
            sum += ((uint64_t)q[k] >> (bits * (unsigned)j)) & mask;
        }
        uint64_t g = ((uint64_t)got >> (bits * (unsigned)j)) & mask;
        double dev = fabs((double)g - (double)sum / 4.0);
        b.dev = dev > b.dev ? dev : b.dev;
        b.within &= dev <= 1.0;
        b.floor_exact &= g == sum / 4;
        b.round_exact &= g == (sum + 2) / 4;
        b.word |= (uint32_t)(((sum + 2) / 4) << (bits * (unsigned)j));
    }
    return b;
}

static const char *const kPickNames[] = {"TL", "TR", "BL", "BR"};

/// Level `l` of read `read`, holding content `tag` at level 0 (A at the make): level 0 against
/// the contents laid at `pitch`; a level below, each texel against every class (zero; a point
/// pick of the 2x2 of the level above under it; level 0's texel at the same place, `corner0`;
/// the 2x2 box of the level above; the buffer's bytes of the content taken or of A at the start
/// and row that match the most; the same level at the read before, `prev`); `class` is the first
/// class every texel holds, in the order printed with `prev` second, else `other`. Then two
/// texels' words beside those they come from.
static void int_level(const Format *f, int read, uint32_t l, unsigned tag, uint32_t pitch) {
    uint32_t w = width_of(f) >> l, h = kRows >> l, n = w * h, w0 = width_of(f);
    const int *got = gTi[read][l];
    if (l == 0) {
        uint32_t at[4] = {0, 0, 0, 0}, zero = 0;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                uint32_t g = word_at(got, y * w + x);
                zero += g == 0;
                for (unsigned c = TagA; c <= TagC; c++) {
                    at[c] += g == content_word(f, y * pitch + x * 4, c);
                }
            }
        }
        printf("LEVEL 0 %ux%u A=%u B=%u C=%u zero=%u of %u\n", w, h, at[TagA], at[TagB],
               at[TagC], zero, n);
        return;
    }
    const int *up = gTi[read][l - 1], *lv0 = gTi[read][0], *prev = read ? gTi[read - 1][l] : NULL;
    uint32_t zero = 0, pick[4] = {0, 0, 0, 0}, corner0 = 0, box = 0, box_floor = 0,
             box_round = 0, same = 0;
    double maxdev = 0.0;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint32_t g = word_at(got, y * w + x);
            zero += g == 0;
            for (unsigned k = 0; k < 4; k++) {
                pick[k] += g == word_at(up, (2 * y + (k >> 1)) * (2 * w) + 2 * x + (k & 1));
            }
            corner0 += g == word_at(lv0, y * w0 + x);
            Box b = box_of(f, up, w, x, y, g);
            box += (uint32_t)b.within;
            box_floor += (uint32_t)b.floor_exact;
            box_round += (uint32_t)b.round_exact;
            maxdev = b.dev > maxdev ? b.dev : maxdev;
            same += prev && g == word_at(prev, y * w + x);
        }
    }
    // The buffer's bytes: starts at 0 and after the levels above at each of three rows; rows
    // `pitch`, `pitch` halved per level, or packed.
    uint32_t starts[4] = {0, 0, 0, 0};
    for (uint32_t k = 0; k < l; k++) {
        starts[1] += pitch * (kRows >> k);
        starts[2] += (w0 >> k) * 4 * (kRows >> k);
        starts[3] += (pitch >> k) * (kRows >> k);
    }
    const uint32_t rows[] = {pitch, pitch >> l, w * 4};
    unsigned tags[2] = {tag, TagA};
    uint32_t best[2] = {0, 0}, best_start[2] = {0, 0}, best_row[2] = {0, 0};
    for (unsigned t = 0; t < 2; t++) {
        for (unsigned a = 0; a < 4; a++) {
            for (unsigned r = 0; r < 3; r++) {
                uint32_t m = 0;
                for (uint32_t y = 0; y < h; y++) {
                    for (uint32_t x = 0; x < w; x++) {
                        m += word_at(got, y * w + x) ==
                             content_word(f, starts[a] + y * rows[r] + x * 4, tags[t]);
                    }
                }
                if (m > best[t]) {
                    best[t] = m;
                    best_start[t] = starts[a];
                    best_row[t] = rows[r];
                }
            }
        }
    }
    char buf_taken[8];
    snprintf(buf_taken, sizeof buf_taken, "buf-%s", kTagNames[tag]);
    const char *names[] = {"zero",    "prev", "pick-TL", "pick-TR", "pick-BL",
                           "pick-BR", "corner0", "box",  buf_taken, "buf-A"};
    uint32_t counts[] = {zero,    prev ? same : 0, pick[0], pick[1], pick[2],
                         pick[3], corner0,         box,     best[0], best[1]};
    const char *word = "other";
    for (unsigned k = 0; k < sizeof counts / sizeof counts[0]; k++) {
        if (counts[k] == n) {
            word = names[k];
            break;
        }
    }
    int rgb9 = f->format == MTLPixelFormatRGB9E5Float;
    char exact[48];
    if (rgb9) {
        snprintf(exact, sizeof exact, "box-enc=%u", box_round);
    } else {
        snprintf(exact, sizeof exact, "box-floor=%u box-round=%u", box_floor, box_round);
    }
    char prevs[24] = "";
    if (prev) {
        snprintf(prevs, sizeof prevs, " prev=%u", same);
    }
    printf("LEVEL %u %ux%u class=%s | zero=%u TL=%u TR=%u BL=%u BR=%u corner0=%u box=%u %s "
           "maxdev=%.2f %s=%u(start=%u,row=%u) buf-A=%u(start=%u,row=%u)%s of %u\n",
           l, w, h, word, zero, pick[0], pick[1], pick[2], pick[3], corner0, box, exact, maxdev,
           buf_taken, best[0], best_start[0], best_row[0], best[1], best_start[1], best_row[1],
           prevs, n);
    const uint32_t xs[2] = {0, w - 1}, ys[2] = {0, h - 1};
    for (unsigned s = 0; s < 2; s++) {
        uint32_t x = xs[s], y = ys[s], g = word_at(got, y * w + x);
        Box b = box_of(f, up, w, x, y, g);
        printf("SAMPLE %u (%u,%u)=0x%08x", l, x, y, g);
        for (unsigned k = 0; k < 4; k++) {
            printf(" %s=0x%08x", kPickNames[k],
                   word_at(up, (2 * y + (k >> 1)) * (2 * w) + 2 * x + (k & 1)));
        }
        printf(" box%s=0x%08x", rgb9 ? "-enc" : "-round", b.word);
        if (rgb9) {
            double c[3];
            rgb9e5_decode(g, c);
            printf(" rgb=(%.6g,%.6g,%.6g)", c[0], c[1], c[2]);
        }
        printf("\n");
    }
}

/// A tiledint case: a tiled texture of `levels` levels in `f` over a Shared buffer holding A, a
/// Managed descriptor, at the format's aligned row; B written by the CPU before any GPU use; read
/// 1 (the first use); C written and `didModifyData`; read 2.
static int child_tiledint(const char *label, const Format *f, NSUInteger levels) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    NSUInteger align = [g.device minimumLinearTextureAlignmentForPixelFormat:f->format];
    uint32_t pitch = align ? (uint32_t)((kRowBytes + align - 1) / align * align) : kRowBytes;
    id<MTLBuffer> buffer = [g.device newBufferWithLength:kBufferLength
                                                 options:MTLResourceStorageModeShared];
    int_fill(f, buffer.contents, kBufferLength, TagA);
    printf("TI levels=%lu dev=%s layer=%s storage=shared desc=managed fmt=%s w=%u h=%u "
           "pitch=%u linear_align=%lu float32_filter=%d\n",
           (unsigned long)levels, label, layer_of(g.device), f->name, width_of(f), kRows, pitch,
           (unsigned long)align, g.device.supports32BitFloatFiltering);
    id<MTLTexture> t = make_tiled(buffer, f, pitch, MTLTextureUsageShaderRead, levels,
                                  MTLStorageModeManaged);
    if (!t) {
        return 0;
    }
    uint32_t count = (uint32_t)t.mipmapLevelCount;
    count = count < kChainLevels ? count : kChainLevels;
    int_fill(f, buffer.contents, kBufferLength, TagB);
    printf("CPU wrote B after the make, no call, before any GPU use\n");
    if (!int_read(&g, f, t, 0, "1-first-use")) {
        return 0;
    }
    for (uint32_t l = 0; l < count; l++) {
        int_level(f, 0, l, TagB, pitch);
    }
    int_fill(f, buffer.contents, kBufferLength, TagC);
    printf("CPU wrote C\n");
    did_modify_data(t);
    if (!int_read(&g, f, t, 1, "2-after-C-and-didModifyData")) {
        return 0;
    }
    for (uint32_t l = 0; l < count; l++) {
        int_level(f, 1, l, TagC, pitch);
    }
    return 0;
}

/// One tiledx, tiledtake, tiledorder or tiledlevels case: `kind` p2, p4blit, p4kernel, p5before,
/// p5after, p7, p8rt, p9bare, p9used, p6l2, p6l3, q1priv, q2rtfirst, q3run, q3commit, q4dmd,
/// q4rr, q5make, o_a_same, o_a_apart, o_b_encfirst, o_b_callfirst, o_c_midwait, o_c_waitfirst,
/// v2solid, v3solid, v2pattern or v3pattern, over a Shared buffer holding A (the v*solid kinds:
/// the solid A), with a Managed descriptor (q1priv: a Private one).
static int child_tx(const char *kind, const char *label, const Format *f, uint32_t pitch) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    id<MTLBuffer> buffer = [g.device newBufferWithLength:kBufferLength
                                                 options:MTLResourceStorageModeShared];
    int levels_kind = kind[0] == 'v', solid = levels_kind && strstr(kind, "solid") != NULL;
    fill_content(f, buffer.contents, kBufferLength, TagA, solid);
    int private_desc = !strcmp(kind, "q1priv");
    printf("TX kind=%s dev=%s layer=%s storage=shared desc=%s fmt=%s w=%u h=%u pitch=%u\n", kind,
           label, layer_of(g.device), private_desc ? "private" : "managed", f->name, width_of(f),
           kRows, pitch);
    MTLTextureUsage usage = MTLTextureUsageShaderRead;
    NSUInteger levels = 1;
    if (!strcmp(kind, "p4kernel")) {
        usage |= MTLTextureUsageShaderWrite;
    } else if (!strcmp(kind, "p8rt") || !strcmp(kind, "q2rtfirst")) {
        usage |= MTLTextureUsageRenderTarget;
    } else if (!strncmp(kind, "p6l", 3)) {
        levels = (NSUInteger)(kind[3] - '0');
    } else if (!strncmp(kind, "q4", 2) || !strcmp(kind, "q5make")) {
        levels = kChainLevels;
    } else if (levels_kind) {
        levels = (NSUInteger)(kind[1] - '0');
    }
    id<MTLTexture> t = make_tiled(buffer, f, pitch, usage, levels,
                                  private_desc ? MTLStorageModePrivate : MTLStorageModeManaged);
    if (!t) {
        return 0;
    }
    uint32_t row = width_of(f) * f->bpp;
    if (!strcmp(kind, "p2")) {
        read_both(&g, f, t, pitch, "1-first-use");
        fill(f, buffer.contents, kBufferLength, TagB);
        did_modify_data(t);
        read_both(&g, f, t, pitch, "2-after-B-and-didModifyData");
        fill(f, buffer.contents, kBufferLength, TagD);
        printf("CPU wrote D, no call\n");
        read_both(&g, f, t, pitch, "3-after-D");
    } else if (!strcmp(kind, "p4blit") || !strcmp(kind, "p4kernel") || !strcmp(kind, "p8rt")) {
        read_both(&g, f, t, pitch, "1-first-use");
        gpu_write(&g, f, t, pitch,
                  !strcmp(kind, "p4blit") ? "blit" : !strcmp(kind, "p4kernel") ? "kernel"
                                                                                : "render");
        show_bytes("BUFFER after-write (CPU):", f, buffer.contents, pitch);
        read_both(&g, f, t, pitch, "2-after-write");
        did_modify_data(t);
        read_both(&g, f, t, pitch, "3-after-didModifyData");
        show_bytes("BUFFER after-didModifyData (CPU):", f, buffer.contents, pitch);
    } else if (!strcmp(kind, "p5before") || !strcmp(kind, "p5after")) {
        if (!strcmp(kind, "p5after")) {
            read_both(&g, f, t, pitch, "1-first-use");
            fill(f, buffer.contents, kBufferLength, TagB);
            printf("CPU wrote B, no call\n");
        }
        uint8_t *bytes = calloc(1, row * kRows);
        step("getBytes");
        [t getBytes:bytes
            bytesPerRow:row
             fromRegion:MTLRegionMake2D(0, 0, width_of(f), kRows)
            mipmapLevel:0];
        Read got;
        got.ok = 1;
        got.cb_error = 0;
        for (uint32_t i = 0; i < row * kRows; i++) {
            got.bytes[i] = bytes[i];
        }
        free(bytes);
        char s[160];
        tally(f, &got, 0, pitch, s, sizeof s);
        printf("GETBYTES %s %s\n", kind + 2, s);
        show_bytes("BUFFER now (CPU):", f, buffer.contents, pitch);
        if (!strcmp(kind, "p5after")) {
            read_both(&g, f, t, pitch, "2-after-getBytes");
        }
    } else if (!strcmp(kind, "p7")) {
        id<MTLBuffer> source = [g.device newBufferWithLength:kBufferLength
                                                     options:MTLResourceStorageModeShared];
        fill(f, source.contents, kBufferLength, TagG);
        step("blit-into-buffer");
        Read done = {0};
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be copyFromBuffer:source
                 sourceOffset:0
                     toBuffer:buffer
            destinationOffset:0
                         size:kBufferLength];
        [be endEncoding];
        finish(cb, &done);
        printf("WRITE blit-into-buffer cb=%s\n", done.ok ? "ok" : "error");
        show_bytes("BUFFER after-blit (CPU):", f, buffer.contents, pitch);
        read_both(&g, f, t, pitch, "1-first-use");
    } else if (!strcmp(kind, "p9bare") || !strcmp(kind, "p9used")) {
        fill(f, buffer.contents, kBufferLength, TagB);
        printf("CPU wrote B, no call\n");
        read_held(&g, f, t, pitch, !strcmp(kind, "p9used"));
        read_both(&g, f, t, pitch, "2-direct");
    } else if (!strncmp(kind, "p6l", 3)) {
        read_levels(&g, f, t, pitch);
    } else if (!strcmp(kind, "q1priv")) {
        read_both(&g, f, t, pitch, "1-first-use");
    } else if (!strcmp(kind, "q2rtfirst")) {
        gpu_write(&g, f, t, pitch, "render");
        show_bytes("BUFFER after-render (CPU):", f, buffer.contents, pitch);
        read_both(&g, f, t, pitch, "2-later-pass");
    } else if (!strcmp(kind, "q3run") || !strcmp(kind, "q3commit")) {
        take_timing(&g, f, t, buffer, pitch, !strcmp(kind, "q3commit"));
        read_both(&g, f, t, pitch, "2-after");
    } else if (!strcmp(kind, "q4dmd") || !strcmp(kind, "q4rr")) {
        read_chains(&g, f, t, buffer, pitch, "1-first-use");
        fill(f, buffer.contents, kBufferLength, TagB);
        printf("CPU wrote B, no call\n");
        if (!strcmp(kind, "q4dmd")) {
            did_modify_data(t);
        } else {
            uint8_t c[kRowBytes];
            for (uint32_t i = 0; i < row; i++) {
                c[i] = pattern_byte(f, i, TagC);
            }
            step("replaceRegion");
            [t replaceRegion:MTLRegionMake2D(0, 0, width_of(f), 1)
                 mipmapLevel:0
                   withBytes:c
                 bytesPerRow:row];
            printf("CALL replaceRegion level 0 row 0 with C\n");
        }
        show_bytes("BUFFER now (CPU):", f, buffer.contents, pitch);
        read_chains(&g, f, t, buffer, pitch, "2-after-the-call");
    } else if (!strcmp(kind, "q5make")) {
        fill(f, buffer.contents, kBufferLength, TagB);
        printf("CPU wrote B after the make, no call, before any GPU use\n");
        read_chains(&g, f, t, buffer, pitch, "1-first-use");
    } else if (!strncmp(kind, "o_", 2)) {
        tiled_order(&g, f, t, buffer, pitch, kind);
    } else if (levels_kind) {
        tiled_levels(&g, f, t, buffer, pitch, solid);
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// tiledfmt: a tiled texture of a block-compressed, a depth and a stencil format, of one level and
// of three, what is made and what its levels hold at the first use and after `didModifyData`.

/// A tiledfmt format. A unit is what a level is compared by: a texel, or of BC1_RGBA a block of
/// 4x4 texels.
typedef struct {
    const char *name;
    MTLPixelFormat format;
    uint32_t unit;  // bytes a unit
    uint32_t block; // texels a unit spans along each dimension
} UnitFormat;

static const UnitFormat kUnitFormats[] = {
    {"BC1_RGBA", MTLPixelFormatBC1_RGBA, 8, 4},
    {"Depth32Float", MTLPixelFormatDepth32Float, 4, 1},
    {"Depth16Unorm", MTLPixelFormatDepth16Unorm, 2, 1},
    {"Stencil8", MTLPixelFormatStencil8, 1, 1},
};
enum {
    kUnitFormatCount = sizeof kUnitFormats / sizeof kUnitFormats[0],
    kFmtPitch = 256,
};

static const UnitFormat *unit_format_named(const char *name) {
    for (int i = 0; i < kUnitFormatCount; i++) {
        if (!strcmp(kUnitFormats[i].name, name)) {
            return &kUnitFormats[i];
        }
    }
    return NULL;
}

/// The texture's texels: kRowBytes of units a row (24 Depth32Float texels, 48 Depth16Unorm and
/// BC1_RGBA, 96 Stencil8), kRows high.
static uint32_t fmt_width(const UnitFormat *f) { return kRowBytes / f->unit * f->block; }

/// Level `l`'s texels and units across and down.
static void fmt_level(const UnitFormat *f, uint32_t l, uint32_t *w, uint32_t *h, uint32_t *uw,
                      uint32_t *uh) {
    uint32_t tw = fmt_width(f) >> l, th = (uint32_t)kRows >> l;
    *w = tw ? tw : 1;
    *h = th ? th : 1;
    *uw = (*w + f->block - 1) / f->block;
    *uh = (*h + f->block - 1) / f->block;
}

/// The byte at buffer offset `i` of content `tag` in `f`: Depth32Float's words floats of 2^-5 to 1,
/// the binade by tag (A below 1/16, B below 1/4, C below 1); Depth16Unorm's halves the tag over 13
/// bits of a hash; every other format's bytes the pattern's.
static uint8_t fmt_byte(const UnitFormat *f, uint32_t i, unsigned tag) {
    if (f->format == MTLPixelFormatDepth32Float) {
        uint32_t o = i & ~3u;
        uint32_t w = (uint32_t)(0x3c + tag) << 24 | (mix(o + tag * 0x100000u) & 0x7fffff);
        return (uint8_t)(w >> (8 * (i & 3)));
    }
    if (f->format == MTLPixelFormatDepth16Unorm) {
        uint32_t o = i & ~1u;
        uint32_t h = tag << 13 | (mix(o + tag * 0x100000u) & 0x1fff);
        return (uint8_t)(h >> (8 * (i & 1)));
    }
    return (uint8_t)((tag << 5) | (mix(i) & 0x1f));
}

/// The levels of each tiledfmt read, units packed: [read][level][byte].
static int gTf[2][kChainLevels][kRowBytes * kRows];

/// Whether unit `a` of `x` holds unit `b` of `y`, byte for byte.
static int unit_eq(const UnitFormat *f, const int *x, uint32_t a, const int *y, uint32_t b) {
    for (uint32_t k = 0; k < f->unit; k++) {
        if (x[a * f->unit + k] != y[b * f->unit + k]) {
            return 0;
        }
    }
    return 1;
}

/// Whether unit `a` of `x` holds content `tag`'s bytes at buffer offset `o`.
static int unit_is(const UnitFormat *f, const int *x, uint32_t a, uint32_t o, unsigned tag) {
    for (uint32_t k = 0; k < f->unit; k++) {
        if (x[a * f->unit + k] != fmt_byte(f, o + k, tag)) {
            return 0;
        }
    }
    return 1;
}

/// Unit `a` of `x` as a little-endian number (at most 8 bytes).
static uint64_t unit_value(const UnitFormat *f, const int *x, uint32_t a) {
    uint64_t v = 0;
    for (uint32_t k = 0; k < f->unit; k++) {
        v |= (uint64_t)(uint8_t)x[a * f->unit + k] << (8 * k);
    }
    return v;
}

/// Every level by a blit into a buffer, the blits in one command buffer, into gTf[read]. 0 where
/// the command buffer ended in an error.
static int fmt_read(Gpu *g, const UnitFormat *f, id<MTLTexture> t, int read, const char *name) {
    uint32_t levels = (uint32_t)t.mipmapLevelCount, part = kReadPitch * kRows;
    levels = levels < kChainLevels ? levels : kChainLevels;
    step(name);
    id<MTLBuffer> out = [g->device newBufferWithLength:part * kChainLevels
                                               options:MTLResourceStorageModeShared];
    memset(out.contents, 0xee, part * kChainLevels);
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    for (uint32_t l = 0; l < levels; l++) {
        uint32_t w, h, uw, uh;
        fmt_level(f, l, &w, &h, &uw, &uh);
        [be copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:l
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(w, h, 1)
                        toBuffer:out
               destinationOffset:l * part
          destinationBytesPerRow:kReadPitch
        destinationBytesPerImage:part];
    }
    [be endEncoding];
    Read done = {0};
    if (!finish(cb, &done)) {
        printf("LEVELS %s cb-error(%ld)\n", name, done.cb_error);
        return 0;
    }
    printf("LEVELS %s\n", name);
    for (uint32_t l = 0; l < levels; l++) {
        const uint8_t *b = (const uint8_t *)out.contents + l * part;
        uint32_t w, h, uw, uh;
        fmt_level(f, l, &w, &h, &uw, &uh);
        for (uint32_t y = 0; y < uh; y++) {
            for (uint32_t i = 0; i < uw * f->unit; i++) {
                gTf[read][l][y * uw * f->unit + i] = b[y * kReadPitch + i];
            }
        }
    }
    return 1;
}

/// The 2x2 of `up`'s units (a level `auw` by `auh` units) under unit (x, y), as unit indices, a
/// coordinate past the level above clamped to its last unit.
static void quad_of(uint32_t auw, uint32_t auh, uint32_t x, uint32_t y, uint32_t *q) {
    for (unsigned k = 0; k < 4; k++) {
        uint32_t ax = 2 * x + (k & 1), ay = 2 * y + (k >> 1);
        ax = ax < auw ? ax : auw - 1;
        ay = ay < auh ? ay : auh - 1;
        q[k] = ay * auw + ax;
    }
}

/// Level `l` of read `read`, holding content `tag` at level 0 (A at the make): level 0 against the
/// contents laid at `pitch`; a level below, each unit against every class (zero; a pick of the 2x2
/// of the level above; level 0's unit at the same place; the 2x2 mean of the level above, of a
/// depth or stencil format: rounded half up and down of Depth16Unorm and Stencil8, Depth32Float's
/// within one float step, `box`; the buffer's bytes of the content taken or of A at a start and row
/// that match the most; the same level at the read before), `class` the first every unit holds.
static void fmt_level_line(const UnitFormat *f, int read, uint32_t l, unsigned tag,
                           uint32_t pitch) {
    uint32_t w, h, uw, uh, n;
    fmt_level(f, l, &w, &h, &uw, &uh);
    n = uw * uh;
    const int *got = gTf[read][l];
    if (l == 0) {
        uint32_t at[4] = {0, 0, 0, 0}, zero = 0;
        for (uint32_t y = 0; y < uh; y++) {
            for (uint32_t x = 0; x < uw; x++) {
                zero += unit_value(f, got, y * uw + x) == 0;
                for (unsigned c = TagA; c <= TagC; c++) {
                    at[c] += (uint32_t)unit_is(f, got, y * uw + x, y * pitch + x * f->unit, c);
                }
            }
        }
        printf("LEVEL 0 %ux%u units=%ux%u A=%u B=%u C=%u zero=%u of %u\n", w, h, uw, uh, at[TagA],
               at[TagB], at[TagC], zero, n);
        return;
    }
    uint32_t aw, ah, auw, auh, w0, h0, uw0, uh0;
    fmt_level(f, l - 1, &aw, &ah, &auw, &auh);
    fmt_level(f, 0, &w0, &h0, &uw0, &uh0);
    const int *up = gTf[read][l - 1], *lv0 = gTf[read][0], *prev = read ? gTf[read - 1][l] : NULL;
    int boxed = f->block == 1;
    uint32_t zero = 0, pick[4] = {0, 0, 0, 0}, corner0 = 0, box = 0, box_floor = 0,
             box_round = 0, same = 0;
    for (uint32_t y = 0; y < uh; y++) {
        for (uint32_t x = 0; x < uw; x++) {
            uint32_t i = y * uw + x, q[4];
            quad_of(auw, auh, x, y, q);
            zero += unit_value(f, got, i) == 0;
            for (unsigned k = 0; k < 4; k++) {
                pick[k] += (uint32_t)unit_eq(f, got, i, up, q[k]);
            }
            corner0 += (uint32_t)unit_eq(f, got, i, lv0, y * uw0 + x);
            same += prev && unit_eq(f, got, i, prev, i);
            if (!boxed) {
                continue;
            }
            uint64_t v = unit_value(f, got, i);
            if (f->format == MTLPixelFormatDepth32Float) {
                double mean = 0.0;
                for (unsigned k = 0; k < 4; k++) {
                    uint32_t b = (uint32_t)unit_value(f, up, q[k]);
                    float c;
                    memcpy(&c, &b, 4);
                    mean += (double)c / 4.0;
                }
                uint32_t b = (uint32_t)v;
                float gv, m = (float)mean;
                memcpy(&gv, &b, 4);
                box += fabsf(gv - m) <= fabsf(nextafterf(m, 2.0f) - m);
                box_round += gv == m;
            } else {
                uint64_t sum = 0;
                for (unsigned k = 0; k < 4; k++) {
                    sum += unit_value(f, up, q[k]);
                }
                box += v * 4 + 4 >= sum && v * 4 <= sum + 4;
                box_floor += v == sum / 4;
                box_round += v == (sum + 2) / 4;
            }
        }
    }
    // The buffer's bytes: starts at 0 and after the levels above at each of three rows; rows
    // `pitch`, `pitch` halved per level, or packed.
    uint32_t starts[4] = {0, 0, 0, 0};
    for (uint32_t k = 0; k < l; k++) {
        uint32_t kw, kh, kuw, kuh;
        fmt_level(f, k, &kw, &kh, &kuw, &kuh);
        starts[1] += pitch * kuh;
        starts[2] += kuw * f->unit * kuh;
        starts[3] += (pitch >> k) * kuh;
    }
    const uint32_t rows[] = {pitch, pitch >> l, uw * f->unit};
    unsigned tags[2] = {tag, TagA};
    uint32_t best[2] = {0, 0}, best_start[2] = {0, 0}, best_row[2] = {0, 0};
    for (unsigned t = 0; t < 2; t++) {
        for (unsigned a = 0; a < 4; a++) {
            for (unsigned r = 0; r < 3; r++) {
                uint32_t m = 0;
                for (uint32_t y = 0; y < uh; y++) {
                    for (uint32_t x = 0; x < uw; x++) {
                        uint32_t o = starts[a] + y * rows[r] + x * f->unit;
                        m += (uint32_t)unit_is(f, got, y * uw + x, o, tags[t]);
                    }
                }
                if (m > best[t]) {
                    best[t] = m;
                    best_start[t] = starts[a];
                    best_row[t] = rows[r];
                }
            }
        }
    }
    char buf_taken[8];
    snprintf(buf_taken, sizeof buf_taken, "buf-%s", kTagNames[tag]);
    const char *names[] = {"zero",    "prev", "pick-TL", "pick-TR", "pick-BL",
                           "pick-BR", "corner0", "box",  buf_taken, "buf-A"};
    uint32_t counts[] = {zero,    prev ? same : 0, pick[0], pick[1], pick[2],
                         pick[3], corner0,         box,     best[0], best[1]};
    const char *word = "other";
    for (unsigned k = 0; k < sizeof counts / sizeof counts[0]; k++) {
        if (counts[k] == n) {
            word = names[k];
            break;
        }
    }
    char prevs[24] = "";
    if (prev) {
        snprintf(prevs, sizeof prevs, " prev=%u", same);
    }
    printf("LEVEL %u %ux%u units=%ux%u class=%s | zero=%u TL=%u TR=%u BL=%u BR=%u corner0=%u "
           "box=%u box-floor=%u box-round=%u %s=%u(start=%u,row=%u) buf-A=%u(start=%u,row=%u)%s "
           "of %u\n",
           l, w, h, uw, uh, word, zero, pick[0], pick[1], pick[2], pick[3], corner0, box,
           box_floor, box_round, buf_taken, best[0], best_start[0], best_row[0], best[1],
           best_start[1], best_row[1], prevs, n);
    const uint32_t xs[2] = {0, uw - 1}, ys[2] = {0, uh - 1};
    for (unsigned s = 0; s < 2; s++) {
        uint32_t x = xs[s], y = ys[s], q[4];
        quad_of(auw, auh, x, y, q);
        printf("SAMPLE %u (%u,%u)=0x%0*llx", l, x, y, (int)(2 * f->unit),
               (unsigned long long)unit_value(f, got, y * uw + x));
        for (unsigned k = 0; k < 4; k++) {
            printf(" %s=0x%0*llx", kPickNames[k], (int)(2 * f->unit),
                   (unsigned long long)unit_value(f, up, q[k]));
        }
        printf("\n");
    }
}

/// A tiledfmt case: a tiled texture of `levels` levels in `f` over a Shared buffer holding A, a
/// descriptor of `desc` (managed or private), rows kFmtPitch apart, ShaderRead; B written by the
/// CPU before any GPU use; read 1 (the first use); C written and `didModifyData`; read 2.
static int child_tiledfmt(const char *label, const UnitFormat *f, NSUInteger levels,
                          const char *desc) {
    Gpu g;
    if (!gpu_open(label, &g)) {
        return 1;
    }
    id<MTLBuffer> buffer = [g.device newBufferWithLength:kBufferLength
                                                 options:MTLResourceStorageModeShared];
    uint8_t *bytes = buffer.contents;
    for (uint32_t i = 0; i < kBufferLength; i++) {
        bytes[i] = fmt_byte(f, i, TagA);
    }
    printf("TF levels=%lu dev=%s layer=%s storage=shared desc=%s fmt=%s w=%u h=%u pitch=%u\n",
           (unsigned long)levels, label, layer_of(g.device), desc, f->name, fmt_width(f), kRows,
           kFmtPitch);
    MTLTextureDescriptor *d =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f->format
                                                           width:fmt_width(f)
                                                          height:kRows
                                                       mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = storage_named(desc);
    d.mipmapLevelCount = levels;
    id<MTLTexture> t = make_tiled_from(buffer, d, kFmtPitch);
    if (!t) {
        return 0;
    }
    uint32_t count = (uint32_t)t.mipmapLevelCount;
    count = count < kChainLevels ? count : kChainLevels;
    for (uint32_t i = 0; i < kBufferLength; i++) {
        bytes[i] = fmt_byte(f, i, TagB);
    }
    printf("CPU wrote B after the make, no call, before any GPU use\n");
    if (!fmt_read(&g, f, t, 0, "1-first-use")) {
        return 0;
    }
    for (uint32_t l = 0; l < count; l++) {
        fmt_level_line(f, 0, l, TagB, kFmtPitch);
    }
    for (uint32_t i = 0; i < kBufferLength; i++) {
        bytes[i] = fmt_byte(f, i, TagC);
    }
    printf("CPU wrote C\n");
    did_modify_data(t);
    if (!fmt_read(&g, f, t, 1, "2-after-C-and-didModifyData")) {
        return 0;
    }
    for (uint32_t l = 0; l < count; l++) {
        fmt_level_line(f, 1, l, TagC, kFmtPitch);
    }
    return 0;
}

static int child(int argc, char **argv) {
    catch_fatal_signals();
    alarm(kChildSeconds);
    if (argc >= 3 && !strcmp(argv[1], "align")) {
        return child_align(argv[2]);
    }
    if (argc >= 6 && !strcmp(argv[1], "buftex") && format_named(argv[3])) {
        return child_buftex(argv[2], format_named(argv[3]), (uint32_t)atoi(argv[4]),
                            (uint32_t)atoi(argv[5]));
    }
    if (argc >= 6 && !strcmp(argv[1], "devtex") && format_named(argv[3])) {
        return child_devtex(argv[2], format_named(argv[3]), (uint32_t)atoi(argv[4]), argv[5]);
    }
    if (argc >= 9 && !strcmp(argv[1], "tiled") && format_named(argv[6])) {
        return child_tiled(argv[2], argv[3], argv[4], argv[5], format_named(argv[6]),
                           (uint32_t)atoi(argv[7]), argv[8]);
    }
    if (argc >= 7 && !strcmp(argv[1], "tiledmake") && format_named(argv[4])) {
        return child_tiledmake(argv[2], argv[3], format_named(argv[4]), (uint32_t)atoi(argv[5]),
                               argv[6]);
    }
    if (argc >= 7 && !strcmp(argv[1], "tiledpriv") && format_named(argv[5])) {
        return child_tiledpriv(argv[2], argv[3], argv[4], format_named(argv[5]),
                               (uint32_t)atoi(argv[6]));
    }
    if (argc >= 6 && !strcmp(argv[1], "tx") && format_named(argv[4])) {
        return child_tx(argv[2], argv[3], format_named(argv[4]), (uint32_t)atoi(argv[5]));
    }
    if (argc >= 5 && !strcmp(argv[1], "ti") && format_named(argv[3])) {
        return child_tiledint(argv[2], format_named(argv[3]), (NSUInteger)atoi(argv[4]));
    }
    if (argc >= 6 && !strcmp(argv[1], "tf") && unit_format_named(argv[3])) {
        return child_tiledfmt(argv[2], unit_format_named(argv[3]), (NSUInteger)atoi(argv[4]),
                              argv[5]);
    }
    printf("BADCASE\n");
    return 2;
}

// ---------------------------------------------------------------------------------------------
// The parent: every case, each in a spawned child.

static char gSelf[4096];
static int gCases, gEnded, gTimeouts;
/// The case after which nothing more runs: the first whose command buffer ended in an error, whose
/// child timed out or whose Metal words name a GPU fault (0 while none has).
static int gStopAt, gSkipped;

/// The environment of a child: this one's without MTL_DEBUG_LAYER*, with MTL_DEBUG_LAYER=1 for a
/// case run under validation.
static char **child_environment(int validation) {
    size_t n = 0;
    while (environ[n]) {
        n++;
    }
    char **env = calloc(n + 2, sizeof *env);
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (strncmp(environ[i], "MTL_DEBUG_LAYER", 15) != 0) {
            env[k++] = environ[i];
        }
    }
    if (validation) {
        env[k++] = "MTL_DEBUG_LAYER=1";
    }
    env[k] = NULL;
    return env;
}

typedef struct {
    char out[32768];
    size_t out_n;
    char err[32768];
    size_t err_n;
    int status;
    int timed_out;
    int spawned;
} Child;

static void drain(int fd, char *buf, size_t cap, size_t *n, int *open) {
    char tmp[4096];
    ssize_t got = read(fd, tmp, sizeof tmp);
    if (got <= 0) {
        *open = 0;
        return;
    }
    size_t room = cap - 1 - *n;
    size_t take = (size_t)got < room ? (size_t)got : room;
    memcpy(buf + *n, tmp, take);
    *n += take;
    buf[*n] = 0;
}

static void spawn_child(char *const *argv, int validation, Child *c) {
    memset(c, 0, sizeof *c);
    int po[2], pe[2];
    if (pipe(po) || pipe(pe)) {
        return;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, po[1], 1);
    posix_spawn_file_actions_adddup2(&fa, pe[1], 2);
    posix_spawn_file_actions_addclose(&fa, po[0]);
    posix_spawn_file_actions_addclose(&fa, pe[0]);
    posix_spawn_file_actions_addclose(&fa, po[1]);
    posix_spawn_file_actions_addclose(&fa, pe[1]);
    char **env = child_environment(validation);
    pid_t pid;
    int rc = posix_spawn(&pid, gSelf, &fa, NULL, argv, env);
    posix_spawn_file_actions_destroy(&fa);
    free(env);
    close(po[1]);
    close(pe[1]);
    if (rc != 0) {
        close(po[0]);
        close(pe[0]);
        return;
    }
    c->spawned = 1;
    int open_out = 1, open_err = 1;
    time_t deadline = time(NULL) + kChildSeconds + 5;
    while (open_out || open_err) {
        struct pollfd fds[2] = {{po[0], POLLIN, 0}, {pe[0], POLLIN, 0}};
        long left = (long)(deadline - time(NULL));
        if (left <= 0) {
            kill(pid, SIGKILL);
            c->timed_out = 1;
            break;
        }
        int ready = poll(fds, 2, (int)(left * 1000));
        if (ready < 0) {
            continue;
        }
        if (open_out && (fds[0].revents & (POLLIN | POLLHUP))) {
            drain(po[0], c->out, sizeof c->out, &c->out_n, &open_out);
        }
        if (open_err && (fds[1].revents & (POLLIN | POLLHUP))) {
            drain(pe[0], c->err, sizeof c->err, &c->err_n, &open_err);
        }
    }
    close(po[0]);
    close(pe[0]);
    waitpid(pid, &c->status, 0);
}

/// Metal's words from a child's standard error: printable ASCII, lines joined by ` | `, paths
/// cut to `<path>`, the validation banner and our signal line left out.
static void metal_words(const char *err, char *out, size_t cap) {
    size_t n = 0;
    out[0] = 0;
    const char *line = err;
    while (*line && n + 8 < cap) {
        const char *end = strchr(line, '\n');
        size_t len = end ? (size_t)(end - line) : strlen(line);
        int skip = len == 0 || (len >= 7 && !strncmp(line, "SIGNAL ", 7)) ||
                   memmem(line, len, "Metal API Validation Enabled", 28) != NULL;
        if (!skip) {
            if (n) {
                n += (size_t)snprintf(out + n, cap - n, " | ");
            }
            for (size_t i = 0; i < len && n + 8 < cap; i++) {
                char ch = line[i];
                if (ch == '/' && (!strncmp(line + i, "/Users/", 7) ||
                                  !strncmp(line + i, "/var/", 5) ||
                                  !strncmp(line + i, "/private/", 9))) {
                    n += (size_t)snprintf(out + n, cap - n, "<path>");
                    while (i + 1 < len && line[i + 1] != ' ' && line[i + 1] != '\'' &&
                           line[i + 1] != '`') {
                        i++;
                    }
                    continue;
                }
                out[n++] = (ch >= 0x20 && ch < 0x7f && ch != '"') ? ch : ' ';
            }
            out[n] = 0;
        }
        if (!end) {
            break;
        }
        line = end + 1;
    }
    if (n + 8 >= cap) {
        snprintf(out + cap - 8, 8, " ...");
    }
}

/// Runs one case and prints the child's lines, then an END line.
static void run_case(const char *what, int validation, char *const *argv) {
    if (gStopAt) {
        gSkipped++;
        return;
    }
    int id = ++gCases;
    printf("CASE %d %s val=%s\n", id, what, validation ? "on" : "off");
    fflush(stdout);
    static Child c;
    spawn_child(argv, validation, &c);
    char last[64] = "-";
    const char *line = c.out;
    while (*line) {
        const char *end = strchr(line, '\n');
        size_t len = end ? (size_t)(end - line) : strlen(line);
        if (len > 5 && !strncmp(line, "STEP ", 5)) {
            snprintf(last, sizeof last, "%.*s", (int)(len - 5), line + 5);
        } else if (len) {
            printf("  %.*s\n", (int)len, line);
        }
        if (!end) {
            break;
        }
        line = end + 1;
    }
    char status[32];
    if (!c.spawned) {
        snprintf(status, sizeof status, "no-spawn");
    } else if (c.timed_out) {
        snprintf(status, sizeof status, "timeout");
        gTimeouts++;
    } else if (WIFSIGNALED(c.status)) {
        snprintf(status, sizeof status, "signal:%d", WTERMSIG(c.status));
    } else if (WEXITSTATUS(c.status) > 128) {
        snprintf(status, sizeof status, "ended-by-signal:%d", WEXITSTATUS(c.status) - 128);
    } else {
        snprintf(status, sizeof status, "exit:%d", WEXITSTATUS(c.status));
    }
    int ok = c.spawned && !c.timed_out && WIFEXITED(c.status) && WEXITSTATUS(c.status) == 0;
    gEnded += !ok;
    char words[600];
    metal_words(c.err, words, sizeof words);
    const char *banner = strstr(c.err, "Metal API Validation Enabled") ? "yes" : "no";
    printf("END %d status=%s step=%s banner=%s%s%s%s\n", id, status, ok ? "done" : last, banner,
           words[0] ? " metal=\"" : "", words, words[0] ? "\"" : "");
    if (strstr(c.out, "cb-error(") || strstr(c.out, "cb=error") || c.timed_out ||
        strstr(c.err, "IOAF") ||
        strstr(c.err, "GPU Restart") || strstr(c.err, "PageFault")) {
        gStopAt = id;
        printf("STOP after case %d: a GPU error or a timeout; no further case runs\n", id);
    }
    fflush(stdout);
}

static uint32_t gAlign[2][5];

/// The alignment a case is built on where the align child gave none: 256.
static void default_alignments(void) {
    for (int d = 0; d < 2; d++) {
        for (int i = 0; i < kFormatCount; i++) {
            gAlign[d][i] = 256;
        }
    }
}

static void note_alignment(const char *line) {
    char dev[16], fmt[32];
    unsigned long linear = 0, texbuf = 0;
    if (sscanf(line, "ALIGN dev=%15s fmt=%31s linear=%lu texbuf=%lu", dev, fmt, &linear, &texbuf) ==
            4 &&
        linear) {
        for (int d = 0; d < 2; d++) {
            for (int i = 0; i < kFormatCount; i++) {
                if (!strcmp(dev, kLabels[d]) && !strcmp(fmt, kFormats[i].name)) {
                    gAlign[d][i] = (uint32_t)linear;
                }
            }
        }
    }
}

static void run_align(int d) {
    char *argv[] = {gSelf, "--child", "align", (char *)kLabels[d], NULL};
    int id = ++gCases;
    printf("CASE %d align dev=%s val=off\n", id, kLabels[d]);
    static Child c;
    spawn_child(argv, 0, &c);
    const char *line = c.out;
    while (*line) {
        const char *end = strchr(line, '\n');
        size_t len = end ? (size_t)(end - line) : strlen(line);
        char one[256];
        snprintf(one, sizeof one, "%.*s", (int)len, line);
        if (!strncmp(one, "ALIGN ", 6)) {
            note_alignment(one);
            printf("  %s\n", one);
        }
        if (!end) {
            break;
        }
        line = end + 1;
    }
    int ok = c.spawned && !c.timed_out && WIFEXITED(c.status) && WEXITSTATUS(c.status) == 0;
    gEnded += !ok;
    printf("END %d status=%s\n", id, ok ? "exit:0" : "abnormal");
}

/// The rows a case is run at: 96, 128, 192 and 256, and the row rounded up to the alignment.
static int rows_for(uint32_t align, uint32_t *rows) {
    uint32_t base[] = {kRowBytes, 128, 192, 256};
    int n = 0;
    for (unsigned i = 0; i < 4; i++) {
        rows[n++] = base[i];
    }
    uint32_t control = (kRowBytes + align - 1) / align * align;
    int seen = 0;
    for (int i = 0; i < n; i++) {
        seen |= rows[i] == control;
    }
    if (!seen) {
        rows[n++] = control;
    }
    return n;
}

static const char *const kGroups[] = {"align",      "buftex",       "devtex",     "tiled",
                                      "tiledmake",  "tiledpriv",    "tiledx",     "tiledtake",
                                      "tiledorder", "tiledmanaged", "tiledlevels", "tiledint",
                                      "tiledfmt"};
enum { kGroupCount = sizeof kGroups / sizeof kGroups[0] };
static int gWanted[kGroupCount];

static int wants(const char *group) {
    for (int i = 0; i < kGroupCount; i++) {
        if (!strcmp(kGroups[i], group)) {
            return gWanted[i];
        }
    }
    return 0;
}

/// The groups named on the command line, or every group where none is.
static int choose_groups(int argc, char **argv) {
    for (int i = 0; i < kGroupCount; i++) {
        gWanted[i] = argc < 2;
    }
    for (int a = 1; a < argc; a++) {
        int known = 0;
        for (int i = 0; i < kGroupCount; i++) {
            if (!strcmp(argv[a], kGroups[i])) {
                gWanted[i] = known = 1;
            }
        }
        if (!known) {
            printf("unknown group %s (align buftex devtex tiled tiledmake tiledpriv tiledx "
                   "tiledtake tiledorder tiledmanaged tiledlevels tiledint tiledfmt)\n",
                   argv[a]);
            return 0;
        }
    }
    return 1;
}

static int parent(int argc, char **argv) {
    alarm(kParentSeconds);
    if (!choose_groups(argc, argv)) {
        return 2;
    }
    uint32_t size = sizeof gSelf;
    if (_NSGetExecutablePath(gSelf, &size) != 0) {
        printf("no executable path\n");
        return 1;
    }
    time_t start = time(NULL);
    printf("PROBE linear_texture_pitches 2 groups:");
    for (int i = 0; i < kGroupCount; i++) {
        printf("%s%s", gWanted[i] ? " " : "", gWanted[i] ? kGroups[i] : "");
    }
    printf("\n");
    // The devices, by their flags; held for the whole run so the discrete GPU stays powered.
    NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
    int found[2] = {0, 0};
    for (id<MTLDevice> d in all) {
        const char *label = d.lowPower ? "UHD630" : (!d.removable ? "5300M" : "other");
        int expected = !strcmp(label, "UHD630")  ? [d.name containsString:@"630"]
                       : !strcmp(label, "5300M") ? [d.name containsString:@"5300M"]
                                                 : 0;
        printf("DEVICE label=%s lowPower=%d removable=%d headless=%d unifiedMemory=%d "
               "name_check=%s\n",
               label, d.lowPower, d.removable, d.headless, d.hasUnifiedMemory,
               expected ? "yes" : "no");
        found[0] += !strcmp(label, "5300M");
        found[1] += !strcmp(label, "UHD630");
    }
    if (found[0] > 1 || found[1] > 1 || found[0] + found[1] == 0) {
        printf("STOP: expected at most one 5300M-labelled and one UHD630-labelled device, "
               "found %d and %d\n",
               found[0], found[1]);
        return 1;
    }
    for (int d = 0; d < 2; d++) {
        if (!found[d]) {
            printf("SKIP dev=%s: no such device, its cases do not run\n", kLabels[d]);
        }
    }
    fflush(stdout);
    default_alignments();
    for (int d = 0; d < 2; d++) {
        if (found[d] && wants("align")) {
            run_align(d);
        }
    }
    char a[8][32];
    for (int validation = 0; validation < 2 && wants("buftex"); validation++) {
        for (int d = 0; d < 2; d++) {
            for (int i = 0; i < kFormatCount && found[d]; i++) {
                uint32_t rows[5];
                int n = rows_for(gAlign[d][i], rows);
                uint32_t control = (kRowBytes + gAlign[d][i] - 1) / gAlign[d][i] * gAlign[d][i];
                for (int r = 0; r <= n; r++) {
                    uint32_t off = r < n ? 0 : 64;
                    uint32_t pitch = r < n ? rows[r] : control;
                    snprintf(a[0], 32, "%u", off);
                    snprintf(a[1], 32, "%u", pitch);
                    char *argv[] = {gSelf,   "--child", "buftex", (char *)kLabels[d],
                                    (char *)kFormats[i].name, a[0], a[1], NULL};
                    char what[128];
                    snprintf(what, sizeof what, "buftex dev=%s fmt=%s off=%u pitch=%u",
                             kLabels[d], kFormats[i].name, off, pitch);
                    run_case(what, validation, argv);
                }
            }
        }
    }
    for (int validation = 0; validation < 2 && wants("devtex"); validation++) {
        for (int d = 0; d < 2; d++) {
            for (int i = 0; i < kFormatCount && found[d]; i++) {
                uint32_t rows[5];
                int n = rows_for(gAlign[d][i], rows);
                for (int r = 0; r < n; r++) {
                    for (int how = 0; how < 2; how++) {
                        const char *fill_how = how ? "blit" : "replace";
                        snprintf(a[1], 32, "%u", rows[r]);
                        char *argv[] = {gSelf,     "--child", "devtex", (char *)kLabels[d],
                                        (char *)kFormats[i].name, a[1], (char *)fill_how, NULL};
                        char what[128];
                        snprintf(what, sizeof what, "devtex dev=%s fmt=%s pitch=%u fill=%s",
                                 kLabels[d], kFormats[i].name, rows[r], fill_how);
                        run_case(what, validation, argv);
                    }
                }
            }
        }
    }
    // The tiled form's copy: the 5300M over Shared and Managed buffers, the UHD 630 over Shared,
    // each with the descriptor of the buffer's mode; and over a Shared buffer with a Managed
    // descriptor (the mode the validation layer asks of the tiled form), the tiled shapes alone.
    const struct {
        int device;
        const char *storage;
        const char *desc;
    } places[] = {{0, "shared", "shared"},
                  {0, "managed", "managed"},
                  {1, "shared", "shared"},
                  {0, "shared", "managed"},
                  {1, "shared", "managed"}};
    const struct {
        const char *form;
        int format;
        int aligned;
    } shapes[] = {{"tiled", 2, 1}, {"tiled", 0, 0}, {"public", 2, 1}};
    for (unsigned p = 0; p < sizeof places / sizeof places[0] && wants("tiled"); p++) {
        for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
            int d = places[p].device, i = shapes[s].format;
            if (!found[d] ||
                (strcmp(places[p].storage, places[p].desc) && strcmp(shapes[s].form, "tiled"))) {
                continue;
            }
            uint32_t align = gAlign[d][i];
            uint32_t pitch =
                shapes[s].aligned ? (kRowBytes + align - 1) / align * align : kRowBytes;
            const char *calls[] = {"modrange", "moddata", "replace"};
            for (unsigned k = strcmp(places[p].storage, "managed") ? 1 : 0; k < 3; k++) {
                snprintf(a[1], 32, "%u", pitch);
                char *argv[] = {gSelf,
                                "--child",
                                "tiled",
                                (char *)kLabels[d],
                                (char *)places[p].storage,
                                (char *)places[p].desc,
                                (char *)shapes[s].form,
                                (char *)kFormats[i].name,
                                a[1],
                                (char *)calls[k],
                                NULL};
                char what[160];
                snprintf(what, sizeof what,
                         "tiled dev=%s storage=%s desc=%s form=%s fmt=%s pitch=%u call=%s",
                         kLabels[d], places[p].storage, places[p].desc, shapes[s].form,
                         kFormats[i].name, pitch, calls[k]);
                run_case(what, 0, argv);
            }
        }
    }
    // The tiled form's make against its first use, over a Shared buffer, and the tiled and public
    // forms over a Private buffer: both devices, validation off and on.
    for (int validation = 0; validation < 2; validation++) {
        for (int d = 0; d < 2; d++) {
            for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0] && found[d]; s++) {
                int i = shapes[s].format;
                uint32_t align = gAlign[d][i];
                uint32_t pitch =
                    shapes[s].aligned ? (kRowBytes + align - 1) / align * align : kRowBytes;
                snprintf(a[1], 32, "%u", pitch);
                char what[160];
                const char *calls[] = {"none", "moddata"};
                const char *descs[] = {"shared", "managed"};
                int tiled = !strcmp(shapes[s].form, "tiled");
                for (unsigned e = 0; e < 2 && wants("tiledmake") && tiled; e++) {
                    for (unsigned k = 0; k < 2; k++) {
                        char *argv[] = {gSelf,
                                        "--child",
                                        "tiledmake",
                                        (char *)kLabels[d],
                                        (char *)descs[e],
                                        (char *)kFormats[i].name,
                                        a[1],
                                        (char *)calls[k],
                                        NULL};
                        snprintf(what, sizeof what,
                                 "tiledmake dev=%s desc=%s fmt=%s pitch=%u call=%s", kLabels[d],
                                 descs[e], kFormats[i].name, pitch, calls[k]);
                        run_case(what, validation, argv);
                    }
                }
                // Over a Private buffer: the tiled shapes with a Private and a Managed descriptor,
                // the public form with a Private one.
                const char *private_descs[] = {"private", "managed"};
                for (unsigned e = 0; e < (tiled ? 2u : 1u) && wants("tiledpriv"); e++) {
                    char *argv[] = {gSelf,
                                    "--child",
                                    "tiledpriv",
                                    (char *)kLabels[d],
                                    (char *)shapes[s].form,
                                    (char *)private_descs[e],
                                    (char *)kFormats[i].name,
                                    a[1],
                                    NULL};
                    snprintf(what, sizeof what, "tiledpriv dev=%s form=%s desc=%s fmt=%s pitch=%u",
                             kLabels[d], shapes[s].form, private_descs[e], kFormats[i].name,
                             pitch);
                    run_case(what, validation, argv);
                }
            }
        }
    }
    // tiledx: the tiled form's valid shape (a Shared buffer, a Managed descriptor), both devices,
    // the two tiled shapes; the GPU writes (p4, p8) also under validation.
    const char *tx_kinds[] = {"p4blit",  "p4kernel", "p8rt",   "p2",   "p5before", "p5after",
                              "p7",      "p9bare",   "p9used", "p6l2", "p6l3"};
    for (int validation = 0; validation < 2 && wants("tiledx"); validation++) {
        for (int d = 0; d < 2; d++) {
            for (unsigned s = 0; s < 2 && found[d]; s++) {
                int i = shapes[s].format;
                uint32_t align = gAlign[d][i];
                uint32_t pitch =
                    shapes[s].aligned ? (kRowBytes + align - 1) / align * align : kRowBytes;
                snprintf(a[1], 32, "%u", pitch);
                for (unsigned k = 0; k < sizeof tx_kinds / sizeof tx_kinds[0]; k++) {
                    if (validation && k > 2) {
                        break;
                    }
                    char *argv[] = {gSelf,
                                    "--child",
                                    "tx",
                                    (char *)tx_kinds[k],
                                    (char *)kLabels[d],
                                    (char *)kFormats[i].name,
                                    a[1],
                                    NULL};
                    char what[160];
                    snprintf(what, sizeof what, "tiledx %s dev=%s fmt=%s pitch=%u", tx_kinds[k],
                             kLabels[d], kFormats[i].name, pitch);
                    run_case(what, validation, argv);
                }
            }
        }
    }
    // tiledtake: when the tiled form takes the bytes, and its lower levels; both devices, the two
    // tiled shapes; the Private descriptor (q1priv) also under validation.
    const char *tt_kinds[] = {"q3run",  "q3commit",  "q4dmd", "q4rr",
                              "q5make", "q2rtfirst", "q1priv"};
    for (int validation = 0; validation < 2 && wants("tiledtake"); validation++) {
        for (int d = 0; d < 2; d++) {
            for (unsigned s = 0; s < 2 && found[d]; s++) {
                int i = shapes[s].format;
                uint32_t align = gAlign[d][i];
                uint32_t pitch =
                    shapes[s].aligned ? (kRowBytes + align - 1) / align * align : kRowBytes;
                snprintf(a[1], 32, "%u", pitch);
                for (unsigned k = 0; k < sizeof tt_kinds / sizeof tt_kinds[0]; k++) {
                    if (validation && strcmp(tt_kinds[k], "q1priv")) {
                        continue;
                    }
                    char *argv[] = {gSelf,
                                    "--child",
                                    "tx",
                                    (char *)tt_kinds[k],
                                    (char *)kLabels[d],
                                    (char *)kFormats[i].name,
                                    a[1],
                                    NULL};
                    char what[160];
                    snprintf(what, sizeof what, "tiledtake %s dev=%s fmt=%s pitch=%u",
                             tt_kinds[k], kLabels[d], kFormats[i].name, pitch);
                    run_case(what, validation, argv);
                }
            }
        }
    }
    // tiledorder: a GPU write of the buffer before the first use, and a use encoded before the
    // CPU's write and `didModifyData`; both devices, the two tiled shapes, validation off.
    const char *to_kinds[] = {"o_a_same",      "o_a_apart",   "o_b_encfirst",
                              "o_b_callfirst", "o_c_midwait", "o_c_waitfirst"};
    for (int d = 0; d < 2 && wants("tiledorder"); d++) {
        for (unsigned s = 0; s < 2 && found[d]; s++) {
            int i = shapes[s].format;
            uint32_t align = gAlign[d][i];
            uint32_t pitch =
                shapes[s].aligned ? (kRowBytes + align - 1) / align * align : kRowBytes;
            snprintf(a[1], 32, "%u", pitch);
            for (unsigned k = 0; k < sizeof to_kinds / sizeof to_kinds[0]; k++) {
                char *argv[] = {gSelf,
                                "--child",
                                "tx",
                                (char *)to_kinds[k],
                                (char *)kLabels[d],
                                (char *)kFormats[i].name,
                                a[1],
                                NULL};
                char what[160];
                snprintf(what, sizeof what, "tiledorder %s dev=%s fmt=%s pitch=%u", to_kinds[k],
                         kLabels[d], kFormats[i].name, pitch);
                run_case(what, 0, argv);
            }
        }
    }
    // tiledmanaged: the tiled form over a Managed buffer and over a Shared one, each with a
    // Managed and with a Shared descriptor; both devices, the two tiled shapes, validation off.
    const char *tm_modes[] = {"managed", "shared"};
    for (int d = 0; d < 2 && wants("tiledmanaged"); d++) {
        for (unsigned s = 0; s < 2 && found[d]; s++) {
            int i = shapes[s].format;
            uint32_t align = gAlign[d][i];
            uint32_t pitch =
                shapes[s].aligned ? (kRowBytes + align - 1) / align * align : kRowBytes;
            snprintf(a[1], 32, "%u", pitch);
            for (unsigned b = 0; b < 2; b++) {
                for (unsigned e = 0; e < 2; e++) {
                    char *argv[] = {gSelf,
                                    "--child",
                                    "tiled",
                                    (char *)kLabels[d],
                                    (char *)tm_modes[b],
                                    (char *)tm_modes[e],
                                    "tiled",
                                    (char *)kFormats[i].name,
                                    a[1],
                                    "moddata",
                                    NULL};
                    char what[160];
                    snprintf(what, sizeof what,
                             "tiledmanaged dev=%s storage=%s desc=%s fmt=%s pitch=%u", kLabels[d],
                             tm_modes[b], tm_modes[e], kFormats[i].name, pitch);
                    run_case(what, 0, argv);
                }
            }
        }
    }
    // tiledlevels: a tiled texture of two and of three levels, in the conformance case's solid
    // contents and in the patterns; both devices, the two tiled shapes, validation off.
    const char *tl_kinds[] = {"v2solid", "v3solid", "v2pattern", "v3pattern"};
    for (int d = 0; d < 2 && wants("tiledlevels"); d++) {
        for (unsigned s = 0; s < 2 && found[d]; s++) {
            int i = shapes[s].format;
            uint32_t align = gAlign[d][i];
            uint32_t pitch =
                shapes[s].aligned ? (kRowBytes + align - 1) / align * align : kRowBytes;
            snprintf(a[1], 32, "%u", pitch);
            for (unsigned k = 0; k < sizeof tl_kinds / sizeof tl_kinds[0]; k++) {
                char *argv[] = {gSelf,
                                "--child",
                                "tx",
                                (char *)tl_kinds[k],
                                (char *)kLabels[d],
                                (char *)kFormats[i].name,
                                a[1],
                                NULL};
                char what[160];
                snprintf(what, sizeof what, "tiledlevels %s dev=%s fmt=%s pitch=%u", tl_kinds[k],
                         kLabels[d], kFormats[i].name, pitch);
                run_case(what, 0, argv);
            }
        }
    }
    // tiledint: a tiled texture of two and of three levels in RGBA8Uint, R32Uint and RGB9E5Float;
    // both devices, validation off, then on.
    const char *ti_levels[] = {"2", "3"};
    for (int validation = 0; validation < 2 && wants("tiledint"); validation++) {
        for (int d = 0; d < 2; d++) {
            for (int i = 0; i < kIntFormatCount && found[d]; i++) {
                for (unsigned k = 0; k < 2; k++) {
                    char *argv[] = {gSelf,
                                    "--child",
                                    "ti",
                                    (char *)kLabels[d],
                                    (char *)kIntFormats[i].name,
                                    (char *)ti_levels[k],
                                    NULL};
                    char what[160];
                    snprintf(what, sizeof what, "tiledint l%s dev=%s fmt=%s", ti_levels[k],
                             kLabels[d], kIntFormats[i].name);
                    run_case(what, validation, argv);
                }
            }
        }
    }
    // tiledfmt: a tiled texture of one and of three levels in BC1_RGBA, Depth32Float, Depth16Unorm
    // and Stencil8, with a Managed and with a Private descriptor; both devices, validation off,
    // then on.
    const char *tf_levels[] = {"1", "3"}, *tf_descs[] = {"managed", "private"};
    for (int validation = 0; validation < 2 && wants("tiledfmt"); validation++) {
        for (int d = 0; d < 2; d++) {
            for (int i = 0; i < kUnitFormatCount && found[d]; i++) {
                for (unsigned k = 0; k < 2; k++) {
                    for (unsigned m = 0; m < 2; m++) {
                        char *argv[] = {gSelf,
                                        "--child",
                                        "tf",
                                        (char *)kLabels[d],
                                        (char *)kUnitFormats[i].name,
                                        (char *)tf_levels[k],
                                        (char *)tf_descs[m],
                                        NULL};
                        char what[160];
                        snprintf(what, sizeof what, "tiledfmt l%s dev=%s fmt=%s desc=%s",
                                 tf_levels[k], kLabels[d], kUnitFormats[i].name, tf_descs[m]);
                        run_case(what, validation, argv);
                    }
                }
            }
        }
    }
    printf("DONE cases=%d abnormal=%d timeouts=%d stopped-at=%d skipped=%d seconds=%ld\n", gCases,
           gEnded, gTimeouts, gStopAt, gSkipped, (long)(time(NULL) - start));
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        if (argc >= 2 && !strcmp(argv[1], "--child")) {
            return child(argc - 1, argv + 1);
        }
        return parent(argc, argv);
    }
}
