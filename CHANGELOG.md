# Changelog

## 0.2.0

A full rewrite: nothing of 0.1.0's API or command line remains.

- **Reflection**: A kernel's buffer bindings say which are OpenCL arguments passed by value
  and which lie in the constant address space. A buffer or threadgroup memory whose size or
  alignment AIR leaves out answers 0 for it, as Metal does; of a named type its reflection was
  refused.
- **AIR** accepts LLVM memory intrinsics whose typed pointers name structures such as
  `struct.Corner`. A dot in a structure name could make the reader reject the declaration.
- **Compute**: Emulated SIMD groups exchange values through a kernel's own static threadgroup
  array, and restore its contents, where the array leaves no room for their scratch.
- **Translator** (`metal2vulkan`): Metal AIR (a metallib or AIR bitcode) to Vulkan SPIR-V through
  a Metal-shaped API. It compiles compute, render, tessellation, tile and mesh pipelines for a
  described Vulkan device: SPIR-V per stage, one pipeline layout, fixed-function state, and binding
  plans that turn what a draw or dispatch binds into descriptor writes and push constants. The
  `cli` feature builds a `metal2vulkan` command that compiles one pipeline. Vertex attributes
  whose offsets or static strides do not fit the device's vertex input are read in the shader,
  one of 32-bit components at multiples of 4 in one load.
  The shader can also fetch an integer attribute as a float when the device lacks the
  corresponding scaled vertex format. It fetches every attribute for a device whose vertex buffers
  may lie across its bus (`DeviceDescription::vertex_buffers_across_bus`), which the runtime says of
  one without unified memory.
  Render pipelines can name `R10Unorm_PACKED` and `RG10Unorm_PACKED` as colour outputs,
  including with blending. Textures of those formats remain unsupported.
- **Runtime** (`metal2vulkan-runtime`): the Metal API on Vulkan. Devices, command queues and
  buffers, the encoders, buffers, textures, heaps, pipeline states, events and indirect command
  buffers run on a Vulkan device through `ash`. Textures over buffers check large sets of prior
  writes by binary search in the ranges already sorted during recording. A heap texture's first
  layout transition waits for earlier draws that read overlapping bytes, even within a render pass.
  Textures over a dma-buf can use an explicit linear layout when the driver's chosen row pitch
  or alignment would otherwise require a copy.
  Consecutive render passes reading a mipmapped attachment through a shadow can keep unchanged
  levels across views of part or all of the mip chain. A draw may read one level or slice of a
  colour image that its pass renders at several, as
  a layered attachment or as separate ones; without the attachment feedback loop, through a view
  of one level and slice. A fragment function's `[[color(n)]]` input reads the layer it renders in
  a pass that renders several layers of a 2D array texture. A texture view can be one slice of a
  2D multisample array. A render pass into an `RGB8_444_2P` or `RGB8_420_2P` texture over a
  surface's two planes renders through an image of 16-bit floats. An explicit converted YCbCr
  render target can store through a copy when a plane's linear tiling lacks storage. Such a target
  is a `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P` or
  `YCBCR10_444_2P` texture, as over a `420v`, `422v`, `444v`, `x420`, `x422` or `x444` surface, or
  one of an `_sRGB` twin of a 4:2:0 or 4:4:4 one. A texture of
  `RGB10_420_2P` over `x420` or `xf20` supports reads, samples and gathers of its 10-bit codes.
  Render passes into it are refused. Textures of `YCBCR8_422_2P`, `YCBCR10_422_2P`,
  `YCBCR10_444_2P` and their `_sRGB` twins, as over `422v`, `x422`, `xf22`, `x444` and `xf44`
  surfaces, support reads, samples and gathers; kernel writes into them, and render passes into the
  4:2:2 twins, are refused.
  `atomic_min` and `atomic_max` of a `ulong` texture run on a device with
  `shaderImageInt64Atomics`, and those of a texture buffer at a slot on one with
  `shaderBufferInt64Atomics`; a texture buffer in an argument buffer refuses them.
  Where `floor::Capabilities::raster_order` holds (or coherent tile-image reads hold), a colour
  input attachment sees writes by earlier primitives of the same draw at the fragment's pixel.
  With that ordering, 32-bit float targets (`R32Float`, `RG32Float`, `RGBA32Float`) that lack
  native blending accept supported float blend equations in the fragment shader through their
  own input attachments.
  On affected Qualcomm drivers, single-sample passes keep colour input attachments in
  use through a second subpass so that reads under small scissors see earlier writes.
  On ARM's own driver for its Mali GPUs, attachments are read through the feedback loop and not as
  tile images, whose reads give wrong colours there.
  Drivers that drop a drawless resolve use an explicit image resolve for loaded colours
  where the images support it.
  A `BGRA10_XR` attachment can blend in the fragment function when dual-source blending
  is unavailable or the equation needs decoded values, including destination alpha.
  A destination read uses the attachment feedback loop or an ordered colour input.
  A `BGR10_XR` blend with a destination colour factor or reverse subtraction uses
  decoded values in the fragment function, with destination alpha one.
  Without the attachment feedback loop, a fragment function can read an `RGB10A8_2P_XR10`
  colour and its alpha where the subpass takes both planes as inputs below index 4.
  With the loop, a fragment function reads both of a surface's planes as its own attachment.
  Views of an `RGB10A8_2P_XR10` surface in its own format read and render both planes.
  A consumer can use `CommandBuffer::add_submitted_handler` to order a read on another
  queue after the last segment of a writer reaches Vulkan.
  Direct texture slots support single-level 2D `R10Unorm_X6` and `RG10Unorm_X12` planes
  with the default swizzle.
  Converted YCbCr stores work every row in 32-bit integers, with no 64-bit product.
  A 1D texture view can select any one slice of a 1D array.
  `BGR10_XR_sRGB` textures support sampling, storage access, clears and render stores with
  signed sRGB conversion, sampled by shader variants lowered only where such a texture is bound
  or may be reached through a handle. The shader blends in linear light, decoding the destination
  when needed.
  `Device::block_addresses` finds the block and the offset of a GPU address, for a program that
  binds by address.
- **AIR front end** (`metal2vulkan-air`): the metallib container, the bitcode reader, a typed IR,
  AIR's metadata ABI and canonicalization, as a crate of its own. It recognizes the `float3`,
  `half3` and `half4` forms of `air.mad` in iOS OpenGL ES shaders.
- **Typed refusals and static precision notes**: input a device cannot run fails with an error that
  names what is missing; where a device's answer can differ from Metal's, the operation carries a
  static precision note.
- **Validation tooling** (unpublished): authored cases run on Metal and on Vulkan and compared,
  plus bounded audits over a private corpus.
- **License**: dual-licensed `GPL-2.0-or-later OR LGPL-3.0-or-later`; 0.1.0 was `LGPL-3.0-or-later`.

## 0.1.0

The initial release: a single-stage AIR to SPIR-V translator and its command-line tool.
