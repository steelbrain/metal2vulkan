# Floor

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

## Extensions

Presenting runs on the runtime's own device.

| Extension | Where | Used for |
|---|---|---|
| `VK_KHR_surface` | instance | presenting |
| `VK_KHR_swapchain` | device | presenting |
| `VK_EXT_robustness2` | device | null descriptors, and image reads out of range answered by the device |
| `VK_KHR_calibrated_timestamps` | device, the first listed whose query holds both time domains | GPU times on the host clock: the device reads its own clock (`VK_TIME_DOMAIN_DEVICE_KHR`) and the host's (`floor::TIME_DOMAINS`) together; a device whose query qualifies neither extension places them by its completions (Chosen by a query) |
| `VK_EXT_calibrated_timestamps` | device, the first listed whose query holds both time domains | the same, where the KHR, which was promoted from it with the same commands and structures, does not qualify |
| `VK_EXT_line_rasterization` | device | lines drawn by Bresenham's rule at one sample a pixel, through `bresenhamLines` below; every venue's driver lists this name (RADV, ANV, lavapipe, NVIDIA's, KosmicKrisp, and the UHD 630's Windows driver, a Vulkan 1.3 device) |
| `VK_KHR_shader_maximal_reconvergence` | device, where listed | SIMD groups that reconverge as Metal's do |
| `VK_KHR_shader_subgroup_uniform_control_flow` | device, where listed | SIMD groups' reconvergence where maximal reconvergence is not offered |
| `VK_KHR_shader_quad_control` | device, where listed | a fragment function's group operations over other lanes, through the quad-control feature below |
| `VK_EXT_fragment_shader_interlock` | device, where listed | a fragment function's raster order groups on memory it reads and writes, through the pixel-interlock feature below |
| `VK_EXT_shader_stencil_export` | device, where listed | a fragment function's `[[stencil]]` output as the fragment's stencil reference (`FragStencilRefEXT`); a device without it takes the output through a colour, and draws a blit's copy into a multisample texture's stencil by bits (the known gaps); RADV, ANV, lavapipe, KosmicKrisp and the UHD 630's Windows driver list it, NVIDIA's 615 and 620 drivers do not |
| `VK_EXT_post_depth_coverage` | device, where listed | a fragment function's `[[sample_mask, post_depth_coverage]]`, the coverage after the early depth and stencil tests; a device without it refuses the function ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)) |
| `VK_KHR_portability_enumeration` | instance, where offered | listing portability devices, each checked against the floor as any other |
| `VK_KHR_portability_subset` | device, where listed | Vulkan requires it enabled where a device lists it; the device is asked for the portability features below |
| `VK_EXT_attachment_feedback_loop_layout` | device, with the feedback loop | a draw's read of an attachment of its own pass through a texture, in the feedback layout ([Render encoders](RENDER-ENCODERS.md)) |
| `VK_EXT_attachment_feedback_loop_dynamic_state` | device, with the feedback loop | the loop's enable as every render pipeline's dynamic state, which each draw sets to the colour aspect where it reads an attachment through the loop and to none elsewhere ([Render encoders](RENDER-ENCODERS.md)) |
| `VK_KHR_dynamic_rendering_local_read` | device, with the feedback loop | a by-region barrier inside a dynamic rendering, which orders a draw's read through the loop at its fragments' own pixels after the draws before it, and before a later draw's write where the reading draw writes no colour, the rendering not ended ([Render encoders](RENDER-ENCODERS.md)) |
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
| `VK_KHR_maintenance5` | device, where listed | the granularity of a render pass's area (`Device::render_area_granularity`), a copy between a 1D texture and one of another type, and the usage flag of an indirect command buffer's preprocess buffers (`VkBufferUsageFlags2CreateInfoKHR`), through the maintenance feature below (Render area granularity) |
| `VK_KHR_maintenance8` | device, where listed | a sample at a texel offset the shader computes, with the offset as the sample's own `Offset` operand, through the optional feature `maintenance8` below |
| `VK_EXT_extended_dynamic_state` | device, where listed | no state and no form of the runtime's: every render pipeline's dynamic state is Vulkan 1.3's. Enabled, with the extended-dynamic-state feature below, for a driver that keys work of its own on it (Extended dynamic state, below) |
| `VK_EXT_sample_locations` | device, where listed | a render pass's sample positions (`RenderPassDescriptor::sample_positions`), as the dynamic sample locations of pipelines made for them, where its properties hold what `Device::programmable_sample_positions_supported` asks; it has no feature |
| `VK_EXT_shader_image_atomic_int64` | device, where listed | `atomic_min` and `atomic_max` of a `ulong` texture, with `shaderImageInt64Atomics` (64-bit image atomics, below); `sparseImageInt64Atomics` stays off, as no image is sparse |
| `VK_EXT_custom_border_color` | device, where reported from the image | Vulkan requires it of a device that enables the border swizzle below; none of its features is enabled |
| `VK_EXT_border_color_swizzle` | device, where reported from the image | an opaque-black border sampled through a view whose component mapping is not the identity, defined and read through that mapping (Border swizzle, below) |
| `VK_EXT_device_generated_commands` | device, with indirect command buffers | an indirect command buffer's execution, through `deviceGeneratedCommands`, enabled where the device reports it with the limits an execution needs ([Indirect command buffers](INDIRECT-COMMAND-BUFFERS.md)) |
| `VK_KHR_fragment_shader_barycentric` | device, where reported | a fragment function's `[[barycentric_coord]]`, through the barycentric feature below; `Device::extensions` names it only where that feature is enabled |
| `VK_EXT_mesh_shader` | device, with the mesh stages | Metal's object and mesh functions, as task and mesh shaders, through the mesh-stage features below (Mesh stages, below); `Device::extensions` names it only with all three |
| `VK_EXT_primitive_restart_index` | device, where it is reported with its feature | an indexed strip that restarts at an index the encoder names (`RenderCommandEncoder::set_primitive_restart`), through the restart-index feature below (Restart index, below) |
| `VK_EXT_primitive_topology_list_restart` | device, where it is reported with its feature | an indexed list that restarts (`PrimitiveRestart::AllOnesInLists`, `PrimitiveRestart::IndexInLists`), through the list-restart feature below (Restart index, below) |
| `VK_EXT_depth_clip_control` | device, where it is reported with its feature | a render pass in OpenGL mode (`RenderPassDescriptor::open_gl_mode_enabled`), through the depth-clip-control feature below (Depth clip control, below) |
| `VK_KHR_pipeline_library` | device, with pipeline libraries | pipeline libraries, which the extension below requires (Pipeline libraries, below) |
| `VK_EXT_graphics_pipeline_library` | device, with pipeline libraries | every render content's `VkPipeline`s as fast links of the content's graphics pipeline libraries, through the pipeline-library feature below (Pipeline libraries, below); `Device::extensions` names both only with the feature and both properties |
| `VK_EXT_provoking_vertex` | device, where listed with its last vertex, chosen per pipeline | a primitive's flat inputs read from its last vertex (`RenderCommandEncoder::set_provoking_vertex_mode`), through the provoking-vertex feature below (Provoking vertex, below); `Device::extensions` names it only with the feature and its property |
| `VK_EXT_color_write_enable` | device, on a driver of its row, where listed with its feature | a colour attachment 1 the fragment function does not write, beside a blend of attachment 0 by a second output: its writes are turned off in the pipeline under a full write mask, on RADV (Colour writes turned off, below) |

## Features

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
| `logicOp` | `VkPhysicalDeviceFeatures` | a render pipeline's logic operation (private render state), the device's own; without it the state is refused ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)) |
| `bresenhamLines` | `VkPhysicalDeviceLineRasterizationFeaturesEXT` | a line drawn by Metal's rule at one sample a pixel, the pixels whose diamond it exits (`VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT`), where Vulkan's default rule is the device's own: the rectangle of the line's width on a device whose `strictLines` is set (lavapipe, NVIDIA's driver); Vulkan 1.4 requires it |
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
| `pipelineCreationCacheControl` | `VkPhysicalDeviceVulkan13Features` | a kernel past the stage bound created from its helper's cache data alone, never compiled in the process ([Kernels past the stage bound](COMPUTE-PIPELINES.md#kernels-past-the-stage-bound)); Vulkan 1.3 requires it |

## Portability features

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

## Step rates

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

## Min-LOD clamps

A sample's `min_lod_clamp` other than 0 has one form, SPIR-V's `MinLod` image operand. Where the
device reports the feature below, device creation enables it, and the translator builds the
sample; elsewhere it refuses the function at creation, an `Error::Translation` naming
`MinLodClamp` and `shaderResourceMinLod` ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)).

| Min-LOD feature | Structure | Used for |
|---|---|---|
| `shaderResourceMinLod` | `VkPhysicalDeviceFeatures` | a sample's `min_lod_clamp`, the device's own level-of-detail clamp |

## 64-bit image atomics

An `atomic_min` or `atomic_max` of a `ulong` texture has one form, a 64-bit image atomic over an
`R64_UINT` view of the texture. Where the device lists `VK_EXT_shader_image_atomic_int64` and reports
the feature below, device creation enables it, and the translator builds the function; elsewhere it
refuses the function at creation, an `Error::Translation` naming `ImageAtomics` and
`shaderImageInt64Atomics` ([Known gaps of pipeline states](COMPUTE-PIPELINE-GAPS.md)). Those of a texture buffer are 64-bit
buffer atomics (Chosen by a query).

| Image-atomic feature | Structure | Used for |
|---|---|---|
| `shaderImageInt64Atomics` | `VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT` | `atomic_min` and `atomic_max` of a `ulong` texture |

## Fill modes

The triangle fill mode `Lines` has one form, a pipeline's `polygonMode` `LINE`, and the one of raw
value 2 (`TriangleFillMode::Points`), which no SDK header declares and Apple's OpenGL sends, one
form, `POINT`. Where the device reports the feature below, device creation enables it, and the
render encoder sets either mode; on a portability-subset device `POINT` also asks its
`pointPolygons`, and a mesh function's triangles and a patch's ask `maintenance5`, which sizes a
point whose module writes no size 1 pixel. Elsewhere `set_triangle_fill_mode` refuses `Lines`,
`Gap::Draw` of `DrawKind::FillMode` ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)), and draws raw value 2 as `Fill`
([Accepted differences](../ACCEPTED-DIFFERENCES.md)). `Device::supports_triangle_fill_mode` answers for each mode.

| Fill-mode feature | Structure | Used for |
|---|---|---|
| `fillModeNonSolid` | `VkPhysicalDeviceFeatures` | the triangle fill mode `Lines`, each triangle's edges drawn as lines, and the one of raw value 2, its vertices drawn as points |

## Alpha to one

A render pipeline's `alphaToOneEnabled` is the pipeline's own `alphaToOneEnable`, which replaces
the image's alpha channel after the fragment function has run. Colour 0's format decides alone
where that is not Metal's alpha: the extended-range formats and the formats held as an integer
word, whose texel the function computes, `ARGB8Unorm`, whose alpha the image holds in red,
`A8Unorm` held in `R8_UNORM`, and the RGBX formats, whose image holds green there. There the fragment function takes its alpha as 1 before it converts,
rotates or blends, the blend factors are those of a source alpha of 1, and the pipeline needs no
feature. At every other format, where
the device reports the feature below, device creation enables it, and the translator builds the
state; elsewhere it refuses the state at creation, an `Error::Translation` naming `AlphaToOne` and
`alphaToOne` ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)).

| Alpha-to-one feature | Structure | Used for |
|---|---|---|
| `alphaToOne` | `VkPhysicalDeviceFeatures` | a render pipeline's `alphaToOneEnabled`, each sample's alpha 1 after the coverage is taken |

## Quad control

A fragment function whose group operations read, combine or count other lanes has one form: its
quads run whole under `RequireFullQuadsKHR`, helpers included, as Metal runs them. Where the
device lists `VK_KHR_shader_quad_control` and reports the feature below, device creation enables
both, and the translator builds the function; elsewhere it refuses the function at creation, an
`Error::Translation` naming `SubgroupOperations` ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)).

| Quad-control feature | Structure | Used for |
|---|---|---|
| `shaderQuadControl` | `VkPhysicalDeviceShaderQuadControlFeaturesKHR` | a fragment function's quads run whole for its group operations over other lanes |

## Pixel interlock

A fragment function's raster order group on memory the function reads and writes (a buffer, a
texture or an argument buffer's member) has one form: its body runs inside the ordered pixel
interlock (`PixelInterlockOrderedEXT`), after every earlier fragment of its pixel, as Metal orders
the group. Where the device lists `VK_EXT_fragment_shader_interlock` and reports the feature below,
device creation enables both, and the translator builds the function; elsewhere it refuses the
function at creation, an `Error::Translation` naming `RasterOrderGroups` ([Known gaps of render
pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)). The interlock chooses no other form: a framebuffer fetch, a stencil output, an
imageblock and a blend the function computes take the forms, or the refusals, they take on a device
without it, and a group on a colour attachment alone takes the fetch's own ordering ([Known gaps of
render encoders](RENDER-ENCODER-GAPS.md)). No other feature of the extension is enabled.

| Pixel-interlock feature | Structure | Used for |
|---|---|---|
| `fragmentShaderPixelInterlock` | `VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT` | a fragment function's raster order groups on memory it reads and writes |

## Barycentrics

A fragment function that reads `[[barycentric_coord]]` has one form: it reads the device's own
weights, `BaryCoordKHR` or `BaryCoordNoPerspKHR`. Where the device lists
`VK_KHR_fragment_shader_barycentric` and reports the feature below, device creation enables both,
and the translator builds the function; elsewhere it enables neither, and the translator refuses
the function at creation, an `Error::Translation` naming `Barycentrics` ([Known gaps of render
pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)). So `Device::extensions` names the extension only with its feature.

| Barycentric feature | Structure | Used for |
|---|---|---|
| `fragmentShaderBarycentric` | `VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR` | a fragment function's `[[barycentric_coord]]`, read from the device's own weights |

## Limits

The descriptor limits are what the runtime's fixed arrays need: 65,536 sampled textures with their
65,536 second elements, 65,536 storage textures and 65,536 level elements, 65,536 read and 65,536
written texture buffers, and four arrays of 8,000 samplers, one per use (plain, depth comparison,
integer texture, plain with another border colour): 4,000 indices and 4,000 variant elements each
([Set 1 and index grants](SET-1.md)). A read texture buffer (a uniform texel buffer) counts against the
sampled-image limits and a written one (a storage texel buffer) against the storage-image limits.
Vulkan requires at least 500,000 of each texture and sampler limit and of the two resource totals on
a device that supports `descriptorIndexing`, as every lab device does. 4,000 is Vulkan's minimum
`maxSamplerAllocationCount`. Of the lab's devices, the least
`maxUpdateAfterBindDescriptorsInAllPools` is 1,048,576 (Intel UHD Graphics 630 on Windows). The
compute limits let a threadgroup take Metal's 1,024 threads in any shape up to 1,024 by 1,024 by 64.
`maxColorAttachments` holds Metal's eight color attachments on every device; Vulkan 1.3 requires 4
of it, and Vulkan 1.4 8. `maxFragmentOutputAttachments` holds a fragment function's output to each
of them; Vulkan 1.3 and 1.4 require 4 of it, and Roadmap 2026 8.
`maxPerStageDescriptorInputAttachments` and `maxDescriptorSetInputAttachments` are asked nothing
past Vulkan's 4: without the attachment feedback loop they set how many color attachments a draw
reads in place (`floor::Capabilities::in_place_colors`), and Intel's Windows driver reports 7 (1,414
public device reports with Vulkan 1.3 or 1.4, of the UHD 630 to the Arc B series, none with
`VK_EXT_attachment_feedback_loop_dynamic_state`). A Boolean limit's minimum is 1,
`VK_TRUE`; `timestampValidBits` is the queue family's. No `maxPushConstantsSize` is asked: the push
window, and the pipeline layout's one push range, is the device's `maxPushConstantsSize` up to 256
bytes (`metal2vulkan::device::DeviceProfile::push_window`), at least Vulkan's least, 128, and a
function's fields past it go to a parameter block whose address the window holds. On a device below
256 an indirect command's vertex function pushes fewer slot words ([Known gaps of indirect command buffers](INDIRECT-COMMAND-BUFFERS.md#known-gaps-of-indirect-command-buffers)).

| Limit | Minimum | Used for |
|---|---|---|
| `maxPerStageDescriptorUpdateAfterBindSampledImages` | `196608` | the sampled-texture array with its second elements, and the read texture-buffer array |
| `maxDescriptorSetUpdateAfterBindSampledImages` | `196608` | the sampled-texture array with its second elements, and the read texture-buffer array |
| `maxPerStageDescriptorUpdateAfterBindStorageImages` | `196608` | the storage-texture array with its level elements, and the written texture-buffer array |
| `maxDescriptorSetUpdateAfterBindStorageImages` | `196608` | the storage-texture array with its level elements, and the written texture-buffer array |
| `maxPerStageDescriptorUpdateAfterBindSamplers` | `32000` | the four sampler arrays; the lab's least is 500,000 |
| `maxDescriptorSetUpdateAfterBindSamplers` | `32000` | the four sampler arrays; the lab's least is 500,000 |
| `maxSamplerAllocationCount` | `4000` | Vulkan's minimum: live samplers |
| `maxPerStageUpdateAfterBindResources` | `393216` | the four texture and texture-buffer arrays, the second and level elements among them, in one stage; a fragment stage needs its `maxColorAttachments` more |
| `maxUpdateAfterBindDescriptorsInAllPools` | `425216` | all eight arrays; the lab's least is 1,048,576 |
| `maxComputeWorkGroupInvocations` | `1024` | Metal's most threads per threadgroup |
| `maxComputeWorkGroupSize[0]` | `1024` | a threadgroup's width |
| `maxComputeWorkGroupSize[1]` | `1024` | a threadgroup's height |
| `maxComputeWorkGroupSize[2]` | `64` | a threadgroup's depth; a deeper one runs as one row |
| `timestampComputeAndGraphics` | `1` | GPU times of command buffers |
| `standardSampleLocations` | `1` | Metal's sample positions: those of 1, 2, 4 and 8 samples are Vulkan's standard locations |
| `timestampValidBits` | `36` | GPU times of command buffers |
| `maxColorAttachments` | `8` | every color attachment of a render pass descriptor |
| `maxFragmentOutputAttachments` | `8` | a fragment function's output to every color attachment |

## Queue family and memory types

The runtime submits to the first queue family with `VK_QUEUE_GRAPHICS_BIT` and
`VK_QUEUE_COMPUTE_BIT` (`floor::Capabilities::queue_family`). It allocates buffers from three memory
types, each the first with its flags that a buffer of `floor::BUFFER_USAGE` can use: every buffer
usage Vulkan 1.3 defines, and device addresses. Of the types with Shared's flags, the first that is
also host-coherent is taken where the device has one; where the type taken is not, the runtime
flushes and invalidates Shared memory ([Shared memory's coherence](MEMORY.md#shared-memorys-coherence)). Vulkan guarantees such a buffer a device-local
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

The Private blocks taken for buffers alone are of the ring's type on the drivers of the driver-bug
row `floor::DriverBug::AliasCompression`, where that type is of the Private type's heap ([Memory
blocks and buffers](MEMORY.md)), and the host maps none of them.

Where the device also lists a memory type carrying `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT`
without `HOST_VISIBLE` or `PROTECTED`, eligible standalone `Memoryless` render-target attachments
take a dedicated allocation from that type, preferring a device-local one ([Textures](TEXTURES.md#textures), [Known gaps of
textures](TEXTURE-GAPS.md)).

Vulkan's device type, not the Shared type's flags, decides a Managed buffer's form: on a device
that is neither integrated nor a CPU, shaders reach a device copy in Private memory ([Memory blocks
and buffers](MEMORY.md)). A 780M's Shared type lacks `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`, and its Managed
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

## Chosen by a query

A device's answer chooses one of two forms for each of these: 16-bit floats, storage-image reads
without a format, 64-bit atomics, 64-bit floats, SIMD groups, run-time texel offsets, dual-source
blending, the width of lines, clock calibration, and unified image layouts (every image at home in
the general layout where the device has them, else in its use's layout, with the moves between;
Image layouts, below). Beside them, a device without the attachment feedback loop reads an
attachment of its own pass in place through an input attachment where the read is at the fragment's
own pixel, and through a copy otherwise, which is a known gap ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)); its
in-place colour reads see the colour writes of earlier primitives of their own draw where the device
lists `VK_EXT_rasterization_order_attachment_access` and reports
`rasterizationOrderColorAttachmentAccess`, and those of earlier draws alone elsewhere (Attachment
reads, below). A kernel reaches its buffers through storage buffers of set 0 where the device
answers that form's query and at their addresses elsewhere (Bound kernel buffers below), and a
render content's `VkPipeline`s are fast links of a front and a back library where the device answers
that form's query and whole elsewhere (Pipeline libraries below). An ASTC texture of 8 bits a channel
is an image of its format where the format query offers it sampled, and its blocks beside an image the
GPU unpacks them into where it does not ([Textures](TEXTURES.md#textures)). `floor::Capabilities` holds each
answer the floor reads, and the features and extensions to enable: the floor's, and each optional
one the device has.

| Feature | Queries | Used for |
|---|---|---|
| Clock calibration | `VK_KHR_calibrated_timestamps`, else `VK_EXT_calibrated_timestamps`, listed, with its own `vkGetPhysicalDeviceCalibrateableTimeDomainsKHR` (or the EXT's) holding both of `floor::TIME_DOMAINS` | GPU times placed by a calibration read as the device starts and again at a completion once 100 ms have passed; on a device whose query qualifies neither, by its completions, whose times may trail the GPU's and cross ([Queues, command buffers and events](QUEUES.md): Known gaps) |
| SIMD groups | `minSubgroupSize`, `maxSubgroupSize` and `requiredSubgroupSizeStages` (`VkPhysicalDeviceVulkan13Properties`); `subgroupSupportedStages` and `subgroupSupportedOperations` (`VkPhysicalDeviceVulkan11Properties`); `shaderMaximalReconvergence` (`VK_KHR_shader_maximal_reconvergence`) and `shaderSubgroupUniformControlFlow` (`VK_KHR_shader_subgroup_uniform_control_flow`) | the translator's choice of how a function's SIMD groups run in its stage (its tier), and their reconvergence mode: maximal where offered, else subgroup-uniform control flow where offered |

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
| `maintenance8` | `VkPhysicalDeviceMaintenance8FeaturesKHR` | a sample at a texel offset the shader computes, with the offset as the sample's own `Offset` operand; where it is false, the sample branches over the offset's values, each branch with its value as `ConstOffset`, which costs compile time ([Known gaps of pipeline states](COMPUTE-PIPELINE-GAPS.md)) |
| `dualSrcBlend` | `VkPhysicalDeviceFeatures` | a fragment's second output for colour attachment 0, either Metal's `[[color(0), index(1)]]` for `Source1` factors or an output the translator adds for `ARGB8Unorm`, an RGBX format, `BGR10_XR` or `BGRA10_XR`. Without it, a blend requiring that added output on either linear XR format runs in the fragment function ([Known gaps of textures](TEXTURE-GAPS.md)). Other states that require a second output are refused ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)) |
| `wideLines` | `VkPhysicalDeviceFeatures` | lines at the encoder's line width (`set_line_width`), at most the widest of `lineWidthRange`, as dynamic state of the pipelines that draw lines; without it every line draws 1 pixel wide ([Render encoders](RENDER-ENCODERS.md)) |

On a device without `shaderFloat16` the translator rounds a `half` by the device's
`OpQuantizeToF16`. NVIDIA's driver below 581.29 is one of the driver-bug row
`floor::DriverBug::QuantizeToF16` (`src/driver_bugs.rs`): there the translator rounds it by integer
arithmetic, to Metal's value, and no module holds the instruction, as making a pipeline with it
ended the process in the driver's compiler on a Tesla P4 at 528.24 and 536.25, on Windows
([issue 154](https://github.com/steelbrain/metal2vulkan/issues/154), by a user's report). A GTX 1070
Max-Q at 581.29 made a guest desktop's pipelines with it. No version between was seen, nor any below
528.24, and the row holds them all. Its cards with `shaderFloat16` hold the instruction in no
module.

A loop that only adds up 64-bit numbers which count up themselves (`s += i`), and which Metal's
compiler left a loop, is the device's 64-bit addition on every driver but NVIDIA's. That one is one
of the driver-bug row `floor::DriverBug::CounterSums` (`src/driver_bugs.rs`) at every version: there
the translator adds the two halves of such a sum apart, to the same number, as making a pipeline with
the plain loop ended the process in the driver's compiler on an RTX 5080 Laptop GPU at 615.71.09
([Known gaps of pipeline states](COMPUTE-PIPELINE-GAPS.md)).

`sparseBinding` (`VkPhysicalDeviceFeatures`) chooses no form: device creation enables it only
where the device offers imports over several dma-bufs (`Device::import_dma_bufs`, [Imported
blocks](SHARED-WITH-OTHERS.md#imported-blocks)), and only the imports of dma-bufs make a sparse buffer. Elsewhere that call refuses.

## Attachment reads

A draw that reads, through a texture, an attachment its own pass renders (Metal's read of a render
target) is built on every device: the floor's limits above hold the sampled-texture array's second
elements (`floor::Capabilities::attachment_reads` is always true). The draw reads through the
attachment feedback loop where the device also lists the three extensions marked "with the feedback
loop" above and reports the three features below, which device creation then enables, and none of
them otherwise (`floor::Capabilities::feedback_loop`). A device without them, one that lists the
layout's extension alone, or the loop's two without `VK_KHR_dynamic_rendering_local_read`,
included, renders every pass through a render pass object, and reads an attachment of its pass in
place through the subpass's input attachment where the read is at the fragment's own pixel
([Render encoders](RENDER-ENCODERS.md), "In place, on a device without the feedback loop"), and through a copy of the
image into its shadow otherwise ([Render encoders](RENDER-ENCODERS.md)), a known gap. No Windows driver was read for the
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
earlier primitives of its own draw at its pixel, as Metal orders a `[[color(n)]]` read ([Render
encoders](RENDER-ENCODERS.md), "In place, on a device without the feedback loop"). A device without them orders such a
read after earlier draws alone ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)).

| Rasterization-order feature | Structure | Used for |
|---|---|---|
| `rasterizationOrderColorAttachmentAccess` | `VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT` | order reads of colour input attachments within a draw |

On a device with the feedback loop that lists `VK_EXT_shader_tile_image`, reports its colour read
feature and reports `shaderTileImageCoherentReadAccelerated` (that device's preference for
coherent tile-image reads), and whose driver is not one of the driver-bug row
`floor::DriverBug::ShaderTileImageColorRead`, device creation enables the extension and the feature
(`floor::Capabilities::tile_image_color_read`), and a fragment function's colour read takes the
attachment's tile image ([Render encoders](RENDER-ENCODERS.md), "In place through tile images"); a device without one
of them, without the loop, or matching that row enables neither and reads as above. Neither
`shaderTileImageReadFromHelperInvocation` nor `shaderTileImageReadSampleFromPixelRateInvocation`
chooses anything: every such read notes its helper invocations alike, and a multisampled read is
per sample.

The row (`src/driver_bugs.rs`) holds ARM's own driver for its Mali GPUs, whose tile-image reads
give wrong colours without an error. On a Mali-G720 MC7 at v1.r49p1 (`0x0c401000`), one fragment
function, which adds a colour to the one it reads, drew into targets of four formats one after
another, and the last two came out wrong: with one pipeline cache an `R32_SFLOAT` target held 1 for
3 and an `RGBA16_SFLOAT` one (1, 2.47, 3, 4.5) for (3, 6, 9, 12), and with none, each format's
pipeline and image destroyed before the next, 2 and zeros
([issue 105](https://github.com/steelbrain/metal2vulkan/issues/105)). Every other version is
unmeasured and no fixed one is known, so the row holds every version. Mesa's PanVK, which drives the
same GPUs, has an ID of its own and no row.

| Tile-image query | Structure | Used for |
|---|---|---|
| `shaderTileImageColorReadAccess` | `VkPhysicalDeviceShaderTileImageFeaturesEXT` | the `TileImageColorReadAccessEXT` capability, enabled where the device takes the form |
| `shaderTileImageCoherentReadAccelerated` | `VkPhysicalDeviceShaderTileImagePropertiesEXT` | read, never enabled: a device that answers false keeps the feedback loop's form |

## Image layouts

Where the device lists `VK_KHR_unified_image_layouts` and reports `unifiedImageLayouts`, device
creation enables the extension and that feature, never `unifiedImageLayoutsVideo`
(`floor::Capabilities::unified_layouts`), and every image's home is the general layout, except an
`RGB10A8_2P_XR10` render target's alpha plane at home in the feedback layout on a device with the
attachment feedback loop ([Render encoders](RENDER-ENCODERS.md)): a pass, a blit, a copy and a staging write use an image
in its home, with no move out and back ([Textures](TEXTURES.md#textures)). A device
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
`YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P` or `YCBCR10_444_2P` attachment
into its planes), and the barrier after each of a pass's own renderings into such an
attachment's image of floats before its rendering (a `Load`'s draw, and a stored `Clear`'s clear of
the band past the pass's smaller attachment).

| Unified-layout feature | Structure | Used for |
|---|---|---|
| `unifiedImageLayouts` | `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR` | the general layout as every image's home |

## Capture and replay

Where the device reports `bufferDeviceAddressCaptureReplay` and its driver is not one of the
driver-bug row `floor::DriverBug::CaptureReplay`, device creation enables the feature
(`floor::Capabilities::buffer_device_address_capture_replay`), every allocation of the pool and its
buffer are made with the capture-replay flags, and a block of the pool can be taken again at its
device address in a later process ([Replaying a block's address](MEMORY.md#replaying-a-blocks-address)). A device without either makes its
memory without the flags, and refuses a replay.

Where it is enabled, the device's external buffer query
(`vkGetPhysicalDeviceExternalBufferProperties`) for a dma-buf and a buffer with
`VK_BUFFER_CREATE_SPARSE_BINDING_BIT` and
`VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` decides the same for imports of dma-bufs: where
it answers importable and not dedicated-only, and the granule of such buffers holds ([Imported
blocks](SHARED-WITH-OTHERS.md#imported-blocks)), `Device::dma_buf_replay_granule` is `Some`, and an import can be made again at its address.
RADV answers so (Mesa 26.2.6, on every card measured); Mesa's Intel driver does not.

The row (`src/driver_bugs.rs`) holds NVIDIA's driver (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`) at every
version. At 620.70.06 and 620.85.02 memory made with the flag was read wrong through a linear image;
the other versions are off because the fault is not ruled out there ([Known gaps of memory blocks](MEMORY-GAPS.md)
has the counts). A second row holds Intel's driver for Windows
(`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`) at every version, where a process's second live device
makes no buffer with the flag. A third holds AMD's proprietary driver
(`VK_DRIVER_ID_AMD_PROPRIETARY`) at every version, where devices are reported lost at addresses that
join ordinary memory's low bits to the flagged memory's high ones; the cause is inferred, and no
minimal repro shows it ([Known gaps of memory blocks](MEMORY-GAPS.md)). `floor::Capabilities::driver_bugs` names the
row. The minimal repro of the first two is
`crates/metal2vulkan-devtools/examples/capture_replay_repro/`, whose `makes` mode is the second
row's.

| Capture-replay feature | Structure | Used for |
|---|---|---|
| `bufferDeviceAddressCaptureReplay` | `VkPhysicalDeviceVulkan12Features` | the pool's allocations, and the sparse buffers dma-bufs are bound into, made so that their device addresses can be asked for again |

## Pipeline libraries

Where the device lists `VK_KHR_pipeline_library` and `VK_EXT_graphics_pipeline_library`, reports
the feature below, and answers `graphicsPipelineLibraryFastLinking` and
`graphicsPipelineLibraryIndependentInterpolationDecoration`
(`VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT`), device creation enables both extensions
and the feature, and none of them otherwise (`floor::PIPELINE_LIBRARY_EXTENSIONS`,
`floor::Capabilities::pipeline_libraries`). That answer chooses the form of every render content's
`VkPipeline`s ([Render pipeline states](RENDER-PIPELINES.md)): with it, a content is made as two graphics pipeline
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
workloads ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)). There
`floor::Capabilities::pipeline_libraries` is false, device creation enables neither extension nor
the feature, and `floor::Capabilities::driver_bugs` names the row
(`floor::DriverBug::PipelineLibraries`). Its minimal repro is
`crates/metal2vulkan-devtools/examples/pipeline_library_repro/`, a Vulkan program with its
shaders' SPIR-V and GLSL.

| Pipeline-library feature | Structure | Used for |
|---|---|---|
| `graphicsPipelineLibrary` | `VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT` | every render content's `VkPipeline`s as fast links of its libraries |

## Provoking vertex

Flat inputs read from a primitive's last vertex have one form, a pipeline's
`provokingVertexMode` `LAST_VERTEX`. Where the device lists `VK_EXT_provoking_vertex`, reports the
feature below and answers `provokingVertexModePerPipeline`
(`VkPhysicalDeviceProvokingVertexPropertiesEXT`), by which pipelines of both modes draw in one
render pass, device creation enables the extension and the feature, never the extension's transform
feedback one, and `Device::supports_provoking_vertex_mode` answers yes. Elsewhere it enables
neither, and `set_provoking_vertex_mode` refuses the last vertex, `Gap::Draw` of
`DrawKind::ProvokingVertex` ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)). A pipeline for the first vertex names
no mode, on every device. The translator is told of neither.

| Provoking-vertex feature | Structure | Used for |
|---|---|---|
| `provokingVertexLast` | `VkPhysicalDeviceProvokingVertexFeaturesEXT` | a primitive's flat inputs read from its last vertex |

## Colour writes turned off

A colour attachment that a pipeline's fragment function does not write has an empty write mask, on
every driver but one. RADV (`VK_DRIVER_ID_MESA_RADV`) loses a fragment function's second output
where colour attachment 0 blends by it and attachment 1 has such a mask: the blend is wrong at two
texels of each 2x2. Such blends are those whose alpha the runtime hands Vulkan's blend as a second
output: source-over into `ARGB8Unorm`, `RGBX8Unorm` or `RGBX16Float`, and into `BGRA10_XR`. A
program's own second output (`[[color(0), index(1)]]`) beside other attachments is no pipeline of a
correct Metal program: Metal's validation layer refuses it. On a driver of the driver-bug row
`floor::DriverBug::SecondOutputBesideColors` (`src/driver_bugs.rs`: RADV, at every version, as no
fixed one is known) such a pipeline gives attachment 1 a full write mask and turns its writes off
(`VkPipelineColorWriteCreateInfoEXT`), a state of the pipeline and of no draw: the attachment keeps
its texels, and the driver keeps the output. Device creation enables `VK_EXT_color_write_enable`
and the feature below there alone, where the device offers both; a device of the row without them
refuses such a pipeline (`Gap::RenderPipeline`, `RenderPipelineKind::SecondOutput`). Every other
pipeline on RADV, and every pipeline on any other driver, is made as before. Of our Radeons at
Mesa 26.3.2 a 780M and an RX 7900 XTX draw it wrong without the form and an RX 550 right; the row
holds all three, as the driver's ID does not tell them apart. The minimal repro is
`crates/metal2vulkan-devtools/examples/dual_source_repro.rs`.

| Colour-write feature | Structure | Used for |
|---|---|---|
| `colorWriteEnable` | `VkPhysicalDeviceColorWriteEnableFeaturesEXT` | a colour attachment's writes turned off in a pipeline, beside its write mask |

## Bound kernel buffers

Where the device lists `VK_EXT_pipeline_robustness`, reports the feature below, and its
`maxPerStageUpdateAfterBindResources` holds set 1's arrays of the compute stage with set 0's 31
storage buffers (`floor::kernel_buffers_fit`), device creation enables the feature, and none of
it otherwise. The translator's profile then answers its query from the rest
(`DeviceProfile::binds_kernel_buffers`, [The forms](../FORMS.md#the-forms)): `robustBufferAccess2` and
`robustBufferAccessUpdateAfterBind` supported (`robustBufferAccess2` is not enabled), the
storage-buffer limits of set 0 at 31 or more, and `maxStorageBufferRange` at least
`MAX_BUFFER_LENGTH` plus the buffer base alignment less 1. Where it answers yes:

- the device's pipeline layout has a set 0 of 31 storage buffers, for the compute stage
  (`arrays::buffer_bindings`), which render pipelines share and read none of. A kernel that binds
  buffers has a layout of its own size there, the least of 4, 8, 16 and 31 slots that holds the
  slots it binds (`bound::Size`), by the kernel's own interface: whichever way it is
  dispatched, directly, from an indirect buffer, or in tiles of its grid. The kernels of an
  indirect command buffer's commands, which take their buffers from the commands' records, a kernel
  that binds none and the runtime's own have the whole layout. A driver keeps memory for each
  descriptor of a set and some bind a set at a price for each, read or not: ANV 360 bytes of
  host memory a descriptor, so 94 MiB for 17 pools of 256 sets of 31 storage and 31 uniform
  buffers; an RTX 2080's driver 2,800 instructions to bind one such set, and 1,170 one of 4 and 4.
  A set serves the pipelines of one size alone (Vulkan's pipeline layout compatibility), so a
  dispatch of another size than the last binds, beside its own set 0, sets 1 and 2 again where its
  kernel reads them;
- a kernel reaches each buffer argument through its binding there, but the four kinds of slot that
  keep their address by structure ([The forms](../FORMS.md#the-forms): a slot a wide pointer, a typed atomic
  or the stage-in fetch reaches, and one bound at a multiple of 4 below its argument's
  alignment). Its compute pipeline is made with `VkPipelineRobustnessCreateInfo` naming robust
  buffer access 2 for storage buffers, under which a load outside a descriptor's range reads
  zero and a store does nothing, so its accesses carry no check in the shader but an atomic's;
- a buffer the kernel only reads is a variable of a block type no written buffer has, its members
  `NonWritable` too: with one type for both, NVIDIA 615.71.09 (seen on an RTX 5080) took the
  read-only one's decoration for a written one declared after it, and a load answered the word from
  before the kernel's own store;
- a dispatch describes each bound slot's buffer by its block's `VkBuffer`, from the buffer's
  first byte rounded down to the buffer base alignment through its last (no `VkBuffer` of its
  own, and no copy), and pushes the slot's bytes from there to its bind address
  (`PushField::SlotBindOffset`). A dispatch whose slots' descriptors begin those of the set its
  command buffer wrote last writes none and binds that set only where the Vulkan command buffer
  does not hold it, so a changed bind offset alone is a push word; any other takes a set, writes
  it and binds it. The device's sets are in pools, each of sets of one size and of 1,024 slots in
  all (256 sets of 4 slots, 33 of 31), so of one weight, allocated as the pool is made, which
  command buffers share: a command buffer takes its sets of a size from the pool the device hands
  them out from in runs, the first of one set and each next as long as all it took before, up to 32,
  so it holds no more sets of a size unused than it wrote and at most 31; it gives them back as it
  retires or drops uncommitted. A pool is free again once every set taken from it is back. In use,
  the device keeps the pools its work took within the last second, at most 64 free ones of all sizes
  together besides the ones it hands out from, one of each size, as the next frame takes as many
  again; a quiet second leaves 16. It destroys the rest, and counts every pool alive (the
  `buffer_set_pools` gauge). So a quiet device holds at most 20 pools: 20,480 slots, each a storage
  buffer's descriptor and, where kernels bind constant buffers ([Constant views](#constant-views)),
  a uniform buffer's; one in use with no pending command buffer at most 68, 3.4 times that. A
  program that had dispatched kernels of 3, 7, 14 and 25 buffers and then did nothing held, all it
  is, 45 MiB of host memory on an Iris Xe, 68 MiB on an RTX 2080 and 9 MiB on an RX 7900 XTX. The
  sizes and the pools' bounds are fixed, the same on every device. Binding a set of 4, 8, 16 and 31
  slots of each type cost 1,170, 1,458, 2,053 and 2,805 instructions on an RTX 2080, and 183 at each
  size on an RX 7900 XTX. 64 free pools hold the sets of 16,384 dispatches of kernels of up to 4
  buffers, each with another buffer, and on the Iris Xe, where a pool weighs most (up to 0.8 MiB),
  less than 17 pools of 256 sets of 31 slots would (94 MiB); 16 are what a quiet device keeps of
  them, for the frame that ends the quiet. The second is the one after which a device counts as
  quiet ([Memory blocks and buffers](MEMORY.md)). Pending command buffers hold,
  besides, the pools their sets are of. One lock orders a pool's making, its sets' allocation, the
  takes and give-backs, and a pool's destruction; a set is written only while no pending work names
  it, by the one command buffer that holds it. A write of a set taken again nulls each binding the
  set's last write named a buffer at and it does not write, so a bound set names a buffer only where
  its command buffer keeps it: set 0's bindings are not partially bound, so Vulkan counts every
  buffer a bound set names as used, and the destruction of an earlier command buffer's buffer would
  otherwise leave the command buffer that bound the set invalid
  (`VUID-vkQueueSubmit2-commandBuffer-03874`).

The dispatches by form, and the sets written and held, are counted ([Counters](DEVICE.md#counters)). The containment
differs from the address form's by bytes the queries state: before a buffer whose first byte is not
a multiple of 16 (a no-copy buffer), up to 15; past a length that is not a multiple of 4, up to 3
where `robustStorageBufferAccessSizeAlignment` is 4 (RADV, ANV, AMDVLK, KosmicKrisp), none where it
is 1 (NVIDIA). A read there reads those bytes and a write lands in them: the same process's memory,
its own or shared with it by name; past a buffer the consumer placed in a block as
`Device::heap_buffer_size_and_align` answers, the block's padding before the next buffer, zero or
the same device's earlier bytes, never another device's ([Accepted differences](../ACCEPTED-DIFFERENCES.md)). A kernel's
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

## Constant views

Where a device binds kernel buffers, a kernel the runtime lowers reads its constant-space buffer
arguments through uniform buffers of set 0 (`Core::constant_views`) where the translator's profile
answers `DeviceProfile::binds_constant_buffers` ([The forms](../FORMS.md#the-forms): the uniform-buffer limits
of set 0 at 31 or more, `maxPerStageResources` at 62 or more, and
`minUniformBufferOffsetAlignment` and `robustUniformBufferAccessSizeAlignment` each at most 64
bytes) and `maxPerStageUpdateAfterBindResources` holds set 1's arrays with set 0's 31 storage
buffers and 31 uniform buffers past them (`Capabilities::constant_views`). There:

- set 0 has a uniform buffer at `31 + place` beside the storage buffer at each `place` of its size,
  so 62 bindings in the whole layout;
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
storage variant ([Accepted differences](../ACCEPTED-DIFFERENCES.md)). A device where `Core::constant_views` is false reads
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
| RX 7900 XTX | 3 | 7.400 µs | 7.118 µs | +4.0% ([Known gaps of pipeline states](COMPUTE-PIPELINE-GAPS.md)) |

Each kernel's outputs are the same in both forms, and a dispatch writes the same sets in both.

## Border swizzle

Where the device lists `VK_EXT_border_color_swizzle` and reports `borderColorSwizzleFromImage`,
device creation enables the extension and both its features, with `VK_EXT_custom_border_color`,
which the extension requires (none of its features), and none of them otherwise
(`floor::BORDER_SWIZZLE_EXTENSIONS`). No form differs: no sampler's create info chains
`VkSamplerBorderColorComponentMappingCreateInfoEXT` on any device, since a sampler in the arrays
meets every view and that structure names one mapping. With the feature, an opaque-black border
sampled through a view whose component mapping is not the identity (a texture's swizzle, or the
mapping its pixel format takes) reads through that mapping, as Metal's border reads through the
swizzle. Without it Vulkan leaves that texel undefined ([Known gaps of textures](TEXTURE-GAPS.md)).

| Border-swizzle feature | Structure | Used for |
|---|---|---|
| `borderColorSwizzle` | `VkPhysicalDeviceBorderColorSwizzleFeaturesEXT` | Vulkan requires it of a device that lists the extension; enabled with the one below |
| `borderColorSwizzleFromImage` | `VkPhysicalDeviceBorderColorSwizzleFeaturesEXT` | an opaque-black border through a swizzled view, read through the view's mapping with no mapping on the sampler |

## Linear attachments

Where the device lists `VK_NV_linear_color_attachment`, device creation enables it, and its
feature below where the device reports it, which Vulkan requires of a device that lists it. An
exported surface's plane takes one of the surface's two forms by the device's queries, and with
the feature an opaque handle's `LINEAR` image whose format's linear tiling features carry
`VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` in place of the colour attachment bit holds
the plane in place, marked ([Exported surfaces](SHARED-WITH-OTHERS.md#exported-surfaces)). The format query then chooses one of two forms for
a pass over the plane: a device whose linear tiling offers the format as a colour attachment
renders the plane in place in every pass; on one that offers it only through that bit, a pass of
marked planes alone renders them in place, and a pass that mixes one with another attachment
renders it through its stand-in, an optimal image of the runtime's, with a counted copy into the
plane at the pass's end and, where the pass loads the plane, a counted copy out of it at its
begin ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)). The RTX 3090 and the RTX 5080 Laptop GPU list it; their
linear tiling carries that bit, not the colour attachment bit, for every plane format measured, and
so does their `DRM_FORMAT_MOD_LINEAR` modifier for each of those formats it is listed for.

| Linear-attachment feature | Structure | Used for |
|---|---|---|
| `linearColorAttachment` | `VkPhysicalDeviceLinearColorAttachmentFeaturesNV` | a `LINEAR` surface plane rendered as a linear colour attachment |

## Fault reports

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
driver, what the runtime was freeing and had freed, each command buffer in flight with the pipelines
it holds, and when pipelines were last destroyed (`LossTiming`, one line by its `Display`). The line
has seven parts, joined by "; ":

- "the completion thread last saw a completion 2.345 s before the loss, with 0 command buffers in
  flight then", or "the completion thread saw no completion before the loss";
- "the submit thread met the loss", "the completion thread met the loss" or "the consumer reported
  the loss" (`LossTiming::met_by`);
- "the failing call returned it after 0.000125 s in the driver" (`LossTiming::call_nanos`), with
  ", while a free of the runtime's ran" or ", while no free of the runtime's ran" after it for a
  `vkQueueSubmit2` (`LossTiming::call_met_free`), or "the runtime did not time the failing call";
- "1 frees in flight at the loss" (`LossTiming::frees_in_flight`: `Gauges::frees_in_flight` as the
  loss came);
- "2 ranges freed from 1 s before the last completion on, oldest first: " and each range as a fault
  report names it, its ages counted back from the loss (`LossTiming::freed`), or "no range freed from
  1 s before the last completion on"; from 1 s before the loss, where the completion thread saw no
  completion;
- "1 command buffers in flight at the loss, oldest first: 0x13 of queue 2, committed 10.900 s before,
  begun and not ended, 3 pipelines, last made: render 0x2a (link 11.000 s before in 0.000020 s, compiled, beside 0 others, on worker-1;
  library 11.020 s before in 0.017400 s, compiled, beside 2 others, on worker-1)", or "no command buffer in flight at
  the loss" (`LossTiming::unfinished`);
- "2 kernels in flight, of translator 0.2.0/2606: compute 0x7 [7 buffers bound, 4 read only, 3
  written, 1 loaded again after a store], compute 0x8 [2 buffers by address, 1 read only, 1 written, 0
  loaded again after a store, and memory by loaded pointers]" (`HeldPipeline::kernel`), or nothing
  where those command buffers hold no kernel;
- "the last pipelines destroyed 12.000 s, 11.500 s before", or "no pipeline destroyed"
  (`LossTiming::pipelines_destroyed`: the last 8 `vkDestroyPipeline` calls).

`LossTiming::unfinished` names the oldest 64 command buffers in flight at the loss, each submitted by a
`vkQueueSubmit2` that succeeded and not seen complete, however many committed after it have finished;
those of a failing `vkQueueSubmit2` itself are only among `Device::recent_command_buffers`. Each has
its tag, its queue, its commit's host time, how far the GPU had come in it, and every pipeline state its encoders set and every
variant of a kernel its dispatches ran (`HeldPipeline`), each with its functions' hashes and the
driver calls that made its pipelines (`PipelineCreation`): what the call made (a whole pipeline, a
library, a link of two), when, for how long, on which thread, whether the pipeline cache answered it,
and how many other such calls the driver was running as it began. The line names of each command buffer its 4 most recently made pipelines, each with its last 4
calls. Every kernel among the pipelines is named once, up to 32 of them, with how it uses its buffers
(`HeldKernel`): how many it only reads, how many it writes, how many of those it may load again after
a store of its own, whether they are bound or reached by address, and whether it also uses memory
through pointers it loads. The translator counts them once, as it compiles the kernel, over the
instructions there are; they are kept with the state and in the cache directory. The version before
them is the translator's, with its `SEMANTICS_VERSION`. The text holds no name and no code of a
kernel. A translated kernel module and a render state's content each keep their last 16 such calls,
written as each returns; each `vkDestroyPipeline` on the reaper thread notes its time. The list of
command buffers is read at the loss from what the completion side holds to retire them, so a commit, a
draw and a dispatch do nothing for it.

How far the GPU had come in one (`UnfinishedCommandBuffer::progress`, a `GpuProgress`) is which of
the two timestamps it writes for its GPU times the driver reports written, read once, at the loss,
with no wait: neither ("not begun"), the start alone ("begun and not ended"), or the end ("ended",
which the runtime had not yet seen). It says no more than that: the GPU begins a command buffer while
the ones before it still run, so several can be begun, and what a lost device wrote last may not
have reached memory. A driver may refuse the read, and the line then says "the driver gave no
timestamps" with its answer. By the sources of three open drivers (RADV, ANV and NVK of Mesa 26.3.2),
each refuses every such read once a call of its own has reported the loss: a loss the submit thread
met there has no timestamps, one the completion thread met by a false progress value may have them.
So the runtime reads them before its other calls at a loss, and the line says who met it. On lavapipe
the read waits for the device to be idle. This is tested with a stand-in for the loss, and has not
been seen after a real one.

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

## Extended dynamic state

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

## Render area granularity

Where the device lists `VK_KHR_maintenance5`, device creation enables it, and its feature below,
which Vulkan requires of a device that lists it. `Device::render_area_granularity` gives the
driver's answer to `vkGetRenderingAreaGranularityKHR`, asked once at the device's making for a pass
of one `BGRA8Unorm` colour attachment: the width and height a render pass's area is best a multiple
of, which is a tiled GPU's tile and `[1, 1]` where the driver prefers none. It is `None` on a
device that does not list the extension. The runtime's own passes do not read it. Vulkan 1.0's
`vkGetRenderAreaGranularity`, which needs no extension, is not asked instead: Mesa's shared answer
to it is 1 by 1, which KosmicKrisp gives too, whose answer to the other is the Apple GPU's tile
(read in Mesa's source).

The feature chooses no form: without it a copy between a 1D texture and one of another type is
refused. Of what else it changes, `vkGetDeviceProcAddr` answers null for a core
command past the asked Vulkan 1.3, of which the runtime loads none, and a point whose shader writes
no size is one pixel wide.

| Maintenance feature | Structure | Used for |
|---|---|---|
| `maintenance5` | `VkPhysicalDeviceMaintenance5FeaturesKHR` | the granularity of a render pass's area, a copy between a 1D texture and one of another type, and the usage flag of an indirect command buffer's preprocess buffers |

## Indirect draws

Where the device does not list both `VK_EXT_device_generated_commands` and `VK_KHR_maintenance5`
and reports both features below, device creation enables the two, and an indirect command buffer's commands run as
multi-draws over their records ([Draws over the records](INDIRECT-COMMAND-BUFFERS.md#draws-over-the-records)); where it lacks either, creation
enables neither for them, and an indirect command buffer is refused
(`IndirectCommandsKind::Extension`).

| Indirect-draw feature | Structure | Used for |
|---|---|---|
| `multiDrawIndirect` | `VkPhysicalDeviceFeatures` | an execution's commands as the draws of one `vkCmdDrawIndirect` over their records |
| `drawIndirectCount` | `VkPhysicalDeviceVulkan12Features` | the same over a range a buffer holds, each part's count the count kernel's (`vkCmdDrawIndirectCount`) |

## Restart index

Where the device lists `VK_EXT_primitive_restart_index` and reports the feature below, device
creation enables both, and neither otherwise (`floor::RESTART_INDEX_EXTENSIONS`). With them an
encoder's indexed strips restart at any index
(`Device::supports_primitive_restart_index`); without them an index other than the type's all-ones
one is refused, `Gap::Draw` of `DrawKind::PrimitiveRestartIndex` ([Known gaps of render encoders](RENDER-ENCODER-GAPS.md)),
and no answer chooses a second form. The translator is told of neither. These devices list it
(vulkaninfo on each): the Radeon RX 7900 XTX, RX 550 and 780M (RADV, Mesa 26.3.2), the RTX 3090 and
RTX 2080 (NVIDIA 620.85.02), the RTX 5080 Laptop (NVIDIA 615.71.09), the Iris Xe (ANV, Mesa 26.2.6)
and lavapipe (Mesa 26.2.4, 26.2.6 and 26.3.2). MoltenVK and KosmicKrisp were not read.

| Restart-index feature | Structure | Used for |
|---|---|---|
| `primitiveRestartIndex` | `VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT` | an indexed strip that restarts at the encoder's own index |

Where a device lists `VK_EXT_primitive_topology_list_restart` and reports the feature below, device
creation enables both, and neither otherwise (`floor::LIST_RESTART_EXTENSIONS`), whether it has a
restart index or not. With them an encoder's indexed lists restart too, where it asks for that
(`Device::supports_primitive_restart_in_lists`): at their type's all-ones index, and at any other
with a restart index. Without them it is refused, `Gap::Draw` of
`DrawKind::PrimitiveRestartInLists`, and no answer chooses a second form. The
feature's twin for patch lists is never enabled, and the translator is told of none of it. Each
device named above lists this extension and reports its feature too, under the same drivers
(vulkaninfo on each). A GTX 1060 under NVIDIA 580.178.04 lists it and no restart index
(`profiles/nvidia-pascal-linux.json` of the validation crate), so its strips and lists restart at the
all-ones index alone.

| List-restart feature | Structure | Used for |
|---|---|---|
| `primitiveTopologyListRestart` | `VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT` | an indexed list that restarts |

## Depth clip control

Where a device lists `VK_EXT_depth_clip_control` and reports the feature below, device creation
enables both, and neither otherwise (`floor::DEPTH_CLIP_CONTROL_EXTENSIONS`). With them the device
takes a render pass in OpenGL mode, and `Device::supports_open_gl_depth_mode` is true. Without them it
is false and such a pass is refused, `Gap::RenderPass` of `RenderPassKind::OpenGlMode`: the runtime
moves no depth in the shader instead, so a consumer asks first, leaves the pass's flag unset on such
a device and maps clip space's z itself. No answer chooses a second form.
The translator is told of neither. Every device profile of the validation crate but the floor's
reports both: RADV, ANV, NVIDIA from Pascal on, lavapipe and MoltenVK; and Mesa 26.3.2's KosmicKrisp
does, by its source.

| Depth-clip-control feature | Structure | Used for |
|---|---|---|
| `depthClipControl` | `VkPhysicalDeviceDepthClipControlFeaturesEXT` | a clip volume whose z reaches from `-w` |

## Mesh stages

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
object grid past the task count or total is drawn in pieces ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)).

## Enabled, not stated

Device creation enables each item below where its own rule says, and the translator's description
of the device never states it, though the translator names it. Every other feature and extension
creation enables that the translator names, the description states.

| Item | Kind | Why it is not stated |
|---|---|---|
| `maintenance5` | feature (`VkPhysicalDeviceMaintenance5FeaturesKHR`) | enabled where the device lists the extension (Render area granularity). Stated, the translator would hold `A8Unorm` in `A8_UNORM` where a device has it and in `R8_UNORM` read as `(0, 0, 0, r)` where it does not, a second form chosen by a query; it is held in `R8_UNORM` on every device ([Known gaps of textures](TEXTURE-GAPS.md)) |
| `VK_KHR_maintenance5` | extension | as `maintenance5` |

`tests::feature_enables` holds this table to the code: an item creation enables that the
translator names reaches the description unless a row here names it, and a row names an item
creation enables, that the translator names, and that the description does not state. Every other
feature the translator's profile reads is enabled where the device reports it: on every committed
device profile, and under `--cfg m2v_cpu_icd` on the machine's CPU device, the test derives the
profile with and without each feature the device reports that creation does not enable, and fails
on one that changes the profile and has no row here.

The test `tests::floor` holds these tables equal to the code, checks that each missing item is
named, and, under `--cfg m2v_gpu` or `--cfg m2v_cpu_icd`, checks every device the machine's
Vulkan loader lists.
