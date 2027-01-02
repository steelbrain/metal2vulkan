# metal2vulkan-runtime

The Metal API on Vulkan, with one path for every device.

Its public API holds the instance and the device; memory blocks, taken or imported from the
consumer's memory, and the buffers and heaps in them; textures, sampler states and their indices;
exported surfaces, and drawables' textures and their presents; command queues, command buffers,
events and fences; compute, blit and render encoders, with mesh draws, function tables and
indirect command buffers, and their pipeline states; the device's counters; and `floor`, the check
of a Vulkan device against the [floor](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/FLOOR.md).

Every fallible call returns an `Error`, and `Error::basis` says where a refusal's belief comes from:
Metal's own refusal, measured or in Apple's words, the device's lack, or this crate's own gap or cap.

## Install

0.2.0 is not on crates.io yet; depend on a git revision:

```toml
[dependencies]
metal2vulkan-runtime = { git = "https://github.com/steelbrain/metal2vulkan", rev = "<sha>" }
```

It opens the system's Vulkan loader at run time and needs a Vulkan 1.3 device with what the
[floor](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/FLOOR.md) lists. On macOS that is Mesa's driver for Apple GPUs (KosmicKrisp);
MoltenVK is below the floor.

## A first program

[`examples/add_arrays.rs`](https://github.com/steelbrain/metal2vulkan/blob/HEAD/crates/metal2vulkan-runtime/examples/add_arrays.rs) adds two arrays on
the GPU. From a clone of the repository:

```sh
cargo run -p metal2vulkan-runtime --example add_arrays
```

Metal's calls keep their names, in Rust's spelling. The one large difference is memory: the program
takes blocks from the device and chooses where in them each buffer lies.

```rust
let instance = Instance::new(&[])?;
let device = first_device(&instance)?;
// ...
let library = Library::parse(&std::fs::read(Path::new(&package).join(air))?)?;
let function = FunctionDescriptor::new(library.function("add_arrays")?);
let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
let state = device.new_compute_pipeline_state(&descriptor, |_samplers| Ok(Vec::new()))?;

// Three buffers in one block of Shared memory. The caller chooses where each one lies.
let length = (COUNT * size_of::<f32>()) as u64;
let place = device.heap_buffer_size_and_align(length, 0);
let stride = place.size.next_multiple_of(place.align);
let block = device.take_block(MemoryClass::Shared, 3 * stride)?;
let new_buffer = |at: u64| device.new_buffer(block.id, at * stride, length, Some(0));
let (mut a, mut b, mut sum) = (new_buffer(0)?, new_buffer(1)?, new_buffer(2)?);
// ...
// One command buffer with one dispatch: a thread for each element.
let queue = device.new_command_queue(64)?;
let commands = queue.command_buffer()?;
let mut encoder = commands.compute_command_encoder(DispatchType::Serial)?;
encoder.set_compute_pipeline_state(&state)?;
for (index, buffer) in [&a, &b, &sum].into_iter().enumerate() {
    encoder.set_buffer(Some(buffer), 0, index as u32)?;
}
let width = state.thread_execution_width();
encoder.dispatch_threads([COUNT as u32, 1, 1], [width, 1, 1])?;
encoder.end_encoding();
commands.commit()?;
commands.wait_until_completed()?;
```

A program that runs more than once should name a directory for the lowered functions and the
pipeline cache (`DeviceOptions::pipeline_cache_dir`, [The cache
directory](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/COMPUTE-PIPELINES.md#the-cache-directory)). The runtime uses none that
other users can write to.

## The guide

The guide is in the repository, one subject a page:

| Page | Holds |
|---|---|
| [The runtime's device and the consumer's part](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/DEVICE.md) | <a id="the-macos-release"></a>The macOS release; <a id="known-gaps-of-the-macos-release"></a>Known gaps of the macOS release; <a id="what-the-consumer-implements"></a>What the consumer implements; <a id="instance-and-device"></a>Instance and device; <a id="teardown"></a>Teardown; <a id="counters"></a>Counters; <a id="one-path-for-every-device"></a>One path for every device; <a id="encoder-calls"></a>Encoder calls |
| [Floor](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/FLOOR.md) | <a id="floor"></a>Floor; <a id="extensions"></a>Extensions; <a id="features"></a>Features; <a id="portability-features"></a>Portability features; <a id="step-rates"></a>Step rates; <a id="min-lod-clamps"></a>Min-LOD clamps; <a id="64-bit-image-atomics"></a>64-bit image atomics; <a id="fill-modes"></a>Fill modes; <a id="alpha-to-one"></a>Alpha to one; <a id="quad-control"></a>Quad control; <a id="pixel-interlock"></a>Pixel interlock; <a id="barycentrics"></a>Barycentrics; <a id="limits"></a>Limits; <a id="queue-family-and-memory-types"></a>Queue family and memory types; <a id="chosen-by-a-query"></a>Chosen by a query; <a id="attachment-reads"></a>Attachment reads; <a id="image-layouts"></a>Image layouts; <a id="capture-and-replay"></a>Capture and replay; <a id="pipeline-libraries"></a>Pipeline libraries; <a id="provoking-vertex"></a>Provoking vertex; <a id="colour-writes-turned-off"></a>Colour writes turned off; <a id="bound-kernel-buffers"></a>Bound kernel buffers; <a id="constant-views"></a>Constant views; <a id="border-swizzle"></a>Border swizzle; <a id="linear-attachments"></a>Linear attachments; <a id="fault-reports"></a>Fault reports; <a id="extended-dynamic-state"></a>Extended dynamic state; <a id="render-area-granularity"></a>Render area granularity; <a id="indirect-draws"></a>Indirect draws; <a id="restart-index"></a>Restart index; <a id="depth-clip-control"></a>Depth clip control; <a id="mesh-stages"></a>Mesh stages; <a id="enabled-not-stated"></a>Enabled, not stated |
| [Memory blocks and buffers](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/MEMORY.md) | <a id="memory-blocks-and-buffers"></a>Memory blocks and buffers; <a id="replaying-a-blocks-address"></a>Replaying a block's address; <a id="the-consumers-mappings"></a>The consumer's mappings; <a id="shared-memorys-coherence"></a>Shared memory's coherence |
| [Memory shared with other APIs](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/SHARED-WITH-OTHERS.md) | <a id="imported-blocks"></a>Imported blocks; <a id="exported-blocks"></a>Exported blocks; <a id="exported-surfaces"></a>Exported surfaces; <a id="the-hand-over-contract"></a>The hand-over contract |
| [Known gaps of memory blocks](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/MEMORY-GAPS.md) | <a id="known-gaps-of-memory-blocks"></a>Known gaps of memory blocks |
| [Set 1 and index grants](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/SET-1.md) | <a id="set-1-and-index-grants"></a>Set 1 and index grants |
| [Textures and samplers](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/TEXTURES.md) | <a id="textures"></a>Textures; <a id="a-textures-contents-saved-and-restored"></a>A texture's contents, saved and restored; <a id="sampler-states"></a>Sampler states |
| [Known gaps of textures](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/TEXTURE-GAPS.md) | <a id="known-gaps-of-textures"></a>Known gaps of textures |
| [Queues, command buffers and events](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/QUEUES.md) | <a id="queues-command-buffers-and-events"></a>Queues, command buffers and events; <a id="quiesce-and-exit"></a>Quiesce and exit; <a id="known-gaps"></a>Known gaps |
| [Compute encoders](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/COMPUTE-ENCODERS.md) | <a id="compute-encoders"></a>Compute encoders |
| [Blit encoders](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/BLIT-ENCODERS.md) | <a id="blit-encoders"></a>Blit encoders; <a id="known-gaps-of-blit-encoders"></a>Known gaps of blit encoders |
| [Compute pipeline states](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/COMPUTE-PIPELINES.md) | <a id="compute-pipeline-states"></a>Compute pipeline states; <a id="the-cache-directory"></a>The cache directory; <a id="kernels-past-the-stage-bound"></a>Kernels past the stage bound; <a id="visible-function-tables"></a>Visible-function tables |
| [Known gaps of pipeline states](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/COMPUTE-PIPELINE-GAPS.md) | <a id="known-gaps-of-pipeline-states"></a>Known gaps of pipeline states |
| [Render pipeline states](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/RENDER-PIPELINES.md) | <a id="render-pipeline-states"></a>Render pipeline states; <a id="known-gaps-of-render-pipeline-states"></a>Known gaps of render pipeline states |
| [Render encoders](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/RENDER-ENCODERS.md) | <a id="render-encoders"></a>Render encoders |
| [Known gaps of render encoders](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/RENDER-ENCODER-GAPS.md) | <a id="known-gaps-of-render-encoders"></a>Known gaps of render encoders |
| [Indirect command buffers](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/INDIRECT-COMMAND-BUFFERS.md) | <a id="indirect-command-buffers"></a>Indirect command buffers; <a id="draws-over-the-records"></a>Draws over the records; <a id="dispatches"></a>Dispatches; <a id="mesh-draw-commands"></a>Mesh draw commands; <a id="known-gaps-of-indirect-command-buffers"></a>Known gaps of indirect command buffers |
| [Presenting](https://github.com/steelbrain/metal2vulkan/blob/HEAD/docs/runtime/PRESENTING.md) | <a id="presenting"></a>Presenting; <a id="destroying-a-swapchain"></a>Destroying a swapchain; <a id="known-gaps-of-presenting"></a>Known gaps of presenting |
