# The command line

```sh
cargo install --git https://github.com/steelbrain/metal2vulkan metal2vulkan --features cli
```

The command compiles one pipeline of a metallib, an AIR bitcode module or an LLVM text module
(`.ll`) for the device a Khronos profiles JSON describes, and writes its SPIR-V:

```sh
# A kernel: one module.
metal2vulkan library.metallib kernel.spv --profile device.json --function my_kernel

# A render pipeline: one module per stage (pipeline.vert.spv, pipeline.frag.spv).
metal2vulkan shaders.air pipeline.spv --profile device.json \
  --function vertex_main --fragment fragment_main --vertex-descriptor vertex.json \
  --color-format 0:BGRA8Unorm --depth-format Depth32Float

# The pipeline's layout, interface, dependencies and stages as JSON.
metal2vulkan kernel.ll kernel.spv --profile device.json --emit-meta kernel.json
```

- `--profile` is required: the crate ships no device description. Any Khronos profiles JSON works;
  [`crates/metal2vulkan-validation/profiles/`](../crates/metal2vulkan-validation/profiles) has
  examples, from a bare Vulkan 1.2 device to desktop GPUs and MoltenVK. A profile compiles under
  the identity pointer and handle domains, the only form, so a profile without
  `bufferDeviceAddress` and `shaderInt64` is refused. `--device FILE` takes its place with a
  device description as JSON (`{"description": ...}`), which is how a runtime's compile device is
  reproduced: metal2vulkan-runtime's is the description restricted to the features it enables.
- Without `--function` it compiles the library's only kernel or vertex function. A kernel with
  `--color-format` compiles as a tile pipeline. A post-tessellation vertex function adds
  `.tesc.spv` and `.tese.spv` modules; on a device without `tessellationShader` it answers
  `FALLBACK`, naming the feature. `--tessellation FILE` sets its tessellation state (the JSON form
  of `TessellationDescriptor`: its maximum factor, partition mode, factor format, step function,
  winding, control-point index type and factor scale, for example
  `{"max_tessellation_factor": 64, "partition_mode": "Pow2", "factor_format": "Half",
  "factor_step_function": "Constant", "output_winding_order": "CounterClockwise",
  "control_point_index_type": "UInt32", "factor_scale_enabled": false}`); without it the pipeline
  has no tessellation state of its own, which is Metal's default state.
- A vertex function that returns no value, with no `--fragment`, compiles with rasterization
  disabled, the one pipeline Metal makes of it.
- A compile that needs a pipeline input fails naming it and the option that supplies it:
  `--constant ID:TYPE:VALUE` for a function constant, `--stage-input FILE` or
  `--vertex-descriptor FILE` for a stage-input or vertex descriptor (as JSON).
- A `.ll` input is assembled with `llvm-as` (LLVM 21 or newer). Each module written is checked with
  `spirv-val` when it is found, under the environments the library states for the device;
  `--no-spirv-val` skips it. Both tools come from `PATH`, or from `METAL2VULKAN_LLVM_AS` and
  `METAL2VULKAN_SPIRV_VAL`.
- Success prints a line with `PASS` and exits 0. Failure prints `metal2vulkan: FALLBACK (<why>)`,
  writes nothing, and exits 2; a failure after the inputs are read also writes a repro bundle
  under `$TMPDIR/metal2vulkan-repros` (or `METAL2VULKAN_REPRO_DIR`), whose `repro.sh` replays it.
- `metal2vulkan --help` lists every option.
