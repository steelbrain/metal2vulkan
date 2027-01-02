# Compute pipeline states

- `Device::new_compute_pipeline_state(&ComputePipelineDescriptor, sampler_ids)` is
  `newComputePipelineStateWithDescriptor:options:reflection:error:` without reflection. The
  translator compiles the kernel on the calling thread, which waits for it, within its 20-second
  budget per lowering, for what device creation enabled and under its identity domains: each
  buffer argument is the guest address of the bound buffer plus its offset, and each texture and
  sampler argument the bound object's resource ID, pushed; set 1 is the only descriptor set a
  kernel reads. A refusal of the translator is `Error::Translation`, whose `functions` names the
  kernel by its own name in its library and whose text prints it, for the program's log as the
  text of Metal's `NSError` is; nothing decides by it. A kernel the consumer compiled has no name
  there.
- The creation answers no reflection and takes no `MTLPipelineOption`: the descriptor's
  `reflection` answers what `MTLComputePipelineReflection` does, and the options are the
  consumer's (`MTLPipelineOptionFailOnBinaryArchiveMiss`, `MTLPipelineOptionArgumentInfo`,
  `MTLPipelineOptionBufferTypeInfo` and `MTLPipelineOptionBindingInfo`).
- `Device::translator` (no Metal counterpart) is the translator device creation built. A state of
  a kernel function lowers each module, the plain one and its variants, on it under
  `LoweringInputs::kernel_variant` of the inputs its `kernel_inputs_read` gives the descriptor's,
  so a consumer that lowers a variant there gets the module the state runs.
- What a state compiles is its content, never the state: its descriptor's kernel with its
  constant values, linked functions and dynamic libraries, the descriptor's fields that change
  the compile (the translator's `Device::compute_pipeline_key`), and its
  `requiredThreadsPerThreadgroup`. Every state of one content shares one compiled kernel: its
  translation, its modules' words and their `VkPipeline`s (each made through a shader module of
  its own, gone once the create returns), its variants and its precision notes.
  The device's map holds the last 2,048 contents used, so a state of a content it holds costs a
  lookup and its samplers' numbering, and compiles nothing. Past them the map forgets the least
  recently used content, which every state that took it keeps; a compiled kernel goes once its last
  state and the map have let it go. Each state numbers its own samplers. `Gauges::kernels` counts
  the compiled kernels alive and `Gauges::kernel_entries` the map's entries.
  The bound is one count on every device, as a content is small beside what making it again costs:
  on an RTX 2080 (NVIDIA 620.85.02), 2,047 contents of the conformance suite's that no state held
  took 91 MiB of the process's heap, 45 KiB each, of it 8 KiB the runtime's own; larger shaders take
  more. Lavapipe keeps more in each pipeline: 1.7 GiB for the same contents, 860 KiB each, which it
  frees at the first submission after they go.
- A state of a kernel function keeps its descriptor, which its later variants are lowered from,
  and its content keeps the kernel's linked functions, which number its function handles. A
  function (the translator's `Function`) keeps its own module and its library's function table,
  not its library: the library keeps each module in an allocation of its own, which its functions
  share, so while the library lives each module is held once, and once the guest releases it a
  state keeps its functions' modules alone. A render state keeps its functions the same way.
- `Device::forget_idle_contents(idle)` (x86Sim's, no Metal counterpart) forgets the map's entries,
  compute and render, that nothing else holds (no state, and no command buffer that has not
  retired) and whose last lookup or keep is at least `idle` old, and answers how many: for a
  long-lived consumer whose programs come and go, whose map otherwise holds the contents of
  programs that ended, with their `VkPipeline`s, up to the 2,048 for the device's life. Each goes
  at once; a later state of its content compiles it again, from the cache directory's lowerings
  where it holds them. An entry a live state holds stays, so a later state of its content shares
  it rather than compiling a second.
- A content the map does not hold is lowered from the device's stage entries (the translator's
  `StageEntries`), which every compute and render creation of the device reads: a module is
  decoded once for the device and a stage specialized once for its function, constants, links
  and call-stack depth, not once a content. Functions whose constants alone differ and leave them
  the same code share one entry and one lowering of it, each content keeping its own key. They hold
  at most 128 specialized entries in 64 MiB and 64 module decodes in 32 MiB, and forget the least
  recently used past them;
  `Gauges::stage_entries` counts what they hold and `Gauges::stage_entry_bytes` its bytes.
- A state numbers samplers as Metal's pipeline creation does (`NumberedSampler`, in Metal's
  order): each constexpr sampler its kernel uses, then one where it reads a texture and one where
  it writes one. `sampler_ids` takes that list once the kernel is lowered and answers an index
  for each, which the consumer numbers as Metal does, from its sampler grants
  (`Refusal::SamplerIds` for another count; an error it answers is the call's). A constexpr
  sampler the kernel samples through takes, before the call returns, the device sampler of each
  use the kernel has (`CombinedSampler::constexpr_sampler`, normalized; a pixel sampler's coordinate
  is scaled in the shader) at its index of the sampler arrays, a plain use's beside it in the border
  array, shared by create info with the sampler states'. States that number one constexpr sampler at
  one index share its elements; a constexpr sampler of other state words, or a sampler state, made
  at that index takes it, as any object made at a held index does (above), and a later state that
  numbers the constexpr sampler there takes it back, with every element the constexpr sampler holds.
  The last of its states to go writes the arrays' defaults back and frees the index, where the
  constexpr sampler still owns it. The consumer keeps a constexpr sampler's index from the program's
  sampler states while a state numbering it there lives; rt does not check it. The read and write
  samplers take nothing at their indices. Once `sampler_ids` has answered, a call that fails holds
  none of the indices.
- Every kernel is lowered at creation, and each of its variants at its first need (below). The translator answers, lowering nothing
  (`Device::kernel_observes_partition`), whether it observes its threadgroup partition (it holds
  threadgroup memory, a barrier, fence or atomic of threadgroup or SIMD-group scope, a SIMD-group
  or quad function, or reads a builtin of the partition; the translator decides from its AIR),
  unless the cache directory holds the kernel's partial-threadgroups variant or the answer a
  device before it kept there, either of which answers it. A
  kernel that does not observe it is lowered as that variant, which runs a direct dispatch in
  workgroups of the runtime's, whatever its threadgroup size:
  - a grid of a kernel that is image-only (`CompiledFunction::is_image_only`: it samples,
    gathers or reads a texture, and loads, stores and updates atomically nothing through a
    `device` pointer; `constant` loads and texture writes are allowed) in workgroups of 16 by 16
    by 1 where it is one deep, on one `VkPipeline`, the state's main one (below), and of its
    tile (below) where it is deeper, on one `VkPipeline` per tile, made at the kernel's first
    dispatch at that tile, which waits for it, each thread's position the workgroup's origin plus
    its place in it, with no decode. Those pipelines are kept with the kernel's others, at most
    one per tile of the 45 a rule's tile can be. A tile deeper than 64 runs as one row of its 256
    threads (below);
  - a grid of any other such kernel in tiles: workgroups of 256 threads on one `VkPipeline`, the
    state's main one, each one tile of the grid, which its region carries. A thread's position is
    the tile's origin plus its index masked and shifted by the tile's sides, with no division.

  A tile has power-of-two sides whose product is 256. The translator's `pipeline::grid_tile`
  picks a tiling kernel's from the grid's extents alone: launching the fewest threads past the
  grid, then with the fewest tiles partly past it, then the shallowest, then (where the grid has
  two rows or more) the height nearest 2, then the widest. An image-only kernel's tile is picked
  from the grid and the call's threadgroup size: the fewest threads launched past the grid, then
  the fewest tiles partly past it, then the depth nearest the threadgroup's (the shallower of two
  as near), then the most square in `x` and `y`, then the wider. So threadgroups of 8x8x4 over a
  grid that 8x8x4 tiles divide run in 8x8x4, and threadgroups one deep in the square 16x16x1,
  the state's main pipeline, wherever 16x16x1 tiles divide the grid. Where the workgroups
  do not divide the grid, the dispatch's regions are flagged ragged (the translator's
  `NONUNIFORM`), and an invocation past the grid returns before the kernel's body: only there does
  a thread compare its position with the grid's last thread, inside one branch on the flag. Every
  other dispatch, on the same pipeline, branches past that test. An indirect dispatch runs at its
  own threadgroup size, unflagged. A kernel that observes its partition is lowered plainly: its
  whole `dispatch_threads` grids, `dispatch_threadgroups` and
  `dispatch_threadgroups_with_indirect_buffer` run the plain module at their own size, and a
  `dispatch_threads` grid that is not a whole number of threadgroups runs its partial-threadgroups
  variant at its size, its regions flagged ragged (`Metrics::partial_variant_ragged_grids` counts those dispatches;
  `Metrics::partial_variant_whole_grids` stays 0). A ragged grid whose threadgroup memory, the
  lengths set with the variant's own, passes the device's `maxComputeSharedMemorySize` once the
  variant's predicated walk adds its 4-byte vote word (a barrier in a loop; the plain module holds
  none, and a variant whose own memory leaves no room for it votes in a word of that memory) is
  refused as `Limit::ThreadgroupMemory`. The translator gives a kernel no order of the
  accesses Apple's SIMD-group lockstep orders ([Accepted differences](../ACCEPTED-DIFFERENCES.md)), so only the
  kernel's own barriers, fences, atomics of threadgroup or SIMD-group scope, SIMD-group and quad
  functions, threadgroup memory and builtins of the partition observe it.
- A threadgroup deeper than 64, the floor's `maxComputeWorkGroupSize[2]`, runs as one row of its
  threads, a workgroup of `x·y·z` by 1 by 1, each thread's position its index unflattened in
  Metal's order (the translator's `SpecKey::DeepThreadgroup`), on every device alike; any other
  threadgroup is its own workgroup. A kernel's threadgroup memory, barriers, SIMD groups and grid
  are the same either way, an indirect dispatch's included. So every threadgroup Metal allows,
  up to 1,024 threads on any axis, runs on every device, and `MetalDeviceProperties` on the
  runtime's profile reports 1,024 on each axis of `max_threads_per_threadgroup`. The form follows
  from the size, which keys a `VkPipeline` already, so it adds none, and the most a kernel makes
  is the same with it or without: for its direct dispatches, one for the tiles of a kernel that
  runs its grid in tiles, 46 for an image-only one (the square one and one per tile, three of
  whose tiles are deeper than 64), and for one that observes its partition one per threadgroup
  size and threadgroup memory lengths; for any kernel's indirect dispatches, one per size and
  lengths.
- A kernel whose SIMD groups run one per subgroup of 32 (pinned where the device lists compute in
  `requiredSubgroupSizeStages` with 32 between its sizes, or the device's own 32), or one per
  32-lane cluster of a 64- or 128-lane subgroup, runs only workgroups of whole subgroups. So does
  a kernel whose every cross-lane operation is a quad operation, on a device that lists compute in
  `requiredSubgroupSizeStages`, whose narrowest subgroup is below 32 lanes and at least 4 and whose
  widest is at most 32: it pins no size, takes its quads from the subgroup at the size the device gives
  (`ALLOW_VARYING_SUBGROUP_SIZE`), and runs only workgroups of whole subgroups of
  `maxSubgroupSize`.
- Such a kernel also has an emulated-SIMD-group variant, whose SIMD groups exchange through
  threadgroup memory between workgroup barriers. A threadgroup that is not whole subgroups (one of
  80 or of 1 thread, or of 32 on a device of 64-lane subgroups) runs it at its own size, the last
  SIMD group partly filled, as Metal runs it. In a threadgroup of one thread the module's
  exchanges pass no barrier. `Metrics::emulated_simdgroup_dispatches` counts the dispatches that
  ran it.
- A kernel that observes its threadgroup partition and runs only whole subgroups has a fourth
  module, its partial-threadgroups variant on emulated SIMD groups
  (`KernelVariant::EmulatedPartialThreadgroups`), which runs a `dispatchThreads` grid that is not
  whole threadgroups at a threadgroup that is not whole subgroups. Its dispatches count in
  `emulated_simdgroup_dispatches` and `partial_variant_ragged_grids`. The translator's refusal of
  it is the dispatch's `Gap::PartialThreadgroups` (site `SimdGroups`), and any other failure is
  reported as itself.
- Each of these three variants is lowered at its first need, once, through the cache directory: by
  the first `prepare_dispatch` call (below) or dispatch that needs it, on its calling thread, and a
  thread that needs it meanwhile waits for that one. Of a state that declares its threadgroup size
  (its main pipeline's, below), the creation lowers the partial-threadgroups variant, and the
  emulated-SIMD-group one where that size is not whole subgroups. A dispatch's lowering is counted
  in `Metrics::translations_at_encode` ([Known gaps of pipeline states](COMPUTE-PIPELINE-GAPS.md)), which a consumer
  whose pre-pass prepares every dispatch keeps at 0. Its lowering is the same bounded translation as
  any other, and what it is refused for is the dispatch's refusal, never the creation's.
- The dispatch region (two `uvec4`) gives every direct dispatch's kernel Metal's grid: its first
  threadgroup (0, or a split piece's), the threadgroup size packed as
  `(x-1) | (y-1) << 10 | (z-1) << 20`, and Metal's threads per grid; an indirect dispatch pushes a
  zero grid, and its kernel takes the grid from its threadgroup count. Outside the tiles the packed
  size is the pipeline's own workgroup size, so the kernel's `MultiRegion` constant stays at its
  default, 0, and the kernel takes the size from its workgroup size, with no decode.
- What a state's creation is given it makes there, as Metal compiles a state when it is made, up
  to the driver's create of its main pipeline: the kernel's whole module, and the variants the
  threadgroup size it declares needs (above), with every refusal of the whole module and Metal's own
  errors, and the samplers' numbering; then it answers. The main pipeline is the one `VkPipeline`
  whose key the descriptor holds: a tiling kernel's tiles' or an image-only kernel's square
  workgroups', or, where the kernel takes no threadgroup memory length from the encoder, an
  observing kernel's two, its plain module's of a whole grid and its partial-threadgroups
  variant's of a ragged grid, at the descriptor's
  `requiredThreadsPerThreadgroup`, or, where it sets none and the state declares a bound of
  threads (the descriptor's `maxTotalThreadsPerThreadgroup` or the kernel's
  `[[max_total_threads_per_threadgroup(n)]]`), at `[N, 1, 1]`, `N` the state's
  `maxTotalThreadsPerThreadgroup`. The device's own limit is no declared bound, and a kernel's
  bound of Metal's own 1024 is not told apart from none. The consumer's `finish_pipeline` call
  makes it after the answer (below); a kernel past the stage bound makes it at the creation, but
  for an observing kernel's at a declared bound of threads, which names no size the program
  dispatches, and for its ragged grids', a fill of its own: the first `prepare_dispatch` or dispatch
  that needs one asks for it, and its refusal is that dispatch's (Kernels past the stage bound, below). A kernel's `VkPipeline` at a threadgroup size,
  threadgroup memory lengths and an explicit imageblock's size only a dispatch gives is made at
  the consumer's `prepare_dispatch` call (below) or at the dispatch: one per module, threadgroup
  size, threadgroup memory lengths (each rounded up, [Compute encoders](COMPUTE-ENCODERS.md)) and imageblock
  size, of which a module keeps 64 ([Known gaps of pipeline states](COMPUTE-PIPELINE-GAPS.md)), on the encoding thread
  that first dispatches any of its states with them, which waits for it. Nothing the runtime records depends on when a compile finishes: there is one recorded
  form, made after the wait. Each such wait is counted in `Metrics::first_use_waits`, with its
  time in `first_use_wait_nanos` and the longest in `first_use_wait_max_nanos`, and again by where
  it waited, each with its count, time and longest: `first_use_variant_waits` (a kernel's pipeline
  for a new workgroup size, threadgroup memory lengths, imageblock size or tiles), `first_use_line_waits` (a
  render content's line-class pipeline), `first_use_point_waits` (its point-class pipeline),
  `first_use_raster_waits` (its pipeline under the depth clip mode `Clamp` or the triangle fill
  mode `Lines`), `first_use_unfinished_waits` (a state's main pipeline, compute or render,
  before its `finish_pipeline` made it, the main pipeline of the render pass object form a render
  state's `finish_pipeline` did not make ([Render encoders](RENDER-ENCODERS.md)), and the pipeline of a render
  state drawn without the colours its pass lacks, which no `finish_pipeline` makes) and `first_use_own_waits` (a kernel or
  a draw of the runtime's own: visibility results summed, a YCbCr attachment loaded or stored, a
  multisample texture copied to or from a buffer).
  `Counters::variant_makes(from)` answers the kept makes of
  kernels' `VkPipeline`s numbered `from` or later, the last 256 to end on the device, each a
  `VariantMake`: its key (the `DispatchVariant` its dispatches answer), who started it
  (`VariantStart`: a `finish_pipeline` call, the state's creation for a kernel past the stage
  bound, a `prepare_dispatch` call, or a dispatch's first use), when it began and ended in
  `host_time`, whether it made the pipeline, and the first-use waits that waited for it, with
  when the earliest began. A wait on a make another thread started found that make in flight.
  `Counters::slow_pipelines()` answers the 8 slowest driver calls that made a pipeline since the
  device was made, the slowest first, each a `SlowPipeline`: the `air_hash` of its state's
  functions, a render state's colour formats, the time of the runtime's own work before it (the
  translation, the cache directory's lookups), the call's time and when it began, whether the
  driver says it took the pipeline from its cache, how many other such calls the driver was
  running then, and the longest a draw or a dispatch waited for it. One row is one
  `vkCreateComputePipelines` or `vkCreateGraphicsPipelines` call, of which a state may take
  several; the time of a stage helper process is in none.
  None of these types has a Metal counterpart.
- `ComputePipelineState::finish_pipeline()` and `RenderPipelineState::finish_pipeline()` have no
  Metal counterpart. Metal compiles a state when it is made, and the program waits for that
  answer. Here the creation answers once everything that can refuse is done, and the driver's
  create of the state's main pipelines is this call's, so a consumer can answer the program first
  and let the driver's compile run beside the program's own work. rt starts no standing thread for
  it: the consumer calls it on a thread of its own once it has answered (where a render state's call
  makes both render pass object forms it uses one helper thread for its span, below). It makes each main pipeline
  through the device's pipeline cache where it is neither made nor being made, so a second call
  makes nothing, and so does a call for a state with no main pipeline or for a kernel past the
  stage bound. A state whose functions reach textures through handles is finished for what lives in
  the program of the device handle it was made through (`Device::for_program`): while a kind of
  texture lives there that asks a content of its own, the call makes that content's pipelines, which
  are what the program's draws and dispatches run, in place of the state's own. So a call after the
  first may have something to make: once such a kind comes or the last of them goes, and once that
  program has its first
  texture whose codes need a map ([Textures](TEXTURES.md#textures)), a call for a state made before it whose
  functions read a `float` texture at a slot or through a handle makes the state's second content
  and its main pipelines (`extended_contents`), from any thread while draws use the state. A
  dispatch or a draw that needs a main pipeline first waits for the make in flight, or makes the
  pipeline itself where none is, a first-use wait (`first_use_unfinished_waits`), and records what
  it would have recorded with it made: a state never finished runs the same, its first use making
  the pipeline. `Metrics::finished_pipelines` counts what the calls made, with their time in
  `finished_pipeline_nanos`, the driver's side of a state's make, which the consumer reads beside
  the time of its own two calls; `failed_finishes` counts the calls whose make failed ([Known gaps of
  pipeline states](COMPUTE-PIPELINE-GAPS.md)). Its only error is `Error::Vulkan`.
- `ComputePipelineState::prepare_dispatch(Dispatch, threads_per_threadgroup,
  threadgroup_memory_lengths, imageblock_size)` has no Metal counterpart: it is a hook for a
  consumer's pre-pass. Metal compiles a compute state whole when the state is made; here a
  kernel's variants wait for the dispatch that needs them (above), which the call lowers where the
  dispatch runs one, and a kernel's `VkPipeline`, but for the state's main one, waits for the dispatch's threadgroup size, threadgroup memory lengths and
  imageblock size. A
  consumer that reads a command buffer's dispatches before it encodes them may pass each one's own
  arguments: its grid as its call took it (`Dispatch::Threads` for `dispatchThreads:`,
  `Dispatch::Threadgroups` for `dispatchThreadgroups:`, `Dispatch::Indirect` for the indirect
  form), its threadgroup size, the encoder's `setThreadgroupMemoryLength:atIndex:` settings, in
  stream order, and the encoder's last `setImageblockWidth:height:` size, `[1, 1]` where it set
  none, on threads of its own; rt
  starts none. The call decides what the dispatch runs as the dispatch decides it (one function
  serves both), then makes that module's `VkPipeline`. It returns at once where that is made, or
  another thread is making it; past the stage bound, where a make compiles nothing, it waits for
  that thread's make, so calls at once give one answer. A make runs outside the kernel's lock, its
  variant marked pending, so makes of different variants run at once; but for that wait, only a
  dispatch waits, and only for its own variant's make, a first-use wait. The call makes nothing where the dispatch would refuse
  its threadgroup size, its variant or its threadgroup memory, where the imageblock size is one
  the encoder refuses (`Refusal::ImageblockSize`) for a kernel that reaches an imageblock, or
  where the dispatch would record nothing (a grid
  with no threads, a kernel that writes no memory), and reports no error: the dispatch reports
  its own. The one error it reports is a make refused for the stage bound (`Error::StageUnfilled`,
  or `Gap::StageSize`; Kernels past the stage bound, below), which the dispatch reports too until
  the consumer's helper fills the entry. What the dispatch checks of the encoder's bindings is not checked. A make that failed
  is made again by the next call or dispatch that needs it. What a dispatch records is the same
  whether or not its pipeline was made ahead. `Metrics::made_ahead_variants` counts what the
  calls made, with their time in `made_ahead_variant_nanos`. The call answers whether a variant was
  lowered during it, so a consumer that keeps the state's `precision_notes` reads them again.
- `ComputePipelineState::dispatch_variant`, beside it with the same arguments, has no Metal
  counterpart either: it answers a `DispatchVariant`, the key of the `VkPipeline` the dispatch
  runs, decided by the same function, so a pre-pass can call `prepare_dispatch` once for each key
  it has not met. Two keys are equal exactly when their dispatches run one `VkPipeline`: of one
  compiled content (the states of one content share theirs), the same module, workgroup size,
  threadgroup memory lengths and, for a kernel that reaches an explicit imageblock, imageblock
  size. What the decision does not read does not change the key: an observing kernel's grid
  beyond whether its last threadgroups are partial, a tiling kernel's direct grid and threadgroup
  size, the imageblock size of a kernel that reaches none. Keys of different contents never compare equal. With the
  key it answers whether that `VkPipeline` is made, so a pre-pass can leave a made one alone:
  read from the kernel's first eight variants with no lock, and past them under the short lock of
  the kernel's list, which no make holds while the driver compiles. It may answer false for a key
  whose make ends after the read, and never answers true for one not made. It answers None where
  `prepare_dispatch` makes nothing whatever was made before, makes nothing, and allocates nothing
  where it answers a key. A ragged grid's key names one module, whether its threadgroup size runs
  the partial-threadgroups variant or that variant on emulated SIMD groups: the size decides which.
  Before the variant a dispatch runs is lowered, its key is the one it has after, and reads not
  made; what the variant is refused for, and the vote word and the scratch it adds to the
  threadgroup memory, are not known then, so a key may be answered for a dispatch the lowered
  variant refuses (`Limit::ThreadgroupMemory` among them), for which `prepare_dispatch` then makes
  nothing, and the key moves where those bytes leave no room to round a length up to 512 bytes. A kernel holds at most 31
  threadgroup memory lengths, the indices `setThreadgroupMemoryLength:atIndex:` sets; a module
  with more is refused at the state's creation (`KernelInputKind::Specialization`).
- Each lowering of a state's creation is one translation within its own 500 MiB ceiling, one
  after another, so the width of the consumer's creating threads multiplies the bound:
  creations on 4 threads at once hold at most 2 GiB of translation.
- A render state's `finish_pipeline` uses one more thread for its span where it makes the main
  pipelines of both render pass object forms ([Render encoders](RENDER-ENCODERS.md): only on a device without the
  attachment feedback loop, for every content with both forms where
  `floor::DriverBug::InputAttachmentReads` applies, and elsewhere for one a draw of which took the
  no inputs form on an earlier device of the cache directory). The no inputs form's are made on one
  helper thread that lives only for that call, beside the own inputs form's on the calling thread.
  The helper runs driver creates only, no lowering, so no translation ceiling moves; there a
  consumer's creating threads run up to twice as many driver creates at once.
- That ceiling is on the bytes a translation holds live, and the high-water of what it freed can
  stay resident under the process's allocator once it returns, which is the consumer's to return:
  on glibc 2.44, resident memory stayed within about 10 MiB of the live bytes while an attempt ran,
  and about 140 MiB of an attempt that peaked near 250 MiB stayed resident after it until
  `malloc_trim(0)` returned it.
- `ComputePipelineState::precision_notes` carries the translator's notes of where the kernel's
  answers may differ from Metal's on this device, fixed per operation: those of the modules lowered
  so far, so the list may grow when a variant is lowered, as by `DeviceReconvergence` of a
  partial-threadgroups variant on a device without maximal reconvergence. A kernel compiled
  with fast math carries `FastMathRewrites`: a driver may fold its arithmetic differently per
  `VkPipeline`, so its answers in a tile and at another size may differ in the last place. A
  kernel that is a function writing a texture slot (`access::write` or `access::read_write`)
  carries `DevicePackConversion`, for an 8-bit sRGB, either `BGR10_XR` or either
  `BGRA10_XR` texture a dispatch may bind there, whose writes its variant encodes through the texture's storage alias (the known
  gaps of textures): the note is fixed at creation and never
  decided at dispatch. `RenderPipelineState::precision_notes` carries it likewise where the
  state's vertex or fragment function is a function writing a texture slot, fixed at creation and never decided at a draw.
- `ComputePipelineState::texture_accesses` answers each texture slot the kernel uses, by index,
  with the access a dispatch of the state marks in its hazards for the texture bound there, read
  from the same interface, as a `BindingAccess` (`MTLBindingAccess`): `ReadOnly` where the
  kernel samples, reads or only queries the texture, `WriteOnly` where it writes it and does not
  read it, `ReadWrite` where it does both, an atomic included. Each variant the state lowers
  takes those slots and accesses or is refused, so no dispatch marks others. The access is what the kernel's operations do, not the argument's `access::`
  qualifier, which Metal's reflection answers (`MTLBinding.access`): a `read_write` slot the
  kernel only writes is `WriteOnly`. A texture an argument buffer, a heap or a resource ID
  reaches is in no slot.
- `ComputePipelineState::buffer_accesses` answers each buffer slot the kernel uses, by index,
  with the access a dispatch of the state marks in its hazards for the buffer bound there, read
  from the same interface, as a `BindingAccess`: `WriteOnly` where the kernel writes the buffer
  and does not read it, `ReadWrite` where it does both (an atomic, or a store of part of a word,
  which reads the word), `ReadOnly` otherwise. The access is what the kernel's operations do, not
  the argument's declaration, which Metal's reflection answers (`MTLBinding.access`: `ReadOnly`
  for a `constant` or `const device` buffer, `ReadWrite` for a `device` one): a `device` buffer
  the kernel only writes is `WriteOnly`. A slot not answered as written is written by no
  dispatch: what a function writes is read from its specialized AIR, which every variant of the
  state is lowered from. A dispatch that binds a buffer below its argument's alignment may read a
  `WriteOnly` slot too, where a store merges part of a word.
  A buffer an argument buffer, a heap or an address reaches is in no slot, and neither is a
  function table.
- `ComputePipelineState::writes_unbound` answers whether the kernel may write memory through
  something other than its bound slots: an argument buffer's buffer or texture, an address, a
  resource ID, or an indirect command buffer it encodes. False is proven for every dispatch of the
  state, and a dispatch of a state that answers true makes `CommandBuffer::writes_unbound` true, by
  the same fact. A resource no slot answers as written is not written by a state that answers
  false. Metal has no counterpart: the program declares such resources with `useResource:usage:`
  and `useHeap:`.
- `ComputePipelineState::kept_addresses` answers the buffer slots whose address the kernel may
  keep past a dispatch, a bit a slot, by the rule of `Device::kept_buffer_addresses` ([docs/API.md,
  section 6](../API.md#6-at-bind-time)). A clear bit is proven for every dispatch of the state, so a
  consumer that moves a buffer to another address knows that no dispatch which bound it at that slot
  left an address of it behind. It speaks of the bound slots alone, not of a buffer an argument
  buffer, a heap or an address reaches. Every bit is set where that is not proven: for a kernel the
  consumer compiled, and where the translator does not analyze the kernel. The state's first call
  decodes and analyzes the kernel's AIR on the calling thread, which costs about half of what
  compiling the kernel does, and later calls answer at once. Any number of threads may ask at once,
  and no lock of the runtime is held while the AIR is read; ask it where you hold no lock that your
  own commits need. Metal has no counterpart.
- A state answers Metal's `staticThreadgroupMemoryLength`
  (`ComputePipelineState::static_threadgroup_memory_length`), rounded up to 16 bytes as Metal
  reports it, without the threadgroup memory the runtime adds beside it, and `threadExecutionWidth`
  (`thread_execution_width`), 32 on every device: a kernel that observes its SIMD group runs it 32
  wide, and one that does not cannot tell its width. `imageblockMemoryLengthForDimensions:`
  (`imageblock_memory_length_for_dimensions`) answers 0 for a kernel that declares no imageblock, as
  Metal does; one that declares an imageblock, or whose compile kept no reflection to tell, answers
  `Gap::ImageblockLength`: the one recording of Metal's answer for such a kernel
  (`pipeline-facts-compute-imageblock`, 256 bytes at 8 by 4 by 3) settles no rule.
  `requiredThreadsPerThreadgroup` (`required_threads_per_threadgroup`) is
  the descriptor's size, `[0, 0, 0]` where it set none, as the M3 recordings
  `pipeline-facts-compute-plain` and `pipeline-facts-compute-described` answer, and
  `supportIndirectCommandBuffers` (`support_indirect_command_buffers`) is the descriptor's: such a
  state is the same content as one without it and dispatches as any other, and it holds one content
  more, which its commands run ([Indirect command buffers](INDIRECT-COMMAND-BUFFERS.md)).

## The cache directory

Every `VkPipeline` of a device, compute or render, is made through the device's pipeline cache: a
few `VkPipelineCache`s, its parts, each internally synchronized, which threads that create at once
share.
`DeviceOptions::pipeline_cache_dir` names a directory, made where it is missing, that keeps it and
the lowerings from one device to the next.

Its files go to the driver, so the directory is the user's alone. On Linux and macOS the device looks
at it once, as it is made, through one open handle, a symbolic link followed: one it makes has mode
0700, and one of this process's user that is open to others (a umask of 002 leaves 0775) loses their
permissions and keeps its files. It is not used where it belongs to another user (a user's to a process
of root's, and one a process of root's made to the user's own, included), or where others can write
to it and it has the sticky bit, as `/tmp` does for root. The device is then made as with no directory, and
`Device::cache_dir_unused` says why, in a line for the consumer's log. A directory of this user's is
used whatever mode it shows after the change: a file system that keeps permissions gives its owner
the change, and one that does not says nothing by its modes. A network drive is as any other. Access
lists beside the mode are not read. The directories above this one are the consumer's to choose: who
can write to them is not looked at, and where others can, without the sticky bit, they can put
another directory in this one's place after the look. On Windows the rights are those inherited, and nothing is looked at.

The directory holds:

- `pipelines-<header>-<number>`: one part of the pipeline cache: the keys of the pipelines made
  through it, 8 bytes each, then its data as `vkGetPipelineCacheData` gave it, after a magic and the
  length and the checksum of both. `<header>` is the hex of the whole 32-byte pipeline cache header
  the device's driver writes, opaque bytes: a device or driver version whose header differs in any
  byte, its `pipelineCacheUUID` included, has parts of its own. `<number>` is the host's time as the
  part was begun, so a later part has a larger one. Devices with one header, in one process or
  several, start from the same parts. One device never writes over what another wrote since: it puts
  what it made in a part of a new number. The directory keeps the parts of at most four devices: a
  device's seed removes those of the others written longest ago. A write is a temporary file renamed
  over the part, so a process killed in it leaves the part as it was and the temporary file beside
  it, which a device's seed removes once it is a minute old. Taking a part writes nothing to it. A
  device whose driver's data of an empty cache does not begin with a version-one header (a driver may
  cache nothing; lavapipe in Mesa 26.2.4 gives 20 bytes) keeps no parts: it reads none and writes
  none, and its cache lives with the device. A file named `pipelines-<header>` alone, an earlier
  version's whole cache, is removed.
- `recent-<header>`: the numbers of the full parts by last use, and how many of the first the last
  device to end made pipelines through: under a kilobyte, written at a device's end where it changed.
- `translations/`: each function's lowering, a kernel's or a render pipeline's vertex or fragment
  function's, named by its `FunctionCompileKey`, which covers everything that changes the
  lowering: the function's AIR, entry, constants and linked functions, its lowering inputs (a
  kernel's variant, or what its use in the render pipeline gives), the device profile's
  fingerprint and the translator's semantics version. A state whose lowering is there reads it in
  place of lowering (`Metrics::translations_loaded`, beside `Metrics::translations`); a kernel
  variant the translator refused is kept too, and so is its answer that a kernel observes its
  threadgroup partition, which a state on the directory reads in place of asking it again.
- `renders/`: each render content's record, 122 bytes, named by the hex of the translator's key of
  its descriptor (`Device::queried_render_descriptor_key`), which reads no function: the
  `FunctionCompileKey` of its vertex and fragment functions' lowerings. A state of a content the
  device does not hold reads its record and the two lowerings it names
  (`Metrics::render_records_read`), so neither function is decoded or specialized. The name covers
  everything that changes either lowering: every field of the descriptor, the fields the functions'
  specialization reads among them; each function by its library's AIR hash (its content), its entry,
  its constant values as supplied, its linked functions and dynamic libraries; the device profile's
  fingerprint; and the translator's semantics version. The record holds the translator's semantics
  and artifact format versions and the descriptor's key again under a checksum, so one of another
  version or another content is a miss and is removed. A record naming a lowering the directory no
  longer holds is a miss too, counted (`Metrics::render_records_stale`): the state decodes,
  specializes and lowers as with no record, and keeps the record again. Records are written and
  counted as lowerings are, within the cap below. Beside a record, on a device without the
  attachment feedback loop, stands a file of 14 bytes of the same name with `-form` after it, where
  a draw of the content made a main pipeline of the no inputs render pass object form ([Render
  encoders](RENDER-ENCODERS.md)): the next device's `finish_pipeline` makes that one too. Its bytes are the same
  for every content, so nothing rewrites one, and one that holds others is a miss and is removed.
  Written and counted as the records are.
- `ahead`: the names of the lowerings and records the last device used, in the order it first used
  them, at most 4,096, under a line of the translator's versions and a checksum. A list whose first
  line does not match, another version's or one cut short, is dropped whole (**Reading ahead**,
  below).
- `stages/`: the cache data of each `VkPipeline` of a kernel past the stage bound, one file per
  pipeline, which the consumer's helper compiled (Kernels past the stage bound, below). At most
  256 MiB and 256 files, apart from the pipeline cache's parts and the lowerings' cap.

**The pipeline cache.** One part is open: new pipelines are made through it, and it alone grows and
is written. The others are full, at 16 MiB of data. A part lists the key of each pipeline made
through it, a hash of the pipeline's SPIR-V and of the states its create names, and a pipeline is
made through the part that lists its key. The number and the size of the parts are the same on every
device. What that gives: a run writes the part it adds to and no other; the parts no pipeline of the
run is in are not read, and take no host memory; and past the bound the parts used longest ago go,
not everything. What it costs: a stage already compiled for a pipeline in a full part is compiled
again for a new pipeline that shares it, where the driver keeps no cache of its own beside this one;
and the words of each shader are hashed for the key, a render function's once, as its module is made,
and a kernel's at each `VkPipeline` it makes.

The cache thread makes the open part empty first when it starts, which a creation that comes before it
waits for (microseconds). Then, off every guest thread, it reads the keys of the parts the directory
holds, takes the latest one that is not full up again as the open part, and reads the full parts the
last device to end made pipelines through. A creation meanwhile goes through the part that lists it,
or, until the open part is taken up, through the empty one (`Metrics::creations_before_seed` counts
those), and what those compiled is in no part: a later run compiles those pipelines again, and so
does each run that makes them before the part is taken up. A creation whose full part is not read
yet reads it, and waits for that part alone (`Metrics::pipeline_cache_part_read_nanos`, the longest
in `pipeline_cache_part_read_max_nanos`). A part that does not check, whose data does not begin
with the device's pipeline cache header (whole, the `pipelineCacheUUID` a new driver version changes
included), or that the driver refuses, is removed. A pipeline the driver does not find in the part
that lists it is listed in the open part from then on, so one that a part lost costs a compile in at
most two runs. A pipeline library that takes no shader stage stays where it is listed: ANV answers
for one each time that the cache did not hold it.

Once pipeline creation has been quiet for 20 ms (no creation running and none ending) after a
creation, the cache thread looks at the open part: it reads its size (`vkGetPipelineCacheData` with no
buffer), and where the size at least doubled since the last write, writes the part: a temporary file
renamed over it, never appended to. Where the part is full it is written, is closed, and a new empty
part is open from then on. Where the part's file lacks a second of compile time or more (the time of
the creation calls the cache did not answer since the last write), the cache thread wakes once more after
10 s with no creation and writes the part where it grew at all: a late write. So the cache thread writes at
most twice a quiet period, each time one part, and a run that makes no new pipeline writes nothing. A
process killed loses the pipelines made since the last write, which a later run compiles again: less
than a second of compile time and what was made since creation was last quiet for 10 s. The look's
reads run under a lock every creation holds shared, which the look takes exclusive by a try, so none
of them runs during a creation (which Vulkan allows, and during which Intel's Windows driver
101.2145 for the UHD 630 has faulted reading the data): a look that finds a creation begun since
creation was quiet is skipped until creation is quiet again
(`Metrics::pipeline_cache_looks_skipped`), and a creation that begins during a look waits for that
look alone (`Metrics::pipeline_cache_lock_waits` counts those waits,
`pipeline_cache_lock_wait_nanos` their time and `pipeline_cache_lock_wait_max_nanos` the longest). A
device's first compile is a small kernel of the runtime's own, made alone before the device's first
pipeline, never beside another device's, and destroyed at once. Its shader holds a constant new each
time and its creation names no pipeline cache, so no cache answers it and no file here holds it. The
creation that makes it and those begun meanwhile wait for it, the waits counted the same way; after
that creations run beside each other. Vulkan lets threads create at once, but NVIDIA's Linux driver
(615.71.09 and 620.85.02) has faulted inside `vkCreateGraphicsPipelines` where a process's first
ones ran at once, where only creations that a cache answered, the driver's own disk cache among
them, had ended before, and where the first ones of a later `VkInstance` did, the earlier ones
destroyed and the driver with them unloaded. Of processes in which 8 threads make a fragment library
each at the start, 7 of 1,050 ended so on an RTX 5080 (615.71.09), and none of 1,050 that made this
kernel first.
The device's drop writes the open part once more where its size changed at all, and so does a quiesce
before it, so a process that ends with `_exit` after a quiesce keeps what it made ([Quiesce and
exit](QUEUES.md#quiesce-and-exit)). No creation waits for a write.

The parts hold at most 256 MiB of data when the cache thread looks, in memory and on disk, and at most 32
are full, about one and a half times the largest set measured: one boot of a compute benchmark makes
1022 pipelines, whose data is 177.1 MB on ANV (Mesa's Intel driver, on an Iris Xe), 22.8 MB on
NVIDIA's driver and 5.5 MB on RADV; one long recorded session's 448 pipelines write 62.6 MB of data on
KosmicKrisp (the Mac host's driver) and 1.5-11.1 MB on NVIDIA's, RADV's and ANV's drivers. Past it,
as a part fills or as a device starts, the parts used longest ago go, their files with them, each one
a look removed counted in `Metrics::pipeline_caches_replaced`. Compiling faster than creation is
quiet for 20 ms can take a part past 16 MiB; one past 256 MiB is not written, which
`Metrics::pipeline_cache_writes_skipped` counts, once for that data. A directory keeps the parts of
at most four kinds of device or driver version, so they take at most 1 GiB of disk. A part in memory
costs host memory: on KosmicKrisp, 59.6 MiB of data raised the process's footprint by 119.3 MiB, about
twice the data. `Gauges::pipeline_cache_bytes` is the size of the parts in memory at the cache thread's last
look, and is zero once the device is torn down. With no directory the cache is the same, made empty,
its full parts in memory alone, and nothing is written.

**The lowerings** live in two generations, `g<N>/` (young) and `g<N-1>/` (old), each holding at most
half of `DeviceOptions::pipeline_cache_cap` (128 MiB where it is `None`: half of it is about seven
times the 9.16 MB a long recorded session's 282 lowerings fill). A lookup tries young, then old, and
a hit in old has the cache thread move the file into young by a rename, before its next write, and with
young where that moves on first. No thread that makes a state changes the directory. A new file goes
into young, written by the cache thread off every guest thread: a state hands its lowering over and
returns, and where it would take the lowerings waiting for the cache thread past 8 MiB it is dropped and
counted (`Metrics::cache_writes_dropped`), never waited for, and lowered again by a later device. A
lowering larger than 8 MiB by itself is queued where none waits, so the heaviest kernels are kept
too. The write that takes young past half the cap starts the next generation: young becomes old, and
the old one is removed whole, by the cache thread, 16 files at a time. So a file stays for at least half
the cap, and at most the whole cap, of files written or moved after its last use, until a device of
a newer translator opens the directory (below). Half the cap is what the store is sure to keep: a
set of functions used over and over that is larger than half the cap is partly removed at each new
generation and lowered again. On disk the lowerings take at most the cap, and while a removal runs,
also what is left of the generation it removes; the pipeline cache's parts are beside them. A file larger than half
the cap is not kept. `Metrics::cache_bytes_written` counts the bytes the device wrote there,
lowerings and parts.

The bytes young holds are counted in `state`, a file of 40 bytes beside the generations, read and
written under its lock, so devices open on one directory, in one process or several, share its
files and one count; they should pass one cap, since each starts a generation at half its own.
After the count, `state` records the newest translator semantics and artifact format versions a
device opened the directory under. Every file's name holds the semantics version, and a lowering
decodes under its own format version alone, so a device under a newer translator reads no file
an older one wrote. So a device whose translator is newer than the recorded one, in either
version, retires both generations at its open: young moves two generations on, counted empty, the
cache thread removes the two it found, and `state` records the higher of each version. A device
at the recorded versions or older ones retires nothing and records nothing. So two builds of
different versions on one directory, at once or in turn, keep each other's files after the newer
one's first open. A `state` of 24 bytes, as an earlier version of the runtime wrote it, reads as
older than every translator: its first open retires both generations once. An earlier version
writes only those 24 bytes and leaves the recorded versions as they are.
Opening the directory reads `state` and checks for a generation a removal left unfinished, and for
the `pipelines/` directories under young and old in which an earlier version kept one file of
pipeline data per `VkPipeline`, which the cache thread then removes; it lists no directory.
The cache thread then reads the names of the files under young and old once, off every guest thread, and
the device keeps them in memory: eight bytes a file and the room of a hash set, for at most 65,536
files a generation. So a state of a kernel no device lowered before learns that without a system
call, where a lookup of an absent file could wait in the kernel for the cache thread's writes to the same
directory. A generation the device itself starts, as both are in a new directory and at a newer
translator's first open, begins empty and is not read. Until the names are there, and in a
generation of more files, a lookup asks the disk. A file another device on the directory writes
after this one read the names is a miss for this one until it is made again: a lowering made
twice, never a wrong one.

**Reading ahead.** A state's thread waits for the disk that holds its lowering: measured on an NVMe
disk, a start whose 940 lookups found their files out of the system's page cache spent 78 ms in
them, and 680 ms beside a process that wrote and synced, one lookup alone 569 ms; with the files in
the page cache, 15 ms. So once the pipeline cache is taken up, the cache thread reads the files
`ahead` names, in its order, one at a time, and keeps none of their bytes: they lie in the system's
page cache when their lookups come (`Metrics::cache_files_read_ahead`). It reads at most 4,096 files
and 64 MiB, on every device and whatever the directory holds, and lists no directory for it, so it
costs the same beside a million files. No thread of the program runs or waits for any of it:
every lowering handed over meanwhile is written before the next file is read, and the device's end
waits for the one file under way at most. A disk that takes 10 ms a file would be 41 s at 4,096
files (reckoned, not measured), and a lookup of a file it did not come to waits for the disk as it
did without. A file a lookup asked for
first is not read again, so a program that makes every state as its device is made gains nothing.
With 3 s between the two, the same 940 lookups took 19 to 30 ms on such a start where they took 113
to 117 ms. Once no pipeline creation has ended for 5 s, and at the device's end, the
cache thread writes `ahead` anew where the device used a file it does not name. Not read ahead: the
entries of `stages/`. A device that uses fewer files than the one before leaves the list as it is,
and one that uses a new one lists its own alone; devices that run at once on one directory each
write theirs, the last one's staying.

A known gap: a disk that stands holds the thread that asks it. A state's make whose lowering is not
in the system's page cache waits for its read for as long as the disk takes, with no bound, and so
does a creation that reads a full part of the pipeline cache: no read of a file can be taken back
once the thread waits in it. `Metrics::cache_lookup_max_nanos` and
`pipeline_cache_part_read_max_nanos` show the longest of each. On the local disks measured that was
the 569 ms above, beside a process that wrote and synced; a directory on a network volume can hold a
make for as long as its server or the network does not answer, so a consumer keeps it on a local
disk.

The costs a guest thread meets do not grow with the number of files. Measured with 100,000 and 1,000,000 files of 100
bytes (release build, btrfs on Linux / NTFS on Windows): opening the directory 10-11 µs / 106-129
µs, with no resident growth on Linux; a hit in young 1.8-2.0 µs / 49-50 µs; a miss 3.6-4.4 µs /
30-35 µs; a hit in old and its move into young, 15-21 µs / 244-249 µs; a write 15-17
µs / 253-330 µs. Removing a dead generation of 49,800 / 499,800 files in one pass took
0.42 / 4.6 s on btrfs and 4.0 / 43 s on NTFS.

On Linux the runtime opens each file of the directory it reads with `O_NOATIME`: the system would
else write a file's access time at the first read behind each write or move of it, and again once a
day, and the thread that reads would wait for the file system's journal. Another user's file, for
which Linux refuses that, is opened as any other. What is removed never goes by an access time: the
lowerings go by the generation their last use moved them to, the entries of `stages/` by the
modification time the cache thread sets at a use, and the pipeline cache's parts by `recent`.

Each write is a temporary file renamed over its name, a lowering's made in a directory of its own
under its generation (`g<N>/new/`), so a state's lookup never waits for one to be made; the rename
still changes the directory lookups read. Each file checks itself (the translator's self-checking
encoding, a part's checksums), so a file cut short, by a crash or a power loss, is a miss and is
removed: nothing unchecked reaches the driver. A failed read or write, a full disk included, is a
miss too, and never fails a call; in a directory the device can read and not write, its hits stay
where they are and it writes nothing. A `state` that is missing or does not check is rebuilt from
the generations' names, with young counted full.

## Kernels past the stage bound

A driver's compiler takes memory that grows faster than the stage, in the process that creates the
pipeline. The translator states each module's weight (`ModuleStats::entry_weight`: the entry's
instructions, each call counted as its callee's body and each subgroup instruction as 64), and the
stage bound is `COMPILED_STAGE_WEIGHT`, 39,014: the heaviest kernel measured to compile in its creating process
within 512 MiB of that process's resident growth on every driver measured. Made cold (no pipeline
cache, the driver's shader cache off) and alone in a process of its own, a real program's kernel
of that weight grew the process by 350 MiB in 6.8 s on ANV (Mesa 26.2.6, the Iris Xe of RPL-P), 148
MiB in 1.8 s on NVIDIA's driver (620.70.06, an RTX 3090) and 80 MiB in 0.55 s on RADV (Mesa 26.2.6,
a Radeon 780M). Above it, on the same Iris Xe, an older build's kernels of entry weights 73,814,
75,886 and 99,109 took peak resident sets of 1.76, 2.24 and 3.65 GiB in 45 s, 47 s and 132 s. No
Vulkan query states how large a stage a device's compiler takes, so the bound is one for every
device; it rises when a heavier kernel is measured to compile within 512 MiB. A subgroup instruction
counts as 64 because a driver's compile grows with one many times faster than with any other
instruction: a kernel of entry weight 24,814 holding 3,772 subgroup instructions passed 6 GiB
compiling on an RTX 3090 (NVIDIA 620.70.06), where the kernel of 39,014 above grew the process by
148 MiB. A kernel past the bound is never compiled in the process that runs the program: each of its
`VkPipeline`s is compiled in a helper process the consumer starts, caps and times, and is created
here from that compile's cache data alone.

A kernel past the bound only because it emulates its SIMD groups in place of the device's widest
subgroup mode is planned again keeping that mode pinned: the re-plan takes the pinned module where
it weighs less than the emulated one by the stage weight; otherwise the emulated one goes on. The
one taken compiles in the process where it is under the bound, and in the helper where it is not.

A fill's memory follows the threadgroup size its pipeline is made at, as the workgroup size is part
of what the driver compiles. On the Iris Xe of RPL-P (ANV, Mesa 26.2.6) one emulated module of
weight 46,491 took 794 MiB in 18.5 s at 1 thread a threadgroup and 2,630 MiB in 57.7 s at 32, the
state's execution width; at 1,024, its `max_total_threads_per_threadgroup`, the helper passed the
consumer's 3,072 MiB cap after 46 s and the pipeline was refused (twice of two). So a kernel whose
fill fits at its execution width can be refused at a larger threadgroup.

What the heaviest kernel measured takes, filled once in the helper from empty caches under a
3,072 MiB cap (the helper's peak resident set), at 32 and at 1,024 threads a threadgroup: at a
weight of 213,304, 1,350 MiB in 32.8 s and 1,991 MiB in 48.5 s on an RTX 3090 (NVIDIA 620.70.06),
and 1,192 MiB in 15.7 s and 1,401 MiB in 17.9 s on an RX 7900 XTX (RADV, Mesa 26.2.6). On the Iris
Xe of RPL-P (ANV, Mesa 26.2.6) neither it nor a kernel of weight 59,259 is made at either width:
their helpers pass the cap, or end on a fault in the driver's compiler, which is kept as
`StageBreach::Ended` (below).

No figure of a kernel tells ahead what memory its helper takes, its weight (`StageRequest::weight`)
and its module's length included: on that Iris Xe a kernel of weight 59,259 passed the 3,072 MiB cap
where two of 121,523 and 128,372 took 2,620 and 2,763 MiB, and the one module of weight 46,491 took
794 MiB or passed the cap with its threadgroup size alone.

A kernel with its calls inlined can be hundreds of times its program: ten calls of a function that
calls another ten times copy that one a hundred times. Past 131,072 instructions of AIR so inlined,
the translator merges calls: those of one function that no thread makes twice in one turn of their
loop, the arms of a switch for one, become one call, so its body is there once, and threads that
came by different arms run it together. Where the copies left would still cost more than 4,096
instructions, the calls a thread makes one after another go round to one body too, in a loop of
their own. That loop takes in the kernel's own loops whose every turn calls: such loops, one after
another or one in another, share one body, and a loop with a turn that makes no call keeps its own.
A function in which threads meet, at a barrier or another operation among them, keeps its copies.
No such loop leads through a meeting either, as threads would come to it in different turns: the
calls that go round to one body are those no path takes from one to the next past a meeting.

Where the merged body is past 32,768 instructions, or past four times those the kernel has in its
other form, it is made in that form: from its own body, with one body of each function whose copies
cost more than its calls, a call counted as 64 instructions, and a call enters the body and returns
from it over a stack in thread memory. A kernel with a barrier or another operation among threads
then keeps every copy, as its threads would no longer meet in a body entered from many places.
So does, in both forms, a kernel whose functions hand each other an object in thread memory that
holds an address, as one does that keeps its buffers in a struct and passes that by reference.

The four was measured with kernels made in both forms, over 65,536 threads in groups of 64 (524,288
for the generated two), the two forms' answers equal. The first three are the validation crate's
`xc_one_after_another`, `xc_in_a_loop` and `xc_in_four_loops` (`shader_programs/exclusive_calls`),
and the last row is the third of them with a body for each of its loops, the form of a kernel whose
loops can turn without a call. Each cell is the other form, then the merged one: the median dispatch
in milliseconds, and the pipeline state's making in seconds. The first three rows give the least of
four runs of each form, as the machines had other work.

| Kernel | Merged body, times the other's | Iris Xe of RPL-P | RX 7900 XTX | RTX 2080 |
|---|---|---|---|---|
| Calls one after another | 1.1 | 4.47, 3.26; 2.6, 0.6 | 0.32, 0.23; 0.46, 0.29 | 1.31, 0.58; 0.58, 0.34 |
| Calls in a loop | 1.1 | 8.31, 6.52; 1.9, 0.6 | 0.61, 0.51; 0.61, 0.30 | 2.40, 1.61; 0.42, 0.34 |
| Calls in four loops | 1.1 | 8.89, 6.59; 1.3, 0.7 | 0.71, 0.55; 0.57, 0.28 | 2.40, 1.58; 0.52, 0.30 |
| Generated | 3.0 | 79.7, 12.8; 1.06, 0.31 | 2.29, 0.46; 0.06, 0.07 | 9.63, 1.66; 0.19, 0.23 |
| Generated | 3.2 | 106.9, 16.1; 1.54, 0.73 | 2.81, 0.61; 0.08, 0.10 | 17.0, 3.23; 0.30, 0.32 |
| Calls in four loops, a body for each | 4.6 | 9.21, 7.60; 1.2, 6.1 | 0.72, 0.63; 0.20, 0.83 | 3.23, 3.25; 0.30, 0.94 |

So a merged body ran no slower on any of them, and up to about three times the other's length its
making cost at most 0.04 s more. At 4.6 times the making takes three to five times as long, and on
the RTX 2080 nothing is gained for it, so that form is not made. No kernel between 3.2 and 4.6 was
measured. The first three kernels alone show the round that takes in loops: no module of the
translation corpus, and none of two recorded streams, has such loops in a body past the bound.

No Vulkan query states where a driver's compile stops paying for the copies, so these numbers are
the same for every device. The 131,072 and the 64 were measured with `sf_two_levels` of the
validation crate's `shader_programs/shared_functions` fixture, which is just past the bound (136,164
instructions inlined), made with every copy and with one body each, no calls merged, and run in the
same way. With one body of each shared function a dispatch's median over the runs is 2.9 to 3.6 ms against 3.7
to 5.2 on a Radeon 780M (RADV, Mesa 26.3.2), 8.3 to 8.7 against 18.7 to 23.2 on an RTX 5080 Laptop
(NVIDIA 615.71.09) and 3.9 to 4.4 against 8.3 on an RTX 2080 (NVIDIA 620.85.02), and its pipeline is
made in 0.5 s at most against 2.6 at least; on the Iris Xe of RPL-P (ANV, Mesa 26.3.2) it runs in
3.3 ms, made in 0.15 s, where the copies' pipeline is not made in 60 s. No card measured is slower
for it. With a call counted as 128 instructions one more function keeps its copies, and the dispatch
takes 4.1 ms against 3.5 in the same runs on the Radeon 780M, the one card that count was tried on.
The sharing changes no harvested shader of the private corpus and no pipeline of two recorded
programs: each keeps every word it had.

Render stages have a bound of their own, 99,109, as no helper compiles a render stage: a render
pipeline with a stage past it is refused ([Known gaps of render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)), and one at or
under it compiles in the process that runs the program with no cap, past the kernels' bound too.
The two numbers measure two things: where a kernel leaves the process, and where a render stage is
refused because nothing else can compile it. They are one number again when a helper compiles
render stages. `Metrics::render_makes_past_kernel_bound` counts the render pipelines translated
with a stage past the kernels' bound, and `Metrics::render_weight_past_kernel_bound_max` holds the
heaviest such stage's weight.

- The make of such a `VkPipeline` (at the state's creation, a `prepare_dispatch` call or a
  dispatch) reads the pipeline's entry under `stages/` in the cache directory. With data, it
  makes a `VkPipelineCache` of that entry alone and a shader module of the kernel's words,
  creates the pipeline through them with
  `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`, and destroys both: the device's own
  pipeline cache and its files never hold the pipeline, and the kernel holds no shader module,
  only its words, of which each make, two at once included, makes its own. Vulkan lets a module
  go while pipelines made of it are in use. A driver may keep a copy of a module's code for the
  module's life: destroying the module of a kernel of 7,966,928 bytes of words, its pipeline
  kept, gave back 7.6 MiB of heap on an RTX 3090 (NVIDIA 620.70.06).
  `Metrics::pipelines_from_stage_fills` counts these creates, which `pipelines_created` counts too.
- With no entry, the make is refused with `Error::StageUnfilled`, carrying a `StageRequest`. Two
  requests of one pipeline compare equal and hash alike (by the pipeline's stage key, the name of
  its entry), so a consumer joins the makes, the `prepare_dispatch` calls and the dispatches that
  meet one pipeline into one helper run. The consumer starts its helper process, whose main calls
  `serve_stage` with an instance made as its own process's and the `DeviceOptions` the device was
  opened with, and hands the helper's two pipes to `Device::fill_stage` on a thread of its own.
  That call writes the request, reads the helper's cache data and keeps it as the entry
  (`Metrics::stage_fills`), and answers the helper's own times, from its host clock
  (`StageSpans`: its device's creation and its `vkCreateComputePipelines` calls); the make
  then succeeds when asked again. A kernel that reaches a texture buffer, on a device that holds a
  format of them as words, has a pipeline and its words twin ([Textures](TEXTURES.md#textures)), made in one make:
  they are one request, one entry and one helper run, which compiles both. A request holds the module's
  words specialized for the pipeline (its specialization constants fixed at their values, as
  every compute pipeline's module is), the pipeline's entry point and pinned subgroup size, and the device's
  `deviceUUID`, `driverUUID`, pipeline cache header and enables, so the helper opens the same
  device with the same features. The enables are a digest of the device's extensions, the consumer's
  features and the translator's profile, and are part of the stage key; they leave out
  `VK_KHR_present_id`, `VK_KHR_present_wait`, `VK_KHR_present_id2` and `VK_KHR_present_wait2`, which
  only number a present or wait for one, and `VK_KHR_present_mode_fifo_latest_ready` and
  `VK_EXT_present_mode_fifo_latest_ready`, which only add a present mode. None of the six adds
  anything to a shader or a pipeline, so a consumer that comes to enable them compiles no kept stage
  again, and its helper may open its device without them.
  A helper whose device differs is answered `StageFill::NoDevice` or `StageFill::Enables`, and one
  of another build of the runtime `StageFill::Version`.
- rt starts, caps, times and kills no process, and asks no helper again. A consumer that ends its
  helper for its memory cap or its time limit keeps that with `Device::record_stage_breach`
  (`StageBreach::Memory`, `StageBreach::Time`), and one whose helper ended before its reply
  (`StageFill::Ended`) with no end of the consumer's, as a helper whose driver faults in the
  compile does, keeps that as `StageBreach::Ended`. A compile the driver failed is kept as
  `StageBreach::Compile` by `fill_stage`; one that ended with `VK_ERROR_OUT_OF_HOST_MEMORY`,
  `VK_ERROR_OUT_OF_DEVICE_MEMORY` or `VK_ERROR_DEVICE_LOST` is the host's state and not the
  kernel's, so nothing is kept of it and the pipeline's next make asks for a fill again. A driver
  that answers one of the three for a kernel it cannot compile (Mesa 26.2.6's ANV answers the first
  where its compiler gives no message) is therefore asked again by each make, which the consumer
  bounds by asking once in its run. A breach is an entry of the same directory, and refuses the pipeline's makes (`Gap::StageSize`,
  `StageGap::Breach`) with no helper asked again (a time or an ended breach of one device life, in
  that life alone: below). Cache data the driver answers compile-required for refuses them too
  (`StageBreach::CompileRequired`), on that device alone: its entry stays, the device remembers the
  last 256 such pipelines and refuses them with no entry read, and a new device, as after the
  program's next start, tries the entry again. No helper is asked for it. The stage key holds the
  driver's pipeline cache header, so a new driver version asks again.
- A time breach and an ended one hold the count of the device lives that met either, 1 or 2, and
  the id of the last of them (a `Device` is one life; each made gets an id of its own), as a busy
  host can cause the one, and a driver that faults on an allocation that failed the other. Kept once, it refuses the
  pipeline's makes in that device's life alone: a later device's make is refused with
  `Error::StageUnfilled` again, and the entry stays, so the consumer's helper is asked once more
  and a breach it keeps there counts a second life, which refuses in every life, as the other
  breaches do, until the driver's version changes. A fill takes the breach's place, so a fill
  after the first clears the count. The count's record holds a version of its format; a time or
  an ended breach kept before the count is a miss and is removed.
- A memory breach also holds the memory ceiling the consumer gives its helper,
  `DeviceOptions::stage_memory_ceiling` (bytes, 0 by default), as the device that kept it was
  given. That ceiling is a fact about the consumer's helper: rt only stores it with a memory breach
  and compares it at a make, and takes no other path by it, on any device. On a device given a
  higher ceiling than the breach's, its entry is a miss and is removed, and the make is refused
  with `Error::StageUnfilled` again: the consumer runs its helper under the higher ceiling, and the
  fill, or a breach kept under that ceiling, takes the entry's place. At the breach's ceiling or
  below, it refuses as before. A memory breach entry that holds the breach's byte alone, with no
  ceiling after it, counts as kept under 0. Time and compile breaches hold no ceiling.
- An ended breach also holds the version of rt's helper code it was kept under (4 bytes), which rises
  with each change to what `serve_stage` does. Under a later version its entry is a miss and is
  removed, and the make is refused with `Error::StageUnfilled` again, so a fix of rt's helper asks
  the helper again; a driver's fix asks again through the driver's header in the key.
- The entries are files of the cache directory: nothing of an entry stays in memory past the call
  that reads or writes it. A fill whose entry the directory does not take (a full disk, or a
  directory another user owns) still holds, on its device alone: the device keeps the data of the
  last 4 such fills in memory (about 30 MB at the largest entry measured), each make from one
  tries the directory again and lets the memory go once it takes the entry, and a later device
  asks the helper again. `Metrics::stage_fills_unwritten` counts them. Each entry holds its key again under a magic, its length and its
  checksum; one that does not check, names another key or holds data that does not begin with the
  device's header is a miss and is removed. The first hit of a device has its
  cache thread mark the file used, so the make opens no file to write. `stages/` holds at most
  256 MiB and 256 entries (35 of the largest entry measured, 7,594,869 bytes of data, meet the
  bytes first); each write removes the entries past that, the least recently used first,
  and the temporary files over a minute old that writes cut short left.
- A consumer that fills a pipeline before the program asks for it, as a guess, does it with
  `Device::fill_guessed_stage`, and records no breach where that helper ends: the program's own
  make asks again. Such an entry is dated 30 years back until a make uses it,
  so past the bounds the guesses no make has used go first, the oldest first, and none removes an
  entry a program has used: in a directory full of those the guess itself goes. Where the pipeline
  has an entry already, its last use stays as it was, its cache data stays whole, and a breach
  gives way to the guess's entry.
- A device with no cache directory, and one whose driver writes no pipeline cache header
  (lavapipe in Mesa 26.2.4), keeps no entry: the make is refused (`Gap::StageSize`,
  `StageGap::NoCacheDirectory` or `StageGap::NoPipelineCache`).

Measured with one kernel of entry weight 842,031, whose request is 15,969,892 bytes, each step in a
process of its own with the drivers' own disk caches off. The helper's fill (its instance, its
device and the compile) took 53.6 s on a Radeon 780M (RADV, Mesa 26.2.6) and 129.3 s on an RTX
2080 (NVIDIA 620.70.06), and kept an entry of 5,866,121 and 7,594,869 bytes. A make in a new
process, the device's pipeline cache removed, created the pipeline from the entry alone in 3 ms and 33 ms;
with the entry removed too, the make was refused unfilled. A create with the flag through an empty
cache is answered compile-required on both.

## Visible-function tables

- `ComputePipelineState::function_handle` is `functionHandleWithFunction:`: the handle of a
  function the descriptor's `linked` lists in `functions` or `binary_functions`, the
  translator's `FunctionHandle`, numbered as `LinkedFunctions::function_handle` numbers them;
  `None`, Metal's nil, for a private function or one the state does not link.
- `ComputePipelineState::new_visible_function_table` is `newVisibleFunctionTableWithDescriptor:`
  (`VisibleFunctionTableDescriptor::function_count`): a table of null entries, its words laid out
  as the translator states (`bind::function_table_header`, then one word per entry at
  `bind::function_table_entry_offset`) in a Shared block of its own, which the runtime writes
  through its mapping. `VisibleFunctionTable::set_function` and `set_functions`
  (`setFunction:atIndex:`, `setFunctions:withRange:`) write the handles' words there, so a
  dispatch calls the entries as they stand when it runs: an entry set after the dispatch is
  encoded and before its command buffer is committed is the one it calls. An index at or past the
  table's size is `Refusal::FunctionTableIndex`, and nothing is written. `gpu_resource_id`
  (`gpuResourceID`) is the device address of the words: a function reads a table whose ID an
  argument buffer holds there, needing no `use_resource`, and reads the ID 0 as a null table.
- `RenderPipelineState::function_handle` is `functionHandleWithFunction:stage:`, over the functions
  the state's function of that stage links, and `RenderPipelineState::new_visible_function_table`
  and `new_visible_function_table_in` make the same table a compute state's do: Metal's `stage`
  changes nothing of a table. Metal answers nil to both for more than one stage, which the
  consumer answers. A render encoder binds a table at a vertex or a fragment function's buffer
  index (`set_vertex_visible_function_table`, `set_fragment_visible_function_table`; the range
  calls are loops of them) as `set_vertex_buffer` binds a buffer, and a draw calls through it as a
  dispatch does.
- `ComputePipelineState::new_compute_pipeline_state_with_additional_binary_functions` is
  `newComputePipelineStateWithAdditionalBinaryFunctions:error:`, and
  `RenderPipelineState::new_render_pipeline_state_with_additional_binary_functions` with a
  `RenderPipelineFunctionsDescriptor` is `newRenderPipelineStateWithAdditionalBinaryFunctions:error:`:
  a state of the first one's descriptor whose stages link the functions added in
  `binary_functions` too. The handles the first state answers keep their words, so a table the
  first state made calls the same functions under the new one. A function that is not compiled to a
  binary (`LinkedFunction::precompiled`), a mesh state and a stage the consumer compiled are
  `Refusal::AddedFunctions`; a function named for a stage the state lacks is added to nothing. Metal
  links the binaries to the code it has; this compiles each stage again, in the time a new state of
  that content takes.
- `ComputePipelineState::new_visible_function_table_in` takes the words' place from the consumer:
  an offset of a Shared block of the pool, a multiple of 256, of the bytes
  `ComputePipelineState::visible_function_table_size_and_align` answers, refused as an indirect
  command buffer's place is ([Indirect command buffers](INDIRECT-COMMAND-BUFFERS.md)).
- A call through an entry calls the function with that word among the linked functions of the
  dispatch's state, or of its draw's state's stage; a null entry, a table of no entries and an unbound slot are what the kernel's
  `is_null_visible_function_table`, `size` and null-pointer checks read. A table or handle another
  state answered calls whichever function has the word in the dispatch's state, or nothing, and
  yields zero.
- The device test `function_tables` dispatches through tables of two orders, one with a null
  entry, one of no entries, an unbound slot and an entry set after encoding, and compares every
  word the kernel writes; it draws through a vertex and a fragment function's tables the same way.
