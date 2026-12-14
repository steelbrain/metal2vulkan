# AGENTS.md

Rules for any AI agent working in this repository. Follow them unless the user overrides one for
the current task.

## The project

metal2vulkan runs Metal shaders and Metal programs on Vulkan. It is a Cargo workspace (a virtual
manifest at the root) of seven crates under `crates/`:

| Crate | Published | What it is |
|---|---|---|
| `crates/metal2vulkan` | yes | The translator: Metal AIR to SPIR-V through a Metal-shaped API (device, library, pipelines and their interfaces), and the `metal2vulkan` command (feature `cli`) |
| `crates/metal2vulkan-runtime` | yes | The runtime: the Metal API on Vulkan with one path for every device, built only on the translator's public API |
| `crates/metal2vulkan-air` | yes | The AIR front end: container, bitstream, bitcode, typed IR, metadata ABI, intrinsics, canonicalization, `graph`, `budget` |
| `crates/metal2vulkan-validation` | no | Authored semantic cases, Metal and Vulkan execution, harvest, the corpus index and audits |
| `crates/metal2vulkan-conformance` | no | The Metal conformance suite: one case run on Metal and on the runtime, recorded and compared field by field. Independent of the harvested corpus |
| `crates/metal2vulkan-devtools` | no | The external-tool runner, fixture assemblers and fixture paths the tests share |
| `crates/metal2vulkan-harness` | no | The runtime's compute harness: one set of compute workloads through the runtime's Metal-shaped API on one GPU, checked against CPU references, then timed |

The three published crates share one version; `metal2vulkan` pins `metal2vulkan-air` exactly
(`=0.x.y`), and `metal2vulkan-runtime` pins `metal2vulkan` the same way. License: dual,
`GPL-2.0-or-later OR LGPL-3.0-or-later`, at the recipient's choice. The root `LICENSE` is the
notice; `LICENSE-GPL-2.0`, `LICENSE-LGPL-3.0` and `LICENSE-GPL-3.0` (which the LGPL v3
incorporates) are the texts. Each published crate carries copies of all four, held equal to the
root's by a test (`published_crates`).

The translator's core lives in `crates/metal2vulkan-air/src/` and, in
`crates/metal2vulkan/src/`, `memory/`, `lower/`, `structurize/`, `spirv/`, `pipeline/` and
`bind/`. Prefer structural fixes there over one-off workarounds.

| Doc | Role |
|---|---|
| `README.md` | What it is, install, command line, quick library use |
| `docs/API.md` | The translator's API guide; the precision-note catalogue; accepted differences |
| `crates/metal2vulkan-runtime/README.md` | The runtime's guide: its floor, its contract with the consumer (memory, events, addresses, surfaces) and its known gaps |
| `docs/HOWTO.md` | Integration: tools, caching, failures, isolation |
| `docs/ARCHITECTURE.md` | The translator's stages and module map |
| `docs/VALIDATION.md` | The validation ladder |
| `docs/REPLAY-STREAM.md` | The replay stream format and its player |
| `docs/RESOURCE-ID.md` | The resource ID: its index classes, the texture and sampler words, and their test vectors |
| `docs/CONFORMANCE-COVERAGE.md` | Generated, along two axes: which Metal items the conformance suite compares against Metal, and which of each Metal enum's and option set's values it compared |
| `CONTRIBUTING.md` | Build, test, golden tables |
| `crates/metal2vulkan/src/env_vars.rs` | The `METAL2VULKAN_*` variables |

## The owner's rules

These override anything below. They are in priority order: when reality deviates, apply them in
order, and a lower one never overrides a higher one.

1. **Correct for documented Metal.** Fidelity means what documented Metal lets a program observe.
   Undefined or unobservable Metal behaviour is not emulated. Arithmetic and value answers
   (`float` and `half` maths, NaN bits, minimum and maximum, rounding, texel and colour
   conversions, sampling and filtering, resolves) are the device's own. Where one can differ from
   Metal's, the operation carries a static note: a `PrecisionNote` fixed per operation, never
   decided at run time.
2. **One path for every device.** Differences come only from Vulkan feature, property, format,
   limit and memory-type queries. Product code holds no vendor, device or driver ID outside the
   driver-bug table (Driver-bug rows, below), and no runtime policy switch. A test enforces this
   for `metal2vulkan-runtime`. One form means one form per
   Vulkan capability: where the floor cannot require a feature, that feature's query may choose a
   second form, for twenty only: 16-bit floats, storage-image reads without a format, 64-bit
   atomics, 64-bit floats, SIMD groups (the subgroup size range with its stages and operations,
   and maximal reconvergence), unified memory (decided by
   Vulkan's physical device type alone: one copy of a Managed buffer on an integrated or CPU
   device, two elsewhere; a texture over a host-pointer import in place on an integrated or
   CPU device, after one counted copy pair at its making, and through its per-use counted copy
   elsewhere; and a Shared heap's image texture in its heap on an integrated or CPU device, and
   elsewhere an optimal image of its own in device memory, its heap range left unused, whose
   device memory beside the heap's block is recorded as a known gap), the attachment feedback
   loop (decided by the layout feature, the dynamic-state feature and the local-read feature,
   `attachmentFeedbackLoopLayout`, `attachmentFeedbackLoopDynamicState` and
   `dynamicRenderingLocalRead`, all three enabled at device creation; a device with them takes the
   loop's enable as every render pipeline's dynamic state, which each draw sets to the colour aspect
   where it reads an attachment through the loop and to none elsewhere, with no create flag of the
   loop's, and orders a draw's reads through the loop after the draws Metal orders before them by
   one global memory barrier inside the rendering, by region, where every read is at its fragment's
   own pixel in a pass of one layer and one sample, and elsewhere by the rendering ended, one global
   barrier and the rendering begun again, that restart in a layered or multisampled pass recorded
   as a known gap; a device without them, one with one or two of them included, renders every pass
   through a render pass object of one subpass, of one of two
   forms: where each colour attachment the pass attaches below 4 takes the input
   attachment usage, the subpass takes each as the input attachment of its own index too, in the
   general layout, with a by-region dependency of the subpass on itself, and a draw reads such a
   colour at its own pixel in place; else the subpass takes no input attachment; each render
   pipeline content makes its pipelines against the render pass objects of both forms of its
   attachments' formats and samples, and a content that reads a colour in place is translated a
   second time for the second form; the render pass objects' encoding cost, each content's second
   pipeline and the second translation are recorded as a known gap; such a device, in a pass of
   the second form or for a read not at the fragment's own pixel, and on every device a
   Direct3D 11 plane, whose image takes only its texture's bind-flag usage, reads a render target
   through a counted copy of that target, recorded as a known gap), run-time texel
   offsets (a device with the maintenance8 feature takes a run-time texel offset as the sampling
   or read instruction's own operand; a device without it branches over the offset's values, and
   that branch's compile time is recorded as a known gap), the push window (the device's
   push-constant limit sizes it, up to 256 bytes; on a device below 256 the fields past the window
   come from the stage's parameter block, and an indirect command carries fewer vertex slots,
   recorded as a known gap), fragment stencil output (a device with
   VK_EXT_shader_stencil_export writes a fragment function's [[stencil]] as the fragment's stencil
   reference; a device without it draws each draw of such a pipeline once with a stencil reference
   of 0, which clears the stencil bits its depth-stencil state can replace and runs its other
   stencil operations, then once for each of those bits, and, where the draw writes depth under a
   depth compare other than always or never, once more for the depth; those draws, and the note
   that fragments of one draw that overlap leave the OR of their values, are recorded as a known
   gap), bound buffers (a device with the pipeline-robustness feature, robustBufferAccess2,
   robustBufferAccessUpdateAfterBind and the limits the bound layout needs binds a compute
   function's buffer arguments as storage buffers, each contained by its pipeline's robust buffer
   access 2, and a dispatch whose buffers differ from those its command buffer bound last writes
   and binds a descriptor set for them; that set's CPU and GPU cost, and a kernel's slower run on
   a device whose bound access costs more than its address access, are recorded as a known gap; a
   device without them reaches them at their device addresses with each access checked in the
   shader, and that check's cost is recorded as a known gap, as is the check that stays by
   structure on a slot a wide pointer, a typed atomic or the stage-in fetch reaches, on a slot
   bound below its argument's alignment, and on every render stage), constant buffers (ruled 12-04;
   a device that binds bound buffers, whose uniform-buffer limits
   (maxPerStageDescriptorUniformBuffers, maxDescriptorSetUniformBuffers and their update-after-bind
   twins) each hold 31, whose maxPerStageResources holds 62 and whose
   maxPerStageUpdateAfterBindResources holds the runtime's set 1 with 62 buffers of set 0, and whose
   minUniformBufferOffsetAlignment and robustUniformBufferAccessSizeAlignment are each at most 64
   bytes, binds each constant-space buffer argument of a compute function that the kernel only
   reads, in units of 32 bits or wider, with no ordered or atomic access, that is not a
   visible-function table, and whose every access is at a constant offset at or past the
   argument's address (an argument with an access at an offset that is not a constant, or at a
   constant offset before its address, keeps its storage buffer, decided from the kernel's IR on
   every device), as
   a uniform buffer of set 0 contained by its pipeline's robust buffer access 2, its range starting
   at the argument's address with no bind offset pushed, and places each setBytes copy at a
   multiple of 64 bytes, its range its length rounded up to a multiple of the larger of
   robustStorageBufferAccessSizeAlignment and 4 (as every view and check of a compute setBytes
   copy bounds it), with its tail zeroed past its length up to the next multiple of
   robustUniformBufferAccessSizeAlignment past that range; a dispatch that binds such an argument
   at an address that is not a multiple of the larger of minUniformBufferOffsetAlignment,
   robustUniformBufferAccessSizeAlignment and 16, to a buffer whose range from that address
   passes maxUniformBufferRange, to a setBytes copy whose range rounded up to
   robustUniformBufferAccessSizeAlignment passes it or 64 KiB, or to memory whose length is not a
   multiple of 64 bytes,
   runs a variant of its kernel that reads that argument as a storage buffer, made at that
   dispatch; a kernel the consumer compiled reads every constant-space argument as a storage
   buffer, and one
   compiled to read them as uniform buffers is refused at its pipeline's making; a device without
   them reads its constant-space arguments as the bound-buffers clause reads every buffer argument;
   that variant's compile at its first such dispatch, and a kernel's slower run where uniform
   buffers cost the device more than storage buffers, 4.0% in GPU time for one guest compute kernel
   on an RX 7900 XTX, whose compiled code in the uniform form is the storage form's less four
   scalar instructions, so its cause lies outside the kernel's code and is not identified, are
   recorded as a known gap), mixed passes over a linear
   plane (ruled 12-02; a device whose linear tiling offers a plane's format as a colour attachment
   renders a surface plane in place in every pass; a device that offers it only where every
   colour attachment of the pass is linear (the linear-colour-attachment feature) renders a plane
   in place in a pass of planes alone, and in a pass that mixes a plane with an attachment that is
   not one (another colour, a depth or stencil, a resolve) renders it through an optimal image of
   the runtime's with a counted copy into the plane at the pass's end and, where its load action
   is Load, a counted copy in at its begin; those copies and that image's memory are recorded as a
   known gap), texture buffer formats (ruled 12-02; for each format, does the device serve it
   natively for every access a texture buffer makes, as a uniform texel buffer, as a storage texel
   buffer, and as a storage write without a format, and, for a texture buffer made with both
   shader read and shader write usage, as a storage read without a format? A device that does
   makes a texture buffer of it the format's own view; where any of those is missing, that
   format's texture buffer of that usage is held as words, an `R32_UINT` view whose texels shaders
   convert, one answer per format and usage per device; on a device that holds any format so, a
   stage that reaches a texture buffer declares a stage constant, false by default, under which
   every word arm is dead code at pipeline creation, and each of its `VkPipeline`s has a words twin
   specialized with it true, made in the same make, which a draw or dispatch runs where a texture
   buffer held as words is bound at a slot its stage reaches or, for a stage that reaches one
   through a handle, while one lives on the device; the twins' second compile and memory, and the
   words' cost, 7.3 times the own view's GPU time for an `R8Unorm` texture buffer written on an
   RTX 3090, are recorded as a known gap, and storage texture formats (ruled 12-13; a device that
   holds a format directly as a storage image written without a format writes a single-sample
   texture of it made for shader writes through that view; where it does not, and on every device
   for a format the runtime holds through another (`A8Unorm` in red, an RGBX format, an
   extended-range format, an 8-bit sRGB format), the texture's storage element is a view of the
   format's storage alias (`metal::format::storage_choice`, `ExtendedRange::of_codes`: a format
   of the same codes in other places, which the device converts, or, where no format holds its
   codes, the unsigned integer format of its bits holding Metal's word), out of every resource
   ID's reach, its image keeping its own format, mutable, listing the alias and extended where its
   own format lacks the storage usage, where the device's image format query makes it so; a draw
   or dispatch that binds such a texture at a slot its function writes, or reads through
   `access::read_write`, runs a variant of its state that declares that slot as the alias and
   converts there, lowered at its first such draw or dispatch; that variant's compile, the
   conversion's cost, an `RGB9E5Float` write 45% slower than a store of the same words on an RTX
   2080, and the mutable image's cost (on an RTX 3090, 4096x4096 RG16Unorm, 200 runs, one sequential
   pass: sampled reads +0.05% and texel loads +0.8% at the median, inside the runs' spread; not
   measured on other cards), are recorded as a known gap)), word attachments (ruled 12-06; a device
   whose format
   query samples a format with a word layout, `RGB9E5Float`, a packed 16-bit format or a one- or
   two-channel 8-bit sRGB format, but offers no colour attachment of it, and renders the word's
   unsigned integer format, renders a single-sample render target of it through a view of its word:
   every single-sample texture of the format whose usage has render target, unknown usage included,
   is an image of the word's format listing its own, made with mutable format, whose views of its
   own format take only the usage that format holds, and a pass clears the word to Metal's clear,
   an 8-bit sRGB format's to the codes of the sRGB transfer in `f64`; a device that renders the
   format renders it in its own; the mutable flag's cost on such a texture's sampled reads (on an
   RTX 3090, 4096x4096 RG16Unorm, 200 runs, one sequential pass: +0.05% at the median, inside the
   runs' spread; not measured on other cards), and the sRGB clear's codes, which Metal's twelve-bit
   table may store otherwise, are
   recorded as a known gap), the quad exchange (ruled 12-09; a device whose compute stage runs the
   subgroup ballot and shuffle classes, `subgroupSupportedStages` holding compute and
   `subgroupSupportedOperations` holding `BALLOT` and `SHUFFLE`, stores the four word stores of one
   block at consecutive words of a kernel's bound buffer whose first word's offset is not a
   multiple of 16, where the kernel's IR proves it safe (the argument declared unaliased, its
   address not escaping, the block in no cycle, and no other access of the buffer and no fence or
   barrier on a path through the block), as one aligned 16-byte store of the unit each lane shares
   with its subgroup neighbour, the neighbour's words read by a shuffle, and a lane without such a
   neighbour, one whose neighbour is not active, not at the next 16 bytes or not in range, stores
   its words by themselves; a device without those classes keeps the four word stores; the ballot,
   the two shuffles and the tests each such quad adds, 192 of the stage bound's weight among them,
   are recorded as a known gap, as is the word stores' cost on a device without those classes), clock
   calibration (ruled 12-10; a device that lists `VK_KHR_calibrated_timestamps` or
   `VK_EXT_calibrated_timestamps`, the KHR first, whose time domains by that extension's query hold
   both the device's domain and the host clock's (`floor::TIME_DOMAINS`), places a command
   buffer's two timestamps on the host clock by one reading of both clocks together, taken as the
   device starts and again at a completion once 100 ms have passed since the last; a device
   without it places them by the completion it observed: the round's latest end timestamp at the
   host time the completion thread saw the round complete, taken again at a completion once 100 ms
   have passed, so on both forms no end is later than that host time and every span is the
   timestamps' own; that the second form's times trail the GPU's by up to the completion thread's
   latency, tightened by each later completion, and may cross by that much where the pairing is
   taken again or where a later completion is seen sooner after its end, are recorded as a known
   gap),
   coherent colour reads (ruled 12-11; a device with the attachment feedback loop that lists
   `VK_EXT_shader_tile_image` and reports both `shaderTileImageColorReadAccess` and
   `shaderTileImageCoherentReadAccelerated` enables the extension and that feature, and reads a
   fragment function's `[[color(n)]]` of a single-plane colour attachment below 4 whose image holds
   its format, or its alpha in red, at the fragment's own pixel (and sample) through the
   attachment's tile image (`OpColorAttachmentReadEXT`), coherent, in rasterization order, so a
   fetching draw neither ends the rendering nor records a barrier, and overlapping fragments of one
   draw read in primitive order; a device without it reads such a colour through the feedback loop,
   one by-region barrier recorded inside the rendering before each fetching draw after an earlier
   draw of the pass (in a layered or multisampled pass the rendering ended, one barrier recorded and
   the rendering begun again), and overlapping fragments of one draw unordered
   (`PrecisionNote::UnorderedFetchWithinDraw`); that a read through the tile image is undefined in a
   helper invocation where the device's `shaderTileImageReadFromHelperInvocation` is false, so a
   derivative of a value computed from it is undefined at a primitive's edge, which every such read
   notes whatever the device answers (`PrecisionNote::UndefinedFetchInHelpers`), and that no device
   the tests run on lists the extension, so the form has run on none of them, are recorded as a
   known gap), home layouts (ruled 12-14; a device that lists `VK_KHR_unified_image_layouts` and
   reports `unifiedImageLayouts` enables that feature and keeps every image at home in the general
   layout, an `RGB10A8_2P_XR10` render target's alpha plane read through the loop excepted, which
   is at home in the attachment feedback layout on every device with the attachment feedback loop
   where the device's image format query makes it so, so no pass, blit or copy moves an
   image out of its home and back: an image moves only to the attachment feedback layout for a
   pass that reads its own colour, never through `VkAttachmentFeedbackLoopInfoEXT`, to the present
   layout for a present, and from undefined where its contents are discarded; a device without it
   keeps each image at home in the layout of its use (shader-read-only, the attachment layout or
   general) and moves it for each other use; those moves' cost on such a device is recorded as a
   known gap), and
   Shared memory's host
   coherence (decided by the host-coherent flag of the memory type
   Shared takes, the first host-visible, host-cached type a buffer can use, a host-coherent one
   first: a device whose type has it makes no flush or invalidate call; on a device whose type is
   the cached type without coherence, the Shared memory a submission's command buffers and Managed
   copy-ins reach, and the runtime's own writes to Shared memory, are flushed before the GPU reads
   them, and the Shared memory a command buffer may write, and the bytes a copy stages for the
   host, are flushed then invalidated before the host reads them, at the command buffer's
   completion and before a shared event's value that a GPU signal raised is seen; that no device
   the tests run on shows a missed range, since each has a host-coherent cached type, and that the
   flush's cost grows with the Shared bytes a submission reaches, are recorded as a known gap). A
   second form chosen by anything else is not allowed.
3. **Native-like speed.** Structure decides speed: driver-owned memory, optimal images in real
   layouts, direct addresses (for a compute function's buffer arguments, bound buffers where
   rule 2's query takes them), nothing copied that Metal would not copy. Optimal images have two
   exceptions. A texture over a buffer, of any storage mode: a linear image on that buffer's
   memory (a Managed buffer's device copy, where it has one), in the device's own layout, created
   so its first use keeps the bytes, and where that memory is a
   host-pointer import on an integrated or CPU device (rule 2's unified memory), whose images
   must start undefined, a counted copy pair at the texture's making restores the bytes,
   with the alignment the guest reads from Metal's minimum linear texture alignment, and where a
   format query offers no linear image for the format and usage, a counted copy at commit. A
   plane texture of an exported surface: a linear image on the surface's own exported memory, at
   the pitch and plane starts the surface's export states, or, where the consumer names the DRM
   format modifiers it can take, an image of one of them that the device lists for the plane's
   format and usages, the driver choosing among them, on the same memory; and where the device
   offers no such image or cannot meet the layout the consumer asked for, the copy form of the
   same call, counted and recorded as a known gap.
   The exceptions do not grow.
4. **Small.** Every cache is bounded, every feature has one form, and anything unused is deleted.

**An accuracy note is logged, never fatal.** A precision note is recorded and announced, and the
work runs, on every device. Only what Metal itself refuses, an operation below the floor, or an
operation that cannot run at all may fail or end anything.

**The workaround ladder.** When a device misbehaves or is slow, take the first rung that works:

1. Find a form that is right and fast on all devices, and use it unconditionally. Verify it is
   within 3% on one GPU per vendor.
2. Decide by a Vulkan query.
3. If it is a driver bug: write a minimal repro, report it upstream, and prefer not using that
   feature at all. Stay on the Vulkan paths games exercise.
4. Record a known gap: a typed refusal or a static note.

There is no calibration. Where no single form wins on every device, take the form that is best on
the slowest GPU and record the loss on the others as a known gap.

**Fixed bounds.** A bound fixed in the source, the same on every device, is allowed where a
measurement shows the same crossover on every card measured. That is not calibration: no device gets
a value of its own. The runtime's README names the measurement and its cards beside the bound's
known gap.

**Driver-bug rows.** The one identity key allowed is a row of the driver-bug table. A row works
around a driver bug: a wrong result, a crash, a hang or a lost device, never slowness. Each row
names the driver ID and the range of driver versions that have the bug, and has a minimal repro,
which the owner files upstream. While no fixed driver exists the range is open and the row says so;
when one ships, the range ends below it, and a test holds that the row applies inside its range and
not at the fixed version, so the row dies there. Vendor-keyed tuning stays banned, as does every
other identity key.

**Never:**
- an identity-keyed branch, a driver-bug row excepted;
- an environment gate;
- a name key;
- a check that runs beside the program's work, device-start self-checks included;
- a second permanent form behind a switch.

**Time box.** A single-vendor investigation gets a time box, then rung 4.

**Copies.** Nothing is copied that Metal would not copy. A copy is never the answer to a design
question: it is allowed only as the last form on a device that has no other, and it is reported
as a known gap.

**No switches.** Never add a policy switch, a fact-table row (a driver-bug row excepted), a
device check or a ledger row.

## Translation honesty

- **Structure over names.** Decide lowering from IR structure (types, address spaces, access
  chains, AIR's metadata ABI), never from a function, type, variable or shader name. Dispatching on
  the stable `air.*` and `llvm.*` intrinsic families is allowed; the same holds for the bodiless
  runtime-library routines Metal's compiler links by symbol (the `___metal_*` maths routines and
  the `__tensorops_impl_*` family), where the declaration has no body and the symbol is the only
  thing that says what the routine is; an unknown member of such a family is a typed refusal.
  Prefer a structural test when one exists. A name-keyed branch that passes one shader while
  failing identically shaped others is a defect. No behavior keyed to an app, a shader hash or a
  corpus census.
- **Honest FALLBACK.** Unsupported input returns a typed `Err` (the command line prints
  `FALLBACK`). Never emit wrong-but-valid SPIR-V to silence a gate.
- **Scope.** The runtime has a floor: one Vulkan version plus a fixed extension list
  (`crates/metal2vulkan-runtime/README.md`); a device below it gets a typed refusal. Above the floor,
  refuse only what the device truly lacks, and implement the rest. A Metal feature a program can
  ask the device about is answered from the Vulkan query and refused where the device lacks it. A
  feature Metal gives every Mac device with no way to ask is built; until it is built it is a typed
  refusal recorded in the runtime's known gaps. A refusal a guest meets is a bug, ranked by how
  often guests meet it. A near-equivalent, the device's native answer included, is allowed only
  when the operation carries its static note (rule 1).
- **Unknown stays unknown.** Do not invent semantics for unsupported opcodes, types or layouts.
  Fail visibly and leave a test or a doc note.
- **No env-gated product paths.** Translation never branches on environment variables. The
  `METAL2VULKAN_*` variables are for tool paths, operational settings and default-off
  diagnostics only.
- **Fix causes, not observations.** A probe may explain a failure; committed behavior needs a
  structural or ABI reason.

## Claims and evidence

- A claim is only as broad as its evidence. One verified path does not license "all", "never" or
  "zero". Scope replies, commits and docs to what you ran.
- Say **verified** only for commands you ran and results you saw; say **expected** or
  **unaudited** for the rest.
- Prefer the smallest testable change. When you fix a bug class, add a test or a measurable check
  that fails without the fix.
- Evidence for a gated or device-specific path must show the path ran (a counter, a log line, an
  assertion), not only that a run passed.

## Translation ceilings

- **20 seconds per translation attempt, end to end**: handing the AIR to an isolated worker,
  translation, SPIR-V validation and reporting. Success or an honest FALLBACK must arrive within
  it. A timeout is a failure to diagnose and fix, never a way to classify supported input.
- **500 MiB per translation attempt**, enforced at the worker boundary (peak live allocations and
  resident growth). On a breach, kill the worker's whole process group and remove its scratch
  files. Do not raise the ceiling without a new explicit instruction from the user.
- Keep total use bounded: parallelize only independent rows, cap workers and queues, account for
  `workers × 500 MiB`. No unbounded threads, processes, queues, caches or retained IR.
- Corpus tools default `--jobs` to the host's logical CPU count; pass `--jobs N` only when asked.
- Remove work rather than hide it: incremental, shard-local indexing; parse only what is selected;
  cache immutable analysis; never reuse analysis across a semantics-changing rewrite.
- Changes to translation, planner, indexing or validation hot paths need release-mode evidence:
  wall time and peak memory for the largest relevant row and a bounded representative batch.
  Report the slowest row and the scope. Debug timings prove nothing.
- An over-budget translation is an active bug, never accepted debt. Add a deterministic check for
  the redundant work behind it.

## Validation coverage

Validation lives in `crates/metal2vulkan-validation`; [docs/VALIDATION.md](docs/VALIDATION.md)
has the commands.

- **Close the census.** The authoring-capability census
  (`corpus-triage --audit authoring-capabilities`) covers every indexed AIR identity. A fresh
  census is closed only when `classified == total`, `remaining == 0` and `unresolved == 0`.
  Reviews, allowlists, older observations or a smaller selection do not resolve a gap.
- **One vocabulary.** `ToolingRequirement` (`src/requirement.rs`) and the structural checks in
  `src/executor_contract/` are the contract between classification, the case checker, the Metal
  and Vulkan executors, stored facts and reports. Do not grow parallel string lists. Supporting a
  structure means updating the schema, validation, both executors, classification and tests
  together; what one side cannot execute exactly stays an unsupported requirement.
- **Describe families apart from gaps.** A focused `AuditTarget` selects current structural facts,
  not rows that carry a requirement, so fixing a capability does not empty its regression audit.
- **The index is an acceleration structure.** Refresh only new or changed shards; a warm,
  unchanged audit reads no source shard; an exact-row lookup reads only its own shard.
- **Cache validity follows semantics.** Fingerprints cover everything that can change
  classification, translation or expected output. Bump the matching version when behavior changes
  (`SEMANTICS_VERSION`, `ARTIFACT_FORMAT_VERSION`, `RUNTIME_VERSION`, the executor and census
  versions) and recompute through the indexed path.
- **Tests own their inputs.** Index, cache and audit tests build their own synthetic shards; they
  never depend on a private corpus, an existing index, filesystem order or cache warmth.
- **The right proof for the claim.** After classifier changes, a full
  `--reclassify-all` census, then a warm pass with zero source reads. After a feature change, its
  focused audit over the whole selected family. After translation changes, a fresh translation
  census where the corpus is available. Corpus-wide claims need corpus-wide results.
- **Authored evidence is execution.** Qualify a case on Metal, run the Vulkan candidate and compare
  the observations. A stored observation, a valid module or a manifest alone proves nothing.

## Tools and scratch files

- The libraries run no external tool. The command line runs `llvm-as` (for `.ll` input) and
  `spirv-val`. Tests and validation also use `llvm-dis`, `spirv-as` and `xcrun metal-as`. Each is
  found on `PATH` or through `METAL2VULKAN_<TOOL>`.
- Remove scratch files under the OS temp dir as soon as the tool is done with them; no long-lived
  dumps under fixed `/tmp` paths. FALLBACK repro bundles under `$TMPDIR/metal2vulkan-repros` (or
  `METAL2VULKAN_REPRO_DIR`) may stay.
- Keep disk writes down (CONTRIBUTING.md, "Many trees on one machine"):
  - make worktrees with `scripts/lean-tree worktree` (the observations are clones) and source
    snapshots with `scripts/lean-tree snapshot` (no observations unless the tree runs validation);
  - keep each worktree's targets inside it (`target/`, and `target/gpucfg` for `--cfg m2v_gpu`):
    kache shares incremental state only between in-tree targets; start a new one from a seed with
    `scripts/seed-target`;
  - builds are incremental, and compile through `scripts/rustc-wrapper` (kache where it is
    installed: a local cache that also carries incremental state between worktrees);
  - record Instruments traces through `scripts/xctrace-run`, and delete the `.trace` once
    exported.
- `pgrep -f` and `ps | grep` match their own command line. Always bracket the first character:
  `pgrep -f '[c]orpus-refresh'`.

## What not to commit

- Apple-owned binaries, disk images, mined metallib or AIR corpora, private golden sets.
- Anything derived from a consumer's guest shaders: shader caches, metallibs, translated SPIR-V or
  MSL, logs with shader text, census results over them.
- `crates/metal2vulkan-validation/corpus/local/`, and raw `*.metallib`, `*.air`, `*.spv` or
  `*.spvasm` dumps (gitignored).
- AIR or SPIR-V of anyone else's shader. The exceptions are our own: `.air` that
  `scripts/regen-air-fixtures` compiles from MSL we wrote, and synthetic `.spvasm` we wrote,
  committed under `crates/metal2vulkan-validation/fixtures/public/`.
- `target/`, `Cargo.lock` (ignored: this tree is library-first), `.cache/`, secrets, large binaries,
  name-keyed special cases.

Committed and allowed: synthetic fixtures under `crates/metal2vulkan-validation/fixtures/public/`,
authored cases under `corpus/cases/` and observations under `corpus/observations/` (no AIR bodies
in either).

## Layout and ownership

- Product logic stays in `crates/metal2vulkan`. The runtime reaches it only through its public
  API, which the compiler enforces. Validation and devtools use public APIs too; a test that needs
  an internal item lives in the crate's own `src/tests/`.
- Validation may depend on MoltenVK or a Vulkan ICD; none of that enters a published crate's
  dependencies.
- `crates/metal2vulkan/src/spv.rs` (the SPIR-V grammar items the translator names) and
  `crates/metal2vulkan/src/spirv_binary/table.rs` (the test parser's table, test-only) come from
  `scripts/regen-spirv-grammar/`, from Khronos's grammar JSON alone; never hand-edit them. A
  newly named opcode or enumerant goes in that script's `items.txt`, then regenerate.
- The published crates (`metal2vulkan`, `metal2vulkan-air` and `metal2vulkan-runtime`) take only
  dependencies that offer a GPL-2.0-compatible license (MIT, BSD, ISC, Unlicense or a similar
  option); never one that is Apache-2.0-only, GPL-3.0-only or LGPL-3.0-only. The dual license's
  GPL-2.0 option must hold for consumers that link the crates into GPL-2.0 programs. Code in
  their sources is ours or comes from such a source with its notice kept.
- The pipeline interface: link numbers set 0 densely in `ResourceSlot` order; set 1 holds the heap
  arrays (docs/API.md section 5).
- A new or changed refusal, `RuntimeGap` or public type regenerates `docs/REFUSALS.md`
  (`python3 scripts/refusal-surface/refusal_surface.py`) and updates the `api_surface` table.
  Public docs never link to private items.
- Every public runtime item has a doc comment that names its Metal counterpart and what differs
  or is refused.

## Build, test, CI

Tests run under [cargo-nextest](https://nexte.st) at its default parallelism. nextest skips
doctests, so they have their own line. The gate:

```sh
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps
cargo nextest run -p metal2vulkan -p metal2vulkan-air -p metal2vulkan-runtime -p metal2vulkan-devtools -p metal2vulkan-harness --all-features
cargo nextest run -p metal2vulkan-validation --all-features
cargo nextest run -p metal2vulkan-conformance --all-features
cargo test --workspace --all-features --doc
```

- MSRV: `rust-version` in the crates' manifests (1.98). The tree builds on the dated nightly
  `rust-toolchain.toml` pins, with rustc's parallel front end on every core (`-Zthreads=0`,
  `.cargo/config.toml`).
- Warnings are errors everywhere (CI sets `RUSTFLAGS=-Dwarnings`). Never hide one behind
  `#[allow(...)]`; fix it.
- Features: `serde`, `ash` and `cli` (which enables `serde`). Every gate passes `--all-features`;
  CI also builds `metal2vulkan` with no feature and with each alone.
- Device tests compile only under `--cfg m2v_gpu` or `--cfg m2v_cpu_icd`
  ([docs/VALIDATION.md](docs/VALIDATION.md)).
- CI (`.github/workflows/ci.yml`) runs on `ubuntu-26.04` and `macos-26` (never `*-latest`): format,
  clippy (all features, each feature alone, `--cfg m2v_gpu`), Rustdoc, the API reference check
  (`scripts/api-docs`), packaging, the suites, doctests, and on Linux clippy of the published
  crates and devtools for `x86_64-pc-windows-gnullvm` and `x86_64-pc-windows-msvc`, the device
  tests (the runtime's twice: at lavapipe's own width, and at 128-bit vectors, subgroups of 4, with
  a Mesa shader cache of their own) and public case qualification on lavapipe.
- On Linux, CI's steps that execute on a device (the `m2v_cpu_icd` device tests, the conformance
  replay and public case qualification) run on lavapipe in the image `scripts/lavapipe-image`
  builds from `scripts/lavapipe-image/pin` (the Arch Linux bootstrap tarball's sha256, one Arch
  Linux Archive date and each package's exact version), and when the conformance ledger's llvmpipe
  rows are re-recorded on another lavapipe, the pin and the ledger's `# llvmpipe:` line move in the
  same commit.

When chasing a hang, read the whole nextest output; do not pipe it through `head` or `grep`.

### The matrix

- Every check fans out: one leg per GPU, each on a different node at the same time, plus lavapipe
  and the Windows host. Macs record Metal reference results. CPU-only jobs go to nodes whose GPU
  is leased.
- After each merge, the replay matrix runs on `development` and attaches its results to the sha.
- Deterministic metrics come first: submissions, passes, barriers, bytes copied and pipelines per
  frame, and CPU instructions per draw and dispatch. Timing is judged only as a cross-GPU outlier.
- Leaks: live gauges per resource kind, zero at device drop, flat between loop iterations 100
  and 200, and a fill-past-capacity test for every cache.
- Every fixed regression adds its replay snippet or its budget.
- Lanes are cut by feature, never by vendor; at most six agents.

## Code style

- **No placeholder ownership tricks.** Never move IR, modules, functions, blocks, instructions or
  analysis out of a borrowed owner with `mem::take`, `mem::replace` with an empty value, `swap`
  with an empty value or a helper that does the same. Consume and return the owned value, borrow
  it, or restructure around an explicit result. Remove an existing occurrence when you touch it.
- Run `cargo fmt --all` before every commit; keep clippy clean.
- Match the surrounding style; prefer small files and structural fixes over special-case tables.
- No dead code: delete what nothing uses. A published crate's public item that a consumer
  calls is used, though no caller is in this tree. Before deleting one, search the consumer's
  checkout for it and name the hit or the zero in the commit message; ask the consumer only
  where a search cannot answer (a macro, a re-export).

## Docs and comments

- **No planning documents and no design citations.** Code, comments and docs cite no design-record
  entries (`D<n>`), work-package codes or TODO section numbers, and the tree keeps no plan, status
  or journal. The why of a change goes in its commit message; a durable contract goes in the doc
  that owns it.
- **The honest trade-offs stay current.** `docs/REFUSALS.md` (generated),
  `docs/METAL-COVERAGE.md` (generated), `docs/CONFORMANCE-COVERAGE.md` (generated) and
  `docs/API.md`'s precision-note catalogue and accepted differences change in the same commit as
  the behavior they describe. An open gap is recorded where a user reads it: a typed refusal, a
  static precision note, or the known gaps in the runtime's README.
- Consumer-visible API or command-line changes update `README.md` and `docs/`.
- Docs say what is true now, plainly; no history.

## Git workflow

- Commit at every coherent step: a focused subject, and a body saying what, why and how it was
  verified.
- Before each commit run `cargo fmt --all`, and nothing more.
- **Never work on or advance `master` unless the user explicitly asks for it.** Work happens on
  `development` (create it from `master` if it does not exist) or on your own branches off it.
  Only the user's explicit request moves `master`: no commit, merge, fast-forward, reset or push.
- **Merge into `development` at once**, with no pre-merge test, queue or gate. On a conflict, merge
  `development` into your branch, resolve it there, commit, and merge again. `development` may be
  broken for a while; a claim about a change still waits for its evidence.
- **Checks run on `development` after the merge**: fmt, clippy in every configuration, Rustdoc,
  the suites, the public-surface table, the authored compile census, the golden tables and the
  replay matrix. The golden tables and the compile census are re-blessed on `development`, not in
  the change.
- **Fix forward.** Every failure the checks report is a work item for the change's owner, fixed by
  a new commit. Never amend, rebase published history, squash, force-push or revert by rewriting
  history. Never use `git stash`.

## The loop

1. **Scope** the smallest testable increment and name how you will verify it.
2. **Read** the code and docs it touches; assume nothing.
3. **Change** it, keeping product paths free of env gates and name keys.
4. **Test** it with the test or measurable check it needs.
5. **Document** it where a durable contract changed.
6. **Commit and merge** into `development`, then fix forward what `development`'s checks report.

**Done** means merged into `development`, `development`'s checks green for it, claims matching
evidence, translations in the touched scope within 20 seconds and 500 MiB, and capability audits
still closed.
