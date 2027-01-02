# Architecture

How the translator turns AIR into Vulkan pipelines: the stages, the rules that hold across them,
and where each piece lives. The consumer's view of the same flow is [API.md](API.md).

## The pipeline

```text
metallib | AIR bitcode
  ── parse ───────► Library: the container's functions                  air::container, library
  ── decode ──────► a typed AIR module and its ABI                      air::{bitstream, bitcode, ir, intrinsics, abi}
  ── specialize ──► one inlined entry: function constants baked,        air::canon
                    constants propagated, loops of constant trip
                    count unrolled where that decides a texel offset
                    in a nest of at most 25 runs, or a branch and
                    leaves the entry no larger, private arrays
                    allocated as far as bounded indices reach,
                    linked functions resolved, pointee types erased,
                    where the profile orders no lanes, a block's last   lower::access::quad
                    store moved into both ways of its branch where
                    one opens with the three stores after it
  ── analyze ─────► MemoryPlan: provenance, one representation          memory
                    per value, slot windows
  ── select ──────► Plan: a strategy per instruction and interface      lower::select, lower::strategy
                    element, push-constant placement, requirements,
                    four word stores at consecutive words one store,    lower::access::quad,
                    a block's neighbouring loads of read-only memory    lower::access::joined
                    read from one pointer
  ── structurize ─► a structured tree over the AIR CFG                  structurize
  ── emit ────────► a typed SPIR-V module through the builder           structurize::emit, lower::*, spirv::builder
  ── tidy ────────► single-store promotion, dead values removed,        structurize::promote, spirv::{dead, roll,
                    half values held at 16 bits under the 16-bit float   hoist, share, sink,
                    controls, repeated regions of large entries rolled    carry, unset, reread,
                    into loops, loop-invariant loads of uniform views   bounds, carried_bools, half_hold}
                    moved before their loops, one load of a storage
                    image for its accesses, loads of the parameter
                    block moved down to their first use, structurizer
                    variables no later trip reads ended at each loop
                    trip's top, variables a path reads before it stored
                    them started at 0, a barrier before a shared word
                    loaded again behind the invocation's own atomic,
                    products whose bound the driver's compiler takes
                    too low computed without one, bools a loop
                    carries kept as numbers where the driver's
                    compiler misreads them
  ── verify ──────► the full verifier; requirements within the profile  spirv::verify, spirv::requirements
  ── serialize ───► SPIR-V 1.5 words with typed relocations, held to    spirv::serialize
                    the word cap
  = CompiledFunction, keyed by FunctionCompileKey (the caller may cache it)
  ── link ────────► bindings, Locations, spec ids, the pipeline         pipeline::link
                    layout, pipeline-wide limits
  ── relocate ────► the final words of each stage                       pipeline::relocate
  = ComputePipeline | RenderPipeline | tile and mesh pipelines
```

`pipeline::compile::compile_stage` runs one function from decode to serialize and keeps only the
relocatable module and plain metadata; the decoded AIR, the plan and the typed module are dropped
before it returns. It runs under `catch_unwind`, so a panic in the core becomes
`Error::Internal`, never an unwind into the caller.

Three rules hold across the arrows:

- **Each stage maps valid typed input to valid typed output.** No stage produces a form a later
  stage repairs, and nothing parses SPIR-V words to decide what to emit.
- **Nothing after `select` changes which instructions a function contains**, except the tidy
  passes, which preserve meaning. Link and relocate write only literal numbers (descriptor set and
  binding, `Location`, `SpecId`) into slots the serializer reserved, so one compiled function is
  reused by every pipeline it links into.
- **One representation per feature and device, chosen before emission.** `select` decides every
  strategy from the AIR and the device profile. There are no retries, no candidate modules and no
  validator in the loop. A family that cannot lower an input refuses it.

The library runs no external tool: it reads bitcode with its own reader and verifies with its own
verifier. The command line adds `llvm-as` for `.ll` input and `spirv-val` as an independent check.

## Where each piece lives

The AIR front end is its own crate, `metal2vulkan-air` (`crates/metal2vulkan-air/src/`). The
translator names it `air`, with its `graph` and `budget` modules at the translator's root. The
rest is `crates/metal2vulkan/src/`.

| Module | Role |
|---|---|
| `air` (`metal2vulkan-air`) | The container (metallib, bitcode wrapper, raw module), the bitstream and bitcode readers, the typed IR, the `air.*` and `llvm.*` intrinsic families, the metadata ABI (`AirAbi`), and canonicalization (`canon`: the blocks the bound function constants decide never run cut from each function the entry reaches (`canon::live`), inlining of what is left (each `byval` argument's copy made at its call first), function constants, SCCP (a value one of a few constants, from a PHI of literal constants or a `select` between two, folded member by member so a branch every member decides alike is decided; reading the integer and pointer fields of a constant global whose value is known, folding the integer bit operations `llvm.ctpop`, `llvm.bitreverse` and `llvm.bswap` and the scalar `llvm.umin`, `llvm.umax`, `llvm.smin` and `llvm.smax` on constants, settling the float operations a constant operand decides whatever the others hold (a NaN operand, the first in order: as it is beside a value the run computes, quieted where every operand is a constant; a product by a zero under `nnan` and `nsz`, `+0`), and reading the immediates of an intrinsic call that its function's parameters gave it once inlining makes them its call site's constants), the unrolling of loops whose constant trip count decides a branch where that leaves the entry no larger, the allocation of a private array of nested arrays as far as its indices reach where constants and counted loops bound every one of them (`canon::reach`), a pointer loaded from a constant table at an index only the run knows (a table of constexpr samplers) read as the `select` chain over the table's elements (`canon::const_tables`), a texture or sampler read through a choice of addresses in two objects read as a choice of the handles there (`canon::handle_choices`), one copied as the integer of its bits made the handle itself (`canon::handle_words`), each of MSL 4.1's generic pointers made a pointer of the one address space every pointer it may hold comes from, its space queries answered (`canon::generic`), devirtualization, linking, the load of a stack allocation's field that one dominating store wrote read as the stored value (an aggregate holding a pointer excepted), and an allocation no read is left of removed with its stores, so a lambda's closure of captured addresses leaves the captured objects' own (`canon::forward`), a scalar or vector field of a stack allocation several stores write read as the value of the store passed last, a PHI where ways meet, where that takes no more moves than the field has accesses (`canon::promote`), such PHIs that choose among structs of one constant buffer made one PHI of the struct's offset, its members loaded once (`canon::choices`), pruning, pointee erasure, the speculation of the short branch arms Metal's backend runs in every lane, the split of a whole array's or struct's load or store in buffer, threadgroup or stack memory into its members' accesses, a kernel's plain loads of a `constant T&` parameter's object at an offset fixed at translation time made in its entry block where nothing on any path before them may write device memory and no other root shares the parameter's pointer, each marked speculative, as the speculated arms' loads are, so lowering contains it against a short or absent binding at any offset (`canon::const_hoist`), and a kernel of a pipeline of OpenCL mode linked as Metal links it: the three hidden buffers appended, its buffer indices 3 on, OpenCL C's work-item reads made reads of their built-ins or of the first buffer, each image format query a read of the third, each `air.wg.barrier`'s flags read as OpenCL C's `cl_mem_fence_flags`, and each operation of a 1D image the 2D texture's that Apple's OpenCL binds for it, `canon::opencl` and `canon::opencl_1d`; and OpenCL C's vector data loads and stores made their element accesses, `canon::vector_data`). Canonicalization also writes the formats the binder and runtime read: the visible-function table's words and the rasterization-rate map's parameter data |
| `graph` | The shared RPO, dominator tree, loop forest and SCC |
| `budget` | `Budget`, `CancelToken`, and the per-attempt `Meter`: deadline, cancellation, work units, the byte ledger and every structural cap |
| `memory/` | Pointer provenance, the `MemoryPlan`, leaf access emitters, arenas, root and handle lookups, word composition, atomics; `memory::views`, a descriptor slot's views: a storage block or a uniform block |
| `lower/` | `select` (routing every instruction, intrinsic and parameter into the `Plan`), `strategy`, `push` (push-constant placement), `specialized` (bound-texture values read as push data), and one module per family: `arith` (each float operation in the AIR's order, decorated by its own fast-math flags, so the device's compiler groups and fuses only what they allow; `half_chain`, a fast-math `half` chain held at `float` precision between its roundings where the device has no 16-bit floats), `access` (with `quad`: four word stores of one block at consecutive words of one slot are one 16-byte store where each invocation finds their address a multiple of 16, and, where the IR proves it safe on a bound buffer, one 16-byte store of the aligned unit a lane shares with its subgroup neighbour elsewhere; and `joined`: loads of one block at neighbouring constant offsets of a slot nothing writes, reached by its device address, are read from one pointer), `texture`, `sampler`, `simd`, `sync`, `fragment`, `stage_io`, `dispatch`, `tessellation`, `mesh`, `raytracing` |
| `structurize/` | The structurizer over the AIR CFG, the emit walk that drives the families, and single-store promotion |
| `spirv/` | The typed SPIR-V IR and interners, the module and function builders, dead-value removal, the roll pass, the move of loop-invariant loads of uniform views out of their loops (`hoist`), the one load of a storage image's handle for every access of a function that names that image (`share`), the move of the parameter block's loads out of the entry's first block to their first use (`sink`), the stores of a null at each loop trip's top that end the structurizer variables no later trip reads (`carry`), the initializers of the variables a path reads before it stored them (`unset`), the memory barriers before the shared words loaded again behind the invocation's own atomic (`reread`), the form of the products whose upper bound a driver's compiler takes too low (`bounds`), the numbers that stand for the `bool`s a loop carries where the driver's compiler misreads those (`carried_bools`), the 16-bit holding of `half` values under the 16-bit float controls (`half_hold`), the verifier, requirement derivation and the serializer. `spirv::interp` is a CPU interpreter used only by tests |
| `spv.rs` | The SPIR-V grammar's opcodes and enumerants the translator names, generated from Khronos's grammar (`scripts/regen-spirv-grammar/`) |
| `spirv_binary/` | A reader of SPIR-V's binary form over the grammar's instruction table, used only by tests |
| `device/` | `DeviceDescription` (from a Khronos profile, or from `ash`) and the derived `DeviceProfile` every decision reads |
| `library/` | `Library`, `Function`, `CompiledFunction`, `FunctionCompileKey` |
| `reflection/` | Metal-shaped reflection of functions and pipelines |
| `pipeline/` | Descriptors, compile entry points, link and relocate, `PipelineInterface`, the pipeline layout, vertex input and fixed-function state, runtime facts, precision notes |
| `bind/` | What a runtime computes beside the compile: argument-buffer layouts, the ASTC, ETC and PVRTC decoders, rasterization-rate maps, Metal's draw and dispatch calls, and the heap classes and status words the lowering reads. It never calls Vulkan |
| `cache/` | `PipelineKey`, `SEMANTICS_VERSION`, the artifact encoding |
| `metal/`, `vk/`, `ash_interop/` | Metal's enums and format facts; plain-data Vulkan values; `ash` conversions (feature `ash`) |
| `error/` | The typed errors every entry point returns |
| `main.rs` | The command line (feature `cli`) |

The translator core (`lower`, `memory`, `spirv`, `spv`, `structurize`) and every submodule of a
public module are crate-private; no feature or cfg exposes them. The runtime
(`crates/metal2vulkan-runtime`), conformance, validation and devtools use the public API only. A test
that needs an internal item is one of the crate's own tests (`src/tests/`).

## Decisions come from structure and the device

- **The device profile.** `Device::from_queries` derives one `DeviceProfile` from the description's
  Vulkan queries alone, reading no vendor, device or driver identity. Every
  device-dependent choice (subgroup tier, buffer views, storage widths, robustness, push-constant
  room, limits) reads it, and its fingerprint is part of every cache key.
- **The device's native forms.** The maths, the grouping and fusion of fast-math arithmetic, NaN
  bits, minimum and maximum, `half` rounding and blends, the sampler and the texel and color
  conversions are the device's own on every device,
  each difference from Metal recorded as a precision note; on MoltenVK on Apple's GPUs most are
  Metal's own.
- **One body for a kernel's large functions.** An entry is one function with its calls inlined.
  Where that body would pass a fixed bound, calls merge first (`air::canon::merge`): the calls of a
  function that no thread makes twice in one turn of their loop become one call, which a switch on
  the call's number leaves again, and calls one after another go round to one such call, those of
  loops that call in every turn too. A function whose threads meet, at a barrier or another
  operation among them, keeps its calls, and calls go round only where no path from one to the next
  passes such a meeting. Where the merged body still passes a second bound, or a multiple of what the other form has, the kernel is
  made in that form: from its own body, with one body for each of the functions whose copies cost
  most (`air::canon::share`), where a call enters the body and its return goes back through switches
  on the call's number, over a stack of frames in thread memory for what a caller keeps
  (`air::canon::recursion`, which makes a recursion's machine too). That machine takes no kernel in
  which threads meet. A kernel whose functions hand each other an object that holds an address keeps
  every copy (`share::Node::hands`). The module and fixed bounds decide, on every device alike.
- **Structure, not names.** Families decide from IR types, address spaces, the metadata ABI and the
  `air.*` and `llvm.*` intrinsic contract. No branch keys on a function, type or variable name.
- **Typed refusals.** An input the device cannot run exactly is `Error::Unsupported`, naming the
  Metal feature and what would make it translatable. A missing pipeline input (a stage-input or
  vertex descriptor, a storage texture's format, a linked function) is `Error::NeedsInput`, asked
  for and never guessed; a function constant left undefined is no such input, as in Metal
  ([Accepted differences](ACCEPTED-DIFFERENCES.md)). A deterministic cap is `Error::LimitExceeded`. Only a deadline
  (`Error::Budget`) or a cancellation (`Error::Cancelled`) is transient.
- **Recorded differences.** Where the output gives a near-equivalent of Metal's answer, the stage
  records a `PrecisionNote`.

## Validity by construction

- **The builder makes invalid modules hard to write.** Typed constructors check operand and
  result types; storage-class rules hold by construction; `if_`, `switch_` and `loop_` are the only
  construct openers, each closed by its scope, so constructs nest correctly.
- **Types are interned with their layout**, so a type is unique and its explicit layout is part of
  its key.
- **Capabilities and extensions are derived** from what the module contains, never written by a
  lowering, and must lie within the profile (else `Error::Internal`, kind
  `RequirementsExceedProfile`).
- **The serializer** writes the logical layout and numbers result ids densely in order, so equal
  modules give equal words. Nothing nondeterministic (such as hash-map order) reaches the output.
- **The verifier always runs**, in release builds too, before any word leaves the crate:
  ownership, SSA dominance, structured control flow and canonical loops, convergent instructions,
  atomic pointers, an acyclic call graph, stage rules, the recorded interface and requirements, and
  the profile's rules. A violation is `Error::Internal` (kind `Verify`): a translator bug, never an
  input error.

## Structurization

The structurizer reads the CFG through a view: blocks are opaque units and terminators are shapes.

1. Prune unreachable blocks and fold trivial branches.
2. Make an irreducible graph reducible with a multi-entry dispatch, in which the invocations of a
   loop meet before each passage through its body; refuse nesting or output past the structural
   limits.
3. Find the loop nest.
4. Demote every block-crossing value and phi to a `Function` variable.
5. Canonicalize loops: back edges become `continue`, exits a `break` through one exit dispatch per
   loop, written as switches of at most 16 ways.
6. Place every acyclic region on the dominator tree, innermost loop first.
7. Let tail jumps fall out and route the rest through one pending variable.
8. Emit the tree through the builder, each block lowered by the plan's strategies.
9. Promote single-store variables back to values where dominance allows.

The output is linear in the blocks and edges of the input.

## Bounded work

Every compile takes a `Budget`: a wall deadline, a `CancelToken`, a deterministic work-unit cap and
a byte ledger. The `Meter` is threaded through every loop that scales with the input: it ticks work
units and charges each input-sized container before reserving it, so a refusal comes before the
allocation and the same input refuses the same way on every host. The crate keeps no global cache
and memoizes nothing; the caller caches compiled functions, pipelines and plans under the public
keys. A consumer that needs a hard memory ceiling or crash isolation compiles in a child process
([HOWTO.md](HOWTO.md#5-bound-a-compile)).

## Checks

Match the evidence to the claim; [VALIDATION.md](VALIDATION.md) has the full ladder.

| Check | Catches |
|---|---|
| clippy with warnings denied | warnings and common defects |
| unit and integration tests | construction and lowering regressions |
| the always-on verifier, and `spirv-val` in tests and the command line | invalid modules |
| interpreter tests (`spirv::interp`) | wrong compute lowering, out-of-bounds access, non-termination |
| the fixture sweep (`src/tests/public_fixtures_engine.rs`) | an invalid module, or an internal error, of a public fixture on a committed profile |
| golden output hashes (`src/tests/golden_hashes.rs`) | unintended output changes, and a fixture that stops compiling or starts to on a committed profile |
| authored cases run on Metal and Vulkan | answers that differ from Metal's |
| bounded release-mode corpus translation | time, memory and coverage over real AIR |

A valid module is necessary, not sufficient. A change that only silences the verifier or
`spirv-val` is unsound; unknown semantics stay refusals.
