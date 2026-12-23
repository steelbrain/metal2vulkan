# Validation

How to check that the translator and the runtime give Metal's answers. Two contracts are kept
apart:

- **Emitter stability**: the SPIR-V the translator emits for owned fixtures does not change
  unless the change means it to (the golden output hashes).
- **Semantic correctness**: an authored case gives the same observations on Vulkan as on Metal.

A valid SPIR-V module proves neither. Choose the smallest route that proves the claim:

| Claim | Starting point |
|---|---|
| An ordinary code change | The gate below |
| A behavior-preserving translator change | The gate, and unchanged golden output hashes |
| An intentional change of output | A synthetic regression test, the reviewed golden drift (and a `SEMANTICS_VERSION` bump), and the affected authored cases rerun on Metal and Vulkan |
| A corpus-wide support or performance claim | A resumable indexed `corpus-triage` audit, with its completion, read and time summaries |
| A runtime instruction budget (CPU instructions an encoder call retires) | `scripts/instruction-budgets` on Linux, an optimised build's figures, on lavapipe in the lavapipe image on an AMD Zen 4 and on a card per vendor ("The instruction budgets" below) |

Validation lives in the unpublished crate `crates/metal2vulkan-validation`. Paths below are
relative to it unless they start with `crates/`, `docs/` or `scripts/`. Each tool's `--help` lists
every option.

## The gate

```sh
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo nextest run -p metal2vulkan -p metal2vulkan-air -p metal2vulkan-runtime -p metal2vulkan-devtools -p metal2vulkan-harness --all-features
cargo nextest run -p metal2vulkan-validation --all-features
cargo nextest run -p metal2vulkan-conformance --all-features
cargo test --workspace --all-features --doc
```

None of these opens a device. They use the repository's own synthetic fixtures; private AIR and
GPU runs are optional and explicit.

## Device tests and GPU safety

A shader that never terminates keeps a GPU busy after its process is killed, and a wedged GPU can
hang the host. So everything that opens a device is explicit, bounded and refusable.

**Device tests compile only under a cfg** (not a feature, since the gate builds with
`--all-features`):

| cfg | Adds | Device | Run |
|---|---|---|---|
| none | GPU-free tests only | none | the gate |
| `--cfg m2v_cpu_icd` | Vulkan execution tests | a CPU ICD only (lavapipe) | Linux CI, with `LP_NUM_THREADS=1` |
| `--cfg m2v_gpu` | Vulkan and Metal execution tests | a real GPU | explicitly, on a host with a GPU |
| `--cfg m2v_gpu --cfg m2v_gpu_hazards` | the GPU hazards too | a real GPU | only to test that feature, by name |

`m2v_cpu_icd` and `m2v_gpu` are mutually exclusive; `m2v_gpu_hazards` adds to `m2v_gpu` and means
nothing alone.

Shared memory's coherence needs no cfg. Its flushes and invalidates (the runtime README, "Shared
memory's coherence") run only on a device whose Shared type is cached and not coherent, which none
of ours is, and a test run reaches them on a real GPU through devtools' driver shim
`cached_types_incoherent_icd`
(`crates/metal2vulkan-devtools/examples/cached_types_incoherent_icd.rs`, Linux alone): a driver
for the loader that wraps the driver `M2V_SHIM_DRIVER` names and answers its memory properties
queries with `HOST_COHERENT` taken from every host-visible, host-coherent, host-cached type, as a
Meteor Lake GPU under Mesa's Intel driver and i915 lists them, every other entry point and object
the driver's. Any test build takes it, a consumer's among them. Build it
with `cargo build -p metal2vulkan-devtools --example cached_types_incoherent_icd`, write a
manifest that names the built library,

```json
{"file_format_version": "1.0.1", "ICD": {"library_path": "/abs/target/debug/examples/libcached_types_incoherent_icd.so", "api_version": "1.3.0"}}
```

and run the tests with `VK_DRIVER_FILES` naming that manifest and `M2V_SHIM_DRIVER` naming the
driver's library (the `library_path` of the driver's own manifest, such as
`/usr/lib/libvulkan_intel.so`). Nothing in a published crate reads either variable. Every device
the process makes through the loader then reads its types so, the floor's check among them: Shared
storage takes a cached type that is not coherent, so the unchanged `--cfg m2v_gpu` suite runs the
calls on a GPU whose memory is coherent in fact; Vulkan allows both calls on a coherent type.

The view is on only in a job that runs the shim, and such a job proves it or fails. Before the
suite, `vulkaninfo` under the job's variables shows no memory type that is both `HOST_CACHED` and
`HOST_COHERENT`. After it, `tests::coherence`'s
`every_device_flushes_and_invalidates_only_where_its_shared_type_is_not_coherent` prints
`coherence state built` for the device, and flush and invalidate counts above 0 over the device's
life. A run without the shim passes that test with the state never built, so only these two checks
tell it from a run through the shim.

The view changes only what the device answers: the memory stays coherent, so a run shows which
flushes and invalidates are made and counted, never that a missed one loses bytes. Lavapipe cannot
take it: its one memory type also holds the parameter ring, which needs a coherent type, so through
the shim it is below the floor. Under the view every card refuses every dma-buf import
(`Limit::ImportCoherence`), and a card whose host-pointer query offers only its cached types
refuses every pointer import too.

A Managed buffer's two copies need no cfg. Under `m2v_cpu_icd` and `m2v_gpu` alike, the device
tests of `metal2vulkan-runtime` whose work a Managed buffer's form decides (those of
`tests::managed` that make a Managed buffer, and those of `tests::copy_over`, `tests::blit`,
`tests::over`, `tests::upload`, `tests::import`, `tests::spill`, `tests::sites`, `tests::gpu_span`
and `tests::resolve` that read the device's form) run each device in its own form and, on a device
that keeps one copy (`Device::has_unified_memory` true: an integrated GPU, or lavapipe), once more
through the two-copy view (`DeviceOptions`'s test-only `two_copies`, read where the device decides
its form; `tests::command::on_device::each_device_in_both_forms`). Through the view the device
keeps a Private device copy of every Managed buffer, as a discrete GPU does, and
`has_unified_memory` answers false; its Vulkan device, memory types and every other answer are its
own. So lavapipe runs both forms. The tests of the GPU times that `tests::command` holds (the times
on the host clock, their placement by the completion seen, the pairings' period, the stage
histograms and the empty command buffer) run the same way in the device's two forms of GPU times:
each device in its own and, where its floor took a clock calibration extension, once more through
the view without one (`DeviceOptions`'s test-only `without`, the extensions the view leaves out;
`tests::command::on_device::each_device_in_both_time_forms`), which places GPU times by its
completions. No device the tests run on lacks clock calibration, so that view is the second form's
only venue. Each device test prints the form it ran in: `M2V-TIMES <label> <device>: GPU times by
<extension or completion pairings>: <n> calibrations, <n> completion pairings`. The visibility
result test of `tests::stencil_export` runs the same way in the two forms of a fragment function's
`[[stencil]]` output: each device in its own and, where it lists `VK_EXT_shader_stencil_export`,
once more through the view without it (`tests::command::on_device::each_device_and_without`), which
draws the output by bits, so lavapipe runs both forms.

The bound form of a compute function's buffer arguments (`DeviceProfile::binds_kernel_buffers`) has
its evidence in the device tests on real cards whose query takes it, where each test prints the form
its dispatches took (`M2V-FORM`) and `tests::pool_reach` asserts the form the query chose; CI's
lavapipe legs take the address form, since lavapipe's `maxStorageBufferRange` of 128 MiB is below
the 2 GiB and 15 bytes the query needs there (the harness on lavapipe: `bound_dispatches` 0 on all
48 of its workloads, the 43 that dispatch each at their addresses).

**The instruction budgets** are optimised-build figures. The runtime's device tests that hold a
count of CPU instructions to a bar (the twelve-slot dispatch, the dispatch after its own
`setBytes`, the stage-in region, the patch draw, the stream-shaped draw, the small draws of one
encoder, a segment's encoding, the three texture-over-buffer tests and the three lock-budget
tests; `scripts/instruction-budgets` lists them) measure only where `debug_assertions` is off, decided
when the test compiles (`crates/metal2vulkan-runtime/src/tests/budget.rs`). An unoptimised build
counts other code: on lavapipe a dispatch of twelve slots retired about 74 000 or 82 000 instructions unoptimised, as
the serde version in the lock moved, and about 3 150 optimised with either. So in an unoptimised build each
such test prints `INSTRUCTIONS-NOT-MEASURED <device>: unoptimised build` and passes, and the debug
suites measure none of them; a refused counter prints the same word with the refusal.
`scripts/instruction-budgets` runs them with `--release`, or from an archive of a release build
(`--archive-file`), and passes only when every test it ran printed
`INSTRUCTIONS-MEASURED <test> <device>: optimised build` and none printed
`INSTRUCTIONS-NOT-MEASURED` or `SKIPPED`. Its last line is `INSTRUCTIONS-GATE PASS: ...` or
`INSTRUCTIONS-GATE FAIL: ...`. The counters are Linux's (`perf_event_open`), so it runs on Linux
alone: on lavapipe under `--cfg m2v_cpu_icd`, in the lavapipe image, and on a Linux card under
`--cfg m2v_gpu` with the node's `M2V_LOCK_EVENT` named for the lock tests. On lavapipe a count
holds lavapipe's code, the Vulkan loader's and the validation layer's beside the runtime's, so a
host's own packages would move it, and code that glibc chooses by the CPU. So lavapipe's bars are
counts in the lavapipe image, of the packages its pin names (`scripts/lavapipe-image/pin`), in
the environment `lavapipe-image budgets` sets and prints (one llvmpipe thread, 128-bit vectors,
and glibc's string functions held to their forms without AVX-512 and to fixed thresholds through
`GLIBC_TUNABLES`), on an AMD Zen 4 CPU. In that environment the counts on another CPU family are
not shown to match: an Intel Core Ultra 9 275HX read a commit's capture of 16 Managed buffers
about 230 instructions above an AMD Ryzen 7 8745H, but that test's count moves by about 285
between builds on one Zen 4. So `budgets` runs on an AMD Zen 4 alone, and refuses another CPU
(`lavapipe-image budgets-cpu` says which it is), until a run on two CPU families at one commit
shows every count agreeing. The gate runs there, over an archive of a release build made on the
host:

```sh
RUSTFLAGS='--cfg m2v_cpu_icd' CARGO_TARGET_DIR=target/cpuicd cargo nextest archive --release \
  -p metal2vulkan-runtime --all-features --archive-file target/cpuicd/budgets.tar.zst
scripts/lavapipe-image/lavapipe-image ensure
scripts/lavapipe-image/lavapipe-image budgets target/cpuicd/budgets.tar.zst
```

The container runtime's default seccomp profile refuses `perf_event_open` to a container without
`CAP_PERFMON`, so `budgets` adds that capability to its container, and nothing more; the command
runs as the user, so the host's `perf_event_paranoid`, at 2 or below, decides what it may count
(`scripts/lavapipe-image/lavapipe-image`). macOS and Windows offer no counters, and their legs
measure none of the budgets. CI's device tests run an unoptimised build, so they print
`INSTRUCTIONS-NOT-MEASURED <device>: unoptimised build` for every instruction budget and hold none
of them. The budgets are held by `scripts/instruction-budgets` in the lab's checks of each commit
that lands on `development`: on lavapipe in the image on an AMD Zen 4, and on each Linux GPU in
the round (the matrix's `budgets` suite).

Lint the gated code without running it, in its own target directory:

```sh
CARGO_TARGET_DIR=target/gpucfg RUSTFLAGS='-Dwarnings --cfg m2v_gpu' \
  cargo clippy -p metal2vulkan-validation --all-targets --all-features -- -D warnings
CARGO_TARGET_DIR=target/gpuhazards RUSTFLAGS='-Dwarnings --cfg m2v_gpu --cfg m2v_gpu_hazards' \
  cargo clippy -p metal2vulkan-validation --all-targets --all-features -- -D warnings
```

A site that stops announcing, or any other failing assertion, still compiles: the lint sees none of
it, and only a run does.

### The validation layer under `metal2vulkan-runtime`'s device tests

Every instance `metal2vulkan-runtime`'s device tests open runs under `VK_LAYER_KHRONOS_validation`, at
one version on every device (1.4.363.0), through one test helper (`src/tests/validation.rs`). The
product holds none of it: the helper enables the layer for its own test process with the loader's
and the layer's own variables (`VK_INSTANCE_LAYERS`, and `VK_KHRONOS_VALIDATION_REPORT_FLAGS`
`error,warn`, `VK_KHRONOS_VALIDATION_DEBUG_ACTION` `VK_DBG_LAYER_ACTION_LOG_MSG` and
`VK_KHRONOS_VALIDATION_LOG_FILENAME`, one log file per process). In an unoptimised build it turns
on the layer's synchronization validation too (`VK_KHRONOS_VALIDATION_VALIDATE_SYNC` `true`); an
optimised build is the instruction budgets' (above), whose counts take in the layer's code and
whose bars were set without it. Every device of the cfg's kind
an instance lists must name an active validation tool (`vkGetPhysicalDeviceToolProperties`), or
the test fails: the loader ignores a layer it cannot find, so a run without the layer fails rather
than passes. Once the instance is gone, the helper reads the log: any error or warning fails the
test, each line printed with the test's name. One test makes a deliberately invalid call and
checks that its log holds exactly that message, and one, in an unoptimised build, records two fills
of one range with no barrier between them and checks the same of the hazard: the layer says nothing
of a setting it does not know, so a version that named synchronization validation's otherwise would
turn it off in silence. A test process opens one instance at a time, and
the variables are set before it starts a thread: run the tests one at a time per process (nextest
does; libtest's runner with `--test-threads=1`).

The replay player's device tests (`metal2vulkan-validation`'s `replay::rt_replay`, Linux and macOS)
run under the same layer, through the helper the candidate runs use (`candidate::LayerOn`), at its
settings (errors and warnings, synchronization validation on, no message limit): each test's pipeline cache directory (`ScratchCache`) puts the layer over
the process's instances while it lives, each device the test opens must name an active validation
tool, and when the cache goes, after the test's devices, any message in the log fails the test.
`METAL2VULKAN_TEST_UNVALIDATED` does not reach them: they need the layer.

On a machine that has no layer, `METAL2VULKAN_TEST_UNVALIDATED=1` (off unless the value is `1`)
runs the device tests without it: the helper enables nothing, every device must then list no
validation tool, no layer message is checked, the tests of the layer's log skip, and each test
process writes `M2V-UNVALIDATED unvalidated run: ...` once to its standard error, past libtest's
capture of a passing test's output.

The run points the loader at the layer's directory, never at a system copy:

| OS | Variables |
|---|---|
| Linux | `VK_LAYER_PATH=DIR/linux` |
| Windows | `VK_LAYER_PATH` = `DIR\windows` as a Windows path, and `DIR/windows` first on `PATH` (the layer's SPIRV-Tools and C++ runtime DLLs) |
| macOS | `VK_LAYER_PATH=DIR/macos DYLD_LIBRARY_PATH=DIR/macos` (the layer's SPIRV-Tools) |

`scripts/validation-layer make DIR --linux-from HOST --macos-from PREFIX` makes `DIR`, a git
repository a job can carry: Linux's layer copied from a host whose distro package is that version
and unaltered (`pacman -Qkk`), Windows's from MSYS2's clang64 packages, each checked against the
SHA-256 the package database lists, and macOS's from a Homebrew install at that version. Each
directory's `VERSION` says where it came from.

**A GPU hazard** is a device test that, on purpose, faults a real GPU (a GPU write into read-only
host pages), holds one for long (a command buffer past about a second, or a dispatch that spins on
a word the GPU may never see the host raise, which only its cap ends), or allocates toward the
device's limits (multi-GiB buffers, heaps or no-copy ranges, `max_buffer_length`). On Apple's GPUs
the recovery from a fault fails other processes' command buffers in flight (`.config/nextest.toml`
has the measurement). So on a GPU a hazard compiles only under `m2v_gpu_hazards`, which no sweep,
lane, stress loop or gate may pass: `--run-ignored all` and test filters cannot reach it. Under
`m2v_cpu_icd` it compiles and runs as any device test, since a CPU ICD cannot take a GPU down. Its
doc comment says which hazard it is. Run one only to test that feature, by name, alone:

```sh
CARGO_TARGET_DIR=target/gpuhazards RUSTFLAGS='--cfg m2v_gpu --cfg m2v_gpu_hazards' \
  cargo nextest run -p metal2vulkan-validation --all-features -E 'test(=<the test>)'
```

- **Device selection is an argument.** Every device-opening binary takes `--device-type cpu|gpu`,
  with no default. `cpu` matches only a CPU device and never falls back to a GPU; `gpu` takes the
  loader's first GPU. `corpus-metal` takes only `gpu`.
- **Waits are bounded.** Every host wait on device work goes through `src/gpu/wait.rs` (10 seconds
  by default; `--gpu-wait-timeout SECONDS` raises it for one command). A test fails if an
  unbounded wait appears elsewhere.
- **The hang tripwire.** When a wait times out, or a submission ends with a device fault, the
  process writes `~/.local/state/m2v-gpu/hang` (`$XDG_STATE_HOME/m2v-gpu/hang` where that is an
  absolute path; JSON: what ran, on what, when), frees nothing and exits with status 86. While the
  file exists every GPU open is refused, as it is while one exists at `~/.cache/m2v-gpu/hang` or
  `/tmp/m2v-gpu.hang`, its older locations; a CPU device never checks it.
  `scripts/rerecord-venue` and `scripts/device-lane/device-lane` read the same three paths.
- **If a hang is suspected** (the tripwire, a device-lost, a display blink, an unresponsive UI):
  stop launching GPU work; read the tripwire; check for other GPU users on the host
  (`pgrep -fl '[c]argo'`), since another workload may fault the GPU on purpose; check the system
  log for GPU restarts; reproduce the suspect module on a CPU ICD only, where a stuck shader is an
  ordinary killable process; add a deterministic regression; then a person removes the tripwire.

### The whole device lane in one command

The device lane is what `--cfg m2v_gpu` adds: the delta between the workspace's test list with the
cfg and without it. `scripts/device-lane/device-lane` derives that delta from two
`cargo nextest list` runs, shards it by area, runs the shards one after another, and holds the run
to the lane. Its builds set `RUSTFLAGS` to `--cfg m2v_gpu` alone, so the lane holds no GPU hazard.

```sh
scripts/device-lane/device-lane --profile debug                      # the whole lane
scripts/device-lane/device-lane --profile release --list-only        # derive and prove, no device
scripts/device-lane/device-lane --profile release \
  --filter 'test(/^replay::rt_replay::/)'                            # a slice of it
```

- **`--profile debug|release` is required**, and the report records it. Debug keeps the product's
  `debug_assert`s, release is what a timing-sensitive test needs, and neither profile's result
  stands for the other.
- `--list-only` opens no device. `--filter EXPR` intersects a nextest filterset with the lane, and
  the report then says the coverage is of that slice alone, never of the lane. An expression that
  leaves the whole lane selected narrowed nothing, and stops the run.
- Each shard is compiled by its own `cargo nextest run --no-run` pass first, so its run has nothing
  to compile and its time is the tests' alone; a sibling cargo on the same target directory can
  invalidate a build between two shards. The lane assumes the GPU is its own for the run: on a
  shared host, run it under the host's exclusive GPU hold.
- Each run sets `METAL2VULKAN_TEST_REQUIRE_PINNED_LLVM=1`, under which a test that assembles its
  input fails where `llvm-as` is missing. Without the variable such a test prints `SKIPPED` and
  passes, which the lane, showing no passing test's output, would count as a test run.
- The cfg and plain legs keep separate target directories (`--cfg-target`, `--plain-target`),
  since `RUSTFLAGS` is part of a build's fingerprint. `--help` lists every option.

The shard set is derived on every run and never stored: a stored set grows no term for a test added
later, and would skip it in silence. A shard names its tests one by one, because a module holds
GPU-free tests beside device ones and a module prefix would reach past the lane.

The report (`$OUT/report.txt`, beside each shard's log, the two listings and `shards.tsv`) says:

| Line | What it means |
|---|---|
| the census | how many tests each build lists, the lane between them, how many of the lane are `#[ignore]`d, and the lane per test binary |
| `PROOF HOLDS` | every selected test is in exactly one shard, no shard reaches a test outside the selection, and the cfg build lists every test the plain build does. `PROOF FAILED` names what is adrift and stops the run before a device opens |
| a shard line | its exit status, the tests nextest ran, the tests it had to run, the seconds its build took outside the wrap, and the seconds the wrapped half took |
| the two cost lines | what the wrapped halves took in all and over how many turns, which is their turn in the host's queue and their run together and no finer, since the wrap does the waiting; then nextest's own figure for the tests, and what building cost outside the wrap |
| `COVERAGE HOLDS` | every shard ran exactly the runnable tests it holds, by nextest's own count and not the script's. nextest's `skipped` figure says nothing here: it counts every test of the shard's binary the filterset left out as well as the `#[ignore]`d ones |
| `VERDICT` | the line to read: every shard passed and the run covered the selection, or which of the two did not hold |

The lane's `#[ignore]`d tests are no part of a run of it: the cost and timing measurements and
the child halves of the tests that fork. The lane
lists them and runs none, so what each shard had to run is its tests but those; one of them runs
when a person asks for it by name.

The run exits 0 only when the proof holds, the coverage adds up and every shard passed. It is no
part of a gate: it opens a device, and takes the host's GPU a shard at a time for the length of the
lane. The lint above is what a pre-landing check can see of the cfg; an assertion needs this run.

**Generated-program fuzzers** (`metal2vulkan_devtools::fuzz`: structured, irreducible, inline,
access, workgroup, pointer select) run device-free in the translator's tests
(`crates/metal2vulkan/src/tests/fuzz_interp.rs`) on its SPIR-V interpreter, at every subgroup
width, against each generator's reference model. A longer soak:

```sh
METAL2VULKAN_TEST_FUZZ_SOAK='--seeds N [--first S] [--profile P] [--threads 32|64] [--jobs J]' \
  cargo nextest run --release -p metal2vulkan --all-features --run-ignored only fuzz_soak
```

Their device variants run under `--cfg m2v_gpu`:

```sh
RUSTFLAGS='-Dwarnings --cfg m2v_gpu' cargo nextest run --release -p metal2vulkan-validation \
  --all-features -j 1 -E 'test(/_fuzz::.*_on_the_device/)'
```

**Copied pages** (`crates/metal2vulkan-runtime/src/tests/page_places.rs`): threads that share one
queue blit 1 MiB buffers, and the CPU compares each 4 KiB page of them after every turn. The suites
run the pattern for 3 s, which holds the pattern and the comparison. An ignored soak runs it alone
on eight threads, until its first wrong page or for 210 s. On a UHD Graphics 630 with Intel's
Windows driver 31.0.101.2140 the soak met a wrong page after 31.7 s, and a plain Vulkan program of
that pattern met one 38 times in 1,295 s. Both print the device, the driver's version, the memory
types, the allocations and the pages copied, where they pass too:

```sh
RUSTFLAGS='--cfg m2v_gpu' cargo nextest run -p metal2vulkan-runtime --all-features \
  --run-ignored only -E 'test(/::page_places::.*::soak_/)'
```

## The matrix

The matrix checks one commit on every lab GPU and on lavapipe at once. The lab's round runs it at
each commit that lands on `development`: it collects each leg's records and judges them with
`scripts/matrix/results.py`, read from the tree at that commit, against the same leg's records at
an earlier commit (below). The tree holds the reading and the rules; the round is the lab's.

A leg is one GPU, named by its PCI `vendor:device`, or `lavapipe`, or `core`. Each of a leg's
suites is a job of the round, and the GPUs' jobs run at once, one at a time on each node.

| Leg | Suites | Built |
|---|---|---|
| Each GPU of a Linux node | `rt`: `metal2vulkan-runtime`'s tests, the replay player's stream device tests (`metal2vulkan-validation`'s `replay::rt_replay`) and the harness's device tests under `--cfg m2v_gpu`, under the validation layer, the GPU chosen by `VK_DRIVER_FILES` and, on Mesa, `MESA_VK_DEVICE_SELECT='vendor:device!'`; `budgets`: the lock budget's records from the instruction-budget tests in an optimised build (`scripts/instruction-budgets`), run after `rt` in its job (the leg's lock budget records, counted or `uncounted`, are this suite's alone: `rt` runs those tests unoptimised, where they count nothing); `play`: one play of a recorded stream by the replay player (`command-replay play`), its records read from the play's report | Once per commit on a CPU node: the tests as nextest archives, one unoptimised and one optimised, and the release player, carried to the GPU nodes, which only run them |
| Each GPU of a Linux node, in a job that holds its node alone | `harness`: every row of the harness command (`harness --runtime new`: the plan workloads, the creation rows and the runtime's own rows), a release build without the validation layer, on a fresh driver cache and pipeline store (below); `harness-again`: the same in a second process, its keys taking `harness-again-` (`AGAIN_KEEP`), which measures each row's spread between processes while the rows' first bars are set; `harness-retime`: a time outlier's alternated pair with the base's build (below). A card the lab holds on two nodes is measured on one of them, its node of record | The release harness, carried as the tests are, and the base's release harness, which the round's carry keeps for the newest stored commit of each card; the job holds the node alone (no other job beside it), runs no build and ends within 15 minutes |
| `lavapipe` | `lavapipe 1/4` to `lavapipe 4/4`: the same device tests under `--cfg m2v_cpu_icd`, under the validation layer, `LP_NUM_THREADS=1`, in four nextest partitions | On a CPU node |
| `core` | `core`: the gate's product suite (`metal2vulkan`, `metal2vulkan-air`, `metal2vulkan-runtime`, `metal2vulkan-devtools`, `metal2vulkan-harness`), plain | On a CPU node |

The round's other checks (lint, the doctests, the validation and conformance suites, the
conformance replay, the public cases) record nothing. The Windows host's and the Mac's legs run the
device tests too; their records are not collected yet.

A leg passes when no rule below fails; a suite that failed is its own job's failure in the round,
not the matrix's. A suite whose tests ran and printed no record fails its leg (`records_missing`):
without the collection below it prints none, and every rule would pass it unjudged; so does a
harness suite that ran and printed none. A round that selects a card's harness and gets no records
from it fails the matrix, naming why (no slot for the card, or a fence: the file and line that held
its node); a round that selects only some items (`--only`) and not the harness reads `not
selected` for it, which fails nothing. A leg's line
names the device and driver as `vulkaninfo` reported them, the node, the tests passed of those run,
the records, the base it was compared with (`no base` where it has none) and the jobs.

Every job that runs `metal2vulkan-runtime`'s device tests unpacks the validation layer's carry
(made by `scripts/validation-layer`) in its workspace, points the loader at its OS's directory and
prints the layer's version; a job whose layer does not unpack stops before its tests. The harness
command runs without the layer.

Where a job names a Vulkan driver's library in `M2V_DIRECT_DRIVER` (on macOS, Mesa's Mac driver,
`libvulkan_kosmickrisp.dylib`), `metal2vulkan-runtime`'s device tests load it themselves and give it
to the loader alone through `Instance::with_drivers`, as a consumer that ships its driver does;
the loader's `VK_DRIVER_FILES` and its own search then go unused, and each test's output says
`direct driver PATH`. Elsewhere the job's `VK_DRIVER_FILES` chooses the driver.

### Records and rules

A test records a value by printing one line on its standard output; the matrix collects the lines
of passing and failing tests alike:

```text
M2V-MATRIX <kind> <test>/<name> <value>
```

nextest prints a passing test's output only when asked, so each suite's nextest run takes
`NEXTEST_OUT` (`--success-output final --failure-output final`), and its output, standard error
joined, goes through the awk program `KEEP` (both in `scripts/matrix/results.py`): every line
through the run's summary line, then a failing test's output whole, and of a passing test's its
records and each line with `SKIPPED` in it, as `M2V-SKIPPED <test> <line>`. A device test whose
condition the device does not meet returns and passes, and that line is all that says so: the leg's
line counts the tests that skipped and names those that did not at its base. It fails none of them.

The value is an unsigned integer (`time`: microseconds, decimals allowed), and a key appears once
per leg. A line that opens with `M2V-MATRIX ` and is not a record (a key with a space in it, or no
`/`) fails its leg, as a key recorded twice does. The runtime's device tests print under the labels
of one table (`crates/metal2vulkan-runtime/src/tests/labels.rs`): each name is lower-case letters,
digits and `_`, each row is named by one test, and a both-forms test's second run, through the
two-copy view, prints under its label with `_two_copies` after it, a both-time-forms test's,
through the view without clock calibration, with `_uncalibrated`, and a stencil export test's,
through the view without `VK_EXT_shader_stencil_export`, with `_without_stencil_export`; the
table's own tests fail where two tests could print one key, and a test that runs one label twice
on a device fails.

Each suite of a leg is judged against its base: the same suite's records at the nearest first-parent
ancestor of this commit, among the last 20 commits whose records the round keeps, that holds the
leg in that suite, so a later record without the suite hides nothing (`suite_bases`); a leg with
none is judged by the rules that need no base. `instructions` and `time` are compared only with a
base measured on the same node (`NODE_KINDS`): a count follows the node's CPU, and a time its host
too. The harness's suites take their base only from a record under this commit's harness key, a
digest of the files of `crates/metal2vulkan-harness` but its tests (`tests/` and `src/tests.rs`,
which the timed binary cannot hold; `harness_key`): the harness's warm-up, windows and workloads are
part of the measurement, so a commit that changes any other file of the crate, a comment included,
sets the base for the next. A round whose harness times go unjudged prints why, one of three
(`UNJUDGED`): `harness key changed`, `fewer than 3 legs with a base` or `first round`, and stores
that verdict in its commit's record. A round whose harness times go unjudged where its base round's
(the nearest ancestor whose rounds ran the harness) went unjudged too fails its matrix item with
`two unjudged pin rounds in a row: <base sha> <reason>, <this sha> <reason>`.

| Kind | What it counts | Fails when |
|---|---|---|
| `metric` | A deterministic count per frame or per command buffer: submissions, passes, barriers, bytes copied, pipelines created; the replay player's totals of a play (`replay-rt/STREAM/RANGE/NAME`, [REPLAY-STREAM.md](REPLAY-STREAM.md) section 10), each one two plays of one stream at one commit on one card gave alike, printed only by a play that finished its range and skipped nothing; the harness's idle rows' counts (`harness-new/idle_frees/...`, `harness-new/idle_frees_under_commits/...`): their frees, those passed over and those of the quiet second; a harness set's first-use count (`harness-new/<set>/first_use_waits`): how many first uses of a pipeline waited while it was made, over the set's workloads; and the slow-reuse row's counts (`harness-new/slow_reuse/...`): its long Private allocations made, its idle allocations freed and its Private allocations made again within a second of a free | It is larger than the base's; a replay total, an idle row's count or a set's first-use count, when it differs from the base's either way, or when the base has it and the leg does not (`EQUAL_METRICS`); a slow-reuse count, when it is not 3 made, 0 freed and 0 made again on any card, base or none, or when the base has it and the leg does not (`SLOW_REUSE`); but a play's `submissions` and `submit_barriers`, the barriers the runtime's submit thread records as it sends one, each only when it differs from the base's by more than 0.1% either way, or when the base has it and the leg does not (`PLAY_BANDED`): the runtime groups command buffers into submissions by the room its queue has, which completions give, and a group about to go takes each command buffer already committed and ready behind it, which the host's thread timing decides, so two plays of one stream at one commit on one card differ by a few (70,525 and 70,526 submissions on the RTX 5080), and the round shows each beside its base's (`play_band_lines`); where a card's measured run-to-run spread of one stream's total is recorded (`PLAY_SPREADS`: the RTX 5080's `submit_barriers` of stream 3989224, 25,890 to 25,917 over six pins, 27 of it between two commits with the runtime and the replay player byte-identical), a value and a base both within that spread pass, and outside it the 0.1% band holds, and the round shows the spread beside the total; and a play's barriers recorded at the program's calls (`encode_barriers`) with its `submit_barriers`, when their sum differs from the base's sum by more than 0.01% either way in whole barriers (71 of 710,878; any where the base's sum is below 10,000), or when `encode_barriers` differs from the base's by more than 0.1% either way (`PLAY_SUM`, `PLAY_SUM_BAND`): one barrier can be counted in either part by timing, and five sites of the submit thread record their barriers once for all that a submission carries (the moves home of the textures its uploads keep, its last upload's end, `order_fills`, the sides of the copies of textures over a buffer, the hand-overs of memory another API shares), so the sum follows the grouping too (710,878 and 710,871 on one stream at one commit on the RTX 5080); a change that moves a play's barriers by less than the band passes, and the round shows the sum with its delta from the base's sum, in barriers and percent, and its band, passing or not, and both parts beside the base's; a failed sum's line names the five sites (`SUM_SITES`); where the base has no `submit_barriers`, `encode_barriers` is held exact |
| `instructions` | User-space CPU instructions per draw or per dispatch, and per harness run, the p50 over the row's timed runs: the whole process's (`harness-<runtime>/<row>/per_run`), and where the runtime names its threads, theirs with the harness's thread (`.../own_per_run`) and the rest, a driver's own threads (`.../others_per_run`) | It is more than 1% over the base's; the harness's counts are judged by the instructions gate instead (below) |
| `gauge` | Live objects of one resource kind, the key ending in the point it was read at: `@100` and `@200` (loop iterations: the harness's 100th and 200th runs, its churn rows' 100th and 200th iterations (`harness-RUNTIME/churn_all_day/KIND`, `harness-RUNTIME/churn_rest/KIND`, each iteration making and releasing every kind of its group, read once the device settled and went quiet, its idle memory freed and no free of its memory in flight, with what it holds back for later among them: memory given back and not yet freed, command buffers committed and not yet scheduled, the releases behind such a one, released textures over a Managed buffer whose images wait for their copy back), and a play's frames 100 and 200, where a play's record is the runtime's objects of a kind the program makes one at a time past the play's own, `replay-rt/STREAM/KIND_excess`, [REPLAY-STREAM.md](REPLAY-STREAM.md) section 10), `@busy1` and `@busy2` (the churn rows' busy reads, read once the device settled with no quiet wait: the first after the first iteration past 1,280 of the device's events since their quiet read after the 200th, the runtime's 1,024 idle events and a margin of 256; the second as many iterations past the first, or after the 1,200th where that is later; they read the pool's allocations in use, `allocations_in_use`, and the parameter ring's blocks, `ring_blocks`, and leave out the pool's `blocks`, which an idle allocation's free moves at a time no read fixes and which, read with no wait, count memory waiting for the block-maker thread), `@drop` (after the device dropped) | `@drop` is not 0, or `@200` differs from `@100`, or `@busy2` from `@busy1` (`FLAT_PAIRS`), or one read of such a pair is there without the other (`half_pairs`; a gauge without `@drop` passes, as a play's have none); for the memory pool's `blocks` (`POOL_GAUGES`), which frees allocations an earlier workload left idle once 250 ms and 1,024 of the device's events have passed since each went idle, only the second read over the first |
| `time` | A duration in microseconds: what a program waits on in a harness workload's run, timed on the host: for the frame rows (`frame`, `frame_5cb`), their throughput, two runs in flight, from one run's last completed handler to the next's, and their latency from idle as rows of their own (`<row>_from_idle`), one run in flight, from its first commit to its last completed handler; for another workload that times its command buffers, its last command buffer's commit-to-complete time (the others' lateness is a column of the harness's table and no record), else the host wall time a run adds (a run's GPU time is a record of its own, `harness-gpu-<runtime>/<row>`, parked here) | Only as a cross-GPU outlier: its ratio to the base's is more than 1.25 times the median of that ratio over at least 3 GPUs. A leg with such an outlier of a harness row's time has those rows re-timed after every leg's harness is in (`harness-retime`, one job that holds its node alone): its base's carried release harness and its own, alternated, base first, in two processes of each (`RETIME_PAIRS`), each process on a fresh driver cache and store and each row behind the workloads its first pass ran before it (`ALONE_BASE_KEEP`, `ALONE_KEEP`). The stored base only flags the row; its verdict is that pair alone (`time_outliers`, `pair_line`): it fails the leg where the lowest of the tip's processes over the lowest of the base's is more than 1.25 times the first pass's median and more than 1.25 times its own base, and passes otherwise. A pair past 1.25 times a median below 1 (the row got faster on the other GPUs) and within 1.25 times its own base passes, and its line notes that cross-card spread: the GPUs' median and this card's pair. A failing pair is not yet a regression (`PAIR_CONFIRM`): one more job that holds the card's node alone alternates the two builds as the re-time does, in four processes of each, and a report of the regression quotes both. A pair that lacks a process on either side fails, and so does a row whose base's harness the carry does not hold (`base harness not carried: no like-for-like`). A first-pass outlier past the 8 harness rows furthest out (`RETIME_ROWS`), and one that is no harness row's time, which the re-time does not time, are not re-timed: the one pass decides them, and they fail the leg (`NOT_RETIMED`). The row keeps its first pass's reading, and the pair is stored beside it (`fold_retime`) |
| `size` | The size a harness row whose size follows the device ran at (`long_4cb`) | Never: it says what work the row's times measured |
| `locks` | The lock budget's locked instructions per million added commands (`lock_budget/draw`, `lock_budget/bound_draw`, `lock_budget/dispatch`; rt's `tests::locks`), the whole process's in user space, on a node whose job names its CPU's event in `M2V_LOCK_EVENT` (`cpu_core/r21d0,cpu_atom/r21d0` on an Intel hybrid CPU, one per core type, summed; `r1e25`), in an optimised build | The test fails past 0.25 per added command, on every node alike; on a node whose job names the event, a GPU leg missing any of the three fails; elsewhere, and in an unoptimised build, each budget test passes counting nothing and prints `INSTRUCTIONS-NOT-MEASURED LOCKS <test>: <why>` and `M2V-MATRIX uncounted lock_budget/<key>`, which the leg's line shows as `not counted` |

Every round judges: `metric` against the base, equal replay totals, idle-row counts and first-use
counts (`EQUAL_METRICS`), the slow-reuse row's counts at 3, 0 and 0 on every card (`SLOW_REUSE`),
`instructions` against the base's 1% band, the `gauge` rule on the device tests', the plays' and
the harness rows' records (`@200` against `@100`, `@drop` at 0), the lock budget's records, the
harness rows' own checks (a row whose check fails prints `M2V-FAILED harness-<runtime>/<row>` and
fails its leg: the idle rows' is that, with no commits, the first free began within 25 ms past
the quiet second after the last take, none before it, and, with a commit every 2 ms, that each
free began from the 1,023rd to the 1,036th commit after its allocation was read idle), and the
cross-GPU outliers of the harness rows' times. The
instructions gate holds a frame or burst row to its stored count where `instructions.tsv` has one
for the card. The return row's most Private bytes (`harness-new/returns_to_fixed/most_bytes`) fail
past 535,625,728 on any card, or where they move more than one 16 MiB unit from the card's base
either way, and the round prints each card's value beside its base's (`most_bytes_line`).

A record the base has and the leg does not print is a check that no longer ran, or a test renamed or
removed. A leg that lacks a `metric`, `instructions` or `gauge` key of its base (`vanished`; the
parked records left out) names it on its line, `N of its base's records not printed: ...`, and
fails for it only where the table above says so.

What the matrix does not judge yet:

- the parked records below, recorded and shown;
- the pictures a play draws: a play that draws a wrong one with the same passes, barriers and
  copies passes. What a play reads back is recorded (`check-rt/STREAM/frame_F/OBJECT`, the first 48
  bits of its SHA-256: each `m2v.check` the stream holds, and the shown texture of each frame the
  player's `--check-presents` lists, [REPLAY-STREAM.md](REPLAY-STREAM.md) section 10), and the leg's
  line names each digest that differs from the same card's at its base, `N of its base's play checks
  differ: ...` (`changed_checks`), failing nothing: a stream and card's digests are to be held equal
  once two plays of one commit there are shown to give the same ones. A play whose stream holds no
  `m2v.check` and that lists no frame records none;
- a frame or burst row's instructions where `instructions.tsv` stores no count for the card: the
  file stores none today, and a row whose counts at one commit spread past 1% on a card is named
  here with its spread and gets none. Measured at 1c94527342, the spread of `own_per_run` between
  the harness's two processes (`harness`, `harness-again`; the larger over the smaller, less one):
  - Radeon 780M `1002:15bf`: `frame` 3.30%, `frame_5cb` 1.36%;
  - Radeon 780M `1002:1900`: `frame` 6.93%, `burst_2000x5` 1.57%, `burst_160_shared` 1.40%;
  - Radeon RX 7900 XTX `1002:744c`: `frame_5cb` 2.10%;
  - GeForce RTX 2080 `10de:1e87`: `burst_160` 1.13%;
  - GeForce RTX 3090 `10de:2204`: `burst_160_shared` 3.00%, `burst_160` 2.98%;
  - GeForce RTX 5080 Laptop GPU `10de:2c19`: `burst_160` 3.56%, `burst_160_shared` 3.07%;
  - Iris Xe Graphics (Raptor Lake-P) `8086:a7a0`: `frame` 5.54%;
  - Radeon RX 550 `1002:699f`: none;
- the time of a harness row that a card records and nothing judges (`RECORD_ONLY_TIMES`): its
  time (the steady) and its GPU p50 on that card take no part in the cross-GPU outlier judge, the
  leg shows its GPU p10, p50, p90 and steady (`record_only_lines`), and the row's counts and gauges
  stay judged, as do its times on every other card. On the GeForce RTX 5080 Laptop GPU `10de:2c19`,
  every time field of `row_tail_49`, `row_tail_27729` and `row_tail_27730`, whose word stores into
  Shared memory vary in time from run to run: in one process of 200 timed runs `row_tail_49`
  took 7.5 to 21.6 ms of GPU time a run, and across seven processes no band or floor of it held
  to 5% (steady 8.0 to 13.4 ms, p10 8.1 to 10.5 ms); and every time field of
  `sampling_deep_512x512x16`, whose steady time in one process sits at one of two levels, about
  50 to 67 us or about 78 to 98 us, at every commit: 24 processes alternated between two commits
  put each commit's per-process p50 at the higher level in 6 of 12. The four leave the list once
  a round on a newer driver shows one level in 3 processes. They joined it by the planner's
  ruling, under the shrink-only rule below;
- the return row's time (`harness-new/returns_to_fixed/took`): how soon an idle device is back at
  no Private memory, held by the row's check to a minute, the minute being the check's guard
  against a device that never comes back, no bound on how soon;
- the time of a harness row whose ratio to the base cannot be read on at least 3 GPUs, which the
  matrix item names with its reason;
- lavapipe and the Windows host's and the Mac's legs, which run no harness suite.

Each card and row named above with its spread is a hole in the matrix, so that list only shrinks:
a pair leaves it once the cause of its spread is read and fixed, or once its count is made stable,
and no pair joins it without the planner's ruling.

Every cache has a test that fills it past its capacity and records its gauge.

A play's checks (above) and eight kinds of harness record are parked (`PARKED_RECORDS` in
`scripts/matrix/results.py`): the
rows' GPU times and their median runs (below), the quartiles, mean and mix of the rows' own
instructions (below), a second process's records (`harness-again-`), the return row's time, a
harness set's first-use times (below), a re-timed row's first reading (`harness-first/`), and the
two-queue row's gaps with a run of its other queue's in them and its counts of gaps
(`TWO_QUEUE_GAPS`). That row splits its backlog's gaps by the GPU times recorded, not by the order
of the commits: a gap that a run of the other queue's falls in, at least in part, takes one of
two levels, so its percentiles (`harness-new/two_queues/a_gap_with_b_p50` and `_p90`,
`wait_a_gap_with_b_p50` and `_p90`) move between processes on unchanged code, and each part's
counts of gaps with such a run and without (`..._count`) follow timing; a gap with none
(`a_gap_no_b_p50` and its kin) is a time judged as any harness row's. Each part also counts the
gaps whose placed GPU times cross, the next start before the last end, which it times in neither
kind (`a_gap_crossed_count`, `wait_a_gap_crossed_count`): the count follows how the card's clock
reads move the runtime's pairing of its GPU clock with the host's, so it is recorded only, as a
driver's threads' instruction counts are, and each leg's line in the round shows it
(`TWO_QUEUE_CROSSED`). A
parked gauge's change between `@100` and `@200`, a parked count's change against the base, or a
parked time's cross-GPU outlier, is named on the leg's line and fails no leg, and a parked time's
outlier is never timed once more; a parked gauge's `@drop` still fails.

The harness's first-use records (`harness-new/<set>/first_use_*`: how many of the runtime's
first pipeline uses waited, and for how long) depend on the driver's shader cache, which outlives a
run. The harness times the runtime's rows in one process, `harness --runtime new`, with a fresh
empty cache directory (`MESA_SHADER_CACHE_DIR` for Mesa, `__GL_SHADER_DISK_CACHE_PATH` for NVIDIA),
and a fresh empty store for the runtime's own pipelines (the harness's `--store`), so its first
uses and its `create_state` row are cold. The count (`first_use_waits`) is held equal to the base's
(`EQUAL_METRICS`): 10 in each process of the authored set on all 8 cards. The times
(`first_use_wait_total`, `first_use_wait_longest`) are parked (`FIRST_USE_TIMES`): each wait is a
driver compile on the encoding thread against the cold cache, and two processes of one commit on
one card read 25,841 and 16,975 us in all (the Radeon 780M), so a make that grows slower at the
same count passes the matrix.

The run skips the creation rows (the harness's `--skip 'create_*'`): those run after it in a
process of their own, `--only 'create_*'`, on a fresh empty cache directory and store, so no row
before them warms the driver for them; that process's device records are kept as
`harness-<runtime>/creates/device/...`, apart from the other process's. Each creation row's first
sample is a fresh object's on a device that has gone that way once: the harness makes a warm-up of
the row's kind first (a buffer of the same length, kept; a compute state of another kernel, with
its dispatch; a render state of another fragment function), so what a device pays once, which a
guest that keeps its device pays once in its life, stays out of the sample. The compute state row
records the warm-up's time (`harness-<runtime>/create_state/device_first`) and two of its parts
apart, its creation call (`device_first_call`) and its dispatch's time from just before its commit
to its GPU start on the runtime's host clock (`device_first_commit_to_gpu_start`), and beside the
first's time (`first`) its creation call (`first_call`) and its commit to GPU start
(`first_commit_to_gpu_start`): each a key of its own, judged by the `time` rule. A row whose size
follows the device (`long_4cb`) is sized by the first run, and the later runs (the creation
process, the second process and a retime's) are given that size (the harness's `--size`); each run
records it as
`size harness-<runtime>/<row>`.

A harness row's time is judged by the `time` rule alone, as a cross-GPU outlier, and a row whose
time was recorded more than once fails, with no one time to show. The frame and burst rows
(`WALL_ROWS` in `scripts/matrix/results.py`), where the runtime counted them (Linux, a node
that grants the counter), must also pass the instructions gate, on the runtime's own
instructions per timed run: those of the threads it started, which `Gauges::threads` names, and of
the harness's thread (`instructions harness-new/<row>/own_per_run`). A driver's own threads are
left out (`.../others_per_run`): they swing by millions of instructions per run between processes
(NVIDIA's on `burst_160`, 0 to 25 million), where the runtime's own do not. The own count is at
most 1.03 times its stored count (`scripts/matrix/instructions.tsv`: an optimised build's counts,
one per card and row, stored for a row whose counts at one commit lie within 1% of each other on
every card). A stored count only ratchets down: a leg more than 1% under it is named, and nothing
raises it without a ruling; a row with none stored is named. The file stores no count today.
A run that records its whole count but not its own fails the row. Every row records its
counts; only these are gated on them.

Beside a row's own count, the p50 of its timed runs, the 25th and 75th percentiles of the same runs
and their mean are recorded (`instructions harness-p25-<runtime>/<row>/own_per_run`, `harness-p75-`
and `harness-mean-`), and where the 25th and 75th differ by more than 1%, the runs below the
midpoint between them and the runs from it (`metric harness-mix-<runtime>/<row>/own_runs_below` and
`own_runs_above`). A row whose runs take two levels shows both levels and how many runs took each,
where its p50 lands on one of them. They are parked and judged by nothing.

Each row's GPU time, the p50 over its timed runs of a run's first GPU start to its last GPU end, is
recorded as `time harness-gpu-<runtime>/<row>` where the row has one; it is parked, shown and not
judged. Beside each row's time, the steady window of its runs, the median of the same runs is
recorded as `time harness-p50-<runtime>/<row>`, on the same scale; it is parked and not judged, so
the row's time stays the steady window and the cross-GPU outlier judge with it. A row whose median
run is more than twice its time took two levels, the steady window the lower one: the round names
such rows of each leg on a line of their own, `two-level rows: N`, each with its time and median
(`two_level_rows` in `scripts/matrix/results.py`), and that line fails nothing. A re-timed row's
median is its first pass's. `harness_rows` (in `scripts/matrix/results.py`) gives, under a leg's line, every harness
row's time, its GPU time and, where the leg counted them, its instructions per run (with the
runtime's own). Under the line of a leg that a time key fails, the round shows every sample of that
key by pass: the first pass's reading, the second process's, the re-time's and each alone run's,
at the commit, at its base and at the three stored commits before the base that hold the leg's
harness suite, a commit measured under another harness key or on another node marked
(`time_sample_lines`). The samples fail nothing.

The golden hash table's translations do not move. The table compiles through
`Device::from_queries`. When its test reports a cell that changed under an unchanged
key, or one under a changed profile fingerprint, the leg fails with `GOLDEN TABLE MOVED`. The one
exception is a range where a commit since the table's last bless has a subject that starts with
`old-runtime regression fix`. New, gone and re-keyed fixture rows only need a bless.

`metal2vulkan_devtools::instructions::InstructionCounter` measures `instructions`: the calling
thread's user-space instructions from Linux's `perf_event_open`, the form an unprivileged process
may open at `perf_event_paranoid` 2. On a hybrid x86 CPU it sums the event over each core type's
unit, since the generic event counts on one of them only.
`metal2vulkan_devtools::instructions::ProcessInstructions` measures the harness's: one counter per
core type opened with `inherit` before the harness makes a device, so it counts every thread the
runtimes and their drivers start. `metal2vulkan_devtools::instructions::ThreadInstructions`
measures the runtime's own: one pinned counter per core type on each thread it names, opened by
its OS id before a row's timed runs, beside that thread's task clock, and the harness names it on
each row it counted (`<row> new own instructions: pinned instructions events of N threads, ...`).
Off Linux none opens, so the Windows leg records no `instructions`; a node that refuses them
records none either. Each read carries its events' enabled and running times, and a count whose
events ran on their units' counters for less of the time than their threads ran (the kernel
multiplexed one, or could not place a pinned one) is refused, never returned: the budget test
fails with "counter multiplexed" or "counter could not be scheduled", and the harness's run
fails. The runtime's own threads' count refuses only as "counter could not be scheduled": its
events are pinned, so nothing multiplexes them, and only a pinned event of a CPU's, or of the
thread's opened before it, can keep one off its counter.

The rules have their own tests, which need no cluster:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/matrix
```

## The Linux gate in a container

`scripts/linux-gate` runs CI's Linux job, or any command, in a container: Ubuntu 26.04 pinned by
digest with CI's packages, plus `VK_LAYER_KHRONOS_profiles` built from a pinned
commit. A command's CPU-ICD execution runs there on the container's lavapipe; the container never
sees a host GPU.

```sh
scripts/linux-gate --cpus N [--slot NAME] [--platform amd64|arm64]            # ci.yml's Linux job
scripts/linux-gate --cpus N [--slot NAME] [--platform amd64|arm64] \
    [--icd lavapipe] [--profile P] \
    [--private-corpus DIR] [--scratch DIR] -- <command> ...                   # any command
```

- The container gets 4 GiB of memory per CPU. Each `--slot` keeps its own target volume; remove a
  slot's volumes when you are done with it.
- The default command runs the Linux steps of `ci.yml` in order. The steps that execute on no
  device run in the container (`scripts/linux-gate-ci`). The steps that execute on a device, those
  that call `scripts/lavapipe-image/lavapipe-image` (the device tests at lavapipe's own width and at
  128-bit vectors, the conformance replay, the runtime's device tests and the replay again through
  the driver shim without the attachment feedback loop and format modifiers, and public case
  qualification), then run on the host in the lavapipe image, the Mesa and LLVM the conformance
  ledger's llvmpipe rows hold on, with CI's commands (`scripts/linux-gate-ci-device`), on what the
  container's last step built. So the default command needs a Linux x86-64 host with docker and
  `cargo-nextest`, at `--platform amd64`. Change the scripts with `ci.yml`: the validation test
  `linux_gate_ci_steps` fails while a Linux step of `ci.yml` is not a step of
  `scripts/linux-gate-ci` (or, for a device step, of `scripts/linux-gate-ci-device`) by its name
  and in its order, running `ci.yml`'s commands with only the gate's build share, the crate
  directory of a binary built in the container, and a build's messages to a file added. The steps
  that install the runner's tools (`rustup toolchain install`, `apt-get install`) are held to the
  image instead: `scripts/linux-gate.Dockerfile` installs the toolchain and every package they
  name.
- `scripts/qualify-public-cases` (also run by CI) runs the public cases on lavapipe against their
  committed Metal rows, and fails on anything but a match.
- lavapipe's vector width follows the host (128 bits on arm64, 256 on x86 with AVX2);
  `LP_NATIVE_VECTOR_WIDTH=256` forces the wider one, and `LP_NATIVE_VECTOR_WIDTH=128` the narrower
  (subgroups of 4), at which CI runs the runtime's device tests a second time. Give a run at a
  forced width a Mesa shader cache directory of its own (`MESA_SHADER_CACHE_DIR`): llvmpipe keys
  its disk cache without the width (Mesa 26.2.4), and a cache shared between widths hands a shader
  texture functions of the other width, which read wrong texels or fault.
  Where the forced width is not llvmpipe's default, each shader compile stores the default and then
  the forced width in one global variable with no lock (Mesa 26.2.4), so a shader that another
  thread builds at that moment can mix the two, and it reads wrong texels or crashes LLVM. On x86
  with AVX, give a 128-bit run `GALLIUM_OVERRIDE_CPU_CAPS=sse4.1` too, as CI does: it takes AVX away
  from llvmpipe, whose default is then 128 bits.
  Without AVX, LLVM crashes as llvmpipe compiles for one device test
  (`every_device_renders_extended_range_targets_as_metal_stores_them`), which CI runs at 128 bits on
  its own, without the override. Give each of the two forms a cache of its own too.

## The private corpus

Optional, local and never committed: AIR harvested from metallibs on a Mac, kept as JSONL shards
under `corpus/local/`, with a disposable SQLite index (`corpus/.index.sqlite`) of identities, byte
locations and cached facts. [corpus/README.md](../crates/metal2vulkan-validation/corpus/README.md)
describes the formats.

```sh
cargo run -p metal2vulkan-validation --release --bin corpus-harvest   # macOS
cargo run -p metal2vulkan-validation --bin corpus-index
cargo run -p metal2vulkan-validation --bin corpus-status
```

- **Harvest** merges new rows only into the shards they belong to, and creates no obligations.
  A row is one entry point of one module; library modules that only supply linked functions are
  kept apart (`corpus/local/library-modules`).
- **Indexing is incremental**: an unchanged shard is never opened, and a warm index reads no
  source bytes. `--rebuild` is for recovery only; `--check` verifies the index against the shards.
- Sweeps that write into the index run under `lockf /tmp/m2v-index.lock <command>`.
- Tools built in a worktree default their corpus root to that worktree; pass `--corpus DIR` to use
  another checkout's.

### Audits

Every audit is a `corpus-triage --audit ...` run over indexed rows, each attempt in a killable
worker under the 20-second and 500-MiB ceilings, resumable in bounded batches (`--limit N`,
`--after HASH`), with `--jobs` defaulting to the host's logical CPU count.

| Audit | What it answers |
|---|---|
| `authoring-capabilities [--reclassify-all]` | For every indexed AIR identity, whether a case can express and both executors can run its structure (`ToolingRequirement`s). Closed only when `classified == total`, `remaining == 0` and `unresolved == 0`; a warm rerun reads no source shard. A row Metal cannot build (`metal_refused`) or the runtime refuses, typed (`runtime_refused`: a requirement whose limit is `Limit::Runtime`, each held both ways by a lavapipe device test where the runtime has a call for it) is closed without that executor's run and counted apart; a tooling gap of its own still keeps it open |
| `translation --profile P...` | Each row translated for each committed profile, recorded as a typed outcome class under the current product fingerprint (`--current-fingerprint`, `--retry-failures`, `--hash-file PATH` select rows). It fails when a row breaks a ceiling |
| `budgets --profile P...` | The budget gates from recorded rows: no row above 20 s or 500 MiB, no stopped worker, and each row's ledger peak at least 0.7 of its allocator peak |
| `specialization --profile P...` | Rows translated under planned function-constant value sets and the pipeline inputs their AIR states, not only with none |
| `authored-compile [--bless \| --bless-additions \| --case ID]` | Every committed authored case compiled, with the requests its executor builds, as the runtime compiles them (a kernel for its dispatch's threadgroup size under its stage-input descriptor, as the module the runtime runs for the case's own dispatch: where it does not observe its threadgroup partition, its partial-threadgroups variant, the one module the runtime makes and runs for it; where it does, its plain module for a whole grid and that variant for a `dispatchThreads` grid that is not a whole number of threadgroups; under the inputs the runtime's state lowers it under: its constant-space arguments through uniform buffers on a profile that binds them so, its stage-input descriptor narrowed to the attributes it reads, and none of the inputs a dispatch's bindings add; a draw with no variant), on each profile of `corpus/authored-compile.tsv`; each kernel case also compiles its partial-threadgroups variant, which the runtime makes with every kernel's state (for a kernel that observes its partition, on emulated simdgroups where the case's threadgroup ends in a partial simdgroup of the variant; for one that does not, or a case whose own grid is ragged, its case row's module compiled again), recorded on a row of its own (`<case_id>/partial_threadgroups`). It fails on any changed cell. It also checks the case checker's layoutless trace against the translator: a case whose entry reads a handle out of a buffer that binds no argument buffer, which the checker did not raise for `layoutless_buffer_handle`, fails as an under-raise (`class=under_raise`, its key the cause) where the translator refuses a row of it as a pointer cell or for an argument-buffer cause other than `HeapFeatures`; a case the checker refuses for that requirement alone keeps the refusal as its cell, and its own row is probed on each profile in order up to the first refusal: one that compiles on every profile is reported as an over-raise (`authored-compile-over-raise`, `over_raises`), never failing the run. The check sees only the committed authored cases: a corpus row no case authors is never compiled here, so neither direction is checked for it. The table is re-blessed on `development` |
| `bitcode-reader` | The bitcode reader's decode compared with `llvm-dis`, and the intrinsic census |
| focused audits (`rasterization-rate-maps`, `sample-rate`, `ulong-textures`, `layoutless-buffer-handles`, `fragment-varyings`, `linked-functions`, `tile-functions`, `mesh-draws`, `barriers`) | One structural family, selected by current facts, translated in batches |

The translation, specialization and authored-compile audits, and `corpus-pipeline`, compile for a
committed profile as the runtime's device describes it (`engine::runtime_description`): read at
the runtime's Vulkan version and restricted to what the runtime enables of it
(`engine::runtime_enables`, of `metal2vulkan_runtime::floor::enable_set`). Every Vulkan context
the executor opens enables the same set. It is the runtime's tables applied to what the profile
states, which differs from the runtime's own answer for a device in four places:

- The runtime enables the border swizzle's two features together or not at all; a profile that
  states `borderColorSwizzle` without `borderColorSwizzleFromImage` (the NVIDIA ones) keeps
  `borderColorSwizzle` here, where the runtime enables neither.
- The runtime enables the attachment feedback loop only where the device's descriptor limits hold
  the attachment reads; this keeps it wherever the profile states it.
- A profile below the runtime's floor (`moltenvk-m3`, which states `nullDescriptor` and `logicOp`
  false) is compiled for the set's intersection with what it states, not for the runtime's answer,
  which is to refuse the device.
- A context at API 1.2 (every context without a profile restriction) reaches the features the
  runtime's version has as core through their extensions, and has none that only that version
  brings without an extension.

```sh
cargo run -p metal2vulkan-validation --release --bin corpus-triage -- \
  --audit authoring-capabilities --limit 100000
lockf /tmp/m2v-index.lock cargo run --release -p metal2vulkan-validation --bin corpus-triage -- \
  --audit translation --profile runtime-floor --profile moltenvk-m3 --current-fingerprint --limit 500 --summary-only
cargo run --release -p metal2vulkan-validation --bin corpus-triage -- \
  --audit budgets --profile runtime-floor --profile moltenvk-m3 --summary-only
```

Other corpus tools:

- `corpus-pipeline --device-type cpu|gpu --profile P` is driver acceptance (L4), on lavapipe and
  the real cards. It compiles each row in a compile worker, then asks the device's driver for its
  pipeline. A render row's pipeline is created from the pipeline layout its artifact carries, with
  nothing drawn. A kernel row is made as a guest's kernel is, through the runtime: its
  `ComputePipelineState` on the one runtime device the sweep opens for all its kernel rows, and
  one dispatch of one representative threadgroup (the state's thread execution width of threads)
  encoded into a command buffer that is never committed, so the driver is asked for the pipeline
  that dispatch runs on and nothing executes. A message the validation layer logs during a row
  makes that row `INVALID_USAGE`.
  The runtime's typed refusal of a kernel row is `RUNTIME_REFUSED`, and a kernel that writes no
  memory, which the runtime makes no pipeline for, is `NO_EFFECT`; both are counted.
- `--profiles-layer P` (on `corpus-vulkan` and `corpus-pipeline`) runs every context through
  `VK_LAYER_KHRONOS_profiles` restricted to a committed profile, to test a profile on a device that
  exceeds it.

## Authored cases

A case is a JSON manifest that names one AIR (by hash) and every resource, initial byte, function
constant, dispatch or draw, output region and comparison rule. Runners do not infer, seed, resize,
repair or reinterpret anything. Cases live in `corpus/cases/`, Metal and Vulkan observations in
`corpus/observations/`, keyed by the case's semantic ID. The schema and its resource kinds are in
[the crate's README](../crates/metal2vulkan-validation/README.md); they include out-of-bounds
targets for containment checks (`out_of_bounds`), sparse textures (`sparse`), fragment, vertex,
tessellation and tile cases, object and mesh cases (`mesh_draw`),
argument buffers and indirect command buffers.

```sh
cargo run -p metal2vulkan-validation --bin corpus-index
# Read an indexed AIR function and write one manifest for it.
cargo run -p metal2vulkan-validation --bin corpus-case-check -- --manifest /path/to/case.json --install
cargo run -p metal2vulkan-validation --bin corpus-index
cargo run -p metal2vulkan-validation --bin corpus-status
```

- Editing a manifest replaces its `(air_sha256, name)` slot; observations of the old identity are
  removed.
- After a change to the AIR layer, reflection, the descriptor ABI or the case schema, re-check every
  installed case: `corpus-case-check --recheck-all` (needs the private sources). CI re-checks the
  cases over public fixtures.

## Contract 1: emitter stability

`crates/metal2vulkan/src/tests/golden_hashes.rs` pins a hash of the final SPIR-V (or the refusal
class) of every public fixture entry point on every committed profile. A behavior-preserving
change keeps every cell; a change that moves one bumps `SEMANTICS_VERSION` and re-blesses
([CONTRIBUTING.md](../CONTRIBUTING.md#golden-output-hashes-and-semantics_version)). A cell that
goes from a hash to a refusal, or back, is named first. The modules' validity is
`crates/metal2vulkan/src/tests/public_fixtures_engine.rs`'s. Over the private corpus, the translation audit records
outcomes, not bytes.

## Contract 2: semantic correctness

Each case runs first on Metal, then on Vulkan, and the observations are compared.

```sh
cargo run -p metal2vulkan-validation --release --bin corpus-metal -- \
  --case-id CASE --environment-id METAL_ENV --device-type gpu
cargo run -p metal2vulkan-validation --release --bin corpus-vulkan -- \
  --case-id CASE --environment-id VENUE --device-type cpu|gpu
```

- **Metal qualification** (`corpus-metal`) runs the case three times through Metal and records its
  observation for the environment. `--prepare-only` does the CPU side and stops before a device
  opens, to screen cases.
- **The Vulkan candidate** (`corpus-vulkan`, on Linux) translates the
  case through the public API in a killable compile worker, runs it through the runtime, and
  compares the observations with Metal's. Every context runs under the validation layer and
  enables what the runtime enables of the device: no buffer robustness, and the image robustness
  the device states.
- **Through the runtime.** On Linux, without a profile restriction, every kernel case the engine
  maps (buffers, device buffer arrays included, bound textures and samplers, argument buffers of
  buffers, textures and samplers, threadgroup memory, function constants, linked functions and
  visible-function tables, dispatched by threads and observing a buffer, a texture, an
  argument-buffer member or nothing)
  runs through `metal2vulkan-runtime`'s public API instead, as a consumer runs it. Each texture is
  made as the Metal oracle makes it, Shared and written with `replace_region`, at an index the run
  grants. An argument buffer holds each member's `gpuAddress` or `gpuResourceID` at its field, as
  a program writes them, and each member buffer and texture is used for reading and writing
  (`use_resource`). A 32-bit float depth texture, which the runtime takes no upload of, is filled
  by a draw of the owned `depth_fill` pair, one pass per level and slice, as a guest fills one; a
  case that gives a depth image a depth outside `[0, 1]`, which a draw clamps, carries
  `depth_outside_unit_range`, the runtime's limit on every device, and runs on Metal alone. An
  out-of-bounds case's facts are read before the state is made, from each variant the translator
  lowers of the kernel on the runtime device's own translator (`Device::translator`, under
  `LoweringInputs::kernel_variant`); variants that contain a target differently refuse the case,
  `not_supported{uncontained:variant ...}` naming the one that differs. The facts are the identity
  domains': a buffer reached through a pointer loaded from an argument buffer is
  the address the pointer holds, which nothing checks (the runtime's README states it), so such a
  case is refused as `not_supported{uncontained:unchecked loaded_pointer}`; threadgroup memory,
  whose accesses past it the arena's sink keeps in it but no check bounds as the read rule
  states (docs/API.md, "Threadgroup memory"), is refused the same way as `not_supported{uncontained:unchecked threadgroup}`; and an argument
  buffer's texture array is the descriptor arrays its resource ids' masked indices read
  (`resource-id:shader`), a read past it a texel of a bound texture or zero. Each buffer target,
  and the buffer a texture-buffer target is made over, sits between guards of its declared reach
  in a Shared block of its own, read back after the dispatch. A multisampled texture, which neither Metal nor the runtime uploads, is Private and
  filled by a draw per slice of the owned `sample_fill` pair, its fragment run once per sample
  writing that sample's texel from a buffer, a color one through an unsigned-integer view of its
  texel size so its bits cross unconverted, a depth one under an always-passing depth test that
  writes. A cube array is made as any cube, of its cubes' faces. A bound sparse
  texture carries `sparse_texture`, which the runtime does not make; a texture bound at a slot
  the function samples through a bicubic constexpr sampler, of a format the runtime has no bicubic
  treatment for (`metal2vulkan::metal::format::bicubic_texels_word` is `None`: 8-bit sRGB codes
  among them), carries `bicubic_texels`, which the runtime refuses at the dispatch or draw
  (`Gap::BicubicTexels`), and runs on Metal alone; a bound texture buffer runs
  on both executors (the runtime makes it over its buffer's bytes); a kernel's visible-function
  table runs on both: the run makes it of the state, as the oracle does, each authored entry the
  handle of its linked function, and binds it at its index. A kernel's explicit imageblock runs
  on both executors at the size the case sets (`setImageblockWidth:height:`). A kernel's stage
  inputs of a fixed stride run on both executors under the stage-input descriptor and the
  stage-in region the oracle sets (`executor_contract::stage_inputs`), each input's data its own
  buffer at the slot its location takes. A tile function's implicit imageblock carries
  `kernel_imageblock`, a kernel's acceleration structure or intersection-function table
  `kernel_acceleration_structure`, a stage input of a dynamic stride `dynamic_stage_in_stride`
  (the runtime's compute encoder binds no stride), and a rasterization-rate map, a render pass's
  or one whose data a buffer holds, `rasterization_rate_map`: each the runtime's limit, run on
  Metal alone. The runtime's
  indirect command buffer holds kernel-encoded indexed draws that inherit the pipeline state and
  bind their own buffers; one of compute commands carries `indirect_compute_commands`, one that
  allows other draws `indirect_draw_types`, one whose commands set their own pipeline state or
  inherit the encoder's buffers `indirect_command_inheritance`, a command the host encodes
  `host_encoded_indirect_commands`, and a pipeline state an argument buffer holds, which the
  runtime gives no `gpuResourceID`, `argument_buffer_pipeline_state`: each the runtime's limit,
  run on Metal alone. A command buffer of the runtime's form carries `indirect_indexed_draws`, a
  gap of this executor, which maps no indirect command buffer, so the checker takes no case of
  it. A pixel format the runtime makes no image of on the device, and a sample count it makes no
  texture of (`Limit::TextureSamples`), records `not_enabled`. A vertex or fragment case of any
  sample count draws through the runtime the same way (`engine::runs_render_through_runtime`): its own
  stage's buffers, bound textures and samplers, argument buffers of buffers, textures and samplers
  (made, written and used as a kernel's), function constants and linked functions, its
  generated companion, its vertex buffers, its color targets (Shared 2D
  textures, loaded and stored by the pass), a depth/stencil attachment of one aspect as the oracle
  makes it (a Shared `Depth32Float` filled by a draw of its depths, as a 32-bit float depth texture
  is, or a Shared `Stencil8` written from its bytes, loaded and stored by the pass; in a pass of
  more samples each attachment Private and multisampled, filled as a multisampled texture is, a
  stencil aspect of one value in every sample cleared to it by the pass, and every sample read
  back after the draw by a dispatch of the pair's kernels, unresolved, in the layout
  `executor_contract::multisample` states), the oracle's
  depth-stencil state, cull mode and winding, and one direct or indexed draw of primitives or one
  patch draw of a post-tessellation vertex function with no patch index buffer (its factors a
  Shared buffer bound as the tessellation factor buffer at the oracle's offset and instance
  stride), observing a buffer, a texture, an argument-buffer member, a color target, the
  attachment's aspect or nothing, its out-of-bounds targets, if any, attribute buffers. Their facts are read
  before the state is made, from the translator's compile of the state's descriptor on the
  runtime device's own translator: the runtime's floor enables no buffer robustness, so a
  fixed-function vertex fetch past its buffer is checked nowhere and the case is refused as
  `not_supported{uncontained:unchecked vertex_input}`. A rasterization-disabled vertex case renders
  into the oracle's 1x1 `R8Unorm` attachment, and a fragment case of no attachment into the
  oracle's pass of none: `renderTargetWidth` and `renderTargetHeight` 1, `defaultRasterSampleCount`
  the case's samples. A depth/stencil attachment of both aspects or an out-of-bounds target other
  than an attribute buffer is refused `not_supported{executor_not_implemented}`: the runtime
  route makes no such draw. A vertex buffer's dynamic stride carries `dynamic_vertex_stride` and a
  fragment function's imageblock `fragment_imageblock`, each the runtime's limit. An indexed
  draw past its index buffer, which the runtime refuses as Metal's validation does
  (`Refusal::IndexBufferOffset`), carries `index_buffer_past_end`, and a depth/stencil attachment
  of both aspects, the oracle's two textures, which the runtime renders into in no one pass yet
  (`Gap::RenderPass` of `DepthStencilViews`), carries `separate_depth_stencil`: each the runtime's
  limit, run on Metal alone. An object or mesh case draws through the runtime the same way
  (`platform::runtime_mesh`): one mesh render pipeline state of the oracle's descriptor
  (`Device::new_mesh_render_pipeline_state`) of its own function, the partners its draw names and
  the generated stages its observation or object launch takes, its own stage's resources bound
  through `set_object_*` or `set_mesh_*`, its color targets (Shared 2D textures of one sample,
  loaded and stored by the pass) or the oracle's 1x1 `R8Unorm` sink without rasterization, and one
  `draw_mesh_threadgroups` or `draw_mesh_threads`. An object or mesh function that declares a
  `[[threadgroup(n)]]` argument carries `mesh_threadgroup_memory`, which the runtime refuses at the
  state's creation (`Gap::RenderPipeline`), and runs on Metal alone. A device without the
  runtime's mesh set (`VK_EXT_mesh_shader` with `taskShader`, `meshShader` and
  `multiDrawIndirect`) refuses the state through the translator
  (`not_supported{device_capability_missing:MeshShading ...}`), and an object or mesh threadgroup
  within Metal's maximum and past the state's on the device (`Limit::MeshThreadgroupThreads`)
  records `not_enabled`. A device without `VK_EXT_shader_stencil_export` draws a fragment
  function's `[[stencil]]` output by bits and refuses a draw whose stencil test compares by a
  function other than `Always` and `Never` on a face, which the output decides as its reference
  (`Gap::Draw` of `StencilOutput`): such a case records `not_enabled` there, naming the extension
  and the face, read from its function's live outputs and its depth-stencil state once the state is
  made (`DrawDepthStencil::stencil_reference_face`). Its device
  worker enables the
  validation layer through the loader's and the layer's variables, and any message the layer logs
  fails the row. The pipeline state's make is held to 500 MiB of peak live allocations and 20 s.
  Its row records the state's precision notes, the runtime's fingerprint and an out-of-bounds
  case's facts, and no SPIR-V, status, subgroup shape, module containment or artifact. The comparison bounds `ReductionOrder` by the
  simdgroup float sums and products the case's AIR calls, the operations the translator's census
  names for that note.
- **The verdict.** A row's output is judged against Metal's one 32-bit little-endian word at a
  time. An equal word matches. A differing word is excused only by a precision note that reaches
  it. What reaches a word is read from the case's AIR: the float lanes the word holds, and the
  operation families whose results feed it (float arithmetic, division, fused multiply-add, `dot`,
  `mix`, minimum and maximum, other functions, packs, textures, group operations, stage inputs,
  `half` operations and conversions to or from `half`, and a store another thread of the kernel
  may make there). A buffer's words are read from the
  stores that write it. A fragment function's render target's words are read from the colour it
  returns for that target: each channel of a texel takes the families of the colour's lane it
  holds, with those of the function's other outputs that decide whether or how the write lands (a
  depth, a sample mask, a stencil reference, a second blend source) and, where a return or a
  discard depends on a branch, every branch condition's. A note of the module whose entry writes
  the output reaches the words its operations feed; a note of any other module reaches every
  word, and so does every note of a word the scan cannot follow (a load of memory the function
  writes, a call outside the intrinsic families, an output the scan does not trace: a render
  target another stage or an imageblock writes, a depth or stencil attachment, a texture). A note
  with a bound (a lane table, the
  reassociation bound, the denormal boundary, two NaNs, a `half` texel's ulp) makes a word within
  it a match; a note with no bound makes it a noted word, unless a note whose documentation keeps
  its difference a mismatch for review reaches the word too, which leaves the word unexcused
  (`UnorderedFetchWithinDraw` beside a `half` conversion's `NativeHalfConversion`, for one; each
  note only recorded answers in the derivation table whether it holds a word so, and
  `DeviceNanEncoding`, whose documentation keeps no difference a mismatch, holds none).
  `DeviceColorConversion` is left out where a kernel's only written texture is its output, of
  32-bit `float` channels: the texture holds each written value as it is. A
  row whose differing words are all within bounds is a `Match`; one with a noted word and no
  unexcused word is a `NotedDifference`, counted in its own `noted_difference` column; a word no
  reaching note excuses makes it a `Mismatch`. A difference of a case the C3 reviewed list holds under an answer gap its structure meets, noted
  or a mismatch, stays a `Mismatch`, its row and batch line naming the gap (`held_open_by`) before
  any gap its words decide, as C3 reads it: the user's decision of
  2026-10-06 keeps answer gaps open until an exact emulation exists. Two gaps are decided by a
  row's words, never listed by case: a mismatch whose every unexcused word is reached by
  `FragmentSimdgroupGrouping`, or every one by `QuadsSplitByClipping`, is held open as
  `helper_thread_words`, and one whose every unexcused word is reached by
  `UnorderedFetchWithinDraw` as `ordered_fetch_within_draw`. None of these notes excuses a word.
  In a case held as `helper_thread_words`, the words differ by four mechanisms, each giving a
  Metal answer, not the reference's:
  - *Apple's partial quads* (`FragmentSimdgroupGrouping`). Under a function that discards, the
    M3 Max shades some quads as partial quads, each run naming the quad's other covered pixels as
    helpers: 3 of the 16 quads of an 8x8 target, 2 to 4 of the 12 of a 7x5 one. lavapipe and the
    Radeon 780M shade each quad whole and name none.
  - *The clip seam* (`QuadsSplitByClipping`), lavapipe only. llvmpipe clips the full-screen
    triangle to the viewport and draws two triangles that meet on the diagonal from (0, H) to
    (W, 0). A quad that diagonal crosses runs once per piece, each run keeping all four lanes, so a
    helper query in either run names the other piece's covered pixels as helpers: on an 8x8 target
    the quad at pixel (6, 0) answers 0xe in one run and 0x1 in the other, where Metal answers 0x0.
    The Radeon 780M does not split this triangle.
  - *Lane order* (`FragmentSimdgroupGrouping`), the Radeon 780M. RADV's 32-lane fragment subgroup
    holds the same 8x4 pixel block as Apple's simdgroup, but orders its quads by 4x4 tile (the
    quads at (0, 0), (2, 0), (0, 2) and (2, 2), then the right-hand tile's) where Apple orders them
    row by row, so a lane index, a shuffle or a scan reaches another pixel.
  - *An 8-lane subgroup* (`FragmentSimdgroupGrouping`), lavapipe on x86. The fragment subgroup
    holds 8 pixels, the pixels of Apple's lanes 0 to 7, so a fill from lanes 8 to 31 reads a lane
    that holds no pixel, an inactive lane whose read Metal leaves undefined.
- **Batches.** `--batch --out OUT` runs every selected case, one process per case, each killed
  whole after `--run-timeout`, resuming from `OUT/done.tsv`; `--batch-report` and
  `--batch-install STORE` read and install the results. A batch starts no GPU run while the
  tripwire exists. The report prints, per case and in total, the words matched exactly, within
  each note's bound and only noted, by note, the unexcused words, and the cases with a differing
  word the scan could not follow. A noted difference is never a match and nothing bounds its
  words, so a change to one shows in no count: `--batch-report --base-out BASE`, with `BASE` an
  earlier batch's out directory of the same venue, adds `noted_change=N` to the `batch-report`
  line, the cases noted now whose run `BASE` did not note or whose output differs from `BASE`'s,
  and a `batch-noted-change` line, with its outcome and output digest on each side and the words
  that differ, for each case noted in either batch whose outcome or output differs.
- **What counts.** An observation is current only for the product, executor and runtime versions
  it was made with: a row records the product fingerprint, the executor ABI and `RUNTIME_VERSION`,
  and a change of any makes it stale until it is rerun. A stored observation, a valid module or a
  manifest alone is not evidence.
- **No-effect declarations and reference gaps.** A case may declare that an output equals its
  authored bytes, and a Metal pipeline creation that fails naming one feature is recorded as a
  reference gap rather than a pass.
- **What it cost.** Every row records what its case cost in time: how many executions the figure
  covers, what they took in all, and the least one of them took, in microseconds. A Metal row's
  figure is its three executions, a candidate row's its one run on the device, and a refusal's the
  attempt it refused on, each read by the clock the pipeline-creation ceiling is checked against.
  The store refuses a row or a refusal that records none, so the figure is there for every case
  either side runs, whether it produced output or a typed refusal. It is not semantics: no verdict,
  digest, fingerprint or census key reads it, two rows that differ only in their figures are one
  row, and a row recorded before the figure existed carries none.

### Venues

`cutover/c3-venues.json` lists the venues the cases must pass on: each is one translation key under
one driver, with its environment ID, committed profile and devices. Today: lavapipe on arm64 and
x86 (the public cases), and the AMD Radeon 780M under RADV, Intel's Raptor Lake Xe graphics under
ANV, and the NVIDIA GeForce RTX 5080 Laptop GPU (every Metal-qualified case).
`cutover/c3-references.json` names the Metal environment that is the reference (the Apple M3 Max),
with its declared identity; each case is judged against its row.

`corpus-status --c3` judges every venue's slot of every case: `match`, `reviewed`,
`device_gap`, `out_of_scope_ray_tracing`, `reference_gap`, `mismatch`, `refused`, `stale` or
`missing`; a noted difference reads `mismatch` there, since C3 asks for a match. A row recorded
on a device or driver its venue does not allow is rejected. A change that moves a venue's profile
fingerprint without changing any artifact is handled by rekeying its records
(`corpus-status --venue-keys`, then `--rekey-venues`); a change that moves artifacts needs a
re-record on that venue.

### Command replay

- `command-replay play` plays a replay stream ([REPLAY-STREAM.md](REPLAY-STREAM.md)) on a Vulkan
  device through the runtime and writes its report: the runtime's counters for each group of
  command buffers it waited for, each frame and the whole play, the census of written words that
  look like addresses (they play as recorded, but those in a buffer's range the stream noted
  escaped, which move with it) and the address arguments it moved,
  and a SHA-256 of each checked buffer or texture against the recorded one. `command-replay dump`
  prints a stream's calls.

## The product bug loop

1. Say whether the SPIR-V should change, and name the structural feature.
2. Reproduce with one AIR or an owned synthetic fixture.
3. Add a synthetic regression test where practical.
4. Fix the product, without names or environment gates.
5. Run the gate's format, clippy and the narrow tests.
6. Check the golden drift: only the intended cells move.
7. Where cases cover the change, rerun them on Metal (only if the Metal side changed) and on the
   affected venues.

## What stays private

The published crates exclude validation, docs, scripts and every capture. Committed validation
data is owned synthetic fixtures, authored manifests and hash-identified observations. Never commit
`corpus/local/`, the index, metallibs, AIR, SPIR-V dumps, third-party shader bodies, or anything
derived from a consumer's guest shaders.
