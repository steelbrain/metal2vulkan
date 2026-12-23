//! The runtime's compute harness: one set of Metal compute workloads run through the runtime's
//! Metal-shaped API on one GPU, with no guest. Each workload's result is checked against a CPU
//! reference before any time is reported. It is not a measure against native Metal.
//!
//! The traits below are the Metal compute subset the workloads call, one method per Metal call,
//! with the blit encoder's copies and fill and a render encoder's draws of triangles.
//! The runtime implements them in [`rt`]. A workload the runtime answers with a typed refusal (a
//! known gap or a device limit, [`Refused`]) is reported by name as refused, not as a failure.
//!
//! A workload is a [`plan::Plan`]: its buffers and their starting contents, the dispatches of one
//! run and how many go in each command buffer, the contents its buffers must hold after the first
//! run, and the buffers runtimes compare. Most workloads put a run in one command buffer; `frame`
//! and `frame_5cb` are frames of one and of five command buffers of four small dispatches each,
//! the `burst_` workloads bursts of 160 and 2,000, and `long_4cb` four long command buffers.
//! `constant_managed` reads a `Managed` table of constants whose first 256 bytes the CPU writes
//! again before each run (`plan::BufferPlan::modified`), and `constant_private` the same reads
//! from a `Private` table, its reference. `draw_full` and `draw_2000` are draws of the render
//! library's `colored_vertex` and `colored_fragment` (`plan::Grid::Draw`) in one pass: 64 that
//! each cover a 512 by 512 target, and 2,000 that each cover a 16 by 16 one; `draw_full_4x` is
//! `draw_full` into a target of 4 samples, which the pass resolves as it ends; `draw_full_rt` is
//! `draw_full` into a target of `RenderTarget` usage alone, whose texels nothing checks;
//! `bind_2000` is `draw_2000` with a vertex buffer and a fragment texture set before each draw,
//! each alternating between two objects. `pass_chain` is 64 passes, each drawing over the whole of
//! a 512 by 512 target and reading the target of the pass before.
//! The `texel_buffer_` workloads write an `R8Unorm` or a
//! `B5G6R5Unorm` texture buffer of 2^24 texels, one a thread (`texel_buffer_r8_write`,
//! `texel_buffer_b5g6r5_write`), or read one of `R8Unorm`, `R16Unorm`, `RGBA16Unorm`,
//! `BGRA8Unorm` or `B5G6R5Unorm`, 16 texels a thread (`texel_buffer_r8_read` and its kin), each a
//! view of a `Private` buffer of the plan (`plan::TextureSource::Buffer`);
//! `texel_buffer_handle_r8_read` is `texel_buffer_r8_read` through an argument buffer
//! (`plan::Binding::TextureHandle`), `texel_buffer_heap_r8_read` that with the heap declared in
//! place of the texture, and `texel_buffer_heap_r8_512` its kernel in 512 dispatches of 256
//! threads. `long2_stream` and `long_stream` read 64 MiB of 16- and 8-byte leaves of 64-bit integer
//! lanes, add a constant to each lane and write the sums; `long2_float_stream` writes each 16-byte
//! sum's words as four floats. `rw_in_place` reads and writes a 2048 by 2048 `RGBA16Float` texture of the read-write
//! access in place, and `rw_tile_blur` filters one such texture into another through a
//! threadgroup tile: each kernel reads and writes one class of texture. `rw_fragment` is one draw
//! of a fullscreen triangle whose fragment function reads and writes such a texture in place.
//! Every command buffer of a workload's runs carries a scheduled handler and a completed handler,
//! as the consumer's command buffers do, so the times hold what the runtime does to run them.
//! A [`run::Session`] makes its objects, checks the first run, then times the rest. The authored
//! workloads ([`authored`]) are MSL kernels committed as public fixtures
//! (`crates/metal2vulkan-validation/fixtures/public/harness/workloads.metal`, compiled by
//! `scripts/regen-air-fixtures --dir harness`), each with a CPU reference; their library is the
//! fixture's LLVM text, assembled by `llvm-as` from `PATH`, which also holds the harness's own
//! copy kernel. Described workloads ([`description`]) are kernels of metallibs in a directory,
//! named by a description file; both are the command's arguments, and nothing in the repository
//! names them. They have no CPU reference: each runtime's outputs must match the first
//! runtime's. The creation workloads ([`authored::CREATES`]) run with the authored ones: `Shared`
//! buffers of 4 KiB, 1 MiB and 64 MiB, each made and released in turn over the range the last
//! one left ([`run::Session::create`]), each checked to start zero; `Private` buffers of 16 MiB,
//! each with its first use, one command buffer that reads its ends, timed through to completion
//! (`create_private_16MiB`: the runtime's zeroing of the buffer lands in that time, wherever it
//! does it); and compute pipeline states of
//! one content (`create_state`), the first of a content the device has not seen timed apart
//! with one dispatch of it through to completion, one threadgroup of
//! [`authored::FIRST_THREADGROUP`] (`first`: a runtime may compile its pipeline in the creation
//! or at the first dispatch, and the sum holds both; the row also shows the creation alone, and
//! another content's first dispatched as one thread), then 1,000 of a content it has, each made
//! and released in turn; and render pipeline
//! states of one content the same way, the first's creation alone (`create_render_state`: a
//! vertex and a fragment function of the public fixture `examples/runtime_examples.ll`, into one
//! `BGRA8Unorm` attachment). Each row's first is a fresh object's on a device that has gone that
//! way once: a warm-up of the row's kind comes first, made and used as the first is and kept
//! until the first is done (a buffer of the same length, a state of another kernel or fragment
//! function), timed as the row's `device_first` ([`run::CreateReport::device_first_us`]).
//! `create_state` records two parts of its warm-up's time and one of its first's, each a key of
//! its own: the warm-up's creation call alone (`device_first_call`, beside the first's
//! `first_call`), and for the warm-up and the first, the time from just before the dispatch's
//! `commit` to its `GPUStartTime` (`device_first_commit_to_gpu_start`,
//! `first_commit_to_gpu_start`), both read on the runtime's host clock
//! ([`ComputeDevice::host_time`]), on which the runtime places its GPU timestamps by its
//! calibration of the GPU's clock against the host's. A commit to GPU start below 0, a GPU start
//! the clocks placed before the commit, is shown on the row's line and recorded as nothing.
//!
//! ```sh
//! cargo run --release -p metal2vulkan-harness -- --runtime new[,new...] [--runs 200] \
//!     [--warmup 5] [--no-settle] [--only NAME,NAME...] [--skip NAME,NAME...] [--size NAME=N]... \
//!     [--store DIRECTORY] [--workloads DIRECTORY --description FILE]
//! ```
//!
//! Each runtime's device keeps its pipelines in a store of its own, under `--store`'s directory
//! (a second run on it is warm) or under one made for the run in the OS temp directory and
//! removed after it (every run cold), so the runtimes' first uses and pipeline creations compare
//! like for like; each runtime's line and its `create_state` row say whether the store was fresh.
//!
//! After a workload's first run, two of its runs are in flight: each run is committed while the
//! GPU runs the one before it, so the GPU does not idle between runs, and a run is waited for
//! once, at its last command buffer, as a program waits for a burst it committed. Before the timed
//! runs, the command warms the workload up: at least `--warmup` runs and half a second, then
//! until the medians of its last two windows of 10 runs are within 3% of each other, for at most
//! five seconds, so that an integrated GPU's clock has risen before it is timed. `--no-settle`
//! runs `--warmup` runs alone, for a run that counts rather than times (its pipelines).
//!
//! The command prints, before a plan workload's rows, a line naming each of its buffers' storage
//! mode and length and each of its textures' storage mode, in its plan's order
//! (`burst_160_shared storage: buffer 0 private 1024 bytes, buffer 1 shared 16 bytes`): on a
//! discrete device a kernel's reads of a `Shared` buffer cross the bus. Then, per workload and
//! runtime: the warm-up's runs (marked `~` where the time did not settle), the GPU time of a run
//! (from its first command buffer's `GPUStartTime` to its last's `GPUEndTime`) at the 10th, 50th
//! and
//! 90th percentiles of the timed runs, the encoding thread's wall time per dispatch from the
//! command buffer's creation through `commit`'s return, and the process's CPU time per dispatch
//! from there to the return of the wait for the run before (unix only), each the median of the
//! timed runs; where the workload asks for it ([`plan::Plan::commit_to_complete`]), the time of
//! each timed command buffer from just before its `commit` until its completed handler ran, and
//! its lateness, from its `GPUEndTime` to its completed handler's start on the runtime's host
//! clock (a command buffer reported complete only with a later one is late by the time between
//! their ends), each at the 50th and 99th percentiles of all of them, and, for a run of several
//! command buffers, on lines of their own at those percentiles by the command buffer's place in
//! its run; the runtime's
//! gauges after the 100th and 200th timed runs; and, on a line of its own, its matrix time
//! ([`run::matrix_time`]) and the host wall time a run adds at the 50th percentile. Per creation
//! workload and runtime it prints the warm-up, the wall time of `newBufferWithLength:options:` at
//! the same percentiles, and the gauges; and, for a creation workload as for a plan's, where the
//! kernel offers the counter, the user-space instructions of a timed run. Beside each row it prints lines for the matrix's runner
//! (docs/VALIDATION.md, "The matrix"):
//!
//! ```text
//! M2V-MATRIX time harness-<runtime>/<workload> <steady us>
//! M2V-MATRIX time harness-p50-<runtime>/<workload> <its median run's us>
//! M2V-MATRIX time harness-gpu-<runtime>/<workload> <GPU us at the 50th percentile>
//! M2V-MATRIX gauge harness-<runtime>/<workload>/<gauge>@100 <value>
//! M2V-MATRIX gauge harness-<runtime>/<workload>/<gauge>@200 <value>
//! ```
//!
//! where a plan workload's time is what a program waits on, timed on the host
//! ([`run::matrix_time`]): the steady time ([`run::steady`]: the lowest mean of the timed runs'
//! consecutive windows of 10, with at least 5 timed runs) of its frames' throughput where its runs
//! are frames ([`plan::Plan::frames`]: `frame` and `frame_5cb`), two runs in flight, from one
//! run's last completed handler to the next's; else of each run's last command buffer's
//! commit-to-complete time where the workload times its command buffers'
//! ([`plan::Plan::commit_to_complete`]), the lateness of the others a column that decides nothing, else
//! of the host wall time each run adds. A frames workload prints one more row: its latency from
//! idle, `<workload>_from_idle` ([`run::FROM_IDLE`]), the steady time of as many runs again, one
//! in flight, each from just before its first `commit` to its last completed handler. The GPU time (the table's `steady` column, and the
//! `harness-gpu-` record: a run's GPU time at the 50th percentile, on the matrix time's scale,
//! for a plan workload whose runs wrote one) is a diagnostic and decides no row. A creation workload's time is the steady time of its creation
//! calls. Beside each steady time, a latency from idle's and a creation workload's included, the
//! `harness-p50-` record is the median of the same runs ([`run::median`]), on the same scale,
//! which decides no row either: one well above the steady time says the runs took two levels.
//! A workload the device sizes ([`plan::Scaled`]) prints the size it ran at on a line of its own
//! and as its `M2V-MATRIX size harness-<runtime>/<workload> <size>` record, and its matrix
//! time is that time scaled to its base size, so its row keeps one scale whatever size it ran at.
//! The first runtime that runs it sizes it, and the others in the process run it at that size;
//! `--size NAME=N` gives the size instead, timing no base, so a runtime timed in another process
//! runs the same work (the matrix passes the first runtime's sizes to the later runs). After
//! the plan
//! workloads, per runtime and set (`authored` or `described`), it prints how many `VkPipeline`s
//! they created and how many workloads it refused, and where the runtime counts them, its
//! first-use waits ([`Waits`]): the count, and their total and longest time in microseconds.
//! Each plan workload also prints the runtime's own counts of its work ([`Device::counts`]) over
//! one run after the timed ones, run alone; the table shows that run's submissions
//! ([`Device::submissions`]), and a line of its own the submissions and submit infos
//! ([`Device::submit_infos`]) a timed run made with two in flight, which timing decides, so they
//! are no matrix metric:
//!
//! ```text
//! M2V-MATRIX metric harness-<runtime>/<set>/pipelines_created <n>
//! M2V-MATRIX metric harness-<runtime>/<set>/refused <n>
//! M2V-MATRIX metric harness-<runtime>/<set>/first_use_waits <n>
//! M2V-MATRIX time harness-<runtime>/<set>/first_use_wait_total <us>
//! M2V-MATRIX time harness-<runtime>/<set>/first_use_wait_longest <us>
//! M2V-MATRIX metric harness-<runtime>/<workload>/<count>_per_run <n>
//! ```
//!
//! and once every workload has run, the runtime's totals over the device's life
//! ([`Device::totals`]), `M2V-MATRIX metric harness-<runtime>/device/<total> <n>`, and where the
//! runtime's gauges outlive its device,
//! `M2V-MATRIX gauge harness-<runtime>/device/<gauge>@drop <value>` read after the device dropped.
//! A workload that fails prints `M2V-FAILED harness-<runtime>/<workload>` beside its `FAILED`
//! line, for the runtime it failed on ([`Failed`]), or for each runtime where it names none.
//!
//! The rows of a runtime's own ([`authored::OWN_ROWS`]) run last, after the creation workloads:
//! calls with no Metal counterpart that measure what a runtime does beside a program's Metal
//! calls ([`authored::OwnRow`]), each on a device of its own on the session's GPU, each checked
//! before it reports ([`Device::own_row`]). A runtime without the row prints `not compared` on its
//! line. A row prints its lines under its name, its times as
//! `M2V-MATRIX time harness-<runtime>/<row>/<what> <us>` and its counts as
//! `M2V-MATRIX metric harness-<runtime>/<row>/<what> <n>`; one whose check failed prints
//! `M2V-FAILED harness-<runtime>/<row>`, which fails the matrix's leg. `idle_frees` and
//! `idle_frees_under_commits` hold the idle rule's bounds as their check, absolute: with no
//! commits, the first free is to begin within 25 ms past the quiet second after the last take,
//! none before it, every free the quiet second's, and the Shared reserve, which a small block held
//! keeps, is to stay; with a commit every 2 ms, each free is to begin
//! from the 1,023rd to the 1,036th commit after its allocation was read idle, every free passed
//! over. They record no time; their counts are their frees (`frees`), those passed over
//! (`passed_over_frees`) and those of the quiet second (`quiet_frees`), which the matrix holds
//! equal to the base's. `slow_reuse` takes long Private lengths again each 300 ms frame, then each
//! frame with a command buffer in flight for 1.2 s, and records no time; its counts are the long
//! Private allocations made (`makes`), the idle allocations freed (`frees`) and the Private
//! allocations made again within a second of a free (`remade`), which the matrix holds at 3, 0
//! and 0 on every card. `returns_to_fixed` releases at once the textures and Private blocks of the
//! runtime's own test of an idle device's return to no Private memory, and holds as its check that
//! the device comes back within a minute, a guard against a device that never comes back and no
//! bound on how soon; it records how soon (`took`), and the Private allocations' bytes before the release,
//! once the block-maker thread made the class's reserve (`most_bytes`). The matrix holds
//! `most_bytes` to at most 535,625,728 bytes on every card and to within one 16 MiB unit of the
//! card's base either way; `took` is recorded and judged by nothing.
//! `export_submit_cost` records a submission's median time with no export and with 64 live
//! (`none` and `exports_64`), which the matrix judges as it judges a time of one runtime: as a
//! cross-GPU outlier against the leg's base. `releases_under_work` holds its check alone, and
//! records no time: what textures released while three command buffers keep the GPU running
//! leave waiting, read with that work in flight, is to stay flat from its 100th iteration to its
//! 200th. `two_queues` records one queue's commit-to-completed times beside another queue's
//! backlog (`b_p50`, `b_p90`, `b_max`), that backlog's GPU run (`a_run`) and its GPU time a command
//! buffer (`a_per_cb`), and, with each of the backlog's signalling at its tail and a waiter on the
//! other queue committed right after it, how long after the signaller's GPU end the waiter starts
//! (`wait_p50`, `wait_p90`) and the backlog's GPU time a command buffer then (`wait_a_per_cb`),
//! judged as `export_submit_cost`'s are. Each part also records the backlog's gaps, the GPU idle
//! between two of its command buffers less the other queue's runs within it, split by the GPU
//! times recorded, not by the order of the commits: a gap with no run of the other queue's in it
//! (`a_gap_no_b_p50`, `a_gap_no_b_p90`; `wait_a_gap_no_b_p50`, `wait_a_gap_no_b_p90`), judged as
//! the times above, and a gap that one of the other queue's runs falls in, at least in part
//! (`a_gap_with_b_p50`, `a_gap_with_b_p90`; `wait_a_gap_with_b_p50`, `wait_a_gap_with_b_p90`),
//! with each kind's count (`a_gap_no_b_count`, `a_gap_with_b_count`, `wait_a_gap_no_b_count`,
//! `wait_a_gap_with_b_count`). A kind with no gap in a part records its count, 0, and no
//! percentile. A gap whose recorded times cross, the backlog's next start placed before its last
//! end where the runtime's pairing of the GPU's clock with the host's moved or was read again
//! between the two placements, is in neither kind: each part counts such gaps apart
//! (`a_gap_crossed_count`, `wait_a_gap_crossed_count`), and a gap's idle counts each moment under
//! the other queue's runs once, so no gap time is negative. The matrix records the gaps with a run
//! of the other queue's and the counts, and judges them by nothing. The row's check is that every
//! command buffer completes, each waiter after its signaller.
//! `churn_all_day` and `churn_rest` make and release every object kind of their group together
//! in each iteration, 1,200 or more, and record no time: they print the device's gauges, read
//! once it settled and went quiet, its idle memory freed but what the quiet keeps while it holds a
//! block (a class's reserve, the first staging region) and no free in flight, after the 100th
//! and the 200th iterations, with what it holds then by state; once it settled with no quiet wait at two busy
//! reads, the first after the first iteration past 1,280 of the device's events since the quiet
//! read after the 200th (its 1,024 idle events and a margin of 256), the second as many
//! iterations past the first or after the 1,200th, the later; and after their device dropped, as
//! `M2V-MATRIX gauge harness-<runtime>/<row>/<gauge>@100`, `@200`, `@busy1`, `@busy2` and
//! `@drop`, which the matrix judges as it judges every gauge: still from `@100` to `@200` and
//! from `@busy1` to `@busy2`, and 0 at `@drop`. The busy reads leave out the memory pool's
//! allocations (`blocks`), which an idle one's free moves at a time no read fixes, and which,
//! read with no wait, count memory given back and waiting for the block-maker thread; the rows
//! print, as no record, the most of them after each iteration over each half of the span between
//! and what made it up. Their gauges are the harness's and those its workloads' records leave
//! out: the pool's allocations in use (`allocations_in_use`), the parameter ring's blocks
//! (`ring_blocks`), imports, exports, surface imports and
//! buffers, plane stand-ins, shadows, stage entries, resolve images, textures copied over,
//! occlusion pools and indirect command buffers; the bytes of the preprocess regions executions
//! of indirect command buffers hold, 0 once their command buffers completed; and what the device
//! holds back for later: memory given back and not yet freed (`unfreed_bytes`, which a read
//! waits to see 0, the row failing where it does not within the wait), command buffers committed and not yet scheduled
//! (`unsubmitted_command_buffers`), the releases behind such a one
//! (`releases_behind_unsubmitted`), and released textures over a Managed buffer whose images wait
//! for their copy back (`managed_overs_released`).

use std::ptr::NonNull;

pub mod authored;
mod clocks;
pub mod description;
pub mod plan;
pub mod rt;
pub mod run;

#[cfg(test)]
mod tests;

/// A harness error: a runtime's own, boxed, or the harness's words.
pub type Error = Box<dyn std::error::Error>;

/// A runtime's typed refusal of a workload: a known gap or one of the device's limits, which the
/// runtime answers instead of running it. The command reports the workload by name as refused,
/// apart from its failures.
#[derive(Debug)]
pub struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// A workload's failure on one runtime, other than a refusal: the runtime's name and why.
#[derive(Debug)]
pub struct Failed {
    /// The runtime's name (`new`).
    pub runtime: String,
    /// Why it failed.
    pub why: Error,
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.runtime, self.why)
    }
}

impl std::error::Error for Failed {}

/// A runtime's first-use waits so far: encoding calls that waited while the `VkPipeline` they
/// needed was made ([`Device::first_use_waits`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Waits {
    /// How many.
    pub count: u64,
    /// Their total time, in nanoseconds.
    pub nanos: u64,
    /// The longest since the device was made, in nanoseconds.
    pub longest_nanos: u64,
}

/// A harness result.
pub type Result<T> = std::result::Result<T, Error>;

/// An `MTLSize`: width, height and depth.
pub type Size = [u64; 3];

/// The storage mode of a buffer the workloads make (`MTLStorageMode`); the CPU cache mode and
/// hazard tracking are Metal's defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// `MTLStorageModeShared`: the CPU reads and writes it through `contents`.
    Shared,
    /// `MTLStorageModePrivate`: the GPU's alone.
    Private,
    /// `MTLStorageModeManaged`: the CPU writes it through `contents` and calls
    /// `didModifyRange:`, which brings the GPU's copy up to date. On the runtime it is
    /// `Device::new_managed_buffer`, whose device copy, where it keeps one, the harness places in
    /// a `Private` block (`rt`).
    Managed,
}

/// A library's code.
#[derive(Clone, Copy, Debug)]
pub enum Code<'a> {
    /// A metallib, as `newLibraryWithData:error:` takes it.
    Metallib(&'a [u8]),
    /// AIR bitcode, which Metal takes in no call: the translator's library of it.
    Air(&'a [u8]),
}

/// `MTLDevice`: the device a runtime opened, and its buffers.
pub trait Device: Sized {
    /// `MTLBuffer`.
    type Buffer: Buffer;

    /// `name`.
    fn name(&self) -> String;

    /// `newBufferWithLength:options:` of `storage`.
    fn new_buffer(&self, length: u64, storage: Storage) -> Result<Self::Buffer>;

    /// The runtime's live gauges by name: how many of each thing it holds now. No Metal
    /// counterpart.
    fn gauges(&self) -> Vec<(&'static str, u64)>;

    /// What reads the gauges once the device is dropped, where they outlive it; `None` where
    /// they end with it. No Metal counterpart.
    fn gauges_after_drop(&self) -> Option<GaugeReader>;

    /// The runtime's counts over the device's whole life so far, by name, that the matrix holds
    /// at 0: what went wrong without failing a call. Empty where it keeps none. No Metal
    /// counterpart.
    fn totals(&self) -> Vec<(&'static str, u64)>;

    /// The OS ids of the threads the runtime started for the device and runs now, by its own
    /// account; empty where it gives none. The harness counts these and its own thread as the
    /// runtime's work, apart from the threads a driver starts for itself. No Metal counterpart.
    fn threads(&self) -> Vec<u64>;

    /// How many `VkPipeline`s the runtime has created on the device so far, by its own count. No
    /// Metal counterpart.
    fn pipelines_created(&self) -> u64;

    /// The runtime's own counts of its work on the device so far, by name: those it keeps one
    /// total of among encoders, barriers and bytes copied, which a run's commands alone decide.
    /// No Metal counterpart.
    fn counts(&self) -> Vec<(&'static str, u64)>;

    /// The runtime's `vkQueueSubmit` calls on the device so far. A run's share depends on how
    /// many of its command buffers the runtime found ready together, which timing decides. No
    /// Metal counterpart.
    fn submissions(&self) -> u64;

    /// The submit infos (`VkSubmitInfo2`s) those calls passed so far; `None` where the runtime
    /// does not count them. No Metal counterpart.
    fn submit_infos(&self) -> Option<u64>;

    /// The runtime's first-use waits so far; `None` where it does not count them. No Metal
    /// counterpart.
    fn first_use_waits(&self) -> Option<Waits>;

    /// The runtime's memory allocations on the caller's threads so far, inside its calls after
    /// the device was made, as a count, their time and the longest; `None` where it does not
    /// count them. No Metal counterpart.
    fn allocations(&self) -> Option<Waits>;

    /// `row`, a row of the runtime's own ([`authored::OwnRow`]), on a device of its own on this
    /// device's GPU: what it measured, an error where what it measured failed its check, or
    /// `None` where the runtime has no such row. No Metal counterpart.
    fn own_row(&self, row: authored::OwnRow) -> Option<Result<run::OwnReport>>;
}

/// A reader of a runtime's gauges that outlives its device ([`Device::gauges_after_drop`]).
pub type GaugeReader = Box<dyn Fn() -> Vec<(&'static str, u64)>>;

/// The compute calls of `MTLDevice`: its libraries, pipelines and queues, and the types of the
/// objects they make.
pub trait ComputeDevice: Device {
    /// `MTLLibrary`.
    type Library: Library<Self>;
    /// `MTLFunction`.
    type Function;
    /// `MTLComputePipelineState`.
    type ComputePipelineState;
    /// `MTLCommandQueue`.
    type CommandQueue: CommandQueue<Self>;
    /// `MTLCommandBuffer`.
    type CommandBuffer: CommandBuffer<Self>;
    /// `MTLComputeCommandEncoder`.
    type ComputeCommandEncoder: ComputeCommandEncoder<Self>;
    /// `MTLBlitCommandEncoder`.
    type BlitCommandEncoder: BlitCommandEncoder<Self>;
    /// `MTLTexture`.
    type Texture: Texture;
    /// `MTLSamplerState`.
    type SamplerState;
    /// `MTLRenderPipelineState`.
    type RenderPipelineState;
    /// `MTLRenderCommandEncoder`.
    type RenderCommandEncoder: RenderCommandEncoder<Self>;

    /// `newLibraryWithData:error:` of a metallib; of AIR bitcode, the translator's library.
    fn new_library(&self, code: Code<'_>) -> Result<Self::Library>;

    /// `newComputePipelineStateWithFunction:error:`.
    fn new_compute_pipeline_state(
        &self,
        function: &Self::Function,
        private: &[Self::Function],
    ) -> Result<Self::ComputePipelineState>;

    /// `newRenderPipelineStateWithDescriptor:error:` of `vertex` and `fragment`, drawing into one
    /// colour attachment of `color` at `samples` samples (`rasterSampleCount`), with Metal's
    /// defaults otherwise.
    fn new_render_pipeline_state(
        &self,
        vertex: &Self::Function,
        fragment: &Self::Function,
        color: metal2vulkan::metal::PixelFormat,
        samples: u32,
    ) -> Result<Self::RenderPipelineState>;

    /// `newCommandQueue`.
    fn new_command_queue(&self) -> Result<Self::CommandQueue>;

    /// `texture`'s texture, made as its [`TextureSource`](plan::TextureSource) says; a runtime
    /// that makes no such texture refuses it ([`Refused`]).
    fn new_texture(&self, texture: &plan::TexturePlan) -> Result<Self::Texture>;

    /// `newTextureWithDescriptor:offset:bytesPerRow:` of `buffer` at offset 0, rows of `texture`'s
    /// width's bytes: `texture`'s texture buffer
    /// ([`TextureSource::Buffer`](plan::TextureSource::Buffer)).
    fn new_texture_buffer(
        &self,
        buffer: &Self::Buffer,
        texture: &plan::TexturePlan,
    ) -> Result<Self::Texture>;

    /// `newTextureViewWithPixelFormat:textureType:levels:slices:` of `parent`: `texture`'s pixel
    /// format and type, its one level and `slices` (its [`TextureSource::View`](plan::TextureSource::View)).
    fn new_texture_view(
        &self,
        parent: &Self::Texture,
        texture: &plan::TexturePlan,
        slices: std::ops::Range<u32>,
    ) -> Result<Self::Texture>;

    /// `newSamplerStateWithDescriptor:` of `sampler`.
    fn new_sampler_state(&self, sampler: plan::SamplerPlan) -> Result<Self::SamplerState>;

    /// The host clock that its command buffers' [`CommandBuffer::gpu_start_time`] and
    /// [`CommandBuffer::gpu_end_time`] count, read now, in seconds, so that a time the harness
    /// reads on the CPU and a command buffer's GPU times compare. No Metal call: a Metal program
    /// reads the host time the same times count.
    fn host_time(&self) -> f64;
}

/// `MTLTexture`.
pub trait Texture {
    /// `replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:` of all of level 0
    /// of `slice`, `width` by `height` texels, rows `bytes_per_row` apart in `bytes`.
    fn replace_region(
        &self,
        slice: u32,
        size: [u32; 2],
        bytes: &[u8],
        bytes_per_row: u64,
    ) -> Result<()>;
}

/// `MTLBuffer`.
pub trait Buffer {
    /// `contents`: the CPU address of the buffer's bytes; `None` for `Private` storage.
    fn contents(&self) -> Option<NonNull<u8>>;

    /// `didModifyRange:` of the `length` bytes at `offset`: the CPU wrote them. Nothing for
    /// storage other than `Managed`.
    fn did_modify_range(&self, offset: u64, length: u64) -> Result<()>;
}

/// `MTLLibrary`.
pub trait Library<D: ComputeDevice> {
    /// `newFunctionWithName:`, or with `constants` `newFunctionWithName:constantValues:error:`.
    fn new_function(&self, name: &str, constants: &[plan::Constant]) -> Result<D::Function>;
}

/// `MTLCommandQueue`.
pub trait CommandQueue<D: ComputeDevice> {
    /// `commandBuffer`.
    fn command_buffer(&self) -> Result<D::CommandBuffer>;
}

/// `MTLCommandBuffer`.
pub trait CommandBuffer<D: ComputeDevice> {
    /// `computeCommandEncoder`: a serial compute encoder.
    fn compute_command_encoder(&self) -> Result<D::ComputeCommandEncoder>;

    /// `blitCommandEncoder`.
    fn blit_command_encoder(&self) -> Result<D::BlitCommandEncoder>;

    /// `renderCommandEncoderWithDescriptor:` of one colour attachment: level 0 of `target`,
    /// cleared to zero as the pass starts and stored as it ends, or resolved into level 0 of
    /// `resolve` where given (`MTLStoreActionMultisampleResolve`).
    fn render_command_encoder(
        &self,
        target: &D::Texture,
        resolve: Option<&D::Texture>,
    ) -> Result<D::RenderCommandEncoder>;

    /// `commit`.
    fn commit(&self) -> Result<()>;

    /// `waitUntilCompleted`; an error unless the command buffer's `status` is then
    /// `MTLCommandBufferStatusCompleted`.
    fn wait_until_completed(&self) -> Result<()>;

    /// `GPUStartTime`, in seconds.
    fn gpu_start_time(&self) -> Result<f64>;

    /// `GPUEndTime`, in seconds.
    fn gpu_end_time(&self) -> Result<f64>;

    /// `addCompletedHandler:`, with a handler given how late it runs: from the command buffer's
    /// `GPUEndTime` to the handler's start, both on the runtime's host clock, in microseconds.
    fn add_completed_handler(&self, handler: Box<dyn FnOnce(f64) + Send>) -> Result<()>;

    /// `addScheduledHandler:`.
    fn add_scheduled_handler(&self, handler: Box<dyn FnOnce() + Send>) -> Result<()>;
}

/// `MTLBlitCommandEncoder`.
pub trait BlitCommandEncoder<D: ComputeDevice> {
    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:`
    /// `destinationSlice:destinationLevel:destinationOrigin:` of `copy`, from `source` to
    /// `destination`, the textures it names.
    fn copy_from_texture(
        &mut self,
        copy: &plan::TextureCopy,
        source: &D::Texture,
        destination: &D::Texture,
    ) -> Result<()>;

    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:`
    /// `toTexture:destinationSlice:destinationLevel:destinationOrigin:` of `copy`, from `buffer`
    /// into `texture`, the two it names.
    fn copy_from_buffer(
        &mut self,
        copy: &plan::BufferCopy,
        buffer: &D::Buffer,
        texture: &D::Texture,
    ) -> Result<()>;

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:`
    /// `destinationOffset:destinationBytesPerRow:destinationBytesPerImage:` of `copy`, from
    /// `texture` into `buffer`, the two it names.
    fn copy_from_texture_to_buffer(
        &mut self,
        copy: &plan::BufferCopy,
        texture: &D::Texture,
        buffer: &D::Buffer,
    ) -> Result<()>;

    /// `fillBuffer:range:value:`.
    fn fill_buffer(
        &mut self,
        buffer: &D::Buffer,
        range: std::ops::Range<u64>,
        value: u8,
    ) -> Result<()>;

    /// `synchronizeResource:` of a buffer.
    fn synchronize_resource(&mut self, buffer: &D::Buffer) -> Result<()>;

    /// `endEncoding`.
    fn end_encoding(self) -> Result<()>;
}

/// `MTLRenderCommandEncoder`.
pub trait RenderCommandEncoder<D: ComputeDevice> {
    /// `setRenderPipelineState:`.
    fn set_render_pipeline_state(&mut self, state: &D::RenderPipelineState) -> Result<()>;

    /// `setVertexBuffer:offset:atIndex:`.
    fn set_vertex_buffer(&mut self, buffer: &D::Buffer, offset: u64, index: u32) -> Result<()>;

    /// `setFragmentTexture:atIndex:`.
    fn set_fragment_texture(&mut self, texture: &D::Texture, index: u32) -> Result<()>;

    /// `drawPrimitives:vertexStart:vertexCount:` of triangles.
    fn draw_triangles(&mut self, vertex_start: u32, vertex_count: u32) -> Result<()>;

    /// `endEncoding`.
    fn end_encoding(self) -> Result<()>;
}

/// `MTLComputeCommandEncoder`.
pub trait ComputeCommandEncoder<D: ComputeDevice> {
    /// `setComputePipelineState:`.
    fn set_compute_pipeline_state(&mut self, state: &D::ComputePipelineState) -> Result<()>;

    /// `setBuffer:offset:atIndex:`.
    fn set_buffer(&mut self, buffer: &D::Buffer, offset: u64, index: u32) -> Result<()>;

    /// `setBytes:length:atIndex:`.
    fn set_bytes(&mut self, bytes: &[u8], index: u32) -> Result<()>;

    /// `setTexture:atIndex:`.
    fn set_texture(&mut self, texture: &D::Texture, index: u32) -> Result<()>;

    /// `setBytes:length:atIndex:` of `texture`'s `gpuResourceID` alone, an argument buffer of one
    /// texture, and `useHeap:` of the heap `heap` lies in where it is one, else
    /// `useResource:usage:` of the texture, read.
    fn set_texture_handle(
        &mut self,
        texture: &D::Texture,
        heap: Option<&D::Buffer>,
        index: u32,
    ) -> Result<()>;

    /// `setSamplerState:atIndex:`.
    fn set_sampler_state(&mut self, sampler: &D::SamplerState, index: u32) -> Result<()>;

    /// `setThreadgroupMemoryLength:atIndex:`.
    fn set_threadgroup_memory_length(&mut self, length: u32, index: u32) -> Result<()>;

    /// `dispatchThreadgroups:threadsPerThreadgroup:`.
    fn dispatch_threadgroups(&mut self, groups: Size, threads: Size) -> Result<()>;

    /// `dispatchThreads:threadsPerThreadgroup:`.
    fn dispatch_threads(&mut self, threads: Size, per_group: Size) -> Result<()>;

    /// `endEncoding`.
    fn end_encoding(self) -> Result<()>;
}
