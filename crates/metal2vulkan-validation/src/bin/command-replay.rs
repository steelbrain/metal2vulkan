//! Replay streams (`docs/REPLAY-STREAM.md`): play one on a Vulkan device through the runtime,
//! or print its records.
//!
//! `command-replay play --stream FILE --out DIR --device-type cpu|gpu --shader-cache DIR
//! [--blobs DIR] [--managed one-copy|two-copy] [--wrong-managed-form yes|no]
//! [--until-frame F] [--past-range yes|no] [--states-only yes|no] [--state-log FILE]
//! [--state-threads N] [--state-keys KEY,...] [--state-digests yes|no] [--gpu-wait-timeout SECONDS]
//! [--video-handle dma-buf|opaque-fd|opaque-win32] [--check-presents F,...]
//! [--live-texture FORMAT]` plays the stream
//! whose first segment is `FILE` through the runtime (with `--states-only yes`, its device,
//! library, function and pipeline state records and its presents alone, every other call passed
//! over, and no judged metric), with
//! `--video-handle dma-buf|opaque-fd|opaque-win32` telling the runtime the consumer's decoder
//! route, the handle its video surfaces are made with (a dma-buf unless it says otherwise; an NT
//! handle, `opaque-win32`, on a Windows host), and where given, the handle and multiples of the
//! stream's exported surfaces in place of the recorded ones, and
//! `--live-texture FORMAT` (an `MTLPixelFormat` name) holding one 2 by 2 texture of that format
//! (64 by 16 over a buffer's two planes for a format the runtime holds as its planes) live from
//! the device's start to its end, which no recorded call reaches (a measurement's
//! arm: contents the runtime chooses by what lives on the device run as they would beside such
//! a texture), and
//! `--gpu-wait-timeout` bounding each device wait (10 s unless it says otherwise; a CPU device's
//! work can take longer than a GPU's), `--managed`
//! telling the runtime how the recording device kept Managed buffers where nothing else does (one
//! copy: unified memory; two copies: a GPU copy). The stream's `m2v.deviceIdentity` record or its
//! row of `RECORDED_MANAGED` says it otherwise, and a `--managed` that differs from it stops the
//! play at the first Managed buffer, as `one-copy` for a stream whose form nothing says does on a
//! GPU, unless `--wrong-managed-form yes` asks for the wrong form on purpose, `--until-frame`
//! stopping the play after frame `F`'s present (frames counted from 0; a command buffer committed by then and held on an event no call played
//! signals is named on a `held` line, not an invalid stream), and `--check-presents` checking the texture each listed frame's
//! present shows, at that present, as a recorded check of it would (a `check` line of the
//! frame, compared by `compare-plays`, and the bytes read kept as `DIR/presents/frame-F.bytes`,
//! which `compare-plays` sizes where two plays' digests differ; its readback's time is the
//! frame's, so a timed play lists none). The play ends at the stream's recording range (its sidecar's, else
//! its row of `RECORDED_RANGES`, else the whole stream) unless `--past-range yes` takes it past.
//! It writes `DIR/report.txt`, each line to the standard error too: first `mode full: every call`
//! or `mode states-only: ...`, then, where the stream's
//! header lacks `FLAG_COMPLETION_BYTES_RECORDED`, the line `recorded before the recorder's
//! completion fix: the stream may differ from what the program did` by itself, then `range ...`
//! (the recording range, where it came from, and whether the play ends there), then `device NAME
//! runtime rt buffer alignment N` (the device's buffer alignment, `Device::buffer_alignment`), each
//! frame's `frame` and `end` lines as the frame ends
//! (flushed, so a play that never ends leaves the frames it finished), `addresses ...` (the
//! written words that look like addresses, which play as recorded but those a noted buffer's range
//! holds, which move, the address arguments and those moved, and the objects whose ID differs from
//! the recording's), the player's other report lines,
//! the
//! backend's own lines, `until-frame F` where the play stopped there (at `--until-frame` or at the
//! recording range), `cut SEGMENT OFFSET` where
//! the last
//! segment ends in a record cut
//! short, `skipped ...` where the backend skipped what its runtime does not build (such a play is
//! no gate result), `gaps ...` where it met a typed gap, on the runtime where the play
//! finished its range and skipped nothing the matrix's judged metrics (`M2V-MATRIX metric
//! replay-rt/STEM/RANGE/NAME N`, `docs/REPLAY-STREAM.md`, section 10), where it ended frame 200
//! and skipped nothing by then its gauge records at frames 100 and 200 (`M2V-MATRIX gauge
//! replay-rt/STEM/KIND_excess@F N`), then `ok`, `ids: ...` or
//! `error WHAT`, the skipped line and this one ending `; not a verdict past frame F, call C` where
//! the backend skipped anything (`F` and `C` the first skip's frame and stream position); a play
//! that ends where an object's ID differs, the compute pipeline states' typed gap aside, ends
//! `ids: played to the end; ...`. The exit status is 0 for `ok`, 1 for a play that stopped, 2 for
//! a harness failure (a bad command line, no device, an unreadable stream or sidecar) and 3 for
//! `ids`.
//!
//! A play also writes progress lines to the standard error, for a caller whose watchdog may end
//! it: at the end of every tenth frame and of the last frame it plays to,
//! `progress frame N of M ended at T s`. On SIGTERM (Unix) it writes `progress SIGTERM at T s:
//! frame N of M ended last` (or `no frame ended`) and stops after the frame then playing ends
//! (`Player::stopping_on`), as at `--until-frame`, so the play ends at a frame and its device is
//! torn down as at any end: it then writes `progress stopped after SIGTERM: frame N of M ended
//! last at T s`, writes no judged metric, ends its report with `stopped SIGTERM after frame N,
//! short of its range` in place of `ok` or `ids: ...`, and its exit status is 1. A play whose
//! frame never ends (a call that never returns) is left to the caller's kill. `M` is the play's
//! last frame (`--until-frame` or the recording range), `the stream's end` where it has none; `T`
//! is the seconds since the command began.
//!
//! With `--state-log FILE`, each pipeline state's make is written as it happens, for a driver that
//! ends the process inside one: `M2V-STATE begin SEQ THREAD WHAT` before its first driver call,
//! `M2V-STATE modules SEQ THREAD` once its shader modules are made and before its `VkPipeline` is,
//! and `M2V-STATE end SEQ THREAD made in MS ms|refused ERROR|failed ERROR` after, each line
//! flushed to the standard output and to `FILE` as it is written, so the last `begin` with no
//! `end` names the make a crash ended and its `modules` line, or none, which of the two calls. A
//! render state's `WHAT` is `render #OBJECT call POSITION key KEY colors [F, ...] depth F stencil F
//! samples N fragment true|false`: `KEY` is the hex of the translator's key of its descriptor, the
//! name of its content's record under `renders/` in the cache directory, and `F` are raw
//! `MTLPixelFormat` values, 0 for none; a compute state's is `compute #OBJECT call POSITION`. In a
//! states-only play, `--state-threads N` (0 unless it says otherwise) has `N` threads of the
//! player's own make the states, at once, through the device's one pipeline cache, as a
//! consumer's compile threads do (their lines go to the standard output where no `--state-log`
//! names a file), and `--state-keys KEY,...` makes only the render states of those contents and
//! passes over every other state, each named on a `M2V-STATE pass WHAT` line. With
//! `--state-digests yes` (no unless it says so), a render state's `modules` line ends in `digest
//! HEX`, the hex of its content digest (`RenderPipelineState::content_digest`: both stages'
//! modules, the layout and the fixed-function state, and no version), which two builds share where
//! they translate the state alike; the lines go to the standard output where no `--state-log`
//! names a file. The report's
//! `states` line counts the makes begun and how they ended, and the states passed over; pooled or
//! passed over, a state plays as a skipped object, which a states-only play binds nowhere, so its
//! `render states made` count leaves them out.
//!
//! With `--dump-command-buffers LIST --dump-dir DIR`, the play also writes into `DIR`, once each
//! command buffer whose stream id `LIST` holds completed, every buffer its encoders named, with
//! the ranges of it the cover rule held covered then, and every colour attachment its render
//! passes stored, the parts of it they stored; no depth or stencil attachment
//! (`docs/REPLAY-STREAM.md`, section 10). `LIST` is `FIRST..LAST` ranges (both ends held) and
//! single ids, joined by commas.
//!
//! A check or dump of a buffer the play keeps two copies of (a Managed buffer of a stream recorded
//! without unified memory) names the copy it read: its CPU copy, as Metal's `contents` answers, or
//! with `--read-device-copies yes` its device copy, read back. On a
//! device that keeps a device copy of each Managed buffer, the report's `managed digests` line
//! after its `device` line says which.
//!
//! The runtime's play stands in for a consumer's pre-pass: `--prepass-width N` threads of the
//! player's own (4 where the command line names none, 0 for none) prepare each compute dispatch
//! ahead of its encoding (`ComputePipelineState::prepare_dispatch`) once its command buffer and its
//! state are made, while the play goes on. The report's `prepass width` line says how many ran.
//!
//! `command-replay compare-dumps --a DIR --b DIR` compares two plays' dumps word by word, leaving
//! out the words either play held covered, and prints a line per buffer that differs outside every
//! cover, per dump only one play has, per dump a play could not read and per buffer the two plays
//! read different copies of, then a summary ending `agree`, `DIFFER` or, where neither play dumped a
//! buffer, `NOTHING COMPARED`. The exit status is 0 where they agree, 1 where they differ or
//! nothing was compared, 2 for a bad command line or an unreadable dump.
//!
//! `command-replay dump --stream FILE [--blobs DIR]` prints each call record as a line (a blob as
//! its hash), then `cut SEGMENT OFFSET` where the last segment ends in a record cut short.
//!
//! `command-replay snippet video-surfaces --out DIR [--handle dma-buf|opaque-fd|opaque-win32]`
//! writes the replay matrix's exported-surface snippet (`replay::video_surfaces`, a stream of our
//! own with our own picture bytes) as `DIR/video-surfaces.0000.m2vr`, its surface of that handle
//! (a dma-buf on a Unix host unless it says otherwise, an NT handle on a Windows host). The exit
//! status is 0 where it was written, 2 for a bad command line or a failed write.
//!
//! `command-replay shapes --stream FILE [--blobs DIR]` prints, for each selector, how many calls
//! had each shape of arguments and answers (`Value::shape`: kinds and map keys, no data), most
//! first: what a stream asks of a player without what it holds.
//!
//! Every subcommand takes the options shown for it, each once, and no other: an option it does not
//! take is a bad command line (`--NAME is not an option of SUBCOMMAND`, exit status 2), and so is
//! an option given twice (`--NAME is given twice`); either way nothing runs.
//!
//! GUEST DATA: a stream recorded from a guest, its blobs and the reports are the consumer's: they
//! stay on the hosts the guest data rule allows and are never committed.

use metal2vulkan_runtime as rt;
use metal2vulkan_validation::gpu::wait::{parse_wait_timeout, set_wait_timeout, WAIT_TIMEOUT_FLAG};
use metal2vulkan_validation::gpu::DeviceType;
use metal2vulkan_validation::replay::{
    compare_dumps, compare_plays, display_library, gauge_records, judged_records, recorded_managed,
    recording_range, segments, shown_differences, Backend, CommandBufferList, CounterRead,
    ManagedCopies, ManagedSetting, NewRuntime, PlayError, Player, RangeSource, RecordingRange,
    StreamError, StreamReader, StreamWriter, Value, VideoHandle, FLAG_COMPLETION_BYTES_RECORDED,
    RECORDED_MANAGED, RECORDED_RANGES,
};
use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

const USAGE: &str = "usage: command-replay play --stream FILE --out DIR --device-type cpu|gpu \
                     --shader-cache DIR [--blobs DIR] \
                     [--managed one-copy|two-copy] [--wrong-managed-form yes|no] \
                     [--until-frame F] [--past-range yes|no] \
                     [--states-only yes|no] [--state-log FILE] [--state-threads N] \
                     [--state-keys KEY,...] [--state-digests yes|no] [--gpu-wait-timeout SECONDS] [--video-handle dma-buf|opaque-fd|opaque-win32] \
                     [--check-presents F,...] [--read-device-copies yes|no] [--prepass-width N] \
                     [--live-texture FORMAT] \
                     [--dump-command-buffers LIST --dump-dir DIR]\n       \
                     command-replay compare-dumps --a DIR --b DIR\n       \
                     command-replay compare-plays --a REPORT --b REPORT [--frame F]\n       \
                     command-replay dump \
                     --stream FILE [--blobs DIR]\n       \
                     command-replay shapes --stream FILE [--blobs DIR]\n       \
                     command-replay snippet video-surfaces --out DIR \
                     [--handle dma-buf|opaque-fd|opaque-win32]";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let wait = WAIT_TIMEOUT_FLAG.trim_start_matches("--");
    let play_options = [
        "blobs",
        "managed",
        "wrong-managed-form",
        "until-frame",
        "past-range",
        "states-only",
        "state-log",
        "state-threads",
        "state-keys",
        "state-digests",
        wait,
        "video-handle",
        "check-presents",
        "read-device-copies",
        "prepass-width",
        "live-texture",
        "dump-command-buffers",
        "dump-dir",
    ];
    let code = match args.first().map(String::as_str) {
        Some("play") => {
            let required = ["stream", "out", "device-type", "shader-cache"];
            with_options("play", &args[1..], &required, &play_options, play)
        }
        Some("dump") => with_options("dump", &args[1..], &["stream"], &["blobs"], dump),
        Some("compare-dumps") => {
            with_options("compare-dumps", &args[1..], &["a", "b"], &[], compare)
        }
        Some("compare-plays") => with_options(
            "compare-plays",
            &args[1..],
            &["a", "b"],
            &["frame"],
            compare_two_plays,
        ),
        Some("shapes") => with_options("shapes", &args[1..], &["stream"], &["blobs"], shapes),
        Some("snippet") if args.get(1).map(String::as_str) == Some("video-surfaces") => {
            with_options(
                "snippet video-surfaces",
                &args[2..],
                &["out"],
                &["handle"],
                write_video_surfaces,
            )
        }
        _ => {
            eprintln!("{USAGE}");
            2
        }
    };
    std::process::exit(code);
}

/// `run` on the options `args` give, or 2 where they lack one of `required`, name one that is
/// neither required nor `optional`, or name one twice: an option `command` does not take is a bad
/// command line, never passed over, and so is a repeated one, never taken at its last value.
fn with_options(
    command: &str,
    args: &[String],
    required: &[&str],
    optional: &[&str],
    run: fn(&BTreeMap<String, String>) -> i32,
) -> i32 {
    match options(command, args, required, optional) {
        Ok(options) => run(&options),
        Err(why) => {
            eprintln!("command-replay: {why}\n{USAGE}");
            2
        }
    }
}

fn options(
    command: &str,
    args: &[String],
    required: &[&str],
    optional: &[&str],
) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let name = flag
            .strip_prefix("--")
            .ok_or_else(|| format!("unexpected {flag:?}"))?;
        if !required.contains(&name) && !optional.contains(&name) {
            return Err(format!("{flag} is not an option of {command}"));
        }
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        if out.insert(name.to_string(), value.clone()).is_some() {
            return Err(format!("{flag} is given twice"));
        }
    }
    for name in required {
        if !out.contains_key(*name) {
            return Err(format!("--{name} is required"));
        }
    }
    Ok(out)
}

/// `compare-dumps`: two plays' dumps compared, a line each, then the summary; 0 where they agree,
/// 1 where they differ or neither play dumped a buffer, 2 where a dump cannot be read.
fn compare(options: &BTreeMap<String, String>) -> i32 {
    let (a, b) = (PathBuf::from(&options["a"]), PathBuf::from(&options["b"]));
    match compare_dumps(&a, &b) {
        Ok(comparison) => {
            for line in comparison.lines() {
                println!("{line}");
            }
            match comparison.agrees() {
                true => 0,
                false => 1,
            }
        }
        Err(error) => {
            eprintln!("command-replay: compare-dumps: {error}");
            2
        }
    }
}

/// `compare-plays`: two plays' reports (each a `report.txt` or the directory holding it) compared
/// for a timing verdict, a line each, and with no frame named, the size of each picture difference
/// whose bytes both plays kept (`shown_differences`); 0 where the frame `--frame` names has a verdict (or none is
/// named), 1 where it has none, 2 where a report cannot be read.
fn compare_two_plays(options: &BTreeMap<String, String>) -> i32 {
    let frame = match options.get("frame").map(|f| f.parse::<u64>()) {
        None => None,
        Some(Ok(frame)) => Some(frame),
        Some(Err(_)) => {
            eprintln!("command-replay: --frame takes a frame number\n{USAGE}");
            return 2;
        }
    };
    let report = |name: &str| {
        let path = PathBuf::from(&options[name]);
        let path = match path.is_dir() {
            true => path.join("report.txt"),
            false => path,
        };
        std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    };
    let (a, b) = match (report("a"), report("b")) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(why), _) | (_, Err(why)) => {
            eprintln!("command-replay: compare-plays: {why}");
            return 2;
        }
    };
    let (lines, verdict) = compare_plays(&a, &b, frame);
    for line in lines {
        println!("{line}");
    }
    // The size of each picture difference, where both plays kept the shown texture's bytes in
    // `presents` beside their reports: printed with the whole compare, so a verdict stays the last
    // line of a compare at a frame.
    if frame.is_none() {
        let kept = |name: &str| {
            let path = PathBuf::from(&options[name]);
            let dir = match path.is_dir() {
                true => path,
                false => path.parent().map(Path::to_path_buf).unwrap_or_default(),
            };
            dir.join("presents")
        };
        for line in shown_differences(&a, &b, &kept("a"), &kept("b")) {
            println!("{line}");
        }
    }
    match verdict {
        true => 0,
        false => 1,
    }
}

fn reader(options: &BTreeMap<String, String>) -> Result<StreamReader, StreamError> {
    let first = PathBuf::from(&options["stream"]);
    StreamReader::open(&segments(&first), options.get("blobs").map(PathBuf::from))
}

fn dump(options: &BTreeMap<String, String>) -> i32 {
    let mut stdout = std::io::stdout().lock();
    let ended = reader(options).and_then(|mut reader| {
        while let Some(call) = reader.next_call()? {
            if writeln!(stdout, "{call}").is_err() {
                return Ok(());
            }
        }
        if let Some((segment, offset)) = reader.truncated() {
            let _ = writeln!(stdout, "cut {} {offset}", segment.display());
        }
        Ok(())
    });
    match ended {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("command-replay: {error}");
            2
        }
    }
}

/// The most shapes `shapes` prints of one selector.
const SHAPES_SHOWN: usize = 30;

fn shapes(options: &BTreeMap<String, String>) -> i32 {
    let mut counted: BTreeMap<(String, String), u64> = BTreeMap::new();
    let ended = reader(options).and_then(|mut reader| {
        while let Some(call) = reader.next_call()? {
            let args: Vec<String> = call.args.iter().map(Value::shape).collect();
            let answers: Vec<String> = (call.answers.iter())
                .map(|(key, value)| format!(" -> {key}: {}", value.shape()))
                .collect();
            let shape = format!("{}{}", args.join(" "), answers.concat());
            *counted
                .entry((call.selector.to_string(), shape))
                .or_default() += 1;
        }
        Ok(reader.truncated().cloned())
    });
    let mut by_selector: BTreeMap<String, Vec<(u64, String)>> = BTreeMap::new();
    for ((selector, shape), count) in counted {
        by_selector
            .entry(selector)
            .or_default()
            .push((count, shape));
    }
    let mut stdout = std::io::stdout().lock();
    for (selector, mut shapes) in by_selector {
        shapes.sort_unstable_by(|a, b| b.cmp(a));
        let total: u64 = shapes.iter().map(|(count, _)| count).sum();
        let _ = writeln!(stdout, "{selector}: {total} calls, {} shapes", shapes.len());
        let more = shapes.len().saturating_sub(SHAPES_SHOWN);
        for (count, shape) in shapes.into_iter().take(SHAPES_SHOWN) {
            let _ = writeln!(stdout, "  {count} {shape}");
        }
        if more > 0 {
            let _ = writeln!(stdout, "  ... {more} more shapes");
        }
    }
    match ended {
        Ok(cut) => {
            if let Some((segment, offset)) = cut {
                let _ = writeln!(stdout, "cut {} {offset}", segment.display());
            }
            0
        }
        Err(error) => {
            eprintln!("command-replay: {error}");
            2
        }
    }
}

/// The report's first line: which calls the play plays (`--states-only`).
fn mode_line(states_only: bool) -> &'static str {
    match states_only {
        true => {
            "mode states-only: the device, library, function and pipeline state records and the \
             presents alone (--states-only yes)"
        }
        false => "mode full: every call",
    }
}

/// The line by itself after the mode line of every report of a stream whose header lacks
/// `FLAG_COMPLETION_BYTES_RECORDED`, so that no table relayed from the report loses it.
const BEFORE_COMPLETION_FIX: &str =
    "recorded before the recorder's completion fix: the stream may differ from what the program did";

/// The report's `display library` line of a stream with the sidecar `metallib`: its length, its
/// SHA-256, and its git blob id (the SHA-1 of `blob LENGTH\0` and the bytes), which names the
/// file in the host's tree.
fn display_line(metallib: &[u8]) -> String {
    use sha1::Digest as _;
    let sha256 = metal2vulkan_validation::replay::hex(&sha2::Sha256::digest(metallib));
    let mut blob = sha1::Sha1::new();
    blob.update(format!("blob {}\0", metallib.len()).as_bytes());
    blob.update(metallib);
    let blob = metal2vulkan_validation::replay::hex(&blob.finalize());
    format!(
        "display library the stream's sidecar, {} bytes, sha256 {sha256}, git blob {blob}",
        metallib.len()
    )
}

/// The report's `range` line: the recording range the play used, where it came from, and whether
/// the play ends there or `--past-range yes` takes it past.
fn range_line(range: RecordingRange, source: RangeSource, past: bool) -> String {
    let source = match source {
        RangeSource::Sidecar => "the stream's sidecar".to_owned(),
        RangeSource::Table(label) => format!("the player's table, stream {label}"),
        RangeSource::Unstated => "no sidecar and no table row".to_owned(),
    };
    match (range, past) {
        (RecordingRange::Whole, _) => format!("range whole ({source})"),
        (RecordingRange::LastFrame(last), false) => {
            format!("range last-frame {last} ({source}); the play ends there")
        }
        (RecordingRange::LastFrame(last), true) => {
            format!("range last-frame {last} ({source}); --past-range yes plays past it")
        }
    }
}

/// The report file, written as the play goes: every line it takes, the frame lines among them,
/// goes to the standard error too, so a caller that loses the file keeps the lines.
struct ReportFile {
    file: std::fs::File,
}

impl ReportFile {
    fn line(&mut self, line: &str) {
        let _ = writeln!(self, "{line}");
        let _ = self.flush();
    }
}

impl std::io::Write for ReportFile {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.file.write_all(bytes)?;
        let _ = std::io::stderr().write_all(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// The frames the play has ended, for the progress lines (the module's docs).
static FRAMES_ENDED: AtomicUsize = AtomicUsize::new(0);
/// The play's last frame, `usize::MAX` where it plays to the stream's end.
static LAST_FRAME: AtomicUsize = AtomicUsize::new(usize::MAX);
/// Set on SIGTERM: the play stops after the frame then playing (`Player::stopping_on`).
static STOP: AtomicBool = AtomicBool::new(false);
/// When the command began.
static BEGAN: OnceLock<Instant> = OnceLock::new();

/// The writer of the play's frame lines (`Player::with_frame_lines`): the report's, and at each
/// frame's end, which the player marks with the one flush it makes a frame, a count of the frames
/// ended and, at every tenth and at the last, a progress line.
struct FrameOut<'a> {
    report: &'a mut ReportFile,
}

impl std::io::Write for FrameOut<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.report.write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let frame = FRAMES_ENDED.fetch_add(1, Relaxed);
        let last = LAST_FRAME.load(Relaxed);
        if (frame + 1).is_multiple_of(10) || frame == last {
            eprintln!(
                "progress frame {frame} of {} ended at {:.1} s",
                of_last(),
                seconds()
            );
        }
        self.report.flush()
    }
}

/// The `of M` of a progress line: the play's last frame, or the stream's end.
fn of_last() -> String {
    match LAST_FRAME.load(Relaxed) {
        usize::MAX => "the stream's end".to_owned(),
        last => last.to_string(),
    }
}

/// The seconds since the command began.
fn seconds() -> f64 {
    BEGAN
        .get()
        .map_or(0.0, |began| began.elapsed().as_secs_f64())
}

/// The SIGTERM line (the module's docs), written without allocating or locking, as a signal
/// handler must, and the stop flag set.
#[cfg(unix)]
mod sigterm {
    use super::{FRAMES_ENDED, LAST_FRAME, STOP};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// The monotonic clock when the command began, in nanoseconds.
    static BEGAN: AtomicU64 = AtomicU64::new(0);

    /// The monotonic clock in nanoseconds (`clock_gettime` is async-signal-safe).
    fn monotonic_nanos() -> u64 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `t` is a timespec to write.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
        let seconds = u64::try_from(t.tv_sec).unwrap_or(0);
        let nanos = u64::try_from(t.tv_nsec).unwrap_or(0);
        seconds.saturating_mul(1_000_000_000).saturating_add(nanos)
    }

    /// A line's bytes, built in place.
    struct Line {
        bytes: [u8; 160],
        len: usize,
    }

    impl Line {
        fn text(&mut self, text: &[u8]) {
            for &b in text {
                if self.len < self.bytes.len() {
                    self.bytes[self.len] = b;
                    self.len += 1;
                }
            }
        }

        fn number(&mut self, mut n: u64) {
            let mut digits = [0u8; 20];
            let mut at = digits.len();
            loop {
                at -= 1;
                digits[at] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
            self.text(&digits[at..]);
        }
    }

    extern "C" fn on_term(_: libc::c_int) {
        let mut line = Line {
            bytes: [0; 160],
            len: 0,
        };
        let tenths = monotonic_nanos().saturating_sub(BEGAN.load(Relaxed)) / 100_000_000;
        line.text(b"progress SIGTERM at ");
        line.number(tenths / 10);
        line.text(b".");
        line.number(tenths % 10);
        match FRAMES_ENDED.load(Relaxed) {
            0 => line.text(b" s: no frame ended"),
            ended => {
                line.text(b" s: frame ");
                line.number(ended as u64 - 1);
                line.text(b" of ");
                match LAST_FRAME.load(Relaxed) {
                    usize::MAX => line.text(b"the stream's end"),
                    last => line.number(last as u64),
                }
                line.text(b" ended last");
            }
        }
        line.text(b"; the play stops at the next frame end\n");
        STOP.store(true, Relaxed);
        // SAFETY: write is async-signal-safe; the bytes are the line's own.
        unsafe { libc::write(2, line.bytes.as_ptr().cast(), line.len) };
    }

    /// Notes the command's start, and on SIGTERM writes the SIGTERM line and sets the stop flag.
    pub(super) fn install() {
        BEGAN.store(monotonic_nanos(), Relaxed);
        let handler: extern "C" fn(libc::c_int) = on_term;
        // SAFETY: the handler reads atomics and makes async-signal-safe calls only.
        unsafe { libc::signal(libc::SIGTERM, handler as libc::sighandler_t) };
    }
}

fn play(options: &BTreeMap<String, String>) -> i32 {
    let _ = BEGAN.set(Instant::now());
    #[cfg(unix)]
    sigterm::install();
    let out = PathBuf::from(&options["out"]);
    if let Err(error) = std::fs::create_dir_all(&out) {
        eprintln!("command-replay: {}: {error}", out.display());
        return 2;
    }
    let mut report = match std::fs::File::create(out.join("report.txt")) {
        Ok(file) => ReportFile { file },
        Err(error) => {
            eprintln!("command-replay: report.txt: {error}");
            return 2;
        }
    };
    let states_only = match options.get("states-only").map(String::as_str) {
        None | Some("no") => false,
        Some("yes") => true,
        Some(other) => {
            report.line(&format!("error states-only: {other} is neither yes nor no"));
            return 2;
        }
    };
    report.line(mode_line(states_only));
    let (state_log, state_threads, state_keys, state_digests) =
        match state_options(options, states_only) {
            Ok(states) => states,
            Err(why) => {
                report.line(&format!("error {why}"));
                return 2;
            }
        };
    let mut reader = match reader(options) {
        Ok(reader) => reader,
        Err(error) => {
            report.line(&format!("error {error}"));
            return 2;
        }
    };
    if reader.flags() & FLAG_COMPLETION_BYTES_RECORDED == 0 {
        report.line(BEFORE_COMPLETION_FIX);
    }
    let (range, source) = match recording_range(&PathBuf::from(&options["stream"]), RECORDED_RANGES)
    {
        Ok(found) => found,
        Err(why) => {
            report.line(&format!("error range: {why}"));
            return 2;
        }
    };
    let past = match options.get("past-range").map(String::as_str) {
        None | Some("no") => false,
        Some("yes") => true,
        Some(other) => {
            report.line(&format!("error past-range: {other} is neither yes nor no"));
            return 2;
        }
    };
    report.line(&range_line(range, source, past));
    // The host's display library, which its library from source of no arguments is made of.
    let display = display_library(&PathBuf::from(&options["stream"]));
    let display = match std::fs::read(&display) {
        Ok(metallib) => {
            report.line(&display_line(&metallib));
            Some(metallib)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            report.line("display library none: the host's library from source is skipped");
            None
        }
        Err(error) => {
            report.line(&format!(
                "error display library: {}: {error}",
                display.display()
            ));
            return 2;
        }
    };
    let device_type = match DeviceType::parse(&options["device-type"]) {
        Ok(device_type) => device_type,
        Err(why) => {
            report.line(&format!("error device-type: {why}"));
            return 2;
        }
    };
    let flag = WAIT_TIMEOUT_FLAG.trim_start_matches("--");
    if let Some(seconds) = options.get(flag) {
        if let Err(why) = parse_wait_timeout(seconds).and_then(set_wait_timeout) {
            report.line(&format!("error {flag}: {why}"));
            return 2;
        }
    }
    let device_copies = match options.get("read-device-copies").map(String::as_str) {
        None | Some("no") => false,
        Some("yes") => true,
        Some(other) => {
            report.line(&format!(
                "error read-device-copies: {other} is neither yes nor no"
            ));
            return 2;
        }
    };
    // The consumer's pre-pass the runtime's play stands in for: its threads, 4 where the
    // command line names none, 0 for none.
    let prepass = match options
        .get("prepass-width")
        .map(|width| width.parse::<usize>())
    {
        None => None,
        Some(Ok(width)) => Some(width),
        Some(Err(_)) => {
            report.line("error prepass-width: not a count of threads");
            return 2;
        }
    };
    let named = match options.get("managed").map(String::as_str) {
        None => None,
        Some("one-copy") => Some(ManagedCopies::One),
        Some("two-copy") => Some(ManagedCopies::Two),
        Some(other) => {
            report.line(&format!(
                "error managed: {other} is neither one-copy nor two-copy"
            ));
            return 2;
        }
    };
    let wrong_on_purpose = match options.get("wrong-managed-form").map(String::as_str) {
        None | Some("no") => false,
        Some("yes") => true,
        Some(other) => {
            report.line(&format!(
                "error wrong-managed-form: {other} is neither yes nor no"
            ));
            return 2;
        }
    };
    let table = match recorded_managed(&PathBuf::from(&options["stream"]), RECORDED_MANAGED) {
        Ok(row) => row,
        Err(why) => {
            report.line(&format!("error managed: {why}"));
            return 2;
        }
    };
    let managed = ManagedSetting {
        table,
        named,
        wrong_on_purpose,
    };
    let live = match options.get("live-texture") {
        None => None,
        Some(name) => match rt::PixelFormat::from_name(name) {
            Some(format) => Some(format),
            None => {
                report.line(&format!(
                    "error live-texture: {name} is no MTLPixelFormat name"
                ));
                return 2;
            }
        },
    };
    let video = match options
        .get("video-handle")
        .map(|name| VideoHandle::parse(name))
    {
        None => None,
        Some(Some(handle)) => Some(handle),
        Some(None) => {
            report.line(&format!(
                "error video-handle: {} is none of dma-buf, opaque-fd and opaque-win32",
                options["video-handle"]
            ));
            return 2;
        }
    };
    let until = match options.get("until-frame").map(|f| f.parse::<usize>()) {
        None => None,
        Some(Ok(last)) => Some(last),
        Some(Err(_)) => {
            report.line(&format!(
                "error until-frame: {} is no frame number",
                options["until-frame"]
            ));
            return 2;
        }
    };
    let until = range.last_frame(past, until);
    let presents = match options.get("check-presents").map(|listed| {
        let frames = listed.split(',').map(|frame| frame.parse::<u64>());
        frames.collect::<Result<Vec<_>, _>>()
    }) {
        None => (Vec::new(), out.join("presents")),
        Some(Ok(frames)) => (frames, out.join("presents")),
        Some(Err(_)) => {
            report.line(&format!(
                "error check-presents: {} is no list of frame numbers",
                options["check-presents"]
            ));
            return 2;
        }
    };
    let dump = match (options.get("dump-command-buffers"), options.get("dump-dir")) {
        (None, None) => None,
        (Some(listed), Some(dir)) => {
            let Some(command_buffers) = CommandBufferList::parse(listed) else {
                report.line(&format!(
                    "error dump-command-buffers: {listed} is no list of FIRST..LAST ranges and \
                     ids joined by commas"
                ));
                return 2;
            };
            if let Err(error) = std::fs::create_dir_all(dir) {
                report.line(&format!("error dump-dir: {dir}: {error}"));
                return 2;
            }
            Some((command_buffers, PathBuf::from(dir)))
        }
        _ => {
            report.line("error dump: --dump-command-buffers and --dump-dir go together");
            return 2;
        }
    };
    let cache = PathBuf::from(&options["shader-cache"]);
    let mut backend = match open_rt(device_type, cache) {
        Ok((backend, name, alignment)) => {
            report.line(&format!(
                "device {name} runtime rt buffer alignment {alignment}"
            ));
            let backend = match device_copies {
                true => backend.reading_device_copies(),
                false => backend,
            };
            if let Some(line) = backend.managed_digests() {
                report.line(&line);
            }
            // Before the play, so a play that never ends says it too.
            report.line(&managed.line());
            let backend = backend.with_managed(managed);
            let backend = match video {
                Some(handle) => backend.with_video_handle(handle),
                None => backend,
            };
            let backend = match live {
                Some(format) => match backend.with_live_texture(format) {
                    Ok(backend) => {
                        report.line(&format!(
                            "live texture {} held through the play",
                            format.name()
                        ));
                        backend
                    }
                    Err(error) => {
                        report.line(&format!("error live-texture: {error}"));
                        return 2;
                    }
                },
                None => backend,
            };
            if state_log.is_some() || state_threads > 0 || state_keys.is_some() || state_digests {
                report.line(&format!(
                    "state makes on {}, {}{}",
                    match state_threads {
                        0 => "the play's thread".to_owned(),
                        n => format!("{n} threads"),
                    },
                    state_keys
                        .as_ref()
                        .map_or("every state made".to_owned(), |keys| format!(
                            "only the render states of {} listed keys made",
                            keys.len()
                        )),
                    if state_digests {
                        ", each render state's content digest written"
                    } else {
                        ""
                    },
                ));
            }
            let backend = backend.with_states(state_log, state_threads, state_keys, state_digests);
            let backend = backend.with_prepass(prepass.unwrap_or(4));
            report.line(&format!("prepass width {}", backend.prepass_width()));
            match display {
                Some(metallib) => backend.with_display_library(metallib),
                None => backend,
            }
        }
        Err(error) => {
            report.line(&format!("error device: {error}"));
            return 2;
        }
    };
    let first = PathBuf::from(&options["stream"]);
    // A states-only play runs none of the work the matrix's judged metrics count.
    let judged = (!states_only).then_some(first.as_path());
    let code = run(
        &mut backend,
        &mut reader,
        &mut report,
        (until, dump, presents, judged, states_only),
    );
    // The device ends here, not in `exit()`, where the driver's own exit teardown would
    // run beside the runtime's threads. Its gauges read after it dropped go out as the
    // matrix's lines, which the matrix's zero-at-drop rule reads.
    let ended = backend.end();
    for line in ended.lines() {
        report.line(&line);
    }
    match ended.result() {
        Ok(()) => code,
        Err(error) => {
            report.line(&format!("error teardown: {error}"));
            code.max(1)
        }
    }
}

/// A play's state log, its state threads, its state keys and whether it writes the render states'
/// content digests (`NewRuntime::with_states`).
type StateOptions = (Option<std::fs::File>, usize, Option<HashSet<String>>, bool);

/// The play's state options: the state log `--state-log` names, made; the threads of
/// `--state-threads`, 0 where it names none; the keys of `--state-keys`, each 64 hex digits; and
/// `--state-digests`, no where it is not given. The threads and the keys need a states-only play,
/// which binds no state.
fn state_options(
    options: &BTreeMap<String, String>,
    states_only: bool,
) -> Result<StateOptions, String> {
    let threads = match options.get("state-threads").map(|n| n.parse::<usize>()) {
        None => 0,
        Some(Ok(threads)) => threads,
        Some(Err(_)) => return Err("state-threads: not a count of threads".to_owned()),
    };
    let keys = match options.get("state-keys") {
        None => None,
        Some(listed) => {
            let keys: HashSet<String> = (listed.split(',')).map(str::to_ascii_lowercase).collect();
            let hex = |key: &String| key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit());
            if let Some(bad) = keys.iter().find(|key| !hex(key)) {
                return Err(format!("state-keys: {bad} is no key of 64 hex digits"));
            }
            Some(keys)
        }
    };
    if (threads > 0 || keys.is_some()) && !states_only {
        return Err("state-threads and state-keys: they need --states-only yes".to_owned());
    }
    let digests = match options.get("state-digests").map(String::as_str) {
        None | Some("no") => false,
        Some("yes") => true,
        Some(other) => return Err(format!("state-digests: {other} is neither yes nor no")),
    };
    let log = match options.get("state-log") {
        None => None,
        Some(path) => match std::fs::File::create(path) {
            Ok(file) => Some(file),
            Err(error) => return Err(format!("state-log: {path}: {error}")),
        },
    };
    Ok((log, threads, keys, digests))
}

/// The runtime's backend on the first physical device of `device_type` that opens (a GPU:
/// discrete, then integrated, then virtual), its compiled kernels kept in `cache`, its name and
/// its buffers' alignment (`Device::buffer_alignment`). A GPU opens only while the hang tripwire is
/// absent.
fn open_rt(device_type: DeviceType, cache: PathBuf) -> Result<(NewRuntime, String, u64), String> {
    use ash::vk::PhysicalDeviceType as Kind;
    if device_type == DeviceType::Gpu {
        metal2vulkan_validation::gpu::tripwire::refuse_if_tripped()?;
    }
    let instance = metal2vulkan_runtime::Instance::new(&[]).map_err(|error| error.to_string())?;
    let (_, vk_instance) = instance.raw();
    let ranks: &[Kind] = match device_type {
        DeviceType::Cpu => &[Kind::CPU],
        DeviceType::Gpu => &[Kind::DISCRETE_GPU, Kind::INTEGRATED_GPU, Kind::VIRTUAL_GPU],
    };
    let mut candidates = Vec::new();
    for physical in instance
        .physical_devices()
        .map_err(|error| error.to_string())?
    {
        // SAFETY: `physical` is one of the instance's physical devices, and the instance is live.
        let properties = unsafe { vk_instance.get_physical_device_properties(physical.raw()) };
        if let Some(rank) = ranks
            .iter()
            .position(|&kind| kind == properties.device_type)
        {
            let name = (properties.device_name_as_c_str()).map_or_else(
                |_| "?".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            );
            candidates.push((rank, name, physical));
        }
    }
    candidates.sort_by_key(|(rank, ..)| *rank);
    let mut refused = Vec::new();
    for (_, name, physical) in candidates {
        let mut options = metal2vulkan_runtime::DeviceOptions::default();
        options.pipeline_cache_dir = Some(cache.clone());
        let opened = metal2vulkan_runtime::Device::new(&physical, options).and_then(|device| {
            let alignment = device.buffer_alignment();
            NewRuntime::new(device, device_type).map(|backend| (backend, alignment))
        });
        match opened {
            Ok((backend, alignment)) => return Ok((backend, name, alignment)),
            Err(why) => refused.push(format!("{name}: {why}")),
        }
    }
    Err(format!(
        "no {device_type:?} device opens: {}",
        refused.join("; ")
    ))
}

/// The command buffers a play dumps and where (`--dump-command-buffers`, `--dump-dir`).
type Dumped = Option<(CommandBufferList, PathBuf)>;

/// The frames whose present a play checks (`--check-presents`), and where it keeps their bytes.
type Presents = (Vec<u64>, PathBuf);

/// Play `reader` through `backend` into `report`, its state records and presents alone where
/// `states_only`, to the last frame where one is given, dumping
/// the command buffers where asked, checking the shown texture at the listed frames' presents and
/// keeping its bytes in the directory given, and on the runtime,
/// where `judged`
/// names the stream's first segment, writing the matrix's judged metrics of a play that finished
/// its range (`judged_records`) and its gauge records at frames 100 and 200 (`gauge_records`): the
/// exit status.
fn run<B: Backend>(
    backend: &mut B,
    reader: &mut StreamReader,
    report: &mut ReportFile,
    (until, dump, presents, judged, states_only): (
        Option<usize>,
        Dumped,
        Presents,
        Option<&Path>,
        bool,
    ),
) -> i32 {
    LAST_FRAME.store(until.unwrap_or(usize::MAX), Relaxed);
    let mut frames = FrameOut {
        report: &mut *report,
    };
    let player = (Player::new(backend).with_frame_lines(&mut frames)).stopping_on(&STOP);
    let player = match states_only {
        true => player.states_only(),
        false => player,
    };
    let player = match until {
        Some(last) => player.until_frame(last),
        None => player,
    };
    let player = match dump {
        Some((command_buffers, dir)) => player.dumping(command_buffers, dir),
        None => player,
    };
    let (presents, kept) = presents;
    let player = match presents.is_empty() {
        true => player,
        false => player.checking_presents(presents).keeping_presents(kept),
    };
    let (played, ended) = player.play(reader);
    let stopped = STOP.load(Relaxed) && ended.is_ok();
    if stopped {
        let last = played.frames.len().checked_sub(1);
        let last = last.map_or("no frame".to_owned(), |last| format!("frame {last}"));
        eprintln!(
            "progress stopped after SIGTERM: {last} of {} ended last at {:.1} s",
            of_last(),
            seconds()
        );
    }
    let mut read = CounterRead::default();
    backend.counters(&mut read);
    let counters: BTreeMap<&str, u64> = read.iter().collect();
    // The objects whose ID the program saw that the runtime gives otherwise: a word that names one
    // in the program's memory names something else in the play. The IDs nothing in the play can
    // read are aside: the compute pipeline states' (a typed gap) and the skipped objects'.
    let unread = |key: &str| counters.get(key).copied().unwrap_or(0);
    let unread_ids = unread("gap_pipeline_ids") + unread("skipped_resource_ids");
    let differing_ids = (played.ids.len() as u64).saturating_sub(unread_ids);
    let stream = &played.total.stream;
    let fixed = |key: &str| stream.get(key).copied().unwrap_or(0);
    let notes = match played.escape_notes {
        0 => "the stream predates the escape note".to_owned(),
        notes => format!("escape notes {notes}"),
    };
    report.line(&format!(
        "addresses address_looking_words={} misaligned_address_words={} noted_words={} \
         texel_only_words={} address_arguments={} relocated_words={} \
         differing_ids={differing_ids}: written words play as recorded, the noted ones moved; \
         {notes}",
        fixed("address_looking_words"),
        fixed("misaligned_address_words"),
        fixed("noted_words"),
        fixed("texel_only_words"),
        fixed("address_arguments"),
        fixed("relocated_words"),
    ));
    for line in played.lines_but_frames() {
        report.line(&line);
    }
    for line in backend.lines() {
        report.line(&line);
    }
    if let Some(last) = until.filter(|&last| played.frames.len() > last) {
        report.line(&format!("until-frame {last}"));
    }
    if let Some((segment, offset)) = reader.truncated() {
        report.line(&format!("cut {} {offset}", segment.display()));
    }
    let counted = |prefix: &str| -> Vec<String> {
        (counters.iter())
            .filter(|(name, count)| name.starts_with(prefix) && **count > 0)
            .map(|(name, count)| format!("{name}={count}"))
            .collect()
    };
    let skips = counted("skipped_");
    // Past the first skip the play is no verdict: the skipped line and the verdict line say so.
    let note = (played.verdict_note()).map_or(String::new(), |note| format!("; {note}"));
    if !skips.is_empty() {
        report.line(&format!(
            "skipped {}: no gate result{note}",
            skips.join(" ")
        ));
    }
    let gaps = counted("gap_");
    if !gaps.is_empty() {
        report.line(&format!("gaps {}", gaps.join(" ")));
    }
    // A play SIGTERM stopped did not finish its range: no judged metric.
    if let Some(first) = judged.filter(|_| !stopped) {
        for line in judged_records(first, &played, &ended, until) {
            report.line(&line);
        }
        for line in gauge_records(first, &played) {
            report.line(&line);
        }
    }
    match ended {
        // Stopped at a frame end after SIGTERM (`Player::stopping_on`): no verdict of the range.
        Ok(()) if stopped => {
            let last = played.frames.len().saturating_sub(1);
            report.line(&format!(
                "stopped SIGTERM after frame {last}, short of its range{note}"
            ));
            1
        }
        // Played to the end, the IDs a shader reads differing from the program's: no fault, hang
        // or refusal, its own status.
        Ok(()) if differing_ids > 0 => {
            report.line(&format!(
                "ids: played to the end; {differing_ids} objects' gpuResourceID differ from the \
                 recording's{note}"
            ));
            3
        }
        Ok(()) => {
            report.line(&format!("ok{note}"));
            0
        }
        Err(error) => {
            report.line(&format!("error {error}{note}"));
            match error {
                PlayError::Stream(_) => 2,
                _ => 1,
            }
        }
    }
}

/// `snippet video-surfaces`: the exported-surface snippet written as `--out`'s
/// `video-surfaces.0000.m2vr`; 0 where written, 2 otherwise.
fn write_video_surfaces(options: &BTreeMap<String, String>) -> i32 {
    let handle = match options.get("handle").map(|name| VideoHandle::parse(name)) {
        None if cfg!(windows) => VideoHandle::OpaqueWin32,
        None => VideoHandle::DmaBuf,
        Some(Some(handle)) => handle,
        Some(None) => {
            eprintln!(
                "command-replay: --handle {} is none of dma-buf, opaque-fd and opaque-win32",
                options["handle"]
            );
            return 2;
        }
    };
    let dir = PathBuf::from(&options["out"]);
    let path = dir.join("video-surfaces.0000.m2vr");
    let written = std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::File::create(&path))
        .and_then(|file| {
            let mut writer = StreamWriter::new(std::io::BufWriter::new(file))?;
            metal2vulkan_validation::replay::video_surfaces(&mut writer, handle)?;
            writer.finish().map(drop)
        });
    match written {
        Ok(()) => {
            println!("{}", path.display());
            0
        }
        Err(error) => {
            eprintln!("command-replay: {}: {error}", path.display());
            2
        }
    }
}
