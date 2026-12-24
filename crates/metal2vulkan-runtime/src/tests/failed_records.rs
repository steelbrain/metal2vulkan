//! A recording of the runtime's own on the submit thread whose Vulkan call answers out of memory,
//! under a device cfg on every device of the cfg's kind, through the tests' stand-ins for that
//! answer (`Stands::fail_record_begins`, `Stands::fail_record_ends`): the submit thread frees the
//! pool's idle allocations and records once more, from a new begin.
//!
//! - Each site that records again, its begin or its end failing once: the work completes, the
//!   device lives, one retry is counted (`Metrics::record_retries`), and every other count is the
//!   one a run with no failure counts, so the recording thrown away counts nothing. The sites: an
//!   exported block's making, its hand-over to the other API, an exported surface's, whose images
//!   move out of the undefined layout ahead of it, and a command buffer's acquire of
//!   such a block and release of it back (where the device exports a handle);
//!   the upload begun for the copy-in of a texture over a Shared buffer in an image of its own (its
//!   begin: nothing is recorded in it before the copies); the move of a heap texture from
//!   undefined that a command buffer withdrawn from a submission that failed twice for memory
//!   made in place.
//! - A site's begin failing once while the block-maker thread is late past any wait for it: the
//!   submit thread frees the idle allocation itself before it records again.
//! - Each of those calls failing twice: the device is lost, and its loss names the call.
//! - Two recordings are not made again, so one failed call loses the device, naming the call (the
//!   runtime's known gaps): an upload's end, whose commands earlier calls recorded; and the move a
//!   segment's check found owed as the submit thread staged it, its begin or its end, recorded
//!   under the work lock, which the free of idle memory takes.
//! - After such a loss, which the driver knows nothing of and whose submission's signal never comes,
//!   the device's waits end once the runtime ended its work: `Device::wait_idle` with the loss,
//!   `Device::quiesce` true, and a wait for that submission on another thread with the loss, where
//!   the pass that lost the device was the submit thread's last too.

use crate::tests::allocation_retries::{beside_a_late_maker, holds, idle};
use crate::tests::command::on_device::{each_device, fill, finished, stocked, Arena, PATIENCE};
use crate::tests::labels::Label;
use crate::tests::skips::skipped;
use crate::texture::TextureObject;
use crate::{
    Block, Buffer, BufferLayout, CommandBuffer, CommandBufferError, CommandQueue, Device, Error,
    ExportHandle, HeapRange, HostBytes, IndexClass, MemoryClass, Metrics, PixelFormat, PlaneSpec,
    Region, StorageMode, SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace,
    TextureType, TextureUsage,
};
use ash::vk;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The first texture index a test grants, one more for each run.
const FIRST: u32 = 4800;

/// The side of a heap texture, and the width and height of a texture over a buffer: one
/// 256-byte buffer of an [`Arena`] holds either's texels.
const SIDE: u32 = 8;
const WIDTH: u32 = 16;
const HEIGHT: u32 = 4;
const ROW: u64 = WIDTH as u64 * 4;
const TEXELS: usize = (ROW * HEIGHT as u64) as usize;

/// An exported block's length.
const EXPORT_LEN: u64 = 1 << 16;

/// The recording call a test fails.
#[derive(Clone, Copy, Debug)]
enum Call {
    Begin,
    End,
}

impl Call {
    /// The Vulkan call a loss names.
    fn name(self) -> &'static str {
        match self {
            Call::Begin => "vkBeginCommandBuffer",
            Call::End => "vkEndCommandBuffer",
        }
    }

    /// The device's count of such calls still to fail.
    fn left(self, device: &Device) -> &AtomicU32 {
        let core = device.core();
        match self {
            Call::Begin => &core.stands.fail_record_begins,
            Call::End => &core.stands.fail_record_ends,
        }
    }
}

/// The counts a test compares between a run with a failure and one without, by name.
const COUNTED: [&str; 8] = [
    "barriers",
    "upload_barriers",
    "submit_barriers",
    "other_barriers",
    "heap_moves",
    "external_acquires",
    "external_releases",
    "over_copies",
];

fn counted(m: &Metrics) -> [u64; 8] {
    [
        m.barriers,
        m.upload_barriers,
        m.submit_barriers,
        m.other_barriers,
        m.heap_moves,
        m.external_acquires,
        m.external_releases,
        m.over_copies,
    ]
}

/// What a run of a scenario saw.
struct Ran {
    /// Its work completed as it does with no failure.
    completed: bool,
    /// [`COUNTED`] from just before the run's call to its end.
    counts: [u64; 8],
    /// The retries counted meanwhile.
    retries: u64,
    /// The armed calls still to fail at its end.
    left: u32,
}

impl Ran {
    fn since(
        device: &Device,
        before: &Metrics,
        armed: Option<(Call, u32)>,
        completed: bool,
    ) -> Ran {
        let now = device.counters().metrics();
        let (after, start) = (counted(&now), counted(before));
        Ran {
            completed,
            counts: std::array::from_fn(|at| after[at] - start[at]),
            retries: now.record_retries - before.record_retries,
            left: armed.map_or(0, |(call, _)| call.left(device).load(Relaxed)),
        }
    }
}

/// A scenario: one run on `device`, its resources new, numbered `run`, with `armed` calls failing.
/// None where the device lacks what it needs, said visibly.
type Scenario = fn(&str, &Device, u32, Option<(Call, u32)>) -> Option<Ran>;

fn arm(device: &Device, armed: Option<(Call, u32)>) {
    if let Some((call, times)) = armed {
        call.left(device).store(times, Relaxed);
    }
}

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(8).expect("a queue")
}

/// Commits `command_buffer`, waits for it to complete or end, and answers its error.
fn run(name: &str, command_buffer: &CommandBuffer) -> Option<CommandBufferError> {
    command_buffer.commit().expect("a commit");
    finished(name, command_buffer);
    command_buffer.error()
}

/// The uploads recorded so far go, with a fill of their own, which completes.
fn flush(name: &str, queue: &CommandQueue, arena: &mut Arena) {
    let scratch = arena.buffer();
    let command_buffer = queue.command_buffer().expect("a command buffer");
    fill(&command_buffer, &scratch, 1);
    assert_eq!(run(name, &command_buffer), None, "{name}: the flush");
}

/// No upload holds a call or a texture's move: a submission now begins and ends none but its own.
fn owe_nothing(name: &str, device: &Device) {
    let (entries, _, homes) = device.core().work.pending();
    assert_eq!((entries, homes), (0, 0), "{name}: no upload owed");
}

/// The first handle the device exports. None where it exports none, said visibly.
pub(crate) fn exported(name: &str, device: &Device) -> Option<ExportHandle> {
    let core = device.core();
    let offered = |handle: ExportHandle| {
        core.exports.offers(handle) && (!handle.foreign() || core.exports.foreign)
    };
    let handle = ExportHandle::ALL.into_iter().find(|&h| offered(h));
    if handle.is_none() {
        skipped(name, "exports no handle, so makes no hand-over");
    }
    handle
}

/// An exported block's making: its submission hands it over to the other API, recorded in an
/// upload of its own ([`Ran::completed`]: the wait for it answers `Ok`).
fn making(name: &str, device: &Device, _: u32, armed: Option<(Call, u32)>) -> Option<Ran> {
    let handle = exported(name, device)?;
    let queue = queue(device);
    let mut arena = Arena::new(device);
    flush(name, &queue, &mut arena);
    let (block, _export) = (device.new_exported_block(handle, EXPORT_LEN))
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
    owe_nothing(name, device);
    let before = device.counters().metrics();
    arm(device, armed);
    let completed = block.wait_until_ready().is_ok();
    println!("failed record: {name}: an export of {handle:?}");
    Some(Ran::since(device, &before, armed, completed))
}

/// An exported surface's making, of one plane made in place: as [`making`], after its image's move
/// out of the undefined layout.
fn making_surface(name: &str, device: &Device, _: u32, armed: Option<(Call, u32)>) -> Option<Ran> {
    let handle = exported(name, device)?;
    let queue = queue(device);
    let mut arena = Arena::new(device);
    flush(name, &queue, &mut arena);
    let mut descriptor =
        TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
    descriptor.usage = TextureUsage::SHADER_READ;
    let planes = [PlaneSpec {
        descriptor,
        index: None,
        rows_below: 0,
    }];
    let spec = SurfaceSpec::new(handle, &planes);
    let (surface, export) = (device.new_exported_surface(&spec))
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
    if export.form != SurfaceForm::InPlace {
        skipped(
            name,
            format_args!("a surface of {handle:?} is no image on its own memory"),
        );
        return None;
    }
    owe_nothing(name, device);
    let before = device.counters().metrics();
    arm(device, armed);
    let completed = surface.wait_until_ready().is_ok();
    println!("failed record: {name}: a surface of {handle:?}");
    Some(Ran::since(device, &before, armed, completed))
}

/// A command buffer that fills a buffer over an exported block, made and ready: its submission
/// acquires the block from the other API and releases it back, each hand-over recorded in an
/// upload of its own ([`Ran::completed`]: the command buffer completes).
fn written(name: &str, device: &Device, _: u32, armed: Option<(Call, u32)>) -> Option<Ran> {
    let handle = exported(name, device)?;
    let queue = queue(device);
    let mut arena = Arena::new(device);
    flush(name, &queue, &mut arena);
    let (block, _export) = (device.new_exported_block(handle, EXPORT_LEN))
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
    (block.wait_until_ready())
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: the making: {error}"));
    let buffer = (device.new_buffer(block.id, 0, EXPORT_LEN, None))
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    (encoder.fill_buffer(&buffer, 0..EXPORT_LEN, 0x3c))
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
    encoder.end_encoding();
    owe_nothing(name, device);
    let before = device.counters().metrics();
    arm(device, armed);
    let completed = run(name, &command_buffer).is_none();
    println!("failed record: {name}: a write of an export of {handle:?}");
    Some(Ran::since(device, &before, armed, completed))
}

/// A texture over a Shared buffer at a pitch no linear image takes, in an image of its own, read
/// by a blit alone in a submission whose uploads hold nothing: its copy-in goes in an upload begun
/// for it ([`Ran::completed`]: the blit reads the host's texels).
fn side(name: &str, device: &Device, run_at: u32, armed: Option<(Call, u32)>) -> Option<Ran> {
    let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let pitch = ROW.next_multiple_of(align) + align;
    let len = pitch * u64::from(HEIGHT);
    let block = (device.take_block(MemoryClass::Shared, len))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let buffer = (device.new_buffer(block.id, 0, len, Some(0)))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let index = FIRST + run_at;
    (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
    d.usage = TextureUsage::SHADER_READ;
    let texture = (buffer.new_texture(&d, Some(index), 0, pitch))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    assert!(
        texture.copied_over().is_some(),
        "{name}: an image of its own"
    );
    let queue = queue(device);
    let mut arena = Arena::new(device);
    let out = arena.buffer();
    flush(name, &queue, &mut arena);
    let texels: Vec<u8> = (0..TEXELS)
        .map(|at| (at as u8).wrapping_mul(7) ^ (run_at as u8 + 1))
        .collect();
    let contents = buffer.contents().expect("host bytes");
    for row in 0..u64::from(HEIGHT) {
        let from = (row * ROW) as usize;
        let bytes = &texels[from..from + ROW as usize];
        // SAFETY: the row lies in the buffer, and no command reads it meanwhile.
        unsafe {
            (contents.as_ptr().add((row * pitch) as usize))
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
        };
    }
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    let layout = BufferLayout {
        offset: 0,
        bytes_per_row: ROW,
        bytes_per_image: 0,
    };
    let place = TexturePlace::default();
    (encoder.copy_from_texture_to_buffer(&texture, place, [WIDTH, HEIGHT, 1], &out, layout))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    encoder.end_encoding();
    owe_nothing(name, device);
    let before = device.counters().metrics();
    arm(device, armed);
    let error = run(name, &command_buffer);
    let read = out.contents().expect("host bytes");
    // SAFETY: the buffer holds `TEXELS` bytes, and its command buffer has ended.
    let read = unsafe { std::slice::from_raw_parts(read.as_ptr(), TEXELS) };
    let completed = error.is_none() && read == texels.as_slice();
    Some(Ran::since(device, &before, armed, completed))
}

/// T, a heap texture placed over a heap buffer B's bytes, unmoved, and a buffer of T's texels.
struct Placed {
    _block: Block,
    b: Buffer,
    t: Texture,
    source: Buffer,
}

fn placed(name: &str, device: &Device, arena: &mut Arena) -> Placed {
    let len = MemoryClass::Private.block_len();
    let block = (device.take_block(MemoryClass::Private, len))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let heap = HeapRange {
        block: block.id,
        offset: 0,
        len,
    };
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
    d.storage_mode = StorageMode::Private;
    let fit =
        (device.heap_texture_size_and_align(&d)).unwrap_or_else(|error| panic!("{name}: {error}"));
    let b = (device.new_heap_buffer(heap, 0, fit.size.next_multiple_of(4)))
        .unwrap_or_else(|error| panic!("{name}: B: {error}"));
    let t = (device.new_heap_texture_for_views(&d, heap, 0))
        .unwrap_or_else(|error| panic!("{name}: T: {error}"));
    Placed {
        _block: block,
        b,
        t,
        source: arena.buffer(),
    }
}

/// The layout of T's texels in a buffer.
fn heap_layout() -> BufferLayout {
    BufferLayout {
        offset: 0,
        bytes_per_row: u64::from(SIDE) * 4,
        bytes_per_image: 0,
    }
}

/// A command buffer that fills B and then copies into T, moving T in place, whose submission's
/// calls fail twice for memory: it ends `OutOfMemory`, and the runtime records T's move in its
/// place ([`Ran::completed`]: a later copy out of T, which moves nothing, completes).
fn withdrawn(name: &str, device: &Device, _: u32, armed: Option<(Call, u32)>) -> Option<Ran> {
    let queue = queue(device);
    let mut arena = Arena::new(device);
    let Placed {
        _block,
        b,
        t,
        source,
    } = placed(name, device, &mut arena);
    let out = arena.buffer();
    flush(name, &queue, &mut arena);
    let size = [SIDE, SIDE, 1];
    let failed = queue.command_buffer().expect("a command buffer");
    let mut blit = failed.blit_command_encoder().expect("a blit encoder");
    (blit.fill_buffer(&b, 0..b.length(), 0xa5)).unwrap_or_else(|e| panic!("{name}: {e}"));
    (blit.copy_from_buffer(&source, heap_layout(), size, &t, TexturePlace::default()))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    blit.end_encoding();
    assert_eq!(failed.alias_checks_for_test(), [0], "{name}: no check");
    owe_nothing(name, device);
    let before = device.counters().metrics();
    device.core().stands.fail_submits.store(2, Relaxed);
    arm(device, armed);
    let error = run(name, &failed);
    assert_eq!(
        device.core().stands.fail_submits.load(Relaxed),
        0,
        "{name}: both submit calls failed"
    );
    let mut ran = Ran::since(
        device,
        &before,
        armed,
        error == Some(CommandBufferError::OutOfMemory),
    );
    if ran.completed {
        let later = queue.command_buffer().expect("a command buffer");
        let mut blit = later.blit_command_encoder().expect("a blit encoder");
        (blit.copy_from_texture_to_buffer(&t, TexturePlace::default(), size, &out, heap_layout()))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        blit.end_encoding();
        ran.completed = run(name, &later).is_none();
    }
    Some(ran)
}

/// A command buffer whose first command copies into T, unmoved: a check, which finds T's move
/// owed as the submit thread stages it, recorded in a command buffer ahead of its segment
/// ([`Ran::completed`]: the command buffer completes).
fn staged(name: &str, device: &Device, _: u32, armed: Option<(Call, u32)>) -> Option<Ran> {
    let queue = queue(device);
    let mut arena = Arena::new(device);
    let Placed {
        _block,
        b: _b,
        t,
        source,
    } = placed(name, device, &mut arena);
    flush(name, &queue, &mut arena);
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut blit = command_buffer
        .blit_command_encoder()
        .expect("a blit encoder");
    (blit.copy_from_buffer(
        &source,
        heap_layout(),
        [SIDE, SIDE, 1],
        &t,
        TexturePlace::default(),
    ))
    .unwrap_or_else(|e| panic!("{name}: {e}"));
    blit.end_encoding();
    assert_eq!(
        command_buffer.alias_checks_for_test(),
        [1],
        "{name}: T's check"
    );
    owe_nothing(name, device);
    let before = device.counters().metrics();
    arm(device, armed);
    let completed = run(name, &command_buffer).is_none();
    Some(Ran::since(device, &before, armed, completed))
}

/// Each of `calls` failing once at `scenario`'s site, each in a run of its own: the run completes,
/// the device lives, one retry is counted, and every other count is the one a run with no failure
/// counted.
fn once(test: Label, scenario: Scenario, calls: &[Call]) {
    each_device(test, |name, _, device| {
        let Some(clean) = scenario(name, &device, 0, None) else {
            return;
        };
        assert!(clean.completed, "{name}: the run with no failure completes");
        assert_eq!(clean.retries, 0, "{name}: no retry with no failure");
        for (&call, at) in calls.iter().zip(1..) {
            let ran = scenario(name, &device, at, Some((call, 1))).expect("a run");
            assert_eq!(ran.left, 0, "{name}: {call:?}: the call failed");
            assert_eq!(device.loss(), None, "{name}: {call:?}: the device lives");
            assert!(ran.completed, "{name}: {call:?}: the work completes");
            assert_eq!(ran.retries, 1, "{name}: {call:?}: one retry");
            assert_eq!(
                ran.counts, clean.counts,
                "{name}: {call:?}: the counts of {COUNTED:?} with no failure"
            );
            println!(
                "failed record: {test}: {name}: {call:?} failed once and was recorded again: \
                 record_retries +{}, {COUNTED:?} +{:?} as with no failure",
                ran.retries, ran.counts
            );
        }
    });
}

/// `call` failing twice at `scenario`'s site: the device is lost, and its loss names the call.
/// Where the site records again, its retry takes the second failure, and is not retried: one
/// retry at most. Where it does not, the first failure is the loss, and the second is left or
/// taken by a later recording of the same submission (a release after a failed acquire).
fn twice(test: Label, scenario: Scenario, call: Call) {
    each_device(test, |name, _, device| {
        let Some(ran) = scenario(name, &device, 0, Some((call, 2))) else {
            return;
        };
        assert!(
            ran.retries <= 1,
            "{name}: {call:?}: one retry at most, {} counted ({} failures left)",
            ran.retries,
            ran.left
        );
        assert!(
            !ran.completed,
            "{name}: {call:?}: the work did not complete"
        );
        let loss = device
            .loss()
            .unwrap_or_else(|| panic!("{name}: {call:?}: no loss"));
        assert_eq!(
            (loss.call, loss.result),
            (call.name(), vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            "{name}: {call:?}: the loss"
        );
        println!(
            "failed record: {test}: {name}: {call:?} failed twice: lost at {} {:?}, \
             record_retries +{}",
            loss.call, loss.result, ran.retries
        );
    });
}

/// `call` failing once at `scenario`'s site, which does not record again: the device is lost,
/// its loss naming the call, with no retry counted.
fn lost(test: Label, scenario: Scenario, call: Call) {
    each_device(test, |name, _, device| {
        let Some(ran) = scenario(name, &device, 0, Some((call, 1))) else {
            return;
        };
        assert_eq!(ran.left, 0, "{name}: {call:?}: the call failed");
        assert_eq!(ran.retries, 0, "{name}: {call:?}: no retry");
        assert!(
            !ran.completed,
            "{name}: {call:?}: the work did not complete"
        );
        let loss = device
            .loss()
            .unwrap_or_else(|| panic!("{name}: {call:?}: no loss"));
        assert_eq!(
            (loss.call, loss.result),
            (call.name(), vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            "{name}: {call:?}: the loss"
        );
        println!(
            "failed record: {test}: {name}: {call:?} failed once: lost at {} {:?}, \
             record_retries +{}",
            loss.call, loss.result, ran.retries
        );
    });
}

#[test]
fn a_making_whose_recording_failed_once_records_again() {
    once(Label::FailedRecordMaking, making, &[Call::Begin, Call::End]);
}

#[test]
fn a_surface_s_making_whose_recording_failed_once_records_again() {
    once(
        Label::FailedRecordMakingSurface,
        making_surface,
        &[Call::Begin, Call::End],
    );
}

#[test]
fn hand_overs_whose_recording_failed_once_record_again() {
    once(
        Label::FailedRecordWritten,
        written,
        &[Call::Begin, Call::End],
    );
}

#[test]
fn a_side_upload_whose_begin_failed_once_begins_again() {
    once(Label::FailedRecordSide, side, &[Call::Begin]);
}

/// A side upload whose begin fails once while the block-maker thread is late past any wait for it
/// ([`beside_a_late_maker`]), an allocation of the pool idle: the submit thread has freed it by the
/// time the recording made again completed.
#[test]
fn a_recording_made_again_frees_idle_memory_while_the_block_maker_is_late() {
    each_device(Label::FailedRecordSideLateMaker, |name, _, device| {
        let _stocked = stocked(device.core());
        let class = MemoryClass::Shared;
        let allocation = idle(name, &device, class, 2 * class.block_len());
        let (ran, kept) = beside_a_late_maker(name, &device, || {
            let ran = side(name, &device, 0, Some((Call::Begin, 1)));
            (ran, holds(&device, class, allocation))
        });
        let ran = ran.unwrap_or_else(|| panic!("{name}: the side upload"));
        assert_eq!(
            (ran.completed, ran.retries, ran.left),
            (true, 1, 0),
            "{name}: (completed, retries, begins still to fail)"
        );
        assert!(
            !kept,
            "{name}: the idle allocation kept through the retry, the block-maker thread late"
        );
        println!("failed record: {name}: idle memory freed with the block-maker thread late");
    });
}

#[test]
fn withdrawn_moves_whose_recording_failed_once_record_again() {
    once(
        Label::FailedRecordWithdrawn,
        withdrawn,
        &[Call::Begin, Call::End],
    );
}

#[test]
fn staged_moves_whose_begin_failed_once_lose_the_device() {
    lost(Label::FailedRecordStagedBegin, staged, Call::Begin);
}

#[test]
fn staged_moves_whose_end_failed_once_lose_the_device() {
    lost(Label::FailedRecordStagedEnd, staged, Call::End);
}

#[test]
fn a_making_whose_begin_failed_twice_loses_the_device() {
    twice(Label::FailedRecordMakingBeginTwice, making, Call::Begin);
}

#[test]
fn a_making_whose_end_failed_twice_loses_the_device() {
    twice(Label::FailedRecordMakingEndTwice, making, Call::End);
}

#[test]
fn a_hand_over_whose_begin_failed_twice_loses_the_device() {
    twice(Label::FailedRecordWrittenBeginTwice, written, Call::Begin);
}

#[test]
fn a_hand_over_whose_end_failed_twice_loses_the_device() {
    twice(Label::FailedRecordWrittenEndTwice, written, Call::End);
}

#[test]
fn a_side_upload_whose_begin_failed_twice_loses_the_device() {
    twice(Label::FailedRecordSideBeginTwice, side, Call::Begin);
}

#[test]
fn withdrawn_moves_whose_begin_failed_twice_lose_the_device() {
    twice(
        Label::FailedRecordWithdrawnBeginTwice,
        withdrawn,
        Call::Begin,
    );
}

#[test]
fn withdrawn_moves_whose_end_failed_twice_lose_the_device() {
    twice(Label::FailedRecordWithdrawnEndTwice, withdrawn, Call::End);
}

/// An upload of a host write into a texture, whose end fails once: it is not recorded again, so
/// the device is lost, its loss naming `vkEndCommandBuffer`, with no retry counted.
#[test]
fn an_upload_whose_end_failed_once_loses_the_device() {
    each_device(Label::FailedRecordUploadEnd, |name, _, device| {
        let queue = queue(&device);
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        (device.grant_indices(IndexClass::Texture, FIRST, 1)).expect("a grant");
        let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
        let texture =
            (device.new_texture(&d, Some(FIRST))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let whole = Region {
            origin: [0; 3],
            size: [4, 4, 1],
        };
        let written = [0x5a_u8; 64];
        (texture.replace_region(whole, 0, 0, HostBytes::from(&written[..]), 16, 0))
            .unwrap_or_else(|error| panic!("{name}: a host write: {error}"));
        assert!(device.core().work.pending().0 > 0, "{name}: an upload owed");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &target, 7);
        let before = device.counters().metrics();
        arm(&device, Some((Call::End, 1)));
        let error = run(name, &command_buffer);
        assert_eq!(
            Call::End.left(&device).load(Relaxed),
            0,
            "{name}: the end failed"
        );
        assert!(
            matches!(error, Some(CommandBufferError::DeviceLost { .. })),
            "{name}: {error:?}"
        );
        let loss = device.loss().unwrap_or_else(|| panic!("{name}: no loss"));
        assert_eq!(
            (loss.call, loss.result),
            ("vkEndCommandBuffer", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            "{name}: the loss"
        );
        let retries = device.counters().metrics().record_retries - before.record_retries;
        assert_eq!(retries, 0, "{name}: no retry");
        println!(
            "failed record: {name}: an upload's end failed once: lost at {}",
            loss.call
        );
        drop((command_buffer, texture, target, arena, queue));
    });
}

/// The time given to a wait that a loss is to end, and the most it may take: far under it, and far
/// over what the end of the runtime's work takes.
const GIVEN: Duration = Duration::from_secs(20);
const AT_ONCE: Duration = Duration::from_secs(5);

/// A new texture, whose making's move is an upload not yet submitted, its end made to fail.
fn an_upload_whose_end_fails(name: &str, device: &Device) -> Texture {
    (device.grant_indices(IndexClass::Texture, FIRST, 1)).expect("a grant");
    let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
    let texture =
        (device.new_texture(&d, Some(FIRST))).unwrap_or_else(|error| panic!("{name}: {error}"));
    arm(device, Some((Call::End, 1)));
    texture
}

fn assert_ended(name: &str, device: &Device, began: Instant) {
    let took = began.elapsed();
    let loss = device.loss().unwrap_or_else(|| panic!("{name}: no loss"));
    assert_eq!(loss.call, Call::End.name(), "{name}: the loss");
    assert!(took < AT_ONCE, "{name}: the wait took {took:?}");
    println!("failed record: {name}: a loss the driver knows nothing of ended the wait");
}

#[test]
fn an_idle_wait_ends_at_a_loss_the_driver_knows_nothing_of() {
    each_device(Label::FailedRecordUploadEndWaitIdle, |name, _, device| {
        let texture = an_upload_whose_end_fails(name, &device);
        let began = Instant::now();
        let answer = device.wait_idle(GIVEN);
        assert!(
            matches!(
                answer,
                Err(Error::Vulkan {
                    call: "vkEndCommandBuffer",
                    result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                })
            ),
            "{name}: {answer:?}"
        );
        assert_ended(name, &device, began);
        drop((texture, device));
    });
}

#[test]
fn a_quiesce_ends_at_a_loss_the_driver_knows_nothing_of() {
    each_device(Label::FailedRecordUploadEndQuiesce, |name, _, device| {
        let texture = an_upload_whose_end_fails(name, &device);
        device.core().work.flush();
        let began = Instant::now();
        assert!(device.quiesce(GIVEN), "{name}: the GPU is idle");
        assert_ended(name, &device, began);
        drop((texture, device));
    });
}

/// The submit thread is paused as the upload is flushed, and the stop lets it go: its last pass
/// loses the device.
#[test]
fn a_wait_ends_at_a_loss_the_submit_threads_last_pass_met() {
    each_device(Label::FailedRecordUploadEndStopping, |name, _, device| {
        let core = device.core();
        core.work.pause();
        let texture = an_upload_whose_end_fails(name, &device);
        let value = core.work.flush();
        let began = Instant::now();
        assert!(device.quiesce(GIVEN), "{name}: the GPU is idle");
        assert_ended(name, &device, began);
        let (send, receive) = mpsc::channel();
        let waiter = {
            let device = device.clone();
            std::thread::spawn(move || {
                let core = device.core();
                let _ = send.send(core.done.wait(core, value));
            })
        };
        let answer = (receive.recv_timeout(PATIENCE)).expect("the wait ends");
        waiter.join().expect("the waiter");
        assert!(
            matches!(
                answer,
                Err(Error::Vulkan {
                    result: vk::Result::ERROR_DEVICE_LOST,
                    ..
                })
            ),
            "{name}: {answer:?}"
        );
        drop((texture, device));
    });
}
