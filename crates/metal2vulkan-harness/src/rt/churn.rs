//! The runtime's churn rows ([`OwnRow::ChurnAllDay`], [`OwnRow::ChurnRest`]): every kind of a
//! group made and released together in each iteration, [`ITERATIONS`] or more, and the device's
//! gauges read once it settled and went quiet after the 100th and the 200th, once it settled with
//! no quiet wait at two busy reads, and after its device dropped ([`super::own::run`]), as the
//! matrix's gauge records of the row. The first busy read comes after the first iteration past
//! [`BUSY_EVENTS`] of the device's events since the quiet read after the 200th, 1,280: its 1,024
//! idle events and a margin of 256 ([`BUSY_MARGIN`]), as the row counts them at least (its takes
//! and its command buffers scheduled). The second comes as many iterations past the first, or
//! after the [`ITERATIONS`]th where that is later, and the row ends there. An object kept past an
//! iteration grows a gauge from the 100th to the 200th; one kept past the device's drop leaves a
//! gauge above 0 there; and memory the runtime keeps in use while the program runs grows its
//! allocations in use (`allocations_in_use`) or its parameter ring's blocks (`ring_blocks`) from
//! the first busy read to the second.
//!
//! An iteration commits one command buffer that uses what it made, waits for it, and releases
//! everything it made before the next begins, so a settled read sees only what the device keeps of
//! its own: its caches, bounded, which the first iterations fill. A read waits, at most [`SETTLE`],
//! for no release waiting, no command buffer unretired, no memory given back and not yet freed, and
//! two reads [`STILL`] apart that agree. The runtime keeps idle memory until 1,024 of the device's
//! events have passed since it went idle, which a row's hundred iterations may not reach, and frees
//! it once the device is quiet, nothing in flight and no event for a second: all of it, the staging
//! regions included, but the reserve of a class that holds a block and, while the device holds a
//! block of its memory pool, the first staging region. So the leak reads, after the 100th and the
//! 200th, wait past that second, for no idle memory but what the quiet keeps ([`kept_alone`]), and
//! for no free of the pool's in flight (`Gauges::frees_in_flight`), since an idle allocation leaves
//! the idle bytes as its free begins and `blocks` only as it ends: the memory pool's allocations
//! they read (`blocks`) are those its caches hold, and the reserves and the first staging region
//! the quiet keeps for them. Each also prints what the device holds then, by state, as the row's
//! diagnostics. The busy reads do not wait for idle memory to go. They hold the allocations in use
//! and the ring's blocks, which no time moves, and leave out `blocks`: an idle allocation goes once
//! 250 ms and the events have both passed, so whether one is still idle at a read is a matter of
//! time. Nor is `blocks` read with no wait a record: it counts memory given back and waiting for
//! the block-maker thread, whose pace is the host scheduler's, so the most of it over a span
//! measures how far that thread is behind. The idle rule under activity is held where the idle
//! clock is the test's own, in the runtime's device tests. The row prints, as its diagnostics and
//! no record, the most `blocks` read after each iteration over each half of the iterations past the
//! first busy read to the second, and what the device held, by state, after the first iteration of
//! each half at which it read that most. Memory given back and still not freed when the wait runs
//! out fails the row, naming the gauge and its value; another wait that runs out is named on the
//! row's line and the read taken as it stood.
//!
//! A kind the device does not make (an import, an export or a route it does not offer, a draw it
//! refuses) is left out from the first iteration on, and the row names it with the reason; its
//! gauges are still recorded. The row's first line also gives each of the group's kinds live at
//! the first iteration, before its release: what the iteration made of it.
//!
//! [`OwnRow::ChurnAllDay`]: crate::authored::OwnRow::ChurnAllDay
//! [`OwnRow::ChurnRest`]: crate::authored::OwnRow::ChurnRest

use super::own::{IDLE_EVENTS, QUIET};
use super::{error, named};
use crate::authored::{icb_library_air, library_air, render_library_air};
use crate::plan::{self, Constant};
use crate::run::OwnReport;
use crate::Result;
use ash::vk;
use metal2vulkan_runtime as rt;
use std::alloc::Layout;
use std::ops::Range;
use std::ptr::NonNull;
use std::thread;
use std::time::{Duration, Instant};

/// The iterations after which a churn row reads the gauges once the device is quiet (the leak
/// reads), and the fewest iterations it runs.
const READ_AFTER: [u32; 2] = [100, 200];
const ITERATIONS: u32 = 1200;

/// How many of the device's events past the quiet read after the 200th the first busy read comes
/// after: past the runtime's [`IDLE_EVENTS`] by [`BUSY_MARGIN`], 1,280 in all. The row counts the
/// events (`events`) after each iteration and reads at the first past them; the second busy read
/// comes as many iterations past the first, or after the [`ITERATIONS`]th where that is later.
const BUSY_EVENTS: u64 = IDLE_EVENTS + BUSY_MARGIN;

/// The margin of the first busy read past the idle events: 256, a quarter of them.
const BUSY_MARGIN: u64 = 256;

/// The most iterations a row runs before its first busy read: each iteration commits a command
/// buffer, an event, so the first busy read comes by the 1,481st, and a row that reaches this
/// many fails.
const MOST_BEFORE_BUSY: u32 = 4000;

/// The longest a read waits for the device to settle, and how far apart its two agreeing reads
/// are.
const SETTLE: Duration = Duration::from_secs(10);
const STILL: Duration = Duration::from_millis(20);

/// How far past the quiet time from its start a leak read waits at least, so the block-maker
/// thread's quiet pass has begun: the row's last call came before the read began.
const QUIET_MARGIN: Duration = Duration::from_millis(250);

/// The runtime's first staging region, 16 MiB, which the quiet keeps while the device holds a
/// block of its memory pool.
const FIRST_REGION: u64 = 16 << 20;

/// The side of the rows' targets and textures, in texels.
const SIDE: u32 = 64;

/// A video surface's luma plane, width and height: a coded height that is not a multiple of 16,
/// so the VA-API route lays rows below each plane.
const LUMA: [u32; 2] = [64, 56];

/// The bytes of each import and export.
const BLOCK_LEN: u64 = 64 << 10;

/// The contents [`OwnRow::ChurnRest`](crate::authored::OwnRow::ChurnRest) makes compute pipeline
/// states of in turn: past the 32 stage entries the device keeps, and a divisor of 100, so the
/// device has seen each as often at the 100th iteration as at the 200th.
const CONTENTS: u32 = 40;

/// The commands of each indirect command buffer.
const COMMANDS: u32 = 16;

/// The host's opaque handle.
const OPAQUE: rt::ExportHandle = match cfg!(windows) {
    true => rt::ExportHandle::OpaqueWin32,
    false => rt::ExportHandle::OpaqueFd,
};

/// The gauges a churn row records: the harness's ([`named`]), then the kinds they leave out
/// that the churn rows make.
pub(super) fn recorded(gauges: rt::Gauges) -> Vec<(&'static str, u64)> {
    let mut recorded = named(gauges);
    recorded.extend(kinds(gauges));
    recorded
}

/// The memory pool's allocations in use and the parameter ring's blocks; the kinds the churn rows
/// make that the harness's gauges leave out; the bytes of the preprocess regions executions of
/// indirect command buffers hold, given back as each command buffer completes; and what the device
/// holds back for later: memory given back and not yet freed, command buffers committed and not
/// yet scheduled, the releases behind such a one, and released textures over a Managed buffer
/// whose images wait for their copy back.
fn kinds(g: rt::Gauges) -> [(&'static str, u64); 18] {
    [
        ("allocations_in_use", g.allocations_in_use),
        ("ring_blocks", g.ring_blocks),
        ("imports", g.imports),
        ("exports", g.exports),
        ("surface_imports", g.surface_imports),
        ("surface_buffers", g.surface_buffers),
        ("plane_stand_ins", g.plane_stand_ins),
        ("shadows", g.shadows),
        ("stage_entries", g.stage_entries),
        ("resolve_images", g.resolve_images),
        ("textures_copied_over", g.textures_copied_over),
        ("occlusion_pools", g.occlusion_pools),
        ("indirect_command_buffers", g.indirect_command_buffers),
        ("preprocess_used_bytes", g.preprocess_used_bytes),
        ("unfreed_bytes", g.unfreed_bytes),
        ("unsubmitted_command_buffers", g.unsubmitted_command_buffers),
        ("releases_behind_unsubmitted", g.releases_behind_unsubmitted),
        ("managed_overs_released", g.managed_overs_released),
    ]
}

/// [`recorded`] and the bytes of the idle preprocess regions kept for the next executions, which
/// the first iteration's line shows: a settled read waits for them to fall to zero, as the device
/// goes quiet, so they are no record.
fn shown(gauges: rt::Gauges) -> Vec<(&'static str, u64)> {
    let mut shown = recorded(gauges);
    shown.push(("preprocess_idle_bytes", gauges.preprocess_idle_bytes));
    shown
}

/// The kinds of [`OwnRow::ChurnAllDay`](crate::authored::OwnRow::ChurnAllDay)'s group.
const ALL_DAY: [&str; 8] = [
    "imports",
    "exports",
    "surface_imports",
    "surface_buffers",
    "plane_stand_ins",
    "attachment_views",
    "render_contents",
    "shadows",
];

/// The kinds of [`OwnRow::ChurnRest`](crate::authored::OwnRow::ChurnRest)'s group.
const REST: [&str; 6] = [
    "stage_entries",
    "resolve_images",
    "textures_copied_over",
    "occlusion_pools",
    "indirect_command_buffers",
    "preprocess_idle_bytes",
];

/// [`OwnRow::ChurnAllDay`](crate::authored::OwnRow::ChurnAllDay).
pub(super) fn all_day(device: &rt::Device) -> Result<OwnReport> {
    let mut row = AllDay::new(device)?;
    let made = "a host import and an export, each with a buffer, a video surface of each route \
                with a view of each plane, its buffer and plane 0 kept past it, a pass of a \
                plane beside another colour attachment, two render states, and two targets, one \
                Private and one over a Shared buffer, each drawn into, then read through a \
                texture after a memory barrier";
    let report = churn(device, made, &ALL_DAY, |at| row.iteration(at))?;
    Ok(left_out(report, row.out))
}

/// [`OwnRow::ChurnRest`](crate::authored::OwnRow::ChurnRest).
pub(super) fn rest(device: &rt::Device) -> Result<OwnReport> {
    let mut row = Rest::new(device)?;
    let made = "a compute state of one of 40 contents, a draw under a Counting visibility mode \
                into 4 samples resolved into a texture over a Shared buffer, a texture over an \
                exported block and one in a Shared heap, each read by a blit, and an indirect \
                command buffer executed whole";
    let report = churn(device, made, &REST, |at| row.iteration(at))?;
    Ok(left_out(report, row.out))
}

/// `report` with a line for each kind left out, with its reason.
fn left_out(mut report: OwnReport, out: Vec<String>) -> OwnReport {
    (report.lines).extend(out.into_iter().map(|out| format!("left out: {out}")));
    report
}

/// The iterations of a churn row: `iteration` of each, which makes, uses and releases every
/// object of the row's iteration and gives the gauges it read before its release, then the
/// reads; `made` says what an iteration makes and `group` names the row's kinds.
fn churn(
    device: &rt::Device,
    made: &str,
    group: &[&str],
    mut iteration: impl FnMut(u32) -> Result<Vec<(&'static str, u64)>>,
) -> Result<OwnReport> {
    let mut reads = Vec::new();
    let mut unsettled = Vec::new();
    let mut first = Vec::new();
    // What the device holds at each quiet read, by state.
    let mut held_at = Vec::new();
    // The device's events at the last quiet read, and those past it at each busy read.
    let (mut quiet_at, mut passed) = (events(device), Vec::new());
    // The busy reads' iterations, once the events place the first.
    let mut busy: Option<[u32; 2]> = None;
    // The most allocations (`blocks`) after each iteration of each half of the busy reads' span,
    // and what the device held at the first iteration after which it read that most: printed, no
    // record.
    let mut most = [0u64; 2];
    let mut peaks: [Option<(u32, rt::Gauges, rt::IdleFrees)>; 2] = [None, None];
    let [_, last_quiet] = READ_AFTER;
    let mut at = 0;
    while busy.is_none_or(|[_, busier]| at < busier) {
        at += 1;
        let before = iteration(at)?;
        if at == 1 {
            first = before;
        }
        let quiet = READ_AFTER.contains(&at);
        let busy_read = match busy {
            Some([busy, busier]) => {
                let half = usize::from(at > busy + (busier - busy) / 2);
                let counters = device.counters();
                let gauges = counters.gauges();
                if peaks[half].is_none() || gauges.blocks > most[half] {
                    most[half] = gauges.blocks;
                    let frees = counters.metrics().idle_frees_by_cause;
                    peaks[half] = Some((at, gauges, frees));
                }
                at == busier
            }
            None if at > last_quiet && events(device) - quiet_at > BUSY_EVENTS => {
                busy = Some([at, (2 * at - last_quiet).max(ITERATIONS)]);
                true
            }
            None if at >= MOST_BEFORE_BUSY => {
                return Err(format!(
                    "{} events counted from the last quiet read to iteration {at}, no more than \
                     {BUSY_EVENTS}: no busy read in {MOST_BEFORE_BUSY} iterations",
                    events(device) - quiet_at
                )
                .into());
            }
            None => false,
        };
        if !quiet && !busy_read {
            continue;
        }
        if busy_read {
            passed.push(events(device) - quiet_at);
        }
        let (read, still) = settled(device, quiet);
        if !still {
            // Memory given back and still not freed once the wait ran out fails the row: its
            // read is no settled one.
            let unfreed = device.counters().gauges().unfreed_bytes;
            if unfreed != 0 {
                return Err(format!(
                    "unfreed_bytes {unfreed} after iteration {at}: memory given back and not \
                     freed in {SETTLE:?}"
                )
                .into());
            }
            unsettled.push(at);
        }
        if quiet {
            let counters = device.counters();
            let when = format!("at the quiet read after the {at}th");
            let frees = counters.metrics().idle_frees_by_cause;
            held_at.push(holding(&when, counters.gauges(), frees));
            quiet_at = events(device);
        }
        reads.push(read);
    }
    let [busy, busier] = busy.ok_or("no busy read")?;
    let live = |gauges: &[(&'static str, u64)]| {
        (group.iter())
            .map(|kind| {
                let value = gauges
                    .iter()
                    .find(|(name, _)| name == kind)
                    .map(|(_, v)| *v);
                format!("{kind} {}", value.unwrap_or(0))
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let held = |first: &[(&'static str, u64)], second: &[(&'static str, u64)]| {
        let moved: Vec<String> = (first.iter().zip(second))
            .filter(|((_, at), (_, then))| at != then)
            .map(|((gauge, at), (_, then))| format!("{gauge} {at} -> {then}"))
            .collect();
        match moved.is_empty() {
            true => "every gauge held".to_owned(),
            false => format!("moved: {}", moved.join(", ")),
        }
    };
    let [at, then] = READ_AFTER;
    let half = busy + (busier - busy) / 2;
    let mut lines = vec![
        format!(
            "{busier} iterations, each making and releasing {made}; live in the first before \
             its release: {}",
            live(&first)
        ),
        format!(
            "settled and quiet after the {at}th and the {then}th: {}",
            held(&reads[0], &reads[1])
        ),
        format!(
            "settled with no quiet wait after iteration {busy}, the first past {BUSY_EVENTS} \
             events after the quiet read (the runtime's {IDLE_EVENTS} idle events and a margin \
             of {BUSY_MARGIN}), at {} events, and after iteration {busier}, at {}: {}; the most \
             allocations after each iteration, no record, {} over iterations {} to {half} and {} \
             over {} to {busier}",
            passed[0],
            passed[1],
            held(&reads[2], &reads[3]),
            most[0],
            busy + 1,
            most[1],
            half + 1,
        ),
    ];
    lines.extend(held_at);
    for ((at, gauges, frees), (first, last)) in
        (peaks.into_iter().flatten()).zip([(busy + 1, half), (half + 1, busier)])
    {
        let when = format!("at the most over iterations {first} to {last}, after iteration {at}");
        lines.push(holding(&when, gauges, frees));
    }
    if !unsettled.is_empty() {
        lines.push(format!(
            "not settled in {SETTLE:?} after iterations {unsettled:?}: read as it stood"
        ));
    }
    Ok(OwnReport {
        lines,
        times: Vec::new(),
        metrics: Vec::new(),
        gauges: ["100", "200", "busy1", "busy2"]
            .into_iter()
            .zip(reads)
            .collect(),
    })
}

/// The device's recorded gauges once it settled (the module's docs), and, where `quiet`, went
/// quiet, its idle memory freed: past the quiet time from the read's start, after the row's last
/// call, no idle bytes but what the quiet keeps ([`kept_alone`]), and no free in flight, whose
/// allocation has left the idle bytes while `blocks` still counts it; and whether it did within
/// [`SETTLE`]; past it, the last read. A read that is not `quiet` leaves `blocks` out, so it
/// waits on no idle allocation's free.
fn settled(device: &rt::Device, quiet: bool) -> (Vec<(&'static str, u64)>, bool) {
    let counters = device.counters();
    let since = Instant::now();
    let mut last: Option<Vec<(&'static str, u64)>> = None;
    loop {
        let gauges = counters.gauges();
        let ready = gauges.releases_waiting == 0
            && gauges.command_buffers == 0
            && gauges.unfreed_bytes == 0
            && (!quiet
                || (since.elapsed() > QUIET + QUIET_MARGIN
                    && kept_alone(&gauges)
                    && gauges.frees_in_flight == 0));
        let read: Vec<(&'static str, u64)> = (recorded(gauges).into_iter())
            .filter(|&(gauge, _)| quiet || gauge != "blocks")
            .collect();
        if ready && last.as_ref() == Some(&read) {
            return (read, true);
        }
        if since.elapsed() > SETTLE {
            return (read, false);
        }
        last = ready.then_some(read);
        thread::sleep(STILL);
    }
}

/// Whether the device's idle memory, read once it is quiet with no free in flight, is what the
/// runtime's quiet keeps alone: of each class, its reserve where the class holds a block (its
/// allocations' bytes past its idle bytes) and none where it holds none; the first staging region
/// at most, [`FIRST_REGION`], where the device holds a block of its memory pool
/// (`Gauges::allocations_in_use`), and none where it holds none; and no idle preprocess region.
fn kept_alone(g: &rt::Gauges) -> bool {
    let class = |allocation: u64, idle: u64, reserve: u64| {
        idle == if allocation > idle { reserve } else { 0 }
    };
    let held = g.allocations_in_use > 0;
    class(
        g.shared_allocation_bytes,
        g.shared_idle_bytes,
        g.shared_reserve_bytes,
    ) && class(
        g.private_allocation_bytes,
        g.private_idle_bytes,
        g.private_reserve_bytes,
    ) && g.staging_bytes <= if held { FIRST_REGION } else { 0 }
        && g.preprocess_idle_bytes == 0
}

/// What the device held `when`, by state, from its gauges `g` and its idle frees so far `frees`:
/// the memory pool's allocations in use, and its idle bytes of each class with the reserves among
/// them; the parameter ring's blocks; the other allocations `blocks` counts that a gauge names;
/// what is in flight, memory given back and not yet freed among it; and the pool's idle
/// allocations freed so far, by cause. The row's diagnostics: no record.
fn holding(when: &str, g: rt::Gauges, frees: rt::IdleFrees) -> String {
    format!(
        "held {when}: blocks {}: pool allocations in use {} (Shared \
         {} bytes, Private {} bytes), idle bytes Shared {} and Private {} (reserves {} and {}), \
         ring blocks {}, imports {}, exports {}, surface imports {}; texture blocks {} bytes \
         held and {} placed, Private units {}, textures' own {} bytes, preprocess {} bytes used \
         and {} idle, staging {} bytes; in flight: command buffers {}, unsubmitted {}, releases \
         waiting {}, unfreed {} bytes, frees {}; idle frees passed over {}, quiet {}, short of \
         memory {}, spilled {}, over the long bound {}",
        g.blocks,
        g.allocations_in_use,
        g.shared_allocation_bytes,
        g.private_allocation_bytes,
        g.shared_idle_bytes,
        g.private_idle_bytes,
        g.shared_reserve_bytes,
        g.private_reserve_bytes,
        g.ring_blocks,
        g.imports,
        g.exports,
        g.surface_imports,
        g.texture_block_held_bytes,
        g.texture_block_bytes,
        g.private_units,
        g.texture_own_bytes,
        g.preprocess_used_bytes,
        g.preprocess_idle_bytes,
        g.staging_bytes,
        g.command_buffers,
        g.unsubmitted_command_buffers,
        g.releases_waiting,
        g.unfreed_bytes,
        g.frees_in_flight,
        frees.passed_over,
        frees.quiet,
        frees.short_of_memory,
        frees.spilled,
        frees.over_bound,
    )
}

/// The device's events so far, at least: its takes of blocks (`Metrics::takes`) and its command
/// buffers scheduled (`Metrics::commit_to_scheduled`), each one committed. Its copies' spans of
/// the staging region are events too, and are left out.
fn events(device: &rt::Device) -> u64 {
    let metrics = device.counters().metrics();
    metrics.takes.count + metrics.commit_to_scheduled.iter().sum::<u64>()
}

/// `result`'s value, or `None` where the device refuses it with an error `skips` takes, its
/// reason pushed onto `out` as `what`'s; any other error is the row's.
fn or_out<T>(
    result: std::result::Result<T, rt::Error>,
    skips: impl Fn(&rt::Error) -> bool,
    out: &mut Vec<String>,
    what: &str,
) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(why) if skips(&why) => {
            out.push(format!("{what}: {why}"));
            Ok(None)
        }
        Err(why) => Err(error(why)),
    }
}

/// A handle the device does not export, or whose memory type an export's use does not take.
fn not_exported(why: &rt::Error) -> bool {
    matches!(
        why,
        rt::Error::Limit(rt::Limit::NoExport { .. } | rt::Limit::ExportType { .. })
    )
}

/// The first handle `device` exports a block of, of the three the runtime has.
fn export_handle(device: &rt::Device) -> Result<Option<rt::ExportHandle>> {
    let handles = [
        rt::ExportHandle::OpaqueFd,
        rt::ExportHandle::DmaBuf,
        rt::ExportHandle::OpaqueWin32,
    ];
    for handle in handles {
        match device.new_exported_block(handle, BLOCK_LEN) {
            Ok(_) => return Ok(Some(handle)),
            Err(why) if not_exported(&why) => {}
            Err(why) => return Err(error(why)),
        }
    }
    Ok(None)
}

/// A Shared buffer of `bytes`, in a block of its own.
fn shared(device: &rt::Device, bytes: &[u8]) -> Result<(rt::Buffer, rt::Block)> {
    let len = bytes.len() as u64;
    let block = (device.take_block(rt::MemoryClass::Shared, len)).map_err(error)?;
    let buffer = (device.new_buffer(block.id, 0, len, None)).map_err(error)?;
    let contents = buffer
        .contents()
        .ok_or("a Shared buffer with no contents")?;
    // SAFETY: the buffer's `len` bytes, which no command uses yet.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len()) };
    Ok((buffer, block))
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The vertex function's positions (one triangle over the whole target, `float2`s) and colours.
fn triangle(device: &rt::Device) -> Result<[(rt::Buffer, rt::Block); 2]> {
    let mut positions = vec![-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    positions.resize(8, 0.0);
    let colors = [[0.0, 1.0, 0.0, 1.0]; 3].concat();
    Ok([
        shared(device, &floats(&positions))?,
        shared(device, &floats(&colors))?,
    ])
}

/// A render pipeline state of `colored_vertex` and `fragment` of `library` into one `RGBA8Unorm`
/// attachment of `samples` samples, its main pipelines finished.
fn render_state(
    device: &rt::Device,
    library: &rt::Library,
    fragment: &str,
    samples: u32,
) -> Result<rt::RenderPipelineState> {
    let function = |name| -> Result<rt::StageSource> {
        Ok(rt::StageSource::Function(rt::FunctionDescriptor::new(
            library.function(name)?,
        )))
    };
    let mut d = rt::RenderPipelineDescriptor::new(function("colored_vertex")?);
    d.fragment = Some(function(fragment)?);
    d.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(
        rt::PixelFormat::RGBA8Unorm,
    ));
    d.raster_sample_count = samples;
    let state = (device.new_render_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])))
        .map_err(error)?;
    state.finish_pipeline().map_err(error)?;
    Ok(state)
}

/// A `SIDE` by `SIDE` `RGBA8Unorm` texture of `usage` and `storage`.
fn texture_descriptor(usage: rt::TextureUsage, storage: rt::StorageMode) -> rt::TextureDescriptor {
    let mut d = rt::TextureDescriptor::new(
        rt::TextureType::Type2D,
        rt::PixelFormat::RGBA8Unorm,
        SIDE,
        SIDE,
    );
    d.usage = usage;
    d.storage_mode = storage;
    d
}

/// A pass whose colour attachment `at` clears `texture` and stores it.
fn attach(pass: &mut rt::RenderPassDescriptor, at: usize, texture: &rt::Texture) {
    let c = &mut pass.color_attachments[at];
    c.texture = Some(texture.clone());
    c.load_action = rt::LoadAction::Clear;
    c.store_action = rt::StoreAction::Store;
}

/// The pitch of a `SIDE` texels wide `RGBA8Unorm` texture over a Shared buffer: its row rounded
/// up to the device's minimum linear texture alignment, so the device's linear image takes it in
/// place where its format and usage do.
fn linear_pitch(device: &rt::Device) -> Result<u64> {
    let alignment =
        (device.minimum_linear_texture_alignment(rt::PixelFormat::RGBA8Unorm)).map_err(error)?;
    Ok(u64::from(SIDE * 4).next_multiple_of(alignment))
}

/// `command_buffer` committed, waited for and completed.
fn completed(command_buffer: &rt::CommandBuffer) -> Result<()> {
    command_buffer.commit().map_err(error)?;
    command_buffer.wait_until_completed().map_err(error)?;
    match command_buffer.status() {
        rt::CommandBufferStatus::Completed => Ok(()),
        status => Err(format!("a command buffer ended {status:?}").into()),
    }
}

/// The texture indices a row hands out, each once: the whole class, granted.
struct Indices(Range<u32>);

impl Indices {
    fn granted(device: &rt::Device) -> Result<Indices> {
        let class = rt::IndexClass::Texture;
        let range = class.range();
        (device.grant_indices(class, range.start, range.end - range.start)).map_err(error)?;
        Ok(Indices(range))
    }

    fn next(&mut self) -> Result<u32> {
        (self.0.next()).ok_or_else(|| "the texture indices ran out".into())
    }
}

/// An import of host memory of `layout`, a nonzero size at a multiple of the device's
/// alignment, freed by the import's release once the device freed its memory.
fn import_host(device: &rt::Device, layout: Layout) -> std::result::Result<rt::Block, rt::Error> {
    let len = layout.size() as u64;
    // SAFETY: a layout of a nonzero size.
    let Some(pointer) = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }) else {
        std::alloc::handle_alloc_error(layout);
    };
    let at = pointer.as_ptr() as usize;
    // SAFETY: an allocation of `layout`, which nothing else uses, freed once.
    let free = move || unsafe { std::alloc::dealloc(at as *mut u8, layout) };
    // SAFETY: the bytes are the allocation's, mapped readable and writable until the release
    // frees them; where the import fails they are the row's again, and freed here.
    match unsafe { device.import_host_memory(pointer, len, Some(Box::new(free))) } {
        Ok((block, _)) => Ok(block),
        Err(why) => {
            free();
            Err(why)
        }
    }
}

/// The host memory of an import: [`BLOCK_LEN`] rounded up to the device's
/// `minImportedHostPointerAlignment`, at a multiple of it, where it enables
/// `VK_EXT_external_memory_host`.
fn host_layout(device: &rt::Device) -> Result<Option<Layout>> {
    let name = ash::ext::external_memory_host::NAME;
    if !device.extensions().iter().any(|n| n.as_c_str() == name) {
        return Ok(None);
    }
    let raw = device.raw();
    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    {
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
        // SAFETY: the physical device is the instance's, and its device enables the extension
        // the chained structure is of.
        unsafe {
            (raw.instance).get_physical_device_properties2(raw.physical_device, &mut properties)
        };
    }
    let alignment = host.min_imported_host_pointer_alignment.max(1);
    let len = BLOCK_LEN.next_multiple_of(alignment);
    Ok(Some(Layout::from_size_align(
        len as usize,
        alignment as usize,
    )?))
}

/// A decoder's route of a video surface, as the replay player's `--video-handle` plays it: its
/// handle and the layout the product passes for it.
#[derive(Clone, Copy)]
struct Route {
    name: &'static str,
    handle: rt::ExportHandle,
}

const ROUTES: [Route; 2] = [
    Route {
        name: "the dma-buf route",
        handle: rt::ExportHandle::DmaBuf,
    },
    Route {
        name: "the opaque route",
        handle: OPAQUE,
    },
];

impl Route {
    /// The pitch multiple, the start multiple, and each plane's rows below it for a luma of
    /// `height` rows and a chroma of `chroma`: a VA-API import's for the dma-buf (each plane
    /// holding the coded picture's rows, the luma's height rounded up to 16 and the chroma half
    /// that), NVIDIA's for the opaque handle.
    fn layout(self, height: u32, chroma: u32) -> (u64, u64, [u32; 2]) {
        match self.handle {
            rt::ExportHandle::DmaBuf => {
                let rows = height.next_multiple_of(16);
                (256, 256, [rows - height, (rows / 2).saturating_sub(chroma)])
            }
            _ => (4, 1, [0, 0]),
        }
    }

    /// A two-plane 4:2:0 8-bit surface of [`LUMA`] (`R8Unorm` and `RG8Unorm` planes, the chroma
    /// half the luma, rounded up), its planes of `usage`, at no index of their own.
    fn surface(
        self,
        device: &rt::Device,
        usage: rt::TextureUsage,
    ) -> std::result::Result<(rt::Surface, rt::SurfaceExport), rt::Error> {
        let chroma = LUMA.map(|side| side.div_ceil(2));
        let (pitch_multiple, start_multiple, rows_below) = self.layout(LUMA[1], chroma[1]);
        let extents = [LUMA, chroma];
        let specs: [rt::PlaneSpec; 2] = std::array::from_fn(|at| {
            let [w, h] = extents[at];
            let mut descriptor =
                rt::TextureDescriptor::new(rt::TextureType::Type2D, VIDEO_FORMATS[at], w, h);
            descriptor.usage = usage;
            rt::PlaneSpec {
                descriptor,
                index: None,
                rows_below: rows_below[at],
            }
        });
        device.new_exported_surface(&rt::SurfaceSpec {
            handle: self.handle,
            pitch_multiple,
            start_multiple,
            planes: &specs,
        })
    }
}

/// A video surface's plane formats.
const VIDEO_FORMATS: [rt::PixelFormat; 2] = [rt::PixelFormat::R8Unorm, rt::PixelFormat::RG8Unorm];

/// A video surface's plane usage: shader read and write, in place or in the copy form.
const VIDEO_USAGE: rt::TextureUsage =
    rt::TextureUsage::SHADER_READ.union(rt::TextureUsage::SHADER_WRITE);

/// A route the device exports, with whether its buffer in place is made.
struct Video {
    route: Route,
    buffer: bool,
}

impl Video {
    /// The route's surface made once, or `None` with the reason in `out`.
    fn probe(device: &rt::Device, route: Route, out: &mut Vec<String>) -> Result<Option<Video>> {
        let made = route.surface(device, VIDEO_USAGE);
        let what = format!("{}'s video surfaces", route.name);
        let Some((surface, _export)) = or_out(made, not_exported, out, &what)? else {
            return Ok(None);
        };
        let what = format!("{}'s surface buffers", route.name);
        let not_taken = |why: &rt::Error| {
            matches!(
                why,
                rt::Error::Limit(rt::Limit::NoImport { .. } | rt::Limit::ExportType { .. })
            )
        };
        let buffer = or_out(surface.buffer(), not_taken, out, &what)?.is_some();
        Ok(Some(Video { route, buffer }))
    }
}

/// What [`all_day`] makes its iterations of.
struct AllDay<'a> {
    device: &'a rt::Device,
    library: rt::Library,
    queue: rt::CommandQueue,
    indices: Indices,
    vertices: [(rt::Buffer, rt::Block); 2],
    /// A Shared buffer the video planes are copied into.
    scratch: (rt::Buffer, rt::Block),
    /// The pitch of a target over a Shared buffer ([`linear_pitch`]).
    pitch: u64,
    host: Option<Layout>,
    export: Option<rt::ExportHandle>,
    videos: Vec<Video>,
    /// Whether the opaque handle's surface of two `RGBA8Unorm` planes is made.
    planes: bool,
    /// Whether the device draws a pass's attachment read through a texture.
    reads: bool,
    out: Vec<String>,
}

impl<'a> AllDay<'a> {
    fn new(device: &'a rt::Device) -> Result<AllDay<'a>> {
        let library = rt::Library::from_air(&render_library_air()?)?;
        let mut out = Vec::new();
        let host = match host_layout(device)? {
            Some(layout) => {
                let made = import_host(device, layout);
                let no_import =
                    |why: &rt::Error| matches!(why, rt::Error::Limit(rt::Limit::NoImport { .. }));
                or_out(made, no_import, &mut out, "imports")?.map(|_| layout)
            }
            None => {
                out.push("imports: the device enables no VK_EXT_external_memory_host".to_owned());
                None
            }
        };
        let export = export_handle(device)?;
        if export.is_none() {
            out.push("exports: the device exports no handle".to_owned());
        }
        let mut videos = Vec::new();
        for route in ROUTES {
            videos.extend(Video::probe(device, route, &mut out)?);
        }
        let planes = or_out(
            stand_in_surface(device),
            not_exported,
            &mut out,
            "plane stand-ins (the opaque handle's surface of RGBA8Unorm planes)",
        )?
        .is_some();
        Ok(AllDay {
            device,
            queue: device.new_command_queue(1).map_err(error)?,
            indices: Indices::granted(device)?,
            vertices: triangle(device)?,
            scratch: shared(device, &[0; 8 << 10])?,
            pitch: linear_pitch(device)?,
            library,
            host,
            export,
            videos,
            planes,
            reads: true,
            out,
        })
    }

    fn iteration(&mut self, _at: u32) -> Result<Vec<(&'static str, u64)>> {
        let device = self.device;
        let import = match self.host {
            Some(layout) => {
                let block = import_host(device, layout).map_err(error)?;
                let len = layout.size() as u64;
                let buffer = (device.new_buffer(block.id, 0, len, None)).map_err(error)?;
                Some((buffer, block, len))
            }
            None => None,
        };
        let export = match self.export {
            Some(handle) => {
                let (block, export) =
                    (device.new_exported_block(handle, BLOCK_LEN)).map_err(error)?;
                let buffer = (device.new_buffer(block.id, 0, BLOCK_LEN, None)).map_err(error)?;
                Some((buffer, block, export))
            }
            None => None,
        };
        let plain = render_state(device, &self.library, "colored_fragment", 1)?;
        let own = render_state(device, &self.library, "own_pixel_fragment", 1)?;
        let usage = rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ;
        let private = rt::StorageMode::Private;
        let target = device.new_texture(
            &texture_descriptor(usage, private),
            Some(self.indices.next()?),
        );
        let target = target.map_err(error)?;
        // A target in place over a Shared buffer, where the device's linear image takes it: an
        // image of no feedback usage, whose reads through a texture go through its shadow.
        let len = self.pitch * u64::from(SIDE);
        let (under, under_block) = shared(device, &vec![0; len as usize])?;
        let over = under.new_texture(
            &texture_descriptor(usage, rt::StorageMode::Shared),
            Some(self.indices.next()?),
            0,
            self.pitch,
        );
        let over = over.map_err(error)?;
        // The videos: each surface ready, a picture landed, a view of each plane at an index.
        let mut videos = Vec::new();
        for video in &self.videos {
            let (surface, export) = (video.route.surface(device, VIDEO_USAGE)).map_err(error)?;
            surface.wait_until_ready().map_err(error)?;
            surface.external_writes_done().map_err(error)?;
            let buffer = match video.buffer {
                true => Some(surface.buffer().map_err(error)?),
                false => None,
            };
            let mut views = Vec::new();
            for (plane, format) in surface.planes().iter().zip(VIDEO_FORMATS) {
                let index = Some(self.indices.next()?);
                let kind = rt::TextureType::Type2D;
                views.push(
                    (plane.new_texture_view(format, kind, 0..1, 0..1, index)).map_err(error)?,
                );
            }
            let kept = surface.planes()[0].clone();
            videos.push((surface, export, buffer, views, kept));
        }
        let planes = match self.planes {
            true => Some(stand_in_surface(device).map_err(error)?),
            false => None,
        };
        let other = device.new_texture_for_views(&texture_descriptor(
            rt::TextureUsage::RENDER_TARGET,
            private,
        ));
        let other = other.map_err(error)?;
        let command_buffer = self.queue.command_buffer().map_err(error)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(error)?;
        for (buffer, len) in (import.iter().map(|(buffer, _, len)| (buffer, *len)))
            .chain(export.iter().map(|(buffer, ..)| (buffer, BLOCK_LEN)))
        {
            (blit.fill_buffer(buffer, 0..len, 0x5a)).map_err(error)?;
        }
        // Each plane's extent and texel bytes.
        let planes_of = [(LUMA, 1), (LUMA.map(|side| side.div_ceil(2)), 2)];
        for (_, _, _, views, _) in &videos {
            for (view, ([width, height], texel)) in views.iter().zip(planes_of) {
                let row = u64::from(width * texel);
                let from = rt::TexturePlace {
                    slice: 0,
                    level: 0,
                    origin: [0; 3],
                };
                let layout = rt::BufferLayout {
                    offset: 0,
                    bytes_per_row: row,
                    bytes_per_image: row * u64::from(height),
                };
                let size = [width, height, 1];
                (blit.copy_from_texture_to_buffer(view, from, size, &self.scratch.0, layout))
                    .map_err(error)?;
            }
        }
        blit.end_encoding();
        // Each target drawn into, then read through a texture after a memory barrier.
        for target in [&target, &over] {
            self.draw_and_read(&command_buffer, target, [&plain, &own])?;
        }
        // A plane beside another colour attachment.
        if let Some((surface, _)) = &planes {
            let mut pass = rt::RenderPassDescriptor::default();
            attach(&mut pass, 0, &surface.planes()[0]);
            attach(&mut pass, 1, &other);
            let encoder = (command_buffer.render_command_encoder(&pass)).map_err(error)?;
            encoder.end_encoding();
        }
        completed(&command_buffer)?;
        drop(command_buffer);
        let before = shown(device.counters().gauges());
        // Each surface goes before the plane kept past it and the views of its planes.
        for (surface, export, buffer, views, kept) in videos {
            drop((buffer, surface, export));
            drop((kept, views));
        }
        drop((planes, other, target, over, under, under_block));
        drop((plain, own, import, export));
        Ok(before)
    }

    /// A pass into `target` that draws with `plain`, then, after a memory barrier, with `own`,
    /// reading `target` through a texture at its own pixel. A device that refuses the read leaves
    /// it out from then on.
    fn draw_and_read(
        &mut self,
        command_buffer: &rt::CommandBuffer,
        target: &rt::Texture,
        [plain, own]: [&rt::RenderPipelineState; 2],
    ) -> Result<()> {
        let mut pass = rt::RenderPassDescriptor::default();
        attach(&mut pass, 0, target);
        let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(error)?;
        let [(positions, _), (colors, _)] = &self.vertices;
        (encoder.set_render_pipeline_state(plain)).map_err(error)?;
        (encoder.set_vertex_buffer(Some(positions), 0, 0)).map_err(error)?;
        (encoder.set_vertex_buffer(Some(colors), 0, 1)).map_err(error)?;
        (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 3, 1, 0)).map_err(error)?;
        if self.reads {
            encoder.memory_barrier().map_err(error)?;
            (encoder.set_render_pipeline_state(own)).map_err(error)?;
            (encoder.set_fragment_texture(Some(target), 0)).map_err(error)?;
            let read = encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 3, 1, 0);
            let refused = |why: &rt::Error| {
                matches!(
                    why,
                    rt::Error::Unsupported(rt::Gap::Draw {
                        kind: rt::DrawKind::AttachmentRead
                    })
                )
            };
            let what = "shadows (a draw reading its own attachment through a texture)";
            self.reads = or_out(read, refused, &mut self.out, what)?.is_some();
        }
        encoder.end_encoding();
        Ok(())
    }
}

/// The plane stand-ins' surface, the runtime's device tests': two `SIDE` by `SIDE`
/// `RGBA8Unorm` planes of render target and shader read usage, of the host's opaque handle,
/// each directly below the one before.
fn stand_in_surface(
    device: &rt::Device,
) -> std::result::Result<(rt::Surface, rt::SurfaceExport), rt::Error> {
    let specs = [0; 2].map(|_| {
        let mut descriptor = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            rt::PixelFormat::RGBA8Unorm,
            SIDE,
            SIDE,
        );
        descriptor.usage = rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ;
        rt::PlaneSpec {
            descriptor,
            index: None,
            rows_below: 0,
        }
    });
    device.new_exported_surface(&rt::SurfaceSpec {
        handle: OPAQUE,
        pitch_multiple: 4,
        start_multiple: 1,
        planes: &specs,
    })
}

/// What [`rest`] makes its iterations of.
struct Rest<'a> {
    device: &'a rt::Device,
    authored: rt::Library,
    /// `colored_vertex` and `colored_fragment` into 4 samples.
    four: rt::RenderPipelineState,
    queue: rt::CommandQueue,
    indices: Indices,
    vertices: [(rt::Buffer, rt::Block); 2],
    /// The visibility result buffer.
    visibility: (rt::Buffer, rt::Block),
    /// A Shared buffer the texture over an exported block is copied into.
    scratch: (rt::Buffer, rt::Block),
    /// The pitch of the texture over a Shared buffer ([`linear_pitch`]).
    pitch: u64,
    export: Option<rt::ExportHandle>,
    /// The size and alignment of [`heap_texture`] in a Shared heap, where the device places
    /// one.
    shared_heap: Option<rt::SizeAndAlign>,
    /// The state the indirect command buffers' executions draw with, where the device makes
    /// them: `icb_indexed_vertex` and `icb_indexed_fragment` of the owned fixture
    /// `engine/icb_merged_indexed.ll` into an `RGBA32Uint` target, made for indirect command
    /// buffers.
    indirect: Option<rt::RenderPipelineState>,
    out: Vec<String>,
}

impl<'a> Rest<'a> {
    fn new(device: &'a rt::Device) -> Result<Rest<'a>> {
        let render = rt::Library::from_air(&render_library_air()?)?;
        let mut out = Vec::new();
        let export = export_handle(device)?;
        if export.is_none() {
            out.push(
                "textures copied over (over an exported block): the device exports no handle"
                    .to_owned(),
            );
        }
        let extension = |why: &rt::Error| {
            matches!(
                why,
                rt::Error::Unsupported(rt::Gap::IndirectCommandBuffers {
                    kind: rt::IndirectCommandsKind::Extension
                })
            )
        };
        let what = "indirect command buffers";
        let indirect = match or_out(indirect(device), extension, &mut out, what)? {
            Some(_) => Some(indirect_state(device)?),
            None => None,
        };
        let not_placed =
            |why: &rt::Error| matches!(why, rt::Error::Unsupported(rt::Gap::HeapTexture { .. }));
        let placed = shared_heap_fit(device);
        let what = "a texture in a Shared heap";
        let shared_heap = or_out(placed, not_placed, &mut out, what)?;
        Ok(Rest {
            device,
            authored: rt::Library::from_air(&library_air()?)?,
            four: render_state(device, &render, "colored_fragment", 4)?,
            queue: device.new_command_queue(1).map_err(error)?,
            indices: Indices::granted(device)?,
            vertices: triangle(device)?,
            visibility: shared(device, &[0; 8])?,
            scratch: shared(device, &[0; (SIDE * SIDE * 4) as usize])?,
            pitch: linear_pitch(device)?,
            export,
            shared_heap,
            indirect,
            out,
        })
    }

    fn iteration(&mut self, at: u32) -> Result<Vec<(&'static str, u64)>> {
        let device = self.device;
        // A compute state of content `at % CONTENTS`: `signed_zero_products` of its own
        // constants.
        let value = (at % CONTENTS) as f32 + 1.0;
        let constants: Vec<Constant> = [(0, value), (1, -value)]
            .into_iter()
            .map(|(index, value): (u32, f32)| Constant {
                index,
                // `MTLDataTypeFloat`.
                data_type: 3,
                value: value.to_le_bytes().to_vec(),
            })
            .collect();
        let mut function =
            rt::FunctionDescriptor::new(self.authored.function("signed_zero_products")?);
        function.constants = plan::values(&constants)?;
        function.specialized = true;
        let d = rt::ComputePipelineDescriptor::new(rt::StageSource::Function(function));
        let kernel = (device
            .new_compute_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])))
        .map_err(error)?;
        kernel.finish_pipeline().map_err(error)?;
        // A target of 4 samples, resolved into a texture over a Shared buffer.
        let private = rt::StorageMode::Private;
        let mut samples = texture_descriptor(rt::TextureUsage::RENDER_TARGET, private);
        samples.texture_type = rt::TextureType::Type2DMultisample;
        samples.sample_count = 4;
        let samples = device.new_texture_for_views(&samples).map_err(error)?;
        let len = self.pitch * u64::from(SIDE);
        let (under, under_block) = shared(device, &vec![0; len as usize])?;
        let over = (under.new_texture(
            &texture_descriptor(rt::TextureUsage::SHADER_READ, rt::StorageMode::Shared),
            Some(self.indices.next()?),
            0,
            self.pitch,
        ))
        .map_err(error)?;
        // A texture over an exported block, held in an image of its own.
        let copied = match self.export {
            Some(handle) => {
                let (block, export) =
                    (device.new_exported_block(handle, BLOCK_LEN)).map_err(error)?;
                let buffer = (device.new_buffer(block.id, 0, BLOCK_LEN, None)).map_err(error)?;
                let texture = (buffer.new_texture(
                    &texture_descriptor(rt::TextureUsage::SHADER_READ, private),
                    Some(self.indices.next()?),
                    0,
                    u64::from(SIDE * 4),
                ))
                .map_err(error)?;
                Some((texture, buffer, block, export))
            }
            None => None,
        };
        // A texture in a heap of a Shared block of its own, which starts at a multiple of its
        // length rounded up to a power of two, so at the texture's alignment.
        let in_heap = match self.shared_heap {
            Some(fit) => {
                let len = fit.size.max(fit.align);
                let block = (device.take_block(rt::MemoryClass::Shared, len)).map_err(error)?;
                let heap = rt::HeapRange {
                    block: block.id,
                    offset: 0,
                    len,
                };
                let index = Some(self.indices.next()?);
                let texture =
                    (device.new_heap_texture(&heap_texture(), index, heap, 0)).map_err(error)?;
                Some((texture, block))
            }
            None => None,
        };
        // An indirect command buffer, its commands as the next commit resets them (each drawing
        // nothing), executed whole into a target of its own.
        let commands = match &self.indirect {
            Some(state) => {
                let commands = indirect(device).map_err(error)?;
                let target = device.new_texture_for_views(&indirect_target());
                Some((commands, target.map_err(error)?, state))
            }
            None => None,
        };
        let command_buffer = self.queue.command_buffer().map_err(error)?;
        let mut pass = rt::RenderPassDescriptor::default();
        attach(&mut pass, 0, &samples);
        pass.color_attachments[0].store_action = rt::StoreAction::MultisampleResolve;
        pass.color_attachments[0].resolve_texture = Some(over.clone());
        pass.visibility_result_buffer = Some(self.visibility.0.clone());
        let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(error)?;
        let [(positions, _), (colors, _)] = &self.vertices;
        (encoder.set_render_pipeline_state(&self.four)).map_err(error)?;
        (encoder.set_vertex_buffer(Some(positions), 0, 0)).map_err(error)?;
        (encoder.set_vertex_buffer(Some(colors), 0, 1)).map_err(error)?;
        let counting = rt::VisibilityResultMode::Counting;
        (encoder.set_visibility_result_mode(counting, 0)).map_err(error)?;
        (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 3, 1, 0)).map_err(error)?;
        encoder.end_encoding();
        if let Some((commands, target, state)) = &commands {
            let mut pass = rt::RenderPassDescriptor::default();
            attach(&mut pass, 0, target);
            let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(error)?;
            (encoder.set_render_pipeline_state(state)).map_err(error)?;
            (encoder.execute_commands_in_buffer(commands, 0..COMMANDS)).map_err(error)?;
            encoder.end_encoding();
        }
        let read = [
            copied.as_ref().map(|c| &c.0),
            in_heap.as_ref().map(|h| &h.0),
        ];
        if read.iter().any(Option::is_some) {
            let mut blit = command_buffer.blit_command_encoder().map_err(error)?;
            let row = u64::from(SIDE * 4);
            let from = rt::TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            };
            let layout = rt::BufferLayout {
                offset: 0,
                bytes_per_row: row,
                bytes_per_image: row * u64::from(SIDE),
            };
            let size = [SIDE, SIDE, 1];
            for texture in read.into_iter().flatten() {
                (blit.copy_from_texture_to_buffer(texture, from, size, &self.scratch.0, layout))
                    .map_err(error)?;
            }
            blit.end_encoding();
        }
        completed(&command_buffer)?;
        drop(command_buffer);
        let before = shown(device.counters().gauges());
        drop((
            commands,
            copied,
            in_heap,
            over,
            under,
            under_block,
            samples,
            kernel,
        ));
        Ok(before)
    }
}

/// The texture [`OwnRow::ChurnRest`](crate::authored::OwnRow::ChurnRest) places in a Shared
/// heap: `SIDE` by `SIDE`, `RGBA8Unorm`, of shader-read usage.
fn heap_texture() -> rt::TextureDescriptor {
    texture_descriptor(rt::TextureUsage::SHADER_READ, rt::StorageMode::Shared)
}

/// The size and alignment of [`heap_texture`], where the device places it in a Shared heap: the
/// size query answers every storage mode alike, so a placement of it for views, then released,
/// tells whether its image takes the Shared memory type.
fn shared_heap_fit(device: &rt::Device) -> std::result::Result<rt::SizeAndAlign, rt::Error> {
    let fit = device.heap_texture_size_and_align(&heap_texture())?;
    let len = fit.size.max(fit.align);
    let block = device.take_block(rt::MemoryClass::Shared, len)?;
    let heap = rt::HeapRange {
        block: block.id,
        offset: 0,
        len,
    };
    let placed = device.new_heap_texture_for_views(&heap_texture(), heap, 0);
    drop((placed?, block));
    Ok(fit)
}

/// An indirect command buffer of [`COMMANDS`] indexed draws that inherit the pipeline state and
/// bind three vertex buffers and one fragment buffer each, as [`indirect_state`]'s functions read.
fn indirect(device: &rt::Device) -> std::result::Result<rt::IndirectCommandBuffer, rt::Error> {
    let mut d = rt::IndirectCommandBufferDescriptor::new();
    d.command_types = rt::IndirectCommandType::DRAW_INDEXED;
    d.inherit_pipeline_state = true;
    d.max_vertex_buffer_bind_count = 3;
    d.max_fragment_buffer_bind_count = 1;
    device.new_indirect_command_buffer(&d, COMMANDS)
}

/// `icb_indexed_vertex` and `icb_indexed_fragment` of the owned fixture
/// `engine/icb_merged_indexed.ll` into one `RGBA32Uint` attachment, made for indirect command
/// buffers, its main pipelines finished.
fn indirect_state(device: &rt::Device) -> Result<rt::RenderPipelineState> {
    let library = rt::Library::from_air(&icb_library_air()?)?;
    let function = |name| -> Result<rt::StageSource> {
        Ok(rt::StageSource::Function(rt::FunctionDescriptor::new(
            library.function(name)?,
        )))
    };
    let mut d = rt::RenderPipelineDescriptor::new(function("icb_indexed_vertex")?);
    d.fragment = Some(function("icb_indexed_fragment")?);
    d.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(
        rt::PixelFormat::RGBA32Uint,
    ));
    d.support_indirect_command_buffers = true;
    let state = (device.new_render_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])))
        .map_err(error)?;
    state.finish_pipeline().map_err(error)?;
    Ok(state)
}

/// The target of an indirect command buffer's execution: `SIDE` by `SIDE` `RGBA32Uint`, a render
/// target, Private.
fn indirect_target() -> rt::TextureDescriptor {
    let mut d = rt::TextureDescriptor::new(
        rt::TextureType::Type2D,
        rt::PixelFormat::RGBA32Uint,
        SIDE,
        SIDE,
    );
    d.usage = rt::TextureUsage::RENDER_TARGET;
    d.storage_mode = rt::StorageMode::Private;
    d
}
