//! The matrix's judged metrics of a play on the runtime (`docs/REPLAY-STREAM.md`, section 10):
//! counts summed over the whole play as the runtime executed it, each an `M2V-MATRIX metric`
//! record that the matrix holds equal to its base's, but for the two that follow the grouping of
//! command buffers into submissions, which depends on completions, and which it holds within a
//! band of its base's (`docs/VALIDATION.md`, "Records and rules"). A play that did not finish its
//! range gives none, so the base's records it lacks fail it. After them, a digest of each object the
//! play read back, under a prefix of its own, which the matrix names where it differs from its
//! base's and does not judge yet. And the matrix's gauge records of a play:
//! the runtime's live objects of each kind the program makes one at a time past the play's own, at
//! the ends of frames 100 and 200, which the matrix holds equal.

use crate::replay::player::{PlayError, Report, GAUGE_FRAMES};
use crate::replay::range::stem;
use std::collections::BTreeMap;
use std::path::Path;

/// The kinds of object the matrix holds against the program's ([`gauge_records`]): each a gauge of
/// the play's end lines (`Backend::live`) that counts the runtime's live objects of a kind the
/// program makes one by one, and the key that counts, at the ends of frames 100 and 200, the
/// play's own objects of that kind: the stream's live ones, and the player's own that stand for
/// them (`NewRuntime`'s CPU copies of Managed buffers played with two, asides, scratches and its
/// copy-form surfaces' buffers; its planes' shapes and its surfaces' planes). The runtime's objects
/// of a kind past the play's are what the runtime holds of its own, which the matrix holds equal
/// at frames 100 and 200.
///
/// The runtime's other kinds follow the program's objects and the work it does with them, not one
/// object each (`blocks`, `pipelines`, `kernels`, `kernel_variants`, `kernel_entries`,
/// `render_contents`, `attachment_views`, `descriptor_slots`, `device_samplers`,
/// `lod_clamp_variants`, `level_elements`, `stage_entries`, `command_buffers`,
/// `recorder_command_buffers`, `idle_recorder_command_buffers`, `timestamp_pools`,
/// `occlusion_pools`, `buffer_set_pools`, `second_plane_sets`, `shadows`, `resolve_images`,
/// `plane_stand_ins`, `render_passes`, `framebuffers`, `input_set_pools`, `textures_copied_over`,
/// `imports`, `exports`, `surface_imports`, `indirect_command_buffers`): a play holds none flat,
/// and the harness's loops hold those its workloads reach. Nor are the byte and age gauges here,
/// which follow the program's bytes and the pool's idle clock. The matrix holds every kind at zero
/// at the device's drop.
pub const HELD: [(&str, &str); 4] = [
    ("buffers", "buffers_held"),
    ("textures", "textures_held"),
    ("samplers", "samplers_held"),
    ("events", "events_held"),
];

/// Each judged metric: its name, the executed counters it adds and those it takes away. A new
/// texture is zeroed by a clear. The barriers go in two: those recorded at the program's calls
/// (`encode_barriers`), all but the one after an upload's clears (`texture_clear_barriers`) and
/// the submit thread's (`submit_barriers`), and the submit thread's, which follow the grouping
/// of command buffers into submissions as `submissions` does. The renderings a render encoder
/// ends and begins again, those it begins none of, and the work the values already held would
/// spare (`renderings_before_first_draw` and the rest), are counts of what the runtime recorded,
/// as the passes and barriers are. The bytes a commit copies of its Managed buffers' named ranges
/// (`managed_bytes_captured`) are in no other row and in no GPU time.
const JUDGED: [(&str, &[&str], &[&str]); 15] = [
    ("submissions", &["submissions"], &[]),
    ("passes", &["passes"], &[]),
    (
        "encode_barriers",
        &["barriers"],
        &["texture_clear_barriers", "submit_barriers"],
    ),
    ("submit_barriers", &["submit_barriers"], &[]),
    ("bytes_copied", &["bytes_copied"], &[]),
    ("managed_bytes_captured", &["managed_bytes_captured"], &[]),
    ("pipelines_created", &["pipelines_created"], &[]),
    ("new_textures_zeroed", &["texture_clears"], &[]),
    ("new_texture_zeroed_bytes", &["texture_clear_bytes"], &[]),
    ("rendering_interrupts", &["rendering_interrupts"], &[]),
    (
        "renderings_before_first_draw",
        &["renderings_before_first_draw"],
        &[],
    ),
    ("renderings_not_begun", &["renderings_not_begun"], &[]),
    ("repeated_state_sets", &["repeated_state_sets"], &[]),
    (
        "over_copies_before_clears",
        &["over_copies_before_clears"],
        &[],
    ),
    (
        "over_copy_bytes_before_clears",
        &["over_copy_bytes_before_clears"],
        &[],
    ),
];

/// The judged metrics' records of the play of the stream whose first segment is `first`, with
/// `report` and end `ended`, through frame `last` (`None`: the whole stream), one line each:
/// `M2V-MATRIX metric replay-rt/STEM/RANGE/NAME N`, `STEM` the first segment's (whitespace made
/// `_`), `RANGE` `through-F` or `whole`, and `N` the play's executed total ([`Report::total`]).
/// Then its checks' (`check_records`). A play that stopped, one that ended before frame `last`'s
/// present, and one whose backend skipped anything (no gate result) give none.
pub fn judged_records(
    first: &Path,
    report: &Report,
    ended: &Result<(), PlayError>,
    last: Option<usize>,
) -> Vec<String> {
    let finished = ended.is_ok()
        && report.first_skip.is_none()
        && last.is_none_or(|last| report.frames.len() > last);
    if !finished {
        return Vec::new();
    }
    let stream = stem(first).replace(char::is_whitespace, "_");
    let range = match last {
        Some(last) => format!("through-{last}"),
        None => "whole".to_owned(),
    };
    let executed = &report.total.executed;
    let count = |name: &str| executed.get(name).copied().unwrap_or(0);
    let records = JUDGED.iter().map(|(name, added, taken)| {
        let added: u64 = added.iter().map(|&counter| count(counter)).sum();
        let taken: u64 = taken.iter().map(|&counter| count(counter)).sum();
        let value = added.saturating_sub(taken);
        format!("M2V-MATRIX metric replay-rt/{stream}/{range}/{name} {value}")
    });
    records.chain(check_records(&stream, report)).collect()
}

/// The checks of the play `report` holds of the stream `stream`, one line each: `M2V-MATRIX metric
/// check-rt/STEM/frame_F/OBJECT N`, `N` the first 48 bits of the bytes' SHA-256, the 12 hex digits
/// that open the check's digest on its `check` line. An object checked again in one frame takes
/// `OBJECT_2`, then `OBJECT_3`, counted over all its checks there. A check the play compares with
/// nothing, of an object a texture write covered or of a surface's receiver buffer, gives none.
/// The digest is the card's own: the matrix sets it beside the same card's at the base.
fn check_records(stream: &str, report: &Report) -> Vec<String> {
    let mut seen: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    let records = report.checks.iter().filter_map(|check| {
        let (frame, object) = (check.frame, check.object);
        let times = seen.entry((frame, object)).or_default();
        *times += 1;
        if check.covered || check.receiver {
            return None;
        }
        let again = match *times {
            1 => String::new(),
            times => format!("_{times}"),
        };
        let digest = (check.sha256.iter().take(6)).fold(0, |n, &b| (n << 8) | u64::from(b));
        Some(format!(
            "M2V-MATRIX metric check-rt/{stream}/frame_{frame}/{object}{again} {digest}"
        ))
    });
    records.collect()
}

/// The gauge records of the play of the stream whose first segment is `first`, with `report`, one
/// line each: `M2V-MATRIX gauge replay-rt/STEM/KIND_excess@F N`, `STEM` as [`judged_records`] has
/// it, for each kind of [`HELD`] at the end of each frame `F` of [`GAUGE_FRAMES`], read once the
/// gauges held still (`Backend::settled_live`): `N` the runtime's live objects of the kind less the
/// play's own, written as it is where the play holds more (`-N`, which the matrix takes for no
/// count). A play that ended no frame 200, and one whose backend skipped anything by then, give
/// none.
pub fn gauge_records(first: &Path, report: &Report) -> Vec<String> {
    let last = GAUGE_FRAMES[GAUGE_FRAMES.len() - 1];
    let skipped = (report.first_skip).is_some_and(|(frame, _)| frame <= last as u64);
    if report.ends.len() <= last || skipped {
        return Vec::new();
    }
    let stream = stem(first).replace(char::is_whitespace, "_");
    let stream = &stream;
    let records = GAUGE_FRAMES.iter().flat_map(|&frame| {
        let live = &report.ends[frame].live;
        HELD.iter().filter_map(move |&(gauge, held)| {
            let excess = i128::from(*live.get(gauge)?) - i128::from(*live.get(held)?);
            Some(format!(
                "M2V-MATRIX gauge replay-rt/{stream}/{gauge}_excess@{frame} {excess}"
            ))
        })
    });
    records.collect()
}
