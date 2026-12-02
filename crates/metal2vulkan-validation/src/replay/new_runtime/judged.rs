//! The matrix's judged metrics of a play on the runtime (`docs/REPLAY-STREAM.md`, section 10):
//! counts two plays of one stream at one commit on one card give alike, summed over the whole
//! play as the runtime executed it, each an `M2V-MATRIX metric` record that the matrix holds equal
//! to its base's (`docs/VALIDATION.md`, "Records and rules"). A play that did not finish its range
//! gives none, so the base's records it lacks fail it. And the matrix's gauge records of a play:
//! each kind of object the runtime keeps live, at the ends of frames 100 and 200, which the
//! matrix holds flat.

use crate::replay::player::{PlayError, Report, GAUGE_FRAMES};
use crate::replay::range::stem;
use std::path::Path;

/// The gauges of a play's end lines (`Backend::live`) that its gauge records carry
/// ([`gauge_records`]): each a count of one kind of object the runtime keeps live, which the
/// matrix holds equal at frames 100 and 200 (`blocks`, the memory pool's allocations, no higher
/// at 200), as it holds the harness's between its 100th and 200th runs. Left out:
/// `handles_out`, 1 while the play holds the device; `releases_waiting`, which the runtime's
/// block-maker thread lowers as the work before each release retires, whenever it runs;
/// `private_units`, the pool's allocations that hold the Private blocks taken, a layout of memory
/// that follows the bytes the program holds; and every byte and age gauge, which follows the
/// program's content and the pool's idle clock (the pipeline cache's data, within its bound of
/// 128 MiB; the translator's entries' bytes, within 64 MiB; the staging bytes; the allocations',
/// takes' and blocks' bytes, idle, reserved or in use; the shadows', resolve images' and stand-ins'
/// bytes, whose counts are here).
pub const GAUGED: [&str; 29] = [
    "blocks",
    "imports",
    "exports",
    "surface_imports",
    "surface_buffers",
    "buffers",
    "textures",
    "textures_copied_over",
    "samplers",
    "lod_clamp_variants",
    "level_elements",
    "pipelines",
    "kernels",
    "kernel_variants",
    "kernel_entries",
    "render_contents",
    "attachment_views",
    "command_buffers",
    "descriptor_slots",
    "events",
    "device_samplers",
    "shadows",
    "resolve_images",
    "plane_stand_ins",
    "timestamp_pools",
    "occlusion_pools",
    "buffer_set_pools",
    "indirect_command_buffers",
    "stage_entries",
];

/// Each judged metric: its name, the executed counters it adds and the one it takes away. A new
/// texture is zeroed by a clear, and the barriers leave out the one after an upload's clears
/// (`texture_clear_barriers`).
const JUDGED: [(&str, &[&str], Option<&str>); 7] = [
    ("submissions", &["submissions"], None),
    ("passes", &["passes"], None),
    ("barriers", &["barriers"], Some("texture_clear_barriers")),
    ("bytes_copied", &["bytes_copied"], None),
    ("pipelines_created", &["pipelines_created"], None),
    ("new_textures_zeroed", &["texture_clears"], None),
    ("new_texture_zeroed_bytes", &["texture_clear_bytes"], None),
];

/// The judged metrics' records of the play of the stream whose first segment is `first`, with
/// `report` and end `ended`, through frame `last` (`None`: the whole stream), one line each:
/// `M2V-MATRIX metric replay-rt/STEM/RANGE/NAME N`, `STEM` the first segment's (whitespace made
/// `_`), `RANGE` `through-F` or `whole`, and `N` the play's executed total
/// ([`Report::total`]). A play that stopped, one that ended before frame `last`'s present, and one
/// whose backend skipped anything (no gate result) give none.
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
        let value = added.saturating_sub(taken.map_or(0, count));
        format!("M2V-MATRIX metric replay-rt/{stream}/{range}/{name} {value}")
    });
    records.collect()
}

/// The gauge records of the play of the stream whose first segment is `first`, with `report`, one
/// line each: `M2V-MATRIX gauge replay-rt/STEM/GAUGE@F N`, `STEM` as [`judged_records`] has it,
/// for each gauge of [`GAUGED`] at the end of each frame `F` of [`GAUGE_FRAMES`], read once the
/// gauges held still (`Backend::settled_live`). A play that ended no frame 200, and one whose
/// backend skipped anything by then, give none.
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
        GAUGED.iter().filter_map(move |&gauge| {
            let value = live.get(gauge)?;
            Some(format!(
                "M2V-MATRIX gauge replay-rt/{stream}/{gauge}@{frame} {value}"
            ))
        })
    });
    records.collect()
}
