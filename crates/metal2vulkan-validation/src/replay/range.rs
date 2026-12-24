//! A stream's recording range (`docs/REPLAY-STREAM.md`, sections 1 and 10): the frames through
//! which its recording is sound, where a play ends.

use std::path::{Path, PathBuf};

/// How far a stream's recording is sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingRange {
    /// Through frame `F`'s present, frames counted from 0.
    LastFrame(usize),
    /// The whole stream.
    Whole,
}

impl RecordingRange {
    /// The last frame a play plays, given `--until-frame`'s `until`: the earlier of `until` and
    /// the range's last frame.
    pub fn last_frame(self, until: Option<usize>) -> Option<usize> {
        match self {
            RecordingRange::LastFrame(last) => Some(until.map_or(last, |until| until.min(last))),
            RecordingRange::Whole => until,
        }
    }
}

/// Where a stream's recording range came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeSource {
    /// The stream's sidecar ([`sidecar`]).
    Sidecar,
    /// Nothing states the range, so it is the whole stream.
    Unstated,
}

/// The sidecar of the stream whose first segment is `first`: `STEM.range` beside it, where the
/// segment is `STEM.0000.m2vr` (or `STEM.m2vr`, a stream of one segment).
pub fn sidecar(first: &Path) -> PathBuf {
    beside(first, "range")
}

/// The host's display library of the stream whose first segment is `first`:
/// `STEM.display.metallib` beside it, as [`sidecar`].
pub fn display_library(first: &Path) -> PathBuf {
    beside(first, "display.metallib")
}

/// `STEM.EXTENSION` beside the first segment `first` (`STEM.0000.m2vr`, or `STEM.m2vr`).
fn beside(first: &Path, extension: &str) -> PathBuf {
    first.with_file_name(format!("{}.{extension}", stem(first)))
}

/// The `STEM` of the stream whose first segment is `first` (`STEM.0000.m2vr`, or `STEM.m2vr`).
pub(crate) fn stem(first: &Path) -> &str {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    (name.strip_suffix(".0000.m2vr"))
        .or_else(|| name.strip_suffix(".m2vr"))
        .unwrap_or(name)
}

/// The recording range of the stream whose first segment is `first`, and where it came from: its
/// sidecar where it has one (one line, `last-frame F` or `whole`), else the whole stream. A
/// sidecar that reads as neither is an error naming it.
pub fn recording_range(first: &Path) -> Result<(RecordingRange, RangeSource), String> {
    let path = sidecar(first);
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let range = match text.trim_end_matches('\n').split_once(' ') {
                None if text.trim_end_matches('\n') == "whole" => Some(RecordingRange::Whole),
                Some(("last-frame", frame)) => frame.parse().ok().map(RecordingRange::LastFrame),
                _ => None,
            };
            let why = || {
                format!(
                    "{}: {text:?} is neither last-frame F nor whole",
                    path.display()
                )
            };
            range
                .map(|range| (range, RangeSource::Sidecar))
                .ok_or_else(why)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok((RecordingRange::Whole, RangeSource::Unstated))
        }
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}
