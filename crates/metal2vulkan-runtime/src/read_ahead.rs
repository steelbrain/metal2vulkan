//! What the store of a cache directory reads ahead of the lookups (`crate::cache`): the files the
//! last run's lookups found or its makes wrote, in the order it used them. The names lie in a list
//! beside the generations ([`LIST`]), names alone, written by the cache thread; a list whose first
//! line is not the one this build writes for its names is dropped whole.
//!
//! The cache thread reads each file once, one at a time, and keeps nothing of it: the read leaves
//! the file in the system's page cache, where its lookup finds it without waiting for the disk. A
//! file a lookup asked for first is not read again. It reads at most [`LISTED`] files and
//! [`AHEAD_BYTES`], whatever the directory holds, and a write the program waits to have made goes
//! before the next of them.

use crate::cache::checksum;
use crate::device::lock;
use std::collections::{HashSet, VecDeque};
use std::fmt::Write;
use std::sync::Mutex;

/// The name of the list, under the cache directory.
pub(crate) const LIST: &str = "ahead";
/// The most files a list names: 4,096, about what a store of `cache::DEFAULT_CAP` holds at 32 KB a
/// file.
pub(crate) const LISTED: usize = 1 << 12;
/// The most bytes of a list: [`LISTED`] names, none longer than 95 bytes, and its first line.
pub(crate) const LIST_BYTES: u64 = 96 * (LISTED as u64 + 1);
/// The most bytes a device reads ahead: 64 MiB, half a store of `cache::DEFAULT_CAP`. The files past
/// it wait for their lookups.
pub(crate) const AHEAD_BYTES: u64 = 64 << 20;
/// How long no creation has ended when the files this run used are listed: 5 s, in nanoseconds of
/// [`host_time`](crate::times::host_time).
pub(crate) const QUIET_NANOS: u64 = 5_000_000_000;

/// The files to read ahead, and the names of those this run uses.
#[derive(Default)]
pub(crate) struct ReadAhead {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// The files to read, the first the last run used first.
    left: VecDeque<String>,
    /// The bytes that may still be read, of [`AHEAD_BYTES`].
    room: u64,
    /// The files this run used, in the order of their first use, at most [`LISTED`].
    used: Vec<String>,
    /// The [`checksum`] of each name of `used`.
    seen: HashSet<u64>,
    /// The [`checksum`] of each name of the list in the directory.
    listed: HashSet<u64>,
    /// A name of `used` is not among `listed`.
    unlisted: bool,
}

impl ReadAhead {
    /// Takes up the files `names` lists, to be read in their order, and holds against them the files
    /// the run used before that.
    pub(crate) fn begin(&self, names: Vec<String>) {
        let mut state = lock(&self.state);
        state.listed = names.iter().map(|name| checksum(name.as_bytes())).collect();
        state.unlisted = !state.seen.is_subset(&state.listed);
        state.left = names.into();
        state.room = AHEAD_BYTES;
    }

    /// The next file to read, one no lookup of this run asked for yet, and the most bytes to read of
    /// it; `None` once there is none.
    pub(crate) fn next(&self) -> Option<(String, u64)> {
        let mut state = lock(&self.state);
        loop {
            let name = state.left.pop_front()?;
            if !state.seen.contains(&checksum(name.as_bytes())) {
                return Some((name, state.room));
            }
        }
    }

    /// Notes that `bytes` were read of a file: at [`AHEAD_BYTES`] in all, nothing is left to read.
    pub(crate) fn took(&self, bytes: u64) {
        let mut state = lock(&self.state);
        state.room = state.room.saturating_sub(bytes);
        if state.room == 0 {
            state.left.clear();
        }
    }

    /// Whether a file may be left to read.
    pub(crate) fn is_reading(&self) -> bool {
        !lock(&self.state).left.is_empty()
    }

    /// Notes that this run used `file`: a lookup found it, or a make hands it to be written.
    pub(crate) fn uses(&self, file: &str) {
        let sum = checksum(file.as_bytes());
        let mut state = lock(&self.state);
        if state.used.len() < LISTED && state.seen.insert(sum) {
            state.used.push(file.to_owned());
            state.unlisted |= !state.listed.contains(&sum);
        }
    }

    /// Whether the list in the directory lacks a file this run used.
    pub(crate) fn is_unlisted(&self) -> bool {
        lock(&self.state).unlisted
    }

    /// The files this run used, where the list in the directory lacks one of them, for the caller
    /// to list: none where it names them all.
    pub(crate) fn to_list(&self) -> Option<Vec<String>> {
        let mut state = lock(&self.state);
        if !state.unlisted {
            return None;
        }
        state.unlisted = false;
        state.listed = state.seen.clone();
        Some(state.used.clone())
    }
}

/// The list of `names` of a build whose translator has `versions`: a line of both and of the
/// checksum of the rest, then a line of each name.
pub(crate) fn list_text(versions: (u32, u32), names: &[String]) -> String {
    let mut text = String::new();
    for name in names {
        let _ = writeln!(text, "{name}");
    }
    head(versions, &text) + &text
}

/// The names of the list `text`, where [`list_text`] made it for `versions`; none of any other,
/// nor of one cut short or changed.
pub(crate) fn listed_names(versions: (u32, u32), text: &str) -> Vec<String> {
    let at = text.find('\n').map_or(text.len(), |end| end + 1);
    let (first, names) = text.split_at(at);
    match first == head(versions, names) {
        true => names.lines().map(str::to_owned).collect(),
        false => Vec::new(),
    }
}

/// The first line of the list whose other lines are `names`.
fn head((semantics, format): (u32, u32), names: &str) -> String {
    let sum = checksum(names.as_bytes());
    format!("m2vahead1 {semantics} {format} {sum:016x}\n")
}
