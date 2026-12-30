//! Kernels past the stage bound: the `stages/` directory holds at most its bounds, the most
//! recently used kept, a guess no make has used going before them, and no temporary file a killed
//! write left; an entry cut short, of another
//! key or another driver's header is a miss and removed; a memory breach holds up to the memory
//! ceiling it was kept under, and a helper's own end down to the helper version it was kept under;
//! the wire reads its own version alone; and on a device, a kernel past the bound is refused until
//! its helper fills its entry, then made from that entry alone, leaving the device's own pipeline
//! cache as it was and its content holding no shader module, and a breach refuses it with no helper
//! asked again, a memory breach on a device given its ceiling or a lower one, and a helper that
//! ended before its reply in its own device's life; a time breach counts the device lives that met it, refusing in
//! its own life alone at 1 and in every life at 2, a fill clearing it and a time breach of the old
//! format dropped; an ended breach counts the same lives, a time breach before it among them; a
//! compile that ended out of memory or with the device lost keeps nothing, and a compile breach
//! kept while every result was is dropped; a fill the directory does not take is made from memory
//! on its device, at most four held; a helper killed mid-reply ends its fill at once, and the memory or time breach
//! kept for the kill refuses every make at once, on threads at once, a time breach in a later life
//! only once kept there too; and a device that enables the presenting extensions takes the
//! entries a device without them kept.

use crate::stage::{
    keep, keep_entry, mark_used, met, read_entry, read_frame, write_frame, Entry, Framing, Met,
    Need, StageBounds, Used,
};
use crate::StageBreach;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// A directory of its own under the OS temp dir, removed when dropped.
pub(crate) struct Scratch(pub(crate) PathBuf);

impl Scratch {
    pub(crate) fn new(test: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("m2v-rt-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A pipeline cache header of a device.
const HEADER: [u8; 32] = [7; 32];

/// The device life the entries are read in, where the life does not matter.
const LIFE: u64 = 1;

/// The key numbered `at`.
fn key(at: u8) -> [u8; 32] {
    [at; 32]
}

/// Cache data of `len` bytes, beginning with [`HEADER`].
fn data(len: usize) -> Vec<u8> {
    let mut data = HEADER.to_vec();
    data.resize(len, 0x5a);
    data
}

/// The keys of the entries `dir` holds, sorted.
fn held(dir: &Path) -> Vec<u8> {
    let mut held: Vec<u8> = (fs::read_dir(dir).expect("the directory").flatten())
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            u8::from_str_radix(name.get(..2)?, 16).ok()
        })
        .collect();
    held.sort_unstable();
    held
}

/// Writes key `at`'s entry as the key, then `kept`, framed as the directory frames an entry.
fn write_raw(dir: &Path, at: u8, kept: &[u8]) {
    fs::create_dir_all(dir).expect("the directory");
    let body = [&key(at)[..], kept].concat();
    let framed = [&crate::cache::frame(&body)[..], &body[..]].concat();
    fs::write(dir.join(crate::cache::hex(&key(at))), framed).expect("an entry");
}

/// Marks key `at`'s entry as last used `seconds` after the epoch.
fn used_at(dir: &Path, at: u8, seconds: u64) {
    let path = dir.join(crate::cache::hex(&key(at)));
    let file = File::options().write(true).open(path).expect("the entry");
    let time = SystemTime::UNIX_EPOCH + Duration::from_secs(seconds);
    file.set_modified(time).expect("its time");
}

/// Past its count bound and past its byte bound, the directory keeps the most recently used
/// entries that fit, the one just written among them; an entry marked used outlives older ones, and
/// a read alone marks none.
#[test]
fn the_stage_directory_keeps_its_bounds_oldest_use_out_first() {
    let scratch = Scratch::new("stage-bounds");
    let dir = &scratch.0;
    // By count: four entries of 100 bytes under a bound of three.
    let bounds = StageBounds {
        bytes: 1 << 20,
        entries: 3,
    };
    for at in 1..=3 {
        assert!(keep_entry(dir, &key(at), &Entry::Data(data(100)), bounds));
        used_at(dir, at, 1000 + u64::from(at));
    }
    // Key 1, the oldest, is used again: it is now the newest.
    assert_eq!(
        read_entry(dir, &key(1), &HEADER, 0, LIFE),
        Some(Entry::Data(data(100)))
    );
    let old = SystemTime::UNIX_EPOCH + Duration::from_secs(1001);
    assert_eq!(use_of(dir, 1), old, "a read writes nothing");
    mark_used(dir, &key(1));
    assert!(keep_entry(dir, &key(4), &Entry::Data(data(100)), bounds));
    assert_eq!(held(dir), [1, 3, 4], "key 2, the oldest use, went");
    // By bytes: each entry is its frame, its key and its kind beside the data. A bound of two
    // and a half entries keeps two.
    let len = fs::metadata(dir.join(crate::cache::hex(&key(4))))
        .expect("an entry")
        .len();
    let bounds = StageBounds {
        bytes: len * 5 / 2,
        entries: 32,
    };
    for (at, seconds) in [(1, 2000), (3, 2001), (4, 2002)] {
        used_at(dir, at, seconds);
    }
    assert!(keep_entry(dir, &key(5), &Entry::Data(data(100)), bounds));
    assert_eq!(held(dir), [4, 5], "the two most recently used fit");
    // A breach is an entry of the same directory, under the same bounds: of two entries, it and
    // key 5, written after key 4 was last used.
    let bounds = StageBounds {
        bytes: 1 << 20,
        entries: 2,
    };
    let breach = Entry::Breach(StageBreach::Memory, 0);
    assert!(keep_entry(dir, &key(6), &breach, bounds));
    assert_eq!(held(dir), [5, 6]);
    assert_eq!(read_entry(dir, &key(6), &HEADER, 0, LIFE), Some(breach));
}

/// A device's makes hand the cache thread each entry they use once, in order; of more entries than
/// the directory holds, the first is forgotten, handed over or not.
#[test]
fn a_used_entry_is_marked_once() {
    let used = Used::default();
    let entries = crate::stage::STAGE_BOUNDS.entries as u32;
    let of = |at: u32| {
        let mut key = [0; 32];
        key[..4].copy_from_slice(&at.to_le_bytes());
        key
    };
    assert!(used.used(&of(0)) && used.used(&of(1)));
    assert!(!used.used(&of(0)), "waiting to be marked");
    assert_eq!(used.next(), Some(of(0)));
    assert!(!used.used(&of(0)), "marked");
    for at in 2..=entries + 1 {
        assert!(used.used(&of(at)));
    }
    assert!(used.used(&of(0)), "forgotten");
    let waiting: Vec<_> = std::iter::from_fn(|| used.next()).collect();
    let first = (3..=entries + 1).chain([0]).map(of);
    assert_eq!(waiting, first.collect::<Vec<_>>(), "the last {entries}");
}

/// The last use of key `at`'s entry.
fn use_of(dir: &Path, at: u8) -> SystemTime {
    let entry = fs::metadata(dir.join(crate::cache::hex(&key(at)))).expect("the entry");
    entry.modified().expect("its time")
}

/// The runtime's own bounds hold 33 small entries, and 256 of them, and no more.
#[test]
fn the_stage_directory_holds_256_small_entries() {
    let scratch = Scratch::new("stage-count");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    for at in 0..33 {
        assert!(keep_entry(dir, &key(at), &Entry::Data(data(64)), bounds));
    }
    assert_eq!(held(dir), (0..33).collect::<Vec<u8>>());
    for at in 33..=255 {
        assert!(keep_entry(dir, &key(at), &Entry::Data(data(64)), bounds));
    }
    assert_eq!(held(dir), (0..=255).collect::<Vec<u8>>());
    used_at(dir, 9, 1000);
    // Its access time, the newest, keeps it no longer.
    let path = dir.join(crate::cache::hex(&key(9)));
    let entry = File::options().write(true).open(path).expect("the entry");
    let ahead = SystemTime::now() + Duration::from_secs(1000);
    let times = fs::FileTimes::new().set_accessed(ahead);
    entry.set_times(times).expect("its access time set");
    let mut last = key(0);
    last[31] = 1;
    assert!(keep_entry(dir, &last, &Entry::Data(data(64)), bounds));
    assert_eq!(fs::read_dir(dir).expect("the directory").count(), 256);
    assert!(!held(dir).contains(&9), "the oldest use went");
}

/// A guess's entry, data or a breach, goes before an entry used a year ago: the older guess first,
/// and the newest one itself where the used entries leave it no room. A guess a make used is a used
/// entry, and stays while a later guess goes.
#[test]
fn a_guess_no_make_used_goes_before_every_used_entry() {
    let scratch = Scratch::new("stage-guesses");
    let dir = &scratch.0;
    let year = Duration::from_secs(365 * 24 * 60 * 60);
    let guess = |at: u8, entry: &Entry, bounds| keep(dir, &key(at), entry, bounds, Need::Guessed);
    let entry = Entry::Data(data(100));
    let roomy = StageBounds {
        bytes: 1 << 20,
        entries: 32,
    };
    assert!(keep_entry(dir, &key(1), &entry, roomy));
    let long_ago = (SystemTime::now() - year).duration_since(SystemTime::UNIX_EPOCH);
    used_at(dir, 1, long_ago.expect("after the epoch").as_secs());
    let path = dir.join(crate::cache::hex(&key(1)));
    let len = fs::metadata(path).expect("the entry").len();
    // Two and a half entries of bytes.
    let bounds = StageBounds {
        bytes: len * 5 / 2,
        entries: 32,
    };
    assert!(guess(2, &entry, bounds));
    assert_eq!(held(dir), [1, 2]);
    assert!(guess(3, &entry, bounds));
    assert_eq!(held(dir), [1, 3], "the older guess went");
    // A make uses guess 3, and the next guess goes as it is written.
    let read = read_entry(dir, &key(3), &HEADER, 0, LIFE);
    assert_eq!(read.as_ref(), Some(&entry));
    mark_used(dir, &key(3));
    assert!(guess(4, &entry, bounds));
    assert_eq!(held(dir), [1, 3], "a guess goes from a full directory");
    // An asked entry takes the place of the oldest use, the used guess staying.
    assert!(keep_entry(dir, &key(5), &entry, bounds));
    assert_eq!(held(dir), [3, 5]);
    // By count, a guess's breach goes too.
    let two = StageBounds {
        entries: 2,
        ..roomy
    };
    assert!(guess(6, &Entry::Breach(StageBreach::Compile, 0), two));
    assert_eq!(held(dir), [3, 5], "a guess's breach goes before them");
}

/// A guess for a key that has an entry keeps that entry's last use: cache data stays whole, whether
/// the guess brings data or a breach, and a breach gives way to the guess's entry.
#[test]
fn a_guess_leaves_the_last_use_of_an_entry_it_finds() {
    let scratch = Scratch::new("stage-guess-over");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    let guess = |at: u8, entry: &Entry| keep(dir, &key(at), entry, bounds, Need::Guessed);
    let breach = |breach| Entry::Breach(breach, 0);
    let read = |at: u8| read_entry(dir, &key(at), &HEADER, 0, LIFE);
    let seconds = 1_700_000_000;
    let used = SystemTime::UNIX_EPOCH + Duration::from_secs(seconds);
    assert!(keep_entry(dir, &key(1), &Entry::Data(data(64)), bounds));
    assert!(keep_entry(
        dir,
        &key(2),
        &breach(StageBreach::Memory),
        bounds
    ));
    used_at(dir, 1, seconds);
    used_at(dir, 2, seconds);
    for entry in [Entry::Data(data(65)), breach(StageBreach::Compile)] {
        assert!(guess(1, &entry));
        assert_eq!(
            (read(1), use_of(dir, 1)),
            (Some(Entry::Data(data(64))), used)
        );
    }
    for entry in [breach(StageBreach::Compile), Entry::Data(data(66))] {
        assert!(guess(2, &entry));
        assert_eq!((read(2), use_of(dir, 2)), (Some(entry), used));
    }
    // A guess again for a guess's own key leaves its place among the guesses.
    assert!(guess(3, &Entry::Data(data(64))));
    let first = use_of(dir, 3);
    assert!(first < used, "older than any used entry");
    assert!(guess(3, &Entry::Data(data(64))));
    assert_eq!(use_of(dir, 3), first);
}

/// A killed write's temporary file beside the entries (its process ended between the write and the
/// rename) is removed by the next write once it is older than a minute; one younger, which a write
/// in another process may still rename, stays, and so does a file that is no entry's.
#[test]
fn the_stage_directory_removes_a_killed_write_s_temporary_file() {
    let scratch = Scratch::new("stage-stale-temps");
    let dir = &scratch.0;
    fs::create_dir_all(dir).expect("the directory");
    let old = SystemTime::now() - Duration::from_secs(600);
    let entry = crate::cache::hex(&key(1));
    let left = |name: &str| {
        let file = File::create(dir.join(name)).expect("a file");
        file.set_modified(old).expect("its time");
    };
    let (stale, foreign) = (format!("{entry}.4321.7.tmp"), "notes.4321.0.tmp");
    left(&stale);
    left(foreign);
    let young = format!("{entry}.4322.0.tmp");
    fs::write(dir.join(&young), b"half").expect("a write's temporary file");
    let bounds = crate::stage::STAGE_BOUNDS;
    assert!(keep_entry(dir, &key(2), &Entry::Data(data(64)), bounds));
    assert!(!dir.join(&stale).exists(), "the killed write's is removed");
    assert!(dir.join(&young).exists(), "a young one stays");
    assert!(dir.join(foreign).exists(), "another file's stays");
    assert_eq!(
        read_entry(dir, &key(2), &HEADER, 0, LIFE),
        Some(Entry::Data(data(64)))
    );
}

/// An entry cut short, one under another key's name, one whose data begins with another driver's
/// header, and one of an unknown breach are each a miss, and removed.
#[test]
fn a_cut_or_foreign_entry_is_a_miss_and_is_removed() {
    let scratch = Scratch::new("stage-foreign");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    let path = |at: u8| dir.join(crate::cache::hex(&key(at)));
    // Cut short.
    assert!(keep_entry(dir, &key(1), &Entry::Data(data(64)), bounds));
    let whole = fs::read(path(1)).expect("the entry");
    fs::write(path(1), &whole[..whole.len() - 1]).expect("cut");
    assert_eq!(read_entry(dir, &key(1), &HEADER, 0, LIFE), None);
    assert!(!path(1).exists(), "the cut entry is removed");
    // Another key's entry under this key's name.
    assert!(keep_entry(dir, &key(2), &Entry::Data(data(64)), bounds));
    fs::rename(path(2), path(3)).expect("renamed");
    assert_eq!(read_entry(dir, &key(3), &HEADER, 0, LIFE), None);
    assert!(!path(3).exists(), "the foreign entry is removed");
    // Data of another driver's header.
    assert!(keep_entry(dir, &key(4), &Entry::Data(data(64)), bounds));
    assert_eq!(read_entry(dir, &key(4), &[8; 32], 0, LIFE), None);
    assert!(!path(4).exists(), "another driver's data is removed");
    // Each breach but a time one or an ended one (`Entry::Met`) reads back as itself, and an unknown one is a
    // miss.
    for (at, breach) in (10..).zip([StageBreach::Memory, StageBreach::Compile]) {
        assert!(keep_entry(dir, &key(at), &Entry::Breach(breach, 0), bounds));
        let read = read_entry(dir, &key(at), &HEADER, 0, LIFE);
        assert_eq!(read, Some(Entry::Breach(breach, 0)));
    }
    // An unknown breach, a compile-required one, kept while one answer refused in every life, a
    // time breach followed by a ceiling, and a memory breach followed by half of one.
    for kept in [
        &[1, 0xff][..],
        &[1, 3],
        &[1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        &[1, 0, 0, 0, 0, 0],
    ] {
        write_raw(dir, 20, kept);
        assert_eq!(
            read_entry(dir, &key(20), &HEADER, 0, LIFE),
            None,
            "{kept:?}"
        );
        assert!(!path(20).exists(), "{kept:?} is removed");
    }
    // A key with no file is a miss.
    assert_eq!(read_entry(dir, &key(21), &HEADER, 0, LIFE), None);
}

/// A memory breach kept under a ceiling holds at that ceiling and below; above it, the entry is a
/// miss and removed, so the make asks for a fill, and a fill's entry replaces the breach. A memory
/// breach of its byte alone holds at 0 alone. The compile breach keeps its
/// byte alone and holds, as a time breach holds, and data reads back, under every ceiling.
#[test]
fn a_memory_breach_holds_to_its_ceiling_and_is_a_miss_above_it() {
    let scratch = Scratch::new("stage-ceiling");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    let path = |at: u8| dir.join(crate::cache::hex(&key(at)));
    let len = |at: u8| fs::metadata(path(at)).expect("the entry").len();
    let memory = |ceiling| Entry::Breach(StageBreach::Memory, ceiling);
    let a = 8 << 30;
    assert!(keep_entry(dir, &key(1), &memory(a), bounds));
    assert_eq!(len(1), 66, "the frame, the key, the breach and its ceiling");
    for ceiling in [0, a - 1, a] {
        let read = read_entry(dir, &key(1), &HEADER, ceiling, LIFE);
        assert_eq!(read, Some(memory(a)), "at {ceiling}");
    }
    assert_eq!(read_entry(dir, &key(1), &HEADER, a + 1, LIFE), None);
    assert!(
        !path(1).exists(),
        "the breach under a lower ceiling is removed"
    );
    assert!(keep_entry(dir, &key(2), &memory(a), bounds));
    assert!(keep_entry(dir, &key(2), &Entry::Data(data(64)), bounds));
    let read = read_entry(dir, &key(2), &HEADER, a, LIFE);
    assert_eq!(
        read,
        Some(Entry::Data(data(64))),
        "the fill replaced the breach"
    );
    for ceiling in [0, 1, a] {
        write_raw(dir, 3, &[1, 0]);
        let read = read_entry(dir, &key(3), &HEADER, ceiling, LIFE);
        assert_eq!(read, (ceiling == 0).then_some(memory(0)), "at {ceiling}");
    }
    let compile = Entry::Breach(StageBreach::Compile, 0);
    assert!(keep_entry(dir, &key(10), &compile, bounds));
    assert_eq!(len(10), 58, "the frame, the key and the breach");
    for ceiling in [0, a, u64::MAX] {
        let read = read_entry(dir, &key(10), &HEADER, ceiling, LIFE);
        assert_eq!(
            read.as_ref(),
            Some(&compile),
            "a compile breach at {ceiling}"
        );
    }
    let time = Entry::Met(StageBreach::Time, met(dir, &key(15), LIFE));
    assert!(keep_entry(dir, &key(15), &time, bounds));
    for ceiling in [0, a, u64::MAX] {
        let read = read_entry(dir, &key(15), &HEADER, ceiling, LIFE);
        assert_eq!(read.as_ref(), Some(&time), "a time breach at {ceiling}");
    }
    assert!(keep_entry(dir, &key(20), &Entry::Data(data(64)), bounds));
    let read = read_entry(dir, &key(20), &HEADER, u64::MAX, LIFE);
    assert_eq!(read, Some(Entry::Data(data(64))));
}

/// The device lives the time tests keep and read breaches in, in the order they are made.
const A: u64 = 0x0a;
const B: u64 = 0x0b;
const C: u64 = 0x0c;

/// A time breach kept in one device life refuses there, under every ceiling, and holds that life
/// alone: its record is the breach's byte, the time format, the count 1 and the life. A make in a
/// later life (another device on the same directory) is a miss that keeps the entry, so it asks
/// the helper once more; two lives' ids differ.
#[test]
fn a_time_breach_refuses_in_its_own_life_alone_and_a_later_device_asks_again() {
    let scratch = Scratch::new("stage-time-first");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    let path = dir.join(crate::cache::hex(&key(1)));
    let first = met(dir, &key(1), A);
    assert_eq!(first, Met { lives: 1, life: A });
    assert!(keep_entry(
        dir,
        &key(1),
        &Entry::Met(StageBreach::Time, first),
        bounds
    ));
    let len = fs::metadata(&path).expect("the entry").len();
    assert_eq!(
        len, 68,
        "the frame, the key, the breach, the format, the count, the life"
    );
    for ceiling in [0, 8 << 30, u64::MAX] {
        let read = read_entry(dir, &key(1), &HEADER, ceiling, A);
        assert_eq!(
            read,
            Some(Entry::Met(StageBreach::Time, first)),
            "in its own life at {ceiling}"
        );
    }
    assert_eq!(
        read_entry(dir, &key(1), &HEADER, 0, B),
        None,
        "a later life"
    );
    assert!(
        path.exists(),
        "the first breach stays for the second to count"
    );
    assert_eq!(
        read_entry(dir, &key(1), &HEADER, 0, A),
        Some(Entry::Met(StageBreach::Time, first))
    );
    assert_ne!(crate::stage::life(), crate::stage::life(), "two lives' ids");
}

/// A second time breach, kept in another device life than the first, holds two lives: it refuses
/// in every life, the first's and later ones. A breach kept again in the first's own life counts
/// no second life.
#[test]
fn a_second_time_breach_in_another_life_refuses_in_every_life() {
    let scratch = Scratch::new("stage-time-second");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    assert!(keep_entry(
        dir,
        &key(1),
        &Entry::Met(StageBreach::Time, met(dir, &key(1), A)),
        bounds
    ));
    let again = met(dir, &key(1), A);
    assert_eq!(
        again,
        Met { lives: 1, life: A },
        "kept again in its own life"
    );
    let second = met(dir, &key(1), B);
    assert_eq!(second, Met { lives: 2, life: B });
    assert!(keep_entry(
        dir,
        &key(1),
        &Entry::Met(StageBreach::Time, second),
        bounds
    ));
    for life in [A, B, C] {
        let read = read_entry(dir, &key(1), &HEADER, 0, life);
        assert_eq!(
            read,
            Some(Entry::Met(StageBreach::Time, second)),
            "in life {life}"
        );
    }
    assert_eq!(
        met(dir, &key(1), C),
        Met { lives: 2, life: C },
        "a third breach counts no third life"
    );
}

/// A fill kept after a first time breach takes its place, so the count goes with it: the entry
/// reads as the fill's data in every life, and a breach after it is a first again, which a later
/// life asks past.
#[test]
fn a_fill_after_a_first_time_breach_clears_its_count() {
    let scratch = Scratch::new("stage-time-fill");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    assert!(keep_entry(
        dir,
        &key(1),
        &Entry::Met(StageBreach::Time, met(dir, &key(1), A)),
        bounds
    ));
    assert!(keep_entry(dir, &key(1), &Entry::Data(data(64)), bounds));
    for life in [A, B] {
        let read = read_entry(dir, &key(1), &HEADER, 0, life);
        assert_eq!(read, Some(Entry::Data(data(64))), "in life {life}");
    }
    let after = met(dir, &key(1), B);
    assert_eq!(after, Met { lives: 1, life: B }, "a first breach again");
    assert!(keep_entry(
        dir,
        &key(1),
        &Entry::Met(StageBreach::Time, after),
        bounds
    ));
    assert_eq!(
        read_entry(dir, &key(1), &HEADER, 0, C),
        None,
        "a later life asks again"
    );
}

/// A time breach of the format before the count, the breach's byte alone, which refused in every
/// life with no end, is a miss and removed in every life, and counts as no breach; so are records
/// of another format version, a count of 0 or 3, and a life cut short.
#[test]
fn a_time_breach_of_an_old_format_is_dropped() {
    let scratch = Scratch::new("stage-time-old");
    let dir = &scratch.0;
    let path = dir.join(crate::cache::hex(&key(1)));
    let life = A.to_le_bytes();
    let records: [Vec<u8>; 5] = [
        vec![1, 1],
        [&[1, 1, 1, 1][..], &life].concat(),
        [&[1, 1, 2, 0][..], &life].concat(),
        [&[1, 1, 2, 3][..], &life].concat(),
        [&[1, 1, 2, 1][..], &life[..7]].concat(),
    ];
    for record in &records {
        for at in [A, B] {
            write_raw(dir, 1, record);
            assert_eq!(read_entry(dir, &key(1), &HEADER, 0, at), None, "{record:?}");
            assert!(!path.exists(), "{record:?} is removed");
        }
        write_raw(dir, 1, record);
        assert_eq!(
            met(dir, &key(1), B),
            Met { lives: 1, life: B },
            "{record:?} counts as no breach"
        );
    }
}

/// A helper's own end, which a host short of memory can cause, refuses in the device life that kept
/// it alone: a later life asks once more, and a second end there refuses in every life. A time
/// breach and an ended one count each other's lives, so a kernel that meets the two by turns is
/// asked for twice and no more.
#[test]
fn an_ended_breach_counts_the_lives_that_met_it_or_a_time_breach() {
    let scratch = Scratch::new("stage-ended-lives");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    let pairs = [
        (StageBreach::Ended, StageBreach::Ended),
        (StageBreach::Time, StageBreach::Ended),
        (StageBreach::Ended, StageBreach::Time),
    ];
    for (at, (first, second)) in (1..).zip(pairs) {
        let what = format!("{first:?}, then {second:?}");
        let kept = Entry::Met(first, met(dir, &key(at), A));
        assert!(keep_entry(dir, &key(at), &kept, bounds), "{what}");
        let read = |life| read_entry(dir, &key(at), &HEADER, 0, life);
        assert_eq!(read(A), Some(kept), "{what}: in its own life");
        assert_eq!(read(B), None, "{what}: a later life asks again");
        let kept = Entry::Met(second, met(dir, &key(at), B));
        assert_eq!(
            kept,
            Entry::Met(second, Met { lives: 2, life: B }),
            "{what}"
        );
        assert!(keep_entry(dir, &key(at), &kept, bounds), "{what}");
        for life in [A, B, C] {
            assert_eq!(read(life).as_ref(), Some(&kept), "{what}: in life {life}");
        }
    }
}

/// A compile breach kept while every result of a failed compile was, those a host out of memory or
/// a lost device gives too, names no result, so it is a miss and removed: its kernel is asked for
/// again.
#[test]
fn a_compile_breach_kept_with_any_result_is_dropped() {
    let scratch = Scratch::new("stage-compile-old");
    let dir = &scratch.0;
    write_raw(dir, 1, &[1, 2]);
    assert_eq!(read_entry(dir, &key(1), &HEADER, 0, LIFE), None);
    assert!(!dir.join(crate::cache::hex(&key(1))).exists(), "removed");
}

/// The helper version this file last saw the helper's code at, with that code's digest
/// ([`helper_code`]). A change to the helper's code fails
/// [`an_ended_breach_holds_to_its_helper_version_and_is_a_miss_below_it`] until
/// `HELPER_VERSION` is bumped and the pair here is the new one.
const HELPER_CODE: (u32, &str) = (
    7,
    "7d00ded70a76fd9bd8e37e7740117ea293c69bd097f4a438b26e9787a9899d7e",
);

/// The helper's own code as stage.rs holds it: `serve_stage` through `compile`, and
/// `read_request`, each line trimmed, blank and comment lines left out.
fn helper_code() -> String {
    use sha2::{Digest, Sha256};
    let source = include_str!("../stage.rs").replace('\r', "");
    let span = |from: &str, to: &str| {
        let start = source
            .find(from)
            .unwrap_or_else(|| panic!("stage.rs: {from}"));
        let end = source[start..]
            .find(to)
            .unwrap_or_else(|| panic!("stage.rs: {to}"));
        &source[start..start + end]
    };
    let code = [
        span("pub fn serve_stage(", "\n/// What an entry holds."),
        span("fn read_request(", "\n}\n"),
    ];
    let lines: Vec<&str> = (code.iter().flat_map(|text| text.lines()))
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
        .collect();
    let digest = Sha256::digest(lines.join("\n").as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A helper's own end kept as a breach holds the helper version it was kept under, 4 bytes after
/// its byte, then the device lives that met it, under every memory ceiling; one kept under a lower
/// version, with no lives after its version (as every one kept before the count, which refused in
/// every life), or of another length, is a miss and removed. The helper's code is the code the
/// version was last bumped for, so a fix of it that misses the bump fails here.
#[test]
fn an_ended_breach_holds_to_its_helper_version_and_is_a_miss_below_it() {
    let scratch = Scratch::new("stage-ended");
    let dir = &scratch.0;
    let bounds = crate::stage::STAGE_BOUNDS;
    let path = |at: u8| dir.join(crate::cache::hex(&key(at)));
    let version = crate::stage::HELPER_VERSION;
    let ended = Entry::Met(StageBreach::Ended, met(dir, &key(1), A));
    assert!(keep_entry(dir, &key(1), &ended, bounds));
    let len = fs::metadata(path(1)).expect("the entry").len();
    assert_eq!(
        len, 72,
        "the frame, the key, the breach, its helper version, the format, the count, the life"
    );
    for ceiling in [0, 8 << 30, u64::MAX] {
        let read = read_entry(dir, &key(1), &HEADER, ceiling, A);
        assert_eq!(read.as_ref(), Some(&ended), "at {ceiling}");
    }
    let (now, lower) = (version.to_le_bytes(), (version - 1).to_le_bytes());
    let lives = [&[2, 2][..], &A.to_le_bytes()].concat();
    for kept in [
        [&[1, 4][..], &lower, &lives].concat(),
        [&[1, 4][..], &now].concat(),
        [&[1, 4][..], &now, &lives[..9]].concat(),
        vec![1, 4],
        vec![1, 4, 1],
    ] {
        write_raw(dir, 2, &kept);
        assert_eq!(read_entry(dir, &key(2), &HEADER, 0, A), None, "{kept:?}");
        assert!(!path(2).exists(), "{kept:?} is removed");
        write_raw(dir, 2, &kept);
        let after = met(dir, &key(2), B);
        assert_eq!(after, Met { lives: 1, life: B }, "{kept:?} counts as none");
    }
    let code = helper_code();
    assert_eq!(
        (version, code.as_str()),
        HELPER_CODE,
        "the helper's code changed since HELPER_VERSION was bumped: bump it and record the new pair"
    );
}

/// A device holds the data of its last four fills whose entry the directory did not take, one for
/// each key, and lets one go when asked.
#[test]
fn the_unwritten_fills_are_bounded() {
    let held = crate::stage::Unwritten::default();
    for at in 0..6 {
        held.hold(&key(at), data(64));
    }
    held.hold(&key(3), data(65));
    let lens = |held: &crate::stage::Unwritten| {
        [0, 1, 2, 3, 4, 5].map(|at| held.get(&key(at)).map(|data| data.len()))
    };
    let (none, len) = (None, Some(64));
    assert_eq!(lens(&held), [none, none, len, Some(65), len, len]);
    held.forget(&key(4));
    assert_eq!(lens(&held), [none, none, len, Some(65), none, len]);
}

/// A guess's data the directory did not take is held where there is room, and is the first to go:
/// it drops no other fill's, nor takes its place.
#[test]
fn an_unwritten_guess_drops_no_fill_that_was_asked_for() {
    let held = crate::stage::Unwritten::default();
    let holds = |of: std::ops::Range<u8>| -> Vec<u8> {
        of.filter(|at| held.get(&key(*at)).is_some()).collect()
    };
    held.hold(&key(0), data(64));
    held.hold_guess(&key(0), data(65));
    assert_eq!(held.get(&key(0)).map(|data| data.len()), Some(64));
    held.hold(&key(1), data(64));
    held.hold(&key(2), data(64));
    held.hold_guess(&key(3), data(64));
    assert_eq!(holds(0..4), [0, 1, 2, 3]);
    held.hold_guess(&key(4), data(64));
    assert_eq!(holds(0..5), [0, 1, 2, 3], "no room for a guess");
    held.hold(&key(5), data(64));
    assert_eq!(holds(0..6), [0, 1, 2, 5], "the guess went first");
}

/// A device holds the last 256 pipelines whose entry the driver answered compile-required for, each
/// once.
#[test]
fn the_pipelines_an_entry_did_not_make_are_bounded() {
    let held = crate::stage::Unloaded::default();
    let key = |at: u16| {
        let mut key = [0; 32];
        key[..2].copy_from_slice(&at.to_le_bytes());
        key
    };
    for at in (0..258).chain([20, 2]) {
        held.keep(&key(at));
    }
    let gone = (0..258).filter(|at| !held.holds(&key(*at)));
    assert_eq!(gone.collect::<Vec<_>>(), [0, 1]);
}

/// A frame reads back whole; one of another wire version is refused as such; one cut short or
/// changed in one byte reads as cut.
#[test]
fn the_wire_reads_its_own_version_alone() {
    let payload: Vec<u8> = (0..=255).collect();
    let mut wire = Vec::new();
    write_frame(&mut wire, &payload).expect("written");
    assert_eq!(read_frame(&mut wire.as_slice()).ok(), Some(payload));
    // The version, after the 8-byte magic.
    let mut other = wire.clone();
    other[8] ^= 0x40;
    assert!(matches!(
        read_frame(&mut other.as_slice()),
        Err(Framing::Version)
    ));
    let cut = &wire[..wire.len() - 1];
    assert!(matches!(read_frame(&mut &cut[..]), Err(Framing::Cut)));
    let mut changed = wire.clone();
    *changed.last_mut().expect("a byte") ^= 1;
    assert!(matches!(
        read_frame(&mut changed.as_slice()),
        Err(Framing::Cut)
    ));
}

/// The digest of a device's enables leaves out the presenting extensions alone: with any of the six
/// it is the digest without them, wherever they stand, and with none of them it is the whole
/// digest, every extension's name in its order. Another extension changes it, one the swapchain's
/// own included, and so do the consumer's features and the translator's profile. The list holds
/// nothing device creation enables of its own.
#[test]
fn the_digest_of_the_enables_leaves_out_the_presenting_extensions_alone() {
    use crate::device::enables_digest;
    use crate::extension::PRESENTING;
    use crate::{floor, ConsumerFeature};
    use sha2::{Digest, Sha256};
    use std::ffi::{CStr, CString};
    let owned = |names: &[&CStr]| -> Vec<CString> { names.iter().map(|&n| n.into()).collect() };
    let ycbcr = [ConsumerFeature::SamplerYcbcrConversion];
    let profile = [3; 32];
    let digest = |names: &[&CStr]| enables_digest(&owned(names), &ycbcr, &profile);
    let whole = |names: &[&CStr]| -> [u8; 32] {
        let mut h = Sha256::new();
        for name in names {
            h.update(name.to_bytes_with_nul());
        }
        h.update("SamplerYcbcrConversion;");
        h.update(profile);
        h.finalize().into()
    };

    let today = [
        floor::DEVICE_EXTENSIONS,
        floor::OPTIONAL_EXTENSIONS,
        &[ash::ext::swapchain_maintenance1::NAME],
    ]
    .concat();
    let kept = digest(&today);
    assert_eq!(kept, whole(&today), "a device that enables none of them");
    for name in PRESENTING {
        assert!(!today.contains(&name), "{name:?}: enabled today");
        assert_eq!(digest(&[&today[..], &[name]].concat()), kept, "{name:?}");
        assert_eq!(
            digest(&[&[name], &today[..]].concat()),
            kept,
            "{name:?} first"
        );
    }
    assert_eq!(digest(&[&today[..], &PRESENTING].concat()), kept, "all six");

    for name in [
        c"VK_KHR_present_mode_fifo_latest_ready",
        c"VK_EXT_present_mode_fifo_latest_ready",
    ] {
        assert_eq!(digest(&[&today[..], &[name]].concat()), kept, "{name:?}");
    }
    let name = c"VK_KHR_swapchain_mutable_format";
    assert_ne!(digest(&[&today[..], &[name]].concat()), kept, "{name:?}");
    for at in 0..today.len() {
        let mut less = today.clone();
        let name = less.remove(at);
        assert_ne!(digest(&less), kept, "without {name:?}");
    }
    let names = owned(&today);
    assert_ne!(enables_digest(&names, &[], &profile), kept, "no feature");
    assert_ne!(enables_digest(&names, &ycbcr, &[4; 32]), kept, "a profile");
}

/// A consumer joins the makes and dispatches that ask for one pipeline's fill by its request:
/// cloned, sent between threads, and compared and hashed by its stage key.
#[test]
fn a_request_is_a_key_a_consumer_joins_fills_by() {
    fn joins<T: Clone + Send + Sync + Eq + std::hash::Hash>() {}
    joins::<crate::StageRequest>();
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use super::Scratch;
    use crate::stage::{keep_entry, Entry};
    use crate::tests::command::on_device::within;
    use crate::tests::skips::skipped;
    use crate::tests::{devices_of_the_cfgs_kind, keeps_creations};
    use crate::{
        serve_stage, ComputePipelineDescriptor, Device, DeviceOptions, Dispatch, DispatchType,
        Error, FunctionDescriptor, Gap, Library, Limit, StageBreach, StageGap, StageRequest,
        StageSource, StageSpans,
    };
    use metal2vulkan_devtools::{engine_dir, llvm_assemble};
    use std::fs::File;
    use std::path::Path;
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::{Duration, SystemTime};

    /// The tiling kernel of the engine fixture `a1_bool_from_float.ll`, whose one `VkPipeline` the
    /// state's make makes.
    fn tiled() -> ComputePipelineDescriptor {
        kernel("a1_bool_from_float", "a1_bool_from_float")
    }

    /// The kernel of the engine fixture `compute_thread_limit.ll` that observes its threadgroups
    /// and takes no threadgroup memory, required to run in threadgroups of `size`.
    fn observing(size: [u32; 3]) -> ComputePipelineDescriptor {
        let mut descriptor = kernel("compute_thread_limit", "compute_thread_limit_plain");
        descriptor.required_threads_per_threadgroup = Some(size);
        descriptor
    }

    /// The kernel `entry` of the engine fixture `name.ll`.
    fn kernel(name: &str, entry: &str) -> ComputePipelineDescriptor {
        let bitcode = llvm_assemble(&engine_dir().join(format!("{name}.ll")));
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function(entry).expect("the kernel");
        ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)))
    }

    /// A device on `dir`, or with no cache directory, given the stage memory ceiling `ceiling`.
    pub(crate) fn on(
        name: &str,
        physical: &crate::PhysicalDevice,
        dir: Option<&Path>,
        ceiling: u64,
    ) -> Device {
        let options = DeviceOptions {
            pipeline_cache_dir: dir.map(Path::to_owned),
            stage_memory_ceiling: ceiling,
            ..DeviceOptions::default()
        };
        Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// With the stage bound below every kernel's weight, the tiling kernel is past it. On a
    /// device with no cache directory, and on one whose driver writes no pipeline cache header
    /// (lavapipe), its make is refused ([`Gap::StageSize`]). Elsewhere it is refused unfilled; a
    /// helper served over two pipes on a thread of the test fills its entry, and the make made
    /// again creates the `VkPipeline` from that entry alone, with the fail-on-compile-required
    /// flag, counted, leaving the device's own pipeline cache's data as it was; the fill answers
    /// the helper's device creation and compile times. The content holds no shader module: a
    /// later variant, an indirect dispatch's at its own size, is refused unfilled with a request of
    /// its own, and once filled is made from its entry. A breach recorded for the request refuses a
    /// later device's make, with no helper asked. A memory breach kept under ceiling 0 is a miss
    /// on a device given ceiling 1, which asks for the same fill, and one kept there refuses there.
    #[test]
    fn a_kernel_past_the_stage_bound_is_made_only_from_its_helpers_fill() {
        let descriptor = tiled();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        // Whether each driver keeps a creation in its pipeline cache, asked while the kernel is
        // within the bound and compiles in this process.
        let keeps = (devices.iter())
            .map(|(name, physical)| {
                keeps_creations(name, physical, |device| {
                    let state = make(device).unwrap_or_else(|error| panic!("{name}: {error}"));
                    (state.finish_pipeline())
                        .unwrap_or_else(|error| panic!("{name}: finished: {error}"));
                })
            })
            .collect::<Vec<_>>();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for ((name, physical), keeps) in devices.iter().zip(keeps) {
            let refused = make(&on(name, physical, None, 0)).err();
            assert!(
                matches!(
                    refused,
                    Some(Error::Unsupported(Gap::StageSize {
                        cause: StageGap::NoCacheDirectory,
                        ..
                    }))
                ),
                "{name}: {refused:?}"
            );
            let scratch = Scratch::new("stage-fill");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !crate::tests::keeps_parts(name, &device) {
                let refused = make(&device).err();
                assert!(
                    matches!(
                        refused,
                        Some(Error::Unsupported(Gap::StageSize {
                            cause: StageGap::NoPipelineCache,
                            ..
                        }))
                    ),
                    "{name}: {refused:?}"
                );
                continue;
            }
            let unfilled = || match make(&device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {:?}", other.err()),
            };
            let request = unfilled();
            assert!(request.weight() > 1, "{name}: {request:?}");
            // Each make of the pipeline asks for the same fill.
            assert_eq!(unfilled(), request, "{name}");
            let core = device.core();
            // SAFETY: the device is the caches'.
            let shared = unsafe { core.caches.data(&core.device) }.map(|data| data.len());
            let fill = |request: &StageRequest| fill(name, &instance, &device, request);
            let spans = fill(&request);
            // The helper's own times: its device's creation and its compile, each a span.
            assert!(spans.device_nanos > 0, "{name}: {spans:?}");
            assert!(spans.compile_nanos > 0, "{name}: {spans:?}");
            let counters = device.counters();
            assert_eq!(counters.metrics().stage_fills, 1, "{name}");
            if !keeps {
                // The fill's entry is the helper's cache data, which holds nothing of its compile
                // on this driver: the make is answered compile-required, kept as a breach.
                let refused = make(&device).err();
                assert!(
                    matches!(
                        refused,
                        Some(Error::Unsupported(Gap::StageSize {
                            cause: StageGap::Breach(StageBreach::CompileRequired),
                            ..
                        }))
                    ),
                    "{name}: {refused:?}"
                );
                continue;
            }
            let state = make(&device).unwrap_or_else(|error| panic!("{name}: {error}"));
            let metrics = counters.metrics();
            assert_eq!(metrics.pipelines_from_stage_fills, 1, "{name}");
            // SAFETY: as above.
            let after = unsafe { core.caches.data(&core.device) }.map(|data| data.len());
            assert_eq!(after, shared, "{name}: the device's own pipeline cache");
            // A later variant, an indirect dispatch's at its own threadgroup size, asks for a
            // fill of its own, and once filled is made from its entry, with a module of its own.
            let (dispatch, size) = (Dispatch::Indirect, [8, 1, 1]);
            let later = match state.prepare_dispatch(dispatch, size, &[], [1, 1]) {
                Err(Error::StageUnfilled(later)) => later,
                other => panic!("{name}: {other:?}"),
            };
            assert_ne!(later, request, "{name}: the later variant's pipeline");
            fill(&later);
            (state.prepare_dispatch(dispatch, size, &[], [1, 1]))
                .unwrap_or_else(|error| panic!("{name}: the later variant: {error}"));
            let made = state.dispatch_variant(dispatch, size, &[], [1, 1]);
            assert_eq!(made.map(|(_, made)| made), Some(true), "{name}");
            let metrics = counters.metrics();
            assert_eq!(metrics.stage_fills, 2, "{name}");
            assert_eq!(metrics.pipelines_from_stage_fills, 2, "{name}");
            drop(state);
            drop(device);
            let breached = |device: &Device| {
                device.record_stage_breach(&request, StageBreach::Memory);
                let refused = make(device).err();
                assert!(
                    matches!(
                        refused,
                        Some(Error::Unsupported(Gap::StageSize {
                            cause: StageGap::Breach(StageBreach::Memory),
                            ..
                        }))
                    ),
                    "{name}: {refused:?}"
                );
            };
            // A breach refuses a later device's make, with no helper asked.
            let device = on(name, physical, Some(&scratch.0), 0);
            breached(&device);
            drop(device);
            // That memory breach, kept under ceiling 0, is a miss on a device given ceiling 1,
            // which asks for the same fill; one kept there refuses there.
            let device = on(name, physical, Some(&scratch.0), 1);
            match make(&device) {
                Err(Error::StageUnfilled(again)) => assert_eq!(again, request, "{name}"),
                other => panic!("{name}: {:?}", other.err()),
            }
            breached(&device);
            println!(
                "{name}: refused unfilled, filled by its helper (device {} ms, compile {} ms), made \
                 from the entry alone, refused by its memory breach at ceiling 0, asked again at \
                 ceiling 1, then refused by a breach kept there",
                spans.device_nanos / 1_000_000,
                spans.compile_nanos / 1_000_000
            );
        }
    }

    /// A variant lowered at its first need is held to the stage bound as the plain module is: with
    /// the bound below every kernel's weight, an observing kernel that takes a threadgroup memory
    /// length has no main pipeline, so its state is made; the `prepare_dispatch` of a ragged grid
    /// lowers the partial-threadgroups variant and is refused, [`Error::StageUnfilled`] where the
    /// device keeps stage entries, else [`Gap::StageSize`], and so is a second one, which lowers
    /// nothing, and the dispatch, each of the same request. So is one whose length nears the
    /// device's threadgroup memory limit, where the bytes the variant adds, known once it is
    /// lowered, may round the length otherwise than the key read before did, or pass the limit,
    /// which the dispatch refuses and the calls make nothing for. Where the driver keeps its
    /// compiles in its cache, one fill of that request makes the dispatch's pipeline.
    #[test]
    fn a_variant_past_the_stage_bound_is_refused_at_its_first_need() {
        let name = "icb_replay_grid_template";
        let bitcode = llvm_assemble(&engine_dir().join(format!("{name}.ll")));
        let library = Library::from_air(&bitcode).expect("the library");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(library.function(name).expect("the kernel")),
        ));
        // Another content, whose variant is not lowered when the first one's is.
        let mut bounded = descriptor.clone();
        bounded.max_total_threads_per_threadgroup = Some(512);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        // Asked while the kernel is within the bound and compiles in this process.
        let (grid, size) = ([131, 1, 1], [64, 1, 1]);
        let ragged = Dispatch::Threads(grid);
        let make = |name: &str, device: &Device, descriptor: &ComputePipelineDescriptor| {
            (device.new_compute_pipeline_state(descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: the state: {error}"))
        };
        let keeps = (devices.iter())
            .map(|(name, physical)| {
                keeps_creations(name, physical, |device| {
                    (make(name, device, &descriptor))
                        .prepare_dispatch(ragged, size, &[(0, 256)], [1, 1])
                        .unwrap_or_else(|error| panic!("{name}: prepared: {error}"));
                })
            })
            .collect::<Vec<_>>();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for ((name, physical), keeps) in devices.iter().zip(keeps) {
            let scratch = Scratch::new("stage-variant");
            let device = on(name, physical, Some(&scratch.0), 0);
            let kept = crate::tests::keeps_parts(name, &device);
            let limit = device.core().limits.max_shared_memory;
            let queue = device.new_command_queue(1).expect("a queue");
            for (descriptor, length) in [(&descriptor, 256), (&bounded, limit - 256)] {
                let state = make(name, &device, descriptor);
                // The directory may hold the other content's lowering of the variant.
                let lowered = || {
                    let metrics = device.counters().metrics();
                    metrics.translations + metrics.translations_loaded
                };
                let created = lowered();
                let prepare = || state.prepare_dispatch(ragged, size, &[(0, length)], [1, 1]);
                let key = || state.dispatch_variant(ragged, size, &[(0, length)], [1, 1]);
                let dispatch = || {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    encoder.set_compute_pipeline_state(&state).expect("a state");
                    (encoder.set_threadgroup_memory_length(length, 0)).expect("a length");
                    let dispatched = encoder.dispatch_threads(grid, size);
                    encoder.end_encoding();
                    dispatched
                };
                let before = key();
                let first = prepare();
                let at_need = lowered();
                assert!(at_need > created, "{name}: the variant lowered by the call");
                let moved = key().map(|(key, _)| key) != before.map(|(key, _)| key);
                assert!(!(moved && length == 256), "{name}: the key moved");
                let answers = [first.map(|_| ()), prepare().map(|_| ()), dispatch()];
                assert_eq!(lowered(), at_need, "{name}: the variant lowered once");
                let what = format!("{name}: {length} bytes, stage entries kept {kept}");
                let mut request = None;
                match &answers {
                    [Err(Error::StageUnfilled(a)), Err(Error::StageUnfilled(b)), Err(Error::StageUnfilled(c))]
                        if kept =>
                    {
                        assert!(a == b && a == c, "{what}: one request");
                        request = Some(a);
                    }
                    [Err(Error::Unsupported(Gap::StageSize { .. })), Err(Error::Unsupported(Gap::StageSize { .. })), Err(Error::Unsupported(Gap::StageSize { .. }))]
                        if !kept => {}
                    // The variant's own bytes pass the limit: no pipeline is looked for.
                    [Ok(()), Ok(()), Err(Error::Limit(Limit::ThreadgroupMemory { .. }))]
                        if length != 256 => {}
                    other => panic!("{what}: {other:?}"),
                }
                println!(
                    "{what}: refused alike, the key moved {moved}: {:?}",
                    answers[2]
                );
                if let Some(request) = request.filter(|_| keeps) {
                    fill(name, &instance, &device, request);
                    (dispatch()).unwrap_or_else(|error| panic!("{what}: filled once: {error}"));
                    let made = device.counters().metrics().pipelines_from_stage_fills;
                    assert_eq!(made, 1 + u64::from(length != 256), "{what}");
                }
            }
        }
    }

    /// A helper served over two pipes on a thread of the test fills `request`'s entry on `device`.
    pub(crate) fn fill(
        name: &str,
        instance: &crate::Instance,
        device: &Device,
        request: &StageRequest,
    ) -> StageSpans {
        fill_for(name, instance, device, request, false)
    }

    /// As [`fill`], or as a guess where `guessed`.
    fn fill_for(
        name: &str,
        instance: &crate::Instance,
        device: &Device,
        request: &StageRequest,
        guessed: bool,
    ) -> StageSpans {
        let (helper_in, to_helper) = std::io::pipe().expect("a pipe");
        let (from_helper, helper_out) = std::io::pipe().expect("a pipe");
        let served = std::thread::scope(|scope| {
            let helper = scope.spawn(move || {
                serve_stage(instance, DeviceOptions::default(), helper_in, helper_out)
            });
            let filled = match guessed {
                false => device.fill_stage(request, to_helper, from_helper),
                true => device.fill_guessed_stage(request, to_helper, from_helper),
            };
            (filled, helper.join().expect("the helper's thread"))
        });
        served.1.expect("the helper's pipes");
        (served.0).unwrap_or_else(|fill| panic!("{name}: the fill: {fill}"))
    }

    /// A guessed fill makes the pipeline as an asked one does: its entry is dated years back until
    /// the make from it, which has the cache thread date it now, once: with the cache thread's
    /// writes held, the make returns with the entry's date as it was, and a later make of the
    /// device dates it no more.
    #[test]
    fn a_guessed_fill_makes_its_pipeline_and_is_a_used_entry_from_then_on() {
        let descriptor = tiled();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        // Whether each driver keeps a creation in its pipeline cache, asked while the kernel is
        // within the bound and compiles in this process.
        let keeps = (devices.iter())
            .map(|(name, physical)| {
                keeps_creations(name, physical, |device| {
                    let state = make(device).unwrap_or_else(|error| panic!("{name}: {error}"));
                    (state.finish_pipeline())
                        .unwrap_or_else(|error| panic!("{name}: finished: {error}"));
                })
            })
            .collect::<Vec<_>>();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for ((name, physical), keeps) in devices.iter().zip(keeps) {
            let scratch = Scratch::new("stage-guessed-fill");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !keeps || !crate::tests::keeps_parts(name, &device) {
                skipped(name, "its pipeline cache keeps nothing of a creation");
                continue;
            }
            let stages = scratch.0.join("stages");
            let days_old = || {
                let mut entries = std::fs::read_dir(&stages).expect("the entries").flatten();
                let entry = entries.next().expect("one entry");
                assert!(entries.next().is_none(), "{name}: one entry");
                let used = entry.metadata().and_then(|entry| entry.modified());
                let age = used.expect("its time").elapsed().unwrap_or_default();
                age.as_secs() / (24 * 60 * 60)
            };
            let request = match make(&device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {:?}", other.err()),
            };
            fill_for(name, &instance, &device, &request, true);
            assert_eq!(device.counters().metrics().stage_fills, 1, "{name}");
            assert!(days_old() > 10_000, "{name}: a guess no make used");
            let caches = &device.core().caches;
            caches.stall_writes(true);
            make(&device).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                days_old() > 10_000,
                "{name}: the make opened no file to write"
            );
            let looked = device.counters().metrics().cache_lookup_nanos;
            assert!(looked > 0, "{name}: the time the make read its entry");
            caches.stall_writes(false);
            device.core().cache_thread.poke();
            within("the entry's date", || days_old() == 0);
            let old = SystemTime::now() - Duration::from_secs(60 * 24 * 60 * 60);
            let entry = std::fs::read_dir(&stages)
                .expect("the entries")
                .flatten()
                .next();
            let entry = File::options()
                .write(true)
                .open(entry.expect("one entry").path());
            (entry.and_then(|entry| entry.set_modified(old))).expect("its time");
            // The device keeps the content of a state that is gone, which would answer the make.
            let gone = device.forget_idle_contents(Duration::ZERO);
            assert_eq!(gone, 1, "{name}: the first state's content forgotten");
            make(&device).unwrap_or_else(|error| panic!("{name}: {error}"));
            let made = device.counters().metrics().pipelines_from_stage_fills;
            assert_eq!(made, 2, "{name}: each make read the entry");
            drop(device);
            assert_eq!(days_old(), 60, "{name}: marked once a device");
            println!("{name}: a guessed fill made its pipeline, and its entry counts as used");
        }
    }

    /// A state asks for one fill: with the stage bound below every kernel's weight, an observing
    /// kernel of a required threadgroup size has two pipelines at that size, its whole grids' and
    /// its ragged ones', each a fill of its own. The make is refused unfilled for the first alone,
    /// and made again after that fill it answers the state. A ragged grid's `prepare_dispatch` and
    /// its dispatch are refused for the second, with one request, while a whole grid's dispatch
    /// runs, and both go once that is filled. A breach kept for the second refuses no state of a
    /// later device: the ragged grid alone.
    #[test]
    fn a_state_past_the_stage_bound_asks_for_its_whole_grids_fill_alone() {
        let size = [64, 1, 1];
        let descriptor = observing(size);
        let (whole, ragged) = ([128, 1, 1], [131, 1, 1]);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        // Asked while the kernel is within the bound and compiles in this process.
        let keeps = (devices.iter())
            .map(|(name, physical)| {
                keeps_creations(name, physical, |device| {
                    let state = make(device).unwrap_or_else(|error| panic!("{name}: {error}"));
                    (state.finish_pipeline())
                        .unwrap_or_else(|error| panic!("{name}: finished: {error}"));
                })
            })
            .collect::<Vec<_>>();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for ((name, physical), keeps) in devices.iter().zip(keeps) {
            let scratch = Scratch::new("stage-ragged");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !crate::tests::keeps_parts(name, &device) || !keeps {
                skipped(name, "no entry of its driver's data makes a pipeline");
                continue;
            }
            let first = match make(&device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {:?}", other.err()),
            };
            fill(name, &instance, &device, &first);
            // As the device's first pipeline, it waits for the device's first compile.
            drop(crate::first_compile::hold(&[device.core()]));
            let waits = || device.counters().metrics().pipeline_cache_lock_waits;
            let before = waits();
            let state = make(&device)
                .unwrap_or_else(|error| panic!("{name}: made again after its fill: {error}"));
            assert_eq!(waits(), before + 1, "{name}: the first compile before it");
            let queue = device.new_command_queue(1).expect("a queue");
            let dispatch = |grid: [u32; 3]| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                let dispatched = encoder.dispatch_threads(grid, size);
                encoder.end_encoding();
                dispatched
            };
            let prepare = |state: &crate::ComputePipelineState| {
                state.prepare_dispatch(Dispatch::Threads(ragged), size, &[], [1, 1])
            };
            dispatch(whole).unwrap_or_else(|error| panic!("{name}: a whole grid: {error}"));
            let second = match prepare(&state).map(|_| ()) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: a ragged grid prepared: {other:?}"),
            };
            assert_ne!(second, first, "{name}: the ragged grids' pipeline");
            match dispatch(ragged) {
                Err(Error::StageUnfilled(request)) => assert_eq!(request, second, "{name}"),
                other => panic!("{name}: a ragged grid: {other:?}"),
            }
            fill(name, &instance, &device, &second);
            prepare(&state).unwrap_or_else(|error| panic!("{name}: prepared: {error}"));
            dispatch(ragged).unwrap_or_else(|error| panic!("{name}: a ragged grid: {error}"));
            let metrics = device.counters().metrics();
            let made = (metrics.stage_fills, metrics.pipelines_from_stage_fills);
            assert_eq!(made, (2, 2), "{name}");
            device.record_stage_breach(&second, StageBreach::Memory);
            drop((queue, state, device));
            let device = on(name, physical, Some(&scratch.0), 0);
            let state = make(&device)
                .unwrap_or_else(|error| panic!("{name}: with the ragged grids' refused: {error}"));
            let refused = prepare(&state).map(|_| ());
            assert!(
                matches!(refused, Err(Error::Unsupported(Gap::StageSize { .. }))),
                "{name}: {refused:?}"
            );
            println!("{name}: a state after one fill, its ragged grids after their own");
        }
    }

    /// A declared bound of threads is no size to fill at: with the stage bound below every kernel's
    /// weight, an observing kernel's state of a `maxTotalThreadsPerThreadgroup` of 512 and no
    /// required size is made with no fill asked, and a dispatch at 64 threads a threadgroup is
    /// refused for the pipeline at 64, unfilled where the device keeps stage entries; the one at
    /// the bound is another.
    #[test]
    fn a_state_past_the_stage_bound_asks_for_no_fill_at_a_bound_of_threads() {
        let mut descriptor = observing([1, 1, 1]);
        descriptor.required_threads_per_threadgroup = None;
        descriptor.max_total_threads_per_threadgroup = Some(512);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for (name, physical) in &devices {
            let scratch = Scratch::new("stage-declared");
            let device = on(name, physical, Some(&scratch.0), 0);
            let kept = crate::tests::keeps_parts(name, &device);
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: the state: {error}"));
            let at = |width: u32| {
                let grid = Dispatch::Threadgroups([2, 1, 1]);
                match state.prepare_dispatch(grid, [width, 1, 1], &[], [1, 1]) {
                    Err(Error::StageUnfilled(request)) if kept => Some(request),
                    Err(Error::Unsupported(Gap::StageSize { .. })) if !kept => None,
                    other => panic!("{name}: {width} threads: {:?}", other.map(|_| ())),
                }
            };
            let requests = [at(64), at(512)];
            assert!(!kept || requests[0] != requests[1], "{name}: {requests:?}");
            println!("{name}: a state of a bound of threads asks for no fill; entries kept {kept}");
        }
    }

    /// Calls at once for one pipeline past the stage bound give one answer: with the bound below
    /// every kernel's weight, four threads that prepare one dispatch of a state at once are each
    /// refused, unfilled with one request where the device keeps stage entries, else for its
    /// weight, over 200 rounds: none answers that the pipeline is made or being made.
    #[test]
    fn calls_at_once_for_one_pipeline_past_the_stage_bound_give_one_answer() {
        let mut descriptor = observing([1, 1, 1]);
        descriptor.required_threads_per_threadgroup = None;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for (name, physical) in &devices {
            let scratch = Scratch::new("stage-at-once");
            let device = on(name, physical, Some(&scratch.0), 0);
            let kept = crate::tests::keeps_parts(name, &device);
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: the state: {error}"));
            let grid = Dispatch::Threadgroups([2, 1, 1]);
            let prepare = || state.prepare_dispatch(grid, [64, 1, 1], &[], [1, 1]).err();
            let answers = at_once(&prepare);
            one_answer(name, kept, &answers);
            println!("{name}: {} calls gave one answer", answers.len());
        }
    }

    /// What `call` answers on each of four threads that start it at once, in each of 200 rounds.
    fn at_once<T: Send>(call: &(impl Fn() -> T + Sync)) -> Vec<T> {
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let threads = [(); 4].map(|()| {
                scope.spawn(|| {
                    let round = |_| {
                        start.wait();
                        call()
                    };
                    (0..200).map(round).collect::<Vec<T>>()
                })
            });
            let joined = threads.map(|thread| thread.join().expect("a thread of calls"));
            joined.into_iter().flatten().collect()
        })
    }

    /// Each of `answers` is the stage bound's: unfilled, of one request, where the device keeps
    /// stage entries (`kept`), else the refusal of a device that keeps none.
    #[track_caller]
    fn one_answer(name: &str, kept: bool, answers: &[Option<Error>]) {
        let request = answers.iter().find_map(|answer| match answer {
            Some(Error::StageUnfilled(request)) => Some(request),
            _ => None,
        });
        for (at, answer) in answers.iter().enumerate() {
            match answer {
                Some(Error::StageUnfilled(asked)) if kept => {
                    assert_eq!(Some(asked), request, "{name}: call {at}");
                }
                Some(Error::Unsupported(Gap::StageSize { .. })) if !kept => {}
                other => panic!("{name}: call {at} of {}: {other:?}", answers.len()),
            }
        }
    }

    /// Cache data the driver answers compile-required for stays the pipeline's entry: the make is
    /// refused for it and nothing is written; the device's next make is refused with no entry read
    /// (the file is away), and a later device tries the entry again, the driver's answer refusing
    /// it, with no fill asked. The entry here is the data of an empty cache, which
    /// holds the device's header and no pipeline. The threadgroup size is one no pipeline of this
    /// test is ever made at, so the driver's own cache on disk holds none either.
    #[test]
    fn an_entry_the_driver_would_compile_again_is_kept_and_tried_by_a_later_device() {
        let descriptor = observing([37, 3, 1]);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for (name, physical) in &devices {
            let scratch = Scratch::new("stage-compile-required");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !crate::tests::keeps_parts(name, &device) {
                skipped(name, "its device keeps no entry");
                continue;
            }
            let make = |device: &Device| {
                (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .map(|_| ())
            };
            let request = match make(&device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {other:?}"),
            };
            let raw = &device.core().device;
            // SAFETY: the cache is the device's, made with no data, and used by nothing else.
            let empty = unsafe {
                let info = ash::vk::PipelineCacheCreateInfo::default();
                let cache = raw.create_pipeline_cache(&info, None).expect("a cache");
                let data = raw.get_pipeline_cache_data(cache).expect("its data");
                raw.destroy_pipeline_cache(cache, None);
                data
            };
            // A breach kept for the request names its entry's file by the pipeline's key.
            device.record_stage_breach(&request, StageBreach::Memory);
            let stages = scratch.0.join(crate::stage::STAGES);
            let path = (std::fs::read_dir(&stages).expect("the entries"))
                .map(|entry| entry.expect("an entry").path())
                .next()
                .expect("the breach's entry");
            let hex = path
                .file_name()
                .and_then(|name| name.to_str())
                .expect("a key");
            let key = std::array::from_fn(|at| {
                u8::from_str_radix(&hex[2 * at..][..2], 16).expect("a key's byte")
            });
            let data = Entry::Data(empty);
            assert!(keep_entry(&stages, &key, &data, crate::stage::STAGE_BOUNDS));
            let kept = || std::fs::read(&path).expect("the entry");
            let entry = kept();
            let refused = |device: &Device, what: &str| {
                let refused = make(device);
                assert!(
                    matches!(
                        refused,
                        Err(Error::Unsupported(Gap::StageSize {
                            cause: StageGap::Breach(StageBreach::CompileRequired),
                            ..
                        }))
                    ),
                    "{name}: {what}: {refused:?}"
                );
            };
            refused(&device, "the first make");
            assert!(kept() == entry, "{name}: the entry stays");
            let away = scratch.0.join("away");
            std::fs::rename(&path, &away).expect("the entry away");
            refused(&device, "a second make");
            std::fs::rename(&away, &path).expect("the entry back");
            drop(device);
            let later = on(name, physical, Some(&scratch.0), 0);
            assert!(!later.core().unloaded.holds(&key), "{name}: a later device");
            refused(&later, "a later device's");
            assert!(
                later.core().unloaded.holds(&key),
                "{name}: it tried the entry"
            );
            assert!(kept() == entry, "{name}: the entry stays");
            println!("{name}: an entry the driver would compile again, kept over three makes");
        }
    }

    /// The digest of `device`'s enables as it is without the presenting extensions' exception:
    /// every enabled extension's name, the consumer's features and the translator's profile.
    fn whole_digest(device: &Device) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for name in device.extensions() {
            h.update(name.as_bytes_with_nul());
        }
        for feature in device.features() {
            h.update(format!("{feature:?};"));
        }
        h.update(device.core().translator.profile().fingerprint());
        h.finalize().into()
    }

    /// A consumer that comes to enable `VK_KHR_present_id` and `VK_KHR_present_wait` compiles no
    /// kept stage again. On a device that enables neither, the digest of its enables is the whole
    /// one, so the keys of the entries kept before are the keys now. A device that enables both has
    /// that digest too: it asks for the same fill, and makes the kernel from the entry the device
    /// without them kept, whose helper opened its own device without them. A device that offers
    /// neither extension (lavapipe) is held to the first part alone, and one whose driver keeps no
    /// creation to the digest and the request.
    #[test]
    fn a_kept_stage_serves_a_device_with_the_presenting_extensions() {
        use crate::DeviceExtension;
        use ash::{khr, vk};
        let descriptor = tiled();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        crate::stage::TEST_BOUND.store(1, Relaxed);
        for (name, physical) in &devices {
            let scratch = Scratch::new("stage-present");
            let without = on(name, physical, Some(&scratch.0), 0);
            assert_eq!(
                without.core().enables(),
                whole_digest(&without),
                "{name}: the digest of a device that enables neither"
            );
            let options = DeviceOptions {
                pipeline_cache_dir: Some(scratch.0.clone()),
                extensions: vec![
                    DeviceExtension::with_features(
                        khr::present_id::NAME,
                        vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true),
                        |answer| answer.present_id == vk::TRUE,
                    ),
                    DeviceExtension::with_features(
                        khr::present_wait::NAME,
                        vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true),
                        |answer| answer.present_wait == vk::TRUE,
                    ),
                ],
                ..DeviceOptions::default()
            };
            let with =
                Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
            let enabled = with.extensions();
            if ![khr::present_id::NAME, khr::present_wait::NAME]
                .iter()
                .all(|&asked| enabled.iter().any(|name| name.as_c_str() == asked))
            {
                skipped(name, "offers no pair of presenting extensions");
                continue;
            }
            assert_eq!(
                with.core().enables(),
                without.core().enables(),
                "{name}: the digest with the presenting extensions"
            );
            if !crate::tests::keeps_parts(name, &without) {
                skipped(name, "keeps no blob, so the digest is held alone");
                continue;
            }
            let unfilled = |device: &Device| match make(device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {:?}", other.err()),
            };
            let request = unfilled(&without);
            assert_eq!(unfilled(&with), request, "{name}: the same fill");
            let helpers: &crate::Instance = &instance;
            let (helper_in, to_helper) = std::io::pipe().expect("a pipe");
            let (from_helper, helper_out) = std::io::pipe().expect("a pipe");
            let (filled, served) = std::thread::scope(|scope| {
                let helper = scope.spawn(move || {
                    serve_stage(helpers, DeviceOptions::default(), helper_in, helper_out)
                });
                let filled = without.fill_stage(&unfilled(&with), to_helper, from_helper);
                (filled, helper.join().expect("the helper's thread"))
            });
            served.expect("the helper's pipes");
            filled.unwrap_or_else(|fill| panic!("{name}: the fill: {fill}"));
            drop(without);
            match make(&with) {
                Ok(_) => {
                    let metrics = with.counters().metrics();
                    assert_eq!(metrics.pipelines_from_stage_fills, 1, "{name}");
                    assert_eq!(metrics.stage_fills, 0, "{name}");
                    println!("{name}: made from the entry kept without the extensions");
                }
                // A driver whose cache data holds nothing of the helper's compile.
                Err(Error::Unsupported(Gap::StageSize {
                    cause: StageGap::Breach(StageBreach::CompileRequired),
                    ..
                })) => println!("{name}: keeps no creation, the request held alone"),
                Err(error) => panic!("{name}: {error}"),
            }
        }
    }

    /// A time breach, kept as the consumer keeps one for a helper past its time limit, refuses the
    /// pipeline's makes in its own device's life alone. A later device on the same directory asks
    /// for the same fill, once; a fill there takes the breach's place, so the device after it
    /// makes the pipeline from that entry. A time breach kept after the fill, by a device before
    /// its make, is a first again, refused there: a later device asks past it, and the breach
    /// that device keeps is the second life's, which refuses on every device after it, with no
    /// fill asked.
    #[test]
    fn a_time_breach_is_asked_once_more_by_a_later_device() {
        let descriptor = tiled();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        // Whether each driver keeps a creation in its pipeline cache, asked while the kernel is
        // within the bound and compiles in this process: where it keeps none, a fill's entry makes
        // no pipeline, so no device life here is made from one.
        let keeps = (devices.iter())
            .map(|(name, physical)| {
                keeps_creations(name, physical, |device| {
                    let state = make(device).unwrap_or_else(|error| panic!("{name}: {error}"));
                    (state.finish_pipeline())
                        .unwrap_or_else(|error| panic!("{name}: finished: {error}"));
                })
            })
            .collect::<Vec<_>>();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        let helpers: &crate::Instance = &instance;
        for ((name, physical), keeps) in devices.iter().zip(keeps) {
            let scratch = Scratch::new("stage-time-lives");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !keeps || !crate::tests::keeps_parts(name, &device) {
                skipped(name, "its pipeline cache keeps nothing of a creation");
                continue;
            }
            let request = match make(&device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {:?}", other.err()),
            };
            let refused = |what: &str, device: &Device| {
                let refused = make(device).err();
                assert!(
                    matches!(
                        refused,
                        Some(Error::Unsupported(Gap::StageSize {
                            cause: StageGap::Breach(StageBreach::Time),
                            ..
                        }))
                    ),
                    "{name}: {what}: {refused:?}"
                );
            };
            let asked = |what: &str, device: &Device| match make(device) {
                Err(Error::StageUnfilled(again)) => assert_eq!(again, request, "{name}: {what}"),
                other => panic!("{name}: {what}: {:?}", other.err()),
            };
            // The first life keeps the breach, and is refused.
            device.record_stage_breach(&request, StageBreach::Time);
            refused("the first life", &device);
            drop(device);
            // The second asks once more, and a helper's fill takes the breach's place.
            let device = on(name, physical, Some(&scratch.0), 0);
            asked("the second life", &device);
            let (helper_in, to_helper) = std::io::pipe().expect("a pipe");
            let (from_helper, helper_out) = std::io::pipe().expect("a pipe");
            let filled = std::thread::scope(|scope| {
                let helper = scope.spawn(move || {
                    serve_stage(helpers, DeviceOptions::default(), helper_in, helper_out)
                });
                let filled = device.fill_stage(&request, to_helper, from_helper);
                helper
                    .join()
                    .expect("the helper's thread")
                    .expect("the helper's pipes");
                filled
            });
            filled.unwrap_or_else(|fill| panic!("{name}: the fill: {fill}"));
            make(&device).unwrap_or_else(|error| panic!("{name}: after the fill: {error}"));
            drop(device);
            // The third makes it from the fill.
            let device = on(name, physical, Some(&scratch.0), 0);
            make(&device).unwrap_or_else(|error| panic!("{name}: the third life: {error}"));
            drop(device);
            // A time breach the fourth keeps before its make is a first again, refused there.
            let device = on(name, physical, Some(&scratch.0), 0);
            device.record_stage_breach(&request, StageBreach::Time);
            refused("the fourth life, its own breach", &device);
            drop(device);
            // The fifth asks past it; its own breach is the second life's.
            let device = on(name, physical, Some(&scratch.0), 0);
            asked("the fifth life", &device);
            device.record_stage_breach(&request, StageBreach::Time);
            refused("the fifth life, the second breach", &device);
            drop(device);
            // Every later device is refused, with no fill asked.
            let device = on(name, physical, Some(&scratch.0), 0);
            refused("the sixth life", &device);
            assert_eq!(device.counters().metrics().stage_fills, 0, "{name}");
            println!(
                "{name}: a time breach refused its own life, was asked past once by the next, \
                 cleared by its fill; kept again, asked past once, then refused in every life"
            );
        }
    }

    /// A cache directory that takes no entry, as one on a full disk, throws no compile away: the fill
    /// holds, counted as unwritten, its device makes the pipeline from memory, a second make too,
    /// and once the directory takes entries again a make writes the entry, from which a later device
    /// makes the pipeline with no helper asked.
    #[test]
    fn a_fill_the_cache_directory_does_not_take_is_made_from_memory() {
        let descriptor = tiled();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        // Whether each driver keeps a creation in its pipeline cache, asked while the kernel is
        // within the bound and compiles in this process.
        let keeps = (devices.iter())
            .map(|(name, physical)| {
                keeps_creations(name, physical, |device| {
                    let state = make(device).unwrap_or_else(|error| panic!("{name}: {error}"));
                    (state.finish_pipeline())
                        .unwrap_or_else(|error| panic!("{name}: finished: {error}"));
                })
            })
            .collect::<Vec<_>>();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        let helpers: &crate::Instance = &instance;
        for ((name, physical), keeps) in devices.iter().zip(keeps) {
            let scratch = Scratch::new("stage-unwritten");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !keeps || !crate::tests::keeps_parts(name, &device) {
                skipped(name, "its pipeline cache keeps nothing of a creation");
                continue;
            }
            // A file where the directory of the entries would be, so no entry is written.
            std::fs::create_dir_all(&scratch.0).expect("the cache directory");
            let stages = scratch.0.join("stages");
            std::fs::write(&stages, b"in the way").expect("a file");
            let request = match make(&device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {:?}", other.err()),
            };
            let (helper_in, to_helper) = std::io::pipe().expect("a pipe");
            let (from_helper, helper_out) = std::io::pipe().expect("a pipe");
            let filled = std::thread::scope(|scope| {
                let helper = scope.spawn(move || {
                    serve_stage(helpers, DeviceOptions::default(), helper_in, helper_out)
                });
                let filled = device.fill_stage(&request, to_helper, from_helper);
                (helper.join().expect("the helper's thread")).expect("the helper's pipes");
                filled
            });
            filled.unwrap_or_else(|fill| panic!("{name}: the fill: {fill}"));
            let counters = device.counters();
            assert_eq!(counters.metrics().stage_fills, 1, "{name}");
            assert_eq!(counters.metrics().stage_fills_unwritten, 1, "{name}");
            // Each make is of a content the device has forgotten, so each creates the pipeline.
            for what in ["the first make", "a make once the first was forgotten"] {
                make(&device).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                assert_eq!(
                    device.forget_idle_contents(std::time::Duration::ZERO),
                    1,
                    "{name}"
                );
            }
            assert_eq!(counters.metrics().pipelines_from_stage_fills, 2, "{name}");
            // The directory takes entries again: the next make writes the one it is made from.
            std::fs::remove_file(&stages).expect("the file goes");
            make(&device).unwrap_or_else(|error| panic!("{name}: with room again: {error}"));
            drop((counters, device));
            let device = on(name, physical, Some(&scratch.0), 0);
            make(&device).unwrap_or_else(|error| panic!("{name}: a later device: {error}"));
            assert_eq!(device.counters().metrics().stage_fills, 0, "{name}");
            println!(
                "{name}: a fill the directory did not take made its pipeline from memory twice, \
                 was written by the next make, and made it on a later device"
            );
        }
    }

    /// A helper that ends before its reply, as one whose driver faults in the compile does, gives
    /// the fill [`crate::StageFill::Ended`]; the consumer keeps that end as
    /// [`StageBreach::Ended`], and the next make is refused ([`Gap::StageSize`]) with no helper
    /// asked again. A later device on the same directory asks for the same fill once more, as a
    /// host short of memory can have ended the helper; a second end kept there refuses there and on
    /// every device after it, with no fill counted.
    #[test]
    fn a_helper_that_ends_before_its_reply_is_kept_as_an_ended_breach() {
        let descriptor = tiled();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        let refused_as_ended = |name: &str, device: &Device| {
            let refused = make(device).err();
            assert!(
                matches!(
                    refused,
                    Some(Error::Unsupported(Gap::StageSize {
                        cause: StageGap::Breach(StageBreach::Ended),
                        ..
                    }))
                ),
                "{name}: {refused:?}"
            );
        };
        for (name, physical) in &devices {
            let scratch = Scratch::new("stage-ended-device");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !crate::tests::keeps_parts(name, &device) {
                skipped(name, "its pipeline cache keeps nothing of a creation");
                continue;
            }
            let request = match make(&device) {
                Err(Error::StageUnfilled(request)) => request,
                other => panic!("{name}: {:?}", other.err()),
            };
            // The helper reads the request whole and ends with no reply.
            let (mut helper_in, to_helper) = std::io::pipe().expect("a pipe");
            let (from_helper, helper_out) = std::io::pipe().expect("a pipe");
            let filled = std::thread::scope(|scope| {
                scope.spawn(move || {
                    std::io::copy(&mut helper_in, &mut std::io::sink()).expect("the request");
                    drop(helper_out);
                });
                device.fill_stage(&request, to_helper, from_helper)
            });
            assert_eq!(filled.err(), Some(crate::StageFill::Ended), "{name}");
            device.record_stage_breach(&request, StageBreach::Ended);
            refused_as_ended(name, &device);
            drop(device);
            let device = on(name, physical, Some(&scratch.0), 0);
            match make(&device) {
                Err(Error::StageUnfilled(again)) => assert_eq!(again, request, "{name}"),
                other => panic!("{name}: a later device, one end: {:?}", other.err()),
            }
            device.record_stage_breach(&request, StageBreach::Ended);
            refused_as_ended(name, &device);
            drop(device);
            let device = on(name, physical, Some(&scratch.0), 0);
            refused_as_ended(name, &device);
            assert_eq!(device.counters().metrics().stage_fills, 0, "{name}");
            println!(
                "{name}: a helper's own end before its reply refused its own life, was asked past \
                 once by the next, and kept there refused in every life"
            );
        }
    }

    /// A helper whose compile ended out of host memory, out of device memory or with the device lost
    /// gives the fill that result, and nothing is kept of it: the next make, and a later device's on
    /// the same directory, asks for the same fill again. Any other result is the driver's answer to
    /// the kernel, kept as [`StageBreach::Compile`]: the next make and a later device's are refused
    /// ([`Gap::StageSize`]) with no helper asked again.
    #[test]
    fn a_compile_the_host_failed_is_asked_again_and_one_the_driver_failed_is_kept() {
        use ash::vk;
        let descriptor = tiled();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let make = |device: &Device| {
            device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
        };
        let results = [
            (vk::Result::ERROR_OUT_OF_HOST_MEMORY, false),
            (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, false),
            (vk::Result::ERROR_DEVICE_LOST, false),
            (vk::Result::ERROR_UNKNOWN, true),
        ];
        for (name, physical) in &devices {
            for (result, kept) in results {
                let scratch = Scratch::new("stage-compile-result");
                let device = on(name, physical, Some(&scratch.0), 0);
                if !crate::tests::keeps_parts(name, &device) {
                    skipped(name, "its pipeline cache keeps nothing of a creation");
                    break;
                }
                let request = match make(&device) {
                    Err(Error::StageUnfilled(request)) => request,
                    other => panic!("{name}: {:?}", other.err()),
                };
                // The helper reads the request whole and replies as its compile ended: the
                // request's key, the status of a failed compile, 1, and the result.
                let (mut helper_in, to_helper) = std::io::pipe().expect("a pipe");
                let (from_helper, mut helper_out) = std::io::pipe().expect("a pipe");
                let filled = std::thread::scope(|scope| {
                    scope.spawn(move || {
                        let Ok(request) = crate::stage::read_frame(&mut helper_in) else {
                            panic!("the request does not read");
                        };
                        let raw = result.as_raw().to_le_bytes();
                        let reply = [&request[..32], &1u32.to_le_bytes(), &raw].concat();
                        crate::stage::write_frame(&mut helper_out, &reply).expect("the reply");
                    });
                    device.fill_stage(&request, to_helper, from_helper)
                });
                let compile = crate::StageFill::Compile(result);
                assert_eq!(filled.err(), Some(compile), "{name}");
                let answered = |what: &str, device: &Device| match make(device) {
                    Err(Error::StageUnfilled(again)) if !kept => {
                        assert_eq!(again, request, "{name}: {result:?}: {what}");
                    }
                    Err(Error::Unsupported(Gap::StageSize {
                        cause: StageGap::Breach(StageBreach::Compile),
                        ..
                    })) if kept => {}
                    other => panic!("{name}: {result:?}: {what}: {:?}", other.err()),
                };
                answered("the next make", &device);
                drop(device);
                let device = on(name, physical, Some(&scratch.0), 0);
                answered("a later device's make", &device);
                println!("{name}: a compile's {result:?}: kept {kept}");
            }
        }
    }

    /// A helper killed mid-make, as the consumer's memory cap or its time limit kills one while
    /// it writes its reply, ends the fill at once: the reply cut short is
    /// [`crate::StageFill::Ended`]. The breach the consumer keeps for that kill,
    /// [`StageBreach::Memory`] or [`StageBreach::Time`], then answers every make of the pipeline
    /// with its typed refusal ([`Gap::StageSize`]) as the call returns: four makes on threads of
    /// their own at once, and a later device's on the same directory, with no helper asked again
    /// and no fill counted; but a time breach kept in one device life alone, which a later device
    /// asks past once (the same request), and refuses there once kept in that life too. Every call
    /// is given the tests' patience on a thread of its own, so one that waits for good fails the
    /// test rather than hanging it.
    #[test]
    fn a_helper_killed_mid_make_leaves_every_make_its_refusal_at_once() {
        use crate::tests::command::on_device::PATIENCE;
        use std::io::{Read, Write};
        use std::sync::{mpsc, Arc};
        let descriptor = tiled();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let descriptor = Arc::new(descriptor);
        // The make on a thread of its own, its answer given the tests' patience.
        let bounded = |what: &str, device: &Device| {
            let (answer, answered) = mpsc::channel();
            let (device, descriptor) = (device.clone(), Arc::clone(&descriptor));
            std::thread::spawn(move || {
                let made = (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .err();
                // The clone goes before the answer, so the caller's drop is the device's last and
                // no thread of the test destroys it while the process exits.
                drop(device);
                let _ = answer.send(made);
            });
            answered
                .recv_timeout(PATIENCE)
                .unwrap_or_else(|_| panic!("{what}: no answer within the tests' patience"))
        };
        for (name, physical) in &devices {
            for breach in [StageBreach::Memory, StageBreach::Time] {
                let scratch = Scratch::new("stage-killed");
                let device = on(name, physical, Some(&scratch.0), 0);
                if !crate::tests::keeps_parts(name, &device) {
                    skipped(name, "its pipeline cache keeps nothing of a creation");
                    break;
                }
                let request = match bounded(name, &device) {
                    Some(Error::StageUnfilled(request)) => request,
                    other => panic!("{name}: {other:?}"),
                };
                // The helper reads the request whole and is killed partway through its reply.
                let (mut helper_in, to_helper) = std::io::pipe().expect("a pipe");
                let (from_helper, mut helper_out) = std::io::pipe().expect("a pipe");
                std::thread::spawn(move || {
                    let mut request = Vec::new();
                    helper_in.read_to_end(&mut request).expect("the request");
                    let mut reply = Vec::new();
                    crate::stage::write_frame(&mut reply, &[0x5a; 4096]).expect("a frame");
                    let _ = helper_out.write_all(&reply[..reply.len() / 2]);
                });
                let (filled, fill) = mpsc::channel();
                let (filler, asked) = (device.clone(), request.clone());
                std::thread::spawn(move || {
                    let fill = filler.fill_stage(&asked, to_helper, from_helper);
                    // As in `bounded`: the clone goes before the answer.
                    drop(filler);
                    let _ = filled.send(fill);
                });
                let filled = fill.recv_timeout(PATIENCE);
                let filled = filled.unwrap_or_else(|_| panic!("{name}: the fill never ended"));
                assert_eq!(filled.err(), Some(crate::StageFill::Ended), "{name}");
                device.record_stage_breach(&request, breach);
                let refused = |what: &str, device: &Device| {
                    let refused = bounded(what, device);
                    assert!(
                        matches!(
                            refused,
                            Some(Error::Unsupported(Gap::StageSize {
                                cause: StageGap::Breach(kept),
                                ..
                            })) if kept == breach
                        ),
                        "{what}: {refused:?}"
                    );
                };
                // Each of the four is bounded on a thread of its own, so the scope's join ends.
                std::thread::scope(|scope| {
                    for at in 0..4 {
                        let (refused, device) = (&refused, &device);
                        scope.spawn(move || refused(&format!("{name}: make {at}"), device));
                    }
                });
                drop(device);
                let mut device = on(name, physical, Some(&scratch.0), 0);
                // A time breach of one life: the later device asks the helper once more, and its
                // own breach is the second life's, which refuses in every life.
                if breach == StageBreach::Time {
                    match bounded(name, &device) {
                        Some(Error::StageUnfilled(again)) => assert_eq!(again, request, "{name}"),
                        other => panic!("{name}: a later device, one time breach: {other:?}"),
                    }
                    device.record_stage_breach(&request, breach);
                    refused(&format!("{name}: the second life's time breach"), &device);
                    drop(device);
                    device = on(name, physical, Some(&scratch.0), 0);
                }
                refused(&format!("{name}: a later device, {breach:?}"), &device);
                assert_eq!(device.counters().metrics().stage_fills, 0, "{name}");
                println!(
                    "{name}: a helper killed mid-reply ended the fill at once; its {breach:?} \
                     breach refused four makes at once and a later device's"
                );
            }
        }
    }

    /// With the kernels' stage bound below every stage's weight, a render state is still made in
    /// this process, as a render stage is refused only past the render stages' own bound, and it
    /// is counted: one translated render pipeline past the kernels' bound, at its heaviest stage's
    /// weight.
    #[test]
    fn a_render_state_past_the_kernel_bound_is_made_in_process_and_counted() {
        use crate::tests::draw::on_device::{descriptor, examples, state};
        let library = examples();
        crate::stage::TEST_BOUND.store(1, Relaxed);
        let d = descriptor(&library, "colored_fragment", crate::PixelFormat::RGBA8Unorm);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = on(name, physical, None, 0);
            state(name, &device, &d);
            let m = device.counters().metrics();
            assert_eq!(m.render_makes_past_kernel_bound, 1, "{name}");
            assert!(m.render_weight_past_kernel_bound_max > 1, "{name}: {m:?}");
            state(name, &device, &d);
            let again = device.counters().metrics();
            assert_eq!(
                again.render_makes_past_kernel_bound, 1,
                "{name}: the state is translated once"
            );
        }
    }
}
