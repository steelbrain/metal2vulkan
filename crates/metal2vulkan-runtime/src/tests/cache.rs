//! The cache directory on the host: two generations under one cap, lowerings and render contents'
//! records alike, a record read only as its own content's, a hit in old moved into young after the
//! lookup, or with the write that makes the next generation young, a lookup that reads no state, a
//! lookup that asks the disk for no file the store's names lack, the names read once and bounded,
//! the state file read at open with no listing and rebuilt where it is torn or missing, a
//! removal cut short (a process's exit in it included) finished by the next open, the dead generations removed lowest first, a newer
//! translator's open retiring both generations once and an older one's retiring nothing, a state
//! with no versions read as older once, an earlier version's pipeline data removed at open, torn
//! files removed, a blob that does not check refused, a blob named by its device's whole pipeline
//! cache header, at most four blobs kept, the files the last run used read ahead of their lookups,
//! a killed blob write's temporary file removed once a
//! minute old, and stores in threads and processes sharing one directory without losing a count or
//! reading a file another was writing.

use crate::cache::{
    checksum, frame, new_id, part_data, part_head, part_name, prune_parts, read_keys, read_record,
    recent_name, recent_parts, recent_text, record_bytes, unframe, usable_header, Caches, Kept,
    Lowerings, Names, Pending, State, Store, Versions, DEVICES_KEPT, LEFT_KEPT, MADE_IN,
    NAMES_KEPT, OBSERVES, RECORD_LEN, REFUSALS,
};
use crate::counters::Counters;
use crate::read_ahead::{list_text, ReadAhead, AHEAD_BYTES, LIST, LISTED, LIST_BYTES};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A directory of its own under the OS temp dir, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("m2v-rt-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Scratch(dir)
    }

    /// The bytes of every file under the directory but the state file.
    fn bytes(&self) -> u64 {
        bytes_under(&self.0) - fs::metadata(self.0.join("state")).map_or(0, |meta| meta.len())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The bytes of every file under `dir`; none where it is missing. A file or directory another
/// store removes while the walk lists it counts nothing: what the walk finds is never more than the
/// directory held when it started.
fn bytes_under(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .map(|entry| {
            let meta = entry.and_then(|entry| Ok((entry.metadata()?, entry.path())));
            match meta {
                Ok((meta, path)) if meta.is_dir() => bytes_under(&path),
                Ok((meta, _)) => meta.len(),
                Err(error) if error.kind() == ErrorKind::NotFound => 0,
                Err(error) => panic!("{}: {error}", dir.display()),
            }
        })
        .sum()
}

/// A file the store keeps: a lowering.
fn name(n: u32) -> String {
    format!("translations/{n:064x}")
}

/// A digest of `n`'s.
fn digest(n: u32) -> [u8; 32] {
    let mut digest = [0; 32];
    digest[..4].copy_from_slice(&n.to_le_bytes());
    digest
}

/// The record of a render content of descriptor key `n`'s, as its file and its bytes.
fn record_of(n: u32) -> (String, Vec<u8>) {
    let lowerings = Lowerings {
        vertex: Some(digest(n + 1_000)),
        fragment: Some(digest(n + 2_000)),
        bare: None,
    };
    (
        Caches::record_file(&digest(n), false),
        record_bytes(&digest(n), &lowerings),
    )
}

/// `data` as its blob holds it, after its magic, length and checksum.
fn framed(data: &[u8]) -> Vec<u8> {
    [&frame(data)[..], data].concat()
}

/// Every byte as it is.
fn whole(bytes: &[u8]) -> Option<Vec<u8>> {
    Some(bytes.to_vec())
}

fn state(store: &Store) -> State {
    store.current().expect("the state")
}

/// Filled past its cap with lowerings and render contents' records in turn, each a record's
/// length, the store keeps them within it, moving on a generation at each half, and keeps the last
/// ten whatever their kind.
#[test]
fn a_store_filled_past_its_cap_stays_within_it_and_moves_on() {
    let len = RECORD_LEN as u64;
    let file = |n: u32| match n % 2 {
        0 => (name(n), vec![n as u8; RECORD_LEN]),
        _ => record_of(n),
    };
    let scratch = Scratch::new("store-cap");
    let store = Store::open(
        scratch.0.clone(),
        10 * len,
        Counters::new(),
        Versions::BUILT,
    );
    assert_eq!(state(&store), State { young: 1, bytes: 0 });
    for n in 0..40 {
        let (name, bytes) = file(n);
        assert_eq!(bytes.len(), RECORD_LEN, "file {n}'s length");
        assert!(store.put(&name, &bytes), "file {n} written");
        // While a removal runs, the dead generation is on disk beside old and young.
        assert!(
            scratch.bytes() <= 15 * len,
            "{} bytes after {n}",
            scratch.bytes()
        );
        store.settle();
        let now = state(&store);
        assert!(now.bytes <= 5 * len, "{now:?} after {n}");
        assert_eq!(
            bytes_under(&store.generation(now.young)),
            now.bytes,
            "young after {n}"
        );
        assert!(
            scratch.bytes() <= 10 * len,
            "{} bytes after {n}",
            scratch.bytes()
        );
    }
    // Five files a generation: the fortieth file is in the eighth.
    assert_eq!(state(&store).young, 8);
    // The last ten files are kept, in old and young, and none before them. (A lookup would move
    // a file of old into young, and young is full.)
    let kept: Vec<bool> = (0..40)
        .map(|n| {
            [7, 8]
                .iter()
                .any(|&g| store.generation(g).join(file(n).0).exists())
        })
        .collect();
    assert_eq!(kept, (0..40).map(|n| n >= 30).collect::<Vec<_>>());
    // A kept record reads as its content's; a removed one is a miss.
    let read = |n: u32| store.get(&file(n).0, |bytes| read_record(bytes, &digest(n)));
    assert_eq!(
        read(39).map(|lowerings| lowerings.fragment),
        Some(Some(digest(2_039)))
    );
    assert_eq!(read(29), None, "a removed record");
    // A file of more than half the cap is not kept.
    assert!(!store.put(&name(40), &vec![0; 5 * RECORD_LEN + 1]));
    assert_eq!(store.get(&name(40), whole), None);
}

/// A render content's record reads back as what was kept, under its own content's key alone:
/// under another content's key, of another semantics or format version or layout (each sealed
/// again under its checksum, so the version is what refuses it), with a stage tag that is neither
/// a lowering nor none, cut short or longer, or with any one bit changed, it is no record.
#[test]
fn a_record_reads_only_as_its_own_content_s() {
    let content = digest(7);
    let lowerings = Lowerings {
        vertex: Some(digest(8)),
        fragment: None,
        bare: Some(digest(10)),
    };
    let bytes = record_bytes(&content, &lowerings);
    assert_eq!(bytes.len(), RECORD_LEN);
    assert_eq!(read_record(&bytes, &content), Some(lowerings));
    assert_eq!(read_record(&bytes, &digest(9)), None, "another content's");
    let sealed = |at: usize, value: u8| {
        let mut moved = bytes.clone();
        moved[at] = value;
        let end = RECORD_LEN - 8;
        let sum = checksum(&moved[..end]).to_le_bytes();
        moved[end..].copy_from_slice(&sum);
        moved
    };
    for (at, what) in [
        (0, "another layout"),
        (8, "another semantics version"),
        (12, "another format version"),
    ] {
        let moved = sealed(at, bytes[at] ^ 1);
        assert_eq!(read_record(&moved, &content), None, "{what}");
    }
    // The vertex stage's tag is at 48, the fragment's at 81.
    assert_eq!(read_record(&sealed(48, 2), &content), None, "a tag of 2");
    assert_eq!(
        read_record(&sealed(81, 1), &content),
        Some(Lowerings {
            vertex: Some(digest(8)),
            fragment: Some([0; 32]),
            bare: Some(digest(10)),
        }),
        "the fragment's tag at 81"
    );
    assert_eq!(
        read_record(&sealed(82, 1), &content),
        None,
        "a digest beside none"
    );
    assert_eq!(read_record(&bytes[..RECORD_LEN - 1], &content), None);
    assert_eq!(read_record(&[&bytes[..], &[0]].concat(), &content), None);
    for bit in 0..RECORD_LEN * 8 {
        let mut flipped = bytes.clone();
        flipped[bit / 8] ^= 1 << (bit % 8);
        assert_eq!(read_record(&flipped, &content), None, "bit {bit} flipped");
    }
}

#[test]
fn observed_forms_round_trip_and_validate() {
    use crate::cache::{form_bytes, read_forms, FORM_BARE, FORM_LEN, FORM_OWN};

    let content = digest(15);
    for mask in [FORM_OWN, FORM_BARE, FORM_OWN | FORM_BARE] {
        let bytes = form_bytes(&content, mask);
        assert_eq!(bytes.len(), FORM_LEN);
        assert_eq!(read_forms(&bytes, &content), Some(mask));
        assert_eq!(read_forms(&bytes, &digest(16)), None, "another digest");
        for bit in 0..FORM_LEN * 8 {
            let mut flipped = bytes.clone();
            flipped[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(read_forms(&flipped, &content), None, "bit {bit}");
        }
    }
    let mut bad = form_bytes(&content, FORM_OWN);
    for bad_mask in [0u8, 1 << 2, 0xff] {
        bad[44] = bad_mask;
        let sum = checksum(&bad[..FORM_LEN - 8]).to_le_bytes();
        bad[FORM_LEN - 8..].copy_from_slice(&sum);
        assert_eq!(
            read_forms(&bad, &content),
            None,
            "mask {bad_mask:#x} refused"
        );
    }
    let valid = form_bytes(&content, FORM_OWN);
    assert_eq!(
        read_forms(&valid[..FORM_LEN - 1], &content),
        None,
        "truncated"
    );
    let mut trailing = valid.clone();
    trailing.push(0);
    assert_eq!(read_forms(&trailing, &content), None, "trailing byte");
    let mut wrong_ver = valid;
    let ver = u32::from_le_bytes(wrong_ver[8..12].try_into().unwrap()).wrapping_add(1);
    wrong_ver[8..12].copy_from_slice(&ver.to_le_bytes());
    let sum = checksum(&wrong_ver[..FORM_LEN - 8]).to_le_bytes();
    wrong_ver[FORM_LEN - 8..].copy_from_slice(&sum);
    assert_eq!(
        read_forms(&wrong_ver, &content),
        None,
        "wrong semantics version"
    );

    let scratch = Scratch::new("store-forms");
    let store = Store::open(scratch.0.clone(), 4096, Counters::new(), Versions::BUILT);
    let file = Caches::form_file(&content);
    let bytes = form_bytes(&content, FORM_OWN | FORM_BARE);
    assert!(store.put(&file, &bytes));
    store.list();
    assert_eq!(
        store.get(&file, |b| read_forms(b, &content)),
        Some(FORM_OWN | FORM_BARE)
    );
    let missing = Caches::form_file(&digest(97));
    let before_opens = store.file_opens.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(store.get(&missing, |b| read_forms(b, &digest(97))), None);
    let after_opens = store.file_opens.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        before_opens, after_opens,
        "listed store skips absent -form file"
    );

    // Monotonic OR merge on the cache thread: disjoint single-bit writes combine, a stale subset
    // write never downgrades an existing fuller mask, and merging into an old-generation marker
    // survives subsequent tidy() passes without being overwritten by the old file.
    let merge_scratch = Scratch::new("store-forms-merge");
    let counters = Counters::new();
    let caches = Caches::new(Some(&merge_scratch.0), 1000, &counters);
    let merge_key = digest(17);
    let merge_file = Caches::form_file(&merge_key);
    caches.change(
        crate::cache::Change::Write(merge_file.clone(), form_bytes(&merge_key, FORM_BARE)),
        &counters,
    );
    assert_eq!(caches.forms(&merge_key), FORM_BARE);
    // Push the single-bit marker into the old generation before merging the second bit.
    let store = caches.store_for_test().expect("store");
    let young_before = state(store).young;
    for n in 0..8 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    assert!(
        state(store).young > young_before,
        "generation rolled so -form marker is in old"
    );
    // Simulate a concurrent lookup on another thread queuing Left::Move for the old-gen marker
    // right before the cache thread merges and writes the fuller mask to young.
    assert_eq!(caches.forms(&merge_key), FORM_BARE);
    caches.change(
        crate::cache::Change::Write(merge_file.clone(), form_bytes(&merge_key, FORM_OWN)),
        &counters,
    );
    while store.tidy() {}
    assert_eq!(
        caches.forms(&merge_key),
        FORM_OWN | FORM_BARE,
        "old-generation merge with OR survives concurrent Left::Move + tidy()"
    );
    let written_before = counters.metrics().cache_bytes_written;
    caches.change(
        crate::cache::Change::Write(merge_file.clone(), form_bytes(&merge_key, FORM_BARE)),
        &counters,
    );
    assert_eq!(
        caches.forms(&merge_key),
        FORM_OWN | FORM_BARE,
        "stale single-form write must not clear FORM_OWN"
    );
    assert_eq!(
        counters.metrics().cache_bytes_written,
        written_before,
        "redundant -form write is skipped"
    );
}

#[test]
fn a_hit_in_old_moves_into_young_and_outlives_the_next_generation() {
    let scratch = Scratch::new("store-old");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    for n in 0..6 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    // The sixth write made generation 2 young: files 0 to 4 are in old.
    let young = state(&store).young;
    assert_eq!(young, 2);
    let (old, new) = (
        store.generation(1).join(name(0)),
        store.generation(2).join(name(0)),
    );
    assert!(old.exists() && !new.exists());
    assert_eq!(store.get(&name(0), whole), Some(vec![0; 100]));
    assert!(old.exists() && !new.exists(), "the lookup moves nothing");
    assert!(store.tidy() && !store.tidy(), "one file left to move");
    assert!(!old.exists() && new.exists(), "moved into young");
    assert_eq!(state(&store).bytes, 200, "the move counted");
    // Four more writes make generation 3 young; file 0 is in old, file 1 is gone.
    for n in 6..10 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    store.settle();
    assert_eq!(state(&store).young, 3);
    assert_eq!(store.get(&name(1), whole), None);
    assert_eq!(store.get(&name(0), whole), Some(vec![0; 100]));
}

/// A store makes no file in a directory a lookup opens files in, a write that makes the next
/// generation young among its writes: each comes there by its rename alone, and none stays where it
/// was made.
#[test]
fn a_store_makes_no_file_where_lookups_open_them() {
    let scratch = Scratch::new("store-new");
    let store = Store::open(scratch.0.clone(), 2000, Counters::new(), Versions::BUILT);
    MADE_IN.take();
    let files: Vec<_> = (0..12)
        .map(|n| match n % 2 {
            0 => (name(n), vec![n as u8; RECORD_LEN]),
            _ => record_of(n),
        })
        .collect();
    for (file, bytes) in &files {
        assert!(store.put(file, bytes));
    }
    let young = state(&store).young;
    assert!(young > 1, "the store moved on");
    let made = MADE_IN.take();
    // A kind's first write in a generation makes its file again once the kind's directory is there.
    assert!(made.len() >= files.len(), "each write made its file");
    for dir in &made {
        for (file, _) in &files {
            for number in 1..=young {
                let read = store.generation(number).join(file);
                assert_ne!(read.parent(), Some(&**dir), "made where lookups read");
            }
        }
    }
    let last = &files[11];
    assert_eq!(store.get(&last.0, whole).as_ref(), Some(&last.1));
    let left = fs::read_dir(store.generation(young).join("new")).expect("the directory");
    assert_eq!(left.count(), 0, "a temporary file stayed");
}

/// A file of old that a lookup used, and whose move the store has not made yet, goes into the next
/// generation with the write that makes it young, counted there, before the removal takes old: as
/// many such files as fit beside the write in half the cap.
#[test]
fn a_file_a_lookup_used_is_not_removed_with_old() {
    for (used, kept) in [(2, 2), (5, 4)] {
        let scratch = Scratch::new(&format!("store-used-{used}"));
        let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
        for n in 0..10 {
            assert!(store.put(&name(n), &[n as u8; 100]));
        }
        // Files 0 to 4 are in old, and 5 to 9 fill young.
        for n in 0..used {
            assert_eq!(store.get(&name(n), whole), Some(vec![n as u8; 100]));
        }
        assert!(store.put(&name(10), &[10; 100]));
        store.settle();
        assert!(!store.generation(1).exists(), "old before is removed");
        assert!(!store.tidy(), "nothing left to move");
        let young = store.generation(3);
        let moved = (0..5).filter(|&n| young.join(name(n)).exists()).count() as u64;
        assert_eq!(moved, kept, "of {used} used files");
        let bytes = 100 * (kept + 1);
        assert_eq!(state(&store), State { young: 3, bytes });
        assert_eq!(bytes_under(&young), bytes);
        assert_eq!(store.get(&name(0), whole), Some(vec![0; 100]));
    }
}

/// The files lookups leave to be moved are bounded; one past the bound stays in old, where a
/// lookup still finds it.
#[test]
fn the_files_lookups_leave_are_bounded() {
    let scratch = Scratch::new("store-left");
    let files = LEFT_KEPT as u32 + 2;
    let cap = 2 * u64::from(files);
    let store = Store::open(scratch.0.clone(), cap, Counters::new(), Versions::BUILT);
    for n in 0..=files {
        assert!(store.put(&name(n), &[1]));
    }
    for _ in 0..2 {
        for n in 0..files {
            assert_eq!(store.get(&name(n), whole), Some(vec![1]), "file {n}");
        }
    }
    let mut moved = 0;
    while store.tidy() {
        moved += 1;
    }
    assert_eq!(moved, LEFT_KEPT);
}

#[test]
fn a_lookup_reads_no_state_and_sees_another_stores_move_at_its_next_write() {
    let scratch = Scratch::new("store-young");
    let first = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    let second = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    assert!(first.put(&name(0), &[0; 100]));
    let reads = first.state_reads.load(Relaxed);
    for _ in 0..10 {
        assert_eq!(first.get(&name(0), whole), Some(vec![0; 100]));
        assert_eq!(first.get(&name(1), whole), None);
    }
    assert_eq!(
        first.state_reads.load(Relaxed),
        reads,
        "no lookup read the state"
    );
    // The second store's fifth write makes generation 2 young. The first still knows generation
    // 1, so the file the second wrote there is a miss for it.
    for n in 1..6 {
        assert!(second.put(&name(2 * n), &[n as u8; 100]));
    }
    assert_eq!(state(&second).young, 2);
    assert_eq!(
        first.get(&name(10), whole),
        None,
        "a move the first has not seen"
    );
    assert_eq!(
        first.get(&name(0), whole),
        Some(vec![0; 100]),
        "what it knew"
    );
    // The first's next write reads the state under its lock, and its lookups follow.
    assert!(first.put(&name(12), &[6; 100]));
    assert_eq!(first.get(&name(10), whole), Some(vec![5; 100]));
}

/// A lookup, and the read ahead of one, leave their file's access time as it was, though it lies
/// before the file's last change, where the system sets it at a read: so neither waits for the
/// write of it. A file read as any other is shows that this file system does set it.
#[cfg(target_os = "linux")]
#[test]
fn a_lookup_writes_no_access_time() {
    let scratch = Scratch::new("store-atime");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    let long_ago = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let path = |n: u32| store.generation(1).join(name(n));
    let accessed = |n: u32| {
        let held = fs::metadata(path(n)).expect("the file");
        held.accessed().expect("its access time")
    };
    for n in 0..3 {
        assert!(store.put(&name(n), &[n as u8; 100]));
        let times = fs::FileTimes::new().set_accessed(long_ago);
        let file = fs::File::options().write(true).open(path(n)).expect("open");
        file.set_times(times).expect("its access time set");
    }
    fs::read(path(0)).expect("read as any other file");
    if accessed(0) == long_ago {
        println!("SKIPPED: this file system sets no access time at a read");
        return;
    }
    assert_eq!(store.get(&name(1), whole), Some(vec![1; 100]));
    assert_eq!(accessed(1), long_ago, "a lookup");
    store.ahead.begin(vec![name(2)]);
    store.read_ahead();
    assert_eq!(accessed(2), long_ago, "a read ahead");
}

/// What the store removes goes by what its lookups used, never by access time: with the next
/// generation the file of old that a lookup used stays, though its access time is the oldest, and
/// one that none used goes, though its access time is the newest.
#[test]
fn a_removal_asks_no_access_time() {
    let scratch = Scratch::new("store-atime-removal");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    for n in 0..6 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    assert_eq!(state(&store).young, 2, "files 0 to 4 are in old");
    let now = std::time::SystemTime::now();
    let year = Duration::from_secs(365 * 24 * 60 * 60);
    for (n, accessed) in [(0, now - year), (1, now + year)] {
        let path = store.generation(1).join(name(n));
        let file = fs::File::options().write(true).open(path).expect("open");
        let times = fs::FileTimes::new().set_accessed(accessed);
        file.set_times(times).expect("its access time set");
    }
    assert_eq!(store.get(&name(0), whole), Some(vec![0; 100]));
    for n in 6..11 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    store.settle();
    assert_eq!(state(&store).young, 3);
    assert_eq!(store.get(&name(0), whole), Some(vec![0; 100]));
    assert_eq!(store.get(&name(1), whole), None);
}

/// Every lookup's time is counted, a miss's and a hit's, in total and longest
/// (`Metrics::cache_lookup_nanos`, `cache_lookup_max_nanos`); a write's is not.
#[test]
fn a_lookups_time_is_counted_and_a_writes_is_not() {
    /// How long the slow lookup's decoding takes.
    const SLOW: Duration = Duration::from_millis(20);
    let scratch = Scratch::new("store-lookup-time");
    let counters = Counters::new();
    let store = Store::open(scratch.0.clone(), 1000, counters.clone(), Versions::BUILT);
    let read = || {
        let metrics = counters.metrics();
        (metrics.cache_lookup_nanos, metrics.cache_lookup_max_nanos)
    };
    assert!(store.put(&name(0), &[0; 100]));
    assert_eq!(read(), (0, 0), "a write is no lookup");
    drop(store);
    // A store on a directory it did not make asks the disk until it has the names.
    let store = Store::open(scratch.0.clone(), 1000, counters.clone(), Versions::BUILT);
    assert_eq!(store.get(&name(1), whole), None);
    let (missed, longest) = read();
    assert!(missed > 0, "the miss counted");
    assert_eq!(missed, longest, "one lookup is the longest");
    let slow = |bytes: &[u8]| {
        std::thread::sleep(SLOW);
        whole(bytes)
    };
    assert_eq!(store.get(&name(0), slow), Some(vec![0; 100]));
    let (total, longest) = read();
    let slow = SLOW.as_nanos() as u64;
    assert!(longest >= slow, "the slow lookup took {longest} ns");
    assert!(total >= missed + slow, "{total} ns in all");
    assert_eq!(store.get(&name(1), whole), None);
    let (after, still) = read();
    assert!(after > total, "a second miss counted");
    assert!(still >= longest, "the longest stays");
}

/// A store on a new directory, and a newer translator's on one that holds files, knows both
/// generations empty: a lookup of a file it did not write opens none, before any read of names
/// and with none ever made, across its own moves to later generations too.
#[test]
fn a_store_asks_the_disk_for_no_file_of_a_generation_it_started() {
    for older in [false, true] {
        let scratch = Scratch::new(&format!("store-absent-{older}"));
        let newer = Versions {
            semantics: OLDER.semantics + 1,
            ..OLDER
        };
        if older {
            filled(&scratch, OLDER);
        }
        let store = Store::open(scratch.0.clone(), 1000, Counters::new(), newer);
        let opens = || store.file_opens.load(Relaxed);
        for n in 0..13 {
            assert_eq!(store.get(&name(n), whole), None, "file {n}, absent");
            assert_eq!(opens(), 0, "file {n}: a miss asked the disk");
            assert!(store.put(&name(n), &[n as u8; 100]));
            store.list();
        }
        assert_eq!(store.name_lists.load(Relaxed), 0, "no names read");
        // Files 10 to 12 are in young, 5 to 9 in old, 0 to 4 in neither.
        assert_eq!(store.get(&name(4), whole), None);
        assert_eq!(opens(), 0, "a file of a dead generation");
        assert_eq!(store.get(&name(12), whole), Some(vec![12; 100]));
        assert_eq!(opens(), 1, "a file of young: one open");
        assert_eq!(store.get(&name(9), whole), Some(vec![9; 100]));
        assert_eq!(opens(), 2, "a file of old: old's open alone");
        assert!(store.tidy(), "its move");
        assert_eq!(store.get(&name(9), whole), Some(vec![9; 100]));
        assert_eq!(opens(), 3, "moved into young: one open");
    }
}

/// A store on a directory that holds files asks the disk until the names are read, once; then a
/// miss opens nothing and a hit one file. A name whose file is gone is a miss, and a file another
/// store writes after the read is one until the next open: never a wrong answer.
#[test]
fn a_store_that_read_the_names_asks_the_disk_for_no_other_file() {
    let scratch = Scratch::new("store-names");
    filled(&scratch, Versions::BUILT);
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    let opens = || store.file_opens.load(Relaxed);
    assert_eq!(store.get(&name(40), whole), None);
    assert_eq!(
        opens(),
        2,
        "each generation asked before the names are read"
    );
    store.list();
    store.list();
    assert!(store.is_listed());
    assert_eq!(store.name_lists.load(Relaxed), 2, "young and old read once");
    assert_eq!(store.get(&name(40), whole), None);
    assert_eq!(store.get(&name(41), whole), None);
    assert_eq!(opens(), 2, "a miss asked the disk");
    assert_eq!(store.get(&name(11), whole), Some(vec![11; 100]));
    assert_eq!(store.get(&name(6), whole), Some(vec![6; 100]));
    assert_eq!(opens(), 4, "a hit opens its one file");
    fs::remove_file(store.generation(3).join(name(11))).expect("removed");
    assert_eq!(
        store.get(&name(11), whole),
        None,
        "a name whose file is gone"
    );
    let other = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    assert!(other.put(&name(50), &[50; 100]));
    assert_eq!(
        store.get(&name(50), whole),
        None,
        "another store's later file"
    );
    let reopened = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    reopened.list();
    assert_eq!(reopened.get(&name(50), whole), Some(vec![50; 100]));
}

/// A generation's names are bounded: past the bound, or where the directory could not be read, it
/// holds none and every file may be there.
#[test]
fn a_generations_names_are_bounded() {
    let files = |count: usize| Some((0..count as u64).collect());
    let mut names = Names::new(1, true);
    assert!(names.lacks(&name(1)));
    names.add(files(NAMES_KEPT));
    assert!(names.lacks(&name(1)), "at the bound");
    names.add(files(NAMES_KEPT + 1));
    assert!(!names.lacks(&name(1)), "past the bound");
    names.add(files(1));
    assert!(!names.lacks(&name(1)), "past it for good");
    let mut unread = Names::new(1, true);
    unread.add(None);
    assert!(
        !unread.lacks(&name(1)),
        "a directory that could not be read"
    );
    assert!(!Names::new(1, false).lacks(&name(1)), "not read yet");
}

#[test]
fn a_reopened_store_reads_its_state_and_lists_no_directory() {
    let scratch = Scratch::new("store-reopen");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    assert_eq!(
        store.listings.load(Relaxed),
        1,
        "a new store lists its directory once"
    );
    for n in 0..23 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    store.settle();
    let before = state(&store);
    drop(store);
    let reopened = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    assert_eq!(state(&reopened), before);
    // Files 20 to 22 in young, file 15 in old.
    for n in [20, 21, 22, 15] {
        assert_eq!(
            reopened.get(&name(n), whole),
            Some(vec![n as u8; 100]),
            "file {n}"
        );
    }
    assert_eq!(reopened.get(&name(0), whole), None);
    assert_eq!(reopened.listings.load(Relaxed), 0, "no listing");
}

#[test]
fn a_removal_cut_short_is_finished_by_the_next_open() {
    let scratch = Scratch::new("store-cut");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    for n in 0..16 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    store.settle();
    let young = state(&store).young;
    assert_eq!(young, 4);
    drop(store);
    // A run ended in the middle of removing generation 2, and an earlier one left generation 1.
    for (number, n) in [(1, 90), (2, 91), (2, 92)] {
        let path = scratch.0.join(format!("g{number}")).join(name(n));
        fs::create_dir_all(path.parent().expect("a parent")).expect("the directory");
        fs::write(&path, [0; 100]).expect("the file");
    }
    let reopened = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    reopened.settle();
    assert!(!reopened.generation(2).exists() && !reopened.generation(1).exists());
    assert!(reopened.generation(3).exists() && reopened.generation(4).exists());
    assert_eq!(
        reopened.listings.load(Relaxed),
        0,
        "the open stats, never lists"
    );
    assert_eq!(reopened.get(&name(15), whole), Some(vec![15; 100]));
}

/// The exit child's files a generation, of 10 bytes each.
const EXIT_FILES: u32 = 3000;
/// The exit child's cap: two generations of [`EXIT_FILES`] files.
const EXIT_CAP: u64 = 2 * EXIT_FILES as u64 * 10;
/// The directory the exit child works in, named by the parent.
const EXIT_DIR: &str = "M2V_RT_STORE_EXIT_DIR";

/// A child of the exit test: fills generations 1 and 2, makes 3 young with its last write, so 1
/// is dead, begins its removal, and exits at once. Does nothing when run alone.
#[test]
#[ignore = "a child of the exit-in-a-removal test"]
fn store_exit_child() {
    let Some(dir) = std::env::var_os(EXIT_DIR) else {
        return;
    };
    let store = Store::open(
        PathBuf::from(dir),
        EXIT_CAP,
        Counters::new(),
        Versions::BUILT,
    );
    for n in 0..=2 * EXIT_FILES {
        assert!(store.put(&name(n), &[1; 10]));
    }
    assert!(store.remove_some());
    std::process::exit(0);
}

#[test]
fn a_process_that_exits_in_a_removal_leaves_it_to_the_next_open() {
    let scratch = Scratch::new("store-exit");
    let exe = std::env::current_exe().expect("the test binary");
    let mut child = std::process::Command::new(&exe)
        .args(["tests::cache::store_exit_child", "--exact", "--ignored"])
        .env(EXIT_DIR, &scratch.0)
        .stdout(std::process::Stdio::null())
        .spawn()
        .expect("a child");
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().expect("the child") {
            break status;
        }
        if start.elapsed() > Duration::from_secs(120) {
            let _ = child.kill();
            panic!("the child ran past two minutes");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(status.success(), "the child wrote every file");
    let dead = scratch.0.join("g1");
    let left = bytes_under(&dead);
    let whole_generation = u64::from(EXIT_FILES) * 10;
    assert!(
        0 < left && left < whole_generation,
        "the child exited in its removal: {left} bytes left"
    );
    let reopened = Store::open(
        scratch.0.clone(),
        EXIT_CAP,
        Counters::new(),
        Versions::BUILT,
    );
    reopened.settle();
    assert!(!dead.exists(), "the next open finished the removal");
    assert_eq!(
        state(&reopened),
        State {
            young: 3,
            bytes: 10
        }
    );
    assert_eq!(reopened.listings.load(Relaxed), 0, "the state was whole");
    // The last file in young, the last of old moved into young.
    for n in [2 * EXIT_FILES, 2 * EXIT_FILES - 1] {
        assert_eq!(reopened.get(&name(n), whole), Some(vec![1; 10]), "file {n}");
    }
    assert!(scratch.bytes() <= EXIT_CAP);
}

#[test]
fn a_torn_or_missing_state_is_rebuilt_from_the_generations() {
    let scratch = Scratch::new("store-state");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    for n in 0..13 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    store.settle();
    assert_eq!(state(&store).young, 3);
    drop(store);
    for torn in [&b"cut short"[..], &[7; 24][..], &[][..]] {
        fs::write(scratch.0.join("state"), torn).expect("the state torn");
        let reopened = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
        assert_eq!(
            reopened.listings.load(Relaxed),
            1,
            "rebuilt from one listing"
        );
        // Young is the highest generation, counted full.
        assert_eq!(
            state(&reopened),
            State {
                young: 3,
                bytes: 500
            }
        );
        assert_eq!(reopened.get(&name(12), whole), Some(vec![12; 100]));
    }
    fs::remove_file(scratch.0.join("state")).expect("the state removed");
    let reopened = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    assert_eq!(
        state(&reopened),
        State {
            young: 3,
            bytes: 500
        }
    );
    // The next write moves on, and the removal takes generation 2.
    assert!(reopened.put(&name(13), &[13; 100]));
    reopened.settle();
    assert_eq!(
        state(&reopened),
        State {
            young: 4,
            bytes: 100
        }
    );
    assert!(!reopened.generation(2).exists());
    assert!(scratch.bytes() <= 1000);
}

/// Translator versions below this build's, for a store of an older build.
const OLDER: Versions = Versions {
    semantics: 10,
    format: 20,
};

/// Fills the directory under `versions` with files 0 to 12 of 100 bytes in a cap of 1000: young
/// is generation 3, holding files 10 to 12, and old is generation 2, holding files 5 to 9.
fn filled(scratch: &Scratch, versions: Versions) {
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), versions);
    for n in 0..13 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    store.settle();
    assert_eq!(
        state(&store),
        State {
            young: 3,
            bytes: 300
        }
    );
}

/// A store under a translator newer in its semantics or its artifact format version retires
/// young and old at its open, both dead to it: young moves two generations on, counted empty, the
/// removal takes both, and the directory then holds only what the store writes. Four stores
/// opening at once retire them once, and a reopen under the same versions retires nothing.
#[test]
fn a_newer_translators_open_retires_both_generations_once() {
    let newer = [
        Versions {
            semantics: OLDER.semantics + 1,
            ..OLDER
        },
        Versions {
            format: OLDER.format + 1,
            ..OLDER
        },
    ];
    for (case, newer) in newer.into_iter().enumerate() {
        let scratch = Scratch::new(&format!("store-newer-{case}"));
        filled(&scratch, OLDER);
        let barrier = std::sync::Barrier::new(4);
        let stores: Vec<Arc<Store>> = std::thread::scope(|scope| {
            let opens: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        Store::open(scratch.0.clone(), 1000, Counters::new(), newer)
                    })
                })
                .collect();
            (opens.into_iter())
                .map(|open| open.join().expect("an open"))
                .collect()
        });
        for store in &stores {
            store.settle();
        }
        assert_eq!(
            state(&stores[0]),
            State { young: 5, bytes: 0 },
            "case {case}: young moved on twice, once"
        );
        assert!(!stores[0].generation(3).exists() && !stores[0].generation(2).exists());
        assert_eq!(
            scratch.bytes(),
            0,
            "case {case}: an older translator's file left"
        );
        for n in [12, 5] {
            assert_eq!(
                stores[1].get(&name(n), whole),
                None,
                "case {case}: file {n}"
            );
        }
        assert!(stores[2].put(&name(13), &[13; 100]));
        assert_eq!(stores[2].get(&name(13), whole), Some(vec![13; 100]));
        drop(stores);
        let reopened = Store::open(scratch.0.clone(), 1000, Counters::new(), newer);
        reopened.settle();
        assert_eq!(reopened.get(&name(13), whole), Some(vec![13; 100]));
        assert_eq!(
            state(&reopened),
            State {
                young: 5,
                bytes: 100
            },
            "case {case}: the reopen retired nothing"
        );
    }
}

/// Builds of two translators on one directory, in turn, keep each other's files after the newer
/// one's first open: the older one's open retires nothing and records nothing, and what it writes
/// goes into young beside the newer one's. A translator newer in one version and older in the
/// other retires them, and the directory records the higher of each, so neither earlier one
/// retires anything after it.
#[test]
fn an_older_translators_open_retires_nothing_of_a_newer_ones() {
    let newer = Versions {
        semantics: OLDER.semantics + 1,
        ..OLDER
    };
    let scratch = Scratch::new("store-older");
    filled(&scratch, OLDER);
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), newer);
    assert!(store.put(&name(100), &[100; 100]));
    store.settle();
    drop(store);
    let older = Store::open(scratch.0.clone(), 1000, Counters::new(), OLDER);
    older.settle();
    assert_eq!(
        state(&older),
        State {
            young: 5,
            bytes: 100
        }
    );
    assert_eq!(
        older.get(&name(100), whole),
        Some(vec![100; 100]),
        "the newer one's file"
    );
    assert!(older.put(&name(101), &[101; 100]));
    drop(older);
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), newer);
    store.settle();
    assert_eq!(state(&store).young, 5, "the older one recorded nothing");
    for n in [100, 101] {
        assert_eq!(
            store.get(&name(n), whole),
            Some(vec![n as u8; 100]),
            "file {n}"
        );
    }
    drop(store);
    let format = Versions {
        format: OLDER.format + 1,
        ..OLDER
    };
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), format);
    store.settle();
    assert_eq!(state(&store), State { young: 7, bytes: 0 });
    assert_eq!(scratch.bytes(), 0);
    drop(store);
    for versions in [newer, format, OLDER] {
        let store = Store::open(scratch.0.clone(), 1000, Counters::new(), versions);
        store.settle();
        assert_eq!(state(&store).young, 7, "{versions:?} retired nothing");
    }
}

/// A state with no versions after young's number and bytes, as an earlier version of the store
/// wrote it, or whose versions do not check, reads as older than every translator: the open
/// retires both generations, once, and records its versions. An earlier version's write of the
/// state, its 24 bytes at the file's start through a file opened without truncation, keeps the
/// versions after them, so the next open retires nothing. (A state that does not check at all is
/// rebuilt and retires nothing: `a_torn_or_missing_state_is_rebuilt_from_the_generations`.)
#[test]
fn a_state_with_no_versions_reads_as_older_once() {
    for case in ["cut", "flipped"] {
        let scratch = Scratch::new(&format!("store-unversioned-{case}"));
        filled(&scratch, Versions::BUILT);
        let path = scratch.0.join("state");
        let mut held = fs::read(&path).expect("the state");
        assert_eq!(
            held.len(),
            40,
            "young, its bytes, the versions and two checksums"
        );
        match case {
            "cut" => held.truncate(24),
            _ => held[30] ^= 1,
        }
        fs::write(&path, &held).expect("the state rewritten");
        let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
        store.settle();
        assert_eq!(state(&store), State { young: 5, bytes: 0 }, "{case}");
        assert_eq!(scratch.bytes(), 0, "{case}: a file left");
        assert_eq!(
            store.listings.load(Relaxed),
            0,
            "{case}: young's record was whole"
        );
        assert!(store.put(&name(13), &[13; 100]));
        drop(store);
        let mut head = [0; 24];
        head[..8].copy_from_slice(&5_u64.to_le_bytes());
        head[8..16].copy_from_slice(&200_u64.to_le_bytes());
        let sum = checksum(&head[..16]);
        head[16..].copy_from_slice(&sum.to_le_bytes());
        let mut earlier = fs::File::options()
            .write(true)
            .open(&path)
            .expect("the state");
        std::io::Write::write_all(&mut earlier, &head).expect("an earlier version's write");
        drop(earlier);
        assert_eq!(fs::metadata(&path).expect("the state").len(), 40);
        let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
        store.settle();
        assert_eq!(
            state(&store),
            State {
                young: 5,
                bytes: 200
            },
            "{case}: the earlier version's write read, its versions kept"
        );
        assert_eq!(store.get(&name(13), whole), Some(vec![13; 100]), "{case}");
    }
}

/// The removal takes the dead generations lowest first, by number, so one cut short leaves the
/// generation just below old, which the next open looks for.
#[test]
fn the_dead_generations_are_removed_lowest_first() {
    let scratch = Scratch::new("store-dead-order");
    let store = Store::open(scratch.0.clone(), 2, Counters::new(), Versions::BUILT);
    for n in 0..32 {
        assert!(store.put(&name(n), &[1]));
    }
    store.settle();
    assert_eq!(state(&store).young, 32);
    for number in [30, 9, 1, 10, 2] {
        fs::create_dir(store.generation(number)).expect("a dead generation");
    }
    let dead = Vec::from([1, 2, 9, 10, 30].map(|number| store.generation(number)));
    assert_eq!(store.dead(), dead);
}

#[test]
fn a_torn_file_is_a_miss_and_is_removed() {
    let scratch = Scratch::new("store-torn");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    let data: Vec<u8> = (0..=255).collect();
    assert!(store.put(&name(1), &framed(&data)));
    let path = store.generation(1).join(name(1));
    let held = fs::read(&path).expect("the file");
    fs::write(&path, &held[..held.len() - 1]).expect("cut short");
    let check = |bytes: &[u8]| unframe(bytes).map(<[u8]>::to_vec);
    assert_eq!(store.get(&name(1), check), None);
    assert!(store.tidy() && !path.exists(), "removed");
}

/// What a partial-threadgroups variant's translation file holds is read back in one lookup, whether
/// a refusal's marker, that the kernel observes its partition, or a lowering: one file opened in
/// young, read once. A key with no file tries each generation once, and bytes that are no marker,
/// of a marker's length, are a lowering's.
#[test]
fn what_a_translation_s_file_holds_is_read_in_one_lookup() {
    let scratch = Scratch::new("store-refused");
    // The writer makes the directory, so the caches' store has no names of it and asks the disk.
    let writer = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    let caches = Caches::new(Some(&scratch.0), 1000, &Counters::new());
    let store = caches.store_for_test().expect("a store");
    let opens = || store.file_opens.load(Relaxed);
    let lowering = vec![0x5a; REFUSALS[0].1.len()];
    let mut files: Vec<(Kept<Vec<u8>>, &[u8])> = REFUSALS
        .iter()
        .map(|&(why, marker)| (Kept::Refused(why), marker))
        .collect();
    files.push((Kept::Observes, OBSERVES));
    files.push((Kept::Lowered(lowering.clone()), &lowering));
    for (n, (kept, bytes)) in (0u8..).zip(files) {
        let key = [n; 32];
        assert!(writer.put(&Caches::translation_file(&key), bytes));
        let before = opens();
        assert_eq!(caches.translation(&key, whole), Some(kept), "file {n}");
        assert_eq!(opens() - before, 1, "file {n}");
    }
    let before = opens();
    assert_eq!(caches.translation(&[0xee; 32], whole), None);
    assert_eq!(opens() - before, 2, "a missing file: each generation once");
}

/// A file young holds is counted once: written again at its length, as where two threads lowered
/// one function at once, and moved up from old after a write brought it into young. One written at
/// another length is counted again, so the count is never less than what young holds.
#[test]
fn a_file_written_twice_is_counted_once() {
    let scratch = Scratch::new("store-twice");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    for _ in 0..2 {
        assert!(store.put(&name(0), &[1; 100]));
        assert_eq!(state(&store).bytes, 100);
    }
    for n in 1..6 {
        assert!(store.put(&name(n), &[1; 100]));
    }
    // The sixth file is the second generation's first.
    let young = State {
        young: 2,
        bytes: 100,
    };
    assert_eq!(state(&store), young);
    assert_eq!(store.get(&name(0), whole), Some(vec![1; 100]));
    assert!(store.put(&name(0), &[1; 100]));
    assert!(store.tidy(), "the lookup left the file to move");
    assert_eq!(state(&store).bytes, 200, "a write and a move of one file");
    assert_eq!(bytes_under(&store.generation(2)), 200);
    assert!(store.put(&name(0), &[1; 90]));
    assert_eq!(state(&store).bytes, 290, "another length");
}

#[test]
fn stores_on_one_directory_share_its_files_and_its_count() {
    let scratch = Scratch::new("store-share");
    let first = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    let second = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    assert!(first.put(&name(1), b"compiled"));
    assert_eq!(second.get(&name(1), whole), Some(b"compiled".to_vec()));
    assert_eq!(state(&second).bytes, 8);
    assert!(first.put(&name(2), b"lowered"));
    assert_eq!(second.get(&name(2), whole), Some(b"lowered".to_vec()));
    assert_eq!(second.get(&name(4), whole), None);
    // A file another removed is a miss.
    fs::remove_file(first.generation(1).join(name(1))).expect("removed");
    assert_eq!(second.get(&name(1), whole), None);
    // A write renames over a file another holds open, which keeps reading what it opened.
    let mut open = fs::File::open(first.generation(1).join(name(2))).expect("open");
    assert!(second.put(&name(2), b"relowered"));
    let mut held = Vec::new();
    std::io::Read::read_to_end(&mut open, &mut held).expect("read");
    assert_eq!(held, b"lowered");
    assert_eq!(first.get(&name(2), whole), Some(b"relowered".to_vec()));
}

#[test]
fn a_stage_entry_that_does_not_check_is_a_miss() {
    let data: Vec<u8> = (0..=255).collect();
    let file = framed(&data);
    assert_eq!(unframe(&file), Some(&data[..]));
    assert_eq!(unframe(&file[..file.len() - 1]), None, "cut short");
    let mut flipped = file.clone();
    flipped[100] ^= 1;
    assert_eq!(unframe(&flipped), None, "a flipped bit");
    let mut zeroed = file.clone();
    zeroed[40..72].fill(0);
    assert_eq!(unframe(&zeroed), None, "a zeroed run");
    assert_eq!(unframe(&[]), None, "empty");
    assert_eq!(unframe(&framed(&[])), Some(&[][..]), "no data");
}

/// Every one bit flipped in a buffer changes its checksum, at every offset whole words and the
/// tail past them cover, and so does its length.
#[test]
fn the_checksum_changes_with_any_one_bit() {
    let bytes: Vec<u8> = (0..77u32).map(|n| (n * 37 + 11) as u8).collect();
    let sum = checksum(&bytes);
    for at in 0..bytes.len() {
        for bit in 0..8 {
            let mut flipped = bytes.clone();
            flipped[at] ^= 1 << bit;
            assert_ne!(checksum(&flipped), sum, "byte {at} bit {bit}");
        }
    }
    assert_ne!(checksum(&bytes[..76]), sum, "one byte shorter");
    assert_ne!(
        checksum(&[0; 64]),
        checksum(&[0; 65]),
        "zeros of two lengths"
    );
}

/// The `pipelines/` directories an earlier version kept pipeline data in under young and old are
/// removed by the cache thread after the open, and the lowerings stay.
/// A pipeline cache header of version one: its length, version, vendor and device words, and the
/// `pipelineCacheUUID`.
fn header(vendor: u32, device: u32, uuid: [u8; 16]) -> [u8; 32] {
    let mut header = [0; 32];
    header[..4].copy_from_slice(&32u32.to_le_bytes());
    header[4..8].copy_from_slice(&1u32.to_le_bytes());
    header[8..12].copy_from_slice(&vendor.to_le_bytes());
    header[12..16].copy_from_slice(&device.to_le_bytes());
    header[16..].copy_from_slice(&uuid);
    header
}

#[test]
fn only_a_version_one_header_names_a_part() {
    let whole = header(1, 2, [3; 16]);
    // A header and the count of a cache with nothing in it, as most drivers give.
    let empty = [&whole[..], &0u32.to_le_bytes()].concat();
    assert_eq!(usable_header(&empty), Some(whole));
    assert_eq!(usable_header(&whole), Some(whole));
    // Shorter than a header: lavapipe's 20 bytes, and none.
    assert_eq!(usable_header(&empty[..20]), None);
    assert_eq!(usable_header(&[]), None);
    // A header that says it is shorter than one, or of another version.
    let mut short = whole;
    short[..4].copy_from_slice(&16u32.to_le_bytes());
    assert_eq!(usable_header(&short), None);
    let mut other = whole;
    other[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(usable_header(&other), None);
}

#[test]
fn a_part_is_named_by_its_devices_whole_header_and_its_number() {
    let name = part_name(&header(1, 2, [3; 16]), 7);
    // Two driver versions of one device: their headers differ only in the UUID.
    let mut uuid = [3; 16];
    uuid[15] = 4;
    assert_ne!(
        name,
        part_name(&header(1, 2, uuid), 7),
        "a new driver's UUID"
    );
    assert_ne!(name, part_name(&header(1, 5, [3; 16]), 7), "another device");
    assert_ne!(name, part_name(&header(1, 2, [3; 16]), 8), "another part");
    assert_eq!(name, part_name(&header(1, 2, [3; 16]), 7));
    assert_eq!(name.len(), "pipelines-".len() + 64 + 1 + 16, "{name}");
}

/// The fill past capacity: six devices' parts and lists, an earlier version's whole cache, a
/// temporary file and the state beside them. A device's seed keeps its own files and those of the
/// three devices whose parts were written last, removes the rest and the whole cache, and touches
/// nothing else, whether or not it has a part of its own yet.
#[test]
fn a_directory_keeps_the_parts_of_at_most_four_devices() {
    let scratch = Scratch::new("devices");
    fs::create_dir_all(&scratch.0).expect("the directory");
    let base = std::time::SystemTime::now() - Duration::from_secs(600);
    let put = |name: &str, after: u64| {
        let file = fs::File::create(scratch.0.join(name)).expect("a file");
        let time = base + Duration::from_secs(after);
        file.set_modified(time).expect("its time");
    };
    let names = |device: u8| {
        let header = header(1, 2, [device; 16]);
        [
            part_name(&header, 1),
            part_name(&header, 2),
            recent_name(&header),
        ]
    };
    for device in 0..6u8 {
        // The first part of each is older than every other device's second.
        for (name, after) in names(device).iter().zip([0, 100, 0]) {
            put(name, after + u64::from(device));
        }
    }
    let own = header(1, 2, [9; 16]);
    let whole = part_name(&own, 0)[.."pipelines-".len() + 64].to_owned();
    put(&whole, 500);
    let temp = format!("{}.1234.0.tmp", names(0)[0]);
    fs::write(scratch.0.join(&temp), b"half").expect("a temporary file");
    fs::write(scratch.0.join("state"), b"state").expect("a state");
    let held = || {
        let mut names: Vec<String> = (fs::read_dir(&scratch.0).expect("the directory").flatten())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    let mut kept: Vec<String> = (7 - DEVICES_KEPT as u8..6).flat_map(names).collect();
    kept.extend([temp, "state".to_owned()]);
    kept.sort();
    prune_parts(&scratch.0, &own);
    assert_eq!(held(), kept, "the three written last of the others");
    fs::write(scratch.0.join(part_name(&own, 3)), b"own").expect("its own part");
    kept.push(part_name(&own, 3));
    kept.sort();
    prune_parts(&scratch.0, &own);
    assert_eq!(held(), kept, "its own and those three: four");
}

/// A killed write's temporary file beside a part (its process ended between the write and the
/// rename) is removed at a device's seed once it is older than a minute, whichever part or list it
/// was for; one younger, which a write in another process may still rename, stays, as does a
/// temporary file of anything else.
#[test]
fn a_directory_removes_a_killed_write_s_temporary_file() {
    let scratch = Scratch::new("stale-temps");
    fs::create_dir_all(&scratch.0).expect("the directory");
    let (own, other) = (header(1, 2, [9; 16]), header(1, 2, [3; 16]));
    let old = std::time::SystemTime::now() - Duration::from_secs(600);
    let killed = |name: &str| {
        let file = fs::File::create(scratch.0.join(name)).expect("a temporary file");
        file.set_modified(old).expect("its time");
    };
    let stale = [
        format!("{}.4321.7.tmp", part_name(&own, 1)),
        format!("{}.4321.8.tmp", part_name(&other, 1)),
        format!("{}.4321.9.tmp", recent_name(&own)),
    ];
    for name in &stale {
        killed(name);
    }
    let foreign = "state.4321.0.tmp";
    killed(foreign);
    let fresh = format!("{}.4322.0.tmp", part_name(&own, 1));
    fs::write(scratch.0.join(&fresh), b"half").expect("a write's temporary file");
    prune_parts(&scratch.0, &own);
    for name in &stale {
        assert!(!scratch.0.join(name).exists(), "{name} removed");
    }
    assert!(scratch.0.join(&fresh).exists(), "a young one stays");
    assert!(scratch.0.join(foreign).exists(), "another file's stays");
}

/// A part's file gives its keys, read with its data's header alone, and its data, and neither where
/// it is cut short, of another device, or a bit of it is flipped.
#[test]
fn a_part_that_does_not_check_is_a_miss() {
    let scratch = Scratch::new("part");
    fs::create_dir_all(&scratch.0).expect("the directory");
    let own = header(1, 2, [9; 16]);
    let keys = [3u64, u64::MAX, 0];
    let listed: Vec<u8> = keys.iter().flat_map(|key| key.to_le_bytes()).collect();
    let data = [&own[..], &[7; 100]].concat();
    let whole = [&part_head(&listed, &data)[..], &listed, &data].concat();
    let path = scratch.0.join("part");
    let read = |bytes: &[u8]| {
        fs::write(&path, bytes).expect("the file");
        let keys = read_keys(&path, &own);
        (keys, part_data(bytes).map(<[u8]>::to_vec))
    };
    let held = Some((keys.to_vec(), data.len() as u64));
    assert_eq!(read(&whole), (held.clone(), Some(data.clone())));
    assert_eq!(read(&whole[..whole.len() - 1]), (None, None), "cut short");
    assert_eq!(read(&[]), (None, None), "empty");
    assert_eq!(read(&whole[..20]), (None, None), "a cut head");
    let flipped = |at: usize| {
        let mut bytes = whole.clone();
        bytes[at] ^= 1;
        read(&bytes)
    };
    assert_eq!(flipped(0), (None, None), "its magic");
    assert_eq!(flipped(45), (None, Some(data.clone())), "a key");
    assert_eq!(flipped(40 + 24 + 20), (None, None), "its data's header");
    assert_eq!(flipped(whole.len() - 1), (held, None), "its data");
    let other = header(1, 5, [9; 16]);
    fs::write(&path, &whole).expect("the file");
    assert_eq!(read_keys(&path, &other), None, "another device's");
    let count = [&whole[..8], &[0xff; 8], &whole[16..]].concat();
    assert_eq!(read(&count), (None, None), "a count past the file");
}

/// The list of the parts by last use reads back as it was written, and a text it did not write
/// reads as nothing.
#[test]
fn a_list_of_parts_reads_back() {
    let ids = [5u64, u64::MAX, 0];
    let text = recent_text(2, ids.into_iter());
    assert_eq!(recent_parts(&text), Some((2, ids.to_vec())));
    assert_eq!(
        recent_parts(&recent_text(0, [].into_iter())),
        Some((0, vec![]))
    );
    assert_eq!(recent_parts(""), None);
    assert_eq!(recent_parts("2\nnot a number\n"), None);
}

/// A part's number is later than every one before it, taken on many threads at once.
#[test]
fn a_part_s_number_is_later_than_those_before_it() {
    let ids = || (0..1000).map(|_| new_id()).collect::<Vec<_>>();
    let mut all: Vec<Vec<u64>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4).map(|_| scope.spawn(ids)).collect();
        let joined = threads.into_iter().map(|thread| thread.join());
        joined.map(|ids| ids.expect("the numbers")).collect()
    });
    assert!(all.iter().all(|ids| ids.is_sorted()));
    let mut all: Vec<u64> = all.drain(..).flatten().collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 4000);
}

/// The lowerings waiting for the cache thread: a file that would take a queue holding files past
/// its bound is refused and nothing is queued; the rest come out in order, and each taken makes
/// room. An empty queue takes a file larger than the bound, alone, and refuses the next until it is
/// taken.
#[test]
fn the_write_queue_refuses_a_file_past_its_bound() {
    let mut pending = Pending::new(10);
    assert!(pending.push("a".into(), vec![1; 4]));
    assert!(pending.push("b".into(), vec![2; 6]));
    assert!(!pending.push("c".into(), vec![3]), "full: dropped");
    assert!(
        !pending.push("d".into(), vec![4; 11]),
        "larger than the bound"
    );
    assert_eq!(pending.pop(), Some(("a".into(), vec![1; 4])));
    assert!(pending.push("c".into(), vec![3; 4]), "room again");
    assert_eq!(pending.pop(), Some(("b".into(), vec![2; 6])));
    assert_eq!(pending.pop(), Some(("c".into(), vec![3; 4])));
    assert_eq!(pending.pop(), None);
    assert!(
        pending.push("e".into(), vec![5; 11]),
        "larger than the bound, into an empty queue: kept alone"
    );
    assert!(!pending.push("f".into(), vec![6]), "behind it: dropped");
    assert_eq!(pending.pop(), Some(("e".into(), vec![5; 11])));
    assert!(pending.push("f".into(), vec![6]), "room again");
}

#[test]
fn an_earlier_versions_pipeline_data_is_removed_at_open() {
    let scratch = Scratch::new("store-earlier");
    let store = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    for n in 0..6 {
        assert!(store.put(&name(n), &[n as u8; 100]));
    }
    assert_eq!(state(&store).young, 2);
    drop(store);
    let earlier: Vec<PathBuf> = [1, 2]
        .iter()
        .map(|g| scratch.0.join(format!("g{g}/pipelines/{:032x}", 7)))
        .collect();
    for dir in &earlier {
        fs::create_dir_all(dir).expect("an earlier version's directory");
        fs::write(dir.join(format!("{:064x}", 1)), [1; 50]).expect("its file");
    }
    let reopened = Store::open(scratch.0.clone(), 1000, Counters::new(), Versions::BUILT);
    reopened.settle();
    for g in [1, 2] {
        let dir = scratch.0.join(format!("g{g}/pipelines"));
        assert!(!dir.exists(), "{} removed", dir.display());
    }
    for n in 0..6 {
        assert_eq!(
            reopened.get(&name(n), whole),
            Some(vec![n as u8; 100]),
            "file {n}"
        );
    }
}

/// The stress's cap: a generation of about twelve files, so the stores move on every few writes.
const STRESS_CAP: u64 = 4096;
/// The directory a stress child works in, named by the parent.
const STRESS_DIR: &str = "M2V_RT_STORE_STRESS_DIR";

/// The bytes of key `k`'s file, framed: a length and content of the key's own.
fn content(k: u32) -> Vec<u8> {
    framed(&vec![k as u8; 40 + 13 * k as usize])
}

/// `rounds` lookups of keys a seeded generator picks, each written where it missed; the count of
/// files read that were not the key's own bytes, whole.
fn stress(store: &Arc<Store>, seed: u64, rounds: usize) -> usize {
    let wrong = AtomicUsize::new(0);
    let mut x = seed | 1;
    for _ in 0..rounds {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let k = (x % 24) as u32;
        let want = content(k);
        let found = store.get(&name(k), |bytes| {
            if bytes != want {
                wrong.fetch_add(1, Relaxed);
            }
            Some(())
        });
        // What the cache thread does between a device's lookups, but not after each.
        if x & 0x300 == 0 {
            while store.tidy() {}
            store.remove_some();
        }
        if found.is_none() {
            store.put(&name(k), &want);
        }
    }
    wrong.into_inner()
}

/// A child of the multi-process stress: runs it on the directory the parent names, and does
/// nothing when run alone.
#[test]
#[ignore = "a child of the multi-process stress"]
fn store_stress_child() {
    let Some(dir) = std::env::var_os(STRESS_DIR) else {
        return;
    };
    let store = Store::open(
        PathBuf::from(dir),
        STRESS_CAP,
        Counters::new(),
        Versions::BUILT,
    );
    assert_eq!(stress(&store, u64::from(std::process::id()), 4000), 0);
    store.settle();
}

#[test]
fn stores_in_threads_and_processes_racing_writes_moves_and_flips_corrupt_nothing() {
    let scratch = Scratch::new("store-stress");
    let exe = std::env::current_exe().expect("the test binary");
    let children: Vec<_> = (0..3)
        .map(|_| {
            std::process::Command::new(&exe)
                .args(["tests::cache::store_stress_child", "--exact", "--ignored"])
                .env(STRESS_DIR, &scratch.0)
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("a child")
        })
        .collect();
    let stores: Vec<Arc<Store>> = (0..3)
        .map(|_| {
            Store::open(
                scratch.0.clone(),
                STRESS_CAP,
                Counters::new(),
                Versions::BUILT,
            )
        })
        .collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..6)
            .map(|t| {
                let store = &stores[t % 3];
                scope.spawn(move || stress(store, 0x9e37_79b9 + t as u64, 4000))
            })
            .collect();
        for worker in workers {
            assert_eq!(worker.join().expect("a worker"), 0, "files read whole");
        }
    });
    let start = Instant::now();
    for mut child in children {
        while child.try_wait().expect("the child").is_none() {
            if start.elapsed() > Duration::from_secs(120) {
                let _ = child.kill();
                panic!("a child ran past two minutes");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let out = child.wait_with_output().expect("the child's output");
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "a child read a file whole each time: {said}"
        );
        assert!(
            said.contains("1 passed"),
            "the child ran the stress: {said}"
        );
    }
    for store in &stores {
        store.settle();
    }
    // With every writer done, young counts at least what it holds: no count was lost.
    let now = state(&stores[0]);
    assert!(
        now.bytes >= bytes_under(&stores[0].generation(now.young)),
        "{now:?}"
    );
    assert!(now.young > 10, "the stores moved on: {now:?}");
    // Old and young, and at most a generation a removal could not finish while a writer still
    // wrote into it.
    assert!(
        scratch.bytes() <= STRESS_CAP * 3 / 2,
        "{} bytes",
        scratch.bytes()
    );
    for k in 0..24 {
        let read = stores[0].get(&name(k), |bytes| Some(bytes == content(k)));
        assert_ne!(read, Some(false), "key {k} whole");
    }
}

/// The store on `scratch` as a device's cache thread takes it up: its names and its list read.
fn started(scratch: &Scratch, cap: u64, counters: &Counters) -> Arc<Store> {
    let store = Store::open(scratch.0.clone(), cap, counters.clone(), Versions::BUILT);
    store.list();
    store.begin_ahead();
    store
}

/// Reads ahead until there is nothing left, and returns how many files the store's device read so.
fn read_all(store: &Store, counters: &Counters) -> u64 {
    while store.ahead.is_reading() {
        store.read_ahead();
    }
    counters.metrics().cache_files_read_ahead
}

/// The names the list in `scratch` holds.
fn listed(scratch: &Scratch) -> Vec<String> {
    let list = fs::read_to_string(scratch.0.join(LIST)).expect("the list");
    list.lines().skip(1).map(str::to_owned).collect()
}

/// The files a run looked up or wrote are listed in the order it used them, and the next run reads
/// each once, but for those a lookup asked for first and those that are gone. A run that uses no
/// other file writes no list, and one that does lists its own.
#[test]
fn a_store_reads_ahead_what_the_run_before_it_used() {
    let scratch = Scratch::new("ahead-hits");
    let counters = Counters::new();
    let store = started(&scratch, 2000, &counters);
    for n in 0..12 {
        assert!(store.put(&name(n), &[n as u8; 100]), "file {n}");
    }
    // Files 0 to 9 are in old, 10 and 11 in young; the run uses 11, 3 and 10.
    for n in [11, 3, 10, 3] {
        assert_eq!(store.get(&name(n), whole), Some(vec![n as u8; 100]));
    }
    assert_eq!(read_all(&store, &counters), 0, "no run was before it");
    store.list_used();
    assert_eq!(
        listed(&scratch),
        [11, 3, 10].map(name),
        "in the order of use"
    );
    drop(store);

    let counters = Counters::new();
    let store = started(&scratch, 2000, &counters);
    assert_eq!(store.get(&name(3), whole), Some(vec![3; 100]));
    let first = store.ahead.next().map(|(file, _)| file);
    assert_eq!(first, Some(name(11)), "the first the run used");
    assert_eq!(read_all(&store, &counters), 1, "10, and not 3 again");
    let written = counters.metrics().cache_bytes_written;
    store.list_used();
    assert_eq!(
        counters.metrics().cache_bytes_written,
        written,
        "the list names each file used"
    );
    assert_eq!(store.get(&name(4), whole), Some(vec![4; 100]));
    store.list_used();
    assert_eq!(listed(&scratch), [3, 4].map(name), "what this run used");
    drop(store);

    let counters = Counters::new();
    for generation in ["g1", "g2"] {
        let _ = fs::remove_file(scratch.0.join(generation).join(name(4)));
    }
    let store = started(&scratch, 2000, &counters);
    assert_eq!(read_all(&store, &counters), 1, "3 alone, 4 being gone");
}

/// A list another build wrote, one cut short or changed, and one that is no text name no file. A
/// list names at most its bound of files, in at most its bound of bytes.
#[test]
fn a_store_reads_nothing_ahead_from_a_list_that_does_not_check() {
    let scratch = Scratch::new("ahead-list");
    let store = started(&scratch, 2000, &Counters::new());
    assert!(store.put(&name(0), &[0; 100]));
    drop(store);
    let built = (Versions::BUILT.semantics, Versions::BUILT.format);
    let names = [name(7), name(0)];
    let good = list_text(built, &names);
    let read = |list: &[u8]| {
        fs::write(scratch.0.join(LIST), list).expect("the list");
        let counters = Counters::new();
        read_all(&started(&scratch, 2000, &counters), &counters)
    };
    assert_eq!(read(good.as_bytes()), 1, "file 0, 7 being gone");
    for (what, list) in [
        ("newer semantics", list_text((built.0 + 1, built.1), &names)),
        ("newer format", list_text((built.0, built.1 + 1), &names)),
        ("cut short", good[..good.len() - 1].to_owned()),
        ("changed", good.replace('7', "8")),
        ("no first line", names.concat()),
        ("empty", String::new()),
    ] {
        assert_eq!(read(list.as_bytes()), 0, "{what}");
    }
    assert_eq!(read(&[0xff; 64]), 0, "no text");
    assert_eq!(read(&vec![b'a'; LIST_BYTES as usize + 1]), 0, "too long");

    let store = started(&scratch, 2000, &Counters::new());
    for n in 0..LISTED as u32 + 2 {
        store.ahead.uses(&record_of(n).0);
    }
    let names = store.ahead.to_list().expect("names to list");
    assert_eq!(names.len(), LISTED);
    let extended: Vec<_> = (0..LISTED as u32)
        .map(|n| Caches::record_file(&digest(n), true))
        .collect();
    let longest = list_text((u32::MAX, u32::MAX), &extended).len() as u64;
    assert!(longest <= LIST_BYTES, "{longest} bytes at most");
}

/// The list is read behind the device's start, so a run may use files first: each is left out of what
/// is read ahead, each stays among the files the run used, and the list is written again only where it
/// lacks one of them, as where the list was read before the use.
#[test]
fn a_file_used_before_the_list_is_read_is_held_against_it() {
    let list = || [1, 2, 3].map(name).to_vec();
    for (used, left, written) in [
        ([2, 1], vec![name(3)], None),
        (
            [2, 4],
            [1, 3].map(name).to_vec(),
            Some([2, 4].map(name).to_vec()),
        ),
    ] {
        for before in 0..=used.len() {
            let ahead = ReadAhead::default();
            let uses = |files: &[u32]| files.iter().for_each(|&n| ahead.uses(&name(n)));
            uses(&used[..before]);
            ahead.begin(list());
            uses(&used[before..]);
            let read: Vec<_> = std::iter::from_fn(|| ahead.next().map(|(file, _)| file)).collect();
            assert_eq!(read, left, "{before} of {used:?} used first");
            assert_eq!(ahead.is_unlisted(), written.is_some());
            assert_eq!(ahead.to_list(), written, "{before} of {used:?} used first");
        }
    }
}

/// A device reads ahead at most its bound of bytes: no more of a file than is left of it, and no
/// file past it.
#[test]
fn a_store_reads_ahead_no_more_than_its_bound_of_bytes() {
    let ahead = ReadAhead::default();
    ahead.begin([1, 2, 3].map(name).to_vec());
    assert_eq!(ahead.next(), Some((name(1), AHEAD_BYTES)));
    ahead.took(AHEAD_BYTES - 5);
    assert_eq!(ahead.next(), Some((name(2), 5)));
    ahead.took(5);
    assert!(!ahead.is_reading());
    assert_eq!(ahead.next(), None);
}
