//! The device's caches: a kernel lowered and a `VkPipeline` compiled in one run cost little in the
//! next. Compute and render pipelines. The README's "The cache directory" says what the directory
//! holds, when each file is read, written and removed, and the bounds; this is what the code keeps
//! to under it.
//!
//! **The pipeline cache** is in parts, each one `VkPipelineCache`, internally synchronized, and one
//! file: the open part, which new pipelines are made through and which alone grows and is written,
//! and the full ones ([`Part`]), at [`PART_BYTES`] of data. A part lists the keys ([`Key`]) of the
//! pipelines made through it, and a pipeline is made through the part that lists its key. So a run
//! writes the part it adds to and no more, holds in memory the parts it needs, and past
//! [`PIPELINE_CACHE_BOUND`] loses the parts used longest ago and not everything. The cache thread
//! makes an empty open part first, which a creation that comes before it waits for, then reads the
//! keys of the parts in the directory and takes the latest one that is not full up again as the
//! open one. The empty cache it replaces, and one a removed part held, are destroyed once no
//! creation holds them. The parts a directory keeps are those of [`DEVICES_KEPT`] devices, and a
//! temporary file left beside one goes once it is older than [`STALE_TEMP`]. The cache thread looks
//! at the open part [`QUIET_NANOS`] after creation went quiet. Its end, at a quiesce or at the
//! device's teardown, writes it once more where its size changed at all: where a creation still
//! runs, it waits for it until the quiesce's deadline, past which the write is skipped and counted
//! (`Metrics::pipeline_cache_writes_skipped`). A write skipped for its size keeps that size as the
//! last written, so the drop after it neither reads the same data again nor counts another skip.
//! Where the open part's file lacks [`LATE_COMPILED`] of compile time or more, the creation calls'
//! time the cache did not answer, the cache thread looks once more after [`LATE_NANOS`] with no
//! creation, and writes what grew at all: a late write, of one part.
//!
//! **Reads exclude creations.** Every creation holds a lock shared ([`Caches::creations`]) from
//! before it takes a cache until it ends, and the cache thread's look holds it exclusive around its
//! reads of the cache's size and data, taken by a try. So the cache thread never waits for a
//! creation, and a creation that begins during a look waits for that look alone. Vulkan lets a
//! thread read an internally synchronized cache's data while another creates through it, but
//! Intel's Windows driver (101.2145) for the UHD Graphics 630 has faulted inside
//! `vkGetPipelineCacheData` so. A full part's data is read once, as it fills, and never again.
//!
//! **The files of the store.** A lowering's bytes are the translator's self-checking encoding
//! (`CompiledFunction::to_bytes`), and bytes that do not decode for the key are a miss. A
//! partial-threadgroups variant the translator refused is kept as a marker of why (the structure
//! the refusal names, or another refusal), and so is the translator's answer that a
//! kernel observes its threadgroup partition, under its variant's key, until that variant's
//! lowering replaces it. A render content's record ([`record_bytes`], [`RECORD_LEN`] bytes) names
//! each of its functions' lowerings and, on a device without the attachment feedback loop,
//! its fragment function's lowering for the no inputs form where it has one ([`Lowerings`]). A
//! state of a content the device does not hold
//! reads it in place of asking the inputs of its compile (`Device::render_stage_inputs`),
//! which decodes and specializes both functions.
//!
//! **The generations.** A lookup reads no state: a store keeps young's number as it last read or
//! wrote the `state` file, so a move another store made is seen at this store's next write, and
//! until then its lookups try the generations it knew, a miss at worst. That holds too for a store
//! still open under an older translator when a newer one ([`Versions`]) retires its generations. A
//! state hands its lowering to the cache thread ([`keep_translation`]) and returns; one that would
//! take those waiting past [`PENDING_BYTES`] is dropped and counted. It removes
//! a dead generation too, a few files at a time, so a write waits behind few removals and no thread
//! that submits, waits for or completes work removes files. A write is counted in young before it is made and given back where it fails, so
//! the count is never below what young holds.
//!
//! **The names.** A lookup of a file that is not there still takes the directory's lock in the
//! kernel, which the cache thread's own writes there hold while the filesystem makes them wait. So
//! the store keeps the names of young's and old's files in memory, at most [`NAMES_KEPT`] a
//! generation, read once by the cache thread ([`Store::list`]) and added to by each write and move
//! of the store's own, and a lookup asks the disk for no file they lack. The names only spare the
//! disk: a name whose file is gone is a miss once the disk is asked.
//!
//! **No creation changes the directory.** A lookup only reads: a file it finds in old, to be moved
//! into young, and a torn one, to be removed, it leaves to the cache thread ([`Store::tidy`]), at
//! most [`LEFT_KEPT`] at a time. So no creation waits for the state file's lock, nor for a
//! directory's to change it. The cache thread does what lookups left before its next write; and
//! where a write or a move makes the next generation young, the files still left go there with it,
//! under the state file's lock, which a removal takes before it lists the dead: so a file a lookup
//! used is not removed with old. Where they do not all fit in half the cap, the rest are, and a
//! file of a generation that another store's move left dead may be.
//!
//! **Reading ahead.** At a device's start the cache thread reads the files the last run used, in its
//! order, off the threads that will look them up (`crate::read_ahead`), so a lookup finds its file in
//! the system's page cache.
//!
//! **A read writes nothing.** Every file of the directory is opened so that its access time stays as
//! it is, where the system can ([`open_to_read`]): the system's own write of it would hold the
//! thread that reads.
//!
//! **The temporaries** of the store are made in a directory of their own under the generation
//! ([`NEW`]), which no lookup opens a file in: making a file holds its directory's lock in the
//! kernel, for hundreds of milliseconds at times where the filesystem waits for its journal, and a
//! lookup of a name the kernel does not hold takes that lock. The rename still takes the lock of
//! the directory lookups read. One a killed write left goes with its generation.

use crate::counters::{Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::pipeline::VariantRefusal;
use crate::read_ahead::{self, ReadAhead};
use crate::stage;
use crate::times::host_time;
use ash::vk;
use metal2vulkan::cache::{Hash256, ARTIFACT_FORMAT_VERSION, SEMANTICS_VERSION};
use metal2vulkan::error::PartialThreadgroupsCause;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{
    Arc, Condvar, Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
    TryLockError,
};
use std::time::{Duration, Instant, SystemTime};

/// The cap of the lowerings in a cache directory where the consumer names none: half of it, what
/// the store is sure to keep, is about seven times the 9.16 MB a long recorded session's 282
/// lowerings fill.
pub(crate) const DEFAULT_CAP: u64 = 128 << 20;
/// The most bytes of data the parts of a device's pipeline cache hold, in memory and in the cache
/// directory: 256 MiB, about one and a half times the largest set measured, the 177.1 MB ANV
/// (Mesa's Intel driver, on an Iris Xe) holds for the 1022 pipelines of one compute benchmark's
/// boot, against 22.8 MB on NVIDIA's driver and 5.5 MB on RADV for about as many; and past the
/// 62.6 MB KosmicKrisp (the Mac host's driver) writes for a long recorded session's 448 pipelines,
/// against 1.5-11.1 MB on NVIDIA's, RADV's and ANV's drivers for those.
pub(crate) const PIPELINE_CACHE_BOUND: u64 = 256 << 20;
/// The bytes of data at which the open part is full: 16 MiB, a sixteenth of
/// [`PIPELINE_CACHE_BOUND`], so NVIDIA's largest set measured takes two parts and RADV's one.
pub(crate) const PART_BYTES: u64 = PIPELINE_CACHE_BOUND / 16;
/// The pipelines made through the open part at which it is full whatever its data: 16,384, 1 KiB of
/// [`PART_BYTES`] each. It bounds the keys held for a driver that keeps nothing in its caches.
const PART_KEYS: usize = 1 << 14;
/// The most full parts a device keeps: twice the sixteen the bound takes, for the smaller ones
/// devices that ran at once leave.
pub(crate) const PARTS_KEPT: usize = 32;
/// How long pipeline creation stays quiet, no creation running and none ending, before the
/// cache thread looks at the cache: 20 ms, in nanoseconds of [`host_time`].
const QUIET_NANOS: u64 = 20_000_000;

/// How long no creation has ended when the cache thread looks for a late write, in nanoseconds.
const LATE_NANOS: u64 = 10_000_000_000;

/// The compile time the open part's file lacks that is worth a late write, in nanoseconds.
pub(crate) const LATE_COMPILED: u64 = 1_000_000_000;

/// The age past which a part's or a stage entry's temporary file ([`write_whole`]) is a write's
/// that ended before its rename, its process killed or crashed, and the prune of its directory
/// removes it ([`prune_parts`], `crate::stage`'s): a write's file lives only for that write. A
/// younger one, of a write another process may still rename, stays; where a prune removes one a
/// write still holds, that write fails, a miss.
const STALE_TEMP: Duration = Duration::from_secs(60);

/// How often the cache thread's last write of the open part ([`Caches::last_write`]) tries again
/// for [`Caches::creations`] while a creation holds it.
const LAST_WRITE_STEP: Duration = Duration::from_millis(10);

/// The first bytes of a stage entry's data, before its length and checksum ([`frame`]).
const MAGIC: &[u8; 8] = b"m2vblob1";
/// The first bytes of a part's file ([`part_head`]).
const PART_MAGIC: &[u8; 8] = b"m2vpart1";
/// The start of the name of a device's parts, under the cache directory. A file named by a header
/// alone is an earlier version's, the whole cache in one: removed where it is found.
const PARTS: &str = "pipelines";
/// The start of the name of the file that lists a device's parts by last use ([`recent_text`]).
const RECENT: &str = "recent";
/// The most devices whose parts a cache directory keeps: four kinds of device or driver versions.
pub(crate) const DEVICES_KEPT: usize = 4;
/// The most bytes of lowerings waiting for the cache thread to write them: about the 9.16 MB a long
/// recorded session's 282 lowerings fill. A lowering larger than this alone is queued where none
/// waits, so the heaviest kernels, the costliest to lower again, are kept too.
pub(crate) const PENDING_BYTES: u64 = 8 << 20;
/// The most files of one generation whose names a store keeps in memory: 65,536, above twenty
/// times those half of [`DEFAULT_CAP`] holds at the mean size of a long recorded session's
/// lowerings (32 KB). A lookup in a generation that holds more asks the disk.
pub(crate) const NAMES_KEPT: usize = 1 << 16;
/// The most files a store's lookups leave to the cache thread ([`Store::tidy`]): 4,096, about what
/// a store of [`DEFAULT_CAP`] holds at 32 KB a file. Past it a file stays as it is until a later
/// lookup of it.
pub(crate) const LEFT_KEPT: usize = 1 << 12;
/// The most files of a dead generation removed before the cache thread looks for a lowering to
/// write: each write waits behind that many removals at most.
const REMOVED_AT_ONCE: usize = 16;
/// What a translation file holds where the translator refused the lowering, but for a structure of
/// the kernel's ([`REFUSALS`]): bytes no lowering encodes to, and that a file cut short is not.
const REFUSED: &[u8] = b"m2v-refused";
/// Each refusal of a partial-threadgroups variant the cache directory keeps
/// ([`VariantRefusal`]), with the marker its translation file holds: one for each structure of the kernel's the translator names, and any
/// other refusal's ([`REFUSED`]). The markers are bytes no lowering encodes to, no two alike nor
/// [`OBSERVES`], and none a file cut short.
pub(crate) const REFUSALS: [(VariantRefusal, &[u8]); 3] = [
    (
        VariantRefusal::Structure(PartialThreadgroupsCause::OtherForm),
        b"m2v-refused-form",
    ),
    (
        VariantRefusal::Structure(PartialThreadgroupsCause::TileFunction),
        b"m2v-refused-tile",
    ),
    (VariantRefusal::Translator, REFUSED),
];
/// What a partial-threadgroups variant's translation file holds where the translator answered
/// that the kernel observes its threadgroup partition, until the variant is lowered over it:
/// bytes no lowering encodes to, nor another marker, and that a file cut short is
/// not. The file is named by the variant's `FunctionCompileKey`, which covers everything that changes the answer:
/// the kernel's AIR, entry, constants and linked functions, its lowering inputs, the device
/// profile's fingerprint and the translator's semantics version, which a change to the answer
/// bumps. It is 12 bytes, written and counted as a lowering is, within the store's cap.
pub(crate) const OBSERVES: &[u8] = b"m2v-observes";
/// The translations' directory, under a generation.
const TRANSLATIONS: &str = "translations";
/// The render contents' records' directory, under a generation.
const RENDERS: &str = "renders";
/// The first bytes of a render content's record: its layout's name and version.
const RECORD: &[u8; 8] = b"m2vrndr2";
/// The length of a render content's record ([`record_bytes`]): its first bytes, two versions, the
/// descriptor's key, three stages of a tag and a digest each, and the checksum.
pub(crate) const RECORD_LEN: usize = 8 + 4 + 4 + 32 + 3 * 33 + 8;
/// The first bytes of a render content's observed render-pass forms marker.
const FORMS: &[u8; 8] = b"m2vfrm01";
/// The length of a render content's observed render-pass forms marker ([`form_bytes`]): magic,
/// semantics version, content digest, observed form bitmask, and checksum.
pub(crate) const FORM_LEN: usize = 8 + 4 + 32 + 1 + 8;
/// Observed render-pass form bit for the own-inputs form (`inputs = true`).
pub(crate) const FORM_OWN: u8 = 1 << 0;
/// Observed render-pass form bit for the no-inputs (`bare`) form (`inputs = false`).
pub(crate) const FORM_BARE: u8 = 1 << 1;
/// Mask of all valid observed render-pass form bits (`FORM_OWN | FORM_BARE`).
pub(crate) const FORM_ALL: u8 = FORM_OWN | FORM_BARE;
/// The directory, under a generation, the store writes each file in before it renames it into its
/// own ([`write_through`]).
pub(crate) const NEW: &str = "new";
/// The directory, under a generation, an earlier version kept a file of pipeline data per
/// `VkPipeline` in: removed where it is found.
const PIPELINES: &str = "pipelines";
/// The state file, under the cache directory.
const STATE: &str = "state";
/// Where the newest versions the state file records start in it, after young's number, its
/// bytes and their checksum.
const NEWEST_AT: u64 = 24;

/// Young's number and the bytes counted in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct State {
    pub(crate) young: u64,
    pub(crate) bytes: u64,
}

/// The translator's versions a store writes its files under: its semantics version, which every
/// lowering's and record's name holds, and its artifact format version, under which alone a
/// lowering decodes. So a store under newer versions reads no file of older ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Versions {
    pub(crate) semantics: u32,
    pub(crate) format: u32,
}

impl Versions {
    /// This build's translator's.
    pub(crate) const BUILT: Versions = Versions {
        semantics: SEMANTICS_VERSION,
        format: ARTIFACT_FORMAT_VERSION,
    };

    /// The semantics version, then the artifact format version.
    fn pair(self) -> (u32, u32) {
        (self.semantics, self.format)
    }

    /// Whether either version is above `other`'s.
    fn newer_than(self, other: Versions) -> bool {
        self.semantics > other.semantics || self.format > other.format
    }

    /// The higher of each version.
    fn newest(self, other: Versions) -> Versions {
        Versions {
            semantics: self.semantics.max(other.semantics),
            format: self.format.max(other.format),
        }
    }
}

/// The names of the files one generation holds, so that a lookup of a file it does not hold asks
/// no disk ([`Store::list`]).
pub(crate) struct Names {
    generation: u64,
    /// Set once the generation's directories were read, or from the start where it began empty:
    /// before, a name that is not among `held` may be on disk.
    whole: bool,
    /// The [`checksum`] of each file's path under the generation, at most [`NAMES_KEPT`]; none
    /// where the generation holds more or could not be read, and every lookup in it asks the disk.
    held: Option<HashSet<u64>>,
}

impl Names {
    /// Generation `generation`'s, none held; `whole` where it holds no file.
    pub(crate) fn new(generation: u64, whole: bool) -> Names {
        Names {
            generation,
            whole,
            held: Some(HashSet::new()),
        }
    }

    /// Adds the [`checksum`]s `files`; where that is past [`NAMES_KEPT`], or `files` is none, it
    /// holds none from now on.
    pub(crate) fn add(&mut self, files: Option<HashSet<u64>>) {
        self.held = self.held.take().zip(files).and_then(|(mut held, files)| {
            held.extend(files);
            (held.len() <= NAMES_KEPT).then_some(held)
        });
    }

    /// Whether the generation holds no `file`, as far as this store knows. A name it holds may be
    /// of a file that is gone: the lookup then asks the disk and misses.
    pub(crate) fn lacks(&self, file: &str) -> bool {
        let held = self.held.as_ref().filter(|_| self.whole);
        held.is_some_and(|held| !held.contains(&checksum(file.as_bytes())))
    }
}

/// What a lookup leaves the cache thread to do with the file it opened.
#[derive(Clone, Copy)]
enum Left {
    /// Move it, of this many bytes, into young: a hit in old.
    Move(u64),
    /// Remove it: its bytes do not decode.
    Remove,
}

/// The lowerings of a cache directory, `translations/<name>` under two generations of at most
/// half of `cap` bytes each (the module's doc).
pub(crate) struct Store {
    root: PathBuf,
    /// Half the cap: the most bytes young counts.
    half: u64,
    /// The translator's versions the store writes its files under.
    versions: Versions,
    /// The state file, open for the store's life; none where it could not be opened, and every
    /// lookup misses.
    state: Option<File>,
    /// Whether the state file is open for writing: a read-only directory serves hits only.
    writable: bool,
    /// Held around the state file's lock, which threads sharing the file share.
    writer: Mutex<()>,
    /// Young's number as this store last read or wrote the state file, 0 before it has: what a
    /// lookup tries, without reading the file. It only grows.
    young: AtomicU64,
    /// The file names of young and old, each from the cache thread's read of it ([`Store::list`])
    /// or from its start where this store began it.
    names: Mutex<Vec<Names>>,
    /// The files lookups left to the cache thread, at most [`LEFT_KEPT`], each under the generation
    /// the lookup found it in.
    left: Mutex<BTreeMap<String, (u64, Left)>>,
    /// The files the last run used, read before their lookups, and those this one uses.
    pub(crate) ahead: ReadAhead,
    /// The device's counters, which hold the lookups' time.
    counters: Counters,
    /// The removal of the dead generations while one is left to try ([`Store::remove_some`]).
    removal: Mutex<Option<Removal>>,
    /// The times the store listed the cache directory.
    #[cfg(test)]
    pub(crate) listings: AtomicUsize,
    /// The times the store read the state file outside its lock.
    #[cfg(test)]
    pub(crate) state_reads: AtomicUsize,
    /// The times a lookup opened, or tried to open, a file under a generation.
    #[cfg(test)]
    pub(crate) file_opens: AtomicUsize,
    /// The times the store read a generation's file names.
    #[cfg(test)]
    pub(crate) name_lists: AtomicUsize,
}

impl Store {
    /// The store in `root` under the translator's `versions`, made where it is missing. It
    /// retires both generations where the directory records older versions ([`Store::meet`]),
    /// and starts the removal of the generations that leaves dead, of a generation a removal
    /// before left, and of an earlier version's pipeline data.
    pub(crate) fn open(
        root: PathBuf,
        cap: u64,
        counters: Counters,
        versions: Versions,
    ) -> Arc<Store> {
        let _ = fs::create_dir_all(&root);
        let path = root.join(STATE);
        let opened = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path);
        let (state, writable) = match opened {
            Ok(file) => (Some(file), true),
            Err(_) => (File::open(&path).ok(), false),
        };
        let store = Arc::new(Store {
            root,
            half: cap / 2,
            versions,
            state,
            writable,
            writer: Mutex::new(()),
            young: AtomicU64::new(0),
            names: Mutex::new(Vec::new()),
            left: Mutex::new(BTreeMap::new()),
            ahead: ReadAhead::default(),
            counters,
            removal: Mutex::new(None),
            #[cfg(test)]
            listings: AtomicUsize::new(0),
            #[cfg(test)]
            state_reads: AtomicUsize::new(0),
            #[cfg(test)]
            file_opens: AtomicUsize::new(0),
            #[cfg(test)]
            name_lists: AtomicUsize::new(0),
        });
        store.meet();
        if let Some(state) = store.current() {
            store.young.fetch_max(state.young, Relaxed);
            let young = state.young;
            let dead = young >= 2 && store.generation(young - 2).exists();
            if dead || !store.pipeline_dirs(young).is_empty() {
                store.remove_dead();
            }
        }
        store
    }

    /// Whether the state file is open for writing: a read-only directory serves hits only.
    pub(crate) fn writable(&self) -> bool {
        self.writable
    }

    /// At the open, under the state file's lock: where the state records versions older than
    /// the store's in either, makes young two generations on, counted empty, so the young and old
    /// it found are both dead (no lookup of the store's reads their files), and records the
    /// higher of each version. A state that records the store's versions or newer ones keeps its
    /// generations and its record: a store of an older build on the directory empties nothing of
    /// a newer one's. Versions that are missing or do not check after a state that does (an
    /// earlier version's state file) read as older than every translator's; a state that does not
    /// check at all, a new directory's among them, is rebuilt (the module's doc) and retires
    /// nothing.
    fn meet(&self) {
        self.locked(|file| {
            let recorded = read_newest(file);
            if recorded.is_some_and(|recorded| !self.versions.newer_than(recorded)) {
                return Some(());
            }
            if recorded.is_some() || read_state(file).is_some() {
                self.change(file, |state| {
                    let next = state.young + 2;
                    make_dir(&self.generation(next)).ok()?;
                    *state = State {
                        young: next,
                        bytes: 0,
                    };
                    self.begins_empty(next - 1);
                    self.begins_empty(next);
                    Some(())
                })?;
            }
            let newest = recorded.map_or(self.versions, |recorded| recorded.newest(self.versions));
            write_newest(file, newest).ok()
        });
    }

    /// The directories of an earlier version's pipeline data under young, `young`, and old.
    fn pipeline_dirs(&self, young: u64) -> Vec<PathBuf> {
        (young.saturating_sub(1)..=young)
            .map(|number| self.generation(number).join(PIPELINES))
            .filter(|dir| dir.exists())
            .collect()
    }

    /// What `decode` makes of the bytes of `file`, a path under a generation, where the
    /// directory holds it and they decode ([`find`](Self::find)): on the calling thread, a creating
    /// one, its time counted (`Metrics::cache_lookup_nanos`).
    pub(crate) fn get<T>(
        self: &Arc<Self>,
        file: &str,
        decode: impl FnOnce(&[u8]) -> Option<T>,
    ) -> Option<T> {
        let start = host_time();
        let found = self.find(file, decode);
        if found.is_some() {
            self.ahead.uses(file);
        }
        (self.counters).cache_lookup(host_time().saturating_sub(start));
        found
    }

    /// Keeps `bytes` as `file` in young. False where they were not written: more than half the
    /// cap alone, or a failed write.
    pub(crate) fn put(self: &Arc<Self>, file: &str, bytes: &[u8]) -> bool {
        let len = bytes.len() as u64;
        if len > self.half {
            return false;
        }
        let Some((young, counted)) = self.reserve(file, len, None) else {
            return false;
        };
        let new = self.generation(young).join(NEW);
        let write = |path: &Path| write_through(&new, path, &[bytes], None);
        if self.place(young, file, write).is_ok() {
            return true;
        }
        self.give_back(young, counted);
        false
    }

    /// The state, read without the lock where it checks, else under it, rebuilt where it is
    /// missing or does not check.
    pub(crate) fn current(&self) -> Option<State> {
        #[cfg(test)]
        self.state_reads.fetch_add(1, Relaxed);
        read_state(self.state.as_ref()?).or_else(|| self.update(|state| Some(*state)))
    }

    /// Young's number as this store last read or wrote it, read from the state file only where
    /// it has not been yet.
    fn young(&self) -> Option<u64> {
        match self.young.load(Relaxed) {
            0 => {
                let young = self.current()?.young;
                self.young.fetch_max(young, Relaxed);
                Some(young)
            }
            young => Some(young),
        }
    }

    /// Generation `number`'s directory.
    pub(crate) fn generation(&self, number: u64) -> PathBuf {
        self.root.join(format!("g{number}"))
    }

    /// Removes every dead generation the store found, on the calling thread.
    #[cfg(test)]
    pub(crate) fn settle(&self) {
        while self.remove_some() {}
    }

    /// Looks `file` up in young, then old, each only where its names do not say it holds none
    /// ([`Store::lacks`]): `decode`'s answer for its bytes. A hit in old is left to the cache thread
    /// to move, and bytes that do not decode to remove.
    fn find<T>(self: &Arc<Self>, file: &str, decode: impl FnOnce(&[u8]) -> Option<T>) -> Option<T> {
        let young = self.young()?;
        let mut decode = Some(decode);
        for (number, old) in [(young, false), (young.saturating_sub(1), true)] {
            if self.lacks(number, file) {
                continue;
            }
            let path = self.generation(number).join(file);
            #[cfg(test)]
            self.file_opens.fetch_add(1, Relaxed);
            let bytes = match read_fitting(&path, |_| true) {
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Ok(Some(bytes)) => bytes,
                Ok(None) | Err(_) => return None,
            };
            let Some(value) = decode.take().and_then(|decode| decode(&bytes)) else {
                self.leave(file, number, Left::Remove);
                return None;
            };
            if old {
                self.leave(file, number, Left::Move(bytes.len() as u64));
            }
            return Some(value);
        }
        None
    }

    /// Reads and decodes `file` from young, then old, without queuing `Left::Move`/`Left::Remove`,
    /// touching read-ahead, or adding to lookup timing: returns `(in_young, value)` for the cache
    /// thread to merge a `-form` write with any existing mask before writing to young.
    fn peek<T>(&self, file: &str, decode: impl FnOnce(&[u8]) -> Option<T>) -> Option<(bool, T)> {
        let young = self.young()?;
        for (number, in_young) in [(young, true), (young.saturating_sub(1), false)] {
            if self.lacks(number, file) {
                continue;
            }
            let path = self.generation(number).join(file);
            let bytes = match read_fitting(&path, |_| true) {
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Ok(Some(bytes)) => bytes,
                Ok(None) | Err(_) => return None,
            };
            return decode(&bytes).map(|value| (in_young, value));
        }
        None
    }

    /// On the cache thread, at the device's start: takes up the list of the files the last run used
    /// ([`read_ahead::LIST`]), for [`Store::read_ahead`] to read.
    pub(crate) fn begin_ahead(&self) {
        let fits = |len: u64| len <= read_ahead::LIST_BYTES;
        let Ok(Some(text)) = read_fitting(&self.root.join(read_ahead::LIST), fits) else {
            return;
        };
        let text = String::from_utf8(text).unwrap_or_default();
        self.ahead
            .begin(read_ahead::listed_names(self.versions.pair(), &text));
    }

    /// On the cache thread: reads the next file ahead of its lookup, from young or old as a lookup
    /// does, and keeps none of its bytes.
    pub(crate) fn read_ahead(&self) {
        let (Some((file, room)), Some(young)) = (self.ahead.next(), self.young()) else {
            return;
        };
        for number in [young, young.saturating_sub(1)] {
            if self.lacks(number, &file) {
                continue;
            }
            match open_to_read(&self.generation(number).join(&file)) {
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(_) => {}
                Ok(opened) => {
                    if let Ok(bytes) = io::copy(&mut opened.take(room), &mut io::sink()) {
                        self.ahead.took(bytes);
                        self.counters.count(Metric::CacheFilesReadAhead);
                    }
                }
            }
            return;
        }
    }

    /// On the cache thread: writes the list of the files this run used, where the one in the
    /// directory lacks one of them.
    pub(crate) fn list_used(&self) {
        let Some(names) = self.ahead.to_list().filter(|_| self.writable) else {
            return;
        };
        let text = read_ahead::list_text(self.versions.pair(), &names);
        let written = || {
            let generation = self.generation(self.young()?);
            let new = generation.join(NEW);
            make_dir(&generation).and_then(|()| make_dir(&new)).ok()?;
            let list = self.root.join(read_ahead::LIST);
            write_through(&new, &list, &[text.as_bytes()], None).ok()
        };
        if written().is_some() {
            (self.counters).count_by(Metric::CacheBytesWritten, text.len() as u64);
        }
    }

    /// Leaves `file`, of generation `number`, to the cache thread ([`Store::tidy`]).
    fn leave(&self, file: &str, number: u64, what: Left) {
        if !self.writable {
            return;
        }
        let mut left = lock(&self.left);
        if left.len() < LEFT_KEPT {
            left.insert(file.to_owned(), (number, what));
        }
    }

    /// Whether lookups left the cache thread a file.
    fn is_untidy(&self) -> bool {
        !lock(&self.left).is_empty()
    }

    /// On the cache thread: moves into young, or removes, one file a lookup left; false where none
    /// is.
    pub(crate) fn tidy(self: &Arc<Self>) -> bool {
        let first = lock(&self.left).pop_first();
        let Some((file, (number, what))) = first else {
            return false;
        };
        match what {
            Left::Move(len) => {
                self.reserve(&file, len, Some(number));
            }
            Left::Remove => {
                let _ = fs::remove_file(self.generation(number).join(file));
            }
        }
        true
    }

    /// The files lookups left to move, with the generation each is in and its bytes, as many as fit
    /// in `room` bytes; the torn ones are removed. None is left after.
    fn take_left(&self, mut room: u64) -> Vec<(String, u64, u64)> {
        let mut taken = Vec::new();
        // Let go before the first file is removed: a lookup that leaves one takes this lock.
        let mut held = lock(&self.left);
        let left: Vec<_> = std::iter::from_fn(|| held.pop_first()).collect();
        drop(held);
        for (file, (number, what)) in left {
            match what {
                Left::Move(len) if len <= room => {
                    room -= len;
                    taken.push((file, number, len));
                }
                Left::Move(_) => {}
                Left::Remove => {
                    let _ = fs::remove_file(self.generation(number).join(file));
                }
            }
        }
        taken
    }

    /// Whether generation `number` holds no `file`, known without asking the disk
    /// ([`Names::lacks`]).
    fn lacks(&self, number: u64, file: &str) -> bool {
        let names = lock(&self.names);
        let of = names.iter().find(|names| names.generation == number);
        of.is_some_and(|names| names.lacks(file))
    }

    /// For the tests: whether the store has the names of young and old.
    #[cfg(test)]
    pub(crate) fn is_listed(&self) -> bool {
        let names = lock(&self.names);
        names.len() == 2 && names.iter().all(|names| names.whole)
    }

    /// Notes that generation `number` holds no file, as this store, under the state file's lock,
    /// makes it young or the one before young; and forgets those below the one before it.
    fn begins_empty(&self, number: u64) {
        let mut names = lock(&self.names);
        names.retain(|names| names.generation + 1 == number);
        names.push(Names::new(number, true));
    }

    /// On the cache thread: reads the file names of young and old, each where this store does not
    /// have them yet, and forgets those of the generations below old. No lock is held while it
    /// reads, so no lookup waits for it.
    pub(crate) fn list(&self) {
        let Some(young) = self.young() else {
            return;
        };
        for number in [young, young.saturating_sub(1)] {
            {
                let mut names = lock(&self.names);
                names.retain(|names| names.generation + 1 >= young);
                if names.iter().any(|names| names.generation == number) {
                    continue;
                }
                // Before the read, so a file moved there while it runs is added too.
                names.push(Names::new(number, false));
            }
            let listed = self.listed(number);
            let mut names = lock(&self.names);
            if let Some(names) = names.iter_mut().find(|names| names.generation == number) {
                names.add(listed);
                names.whole = true;
            }
        }
    }

    /// The [`checksum`] of the path under generation `number` of each file it holds, at most one
    /// more than [`NAMES_KEPT`] of a kind; none where a directory cannot be read.
    fn listed(&self, number: u64) -> Option<HashSet<u64>> {
        #[cfg(test)]
        self.name_lists.fetch_add(1, Relaxed);
        let mut files = HashSet::new();
        for kind in [TRANSLATIONS, RENDERS] {
            let entries = match fs::read_dir(self.generation(number).join(kind)) {
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                entries => entries.ok()?,
            };
            for entry in entries.take(NAMES_KEPT + 1) {
                let name = entry.ok()?.file_name();
                files.insert(checksum(format!("{kind}/{}", name.to_str()?).as_bytes()));
            }
        }
        Some(files)
    }

    /// Counts the `len` bytes of `name` into young; its number and the bytes counted: none where
    /// young already holds the file at that length, which a second write replaces. Where they take
    /// it past half the cap, the next generation becomes young first, and the files lookups left
    /// ([`Store::take_left`]) are counted and moved into it. A file a lookup used, of generation
    /// `used`, is moved into young too. The moves are made under the state file's lock, after the
    /// count, and one that fails is given back.
    fn reserve(self: &Arc<Self>, name: &str, len: u64, used: Option<u64>) -> Option<(u64, u64)> {
        let (young, counted, turned) = self.locked(|file| {
            let (young, counted, left) = self.change(file, |state| {
                let counted = match self.holds_length(state.young, name, len) {
                    true => 0,
                    false => len,
                };
                if state.bytes.saturating_add(counted) <= self.half {
                    state.bytes += counted;
                    return Some((state.young, counted, None));
                }
                let next = state.young + 1;
                make_dir(&self.generation(next)).ok()?;
                self.begins_empty(next);
                let left = self.take_left(self.half.saturating_sub(len));
                *state = State {
                    young: next,
                    bytes: len + left.iter().map(|(_, _, len)| len).sum::<u64>(),
                };
                Some((next, len, Some(left)))
            })?;
            let turned = left.is_some();
            let mut lost = 0;
            let used = used.map(|number| (name.to_owned(), number, counted));
            for (name, number, len) in used.into_iter().chain(left.into_iter().flatten()) {
                let from = self.generation(number).join(&name);
                // Leave a newer file already written to young alone (e.g. a merged `-form` marker).
                if self.generation(young).join(&name).exists() {
                    let _ = fs::remove_file(&from);
                    lost += len;
                    continue;
                }
                if (self.place(young, &name, |to| fs::rename(&from, to))).is_err() {
                    lost += len;
                }
            }
            if lost > 0 {
                self.change(file, |state| {
                    state.bytes = state.bytes.saturating_sub(lost);
                    Some(())
                });
            }
            Some((young, counted, turned))
        })?;
        if turned {
            self.remove_dead();
        }
        Some((young, counted))
    }

    /// Whether generation `number` holds `file` at `len` bytes.
    fn holds_length(&self, number: u64, file: &str, len: u64) -> bool {
        !self.lacks(number, file)
            && fs::metadata(self.generation(number).join(file)).is_ok_and(|held| held.len() == len)
    }

    /// Takes `len` bytes a failed write counted back out of young, where it is still
    /// `young`.
    fn give_back(&self, young: u64, len: u64) {
        self.update(|state| {
            if state.young == young {
                state.bytes = state.bytes.saturating_sub(len);
            }
            Some(())
        });
    }

    /// Runs `change` on the state under the lock, and writes the state back where it answers.
    fn update<T>(&self, change: impl FnOnce(&mut State) -> Option<T>) -> Option<T> {
        self.locked(|file| self.change(file, change))
    }

    /// Runs `op` on the state file under its lock, where the file is open for writing.
    fn locked<T>(&self, op: impl FnOnce(&File) -> Option<T>) -> Option<T> {
        let file = self.state.as_ref().filter(|_| self.writable)?;
        let _writer = lock(&self.writer);
        file.lock().ok()?;
        let done = op(file);
        let _ = file.unlock();
        done
    }

    /// Under the lock: runs `change` on the state `file` holds, rebuilt where it does not check,
    /// and writes the state back where it answers.
    fn change<T>(&self, file: &File, change: impl FnOnce(&mut State) -> Option<T>) -> Option<T> {
        let mut state = read_state(file).or_else(|| self.rebuild(file))?;
        let answer = change(&mut state)?;
        write_state(file, state).ok()?;
        self.young.fetch_max(state.young, Relaxed);
        Some(answer)
    }

    /// Under the lock, a state for a state file that is missing or does not check: young is the
    /// highest generation there, counted full, or a first generation where there is none.
    fn rebuild(&self, file: &File) -> Option<State> {
        #[cfg(test)]
        self.listings.fetch_add(1, Relaxed);
        let state = match generations(&self.root).into_iter().max() {
            Some(young) => State {
                young: young.max(1),
                bytes: self.half,
            },
            None => {
                self.begins_empty(0);
                self.begins_empty(1);
                State { young: 1, bytes: 0 }
            }
        };
        make_dir(&self.generation(state.young)).ok()?;
        write_state(file, state).ok()?;
        Some(state)
    }

    /// Runs `op` on `file`'s path in generation `young`, and where a directory is missing, once
    /// more after making the file's directories, and [`NEW`], under the generation's. Never the
    /// generation's own: a removal may have taken it, and the write is then a miss.
    fn place(
        &self,
        young: u64,
        file: &str,
        op: impl Fn(&Path) -> io::Result<()>,
    ) -> io::Result<()> {
        self.made(young, file, op)?;
        let mut names = lock(&self.names);
        if let Some(names) = names.iter_mut().find(|names| names.generation == young) {
            names.add(Some(HashSet::from([checksum(file.as_bytes())])));
        }
        Ok(())
    }

    /// [`place`](Self::place), before the generation's names hold the file.
    fn made(&self, young: u64, file: &str, op: impl Fn(&Path) -> io::Result<()>) -> io::Result<()> {
        let mut dir = self.generation(young);
        let path = dir.join(file);
        match op(&path) {
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            done => return done,
        }
        for part in Path::new(file)
            .parent()
            .into_iter()
            .flat_map(Path::components)
        {
            dir.push(part);
            make_dir(&dir)?;
        }
        make_dir(&self.generation(young).join(NEW))?;
        op(&path)
    }

    /// Leaves the generations below old, and an earlier version's pipeline data, to
    /// [`Store::remove_some`], where the store may write.
    fn remove_dead(&self) {
        if self.writable {
            *lock(&self.removal) = Some(Removal::default());
        }
    }

    /// Whether dead generations wait for [`Store::remove_some`].
    pub(crate) fn is_removing(&self) -> bool {
        lock(&self.removal).is_some()
    }

    /// On the cache thread: removes at most [`REMOVED_AT_ONCE`] files of the first dead generation,
    /// and its directory once it is empty, the state made durable before the first; false where
    /// nothing is left to remove. So a write waits behind that many removals at most. A generation
    /// that could not be removed whole, as one another device still writes into, waits for the next
    /// move to a new generation or the next open.
    pub(crate) fn remove_some(&self) -> bool {
        let mut removal = lock(&self.removal);
        let Some(removing) = removal.as_mut() else {
            return false;
        };
        if !removing.durable {
            removing.durable = true;
            if let Some(file) = &self.state {
                let _ = file.sync_all();
            }
        }
        let mut dead = self.dead().into_iter();
        let Some(dir) = dead.find(|dir| !removing.kept.contains(dir)) else {
            *removal = None;
            return false;
        };
        let mut left = REMOVED_AT_ONCE;
        if remove_within(&dir, &mut left).is_err() {
            removing.kept.push(dir);
        }
        true
    }

    /// The generations below old, lowest first, so a removal cut short leaves the one just below
    /// old, which the next open looks for; and an earlier version's pipeline data under young and
    /// old.
    pub(crate) fn dead(&self) -> Vec<PathBuf> {
        // Under the lock: the files a turn to the next generation takes along have left the dead.
        let read = self.locked(read_state).or_else(|| self.current());
        let Some(young) = read.map(|state| state.young) else {
            return Vec::new();
        };
        let mut numbers = generations(&self.root);
        numbers.sort_unstable();
        let mut dead: Vec<PathBuf> = (numbers.into_iter())
            .filter(|&number| number + 1 < young)
            .map(|number| self.generation(number))
            .collect();
        dead.extend(self.pipeline_dirs(young));
        dead
    }
}

/// A removal of dead generations under way.
#[derive(Default)]
struct Removal {
    /// Whether the state that leaves them dead was made durable.
    durable: bool,
    /// Those that could not be removed whole, which this removal tries no more.
    kept: Vec<PathBuf>,
}

/// Removes files under `dir` until `left`, which counts them down, is zero, and each directory left
/// empty, `dir` too. One that is gone already, removed by another device, is no error.
fn remove_within(dir: &Path, left: &mut usize) -> io::Result<()> {
    let gone = |error: io::Error| match error.kind() {
        ErrorKind::NotFound => Ok(()),
        _ => Err(error),
    };
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => return gone(error),
    };
    for entry in entries {
        if *left == 0 {
            return Ok(());
        }
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            remove_within(&entry.path(), left)?;
        } else {
            fs::remove_file(entry.path()).or_else(gone)?;
            *left -= 1;
        }
    }
    match *left {
        0 => Ok(()),
        _ => fs::remove_dir(dir).or_else(gone),
    }
}

#[cfg(test)]
thread_local! {
    /// The directory of each temporary file this thread made ([`write_through`]).
    pub(crate) static MADE_IN: std::cell::RefCell<Vec<PathBuf>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Makes directory `dir` where it is missing; not its parent.
fn make_dir(dir: &Path) -> io::Result<()> {
    match fs::create_dir(dir) {
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(()),
        made => made,
    }
}

/// The generations in `root`, by number.
fn generations(root: &Path) -> Vec<u64> {
    let entries = fs::read_dir(root).into_iter().flatten().flatten();
    entries
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let digits = name.strip_prefix('g')?;
            (!digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()))
                .then(|| digits.parse().ok())?
        })
        .collect()
}

/// The state `file` holds, where it checks.
fn read_state(file: &File) -> Option<State> {
    let mut record = [0; NEWEST_AT as usize];
    read_at(file, &mut record, 0).ok()?;
    let word = |at: usize| u64::from_le_bytes(record[at..at + 8].try_into().expect("8 bytes"));
    let state = State {
        young: word(0),
        bytes: word(8),
    };
    (state.young >= 1 && word(16) == checksum(&record[..16])).then_some(state)
}

/// Writes `state` to `file`, with its checksum.
fn write_state(file: &File, state: State) -> io::Result<()> {
    let mut record = [0; NEWEST_AT as usize];
    record[..8].copy_from_slice(&state.young.to_le_bytes());
    record[8..16].copy_from_slice(&state.bytes.to_le_bytes());
    let sum = checksum(&record[..16]);
    record[16..].copy_from_slice(&sum.to_le_bytes());
    write_at(file, &record, 0)
}

/// The newest versions `file` records after the state, where they check.
fn read_newest(file: &File) -> Option<Versions> {
    let mut record = [0; 16];
    read_at(file, &mut record, NEWEST_AT).ok()?;
    let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().expect("4 bytes"));
    let sum = u64::from_le_bytes(record[8..].try_into().expect("8 bytes"));
    (sum == checksum(&record[..8])).then(|| Versions {
        semantics: word(0),
        format: word(4),
    })
}

/// Writes `versions` to `file` after the state, with their checksum.
fn write_newest(file: &File, versions: Versions) -> io::Result<()> {
    let mut record = [0; 16];
    record[..4].copy_from_slice(&versions.semantics.to_le_bytes());
    record[4..8].copy_from_slice(&versions.format.to_le_bytes());
    let sum = checksum(&record[..8]);
    record[8..].copy_from_slice(&sum.to_le_bytes());
    write_at(file, &record, NEWEST_AT)
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, at)
}

#[cfg(unix)]
fn write_at(file: &File, buf: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, at)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    match std::os::windows::fs::FileExt::seek_read(file, buf, at)? {
        read if read == buf.len() => Ok(()),
        _ => Err(ErrorKind::UnexpectedEof.into()),
    }
}

#[cfg(windows)]
fn write_at(file: &File, buf: &[u8], at: u64) -> io::Result<()> {
    match std::os::windows::fs::FileExt::seek_write(file, buf, at)? {
        written if written == buf.len() => Ok(()),
        _ => Err(ErrorKind::WriteZero.into()),
    }
}

/// The bytes of the file at `path`, where they are `len` long (any length with none); `None`
/// where they are not.
pub(crate) fn read_whole(path: &Path, len: Option<u64>) -> io::Result<Option<Vec<u8>>> {
    read_fitting(path, |held| len.is_none_or(|len| len == held))
}

/// The file at `path`, open to read, its access time left as it is where the system can: on Linux
/// (`O_NOATIME`), which else sets it at the first read behind each write or rename of the file, a
/// write to the disk in a read's place, which waits for the file system's journal. Linux refuses
/// it for another user's file, which is then opened as any other is.
fn open_to_read(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let opened = File::options()
            .read(true)
            .custom_flags(libc::O_NOATIME)
            .open(path);
        if !matches!(&opened, Err(error) if error.kind() == ErrorKind::PermissionDenied) {
            return opened;
        }
    }
    File::open(path)
}

/// The bytes of the file at `path` where `fits` takes its length; `None` where it does not, the
/// file unread.
fn read_fitting(path: &Path, fits: impl Fn(u64) -> bool) -> io::Result<Option<Vec<u8>>> {
    let mut opened = open_to_read(path)?;
    let held = opened.metadata()?.len();
    if !fits(held) {
        return Ok(None);
    }
    let mut bytes = vec![0; usize::try_from(held).map_err(|_| ErrorKind::OutOfMemory)?];
    opened.read_exact(&mut bytes)?;
    Ok(Some(bytes))
}

/// The lowercase hex of `bytes`.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The pipeline cache header `data` begins with, the device's `vkGetPipelineCacheData` of an empty
/// cache: its first 32 bytes, where they are a `VkPipelineCacheHeaderVersionOne`, whose size field
/// says 32 or more and whose version field says one (both least significant byte first, whatever
/// the host's byte order). None otherwise: a driver may cache nothing, and lavapipe (Mesa 26.2.4)
/// gives 20 bytes for an empty cache, shorter than a header. A device whose data begins with no
/// header keeps no part; its cache lives with the device.
pub(crate) fn usable_header(data: &[u8]) -> Option<[u8; 32]> {
    let header = data.first_chunk::<32>()?;
    let field = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| header[at + i]));
    (field(0) >= 32 && field(4) == 1).then_some(*header)
}

/// The name of the part numbered `id` of a device whose driver writes the pipeline cache header
/// `header`: the whole header in hex, opaque bytes, and the number.
pub(crate) fn part_name(header: &[u8; 32], id: u64) -> String {
    format!("{PARTS}-{}-{id:016x}", hex(header))
}

/// The name of the file that lists the parts of a device of `header` by last use.
pub(crate) fn recent_name(header: &[u8; 32]) -> String {
    format!("{RECENT}-{}", hex(header))
}

/// The number of a part made now: the host's time in nanoseconds, past any this process gave
/// before, so a later part has a larger one and two devices' differ.
pub(crate) fn new_id() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    let now = now.map_or(0, |since| since.as_nanos() as u64);
    let past = |last: u64| now.max(last + 1);
    let last = LAST.try_update(SeqCst, SeqCst, |last| Some(past(last)));
    past(last.unwrap_or_else(|last| last))
}

/// Removes from `dir` the files of the devices past the [`DEVICES_KEPT`] whose parts were written
/// last, the device of `own` counted among the kept whether or not it has any yet; an earlier
/// version's files of a whole cache; and each temporary file ([`write_whole`]) of a part or a list
/// older than [`STALE_TEMP`], which a write cut short before its rename left. A younger temporary
/// file, and anything not named as one of these, stays.
pub(crate) fn prune_parts(dir: &Path, own: &[u8; 32]) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let is_hex = |text: &str, len| text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit());
    let mut devices: BTreeMap<String, (SystemTime, Vec<PathBuf>)> = BTreeMap::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some((kind, rest)) = name.to_str().and_then(|name| name.split_once('-')) else {
            continue;
        };
        let (rest, temp) = match rest.split_once('.') {
            Some((rest, temp)) => (rest, Some(temp)),
            None => (rest, None),
        };
        let (header, id) = match rest.split_once('-') {
            Some((header, id)) => (header, Some(id)),
            None => (rest, None),
        };
        let named = is_hex(header, 64)
            && match id {
                Some(id) => kind == PARTS && is_hex(id, 16),
                None => kind == PARTS || kind == RECENT,
            };
        let Some(time) = (entry.metadata().and_then(|meta| meta.modified()).ok()).filter(|_| named)
        else {
            continue;
        };
        match temp {
            Some(temp) if !is_stale_temp(temp, time) => {}
            None if kind == RECENT || id.is_some() => {
                let device = devices
                    .entry(header.to_owned())
                    .or_insert_with(|| (time, Vec::new()));
                device.0 = device.0.max(time);
                device.1.push(entry.path());
            }
            _ => {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    devices.remove(&hex(own));
    let mut others: Vec<_> = devices.into_values().collect();
    others.sort_unstable_by_key(|(time, _)| std::cmp::Reverse(*time));
    for (_, files) in others.into_iter().skip(DEVICES_KEPT - 1) {
        for file in files {
            let _ = fs::remove_file(file);
        }
    }
}

/// Whether a file named as another, a dot and then `rest`, last written at `written`, is a
/// temporary file of [`write_whole`]'s older than [`STALE_TEMP`].
pub(crate) fn is_stale_temp(rest: &str, written: SystemTime) -> bool {
    rest.ends_with(".tmp")
        && (SystemTime::now().duration_since(written)).is_ok_and(|age| age > STALE_TEMP)
}

/// [`write_through`] a temporary file beside `path`.
pub(crate) fn write_whole(path: &Path, parts: &[&[u8]]) -> io::Result<()> {
    write_through(path.parent().unwrap_or(Path::new("")), path, parts, None)
}

/// As [`write_whole`], with `modified` as the file's modification time from the moment it has its
/// name.
pub(crate) fn write_whole_as_of(
    path: &Path,
    parts: &[&[u8]],
    modified: SystemTime,
) -> io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new(""));
    write_through(dir, path, parts, Some(modified))
}

/// Writes `parts`, one after another, to `path` through a temporary file in `dir`, named for
/// `path`, this process and this write, given the modification time `modified` where there is
/// one, then renamed over it.
fn write_through(
    dir: &Path,
    path: &Path,
    parts: &[&[u8]],
    modified: Option<SystemTime>,
) -> io::Result<()> {
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let mut temp = path.file_name().unwrap_or_default().to_owned();
    temp.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        WRITES.fetch_add(1, Relaxed)
    ));
    let temp = dir.join(temp);
    let written = File::create(&temp).and_then(|mut file| {
        #[cfg(test)]
        MADE_IN.with_borrow_mut(|made| made.push(dir.to_owned()));
        parts.iter().try_for_each(|part| file.write_all(part))?;
        modified.map_or(Ok(()), |time| file.set_modified(time))
    });
    match written.and_then(|()| fs::rename(&temp, path)) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = fs::remove_file(&temp);
            Err(error)
        }
    }
}

/// A hash of `bytes`, eight at a time in four lanes, each step a bijection of its lane, so any one
/// changed word changes it: the state's and the parts' check that they were written whole, fast
/// enough to check 32 MiB in a few milliseconds. Not a defence against a writer that means
/// harm.
pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let step = |lane: u64, word: u64| (lane ^ word).wrapping_mul(K).rotate_left(29);
    let mut lanes = [K, K ^ 1, K ^ 2, K ^ 3];
    let (chunks, tail) = bytes.as_chunks::<32>();
    for chunk in chunks {
        for (lane, word) in lanes.iter_mut().zip(chunk.as_chunks::<8>().0) {
            *lane = step(*lane, u64::from_le_bytes(*word));
        }
    }
    let hash = lanes.into_iter().fold(bytes.len() as u64, step);
    tail.iter()
        .fold(hash, |hash, &byte| step(hash, u64::from(byte)))
}

/// The data of a stage entry's file, after its magic, its length and its checksum, where all three check.
pub(crate) fn unframe(file: &[u8]) -> Option<&[u8]> {
    let (magic, rest) = file.split_first_chunk::<8>()?;
    let (len, rest) = rest.split_first_chunk::<8>()?;
    let (sum, data) = rest.split_first_chunk::<8>()?;
    (magic == MAGIC
        && u64::from_le_bytes(*len) == data.len() as u64
        && u64::from_le_bytes(*sum) == checksum(data))
    .then_some(data)
}

/// The bytes before `data` in a stage entry's file: the magic, its length and its checksum.
pub(crate) fn frame(data: &[u8]) -> [u8; 24] {
    let mut head = [0; 24];
    head[..8].copy_from_slice(MAGIC);
    head[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
    head[16..].copy_from_slice(&checksum(data).to_le_bytes());
    head
}

/// The length of a part's file before its keys ([`part_head`]).
const PART_HEAD: usize = 40;

/// The first bytes of a part's file: its magic, the count and the checksum of its keys, and the
/// length and the checksum of its data. The keys and then the data follow.
pub(crate) fn part_head(keys: &[u8], data: &[u8]) -> [u8; PART_HEAD] {
    let mut head = [0; PART_HEAD];
    head[..8].copy_from_slice(PART_MAGIC);
    let fields = [
        keys.len() as u64 / 8,
        checksum(keys),
        data.len() as u64,
        checksum(data),
    ];
    for (at, field) in head[8..].as_chunks_mut::<8>().0.iter_mut().zip(fields) {
        *at = field.to_le_bytes();
    }
    head
}

/// The count of the keys, their checksum, and the data's length and checksum `head` states, where
/// it is a part's.
fn head_fields(head: &[u8; PART_HEAD]) -> Option<[u64; 4]> {
    let (magic, fields) = head.split_first_chunk::<8>()?;
    let fields = fields.as_chunks::<8>().0;
    (magic == PART_MAGIC).then(|| [0, 1, 2, 3].map(|at| u64::from_le_bytes(fields[at])))
}

/// The keys of the part in the file at `path` and the length of its data, read with no more of the
/// data than its first 32 bytes, where the file is as long as its head says, its keys check and its
/// data begins with `header`.
pub(crate) fn read_keys(path: &Path, header: &[u8; 32]) -> Option<(Vec<u64>, u64)> {
    let mut file = open_to_read(path).ok()?;
    let held = file.metadata().ok()?.len();
    let mut head = [0; PART_HEAD];
    file.read_exact(&mut head).ok()?;
    let [count, sum, len, _] = head_fields(&head)?;
    let bytes = count.checked_mul(8)?;
    let whole = (PART_HEAD as u64).checked_add(bytes)?.checked_add(len)?;
    if held != whole {
        return None;
    }
    let mut keys = vec![0; usize::try_from(bytes).ok()?];
    file.read_exact(&mut keys).ok()?;
    let mut first = [0; 32];
    file.read_exact(&mut first).ok()?;
    let read = || {
        keys.as_chunks::<8>()
            .0
            .iter()
            .map(|key| u64::from_le_bytes(*key))
    };
    (checksum(&keys) == sum && first == *header).then(|| (read().collect(), len))
}

/// The data of a part, in its file's bytes `file`, where its length and checksum check.
pub(crate) fn part_data(file: &[u8]) -> Option<&[u8]> {
    let (head, rest) = file.split_first_chunk::<PART_HEAD>()?;
    let [count, _, len, sum] = head_fields(head)?;
    let data = rest.get(usize::try_from(count).ok()?.checked_mul(8)?..)?;
    (data.len() as u64 == len && checksum(data) == sum).then_some(data)
}

/// The bytes of the list of `parts`, by last use, the latest first: a line of how many of the first
/// the last device to write it made a pipeline through, then a line of each one's number.
pub(crate) fn recent_text(used: usize, parts: impl Iterator<Item = u64>) -> String {
    let mut text = format!("{used}\n");
    parts.for_each(|id| text.push_str(&format!("{id:016x}\n")));
    text
}

/// What [`recent_text`] made `text` of; nothing of a text it did not make.
pub(crate) fn recent_parts(text: &str) -> Option<(usize, Vec<u64>)> {
    let mut lines = text.lines();
    let used = lines.next()?.parse().ok()?;
    let ids = lines.map(|line| u64::from_str_radix(line, 16).ok());
    Some((used, ids.collect::<Option<_>>()?))
}

/// What a pipeline is made of, as the parts of the cache list it: a hash of its modules' words and
/// of every state its create names. Two pipelines of one key would at worst be compiled once more
/// than they need be; a key never decides what a create makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    hash: u64,
    /// Whether a miss the driver answers says nothing: of a library that takes no shader stage, for
    /// which ANV answers one each time.
    silent: bool,
}

impl Key {
    /// Of `words`: a module's, or states.
    pub(crate) fn of(words: &[u32]) -> Key {
        let (pairs, last) = words.as_chunks::<2>();
        let key = (pairs.iter()).fold(Key::from(words.len() as u64), |key, &[low, high]| {
            key.and(u64::from(high) << 32 | u64::from(low))
        });
        last.iter().fold(key, |key, &word| key.and(u64::from(word)))
    }

    /// Of this and `value`.
    pub(crate) fn and(self, value: u64) -> Key {
        let hash = (self.hash ^ value)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29);
        Key { hash, ..self }
    }

    /// Of this and what `other` is of.
    pub(crate) fn with(self, other: Key) -> Key {
        self.and(other.hash)
    }

    /// This, of a library that takes no shader stage where `silent`.
    pub(crate) fn silent(self, silent: bool) -> Key {
        Key { silent, ..self }
    }
}

impl From<u64> for Key {
    fn from(hash: u64) -> Key {
        Key {
            hash,
            silent: false,
        }
    }
}

/// What a render content's record holds: the `FunctionCompileKey` digest of each of its
/// functions' lowerings, `None` for a stage the descriptor gives compiled, or has not; and, on a
/// device without the attachment feedback loop, of its fragment function's lowering for the no
/// inputs form, where the content's reads an input attachment (`crate::render`'s `RenderCompiled::bare`), else
/// `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lowerings {
    pub(crate) vertex: Option<Hash256>,
    pub(crate) fragment: Option<Hash256>,
    pub(crate) bare: Option<Hash256>,
}

/// The record of the render content of descriptor key digest `content` (the module's doc):
/// [`RECORD`], the translator's semantics and artifact format versions, `content`, each stage's
/// tag (1 for a lowering, 0 for none) and digest (zeros for none), and the [`checksum`] of all of
/// them, [`RECORD_LEN`] bytes.
pub(crate) fn record_bytes(content: &Hash256, lowerings: &Lowerings) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECORD_LEN);
    bytes.extend_from_slice(RECORD);
    bytes.extend_from_slice(&SEMANTICS_VERSION.to_le_bytes());
    bytes.extend_from_slice(&ARTIFACT_FORMAT_VERSION.to_le_bytes());
    bytes.extend_from_slice(content);
    for stage in [lowerings.vertex, lowerings.fragment, lowerings.bare] {
        bytes.push(u8::from(stage.is_some()));
        bytes.extend_from_slice(&stage.unwrap_or_default());
    }
    let sum = checksum(&bytes);
    bytes.extend_from_slice(&sum.to_le_bytes());
    bytes
}

/// The lowerings `bytes` record for the render content of descriptor key digest `content`, where
/// they are the record [`record_bytes`] writes for it under this build's versions; none for
/// another content's record, another layout or version, or bytes cut short or changed.
pub(crate) fn read_record(bytes: &[u8], content: &Hash256) -> Option<Lowerings> {
    let (body, sum) = bytes.split_last_chunk::<8>()?;
    let (magic, rest) = body.split_first_chunk::<8>()?;
    let (semantics, rest) = rest.split_first_chunk::<4>()?;
    let (format, rest) = rest.split_first_chunk::<4>()?;
    let (key, rest) = rest.split_first_chunk::<32>()?;
    let (vertex, rest) = recorded_stage(rest)?;
    let (fragment, rest) = recorded_stage(rest)?;
    let (bare, rest) = recorded_stage(rest)?;
    (rest.is_empty()
        && magic == RECORD
        && u32::from_le_bytes(*semantics) == SEMANTICS_VERSION
        && u32::from_le_bytes(*format) == ARTIFACT_FORMAT_VERSION
        && key == content
        && u64::from_le_bytes(*sum) == checksum(body))
    .then_some(Lowerings {
        vertex,
        fragment,
        bare,
    })
}

/// A stage of a record, its tag and digest, and the bytes after it; none for another tag, or a
/// digest that is not zeros beside tag 0.
fn recorded_stage(bytes: &[u8]) -> Option<(Option<Hash256>, &[u8])> {
    let (&tag, rest) = bytes.split_first()?;
    let (digest, rest) = rest.split_first_chunk::<32>()?;
    let stage = match tag {
        1 => Some(*digest),
        0 if *digest == [0; 32] => None,
        _ => return None,
    };
    Some((stage, rest))
}

/// The observed render-pass forms marker for a render content of descriptor key digest `digest`:
/// [`FORMS`], the translator's semantics version, `digest`, the non-zero bitmask
/// (`FORM_OWN` / `FORM_BARE`), and the [`checksum`] of all preceding bytes.
pub(crate) fn form_bytes(digest: &Hash256, mask: u8) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FORM_LEN);
    bytes.extend_from_slice(FORMS);
    bytes.extend_from_slice(&SEMANTICS_VERSION.to_le_bytes());
    bytes.extend_from_slice(digest);
    bytes.push(mask & FORM_ALL);
    let sum = checksum(&bytes);
    bytes.extend_from_slice(&sum.to_le_bytes());
    bytes
}

/// The content digest and observed render-pass forms bitmask `bytes` record, or `None` if
/// malformed, for another semantics version, empty, or containing unknown bits.
fn read_forms_any(bytes: &[u8]) -> Option<(Hash256, u8)> {
    let (body, sum) = bytes.split_last_chunk::<8>()?;
    let (magic, rest) = body.split_first_chunk::<8>()?;
    let (semantics, rest) = rest.split_first_chunk::<4>()?;
    let (key, rest) = rest.split_first_chunk::<32>()?;
    let (&mask, rest) = rest.split_first()?;
    (rest.is_empty()
        && magic == FORMS
        && u32::from_le_bytes(*semantics) == SEMANTICS_VERSION
        && mask != 0
        && (mask & !FORM_ALL) == 0
        && u64::from_le_bytes(*sum) == checksum(body))
    .then_some((*key, mask))
}

/// The observed render-pass forms bitmask `bytes` record for `digest`, or `None` if malformed,
/// for another digest or version, empty, or containing unknown bits.
pub(crate) fn read_forms(bytes: &[u8], digest: &Hash256) -> Option<u8> {
    let (key, mask) = read_forms_any(bytes)?;
    (key == *digest).then_some(mask)
}

/// A device's caches: the lowerings in the store, and the `VkPipelineCache` every `VkPipeline`
/// is made through, in parts.
pub(crate) struct Caches {
    store: Option<Arc<Store>>,
    /// The cache directory, where there is one.
    dir: Option<PathBuf>,
    /// The pipeline cache header the device's driver writes ([`usable_header`]), set before the
    /// cache thread makes the cache; unset where the driver writes none.
    header: OnceLock<[u8; 32]>,
    pipelines: Mutex<Pipelines>,
    /// Signalled once the cache thread made the cache.
    made: Condvar,
    /// Held shared by each creation from before it takes a cache until it ends, and exclusive by
    /// the cache thread's look around its reads of the cache's size and data, which it takes by a
    /// try (the module's doc). Taken before [`Caches::pipelines`].
    creations: RwLock<()>,
    /// Creations through the cache that have not ended, those waiting for [`Caches::creations`]
    /// among them.
    creating: AtomicUsize,
    /// When the last creation ended, in nanoseconds of [`host_time`]; before the first, when the
    /// caches were made.
    created: AtomicU64,
    /// Set by a creation's end, cleared by the cache thread's look at the cache.
    grown: AtomicBool,
    /// The time of the creation calls the cache did not answer since the cache thread last wrote
    /// the open part, in nanoseconds: what a late write would keep.
    unwritten: AtomicU64,
    /// [`PART_BYTES`], lower in a test.
    part_bytes: AtomicU64,
    /// [`PIPELINE_CACHE_BOUND`], lower in a test.
    bound: AtomicU64,
    /// The lowerings, refusals and records waiting for the cache thread to write them.
    pending: Mutex<Pending>,
    /// Set where the device's end ran out of time for writes ([`Caches::give_up`]).
    given_up: AtomicBool,
    /// The stage entries makes used, for the cache thread to mark (`crate::stage`).
    pub(crate) stages_used: stage::Used,
    /// Whether the cache thread's writes wait, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    writes_stalled: AtomicBool,
    /// Whether the cache thread has seeded the cache from the parts the directory held.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    seeded: AtomicBool,
    /// The cache thread's looks at the cache.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    looks: AtomicUsize,
    /// The parts' writes.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    writes: AtomicUsize,
    /// Where the seed waits before it makes the part it takes up again the open one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) seed_hold: Hold,
    /// How long the seed waits at its start, before it makes the empty cache and sets
    /// `Gauge::PipelineCacheBytes`, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    seed_delay: Duration,
    /// Where a look waits before it tries [`Caches::creations`].
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) look_hold: Hold,
    /// Where a look waits once it holds [`Caches::creations`] exclusive, before its reads.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) alone_hold: Hold,
    /// Creations holding [`Caches::creations`] shared.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    sharing: AtomicUsize,
    /// Whether a look holds [`Caches::creations`] exclusive.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    alone: AtomicBool,
    /// Creations that held [`Caches::creations`] shared while a look held it exclusive, counted at
    /// the start or the end of either.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    overlaps: AtomicUsize,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
thread_local! {
    /// Whether the caches made next on this thread hold their seed before it takes a part up
    /// again, for a test.
    static HOLD_NEXT_SEED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The bounds ([`Caches::set_bounds`]) of the caches made next on this thread, for a test.
    static NEXT_BOUNDS: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
    /// How long the seed of the caches made next on this thread waits at its start, for a test.
    static DELAY_NEXT_SEED: std::cell::Cell<Duration> = const { std::cell::Cell::new(Duration::ZERO) };
}

/// A point the cache thread waits at while a test holds it.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Default)]
pub(crate) struct Hold {
    held: AtomicBool,
    waiting: AtomicBool,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl Hold {
    /// A point held from the start where `held`.
    fn new(held: bool) -> Hold {
        Hold {
            held: AtomicBool::new(held),
            waiting: AtomicBool::new(false),
        }
    }

    /// Makes the cache thread wait at the point when it next comes to it, until [`Hold::release`].
    pub(crate) fn hold(&self) {
        self.held.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether the cache thread is waiting at the point.
    pub(crate) fn waiting(&self) -> bool {
        self.waiting.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Lets the cache thread go on.
    pub(crate) fn release(&self) {
        self.held.store(false, std::sync::atomic::Ordering::Release);
    }

    /// On the cache thread, at the point: waits while it is held.
    pub(crate) fn pass(&self) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if !self.held.load(Acquire) {
            return;
        }
        self.waiting.store(true, Release);
        while self.held.load(Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.waiting.store(false, Release);
    }
}

/// The device's pipeline cache: the open part, which a pipeline no part lists is made through, and
/// the full ones.
struct Pipelines {
    /// Whether the cache thread made the open part, or found the driver makes none.
    made: bool,
    /// Whether the cache thread is taking up the parts in the cache directory, creations going
    /// through the empty open one meanwhile, unlisted.
    seeding: bool,
    /// The open part; none where the driver made none.
    current: Option<Arc<PipelineCache>>,
    /// The open part's number.
    id: u64,
    /// The open part's file as this device last read or wrote it; none where it has not.
    kept: Option<Stamp>,
    /// The keys of the pipelines made through the open part, once each.
    keys: Vec<u64>,
    /// The size of the open part's data when it was last written, or its write skipped past the
    /// bound, or when it was made: what the next write must grow past. 0 where its keys alone are to
    /// be written.
    written: u64,
    /// The size of an empty cache's data.
    empty: u64,
    /// The full parts, the latest used first as the cache directory's list had them.
    parts: Vec<Arc<Part>>,
    /// The part each key is listed in.
    slots: HashMap<u64, Slot>,
    /// The list of the parts as this device last read or wrote it ([`recent_text`]).
    recent: String,
    /// The caches the open part taken up again replaced, or of a part removed, each destroyed once
    /// no creation holds it.
    retired: Vec<Arc<PipelineCache>>,
}

/// A file's length and last write.
type Stamp = (u64, SystemTime);

fn stamp(path: &Path) -> Option<Stamp> {
    let meta = fs::metadata(path).ok()?;
    Some((meta.len(), meta.modified().ok()?))
}

/// Where a key is listed.
enum Slot {
    Open,
    Full(Arc<Part>),
}

/// A full part of the pipeline cache: read into a `VkPipelineCache` by the first creation that needs
/// it, or by the cache thread as the device starts, and never written again.
struct Part {
    id: u64,
    /// The bytes of its data.
    len: u64,
    /// Its file; none where the device keeps none.
    file: Option<PathBuf>,
    /// Its cache once read, none of one the file did not give.
    cache: OnceLock<Option<Arc<PipelineCache>>>,
    /// Whether this device made a pipeline through it.
    used: AtomicBool,
}

impl Part {
    /// Its cache, read now where it is not yet, a thread that asks meanwhile waiting for it; none
    /// where its file is gone, or does not hold what its head says, and then it is removed.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches, whose driver writes the pipeline cache header
    /// `header`.
    unsafe fn cache(
        &self,
        device: &ash::Device,
        header: Option<&[u8; 32]>,
    ) -> Option<Arc<PipelineCache>> {
        let read = || {
            let path = self.file.as_ref()?;
            // SAFETY: the caller's contract.
            let cache = unsafe { read_part(device, path, header?) }?;
            Some(Arc::new(PipelineCache(cache)))
        };
        self.cache.get_or_init(read).clone()
    }
}

/// The part in the file at `path` as a cache of `device`'s, where its data checks, begins with
/// `header` and the driver takes it; a file whose data does not is removed.
///
/// # Safety
///
/// `device`'s driver writes the pipeline cache header `header`.
unsafe fn read_part(
    device: &ash::Device,
    path: &Path,
    header: &[u8; 32],
) -> Option<vk::PipelineCache> {
    let file = read_whole(path, None).ok().flatten()?;
    let data = part_data(&file).filter(|data| data.starts_with(header));
    // SAFETY: the data is what `vkGetPipelineCacheData` gave for a device of this header, whole, as
    // its length and checksum show.
    let cache = data.and_then(|data| unsafe { make_cache(device, data) });
    if cache.is_none() {
        let _ = fs::remove_file(path);
    }
    cache
}

impl Pipelines {
    /// The open part for a creation of `key`, which it lists from then on; while the cache thread
    /// takes up the parts, the empty one, which lists nothing: what it compiles is not in this
    /// run's parts.
    fn open(&mut self, key: Option<u64>, counters: &Counters) -> Option<Arc<PipelineCache>> {
        if self.seeding {
            counters.count(Metric::CreationsBeforeSeed);
        } else if let Some(key) = key {
            self.list(key);
        }
        self.current.clone()
    }

    /// Lists `key` in the open part, in place of a full one that listed it.
    fn list(&mut self, key: u64) {
        if !matches!(self.slots.insert(key, Slot::Open), Some(Slot::Open)) {
            self.keys.push(key);
        }
    }

    /// The bytes of data of the parts in memory, `open` of them the open one's.
    fn held(&self, open: u64) -> u64 {
        let read = |part: &&Arc<Part>| part.cache.get().is_some_and(Option::is_some);
        open + self
            .parts
            .iter()
            .filter(read)
            .map(|part| part.len)
            .sum::<u64>()
    }

    /// The open part's file in `home`: its own, or, where another device wrote or removed that
    /// since this one read or wrote it, a new one, so neither loses what the other made.
    fn file(&mut self, home: Home<'_>) -> PathBuf {
        let path = part_path(home, self.id);
        if stamp(&path) == self.kept {
            return path;
        }
        (self.id, self.kept) = (new_id(), None);
        part_path(home, self.id)
    }

    /// Makes the open part a full one of `size` bytes, in `file` where it is written, and `fresh`,
    /// an empty cache, the open one.
    fn fill(&mut self, file: Option<PathBuf>, size: u64, fresh: vk::PipelineCache) {
        let full = self.current.replace(Arc::new(PipelineCache(fresh)));
        let part = Arc::new(Part {
            id: self.id,
            len: size,
            file,
            cache: OnceLock::from(full),
            used: AtomicBool::new(true),
        });
        for key in self.keys.drain(..) {
            self.slots.insert(key, Slot::Full(Arc::clone(&part)));
        }
        self.parts.insert(0, part);
        (self.id, self.kept, self.written) = (new_id(), None, self.empty);
    }

    /// Puts the parts this device used before the others, each kind in its order.
    fn sort(&mut self) {
        (self.parts).sort_by_key(|part| !part.used.load(Relaxed));
    }

    /// Takes the parts used longest ago out until the rest are at most [`PARTS_KEPT`] and come to
    /// at most `bytes` bytes of data: how many, and their files, for the caller to remove. A cache
    /// one held retires.
    fn evict(&mut self, bytes: u64) -> (usize, Vec<PathBuf>) {
        self.sort();
        let mut total: u64 = self.parts.iter().map(|part| part.len).sum();
        let mut gone = Vec::new();
        while self.parts.len() > PARTS_KEPT || total > bytes {
            let Some(part) = self.parts.pop() else {
                break;
            };
            total -= part.len;
            gone.push(part);
        }
        if !gone.is_empty() {
            self.slots.retain(|_, slot| match slot {
                Slot::Open => true,
                Slot::Full(part) => !gone.iter().any(|gone| Arc::ptr_eq(gone, part)),
            });
        }
        (self.retired).extend(
            gone.iter()
                .filter_map(|part| part.cache.get().cloned().flatten()),
        );
        let files = gone.iter().filter_map(|part| part.file.clone()).collect();
        (gone.len(), files)
    }
}

/// The cache directory and the pipeline cache header of the device whose parts it holds.
type Home<'a> = (&'a Path, &'a [u8; 32]);

/// The file of the part numbered `id` of the device of `home`.
fn part_path((dir, header): Home<'_>, id: u64) -> PathBuf {
    dir.join(part_name(header, id))
}

/// A write of a part.
struct PartWrite {
    id: u64,
    path: PathBuf,
    keys: Vec<u64>,
    data: Vec<u8>,
    /// The cache's size as the look read it.
    size: u64,
}

/// What a look leaves to do once creations go on.
#[derive(Default)]
struct Looked {
    write: Option<PartWrite>,
    /// Whether the open part was full, and a new one took its place.
    filled: bool,
    /// The files of the parts it took out.
    gone: Vec<PathBuf>,
}

/// A `VkPipelineCache` of the device's, held by each creation through it.
pub(crate) struct PipelineCache(vk::PipelineCache);

/// Hands the bytes of a lowered function of key digest `key` to the cache thread, which writes them
/// to the store, off every guest thread. Where it would take the lowerings waiting for it past
/// [`PENDING_BYTES`], it is dropped and counted (`Metrics::cache_writes_dropped`), never waited
/// for: a lowering is only a cache, and a later state lowers it again. One larger than the bound by
/// itself is queued where none waits.
pub(crate) fn keep_translation(core: &Core, key: &[u8], bytes: Vec<u8>) {
    keep(core, Caches::translation_file(key), bytes);
}

/// Hands the record of the render content of descriptor key digest `content` and form `extended`
/// ([`Caches::record_file`]), the keys of its functions' lowerings, to the cache thread, as
/// [`keep_translation`] does a lowering.
pub(crate) fn keep_record(
    core: &Core,
    (content, extended): (&Hash256, bool),
    lowerings: &Lowerings,
) {
    keep(
        core,
        Caches::record_file(content, extended),
        record_bytes(content, lowerings),
    );
}

/// Hands the observed render-pass forms bitmask (`FORM_OWN` / `FORM_BARE`) for a render content
/// of descriptor key digest `digest` to the cache thread to persist under `renders/`.
pub(crate) fn keep_forms(core: &Core, digest: &Hash256, mask: u8) {
    let mask = mask & FORM_ALL;
    if mask == 0 {
        return;
    }
    keep(core, Caches::form_file(digest), form_bytes(digest, mask));
}

/// Hands `bytes` to the cache thread, to write as `file` in the store ([`keep_translation`]).
fn keep(core: &Core, file: String, bytes: Vec<u8>) {
    let Some(store) = &core.caches.store else {
        return;
    };
    store.ahead.uses(&file);
    match core.caches.queue(file, bytes) {
        true => core.cache_thread.poke(),
        false => core.counters.count(Metric::CacheWritesDropped),
    }
}

/// Hands the translator's refusal of the lowering of key digest `key`, and `why`, to the cache
/// thread, as [`keep_translation`] does a lowering.
pub(crate) fn keep_refusal(core: &Core, key: &[u8], why: VariantRefusal) {
    keep_translation(core, key, refusal_marker(why).to_vec());
}

/// The marker [`REFUSALS`] keeps for `why`; [`REFUSED`] for a structure it holds none of.
pub(crate) fn refusal_marker(why: VariantRefusal) -> &'static [u8] {
    let kept = REFUSALS.iter().find(|&&(refusal, _)| refusal == why);
    kept.map_or(REFUSED, |&(_, marker)| marker)
}

/// Hands the translator's answer that a kernel observes its threadgroup partition to the cache
/// thread, under the key digest `key` of its partial-threadgroups variant, as [`keep_translation`]
/// does a lowering.
pub(crate) fn keep_observer(core: &Core, key: &[u8]) {
    keep_translation(core, key, OBSERVES.to_vec());
}

/// What a translation's file holds ([`Caches::translation`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kept<T> {
    /// A lowering.
    Lowered(T),
    /// The translator refused the variant ([`REFUSALS`]).
    Refused(VariantRefusal),
    /// The kernel observes its threadgroup partition ([`OBSERVES`]).
    Observes,
}

/// What the cache thread does next in the cache directory ([`Caches::next_change`]).
pub(crate) enum Change {
    /// Move or remove a file a lookup left ([`Store::tidy`]).
    Tidy,
    /// Write a lowering, refusal or record under its file name.
    Write(String, Vec<u8>),
    /// Mark the stage entry of a key used now ([`stage::mark_used`]).
    Used([u8; 32]),
}

/// The files waiting for the cache thread to write them, in order: at most `bound` bytes of them,
/// or one file larger than that alone.
pub(crate) struct Pending {
    files: VecDeque<(String, Vec<u8>)>,
    bytes: u64,
    bound: u64,
}

impl Pending {
    /// An empty queue of at most `bound` bytes, or of one file larger than that.
    pub(crate) fn new(bound: u64) -> Pending {
        Pending {
            files: VecDeque::new(),
            bytes: 0,
            bound,
        }
    }

    /// Queues `bytes` under `file`; false, queuing nothing, where they would take a queue that
    /// holds a file past its bound. An empty queue takes a file of any size, so a file larger than
    /// the bound is kept, alone: what it holds is bytes already in memory, made before the push.
    pub(crate) fn push(&mut self, file: String, bytes: Vec<u8>) -> bool {
        let len = bytes.len() as u64;
        if !self.files.is_empty() && self.bytes.saturating_add(len) > self.bound {
            return false;
        }
        self.bytes += len;
        self.files.push_back((file, bytes));
        true
    }

    /// The first file queued, taken off the queue.
    pub(crate) fn pop(&mut self) -> Option<(String, Vec<u8>)> {
        let (file, bytes) = self.files.pop_front()?;
        self.bytes -= bytes.len() as u64;
        Some((file, bytes))
    }
}

/// A creation through the device's `VkPipelineCache`, from [`creation`] until it is dropped,
/// holding [`Caches::creations`] shared: let go after the cache. It borrows the core and lives on
/// its creating thread for that one create alone (`pipeline::made_through_cache`), so it never
/// outlives that thread's create, and the teardown's last write, which waits for it, waits for no
/// thread that drops the device's last handle.
pub(crate) struct Creation<'a> {
    core: &'a Core,
    cache: Option<Arc<PipelineCache>>,
    /// The key a full part lists, where the creation goes through that part; none once the part
    /// answered it, or the create failed, and none where a miss says nothing ([`Key::silent`]).
    unanswered: Option<u64>,
    /// The create call's time where the cache did not answer it, in nanoseconds.
    compiled: u64,
    _shared: RwLockReadGuard<'a, ()>,
}

impl Creation<'_> {
    /// The cache to make the pipeline through; null where the driver made none.
    pub(crate) fn handle(&self) -> vk::PipelineCache {
        self.cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |cache| cache.0)
    }

    /// Ends the creation, whose call compiled for `nanos` nanoseconds: none where the cache
    /// answered it or it made nothing. `missed` says that the driver answered that the cache did
    /// not hold the pipeline.
    pub(crate) fn end(mut self, nanos: u64, missed: bool) {
        self.compiled = nanos;
        self.unanswered = self.unanswered.filter(|_| missed);
    }
}

impl Drop for Creation<'_> {
    fn drop(&mut self) {
        let caches = &self.core.caches;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        caches.sharing.fetch_sub(1, SeqCst);
        caches.unwritten.fetch_add(self.compiled, Relaxed);
        // A full part lists a pipeline its driver no longer takes from it, and is not written again:
        // the open one lists it from here and is written, whatever its size, so the next device makes
        // the pipeline through that one and keeps it there.
        if let Some(key) = self.unanswered {
            let mut pipelines = lock(&caches.pipelines);
            pipelines.list(key);
            pipelines.written = 0;
        }
        caches.created.fetch_max(host_time(), Relaxed);
        caches.creating.fetch_sub(1, SeqCst);
        // The first creation since the cache thread's last look tells it to look again once
        // creation is quiet.
        if !caches.grown.swap(true, SeqCst) {
            self.core.cache_thread.poke();
        }
    }
}

/// A creation through the part of `core`'s pipeline cache that lists `key`, or through the open one,
/// which then lists it: one of no key goes through the open part unlisted. Where the cache thread
/// has not made the open part yet, which it does first when it starts, the calling thread waits for
/// it; where the cache thread's look holds [`Caches::creations`], for that look; and it reads a
/// full part no creation needed before.
pub(crate) fn creation(core: &Core, key: Option<Key>) -> Creation<'_> {
    let caches = &core.caches;
    caches.creating.fetch_add(1, SeqCst);
    let shared = caches.share(&core.counters);
    let mut pipelines = lock(&caches.pipelines);
    while !pipelines.made {
        pipelines = (caches.made.wait(pipelines)).unwrap_or_else(PoisonError::into_inner);
    }
    let silent = key.is_some_and(|key| key.silent);
    let key = key.map(|key| key.hash);
    let full = key.and_then(|key| match pipelines.slots.get(&key)? {
        Slot::Open => None,
        Slot::Full(part) => Some(Arc::clone(part)),
    });
    let mut cache = None;
    if let Some(part) = full {
        drop(pipelines);
        let start = part.cache.get().is_none().then(host_time);
        // SAFETY: the caches are the core's device's, whose driver writes the header.
        cache = unsafe { part.cache(&core.device, caches.header.get()) };
        if let Some(start) = start {
            (core.counters).pipeline_cache_part_read(host_time().saturating_sub(start));
        }
        part.used.store(cache.is_some(), Relaxed);
        pipelines = lock(&caches.pipelines);
    }
    let unanswered = key.filter(|_| cache.is_some() && !silent);
    if cache.is_none() {
        cache = pipelines.open(key, &core.counters);
    }
    drop(pipelines);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    caches.shared_by_a_creation();
    Creation {
        core,
        cache,
        unanswered,
        compiled: 0,
        _shared: shared,
    }
}

/// What `take`, a creation's wait, answers, its time counted
/// (`Metrics::pipeline_cache_lock_wait_nanos`).
pub(crate) fn waited<T>(counters: &Counters, take: impl FnOnce() -> T) -> T {
    let start = host_time();
    let guard = take();
    counters.pipeline_cache_lock_wait(host_time().saturating_sub(start));
    guard
}

/// A `VkPipelineCache` of `device` started from `data`, internally synchronized.
///
/// # Safety
///
/// `data` is empty, or what `vkGetPipelineCacheData` gave, whole.
unsafe fn make_cache(device: &ash::Device, data: &[u8]) -> Option<vk::PipelineCache> {
    let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
    // SAFETY: the caller's contract; data of another device or version is ignored by the driver,
    // and a refusal is answered by the caller.
    unsafe { device.create_pipeline_cache(&info, None) }.ok()
}

/// The size of `cache`'s data, `vkGetPipelineCacheData` with no buffer; 0 where the driver
/// fails it.
///
/// # Safety
///
/// The cache is `device`'s.
unsafe fn data_size(device: &ash::Device, cache: vk::PipelineCache) -> u64 {
    let mut size = 0;
    // SAFETY: the caller's contract; no buffer is given, so only the size is written.
    let result = unsafe {
        (device.fp_v1_0().get_pipeline_cache_data)(
            device.handle(),
            cache,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    match result {
        vk::Result::SUCCESS => size as u64,
        _ => 0,
    }
}

impl Caches {
    /// A device's caches, in `dir` where there is one, the lowerings at most `cap` bytes.
    pub(crate) fn new(dir: Option<&Path>, cap: u64, counters: &Counters) -> Caches {
        let bounds = (PART_BYTES, PIPELINE_CACHE_BOUND);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let bounds = NEXT_BOUNDS.with(std::cell::Cell::take).unwrap_or(bounds);
        Caches {
            store: dir
                .map(|dir| Store::open(dir.to_owned(), cap, counters.clone(), Versions::BUILT)),
            dir: dir.map(Path::to_owned),
            header: OnceLock::new(),
            pipelines: Mutex::new(Pipelines {
                made: false,
                seeding: false,
                current: None,
                id: new_id(),
                kept: None,
                keys: Vec::new(),
                written: 0,
                empty: 0,
                parts: Vec::new(),
                slots: HashMap::new(),
                recent: String::new(),
                retired: Vec::new(),
            }),
            made: Condvar::new(),
            creations: RwLock::new(()),
            creating: AtomicUsize::new(0),
            created: AtomicU64::new(host_time()),
            grown: AtomicBool::new(false),
            unwritten: AtomicU64::new(0),
            part_bytes: AtomicU64::new(bounds.0),
            bound: AtomicU64::new(bounds.1),
            pending: Mutex::new(Pending::new(PENDING_BYTES)),
            given_up: AtomicBool::new(false),
            stages_used: stage::Used::default(),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            writes_stalled: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            seeded: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            looks: AtomicUsize::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            writes: AtomicUsize::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            seed_hold: Hold::new(HOLD_NEXT_SEED.with(std::cell::Cell::take)),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            seed_delay: DELAY_NEXT_SEED.with(std::cell::Cell::take),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            look_hold: Hold::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            alone_hold: Hold::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            sharing: AtomicUsize::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            alone: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            overlaps: AtomicUsize::new(0),
        }
    }

    /// Makes the seed of the device made next on this thread wait before it takes a part up again,
    /// until its [`Caches::seed_hold`] is released, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_next_seed() {
        HOLD_NEXT_SEED.with(|hold| hold.set(true));
    }

    /// Gives the caches made next on this thread these bounds ([`Caches::set_bounds`]) from their
    /// seed on, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn bound_next(part: u64, all: u64) {
        NEXT_BOUNDS.with(|bounds| bounds.set(Some((part, all))));
    }

    /// Makes the seed of the device made next on this thread wait `by` at its start, before it
    /// makes the empty cache and sets `Gauge::PipelineCacheBytes`, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn delay_next_seed(by: Duration) {
        DELAY_NEXT_SEED.with(|delay| delay.set(by));
    }

    /// Creations that have not ended, those waiting for [`Caches::creations`] among them.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn creating(&self) -> usize {
        self.creating.load(SeqCst)
    }

    /// Creations that held [`Caches::creations`] shared while a look held it exclusive.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn overlaps(&self) -> usize {
        self.overlaps.load(SeqCst)
    }

    /// A creation's start, holding [`Caches::creations`] shared: an overlap where a look holds it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn shared_by_a_creation(&self) {
        self.sharing.fetch_add(1, SeqCst);
        if self.alone.load(SeqCst) {
            self.overlaps.fetch_add(1, SeqCst);
        }
    }

    /// A look's start or end holding [`Caches::creations`] exclusive (`alone` at its start): an
    /// overlap where a creation holds it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn held_alone(&self, alone: bool) {
        if alone {
            self.alone.store(true, SeqCst);
        }
        if self.sharing.load(SeqCst) > 0 {
            self.overlaps.fetch_add(1, SeqCst);
        }
        if !alone {
            self.alone.store(false, SeqCst);
        }
    }

    /// The open part's file, there or not, where the device has a cache directory and its driver
    /// writes a header, once the cache thread has seeded the cache.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn open_file(&self) -> Option<PathBuf> {
        let home = self.home().filter(|_| self.is_seeded())?;
        Some(part_path(home, lock(&self.pipelines).id))
    }

    /// The full parts: each one's bytes of data, and whether its cache is in memory.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn full_parts(&self) -> Vec<(u64, bool)> {
        let pipelines = lock(&self.pipelines);
        let read = |part: &Part| part.cache.get().is_some_and(Option::is_some);
        (pipelines.parts.iter())
            .map(|part| (part.len, read(part)))
            .collect()
    }

    /// Keeps the lowerings waiting to be written in their queue, or lets the cache thread take
    /// them, for a test: the cache thread takes none while they are stalled, so the queue holds
    /// every one handed over. A test that lets them go pokes the cache thread.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stall_writes(&self, stalled: bool) {
        (self.writes_stalled).store(stalled, std::sync::atomic::Ordering::Release);
    }

    /// Sets the bound of the lowerings waiting to be written, for a test; the bytes waiting.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_pending_bound(&self, bytes: u64) -> u64 {
        let mut pending = lock(&self.pending);
        pending.bound = bytes;
        pending.bytes
    }

    /// Sets the bytes at which the open part is full, and the bound of them all, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_bounds(&self, part: u64, all: u64) {
        self.part_bytes.store(part, Relaxed);
        self.bound.store(all, Relaxed);
    }

    /// Has the open part's file lack `compiled` nanoseconds of compile time, and creation quiet for all but
    /// `left` of a late write's wait, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_unwritten(&self, compiled: u64, left: Duration) {
        let ended = (host_time() + left.as_nanos() as u64).saturating_sub(LATE_NANOS);
        self.created.store(ended, Relaxed);
        self.unwritten.store(compiled, Relaxed);
    }

    /// Has the cache stand a byte past the size last written, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn grow_by_a_byte(&self) {
        lock(&self.pipelines).written -= 1;
    }

    /// The compile time the open part's file lacks, in nanoseconds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn unwritten(&self) -> u64 {
        self.unwritten.load(Relaxed)
    }

    /// The caches a seed replaced or a removed part held that the cache thread has not destroyed
    /// yet.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn retired(&self) -> usize {
        lock(&self.pipelines).retired.len()
    }

    /// Whether the cache thread has seeded the cache from the parts the directory held.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn is_seeded(&self) -> bool {
        self.seeded.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The open part's cache, held as a creation holds it, without counting as one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold(&self) -> Option<Arc<PipelineCache>> {
        lock(&self.pipelines).current.clone()
    }

    /// The open part's data as the driver gives it, for a test; none where it made no cache.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) unsafe fn data(&self, device: &ash::Device) -> Option<Vec<u8>> {
        let current = self.hold()?;
        // SAFETY: the caller's contract; the cache is internally synchronized.
        unsafe { device.get_pipeline_cache_data(current.0) }.ok()
    }

    /// The cache thread's looks at the cache, and the writes of parts by its looks and by the drop.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn looks_and_writes(&self) -> (usize, usize) {
        (
            self.looks.load(std::sync::atomic::Ordering::Acquire),
            self.writes.load(std::sync::atomic::Ordering::Acquire),
        )
    }

    /// The cache directory, where the device has one.
    pub(crate) fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The pipeline cache header the device's driver writes ([`usable_header`]), once the cache
    /// thread made the device's cache, which the calling thread waits for (microseconds, at the
    /// device's start); none where the driver writes none.
    pub(crate) fn header(&self) -> Option<[u8; 32]> {
        let mut pipelines = lock(&self.pipelines);
        while !pipelines.made {
            pipelines = (self.made.wait(pipelines)).unwrap_or_else(PoisonError::into_inner);
        }
        drop(pipelines);
        self.header.get().copied()
    }

    pub(crate) fn translation_file(key: &[u8]) -> String {
        format!("{TRANSLATIONS}/{}", hex(key))
    }

    /// The file, under a generation, of the record of the render content of descriptor key digest
    /// `content`: of a state's own content without the map of extended-range textures, or, where
    /// `extended`, with it (`Kinds::maps`).
    pub(crate) fn record_file(content: &Hash256, extended: bool) -> String {
        let form = if extended { "-extended" } else { "" };
        format!("{RENDERS}/{}{form}", hex(content))
    }

    /// Whether the device holds a writable on-disk store large enough to persist `-form` markers.
    pub(crate) fn can_store_forms(&self) -> bool {
        self.store
            .as_ref()
            .is_some_and(|store| store.writable && store.half >= FORM_LEN as u64)
    }

    /// The file, under a generation, holding observed render-pass forms for a render content of
    /// descriptor key digest `digest`.
    pub(crate) fn form_file(digest: &Hash256) -> String {
        format!("{RENDERS}/{}-form", hex(digest))
    }

    /// The observed render-pass forms bitmask for `digest`, or `0` if none is persisted.
    pub(crate) fn forms(&self, digest: &Hash256) -> u8 {
        let Some(store) = self.store.as_ref() else {
            return 0;
        };
        let file = Caches::form_file(digest);
        store
            .get(&file, |bytes| read_forms(bytes, digest))
            .unwrap_or(0)
    }

    /// The lowerings the record of the render content of descriptor key digest `content` and form
    /// `extended` ([`record_file`](Self::record_file)) names,
    /// where the store holds one that reads as its record ([`read_record`]); bytes that do not are
    /// removed, a miss.
    pub(crate) fn record(&self, content: &Hash256, extended: bool) -> Option<Lowerings> {
        let file = Caches::record_file(content, extended);
        (self.store.as_ref()?).get(&file, |bytes| read_record(bytes, content))
    }

    /// What the store holds of the lowering of key digest `key`, by one lookup of its file: a
    /// marker's answer ([`REFUSALS`], [`OBSERVES`]), or what `decode` makes of a lowering's bytes,
    /// where they decode.
    pub(crate) fn translation<T>(
        &self,
        key: &[u8],
        decode: impl FnOnce(&[u8]) -> Option<T>,
    ) -> Option<Kept<T>> {
        let file = Caches::translation_file(key);
        self.store.as_ref()?.get(&file, |bytes| {
            let refusal = REFUSALS.iter().find(|&&(_, marker)| marker == bytes);
            match refusal {
                Some(&(why, _)) => Some(Kept::Refused(why)),
                None if bytes == OBSERVES => Some(Kept::Observes),
                None => decode(bytes).map(Kept::Lowered),
            }
        })
    }

    /// On the cache thread, told to end and out of time: drops the writes waiting for it, each
    /// counted (`Metrics::cache_writes_dropped`), and has the pipeline cache's open part written no
    /// more.
    pub(crate) fn give_up(&self, counters: &Counters) {
        let mut pending = lock(&self.pending);
        while pending.pop().is_some() {
            counters.count(Metric::CacheWritesDropped);
        }
        self.given_up.store(true, SeqCst);
    }

    /// Queues `bytes` for the cache thread to write as `file`; false where the queue has no room
    /// ([`Pending::push`]).
    pub(crate) fn queue(&self, file: String, bytes: Vec<u8>) -> bool {
        lock(&self.pending).push(file, bytes)
    }

    /// What the cache thread does next in the cache directory: the files lookups left, then a stage
    /// entry to mark used, then a lowering, refusal or record. None while a test stalls the writes,
    /// which then stay in the queue.
    pub(crate) fn next_change(&self) -> Option<Change> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self
            .writes_stalled
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return None;
        }
        if self.store.as_ref()?.is_untidy() {
            return Some(Change::Tidy);
        }
        if let Some(key) = self.stages_used.next() {
            return Some(Change::Used(key));
        }
        let (file, bytes) = lock(&self.pending).pop()?;
        Some(Change::Write(file, bytes))
    }

    /// On the cache thread: makes `change`, then lists the names of a generation another store made
    /// young, where it found one.
    pub(crate) fn change(&self, change: Change, counters: &Counters) {
        let (Some(store), Some(dir)) = (&self.store, &self.dir) else {
            return;
        };
        match change {
            // It names no file of a generation.
            Change::Used(key) => return stage::mark_used(&dir.join(stage::STAGES), &key),
            Change::Tidy => {
                store.tidy();
            }
            Change::Write(file, mut bytes) => {
                let mut skip = false;
                if file.ends_with("-form") {
                    if let Some((digest, mask)) = read_forms_any(&bytes) {
                        if let Some((in_young, existing)) =
                            store.peek(&file, |b| read_forms(b, &digest))
                        {
                            let merged = existing | mask;
                            if in_young && merged == existing {
                                skip = true;
                            } else {
                                bytes = form_bytes(&digest, merged);
                            }
                        }
                    }
                }
                if !skip {
                    if store.put(&file, &bytes) {
                        lock(&store.left).remove(&file);
                        counters.count_by(Metric::CacheBytesWritten, bytes.len() as u64);
                    }
                    // So a removal keeps up with writes that never pause.
                    store.remove_some();
                }
            }
        }
        store.list();
    }

    /// For the tests: the store on the cache directory, where there is one.
    #[cfg(test)]
    pub(crate) fn store_for_test(&self) -> Option<&Arc<Store>> {
        self.store.as_ref()
    }

    /// On the cache thread, first: makes the open part empty, which creations waiting for a cache
    /// take at once, and reads the store's file names ([`Store::list`]); then takes up the parts
    /// the directory holds for the device ([`Caches::take_up`]), and the list of the files to read
    /// ahead ([`Store::begin_ahead`]). So no creation waits for a part it
    /// does not need: a creation meanwhile goes through the empty cache, and what it compiles there
    /// is not in this run's parts.
    ///
    /// The parts are named by the whole header in hex ([`part_name`]); before they are read, those
    /// of the devices past the [`DEVICES_KEPT`] written last are removed. A device whose cache data
    /// begins with no header ([`usable_header`]) reads none and writes none.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches.
    pub(crate) unsafe fn seed(&self, core: &Core) {
        let (device, counters) = (&core.device, &core.counters);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        std::thread::sleep(self.seed_delay);
        // SAFETY: no data.
        let empty = unsafe { make_cache(device, &[]) };
        // Read before any creation takes the cache: creations wait for `made`.
        let header = empty.and_then(|empty| {
            // SAFETY: the cache is the device's.
            let data = unsafe { device.get_pipeline_cache_data(empty) }.ok()?;
            usable_header(&data)
        });
        // SAFETY: the cache is the device's.
        let size = empty.map_or(0, |cache| unsafe { data_size(device, cache) });
        counters.set(Gauge::PipelineCacheBytes, size);
        if let Some(header) = header {
            let _ = self.header.set(header);
        }
        let mut pipelines = lock(&self.pipelines);
        pipelines.current = empty.map(|cache| Arc::new(PipelineCache(cache)));
        (pipelines.written, pipelines.empty) = (size, size);
        pipelines.made = true;
        pipelines.seeding = self.dir.is_some() && header.is_some();
        drop(pipelines);
        self.made.notify_all();
        if let Some(store) = &self.store {
            store.list();
        }
        if let (Some(dir), Some(header)) = (&self.dir, header) {
            // SAFETY: the caller's contract, and the header is the driver's.
            unsafe { self.take_up(core, dir, &header) };
        }
        if let Some(store) = &self.store {
            store.begin_ahead();
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.seeded
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// The seed's reads: the keys of each part in `dir` of the device's `header`, which creations
    /// find theirs in from then on, reading a full part when one first needs it; then the latest
    /// part that is not full, which becomes the open one; then the full parts the last device to
    /// end made pipelines through. A file that does not read as a part is removed, and so are the
    /// parts used longest ago where they are past the bounds ([`Pipelines::evict`]).
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches, and its driver writes `header`.
    unsafe fn take_up(&self, core: &Core, dir: &Path, header: &[u8; 32]) {
        let (device, counters) = (&core.device, &core.counters);
        prune_parts(dir, header);
        let mut found: Vec<_> = (fs::read_dir(dir).into_iter().flatten().flatten())
            .filter_map(|entry| {
                let name = entry.file_name();
                let (_, id) = name.to_str()?.rsplit_once('-')?;
                let id = u64::from_str_radix(id, 16).ok()?;
                let path = part_path((dir, header), id);
                (path == entry.path()).then_some(())?;
                let read = read_keys(&path, header);
                if read.is_none() {
                    let _ = fs::remove_file(&path);
                }
                let (keys, len) = read?;
                Some((id, path, keys, len))
            })
            .collect();
        found.sort_unstable_by_key(|&(id, ..)| id);
        let full = self.part_bytes.load(Relaxed);
        // A part that holds no pipeline is not full at any bound.
        let empty = lock(&self.pipelines).empty;
        let open = (found
            .iter()
            .rposition(|&(_, _, _, len)| len < full || len <= empty))
        .map(|at| found.remove(at));
        let recent = fs::read_to_string(dir.join(recent_name(header))).unwrap_or_default();
        let (used, order) = recent_parts(&recent).unwrap_or_default();
        let mut pipelines = lock(&self.pipelines);
        for (id, path, keys, len) in found {
            let part = Arc::new(Part {
                id,
                len,
                file: Some(path),
                cache: OnceLock::new(),
                used: AtomicBool::new(false),
            });
            // By number, so the latest part that lists a key is the one that answers it.
            for key in keys {
                (pipelines.slots).insert(key, Slot::Full(Arc::clone(&part)));
            }
            pipelines.parts.push(part);
        }
        // A part the list does not name is later than it.
        let place = |part: &Arc<Part>| {
            let at = order.iter().position(|&id| id == part.id);
            (at.map_or(0, |at| at + 1), std::cmp::Reverse(part.id))
        };
        pipelines.parts.sort_by_key(place);
        pipelines.recent = recent;
        let (_, gone) = pipelines.evict(self.bound.load(Relaxed).saturating_sub(full));
        let last: Vec<_> = (pipelines.parts.iter())
            .filter(|part| order.iter().take(used).any(|&id| id == part.id))
            .cloned()
            .collect();
        drop(pipelines);
        gone.iter().for_each(|file| {
            let _ = fs::remove_file(file);
        });
        if let Some((id, path, keys, _)) = open {
            let kept = stamp(&path);
            // SAFETY: the caller's contract.
            if let Some(cache) = unsafe { read_part(device, &path, header) } {
                // SAFETY: the cache is the device's, and this thread's alone.
                unsafe { self.take_seeded(device, cache, (id, kept, keys)) };
            }
        }
        // Where no part was taken up again, the empty cache stays the open one.
        lock(&self.pipelines).seeding = false;
        for part in last {
            if core.cache_thread.stopping() {
                break;
            }
            // SAFETY: the caller's contract.
            unsafe { part.cache(device, Some(header)) };
        }
        // SAFETY: the caller's contract.
        unsafe { self.reap(device) };
        let pipelines = lock(&self.pipelines);
        counters.set(Gauge::PipelineCacheBytes, pipelines.held(pipelines.written));
    }

    /// Makes `seeded`, made from the part numbered `id` whose file had the stamp `kept` and lists
    /// `keys`, the open part; the empty cache retires, and is destroyed once no creation holds it,
    /// with what creations compiled in it. `seeded`'s size is what the next write must grow past.
    ///
    /// # Safety
    ///
    /// `seeded` is the device's, and no other thread holds it.
    unsafe fn take_seeded(
        &self,
        device: &ash::Device,
        seeded: vk::PipelineCache,
        (id, kept, keys): (u64, Option<Stamp>, Vec<u64>),
    ) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.seed_hold.pass();
        // SAFETY: the cache is the device's, and no creation takes it yet.
        let written = unsafe { data_size(device, seeded) };
        let mut pipelines = lock(&self.pipelines);
        let empty = pipelines.current.replace(Arc::new(PipelineCache(seeded)));
        pipelines.retired.extend(empty);
        (pipelines.id, pipelines.kept, pipelines.written) = (id, kept, written);
        keys.into_iter().for_each(|key| pipelines.list(key));
        pipelines.seeding = false;
    }

    /// When the cache thread is to look at the cache ([`Caches::look`]), at `now` in nanoseconds of
    /// [`host_time`]: where a creation ended since its last look, once creation has been quiet, no
    /// creation running and none ending, for [`QUIET_NANOS`], zero once it has; else where a late
    /// write is due ([`Caches::late_in`]), and none where it is not.
    pub(crate) fn look_in(&self, now: u64) -> Option<Duration> {
        if !self.grown.load(SeqCst) {
            return self.late_in(now);
        }
        if self.creating.load(SeqCst) > 0 {
            return Some(Duration::from_nanos(QUIET_NANOS));
        }
        Some(self.quiet_in(QUIET_NANOS, now))
    }

    /// How long until no creation has ended for `nanos` nanoseconds, zero once none has.
    fn quiet_in(&self, nanos: u64, now: u64) -> Duration {
        let quiet = self.created.load(Relaxed).saturating_add(nanos);
        Duration::from_nanos(quiet.saturating_sub(now))
    }

    /// When a late write is due: once no creation has ended for [`LATE_NANOS`], where the open
    /// part's file lacks [`LATE_COMPILED`]. None while a creation runs, whose end wakes the cache
    /// thread.
    fn late_in(&self, now: u64) -> Option<Duration> {
        let worth = self.unwritten.load(Relaxed) >= LATE_COMPILED
            && self.creating.load(SeqCst) == 0
            && self.home().is_some();
        worth.then(|| self.quiet_in(LATE_NANOS, now))
    }

    /// [`Caches::creations`] held shared, for a creation: at once where no look holds it, else
    /// once the look lets it go, the wait counted (`Metrics::pipeline_cache_lock_wait_nanos`).
    fn share(&self, counters: &Counters) -> RwLockReadGuard<'_, ()> {
        match self.creations.try_read() {
            Ok(shared) => shared,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => waited(counters, || {
                (self.creations.read()).unwrap_or_else(PoisonError::into_inner)
            }),
        }
    }

    /// [`Caches::creations`] held exclusive, for a look, where no creation holds it: taken by a
    /// try, so the cache thread never waits for a creation.
    fn alone(&self) -> Option<RwLockWriteGuard<'_, ()>> {
        match self.creations.try_write() {
            Ok(alone) => Some(alone),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// On the cache thread, creation quiet: where no creation began since, holds
    /// [`Caches::creations`] exclusive while it reads the open part's size, and its data where the
    /// part is full ([`PART_BYTES`]), where it at least doubled since the last write or where a
    /// late write is due ([`Caches::late_in`]), and makes a new open part of a full one's place;
    /// then lets creations go on, writes the part, removes the files of those past the bounds, and
    /// destroys each cache let go that no creation holds. Where a creation began since creation was
    /// quiet, the look is skipped and counted (`Metrics::pipeline_cache_looks_skipped`), and the
    /// cache thread looks again once creation is quiet again.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches.
    pub(crate) unsafe fn look(&self, device: &ash::Device, counters: &Counters) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.look_hold.pass();
        let Some(alone) = self.alone() else {
            counters.count(Metric::PipelineCacheLooksSkipped);
            return;
        };
        self.grown.store(false, SeqCst);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.held_alone(true);
        // SAFETY: the caller's contract; no creation runs while `alone` is held.
        let looked = unsafe { self.look_alone(device, counters) };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.held_alone(false);
        drop(alone);
        if let Some(write) = looked.write {
            self.write(write, counters);
        }
        for file in looked.gone {
            let _ = fs::remove_file(file);
        }
        if looked.filled {
            self.write_recent(counters);
        }
        // SAFETY: the caller's contract.
        unsafe { self.reap(device) };
        // Counted once the look's effects are in place, so a test that waits for it sees them.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.looks
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// The work of [`Caches::look`] while it holds [`Caches::creations`] exclusive.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches, and no creation runs.
    unsafe fn look_alone(&self, device: &ash::Device, counters: &Counters) -> Looked {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.alone_hold.pass();
        let late = self.late_in(host_time()) == Some(Duration::ZERO);
        if late {
            // Whatever the look finds, so the cache thread wakes for it once.
            self.unwritten.store(0, Relaxed);
        }
        let Some(current) = lock(&self.pipelines).current.clone() else {
            return Looked::default();
        };
        // SAFETY: the cache is the device's.
        let size = unsafe { data_size(device, current.0) };
        let part_bytes = self.part_bytes.load(Relaxed);
        let mut pipelines = lock(&self.pipelines);
        counters.set(Gauge::PipelineCacheBytes, pipelines.held(size));
        let written = pipelines.written;
        let full =
            size > pipelines.empty && size >= part_bytes || pipelines.keys.len() >= PART_KEYS;
        // SAFETY: no data.
        let fresh = full.then(|| unsafe { make_cache(device, &[]) }).flatten();
        let grown = size > written && (late || size >= written.saturating_mul(2));
        if fresh.is_none() && !grown {
            return Looked::default();
        }
        // A full part another write left whole is not written again.
        let home = self.home().filter(|_| size != written);
        // SAFETY: the cache is the device's, and no creation runs.
        let write = home.and_then(|home| unsafe {
            self.unwritten.store(0, Relaxed);
            read_open(device, &mut pipelines, home, &current, size, counters)
        });
        let Some(fresh) = fresh else {
            return Looked {
                write,
                ..Looked::default()
            };
        };
        let file = match &write {
            Some(write) => Some(write.path.clone()),
            None => (self.home().filter(|_| pipelines.kept.is_some()))
                .map(|home| part_path(home, pipelines.id)),
        };
        pipelines.fill(file, size, fresh);
        let (removed, gone) = pipelines.evict(self.bound.load(Relaxed).saturating_sub(part_bytes));
        for _ in 0..removed {
            counters.count(Metric::PipelineCachesReplaced);
        }
        counters.set(Gauge::PipelineCacheBytes, pipelines.held(pipelines.empty));
        Looked {
            write,
            filled: true,
            gone,
        }
    }

    /// Destroys each replaced cache that no creation holds.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches.
    unsafe fn reap(&self, device: &ash::Device) {
        let mut pipelines = lock(&self.pipelines);
        // A replaced cache is never handed out again: once the list holds its last reference,
        // no creation holds it.
        let (idle, held) =
            (pipelines.retired.drain(..)).partition(|old| Arc::strong_count(old) == 1);
        pipelines.retired = held;
        drop(pipelines);
        // SAFETY: the caches are the device's, and no creation holds them.
        unsafe { destroy(device, idle) };
    }

    /// Where the device keeps its parts; none where it keeps none or its directory is not writable.
    fn home(&self) -> Option<Home<'_>> {
        let home = (self.dir.as_deref()?, self.header.get()?);
        self.store.as_ref()?.writable().then_some(home)
    }

    /// Writes a part over its file, where its data is within the bound; past it, the write is
    /// skipped and counted. Either way its size is kept as the open part's last written, so a later
    /// write of the same data (the drop's after the cache thread's last write) is neither read nor
    /// counted again.
    fn write(&self, write: PartWrite, counters: &Counters) {
        let len = write.data.len() as u64;
        if len > self.bound.load(Relaxed) {
            counters.count(Metric::PipelineCacheWritesSkipped);
            self.written(&write, None);
            return;
        }
        let keys: Vec<u8> = write
            .keys
            .iter()
            .flat_map(|key| key.to_le_bytes())
            .collect();
        let head = part_head(&keys, &write.data);
        if write_whole(&write.path, &[&head, &keys, &write.data]).is_ok() {
            counters.count_by(
                Metric::CacheBytesWritten,
                (PART_HEAD + keys.len()) as u64 + len,
            );
            self.written(&write, stamp(&write.path));
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            self.writes
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Keeps the size of `write` as the open part's last written, and `kept`, its file's stamp,
    /// where the write was the open part's: a part it filled is no longer that.
    fn written(&self, write: &PartWrite, kept: Option<Stamp>) {
        let mut pipelines = lock(&self.pipelines);
        if pipelines.id == write.id {
            pipelines.written = write.size;
            pipelines.kept = kept.or(pipelines.kept);
        }
    }

    /// Writes the list of the full parts by last use ([`recent_text`]) where it changed: the parts
    /// this device made pipelines through first, each kind in the order it had.
    fn write_recent(&self, counters: &Counters) {
        let (Some(dir), Some(header)) = (&self.dir, self.header.get()) else {
            return;
        };
        let mut pipelines = lock(&self.pipelines);
        pipelines.sort();
        let listed = || pipelines.parts.iter().filter(|part| part.file.is_some());
        let used = listed().filter(|part| part.used.load(Relaxed)).count();
        let text = recent_text(used, listed().map(|part| part.id));
        let none = pipelines.parts.is_empty() && pipelines.recent.is_empty();
        if none || text == pipelines.recent || self.home().is_none() {
            return;
        }
        pipelines.recent.clone_from(&text);
        drop(pipelines);
        if write_whole(&dir.join(recent_name(header)), &[text.as_bytes()]).is_ok() {
            counters.count_by(Metric::CacheBytesWritten, text.len() as u64);
        }
    }

    /// Whether the cache thread has a file to read ahead of its lookup.
    pub(crate) fn is_reading_ahead(&self) -> bool {
        (self.store.as_ref()).is_some_and(|store| store.ahead.is_reading())
    }

    /// On the cache thread: reads one file ahead ([`Store::read_ahead`]).
    pub(crate) fn read_ahead(&self) {
        if let Some(store) = &self.store {
            store.read_ahead();
        }
    }

    /// For the device tests: as if no creation had ended for long, from the cache thread's next
    /// wake on.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn quiet_for_long(&self) {
        self.created.store(0, Relaxed);
    }

    /// When the cache thread is to list the files this run used, at `now` in nanoseconds of
    /// [`host_time`]: once no creation has ended for [`read_ahead::QUIET_NANOS`], zero once none
    /// has; none where the list in the directory names them all.
    pub(crate) fn list_in(&self, now: u64) -> Option<Duration> {
        let unlisted = (self.store.as_ref()).is_some_and(|store| store.ahead.is_unlisted());
        unlisted.then(|| match self.creating.load(SeqCst) {
            0 => self.quiet_in(read_ahead::QUIET_NANOS, now),
            _ => Duration::from_nanos(read_ahead::QUIET_NANOS),
        })
    }

    /// On the cache thread: [`Store::list_used`]; at the device's end by `until`, past which no
    /// write begins, as none does where the end ran out of time ([`Caches::give_up`]).
    pub(crate) fn list_used(&self, until: Option<Instant>) {
        let past = until.is_some_and(|until| Instant::now() >= until);
        if let Some(store) = (self.store.as_ref()).filter(|_| !past && !self.given_up.load(SeqCst))
        {
            store.list_used();
        }
    }

    /// Whether the store holds dead generations the cache thread is to remove.
    pub(crate) fn is_removing(&self) -> bool {
        self.store.as_ref().is_some_and(|store| store.is_removing())
    }

    /// On the cache thread, nothing else to do: removes a few files of a dead generation.
    pub(crate) fn remove_some(&self) {
        if let Some(store) = &self.store {
            store.remove_some();
        }
    }

    /// At the cache thread's end, a quiesce's or the device's teardown: writes the open part where
    /// its size changed since the last write, and the list of the full ones where it changed, so a
    /// process that ends after a quiesce, with no drop, keeps what it made. A creation still
    /// running holds it: it tries for [`Caches::creations`] each [`LAST_WRITE_STEP`] until `until`,
    /// and with no `until` until the creation ends. It begins no write past `until`: where `until`
    /// has passed before it takes the lock, or before it reads the part's data, the write is
    /// skipped and counted (`Metrics::pipeline_cache_writes_skipped`), the part's size unread
    /// before the lock; a write begun runs to its end. Where the end ran out of time for writes
    /// ([`Caches::give_up`]) it is skipped and counted too. It waits for no GPU work: a creation
    /// compiles on the CPU, and reading a cache's data waits for nothing the GPU does.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches.
    pub(crate) unsafe fn last_write(
        &self,
        device: &ash::Device,
        counters: &Counters,
        until: Option<Instant>,
    ) {
        if self.home().is_none() {
            return;
        }
        if self.given_up.load(SeqCst) {
            counters.count(Metric::PipelineCacheWritesSkipped);
            return;
        }
        let past = || until.is_some_and(|until| Instant::now() >= until);
        let alone = loop {
            if past() {
                counters.count(Metric::PipelineCacheWritesSkipped);
                return;
            }
            if let Some(alone) = self.alone() {
                break alone;
            }
            std::thread::sleep(LAST_WRITE_STEP);
        };
        // SAFETY: the caller's contract, and no creation runs while `alone` is held.
        let write = unsafe { self.changed(device, counters, past) };
        drop(alone);
        if let Some(write) = write {
            self.write(write, counters);
        }
        self.write_recent(counters);
    }

    /// The write of the open part, where its size changed since the last one; none where `past`
    /// answers that the time for it is over, the write then counted as skipped.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches, and no creation runs.
    unsafe fn changed(
        &self,
        device: &ash::Device,
        counters: &Counters,
        past: impl Fn() -> bool,
    ) -> Option<PartWrite> {
        let home = self.home()?;
        let mut pipelines = lock(&self.pipelines);
        let current = pipelines.current.clone()?;
        // SAFETY: the cache is the device's, and no creation runs.
        let size = unsafe { data_size(device, current.0) };
        if size == pipelines.written {
            return None;
        }
        if past() {
            counters.count(Metric::PipelineCacheWritesSkipped);
            return None;
        }
        // SAFETY: as above.
        unsafe { read_open(device, &mut pipelines, home, &current, size, counters) }
    }

    /// At the device's drop, no creation running: writes the open part and the list of the full ones
    /// where they changed since the last write, but for a device whose end ran out of time for writes
    /// ([`Caches::give_up`]); then destroys every cache.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches, and no creation runs.
    pub(crate) unsafe fn close(&self, device: &ash::Device, counters: &Counters) {
        if !self.given_up.load(SeqCst) {
            // SAFETY: the caller's contract.
            if let Some(write) = unsafe { self.changed(device, counters, || false) } {
                self.write(write, counters);
            }
            self.write_recent(counters);
        }
        let mut pipelines = lock(&self.pipelines);
        let read = |part: Arc<Part>| part.cache.get().cloned().flatten();
        pipelines.slots.clear();
        let parts: Vec<_> = pipelines.parts.drain(..).filter_map(read).collect();
        let open = pipelines.current.take();
        // SAFETY: the caches are the device's, and no creation runs.
        unsafe { destroy(device, pipelines.retired.drain(..).chain(parts).chain(open)) };
        counters.set(Gauge::PipelineCacheBytes, 0);
    }
}

/// The write of the open part of `pipelines`, whose cache is `current` and its data `size` bytes,
/// in `home`; none where the driver gives no data.
///
/// # Safety
///
/// `current` is `device`'s, and no creation runs.
unsafe fn read_open(
    device: &ash::Device,
    pipelines: &mut Pipelines,
    home: Home<'_>,
    current: &PipelineCache,
    size: u64,
    counters: &Counters,
) -> Option<PartWrite> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    counters.read_cache_data();
    #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
    let _ = counters;
    // SAFETY: the caller's contract.
    let data = unsafe { device.get_pipeline_cache_data(current.0) }.ok()?;
    let path = pipelines.file(home);
    Some(PartWrite {
        id: pipelines.id,
        path,
        keys: pipelines.keys.clone(),
        data,
        size,
    })
}

/// Destroys `caches`.
///
/// # Safety
///
/// The caches are `device`'s, and no creation holds them.
unsafe fn destroy(device: &ash::Device, caches: impl IntoIterator<Item = Arc<PipelineCache>>) {
    for cache in caches {
        // SAFETY: the caller's contract.
        unsafe { device.destroy_pipeline_cache(cache.0, None) };
    }
}
