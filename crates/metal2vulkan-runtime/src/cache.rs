//! The device's caches: a kernel lowered and a `VkPipeline` compiled in one run cost little in
//! the next. Compute and render pipelines.
//!
//! **The pipeline cache.** A device makes every `VkPipeline` through one `VkPipelineCache` of its
//! own, internally synchronized, which threads that create at once share. With a cache directory
//! ([`DeviceOptions::pipeline_cache_dir`]) the cache starts from the device's blob there: the
//! cache's data as `vkGetPipelineCacheData` gave it, after a magic, its length and its checksum,
//! named `pipelines-` and the hex of the whole 32-byte pipeline cache header the device's driver
//! writes, opaque bytes: a device or driver version whose header differs in any byte, its
//! `pipelineCacheUUID` included, has a blob of its own. A directory keeps at most
//! [`BLOBS_KEPT`] blobs: a device's seed removes the oldest past that, by last write, its own
//! counted among the kept, and a blob's temporary file a write cut short left once it is older
//! than [`STALE_TEMP`]. The reaper
//! makes an empty cache first when it starts, which a creation that comes before it waits for
//! (microseconds); then it reads the blob, makes a cache from it and makes that the cache
//! creations take. So no creation waits for the blob's read or parse. What creations compiled in
//! the empty cache meanwhile is not in this run's blob: the empty cache retires at the swap and is
//! destroyed once no creation holds it, and a later run compiles those pipelines again, once. A
//! blob that does not check, whose data does not begin with the device's header, or that the
//! driver refuses, is removed, and the empty cache stays.
//!
//! The reaper writes the cache's data over the blob, a temporary file renamed over it and never
//! appended to, once creation is quiet (no creation running and none for [`QUIET_NANOS`]) after a
//! creation: at most once a quiet period, and only where the size the driver gives at least
//! doubled since the last write, so a run that makes nothing new writes nothing. Where the blob
//! lacks [`LATE_COMPILED`] of compile time or more, the creation calls' time the cache did not
//! answer, the reaper looks once more after [`LATE_NANOS`] with no creation, and writes what grew
//! at all: a late write. A device's late writes come to at most [`LATE_BYTES`]; the first that
//! does not fit is the last asked for. It comes in the middle of a run, so it reads a cache of
//! its own that the device's was merged into. The reaper's end,
//! at a quiesce or at the device's teardown, writes it once more where the size changed at all,
//! so a process that ends after a quiesce, with no drop, keeps what it made: where a creation
//! still runs, it waits for it until the quiesce's deadline, past which it is skipped and counted
//! (`Metrics::pipeline_cache_writes_skipped`). The device's drop writes it where it changed since.
//! So the data of a device's writes over its life comes to at most three times the data it
//! leaves and the late writes' [`LATE_BYTES`], where the cache stays within its bound: the other
//! looks' to at most twice the last one's, and the last write's to what it leaves. A process
//! killed between writes loses the pipelines made since the last: less than [`LATE_COMPILED`] of
//! compile time, and what was made since creation was last quiet for [`LATE_NANOS`]; once the late
//! writes' bytes are spent, those made since the cache's size last doubled; and of a cache past
//! the bound, all it made since the last write. No guest call waits for a write.
//!
//! **Reads exclude creations.** Every creation holds a lock shared ([`Caches::creations`]) from
//! before it takes a cache until it ends, and the reaper's look holds it exclusive around its
//! reads of the cache's size and data, taken by a try: where a creation began after
//! creation was quiet, the look is skipped and counted (`Metrics::pipeline_cache_looks_skipped`),
//! and the reaper looks again once creation is quiet again. So the reaper never waits for a
//! creation, and a creation that begins during a look waits for that look alone, its wait counted
//! (`Metrics::pipeline_cache_lock_wait_nanos`): for a late write only while the cache is merged
//! into an empty one of the reaper's (`vkMergePipelineCaches`), whose data is read once the lock
//! is let go, and which is destroyed before the file is written. A creation
//! beside a read of 220 MB waits about 40 ms on an Iris Xe, with our lock or without it, and beside
//! the merge under 5 ms. Vulkan lets a thread read an internally
//! synchronized cache's data while another creates through it, but Intel's Windows driver
//! (101.2145) for the UHD Graphics 630 has faulted inside `vkGetPipelineCacheData` so.
//!
//! **The first creation runs alone.** Until the process's first creation has ended, on whichever
//! device, one another thread begins waits for it ([`First`]), counted as a wait for a look is;
//! every later one runs beside others, a later device's first among them. Vulkan lets threads
//! create pipelines at once, but NVIDIA's Linux driver (615.71.09 and 620.85.02) has faulted inside
//! `vkCreateGraphicsPipelines` where the first ones of a process ran at once.
//!
//! The cache holds at most [`PIPELINE_CACHE_BOUND`]: a cache past it when the reaper looks is
//! replaced by a fresh, empty one that creations take from then on, and destroyed once no creation
//! holds it (counted in `Metrics::pipeline_caches_replaced`); the next write replaces the blob with
//! the fresh cache's data, so the blob holds at most the bound too, with no second file. A write
//! of data past the bound, the teardown's of a cache that grew past it after the last look, is
//! skipped (`Metrics::pipeline_cache_writes_skipped`), and its size kept as the last written, so
//! the drop after the reaper's last write skipped neither reads the same data again nor counts
//! another skip. [`Gauges::pipeline_cache_bytes`] is the
//! cache's size at the reaper's last look. Without a directory the cache is the same, and nothing is on disk.
//!
//! **The lowerings.** The store keeps one file per lowered function (a kernel, or a render
//! pipeline's vertex or fragment function) under `translations/`, named by the hex of its
//! `FunctionCompileKey`, which covers everything that changes the lowering's output: the
//! function's AIR, entry, constants and linked functions, its lowering inputs, the device
//! profile's fingerprint and the translator's semantics version. The bytes are the translator's
//! self-checking encoding (`CompiledFunction::to_bytes`), and bytes that do not decode for the key
//! are a miss. A partial-threadgroups variant the translator refused is kept too, as a marker of
//! why (the vote word, the structure the refusal names, or another refusal), and
//! so is the translator's answer that a kernel observes its threadgroup partition, under its
//! variant's key, until that variant's lowering replaces it.
//!
//! **The records.** A render content whose functions a device lowered keeps a record under
//! `renders/`, named by the hex of the translator's key of its descriptor
//! (`Device::queried_render_descriptor_key`), which reads no function: the `FunctionCompileKey` of
//! each of its functions' lowerings, and, on a device without the attachment feedback loop, of
//! its fragment function's lowering for the no inputs form where it has one ([`Lowerings`]). A
//! state of a content the device does not hold
//! reads its record in place of asking the inputs of its compile (`Device::render_stage_inputs`),
//! which decodes and specializes both functions, and then reads the lowerings the record names. The
//! record's name covers everything that can change either lowering: every field of the descriptor,
//! the fields the specialization reads among them; each function by its library's AIR hash (the
//! library's content), its entry, its constant values as supplied, its linked functions and its
//! dynamic libraries; the device profile's fingerprint; and the translator's semantics version. Its
//! bytes ([`record_bytes`]) hold the translator's semantics and artifact format versions and the
//! descriptor's key again, under a checksum, so a record of another version or of another content,
//! or one cut short, is a miss, and is removed. A record whose lowering the store no longer holds
//! is a miss too, counted (`Metrics::render_records_stale`): the state takes the path of a content
//! with no record, and keeps the record again. A record is [`RECORD_LEN`] bytes, written and
//! counted as a lowering is, within the store's cap.
//!
//! The files live in two generations, `g<N>/` (young) and `g<N-1>/` (old), which the consumer's cap
//! ([`DeviceOptions::pipeline_cache_cap`]) bounds at half of it each. A lookup tries young, then
//! old; a hit in old has the reaper rename the file into young, which is its mark of use.
//! Generations start at 1, and the first has no old: a lookup there tries young alone. A write goes
//! into young, made by the reaper: a state hands its lowering over ([`keep_translation`]) and
//! returns, and a lowering that would take the ones waiting past [`PENDING_BYTES`] is dropped and
//! counted, never waited for, except that one larger than that by itself is queued where nothing
//! else waits. The bytes young holds are counted in `state`, 40 bytes beside the generations:
//! young's number, its bytes and a checksum of both, then the newest translator versions a store
//! opened the directory under ([`Versions`]) and a checksum of them, read and written under a lock
//! on the file, which every store on the directory, in this process or another, holds open for its
//! life. The write that takes young past half the cap makes the next generation young: young
//! becomes old, and the old one is dead. A store keeps young's number as it last read or wrote the
//! state, so a lookup reads no state: a move another store made is seen at this store's next write,
//! and until then its lookups try the generations it knew, a miss at worst. A thread of the store's
//! own removes the dead generation and ends, so no thread that submits, waits for or completes work
//! removes files. So a file stays at least half the cap and at most the cap of other writes and
//! moves after its last use, until a newer translator's open (below), and opening reads one file
//! whatever the store holds. The same thread removes the `pipelines/` directories under young and
//! old in which an earlier version kept one file of pipeline data per `VkPipeline`; their bytes
//! stay counted in young until it moves on.
//!
//! **The names.** A lookup of a file that is not there still takes the directory's lock in the
//! kernel, which the reaper's own writes there hold while the filesystem makes them wait. So the
//! store keeps the names of young's and old's files in memory, eight bytes and a set's room each,
//! at most [`NAMES_KEPT`] a generation, and a lookup asks the disk for no file they lack: a state
//! of a content no device lowered before makes no system call to learn that. The reaper reads them
//! once, after the device's open, off every guest thread ([`Store::list`]), and each write and move
//! of the store's own adds its file; the generations a store starts itself, a new directory's and
//! a newer translator's first open's among them, begin empty and are never read. Until the read is
//! done, and in a generation that holds more files, a lookup asks the disk. The names only spare
//! the disk: a name whose file is gone is a miss once the disk is asked, and a file that another
//! store, of this process or another, writes to a generation after this store read it is a miss
//! here until this store's device is made again, which costs a lowering and never answers wrong.
//!
//! **No creation changes the directory.** A lookup only reads: a file it finds in old, to be moved
//! into young, and a torn one, to be removed, it leaves to the reaper ([`Store::tidy`]), at most
//! [`LEFT_KEPT`] at a time. So no creation waits for the state file's lock, nor for a directory's
//! to change it. The reaper does what lookups left before its next write; and where a write or a
//! move makes the next generation young, the files still left go there with it, under the state
//! file's lock, which a removal takes before it lists the dead: so a file a lookup used is not
//! removed with old. Where they do not all fit in half the cap, the rest are, and a file of a
//! generation that another store's move left dead may be.
//!
//! **A newer translator.** Every lowering's and record's name holds the translator's semantics
//! version, and a lowering decodes under its own artifact format version alone, so a store under
//! a newer translator reads no file an older one wrote: in both generations they are dead. So a
//! store whose translator is newer, in either version, than the newest the state records retires
//! both at its open: under the lock, young moves two generations on, counted empty, so the young
//! and old it found are both below old and the removal thread takes them, and the state records
//! the higher of each version. A store at the versions the state records, or older ones, retires
//! nothing and records nothing. So builds of two versions that share a directory, at once or in
//! turn, keep each other's files after the newer one's first open: the older one's go into young
//! and stay by use, as every store's do. Versions that are missing or do not check after young's
//! number and bytes that do, as in an earlier version's state file, read as older than every
//! translator's, so the first open of a store that records them retires both generations once.
//! An earlier version writes only the first 24 bytes, at the file's start, and leaves the versions
//! as they are. A store that is still open under an older translator when a newer one retires its
//! generations misses in them until its next write reads the new young.
//!
//! Every write is a temporary file renamed over its name, counted before it is written and given
//! back where it fails, so the count is never below what young holds. The store's temporaries are
//! made in a directory of their own under the generation ([`NEW`]), which no lookup opens a file
//! in: making a file holds its directory's lock in the kernel, for hundreds of milliseconds at
//! times where the filesystem waits for its journal, and a lookup of a name the kernel does not
//! hold takes that lock. The rename still takes the lock of the directory lookups read. One a
//! killed write left goes with its generation. Every file checks itself (the translator's encoding,
//! the blob's checksum): a file cut short, by a crash or a power loss, is a miss and is removed,
//! and nothing unchecked reaches the driver. A failed read or write is a miss too: the caches never
//! fail a call. A state file that does not check, or is missing, is rebuilt from the generations'
//! names, with young counted full, so the next write moves on and the removal takes the rest. A
//! removal cut short by the process's end is found by the next open, which looks for the generation
//! below old.
//!
//! [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir
//! [`DeviceOptions::pipeline_cache_cap`]: crate::DeviceOptions::pipeline_cache_cap
//! [`Gauges::pipeline_cache_bytes`]: crate::Gauges::pipeline_cache_bytes

use crate::counters::{Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::pipeline::VariantRefusal;
use crate::times::host_time;
use ash::vk;
use metal2vulkan::cache::{Hash256, ARTIFACT_FORMAT_VERSION, SEMANTICS_VERSION};
use metal2vulkan::error::PartialThreadgroupsCause;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard,
    RwLockWriteGuard, TryLockError,
};
use std::time::{Duration, Instant, SystemTime};

/// The cap of the lowerings in a cache directory where the consumer names none: half of it, what
/// the store is sure to keep, is about seven times the 9.16 MB a long recorded session's 282
/// lowerings fill.
pub(crate) const DEFAULT_CAP: u64 = 128 << 20;
/// The most bytes of data a device's `VkPipelineCache` holds when the reaper looks before it is
/// replaced by a fresh one, and so the most its blob holds: 256 MiB, about one and a half times the
/// largest set measured, the 177.1 MB ANV (Mesa's Intel driver, on an Iris Xe) holds for the 1022
/// pipelines of one compute benchmark's boot, against 22.8 MB on NVIDIA's driver and 5.5 MB on RADV
/// for about as many; and past the 62.6 MB KosmicKrisp (the Mac host's driver) writes for a long
/// recorded session's 448 pipelines, against 1.5-11.1 MB on NVIDIA's, RADV's and ANV's drivers for
/// those.
pub(crate) const PIPELINE_CACHE_BOUND: u64 = 256 << 20;
/// How long pipeline creation stays quiet, no creation running and none ending, before the
/// reaper looks at the cache: 20 ms, in nanoseconds of [`host_time`].
const QUIET_NANOS: u64 = 20_000_000;

/// How long no creation has ended when the reaper looks for a late write, in nanoseconds.
const LATE_NANOS: u64 = 10_000_000_000;

/// The compile time the blob lacks that is worth a late write, in nanoseconds.
pub(crate) const LATE_COMPILED: u64 = 1_000_000_000;

/// The most bytes of data a device's late writes come to: two caches at the bound.
const LATE_BYTES: u64 = 2 * PIPELINE_CACHE_BOUND;
/// The age past which a blob's or a stage entry's temporary file ([`write_whole`]) is a write's
/// that ended before its rename, its process killed or crashed, and the prune of its directory
/// removes it ([`prune_blobs`], `crate::stage`'s): a write's file lives only for that write. A
/// younger one, of a write another process may still rename, stays; where a prune removes one a
/// write still holds, that write fails, a miss.
const STALE_TEMP: Duration = Duration::from_secs(60);

/// How often the reaper's last write of the blob ([`Caches::last_write`]) tries again for
/// [`Caches::creations`] while a creation holds it.
const LAST_WRITE_STEP: Duration = Duration::from_millis(10);

/// The first bytes of a blob, before its data's length and checksum.
const MAGIC: &[u8; 8] = b"m2vblob1";
/// The start of a device's blob's name, under the cache directory.
const BLOB: &str = "pipelines";
/// The most blobs a cache directory keeps: four kinds of device or driver versions.
pub(crate) const BLOBS_KEPT: usize = 4;
/// The most bytes of lowerings waiting for the reaper to write them: about the 9.16 MB a long
/// recorded session's 282 lowerings fill. A lowering larger than this alone is queued where none
/// waits, so the heaviest kernels, the costliest to lower again, are kept too.
pub(crate) const PENDING_BYTES: u64 = 8 << 20;
/// The most files of one generation whose names a store keeps in memory: 65,536, above twenty
/// times those half of [`DEFAULT_CAP`] holds at the mean size of a long recorded session's
/// lowerings (32 KB). A lookup in a generation that holds more asks the disk.
pub(crate) const NAMES_KEPT: usize = 1 << 16;
/// The most files a store's lookups leave to the reaper ([`Store::tidy`]): 4,096, about what a
/// store of [`DEFAULT_CAP`] holds at 32 KB a file. Past it a file stays as it is until a later
/// lookup of it.
pub(crate) const LEFT_KEPT: usize = 1 << 12;
/// What a translation file holds where the translator refused the lowering, but for the vote word
/// ([`REFUSED_VOTE`]) or a structure of the kernel's ([`REFUSALS`]): bytes no lowering encodes
/// to, and that a file cut short is not.
const REFUSED: &[u8] = b"m2v-refused";
/// Each refusal of a partial-threadgroups variant the cache directory keeps
/// ([`VariantRefusal`]), with the marker its translation file holds: the vote word's
/// ([`REFUSED_VOTE`]), one for each structure of the kernel's the translator names, and any
/// other refusal's ([`REFUSED`]). The markers are bytes no lowering encodes to, no two alike nor
/// [`OBSERVES`], and none a file cut short.
pub(crate) const REFUSALS: [(VariantRefusal, &[u8]); 5] = [
    (VariantRefusal::VoteWord, REFUSED_VOTE),
    (
        VariantRefusal::Structure(PartialThreadgroupsCause::ComputeDerivatives),
        b"m2v-refused-derivatives",
    ),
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
/// What a partial-threadgroups variant's translation file holds where the translator refused it
/// for its predicated walk's vote word ([`VariantRefusal::VoteWord`]): bytes no lowering encodes
/// to, nor [`REFUSED`] or [`OBSERVES`], and that a file cut short is not.
pub(crate) const REFUSED_VOTE: &[u8] = b"m2v-refused-vote";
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

/// What a lookup leaves the reaper to do with the file it opened.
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
    /// Set while the store's removal thread runs.
    removing: AtomicBool,
    /// Young's number as this store last read or wrote the state file, 0 before it has: what a
    /// lookup tries, without reading the file. It only grows.
    young: AtomicU64,
    /// The file names of young and old, each from the reaper's read of it ([`Store::list`]) or
    /// from its start where this store began it.
    names: Mutex<Vec<Names>>,
    /// The files lookups left to the reaper, at most [`LEFT_KEPT`], each under the generation the
    /// lookup found it in.
    left: Mutex<BTreeMap<String, (u64, Left)>>,
    /// The device's counters, which hold the lookups' time, and whose thread gauge holds the
    /// removal thread while it runs.
    counters: Counters,
    /// The removal thread last started, joined by the next start or at the device's teardown.
    removal: Mutex<Option<std::thread::JoinHandle<()>>>,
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
            removing: AtomicBool::new(false),
            young: AtomicU64::new(0),
            names: Mutex::new(Vec::new()),
            left: Mutex::new(BTreeMap::new()),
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
    /// directory holds it and they decode. The reaper removes bytes that do not, and moves a hit in
    /// old into young.
    pub(crate) fn get<T>(
        self: &Arc<Self>,
        file: &str,
        decode: impl FnOnce(&[u8]) -> Option<T>,
    ) -> Option<T> {
        self.lookup(file, |_| true, decode, true)
    }

    /// Whether the directory holds `bytes` as `file`, reading it only where its length is
    /// theirs; a file that differs stays.
    pub(crate) fn holds(self: &Arc<Self>, file: &str, bytes: &[u8]) -> bool {
        self.holds_one(file, &[((), bytes)]).is_some()
    }

    /// Which of `markers` the directory holds as `file`, by the tag beside it: one lookup of the
    /// file, read only where its length is a marker's; a file that differs stays.
    pub(crate) fn holds_one<T: Copy>(
        self: &Arc<Self>,
        file: &str,
        markers: &[(T, &[u8])],
    ) -> Option<T> {
        let fits = |held: u64| {
            markers
                .iter()
                .any(|&(_, marker)| marker.len() as u64 == held)
        };
        let find = |held: &[u8]| {
            (markers.iter())
                .find(|&&(_, marker)| marker == held)
                .map(|&(tag, _)| tag)
        };
        self.lookup(file, fits, find, false)
    }

    /// Keeps `bytes` as `file` in young. False where they were not written: more than half the
    /// cap alone, or a failed write.
    pub(crate) fn put(self: &Arc<Self>, file: &str, bytes: &[u8]) -> bool {
        let len = bytes.len() as u64;
        if len > self.half {
            return false;
        }
        let Some(young) = self.reserve(len, None) else {
            return false;
        };
        let new = self.generation(young).join(NEW);
        let write = |path: &Path| write_through(&new, path, &[bytes]);
        if self.place(young, file, write).is_ok() {
            return true;
        }
        self.give_back(young, len);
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

    /// Waits for the removal thread to end: its last look for a dead generation too, which reads
    /// the state and rebuilds one that does not check.
    #[cfg(test)]
    pub(crate) fn settle(&self) {
        self.join_removal();
    }

    /// [`find`](Self::find) on the calling thread, a creating one, its time counted
    /// (`Metrics::cache_lookup_nanos`).
    fn lookup<T>(
        self: &Arc<Self>,
        file: &str,
        fits: impl Fn(u64) -> bool,
        decode: impl FnOnce(&[u8]) -> Option<T>,
        torn: bool,
    ) -> Option<T> {
        let start = host_time();
        let found = self.find(file, fits, decode, torn);
        (self.counters).cache_lookup(host_time().saturating_sub(start));
        found
    }

    /// Looks `file` up in young, then old, each only where its names do not say it holds none
    /// ([`Store::lacks`]): `decode`'s answer for its bytes where their length `fits`. A hit in old
    /// is left to the reaper to move, and bytes that do not decode to remove where `torn`.
    fn find<T>(
        self: &Arc<Self>,
        file: &str,
        fits: impl Fn(u64) -> bool,
        decode: impl FnOnce(&[u8]) -> Option<T>,
        torn: bool,
    ) -> Option<T> {
        let young = self.young()?;
        let mut decode = Some(decode);
        for (number, old) in [(young, false), (young.saturating_sub(1), true)] {
            if self.lacks(number, file) {
                continue;
            }
            let path = self.generation(number).join(file);
            #[cfg(test)]
            self.file_opens.fetch_add(1, Relaxed);
            let bytes = match read_fitting(&path, &fits) {
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Ok(Some(bytes)) => bytes,
                Ok(None) | Err(_) => return None,
            };
            let Some(value) = decode.take().and_then(|decode| decode(&bytes)) else {
                if torn {
                    self.leave(file, number, Left::Remove);
                }
                return None;
            };
            if old {
                self.leave(file, number, Left::Move(bytes.len() as u64));
            }
            return Some(value);
        }
        None
    }

    /// Leaves `file`, of generation `number`, to the reaper ([`Store::tidy`]).
    fn leave(&self, file: &str, number: u64, what: Left) {
        if !self.writable {
            return;
        }
        let mut left = lock(&self.left);
        if left.len() < LEFT_KEPT {
            left.insert(file.to_owned(), (number, what));
        }
    }

    /// Whether lookups left the reaper a file.
    fn is_untidy(&self) -> bool {
        !lock(&self.left).is_empty()
    }

    /// On the reaper: moves into young, or removes, one file a lookup left; false where none is.
    pub(crate) fn tidy(self: &Arc<Self>) -> bool {
        let first = lock(&self.left).pop_first();
        let Some((file, (number, what))) = first else {
            return false;
        };
        match what {
            Left::Move(len) => {
                self.reserve(len, Some((file, number, len)));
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
        for (file, (number, what)) in std::mem::take(&mut *lock(&self.left)) {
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

    /// On the reaper: reads the file names of young and old, each where this store does not have
    /// them yet, and forgets those of the generations below old. No lock is held while it reads,
    /// so no lookup waits for it.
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

    /// Counts `len` bytes into young; its number. Where they take it past half the cap, the next
    /// generation becomes young first, and the files lookups left ([`Store::take_left`]) are
    /// counted and moved into it. `used`, whose bytes `len` are, is moved into young too. The moves
    /// are made under the state file's lock, after the count, and one that fails is given back.
    fn reserve(self: &Arc<Self>, len: u64, used: Option<(String, u64, u64)>) -> Option<u64> {
        let (young, turned) = self.locked(|file| {
            let (young, left) = self.change(file, |state| {
                if state.bytes.saturating_add(len) <= self.half {
                    state.bytes += len;
                    return Some((state.young, None));
                }
                let next = state.young + 1;
                make_dir(&self.generation(next)).ok()?;
                self.begins_empty(next);
                let left = self.take_left(self.half.saturating_sub(len));
                *state = State {
                    young: next,
                    bytes: len + left.iter().map(|(_, _, len)| len).sum::<u64>(),
                };
                Some((next, Some(left)))
            })?;
            let turned = left.is_some();
            let mut lost = 0;
            for (name, number, len) in used.into_iter().chain(left.into_iter().flatten()) {
                let from = self.generation(number).join(&name);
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
            Some((young, turned))
        })?;
        if turned {
            self.remove_dead();
        }
        Some(young)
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

    /// Starts the removal thread, where none runs: it removes every generation below old, and an
    /// earlier version's pipeline data.
    fn remove_dead(self: &Arc<Self>) {
        if !self.writable || self.removing.swap(true, SeqCst) {
            return;
        }
        let store = Arc::clone(self);
        let builder = std::thread::Builder::new().name("m2v-store-remove".to_string());
        match crate::device::start(builder, &self.counters, move || store.remove()) {
            // The thread before it has ended its pass, since `removing` was clear: joined here,
            // where it at most finishes looking for a dead generation.
            Ok(started) => {
                let ended = lock(&self.removal).replace(started);
                if let Some(ended) = ended {
                    let _ = ended.join();
                }
            }
            Err(_) => self.removing.store(false, SeqCst),
        }
    }

    /// At the device's teardown: waits for the removal thread, which removes a finite set of
    /// directories, so no thread of the device outlives it.
    pub(crate) fn join_removal(&self) {
        let removal = lock(&self.removal).take();
        if let Some(removal) = removal {
            let _ = removal.join();
        }
    }

    /// The removal thread: makes the state durable, then removes the dead generations and an
    /// earlier version's pipeline data, until a pass finds none it did not try.
    fn remove(&self) {
        loop {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            std::thread::sleep(Duration::from_millis(REMOVAL_PAUSE.load(Relaxed)));
            if let Some(file) = &self.state {
                let _ = file.sync_all();
            }
            let tried = self.dead();
            for dir in &tried {
                let _ = fs::remove_dir_all(dir);
            }
            self.removing.store(false, SeqCst);
            #[cfg(test)]
            std::thread::sleep(Duration::from_millis(LAST_LOOK_PAUSE.load(Relaxed)));
            // A move to the next generation during the pass found the thread running and started
            // none: its dead generation is taken here. One the pass could not remove waits for
            // the next move or open.
            let new = self.dead().iter().any(|dir| !tried.contains(dir));
            if !new || self.removing.swap(true, SeqCst) {
                return;
            }
        }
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

/// A pause at the start of each removal pass, in milliseconds, for a test that tears a device
/// down during one.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) static REMOVAL_PAUSE: AtomicU64 = AtomicU64::new(0);

/// A pause before the removal thread's last look for a dead generation, in milliseconds, for a
/// test that tears the state once a store is settled.
#[cfg(test)]
pub(crate) static LAST_LOOK_PAUSE: AtomicU64 = AtomicU64::new(0);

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

/// The bytes of the file at `path` where `fits` takes its length; `None` where it does not, the
/// file unread.
fn read_fitting(path: &Path, fits: impl Fn(u64) -> bool) -> io::Result<Option<Vec<u8>>> {
    let mut opened = File::open(path)?;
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
/// header keeps no blob; its cache lives with the device.
pub(crate) fn usable_header(data: &[u8]) -> Option<[u8; 32]> {
    let header = data.first_chunk::<32>()?;
    let field = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| header[at + i]));
    (field(0) >= 32 && field(4) == 1).then_some(*header)
}

/// The name of the blob of a device whose driver writes the pipeline cache header `header`: the
/// whole header in hex, opaque bytes.
pub(crate) fn blob_name(header: &[u8; 32]) -> String {
    format!("{BLOB}-{}", hex(header))
}

/// Removes the blobs in `dir` past the [`BLOBS_KEPT`] most recently written, the blob named `own`
/// counted among the kept whether or not it is there yet, and each blob's temporary file
/// ([`write_whole`]) older than [`STALE_TEMP`], which a write cut short before its rename left. A
/// younger temporary file, and anything not named as a blob or its temporary file, stays.
pub(crate) fn prune_blobs(dir: &Path, own: &str) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut others: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rest) = name
            .strip_prefix(BLOB)
            .and_then(|rest| rest.strip_prefix('-'))
        else {
            continue;
        };
        let (digits, temp) = match rest.split_once('.') {
            Some((digits, temp)) => (digits, Some(temp)),
            None => (rest, None),
        };
        let blob = digits.len() == 64 && digits.bytes().all(|byte| byte.is_ascii_hexdigit());
        let Some(time) = (entry.metadata().and_then(|meta| meta.modified()).ok()).filter(|_| blob)
        else {
            continue;
        };
        match temp {
            Some(temp) if is_stale_temp(temp, time) => {
                let _ = fs::remove_file(entry.path());
            }
            None if name != own => others.push((time, entry.path())),
            _ => {}
        }
    }
    others.sort_unstable_by_key(|(time, _)| std::cmp::Reverse(*time));
    for (_, path) in others.into_iter().skip(BLOBS_KEPT - 1) {
        let _ = fs::remove_file(path);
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
    write_through(path.parent().unwrap_or(Path::new("")), path, parts)
}

/// Writes `parts`, one after another, to `path` through a temporary file in `dir`, named for
/// `path`, this process and this write, then renamed over it.
fn write_through(dir: &Path, path: &Path, parts: &[&[u8]]) -> io::Result<()> {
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
        parts.iter().try_for_each(|part| file.write_all(part))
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
/// changed word changes it: the state's and the blob's check that they were written whole, fast
/// enough to check a 32 MiB blob in a few milliseconds. Not a defence against a writer that means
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

/// The blob's data, after its magic, its length and its checksum, where all three check.
pub(crate) fn unframe(file: &[u8]) -> Option<&[u8]> {
    let (magic, rest) = file.split_first_chunk::<8>()?;
    let (len, rest) = rest.split_first_chunk::<8>()?;
    let (sum, data) = rest.split_first_chunk::<8>()?;
    (magic == MAGIC
        && u64::from_le_bytes(*len) == data.len() as u64
        && u64::from_le_bytes(*sum) == checksum(data))
    .then_some(data)
}

/// The bytes before `data` in its blob: the magic, its length and its checksum.
pub(crate) fn frame(data: &[u8]) -> [u8; 24] {
    let mut head = [0; 24];
    head[..8].copy_from_slice(MAGIC);
    head[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
    head[16..].copy_from_slice(&checksum(data).to_le_bytes());
    head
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

/// A device's caches: the lowerings in the store, and the `VkPipelineCache` every `VkPipeline`
/// is made through, with its blob.
pub(crate) struct Caches {
    store: Option<Arc<Store>>,
    /// The cache directory, where there is one.
    dir: Option<PathBuf>,
    /// The device's blob in it, named once the reaper has read the device's header.
    blob: OnceLock<PathBuf>,
    /// The pipeline cache header the device's driver writes ([`usable_header`]), set before the
    /// reaper makes the cache; unset where the driver writes none.
    header: OnceLock<[u8; 32]>,
    pipelines: Mutex<Pipelines>,
    /// Signalled once the reaper made the cache.
    made: Condvar,
    /// Held shared by each creation from before it takes a cache until it ends, and exclusive by
    /// the reaper's look around its reads of the cache's size and data, which it takes by a try
    /// (the module's doc). Taken before [`Caches::pipelines`].
    creations: RwLock<()>,
    /// Creations through the cache that have not ended, those waiting for [`Caches::creations`]
    /// among them.
    creating: AtomicUsize,
    /// When the last creation ended, in nanoseconds of [`host_time`].
    created: AtomicU64,
    /// Set by a creation's end, cleared by the reaper's look at the cache.
    grown: AtomicBool,
    /// The time of the creation calls the cache did not answer since the reaper last wrote the
    /// blob, in nanoseconds: what a late write would keep.
    unwritten: AtomicU64,
    /// The bytes the device's late writes may still take, of [`LATE_BYTES`]; none once one did not
    /// fit.
    late_room: AtomicU64,
    /// [`PIPELINE_CACHE_BOUND`], lower in a test.
    bound: AtomicU64,
    /// The lowerings, refusals and records waiting for the reaper to write them.
    pending: Mutex<Pending>,
    /// Whether the reaper's writes wait, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    writes_stalled: AtomicBool,
    /// The caches late writes merged into and have not destroyed.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    merged_live: AtomicUsize,
    /// Whether a late write's merge answers as a driver out of memory does, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    merges_refused: AtomicBool,
    /// Whether the reaper has seeded the cache from the blob, or found none to take.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    seeded: AtomicBool,
    /// The reaper's looks at the cache.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    looks: AtomicUsize,
    /// The blob's writes.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    writes: AtomicUsize,
    /// Where the seed waits before it makes the blob's cache the one creations take.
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
    /// Whether the caches made next on this thread hold their seed before it takes the blob's
    /// cache, for a test.
    static HOLD_NEXT_SEED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// How long the seed of the caches made next on this thread waits at its start, for a test.
    static DELAY_NEXT_SEED: std::cell::Cell<Duration> = const { std::cell::Cell::new(Duration::ZERO) };
}

/// A point the reaper waits at while a test holds it.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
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

    /// Makes the reaper wait at the point when it next comes to it, until [`Hold::release`].
    pub(crate) fn hold(&self) {
        self.held.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether the reaper is waiting at the point.
    pub(crate) fn waiting(&self) -> bool {
        self.waiting.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Lets the reaper go on.
    pub(crate) fn release(&self) {
        self.held.store(false, std::sync::atomic::Ordering::Release);
    }

    /// On the reaper, at the point: waits while it is held.
    fn pass(&self) {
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

/// The `VkPipelineCache` creations take, and those a fresh one replaced.
struct Pipelines {
    /// Whether the reaper made the cache, or found the driver makes none.
    made: bool,
    /// Whether the reaper is reading and taking in the device's blob, creations going through
    /// the empty cache meanwhile.
    seeding: bool,
    /// The cache creations take; none where the driver made none.
    current: Option<Arc<PipelineCache>>,
    /// The caches a fresh one or the blob's replaced, each destroyed once no creation holds it.
    retired: Vec<Arc<PipelineCache>>,
    /// The size of the current cache's data when the blob was last written from it, or its write
    /// skipped past the bound, or when it was made: what the next write must grow past.
    written: u64,
}

/// What a look writes the blob from.
enum Grown {
    /// The cache's data, read under [`Caches::creations`].
    Data(Vec<u8>),
    /// A cache of the look's own, the device's merged into it, for a late write to read.
    Merged(vk::PipelineCache),
}

/// A `VkPipelineCache` of the device's, held by each creation through it.
pub(crate) struct PipelineCache(vk::PipelineCache);

/// Hands the bytes of a lowered function of key digest `key` to the reaper, which writes them to
/// the store, off every guest thread. Where it would take the lowerings waiting for it past
/// [`PENDING_BYTES`], it is dropped and counted (`Metrics::cache_writes_dropped`), never waited
/// for: a lowering is only a cache, and a later state lowers it again. One larger than the bound
/// by itself is queued where none waits.
pub(crate) fn keep_translation(core: &Core, key: &[u8], bytes: Vec<u8>) {
    keep(core, Caches::translation_file(key), bytes);
}

/// Hands the record of the render content of descriptor key digest `content` and form `extended`
/// ([`Caches::record_file`]), the keys of its functions' lowerings, to the reaper, as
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

/// Hands `bytes` to the reaper, to write as `file` in the store ([`keep_translation`]).
fn keep(core: &Core, file: String, bytes: Vec<u8>) {
    if core.caches.store.is_none() {
        return;
    }
    match core.caches.queue(file, bytes) {
        true => core.reaper.poke(),
        false => core.counters.count(Metric::CacheWritesDropped),
    }
}

/// Hands the translator's refusal of the lowering of key digest `key`, and `why`, to the reaper,
/// as [`keep_translation`] does a lowering.
pub(crate) fn keep_refusal(core: &Core, key: &[u8], why: VariantRefusal) {
    keep_translation(core, key, refusal_marker(why).to_vec());
}

/// The marker [`REFUSALS`] keeps for `why`; [`REFUSED`] for a structure it holds none of.
pub(crate) fn refusal_marker(why: VariantRefusal) -> &'static [u8] {
    let kept = REFUSALS.iter().find(|&&(refusal, _)| refusal == why);
    kept.map_or(REFUSED, |&(_, marker)| marker)
}

/// Hands the translator's answer that a kernel observes its threadgroup partition to the reaper,
/// under the key digest `key` of its partial-threadgroups variant, as [`keep_translation`] does a
/// lowering.
pub(crate) fn keep_observer(core: &Core, key: &[u8]) {
    keep_translation(core, key, OBSERVES.to_vec());
}

/// What the reaper does next in the cache directory ([`Caches::next_change`]).
pub(crate) enum Change {
    /// Move or remove a file a lookup left ([`Store::tidy`]).
    Tidy,
    /// Write a lowering, refusal or record under its file name.
    Write(String, Vec<u8>),
}

/// The files waiting for the reaper to write them, in order: at most `bound` bytes of them, or one
/// file larger than that alone.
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
    /// The create call's time where the cache did not answer it, in nanoseconds.
    compiled: u64,
    _shared: RwLockReadGuard<'a, ()>,
    /// Held by the process's first creation: let go last.
    _first: Option<Alone<'static>>,
}

/// The process's first pipeline creation, which runs alone (the module's doc).
struct First {
    /// Whether a creation has ended.
    ended: AtomicBool,
    /// Held by a creation begun while none has ended.
    running: Mutex<()>,
}

/// The process's: a static, as what the driver sets up is the process's and not a device's. With
/// the first creation of the first device alone, a second device's ran at once with no fault.
static FIRST: First = First::new();

/// [`First::running`] held, and [`First::ended`] set once it is dropped.
struct Alone<'a> {
    ended: &'a AtomicBool,
    _running: MutexGuard<'a, ()>,
}

impl First {
    const fn new() -> First {
        First {
            ended: AtomicBool::new(false),
            running: Mutex::new(()),
        }
    }

    /// A creation's start: held by the first until it ends, and nothing for every later one, which
    /// waits here while the first runs, the wait counted
    /// (`Metrics::pipeline_cache_lock_wait_nanos`).
    fn enter(&self, counters: &Counters) -> Option<Alone<'_>> {
        if self.ended.load(SeqCst) {
            return None;
        }
        let running = match self.running.try_lock() {
            Ok(running) => running,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => waited(counters, || lock(&self.running)),
        };
        (!self.ended.load(SeqCst)).then_some(Alone {
            ended: &self.ended,
            _running: running,
        })
    }
}

/// Makes the process's next creation its first again, for a test.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn forget_the_first_creation() {
    FIRST.ended.store(false, SeqCst);
}

impl Drop for Alone<'_> {
    fn drop(&mut self) {
        self.ended.store(true, SeqCst);
    }
}

impl Creation<'_> {
    /// The cache to make the pipeline through; null where the driver made none.
    pub(crate) fn handle(&self) -> vk::PipelineCache {
        self.cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |cache| cache.0)
    }

    /// Ends the creation, whose call compiled for `nanos` nanoseconds: none where the cache
    /// answered it or it made nothing.
    pub(crate) fn end(mut self, nanos: u64) {
        self.compiled = nanos;
    }
}

impl Drop for Creation<'_> {
    fn drop(&mut self) {
        let caches = &self.core.caches;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        caches.sharing.fetch_sub(1, SeqCst);
        caches.unwritten.fetch_add(self.compiled, Relaxed);
        caches.created.fetch_max(host_time(), Relaxed);
        caches.creating.fetch_sub(1, SeqCst);
        // The first creation since the reaper's last look tells it to look again once creation
        // is quiet.
        if !caches.grown.swap(true, SeqCst) {
            self.core.reaper.poke();
        }
    }
}

/// A creation through `core`'s `VkPipelineCache`: where the reaper has not made the cache yet,
/// which it does first when it starts, the calling thread waits for it, and where the reaper's
/// look holds [`Caches::creations`], for that look; and while the process's first creation runs, for
/// that ([`First`]).
pub(crate) fn creation(core: &Core) -> Creation<'_> {
    let caches = &core.caches;
    caches.creating.fetch_add(1, SeqCst);
    let first = FIRST.enter(&core.counters);
    let shared = caches.share(&core.counters);
    let mut pipelines = lock(&caches.pipelines);
    while !pipelines.made {
        pipelines = (caches.made.wait(pipelines)).unwrap_or_else(PoisonError::into_inner);
    }
    if pipelines.seeding {
        // Through the empty cache: what it compiles is not in this run's blob.
        core.counters.count(Metric::CreationsBeforeSeed);
    }
    let cache = pipelines.current.clone();
    drop(pipelines);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    caches.shared_by_a_creation();
    Creation {
        core,
        cache,
        compiled: 0,
        _shared: shared,
        _first: first,
    }
}

/// `take`'s guard of a lock another holds: the wait for it counted.
fn waited<T>(counters: &Counters, take: impl FnOnce() -> T) -> T {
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
    /// A device's caches, in `dir` where there is one, the lowerings at most `cap` bytes; its
    /// removal thread counts in `counters`' thread gauge.
    pub(crate) fn new(dir: Option<&Path>, cap: u64, counters: &Counters) -> Caches {
        Caches {
            store: dir
                .map(|dir| Store::open(dir.to_owned(), cap, counters.clone(), Versions::BUILT)),
            dir: dir.map(Path::to_owned),
            blob: OnceLock::new(),
            header: OnceLock::new(),
            pipelines: Mutex::new(Pipelines {
                made: false,
                seeding: false,
                current: None,
                retired: Vec::new(),
                written: 0,
            }),
            made: Condvar::new(),
            creations: RwLock::new(()),
            creating: AtomicUsize::new(0),
            created: AtomicU64::new(0),
            grown: AtomicBool::new(false),
            unwritten: AtomicU64::new(0),
            late_room: AtomicU64::new(LATE_BYTES),
            bound: AtomicU64::new(PIPELINE_CACHE_BOUND),
            pending: Mutex::new(Pending::new(PENDING_BYTES)),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            writes_stalled: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            merged_live: AtomicUsize::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            merges_refused: AtomicBool::new(false),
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

    /// Makes the seed of the device made next on this thread wait before it takes the blob's
    /// cache, until its [`Caches::seed_hold`] is released, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_next_seed() {
        HOLD_NEXT_SEED.with(|hold| hold.set(true));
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

    /// The device's blob, where it has a cache directory and the reaper has seeded the cache.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn blob(&self) -> Option<&Path> {
        self.blob.get().map(PathBuf::as_path)
    }

    /// Keeps the lowerings waiting to be written in their queue, or lets the reaper take them, for
    /// a test: the reaper takes none while they are stalled, so the queue holds every one handed
    /// over. A test that lets them go pokes the reaper.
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

    /// Sets the cache's bound for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_bound(&self, bytes: u64) {
        self.bound.store(bytes, Relaxed);
    }

    /// Has the blob lack `compiled` nanoseconds of compile time, and creation quiet for all but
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

    /// The caches late writes merged into and have not destroyed.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn merged_live(&self) -> usize {
        self.merged_live.load(SeqCst)
    }

    /// The compile time the blob lacks, in nanoseconds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn unwritten(&self) -> u64 {
        self.unwritten.load(Relaxed)
    }

    /// Has the driver refuse a late write's merge, or take it again, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn refuse_merges(&self, refused: bool) {
        self.merges_refused.store(refused, Relaxed);
    }

    /// Sets the bytes late writes have left, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_late_room(&self, bytes: u64) {
        self.late_room.store(bytes, Relaxed);
    }

    /// The caches a fresh one replaced and the reaper has not destroyed yet.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn retired(&self) -> usize {
        lock(&self.pipelines).retired.len()
    }

    /// Whether the reaper has seeded the cache from the blob, or found none to take.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn is_seeded(&self) -> bool {
        self.seeded.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The current cache, held as a creation holds it, without counting as one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold(&self) -> Option<Arc<PipelineCache>> {
        lock(&self.pipelines).current.clone()
    }

    /// The current cache's data as the driver gives it, for a test; none where it made no cache.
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

    /// The reaper's looks at the cache, and the blob writes of its looks and of the drop.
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

    /// The pipeline cache header the device's driver writes ([`usable_header`]), once the reaper
    /// made the device's cache, which the calling thread waits for (microseconds, at the device's
    /// start); none where the driver writes none.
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

    /// The lowerings the record of the render content of descriptor key digest `content` and form
    /// `extended` ([`record_file`](Self::record_file)) names,
    /// where the store holds one that reads as its record ([`read_record`]); bytes that do not are
    /// removed, a miss.
    pub(crate) fn record(&self, content: &Hash256, extended: bool) -> Option<Lowerings> {
        let file = Caches::record_file(content, extended);
        (self.store.as_ref()?).get(&file, |bytes| read_record(bytes, content))
    }

    /// What `decode` makes of the bytes kept for a lowered kernel of key digest `key`, where they
    /// decode. A file that holds the translator's refusal, or its answer that the kernel observes
    /// its partition, is no lowering, and stays.
    pub(crate) fn translation<T>(
        &self,
        key: &[u8],
        decode: impl FnOnce(&[u8]) -> Option<T>,
    ) -> Option<T> {
        let file = Caches::translation_file(key);
        let refusal = |bytes: &[u8]| REFUSALS.iter().any(|&(_, marker)| marker == bytes);
        let kept = self.store.as_ref()?.get(&file, |bytes| match bytes {
            OBSERVES => Some(None),
            marker if refusal(marker) => Some(None),
            lowering => decode(lowering).map(Some),
        });
        kept.flatten()
    }

    /// Queues `bytes` for the reaper to write as `file`; false where the queue has no room
    /// ([`Pending::push`]).
    pub(crate) fn queue(&self, file: String, bytes: Vec<u8>) -> bool {
        lock(&self.pending).push(file, bytes)
    }

    /// What the reaper does next in the cache directory: the files lookups left, then a lowering,
    /// refusal or record. None while a test stalls the writes, which then stay in the queue.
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
        let (file, bytes) = lock(&self.pending).pop()?;
        Some(Change::Write(file, bytes))
    }

    /// On the reaper: makes `change`, then lists the names of a generation another store made
    /// young, where it found one.
    pub(crate) fn change(&self, change: Change, counters: &Counters) {
        let Some(store) = &self.store else {
            return;
        };
        match change {
            Change::Tidy => {
                store.tidy();
            }
            Change::Write(file, bytes) => {
                if store.put(&file, &bytes) {
                    counters.cache_written(bytes.len() as u64);
                }
            }
        }
        store.list();
    }

    /// Why the translator refused the lowering of key digest `key` on a device before, where it
    /// did: one lookup of its translation file, read only where its length is a marker's
    /// ([`REFUSALS`]).
    pub(crate) fn refused(&self, key: &[u8]) -> Option<VariantRefusal> {
        let store = self.store.as_ref()?;
        store.holds_one(&Caches::translation_file(key), &REFUSALS)
    }

    /// For the tests: the store on the cache directory, where there is one.
    #[cfg(test)]
    pub(crate) fn store_for_test(&self) -> Option<&Arc<Store>> {
        self.store.as_ref()
    }

    /// Whether the translator answered on a device before that the kernel whose
    /// partial-threadgroups variant has key digest `key` observes its threadgroup partition.
    pub(crate) fn observed(&self, key: &[u8]) -> bool {
        self.store
            .as_ref()
            .is_some_and(|store| store.holds(&Caches::translation_file(key), OBSERVES))
    }

    /// On the reaper, first: makes the device's `VkPipelineCache` empty, which creations waiting
    /// for a cache take at once, and reads the store's file names ([`Store::list`]); then, where the
    /// device has a blob that checks, whose data begins with the header the device's driver writes
    /// and that the driver takes, makes a cache from it and makes that the cache creations take
    /// from then on. A blob that is not taken is removed. So no creation waits for the blob's read or the driver's parse of it, which for a
    /// blob of 32 MiB take tens of milliseconds: a creation meanwhile goes through the empty
    /// cache, and what it compiles there is not in this run's blob.
    ///
    /// The blob is named by the whole header in hex ([`blob_name`]); before its read, the blobs
    /// past the [`BLOBS_KEPT`] most recently written are removed. A device whose cache data
    /// begins with no header ([`usable_header`]) keeps no blob: it reads none and writes none.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches.
    pub(crate) unsafe fn seed(&self, device: &ash::Device, counters: &Counters) {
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
        pipelines.written = size;
        pipelines.made = true;
        pipelines.seeding = self.dir.is_some() && header.is_some();
        drop(pipelines);
        self.made.notify_all();
        if let Some(store) = &self.store {
            store.list();
        }
        if let (Some(dir), Some(header)) = (&self.dir, header) {
            let name = blob_name(&header);
            prune_blobs(dir, &name);
            let path = dir.join(name);
            let file = read_whole(&path, None).ok().flatten();
            let data = (file.as_deref())
                .and_then(unframe)
                .filter(|data| data.starts_with(&header));
            // SAFETY: the data is what `vkGetPipelineCacheData` gave for a device of this header,
            // whole, as its length and checksum show.
            let seeded = data.and_then(|data| unsafe { make_cache(device, data) });
            match seeded {
                // SAFETY: the cache is the device's, and this thread's alone.
                Some(seeded) => unsafe { self.take_seeded(device, seeded, counters) },
                None if file.is_some() => {
                    let _ = fs::remove_file(&path);
                }
                None => {}
            }
            let _ = self.blob.set(path);
        }
        // Where no blob was taken, the empty cache stays the one creations take.
        lock(&self.pipelines).seeding = false;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.seeded
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Makes `seeded`, made from the blob, the cache creations take; the empty cache retires, and
    /// is destroyed once no creation holds it, with what creations compiled in it. `seeded`'s size
    /// is what the next write must grow past: the blob's.
    ///
    /// # Safety
    ///
    /// `seeded` is the device's, and no other thread holds it.
    unsafe fn take_seeded(
        &self,
        device: &ash::Device,
        seeded: vk::PipelineCache,
        counters: &Counters,
    ) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.seed_hold.pass();
        // SAFETY: the cache is the device's, and no creation takes it yet.
        let written = unsafe { data_size(device, seeded) };
        let mut pipelines = lock(&self.pipelines);
        let empty = pipelines.current.replace(Arc::new(PipelineCache(seeded)));
        pipelines.retired.extend(empty);
        pipelines.written = written;
        pipelines.seeding = false;
        drop(pipelines);
        counters.set(Gauge::PipelineCacheBytes, written);
        // SAFETY: the caller's contract.
        unsafe { self.reap(device) };
    }

    /// When the reaper is to look at the cache ([`Caches::look`]), at `now` in nanoseconds of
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

    /// When a late write is due: once no creation has ended for [`LATE_NANOS`], where the blob
    /// lacks [`LATE_COMPILED`] and late writes have bytes left. None while a creation runs, whose
    /// end wakes the reaper.
    fn late_in(&self, now: u64) -> Option<Duration> {
        let worth = self.unwritten.load(Relaxed) >= LATE_COMPILED
            && self.late_room.load(Relaxed) > 0
            && self.creating.load(SeqCst) == 0
            && self.blob_to_write().is_some();
        worth.then(|| self.quiet_in(LATE_NANOS, now))
    }

    /// Takes a late write of `size` bytes from what late writes have left, where it fits; where it
    /// does not, no later one is asked for.
    fn take_late(&self, size: u64) -> bool {
        let left = self.late_room.load(Relaxed).checked_sub(size);
        self.late_room.store(left.unwrap_or(0), Relaxed);
        left.is_some()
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
    /// try, so the reaper never waits for a creation.
    fn alone(&self) -> Option<RwLockWriteGuard<'_, ()>> {
        match self.creations.try_write() {
            Ok(alone) => Some(alone),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// On the reaper, creation quiet: where no creation began since, holds [`Caches::creations`]
    /// exclusive while it reads the cache's size, and past the bound starts a fresh cache, else
    /// reads its data where it at least doubled since the last write or a late write is due
    /// ([`Caches::late_in`]); then lets creations go on, writes the blob, and destroys each replaced
    /// cache no creation holds. Where
    /// a creation began since creation was quiet, the look is skipped and counted
    /// (`Metrics::pipeline_cache_looks_skipped`), and the reaper looks again once creation is quiet
    /// again.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches.
    pub(crate) unsafe fn look(&self, device: &ash::Device, counters: &Counters) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.look_hold.pass();
        let Some(alone) = self.alone() else {
            counters.pipeline_cache_look_skipped();
            return;
        };
        self.grown.store(false, SeqCst);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.held_alone(true);
        // SAFETY: the caller's contract; no creation runs while `alone` is held.
        let write = unsafe { self.look_alone(device, counters) };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.held_alone(false);
        drop(alone);
        if let Some((path, grown, size)) = write {
            let data = match grown {
                Grown::Data(data) => Some(data),
                // SAFETY: the look's own cache, of the device.
                Grown::Merged(merged) => unsafe { self.take_data(device, merged) },
            };
            match data {
                Some(data) => self.write(path, &data, size, counters),
                None => counters.count(Metric::PipelineCacheWritesSkipped),
            }
        }
        // SAFETY: the caller's contract.
        unsafe { self.reap(device) };
        // Counted once the look's effects are in place, so a test that waits for it sees them.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.looks
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// The work of [`Caches::look`] while it holds [`Caches::creations`] exclusive: the blob, what
    /// to write it from and the cache's size, where the look writes. A late write whose merge the
    /// driver refuses, out of memory, is skipped and counted.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches, and no creation runs.
    unsafe fn look_alone(
        &self,
        device: &ash::Device,
        counters: &Counters,
    ) -> Option<(&Path, Grown, u64)> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.alone_hold.pass();
        let late = self.late_in(host_time()) == Some(Duration::ZERO);
        if late {
            // Whatever the look finds, so the reaper wakes for it once.
            self.unwritten.store(0, Relaxed);
        }
        let current = lock(&self.pipelines).current.clone()?;
        // SAFETY: the cache is the device's.
        let size = unsafe { data_size(device, current.0) };
        counters.set(Gauge::PipelineCacheBytes, size);
        if size > self.bound.load(Relaxed) {
            // SAFETY: no data.
            let fresh = unsafe { make_cache(device, &[]) }?;
            // SAFETY: the cache is the device's.
            let fresh_size = unsafe { data_size(device, fresh) };
            let mut pipelines = lock(&self.pipelines);
            let old = pipelines.current.replace(Arc::new(PipelineCache(fresh)));
            pipelines.retired.extend(old);
            pipelines.written = fresh_size;
            drop(pipelines);
            self.unwritten.store(0, Relaxed);
            counters.set(Gauge::PipelineCacheBytes, fresh_size);
            counters.count(Metric::PipelineCachesReplaced);
            return None;
        }
        let written = lock(&self.pipelines).written;
        let path = self.blob_to_write()?;
        let doubled = size > written && size >= written.saturating_mul(2);
        if !doubled && !(late && size > written && self.take_late(size)) {
            return None;
        }
        self.unwritten.store(0, Relaxed);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        counters.read_cache_data();
        if !doubled {
            // SAFETY: the cache is the device's.
            let merged = unsafe { self.merged(device, current.0) };
            if merged.is_none() {
                counters.count(Metric::PipelineCacheWritesSkipped);
            }
            return Some((path, Grown::Merged(merged?), size));
        }
        // SAFETY: the cache is the device's.
        let data = unsafe { device.get_pipeline_cache_data(current.0) }.ok()?;
        Some((path, Grown::Data(data), size))
    }

    /// A new cache that `current` is merged into; none where the driver refuses either call.
    ///
    /// # Safety
    ///
    /// `current` is `device`'s.
    unsafe fn merged(
        &self,
        device: &ash::Device,
        current: vk::PipelineCache,
    ) -> Option<vk::PipelineCache> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self.merges_refused.load(Relaxed) {
            return None;
        }
        // SAFETY: no data.
        let merged = unsafe { make_cache(device, &[]) }?;
        // SAFETY: the caches are the device's, and no other thread has the new one.
        if unsafe { device.merge_pipeline_caches(merged, &[current]) }.is_err() {
            // SAFETY: nothing uses it.
            unsafe { device.destroy_pipeline_cache(merged, None) };
            return None;
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.merged_live.fetch_add(1, SeqCst);
        Some(merged)
    }

    /// The data of `merged`, a cache [`Caches::merged`] made, which is destroyed; none where the
    /// driver gives none.
    ///
    /// # Safety
    ///
    /// `merged` is `device`'s, and nothing else uses it.
    unsafe fn take_data(&self, device: &ash::Device, merged: vk::PipelineCache) -> Option<Vec<u8>> {
        // SAFETY: the caller's contract.
        let data = unsafe { device.get_pipeline_cache_data(merged) }.ok();
        // SAFETY: the caller's contract.
        unsafe { device.destroy_pipeline_cache(merged, None) };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.merged_live.fetch_sub(1, SeqCst);
        data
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

    /// The device's blob, where it keeps one and its directory is writable.
    fn blob_to_write(&self) -> Option<&Path> {
        let path = self.blob.get()?;
        let store = self.store.as_ref()?;
        store.writable().then_some(path.as_path())
    }

    /// Writes `data`, the cache's data the driver gave at size `size`, over the device's blob at
    /// `path`, where it is within the bound; past it, the write is skipped and counted, and `size`
    /// kept as the last written, so a later write of the same data (the drop's after the reaper's
    /// last write) is neither read nor counted again.
    fn write(&self, path: &Path, data: &[u8], size: u64, counters: &Counters) {
        let len = data.len() as u64;
        if len > self.bound.load(Relaxed) {
            counters.count(Metric::PipelineCacheWritesSkipped);
            lock(&self.pipelines).written = size;
            return;
        }
        if write_whole(path, &[&frame(data), data]).is_ok() {
            counters.cache_written(24 + len);
            lock(&self.pipelines).written = size;
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            self.writes
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// At the device's teardown, once nothing writes to the store: waits for its removal thread.
    pub(crate) fn join_removal(&self) {
        if let Some(store) = &self.store {
            store.join_removal();
        }
    }

    /// At the reaper's end, a quiesce's or the device's teardown: writes the blob where the
    /// cache's size changed since the last write, so a process that ends after a quiesce, with no
    /// drop, keeps what it made. A creation still running holds it: it tries for
    /// [`Caches::creations`] each [`LAST_WRITE_STEP`] until `until`, and with no `until` until the
    /// creation ends. It begins no write past `until`: where `until` has passed before it takes
    /// the lock, or before it reads the cache's data, the write is skipped and counted
    /// (`Metrics::pipeline_cache_writes_skipped`), the cache's size unread before the lock; a
    /// write begun runs to its end. It waits for no GPU work: a creation compiles on the CPU, and
    /// reading a cache's data waits for nothing the GPU does.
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
        let Some(path) = self.blob_to_write() else {
            return;
        };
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
        let (current, written) = {
            let pipelines = lock(&self.pipelines);
            (pipelines.current.clone(), pipelines.written)
        };
        let Some(current) = current else {
            return;
        };
        // SAFETY: the cache is the device's, and no creation runs while `alone` is held.
        let size = unsafe { data_size(device, current.0) };
        if size == written {
            return;
        }
        if past() {
            counters.count(Metric::PipelineCacheWritesSkipped);
            return;
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        counters.read_cache_data();
        // SAFETY: as above.
        let data = unsafe { device.get_pipeline_cache_data(current.0) };
        drop(alone);
        if let Ok(data) = data {
            self.write(path, &data, size, counters);
        }
    }

    /// At the device's drop, no creation running: writes the blob where the cache's data changed
    /// since the last write; then destroys every cache.
    ///
    /// # Safety
    ///
    /// `device` is the device of the caches, and no creation runs.
    pub(crate) unsafe fn close(&self, device: &ash::Device, counters: &Counters) {
        let (current, written) = {
            let mut pipelines = lock(&self.pipelines);
            (pipelines.current.take(), pipelines.written)
        };
        if let Some(current) = &current {
            // SAFETY: the cache is the device's.
            let size = unsafe { data_size(device, current.0) };
            if let Some(path) = self.blob_to_write().filter(|_| size != written) {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                counters.read_cache_data();
                // SAFETY: the cache is the device's.
                if let Ok(data) = unsafe { device.get_pipeline_cache_data(current.0) } {
                    self.write(path, &data, size, counters);
                }
            }
        }
        let mut pipelines = lock(&self.pipelines);
        // SAFETY: the caches are the device's, and no creation runs.
        unsafe { destroy(device, pipelines.retired.drain(..).chain(current)) };
        counters.set(Gauge::PipelineCacheBytes, 0);
    }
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
