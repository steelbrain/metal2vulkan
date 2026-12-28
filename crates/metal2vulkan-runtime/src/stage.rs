//! Kernels past the stage bound: compiled in the consumer's helper process, created here from the
//! helper's cache data alone, never compiled in this process.
//!
//! A kernel whose module weighs more than `metal2vulkan::pipeline::COMPILED_STAGE_WEIGHT`
//! (`ModuleStats::entry_weight`) is one whose compile may take the host's memory, so the process
//! that runs the program never compiles it. Each of its `VkPipeline`s is made from a
//! `VkPipelineCache` made of that pipeline's own entry in the cache directory alone, with
//! `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` ([`made`]), and the cache destroyed
//! once the create returns: the device's own pipeline cache and its files never hold it. The kernel
//! keeps its module's words and no shader module: each such create is of a shader module made of
//! the words specialized for it alone ([`Create::specialize`]), destroyed with the cache, as Vulkan
//! lets a module go while pipelines made of it are in use, and two makes of one kernel's
//! pipelines at once each make their own. A request carries those words, and the helper compiles
//! them as they are.
//! Where the directory holds no entry for the pipeline, the make (or the dispatch, or
//! [`ComputePipelineState::prepare_dispatch`](crate::ComputePipelineState::prepare_dispatch)) is
//! refused with [`Error::StageUnfilled`], carrying a [`StageRequest`]: the consumer runs its helper
//! process, hands its pipes to [`Device::fill_stage`], which keeps the helper's cache data as the
//! entry, and makes again. The helper's main is [`serve_stage`]. The runtime starts, caps, times
//! and kills no process: the consumer owns the helper, and [`Device::record_stage_breach`] keeps
//! what it ended one for.
//!
//! A kernel that reaches a texture buffer on a device that holds a format of them as words has two
//! pipelines at each specialization, the plain one and its words twin, made in one make
//! (`crate::pipeline::Twins`). They are one entry and one request, which carries the words of both:
//! the helper compiles both through one cache, and each of the two creates is through a cache made
//! of that entry.
//!
//! **The entry.** One file per pipeline, a words twin in its plain one's, under `stages/` in the
//! cache directory, named by the hex of the pipeline's stage key: a digest of [`KEY_VERSION`], the device's pipeline cache header, the
//! device's enables ([`Core::enables`], which leaves out the extensions that only number a present
//! or wait for one), the module's words, its entry point, stage flags, pinned subgroup size,
//! whether it reads set 2 (the second-plane array, `Core::planes_layout`), specialization and
//! whether it has a words twin. It holds, framed (magic, length, checksum), the key
//! again and either the pipeline's cache data, as the helper's `vkGetPipelineCacheData` gave it, or a breach:
//! what the helper's compile met ([`StageBreach`]). A file that does not check, names another key,
//! or holds data that does not begin with the device's header is a miss and is removed. A device's
//! first make from an entry has the cache thread set the file's modification time ([`Used`]), so no
//! make waits for a file opened to write; each write removes the entries past [`STAGE_BOUNDS`],
//! oldest use first, and the temporary files over a minute old that writes cut short left. An entry
//! a consumer had filled as a guess, before the program asked for its pipeline
//! ([`Device::fill_guessed_stage`]), is written with a time [`GUESS_AGE`] back, so every guess no
//! make has used goes before any used entry, the oldest guess first; the first hit makes it a used
//! entry as any other. Nothing of an entry stays in memory past the call that reads or writes it,
//! but for a fill's data the directory did not take, as on a full disk: the device holds the last
//! [`UNWRITTEN`] of those ([`Unwritten`]), and each make from one tries the directory again.
//!
//! **A breach is final for its driver.** An entry that holds a breach refuses the pipeline
//! ([`Gap::StageSize`]) with no helper asked again. The key holds the driver's
//! header, so a new driver version asks again. A [`StageBreach::Time`] or [`StageBreach::Ended`]
//! entry holds the count of the device lives that met either, 1 or 2, and the last of them
//! ([`life`]), as the host's state can cause both: kept in one life, it refuses in that life alone, and
//! a later life's make is a miss that keeps it, so the consumer's helper is asked once more; kept
//! in a second life too, it refuses in every life. A fill takes its place, and so clears the
//! count. One of another format, as one kept before the count, is a miss and removed. A
//! [`StageBreach::Memory`] entry also holds the
//! memory ceiling of the consumer's helper it was kept under
//! ([`DeviceOptions::stage_memory_ceiling`]), 0 where it holds the breach's byte alone: on a
//! device given a higher ceiling it is a miss, and removed. A [`StageBreach::Ended`] entry, a
//! helper that ended before its reply with no end of the consumer's, also holds the
//! [`HELPER_VERSION`] it was kept under: under a later version it is a miss, and removed.
//!
//! **A compile-required answer is the device's own.** Where the driver answers compile-required for
//! an entry's cache data, the make is refused ([`StageBreach::CompileRequired`]) and the entry
//! stays as it is, as the cause may be what the process has loaded and not the data. The device
//! holds the pipeline's key ([`Unloaded`]) and refuses its later makes with no entry read and no
//! create; another device tries the entry again. No helper is asked for it, as the entry stands.
//!
//! **What the host caused is no breach.** A compile that ends out of host memory, out of device
//! memory or with the device lost ([`of_the_host`]) says nothing of the kernel: nothing is kept of
//! it, and the next make asks for a fill again.
//!
//! **The wire.** [`Device::fill_stage`] writes one request frame to the helper and reads one reply
//! frame back: each the magic `m2vstage`, the wire version, the payload's length and its checksum,
//! then the payload. A reply of another wire version is [`StageFill::Version`].

use crate::bound::Size;
use crate::cache::{
    checksum, frame, hex, is_stale_temp, read_whole, unframe, write_whole, write_whole_as_of,
};
use crate::counters::{Gauge, Metric, Origin};
use crate::device::{Core, Device, DeviceOptions};
use crate::error::{Error, Gap, StageGap};
use crate::fault::PipelinePart;
use crate::instance::Instance;
use crate::pipeline::{timed_creation, Created};
use crate::times::host_time;
use ash::vk;
use metal2vulkan::pipeline::specialize;
use sha2::{Digest, Sha256};
use std::ffi::{CStr, CString};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

/// The bytes and the entries the `stages/` directory holds at most: 256 MiB and 256 entries. The
/// bytes bound the disk: 35 entries of 7,594,869 bytes of data, the largest measured (an RTX 2080's,
/// NVIDIA 620.70.06). The count bounds the files a write lists where they are small, a breach's
/// entry being at most 72 bytes.
pub(crate) const STAGE_BOUNDS: StageBounds = StageBounds {
    bytes: 256 << 20,
    entries: 256,
};

/// How far back a guess's entry is dated as it is written ([`keep`]): 30 years, longer than
/// any entry has gone unused, and, from any date after 2009, a time every file system can hold (FAT's
/// begin with 1980).
pub(crate) const GUESS_AGE: Duration = Duration::from_secs(30 * 365 * 24 * 60 * 60);

/// The fills' data a device holds that its cache directory did not take: 4, about 30 MB at the
/// largest entry measured ([`STAGE_BOUNDS`]).
pub(crate) const UNWRITTEN: usize = 4;

/// The data of a device's last [`UNWRITTEN`] fills whose entry its cache directory did not take,
/// by stage key, the oldest first: a compile that took minutes is not thrown away for a full disk.
#[derive(Default)]
pub(crate) struct Unwritten(Mutex<Vec<([u8; 32], Vec<u8>)>>);

impl Unwritten {
    /// Holds `data` as key `key`'s, in the place of one held before, and drops the oldest past the
    /// bound.
    pub(crate) fn hold(&self, key: &[u8; 32], data: Vec<u8>) {
        let mut held = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        held.retain(|(of, _)| of != key);
        held.push((*key, data));
        let past = held.len().saturating_sub(UNWRITTEN);
        held.drain(..past);
    }

    /// Holds `data` as key `key`'s where there is room and none is held for it, as the first to go:
    /// a guess drops no fill that was asked for.
    pub(crate) fn hold_guess(&self, key: &[u8; 32], data: Vec<u8>) {
        let mut held = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if held.len() < UNWRITTEN && held.iter().all(|(of, _)| of != key) {
            held.insert(0, (*key, data));
        }
    }

    /// Key `key`'s data, where it is held.
    pub(crate) fn get(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        let held = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        (held.iter().find(|(of, _)| of == key)).map(|(_, data)| data.clone())
    }

    /// Lets go of key `key`'s data: the directory took it, or it makes no pipeline.
    pub(crate) fn forget(&self, key: &[u8; 32]) {
        let mut held = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        held.retain(|(of, _)| of != key);
    }
}

/// The keys of the pipelines whose entry's data the driver answered compile-required for on a
/// device, the last 256 of them, as many as the directory holds entries: their makes there are
/// refused at once (the module docs).
#[derive(Default)]
pub(crate) struct Unloaded(Mutex<Vec<[u8; 32]>>);

impl Unloaded {
    /// Keeps `key`, and drops the oldest past the bound.
    pub(crate) fn keep(&self, key: &[u8; 32]) {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        kept.retain(|of| of != key);
        kept.push(*key);
        let past = kept.len().saturating_sub(STAGE_BOUNDS.entries);
        kept.drain(..past);
    }

    /// Whether `key` is kept.
    pub(crate) fn holds(&self, key: &[u8; 32]) -> bool {
        let kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        kept.contains(key)
    }
}

/// The entries a device's makes used, whose files' last use the cache thread marks ([`mark_used`]),
/// each once: the last 256 of them, as many as the directory holds.
#[derive(Default)]
pub(crate) struct Used(Mutex<Uses>);

#[derive(Default)]
struct Uses {
    /// The keys handed to the cache thread, the oldest first.
    marked: Vec<[u8; 32]>,
    /// Those among them it has yet to mark.
    waiting: Vec<[u8; 32]>,
}

impl Used {
    /// Hands the cache thread `key`'s entry to mark, where this device's makes had not used it:
    /// whether it did, and the caller then wakes the cache thread.
    pub(crate) fn used(&self, key: &[u8; 32]) -> bool {
        let mut uses = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if uses.marked.contains(key) {
            return false;
        }
        uses.marked.push(*key);
        uses.waiting.push(*key);
        if uses.marked.len() > STAGE_BOUNDS.entries {
            let oldest = uses.marked.remove(0);
            uses.waiting.retain(|key| *key != oldest);
        }
        true
    }

    /// The first key the cache thread has yet to mark, taken off the list.
    pub(crate) fn next(&self) -> Option<[u8; 32]> {
        let mut uses = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        (!uses.waiting.is_empty()).then(|| uses.waiting.remove(0))
    }
}

/// Marks key `key`'s entry in `dir` used now, where the directory holds it still.
pub(crate) fn mark_used(dir: &Path, key: &[u8; 32]) {
    let file = File::options().write(true).open(dir.join(hex(key)));
    let _ = file.and_then(|file| file.set_modified(SystemTime::now()));
}

/// Whether the program asked for the pipeline an entry is kept for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    /// A make of the program was refused for want of the entry.
    Asked,
    /// The consumer guessed that one will be ([`Device::fill_guessed_stage`]).
    Guessed,
}

/// The bounds of the `stages/` directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageBounds {
    pub(crate) bytes: u64,
    pub(crate) entries: usize,
}

/// The directory of the entries, under the cache directory.
pub(crate) const STAGES: &str = "stages";
/// The first bytes of a frame on the wire.
const WIRE: &[u8; 8] = b"m2vstage";
/// The wire's version: a frame of another is not read.
const WIRE_VERSION: u32 = 6;
/// The version of what a stage key means, which every key holds: a bump makes every entry kept
/// before a miss, whose pipeline a helper compiles again.
const KEY_VERSION: u32 = 4;
/// The longest payload a frame is read with.
const MAX_PAYLOAD: u64 = 1 << 30;
/// An entry's kinds, after its key.
const DATA: u8 = 0;
const BREACH: u8 = 1;
/// A reply's statuses.
const DONE: u32 = 0;
const COMPILE: u32 = 1;
const NO_DEVICE: u32 = 2;
const ENABLES: u32 = 3;
/// The version of the helper's own code ([`serve_stage`] and what it runs in this module: `serve`,
/// `compile`, `read_request`), which a [`StageBreach::Ended`] entry holds: one kept under a lower
/// version is a miss and removed, so a fix of ours to a helper that ended asks the helper again.
/// Bump it with every change to that code that changes what the helper does; a driver's fix needs
/// none, as the stage key holds the driver's header.
pub(crate) const HELPER_VERSION: u32 = 7;

/// The format of the record of a breach's device lives ([`Met`]), which ends a
/// [`StageBreach::Time`] or [`StageBreach::Ended`] entry: this version, the count of the lives and
/// the last of them. An entry of either without a record of this format, as one kept before the
/// count, which refused in every life, is a miss and removed.
const MET_FORMAT: u8 = 2;

/// A new device life's id, kept with a breach that counts its lives ([`Met`]): the hash of the
/// process's id and the host's time under a hasher of fresh random keys, so two lives' ids differ.
pub(crate) fn life() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(std::process::id());
    h.write_u64(host_time());
    h.finish()
}

/// No Metal counterpart: what ended a helper's compile of a kernel past the stage bound, kept as
/// the pipeline's entry ([`Device::record_stage_breach`], [`Device::fill_stage`]) so its makes are
/// refused ([`Gap::StageSize`]) with no helper asked again, until the driver's version changes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageBreach {
    /// The helper passed the memory cap the consumer gave it. Kept with the device's
    /// [`DeviceOptions::stage_memory_ceiling`], and refuses only on a device given that ceiling
    /// or a lower one: one given a higher ceiling asks the helper again.
    Memory,
    /// The helper passed the time the consumer gave it. Kept with the count of the device lives
    /// that met it or a [`StageBreach::Ended`]: the first refuses only in its own device's life,
    /// and a later device (a [`Device`] made after that one) asks the helper once more; a second,
    /// in another life, refuses in every life. A fill after the first takes its place, and clears the count.
    Time,
    /// The driver failed the helper's compile (`vkCreateComputePipelines` answered an error other
    /// than out of host memory, out of device memory or device lost, of which nothing is kept).
    Compile,
    /// The driver answered compile-required for the helper's cache data
    /// (`VK_PIPELINE_COMPILE_REQUIRED`): it would compile again in this process. No entry holds
    /// it: the data stays, this device refuses the pipeline's later makes at once, and another
    /// one tries the data again.
    CompileRequired,
    /// No Metal counterpart, as Metal compiles in its own compiler service: the helper ended
    /// before its whole reply ([`StageFill::Ended`]) and the consumer did not end it (no cap, no
    /// time limit, no cancel), as a helper whose driver faults in the compile does, or
    /// faults on an allocation the host refused it. Kept with the count of the device lives that met it or a
    /// [`StageBreach::Time`], as that one is: a first refuses in its own device's life alone, a
    /// second in every life. Kept too with the version of the runtime's helper code it ended
    /// under: a later runtime whose helper code changed asks the helper again.
    Ended,
}

impl StageBreach {
    /// The breaches an entry holds.
    const KEPT: [StageBreach; 4] = [
        StageBreach::Memory,
        StageBreach::Time,
        StageBreach::Compile,
        StageBreach::Ended,
    ];

    /// Its byte in an entry. 2 was [`StageBreach::Compile`]'s while every result was kept, those
    /// the host caused too, and 3 is [`StageBreach::CompileRequired`]'s, kept while one answer
    /// refused in every life, so an entry of either is one of no breach: a miss, and removed.
    fn byte(self) -> u8 {
        match self {
            StageBreach::Memory => 0,
            StageBreach::Time => 1,
            StageBreach::CompileRequired => 3,
            StageBreach::Ended => 4,
            StageBreach::Compile => 5,
        }
    }

    /// The breach of the byte `byte`, where it is one's.
    fn of_byte(byte: u8) -> Option<StageBreach> {
        (StageBreach::KEPT.into_iter()).find(|breach| breach.byte() == byte)
    }

    /// Whether its entry counts the device lives that met it ([`Met`]).
    fn counts_lives(self) -> bool {
        matches!(self, StageBreach::Time | StageBreach::Ended)
    }
}

/// Whether `result`, of a helper's failed compile, is the host's or the device's state and not the
/// driver's answer to the kernel: of such a one no breach is kept, so a later make asks for a fill
/// again.
pub(crate) fn of_the_host(result: vk::Result) -> bool {
    matches!(
        result,
        vk::Result::ERROR_OUT_OF_HOST_MEMORY
            | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | vk::Result::ERROR_DEVICE_LOST
    )
}

/// No Metal counterpart: the helper's own times in one fill ([`Device::fill_stage`]), from its
/// host clock, for the consumer to log beside its own (the helper's start, the wait on its pipe).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageSpans {
    /// The helper's device creation ([`Device::new`]), in nanoseconds.
    pub device_nanos: u64,
    /// The helper's compile: its `vkCreateComputePipelines` call, or its two where the pipeline has
    /// a words twin, through an empty `VkPipelineCache`, in nanoseconds.
    pub compile_nanos: u64,
}

/// No Metal counterpart: why [`Device::fill_stage`] kept no cache data. Only
/// [`StageFill::Compile`] is kept, as a breach, and not for a result the host caused.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageFill {
    /// The helper's reply did not come whole: it ended, was killed (a cap, a time limit, a
    /// cancel) or closed its pipes first. Nothing is kept; the consumer keeps the end with
    /// [`Device::record_stage_breach`]: a cap's as [`StageBreach::Memory`], a time limit's as
    /// [`StageBreach::Time`], and the helper's own end, one the consumer did not cause, as
    /// [`StageBreach::Ended`]. A cancel keeps nothing.
    Ended,
    /// The helper speaks another wire version: a helper of another build of the runtime.
    Version,
    /// The helper found no device of the request's `deviceUUID` and `driverUUID`, could not open
    /// it, or gave cache data of another driver's header.
    NoDevice,
    /// The helper's device enabled other extensions or features than this one: it was opened
    /// with other [`DeviceOptions`].
    Enables,
    /// The driver failed the helper's compile with this result; kept as
    /// [`StageBreach::Compile`], but for `ERROR_OUT_OF_HOST_MEMORY`,
    /// `ERROR_OUT_OF_DEVICE_MEMORY` and `ERROR_DEVICE_LOST`: they say nothing of the kernel, so
    /// nothing is kept, and the pipeline's next make asks for a fill again
    /// ([`Error::StageUnfilled`]). A consumer that asks at most once in its run bounds the asks.
    Compile(vk::Result),
    /// The device has no cache directory, so its makes of the pipeline are refused
    /// ([`StageGap::NoCacheDirectory`]). A directory that takes no entry is not this:
    /// the fill holds, on this device alone (`Metrics::stage_fills_unwritten`).
    Unkept,
}

impl fmt::Display for StageFill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StageFill::Ended => f.write_str("the helper ended before its reply"),
            StageFill::Version => f.write_str("the helper speaks another wire version"),
            StageFill::NoDevice => f.write_str("the helper opened no device of the request's"),
            StageFill::Enables => f.write_str("the helper's device enabled other features"),
            StageFill::Compile(result) => write!(f, "the helper's compile failed: {result}"),
            StageFill::Unkept => f.write_str("the device has no cache directory"),
        }
    }
}

/// A kernel's module past the stage bound, kept with its kernel in place of a shader module: the
/// words each make of its `VkPipeline`s makes a shader module of its own from ([`made`]), and
/// that a request carries.
pub(crate) struct Heavy {
    /// The module's entry weight.
    weight: u64,
    pub(crate) words: Arc<[u32]>,
    /// The digest of the words, which every stage key holds.
    digest: [u8; 32],
}

/// The entry weight past which a kernel is compiled only in the consumer's helper: the translator's
/// `COMPILED_STAGE_WEIGHT`, or, in a device test, one the test sets (`TEST_BOUND`), so a small
/// kernel passes it. A render stage is weighed against [`RENDER_STAGE_WEIGHT`].
pub(crate) fn bound() -> u64 {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if let Some(bound) =
        std::num::NonZeroU64::new(TEST_BOUND.load(std::sync::atomic::Ordering::Relaxed))
    {
        return bound.get();
    }
    metal2vulkan::pipeline::COMPILED_STAGE_WEIGHT
}

/// The heaviest entry weight of a render pipeline's stage this process makes: no helper compiles a
/// render stage, so one that weighs more is refused (`Gap::StageSize`, `StageGap::RenderStage`),
/// and one at or under it compiles in this process with no cap, past the kernels' [`bound`] too.
/// The two numbers measure two things: where a kernel leaves this process, and where a render
/// stage is refused because nothing else can compile it. They are one number again when a helper
/// compiles render stages. Measured cold and alone in a process of its own, the heaviest render
/// stage of a real program, of entry weight 35,063 beside a vertex stage of 431 (39,424 as
/// lavapipe's profile weighs it), grew the process by 316 MiB in 3.8 s on ANV (Mesa 26.2.6, the
/// Iris Xe of RPL-P); no render stage between 39,424 and this weight is measured.
pub(crate) const RENDER_STAGE_WEIGHT: u64 = 99_109;

/// The stage bound a device test sets; none where zero ([`bound`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) static TEST_BOUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Heavy {
    /// The module of `stage` where it weighs more than the stage bound ([`bound`]).
    pub(crate) fn of(stage: &metal2vulkan::pipeline::StageModule) -> Option<Heavy> {
        let weight = stage.stats.entry_weight;
        (weight > bound()).then(|| Heavy {
            weight,
            words: Arc::clone(&stage.spirv),
            digest: words_digest(&stage.spirv),
        })
    }
}

/// What a compute `VkPipeline`'s create gives its one stage besides the module.
pub(crate) struct Create<'a> {
    pub(crate) entry: &'a CStr,
    pub(crate) flags: vk::PipelineShaderStageCreateFlags,
    pub(crate) subgroup: Option<u32>,
    /// Whether the module reads set 2, the second-plane array: its pipeline is made with the
    /// device's second layout (`Core::planes_layout`).
    pub(crate) planes: bool,
    /// The size of set 0 in its pipeline's layout (`Core::kernel_layout`).
    pub(crate) size: Size,
    /// The specialization constants' ids, each 4 bytes of `data` in order: what the module is
    /// specialized with ([`Create::specialize`]).
    pub(crate) ids: &'a [u32],
    pub(crate) data: &'a [u8],
}

impl Create<'_> {
    /// `words`, the translator's module, with each specialization constant the fixed constant of
    /// its value here (`metal2vulkan::pipeline::specialize`): the words a shader module of the
    /// create is made of, so no driver is handed a specialization constant, and a kernel's
    /// workgroup size is its entry point's `LocalSize` literals.
    pub(crate) fn specialize(&self, words: &[u32]) -> Result<Vec<u32>, Error> {
        let (data, _) = self.data.as_chunks::<4>();
        let values: Vec<(u32, u64)> = (self.ids.iter().zip(data))
            .map(|(&id, bytes)| (id, u64::from(u32::from_ne_bytes(*bytes))))
            .collect();
        specialize(words, &values).map_err(Error::translation)
    }
}

/// No Metal counterpart: a `VkPipeline` of a kernel past the stage bound whose cache data the
/// device's cache directory does not hold ([`Error::StageUnfilled`]): what the consumer's helper
/// compiles ([`Device::fill_stage`]). Requests of one pipeline compare equal, so a consumer runs
/// one helper for them. A make of two pipelines, a kernel's and its words twin
/// ([`Gauges::word_pipelines`](crate::Gauges::word_pipelines)), is one request of both.
#[derive(Clone)]
pub struct StageRequest(Arc<Request>);

/// What a request holds.
struct Request {
    key: [u8; 32],
    weight: u64,
    header: [u8; 32],
    uuids: [[u8; 16]; 2],
    enables: [u8; 32],
    /// The module's words specialized for the pipeline ([`Create::specialize`]).
    words: Arc<[u32]>,
    /// Its words specialized for the pipeline's words twin; empty where it has none.
    twin: Arc<[u32]>,
    entry: CString,
    flags: u32,
    subgroup: Option<u32>,
    planes: bool,
    size: Size,
}

impl StageRequest {
    /// The module's entry weight (`ModuleStats::entry_weight`), past the compiled stage bound.
    pub fn weight(&self) -> u64 {
        self.0.weight
    }
}

impl PartialEq for StageRequest {
    fn eq(&self, other: &StageRequest) -> bool {
        self.0.key == other.0.key
    }
}

impl Eq for StageRequest {}

impl std::hash::Hash for StageRequest {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.key.hash(state);
    }
}

impl fmt::Debug for StageRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageRequest")
            .field("key", &hex(&self.0.key))
            .field("weight", &self.0.weight)
            .finish()
    }
}

/// The SHA-256 of `words`' bytes, each word least significant byte first, read a page at a time,
/// so no copy of the module is made.
fn words_digest(words: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut page = [0u8; 4096];
    for chunk in words.chunks(page.len() / 4) {
        for (bytes, word) in page.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            *bytes = word.to_le_bytes();
        }
        h.update(&page[..chunk.len() * 4]);
    }
    h.finalize().into()
}

/// The `deviceUUID` and `driverUUID` of `physical`.
pub(crate) fn uuids(instance: &ash::Instance, physical: vk::PhysicalDevice) -> [[u8; 16]; 2] {
    let mut ids = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
    // SAFETY: the instance listed the device, at the floor's Vulkan 1.3, which defines the
    // structure.
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    [ids.device_uuid, ids.driver_uuid]
}

/// The stage key of a pipeline of `heavy` made with `create`, its plain one's where it has a words
/// twin (`twin`), on a device of `header` and `enables` (the module docs).
fn key(
    header: &[u8; 32],
    enables: &[u8; 32],
    heavy: &Heavy,
    (create, twin): (&Create<'_>, bool),
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(WIRE);
    h.update(KEY_VERSION.to_le_bytes());
    h.update(header);
    h.update(enables);
    h.update(heavy.digest);
    let entry = create.entry.to_bytes();
    h.update((entry.len() as u64).to_le_bytes());
    h.update(entry);
    h.update(create.flags.as_raw().to_le_bytes());
    h.update(create.subgroup.unwrap_or(0).to_le_bytes());
    h.update([create.size.word(create.planes)]);
    h.update((create.ids.len() as u64).to_le_bytes());
    for id in create.ids {
        h.update(id.to_le_bytes());
    }
    h.update(create.data);
    // Nothing for a pipeline without one, so the entries kept before twins had one key hold.
    if twin {
        h.update(b"twin");
    }
    h.finalize().into()
}

/// The refusal of a pipeline of `weight` for `cause`.
fn gap(weight: u64, cause: StageGap) -> Error {
    Error::Unsupported(Gap::StageSize { weight, cause })
}

/// A compute `VkPipeline` of `heavy` that `make` creates through the cache and of the shader
/// module it is given, with `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` in its
/// create info and the creation feedback it is given chained to it: through a cache made of the
/// pipeline's entry alone, and of a module made of `words`, `heavy`'s words specialized for this
/// create ([`Create::specialize`]), alone, both destroyed once `make` returns (the module docs).
/// `pair` is what the pipeline and its words twin are created with, where it is one of the two:
/// they share their entry, and its fill. Counted as made of `origin`, and its call's time and
/// feedback ([`timed_creation`]).
///
/// Err: [`Error::StageUnfilled`] where the directory holds no entry for it; [`Gap::StageSize`]
/// where it holds a breach, where the driver answers compile-required for its data, or answered so
/// on this device before, on a device with no cache directory or whose driver writes no pipeline cache header;
/// [`Error::Vulkan`] where the cache's, the module's or the pipeline's create fails otherwise.
pub(crate) fn made(
    core: &Core,
    heavy: &Heavy,
    (create, origin): (&Create<'_>, &Origin),
    pair: Option<[&Create<'_>; 2]>,
    words: Vec<u32>,
    make: impl FnOnce(
        vk::PipelineCache,
        vk::ShaderModule,
        &mut vk::PipelineCreationFeedbackCreateInfo<'_>,
    ) -> Created,
) -> Result<vk::Pipeline, Error> {
    let weight = heavy.weight;
    let dir = (core.caches.dir()).ok_or_else(|| gap(weight, StageGap::NoCacheDirectory))?;
    let dir = dir.join(STAGES);
    let header = (core.caches.header()).ok_or_else(|| gap(weight, StageGap::NoPipelineCache))?;
    let enables = core.enables();
    let of = pair.map_or((create, false), |[plain, _]| (plain, true));
    let key = key(&header, &enables, heavy, of);
    let unloaded = gap(weight, StageGap::Breach(StageBreach::CompileRequired));
    if core.unloaded.holds(&key) {
        return Err(unloaded);
    }
    let start = host_time();
    let read = read_entry(
        &dir,
        &key,
        &header,
        core.stage_memory_ceiling,
        core.stage_life,
    );
    (core.counters).cache_lookup(host_time().saturating_sub(start));
    if read.is_some() && core.caches.stages_used.used(&key) {
        core.cache_thread.poke();
    }
    // A fill's data the directory did not take, which it is tried with again.
    let read = read.or_else(|| {
        let entry = Entry::Data(core.unwritten.get(&key)?);
        if keep_entry(&dir, &key, &entry, STAGE_BOUNDS) {
            core.unwritten.forget(&key);
        }
        Some(entry)
    });
    let data = match read {
        None => {
            let (instance, physical) = (core.instance.raw().1, core.physical);
            let (words, twin) = match pair {
                Some([plain, twin]) => (
                    plain.specialize(&heavy.words)?,
                    twin.specialize(&heavy.words)?,
                ),
                None => (words, Vec::new()),
            };
            return Err(Error::StageUnfilled(StageRequest(Arc::new(Request {
                key,
                weight,
                header,
                uuids: uuids(instance, physical),
                enables,
                words: words.into(),
                twin: twin.into(),
                entry: create.entry.to_owned(),
                flags: create.flags.as_raw(),
                subgroup: create.subgroup,
                planes: create.planes,
                size: create.size,
            }))));
        }
        Some(Entry::Breach(breach, _) | Entry::Met(breach, _)) => {
            return Err(gap(weight, StageGap::Breach(breach)))
        }
        Some(Entry::Data(data)) => data,
    };
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
    // SAFETY: the data is what the helper's `vkGetPipelineCacheData` gave for a device of this
    // header, whole, as its frame's length and checksum show; the driver ignores data it does not
    // take.
    let cache = unsafe { core.device.create_pipeline_cache(&info, None) }.map_err(|result| {
        Error::Vulkan {
            call: "vkCreatePipelineCache",
            result,
        }
    })?;
    let half = crate::half_quantize::Words::new(&words, core.no_quantize_to_f16);
    let info = vk::ShaderModuleCreateInfo::default().code(half.as_slice());
    // SAFETY: the words are the translator's SPIR-V with its specialization constants fixed, for
    // the features device creation enabled.
    let module = match unsafe { core.device.create_shader_module(&info, None) } {
        Ok(module) => module,
        Err(result) => {
            // SAFETY: the cache is the device's, and nothing uses it.
            unsafe { core.device.destroy_pipeline_cache(cache, None) };
            return Err(Error::Vulkan {
                call: "vkCreateShaderModule",
                result,
            });
        }
    };
    crate::first_compile::before(core);
    let (created, ..) = timed_creation(core, (origin, PipelinePart::Whole), |feedback| {
        make(cache, module, feedback)
    });
    // SAFETY: the cache and the module are the device's, and the create that used them has
    // returned; a module may be destroyed while pipelines made of it are in use.
    unsafe {
        core.device.destroy_pipeline_cache(cache, None);
        core.device.destroy_shader_module(module, None);
    }
    match created {
        Ok(pipelines) => {
            core.counters.count(Metric::PipelinesCreated);
            core.counters.count(Metric::PipelinesFromStageFills);
            core.counters.rise(Gauge::Pipelines);
            Ok(pipelines[0])
        }
        Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => {
            core.unloaded.keep(&key);
            Err(unloaded)
        }
        Err((_, result)) => Err(Error::Vulkan {
            call: "vkCreateComputePipelines",
            result,
        }),
    }
}

impl Device {
    /// No Metal counterpart: the cache data of `request`'s pipeline from the consumer's helper,
    /// kept as its entry in the cache directory, so the make refused with
    /// [`Error::StageUnfilled`] makes the pipeline when asked again. Writes the request to
    /// `to_helper`, closes it, and reads the helper's reply ([`serve_stage`]) from `from_helper`,
    /// on the calling thread, until the reply is whole or the helper's end closes the pipe: a
    /// consumer that kills the helper (its cap, its time limit, a cancel) ends the call at once.
    /// Ok: the helper's device creation and compile times ([`StageSpans`]). Where the directory took
    /// no entry, as on a full disk, this device holds the data in memory for its own makes, with
    /// that of the 3 such fills before it, and a later device asks the helper again: counted,
    /// `Metrics::stage_fills_unwritten`.
    ///
    /// Err: [`StageFill`] for each reply that keeps no cache data; a failed compile is kept as
    /// [`StageBreach::Compile`], but for a result the host caused ([`StageFill::Compile`]).
    pub fn fill_stage(
        &self,
        request: &StageRequest,
        to_helper: impl Write,
        from_helper: impl Read,
    ) -> Result<StageSpans, StageFill> {
        self.fill(request, to_helper, from_helper, Need::Asked)
    }

    /// No Metal counterpart: as [`fill_stage`](Self::fill_stage), for a pipeline the consumer
    /// guesses the program will ask for and it has not. The entry, a failed compile's breach
    /// included, counts as used longer ago than every used one until a make uses it, so where the
    /// `stages/` directory is past its bounds the guesses no make has used go first, the oldest
    /// first, and a guess never removes an entry a program has used: in a directory full of those
    /// the guess itself goes, the call answers Ok all the same, and the pipeline's make is refused
    /// with [`Error::StageUnfilled`] as without it. A consumer that ends this fill's helper, or
    /// whose helper ends before its reply, records no breach: the program's own make asks again, and
    /// what that fill meets is recorded. Where the pipeline has an entry already, its
    /// cache data stays and the guess's is dropped, and a breach is replaced; either keeps its last
    /// use. Where the directory took no entry, the device holds the data in memory only while it
    /// holds fewer than 4 such fills, and lets it go before theirs.
    ///
    /// Err: as `fill_stage`.
    pub fn fill_guessed_stage(
        &self,
        request: &StageRequest,
        to_helper: impl Write,
        from_helper: impl Read,
    ) -> Result<StageSpans, StageFill> {
        self.fill(request, to_helper, from_helper, Need::Guessed)
    }

    /// [`fill_stage`](Self::fill_stage) and [`fill_guessed_stage`](Self::fill_guessed_stage), by
    /// `need`.
    fn fill(
        &self,
        request: &StageRequest,
        mut to_helper: impl Write,
        mut from_helper: impl Read,
        need: Need,
    ) -> Result<StageSpans, StageFill> {
        let request = &request.0;
        let sent = write_frame(&mut to_helper, &request_payload(request));
        drop(to_helper);
        sent.map_err(|_| StageFill::Ended)?;
        let payload = match read_frame(&mut from_helper) {
            Ok(payload) => payload,
            Err(Framing::Version) => return Err(StageFill::Version),
            Err(Framing::Cut) => return Err(StageFill::Ended),
        };
        let mut reply = Reader(&payload);
        let (Some(key), Some(status)) = (reply.array::<32>(), reply.u32()) else {
            return Err(StageFill::Ended);
        };
        if key != request.key {
            return Err(StageFill::Ended);
        }
        let core = self.core();
        let dir = core.caches.dir().map(|dir| dir.join(STAGES));
        let keep = |dir: &Path, entry: &Entry| keep(dir, &request.key, entry, STAGE_BOUNDS, need);
        match status {
            DONE => {
                let (Some(device_nanos), Some(compile_nanos), Some(data)) =
                    (reply.u64(), reply.u64(), reply.bytes())
                else {
                    return Err(StageFill::Ended);
                };
                if !data.starts_with(&request.header) {
                    return Err(StageFill::NoDevice);
                }
                let dir = dir.ok_or(StageFill::Unkept)?;
                let entry = Entry::Data(data.to_vec());
                let written = keep(&dir, &entry);
                match entry {
                    Entry::Data(data) if !written => {
                        core.counters.count(Metric::StageFillsUnwritten);
                        match need {
                            Need::Asked => core.unwritten.hold(&request.key, data),
                            Need::Guessed => core.unwritten.hold_guess(&request.key, data),
                        }
                    }
                    _ => core.unwritten.forget(&request.key),
                }
                core.counters.count(Metric::StageFills);
                Ok(StageSpans {
                    device_nanos,
                    compile_nanos,
                })
            }
            COMPILE => {
                let raw = reply.u32().ok_or(StageFill::Ended)?;
                let result = vk::Result::from_raw(raw as i32);
                if let Some(dir) = dir.filter(|_| !of_the_host(result)) {
                    keep(&dir, &Entry::Breach(StageBreach::Compile, 0));
                }
                Err(StageFill::Compile(result))
            }
            NO_DEVICE => Err(StageFill::NoDevice),
            ENABLES => Err(StageFill::Enables),
            _ => Err(StageFill::Ended),
        }
    }

    /// No Metal counterpart: keeps `breach` as the entry of `request`'s pipeline, so its makes are
    /// refused ([`Gap::StageSize`]) with no helper asked again, until the driver's version changes:
    /// what the consumer ended its helper for ([`StageBreach::Memory`], [`StageBreach::Time`]),
    /// or the helper's own end before its reply ([`StageBreach::Ended`]). A memory breach is kept with the device's
    /// [`DeviceOptions::stage_memory_ceiling`], and a device given a higher ceiling asks the
    /// helper again; an ended one is kept with the version of this runtime's helper code, and a
    /// runtime whose helper code changed asks again. A time breach and an ended one are kept with
    /// the count of the device lives that met either: the first refuses in this device's life
    /// alone, and a later device asks the helper once more; one kept in another life after it
    /// refuses in every life. [`StageBreach::CompileRequired`] is held by this device alone, and
    /// its entry stays. A directory that takes no entry keeps nothing.
    pub fn record_stage_breach(&self, request: &StageRequest, breach: StageBreach) {
        let core = self.core();
        if breach == StageBreach::CompileRequired {
            return core.unloaded.keep(&request.0.key);
        }
        if let Some(dir) = core.caches.dir() {
            let dir = dir.join(STAGES);
            let key = &request.0.key;
            core.unwritten.forget(key);
            let entry = match breach {
                StageBreach::Memory => Entry::Breach(breach, core.stage_memory_ceiling),
                _ if breach.counts_lives() => Entry::Met(breach, met(&dir, key, core.stage_life)),
                _ => Entry::Breach(breach, 0),
            };
            keep_entry(&dir, key, &entry, STAGE_BOUNDS);
        }
    }
}

/// No Metal counterpart: the consumer's helper process's main, which compiles one kernel past the
/// stage bound for [`Device::fill_stage`]. Reads one request from `from_parent`; opens the device
/// of `instance` whose `deviceUUID` and `driverUUID` are the request's, with `options` and no cache
/// directory, which must be the options the parent's device was opened with (the parent's
/// [`StageFill::Enables`] otherwise); compiles the pipeline, and its words twin where the request
/// holds one, through an empty `VkPipelineCache`; and
/// writes that cache's data to `to_parent`. The consumer makes `instance` as it makes its main
/// process's (the same loader and drivers), and caps, times and kills the process itself.
///
/// Err: the pipes' errors, or a request that does not read whole; every outcome of the compile is
/// the parent's reply.
pub fn serve_stage(
    instance: &Instance,
    mut options: DeviceOptions,
    mut from_parent: impl Read,
    mut to_parent: impl Write,
) -> io::Result<()> {
    let payload = match read_frame(&mut from_parent) {
        Ok(payload) => payload,
        // The reply's own version tells the parent.
        Err(Framing::Version) => return write_frame(&mut to_parent, &[]),
        Err(Framing::Cut) => return Err(ErrorKind::InvalidData.into()),
    };
    let request = read_request(&payload).ok_or(ErrorKind::InvalidData)?;
    options.pipeline_cache_dir = None;
    let mut reply = Vec::new();
    reply.extend_from_slice(&request.key);
    match serve(instance, options, &request) {
        Ok((data, spans)) => {
            reply.extend(DONE.to_le_bytes());
            reply.extend(spans.device_nanos.to_le_bytes());
            reply.extend(spans.compile_nanos.to_le_bytes());
            put_bytes(&mut reply, &data);
        }
        Err(Served::Compile(result)) => {
            reply.extend(COMPILE.to_le_bytes());
            reply.extend((result.as_raw() as u32).to_le_bytes());
        }
        Err(Served::NoDevice) => reply.extend(NO_DEVICE.to_le_bytes()),
        Err(Served::Enables) => reply.extend(ENABLES.to_le_bytes()),
    }
    write_frame(&mut to_parent, &reply)
}

/// What kept the helper's compile from giving cache data.
enum Served {
    NoDevice,
    Enables,
    Compile(vk::Result),
}

/// The helper's compile of `request` on a device of `instance` opened with `options`: the data
/// of an empty `VkPipelineCache` the pipeline and its words twin were created through, and the
/// times of the device's creation and of the compile.
fn serve(
    instance: &Instance,
    options: DeviceOptions,
    request: &Request,
) -> Result<(Vec<u8>, StageSpans), Served> {
    let raw = instance.raw().1;
    let physical = (instance.physical_devices().map_err(|_| Served::NoDevice)?)
        .into_iter()
        .find(|physical| uuids(raw, physical.raw()) == request.uuids)
        .ok_or(Served::NoDevice)?;
    let began = host_time();
    let device = Device::new(&physical, options).map_err(|_| Served::NoDevice)?;
    let device_nanos = host_time().saturating_sub(began);
    let core = device.core();
    if core.enables() != request.enables {
        return Err(Served::Enables);
    }
    // SAFETY: the words are the parent's translator's SPIR-V for a device of these enables.
    let (data, compile_nanos) = unsafe { compile(core, request) }.map_err(Served::Compile)?;
    let spans = StageSpans {
        device_nanos,
        compile_nanos,
    };
    Ok((data, spans))
}

/// Compiles `request`'s pipeline on `core`'s device, then its words twin where it has one, through
/// one empty `VkPipelineCache` and gives the cache's data and the creates' nanoseconds; everything
/// it made is destroyed.
///
/// # Safety
///
/// `request`'s words, and its twin's, are valid SPIR-V modules for the features `core`'s device
/// enabled.
unsafe fn compile(core: &Core, request: &Request) -> Result<(Vec<u8>, u64), vk::Result> {
    let device = &core.device;
    // SAFETY: no data.
    let cache =
        unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }?;
    let twin = Some(&request.twin).filter(|twin| !twin.is_empty());
    let made = [Some(&request.words), twin]
        .into_iter()
        .flatten()
        .try_fold(0, |nanos, words| {
            // SAFETY: the caller's contract, and the cache is the device's.
            unsafe { compile_through(core, request, words, cache) }.map(|more| nanos + more)
        });
    let data = made.and_then(|nanos| {
        // SAFETY: the cache is the device's.
        unsafe { device.get_pipeline_cache_data(cache) }.map(|data| (data, nanos))
    });
    // SAFETY: the cache is the device's, and nothing uses it.
    unsafe { device.destroy_pipeline_cache(cache, None) };
    data
}

/// Compiles a pipeline of `request` whose module is `words` on `core`'s device through `cache`, and
/// destroys it: the create's nanoseconds.
///
/// # Safety
///
/// `words` are a valid SPIR-V module for the features `core`'s device enabled, and `cache` is the
/// device's.
unsafe fn compile_through(
    core: &Core,
    request: &Request,
    words: &[u32],
    cache: vk::PipelineCache,
) -> Result<u64, vk::Result> {
    let device = &core.device;
    let half = crate::half_quantize::Words::new(words, core.no_quantize_to_f16);
    let info = vk::ShaderModuleCreateInfo::default().code(half.as_slice());
    // SAFETY: the caller's contract.
    let module = unsafe { device.create_shader_module(&info, None) }?;
    let mut required = (request.subgroup).map(|size| {
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(size)
    });
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::from_raw(request.flags))
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&request.entry);
    if let Some(required) = &mut required {
        stage = stage.push_next(required);
    }
    let mut info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(core.kernel_layout(request.size, request.planes));
    // As the device makes the pipeline (`crate::pipeline::kernel_robustness`).
    let mut robustness = crate::pipeline::kernel_robustness(core);
    if let Some(robustness) = &mut robustness {
        info = info.push_next(robustness);
    }
    let began = host_time();
    // SAFETY: the module, the layout and the cache are the device's.
    let made = unsafe { device.create_compute_pipelines(cache, &[info], None) };
    let nanos = host_time().saturating_sub(began);
    // SAFETY: the module is the device's, and the create that used it has returned.
    unsafe { device.destroy_shader_module(module, None) };
    let pipelines = made.map_err(|(_, result)| result)?;
    // SAFETY: the pipeline is the device's, and nothing uses it.
    unsafe { device.destroy_pipeline(pipelines[0], None) };
    Ok(nanos)
}

/// What an entry holds.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Entry {
    Data(Vec<u8>),
    /// A breach, with what it was kept under: for a [`StageBreach::Memory`], the memory ceiling
    /// ([`DeviceOptions::stage_memory_ceiling`]), 8 bytes after the breach's byte, read as 0 where
    /// none follow it; 0 and nothing after the byte for the others.
    Breach(StageBreach, u64),
    /// A breach that counts its device lives, [`StageBreach::Time`] or [`StageBreach::Ended`]: its
    /// byte, for an ended one the [`HELPER_VERSION`] in 4 bytes, then the lives ([`MET_FORMAT`]).
    Met(StageBreach, Met),
}

/// The device lives that met a pipeline's time or ended breaches: their count, 1 or 2, and the id
/// of the last of them ([`life`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Met {
    pub(crate) lives: u8,
    pub(crate) life: u64,
}

impl Met {
    /// Whether it refuses a make in the device life `life`: kept in a second life, or in this one.
    fn refuses(self, life: u64) -> bool {
        self.lives >= 2 || self.life == life
    }

    /// Its record.
    fn bytes(self) -> [u8; 10] {
        let mut bytes = [0; 10];
        bytes[0] = MET_FORMAT;
        bytes[1] = self.lives;
        bytes[2..].copy_from_slice(&self.life.to_le_bytes());
        bytes
    }

    /// The lives an entry of `breach` holds in `kept`, what follows its byte: a record of
    /// [`MET_FORMAT`], of 1 or 2 lives, after an ended breach's helper version, which is this
    /// runtime's or a later one's.
    fn of(breach: StageBreach, kept: &[u8]) -> Option<Met> {
        let kept = match breach {
            StageBreach::Time => kept,
            StageBreach::Ended => {
                let (version, kept) = kept.split_first_chunk::<4>()?;
                (u32::from_le_bytes(*version) >= HELPER_VERSION).then_some(kept)?
            }
            _ => return None,
        };
        let [MET_FORMAT, lives @ (1 | 2), life @ ..] = kept else {
            return None;
        };
        let life = u64::from_le_bytes(life.try_into().ok()?);
        Some(Met {
            lives: *lives,
            life,
        })
    }
}

/// The lives of a time or ended breach the device life `life` keeps as key `key`'s in `dir`: the
/// first, of 1 life, where `dir` holds neither of `key` (a fill took its place, or none was kept);
/// where it holds one of another life, whichever of the two it is, of 2, as `life`'s; where it
/// holds one of `life`, that one's.
pub(crate) fn met(dir: &Path, key: &[u8; 32], life: u64) -> Met {
    let held = (read_whole(&dir.join(hex(key)), None).ok().flatten())
        .and_then(|file| Some(unframe(&file)?.to_vec()))
        .and_then(|body| match body.split_first_chunk::<32>()? {
            (held, [BREACH, byte, kept @ ..]) if held == key => {
                Met::of(StageBreach::of_byte(*byte)?, kept)
            }
            _ => None,
        });
    match held {
        Some(held) if held.life == life => held,
        Some(_) => Met { lives: 2, life },
        None => Met { lives: 1, life },
    }
}

/// What [`read_entry`] found.
enum Found {
    /// An entry that answers the make.
    Hit(Entry),
    /// A time or ended breach of one device life, not the reader's: the make asks the helper once more,
    /// and the entry stays, so a second breach counts it.
    Ask,
    /// No entry the make takes: the file is removed.
    Miss,
}

/// The entry of key `key` in `dir`, where it checks for a device of `header` given the memory
/// ceiling `ceiling`, in the device life `life`; a file that does not check, a
/// memory breach kept under a ceiling below `ceiling`, an ended one kept under a helper version
/// below [`HELPER_VERSION`], or a time or ended breach without lives of [`MET_FORMAT`], is a miss
/// and removed; a time or ended breach of one other life is a miss, and stays (the module docs).
pub(crate) fn read_entry(
    dir: &Path,
    key: &[u8; 32],
    header: &[u8; 32],
    ceiling: u64,
    life: u64,
) -> Option<Entry> {
    let path = dir.join(hex(key));
    let file = read_whole(&path, None).ok().flatten()?;
    let read = unframe(&file).map_or(Found::Miss, |body| {
        let Some((held, [kind, payload @ ..])) = body.split_first_chunk::<32>() else {
            return Found::Miss;
        };
        match (*kind, payload) {
            _ if held != key => Found::Miss,
            (DATA, data) if data.starts_with(header) => Found::Hit(Entry::Data(data.to_vec())),
            (BREACH, [byte, kept @ ..]) => breach_read(*byte, kept, ceiling, life),
            _ => Found::Miss,
        }
    });
    match read {
        Found::Hit(entry) => Some(entry),
        Found::Ask => None,
        Found::Miss => {
            let _ = fs::remove_file(&path);
            None
        }
    }
}

/// What a breach entry of byte `byte` holding `kept` after it answers a make on a device given
/// the memory ceiling `ceiling`, in the device life `life` ([`read_entry`]).
fn breach_read(byte: u8, kept: &[u8], ceiling: u64, life: u64) -> Found {
    let Some(breach) = StageBreach::of_byte(byte) else {
        return Found::Miss;
    };
    let memory = |kept: u64| match kept >= ceiling {
        true => Found::Hit(Entry::Breach(breach, kept)),
        false => Found::Miss,
    };
    match (breach, kept) {
        (StageBreach::Memory, []) => memory(0),
        (StageBreach::Memory, kept) => match <[u8; 8]>::try_from(kept) {
            Ok(kept) => memory(u64::from_le_bytes(kept)),
            Err(_) => Found::Miss,
        },
        (breach, kept) if breach.counts_lives() => match Met::of(breach, kept) {
            Some(met) if met.refuses(life) => Found::Hit(Entry::Met(breach, met)),
            Some(_) => Found::Ask,
            None => Found::Miss,
        },
        (_, []) => Found::Hit(Entry::Breach(breach, 0)),
        _ => Found::Miss,
    }
}

/// Keeps `entry` as key `key`'s in `dir`, made where it is missing, as used now, then removes the
/// entries past `bounds`, oldest use first; whether it was written.
pub(crate) fn keep_entry(dir: &Path, key: &[u8; 32], entry: &Entry, bounds: StageBounds) -> bool {
    keep(dir, key, entry, bounds, Need::Asked)
}

/// [`keep_entry`] or, for a guess, the same with the entry's use dated [`GUESS_AGE`] back, or left
/// as it is where the key has an entry; one that holds the key's cache data stays whole, and counts
/// as written.
pub(crate) fn keep(
    dir: &Path,
    key: &[u8; 32],
    entry: &Entry,
    bounds: StageBounds,
    need: Need,
) -> bool {
    let path = dir.join(hex(key));
    let modified = match need {
        Need::Asked => None,
        Need::Guessed if holds_data(&path, key) => return true,
        Need::Guessed => {
            let used = fs::metadata(&path).and_then(|entry| entry.modified());
            Some(used.unwrap_or_else(|_| guess_time()))
        }
    };
    let mut body = key.to_vec();
    match entry {
        Entry::Data(data) => {
            body.push(DATA);
            body.extend_from_slice(data);
        }
        Entry::Breach(breach, kept) => {
            body.extend([BREACH, breach.byte()]);
            if *breach == StageBreach::Memory {
                body.extend(kept.to_le_bytes());
            }
        }
        Entry::Met(breach, met) => {
            body.extend([BREACH, breach.byte()]);
            if *breach == StageBreach::Ended {
                body.extend(HELPER_VERSION.to_le_bytes());
            }
            body.extend(met.bytes());
        }
    }
    let _ = fs::create_dir_all(dir);
    let parts: [&[u8]; 2] = [&frame(&body), &body];
    let written = match modified {
        None => write_whole(&path, &parts),
        Some(time) => write_whole_as_of(&path, &parts, time),
    };
    prune(dir, bounds);
    written.is_ok()
}

/// Whether the file `path` checks and holds cache data of key `key`, whose digest holds the
/// device's header.
fn holds_data(path: &Path, key: &[u8; 32]) -> bool {
    let file = read_whole(path, None).ok().flatten();
    (file.as_deref().and_then(unframe))
        .and_then(|body| body.strip_prefix(key))
        .is_some_and(|entry| entry.first() == Some(&DATA))
}

/// The use a guess's entry is dated to as it is written now.
fn guess_time() -> SystemTime {
    (SystemTime::now().checked_sub(GUESS_AGE)).unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Removes the entries of `dir` past `bounds`, keeping the most recently used while they fit, and
/// each entry's temporary file a write cut short left, once it is a minute old.
fn prune(dir: &Path, bounds: StageBounds) {
    let Ok(listed) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(SystemTime, u64, PathBuf)> = (listed.flatten())
        .filter_map(|entry| {
            let name = entry.file_name();
            let (key, temp) = match name.to_str()?.split_once('.') {
                Some((key, temp)) => (key, Some(temp)),
                None => (name.to_str()?, None),
            };
            (key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(())?;
            let meta = entry.metadata().ok()?;
            let written = meta.modified().ok()?;
            let Some(temp) = temp else {
                return Some((written, meta.len(), entry.path()));
            };
            if is_stale_temp(temp, written) {
                let _ = fs::remove_file(entry.path());
            }
            None
        })
        .collect();
    entries.sort_unstable_by_key(|(used, _, _)| std::cmp::Reverse(*used));
    let mut bytes = 0u64;
    for (at, (_, len, path)) in entries.into_iter().enumerate() {
        bytes = bytes.saturating_add(len);
        if at >= bounds.entries || bytes > bounds.bytes {
            let _ = fs::remove_file(path);
        }
    }
}

/// Why a frame was not read.
pub(crate) enum Framing {
    /// It is of another wire version.
    Version,
    /// It ended early, or does not check.
    Cut,
}

/// Writes `payload` as one frame (the module docs).
pub(crate) fn write_frame(to: &mut impl Write, payload: &[u8]) -> io::Result<()> {
    let mut head = Vec::with_capacity(28);
    head.extend_from_slice(WIRE);
    head.extend(WIRE_VERSION.to_le_bytes());
    head.extend((payload.len() as u64).to_le_bytes());
    head.extend(checksum(payload).to_le_bytes());
    to.write_all(&head)?;
    to.write_all(payload)?;
    to.flush()
}

/// The payload of one frame read from `from`.
pub(crate) fn read_frame(from: &mut impl Read) -> Result<Vec<u8>, Framing> {
    let mut head = [0u8; 28];
    from.read_exact(&mut head).map_err(|_| Framing::Cut)?;
    let word = |at: usize| u64::from_le_bytes(head[at..at + 8].try_into().expect("8 bytes"));
    if &head[..8] != WIRE {
        return Err(Framing::Cut);
    }
    if u32::from_le_bytes(head[8..12].try_into().expect("4 bytes")) != WIRE_VERSION {
        return Err(Framing::Version);
    }
    let len = word(12);
    if len > MAX_PAYLOAD {
        return Err(Framing::Cut);
    }
    let mut payload = vec![0; len as usize];
    from.read_exact(&mut payload).map_err(|_| Framing::Cut)?;
    (checksum(&payload) == word(20))
        .then_some(payload)
        .ok_or(Framing::Cut)
}

/// `bytes`, after their length.
fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend((bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// A request's payload.
fn request_payload(request: &Request) -> Vec<u8> {
    // The fixed fields' 172 bytes, then the variable ones: the payload is made once, at its size.
    let modules = [&request.words, &request.twin];
    let words = modules.iter().map(|words| words.len()).sum::<usize>();
    let len = 172 + request.entry.as_bytes().len() + words * 4;
    let mut out = Vec::with_capacity(len);
    out.extend_from_slice(&request.key);
    out.extend(request.weight.to_le_bytes());
    out.extend_from_slice(&request.header);
    out.extend_from_slice(&request.uuids[0]);
    out.extend_from_slice(&request.uuids[1]);
    out.extend_from_slice(&request.enables);
    put_bytes(&mut out, request.entry.to_bytes());
    out.extend(request.flags.to_le_bytes());
    out.extend(request.subgroup.unwrap_or(0).to_le_bytes());
    out.extend(u32::from(request.size.word(request.planes)).to_le_bytes());
    for words in modules {
        out.extend((words.len() as u64 * 4).to_le_bytes());
        for word in words.iter() {
            out.extend(word.to_le_bytes());
        }
    }
    out
}

/// The request of a payload [`request_payload`] wrote.
fn read_request(payload: &[u8]) -> Option<Request> {
    let mut r = Reader(payload);
    let key = r.array::<32>()?;
    let weight = r.u64()?;
    let header = r.array::<32>()?;
    let uuids = [r.array::<16>()?, r.array::<16>()?];
    let enables = r.array::<32>()?;
    let entry = CString::new(r.bytes()?).ok()?;
    let flags = r.u32()?;
    let subgroup = Some(r.u32()?).filter(|&size| size != 0);
    let (size, planes) = Size::of_word(r.u32()?)?;
    let mut words = || -> Option<Arc<[u32]>> {
        let (words, []) = r.bytes()?.as_chunks::<4>() else {
            return None;
        };
        Some(words.iter().map(|word| u32::from_le_bytes(*word)).collect())
    };
    let (words, twin) = (words()?, words()?);
    r.0.is_empty().then_some(Request {
        key,
        weight,
        header,
        uuids,
        enables,
        words,
        twin,
        entry,
        flags,
        subgroup,
        planes,
        size,
    })
}

/// Reads a payload from its front.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }

    fn u32(&mut self) -> Option<u32> {
        self.array::<4>().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.array::<8>().map(u64::from_le_bytes)
    }

    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.u64()?).ok()?;
        let (bytes, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(bytes)
    }
}
