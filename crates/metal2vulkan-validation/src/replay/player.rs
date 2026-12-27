//! The player (`docs/REPLAY-STREAM.md`, section 10): it reads a stream's calls in order and drives a
//! runtime through a [`Backend`], moving the address arguments, waiting for the command buffers
//! that can complete (never for one an event wait holds), and reporting per group of command
//! buffers waited for, per frame and in total what the stream fixed and what the runtime
//! executed, with the checksums the stream asks for and the Private buffer ranges it holds around
//! a dispatch compared.

use super::addresses::AddressMap;
use super::binds::{Binds, BINDS};
use super::covers::{self, Covers, SlotStage};
use super::dumps::{self, Part};
use super::heaps::{placement_heap, placement_offset, places_texture, relay, Layout, Placements};
use super::held_words::{HeldWords, Windows, Word};
use super::managed::ManagedRefusal;
use super::prepass::{Ahead, Prepass};
use super::stream::{Call, StreamError, StreamReader};
use super::value::{Hash, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// A runtime's gauges by name: what it holds live at one read ([`Backend::live`]).
pub type Gauges = BTreeMap<&'static str, u64>;

/// The names of a span's counts in the order their values are kept: a backend's counters in the
/// order its play's first read gave them ([`Backend::counters`]), or the counts the stream fixes
/// ([`FIXED`]). A report's line joins them to their values in sorted name order.
#[derive(Default)]
struct CounterNames {
    names: Box<[&'static str]>,
    /// The positions of `names`, in sorted name order.
    sorted: Box<[usize]>,
}

impl CounterNames {
    /// `names`, in their order; Err with a name they hold twice.
    fn new(names: &[&'static str]) -> Result<CounterNames, &'static str> {
        let mut sorted: Vec<usize> = (0..names.len()).collect();
        sorted.sort_unstable_by_key(|&at| names[at]);
        let twice = sorted
            .windows(2)
            .find(|pair| names[pair[0]] == names[pair[1]]);
        if let Some(pair) = twice {
            return Err(names[pair[0]]);
        }
        Ok(CounterNames {
            names: names.into(),
            sorted: sorted.into(),
        })
    }

    /// The first position at which `read` differs from these names, its length where it is these
    /// names with more after them; none where it is these names in their order. Each read of a
    /// backend gives the same static names, so a name is first compared by its address.
    fn differs(&self, read: &[&'static str]) -> Option<usize> {
        let same = |(a, b): (&&str, &&str)| std::ptr::eq(*a, *b) || a == b;
        match self.names.iter().zip(read).position(|pair| !same(pair)) {
            Some(at) => Some(at),
            None => (read.len() != self.names.len()).then(|| read.len().min(self.names.len())),
        }
    }

    /// The position of `name`.
    fn position(&self, name: &str) -> Option<usize> {
        let at = self.sorted.binary_search_by(|&at| self.names[at].cmp(name));
        at.ok().map(|at| self.sorted[at])
    }
}

/// Counts by name: a backend's counters (their growth over a span of a play), or what the stream
/// fixed over a span. A play's spans all hold the same names, its first read's, each value at
/// its name's position; names join values only where they are read out ([`Counters::get`],
/// [`Counters::iter`]). Two are equal where they hold the same names with the same values.
#[derive(Clone, Default)]
pub struct Counters {
    names: Arc<CounterNames>,
    /// Each count, at its name's position.
    values: Vec<u64>,
}

impl Counters {
    /// `values`, at the positions of `names`.
    fn of(names: &Arc<CounterNames>, values: Vec<u64>) -> Counters {
        Counters {
            names: Arc::clone(names),
            values,
        }
    }

    /// The count of `name`, where these counts hold it.
    pub fn get(&self, name: &str) -> Option<&u64> {
        self.names.position(name).map(|at| &self.values[at])
    }

    /// Each name with its count, in sorted name order.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        (self.names.sorted.iter()).map(|&at| (self.names.names[at], self.values[at]))
    }

    /// Add `from`'s counts to these, of the same names; counts of no names (a span with nothing
    /// counted yet, `Counts::default`) take `from`'s.
    fn add(&mut self, from: &Counters) {
        if self.names.names.is_empty() {
            self.clone_from(from);
            return;
        }
        assert!(
            Arc::ptr_eq(&self.names, &from.names),
            "counts of other names"
        );
        for (count, more) in self.values.iter_mut().zip(&from.values) {
            *count += more;
        }
    }
}

/// Each name with its count, as a map.
impl fmt::Debug for Counters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl PartialEq for Counters {
    fn eq(&self, other: &Counters) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for Counters {}

impl std::ops::Index<&str> for Counters {
    type Output = u64;

    fn index(&self, name: &str) -> &u64 {
        (self.get(name)).unwrap_or_else(|| panic!("no count named {name}"))
    }
}

/// Counts of `pairs`' names, in their order: a span's counts as a test writes them. Panics where
/// a name comes twice.
impl<const N: usize> From<[(&'static str, u64); N]> for Counters {
    fn from(pairs: [(&'static str, u64); N]) -> Counters {
        let names = pairs.map(|(name, _)| name);
        let names = CounterNames::new(&names).unwrap_or_else(|name| panic!("{name} twice"));
        Counters {
            names: Arc::new(names),
            values: pairs.map(|(_, value)| value).to_vec(),
        }
    }
}

/// One read of a backend's counters ([`Backend::counters`]): each value with its name, in the
/// order the backend gives them, which is the same at every read of a play. The player keeps one
/// and reads into it again, so a read allocates nothing once the first has sized it.
#[derive(Debug, Default)]
pub struct CounterRead {
    names: Vec<&'static str>,
    values: Vec<u64>,
}

impl CounterRead {
    /// Counter `name` reads `value`.
    pub fn push(&mut self, name: &'static str, value: u64) {
        self.names.push(name);
        self.values.push(value);
    }

    /// Each of `counters` reads its value, in order.
    pub fn extend(&mut self, counters: impl IntoIterator<Item = (&'static str, u64)>) {
        for (name, value) in counters {
            self.push(name, value);
        }
    }

    /// Each counter with what it read, in the order the backend gave them.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        self.names.iter().copied().zip(self.values.iter().copied())
    }

    fn clear(&mut self) {
        self.names.clear();
        self.values.clear();
    }
}

/// The frames (counted from 0) at whose end the player reads the runtime's gauges once they hold
/// still ([`Backend::settled_live`]): a play's loop iterations 100 and 200, between which the
/// matrix holds the runtime's objects past the play's own of each kind the program makes one by
/// one equal (`gauge_records`).
pub const GAUGE_FRAMES: [usize; 2] = [100, 200];

/// The counts the stream fixes, the same on every play of it on any runtime, by name, each kept
/// at its position here: the calls played, the command buffers committed, the encoders made, the
/// draws, dispatches and blit commands their calls issued, the buffer slots their set-buffer
/// calls set (`binds`), the address-looking words of the bytes it wrote and the 8-byte values at
/// offsets 4 past a multiple of 8 that lie in a live range, the words of those it moved as noted,
/// and the bytes it wrote.
const FIXED: [&str; 21] = [
    "calls",
    "commits",
    "encoders",
    "draws",
    "dispatches",
    "blits",
    BINDS[0],
    BINDS[1],
    BINDS[2],
    BINDS[3],
    BINDS[4],
    BINDS[5],
    "address_looking_words",
    "noted_words",
    "remembered_words",
    "words_moved_under_a_wait",
    "texel_only_words",
    "misaligned_address_words",
    "written_bytes",
    "address_arguments",
    "relocated_words",
];

/// The position of `name` in [`FIXED`]; a name it does not hold stops the build.
const fn fixed(name: &str) -> usize {
    let name = name.as_bytes();
    let mut at = 0;
    while at < FIXED.len() {
        let held = FIXED[at].as_bytes();
        let mut byte = 0;
        while byte < held.len() && byte < name.len() && held[byte] == name[byte] {
            byte += 1;
        }
        if byte == held.len() && byte == name.len() {
            return at;
        }
        at += 1;
    }
    panic!("not a count the stream fixes")
}

const CALLS: usize = fixed("calls");
const COMMITS: usize = fixed("commits");
const ENCODERS: usize = fixed("encoders");
const DRAWS: usize = fixed("draws");
const DISPATCHES: usize = fixed("dispatches");
/// An encoder's copies, fills, mipmap generations, synchronizes and indirect command buffer
/// resets and optimizations (`BLIT_COMMANDS`).
const BLITS: usize = fixed("blits");
/// The selectors' starts of the blit commands [`BLITS`] counts.
const BLIT_COMMANDS: [&str; 6] = [
    "copy",
    "fill",
    "generateMipmaps",
    "synchronize",
    "resetCommandsInBuffer",
    "optimize",
];
/// The first of the buffer slots' counts, the six of [`BINDS`] in their order.
const BOUND: usize = fixed(BINDS[0]);
/// The 8-byte words at a multiple of 8 from their target's start, in the bytes the player put
/// into an object with a recorded range and in `set*Bytes` data, whose value lies in a live
/// recorded range: counted as the stream holds them (`docs/REPLAY-STREAM.md`, section 5).
const ADDRESS_LOOKING_WORDS: usize = fixed("address_looking_words");
/// Of those, the words whose value lies in the recorded range of a buffer the stream noted escaped
/// (`m2v.bufferEscaped`), each moved to where the play put that range's object, plus its offset:
/// as it was written, or before a command that may read it as an address (`held_words`).
const NOTED_WORDS: usize = fixed("noted_words");
/// Of the words in a noted buffer's range, those written as recorded and remembered
/// (`held_words`). One that moved later is in [`NOTED_WORDS`] too; the others played as recorded.
const REMEMBERED_WORDS: usize = fixed("remembered_words");
/// The remembered words that moved while a committed command buffer waited on an event no record
/// had signaled yet: it runs after the move, and read the moved word where it reads it.
const MOVED_UNDER_A_WAIT: usize = fixed("words_moved_under_a_wait");
/// The words that would be noted but lie in a buffer the stream reaches only as texels, through
/// textures over it (`read_ahead`'s `texel_only`): no shader loads an address from it, and they
/// play as recorded.
const TEXEL_ONLY_WORDS: usize = fixed("texel_only_words");
const MISALIGNED_WORDS: usize = fixed("misaligned_address_words");
const WRITTEN_BYTES: usize = fixed("written_bytes");
/// The address arguments of the calls played.
const ADDRESS_ARGUMENTS: usize = fixed("address_arguments");
/// The address arguments the address map moved: those in a live range whose object the runtime
/// made at another address than the recorded one (none where the backend makes each at its own).
const RELOCATED_WORDS: usize = fixed("relocated_words");

/// What a backend made for a call that makes an object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    /// The address the runtime gave the object's range.
    pub address: Option<u64>,
}

/// One runtime behind the player. Objects are named by their stream ids; the player resolves blobs
/// and relocates address arguments before a call reaches the backend, and handles `m2v.write`,
/// `m2v.check`, `m2v.present`, `m2v.commitPart`, `m2v.privateBytes`, `gpuResourceID`, `release` of
/// a device, and the program's waits itself. A copy from the guest's RAM reaches it with its data
/// as recorded (the player's `upload` says where the data lands), a record of the host's own
/// plumbing as the plain Metal call it stands for (`plain`), and a copied buffer's descriptor
/// without its `contents`, which reach it as a write once the buffer is made (`copied`).
pub trait Backend {
    /// Run `call`: make its result, or run its receiver's method, or drop the object `release`
    /// names.
    fn call(&mut self, call: &Call) -> Result<Made, PlayError>;
    /// Put `bytes` at `offset` of the memory of block, buffer or surface `target`.
    fn write(&mut self, target: u64, offset: u64, bytes: &[u8]) -> Result<(), PlayError>;
    /// Wait until committed command buffer `command_buffer` completed.
    fn wait(&mut self, command_buffer: u64) -> Result<(), PlayError>;
    /// Completed command buffer `command_buffer`'s GPU start and end, in nanoseconds of one
    /// clock, where the runtime gives them: a frame's GPU busy time is their union
    /// (`Times::gpu_busy`).
    fn gpu_interval(&mut self, command_buffer: u64) -> Option<(u64, u64)>;
    /// The bytes of buffer or texture `object`, for a checksum.
    fn read(&mut self, object: u64) -> Result<Vec<u8>, PlayError>;
    /// Which of its two copies [`read`](Self::read) takes of `object`, a buffer the play keeps two
    /// copies of (a Managed buffer of a stream recorded without unified memory): none for any
    /// other object, and on a backend that does not say.
    fn read_copy(&self, _object: u64) -> Option<ReadCopy> {
        None
    }
    /// The bytes of `part` of texture `object`, laid out as [`read`](Self::read) lays out a
    /// texture's first level and slice: what a render pass attachment stored there, for a dump
    /// ([`Player::dumping`]). Refused on a backend that reads no part of a texture.
    fn read_texture_part(&mut self, object: u64, part: Part) -> Result<Vec<u8>, PlayError> {
        Err(PlayError::Refused {
            selector: "m2v.dump".into(),
            why: format!("no read of a texture's part (#{object}, {part:?})"),
        })
    }
    /// The pixel format and size of texture `object` as the backend made it, which a picture
    /// of its bytes (`read`) is read by; none for an object that is no texture of the backend's.
    fn texture_shape(&mut self, _object: u64) -> Option<Shape> {
        None
    }
    /// The `gpuResourceID` the runtime gives `object`; none where its getter raises.
    fn resource_id(&mut self, object: u64) -> Result<Option<u64>, PlayError>;
    /// The high word docs/RESOURCE-ID.md gives `object`'s ID: its function of the descriptor the
    /// backend made the object of (a texture's `TextureWord`, a texture buffer's
    /// `TextureWord::of_texture_buffer`, a sampler state's `SamplerWord`).
    /// The player then compares only the ID's low word, its index, with the recording's, and
    /// checks the high word against this one. None where the runtime lays out no such word: the
    /// player compares the whole ID with the recording's.
    fn resource_word(&mut self, _object: u64) -> Option<u32> {
        None
    }
    /// The runtime's size and alignment, in bytes, of what `call` places in a placement heap: for
    /// `newTextureWithDescriptor:offset:`, its `heapTextureSizeAndAlignWithDescriptor:` of the
    /// texture descriptor that `descriptor`'s calls make and set, in order (the call that made
    /// it, then its setters); for `newBufferWithLength:options:offset:` (`descriptor` empty), its
    /// `heapBufferSizeAndAlignWithLength:options:`.
    fn heap_size_and_align(
        &mut self,
        call: &Call,
        descriptor: &[Call],
    ) -> Result<(u64, u64), PlayError>;
    /// The runtime's counters now, cumulative, each pushed with its name into `read`, which is
    /// empty: the same names in the same order at every read of a play. A read whose names
    /// differ from the play's first read's stops the play ([`PlayError::Counters`]).
    fn counters(&mut self, read: &mut CounterRead);
    /// Lines of the backend's own for the report, after the player's.
    fn lines(&self) -> Vec<String>;
    /// The runtime's gauges now: what it holds live, which a frame's end reports as it stands
    /// (`Report::ends`), never as growth.
    fn live(&mut self) -> Gauges;

    /// The runtime's gauges once what its own threads free after the frame's work retired has
    /// gone, which the end of each frame of [`GAUGE_FRAMES`] reports, so that two plays of one
    /// stream read them alike there. A backend whose gauges move on no thread of its own reads
    /// them now.
    fn settled_live(&mut self) -> Gauges {
        self.live()
    }

    /// What the backend skipped so far, of every kind, in one count: the player notes the frame
    /// and call where it first grows (`Report::first_skip`). A backend that skips nothing answers
    /// 0.
    fn skips(&self) -> u64 {
        0
    }

    /// The frame (counted from 0) and the stream position of the call the player plays next, for
    /// a backend that says where it skipped something.
    fn locate(&mut self, _frame: u64, _call: u64) {}

    /// Prepare `dispatches`, read ahead (`prepass.rs`), ahead of their encoding, as a consumer's
    /// pre-pass does: once the call that made the last of their command buffer and their state
    /// has played, in stream order. A backend with no such hook ignores them.
    fn prepare(&mut self, _dispatches: Vec<Ahead>) {}

    /// The committed command buffers that cannot complete with what the player has played, by
    /// stream id: each one's event waits that no played signal or CPU value meets, or a held one
    /// ahead of it on its queue. Told whenever the player looks for command buffers to wait for,
    /// so a backend that waits for a commit of its own accord does not wait for one of these.
    fn held(&mut self, _held: &[u64]) {}

    /// The stream's header marks its announced bytes recorded
    /// ([`FLAG_ANNOUNCED_BYTES_RECORDED`](super::FLAG_ANNOUNCED_BYTES_RECORDED)), told before its
    /// first call: a `synchronizeResource:` of a buffer the backend plays with two copies then
    /// leaves the CPU's copy as the stream's writes made it, for the next `didModifyRange:` to put
    /// into the GPU's. A backend with one form of Managed buffer ignores it.
    fn announced_bytes_recorded(&mut self) {}

    /// The recording device's `hasUnifiedMemory`, from the stream's `m2v.deviceIdentity` record:
    /// how it kept Managed buffers. A backend with one form of Managed buffer ignores it.
    fn recorded_unified_memory(&mut self, _unified: bool) {}

    /// The texture slots a draw or dispatch of pipeline state `pipeline` writes in `stage`, by
    /// index, from the runtime's interface of the state, which says what the function does to
    /// each texture it binds; the player's compares leave out what such a write covers in a
    /// placement heap (`Report::covered`). None where the runtime answers no access: the player
    /// then counts no slot of the state written.
    fn texture_writes(&self, _pipeline: u64, _stage: SlotStage) -> Option<Vec<u64>> {
        None
    }

    /// Whether a command of `command_buffer`, not yet committed, may read or write memory through
    /// anything but its bound slots: an address or a resource ID it loads, an argument buffer, an
    /// indirect command buffer. The words the program may have written as addresses move before
    /// such a command buffer (`held_words`). False must be proven.
    fn reaches_past_slots(&self, _command_buffer: u64) -> bool {
        true
    }

    /// Whether a function of pipeline state `pipeline` may write a buffer bound at its slots:
    /// `None` where it is proven to write none, and otherwise the windows of a compute state's.
    fn writer(&mut self, _pipeline: u64) -> Option<Windows> {
        Some(Windows::new())
    }

    /// Put the 8 bytes `word` at `offset` of `target`, written before with another value, in each
    /// copy the backend keeps of it, by the next command buffer that names the buffer.
    fn move_word(&mut self, target: u64, offset: u64, word: [u8; 8]) -> Result<(), PlayError> {
        self.write(target, offset, &word)
    }

    /// The `gpuResourceID` the program saw of `object`, which the next call makes, from the
    /// stream's first `gpuResourceID` record of it (read ahead): a backend that places objects
    /// at indices of its own choosing places it at that ID's. One that places them as the
    /// recording's runtime did ignores it.
    fn recorded_id(&mut self, _object: u64, _id: u64) {}

    /// Buffer `buffer` was made as a video surface's pages
    /// (`m2v.newDmaBufBufferOfLengthPaddingUnobserved`), which another API decodes pictures into
    /// for the textures over its planes. A backend that makes such a surface as the product does
    /// takes it from here; one that plays the buffer alone ignores it.
    fn video_pages(&mut self, _buffer: u64) {}
}

/// Why a play stopped.
#[derive(Debug)]
pub enum PlayError {
    Stream(StreamError),
    /// The libraries the play would make whose bytes no record and no blob directory holds, each
    /// once, with the position of the first call that makes it. Nothing played.
    AbsentLibraries(Vec<(Hash, u64)>),
    /// A selector, argument or descriptor key the backend does not implement.
    Refused {
        selector: String,
        why: String,
    },
    /// The runtime refused or failed a call.
    Runtime {
        selector: String,
        error: String,
    },
    /// The play's form of Managed buffers is unknown, or not the recording's.
    Managed(ManagedRefusal),
    /// The stream contradicts itself (an object it never made, a wait nothing can meet).
    Invalid(String),
    /// A command buffer's dump could not be written ([`Player::dumping`]).
    Dump(String),
    /// The backend's counters named one counter twice at the play's first read, or a later read
    /// named others than the first, or in another order ([`Backend::counters`]).
    Counters(String),
}

impl fmt::Display for PlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlayError::Stream(error) => write!(f, "stream: {error}"),
            PlayError::AbsentLibraries(absent) => {
                let named: Vec<String> = (absent.iter())
                    .map(|(hash, position)| {
                        format!("{} (call {position})", super::value::hex(hash))
                    })
                    .collect();
                write!(
                    f,
                    "libraries in no record and no blob directory: {}",
                    named.join(", ")
                )
            }
            PlayError::Refused { selector, why } => write!(f, "refused {selector}: {why}"),
            PlayError::Runtime { selector, error } => write!(f, "{selector}: {error}"),
            PlayError::Managed(why) => write!(f, "refused the managed form: {why}"),
            PlayError::Invalid(why) => write!(f, "invalid stream: {why}"),
            PlayError::Dump(why) => write!(f, "dump: {why}"),
            PlayError::Counters(why) => write!(f, "counters: {why}"),
        }
    }
}

impl From<ManagedRefusal> for PlayError {
    fn from(refusal: ManagedRefusal) -> Self {
        PlayError::Managed(refusal)
    }
}

impl From<StreamError> for PlayError {
    fn from(error: StreamError) -> Self {
        PlayError::Stream(error)
    }
}

/// What a play knows of a texture it read: its `MTLPixelFormat`'s raw value and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub pixel_format: u64,
    pub width: u64,
    pub height: u64,
}

/// A present's shown texture whose bytes the player kept (`Player::keeping_presents`): the
/// object, the frame and the texture's shape where the backend gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub object: u64,
    pub frame: u64,
    pub shape: Option<Shape>,
}

/// Which copy of a buffer with two copies a read took ([`Backend::read_copy`]): Metal's Managed
/// buffer keeps the CPU's bytes, which `contents` answers and the program writes, apart from the
/// GPU's, which commands read and write, until `didModifyRange:` or `synchronizeResource:` copies
/// one into the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadCopy {
    /// The CPU's copy, as `contents` answers it.
    Cpu,
    /// The device's copy, read back through a copy of the play's own.
    Device,
}

impl ReadCopy {
    /// The words a check line and a dump name it by.
    pub fn label(self) -> &'static str {
        match self {
            ReadCopy::Cpu => "CPU copy",
            ReadCopy::Device => "device copy, read back",
        }
    }
}

/// One `m2v.check` or present readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    pub object: u64,
    /// The frame it was read in: the presents played before it.
    pub frame: u64,
    pub sha256: Hash,
    /// The recording's own checksum, where the stream holds one.
    pub recorded: Option<Hash>,
    /// A texture write in its placement heap covered some of its bytes since it was last
    /// written (`Report::covered`): not compared.
    pub covered: bool,
    /// A surface's receiver buffer (`Player::receivers`): not compared.
    pub receiver: bool,
    /// Which copy the read took, of a buffer with two copies ([`Backend::read_copy`]).
    pub copy: Option<ReadCopy>,
}

/// An object whose `gpuResourceID` in the runtime is not the one the program saw: the bytes that
/// hold the program's ID name no object of the play. Where the backend gives the documented high
/// word (`word`, [`Backend::resource_word`]), the ID differs where its low word is not the
/// recording's or its high word is not that word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdDiffers {
    pub object: u64,
    pub recorded: u64,
    /// None where the runtime's getter raises.
    pub played: Option<u64>,
    pub word: Option<u32>,
}

/// What one span of a play counted: each of a play's spans of the same names, or of none where
/// it counted nothing (a frame that completed no group).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Fixed by the stream: the same on every play of it, on any runtime.
    pub stream: Counters,
    /// As the runtime executed it: its counters' growth, which differs between runtimes, and
    /// between plays on one runtime where what it records depends on timing.
    pub executed: Counters,
}

impl Counts {
    fn add(&mut self, from: &Counts) {
        self.stream.add(&from.stream);
        self.executed.add(&from.executed);
    }
}

/// What a play did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Each group of command buffers waited for together (normally the one just committed), with
    /// what was counted since the group before. A group's calls are those played before it
    /// completed: the call that waited for it counts in the next.
    pub completed: Vec<(Vec<u64>, Counts)>,
    /// Each frame's counts: the groups completed since the present before.
    pub frames: Vec<Counts>,
    pub checks: Vec<Check>,
    pub ids: Vec<IdDiffers>,
    /// The live recorded ranges a newer one met in part, which the address map ended
    /// (`AddressMap::insert`).
    pub parted: u64,
    /// The escape notes the stream holds (`m2v.bufferEscaped`): none in a stream recorded before
    /// the recorder wrote them.
    pub escape_notes: u64,
    /// The times a texture write covered bytes of another object placed in its placement heap
    /// (`covers`): the checks of such an object, until it is written again, are not compared
    /// (`Check::covered`). Texture writes count from the slots the backend answers
    /// (`Backend::texture_writes`), render passes, blits and the CPU.
    pub covered: u64,
    /// The times a binding (a `set…Buffer…` or a `useHeap:`) took a cover off, as a write: the
    /// stream carries no buffer access, and the binding may be a read, so a difference in that
    /// object's later compares may be the covering texture's bytes.
    pub binding_uncovers: u64,
    /// The placement heaps the player laid out again for the runtime's sizes and alignments
    /// (`relay`).
    pub relaid: Relaid,
    /// The whole play's counts, the player's own work left out. Its calls are the calls played:
    /// where a play stopped, the stopping call is the next.
    pub total: Counts,
    /// Each frame's end, as `frames` counts them.
    pub ends: Vec<End>,
    /// The shown textures whose bytes the player kept, one a listed present.
    pub shown: Vec<Shown>,
    /// The recorded devices other than the one the guest makes its objects on, whose identity
    /// records the play takes nothing from (`Player::guest_device`).
    pub other_devices: Vec<u64>,
    /// The frame and the call (its position in the stream) where the backend first skipped
    /// something (`Backend::skips`): the play is no verdict past it.
    pub first_skip: Option<(u64, u64)>,
    /// Where the play stopped after its last frame (`Player::until_frame`): the command buffers
    /// committed by then that still wait on events no call played signals, in commit order. The
    /// stream's later calls may signal them; at the stream's end such a command buffer is an
    /// invalid stream.
    pub held: Vec<u64>,
}

/// A frame's end: how long the frame took to play, and what the process and the runtime held.
/// None of it is fixed by the stream; it differs between plays.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct End {
    /// Nanoseconds from the end of the frame before (the first call played, for the first) to
    /// this one's, the wait for its work included.
    pub wall_nanos: u64,
    /// The system's clock at the frame's end, in nanoseconds since the Unix epoch: a time to
    /// set the present beside samples another tool takes of the device.
    pub unix_nanos: u64,
    /// The process's resident memory then, in bytes, where the system tells it (`VmRSS` on
    /// Linux).
    pub resident_bytes: Option<u64>,
    /// The runtime's gauges then (`Backend::live`).
    pub live: Gauges,
    /// Where the frame's wall time went.
    pub times: Times,
}

/// Where a frame's wall time went, as the player sees it from outside the runtime: the
/// nanoseconds its thread spent in each kind of work, and beside them the GPU's busy time. The
/// runtime's own threads are not in it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Times {
    /// Reading and decoding the stream: its calls, and the blobs a write takes.
    pub stream: u64,
    /// Putting bytes in the runtime's memory (`Backend::write`).
    pub write: u64,
    /// Reading bytes back for checks and dumps (`Backend::read`).
    pub read: u64,
    /// Waiting for command buffers to complete (`Backend::wait`).
    pub wait: u64,
    /// Calls that make or release a buffer, texture, heap or block, and the longest one.
    pub resource: u64,
    pub resource_max: u64,
    /// Of `resource`, the calls that make a texture (a selector that starts with `newTexture`:
    /// a device's, a heap's, a buffer's and a view's).
    pub texture: u64,
    /// Calls that make a library, a function or a pipeline state, and the longest one.
    pub pipeline: u64,
    pub pipeline_max: u64,
    /// Every other call the runtime runs: encoders and their commands, commits, other objects.
    pub other: u64,
    /// The host's copies from the guest's RAM, which the backend stages and copies: the
    /// recording's plumbing, the player's share and not the runtime's.
    pub upload: u64,
    /// Reading the runtime's counters (`Backend::counters`).
    pub count: u64,
    /// The command buffers the frame waited for that completed with no GPU interval
    /// (`Backend::gpu_interval`) or one of no length, which `gpu_busy` cannot hold, and the part
    /// of `wait` spent waiting for them.
    pub untimed_waits: u64,
    pub untimed_wait: u64,
    /// The union of the GPU intervals of the command buffers the frame waited for
    /// (`Backend::gpu_interval`); 0 where the backend gives none.
    pub gpu_busy: u64,
    /// The longest of those intervals, one command buffer's, and that command buffer's stream id,
    /// the first of equal ones; 0 and 0 where the backend gives none.
    pub gpu_longest: u64,
    pub gpu_longest_cb: u64,
}

impl Times {
    /// What of `wall` the player's thread spent on none of the kinds above: the player's own
    /// work.
    pub fn player(&self, wall: u64) -> u64 {
        let host = [
            self.stream,
            self.write,
            self.read,
            self.wait,
            self.resource,
            self.pipeline,
            self.other,
            self.upload,
            self.count,
        ];
        wall.saturating_sub(host.iter().sum())
    }

    fn add(&mut self, cost: Cost, nanos: u64) {
        match cost {
            Cost::Resource => {
                self.resource += nanos;
                self.resource_max = self.resource_max.max(nanos);
            }
            Cost::Pipeline => {
                self.pipeline += nanos;
                self.pipeline_max = self.pipeline_max.max(nanos);
            }
            Cost::Other => self.other += nanos,
            Cost::Upload => self.upload += nanos,
        }
    }
}

/// What a backend call's time counts as (`Times`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cost {
    Resource,
    Pipeline,
    Upload,
    Other,
}

impl Cost {
    /// The cost of a call of `selector`, which makes an object or runs a method; a release's is
    /// its object's (`Player::resources`).
    fn of(selector: &str) -> Cost {
        const RESOURCES: [&str; 5] = [
            "newBuffer",
            "newTexture",
            "newHeap",
            "m2v.newBlock",
            "m2v.newBufferInBlock",
        ];
        const PIPELINES: [&str; 3] = ["newLibrary", "newDefaultLibrary", "newFunction"];
        if RESOURCES.iter().any(|p| selector.starts_with(p)) {
            Cost::Resource
        } else if selector.starts_with("m2v.copyFromGuestRam") {
            Cost::Upload
        } else if PIPELINES.iter().any(|p| selector.starts_with(p))
            || (selector.starts_with("new") && selector.contains("PipelineState"))
        {
            Cost::Pipeline
        } else {
            Cost::Other
        }
    }
}

/// The address arguments `value` holds, at any depth.
fn addresses(value: &Value) -> u64 {
    match value {
        Value::Address(_) => 1,
        Value::List(items) => items.iter().map(addresses).sum(),
        Value::Map(entries) => entries.iter().map(|(_, item)| addresses(item)).sum(),
        _ => 0,
    }
}

/// The nanoseconds since `began`.
fn since(began: std::time::Instant) -> u64 {
    u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Run `call` on `backend`, its time counted in `times` as `cost`.
fn timed<B: Backend>(
    backend: &mut B,
    times: &mut Times,
    call: &Call,
    cost: Cost,
) -> Result<Made, PlayError> {
    let began = std::time::Instant::now();
    let made = backend.call(call);
    let nanos = since(began);
    times.add(cost, nanos);
    if cost == Cost::Resource && call.selector.starts_with("newTexture") {
        times.texture += nanos;
    }
    made
}

/// The nanoseconds `intervals` cover, where they overlap counted once.
fn covered(intervals: &mut [(u64, u64)]) -> u64 {
    intervals.sort_unstable();
    let (mut total, mut reach) = (0, 0);
    for &(start, end) in intervals.iter() {
        let start = start.max(reach);
        if end > start {
            total += end - start;
            reach = end;
        }
    }
    total
}

/// The process's resident memory in bytes: on macOS its physical footprint (`proc_pid_rusage`),
/// which on Apple's GPUs holds the process's GPU memory too.
#[cfg(target_os = "macos")]
fn resident_bytes() -> Option<u64> {
    // SAFETY: `info` is a valid rusage_info_v4 for the call to fill, the flavour it names.
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let buffer = (&mut info as *mut libc::rusage_info_v4).cast::<libc::rusage_info_t>();
    // SAFETY: as above; the process's own pid.
    let read = unsafe { libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, buffer) };
    (read == 0).then_some(info.ri_phys_footprint)
}

/// The process's resident memory in bytes: `VmRSS` of `/proc/self/status`, where there is one.
#[cfg(not(target_os = "macos"))]
fn resident_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmRSS:"))?;
    let kib = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(kib * 1024)
}

/// The placement heaps whose layout the player changed for the runtime's answers: how many, the
/// offsets it moved in them and the bytes it added to their sizes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Relaid {
    /// The heaps laid out again.
    pub heaps: u64,
    /// The offsets the stream placed at that moved.
    pub moved: u64,
    /// The bytes added to the heaps' sizes.
    pub grown: u64,
}

fn counted(counts: &Counts) -> String {
    let pairs = |counters: &Counters| -> String {
        let pairs = counters.iter();
        pairs
            .map(|(key, value)| format!(" {key}={value}"))
            .collect()
    };
    let (stream, executed) = (pairs(&counts.stream), pairs(&counts.executed));
    format!(" stream{stream} executed{executed}")
}

impl Report {
    /// What a verdict line adds where the backend skipped something: past the first skip, the
    /// play is no verdict.
    pub fn verdict_note(&self) -> Option<String> {
        let (frame, call) = self.first_skip?;
        Some(format!("not a verdict past frame {frame}, call {call}"))
    }

    /// The report's lines (`docs/REPLAY-STREAM.md`, section 10).
    pub fn lines(&self) -> Vec<String> {
        let mut lines = self.lines_but_frames();
        // The frames' lines follow the completed groups' (one line each).
        let at = self.completed.len();
        let frames = (0..self.frames.len()).flat_map(|frame| self.frame_lines(frame));
        lines.splice(at..at, frames);
        lines
    }

    /// Frame `at`'s lines: its counts (`frame`) and its end (`end`).
    pub fn frame_lines(&self, at: usize) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(counters) = self.frames.get(at) {
            lines.push(format!("frame {at}{}", counted(counters)));
        }
        if let Some(end) = self.ends.get(at) {
            let resident =
                (end.resident_bytes).map_or(String::new(), |r| format!(" resident_bytes={r}"));
            let live: String = (end.live.iter())
                .map(|(key, value)| format!(" {key}={value}"))
                .collect();
            let t = &end.times;
            lines.push(format!(
                "end {at} wall_nanos={} unix_nanos={}{resident} times stream={} write={} read={} wait={} \
                 resource={} resource_max={} texture={} pipeline={} pipeline_max={} other={} \
                 upload={} \
                 count={} player={} untimed_waits={} untimed_wait={} gpu_busy={} gpu_longest={} \
                 gpu_longest_cb={} live{live}",
                end.wall_nanos,
                end.unix_nanos,
                t.stream,
                t.write,
                t.read,
                t.wait,
                t.resource,
                t.resource_max,
                t.texture,
                t.pipeline,
                t.pipeline_max,
                t.other,
                t.upload,
                t.count,
                t.player(end.wall_nanos),
                t.untimed_waits,
                t.untimed_wait,
                t.gpu_busy,
                t.gpu_longest,
                t.gpu_longest_cb,
            ));
        }
        lines
    }

    /// The lines but the frames' (`frame_lines`): for a report that wrote each frame's as it
    /// ended (`Player::with_frame_lines`).
    pub fn lines_but_frames(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for (ids, counters) in &self.completed {
            let ids: String = ids.iter().map(|id| format!(" #{id}")).collect();
            lines.push(format!("completed{ids}{}", counted(counters)));
        }
        if !self.held.is_empty() {
            let ids: String = self.held.iter().map(|id| format!(" #{id}")).collect();
            lines.push(format!(
                "held{ids}: committed before the play stopped after its last frame, waiting on \
                 events no call played signals"
            ));
        }
        for shown in &self.shown {
            let shape = shown.shape.map_or("shape unknown".to_owned(), |shape| {
                format!(
                    "format {} width {} height {}",
                    shape.pixel_format, shape.width, shape.height
                )
            });
            lines.push(format!(
                "shown #{} frame {} {shape}",
                shown.object, shown.frame
            ));
        }
        for check in &self.checks {
            let verdict = match check.recorded {
                _ if check.receiver => "receiver",
                _ if check.covered => "covered",
                None => "unrecorded",
                Some(recorded) if recorded == check.sha256 => "match",
                Some(_) => "differs",
            };
            let sha = super::value::hex(&check.sha256);
            let copy = check
                .copy
                .map_or(String::new(), |copy| format!(" ({})", copy.label()));
            lines.push(format!(
                "check #{} frame {} {sha} {verdict}{copy}",
                check.object, check.frame
            ));
        }
        for id in &self.ids {
            let played = id
                .played
                .map_or("none".to_owned(), |played| format!("{played:#x}"));
            let word = id
                .word
                .map_or(String::new(), |word| format!(" word {word:#x}"));
            lines.push(format!(
                "id #{} {:#x} {played}{word}",
                id.object, id.recorded
            ));
        }
        if !self.other_devices.is_empty() {
            let devices: String = (self.other_devices.iter())
                .map(|d| format!(" #{d}"))
                .collect();
            lines.push(format!("devices apart from the guest's:{devices}"));
        }
        if self.covered > 0 {
            let checks = self.checks.iter().filter(|check| check.covered).count();
            lines.push(format!(
                "covered {}: texture writes over other objects of a placement heap; {checks} \
                 checks they covered not compared; {} covers taken off by a binding, which may \
                 be a read",
                self.covered, self.binding_uncovers
            ));
        }
        let receivers = self.checks.iter().filter(|check| check.receiver).count();
        if receivers > 0 {
            lines.push(format!(
                "receivers: {receivers} checks of surfaces' receiver buffers not compared; the \
                 textures over the surfaces hold the texels"
            ));
        }
        if self.parted > 0 {
            lines.push(format!("parted {}", self.parted));
        }
        let relaid = self.relaid;
        if relaid.heaps > 0 {
            lines.push(format!(
                "relaid {} moved {} grown {}",
                relaid.heaps, relaid.moved, relaid.grown
            ));
        }
        let times = self.ends.iter().map(|end| end.times);
        let (untimed, untimed_wait, wait) = times.fold((0, 0, 0), |(n, u, w), t| {
            (n + t.untimed_waits, u + t.untimed_wait, w + t.wait)
        });
        lines.push(format!(
            "untimed waits {untimed}: command buffers waited for with no GPU interval, \
             {untimed_wait} ns of the frames' {wait} ns of waits"
        ));
        lines.extend(super::handover::line(&self.frames));
        lines.push(format!("total{}", counted(&self.total)));
        lines
    }
}

/// What the player knows of an object.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Device,
    CommandBuffer,
    /// An object a command buffer or an encoder made.
    Encoder,
    Event,
    Other,
}

/// A command buffer not yet waited for.
#[derive(Default)]
struct Pending {
    queue: u64,
    waits: Vec<(u64, u64)>,
    signals: Vec<(u64, u64)>,
    committed: bool,
    /// Released by the stream while it could not yet be waited for.
    released: bool,
}

/// Whether `selector` makes a texture descriptor (`docs/REPLAY-STREAM.md`, section 9).
fn makes_texture_descriptor(selector: &str) -> bool {
    selector == "m2v.textureDescriptor" || selector.starts_with("MTLTextureDescriptor.")
}

/// Whether `selector` makes a texture over its receiver, a buffer (`docs/REPLAY-STREAM.md`,
/// section 5).
pub(super) fn makes_texture_over_buffer(selector: &str) -> bool {
    matches!(
        selector,
        "newTextureWithDescriptor:offset:bytesPerRow:"
            | "newTiledTextureWithDescriptor:offset:bytesPerRow:"
            | "newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:"
    )
}

/// Whether `selector` copies between a buffer and a texture, in either direction: the buffer's
/// bytes are a texture's texels there, not memory a shader loads from.
fn copies_between_buffer_and_texture(selector: &str) -> bool {
    (selector.starts_with("copyFromBuffer:") && selector.contains("toTexture:"))
        || (selector.starts_with("copyFromTexture:") && selector.contains("toBuffer:"))
}

/// Push every object `value` names, at any depth of its lists and maps.
fn objects_in(value: &Value, objects: &mut Vec<u64>) {
    match value {
        Value::Object(object) if *object != 0 => objects.push(*object),
        Value::List(values) => values.iter().for_each(|value| objects_in(value, objects)),
        Value::Map(fields) => fields
            .iter()
            .for_each(|(_, value)| objects_in(value, objects)),
        _ => {}
    }
}

/// Plays one stream on one backend.
pub struct Player<'b, B: Backend> {
    backend: &'b mut B,
    addresses: AddressMap,
    /// The live buffers the stream noted escaped (`m2v.bufferEscaped`), with the note's kind: a
    /// written word whose value lies in one's range may be its address (section 5).
    escaped: HashMap<u64, u64>,
    /// The written words in a noted buffer's range that play as recorded so far.
    held_words: HeldWords,
    /// The live blocks.
    blocks: HashSet<u64>,
    kinds: HashMap<u64, Kind>,
    /// Each live object's device and the number of objects made before it.
    owner: HashMap<u64, (u64, u64)>,
    /// The objects a device's release dropped with it that the stream has not released since:
    /// Metal's objects keep their device, so a program may release them after it.
    dropped: HashSet<u64>,
    made_count: u64,
    pending: HashMap<u64, Pending>,
    /// The committed command buffers not yet waited for, in commit order.
    committed: Vec<u64>,
    /// Each event's value as far as the stream has set or completed it.
    events: HashMap<u64, u64>,
    /// The live objects whose `gpuResourceID` the player compared.
    compared: HashSet<u64>,
    /// The live texture descriptors marked `outside` and the textures made of them: objects outside
    /// the program's IDs, whose `gpuResourceID` the program never saw (section 5).
    outside: HashSet<u64>,
    /// The placement heaps' layouts on the runtime, read ahead, by heap.
    layouts: HashMap<u64, Layout>,
    /// The recorded device the guest makes its objects on, read ahead: the one that most calls
    /// making an object have as their receiver (the lowest id of a tie). Only its identity record
    /// tells the backend the Managed form; none where no call makes an object on a device.
    guest_device: Option<u64>,
    /// The ID the program saw of each object, read ahead: its first `gpuResourceID` record's
    /// answer, by the object and the position of the call that made it.
    recorded_ids: HashMap<(u64, u64), u64>,
    /// The buffers the stream reaches only as texels, read ahead, by the object and the position
    /// of the call that made it: a texture is made over each, and no call names it as an argument
    /// in its life but a copy between it and a texture (section 5).
    texel_only: HashSet<(u64, u64)>,
    /// The live objects of `texel_only`, by the object.
    texel_only_live: HashSet<u64>,
    /// The next call's position: the calls stepped so far.
    position: u64,
    /// The compute dispatches to prepare, read ahead, by the position they are due at.
    prepass: Prepass,
    /// The names of the backend's counters, from the play's first read (`begin_counts`).
    names: Arc<CounterNames>,
    /// The names of the counts the stream fixes ([`FIXED`]).
    fixed_names: Arc<CounterNames>,
    /// The last read of the backend's counters, read into again at each read (`read_counters`).
    read: CounterRead,
    /// The backend's counters where the group being played began, at the positions of `names`.
    baseline: Vec<u64>,
    /// The counts the stream fixes, since the last group, at their positions in [`FIXED`].
    fixed: [u64; FIXED.len()],
    /// What the live encoders' buffer slots hold, for the binds the stream fixes.
    binds: Binds,
    frame: Counts,
    /// When the frame being played began: the first call played, or the frame before's end.
    frame_began: Option<std::time::Instant>,
    /// Where the frame's wall time went so far, and the GPU intervals of the command buffers it
    /// waited for.
    times: Times,
    intervals: Vec<(u64, u64)>,
    /// The live objects that calls of `Cost::Resource` made, whose release costs as theirs.
    resources: HashSet<u64>,
    report: Report,
    /// The last frame to play (`until_frame`), counted from 0 as `Report::frames` counts them.
    last_frame: Option<usize>,
    /// The flag that stops the play at its next frame end (`stopping_on`), and the frame that was
    /// playing when the player first saw it set.
    stop: Option<(&'b AtomicBool, Option<usize>)>,
    /// Whether the player plays the state records and presents alone (`states_only`).
    states_only: bool,
    /// The frames whose shown texture the player checks at their `m2v.present`
    /// (`checking_presents`), counted as `last_frame` is.
    checked_presents: BTreeSet<u64>,
    /// Where the checked presents' bytes go (`keeping_presents`).
    presents_dir: Option<PathBuf>,
    /// Where each frame's lines go as it ends (`with_frame_lines`).
    frame_out: Option<&'b mut dyn Write>,
    /// What texture writes covered in placement heaps (`Report::covered`).
    covers: Covers,
    /// The live buffers a texture over a surface's plane was made on
    /// (`newTextureWithDescriptor:iosurface:plane:`), which stand for the surfaces' pages. A
    /// runtime may keep the texels apart from the buffer, as the product does: their checks are
    /// compared on no runtime, and the textures' own carry the bytes.
    receivers: HashSet<u64>,
    /// The runtime's size of each texture the stream places in a placement heap, read ahead, by
    /// the texture and the position of the call that places it.
    placed_sizes: HashMap<(u64, u64), u64>,
    /// The command buffers whose buffers the play writes out as each completes (`dumping`).
    dump: Option<Dump>,
}

/// A play's dump of command buffers ([`Player::dumping`]): which, where, and what each named.
struct Dump {
    command_buffers: dumps::CommandBufferList,
    dir: PathBuf,
    /// The live buffers.
    buffers: HashSet<u64>,
    /// Each encoder a listed command buffer made: that command buffer.
    encoders: HashMap<u64, u64>,
    /// The buffers each listed command buffer's encoders named, until it completes.
    named: HashMap<u64, BTreeSet<u64>>,
    /// The colour attachments the play's render passes store.
    stores: dumps::Stores,
    /// The texture parts each listed command buffer's render passes stored, and the first level
    /// and slice of each texture its compute encoders bound, until it completes.
    stored: HashMap<u64, BTreeMap<u64, BTreeSet<Part>>>,
    /// The listed command buffers that completed and are not yet written out.
    completed: Vec<u64>,
}

/// A call the player makes of its own: `selector` on `receiver` with `args`, making `result`.
fn own_call(selector: &str, receiver: u64, result: u64, args: &[Value]) -> Call {
    Call {
        selector: Arc::from(selector),
        receiver,
        result,
        args: args.to_vec(),
        answers: Vec::new(),
    }
}

fn invalid(why: impl Into<String>) -> PlayError {
    PlayError::Invalid(why.into())
}

/// Where an upload's data lands: in `target`, each piece (the `pieces` argument's entry of that
/// index) from the target's byte paired with it.
pub(super) struct Upload {
    pub target: u64,
    pub pieces: Vec<(u64, usize)>,
}

/// The argument of an upload that lists its pieces, `[[byte, data], ...]`.
const PIECES: usize = 1;

/// The data of piece `entry` of an upload's `args` ([`upload`] checked it is bytes).
pub(super) fn piece(args: &[Value], entry: usize) -> &[u8] {
    match &args[PIECES].as_list().expect("an upload's pieces")[entry] {
        Value::List(pair) => pair[1].as_bytes().expect("a piece's bytes"),
        _ => unreachable!("an upload's piece"),
    }
}

/// The guest RAM runs of a copy back to it, each `[byte, [start, end]]`: each byte of the buffer
/// and its run's length. The runs' addresses are the host's, which nothing reads.
pub(super) fn placed_runs(runs: &Value) -> Option<Vec<(u64, u64)>> {
    let placed = |run: &Value| match run.as_list()? {
        [at, run] => match run.as_uints().as_deref() {
            Some(&[start, end]) if start <= end => Some((at.as_uint()?, end - start)),
            _ => None,
        },
        _ => None,
    };
    runs.as_list()?.iter().map(placed).collect()
}

/// Where the data of `call` lands, where it is a copy from the guest's RAM
/// (`m2v.copyFromGuestRam`, `m2v.copyFromGuestRamAt`; `docs/REPLAY-STREAM.md`, section 7):
/// `[buffer, [[byte, data], ...]]`, the data resolved bytes.
pub(super) fn upload(call: &Call) -> Result<Option<Upload>, PlayError> {
    if !matches!(
        &*call.selector,
        "m2v.copyFromGuestRam" | "m2v.copyFromGuestRamAt"
    ) {
        return Ok(None);
    }
    let bad = |what: &str| invalid(format!("{}: {what}", call.selector));
    let target = call.args.first().and_then(Value::as_object);
    let target = target.ok_or_else(|| bad("argument 0 is no buffer"))?;
    let entries = call.args.get(PIECES).and_then(Value::as_list);
    let entries = entries.ok_or_else(|| bad("argument 1 is no list of pieces"))?;
    let pieces = entries
        .iter()
        .enumerate()
        .map(|(entry, pair)| match pair.as_list() {
            Some([at, Value::Bytes(_)]) => at.as_uint().map(|at| (at, entry)),
            _ => None,
        });
    let pieces: Option<Vec<_>> = pieces.collect();
    let pieces = pieces.ok_or_else(|| bad("a piece is no [byte, data]"))?;
    Ok(Some(Upload { target, pieces }))
}

/// The plain Metal call a record of the host's own plumbing stands for
/// (`docs/REPLAY-STREAM.md`, section 4): a buffer the host made exportable, or whose texture
/// rows may keep bytes between them, is `newBufferWithLength:options:`; a queue it kept apart,
/// `newCommandQueue`, or `newCommandQueueWithMaxCommandBufferCount:` of the count the program
/// asked for. None for an exported buffer the host did not make (result 0): the program then made
/// its buffer by a later call.
fn plain(mut call: Call) -> Option<Call> {
    match &*call.selector {
        "m2v.newBufferOfLengthPaddingUnobserved"
        | "m2v.newExportableBufferOfLength"
        | "m2v.newDmaBufBufferOfLengthPaddingUnobserved" => {
            if call.result == 0 {
                return None;
            }
            call.selector = Arc::from("newBufferWithLength:options:");
            call.args.truncate(2);
        }
        "m2v.newCommandQueueUnshared" => call.selector = Arc::from("newCommandQueue"),
        "m2v.newCommandQueueUnsharedWithMaxCommandBufferCount:" => {
            call.selector = Arc::from("newCommandQueueWithMaxCommandBufferCount:");
        }
        _ => {}
    }
    Some(call)
}

/// Whether the host committed the command buffer of `m2v.commitPart` `call`: where its answer `cut`
/// is `"Cut"`, or absent; not where it is `"Fails"` or `{Whole: reason}`.
fn cut(call: &Call) -> Result<bool, PlayError> {
    let Some(cut) = call.answer("cut") else {
        return Ok(true);
    };
    match cut {
        Value::Str(cut) if cut == "Cut" => Ok(true),
        Value::Str(cut) if cut == "Fails" => Ok(false),
        Value::Map(whole) if whole.len() == 1 && &*whole[0].0 == "Whole" => Ok(false),
        _ => Err(invalid(format!("m2v.commitPart's cut {cut}"))),
    }
}

/// The bytes `descriptor`, a `newBufferWithDescriptor:` map, says the buffer was made with (its
/// `contents`): a copied buffer's, or a no-copy one's at its making. The backend's making takes
/// them with the descriptor, so a buffer that plays with two copies starts its GPU copy from them,
/// and the player writes them once the buffer is made (`docs/REPLAY-STREAM.md`, section 5).
fn copied(descriptor: &Value) -> Option<Vec<u8>> {
    let fields = descriptor.as_map()?;
    let (_, contents) = fields.iter().find(|(key, _)| &**key == "contents")?;
    contents.as_bytes().map(<[u8]>::to_vec)
}

/// The program's waits for a command buffer, as a stream records them: names of records, not
/// waits (the player's own waits are its backend's, under `gpu::wait`). Spelled in pieces so the
/// check that every device wait is bounded (`gpu::tests`) finds none here.
pub const WAIT_COMPLETED: &str = concat!("waitUntil", "Completed");
pub const WAIT_SCHEDULED: &str = concat!("waitUntil", "Scheduled");

/// The calls whose first argument is data the GPU reads as constants, which may hold addresses.
fn sets_bytes(selector: &str) -> bool {
    selector.starts_with("set") && selector.ends_with("Bytes:length:atIndex:")
}

/// Whether a states-only play (`Player::states_only`) plays a call of `selector`: the device and
/// its identity, a library, function or dynamic library made, a render or compute pipeline state
/// made, and a present.
fn states_only_keeps(selector: &str) -> bool {
    selector == "m2v.present"
        || selector == "MTLCreateSystemDefaultDevice"
        || selector == "m2v.deviceIdentity"
        || selector.starts_with("newLibrary")
        || selector.starts_with("newFunction")
        || selector.starts_with("newDynamicLibrary")
        || selector.starts_with("newRenderPipelineState")
        || selector.starts_with("newComputePipelineState")
}

impl<'b, B: Backend> Player<'b, B> {
    pub fn new(backend: &'b mut B) -> Self {
        let fixed_names =
            CounterNames::new(&FIXED).expect("each count the stream fixes named once");
        let report = Report::default();
        Player {
            backend,
            addresses: AddressMap::default(),
            escaped: HashMap::new(),
            held_words: HeldWords::default(),
            blocks: HashSet::new(),
            kinds: HashMap::new(),
            owner: HashMap::new(),
            dropped: HashSet::new(),
            made_count: 0,
            pending: HashMap::new(),
            committed: Vec::new(),
            events: HashMap::new(),
            compared: HashSet::new(),
            outside: HashSet::new(),
            layouts: HashMap::new(),
            guest_device: None,
            recorded_ids: HashMap::new(),
            texel_only: HashSet::new(),
            texel_only_live: HashSet::new(),
            position: 0,
            prepass: Prepass::default(),
            names: Arc::default(),
            fixed_names: Arc::new(fixed_names),
            read: CounterRead::default(),
            baseline: Vec::new(),
            fixed: [0; FIXED.len()],
            binds: Binds::default(),
            frame: Counts::default(),
            frame_began: None,
            times: Times::default(),
            intervals: Vec::new(),
            resources: HashSet::new(),
            report,
            last_frame: None,
            stop: None,
            states_only: false,
            checked_presents: BTreeSet::new(),
            presents_dir: None,
            frame_out: None,
            covers: Covers::default(),
            receivers: HashSet::new(),
            placed_sizes: HashMap::new(),
            dump: None,
        }
    }

    /// The player that stops after frame `last`'s `m2v.present`, counted from 0 as
    /// `Report::frames` counts them: it completes the work committed so far that can complete and
    /// reports as at the stream's end. A command buffer committed by then that waits on an event
    /// no call played signals is held (`Report::held`), not an invalid stream: the calls past the
    /// stop may signal it.
    pub fn until_frame(mut self, last: usize) -> Self {
        self.last_frame = Some(last);
        self
    }

    /// The player that, once `flag` is set (a caller's signal handler sets it), stops after the
    /// frame then playing ends, as [`until_frame`](Self::until_frame) stops after its last frame:
    /// the play ends at a frame and the caller tears its device down as at any end, where a kill
    /// would end it inside one. A call that never returns keeps it from stopping.
    pub fn stopping_on(mut self, flag: &'b AtomicBool) -> Self {
        self.stop = Some((flag, None));
        self
    }

    /// The player that plays a stream's device, library, function and pipeline state records
    /// alone, and its presents, so its frames and its range end where they end: every other call
    /// is passed over (`states_only_keeps`). Its pipeline states are made as a play of the whole
    /// stream makes them; it runs no command and writes no memory.
    pub fn states_only(mut self) -> Self {
        self.states_only = true;
        self
    }

    /// The player that, at the `m2v.present` of each frame in `frames` (counted from 0 as
    /// `Report::frames` counts them), checks the texture the present shows as an `m2v.check` of
    /// it with no recorded checksum would: a `Check` of that frame, so two plays' pictures there
    /// compare by digest. The readback is the player's own work, out of every
    /// count, and its time is the frame's `read`: a play timed for a verdict checks no present.
    pub fn checking_presents(mut self, frames: impl IntoIterator<Item = u64>) -> Self {
        self.checked_presents = frames.into_iter().collect();
        self
    }

    /// The player that, at each present it checks (`checking_presents`), also writes the shown
    /// texture's bytes to `frame-F.bytes` in `dir` and reports its shape (`Report::shown`), so
    /// two plays' pictures that differ there can be read texel by texel.
    /// The bytes are the program's picture: they stay where the play ran.
    pub fn keeping_presents(mut self, dir: PathBuf) -> Self {
        self.presents_dir = Some(dir);
        self
    }

    /// The player that writes each frame's lines (`Report::frame_lines`) to `out` as the frame
    /// ends, flushed, so that a play that never ends leaves the frames it finished.
    pub fn with_frame_lines(mut self, out: &'b mut dyn Write) -> Self {
        self.frame_out = Some(out);
        self
    }

    /// The player that, once each command buffer whose stream id `command_buffers` holds
    /// completed, writes every buffer its encoders named into `dir`, with the ranges of it the
    /// cover rule held covered then, and every colour attachment its render passes stored, the
    /// parts of it they stored, covered whole where the rule held any byte of it covered then
    /// (`dumps.rs`): the per-command-buffer compare of two plays
    /// ([`compare_dumps`](super::compare_dumps)) reads them. A listed command buffer's buffers are
    /// read after the wait that saw it complete, before the next call plays.
    pub fn dumping(mut self, command_buffers: dumps::CommandBufferList, dir: PathBuf) -> Self {
        self.dump = Some(Dump {
            command_buffers,
            dir,
            buffers: HashSet::new(),
            encoders: HashMap::new(),
            named: HashMap::new(),
            stores: dumps::Stores::default(),
            stored: HashMap::new(),
            completed: Vec::new(),
        });
        self
    }

    /// Play every call of `stream`; the report holds what ran, whether or not it all did.
    pub fn play(mut self, stream: &mut StreamReader) -> (Report, Result<(), PlayError>) {
        let ended = match self.begin_counts() {
            Err(error) => Err(error),
            Ok(start) => {
                // What the player's own work counted (`uncounted`), at the positions of `names`.
                let mut left_out = vec![0; start.len()];
                if stream.flags() & super::FLAG_ANNOUNCED_BYTES_RECORDED != 0 {
                    self.backend.announced_bytes_recorded();
                }
                // The read-ahead's asks of placement-heap sizes are the player's own work.
                let ahead = self.uncounted(&mut left_out, |player| player.read_ahead(stream));
                let result = ahead.and_then(|()| self.all(stream, &mut left_out));
                let ended = result.and_then(|stopped| self.finish(stopped));
                let ended = ended.and_then(|()| self.dump_completed(&mut left_out));
                let total = self.total(&start, &left_out);
                ended.and(total)
            }
        };
        self.report.covered = self.covers.covers;
        self.report.binding_uncovers = self.covers.binding_uncovers;
        (self.report, ended)
    }

    /// Play the calls to the stream's end or to the last frame: whether the play stopped after
    /// its last frame (`until_frame`).
    fn all(&mut self, stream: &mut StreamReader, left_out: &mut [u64]) -> Result<bool, PlayError> {
        loop {
            self.frame_began.get_or_insert_with(std::time::Instant::now);
            let began = std::time::Instant::now();
            let next = stream.next_call()?;
            self.times.stream += since(began);
            let Some(call) = next else {
                return Ok(false);
            };
            let issued = self.issued(&call);
            let bound = self.bound(&call);
            let (frame, skips) = (self.report.frames.len() as u64, self.backend.skips());
            self.backend.locate(frame, self.position);
            self.step(stream, call, left_out)?;
            if self.report.first_skip.is_none() && self.backend.skips() > skips {
                self.report.first_skip = Some((frame, self.position));
            }
            if let Some(due) = self.prepass.due(self.position) {
                self.backend.prepare(due);
            }
            self.position += 1;
            self.fixed[CALLS] += 1;
            if let Some(issued) = issued {
                self.fixed[issued] += 1;
            }
            for (at, count) in bound.into_iter().enumerate() {
                self.fixed[BOUND + at] += count;
            }
            self.dump_completed(left_out)?;
            let ended = self.report.frames.len();
            if (self.last_frame).is_some_and(|last| ended > last) {
                return Ok(true);
            }
            if let Some((flag, playing)) = &mut self.stop {
                if flag.load(Ordering::Relaxed) && ended > *playing.get_or_insert(ended) {
                    return Ok(true);
                }
            }
        }
    }

    /// Note the ID the program saw of each object by its making (`recorded_ids`) and the buffers
    /// the stream reaches only as texels (`texel_only`), and lay out each placement heap for the
    /// runtime's answers (`relay`). A stream error ends the reading: the play meets it where it
    /// lies, as it meets a placement whose size the runtime does not answer.
    ///
    /// Err: the libraries the play would make up to its last frame whose bytes are nowhere, all of
    /// them at once ([`PlayError::AbsentLibraries`]).
    fn read_ahead(&mut self, stream: &StreamReader) -> Result<(), PlayError> {
        let mut ahead = stream.reopened()?;
        let mut position = 0;
        // The position of the call that made each object.
        let mut made_at: HashMap<u64, u64> = HashMap::new();
        // Each live texture descriptor's calls: the one that made it, then its setters.
        let mut descriptors: HashMap<u64, Vec<Call>> = HashMap::new();
        // Each placement heap's recorded size and, by offset, the most bytes and the largest
        // alignment the runtime answers for what the stream places there.
        let mut heaps: HashMap<u64, (u64, Placements)> = HashMap::new();
        // The objects made on each recorded device.
        let mut made_on: BTreeMap<u64, u64> = BTreeMap::new();
        // The buffers a texture is made over, and the objects a call names as an argument but a
        // copy between a buffer and a texture, by the object and its making's position.
        let mut over: HashSet<(u64, u64)> = HashSet::new();
        let mut named: HashSet<(u64, u64)> = HashSet::new();
        // The frames ended so far, and the libraries whose bytes are nowhere.
        let mut frames = 0;
        let mut absent: Vec<(Hash, u64)> = Vec::new();
        while let Ok(Some(call)) = ahead.next_call() {
            if &*call.selector == "m2v.present" {
                frames += 1;
            }
            if let ("newLibraryWithData:error:", Some(Value::Blob(hash))) =
                (&*call.selector, call.args.first())
            {
                let played = self.last_frame.is_none_or(|last| frames <= last);
                if played && !ahead.holds(hash) && absent.iter().all(|(known, _)| known != hash) {
                    absent.push((*hash, position));
                }
            }
            self.prepass.see(position, &call);
            if &*call.selector == "MTLCreateSystemDefaultDevice" {
                made_on.entry(call.result).or_default();
            } else if call.result != 0 {
                if let Some(made) = made_on.get_mut(&call.receiver) {
                    *made += 1;
                }
            }
            if call.result != 0 {
                made_at.insert(call.result, position);
            }
            if makes_texture_over_buffer(&call.selector) {
                if let Some(&at) = made_at.get(&call.receiver) {
                    over.insert((call.receiver, at));
                }
            }
            if !copies_between_buffer_and_texture(&call.selector) {
                let mut objects = Vec::new();
                for arg in &call.args {
                    objects_in(arg, &mut objects);
                }
                for object in objects {
                    if let Some(&at) = made_at.get(&object) {
                        named.insert((object, at));
                    }
                }
            }
            let answer = call.answer("gpuResourceID").and_then(Value::as_uint);
            if let (Some(id), "gpuResourceID") = (answer, &*call.selector) {
                if let Some(&at) = made_at.get(&call.receiver) {
                    self.recorded_ids.entry((call.receiver, at)).or_insert(id);
                }
            }
            match &*call.selector {
                "release" => {
                    descriptors.remove(&call.receiver);
                }
                "newHeapWithDescriptor:" => {
                    if let Some(size) = placement_heap(&call) {
                        heaps.insert(call.result, (size, BTreeMap::new()));
                    }
                }
                selector if call.result != 0 && makes_texture_descriptor(selector) => {
                    descriptors.insert(call.result, vec![call]);
                }
                selector => match descriptors.get_mut(&call.receiver) {
                    Some(calls) => calls.push(call),
                    None => {
                        let at = placement_offset(selector);
                        let heap = heaps.get_mut(&call.receiver);
                        let (Some(at), Some((_, placed))) = (at, heap) else {
                            position += 1;
                            continue;
                        };
                        let offset = call.args.get(at).and_then(Value::as_uint);
                        let descriptor = call.args.first().and_then(Value::as_object);
                        let descriptor = descriptor.and_then(|d| descriptors.get(&d));
                        let descriptor = descriptor.map_or(&[][..], Vec::as_slice);
                        let answer = self.backend.heap_size_and_align(&call, descriptor);
                        let answer = answer.ok();
                        let texture = places_texture(selector);
                        if let (true, Some((bytes, _))) = (texture, answer) {
                            self.placed_sizes.insert((call.result, position), bytes);
                        }
                        if let (Some(offset), Some((bytes, align))) = (offset, answer) {
                            let most = placed.entry(offset).or_default();
                            *most = (most.0.max(bytes), most.1.max(align));
                        }
                    }
                },
            }
            position += 1;
        }
        if !absent.is_empty() {
            return Err(PlayError::AbsentLibraries(absent));
        }
        self.texel_only = over.difference(&named).copied().collect();
        let most = made_on.iter().filter(|(_, &made)| made > 0);
        let most = most.max_by_key(|&(&device, &made)| (made, std::cmp::Reverse(device)));
        self.guest_device = most.map(|(&device, _)| device);
        self.report.other_devices = (made_on.keys().copied())
            .filter(|&device| self.guest_device.is_some_and(|guest| guest != device))
            .collect();
        for (heap, (size, placed)) in heaps {
            let layout = relay(size, &placed);
            let moved = layout.offsets.iter().filter(|(was, now)| was != now);
            let moved = moved.count() as u64;
            if moved > 0 || layout.size != size {
                self.report.relaid.heaps += 1;
                self.report.relaid.moved += moved;
                self.report.relaid.grown += layout.size.saturating_sub(size);
                self.layouts.insert(heap, layout);
            }
        }
        Ok(())
    }

    /// `call` with the size of the placement heap it makes, or the offset it places at in one, as
    /// the heap's layout on the runtime has it (`relay`).
    fn placed(&self, mut call: Call) -> Call {
        if &*call.selector == "newHeapWithDescriptor:" {
            let Some(layout) = self.layouts.get(&call.result) else {
                return call;
            };
            if let Some(Value::Map(entries)) = call.args.first_mut() {
                for (key, value) in entries {
                    if &**key == "size" {
                        *value = Value::Uint(layout.size);
                    }
                }
            }
            return call;
        }
        let (Some(at), Some(layout)) = (
            placement_offset(&call.selector),
            self.layouts.get(&call.receiver),
        ) else {
            return call;
        };
        if let Some(offset) = call.args.get_mut(at) {
            let placed = offset.as_uint().and_then(|o| layout.offsets.get(&o));
            if let Some(&placed) = placed {
                *offset = Value::Uint(placed);
            }
        }
        call
    }

    /// Complete what can complete. A command buffer still held on an event is the stream's error
    /// at its end, and where the play `stopped` after its last frame, held (`Report::held`).
    fn finish(&mut self, stopped: bool) -> Result<(), PlayError> {
        self.drain()?;
        if self.committed.is_empty() {
            return Ok(());
        }
        if stopped {
            self.report.held = self.committed.clone();
            return Ok(());
        }
        Err(invalid(format!(
            "command buffers {:?} still wait on events at the stream's end",
            self.committed
        )))
    }

    fn step(
        &mut self,
        stream: &mut StreamReader,
        call: Call,
        left_out: &mut [u64],
    ) -> Result<(), PlayError> {
        // A message to nil does nothing: a call of receiver 0 that makes nothing and names no
        // class (a class's call is `MTLX.selector`, the host's `m2v.selector`).
        if call.receiver == 0 && call.result == 0 && !call.selector.contains('.') {
            return Ok(());
        }
        if self.states_only && !states_only_keeps(&call.selector) {
            return Ok(());
        }
        match &*call.selector {
            "m2v.write" => self.write(stream, &call),
            // The other API's write lands after the work committed before it (section 7).
            "m2v.surfaceWritesDone" => {
                self.drain()?;
                self.make(stream, call)
            }
            "m2v.bufferEscaped" => self.escape(&call),
            "m2v.check" => {
                let recorded = call.answer("sha256").and_then(Value::as_list);
                let objects = call.args.iter().enumerate().map(|(at, object)| {
                    let wanted = recorded.and_then(|r| r.get(at)).and_then(Value::as_bytes);
                    (object.as_object(), wanted.and_then(|w| w.try_into().ok()))
                });
                let objects: Vec<_> = objects.collect();
                self.drain()?;
                for (object, recorded) in objects {
                    let object = object.ok_or_else(|| invalid("m2v.check of no object"))?;
                    self.check(object, recorded, left_out)?;
                }
                Ok(())
            }
            "m2v.present" => {
                self.drain()?;
                let frame = self.report.frames.len() as u64;
                let shown = call.args.first().and_then(Value::as_object);
                if let (true, Some(shown)) = (self.checked_presents.contains(&frame), shown) {
                    let bytes = self.check(shown, None, left_out)?;
                    if let Some(dir) = &self.presents_dir {
                        let written = std::fs::create_dir_all(dir).and_then(|()| {
                            std::fs::write(dir.join(format!("frame-{frame}.bytes")), &bytes)
                        });
                        written.map_err(|error| {
                            invalid(format!(
                                "the shown texture's bytes of frame {frame}: {error}"
                            ))
                        })?;
                        let shape = self.backend.texture_shape(shown);
                        let object = shown;
                        (self.report.shown).push(Shown {
                            object,
                            frame,
                            shape,
                        });
                    }
                }
                self.report.frames.push(self.frame.clone());
                self.frame = Counts::default();
                let now = std::time::Instant::now();
                let began = self.frame_began.replace(now).unwrap_or(now);
                let mut times = self.times;
                times.gpu_busy = covered(&mut self.intervals);
                self.times = Times::default();
                self.intervals.clear();
                let unix_nanos = (SystemTime::now().duration_since(UNIX_EPOCH))
                    .map_or(0, |since| {
                        u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
                    });
                let resident_bytes = resident_bytes();
                // At the matrix's frames the gauges are read once they hold still, a wait of the
                // player's own that no frame's time holds.
                let live = match GAUGE_FRAMES.contains(&(frame as usize)) {
                    true => {
                        let live = self.backend.settled_live();
                        self.frame_began = Some(std::time::Instant::now());
                        live
                    }
                    false => self.backend.live(),
                };
                self.report.ends.push(End {
                    wall_nanos: u64::try_from((now - began).as_nanos()).unwrap_or(u64::MAX),
                    unix_nanos,
                    resident_bytes,
                    live,
                    times,
                });
                if let Some(out) = &mut self.frame_out {
                    // A report line lost to a full disk loses only itself, as in the report file.
                    let at = self.report.frames.len() - 1;
                    for line in self.report.frame_lines(at) {
                        let _ = writeln!(out, "{line}");
                    }
                    let _ = out.flush();
                }
                Ok(())
            }
            "commit" => self.commit(call.receiver),
            "m2v.commitPart" => match cut(&call)? {
                true => self.commit(call.receiver),
                false => Ok(()),
            },
            "gpuResourceID" => self.resource_id(&call),
            // A split or part of result 0 is one the host did not cut.
            "m2v.split" | "m2v.part" if call.result == 0 => Ok(()),
            "m2v.split" => {
                let queue = self.queue_of(call.receiver)?;
                self.commit(call.receiver)?;
                self.part(queue, call.result)
            }
            "m2v.part" => {
                let queue = self.queue_of(call.receiver)?;
                self.part(queue, call.result)
            }
            // The guest's device's identity: another device's (the host's own) does not say how the
            // guest's Managed buffers were kept.
            "m2v.deviceIdentity" => {
                let unified = call.answer("hasUnifiedMemory").and_then(Value::as_bool);
                let guest = self.guest_device.is_none_or(|guest| guest == call.receiver);
                if let (Some(unified), true) = (unified, guest) {
                    self.backend.recorded_unified_memory(unified);
                }
                Ok(())
            }
            "m2v.setCompletionJoinsNext"
            | "m2v.holdsNoPredication"
            | "m2v.rebindNoCopy"
            | "m2v.fold"
            | "m2v.privateBytes" => Ok(()),
            WAIT_COMPLETED | WAIT_SCHEDULED => {
                self.drain()?;
                match self.committed.contains(&call.receiver) {
                    true => Err(invalid(format!(
                        "the CPU waits for #{}, which an event no record signals holds",
                        call.receiver
                    ))),
                    false => Ok(()),
                }
            }
            "encodeWaitForEvent:value:" | "encodeSignalEvent:value:" => {
                let event = call.args.first().and_then(Value::as_object);
                let value = call.args.get(1).and_then(Value::as_uint);
                let (Some(event), Some(value)) = (event, value) else {
                    return Err(invalid(format!("{} of no event and value", call.selector)));
                };
                let pending = self.pending.get_mut(&call.receiver);
                let pending =
                    pending.ok_or_else(|| invalid("an event command of no command buffer"))?;
                match &*call.selector {
                    "encodeWaitForEvent:value:" => pending.waits.push((event, value)),
                    _ => pending.signals.push((event, value)),
                }
                self.run(&call).map(drop)
            }
            "setSignaledValue:" => {
                let value = call.args.first().and_then(Value::as_uint);
                let value = value.ok_or_else(|| invalid("setSignaledValue: of no value"))?;
                self.run(&call)?;
                self.events.insert(call.receiver, value);
                self.drain()
            }
            "waitUntilSignaledValue:timeoutMS:" => {
                let value = call.args.first().and_then(Value::as_uint).unwrap_or(0);
                self.drain()?;
                match self.events.get(&call.receiver).copied().unwrap_or(0) >= value {
                    true => Ok(()),
                    false => Err(invalid(format!(
                        "the CPU waits for #{} to reach {value}, which no record reaches",
                        call.receiver
                    ))),
                }
            }
            "release" => {
                self.covers.released(call.receiver);
                if let Some(dump) = &mut self.dump {
                    dump.buffers.remove(&call.receiver);
                    dump.stores.released(call.receiver);
                }
                self.release(call.receiver)
            }
            _ => self.make(stream, call),
        }
    }

    /// What a dump (`dumping`) keeps of `call`, played: a buffer it made, a render pass
    /// descriptor's colour attachment it set, an encoder a listed command buffer made, the
    /// buffers such an encoder's call names, the texture parts its render pass stores and the
    /// textures it binds where it is a compute encoder.
    fn dump_saw(&mut self, call: &Call) {
        let Some(dump) = &mut self.dump else {
            return;
        };
        let mut stored = Vec::new();
        dump.stores.saw(call, &mut stored);
        let selector = &*call.selector;
        // The host's padded and exported buffers reach here as `newBufferWithLength:options:`
        // (`plain`); a buffer in a block is `m2v.newBufferInBlock:offset:length:options:`.
        let buffer =
            selector.starts_with("newBuffer") || selector.starts_with("m2v.newBufferInBlock");
        if call.result != 0 && buffer {
            dump.buffers.insert(call.result);
        }
        let listed = match self.kinds.get(&call.receiver) {
            Some(Kind::CommandBuffer) => dump.command_buffers.contains(call.receiver),
            _ => false,
        };
        let command_buffer = match listed {
            true => Some(call.receiver),
            false => dump.encoders.get(&call.receiver).copied(),
        };
        let Some(command_buffer) = command_buffer else {
            return;
        };
        if call.result != 0 {
            dump.encoders.insert(call.result, command_buffer);
        }
        let mut objects = Vec::new();
        covers::named(&call.args, &mut objects);
        let named = dump.named.entry(command_buffer).or_default();
        named.extend(objects.into_iter().filter(|o| dump.buffers.contains(o)));
        if !stored.is_empty() {
            let parts = dump.stored.entry(command_buffer).or_default();
            for (texture, part) in stored {
                parts.entry(texture).or_default().insert(part);
            }
        }
    }

    /// Write out the listed command buffers that completed (`dumping`): each buffer they named,
    /// read now, and its covered ranges now; each colour attachment their render passes stored,
    /// the parts of it they stored, and each texture their compute encoders bound, its first
    /// level and slice, read now, covered whole where the cover rule holds any byte of it covered
    /// now.
    fn dump_completed(&mut self, left_out: &mut [u64]) -> Result<(), PlayError> {
        let Some(dump) = &mut self.dump else {
            return Ok(());
        };
        let dir = dump.dir.clone();
        let mut buffers = Vec::new();
        let mut textures = Vec::new();
        while let Some(command_buffer) = dump.completed.pop() {
            dump.encoders.retain(|_, of| *of != command_buffer);
            let named = dump.named.remove(&command_buffer).unwrap_or_default();
            buffers.extend(named.into_iter().map(|object| (command_buffer, object)));
            let stored = dump.stored.remove(&command_buffer).unwrap_or_default();
            textures.extend(
                stored
                    .into_iter()
                    .map(|(t, parts)| (command_buffer, t, parts)),
            );
        }
        let failed = |command_buffer: u64, object: u64| {
            let dir = dir.display();
            move |error: std::io::Error| {
                PlayError::Dump(format!("{dir}: cb #{command_buffer} #{object}: {error}"))
            }
        };
        for (command_buffer, object) in buffers {
            let covered = self.covers.ranges(object);
            let bytes = self.uncounted(left_out, |player| player.read_back(object));
            let bytes = bytes.as_deref().map_err(|error| error.to_string());
            let copy = self.backend.read_copy(object);
            dumps::write(&dir, command_buffer, object, bytes, &covered, copy)
                .map_err(failed(command_buffer, object))?;
        }
        for (command_buffer, texture, parts) in textures {
            let bytes = self.uncounted(left_out, |player| player.read_parts(texture, &parts));
            let bytes = bytes.as_deref().map_err(|error| error.to_string());
            // The rule's ranges are the texture's bytes in its heap, which its parts are not laid
            // out as: a texture any byte of which is covered is covered whole.
            let whole = match (&bytes, self.covers.covered(texture)) {
                (Ok(bytes), true) => vec![(0, bytes.len() as u64)],
                _ => Vec::new(),
            };
            dumps::write(&dir, command_buffer, texture, bytes, &whole, None)
                .map_err(failed(command_buffer, texture))?;
        }
        Ok(())
    }

    /// The count `call` adds once played, where it is an encoder's draw, dispatch or blit command.
    fn issued(&self, call: &Call) -> Option<usize> {
        if self.kinds.get(&call.receiver) != Some(&Kind::Encoder) {
            return None;
        }
        match &*call.selector {
            selector if selector.starts_with("draw") => Some(DRAWS),
            selector if selector.starts_with("dispatch") => Some(DISPATCHES),
            selector
                if BLIT_COMMANDS
                    .iter()
                    .any(|start| selector.starts_with(start)) =>
            {
                Some(BLITS)
            }
            _ => None,
        }
    }

    /// The buffer binds `call` adds once played, where it is an encoder's (`binds`), in the order
    /// of [`BINDS`]; an encoder's end or release ends its slots.
    fn bound(&mut self, call: &Call) -> [u64; 6] {
        if self.kinds.get(&call.receiver) != Some(&Kind::Encoder) {
            return [0; 6];
        }
        if matches!(&*call.selector, "endEncoding" | "release") {
            self.binds.ended(call.receiver);
        }
        self.binds.bound(call)
    }

    /// Commit `command_buffer`, then wait for what can complete.
    fn commit(&mut self, command_buffer: u64) -> Result<(), PlayError> {
        let pending = self.pending.get_mut(&command_buffer);
        let pending = pending.ok_or_else(|| invalid("a commit of no command buffer"))?;
        pending.committed = true;
        let past_slots =
            !self.held_words.is_empty() && self.backend.reaches_past_slots(command_buffer);
        let words = self.held_words.committing(command_buffer, past_slots);
        self.move_words(words)?;
        self.committed.push(command_buffer);
        self.run(&own_call("commit", command_buffer, 0, &[]))?;
        self.fixed[COMMITS] += 1;
        self.drain()
    }

    /// The queue of `command_buffer`, which is not yet waited for.
    fn queue_of(&self, command_buffer: u64) -> Result<u64, PlayError> {
        let queue = self.pending.get(&command_buffer).map(|p| p.queue);
        queue.ok_or_else(|| invalid("a part of no command buffer"))
    }

    /// Make `part`, a command buffer of `queue`.
    fn part(&mut self, queue: u64, part: u64) -> Result<(), PlayError> {
        let call = own_call("commandBuffer", queue, part, &[]);
        self.run(&call)?;
        self.made(&call, part);
        Ok(())
    }

    /// Compare the ID the program saw of `call`'s receiver, where it saw one, with the runtime's,
    /// once per object, and report the object where they differ: where the backend gives the
    /// documented high word ([`Backend::resource_word`]), the runtime's low word against the
    /// recording's and its high word against that word, as the recording's high word is the
    /// recording runtime's layout; else the whole ID.
    fn resource_id(&mut self, call: &Call) -> Result<(), PlayError> {
        let object = call.receiver;
        if !self.kinds.contains_key(&object) {
            return Err(invalid(format!(
                "gpuResourceID of #{object}, made by no call"
            )));
        }
        if self.outside.contains(&object) {
            return Err(invalid(format!(
                "gpuResourceID of #{object}, a texture outside the program's IDs (its \
                 descriptor marks it, or it is an exported surface's plane)"
            )));
        }
        // A getter that raised answers nothing.
        let Some(recorded) = call.answer("gpuResourceID") else {
            return Ok(());
        };
        let recorded = recorded.as_uint();
        let recorded = recorded.ok_or_else(|| invalid("gpuResourceID answers no uint"))?;
        if !self.compared.insert(object) {
            return Ok(());
        }
        let played = self.backend.resource_id(object)?;
        let word = self.backend.resource_word(object);
        let same = match (played, word) {
            (Some(played), Some(word)) => {
                played as u32 == recorded as u32 && (played >> 32) as u32 == word
            }
            (played, _) => played == Some(recorded),
        };
        if !same {
            let differs = IdDiffers {
                object,
                recorded,
                played,
                word,
            };
            self.report.ids.push(differs);
        }
        Ok(())
    }

    /// A call the backend runs, its blobs and addresses resolved, and what it made recorded; a
    /// copied buffer's `contents` written once it is made.
    fn make(&mut self, stream: &mut StreamReader, call: Call) -> Result<(), PlayError> {
        let video = &*call.selector == "m2v.newDmaBufBufferOfLengthPaddingUnobserved";
        let Some(call) = plain(call) else {
            return Ok(());
        };
        // The offset the stream places the result at in a placement heap, before the heap's
        // layout on the runtime moves it (`placed`).
        let offset = placement_offset(&call.selector).and_then(|at| call.args.get(at));
        let offset = offset.and_then(Value::as_uint);
        let mut relocated = 0;
        let mut args = Vec::with_capacity(call.args.len());
        let mut contents = None;
        for (at, arg) in call.args.iter().enumerate() {
            let arg = self.resolve(stream, arg, &mut relocated)?;
            let arg = match (at, &*call.selector) {
                (0, "newBufferWithDescriptor:") => {
                    contents = copied(&arg);
                    arg
                }
                _ => arg,
            };
            args.push(arg);
        }
        self.fixed[RELOCATED_WORDS] += relocated;
        self.fixed[ADDRESS_ARGUMENTS] += args.iter().map(addresses).sum::<u64>();
        if sets_bytes(&call.selector) {
            if let Some(Value::Bytes(data)) = args.first_mut() {
                self.place_words(data, 0, None)?;
            }
        }
        let resolved = self.placed(Call { args, ..call });
        let resolved = self.uploaded(resolved)?;
        if let Some(&id) = (self.recorded_ids).get(&(resolved.result, self.position)) {
            self.backend.recorded_id(resolved.result, id);
        }
        let made = self.run(&resolved)?;
        if video {
            self.backend.video_pages(resolved.result);
        }
        if &*resolved.selector == "newTextureWithDescriptor:iosurface:plane:" {
            self.receivers.insert(resolved.receiver);
        }
        self.dump_saw(&resolved);
        let size = self.placed_sizes.remove(&(resolved.result, self.position));
        let backend = &*self.backend;
        let writes = |pipeline, stage| backend.texture_writes(pipeline, stage);
        self.covers.saw(&resolved, offset, size, writes);
        let backend = &mut *self.backend;
        let writer = |pipeline| backend.writer(pipeline);
        let words = (self.held_words).saw(&resolved, &self.addresses, &self.binds, writer);
        self.move_words(words)?;
        let object = resolved.result;
        if object == 0 {
            return Ok(());
        }
        self.made(&resolved, object);
        if Cost::of(&resolved.selector) == Cost::Resource {
            self.resources.insert(object);
        }
        let address = resolved.answer("gpuAddress");
        let length = resolved.answer("gpuLength");
        if address.is_some() || length.is_some() {
            let (Some(address), Some(length)) = (
                address.and_then(Value::as_address),
                length.and_then(Value::as_uint),
            ) else {
                return Err(invalid(format!(
                    "#{object}: gpuAddress takes an address and gpuLength a uint, both or neither"
                )));
            };
            let base = made.address.ok_or_else(|| PlayError::Runtime {
                selector: resolved.selector.to_string(),
                error: format!("#{object} has a recorded range and no address in the runtime"),
            })?;
            let ended = self.addresses.insert(object, address, length, base);
            self.report.parted += ended.map_err(PlayError::Invalid)?;
        }
        match contents {
            Some(bytes) => self.put(object, 0, bytes),
            None => Ok(()),
        }
    }

    /// `call`, and the data of the upload it is, if any, counted: its address-looking words where
    /// its target answered a `gpuAddress`, its noted ones moved (`place_words`), and its bytes.
    fn uploaded(&mut self, mut call: Call) -> Result<Call, PlayError> {
        let Some(upload) = upload(&call)? else {
            return Ok(call);
        };
        let Some(Value::List(entries)) = call.args.get_mut(PIECES) else {
            unreachable!("an upload's pieces");
        };
        for (at, entry) in upload.pieces {
            let Value::List(pair) = &mut entries[entry] else {
                unreachable!("an upload's piece");
            };
            let Value::Bytes(data) = &mut pair[1] else {
                unreachable!("a piece's bytes");
            };
            self.place_words(data, at, Some(upload.target))?;
            (self.covers).written(upload.target, Some((at, data.len() as u64)));
            self.fixed[WRITTEN_BYTES] += data.len() as u64;
        }
        Ok(call)
    }

    /// Record what `call` made: its kind and its device.
    fn made(&mut self, call: &Call, object: u64) {
        match self.texel_only.contains(&(object, self.position)) {
            true => self.texel_only_live.insert(object),
            false => self.texel_only_live.remove(&object),
        };
        let selector = &*call.selector;
        let kind = match selector {
            "MTLCreateSystemDefaultDevice" => Kind::Device,
            "newEvent" | "newSharedEvent" | "newSharedEventWithHandle:" => Kind::Event,
            _ if selector.starts_with("commandBuffer") => Kind::CommandBuffer,
            _ => match self.kinds.get(&call.receiver) {
                Some(Kind::CommandBuffer | Kind::Encoder) => Kind::Encoder,
                _ => Kind::Other,
            },
        };
        self.kinds.insert(object, kind);
        let marked = match (selector, call.args.first()) {
            ("m2v.textureDescriptor", Some(Value::Map(fields))) => (fields.iter())
                .any(|(key, value)| &**key == "outside" && *value == Value::Bool(true)),
            ("newTextureWithDescriptor:", Some(Value::Object(descriptor))) => {
                self.outside.contains(descriptor)
            }
            // An exported surface's plane takes no ID of its own (section 7).
            ("m2v.surfacePlane", _) => true,
            _ => false,
        };
        if marked {
            self.outside.insert(object);
        }
        if selector == "m2v.newBlockWithLength:storageMode:" {
            self.blocks.insert(object);
        }
        if kind == Kind::Encoder {
            self.fixed[ENCODERS] += 1;
        }
        if kind == Kind::CommandBuffer {
            let pending = Pending {
                queue: call.receiver,
                ..Pending::default()
            };
            self.pending.insert(object, pending);
        }
        let device = match kind {
            Kind::Device => Some(object),
            _ => match self.kinds.get(&call.receiver) {
                Some(Kind::Device) => Some(call.receiver),
                _ => self.owner.get(&call.receiver).map(|&(device, _)| device),
            },
        };
        if let Some(device) = device {
            self.owner.insert(object, (device, self.made_count));
        }
        self.made_count += 1;
    }

    /// `value` with its blobs read and its address arguments where the address map puts them,
    /// `relocated` counting those it moved.
    fn resolve(
        &self,
        stream: &mut StreamReader,
        value: &Value,
        relocated: &mut u64,
    ) -> Result<Value, PlayError> {
        Ok(match value {
            Value::Blob(hash) => Value::Bytes(stream.blob(hash)?),
            Value::Address(at) => match self.addresses.relocated(*at) {
                Some(moved) if moved != *at => {
                    *relocated += 1;
                    Value::Address(moved)
                }
                _ => Value::Address(*at),
            },
            Value::List(items) => Value::List(
                items
                    .iter()
                    .map(|item| self.resolve(stream, item, relocated))
                    .collect::<Result<_, _>>()?,
            ),
            Value::Map(entries) => Value::Map(
                entries
                    .iter()
                    .map(|(key, item)| Ok((key.clone(), self.resolve(stream, item, relocated)?)))
                    .collect::<Result<_, PlayError>>()?,
            ),
            other => other.clone(),
        })
    }

    fn write(&mut self, stream: &mut StreamReader, call: &Call) -> Result<(), PlayError> {
        let target = call.receiver;
        if !self.kinds.contains_key(&target) {
            return Err(invalid(format!("m2v.write to #{target}, made by no call")));
        }
        let (pairs, rest) = call.args.as_chunks::<2>();
        if pairs.is_empty() || !rest.is_empty() {
            return Err(invalid("m2v.write takes pairs of an offset and its data"));
        }
        self.drain()?;
        for [offset, data] in pairs {
            let offset = offset.as_uint();
            let offset = offset.ok_or_else(|| invalid("m2v.write of no offset"))?;
            let data = match data {
                Value::Bytes(data) => data.clone(),
                Value::Blob(hash) => self.blob(stream, hash)?,
                _ => return Err(invalid("m2v.write of no data")),
            };
            self.put(target, offset, data)?;
        }
        Ok(())
    }

    /// Put `data` at `offset` of `target` as recorded, its noted words moved (`place_words`), and
    /// count it: its address-looking words where the target answered a `gpuAddress`, and its
    /// bytes.
    fn put(&mut self, target: u64, offset: u64, mut data: Vec<u8>) -> Result<(), PlayError> {
        self.place_words(&mut data, offset, Some(target))?;
        self.fixed[WRITTEN_BYTES] += data.len() as u64;
        self.covers
            .written(target, Some((offset, data.len() as u64)));
        self.write_bytes(target, offset, &data)
    }

    /// Count the address-looking words of `data`, which starts `offset` bytes into its target
    /// (none for `set*Bytes` data), as the stream holds them (`AddressMap::census`); a target with
    /// no recorded range has none. Each whose value lies in the range of a buffer the stream noted
    /// escaped may be that buffer's address, which the program holds in memory, or data that looks
    /// like one: it is remembered and plays as recorded until a command may read it as an address
    /// (`held_words`). It moves now, counted, to where the play put the object of the range it lies
    /// in, plus its offset into it, where nothing says what reads it: `set*Bytes` data, a range
    /// `held_words` does not hold, and any target while a committed command buffer waits on an
    /// event. Into a target the stream reaches only as texels (`texel_only`), those words play as
    /// recorded and are counted apart: no shader loads an address from it.
    fn place_words(
        &mut self,
        data: &mut [u8],
        offset: u64,
        target: Option<u64>,
    ) -> Result<(), PlayError> {
        let range = target.and_then(|target| self.addresses.range(target));
        if target.is_some() && range.is_none() {
            return Ok(());
        }
        let target = target.zip(range);
        if let Some((target, range)) = &target {
            let start = range.start + offset;
            let (others, parts) = self.held_words.written(*target, start, data);
            self.move_words(others)?;
            for word in parts {
                let noted = |object| self.escaped.contains_key(&object);
                let value = word.value.to_le_bytes();
                for (_, to) in self.addresses.noted(&value, 0, noted) {
                    self.held_words.hold(Word { to, ..word }, range);
                }
            }
        }
        let (aligned, misaligned) = self.addresses.census(data, offset);
        self.fixed[ADDRESS_LOOKING_WORDS] += aligned;
        self.fixed[MISALIGNED_WORDS] += misaligned;
        if aligned == 0 || self.escaped.is_empty() {
            return Ok(());
        }
        let escaped = &self.escaped;
        let noted = |object| escaped.contains_key(&object);
        let noted = self.addresses.noted(data, offset, noted);
        let count = noted.len() as u64;
        if (target.as_ref()).is_some_and(|(target, _)| self.texel_only_live.contains(target)) {
            self.fixed[TEXEL_ONLY_WORDS] += count;
            return Ok(());
        }
        let may_hold = target.as_ref().is_some_and(|(_, range)| {
            let start = range.start + offset;
            (self.held_words).may_hold(&(start..start + data.len() as u64))
        });
        match target {
            Some((target, range)) if may_hold && self.committed.is_empty() => {
                self.fixed[REMEMBERED_WORDS] += count;
                for (at, to) in noted {
                    let value = data[at..at + 8].try_into().expect("8 bytes");
                    let word = Word {
                        target,
                        offset: offset + at as u64,
                        value: u64::from_le_bytes(value),
                        to,
                    };
                    self.held_words.hold(word, &range);
                }
            }
            _ => {
                self.fixed[NOTED_WORDS] += count;
                for (at, to) in noted {
                    data[at..at + 8].copy_from_slice(&to.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    /// Move the remembered words `words`, counted. No command buffer reads one meanwhile: the
    /// player waits for each at its commit, in every kind of play, and one that waits on an event
    /// does not run.
    fn move_words(&mut self, words: Vec<Word>) -> Result<(), PlayError> {
        if words.is_empty() {
            return Ok(());
        }
        assert!(
            self.runnable().is_empty(),
            "a word moved beside running command buffers"
        );
        self.fixed[NOTED_WORDS] += words.len() as u64;
        if !self.committed.is_empty() {
            self.fixed[MOVED_UNDER_A_WAIT] += words.len() as u64;
        }
        for Word {
            target, offset, to, ..
        } in words
        {
            let began = std::time::Instant::now();
            let moved = self.backend.move_word(target, offset, to.to_le_bytes());
            self.times.write += since(began);
            moved?;
        }
        Ok(())
    }

    /// The words remembered in `object`, about to be released: they stay with the block it lies in,
    /// go with its own memory, or move, where a command not yet run may still read them there.
    fn release_words(&mut self, object: u64) -> Result<(), PlayError> {
        let is_block = self.blocks.remove(&object);
        if !self.held_words.releases(object) {
            return Ok(());
        }
        let around: Vec<u64> = self.addresses.around(object).collect();
        let block = around.iter().rev().find(|at| self.blocks.contains(at));
        let block = block.and_then(|&block| Some((block, self.addresses.range(block)?)));
        let mut uncommitted = (self.pending.iter()).filter(|(_, pending)| !pending.committed);
        let read_on = is_block
            || !around.is_empty()
            || !self.addresses.holds(object)
            || !self.committed.is_empty()
            || self.binds.holds(object)
            || uncommitted.any(|(&at, _)| self.backend.reaches_past_slots(at));
        let words = self.held_words.released(object, block, read_on);
        self.move_words(words)
    }

    /// `m2v.bufferEscaped`: the program may hold its receiver's address in memory, from then on
    /// (`docs/REPLAY-STREAM.md`, section 5). Its one argument is the kind of escape, 0 to 3.
    fn escape(&mut self, call: &Call) -> Result<(), PlayError> {
        let buffer = call.receiver;
        if !self.kinds.contains_key(&buffer) {
            return Err(invalid(format!(
                "m2v.bufferEscaped of #{buffer}, made by no call"
            )));
        }
        match call.args.as_slice() {
            [kind] if kind.as_uint().is_some_and(|kind| kind <= 3) => {
                self.escaped.insert(buffer, kind.as_uint().expect("a kind"));
                self.report.escape_notes += 1;
                Ok(())
            }
            _ => Err(invalid(format!(
                "m2v.bufferEscaped of #{buffer}: its argument is a kind from 0 to 3"
            ))),
        }
    }

    /// Read `object` and record its checksum; the readback's own work is no command buffer's.
    /// The bytes read.
    fn check(
        &mut self,
        object: u64,
        recorded: Option<Hash>,
        left_out: &mut [u64],
    ) -> Result<Vec<u8>, PlayError> {
        let bytes = self.uncounted(left_out, |player| player.read_back(object))?;
        self.report.checks.push(Check {
            object,
            frame: self.report.frames.len() as u64,
            sha256: Sha256::digest(&bytes).into(),
            recorded,
            covered: self.covers.covered(object),
            receiver: self.receivers.contains(&object),
            copy: self.backend.read_copy(object),
        });
        Ok(bytes)
    }

    /// Run `work`, the player's own, and leave what the runtime counted while it ran out of the
    /// counts: out of the group it would fall in, and into `left_out`, which the total leaves out.
    fn uncounted<T>(
        &mut self,
        left_out: &mut [u64],
        work: impl FnOnce(&mut Self) -> Result<T, PlayError>,
    ) -> Result<T, PlayError> {
        self.read_counters()?;
        let before = self.read.values.clone();
        let done = work(self);
        self.read_counters()?;
        let read = (self.read.values.iter()).zip(&before);
        for ((own, baseline), (now, before)) in
            left_out.iter_mut().zip(&mut self.baseline).zip(read)
        {
            let grown = now.saturating_sub(*before);
            *own += grown;
            *baseline += grown;
        }
        done
    }

    /// Drop `object`: a device with everything it made, a command buffer once it completed. The
    /// release of an object its device's release dropped already plays as nothing.
    fn release(&mut self, object: u64) -> Result<(), PlayError> {
        let kind = self.kinds.remove(&object);
        if kind.is_none() {
            if self.dropped.remove(&object) {
                return Ok(());
            }
            return Err(invalid(format!("release of #{object}, made by no call")));
        }
        if kind == Some(Kind::Device) {
            let mut owned: Vec<(u64, u64)> = (self.owner.iter())
                .filter(|&(&id, &(device, _))| device == object && id != object)
                .map(|(&id, &(_, made))| (made, id))
                .collect();
            owned.sort_unstable();
            for (_, id) in owned.into_iter().rev() {
                self.kinds.remove(&id);
                self.dropped.insert(id);
                self.drop_object(id)?;
            }
        }
        self.drop_object(object)
    }

    fn drop_object(&mut self, object: u64) -> Result<(), PlayError> {
        self.release_words(object)?;
        self.covers.released(object);
        self.receivers.remove(&object);
        self.addresses.remove(object);
        self.escaped.remove(&object);
        self.owner.remove(&object);
        self.compared.remove(&object);
        self.outside.remove(&object);
        if let Some(pending) = self.pending.get_mut(&object) {
            if pending.committed {
                pending.released = true;
                return Ok(());
            }
            self.pending.remove(&object);
        }
        self.backend_release(object)
    }

    fn backend_release(&mut self, object: u64) -> Result<(), PlayError> {
        let cost = match self.resources.remove(&object) {
            true => Cost::Resource,
            false => Cost::Other,
        };
        let call = own_call("release", object, 0, &[]);
        timed(&mut *self.backend, &mut self.times, &call, cost).map(drop)
    }

    /// Run `call` on the backend, its time counted by its selector (`Cost::of`).
    fn run(&mut self, call: &Call) -> Result<Made, PlayError> {
        timed(
            &mut *self.backend,
            &mut self.times,
            call,
            Cost::of(&call.selector),
        )
    }

    /// Put `bytes` at `offset` of `target` on the backend, timed (`Times::write`).
    fn write_bytes(&mut self, target: u64, offset: u64, bytes: &[u8]) -> Result<(), PlayError> {
        let began = std::time::Instant::now();
        let written = self.backend.write(target, offset, bytes);
        self.times.write += since(began);
        written
    }

    /// The bytes of `object` on the backend, timed (`Times::read`).
    fn read_back(&mut self, object: u64) -> Result<Vec<u8>, PlayError> {
        let began = std::time::Instant::now();
        let bytes = self.backend.read(object);
        self.times.read += since(began);
        bytes
    }

    /// The bytes of `parts` of texture `texture` on the backend, one after another in their
    /// order, timed (`Times::read`).
    fn read_parts(&mut self, texture: u64, parts: &BTreeSet<Part>) -> Result<Vec<u8>, PlayError> {
        let began = std::time::Instant::now();
        let mut bytes = Vec::new();
        let read = (parts.iter()).try_for_each(|&part| {
            let read = self.backend.read_texture_part(texture, part)?;
            bytes.extend(read);
            Ok(())
        });
        self.times.read += since(began);
        read.map(|()| bytes)
    }

    /// The runtime's counters now, timed (`Times::count`).
    /// The play's first read of the backend's counters, which fixes their names for the play
    /// (`names`): the baseline the first group's growth is counted from, and the play's total's
    /// (`total`). Err where it names a counter twice.
    fn begin_counts(&mut self) -> Result<Vec<u64>, PlayError> {
        self.backend.counters(&mut self.read);
        let names = CounterNames::new(&self.read.names).map_err(|name| {
            PlayError::Counters(format!("{name} named twice at the play's first read"))
        })?;
        self.names = Arc::new(names);
        self.baseline = self.read.values.clone();
        Ok(self.read.values.clone())
    }

    /// Read the backend's counters again into `read`, timed (`Times::count`). Err where the read
    /// names other counters than the play's first, or in another order: a backend whose counters
    /// change their names mid-play.
    fn read_counters(&mut self) -> Result<(), PlayError> {
        let began = std::time::Instant::now();
        self.read.clear();
        self.backend.counters(&mut self.read);
        self.times.count += since(began);
        let Some(at) = self.names.differs(&self.read.names) else {
            return Ok(());
        };
        let name = |names: &[&str]| names.get(at).map_or("none".to_owned(), |n| n.to_string());
        Err(PlayError::Counters(format!(
            "a read named {} at position {at}, where the play's first read named {}",
            name(&self.read.names),
            name(&self.names.names)
        )))
    }

    /// The play's total: what the stream fixed in all, and how far the backend's counters grew
    /// from `start`, the play's first read, less what the player's own work counted (`left_out`).
    fn total(&mut self, start: &[u64], left_out: &[u64]) -> Result<(), PlayError> {
        self.read_counters()?;
        let grown = (self.read.values.iter().zip(start).zip(left_out))
            .map(|((now, start), own)| now.saturating_sub(*start).saturating_sub(*own));
        let executed = Counters::of(&self.names, grown.collect());
        let mut stream = Counters::of(&self.fixed_names, self.fixed.to_vec());
        for (_, group) in &self.report.completed {
            stream.add(&group.stream);
        }
        self.report.total = Counts { stream, executed };
        Ok(())
    }

    /// The bytes of blob `hash` of `stream`, timed (`Times::stream`).
    fn blob(&mut self, stream: &mut StreamReader, hash: &Hash) -> Result<Vec<u8>, PlayError> {
        let began = std::time::Instant::now();
        let bytes = stream.blob(hash);
        self.times.stream += since(began);
        Ok(bytes?)
    }

    /// Tells the backend the committed command buffers that cannot complete: those `ready` (the
    /// ones that can) leaves out.
    fn tell_held(&mut self, ready: &[u64]) {
        let held: Vec<u64> = (self.committed.iter())
            .copied()
            .filter(|id| !ready.contains(id))
            .collect();
        self.backend.held(&held);
    }

    /// The committed command buffers that can complete, in commit order: each one whose queue's
    /// earlier ones can, and whose event waits the CPU's values or their signals meet.
    fn runnable(&self) -> Vec<u64> {
        let mut values = self.events.clone();
        let mut ready: HashSet<u64> = HashSet::new();
        loop {
            let mut grew = false;
            let mut held: HashSet<u64> = HashSet::new();
            for id in &self.committed {
                let pending = &self.pending[id];
                if ready.contains(id) {
                    continue;
                }
                let met =
                    |(event, value): &(u64, u64)| values.get(event).copied().unwrap_or(0) >= *value;
                if held.contains(&pending.queue) || !pending.waits.iter().all(met) {
                    held.insert(pending.queue);
                    continue;
                }
                ready.insert(*id);
                for &(event, value) in &pending.signals {
                    let known = values.entry(event).or_default();
                    *known = (*known).max(value);
                }
                grew = true;
            }
            if !grew {
                break;
            }
        }
        self.committed
            .iter()
            .copied()
            .filter(|id| ready.contains(id))
            .collect()
    }

    /// Wait for every command buffer that can complete, and record the counters' growth for them.
    fn drain(&mut self) -> Result<(), PlayError> {
        let ready = self.runnable();
        self.tell_held(&ready);
        if ready.is_empty() {
            return Ok(());
        }
        for id in &ready {
            let began = std::time::Instant::now();
            self.backend.wait(*id)?;
            let waited = since(began);
            self.times.wait += waited;
            let interval = self.backend.gpu_interval(*id);
            if let Some(interval) = interval {
                let nanos = interval.1.saturating_sub(interval.0);
                if nanos > self.times.gpu_longest {
                    self.times.gpu_longest = nanos;
                    self.times.gpu_longest_cb = *id;
                }
                self.intervals.push(interval);
            }
            if interval.is_none_or(|(start, end)| end <= start) {
                self.times.untimed_waits += 1;
                self.times.untimed_wait += waited;
            }
            let pending = self.pending.remove(id).expect("a pending command buffer");
            for (event, value) in pending.signals {
                let known = self.events.entry(event).or_default();
                *known = (*known).max(value);
            }
            if pending.released {
                self.backend_release(*id)?;
            }
        }
        self.committed.retain(|id| !ready.contains(id));
        if let Some(dump) = &mut self.dump {
            let named = &dump.named;
            dump.completed
                .extend(ready.iter().filter(|id| named.contains_key(id)));
        }
        self.read_counters()?;
        let grown =
            (self.read.values.iter().zip(&self.baseline)).map(|(now, at)| now.saturating_sub(*at));
        let group = Counts {
            stream: Counters::of(&self.fixed_names, self.fixed.to_vec()),
            executed: Counters::of(&self.names, grown.collect()),
        };
        self.frame.add(&group);
        self.report.completed.push((ready, group));
        self.baseline.copy_from_slice(&self.read.values);
        self.fixed = [0; FIXED.len()];
        Ok(())
    }
}
