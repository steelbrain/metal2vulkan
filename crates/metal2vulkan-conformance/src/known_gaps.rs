//! The known-gaps ledger: our open gaps, each one an open bug with a todo behind it.
//!
//! A gap is never compliant — a refusal is [`Verdict::Refused`] and a difference nobody announced
//! is [`Verdict::Divergent`] — and this module does not change that. What it changes is the **exit
//! status** of a replay run, and only that: a case that holds a known gap visible would otherwise
//! make every run red, and a report that is always red is a report nobody reads, which would cost
//! us the next real gap.
//!
//! # It is an expectation, not an allowlist
//!
//! `AGENTS.md` is explicit that an allowlist resolves no gap, and this must not become one. Two
//! things keep it from becoming one, and both are mechanical rather than a matter of discipline:
//!
//! - **A gap the ledger does not list fails the run** ([`Expectation::Unlisted`]): a new gap
//!   appeared and somebody has to look at it.
//! - **A listed row the run no longer holds also fails the run** ([`Expectation::NoLongerHeld`]),
//!   saying the gap looks fixed and the row must go.
//!
//! That second direction is the point. Closing a gap forces the ledger edit, so a row cannot
//! outlive the bug it stands for. A one-directional check would quietly keep passing after the fix
//! and the file would drift into permission for whatever happened to be in it. It has already
//! earned its keep: a product fix landed in this round and the replay named four stale rows before
//! anybody reasoned about the fix.
//!
//! # Two kinds of gap, one file
//!
//! A row names the verdict it expects ([`Expects`]). **A refusal** is a call plain Metal answered
//! and we did not. **A divergence** is a field that differs with nothing announced to justify it.
//! Both are bugs of ours by the owner's standing rule, both have to stay visible, and both need the
//! same two-direction discipline, so they share one file and one mechanism: `AGENTS.md` forbids
//! parallel string lists, and two ledgers would be exactly that.
//!
//! A third word is no verdict. **A case that ends the process** on a venue ([`Expects::Ends`]) is one
//! the venue's driver does not survive: the whole run would end in it, and every case after it would
//! read as nothing. Replay does not run the case there ([`ending`]) and counts it with the cases the
//! venue lacks a feature for. Such a row names the version of the driver that ends, so the next
//! version runs the case again, and the row goes or is written anew.
//!
//! # Per venue
//!
//! A row may name the venue it is expected on ([`KnownGap::venue`]), because a gap can be one
//! venue's and not another's: a pipeline the runtime refuses on MoltenVK for a structural reason
//! can translate on lavapipe, so a global row would fail the lavapipe run for existing. A row of two
//! properties of a venue names both, with [`VENUE_SEPARATOR`] between them, and one of the absence of
//! a property puts [`VENUE_WITHOUT`] before it. A row
//! naming no venue applies everywhere, which is the **stronger** claim and not the looser one:
//! the second direction then holds it on every venue the run selected its case on, so widening a
//! row's scope makes it harder to satisfy rather than easier. That is what stops a venue-scoped row
//! from becoming a way to silence a venue.
//!
//! The report keeps printing every one of these rows as `Refused` or `Divergent`, with our answer
//! and Metal's, with Metal's own words where its API validation refuses the call too, and counted
//! in the suite's own numbers. Nothing is laundered.
//!
//! A row is held only against the cases a run selected, so replaying one case does not read every
//! other row as fixed.
//!
//! # More than one answer
//!
//! A row's answer is one answer, except where the hosts a venue's description covers answer the
//! site differently by a property that description does not state: llvmpipe of one Mesa and LLVM
//! stores the `x3` sites of `fetch-ordered-*-srgb` at 6,304 elements on one x86-64 AVX-512 host
//! and at 6,496 on others. Such a row lists each answer recorded there, with [`ANSWER_SEPARATOR`]
//! between them, and its gap names the run each came from. It covers each answer it lists and no
//! other, and is held while the run answers any of them ([`KnownGap::answers`]): a third answer is
//! still a new gap, and a site that no longer diverges still reads the row as fixed.
//!
//! # Bytes nothing wrote
//!
//! A driver that reads a site from bytes nothing wrote answers it with whatever stood there, so a row
//! that lists its answer is stale at the next run. Such a row ends its answer in [`BYTES_NOTHING_WROTE`]
//! in place of our value: it covers every value of ours beside the same value of Metal's. It is for a
//! driver's fault and nothing else: [`parse`] takes it only of a divergence, on a named device, whose
//! gap begins with [`DRIVERS_FAULT`]. A run whose bytes are the right ones reads the row as fixed.
//!
//! # A stage's weight
//!
//! The refusal of a stage past the stage bound names the stage's entry weight, a count of the module's
//! instructions that a change of the translator moves without moving the gap. The ledger holds such a
//! refusal at every weight: a row writes `N` for the number (`weight_unnamed`).
//!
//! # A write a driver loses now and then
//!
//! One word names no gap of a site: `loses`, of a case, a device and the driver's version, for a driver
//! that loses a colour write in some replays, never the same one ([`crate::lost_writes`] says which
//! difference such a row takes, and what it cannot tell). Its site is `case/*`, and neither direction
//! above holds it: a replay that loses nothing is the usual one.
//!
//! # Typed reasons
//!
//! Three reasons are the ledger's own vocabulary ([`Reason`]), stated at the head of a row's last
//! field: `refused: not built yet (<lane>)`, a feature the streams use that a lane is building;
//! `refused: no stream uses it yet (<census run>)`, a call replay's census found no stream using;
//! and `refused: the consumer's own (<object>)`, one of a closed list of Metal objects and getters
//! the runtime keeps no counterpart of by design, which its consumer implements
//! ([`ConsumerObject`]). A row takes that reason only where the runtime's public API has no item
//! that could answer it, and leaves it the day the runtime grows one. Every replay prints their
//! counts ([`open_work`]): the rows not built yet are the cutover's remaining work, and the
//! consumer's own are counted on a line of their own, outside it.
//!
//! # One row for the whole suite
//!
//! No object of the runtime keeps a label or a device, and its texture descriptor does not state three
//! of Metal's properties, so every facts type of the suite would hold the same refusal at the same
//! getter, in hundreds of rows a reader has to look past to see the next real one. A row of the consumer's own may therefore state it once: its case and its site are
//! both [`EVERY_CASE`], and it covers every site of every case that answers exactly the row's error,
//! which names the call. It is no wider than that. Any other answer at such a site is a new gap, the
//! row takes no other reason and names every venue, and a row of one case that says the same again
//! does not parse. It is held in the second direction by a run of the whole suite: one in which no
//! site answers so reads the row as fixed.

use crate::case::Venue;
use crate::replay::Replayed;
use crate::verdict::Verdict;
use std::collections::{BTreeMap, BTreeSet};

/// The committed ledger, compiled in so the check needs no path and no filesystem: a replay run
/// inside a container reads the same rows as one on this Mac.
const LEDGER: &str = include_str!("../known-gaps-rt.tsv");

/// The ledger's file, as a report names it.
pub const LEDGER_FILE: &str = "known-gaps-rt.tsv";

/// The venue field of a row that applies to every venue.
pub const EVERY_VENUE: &str = "*";

/// What stands between the patterns of a venue field that names more than one: the row is expected where
/// each holds.
pub const VENUE_SEPARATOR: &str = " & ";

/// What stands before a pattern of a venue field whose venues are those it does not match.
pub const VENUE_WITHOUT: char = '!';

/// The case field, and the site field, of a row of the consumer's own that states a refusal once for
/// every object of the suite.
pub const EVERY_CASE: &str = "*";

/// What stands between the answers of a row that lists more than one ([`KnownGap::answers`]).
pub const ANSWER_SEPARATOR: &str = " | ";

/// What stands for our value in the answer of a row whose driver reads bytes nothing wrote.
pub const BYTES_NOTHING_WROTE: &str = "ours the bytes nothing wrote";

/// What stands before a stage's weight in the runtime's refusal of a stage past the stage bound.
const WEIGHT: &str = "of entry weight ";

/// `answer` with `N` in place of the stage's weight, where it names one.
fn weight_unnamed(answer: &str) -> String {
    let Some((head, tail)) = answer.split_once(WEIGHT) else {
        return answer.to_owned();
    };
    let rest = tail.trim_start_matches(|digit: char| digit.is_ascii_digit());
    match rest.len() == tail.len() {
        true => answer.to_owned(),
        false => format!("{head}{WEIGHT}N{rest}"),
    }
}

/// The head of the gap of a row that ends in [`BYTES_NOTHING_WROTE`].
pub const DRIVERS_FAULT: &str = "The driver's fault:";

/// The verdict a row expects at its site, or that its driver loses a colour write now and then.
///
/// Two verdicts, a write a driver loses, and a driver that ends the process before there is a
/// verdict. A case with no Metal answer, a stale recording and a case whose feature the venue lacks
/// are never written down: the first two must fail loudly rather than be expected, and the third is
/// not a gap of ours at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Expects {
    /// We returned a typed error where plain Metal answered the call.
    Refused,
    /// A field differs and nothing we announced justifies it.
    Divergent,
    /// The venue's driver loses a colour write of the case now and then
    /// ([`crate::lost_writes`]). The row's answer is the driver version it was written on.
    Loses,
    /// The venue's driver ends the process in the case, which replay does not run there
    /// ([`ending`]). The row's answer is the driver's last words.
    Ends,
}

/// The site field of a row that is of no site: of [`Expects::Loses`], whose loss shows at any, and of
/// [`Expects::Ends`], whose case does not run.
pub const ANY_SITE: &str = "case/*";

impl Expects {
    /// The word the ledger's third field holds, which is the verdict's own word where there is one.
    pub fn word(self) -> &'static str {
        match self {
            Expects::Refused => "refused",
            Expects::Divergent => "divergent",
            Expects::Loses => "loses",
            Expects::Ends => "ends",
        }
    }

    /// The verb the report uses of a row that still holds.
    fn verb(self) -> &'static str {
        match self {
            Expects::Refused => "refuses",
            Expects::Divergent => "diverges at",
            Expects::Loses => "loses a write at",
            Expects::Ends => "ends the process in",
        }
    }

    /// What `word` names.
    fn of(word: &str) -> Option<Self> {
        match word {
            "refused" => Some(Expects::Refused),
            "divergent" => Some(Expects::Divergent),
            "loses" => Some(Expects::Loses),
            "ends" => Some(Expects::Ends),
            _ => None,
        }
    }
}

impl std::fmt::Display for Expects {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(self.word())
    }
}

/// One gap we have written down as open.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct KnownGap {
    /// The case that holds it.
    pub case: String,
    /// The venue it is expected on: [`EVERY_VENUE`] for all of them, or a pattern held against the
    /// venue's own description ([`KnownGap::covers_venue`]).
    pub venue: String,
    /// The verdict the row expects at its site.
    pub expects: Expects,
    /// The site, as node names from the root.
    pub site: String,
    /// What the run answers there, as the report prints it: our typed error for a refusal, and for
    /// a divergence the one leaf fact that moved, which names Metal's value and ours. Part of the
    /// row's identity, so a gap that changed into another gap at the same site is a new gap rather
    /// than this one. Where the venue's hosts answer the site differently by a property its
    /// description does not state, it lists each answer recorded there, with [`ANSWER_SEPARATOR`]
    /// between them ([`KnownGap::answers`]).
    pub answer: String,
    /// The gap the row is waiting on, in words: what Metal does, what we do instead, and where the
    /// fix belongs. Not compared — it is what a reader needs — but a row must carry one.
    pub waiting_on: String,
}

impl KnownGap {
    /// The reason the row states, where the ledger's vocabulary names it ([`Reason`]): its
    /// waiting-on field's head. [`parse`] refuses a malformed head, so a row read from a ledger
    /// that names no vocabulary reason is its own words.
    pub fn reason(&self) -> Reason {
        Reason::of(&self.waiting_on).unwrap_or(Reason::Words)
    }

    /// The answers the row covers at its site: its answer, or each of the answers it lists with
    /// [`ANSWER_SEPARATOR`] between them.
    pub fn answers(&self) -> impl Iterator<Item = &str> {
        self.answer.split(ANSWER_SEPARATOR).map(str::trim)
    }

    /// Whether two runs on one device may answer the row's site otherwise: it lists several answers,
    /// or the driver reads there [bytes nothing wrote](BYTES_NOTHING_WROTE).
    pub fn answer_may_change(&self) -> bool {
        self.answers().count() > 1 || self.answer.ends_with(BYTES_NOTHING_WROTE)
    }

    /// Whether the row, within a venue it covers, is the gap a run held: the same case, verdict
    /// and site, and one of its answers.
    fn covers(&self, (case, expects, site, answer): (&str, Expects, &str, &str)) -> bool {
        let here = match self.of_every_case() {
            true => self.expects == expects,
            false => {
                (self.case.as_str(), self.expects, self.site.as_str()) == (case, expects, site)
            }
        };
        here && self
            .answers()
            .any(|listed| match listed.strip_suffix(BYTES_NOTHING_WROTE) {
                Some(metals) => answer
                    .strip_prefix(metals)
                    .is_some_and(|ours| ours.starts_with("ours ")),
                None => listed == answer,
            })
    }

    /// Whether the row states its refusal once for every case ([`EVERY_CASE`]).
    pub fn of_every_case(&self) -> bool {
        self.case == EVERY_CASE
    }

    /// Whether the row is expected on `venue`.
    ///
    /// [`EVERY_VENUE`] covers all of them. Otherwise the field is held, without case, against the
    /// venue's whole description — its device name, a CPU implementation's host vector instruction
    /// set ([`Venue::host`]), its driver and API version — so a row can name one device
    /// (`Apple M3 Max`), one implementation (`llvmpipe`), one host's (`on x86-64 AVX2`) or a family
    /// of them, and a venue that joins later needs no new vocabulary. A pattern that matches nothing holds
    /// the row nowhere, so the gap it stands for reads as unlisted and fails the run: a typo is
    /// loud rather than silent. Several patterns, with [`VENUE_SEPARATOR`] between them, cover the venues
    /// that match each, and one behind [`VENUE_WITHOUT`] those that do not match it: `llvmpipe &
    /// !without 16-bit floats` is lavapipe where it computes at 16 bits. A typo there leaves the row
    /// expected where the gap is not held, which fails the run too.
    pub fn covers_venue(&self, venue: &Venue) -> bool {
        if self.venue == EVERY_VENUE {
            return true;
        }
        let venue = venue.to_string().to_lowercase();
        let named = self.venue.to_lowercase();
        named
            .split(VENUE_SEPARATOR)
            .all(|pattern| match pattern.strip_prefix(VENUE_WITHOUT) {
                Some(absent) => !venue.contains(absent),
                None => venue.contains(pattern),
            })
    }
}

/// The head of a row waiting on a feature the streams use that a lane is building: the lane follows
/// in parentheses.
const NOT_BUILT_YET: &str = "refused: not built yet";

/// The head of a row waiting on a call no stream uses: the census run that found none follows in
/// parentheses.
const NO_STREAM_USES_IT: &str = "refused: no stream uses it yet";

/// The head of a row of a Metal object or getter the runtime keeps no counterpart of, which its
/// consumer implements: the object's name ([`ConsumerObject::name`]) follows in parentheses.
const THE_CONSUMERS: &str = "refused: the consumer's own";

/// A Metal object or getter family the runtime keeps no counterpart of by design, which its
/// consumer implements ([`Reason::TheConsumers`]), each named in docs/runtime/DEVICE.md as the
/// consumer's. The list is closed: a new one is the planner's ruling, not an edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConsumerObject {
    /// `MTLRenderPassDescriptor`'s read-back of its own fields: the runtime's
    /// `RenderPassDescriptor` is a value its consumer fills.
    RenderPassDescriptor,
    /// `MTLHeap` and its getters: the runtime's blocks are memory its consumer places resources
    /// in, and no heap. A heap's size and alignment for a buffer or a texture is the device's
    /// query, the runtime's own, and not this.
    Heap,
    /// `MTLComputeCommandEncoder`'s `dispatchType`: the runtime takes it as the encoder's
    /// argument and keeps no getter.
    DispatchType,
    /// `MTLTexture`'s `cpuCacheMode`, `hazardTrackingMode` and `allowGPUOptimizedContents`: the
    /// runtime's `TextureDescriptor` states none of them.
    TextureDescriptorFields,
    /// The `MTLPipelineOption` bits a creation takes, each named: the runtime takes no option. Its
    /// consumer reads the word, and asks the pipeline's descriptor for its reflection where the
    /// word asks for one.
    PipelineOptions,
    /// `MTLTexture`'s `parentTexture`, `parentRelativeLevel`, `parentRelativeSlice` and
    /// `shareable`: the runtime's view keeps the texture whose image it reads and no getter, and
    /// its consumer keeps the texture it made a view of and what it shared. A view's own shape and
    /// swizzle are the runtime's, and not this.
    TextureViewParents,
    /// The `label` of an object or a descriptor: the runtime keeps no label on anything, and its
    /// consumer keeps the label it set.
    Label,
    /// The `device` of a library, a function, a pipeline state, a visible function table, an argument
    /// encoder or a rate map: the translator's objects keep no device, the runtime's answer none, and
    /// its consumer knows which device it made each on.
    Device,
    /// `MTLFunctionHandle`'s `name` and `device`: the runtime's handle is the word a table's entry
    /// holds, and its consumer keeps the function it asked with.
    FunctionHandle,
    /// A `stage` argument the runtime's calls cannot name, the tile stage and more than one stage:
    /// its consumer answers Metal's nil.
    RenderStages,
    /// `MTLSharedTextureHandle` and the texture opened from one: the consumer's handle names the
    /// texture it shared.
    SharedTextureHandle,
    /// `MTLBinaryArchive` and a pipeline descriptor's `binaryArchives`: the consumer keeps its
    /// archives in its own bundle, and the device's archive holds only each added function's
    /// lookup key, so nothing of an archive reaches the runtime.
    BinaryArchive,
    /// `MTLResource`'s `label`, `device`, `cpuCacheMode`, `hazardTrackingMode`,
    /// `resourceOptions`, `heap`, `heapOffset` and `isAliasable`: the runtime's buffers and
    /// textures keep none of them, and its consumer answers each from what it holds. `label`
    /// echoes the label the program set; `cpuCacheMode`, `hazardTrackingMode` and
    /// `resourceOptions` echo the options or descriptor the program made the resource with, each
    /// default resolved by the consumer; `device` and `heap` are the consumer's own objects, the
    /// device it made the resource on and the heap it placed it in; `heapOffset` is where the
    /// consumer's own placement put the resource, and `isAliasable` is what the consumer's own
    /// record of `makeAliasable` holds. A resource's `storageMode` is the runtime's, and not this.
    ResourceGetters,
}

impl ConsumerObject {
    /// Every object, in the order the count line names them.
    pub const ALL: [ConsumerObject; 13] = [
        ConsumerObject::RenderPassDescriptor,
        ConsumerObject::Heap,
        ConsumerObject::DispatchType,
        ConsumerObject::TextureDescriptorFields,
        ConsumerObject::PipelineOptions,
        ConsumerObject::TextureViewParents,
        ConsumerObject::Label,
        ConsumerObject::Device,
        ConsumerObject::FunctionHandle,
        ConsumerObject::RenderStages,
        ConsumerObject::SharedTextureHandle,
        ConsumerObject::BinaryArchive,
        ConsumerObject::ResourceGetters,
    ];

    /// The name a row states in its parentheses.
    pub const fn name(self) -> &'static str {
        match self {
            ConsumerObject::RenderPassDescriptor => "MTLRenderPassDescriptor",
            ConsumerObject::Heap => "MTLHeap",
            ConsumerObject::DispatchType => "dispatchType",
            ConsumerObject::TextureDescriptorFields => {
                "cpuCacheMode, hazardTrackingMode, allowGPUOptimizedContents"
            }
            ConsumerObject::PipelineOptions => {
                "MTLPipelineOptionFailOnBinaryArchiveMiss, MTLPipelineOptionArgumentInfo, \
                 MTLPipelineOptionBufferTypeInfo, MTLPipelineOptionBindingInfo"
            }
            ConsumerObject::TextureViewParents => {
                "parentTexture, parentRelativeLevel, parentRelativeSlice, shareable"
            }
            ConsumerObject::Label => "label",
            ConsumerObject::Device => "device",
            ConsumerObject::FunctionHandle => "MTLFunctionHandle",
            ConsumerObject::RenderStages => "MTLRenderStages",
            ConsumerObject::SharedTextureHandle => "MTLSharedTextureHandle",
            ConsumerObject::BinaryArchive => "MTLBinaryArchive, binaryArchives",
            ConsumerObject::ResourceGetters => {
                "label, device, cpuCacheMode, hazardTrackingMode, resourceOptions, heap, \
                 heapOffset, isAliasable"
            }
        }
    }

    /// The object a row's parenthesis names, or why it names none of the list.
    fn named(name: &str) -> Result<ConsumerObject, String> {
        (Self::ALL.into_iter().find(|object| object.name() == name)).ok_or_else(|| {
            let names: Vec<&str> = Self::ALL.iter().map(|object| object.name()).collect();
            format!(
                "a row of the consumer's own names one of the closed list ({}), and \"{name}\" is \
                 none: a new one is the planner's ruling",
                names.join("; ")
            )
        })
    }
}

/// Why a row is open, where the ledger's vocabulary names it: the head of its waiting-on field,
/// which the replay counts ([`open_work`]). Every other row's reason is its own words.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Reason {
    /// `refused: not built yet (<lane>)`: a feature the streams use that `lane` is building. The
    /// landing that builds it deletes the row. Their count is the cutover's remaining work, and it
    /// is zero at the cutover.
    NotBuiltYet { lane: String },
    /// `refused: no stream uses it yet (<census>)`: a call the census run `census` of replay's
    /// streams found no stream using. The day a census finds a use, the row's reason becomes
    /// [`Reason::NotBuiltYet`] with its lane.
    NoStreamUsesIt { census: String },
    /// `refused: the consumer's own (<object>)`: one of the closed list of Metal objects and getters
    /// the runtime keeps no counterpart of by design ([`ConsumerObject`]). The consumer implements
    /// what Metal's object answers, so this side has nothing of the runtime's to compare. It is
    /// outside the cutover's count.
    TheConsumers { object: ConsumerObject },
    /// The row's own words: a device's own answer, what Metal does not document, and the like.
    Words,
}

impl Reason {
    /// The reason `waiting_on` states at its head, or why a head that names the vocabulary is
    /// malformed: a reason without its parenthesis, or with an empty one.
    fn of(waiting_on: &str) -> Result<Reason, String> {
        if let Some(lane) = named_after(waiting_on, NOT_BUILT_YET)? {
            return Ok(Reason::NotBuiltYet { lane });
        }
        if let Some(census) = named_after(waiting_on, NO_STREAM_USES_IT)? {
            return Ok(Reason::NoStreamUsesIt { census });
        }
        if let Some(name) = named_after(waiting_on, THE_CONSUMERS)? {
            let object = ConsumerObject::named(&name)?;
            return Ok(Reason::TheConsumers { object });
        }
        Ok(Reason::Words)
    }
}

/// The name in parentheses after `head` where `waiting_on` starts with it, `None` where it does
/// not, and why where the parenthesis is missing or empty.
fn named_after(waiting_on: &str, head: &str) -> Result<Option<String>, String> {
    let Some(rest) = waiting_on.strip_prefix(head) else {
        return Ok(None);
    };
    (rest.strip_prefix(" ("))
        .and_then(|rest| rest.split_once(')'))
        .map(|(named, _)| named.trim())
        .filter(|named| !named.is_empty())
        .map(|named| Some(named.to_owned()))
        .ok_or_else(|| format!("a row waiting on \"{head}\" names who: \"{head} (<name>)\""))
}

/// What `ledger`'s typed reasons count, as two lines of a replay's report: its rows not built yet
/// by lane, which is the cutover's remaining work, and its rows no stream uses by census run; then,
/// on a line of their own and outside the cutover's count, its rows of the consumer's own by
/// object.
pub fn open_work(ledger: &[KnownGap], file: &str) -> String {
    let mut lanes = BTreeMap::<String, usize>::new();
    let mut censuses = BTreeMap::<String, usize>::new();
    let mut objects = BTreeMap::<&'static str, usize>::new();
    for row in ledger {
        match row.reason() {
            Reason::NotBuiltYet { lane } => *lanes.entry(lane).or_default() += 1,
            Reason::NoStreamUsesIt { census } => *censuses.entry(census).or_default() += 1,
            Reason::TheConsumers { object } => *objects.entry(object.name()).or_default() += 1,
            Reason::Words => {}
        }
    }
    fn each<K: std::fmt::Display>(counted: &BTreeMap<K, usize>, apart: &str) -> String {
        match counted.is_empty() {
            true => String::new(),
            false => {
                let named: Vec<String> = counted
                    .iter()
                    .map(|(name, n)| format!("{name} {n}"))
                    .collect();
                format!(" ({})", named.join(apart))
            }
        }
    }
    format!(
        "{file}: {} row(s) not built yet{}, the cutover's remaining work; {} row(s) no stream \
         uses yet{}\n{file}: {} row(s) the consumer's own{}, which its consumer implements and the \
         cutover does not count",
        lanes.values().sum::<usize>(),
        each(&lanes, ", "),
        censuses.values().sum::<usize>(),
        each(&censuses, ", "),
        objects.values().sum::<usize>(),
        each(&objects, "; "),
    )
}

/// Why a run is not what the ledger expects. Each of these fails the run.
#[derive(Clone, Debug, PartialEq)]
pub enum Expectation {
    /// A gap the ledger does not list: one nobody has written down.
    Unlisted {
        case: String,
        venue: String,
        expects: Expects,
        site: String,
        answer: String,
        /// The verdict and answer of a row the ledger holds for this venue at the same case and
        /// site, which the run did not answer: the row differs. None where no row covers this
        /// venue there.
        listed: Option<(Expects, String)>,
    },
    /// A listed row the run no longer holds on a venue it names: the gap looks fixed, and the row
    /// must go.
    NoLongerHeld {
        gap: KnownGap,
        /// The venue it was held against.
        venue: String,
        /// What the venue answers at the row's site now.
        now: Now,
    },
    /// A failure the ledger has no business covering. A refusal and a divergence are the only
    /// expected gaps; an unrecorded case and a stale recording are never written down.
    NotLedgerable { case: String, why: String },
}

/// What a venue answers now at the site of a row it no longer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Now {
    /// The site holds no gap: our answer is Metal's there.
    Matches,
    /// The site holds another gap, which the run lists as unlisted beside this.
    Differs,
}

impl Now {
    /// The words a report states it in.
    pub fn words(self) -> &'static str {
        match self {
            Now::Matches => "now matches",
            Now::Differs => "now answers otherwise",
        }
    }
}

impl Expectation {
    /// The class a summary groups this under: an unlisted gap with no row for its venue, one whose
    /// venue's row differs, a row the venue no longer holds by what it answers now, or neither.
    pub fn class(&self) -> &'static str {
        match self {
            Expectation::Unlisted { listed: None, .. } => "no row for this card",
            Expectation::Unlisted {
                listed: Some(_), ..
            } => "row differs",
            Expectation::NoLongerHeld { now, .. } => now.words(),
            Expectation::NotLedgerable { .. } => "not ledgerable",
        }
    }
}

impl std::fmt::Display for Expectation {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Expectation::Unlisted {
                case,
                venue,
                expects,
                site,
                answer,
                listed,
            } => {
                write!(
                    out,
                    "{case} on {venue} is {expects} at {site} and the known-gaps ledger does not \
                     list it: {answer}\n  "
                )?;
                match listed {
                    None => write!(out, "no row for this card")?,
                    Some((listed, was)) => write!(
                        out,
                        "the row for this card differs: it expects {listed} with {was}"
                    )?,
                }
                write!(
                    out,
                    ". A new gap: fix it, or add a row to known-gaps-rt.tsv naming the gap it \
                     waits on"
                )
            }
            Expectation::NoLongerHeld { gap, venue, now } => write!(
                out,
                "{} on {venue} no longer {} {}, and the known-gaps ledger still lists it: it {}\n  \
                 the gap looks fixed: drop the row from known-gaps-rt.tsv, or scope its venue \
                 field if it is another venue's. The ledger must not outlive the bug it stands \
                 for.\n  the row was waiting on: {}",
                gap.case,
                gap.expects.verb(),
                gap.site,
                now.words(),
                gap.waiting_on
            ),
            Expectation::NotLedgerable { case, why } => write!(
                out,
                "{case}: {why}\n  the ledger covers a refusal and a divergence; this is neither"
            ),
        }
    }
}

/// The row a reader should add for an unlisted gap, in the ledger's own format, with the one field
/// only a human can fill left as a marker.
///
/// It exists because the report is read by people and by tools, and reconstructing a row's `site`
/// and `answer` from prose is where transcription goes wrong: one stream in this round nearly
/// committed a row for a site that does not exist, because its parser attributed later cases'
/// lines to the last case it had seen. Printing the row removes the reconstruction step entirely.
/// The marker is not a valid `waiting on` field in spirit and the author must replace it; an empty
/// one [`parse`] already refuses.
pub const UNWRITTEN: &str =
    "WRITE THE GAP HERE: what Metal does, what we do instead, and where the fix belongs";

impl Expectation {
    /// The ledger row to add, for an expectation that is an unlisted gap.
    pub fn row(&self) -> Option<String> {
        match self {
            Expectation::Unlisted {
                case,
                venue,
                expects,
                site,
                answer,
                ..
            } => Some(format!(
                "{case}\t{venue}\t{expects}\t{site}\t{answer}\t{UNWRITTEN}"
            )),
            _ => None,
        }
    }
}

/// The lavapipe the ledger's `llvmpipe` rows hold on, as a venue's name spells its parts.
pub struct LlvmpipePin {
    /// `Mesa 26.2.4`.
    pub mesa: String,
    /// `LLVM 23.1.1`.
    pub llvm: String,
}

/// The ledger's `# llvmpipe:` line, which `scripts/lavapipe-image` reads too.
pub fn llvmpipe_pin() -> Result<LlvmpipePin, String> {
    let line = (LEDGER.lines())
        .find_map(|line| line.strip_prefix("# llvmpipe: "))
        .ok_or_else(|| format!("{LEDGER_FILE} has no `# llvmpipe:` line"))?;
    let part = |name: &str| {
        (line.split(", "))
            .find(|part| part.starts_with(name))
            .map(str::to_owned)
            .ok_or_else(|| format!("{LEDGER_FILE}'s `# llvmpipe:` line names no {name}"))
    };
    Ok(LlvmpipePin {
        mesa: part("Mesa ")?,
        llvm: part("LLVM ")?,
    })
}

/// The committed ledger's rows: what a replay is held to.
pub fn ledger() -> Result<Vec<KnownGap>, String> {
    parse(LEDGER)
}

/// `text`'s rows: tab-separated, with blank lines and lines from `#` ignored.
pub fn parse(text: &str) -> Result<Vec<KnownGap>, String> {
    let mut rows = Vec::new();
    for (number, line) in text.lines().enumerate() {
        // Only the carriage return is stripped: a trailing tab is a field a row left empty, and
        // trimming the line would hide it as a missing field instead.
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let at = number + 1;
        let fields: Vec<&str> = line.split('\t').collect();
        let [case, venue, expects, site, answer, waiting_on] = fields.as_slice() else {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: {} tab-separated fields, and a row has six: the \
                 case, the venue ({EVERY_VENUE} for every venue), the verdict it expects \
                 (refused, divergent, loses or ends), the site, our answer there and the gap it \
                 waits on",
                fields.len()
            ));
        };
        let Some(expects) = Expects::of(expects.trim()) else {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: {case} expects {expects:?}, and a row expects \
                 refused, a call plain Metal answered and we did not; divergent, a field that \
                 differs with nothing announced to justify it; loses, a driver that loses a \
                 colour write now and then; or ends, a case the venue's driver ends the process in"
            ));
        };
        let versioned = venue.contains(|c: char| c.is_ascii_digit());
        if expects == Expects::Ends && (!versioned || site.trim() != ANY_SITE) {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: {case} ends the process on {venue:?}. The row holds \
                 the case off that venue, so it names the version of the driver that ends, and the \
                 next one runs the case, and its site is {ANY_SITE}"
            ));
        }
        if venue.trim().is_empty() {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: {case} names no venue. A row that holds everywhere \
                 says so with {EVERY_VENUE}, because an empty field reads as a row nobody scoped"
            ));
        }
        let patterns = venue.trim().split(VENUE_SEPARATOR);
        if patterns
            .map(|named| named.trim_start_matches(VENUE_WITHOUT))
            .any(|named| named.trim().is_empty())
        {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: {case} names the venue {venue:?}, one of whose patterns is \
                 empty: it would cover every venue, or none"
            ));
        }
        if expects == Expects::Loses && (venue.trim() == EVERY_VENUE || site.trim() != ANY_SITE) {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: {case}: a row of a driver that loses writes names its \
                 device and the site {ANY_SITE}"
            ));
        }
        if waiting_on.trim().is_empty() {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: {case} names no gap. A row is an open bug, so it \
                 says what Metal does, what we do instead, and where the fix belongs"
            ));
        }
        if answer.contains(BYTES_NOTHING_WROTE) {
            let metals = answer.trim().strip_suffix(BYTES_NOTHING_WROTE);
            let of_metals_value = metals.is_some_and(|metals| {
                metals.contains("Metal ")
                    && metals.ends_with(", ")
                    && !metals.contains(BYTES_NOTHING_WROTE)
            });
            let of_a_driver = expects == Expects::Divergent
                && venue.trim() != EVERY_VENUE
                && waiting_on.trim().starts_with(DRIVERS_FAULT);
            if !(of_metals_value && of_a_driver) {
                return Err(format!(
                    "known-gaps-rt.tsv line {at}: {case}: {BYTES_NOTHING_WROTE:?} stands for our \
                     value behind Metal's, once and at the answer's end, in a divergent row of a \
                     named device whose gap begins with {DRIVERS_FAULT:?}"
                ));
            }
        }
        let reason = Reason::of(waiting_on.trim())
            .map_err(|why| format!("known-gaps-rt.tsv line {at}: {case}: {why}"))?;
        let every = [case.trim() == EVERY_CASE, site.trim() == EVERY_CASE];
        let once = expects == Expects::Refused
            && venue.trim() == EVERY_VENUE
            && matches!(reason, Reason::TheConsumers { .. });
        if every.contains(&true) && !(every == [true, true] && once) {
            return Err(format!(
                "known-gaps-rt.tsv line {at}: a row of every case ({EVERY_CASE}) is a refusal of the \
                 consumer's own on every venue, and its site is {EVERY_CASE} too"
            ));
        }
        rows.push(KnownGap {
            case: case.trim().to_owned(),
            venue: venue.trim().to_owned(),
            expects,
            site: site.trim().to_owned(),
            answer: answer.trim().to_owned(),
            waiting_on: waiting_on.trim().to_owned(),
        });
    }
    for once in rows.iter().filter(|row| row.of_every_case()) {
        let again = rows.iter().find(|row| {
            !row.of_every_case()
                && once.covers((&row.case, row.expects, &row.site, row.answer.as_str()))
        });
        if let Some(again) = again {
            return Err(format!(
                "known-gaps-rt.tsv: the row of {} at {} says again what the row of every case says \
                 of {}: drop it",
                again.case, again.site, once.answer
            ));
        }
    }
    Ok(rows)
}

/// The row of `ledger` that keeps `case` off `venue`, because the venue's driver ends the process in
/// it ([`Expects::Ends`]).
pub fn ending<'a>(ledger: &'a [KnownGap], case: &str, venue: &Venue) -> Option<&'a KnownGap> {
    let mut rows = ledger.iter();
    rows.find(|gap| gap.expects == Expects::Ends && gap.case == case && gap.covers_venue(venue))
}

/// One gap a run held, as a ledger row is written: the case, the verdict, the site and the answer.
///
/// The venue is not part of it, because the key is only ever read inside one row's own venue.
type Key<'a> = (&'a str, Expects, String, String);

/// How a replay run's gaps stand against `ledger`: nothing, where what the run held is exactly the
/// ledger's rows over the cases and venues the run selected, and otherwise every way they differ.
///
/// `rows` is what replay observed. A row the ledger covers still holds its own verdict; this only
/// says whether the run held any surprise.
pub fn against(rows: &[Replayed], ledger: &[KnownGap]) -> Vec<Expectation> {
    let mut found = Vec::new();
    // What each row held, as the keys a ledger row is written in. Kept per row, because the
    // discipline is per venue: a gap one venue holds says nothing about another's.
    let held: Vec<(&Replayed, BTreeSet<Key>)> = rows
        .iter()
        .map(|row| (row, gaps_of(row).collect()))
        .collect();

    for (row, gaps) in &held {
        if gaps.is_empty() && !row.verdict.is_compliant() {
            // A verdict the ledger cannot carry at all: an unrecorded case or a stale answer.
            found.push(Expectation::NotLedgerable {
                case: row.case.clone(),
                why: row.verdict.to_string(),
            });
            continue;
        }
        for (case, expects, site, answer) in gaps {
            let listed = ledger.iter().any(|gap| {
                gap.covers_venue(&row.venue)
                    && gap.covers((case, *expects, site.as_str(), answer.as_str()))
            });
            if !listed {
                let listed = ledger
                    .iter()
                    .find(|gap| {
                        gap.covers_venue(&row.venue) && gap.case == *case && gap.site == *site
                    })
                    .map(|gap| (gap.expects, gap.answer.clone()));
                found.push(Expectation::Unlisted {
                    case: row.case.clone(),
                    venue: row.venue.label(),
                    expects: *expects,
                    site: site.clone(),
                    answer: answer.clone(),
                    listed,
                });
            }
        }
    }

    // The other direction, which is what keeps the file from rotting into a silencer: a row the
    // run no longer holds is a gap that looks fixed, and the ledger has to lose it. Held per
    // venue, and only against the cases a run selected, so replaying one case does not read the
    // rest as fixed and a run on one venue does not read another venue's rows as fixed. A row of a
    // driver that loses writes is held in neither direction (`crate::lost_writes`), and so is any
    // row where the venue lacks a feature its case needs: a row that names a driver covers each of
    // its cards, and one without the feature compared nothing the row speaks of.
    for gap in ledger.iter().filter(|gap| gap.of_every_case()) {
        let met = |(_, gaps): &(&Replayed, BTreeSet<Key>)| {
            gaps.iter().any(|(case, expects, site, answer)| {
                gap.covers((case, *expects, site.as_str(), answer.as_str()))
            })
        };
        if held.iter().any(met) {
            continue;
        }
        let ran: BTreeSet<&str> = rows.iter().map(|row| row.case.as_str()).collect();
        if (crate::cases::all().iter()).all(|case| ran.contains(case.name())) {
            found.push(Expectation::NoLongerHeld {
                gap: gap.clone(),
                venue: "every venue of the run".to_owned(),
                now: Now::Matches,
            });
        }
    }
    let each = |gap: &&KnownGap| gap.expects != Expects::Loses && !gap.of_every_case();
    for gap in ledger.iter().filter(each) {
        for (row, gaps) in &held {
            if row.case != gap.case || !gap.covers_venue(&row.venue) || !compared(row) {
                continue;
            }
            let lacking = matches!(row.verdict, Verdict::LacksFeature { .. });
            if lacking && gap.expects != Expects::Ends {
                continue;
            }
            let still = match gap.expects {
                // The case did not run, which is all the row states.
                Expects::Ends => lacking,
                Expects::Refused | Expects::Divergent | Expects::Loses => {
                    gaps.iter().any(|(case, expects, site, answer)| {
                        gap.covers((case, *expects, site.as_str(), answer.as_str()))
                    })
                }
            };
            if !still {
                let now = if gaps.iter().any(|(_, _, site, _)| *site == gap.site) {
                    Now::Differs
                } else {
                    Now::Matches
                };
                found.push(Expectation::NoLongerHeld {
                    gap: gap.clone(),
                    venue: row.venue.label(),
                    now,
                });
            }
        }
    }
    found
}

/// Whether `row` compared against Metal at all, which is what the second direction needs before
/// it may read a ledger row as fixed.
///
/// [`Verdict::Unrecorded`] is the one verdict that says nothing was compared: no Metal answer
/// stands for the run, so the run holds no opinion about the case's rows in either direction. It
/// already fails the run outright ([`Expectation::NotLedgerable`]) — what this stops is the run
/// *also* saying every row of that case looks fixed, which is a claim about a comparison that did
/// not happen and is the step at which a live row nearly got retired. Two cases of this suite read
/// `Unrecorded` on every host but the one that recorded them, and the two ledger rows they carry
/// were reported as looking fixed on an x86-64 llvmpipe run; the fingerprint those cases state is
/// host-independent now, and this holds the reading whatever makes a case unrecorded next.
fn compared(row: &Replayed) -> bool {
    !matches!(row.verdict, Verdict::Unrecorded { .. })
}

/// Every gap one replayed row held, as the keys a ledger row is written in.
///
/// A row that both diverges and refuses yields both. The verdict of such a row is `Divergent`,
/// since that is the more severe of the two, and it carries the refused sites with it precisely so
/// that a refusal row cannot go unchecked behind a divergence — which would have been a way for a
/// divergence to launder a refusal.
fn gaps_of(row: &Replayed) -> impl Iterator<Item = Key<'_>> + '_ {
    let (refused, diverged): (&[String], &[crate::diff::Divergence]) = match &row.verdict {
        Verdict::Refused { at, .. } => (at, &[]),
        Verdict::Divergent { found, refused } => (refused, found),
        _ => (&[], &[]),
    };
    let case = row.case.as_str();
    refused
        .iter()
        .map(move |printed| {
            let (site, answer) = split_site(printed);
            (
                case,
                Expects::Refused,
                site.to_owned(),
                weight_unnamed(answer),
            )
        })
        .chain(diverged.iter().map(move |divergence| {
            (
                case,
                Expects::Divergent,
                divergence.path.clone(),
                divergence.kind.to_string(),
            )
        }))
}

/// A refused site as the verdict prints it, split back into the site and our error there.
///
/// [`Verdict::Refused`] holds `"<site>: <error>"`, and the error may hold the separator itself, so
/// the split takes the first one alone.
fn split_site(printed: &str) -> (&str, &str) {
    let (site, error) = printed.split_once(": ").unwrap_or((printed, ""));
    // The verdict appends what documents the refusal, which is prose for a reader and not part of
    // the row's identity: a gap does not change because Apple reworded its validation message.
    let error = error
        .split_once(" (documented, not excused, by ")
        .map_or(error, |(error, _)| error);
    (site.trim(), error.trim())
}
