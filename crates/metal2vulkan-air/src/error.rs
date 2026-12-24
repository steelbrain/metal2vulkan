//! The front end's errors: why reading or canonicalizing AIR stopped.
//!
//! Every reader and canonicalization entry returns [`Error`]. Its variants are the translator's
//! outcome classes as the front end meets them: a typed refusal of valid AIR the front end does not
//! cover ([`Unsupported`], naming a [`Feature`]), an input the request did not supply
//! ([`MissingInput`]), malformed or ABI-inconsistent input ([`InputError`]), an inconsistent
//! request ([`RequestError`]), a deterministic cap ([`Limit`]), the attempt's deadline or
//! cancellation, and an internal invariant ([`InternalError`]). The translator's own error type
//! converts each variant into its own one to one, so a translation reports the front end's
//! outcome unchanged.
//!
//! Every input error is deterministic for the same bytes and request.
//!
//! [`DiagName`] and [`Location`] are opaque: they render for diagnostics and compare for tests,
//! but expose no string or position a caller could branch on (no name-keyed behavior, AGENTS.md).
//! A location's one typed part is the render pipeline [`Attachment`] a refusal is tied to
//! ([`Location::attachment`]): a slot of the caller's own descriptor, not a place in the input.
//!
//! The outcome vocabulary is exhaustive: [`Error`], [`Unsupported`], [`MissingInput`], and
//! [`RequestError`] are what every consumer interprets completely (the translator maps each variant
//! to its own, one to one), so a new variant or field is a compile error there rather than a
//! silently unmapped outcome, and arrives in a minor (0.x) release. The detail vocabulary is
//! `#[non_exhaustive]`, every other enum here, [`InputError`], and [`InternalError`]: new details
//! arrive additively, so match those with a wildcard arm. [`Feature`] is the translator's too, so it
//! holds what only the translator refuses.

use std::fmt;
use std::sync::Arc;

/// A symbol or metadata name kept for diagnostics only.
// Boxed within, so a name takes one word in the errors and locations that carry it; shared, since a
// reader makes the location of an error it may meet before it meets one.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct DiagName(Arc<Box<str>>);

impl DiagName {
    /// Wrap a name for diagnostics.
    pub fn new(name: impl Into<Box<str>>) -> DiagName {
        DiagName(Arc::new(name.into()))
    }
}

impl fmt::Debug for DiagName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self.0, f)
    }
}

impl fmt::Display for DiagName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Where in the input an error was found, and the render pipeline attachment it is tied to. Opaque
/// but for the attachment; see the module docs.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Location {
    kind: LocationKind,
    attachment: Option<Attachment>,
}

/// A render pipeline's attachment a refusal is tied to ([`Location::attachment`]): one of its
/// state (its pixel format, blend, write mask or sample count), or of the fragment function's
/// output to it or input from it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Attachment {
    /// The color attachment of this index.
    Color(u32),
    /// The depth attachment.
    Depth,
    /// The stencil attachment.
    Stencil,
}

impl fmt::Display for Attachment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Attachment::Color(index) => write!(f, "color attachment {index}"),
            Attachment::Depth => f.write_str("depth attachment"),
            Attachment::Stencil => f.write_str("stencil attachment"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum LocationKind {
    Container {
        offset: u64,
    },
    Bitstream {
        bit: u64,
        blocks: Box<[u32]>,
        record: Option<u32>,
    },
    Function {
        func: DiagName,
        block: Option<u32>,
        inst: Option<u32>,
    },
    Metadata {
        entry: Option<DiagName>,
        arg: Option<u32>,
        key: Option<&'static str>,
    },
    Module,
    /// A render pipeline's descriptor, where linking its stages refuses it.
    RenderPipeline,
}

impl Location {
    /// A location of `kind`, tied to no attachment.
    fn of(kind: LocationKind) -> Location {
        Location {
            kind,
            attachment: None,
        }
    }

    /// A byte offset in the container.
    pub fn container(offset: u64) -> Location {
        Location::of(LocationKind::Container { offset })
    }

    /// A bit position in the bitstream, with the enclosing block ids (outermost first) and the
    /// record index within the innermost block.
    pub fn bitstream(bit: u64, blocks: &[u32], record: Option<u32>) -> Location {
        Location::of(LocationKind::Bitstream {
            bit,
            blocks: blocks.into(),
            record,
        })
    }

    /// A function, optionally narrowed to a block and an instruction index.
    pub fn function(func: DiagName, block: Option<u32>, inst: Option<u32>) -> Location {
        Location::of(LocationKind::Function { func, block, inst })
    }

    /// ABI metadata, optionally narrowed to an entry point, argument, and key.
    pub fn metadata(
        entry: Option<DiagName>,
        arg: Option<u32>,
        key: Option<&'static str>,
    ) -> Location {
        Location::of(LocationKind::Metadata { entry, arg, key })
    }

    /// The module as a whole.
    pub fn module() -> Location {
        Location::of(LocationKind::Module)
    }

    /// A render pipeline's descriptor, where linking its stages refuses it (no stage's
    /// function or metadata is at fault).
    pub fn render_pipeline() -> Location {
        Location::of(LocationKind::RenderPipeline)
    }

    /// This location, tied to render pipeline attachment `attachment`.
    pub fn with_attachment(self, attachment: Attachment) -> Location {
        Location {
            kind: self.kind,
            attachment: Some(attachment),
        }
    }

    /// The render pipeline attachment the error is tied to, if any.
    pub fn attachment(&self) -> Option<Attachment> {
        self.attachment
    }

    /// Whether this is a render pipeline's descriptor ([`Location::render_pipeline`]), which a
    /// stage that compiles under it places at its own function or metadata.
    pub fn is_render_pipeline(&self) -> bool {
        matches!(self.kind, LocationKind::RenderPipeline)
    }

    /// The function, block, and instruction index of a function location (for diagnostics and
    /// census tooling).
    pub fn in_function(&self) -> Option<(&DiagName, Option<u32>, Option<u32>)> {
        match &self.kind {
            LocationKind::Function { func, block, inst } => Some((func, *block, *inst)),
            _ => None,
        }
    }

    /// The entry, argument index, and key of an ABI-metadata location (for diagnostics and census
    /// tooling): a refusal of an entry parameter is at its argument, one of the entry's interface
    /// at the entry.
    pub fn in_metadata(&self) -> Option<(Option<&DiagName>, Option<u32>, Option<&'static str>)> {
        match &self.kind {
            LocationKind::Metadata { entry, arg, key } => Some((entry.as_ref(), *arg, *key)),
            _ => None,
        }
    }
}

impl fmt::Debug for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.kind, f)?;
        if let Some(attachment) = self.attachment {
            write!(f, " at {attachment:?}")?;
        }
        Ok(())
    }
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            LocationKind::Container { offset } => write!(f, "container offset {offset}"),
            LocationKind::Bitstream {
                bit,
                blocks,
                record,
            } => {
                write!(f, "bitstream bit {bit} in blocks {blocks:?}")?;
                if let Some(record) = record {
                    write!(f, ", record {record}")?;
                }
                Ok(())
            }
            LocationKind::Function { func, block, inst } => {
                write!(f, "function {func}")?;
                if let Some(block) = block {
                    write!(f, ", block {block}")?;
                }
                if let Some(inst) = inst {
                    write!(f, ", instruction {inst}")?;
                }
                Ok(())
            }
            LocationKind::Metadata { entry, arg, key } => {
                f.write_str("metadata")?;
                if let Some(entry) = entry {
                    write!(f, " of entry {entry}")?;
                }
                if let Some(arg) = arg {
                    write!(f, ", argument {arg}")?;
                }
                if let Some(key) = key {
                    write!(f, ", key {key}")?;
                }
                Ok(())
            }
            LocationKind::Module => f.write_str("module"),
            LocationKind::RenderPipeline => f.write_str("render pipeline"),
        }?;
        match self.attachment {
            Some(attachment) => write!(f, ", {attachment}"),
            None => Ok(()),
        }
    }
}

/// An error decoding or canonicalizing AIR input.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputError {
    /// What went wrong.
    pub kind: InputErrorKind,
    /// Where in the input it was found.
    pub at: Location,
    /// What the reader found there, for diagnostics only (its Display and Debug print it): an
    /// unknown key's string, or the operand's shape where it read no string
    /// ([`AbiError::UnknownKey`]).
    pub(crate) saw: Option<DiagName>,
}

impl InputError {
    /// An error of `kind` at `at`.
    pub fn new(kind: InputErrorKind, at: Location) -> InputError {
        InputError {
            kind,
            at,
            saw: None,
        }
    }

    /// This error, naming what its reader found where it refused.
    pub(crate) fn saw(self, what: DiagName) -> InputError {
        InputError {
            saw: Some(what),
            ..self
        }
    }
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} at {}", self.kind, self.at)?;
        match &self.saw {
            Some(saw) => write!(f, ", saw {saw:?}"),
            None => Ok(()),
        }
    }
}

impl std::error::Error for InputError {}

/// What went wrong with the input.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputErrorKind {
    /// The metallib container is malformed.
    Container(ContainerError),
    /// The LLVM bitstream is malformed.
    Bitstream(BitstreamError),
    /// A bitcode record is malformed or outside the accepted subset.
    Bitcode(BitcodeError),
    /// The decoded IR breaks a construction invariant.
    Verify(VerifyError),
    /// An intrinsic call is ill-formed.
    Intrinsic(IntrinsicError),
    /// AIR metadata is inconsistent with the ABI.
    Abi(AbiError),
    /// Canonicalization cannot complete.
    Canon(CanonError),
}

/// Container-layer errors.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerError {
    /// The input starts with no metallib, bitcode-wrapper, or bitcode magic, a wrapper's stream
    /// does not start with the bitcode magic, a universal file's AIR slice is no metallib, or a
    /// Mach-O universal file yields no AIR slice (`container`'s module docs).
    BadMagic,
    /// The input ends before a structure it declares.
    Truncated {
        /// The input length, in bytes, the structure needs.
        need: u64,
        /// The input's length in bytes.
        have: u64,
    },
    /// The metallib header states a container version the reader does not support.
    UnsupportedContainerVersion {
        /// The header's major version.
        major: u16,
        /// The header's minor version.
        minor: u16,
    },
    /// A function's bitcode does not hash to its `HASH` tag (SHA-256), in any library but a Core
    /// Image kernel library, whose `HASH` is not checked (`container`'s docs).
    HashMismatch,
    /// An offset or size that points outside the file or its section, or ranges of two
    /// functions' bitcode or metadata that overlap.
    BadOffset,
    /// A malformed tag or tag list: it overruns its region, has the wrong length for its tag, or
    /// disagrees with its record's size word.
    BadTag,
    /// A tag that may appear once per function appears twice.
    DuplicateTag,
    /// A function entry lacks a required tag (`NAME`, `TYPE`, `HASH`, `OFFT`, `VERS`). `MDSZ` is not
    /// required: without it, a function's bitcode runs to the next module's start (`container`'s
    /// docs).
    MissingTag,
    /// Metal's own universal metallib (`0xCBFEBABE`) without the slice of its AIR.
    NoAirSlice,
}

/// Bitstream-layer errors. Excess block nesting is `Limit::BitstreamNesting`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitstreamError {
    /// A malformed abbreviation definition (no operands, a misplaced array or blob, an unknown
    /// encoding, a bad width), or a field width out of range.
    BadAbbrev,
    /// A VBR value that does not fit 64 bits.
    BadVbr,
    /// A read past the end of the stream or of the enclosing block.
    UnexpectedEnd,
    /// An abbreviation id that no definition in scope gives (at the top level, any id but a
    /// block's).
    UnknownAbbrevId {
        /// The abbreviation id read.
        id: u32,
    },
    /// A `BLOCKINFO` block with a nested block, an abbreviation before its first `SETBID`, or a
    /// `SETBID` without an operand.
    BadBlockInfo,
    /// A blob that does not start at a byte boundary.
    BadBlob,
    /// A block ends at a different position than its length word declares, or overruns its parent.
    BadBlockLength,
    /// A field exceeds the range of what it encodes (block id, record code, abbrev width).
    ValueOutOfRange,
}

/// Bitcode-record errors.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitcodeError {
    /// The module's `VERSION` record states a version other than 1 or 2 (version 0, absolute value
    /// ids, is not read).
    UnsupportedBitcodeVersion {
        /// The version the record states.
        version: u64,
    },
    /// An `IDENTIFICATION` block that repeats, follows the module, or has an epoch other than 0.
    BadIdentification,
    /// A block where none of that id is accepted: an unknown block, a second module, or a
    /// sub-block of a block that holds only records.
    UnknownBlock {
        /// The block's id.
        block: u32,
    },
    /// A record code its block does not define.
    UnknownRecord {
        /// The enclosing block's id.
        block: u32,
        /// The record's code.
        code: u32,
    },
    /// A record with missing, out-of-range, or inconsistent operands, or a block whose structure
    /// is wrong (a block ending early, a record at the top level, no module block).
    MalformedRecord {
        /// The enclosing block's id.
        block: u32,
        /// The record's code (0 when the block's structure is wrong).
        code: u32,
    },
    /// A record names a value that does not exist or is of the wrong kind.
    BadValueRef,
    /// A malformed or cyclic type, or a record that names a missing type or one of the wrong
    /// kind.
    BadType,
    /// An attribute kind, encoding, or `memory(..)` version that LLVM does not define.
    UnknownAttribute,
    /// Metadata that refers to a missing node, a named-metadata name without its operands, or an
    /// attachment that is not a node.
    BadMetadata,
    /// A string table (`STRTAB`) that is missing, repeated, or not exactly one blob.
    BadStringTable,
    /// The data layout string is not UTF-8 or does not parse.
    BadDataLayout,
}

/// IR construction invariants.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// A function body has no block, or a block is empty, does not tile the instruction arena,
    /// or does not end in a terminator.
    MissingTerminator,
    /// A terminator before the last instruction of its block.
    TerminatorNotLast,
    /// A branch targets the function's entry block.
    EntryBlockHasPredecessors,
    /// A branch names a block the function does not have, or a block's name is not a symbol.
    BadBlockRef,
    /// An operand names an argument, instruction, constant, function, or symbol that does not
    /// exist, or the result of a `void` instruction.
    BadValueRef,
    /// An operand's type does not fit its instruction (or an intrinsic callee has a body).
    OperandType,
    /// An instruction's result type does not exist or does not fit its operation.
    ResultType,
    /// A PHI after a non-PHI in its block, or whose incoming blocks are not its block's
    /// predecessors.
    PhiPredecessors,
    /// A reachable use that its definition does not dominate.
    UseNotDominated,
    /// A type breaks the type-construction rules (bad width, unsized member, missing child).
    MalformedType,
    /// A constant breaks the constant typing rules.
    MalformedConstant,
    /// Metadata refers to a missing node, string, or constant.
    MalformedMetadata,
    /// A function's signature, attributes, or linkage are inconsistent.
    MalformedFunction,
    /// A global's type, initializer, or linkage are inconsistent.
    MalformedGlobal,
}

/// Intrinsic decode errors.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntrinsicError {
    /// The call's signature does not match the intrinsic's typed signature.
    SignatureMismatch,
    /// A declaration named `air.*` or `llvm.*` whose own type is not that intrinsic's signature,
    /// so no call of it can be bound: another Metal compiler's spelling of the operation (an AIR
    /// 2.1 texture read states no residency status, an AIR 1.11 atomic no volatile flag). Carries
    /// the declaration's symbol; its location names the function whose body calls it.
    DeclaredSignatureMismatch {
        /// The declaration's symbol, without the `@`.
        name: DiagName,
    },
    /// An operand that must be an immediate is not a constant.
    ImmediateNotConstant,
}

/// AIR metadata ABI errors (the ABI's cross-checks).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbiError {
    /// A named list, key, option, role, or stage attribute the ABI does not define, or one the
    /// role or stage at hand does not accept.
    UnknownKey,
    /// A required key or operand is absent (for example a buffer's `air.location_index`).
    MissingKey,
    /// A value of the wrong type or range, a repeated single-valued key, or a node of the wrong
    /// shape.
    BadValue,
    /// The metadata disagrees with a function's signature: not one binding per parameter,
    /// outputs that do not match the return type, or a control-point function of the wrong type.
    SignatureMismatch,
    /// A metallib function's container metadata (`TYPE`, `CNST`) disagrees with its bitcode's
    /// ABI (`AirAbi::check_container`).
    ContainerMismatch,
    /// A parameter's role disagrees with its type.
    RoleTypeMismatch,
    /// `air.arg_type_size` disagrees with the DataLayout size of the pointee.
    TypeSizeMismatch,
    /// `air.struct_type_info` disagrees with the DataLayout of the pointee.
    StructInfoMismatch,
    /// A constexpr sampler word does not decode.
    BadSamplerState,
    /// An entry parameter's argument-table slots run past Metal's table for its kind: 31 buffer
    /// entries (a buffer or argument buffer, a buffer table's elements, or an acceleration
    /// structure or function table, which bind at a buffer index), 31 threadgroup memory
    /// entries, 128 texture entries, or 16 sampler entries per function, every GPU family's
    /// maximum in Metal's feature set tables. No Metal compiler emits such a binding. A kernel of
    /// a pipeline of OpenCL mode takes 1,024 buffer entries (`canon::opencl::MAX_ARGUMENTS`).
    SlotPastTable,
    /// An entry's root carries a trailing attribute its stage does not read: one no stage models,
    /// or one another stage models (`early_fragment_tests` on a kernel). Named by the key the root
    /// states: the string operand itself, or a keyed node's first string.
    UnknownStageAttribute(DiagName),
}

/// Canonicalization errors. Recursion, dynamic calls and a static initializer no evaluation gives
/// constant bytes are `Unsupported(Feature::Recursion | Feature::DynamicCall |
/// Feature::StaticInitializer)`; an unsupplied function constant with a surviving value use is
/// `Error::NeedsInput`; the inline cap is `Limit::InlinedInstructions`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanonError {
    /// A reachable branch or switch tests a literal `undef` or `poison` (undefined behavior).
    UndefCondition,
    /// A reachable call to a function the module defines (or a linked function a stub resolves
    /// to), at a function type whose arguments differ from the function's parameters in count or
    /// in shape (identified structs matched by body). No rule binds such a call's arguments to the
    /// callee's parameters: an LLVM call's arguments match its own function type, and a call
    /// through an incompatible function type is undefined behavior in C and C++ (C11 6.5.2.2p9),
    /// which MSL inherits; which argument a parameter receives would be Apple's backend's calling
    /// convention, which AIR does not carry. A call at another type whose arguments match (another
    /// return type, identically shaped structs of other names) or of a variadic type is
    /// `Unsupported{DirectCall}`.
    CallTypeMismatch,
}

/// Why reading or canonicalizing AIR did not produce a module or an entry.
///
/// The translator's error type converts each variant into its own one to one
/// (`Unsupported` with `Needs::NotImplemented`, `InvalidRequest` as `InvalidDescriptor`), so
/// nothing here is lost or reclassified on the way out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Valid AIR that the front end does not cover: a construct of a typed [`Feature`] not
    /// implemented yet.
    Unsupported(Unsupported),
    /// An input the request did not supply: a function-constant value or a linked function.
    NeedsInput(MissingInput),
    /// Malformed or ABI-inconsistent input, or input that fails IR verification.
    InvalidInput(InputError),
    /// The request (entry, function-constant values, linked functions) is inconsistent with the
    /// library.
    InvalidRequest(RequestError),
    /// A deterministic cap was exceeded (structural caps, work units, ledger bytes). Permanent for
    /// the input.
    LimitExceeded(Limit),
    /// The wall-clock deadline passed. Transient: never cached or recorded as an observation.
    Budget(BudgetExceeded),
    /// The caller cancelled the attempt. Transient.
    Cancelled,
    /// An internal invariant failed: a builder or verifier rejection, or a host allocation the
    /// ledger admitted that failed.
    Internal(InternalError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported(u) => write!(f, "unsupported: {u}"),
            Error::NeedsInput(i) => write!(f, "needs input: {i:?}"),
            Error::InvalidInput(e) => write!(f, "invalid input: {e}"),
            Error::InvalidRequest(e) => write!(f, "invalid request: {e:?}"),
            Error::LimitExceeded(l) => write!(f, "limit exceeded: {l:?}"),
            Error::Budget(b) => write!(f, "budget exceeded: {b:?}"),
            Error::Cancelled => f.write_str("cancelled"),
            Error::Internal(e) => write!(f, "internal error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<InputError> for Error {
    fn from(e: InputError) -> Error {
        Error::InvalidInput(e)
    }
}

impl From<Unsupported> for Error {
    fn from(u: Unsupported) -> Error {
        Error::Unsupported(u)
    }
}

/// A typed refusal of valid AIR: which construct ([`Feature`]), where, and the symbol it names.
/// The front end refuses only what this version does not implement, on every device; the
/// translator reports it as `Needs::NotImplemented`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported {
    /// The refused construct.
    pub feature: Feature,
    /// Where in the input it was found (`None`: not located).
    pub location: Option<Location>,
    /// The symbol the refused construct names, for diagnostics only: an unknown intrinsic, or the
    /// callee of a call that needs linking. Opaque like every [`DiagName`].
    pub symbol: Option<DiagName>,
}

impl Unsupported {
    /// `feature`, not implemented by this version.
    pub fn not_implemented(feature: Feature) -> Unsupported {
        Unsupported {
            feature,
            location: None,
            symbol: None,
        }
    }

    /// Attach the input location.
    pub fn at(mut self, location: Location) -> Unsupported {
        self.location = Some(location);
        self
    }

    /// Name the symbol the refused construct names (diagnostics only).
    pub fn naming(mut self, symbol: DiagName) -> Unsupported {
        self.symbol = Some(symbol);
        self
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.feature)?;
        if let Some(symbol) = &self.symbol {
            write!(f, " ({symbol})")?;
        }
        if let Some(at) = &self.location {
            write!(f, " at {at}")?;
        }
        Ok(())
    }
}

/// A Metal-level feature (or input construct) that was refused: the front end's own refusals
/// (`Unsupported`) and the translator's share it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Feature {
    // ---- Input constructs outside the typed model ----
    /// A metallib of a kind the container does not read: its header's `file_type` is none of 0 (an
    /// executable library), 1 (a Core Image kernel library) and 2 (a dynamic library).
    LibraryKind(u8),
    /// A function stage the model does not cover: an intersection function (6), or a stage tag
    /// outside AIR's public stages. A bitcode module is refused whole where one of its intersection
    /// functions takes a resource, a ray payload or an argument a function constant gates.
    Stage(u8),
    /// An LLVM address space the typed model does not define (it defines AIR's `thread` 0
    /// through `threadgroup_imageblock` 4, `object_data` 6, the mesh output handle's 7 and MSL
    /// 4.1's generic 8). The 5 of Apple's AGX ray-tracing and tessellation library modules has no
    /// established meaning and stays refused; a pointer in 6 or 7 outside an object or mesh
    /// function's payload or mesh handle is refused as this feature too, at analysis.
    AddressSpace(u32),
    /// A module-level record outside the accepted subset (alias, ifunc, comdat, …).
    ModuleRecord {
        /// The module block's record code.
        code: u32,
    },
    /// An instruction record outside the closed instruction set.
    Instruction {
        /// The function block's record code.
        code: u32,
    },
    /// A type outside the typed model.
    Type {
        /// The type block's record code.
        code: u32,
    },
    /// A calling convention other than AIR's.
    CallingConvention(u32),
    /// An intrinsic outside the closed set.
    UnknownIntrinsic,
    /// An AGX intrinsic whose semantics are not modeled.
    AgxUnmodeled,
    /// A static initializer that cannot be evaluated.
    StaticInitializer,
    /// Recursion (one variant).
    Recursion,
    /// Indirect calls, function pointers, visible/intersection function tables (one variant).
    DynamicCall,
    /// A call to inline assembly (`asm`) that an entry reaches, other than the empty
    /// `asm sideeffect "", ""` decode drops: the IR gives no assembly a meaning. The refusal names
    /// the expression (`asm "nop", ""`).
    InlineAsm,
    /// Linkage signatures / stitching / dynamic libraries.
    Linking,

    // ---- Control flow and simdgroups ----
    /// Simdgroup width 32 is not achievable for this usage, stage, and device.
    SimdWidth,
    /// A kernel's partial-threadgroups variant (`LoweringInputs::partial_threadgroups`) that the
    /// lowering cannot make, its cause named (`PartialThreadgroupsCause`): a tile function, one
    /// with compute derivatives, a body whose uniform barriers need a vote word that the stage's workgroup memory cannot hold beside its
    /// static arena, or an object function asked for it. The
    /// kernel's dispatches keep the plain module's exact split.
    PartialThreadgroups,
    /// An irreducible region containing a convergent instruction.
    IrreducibleConvergent,
    /// Compute derivatives in a flattened simd tier.
    ComputeDerivativesWithSimd,
    /// Derivatives outside fragment without compute-derivative support.
    ComputeDerivatives,
    /// Quad operations in a stage without quad support.
    QuadOperations,
    /// Simdgroup matrix operations.
    SimdgroupMatrix,
    /// A 16x16x16 simdgroup matrix product
    /// (`air.simdgroup_matrix_16x16x16_[widening_]multiply_accumulate`), in any stage. Metal makes
    /// a pipeline of one only on a GPU of the Apple10 family and later: an M3 Max under macOS
    /// 27.0.1 refuses every one ("simdgroup_matrix<T,16,16x16> operations are supported by
    /// GPUFamily10 and later"). The translation refuses it on every device
    /// (`Needs::NotImplemented`): its fragment layout, which only such a GPU can show, is not
    /// measured.
    SimdgroupMatrix16x16x16,

    // ---- Memory ----
    /// Argument buffers holding textures or samplers (handle domain).
    ArgumentBufferTextures,
    /// Argument-buffer members that are pipeline states, ICBs, function tables, or acceleration
    /// structures.
    ArgumentBufferObjects,
    /// Dereferencing a pointer loaded from memory or made from an integer.
    DereferenceLoadedPointer,
    /// A resource handle used as a byte pointer, or conflicting handle provenance.
    HandleAsPointer,
    /// A constant global whose address escapes.
    ConstantGlobalEscaping,
    /// Threadgroup memory above the device limit.
    ThreadgroupMemorySize,
    /// Threadgroup memory that reads zero until the program writes it, on
    /// `Device::from_queries`' profile: a null initializer of each `Workgroup` variable that holds
    /// it, which needs `shaderZeroInitializeWorkgroupMemory`.
    ZeroedThreadgroupMemory,
    /// `coherent(device)` accesses (Vulkan memory model).
    CoherentMemory,
    /// 64-bit atomics.
    Int64Atomics,
    /// Image atomics beyond 32-bit integers.
    ImageAtomics,
    /// Too many descriptors of one kind in a stage or pipeline.
    DescriptorCount,

    // ---- Arithmetic ----
    /// 64-bit float arithmetic.
    Float64Arithmetic,

    // ---- Textures and samplers (lowering B2, B3) ----
    /// A pixel or vertex format not supported for the required use; a use the format alone does not
    /// name, such as a blend or a read of a colour attachment, names its cause (`FormatCause`).
    Format,
    /// Divergent implicit-LOD sampling or LOD query through a multi-candidate handle.
    DivergentImplicitLod,
    /// Implicit-LOD sampling outside fragment.
    ImplicitLodOutsideFragment,
    /// `min_lod_clamp` without `shaderResourceMinLod`.
    MinLodClamp,
    /// A texel offset the device cannot apply: outside its range, dynamic without the features
    /// `Offset` needs, or on a cube (no offset exists there in Metal or SPIR-V).
    TexelOffset,
    /// Gather with non-constant offsets or components.
    GatherExtended,
    /// A bicubic sample of a texture of a format Metal holds in two planes (`YCBCR10_420_2P`,
    /// `RGB10A8_2P_XR10`), at a slot `LoweringInputs::two_plane_slots` names or through a handle
    /// in a function lowered under `LoweringInputs::two_plane_handles`: the filter over the
    /// converted texels is not built.
    TwoPlaneBicubic,
    /// Multisampled storage images.
    StorageImageMultisample,
    /// Storage images in the vertex stage.
    StorageTextureInVertexStage,
    /// Cube arrays.
    CubeArray,
    /// A sampler of `maxAnisotropy` above 1 for a use that filters, on a device without
    /// `samplerAnisotropy` (`metal::sampler::check_sampler`).
    SamplerAnisotropy,
    /// Sampler LOD bias.
    SamplerLodBias,
    /// Sampler compare functions outside what Vulkan allows for the image.
    SamplerCompare,
    /// A constexpr sampler with pixel coordinates and a compare function, which Apple's compiler
    /// rejects ("invalid values combination in sampler initialization"), so no AIR Metal's
    /// toolchain writes carries one and Metal gives it no answer.
    PixelSamplerCompare,

    // ---- Stages and fragment (lowering B7, B9) ----
    /// Raster order groups without fragment shader interlock.
    RasterOrderGroups,
    /// Framebuffer fetch that needs a feature the device lacks (sample-rate shading for a
    /// multisampled pass's read, or an attachment feedback loop or rasterization-order colour reads
    /// for a `BGR10_XR` or `BGRA10_XR` shader blend that needs the destination).
    FramebufferFetch,
    /// `[[primitive_id]]` in a fragment function on a device without geometry or tessellation
    /// shaders, whose fragment stage reads it from a varying: behind a mesh function or a plain
    /// vertex function, neither of which writes it.
    PrimitiveId,
    /// Vertex amplification.
    VertexAmplification,
    /// Layered rendering (`render_target_array_index`, `viewport_array_index`).
    LayeredRendering,
    /// Clip or cull distances.
    ClipDistance,
    /// Dual-source blending.
    DualSourceBlending,
    /// Barycentric coordinates.
    Barycentrics,
    /// Stencil export.
    StencilExport,
    /// Per-sample shading.
    SampleRateShading,
    /// Metal's pull-model interpolation (`interpolant` fragment inputs and their
    /// `interpolate_at_center`, `_centroid`, `_sample` and `_offset` functions) in a form not
    /// lowered: an interpolant read other than as the interpolant of one of its functions (chosen
    /// at run time, stored or passed on), or one a mesh function writes per primitive. On a device
    /// without `sampleRateShading` (which the `InterpolationFunction` capability needs), refused as
    /// needing it. A read at a sample or an offset where some of the quad may have left is
    /// [`Feature::DivergentInterpolation`].
    PullModelInterpolation,
    /// Metal's pull-model interpolation at a sample or an offset (`interpolate_at_sample`,
    /// `interpolate_at_offset`) outside the fragment function's first block, or after a
    /// `discard_fragment` in it, where some of the quad's invocations may have left the control
    /// flow, in a form not lowered, on any device: at a run-time offset, or at a run-time sample
    /// index of an interpolant that is not a whole variable. In a function that loops over its
    /// covered samples, whose body runs once the helper invocations have left, so is one in the
    /// first block, at any offset or at any sample of such an interpolant. A device's
    /// `InterpolateAtSample` and `InterpolateAtOffset` may read the quad's other invocations, and
    /// RADV's read values that are not the input's there, measured on the Radeon RX 7900 XTX (RADV
    /// NAVI31, Mesa 26.2.6): in full quads of an 8x8 target, a read in a branch the odd columns
    /// take or in a loop whose trip count differs by column (`four_branch` read `[0.0, 0.469,
    /// 0.0]` where `[0.4375, 0.469, 0.094]` is the colour), and in a 1x1 target, whose quad holds
    /// three helpers, a read in a loop over `[[sample_mask]]` or a branch the helpers skip (values
    /// to `1e34`). So such a read is made in the function's first block, where every invocation of
    /// the quad runs: at a constant sample or offset there, at a run-time sample index at every
    /// sample of the pipeline there, the site taking its sample's; an operand the first block
    /// cannot have is this gap.
    DivergentInterpolation,
    /// The pixel's coverage (`[[sample_mask]]` read) in a fragment function that runs once per
    /// sample: Metal hands every invocation the whole pixel's coverage, while a Vulkan invocation
    /// under sample shading sees only the bits of the samples it shades, and nothing gathers a
    /// pixel's sample invocations.
    PixelCoverageAtSampleRate,
    /// Too many interface components or locations.
    InterfaceComponents,
    /// A fragment input without a vertex or mesh output of its key and type: a Metal link error
    /// (`NotRepresentable`, whose `Error::basis` is `MetalMeasured`, for the shapes measured in
    /// conformance case `unmatched-varyings`), or `NotImplemented` (basis `Ours`) for unmeasured
    /// `bfloat` mismatches.
    /// Behind a vertex function, an IEEE `half` output widens to a `float` input of equal
    /// component count. A fragment input that differs from its output in component count alone, behind a
    /// vertex or mesh function whose module states `agx.allow_mismatched_component_counts` as 1
    /// (`StageIo::mismatched_component_counts`), Metal links (measured for a vertex function).
    /// Link places a narrower one behind a vertex function at its output, where the description
    /// states `maintenance4`, and a render pipeline's compile declares a vertex output a wider
    /// one reads at its count (`LoweringInputs::widened_varyings`); a wider one behind a vertex
    /// function compiled without that, one behind a mesh function, and a narrower one on a
    /// description without `maintenance4` are not implemented (`NotImplemented`). The refusal
    /// names how the input differs (`VaryingCause`).
    UnmatchedVarying,
    /// A vertex buffer layout stepped per instance at a rate above 1 on a device without
    /// `vertexAttributeInstanceRateDivisor`, or at a rate past `maxVertexAttribDivisor`.
    /// The refusal names the missing feature or the limit.
    VertexStepRate,
    /// More fixed-function vertex attributes or bindings than `maxVertexInputAttributes` or
    /// `maxVertexInputBindings`, or an attribute that ends past its layout's nonzero static
    /// stride where strides are dynamic state. The shader pulls an attribute whose offset or
    /// static stride exceeds the device's limit or breaks its alignment or portability rules.
    VertexInputLayout,

    // ---- the refused families, not implemented yet ----
    /// Tessellation: a post-tessellation vertex function and its pipeline's patch draws, through
    /// the device's tessellation stages (`tessellationShader`). The front end refuses such a
    /// function's control-point input used other than through its fetch function, or that function
    /// called other than on the input.
    Tessellation,
    /// An object or mesh function on a device without the mesh shading features it needs, or whose
    /// payload, vertices or primitives pass the device's limits; and a payload pointer that is not
    /// one of the function's one payload argument.
    MeshShading,
    /// A tile's memory: an implicit imageblock, a tile's threadgroup memory reached by a tile or a
    /// fragment function, or a tile pipeline of more than one sample.
    TileShading,
    /// An imageblock outside the forms implemented, its cause named (`ImageblockCause`): a
    /// multisample imageblock's operation, a fragment function's imageblock view, or an explicit
    /// imageblock's stage, parameters, layout, data operands, memory or slice write of a shape not
    /// modelled. Tile functions run on single-sample passes.
    Imageblocks,
    /// Ray tracing on a device without `rayQuery`, `accelerationStructure` and
    /// `bufferDeviceAddress`, and forms no lowering is built for: an intersector of motion or
    /// curves, an `intersection_query`, an acceleration structure that is not one entry argument,
    /// or an intersection's primitive data.
    RayTracing,
    /// A Metal 4 tensor outside `matmul2d`'s modeled forms: one bound as an argument or an argument
    /// buffer's member, an operation of one made in the function (an element, a stride), or a
    /// `matmul2d` of extents, operands or a header's spelling that has no expansion.
    Tensors,
    /// A vertex function of a pass with a rasterization rate map that writes a viewport or
    /// render-target array index or follows tessellation, or any on a device without
    /// `shaderOutputViewportIndex`, `shaderDrawParameters` and `multiViewport`.
    RasterizationRateMap,
    /// An indirect command encoded by a shader in a form not built (a compute command, a pipeline
    /// state, a barrier, an object or mesh buffer, a buffer's own stride, or a draw of another
    /// primitive type than triangles), or on a device without a feature it needs (the stage's
    /// stores, `shaderDrawParameters`).
    GpuEncodedIndirectCommands,

    // ---- Device ----
    /// The device's Vulkan version is below the 1.2 floor.
    VulkanVersion,
    /// The description's `maxPushConstantsSize` is below 128 bytes, Vulkan's least and the least
    /// push window a stage is lowered for: a compute stage's dispatch region and buffer addresses,
    /// a render pipeline's two stages together.
    PushWindow,
    /// The identity pointer and handle domains, where a pointer is the device address it holds and
    /// a texture's or sampler's handle is its `gpuResourceID`: on a device without
    /// `bufferDeviceAddress` and `shaderInt64`
    /// (needing them, with no cause), and, on any device, a compile of a function holding a form
    /// they do not lower yet (`Needs::NotImplemented`, the form named by `IdentityCause`).
    IdentityDomains,
    /// A constants-block record LLVM defines that the typed model has no form for (a block
    /// address, a `select` and the other constant expressions of [`ConstantRecord`]), by LLVM's
    /// name for it.
    Constant {
        /// The record.
        record: ConstantRecord,
    },
    /// An LLVM attribute kind that changes the calling ABI and that AIR does not use
    /// (`inalloca`, `preallocated`, `byref`, `nest`, the `swift*` kinds).
    Attribute {
        /// The LLVM attribute kind number.
        kind: u32,
    },
    /// A bitcode record LLVM defines in `block` that the typed model does not cover and that has
    /// no more specific variant (legacy spellings predating module version 2, such as the old
    /// metadata node and string records and pre-group attribute entries).
    BitcodeRecord {
        /// The block's id.
        block: u32,
        /// The record's code within the block.
        code: u32,
    },
    /// An atomic access or fence in a synchronization scope other than LLVM's built-in
    /// `singlethread` and system scopes.
    SyncScope,
    /// Simdgroup operations of a class the stage's subgroups do not support (the stage is not in
    /// `subgroupSupportedStages`, or an operation class is missing from
    /// `subgroupSupportedOperations`).
    SubgroupOperations,
    /// A call to a defined function the inliner cannot take: a variadic callee, a `byval`
    /// argument, whose private copy inlining would have to materialize, or a call at another
    /// function type whose arguments match the parameters (another return type, or identically
    /// shaped structs of other names). A call at a function type whose arguments differ from the
    /// parameters in count or shape is `InvalidInput(Canon(CallTypeMismatch))`.
    DirectCall,
    /// A switch case literal wider than 32 bits: the structurizer emits 32-bit `OpSwitch`
    /// selectors.
    WideSwitchLiteral,
    /// An instruction, intrinsic, or interface element of a lowering family that the family does
    /// not lower, where no other feature names it.
    Lowering(LowerFamily),
    /// A sampler address mode the device lacks (`MirrorClampToEdge`).
    SamplerAddressMode,
    /// `alphaToOneEnabled` on a device without Vulkan's `alphaToOne` feature, the exact
    /// counterpart (`VkPipelineMultisampleStateCreateInfo::alphaToOneEnable`). A device that has
    /// the feature draws the pipeline.
    AlphaToOne,
    /// Buffer or image stores or atomics in a vertex or fragment function without the stage's
    /// store feature (`vertexPipelineStoresAndAtomics`, `fragmentStoresAndAtomics`).
    StageStoresAndAtomics,
    /// An observed read of a pointer entry argument that a function-constant predicate removes,
    /// other than an absent buffer (which reads as null) or an absent texture or sampler read only
    /// as the texture or sampler operand of texture calls (an absent read): a texture used another
    /// way, an element of a texture table (a read, query, or sample; a write to or fence of the
    /// texture itself is dropped, as Metal drops it), threadgroup memory, an object, a
    /// pointer-typed imageblock or control-point input, or a sampler merged with a present one. The
    /// argument is not declared (MSL 5.8.1.2) and Metal defines no value for it (its compiler drops
    /// a store of such a read and gives arithmetic on it NaN), and no contained answer for a
    /// dereference is established. An absent read yields zero.
    /// An absent argument passed by value (its parameter is not a pointer: a vertex attribute, a
    /// stage input, a varying, a color input, a builtin, imageblock data, an indirect constant, a
    /// per-patch attribute) reads zero instead. A read nothing observes is `undef`, or goes; a
    /// return observes only the outputs the predicates keep, so a read that feeds only a removed
    /// output is unobserved.
    FunctionConstantArgument,
    /// A use of Metal's bicubic filter that no Metal reading establishes: `min_lod_clamp` (Apple's
    /// device compiler fails to build the pipeline), `mirrored_repeat`, a dynamic offset, a
    /// comparison, an LOD query, a 3D, cube, depth, integer, or heap texture, min/max reduction, or
    /// anisotropy; at bind time, a bound pixel format of no measured family. Every other bicubic
    /// sample is Metal's measured filter emulated by fetches (`lower::sampler::bicubic`).
    SamplerBicubicFilter,
    /// A ray intersection through intersection functions: an intersection function table bound, or
    /// an `intersect` call with a non-null one or an intersection function buffer, whose candidates
    /// Metal hands to the table's functions.
    IntersectionFunctionTable,
    /// Color attachments whose write masks or blend states differ, as Metal sets them per
    /// attachment, on a device without `independentBlend`, where no identical set of states
    /// leaves every attachment as Metal would.
    IndependentBlending,
    /// A `rasterSampleCount` outside the device's framebuffer sample counts for the pipeline's
    /// attachments (`framebuffer*SampleCounts`), and, for a color attachment, outside its own
    /// format's.
    RasterSampleCount,
    /// The render encoder's `MTLTriangleFillModeLines` (`polygonMode` `LINE`) on a device
    /// without `fillModeNonSolid`.
    TriangleFillLines,
    /// The render encoder's `TriangleFillMode::Points` (`polygonMode` `POINT`) on a device
    /// without `fillModeNonSolid`, or on a portability-subset device without `pointPolygons`.
    TriangleFillPoints,
    /// The render encoder's `MTLDepthClipModeClamp` (`depthClampEnable`) on a device without
    /// `depthClamp`.
    DepthClipClamp,
    /// `CONSTANT_ALPHA` or `ONE_MINUS_CONSTANT_ALPHA` (Metal's `BlendAlpha` factors) as a color
    /// blend factor on a portability-subset device without `constantAlphaColorBlendFactors`.
    ConstantAlphaBlendFactor,
    // The runtime's refusals of texture objects and texture commands. Each depends on the Vulkan
    // device or on a Metal measurement, so another device or a later measurement can lift it;
    // what no Vulkan device can ever have is the runtime's Apple-only class instead.
    /// A stage whose private memory (its `thread` variables and arrays, and the constants it
    /// holds per thread) takes more Function storage a thread than the device holds correctly
    /// (`VkLimit::FunctionStorageBytesPerThread`): its measured value, or on a device not measured
    /// the floor of 16 KiB, and for a vertex or fragment function there the 192 KiB Metal was
    /// measured to hold. A stage with a call stack is refused as `Recursion` instead.
    PrivateMemory,
    /// Reflection of an argument whose answer Metal's has not been measured for (`reflection`):
    /// a type the MSL type grammar does not cover, a binding kind no probe has asked Metal about
    /// (explicit imageblocks and imageblock data, argument-buffer function tables, acceleration
    /// structures and render pipeline states), or, in a library's answer, an index a function
    /// constant computes. The symbol names the argument's type.
    Reflection,
    /// A `depth_stencil_state` a function reads from an argument buffer or takes as a parameter,
    /// the state of an indirect render command, which no record holds. (A render command's state
    /// setters, `render_command::set_cull_mode` and the rest, are `GpuEncodedIndirectCommands`, as
    /// every encoder operation is.) Metal's Apple10 family alone lists the feature, and Metal's
    /// compiler refuses such a function on an Apple9 GPU. The translation refuses it on every
    /// device (`Needs::NotImplemented`).
    IndirectRenderState,
    /// A fragment function's read of a Metal 3.1 program-scope built-in variable that Metal does
    /// not lower there: a global `thread_index_in_quadgroup` (`air.get_thread_index_in_quadgroup`),
    /// which Apple's compiler takes in a fragment function but whose render pipeline the M4 and
    /// the M3 Max refuse, while they run the same built-in as the fragment's parameter. The
    /// translation refuses it on every device (`Needs::NotImplemented`).
    GlobalBuiltinInFragment,
    /// A private fixed-function property of Metal's pipeline descriptor (Apple SPI, OpenGL on
    /// Metal's) set to a value whose effect the translation has not built: the property it names
    /// ([`PrivateRenderField`]). Metal's answer for each was measured; building it is open work.
    PrivateRenderState(PrivateRenderField),
    /// A texture, a sampler or threadgroup memory bound at program scope (MSL 3.2's
    /// `!air.global_bindings`), one or an array, that the entry reads: only a bound buffer becomes
    /// a parameter. Metal takes each: an Apple M3 Max under macOS 27.0.1 runs kernels that read a
    /// bound texture and sampler, a bound sampler array and bound threadgroup memory.
    /// Basis: metal-takes (an Apple M3 Max under macOS 27.0.1)
    ProgramScopeResource,
    /// A buffer bound at program scope at a slot that a parameter of the entry, or another binding
    /// it reads, binds with another role or type. Metal takes it: on an Apple M3 Max under macOS
    /// 27.0.1, a `device float *` and a `constant uint *` bound at one index read the one buffer
    /// bound there.
    /// Basis: metal-takes (an Apple M3 Max under macOS 27.0.1)
    ProgramScopeSharedSlot,
    /// A program-scope binding in the module of a function a pipeline links (a visible function,
    /// or a dynamic library's). Metal takes it: on an Apple M3 Max under macOS 27.0.1, a kernel's
    /// pipeline links another library's visible function, which reads the buffer the kernel's
    /// stage binds at the global's index.
    /// Basis: metal-takes (an Apple M3 Max under macOS 27.0.1)
    ProgramScopeLinked,
    /// A read of a buffer bound at program scope other than a load of the pointer its global
    /// holds. `xcrun metal` 32023.922 writes every read so, `&p` included, so only other AIR reaches
    /// it.
    ProgramScopeRead,
    /// A generic pointer (MSL 4.1's `addrspace(8)`) that canonicalization cannot make a pointer of
    /// one address space, by how it comes to hold a space only the run knows
    /// ([`GenericPointer`]). Vulkan's logical addressing has no pointer that may point into either
    /// of two storage classes.
    GenericPointer(GenericPointer),
    /// The coverage after the depth and stencil tests (`[[sample_mask, post_depth_coverage]]`).
    /// Vulkan's one form reads `SampleMask` under `VK_EXT_post_depth_coverage`, which no runtime
    /// enables; no form is built.
    PostDepthCoverage,
}

/// A private property of Metal's render pipeline descriptor that
/// [`Feature::PrivateRenderState`] refuses at a value other than Metal's default
/// (`PrivateRenderState`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrivateRenderField {
    /// `sampleCoverage` other than 1 at a sample count past 4, where Metal was not measured.
    SampleCoverage,
    /// `alphaTestEnabled` with a test the translation has not built: an `alphaTestFunction` past
    /// `MTLCompareFunctionAlways`, a pipeline without a fragment function, a fragment function
    /// whose color 0 is not four `float` or `half` lanes (Metal's compiler fails a function that
    /// writes no color 0 under the test), or one that loops over its covered samples.
    AlphaTest,
    /// `logicOperationEnabled` with an operation other than copy and no-op: on a device without
    /// `logicOp` (`Unsupported::needs` naming it), or where Vulkan's operation is not Metal's (an
    /// sRGB attachment, a float attachment that blends, a format whose operation Metal was not
    /// measured with).
    LogicOperation,
    /// `pointSmoothEnabled`.
    PointSmooth,
    /// `explicitVisibilityGroupID` other than the default in a pipeline whose
    /// `maxVertexAmplificationCount` is past 1.
    ExplicitVisibilityGroup,
    /// `fragmentDepthCompareClampMask` other than 0 in a pipeline whose fragment function makes a
    /// depth comparison through an argument buffer's sampler, which no bit of the mask names
    /// (Metal's answer unmeasured).
    FragmentDepthCompareClamp,
}

/// A family of AIR operations the translator lowers, as `Feature::Lowering` names it in a
/// refusal of an operation it does not lower yet. Exhaustive: the translator's selection answers
/// for every family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LowerFamily {
    /// Math, conversions, comparisons, composites (`lower::arith`).
    Arith,
    /// Loads, stores, address arithmetic, atomics, memory intrinsics (`lower::access`).
    Access,
    /// Image operations (`lower::texture`).
    Texture,
    /// Sampling (`lower::sampler`).
    Sampler,
    /// Simdgroup, quad, and matrix operations (`lower::simd`).
    Simd,
    /// Barriers and derivatives (`lower::sync::barrier`).
    Barrier,
    /// Fences and the memory model (`lower::sync::memory_model`).
    MemoryModel,
    /// Fragment-only operations (`lower::fragment`).
    Fragment,
    /// Stage inputs, outputs, and varyings (`lower::stage_io`); a refusal names the structure it
    /// met (`StageIoCause`).
    StageIo,
    /// Dispatch builtins and regions (`lower::dispatch`).
    Dispatch,
    /// A post-tessellation vertex function's patch inputs and builtins (`lower::tessellation`).
    Tessellation,
    /// Ray intersection and acceleration structures (`lower::raytracing`).
    RayTracing,
    /// An object function's mesh grid and a mesh function's outputs (`lower::mesh`).
    Mesh,
}

/// How a refused generic pointer comes to hold an address space only the run knows
/// (`Feature::GenericPointer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum GenericPointer {
    /// Pointers of two address spaces reach it, as the run picks, and something reads it that
    /// taking it apart into a pointer of each does not cover: it is stored, held in an aggregate,
    /// passed to a call or an atomic, made an integer or ordered against another.
    TwoSpaces,
    /// It is loaded from memory other than a thread allocation whose every use the translation
    /// sees and whose generic pointers no other write may overlap, or is an atomic operation's
    /// old value.
    Memory,
    /// It is held in an aggregate or a vector value the translation does not follow element by
    /// element: one an instruction makes other than `insertvalue`, `extractvalue`,
    /// `insertelement`, `extractelement`, `shufflevector`, `phi`, `select` and `freeze` (a load's
    /// is [`GenericPointer::Memory`], a call's [`GenericPointer::Call`]), a part taken from a
    /// constant aggregate, or a constant expression in an aggregate constant.
    Aggregate,
    /// It crosses a call, alone or in an aggregate: a call's argument or result (other than a
    /// space query's pointer), a parameter, or the returned value.
    Call,
    /// It is made from an integer (`inttoptr`), or is a constant that is no address space's
    /// pointer made generic.
    Integer,
}

/// A constants-block record that LLVM defines (`LLVMBitCodes.h`'s `ConstantsCodes`, and
/// `CAST_PTRTOADDR` among its cast opcodes) and that the typed model has no form for
/// (`Feature::Constant`), by LLVM's name. LLVM's code follows each name. A later LLVM's new
/// record is a new variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ConstantRecord {
    /// A `select` constant expression (`CST_CODE_CE_SELECT`, 13).
    Select,
    /// An `extractelement` constant expression (`CST_CODE_CE_EXTRACTELT`, 14).
    ExtractElement,
    /// An `insertelement` constant expression (`CST_CODE_CE_INSERTELT`, 15).
    InsertElement,
    /// A `shufflevector` constant expression (`CST_CODE_CE_SHUFFLEVEC`, 16, and
    /// `CST_CODE_CE_SHUFVEC_EX`, 19, whose result length differs from its operands').
    ShuffleVector,
    /// An `icmp` or `fcmp` constant expression (`CST_CODE_CE_CMP`, 17).
    Compare,
    /// A `blockaddress` (`CST_CODE_BLOCKADDRESS`, 21).
    BlockAddress,
    /// A unary constant expression, `fneg` (`CST_CODE_CE_UNOP`, 25).
    UnaryOp,
    /// A `dso_local_equivalent` (`CST_CODE_DSO_LOCAL_EQUIVALENT`, 27).
    DsoLocalEquivalent,
    /// A `no_cfi` function reference (`CST_CODE_NO_CFI_VALUE`, 29).
    NoCfi,
    /// A `getelementptr` constant expression with an `inrange` range (`CST_CODE_CE_GEP_WITH_INRANGE`,
    /// 31).
    GepWithInrange,
    /// A signed pointer, `ptrauth` (`CST_CODE_PTRAUTH`, 33, and `CST_CODE_PTRAUTH2`, 34).
    PtrAuth,
    /// A constant of LLVM's byte type (`CST_CODE_BYTE`, 35, and `CST_CODE_WIDE_BYTE`, 36), which
    /// the type table refuses too.
    Byte,
    /// A `ptrtoaddr` cast constant expression (`CST_CODE_CE_CAST` with `CAST_PTRTOADDR`, 13).
    PtrToAddr,
}

/// An input the request did not supply.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MissingInput {
    /// A call through a visible-function reference (`!air.visible_function_references`)
    /// survived specialization, and no linked function has the name it references. `symbol` is that
    /// name.
    LinkedFunction {
        /// The symbol the reference names.
        symbol: DiagName,
    },
    /// A call to a function, or a use of a variable, that the module imports from a dynamic
    /// library (a declaration its `air.dyld_flat_table` names) survived specialization, and no
    /// dynamic library the stage links exports it (`MTLDynamicLibrary`).
    DynamicSymbol {
        /// The import's symbol.
        symbol: DiagName,
    },
    /// An import's use survived specialization while a dynamic library an install name names
    /// was not supplied (it could not be loaded): Metal's creation fails then, whatever the
    /// other libraries export.
    DynamicLibrary {
        /// The first install name of the search with no library.
        install_name: DiagName,
    },
}

/// The request is inconsistent with the library: its entry, its function-constant values, or a
/// linked function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestError {
    /// The requested entry point is not in the library.
    EntryNotFound {
        /// The entry name the request gave.
        requested: DiagName,
        /// How many entry points the library declares.
        available: u32,
    },
    /// More than one entry matches the request.
    AmbiguousEntry {
        /// The entry name the request gave.
        requested: DiagName,
    },
    /// A function-constant index that the function does not declare, in a request made to the
    /// canonicalizer directly (a `SpecRequest`, a linked module's constants).
    FunctionConstantIndex {
        /// The index the request names.
        index: u32,
    },
    /// A function-constant value of the wrong type.
    FunctionConstantType {
        /// The constant's index.
        index: u32,
    },
    /// A raw Metal enum value outside the known set.
    UnknownEnumValue {
        /// The Metal enum's type name (for example `MTLDataType`).
        ty: &'static str,
        /// The raw value given.
        value: u32,
    },
    /// A linked function that cannot resolve the visible-function reference naming it. `name` is
    /// the function's name.
    LinkedFunction {
        /// The linked function's name.
        name: DiagName,
        /// Why it cannot resolve the reference.
        problem: LinkProblem,
    },
    /// Two color outputs of the function that remain under its function-constant values write
    /// color attachment `color` at blend index `index` (`[[color(color), index(index)]]`): Metal
    /// refuses the specialization when it makes the function.
    DuplicateColorOutput {
        /// The color attachment both write.
        color: u32,
        /// The blend index both write.
        index: u32,
    },
    /// Entry parameter `param` remains under the function's function-constant values in an
    /// argument table (buffer, threadgroup memory, texture, or sampler) at slots `index ..
    /// index + count` that overlap those of an earlier parameter that remains: Metal refuses the
    /// specialization when it makes the function ("argument has invalid location (<index,count>)").
    /// MSL refuses such a pair outright, so only constants that set an argument's slot make one.
    OverlappingArgument {
        /// The later parameter, by its index in the function.
        param: u32,
        /// Its first slot.
        index: u32,
        /// Its slot count.
        count: u32,
    },
}

/// Why a linked function cannot resolve a visible-function reference.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinkProblem {
    /// Two different linked functions have this name.
    Ambiguous,
    /// The function is not a visible function of its module (`!air.visible`).
    NotVisible,
    /// The linked function's module has another data layout than the module that references it.
    DataLayout,
    /// The linked function was made unspecialized (`newFunctionWithName:`), and what it reaches
    /// reads function constant `index` of its module, which then has no value: Metal fails the
    /// pipeline's creation ("cannot lower module with unresolved function constants"), even for a
    /// read only `is_function_constant_defined` guards. A specialized function
    /// (`newFunctionWithName:constantValues:` or `newFunctionWithDescriptor:`) reads such a
    /// constant as undefined instead, and links (`linked_function_specialized_name.m`, an M3 Max
    /// under macOS 27.0.1).
    UnresolvedConstant {
        /// The constant's `[[function_constant(index)]]` index in the linked function's module.
        index: u32,
    },
}

/// A deterministic structural or accounting cap. Values live in `budget`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Limit {
    /// Instructions after inlining.
    InlinedInstructions,
    /// Structurizer output blocks, `4(n+e)+1024`.
    OutputBlocks,
    /// Irreducible nesting depth.
    IrreducibleDepth,
    /// Emitted SPIR-V words.
    SpirvWords,
    /// Deterministic work units of one attempt.
    WorkUnits,
    /// Ledger bytes of one attempt.
    LedgerBytes,
    /// Types in the bitcode type table.
    TypeCount,
    /// Metadata nodes.
    MetadataNodes,
    /// Bitstream block nesting.
    BitstreamNesting,
    /// Instructions of the decoded module.
    InstructionCount,
    /// Nesting depth of `air.struct_type_info` layouts and the argument-buffer members inside
    /// them.
    LayoutNesting,
    /// Nesting depth of structured constructs the structurizer emits (P8 recurses once per
    /// level).
    ConstructNesting,
    /// Bytes of a function's private arena, whose pointers are `u32` byte offsets.
    PrivateArenaBytes,
    /// Bytes of a kernel's call stack: its `maxCallStackDepth` times the frame of its recursion
    /// through visible functions, as Metal reserves it, passes the stack a thread has on Metal,
    /// where pipeline creation fails with "Compute pipeline exceeds available stack space".
    CallStackBytes,
}

/// Wall-clock budget outcomes. Transient.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BudgetExceeded {
    /// The attempt's deadline passed.
    Time,
}

/// An internal invariant failure. Always a bug, but for a host allocation that failed after the
/// ledger admitted it ([`InternalKind::AllocationFailed`]).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InternalError {
    /// Which invariant failed.
    pub kind: InternalKind,
    /// A human-readable description, for diagnostics.
    pub detail: String,
}

impl InternalError {
    /// An internal error of `kind` with a human-readable detail.
    pub fn new(kind: InternalKind, detail: impl Into<String>) -> InternalError {
        InternalError {
            kind,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for InternalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.detail)
    }
}

/// The error for a state the crate's own code rules out, `detail` naming it.
pub(crate) fn invariant(detail: impl Into<String>) -> Error {
    Error::Internal(InternalError::new(InternalKind::Invariant, detail))
}

/// Which internal invariant failed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InternalKind {
    /// The typed builder rejected an instruction (`BuildError`).
    Build,
    /// The finalize verifier rejected the module.
    Verify,
    /// The module requires more than the profile provides.
    RequirementsExceedProfile,
    /// A panic was caught at a public entry point.
    Panic,
    /// The host allocator failed after the ledger admitted the reservation. Transient: it
    /// depends on the host's memory, not on the input.
    AllocationFailed,
    /// Another invariant, named in the detail.
    Invariant,
}

#[cfg(test)]
mod tests {
    use super::{Attachment, DiagName, Location};

    /// A location tied to an attachment keeps its place and names the attachment after it; the
    /// render pipeline's descriptor is a place of its own.
    #[test]
    fn a_location_names_the_attachment_it_is_tied_to() {
        let entry = Location::metadata(Some(DiagName::new("frag")), None, None);
        assert_eq!(entry.attachment(), None);
        let tied = entry.clone().with_attachment(Attachment::Color(3));
        assert_eq!(tied.attachment(), Some(Attachment::Color(3)));
        assert_eq!(tied.in_metadata(), entry.in_metadata());
        assert_ne!(tied, entry);
        assert_eq!(tied.to_string(), format!("{entry}, color attachment 3"));
        assert_eq!(format!("{tied:?}"), format!("{entry:?} at Color(3)"));
        let pipeline = Location::render_pipeline().with_attachment(Attachment::Depth);
        assert!(pipeline.is_render_pipeline() && !tied.is_render_pipeline());
        assert_eq!(pipeline.to_string(), "render pipeline, depth attachment");
        let stencil = Location::render_pipeline().with_attachment(Attachment::Stencil);
        assert_eq!(stencil.to_string(), "render pipeline, stencil attachment");
    }
}
