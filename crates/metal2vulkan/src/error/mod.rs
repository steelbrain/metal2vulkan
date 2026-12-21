//! Errors: every way compiling can fail, as typed values to match on.
//!
//! Compiling returns [`Error`]: `Device::from_queries`, `Library::parse`, every `Device::compile_*`
//! call, `Device::render_pipeline_key`, and the [`metal`](crate::metal) mappings. Decoding cached
//! bytes returns
//! [`ArtifactError`](crate::cache::ArtifactError), which is always a cache miss. Match variants,
//! not messages: `Display` is for logs.
//!
//! What each [`Error`] asks of the caller:
//!
//! - [`Error::Unsupported`]: a typed refusal ([`Unsupported`]) of valid Metal. Its [`Feature`]
//!   names the Metal construct, and its [`Needs`] says what would change the answer:
//!   [`Needs::AnyOf`] lists alternative sets of device [`Capability`]s (a device that enables
//!   every capability of one set compiles it), [`Needs::NotImplemented`] is a gap of this
//!   translator version on every device, and [`Needs::NotRepresentable`] has no Vulkan 1.2+
//!   mechanism. The translator does not return different output in place of a refusal; where an
//!   output accepts a documented difference from Metal, its stage lists it as a
//!   [`PrecisionNote`](crate::pipeline::PrecisionNote).
//! - [`Error::NeedsInput`]: the compile needs a pipeline input the call did not supply
//!   ([`RuntimeInput`]): a function-constant value, a storage texture's format, a linked
//!   function, a vertex or stage-input descriptor entry. Supply it and compile again.
//! - [`Error::InvalidInput`] (malformed or ABI-inconsistent AIR: [`InputError`]),
//!   [`Error::InvalidDescriptor`] (an inconsistent descriptor or request: [`DescriptorError`]),
//!   and [`Error::LimitExceeded`] (a deterministic cap: [`Limit`]): the request cannot succeed as
//!   made.
//! - [`Error::Budget`] and [`Error::Cancelled`]: the attempt passed its
//!   [`Budget`](crate::Budget)'s deadline, or its [`CancelToken`](crate::CancelToken) was
//!   cancelled. Transient: retry later.
//! - [`Error::Internal`]: a translator bug ([`InternalError`]). A panic inside a compile entry
//!   point is caught and returned as one.
//!
//! **Caching failures.** [`Error::retry`] says whether the same request can succeed later.
//!
//! Every enum here is `#[non_exhaustive]`, and so are [`Unsupported`], [`InputError`], and
//! [`InternalError`]: new refusals and variants arrive additively, so match with a wildcard arm.

// Every variant is enumerated here up front; a variant discovered later is a one-line append.
// Validation outcome classes are a `From<&Error>` in `validation/`, never a second vocabulary.

use std::fmt;

pub use crate::air::error::{Attachment, DiagName, InputError, InputErrorKind, Location};
// The detail vocabulary of `InputErrorKind`.
pub use crate::air::error::{
    AbiError, BitcodeError, BitstreamError, CanonError, ContainerError, ErrorClass, IntrinsicError,
    VerifyError,
};
// The vocabulary the front end and the translator share: the caps, the deadline, internal
// invariants, and why a linked function cannot resolve a reference.
pub use crate::air::error::{BudgetExceeded, InternalError, InternalKind, Limit, LinkProblem};
// The constants-block records a refusal names (`Feature::Constant`).
pub use crate::air::error::ConstantRecord;
// How a refused generic pointer holds a space only the run knows (`Feature::GenericPointer`).
pub use crate::air::error::GenericPointer;
use crate::air::error::{MissingInput, RequestError};
use crate::device::requirements::{
    ApiVersion, FormatUsage, VkExtension, VkFeature, VkLimit, VkProperty,
};
use crate::metal::PixelFormat;
use crate::pipeline::sym::{SlotRef, SpecKey, Stage};
use crate::vk;

/// Why a translation or compile did not produce output.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Valid Metal that is not representable on this device, or not implemented yet.
    Unsupported(Unsupported),
    /// A pipeline input the caller did not supply.
    NeedsInput(RuntimeInput),
    /// Malformed or ABI-inconsistent input, or input that fails IR verification.
    InvalidInput(InputError),
    /// The caller's descriptor or request is inconsistent.
    InvalidDescriptor(DescriptorError),
    /// A deterministic cap was exceeded (structural caps, work units, ledger bytes). Permanent for
    /// the input.
    LimitExceeded(Limit),
    /// The wall-clock deadline passed. Transient: never cached or recorded as an observation.
    Budget(BudgetExceeded),
    /// The caller cancelled the attempt. Transient.
    Cancelled,
    /// An internal invariant failed: builder error, verifier failure, or a caught panic.
    Internal(InternalError),
}

/// Whether retrying the same request can succeed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Retry {
    /// The outcome is deterministic for this request.
    Never,
    /// The outcome depended on host load or the caller (deadline, cancellation).
    Later,
}

impl Error {
    /// A refusal ([`Error::Unsupported`]) naming the pixel format of the render pipeline
    /// attachment it is tied to ([`Unsupported::naming_attachment_format`]); any other error as
    /// it is.
    pub(crate) fn naming_attachment_format(
        self,
        format: impl Fn(Attachment) -> Option<PixelFormat>,
    ) -> Error {
        match self {
            Error::Unsupported(u) => Error::Unsupported(u.naming_attachment_format(format)),
            other => other,
        }
    }

    /// A refusal ([`Error::Unsupported`]) tied to render pipeline attachment `attachment`
    /// ([`Unsupported::at_attachment`]); any other error as it is.
    pub(crate) fn at_attachment(self, attachment: Attachment) -> Error {
        match self {
            Error::Unsupported(u) => Error::Unsupported(u.at_attachment(attachment)),
            other => other,
        }
    }

    /// Whether retrying the same request can succeed: `Cancelled`, `Budget{Time}`, and
    /// `Internal{AllocationFailed}` are `Later`. The last is the host allocator failing a
    /// reservation the byte ledger admitted, which depends on the host's memory, not on the input.
    pub fn retry(&self) -> Retry {
        match self {
            Error::Cancelled | Error::Budget(_) => Retry::Later,
            Error::Internal(internal) if internal.kind == InternalKind::AllocationFailed => {
                Retry::Later
            }
            Error::Unsupported(_)
            | Error::NeedsInput(_)
            | Error::InvalidInput(_)
            | Error::InvalidDescriptor(_)
            | Error::LimitExceeded(_)
            | Error::Internal(_) => Retry::Never,
        }
    }

    /// Where the belief that the input must be refused comes from: a refusal's
    /// ([`Needs::basis`]), except a [`Feature::UnmatchedVarying`] that no device could make
    /// translatable ([`Needs::NotRepresentable`]), which is Metal's own link error
    /// ([`RefusalBasis::MetalMeasured`], [`VaryingCause`]); [`RefusalBasis::Ours`] for a cap, the
    /// deadline or a translator bug ([`Error::LimitExceeded`], [`Error::Budget`],
    /// [`Error::Internal`]); and `None` where no valid input is refused: malformed input, an
    /// inconsistent descriptor, an input the call did not supply, or the caller's cancellation.
    pub fn basis(&self) -> Option<RefusalBasis> {
        match self {
            Error::Unsupported(refusal)
                if refusal.feature == Feature::UnmatchedVarying
                    && refusal.needs == Needs::NotRepresentable =>
            {
                Some(RefusalBasis::MetalMeasured)
            }
            Error::Unsupported(refusal) => Some(refusal.needs.basis()),
            Error::LimitExceeded(_) | Error::Budget(_) | Error::Internal(_) => {
                Some(RefusalBasis::Ours)
            }
            Error::NeedsInput(_)
            | Error::InvalidInput(_)
            | Error::InvalidDescriptor(_)
            | Error::Cancelled => None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported(u) => write!(f, "unsupported: {u}"),
            Error::NeedsInput(i) => write!(f, "needs pipeline input: {i:?}"),
            Error::InvalidInput(e) => write!(f, "invalid input: {e}"),
            Error::InvalidDescriptor(e) => write!(f, "invalid descriptor: {e:?}"),
            Error::LimitExceeded(l) => write!(f, "limit exceeded: {l:?}"),
            Error::Budget(b) => write!(f, "budget exceeded: {b:?}"),
            Error::Cancelled => f.write_str("cancelled"),
            Error::Internal(e) => write!(f, "internal error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<InputError> for Error {
    /// The mapping of input error kinds to outcome classes, which the front end's own `Error`
    /// makes.
    fn from(e: InputError) -> Error {
        Error::from(crate::air::error::Error::from(e))
    }
}

impl From<crate::air::error::Error> for Error {
    /// The front end's outcome, one variant to one variant: its refusals are
    /// [`Needs::NotImplemented`], and an inconsistent request is an inconsistent descriptor.
    fn from(e: crate::air::error::Error) -> Error {
        use crate::air::error::Error as Air;
        match e {
            Air::Unsupported(u) => Error::Unsupported(u.into()),
            Air::NeedsInput(i) => Error::NeedsInput(i.into()),
            Air::InvalidInput(e) => Error::InvalidInput(e),
            Air::InvalidRequest(r) => Error::InvalidDescriptor(r.into()),
            Air::LimitExceeded(l) => Error::LimitExceeded(l),
            Air::Budget(b) => Error::Budget(b),
            Air::Cancelled => Error::Cancelled,
            Air::Internal(e) => Error::Internal(e),
        }
    }
}

impl From<crate::air::error::Unsupported> for Unsupported {
    /// The front end's refusal, not implemented. Its `Tessellation` is one structure, a
    /// control-point input used other than through its function or that function called on
    /// another pointer, and its `Imageblocks` one, a multisample imageblock's operation, so each
    /// names that cause; the front end's other refusals name none.
    fn from(u: crate::air::error::Unsupported) -> Unsupported {
        let crate::air::error::Unsupported {
            feature,
            location,
            symbol,
        } = u;
        let cause = match feature {
            crate::air::error::Feature::Tessellation => {
                Some(Cause::Tessellation(TessellationCause::ControlPointInput))
            }
            crate::air::error::Feature::Imageblocks => {
                Some(Cause::Imageblocks(ImageblockCause::MultisampleOperation))
            }
            _ => None,
        };
        Unsupported {
            feature: feature.into(),
            needs: Needs::NotImplemented,
            location,
            symbol,
            cause,
            attachment_format: None,
        }
    }
}

impl From<crate::air::error::Unsupported> for Error {
    fn from(u: crate::air::error::Unsupported) -> Error {
        Error::Unsupported(u.into())
    }
}

impl From<crate::air::error::Feature> for Feature {
    /// Each front-end feature is the translator's feature of the same name.
    fn from(f: crate::air::error::Feature) -> Feature {
        use crate::air::error::Feature as Air;
        match f {
            Air::LibraryKind(kind) => Feature::LibraryKind(kind),
            Air::Stage(tag) => Feature::Stage(tag),
            Air::AddressSpace(space) => Feature::AddressSpace(space),
            Air::ModuleRecord { code } => Feature::ModuleRecord { code },
            Air::Instruction { code } => Feature::Instruction { code },
            Air::Type { code } => Feature::Type { code },
            Air::CallingConvention(cc) => Feature::CallingConvention(cc),
            Air::UnknownIntrinsic => Feature::UnknownIntrinsic,
            Air::StaticInitializer => Feature::StaticInitializer,
            Air::Recursion => Feature::Recursion,
            Air::DynamicCall => Feature::DynamicCall,
            Air::InlineAsm => Feature::InlineAsm,
            Air::Linking => Feature::Linking,
            Air::Constant { record } => Feature::Constant { record },
            Air::Attribute { kind } => Feature::Attribute { kind },
            Air::BitcodeRecord { block, code } => Feature::BitcodeRecord { block, code },
            Air::SyncScope => Feature::SyncScope,
            Air::DirectCall => Feature::DirectCall,
            Air::FunctionConstantArgument => Feature::FunctionConstantArgument,
            Air::IntersectionFunctionTable => Feature::IntersectionFunctionTable,
            Air::Tessellation => Feature::Tessellation,
            Air::RayTracing => Feature::RayTracing,
            Air::Tensors => Feature::Tensors,
            Air::GpuEncodedIndirectCommands => Feature::GpuEncodedIndirectCommands,
            Air::Imageblocks => Feature::Imageblocks,
            Air::ProgramScopeResource => Feature::ProgramScopeResource,
            Air::ProgramScopeSharedSlot => Feature::ProgramScopeSharedSlot,
            Air::ProgramScopeLinked => Feature::ProgramScopeLinked,
            Air::ProgramScopeRead => Feature::ProgramScopeRead,
            Air::GenericPointer(how) => Feature::GenericPointer(how),
        }
    }
}

impl From<MissingInput> for RuntimeInput {
    fn from(i: MissingInput) -> RuntimeInput {
        match i {
            MissingInput::LinkedFunction { symbol } => RuntimeInput::LinkedFunction { symbol },
            MissingInput::DynamicSymbol { symbol } => RuntimeInput::DynamicSymbol { symbol },
            MissingInput::DynamicLibrary { install_name } => {
                RuntimeInput::DynamicLibrary { install_name }
            }
        }
    }
}

impl From<RequestError> for DescriptorError {
    fn from(r: RequestError) -> DescriptorError {
        match r {
            RequestError::EntryNotFound {
                requested,
                available,
            } => DescriptorError::EntryNotFound {
                requested,
                available,
            },
            RequestError::AmbiguousEntry { requested } => {
                DescriptorError::AmbiguousEntry { requested }
            }
            RequestError::FunctionConstantIndex { index } => {
                DescriptorError::FunctionConstantIndex { index }
            }
            RequestError::FunctionConstantType { index } => {
                DescriptorError::FunctionConstantType { index }
            }
            RequestError::DuplicateFunctionConstant { index } => {
                DescriptorError::DuplicateFunctionConstant { index }
            }
            RequestError::UnknownEnumValue { ty, value } => {
                DescriptorError::UnknownEnumValue { ty, value }
            }
            RequestError::LinkedFunction { name, problem } => {
                DescriptorError::LinkedFunction { name, problem }
            }
            RequestError::DuplicateColorOutput { color, index } => {
                DescriptorError::DuplicateColorOutput { color, index }
            }
            RequestError::OverlappingArgument {
                param,
                index,
                count,
            } => DescriptorError::OverlappingArgument {
                param,
                index,
                count,
            },
        }
    }
}

impl From<Unsupported> for Error {
    fn from(u: Unsupported) -> Error {
        Error::Unsupported(u)
    }
}

/// A typed refusal: which Metal-level feature, and what would make it translatable.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported {
    pub feature: Feature,
    pub needs: Needs,
    pub location: Option<Location>,
    /// The symbol the refused construct names, for diagnostics only: an unknown intrinsic, the
    /// callee of a call that needs linking, the pixel format a refused texture, view or copy
    /// holds. Opaque like every [`DiagName`].
    pub symbol: Option<DiagName>,
    /// Which of its causes refused, where the feature covers more than one: the structure the
    /// translator met, named by its shape, type or address space, never by the input's names.
    /// `None` for a feature of one cause.
    pub cause: Option<Cause>,
    /// The pixel format of the render pipeline attachment the refusal is tied to (its location's
    /// attachment), for diagnostics only: a render or mesh pipeline's compile names it as it
    /// returns the refusal. It stays out of the text, which the conformance ledger's rows record.
    /// `None` for a refusal tied to no attachment, or to one of no format.
    pub attachment_format: Option<PixelFormat>,
}

impl Unsupported {
    /// Not implemented by this translator version on any device.
    pub fn not_implemented(feature: Feature) -> Unsupported {
        Unsupported {
            feature,
            needs: Needs::NotImplemented,
            location: None,
            symbol: None,
            cause: None,
            attachment_format: None,
        }
    }

    /// No Vulkan 1.2+ mechanism exists for these semantics.
    pub fn not_representable(feature: Feature) -> Unsupported {
        Unsupported {
            feature,
            needs: Needs::NotRepresentable,
            location: None,
            symbol: None,
            cause: None,
            attachment_format: None,
        }
    }

    /// Translatable if the device had every capability of any one alternative.
    pub fn needs_any_of(feature: Feature, alternatives: Vec<Vec<Capability>>) -> Unsupported {
        Unsupported {
            feature,
            needs: Needs::AnyOf(alternatives),
            location: None,
            symbol: None,
            cause: None,
            attachment_format: None,
        }
    }

    /// Translatable if the device had this one capability.
    pub fn needs(feature: Feature, capability: Capability) -> Unsupported {
        Unsupported::needs_any_of(feature, vec![vec![capability]])
    }

    /// Attach the input location.
    pub fn at(mut self, location: Location) -> Unsupported {
        self.location = Some(location);
        self
    }

    /// Tie the refusal to render pipeline attachment `attachment`, whose state it refuses: its
    /// location gains the attachment, the render pipeline's descriptor where it has none yet. A
    /// refusal already tied to an attachment keeps it.
    pub(crate) fn at_attachment(self, attachment: Attachment) -> Unsupported {
        let location = match &self.location {
            Some(at) if at.attachment().is_some() => return self,
            Some(at) => at.clone(),
            None => Location::render_pipeline(),
        };
        self.at(location.with_attachment(attachment))
    }

    /// Whether the refusal is placed in the input: not where it has no location, nor where its
    /// location is only the render pipeline's descriptor ([`Location::render_pipeline`]), which a
    /// stage compiled under the pipeline places at its own function or metadata
    /// ([`Unsupported::placed_at`]).
    pub(crate) fn is_placed(&self) -> bool {
        self.location
            .as_ref()
            .is_some_and(|at| !at.is_render_pipeline())
    }

    /// Place the refusal at `at`, keeping the render pipeline attachment it is tied to.
    pub(crate) fn placed_at(self, at: Location) -> Unsupported {
        let at = match self.location.as_ref().and_then(Location::attachment) {
            Some(attachment) => at.with_attachment(attachment),
            None => at,
        };
        self.at(at)
    }

    /// Name the pixel format of the render pipeline attachment the refusal is tied to, as
    /// `format` answers for that attachment (diagnostics only). A refusal tied to no attachment,
    /// or already naming its format, keeps what it has.
    pub(crate) fn naming_attachment_format(
        mut self,
        format: impl Fn(Attachment) -> Option<PixelFormat>,
    ) -> Unsupported {
        if self.attachment_format.is_none() {
            let attachment = self.location.as_ref().and_then(Location::attachment);
            self.attachment_format = attachment.and_then(format);
        }
        self
    }

    /// Name the symbol the refused construct names (diagnostics only).
    pub fn naming(mut self, symbol: DiagName) -> Unsupported {
        self.symbol = Some(symbol);
        self
    }

    /// The access family's refusal of the structure `cause` names
    /// (`Feature::Lowering(LowerFamily::Access)`, not implemented).
    pub(crate) fn access(cause: AccessCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::Access(cause)),
            ..Unsupported::not_implemented(Feature::Lowering(LowerFamily::Access))
        }
    }

    /// The arith family's refusal of the structure `cause` names
    /// (`Feature::Lowering(LowerFamily::Arith)`, not implemented).
    pub(crate) fn arith(cause: ArithCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::Arith(cause)),
            ..Unsupported::not_implemented(Feature::Lowering(LowerFamily::Arith))
        }
    }

    /// Tessellation's refusal of the structure `cause` names (`Feature::Tessellation`, not
    /// implemented).
    pub(crate) fn tessellation(cause: TessellationCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::Tessellation(cause)),
            ..Unsupported::not_implemented(Feature::Tessellation)
        }
    }

    /// The imageblocks' refusal of the structure `cause` names (`Feature::Imageblocks`, not
    /// implemented).
    pub(crate) fn imageblocks(cause: ImageblockCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::Imageblocks(cause)),
            ..Unsupported::not_implemented(Feature::Imageblocks)
        }
    }

    /// The argument-buffer handle refusal of the structure `cause` names
    /// (`Feature::ArgumentBufferTextures`, not implemented).
    pub(crate) fn argument_buffer(cause: ArgumentBufferCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::ArgumentBuffer(cause)),
            ..Unsupported::not_implemented(Feature::ArgumentBufferTextures)
        }
    }

    /// The identity domains' refusal of a function holding the form `cause` names
    /// (`Feature::IdentityDomains`, not implemented).
    pub(crate) fn identity(cause: IdentityCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::Identity(cause)),
            ..Unsupported::not_implemented(Feature::IdentityDomains)
        }
    }

    /// The partial-threadgroups variant's refusal of the structure `cause` names
    /// (`Feature::PartialThreadgroups`, not implemented).
    pub(crate) fn partial_threadgroups(cause: PartialThreadgroupsCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::PartialThreadgroups(cause)),
            ..Unsupported::not_implemented(Feature::PartialThreadgroups)
        }
    }

    /// The stage interface's refusal of the structure `cause` names
    /// (`Feature::Lowering(LowerFamily::StageIo)`, not implemented).
    pub(crate) fn stage_io(cause: StageIoCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::StageIo(cause)),
            ..Unsupported::not_implemented(Feature::Lowering(LowerFamily::StageIo))
        }
    }

    /// The refusal of the use `cause` names of an extended-range colour attachment
    /// (`Feature::Format`, not implemented); the caller names the attachment.
    pub(crate) fn format_use(cause: FormatCause) -> Unsupported {
        Unsupported {
            cause: Some(Cause::Format(cause)),
            ..Unsupported::not_implemented(Feature::Format)
        }
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.feature)?;
        if let Some(symbol) = &self.symbol {
            write!(f, " ({symbol})")?;
        }
        if let Some(cause) = &self.cause {
            write!(f, ": {cause}")?;
        }
        write!(f, "; needs {:?}", self.needs)?;
        if let Some(at) = &self.location {
            write!(f, " at {at}")?;
        }
        Ok(())
    }
}

/// What would make a refused input translatable.
///
/// A single device feature or extension (`Needs::Feature(..)`, `Needs::Extension(..)` in prose) is
/// `AnyOf` with one one-capability alternative; see [`Unsupported::needs`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Needs {
    /// Enabling every capability of any one alternative would make it translatable.
    AnyOf(Vec<Vec<Capability>>),
    /// Not implemented by this translator version on any device.
    NotImplemented,
    /// No Vulkan 1.2+ mechanism exists for these semantics.
    NotRepresentable,
}

impl Needs {
    /// Where the belief that the input must be refused comes from: the device's lack
    /// ([`Needs::AnyOf`]) or every Vulkan device's ([`Needs::NotRepresentable`]), or this
    /// translator's gap ([`Needs::NotImplemented`]).
    pub fn basis(&self) -> RefusalBasis {
        match self {
            Needs::AnyOf(_) | Needs::NotRepresentable => RefusalBasis::Device,
            Needs::NotImplemented => RefusalBasis::Ours,
        }
    }
}

/// Where the belief that an input or a call must be refused comes from ([`Error::basis`]), by
/// which a census of the refusals programs meet tells Metal's own refusals from a device's lack
/// and this project's gaps. `docs/REFUSALS.md` lists each refusal's.
///
/// Metal has no counterpart: Metal's `NSError` carries no basis.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefusalBasis {
    /// Metal itself refuses it, and Apple's own words say so: a quoted assertion, `NSError` or
    /// validation message, a header, or Apple's documentation.
    MetalDocumented,
    /// Metal itself refuses the input, and a run of ours on a named device or release says so.
    /// Metal's API validation stopping the call counts: documented Metal then defines no answer
    /// to it, whatever plain Metal does without the validation.
    MetalMeasured,
    /// The translator's or the runtime's own gap, cap or deadline, or the misuse of a runtime
    /// extension Metal has no counterpart for.
    Ours,
    /// The mechanism is absent: from this Vulkan device, from its driver, or from every Vulkan
    /// device.
    Device,
}

/// One device capability a refusal can name.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Capability {
    Feature(VkFeature),
    Extension(VkExtension),
    Property(VkProperty),
    Limit {
        limit: VkLimit,
        required: u64,
        available: u64,
    },
    Format {
        format: vk::Format,
        usage: FormatUsage,
    },
    ApiVersion(ApiVersion),
}

/// A Metal-level feature (or input construct) that was refused.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Feature {
    // ---- Input constructs outside the typed model ----
    /// A metallib of a kind the container does not read: its header's `file_type` is none of 0 (an
    /// executable library), 1 (a Core Image kernel library) and 2 (a dynamic library).
    LibraryKind(u8),
    /// A function stage the model does not cover.
    Stage(u8),
    /// An LLVM address space the typed model does not define (it defines AIR's `thread` 0
    /// through `threadgroup_imageblock` 4, `object_data` 6, the mesh output handle's 7 and MSL
    /// 4.1's generic 8). The 5 of Apple's AGX ray-tracing and tessellation library modules has no
    /// established meaning and stays refused; a pointer in 6 or 7 outside an object or mesh
    /// function's payload or mesh handle is refused as this feature too, at analysis.
    AddressSpace(u32),
    /// A module-level record outside the accepted subset (alias, ifunc, comdat, …).
    ModuleRecord {
        code: u32,
    },
    /// An instruction record outside the closed instruction set.
    Instruction {
        code: u32,
    },
    /// A type outside the typed model.
    Type {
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
    /// static arena, or the input beside `flat_grid` or `folded_groups`. The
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
    /// ([`Needs::NotImplemented`]): its fragment layout, which only such a GPU can show, is not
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
    /// A pixel or vertex format not supported for the required use; a read of an extended-range
    /// colour attachment and alpha to coverage over one name their cause (`FormatCause`).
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
    /// Sampler border colors Vulkan cannot express.
    SamplerBorderColor,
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
    /// Framebuffer fetch in a shape not implemented (a write the function would compute over its
    /// own read of the attachment), or that needs a feature the device lacks (sample-rate shading
    /// for a multisampled pass's read).
    FramebufferFetch,
    /// `[[primitive_id]]` in a fragment function: behind a mesh function on a device without
    /// geometry or tessellation shaders, whose fragment stage reads it from a varying no mesh
    /// function writes; and, of a pipeline whose vertex function writes that varying, the
    /// indexed draws its de-indexed form (`VariantKey::primitive_id_indices`) does not run: a
    /// strip, an indirect draw, indices past their buffer, and a vertex function that writes
    /// memory (`NotImplemented`).
    PrimitiveId,
    /// One of Metal's private primitive types (a line loop, a triangle fan, quads, a quad strip)
    /// drawn in the pulled list form (`VariantKey::private_list`), whose vertex function reads the
    /// consumer's list at its device address: on a device without device addresses.
    PrivatePrimitives,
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
    /// flow, in a form not lowered, on any device: at a run-time offset, in a function that loops
    /// over its covered samples, or at a run-time sample index of an interpolant that is not a
    /// whole variable. A device's `InterpolateAtSample` and `InterpolateAtOffset` may read the
    /// quad's other invocations, and RADV's read values that are not the input's there, measured
    /// on the Radeon RX 7900 XTX (RADV NAVI31, Mesa 26.2.6; jobs m3-max-91029 and m3-max-91032):
    /// in full quads of an 8x8 target, a read in a branch the odd columns take or in a loop whose
    /// trip count differs by column (`four_branch` read `[0.0, 0.469, 0.0]` where
    /// `[0.4375, 0.469, 0.094]` is the colour), and in a 1x1 target, whose quad holds three
    /// helpers, a read in a loop over `[[sample_mask]]` or a branch the helpers skip (values to
    /// `1e34`). So such a read is made in the function's first block, where every invocation of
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
    /// (`NotRepresentable`, whose [`Error::basis`] is `MetalMeasured`, for the shapes measured in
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
    /// names how the input differs ([`VaryingCause`]).
    UnmatchedVarying,
    /// A vertex buffer layout stepped per instance at a rate above 1, on a profile that fetches
    /// every attribute in fixed function (the identity domains, where the pulled fetch is not
    /// taken): fixed-function input divides the instance index only with
    /// `vertexAttributeInstanceRateDivisor`, a rate within `maxVertexAttribDivisor`, and
    /// `supportsNonZeroFirstInstance`, as a Metal draw may carry a base instance. The refusal
    /// names the feature, else the limit, the profile lacks.
    VertexStepRate,
    /// A vertex attribute whose layout fixed-function input cannot fetch, on a profile that fetches
    /// every attribute in fixed function (the identity domains, where the pulled fetch is not
    /// taken): an offset or static stride that is not a multiple of the format's component size
    /// (Metal takes any byte multiple), an offset or stride past `maxVertexInputAttributeOffset` or
    /// `maxVertexInputBindingStride`, more attributes or layouts than `maxVertexInputAttributes` or
    /// `maxVertexInputBindings`, or an attribute that ends past its layout's static stride where
    /// the strides are dynamic state.
    VertexInputLayout,

    // ---- the refused families, not implemented yet ----
    /// Tessellation: a post-tessellation vertex function and its pipeline's patch draws, through
    /// the device's tessellation stages (`tessellationShader`).
    Tessellation,
    MeshShading,
    TileShading,
    /// An imageblock outside the forms implemented, its cause named (`ImageblockCause`): a
    /// multisample imageblock's operation, a fragment function's imageblock view, or an explicit
    /// imageblock's stage, parameters, layout, data operands, memory or slice write of a shape not
    /// modelled. Tile functions run on single-sample passes.
    Imageblocks,
    RayTracing,
    Tensors,
    RasterizationRateMap,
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
    /// they do not lower yet ([`Needs::NotImplemented`], the form named by [`IdentityCause`]).
    IdentityDomains,
    /// A constants-block record LLVM defines that the typed model has no form for (a block
    /// address, a `select` and the other constant expressions of [`ConstantRecord`]), by LLVM's
    /// name for it.
    Constant {
        record: ConstantRecord,
    },
    /// An LLVM attribute kind that changes the calling ABI and that AIR does not use
    /// (`inalloca`, `preallocated`, `byref`, `nest`, the `swift*` kinds).
    Attribute {
        kind: u32,
    },
    /// A bitcode record LLVM defines in `block` that the typed model does not cover and that has
    /// no more specific variant (legacy spellings predating module version 2, such as the old
    /// metadata node and string records and pre-group attribute entries).
    BitcodeRecord {
        block: u32,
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
    /// An instruction, intrinsic, or interface element of a lowering family whose lowering has
    /// not landed yet (each family narrows its refusals as it lands).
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
    /// A ray intersection through intersection functions: an `intersect` call with a non-null
    /// intersection function table or an intersection function buffer, whose candidates Metal
    /// hands to the table's functions.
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
    /// The render encoder's depth bias clamp, nonzero with a nonzero bias, on a device without
    /// `depthBiasClamp`.
    DepthBiasClamp,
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
    /// device ([`Needs::NotImplemented`]).
    IndirectRenderState,
    /// A fragment function's read of a Metal 3.1 program-scope built-in variable that Metal does
    /// not lower there: a global `thread_index_in_quadgroup` (`air.get_thread_index_in_quadgroup`),
    /// which Apple's compiler takes in a fragment function but whose render pipeline the M4 and
    /// the M3 Max refuse, while they run the same built-in as the fragment's parameter. The
    /// translation refuses it on every device ([`Needs::NotImplemented`]).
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
    /// Lines at a width other than 1 (Apple's `setLineWidth:`), drawn by the device's own wide
    /// lines (`wideLines`) or as bands of triangles through synthesized tessellation stages
    /// (`tessellationShader`, `pipeline::link::band`).
    WideLines,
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
/// refusal of an operation it does not lower yet.
#[non_exhaustive]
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
    /// met ([`StageIoCause`]).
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

/// Which of its causes a refusal of a feature of several causes met ([`Unsupported::cause`]): the
/// structure the translator met, so a log line names the cause without the input.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cause {
    /// The access family's refusal (`Feature::Lowering(LowerFamily::Access)`).
    Access(AccessCause),
    /// The arith family's refusal (`Feature::Lowering(LowerFamily::Arith)`): of an aggregate that
    /// holds a pointer, or of a value past the family's bounds on an aggregate.
    Arith(ArithCause),
    /// Tessellation's refusal (`Feature::Tessellation`, [`Needs::NotImplemented`]).
    Tessellation(TessellationCause),
    /// The imageblocks' refusal (`Feature::Imageblocks`, [`Needs::NotImplemented`]).
    Imageblocks(ImageblockCause),
    /// The identity domains' refusal of a form they do not lower (`Feature::IdentityDomains`,
    /// [`Needs::NotImplemented`]).
    Identity(IdentityCause),
    /// A kernel's partial-threadgroups variant's refusal (`Feature::PartialThreadgroups`).
    PartialThreadgroups(PartialThreadgroupsCause),
    /// A colour attachment's format refused for a use the format alone does not name
    /// (`Feature::Format`, [`Needs::NotImplemented`], at the attachment).
    Format(FormatCause),
    /// The stage interface's refusal (`Feature::Lowering(LowerFamily::StageIo)`,
    /// [`Needs::NotImplemented`]).
    StageIo(StageIoCause),
    /// A fragment input its pipeline's vertex or mesh function does not write at its key and type
    /// (`Feature::UnmatchedVarying`; each cause says which [`Needs`] it comes with).
    UnmatchedVarying(VaryingCause),
    /// An argument buffer's texture or sampler handle the handle domain does not lower
    /// (`Feature::ArgumentBufferTextures`; each cause says which [`Needs`] it comes with).
    ArgumentBuffer(ArgumentBufferCause),
}

impl fmt::Display for Cause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Cause::Access(cause) => write!(f, "{cause:?}"),
            Cause::Arith(cause) => write!(f, "{cause:?}"),
            Cause::Tessellation(cause) => write!(f, "{cause:?}"),
            Cause::Imageblocks(cause) => write!(f, "{cause:?}"),
            Cause::Identity(cause) => write!(f, "{cause:?}"),
            Cause::PartialThreadgroups(cause) => write!(f, "{cause:?}"),
            Cause::Format(cause) => write!(f, "{cause:?}"),
            Cause::StageIo(cause) => write!(f, "{cause:?}"),
            Cause::UnmatchedVarying(cause) => write!(f, "{cause:?}"),
            Cause::ArgumentBuffer(cause) => write!(f, "{cause:?}"),
        }
    }
}

/// The structure an argument buffer's texture or sampler handle met that the handle domain does
/// not lower (`Feature::ArgumentBufferTextures`): how the handle is merged, defined or used, how the
/// load that reads it finds its member, or a heap class the translator or the device does not
/// declare. Each comes with [`Needs::NotImplemented`] but [`ArgumentBufferCause::HeapFeatures`],
/// which comes with [`Needs::AnyOf`] the capabilities the device lacks. Refusals that meet the same
/// structure name the same cause, wherever the translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArgumentBufferCause {
    /// A texture or sampler value that merges a handle loaded from an argument buffer with a
    /// static one: a bound texture or sampler, an element of a handle array, a constexpr sampler.
    StaticAndHeap,
    /// A bound texture sampled through a sampler loaded from an argument buffer.
    HeapSamplerOnSlotTexture,
    /// The member a handle load reads, or one of the members a merge of members' addresses may
    /// read, holds no handle of the kind its use takes: a sampler member used as a texture or the
    /// reverse, a member that holds no handle, or a texture member and a sampler member.
    MemberKind,
    /// Textures loaded from argument buffers and merged, or members a merge of members' addresses
    /// may read, of two accesses: a sampled one and a written or read-write one; or textures
    /// loaded from one place of a buffer argument that binds no argument buffer whose operations
    /// state both.
    MixedAccess,
    /// A texture loaded from an argument buffer and then made or merged by an instruction the
    /// heap groups do not follow: an integer that is no member's resource ID made a texture, or
    /// a value read out of an aggregate member that a load of an aggregate may supply.
    HandleDefinition,
    /// A handle loaded from an argument buffer by a load the handle domain does not take: an
    /// atomic load.
    MemoryLoadForm,
    /// The offsets a handle load may read name no one member: unknown, negative, outside every
    /// member, across members that are no run of single handles of one kind and access, or a
    /// dynamic index over no array that holds the member; or, in a buffer argument that binds no
    /// argument buffer, an offset that is not a constant (no Metal record covers a handle read at
    /// a run-time offset of such a buffer), negative or no multiple of 8, or more than 16 of them.
    MemberOffset,
    /// The pointer a handle is loaded through is no buffer pointer whose roots are entry
    /// parameters' argument buffers: it has a root of another kind (a pointer loaded from memory
    /// merged with an argument buffer's address), or it is a wide pointer.
    PointerRoots,
    /// The pointer a handle is loaded through points into what an argument-buffer member that is
    /// no nested argument buffer, or a buffer argument that binds no argument buffer, points at (a
    /// pointer loaded from memory); or a handle loaded from a buffer argument that binds no
    /// argument buffer reaches an operation whose declaration states no access (an emitter before
    /// AIR 2.0), so no access of its heap array is known.
    NotArgumentBuffer,
    /// The argument buffer a handle is loaded from has no layout (no `air.struct_type_info`).
    NoLayout,
    /// A nested argument buffer's address the translator does not trace back to its member's
    /// load: displaced by more than one dynamic index or by anything but `getelementptr`s and
    /// casts, read through a merge of argument buffers' members or a run of members, or nested
    /// past the bound the translator follows.
    NestedAddress,
    /// A cube texture loaded from an argument buffer that is read, written or updated atomically
    /// (by face), or held as a storage texture.
    HeapCube,
    /// The device lacks what the heap array of a texture loaded from an argument buffer needs: a
    /// descriptor-indexing feature (a runtime array, partially bound, indexed non-uniformly,
    /// updated after bind) or a storage class's access without a format.
    HeapFeatures,
}

/// The form a function holds that the identity domains do not lower yet
/// (`Feature::IdentityDomains`, [`Needs::NotImplemented`]): the function's stage, how it reaches a
/// resource, or the state of a bound resource it reads beyond the resource's ID. Refusals that meet
/// the same form name the same cause, wherever the translator meets it; the refusal's symbol, where
/// it has one, says more of the form (diagnostics only).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IdentityCause {
    /// Constant data past the module's bound (`memory::blob`) that the function reads through
    /// memory: the module holds no such blob's words.
    ConstantBlob,
    /// A resource reached through a descriptor of its own: a buffer argument not reached through
    /// its device address, or a descriptor beyond a bound kernel's storage views (an
    /// intersection function table, an acceleration structure, an argument table, a tile's
    /// memory).
    Descriptor,
    /// A value of the encoder's that the function reads and the identity push window does not
    /// carry (an acceleration structure's instance count, a replay region's address, and the other
    /// push fields the identity domains do not lower).
    EncoderValue,
    /// An argument buffer's texture or sampler the identity arrays hold no element for: a type or
    /// handle class of none of the set-1 arrays, an extended-range member read as raw texels or
    /// decoded, a texture read through another numeric type than its own, or a handle that reads
    /// its table entry beyond its element.
    HeapResource,
    /// A sample through a sampler the identity sampling does not take: a sampler argument whose
    /// minimum level the function specializes.
    SamplerState,
    /// A storage texture access the device takes only with a declared format, whose bound format
    /// no input names under the identity domains.
    StorageTextureFormat,
    /// A texture argument of a type the identity arrays hold no element of, or state of a bound
    /// texture or sampler beyond its resource ID that the function reads (an extended-range or
    /// sRGB-twin form, a bound format's class, a view's parent's base-level size).
    TextureState,
}

/// The structure the arith family refuses a value for (`Feature::Lowering(LowerFamily::Arith)`,
/// [`Needs::NotImplemented`]): an aggregate past its size bounds, or, for an aggregate that holds
/// a pointer, the instruction that supplies it or a member it has no model for. An aggregate that
/// holds a pointer is never a SPIR-V value: the arith family follows its members through `insertvalue` and
/// `extractvalue` chains, constants and member-wise `phi`s alone (a `phi` of such aggregates is
/// one SPIR-V composite of its members), and refuses the instruction that makes one any other way,
/// or a member read out of one, wherever it meets it first. Refusals that meet the same supplier
/// name the same cause, wherever the translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArithCause {
    /// A struct, array or vector value (an insertion chain's, a `phi`'s, a `select`'s) nested
    /// more than 8 levels deep, or of more than 256 scalar leaves (each vector lane counted as
    /// one): past the bounds of the one composite that holds it. A `phi` of aggregates that hold
    /// a pointer is held so too.
    AggregateSize,
    /// A load of an aggregate that holds a pointer (`load { ptr addrspace(1), float }`), or a
    /// member read out of one.
    PointerAggregateLoad,
    /// An aggregate that holds a pointer that an instruction other than a `select` or a load makes
    /// (a `freeze`, a call's result), or a member read out of one; or a member of one the arith
    /// family has no model for: a pointer constant other than null or undefined (a constant
    /// global's address), a null pointer of no representation (a threadgroup or private one), a
    /// member of an aggregate holding no pointer read past that aggregate's own value, or a member
    /// read whole that insertions supply member by member.
    PointerAggregateOther,
    /// A member read out of a parameter that is an aggregate holding a pointer.
    PointerAggregateParameter,
    /// A `select` of two aggregates that hold a pointer, or a member read out of one.
    PointerAggregateSelect,
}

/// The structure an access the translator does not lower yet met
/// (`Feature::Lowering(LowerFamily::Access)`, [`Needs::NotImplemented`]): the access's shape, the
/// type it moves, or the memory it reaches. Refusals that meet the same structure name the same
/// cause, wherever the translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessCause {
    /// A load or store of a type the lowering holds no form for: a vector of `bool`s, of lanes
    /// other than 8, 16, 32 or 64 bits, or whose lanes do not fill it; a scalar past 8 bytes; an
    /// aggregate where one value is moved; a type that does not fit the typed private or
    /// threadgroup object it reaches; or a copy (`memcpy`, `memmove`) whose unit is none of the
    /// forms the copy moves.
    AccessType,
    /// An address computation (`getelementptr`) the lowering cannot place: a struct field index
    /// that is not a constant or names no field, or an element type with no size.
    AddressComputation,
    /// An `alloca` whose count is not a constant integer.
    AllocaCount,
    /// An access to an argument table (a buffer argument of buffer pointers, `memory::plan`'s
    /// buffer table) other than a load of one of its elements: a pointer into another table, a
    /// wide (64-bit address) table pointer, a table pointer that escapes, merges with another or is
    /// compared, a table in thread memory or of a count other than one, a load of a pointer of
    /// another address space or from inside an element, an element of no size, or any other
    /// instruction on a table pointer.
    ArgumentTable,
    /// An atomic of a type or an operation it has no form for: a vector, an element other than
    /// a 32- or 64-bit integer or a 32-bit float, a compare-exchange of a float, or a
    /// read-modify-write operation of no lowered form for its type.
    AtomicForm,
    /// An atomic on memory it has no atomic form for: a pointer of a form other than a buffer's,
    /// threadgroup memory's or the private arena's; a 64-bit atomic on threadgroup memory, whose
    /// arena is 32-bit words; or an atomic on a memory cell that holds a pointer.
    AtomicMemory,
    /// A buffer argument whose AIR metadata gives it a count other than one, an array of buffers
    /// at consecutive indices that no argument table holds.
    BufferArray,
    /// A call whose effect on memory the lowering does not follow: a call to a function that is
    /// neither an `air.*` nor an `llvm.*` intrinsic, as the memory model meets it.
    Call,
    /// A coherent access (`memory_coherence`) to memory other than device and constant memory.
    CoherentMemory,
    /// The address of constant data where the function reads one: a pointer into the constant
    /// blob (the program-scope constants the translator places) stored, passed to a command,
    /// compared, looked up as a handle or taken as a parameter's, where no Metal address names it.
    ConstantAddress,
    /// A `select` of pointers or handles whose condition is a constant.
    ConstantCondition,
    /// A constant operand the lowering does not materialize: a pointer constant other than null
    /// or a constant global's address, a phi's incoming pointer constant other than a handle, a
    /// constant handle of no single candidate of its class, a constant pointer held in a memory
    /// cell, an integer cast to a threadgroup pointer that is not a literal, or another constant
    /// of no lowered form.
    ConstantOperand,
    /// A pointer whose displacement into its object is not one constant where the lowering needs
    /// one: into the constant blob, a typed private or threadgroup object, or an arena.
    DynamicOffset,
    /// A program-scope variable the translator does not place: one in device or thread memory, a
    /// constant one without an initializer, or one of a type with no size.
    GlobalVariable,
    /// A handle of a class the lowering does not take: one other than a texture or a sampler.
    HandleClass,
    /// A use of a handle or an array of handles it has no form for: an element of an array of
    /// another class, a copy or `select` of arrays of different classes, a load of an array's
    /// element that is neither a handle nor its word, a handle in memory other than device and
    /// constant memory, a handle parameter of no slot, or another instruction on a handle.
    HandleUse,
    /// An index of a type other than an integer of 1 to 64 bits: a 0-bit integer, an integer
    /// wider than 64 bits, or a type that is not an integer.
    IndexType,
    /// A constant initializer the translator does not write: one whose shape is not its type's,
    /// one of a type with no layout, or one holding a constant of no lowered form, of a private
    /// variable or of a program-scope constant.
    Initializer,
    /// A store an intrinsic makes into memory it has no form for: a typed threadgroup object, or
    /// memory of no known home.
    IntrinsicStore,
    /// An offset, length, count or index below zero or past the 32 bits the lowering addresses
    /// memory with: a constant's place in the constant blob, an arena offset, a copy's constant
    /// length, a bound buffer's window, a slot or handle index, or the count of a function's typed
    /// objects.
    OffsetWidth,
    /// An instruction routed to the access family that none of its forms takes.
    Operation,
    /// A parameter of a role the access family does not lower, or a buffer parameter of no slot.
    Parameter,
    /// A pointer held in a memory cell in a form the lowering does not hold: a handle of a
    /// dynamic root, a typed private, threadgroup or constant pointer, a payload pointer, cells
    /// whose stored pointers' encodings disagree, or a pointer cell outside an arena.
    PointerCell,
    /// A compare of pointers it has no form for: of two nulls, of pointers into different
    /// memories, of a pointer that may be null with another pointer, a signed compare against
    /// null, or of pointers of other forms.
    PointerCompare,
    /// A pointer of a form an operation does not take: a wide (64-bit address) pointer where a
    /// slot's static pointer is needed, a pointer of no static slot, or a handle value with no
    /// handle form.
    PointerForm,
    /// A pointer inside a vector or an aggregate value: a vector of pointers, or a pointer
    /// inserted into a vector or an aggregate.
    PointerInAggregate,
    /// A cast between a pointer and an integer of a width it has no form for: an integer that is
    /// not 64 bits cast to a pointer, or a pointer cast to a type that is not an integer of 1 to
    /// 64 bits.
    PointerInteger,
    /// A `select` or phi of pointers whose sides the lowering cannot hold in one form: pointers
    /// into different memories or of different shapes, constant data beside a buffer, or a wide
    /// (64-bit address) pointer beside a static one; and the pointer member of a `phi` of
    /// aggregates (a struct holding a pointer, merged from two branches) that such pointers reach,
    /// or only null and undefined ones.
    PointerJoin,
    /// A pointer into a typed private or threadgroup object whose shape walk meets a cycle,
    /// passes its bound, or gathers more strides than it holds.
    PointerShape,
    /// A pointer stored in or loaded from memory whose size is not 8 bytes.
    PointerSize,
    /// A pointer that comes from an operation the memory model does not follow: a call other than
    /// an intrinsic's result, an element of an aggregate or a vector, a cast between address
    /// spaces, a constant expression other than an address computation or a cast, an argument's
    /// aggregate (but the imageblock parameter's, [`ImageblockCause::ParameterValue`]), or a
    /// value that is not a pointer on a pointer's path.
    PointerSource,
    /// A store of a pointer, or of a value holding one, into memory: through a buffer pointer,
    /// into private or threadgroup memory, or through a wide (64-bit address) pointer. A value
    /// built from the imageblock parameter's is [`ImageblockCause::ParameterValue`].
    PointerStore,
    /// A private variable (`alloca`) of a type the typed form does not hold: nested past the
    /// depth bound, an array of no elements, a matrix with no fragment form, a type with no
    /// size, or another type.
    PrivateType,
    /// A store, copy or intrinsic write into memory the function only reads: constant memory (the
    /// constant blob, a program-scope constant), or a mesh function's payload.
    ReadOnlyStore,
    /// Memory the stage does not have: threadgroup memory in a vertex function, or a fragment
    /// function's threadgroup memory without imageblock regions.
    StageMemory,
    /// An access at an alignment below its element's: an atomic below its natural alignment, or
    /// a load of an argument table's or a handle array's element below the element's size, whose
    /// index a division by that size would not give.
    UnderAligned,
    /// An argument whose place the AIR's metadata does not fix as a constant: a buffer's, an
    /// argument table's or a threadgroup argument's index, or an argument table's count. A
    /// threadgroup argument whose count is not a constant 1, a constant or not, is an
    /// [`ArgumentTable`](AccessCause::ArgumentTable).
    UnfixedLocation,
    /// A volatile access of a form that has no volatile form: a payload word, a pointer or handle
    /// lookup, or another of the access family's forms.
    Volatile,
}

/// The structure a tessellation input the translator does not implement met
/// (`Feature::Tessellation`, [`Needs::NotImplemented`]): the patch, the attribute's step, or the
/// parameter or operation of a post-tessellation vertex function. Refusals that meet the same
/// structure name the same cause, wherever the translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TessellationCause {
    /// A post-tessellation vertex function's attribute whose step function its input has no
    /// element for: a control-point attribute that steps per patch, per vertex or per instance, or
    /// a patch attribute that steps per vertex or per patch control point.
    AttributeStep,
    /// A builtin of a post-tessellation vertex function other than those the evaluation stage
    /// hands it: the position in the patch, the patch's index, the instance, the base instance,
    /// and the amplification's index and count.
    Builtin,
    /// A post-tessellation vertex function's control-point input used other than as the operand of
    /// a call to its control-point function, or that function called on another pointer.
    ControlPointInput,
    /// A control-point index type beside tessellation factors that step per instance or are
    /// scaled, on a device whose pointers are device addresses used directly: there the
    /// control-point indices' address takes the control stage's push words that hold the
    /// factors' instance stride and scale.
    IndexedPatchFactors,
    /// A patch attribute that steps per instance at a rate above 1.
    InstanceStepRate,
    /// A patch input (a patch's or its control points' stage input) or a patch builtin (the
    /// position in the patch, the patch's index) of a function that is not a post-tessellation
    /// vertex function.
    PatchInterface,
    /// An attribute whose buffer layout steps per patch or per patch control point, read by a
    /// vertex function that is not a post-tessellation one, in fixed-function input or by a fetch
    /// in the shader: only a post-tessellation function has a patch to step by.
    PatchStep,
    /// A post-tessellation vertex function that uses SIMD-group semantics, a SIMD-group builtin or
    /// operation of any kind, which the evaluation stage does not model.
    SimdGroup,
    /// A patch that states no control-point count (`[[patch(kind)]]`, a patch of the draw's
    /// count) or a count of 0: the control stage fetches each patch's control points with their
    /// count compiled in, and no pipeline is keyed on a draw's count.
    UncountedPatch,
    /// An attribute outside the patch input of a post-tessellation vertex function: a vertex
    /// input, which is not a post-tessellation input Metal defines.
    VertexInput,
}

/// The structure an imageblock the translator does not implement met (`Feature::Imageblocks`,
/// [`Needs::NotImplemented`]): the stage it is in, the kernel's imageblock parameters and their
/// layout, an intrinsic's operands, or the use of its memory. Refusals that meet the same
/// structure name the same cause, wherever the translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageblockCause {
    /// A pointer into the imageblock's memory (its address space) that `air.imageblock_data` does
    /// not make, in a function that is not a tile function: the imageblock parameter's own value
    /// taken as a pointer.
    CellPointer,
    /// An imageblock intrinsic `air.imageblock_data` called with operands other than
    /// `(coord, 0, 0)`, the form every `imageblock::data(ushort2)` passes.
    DataOperands,
    /// An explicit imageblock without a data size (`air.imageblock_data_size` missing or 0).
    DataSize,
    /// A fragment function's imageblock view (`[[imageblock_data]]`), as an input or an output.
    FragmentData,
    /// A kernel's explicit imageblock whose layout the threadgroup arena does not model: an
    /// alignment that is not a power of two, cells past 4 GiB, or an explicit imageblock beside
    /// an implicit one it does not alias.
    Layout,
    /// An imageblock intrinsic in a kernel that declares no imageblock.
    Missing,
    /// A multisample imageblock's operation, which does not decode: its sample count, the colors
    /// its pixel holds or a color's coverage mask, or a store to the samples of a coverage mask.
    MultisampleOperation,
    /// The imageblock parameter's value used other than through its intrinsics: a kernel reaches
    /// its explicit imageblock only through `air.imageblock_data`, the extent queries and slice
    /// writes. The memory planner names it for a pointer read out of that value and for a store
    /// of a value built from it, by the parameter's ABI role.
    ParameterValue,
    /// A slice write of the imageblock to a texture (`write_imageblock_slice`) of a shape not
    /// modelled: its origin operand not the constant zero, its trailing flag not the constant
    /// `false`, a field pointer that is not one exact in-cell offset of imageblock cells, a
    /// texture that is no static slot or heap element, or an element type or texel class the
    /// write does not hold.
    SliceWrite,
    /// An imageblock in a function whose stage has none of its kind: an explicit imageblock, or an
    /// imageblock intrinsic, outside a kernel or a tile function, or an imageblock view outside a
    /// fragment function.
    Stage,
    /// A kernel with more than one explicit imageblock, or more than one implicit one:
    /// `air.imageblock_data` names none of them.
    TwoImageblocks,
}

/// The use of a colour attachment of one of the extended-range forms (`metal::format::ExtendedRange`
/// and `BGR10_XR`, `BGRA10_XR`) that is refused `Feature::Format` ([`Needs::NotImplemented`]) at
/// the attachment, on every device, where the format serves the pipeline's other uses of it.
/// Refusals that meet the same use name the same cause, wherever the translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FormatCause {
    /// A fragment function reads (`[[color(n)]]`) an attachment held raw
    /// (`metal::format::ExtendedRange`: a padded, bfloat or `_sRGB` extended-range form): the
    /// image holds the raw texels an earlier draw stored, which the read's element does not
    /// decode, where Metal's tile holds that draw's `half` through the pass (measured for the
    /// padded forms; unmeasured for the bfloat forms and the `_sRGB` twins).
    ExtendedRangeRead,
    /// Alpha to coverage over such an attachment 0: the function writes raw texels or codes there,
    /// whose alpha the device's coverage cannot read, and Metal's coverage there is unmeasured.
    ExtendedRangeCoverage,
    /// A blend of an `RGB10A8_2P_XR10` attachment whose color terms read what its color plane's
    /// Vulkan blend cannot: the destination alpha, which its alpha plane holds (a source or
    /// destination factor of it, or the saturated source alpha); the source color as a destination
    /// factor, or a factor of Metal's second output, which needs a second output Vulkan takes at
    /// color attachment 0 alone, with no attachment past it; the destination color outside a
    /// multiply (`DestinationColor` and `Zero`, added), or the blend color; or a reverse
    /// subtraction of the color.
    TwoPlaneBlend,
    /// A fragment function reads an `RGB10A8_2P_XR10` attachment (`[[color(n)]]`) through a 2D
    /// array view (`LoweringInputs::arrayed_fetches`) and may use its alpha lane, which the
    /// attachment's alpha plane holds: the second-plane array's elements, through which a read of
    /// a 2D attachment takes its alpha, are 2D views. Whether the lane is used is the function's
    /// structure: any use of the input but an extract of lane 0, 1 or 2, a shuffle that takes none
    /// of lane 3, or an insert over lane 3, of the input or of a value that carries it whole.
    TwoPlaneAlphaRead,
    /// An `RGB10A8_2P_XR10` attachment of a pipeline that rasterizes more than one sample: its
    /// alpha plane is an image of one sample, and Metal's multisampled two-plane target is
    /// unmeasured.
    TwoPlaneSamples,
}

/// The structure a kernel's partial-threadgroups variant (`LoweringInputs::partial_threadgroups`)
/// does not take (`Feature::PartialThreadgroups`): what the kernel holds, or the form the variant
/// was asked beside. Each is [`Needs::NotImplemented`] but `VoteWord`, which names the limit the
/// word passes. Refusals that meet the same structure name the same cause, wherever the
/// translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartialThreadgroupsCause {
    /// Compute derivatives: the quads of a threadgroup whose invocations past the grid return
    /// would be left partial.
    ComputeDerivatives,
    /// The variant asked beside `LoweringInputs::flat_grid` or `folded_groups`: each runs a dispatch other than the direct `dispatchThreads` whose invocations past the
    /// grid the variant walks.
    OtherForm,
    /// A tile function (`LoweringInputs::tile_attachments`): its threadgroups are its tile's.
    TileFunction,
    /// Workgroup-uniform barriers that the walk takes to with a vote word, which the stage's
    /// workgroup memory cannot hold beside the kernel's static threadgroup memory: the refusal
    /// needs `maxComputeSharedMemorySize` at the bytes of both.
    VoteWord,
}

/// The structure a stage input or output the translator does not lower met
/// (`Feature::Lowering(LowerFamily::StageIo)`, [`Needs::NotImplemented`]): the builtin it reads,
/// the type it is read or written as, the qualifier it is read under, its key, or the lowering
/// input it is compiled under. Refusals that meet the same structure name the same cause, wherever the
/// translator meets it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageIoCause {
    /// A vertex or kernel stage-input attribute read into a type its format does not convert to: a
    /// float-class format (float, half, normalized, packed) into an integer attribute, whose
    /// meaning Metal does not establish, or a signed-integer format fetched in fixed function
    /// (`VertexFetch::SignedFixedFunction`) into a float attribute.
    AttributeClass,
    /// A builtin read under an interpolation qualifier it does not take: a fragment function's
    /// `[[position]]` under `centroid` or `sample`, or its `[[barycentric_coord]]` under `flat`.
    BuiltinInterpolation,
    /// A builtin read or written as a type other than its own: an integer builtin (an index, an
    /// ID, a draw's base, a sample mask, a stencil reference) as anything but an integer scalar of
    /// at most 32 bits, a `float` builtin (the position, the point size or coordinate, a clip
    /// distance, the depth) at another lane count or width, `[[barycentric_coord]]` as anything
    /// but a `float` of 1 to 3 lanes, a fragment function's lane builtin
    /// (`[[thread_index_in_quadgroup]]`, `[[thread_index_in_simdgroup]]`,
    /// `[[threads_per_simdgroup]]`) as anything but a 32-bit integer scalar, or a kernel's
    /// stage-input region (`[[grid_origin]]`, `[[grid_size]]`) as anything but an integer of 1 to
    /// 3 lanes.
    BuiltinType,
    /// Two declarations of one interface key in one direction that differ: two inputs, or two
    /// outputs, of one user key, attribute or colour, of another type or interpolation.
    DuplicateKey,
    /// A builtin parameter of a vertex or fragment function that its stage has none of: a kernel's
    /// built-in a program-scope variable declares (Metal 3.1), read in a vertex or fragment
    /// function, which canonicalization makes a parameter of that builtin.
    ForeignBuiltin,
    /// A stage input or output of a type the interface holds no form for: a `bool` attribute,
    /// colour or builtin, a `double`, or any other value but a scalar or 2 to 4 lane vector of
    /// integers of at most 32 bits or of 16- or 32-bit floats; or a clip distance array whose
    /// length passes 32 bits.
    InterfaceType,
    /// An integer colour output narrower than 32 bits to a signed-integer attachment
    /// (`LoweringInputs::signed_color_attachments`): which extension Metal applies to fill the
    /// attachment's lanes is not established.
    NarrowSignedColor,
    /// A vertex or kernel stage-input attribute fetched in the shader from a buffer the function
    /// also reaches through a window that starts below the bind offset or ends more than 2^32
    /// bytes above it, which the fetch's shared slot does not cover.
    PulledWindow,
    /// The second output a fragment function writes for a rotated attachment's blend
    /// (`LoweringInputs::rotated_factors`) whose factor takes a lane of a channel the first output
    /// does not have.
    RotatedFactorLane,
    /// A colour the function writes zero to because its pipeline lacks the attachment
    /// (`LoweringInputs::zeroed_colors`), of a pixel format with no colour class: a 64-bit format
    /// read as one `ulong`, or no colour format.
    ZeroedColorFormat,
    /// A colour input (`[[color(n)]]`) at a colour the function writes zero to because its
    /// pipeline lacks the attachment (`LoweringInputs::zeroed_colors`): plain Metal refuses such a
    /// pipeline whether or not the body reads the input, so the function compiled under those
    /// inputs is no pipeline's.
    ZeroedColorInput,
}

/// How a fragment input differs from what its pipeline's vertex or mesh function writes
/// (`Feature::UnmatchedVarying`): no output of its key, or an output of its key of another type
/// (`IoType`). A type that differs in more than one way names the first of its numeric class, its
/// bit width and its component count. Each cause says which [`Needs`] it comes with.
///
/// A Metal link error is the refusal's [`Needs::NotRepresentable`], whose [`Error::basis`] is
/// [`RefusalBasis::MetalMeasured`]: on an Apple M3 Max under macOS 27.0.1, a render pipeline whose
/// vertex function writes a `float4` at a key is refused by `newRenderPipelineState` with
/// "Fragment input(s) `user(locn0)` mismatching vertex shader output type(s) or not written by
/// vertex shader" when its fragment function reads that key as an `int4`, a `half4` or a `float2`,
/// or reads a key the vertex function does not write (the conformance case
/// `unmatched-varyings`). A mesh function's link is not measured.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VaryingCause {
    /// An output of the input's key and numeric class at another element width or 16-bit float
    /// format (`IoType::source_bits`, `IoType::bfloat`), except an IEEE `half` vertex output
    /// widening to a `float` fragment input of equal component count. [`Needs::NotImplemented`]
    /// for unmeasured `bfloat` mismatches; [`Needs::NotRepresentable`] otherwise.
    BitWidth,
    /// An output of the input's key, numeric class and width at another component count.
    /// [`Needs::NotRepresentable`], as a Metal link error, behind a producer without
    /// `StageIo::mismatched_component_counts`; [`Needs::NotImplemented`] behind one with it, where
    /// Metal links it: a wider input behind a vertex function compiled alone (without
    /// `LoweringInputs::widened_varyings`), a narrower one on a description without
    /// `maintenance4`, and either behind a mesh function.
    ComponentCount,
    /// No output of the vertex or mesh function writes the input's key.
    /// [`Needs::NotRepresentable`], as a Metal link error.
    KeyUnwritten,
    /// An output of the input's key in another numeric class (`IoNumeric`): a `float` input of an
    /// integer output, or an integer input of a `float` one. [`Needs::NotRepresentable`], as a
    /// Metal link error.
    NumericClass,
}

/// A pipeline input that the caller did not supply.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RuntimeInput {
    /// An additive R32Float output requires its ordered subpass input.
    OrderedColorInput,
    /// The format of a storage texture on a profile that cannot access it without one: the
    /// slot's `StorageImageChoice`.
    StorageTextureFormat { slot: SlotRef },
    /// A call through a visible-function reference (`!air.visible_function_references`)
    /// survived specialization, and no linked function of the descriptor
    /// (`MTLLinkedFunctions`) has the name it references. `symbol` is that name.
    LinkedFunction { symbol: DiagName },
    /// The vertex descriptor entry of an attribute that only an in-shader fetch can read: a
    /// post-tessellation vertex function's patch or control-point attribute, which has no
    /// fixed-function input to fall back on.
    VertexDescriptor { attribute: u32 },
    /// The stage-input descriptor entry of a kernel `[[stage_in]]` attribute
    /// (`MTLComputePipelineDescriptor.stageInputDescriptor`): a kernel fetches its stage inputs in
    /// the shader, so without the descriptor there is nothing to fetch them by.
    StageInputDescriptor { attribute: u32 },
    /// A kernel reaches the implicit imageblock, which only a tile function has
    /// (`LoweringInputs::tile_attachments`): its cells are the tile render pipeline's color
    /// attachments, whose formats a tile pipeline descriptor gives.
    TileAttachments,
    /// A fragment function linked into a render pipeline that rasterizes more than one sample
    /// runs per sample and reads `[[position]]` or a center-sampled varying, which it reads at the
    /// pixel center only when compiled for such a pipeline (`LoweringInputs::multisampled`):
    /// compiled without it, a sample-rate invocation would read them at its sample. A shader-side
    /// stencil is compiled for the pipeline's kind either way: its shadow is multisampled exactly
    /// when the pipeline is.
    Multisampled,
    /// A fragment function reads `[[viewport_array_index]]`, which it reads from the raw varying
    /// a vertex function that writes the index adds (`LoweringInputs::viewport_index_varying`), and
    /// was compiled for the other kind of vertex function: compiled without the field behind such a
    /// vertex function it would read the clamped `ViewportIndex`, and compiled under it behind
    /// another a varying no stage writes. It is compiled for the pipeline again.
    ViewportIndex,
    /// A fragment function reads `[[render_target_array_index]]`, which it reads from the raw
    /// varying a vertex function that writes the index adds
    /// (`LoweringInputs::render_target_array_index_varying`), and was compiled for the other kind
    /// of vertex function: compiled without the field behind such a vertex function it would read
    /// `Layer`, which holds 0 for an index at or past the pass's length (or for any index in a pass
    /// of one layer), and compiled under it behind another a varying no stage writes. It is
    /// compiled for the pipeline again.
    RenderTargetArrayIndex,
    /// A fragment function reads its `[[primitive_id]]` from the varying its pipeline's vertex
    /// function writes (`IoRole::PrimitiveId`, on a device that cannot declare a fragment
    /// `PrimitiveId`, and behind a post-tessellation vertex function), and the vertex function was
    /// compiled without `LoweringInputs::primitive_id_varying`, so it writes none; or the vertex
    /// function writes it, or is post-tessellation, and the fragment function, compiled for
    /// another vertex function, reads Vulkan's `PrimitiveId`. It is compiled for the pipeline
    /// again.
    PrimitiveId,
    /// A fragment function writes a color attachment whose format converts its float output (a
    /// normalized, sRGB or half-float format) and was compiled for other attachments, another
    /// blend state, or another device's conversion: its map of how each such output reaches the
    /// attachment (`LoweringInputs::color_writes`: a half-float channel's rounding under
    /// `TextureWriteRoundingMode::NearestEven`) is not the pipeline's. It is compiled for the
    /// pipeline again.
    ColorWrites,
    /// A call to a function, or a use of a variable, that the stage's module imports from a
    /// dynamic library (a declaration its `air.dyld_flat_table` names) survived specialization,
    /// and no dynamic library the stage links exports it: neither its preloaded libraries nor
    /// those loaded for the install names its search reaches (`FunctionDescriptor::libraries`,
    /// `MTLDynamicLibrary`). `symbol` is its name. Metal's pipeline creation fails the same way
    /// ("Undefined symbols").
    DynamicSymbol { symbol: DiagName },
    /// An import's use survived specialization, and an install name the stage's search reaches
    /// has no loaded library (`DynamicLibraries::loaded`; Metal could not load its file):
    /// Metal's creation fails then even when a preloaded library exports every symbol.
    /// `install_name` is the first such name.
    DynamicLibrary { install_name: DiagName },
    /// A fragment function reads a varying that its mesh render pipeline's mesh function writes
    /// per primitive, which it reads per primitive (`PerPrimitiveEXT`) only when compiled for
    /// that mesh function's primitive outputs (`LoweringInputs::primitive_varyings`), or reads per
    /// primitive one that its pipeline's vertex or mesh function writes per vertex: it was
    /// compiled for another pipeline, and is compiled for this one again.
    PrimitiveVaryings,
    /// A mesh function's payload arena is smaller than its mesh render pipeline's object
    /// function's, or an object function's (a mesh function's without one) is smaller than its
    /// descriptor's `payloadMemoryLength`: compiled on its own or for another pipeline, it would
    /// read zeros past its own payload where Metal reads the pipeline's
    /// (`LoweringInputs::object_payload`). It is compiled for this pipeline again.
    ObjectPayload,
    /// A fragment function in a render pipeline whose private sample mask drops a sample writes
    /// memory, reads `[[sample_mask]]` or declares `[[early_fragment_tests]]`, so it applies the
    /// mask itself (`LoweringInputs::sample_mask`), as Metal applies it after the function runs;
    /// or it applies another mask. It was compiled for another pipeline, and is compiled for this
    /// one again.
    SampleMask,
    /// A fragment function in a render pipeline with the private alpha test on runs the test
    /// itself (`LoweringInputs::alpha_test`), as Metal tests its color 0's alpha after it runs;
    /// or it runs another comparison. It was compiled for another pipeline, and is compiled for
    /// this one again.
    AlphaTest,
    /// A fragment function in a render pipeline with a private `fragmentDepthCompareClampMask`
    /// clamps the references of its depth comparisons through the mask's samplers itself
    /// (`LoweringInputs::depth_compare_clamp_mask`), as Metal clamps them; or it clamps others. It
    /// was compiled for another pipeline, and is compiled for this one again.
    DepthCompareClamp,
    /// A fragment function reads flat an interpolated varying that its pipeline's vertex function
    /// does not write the same at every vertex of a primitive: compiled for another vertex
    /// function, which wrote it so (`LoweringInputs::uniform_varyings`), it would read the
    /// provoking vertex's value where Metal interpolates. It is compiled for this pipeline again.
    UniformVaryings,
}

/// How Metal answers a pipeline it refuses, where a [`DescriptorError`] carries it
/// ([`DescriptorError::ColorAttachment`]): measured with plain Metal, no API validation layer, on
/// an Apple M3 Max under macOS 27.0.1.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalAnswer {
    /// The creation call answers nil and an `NSError` (code 3, in the GPU driver's error domain,
    /// `AGXMetalG15X_M1` on the device measured), and the process goes on.
    NilWithError,
    /// Metal's descriptor validation asserts ("Render Pipeline Descriptor Validation") and the
    /// process ends (`SIGABRT`). Also the answer of a case whose Metal answer is not measured.
    EndsProcess,
}

/// The caller's descriptor or request is inconsistent.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DescriptorError {
    /// The requested entry point is not in the library.
    EntryNotFound { requested: DiagName, available: u32 },
    /// More than one entry matches the request.
    AmbiguousEntry { requested: DiagName },
    /// The entry exists but has a different stage than the descriptor slot it was given.
    StageMismatch { expected: Stage, found: Stage },
    /// A function-constant index that the function does not declare, in a request made to the
    /// canonicalizer directly (`air::SpecRequest`, a linked module's constants). A descriptor's
    /// values never raise it: the compile ignores a value for a constant the function does not
    /// declare, as Metal's `newFunctionWithName:constantValues:` does.
    FunctionConstantIndex { index: u32 },
    /// A function-constant value of the wrong type.
    FunctionConstantType { index: u32 },
    /// The same function constant supplied twice.
    DuplicateFunctionConstant { index: u32 },
    /// A vertex descriptor attribute the vertex function does not declare, or of the wrong type.
    VertexAttribute { attribute: u32 },
    /// A vertex descriptor's buffer `layout` whose layout and attributes disagree as Metal stops
    /// at: a set attribute names it and it has no layout, or it has a layout of a nonzero or
    /// dynamic stride and no set attribute names it.
    VertexLayout { layout: u32 },
    /// Color attachment `index` and the pipeline's function or blend disagree, and Metal refuses
    /// the pipeline. `metal` is how, as plain Metal answers each case on an Apple M3 Max under
    /// macOS 27.0.1 (`metal2vulkan-conformance/probes/color_attachment_answers.m`):
    ///
    /// - [`MetalAnswer::NilWithError`]: an output, or a `[[color(n)]]` input, of another numeric
    ///   class than the attachment's format ("output of type half4 is not compatible with a
    ///   MTLPixelFormatRGBA8Uint color attachment."; "input of type uint4 is not compatible
    ///   ..."); an output with fewer components than the format's channels ("fragment shader
    ///   color output does not have enough components for the pixel format"); a blend of the
    ///   second source whose function writes no second output, or no first ("Fragment shader
    ///   does not write to render target color(0), index(1) that is required for blending"); and
    ///   a `[[color(n)]]` input, or a tile function's imageblock member, of an attachment without
    ///   a format ("Shaders reads from a color attachment whose pixel format is
    ///   MTLPixelFormatInvalid"; "Invalid pixel format for render target 1").
    /// - [`MetalAnswer::EndsProcess`]: blending enabled on a bfloat attachment (`R16Bfloat`,
    ///   `RG16Bfloat`, `RGBA16Bfloat`), whatever the function writes and with no function ("the
    ///   pixelformat MTLPixelFormatRGBA16Bfloat for this render target is not blendable"); and
    ///   alpha to coverage over an integer attachment 0, rasterizing or not
    ///   ("MTLRenderPipelineDescriptor with alphaToCoverageEnabled requires a float/unorm pixel
    ///   format"). Also a `StageSource::Compiled` tile function compiled under another format of
    ///   the attachment than the descriptor gives it: Metal compiles a tile function for its
    ///   pipeline, so the case has no Metal answer to measure, and is answered as unmeasured.
    ColorAttachment { index: u32, metal: MetalAnswer },
    /// A raw Metal enum value outside the known set.
    UnknownEnumValue { ty: &'static str, value: u32 },
    /// A pipeline descriptor without a required stage.
    MissingStage { stage: Stage },
    /// A render pipeline that rasterizes whose vertex function writes no `[[position]]`: one
    /// returning `void`, as every other vertex function Metal's compiler builds returns its
    /// position. `newRenderPipelineStateWithDescriptor:` refuses it ("RasterizationEnabled is true
    /// but the vertex shader's return type is void", on an M3 Max under macOS 27.0.1), and makes it
    /// under `PrivateRenderState::open_gl_mode_enabled` as a state that runs the vertex function
    /// and rasterizes nothing, which the compile makes as the descriptor with rasterization
    /// disabled and no fragment function: refused without the mode only.
    RasterizedVoidVertex,
    /// A device description (or the Khronos profile JSON it was read from) is malformed or
    /// inconsistent.
    DeviceDescription { detail: String },
    /// A Metal enum value that is a placeholder, not a concrete value (`MTLPixelFormatInvalid`,
    /// `...Unspecialized`), where a concrete one is required.
    PlaceholderEnumValue { ty: &'static str, value: u32 },
    /// A per-instance vertex buffer layout with a step rate of 0.
    VertexStepRate { step_rate: u32 },
    /// A sampler whose LOD clamps are NaN, or whose minimum exceeds its maximum.
    SamplerLodClamp,
    /// Two stages of one pipeline declare specialization constant `key` with a different size or
    /// default: they were compiled for different pipelines or profiles.
    SpecializationConflict { key: SpecKey },
    /// A `StageSource::Compiled` function compiled for another device profile.
    ForeignCompiledFunction,
    /// A pixel format (raw `MTLPixelFormat` ordinal) used in a way its aspects do not allow: a
    /// color attachment of a depth or stencil format, or a depth/stencil attachment of a color
    /// format (Metal rejects either descriptor).
    PixelFormatUsage { format: u32, usage: FormatUsage },
    /// A linked function (`MTLLinkedFunctions`) that cannot resolve the visible-function
    /// reference naming it. `name` is the function's name.
    LinkedFunction {
        name: DiagName,
        problem: LinkProblem,
    },
    /// A render or mesh render pipeline descriptor whose `maxVertexAmplificationCount` is 0: its
    /// encoders draw with a count in `[1, maxVertexAmplificationCount]`, so the maximum is at
    /// least 1. Metal's descriptor validation ends the process at a mesh descriptor's
    /// ("maxVertexAmplificationCount (0) cannot be set to zero.").
    VertexAmplificationCount { count: u32 },
    /// A kernel `[[stage_in]]` attribute the compute pipeline's stage-input descriptor does not
    /// describe.
    StageInputAttribute { attribute: u32 },
    /// A stage-input descriptor's buffer `layout` whose layout and attributes disagree, as for
    /// [`DescriptorError::VertexLayout`]: a set attribute names it and the descriptor lacks its
    /// layout, or its layout has a nonzero or dynamic stride and no set attribute names it.
    StageInputLayout { layout: u32 },
    /// A stage-input buffer layout that steps by thread position in the grid with a step rate of
    /// 0: no element is every 0th thread; or, but for Metal's unset layout, a constant step at a
    /// step rate other than 0, which Metal's pipeline creation stops at an assertion for, with and
    /// without API validation.
    StageInputStepRate { layout: u32, step_rate: u32 },
    /// A render pipeline descriptor whose `maxTessellationFactor` is not one Metal accepts for
    /// its partition mode: between 1 and 64, a power of two for `pow2`, and even for the
    /// fractional modes.
    MaxTessellationFactor {
        factor: u32,
        partition_mode: crate::metal::TessellationPartitionMode,
    },
    /// Two color outputs of the function that remain under its function-constant values write
    /// color attachment `color` at blend index `index` (`[[color(color), index(index)]]`): Metal
    /// refuses the specialization when it makes the function. MSL refuses such a pair outright, so
    /// only constants that leave both outputs of a gated pair present make one.
    DuplicateColorOutput { color: u32, index: u32 },
    /// Parameter `param` of the function remains under its function-constant values in an
    /// argument table (buffer, threadgroup memory, texture, or sampler) at slots `index .. index +
    /// count` that overlap those of an earlier parameter that remains: Metal refuses the
    /// specialization when it makes the function ("argument has invalid location
    /// (<index,count>)", measured on an M3 Max for every table). MSL refuses such a pair outright,
    /// so only constants that set an argument's slot (`[[texture(c)]]`) make one.
    OverlappingArgument { param: u32, index: u32, count: u32 },
    /// A `StageSource::Compiled` stage whose recursion's call stack was sized for
    /// `maxCallStackDepth` `compiled` (`RuntimeFact::CallStackDepth`) in a pipeline whose depth
    /// for that stage is `given` (0 taken as 1): a compute or tile pipeline's, or a render
    /// pipeline's vertex or fragment depth. The stack would hold another number of frames than the
    /// pipeline's Metal stage has. Compile the stage under the pipeline's depth.
    MaxCallStackDepth { compiled: u32, given: u32 },
    /// A `StageSource::Compiled` fragment function whose push fields start at `fragment` in a
    /// render pipeline whose vertex function's push fields end past it, at `vertex_end`: on
    /// `Device::from_queries`' profile a render pipeline's two stages share one push range, and a
    /// fragment function compiles under its vertex function's
    /// [`CompiledFunction::fragment_push_base`](crate::library::CompiledFunction::fragment_push_base)
    /// (`LoweringInputs::push_base`). Compile the fragment under that base.
    PushBase { fragment: u32, vertex_end: u32 },
    /// A `StageSource::Compiled` kernel compiled in another OpenCL mode than its compute
    /// pipeline's (`RuntimeFact::OpenClMode`; `compiled` says whether it was compiled in OpenCL
    /// mode): its arguments sit at other indices than the pipeline's Metal kernel takes them at.
    /// Compile the kernel under the pipeline's `open_cl_mode_enabled`.
    OpenClMode { compiled: bool },
    /// A tile function that declares threadgroup variables: Metal refuses its tile pipeline
    /// state ("Tile shaders do not support shader declared threadgroup variables", measured on an
    /// M4 and an M3 Max). Its threadgroup memory is its `[[threadgroup(n)]]` arguments alone.
    TileThreadgroupVariable,
    /// A library `newDynamicLibrary:error:` refuses as a dynamic library
    /// ([`DynamicLibrary::new`](crate::library::DynamicLibrary::new)).
    DynamicLibrary { problem: DynamicLibraryProblem },
    /// A stage-input buffer `layout` other than Metal's unset one (stride 0, per vertex, step
    /// rate 1) whose step function is a vertex stage's (per vertex, instance, patch or control
    /// point): Metal's compute pipeline creation stops at an assertion ("invalid stepFunction
    /// value"), with and without API validation, measured on an M4.
    StageInputStepFunction {
        layout: u32,
        step_function: crate::metal::StepFunction,
    },
    /// A `StageSource::Compiled` tile function compiled under `threadgroupSizeMatchesTileSize`
    /// `compiled` (`RuntimeFact::TileThreadgroup`) in a tile pipeline whose descriptor gives the
    /// flag the other value: the builtins it reads would answer the other pipeline's threadgroup.
    /// Compile the function under the pipeline's flag
    /// (`LoweringInputs::threadgroup_size_matches_tile_size`).
    TileThreadgroupSize { compiled: bool },
    /// A mesh render pipeline descriptor's thread, threadgroup or payload field that Metal
    /// refuses ([`MeshPipelineProblem`]).
    MeshPipeline { problem: MeshPipelineProblem },
    /// A compute pipeline descriptor's `maxTotalThreadsPerThreadgroup` that Metal refuses
    /// ([`ComputePipelineProblem`]).
    ComputePipeline { problem: ComputePipelineProblem },
}

/// A compute pipeline descriptor's `maxTotalThreadsPerThreadgroup` that Metal's creation fails
/// over, an error of code 3, measured on an M3 Max under macOS 27.0.1
/// (`compute_pipeline_limits.m`, plain and with `MTL_DEBUG_LAYER=1`, which agree). The limit is
/// Metal's 1024, not a lower one of this device's (the compiled pipeline's
/// [`ComputePipelineMetalInfo`](crate::pipeline::ComputePipelineMetalInfo) answers that one). A
/// required threadgroup size beside the maximum is the runtime's check.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComputePipelineProblem {
    /// The descriptor's maximum `max` above Metal's `limit`, for a kernel without a maximum of
    /// its own: "Specified total max threads per threadgroup (1025) exceeds the maximum total
    /// threads per threadgroup supported (1024)".
    MaxThreadsOverLimit { max: u32, limit: u32 },
    /// The descriptor's maximum `max` beside the kernel's own
    /// `[[max_total_threads_per_threadgroup(n)]]`, `specified`, another number of threads, whether
    /// or not `max` is above Metal's limit: "Kernel specified max total threads per threadgroup
    /// (64) must match compute pipeline specified max total threads per threadgroup (32)". A
    /// descriptor of the kernel's own maximum is made.
    MaxThreadsDiffer { specified: u32, max: u32 },
}

/// A field of a mesh render pipeline descriptor (`MTLMeshRenderPipelineDescriptor`) that Metal
/// refuses, measured on an M3 Max under macOS 27.0.1 (`mesh_pipeline_limits.m`, plain and with
/// `MTL_DEBUG_LAYER=1`, which agree). Metal's creation fails over some, an error, and its
/// descriptor validation ends the process at the rest, with or without API validation; each
/// variant says which. The thread limit is Metal's 1024, not a lower one of this device's.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshPipelineProblem {
    /// `stage`'s `maxTotalThreadsPerObjectThreadgroup` or `maxTotalThreadsPerMeshThreadgroup`
    /// `max` above Metal's `limit`: the creation fails, code 3, "Specified total max threads per
    /// threadgroup (2048) exceeds the maximum total threads per threadgroup supported (1024)",
    /// with or without an object function.
    MaxThreadsOverLimit { stage: Stage, max: u32, limit: u32 },
    /// `stage`'s descriptor maximum `max` beside other `specified` threads: those of its
    /// function's `[[max_total_threads_per_threadgroup(n)]]`, or of the stage's required size.
    /// The creation fails, code 3, "Kernel specified max total threads per threadgroup (64)
    /// must match compute pipeline specified max total threads per threadgroup (32)". Metal
    /// refuses a required size so on its first compile of the stage's function; it makes it
    /// once it compiled that function under the same maximum and a required size of the
    /// maximum's threads, which this refusal does not follow.
    MaxThreadsDiffer {
        stage: Stage,
        specified: u32,
        max: u32,
    },
    /// `stage`'s required threads per threadgroup with an axis of 0, though not every axis (all
    /// three 0 is no requirement): the process ends, "(4 * 0 * 1)(0) must not be 0.".
    RequiredEmptyAxis { stage: Stage, required: [u32; 3] },
    /// `stage`'s required threads per threadgroup, `threads` in all, above Metal's `limit`: the
    /// process ends, "must be <= 1024 (device limit)".
    RequiredOverLimit {
        stage: Stage,
        threads: u64,
        limit: u32,
    },
    /// `stage`'s required threads per threadgroup, `threads` in all, above its descriptor maximum
    /// `max`: the process ends, "must be <= maxTotalThreadsPerThreadgroup (32)".
    RequiredOverMax {
        stage: Stage,
        threads: u64,
        max: u32,
    },
    /// A required object threadgroup size `required` without an object function: the process
    /// ends, "If objectFunction is nil, requiredThreadsPerObjectThreadgroup must be [0, 0, 0]".
    RequiredWithoutObjectFunction { required: [u32; 3] },
    /// `payloadMemoryLength` `length` above Metal's `limit` of 16384 bytes: the creation fails,
    /// code 3, "Object shader payload size (16385) exceeds the maximum payload size allowed
    /// (16384)" with an object function, and code 2, "Payload size > 16384", without one.
    PayloadOverLimit { length: u32, limit: u32 },
}

/// Why a library is no dynamic library (`newDynamicLibrary:error:`), as Metal refuses it (probes,
/// an M3 Max and an M4).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DynamicLibraryProblem {
    /// The library's type is not dynamic: Metal's "Expected a library with type
    /// MTLLibraryTypeDynamic".
    NotDynamic,
    /// A dynamic library without an install name, which no dependency could name.
    NoInstallName,
    /// Its code reads a function constant: Metal's "cannot lower module with unresolved
    /// function constants" (a constant the code does not read is not in its AIR).
    FunctionConstants,
}

#[cfg(test)]
mod tests;
