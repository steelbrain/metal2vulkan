//! Why a call failed: [`M2VError`], and the faults it is made of.

use translator::cache::ArtifactError;
use translator::error::{Attachment, Capability, Error, Location, Needs, Retry};

use crate::border::{answer, destroy, fill, read, seen, M2VString, Sized32};
use crate::extensions;
use crate::numbers::*;

/// Why a call of this crate fails: what the translator says, or what the border itself refuses.
#[derive(Debug)]
pub(crate) enum Fault {
    /// The translator's error.
    Translator(Error),
    /// Stored bytes that are no artifact for the device.
    Artifact(ArtifactError),
    /// The caller's mistake, in words.
    Argument(String),
    /// A panic's words.
    Panic(String),
}

impl Fault {
    pub(crate) fn argument(words: impl Into<String>) -> Fault {
        Fault::Argument(words.into())
    }

    pub(crate) fn status(&self) -> M2VStatus {
        match self {
            Fault::Translator(error) => match error {
                Error::InvalidInput(_) => M2V_STATUS_INVALID_INPUT,
                Error::InvalidDescriptor(_) => M2V_STATUS_INVALID_DESCRIPTOR,
                Error::Unsupported(_) => M2V_STATUS_UNSUPPORTED,
                Error::LimitExceeded(_) => M2V_STATUS_LIMIT_EXCEEDED,
                Error::NeedsInput(_) => M2V_STATUS_NEEDS_INPUT,
                Error::Budget(_) => M2V_STATUS_BUDGET,
                Error::Cancelled => M2V_STATUS_CANCELLED,
                Error::Internal(_) => M2V_STATUS_INTERNAL,
                _ => M2V_STATUS_OTHER,
            },
            Fault::Artifact(_) => M2V_STATUS_INVALID_ARTIFACT,
            Fault::Argument(_) => M2V_STATUS_INVALID_ARGUMENT,
            Fault::Panic(_) => M2V_STATUS_PANIC,
        }
    }

    fn message(&self) -> String {
        match self {
            Fault::Translator(error) => error.to_string(),
            Fault::Artifact(error) => {
                format!("the stored pipeline cannot be used here, translate it again: {error}")
            }
            Fault::Argument(words) => words.clone(),
            Fault::Panic(words) => {
                format!("a panic, a fault of metal2vulkan's own: {words}")
            }
        }
    }

    /// The name of the error within its status, as the translator names its variant.
    fn kind(&self) -> String {
        match self {
            Fault::Translator(error) => match error {
                Error::InvalidInput(error) => variant(&error.kind),
                Error::InvalidDescriptor(error) => variant(error),
                Error::Unsupported(error) => variant(&error.feature),
                Error::LimitExceeded(error) => variant(error),
                Error::NeedsInput(error) => variant(error),
                Error::Budget(error) => variant(error),
                Error::Internal(error) => variant(&error.kind),
                _ => String::new(),
            },
            Fault::Artifact(error) => variant(error),
            Fault::Argument(_) | Fault::Panic(_) => String::new(),
        }
    }

    /// Where the input or the descriptor fails, where the error says it.
    fn location(&self) -> Option<&Location> {
        match self {
            Fault::Translator(Error::Unsupported(error)) => error.location.as_ref(),
            Fault::Translator(Error::InvalidInput(error)) => Some(&error.at),
            _ => None,
        }
    }

    /// The alternatives any one of which would make the input translatable, each by the names of
    /// what the device lacks.
    fn needs(&self) -> Vec<Vec<String>> {
        match self {
            Fault::Translator(Error::Unsupported(error)) => match &error.needs {
                Needs::AnyOf(alternatives) => (alternatives.iter())
                    .map(|all| all.iter().map(capability).collect())
                    .collect(),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        }
    }
}

impl From<Error> for Fault {
    fn from(error: Error) -> Fault {
        Fault::Translator(error)
    }
}

impl From<ArtifactError> for Fault {
    fn from(error: ArtifactError) -> Fault {
        Fault::Artifact(error)
    }
}

/// The name of `value`'s variant, without what it holds.
pub(crate) fn variant(value: &impl std::fmt::Debug) -> String {
    let mut name = format!("{value:?}");
    let end = name.find(|at: char| !at.is_ascii_alphanumeric());
    name.truncate(end.unwrap_or(name.len()));
    name
}

/// A capability by Vulkan's own name where it is a feature or an extension, else as the translator
/// writes it.
fn capability(capability: &Capability) -> String {
    match capability {
        Capability::Feature(feature) => extensions::feature_name(*feature),
        Capability::Extension(extension) => match extensions::extension_name(*extension) {
            Some(name) => name.to_string_lossy().into_owned(),
            None => format!("{extension:?}"),
        },
        other => format!("{other:?}"),
    }
}

/// Why a call failed. Immutable: any thread may read it.
///
/// A function with a parameter `M2VError **error` writes one there when it fails and the parameter is
/// not `NULL`; the caller destroys it with `m2v_error_destroy`. A success writes nothing.
pub struct M2VError {
    fault: Fault,
    message: String,
    kind: String,
    cause: String,
    symbol: String,
    function: String,
    needs: Vec<Vec<String>>,
}

impl M2VError {
    pub(crate) fn of(fault: Fault) -> M2VError {
        let (cause, symbol) = match &fault {
            Fault::Translator(Error::Unsupported(error)) => (
                (error.cause.as_ref()).map_or(String::new(), |cause| format!("{cause:?}")),
                (error.symbol.as_ref()).map_or(String::new(), ToString::to_string),
            ),
            _ => (String::new(), String::new()),
        };
        let function = fault.location().and_then(|at| {
            let metadata = || at.in_metadata().and_then(|(entry, ..)| entry);
            at.in_function().map(|(name, ..)| name).or_else(metadata)
        });
        M2VError {
            function: function.map_or(String::new(), ToString::to_string),
            message: fault.message(),
            kind: fault.kind(),
            cause,
            symbol,
            needs: fault.needs(),
            fault,
        }
    }
}

/// The name of a status, such as `NeedsInput` of `M2VStatusNeedsInput`; `Other` of a number with none.
#[no_mangle]
pub extern "C" fn m2v_status_name(status: M2VStatus) -> M2VString {
    M2VString::of(match status {
        M2V_STATUS_OK => "OK",
        M2V_STATUS_INVALID_INPUT => "InvalidInput",
        M2V_STATUS_INVALID_DESCRIPTOR => "InvalidDescriptor",
        M2V_STATUS_UNSUPPORTED => "Unsupported",
        M2V_STATUS_LIMIT_EXCEEDED => "LimitExceeded",
        M2V_STATUS_NEEDS_INPUT => "NeedsInput",
        M2V_STATUS_BUDGET => "Budget",
        M2V_STATUS_CANCELLED => "Cancelled",
        M2V_STATUS_INTERNAL => "Internal",
        M2V_STATUS_INVALID_ARGUMENT => "InvalidArgument",
        M2V_STATUS_INVALID_ARTIFACT => "InvalidArtifact",
        M2V_STATUS_PANIC => "Panic",
        _ => "Other",
    })
}

/// The status the failed call answered; `M2VStatusInvalidArgument` of `NULL`.
///
/// Rust: `error::Error`
#[no_mangle]
pub unsafe extern "C" fn m2v_error_status(error: *const M2VError) -> M2VStatus {
    // SAFETY: an error object, by the header.
    unsafe {
        read(error, M2V_STATUS_INVALID_ARGUMENT, |error| {
            error.fault.status()
        })
    }
}

/// The error in words, for a person. The words are no interface: they change.
#[no_mangle]
pub unsafe extern "C" fn m2v_error_message(error: *const M2VError) -> M2VString {
    // SAFETY: an error object, by the header.
    unsafe {
        read(error, M2VString::NONE, |error| {
            M2VString::of(&error.message)
        })
    }
}

/// The name of the error within its status, such as `EntryNotFound` or `HashMismatch`'s `Container`;
/// empty where the status says all.
#[no_mangle]
pub unsafe extern "C" fn m2v_error_kind(error: *const M2VError) -> M2VString {
    // SAFETY: an error object, by the header.
    unsafe { read(error, M2VString::NONE, |error| M2VString::of(&error.kind)) }
}

/// Whether the same call may succeed later: true of a passed deadline and of a cancelled call, false
/// of an answer that stays.
///
/// Rust: `error::Error::retry`
#[no_mangle]
pub unsafe extern "C" fn m2v_error_may_retry(error: *const M2VError) -> bool {
    let of = |error: &M2VError| match &error.fault {
        Fault::Translator(error) => error.retry() == Retry::Later,
        _ => false,
    };
    // SAFETY: an error object, by the header.
    unsafe { read(error, false, of) }
}

/// What the input asked for that is refused, where the status is `M2VStatusUnsupported`; else
/// `M2VFeatureOther`.
///
/// Rust: `error::Unsupported.feature`
#[no_mangle]
pub unsafe extern "C" fn m2v_error_feature(error: *const M2VError) -> M2VFeature {
    let of = |error: &M2VError| match &error.fault {
        Fault::Translator(Error::Unsupported(error)) => feature(&error.feature),
        _ => 0,
    };
    // SAFETY: an error object, by the header.
    unsafe { read(error, 0, of) }
}

/// Which structure of the feature is refused, where the error says it, such as
/// `Access(..)`; else empty. For a log: the text is no interface.
///
/// Rust: `error::Unsupported.cause`
#[no_mangle]
pub unsafe extern "C" fn m2v_error_cause(error: *const M2VError) -> M2VString {
    // SAFETY: an error object, by the header.
    unsafe { read(error, M2VString::NONE, |error| M2VString::of(&error.cause)) }
}

/// The symbol the refusal names, where it names one; else empty.
///
/// Rust: `error::Unsupported.symbol`
#[no_mangle]
pub unsafe extern "C" fn m2v_error_symbol(error: *const M2VError) -> M2VString {
    // SAFETY: an error object, by the header.
    unsafe { read(error, M2VString::NONE, |error| M2VString::of(&error.symbol)) }
}

/// Where the refusal comes from: Metal's own rule, this library's gap or the device's lack.
///
/// Rust: `error::Error::basis`
#[no_mangle]
pub unsafe extern "C" fn m2v_error_basis(error: *const M2VError) -> M2VRefusalBasis {
    let of = |error: &M2VError| match &error.fault {
        Fault::Translator(error) => error.basis().map_or(0, |basis| refusal_basis(&basis)),
        _ => 0,
    };
    // SAFETY: an error object, by the header.
    unsafe { read(error, 0, of) }
}

/// How many alternatives would make the refused input translatable, each a list of what the device
/// would have to have enabled; 0 where no device's feature would.
///
/// Rust: `error::Unsupported.needs`
#[no_mangle]
pub unsafe extern "C" fn m2v_error_alternative_count(error: *const M2VError) -> usize {
    // SAFETY: an error object, by the header.
    unsafe { read(error, 0, |error| error.needs.len()) }
}

/// How many capabilities alternative `alternative` holds, all of which it needs.
#[no_mangle]
pub unsafe extern "C" fn m2v_error_need_count(error: *const M2VError, alternative: usize) -> usize {
    let of = |error: &M2VError| error.needs.get(alternative).map_or(0, Vec::len);
    // SAFETY: an error object, by the header.
    unsafe { read(error, 0, of) }
}

/// Capability `index` of an alternative: a feature by its member's name in Vulkan
/// (`shaderInt64`), an extension by its name (`VK_EXT_mesh_shader`), a limit, property or format in
/// words. Empty where there is none.
#[no_mangle]
pub unsafe extern "C" fn m2v_error_need(
    error: *const M2VError,
    alternative: usize,
    index: usize,
) -> M2VString {
    let of = |error: &M2VError| {
        let need = error.needs.get(alternative).and_then(|all| all.get(index));
        need.map_or(M2VString::NONE, |need| M2VString::of(need))
    };
    // SAFETY: an error object, by the header.
    unsafe { read(error, M2VString::NONE, of) }
}

/// Where an error lies in the input or the descriptor. A number that is not stated is `M2V_NONE`.
///
/// Rust: `error::Location`, `error::Location::in_function`, `error::Location::in_metadata`,
/// `error::Location::is_render_pipeline`, `error::Location::attachment`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VLocation {
    pub struct_size: u32,
    /// Which of the members below hold.
    pub kind: M2VLocationKind,
    /// The function, or the metadata's entry; empty where none is named.
    pub function: M2VString,
    /// The function's basic block.
    pub block: u32,
    /// The instruction in the block.
    pub instruction: u32,
    /// The metadata's argument.
    pub argument: u32,
    /// Which attachment of a render pipeline, `M2VAttachmentOther` where none.
    pub attachment: M2VAttachment,
    /// The colour attachment's index.
    pub color: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are null text and numbers.
unsafe impl Sized32 for M2VLocation {}

/// A number that is not stated.
pub const M2V_NONE: u32 = u32::MAX;

/// Writes where the error lies at `out`. `M2VStatusInvalidArgument` where the error names no place.
#[no_mangle]
pub unsafe extern "C" fn m2v_error_get_location(
    error: *const M2VError,
    out: *mut M2VLocation,
) -> M2VStatus {
    let run = || {
        // SAFETY: an error object, by the header.
        let error = unsafe { seen(error, "error") }?;
        let at = (error.fault.location())
            .ok_or_else(|| Fault::argument("the error names no location"))?;
        let mut location = M2VLocation {
            struct_size: 0,
            kind: M2V_LOCATION_KIND_OTHER,
            function: M2VString::of(&error.function),
            block: M2V_NONE,
            instruction: M2V_NONE,
            argument: M2V_NONE,
            attachment: 0,
            color: M2V_NONE,
        };
        if let Some((_, block, instruction)) = at.in_function() {
            location.kind = M2V_LOCATION_KIND_FUNCTION;
            location.block = block.unwrap_or(M2V_NONE);
            location.instruction = instruction.unwrap_or(M2V_NONE);
        } else if let Some((_, argument, _)) = at.in_metadata() {
            location.kind = M2V_LOCATION_KIND_METADATA;
            location.argument = argument.unwrap_or(M2V_NONE);
        } else if at.is_render_pipeline() {
            location.kind = M2V_LOCATION_KIND_RENDER_PIPELINE;
        }
        if let Some(of) = at.attachment() {
            location.attachment = attachment(&of);
            if let Attachment::Color(index) = of {
                location.color = index;
            }
        }
        // SAFETY: `out` is the caller's structure, by the header.
        unsafe { fill(out, location, "out") }
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Destroys the error. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_error_destroy(error: *mut M2VError) {
    // SAFETY: an error object not destroyed yet, by the header.
    unsafe { destroy(error) }
}
