//! The authored compile census: every committed authored case compiled without a device, with the
//! requests the engine executor builds for it, on each profile of a committed list, and
//! compared with the committed expectations.
//!
//! The plain translation census translates each row with no constants and no linked functions,
//! so a product change that breaks an authored case's own inputs (its constants, linked modules,
//! bind shape, dispatch, companion stage, or replay templates) passed it; only a device run
//! translated those inputs, and a case's committed device rows went stale instead of failing. This
//! census closes that gap:
//!
//! - **The request.** A case is admitted and prepared by the executor's own device-free half
//!   (`engine::prepare_compile`: its run's preparation, except that an object or mesh case whose
//!   function declares threadgroup memory, whose state the runtime refuses at its creation, is
//!   prepared to compile it), and the one pipeline a run compiles before it reads device output,
//!   the case's own, comes from `engine::case_compile`, compiled as the runtime compiles it: a
//!   kernel for its dispatch's threadgroup size under its stage-input descriptor, as the module
//!   the runtime runs for the case's own dispatch (a kernel that does not observe its threadgroup
//!   partition as its partial-threadgroups variant, which the runtime runs alone for every
//!   dispatch; one that does as its plain module for a whole grid, and as that variant for a
//!   `dispatchThreads` grid that is not a whole number of threadgroups, as the runtime's
//!   `Dispatch::partial_threadgroups` decides it), a draw through no binding plan's variant. A
//!   kernel lowers under the inputs the runtime's state makes it under
//!   (`variants::compile_kernel`): its descriptor's, its constant-space arguments read through
//!   uniform buffers on a profile that binds them so (`DeviceProfile::binds_constant_buffers`),
//!   narrowed to the stage-input attributes it reads. The inputs a dispatch's bindings add (an
//!   sRGB texture's twin, a buffer bound below its argument's alignment, a 4:2:2 or two-plane
//!   texture, a constant-space slot no uniform range holds), at which the state lowers a variant,
//!   are not covered: they stay at a state's defaults, as `candidate::engine::variants` lists. A
//!   kernel case also compiles its partial-threadgroups variant
//!   (`CaseCompile::compile_partial_threadgroups`), which the runtime makes with every kernel's
//!   state, whatever the case dispatches, and runs for a `dispatchThreads` grid that is not a
//!   whole number of threadgroups: for a kernel that observes its partition, on emulated
//!   simdgroups where the case's threadgroup ends in a partial simdgroup of the variant, as the
//!   runtime chooses; for one that does not, or a case whose own grid is ragged, the module its
//!   case row compiles, compiled again (two compiles of one module, one outcome and digest on both
//!   rows). Its outcome is a row of its own ([`Form::PartialThreadgroups`]), so a variant the
//!   translator refuses as `PartialThreadgroups` never changes the cell of a case whose own grid
//!   is whole.
//!   Each compile runs in a compile worker (the 20-s and 500-MiB per-attempt ceilings, a
//!   process-group kill).
//! - **The bounds.** Each case is admitted, prepared, and compiled in its own case worker
//!   ([`CaseWorkers`]) under the 500-MiB ceiling, so the census's process holds only the
//!   committed cases and their cells; `jobs` cases run at once, each case's compiles one at a time.
//!   A case worker reads private sources by the byte ranges the census's index records
//!   (`source::use_source_index`), and parses a whole shard only for a source the index does not
//!   locate; the report counts both.
//! - **The profiles.** The profiles of the expectation file's header, each a committed profile
//!   as the runtime's device describes it (`engine::runtime_description`: read at the runtime's
//!   Vulkan version, restricted to what the runtime enables of it), derived under the default
//!   policy as every census row is. A device run compiles for the opened device, restricted to
//!   what the executor enables, which is the same set.
//! - **The baseline.** The committed expectation file ([`EXPECTATIONS`] under the corpus root):
//!   one line per case, and one more per kernel case for its partial-threadgroups variant
//!   ([`Row`]), each with its cell on each profile ([`Cell`]): `compiled` or the executor's
//!   stable refusal label (`NotSupported::outcome`). A run fails on any failure (an internal
//!   error, a worker stop, a case that does not check or map) and on any difference from the
//!   file: a compiled row refused, a refusal label changed, a refused row compiled, a new row, a
//!   removed row. `--bless` rewrites the file and prints the same differences; it never writes a
//!   failure. `--bless-additions` ([`Mode::BlessAdditions`], what each train's gate runs) fails as
//!   a check does on any failure and on any changed cell of a row and profile the file already
//!   holds, and otherwise writes the file with new rows and every C3 venue's missing profiles
//!   added and removed rows dropped: a new row has no baseline to flip from, and a removed row
//!   cannot regress.
//! - **The layoutless trace.** The census checks the case checker's layoutless trace
//!   (`executor_contract::layoutless_handles`) against the translator on the cases it compiles. A
//!   case whose entry reads a handle out of a buffer that binds no argument buffer (the trace's
//!   family) reached its compile only where the checker raised no `layoutless_buffer_handle`; a
//!   row of it the translator refuses for a cause the trace exists to predict
//!   (`worker::compile::handle_cause`: a pointer cell, or an argument-buffer cause but
//!   `HeapFeatures`) fails as an under-raise ([`FailureClass::UnderRaise`]), its key the cause.
//!   A case the checker refuses for `layoutless_buffer_handle` alone keeps that refusal as its
//!   cell, and is probed (`engine::prepare_compile` sets the requirement aside): its own row,
//!   with no partial-threadgroups variant, compiled on each profile in order up to the first where
//!   it does not compile, each compile in a compile worker. One that compiles on every profile is
//!   an over-raise, reported (`authored-compile-over-raise` and the summary's `over_raises`),
//!   never failing the run. The probe is cached with its cell. The check covers the committed
//!   authored cases alone: a corpus row no case authors is never compiled here.
//! - **The cache.** A table of the index holds each case's cell on each profile, with its
//!   partial-threadgroups variant's, under the census key ([`profile_key`]): the plain census's
//!   per-profile key (the product sources, `SEMANTICS_VERSION`, the profile's stem and
//!   fingerprint, the tools), the executor's ABI (which covers how it builds requests), the
//!   checker that admits a case to be compiled (this crate's sources), and
//!   [`AUTHORED_COMPILE_CENSUS_VERSION`]. A case's id is content-addressed over its manifest (its
//!   AIR, linked modules, and templates by hash), so selection reads only the committed case
//!   shards and the table: a warm rerun admits, reads, and compiles nothing. Failures are never
//!   cached.

use crate::candidate::engine::artifact::CaseArtifact;
use crate::candidate::engine::{
    case_compile, prepare_compile, CompileFailure, PreparedCase, ENGINE_EXECUTOR_ABI,
};
use crate::case::AuthoredCase;
use crate::check::admission::{admit, ExecutionRequest, ExecutorError, NotSupported};
use crate::engine::bounded_detail;
use crate::executor_contract::layoutless_handles::layoutless_handles;
use crate::gpu::DeviceType;
use crate::pool::parallel;
use crate::requirement::ToolingRequirement;
use crate::source::SourceReads;
use crate::store::CorpusStore;
use crate::translation_audit::CensusKey;
use crate::worker::compile::{CompileWorker, NotCompiled, WorkerDevice};
use crate::worker::{run_json_within, Measured};
use metal2vulkan::device::DeviceDescription;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

/// The census's own version. It stands for everything under `validation/` that can change a
/// recorded cell and that neither the product's census key nor the executor's ABI covers: which
/// compiles a cell is made of and in which order, how their results are classified into an outcome,
/// and which outcomes are recorded. Bump it with any change to one of those.
///
/// 1: the first census. 2: each recorded cell holds its uncovered count (pipelines the census does
///    not compile), which the expectation file records and a run compares.
/// 3: each recorded cell holds the digest of what a run of its case executes there,
///    which the expectation file records on the C3 venues' profiles, at the build its
///    `artifacts_at` line names.
/// 4: a case the runtime runs compiles its own pipeline although the executor's context does not
///    replay its templates, each executed command buffer uncovered (`engine::case_compiles`).
/// 5: an object or mesh case compiles its mesh render pipeline, where it was refused
///    (`engine::mesh::mesh_request`).
/// 6: an object or mesh case whose only stop is that the executor draws no mesh render pipeline
///    (`mesh_render_pipeline`) compiles it, where the run's preparation refuses it
///    (`engine::prepare_compile`).
/// 7: a cell holds no uncovered count: a run compiles only its case's own pipeline
///    (`engine::case_compile`).
/// 8: a case's pipeline compiles as the runtime compiles it (`engine::case_compile`): a kernel
///    under the module its dispatch's threadgroup size chooses (`variants::compile_kernel`), a
///    draw or mesh draw with no binding plan's variant.
/// 9: a kernel case with an explicit imageblock compiles at the size its run sets
///    (`ComputeCommandEncoder::set_imageblock_size`), where it was refused as `KernelImageblock`.
/// 10: a kernel case with stage inputs of a fixed stride compiles under its stage-input descriptor
///    (`PipelineRequest::Kernel::stage_input`), where it was refused as `kernel_stage_input`; one
///    of a dynamic stride is refused as `dynamic_stage_in_stride`.
/// 11: a case that binds a texture of a format with no bicubic treatment at a slot its function
///    samples through a bicubic constexpr sampler is refused as `bicubic_texels`, where it
///    compiled.
/// 12: a kernel case also compiles its partial-threadgroups variant
///    (`CaseCompile::compile_partial_threadgroups`), recorded on a row of its own
///    ([`Form::PartialThreadgroups`]), and a recorded cell holds the variant's outcome and digest.
/// 13: a kernel's pipeline descriptor carries its stage-input descriptor, so a stage-input kernel
///    case compiles where it was refused as `needs_input:StageInputDescriptor`; a kernel that does
///    not observe its threadgroup partition compiles its partial-threadgroups variant, which the
///    runtime runs alone, on its case row too (`variants::compile_kernel`), where that row
///    compiled the plain module the runtime never makes for it.
/// 14: a kernel lowers under the inputs the runtime's state lowers it under
///    (`variants::compile_kernel`): its constant-space arguments read through uniform buffers on a
///    profile that binds them so (`LoweringInputs::uniform_constant_buffers`), where it read them
///    through storage buffers, and its stage-input descriptor narrowed to the attributes it reads
///    (`Device::kernel_inputs_read`), where it lowered under the whole descriptor.
/// 15: a kernel case's own row compiles the module the runtime runs for the case's own dispatch:
///    for a kernel that observes its threadgroup partition and a `dispatchThreads` grid that is
///    not a whole number of threadgroups (`metal2vulkan_runtime::Dispatch::partial_threadgroups`),
///    its partial-threadgroups variant, the module its variant row compiles, where the case row
///    compiled the plain module the case's run never executes (`engine::kernel_request`).
/// 16: the case checker raises `layoutless_buffer_handle`'s thread-memory reason per alloca, and
///    only where a value read out of a plain buffer reaches that alloca (the buffer's own address
///    stored there is none), and follows a defined callee's result into its returns, so a case
///    whose thread struct holds its constant buffers' addresses beside its texture parameters is
///    admitted and compiles, where it failed the check.
/// 17: a row of a case in the layoutless trace's family that the translator refuses for a cause
///    the trace exists to predict fails as an under-raise, where it was a refused cell; a case
///    whose only stop is `layoutless_buffer_handle` records its probe beside that refusal.
pub const AUTHORED_COMPILE_CENSUS_VERSION: u32 = 17;

/// The expectation file's name under the corpus root (`validation/corpus`).
pub const EXPECTATIONS: &str = "authored-compile.tsv";

/// The index table of recorded cells.
const TABLE: &str = "authored_compile_census";

/// Cells written to the index per transaction.
const CACHE_BATCH: usize = 256;

/// The expectation file of the corpus at `root`.
pub fn expectations_path(root: &Path) -> PathBuf {
    root.join(EXPECTATIONS)
}

/// A committed profile the census compiles for, by its stem.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProfileStem {
    /// The committed profile's stem (`validation/profiles/<stem>.json`).
    pub stem: String,
}

impl ProfileStem {
    /// The label the expectation file's header and the report name it by: its stem.
    pub fn label(&self) -> String {
        self.stem.clone()
    }

    /// The profile `label` names.
    pub fn parse(label: &str) -> Result<ProfileStem, String> {
        if label.is_empty() || label.contains(|c: char| c.is_whitespace() || c == '+') {
            return Err(format!(
                "{label:?} names no profile (a committed profile's stem)"
            ));
        }
        Ok(ProfileStem { stem: label.into() })
    }
}

/// A profile the census compiles for: the device a compile worker rebuilds, and the census key
/// its cells are recorded under ([`profile_key`]).
pub struct CensusProfile {
    pub profile: ProfileStem,
    pub device: WorkerDevice,
    pub key: String,
}

impl CensusProfile {
    /// The committed profile `profile` as the runtime's device describes it.
    pub fn load(profile: &ProfileStem) -> Result<CensusProfile, String> {
        let description = crate::engine::runtime_description(&profile.stem)?;
        let device = WorkerDevice::new(description)
            .map_err(|error| format!("{}: {error}", profile.label()))?;
        let key = profile_key(&CensusKey::engine(
            &profile.label(),
            device.device().profile(),
        ));
        Ok(CensusProfile {
            profile: profile.clone(),
            device,
            key,
        })
    }
}

/// The key a profile's cells are recorded under: SHA-256 over a domain tag, the plain census's key
/// for the profile (`census`), the executor's ABI, the checker that admits a case (this build of
/// this crate, `METAL2VULKAN_VALIDATION_FINGERPRINT`), and [`AUTHORED_COMPILE_CENSUS_VERSION`],
/// each length-prefixed.
pub fn profile_key(census: &CensusKey) -> String {
    profile_key_under(census, CHECKER)
}

/// The code that checks a case before the census compiles it: this crate, every source of it, as
/// for the facts a case's check derives (`c3::reference::CASE_FACTS_ABI`), since the check reaches
/// through most of this crate. Only a case that checks is compiled, and a cached cell is not
/// checked again, so a cell one checker recorded is not read under another, which may refuse the
/// case.
const CHECKER: &str = env!("METAL2VULKAN_VALIDATION_FINGERPRINT");

/// [`profile_key`] with the checker `checker` in place of this build's ([`CHECKER`]).
fn profile_key_under(census: &CensusKey, checker: &str) -> String {
    let mut bytes = Vec::new();
    for field in [
        b"metal2vulkan-authored-compile-census-key".as_slice(),
        census.fingerprint().as_bytes(),
        ENGINE_EXECUTOR_ABI.as_bytes(),
        checker.as_bytes(),
        &AUTHORED_COMPILE_CENSUS_VERSION.to_le_bytes(),
    ] {
        bytes.extend_from_slice(&(field.len() as u64).to_le_bytes());
        bytes.extend_from_slice(field);
    }
    crate::hash::sha256_bytes(&bytes)
}

/// A case's outcome on one profile, as the expectation file writes it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CellOutcome {
    /// Every pipeline the census compiles for the case compiled.
    Compiled,
    /// The executor's stable refusal label (`NotSupported::outcome`, `ExecutionRefused::outcome`)
    /// of the first refusal. A label holds words and spaces (a product refusal's key names its
    /// feature and the capability it needs, e.g. `not_supported{device_capability_missing:Format
    /// needs Format { format: VK_FORMAT_R16_UINT, usage: StorageImage }}`); the census builds one
    /// only through [`CellOutcome::refused`], so the expectation file and the cache can hold it.
    Refused(String),
}

impl CellOutcome {
    const COMPILED: &'static str = "compiled";

    /// The cell's text.
    pub fn as_str(&self) -> &str {
        match self {
            CellOutcome::Compiled => Self::COMPILED,
            CellOutcome::Refused(label) => label,
        }
    }

    /// The refusal `label`, when a cell of the expectation file (a tab-separated line) and the
    /// cache can hold it and read it back as itself: not empty, not `compiled`, no control
    /// character (a tab, a line break), no space at either end, and no last word that starts
    /// with `artifact=` (a cell's artifact digest, [`Cell`]).
    pub fn refused(label: String) -> Result<CellOutcome, String> {
        let last_word = label.rsplit(' ').next().unwrap_or_default();
        if label.is_empty()
            || label == Self::COMPILED
            || label.contains(char::is_control)
            || label.trim() != label
            || last_word.starts_with(Cell::ARTIFACT)
        {
            return Err(format!("{label:?} is not a refusal label a cell can hold"));
        }
        Ok(CellOutcome::Refused(label))
    }

    /// The outcome a cell's text states: `compiled`, or a refusal label
    /// ([`CellOutcome::refused`]).
    pub fn parse(cell: &str) -> Result<CellOutcome, String> {
        if cell == Self::COMPILED {
            Ok(CellOutcome::Compiled)
        } else {
            CellOutcome::refused(cell.into()).map_err(|_| format!("{cell:?} is not an outcome"))
        }
    }
}

/// A case's cell on one profile, as the expectation file records it: its outcome, and, on a C3
/// venue's profile, the digest of what a run of the case executes there
/// ([`CellResult::artifact`]): for a compiled case. A cell whose outcome changed is a
/// [`Difference::Changed`], and so is one whose digest changed at the build the file's digests
/// were computed at ([`ArtifactBuild`]).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cell {
    pub outcome: CellOutcome,
    pub artifact: Option<String>,
}

impl Cell {
    /// The start of the word after `compiled` that states the artifact digest.
    const ARTIFACT: &'static str = "artifact=";

    /// A cell with no artifact digest.
    pub fn bare(outcome: CellOutcome) -> Cell {
        Cell {
            outcome,
            artifact: None,
        }
    }

    /// The cell's text: its outcome, then ` artifact=SHA256` when it has a digest.
    pub fn text(&self) -> String {
        match &self.artifact {
            None => self.outcome.as_str().to_string(),
            Some(artifact) => format!("{} {}{artifact}", self.outcome.as_str(), Self::ARTIFACT),
        }
    }

    /// The cell a cell's text states: an outcome ([`CellOutcome::parse`]), and, after `compiled`,
    /// a last word `artifact=SHA256` for a lowercase SHA-256, or none.
    pub fn parse(cell: &str) -> Result<Cell, String> {
        let Some((outcome, word)) = cell.rsplit_once(' ') else {
            return Ok(Cell::bare(CellOutcome::parse(cell)?));
        };
        let Some(artifact) = word.strip_prefix(Self::ARTIFACT) else {
            return Ok(Cell::bare(CellOutcome::parse(cell)?));
        };
        crate::observation::validate_hash("the artifact digest", artifact)
            .map_err(|why| format!("{cell:?}: {why}"))?;
        if outcome != CellOutcome::COMPILED {
            return Err(format!("{cell:?} states a digest of no compiled case"));
        }
        Ok(Cell {
            outcome: CellOutcome::Compiled,
            artifact: Some(artifact.into()),
        })
    }

    /// The cell of `outcome`, keeping `artifact` only where a cell holds one: on a profile that
    /// records digests (`digested`), for a compiled case.
    fn of(outcome: CellOutcome, artifact: Option<String>, digested: bool) -> Cell {
        let holds = digested && outcome == CellOutcome::Compiled;
        Cell {
            outcome,
            artifact: artifact.filter(|_| holds),
        }
    }

    /// Whether `self` and `other` state the same outcome, whatever their artifact digests.
    fn same_outcome(&self, other: &Cell) -> bool {
        self.outcome == other.outcome
    }

    /// This cell, when [`Cell::parse`] reads its text back as itself.
    fn holdable(&self) -> Result<&Cell, String> {
        match Cell::parse(&self.text()) {
            Ok(read) if read == *self => Ok(self),
            Ok(_) => Err(format!("{:?} reads back as another cell", self.text())),
            Err(error) => Err(error),
        }
    }
}

/// What a row of the expectation file records of its case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Form {
    /// The case's own pipeline, compiled as its run compiles it (`engine::case_compile`).
    Case,
    /// A kernel case's partial-threadgroups variant
    /// (`CaseCompile::compile_partial_threadgroups`), which the runtime makes with the kernel's
    /// state.
    PartialThreadgroups,
}

impl Form {
    /// What follows the case id in a row of this form: nothing for the case's own.
    fn suffix(self) -> &'static str {
        match self {
            Form::Case => "",
            Form::PartialThreadgroups => "/partial_threadgroups",
        }
    }
}

/// A row of the expectation file: a committed case, by its id, and the form of it whose cells
/// the row holds. Rows order by case, the case's own first.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Row {
    pub case_id: String,
    pub form: Form,
}

impl Row {
    /// The row of case `case_id`'s own pipeline.
    pub fn case(case_id: impl Into<String>) -> Row {
        Row {
            case_id: case_id.into(),
            form: Form::Case,
        }
    }

    /// The row of kernel case `case_id`'s partial-threadgroups variant.
    pub fn partial_threadgroups(case_id: impl Into<String>) -> Row {
        Row {
            case_id: case_id.into(),
            form: Form::PartialThreadgroups,
        }
    }

    /// The row a first field names: a lowercase SHA-256 case id, alone or followed by
    /// `/partial_threadgroups`.
    pub fn parse(field: &str) -> Result<Row, String> {
        let (case_id, form) = match field.split_once('/') {
            None => (field, Form::Case),
            Some((case_id, "partial_threadgroups")) => (case_id, Form::PartialThreadgroups),
            Some(_) => return Err(format!("{field:?} names no row")),
        };
        crate::observation::validate_hash("case_id", case_id)?;
        Ok(Row {
            case_id: case_id.into(),
            form,
        })
    }
}

/// The row's first field: the case id, then `/partial_threadgroups` for the variant's row.
impl std::fmt::Display for Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.case_id, self.form.suffix())
    }
}

/// What kind of failure a cell is: never an outcome, never cached, never blessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FailureClass {
    /// The product failed (a typed defect outcome: an internal error, a panic, an exhausted
    /// in-process budget).
    Internal,
    /// The compile worker's boundary stopped the compile (the deadline, the memory limit, a
    /// crashed worker, an artifact that does not decode).
    WorkerStop,
    /// The case did not check against its source or map onto the executor (or its manifest's id
    /// is not its content's).
    Case,
    /// The tool failed around a compile (inputs it does not build, tables that do not encode).
    Tool,
    /// The case checker's layoutless trace under-raised: the case is in its family, the checker
    /// raised no `layoutless_buffer_handle`, and the translator refused the row for a cause the
    /// trace exists to predict ([`CellResult::handle_cause`]), which the failure's key names.
    UnderRaise,
}

impl FailureClass {
    pub fn as_str(self) -> &'static str {
        match self {
            FailureClass::Internal => "internal",
            FailureClass::WorkerStop => "worker_stop",
            FailureClass::Case => "case",
            FailureClass::Tool => "tool",
            FailureClass::UnderRaise => "under_raise",
        }
    }
}

/// A cell that is a failure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellFailure {
    pub class: FailureClass,
    /// The typed outcome key, where there is one (`engine::Outcome::key`).
    pub key: String,
    pub detail: String,
}

/// What the compiles of one case on one profile measured: summed and peak.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cost {
    /// Every compile's time, from preparing its input through decoding its artifact.
    pub elapsed: Duration,
    /// The slowest compile's time.
    pub slowest: Duration,
    /// The largest sampled process-group memory of a compile worker.
    pub peak_resident_bytes: Option<u64>,
    /// The largest counting-allocator peak a compile worker reported.
    pub allocator_peak_bytes: Option<u64>,
}

impl Cost {
    /// Add `other`'s compiles: their time summed, the slowest and the peaks the larger.
    fn merge(&mut self, other: &Cost) {
        self.elapsed += other.elapsed;
        self.slowest = self.slowest.max(other.slowest);
        self.peak_resident_bytes = self.peak_resident_bytes.max(other.peak_resident_bytes);
        self.allocator_peak_bytes = self.allocator_peak_bytes.max(other.allocator_peak_bytes);
    }

    fn add(&mut self, measured: Option<&Measured>) {
        let Some(measured) = measured else {
            return;
        };
        self.elapsed += measured.elapsed;
        self.slowest = self.slowest.max(measured.elapsed);
        self.peak_resident_bytes = self.peak_resident_bytes.max(measured.peak_resident_bytes);
        self.allocator_peak_bytes = self.allocator_peak_bytes.max(measured.allocator_peak_bytes);
    }
}

/// One case compiled on one profile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellResult {
    pub outcome: Result<CellOutcome, CellFailure>,
    /// The compiles run (a failure stops the cell at its compile, as it stops the executor).
    pub compiles: usize,
    pub cost: Cost,
    /// The digest of what a run of the case executes on the profile, as the executor records
    /// it (`candidate::engine::artifact`): for a case that compiled, `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
    /// The kernel case's partial-threadgroups variant on the profile, its own result
    /// ([`Form::PartialThreadgroups`], holding no variant of its own), with its own compiles,
    /// cost and digest (the variant's, computed as the case's is); `None` for a case with none: a
    /// draw, or a case decided before its compile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<Box<CellResult>>,
    /// The cause of the row's refusal, by name, where it is one the case checker's layoutless
    /// trace exists to predict (`worker::compile::handle_cause`): `None` for any other outcome.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle_cause: Option<String>,
    /// For a case the checker refuses for `layoutless_buffer_handle` alone, whether its own row
    /// compiles on the profile with that requirement set aside (the census's probe): `None` for
    /// any other case, and for a profile the probe did not reach.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<bool>,
}

impl CellResult {
    /// A cell decided before any compile.
    fn decided(outcome: Result<CellOutcome, CellFailure>) -> CellResult {
        CellResult {
            outcome,
            compiles: 0,
            cost: Cost::default(),
            artifact: None,
            variant: None,
            handle_cause: None,
            probe: None,
        }
    }

    /// The result of each row of the case on the profile, the case's own first.
    fn rows(&self) -> impl Iterator<Item = (Form, &CellResult)> {
        std::iter::once((Form::Case, self))
            .chain((self.variant.as_deref()).map(|variant| (Form::PartialThreadgroups, variant)))
    }
}

/// What compiling one case came to: a cell per profile, whether the case is in the layoutless
/// trace's family ([`CaseCells::family`]), what the parent measured around the case worker that
/// compiled it, and how that worker found the private sources it read (`None` for a compiler that
/// runs no case worker, or a worker that reported nothing).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaseResult {
    pub cells: Vec<CellResult>,
    pub family: bool,
    pub worker: Option<Measured>,
    pub sources: Option<SourceReads>,
}

/// One case's cells, one per profile, and whether its entry reads a texture or sampler handle out
/// of a buffer that binds no argument buffer (the layoutless trace's family,
/// `executor_contract::layoutless_handles::LayoutlessHandles::family`): `false` for a case that
/// does not check.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaseCells {
    pub cells: Vec<CellResult>,
    pub family: bool,
}

/// What compiles a case on profiles: a case worker per case ([`CaseWorkers`], the census's),
/// the compile workers from this process ([`WorkerCompiler`], what a case worker runs), or a
/// test's.
pub trait CaseCompiler: Sync {
    /// `case` compiled on each of `profiles`, one cell per profile, in order.
    fn compile(&self, case: &AuthoredCase, profiles: &[&CensusProfile]) -> CaseResult;
}

/// The executor's admission and compile preparation ([`prepare_compile`]) of `case` over the
/// corpus at `root`, then the pipeline [`case_compile`] plans for each of `devices`, each in a
/// compile worker of `worker`: one cell per device, in order, and whether the case is in the
/// layoutless trace's family.
pub fn compile_case(
    root: &Path,
    worker: &CompileWorker,
    case: &AuthoredCase,
    devices: &[&WorkerDevice],
) -> CaseCells {
    // The device type is the admission's only device input, and the engine is refused on
    // neither.
    let device = DeviceType::Cpu;
    let admitted = admit(
        root,
        case.clone(),
        ExecutionRequest::EngineCandidate { device },
    );
    let family = admitted.as_ref().is_ok_and(|admitted| {
        let primary = &admitted.checked().primary;
        layoutless_handles(primary.entry_ll(), &primary.reflection).family
    });
    let cells = match admitted.and_then(|admitted| prepare_compile(device, admitted)) {
        Ok(prepared) if prepared.layoutless_raised() => probe_raised(&prepared, worker, devices),
        Ok(prepared) => devices
            .iter()
            .map(|device| compile_prepared(&prepared, worker, device))
            .collect(),
        Err(error) => {
            let outcome = executor_outcome(error, FailureClass::Case);
            devices
                .iter()
                .map(|_| CellResult::decided(outcome.clone()))
                .collect()
        }
    };
    CaseCells { cells, family }
}

/// The cells of `prepared`, a case the checker refuses for `layoutless_buffer_handle` alone
/// (`PreparedCase::layoutless_raised`), on `devices`: each the requirement's refusal, as a run's
/// preparation refuses it, with the probe ([`CellResult::probe`]): the case's own row compiled on
/// each device in order with the requirement set aside, up to the first where it does not compile.
/// No partial-threadgroups variant is compiled and no digest kept: the probe asks only whether
/// the translator lowers what the trace raised.
fn probe_raised(
    prepared: &PreparedCase,
    worker: &CompileWorker,
    devices: &[&WorkerDevice],
) -> Vec<CellResult> {
    let raised = BTreeSet::from([ToolingRequirement::LayoutlessBufferHandle]);
    let refused = executor_outcome(
        ExecutorError::NotSupported(NotSupported::Requirements(raised)),
        FailureClass::Case,
    );
    let planned = case_compile(prepared).ok();
    let mut compiling = planned.is_some();
    devices
        .iter()
        .map(|device| {
            let mut cell = CellResult::decided(refused.clone());
            if let (true, Some(planned)) = (compiling, &planned) {
                let mut artifact = CaseArtifact::default();
                let (result, measured) = planned.compile(worker, device, &mut artifact);
                cell.compiles = 1;
                cell.cost.add(measured.as_ref());
                compiling = result.is_ok();
                cell.probe = Some(compiling);
            }
            cell
        })
        .collect()
}

/// [`compile_case`] in this process: what a case worker runs, and a test's compiler.
pub struct WorkerCompiler {
    pub root: PathBuf,
    pub worker: CompileWorker,
}

impl CaseCompiler for WorkerCompiler {
    fn compile(&self, case: &AuthoredCase, profiles: &[&CensusProfile]) -> CaseResult {
        let devices = profiles
            .iter()
            .map(|profile| &profile.device)
            .collect::<Vec<_>>();
        let CaseCells { cells, family } = compile_case(&self.root, &self.worker, case, &devices);
        CaseResult {
            cells,
            family,
            worker: None,
            sources: None,
        }
    }
}

/// The first argument that starts a validation binary as the census's case worker.
pub const CASE_WORKER_ARG: &str = "--authored-compile-case-worker";

/// The census's compiler: each case in its own case worker, a child of `program` (a validation
/// binary that calls [`serve_if_requested`] first in `main` and serves the compile worker), which
/// runs [`compile_case`] over the corpus at `root`, reading private sources by the byte ranges the
/// index at `index` records (`source::use_source_index`). The case's admission, its sources, its linked
/// modules, its templates, and its compile inputs live in that child, under the 500-MiB ceiling
/// (its process group's memory and its counting allocator), and go with it; the census's process
/// holds the committed cases and the cells, whatever the cases' sizes. The child's wall ceiling is
/// a safety rail of [`CaseWorkers::deadline`]: each compile in it has its own 20-s ceiling.
pub struct CaseWorkers {
    pub root: PathBuf,
    pub index: PathBuf,
    pub program: PathBuf,
}

impl CaseWorkers {
    /// The case worker's wall ceiling on `profiles` profiles: the 20-s ceiling for the case's
    /// admission, and twice it for each of a profile's two compiles (the case's own and its
    /// partial-threadgroups variant).
    pub fn deadline(profiles: usize) -> Duration {
        crate::worker::DEADLINE * (1 + 4 * profiles as u32)
    }
}

/// A case worker's input, as the parent writes it: the corpus, the index whose source locations
/// it reads, the case, and each profile's description and policy, from which the child
/// rebuilds the same `Device`.
#[derive(Serialize)]
struct CaseInput<'a> {
    root: &'a Path,
    index: &'a Path,
    case: &'a AuthoredCase,
    profiles: Vec<&'a DeviceDescription>,
}

/// A case worker's input, as it reads it.
#[derive(Deserialize)]
struct CaseInputOwned {
    root: PathBuf,
    index: PathBuf,
    case: AuthoredCase,
    profiles: Vec<DeviceDescription>,
}

/// A case worker's report: its cells and family, and how it found the private sources it read.
#[derive(Serialize, Deserialize)]
struct CaseOutput {
    case: CaseCells,
    sources: SourceReads,
}

impl CaseCompiler for CaseWorkers {
    fn compile(&self, case: &AuthoredCase, profiles: &[&CensusProfile]) -> CaseResult {
        let mut command = Command::new(&self.program);
        command.arg(CASE_WORKER_ARG);
        let input = CaseInput {
            root: &self.root,
            index: &self.index,
            case,
            profiles: profiles
                .iter()
                .map(|profile| profile.device.description())
                .collect(),
        };
        let run = run_json_within::<CaseOutput>(
            command,
            "authored-compile-case",
            CaseWorkers::deadline(profiles.len()),
            |file| {
                serde_json::to_writer(std::io::BufWriter::new(file), &input)
                    .map_err(|error| format!("encode the case worker's input: {error}"))
            },
        );
        let stopped = |key: String, detail: String, worker: Option<Measured>| CaseResult {
            family: false,
            cells: profiles
                .iter()
                .map(|_| {
                    CellResult::decided(Err(CellFailure {
                        class: FailureClass::WorkerStop,
                        key: key.clone(),
                        detail: detail.clone(),
                    }))
                })
                .collect(),
            worker,
            sources: None,
        };
        match run {
            Ok(run) if run.result.case.cells.len() == profiles.len() => {
                let worker = Some(run.measured());
                CaseResult {
                    cells: run.result.case.cells,
                    family: run.result.case.family,
                    worker,
                    sources: Some(run.result.sources),
                }
            }
            Ok(run) => stopped(
                "case_worker".into(),
                format!(
                    "the case worker returned {} cells for {} profiles",
                    run.result.case.cells.len(),
                    profiles.len()
                ),
                Some(run.measured()),
            ),
            Err(stop) => stopped(
                stop.outcome().key(),
                bounded_detail(&format!("the case worker: {}", stop.message())),
                stop.measured(),
            ),
        }
    }
}

/// Serve the census's case worker when this process was started as one ([`CASE_WORKER_ARG`]):
/// read the case, its corpus, the census's index, and the profiles' descriptions from stdin,
/// read private sources through that index's locations (`source::use_source_index`), run
/// [`compile_case`] with this executable as the compile worker, report the cells and how the
/// sources were read, and exit.
/// Every binary that runs the census calls this first in `main`, and installs the counting
/// allocator.
pub fn serve_if_requested() {
    if std::env::args_os().nth(1).as_deref() != Some(std::ffi::OsStr::new(CASE_WORKER_ARG)) {
        return;
    }
    std::process::exit(crate::worker::serve_process(
        "authored compile case worker",
        crate::worker::alloc::installed(),
        |input, _started| {
            let input: CaseInputOwned = serde_json::from_slice(input)
                .map_err(|error| format!("decode the case worker's input: {error}"))?;
            crate::source::use_source_index(input.index)?;
            let worker = CompileWorker::current()?;
            let devices = input
                .profiles
                .into_iter()
                .map(|description| {
                    WorkerDevice::new(description).map_err(|error| error.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let devices = devices.iter().collect::<Vec<_>>();
            let case = compile_case(&input.root, &worker, &input.case, &devices);
            Ok(CaseOutput {
                case,
                sources: crate::source::source_reads(),
            })
        },
    ))
}

/// `prepared` compiled on `device`: the pipeline of [`case_compile`], and the digest of what a run
/// there executes when it compiled, as the executor's run records it; then, for a kernel, its
/// partial-threadgroups variant (`CaseCompile::compile_partial_threadgroups`) and its digest,
/// whatever the case's own compile came to, as the runtime makes the variant with the state.
pub fn compile_prepared(
    prepared: &PreparedCase,
    worker: &CompileWorker,
    device: &WorkerDevice,
) -> CellResult {
    let planned = match case_compile(prepared) {
        Ok(planned) => planned,
        Err(error) => return CellResult::decided(executor_outcome(error, FailureClass::Case)),
    };
    let compiled = |(result, measured): (Result<(), CompileFailure>, Option<Measured>),
                    artifact: CaseArtifact| {
        let mut cell = CellResult {
            outcome: Ok(CellOutcome::Compiled),
            compiles: 1,
            cost: Cost::default(),
            artifact: None,
            variant: None,
            handle_cause: None,
            probe: None,
        };
        cell.cost.add(measured.as_ref());
        match result {
            Ok(()) => cell.artifact = artifact.sha256(),
            Err(failure) => {
                if let CompileFailure::NotCompiled(NotCompiled::Product { handle_cause, .. }) =
                    &failure
                {
                    cell.handle_cause = handle_cause.clone();
                }
                cell.outcome = compile_outcome(failure);
            }
        }
        cell
    };
    let mut artifact = CaseArtifact::default();
    let mut cell = compiled(planned.compile(worker, device, &mut artifact), artifact);
    let mut artifact = CaseArtifact::default();
    cell.variant = (planned.compile_partial_threadgroups(worker, device, &mut artifact))
        .map(|attempt| Box::new(compiled(attempt, artifact)));
    cell
}

/// The outcome an executor error is: a typed refusal's label, or a failure of `class`.
fn executor_outcome(error: ExecutorError, class: FailureClass) -> Result<CellOutcome, CellFailure> {
    match error {
        ExecutorError::NotSupported(not_supported) => refusal(not_supported.outcome()),
        ExecutorError::Refused(refused) => refusal(refused.outcome().into()),
        ExecutorError::Failed(detail) => Err(CellFailure {
            class,
            key: "failed".into(),
            detail: bounded_detail(&detail),
        }),
        other => Err(CellFailure {
            class,
            key: "failed".into(),
            detail: bounded_detail(&other.to_string()),
        }),
    }
}

/// The outcome a compile's failure is, classified as the executor classifies it
/// (`ExecutorError::from`): a product outcome that is a defect fails, any other refuses with its
/// label; a stop at the worker boundary fails.
fn compile_outcome(failure: CompileFailure) -> Result<CellOutcome, CellFailure> {
    match failure {
        CompileFailure::Stopped(stop) => Err(CellFailure {
            class: FailureClass::WorkerStop,
            key: stop.outcome().key(),
            detail: bounded_detail(&stop.message()),
        }),
        CompileFailure::NotCompiled(NotCompiled::Product {
            outcome, detail, ..
        }) => {
            if outcome.is_defect() {
                Err(CellFailure {
                    class: FailureClass::Internal,
                    key: outcome.key(),
                    detail,
                })
            } else {
                refusal(
                    NotSupported::Product {
                        outcome,
                        detail,
                        at_bind: false,
                    }
                    .outcome(),
                )
            }
        }
        CompileFailure::NotCompiled(NotCompiled::Unmodelled(why)) => Err(CellFailure {
            class: FailureClass::Tool,
            key: "unmodelled".into(),
            detail: bounded_detail(&format!("the compile worker built no inputs: {why:?}")),
        }),
        CompileFailure::Artifact(error) => executor_outcome(error, FailureClass::Tool),
    }
}

/// The refusal `label` as a cell's outcome, or, when no cell can hold it
/// ([`CellOutcome::refused`]), a tool failure: never a label the expectation file would not read
/// back.
fn refusal(label: String) -> Result<CellOutcome, CellFailure> {
    CellOutcome::refused(label).map_err(|why| CellFailure {
        class: FailureClass::Tool,
        key: "refusal_label".into(),
        detail: bounded_detail(&why),
    })
}

/// The build an expectation file's artifact digests were computed at: the product's source
/// fingerprint (`TRANSLATOR_FINGERPRINT`) and the executor's ABI, which covers how it builds its
/// requests. The digests are a cache of the census at that build: C3's currency trusts them only at
/// it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactBuild {
    pub product: String,
    pub executor: String,
}

impl ArtifactBuild {
    /// The line's first field.
    const LINE: &'static str = "artifacts_at";

    /// This build.
    pub fn this() -> ArtifactBuild {
        ArtifactBuild {
            product: crate::observation::TRANSLATOR_FINGERPRINT.into(),
            executor: ENGINE_EXECUTOR_ABI.into(),
        }
    }

    /// The file's line: `artifacts_at`, `product=FINGERPRINT`, `executor=ABI`, tab-separated.
    fn line(&self) -> String {
        format!(
            "{}\tproduct={}\texecutor={}",
            Self::LINE,
            self.product,
            self.executor
        )
    }

    /// The build a line states, or `None` for a line that is not an `artifacts_at` line.
    fn parse(line: &str) -> Option<Result<ArtifactBuild, String>> {
        let mut fields = line.split('\t');
        if fields.next() != Some(Self::LINE) {
            return None;
        }
        let (Some(product), Some(executor), None) = (
            fields.next().and_then(|f| f.strip_prefix("product=")),
            fields.next().and_then(|f| f.strip_prefix("executor=")),
            fields.next(),
        ) else {
            return Some(Err(format!(
                "{line:?} is not `{}\tproduct=FINGERPRINT\texecutor=ABI`",
                Self::LINE
            )));
        };
        Some(
            crate::observation::validate_hash("the artifacts' product", product)
                .and_then(|()| {
                    if executor.is_empty() {
                        Err("the artifacts' executor is empty".into())
                    } else {
                        Ok(())
                    }
                })
                .map(|()| ArtifactBuild {
                    product: product.into(),
                    executor: executor.into(),
                }),
        )
    }
}

/// The committed expectations: the build their artifact digests were computed at, the
/// profiles of the header, and each row's cell on each: a case's own, and a kernel case's
/// partial-threadgroups variant's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Expectations {
    /// `None` for a file that records no artifact digest.
    pub build: Option<ArtifactBuild>,
    pub profiles: Vec<ProfileStem>,
    pub cases: BTreeMap<Row, Vec<Cell>>,
}

impl Expectations {
    const HEADER: &'static str = "case_id";

    /// The file's text: its comment, the build line when it has one, the header, and one line per
    /// row in row order. Every cell is one [`Expectations::parse`] reads back as itself, and a
    /// file with a digest has a build, or this is an error naming it.
    pub fn render(&self) -> Result<String, String> {
        let mut out = String::from(
            "# The authored compile census's expectations: one line per committed authored\n\
             # case, its id, and one per kernel case's partial-threadgroups variant, its id and\n\
             # `/partial_threadgroups`; then the row's cell on each profile of the header: \
             `compiled`,\n\
             # or the executor's stable refusal label. On a C3 venue's profile, a compiled cell is\n\
             # followed by ` artifact=SHA256`, the digest of what the row compiles there (on a \
             case's own\n\
             # row, what a run of the case executes), computed at the build the `artifacts_at` \
             line\n\
             # names. Written only by `corpus-triage --audit authored-compile --bless` or\n\
             # `--bless-additions`; a merge conflict here is resolved by blessing again at the\n\
             # merged tree, never by taking a side.\n",
        );
        let digests = self
            .cases
            .values()
            .flatten()
            .any(|cell| cell.artifact.is_some());
        match &self.build {
            Some(build) => {
                out.push_str(&build.line());
                out.push('\n');
            }
            None if digests => return Err("artifact digests need the build they are at".into()),
            None => {}
        }
        out.push_str(Self::HEADER);
        for profile in &self.profiles {
            let _ = write!(out, "\t{}", profile.label());
        }
        out.push('\n');
        for (row, cells) in &self.cases {
            if cells.len() != self.profiles.len() {
                return Err(format!(
                    "row {row} has {} cells for {} profiles",
                    cells.len(),
                    self.profiles.len()
                ));
            }
            let _ = write!(out, "{row}");
            for (cell, profile) in cells.iter().zip(&self.profiles) {
                let cell = cell
                    .holdable()
                    .map_err(|why| format!("row {row} on {}: {why}", profile.label()))?;
                let _ = write!(out, "\t{}", cell.text());
            }
            out.push('\n');
        }
        Ok(out)
    }

    /// The expectations `text` states: comment lines, the build of its artifact digests (an
    /// `artifacts_at` line, before the header; needed when a cell has a digest), a header naming
    /// each profile once, and one line per row ([`Row::parse`], once) with one cell
    /// ([`Cell::parse`]) per profile.
    pub fn parse(text: &str) -> Result<Expectations, String> {
        let mut lines = text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.starts_with('#') && !line.is_empty())
            .peekable();
        let build = match lines
            .peek()
            .and_then(|(_, line)| ArtifactBuild::parse(line))
        {
            Some(build) => {
                lines.next();
                Some(build?)
            }
            None => None,
        };
        let (_, header) = lines.next().ok_or("no header line")?;
        let mut columns = header.split('\t');
        if columns.next() != Some(Self::HEADER) {
            return Err(format!("the header does not start with {:?}", Self::HEADER));
        }
        let profiles = columns
            .map(ProfileStem::parse)
            .collect::<Result<Vec<_>, _>>()?;
        if profiles.is_empty() {
            return Err("the header names no profile".into());
        }
        if profiles.iter().collect::<BTreeSet<_>>().len() != profiles.len() {
            return Err("the header names a profile twice".into());
        }
        let mut cases = BTreeMap::new();
        for (number, line) in lines {
            let at = |why: String| format!("line {}: {why}", number + 1);
            let mut fields = line.split('\t');
            let row = Row::parse(fields.next().unwrap_or_default()).map_err(at)?;
            let cells = fields
                .map(Cell::parse)
                .collect::<Result<Vec<_>, _>>()
                .map_err(at)?;
            if cells.len() != profiles.len() {
                return Err(at(format!(
                    "{} cells for {} profiles",
                    cells.len(),
                    profiles.len()
                )));
            }
            if build.is_none() && cells.iter().any(|cell| cell.artifact.is_some()) {
                return Err(at("an artifact digest, but no `artifacts_at` line".into()));
            }
            if cases.contains_key(&row) {
                return Err(at(format!("row {row} is listed twice")));
            }
            cases.insert(row, cells);
        }
        Ok(Expectations {
            build,
            profiles,
            cases,
        })
    }

    /// The expectations at `path`, or `None` when there is no file.
    pub fn load(path: &Path) -> Result<Option<Expectations>, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => Expectations::parse(&text)
                .map(Some)
                .map_err(|error| format!("{}: {error}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("read {}: {error}", path.display())),
        }
    }

    /// Write the expectations to `path` (a sibling file, then a rename).
    pub fn write(&self, path: &Path) -> Result<(), String> {
        let staged = path.with_extension("tsv.new");
        std::fs::write(&staged, self.render()?)
            .map_err(|error| format!("write {}: {error}", staged.display()))?;
        std::fs::rename(&staged, path)
            .map_err(|error| format!("rename {} into place: {error}", staged.display()))
    }
}

/// This build's artifact digests: each case's digest on each C3 venue's profile, as an
/// expectation file records them when its `artifacts_at` line names this build. They are what C3's
/// currency holds a venue's record of another build to (`c3::VenueKeys`). A file at another build
/// (a branch's copy of master's, until the gate blesses the merged tree), one without digests, and
/// no file all hold none, and the currency then holds every record to the build that recorded it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CurrentArtifacts {
    by_case: BTreeMap<String, BTreeMap<ProfileStem, String>>,
}

impl CurrentArtifacts {
    /// The digests `expectations` records of each case's own row when its build is `build`;
    /// none otherwise. A kernel's partial-threadgroups variant is no run's record.
    pub fn of(expectations: &Expectations, build: &ArtifactBuild) -> CurrentArtifacts {
        if expectations.build.as_ref() != Some(build) {
            return CurrentArtifacts::default();
        }
        let by_case = expectations
            .cases
            .iter()
            .filter(|(row, _)| row.form == Form::Case)
            .map(|(Row { case_id, .. }, cells)| {
                let digests = expectations
                    .profiles
                    .iter()
                    .zip(cells)
                    .filter_map(|(stem, cell)| Some((stem.clone(), cell.artifact.clone()?)))
                    .collect::<BTreeMap<_, _>>();
                (case_id.clone(), digests)
            })
            .filter(|(_, digests)| !digests.is_empty())
            .collect();
        CurrentArtifacts { by_case }
    }

    /// The digests the expectation file of the corpus at `root` records at this build
    /// ([`ArtifactBuild::this`]): none when there is no file; an error when it does not parse.
    pub fn load(root: &Path) -> Result<CurrentArtifacts, String> {
        Ok(Expectations::load(&expectations_path(root))?
            .map(|expectations| CurrentArtifacts::of(&expectations, &ArtifactBuild::this()))
            .unwrap_or_default())
    }

    /// This build's digest of `case_id` on `stem`, when the file records one.
    pub fn get(&self, case_id: &str, stem: &ProfileStem) -> Option<&str> {
        self.by_case.get(case_id)?.get(stem).map(String::as_str)
    }
}

/// One difference between a run and the expectations.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Difference {
    /// A profile of the run the expectations do not name (a bless with other `--profile`s).
    AddedProfile(String),
    /// A profile the expectations name that the run did not compile.
    RemovedProfile(String),
    /// A row of a committed case the expectations do not list.
    NewRow { row: Row },
    /// A row the expectations list that the run has not: its case is no longer committed, or no
    /// longer has the row's form.
    RemovedRow { row: Row },
    /// A row whose cell on a profile changed: its outcome, or, at the build the file's digests
    /// were computed at, its artifact digest.
    Changed {
        row: Row,
        profile: String,
        was: Cell,
        now: Cell,
    },
}

impl Difference {
    /// Whether the difference only adds to the expectations or drops what is gone (a new row, a
    /// removed row, an added profile), so no cell the file holds changes: what
    /// [`Mode::BlessAdditions`] writes.
    pub fn is_addition(&self) -> bool {
        matches!(
            self,
            Difference::NewRow { .. } | Difference::RemovedRow { .. } | Difference::AddedProfile(_)
        )
    }

    /// Whether the difference is a regression: a compiled row that is now refused.
    pub fn is_regression(&self) -> bool {
        matches!(
            self,
            Difference::Changed { was, now, .. }
                if was.outcome == CellOutcome::Compiled
                    && matches!(now.outcome, CellOutcome::Refused(_))
        )
    }

    /// The report's line for it, `prefix` naming the line's kind.
    pub fn line(&self, prefix: &str) -> String {
        match self {
            Difference::AddedProfile(label) => format!("{prefix}\tadded-profile\t{label}"),
            Difference::RemovedProfile(label) => format!("{prefix}\tremoved-profile\t{label}"),
            Difference::NewRow { row } => format!("{prefix}\tnew-row\t{row}"),
            Difference::RemovedRow { row } => format!("{prefix}\tremoved-row\t{row}"),
            Difference::Changed {
                row,
                profile,
                was,
                now,
            } => {
                let kind = match (&was.outcome, &now.outcome) {
                    (CellOutcome::Compiled, CellOutcome::Refused(_)) => "regressed",
                    (CellOutcome::Refused(_), CellOutcome::Compiled) => "compiles",
                    (was_outcome, now_outcome) if was_outcome == now_outcome => "artifact-changed",
                    _ => "refusal-changed",
                };
                format!(
                    "{prefix}\t{kind}\t{row}\tprofile={profile}\twas={}\tnow={}",
                    was.text(),
                    now.text()
                )
            }
        }
    }
}

/// The differences between `expected` and the run's `cells` over `profiles` (every cell an
/// outcome), in order. A cell's artifact digest differs only when the file's digests are at this
/// build (`same_build`): at another, a moved digest is no difference ([`moved_artifacts`]).
pub fn differences(
    expected: &Expectations,
    profiles: &[ProfileStem],
    cells: &BTreeMap<Row, Vec<Cell>>,
    same_build: bool,
) -> Vec<Difference> {
    let mut out = Vec::new();
    for profile in profiles {
        if !expected.profiles.contains(profile) {
            out.push(Difference::AddedProfile(profile.label()));
        }
    }
    for profile in &expected.profiles {
        if !profiles.contains(profile) {
            out.push(Difference::RemovedProfile(profile.label()));
        }
    }
    let shared = profiles
        .iter()
        .enumerate()
        .filter_map(|(now, profile)| {
            let was = expected.profiles.iter().position(|p| p == profile)?;
            Some((profile.label(), was, now))
        })
        .collect::<Vec<_>>();
    for (row, now_cells) in cells {
        let Some(was_cells) = expected.cases.get(row) else {
            out.push(Difference::NewRow { row: row.clone() });
            continue;
        };
        for (label, was, now) in &shared {
            let (was_cell, now_cell) = (&was_cells[*was], &now_cells[*now]);
            let differs = if same_build {
                was_cell != now_cell
            } else {
                !was_cell.same_outcome(now_cell)
            };
            if differs {
                out.push(Difference::Changed {
                    row: row.clone(),
                    profile: label.clone(),
                    was: was_cells[*was].clone(),
                    now: now_cells[*now].clone(),
                });
            }
        }
    }
    for row in expected.cases.keys() {
        if !cells.contains_key(row) {
            out.push(Difference::RemovedRow { row: row.clone() });
        }
    }
    out
}

/// The cells of `profiles` whose artifact digest moved from `expected`'s while their outcome did
/// not: what a bless records.
pub fn moved_artifacts(
    expected: &Expectations,
    profiles: &[ProfileStem],
    cells: &BTreeMap<Row, Vec<Cell>>,
) -> usize {
    let shared = profiles
        .iter()
        .enumerate()
        .filter_map(|(now, profile)| {
            Some((expected.profiles.iter().position(|p| p == profile)?, now))
        })
        .collect::<Vec<_>>();
    cells
        .iter()
        .filter_map(|(row, now_cells)| Some((expected.cases.get(row)?, now_cells)))
        .map(|(was_cells, now_cells)| {
            shared
                .iter()
                .filter(|&&(was, now)| {
                    let (was, now) = (&was_cells[was], &now_cells[now]);
                    was.same_outcome(now) && was.artifact != now.artifact
                })
                .count()
        })
        .sum()
}

/// Whether a run writes the expectation file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Compare with the file and write nothing (`corpus-triage`'s default).
    #[default]
    Check,
    /// Rewrite the file from the run, on the file's profiles or the named ones (`--bless`):
    /// never with a failed cell.
    Bless,
    /// Write the file only with additions (`--bless-additions`): the file's profiles plus
    /// [`Options::required`]'s missing ones are compiled, and the run fails, writing nothing, on any
    /// failed cell and on any difference that is not [`Difference::is_addition`]. Otherwise new
    /// rows and profiles are added, removed rows dropped, and every artifact digest and the
    /// `artifacts_at` line recorded at this build (digests that moved with the product are no
    /// difference). The file is written only when that changes it.
    BlessAdditions,
}

/// The profiles of every C3 venue (`validation/cutover/c3-venues.json`), in list order, once each.
/// What [`Mode::BlessAdditions`] adds to the file when it lacks one.
pub fn venue_profiles(venues: &crate::c3::Venues) -> Vec<ProfileStem> {
    let mut profiles = Vec::new();
    for venue in &venues.venues {
        let wanted = ProfileStem {
            stem: venue.profile.clone(),
        };
        if !profiles.contains(&wanted) {
            profiles.push(wanted);
        }
    }
    profiles
}

/// What one census run is asked to do.
pub struct Options<'a> {
    /// The corpus root: its committed case shards and its expectation file.
    pub root: &'a Path,
    /// The index whose table caches cells.
    pub index: &'a Path,
    /// The expectation file ([`expectations_path`] of `root` by default).
    pub expectations: &'a Path,
    /// The profiles to compile: `None` for the expectation file's. Only a bless or a probe
    /// may name others.
    pub profiles: Option<Vec<ProfileStem>>,
    /// A probe: only these committed cases, each cell reported, compared with the expectation
    /// file's rows for them when the file exists; never a bless. `None` for every case.
    pub cases: Option<BTreeSet<String>>,
    /// Cases compiled at once (each in its own case worker, its compiles one at a time).
    pub jobs: usize,
    /// Whether and how the run writes the expectation file.
    pub mode: Mode,
    /// The profiles a [`Mode::BlessAdditions`] run adds when the file does not name them
    /// ([`venue_profiles`] for the census; a test's own): unused by the other modes.
    pub required: Vec<ProfileStem>,
    /// The profiles whose cells keep their artifact digest: the C3 venues' ([`venue_profiles`]) for
    /// the census, a test's own. Every other cell is written without one.
    pub artifacts: Vec<ProfileStem>,
}

/// One cell of a row that is a failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failed {
    pub row: Row,
    pub profile: String,
    pub failure: CellFailure,
}

/// A cell's measure, for the report's slowest and peaks: of one row's compiles on one profile
/// (`row` the row's first field, [`Row`]), or of a case worker over all of a case's rows and
/// selected profiles (`row` the case id, `profile` "*").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Measure {
    pub row: String,
    pub profile: String,
    pub value: u64,
}

/// A probe's cell ([`Options::cases`]): a row's outcome or failure on a profile, and what its
/// compiles measured (`None` when the cache held it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbedCell {
    pub row: Row,
    pub profile: String,
    pub outcome: Result<CellOutcome, CellFailure>,
    pub compiled: Option<(usize, Cost)>,
}

impl ProbedCell {
    fn line(&self) -> String {
        let outcome = match &self.outcome {
            Ok(outcome) => outcome.as_str().to_string(),
            Err(failure) => format!("failed:{}:{}", failure.class.as_str(), failure.key),
        };
        let mut line = format!(
            "authored-compile-cell\t{}\tprofile={}\toutcome={outcome}",
            self.row, self.profile
        );
        match &self.compiled {
            None => line.push_str("\tcached=true"),
            Some((compiles, cost)) => {
                let bytes = |value: Option<u64>| value.map_or("none".into(), |b| b.to_string());
                let _ = write!(
                    line,
                    "\tcached=false\tcompiles={compiles}\telapsed_ms={}\tslowest_compile_ms={}\tpeak_worker_rss_bytes={}\tpeak_worker_allocator_bytes={}",
                    cost.elapsed.as_millis(),
                    cost.slowest.as_millis(),
                    bytes(cost.peak_resident_bytes),
                    bytes(cost.allocator_peak_bytes),
                );
            }
        }
        line
    }
}

/// What one census run did and found.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub profiles: Vec<String>,
    /// Committed cases.
    pub cases: usize,
    /// Cells (cases x profiles) the cache held under their current key.
    pub cached_cells: usize,
    /// Cases admitted and compiled by this run, and their cells.
    pub selected_cases: usize,
    pub selected_cells: usize,
    /// Compiles run (worker spawns), the partial-threadgroups variants' among them.
    pub compiles: usize,
    /// Case cells (each case's own row) by outcome, over every case and profile.
    pub compiled: usize,
    pub refused: usize,
    /// Rows of kernel cases' partial-threadgroups variants ([`Form::PartialThreadgroups`]), the
    /// compiles this run ran of them, and their cells by outcome, over every such row and
    /// profile.
    pub variant_rows: usize,
    pub variant_compiles: usize,
    pub variant_compiled: usize,
    pub variant_refused: usize,
    pub failures: Vec<Failed>,
    pub differences: Vec<Difference>,
    /// The cases the checker refuses for `layoutless_buffer_handle` alone whose own row the probe
    /// compiled on every profile ([`CellResult::probe`]): over-raises of the layoutless trace,
    /// reported, never failing the run. In case order.
    pub over_raises: Vec<String>,
    /// Whether the expectation file's artifact digests are at this build ([`ArtifactBuild`]), and
    /// how many of its cells' digests this run moved while their outcome held.
    pub artifacts_at_this_build: bool,
    pub moved_artifacts: usize,
    /// The run's mode.
    pub mode: Mode,
    /// Whether the expectation file now holds this run's outcomes (a bless that met its mode's
    /// conditions), and whether the run wrote it (it differed).
    pub blessed: bool,
    pub written: bool,
    /// Of the cells compiled in this run, each row's apart: the slowest single compile, the
    /// slowest cell (its compiles summed), and the largest worker memory and allocator peak.
    pub slowest_compile: Option<Measure>,
    pub slowest_cell: Option<Measure>,
    pub peak_resident: Option<Measure>,
    pub peak_allocator: Option<Measure>,
    /// Of the case workers this run spawned: the slowest, and the largest memory and allocator
    /// peak.
    pub case_workers: usize,
    /// How the case workers found the private sources they read: by the index's byte ranges, or
    /// by parsing a whole shard (a source the index does not locate).
    pub sources: SourceReads,
    pub slowest_case: Option<Measure>,
    pub peak_case_resident: Option<Measure>,
    pub peak_case_allocator: Option<Measure>,
    /// A probe's cells, in row and profile order (empty unless [`Options::cases`]).
    pub probed: Vec<ProbedCell>,
    pub wall: Duration,
}

impl Report {
    /// Whether the run passes: no failure, and (unless it blessed) no difference.
    pub fn passed(&self) -> bool {
        self.failures.is_empty() && (self.blessed || self.differences.is_empty())
    }

    fn measure(slot: &mut Option<Measure>, row: &str, profile: &str, value: Option<u64>) {
        let Some(value) = value else {
            return;
        };
        if slot.as_ref().is_none_or(|known| value > known.value) {
            *slot = Some(Measure {
                row: row.into(),
                profile: profile.into(),
                value,
            });
        }
    }

    /// The report's lines: a summary, then every failure and difference.
    pub fn lines(&self) -> Vec<String> {
        let measure = |name: &str, slot: &Option<Measure>| match slot {
            Some(m) => format!(
                "\t{name}={}\t{name}_case={}\t{name}_profile={}",
                m.value, m.row, m.profile
            ),
            None => format!("\t{name}=none"),
        };
        let mut summary = format!(
            "authored-compile-summary\tcases={}\tprofiles={}\tcells={}\tcached_cells={}\tselected_cases={}\tselected_cells={}\tcompiles={}\tcompiled={}\trefused={}\tvariant_rows={}\tvariant_compiles={}\tvariant_compiled={}\tvariant_refused={}\tfailed={}\tdifferences={}\tregressions={}\tover_raises={}\tartifacts_at_this_build={}\tmoved_artifacts={}\tblessed={}\twritten={}\twall_ms={}",
            self.cases,
            self.profiles.len(),
            self.cases * self.profiles.len(),
            self.cached_cells,
            self.selected_cases,
            self.selected_cells,
            self.compiles,
            self.compiled,
            self.refused,
            self.variant_rows,
            self.variant_compiles,
            self.variant_compiled,
            self.variant_refused,
            self.failures.len(),
            self.differences.len(),
            self.differences.iter().filter(|d| d.is_regression()).count(),
            self.over_raises.len(),
            self.artifacts_at_this_build,
            self.moved_artifacts,
            self.blessed,
            self.written,
            self.wall.as_millis(),
        );
        summary.push_str(&measure("slowest_compile_ms", &self.slowest_compile));
        summary.push_str(&measure("slowest_cell_ms", &self.slowest_cell));
        summary.push_str(&measure("peak_worker_rss_bytes", &self.peak_resident));
        summary.push_str(&measure(
            "peak_worker_allocator_bytes",
            &self.peak_allocator,
        ));
        let _ = write!(
            summary,
            "\tcase_workers={}\tsources_by_range={}\tsources_by_shard={}",
            self.case_workers, self.sources.by_range, self.sources.by_shard
        );
        summary.push_str(&measure("slowest_case_ms", &self.slowest_case));
        summary.push_str(&measure(
            "peak_case_worker_rss_bytes",
            &self.peak_case_resident,
        ));
        summary.push_str(&measure(
            "peak_case_worker_allocator_bytes",
            &self.peak_case_allocator,
        ));
        let mut out = vec![
            format!("authored-compile-profiles\t{}", self.profiles.join("\t")),
            summary,
        ];
        out.extend(self.probed.iter().map(ProbedCell::line));
        for failed in &self.failures {
            out.push(format!(
                "authored-compile-failure\t{}\tprofile={}\tclass={}\tkey={}\tdetail={}",
                failed.row,
                failed.profile,
                failed.failure.class.as_str(),
                failed.failure.key,
                failed.failure.detail.replace(['\t', '\n'], " ")
            ));
        }
        let prefix = if self.blessed {
            "authored-compile-blessed"
        } else {
            "authored-compile-difference"
        };
        out.extend(self.differences.iter().map(|d| d.line(prefix)));
        out.extend(
            (self.over_raises.iter())
                .map(|case_id| format!("authored-compile-over-raise\t{case_id}")),
        );
        if self.mode == Mode::BlessAdditions {
            let count =
                |kind: fn(&Difference) -> bool| self.differences.iter().filter(|d| kind(d)).count();
            let added_profiles = self
                .differences
                .iter()
                .filter_map(|d| match d {
                    Difference::AddedProfile(label) => Some(label.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            out.push(format!(
                "authored-compile-additions\tadded_rows={}\tremoved_rows={}\tadded_profiles={}\tchanged_cells={}\tblessed={}\twritten={}",
                count(|d| matches!(d, Difference::NewRow { .. })),
                count(|d| matches!(d, Difference::RemovedRow { .. })),
                if added_profiles.is_empty() {
                    "none".to_string()
                } else {
                    added_profiles.join(",")
                },
                count(|d| !d.is_addition()),
                self.blessed,
                self.written,
            ));
        }
        out
    }
}

/// One cached cell: its outcome and its artifact digest, its case's partial-threadgroups
/// variant's where the case has one, and its probe ([`CellResult::probe`]).
struct Cached {
    outcome: CellOutcome,
    artifact: Option<String>,
    variant: Option<(CellOutcome, Option<String>)>,
    probe: Option<bool>,
}

/// Each row's cell on each profile, by row: `None` until the run reaches it.
type Cells = BTreeMap<Row, Vec<Option<Result<Cell, CellFailure>>>>;

/// The cell of `row` on the profile at `index` in `cells`, the row made with `profiles` empty
/// cells where it is new.
fn slot(
    cells: &mut Cells,
    row: Row,
    index: usize,
    profiles: usize,
) -> &mut Option<Result<Cell, CellFailure>> {
    &mut cells.entry(row).or_insert_with(|| vec![None; profiles])[index]
}

/// Run the census: compile every committed case on every profile whose cell the index does
/// not hold under its current key, in `options.jobs` cases at once through `compiler`, record
/// every cell that is an outcome, and compare the whole matrix with the expectations (or, with
/// `bless`, rewrite them when no cell failed).
pub fn run(options: &Options<'_>, compiler: &dyn CaseCompiler) -> Result<Report, String> {
    let started = Instant::now();
    let expected = Expectations::load(options.expectations)?;
    let this_build = ArtifactBuild::this();
    let same_build = expected
        .as_ref()
        .is_some_and(|expected| expected.build.as_ref() == Some(&this_build));
    if options.mode != Mode::Check && options.cases.is_some() {
        return Err("a bless rewrites every case's row; --case selects a probe's cases".into());
    }
    let stems = match (&options.profiles, &expected) {
        (Some(_), _) if options.mode == Mode::BlessAdditions => {
            return Err(
                "--bless-additions compiles the expectation file's profiles and adds every C3 \
                 venue's; --profile names a full bless's"
                    .into(),
            )
        }
        (Some(_), _) if options.mode == Mode::Check && options.cases.is_none() => {
            return Err(
                "--profile names the profiles of a bless or a probe (--case); a check \
                        compiles the expectation file's"
                    .into(),
            )
        }
        (Some(profiles), _) => profiles.clone(),
        (None, Some(expected)) if options.mode == Mode::BlessAdditions => {
            let mut stems = expected.profiles.clone();
            for stem in &options.required {
                if !stems.contains(stem) {
                    stems.push(stem.clone());
                }
            }
            stems
        }
        (None, Some(expected)) => expected.profiles.clone(),
        (None, None) => {
            return Err(format!(
                "{} does not exist: bless it first with --bless and a --profile per profile",
                options.expectations.display()
            ))
        }
    };
    if stems.is_empty() || stems.iter().collect::<BTreeSet<_>>().len() != stems.len() {
        return Err("name each profile once, and at least one".into());
    }
    let profiles = stems
        .iter()
        .map(CensusProfile::load)
        .collect::<Result<Vec<_>, _>>()?;
    let labels = stems.iter().map(ProfileStem::label).collect::<Vec<_>>();
    // A cell keeps its artifact digest on the profiles that record them.
    let digested = stems
        .iter()
        .map(|stem| options.artifacts.contains(stem))
        .collect::<Vec<_>>();
    let mut cases = CorpusStore::new(options.root).read_all_cases()?;
    // A probe compiles its committed cases and compares only their rows.
    let mut expected = expected;
    if let Some(selected) = &options.cases {
        let committed = cases
            .iter()
            .map(|case| case.case_id.as_str())
            .collect::<BTreeSet<_>>();
        let unknown = selected
            .iter()
            .filter(|id| !committed.contains(id.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        if !unknown.is_empty() {
            return Err(format!("no committed case {}", unknown.join(", ")));
        }
        cases.retain(|case| selected.contains(&case.case_id));
        if let Some(expected) = &mut expected {
            expected
                .cases
                .retain(|row, _| selected.contains(&row.case_id));
        }
    }

    let connection = open(options.index)?;
    let mut cached: Vec<BTreeMap<String, Cached>> = Vec::with_capacity(profiles.len());
    for (profile, label) in profiles.iter().zip(&labels) {
        cached.push(read_cached(&connection, label, &profile.key)?);
    }

    // Each case's identity is its content's id; a manifest whose id is not it is a failure.
    let mut report = Report {
        profiles: labels.clone(),
        cases: cases.len(),
        mode: options.mode,
        ..Report::default()
    };
    let n = profiles.len();
    let mut cells = Cells::new();
    // Each probed case's probe on each profile, by case id.
    let mut probes = BTreeMap::<String, Vec<Option<bool>>>::new();
    let mut work = Vec::new();
    for (position, case) in cases.iter().enumerate() {
        let own = Row::case(case.case_id.clone());
        match case.computed_case_id() {
            Ok(computed) if computed == case.case_id => {}
            other => {
                let detail = match other {
                    Ok(computed) => format!("the manifest's id is not its content's ({computed})"),
                    Err(error) => error,
                };
                for index in 0..n {
                    *slot(&mut cells, own.clone(), index, n) = Some(Err(CellFailure {
                        class: FailureClass::Case,
                        key: "case_id".into(),
                        detail: detail.clone(),
                    }));
                }
                continue;
            }
        }
        let mut uncached = Vec::new();
        for (index, profile_cache) in cached.iter().enumerate() {
            let Some(hit) = profile_cache.get(&case.case_id) else {
                uncached.push(index);
                continue;
            };
            if hit.probe.is_some() {
                let probed = probes.entry(case.case_id.clone()).or_insert(vec![None; n]);
                probed[index] = hit.probe;
            }
            let variant = (hit.variant.as_ref())
                .map(|(outcome, artifact)| (Form::PartialThreadgroups, outcome, artifact));
            let rows = std::iter::once((Form::Case, &hit.outcome, &hit.artifact)).chain(variant);
            for (form, outcome, artifact) in rows {
                let row = Row {
                    case_id: case.case_id.clone(),
                    form,
                };
                if options.cases.is_some() {
                    report.probed.push(ProbedCell {
                        row: row.clone(),
                        profile: labels[index].clone(),
                        outcome: Ok(outcome.clone()),
                        compiled: None,
                    });
                }
                let cell = Cell::of(outcome.clone(), artifact.clone(), digested[index]);
                *slot(&mut cells, row, index, n) = Some(Ok(cell));
            }
            report.cached_cells += 1;
        }
        if !uncached.is_empty() {
            report.selected_cells += uncached.len();
            work.push((position, uncached));
        }
    }
    report.selected_cases = work.len();

    let total = work.len();
    let mut done = 0usize;
    let mut batch = Vec::with_capacity(CACHE_BATCH);
    parallel(
        options.jobs.min(total.max(1)),
        1,
        |send| {
            for item in work {
                send(item)?;
            }
            Ok(())
        },
        |(position, selected): (usize, Vec<usize>)| {
            let chosen = selected.iter().map(|&i| &profiles[i]).collect::<Vec<_>>();
            let results = compiler.compile(&cases[position], &chosen);
            (position, selected, results)
        },
        |(position, selected, results)| {
            let CaseResult {
                cells: results,
                family,
                worker,
                sources,
            } = results;
            if let Some(sources) = sources {
                report.sources.by_range += sources.by_range;
                report.sources.by_shard += sources.by_shard;
            }
            if results.len() != selected.len() {
                return Err(format!(
                    "the compiler returned {} cells for {} profiles",
                    results.len(),
                    selected.len()
                ));
            }
            let case_id = &cases[position].case_id;
            if let Some(worker) = worker {
                report.case_workers += 1;
                Report::measure(
                    &mut report.slowest_case,
                    case_id,
                    "*",
                    Some(worker.elapsed.as_millis() as u64),
                );
                Report::measure(
                    &mut report.peak_case_resident,
                    case_id,
                    "*",
                    worker.peak_resident_bytes,
                );
                Report::measure(
                    &mut report.peak_case_allocator,
                    case_id,
                    "*",
                    worker.allocator_peak_bytes,
                );
            }
            for (index, result) in selected.into_iter().zip(results) {
                let result = under_raised(result, family);
                let label = &labels[index];
                if result.probe.is_some() {
                    let probed = probes.entry(case_id.clone()).or_insert(vec![None; n]);
                    probed[index] = result.probe;
                }
                for (form, compiled) in result.rows() {
                    let row = Row {
                        case_id: case_id.clone(),
                        form,
                    };
                    report.compiles += compiled.compiles;
                    if form == Form::PartialThreadgroups {
                        report.variant_compiles += compiled.compiles;
                    }
                    if compiled.compiles > 0 {
                        let measured = row.to_string();
                        let cost = &compiled.cost;
                        for (best, value) in [
                            (
                                &mut report.slowest_compile,
                                Some(cost.slowest.as_millis() as u64),
                            ),
                            (
                                &mut report.slowest_cell,
                                Some(cost.elapsed.as_millis() as u64),
                            ),
                            (&mut report.peak_resident, cost.peak_resident_bytes),
                            (&mut report.peak_allocator, cost.allocator_peak_bytes),
                        ] {
                            Report::measure(best, &measured, label, value);
                        }
                    }
                    if options.cases.is_some() {
                        report.probed.push(ProbedCell {
                            row: row.clone(),
                            profile: label.clone(),
                            outcome: compiled.outcome.clone(),
                            compiled: Some((compiled.compiles, compiled.cost)),
                        });
                    }
                    let cell = (compiled.outcome.clone()).map(|outcome| {
                        Cell::of(outcome, compiled.artifact.clone(), digested[index])
                    });
                    *slot(&mut cells, row, index, n) = Some(cell);
                }
                if let Some(recorded) = Recorded::of(case_id, label, &profiles[index].key, &result)
                {
                    batch.push(recorded);
                }
            }
            if batch.len() >= CACHE_BATCH {
                write_cached(&connection, &batch)?;
                batch.clear();
            }
            done += 1;
            if done.is_multiple_of(100) || done == total {
                eprintln!(
                    "# authored-compile progress={done}/{total} jobs={}",
                    options.jobs
                );
            }
            Ok(())
        },
    )?;
    write_cached(&connection, &batch)?;

    // Where a case's own cell failed, its variant's row has no cell on that profile: the
    // failure is the case's.
    let case_failed = cells
        .iter()
        .filter(|(row, _)| row.form == Form::Case)
        .map(|(row, cells)| {
            let failed = cells.iter().map(|cell| matches!(cell, Some(Err(_))));
            (row.case_id.clone(), failed.collect::<Vec<_>>())
        })
        .collect::<BTreeMap<_, _>>();
    let mut outcomes = BTreeMap::new();
    for (row, row_cells) in cells {
        let variant = row.form == Form::PartialThreadgroups;
        if variant {
            report.variant_rows += 1;
        }
        let mut outcome_row = Vec::with_capacity(row_cells.len());
        for (index, cell) in row_cells.into_iter().enumerate() {
            let failed = |failure| Failed {
                row: row.clone(),
                profile: labels[index].clone(),
                failure,
            };
            match cell {
                Some(Ok(cell)) => {
                    let counts = match variant {
                        false => (&mut report.compiled, &mut report.refused),
                        true => (&mut report.variant_compiled, &mut report.variant_refused),
                    };
                    match cell.outcome {
                        CellOutcome::Compiled => *counts.0 += 1,
                        CellOutcome::Refused(_) => *counts.1 += 1,
                    }
                    outcome_row.push(cell);
                }
                Some(Err(failure)) => report.failures.push(failed(failure)),
                None if variant => {
                    let own_failed =
                        (case_failed.get(&row.case_id)).is_some_and(|failed| failed[index]);
                    if !own_failed {
                        report.failures.push(failed(CellFailure {
                            class: FailureClass::Tool,
                            key: "variant_row".into(),
                            detail: "the case has a partial-threadgroups variant on another \
                                     profile, and none on this one"
                                .into(),
                        }));
                    }
                }
                None => return Err(format!("case {row} has no cell on {}", labels[index])),
            }
        }
        if outcome_row.len() == labels.len() {
            outcomes.insert(row, outcome_row);
        }
    }
    report.probed.sort_by(|a, b| {
        (&a.row, labels.iter().position(|l| *l == a.profile))
            .cmp(&(&b.row, labels.iter().position(|l| *l == b.profile)))
    });
    // A probe with no expectation file reports its cells and compares nothing.
    report.artifacts_at_this_build = same_build;
    report.differences = match (&expected, &options.cases) {
        (None, Some(_)) => Vec::new(),
        (expected, _) => differences(
            &expected.clone().unwrap_or_default(),
            &stems,
            &outcomes,
            same_build,
        ),
    };
    if let Some(expected) = &expected {
        report.moved_artifacts = moved_artifacts(expected, &stems, &outcomes);
    }
    report.over_raises = (probes.into_iter())
        .filter(|(_, probed)| probed.iter().all(|probe| *probe == Some(true)))
        .map(|(case_id, _)| case_id)
        .collect();
    // A case with a failed cell has no rows to compare: it is a failure, not a removed row.
    let failed = report
        .failures
        .iter()
        .map(|failed| failed.row.case_id.clone())
        .collect::<BTreeSet<_>>();
    report.differences.retain(|difference| {
        !matches!(difference, Difference::RemovedRow { row } if failed.contains(&row.case_id))
    });
    let bless = match options.mode {
        Mode::Check => false,
        Mode::Bless => report.failures.is_empty(),
        Mode::BlessAdditions => {
            report.failures.is_empty() && report.differences.iter().all(Difference::is_addition)
        }
    };
    if bless {
        let digests = outcomes
            .values()
            .flatten()
            .any(|cell| cell.artifact.is_some());
        let blessed = Expectations {
            build: digests.then_some(this_build),
            profiles: stems,
            cases: outcomes,
        };
        let text = blessed.render()?;
        report.written = std::fs::read_to_string(options.expectations).ok() != Some(text);
        if report.written {
            blessed.write(options.expectations)?;
        }
        report.blessed = true;
    }
    report.wall = started.elapsed();
    Ok(report)
}

/// `result` with each row the translator refused for a cause the layoutless trace exists to
/// predict ([`CellResult::handle_cause`]) made an under-raise ([`FailureClass::UnderRaise`]),
/// where the case is in the trace's `family`: the case reached its compile, so the checker raised
/// no `layoutless_buffer_handle` for it. A refusal of a case outside the family stays a refused
/// cell: a real argument buffer's handle is no plain buffer's.
fn under_raised(mut result: CellResult, family: bool) -> CellResult {
    fn mark(row: &mut CellResult) {
        if let (Some(cause), Ok(CellOutcome::Refused(label))) = (&row.handle_cause, &row.outcome) {
            row.outcome = Err(CellFailure {
                class: FailureClass::UnderRaise,
                key: cause.clone(),
                detail: format!(
                    "refused as {label} for a cause the layoutless trace exists to predict, in a \
                     case of its family the checker raises no layoutless_buffer_handle for"
                ),
            });
        }
    }
    if family {
        mark(&mut result);
        if let Some(variant) = result.variant.as_deref_mut() {
            mark(variant);
        }
    }
    result
}

/// A cell to record: its case's own outcome and digest, its partial-threadgroups variant's where
/// it has one, and every compile's measure.
struct Recorded {
    case_id: String,
    profile: String,
    key: String,
    outcome: CellOutcome,
    artifact: Option<String>,
    variant: Option<(CellOutcome, Option<String>)>,
    probe: Option<bool>,
    compiles: usize,
    cost: Cost,
}

impl Recorded {
    /// The record of `result`, case `case_id`'s cell on profile `profile` under `key`, when each
    /// of its rows is an outcome: a failure is never cached.
    fn of(case_id: &str, profile: &str, key: &str, result: &CellResult) -> Option<Recorded> {
        let mut recorded = Recorded {
            case_id: case_id.into(),
            profile: profile.into(),
            key: key.into(),
            outcome: result.outcome.clone().ok()?,
            artifact: result.artifact.clone(),
            variant: None,
            probe: result.probe,
            compiles: result.compiles,
            cost: result.cost,
        };
        if let Some(variant) = result.variant.as_deref() {
            recorded.variant = Some((variant.outcome.clone().ok()?, variant.artifact.clone()));
            recorded.compiles += variant.compiles;
            recorded.cost.merge(&variant.cost);
        }
        Some(recorded)
    }
}

fn open(index: &Path) -> Result<Connection, String> {
    let connection = Connection::open(index)
        .map_err(|error| format!("open index {}: {error}", index.display()))?;
    // A table of census version 11 or older holds no partial-threadgroups variant's cell
    // (`variant_outcome`), and one of version 16 or older no probe (`probe`); its cells are under
    // older keys, so none is read, and it is made again.
    let column = |name: &str| {
        connection
            .prepare(&format!(
                "SELECT 1 FROM pragma_table_info('{TABLE}') WHERE name=?1"
            ))
            .and_then(|mut statement| statement.exists(params![name]))
            .map_err(|error| format!("read the authored compile census table's columns: {error}"))
    };
    let old = column("case_id")? && !(column("variant_outcome")? && column("probe")?);
    if old {
        connection
            .execute_batch(&format!("DROP TABLE {TABLE};"))
            .map_err(|error| format!("drop the older authored compile census table: {error}"))?;
    }
    connection
        .execute_batch(&format!(
            "CREATE TABLE IF NOT EXISTS {TABLE} (
               case_id TEXT NOT NULL,
               profile TEXT NOT NULL,
               key TEXT NOT NULL,
               outcome TEXT NOT NULL,
               compiles INTEGER NOT NULL,
               elapsed_ms INTEGER NOT NULL,
               peak_resident_bytes INTEGER,
               allocator_peak_bytes INTEGER,
               artifact TEXT,
               variant_outcome TEXT,
               variant_artifact TEXT,
               probe INTEGER,
               PRIMARY KEY(case_id, profile)
             );"
        ))
        .map_err(|error| format!("create the authored compile census table: {error}"))?;
    Ok(connection)
}

/// The cells the index holds for profile `label` under `key`, by case id.
fn read_cached(
    connection: &Connection,
    label: &str,
    key: &str,
) -> Result<BTreeMap<String, Cached>, String> {
    let mut statement = connection
        .prepare(&format!(
            "SELECT case_id, outcome, artifact, variant_outcome, variant_artifact, probe FROM \
             {TABLE} WHERE profile=?1 AND key=?2"
        ))
        .map_err(|error| format!("prepare the authored compile census selection: {error}"))?;
    let rows = statement
        .query_map(params![label, key], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, Option<String>>(4)?,
                row.get::<_, Option<bool>>(5)?,
            ))
        })
        .map_err(|error| format!("select authored compile census cells: {error}"))?;
    let mut out = BTreeMap::new();
    for row in rows {
        let (case_id, outcome, artifact, variant_outcome, variant_artifact, probe) =
            row.map_err(|error| format!("read an authored compile census cell: {error}"))?;
        let variant = match variant_outcome {
            Some(outcome) => Some((CellOutcome::parse(&outcome)?, variant_artifact)),
            None => None,
        };
        out.insert(
            case_id,
            Cached {
                outcome: CellOutcome::parse(&outcome)?,
                artifact,
                variant,
                probe,
            },
        );
    }
    Ok(out)
}

/// Record `cells`, each replacing the case's cell on its profile (one per case and
/// profile: a key's cells replace an older key's, so the table stays bounded).
fn write_cached(connection: &Connection, cells: &[Recorded]) -> Result<(), String> {
    if cells.is_empty() {
        return Ok(());
    }
    let transaction = connection
        .unchecked_transaction()
        .map_err(|error| format!("begin an authored compile census write: {error}"))?;
    {
        let mut statement = transaction
            .prepare(&format!(
                "INSERT OR REPLACE INTO {TABLE} (case_id, profile, key, outcome, compiles, \
                 elapsed_ms, peak_resident_bytes, allocator_peak_bytes, artifact, \
                 variant_outcome, variant_artifact, probe) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)"
            ))
            .map_err(|error| format!("prepare an authored compile census write: {error}"))?;
        for cell in cells {
            let to_i64 = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
            let (variant_outcome, variant_artifact) = match &cell.variant {
                Some((outcome, artifact)) => (Some(outcome.as_str()), artifact.as_deref()),
                None => (None, None),
            };
            statement
                .execute(params![
                    cell.case_id,
                    cell.profile,
                    cell.key,
                    cell.outcome.as_str(),
                    to_i64(cell.compiles as u64),
                    to_i64(cell.cost.elapsed.as_millis() as u64),
                    cell.cost.peak_resident_bytes.map(to_i64),
                    cell.cost.allocator_peak_bytes.map(to_i64),
                    cell.artifact,
                    variant_outcome,
                    variant_artifact,
                    cell.probe,
                ])
                .map_err(|error| format!("record an authored compile census cell: {error}"))?;
        }
    }
    transaction
        .commit()
        .map_err(|error| format!("commit authored compile census cells: {error}"))
}
