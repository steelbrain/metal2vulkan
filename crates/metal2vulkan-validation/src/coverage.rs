//! The census of compiled and executed modules: what a module records of the product's
//! selections, and what a candidate run records of the modules it executed and where.
//!
//! A module's census ([`ModuleCensus`]) is its stage, the subgroup requirement its simd tier states
//! ([`SubgroupShape`]), its `StrategyCensus` names, its precision notes, and the containment
//! encodings it compiled under ([`Containment`]). The containment encoding is taken from what the
//! module compiled for, never from its census names, which do not all show it. The census names
//! an access that reaches buffer memory by device address apart from one through a descriptor view
//! (`.psb`, `.psb_and_view`: the product's `access::BufferReach`), and a side that may be an arena
//! (`.arena`, `access::SideReach`), with a memory intrinsic's destination and source named apart
//! (`.to_<side>`, `.from_<side>`): so the name and the module's encoding together say which check
//! each access took.
//!
//! A run's census ([`ExecutedCensus`]) is the class of the device it ran on ([`ExecutionClass`]:
//! a CPU ICD, or a GPU's driver, [`HostClass`]), the product build that compiled its modules, and
//! their censuses. The tier table compiles each committed profile twice where it states a
//! robustness feature ([`Leg`]): as stated, which selects the robust image encodings where it
//! states image robustness, and with every robustness feature removed ([`robustness_off`]), which
//! selects the in-shader ones. Buffers are checked in the shader on both legs.

use crate::candidate::engine::artifact::ExecutedArtifact;
use crate::case::{AuthoredCase, OutputSelection, ResourceRole, Stage};
use crate::observation_contract::words::{judge, Judgement, OutputWords, RecordedNote};
use crate::observation_contract::{
    allowance, reduction_table, Allowance, ComparisonClass, FloatLane, ObservationLanes,
};
use metal2vulkan::device::DeviceDescription;
use metal2vulkan::device::VkFeature;
use metal2vulkan::pipeline::PrecisionNote;
use metal2vulkan::vk;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tier_table;

/// What a module asks of the device's subgroups: the requirement its simd tier states, carried by
/// `StageModule::required_subgroup_size` and `REQUIRE_FULL_SUBGROUPS`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(deny_unknown_fields)]
pub struct SubgroupShape {
    /// `requiredSubgroupSize`, when the tier pins one.
    pub required_size: Option<u32>,
    /// Full subgroups are required.
    pub full_subgroups: bool,
}

/// The robustness features a tier-table profile's robustness-off leg removes
/// ([`Leg::RobustnessOff`]): image robustness, which drops the in-shader clamp and guard of images
/// (`robust_image_access`). The translator names no buffer robustness: the shader checks every
/// descriptor view.
pub const ROBUSTNESS_FEATURES: [VkFeature; 2] =
    [VkFeature::RobustImageAccess, VkFeature::RobustImageAccess2];

/// How buffers reached through descriptor views (and texel buffers) are contained: the shader
/// checks every one, on every profile. Its out-of-bounds targets' mechanism
/// (`executor_contract::out_of_bounds`) states each access's check, where this module-wide label
/// says what the descriptor views take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BufferEncoding {
    /// The module declares no buffer (no variable in the `StorageBuffer` or `Uniform` storage
    /// class, no texel buffer), so no buffer encoding applies to it, whatever its profile's.
    Unused,
    /// Checked in the shader.
    Checked,
    /// Left to robust descriptors, the shader emitting no check: a stored row may state it; no
    /// compile does.
    Robust,
}

/// How image reads and writes are contained (`DeviceProfile::device_reads_texels` and
/// `device_drops_texel_writes`, which the product's texture family reads). A texel buffer is no
/// image here: buffer robustness, not image robustness, contains it, so it counts toward
/// [`BufferEncoding`] alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageEncoding {
    /// The module declares no image type (`OpTypeImage`) but a texel buffer's, so it accesses no
    /// image and no image encoding applies to it, whatever its profile's.
    Unused,
    /// Reads clamped and writes guarded in the shader: no image robustness is enabled.
    Checked,
    /// `robustImageAccess` without the second level: writes are left to the device, which discards
    /// them out of bounds; reads are clamped in the shader, since the device's out-of-bounds texel
    /// is not Metal's.
    RobustWrites,
    /// `robustImageAccess2` is enabled: reads and writes are left to the device, no clamp, no
    /// guard.
    Robust,
}

/// The containment encodings a module compiled under: the leaf encodings of its descriptor
/// accesses. They are those of the profile it compiled for, which every lowering that reads them
/// reads (the access targets' checks, `lower::texture::slot`).
///
/// Census names do not all show the encoding they compiled under, so the report keys its rows by
/// this, taken from the compile, not by the names. These encodings do not govern an access by
/// device address (a `BufferForm::Psb` slot or a wide pointer) or to the private arena, which is
/// checked in the shader whatever the profile, nor one to the threadgroup arena, which no profile
/// checks; the census names each apart from a descriptor access of the same strategy, so the name,
/// not the module, says which accesses these encodings apply to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(from = "ContainmentRecord")]
pub struct Containment {
    pub buffers: BufferEncoding,
    pub images: ImageEncoding,
}

/// A stored [`Containment`]. Rows of executor v34 also state `device_addresses`, the module-level
/// device-address part, which naming each device-address access in the census superseded: it is
/// read and dropped. Such a row is not current (`ENGINE_EXECUTOR_ABI` v37), so it is evidence
/// for no row whatever it states.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ContainmentRecord {
    buffers: BufferEncoding,
    images: ImageEncoding,
    #[serde(default, rename = "device_addresses")]
    _device_addresses: Option<bool>,
}

impl From<ContainmentRecord> for Containment {
    fn from(record: ContainmentRecord) -> Containment {
        Containment {
            buffers: record.buffers,
            images: record.images,
        }
    }
}

/// The census of one compiled or executed stage module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleCensus {
    pub stage: Stage,
    /// The module's subgroup shape, where the executor compiled it itself: `None` for a run
    /// through the runtime, which keeps its modules to itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subgroup: Option<SubgroupShape>,
    /// `StrategyCensus` names. A run through the runtime, which keeps the translator's census of
    /// its modules to itself, records only the float sums and products the case's AIR calls,
    /// under the names the translator's census gives them
    /// (`check::interface::float_reductions`): what its comparison class is derived from.
    pub strategies: BTreeSet<String>,
    /// The module's precision notes, every note it records (`StageModule::precision_notes`, as
    /// the runtime's states carry them): with `strategies`, what its observations' comparison
    /// class is derived from.
    pub precision: BTreeSet<PrecisionNote>,
    /// The containment encodings it compiled under. A row recorded before executors recorded them
    /// (executor ABI v33 and earlier) has none, and is evidence for no row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub containment: Option<Containment>,
}

/// A Vulkan driver (`VkDriverId`): the host class of a GPU (NVIDIA proprietary, RADV, ANV, ...).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HostClass(pub vk::DriverId);

impl std::fmt::Debug for HostClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

/// Where a module runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionClass {
    /// A CPU Vulkan implementation (`VK_PHYSICAL_DEVICE_TYPE_CPU`: lavapipe, SwiftShader).
    CpuIcd,
    /// A GPU of one host class.
    Host(HostClass),
}

/// The census of what one candidate run executed, and where (the evidence side).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutedCensus {
    /// `None` when the opened device's description names neither a CPU type nor a driver.
    pub device: Option<ExecutionClass>,
    /// The product build that compiled the modules (`TRANSLATOR_FINGERPRINT`): the one currency
    /// rule (`index::candidate_staleness`) holds a row whose census names another product stale, so
    /// evidence is current only for the build that recorded it.
    pub product: String,
    /// The committed capability profile `VK_LAYER_KHRONOS_profiles` restricted the device to,
    /// if any (`--profiles-layer P`). `device` is then the device that executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restricted_to: Option<String>,
    pub modules: Vec<ModuleCensus>,
    /// How the run contained each out-of-bounds target of its case, and what escaped: the facts the
    /// candidate's verdict on such a case reads (`executor_contract::out_of_bounds::matches`).
    /// `None` for a case that declares no target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_of_bounds: Option<crate::executor_contract::out_of_bounds::OutOfBoundsRun>,
    /// How the run drew its case's rate-mapped render pass: `None` for a case whose pass has no
    /// rate map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_map_pass: Option<RateMapPassRun>,
    /// What the run executed, by content, and under which product runtime: C3's currency holds a
    /// row of another build current while its artifact is the one the authored compile census
    /// computes for that build. `None` for a run of an executor before ABI v129.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<ExecutedArtifact>,
    /// What the case's AIR shows of each word of its output (`check::output_words`): which notes
    /// reach a differing word ([`ExecutedCensus::judge`]). `None` for a run of an executor before
    /// ABI v215, whose words every note reaches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_words: Option<OutputWords>,
}

/// How a candidate drew a rate-mapped render pass: region by region (the option (a), on every
/// device), into the product's compile of the map, each draw recorded once per region, with the
/// plan's near-equivalent, which the row's comparison class carries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateMapPassRun {
    /// The screen size: the pass's viewport, in screen coordinates.
    pub screen_size: [u32; 2],
    /// The physical size of the product's compile of the map: the extent the pass draws into.
    pub compiled_physical_size: [u32; 2],
    /// The regions each draw of the pass was recorded in.
    pub regions: u32,
    /// The pass's precision notes: with the modules', what the
    /// row's comparison class is derived from.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub precision: BTreeSet<PrecisionNote>,
}

impl ExecutedCensus {
    /// Every note the run recorded, with whether its module is the entry of `case`'s stage, which
    /// writes the output: the pass's notes and other stages' reach every word. Without
    /// `DeviceColorConversion` where no store of the run converts ([`stores_floats_whole`]).
    pub fn recorded_notes(&self, case: &AuthoredCase) -> Vec<RecordedNote> {
        let mut notes = self
            .modules
            .iter()
            .flat_map(|module| {
                let writer = module.stage == case.stage;
                module
                    .precision
                    .iter()
                    .map(move |&note| RecordedNote { note, writer })
            })
            .chain(self.rate_map_pass.iter().flat_map(|pass| {
                pass.precision.iter().map(|&note| RecordedNote {
                    note,
                    writer: false,
                })
            }))
            .collect::<Vec<_>>();
        if stores_floats_whole(case) {
            notes.retain(|recorded| recorded.note != PrecisionNote::DeviceColorConversion);
        }
        notes.sort();
        notes.dedup();
        notes
    }

    /// Whether a note the run recorded can excuse a difference within a bound, so a differing
    /// output may match.
    pub fn bounds_any(&self) -> bool {
        self.all_notes().any(|note| allowance(note).is_bounded())
    }

    /// Whether a note the run recorded can explain a difference without a bound, so a differing
    /// output may be a noted difference: an unbounded note, or a reduction no table bounds.
    pub fn explains_any(&self) -> bool {
        self.all_notes().any(|note| match allowance(note) {
            Allowance::Unbounded => true,
            Allowance::Reduction => reduction_table(self.strategy_names()).is_none(),
            _ => false,
        })
    }

    /// Every note the run's modules and its rate-map pass recorded.
    pub fn all_notes(&self) -> impl Iterator<Item = PrecisionNote> + '_ {
        self.modules
            .iter()
            .flat_map(|module| module.precision.iter().copied())
            .chain(
                self.rate_map_pass
                    .iter()
                    .flat_map(|pass| pass.precision.iter().copied()),
            )
    }

    fn strategy_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.modules
            .iter()
            .flat_map(|module| module.strategies.iter().map(String::as_str))
    }

    /// `candidate` judged against Metal's `golden` word by word ([`judge`]) for an observation of
    /// `case`: by the notes the run recorded that reach each word, over the words its
    /// [`ExecutedCensus::output_words`] describes, or, for a row without them, words of the
    /// output's declared lanes that every note reaches.
    pub fn judge(&self, case: &AuthoredCase, golden: &[u8], candidate: &[u8]) -> Judgement {
        let words = self
            .output_words
            .clone()
            .unwrap_or_else(|| crate::check::output_words::output_words_by_format(case));
        judge(
            &self.recorded_notes(case),
            reduction_table(self.strategy_names()),
            &words,
            golden,
            candidate,
        )
    }

    /// The comparison class of an observation of these modules, derived from their notes and
    /// strategies: what a recorded class must equal.
    pub fn comparison_class(&self) -> ComparisonClass {
        ComparisonClass::derive(
            self.modules
                .iter()
                .flat_map(|module| module.precision.iter().copied())
                .chain(
                    self.rate_map_pass
                        .iter()
                        .flat_map(|pass| pass.precision.iter().copied()),
                ),
            self.modules
                .iter()
                .flat_map(|module| module.strategies.iter().map(String::as_str)),
        )
    }
}

/// Whether `case` is a kernel whose only written texture is its output, of 32-bit `float` channels:
/// each value it writes is stored as it is, so no word of the output is a device's conversion of a
/// color. The translator records the conversion's note at every write, as AIR states no format.
fn stores_floats_whole(case: &AuthoredCase) -> bool {
    let written = |role: ResourceRole| role != ResourceRole::Input;
    let arguments = (case.argument_buffer_textures.iter()).any(|texture| written(texture.role));
    let arrays = (case.texture_arrays.iter()).any(|array| written(array.role));
    case.stage == Stage::Kernel
        && matches!(case.output, OutputSelection::Texture { .. })
        && ObservationLanes::of(case) == ObservationLanes::Float(FloatLane::Float)
        && (case.textures.iter())
            .filter(|texture| written(texture.role))
            .count()
            == 1
        && !arguments
        && !arrays
}

/// Which robustness a tier-table entry compiles a committed profile under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Leg {
    /// The profile as committed, with the robustness features it states: the robust image
    /// encodings where it states them.
    Stated,
    /// The profile without any of [`ROBUSTNESS_FEATURES`]: the in-shader image encodings. A
    /// profile has this leg only when it states one of them.
    RobustnessOff,
}

/// `description` without any robustness feature ([`ROBUSTNESS_FEATURES`]): its robustness-off
/// leg, or `None` when it states none, so that leg is its stated one.
pub fn robustness_off(description: &DeviceDescription) -> Option<DeviceDescription> {
    let mut off = description.clone();
    off.features
        .retain(|feature| !ROBUSTNESS_FEATURES.contains(feature));
    (off.features.len() != description.features.len()).then_some(off)
}
