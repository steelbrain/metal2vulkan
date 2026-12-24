//! The census of compiled and executed modules: what a module records of the product's
//! selections, and what a candidate run records of the modules it executed and where.
//!
//! A module's census ([`ModuleCensus`]) is its stage, its `StrategyCensus` names and its precision
//! notes. A run's census ([`ExecutedCensus`]) is the class of the device it ran on
//! ([`ExecutionClass`]: a CPU ICD, or a GPU's driver, [`HostClass`]), the product build that
//! compiled its modules, and their censuses.

use crate::case::{AuthoredCase, OutputSelection, ResourceRole, Stage};
use crate::observation_contract::words::{judge, Judgement, OutputWords, RecordedNote};
use crate::observation_contract::{
    allowance, reduction_table, Allowance, ComparisonClass, FloatLane, ObservationLanes,
};
use metal2vulkan::device::VkFeature;
use metal2vulkan::pipeline::PrecisionNote;
use metal2vulkan::vk;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tier_table;

/// The robustness features a profile can state for its images: image robustness, which drops the
/// in-shader clamp and guard of images (`robust_image_access`). The translator names no buffer
/// robustness: the shader checks every descriptor view.
pub const ROBUSTNESS_FEATURES: [VkFeature; 2] =
    [VkFeature::RobustImageAccess, VkFeature::RobustImageAccess2];

/// The census of one compiled or executed stage module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleCensus {
    pub stage: Stage,
    /// `StrategyCensus` names. A run through the runtime, which keeps the translator's census of
    /// its modules to itself, records only the float sums and products the case's AIR calls,
    /// under the names the translator's census gives them
    /// (`check::interface::float_reductions`): what its comparison class is derived from.
    pub strategies: BTreeSet<String>,
    /// The module's precision notes, every note it records (`StageModule::precision_notes`, as
    /// the runtime's states carry them): with `strategies`, what its observations' comparison
    /// class is derived from.
    pub precision: BTreeSet<PrecisionNote>,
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
    /// What the case's AIR shows of each word of its output (`check::output_words`): which notes
    /// reach a differing word ([`ExecutedCensus::judge`]). `None` for a run of an executor before
    /// ABI v215, whose words every note reaches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_words: Option<OutputWords>,
}

impl ExecutedCensus {
    /// Every note the run recorded, with whether its module is the entry of `case`'s stage, which
    /// writes the output: other stages' reach every word. Without
    /// `DeviceColorConversion` where no store of the run converts (`stores_floats_whole`).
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

    /// Every note the run's modules recorded.
    pub fn all_notes(&self) -> impl Iterator<Item = PrecisionNote> + '_ {
        self.modules
            .iter()
            .flat_map(|module| module.precision.iter().copied())
    }

    fn strategy_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.modules
            .iter()
            .flat_map(|module| module.strategies.iter().map(String::as_str))
    }

    /// `candidate` judged against Metal's `golden` word by word ([`judge`]) for an observation of
    /// `case`: by the notes the run recorded that reach each word, over the words its
    /// [`ExecutedCensus::output_words`] describes, or, for a row without them, words of the
    /// output's declared lanes that every note reaches. A fast trigonometric word outside Metal's
    /// bound is reached by none (`fast_trig`).
    pub fn judge(&self, case: &AuthoredCase, golden: &[u8], candidate: &[u8]) -> Judgement {
        let words = self
            .output_words
            .clone()
            .unwrap_or_else(|| crate::check::output_words::output_words_by_format(case));
        let words = crate::fast_trig::bounded(case, words, candidate);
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
        ComparisonClass::derive(self.all_notes(), self.strategy_names())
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
