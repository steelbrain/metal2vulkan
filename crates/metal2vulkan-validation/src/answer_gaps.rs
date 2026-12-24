//! The answer gaps: the committed cases whose answer differs from Metal's where Metal permits both
//! answers and Vulkan has no way to give Metal's.
//!
//! The list ([`AnswerGaps`], `references/answer-gaps.json`) is data a person reviewed. Only the
//! executor reads it, when it judges a run ([`AnswerGaps::holding_open`],
//! `candidate::engine::difference_status`): a listed case's difference is a mismatch that names its
//! gap, never a noted difference. Translation and classification never read it.

use crate::case::Stage;
use crate::check::CheckedCase;
use crate::companion::Companion;
use crate::observation::validate_hash;
use crate::observation_contract::words::Judgement;
use crate::source::SourceRow;
use metal2vulkan::pipeline::PrecisionNote;
use metal2vulkan_air::abi::{Builtin, ParamRole};
use serde::{Deserialize, Serialize};
use std::borrow::Borrow;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Why a case's answer differs from Metal's where no refusal stands: the case runs, and its answer
/// is one Metal's API permits, not the reference's, where no Vulkan mechanism gives the
/// reference's. A mismatch under a gap is still counted as a mismatch, with the gap named as its
/// reason, on every device: every gap stays open until an exact emulation exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerGap {
    /// The device may run a fragment subgroup of fewer than 8 lanes, two quads. Metal's
    /// simdgroup is 32 lanes, and Metal permits a partly occupied one: the product runs a narrower
    /// fragment subgroup as such a simdgroup (`Tier::PartialFragment`), so the device's answer is
    /// a valid Metal answer, but not the reference's where the case counts quads of its draw
    /// that share a simdgroup on Apple's GPU and cannot share a subgroup of one quad. Vulkan has
    /// no way to widen a fragment subgroup: a device with the gap states one size for its
    /// fragment stage (`[minSubgroupSize, maxSubgroupSize]` is `[4, 4]` on arm64 lavapipe, the
    /// measured one), so no required size reaches 32 lanes, and nothing relates the invocations
    /// of two subgroups. A function whose answer reads the simdgroup's members records
    /// `PrecisionNote::FragmentSimdgroupGrouping`, which the runtime records with the state
    /// (`metal2vulkan-degrade-fragment-simdgroup-grouping`): every device takes that note, so the
    /// gap's answer always carries it.
    FragmentSubgroupUnderTwoQuads,
    /// Apple's rasterizer draws a triangle it clips as pieces, and a pixel a shared edge crosses
    /// runs its fragments once per piece, each reading that piece's coverage as `[[sample_mask]]`
    /// (measured on the M3 Max and the M4). A Vulkan device runs the pixel's fragments with the
    /// whole primitive's coverage, Metal's answer for a primitive it does not clip; no Vulkan
    /// mechanism follows Apple's clipper. A device that draws through Metal (MoltenVK) splits as
    /// Metal does and lacks the gap. A case meets it when its answer can read a split: a fragment
    /// case drawn by the generated full-screen triangle, which extends past the viewport, at more
    /// than one sample, whose function reads `[[sample_mask]]`.
    ClippedPrimitiveSplit,
    /// The device shades a triangle it clips as several triangles (lavapipe,
    /// `VK_DRIVER_ID_MESA_LLVMPIPE`, whose clipper emits the clipped polygon as a fan of
    /// triangles; measured at Mesa 26.0.8), so a quad a seam between the pieces crosses runs once
    /// per piece, each run keeping all four lanes with the other piece's covered pixels as
    /// helpers, so a helper query in either run names them, where Metal's quad, shaded once, names
    /// none. Metal permits a partly occupied quad, so the device's answer is a valid
    /// Metal answer, not the reference's; no Vulkan mechanism keeps the clipped triangle one
    /// primitive (a guard band emulated by scaling the viewport and the position is exact only
    /// within the viewport limits). No Vulkan query states the split, so the product's modules
    /// record its note on every device (`PrecisionNote::QuadsSplitByClipping`). A case meets it when its
    /// answer can read a split quad: a fragment case drawn by the generated full-screen triangle,
    /// which extends past the viewport, whose function runs a quad or simdgroup operation over
    /// its active lanes (`GroupOp::reads_active_lanes`).
    QuadsSplitByClipping,
    /// Helper-thread words differ from Metal: a fragment function whose answer reads which
    /// threads share its simdgroup or quad records `PrecisionNote::FragmentSimdgroupGrouping`, and
    /// one whose quad or simdgroup operation reads its active lanes under a primitive the device
    /// may clip records `PrecisionNote::QuadsSplitByClipping`, on every device; the words it writes
    /// differ from Metal's where one of those notes reaches each differing word. Neither note
    /// excuses a word. The words differ by four mechanisms (docs/VALIDATION.md, "The verdict"),
    /// the first of which, Apple's partial quads, sets every device's whole quad apart, so every
    /// device has the gap. A row's own words decide it ([`Self::held_by_words`]): the list holds
    /// no case under it.
    HelperThreadWords,
    /// Ordered fetch and blend inside one draw: a fragment function that reads a color attachment
    /// records `PrecisionNote::UnorderedFetchWithinDraw`, on every device, and the words it writes
    /// differ from Metal's where that note reaches each differing word (the note reaches every
    /// word). The note excuses none of them. Why the device's words differ is not yet read, so
    /// every device has the gap. A row's own words decide it ([`Self::held_by_words`]): the list
    /// holds no case under it.
    OrderedFetchWithinDraw,
    /// The count of a fragment function's runs: a fragment function that writes memory in a
    /// pipeline of more than one sample runs as many times per pixel as the device runs it
    /// (`PrecisionNote::DeviceFragmentRuns`), where Apple's GPUs were measured to run it once per
    /// covered sample. Documented Metal names no run count for it (MSL section 5.5 names only
    /// sample-qualified inputs, `[[sample_id]]` and `[[color(m)]]` as making a function run per
    /// sample), so a count of its runs is the device's own answer, a valid Metal answer, not the
    /// reference's; Vulkan runs a fragment shader without sample shading at least once per pixel,
    /// and no query states how many times. Every device has it, and the list's entry alone holds
    /// a case under it.
    FragmentRuns,
}

impl AnswerGap {
    /// Every gap.
    pub const ALL: [AnswerGap; 6] = [
        AnswerGap::FragmentSubgroupUnderTwoQuads,
        AnswerGap::ClippedPrimitiveSplit,
        AnswerGap::QuadsSplitByClipping,
        AnswerGap::HelperThreadWords,
        AnswerGap::OrderedFetchWithinDraw,
        AnswerGap::FragmentRuns,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::FragmentSubgroupUnderTwoQuads => "fragment_subgroup_under_two_quads",
            Self::ClippedPrimitiveSplit => "clipped_primitive_split",
            Self::QuadsSplitByClipping => "quads_split_by_clipping",
            Self::HelperThreadWords => "helper_thread_words",
            Self::OrderedFetchWithinDraw => "ordered_fetch_within_draw",
            Self::FragmentRuns => "fragment_runs",
        }
    }

    /// The notes whose words hold a mismatch under the gap, for a gap a row's words decide
    /// ([`Self::held_by_words`]); none for a gap the list holds a case under.
    pub fn notes(self) -> &'static [PrecisionNote] {
        match self {
            Self::FragmentSubgroupUnderTwoQuads
            | Self::ClippedPrimitiveSplit
            | Self::QuadsSplitByClipping
            | Self::FragmentRuns => &[],
            Self::HelperThreadWords => &[
                PrecisionNote::FragmentSimdgroupGrouping,
                PrecisionNote::QuadsSplitByClipping,
            ],
            Self::OrderedFetchWithinDraw => &[PrecisionNote::UnorderedFetchWithinDraw],
        }
    }

    /// Whether a row's words decide the gap ([`Self::held_by_words`]), so the list holds no case
    /// under it.
    pub fn decided_by_words(self) -> bool {
        !self.notes().is_empty()
    }

    /// The gap a note of which reaches every unexcused word of `judgement`, a mismatch of outputs
    /// of one length: the first of [`Self::ALL`] with a note ([`Self::notes`]) that the run
    /// recorded and that reaches each word no note excuses (`Judgement::recorded`). `None` for any
    /// other judgement, a match or a noted difference included.
    pub fn held_by_words(judgement: &Judgement) -> Option<AnswerGap> {
        if judgement.lengths_differ || judgement.unexcused == 0 {
            return None;
        }
        Self::ALL.into_iter().find(|gap| {
            gap.notes()
                .iter()
                .any(|note| judgement.recorded.get(note) == Some(&judgement.unexcused))
        })
    }

    /// Whether the answer of `checked` can meet the gap, by its structure: for the
    /// clipped-primitive split, a fragment case at more than one sample, drawn by the generated
    /// passthrough vertex function's full-screen triangle, whose fragment function has a live
    /// `[[sample_mask]]` argument; for the split quads, a fragment case drawn by that triangle
    /// whose entry calls a quad or simdgroup operation over its active lanes. The subgroup gap and
    /// the fragment runs, which the list's entry alone decides, are met by any case; a gap a row's
    /// words decide ([`Self::held_by_words`]) by none.
    pub fn met_by<S: Borrow<SourceRow>>(self, checked: &CheckedCase<S>) -> bool {
        match self {
            Self::FragmentSubgroupUnderTwoQuads | Self::FragmentRuns => true,
            Self::HelperThreadWords | Self::OrderedFetchWithinDraw => false,
            Self::QuadsSplitByClipping => {
                let shader = &checked.primary;
                shader.case.stage == Stage::Fragment
                    && matches!(shader.companion, Some(Companion::PassthroughVertex(_)))
                    && reads_active_lanes(shader.entry_ll())
            }
            Self::ClippedPrimitiveSplit => {
                let shader = &checked.primary;
                shader.case.stage == Stage::Fragment
                    && shader
                        .case
                        .raster_sample_count
                        .is_some_and(|count| count > 1)
                    && matches!(shader.companion, Some(Companion::PassthroughVertex(_)))
                    && shader.interface.params.iter().any(|param| {
                        param.live
                            && !param.binding.unused
                            && matches!(
                                param.binding.role,
                                ParamRole::Builtin(
                                    Builtin::SampleMaskIn | Builtin::PostDepthCoverage
                                )
                            )
                    })
            }
        }
    }
}

/// Whether the AIR text `ll` calls a quad or simdgroup operation whose answer depends on which
/// of its group's lanes are active, by the product's decode of the `air.*` name
/// (`GroupOp::reads_active_lanes`).
fn reads_active_lanes(ll: &str) -> bool {
    use metal2vulkan_air::intrinsics::AirIntrinsic;
    ll.lines()
        .filter(|line| line.contains("call "))
        .filter_map(|line| {
            let at = line.find("@air.")?;
            let name = &line[at + 1..];
            let end = name
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '_'))
                .unwrap_or(name.len());
            AirIntrinsic::parse(&name[..end])
        })
        .any(|op| matches!(op, AirIntrinsic::Group(g) if g.op.reads_active_lanes()))
}

/// A case listed under an answer gap.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnswerGapEntry {
    pub case_id: String,
    pub name: String,
    pub gap: AnswerGap,
    /// What was measured, and why no Vulkan mechanism gives Metal's answer.
    pub note: String,
}

/// The committed list (`references/answer-gaps.json`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnswerGaps {
    pub entries: Vec<AnswerGapEntry>,
}

impl AnswerGaps {
    /// `references/answer-gaps.json`.
    pub fn committed_path() -> PathBuf {
        metal2vulkan_devtools::validation_dir()
            .join("references")
            .join("answer-gaps.json")
    }

    /// The list at `path`, checked.
    pub fn load(path: &Path) -> Result<AnswerGaps, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        let list: AnswerGaps =
            serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
        list.check()
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(list)
    }

    /// A well-formed case ID listed once, a name and a note on every entry, and no gap a row's
    /// words decide.
    pub fn check(&self) -> Result<(), String> {
        let mut cases = BTreeSet::new();
        for entry in &self.entries {
            let at = |what: String| format!("answer gap {}: {what}", entry.case_id);
            validate_hash("case_id", &entry.case_id).map_err(at)?;
            if !cases.insert(entry.case_id.as_str()) {
                return Err(at("listed twice".into()));
            }
            if entry.name.trim().is_empty() || entry.note.trim().is_empty() {
                return Err(at("needs a name and a note".into()));
            }
            if entry.gap.decided_by_words() {
                return Err(at(format!(
                    "is listed under {}, which a row's words decide, never a list entry",
                    entry.gap.as_str()
                )));
            }
        }
        Ok(())
    }

    /// The answer gap the list holds `case_id`'s case under, among the gaps `reaches` says reach
    /// it.
    pub fn holding_open(
        &self,
        case_id: &str,
        reaches: impl Fn(AnswerGap) -> bool,
    ) -> Option<AnswerGap> {
        self.entries
            .iter()
            .find(|entry| entry.case_id == case_id && reaches(entry.gap))
            .map(|entry| entry.gap)
    }
}

#[cfg(test)]
mod tests;
