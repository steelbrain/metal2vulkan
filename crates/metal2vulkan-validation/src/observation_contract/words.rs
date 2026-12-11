//! Word by word: which recorded notes reach each word of an observation, and within what bound.
//!
//! A candidate's output is judged one 32-bit little-endian word at a time against Metal's
//! ([`judge`]). An equal word matches. A word that differs is excused only by a note that reaches
//! it ([`reach`]) and allows its difference ([`super::allowance`]): a bounded note within its bound
//! makes the word a match; a note with no bound makes it a noted difference, unless a note whose
//! difference stays a mismatch for review reaches the word too (one only recorded,
//! [`Allowance::Recorded`], with no difference told value by value); otherwise the word is a
//! mismatch, and so is the observation.
//!
//! What reaches a word is read from the case's AIR ([`OutputWords`]): for each word of the output,
//! the float lanes it holds ([`WordShape`]) and the operation families whose results feed it
//! ([`Family`]). A note recorded by the module whose entry writes the output reaches the words its
//! operations feed; a note of any other module (another stage of a render pipeline, the pass)
//! reaches every word, as does any note of a word the scan could not follow
//! ([`Family::Unknown`]).

use super::comparison::{
    allowance, lane_within, value_difference, Allowance, FloatLane, LaneTolerance, UlpTable,
};
use metal2vulkan::pipeline::PrecisionNote;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};

/// An operation family whose result can feed an output word, as the case's AIR shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    /// `fadd`, `fsub`, `fmul`, `fneg`, `fcmp`, a conversion to or from a float format (a cast or
    /// `air.convert`), `llvm.fabs` and `llvm.copysign`.
    FloatArithmetic,
    /// `fdiv` and `frem`.
    Division,
    /// `air.fma`, `air.mad`, `llvm.fma` and `llvm.fmuladd`.
    Fma,
    /// `air.dot`.
    Dot,
    /// `air.mix`.
    Mix,
    /// The minimum and maximum functions: `air.fmin`, `air.fmax`, `air.min`, `air.max`,
    /// `air.clamp`, `air.fmin3`, `air.fmax3`, `air.fmedian3`, `air.saturate`, `llvm.minnum` and
    /// `llvm.maxnum`.
    MinMax,
    /// Every other float function of the math family (`air.sqrt`, `air.sin`, `air.pow`,
    /// `air.fract`, `air.ldexp`, ...), and `llvm.sqrt`, `llvm.exp2` and `llvm.log2`.
    Function,
    /// `air.pack` and `air.unpack`.
    Pack,
    /// A texture's or a sampler's operation.
    Texture,
    /// A simdgroup or quad operation, a derivative, a simdgroup matrix, a thread's place in its
    /// simdgroup or quad, and whether it is a helper thread.
    Group,
    /// A fragment function's input: a varying, a fragment built-in, an interpolant's
    /// interpolation.
    StageInput,
    /// A `half`-typed operation, or a conversion to or from `half`: `fadd`, `fsub`, `fmul`,
    /// `fdiv`, `frem` or `fneg` whose result is a `half` or a vector of them, a cast between a
    /// float and another number whose result or operand is one, and a call of a family above whose
    /// result or an argument is one. It feeds beside the operation's own family; a move (a load,
    /// a select, a bitcast, a lane move) is no operation.
    HalfArithmetic,
    /// Another thread of the kernel may write the word: a store the scan cannot place among the
    /// bytes of its own thread.
    Unordered,
    /// Anything: a load of memory the function writes, a call outside the closed intrinsic set, an
    /// intrinsic family the scan does not model, a write the scan cannot describe.
    Unknown,
}

impl Family {
    const ALL: [Family; 14] = [
        Family::FloatArithmetic,
        Family::Division,
        Family::Fma,
        Family::Dot,
        Family::Mix,
        Family::MinMax,
        Family::Function,
        Family::Pack,
        Family::Texture,
        Family::Group,
        Family::StageInput,
        Family::HalfArithmetic,
        Family::Unordered,
        Family::Unknown,
    ];

    fn bit(self) -> u16 {
        1 << (self as u16)
    }
}

/// A set of [`Family`]s, serialized as the sorted list of its members.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Families(u16);

impl Families {
    /// No family: an input, a constant, or a byte nothing writes.
    pub const NONE: Families = Families(0);

    /// The set of `families`.
    pub fn of(families: &[Family]) -> Families {
        families
            .iter()
            .fold(Families::NONE, |set, family| set.with(*family))
    }

    /// `self` and `family`.
    pub fn with(self, family: Family) -> Families {
        Families(self.0 | family.bit())
    }

    /// `self` and `other`.
    pub fn union(self, other: Families) -> Families {
        Families(self.0 | other.0)
    }

    /// Whether `family` is a member.
    pub fn contains(self, family: Family) -> bool {
        self.0 & family.bit() != 0
    }

    /// Whether `self` and `other` share a member.
    pub fn meets(self, other: Families) -> bool {
        self.0 & other.0 != 0
    }

    /// The members, in order.
    pub fn iter(self) -> impl Iterator<Item = Family> {
        Family::ALL
            .into_iter()
            .filter(move |family| self.contains(*family))
    }
}

impl Serialize for Families {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl<'de> Deserialize<'de> for Families {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let families = Vec::<Family>::deserialize(deserializer)?;
        Ok(Families::of(&families))
    }
}

/// The float lanes of one output word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordShape {
    /// One `float`.
    Float,
    /// Two 16-bit halves, the low one first; each a `half` where `true`, and compared bit for bit
    /// otherwise.
    Halves { low: bool, high: bool },
    /// No float lane: compared bit for bit.
    Opaque,
}

/// What the case's AIR shows of one output word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WordFacts {
    pub shape: WordShape,
    /// The families whose results may feed the word.
    pub fed_by: Families,
}

impl WordFacts {
    /// A word the scan could not follow: of `shape`, fed by anything.
    pub fn unknown(shape: WordShape) -> WordFacts {
        WordFacts {
            shape,
            fed_by: Families::NONE.with(Family::Unknown),
        }
    }

    /// A word nothing writes: compared bit for bit, reached by no note.
    pub const UNWRITTEN: WordFacts = WordFacts {
        shape: WordShape::Opaque,
        fed_by: Families::NONE,
    };
}

/// What the case's AIR shows of every word of an output: word `i` has the facts
/// `words[i % words.len()]`, until `written_words` (where set), from which on no thread writes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputWords {
    pub words: Vec<WordFacts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub written_words: Option<u64>,
}

impl OutputWords {
    /// Every word alike.
    pub fn uniform(facts: WordFacts) -> OutputWords {
        OutputWords {
            words: vec![facts],
            written_words: None,
        }
    }

    /// The facts of word `index`.
    pub fn word(&self, index: usize) -> WordFacts {
        if self
            .written_words
            .is_some_and(|written| index as u64 >= written)
        {
            return WordFacts::UNWRITTEN;
        }
        match self.words.len() {
            0 => WordFacts::unknown(WordShape::Opaque),
            len => self.words[index % len],
        }
    }
}

/// Which words a note reaches when its module writes the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// Every word: the note is the pipeline's or the pass's, decides which invocations run, or
    /// concerns a move no operation family marks.
    Every,
    /// The words these families feed.
    Families(Families),
}

/// Every float-valued family: the operations whose float results a float format's note can
/// concern.
const ANY_FLOAT: [Family; 10] = [
    Family::FloatArithmetic,
    Family::Division,
    Family::Fma,
    Family::Dot,
    Family::Mix,
    Family::MinMax,
    Family::Function,
    Family::Pack,
    Family::Texture,
    Family::Group,
];

/// The operations whose results each note concerns, as its documentation names them: the
/// words a note recorded by the module whose entry writes the output reaches.
pub fn reach(note: PrecisionNote) -> Reach {
    use Family as F;
    use PrecisionNote as N;
    let families = |families: &[Family]| Reach::Families(Families::of(families));
    match note {
        N::F16FmaDoubleRounding | N::NativeFma => families(&[F::Fma]),
        N::Fp8Value => families(&[F::FloatArithmetic]),
        N::NativeDivision => families(&[F::Division]),
        N::NativeDot => families(&[F::Dot]),
        N::NativeMix => families(&[F::Mix]),
        N::NativeMinMax => families(&[F::MinMax]),
        N::NativeTranscendentals => families(&[F::Function]),
        N::DeviceTranscendentals => {
            families(&[F::Function, F::Division, F::Fma, F::Dot, F::Mix, F::MinMax])
        }
        N::DeviceArithmetic => families(&[F::Division, F::Fma, F::Dot, F::Function, F::Group]),
        N::FastMathRewrites => families(&[F::FloatArithmetic, F::Fma]),
        N::DevicePackConversion => families(&[F::Pack, F::Texture]),
        // The device's rounding of a `half` (its conversion pair, or its 16-bit arithmetic, which
        // a driver may leave unrounded): only the words `half` arithmetic feeds.
        N::NativeHalfConversion => families(&[F::HalfArithmetic]),
        N::DeviceDenormals
        | N::DeviceNanEncoding
        | N::DeviceSignedZeroInfNan
        | N::DeviceHalfDenormals
        | N::NativeHalfQuantize => families(&ANY_FLOAT),
        N::GradFromBias
        | N::PixelSamplerScaling
        | N::ArgumentPixelSamplerScaling
        | N::BicubicFilterArithmetic
        | N::RestrictedDepthRange
        | N::CubeGradientFootprint
        | N::HalfTexelConversion
        | N::SrgbTexelDecode
        | N::ViewBaseTexelOffset
        | N::LinkedSamplerNumbering
        | N::DeviceSampling
        | N::DeviceTexelConversion
        | N::DeviceSampleLevel
        | N::CappedLodBias
        | N::CompressedTexelDecode
        | N::SwizzledOpaqueBlackBorder
        | N::PlaneSampleConversion => families(&[F::Texture]),
        N::ReductionOrder
        | N::QuadsCountedBeforeDiscard
        | N::QuadsSplitByClipping
        | N::FragmentSimdgroupGrouping
        | N::VertexSimdgroupGrouping
        | N::UnmeasuredGroupSpeculation => families(&[F::Group]),
        N::DeviceReconvergence => families(&[F::Group, F::Texture]),
        N::DeviceInterpolation
        | N::ExtrapolatedInterpolation
        | N::DeviceInterpolationOffset
        | N::MultisamplePosition => families(&[F::StageInput]),
        N::SimdgroupAccessOrder => families(&[F::Unordered]),
        // A NaN's bits are the device's wherever it reads a `half` from its bits or moves a
        // `float`, which no operation family marks: the note reaches every float lane, and its
        // bound excuses only two NaNs there.
        N::NativeNanEncoding => Reach::Every,
        N::DeviceRayIntersection
        | N::TessellationWinding
        | N::TessellationFactorEdgeCases
        | N::TessellationFactorScale
        | N::TessellationFactorInstance
        | N::TessellationFractionalSpacing
        | N::TessellationTriangleOrder
        | N::FunctionStorageAssumed
        | N::DeviceColorConversion
        | N::BlendedWriteRounding
        | N::RotatedBlendRounding
        | N::ExtendedRangeBlend
        | N::ExtendedRangeBlendWindow
        | N::ExtendedRangeFetch
        | N::HalfOutputPrecision
        | N::HalfOutputFastMathBlend
        | N::DevicePointSize
        | N::ClippedCoverageSplit
        | N::LoopedSampleOutputs
        | N::DeviceVertexConversion
        | N::CoverageReadsRoundedAlpha
        | N::DeviceAlphaCoverage
        | N::UnorderedFetchWithinDraw
        | N::NativeLogicOperation
        | N::SnormMinimumKept
        | N::DeviceDepthBias
        | N::DepthDenormals
        | N::DeviceFilteredMipmaps
        | N::DeviceRoundedResolve
        | N::SharedExponentKept
        | N::DeviceLineRasterization
        | N::DeviceFragmentRuns
        | N::DeviceOcclusionCount
        | N::RestrictedDepthUpload
        | N::StencilOutputOverlap
        | N::RoundedSampleDepthCopy => Reach::Every,
    }
}

/// One recorded note as the judge reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RecordedNote {
    pub note: PrecisionNote,
    /// The note's module writes the output: the word's families say whether it reaches it
    /// ([`reach`]). A note of any other module reaches every word.
    pub writer: bool,
}

/// The verdict of an observation judged word by word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every word equals Metal's, or differs within a bounded note that reaches it.
    Match,
    /// Every differing word is excused, at least one only by a note with no bound.
    Noted,
    /// A word no reaching note excuses, or outputs of different lengths.
    Mismatch,
}

/// How each word of an observation compared with Metal's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Judgement {
    /// The words compared (a trailing partial word counts as one).
    pub words: usize,
    /// The words equal to Metal's.
    pub exact: usize,
    /// The differing words a bounded note excuses, by the note that excused the first differing
    /// lane.
    pub bounded: BTreeMap<PrecisionNote, usize>,
    /// The differing words only a note with no bound excuses, by the note that excused the first
    /// lane it excused.
    pub noted: BTreeMap<PrecisionNote, usize>,
    /// The differing words no reaching note excuses.
    pub unexcused: usize,
    /// For each note whose allowance is only recorded ([`Allowance::Recorded`]), the unexcused
    /// words it reaches: it excuses none of them, but an answer gap of the note holds them open
    /// (`c3::AnswerGap::held_by_words`).
    pub recorded: BTreeMap<PrecisionNote, usize>,
    /// The differing words the scan could not follow ([`Family::Unknown`]): every note reaches
    /// them.
    pub fallback: usize,
    /// The first unexcused word: its index, Metal's word and the candidate's.
    pub first_unexcused: Option<(usize, u32, u32)>,
    /// The outputs' lengths differ.
    pub lengths_differ: bool,
}

impl Judgement {
    /// The judgement of outputs that differ in a way no word can be judged: in length, or by a
    /// rule outside the words (an out-of-bounds target's).
    pub fn refused() -> Judgement {
        Judgement {
            lengths_differ: true,
            ..Judgement::default()
        }
    }

    pub fn verdict(&self) -> Verdict {
        if self.lengths_differ || self.unexcused > 0 {
            Verdict::Mismatch
        } else if !self.noted.is_empty() {
            Verdict::Noted
        } else {
            Verdict::Match
        }
    }

    /// The differing words a bounded note excuses.
    pub fn bounded_words(&self) -> usize {
        self.bounded.values().sum()
    }

    /// The differing words only a note with no bound excuses.
    pub fn noted_words(&self) -> usize {
        self.noted.values().sum()
    }
}

/// One lane of a word: its format, or bits compared exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Float(FloatLane),
    Opaque,
}

/// How a lane's difference is excused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Excuse {
    Bounded(PrecisionNote),
    Noted(PrecisionNote),
}

/// Judge `candidate` against Metal's `golden` word by word under the recorded `notes`, with
/// `reduction` the reassociation table of the float sums the census records (`None` where it names
/// none [`super::reduction_table`] bounds), over the words `words` describes.
pub fn judge(
    notes: &[RecordedNote],
    reduction: Option<UlpTable>,
    words: &OutputWords,
    golden: &[u8],
    candidate: &[u8],
) -> Judgement {
    let notes = notes.iter().copied().collect::<BTreeSet<_>>();
    let mut judgement = Judgement {
        words: golden.len().div_ceil(4),
        ..Judgement::default()
    };
    if golden.len() != candidate.len() {
        judgement.lengths_differ = true;
        return judgement;
    }
    for (index, (metal, device)) in golden.chunks(4).zip(candidate.chunks(4)).enumerate() {
        if metal == device {
            judgement.exact += 1;
            continue;
        }
        let facts = words.word(index);
        if facts.fed_by.contains(Family::Unknown) {
            judgement.fallback += 1;
        }
        let mut bounded = None;
        let mut noted = None;
        let mut excused = true;
        for (lane, start, end) in lanes(facts.shape, metal.len()) {
            let (metal, device) = (bits(&metal[start..end]), bits(&device[start..end]));
            if metal == device {
                continue;
            }
            match excuse(&notes, reduction, facts.fed_by, lane, metal, device) {
                Some(Excuse::Bounded(note)) => {
                    bounded.get_or_insert(note);
                }
                Some(Excuse::Noted(note)) => {
                    noted.get_or_insert(note);
                }
                None => excused = false,
            }
        }
        match (excused, noted, bounded) {
            // A word whose bytes differ has a differing lane, so a word no lane excuses is
            // unexcused.
            (false, ..) | (true, None, None) => {
                judgement.unexcused += 1;
                if judgement.first_unexcused.is_none() {
                    judgement.first_unexcused = Some((index, bits(metal), bits(device)));
                }
                let recorded = notes
                    .iter()
                    .filter(|recorded| {
                        allowance(recorded.note) == Allowance::Recorded
                            && reaches(**recorded, facts.fed_by)
                    })
                    .map(|recorded| recorded.note)
                    .collect::<BTreeSet<_>>();
                for note in recorded {
                    *judgement.recorded.entry(note).or_default() += 1;
                }
            }
            (true, Some(note), _) => *judgement.noted.entry(note).or_default() += 1,
            (true, None, Some(note)) => *judgement.bounded.entry(note).or_default() += 1,
        }
    }
    judgement
}

/// The lanes of a word of `shape` that holds `len` bytes (4, or fewer for a trailing word), with
/// their byte ranges.
fn lanes(shape: WordShape, len: usize) -> Vec<(Lane, usize, usize)> {
    let half = |is_half: bool| {
        if is_half {
            Lane::Float(FloatLane::Half)
        } else {
            Lane::Opaque
        }
    };
    match (shape, len) {
        (WordShape::Float, 4) => vec![(Lane::Float(FloatLane::Float), 0, 4)],
        (WordShape::Halves { low, high }, 4) => vec![(half(low), 0, 2), (half(high), 2, 4)],
        (WordShape::Halves { low, .. }, 2) => vec![(half(low), 0, 2)],
        _ => vec![(Lane::Opaque, 0, len)],
    }
}

/// The little-endian value of up to four bytes.
fn bits(bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .rev()
        .fold(0, |bits, &byte| (bits << 8) | u32::from(byte))
}

/// The first excuse a reaching note gives lane `lane` (Metal's bits `metal`, the device's
/// `device`) of a word `fed_by` feeds: a bounded note within its bound before any note with no
/// bound. A reaching note whose difference stays a mismatch for review leaves no excuse but a
/// bound's: a note with no bound excuses nothing beside it. Such a note is only recorded
/// ([`Allowance::Recorded`]) and has no difference told value by value ([`value_difference`]):
/// `DeviceNanEncoding`, whose NaN encodings C3 judges value by value, neither excuses a word nor
/// holds one.
fn excuse(
    notes: &BTreeSet<RecordedNote>,
    reduction: Option<UlpTable>,
    fed_by: Families,
    lane: Lane,
    metal: u32,
    device: u32,
) -> Option<Excuse> {
    let float = match lane {
        Lane::Float(format) => Some(format),
        Lane::Opaque => None,
    };
    let mut noted = None;
    let mut for_review = false;
    for recorded in notes {
        let note = recorded.note;
        if !reaches(*recorded, fed_by) {
            continue;
        }
        let within = match (allowance(note), float) {
            (Allowance::Lanes(table), Some(format)) => {
                lane_within(format, table.lane(format), metal, device)
            }
            (Allowance::Reduction, format) => match (reduction, format) {
                (Some(table), Some(format)) => {
                    lane_within(format, table.lane(format), metal, device)
                }
                // A reduction no table bounds explains a difference without bounding it.
                (None, _) => {
                    noted.get_or_insert(note);
                    false
                }
                (Some(_), None) => false,
            },
            (Allowance::DenormalBoundary, Some(format)) => both_tiny(format, metal, device),
            (Allowance::BothNan, Some(format)) => is_nan(format, metal) && is_nan(format, device),
            (Allowance::HalfTexel, Some(FloatLane::Half)) => {
                lane_within(FloatLane::Half, LaneTolerance { ulps: 1 }, metal, device)
                    || largest_beside_infinity(metal, device)
            }
            (Allowance::Unbounded, _) => {
                noted.get_or_insert(note);
                false
            }
            (Allowance::Recorded, _) => {
                for_review |= value_difference(note).is_none();
                false
            }
            _ => false,
        };
        if within {
            return Some(Excuse::Bounded(note));
        }
    }
    if for_review {
        return None;
    }
    noted.map(Excuse::Noted)
}

/// Whether `recorded` reaches a word `fed_by` feeds.
fn reaches(recorded: RecordedNote, fed_by: Families) -> bool {
    if !recorded.writer || fed_by.contains(Family::Unknown) {
        return true;
    }
    match reach(recorded.note) {
        Reach::Every => true,
        Reach::Families(families) => families.meets(fed_by),
    }
}

/// The magnitude bits of the smallest normal of `format`, and its sign bit.
fn smallest_normal(format: FloatLane) -> (u32, u32) {
    match format {
        FloatLane::Half => (0x0400, 0x8000),
        FloatLane::Float => (0x0080_0000, 0x8000_0000),
    }
}

/// Whether both lanes are a zero, a denormal or the smallest normal of `format`, of one sign
/// unless one of them is a zero.
pub fn both_tiny(format: FloatLane, metal: u32, device: u32) -> bool {
    let (normal, sign) = smallest_normal(format);
    let magnitude = |bits: u32| bits & (sign - 1);
    let tiny = |bits: u32| magnitude(bits) <= normal;
    tiny(metal)
        && tiny(device)
        && (magnitude(metal) == 0 || magnitude(device) == 0 || metal & sign == device & sign)
}

/// Whether `bits` is a NaN of `format`.
fn is_nan(format: FloatLane, bits: u32) -> bool {
    let (exponent, mantissa) = match format {
        FloatLane::Half => (0x7c00, 0x03ff),
        FloatLane::Float => (0x7f80_0000, 0x007f_ffff),
    };
    bits & exponent == exponent && bits & mantissa != 0
}

/// Whether one `half` is the largest finite value and the other the infinity, of one sign.
fn largest_beside_infinity(metal: u32, device: u32) -> bool {
    let pair = [metal & 0x7fff, device & 0x7fff];
    metal & 0x8000 == device & 0x8000 && (pair == [0x7bff, 0x7c00] || pair == [0x7c00, 0x7bff])
}

#[cfg(test)]
mod tests;
