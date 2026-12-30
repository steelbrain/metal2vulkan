//! The stage-IO interface of one vertex or fragment function: the plain-data contract between
//! `lower::stage_io` and link.
//!
//! A stage module declares its user interface variables with relocatable `Location` literals, each
//! keyed by a [`VaryingKey`]. This module says what every key *is*, so link numbers them without
//! reading AIR or the module's words:
//!
//! - [`IoRole::Attribute`]: a vertex input (`[[attribute(n)]]`), fetched by fixed-function vertex
//!   input. Link gives it a location and describes it in `VertexInputState`.
//! - [`IoRole::Varying`]: a vertex output or fragment input, matched across the two stages by its
//!   AIR user key (the Metal linking rule). Both stages use the same [`VaryingKey`] for one user
//!   key, so one `LinkTable.locations` entry numbers both sides.
//! - [`IoRole::Color`]: a fragment color output (`[[color(n), index(i)]]`). Its location must be
//!   the attachment `n` (Vulkan's fragment output location is the color attachment index).
//! - [`IoRole::ViewportIndex`]: the `[[viewport_array_index]]` a vertex function writes, as
//!   written, carried to a fragment function that reads it. A flat `uint` varying for link, one key
//!   ([`VaryingKey::viewport_index`]) on both sides.
//! - [`IoRole::RenderTargetArrayIndex`]: the `[[render_target_array_index]]` a vertex function
//!   writes, as written, carried to a fragment function that reads it. A flat `uint` varying for
//!   link, one key ([`VaryingKey::render_target_array_index`]) on both sides.
//! - [`IoRole::PrimitiveId`]: Metal's `[[primitive_id]]` behind a post-tessellation vertex
//!   function, which writes the patch's position in its draw. A flat `uint` varying for link, one
//!   key ([`VaryingKey::primitive_id`]) on both sides.
//! - [`IoRole::IndirectCommand`]: the indirect command a draw of a multi-draw over an indirect
//!   command buffer's records is, which the vertex function hands its fragment function. A flat
//!   `uint` varying for link, one key ([`VaryingKey::indirect_command`]) on both sides.
//!
//! The roles live in disjoint key namespaces ([`VaryingKey::user`], [`VaryingKey::attribute`],
//! [`VaryingKey::color`], [`VaryingKey::viewport_index`],
//! [`VaryingKey::render_target_array_index`],
//! [`VaryingKey::primitive_id`], [`VaryingKey::indirect_command`]): the key bytes start with a namespace tag, so no AIR user key can collide with another role's key. Keys stay opaque to
//! link; it reads the role here, never the bytes.
//!
//! Every interface variable is 32-bit (narrow varyings and `half` color outputs are widened at the
//! interface, so none needs `storageInputOutput16`);
//! [`IoType::source_bits`] keeps the AIR element width for format checks. An attribute or color
//! takes one whole location; a user varying takes one location at
//! component 0 unless link packs varyings into shared locations, for which the module decorates
//! every varying with a relocatable `Component`.
//!
//! A vertex attribute the function fetches in the shader ([`StageIo::pulled`]) has no `Location`;
//! it is listed with the fetch it was compiled under, so link can check the pipeline's vertex
//! descriptor projects to the same fetch. A kernel's `[[stage_in]]` attributes
//! ([`StageIo::stage_in`]) are listed the same way with the stage-input descriptor's fetch, which
//! the compute pipeline checks.

use std::collections::BTreeMap;

use crate::error::{DescriptorError, Error};
use crate::lower::stage_io::fetch::AttributeClass;
use crate::metal;
use crate::pipeline::descriptor::StageInputDescriptor;
use crate::pipeline::lower_inputs::{ColorForm, HeldColor, VertexFetch};
use crate::pipeline::sym::{AirUserKey, VaryingKey};

/// Key namespace tags (the first key byte).
const USER: u8 = 0;
const ATTRIBUTE: u8 = 1;
const COLOR: u8 = 2;
const VIEWPORT_INDEX: u8 = 3;
const RENDER_TARGET_ARRAY_INDEX: u8 = 4;
const PRIMITIVE_ID: u8 = 9;
const INDIRECT_COMMAND: u8 = 10;

impl VaryingKey {
    /// The key of the user varying with AIR user key `k` (vertex output and fragment input).
    pub fn user(k: &[u8]) -> VaryingKey {
        let mut b = Vec::with_capacity(k.len() + 1);
        b.push(USER);
        b.extend_from_slice(k);
        VaryingKey(AirUserKey(b.into()))
    }

    /// The key of vertex attribute `index` (`[[attribute(index)]]`).
    pub fn attribute(index: u32) -> VaryingKey {
        let mut b = vec![ATTRIBUTE];
        b.extend_from_slice(&index.to_le_bytes());
        VaryingKey(AirUserKey(b.into()))
    }

    /// The key of fragment color output `attachment` with dual-source index `index`.
    pub fn color(attachment: u32, index: u32) -> VaryingKey {
        let mut b = vec![COLOR];
        b.extend_from_slice(&attachment.to_le_bytes());
        b.extend_from_slice(&index.to_le_bytes());
        VaryingKey(AirUserKey(b.into()))
    }

    /// The key of the raw viewport index a vertex function writes and a fragment function reads
    /// (`IoRole::ViewportIndex`).
    pub fn viewport_index() -> VaryingKey {
        VaryingKey(AirUserKey(vec![VIEWPORT_INDEX].into()))
    }

    /// The key of the raw render target slice index a vertex function writes and a fragment
    /// function reads (`IoRole::RenderTargetArrayIndex`).
    pub fn render_target_array_index() -> VaryingKey {
        VaryingKey(AirUserKey(vec![RENDER_TARGET_ARRAY_INDEX].into()))
    }

    /// The key of the primitive ID a vertex function writes and a fragment function reads as
    /// `[[primitive_id]]` (`IoRole::PrimitiveId`).
    pub fn primitive_id() -> VaryingKey {
        VaryingKey(AirUserKey(vec![PRIMITIVE_ID].into()))
    }

    /// The key of the indirect command a vertex function hands its fragment function
    /// (`IoRole::IndirectCommand`).
    pub fn indirect_command() -> VaryingKey {
        VaryingKey(AirUserKey(vec![INDIRECT_COMMAND].into()))
    }
}

/// A fragment function's `float` or `half` output to a color attachment whose format converts it
/// (`StageIo::float_colors`): what link reads to note the device's conversion of it under a
/// pipeline's attachment (`color_writes::conversion_notes`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FloatColor {
    /// The output's lanes.
    pub lanes: u8,
    /// The output is a `half` (else a `float`).
    pub half: bool,
    /// Every value the function returns there is a constant none of whose lanes is a NaN
    /// (`stage_io::returns_no_nan`), so the output stores no NaN.
    pub nan_free: bool,
}

/// The stage-IO interface of one function (empty for kernels).
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageIo {
    /// Declared user input variables (vertex attributes or fragment varyings), in parameter
    /// order.
    pub inputs: Vec<IoVariable>,
    /// Declared user output variables (vertex varyings or fragment colors), in the order of the
    /// entry's outputs.
    pub outputs: Vec<IoVariable>,
    /// The builtins the module declares, sorted.
    pub builtins: Vec<StageBuiltin>,
    /// The vertex attributes the function fetches in the shader (`VertexFetch::Pulled`), sorted by
    /// attribute index. They have no `Location`: each reads the storage buffer
    /// `ResourceSlot{Vertex, Buffer, buffer_index}` its fetch names.
    pub pulled: Vec<PulledInput>,
    /// The kernel `[[stage_in]]` attributes the function fetches in the shader, sorted by attribute
    /// index, each with the fetch it was compiled under; they read the kernel buffer slots their
    /// fetches name.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stage_in: Vec<StageInInput>,
    /// The fragment function was compiled for a render pipeline that rasterizes more than one
    /// sample (`LoweringInputs::multisampled`): it reads `[[position]]`'s x and y as
    /// `floor(FragCoord.xy) + 0.5`, the pixel center Metal reads in every invocation, whatever
    /// samples the invocation shades.
    #[cfg_attr(feature = "serde", serde(default))]
    pub multisampled: bool,
    /// Under `multisampled`, the function reads its center-sampled varyings at the pixel center,
    /// as Metal does in every invocation: through `InterpolateAtOffset` at offset 0, the pixel
    /// center (GLSL.std.450). Without it they read wherever the device evaluates an
    /// undecorated input.
    #[cfg_attr(feature = "serde", serde(default))]
    pub varyings_at_pixel: bool,
    /// The fragment function may read `[[position]]`'s z or w: anything but its x and y lanes.
    /// Metal reads them at the pixel center in every invocation, and Vulkan evaluates them where
    /// it shades, a sample under sample shading.
    #[cfg_attr(feature = "serde", serde(default))]
    pub position_depth: bool,
    /// How a fragment function that reads `[[sample_mask]]` and that Metal runs once per covered
    /// sample reads the pixel's coverage in each of those runs ([`CoverageLoop`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub coverage_loop: CoverageLoop,
    /// How each color attachment the fragment function writes holds its output
    /// (`LoweringInputs::held_colors`), by color index, as far as the function goes by it: the
    /// rules, the second output's lanes and the form of one it writes a first output to, the
    /// rotation of one it writes either output to, and the codes of an extended UNORM one it only
    /// reads through the element pushed for it (`PushField::FetchedColor`), whose texel the read
    /// decodes. An output variable to an attachment of another form than its own is declared as
    /// the image holds it ([`StageIo::declared_type`]; the variable's `ty` stays the Metal
    /// output's, which link checks against the attachment's format). Link gives the attachment its
    /// image's format, mask and blend, and refuses a stage compiled for another map than the
    /// pipeline's (`NeedsInput(ColorWrites)`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub held_colors: BTreeMap<u32, HeldColor>,
    /// The `float` and `half` outputs of dual-source index 0 the fragment function writes, by color
    /// index ([`FloatColor`]). Link reads them to note the device's conversion of each output under the pipeline's own attachment
    /// (`color_writes::conversion_notes`). Those notes are the pipeline's, outside the module that
    /// pipelines of other formats of the same words share.
    #[cfg_attr(feature = "serde", serde(default))]
    pub float_colors: BTreeMap<u32, FloatColor>,
    /// The attachments among `held_colors` whose float writes the function rounds in the shader,
    /// sorted: those with a half-float channel under `TextureWriteRoundingMode::NearestEven`
    /// (`color_writes::HALF_NEAREST`), which no device's conversion gives
    /// (`StageModule::rounded_colors`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub rounded_colors: Vec<u32>,
    /// The input attachments the fragment function reads as `float` texels through the device's
    /// decode: a render pipeline whose attachment there has an 8-bit sRGB format records
    /// `PrecisionNote::SrgbTexelDecode` for the stage (`color_writes::pipeline_writes`), the
    /// device's sRGB decode standing for Metal's twelve-bit table.
    #[cfg_attr(feature = "serde", serde(default))]
    pub decoded_fetches: std::collections::BTreeSet<u32>,
    /// The function writes color 0's alpha as one, ahead of its own conversions
    /// (`LoweringInputs::opaque_color`): link leaves Vulkan's alpha to one off, and refuses a stage
    /// that does so where the pipeline does not, or the other way round
    /// (`NeedsInput(ColorWrites)`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub opaque_color: bool,
    /// The inputs the fragment function reads per primitive (`PerPrimitiveEXT`), sorted: those
    /// of the keys its mesh render pipeline's mesh function writes per primitive
    /// (`LoweringInputs::primitive_varyings`). Link refuses a fragment function whose list is not
    /// the pipeline's (`NeedsInput(PrimitiveVaryings)`); empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub primitive_inputs: Vec<VaryingKey>,
    /// The fragment function declares `[[early_fragment_tests]]`: Metal runs the depth and
    /// stencil tests before it, and runs it only for the fragments that pass them (under a depth
    /// compare of `Never` it never runs, a probe). What the function declares, not what the module
    /// does (a framebuffer fetch's form may add early tests, `lower::fragment`); false for every
    /// other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub early_fragment_tests: bool,
    /// The colors the fragment function writes and stores nowhere, its render pipeline having
    /// no attachment there (`LoweringInputs::unattached_colors`), sorted: no output variable at
    /// each. Link refuses the function in a pipeline with an attachment at one of them
    /// (`NeedsInput(ColorWrites)`); empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unattached_colors: Vec<u32>,
    /// The render pipeline's private masks the fragment function applies itself, by the window
    /// pixel's place in its 2x2 quad (`LoweringInputs::sample_mask`): its returns AND the
    /// pixel's into the `SampleMask` output, which [`builtins`](StageIo::builtins) then lists as
    /// `SampleMaskOut`. `None` for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub sample_mask: Option<[u32; 4]>,
    /// The render pipeline's private alpha test the fragment function runs itself
    /// (`LoweringInputs::alpha_test`): its returns kill an invocation whose color 0's alpha fails
    /// the comparison against `PushField::AlphaTestReference`. `None` for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub alpha_test: Option<crate::metal::CompareFunction>,
    /// The samplers a fragment function makes depth comparisons through, and those whose
    /// references it clamps (`LoweringInputs::depth_compare_clamp_mask`). Link refuses a function
    /// whose clamped samplers are not the pipeline's mask over its samplers
    /// (`NeedsInput(DepthCompareClamp)`). Empty for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub depth_compares: DepthCompares,
    /// The `textureWriteRoundingMode` under which a fragment function's texture writes that
    /// Apple's mode 2 stores otherwise were compiled (`LoweringInputs::texture_write_rounding`),
    /// where the function writes a `float` texel that may reach a half-float or packed
    /// small-float texture (`RG11B10Float`, `RGB9E5Float`) or a `half` texel that may reach a
    /// packed small-float one; `None` where it writes none (and for every other function). Link
    /// answers a stage whose mode is not the pipeline's `NeedsInput(ColorWrites)`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub texture_write_rounding: Option<crate::metal::TextureWriteRoundingMode>,
    /// The user varyings a vertex function writes the same value at every vertex of a primitive,
    /// sorted: computed only from constants, `constant` memory read through uniform pointers, the
    /// draw's instance, base vertex, base instance, amplification and patch, and the attributes
    /// it fetches per instance or at a constant step, never from `[[vertex_id]]` or another
    /// per-vertex input. A fragment function of its pipeline reads those it interpolates flat
    /// ([`uniform_inputs`](StageIo::uniform_inputs)). Empty for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub uniform_outputs: Vec<VaryingKey>,
    /// The `float` and `half` varyings the fragment function reads flat although it states an
    /// interpolation, because its render pipeline's vertex function writes them the same at every
    /// vertex of a primitive (`LoweringInputs::uniform_varyings`), sorted. Link refuses the
    /// function behind a vertex function whose
    /// [`uniform_outputs`](StageIo::uniform_outputs) lack one of them
    /// (`NeedsInput(UniformVaryings)`). Empty for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub uniform_inputs: Vec<VaryingKey>,
    /// The fixed-function attributes a vertex function was compiled to take as stepped per
    /// instance (`LoweringInputs::instanced_attributes`), sorted: its
    /// [`uniform_outputs`](StageIo::uniform_outputs) hold only while they are, so link refuses it
    /// behind a vertex descriptor that steps one of them per vertex
    /// (`InvalidDescriptor(VertexAttribute)`). Empty for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub instanced_attributes: Vec<u32>,
    /// The attachments a `half` color output of a module compiled without fast math
    /// (`air.compile.fast_math_disable`, safe or relaxed math) reaches, by color index, sorted.
    /// Metal stores there the `half` the function returns, blended into a 16-bit float format with
    /// each factor, product and sum rounded to `half` and into a 32-bit float one as a `float`
    /// multiply-add of it, so the function stores Metal's value wherever the attachment does not
    /// blend; the pipeline's stage records `PrecisionNote::HalfOutputPrecision` only where one of
    /// these attachments blends (`color_writes::blends_output`). A module with fast math lists its
    /// attachments in [`half_fast_colors`](Self::half_fast_colors); one naming no math mode records
    /// its note itself and lists none. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub half_blend_colors: Vec<u32>,
    /// The attachments a `float` color output (a scalar or vector of AIR's `float`) of a module
    /// compiled without fast math (`air.compile.fast_math_disable`) reaches as color attachments,
    /// by color index, sorted. Where such an attachment is a 16-bit float format that blends with
    /// factors one and zero, added, Metal keeps the destination's product by zero in the blend (a
    /// NaN of an infinite or NaN texel, `+0` of a `-0` output over a texel of `+0` or above), which
    /// no write of the output alone stores: the pipeline blends it there and
    /// its stage records `PrecisionNote::HalfOutputPrecision` (`link::graphics`). Empty for any
    /// other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub float_blend_colors: Vec<u32>,
    /// The attachments a `half` color output of a module compiled with fast math
    /// (`air.compile.fast_math_enable`) reaches as color attachments, by color index, sorted.
    /// Metal's compiler folds the attachment's blend and conversion into the function under fast
    /// math, so the pipeline's stage records `PrecisionNote::HalfOutputFastMathBlend` where one of
    /// these attachments stores some channel (`color_writes::stores_output`). One whose write mask
    /// stores none of its channels, or that the pipeline lacks, stores nothing, so no value of the
    /// output can differ there. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub half_fast_colors: Vec<u32>,
    /// The index builtins, `Layer` and `ViewportIndex`, a fragment function reads as 0 on a device
    /// that cannot declare them (`Layer` needs `geometryShader` or `shaderOutputLayer`,
    /// `ViewportIndex` `multiViewport` or `shaderOutputViewportIndex`), sorted: compiled for a
    /// pipeline where no stage writes the index (neither under
    /// `LoweringInputs::render_target_array_index_varying` nor
    /// `LoweringInputs::viewport_index_varying`),
    /// whose builtin would hold 0, which Metal's `[[render_target_array_index]]` and
    /// `[[viewport_array_index]]` read there too. Link counts each as a read of its builtin: one
    /// beside a vertex function that writes the index is `NeedsInput`, and `Layer` here makes the
    /// pipeline's [`GraphicsState::declares_layer`](crate::pipeline::graphics::GraphicsState::declares_layer).
    /// Empty for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub zero_indices: Vec<StageBuiltin>,
    /// The fragment function reads Vulkan's `Layer` for its own fetches: at the layer the fragment
    /// renders, of a colour of `LoweringInputs::arrayed_fetches`. Not among `builtins`, whose
    /// `Layer` is Metal's `[[render_target_array_index]]`, but the pipeline declares `Layer` by it
    /// ([`GraphicsState::declares_layer`](crate::pipeline::graphics::GraphicsState::declares_layer)).
    #[cfg_attr(feature = "serde", serde(default))]
    pub fetches_layer: bool,
    /// The vertex or mesh function's module states `agx.allow_mismatched_component_counts` as 1
    /// (`EntryPoint::mismatched_component_counts` of the AIR crate's `abi`), under which Metal
    /// makes a render pipeline whose fragment function reads one of the function's user
    /// varyings at another component count than the function writes (measured for a vertex
    /// function). Behind a vertex function link places a narrower input at its output, which
    /// Vulkan matches under `maintenance4` (`pipeline::link`'s varyings); a render pipeline's
    /// compile declares the output a wider input reads at the input's count
    /// (`LoweringInputs::widened_varyings`), and link answers a wider one behind a vertex
    /// function compiled without that, or either behind a mesh function,
    /// `Unsupported{UnmatchedVarying, NotImplemented}`; the same mismatch behind a function
    /// without it is Metal's link error, `NotRepresentable`. Either names its cause
    /// `VaryingCause::ComponentCount`. False for every other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub mismatched_component_counts: bool,
}

/// The samplers a fragment function makes depth comparisons through ([`StageIo::depth_compares`]),
/// as bits of Metal's `fragmentDepthCompareClampMask`: bit `s` for `[[sampler(s)]]` (`s` below
/// 16, Metal's sampler slots), bit 31 for a constexpr sampler, and bit 30
/// ([`DepthCompares::ARGUMENT`]) for an argument buffer's sampler, which no mask bit names.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthCompares {
    /// Every sampler the function compares through.
    pub samplers: u32,
    /// Those whose references the function clamps: the mask it compiled under over `samplers`.
    pub clamped: u32,
}

impl DepthCompares {
    /// The bit of a comparison through an argument buffer's sampler.
    pub const ARGUMENT: u32 = 1 << 30;
    /// The bit of a comparison through a constexpr sampler (Metal's mask bit 31, measured).
    pub const CONSTEXPR: u32 = 1 << 31;
}

/// How a fragment function reads `[[sample_mask]]` where Metal runs it once per covered sample: it
/// reads `[[sample_id]]` or a sample-qualified varying. Metal hands each of those runs the pixel's
/// whole coverage, and a Vulkan invocation under sample shading sees only its own sample's bit, so
/// such a function runs once per pixel instead, reads the coverage there, and runs its body once
/// per covered sample in a loop over the coverage's bits, each pass reading its sample's index and
/// its sample-qualified varyings at its sample. A discard ends one sample's pass, and where the
/// function takes a derivative or runs a quad operation every invocation of the quad makes a pass
/// for each sample of the pipeline, the ones its pixel does not cover as helpers. One pixel-rate invocation writes one value per
/// output, so its outputs are the last pass's (`PrecisionNote::LoopedSampleOutputs`). A function
/// that writes memory and reads neither runs as any other, as many times as the device runs it
/// (`PrecisionNote::DeviceFragmentRuns`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CoverageLoop {
    /// The function does not both read `[[sample_mask]]` and run once per sample on Metal.
    #[default]
    NotNeeded,
    /// Compiled for a multisampled pipeline (`LoweringInputs::multisampled`), the function runs
    /// once per pixel, without sample shading, and runs its body once per covered sample. Its
    /// outputs are the last pass's, written to each covered sample whose pass's sample mask keeps
    /// it, where Metal writes each sample's from that sample's run
    /// (`PrecisionNote::LoopedSampleOutputs`).
    Looped,
    /// The function loops over its covered samples when compiled for a multisampled pipeline,
    /// and was compiled without `multisampled`: link asks for it
    /// (`NeedsInput(Multisampled)`) in a pipeline of more than one sample.
    Unlooped,
    /// The function cannot loop over its covered samples: link refuses it in a pipeline of more
    /// than one sample for this reason.
    Refused(CoverageLoopRefusal),
}

/// Why a fragment function that reads `[[sample_mask]]` and runs once per sample on Metal has no
/// loop over its covered samples ([`CoverageLoop::Refused`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CoverageLoopRefusal {
    /// It runs under `[[early_fragment_tests]]`: Metal then runs only the samples that pass the
    /// tests, each reading the coverage from before them, and a Vulkan invocation reads either
    /// coverage, never both. One that reads `[[post_depth_coverage]]`, the samples that pass, loops.
    /// `Unsupported{PixelCoverageAtSampleRate, NotRepresentable}`.
    EarlyFragmentTests,
    /// It runs a simdgroup operation or a barrier: Metal's simdgroup holds the samples' own runs,
    /// which no pass of a pixel's loop holds.
    /// `Unsupported{PixelCoverageAtSampleRate, NotImplemented}`.
    SimdgroupOperations,
    /// It reads a color attachment or the imageblock, or names a raster order group: each sample's
    /// run reads its own sample's color, and what it makes of it is that sample's alone, where the
    /// loop's outputs are one pass's for every sample.
    /// `Unsupported{PixelCoverageAtSampleRate, NotImplemented}`.
    Attachments,
    /// It reads a sample-qualified varying on a device without interpolation functions
    /// (`shaderSampleRateInterpolationFunctions`, which a portability-subset device may
    /// withhold), with which each pass reads it at its sample.
    /// `Unsupported{PixelCoverageAtSampleRate}` needing that feature.
    InterpolationFunctions,
}

impl CoverageLoopRefusal {
    /// The refusal link and the compile layer return for it.
    pub(crate) fn error(self) -> Error {
        use crate::device::requirements::VkFeature;
        use crate::error::{Capability, Feature, Unsupported};
        let f = Feature::PixelCoverageAtSampleRate;
        match self {
            CoverageLoopRefusal::EarlyFragmentTests => Unsupported::not_representable(f),
            CoverageLoopRefusal::SimdgroupOperations | CoverageLoopRefusal::Attachments => {
                Unsupported::not_implemented(f)
            }
            CoverageLoopRefusal::InterpolationFunctions => Unsupported::needs(
                f,
                Capability::Feature(VkFeature::ShaderSampleRateInterpolationFunctions),
            ),
        }
        .into()
    }
}

impl StageIo {
    /// Whether the function has no stage interface.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
            && self.outputs.is_empty()
            && self.builtins.is_empty()
            && self.pulled.is_empty()
            && self.stage_in.is_empty()
    }

    /// Every variable, inputs first.
    pub fn variables(&self) -> impl Iterator<Item = &IoVariable> {
        self.inputs.iter().chain(&self.outputs)
    }

    /// Every vertex attribute the function reads, by attribute index, with the class it declares it
    /// with and the fetch it was compiled under: fixed function for an `Attribute` input
    /// variable (into an `int` one for a signed format, `VertexFetch::SignedFixedFunction`), the
    /// listed fetch for a pulled one.
    pub fn attributes(&self) -> BTreeMap<u32, (AttributeClass, VertexFetch)> {
        let class = |ty: IoType| match ty.numeric {
            IoNumeric::Float => AttributeClass::Float,
            _ if ty.source_bits == 1 => AttributeClass::Bool,
            _ => AttributeClass::Int,
        };
        let mut out = BTreeMap::new();
        for v in &self.inputs {
            if let IoRole::Attribute { index } = v.role {
                let fetch = match v.ty.numeric {
                    IoNumeric::Sint => VertexFetch::SignedFixedFunction,
                    _ => VertexFetch::FixedFunction,
                };
                out.insert(index, (class(v.ty), fetch));
            }
        }
        for p in &self.pulled {
            out.insert(p.index, (class(p.ty), p.fetch));
        }
        out
    }

    /// The vertex attributes the function reads in fixed function as a 32-bit `float` (`float`,
    /// `float2`, `float3`, `float4`), which is where link notes a narrow-float format's widening's
    /// NaN (`link::vertex::fixed_function_notes`). A `half`-declared attribute is not among them,
    /// and neither is a pulled attribute, whose decode the module holds whole.
    pub fn f32_attributes(&self) -> std::collections::BTreeSet<u32> {
        self.inputs
            .iter()
            .filter_map(|v| match v.role {
                IoRole::Attribute { index, .. }
                    if v.ty.numeric == IoNumeric::Float && v.ty.source_bits == 32 =>
                {
                    Some(index)
                }
                _ => None,
            })
            .collect()
    }

    /// The color location the fragment function writes its `[[stencil]]` output's value to
    /// ([`IoRole::StencilValue`]); `None` for a function that writes none so.
    pub fn stencil_color(&self) -> Option<u32> {
        self.outputs.iter().find_map(|v| match v.role {
            IoRole::StencilValue { attachment } => Some(attachment),
            _ => None,
        })
    }

    /// The type variable `v` is declared with: its `ty`, but for a color output of dual-source
    /// index 0 to a [`ColorForm::Raw`] attachment the raw texel's, the raw format's unsigned
    /// 32-bit components, to a [`ColorForm::Unorm`] one four 32-bit `float` components, and to a
    /// [`ColorForm::Word`] one the word's, one unsigned 32-bit component.
    pub(crate) fn declared_type(&self, v: &IoVariable) -> IoType {
        let IoRole::Color { attachment, index } = v.role else {
            return v.ty;
        };
        // An RGBX attachment Metal renders into (`ColorForm::XChannel`) whose Metal output has
        // three components (`float3`, `half3`) is declared with four, its fourth its green one.
        if matches!(self.held(attachment).form, ColorForm::XChannel) && v.ty.components == 3 {
            return IoType {
                components: 4,
                ..v.ty
            };
        }
        if index != 0 {
            return v.ty;
        }
        let (numeric, components) = match self.held(attachment).form {
            ColorForm::Word(_) => (IoNumeric::Uint, 1),
            ColorForm::Unorm(_) => (IoNumeric::Float, 4),
            ColorForm::Raw(e) => (IoNumeric::Uint, e.form.raw_components() as u8),
            ColorForm::Own | ColorForm::Rotated { .. } | ColorForm::XChannel => return v.ty,
        };
        IoType {
            numeric,
            components,
            source_bits: 32,
            bfloat: false,
        }
    }

    /// How color attachment `color` holds what the function writes there: the default where
    /// [`held_colors`](Self::held_colors) has no entry.
    pub(crate) fn held(&self, color: u32) -> HeldColor {
        self.held_colors.get(&color).copied().unwrap_or_default()
    }

    /// The entry of color attachment `color`, for the lowering to record what it goes by.
    pub(crate) fn hold(&mut self, color: u32) -> &mut HeldColor {
        self.held_colors.entry(color).or_default()
    }
}

/// A vertex attribute fetched in the shader: it has no interface variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PulledInput {
    /// The Metal attribute index.
    pub index: u32,
    /// The type the shader reads the attribute as.
    pub ty: IoType,
    /// The projection entry the function was compiled under (`VertexFetch::Pulled`).
    pub fetch: VertexFetch,
}

impl PulledInput {
    /// Attribute `index` of type `ty`, fetched by `fetch`.
    pub fn new(index: u32, ty: IoType, fetch: VertexFetch) -> PulledInput {
        PulledInput { index, ty, fetch }
    }
}

/// A kernel `[[stage_in]]` attribute: fetched in the shader, like a pulled vertex attribute.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageInInput {
    /// The Metal attribute index.
    pub index: u32,
    /// The type the shader reads the attribute as.
    pub ty: IoType,
    /// The stage-input descriptor's entries the function was compiled under.
    pub fetch: StageInFetch,
}

impl StageInInput {
    /// Attribute `index` of type `ty`, fetched by `fetch`.
    pub fn new(index: u32, ty: IoType, fetch: StageInFetch) -> StageInInput {
        StageInInput { index, ty, fetch }
    }
}

/// How one kernel `[[stage_in]]` attribute is fetched: its entries of the stage-input descriptor,
/// canonical as [`StageInputDescriptor::canonical`] writes them. Everything that changes the fetch
/// code is here; built with [`StageInFetch::of`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageInFetch {
    pub format: metal::AttributeFormat,
    /// The Metal buffer index (in the kernel's buffer argument table) the attribute's layout
    /// reads.
    pub buffer_index: u32,
    /// The attribute's byte offset in an element.
    pub offset: u32,
    /// The layout's stride: `None` for one of `MTLBufferLayoutStrideDynamic`, which the kernel
    /// reads per dispatch (`PushField::StageInStride`); `Some(0)` for a constant step, which
    /// reads no element.
    pub stride: Option<u32>,
    pub step_function: metal::StepFunction,
    /// The layout's step rate; 0 for a constant step.
    pub step_rate: u32,
    /// The index type and the Metal buffer index of the index buffer of an indexed step; `None`
    /// for any other step.
    pub index: Option<(metal::IndexType, u32)>,
}

impl StageInFetch {
    /// The fetch of attribute `attribute` under descriptor `d`: an attribute the descriptor lacks
    /// is `InvalidDescriptor(StageInputAttribute)`, one whose layout it lacks
    /// `InvalidDescriptor(StageInputLayout)`, and one whose layout steps by a vertex stage's step
    /// function `InvalidDescriptor(StageInputStepFunction)`, as Metal's pipeline creation stops
    /// it.
    pub fn of(d: &StageInputDescriptor, attribute: u32) -> Result<StageInFetch, Error> {
        use metal::StepFunction as S;
        let a = d
            .attributes
            .get(&attribute)
            .ok_or(Error::InvalidDescriptor(
                DescriptorError::StageInputAttribute { attribute },
            ))?;
        let l = d
            .layouts
            .get(&a.buffer_index)
            .ok_or(Error::InvalidDescriptor(
                DescriptorError::StageInputLayout {
                    layout: a.buffer_index,
                },
            ))?;
        if crate::pipeline::descriptor::vertex_step(l.step_function) {
            return Err(Error::InvalidDescriptor(
                DescriptorError::StageInputStepFunction {
                    layout: a.buffer_index,
                    step_function: l.step_function,
                },
            ));
        }
        let constant = l.step_function == S::Constant;
        let indexed = matches!(
            l.step_function,
            S::ThreadPositionInGridXIndexed | S::ThreadPositionInGridYIndexed
        );
        Ok(StageInFetch {
            format: a.format,
            buffer_index: a.buffer_index,
            offset: a.offset,
            stride: if constant { Some(0) } else { l.stride },
            step_function: l.step_function,
            step_rate: if constant { 0 } else { l.step_rate },
            index: indexed.then_some((d.index_type, d.index_buffer_index)),
        })
    }
}

/// One user interface variable.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IoVariable {
    /// The relocation key of its `Location`.
    pub key: VaryingKey,
    pub role: IoRole,
    pub ty: IoType,
}

/// What an interface variable is.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IoRole {
    /// Vertex attribute `index`, fetched by fixed-function vertex input, whatever its format: the
    /// format is link-time state (`VertexFetch::FixedFunction`).
    Attribute { index: u32 },
    /// A vertex output or fragment input matched by its AIR user key.
    Varying {
        user: AirUserKey,
        /// The fragment input's interpolation; `None` on a vertex output (Vulkan takes the
        /// fragment side's decorations).
        interpolation: Option<Interpolation>,
    },
    /// Fragment color output: location `attachment`, dual-source `Index` `index` (0 or 1).
    Color { attachment: u32, index: u32 },
    /// The `[[viewport_array_index]]` a vertex function writes, as written: a vertex output, and
    /// the flat input of a fragment function compiled under
    /// `LoweringInputs::viewport_index_varying` that reads `[[viewport_array_index]]`. The vertex
    /// function's `ViewportIndex` holds the index only below the draw's viewport count (0 at or
    /// past it, where Metal draws through viewport 0), and Metal's fragment function reads the
    /// index as written.
    ViewportIndex,
    /// The `[[render_target_array_index]]` a vertex function writes, as written: a vertex output
    /// in every variant, and the flat input of a fragment function compiled under
    /// `LoweringInputs::render_target_array_index_varying` that reads
    /// `[[render_target_array_index]]`. The vertex function's `Layer` holds the index only below
    /// the render pass's `renderTargetArrayLength` (0 at or past it, where Metal renders the
    /// pass's first layer), and its variant for a pass of one layer writes no `Layer`; Metal's
    /// fragment function reads the index as written in both.
    RenderTargetArrayIndex,
    /// A mesh function's per-primitive output (`air.mesh_primitive_data`), matched with a
    /// fragment input by its AIR user key like a [`IoRole::Varying`]: the module declares it one
    /// element per primitive, decorated `PerPrimitiveEXT`. The fragment input that reads it is a
    /// flat [`IoRole::Varying`] its function reads per primitive
    /// ([`StageIo::primitive_inputs`]).
    PrimitiveVarying { user: AirUserKey },
    /// Metal's `[[primitive_id]]` carried from a vertex function to its fragment function: the
    /// flat `uint` output of a post-tessellation vertex function compiled under
    /// `LoweringInputs::primitive_id_varying`, the patch's position in its draw, and the input a
    /// fragment function reads as its `[[primitive_id]]` under that field or on a device that
    /// cannot declare a fragment `PrimitiveId` (neither `geometryShader` nor
    /// `tessellationShader`), where no plain vertex function writes it.
    PrimitiveId,
    /// The indirect command a draw is, its index in its buffer: the flat `uint` output of a vertex function compiled under `LoweringInputs::indirect_records`, and the input
    /// a fragment function compiled under it finds its command's record by. No Metal function
    /// names it.
    IndirectCommand,
    /// The value of a fragment function's `[[stencil]]` output on a device without
    /// `VK_EXT_shader_stencil_export`, four `float`s at color location `attachment`, an attachment
    /// that is none of Metal's (`RuntimeFact::StencilValues`).
    StencilValue { attachment: u32 },
}

impl IoRole {
    /// Whether the role is a varying: a user varying, a raw index a vertex function writes for its
    /// fragment function, the primitive ID, or the indirect command. Link numbers these, and packs those a vertex
    /// function writes.
    pub(crate) fn is_varying(&self) -> bool {
        matches!(
            self,
            IoRole::Varying { .. }
                | IoRole::ViewportIndex
                | IoRole::RenderTargetArrayIndex
                | IoRole::PrimitiveId
                | IoRole::IndirectCommand
        )
    }
}

/// Interpolation of a fragment input.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Interpolation {
    Flat,
    Smooth {
        sampling: Sampling,
        perspective: bool,
    },
}

/// Where a smooth fragment input is sampled.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Sampling {
    Center,
    Centroid,
    Sample,
    /// An `interpolant` (Metal's pull-model interpolation): declared without `Centroid` or
    /// `Sample`, and read only through its interpolation functions, each where it says. `center`
    /// and `centroid` say whether the function reads it at the pixel center
    /// (`interpolate_at_center`), as a center-sampled input is read, and at the centroid
    /// (`interpolate_at_centroid`), as a centroid-sampled one is; `sample`, whether it reads it at
    /// a sample it names (`interpolate_at_sample`, `GLSL.std.450 InterpolateAtSample`).
    Interpolant {
        center: bool,
        centroid: bool,
        sample: bool,
    },
}

impl Sampling {
    /// Whether an input sampled so is read at the pixel center: a center-sampled input, or an
    /// interpolant read there.
    pub fn reads_center(self) -> bool {
        matches!(
            self,
            Sampling::Center | Sampling::Interpolant { center: true, .. }
        )
    }

    /// Whether an input sampled so is read at the centroid: a centroid-sampled input, or an
    /// interpolant read there.
    pub fn reads_centroid(self) -> bool {
        matches!(
            self,
            Sampling::Centroid | Sampling::Interpolant { centroid: true, .. }
        )
    }
}

/// The declared type of an interface variable: `components` lanes (1–4) of `numeric`, each of
/// 32 bits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IoType {
    pub numeric: IoNumeric,
    pub components: u8,
    /// The AIR element width (8, 16, or 32; 16 for `half` and `bfloat`; 1 for `bool`, carried as
    /// `uint` 0 or 1): narrower values are widened at the interface, which declares every lane
    /// 32-bit.
    pub source_bits: u8,
    /// Whether a 16-bit float source is `bfloat` rather than IEEE `half`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub bfloat: bool,
}

/// The numeric class the variable is declared with.
///
/// Integers are declared unsigned (the engine holds every integer zero-extended in an unsigned
/// container). A fixed-function attribute of a signed-integer format therefore feeds a `uint`
/// variable, which Vulkan's vertex-input rule does not match exactly; link decides. The one signed
/// variable is a color output to a signed-integer attachment, which Vulkan writes only from a
/// signed output (`LoweringInputs::signed_color_attachments`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IoNumeric {
    Float,
    Uint,
    Sint,
}

/// A builtin a stage module declares, with what it tells the pipeline.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StageBuiltin {
    // ---- Vertex ----
    VertexIndex,
    InstanceIndex,
    /// `Position`; `invariant`: decorated `Invariant` (Metal `[[invariant]]`).
    Position {
        invariant: bool,
    },
    /// `PointSize`; `default`: the function has no point-size output, so the module writes 1.0.
    PointSize {
        default: bool,
    },
    /// `ClipDistance` with this many elements.
    ClipDistance {
        count: u32,
    },
    /// `Layer` (a vertex output, or a fragment input). A vertex function stores it as 0 for an
    /// index at or past the render pass's `renderTargetArrayLength`
    /// (`PushField::RenderTargetArrayLength`).
    Layer,
    /// `ViewportIndex` (a vertex output, or a fragment input). A vertex function stores it as 0
    /// for an index at or past the draw's viewport count (`PushField::ViewportCount`).
    ViewportIndex,
    // ---- Fragment ----
    FragCoord,
    FrontFacing,
    PointCoord,
    SampleId,
    SampleMaskIn,
    PrimitiveId,
    /// `FragDepth` with its `DepthReplacing` mode.
    FragDepth(DepthMode),
    StencilRef,
    SampleMaskOut,
    /// `BaseInstance` (`shaderDrawParameters`): a pulled per-instance attribute with a step rate
    /// above 1 reads it, and a vertex function's `[[base_instance]]` is it.
    BaseInstance,
    /// `BaryCoordKHR` (`perspective`) or `BaryCoordNoPerspKHR`: Metal's `[[barycentric_coord]]`
    /// (`fragmentShaderBarycentric`).
    BaryCoord {
        perspective: bool,
    },
    /// `ViewIndex` (`multiview`): Metal's `[[amplification_id]]` in a vertex or fragment function.
    ViewIndex,
    /// `BaseVertex` (`shaderDrawParameters`): a vertex function's `[[base_vertex]]`, the draw's
    /// first vertex without an index buffer and its vertex offset with one.
    BaseVertex,
    /// `DrawIndex` (`shaderDrawParameters`): the draw's index among a multi-draw's, which a vertex
    /// function compiled under `LoweringInputs::region_viewports` stores as its `ViewportIndex`.
    DrawIndex,
}

/// How a fragment function replaces depth.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DepthMode {
    Any,
    Greater,
    Less,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No user key can equal an attribute or color key: the namespaces differ in the first byte.
    #[test]
    fn key_namespaces_are_disjoint() {
        let attr = VaryingKey::attribute(3);
        let color = VaryingKey::color(3, 0);
        let viewport = VaryingKey::viewport_index();
        let layer = VaryingKey::render_target_array_index();
        let tagged = [&attr, &color, &viewport, &layer];
        for (i, a) in tagged.iter().enumerate() {
            for b in &tagged[i + 1..] {
                assert_ne!(a, b);
            }
        }
        for k in [
            &attr.0 .0[..],
            &color.0 .0[..],
            &viewport.0 .0[..],
            &layer.0 .0[..],
            b"",
            b"\x01\x03\0\0\0",
        ] {
            let u = VaryingKey::user(k);
            for t in tagged {
                assert_ne!(&u, t);
            }
            assert_eq!(u.0 .0[0], USER);
        }
        assert_ne!(VaryingKey::color(1, 0), VaryingKey::color(1, 1));
        assert_eq!(VaryingKey::user(b"uv"), VaryingKey::user(b"uv"));
    }
}
