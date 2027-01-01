//! `GraphicsState` of a render pipeline.
//!
//! Every value is mapped from the descriptor through `metal::{format, state}`:
//!
//! - **Topology** is the list topology of the descriptor's topology class (`Unspecified` is the
//!   triangle class). With extended dynamic state it is dynamic within the class; a draw of
//!   another class (possible only for `Unspecified`) is a consumer-side pipeline variant.
//! - **Color attachments**: the format mapping for `ColorAttachment` (plus
//!   `ColorAttachmentBlend` when blending), the write mask, and the blend state; at most
//!   `maxColorAttachments` of them. A blend of factors one and zero, added, for color and alpha,
//!   of an attachment whose format converts the fragment function's output
//!   (`HeldColor::rules`), or that the function rounds (`StageIo::rounded_colors`), takes no
//!   Vulkan blend: Metal's blend stores the output as written, as no blend does, which a device's
//!   blend could still change (x86 lavapipe adds the clear's `+0` to a `-0` source of an
//!   `R16Float` attachment, Metal keeps `-0`). An
//!   attachment that no first (index 0) output of the fragment function names (every attachment of
//!   a pipeline without a fragment function) gets an empty write mask, so the draw leaves it
//!   unmodified, and an extended-range one (a padded 10-bit one among them) no blend: its raw
//!   unsigned format blends nothing, and nothing is written to blend. A bfloat attachment with
//!   blending enabled is `InvalidDescriptor(ColorAttachment)` whatever the function writes: Metal's
//!   pipeline validation asserts that the format is not blendable, ending the process
//!   (`MetalAnswer::EndsProcess`). That is what Metal
//!   does where measured: an unblended attachment the function reads
//!   through framebuffer fetch but has no output for, which a draw's later fragments read as
//!   loaded; an attachment without an output whose blend would change it (`Zero`/`Zero`,
//!   `One`/`One`, a blend-color factor), and one named only by a dual-source second output
//!   `[[color(0), index(1)]]`, unblended or blended without a `Source1` factor. Apple documents
//!   that a nil fragment function disables rasterization into the color attachments. Under the
//!   descriptor's mask, Vulkan leaves such an attachment's values undefined in the older text of
//!   the fragment output interface (the current text says they must not be modified when no output
//!   is declared at the location, but a second output alone is declared there and leaves the first
//!   input of the blend undefined), and with no fragment shader undefined values may be written to
//!   every color attachment.
//! - **Identical attachment states without `independentBlend`**: Vulkan then requires every element
//!   of `pAttachments` to be identical
//!   (`VUID-VkPipelineColorBlendStateCreateInfo-pAttachments-00605`). Where the states above
//!   differ, link gives every attachment one state when that is exact, and otherwise refuses
//!   `Unsupported{IndependentBlending, Feature(IndependentBlend)}`. The draw must keep the
//!   state of each attachment the fragment function has an output for whose mask is not empty,
//!   so those must agree, and that state is the one. An attachment the function has no output
//!   for, of either index (with a fragment function), is not modified whatever its state, under
//!   the current text
//!   of Vulkan's fragment output interface ("must not be modified", Vulkan 1.4.348), so it takes
//!   that state where its format can blend as the state does. An attachment with an empty mask
//!   writes nothing whatever its blend, so it takes that state only if the state's mask is empty
//!   too. With no attachment of the first kind, every attachment takes an empty mask without
//!   blending. On a device with `independentBlend` the states stay as above, and the pipeline's
//!   requirements name the feature when they differ.
//! - **Depth and stencil** formats for `DepthStencilAttachment`.
//! - **Dynamic states**: what Metal sets per encoder rather than per pipeline. Always viewport,
//!   scissor, depth bias, blend constants, and the stencil reference and masks; with extended
//!   dynamic state also cull mode, front face, topology, the depth/stencil test state, and the
//!   vertex strides of `PerBind` layouts.
//! - **Framebuffer fetch**: each fetched color of the fragment stage is read through the element
//!   the consumer pushes for it (`PushField::FetchedColor`), or as an input attachment or a tile
//!   image (`lower::fragment::input`), ordered as `lower::fragment::color` states. In a
//!   multisampled pipeline (`rasterSampleCount` above 1) Metal runs a function that reads a color
//!   attachment once per covered sample, each invocation reading its own sample (measured), so the
//!   stage, compiled for the pipeline (`LoweringInputs::multisampled`), reads a multisampled image
//!   at its `SampleId`, whose input runs it once per covered sample: it is a per-sample function
//!   under the sample invocations below. A fetching stage compiled for the other kind of pipeline
//!   (one sample against more, or the reverse) declares an image of the wrong sample count:
//!   `NeedsInput(Multisampled)`. A color input the function declares but never reads changes
//!   nothing at link: MSL says such a function *may* run per sample, and an Apple M3 Max ran a
//!   function with a device atomic once per covered sample under 4x multisampling with or without
//!   one.
//! - **Fragment invocations under multisampling**. With `rasterSampleCount` above 1 and
//!   rasterization on, Metal runs a fragment function that reads `[[sample_id]]` or a
//!   sample-qualified varying per sample (MSL 5.5: the function "may execute per-sample"), and
//!   every invocation reads `[[position]]` (x, y, z, and w), its center and centroid varyings,
//!   `[[point_coord]]`, and `[[barycentric_coord]]` as the pixel's, and `[[sample_mask]]` as the
//!   pixel's coverage; only `[[sample_id]]` and sample-qualified varyings are the sample's (Apple
//!   M3 Max, 4x, measured). Documented Metal names no run count for any other function: one that
//!   writes memory runs as any other, as many times as the device runs it (an Apple M3 Max was
//!   measured to run it once per covered sample; Vulkan runs a fragment shader at least once per
//!   pixel, `PrecisionNote::DeviceFragmentRuns`). Vulkan runs a fragment shader once per covered
//!   sample only under sample shading, which a `SampleId` input turns on and a `Sample` input may,
//!   and sample shading moves `FragCoord` to the sample, lets an undecorated or `Centroid` input
//!   interpolate anywhere in the sample's area, may move `PointCoord` there, and leaves in
//!   `SampleMask` only the invocation's samples. A fragment compiled for the pipeline
//!   (`LoweringInputs::multisampled`) reads `[[position]]`'s x and y as `floor(FragCoord.xy) + 0.5`
//!   and, where the device has interpolation functions whose `InterpolateAtOffset` reads from the
//!   pixel center, its center varyings through that instruction at offset 0: both the pixel center
//!   whatever the invocation shades (`StageIo::{multisampled, varyings_at_pixel, position_depth}`).
//!   A function that runs per sample (one that reads `[[sample_id]]` or a sample-qualified varying)
//!   beside `[[sample_mask]]` cannot run under sample shading: Vulkan gives an invocation under
//!   sample shading only the bits of the samples it shades, a quad holds one sample index, and no
//!   subgroup is promised to hold a pixel's other sample invocations, so no form gathers the
//!   pixel's coverage. Compiled for the pipeline, such a function runs once per pixel instead,
//!   without sample shading, and its body once per covered sample from a loop over the coverage
//!   (`StageIo::coverage_loop`), its outputs the last pass's
//!   (`PrecisionNote::LoopedSampleOutputs`); compiled without `multisampled` it is
//!   `NeedsInput(Multisampled)`, and one the loop does not fit is refused for the reason its
//!   interface records (`CoverageLoopRefusal`). A per-sample function reads the pixel values Vulkan
//!   has no pixel form for where Vulkan evaluates them, as a pixel-rate function does:
//!   `[[position]]`'s z and w (the interpolated depth and `1/w`, at a position Vulkan does not
//!   state), `[[point_coord]]` ("the fragment center, or the location of a sample"),
//!   `[[barycentric_coord]]`, and a centroid varying (at the invocation's sample under sample
//!   shading), each within half a pixel of the pixel center Metal reads it at; the compile layer
//!   notes `PrecisionNote::MultisamplePosition` for them, as for a pixel-rate function's. Link
//!   refuses a per-sample function's center varying on a device without the varyings' pixel form,
//!   naming what the device lacks: `VkProperty::InterpolateAtOffsetCentered` (which every device
//!   has) and `shaderSampleRateInterpolationFunctions`; and a function that needs sample shading,
//!   or reads `[[position]]` or a center varying per sample, on a device without
//!   `sampleRateShading`. Such a function whose pixel reads all have forms on the device, but which
//!   was compiled without `multisampled`, is `NeedsInput(Multisampled)`: compiled for the pipeline
//!   it links. A function compiled for another device's forms is `Unsupported{SampleRateShading,
//!   NotImplemented}`. A function that runs per pixel, or a pipeline of one sample, has no sample
//!   shading: `FragCoord`'s x and y are the pixel's center and `SampleMask` the fragment's
//!   coverage. The sample mask a function returns keeps, under either API, the samples of the
//!   invocation whose bits it sets (measured with `[[sample_id]]` and with a device atomic).
//! - **Fragment outputs**: a color output to an attachment the descriptor sets must have the
//!   attachment's numeric class (`float` to a float, normalized, or sRGB format, `uint` to an
//!   unsigned-integer one, `int` to a signed-integer one); an output of another class is Metal's
//!   pipeline error (nil and an `NSError`: `ColorAttachment` answering
//!   `MetalAnswer::NilWithError`, as each `ColorAttachment` below does unless it says otherwise)
//!   or a fragment compiled for other attachments. An integer
//!   output is declared `int` exactly when the fragment compiled under its attachment in
//!   `LoweringInputs::signed_color_attachments`, so a `uint` output to a signed-integer attachment
//!   is a stage compiled for another pipeline. An output to an absent attachment is discarded, as
//!   in Metal. An output (of either index) with fewer components than the attachment's format has
//!   channels (`metal::format::color_output_components`) is Metal's pipeline error, where Vulkan
//!   would write undefined values to the missing ones (`ColorAttachment`).
//! - **Dual-source blending**: an attachment whose blend reads a `Source1` factor needs the
//!   fragment function's `[[color(n), index(1)]]` output and its first output (Metal refuses the
//!   blend without the first: `ColorAttachment`), an attachment index below
//!   `maxFragmentDualSrcAttachments`, and at most that many attachments written.
//! - **Alpha to coverage** reads the alpha of the first output at attachment 0. Without a
//!   four-component float output there (none, fewer components, or an integer one) Metal's
//!   coverage stays the rasterizer's, measured at 1 and 4 samples, while Vulkan requires an alpha
//!   output at location 0 (`VUID-VkGraphicsPipelineCreateInfo-alphaToCoverageEnable-08891`), so
//!   link turns it off. Over an integer attachment 0 it is Metal's pipeline error, whose descriptor
//!   validation ends the process (`ColorAttachment`, `MetalAnswer::EndsProcess`). Over an
//!   `A8Unorm` attachment 0 whose image holds Metal's alpha in red (`R8_UNORM`, no `A8_UNORM`),
//!   the output holds Metal's alpha in its alpha lane too
//!   (`ColorForm::Rotated::alpha_in_red`), so Vulkan's coverage, which reads the output's alpha
//!   whatever the format keeps (the specification's multisample coverage section: "All alpha
//!   values in this section refer only to the alpha component of the fragment shader output that
//!   has a `Location` and `Index` decoration of zero"), reads Metal's alpha;
//!   over an `ARGB8Unorm` one, whose image's alpha is Metal's blue, it is
//!   `NotImplemented(Format)`. Which samples the alpha covers is the device's own answer: Metal's
//!   coverage of an alpha depends on the pixel's place in a 2x2 ordered dither at two and four
//!   samples (`PrecisionNote::DeviceAlphaCoverage` states it), and Vulkan specifies no algorithm
//!   for converting the alpha to a coverage mask, so a pipeline that keeps alpha to coverage records
//!   `PrecisionNote::DeviceAlphaCoverage` on its fragment stage ([`coverage_notes`]).
//! - **Alpha to one** is `VkPipelineMultisampleStateCreateInfo::alphaToOneEnable`
//!   (`GraphicsState::alpha_to_one`), the exact counterpart of Metal's `alphaToOneEnabled`: both
//!   replace the fragment's alpha with one before the blend reads it and before the write mask
//!   decides what is stored (measured on an Apple M3 Max: under source-alpha factors the stored
//!   color is the source alone, and an attachment mask without alpha still keeps the one out of
//!   memory while the blend reads it), and both leave alpha to coverage reading the alpha the
//!   function wrote. Vulkan gates it behind the `alphaToOne` device feature
//!   (`VUID-VkPipelineMultisampleStateCreateInfo-alphaToOneEnable-00785`), so the pipeline's
//!   requirements name the feature (`GraphicsState::multisample_features`) and a device without
//!   it is refused `Unsupported{AlphaToOne, Feature(AlphaToOne)}`: a device gap, never a refusal
//!   of the field itself. Vulkan replaces the alpha lane the function wrote, so where that lane is
//!   not Metal's alpha (an extended-range or word attachment at color 0, whose codes the function
//!   stores, `ARGB8Unorm`, `A8Unorm` held in red) the function writes Metal's alpha as one itself
//!   (`StageIo::opaque_color`), the state stays off and the pipeline needs no feature.
//! - **Vertex amplification**: `maxVertexAmplificationCount` above 1 makes a pipeline whose draws
//!   may be multiview, which needs `multiview`, and which the runtime refuses as a state
//!   (`RenderPipelineKind::VertexAmplification`). A count of 0 is an invalid
//!   descriptor. `GraphicsState::declares_layer` states whether a stage declares `Layer` (a vertex
//!   function that chooses its render target slice, or a fragment function that reads it), which a
//!   multiview pipeline cannot (`VUID-VkGraphicsPipelineCreateInfo-renderPass-06050`, `-06059`);
//!   its draws at a count of 1 are ordinary layered rendering. A mesh pipeline keeps its count and
//!   needs no `multiview`.

use std::collections::BTreeSet;

use crate::device::requirements::{FormatUsage, VkFeature, VkLimit, VkProperty};
use crate::device::DeviceProfile;
use crate::error::{
    Attachment, Capability, DescriptorError, Error, Feature, FormatCause, MetalAnswer,
    RuntimeInput, Unsupported,
};
use crate::metal;
use crate::metal::format::{
    color_output_components, sampled_type, vk_format, ExtendedRange, FormatEmulation,
};
use crate::metal::state::{
    blend_factors, check_constant_alpha, color_write_mask, constant_alpha_withheld,
};
use crate::metal::PrimitiveTopologyClass;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::color_writes;
use crate::pipeline::graphics::{
    BlendColorOrder, BlendState, ColorAttachmentState, GraphicsState, TessellationState,
};
use crate::pipeline::interface::StageInterface;
use crate::pipeline::link::RenderLinkInputs;
use crate::pipeline::rotated_blend::{
    alpha_in_red_blend, rotated_blend, rotates_blend_color, RotatedBlend,
};
use crate::pipeline::stage_io::{
    CoverageLoop, Interpolation, IoNumeric, IoRole, Sampling, StageBuiltin, StageIo,
};
use crate::pipeline::sym::{PushField, SampledType, Stage};
use crate::pipeline::vertex::{VertexInputState, VertexStride};
use crate::vk;

/// The format a pipeline checks its fragment outputs against and names in the
/// Vulkan state. An Apple M4 Pro makes a pipeline for either packed 10-bit code
/// stream, with or without blending. Its outputs take the same class and channel
/// count as R16Float and RG16Float. The runtime holds no image of either stream
/// (`metal::format::packed_codes`), so a pipeline alone needs a format here.
fn output_format(pf: metal::PixelFormat) -> metal::PixelFormat {
    use metal::PixelFormat as P;
    match pf {
        P::R10UnormPACKED => P::R16Float,
        P::RG10UnormPACKED => P::RG16Float,
        _ => pf,
    }
}

/// Whether the fragment stage `fs` reads a color attachment of render inputs `r` through the
/// sampled-texture array's element the consumer pushes for it (`PushField::FetchedColor`, the
/// identity domains' form), each such attachment
/// checked as an input attachment of it is: the pipeline has it, its view holds Metal's channels
/// or the codes the stage decodes: the UNORM codes of a `BGR10_XR`, `BGRA10_XR` or
/// `RGB10A8_2P_XR10` attachment's bits, or a padded 10-bit format's raw words. A rotated format, a
/// two-plane YCbCr format, a packed 10-bit code stream or another extended-range format held raw has
/// no such view. Check too that its format's
/// numeric class is the one the stage reads, else Metal's pipeline error.
fn textured_fetches(r: &RenderLinkInputs, fs: Option<&StageInterface>) -> Result<bool, Error> {
    let mut any = false;
    for placed in fs.into_iter().flat_map(|f| &f.push.fields) {
        let PushField::FetchedColor { color, texels } = placed.field else {
            continue;
        };
        any = true;
        let invalid = || {
            Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: color,
                metal: MetalAnswer::NilWithError,
            })
        };
        let attachment =
            (r.color_attachments.get(color as usize).copied().flatten()).ok_or_else(invalid)?;
        let pf = attachment.pixel_format;
        let raw = ExtendedRange::of(pf);
        if raw.is_some_and(|form| !form.padded()) {
            let refused = Unsupported::format_use(FormatCause::ExtendedRangeRead);
            return Err(refused.at_attachment(Attachment::Color(color)).into());
        }
        // The function reads a rotated attachment for its own blend alone (`HeldColor::blend`).
        let blends = fs.is_some_and(|fs| fs.io.held(color).blend.is_some());
        let cause = if metal::format::rotated_channels(pf) && !blends {
            Some(FormatCause::RotatedRead)
        } else if metal::format::ycbcr_renders(pf)
            || metal::format::ycbcr_pass_refused(pf)
            || metal::format::packed_codes(pf)
        {
            Some(FormatCause::VideoRead)
        } else {
            None
        };
        if let Some(cause) = cause {
            let refused = Unsupported::format_use(cause);
            return Err(refused.at_attachment(Attachment::Color(color)).into());
        }
        let own = match raw {
            Some(_) => SampledType::Uint,
            None => sampled_type(pf).unwrap_or(SampledType::Float),
        };
        if own != texels {
            return Err(invalid());
        }
    }
    Ok(any)
}

/// The sample-count flag of a raster sample count.
fn samples(count: u32) -> Result<vk::SampleCountFlags, Error> {
    use vk::SampleCountFlags as S;
    Ok(match count {
        1 => S::COUNT_1,
        2 => S::COUNT_2,
        4 => S::COUNT_4,
        8 => S::COUNT_8,
        16 => S::COUNT_16,
        32 => S::COUNT_32,
        64 => S::COUNT_64,
        value => {
            return Err(Error::InvalidDescriptor(
                DescriptorError::UnknownEnumValue {
                    ty: "rasterSampleCount",
                    value,
                },
            ))
        }
    })
}

fn topology(class: PrimitiveTopologyClass) -> vk::PrimitiveTopology {
    match class {
        PrimitiveTopologyClass::Point => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopologyClass::Line => vk::PrimitiveTopology::LINE_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

/// The vertex amplification count of render inputs `r` (see the module docs), of a mesh pipeline
/// where `mesh`: it draws no amplification as a view, so it needs no multiview (the runtime's draws
/// of it are of one amplification).
fn vertex_amplification(r: &RenderLinkInputs, mesh: bool, p: &DeviceProfile) -> Result<u32, Error> {
    let count = r.max_vertex_amplification_count;
    if count == 0 {
        return Err(Error::InvalidDescriptor(
            DescriptorError::VertexAmplificationCount { count },
        ));
    }
    if count == 1 || mesh {
        return Ok(count);
    }
    let f = p.fields();
    if !f.enabled.features.contains(&VkFeature::Multiview) {
        return Err(Unsupported::needs(
            Feature::VertexAmplification,
            Capability::Feature(VkFeature::Multiview),
        )
        .into());
    }
    Ok(count)
}

/// The graphics state of render inputs `r` with vertex stage `vs`, fragment stage `fs`, vertex
/// input `vi`, and, for a tessellation pipeline, its tessellation state `tessellation`: its
/// topology is `PATCH_LIST` and never dynamic state, as its draws draw patches only.
pub fn graphics_state(
    r: &RenderLinkInputs,
    (vs, fs): (&StageInterface, Option<&StageInterface>),
    vi: &VertexInputState,
    tessellation: Option<TessellationState>,
    p: &DeviceProfile,
) -> Result<GraphicsState, Error> {
    if r.alpha_to_one && !p.fields().enabled.features.contains(&VkFeature::AlphaToOne) {
        return Err(Unsupported::needs(
            Feature::AlphaToOne,
            Capability::Feature(VkFeature::AlphaToOne),
        )
        .into());
    }
    let max_vertex_amplification_count = vertex_amplification(r, vs.stage == Stage::Mesh, p)?;
    // A fragment function that reads `Layer` as 0 (`StageIo::zero_indices`) reads it as Metal
    // does only where no amplification moves it.
    let declares_layer = std::iter::once(vs).chain(fs).any(|s| {
        s.io.builtins.contains(&StageBuiltin::Layer)
            || s.io.zero_indices.contains(&StageBuiltin::Layer)
            || s.io.fetches_layer
    });
    let used = r
        .color_attachments
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |i| i + 1) as u64;
    p.within(
        Feature::InterfaceComponents,
        VkLimit::MaxColorAttachments,
        used,
    )?;
    // The attachments the fragment function writes, through a first (index 0) output; the
    // others keep their contents (see the module docs). `declared` adds those a dual-source second
    // output alone names, which Vulkan's fragment output interface counts as declared.
    let colors = |second: bool| -> BTreeSet<u32> {
        fs.into_iter()
            .flat_map(|f| &f.io.outputs)
            .filter_map(|o| match o.role {
                IoRole::Color { attachment, index } if second || index == 0 => Some(attachment),
                _ => None,
            })
            .collect()
    };
    let written = colors(false);
    // The same colors decide as in the function's inputs (`color_writes::wanted`).
    let attachments = color_writes::Attachments::of(&r.color_attachments, colors(true));
    let declared = colors(true);
    // A blend into a bfloat attachment is Metal's pipeline error, whatever the fragment function
    // writes there and whatever the mask: its pipeline validation asserts that the format is not
    // blendable (an Apple M3 Max under macOS 27.0.1, with and without the validation layer, with
    // a function writing the attachment, under a mask of no channel, and with no fragment function).
    let unblendable = r.color_attachments.iter().position(|a| {
        a.is_some_and(|a| {
            a.blending_enabled
                && ExtendedRange::of(a.pixel_format).is_some_and(ExtendedRange::bfloat)
        })
    });
    if let Some(index) = unblendable {
        return Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: index as u32,
            metal: MetalAnswer::EndsProcess,
        }));
    }
    let mut color_attachments = Vec::with_capacity(used as usize);
    for (index, a) in r.color_attachments.iter().take(used as usize).enumerate() {
        color_attachments.push(match a {
            None => None,
            Some(a) => {
                let state = || -> Result<ColorAttachmentState, Error> {
                    // A word attachment renders through the view of its word, which the function
                    // writes whole and unblended (`color_writes::word_color`): its one component,
                    // where the function writes the attachment and the mask keeps some of the
                    // format's channels (all of them).
                    if let Some(word) =
                        color_writes::word_color(index as u32, a, r.alpha_to_coverage, p)
                    {
                        let channels = [
                            vk::ColorComponentFlags::R,
                            vk::ColorComponentFlags::G,
                            vk::ColorComponentFlags::B,
                            vk::ColorComponentFlags::A,
                        ]
                        .into_iter()
                        .zip(word.fields())
                        .filter(|(_, f)| f.is_some())
                        .fold(vk::ColorComponentFlags::empty(), |m, (c, _)| m | c);
                        let kept = color_write_mask(a.write_mask)? & channels;
                        let write_mask = match written.contains(&(index as u32)) && !kept.is_empty()
                        {
                            true => vk::ColorComponentFlags::R,
                            false => vk::ColorComponentFlags::empty(),
                        };
                        return Ok(ColorAttachmentState {
                            format: word.word_format(),
                            write_mask,
                            blend: None,
                        });
                    }
                    // An extended UNORM attachment uses the image itself. The
                    // function writes as the codes over their maximum
                    // (`ColorForm::Unorm`): Metal's mask on the image's
                    // channels (single-plane XR exchanges red and blue; `BGR10_XR`'s two alpha bits
                    // written with its codes: ones, as Metal's store writes them, or zeros under a
                    // blend that reads the source's alpha from the first output,
                    // `pipeline::extended_blend::lane_alpha`), and Vulkan's blend of the codes with
                    // a source factor of one on linear formats alone. A shader blend already
                    // includes its destination (`pipeline::extended_blend`).
                    if metal::format::extended_unorm(a.pixel_format) {
                        use vk::ColorComponentFlags as C;
                        let written_here = written.contains(&(index as u32));
                        let blend = match written_here
                            && color_writes::extended_unorm_blended(
                                (index as u32, a),
                                attachments,
                                p,
                            ) {
                            true => crate::pipeline::extended_blend::extended_blend(
                                (index as u32, a),
                                attachments,
                                p,
                            )?,
                            false => None,
                        };
                        let mut usages = BTreeSet::from([FormatUsage::ColorAttachment]);
                        if blend.is_some() {
                            usages.insert(FormatUsage::ColorAttachmentBlend);
                        }
                        let format = vk_format(a.pixel_format, &usages, p)?.format;
                        let mut mask = color_write_mask(a.write_mask)?;
                        // Single-plane XR images store blue in Vulkan's red field.
                        if ExtendedRange::of_codes(a.pixel_format).is_some() {
                            mask = swap_red_blue(mask);
                        }
                        let write_mask = match a.pixel_format {
                            _ if !written_here => C::empty(),
                            pf if ExtendedRange::alpha_codes(pf) => mask,
                            _ => {
                                let color = mask & (C::R | C::G | C::B);
                                match color.is_empty() {
                                    true => color,
                                    false => color | C::A,
                                }
                            }
                        };
                        return Ok(ColorAttachmentState {
                            format,
                            write_mask,
                            blend: blend.map(|b| b.state),
                        });
                    }
                    // Metal's blend of one and zero stores the output as written, as no blend
                    // does, so an attachment the function writes whose format converts the
                    // output (its channels take a rule of Metal's in this pipeline,
                    // `color_writes::takes_metal_rule`, whatever the function's map holds of it
                    // once its lowering read it), or one the function rounds, takes no Vulkan
                    // blend there, nor the format's blend support. But not a 16-bit float
                    // attachment's from a module without fast math, whose blend Metal computes
                    // keeping the destination's product by zero: that one blends, announced
                    // (`color_writes::keeps_zero`).
                    let stored = fs.is_some_and(|f| {
                        let color = index as u32;
                        f.io.rounded_colors.contains(&color)
                            || (written.contains(&color)
                                && color_writes::takes_metal_rule(
                                    color,
                                    &r.color_attachments,
                                    (
                                        r.alpha_to_coverage,
                                        r.alpha_to_one,
                                        r.texture_write_rounding_mode,
                                    ),
                                    p,
                                ))
                    });
                    let keeps_zero =
                        fs.is_some_and(|f| color_writes::keeps_zero(&f.io, index as u32, a));
                    let written_here = written.contains(&(index as u32));
                    let float_blend = written_here
                        && color_writes::float_blends(
                            index as u32,
                            &r.color_attachments,
                            (r.alpha_to_coverage, r.alpha_to_one),
                            p,
                        )
                        && fs.is_some_and(|f| {
                            use crate::device::requirements::VkFeature as VF;
                            let color = index as u32;
                            if !f.io.held(color).blends_float() {
                                // Compiled without this attachment's shader blend: let
                                // `color_writes::check` return `NeedsInput(ColorWrites)` after
                                // descriptor checks instead of misreporting an unsupported format.
                                return true;
                            }
                            let has_input = f.descriptors.iter().any(|desc| {
                                desc.slot.kind
                                    == crate::pipeline::sym::ResourceKind::InputAttachment(color)
                            });
                            let feats = &p.fields().enabled.features;
                            let ordered = if has_input {
                                feats.contains(&VF::RasterizationOrderColorAttachmentAccess)
                                    && !feats.contains(&VF::AttachmentFeedbackLoopLayout)
                            } else {
                                feats.contains(&VF::ShaderTileImageColorReadAccess)
                            };
                            f.in_place_colors.contains(&color) && ordered
                        });
                    let x_channel = metal::format::x_channel_renders(a.pixel_format);
                    // An RGBX attachment Metal renders into stores X as the bits of green and
                    // reads its fourth output channel as alpha; a blend of one and zero stores
                    // the output as written there as on any other attachment.
                    let replaced = float_blend
                        || ((stored || x_channel) && color_writes::replaces(a) && !keeps_zero);
                    // An extended-range attachment no first output writes (every attachment of a
                    // pipeline without a fragment function) is left as it is, as Metal leaves an
                    // unwritten attachment (the module docs), so its blend changes nothing. One the
                    // function writes is a padded one, whose blend is the function's own
                    // (`HeldColor::blend`), or its source as it is (a bfloat one's blend is refused
                    // above, an `_sRGB` two-plane one's at the function's output). So Vulkan blends
                    // no such attachment, whose raw unsigned format takes no blend.
                    let extended = ExtendedRange::of(a.pixel_format);
                    // An attachment held with its channels rotated takes the function's rotated
                    // output, the descriptor's mask rotated, and the blend `rotated_blend`
                    // finds Metal's in Vulkan's factors; one holding Metal's alpha in red
                    // (`A8Unorm` in `R8_UNORM`) the rotated output too, whose red is Metal's
                    // alpha, the mask's alpha bit in red, and Metal's alpha blend in red.
                    let alpha_red = metal::format::alpha_in_red(a.pixel_format, p);
                    let rotated = metal::format::rotated_channels(a.pixel_format) || alpha_red;
                    let mut blended = a.blending_enabled && !replaced && extended.is_none();
                    let descriptor_mask = color_write_mask(a.write_mask)?;
                    let descriptor_mask = match (alpha_red, rotated) {
                        (true, _) => rotated_mask(descriptor_mask) & vk::ColorComponentFlags::R,
                        (false, true) => rotated_mask(descriptor_mask),
                        (false, false) => descriptor_mask,
                    };
                    let descriptor_mask = match x_channel {
                        true => x_channel_mask(descriptor_mask),
                        false => descriptor_mask,
                    };
                    // An extended-range attachment holds its raw texels, whose components the
                    // function writes whole (`extended_write_mask`). An unwritten attachment's mask
                    // is empty whatever the descriptor's.
                    let mut write_mask = match extended {
                        _ if !written_here => vk::ColorComponentFlags::empty(),
                        Some(form) => extended_write_mask(form, descriptor_mask)?,
                        None => descriptor_mask,
                    };
                    // An alpha-only mask writes nothing to RGBX and needs no second output.
                    let unwritten_x = x_channel && write_mask.is_empty();
                    // Nor does a blend the function computes, which has its destination in it.
                    let in_function =
                        color_writes::blends_in_function((index as u32, a), attachments, p);
                    let unblended = replaced || extended.is_some() || unwritten_x || in_function;
                    if unwritten_x || in_function {
                        blended = false;
                    }
                    let blend = match (unblended, rotated) {
                        (true, _) => None,
                        (false, false) if x_channel => {
                            use crate::pipeline::rotated_blend::x_channel_blend;
                            x_channel_blend(a, p)?.map(|b| match b {
                                RotatedBlend::Direct(s) | RotatedBlend::Synthesized(s, _) => s,
                            })
                        }
                        (false, false) => blend_factors(a, p)?,
                        (false, true) if alpha_red => alpha_in_red_blend(a, p)?,
                        // The second output the rotation needs is the function's only beside
                        // a first output to the attachment; without one the draw writes nothing
                        // there whatever the blend (its mask is empty).
                        (false, true) => match rotated_blend(a, p)? {
                            Some(RotatedBlend::Direct(state)) => Some(state),
                            Some(RotatedBlend::Synthesized(state, _)) if written_here => {
                                Some(state)
                            }
                            Some(RotatedBlend::Synthesized(..)) | None => None,
                        },
                    };
                    let output = output_format(a.pixel_format);
                    let mut usages = BTreeSet::from([FormatUsage::ColorAttachment]);
                    if blended
                        && extended.is_none()
                        && sampled_type(output) == Some(SampledType::Float)
                    {
                        if let Ok(base) = vk_format(output, &usages, p) {
                            let format_components = base
                                .format
                                .block()
                                .map_or(vk::ColorComponentFlags::known_bits(), |b| {
                                    b.color_components
                                });
                            if (base.emulation == FormatEmulation::AlphaInRed) == alpha_red
                                && (write_mask & format_components).is_empty()
                                && !p
                                    .supports_format(base.format, FormatUsage::ColorAttachmentBlend)
                            {
                                write_mask &= format_components;
                                blended = false;
                            }
                        }
                    }
                    if blended {
                        usages.insert(FormatUsage::ColorAttachmentBlend);
                    }
                    let mapping = vk_format(output, &usages, p)?;
                    // The format holds Metal's alpha in red for these usages exactly where the
                    // function wrote it there (`alpha_in_red`, of the attachment usage alone).
                    if (mapping.emulation == FormatEmulation::AlphaInRed) != alpha_red {
                        return Err(Unsupported::format_use(FormatCause::AlphaInRedBlend).into());
                    }
                    let format = mapping.format;
                    Ok(ColorAttachmentState {
                        format,
                        write_mask,
                        blend,
                    })
                };
                Some(state().map_err(|e| e.at_attachment(Attachment::Color(index as u32)))?)
            }
        });
    }
    second_planes(r, used, &written, &mut color_attachments, p)?;
    if let Some(color) = fs.and_then(|f| f.io.stencil_color()) {
        stencil_values(color, &mut color_attachments, written.is_empty(), p)?;
    }
    if let Some(fs) = fs {
        check_outputs(r, fs, &color_attachments, p)?;
    }
    // Under an empty mask the blend writes nothing, so a constant-alpha factor the portability
    // subset withholds is dropped, not refused: after the descriptor checks, which read the blend
    // Metal was given.
    for s in color_attachments.iter_mut().flatten() {
        if s.write_mask.is_empty()
            && s.blend.is_some_and(|b| {
                constant_alpha_withheld(&b, p)
                    || !p.supports_format(s.format, FormatUsage::ColorAttachmentBlend)
            })
        {
            s.blend = None;
        }
    }
    if !p.fields().fragment.independent_blend {
        uniform_blend(&mut color_attachments, &declared, fs.is_some(), p)?;
    }
    for (index, s) in color_attachments.iter().enumerate() {
        if let Some(b) = s.as_ref().and_then(|s| s.blend.as_ref()) {
            check_constant_alpha(b, p)
                .map_err(|e| e.at_attachment(Attachment::Color(index as u32)))?;
        }
    }
    let blend_color_order = blend_color_order(r, &color_attachments, p)?;
    let alpha_to_coverage = reads_alpha_to_coverage(r, fs)?;
    let ds = BTreeSet::from([FormatUsage::DepthStencilAttachment]);
    let depth_format = match r.depth_format {
        Some(pf) => Some(
            vk_format(pf, &ds, p)
                .map_err(|e| e.at_attachment(Attachment::Depth))?
                .format,
        ),
        None => None,
    };
    let stencil_format = match r.stencil_format {
        Some(pf) => Some(
            vk_format(pf, &ds, p)
                .map_err(|e| e.at_attachment(Attachment::Stencil))?
                .format,
        ),
        None => None,
    };
    let textured = textured_fetches(r, fs)?;
    let rasterization_samples = samples(r.raster_sample_count)?;
    // A fetched attachment is read at the invocation's own
    // sample by a stage compiled for a multisampled pipeline, and at the pixel by one compiled
    // for one sample (see the module docs): a stage compiled for the other kind declares an image
    // of the wrong sample count.
    if let Some(fs) = fs {
        if (textured || !fs.in_place_colors.is_empty())
            && fs.io.multisampled != (r.raster_sample_count > 1)
        {
            return Err(Error::NeedsInput(RuntimeInput::Multisampled));
        }
    }
    sample_invocations(r, fs, p)?;
    use vk::DynamicState as D;
    let mut dynamic_states = vec![
        D::VIEWPORT,
        D::SCISSOR,
        D::DEPTH_BIAS,
        D::BLEND_CONSTANTS,
        D::STENCIL_COMPARE_MASK,
        D::STENCIL_WRITE_MASK,
        D::STENCIL_REFERENCE,
    ];
    // `dynamic_vertex_stride` is extended dynamic state (Vulkan 1.3 or the EXT feature), which
    // brings every state below.
    if p.fields().dynamic_vertex_stride {
        // The topology stays static where the restart cannot follow it: Metal restarts every strip
        // at the all-ones index and never a list, so a pipeline whose topology a draw could switch
        // between a list and a strip needs its `primitiveRestartEnable` to follow, which a static
        // input assembly cannot. Where the device also has `extendedDynamicState2` (core in Vulkan
        // 1.3 without a feature, else `VK_EXT_extended_dynamic_state2`'s), which makes the restart
        // dynamic, a vertex pipeline makes both dynamic and serves every topology of its class: the
        // consumer creates it with its class's list topology and records each draw's topology
        // and restart (`metal::state::input_assembly`). Elsewhere the consumer creates the
        // pipeline with the draw's topology and restart. A mesh pipeline has no input assembly,
        // and a tessellation pipeline's patch list is a class of its own.
        if p.fields()
            .enabled
            .features
            .contains(&VkFeature::ExtendedDynamicState2)
            && vs.stage == Stage::Vertex
            && tessellation.is_none()
        {
            dynamic_states.extend([D::PRIMITIVE_TOPOLOGY, D::PRIMITIVE_RESTART_ENABLE]);
        }
        dynamic_states.extend([
            D::CULL_MODE,
            D::FRONT_FACE,
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
        ]);
        let strides = vi.bindings.iter().map(|b| match b.stride {
            VertexStride::Static(s) => Some(s),
            VertexStride::PerBind => None,
        });
        if super::vertex::strides_dynamic(p, strides) {
            dynamic_states.push(D::VERTEX_INPUT_BINDING_STRIDE);
        }
    }
    let state = GraphicsState {
        topology: match tessellation {
            Some(_) => vk::PrimitiveTopology::PATCH_LIST,
            None => topology(r.input_primitive_topology),
        },
        color_attachments,
        depth_format,
        stencil_format,
        rasterization_samples,
        alpha_to_coverage,
        alpha_to_one: r.alpha_to_one,
        blend_color_order,
        rasterizer_discard: !r.rasterization_enabled,
        dynamic_states,
        max_vertex_amplification_count,
        declares_layer,
        tessellation,
        vertex_writes_memory: vs.writes_memory,
        // Stored as the builtin or (on a device with one viewport) nowhere: the raw varying is
        // written in both.
        writes_viewport_index: vs.io.builtins.contains(&StageBuiltin::ViewportIndex)
            || vs
                .io
                .outputs
                .iter()
                .any(|o| o.role == IoRole::ViewportIndex),
        // A band variant's pipeline states its band (`link`).
        writes_point_size: vs.writes_point_size(),
        reads_barycentric_coord: fs.is_some_and(|fs| reads_barycentric_coord(&fs.io)),
        reads_flat_input: fs.is_some_and(|fs| reads_flat_input(&fs.io)),
        reads_primitive_id: fs.is_some_and(|fs| reads_primitive_id(&fs.io)),
        // Read from the fragment module's words once it is made (`link::render_state`).
        interpolates_at_sample: false,
        fragment_writes_memory: fs.is_some_and(|fs| fs.writes_memory),
        // The outputs' writes, once the color attachments are decided.
        color_outputs: 0,
        sample_mask: None,
        // The pipeline's private logic operation, once compile decided it
        // (`private_state::logic_operation`).
        logic_op: None,
        // A mesh pipeline's thread maxima, once its compile has its functions'
        // (`Device::compile_mesh_pipeline`).
        max_total_threads_per_object_threadgroup: None,
        max_total_threads_per_mesh_threadgroup: None,
    };
    // The sample count against the attachments' sample counts.
    state.sample_count_properties(&p.fields().enabled.properties)?;
    Ok(state)
}

/// Whether a fragment stage of interface `io` reads `[[barycentric_coord]]`
/// (`GraphicsState::reads_barycentric_coord`): either `BaryCoord` builtin.
fn reads_barycentric_coord(io: &StageIo) -> bool {
    io.builtins
        .iter()
        .any(|b| matches!(b, StageBuiltin::BaryCoord { .. }))
}

/// Whether a fragment stage of interface `io` reads a flat input whose value depends on the
/// provoking vertex (`GraphicsState::reads_flat_input`): a flat varying it neither reads per
/// primitive nor reads flat because its vertex function writes it alike at every vertex.
fn reads_flat_input(io: &StageIo) -> bool {
    io.inputs.iter().any(|v| {
        matches!(
            v.role,
            IoRole::Varying {
                interpolation: Some(Interpolation::Flat),
                ..
            }
        ) && !io.uniform_inputs.contains(&v.key)
            && !io.primitive_inputs.contains(&v.key)
    })
}

/// The list of what a mesh function emits (`GraphicsState::topology`), from the execution mode its
/// module `words`, which this crate wrote, states (`lower::mesh`): triangles where it states
/// neither points nor lines.
pub(crate) fn mesh_topology(words: &[u32]) -> vk::PrimitiveTopology {
    use crate::spv::{ExecutionMode, Op};
    let mut rest = words.get(5..).unwrap_or_default();
    while let Some(&first) = rest.first() {
        let count = (first >> 16) as usize;
        let Some((inst, after)) = rest.split_at_checked(count).filter(|_| count > 0) else {
            break;
        };
        rest = after;
        if first & 0xFFFF == Op::ExecutionMode as u32 {
            match inst.get(2).copied() {
                Some(mode) if mode == ExecutionMode::OutputPoints as u32 => {
                    return vk::PrimitiveTopology::POINT_LIST
                }
                Some(mode) if mode == ExecutionMode::OutputLinesEXT as u32 => {
                    return vk::PrimitiveTopology::LINE_LIST
                }
                _ => {}
            }
        }
    }
    vk::PrimitiveTopology::TRIANGLE_LIST
}

/// Whether `words`, a module this crate wrote, statically uses `GLSL.std.450`'s
/// `InterpolateAtSample` (`GraphicsState::interpolates_at_sample`): an `OpExtInst` of instruction
/// 77 through the result of the `OpExtInstImport` that names that set. A malformed instruction
/// ends the walk, and what it read stands.
pub(crate) fn interpolates_at_sample(words: &[u32]) -> bool {
    use crate::spv::{GlslStd450Op, Op};
    // The set's name as an import's literal: its UTF-8 bytes, a NUL and zero padding, packed
    // little-endian into words.
    let mut name = b"GLSL.std.450".to_vec();
    name.resize(name.len() / 4 * 4 + 4, 0);
    let name: Vec<u32> = (name.as_chunks::<4>().0.iter())
        .map(|&bytes| u32::from_le_bytes(bytes))
        .collect();
    let mut glsl = None;
    let mut rest = words.get(5..).unwrap_or_default();
    while let Some(&first) = rest.first() {
        let count = (first >> 16) as usize;
        let Some((inst, after)) = rest.split_at_checked(count).filter(|_| count > 0) else {
            return false;
        };
        rest = after;
        let opcode = first & 0xFFFF;
        if opcode == Op::ExtInstImport as u32 && inst.get(2..) == Some(&name[..]) {
            glsl = inst.get(1).copied();
        } else if opcode == Op::ExtInst as u32
            && glsl.is_some()
            && inst.get(3).copied() == glsl
            && inst.get(4).copied() == Some(GlslStd450Op::InterpolateAtSample as u32)
        {
            return true;
        }
    }
    false
}

/// Whether a fragment stage of interface `io` reads `[[primitive_id]]`
/// (`GraphicsState::reads_primitive_id`): the `PrimitiveId` builtin, or its varying
/// (`IoRole::PrimitiveId`).
fn reads_primitive_id(io: &StageIo) -> bool {
    io.builtins.contains(&StageBuiltin::PrimitiveId)
        || io.inputs.iter().any(|v| v.role == IoRole::PrimitiveId)
}

/// Check how the fragment stage `fs` runs and reads under multisampling (see the module docs).
/// With more than one sample and rasterization on, a function that runs per sample (one that
/// reads `[[sample_id]]`, as a per-sample framebuffer fetch's stage does, or a sample-qualified
/// varying) reads `[[position]]`'s x and y and its center varyings at the pixel through their pixel
/// forms, is refused for a center varying where the device has no pixel form, and needs
/// `multisampled` where it has one but was compiled without it. Its other pixel reads
/// (`[[position]]`'s z and w, `[[point_coord]]`, `[[barycentric_coord]]`, a centroid varying) read
/// where Vulkan evaluates them, noted by the compile layer. A function that writes memory runs as
/// any other, as many times as the device runs it (`PrecisionNote::DeviceFragmentRuns`).
fn sample_invocations(
    r: &RenderLinkInputs,
    fs: Option<&StageInterface>,
    p: &DeviceProfile,
) -> Result<(), Error> {
    // A pipeline has a fragment stage only with rasterization on.
    let Some(fs) = fs else {
        return Ok(());
    };
    if r.raster_sample_count <= 1 {
        return Ok(());
    }
    let io = &fs.io;
    // An interpolant read at the center is read as a center varying.
    let interpolated = |reads: fn(Sampling) -> bool| {
        io.inputs.iter().any(|v| match v.role {
            IoRole::Varying {
                interpolation: Some(Interpolation::Smooth { sampling, .. }),
                ..
            } => reads(sampling),
            _ => false,
        })
    };
    let rate = p.fields().fragment.sample_rate_shading;
    let refused = || -> Error {
        if rate {
            Unsupported::not_implemented(Feature::SampleRateShading)
        } else {
            Unsupported::needs(
                Feature::SampleRateShading,
                Capability::Feature(VkFeature::SampleRateShading),
            )
        }
        .into()
    };
    // A `SampleId` input, or a `Sample` one, runs the stage once per covered sample.
    let per_sample =
        io.builtins.contains(&StageBuiltin::SampleId) || interpolated(|s| s == Sampling::Sample);
    if !per_sample {
        return Ok(());
    }
    // Metal hands each of the pixel's sample invocations the pixel's coverage. A Vulkan
    // invocation under sample shading sees only its own samples' bits, and nothing gathers a
    // pixel's sample invocations: a quad holds one sample index, and no subgroup is promised to
    // hold the rest. The function runs once per pixel instead, compiled for the pipeline, and its
    // body once per covered sample, without sample shading; one the loop does not fit is refused
    // for the reason its interface records.
    if io.builtins.contains(&StageBuiltin::SampleMaskIn) {
        match io.coverage_loop {
            CoverageLoop::Looped => return Ok(()),
            CoverageLoop::Unlooped => return Err(Error::NeedsInput(RuntimeInput::Multisampled)),
            CoverageLoop::Refused(r) => return Err(r.error()),
            CoverageLoop::NotNeeded => {
                return Err(
                    Unsupported::not_representable(Feature::PixelCoverageAtSampleRate).into(),
                )
            }
        }
    }
    // Compiled for a multisampled pipeline, the function reads `[[position]]`'s x and y and
    // (with the pixel form) its center varyings at the pixel. `[[position]]`'s z and w,
    // `[[point_coord]]`, `[[barycentric_coord]]` and a centroid varying have no pixel form under
    // sample shading: they read where Vulkan evaluates them, within the pixel, as a pixel-rate
    // function's do, and the compile layer notes `PrecisionNote::MultisamplePosition` for them.
    let position = io.builtins.contains(&StageBuiltin::FragCoord);
    let center = interpolated(Sampling::reads_center);
    if !position && !center {
        return Ok(());
    }
    if !rate {
        return Err(refused());
    }
    let enabled = &p.fields().enabled;
    if center && !io.varyings_at_pixel {
        // Beside `sampleRateShading`, the varyings' pixel form needs an `InterpolateAtOffset` that
        // reads from the pixel center and the interpolation functions a portability-subset device
        // withholds.
        let mut needs = Vec::new();
        if !enabled
            .properties
            .contains(&VkProperty::InterpolateAtOffsetCentered)
        {
            needs.push(Capability::Property(
                VkProperty::InterpolateAtOffsetCentered,
            ));
        }
        let feature = VkFeature::ShaderSampleRateInterpolationFunctions;
        if enabled.portability_withholds(feature) {
            needs.push(Capability::Feature(feature));
        }
        if !needs.is_empty() {
            return Err(Unsupported::needs_any_of(Feature::SampleRateShading, vec![needs]).into());
        }
    }
    // The device has every pixel form the function needs; a function compiled without
    // `multisampled` uses none of them.
    if !io.multisampled {
        return Err(Error::NeedsInput(RuntimeInput::Multisampled));
    }
    if center && !io.varyings_at_pixel {
        // Compiled for another device.
        return Err(refused());
    }
    Ok(())
}

/// What the device's alpha to coverage gives a render pipeline whose graphics state is `g` on `p`
/// (see the module docs): where it covers by alpha (`GraphicsState::alpha_to_coverage`), the
/// device converts the alpha to a coverage mask by its own algorithm, which Vulkan does not
/// specify, so the fragment stage records `PrecisionNote::DeviceAlphaCoverage`. Nothing where the
/// pipeline does not cover by alpha.
pub(crate) fn coverage_notes(g: &GraphicsState) -> Vec<PrecisionNote> {
    match g.alpha_to_coverage {
        true => vec![PrecisionNote::DeviceAlphaCoverage],
        false => Vec::new(),
    }
}

/// Whether the pipeline's alpha to coverage stays enabled (see the module docs): only over a
/// fragment output whose alpha it reads, a four-component float first output at attachment 0.
/// Without one, Metal's coverage is the rasterizer's, as with alpha to coverage off. Over an
/// attachment 0 of an extended-range form it is refused on every device (`Feature::Format`, its
/// cause `FormatCause::ExtendedRangeCoverage`, at the attachment). A
/// descriptor that enables it over an integer attachment 0 is Metal's pipeline error, whose
/// descriptor validation asserts and ends the process with rasterization on and off (an Apple M3
/// Max under macOS 27.0.1, `color_attachment_answers.m`).
fn reads_alpha_to_coverage(
    r: &RenderLinkInputs,
    fs: Option<&StageInterface>,
) -> Result<bool, Error> {
    if !r.alpha_to_coverage {
        return Ok(false);
    }
    let integer = r.color_attachments[0].is_some_and(|a| {
        matches!(
            sampled_type(a.pixel_format),
            Some(SampledType::Uint | SampledType::Sint)
        )
    });
    if integer {
        return Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: 0,
            metal: MetalAnswer::EndsProcess,
        }));
    }
    // An extended-range attachment 0 is written as raw texels or codes, whose alpha the coverage
    // cannot read: what Metal's coverage is there is unmeasured.
    if r.color_attachments[0].is_some_and(|a| {
        ExtendedRange::of(a.pixel_format).is_some() || metal::format::extended_unorm(a.pixel_format)
    }) {
        let refused = Unsupported::format_use(FormatCause::ExtendedRangeCoverage);
        return Err(refused.at_attachment(Attachment::Color(0)).into());
    }
    // An RGBX attachment 0 has no alpha channel: the fragment output's alpha lane is its green
    // one (`ColorForm::XChannel`), which is not Metal's alpha to coverage.
    if r.color_attachments[0].is_some_and(|a| metal::format::x_channel_renders(a.pixel_format)) {
        let refused = Unsupported::format_use(FormatCause::XChannelCoverage);
        return Err(refused.at_attachment(Attachment::Color(0)).into());
    }
    let reads = fs.into_iter().flat_map(|f| &f.io.outputs).any(|o| {
        o.role
            == IoRole::Color {
                attachment: 0,
                index: 0,
            }
            && o.ty.numeric == IoNumeric::Float
            && o.ty.components == 4
    });
    // An attachment 0 held with its channels rotated takes Metal's alpha in its red, where
    // Vulkan's coverage reads its alpha (Metal's blue). One holding Metal's alpha in red takes
    // that alpha in its alpha lane too (`ColorForm::Rotated::alpha_in_red`, which
    // `color_writes::check` holds to the pipeline's), so the coverage reads Metal's alpha, as
    // Metal's does through an `A8Unorm` attachment 0 (probe `a8`'s uses: the masks of every alpha
    // in 1/32 steps at four samples are `RGBA8Unorm`'s).
    if reads
        && r.color_attachments[0].is_some_and(|a| metal::format::rotated_channels(a.pixel_format))
    {
        let refused = Unsupported::format_use(FormatCause::RotatedCoverage);
        return Err(refused.at_attachment(Attachment::Color(0)).into());
    }
    Ok(reads)
}

/// The order the blends of `states`, the attachments `r` describes, read the blend constants in,
/// one state of all of a draw's attachments: rotated (`rotated_blend::rotates_blend_color`), or
/// exchanged, by an extended UNORM attachment's image, which blends by them only where no other
/// attachment reads them otherwise (`color_writes::extended_unorm_blend_of`).
///
/// Err: `NotImplemented(Format)` naming `FormatCause::RotatedBlend`, at the attachment that rotates
/// them, where another's blend reads them unrotated: the function computes that of the first in a
/// pipeline of both (`color_writes::blends_in_function`), so link meets none.
pub(super) fn blend_color_order(
    r: &RenderLinkInputs,
    states: &[Option<ColorAttachmentState>],
    p: &DeviceProfile,
) -> Result<BlendColorOrder, Error> {
    let mut read = [None; 2];
    let mut exchanged = false;
    for (index, (state, of)) in states.iter().zip(&r.color_attachments).enumerate() {
        let (Some(state), Some(of)) = (state, of) else {
            continue;
        };
        // An attachment the draw writes nothing of takes any blend.
        let blend = state.blend.filter(|_| !state.write_mask.is_empty());
        if blend.is_some_and(|blend| blend.reads_constants()) {
            let codes = ExtendedRange::of_codes(of.pixel_format).is_some();
            if codes && blend.is_some_and(|blend| blend.reads_constant_color()) {
                exchanged = true;
                continue;
            }
            let turned =
                metal::format::rotated_channels(of.pixel_format) && rotates_blend_color(of, p);
            read[usize::from(turned)] = Some(index as u32);
        }
    }
    match read {
        [None, Some(_)] => Ok(BlendColorOrder::Rotated),
        [_, Some(index)] => Err(Unsupported::format_use(FormatCause::RotatedBlend)
            .at_attachment(Attachment::Color(index))
            .into()),
        [_, None] if exchanged => Ok(BlendColorOrder::Exchanged),
        [_, None] => Ok(BlendColorOrder::Metal),
    }
}

/// The color attachment states `states` made identical, on a profile without `independentBlend`,
/// where identical states leave every attachment as the descriptor's would; otherwise
/// `Unsupported{IndependentBlending, Feature(IndependentBlend)}` (see the module docs).
/// `declared` holds the attachments an output of the fragment function names (either
/// dual-source index), and `fragment` says whether the pipeline has a fragment function.
fn uniform_blend(
    states: &mut [Option<ColorAttachmentState>],
    declared: &BTreeSet<u32>,
    fragment: bool,
    p: &DeviceProfile,
) -> Result<(), Error> {
    // An attachment's element of `pAttachments`; its format is not part of it.
    let element = |s: &ColorAttachmentState| (s.write_mask, s.blend);
    let mut present = states.iter().flatten().map(element);
    let Some(first) = present.next() else {
        return Ok(());
    };
    if present.all(|e| e == first) {
        return Ok(());
    }
    let refused = |index: usize| -> Error {
        Unsupported::needs(
            Feature::IndependentBlending,
            Capability::Feature(VkFeature::IndependentBlend),
        )
        .at_attachment(Attachment::Color(index as u32))
        .into()
    };
    // No output at its location: the draw does not modify it under any state. An attachment a
    // dual-source second output alone names has an output there, and its empty mask (from
    // `graphics_state`) must stay.
    let untouched = |index: usize| fragment && !declared.contains(&(index as u32));
    // The element of the attachments the draw writes: one, which the others then take.
    let mut kept = None;
    for (index, s) in states.iter().enumerate() {
        let Some(s) = s else { continue };
        if untouched(index) || s.write_mask.is_empty() {
            continue;
        }
        match kept {
            Some(k) if k != element(s) => return Err(refused(index)),
            _ => kept = Some(element(s)),
        }
    }
    let (write_mask, blend) = kept.unwrap_or((vk::ColorComponentFlags::empty(), None));
    for (index, s) in states.iter_mut().enumerate() {
        let Some(s) = s else { continue };
        if untouched(index) {
            // Any state leaves it as it was, but a blend must be valid for its format
            // (`VUID-VkGraphicsPipelineCreateInfo-renderPass-06041`, `-06062` under dynamic
            // rendering), and it has no second output.
            if let Some(b) = blend {
                if b.reads_second_output()
                    || !p.supports_format(s.format, FormatUsage::ColorAttachmentBlend)
                {
                    return Err(refused(index));
                }
            }
        } else if s.write_mask.is_empty() && !write_mask.is_empty() {
            // Written under an empty mask: its blend writes nothing, but its mask must stay empty.
            return Err(refused(index));
        }
        s.write_mask = write_mask;
        s.blend = blend;
    }
    Ok(())
}

/// The fragment outputs of `fs` against the color attachments (see the module docs).
/// The write mask of an attachment held in the raw texels of extended-range `form` whose Metal
/// mask is `mask` (as Vulkan's channels): every raw component where `mask` keeps every channel the
/// format has, none where it keeps none of them. Metal keeps a masked channel's code but its
/// loading pass that draws rewrites the texel's other bits in each tile it stores (`BGRA10_XR`'s
/// alpha clamped even where masked, its low bits and `BGR10_XR`'s top bits made canonical), as it
/// rewrites every texel of such a tile (the runtime's `extended-range-bits-kept`). A form that
/// holds each channel in a raw component of its own takes the mask of those components: a channel
/// the mask leaves out keeps its component's bytes as the device's pass stores it, the same bytes
/// where a Metal write left them. `BGRA10_XR` and its twin hold blue, green, red and alpha in the
/// fields from the lowest, so the mask's red and blue trade places; the two-plane forms the color
/// word in the first component and the alpha byte in the second, so a mask of the three color
/// channels alone writes the first and one of alpha alone the second; a padded form's channels are
/// its raw words, one each, in Metal's order (Metal's loading pass that draws keeps the channel's
/// code and zeroes its word's low six bits, every word of each tile it stores alike: an Apple M3
/// Max and an M4, byte-identical). A mask of some of the channels one component holds
/// (`BGR10_XR`'s word, `RGB10A2Unorm_sRGB`'s, the two-plane forms' color word) is
/// `NotImplemented(Format)`, naming `FormatCause::ExtendedRangeMask`: no mask of the raw components
/// keeps one code of a word and writes another, and the function's merge of such a mask's codes
/// into the word over an ordered read of the attachment is not built. A bfloat form's channels
/// are its own (red; red and green; all four), each a raw component; a mask of some of them is
/// unmeasured and refused as above.
fn extended_write_mask(
    form: ExtendedRange,
    mask: vk::ColorComponentFlags,
) -> Result<vk::ColorComponentFlags, Error> {
    use vk::ColorComponentFlags as C;
    let channels = color_write_mask(form.channels())?;
    let kept = mask & channels;
    if kept.is_empty() {
        return Ok(C::empty());
    }
    // `RGB10A2Unorm_sRGB`'s channels share one word: a mask of some of them is refused as above.
    if form.padded() && form.raw_components() == channels.as_raw().count_ones() {
        return Ok(kept);
    }
    // The two-plane forms hold the color word in the first component and the alpha byte in the
    // second: a mask of the three color codes alone, or of alpha alone, keeps the other
    // component's bytes as the device's pass stores it (the same bytes where a Metal write left
    // them).
    if let ExtendedRange::Planes { .. } = form {
        let color = kept & (C::R | C::G | C::B);
        if !color.is_empty() && color != C::R | C::G | C::B {
            return Err(Unsupported::format_use(FormatCause::ExtendedRangeMask).into());
        }
        let word = if color.is_empty() { C::empty() } else { C::R };
        let alpha = if kept.contains(C::A) {
            C::G
        } else {
            C::empty()
        };
        return Ok(word | alpha);
    }
    if kept != channels {
        return Err(Unsupported::format_use(FormatCause::ExtendedRangeMask).into());
    }
    Ok(match form.raw_components() {
        1 => C::R,
        2 => C::R | C::G,
        _ => channels,
    })
}

/// Metal's blue field occupies Vulkan's red lane, and vice versa.
fn swap_red_blue(mask: vk::ColorComponentFlags) -> vk::ColorComponentFlags {
    use vk::ColorComponentFlags as C;
    [(C::R, C::B), (C::G, C::G), (C::B, C::R), (C::A, C::A)]
        .into_iter()
        .filter(|&(channel, _)| mask.contains(channel))
        .fold(C::empty(), |m, (_, field)| m | field)
}

/// Puts the attachment of a stencil output's values into `states` at `color`, its location
/// (`RuntimeFact::StencilValues`): `R8_UNORM`, blended by the
/// output's alpha, 1 or 0: a fragment whose face writes takes the sample, any other leaves it.
/// Where the function writes no color (`alone`), nothing blends, and an attachment `states` holds
/// there, which the draws would leave as it is, gives up its place.
///
/// Err: `Unsupported{StencilExport}`, but where `alone`, where `states` holds an attachment there
/// and where one blends two sources, whose draws write no other location; and where one takes
/// other states than the values' on a device without `independentBlend`;
/// `Unsupported{InterfaceComponents}` where the location passes the device's attachments.
fn stencil_values(
    color: u32,
    states: &mut Vec<Option<ColorAttachmentState>>,
    alone: bool,
    p: &DeviceProfile,
) -> Result<(), Error> {
    let at = color as usize;
    if alone {
        for state in states.iter_mut().flatten() {
            state.blend = None;
        }
    }
    p.within(
        Feature::InterfaceComponents,
        VkLimit::MaxColorAttachments,
        u64::from(color) + 1,
    )?;
    let values = ColorAttachmentState {
        format: vk::Format::R8_UNORM,
        write_mask: vk::ColorComponentFlags::R,
        blend: Some(BlendState {
            src_color: vk::BlendFactor::SRC_ALPHA,
            dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ZERO,
            dst_alpha: vk::BlendFactor::ONE,
            alpha_op: vk::BlendOp::ADD,
        }),
    };
    let two_sources = |s: &ColorAttachmentState| s.blend.is_some_and(|b| b.reads_second_output());
    let alike =
        |s: &ColorAttachmentState| (s.write_mask, s.blend) == (values.write_mask, values.blend);
    let independent = p.fields().fragment.independent_blend;
    if (!alone && states.get(at).is_some_and(Option::is_some))
        || (states.iter().flatten()).any(|s| two_sources(s) || !(independent || alike(s)))
    {
        return Err(crate::lower::stage_io::stencil_export_refused());
    }
    if states.len() <= at {
        states.resize(at + 1, None);
    }
    states[at] = Some(values);
    Ok(())
}

/// Appends to `states`, the color attachments' states of the `used` attachments of `r`, the
/// alpha plane of each `RGB10A8_2P_XR10` attachment (`metal::format::second_plane`), a color
/// attachment of its own at the place `metal::format::second_plane_attachments` gives it: an
/// `R8_UNORM` image whose red is Metal's alpha, which the fragment function writes beside the color
/// plane where it writes the attachment (`written`), under the mask's alpha bit, blended by
/// Metal's alpha equation (`pipeline::extended_blend::plane_blend`).
///
/// Err, at the attachment: `Unsupported{InterfaceComponents}` naming `maxColorAttachments` at the
/// count of the attachments and the planes, where it passes the device's; `NotImplemented(Format)`
/// naming `FormatCause::TwoPlaneSamples` under more than one raster sample; the blend's errors.
fn second_planes(
    r: &RenderLinkInputs,
    used: u64,
    written: &BTreeSet<u32>,
    states: &mut Vec<Option<ColorAttachmentState>>,
    p: &DeviceProfile,
) -> Result<(), Error> {
    let formats: Vec<Option<metal::PixelFormat>> = (r.color_attachments.iter())
        .take(used as usize)
        .map(|a| a.map(|a| a.pixel_format))
        .collect();
    for (index, place) in metal::format::second_plane_attachments(&formats) {
        let at = |e: Error| e.at_attachment(Attachment::Color(index));
        let Some(a) = r.color_attachments.get(index as usize).copied().flatten() else {
            continue;
        };
        p.within(
            Feature::InterfaceComponents,
            VkLimit::MaxColorAttachments,
            u64::from(place) + 1,
        )
        .map_err(at)?;
        if r.raster_sample_count > 1 {
            return Err(at(
                Unsupported::format_use(FormatCause::TwoPlaneSamples).into()
            ));
        }
        let Some((format, _)) = metal::format::second_plane(a.pixel_format) else {
            continue;
        };
        let mask = color_write_mask(a.write_mask).map_err(at)?;
        let write_mask = match written.contains(&index) && mask.contains(vk::ColorComponentFlags::A)
        {
            true => vk::ColorComponentFlags::R,
            false => vk::ColorComponentFlags::empty(),
        };
        let blend = match write_mask.is_empty() {
            true => None,
            false => crate::pipeline::extended_blend::plane_blend(&a, p).map_err(at)?,
        };
        debug_assert_eq!(states.len(), place as usize);
        states.push(Some(ColorAttachmentState {
            format,
            write_mask,
            blend,
        }));
    }
    Ok(())
}

fn check_outputs(
    r: &RenderLinkInputs,
    fs: &StageInterface,
    states: &[Option<ColorAttachmentState>],
    p: &DeviceProfile,
) -> Result<(), Error> {
    let invalid = |index: u32| {
        Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index,
            metal: MetalAnswer::NilWithError,
        })
    };
    let mut written = BTreeSet::new();
    let mut second = BTreeSet::new();
    for o in &fs.io.outputs {
        let IoRole::Color { attachment, index } = o.role else {
            continue;
        };
        if index == 0 {
            written.insert(attachment);
        } else {
            second.insert(attachment);
        }
        let Some(a) = r
            .color_attachments
            .get(attachment as usize)
            .copied()
            .flatten()
        else {
            continue;
        };
        let output = output_format(a.pixel_format);
        match (o.ty.numeric, sampled_type(output)) {
            (IoNumeric::Float, Some(SampledType::Float))
            | (IoNumeric::Uint, Some(SampledType::Uint))
            | (IoNumeric::Sint, Some(SampledType::Sint)) => {}
            _ => return Err(invalid(attachment)),
        }
        // Fewer components than the format's channels: Metal's pipeline error, where Vulkan would
        // write undefined values to the missing ones.
        if color_output_components(output).is_some_and(|n| o.ty.components < n) {
            return Err(invalid(attachment));
        }
    }
    let dual: Vec<u32> = states
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.as_ref()?.blend?.reads_second_output().then_some(i as u32))
        .collect();
    if dual.is_empty() {
        return Ok(());
    }
    let within = |required: u64| {
        p.within(
            Feature::DualSourceBlending,
            VkLimit::MaxFragmentDualSrcAttachments,
            required,
        )
    };
    for &a in &dual {
        // Metal blends a second output only with the first ("does not write to render target
        // color(0), index(0) that is required for blending").
        if !second.contains(&a) || !written.contains(&a) {
            return Err(invalid(a));
        }
        within(u64::from(a) + 1).map_err(|e| e.at_attachment(Attachment::Color(a)))?;
    }
    // VUID-vkCmdDraw-maxFragmentDualSrcAttachments-09239 (and its twin of every draw command): with
    // dual-source blending, the location of each output stays below the dual-source limit, so
    // the highest one written decides, however few are.
    within(written.last().map_or(0, |&last| u64::from(last) + 1))
}

/// The write mask `mask` of Metal's channels, of an image holding them rotated
/// (`metal::format::to_rotated_image`): Metal's alpha, red, green and blue are the image's red,
/// green, blue and alpha.
fn rotated_mask(mask: vk::ColorComponentFlags) -> vk::ColorComponentFlags {
    use vk::ColorComponentFlags as C;
    let channels = [C::R, C::G, C::B, C::A].map(|c| mask.contains(c));
    let image = metal::format::to_rotated_image(channels);
    [C::R, C::G, C::B, C::A]
        .into_iter()
        .zip(image)
        .filter(|&(_, on)| on)
        .fold(C::empty(), |out, (c, _)| out | c)
}

/// The write mask of an RGBX attachment Metal renders into, in the image's channels: X (the
/// image's fourth channel) follows the green channel, and a mask of alpha alone writes nothing.
fn x_channel_mask(mask: vk::ColorComponentFlags) -> vk::ColorComponentFlags {
    use vk::ColorComponentFlags as C;
    let rgb = mask & (C::R | C::G | C::B);
    match rgb.contains(C::G) {
        true => rgb | C::A,
        false => rgb,
    }
}
