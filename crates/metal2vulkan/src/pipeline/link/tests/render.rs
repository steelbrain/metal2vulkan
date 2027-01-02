//! Render-pipeline link: vertex fetch projection, `VertexInputState`, and `GraphicsState`.

use super::*;
use crate::device::requirements::VkFeature;
use crate::device::Device;
use crate::error::{Attachment, Capability, Location, MetalAnswer};
use crate::lower::stage_io::fetch::AttributeClass;
use crate::metal::{PixelFormat, VertexFormat, VertexStepFunction};
use crate::pipeline::descriptor::{VertexAttributeDescriptor, VertexBufferLayoutDescriptor};
use crate::pipeline::lower_inputs::VertexFetch;
use crate::pipeline::stage_io::PulledInput;
use crate::pipeline::sym::SampledType;
use crate::pipeline::vertex::VertexStride;

/// [`crate::pipeline::link::link`] of `stages` whose fragment function (the second stage) was
/// compiled for the pipeline: under the color writes `inputs` give it, as
/// `Device::compile_render_pipeline` compiles it. `color_writes_are_the_pipelines` links stages as
/// given.
fn link(
    stages: &[&FunctionArtifact],
    inputs: &LinkInputs,
    p: &DeviceProfile,
) -> Result<Linked, Error> {
    let fragment = stages.get(1).map(|f| compiled_for(f, inputs, p));
    let mut all = stages.to_vec();
    if let (Some(slot), Some(f)) = (all.get_mut(1), fragment.as_ref()) {
        *slot = f;
    }
    crate::pipeline::link::link(&all, inputs, p)
}

/// `fragment` with the color writes a render pipeline of `inputs` on `p` compiles it under.
fn compiled_for(
    fragment: &FunctionArtifact,
    inputs: &LinkInputs,
    p: &DeviceProfile,
) -> FunctionArtifact {
    let mut out = fragment.clone();
    if let (LinkInputs::Render(r), Stage::Fragment) = (inputs, fragment.interface.stage) {
        out.interface.io.held_colors = crate::pipeline::color_writes::wanted(
            fragment,
            &r.color_attachments,
            (
                r.alpha_to_coverage,
                r.alpha_to_one,
                r.texture_write_rounding_mode,
            ),
            p,
        );
    }
    out
}

#[test]
fn rgbx_source_over_keeps_source_alpha_separate_from_green() {
    use crate::metal::{BlendFactor as F, ColorWriteMask as M};
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::lower_inputs::FactorLane;
    use vk::{BlendFactor as B, ColorComponentFlags as C};

    let p = profile("lavapipe").expect("profile");
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let f4 = io_ty(IoNumeric::Float, 4);
    let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBX8Unorm);
    a.blending_enabled = true;
    a.source_rgb_blend_factor = F::SourceAlpha;
    a.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
    for mask in [M::ALL, M::GREEN, M::ALPHA] {
        a.write_mask = mask;
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(a);
        let inputs = crate::pipeline::testing::fragment_inputs(&r, &p);
        let mut io = stage_io(vec![], vec![color(0, 0, f4)]);
        let factors = inputs.held(0).factors;
        if factors.is_some() {
            io.outputs.push(color(0, 1, f4));
        }
        let fa = io_stage(Stage::Fragment, io);
        let l = link(&[&va, &fa], &LinkInputs::Render(Box::new(r)), &p).expect("RGBX");
        let state = l.graphics.unwrap().color_attachments[0].unwrap();
        if mask == M::ALPHA {
            assert!(state.write_mask.is_empty() && state.blend.is_none());
            assert!(factors.is_none());
            continue;
        }
        assert_eq!(factors.unwrap()[3], FactorLane::Output(3));
        let b = state.blend.unwrap();
        assert_eq!(
            (b.src_color, b.dst_color),
            (B::SRC1_ALPHA, B::ONE_MINUS_SRC1_ALPHA)
        );
        assert_eq!((b.src_alpha, b.dst_alpha), (b.src_color, b.dst_color));
        if mask == M::GREEN {
            assert_eq!(state.write_mask, C::G | C::A);
        }
    }
}

/// A blend of one and zero, added, of an attachment whose format converts the fragment function's
/// output (its color writes name a rule), or that the function rounds, takes no Vulkan blend, since
/// Metal's blend stores the output as written, nor the format's blend support (lavapipe blends no
/// snorm format); another blend keeps the device's, and so does a (one, zero) blend of an
/// attachment whose format converts nothing (`RGBA32Float`) and the function does not round.
#[test]
fn a_rounded_one_zero_blend_takes_no_vulkan_blend() {
    use crate::device::requirements::FormatUsage;
    use crate::metal::BlendFactor;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fa = io_stage(Stage::Fragment, stage_io(vec![], vec![color(0, 0, f4)]));
    let mut rounding = fa.clone();
    rounding.interface.io.rounded_colors = vec![0];
    let mut replace = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
    replace.blending_enabled = true;
    let mut over = replace;
    over.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
    let p = profile("lavapipe").expect("profile");
    let blend_of = |fragment: &FunctionArtifact, a: ColorAttachmentDescriptor| {
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(a);
        let inputs = LinkInputs::Render(Box::new(r));
        let fragment = compiled_for(fragment, &inputs, &p);
        let g = crate::pipeline::link::link(&[&va, &fragment], &inputs, &p)
            .expect("links")
            .graphics
            .expect("graphics");
        g.color_attachments[0].expect("attachment 0").blend
    };
    assert_eq!(blend_of(&rounding, replace), None);
    assert!(blend_of(&rounding, over).is_some());
    assert_eq!(blend_of(&fa, replace), None);
    let mut float = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float);
    float.blending_enabled = true;
    assert!(blend_of(&fa, float).is_some());
    let snorm = vk::Format::R8G8B8A8_SNORM;
    assert!(!p.supports_format(snorm, FormatUsage::ColorAttachmentBlend));
    let mut replace_snorm = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Snorm);
    replace_snorm.blending_enabled = true;
    assert_eq!(blend_of(&rounding, replace_snorm), None);
    let mut r = RenderLinkInputs::new();
    replace_snorm.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
    r.color_attachments[0] = Some(replace_snorm);
    let inputs = LinkInputs::Render(Box::new(r));
    let over_snorm = compiled_for(&rounding, &inputs, &p);
    assert!(matches!(
        crate::pipeline::link::link(&[&va, &over_snorm], &inputs, &p),
        Err(Error::Unsupported(_))
    ));
}

/// A blend of one and zero, added, of a 16-bit float attachment the fragment function rounds, from
/// a module without fast math (`StageIo::half_blend_colors` for a `half` output,
/// `StageIo::float_blend_colors` for a `float` one), takes the Vulkan blend: Metal keeps the
/// destination's product by zero there, which no write of the output stores, and
/// the pipeline records `HalfOutputPrecision`. Of a module that lists the attachment in neither
/// set, or into `RGBA8Unorm`, it takes none and records nothing.
#[test]
fn a_safe_one_zero_blend_of_a_sixteen_bit_float_attachment_blends() {
    use crate::metal::BlendFactor;
    use crate::pipeline::color_writes::pipeline_writes;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let mut rounding = io_stage(Stage::Fragment, stage_io(vec![], vec![color(0, 0, f4)]));
    rounding.interface.io.rounded_colors = vec![0];
    let mut safe_float = rounding.clone();
    safe_float.interface.io.float_blend_colors = vec![0];
    let mut safe_half = rounding.clone();
    safe_half.interface.io.half_blend_colors = vec![0];
    let p = profile("lavapipe").expect("profile");
    let linked = |fragment: &FunctionArtifact, pf: PixelFormat, factor: BlendFactor| {
        let mut a = ColorAttachmentDescriptor::new(pf);
        a.blending_enabled = true;
        a.destination_rgb_blend_factor = factor;
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(a);
        let inputs = LinkInputs::Render(Box::new(r));
        let fragment = compiled_for(fragment, &inputs, &p);
        let g = crate::pipeline::link::link(&[&va, &fragment], &inputs, &p)
            .expect("links")
            .graphics
            .expect("graphics");
        let (notes, _) = pipeline_writes(&fragment, &g.color_attachments, g.alpha_to_coverage);
        let noted = notes.contains(&crate::pipeline::PrecisionNote::HalfOutputPrecision);
        (
            g.color_attachments[0]
                .expect("attachment 0")
                .blend
                .is_some(),
            noted,
        )
    };
    let (half, unorm) = (PixelFormat::RGBA16Float, PixelFormat::RGBA8Unorm);
    assert_eq!(linked(&rounding, half, BlendFactor::Zero), (false, false));
    assert_eq!(linked(&safe_float, half, BlendFactor::Zero), (true, true));
    assert_eq!(linked(&safe_half, half, BlendFactor::Zero), (true, true));
    assert_eq!(
        linked(&safe_float, unorm, BlendFactor::Zero),
        (false, false)
    );
    // Another blend is the device's already, the float output's noted by its conversion.
    let over = BlendFactor::OneMinusSourceAlpha;
    assert_eq!(linked(&safe_float, half, over), (true, false));
}

/// A fragment function links only under the color writes its pipeline gives the attachments it
/// writes. On lavapipe, RADV and MoltenVK a `float4` output to an `RGBA8Unorm` attachment takes the unorm
/// rule, blended with (one, zero) too (`color_writes::takes_metal_rule`); under another blend, and
/// for alpha-to-coverage's alpha, the channel is the device's. The map names neither, since the
/// lowering writes the two alike, so the four pipelines give one map, an empty one, and a fragment
/// compiled for one links into the others, as one compiled for no pipeline does. So does an
/// `RGBA16Float` attachment at Metal's default rounding, an `RGBA16Unorm` one and an `RGBA32Float`
/// one. A fragment compiled for one map links into a pipeline of that map alone: under
/// `TextureWriteRoundingMode::NearestEven`, whose half-float channels the function rounds, the one
/// is `NeedsInput(ColorWrites)` in the other's pipeline.
#[test]
fn color_writes_are_the_pipelines() {
    use crate::error::RuntimeInput;
    use crate::metal::BlendFactor;
    use crate::pipeline::color_writes::HALF_NEAREST;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fa = io_stage(Stage::Fragment, stage_io(vec![], vec![color(0, 0, f4)]));
    let render = |c: ColorAttachmentDescriptor, coverage: bool| {
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(c);
        r.alpha_to_coverage = coverage;
        LinkInputs::Render(Box::new(r))
    };
    let plain = render(
        ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm),
        false,
    );
    let mut replace = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
    replace.blending_enabled = true;
    let mut blend = replace;
    blend.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
    let wide = render(
        ColorAttachmentDescriptor::new(PixelFormat::RGBA16Unorm),
        false,
    );
    let float = render(
        ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float),
        false,
    );
    let half_float = render(
        ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float),
        false,
    );
    let mut nearest = RenderLinkInputs::new();
    nearest.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
    nearest.texture_write_rounding_mode = crate::metal::TextureWriteRoundingMode::NearestEven;
    let nearest = LinkInputs::Render(Box::new(nearest));
    for stem in ["lavapipe", "amd-780m-radv", "moltenvk-m3"] {
        let p = profile(stem).expect("profile");
        let writes = |inputs: &LinkInputs| match inputs {
            LinkInputs::Render(r) => {
                let colors = &r.color_attachments;
                let rounding = (
                    r.alpha_to_coverage,
                    r.alpha_to_one,
                    r.texture_write_rounding_mode,
                );
                crate::pipeline::color_writes::wanted(&fa, colors, rounding, &p)
            }
            _ => unreachable!(),
        };
        let coverage = render(
            ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm),
            true,
        );
        let replaced = render(replace, false);
        let blended = render(blend, false);
        let takes = |inputs: &LinkInputs| match inputs {
            LinkInputs::Render(r) => crate::pipeline::color_writes::takes_metal_rule(
                0,
                &r.color_attachments,
                (
                    r.alpha_to_coverage,
                    r.alpha_to_one,
                    r.texture_write_rounding_mode,
                ),
                &p,
            ),
            _ => unreachable!(),
        };
        for (inputs, metal) in [
            (&plain, true),
            (&replaced, true),
            (&blended, false),
            (&coverage, true),
            (&half_float, true),
            (&wide, true),
            (&float, false),
        ] {
            assert!(writes(inputs).is_empty(), "{stem}");
            assert_eq!(takes(inputs), metal, "{stem}");
            link(&[&va, &fa], inputs, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        }
        let needs = Err(Error::NeedsInput(RuntimeInput::ColorWrites));
        // Compiled for no pipeline, and for one of the map every one of them gives.
        for made in [&fa, &compiled_for(&fa, &plain, &p)] {
            for inputs in [&plain, &replaced, &blended, &coverage, &half_float, &float] {
                crate::pipeline::link::link(&[&va, made], inputs, &p)
                    .unwrap_or_else(|e| panic!("{stem}: {e}"));
            }
        }
        let for_nearest = compiled_for(&fa, &nearest, &p);
        assert_eq!(
            writes(&nearest).get(&0).map(|c| c.rules),
            Some([Some(HALF_NEAREST); 4]),
            "{stem}"
        );
        for (made, inputs) in [(&fa, &nearest), (&for_nearest, &half_float)] {
            assert_eq!(
                crate::pipeline::link::link(&[&va, made], inputs, &p).map(|_| ()),
                needs,
                "{stem}"
            );
        }
    }
}

/// One fragment function lowered for `BGRA8Unorm` serves `RGBA16Float` at Metal's default
/// rounding: the two formats give one map, since the lowering writes their channels alike, so a
/// fragment compiled for one links into a pipeline of the other. Each pipeline keeps its own
/// format's notes, which link derives from Metal's rules for its own attachment
/// (`Linked::fragment_notes`), not from the shared function. A `float4` output is the device's
/// conversion in both, and its NaN the device's in the half-float channel. A `half4` output is a
/// half already in the half-float channel, whose NaN is still the device's, but not where every
/// return holds a constant with no NaN lane. Under `TextureWriteRoundingMode::NearestEven` the
/// half-float channels round in the function: another map, so the shared function does not link
/// (`NeedsInput(ColorWrites)`).
#[test]
fn formats_of_the_same_words_share_a_fragment_and_keep_their_notes() {
    use crate::error::RuntimeInput;
    use crate::metal::TextureWriteRoundingMode as Mode;
    use crate::pipeline::artifact::PrecisionNote::{DeviceColorConversion, DeviceNanEncoding};
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::stage_io::FloatColor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let render = |pf: PixelFormat, mode: Mode| {
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
        r.texture_write_rounding_mode = mode;
        LinkInputs::Render(Box::new(r))
    };
    let unorm = render(PixelFormat::BGRA8Unorm, Mode::TowardZero);
    let half_float = render(PixelFormat::RGBA16Float, Mode::TowardZero);
    let nearest = render(PixelFormat::RGBA16Float, Mode::NearestEven);
    for stem in [
        "lavapipe",
        "amd-780m-radv",
        "nvidia-rtx5080-laptop",
        "moltenvk-m3",
    ] {
        let p = profile(stem).expect("profile");
        // The notes of each output in the two pipelines.
        for (half, nan_free, in_unorm, in_half_float) in [
            (false, false, vec![DeviceColorConversion], {
                let mut both = vec![DeviceColorConversion, DeviceNanEncoding];
                both.sort_unstable();
                both
            }),
            (
                true,
                false,
                vec![DeviceColorConversion],
                vec![DeviceNanEncoding],
            ),
            (true, true, vec![DeviceColorConversion], vec![]),
        ] {
            let what = format!("{stem} half {half} nan-free {nan_free}");
            let mut fa = io_stage(Stage::Fragment, stage_io(vec![], vec![color(0, 0, f4)]));
            let output = FloatColor {
                lanes: 4,
                half,
                nan_free,
            };
            fa.interface.io.float_colors.insert(0, output);
            let shared = compiled_for(&fa, &unorm, &p);
            assert_eq!(
                compiled_for(&fa, &half_float, &p).interface.io.held_colors,
                shared.interface.io.held_colors,
                "{what}: one map"
            );
            let notes = |inputs: &LinkInputs| {
                crate::pipeline::link::link(&[&va, &shared], inputs, &p)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
                    .fragment_notes
            };
            assert_eq!(notes(&unorm), in_unorm, "{what}: BGRA8Unorm");
            assert_eq!(notes(&half_float), in_half_float, "{what}: RGBA16Float");
            assert_eq!(
                crate::pipeline::link::link(&[&va, &shared], &nearest, &p).map(|_| ()),
                Err(Error::NeedsInput(RuntimeInput::ColorWrites)),
                "{what}: under NearestEven"
            );
        }
    }
}

/// Under `TextureWriteRoundingMode::NearestEven` a half-float attachment's channels round to
/// nearest even in the function on every profile, MoltenVK's included, where they store the output
/// as written (no blend, or factors one and zero), alpha-to-coverage's alpha included where the
/// attachment stores it, which a function rounding it announces as `CoverageReadsRoundedAlpha` in
/// a pipeline covering by alpha (an alpha the write mask does not store has no rule, and the
/// coverage reads it as computed); after another blend, one and one included, the device rounds the
/// blend's result (`HALF_BLENDED`) and the map has no rule, and link announces `BlendedWriteRounding` for the pipeline. Another format's
/// writes are the default mode's. A fragment compiled under the default mode does not
/// link into such a pipeline (`NeedsInput(ColorWrites)`), and one compiled under the pipeline's
/// mode does.
#[test]
fn half_colors_round_to_nearest_even_under_mode_two() {
    use crate::error::RuntimeInput;
    use crate::metal::{BlendFactor, TextureWriteRoundingMode as Mode};
    use crate::pipeline::color_writes::{pipeline_writes, HALF_NEAREST};
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::stage_io::FloatColor;
    use crate::pipeline::PrecisionNote;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fa = io_stage(Stage::Fragment, stage_io(vec![], vec![color(0, 0, f4)]));
    // A `float` output, which rounds where its channels take a rule.
    let mut rounding = fa.clone();
    rounding.interface.io.rounded_colors = vec![0];
    let output = FloatColor {
        lanes: 4,
        half: false,
        nan_free: false,
    };
    rounding.interface.io.float_colors.insert(0, output);
    let render = |c: ColorAttachmentDescriptor, coverage: bool, mode: Mode| {
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(c);
        r.alpha_to_coverage = coverage;
        r.texture_write_rounding_mode = mode;
        LinkInputs::Render(Box::new(r))
    };
    let half = ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float);
    let mut replace = half;
    replace.blending_enabled = true;
    let mut blend = replace;
    blend.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
    let mut add = replace;
    add.destination_rgb_blend_factor = BlendFactor::One;
    add.destination_alpha_blend_factor = BlendFactor::One;
    // Stores no alpha: alpha to coverage reads the alpha as computed, as Metal's does.
    let mut rgb = half;
    rgb.write_mask = crate::metal::ColorWriteMask::RED
        .union(crate::metal::ColorWriteMask::GREEN)
        .union(crate::metal::ColorWriteMask::BLUE);
    let nearest = Some(HALF_NEAREST);
    for stem in ["moltenvk-m3", "lavapipe", "amd-780m-radv"] {
        let p = profile(stem).expect("profile");
        let writes = |inputs: &LinkInputs| match inputs {
            LinkInputs::Render(r) => crate::pipeline::color_writes::wanted(
                &fa,
                &r.color_attachments,
                (
                    r.alpha_to_coverage,
                    r.alpha_to_one,
                    r.texture_write_rounding_mode,
                ),
                &p,
            )
            .get(&0)
            .map_or([None; 4], |held| held.rules),
            _ => unreachable!(),
        };
        // Whether the device's blend rounds what Metal's blend rounds to nearest even.
        for (c, coverage, want, blend_rounds) in [
            (half, false, [nearest; 4], false),
            (replace, false, [nearest; 4], false),
            (blend, false, [None; 4], true),
            (add, false, [None; 4], true),
            (blend, true, [None; 4], true),
            (half, true, [nearest; 4], false),
            (replace, true, [nearest; 4], false),
            (rgb, false, [nearest; 4], false),
            (rgb, true, [nearest, nearest, nearest, None], false),
        ] {
            let inputs = render(c, coverage, Mode::NearestEven);
            assert_eq!(writes(&inputs), want, "{stem} {c:?} {coverage}");
            let fragment = compiled_for(&rounding, &inputs, &p);
            let l = crate::pipeline::link::link(&[&va, &fragment], &inputs, &p)
                .unwrap_or_else(|e| panic!("{stem}: {e}"));
            assert_eq!(
                l.fragment_notes
                    .contains(&PrecisionNote::BlendedWriteRounding),
                blend_rounds,
                "{stem} {c:?} {coverage}: {:?}",
                l.fragment_notes
            );
            let g = l.graphics.expect("graphics");
            assert_eq!(g.alpha_to_coverage, coverage, "{stem} {c:?}");
            let (notes, _) = pipeline_writes(&fragment, &g.color_attachments, g.alpha_to_coverage);
            assert_eq!(
                notes.contains(&PrecisionNote::CoverageReadsRoundedAlpha),
                coverage && want[3] == nearest,
                "{stem} {c:?} {coverage}: {notes:?}"
            );
        }
        for format in [PixelFormat::RGBA8Unorm, PixelFormat::RG11B10Float] {
            let c = ColorAttachmentDescriptor::new(format);
            let default = writes(&render(c, false, Mode::TowardZero));
            assert_eq!(
                writes(&render(c, false, Mode::NearestEven)),
                default,
                "{stem} {format:?}"
            );
        }
        let inputs = render(half, false, Mode::NearestEven);
        let default = compiled_for(&fa, &render(half, false, Mode::TowardZero), &p);
        assert_eq!(
            crate::pipeline::link::link(&[&va, &default], &inputs, &p).map(|_| ()),
            Err(Error::NeedsInput(RuntimeInput::ColorWrites)),
            "{stem}"
        );
    }
}

/// Layout 0 per vertex (stride 32), layout 3 per instance with a per-bind stride; attributes
/// 0 and 1 in layout 0, attribute 4 in layout 3.
fn descriptor() -> VertexDescriptor {
    let mut d = VertexDescriptor::new();
    d.layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(32)));
    let mut inst = VertexBufferLayoutDescriptor::new(None);
    inst.step_function = VertexStepFunction::PerInstance;
    d.layouts.insert(3, inst);
    d.attributes.insert(
        0,
        VertexAttributeDescriptor::new(VertexFormat::Float4, 0, 0),
    );
    d.attributes.insert(
        1,
        VertexAttributeDescriptor::new(VertexFormat::Float2, 16, 0),
    );
    d.attributes
        .insert(4, VertexAttributeDescriptor::new(VertexFormat::Float, 0, 3));
    d
}

/// Every attribute of `attrs` read as `float`.
fn floats(attrs: &[u32]) -> BTreeMap<u32, AttributeClass> {
    attrs.iter().map(|a| (*a, AttributeClass::Float)).collect()
}

/// A vertex stage reading `attrs` as `float4`, compiled under their projection on `p`: an
/// `Attribute` input per fixed-function attribute, a pulled entry per pulled one.
fn vertex_stage(p: &DeviceProfile, d: &VertexDescriptor, attrs: &[u32]) -> StageInterface {
    vertex_stage_for(p, d, attrs, false)
}

/// [`vertex_stage`] under a form that pulls every attribute where `pull_every`
/// (`vertex::vertex_fetch_projection_for`).
fn vertex_stage_for(
    p: &DeviceProfile,
    d: &VertexDescriptor,
    attrs: &[u32],
    pull_every: bool,
) -> StageInterface {
    let proj = vertex::vertex_fetch_projection_for(Some(d), &floats(attrs), p, pull_every)
        .expect("projection");
    let mut vs = iface(Stage::Vertex, vec![], vec![]);
    let f4 = io_ty(IoNumeric::Float, 4);
    for (a, f) in &proj.attributes {
        match f {
            VertexFetch::FixedFunction => vs.io.inputs.push(attr(*a, f4)),
            _ => vs.io.pulled.push(PulledInput::new(*a, f4, *f)),
        }
    }
    vs
}

fn render_with(d: VertexDescriptor) -> LinkInputs {
    let mut r = RenderLinkInputs::new();
    r.vertex_descriptor = Some(d);
    LinkInputs::Render(Box::new(r))
}

/// [`render_with`] for a form that pulls every attribute (`RenderLinkInputs::pull_every`).
fn render_pulled(d: VertexDescriptor) -> LinkInputs {
    let mut r = RenderLinkInputs::new();
    r.vertex_descriptor = Some(d);
    r.pull_every = true;
    LinkInputs::Render(Box::new(r))
}

/// Fixed-function attributes sit at dense locations in attribute order, bindings are dense in
/// buffer order with their rate and stride, and every committed profile agrees with the
/// projection: every attribute is fixed function where the profile's format table lists its
/// format for vertex buffers (and the projection is refused elsewhere); under a form that pulls
/// every attribute, every attribute is pulled.
#[test]
fn vertex_input_follows_the_projection_on_every_committed_profile() {
    let profiles = crate::spirv::testing::committed_profiles().expect("profiles");
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let d = descriptor();
        let fixed =
            |f| p.supports_format(f, crate::device::requirements::FormatUsage::VertexBuffer);
        let want = [
            (0, 0, vk::Format::R32G32B32A32_SFLOAT, 0),
            (1, 0, vk::Format::R32G32_SFLOAT, 16),
            (4, 3, vk::Format::R32_SFLOAT, 0),
        ];
        if !want.iter().all(|w| fixed(w.2)) {
            let proj = vertex::vertex_fetch_projection(Some(&d), &floats(&[0, 1, 4]), p);
            assert!(proj.is_err(), "{stem}: {proj:?}");
            continue;
        }
        let vs = vertex_stage(p, &d, &[0, 1, 4]);
        let va = artifact(vs, None);
        let l = link(&[&va], &render_with(d), p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let vi = &l.vertex_input;
        let mut binds_want = Vec::new();
        let mut locs_want = Vec::new();
        let mut pulled_want = Vec::new();
        for (attr, buffer, format, offset) in want {
            if !fixed(format) {
                pulled_want.push(attr);
                continue;
            }
            if !binds_want.contains(&buffer) {
                binds_want.push(buffer);
            }
            let binding = binds_want.iter().position(|b| *b == buffer).unwrap_or(0) as u32;
            locs_want.push((locs_want.len() as u32, binding, format, offset));
        }
        let locs: Vec<(u32, u32, vk::Format, u32)> = vi
            .attributes
            .iter()
            .map(|a| (a.location, a.binding, a.format, a.offset))
            .collect();
        assert_eq!(locs, locs_want, "{stem}");
        let binds: Vec<(u32, u32, vk::VertexInputRate, VertexStride)> = vi
            .bindings
            .iter()
            .map(|b| (b.binding, b.buffer_index, b.input_rate, b.stride))
            .collect();
        let all_binds = [
            (0, vk::VertexInputRate::VERTEX, VertexStride::Static(32)),
            (3, vk::VertexInputRate::INSTANCE, VertexStride::PerBind),
        ];
        let binds_want: Vec<(u32, u32, vk::VertexInputRate, VertexStride)> = binds_want
            .iter()
            .enumerate()
            .map(|(n, buffer)| {
                let (_, rate, stride) = all_binds
                    .iter()
                    .find(|b| b.0 == *buffer)
                    .copied()
                    .expect("layout");
                (n as u32, *buffer, rate, stride)
            })
            .collect();
        assert_eq!(binds, binds_want, "{stem}");
        let pulled: Vec<u32> = vi.pulled.iter().map(|a| a.attribute).collect();
        assert_eq!(pulled, pulled_want, "{stem}");
        let g = l.graphics.as_ref().expect("graphics");
        assert_eq!(
            g.dynamic_states
                .contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE),
            p.fields().dynamic_vertex_stride && fixed(vk::Format::R32_SFLOAT),
            "{stem}"
        );
    }
    // Under a form that pulls every attribute: no binding, no location.
    for (stem, p) in &crate::spirv::testing::committed_profiles().expect("profiles") {
        let d = descriptor();
        let Ok(proj) = vertex::vertex_fetch_projection_for(Some(&d), &floats(&[0, 1, 4]), p, true)
        else {
            continue;
        };
        assert_eq!(proj.attributes.len(), 3, "{stem}");
        let va = artifact(vertex_stage_for(p, &d, &[0, 1, 4], true), None);
        let l = link(&[&va], &render_pulled(d), p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let vi = &l.vertex_input;
        assert!(vi.attributes.is_empty() && vi.bindings.is_empty(), "{stem}");
        let pulled: Vec<u32> = vi.pulled.iter().map(|a| a.attribute).collect();
        assert_eq!(pulled, [0, 1, 4], "{stem}");
    }
}

/// On a device whose vertex buffers may lie across its bus, a pipeline pulls every attribute in its
/// projection and at link, as a form that pulls every attribute does, and the profile's fingerprint
/// is its own; its fields are those of the device without the fact.
#[test]
fn vertex_buffers_across_the_bus_have_every_attribute_pulled() {
    for (stem, stated) in crate::spirv::testing::committed_descriptions().expect("descriptions") {
        assert!(!stated.vertex_buffers_across_bus, "{stem}");
        let mut across = stated.clone();
        across.vertex_buffers_across_bus = true;
        let [plain, p] = [stated.clone(), across]
            .map(|d| Device::from_queries(d).expect("a device").profile().clone());
        assert_eq!(p.fields(), plain.fields(), "{stem}");
        assert_ne!(p.fingerprint(), plain.fingerprint(), "{stem}");
        let d = descriptor();
        let Ok(proj) = vertex::vertex_fetch_projection(Some(&d), &floats(&[0, 1, 4]), &p) else {
            continue;
        };
        assert_eq!(proj.attributes.len(), 3, "{stem}");
        let va = artifact(vertex_stage(&p, &d, &[0, 1, 4]), None);
        let l = link(&[&va], &render_with(d), &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let vi = &l.vertex_input;
        assert!(vi.attributes.is_empty() && vi.bindings.is_empty(), "{stem}");
        let pulled: Vec<u32> = vi.pulled.iter().map(|a| a.attribute).collect();
        assert_eq!(pulled, [0, 1, 4], "{stem}");
    }
}

/// An attribute set past the device's attribute or binding limit is refused (`VertexInputLayout`,
/// naming the limit), and under a form that pulls every attribute a pulled attribute links with
/// its layout; a stage compiled under another projection is refused.
#[test]
fn limits_refuse_attributes_and_a_foreign_projection_is_refused() {
    let p = profile("moltenvk-m3").expect("profile");
    let used = floats(&[0, 1, 4]);
    let d = descriptor();
    let fixed = |p: &DeviceProfile| {
        vertex::vertex_fetch_projection(Some(&d), &used, p).map(|proj| {
            proj.attributes
                .values()
                .all(|f| matches!(f, VertexFetch::FixedFunction))
        })
    };
    let refused = |p: &DeviceProfile, limit: &str| {
        let got = vertex::vertex_fetch_projection(Some(&d), &used, p);
        layout_refused(&got) && format!("{got:?}").contains(limit)
    };
    let mut ip = profile("moltenvk-m3").expect("profile");
    assert_eq!(fixed(&ip), Ok(true));
    ip.edit(|x| x.limits.max_vertex_input_attributes = 2);
    assert!(refused(&ip, "MaxVertexInputAttributes"));
    let mut ip = profile("moltenvk-m3").expect("profile");
    ip.edit(|x| x.limits.max_vertex_input_bindings = 1);
    assert!(refused(&ip, "MaxVertexInputBindings"));
    // Linking the pulled attributes lists them as pulled with their layouts.
    let vs = vertex_stage_for(&p, &d, &[0, 4], true);
    let va = artifact(vs, None);
    let l = link(&[&va], &render_pulled(d.clone()), &p).expect("link");
    let pulled: Vec<(u32, u32)> = (l.vertex_input.pulled.iter())
        .map(|a| (a.attribute, a.buffer_index))
        .collect();
    assert_eq!(pulled, [(0, 0), (4, 3)]);
    assert!(l.vertex_input.bindings.is_empty());
    // A stage pulling attribute 4 against a pipeline where it is fixed function: refused.
    let va = artifact(vertex_stage_for(&p, &d, &[4], true), None);
    let full = profile("moltenvk-m3").expect("profile");
    assert_eq!(
        link(&[&va], &render_with(d.clone()), &full).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::VertexAttribute { attribute: 4 })
    );
    // An attribute or layout the descriptor lacks.
    let mut vs = iface(Stage::Vertex, vec![], vec![]);
    vs.io.inputs.push(attr(9, io_ty(IoNumeric::Float, 4)));
    let va = artifact(vs, None);
    assert_eq!(
        link(&[&va], &render_with(d.clone()), &full).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::VertexAttribute { attribute: 9 })
    );
    let mut no_layout = d;
    no_layout.layouts.remove(&0);
    let vs = vertex_stage(&full, &descriptor(), &[0]);
    let va = artifact(vs, None);
    assert_eq!(
        link(&[&va], &render_with(no_layout), &full).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::VertexLayout { layout: 0 })
    );
}

/// A constant-step layout links to one binding of vertex rate, divisor
/// 1 and **stride 0**: a stride of 0 reads the layout's first element for every vertex, instance
/// and base instance, which is what Metal's constant step reads. The layout's own stride does not
/// reach the binding -- here it is set per bind (`MTLBufferLayoutStrideDynamic`) and the binding
/// is static all the same, because a fetch of one element has no use for a stride.
#[test]
fn a_constant_step_links_to_a_vertex_binding_of_zero_stride() {
    let p = crate::pipeline::testing::profile("nvidia-rtx5080-laptop").expect("profile");
    let mut d = descriptor();
    d.layouts.get_mut(&3).expect("layout 3").step_function = VertexStepFunction::Constant;
    let proj =
        vertex::vertex_fetch_projection(Some(&d), &floats(&[0, 1, 4]), &p).expect("projection");
    assert_eq!(proj.attributes[&4], VertexFetch::FixedFunction);
    let vs = vertex_stage(&p, &d, &[0, 1, 4]);
    let va = artifact(vs, None);
    let l = link(&[&va], &render_with(d), &p).expect("link");
    let vi = &l.vertex_input;
    assert!(vi.pulled.is_empty());
    let binds: Vec<(u32, vk::VertexInputRate, u32, VertexStride)> = vi
        .bindings
        .iter()
        .map(|b| (b.buffer_index, b.input_rate, b.divisor, b.stride))
        .collect();
    assert_eq!(
        binds,
        vec![
            (0, vk::VertexInputRate::VERTEX, 1, VertexStride::Static(32)),
            (3, vk::VertexInputRate::VERTEX, 1, VertexStride::Static(0)),
        ]
    );
    // The one layout whose stride is set per bind reads it no longer, so the pipeline needs no
    // dynamic stride state for it.
    let g = l.graphics.as_ref().expect("graphics");
    assert!(!g
        .dynamic_states
        .contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE));
}

/// An attribute is fixed function when fixed-function input delivers
/// the class the shader declares (`float` for float, normalized, and packed formats, `uint` for
/// unsigned-integer ones), and so is an unnormalized 8- or 16-bit integer format read into a
/// `float` attribute, in its scaled form; a signed-integer format into `uint` is fetched in fixed
/// function into an `int` variable. A 32-bit integer format into `float`, which no Vulkan format
/// converts, is pulled, and a float-class format into `uint` is an invalid descriptor, as on Metal.
#[test]
fn the_format_class_must_match_the_declared_type() {
    #[derive(Debug)]
    enum Want {
        Fixed,
        Signed,
        Pulled,
        Invalid,
    }
    let p = profile("moltenvk-m3").expect("profile");
    let mut d = VertexDescriptor::new();
    d.layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(64)));
    let cases = [
        (VertexFormat::UChar4, AttributeClass::Int, Want::Fixed),
        (VertexFormat::UShort2, AttributeClass::Int, Want::Fixed),
        (
            VertexFormat::UChar4Normalized,
            AttributeClass::Float,
            Want::Fixed,
        ),
        (VertexFormat::Half2, AttributeClass::Float, Want::Fixed),
        (VertexFormat::Float3, AttributeClass::Float, Want::Fixed),
        (VertexFormat::Char2, AttributeClass::Float, Want::Fixed),
        (VertexFormat::UShort2, AttributeClass::Float, Want::Fixed),
        (VertexFormat::Short4, AttributeClass::Float, Want::Fixed),
        (VertexFormat::Char4, AttributeClass::Int, Want::Signed),
        (VertexFormat::Int, AttributeClass::Int, Want::Signed),
        (VertexFormat::UInt, AttributeClass::Float, Want::Pulled),
        (VertexFormat::Int3, AttributeClass::Float, Want::Pulled),
        (VertexFormat::Float2, AttributeClass::Int, Want::Invalid),
        (
            VertexFormat::Short2Normalized,
            AttributeClass::Int,
            Want::Invalid,
        ),
    ];
    for (i, (format, numeric, want)) in cases.into_iter().enumerate() {
        let i = i as u32;
        d.attributes
            .insert(i, VertexAttributeDescriptor::new(format, 0, 0));
        let used = BTreeMap::from([(i, numeric)]);
        let got = vertex::vertex_fetch_projection(Some(&d), &used, &p);
        match (want, got) {
            (Want::Fixed, Ok(proj)) => {
                assert_eq!(
                    proj.attributes[&i],
                    VertexFetch::FixedFunction,
                    "{format:?}"
                )
            }
            (Want::Signed, Ok(proj)) => assert_eq!(
                proj.attributes[&i],
                VertexFetch::SignedFixedFunction,
                "{format:?} as {numeric:?}"
            ),
            (Want::Pulled, Ok(proj)) => assert_eq!(
                proj.attributes[&i],
                VertexFetch::pulled(&d.attributes[&i], &d.layouts[&0]),
                "{format:?}"
            ),
            (
                Want::Invalid,
                Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute { attribute })),
            ) => assert_eq!(attribute, i, "{format:?}"),
            (want, got) => panic!("{format:?} as {numeric:?}: want {want:?}, got {got:?}"),
        }
    }
}

/// Metal allows any byte offset and stride on Apple5 and later; Vulkan's fixed-function
/// attribute address must be a multiple of the component size (the whole size of a packed
/// format). The shader pulls an attribute whose offset or static stride breaks that rule.
/// A per-bind stride is the consumer's runtime fact and does not decide the projection.
#[test]
fn unaligned_attributes_are_pulled() {
    let p = profile("moltenvk-m3").expect("profile");
    let cases = [
        // (format, offset, stride, aligned)
        (VertexFormat::Float3, 0, Some(12), true),
        (VertexFormat::Float3, 2, Some(16), false),
        (VertexFormat::Float3, 0, Some(14), false),
        (VertexFormat::Half2, 2, Some(6), true),
        (VertexFormat::Half2, 1, Some(8), false),
        (VertexFormat::Half2, 0, Some(5), false),
        (VertexFormat::UChar4, 3, Some(7), true),
        (VertexFormat::UChar4NormalizedBGRA, 1, Some(5), true),
        (VertexFormat::UInt1010102Normalized, 2, Some(8), false),
        (VertexFormat::FloatRG11B10, 4, Some(8), true),
        (VertexFormat::Float, 2, None, false),
        (VertexFormat::Float, 4, None, true),
    ];
    for (format, offset, stride, aligned) in cases {
        let mut d = VertexDescriptor::new();
        d.layouts
            .insert(0, VertexBufferLayoutDescriptor::new(stride));
        d.attributes
            .insert(0, VertexAttributeDescriptor::new(format, offset, 0));
        let numeric = if crate::lower::stage_io::fetch::encoding(format)
            .expect("encoding")
            .is_float()
        {
            AttributeClass::Float
        } else {
            AttributeClass::Int
        };
        // Aligned, the format's own fetch decides (some formats are not vertex-buffer formats
        // on the profile); the plain float formats are.
        let base = matches!(
            crate::metal::vertex::tests::attribute_fetch(
                format,
                VertexStepFunction::PerVertex,
                1,
                &p
            ),
            Ok(crate::metal::vertex::AttributeFetch::FixedFunction { .. })
        );
        if matches!(
            format,
            VertexFormat::Float3 | VertexFormat::Half2 | VertexFormat::Float
        ) {
            assert!(base, "{format:?}");
        }
        let used = BTreeMap::from([(0, numeric)]);
        let got = vertex::vertex_fetch_projection(Some(&d), &used, &p);
        let what = format!("{format:?} at {offset} stride {stride:?}: {got:?}");
        match (aligned, base) {
            // The format's own refusal.
            (_, false) => assert!(got.is_err(), "{what}"),
            (true, true) => assert_eq!(
                got.map(|proj| proj.attributes[&0]),
                Ok(VertexFetch::FixedFunction),
                "{what}"
            ),
            (false, true) => assert!(
                matches!(
                    got.as_ref().map(|proj| &proj.attributes[&0]),
                    Ok(VertexFetch::Pulled { .. })
                ),
                "{what}"
            ),
        }
    }
}

/// The greatest aligned offset and stride that fit stay fixed function. The next aligned
/// offset or stride needs a shader fetch.
#[test]
fn attributes_past_the_offset_or_stride_limits_are_pulled() {
    let p = profile("lavapipe").expect("profile");
    let l = &p.fields().limits;
    let (max_off, max_stride) = (
        l.max_vertex_input_attribute_offset,
        l.max_vertex_input_binding_stride,
    );
    let fetch = |offset: u32, stride: u32| {
        let mut d = VertexDescriptor::new();
        d.layouts
            .insert(30, VertexBufferLayoutDescriptor::new(Some(stride)));
        d.attributes.insert(
            0,
            VertexAttributeDescriptor::new(VertexFormat::Float2, offset, 30),
        );
        vertex::vertex_fetch_projection(Some(&d), &floats(&[0]), &p).map(|proj| proj.attributes[&0])
    };
    assert_eq!(fetch(0, max_stride), Ok(VertexFetch::FixedFunction));
    assert!(matches!(
        fetch(0, max_stride + 4),
        Ok(VertexFetch::Pulled {
            buffer_index: 30,
            offset: 0,
            ..
        })
    ));
    let top = max_off & !3;
    assert_eq!(fetch(top, max_stride), Ok(VertexFetch::FixedFunction));
    assert!(matches!(
        fetch(top + 4, max_stride),
        Ok(VertexFetch::Pulled { .. })
    ));
}

/// On a portability-subset device a static stride must be a multiple of
/// `minVertexInputBindingStrideAlignment` and at least as large
/// (`VUID-VkVertexInputBindingDescription-stride-04456`): a layout that is not is pulled.
/// MoltenVK's committed capture reports 1, so there only a zero stride is pulled; a device
/// without the rule keeps a zero stride fixed function.
#[test]
fn portability_stride_alignment_pulls_static_strides() {
    let fetch = |p: &DeviceProfile, stride: u32| {
        let mut d = VertexDescriptor::new();
        d.layouts
            .insert(0, VertexBufferLayoutDescriptor::new(Some(stride)));
        d.attributes.insert(
            0,
            VertexAttributeDescriptor::new(VertexFormat::UChar4, 0, 0),
        );
        vertex::vertex_fetch_projection(Some(&d), &BTreeMap::from([(0, AttributeClass::Int)]), p)
            .map(|proj| proj.attributes[&0])
    };
    let fixed = Ok(VertexFetch::FixedFunction);
    let pulled = |r: &Result<VertexFetch, Error>| matches!(r, Ok(VertexFetch::Pulled { .. }));
    let mvk = profile("moltenvk-m3").expect("profile");
    assert_eq!(
        mvk.fields()
            .limits
            .min_vertex_input_binding_stride_alignment,
        Some(1)
    );
    assert_eq!(fetch(&mvk, 4), fixed);
    assert_eq!(fetch(&mvk, 5), fixed);
    assert!(pulled(&fetch(&mvk, 0)));
    let mut four = mvk.clone();
    four.edit(|x| x.limits.min_vertex_input_binding_stride_alignment = Some(4));
    assert_eq!(fetch(&four, 8), fixed);
    assert!(pulled(&fetch(&four, 6)));
    assert!(pulled(&fetch(&four, 2)));
    let lavapipe = profile("lavapipe").expect("profile");
    assert_eq!(fetch(&lavapipe, 0), fixed);
    assert_eq!(fetch(&lavapipe, 6), fixed);
}

/// The device's attribute limit counts fixed-function attributes alone: Metal's 31, past the 29
/// Intel's driver takes, are refused where fixed-function input fetches them, and a form that pulls
/// every attribute (a pipeline made for indirect command buffers) projects and links them.
#[test]
fn pulled_attributes_are_not_held_to_the_attribute_limit() {
    let p = profile("intel-irisxe-anv").expect("profile");
    assert_eq!(p.fields().limits.max_vertex_input_attributes, 29);
    let mut d = VertexDescriptor::new();
    d.layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(4 * 31)));
    for a in 0..31 {
        let attribute = VertexAttributeDescriptor::new(VertexFormat::Float, 4 * a, 0);
        d.attributes.insert(a, attribute);
    }
    let read: Vec<u32> = (0..31).collect();
    let fixed = vertex::vertex_fetch_projection(Some(&d), &floats(&read), &p);
    assert!(layout_refused(&fixed), "{fixed:?}");
    assert!(
        format!("{fixed:?}").contains("MaxVertexInputAttributes"),
        "{fixed:?}"
    );
    let va = artifact(vertex_stage_for(&p, &d, &read, true), None);
    let l = link(&[&va], &render_pulled(d), &p).expect("link");
    let pulled: Vec<u32> = (l.vertex_input.pulled.iter())
        .map(|a| a.attribute)
        .collect();
    assert_eq!(pulled, read);
    assert!(l.vertex_input.bindings.is_empty());
}

/// A form that pulls every attribute is refused neither for the device's vertex formats nor for
/// its divisor, which its fetch does not use: a per-instance rate past `maxVertexAttribDivisor` is
/// pulled there. `FloatRGB9E5` is pulled under both forms, at any rate. A rate of 0 is an invalid
/// descriptor and a per-patch step refused, under both forms.
#[test]
fn pulled_attributes_are_not_held_to_vertex_formats_or_the_divisor() {
    let p = profile("intel-irisxe-anv").expect("profile");
    let past = p.fields().limits.max_vertex_attrib_divisor.checked_add(1);
    let of = |format, step, rate, pull_every| {
        let mut layout = VertexBufferLayoutDescriptor::new(Some(16));
        (layout.step_function, layout.step_rate) = (step, rate);
        let mut d = VertexDescriptor::new();
        d.layouts.insert(0, layout);
        d.attributes
            .insert(0, VertexAttributeDescriptor::new(format, 0, 0));
        vertex::vertex_fetch_projection_for(Some(&d), &floats(&[0]), &p, pull_every)
            .map(|proj| proj.attributes[&0])
    };
    use VertexStepFunction as S;
    let float = VertexFormat::Float4;
    let rate = past.expect("a divisor limit below the largest rate");
    let fixed = of(float, S::PerInstance, rate, false);
    assert!(
        matches!(&fixed, Err(Error::Unsupported(u)) if u.feature == Feature::VertexStepRate),
        "{fixed:?}"
    );
    let shared = VertexFormat::FloatRGB9E5;
    for (format, pull_every) in [(float, true), (shared, false), (shared, true)] {
        let pulled = of(format, S::PerInstance, rate, pull_every);
        assert!(
            matches!(pulled, Ok(VertexFetch::Pulled { .. })),
            "{format:?} at rate {rate}: {pulled:?}"
        );
    }
    for pull_every in [false, true] {
        let zero = of(float, S::PerInstance, 0, pull_every);
        assert!(matches!(zero, Err(Error::InvalidDescriptor(_))), "{zero:?}");
        let patch = of(float, S::PerPatch, 1, pull_every);
        assert!(
            matches!(&patch, Err(Error::Unsupported(u)) if u.feature == Feature::Tessellation),
            "{patch:?}"
        );
    }
}

/// On a portability-subset device without `vertexAttributeAccessBeyondStride` an attribute must
/// end within its binding's stride
/// (`VUID-VkVertexInputAttributeDescription-vertexAttributeAccessBeyondStride-04457`): one whose
/// static stride it passes is pulled. MoltenVK's capture has the feature,
/// which keeps it fixed function, as does a device without the subset.
#[test]
fn the_portability_subset_pulls_attributes_past_their_stride() {
    let fetch = |p: &DeviceProfile, stride: u32| {
        let mut d = VertexDescriptor::new();
        d.layouts
            .insert(0, VertexBufferLayoutDescriptor::new(Some(stride)));
        // Bytes [8, 24) of each element.
        d.attributes.insert(
            0,
            VertexAttributeDescriptor::new(VertexFormat::Float4, 8, 0),
        );
        vertex::vertex_fetch_projection(Some(&d), &floats(&[0]), p).map(|proj| proj.attributes[&0])
    };
    let fixed = Ok(VertexFetch::FixedFunction);
    let beyond = VkFeature::VertexAttributeAccessBeyondStride;
    let mvk = profile("moltenvk-m3").expect("profile");
    assert!(mvk.fields().enabled.features.contains(&beyond));
    assert_eq!(fetch(&mvk, 16), fixed);
    let mut withheld = mvk.clone();
    withheld.edit(|x| {
        x.enabled.features.remove(&beyond);
    });
    assert!(matches!(
        fetch(&withheld, 16),
        Ok(VertexFetch::Pulled { .. })
    ));
    assert_eq!(fetch(&withheld, 24), fixed);
    assert_eq!(fetch(&profile("lavapipe").expect("profile"), 16), fixed);
}

/// A constant-alpha RGB blend factor (Metal's `BlendAlpha`, `OneMinusBlendAlpha`) is refused at
/// link on a portability-subset device without `constantAlphaColorBlendFactors`; as an alpha
/// factor, or on a device without the subset, it links. On an attachment the draw cannot write (an
/// empty mask) the blend writes nothing, so it is dropped there instead.
#[test]
fn the_portability_subset_can_withhold_constant_alpha_color_factors() {
    use crate::metal::BlendFactor;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fa = io_stage(Stage::Fragment, stage_io(vec![], vec![color(0, 0, f4)]));
    let inputs = |rgb: bool, factor| {
        let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        a.blending_enabled = true;
        if rgb {
            a.source_rgb_blend_factor = factor;
        } else {
            a.destination_alpha_blend_factor = factor;
        }
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(a);
        LinkInputs::Render(Box::new(r))
    };
    let constant_alpha = VkFeature::ConstantAlphaColorBlendFactors;
    let mvk = profile("moltenvk-m3").expect("profile");
    assert!(mvk.fields().enabled.features.contains(&constant_alpha));
    let mut withheld = mvk.clone();
    withheld.edit(|x| {
        x.enabled.features.remove(&constant_alpha);
    });
    for factor in [BlendFactor::BlendAlpha, BlendFactor::OneMinusBlendAlpha] {
        for p in [&mvk, &profile("lavapipe").expect("profile")] {
            assert!(
                link(&[&va, &fa], &inputs(true, factor), p).is_ok(),
                "{factor:?}"
            );
        }
        assert_eq!(
            link(&[&va, &fa], &inputs(true, factor), &withheld).unwrap_err(),
            tied(
                Unsupported::needs(
                    Feature::ConstantAlphaBlendFactor,
                    Capability::Feature(constant_alpha)
                ),
                Attachment::Color(0)
            ),
            "{factor:?}"
        );
        assert!(link(&[&va, &fa], &inputs(false, factor), &withheld).is_ok());
    }
    assert!(link(
        &[&va, &fa],
        &inputs(true, BlendFactor::BlendColor),
        &withheld
    )
    .is_ok());
    // Attachment 1, which no output names, blends with `BlendAlpha` under the empty mask link
    // gives it: kept where the device has the feature, dropped where the subset withholds it.
    let unwritten = || {
        let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = BlendFactor::BlendAlpha;
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        r.color_attachments[1] = Some(a);
        LinkInputs::Render(Box::new(r))
    };
    let blend_of_1 = |p: &DeviceProfile| {
        let g = link(&[&va, &fa], &unwritten(), p)
            .expect("links")
            .graphics
            .expect("graphics");
        let a = g.color_attachments[1].expect("attachment 1");
        assert!(a.write_mask.is_empty());
        a.blend
    };
    assert!(blend_of_1(&mvk).is_some_and(|b| b.constant_alpha_color()));
    assert_eq!(blend_of_1(&withheld), None);
}

/// The descriptor checks read the blend Metal was given, before the constant-alpha drop: a
/// `Source1Color` factor with no index-0 output (written by the second output alone, or by nothing
/// under an empty mask) is refused with `BlendAlpha` beside it whether or not the portability
/// subset withholds `constantAlphaColorBlendFactors`.
#[test]
fn the_constant_alpha_drop_follows_the_descriptor_checks() {
    use crate::metal::{BlendFactor, ColorWriteMask};
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let inputs = |mask| {
        let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = BlendFactor::BlendAlpha;
        a.destination_rgb_blend_factor = BlendFactor::Source1Color;
        a.write_mask = mask;
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(a);
        LinkInputs::Render(Box::new(r))
    };
    let constant_alpha = VkFeature::ConstantAlphaColorBlendFactors;
    let mvk = profile("moltenvk-m3").expect("profile");
    assert!(mvk.fields().fragment.dual_src_blend);
    let mut withheld = mvk.clone();
    withheld.edit(|x| {
        x.enabled.features.remove(&constant_alpha);
    });
    let invalid = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
        index: 0,
        metal: MetalAnswer::NilWithError,
    });
    for (output, mask) in [
        (color(0, 1, f4), ColorWriteMask::ALL),
        (color(0, 0, f4), ColorWriteMask::NONE),
    ] {
        let fa = io_stage(Stage::Fragment, stage_io(vec![], vec![output]));
        for p in [&mvk, &withheld] {
            assert_eq!(
                link(&[&va, &fa], &inputs(mask), p).map(|_| ()),
                Err(invalid.clone()),
                "{mask:?}"
            );
        }
    }
}

/// Under dynamic strides (a fixed-function per-bind layout on a profile with extended dynamic
/// state) every binding's stride is passed per bind, and a nonzero static stride must cover the
/// attributes its binding fetches (`VUID-vkCmdBindVertexBuffers2-pStrides-06209`): an attribute
/// ending past it is refused (`VertexInputLayout`), one within it and a zero stride stay fixed
/// function. Without dynamic strides the static stride is pipeline state and nothing is refused.
#[test]
fn static_strides_under_dynamic_strides_cover_their_attributes() {
    let project = |p: &DeviceProfile, stride: u32| {
        let mut d = VertexDescriptor::new();
        d.layouts
            .insert(0, VertexBufferLayoutDescriptor::new(Some(stride)));
        d.layouts.insert(1, VertexBufferLayoutDescriptor::new(None));
        // Bytes [0, 8) and [8, 12) of layout 0; layout 1's stride is per bind.
        d.attributes.insert(
            0,
            VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 0),
        );
        d.attributes
            .insert(1, VertexAttributeDescriptor::new(VertexFormat::Float, 8, 0));
        d.attributes
            .insert(2, VertexAttributeDescriptor::new(VertexFormat::Float, 0, 1));
        vertex::vertex_fetch_projection(Some(&d), &floats(&[0, 1, 2]), p)
    };
    let fixed = |p: &DeviceProfile, stride: u32| {
        let proj = project(p, stride).expect("projection");
        proj.attributes
            .iter()
            .filter(|(_, f)| matches!(f, VertexFetch::FixedFunction))
            .map(|(a, _)| *a)
            .collect::<Vec<u32>>()
    };
    let lavapipe = profile("lavapipe").expect("profile");
    assert!(lavapipe.fields().dynamic_vertex_stride);
    assert_eq!(fixed(&lavapipe, 12), [0, 1, 2]);
    assert_eq!(fixed(&lavapipe, 0), [0, 1, 2]);
    assert!(
        layout_refused(&project(&lavapipe, 8)),
        "the float at 8 ends past 8"
    );
    assert!(layout_refused(&project(&lavapipe, 4)), "both end past 4");
    let mut static_only = lavapipe.clone();
    static_only.edit(|x| x.dynamic_vertex_stride = false);
    assert_eq!(fixed(&static_only, 4), [0, 1, 2]);
}

/// Color attachments, depth, samples, and dynamic states map through the B3 tables.
#[test]
fn graphics_state_maps_the_descriptor() {
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    // Profiles whose format tables list the attachment formats (the floor profiles carry none).
    for stem in ["moltenvk-m3", "lavapipe", "amd-780m-radv"] {
        let p = profile(stem).expect("profile");
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        // Blended, adding the destination (one and zero, added, would store the source as no
        // blending does).
        let mut blended = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float);
        blended.blending_enabled = true;
        blended.destination_rgb_blend_factor = crate::metal::BlendFactor::One;
        r.color_attachments[2] = Some(blended);
        r.depth_format = Some(PixelFormat::Depth32Float);
        r.input_primitive_topology = crate::metal::PrimitiveTopologyClass::Line;
        let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
        let fa = artifact(iface(Stage::Fragment, vec![], vec![]), None);
        let l = link(&[&va, &fa], &LinkInputs::Render(Box::new(r.clone())), &p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let g = l.graphics.expect("graphics");
        assert_eq!(g.color_attachments.len(), 3, "{stem}");
        let c0 = g.color_attachments[0].expect("attachment 0");
        assert_eq!(c0.format, vk::Format::R8G8B8A8_UNORM, "{stem}");
        assert!(c0.blend.is_none());
        assert!(g.color_attachments[1].is_none());
        let c2 = g.color_attachments[2].expect("attachment 2");
        assert_eq!(c2.format, vk::Format::R32G32B32A32_SFLOAT, "{stem}");
        assert!(c2.blend.is_some());
        assert_eq!(g.depth_format, Some(vk::Format::D32_SFLOAT), "{stem}");
        assert_eq!(g.rasterization_samples, vk::SampleCountFlags::COUNT_1);
        assert_eq!(g.topology, vk::PrimitiveTopology::LINE_LIST);
        assert!(!g.rasterizer_discard);
        // Extended dynamic state makes the cull mode dynamic; the topology and its restart
        // follow with `extendedDynamicState2` too, together.
        assert_eq!(
            g.dynamic_states.contains(&vk::DynamicState::CULL_MODE),
            p.fields().dynamic_vertex_stride,
            "{stem}"
        );
        let input_assembly = p.fields().dynamic_vertex_stride
            && p.fields()
                .enabled
                .features
                .contains(&crate::device::requirements::VkFeature::ExtendedDynamicState2);
        for state in [
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        ] {
            assert_eq!(
                g.dynamic_states.contains(&state),
                input_assembly,
                "{stem}: {state:?}"
            );
        }
        assert!(g.dynamic_states.contains(&vk::DynamicState::VIEWPORT));
        // The sample count maps.
        let mut msaa = r.clone();
        msaa.raster_sample_count = 4;
        let g = link(&[&va], &LinkInputs::Render(Box::new(msaa)), &p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"))
            .graphics
            .expect("graphics");
        assert_eq!(g.rasterization_samples, vk::SampleCountFlags::COUNT_4);
        let mut odd = r.clone();
        odd.raster_sample_count = 3;
        assert!(matches!(
            link(&[&va, &fa], &LinkInputs::Render(Box::new(odd)), &p),
            Err(Error::InvalidDescriptor(_))
        ));
        // Alpha to one is carried into the state on a device with the feature, and the
        // pipeline's multisample requirements name it. Each of these profiles has `alphaToOne`.
        let mut a2one = r.clone();
        a2one.alpha_to_one = true;
        let g = link(&[&va, &fa], &LinkInputs::Render(Box::new(a2one)), &p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"))
            .graphics
            .expect("graphics");
        assert!(g.alpha_to_one, "{stem}");
        assert!(
            g.multisample_features().contains(&VkFeature::AlphaToOne),
            "{stem}"
        );
    }
}

/// `alphaToOneEnabled` is refused only where the device lacks Vulkan's `alphaToOne`, naming the
/// feature; a device that has it draws the pipeline (`graphics_state_maps_the_descriptor`).
#[test]
fn alpha_to_one_is_refused_only_without_the_feature() {
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    r.alpha_to_one = true;
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fa = artifact(iface(Stage::Fragment, vec![], vec![]), None);
    let inputs = LinkInputs::Render(Box::new(r));
    // `runtime-floor`, whose floor does not require `alphaToOne`.
    let p = profile("runtime-floor").expect("profile");
    assert!(!p.fields().enabled.features.contains(&VkFeature::AlphaToOne));
    assert_eq!(
        link(&[&va, &fa], &inputs, &p).unwrap_err(),
        Error::Unsupported(Unsupported::needs(
            Feature::AlphaToOne,
            Capability::Feature(VkFeature::AlphaToOne)
        ))
    );
    // The same inputs on a device with the feature link, and carry it.
    let p = profile("moltenvk-m3").expect("profile");
    let g = link(&[&va, &fa], &inputs, &p)
        .expect("moltenvk-m3 links")
        .graphics
        .expect("graphics");
    assert!(g.alpha_to_one);
}

/// The graphics state states whether the vertex function writes memory.
#[test]
fn the_graphics_state_states_a_vertex_function_that_writes_memory() {
    let p = profile("lavapipe").expect("profile");
    let r = RenderLinkInputs::new();
    let state = |writes: bool| {
        let mut vs = iface(Stage::Vertex, vec![], vec![]);
        vs.writes_memory = writes;
        let va = artifact(vs, None);
        link(&[&va], &LinkInputs::Render(Box::new(r.clone())), &p)
            .expect("link")
            .graphics
            .expect("graphics")
    };
    let (writes, pure) = (state(true), state(false));
    assert!(writes.vertex_writes_memory);
    assert!(!pure.vertex_writes_memory);
}

/// The pipeline's interface lists each stage whose function may read a resource beyond its bound
/// slots, in stage order, and only those.
#[test]
fn the_interface_lists_the_stages_that_read_beyond_their_slots() {
    let p = profile("lavapipe").expect("profile");
    let r = RenderLinkInputs::new();
    for (vertex, fragment, stages) in [
        (false, false, &[][..]),
        (false, true, &[Stage::Fragment][..]),
        (true, false, &[Stage::Vertex][..]),
        (true, true, &[Stage::Vertex, Stage::Fragment][..]),
    ] {
        let mut vs = iface(Stage::Vertex, vec![], vec![]);
        vs.reads_unbound_resources = vertex;
        let mut fs = iface(Stage::Fragment, vec![], vec![]);
        fs.reads_unbound_resources = fragment;
        let (va, fa) = (artifact(vs, None), artifact(fs, None));
        let linked = link(&[&va, &fa], &LinkInputs::Render(Box::new(r.clone())), &p)
            .expect("link")
            .interface;
        assert_eq!(linked.unbound_reading_stages, stages);
        assert_eq!(linked.reads_unbound_resources, vertex || fragment);
    }
}

/// The graphics state states whether the vertex function selects its viewport and whether a stage
/// declares `Layer`.
#[test]
fn the_graphics_state_states_a_viewport_selecting_or_layered_vertex_function() {
    use crate::pipeline::stage_io::StageBuiltin as B;
    let p = profile("lavapipe").expect("profile");
    let r = RenderLinkInputs::new();
    let state = |builtins: Vec<B>| {
        let mut vs = iface(Stage::Vertex, vec![], vec![]);
        vs.io.builtins.extend(builtins);
        let va = artifact(vs, None);
        link(&[&va], &LinkInputs::Render(Box::new(r.clone())), &p)
            .expect("link")
            .graphics
            .expect("graphics")
    };
    let (plain, viewport, layer) = (
        state(vec![]),
        state(vec![B::ViewportIndex]),
        state(vec![B::Layer]),
    );
    assert!(!plain.writes_viewport_index && !plain.declares_layer);
    assert!(viewport.writes_viewport_index);
    assert!(layer.declares_layer);
}

/// A color attachment that no output of the fragment function names keeps its contents, as Metal
/// kept one where measured: its write mask is empty, while every attachment the function writes
/// keeps the descriptor's mask and every attachment its blend state. A pipeline without a fragment
/// function writes no attachment. Under the descriptor's mask the older text of Vulkan's fragment
/// output interface leaves an attachment the fragment shader has no output for undefined (the
/// current text keeps it when no output is declared at its location), and with no fragment shader
/// undefined values may be written to every color attachment.
#[test]
fn a_color_attachment_the_fragment_does_not_write_keeps_its_contents() {
    use crate::metal::state::color_write_mask;
    use crate::metal::ColorWriteMask;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let u4 = io_ty(IoNumeric::Uint, 4);
    let partial = ColorWriteMask::RED | ColorWriteMask::ALPHA;
    let none = vk::ColorComponentFlags::empty();
    for stem in ["moltenvk-m3", "lavapipe", "amd-780m-radv"] {
        let p = profile(stem).expect("profile");
        let mut r = RenderLinkInputs::new();
        let mut masked = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        masked.write_mask = partial;
        r.color_attachments[0] = Some(masked);
        r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        // Blended, adding the destination (one and zero, added, would store the source as no
        // blending does).
        let mut blended = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        blended.blending_enabled = true;
        blended.destination_rgb_blend_factor = crate::metal::BlendFactor::One;
        r.color_attachments[3] = Some(blended);
        let inputs = LinkInputs::Render(Box::new(r));
        let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
        // Writes attachments 0 and 2; 1 (between them) and 3 have no output.
        let fa = io_stage(
            Stage::Fragment,
            stage_io(vec![], vec![color(0, 0, f4), color(2, 0, u4)]),
        );
        let masks = |stages: &[&FunctionArtifact]| -> Vec<vk::ColorComponentFlags> {
            let g = link(stages, &inputs, &p)
                .unwrap_or_else(|e| panic!("{stem}: {e}"))
                .graphics
                .expect("graphics");
            assert!(g.color_attachments[3]
                .expect("attachment 3")
                .blend
                .is_some());
            g.color_attachments
                .iter()
                .map(|c| c.expect("every attachment is set").write_mask)
                .collect()
        };
        let all = color_write_mask(ColorWriteMask::ALL).expect("mask");
        assert_eq!(
            masks(&[&va, &fa]),
            [color_write_mask(partial).expect("mask"), none, all, none],
            "{stem}"
        );
        assert_eq!(masks(&[&va]), [none; 4], "{stem}: no fragment function");
    }
}

/// Without `independentBlend` every element of `pAttachments` must be identical
/// (`VUID-VkPipelineColorBlendStateCreateInfo-pAttachments-00605`). On `runtime-floor`, which lacks
/// the feature, link gives every attachment one state where that is exact and refuses
/// `Unsupported{IndependentBlending, Feature(IndependentBlend)}` otherwise; on `lavapipe`, which
/// has it, the states stay the descriptor's (unwritten attachments masked) and the color blend
/// features name `independentBlend` exactly when the elements differ, an absent attachment's
/// element being the first present attachment's.
#[test]
fn attachment_states_are_identical_or_need_independent_blend() {
    use crate::device::requirements::FormatUsage;
    use crate::metal::state::color_write_mask;
    use crate::metal::{BlendFactor, ColorWriteMask};
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::graphics::GraphicsState;
    let f4 = io_ty(IoNumeric::Float, 4);
    let u4 = io_ty(IoNumeric::Uint, 4);
    let all = color_write_mask(ColorWriteMask::ALL).expect("mask");
    let red = color_write_mask(ColorWriteMask::RED).expect("mask");
    let none = vk::ColorComponentFlags::empty();
    let plain = ColorAttachmentDescriptor::new;
    let blended = |format| {
        let mut a = ColorAttachmentDescriptor::new(format);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = BlendFactor::SourceAlpha;
        a.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
        a
    };
    let masked = |mut a: ColorAttachmentDescriptor, mask| {
        a.write_mask = mask;
        a
    };
    // `runtime-floor` without `independentBlend`, which the runtime's floor requires.
    let floor =
        crate::pipeline::testing::profile_without("runtime-floor", &[VkFeature::IndependentBlend])
            .expect("profile");
    let lavapipe = profile("lavapipe").expect("profile");
    assert!(!floor.fields().fragment.independent_blend);
    assert!(lavapipe.fields().fragment.independent_blend);
    // Refused at the attachment whose state differs from the others'.
    let refused = |index: u32| {
        tied(
            Unsupported::needs(
                Feature::IndependentBlending,
                Capability::Feature(VkFeature::IndependentBlend),
            ),
            Attachment::Color(index),
        )
    };
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fragment = |outputs| io_stage(Stage::Fragment, stage_io(vec![], outputs));
    let link_on = |p: &DeviceProfile,
                   attachments: &[(usize, ColorAttachmentDescriptor)],
                   fs: Option<&FunctionArtifact>|
     -> Result<GraphicsState, Error> {
        let mut r = RenderLinkInputs::new();
        for (index, a) in attachments {
            r.color_attachments[*index] = Some(*a);
        }
        let stages: Vec<&FunctionArtifact> = std::iter::once(&va).chain(fs).collect();
        let g = link(&stages, &LinkInputs::Render(Box::new(r)), p)?
            .graphics
            .expect("graphics");
        // Without the feature, every element is identical, so none is required.
        if !p.fields().fragment.independent_blend {
            let elements = g.color_blend_attachments();
            assert!(elements.windows(2).all(|e| e[0] == e[1]), "{elements:?}");
            assert!(!g
                .color_blend_features()
                .contains(&VkFeature::IndependentBlend));
        }
        Ok(g)
    };
    let masks = |g: &GraphicsState| -> Vec<Option<vk::ColorComponentFlags>> {
        g.color_attachments
            .iter()
            .map(|a| a.map(|a| a.write_mask))
            .collect()
    };
    let independent = |g: &GraphicsState| {
        g.color_blend_features()
            .contains(&VkFeature::IndependentBlend)
    };

    // (i) An attachment the fragment function has no output for, between written ones, and an
    // absent attachment: masked where the device blends independently, written under the
    // others' mask where it does not (Vulkan leaves it unmodified).
    let attachments = [
        (0, plain(PixelFormat::RGBA8Unorm)),
        (1, plain(PixelFormat::RGBA32Float)),
        (3, plain(PixelFormat::RGBA32Uint)),
    ];
    let writes_0_3 = fragment(vec![color(0, 0, f4), color(3, 0, u4)]);
    let g = link_on(&lavapipe, &attachments, Some(&writes_0_3)).expect("lavapipe");
    assert_eq!(masks(&g), [Some(all), Some(none), None, Some(all)]);
    assert!(independent(&g));
    let g = link_on(&floor, &attachments, Some(&writes_0_3)).expect("floor");
    assert_eq!(masks(&g), [Some(all), Some(all), None, Some(all)]);
    assert_eq!(g.color_blend_attachments(), [(all, None); 4]);
    // Every attachment written: identical everywhere, nothing required.
    let writes_0_1_3 = fragment(vec![color(0, 0, f4), color(1, 0, f4), color(3, 0, u4)]);
    for p in [&floor, &lavapipe] {
        let g = link_on(p, &attachments, Some(&writes_0_1_3)).expect("every attachment written");
        assert_eq!(masks(&g), [Some(all), Some(all), None, Some(all)]);
        assert!(!independent(&g));
    }

    // No fragment function: every mask is empty, so no blend writes anything; without the
    // feature none blends.
    let attachments = [
        (0, blended(PixelFormat::RGBA8Unorm)),
        (1, plain(PixelFormat::RGBA32Float)),
    ];
    let g = link_on(&lavapipe, &attachments, None).expect("lavapipe");
    assert_eq!(masks(&g), [Some(none), Some(none)]);
    assert!(g.color_attachments[0]
        .expect("attachment 0")
        .blend
        .is_some());
    assert!(independent(&g));
    let g = link_on(&floor, &attachments, None).expect("floor");
    assert_eq!(g.color_blend_attachments(), [(none, None); 2]);

    // (ii) Written attachments whose blend states or masks differ: no identical state is exact.
    let writes_0_1 = fragment(vec![color(0, 0, f4), color(1, 0, f4)]);
    for attachments in [
        [
            (0, blended(PixelFormat::RGBA8Unorm)),
            (1, plain(PixelFormat::RGBA8Unorm)),
        ],
        [
            (0, plain(PixelFormat::RGBA8Unorm)),
            (
                1,
                masked(plain(PixelFormat::RGBA8Unorm), ColorWriteMask::RED),
            ),
        ],
        [
            (0, plain(PixelFormat::RGBA8Unorm)),
            (
                1,
                masked(plain(PixelFormat::RGBA8Unorm), ColorWriteMask::NONE),
            ),
        ],
    ] {
        assert_eq!(
            link_on(&floor, &attachments, Some(&writes_0_1)).unwrap_err(),
            refused(1),
            "{attachments:?}"
        );
        let g = link_on(&lavapipe, &attachments, Some(&writes_0_1)).expect("lavapipe");
        assert!(independent(&g), "{attachments:?}");
    }
    // The same blend and mask on every written attachment: kept as they are.
    let attachments = [
        (
            0,
            masked(blended(PixelFormat::RGBA8Unorm), ColorWriteMask::RED),
        ),
        (
            1,
            masked(blended(PixelFormat::RGBA16Float), ColorWriteMask::RED),
        ),
    ];
    for p in [&floor, &lavapipe] {
        let g = link_on(p, &attachments, Some(&writes_0_1)).expect("identical");
        assert_eq!(masks(&g), [Some(red), Some(red)]);
        assert!(g
            .color_attachments
            .iter()
            .all(|a| a.unwrap().blend.is_some()));
        assert!(!independent(&g));
    }

    // An unwritten attachment takes the written one's blend only where its format blends.
    let writes_0 = fragment(vec![color(0, 0, f4)]);
    let blend_into = |format| [(0, blended(PixelFormat::RGBA8Unorm)), (1, plain(format))];
    assert!(!floor.supports_format(
        vk::Format::R32G32B32A32_SFLOAT,
        FormatUsage::ColorAttachmentBlend
    ));
    assert_eq!(
        link_on(
            &floor,
            &blend_into(PixelFormat::RGBA32Float),
            Some(&writes_0)
        )
        .unwrap_err(),
        refused(1)
    );
    let g = link_on(
        &floor,
        &blend_into(PixelFormat::RGBA16Float),
        Some(&writes_0),
    )
    .expect("a blendable unwritten attachment");
    let kept = g.color_attachments[0].expect("attachment 0");
    assert_eq!(
        g.color_attachments[1].expect("attachment 1").blend,
        kept.blend
    );
    assert_eq!(masks(&g), [Some(all), Some(all)]);
    for format in [PixelFormat::RGBA32Float, PixelFormat::RGBA16Float] {
        let g = link_on(&lavapipe, &blend_into(format), Some(&writes_0)).expect("lavapipe");
        assert_eq!(masks(&g), [Some(all), Some(none)]);
        assert!(g.color_attachments[1].unwrap().blend.is_none());
    }

    // A written attachment under an empty mask and an unwritten one: nothing is written, so
    // neither blends without the feature.
    let attachments = [
        (
            0,
            masked(blended(PixelFormat::RGBA8Unorm), ColorWriteMask::NONE),
        ),
        (1, plain(PixelFormat::RGBA32Float)),
    ];
    let g = link_on(&floor, &attachments, Some(&writes_0)).expect("floor");
    assert_eq!(g.color_blend_attachments(), [(none, None); 2]);
    let g = link_on(&lavapipe, &attachments, Some(&writes_0)).expect("lavapipe");
    assert!(independent(&g), "the masks agree, the blends differ");
}

/// A blend that reads the fragment's second output needs `dualSrcBlend`: the color blend features
/// name it exactly then, and a device without it refuses the factor at link.
#[test]
fn a_dual_source_blend_needs_dual_src_blend() {
    use crate::metal::BlendFactor;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fa = io_stage(
        Stage::Fragment,
        stage_io(vec![], vec![color(0, 0, f4), color(0, 1, f4)]),
    );
    let inputs = |factor| {
        let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        a.blending_enabled = true;
        a.destination_rgb_blend_factor = factor;
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(a);
        LinkInputs::Render(Box::new(r))
    };
    let lavapipe = profile("lavapipe").expect("profile");
    assert!(lavapipe.fields().fragment.dual_src_blend);
    for (factor, dual) in [
        (BlendFactor::OneMinusSource1Color, true),
        (BlendFactor::OneMinusSourceAlpha, false),
    ] {
        let g = link(&[&va, &fa], &inputs(factor), &lavapipe)
            .expect("lavapipe")
            .graphics
            .expect("graphics");
        assert_eq!(
            g.color_blend_features(),
            if dual {
                BTreeSet::from([VkFeature::DualSrcBlend])
            } else {
                BTreeSet::new()
            },
            "{factor:?}"
        );
    }
    // `runtime-floor`, whose floor does not require `dualSrcBlend`.
    let floor = profile("runtime-floor").expect("profile");
    assert!(!floor.fields().fragment.dual_src_blend);
    assert_eq!(
        link(
            &[&va, &fa],
            &inputs(BlendFactor::OneMinusSource1Color),
            &floor
        )
        .unwrap_err(),
        tied(
            Unsupported::needs(
                Feature::DualSourceBlending,
                Capability::Feature(VkFeature::DualSrcBlend)
            ),
            Attachment::Color(0)
        )
    );
}

/// The dual-source limit holds the location of every output written, not how many there are: a
/// blend by a second output at color 0 beside a written color 2 needs three, on a device of two.
#[test]
fn a_dual_source_blend_counts_to_the_highest_location() {
    use crate::metal::BlendFactor;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let f4 = io_ty(IoNumeric::Float, 4);
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let mut p = profile("lavapipe").expect("profile");
    p.edit(|x| x.limits.max_fragment_dual_src_attachments = 2);
    let linked = |other: u32| {
        let outputs = vec![color(0, 0, f4), color(0, 1, f4), color(other, 0, f4)];
        let fa = io_stage(Stage::Fragment, stage_io(vec![], outputs));
        let mut a = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        let mut r = RenderLinkInputs::new();
        r.color_attachments[other as usize] = Some(a);
        a.blending_enabled = true;
        a.destination_rgb_blend_factor = BlendFactor::OneMinusSource1Color;
        r.color_attachments[0] = Some(a);
        link(&[&va, &fa], &LinkInputs::Render(Box::new(r)), &p)
    };
    linked(1).expect("locations 0 and 1");
    let refused = linked(2).expect_err("location 2");
    let Error::Unsupported(u) = &refused else {
        panic!("{refused:?}");
    };
    let needs = Capability::Limit {
        limit: VkLimit::MaxFragmentDualSrcAttachments,
        required: 3,
        available: 2,
    };
    assert_eq!(u.needs, crate::error::Needs::AnyOf(vec![vec![needs]]));
}

/// More color attachments than `maxColorAttachments` is refused naming the limit.
#[test]
fn color_attachments_beyond_the_limit_are_refused() {
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let mut p = profile("moltenvk-m3").expect("profile");
    p.edit(|x| x.limits.max_color_attachments = 4);
    let mut r = RenderLinkInputs::new();
    r.color_attachments[5] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    match link(&[&va], &LinkInputs::Render(Box::new(r)), &p) {
        Err(Error::Unsupported(u)) => assert_eq!(
            u.needs,
            crate::error::Needs::AnyOf(vec![vec![Capability::Limit {
                limit: VkLimit::MaxColorAttachments,
                required: 6,
                available: 4
            }]])
        ),
        other => panic!("{other:?}"),
    }
}

/// Metal's fragment output rules at link, each measured on an Apple M3 Max: an output with fewer
/// components than its attachment's channels is Metal's pipeline error (either dual-source index,
/// `A8Unorm` needing four); an attachment named only by a dual-source second output is left
/// unmodified (unblended, or blended without a `Source1` factor), and a blend that reads the second
/// output needs the first; without independent blending such an attachment keeps its empty mask.
#[test]
fn color_outputs_follow_metals_measured_rules() {
    use crate::metal::state::color_write_mask;
    use crate::metal::{BlendFactor, ColorWriteMask};
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::graphics::GraphicsState;
    let f = |n| io_ty(IoNumeric::Float, n);
    let all = color_write_mask(ColorWriteMask::ALL).expect("mask");
    let none = vk::ColorComponentFlags::empty();
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fragment = |outputs| io_stage(Stage::Fragment, stage_io(vec![], outputs));
    let link_on = |p: &DeviceProfile,
                   attachments: &[(usize, ColorAttachmentDescriptor)],
                   fs: &FunctionArtifact|
     -> Result<GraphicsState, Error> {
        let mut r = RenderLinkInputs::new();
        for (index, a) in attachments {
            r.color_attachments[*index] = Some(*a);
        }
        Ok(link(&[&va, fs], &LinkInputs::Render(Box::new(r)), p)?
            .graphics
            .expect("graphics"))
    };
    let invalid = |index| {
        Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index,
            metal: MetalAnswer::NilWithError,
        })
    };
    let lavapipe = profile("lavapipe").expect("profile");
    // `runtime-floor` without `independentBlend`, which the runtime's floor requires.
    let floor =
        crate::pipeline::testing::profile_without("runtime-floor", &[VkFeature::IndependentBlend])
            .expect("profile");
    for p in [&lavapipe, &profile("moltenvk-m3").expect("profile")] {
        // Components against channels.
        for (format, components, ok) in [
            (PixelFormat::RGBA8Unorm, 2, false),
            (PixelFormat::RGBA8Unorm, 3, false),
            (PixelFormat::RGBA8Unorm, 4, true),
            (PixelFormat::BGRA8Unorm, 3, false),
            (PixelFormat::RGB10A2Unorm, 3, false),
            (PixelFormat::RGBA16Float, 1, false),
            (PixelFormat::RG11B10Float, 2, false),
            (PixelFormat::RG11B10Float, 3, true),
            (PixelFormat::RG16Float, 1, false),
            (PixelFormat::RG16Float, 2, true),
            (PixelFormat::R32Float, 1, true),
            (PixelFormat::R32Float, 4, true),
        ] {
            let attachments = [(0, ColorAttachmentDescriptor::new(format))];
            for index in [0, 1] {
                let fs = fragment(if index == 0 {
                    vec![color(0, 0, f(components))]
                } else {
                    vec![color(0, 1, f(components))]
                });
                let got = link_on(p, &attachments, &fs).map(|_| ());
                assert_eq!(
                    got,
                    if ok { Ok(()) } else { Err(invalid(0)) },
                    "{format:?} from {components} components at index {index}"
                );
            }
        }
        // An output to an absent attachment is discarded whatever its width.
        let attachments = [(0, ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm))];
        let narrow_absent = fragment(vec![color(0, 0, f(4)), color(1, 0, f(2))]);
        link_on(p, &attachments, &narrow_absent).expect("an absent attachment");
    }

    // An attachment named only by a second output keeps its contents.
    let second_only = fragment(vec![color(0, 1, f(4))]);
    // Blended, adding the destination (one and zero, added, would store the source as no
    // blending does).
    let mut blended = ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float);
    blended.blending_enabled = true;
    blended.destination_rgb_blend_factor = crate::metal::BlendFactor::One;
    for a in [
        ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float),
        blended,
    ] {
        let g = link_on(&lavapipe, &[(0, a)], &second_only).expect("second output only");
        assert_eq!(
            g.color_attachments[0].expect("attachment 0").write_mask,
            none
        );
    }
    // A blend that reads the second output needs the first.
    let mut dual = blended;
    dual.destination_rgb_blend_factor = BlendFactor::Source1Color;
    assert_eq!(
        link_on(&lavapipe, &[(0, dual)], &second_only).unwrap_err(),
        invalid(0)
    );
    let both = fragment(vec![color(0, 0, f(4)), color(0, 1, f(4))]);
    let g = link_on(&lavapipe, &[(0, dual)], &both).expect("both outputs");
    assert_eq!(
        g.color_attachments[0].expect("attachment 0").write_mask,
        all
    );
    // Without independent blending, the second-output-only attachment's empty mask stays: beside
    // a written attachment no identical state is exact, alone it is masked.
    let plain = ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float);
    let mixed = fragment(vec![color(0, 1, f(4)), color(1, 0, f(4))]);
    assert_eq!(
        link_on(&floor, &[(0, plain), (1, plain)], &mixed).unwrap_err(),
        tied(
            Unsupported::needs(
                Feature::IndependentBlending,
                Capability::Feature(VkFeature::IndependentBlend),
            ),
            Attachment::Color(0)
        )
    );
    let g = link_on(&lavapipe, &[(0, plain), (1, plain)], &mixed).expect("lavapipe");
    let masks: Vec<_> = g
        .color_attachments
        .iter()
        .map(|a| a.expect("present").write_mask)
        .collect();
    assert_eq!(masks, [none, all]);
    let g = link_on(&floor, &[(0, plain)], &second_only).expect("floor");
    assert_eq!(g.color_blend_attachments(), [(none, None)]);
}

/// Alpha to coverage reads the alpha of the first output at attachment 0. Metal leaves the coverage
/// as rasterized without a four-component float output there (none, a narrower or an integer one;
/// measured at 1 and 4 samples), and Vulkan requires one
/// (`VUID-VkGraphicsPipelineCreateInfo-alphaToCoverageEnable-08891`), so link turns it off; over
/// an integer attachment 0 Metal refuses the descriptor.
#[test]
fn alpha_to_coverage_reads_a_four_component_float_output_at_attachment_0() {
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let p = profile("lavapipe").expect("profile");
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let fragment = |outputs| io_stage(Stage::Fragment, stage_io(vec![], outputs));
    let coverage = |attachments: &[(usize, PixelFormat)],
                    fs: Option<&FunctionArtifact>|
     -> Result<bool, Error> {
        let mut r = RenderLinkInputs::new();
        r.alpha_to_coverage = true;
        for &(index, format) in attachments {
            r.color_attachments[index] = Some(ColorAttachmentDescriptor::new(format));
        }
        let stages: Vec<&FunctionArtifact> = std::iter::once(&va).chain(fs).collect();
        Ok(link(&stages, &LinkInputs::Render(Box::new(r)), &p)?
            .graphics
            .expect("graphics")
            .alpha_to_coverage)
    };
    let f = |n| io_ty(IoNumeric::Float, n);
    let u4 = io_ty(IoNumeric::Uint, 4);
    let rgba = [(0, PixelFormat::RGBA16Float), (1, PixelFormat::RGBA16Float)];
    assert_eq!(
        coverage(&rgba, Some(&fragment(vec![color(0, 0, f(4))]))),
        Ok(true)
    );
    // Alpha at attachment 0 counts when the attachment is absent, as Metal reads it there.
    assert_eq!(
        coverage(
            &[(1, PixelFormat::RGBA16Float)],
            Some(&fragment(vec![color(0, 0, f(4)), color(1, 0, f(4))]))
        ),
        Ok(true)
    );
    for (attachments, fs) in [
        (&rgba[..], None),
        (&rgba[..], Some(fragment(vec![color(1, 0, f(4))]))),
        (&rgba[..], Some(fragment(vec![color(0, 1, f(4))]))),
        (
            &[(0, PixelFormat::RG11B10Float)][..],
            Some(fragment(vec![color(0, 0, f(3))])),
        ),
        (
            &[(0, PixelFormat::R32Float)][..],
            Some(fragment(vec![color(0, 0, f(1))])),
        ),
        (
            &[(1, PixelFormat::RGBA16Float)][..],
            Some(fragment(vec![color(0, 0, u4), color(1, 0, f(4))])),
        ),
    ] {
        assert_eq!(
            coverage(attachments, fs.as_ref()),
            Ok(false),
            "{attachments:?}"
        );
    }
    assert_eq!(
        coverage(
            &[(0, PixelFormat::RGBA32Uint)],
            Some(&fragment(vec![color(0, 0, u4)]))
        ),
        Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: 0,
            metal: MetalAnswer::EndsProcess,
        }))
    );
    // Over an attachment 0 of an extended-range form, which a function writes as raw texels or
    // codes, it is refused naming its own cause, apart from a read of the attachment's: before
    // the outputs are looked at, so with no fragment function too.
    for pf in [
        PixelFormat::RGB10A82PXR10,
        PixelFormat::BGRA10XR,
        PixelFormat::BGR10XRSRGB,
    ] {
        let refused = Unsupported::format_use(crate::error::FormatCause::ExtendedRangeCoverage)
            .at_attachment(Attachment::Color(0));
        assert_eq!(coverage(&[(0, pf)], None), Err(refused.into()), "{pf:?}");
    }
}

/// A raster sample count above 1 must be one the device's framebuffer sample counts list for
/// every kind of attachment the pipeline has: float and integer color, depth, and stencil by their
/// formats' components, or none at all; a color attachment may instead take its own format's count.
/// The state names the properties, link refuses a count the profile lacks naming every alternative,
/// and one sample or a pipeline without rasterization needs nothing.
#[test]
fn the_raster_sample_count_needs_the_framebuffer_sample_counts() {
    use crate::device::requirements::VkProperty as P;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::graphics::GraphicsState;
    let base = profile("moltenvk-m3").expect("profile");
    for count in [1, 2, 4] {
        for property in [
            P::FramebufferColorSampleCount,
            P::FramebufferIntegerColorSampleCount,
            P::FramebufferDepthSampleCount,
            P::FramebufferStencilSampleCount,
            P::FramebufferNoAttachmentsSampleCount,
        ] {
            assert!(base.fields().enabled.properties.contains(&property(count)));
        }
    }
    assert!(!base
        .fields()
        .enabled
        .properties
        .contains(&P::FramebufferColorSampleCount(8)));
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let link_on = |p: &DeviceProfile,
                   colors: &[PixelFormat],
                   depth: Option<PixelFormat>,
                   stencil: Option<PixelFormat>,
                   count: u32,
                   rasterize: bool|
     -> Result<GraphicsState, Error> {
        let mut r = RenderLinkInputs::new();
        for (i, &format) in colors.iter().enumerate() {
            r.color_attachments[i] = Some(ColorAttachmentDescriptor::new(format));
        }
        r.depth_format = depth;
        r.stencil_format = stencil;
        r.raster_sample_count = count;
        r.rasterization_enabled = rasterize;
        Ok(link(&[&va], &LinkInputs::Render(Box::new(r)), p)?
            .graphics
            .expect("graphics"))
    };
    // Refused at the attachment the property is the need of: the first color attachment of the
    // kind, the depth or the stencil attachment, and none without attachments.
    let refused = |alternatives: &[P], colors: &[PixelFormat]| {
        let u = Unsupported::needs_any_of(
            Feature::RasterSampleCount,
            alternatives
                .iter()
                .map(|&p| vec![Capability::Property(p)])
                .collect(),
        );
        let integer =
            |f: PixelFormat| crate::metal::format::sampled_type(f) != Some(SampledType::Float);
        let attachment = match alternatives[0] {
            P::FramebufferColorSampleCount(_) => colors.iter().position(|&f| !integer(f)),
            P::FramebufferIntegerColorSampleCount(_) => colors.iter().position(|&f| integer(f)),
            P::FramebufferDepthSampleCount(_) => return tied(u, Attachment::Depth),
            P::FramebufferStencilSampleCount(_) => return tied(u, Attachment::Stencil),
            _ => None,
        };
        match attachment {
            Some(index) => tied(u, Attachment::Color(index as u32)),
            None => Error::Unsupported(u),
        }
    };
    // A need's alternatives: a color attachment's own format's count after its kind's.
    let alternatives = |property: P| match property {
        P::FramebufferColorSampleCount(n) => vec![
            property,
            P::ColorAttachmentSampleCount(vk::Format::R8G8B8A8_UNORM, n),
        ],
        P::FramebufferIntegerColorSampleCount(n) => vec![
            property,
            P::ColorAttachmentSampleCount(vk::Format::R32G32B32A32_UINT, n),
        ],
        _ => vec![property],
    };
    let set = |props: &[P]| props.iter().copied().collect::<BTreeSet<P>>();
    let rgba8 = PixelFormat::RGBA8Unorm;
    let uint = PixelFormat::RGBA32Uint;
    let d32s8 = PixelFormat::Depth32FloatStencil8;
    // Each kind of attachment names its own property.
    for (colors, depth, stencil, want) in [
        (
            vec![rgba8],
            None,
            None,
            vec![P::FramebufferColorSampleCount(4)],
        ),
        (
            vec![rgba8, uint],
            None,
            None,
            vec![
                P::FramebufferColorSampleCount(4),
                P::FramebufferIntegerColorSampleCount(4),
            ],
        ),
        (
            vec![],
            Some(PixelFormat::Depth32Float),
            None,
            vec![P::FramebufferDepthSampleCount(4)],
        ),
        (
            vec![],
            None,
            Some(PixelFormat::Stencil8),
            vec![P::FramebufferStencilSampleCount(4)],
        ),
        (
            vec![],
            Some(d32s8),
            Some(d32s8),
            vec![
                P::FramebufferDepthSampleCount(4),
                P::FramebufferStencilSampleCount(4),
            ],
        ),
        (
            vec![],
            None,
            None,
            vec![P::FramebufferNoAttachmentsSampleCount(4)],
        ),
    ] {
        let g = link_on(&base, &colors, depth, stencil, 4, true).expect("4 samples");
        assert_eq!(
            g.sample_count_properties(&base.fields().enabled.properties),
            Ok(set(&want)),
            "{colors:?} {depth:?}"
        );
        // The same pipeline on a profile lacking any one of them, and its format's own count, is
        // refused naming both.
        for &missing in &want {
            let mut p = base.clone();
            for alternative in alternatives(missing) {
                p.edit(|x| {
                    x.enabled.properties.remove(&alternative);
                });
            }
            assert_eq!(
                link_on(&p, &colors, depth, stencil, 4, true).unwrap_err(),
                refused(&alternatives(missing), &colors),
                "{missing:?}"
            );
        }
        // Eight samples are beyond this device for every kind.
        assert!(matches!(
            link_on(&base, &colors, depth, stencil, 8, true),
            Err(Error::Unsupported(u)) if u.feature == Feature::RasterSampleCount
        ));
        // One sample, or no rasterization, needs nothing.
        let mut bare = base.clone();
        bare.edit(|x| {
            x.enabled.properties.clear();
        });
        let none = &bare.fields().enabled.properties;
        let g = link_on(&bare, &colors, depth, stencil, 1, true).expect("one sample");
        assert_eq!(g.sample_count_properties(none), Ok(BTreeSet::new()));
        let g = link_on(&bare, &colors, depth, stencil, 8, false).expect("no rasterization");
        assert_eq!(g.sample_count_properties(none), Ok(BTreeSet::new()));
    }
    // A color attachment's own format may take a count its kind's limit lacks: the pipeline then
    // needs that format's count; the kind's limit, where the device has it, is named first.
    let integer = P::FramebufferIntegerColorSampleCount(4);
    let own = P::ColorAttachmentSampleCount(vk::Format::R32G32B32A32_UINT, 4);
    let mut p = base.clone();
    p.edit(|x| {
        x.enabled.properties.remove(&integer);
    });
    p.edit(|x| {
        x.enabled.properties.insert(own);
    });
    let g = link_on(&p, &[uint], None, None, 4, true).expect("the format's own count");
    assert_eq!(
        g.sample_count_properties(&p.fields().enabled.properties),
        Ok(set(&[own]))
    );
    let mut both = base.clone();
    both.edit(|x| {
        x.enabled.properties.insert(own);
    });
    let g = link_on(&both, &[uint], None, None, 4, true).expect("the kind's count");
    assert_eq!(
        g.sample_count_properties(&both.fields().enabled.properties),
        Ok(set(&[integer]))
    );
}

/// Under multisampling Metal (Apple M3 Max, 4x) runs a fragment function that reads
/// `[[sample_id]]` or a sample-qualified varying once per covered sample, and every invocation
/// reads its position, its center and centroid varyings, its point and barycentric coordinates,
/// and its sample mask as the pixel's. Vulkan runs per sample only under sample shading, which
/// `SampleId` turns on and a `Sample` input may, and moves those reads to the sample there. A
/// function that writes memory runs as any other, as the device runs it
/// (`PrecisionNote::DeviceFragmentRuns`): its writes change nothing link decides. The same
/// pipelines at one sample, a pixel-rate function that reads them, with side effects or without, a
/// per-sample one that does not, one compiled for the pipeline that reads `[[position]]`'s x and y
/// or its center varyings at the pixel, and a per-sample one that reads `[[position]]`'s z or w, a
/// centroid varying, or its point or barycentric coordinates where Vulkan evaluates them (which
/// the compile layer notes), link, and none needs `sampleRateShading` for its multisample state.
/// A per-sample function whose pixel reads all have forms on the device, compiled without
/// `multisampled`, needs that input. A device without `sampleRateShading` is named for a read that
/// recompiling would not fix, and links the side effects.
#[test]
fn multisampled_fragment_invocations_follow_metals_measured_rules() {
    use crate::error::RuntimeInput;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::stage_io::StageBuiltin as B;
    let f4 = io_ty(IoNumeric::Float, 4);
    let smooth = |sampling| {
        Some(Interpolation::Smooth {
            sampling,
            perspective: true,
        })
    };
    let mut vs = iface(Stage::Vertex, vec![], vec![]);
    vs.io = positioned(
        Stage::Vertex,
        stage_io(
            vec![],
            ["c", "k", "s", "f"]
                .iter()
                .map(|n| varying(n, f4, None))
                .collect(),
        ),
    );
    let va = artifact(vs, None);
    let fragment = |inputs: Vec<IoVariable>, builtins: Vec<B>, writes: bool| {
        let mut fs = iface(Stage::Fragment, vec![], vec![]);
        fs.io = stage_io(inputs, vec![color(0, 0, f4)]);
        fs.io.builtins = builtins;
        fs.writes_memory = writes;
        artifact(fs, None)
    };
    // Compiled for a multisampled pipeline: `[[position]]`'s x and y at the pixel, center
    // varyings at the pixel when `varyings`, and `[[position]]`'s z or w read when `depth`.
    let compiled = |inputs: Vec<IoVariable>, builtins: Vec<B>, varyings: bool, depth: bool| {
        let mut fs = iface(Stage::Fragment, vec![], vec![]);
        fs.io = stage_io(inputs, vec![color(0, 0, f4)]);
        fs.io.builtins = builtins;
        fs.io.multisampled = true;
        fs.io.varyings_at_pixel = varyings;
        fs.io.position_depth = depth;
        artifact(fs, None)
    };
    let center = varying("c", f4, smooth(Sampling::Center));
    let centroid = varying("k", f4, smooth(Sampling::Centroid));
    let sample = varying("s", f4, smooth(Sampling::Sample));
    let flat = varying("f", f4, Some(Interpolation::Flat));
    let bary = B::BaryCoord { perspective: false };
    let pixel_reads = vec![B::FragCoord, B::PointCoord, B::SampleMaskIn, bary];
    // At 4 samples, what link does with each function on a device that has its pixel forms.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum At4 {
        Links,
        // Every pixel read has a form the device has, which a function compiled without
        // `multisampled` does not use.
        Recompile,
        // A center varying, which on a device whose `InterpolateAtOffset` reads off the center
        // has no pixel form.
        Center,
        // The pixel's coverage, which no device gives a per-sample invocation.
        Coverage,
    }
    use At4::{Center, Coverage, Links, Recompile};
    let cases = [
        // Pixel rate, no side effect: every pixel read is the pixel's in both APIs.
        (
            fragment(vec![center.clone(), centroid.clone()], pixel_reads, false),
            Links,
        ),
        // Side effects: the function runs as the device runs it, and its pixel reads stay the
        // pixel's, as without them.
        (fragment(vec![], vec![], true), Links),
        (
            fragment(vec![flat.clone()], vec![B::FrontFacing], true),
            Links,
        ),
        (fragment(vec![sample.clone()], vec![], true), Links),
        (fragment(vec![center.clone()], vec![], true), Links),
        (fragment(vec![], vec![B::FragCoord], true), Links),
        (fragment(vec![], vec![B::SampleMaskIn], true), Links),
        // Side effects with `SampleId`: once per covered sample in both.
        (
            fragment(
                vec![sample.clone(), flat.clone()],
                vec![B::FrontFacing, B::SampleId, B::SampleMaskOut],
                true,
            ),
            Links,
        ),
        // Sample rate beside a pixel read: a center varying needs its pixel form; the others read
        // where Vulkan evaluates them, which the compile layer notes.
        (
            fragment(vec![center.clone()], vec![B::SampleId], false),
            Center,
        ),
        (
            fragment(vec![centroid.clone()], vec![B::SampleId], false),
            Links,
        ),
        (
            fragment(vec![sample.clone(), center.clone()], vec![], false),
            Center,
        ),
        (
            fragment(vec![sample.clone(), centroid.clone()], vec![], false),
            Links,
        ),
        (
            fragment(vec![], vec![B::FragCoord, B::SampleId], false),
            Recompile,
        ),
        (
            fragment(vec![], vec![B::PointCoord, B::SampleId], false),
            Links,
        ),
        (
            fragment(vec![], vec![B::SampleId, B::SampleMaskIn], false),
            Coverage,
        ),
        (fragment(vec![], vec![B::SampleId, bary], false), Links),
        (
            fragment(vec![sample.clone()], vec![B::FragCoord], false),
            Recompile,
        ),
        // Sample rate without one.
        (
            fragment(vec![sample.clone(), flat], vec![B::SampleId], false),
            Links,
        ),
        (
            fragment(vec![sample.clone()], vec![B::SampleMaskOut], false),
            Links,
        ),
        // Compiled for the pipeline: the pixel forms link, and so do the reads without one.
        (
            compiled(vec![], vec![B::FragCoord, B::SampleId], false, false),
            Links,
        ),
        (
            compiled(vec![], vec![B::FragCoord, B::SampleId], false, true),
            Links,
        ),
        (
            compiled(
                vec![center.clone(), sample.clone()],
                vec![B::FragCoord],
                true,
                false,
            ),
            Links,
        ),
        (
            compiled(vec![center.clone()], vec![B::SampleId], false, false),
            Center,
        ),
        (
            compiled(vec![centroid.clone()], vec![B::SampleId], true, false),
            Links,
        ),
        (
            compiled(vec![], vec![B::PointCoord, B::SampleId], true, false),
            Links,
        ),
        (
            compiled(vec![sample], vec![B::SampleMaskIn], true, false),
            Coverage,
        ),
        // Side effects compiled for the pipeline, with the pixel forms and without them.
        (
            {
                let mut a = compiled(vec![center.clone()], vec![B::FragCoord], true, false);
                a.interface.writes_memory = true;
                a
            },
            Links,
        ),
        (
            {
                let mut a = compiled(vec![center.clone()], vec![B::FragCoord], false, false);
                a.interface.writes_memory = true;
                a
            },
            Links,
        ),
    ];
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let at = |samples: u32| {
        let mut r = r.clone();
        r.raster_sample_count = samples;
        LinkInputs::Render(Box::new(r))
    };
    let refused = Error::Unsupported(Unsupported::not_implemented(Feature::SampleRateShading));
    let coverage = Error::Unsupported(Unsupported::not_representable(
        Feature::PixelCoverageAtSampleRate,
    ));
    let recompile = Error::NeedsInput(RuntimeInput::Multisampled);
    for stem in ["moltenvk-m3", "lavapipe"] {
        let p = profile(stem).expect("profile");
        for (i, (fa, expect)) in cases.iter().enumerate() {
            let one =
                link(&[&va, fa], &at(1), &p).unwrap_or_else(|e| panic!("{stem} case {i}: {e}"));
            assert_eq!(
                one.graphics.expect("graphics").multisample_features(),
                BTreeSet::new(),
                "{stem} case {i}"
            );
            let four = link(&[&va, fa], &at(4), &p).map(|l| {
                // No multisample state of these needs `sampleRateShading`.
                assert_eq!(
                    l.graphics.expect("graphics").multisample_features(),
                    BTreeSet::new(),
                    "{stem} case {i}"
                );
            });
            let want = match expect {
                Links => Ok(()),
                Coverage => Err(coverage.clone()),
                Recompile => Err(recompile.clone()),
                // Compiled for the pipeline, the function would read them at the pixel.
                Center if !fa.interface.io.multisampled => Err(recompile.clone()),
                Center => Err(refused.clone()),
            };
            assert_eq!(four, want, "{stem} case {i} at 4 samples");
        }
    }
    // `runtime-floor` without `sampleRateShading`, which the runtime's floor requires.
    let p =
        crate::pipeline::testing::profile_without("runtime-floor", &[VkFeature::SampleRateShading])
            .expect("profile");
    assert!(!p.fields().fragment.sample_rate_shading);
    // The side effects need no sample shading, so the device links them at four samples.
    assert!(cases[1].0.interface.writes_memory);
    link(&[&va, &cases[1].0], &at(4), &p).expect("side effects at four samples");
    link(&[&va, &cases[1].0], &at(1), &p).expect("one sample");
    assert_eq!(cases[12].1, Recompile);
    assert_eq!(
        link(&[&va, &cases[12].0], &at(4), &p).unwrap_err(),
        Error::Unsupported(Unsupported::needs(
            Feature::SampleRateShading,
            Capability::Feature(VkFeature::SampleRateShading)
        ))
    );
    // The pixel's coverage at sample rate is no device's to gain: a device without
    // `sampleRateShading` refuses it as not representable too, not as the feature it lacks.
    let covering: Vec<_> = cases.iter().filter(|(_, at4)| *at4 == Coverage).collect();
    assert_eq!(covering.len(), 2);
    for (fa, _) in covering {
        assert_eq!(link(&[&va, fa], &at(4), &p).unwrap_err(), coverage);
    }
}

/// The graphics state states whether the fragment function reads `[[barycentric_coord]]`, from the
/// fragment stage's builtins: the perspective-correct weights do, the no-perspective ones do, and
/// both together; a function that reads neither (a flat varying alone, its position, or nothing)
/// does not, nor a pipeline without a fragment function.
#[test]
fn the_graphics_state_states_whether_the_fragment_function_reads_barycentric_coordinates() {
    use crate::pipeline::stage_io::StageBuiltin;
    let p = profile("lavapipe").expect("profile");
    let inputs = LinkInputs::Render(Box::default());
    let f4 = io_ty(IoNumeric::Float, 4);
    let stage = |stage: Stage, io: StageIo| {
        let mut i = iface(stage, vec![], vec![]);
        i.io = positioned(stage, io);
        artifact(i, None)
    };
    let reads = |va: &FunctionArtifact, fa: Option<&FunctionArtifact>| {
        let stages: Vec<&FunctionArtifact> = std::iter::once(va).chain(fa).collect();
        link(&stages, &inputs, &p)
            .unwrap()
            .graphics
            .expect("graphics")
            .reads_barycentric_coord
    };
    let va = stage(
        Stage::Vertex,
        stage_io(vec![], vec![varying("v", f4, None)]),
    );
    let with = |builtins: Vec<StageBuiltin>| StageIo {
        builtins,
        ..stage_io(vec![varying("v", f4, Some(Interpolation::Flat))], vec![])
    };
    let perspective = StageBuiltin::BaryCoord { perspective: true };
    let linear = StageBuiltin::BaryCoord { perspective: false };
    let cases = [
        ("perspective", vec![perspective], true),
        ("no perspective", vec![linear], true),
        ("both", vec![linear, perspective], true),
        ("a flat varying alone", vec![], false),
        ("its position", vec![StageBuiltin::FragCoord], false),
    ];
    for (name, builtins, want) in cases {
        let fa = stage(Stage::Fragment, with(builtins));
        assert_eq!(reads(&va, Some(&fa)), want, "{name}");
    }
    let none = stage(Stage::Fragment, StageIo::default());
    assert!(!reads(&va, Some(&none)), "no inputs");
    assert!(!reads(&va, None), "no fragment function");
}

/// The graphics state states whether the fragment function reads a flat input the provoking vertex
/// chooses, from the fragment stage's inputs: a flat varying does; a smooth one, one read flat
/// because the vertex function writes it alike at every vertex, and no input do not, nor a
/// pipeline without a fragment function.
#[test]
fn the_graphics_state_states_whether_the_fragment_function_reads_a_flat_input() {
    let p = profile("lavapipe").expect("profile");
    let inputs = LinkInputs::Render(Box::default());
    let f4 = io_ty(IoNumeric::Float, 4);
    let stage = |stage: Stage, io: StageIo| {
        let mut i = iface(stage, vec![], vec![]);
        i.io = positioned(stage, io);
        artifact(i, None)
    };
    let flat = |va: &FunctionArtifact, fa: Option<&FunctionArtifact>| {
        let stages: Vec<&FunctionArtifact> = std::iter::once(va).chain(fa).collect();
        link(&stages, &inputs, &p)
            .unwrap()
            .graphics
            .expect("graphics")
            .reads_flat_input
    };
    let vertex = |uniform: bool| {
        let mut io = stage_io(vec![], vec![varying("v", f4, None)]);
        if uniform {
            io.uniform_outputs = vec![io.outputs[0].key.clone()];
        }
        stage(Stage::Vertex, io)
    };
    let va = vertex(false);
    let smooth = |perspective| {
        Some(Interpolation::Smooth {
            sampling: Sampling::Center,
            perspective,
        })
    };
    let reads = |interpolation| stage_io(vec![varying("v", f4, interpolation)], vec![]);
    for (name, interpolation, want) in [
        ("flat", Some(Interpolation::Flat), true),
        ("perspective", smooth(true), false),
        ("no perspective", smooth(false), false),
    ] {
        let fa = stage(Stage::Fragment, reads(interpolation));
        assert_eq!(flat(&va, Some(&fa)), want, "{name}");
    }
    let mut alike = reads(Some(Interpolation::Flat));
    alike.uniform_inputs = vec![alike.inputs[0].key.clone()];
    let fa = stage(Stage::Fragment, alike);
    assert!(!flat(&vertex(true), Some(&fa)), "alike at every vertex");
    let none = stage(Stage::Fragment, StageIo::default());
    assert!(!flat(&va, Some(&none)), "no inputs");
    assert!(!flat(&va, None), "no fragment function");
}

/// The graphics state states whether the fragment function writes memory, from the fragment stage's
/// interface: a function that writes does, one that does not, or a pipeline without a fragment
/// function, does not; the vertex function's writes are its own fact.
#[test]
fn the_graphics_state_states_whether_the_fragment_function_writes_memory() {
    let p = profile("lavapipe").expect("profile");
    let inputs = LinkInputs::Render(Box::default());
    let writes = |vertex: bool, fragment: Option<bool>| {
        let mut vs = iface(Stage::Vertex, vec![], vec![]);
        vs.writes_memory = vertex;
        let va = artifact(vs, None);
        let fa = fragment.map(|writes| {
            let mut fs = iface(Stage::Fragment, vec![], vec![]);
            fs.writes_memory = writes;
            artifact(fs, None)
        });
        let stages: Vec<&FunctionArtifact> = std::iter::once(&va).chain(fa.as_ref()).collect();
        let graphics = link(&stages, &inputs, &p)
            .unwrap()
            .graphics
            .expect("graphics");
        (
            graphics.fragment_writes_memory,
            graphics.vertex_writes_memory,
        )
    };
    assert_eq!(
        writes(false, Some(true)),
        (true, false),
        "a fragment function that writes"
    );
    assert_eq!(
        writes(true, Some(false)),
        (false, true),
        "one that does not"
    );
    assert_eq!(writes(true, None), (false, true), "no fragment function");
}

/// The graphics state masks the color attachments the fragment function writes, from its stage's
/// outputs: each that a first (index 0) output names, whatever the order of the outputs. It
/// leaves out an attachment that only a dual-source second output names, and one the function
/// has no output for, though the pipeline has a format there. A pipeline without a fragment
/// function masks none.
#[test]
fn the_graphics_state_masks_the_colors_the_fragment_function_writes() {
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let p = profile("lavapipe").expect("profile");
    let f4 = io_ty(IoNumeric::Float, 4);
    let mut r = RenderLinkInputs::new();
    for slot in r.color_attachments.iter_mut().take(4) {
        *slot = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
    }
    let inputs = LinkInputs::Render(Box::new(r));
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let outputs = |fragment: Option<Vec<IoVariable>>| {
        let fa = fragment.map(|outputs| io_stage(Stage::Fragment, stage_io(vec![], outputs)));
        let stages: Vec<&FunctionArtifact> = std::iter::once(&va).chain(fa.as_ref()).collect();
        link(&stages, &inputs, &p)
            .unwrap()
            .graphics
            .expect("graphics")
            .color_outputs
    };
    assert_eq!(
        outputs(Some(vec![
            color(3, 0, f4),
            color(0, 0, f4),
            color(1, 1, f4)
        ])),
        0b1001,
        "first outputs at 3 and 0, a second output alone at 1"
    );
    assert_eq!(outputs(Some(vec![])), 0, "no output");
    assert_eq!(outputs(None), 0, "no fragment function");
}

/// An Apple M4 Pro makes pipelines for the packed 10-bit code streams. It checks the
/// numeric class and number of channels as it does for R16Float and RG16Float, with
/// blending on and off. No texture of either packed format is needed or drawn into.
#[test]
fn packed_ten_bit_attachments_link_render_pipelines() {
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    let p = profile("lavapipe").expect("profile");
    let va = artifact(iface(Stage::Vertex, vec![], vec![]), None);
    let mut fetch = iface(Stage::Fragment, vec![], vec![]);
    let field = PushField::FetchedColor {
        color: 0,
        texels: SampledType::Float,
    };
    fetch.push = crate::lower::push::place(Stage::Fragment, 0, MOST, &BTreeSet::from([field]));
    let read = artifact(fetch, None);
    for (pf, channels, format) in [
        (PixelFormat::R10UnormPACKED, 1, vk::Format::R16_SFLOAT),
        (PixelFormat::RG10UnormPACKED, 2, vk::Format::R16G16_SFLOAT),
    ] {
        for blend in [false, true] {
            let mut a = ColorAttachmentDescriptor::new(pf);
            a.blending_enabled = blend;
            let mut r = RenderLinkInputs::new();
            r.color_attachments[0] = Some(a);
            assert!(crate::pipeline::color_writes::input_attachments(
                &r.color_attachments,
                false,
                &p
            )
            .is_empty());
            let inputs = LinkInputs::Render(Box::new(r));
            // A framebuffer fetch would need a view of the actual packed texture.
            assert_eq!(
                link(&[&va, &read], &inputs, &p).map(|_| ()),
                Err(tied(
                    Unsupported::format_use(crate::error::FormatCause::VideoRead),
                    Attachment::Color(0)
                ))
            );
            for (class, count) in [
                (IoNumeric::Float, 4),
                (IoNumeric::Float, 1),
                (IoNumeric::Float, 2),
                (IoNumeric::Uint, 4),
            ] {
                let ty = io_ty(class, count);
                let fa = io_stage(Stage::Fragment, stage_io(vec![], vec![color(0, 0, ty)]));
                let result = link(&[&va, &fa], &inputs, &p).map(|l| {
                    let a = l.graphics.expect("graphics").color_attachments[0].expect("colour");
                    (a.format, a.blend.is_some())
                });
                let want = if class == IoNumeric::Float && count >= channels {
                    Ok((format, blend))
                } else {
                    Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                        index: 0,
                        metal: MetalAnswer::NilWithError,
                    }))
                };
                assert_eq!(result, want, "{pf:?} {class:?} {count} blending {blend}");
            }
            // An Apple M3 Max checks the output the same under a write mask of none, and makes the
            // pipeline of a function with no colour output (`probes/packed10_pipelines.m`).
            let mut a = ColorAttachmentDescriptor::new(pf);
            a.blending_enabled = blend;
            a.write_mask = crate::metal::ColorWriteMask::NONE;
            let mut r = RenderLinkInputs::new();
            r.color_attachments[0] = Some(a);
            let masked = LinkInputs::Render(Box::new(r));
            for (outputs, inputs, made) in [
                (vec![color(0, 0, io_ty(IoNumeric::Float, 4))], &masked, true),
                (vec![color(0, 0, io_ty(IoNumeric::Uint, 4))], &masked, false),
                (vec![], &masked, true),
                (vec![], &inputs, true),
            ] {
                let fa = io_stage(Stage::Fragment, stage_io(vec![], outputs));
                let got = link(&[&va, &fa], inputs, &p);
                assert_eq!(
                    got.is_ok(),
                    made,
                    "{pf:?} blending {blend}: {:?}",
                    got.err()
                );
            }
        }
    }
}

/// Refusal `u` tied to render pipeline attachment `attachment`, as link refuses that
/// attachment's state.
fn tied(u: Unsupported, attachment: Attachment) -> Error {
    Error::Unsupported(u.at(Location::render_pipeline().with_attachment(attachment)))
}

/// The blend constants are one state of all of a draw's attachments: an `ARGB8Unorm` attachment
/// that blends by the blend color's own channels has them rotated, and is refused beside one whose
/// blend reads them in Metal's order, but not beside one the draw writes nothing of.
#[test]
fn one_pipeline_reads_the_blend_color_in_one_order() {
    use super::super::graphics::blend_color_order;
    use crate::error::FormatCause;
    use crate::metal::state::blend_factors;
    use crate::metal::BlendFactor as F;
    use crate::pipeline::descriptor::ColorAttachmentDescriptor;
    use crate::pipeline::graphics::{BlendColorOrder, ColorAttachmentState};

    let p = profile("moltenvk-m3").expect("profile");
    let blended = |format, factor| {
        let mut a = ColorAttachmentDescriptor::new(format);
        a.blending_enabled = true;
        (a.source_rgb_blend_factor, a.source_alpha_blend_factor) = (factor, factor);
        a
    };
    let state = |a: &ColorAttachmentDescriptor, write_mask| ColorAttachmentState {
        format: vk::Format::R8G8B8A8_UNORM,
        write_mask,
        blend: blend_factors(a, &p).expect("a blend"),
    };
    let all = vk::ColorComponentFlags::known_bits();
    let none = vk::ColorComponentFlags::empty();
    let turned = blended(PixelFormat::ARGB8Unorm, F::BlendColor);
    let kept = blended(PixelFormat::ARGB8Unorm, F::BlendAlpha);
    let plain = blended(PixelFormat::RGBA8Unorm, F::BlendColor);
    let of = |beside: &ColorAttachmentDescriptor, mask| {
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(*beside);
        r.color_attachments[2] = Some(turned);
        let states = [Some(state(beside, mask)), None, Some(state(&turned, all))];
        blend_color_order(&r, &states, &p)
    };
    assert_eq!(of(&turned, all), Ok(BlendColorOrder::Rotated));
    for beside in [&kept, &plain] {
        assert_eq!(of(beside, none), Ok(BlendColorOrder::Rotated));
        let Err(Error::Unsupported(u)) = of(beside, all) else {
            panic!("{beside:?}");
        };
        assert_eq!(u.cause, Some(Cause::Format(FormatCause::RotatedBlend)));
        let at = u.location.as_ref().and_then(Location::attachment);
        assert_eq!(at, Some(Attachment::Color(2)));
    }
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(plain);
    let states = [Some(state(&plain, all))];
    assert_eq!(
        blend_color_order(&r, &states, &p),
        Ok(BlendColorOrder::Metal)
    );
}
