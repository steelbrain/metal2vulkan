//! Fixed-function state mapping: blend, color write masks, depth/stencil, primitive topology,
//! index types, and the render encoder's raster state. A render pipeline's
//! [`GraphicsState`](crate::pipeline::GraphicsState) holds the results as plain `vk::` values;
//! Metal's depth/stencil state is a separate encoder object and maps here to [`DepthStencilState`].
//!
//! The render encoder's triangle fill mode and depth clip mode are not inputs of a render
//! pipeline: Metal sets them per encoder, so the consumer owns them and maps them here, each with
//! the device feature it needs ([`polygon_mode`], [`depth_clamp_enable`]). Both are static Vulkan
//! pipeline state (pipeline variants). The depth bias factors are dynamic state on every render
//! pipeline (`GraphicsState::dynamic_states`) and take Metal's three values as they are.

use crate::device::requirements::VkFeature;
use crate::device::DeviceProfile;
use crate::error::{Capability, DescriptorError, Error, Feature, Unsupported};
use crate::metal::sampler::compare_op;
use crate::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, CompareFunction, DepthClipMode, IndexType,
    PixelFormat, PrimitiveType, StencilOperation, TriangleFillMode,
};
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::graphics::BlendState;
use crate::vk;

fn placeholder(ty: &'static str, value: u32) -> Error {
    Error::InvalidDescriptor(DescriptorError::PlaceholderEnumValue { ty, value })
}

/// `MTLBlendFactor` → `VkBlendFactor`. The `Source1*` factors read the second fragment output
/// and need `dualSrcBlend`; `Unspecialized` is a placeholder, not a factor.
pub fn blend_factor(f: BlendFactor, profile: &DeviceProfile) -> Result<vk::BlendFactor, Error> {
    use vk::BlendFactor as V;
    use BlendFactor as M;
    let dual = |v: V| {
        if profile.fields().fragment.dual_src_blend {
            Ok(v)
        } else {
            Err(Error::from(Unsupported::needs(
                Feature::DualSourceBlending,
                Capability::Feature(VkFeature::DualSrcBlend),
            )))
        }
    };
    Ok(match f {
        M::Zero => V::ZERO,
        M::One => V::ONE,
        M::SourceColor => V::SRC_COLOR,
        M::OneMinusSourceColor => V::ONE_MINUS_SRC_COLOR,
        M::SourceAlpha => V::SRC_ALPHA,
        M::OneMinusSourceAlpha => V::ONE_MINUS_SRC_ALPHA,
        M::DestinationColor => V::DST_COLOR,
        M::OneMinusDestinationColor => V::ONE_MINUS_DST_COLOR,
        M::DestinationAlpha => V::DST_ALPHA,
        M::OneMinusDestinationAlpha => V::ONE_MINUS_DST_ALPHA,
        M::SourceAlphaSaturated => V::SRC_ALPHA_SATURATE,
        M::BlendColor => V::CONSTANT_COLOR,
        M::OneMinusBlendColor => V::ONE_MINUS_CONSTANT_COLOR,
        M::BlendAlpha => V::CONSTANT_ALPHA,
        M::OneMinusBlendAlpha => V::ONE_MINUS_CONSTANT_ALPHA,
        M::Source1Color => dual(V::SRC1_COLOR)?,
        M::OneMinusSource1Color => dual(V::ONE_MINUS_SRC1_COLOR)?,
        M::Source1Alpha => dual(V::SRC1_ALPHA)?,
        M::OneMinusSource1Alpha => dual(V::ONE_MINUS_SRC1_ALPHA)?,
        M::Unspecialized => return Err(placeholder(BlendFactor::METAL_NAME, f.as_raw())),
    })
}

/// What factor `f` is in Metal's alpha equation, by the factor that reads alphas alone: a color's
/// factor is that color's alpha there, and the saturated source alpha is one.
pub(crate) fn alpha_factor(f: BlendFactor) -> BlendFactor {
    use BlendFactor as F;
    match f {
        F::SourceAlphaSaturated => F::One,
        F::SourceColor => F::SourceAlpha,
        F::OneMinusSourceColor => F::OneMinusSourceAlpha,
        F::DestinationColor => F::DestinationAlpha,
        F::OneMinusDestinationColor => F::OneMinusDestinationAlpha,
        F::BlendColor => F::BlendAlpha,
        F::OneMinusBlendColor => F::OneMinusBlendAlpha,
        F::Source1Color => F::Source1Alpha,
        F::OneMinusSource1Color => F::OneMinusSource1Alpha,
        alone => alone,
    }
}

/// Whether factor `f` reads the fragment function's second output.
pub(crate) fn reads_second_output(f: BlendFactor) -> bool {
    use BlendFactor as F;
    matches!(
        f,
        F::Source1Color | F::OneMinusSource1Color | F::Source1Alpha | F::OneMinusSource1Alpha
    )
}

/// `MTLBlendOperation` → `VkBlendOp`.
pub fn blend_op(op: BlendOperation) -> Result<vk::BlendOp, Error> {
    Ok(match op {
        BlendOperation::Add => vk::BlendOp::ADD,
        BlendOperation::Subtract => vk::BlendOp::SUBTRACT,
        BlendOperation::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOperation::Min => vk::BlendOp::MIN,
        BlendOperation::Max => vk::BlendOp::MAX,
        BlendOperation::Unspecialized => {
            return Err(placeholder(BlendOperation::METAL_NAME, op.as_raw()))
        }
    })
}

/// `MTLColorWriteMask` → `VkColorComponentFlags`. Metal numbers the channels from alpha
/// (`Alpha = 1`, `Red = 8`), Vulkan from red (`R = 1`, `A = 8`).
///
/// `MTLColorWriteMaskUnspecialized` (`0x10`) is MTL4's placeholder for a mask a render command
/// specializes later, but a **classic** `MTLRenderPipelineDescriptor` takes it and draws: measured
/// on an Apple M3 Max, macOS 27.0.1, a pipeline whose `writeMask` is `0x10` stores **every**
/// channel of its fragment, and so does one whose mask is `0x18` or `0x1f`, so the bit dominates
/// the four channel bits rather than being ignored (ignoring it would leave `0x10` as a mask of no
/// channel, which stores nothing). Metal's setter keeps five bits: `0x20` reads back as `0x0`,
/// `0x30` as `0x10` and `0xffffffff` as `0x1f`. So the bit is every channel here, which is what
/// `cases/color_write_masks.rs` of the conformance suite compares against Metal, in its
/// `write-mask-unspecialized` and `write-mask-unspecialized-and-red` cases. The other two
/// placeholders are a slot's whole value rather than one bit of a field, and
/// [`ColorAttachmentDescriptor::specialized`](crate::pipeline::ColorAttachmentDescriptor::specialized)
/// is where their own measurement and resolution live.
pub fn color_write_mask(mask: ColorWriteMask) -> Result<vk::ColorComponentFlags, Error> {
    if mask.contains(ColorWriteMask::UNSPECIALIZED) {
        return Ok(vk::ColorComponentFlags::R
            | vk::ColorComponentFlags::G
            | vk::ColorComponentFlags::B
            | vk::ColorComponentFlags::A);
    }
    let mut out = vk::ColorComponentFlags::empty();
    for (m, v) in [
        (ColorWriteMask::RED, vk::ColorComponentFlags::R),
        (ColorWriteMask::GREEN, vk::ColorComponentFlags::G),
        (ColorWriteMask::BLUE, vk::ColorComponentFlags::B),
        (ColorWriteMask::ALPHA, vk::ColorComponentFlags::A),
    ] {
        if mask.contains(m) {
            out |= v;
        }
    }
    Ok(out)
}

/// The Vulkan blend state of a Metal color attachment: `None` when blending is disabled (the
/// factors and operations are then ignored, placeholders included).
///
/// Where blending is on, Metal 4's specialization placeholders are resolved to their slot's own
/// default first ([`ColorAttachmentDescriptor::specialized`]), as plain Metal blends them. Link
/// refuses a constant-alpha factor the portability subset withholds
/// ([`check_constant_alpha`]) only of an attachment the draw can write.
///
/// An `A8Unorm` attachment has no color channel, so its color equation blends nothing: it takes
/// the alpha operation there too, which a driver that blends the format's one channel by the
/// color operation (lavapipe, Mesa 26.2: with the alpha factors) then applies as Metal does.
pub(crate) fn blend_factors(
    attachment: &ColorAttachmentDescriptor,
    profile: &DeviceProfile,
) -> Result<Option<BlendState>, Error> {
    if !attachment.blending_enabled {
        return Ok(None);
    }
    // Metal 4's two blend placeholders resolve to their slot's own default here, which is what a
    // classic `MTLRenderPipelineDescriptor` blends with: the measurement is on
    // `ColorAttachmentDescriptor::specialized`, and
    // `cases::blend_sweeps`' `blend-sweep-placeholders` of the conformance suite is what holds it
    // against Metal. The factor and operation conversions below still refuse a placeholder, since
    // neither is a factor or an operation and a caller that hands one straight to them is asking
    // what it is rather than what a slot does with it.
    let attachment = &attachment.specialized();
    let color_op = match attachment.pixel_format {
        PixelFormat::A8Unorm => attachment.alpha_blend_operation,
        _ => attachment.rgb_blend_operation,
    };
    Ok(Some(BlendState {
        src_color: blend_factor(attachment.source_rgb_blend_factor, profile)?,
        dst_color: blend_factor(attachment.destination_rgb_blend_factor, profile)?,
        color_op: blend_op(color_op)?,
        src_alpha: blend_factor(attachment.source_alpha_blend_factor, profile)?,
        dst_alpha: blend_factor(attachment.destination_alpha_blend_factor, profile)?,
        alpha_op: blend_op(attachment.alpha_blend_operation)?,
    }))
}

/// Whether `profile` withholds a constant-alpha RGB factor `state` uses: a portability-subset
/// device without `constantAlphaColorBlendFactors`
/// (`VUID-VkPipelineColorBlendAttachmentState-constantAlphaColorBlendFactors-04454`, `-04455`).
pub(crate) fn constant_alpha_withheld(state: &BlendState, profile: &DeviceProfile) -> bool {
    state.constant_alpha_color()
        && profile
            .fields()
            .enabled
            .portability_withholds(VkFeature::ConstantAlphaColorBlendFactors)
}

/// `Unsupported{ConstantAlphaBlendFactor, Feature(ConstantAlphaColorBlendFactors)}` where
/// [`constant_alpha_withheld`].
pub(crate) fn check_constant_alpha(
    state: &BlendState,
    profile: &DeviceProfile,
) -> Result<(), Error> {
    if constant_alpha_withheld(state, profile) {
        return Err(Unsupported::needs(
            Feature::ConstantAlphaBlendFactor,
            Capability::Feature(VkFeature::ConstantAlphaColorBlendFactors),
        )
        .into());
    }
    Ok(())
}

/// `MTLStencilOperation` → `VkStencilOp` (the same eight operations in the same order).
pub fn stencil_op(op: StencilOperation) -> vk::StencilOp {
    use vk::StencilOp as V;
    use StencilOperation as M;
    match op {
        M::Keep => V::KEEP,
        M::Zero => V::ZERO,
        M::Replace => V::REPLACE,
        M::IncrementClamp => V::INCREMENT_AND_CLAMP,
        M::DecrementClamp => V::DECREMENT_AND_CLAMP,
        M::Invert => V::INVERT,
        M::IncrementWrap => V::INCREMENT_AND_WRAP,
        M::DecrementWrap => V::DECREMENT_AND_WRAP,
    }
}

/// `MTLStencilDescriptor`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StencilDescriptor {
    pub stencil_compare_function: CompareFunction,
    pub stencil_failure_operation: StencilOperation,
    pub depth_failure_operation: StencilOperation,
    pub depth_stencil_pass_operation: StencilOperation,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl Default for StencilDescriptor {
    /// Metal's defaults: `Always`, `Keep` everywhere, all mask bits set.
    fn default() -> StencilDescriptor {
        StencilDescriptor {
            stencil_compare_function: CompareFunction::Always,
            stencil_failure_operation: StencilOperation::Keep,
            depth_failure_operation: StencilOperation::Keep,
            depth_stencil_pass_operation: StencilOperation::Keep,
            read_mask: u32::MAX,
            write_mask: u32::MAX,
        }
    }
}

impl StencilDescriptor {
    /// Whether the stencil test on this face can neither fail nor change the stencil buffer.
    fn is_noop(&self) -> bool {
        self.stencil_compare_function == CompareFunction::Always
            && self.depth_failure_operation == StencilOperation::Keep
            && self.depth_stencil_pass_operation == StencilOperation::Keep
    }
}

/// `MTLDepthStencilDescriptor`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthStencilDescriptor {
    pub depth_compare_function: CompareFunction,
    pub depth_write_enabled: bool,
    pub front_face_stencil: StencilDescriptor,
    pub back_face_stencil: StencilDescriptor,
}

impl Default for DepthStencilDescriptor {
    /// Metal's defaults: depth `Always` without writes, default stencil on both faces.
    fn default() -> DepthStencilDescriptor {
        DepthStencilDescriptor {
            depth_compare_function: CompareFunction::Always,
            depth_write_enabled: false,
            front_face_stencil: StencilDescriptor::default(),
            back_face_stencil: StencilDescriptor::default(),
        }
    }
}

/// `VkStencilOpState` without `reference` (Metal sets it per encoder: dynamic state).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StencilOpState {
    pub fail_op: vk::StencilOp,
    pub pass_op: vk::StencilOp,
    pub depth_fail_op: vk::StencilOp,
    pub compare_op: vk::CompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
}

/// The depth/stencil part of `VkPipelineDepthStencilStateCreateInfo` (no depth bounds; Metal
/// has none).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthStencilState {
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub stencil_test_enable: bool,
    pub front: StencilOpState,
    pub back: StencilOpState,
}

/// The Vulkan depth/stencil state of a Metal depth/stencil descriptor.
///
/// Vulkan's depth test also gates depth writes, so the test is enabled whenever Metal compares or
/// writes (an `Always` test is the identity). The stencil test is enabled unless both faces are
/// no-ops (`Always`, and `Keep` on pass and depth failure), which is exact.
pub fn depth_stencil_state(desc: &DepthStencilDescriptor) -> DepthStencilState {
    let face = |s: &StencilDescriptor| StencilOpState {
        fail_op: stencil_op(s.stencil_failure_operation),
        pass_op: stencil_op(s.depth_stencil_pass_operation),
        depth_fail_op: stencil_op(s.depth_failure_operation),
        compare_op: compare_op(s.stencil_compare_function),
        compare_mask: s.read_mask,
        write_mask: s.write_mask,
    };
    DepthStencilState {
        depth_test_enable: desc.depth_compare_function != CompareFunction::Always
            || desc.depth_write_enabled,
        depth_write_enable: desc.depth_write_enabled,
        depth_compare_op: compare_op(desc.depth_compare_function),
        stencil_test_enable: !(desc.front_face_stencil.is_noop()
            && desc.back_face_stencil.is_noop()),
        front: face(&desc.front_face_stencil),
        back: face(&desc.back_face_stencil),
    }
}

/// The Vulkan input assembly of a Metal primitive type: the topology and whether primitive
/// restart is enabled. Metal always restarts strips at the all-ones index; Vulkan 1.2 allows
/// restart only for strip topologies, and restart is inert for non-indexed draws.
pub fn input_assembly(ty: PrimitiveType) -> (vk::PrimitiveTopology, bool) {
    use vk::PrimitiveTopology as T;
    match ty {
        PrimitiveType::Point => (T::POINT_LIST, false),
        PrimitiveType::Line => (T::LINE_LIST, false),
        PrimitiveType::LineStrip => (T::LINE_STRIP, true),
        PrimitiveType::Triangle => (T::TRIANGLE_LIST, false),
        PrimitiveType::TriangleStrip => (T::TRIANGLE_STRIP, true),
    }
}

/// `MTLIndexType` → `VkIndexType`.
pub fn index_type(ty: IndexType) -> vk::IndexType {
    match ty {
        IndexType::UInt16 => vk::IndexType::UINT16,
        IndexType::UInt32 => vk::IndexType::UINT32,
    }
}

/// `Ok` when the consumer enabled `feature`, else a refusal of `what` naming it.
fn require(profile: &DeviceProfile, feature: VkFeature, what: Feature) -> Result<(), Error> {
    if profile.fields().enabled.features.contains(&feature) {
        Ok(())
    } else {
        Err(Unsupported::needs(what, Capability::Feature(feature)).into())
    }
}

/// The render encoder's `MTLTriangleFillMode` (`setTriangleFillMode:`) → the pipeline's
/// `VkPipelineRasterizationStateCreateInfo::polygonMode`. Both APIs apply the mode to triangles
/// only. `Lines` rasterizes each triangle's edges as lines (`LINE`, with `lineWidth` 1) and needs
/// `fillModeNonSolid` (`VUID-VkPipelineRasterizationStateCreateInfo-polygonMode-01507`).
/// `Points`, the raw value 2 that no SDK header declares, rasterizes each triangle's vertices as
/// points (`POINT`), as Metal draws them on an Apple M3 Max and an Intel UHD Graphics 630 (the
/// M3 Max culls the triangle first, as Vulkan does): it needs `fillModeNonSolid`, and on a
/// portability-subset device `pointPolygons`
/// (`VUID-VkPipelineRasterizationStateCreateInfo-pointPolygons-04458`). The M3 Max draws each
/// point one pixel wide whatever `[[point_size]]` the vertex function writes; Vulkan sizes it by
/// the `PointSize` the last pre-rasterization stage writes where the device's
/// `polygonModePointSize` is set, so a pipeline of triangles specializes that size to 1
/// (`SpecKey::PolygonPoints`).
pub fn polygon_mode(
    mode: TriangleFillMode,
    profile: &DeviceProfile,
) -> Result<vk::PolygonMode, Error> {
    Ok(match mode {
        TriangleFillMode::Fill => vk::PolygonMode::FILL,
        TriangleFillMode::Lines => {
            require(
                profile,
                VkFeature::FillModeNonSolid,
                Feature::TriangleFillLines,
            )?;
            vk::PolygonMode::LINE
        }
        TriangleFillMode::Points => {
            require(
                profile,
                VkFeature::FillModeNonSolid,
                Feature::TriangleFillPoints,
            )?;
            let polygons = VkFeature::PointPolygons;
            if profile.fields().enabled.portability_withholds(polygons) {
                return Err(Unsupported::needs(
                    Feature::TriangleFillPoints,
                    Capability::Feature(polygons),
                )
                .into());
            }
            vk::PolygonMode::POINT
        }
    })
}

/// The render encoder's `MTLDepthClipMode` (`setDepthClipMode:`) → the pipeline's
/// `VkPipelineRasterizationStateCreateInfo::depthClampEnable`. `Clip` discards what lies beyond
/// the near or far plane, as Vulkan's clipping does; `Clamp` keeps it and clamps its depth to the
/// viewport's depth range, as Vulkan's depth clamp does, and needs `depthClamp`
/// (`VUID-VkPipelineRasterizationStateCreateInfo-depthClampEnable-00782`).
pub fn depth_clamp_enable(mode: DepthClipMode, profile: &DeviceProfile) -> Result<bool, Error> {
    Ok(match mode {
        DepthClipMode::Clip => false,
        DepthClipMode::Clamp => {
            require(profile, VkFeature::DepthClamp, Feature::DepthClipClamp)?;
            true
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::metal::format::tests::committed_descriptions;

    fn device(dual: bool) -> Device {
        let (_, mut desc) = committed_descriptions()
            .into_iter()
            .find(|(s, _)| s == "runtime-floor")
            .unwrap();
        if dual {
            desc.features.insert(VkFeature::DualSrcBlend);
        } else {
            desc.features.remove(&VkFeature::DualSrcBlend);
        }
        Device::from_queries(desc).unwrap()
    }

    /// Every concrete factor maps, the names agree, and only `Source1*` needs `dualSrcBlend`.
    #[test]
    fn blend_factors_and_operations() {
        let (with, without) = (device(true), device(false));
        for &f in BlendFactor::ALL {
            let name = f.name();
            if f == BlendFactor::Unspecialized {
                assert!(blend_factor(f, with.profile()).is_err());
                continue;
            }
            let v = blend_factor(f, with.profile()).unwrap();
            assert_eq!(
                name.contains("Source1"),
                blend_factor(f, without.profile()).is_err(),
                "{name}"
            );
            let vn = v.name().unwrap();
            assert_eq!(
                name.contains("OneMinus"),
                vn.contains("ONE_MINUS"),
                "{name} -> {vn}"
            );
        }
        for &op in BlendOperation::ALL {
            match blend_op(op) {
                Ok(v) => assert_eq!(v.as_raw() as u32, op.as_raw()),
                Err(_) => assert_eq!(op, BlendOperation::Unspecialized),
            }
        }
        let mut att = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        assert_eq!(blend_factors(&att, without.profile()), Ok(None));
        att.blending_enabled = true;
        att.source_rgb_blend_factor = BlendFactor::SourceAlpha;
        att.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
        let b = blend_factors(&att, without.profile()).unwrap().unwrap();
        assert_eq!(
            (b.src_color, b.dst_color, b.color_op),
            (
                vk::BlendFactor::SRC_ALPHA,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                vk::BlendOp::ADD
            )
        );
        // An `A8Unorm` attachment, which has no color channel, takes its alpha operation in
        // both equations.
        att.pixel_format = PixelFormat::A8Unorm;
        att.alpha_blend_operation = BlendOperation::ReverseSubtract;
        let b = blend_factors(&att, without.profile()).unwrap().unwrap();
        assert_eq!(
            (b.color_op, b.alpha_op),
            (vk::BlendOp::REVERSE_SUBTRACT, vk::BlendOp::REVERSE_SUBTRACT)
        );
    }

    #[test]
    fn write_masks_reverse_channel_order() {
        assert_eq!(
            color_write_mask(ColorWriteMask::ALL),
            Ok(vk::ColorComponentFlags::R
                | vk::ColorComponentFlags::G
                | vk::ColorComponentFlags::B
                | vk::ColorComponentFlags::A)
        );
        assert_eq!(
            color_write_mask(ColorWriteMask::RED | ColorWriteMask::ALPHA),
            Ok(vk::ColorComponentFlags::R | vk::ColorComponentFlags::A)
        );
        assert_eq!(
            color_write_mask(ColorWriteMask::NONE),
            Ok(vk::ColorComponentFlags::empty())
        );
        // Metal draws every channel under the placeholder bit, measured, and the bit dominates the
        // channel bits rather than being masked out of them: `0x10` alone and `0x10 | RED` are both
        // every channel, where dropping the bit would make the first a mask of none.
        let all = vk::ColorComponentFlags::R
            | vk::ColorComponentFlags::G
            | vk::ColorComponentFlags::B
            | vk::ColorComponentFlags::A;
        assert_eq!(color_write_mask(ColorWriteMask::UNSPECIALIZED), Ok(all));
        assert_eq!(
            color_write_mask(ColorWriteMask::UNSPECIALIZED | ColorWriteMask::RED),
            Ok(all)
        );
        assert_eq!(
            color_write_mask(ColorWriteMask::ALL.union(ColorWriteMask::UNSPECIALIZED)),
            Ok(all)
        );
    }

    #[test]
    fn depth_stencil_defaults_are_inert_and_writes_enable_the_test() {
        let s = depth_stencil_state(&DepthStencilDescriptor::default());
        assert!(!s.depth_test_enable && !s.depth_write_enable && !s.stencil_test_enable);
        let mut d = DepthStencilDescriptor {
            depth_write_enabled: true,
            ..DepthStencilDescriptor::default()
        };
        let s = depth_stencil_state(&d);
        assert!(s.depth_test_enable && s.depth_write_enable);
        assert_eq!(s.depth_compare_op, vk::CompareOp::ALWAYS);
        d.back_face_stencil.depth_stencil_pass_operation = StencilOperation::IncrementWrap;
        d.back_face_stencil.read_mask = 0x0f;
        let s = depth_stencil_state(&d);
        assert!(s.stencil_test_enable);
        assert_eq!(s.back.pass_op, vk::StencilOp::INCREMENT_AND_WRAP);
        assert_eq!(s.back.compare_mask, 0x0f);
        assert_eq!(s.front.pass_op, vk::StencilOp::KEEP);
        for &op in StencilOperation::ALL {
            assert_eq!(stencil_op(op).as_raw() as u32, op.as_raw());
        }
    }

    fn committed(name: &str) -> Device {
        committed_without(name, &[])
    }

    /// Committed profile `name`'s device with `withheld` removed from its description.
    fn committed_without(name: &str, withheld: &[VkFeature]) -> Device {
        let (_, mut desc) = committed_descriptions()
            .into_iter()
            .find(|(s, _)| s == name)
            .unwrap();
        for f in withheld {
            assert!(desc.features.remove(f), "{name} has {f:?}");
        }
        Device::from_queries(desc).unwrap()
    }

    /// The encoder's fill mode, depth clip mode, and depth bias clamp map where the device has
    /// their features and are refused, naming the feature, where it does not. The floor states
    /// `depthBiasClamp` and `depthClamp`, so their refusals are on `runtime-floor` without them
    /// (below the floor).
    #[test]
    fn encoder_raster_state_needs_its_features() {
        let (floor, lavapipe) = (committed("runtime-floor"), committed("lavapipe"));
        let needs =
            |what, feature| Error::from(Unsupported::needs(what, Capability::Feature(feature)));
        assert_eq!(
            polygon_mode(TriangleFillMode::Fill, floor.profile()),
            Ok(vk::PolygonMode::FILL)
        );
        assert_eq!(
            polygon_mode(TriangleFillMode::Lines, floor.profile()),
            Err(needs(
                Feature::TriangleFillLines,
                VkFeature::FillModeNonSolid
            ))
        );
        assert_eq!(
            polygon_mode(TriangleFillMode::Lines, lavapipe.profile()),
            Ok(vk::PolygonMode::LINE)
        );
        // Points need `fillModeNonSolid` too, and on MoltenVK, whose portability subset withholds
        // `pointPolygons`, that member: lavapipe lists no portability subset.
        assert_eq!(
            polygon_mode(TriangleFillMode::Points, floor.profile()),
            Err(needs(
                Feature::TriangleFillPoints,
                VkFeature::FillModeNonSolid
            ))
        );
        assert_eq!(
            polygon_mode(TriangleFillMode::Points, lavapipe.profile()),
            Ok(vk::PolygonMode::POINT)
        );
        let moltenvk = committed("moltenvk-m3");
        assert_eq!(
            polygon_mode(TriangleFillMode::Lines, moltenvk.profile()),
            Ok(vk::PolygonMode::LINE)
        );
        assert_eq!(
            polygon_mode(TriangleFillMode::Points, moltenvk.profile()),
            Err(needs(Feature::TriangleFillPoints, VkFeature::PointPolygons))
        );
        assert_eq!(
            depth_clamp_enable(DepthClipMode::Clip, floor.profile()),
            Ok(false)
        );
        assert_eq!(
            depth_clamp_enable(DepthClipMode::Clamp, floor.profile()),
            Ok(true)
        );
        let unclamped = committed_without("runtime-floor", &[VkFeature::DepthClamp]);
        assert_eq!(
            depth_clamp_enable(DepthClipMode::Clamp, unclamped.profile()),
            Err(needs(Feature::DepthClipClamp, VkFeature::DepthClamp))
        );
        assert_eq!(
            depth_clamp_enable(DepthClipMode::Clamp, lavapipe.profile()),
            Ok(true)
        );
    }

    #[test]
    fn topologies_restart_only_strips() {
        for &ty in PrimitiveType::ALL {
            let (topology, restart) = input_assembly(ty);
            assert_eq!(restart, topology.name().unwrap().ends_with("_STRIP"));
        }
        assert_eq!(index_type(IndexType::UInt32), vk::IndexType::UINT32);
    }
}
