//! The modules that store into a stencil attachment the values a fragment function's `[[stencil]]`
//! output left in a color attachment (`RuntimeFact::StencilValues`), on a device without
//! `VK_EXT_shader_stencil_export` ([`own_stencil_draw`]): a draw for each bit, whose fragments keep
//! the samples whose value holds it. The stencil test does the rest: it replaces, under the bit's
//! write mask, with a reference the consumer sets.

use super::samples::{block_address, triangle, types, verified, OwnDrawModules};
use super::word as block_word;
use crate::device::DeviceProfile;
use crate::error::Error;
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, ResourceSlot,
    SampledType, Stage, StorageFormatClass,
};
use crate::spirv::builder::constructs::ArmEnd;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ir::{
    BinOp, ConvOp, Dim, ExecModel, ImageOperands, ImageType, ImageUsage, IoDir, MemAccess,
    StorageClass, Type, TypedModule,
};

/// The parameter block of [`own_stencil_draw`]'s draw: 4-byte aligned, of [`BYTES`](Self::BYTES)
/// bytes, each word a `u32`.
#[derive(Clone, Copy, Debug)]
pub struct StencilBlock;

impl StencilBlock {
    /// The element of set 1's sampled-image array that holds the values, an array of 2D images.
    pub const TEXTURE_AT: u32 = 0;
    /// The slice read, in the element's view.
    pub const LAYER_AT: u32 = 4;
    /// The bit of the value a sample is kept for, 0 to 7, or [`WRITTEN`](Self::WRITTEN), which
    /// keeps each sample a fragment wrote.
    pub const BIT_AT: u32 = 8;
    /// The block's bytes.
    pub const BYTES: u32 = 12;
    /// The bit past an output's 8, which a texel's second component gives: 1 where a fragment
    /// wrote, and 0 as the attachment is cleared.
    pub const WRITTEN: u32 = 8;
}

/// The modules of the draw that stores one bit of the values a color attachment holds
/// (`RuntimeFact::StencilValues`) into the stencil attachment of the same samples, `multisampled`
/// or not, for a device of `profile`: one triangle over the attachment, no output, its parameter
/// block a [`StencilBlock`]. A fragment, one a sample, is discarded where its sample's value does
/// not hold the block's bit.
///
/// Err: what the verifier finds the profile lacks.
pub fn own_stencil_draw(
    multisampled: bool,
    profile: &DeviceProfile,
) -> Result<OwnDrawModules, Error> {
    Ok(OwnDrawModules {
        vertex: verified(triangle()?, profile)?,
        fragment: verified(fragment(multisampled)?, profile)?,
    })
}

fn fragment(multisampled: bool) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let place = mb.ty(Type::Vector {
        elem: t.i32_,
        len: 3,
    })?;
    let void = mb.ty(Type::Void)?;
    let image = mb.ty(Type::Image(ImageType {
        sampled_type: t.f32_,
        dim: Dim::D2,
        depth: false,
        arrayed: true,
        multisampled,
        usage: ImageUsage::Sampled,
        format: crate::spv::ImageFormat::Unknown,
    }))?;
    let images = mb.ty(Type::RuntimeArray {
        elem: image,
        stride: None,
    })?;
    let class = ImageHandleClass {
        dim: ImageDim::D2,
        arrayed: true,
        multisampled,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access: ImageAccess::Sampled,
        format: StorageFormatClass::NotStorage,
    };
    let heap = mb.resource(
        ResourceSlot {
            stage: Stage::Fragment,
            kind: ResourceKind::Heap(HandleClass::Image(class)),
            index: 0,
        },
        StorageClass::UniformConstant,
        images,
    )?;
    let field = mb.push_member(PushField::ArgumentTableAddress, t.u64_, 0)?;
    let push = mb.push_global()?;
    let frag_coord = mb.builtin(crate::spv::BuiltIn::FragCoord, IoDir::Input, vec4)?;
    let sample = match multisampled {
        true => Some(mb.builtin(crate::spv::BuiltIn::SampleId, IoDir::Input, t.i32_)?),
        false => None,
    };
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let at = fb.module().global_value(frag_coord)?;
    let at = fb.load(at, MemAccess::default())?;
    let mut lanes = Vec::with_capacity(3);
    for lane in 0..2 {
        let pixel = fb.composite_extract(at, &[lane])?;
        lanes.push(fb.convert(ConvOp::ConvertFToS, pixel, t.i32_)?);
    }
    let layer = block_word(&mut fb, block, StencilBlock::LAYER_AT)?;
    lanes.push(fb.convert(ConvOp::Bitcast, layer, t.i32_)?);
    let at = fb.composite_construct(place, &lanes)?;
    let ops = match sample {
        Some(sample) => {
            let sample = fb.module().global_value(sample)?;
            ImageOperands {
                sample: Some(fb.load(sample, MemAccess::default())?),
                ..ImageOperands::default()
            }
        }
        None => ImageOperands {
            lod: Some(fb.scalar_value(t.i32_, 0)?),
            ..ImageOperands::default()
        },
    };
    let element = block_word(&mut fb, block, StencilBlock::TEXTURE_AT)?;
    let heap = fb.module().global_value(heap)?;
    let element = fb.access_chain(heap, &[element])?;
    let image = fb.load(element, MemAccess::default())?;
    let texel = fb.fetch(image, at, &ops)?;
    // The components' codes: the output's 8 bits, and 0 or 255, whose lowest bit is past them.
    let (most, half) = (fb.f32_value(255.0)?, fb.f32_value(0.5)?);
    let mut codes = [fb.u32_value(0)?; 2];
    for (lane, code) in (0..).zip(&mut codes) {
        let part = fb.composite_extract(texel, &[lane])?;
        let part = fb.binary(BinOp::FMul, part, most)?;
        let part = fb.binary(BinOp::FAdd, part, half)?;
        *code = fb.convert(ConvOp::ConvertFToU, part, t.u32_)?;
    }
    let past = fb.u32_value(StencilBlock::WRITTEN)?;
    let past = fb.binary(BinOp::ShiftLeftLogical, codes[1], past)?;
    let value = fb.binary(BinOp::BitwiseOr, codes[0], past)?;
    let bit = block_word(&mut fb, block, StencilBlock::BIT_AT)?;
    let shifted = fb.binary(BinOp::ShiftRightLogical, value, bit)?;
    let one = fb.u32_value(1)?;
    let zero = fb.u32_value(0)?;
    let held = fb.binary(BinOp::BitwiseAnd, shifted, one)?;
    let clear = fb.binary(BinOp::IEqual, held, zero)?;
    let arm = Box::new(|fb: &mut FunctionBuilder<'_>, _: &mut ()| {
        fb.demote()?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), clear, arm, None)?;
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::Fragment, f, Vec::new())?;
    mb.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both draws verify for every committed profile, and their modules are valid.
    #[test]
    fn the_draw_of_a_stencil_bit_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        assert!(!profiles.is_empty(), "no committed profile");
        for (stem, profile) in &profiles {
            for multisampled in [false, true] {
                if let Err(e) = own_stencil_draw(multisampled, profile) {
                    panic!("{stem}, {multisampled}: {e}");
                }
                let module = fragment(multisampled).expect("the fragment module");
                if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                    panic!("{stem}, {multisampled}: {e}");
                }
            }
        }
    }
}
