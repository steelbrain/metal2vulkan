//! The modules that make one level of a texture from the level above it by a draw
//! ([`own_level_draw`]): Metal's `generateMipmapsForTexture:` of a view whose format is not its
//! image's, where Vulkan's blit would filter the image's own format. The draw reads through the
//! view and writes through an attachment view of the same format, so an sRGB view's levels are the
//! means of its linear values.
//!
//! The fragment at pixel `p` of a level `d` texels long, made from one `s` long, takes the value
//! at `u = (p + 1/2) * s / d - 1/2` between the texels `floor(u)` and `floor(u) + 1`, each held to
//! the level, along each axis: the linear filter of a `vkCmdBlitImage` of the whole level, which
//! for an even `s` is the mean of the 2 x 2 texels under the pixel. It weighs the texels itself,
//! by fetches, and so asks no sampler and no linear filtering of the format.

use super::samples::{block_address, f32_value, triangle, types, verified, OwnDrawModules};
use super::word;
use crate::device::DeviceProfile;
use crate::error::Error;
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, ResourceSlot,
    SampledType, Stage, StorageFormatClass,
};
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{
    BinOp, ConvOp, Dim, ExecModel, GlslOp, ImageOperands, ImageType, ImageUsage, IoDir, MemAccess,
    StorageClass, Type, TypedModule,
};

/// The parameter block of [`own_level_draw`]'s draw: 4-byte aligned, of [`BYTES`](Self::BYTES)
/// bytes, each word a `u32`.
#[derive(Clone, Copy, Debug)]
pub struct LevelBlock;

impl LevelBlock {
    /// The texture's element of set 1's sampled-image array.
    pub const TEXTURE_AT: u32 = 0;
    /// The level read, in the element's view.
    pub const LEVEL_AT: u32 = 4;
    /// The slice read of an arrayed element, in its view.
    pub const LAYER_AT: u32 = 8;
    /// The width of the level read, then its height.
    pub const FROM_AT: u32 = 12;
    /// The width of the level drawn, then its height.
    pub const INTO_AT: u32 = 20;
    /// The block's bytes.
    pub const BYTES: u32 = 28;
}

/// The modules of the draw that makes one slice of a level of a 2D texture, or where `arrayed` of
/// a 2D array, from the level above it, for a device of `profile`: one triangle over the level,
/// into one colour attachment, its parameter block a [`LevelBlock`].
///
/// Err: what the verifier finds the profile lacks.
pub fn own_level_draw(arrayed: bool, profile: &DeviceProfile) -> Result<OwnDrawModules, Error> {
    Ok(OwnDrawModules {
        vertex: verified(triangle()?, profile)?,
        fragment: verified(fragment(arrayed)?, profile)?,
    })
}

fn fragment(arrayed: bool) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let place = mb.ty(Type::Vector {
        elem: t.i32_,
        len: if arrayed { 3 } else { 2 },
    })?;
    let void = mb.ty(Type::Void)?;
    let image = mb.ty(Type::Image(ImageType {
        sampled_type: t.f32_,
        dim: Dim::D2,
        depth: false,
        arrayed,
        multisampled: false,
        usage: ImageUsage::Sampled,
        format: crate::spv::ImageFormat::Unknown,
    }))?;
    let images = mb.ty(Type::RuntimeArray {
        elem: image,
        stride: None,
    })?;
    let class = ImageHandleClass {
        dim: ImageDim::D2,
        arrayed,
        multisampled: false,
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
    let out = mb.fixed_io(0, IoDir::Output, vec4, false)?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let at = fb.module().global_value(frag_coord)?;
    let at = fb.load(at, MemAccess::default())?;
    let [zero, half, one] = [
        f32_value(&mut fb, t.f32_, 0.0)?,
        f32_value(&mut fb, t.f32_, 0.5)?,
        f32_value(&mut fb, t.f32_, 1.0)?,
    ];
    // Along each axis the two texels the pixel lies between, and the second's weight.
    let mut axes = Vec::with_capacity(2);
    for axis in 0..2 {
        let [from, into] = [LevelBlock::FROM_AT, LevelBlock::INTO_AT];
        let from = word(&mut fb, block, from + 4 * axis)?;
        let from = fb.convert(ConvOp::ConvertUToF, from, t.f32_)?;
        let into = word(&mut fb, block, into + 4 * axis)?;
        let into = fb.convert(ConvOp::ConvertUToF, into, t.f32_)?;
        let pixel = fb.composite_extract(at, &[axis])?;
        let scaled = fb.binary(BinOp::FMul, pixel, from)?;
        let scaled = fb.binary(BinOp::FDiv, scaled, into)?;
        let u = fb.binary(BinOp::FSub, scaled, half)?;
        let low = fb.glsl(GlslOp::Floor, &[u])?;
        let weight = fb.binary(BinOp::FSub, u, low)?;
        let high = fb.binary(BinOp::FAdd, low, one)?;
        let last = fb.binary(BinOp::FSub, from, one)?;
        let mut texel = |f: Value| -> BResult<Value> {
            let held = fb.glsl(GlslOp::FClamp, &[f, zero, last])?;
            fb.convert(ConvOp::ConvertFToS, held, t.i32_)
        };
        let texels = [texel(low)?, texel(high)?];
        let weight = fb.composite_construct(vec4, &[weight; 4])?;
        axes.push((texels, weight));
    }
    let element = word(&mut fb, block, LevelBlock::TEXTURE_AT)?;
    let heap = fb.module().global_value(heap)?;
    let element = fb.access_chain(heap, &[element])?;
    let image = fb.load(element, MemAccess::default())?;
    let level = word(&mut fb, block, LevelBlock::LEVEL_AT)?;
    let level = fb.convert(ConvOp::Bitcast, level, t.i32_)?;
    let layer = match arrayed {
        true => {
            let layer = word(&mut fb, block, LevelBlock::LAYER_AT)?;
            Some(fb.convert(ConvOp::Bitcast, layer, t.i32_)?)
        }
        false => None,
    };
    let ops = ImageOperands {
        lod: Some(level),
        ..ImageOperands::default()
    };
    let (columns, across) = axes[0];
    let (rows, down) = axes[1];
    let mut means = Vec::with_capacity(2);
    for y in rows {
        let mut row = Vec::with_capacity(2);
        for x in columns {
            let lanes: Vec<Value> = [x, y].into_iter().chain(layer).collect();
            let at = fb.composite_construct(place, &lanes)?;
            row.push(fb.fetch(image, at, &ops)?);
        }
        means.push(fb.glsl(GlslOp::FMix, &[row[0], row[1], across])?);
    }
    let mean = fb.glsl(GlslOp::FMix, &[means[0], means[1], down])?;
    let out = fb.module().global_value(out)?;
    fb.store(out, mean, MemAccess::default())?;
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
    fn the_draw_of_a_level_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        for (stem, profile) in &profiles {
            for arrayed in [false, true] {
                if let Err(e) = own_level_draw(arrayed, profile) {
                    panic!("{stem}, arrayed {arrayed}: {e}");
                }
                let module = fragment(arrayed).expect("the fragment module");
                if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                    panic!("{stem}, arrayed {arrayed}: {e}");
                }
            }
        }
        assert!(!profiles.is_empty(), "no committed profile");
    }
}
