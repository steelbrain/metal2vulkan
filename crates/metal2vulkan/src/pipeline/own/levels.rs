//! The modules that make one level of a texture from the level above it by a draw
//! ([`own_level_draw`]): Metal's `generateMipmapsForTexture:` of a view whose format is not its
//! image's, where Vulkan's blit would filter the image's own format. The draw reads through the
//! view and writes through an attachment view of the same format, so an sRGB view's levels are the
//! means of its linear values. A texture the device renders through its word
//! (`metal::format::WordAttachment`) is read through its own format and written as the words of the
//! means.
//!
//! The fragment at pixel `p` of a level `d` texels long, made from one `s` long, takes the value
//! at `u = (p + 1/2) * s / d - 1/2` between the texels `floor(u)` and `floor(u) + 1`, each held to
//! the level, along each axis: the linear filter of a `vkCmdBlitImage` of the whole level, which
//! for an even `s` is the mean of the 2 x 2 texels under the pixel. It weighs the texels itself,
//! by fetches, and so asks no sampler and no linear filtering of the format. A level of a 3D texture
//! is drawn a depth plane at a time, the depth an axis like the others: between two planes of the
//! level above.
//!
//! `BGR10_XR_sRGB` and `BGRA10_XR_sRGB`, which the image holds as the codes of their bits
//! ([`LevelTexels`]), are decoded a texel at a time, weighed as linear values and encoded.
//!
//! A multisample texture's samples ([`LevelSource::Samples`]) are averaged the same way: the
//! resolve of a format whose samples the device would average as they are encoded.

use super::samples::{block_address, f32_value, triangle, types, verified, OwnDrawModules, Types};
use super::word as block_word;
use crate::device::DeviceProfile;
use crate::error::Error;
use crate::lower::arith::{FloatFmt, Form, Held};
use crate::lower::stage_io::{extended_unorm_color, word_color};
use crate::lower::texture::extended_unorm::{self, Fields};
use crate::metal::format::{ExtendedRange, WordAttachment};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, ResourceSlot,
    SampledType, Stage, StorageFormatClass,
};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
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
    /// The slice read of an arrayed element, in its view, or the depth plane drawn of a 3D one.
    /// It is the last word a [`LevelSource::Samples`] draw reads, which reads no level.
    pub const LAYER_AT: u32 = 8;
    /// The width of the level read, then its height.
    pub const FROM_AT: u32 = 12;
    /// The width of the level drawn, then its height.
    pub const INTO_AT: u32 = 20;
    /// The depth of the level read, then of the level drawn, of a 3D element.
    pub const DEPTHS_AT: u32 = 28;
    /// The block's bytes.
    pub const BYTES: u32 = 36;
}

/// The element of set 1's sampled-image array that [`own_level_draw`]'s draw reads a level through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelSource {
    /// A 2D texture's.
    Plane,
    /// A 2D array's, or of a cube's faces as one.
    Array,
    /// A 3D texture's.
    Volume,
    /// A multisample texture's, or an array's of them (`arrayed`): each pixel is the mean of its
    /// own `count` samples, in the place of a level's filter.
    Samples {
        /// The texture's samples.
        count: u32,
        /// Whether the element's view is an array.
        arrayed: bool,
    },
}

/// The texels [`own_level_draw`]'s draw reads and writes. Exhaustive: a runtime makes each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelTexels {
    /// Of a format the element and the attachment convert.
    Format,
    /// Read through the element's format, written as its words.
    Word(WordAttachment),
    /// `BGR10_XR_sRGB`'s codes, read and written as the fields of an image of
    /// `A2B10G10R10_UNORM_PACK32`, the element's view the format's own components.
    Bgr10Srgb,
    /// `BGRA10_XR_sRGB`'s, of an image of `R16G16B16A16_UNORM`.
    Bgra10Srgb,
}

impl LevelTexels {
    /// The form of the codes it holds, and its fields; `None` for texels that are no codes.
    fn codes(self) -> Option<(ExtendedRange, Fields)> {
        match self {
            LevelTexels::Format | LevelTexels::Word(_) => None,
            LevelTexels::Bgr10Srgb => Some((ExtendedRange::Bgr10 { srgb: true }, Fields::TenSrgb)),
            LevelTexels::Bgra10Srgb => {
                Some((ExtendedRange::Bgra10 { srgb: true }, Fields::SixteenSrgb))
            }
        }
    }
}

/// The modules of the draw that makes one slice, or one depth plane, of a level from the level
/// above it, read through a `source` element, for a device of `profile`: one triangle over the
/// level, into one colour attachment, its parameter block a [`LevelBlock`]. Into an attachment of
/// words, each fragment stores the word a `float` output of its value stores, an `RGB9E5Float`'s
/// mantissas truncated, as an Apple M3 Max's levels are (the conformance recording
/// `mipmaps-of-drawn-words`). Of an extended-range format's codes, a level's texels are decoded as
/// a sampler reads them and a pass's samples as Metal's tile holds them.
///
/// Err: what the verifier finds the profile lacks.
pub fn own_level_draw(
    source: LevelSource,
    texels: LevelTexels,
    profile: &DeviceProfile,
) -> Result<OwnDrawModules, Error> {
    Ok(OwnDrawModules {
        vertex: verified(triangle()?, profile)?,
        fragment: verified(fragment(source, texels)?, profile)?,
    })
}

/// One axis of the draw: the two texels of the level read that the fragment lies between, and the
/// second's weight, a lane for each channel.
type Axis = ([Value; 2], Value);

fn fragment(source: LevelSource, texels: LevelTexels) -> BResult<TypedModule> {
    let (arrayed, samples) = match source {
        LevelSource::Samples { count, arrayed } => (arrayed, Some(count)),
        _ => (source == LevelSource::Array, None),
    };
    let word = match texels {
        LevelTexels::Word(word) => Some(word),
        _ => None,
    };
    let codes = texels.codes();
    let (dim, handle, lanes) = match source {
        LevelSource::Plane => (Dim::D2, ImageDim::D2, 2),
        LevelSource::Array => (Dim::D2, ImageDim::D2, 3),
        LevelSource::Volume => (Dim::D3, ImageDim::D3, 3),
        LevelSource::Samples { arrayed, .. } => (Dim::D2, ImageDim::D2, 2 + u8::from(arrayed)),
    };
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let place = mb.ty(Type::Vector {
        elem: t.i32_,
        len: lanes,
    })?;
    let void = mb.ty(Type::Void)?;
    let image = mb.ty(Type::Image(ImageType {
        sampled_type: t.f32_,
        dim,
        depth: false,
        arrayed,
        multisampled: samples.is_some(),
        usage: ImageUsage::Sampled,
        format: crate::spv::ImageFormat::Unknown,
    }))?;
    let images = mb.ty(Type::RuntimeArray {
        elem: image,
        stride: None,
    })?;
    let class = ImageHandleClass {
        dim: handle,
        arrayed,
        multisampled: samples.is_some(),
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
    let stored = if word.is_some() { t.u32_ } else { vec4 };
    let out = mb.fixed_io(0, IoDir::Output, stored, false)?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let at = fb.module().global_value(frag_coord)?;
    let at = fb.load(at, MemAccess::default())?;
    let element = block_word(&mut fb, block, LevelBlock::TEXTURE_AT)?;
    let heap = fb.module().global_value(heap)?;
    let element = fb.access_chain(heap, &[element])?;
    let image = fb.load(element, MemAccess::default())?;
    let read = Read {
        image,
        place,
        block,
        at,
        codes: codes.map(|(_, fields)| fields),
    };
    let mean = match samples {
        Some(count) => sample_mean(&mut fb, &t, &read, (count, arrayed))?,
        None => filtered(&mut fb, &t, &read, source)?,
    };
    let mean = match (word, codes) {
        (Some(word), _) => {
            let held = Held::Float(FloatFmt::F32);
            word_color::encode(&mut fb, word, (Form { held, lanes: 4 }, mean))?
        }
        (None, Some((form, _))) => extended_unorm_color::stored(&mut fb, form, mean)?,
        (None, None) => mean,
    };
    let out = fb.module().global_value(out)?;
    fb.store(out, mean, MemAccess::default())?;
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::Fragment, f, Vec::new())?;
    mb.finalize()
}

/// What a fragment reads its texels through.
struct Read {
    image: Value,
    /// The type of a texel's place.
    place: TypeId,
    /// The parameter block's address.
    block: Value,
    /// The fragment's place, `FragCoord`.
    at: Value,
    /// The fields of texels that are an extended-range format's codes.
    codes: Option<Fields>,
}

impl Read {
    /// The value of the texel at `at`, as `ops` name it: of a level's codes as a sampler decodes
    /// them, of a sample's as Metal's tile holds them.
    fn texel(
        &self,
        fb: &mut FunctionBuilder<'_>,
        at: Value,
        ops: &ImageOperands,
    ) -> BResult<Value> {
        let texel = fb.fetch(self.image, at, ops)?;
        match self.codes {
            Some(fields) if ops.sample.is_some() => extended_unorm::fetched(fb, fields, texel),
            Some(fields) => extended_unorm::srgb_value(fb, fields, texel),
            None => Ok(texel),
        }
    }
}

/// The mean of the `count` samples of the fragment's own pixel, of the block's slice where the
/// element is `arrayed`.
fn sample_mean(
    fb: &mut FunctionBuilder<'_>,
    t: &Types,
    read: &Read,
    (count, arrayed): (u32, bool),
) -> BResult<Value> {
    let mut lanes = Vec::with_capacity(3);
    for lane in 0..2 {
        let pixel = fb.composite_extract(read.at, &[lane])?;
        lanes.push(fb.convert(ConvOp::ConvertFToS, pixel, t.i32_)?);
    }
    if arrayed {
        let layer = block_word(fb, read.block, LevelBlock::LAYER_AT)?;
        lanes.push(fb.convert(ConvOp::Bitcast, layer, t.i32_)?);
    }
    let at = fb.composite_construct(read.place, &lanes)?;
    let mut sum = None;
    for sample in 0..count {
        let ops = ImageOperands {
            sample: Some(fb.scalar_value(t.i32_, u64::from(sample))?),
            ..ImageOperands::default()
        };
        let texel = read.texel(fb, at, &ops)?;
        sum = Some(match sum {
            None => texel,
            Some(sum) => fb.binary(BinOp::FAdd, sum, texel)?,
        });
    }
    let vec4 = fb.module().ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let share = f32_value(fb, t.f32_, 1.0 / count.max(1) as f32)?;
    let share = fb.composite_construct(vec4, &[share; 4])?;
    match sum {
        Some(sum) => fb.binary(BinOp::FMul, sum, share),
        None => Ok(share),
    }
}

/// The linear filter of the level above at the fragment (the module docs), of a `source` that is
/// no multisample texture's.
fn filtered(
    fb: &mut FunctionBuilder<'_>,
    t: &Types,
    read: &Read,
    source: LevelSource,
) -> BResult<Value> {
    let (block, at, place) = (read.block, read.at, read.place);
    let vec4 = fb.module().ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let [zero, half, one] = [
        f32_value(fb, t.f32_, 0.0)?,
        f32_value(fb, t.f32_, 0.5)?,
        f32_value(fb, t.f32_, 1.0)?,
    ];
    // The axis whose level read is as long as the word at `from`, and the drawn as the one at
    // `into`, at the pixel centre `pixel`.
    let axis = |fb: &mut FunctionBuilder, pixel: Value, [from, into]: [u32; 2]| {
        let from = block_word(fb, block, from)?;
        let from = fb.convert(ConvOp::ConvertUToF, from, t.f32_)?;
        let into = block_word(fb, block, into)?;
        let into = fb.convert(ConvOp::ConvertUToF, into, t.f32_)?;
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
        BResult::<Axis>::Ok((texels, weight))
    };
    let [from, into] = [LevelBlock::FROM_AT, LevelBlock::INTO_AT];
    let pixel = fb.composite_extract(at, &[0])?;
    let (columns, across) = axis(fb, pixel, [from, into])?;
    let pixel = fb.composite_extract(at, &[1])?;
    let (rows, down) = axis(fb, pixel, [from + 4, into + 4])?;
    let level = block_word(fb, block, LevelBlock::LEVEL_AT)?;
    let level = fb.convert(ConvOp::Bitcast, level, t.i32_)?;
    // The third coordinate of each picture the draw weighs, and the second picture's weight.
    let (pictures, behind) = match source {
        LevelSource::Plane | LevelSource::Samples { .. } => (vec![None], None),
        LevelSource::Array => {
            let layer = block_word(fb, block, LevelBlock::LAYER_AT)?;
            let layer = fb.convert(ConvOp::Bitcast, layer, t.i32_)?;
            (vec![Some(layer)], None)
        }
        LevelSource::Volume => {
            let plane = block_word(fb, block, LevelBlock::LAYER_AT)?;
            let plane = fb.convert(ConvOp::ConvertUToF, plane, t.f32_)?;
            let plane = fb.binary(BinOp::FAdd, plane, half)?;
            let depths = LevelBlock::DEPTHS_AT;
            let (planes, behind) = axis(fb, plane, [depths, depths + 4])?;
            (planes.map(Some).to_vec(), Some(behind))
        }
    };
    let ops = ImageOperands {
        lod: Some(level),
        ..ImageOperands::default()
    };
    let mut drawn = Vec::with_capacity(2);
    for picture in pictures {
        let mut means = Vec::with_capacity(2);
        for y in rows {
            let mut row = Vec::with_capacity(2);
            for x in columns {
                let lanes: Vec<Value> = [x, y].into_iter().chain(picture).collect();
                let at = fb.composite_construct(place, &lanes)?;
                row.push(read.texel(fb, at, &ops)?);
            }
            means.push(fb.glsl(GlslOp::FMix, &[row[0], row[1], across])?);
        }
        drawn.push(fb.glsl(GlslOp::FMix, &[means[0], means[1], down])?);
    }
    match behind {
        Some(behind) => fb.glsl(GlslOp::FMix, &[drawn[0], drawn[1], behind]),
        None => Ok(drawn[0]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every draw verifies for every committed profile, and its modules are valid: into the format
    /// read, and into each word the device renders a texture through.
    #[test]
    fn the_draw_of_a_level_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        let mut drawn = 0;
        for (stem, profile) in &profiles {
            let mut words: Vec<_> = (crate::metal::PixelFormat::ALL.iter())
                .filter_map(|&pf| WordAttachment::of(pf, profile))
                .map(LevelTexels::Word)
                .collect();
            drawn += words.len();
            words.extend([
                LevelTexels::Format,
                LevelTexels::Bgr10Srgb,
                LevelTexels::Bgra10Srgb,
            ]);
            for word in words {
                let sampled = [(2, false), (4, false), (4, true), (8, false)]
                    .map(|(count, arrayed)| LevelSource::Samples { count, arrayed });
                let levels = [LevelSource::Plane, LevelSource::Array, LevelSource::Volume];
                for source in levels.into_iter().chain(sampled) {
                    if let Err(e) = own_level_draw(source, word, profile) {
                        panic!("{stem}, {source:?}, {word:?}: {e}");
                    }
                    let module = fragment(source, word).expect("the fragment module");
                    if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                        panic!("{stem}, {source:?}, {word:?}: {e}");
                    }
                }
            }
        }
        assert!(
            drawn > 0,
            "no committed profile renders a texture through its word"
        );
    }
}
