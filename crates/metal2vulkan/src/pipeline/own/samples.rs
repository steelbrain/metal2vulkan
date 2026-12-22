//! The modules that move the bytes of a buffer to and from each sample of a multisample texture's
//! depth or stencil aspect: Metal's `copyFromBuffer:...toTexture:...options:` and
//! `copyFromTexture:...toBuffer:...options:` of a multisample texture, which Vulkan's copy
//! commands do not take (a buffer copy's image is single-sample). The units of a 24-bit and a
//! 32-bit float depth and of a colour texel are a consumer's own, for work with no Metal
//! counterpart, as a save of a multisample texture's contents is.
//!
//! Metal's layout, as measured (Apple's documentation says nothing of a multisample copy): copy
//! unit `i` of a row of the region (a stencil's byte, a 16-bit depth's two) is texel `i / n` of the
//! row, sample `i % n`, for `n` samples, rows `bytesPerRow` apart.
//!
//! Each module has the interface every function the translator compiles has: the pipeline
//! layout's one push range, which holds one field at offset 0, the device address of a
//! [`SampleBytes`] block ([`PushField::ArgumentTableAddress`]). The kernel reads the texture
//! through set 1's sampled-image array (binding 0) at the block's index; the draw's modules name
//! no descriptor.
//!
//! - [`OwnKernel::SamplesToBytes`](super::OwnKernel::SamplesToBytes): the copy out, a compute stage
//!   of 64 invocations a workgroup along x. Invocation `(i, y)` of the grid reads sample `i % n`
//!   of texel `(x0 + i / n, y0 + y)`, of the block's slice where the element is arrayed, and
//!   stores its unit at `address + y * row + i * unit`; one past the row's units stores nothing.
//! - [`own_draw`]: the copy in, a vertex stage that draws one triangle over the viewport from
//!   `VertexIndex` 0 to 2 (no vertex input) and a fragment stage that runs once per sample (it
//!   reads `SampleId`), reads its unit at `address + (y - y0) * row + ((x - x0) * n + s) * unit`
//!   for its pixel `(x, y)` and sample `s`, and writes it as [`SampleWrite`] says. An invocation
//!   outside the region, a helper of a quad the region's edge cuts, reads the region's first unit
//!   instead, so no invocation reads outside the region's bytes.

use super::{k32, umin, ConvertedPlanes};
use crate::budget::{Budget, Meter};
use crate::device::DeviceProfile;
use crate::error::Error;
use crate::lower::arith::color_write::half_rounded;
use crate::lower::arith::{FloatFmt, Form, Held};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, ResourceSlot,
    SampledType, Stage, StorageFormatClass, Symbol,
};
use crate::spirv::builder::constructs::ArmEnd;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, Dim, ExecMode, ExecModel, GlslOp, ImageOperands, ImageType,
    ImageUsage, IoDir, MemAccess, StorageClass, Type, TypedModule,
};

/// The aspect a copy moves, and the unit it moves a sample of it as. Exhaustive: a runtime
/// handles each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleAspect {
    /// A stencil aspect: one byte a sample, the stencil's value.
    Stencil,
    /// A 16-bit unsigned normalized depth: two bytes a sample, the depth's code `c`, the depth
    /// `c / 65535`.
    Depth16,
    /// A 24-bit unsigned normalized depth: four bytes a sample, the depth's code `c` as a `u32`,
    /// the depth `c / 16777215`.
    Depth24,
    /// A 32-bit float depth: four bytes a sample, the bits of the `float` a fetch reads.
    Depth32,
    /// A colour texel of an image of unsigned integers, as its bytes: the kernel reads the image
    /// through an unsigned sampled view, and the draw writes one of that format at location 0, so
    /// each byte is moved as it is, whatever format the image itself is of.
    Color(TexelBytes),
}

/// The bytes of a colour texel ([`SampleAspect::Color`]), and the unsigned integer format whose
/// lanes they are. Exhaustive: a runtime makes an image of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexelBytes {
    /// One byte, `R8_UINT`.
    One,
    /// Two, `R16_UINT`.
    Two,
    /// Four, `R32_UINT`.
    Four,
    /// Eight, `R32G32_UINT`.
    Eight,
    /// Sixteen, `R32G32B32A32_UINT`.
    Sixteen,
}

impl TexelBytes {
    /// The texel of `bytes` bytes; `None` where no texel of that many bytes is one of these.
    pub fn of(bytes: u32) -> Option<TexelBytes> {
        match bytes {
            1 => Some(TexelBytes::One),
            2 => Some(TexelBytes::Two),
            4 => Some(TexelBytes::Four),
            8 => Some(TexelBytes::Eight),
            16 => Some(TexelBytes::Sixteen),
            _ => None,
        }
    }

    /// How many bytes it has.
    pub fn bytes(self) -> u32 {
        match self {
            TexelBytes::One => 1,
            TexelBytes::Two => 2,
            TexelBytes::Four => 4,
            TexelBytes::Eight => 8,
            TexelBytes::Sixteen => 16,
        }
    }
}

impl SampleAspect {
    /// The bytes of one sample's unit.
    pub fn unit(self) -> u32 {
        match self {
            SampleAspect::Stencil => 1,
            SampleAspect::Depth16 => 2,
            SampleAspect::Depth24 | SampleAspect::Depth32 => 4,
            SampleAspect::Color(texel) => texel.bytes(),
        }
    }

    /// Whether a fetch of it gives unsigned integers, not `float`s.
    fn unsigned(self) -> bool {
        match self {
            SampleAspect::Stencil | SampleAspect::Color(_) => true,
            SampleAspect::Depth16 | SampleAspect::Depth24 | SampleAspect::Depth32 => false,
        }
    }
}

/// How the copy in writes each sample's unit. Exhaustive: a runtime makes a draw of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleWrite {
    /// A 16-bit depth's code `c` as `FragDepth`, `min((c + 1/4) / 65535, 1)`, for a draw that
    /// writes depth under the compare `ALWAYS`. A device that converts it to the code by rounding
    /// to nearest, as Vulkan says implementations should, or toward zero, stores `c`.
    Depth16,
    /// A 24-bit depth's code `c` as `FragDepth`, the `float` nearest `c / 16777215`, for a draw as
    /// [`SampleWrite::Depth16`]'s. That `float` is `c / 16777215` or less than half a code past
    /// it, so a device that rounds to nearest, as Vulkan says implementations should, or toward
    /// zero, stores `c`.
    Depth24,
    /// A 32-bit float depth's bits as `FragDepth`, for a draw as [`SampleWrite::Depth16`]'s with
    /// the viewport's depth range `[0, 1]`: Vulkan clamps a depth outside that range where the
    /// device has not enabled `VK_EXT_depth_range_unrestricted`.
    Depth32,
    /// A colour texel's bytes as the lanes of location 0's unsigned integers, for a draw into an
    /// attachment of the texel's format ([`TexelBytes`]), which stores each lane as it is.
    Color(TexelBytes),
    /// A stencil's value as `FragStencilRefEXT` (`VK_EXT_shader_stencil_export`), for a draw that
    /// replaces the stencil under the compare `ALWAYS` with every bit written.
    StencilExport,
    /// No output: the invocation is killed where [`SampleBytes::BIT_AT`] names a bit below 8 that
    /// the sample's stencil value has clear. A draw that replaces the stencil with reference 0xFF
    /// under that bit's write mask writes the bit of every sample that has it, after one draw of
    /// bit 8 (none: no invocation is killed) with reference 0 under the whole mask: the stencil
    /// written bit by bit, for a device without stencil export.
    StencilBit,
}

impl SampleWrite {
    /// The aspect the draw writes.
    pub fn aspect(self) -> SampleAspect {
        match self {
            SampleWrite::Depth16 => SampleAspect::Depth16,
            SampleWrite::Depth24 => SampleAspect::Depth24,
            SampleWrite::Depth32 => SampleAspect::Depth32,
            SampleWrite::Color(texel) => SampleAspect::Color(texel),
            SampleWrite::StencilExport | SampleWrite::StencilBit => SampleAspect::Stencil,
        }
    }
}

/// The parameter block of the modules: 8-byte aligned, of [`BYTES`](Self::BYTES) bytes.
#[derive(Clone, Copy, Debug)]
pub struct SampleBytes;

impl SampleBytes {
    /// The device address (`u64`) of the region's first unit in the buffer.
    pub const ADDRESS_AT: u32 = 0;
    /// The bytes from one row of the region to the next in the buffer (`u32`).
    pub const ROW_AT: u32 = 8;
    /// The region's first texel in the texture's image (`u32` x, then `u32` y).
    pub const ORIGIN_AT: u32 = 12;
    /// The region's texels along x (`u32`).
    pub const WIDTH_AT: u32 = 20;
    /// The texture's samples (`u32`).
    pub const SAMPLES_AT: u32 = 24;
    /// The kernel's: the texture's element of set 1's sampled-image array (`u32`).
    pub const TEXTURE_AT: u32 = 28;
    /// [`SampleWrite::StencilBit`]'s: the bit the draw writes (`u32`), 8 for none.
    pub const BIT_AT: u32 = 32;
    /// The kernel's of an arrayed element: the slice it reads, in the element's view (`u32`).
    pub const LAYER_AT: u32 = 36;
    /// The region's rows (`u32`).
    pub const HEIGHT_AT: u32 = 40;
    /// The block's bytes.
    pub const BYTES: u32 = 48;
    /// The invocations of one of the kernel's workgroups, along x.
    pub const WORKGROUP: u32 = 64;
}

/// The SPIR-V of a copy in's draw for a device of `profile`, each entry point `main`, verified as
/// a compiled function's module is.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnDrawModules {
    /// The vertex stage: one triangle over the viewport.
    pub vertex: Vec<u32>,
    /// The fragment stage of `write`.
    pub fragment: Vec<u32>,
}

/// Which two-plane YCbCr helper draw the runtime runs for `RGB8_444_2P` and `RGB8_420_2P`
/// render targets, and for the converted formats' loads. No Metal counterpart: Metal's tile loads
/// and stores such a texture's planes itself, and each draw, with the image of floats it reads or
/// writes, is a copy Metal does not make.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YCbCrDraw {
    /// Stores an `R16G16B16A16_SFLOAT` backing image (read from set 1 binding 0 at the block's
    /// `u32` index) into `RGB8_444_2P`'s two planes: `Location(0)` (`R8_UNORM` luma) = green,
    /// `Location(1)` (`RG8_UNORM` chroma) = `(blue, red)`.
    StoreRgb84442p,
    /// Loads `RGB8_444_2P`'s two planes (luma in set 1 binding 0 and chroma in set 2 binding 0,
    /// both at the block's `u32` index) into its `R16G16B16A16_SFLOAT` backing target:
    /// `Location(0)` = `(chroma.g, luma.r, chroma.r, 1.0)`, each rounded to the nearest `half`,
    /// ties to even, as Metal's tile holds it (`metal::format::ycbcr_renders`), so the device's
    /// conversion into the image is exact.
    LoadRgb84442p,
    /// Stores the backing image's green into `RGB8_420_2P`'s luma plane, at the luma's own
    /// texel: `Location(0)` (`R8_UNORM`) = green, clamped to `[0, 1]`. The block: the image's
    /// `u32` index in set 1. What differs from Metal: the device converts green to its code
    /// (`PrecisionNote::DeviceColorConversion`), either code nearest the value, where Metal
    /// rounds to nearest.
    StoreRgb84202pLuma,
    /// Stores the backing image into `RGB8_420_2P`'s chroma plane, drawn over the half-size
    /// plane: chroma texel `(x, y)` takes the mean of the codes of the image's texels `(2x, 2y)`
    /// to `(2x + 1, 2y + 1)`, each channel clamped to `[0, 1]` and rounded to its 8-bit code (the
    /// one tie a half can reach, 0.5, rounds to 128 under either rule), the four codes' sum
    /// rounded half up (`(sum + 2) / 4`), over 255: `Location(0)` (`RG8_UNORM`)
    /// = `(blue, red)`, for an image of an even width and height, so the device converts an
    /// exact code. The block: the image's `u32` index in set 1. Metal stores the same codes (an
    /// Apple M3 Max, macOS 27.0.1: the conformance cases `ycbcr-plane-targets-420-sweep`, whose
    /// 64 means this rule alone of nine fits, `-clamp` and `-draw`). What differs: a texel a
    /// blend wrote holds the device's rounding of the blend's result into its `half`
    /// (`PrecisionNote::DeviceColorConversion`); every other texel holds the nearest-even `half`
    /// Metal's tile holds (`metal::format::ycbcr_renders`).
    StoreRgb84202pChroma,
    /// Loads `RGB8_420_2P`'s two planes (luma in set 1 binding 0 and chroma in set 2 binding 0,
    /// both at the block's `u32` index, then the chroma plane's width and height) into its
    /// `R16G16B16A16_SFLOAT` backing target as Metal reads such a texture
    /// (`bind::ycbcr_convert`): `Location(0)` = `(Cr, Y, Cb, 1.0)`, each chroma code the four
    /// nearest chroma texels weighted 9, 3, 3 and 1, the last pair standing for the one past the
    /// plane's edge, `C = (S + 8) >> 4`, over 255, each value rounded to the nearest `half`, ties
    /// to even, as Metal's tile holds a drawn value (`metal::format::ycbcr_renders`), so the
    /// device's conversion into the image is exact. Metal's load of such a texture into its tile
    /// is not measured apart from its store: on llvmpipe, a load beside a smaller attachment with
    /// no draw stores what Metal stores (the conformance cases
    /// `ycbcr-plane-targets-420-*load-beside-*`).
    LoadRgb84202p,
    /// Loads the two planes of a texture of a converted format (luma in set 1 binding 0 and
    /// chroma in set 2 binding 0, both at the block's `u32` index, then the chroma plane's width
    /// and height) into its `R16G16B16A16_SFLOAT` backing target as Metal reads such a texture
    /// (`bind::ycbcr_convert`): each chroma code of a 4:2:0 layout the four nearest chroma texels
    /// weighted 9, 3, 3 and 1, `C = (S + 8) >> 4`, of a 4:4:4 one the texel's own pair; each
    /// channel converted by the planes' range and matrix to a step of `1 / 2048`, which a `half`
    /// holds exactly: `Location(0)` = `(r, g, b, 1.0)`. Metal's tile holds those values where a
    /// loaded pass's draws write none (an Apple M3 Max, macOS 27.0.1: the conformance cases
    /// `ycbcr-converted-targets-*-load-draw` and `-partial`).
    LoadConverted(ConvertedPlanes),
}

/// The modules of a two-plane YCbCr helper draw, for a device of `profile`.
pub fn own_ycbcr_draw(draw: YCbCrDraw, profile: &DeviceProfile) -> Result<OwnDrawModules, Error> {
    Ok(OwnDrawModules {
        vertex: verified(triangle()?, profile)?,
        fragment: verified(ycbcr_fragment(draw)?, profile)?,
    })
}

/// The fragment stage for [`YCbCrDraw`]: fetches at `ivec2(FragCoord.xy)` and maps between RGB
/// and the two planes (`Y = G`, `Cb = B`, `Cr = R`). The 4:2:0 chroma store runs over the
/// chroma plane, the other draws over the luma plane.
pub(super) fn ycbcr_fragment(draw: YCbCrDraw) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let ivec2 = mb.ty(Type::Vector {
        elem: t.i32_,
        len: 2,
    })?;
    let void = mb.ty(Type::Void)?;
    let image = mb.ty(Type::Image(ImageType {
        sampled_type: t.f32_,
        dim: Dim::D2,
        depth: false,
        arrayed: false,
        multisampled: false,
        usage: ImageUsage::Sampled,
        format: crate::spv::ImageFormat::Unknown,
    }))?;
    let images = mb.ty(Type::RuntimeArray {
        elem: image,
        stride: None,
    })?;
    let img_class = ImageHandleClass {
        dim: ImageDim::D2,
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access: ImageAccess::Sampled,
        format: StorageFormatClass::NotStorage,
    };
    let heap = mb.resource(
        ResourceSlot {
            stage: Stage::Fragment,
            kind: ResourceKind::Heap(HandleClass::Image(img_class)),
            index: 0,
        },
        StorageClass::UniformConstant,
        images,
    )?;
    let planes_heap = match draw {
        YCbCrDraw::LoadRgb84442p | YCbCrDraw::LoadRgb84202p | YCbCrDraw::LoadConverted(_) => {
            Some(mb.resource(
                ResourceSlot {
                    stage: Stage::Fragment,
                    kind: ResourceKind::Heap(HandleClass::SecondPlane(img_class)),
                    index: 0,
                },
                StorageClass::UniformConstant,
                images,
            )?)
        }
        YCbCrDraw::StoreRgb84442p
        | YCbCrDraw::StoreRgb84202pLuma
        | YCbCrDraw::StoreRgb84202pChroma => None,
    };
    let field = mb.push_member(PushField::ArgumentTableAddress, t.u64_, 0)?;
    let push = mb.push_global()?;
    let frag_coord = mb.builtin(crate::spv::BuiltIn::FragCoord, IoDir::Input, vec4)?;
    let out0 = mb.fixed_io(0, IoDir::Output, vec4, false)?;
    let out1 = match draw {
        YCbCrDraw::StoreRgb84442p => Some(mb.fixed_io(1, IoDir::Output, vec4, false)?),
        YCbCrDraw::LoadRgb84442p
        | YCbCrDraw::StoreRgb84202pLuma
        | YCbCrDraw::StoreRgb84202pChroma
        | YCbCrDraw::LoadRgb84202p
        | YCbCrDraw::LoadConverted(_) => None,
    };
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let coord = fb.module().global_value(frag_coord)?;
    let coord = fb.load(coord, MemAccess::default())?;
    let fx = fb.composite_extract(coord, &[0])?;
    let fy = fb.composite_extract(coord, &[1])?;
    let x = fb.convert(ConvOp::ConvertFToU, fx, t.u32_)?;
    let y = fb.convert(ConvOp::ConvertFToU, fy, t.u32_)?;
    let zero_u = k32(&mut fb, 0)?;
    let one_u = k32(&mut fb, 1)?;
    let zero_i = fb.convert(ConvOp::Bitcast, zero_u, t.i32_)?;
    let ops = ImageOperands {
        lod: Some(zero_i),
        ..ImageOperands::default()
    };
    let zero_f = f32_value(&mut fb, t.f32_, 0.0)?;
    let one_f = f32_value(&mut fb, t.f32_, 1.0)?;
    let idx = word(&mut fb, &t, block, 0)?;
    let heap = fb.module().global_value(heap)?;
    let elem0 = fb.access_chain(heap, &[idx])?;
    let img0 = fb.load(elem0, MemAccess::default())?;
    // The texel of `img` at unsigned `(x, y)`.
    let fetch = |fb: &mut FunctionBuilder<'_>, img: Value, x: Value, y: Value| -> BResult<Value> {
        let ix = fb.convert(ConvOp::Bitcast, x, t.i32_)?;
        let iy = fb.convert(ConvOp::Bitcast, y, t.i32_)?;
        let xy = fb.composite_construct(ivec2, &[ix, iy])?;
        fb.fetch(img, xy, &ops)
    };
    // Channel `ch` of `texel`, clamped to [0, 1] (a NaN to 0).
    let clamped = |fb: &mut FunctionBuilder<'_>, texel: Value, ch: u32| -> BResult<Value> {
        let v = fb.composite_extract(texel, &[ch])?;
        let v = fb.glsl(GlslOp::NMax, &[v, zero_f])?;
        fb.glsl(GlslOp::NMin, &[v, one_f])
    };
    let out0 = fb.module().global_value(out0)?;
    // A load's four `f32` lanes, which it rounds to the `half`s its image holds.
    let lanes4 = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 4,
    };
    match draw {
        YCbCrDraw::StoreRgb84442p => {
            let texel = fetch(&mut fb, img0, x, y)?;
            let r = clamped(&mut fb, texel, 0)?;
            let g = clamped(&mut fb, texel, 1)?;
            let b = clamped(&mut fb, texel, 2)?;
            let luma = fb.composite_construct(vec4, &[g, zero_f, zero_f, one_f])?;
            let chroma = fb.composite_construct(vec4, &[b, r, zero_f, one_f])?;
            fb.store(out0, luma, MemAccess::default())?;
            let out1 = fb.module().global_value(out1.expect("store has out1"))?;
            fb.store(out1, chroma, MemAccess::default())?;
        }
        YCbCrDraw::LoadRgb84442p => {
            let planes = fb
                .module()
                .global_value(planes_heap.expect("load has a second plane"))?;
            let elem = fb.access_chain(planes, &[idx])?;
            let img1 = fb.load(elem, MemAccess::default())?;
            let luma = fetch(&mut fb, img0, x, y)?;
            let chroma = fetch(&mut fb, img1, x, y)?;
            let g = fb.composite_extract(luma, &[0])?;
            let b = fb.composite_extract(chroma, &[0])?;
            let r = fb.composite_extract(chroma, &[1])?;
            let rgba = fb.composite_construct(vec4, &[r, g, b, one_f])?;
            let rgba = half_rounded(&mut fb, lanes4, rgba)?;
            fb.store(out0, rgba, MemAccess::default())?;
        }
        YCbCrDraw::StoreRgb84202pLuma => {
            let texel = fetch(&mut fb, img0, x, y)?;
            let g = clamped(&mut fb, texel, 1)?;
            let luma = fb.composite_construct(vec4, &[g, zero_f, zero_f, one_f])?;
            fb.store(out0, luma, MemAccess::default())?;
        }
        YCbCrDraw::StoreRgb84202pChroma => {
            // The image's width and height are even (`Refusal::YCbCrTargetExtent` in the
            // runtime), so each pair's 2 x 2 group lies in the image whole.
            let x0 = fb.binary(BinOp::ShiftLeftLogical, x, one_u)?;
            let y0 = fb.binary(BinOp::ShiftLeftLogical, y, one_u)?;
            let x1 = fb.binary(BinOp::IAdd, x0, one_u)?;
            let y1 = fb.binary(BinOp::IAdd, y0, one_u)?;
            // Metal's rule (the conformance case `ycbcr-plane-targets-420-sweep`): each texel's
            // channel, clamped, to its 8-bit code, the four codes' sum rounded half up, so the
            // device converts an exact code.
            let scale = f32_value(&mut fb, t.f32_, 255.0)?;
            let code = |fb: &mut FunctionBuilder<'_>, texel: Value, ch: u32| -> BResult<Value> {
                let v = clamped(fb, texel, ch)?;
                let v = fb.binary(BinOp::FMul, v, scale)?;
                let v = fb.glsl(GlslOp::RoundEven, &[v])?;
                fb.convert(ConvOp::ConvertFToU, v, t.u32_)
            };
            let (mut red, mut blue) = (zero_u, zero_u);
            for (tx, ty) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                let texel = fetch(&mut fb, img0, tx, ty)?;
                let r = code(&mut fb, texel, 0)?;
                let b = code(&mut fb, texel, 2)?;
                red = fb.binary(BinOp::IAdd, red, r)?;
                blue = fb.binary(BinOp::IAdd, blue, b)?;
            }
            let two = k32(&mut fb, 2)?;
            let mut mean = |sum: Value| -> BResult<Value> {
                let sum = fb.binary(BinOp::IAdd, sum, two)?;
                let c = fb.binary(BinOp::ShiftRightLogical, sum, two)?;
                let c = fb.convert(ConvOp::ConvertUToF, c, t.f32_)?;
                fb.binary(BinOp::FDiv, c, scale)
            };
            let red = mean(red)?;
            let blue = mean(blue)?;
            let chroma = fb.composite_construct(vec4, &[blue, red, zero_f, one_f])?;
            fb.store(out0, chroma, MemAccess::default())?;
        }
        YCbCrDraw::LoadRgb84202p => {
            let luma = fetch(&mut fb, img0, x, y)?;
            let luma = fb.composite_extract(luma, &[0])?;
            let chroma_w = word(&mut fb, &t, block, 4)?;
            let chroma_h = word(&mut fb, &t, block, 8)?;
            let planes_heap = fb
                .module()
                .global_value(planes_heap.expect("the load has the second plane heap"))?;
            let elem1 = fb.access_chain(planes_heap, &[idx])?;
            let img1 = fb.load(elem1, MemAccess::default())?;
            let [cx0, cx1] = nearer_and_farther(&mut fb, x, chroma_w)?;
            let [cy0, cy1] = nearer_and_farther(&mut fb, y, chroma_h)?;
            let scale = f32_value(&mut fb, t.f32_, 255.0)?;
            // A unorm channel's 8-bit code.
            let code = |fb: &mut FunctionBuilder<'_>, texel: Value, ch: u32| -> BResult<Value> {
                let v = fb.composite_extract(texel, &[ch])?;
                let v = fb.binary(BinOp::FMul, v, scale)?;
                let v = fb.glsl(GlslOp::RoundEven, &[v])?;
                fb.convert(ConvOp::ConvertFToU, v, t.u32_)
            };
            let (mut cb, mut cr) = (zero_u, zero_u);
            for (cx, cy, weight) in [(cx0, cy0, 9), (cx1, cy0, 3), (cx0, cy1, 3), (cx1, cy1, 1)] {
                let texel = fetch(&mut fb, img1, cx, cy)?;
                let weight = k32(&mut fb, weight)?;
                let b = code(&mut fb, texel, 0)?;
                let r = code(&mut fb, texel, 1)?;
                let b = fb.binary(BinOp::IMul, b, weight)?;
                let r = fb.binary(BinOp::IMul, r, weight)?;
                cb = fb.binary(BinOp::IAdd, cb, b)?;
                cr = fb.binary(BinOp::IAdd, cr, r)?;
            }
            let eight = k32(&mut fb, 8)?;
            let four = k32(&mut fb, 4)?;
            // The rounded code over 255.
            let mut filtered = |sum: Value| -> BResult<Value> {
                let sum = fb.binary(BinOp::IAdd, sum, eight)?;
                let c = fb.binary(BinOp::ShiftRightLogical, sum, four)?;
                let c = fb.convert(ConvOp::ConvertUToF, c, t.f32_)?;
                fb.binary(BinOp::FDiv, c, scale)
            };
            let cb = filtered(cb)?;
            let cr = filtered(cr)?;
            let rgba = fb.composite_construct(vec4, &[cr, luma, cb, one_f])?;
            let rgba = half_rounded(&mut fb, lanes4, rgba)?;
            fb.store(out0, rgba, MemAccess::default())?;
        }
        YCbCrDraw::LoadConverted(planes) => {
            let bits = planes.layout.bits();
            let planes_heap = fb
                .module()
                .global_value(planes_heap.expect("the load has the second plane heap"))?;
            let elem1 = fb.access_chain(planes_heap, &[idx])?;
            let img1 = fb.load(elem1, MemAccess::default())?;
            // A unorm channel's code of `bits` bits: an 8-bit code's byte, a 10-bit code the high
            // bits of its 16-bit word.
            let (scale, down) = match bits {
                8 => (255.0, 0),
                _ => (65535.0, 16 - bits),
            };
            let scale = f32_value(&mut fb, t.f32_, scale)?;
            let down = k32(&mut fb, down)?;
            let code = |fb: &mut FunctionBuilder<'_>, texel: Value, ch: u32| -> BResult<Value> {
                let v = fb.composite_extract(texel, &[ch])?;
                let v = fb.binary(BinOp::FMul, v, scale)?;
                let v = fb.glsl(GlslOp::RoundEven, &[v])?;
                let v = fb.convert(ConvOp::ConvertFToU, v, t.u32_)?;
                fb.binary(BinOp::ShiftRightLogical, v, down)
            };
            let luma = fetch(&mut fb, img0, x, y)?;
            let luma = code(&mut fb, luma, 0)?;
            let (cb, cr) = match planes.layout.halved() {
                false => {
                    let chroma = fetch(&mut fb, img1, x, y)?;
                    (code(&mut fb, chroma, 0)?, code(&mut fb, chroma, 1)?)
                }
                true => {
                    let chroma_w = word(&mut fb, &t, block, 4)?;
                    let chroma_h = word(&mut fb, &t, block, 8)?;
                    let [cx0, cx1] = nearer_and_farther(&mut fb, x, chroma_w)?;
                    let [cy0, cy1] = nearer_and_farther(&mut fb, y, chroma_h)?;
                    let (mut cb, mut cr) = (zero_u, zero_u);
                    for (cx, cy, weight) in
                        [(cx0, cy0, 9), (cx1, cy0, 3), (cx0, cy1, 3), (cx1, cy1, 1)]
                    {
                        let texel = fetch(&mut fb, img1, cx, cy)?;
                        let weight = k32(&mut fb, weight)?;
                        let b = code(&mut fb, texel, 0)?;
                        let r = code(&mut fb, texel, 1)?;
                        let b = fb.binary(BinOp::IMul, b, weight)?;
                        let r = fb.binary(BinOp::IMul, r, weight)?;
                        cb = fb.binary(BinOp::IAdd, cb, b)?;
                        cr = fb.binary(BinOp::IAdd, cr, r)?;
                    }
                    let eight = k32(&mut fb, 8)?;
                    let four = k32(&mut fb, 4)?;
                    let mut filtered = |sum: Value| -> BResult<Value> {
                        let sum = fb.binary(BinOp::IAdd, sum, eight)?;
                        fb.binary(BinOp::ShiftRightLogical, sum, four)
                    };
                    (filtered(cb)?, filtered(cr)?)
                }
            };
            let rgb = converted_rgb(&mut fb, &t, planes, [luma, cb, cr])?;
            let rgba = fb.composite_construct(vec4, &[rgb[0], rgb[1], rgb[2], one_f])?;
            fb.store(out0, rgba, MemAccess::default())?;
        }
    }
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::Fragment, f, Vec::new())?;
    mb.finalize()
}

/// The nearer chroma column (row) of luma column (row) `at`, unsigned, and the farther, each
/// clamped to the chroma plane's `size` columns (rows): `at / 2`, and the one after it for an odd
/// `at`, the one before it for an even one.
fn nearer_and_farther(fb: &mut FunctionBuilder<'_>, at: Value, size: Value) -> BResult<[Value; 2]> {
    let zero_u = k32(fb, 0)?;
    let one_u = k32(fb, 1)?;
    let near = fb.binary(BinOp::ShiftRightLogical, at, one_u)?;
    let odd = fb.binary(BinOp::BitwiseAnd, at, one_u)?;
    let odd = fb.binary(BinOp::INotEqual, odd, zero_u)?;
    let last = fb.binary(BinOp::ISub, size, one_u)?;
    let after = fb.binary(BinOp::IAdd, near, one_u)?;
    let after = umin(fb, after, last)?;
    let has_before = fb.binary(BinOp::UGreaterThan, near, zero_u)?;
    let before = fb.binary(BinOp::ISub, near, one_u)?;
    let before = fb.select(has_before, before, zero_u)?;
    Ok([near, fb.select(odd, after, before)?])
}

/// The red, green and blue Metal reads of a texel of a converted format whose luma code and
/// filtered chroma codes are `codes` (`u32`s of the layout's bits), as `float`s
/// (`bind::ycbcr_convert`): `L` the luma term of the range, `Cb' = (Cb << u) - 512` and
/// `Cr' = (Cr << u) - 512` with `u = 10 - b`, each channel
/// `clamp((L + kb Cb' + kr Cr' + 2048) >> 12, 0, 2048) / 2048`.
fn converted_rgb(
    fb: &mut FunctionBuilder<'_>,
    t: &Types,
    planes: ConvertedPlanes,
    [y, cb, cr]: [Value; 3],
) -> BResult<[Value; 3]> {
    use crate::metal::format::YCbCrRange;
    let bits = planes.layout.bits();
    let i32_const = |fb: &mut FunctionBuilder<'_>, v: i32| -> BResult<Value> {
        let c = k32(fb, v as u32)?;
        fb.convert(ConvOp::Bitcast, c, t.i32_)
    };
    let up = k32(fb, 10 - bits)?;
    let signed = |fb: &mut FunctionBuilder<'_>, v: Value| fb.convert(ConvOp::Bitcast, v, t.i32_);
    let luma = match planes.range {
        YCbCrRange::Video => {
            // `9576 ((Y << u) - 64)`.
            let ten = fb.binary(BinOp::ShiftLeftLogical, y, up)?;
            let ten = signed(fb, ten)?;
            let sixty_four = i32_const(fb, 64)?;
            let above = fb.binary(BinOp::ISub, ten, sixty_four)?;
            let k = i32_const(fb, 9576)?;
            fb.binary(BinOp::IMul, above, k)?
        }
        YCbCrRange::Full => {
            // `256 ((32768 Y + m / 2) / m)`, `m = 2^b - 1`.
            let m = (1u32 << bits) - 1;
            let scaled = k32(fb, 32768)?;
            let scaled = fb.binary(BinOp::IMul, y, scaled)?;
            let half = k32(fb, m / 2)?;
            let scaled = fb.binary(BinOp::IAdd, scaled, half)?;
            let m = k32(fb, m)?;
            let q = fb.binary(BinOp::UDiv, scaled, m)?;
            let k = k32(fb, 256)?;
            let l = fb.binary(BinOp::IMul, q, k)?;
            signed(fb, l)?
        }
    };
    let centred = |fb: &mut FunctionBuilder<'_>, c: Value| -> BResult<Value> {
        let ten = fb.binary(BinOp::ShiftLeftLogical, c, up)?;
        let ten = signed(fb, ten)?;
        let middle = i32_const(fb, 512)?;
        fb.binary(BinOp::ISub, ten, middle)
    };
    let cb = centred(fb, cb)?;
    let cr = centred(fb, cr)?;
    let round = i32_const(fb, 2048)?;
    let twelve = i32_const(fb, 12)?;
    let low = i32_const(fb, 0)?;
    let scale = f32_value(fb, t.f32_, 1.0 / 2048.0)?;
    let mut rgb = [luma; 3];
    let coefficients = crate::bind::ycbcr_convert::coefficients(planes.range, planes.matrix);
    for (channel, (kb, kr)) in rgb.iter_mut().zip(coefficients) {
        let kb = i32_const(fb, kb)?;
        let kr = i32_const(fb, kr)?;
        let b = fb.binary(BinOp::IMul, kb, cb)?;
        let r = fb.binary(BinOp::IMul, kr, cr)?;
        let sum = fb.binary(BinOp::IAdd, luma, b)?;
        let sum = fb.binary(BinOp::IAdd, sum, r)?;
        let sum = fb.binary(BinOp::IAdd, sum, round)?;
        let v = fb.binary(BinOp::ShiftRightArithmetic, sum, twelve)?;
        let v = fb.glsl(GlslOp::SClamp, &[v, low, round])?;
        let v = fb.convert(ConvOp::ConvertSToF, v, t.f32_)?;
        *channel = fb.binary(BinOp::FMul, v, scale)?;
    }
    Ok(rgb)
}

/// The modules of the copy in that writes as `write` says, for a device of `profile`.
///
/// Err: what the verifier finds the profile lacks: `sampleRateShading`, the 8- or 16-bit storage
/// access, or for [`SampleWrite::StencilExport`] the stencil export.
pub fn own_draw(write: SampleWrite, profile: &DeviceProfile) -> Result<OwnDrawModules, Error> {
    Ok(OwnDrawModules {
        vertex: verified(triangle()?, profile)?,
        fragment: verified(sample_writes(write)?, profile)?,
    })
}

/// `module`'s words for `profile`, verified, with set 1's sampled-image array (binding 0) and
/// storage-image array (binding 1) the heap classes it declares, where it declares them.
pub(super) fn verified(module: TypedModule, profile: &DeviceProfile) -> Result<Vec<u32>, Error> {
    let mut meter = Meter::new(&Budget::default());
    crate::spirv::verify::verify(&module, profile, &mut meter)?;
    let relocatable = crate::spirv::serialize::serialize(module)?;
    let set = |slot: &ResourceSlot| match slot.kind {
        ResourceKind::Heap(HandleClass::Image(_)) => Some(1),
        ResourceKind::Heap(HandleClass::SecondPlane(_)) => Some(crate::pipeline::SECOND_PLANE_SET),
        _ => None,
    };
    // Set 1's storage-image array is its binding 1, as a compiled function's
    // (`pipeline::link`'s identity set).
    let binding = |slot: &ResourceSlot| match slot.kind {
        ResourceKind::Heap(HandleClass::Image(class)) if class.access == ImageAccess::Storage => 1,
        _ => 0,
    };
    let link = |symbol: &Symbol| match symbol {
        Symbol::DescriptorSet(slot) => set(slot),
        Symbol::Binding(slot) if set(slot).is_some() => Some(binding(slot)),
        _ => None,
    };
    Ok(crate::spirv::serialize::relocate(&relocatable, &link)?)
}

/// The heap class of the kernel's image array of `aspect`: 2D multisample sampled images, arrayed
/// where `arrayed`, unsigned for a stencil or a colour texel's bytes, float for a depth.
fn heap_kind(aspect: SampleAspect, arrayed: bool) -> ResourceKind {
    let sampled_type = match aspect.unsigned() {
        true => SampledType::Uint,
        false => SampledType::Float,
    };
    ResourceKind::Heap(HandleClass::Image(ImageHandleClass {
        dim: ImageDim::D2,
        arrayed,
        multisampled: true,
        sampled_type,
        depth_compare: false,
        access: ImageAccess::Sampled,
        format: StorageFormatClass::NotStorage,
    }))
}

/// The `float` constant `v`.
pub(super) fn f32_value(fb: &mut FunctionBuilder<'_>, f32_: TypeId, v: f32) -> BResult<Value> {
    let c = fb.module().constant(Constant::Scalar {
        ty: f32_,
        bits: ConstBits(u64::from(v.to_bits())),
    })?;
    fb.module().const_value(c)
}

/// The common types.
pub(super) struct Types {
    pub(super) u8_: TypeId,
    pub(super) u16_: TypeId,
    pub(super) u32_: TypeId,
    pub(super) u64_: TypeId,
    pub(super) i32_: TypeId,
    pub(super) f32_: TypeId,
}

pub(super) fn types(mb: &mut ModuleBuilder) -> BResult<Types> {
    let int = |width, signed| Type::Int { width, signed };
    Ok(Types {
        u8_: mb.ty(int(8, false))?,
        u16_: mb.ty(int(16, false))?,
        u32_: mb.ty(int(32, false))?,
        u64_: mb.ty(int(64, false))?,
        i32_: mb.ty(int(32, true))?,
        f32_: mb.ty(Type::Float { width: 32 })?,
    })
}

/// The block's `u32` at `offset`.
pub(super) fn word(
    fb: &mut FunctionBuilder<'_>,
    t: &Types,
    block: Value,
    offset: u32,
) -> BResult<Value> {
    let at = match offset {
        0 => block,
        offset => {
            let offset = crate::memory::roots::k64(fb, u64::from(offset))?;
            fb.binary(BinOp::IAdd, block, offset)?
        }
    };
    let place = fb.device_place_read_only(at, t.u32_)?;
    fb.load(place, aligned(4))
}

fn aligned(bytes: u32) -> MemAccess {
    MemAccess {
        aligned: Some(bytes),
        ..MemAccess::default()
    }
}

/// The `u32` lane `lane` of the unit at device address `address`.
fn lane_address(
    fb: &mut FunctionBuilder<'_>,
    t: &Types,
    address: Value,
    lane: u32,
) -> BResult<Value> {
    match lane {
        0 => Ok(address),
        lane => {
            let offset = k32(fb, 4 * lane)?;
            advance(fb, t, address, offset)
        }
    }
}

/// Stores the low `bytes` bytes, at most four, of `first`, a `u32`, at device address `to`.
fn store_low(
    fb: &mut FunctionBuilder<'_>,
    t: &Types,
    to: Value,
    first: Value,
    bytes: u32,
) -> BResult<()> {
    let ty = match bytes {
        1 => t.u8_,
        2 => t.u16_,
        _ => t.u32_,
    };
    let value = match bytes {
        1 | 2 => fb.convert(ConvOp::UConvert, first, ty)?,
        _ => first,
    };
    let to = fb.device_place(to, ty)?;
    fb.store(to, value, aligned(bytes))
}

/// The `bytes` bytes at device address `from`, at most four, as a `u32`.
fn load_low(fb: &mut FunctionBuilder<'_>, t: &Types, from: Value, bytes: u32) -> BResult<Value> {
    let ty = match bytes {
        1 => t.u8_,
        2 => t.u16_,
        _ => t.u32_,
    };
    let from = fb.device_place_read_only(from, ty)?;
    let value = fb.load(from, aligned(bytes))?;
    match bytes {
        1 | 2 => fb.convert(ConvOp::UConvert, value, t.u32_),
        _ => Ok(value),
    }
}

/// The code of an unsigned normalized depth of `steps` steps nearest `depth`, as a `u32`: exact
/// from any fetch within half a code of `c / steps`.
fn depth_code(fb: &mut FunctionBuilder<'_>, t: &Types, depth: Value, steps: f32) -> BResult<Value> {
    let scale = f32_value(fb, t.f32_, steps)?;
    let scaled = fb.binary(BinOp::FMul, depth, scale)?;
    let code = fb.glsl(GlslOp::RoundEven, &[scaled])?;
    fb.convert(ConvOp::ConvertFToU, code, t.u32_)
}

/// The block's address, from the push range.
pub(super) fn block_address(
    fb: &mut FunctionBuilder<'_>,
    push: Value,
    member: u32,
) -> BResult<Value> {
    let member = k32(fb, member)?;
    let at = fb.access_chain(push, &[member])?;
    fb.load(at, MemAccess::default())
}

/// `address + offset`, `offset` a `u32` widened.
fn advance(
    fb: &mut FunctionBuilder<'_>,
    t: &Types,
    address: Value,
    offset: Value,
) -> BResult<Value> {
    let offset = fb.convert(ConvOp::UConvert, offset, t.u64_)?;
    fb.binary(BinOp::IAdd, address, offset)
}

/// [`OwnKernel::SamplesToBytes`](super::OwnKernel::SamplesToBytes) of `aspect`, of an arrayed
/// element where `arrayed`.
pub(super) fn samples_to_bytes(aspect: SampleAspect, arrayed: bool) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let uvec3 = mb.ty(Type::Vector {
        elem: t.u32_,
        len: 3,
    })?;
    let coords = mb.ty(Type::Vector {
        elem: t.i32_,
        len: 2 + u8::from(arrayed),
    })?;
    let void = mb.ty(Type::Void)?;
    let sampled_type = match aspect.unsigned() {
        true => t.u32_,
        false => t.f32_,
    };
    let image = mb.ty(Type::Image(ImageType {
        sampled_type,
        dim: Dim::D2,
        depth: false,
        arrayed,
        multisampled: true,
        usage: ImageUsage::Sampled,
        format: crate::spv::ImageFormat::Unknown,
    }))?;
    let images = mb.ty(Type::RuntimeArray {
        elem: image,
        stride: None,
    })?;
    let heap = mb.resource(
        ResourceSlot {
            stage: Stage::Kernel,
            kind: heap_kind(aspect, arrayed),
            index: 0,
        },
        StorageClass::UniformConstant,
        images,
    )?;
    let field = mb.push_member(PushField::ArgumentTableAddress, t.u64_, 0)?;
    let push = mb.push_global()?;
    let invocation = mb.builtin(crate::spv::BuiltIn::GlobalInvocationId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let address_at = fb.device_place_read_only(block, t.u64_)?;
    let address = fb.load(address_at, aligned(8))?;
    let row = word(&mut fb, &t, block, SampleBytes::ROW_AT)?;
    let x0 = word(&mut fb, &t, block, SampleBytes::ORIGIN_AT)?;
    let y0 = word(&mut fb, &t, block, SampleBytes::ORIGIN_AT + 4)?;
    let width = word(&mut fb, &t, block, SampleBytes::WIDTH_AT)?;
    let samples = word(&mut fb, &t, block, SampleBytes::SAMPLES_AT)?;
    let index = word(&mut fb, &t, block, SampleBytes::TEXTURE_AT)?;
    let layer = match arrayed {
        true => {
            let layer = word(&mut fb, &t, block, SampleBytes::LAYER_AT)?;
            Some(fb.convert(ConvOp::Bitcast, layer, t.i32_)?)
        }
        false => None,
    };
    let invocation = fb.module().global_value(invocation)?;
    let invocation = fb.load(invocation, MemAccess::default())?;
    let i = fb.composite_extract(invocation, &[0])?;
    let y = fb.composite_extract(invocation, &[1])?;
    let units = fb.binary(BinOp::IMul, width, samples)?;
    let inside = fb.binary(BinOp::ULessThan, i, units)?;
    let heap = fb.module().global_value(heap)?;
    let arm = Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
        let x = fb.binary(BinOp::UDiv, i, samples)?;
        let s = fb.binary(BinOp::UMod, i, samples)?;
        let tx = fb.binary(BinOp::IAdd, x0, x)?;
        let ty = fb.binary(BinOp::IAdd, y0, y)?;
        let tx = fb.convert(ConvOp::Bitcast, tx, t.i32_)?;
        let ty = fb.convert(ConvOp::Bitcast, ty, t.i32_)?;
        let coord = match layer {
            Some(layer) => fb.composite_construct(coords, &[tx, ty, layer])?,
            None => fb.composite_construct(coords, &[tx, ty])?,
        };
        let s = fb.convert(ConvOp::Bitcast, s, t.i32_)?;
        let element = fb.access_chain(heap, &[index])?;
        let image = fb.load(element, MemAccess::default())?;
        let ops = ImageOperands {
            sample: Some(s),
            ..ImageOperands::default()
        };
        let texel = fb.fetch(image, coord, &ops)?;
        let first = fb.composite_extract(texel, &[0])?;
        let unit = k32(fb, aspect.unit())?;
        let line = fb.binary(BinOp::IMul, y, row)?;
        let along = fb.binary(BinOp::IMul, i, unit)?;
        let offset = fb.binary(BinOp::IAdd, line, along)?;
        let to = advance(fb, &t, address, offset)?;
        match aspect {
            SampleAspect::Stencil => store_low(fb, &t, to, first, 1)?,
            SampleAspect::Depth16 => {
                let code = depth_code(fb, &t, first, 65535.0)?;
                store_low(fb, &t, to, code, 2)?;
            }
            SampleAspect::Depth24 => {
                let code = depth_code(fb, &t, first, 16777215.0)?;
                store_low(fb, &t, to, code, 4)?;
            }
            SampleAspect::Depth32 => {
                let bits = fb.convert(ConvOp::Bitcast, first, t.u32_)?;
                store_low(fb, &t, to, bits, 4)?;
            }
            SampleAspect::Color(texel_bytes) => {
                let bytes = texel_bytes.bytes();
                store_low(fb, &t, to, first, bytes.min(4))?;
                for lane in 1..bytes / 4 {
                    let value = fb.composite_extract(texel, &[lane])?;
                    let to = lane_address(fb, &t, to, lane)?;
                    store_low(fb, &t, to, value, 4)?;
                }
            }
        }
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), inside, arm, None)?;
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(
        ExecModel::GLCompute,
        f,
        vec![ExecMode::LocalSize {
            x: SampleBytes::WORKGROUP,
            y: 1,
            z: 1,
        }],
    )?;
    mb.finalize()
}

/// The vertex stage: `VertexIndex` 0, 1 and 2 at (-1, -1), (3, -1) and (-1, 3), a triangle over
/// the whole viewport.
pub(super) fn triangle() -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let void = mb.ty(Type::Void)?;
    let vertex = mb.builtin(crate::spv::BuiltIn::VertexIndex, IoDir::Input, t.i32_)?;
    let position = mb.builtin(crate::spv::BuiltIn::Position, IoDir::Output, vec4)?;
    let mut fb = mb.function(void)?;
    let vertex = fb.module().global_value(vertex)?;
    let vertex = fb.load(vertex, MemAccess::default())?;
    let vertex = fb.convert(ConvOp::Bitcast, vertex, t.u32_)?;
    let one = k32(&mut fb, 1)?;
    let low = fb.binary(BinOp::BitwiseAnd, vertex, one)?;
    let high = fb.binary(BinOp::ShiftRightLogical, vertex, one)?;
    let four = f32_value(&mut fb, t.f32_, 4.0)?;
    let minus_one = f32_value(&mut fb, t.f32_, -1.0)?;
    let axis = |fb: &mut FunctionBuilder<'_>, bit: Value| -> BResult<Value> {
        let bit = fb.convert(ConvOp::ConvertUToF, bit, t.f32_)?;
        let far = fb.binary(BinOp::FMul, bit, four)?;
        fb.binary(BinOp::FAdd, far, minus_one)
    };
    let x = axis(&mut fb, low)?;
    let y = axis(&mut fb, high)?;
    let zero = f32_value(&mut fb, t.f32_, 0.0)?;
    let w = f32_value(&mut fb, t.f32_, 1.0)?;
    let at = fb.composite_construct(vec4, &[x, y, zero, w])?;
    let position = fb.module().global_value(position)?;
    fb.store(position, at, MemAccess::default())?;
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::Vertex, f, Vec::new())?;
    mb.finalize()
}

/// What a fragment stage of [`SampleWrite`] writes.
enum Output {
    Depth(crate::spirv::ids::GlobalId),
    Stencil(crate::spirv::ids::GlobalId),
    Bit,
    /// A colour output of four `u32` lanes, and their vector's type.
    Color(crate::spirv::ids::GlobalId, TypeId),
}

/// The fragment stage of `write`.
fn sample_writes(write: SampleWrite) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let void = mb.ty(Type::Void)?;
    let field = mb.push_member(PushField::ArgumentTableAddress, t.u64_, 0)?;
    let push = mb.push_global()?;
    let frag_coord = mb.builtin(crate::spv::BuiltIn::FragCoord, IoDir::Input, vec4)?;
    let sample_id = mb.builtin(crate::spv::BuiltIn::SampleId, IoDir::Input, t.i32_)?;
    let output = match write {
        SampleWrite::Depth16 | SampleWrite::Depth24 | SampleWrite::Depth32 => {
            Output::Depth(mb.builtin(crate::spv::BuiltIn::FragDepth, IoDir::Output, t.f32_)?)
        }
        SampleWrite::StencilExport => Output::Stencil(mb.builtin(
            crate::spv::BuiltIn::FragStencilRefEXT,
            IoDir::Output,
            t.i32_,
        )?),
        SampleWrite::StencilBit => Output::Bit,
        SampleWrite::Color(_) => {
            let lanes = mb.ty(Type::Vector {
                elem: t.u32_,
                len: 4,
            })?;
            Output::Color(mb.fixed_io(0, IoDir::Output, lanes, false)?, lanes)
        }
    };
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let address_at = fb.device_place_read_only(block, t.u64_)?;
    let address = fb.load(address_at, aligned(8))?;
    let row = word(&mut fb, &t, block, SampleBytes::ROW_AT)?;
    let x0 = word(&mut fb, &t, block, SampleBytes::ORIGIN_AT)?;
    let y0 = word(&mut fb, &t, block, SampleBytes::ORIGIN_AT + 4)?;
    let samples = word(&mut fb, &t, block, SampleBytes::SAMPLES_AT)?;
    let width = word(&mut fb, &t, block, SampleBytes::WIDTH_AT)?;
    let height = word(&mut fb, &t, block, SampleBytes::HEIGHT_AT)?;
    let coord = fb.module().global_value(frag_coord)?;
    let coord = fb.load(coord, MemAccess::default())?;
    // A sample's `FragCoord` lies in its pixel: its integer part is the pixel's.
    let fx = fb.composite_extract(coord, &[0])?;
    let fy = fb.composite_extract(coord, &[1])?;
    let x = fb.convert(ConvOp::ConvertFToU, fx, t.u32_)?;
    let y = fb.convert(ConvOp::ConvertFToU, fy, t.u32_)?;
    let s = fb.module().global_value(sample_id)?;
    let s = fb.load(s, MemAccess::default())?;
    let s = fb.convert(ConvOp::Bitcast, s, t.u32_)?;
    let rx = fb.binary(BinOp::ISub, x, x0)?;
    let ry = fb.binary(BinOp::ISub, y, y0)?;
    let unit_bytes = k32(&mut fb, write.aspect().unit())?;
    let along = fb.binary(BinOp::IMul, rx, samples)?;
    let along = fb.binary(BinOp::IAdd, along, s)?;
    let along = fb.binary(BinOp::IMul, along, unit_bytes)?;
    let line = fb.binary(BinOp::IMul, ry, row)?;
    let offset = fb.binary(BinOp::IAdd, line, along)?;
    // A helper invocation of a quad the region's edge cuts lies outside it (`rx` or `ry` past the
    // region, below its origin by wrapping): it reads the region's first unit, which it writes
    // nowhere.
    let across = fb.binary(BinOp::ULessThan, rx, width)?;
    let down = fb.binary(BinOp::ULessThan, ry, height)?;
    let inside = fb.binary(BinOp::LogicalAnd, across, down)?;
    let zero = k32(&mut fb, 0)?;
    let offset = fb.select(inside, offset, zero)?;
    let from = advance(&mut fb, &t, address, offset)?;
    let unit = load_low(&mut fb, &t, from, write.aspect().unit().min(4))?;
    let mut modes = Vec::new();
    match output {
        Output::Depth(depth) => {
            let value = match write {
                SampleWrite::Depth32 => fb.convert(ConvOp::Bitcast, unit, t.f32_)?,
                SampleWrite::Depth24 => {
                    // The `float` nearest `c / (2^24 - 1)`, with no division, whose rounding is
                    // the device's: `x = c / 2^24` is exact, and `c / (2^24 - 1)` lies past it by
                    // half a step of `x`'s `float` to one, so the nearest is the next one up.
                    let code = fb.convert(ConvOp::ConvertUToF, unit, t.f32_)?;
                    let step = f32_value(&mut fb, t.f32_, 1.0 / 16777216.0)?;
                    let below = fb.binary(BinOp::FMul, code, step)?;
                    let below = fb.convert(ConvOp::Bitcast, below, t.u32_)?;
                    let one = k32(&mut fb, 1)?;
                    let above = fb.binary(BinOp::IAdd, below, one)?;
                    let set = fb.binary(BinOp::INotEqual, unit, zero)?;
                    let bits = fb.select(set, above, zero)?;
                    fb.convert(ConvOp::Bitcast, bits, t.f32_)?
                }
                _ => {
                    let code = fb.convert(ConvOp::ConvertUToF, unit, t.f32_)?;
                    let quarter = f32_value(&mut fb, t.f32_, 0.25)?;
                    let code = fb.binary(BinOp::FAdd, code, quarter)?;
                    let steps = f32_value(&mut fb, t.f32_, 65535.0)?;
                    let value = fb.binary(BinOp::FDiv, code, steps)?;
                    let one = f32_value(&mut fb, t.f32_, 1.0)?;
                    fb.glsl(GlslOp::FMin, &[value, one])?
                }
            };
            let depth = fb.module().global_value(depth)?;
            fb.store(depth, value, MemAccess::default())?;
            modes.push(ExecMode::DepthReplacing);
        }
        Output::Stencil(stencil) => {
            let value = fb.convert(ConvOp::Bitcast, unit, t.i32_)?;
            let stencil = fb.module().global_value(stencil)?;
            fb.store(stencil, value, MemAccess::default())?;
            modes.push(ExecMode::StencilRefReplacing);
        }
        Output::Color(color, lanes) => {
            let mut values = [unit, zero, zero, zero];
            let words = write.aspect().unit() / 4;
            for lane in 1..words {
                let from = lane_address(&mut fb, &t, from, lane)?;
                values[lane as usize] = load_low(&mut fb, &t, from, 4)?;
            }
            let value = fb.composite_construct(lanes, &values)?;
            let color = fb.module().global_value(color)?;
            fb.store(color, value, MemAccess::default())?;
        }
        Output::Bit => {
            let bit = word(&mut fb, &t, block, SampleBytes::BIT_AT)?;
            let eight = k32(&mut fb, 8)?;
            let named = fb.binary(BinOp::ULessThan, bit, eight)?;
            let shifted = fb.binary(BinOp::ShiftRightLogical, unit, bit)?;
            let one = k32(&mut fb, 1)?;
            let held = fb.binary(BinOp::BitwiseAnd, shifted, one)?;
            let clear = fb.binary(BinOp::IEqual, held, zero)?;
            let kill = fb.binary(BinOp::LogicalAnd, named, clear)?;
            // Demoted, the invocation writes no sample: its fragment is discarded.
            let arm = Box::new(|fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                fb.demote()?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            fb.if_(&mut (), kill, arm, None)?;
        }
    }
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::Fragment, f, modes)?;
    mb.finalize()
}
