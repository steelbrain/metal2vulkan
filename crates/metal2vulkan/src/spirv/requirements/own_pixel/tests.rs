//! [`own_pixel_textures`] on hand-built fragment modules: the own-pixel forms, and look-alikes
//! that differ from one of them in one step.

use super::own_pixel_textures;
use crate::budget::{Budget, Meter};
use crate::pipeline::interface::{PlacedField, PushLoc};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, ResourceSlot,
    SampledType, SlotClass, SlotRef, Stage, StorageFormatClass,
};
use crate::spirv::builder::constructs::ArmEnd;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, Dim, ExecModel, GlslOp, ImageOperands, ImageQuery,
    ImageType, ImageUsage, IoDir, MemAccess, StorageClass, Type, TypedModule,
};

/// What [`saturating`] is made of: the translator's forms ([`METAL`], [`METAL_SHORT`]), or one of
/// them changed in one step.
#[derive(Clone, Copy, Debug)]
struct Saturation {
    /// The conversion alone, with none of the parts below but the mask.
    alone: bool,
    /// The NaN test: `(bits(x) & nan_mask) > 0x7f800000`.
    nan_mask: u64,
    lo: f32,
    hi: f32,
    /// The limit at or above which the maximum is selected, where it is.
    limit: Option<f32>,
    swapped: bool,
    /// The mask the converted integer passes through, where it does, a scalar for each lane.
    mask: Option<[u64; 2]>,
}

/// The conversion to 32 bits.
const METAL: Saturation = Saturation {
    alone: false,
    nan_mask: 0x7fff_ffff,
    lo: 0.0,
    hi: 4_294_967_040.0,
    limit: Some(4_294_967_296.0),
    swapped: false,
    mask: None,
};

/// The conversion to 16 bits, held in 32: the clamp gives the maximum, 65535, itself.
const METAL_SHORT: Saturation = Saturation {
    hi: 65_535.996,
    limit: None,
    mask: Some([0xffff; 2]),
    ..METAL
};

/// The conversion of the fragment's own position (`PixelToInt`): the truncation alone.
const PIXEL: Saturation = Saturation {
    alone: true,
    ..METAL
};

/// The types [`saturating`] converts between: a float of `lanes` lanes, and an unsigned one.
#[derive(Clone, Copy)]
struct Types {
    f32_: TypeId,
    float: TypeId,
    u32_: TypeId,
    uint: TypeId,
    lanes: usize,
}

fn scalar(f: &mut FunctionBuilder<'_>, ty: TypeId, bits: u64) -> Value {
    let c = f
        .module()
        .constant(Constant::Scalar {
            ty,
            bits: ConstBits(bits),
        })
        .expect("constant");
    f.module().const_value(c).expect("value")
}

/// The constant of type `ty` (of scalar `elem`) holding `bits`: a scalar where `bits` is one.
fn splat(f: &mut FunctionBuilder<'_>, ty: TypeId, elem: TypeId, bits: &[u64]) -> Value {
    if let [one] = bits {
        return scalar(f, elem, *one);
    }
    let parts: Vec<_> = bits
        .iter()
        .map(|&b| {
            f.module()
                .constant(Constant::Scalar {
                    ty: elem,
                    bits: ConstBits(b),
                })
                .expect("part")
        })
        .collect();
    let c = f
        .module()
        .constant(Constant::Composite {
            ty,
            parts: parts.into(),
        })
        .expect("composite");
    f.module().const_value(c).expect("value")
}

/// Metal's saturating conversion of the float `x` to unsigned as `lower::arith::math` lowers it,
/// of the parts `how` states: `NClamp` into `[0, largest float below 2^32]`, `OpConvertFToU`, the
/// maximum where `x >= 2^32`, and 0 where `x` is a NaN, or the conversion alone; then the mask of
/// a narrower result.
fn saturating(f: &mut FunctionBuilder<'_>, x: Value, t: Types, how: Saturation) -> Value {
    let floats = |f: &mut FunctionBuilder<'_>, v: f32| {
        splat(f, t.float, t.f32_, &vec![u64::from(v.to_bits()); t.lanes])
    };
    let uints = |f: &mut FunctionBuilder<'_>, v: u64| splat(f, t.uint, t.u32_, &vec![v; t.lanes]);
    if how.alone {
        let r = f.convert(ConvOp::ConvertFToU, x, t.uint).expect("convert");
        return masked(f, r, t, how.mask);
    }
    let lo = floats(f, how.lo);
    let hi = floats(f, how.hi);
    let clamped = f.glsl(GlslOp::NClamp, &[x, lo, hi]).expect("clamp");
    let r = f
        .convert(ConvOp::ConvertFToU, clamped, t.uint)
        .expect("convert");
    let r = match how.limit {
        Some(limit) => {
            let limit = floats(f, limit);
            let over = f
                .binary(BinOp::FOrdGreaterThanEqual, x, limit)
                .expect("over");
            let max = uints(f, 0xffff_ffff);
            f.select(over, max, r).expect("saturate")
        }
        None => r,
    };
    let b = f.convert(ConvOp::Bitcast, x, t.uint).expect("bits");
    let mask = uints(f, how.nan_mask);
    let infinity = uints(f, 0x7f80_0000);
    let m = f.binary(BinOp::BitwiseAnd, b, mask).expect("magnitude");
    let nan = f.binary(BinOp::UGreaterThan, m, infinity).expect("nan");
    let zeros = uints(f, 0);
    let r = match how.swapped {
        false => f.select(nan, zeros, r).expect("nan select"),
        true => f.select(nan, r, zeros).expect("nan select"),
    };
    masked(f, r, t, how.mask)
}

/// `r` through `mask`, where there is one.
fn masked(f: &mut FunctionBuilder<'_>, r: Value, t: Types, mask: Option<[u64; 2]>) -> Value {
    match mask {
        Some(mask) => {
            let mask = splat(
                f,
                t.uint,
                t.u32_,
                mask.get(..t.lanes).expect("a lane's mask"),
            );
            f.binary(BinOp::BitwiseAnd, r, mask).expect("mask")
        }
        None => r,
    }
}

/// How [`identity_module`] uses slot 0's resource ID beside its fetch at the fragment's own pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Identity {
    /// Only the fetch.
    Fetch,
    /// The ID stored to a private variable too.
    Stored,
    /// Its low word plus one indexes the array too, a fetch at the pixel of another element.
    NextElement,
    /// Its low word loaded through an access chain into its member's words, which indexes the
    /// array for the fetch.
    Within,
    /// Folded with the tail's test as `lower::push::fold_never_pushed` folds it:
    /// `select(test, null, id)`, whose low word indexes the array for the fetch.
    Folded,
    /// The same with the arms the other way round: `select(test, id, null)`.
    FoldedSwapped,
    /// Selected with a constant that is not the Null constant: `select(test, (1, 0), id)`, which
    /// may index element 1, another texture's.
    FoldedOther,
    /// Selected with slot 1's resource ID: `select(test, id1, id)`.
    FoldedTwo,
    /// Folded twice: `select(test, null, select(test, null, id))`.
    FoldedTwice,
    /// Merged with the Null constant by a phi on the tail's test.
    Phi,
    /// Folded as [`Identity::Folded`], and the coordinate selected on the tail's test too:
    /// `select(test, (0, 0), coordinate)`.
    TailInCoordinate,
}

/// Texture slot `index` of the fragment stage.
fn texture_slot(index: u32) -> SlotRef {
    SlotRef {
        stage: Stage::Fragment,
        class: SlotClass::Texture,
        index,
    }
}

/// A fragment that, as the identity domains lower it, fetches texture slot 0 at the fragment's own
/// pixel (Metal's saturating `uint2(FragCoord.xy)`, [`METAL`], or as `conversion` states it) through
/// its element of a set-1 image array, at
/// the low word of the resource ID its push member (`PushField::SlotGuestBase`) holds, and only
/// queries the size of slot 1's element; slot 0's ID used as `how` says.
fn identity_module(how: Identity, conversion: Saturation) -> TypedModule {
    let mut b = ModuleBuilder::new();
    let u32_ = b
        .ty(Type::Int {
            width: 32,
            signed: false,
        })
        .expect("uint");
    let f32_ = b.ty(Type::Float { width: 32 }).expect("float");
    let vec2 = b.ty(Type::Vector { elem: f32_, len: 2 }).expect("vec2");
    let vec4 = b.ty(Type::Vector { elem: f32_, len: 4 }).expect("vec4");
    let uvec2 = b.ty(Type::Vector { elem: u32_, len: 2 }).expect("uvec2");
    let image = b
        .ty(Type::Image(ImageType {
            sampled_type: f32_,
            dim: Dim::D2,
            depth: false,
            arrayed: false,
            multisampled: false,
            usage: ImageUsage::Sampled,
            format: crate::spv::ImageFormat::Unknown,
        }))
        .expect("image");
    let images = b
        .ty(Type::RuntimeArray {
            elem: image,
            stride: None,
        })
        .expect("images");
    let class = ImageHandleClass {
        dim: ImageDim::D2,
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access: ImageAccess::Sampled,
        format: StorageFormatClass::NotStorage,
    };
    let array = b
        .resource(
            ResourceSlot {
                stage: Stage::Fragment,
                kind: ResourceKind::Heap(HandleClass::Image(class)),
                index: 0,
            },
            StorageClass::UniformConstant,
            images,
        )
        .expect("array");
    for (slot, offset) in [(0, 0), (1, 8)] {
        b.push_member(PushField::SlotGuestBase(texture_slot(slot)), uvec2, offset)
            .expect("member");
    }
    // The tail, member 2, past a hole (`lower::push`'s module docs).
    b.push_member(PushField::TailWord, u32_, 44)
        .expect("tail word");
    let push = b.push_global().expect("push block");
    let private = b
        .plain_global(StorageClass::Private, uvec2, None)
        .expect("private");
    let frag_coord = b
        .builtin(crate::spv::BuiltIn::FragCoord, IoDir::Input, vec4)
        .expect("FragCoord");
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("main");
    let array = f.module().global_value(array).expect("array");
    let push = f.module().global_value(push).expect("push");
    let private = f.module().global_value(private).expect("private");
    let fc = f.module().global_value(frag_coord).expect("FragCoord");
    let zero = scalar(&mut f, u32_, 0);
    let one = scalar(&mut f, u32_, 1);
    // Slot `slot`'s resource ID, as `lower::texture`'s `identity_id` reads it.
    let id = |f: &mut FunctionBuilder<'_>, slot: u64| {
        let member = scalar(f, u32_, slot);
        let p = f.access_chain(push, &[member]).expect("member");
        f.load(p, MemAccess::default()).expect("id")
    };
    let low_word =
        |f: &mut FunctionBuilder<'_>, id: Value| f.composite_extract(id, &[0]).expect("low word");
    let element = |f: &mut FunctionBuilder<'_>, low: Value| {
        let p = f.access_chain(array, &[low]).expect("element");
        f.load(p, MemAccess::default()).expect("image")
    };
    let id0 = id(&mut f, 0);
    let id1 = id(&mut f, 1);
    // The tail's test, as `lower::push::tail_never_pushed` makes it of the tail word.
    let member = scalar(&mut f, u32_, 2);
    let p = f.access_chain(push, &[member]).expect("tail");
    let tail = f.load(p, MemAccess::default()).expect("tail word");
    let never = f.binary(BinOp::INotEqual, tail, zero).expect("tail's test");
    let null = f
        .module()
        .constant(Constant::Null { ty: uvec2 })
        .expect("null");
    let null = f.module().const_value(null).expect("null value");
    let id0 = match how {
        Identity::Folded | Identity::TailInCoordinate => f.select(never, null, id0).expect("fold"),
        Identity::FoldedSwapped => f.select(never, id0, null).expect("fold"),
        Identity::FoldedOther => {
            let other = splat(&mut f, uvec2, u32_, &[1, 0]);
            f.select(never, other, id0).expect("select")
        }
        Identity::FoldedTwo => f.select(never, id1, id0).expect("select"),
        Identity::FoldedTwice => {
            let once = f.select(never, null, id0).expect("fold");
            f.select(never, null, once).expect("fold again")
        }
        Identity::Phi => {
            let merged = f
                .if_(
                    &mut (),
                    never,
                    Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![null]))),
                    Some(Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![id0])))),
                )
                .expect("if");
            *merged.0.first().expect("phi")
        }
        Identity::Fetch | Identity::Stored | Identity::NextElement | Identity::Within => id0,
    };
    let mut low0 = low_word(&mut f, id0);
    if how == Identity::Within {
        let p = f
            .access_chain(push, &[zero, zero])
            .expect("low word's pointer");
        low0 = f.load(p, MemAccess::default()).expect("low word");
    }
    let img = element(&mut f, low0);
    let low1 = low_word(&mut f, id1);
    let other = element(&mut f, low1);
    f.query(ImageQuery::SizeLod(zero), other).expect("size");
    let position = f.load(fc, MemAccess::default()).expect("position");
    let xy = f.vector_shuffle(position, position, &[0, 1]).expect("xy");
    let pair = Types {
        f32_,
        float: vec2,
        u32_,
        uint: uvec2,
        lanes: 2,
    };
    let mut coord = saturating(&mut f, xy, pair, conversion);
    if how == Identity::TailInCoordinate {
        let zeros = splat(&mut f, uvec2, u32_, &[0, 0]);
        coord = f.select(never, zeros, coord).expect("coordinate select");
    }
    let ops = ImageOperands {
        lod: Some(zero),
        ..ImageOperands::default()
    };
    f.fetch(img, coord, &ops).expect("fetch");
    match how {
        Identity::Fetch
        | Identity::Within
        | Identity::Folded
        | Identity::FoldedSwapped
        | Identity::FoldedOther
        | Identity::FoldedTwo
        | Identity::FoldedTwice
        | Identity::Phi
        | Identity::TailInCoordinate => {}
        Identity::Stored => f.store(private, id0, MemAccess::default()).expect("store"),
        Identity::NextElement => {
            let next = f.binary(BinOp::IAdd, low0, one).expect("next");
            let next = element(&mut f, next);
            f.fetch(next, coord, &ops).expect("next fetch");
        }
    }
    f.ret(None).expect("ret");
    let main = f.finish().expect("finish");
    b.entry(ExecModel::Fragment, main, Vec::new())
        .expect("entry");
    b.finalize().expect("finalize")
}

/// Under the identity domains a slot's element of a set-1 image array, at the low word of the
/// resource ID its push member holds, is a binding of the slot: a fetch through it at the
/// fragment's own pixel qualifies, and slot 1, whose element only answers its size, reads no
/// texel. So does the ID folded with the tail's test (`lower::push::fold_never_pushed`), the
/// Null constant on either arm. Slot 0's ID going anywhere else leaves slot 0 out: stored, its
/// low word in arithmetic that indexes another element, its low word loaded through an access
/// chain into its member, selected with another constant, folded twice, or merged by a phi; a
/// select of slot 1's ID and slot 0's leaves both out; and a fold that is right leaves slot 0 out
/// where the coordinate is selected on the tail's test too. So does a slot whose ID the stage
/// reads from its parameter block, or whose levels a run of the array holds
/// (`PushField::TextureLevelBase`), whose reads take no binding the analysis follows.
#[test]
fn under_the_identity_domains_a_slots_element_is_its_binding() {
    let level_base = PlacedField {
        field: PushField::TextureLevelBase(texture_slot(0)),
        loc: PushLoc::Push { offset: 16 },
        size: 4,
    };
    let in_table = PlacedField {
        field: PushField::SlotGuestBase(texture_slot(0)),
        loc: PushLoc::ArgumentTable { offset: 0 },
        size: 8,
    };
    for (how, placed, want) in [
        (Identity::Fetch, &[][..], &[0, 1][..]),
        (Identity::Stored, &[][..], &[1][..]),
        (Identity::NextElement, &[][..], &[1][..]),
        (Identity::Within, &[][..], &[1][..]),
        (Identity::Folded, &[][..], &[0, 1][..]),
        (Identity::FoldedSwapped, &[][..], &[0, 1][..]),
        (Identity::FoldedOther, &[][..], &[1][..]),
        (Identity::FoldedTwo, &[][..], &[][..]),
        (Identity::FoldedTwice, &[][..], &[1][..]),
        (Identity::Phi, &[][..], &[1][..]),
        (Identity::TailInCoordinate, &[][..], &[1][..]),
        (Identity::Fetch, &[level_base][..], &[1][..]),
        (Identity::Fetch, &[in_table][..], &[1][..]),
    ] {
        let mut meter = Meter::new(&Budget::default());
        let slots =
            own_pixel_textures(&identity_module(how, METAL), placed, &mut meter).expect("analysis");
        assert_eq!(meter.ledger(), 0, "{how:?}: every charge released");
        assert_eq!(slots, want, "{how:?} {placed:?}");
    }
}

/// A coordinate converted to 16 bits (`ushort2(FragCoord.xy)`) is the fragment's own pixel as one
/// converted to 32 bits is: the clamp below `2^16` changes no pixel's coordinate, nor does a mask
/// whose low 16 bits are ones, whatever else it holds, after either conversion, or after the
/// truncation alone. A clamp at 255 or at 65534, a mask that drops one of the low 16 bits on
/// either axis, a lower bound of 1, a maximum selected from 255 up, a NaN test that takes a
/// negative number for one, and its select's arms the other way round each leave the slot out.
#[test]
fn a_coordinate_of_sixteen_bits_or_more_is_the_fragments_own_pixel() {
    let short = METAL_SHORT;
    for (conversion, own) in [
        (METAL, true),
        (short, true),
        (PIXEL, true),
        (
            Saturation {
                mask: Some([0xffff; 2]),
                ..PIXEL
            },
            true,
        ),
        (
            Saturation {
                mask: Some([0xff; 2]),
                ..PIXEL
            },
            false,
        ),
        (
            Saturation {
                mask: None,
                ..short
            },
            true,
        ),
        (
            Saturation {
                mask: Some([0xffff; 2]),
                ..METAL
            },
            true,
        ),
        (
            Saturation {
                mask: Some([0xffff_ffff, 0x1_ffff]),
                ..METAL
            },
            true,
        ),
        (
            Saturation {
                hi: 65_535.0,
                ..short
            },
            true,
        ),
        (
            Saturation {
                hi: 65_534.0,
                ..short
            },
            false,
        ),
        (Saturation { hi: 255.0, ..short }, false),
        (
            Saturation {
                hi: 255.0,
                mask: Some([0xff; 2]),
                ..short
            },
            false,
        ),
        (
            Saturation {
                mask: Some([0xff; 2]),
                ..short
            },
            false,
        ),
        (
            Saturation {
                mask: Some([0xffff, 0x7fff]),
                ..short
            },
            false,
        ),
        (
            Saturation {
                mask: Some([0xffff_fffe, 0xffff]),
                ..METAL
            },
            false,
        ),
        (Saturation { lo: 1.0, ..short }, false),
        (
            Saturation {
                limit: Some(255.0),
                ..METAL
            },
            false,
        ),
        (
            Saturation {
                nan_mask: 0xffff_ffff,
                ..short
            },
            false,
        ),
        (
            Saturation {
                swapped: true,
                ..short
            },
            false,
        ),
    ] {
        let mut meter = Meter::new(&Budget::default());
        let module = identity_module(Identity::Fetch, conversion);
        let slots = own_pixel_textures(&module, &[], &mut meter).expect("analysis");
        assert_eq!(meter.ledger(), 0, "{conversion:?}: every charge released");
        let want = if own { &[0, 1][..] } else { &[1][..] };
        assert_eq!(slots, want, "{conversion:?}");
    }
}
