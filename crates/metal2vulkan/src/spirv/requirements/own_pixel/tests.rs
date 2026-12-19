//! [`own_pixel_textures`] on hand-built fragment modules: the own-pixel forms, and look-alikes
//! that differ from one of them in one step.

use super::{own_pixel_textures, stage_pixel_reads, StagePixelReads};
use crate::budget::{Budget, Meter};
use crate::metal::sampler::SamplerWord;
use crate::metal::SamplerAddressMode;
use crate::pipeline::interface::{BoundedPixelRead, PlacedField, PushLoc};
use crate::pipeline::sym::{
    CombinedSampler, HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField,
    ResourceKind, ResourceSlot, SampledType, SamplerRef, SlotClass, SlotRef, Stage,
    StorageFormatClass,
};
use crate::spirv::builder::constructs::ArmEnd;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, Dim, ExecModel, GlslOp, ImageOperands, ImageQuery,
    ImageType, ImageUsage, IoDir, MemAccess, StorageClass, Type, TypedModule,
};

/// How [`saturating`] differs from the translator's form ([`METAL`]).
#[derive(Clone, Copy, Debug)]
struct Saturation {
    /// The NaN test: `(bits(x) & nan_mask) > 0x7f800000`.
    nan_mask: u64,
    lo: f32,
    hi: f32,
    limit: f32,
    swapped: bool,
}

const METAL: Saturation = Saturation {
    nan_mask: 0x7fff_ffff,
    lo: 0.0,
    hi: 4_294_967_040.0,
    limit: 4_294_967_296.0,
    swapped: false,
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
/// but as `how` differs: `NClamp` into `[0, largest float below 2^32]`, `OpConvertFToU`, the
/// maximum where `x >= 2^32`, and 0 where `x` is a NaN.
fn saturating(f: &mut FunctionBuilder<'_>, x: Value, t: Types, how: Saturation) -> Value {
    let floats = |f: &mut FunctionBuilder<'_>, v: f32| {
        splat(f, t.float, t.f32_, &vec![u64::from(v.to_bits()); t.lanes])
    };
    let uints = |f: &mut FunctionBuilder<'_>, v: u64| splat(f, t.uint, t.u32_, &vec![v; t.lanes]);
    let lo = floats(f, how.lo);
    let hi = floats(f, how.hi);
    let clamped = f.glsl(GlslOp::NClamp, &[x, lo, hi]).expect("clamp");
    let r = f
        .convert(ConvOp::ConvertFToU, clamped, t.uint)
        .expect("convert");
    let limit = floats(f, how.limit);
    let over = f
        .binary(BinOp::FOrdGreaterThanEqual, x, limit)
        .expect("over");
    let max = uints(f, 0xffff_ffff);
    let r = f.select(over, max, r).expect("saturate");
    let b = f.convert(ConvOp::Bitcast, x, t.uint).expect("bits");
    let mask = uints(f, how.nan_mask);
    let infinity = uints(f, 0x7f80_0000);
    let m = f.binary(BinOp::BitwiseAnd, b, mask).expect("magnitude");
    let nan = f.binary(BinOp::UGreaterThan, m, infinity).expect("nan");
    let zeros = uints(f, 0);
    match how.swapped {
        false => f.select(nan, zeros, r).expect("nan select"),
        true => f.select(nan, r, zeros).expect("nan select"),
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
/// pixel (Metal's saturating `uint2(FragCoord.xy)`) through its element of a set-1 image array, at
/// the low word of the resource ID its push member (`PushField::SlotGuestBase`) holds, and only
/// queries the size of slot 1's element; slot 0's ID used as `how` says.
fn identity_module(how: Identity) -> TypedModule {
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
    let mut coord = saturating(&mut f, xy, pair, METAL);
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
            own_pixel_textures(&identity_module(how), placed, &mut meter).expect("analysis");
        assert_eq!(meter.ledger(), 0, "{how:?}: every charge released");
        assert_eq!(slots, want, "{how:?} {placed:?}");
    }
}

#[derive(Clone, Copy, Debug)]
enum BoundedCase {
    OffsetFetch,
    ExplicitSampleNormConstexpr,
    ImplicitSampleNormRuntimeSampler,
    PairScaledMatchingSampler,
    PairScaledMismatchedSampler,
    RepeatConstexprRejected,
    ScaledCoordRejected,
    WrongSlotSizeRejected,
    SafeUvClampAccepted,
    ArbitraryUvClampRejected,
    TooLargeOffsetRejected,
}

fn bounded_module(case: BoundedCase) -> TypedModule {
    const BASE_WORDS: u64 = 34901797601036873;
    const CLAMP_WORDS: [u64; 2] = [(BASE_WORDS & !0x1ff) | 1 | (1 << 3) | (1 << 6), 0];
    const REPEAT_WORDS: [u64; 2] = [(BASE_WORDS & !0x1ff) | 2 | (2 << 3) | (2 << 6), 0];
    assert_eq!(
        SamplerRef::Constexpr(CLAMP_WORDS).constexpr_address_modes(),
        Some([SamplerAddressMode::ClampToEdge; 3])
    );
    assert_eq!(
        SamplerRef::Constexpr(REPEAT_WORDS).constexpr_address_modes(),
        Some([SamplerAddressMode::Repeat; 3])
    );

    let mut b = ModuleBuilder::new();
    let u32_ = b
        .ty(Type::Int {
            width: 32,
            signed: false,
        })
        .expect("uint");
    let i32_ = b
        .ty(Type::Int {
            width: 32,
            signed: true,
        })
        .expect("int");
    let f32_ = b.ty(Type::Float { width: 32 }).expect("float");
    let vec2 = b.ty(Type::Vector { elem: f32_, len: 2 }).expect("vec2");
    let vec4 = b.ty(Type::Vector { elem: f32_, len: 4 }).expect("vec4");
    let uvec2 = b.ty(Type::Vector { elem: u32_, len: 2 }).expect("uvec2");
    let ivec2 = b.ty(Type::Vector { elem: i32_, len: 2 }).expect("ivec2");
    let bool_ = b.ty(Type::Bool).expect("bool");
    let bvec2 = b.ty(Type::Vector { elem: bool_, len: 2 }).expect("bvec2");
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
    let sampler_ty = b.ty(Type::Sampler).expect("sampler");
    let samplers_ty = b
        .ty(Type::RuntimeArray {
            elem: sampler_ty,
            stride: None,
        })
        .expect("samplers");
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
    let sampler_array = b
        .resource(
            ResourceSlot {
                stage: Stage::Fragment,
                kind: ResourceKind::Heap(HandleClass::Sampler {
                    compare: false,
                    integer: false,
                }),
                index: 1,
            },
            StorageClass::UniformConstant,
            samplers_ty,
        )
        .expect("sampler array");

    // Push members: 0 = texture 0 id, 1 = texture 1 id, 2 = sampler 2 id, 3 = sampler 5 id, 4 = constexpr.
    b.push_member(PushField::SlotGuestBase(texture_slot(0)), uvec2, 0)
        .expect("tex 0");
    b.push_member(PushField::SlotGuestBase(texture_slot(1)), uvec2, 8)
        .expect("tex 1");
    b.push_member(
        PushField::SlotGuestBase(SlotRef {
            stage: Stage::Fragment,
            class: SlotClass::Sampler,
            index: 2,
        }),
        uvec2,
        16,
    )
    .expect("samp 2");
    b.push_member(
        PushField::SlotGuestBase(SlotRef {
            stage: Stage::Fragment,
            class: SlotClass::Sampler,
            index: 5,
        }),
        uvec2,
        24,
    )
    .expect("samp 5");
    let ce_ref = match case {
        BoundedCase::RepeatConstexprRejected => SamplerRef::Constexpr(REPEAT_WORDS),
        _ => SamplerRef::Constexpr(CLAMP_WORDS),
    };
    b.push_member(
        PushField::ConstexprSampler(CombinedSampler::new(ce_ref, false, false)),
        u32_,
        32,
    )
    .expect("constexpr");
    let push = b.push_global().expect("push");
    let frag_coord = b
        .builtin(crate::spv::BuiltIn::FragCoord, IoDir::Input, vec4)
        .expect("FragCoord");
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("main");
    let array = f.module().global_value(array).expect("array");
    let sampler_array = f
        .module()
        .global_value(sampler_array)
        .expect("sampler_array");
    let push = f.module().global_value(push).expect("push");
    let fc = f.module().global_value(frag_coord).expect("fc");
    let uzero = scalar(&mut f, u32_, 0);
    let m0 = scalar(&mut f, u32_, 0);
    let m1 = scalar(&mut f, u32_, 1);
    let m2 = scalar(&mut f, u32_, 2);
    let m3 = scalar(&mut f, u32_, 3);
    let m4 = scalar(&mut f, u32_, 4);

    let load_push = |f: &mut FunctionBuilder<'_>, m: Value| {
        let p = f.access_chain(push, &[m]).expect("member");
        f.load(p, MemAccess::default()).expect("load")
    };
    let load_img = |f: &mut FunctionBuilder<'_>, m: Value| {
        let id = load_push(f, m);
        let low = f.composite_extract(id, &[0]).expect("low");
        let p = f.access_chain(array, &[low]).expect("img elem");
        f.load(p, MemAccess::default()).expect("img")
    };
    let load_samp_slot = |f: &mut FunctionBuilder<'_>, m: Value| {
        let id = load_push(f, m);
        let low = f.composite_extract(id, &[0]).expect("low");
        let p = f.access_chain(sampler_array, &[low]).expect("samp elem");
        (id, f.load(p, MemAccess::default()).expect("samp"))
    };
    let load_constexpr_samp = |f: &mut FunctionBuilder<'_>| {
        let idx = load_push(f, m4);
        let p = f.access_chain(sampler_array, &[idx]).expect("ce elem");
        f.load(p, MemAccess::default()).expect("ce samp")
    };

    let img0 = load_img(&mut f, m0);
    let img1 = load_img(&mut f, m1);
    let size0_u = f.query(ImageQuery::SizeLod(uzero), img0).expect("size0");
    let size0_f = f.convert(ConvOp::ConvertUToF, size0_u, vec2).expect("fsize0");
    let size1_u = f.query(ImageQuery::SizeLod(uzero), img1).expect("size1");
    let size1_f = f.convert(ConvOp::ConvertUToF, size1_u, vec2).expect("fsize1");
    let position = f.load(fc, MemAccess::default()).expect("pos");
    let xy = f.vector_shuffle(position, position, &[0, 1]).expect("xy");

    let fpair = Types {
        f32_,
        float: vec2,
        u32_,
        uint: uvec2,
        lanes: 2,
    };
    let zero_f = scalar(&mut f, f32_, 0);
    let one_f = scalar(&mut f, f32_, u64::from(1.0f32.to_bits()));
    let ones_f = splat(&mut f, vec2, f32_, &[u64::from(1.0f32.to_bits()); 2]);
    let zeros_f = splat(&mut f, vec2, f32_, &[0; 2]);

    match case {
        BoundedCase::OffsetFetch => {
            let base_i = saturating(&mut f, xy, fpair, METAL);
            let add_xy = splat(
                &mut f,
                ivec2,
                i32_,
                &[u64::from((-3i32) as u32), u64::from(2i32 as u32)],
            );
            let shifted = f.binary(BinOp::IAdd, base_i, add_xy).expect("iadd");
            let off_const = splat(
                &mut f,
                ivec2,
                i32_,
                &[u64::from((-1i32) as u32), u64::from(1i32 as u32)],
            );
            let ops = ImageOperands {
                lod: Some(uzero),
                const_offset: Some(off_const),
                ..ImageOperands::default()
            };
            f.fetch(img0, shifted, &ops).expect("fetch");
        }
        BoundedCase::ExplicitSampleNormConstexpr
        | BoundedCase::RepeatConstexprRejected => {
            let off = splat(
                &mut f,
                vec2,
                f32_,
                &[
                    u64::from(2.0f32.to_bits()),
                    u64::from((-4.0f32).to_bits()),
                ],
            );
            let shifted = f.binary(BinOp::FAdd, xy, off).expect("fadd");
            let uv = f.binary(BinOp::FDiv, shifted, size0_f).expect("div");
            let samp = load_constexpr_samp(&mut f);
            let si = f.sampled_image(img0, samp).expect("si");
            let ops = ImageOperands {
                lod: Some(zero_f),
                ..ImageOperands::default()
            };
            f.sample(si, uv, None, false, &ops).expect("sample");
        }
        BoundedCase::ImplicitSampleNormRuntimeSampler => {
            let uv = f.binary(BinOp::FDiv, xy, size0_f).expect("div");
            let (_, samp) = load_samp_slot(&mut f, m3);
            let si = f.sampled_image(img0, samp).expect("si");
            f.sample(si, uv, None, false, &ImageOperands::default())
                .expect("sample");
        }
        BoundedCase::PairScaledMatchingSampler
        | BoundedCase::PairScaledMismatchedSampler => {
            let (id2, samp2) = load_samp_slot(&mut f, m2);
            let (_, samp5) = load_samp_slot(&mut f, m3);
            let word = f.composite_extract(id2, &[1]).expect("word");
            let px_bit = scalar(&mut f, u32_, u64::from(SamplerWord::PIXEL_COORDINATES));
            let masked = f.binary(BinOp::BitwiseAnd, word, px_bit).expect("and");
            let cond = f.binary(BinOp::IEqual, masked, px_bit).expect("eq");
            let inv = f.binary(BinOp::FDiv, ones_f, size0_f).expect("inv");
            let cond_v = f
                .composite_construct(bvec2, &[cond, cond])
                .expect("condv");
            let factor = f.select(cond_v, inv, ones_f).expect("factor");
            let off = splat(&mut f, vec2, f32_, &[u64::from(3.0f32.to_bits()); 2]);
            let shifted = f.binary(BinOp::FAdd, xy, off).expect("fadd");
            let uv = f.binary(BinOp::FMul, shifted, factor).expect("mul");
            let chosen = match case {
                BoundedCase::PairScaledMatchingSampler => samp2,
                _ => samp5,
            };
            let si = f.sampled_image(img0, chosen).expect("si");
            let ops = ImageOperands {
                lod: Some(zero_f),
                ..ImageOperands::default()
            };
            f.sample(si, uv, None, false, &ops).expect("sample");
        }
        BoundedCase::ScaledCoordRejected => {
            let two = splat(&mut f, vec2, f32_, &[u64::from(2.0f32.to_bits()); 2]);
            let scaled = f.binary(BinOp::FMul, xy, two).expect("mul");
            let uv = f.binary(BinOp::FDiv, scaled, size0_f).expect("div");
            let samp = load_constexpr_samp(&mut f);
            let si = f.sampled_image(img0, samp).expect("si");
            let ops = ImageOperands {
                lod: Some(zero_f),
                ..ImageOperands::default()
            };
            f.sample(si, uv, None, false, &ops).expect("sample");
        }
        BoundedCase::WrongSlotSizeRejected => {
            let uv = f.binary(BinOp::FDiv, xy, size1_f).expect("div");
            let samp = load_constexpr_samp(&mut f);
            let si = f.sampled_image(img0, samp).expect("si");
            let ops = ImageOperands {
                lod: Some(zero_f),
                ..ImageOperands::default()
            };
            f.sample(si, uv, None, false, &ops).expect("sample");
        }
        BoundedCase::SafeUvClampAccepted => {
            let half = splat(&mut f, vec2, f32_, &[u64::from(0.5f32.to_bits()); 2]);
            let half_px = f.binary(BinOp::FDiv, half, size0_f).expect("half_px");
            let upper = f.binary(BinOp::FSub, ones_f, half_px).expect("upper");
            let uv = f.binary(BinOp::FDiv, xy, size0_f).expect("uv");
            let clamped = f.glsl(GlslOp::FClamp, &[uv, half_px, upper]).expect("clamp");
            let samp = load_constexpr_samp(&mut f);
            let si = f.sampled_image(img0, samp).expect("si");
            let ops = ImageOperands {
                lod: Some(zero_f),
                ..ImageOperands::default()
            };
            f.sample(si, clamped, None, false, &ops).expect("sample");
        }
        BoundedCase::ArbitraryUvClampRejected => {
            let lo = splat(&mut f, vec2, f32_, &[u64::from(0.25f32.to_bits()); 2]);
            let hi = splat(&mut f, vec2, f32_, &[u64::from(0.75f32.to_bits()); 2]);
            let uv = f.binary(BinOp::FDiv, xy, size0_f).expect("uv");
            let clamped = f.glsl(GlslOp::FClamp, &[uv, lo, hi]).expect("clamp");
            let samp = load_constexpr_samp(&mut f);
            let si = f.sampled_image(img0, samp).expect("si");
            let ops = ImageOperands {
                lod: Some(zero_f),
                ..ImageOperands::default()
            };
            f.sample(si, clamped, None, false, &ops).expect("sample");
            let _ = (zeros_f, one_f);
        }
        BoundedCase::TooLargeOffsetRejected => {
            let big = splat(&mut f, vec2, f32_, &[u64::from(100.0f32.to_bits()); 2]);
            let shifted = f.binary(BinOp::FAdd, xy, big).expect("add");
            let uv = f.binary(BinOp::FDiv, shifted, size0_f).expect("div");
            let samp = load_constexpr_samp(&mut f);
            let si = f.sampled_image(img0, samp).expect("si");
            let ops = ImageOperands {
                lod: Some(zero_f),
                ..ImageOperands::default()
            };
            f.sample(si, uv, None, false, &ops).expect("sample");
        }
    }

    let _ = (zeros_f, one_f, size1_f);
    f.ret(None).expect("ret");
    let main = f.finish().expect("finish");
    b.entry(ExecModel::Fragment, main, Vec::new())
        .expect("entry");
    b.finalize().expect("finalize")
}

#[test]
fn bounded_pixel_reads_analyzes_sampled_and_offset_reads_and_rejects_unsafe_forms() {
    for (case, want_bounded) in [
        (
            BoundedCase::OffsetFetch,
            vec![BoundedPixelRead::new(0, [5, 4], true, false, 0, 0)],
        ),
        (
            BoundedCase::ExplicitSampleNormConstexpr,
            vec![BoundedPixelRead::new(0, [4, 6], true, true, 0, 0)],
        ),
        (
            BoundedCase::ImplicitSampleNormRuntimeSampler,
            vec![BoundedPixelRead::new(0, [2, 2], false, true, 1 << 5, 0)],
        ),
        (
            BoundedCase::PairScaledMatchingSampler,
            vec![BoundedPixelRead::new(
                0,
                [5, 5],
                true,
                true,
                1 << 2,
                1 << 2,
            )],
        ),
        (BoundedCase::PairScaledMismatchedSampler, vec![]),
        (BoundedCase::RepeatConstexprRejected, vec![]),
        (BoundedCase::ScaledCoordRejected, vec![]),
        (BoundedCase::WrongSlotSizeRejected, vec![]),
        (
            BoundedCase::SafeUvClampAccepted,
            vec![BoundedPixelRead::new(0, [2, 2], true, true, 0, 0)],
        ),
        (BoundedCase::ArbitraryUvClampRejected, vec![]),
        (BoundedCase::TooLargeOffsetRejected, vec![]),
    ] {
        let mut meter = Meter::new(&Budget::default());
        let StagePixelReads { own, bounded } =
            stage_pixel_reads(&bounded_module(case), &[], &mut meter).expect("analysis");
        assert_eq!(meter.ledger(), 0, "{case:?}: every charge released");
        assert!(
            !own.contains(&0),
            "{case:?}: sampled/offset slot 0 stays out of strict own_pixel_textures"
        );
        assert_eq!(bounded, want_bounded, "{case:?}");
    }
}
