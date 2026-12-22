//! [`writes_memory`] on hand-built fragment modules.

use super::writes_memory;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::ids::{FuncId, GlobalId, TypeId, Value};
use crate::spirv::ir::{
    AtomicOp, BinOp, ConstBits, Constant, ConvOp, Dim, ExecModel, ImageOperands, ImageType,
    ImageUsage, MemAccess, Scope, Semantics, StorageClass, TexelMemory, Type, TypedModule,
};

fn int(b: &mut ModuleBuilder, width: u8) -> TypeId {
    b.ty(Type::Int {
        width,
        signed: false,
    })
    .expect("int")
}

fn k(f: &mut FunctionBuilder<'_>, ty: TypeId, v: u64) -> Value {
    let c = f
        .module()
        .constant(Constant::Scalar {
            ty,
            bits: ConstBits(v),
        })
        .expect("constant");
    f.module().const_value(c).expect("value")
}

/// Push member `index`'s value.
fn field(f: &mut FunctionBuilder<'_>, push: GlobalId, index: u32) -> Value {
    let pb = f.module().global_value(push).expect("push");
    let i = f.u32_const(index).expect("index");
    let i = f.module().const_value(i).expect("index");
    let p = f.access_chain(pb, &[i]).expect("member");
    f.load(p, MemAccess::default()).expect("load")
}

/// The module of fragment entry `main`.
fn fragment(mut b: ModuleBuilder, main: FuncId) -> TypedModule {
    b.entry(ExecModel::Fragment, main, Vec::new())
        .expect("entry");
    b.finalize().expect("finalize")
}

/// A fragment whose only write is an image write of a `uint` 2D storage image bound as `kind`.
fn image_write(kind: ResourceKind) -> TypedModule {
    let mut b = ModuleBuilder::new();
    let u32_ = int(&mut b, 32);
    let ty = b
        .ty(Type::Image(ImageType {
            sampled_type: u32_,
            dim: Dim::D2,
            depth: false,
            arrayed: false,
            multisampled: false,
            usage: ImageUsage::Storage,
            format: crate::spv::ImageFormat::R8ui,
        }))
        .expect("image");
    let slot = ResourceSlot {
        stage: Stage::Fragment,
        kind,
        index: 0,
    };
    let g = b
        .resource(slot, StorageClass::UniformConstant, ty)
        .expect("binding");
    let uvec2 = b.ty(Type::Vector { elem: u32_, len: 2 }).expect("uvec2");
    let uvec4 = b.ty(Type::Vector { elem: u32_, len: 4 }).expect("uvec4");
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("main");
    let gv = f.module().global_value(g).expect("binding");
    let image = f.load(gv, MemAccess::default()).expect("image");
    let zero = k(&mut f, u32_, 0);
    let coord = f.composite_construct(uvec2, &[zero, zero]).expect("coord");
    let texel = f
        .composite_construct(uvec4, &[zero, zero, zero, zero])
        .expect("texel");
    f.write(
        image,
        coord,
        texel,
        &ImageOperands::default(),
        TexelMemory::Private { volatile: false },
    )
    .expect("write");
    f.ret(None).expect("ret");
    let main = f.finish().expect("finish");
    fragment(b, main)
}

/// A tile function's color attachment is the product's, carrying Metal's color attachment write,
/// so its writes are not the function's; a texture's write is.
#[test]
fn a_tile_attachments_writes_are_not_the_functions() {
    let color = ResourceKind::TileAttachment(2);
    assert!(!writes_memory(&image_write(color), &[]).expect("color"));
    assert!(
        writes_memory(&image_write(crate::spirv::testing::heap_image()), &[]).expect("a texture")
    );
}

/// A module that stores a record at a slot the draw computes: a `vec4` at `address + slot * 32`
/// and an `f32` 16 bytes past it, `slot` an input's value (not a constant), `address` the push
/// block's member of `address`.
fn record_store(address: PushField) -> TypedModule {
    let mut b = ModuleBuilder::new();
    let u32_ = int(&mut b, 32);
    let u64_ = int(&mut b, 64);
    let member = b.push_member(address, u64_, 0).expect("address field");
    let slot = b
        .push_member(PushField::ViewportCount, u32_, 8)
        .expect("slot");
    let push = b.push_global().expect("push block");
    let f32_ = b.ty(Type::Float { width: 32 }).expect("f32");
    let vec4 = b.ty(Type::Vector { elem: f32_, len: 4 }).expect("vec4");
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("main");
    let base = field(&mut f, push, member.index);
    let slot = field(&mut f, push, slot.index);
    let slot = f.convert(ConvOp::UConvert, slot, u64_).expect("wide");
    let bytes = k(&mut f, u64_, 32);
    let offset = f.binary(BinOp::IMul, slot, bytes).expect("offset");
    let record = f.binary(BinOp::IAdd, base, offset).expect("record");
    let p = f.device_place(record, vec4).expect("place");
    let zero = k(&mut f, f32_, 0);
    let clip = f
        .composite_construct(vec4, &[zero, zero, zero, zero])
        .expect("clip");
    let aligned = |n| MemAccess {
        aligned: Some(n),
        ..MemAccess::default()
    };
    f.store(p, clip, aligned(16)).expect("store");
    let sixteen = k(&mut f, u64_, 16);
    let at = f.binary(BinOp::IAdd, record, sixteen).expect("add");
    let p = f.device_place(at, f32_).expect("place");
    f.store(p, zero, aligned(4)).expect("store");
    f.ret(None).expect("ret");
    let main = f.finish().expect("finish");
    fragment(b, main)
}

/// Stores through a pushed `u64` address plus an offset that is not a constant are the function's.
#[test]
fn stores_through_a_pushed_address_are_the_functions_writes() {
    assert!(
        writes_memory(&record_store(PushField::ArgumentTableAddress), &[]).expect("an address")
    );
}

/// The module of a fragment whose only access is an atomic add of 1 to a `u32` 256 bytes past the
/// push block's one address, and the add's place.
fn add_past() -> (TypedModule, Value) {
    let mut b = ModuleBuilder::new();
    let u32_ = int(&mut b, 32);
    let u64_ = int(&mut b, 64);
    let member = b
        .push_member(PushField::ZeroAddress, u64_, 0)
        .expect("address field");
    let push = b.push_global().expect("push block");
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("main");
    let base = field(&mut f, push, member.index);
    let offset = k(&mut f, u64_, 256);
    let at = f.binary(BinOp::IAdd, base, offset).expect("address");
    let word = f.device_place(at, u32_).expect("place");
    let one = k(&mut f, u32_, 1);
    f.atomic(AtomicOp::IAdd, word, Scope::Device, Semantics::RELAXED, one)
        .expect("add");
    f.ret(None).expect("ret");
    let main = f.finish().expect("finish");
    (fragment(b, main), word)
}

/// An atomic add is the function's write, but at a place emission named as the device's fence
/// word's.
#[test]
fn the_fence_words_add_is_not_the_functions_write() {
    let (m, word) = add_past();
    assert!(writes_memory(&m, &[]).expect("a function's add"));
    assert!(!writes_memory(&m, &[word]).expect("the fence word"));
}
