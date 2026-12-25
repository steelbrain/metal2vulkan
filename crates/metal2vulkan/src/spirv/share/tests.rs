//! Loads of one storage image become one, in the block that heads them all, and every other load
//! stays; the kernel leaves the same texels and words either way.

use super::*;
use crate::budget::Budget;
use crate::memory::views::declare_at;
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, ResourceKind, ResourceSlot, SampledType,
    StorageFormatClass,
};
use crate::pipeline::testing::buffer_slot;
use crate::spirv::builder::constructs::ArmEnd;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Resources};
use crate::spirv::ir::{BinOp, Dim, ExecMode, ExecModel, ImageOperands, ImageType, TexelMemory};
use crate::spirv::testing::{assert_valid, committed_profiles};

/// What the kernel's two accesses name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// One element, its index computed at each access from a word the first block loads.
    Same,
    /// [`Shape::Same`], with a load of that element in the first block already.
    SameFromTheTop,
    /// Elements `i` and `i + 1`.
    Two,
    /// [`Shape::Same`], the element chosen `NonUniform`.
    NonUniform,
    /// One element in the branch and in its other arm, and element `i + 1` after them.
    Arms,
    /// [`Shape::Arms`], the elements chosen `NonUniform`.
    NonUniformArms,
    /// One element, chosen `NonUniform`, in the branch, in its other arm and after them.
    NonUniformArmsAndAfter,
    /// One element, each access's index loaded from the buffer beside it.
    LoadedBeside,
    /// [`Shape::LoadedBeside`], the element chosen `NonUniform`, from a buffer nothing writes.
    LoadedBesideUnwritten,
    /// The access after the branch alone.
    Once,
}

impl Shape {
    fn non_uniform(self) -> bool {
        matches!(
            self,
            Shape::NonUniform
                | Shape::NonUniformArms
                | Shape::NonUniformArmsAndAfter
                | Shape::LoadedBesideUnwritten
        )
    }

    /// Whether the branch has an other arm.
    fn arms(self) -> bool {
        matches!(
            self,
            Shape::Arms | Shape::NonUniformArms | Shape::NonUniformArmsAndAfter
        )
    }

    /// Whether the access after the branch names element `i + 1`.
    fn next(self) -> bool {
        matches!(self, Shape::Two | Shape::Arms | Shape::NonUniformArms)
    }
}

fn meter() -> Meter {
    Meter::new(&Budget::default())
}

fn c32(f: &mut FunctionBuilder<'_>, v: u32) -> BResult<Value> {
    let c = f.u32_const(v)?;
    f.module().const_value(c)
}

fn word(f: &mut FunctionBuilder<'_>, buf: GlobalId, i: u32) -> BResult<Value> {
    let (zero, i) = (c32(f, 0)?, c32(f, i)?);
    let base = f.module().global_value(buf)?;
    let p = f.access_chain(base, &[zero, i])?;
    f.load(p, MemAccess::default())
}

/// The set-1 array of formatless 2D storage images of `u32` texels.
fn images() -> ResourceSlot {
    ResourceSlot {
        kind: ResourceKind::Heap(HandleClass::Image(ImageHandleClass {
            dim: ImageDim::D2,
            arrayed: false,
            multisampled: false,
            sampled_type: SampledType::Uint,
            depth_compare: false,
            access: ImageAccess::Storage,
            format: StorageFormatClass::Unknown,
        })),
        ..buffer_slot(0)
    }
}

/// The image an access of `shape` reads, `add` past `id`'s low 16 bits, or past `in[0]`'s.
fn image(
    f: &mut FunctionBuilder<'_>,
    (shape, input, array): (Shape, GlobalId, GlobalId),
    (id, add): (Value, u32),
) -> BResult<Value> {
    let id = match shape {
        Shape::LoadedBeside | Shape::LoadedBesideUnwritten => word(f, input, 0)?,
        _ => id,
    };
    let mask = c32(f, 0xFFFF)?;
    let mut i = f.binary(BinOp::BitwiseAnd, id, mask)?;
    if add != 0 {
        let add = c32(f, add)?;
        i = f.binary(BinOp::IAdd, i, add)?;
    }
    let base = f.module().global_value(array)?;
    let p = match shape.non_uniform() {
        true => f.access_chain_non_uniform(base, i)?,
        false => f.access_chain(base, &[i])?,
    };
    f.load(p, MemAccess::default())
}

/// `id = in[0]`, `gate = in[1]`: where `gate != 0`, texel `(0, 0)` of the image `id` names takes
/// `9`, and where it is `0` and the shape has an other arm, `8`; then `out[0]` takes the texel of the image `shape` names.
fn kernel(shape: Shape) -> TypedModule {
    let mut b = ModuleBuilder::new();
    let input = declare_at(&mut b, buffer_slot(0)).expect("in").global;
    let out = declare_at(&mut b, buffer_slot(1)).expect("out").global;
    if shape == Shape::LoadedBesideUnwritten {
        b.unwritten_buffer(buffer_slot(0));
    }
    let void = b.ty(Type::Void).expect("void");
    let u32_ = b
        .ty(Type::Int {
            width: 32,
            signed: false,
        })
        .expect("u32");
    let elem = b
        .ty(Type::Image(ImageType {
            sampled_type: u32_,
            dim: Dim::D2,
            depth: false,
            arrayed: false,
            multisampled: false,
            usage: ImageUsage::Storage,
            format: crate::spv::ImageFormat::Unknown,
        }))
        .expect("image");
    let array = b
        .ty(Type::RuntimeArray { elem, stride: None })
        .expect("array");
    let array = b
        .resource(images(), StorageClass::UniformConstant, array)
        .expect("images");
    let mut f = b.function(void).expect("function");
    let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let uvec2 = f.module().ty(Type::Vector { elem: u32_, len: 2 })?;
        let uvec4 = f.module().ty(Type::Vector { elem: u32_, len: 4 })?;
        let id = word(f, input, 0)?;
        let gate = word(f, input, 1)?;
        let zero = c32(f, 0)?;
        let at = f.composite_construct(uvec2, &[zero, zero])?;
        let from = (shape, input, array);
        let ops = ImageOperands::default();
        if shape == Shape::SameFromTheTop {
            let img = image(f, from, (id, 0))?;
            f.read(img, at, &ops, TexelMemory::PRIVATE)?;
        }
        if shape != Shape::Once {
            let open = f.binary(BinOp::INotEqual, gate, zero)?;
            let arm = move |texel: u32| {
                move |f: &mut FunctionBuilder<'_>, _: &mut ()| {
                    let img = image(f, from, (id, 0))?;
                    let texel = c32(f, texel)?;
                    let t = f.composite_construct(uvec4, &[texel; 4])?;
                    f.write(img, at, t, &ImageOperands::default(), TexelMemory::PRIVATE)?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                }
            };
            f.if_(
                &mut (),
                open,
                Box::new(arm(9)),
                match shape.arms() {
                    true => Some(Box::new(arm(8))),
                    false => None,
                },
            )?;
        }
        let img = image(f, from, (id, u32::from(shape.next())))?;
        let t = f.read(img, at, &ops, TexelMemory::PRIVATE)?;
        let t = f.composite_extract(t, &[0])?;
        let base = f.module().global_value(out)?;
        let p = f.access_chain(base, &[zero, zero])?;
        f.store(p, t, MemAccess::default())?;
        f.ret(None)
    };
    body(&mut f).expect("body");
    let main = f.finish().expect("finish");
    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )
    .expect("entry");
    b.finalize().expect("finalize")
}

/// The blocks of `m` that load an image, one entry for each load.
fn image_loads(m: &TypedModule) -> Vec<BlockId> {
    let mut at = Vec::new();
    for (i, b) in m.blocks.iter().enumerate() {
        for n in &b.insts {
            let ty = n.result.and_then(|r| m.values.get(r.index())).map(|d| d.ty);
            if matches!(n.inst, Inst::Load { .. })
                && ty.is_some_and(|t| matches!(m.types.get(t), Ok(Type::Image(_))))
            {
                at.push(BlockId::new(i as u32));
            }
        }
    }
    at
}

/// `out[0]` and the images' first texels after a run over images `0`, `1`, `2` whose texels hold
/// `10`, `11`, `12`, with `in = [1, gate]`.
fn run(m: &TypedModule, gate: u32) -> (u32, Vec<u32>) {
    let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let buffer = |i: u32, bytes: Vec<u8>| Buffer {
        slot: Some(buffer_slot(i)),
        address: None,
        bytes,
    };
    let res = Resources {
        buffers: vec![buffer(0, words(&[1, gate])), buffer(1, vec![0; 4])],
        push: Vec::new(),
        spec: Default::default(),
    };
    let bound = (0..3)
        .map(|i| {
            let mut img = Image::new(images(), [1, 1, 1], 1, 1, 1).at_element(i);
            img.texels = vec![[10 + i, 0, 0, 0]];
            img
        })
        .collect();
    let (r, images) = run_with_images(m, &Config::default(), res, bound).expect("run");
    let b = &r.buffers[1];
    (
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        images.iter().map(|i| i.texels[0][0]).collect(),
    )
}

/// The loads `shape`'s kernel loses, and the blocks its image loads then stand in; the kernel is
/// valid on every committed profile that takes it as written, and does the same.
fn shared(shape: Shape) -> (u32, Vec<BlockId>, BlockId) {
    let before = kernel(shape);
    let mut after = before.clone();
    let gone = share_image_loads(&mut after, &mut meter()).expect("share");
    after.rederive().expect("the edited module's records");
    let lavapipe = committed_profiles()
        .expect("profiles")
        .into_iter()
        .find(|(s, _)| s == "lavapipe")
        .expect("lavapipe")
        .1;
    assert_valid(after.clone(), &lavapipe);
    for gate in [0, 1] {
        assert_eq!(run(&before, gate), run(&after, gate), "{shape:?}, {gate}");
    }
    let first = after.functions[after.entry.func.index()].blocks[0];
    (gone, image_loads(&after), first)
}

/// An access in a branch and one after it, of one image, read one load, in the block that branches:
/// moved there with its index, or the one the block holds.
#[test]
fn one_image_is_loaded_once() {
    let (gone, loads, first) = shared(Shape::Same);
    assert_eq!((gone, loads), (1, vec![first]));
    let (gone, loads, first) = shared(Shape::SameFromTheTop);
    assert_eq!((gone, loads), (2, vec![first]));
}

/// So do they where each lane chooses the element, for the access after the branch always follows;
/// with another access in the other arm too.
#[test]
fn one_image_a_lane_chooses_is_loaded_once() {
    let (gone, loads, first) = shared(Shape::NonUniform);
    assert_eq!((gone, loads), (1, vec![first]));
    let (gone, loads, first) = shared(Shape::NonUniformArmsAndAfter);
    assert_eq!((gone, loads), (2, vec![first]));
}

/// So do they where each reads the element's index again, from memory nothing writes.
#[test]
fn an_index_read_again_from_unwritten_memory_is_one_index() {
    let (gone, loads, first) = shared(Shape::LoadedBesideUnwritten);
    assert_eq!((gone, loads), (1, vec![first]));
}

/// An access in each arm of a branch reads one load ahead of it. Where each lane chooses the
/// element, each arm keeps its load: a lane whose arm made no access could hold any handle.
#[test]
fn the_arms_of_a_branch_share_a_load_of_a_pushed_image_alone() {
    let was = image_loads(&kernel(Shape::Arms));
    let (gone, loads, first) = shared(Shape::Arms);
    assert_eq!((gone, loads), (1, vec![first, was[2]]));
    let was = image_loads(&kernel(Shape::NonUniformArms));
    let (gone, loads, _) = shared(Shape::NonUniformArms);
    assert_eq!((gone, loads), (0, was));
}

/// Two images, one whose index is read beside each access from memory something may write, and one
/// loaded once keep
/// every load where it was.
#[test]
fn every_other_load_stays() {
    for shape in [Shape::Two, Shape::LoadedBeside, Shape::Once] {
        let was = image_loads(&kernel(shape));
        let (gone, loads, _) = shared(shape);
        assert_eq!((gone, loads), (0, was), "{shape:?}");
    }
}

/// A module without a storage image is not walked.
#[test]
fn a_module_without_a_storage_image_is_not_walked() {
    let mut m = kernel(Shape::Same);
    for g in &mut m.globals {
        if g.class == StorageClass::UniformConstant {
            g.class = StorageClass::StorageBuffer;
        }
    }
    let mut work = meter();
    assert_eq!(share_image_loads(&mut m, &mut work).expect("share"), 0);
    assert_eq!(work.work(), 0);
}
