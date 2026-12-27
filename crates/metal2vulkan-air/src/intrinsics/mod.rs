//! Typed decode of `air.*` / `llvm.*` / AGX calls.
//!
//! Every call whose callee is a declaration named `air.*` or `llvm.*` is decoded once, at module
//! decode, into [`AirIntrinsic`] / [`LlvmIntrinsic`]; afterwards no code inspects intrinsic
//! names. Decoding has two halves:
//!
//! 1. **Declaration** ([`classify`]): the name grammar of the family its prefix selects gives a
//!    variant, the variant derives its typed [`Signature`], and the declaration's function type
//!    must match it. This runs once per declaration.
//! 2. **Call** ([`bind`]): the operands the signature marks [`Operand::Imm`] must be integer
//!    constants and are read into the variant's fields.
//!
//! A name outside the closed set is not an error at decode: its calls stay
//! `Callee::UnknownIntrinsic` and the post-canonical check refuses them only if they survive
//! function-constant specialization. The same holds for a known name whose immediate names an
//! enumerator the model does not define. A known name whose declaration disagrees with its
//! signature is [`IntrinsicError::SignatureMismatch`] (malformed input). A call whose immediate is
//! not an integer constant in the function that makes it keeps its [`Template`]
//! (`Callee::Unbound`): an internal function's parameter passed on to the intrinsic, as Metal's
//! compiler leaves OpenCL C's `barrier(flags)`, is each call site's constant once inlining gives
//! the parameter its argument, and the inliner binds the call there. An immediate still not a
//! constant after inlining is [`IntrinsicError::ImmediateNotConstant`]. The `llvm.*` markers
//! [`Dropped`] lists are dropped at decode.
//!
//! A [`Signature`]'s `Operand::Handle` parameters and [`Signature::ret_handle`] give the typed handle positions that
//! seed memory's provenance lattice. Families decoded here: math, conversions and packing, memory
//! atomics and coherent accesses, derivatives, textures and samplers, barriers and fences,
//! simdgroup and quad operations, simdgroup matrices, function constants, fragment operations,
//! pull-model interpolation, imageblocks, async copies, function tables, acceleration-structure
//! queries, ray intersection (`air.intersect`), tensor descriptors, indirect commands, OpenCL C's
//! vector data loads and stores, MSL 4.1's generic-pointer space queries, and the
//! closed `llvm.*` set with the AGX family. Every other `air.*` name (names whose declarations have not been observed) stays
//! unknown, as does every other `llvm.*` name. [`UNDECODED`] lists the families and names
//! among them this crate tells apart (`llvm.trap` the one `llvm.*` name), not every one Metal's
//! headers declare, and the intrinsic census of the
//! `bitcode-reader` audit reports every unknown name with row counts. A listed family
//! of a typed feature not implemented yet names it, so its calls are refused as that feature.

mod atomic;
mod convert;
mod generic;
mod group_copy;
mod intersect;
mod layout;
mod llvm;
mod math;
mod matrix;
mod mesh;
mod objects;
mod opencl_math;
mod packed_numbers;
mod shuffle;
mod sig;
mod simd;
mod stage;
mod sync;
mod texture;
mod ty;
mod vector_data;

#[cfg(test)]
mod families_tests;
#[cfg(test)]
mod intersect_tests;
#[cfg(test)]
mod tests;

pub use atomic::{AccessKind, Atomic, AtomicOp, Coherent, MemoryOrder, ThreadScope};
pub use convert::{Convert, Fp8, Interleave, NumKind, Pack, PackDir, PackFormat, Rounding};
pub use generic::PointerSpace;
pub use group_copy::GroupCopy;
pub use intersect::{
    Instancing, Intersect, IntersectAbi, IntersectTags, ResultField, Role as IntersectRole,
};
pub use layout::Layout;
pub use llvm::dropped_family;
pub use llvm::{AgxOp, Dropped, LlvmFloatOp, LlvmIntOp, LlvmIntrinsic, OverflowOp};
pub use math::{Math, MathFn, Precision};
pub use matrix::{MatElem, SimdMatrix};
pub use mesh::Mesh;
pub use objects::{
    AccelerationStructure, AsyncCopy, CommandStage, FunctionTable, IndirectCommand, RenderState,
    Tensor,
};
pub use opencl_math::{OpenClMath, OpenClMathFn};
pub use packed_numbers::{NumberFormat, PackedNumbers, PackedNumbersOp};
pub use shuffle::Shuffle;
#[cfg(test)]
pub use sig::ImmKind;
pub use sig::{HandleKind, ImageDim, ImageShape, Immediates, Operand, Signature};
pub use simd::{Group, GroupOp, GroupScope, IsUniform, MaskVote, SimdgroupSize};
pub use stage::Imageblock;
pub use stage::{BoolReduce, Derivative, DerivativeOp, Fragment, FunctionConstant};
pub use stage::{GlobalBuiltin, GlobalVar, WorkItem};
pub use stage::{Interpolate, InterpolateAt};
pub use sync::{MemFlags, Sync};
#[cfg(test)]
pub use texture::Form;
pub use texture::{Access, Component, LodMode, Query, SamplerOp, TexOp, TexRole, Texture};
pub use ty::NumTy;
pub use ty::{Elem, Sign};
pub use vector_data::{VectorData, VectorDataOp};

use crate::error::Feature;
use crate::error::IntrinsicError;
use crate::ir::{ConstTable, Sym, TypeId, TypeTable, Value};

/// A decoded `air.*` intrinsic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AirIntrinsic {
    /// The math family: `air.[fast_]<function>[.<s|u>].<type>`, and the Metal runtime routines
    /// `frexp` and `ilogb`.
    Math(Math),
    /// `air.convert.<kind>.<type>.<kind>.<type>`: a numeric conversion.
    Convert(Convert),
    /// `air.{pack,unpack}.<format>.<type>`: floats to or from a packed integer.
    Pack(Pack),
    /// `air.{interleave,deinterleave}.<type>` (MSL 4.1): the bits of a pair and of a word twice as
    /// wide.
    Interleave(Interleave),
    /// `air.atomic.{global,local,private}.<op>.*`: an atomic on memory.
    Atomic(Atomic),
    /// `air.{load,store}.{device,system}_coherent.*`: a plain access with coherent semantics.
    Coherent(Coherent),
    /// `air.[fast_]{dfdx,dfdy}.<type>` and `air.fwidth.<type>`: a screen-space derivative.
    Derivative(Derivative),
    /// `air.{all,any}.v<N>i1`: a boolean vector reduction.
    BoolReduce(BoolReduce),
    /// A texture operation: `air.<op>_{texture,depth}_<dim>[.i16][.<s|u>].<type>`.
    Texture(Texture),
    /// A sampler operation: `air.get_read_sampler`.
    Sampler(SamplerOp),
    /// A barrier or fence: `air.wg.barrier`, `air.simdgroup.barrier`, or `air.atomic.fence`.
    Sync(Sync),
    /// A simdgroup or quad operation: `air.{simd,quad}_<op>[.<s|u>].<type>`.
    Group(Group),
    /// `air.simd_vote_{all,any}.i64` and `air.quad_vote_{all,any}`: whether a vote mask names
    /// every thread, or any, of its group.
    MaskVote(MaskVote),
    /// `air.is_uniform.<type>`: whether a value is the same across the simdgroup.
    IsUniform(IsUniform),
    /// `air.get_simdgroup_size.<i16|i32>`: the simdgroup's execution width.
    SimdgroupSize(SimdgroupSize),
    /// `air.get_<built-in>.<i16|i32>`: a kernel built-in a program-scope variable declares.
    GlobalBuiltin(GlobalBuiltin),
    /// `air.get_global_offset.i32` and `air.get_work_dim.i32`: an OpenCL C work-item function no
    /// Metal built-in answers.
    WorkItem(WorkItem),
    /// A simdgroup-matrix operation: `air.simdgroup_matrix_{8x8,16x16x16}_*`.
    SimdMatrix(SimdMatrix),
    /// A function-constant query, resolved by canonicalization's specialization.
    FunctionConstant(FunctionConstant),
    /// A fragment operation: a discard, a rate-map coordinate mapping, or the sample count.
    Fragment(Fragment),
    /// `air.interpolate_<at>_<perspective>.<type>`: an interpolation function of an
    /// `interpolant` fragment input (Metal's pull-model interpolation).
    Interpolate(Interpolate),
    /// An imageblock operation: its data pointer, its size, or an implicit-imageblock load or
    /// store.
    Imageblock(Imageblock),
    /// A simdgroup async copy, or an operation on its events.
    AsyncCopy(AsyncCopy),
    /// An operation on a visible or intersection function table.
    FunctionTable(FunctionTable),
    /// A query of an instance acceleration structure.
    AccelerationStructure(AccelerationStructure),
    /// `air.intersect[.<tag>]*`: an intersector's `intersect` call.
    Intersect(Intersect),
    /// A tensor descriptor operation (Apple's opaque tensor ABI).
    Tensor(Tensor),
    /// An indirect-command-buffer encoding operation on a compute or render command.
    IndirectCommand(IndirectCommand),
    /// An object or mesh function's operation.
    Mesh(Mesh),
    /// OpenCL C's vector data loads and stores: `air.vload[a][_half].<space>.<type>` and
    /// `air.vstore[a][_half].<space>[.<rounding>].<type>`.
    VectorData(VectorData),
    /// OpenCL C's `shuffle` and `shuffle2`: `air.shuffle[2].<result>.<vector>.<mask>`.
    Shuffle(Shuffle),
    /// OpenCL C's work-group copies and their events: `air.async_wg_copy.p<d>T.p<s>T`,
    /// `air.async_wg_strided_copy.p<d>T.p<s>T`, `air.get_null_wg_event` and `air.wait_wg_events`.
    GroupCopy(GroupCopy),
    /// OpenCL C's maths functions that MSL has not: `air.<stem>.<T>`.
    OpenClMath(OpenClMath),
    /// MSL 4.1's packed numbers of 4 and of 8 bits: `air.{pack,unpack}.<kind>.<packed>.f.<type>` and
    /// `air.extract.<kind>.<packed>.<packed>`.
    PackedNumbers(PackedNumbers),
    /// `air.is_{device,thread,threadgroup}_pointer`: which address space a generic pointer points
    /// into (MSL 4.1).
    PointerSpace(PointerSpace),
    /// `air.get_num_patch_control_points`: `i16 ()`, `patch_control_point<T>::size()` in a
    /// post-tessellation function that states no count of control points (`[[patch(quad)]]`): the
    /// draw's `numberOfPatchControlPoints`. Where the function states one, Metal's compiler folds it.
    PatchControlPoints,
}

impl AirIntrinsic {
    /// Parse a full `air.*` name. `None`: not in the decoded families. A name may also be declared
    /// with another operand form ([`classify`] tries each against the declaration's type); this is
    /// the first. Validation reads a texture call's operand roles from it.
    pub fn parse(name: &str) -> Option<AirIntrinsic> {
        let rest = name.strip_prefix("air.")?;
        if let Some(r) = rest.strip_prefix("convert.") {
            return Convert::parse(r).map(AirIntrinsic::Convert);
        }
        if let Some(p) = PackedNumbers::parse(rest) {
            return Some(AirIntrinsic::PackedNumbers(p));
        }
        if let Some(r) = rest.strip_prefix("pack.") {
            return Pack::parse(PackDir::Pack, r).map(AirIntrinsic::Pack);
        }
        if let Some(r) = rest.strip_prefix("unpack.") {
            return Pack::parse(PackDir::Unpack, r).map(AirIntrinsic::Pack);
        }
        if let Some(s) = Sync::parse(rest) {
            return Some(AirIntrinsic::Sync(s));
        }
        if let Some(r) = rest.strip_prefix("atomic.") {
            return Atomic::parse(r).map(AirIntrinsic::Atomic);
        }
        use AirIntrinsic as A;
        if rest == "get_num_patch_control_points" {
            return Some(A::PatchControlPoints);
        }
        if let Some(i) = Intersect::parse(rest) {
            return Some(A::Intersect(i));
        }
        Imageblock::parse(rest)
            .map(A::Imageblock)
            .or_else(|| {
                let r = rest.strip_prefix("load.")?;
                Coherent::parse(AccessKind::Load, r).map(A::Coherent)
            })
            .or_else(|| {
                let r = rest.strip_prefix("store.")?;
                Coherent::parse(AccessKind::Store, r).map(A::Coherent)
            })
            .or_else(|| Texture::parse(rest).map(A::Texture))
            .or_else(|| SamplerOp::parse(rest).map(A::Sampler))
            .or_else(|| Derivative::parse(rest).map(A::Derivative))
            .or_else(|| BoolReduce::parse(rest).map(A::BoolReduce))
            .or_else(|| Group::parse(rest).map(A::Group))
            .or_else(|| MaskVote::parse(rest).map(A::MaskVote))
            .or_else(|| IsUniform::parse(rest).map(A::IsUniform))
            .or_else(|| SimdgroupSize::parse(rest).map(A::SimdgroupSize))
            .or_else(|| GlobalBuiltin::parse(rest).map(A::GlobalBuiltin))
            .or_else(|| WorkItem::parse(rest).map(A::WorkItem))
            .or_else(|| SimdMatrix::parse(rest).map(A::SimdMatrix))
            .or_else(|| FunctionConstant::parse(rest).map(A::FunctionConstant))
            .or_else(|| Fragment::parse(rest).map(A::Fragment))
            .or_else(|| Interpolate::parse(rest).map(A::Interpolate))
            .or_else(|| AsyncCopy::parse(rest).map(A::AsyncCopy))
            .or_else(|| FunctionTable::parse(rest).map(A::FunctionTable))
            .or_else(|| AccelerationStructure::parse(rest).map(A::AccelerationStructure))
            .or_else(|| Tensor::parse(rest).map(A::Tensor))
            .or_else(|| IndirectCommand::parse(rest).map(A::IndirectCommand))
            .or_else(|| Mesh::parse(rest).map(A::Mesh))
            .or_else(|| VectorData::parse(rest).map(A::VectorData))
            .or_else(|| Shuffle::parse(rest).map(A::Shuffle))
            .or_else(|| OpenClMath::parse(rest).map(A::OpenClMath))
            .or_else(|| GroupCopy::parse(rest).map(A::GroupCopy))
            .or_else(|| PointerSpace::parse(rest).map(A::PointerSpace))
            .or_else(|| Interleave::parse(rest).map(A::Interleave))
            .or_else(|| Math::parse(rest).map(A::Math))
    }

    /// Another operand form the same name may be declared with (a texture read's legacy form, a
    /// 64-bit atomic min or max without its result, the AIR 2.9 form of an atomic or a barrier,
    /// the AIR 2.7 form of a simdgroup-matrix block load or store, the AIR 2.5 kernel or vertex
    /// buffer setter without its attribute stride, the AIR 2.9 form of a tensor's extent or
    /// strided initialization, the AIR 2.3 form of an asynchronous copy without its alignment, the
    /// sample count of Metal 1.1 to 2.0 without its operand, an intersector's call in a library for
    /// macOS 11 to 13).
    fn alternative(self) -> Option<AirIntrinsic> {
        match self {
            AirIntrinsic::Texture(t) => t.alternative().map(AirIntrinsic::Texture),
            AirIntrinsic::Atomic(a) => a.alternative().map(AirIntrinsic::Atomic),
            AirIntrinsic::Sync(s) => s.alternative().map(AirIntrinsic::Sync),
            AirIntrinsic::SimdMatrix(m) => m.alternative().map(AirIntrinsic::SimdMatrix),
            AirIntrinsic::IndirectCommand(c) => c.alternative().map(AirIntrinsic::IndirectCommand),
            AirIntrinsic::Tensor(t) => t.alternative().map(AirIntrinsic::Tensor),
            AirIntrinsic::AsyncCopy(a) => a.alternative().map(AirIntrinsic::AsyncCopy),
            AirIntrinsic::Fragment(f) => f.alternative().map(AirIntrinsic::Fragment),
            AirIntrinsic::Intersect(i) => i.alternative().map(AirIntrinsic::Intersect),
            _ => None,
        }
    }

    /// The typed signature: result and operand positions, including the immediate and handle
    /// positions (the handle typing's seeds).
    pub fn signature(&self) -> Signature {
        match self {
            AirIntrinsic::Math(m) => m.signature(),
            AirIntrinsic::Convert(c) => c.signature(),
            AirIntrinsic::Pack(p) => p.signature(),
            AirIntrinsic::Interleave(i) => i.signature(),
            AirIntrinsic::Atomic(a) => a.signature(),
            AirIntrinsic::Coherent(c) => c.signature(),
            AirIntrinsic::Derivative(d) => d.signature(),
            AirIntrinsic::BoolReduce(b) => b.signature(),
            AirIntrinsic::Texture(t) => t.signature(),
            AirIntrinsic::Sampler(s) => s.signature(),
            AirIntrinsic::Sync(s) => s.signature(),
            AirIntrinsic::Group(g) => g.signature(),
            AirIntrinsic::MaskVote(v) => v.signature(),
            AirIntrinsic::IsUniform(u) => u.signature(),
            AirIntrinsic::SimdgroupSize(s) => s.signature(),
            AirIntrinsic::GlobalBuiltin(g) => g.signature(),
            AirIntrinsic::WorkItem(w) => w.signature(),
            AirIntrinsic::SimdMatrix(m) => m.signature(),
            AirIntrinsic::FunctionConstant(f) => f.signature(),
            AirIntrinsic::Fragment(f) => f.signature(),
            AirIntrinsic::Interpolate(i) => i.signature(),
            AirIntrinsic::Imageblock(i) => i.signature(),
            AirIntrinsic::AsyncCopy(a) => a.signature(),
            AirIntrinsic::FunctionTable(f) => f.signature(),
            AirIntrinsic::AccelerationStructure(a) => a.signature(),
            AirIntrinsic::Intersect(i) => i.signature(),
            AirIntrinsic::Tensor(t) => t.signature(),
            AirIntrinsic::IndirectCommand(c) => c.signature(),
            AirIntrinsic::Mesh(m) => m.signature(),
            AirIntrinsic::VectorData(v) => v.signature(),
            AirIntrinsic::Shuffle(s) => s.signature(),
            AirIntrinsic::OpenClMath(math) => math.signature(),
            AirIntrinsic::GroupCopy(copy) => copy.signature(),
            AirIntrinsic::PackedNumbers(p) => p.signature(),
            AirIntrinsic::PointerSpace(p) => p.signature(),
            AirIntrinsic::PatchControlPoints => {
                Signature::new(Operand::Num(NumTy::scalar(Elem::I16)), &[])
            }
        }
    }

    /// Read one call's immediates. `Ok(None)`: an immediate outside the modeled enumerators.
    fn bind(self, imm: &Immediates<'_>) -> Result<Option<AirIntrinsic>, IntrinsicError> {
        Ok(Some(match self {
            AirIntrinsic::Math(m) => match m.bind(imm)? {
                Some(m) => AirIntrinsic::Math(m),
                None => return Ok(None),
            },
            AirIntrinsic::Atomic(a) => match a.bind(imm)? {
                Some(a) => AirIntrinsic::Atomic(a),
                None => return Ok(None),
            },
            AirIntrinsic::Texture(t) => match t.bind(imm)? {
                Some(t) => AirIntrinsic::Texture(t),
                None => return Ok(None),
            },
            AirIntrinsic::Sync(s) => match s.bind(imm)? {
                Some(s) => AirIntrinsic::Sync(s),
                None => return Ok(None),
            },
            other => other,
        }))
    }
}

/// The `air.*` families, and the `llvm.*` names, the decoder knows of but does not decode, each
/// a name prefix of the stable AIR ABI with the reason: their calls stay
/// `Callee::UnknownIntrinsic`. This is the "listed" half of the census contract: every corpus name
/// decodes or matches an entry here. An entry with a feature belongs to one not implemented yet: a
/// call that survives canonicalization is refused as that feature ([`undecoded_feature`]) rather
/// than as an unknown intrinsic.
pub const UNDECODED: &[(&str, &str, Option<Feature>)] = &[
    (
        "air.function_constant_predicate",
        "no declaration observed in the corpus or the fixtures",
        None,
    ),
    // Binding an intersection function table, as its decoded sibling
    // `air.set_buffer_intersection_function_table` is.
    (
        "air.set_intersection_function_table.",
        "no declaration observed in the corpus or the fixtures",
        Some(Feature::IntersectionFunctionTable),
    ),
    // A conversion to an 8-bit float. On Apple M3 (AGXMetalG15X, macOS 26.7), Metal does not
    // compile one from a float (its compiler service is interrupted); one from an integer compiles
    // and runs but returns bytes that are not the format's encodings and are the same for every
    // format. MSL defines no rounding, overflow, or saturation for these `air.convert`s (MSL 4.1
    // has 8-bit floats only through `pack` with explicit modes), and no device here can pin them.
    // The prefixes cover the scalar destinations, the only ones observed; a vector destination
    // (`air.convert.f.v<N>f8<format>.`) matches none of them, so such a name would stay an unlisted
    // unknown intrinsic.
    ("air.convert.f.f8e4m3.", FP8_NARROWING, None),
    ("air.convert.f.f8e4m3fn.", FP8_NARROWING, None),
    ("air.convert.f.f8e5m2.", FP8_NARROWING, None),
    // A multisample imageblock's operations: its sample count (`get_num_samples`), the colors its
    // pixel holds and each one's coverage mask (`get_num_colors`, `get_color_coverage_mask`), and
    // a store to the samples a coverage mask names.
    (
        "air.get_imageblock_samples",
        MULTISAMPLE_IMAGEBLOCK,
        Some(Feature::Imageblocks),
    ),
    (
        "air.get_imageblock_num_colors",
        MULTISAMPLE_IMAGEBLOCK,
        Some(Feature::Imageblocks),
    ),
    (
        "air.get_color_coverage_mask",
        MULTISAMPLE_IMAGEBLOCK,
        Some(Feature::Imageblocks),
    ),
    (
        "air.store.implicit_imageblock.mask.",
        MULTISAMPLE_IMAGEBLOCK,
        Some(Feature::Imageblocks),
    ),
    // An element's address and a stride of a tensor made in the function. [`undecoded_feature`]
    // types them, as it types every other operation of a tensor outside `matmul2d`'s.
    (
        "air.get_data_pointer_private_tensor.",
        TENSOR_ELEMENTS,
        None,
    ),
    ("air.get_stride_private_tensor.", TENSOR_ELEMENTS, None),
    // MSL's `__builtin_trap`: a call, then `unreachable`.
    ("llvm.trap", TRAP, None),
];

/// The reason the reads of a tensor's elements and strides are [`UNDECODED`].
const TENSOR_ELEMENTS: &str = "a tensor is built for MetalPerformancePrimitives' matmul2d alone, \
                               whose lowering reads its elements itself";

/// The reason `llvm.trap` is [`UNDECODED`].
const TRAP: &str = "MSL and Metal's headers do not define a reached trap; a trap that survives \
                    canonicalization is refused as an unknown intrinsic";

/// The reason a multisample imageblock's operations are [`UNDECODED`].
const MULTISAMPLE_IMAGEBLOCK: &str = "a multisample imageblock's sample count, colors, coverage \
                                      masks and masked stores: tile functions and fragment \
                                      imageblocks run on single-sample passes only, how many \
                                      colors Metal keeps for a pixel is not probed, and Metal \
                                      gives imageblocks from the Apple4 family, which the \
                                      runtime does not answer";

/// The reason the conversions to an 8-bit float are [`UNDECODED`].
const FP8_NARROWING: &str = "Metal on M3 (AGXMetalG15X, macOS 26.7) does not compile a float \
                             source (XPC interruption), and for an integer source returns bytes \
                             that are not fp8 encodings and ignore the format; MSL defines no \
                             air.convert narrowing rule; no device here can pin it";

/// Whether `name` belongs to an [`UNDECODED`] family.
pub fn is_undecoded(name: &str) -> bool {
    UNDECODED
        .iter()
        .any(|(prefix, ..)| name.starts_with(prefix))
}

/// The typed feature of the undecoded intrinsic `name`, if it belongs to an [`UNDECODED`] family that
/// has one; `RayTracing` for an undecoded name of the ray tracing families (an
/// intersector name the grammar rejects, or an `intersection_query` operation); `Tensors` for one
/// of a tensor's operations outside `matmul2d`'s (`air.<op>_tensor[.<form>]*`: an element's
/// address, a stride, a bound tensor's extent); `CubeAtomics` for an atomic of a cube texture
/// (`air.atomic_<op>_texture_cube*`). `name` is a declaration's symbol bytes.
pub fn undecoded_feature(name: &[u8]) -> Option<Feature> {
    UNDECODED
        .iter()
        .filter(|(prefix, ..)| name.starts_with(prefix.as_bytes()))
        .find_map(|(_, _, feature)| feature.clone())
        .or_else(|| undecoded_ray_tracing(name).then_some(Feature::RayTracing))
        .or_else(|| undecoded_tensor(name).then_some(Feature::Tensors))
        .or_else(|| cube_atomic(name).then_some(Feature::CubeAtomics))
}

/// Whether `name` is an atomic of a `texturecube` or a `texturecube_array`, by its stable AIR name.
fn cube_atomic(name: &[u8]) -> bool {
    (name.strip_prefix(b"air.atomic_"))
        .is_some_and(|rest| rest.windows(13).any(|part| part == b"_texture_cube"))
}

/// Whether `name` is a ray tracing intrinsic that does not decode, by the first component of its
/// stable AIR name: an intersector's `air.intersect[.<tag>]*` whose tags the grammar rejects (a
/// later tag, a new combination), or an operation of Metal's `intersection_query`,
/// `air.<op>_intersection_query[.<tag>]*` (`next`, `reset`, `commit_triangle_intersection`, the
/// candidate and committed getters), which is not decoded yet.
fn undecoded_ray_tracing(name: &[u8]) -> bool {
    let Some((head, rest)) = air_head(name) else {
        return false;
    };
    if head == b"intersect" {
        return std::str::from_utf8(rest).map_or(true, |r| Intersect::parse(r).is_none());
    }
    head.ends_with(b"_intersection_query")
}

/// Whether `name` is an operation of a tensor that does not decode, by the first component of its
/// stable AIR name.
fn undecoded_tensor(name: &[u8]) -> bool {
    air_head(name).is_some_and(|(head, rest)| {
        head.ends_with(b"_tensor")
            && std::str::from_utf8(rest).map_or(true, |r| Tensor::parse(r).is_none())
    })
}

/// The first component of an `air.*` name, and all of it past `air.`.
fn air_head(name: &[u8]) -> Option<(&[u8], &[u8])> {
    let rest = name.strip_prefix(b"air.")?;
    Some((rest.split(|&b| b == b'.').next().unwrap_or_default(), rest))
}

/// What a declaration named `air.*` / `llvm.*` decodes to. The `Air` / `Llvm` variants hold the
/// declaration's template: its immediate fields are placeholders until [`bind`] reads a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeclClass {
    /// An `air.*` declaration (or a runtime routine the math family models), as its template.
    Air(AirIntrinsic),
    /// A kept `llvm.*` declaration, as its template.
    Llvm(LlvmIntrinsic),
    /// A marker decode drops (its calls produce no instruction).
    Drop(Dropped),
    /// Outside the closed set: calls stay `Callee::UnknownIntrinsic`.
    Unknown,
    /// A known name whose declaration disagrees with its typed signature; any call is
    /// [`IntrinsicError::SignatureMismatch`].
    Mismatch,
}

/// The symbol prefix of Metal's runtime routines: functions Metal's compiler declares without a
/// body and Metal supplies, so the symbol is all that says which routine one is.
const ROUTINE_PREFIX: &[u8] = b"___metal_";

/// The Metal runtime routine a declaration named `name` is, when the math family models it:
/// `___metal_frexp_*`, `___metal_ilogb_*`, `___metal_extract_bits_*`, `___metal_insert_bits_*` or
/// `___metal_reverse_bits_*`.
fn routine(name: &[u8]) -> Option<Math> {
    let rest = name.strip_prefix(ROUTINE_PREFIX)?;
    Math::parse_routine(std::str::from_utf8(rest).ok()?)
}

/// Whether a declaration named `name` is of the family of Metal's runtime routines, modeled or
/// not. A call that survives to a body-less one the math family does not model is an unknown
/// intrinsic: Metal defines it, and nothing here says what it does.
pub(crate) fn is_routine_family(name: &[u8]) -> bool {
    name.starts_with(ROUTINE_PREFIX)
}

/// Whether a declaration named `name` is an intrinsic: its name has the `air.` or the `llvm.`
/// prefix of the stable ABI, or it is a Metal runtime routine the math family models (`frexp`,
/// `ilogb`, the bit-field functions). Any other declaration is an ordinary function.
pub fn is_intrinsic_name(name: &[u8]) -> bool {
    name.starts_with(b"air.") || name.starts_with(b"llvm.") || routine(name).is_some()
}

/// Classify the declaration `name` (symbol `sym`) of function type `fn_ty`. `None`: the name
/// has neither the `air.` nor the `llvm.` prefix and is no modeled runtime routine, so it is an
/// ordinary function.
pub fn classify(name: &[u8], sym: Sym, fn_ty: TypeId, types: &TypeTable) -> Option<DeclClass> {
    if let Some(op) = routine(name) {
        let op = AirIntrinsic::Math(op);
        return Some(if op.signature().matches(types, fn_ty) {
            DeclClass::Air(op)
        } else {
            DeclClass::Mismatch
        });
    }
    if !is_intrinsic_name(name) {
        return None;
    }
    // Every modeled name is ASCII; anything else is outside the set.
    let Ok(name) = std::str::from_utf8(name) else {
        return Some(DeclClass::Unknown);
    };
    let class = if let Some(rest) = name.strip_prefix("llvm.") {
        match llvm::parse(rest, sym, types, fn_ty) {
            Ok(llvm::Parsed::Dropped(d)) => DeclClass::Drop(d),
            Ok(llvm::Parsed::Kept(op)) => match op.signature() {
                Some(sig)
                    if !sig.matches(types, fn_ty)
                        && !op
                            .legacy_signature()
                            .is_some_and(|legacy| legacy.matches(types, fn_ty)) =>
                {
                    DeclClass::Mismatch
                }
                _ => DeclClass::Llvm(op),
            },
            Err(llvm::Fail::Unknown) => DeclClass::Unknown,
            Err(llvm::Fail::Mismatch) => DeclClass::Mismatch,
        }
    } else {
        match AirIntrinsic::parse(name) {
            None => DeclClass::Unknown,
            Some(op) => std::iter::successors(Some(op), |o| o.alternative())
                .find(|o| o.signature().matches(types, fn_ty))
                .map_or(DeclClass::Mismatch, DeclClass::Air),
        }
    };
    Some(class)
}

impl DeclClass {
    /// The template of an intrinsic in the closed set: `None` for a dropped marker, an unknown
    /// name or a mismatched declaration.
    pub fn template(self) -> Option<Template> {
        match self {
            DeclClass::Air(op) => Some(Template::Air(op)),
            DeclClass::Llvm(op) => Some(Template::Llvm(op)),
            DeclClass::Drop(_) | DeclClass::Unknown | DeclClass::Mismatch => None,
        }
    }
}

/// An intrinsic in the closed set before a call's immediates are read in: the template its
/// declaration classifies as. A call whose immediate operand is not an integer constant in the
/// function that makes it keeps its template (`Callee::Unbound`) until canonicalization reads
/// the immediates where inlining gives them each call site's arguments ([`Template::bind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Template {
    /// An `air.*` intrinsic's template.
    Air(AirIntrinsic),
    /// An `llvm.*` intrinsic's template.
    Llvm(LlvmIntrinsic),
}

impl Template {
    /// The positions of a call's operands that [`bind`](Self::bind) reads as constants.
    pub(crate) fn immediates(self) -> impl Iterator<Item = usize> {
        let signature = match self {
            Template::Air(op) => Some(op.signature()),
            Template::Llvm(op) => op.signature(),
        };
        let operand = move |i: usize| signature.and_then(|s| s.param(i));
        (0..)
            .map_while(move |i| operand(i).map(|o| (i, o)))
            .filter_map(|(i, o)| matches!(o, Operand::Imm(_)).then_some(i))
    }

    /// Bind one call with `args` to an intrinsic of this template, as [`bind`] binds a call to
    /// its declaration's class.
    pub fn bind(self, args: &[Value], consts: &ConstTable) -> Result<Bound, IntrinsicError> {
        let class = match self {
            Template::Air(op) => DeclClass::Air(op),
            Template::Llvm(op) => DeclClass::Llvm(op),
        };
        bind(class, args, consts)
    }
}

/// A call's decoded callee, from its declaration's class and its arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bound {
    /// An `air.*` intrinsic with the call's immediates read in.
    Air(AirIntrinsic),
    /// An `llvm.*` intrinsic with the call's immediates read in.
    Llvm(LlvmIntrinsic),
    /// Keep the call as `Callee::UnknownIntrinsic`.
    Unknown,
}

/// Bind one call with `args` to a declaration of class `class` (not [`DeclClass::Drop`], whose
/// calls decode never builds; it binds as unknown).
pub fn bind(
    class: DeclClass,
    args: &[Value],
    consts: &ConstTable,
) -> Result<Bound, IntrinsicError> {
    match class {
        DeclClass::Air(op) => {
            let imm = Immediates::new(op.signature(), args, consts);
            Ok(op.bind(&imm)?.map_or(Bound::Unknown, Bound::Air))
        }
        DeclClass::Llvm(op) => match op.signature() {
            Some(sig) => Ok(Bound::Llvm(op.bind(&Immediates::new(sig, args, consts))?)),
            None => Ok(Bound::Llvm(op)),
        },
        DeclClass::Mismatch => Err(IntrinsicError::SignatureMismatch),
        DeclClass::Drop(_) | DeclClass::Unknown => Ok(Bound::Unknown),
    }
}

/// What upgrading a legacy memory intrinsic's call removed: the alignment it stated, and the
/// operand position it held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LegacyAlignment {
    /// The alignment; `None` for an alignment of 0, which states none.
    pub align: Option<crate::ir::Align>,
    /// The position of the removed operand (3), whose attributes go with it.
    pub removed: usize,
    /// The pointer operands it applies to: the destination, and the source of a copy.
    pub pointers: usize,
}

/// Why a legacy memory intrinsic's call is not upgraded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LegacyAlignmentError {
    /// The alignment is not a constant ([`IntrinsicError::ImmediateNotConstant`]).
    Intrinsic(IntrinsicError),
    /// The alignment is a constant that is not a power of two, or is above 2^32: a malformed
    /// record, as an `align` attribute of that value is.
    Malformed,
}

/// Upgrade a call of a memory intrinsic declared with an `i32` alignment before the volatile flag
/// (`llvm.memcpy.p0i8.p0i8.i64(i8*, i8*, i64, i32, i1)`) to the current form, as LLVM's reader
/// upgrades it (`UpgradeIntrinsicCall`): the alignment operand is removed from `args` and returned,
/// and the caller removes that position's attributes and sets the pointer operands' `align` to it
/// (`setDestAlignment`, `setSourceAlignment`: replacing any the call states, and removing it for
/// an alignment of 0). `Ok(None)` for any other call. An alignment that is not a constant is
/// [`IntrinsicError::ImmediateNotConstant`], and a malformed one (not a power of two, or above
/// 2^32), which LLVM's verifier refuses, is [`LegacyAlignmentError::Malformed`].
pub(crate) fn upgrade_legacy_memory(
    class: DeclClass,
    args: &mut Vec<Value>,
    consts: &ConstTable,
) -> Result<Option<LegacyAlignment>, LegacyAlignmentError> {
    let DeclClass::Llvm(op) = class else {
        return Ok(None);
    };
    let Some(legacy) = op
        .legacy_signature()
        .filter(|legacy| legacy.params().len() == args.len())
    else {
        return Ok(None);
    };
    let removed = args.len().saturating_sub(2);
    let bytes = Immediates::new(legacy, args, consts)
        .get(removed)
        .map_err(LegacyAlignmentError::Intrinsic)?;
    let align = match bytes {
        0 => None,
        bytes => Some(crate::ir::Align::from_bytes(bytes).ok_or(LegacyAlignmentError::Malformed)?),
    };
    args.remove(removed);
    let pointers = match op {
        LlvmIntrinsic::Memset { .. } => 1,
        _ => 2,
    };
    Ok(Some(LegacyAlignment {
        align,
        removed,
        pointers,
    }))
}
