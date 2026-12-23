//! What the module does to the memory of its storage resources: `NonWritable` on the read-only ones
//! of graphics stages and on the unwritten buffers of compute stages, and `Aliased` on the storage
//! image arrays that may hold one texture the module writes.
//!
//! Vulkan requires every storage buffer, storage image, and storage texel buffer variable of a
//! vertex or tessellation (fragment) stage to be decorated `NonWritable` unless the pipeline enables
//! `vertexPipelineStoresAndAtomics` (`fragmentStoresAndAtomics`)
//! (`VUID-RuntimeSpirv-NonWritable-06340`, `-06341`). The requirement derivation already asks for
//! the feature when a module writes such memory (`spirv::requirements`), so a module that only
//! reads it must say so, or it is invalid on a device (or a consumer) without the feature.
//!
//! A compute module's candidates are only the buffer bindings the lowering states unwritten
//! (`ModuleBuilder::unwritten_buffer`: an unaliased Metal buffer argument no write of the function
//! reaches), and the walk below must agree. The decoration says the module does not write the
//! memory, which a device may read as read-only memory: RADV reads a uniform address of it with a
//! scalar load, which an aliasing write would not be ordered with.
//!
//! The decision is structural and conservative: a resource variable is read-only when no store,
//! memory copy, atomic, or image write reaches it or any other variable of its binding (a Metal
//! buffer slot's word view and its narrow views, `ModuleBuilder::resource_view`, are one memory, so
//! a view nothing writes still holds memory another view writes; set 1's storage images are the
//! arrays of one binding, and its storage texel buffers those of another, `pipeline::link`). A
//! pointer or image is traced to its variable through `OpAccessChain`, `OpLoad` of an image, and
//! `OpImageTexelPointer`; a written pointer or image that does not trace to one variable (a function
//! parameter, a phi, a selected value) counts as a write to every variable of its kind, so a
//! variable is never marked `NonWritable` while something may write it.
//!
//! Two variables that reach one memory must both be `Aliased` where the module writes it: without
//! it a consumer may assume the write reaches nothing the other variable reads (SPIR-V 2.18.2), and
//! take a read after a texture atomic for an equal one before it. A Metal buffer's views say so
//! where they are declared. Of set 1's arrays, those of one shape and numeric type may hold one
//! texture at an element (`lower::texture::slot`): a texture atomic's `R32ui` or `R32i` array and
//! the formatless array the same textures are read and written through. The others hold, at any
//! element, a texture no access of these may reach, and stay undecorated, as an array does that the
//! lowering states to be reached apart (`ModuleBuilder::apart`): the `R32ui` one of the texture
//! buffers held as words, where no texture atomic shares it.

use std::collections::{BTreeMap, BTreeSet};

use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, ResourceKind, ResourceSlot, SampledType,
    StorageFormatClass,
};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, TypeId, Value};
use crate::spirv::ir::{
    ExecModel, GlobalKind, ImageUsage, Inst, RayQueryInst, StorageClass, Type, TypedModule,
    ValueOrigin,
};

/// Which kind of storage resource a variable is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Buffer,
    Image,
}

/// The storage resource variables whose memory the module docs' rules decorate.
#[derive(Debug, Default)]
pub(super) struct Decorated {
    /// `NonWritable`: of a graphics module (vertex, tessellation, or fragment), the variables of the
    /// bindings nothing writes; of a compute module, the variables of its unwritten buffer bindings
    /// that nothing writes.
    pub(super) read_only: BTreeSet<GlobalId>,
    /// `Aliased`: the storage image arrays, two or more, that may hold one texture the module
    /// writes through one of them.
    pub(super) aliased: BTreeSet<GlobalId>,
}

/// `slot` of a resource of kind `kind` with `f` of its class, where it is one of set 1's storage
/// image arrays: what those of one binding, or of one texture, have in common names them all.
fn with_heap_class(
    kind: Kind,
    slot: ResourceSlot,
    f: impl FnOnce(ImageHandleClass) -> ImageHandleClass,
) -> ResourceSlot {
    match slot.kind {
        ResourceKind::Heap(HandleClass::Image(class)) if kind == Kind::Image => ResourceSlot {
            kind: ResourceKind::Heap(HandleClass::Image(f(class))),
            ..slot
        },
        _ => slot,
    }
}

/// `slot` with the class every variable of its descriptor binding has: set 1 holds its storage
/// texel buffers in one binding and its other storage images in another, whatever their classes.
fn binding(kind: Kind, slot: ResourceSlot) -> ResourceSlot {
    with_heap_class(kind, slot, |class| ImageHandleClass {
        dim: match class.dim {
            ImageDim::Buffer => ImageDim::Buffer,
            _ => ImageDim::D2,
        },
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access: ImageAccess::Storage,
        format: StorageFormatClass::Unknown,
    })
}

/// `slot` with the class every array that may hold its textures has: its own, the format aside.
fn textures(kind: Kind, slot: ResourceSlot) -> ResourceSlot {
    with_heap_class(kind, slot, |class| ImageHandleClass {
        format: StorageFormatClass::Unknown,
        ..class
    })
}

/// The variables of `m` each rule of the module docs decorates.
pub(super) fn decorated(m: &TypedModule) -> BResult<Decorated> {
    let mut out = Decorated::default();
    let compute = matches!(m.entry.model, ExecModel::GLCompute);
    let mut resources: Vec<(GlobalId, Kind, ResourceSlot)> = Vec::new();
    // The storage images by the textures they may hold.
    let mut images: BTreeMap<ResourceSlot, Vec<GlobalId>> = BTreeMap::new();
    let mut asked = false;
    for (i, g) in m.globals.iter().enumerate() {
        let GlobalKind::Resource(slot) = g.kind else {
            continue;
        };
        let kind = match g.class {
            StorageClass::StorageBuffer => Some(Kind::Buffer),
            StorageClass::UniformConstant if storage_image(m, g.pointee)? => Some(Kind::Image),
            _ => None,
        };
        if let (Some(kind), Ok(i)) = (kind, u32::try_from(i)) {
            let g = GlobalId::new(i);
            resources.push((g, kind, slot));
            asked |= !compute || m.unwritten_buffers.contains(&slot);
            if kind == Kind::Image && !m.apart.contains(&g) {
                images.entry(textures(kind, slot)).or_default().push(g);
            }
        }
    }
    images.retain(|_, held| held.len() > 1);
    if !asked && images.is_empty() {
        return Ok(out);
    }
    let writes = Writes::of(m)?;
    for held in images.into_values() {
        if held.iter().any(|g| writes.reach(*g, Kind::Image)) {
            out.aliased.extend(held);
        }
    }
    // A binding is written when any of its variables is.
    let written: BTreeSet<ResourceSlot> = resources
        .iter()
        .filter(|(g, kind, _)| writes.reach(*g, *kind))
        .map(|(_, kind, slot)| binding(*kind, *slot))
        .collect();
    for (g, kind, slot) in resources {
        if (!compute || m.unwritten_buffers.contains(&slot))
            && !written.contains(&binding(kind, slot))
        {
            out.read_only.insert(g);
        }
    }
    Ok(out)
}

/// The resource variables a module's writes may reach.
struct Writes {
    /// The variables a write traces to.
    written: BTreeSet<GlobalId>,
    /// The kinds some write does not trace to one variable of: it may reach every one.
    every: BTreeSet<Kind>,
}

impl Writes {
    /// Whether a write may reach variable `g` of kind `kind`.
    fn reach(&self, g: GlobalId, kind: Kind) -> bool {
        self.every.contains(&kind) || self.written.contains(&g)
    }

    fn of(m: &TypedModule) -> BResult<Writes> {
        // What each traced value derives from.
        let mut from: BTreeMap<Value, Value> = BTreeMap::new();
        for b in &m.blocks {
            for node in &b.insts {
                let Some(r) = node.result else { continue };
                match &node.inst {
                    Inst::AccessChain { base, .. } => {
                        from.insert(r, *base);
                    }
                    Inst::ImageTexelPointer { image, .. } => {
                        from.insert(r, *image);
                    }
                    Inst::Load { ptr, .. } if is_image(m, m.value(r)?.ty)? => {
                        from.insert(r, *ptr);
                    }
                    _ => {}
                }
            }
        }
        let root = |mut v: Value| -> BResult<Option<GlobalId>> {
            // Each step moves to an operand defined earlier in the derivation; the map is finite, so
            // the walk ends within its size.
            for _ in 0..=from.len() {
                match m.value(v)?.origin {
                    ValueOrigin::Global(g) => return Ok(Some(g)),
                    ValueOrigin::Inst(_) => match from.get(&v) {
                        Some(b) => v = *b,
                        None => return Ok(None),
                    },
                    _ => return Ok(None),
                }
            }
            Ok(None)
        };
        let mut writes = Writes {
            written: BTreeSet::new(),
            every: BTreeSet::new(),
        };
        let mut write = |v: Value, kind: Kind| -> BResult<()> {
            match root(v)? {
                Some(g) => {
                    writes.written.insert(g);
                }
                None => {
                    writes.every.insert(kind);
                }
            }
            Ok(())
        };
        for b in &m.blocks {
            for node in &b.insts {
                match memory_write(&node.inst) {
                    Some(Write::Pointer(ptr)) => match pointer_class(m, ptr)? {
                        Some(StorageClass::StorageBuffer) => write(ptr, Kind::Buffer)?,
                        Some(StorageClass::Image) => write(ptr, Kind::Image)?,
                        _ => {}
                    },
                    Some(Write::Image(image)) => write(image, Kind::Image)?,
                    None => {}
                }
            }
        }
        Ok(writes)
    }
}

/// The memory an instruction writes.
enum Write {
    /// Through a pointer (a store, memory copy destination, or atomic).
    Pointer(Value),
    /// Through an image value (`OpImageWrite`).
    Image(Value),
}

/// What `inst` writes, if anything. The match is exhaustive on purpose: a new instruction must
/// be classified here, so a write can never be mistaken for a read and its variable decorated
/// `NonWritable`. A call writes nothing itself; the callee's own writes are seen through its
/// parameters, which never trace to a variable.
fn memory_write(inst: &Inst) -> Option<Write> {
    match inst {
        Inst::Store { ptr, .. }
        | Inst::AtomicStore { ptr, .. }
        | Inst::Atomic { ptr, .. }
        | Inst::AtomicCompareExchange { ptr, .. } => Some(Write::Pointer(*ptr)),
        Inst::ImageWrite { image, .. } => Some(Write::Image(*image)),
        // Initializing, proceeding, and confirming update the query's own state.
        Inst::RayQuery(
            RayQueryInst::Initialize { query, .. }
            | RayQueryInst::Proceed { query }
            | RayQueryInst::Confirm { query },
        ) => Some(Write::Pointer(*query)),
        Inst::RayQuery(RayQueryInst::Get { .. }) => None,
        Inst::Load { .. }
        | Inst::Unary { .. }
        | Inst::Binary { .. }
        | Inst::Select { .. }
        | Inst::BitFieldInsert { .. }
        | Inst::BitFieldExtract { .. }
        | Inst::Convert { .. }
        | Inst::CompositeConstruct { .. }
        | Inst::CompositeExtract { .. }
        | Inst::CompositeInsert { .. }
        | Inst::VectorExtractDynamic { .. }
        | Inst::VectorInsertDynamic { .. }
        | Inst::VectorShuffle { .. }
        | Inst::Undef
        | Inst::AccessChain { .. }
        | Inst::ArrayLength { .. }
        | Inst::Call { .. }
        | Inst::AtomicLoad { .. }
        | Inst::ImageTexelPointer { .. }
        | Inst::ControlBarrier { .. }
        | Inst::MemoryBarrier { .. }
        | Inst::SampledImage { .. }
        | Inst::Image(_)
        | Inst::ImageSample { .. }
        | Inst::ColorAttachmentRead { .. }
        | Inst::ImageFetch { .. }
        | Inst::ImageGather { .. }
        | Inst::ImageDrefGather { .. }
        | Inst::ImageRead { .. }
        | Inst::ImageQuery { .. }
        | Inst::ImageQueryLod { .. }
        | Inst::Derivative { .. }
        | Inst::Group { .. }
        | Inst::Glsl { .. }
        | Inst::BeginInterlock
        | Inst::EndInterlock
        | Inst::DemoteToHelperInvocation
        | Inst::IsHelperInvocation
        | Inst::SetMeshOutputs { .. } => None,
    }
}

/// The storage class of pointer value `v` (`None` for a non-pointer).
fn pointer_class(m: &TypedModule, v: Value) -> BResult<Option<StorageClass>> {
    Ok(match m.types.get(m.value(v)?.ty)? {
        Type::Pointer { class, .. } => Some(*class),
        _ => None,
    })
}

fn is_image(m: &TypedModule, t: TypeId) -> BResult<bool> {
    Ok(matches!(m.types.get(t)?, Type::Image(_)))
}

/// Whether `t` is a storage image (or storage texel buffer), or an array of them.
fn storage_image(m: &TypedModule, t: TypeId) -> BResult<bool> {
    let mut t = t;
    loop {
        match m.types.get(t)? {
            Type::Array { elem, .. } | Type::RuntimeArray { elem, .. } => t = *elem,
            Type::Image(i) => return Ok(i.usage == ImageUsage::Storage),
            _ => return Ok(false),
        }
    }
}
