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
//! A read-only buffer's block is a type no written buffer's variable has ([`own_blocks`]), with its
//! members `NonWritable`, as a front end that declares one type a block writes it. The decoration is
//! the variable's, and two variables may share a block type, but NVIDIA's compiler (615.71.09, on an
//! RTX 5080) takes it for the variables of the type declared after it too: a load of a written buffer
//! then reads the word from before the module's own store.
//!
//! Two variables that reach one memory must both be `Aliased` where the module writes it: without
//! it a consumer may assume the write reaches nothing the other variable reads (SPIR-V 2.18.2), and
//! take a read after a texture atomic for an equal one before it. A Metal buffer's views are
//! `Aliased`, since two slots may be bound to one memory, but for the only view of a binding the
//! lowering states to be reached through no other (`ModuleBuilder::unaliased_buffer`): a store to
//! another buffer leaves what it holds, so a consumer may keep a value it read before the store.
//! Of set 1's arrays, those of one shape and numeric type may hold one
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
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::{GlobalId, TypeId, Value};
use crate::spirv::ir::{
    Decl, ExecModel, GlobalKind, ImageUsage, Inst, MemoryWrite, StorageClass, StructLayout, Type,
    TypedModule, ValueOrigin,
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
    /// `Aliased`: the storage views of a Metal buffer, the only view of an unaliased binding
    /// excepted, and the storage image arrays, two or more, that may hold one texture the module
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
    // The storage views of each Metal buffer.
    let mut buffers: BTreeMap<ResourceSlot, Vec<GlobalId>> = BTreeMap::new();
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
            if slot.kind == ResourceKind::Buffer && kind == Kind::Buffer {
                buffers.entry(slot).or_default().push(g);
            }
            if kind == Kind::Image && !m.apart.contains(&g) {
                images.entry(textures(kind, slot)).or_default().push(g);
            }
        }
    }
    for (slot, views) in buffers {
        if views.len() > 1 || !m.unaliased_buffers.contains(&slot) {
            out.aliased.extend(views);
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

/// `m` with each storage buffer variable of `read_only` that shares its block type with one that is
/// not given the read-only twin of the type: the same members and layout, each member `NonWritable`.
/// Every read-only variable of one type gets the same twin.
pub(super) fn own_blocks(
    mut m: TypedModule,
    read_only: &BTreeSet<GlobalId>,
) -> BResult<TypedModule> {
    let mut others: BTreeSet<TypeId> = BTreeSet::new();
    for (i, g) in m.globals.iter().enumerate() {
        let i = u32::try_from(i).map_err(|_| BuildError::IdSpaceExhausted)?;
        if g.class == StorageClass::StorageBuffer && !read_only.contains(&GlobalId::new(i)) {
            others.insert(g.pointee);
        }
    }
    for &g in read_only {
        let dangling = BuildError::Dangling(Dangling::Global(g));
        let var = m.globals.get_mut(g.index()).ok_or(dangling)?;
        if !others.contains(&var.pointee) {
            continue;
        }
        let Type::Struct {
            members,
            layout: Some(layout),
        } = m.types.get(var.pointee)?
        else {
            continue;
        };
        let twin = Type::Struct {
            members: members.clone(),
            layout: Some(StructLayout {
                non_writable: true,
                ..layout.clone()
            }),
        };
        let (block, _) = m.types.intern(twin, &m.consts)?;
        let pointer = Type::Pointer {
            class: var.class,
            pointee: block,
        };
        let (pointer, _) = m.types.intern(pointer, &m.consts)?;
        (var.pointee, var.ptr_ty) = (block, pointer);
        let dangling = BuildError::Dangling(Dangling::Value(var.value));
        m.values.get_mut(var.value.index()).ok_or(dangling)?.ty = pointer;
        declare_before(&mut m.decls, g, &[block, pointer]);
    }
    Ok(m)
}

/// Have `types`, in this order, declared before variable `g`, the ones declared after it moved.
fn declare_before(decls: &mut Vec<Decl>, g: GlobalId, types: &[TypeId]) {
    for &t in types {
        let var = decls.iter().position(|d| *d == Decl::Global(g));
        let held = decls.iter().position(|d| *d == Decl::Type(t));
        let Some(var) = var else { return };
        match held {
            Some(at) if at < var => {}
            Some(at) => {
                decls.remove(at);
                decls.insert(var, Decl::Type(t));
            }
            None => decls.insert(var, Decl::Type(t)),
        }
    }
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
                match node.inst.memory_write() {
                    Some(MemoryWrite::Pointer(ptr)) => match m.pointer(ptr)?.0 {
                        StorageClass::StorageBuffer => write(ptr, Kind::Buffer)?,
                        StorageClass::Image => write(ptr, Kind::Image)?,
                        _ => {}
                    },
                    Some(MemoryWrite::Image(image)) => write(image, Kind::Image)?,
                    None => {}
                }
            }
        }
        Ok(writes)
    }
}

fn is_image(m: &TypedModule, t: TypeId) -> BResult<bool> {
    Ok(matches!(m.types.get(t)?, Type::Image(_)))
}

/// Whether `t` is a storage image (or storage texel buffer), or an array of them.
fn storage_image(m: &TypedModule, t: TypeId) -> BResult<bool> {
    let held = m.types.get(m.types.inside_arrays(t)?)?;
    Ok(matches!(held, Type::Image(i) if i.usage == ImageUsage::Storage))
}
