//! One load of a storage image's handle for all the accesses of a function that name the same
//! image.
//!
//! The lowering loads a slot's image at each access. An access in a branch and one after it then
//! hold two loads of one descriptor, which a driver's compiler may treat as two images: where it
//! cannot tell that the array index is the same in every lane of the subgroup, it works each
//! access's image out lane by lane.
//!
//! [`share_image_loads`] makes the loads of one storage image one, in a function that loads it
//! more than once, when all of the following hold. Each is read from the module's structure:
//!
//! - **An element of a module-scope array of storage images**, or a storage image variable of its
//!   own, reached by a chain of one index.
//! - **The same element.** The loads read the same variable, at indices computed the same way
//!   from the same values, through chains that are all `NonUniform` or none. A value read again
//!   from memory the module states nothing writes ([`Numbers::is_unwritten`]) is the same value: a
//!   resource ID in an argument buffer, which Metal's compiler reads again after each texture
//!   write. One read again from other memory is another.
//!
//! The one load stands in the first of the loads' blocks where that dominates the others, else at
//! the end of the nearest block that dominates them, with the computation of its index.
//!
//! A load of an image's handle reads no texel. Still, the handle a program reads from memory may be
//! anything in a lane that makes no access through it, so a `NonUniform` element is loaded, and its
//! index computed, only where an access of it always follows: two accesses in the two arms of a
//! branch keep a load each, unless one after the branch makes them one. A pushed resource ID names
//! an element in every lane, so its load may stand ahead of a branch that skips each access.
//!
//! The pass runs after `spirv::roll`, which takes regions that each access an image of their own,
//! loaded inside the region.

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use crate::budget::Meter;
use crate::error::Error;
use crate::graph::{Cfg, DomTree, Graph, PostDomTree};
use crate::spirv::dead::removable;
use crate::spirv::ids::{BlockId, FuncId, GlobalId, TypeId, Value};
use crate::spirv::ir::{
    GlobalKind, GlobalVar, ImageUsage, Inst, InstNode, MemAccess, StorageClass, Type, TypedModule,
    UnOp, ValueOrigin,
};

/// How deep an index's computation may go: a deeper one keeps its loads (a bound on the walk).
const MAX_DEPTH: u32 = 64;

/// The image a load reads: its variable, the index of its element (`None`: the variable is the
/// image), and whether the element is chosen `NonUniform`.
type Element = (GlobalId, Option<Value>, bool);

/// Loads that become one: their values, each with its place among the function's loads of the
/// image, in that order, and the block of the one load, by its place in the function's layout.
struct Group {
    loads: Vec<(usize, Value)>,
    home: u32,
}

/// Make the loads of one storage image one in each function of `m` (the module docs). Returns the
/// loads removed.
pub fn share_image_loads(m: &mut TypedModule, meter: &mut Meter) -> Result<u32, Error> {
    let images: Vec<bool> = m.globals.iter().map(|g| is_storage_images(m, g)).collect();
    if !images.contains(&true) {
        return Ok(0);
    }
    let bytes = (m.values.len()).saturating_mul(std::mem::size_of::<u32>());
    meter.charge(bytes)?;
    let shared = share(m, &images, meter);
    meter.release(bytes);
    let shared = shared?;
    if shared > 0 {
        // The chains and index computations of the loads that left.
        crate::spirv::dead::remove_dead_keeping(m, &[], meter)?;
    }
    Ok(shared)
}

fn share(m: &mut TypedModule, images: &[bool], meter: &mut Meter) -> Result<u32, Error> {
    let mut places = m.places();
    let mut shared = 0u32;
    for f in 0..m.functions.len() {
        let func = FuncId::new(u32::try_from(f).unwrap_or(u32::MAX));
        let groups = groups(m, func, images, &places, meter)?;
        if groups.is_empty() {
            continue;
        }
        let mut to: HashMap<Value, Value> = HashMap::new();
        for group in &groups {
            if let Some((&(_, first), rest)) = group.loads.split_first() {
                raise(m, func, (first, group.home), &mut places);
                to.extend(rest.iter().map(|&(_, v)| (v, first)));
            }
        }
        shared = shared.saturating_add(u32::try_from(to.len()).unwrap_or(u32::MAX));
        redirect(m, func, &to, &mut places, meter)?;
    }
    Ok(shared)
}

/// The loads of `func` that become one, for each load that stays with others gone.
fn groups(
    m: &TypedModule,
    func: FuncId,
    images: &[bool],
    places: &[u32],
    meter: &mut Meter,
) -> Result<Vec<Group>, Error> {
    let Some(f) = m.functions.get(func.index()) else {
        return Ok(Vec::new());
    };
    let mut numbers = Numbers {
        m,
        places,
        names: HashMap::new(),
        seen: HashMap::new(),
    };
    let mut at: HashMap<Element, usize> = HashMap::new();
    // Each image, whether its element is chosen `NonUniform`, and its loads.
    let mut found: Vec<(bool, Vec<Group>)> = Vec::new();
    for (home, b) in (0u32..).zip(&f.blocks) {
        let Some(block) = m.blocks.get(b.index()) else {
            continue;
        };
        meter.tick(u32::try_from(block.insts.len()).unwrap_or(u32::MAX))?;
        for node in &block.insts {
            let (Some(v), Inst::Load { ptr, access }) = (node.result, &node.inst) else {
                continue;
            };
            if *access != MemAccess::default() {
                continue;
            }
            let Some(element) = numbers.element(*ptr, images) else {
                continue;
            };
            let next = found.len();
            let i = *at.entry(element).or_insert(next);
            if i == next {
                found.push((element.2, Vec::new()));
            }
            if let Some((_, loads)) = found.get_mut(i) {
                let nth = loads.len();
                loads.push(Group {
                    loads: vec![(nth, v)],
                    home,
                });
            }
        }
    }
    found.retain(|(_, loads)| loads.len() > 1);
    if found.is_empty() {
        return Ok(Vec::new());
    }
    let graph = Blocks {
        m,
        blocks: &f.blocks,
        layout: layout(&f.blocks),
    };
    let cfg = Cfg::build(&graph, meter)?;
    let flow = Flow::of(&cfg, meter);
    meter.release(cfg.ledger_bytes());
    let flow = flow?;
    let joined = found
        .into_iter()
        .map(|(non_uniform, loads)| flow.join(loads, non_uniform, meter))
        .collect::<Result<Vec<_>, Error>>();
    meter.release(flow.dom.ledger_bytes());
    meter.release(flow.post.ledger_bytes());
    let mut groups: Vec<Group> = joined?.into_iter().flatten().collect();
    groups.retain(|g| g.loads.len() > 1);
    Ok(groups)
}

/// A function's blocks as a graph over their places in its layout.
struct Blocks<'m> {
    m: &'m TypedModule,
    blocks: &'m [BlockId],
    layout: HashMap<BlockId, u32>,
}

impl Graph for Blocks<'_> {
    type Node = u32;

    fn node_count(&self) -> usize {
        self.blocks.len()
    }

    fn entry(&self) -> u32 {
        0
    }

    fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        (self.blocks.get(node as usize))
            .and_then(|b| self.m.blocks.get(b.index()))
            .into_iter()
            .flat_map(|b| b.term.targets())
            .filter_map(|t| self.layout.get(&t).copied())
    }
}

/// Each block's place in its function's layout, where a block follows every block that dominates it.
fn layout(blocks: &[BlockId]) -> HashMap<BlockId, u32> {
    blocks.iter().copied().zip(0u32..).collect()
}

/// Which blocks of a function every path to a block, and from it, passes.
struct Flow {
    dom: DomTree<u32>,
    post: PostDomTree<u32>,
}

impl Flow {
    fn of(cfg: &Cfg<u32>, meter: &mut Meter) -> Result<Flow, Error> {
        let dom = DomTree::compute(cfg, meter)?;
        match PostDomTree::compute(cfg, meter) {
            Ok(post) => Ok(Flow { dom, post }),
            Err(e) => {
                meter.release(dom.ledger_bytes());
                Err(e.into())
            }
        }
    }

    /// `groups`, the loads of one image, made as few as they can be: two become one in the nearest
    /// block that dominates both, where the image is loaded in every lane (not `non_uniform`) or one
    /// of the two always follows.
    fn join(
        &self,
        groups: Vec<Group>,
        non_uniform: bool,
        meter: &mut Meter,
    ) -> Result<Vec<Group>, Error> {
        let mut joined: Vec<Group> = Vec::new();
        for mut group in groups {
            let mut i = 0usize;
            while let Some(other) = joined.get(i) {
                let home = self.above(other.home, group.home, meter)?;
                let home = home.filter(|&home| {
                    let follows = |b: u32| b == home || self.post.post_dominates(b, home);
                    !non_uniform || follows(other.home) || follows(group.home)
                });
                match home {
                    Some(home) => {
                        // Higher up, it may dominate one it did not before.
                        group.home = home;
                        group.loads.extend(joined.swap_remove(i).loads);
                        i = 0;
                    }
                    None => i = i.saturating_add(1),
                }
            }
            joined.push(group);
        }
        for group in &mut joined {
            group.loads.sort_unstable_by_key(|&(at, _)| at);
        }
        Ok(joined)
    }

    /// The nearest block that dominates both `a` and `b`; `None` where no path reaches one.
    fn above(&self, mut a: u32, b: u32, meter: &mut Meter) -> Result<Option<u32>, Error> {
        while !self.dom.dominates(a, b) {
            meter.tick(1)?;
            match self.dom.idom(a) {
                Some(up) => a = up,
                None => return Ok(None),
            }
        }
        Ok(Some(a))
    }
}

/// The values of a function, each named by the first one computed the same way.
struct Numbers<'m> {
    m: &'m TypedModule,
    places: &'m [u32],
    names: HashMap<Value, Value>,
    seen: HashMap<(Inst, TypeId), Value>,
}

impl Numbers<'_> {
    /// The storage image `ptr` points at.
    fn element(&mut self, ptr: Value, images: &[bool]) -> Option<Element> {
        let global = |v: Value| match self.m.values.get(v.index())?.origin {
            ValueOrigin::Global(g) if images.get(g.index()) == Some(&true) => Some(g),
            _ => None,
        };
        if let Some(g) = global(ptr) {
            return Some((g, None, false));
        }
        let Inst::AccessChain {
            base,
            indices,
            non_uniform,
            ..
        } = &self.m.placed(self.places, ptr)?.inst
        else {
            return None;
        };
        let (g, [index]) = (global(*base)?, &indices[..]) else {
            return None;
        };
        Some((g, Some(self.number(*index, 0)), *non_uniform))
    }

    /// The value that stands for `v`: the first computed as it is.
    fn number(&mut self, v: Value, depth: u32) -> Value {
        if let Some(&name) = self.names.get(&v) {
            return name;
        }
        let name = self.first_like(v, depth);
        self.names.insert(v, name);
        name
    }

    fn first_like(&mut self, v: Value, depth: u32) -> Value {
        let (Some(def), Some(node)) = (self.m.values.get(v.index()), self.m.placed(self.places, v))
        else {
            return v;
        };
        let same = match &node.inst {
            // Each undefined value is its own.
            Inst::Undef => false,
            Inst::Load { ptr, access } => {
                !access.volatile && access.make_visible.is_none() && self.is_unwritten(*ptr)
            }
            inst => removable(inst),
        };
        if !same || depth >= MAX_DEPTH {
            return v;
        }
        if let Inst::Unary {
            op: UnOp::CopyObject,
            a,
        } = node.inst
        {
            return self.number(a, depth.saturating_add(1));
        }
        let mut inst = node.inst.clone();
        inst.for_each_value_mut(|o| *o = self.number(*o, depth.saturating_add(1)));
        *self.seen.entry((inst, def.ty)).or_insert(v)
    }

    /// Whether `ptr` points into memory that nothing writes while the module runs: push constants,
    /// a uniform view, a buffer binding the lowering states unwritten
    /// ([`ModuleBuilder::unwritten_buffer`](crate::spirv::builder::ModuleBuilder::unwritten_buffer)),
    /// or a device-address place whose block is `NonWritable`
    /// ([`FunctionBuilder::device_place_read_only`](crate::spirv::builder::FunctionBuilder::device_place_read_only)).
    fn is_unwritten(&self, mut ptr: Value) -> bool {
        for _ in 0..MAX_DEPTH {
            let Some(def) = self.m.values.get(ptr.index()) else {
                return false;
            };
            if let ValueOrigin::Global(g) = def.origin {
                return self
                    .m
                    .globals
                    .get(g.index())
                    .is_some_and(|g| match g.class {
                        StorageClass::PushConstant | StorageClass::Uniform => true,
                        StorageClass::StorageBuffer => matches!(
                            g.kind,
                            GlobalKind::Resource(slot) if self.m.unwritten_buffers.contains(&slot)
                        ),
                        _ => false,
                    });
            }
            match self.m.placed(self.places, ptr).map(|node| &node.inst) {
                Some(Inst::AccessChain { base, .. }) => ptr = *base,
                Some(Inst::Convert { .. }) => {
                    let Ok(Type::Pointer { pointee, .. }) = self.m.types.get(def.ty) else {
                        return false;
                    };
                    return matches!(
                        self.m.types.get(*pointee),
                        Ok(Type::Struct { layout: Some(l), .. }) if l.non_writable
                    );
                }
                _ => return false,
            }
        }
        false
    }
}

/// Have load `v` of `func` in the block at place `home` of its layout: at its end, with the
/// instructions its address needs, where it stands in a later one.
fn raise(m: &mut TypedModule, func: FuncId, (v, home): (Value, u32), places: &mut [u32]) {
    let Some(f) = m.functions.get(func.index()) else {
        return;
    };
    let Some(&into) = f.blocks.get(home as usize) else {
        return;
    };
    let layout = layout(&f.blocks);
    let block_of = |m: &TypedModule, v: Value| match m.values.get(v.index()).map(|d| d.origin) {
        Some(ValueOrigin::Inst(b)) if layout.get(&b).is_some_and(|&at| at > home) => Some(b),
        _ => None,
    };
    // Each instruction after the ones it reads.
    let mut order: Vec<Value> = Vec::new();
    let mut stack = vec![(v, false)];
    while let Some((v, ready)) = stack.pop() {
        if order.contains(&v) || block_of(m, v).is_none() {
            continue;
        }
        if ready {
            order.push(v);
            continue;
        }
        stack.push((v, true));
        if let Some(node) = m.placed(places, v) {
            node.inst.for_each_value(|o| stack.push((o, false)));
        }
    }
    for v in order {
        let Some(from) = block_of(m, v) else { continue };
        let node: Option<InstNode> = m.placed(places, v).cloned();
        let Some(node) = node else { continue };
        if let Some(b) = m.blocks.get_mut(from.index()) {
            b.insts.retain(|n| n.result != Some(v));
            b.place(places);
        }
        if let Some(b) = m.blocks.get_mut(into.index()) {
            b.insts.push(node);
            b.place(places);
        }
        if let Some(def) = m.values.get_mut(v.index()) {
            def.origin = ValueOrigin::Inst(into);
        }
    }
}

/// Have each instruction of `func` read `to`'s value in place of its key, and drop the loads that
/// define the keys. An image is no operand of a phi or a terminator.
fn redirect(
    m: &mut TypedModule,
    func: FuncId,
    to: &HashMap<Value, Value>,
    places: &mut [u32],
    meter: &mut Meter,
) -> Result<(), Error> {
    for block in m.blocks.iter_mut().filter(|b| b.func == func) {
        meter.tick(u32::try_from(block.insts.len()).unwrap_or(u32::MAX))?;
        block
            .insts
            .retain(|n| n.result.is_none_or(|r| !to.contains_key(&r)));
        for node in &mut block.insts {
            node.inst.for_each_value_mut(|v| {
                if let Some(&n) = to.get(v) {
                    *v = n;
                }
            });
        }
        block.place(places);
    }
    Ok(())
}

/// Whether `g` is a storage image, or an array of them, with a descriptor each.
fn is_storage_images(m: &TypedModule, g: &GlobalVar) -> bool {
    let image = match m.types.get(g.pointee) {
        Ok(Type::Array { elem, .. } | Type::RuntimeArray { elem, .. }) => *elem,
        _ => g.pointee,
    };
    g.class == StorageClass::UniformConstant
        && matches!(m.types.get(image), Ok(Type::Image(i)) if i.usage == ImageUsage::Storage)
}
