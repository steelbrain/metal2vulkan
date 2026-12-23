//! Typed edits of a finished [`TypedModule`] for IR→IR transforms.
//!
//! A transform decides *what* to change from its own analysis; the edit checks that each change
//! names what it claims to (the right opcode on the right variable of the right function) and
//! applies it whole, then re-derives the entry interface and requirements. Everything else, such as
//! dominance, stays the transform's argument and the finalize verifier's check.

use crate::spirv::error::{BResult, BuildError, Dangling, OperandRule};
use crate::spirv::ids::{BlockId, ConstId, FuncId, TypeId, Value, VarId};
use crate::spirv::ir::{
    Decl, ExecMode, Inst, InstNode, Merge, Shape, TypedModule, UnOp, ValueDef, ValueOrigin,
};
use crate::spirv::requirements::{interface, recorded, ModuleView};

/// An instruction position: index `index` of block `block`'s instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstAt {
    pub block: BlockId,
    pub index: usize,
}

/// A single-store promotion of one `Function` variable: its only store is removed,
/// each of its loads becomes `OpCopyObject` of the stored value (keeping the load's result, so no
/// use has to be rewritten), and the variable leaves its function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Promotion {
    /// The function owning the variable.
    pub func: FuncId,
    pub var: VarId,
    /// The variable's one `OpStore`.
    pub store: InstAt,
    /// Every `OpLoad` of the variable.
    pub loads: Vec<InstAt>,
}

impl TypedModule {
    /// Apply `promotions`. Each variable must be a `Function` variable of its function, promoted
    /// once; its store and loads must be an `OpStore`/`OpLoad` through the variable's pointer in
    /// blocks of that function; and its type must be one `OpCopyObject` accepts. The caller
    /// guarantees that each store dominates its loads; the verifier checks the result. Nothing
    /// changes when a check fails. The entry interface and requirements are recorded again once,
    /// from the changed module and the module's own subgroup requirement
    /// (`requirements::recorded`), so the plan's subgroup facts survive the edit.
    pub fn apply_promotions(&mut self, promotions: &[Promotion]) -> BResult<()> {
        let mut vars: Vec<(FuncId, VarId)> = promotions.iter().map(|p| (p.func, p.var)).collect();
        vars.sort_unstable();
        if let Some(w) = vars
            .windows(2)
            .find(|w| w.first().map(|x| x.1) == w.get(1).map(|x| x.1))
        {
            let dup = w.first().map_or(VarId::new(0), |x| x.1);
            return Err(BuildError::Dangling(Dangling::Var(dup)));
        }
        // Check everything first, collecting the stored values.
        let mut stored = Vec::with_capacity(promotions.len());
        for p in promotions {
            let var = self
                .vars
                .get(p.var.index())
                .ok_or(BuildError::Dangling(Dangling::Var(p.var)))?;
            if var.func != p.func {
                return Err(BuildError::Dangling(Dangling::Var(p.var)));
            }
            let facts = self.types.facts(var.pointee)?;
            if !matches!(
                facts.shape,
                Shape::Plain | Shape::Implicit | Shape::Explicit
            ) || facts.runtime_sized
            {
                return Err(operand(crate::spv::Op::CopyObject));
            }
            let value = match &self.inst_in(p.func, p.store)?.inst {
                Inst::Store { ptr, value, .. } if *ptr == var.value => *value,
                _ => return Err(operand(crate::spv::Op::Store)),
            };
            for at in &p.loads {
                match &self.inst_in(p.func, *at)?.inst {
                    Inst::Load { ptr, .. } if *ptr == var.value => {}
                    _ => return Err(operand(crate::spv::Op::Load)),
                }
            }
            stored.push(value);
        }
        // Every promoted variable is still declared by its function.
        let mut i = 0;
        while let Some(&(func, _)) = vars.get(i) {
            let n = vars
                .get(i..)
                .unwrap_or(&[])
                .iter()
                .take_while(|x| x.0 == func)
                .count();
            let group = vars.get(i..i + n).unwrap_or(&[]);
            let f = self
                .functions
                .get(func.index())
                .ok_or(BuildError::Dangling(Dangling::Func(func)))?;
            let listed = f
                .vars
                .iter()
                .filter(|v| group.binary_search(&(func, **v)).is_ok())
                .count();
            if listed != n {
                let missing = group
                    .iter()
                    .find(|(_, v)| !f.vars.contains(v))
                    .map_or(VarId::new(0), |x| x.1);
                return Err(BuildError::Dangling(Dangling::Var(missing)));
            }
            i += n;
        }
        // Loads become copies in place (indices do not move); stores are removed afterwards.
        let mut removals = Vec::with_capacity(promotions.len());
        for (p, value) in promotions.iter().zip(&stored) {
            for at in &p.loads {
                self.inst_mut(*at)?.inst = Inst::Unary {
                    op: UnOp::CopyObject,
                    a: *value,
                };
            }
            removals.push(p.store);
        }
        removals.sort_unstable();
        self.drop_insts(&removals)?;
        for (fi, f) in self.functions.iter_mut().enumerate() {
            let func = FuncId::new(u32::try_from(fi).unwrap_or(u32::MAX));
            if vars.binary_search_by_key(&func, |x| x.0).is_ok() {
                f.vars.retain(|v| vars.binary_search(&(func, *v)).is_err());
            }
        }
        self.rederive()
    }

    /// Replace each instruction of `copies` by `OpCopyObject` of its value, then remove the
    /// instructions at `insts`, the phis at `phis` (block, index), the declarations of the
    /// constants `consts` and of the types `types`, and the functions `funcs`, each named once. A
    /// replaced instruction must be one [`removable`](crate::spirv::dead::removable) names, with
    /// a result of the value's type, and is not removed. Every removed instruction must have a
    /// result and be one [`removable`](crate::spirv::dead::removable) names or a call of a function
    /// [`pure_functions`](crate::spirv::dead::pure_functions) names pure; every constant must be a
    /// declared one [`removable_const`](crate::spirv::dead::removable_const) names. A removed
    /// constant is no longer interned ([`Consts::forget`](crate::spirv::ir::Consts::forget)), so
    /// the interner never hands out a constant the module no longer declares. A removed function
    /// is not the entry, and no instruction that stays calls it; it leaves with its blocks and
    /// variables, the loops, tangle entries, and switch headers in it, and the ids of the
    /// functions, blocks, and variables that stay are renumbered densely in their order, so the
    /// module serializes as if the function had never been built. Its parameters, variables, and
    /// results keep their values, now of origin [`ValueOrigin::Removed`]. The caller guarantees
    /// that nothing outside the removed set reads a removed result or constant; the verifier and
    /// the serializer check the result. Nothing changes when a check fails. The entry interface
    /// and requirements are recorded again once, as after [`TypedModule::apply_promotions`].
    pub fn remove_dead(
        &mut self,
        insts: &[InstAt],
        phis: &[(BlockId, usize)],
        consts: &[ConstId],
        types: &[TypeId],
        copies: &[(InstAt, Value)],
        funcs: &[FuncId],
    ) -> BResult<()> {
        let mut insts = insts.to_vec();
        insts.sort_unstable();
        let mut phis = phis.to_vec();
        phis.sort_unstable();
        let mut consts = consts.to_vec();
        consts.sort_unstable();
        if insts.windows(2).any(|w| w.first() == w.get(1))
            || phis.windows(2).any(|w| w.first() == w.get(1))
            || consts.windows(2).any(|w| w.first() == w.get(1))
        {
            return Err(operand(crate::spv::Op::Nop));
        }
        let declared = self
            .decls
            .iter()
            .filter(|d| matches!(d, Decl::Const(c) if consts.binary_search(c).is_ok()))
            .count();
        if declared != consts.len() {
            return Err(operand(crate::spv::Op::Constant));
        }
        for c in &consts {
            if !crate::spirv::dead::removable_const(self.consts.get(*c)?) {
                return Err(operand(crate::spv::Op::Constant));
            }
        }
        let mut types = types.to_vec();
        types.sort_unstable();
        let declared = self
            .decls
            .iter()
            .filter(|d| matches!(d, Decl::Type(t) if types.binary_search(t).is_ok()))
            .count();
        if types.windows(2).any(|w| w.first() == w.get(1)) || declared != types.len() {
            return Err(operand(crate::spv::Op::TypeVector));
        }
        let mut funcs = funcs.to_vec();
        funcs.sort_unstable();
        if funcs.windows(2).any(|w| w.first() == w.get(1))
            || funcs.binary_search(&self.entry.func).is_ok()
            || funcs
                .iter()
                .any(|f| self.functions.get(f.index()).is_none())
        {
            return Err(operand(crate::spv::Op::Function));
        }
        // A copy replaces a removable instruction that stays, by a value of its type.
        let mut copied: Vec<InstAt> = copies.iter().map(|(at, _)| *at).collect();
        copied.sort_unstable();
        if copied.windows(2).any(|w| w.first() == w.get(1))
            || copied.iter().any(|at| insts.binary_search(at).is_ok())
        {
            return Err(operand(crate::spv::Op::CopyObject));
        }
        for (at, to) in copies {
            let node = self
                .blocks
                .get(at.block.index())
                .and_then(|b| b.insts.get(at.index))
                .ok_or(BuildError::Dangling(Dangling::Block(at.block)))?;
            let Some(r) = node.result else {
                return Err(operand(crate::spv::Op::CopyObject));
            };
            let ty = self.value(r)?.ty;
            let facts = self.types.facts(ty)?;
            if !crate::spirv::dead::removable(&node.inst)
                || self.value(*to)?.ty != ty
                || !matches!(
                    facts.shape,
                    Shape::Plain | Shape::Implicit | Shape::Explicit
                )
                || facts.runtime_sized
            {
                return Err(operand(crate::spv::Op::CopyObject));
            }
        }
        let pure = crate::spirv::dead::pure_functions(self);
        for at in &insts {
            let node = self
                .blocks
                .get(at.block.index())
                .and_then(|b| b.insts.get(at.index))
                .ok_or(BuildError::Dangling(Dangling::Block(at.block)))?;
            if node.result.is_none() || !crate::spirv::dead::removable_with(&node.inst, &pure) {
                return Err(operand(crate::spv::Op::Nop));
            }
        }
        // No instruction that stays calls a removed function.
        if !funcs.is_empty() {
            for (bi, b) in self.blocks.iter().enumerate() {
                if funcs.binary_search(&b.func).is_ok() {
                    continue;
                }
                let block = BlockId::new(u32::try_from(bi).unwrap_or(u32::MAX));
                for (index, node) in b.insts.iter().enumerate() {
                    if let Inst::Call { func, .. } = node.inst {
                        if funcs.binary_search(&func).is_ok()
                            && insts.binary_search(&InstAt { block, index }).is_err()
                        {
                            return Err(BuildError::Dangling(Dangling::Func(func)));
                        }
                    }
                }
            }
        }
        for (block, index) in &phis {
            if self
                .blocks
                .get(block.index())
                .and_then(|b| b.phis.get(*index))
                .is_none()
            {
                return Err(BuildError::Dangling(Dangling::Block(*block)));
            }
        }
        for (at, to) in copies {
            self.inst_mut(*at)?.inst = Inst::Unary {
                op: UnOp::CopyObject,
                a: *to,
            };
        }
        self.drop_insts(&insts)?;
        for gone in phis.chunk_by(|a, b| a.0 == b.0) {
            if let Some(b) = (gone.first()).and_then(|(b, _)| self.blocks.get_mut(b.index())) {
                drop_at(&mut b.phis, gone.iter().map(|(_, index)| *index));
            }
        }
        if !consts.is_empty() {
            self.decls
                .retain(|d| !matches!(d, Decl::Const(c) if consts.binary_search(c).is_ok()));
            for c in &consts {
                self.consts.forget(*c);
            }
        }
        if !types.is_empty() {
            self.decls
                .retain(|d| !matches!(d, Decl::Type(t) if types.binary_search(t).is_ok()));
            for t in &types {
                self.types.forget(*t);
            }
        }
        if !funcs.is_empty() {
            self.drop_functions(&funcs);
        }
        self.rederive()
    }

    /// Remove the instructions at `insts`, sorted, each named once.
    fn drop_insts(&mut self, insts: &[InstAt]) -> BResult<()> {
        for gone in insts.chunk_by(|a, b| a.block == b.block) {
            let Some(first) = gone.first() else { continue };
            let block = self
                .blocks
                .get_mut(first.block.index())
                .ok_or(BuildError::Dangling(Dangling::Block(first.block)))?;
            if (gone.last()).is_some_and(|at| at.index >= block.insts.len()) {
                return Err(BuildError::Dangling(Dangling::Block(first.block)));
            }
            drop_at(&mut block.insts, gone.iter().map(|at| at.index));
        }
        Ok(())
    }

    /// Remove the functions `funcs` (sorted, checked by [`TypedModule::remove_dead`]) with
    /// everything in them, renumbering the functions, blocks, and variables that stay densely in
    /// their order.
    fn drop_functions(&mut self, funcs: &[FuncId]) {
        let gone = |f: FuncId| funcs.binary_search(&f).is_ok();
        let keep_func: Vec<bool> = (0..self.functions.len())
            .map(|i| !gone(FuncId::new(u32::try_from(i).unwrap_or(u32::MAX))))
            .collect();
        let keep_block: Vec<bool> = self.blocks.iter().map(|b| !gone(b.func)).collect();
        let keep_var: Vec<bool> = self.vars.iter().map(|v| !gone(v.func)).collect();
        self.drop_ids(&keep_func, &keep_block, &keep_var);
    }

    /// Remove every function, block, and variable whose entry in `keep_func`, `keep_block`, or
    /// `keep_var` (indexed by id) is false, renumbering the ones that stay densely in their order
    /// (a missing entry keeps its id). A removed function takes its blocks and variables with
    /// it; a block or variable may also leave a function that stays (`spirv::roll`). The values a
    /// removed function, block, or variable defines become [`ValueOrigin::Removed`], and the loops,
    /// switch headers, and `NonUniform` values among them leave their tables. The caller guarantees
    /// that nothing that stays names what leaves; the verifier checks the result. The entry
    /// interface and requirements are not recorded again.
    pub(in crate::spirv) fn drop_ids(
        &mut self,
        keep_func: &[bool],
        keep_block: &[bool],
        keep_var: &[bool],
    ) {
        let dense = |keep: &[bool], len: usize| -> Vec<Option<u32>> {
            let mut next = 0u32;
            (0..len)
                .map(|i| {
                    keep.get(i).copied().unwrap_or(true).then(|| {
                        next += 1;
                        next - 1
                    })
                })
                .collect()
        };
        let fmap = dense(keep_func, self.functions.len());
        let bmap = dense(keep_block, self.blocks.len());
        let vmap = dense(keep_var, self.vars.len());
        let at = |map: &[Option<u32>], i: usize| map.get(i).copied().flatten();
        let func = |f: FuncId| FuncId::new(at(&fmap, f.index()).unwrap_or(u32::MAX));
        let block = |b: BlockId| BlockId::new(at(&bmap, b.index()).unwrap_or(u32::MAX));
        let var = |v: VarId| VarId::new(at(&vmap, v.index()).unwrap_or(u32::MAX));
        // The values the removed functions, blocks, and variables define.
        for d in &mut self.values {
            let kept = match d.origin {
                ValueOrigin::Param { func: f, index } => {
                    at(&fmap, f.index()).map(|f| ValueOrigin::Param {
                        func: FuncId::new(f),
                        index,
                    })
                }
                ValueOrigin::Var(v) => {
                    at(&vmap, v.index()).map(|v| ValueOrigin::Var(VarId::new(v)))
                }
                ValueOrigin::Inst(b) => {
                    at(&bmap, b.index()).map(|b| ValueOrigin::Inst(BlockId::new(b)))
                }
                ValueOrigin::Phi(b) => {
                    at(&bmap, b.index()).map(|b| ValueOrigin::Phi(BlockId::new(b)))
                }
                o @ (ValueOrigin::Const(_) | ValueOrigin::Global(_) | ValueOrigin::Removed) => {
                    Some(o)
                }
            };
            d.origin = kept.unwrap_or(ValueOrigin::Removed);
        }
        let removed = |v: &Value, values: &[ValueDef]| {
            values
                .get(v.index())
                .is_some_and(|d| d.origin == ValueOrigin::Removed)
        };
        let values = &self.values;
        self.non_uniform.retain(|v| !removed(v, values));
        self.loops.retain(|l| at(&bmap, l.header.index()).is_some());
        for l in &mut self.loops {
            l.header = block(l.header);
            l.merge = block(l.merge);
            l.cont = block(l.cont);
            l.preheader = block(l.preheader);
            l.exit_sel = l.exit_sel.map(var);
        }
        self.switches_at_use
            .retain(|b| at(&bmap, b.index()).is_some());
        for b in &mut self.switches_at_use {
            *b = block(*b);
        }
        #[cfg(test)]
        {
            self.uniform_vars = self
                .uniform_vars
                .iter()
                .filter_map(|v| at(&vmap, v.index()).map(VarId::new))
                .collect();
        }
        let mut fi = 0usize;
        self.functions.retain(|_| {
            fi += 1;
            at(&fmap, fi - 1).is_some()
        });
        for f in &mut self.functions {
            f.blocks.retain(|b| at(&bmap, b.index()).is_some());
            for b in &mut f.blocks {
                *b = block(*b);
            }
            f.vars.retain(|v| at(&vmap, v.index()).is_some());
            for v in &mut f.vars {
                *v = var(*v);
            }
        }
        let mut bi = 0usize;
        self.blocks.retain(|_| {
            bi += 1;
            at(&bmap, bi - 1).is_some()
        });
        for b in &mut self.blocks {
            b.func = func(b.func);
            for p in &mut b.phis {
                for (_, from) in &mut p.incoming {
                    *from = block(*from);
                }
            }
            for n in &mut b.insts {
                if let Inst::Call { func: f, .. } = &mut n.inst {
                    *f = func(*f);
                }
            }
            b.merge = match b.merge {
                Some(Merge::Selection { merge }) => Some(Merge::Selection {
                    merge: block(merge),
                }),
                Some(Merge::Loop { merge, cont }) => Some(Merge::Loop {
                    merge: block(merge),
                    cont: block(cont),
                }),
                None => None,
            };
            b.term.for_each_target_mut(|t| *t = block(*t));
        }
        let mut vi = 0usize;
        self.vars.retain(|_| {
            vi += 1;
            at(&vmap, vi - 1).is_some()
        });
        for v in &mut self.vars {
            v.func = func(v.func);
        }
        self.entry.func = func(self.entry.func);
    }

    /// Declare execution modes `modes` on the entry, each one it does not declare yet, in order;
    /// then record the entry interface and requirements again once, as after
    /// [`TypedModule::apply_promotions`], so the modes' capabilities, properties and independence
    /// become the module's requirements.
    pub fn declare_modes(&mut self, modes: &[ExecMode]) -> BResult<()> {
        let mut added = false;
        for mode in modes {
            if !self.entry.modes.contains(mode) {
                self.entry.modes.push(*mode);
                added = true;
            }
        }
        if added {
            self.rederive()?;
        }
        Ok(())
    }

    /// Record the entry interface and requirements again from the module as it now is, and the
    /// module's own subgroup requirement (`requirements::recorded`), as every edit does once it has
    /// changed the module.
    pub(in crate::spirv) fn rederive(&mut self) -> BResult<()> {
        let view = ModuleView {
            types: &self.types,
            consts: &self.consts,
            values: &self.values,
            globals: &self.globals,
            functions: &self.functions,
            blocks: &self.blocks,
            entry: &self.entry,
            enabling: &self.enabling,
            per_primitive: &self.per_primitive,
            offsets_from_seven_sixteenths: self.offsets_from_seven_sixteenths,
        };
        let (iface, reqs) = (interface(&view)?, recorded(&view, &self.subgroup)?);
        self.interface = iface;
        self.requirements = reqs;
        Ok(())
    }

    /// The instruction at `at`, which must be in a block of `func`.
    fn inst_in(&self, func: FuncId, at: InstAt) -> BResult<&InstNode> {
        let block = self
            .blocks
            .get(at.block.index())
            .filter(|b| b.func == func)
            .ok_or(BuildError::Dangling(Dangling::Block(at.block)))?;
        block
            .insts
            .get(at.index)
            .ok_or(BuildError::Dangling(Dangling::Block(at.block)))
    }

    fn inst_mut(&mut self, at: InstAt) -> BResult<&mut InstNode> {
        self.blocks
            .get_mut(at.block.index())
            .and_then(|b| b.insts.get_mut(at.index))
            .ok_or(BuildError::Dangling(Dangling::Block(at.block)))
    }
}

fn operand(op: crate::spv::Op) -> BuildError {
    BuildError::Operand {
        op,
        rule: OperandRule::Category(0),
    }
}

/// Remove the elements of `list` at the ascending indices `gone`, in one pass: an element that
/// stays moves once at most, however many leave before it.
fn drop_at<T>(list: &mut Vec<T>, gone: impl IntoIterator<Item = usize>) {
    let mut gone = gone.into_iter().peekable();
    let mut at = 0usize;
    list.retain(|_| {
        let stays = gone.next_if_eq(&at).is_none();
        at += 1;
        stays
    });
}

#[cfg(test)]
mod tests {
    use super::drop_at;

    /// The elements named leave, first, last and neighbours included; the others keep their order.
    #[test]
    fn drop_at_removes_the_named_elements() {
        for gone in [
            &[][..],
            &[0],
            &[9],
            &[0, 1, 2],
            &[3, 5, 6, 9],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        ] {
            let mut list: Vec<usize> = (0..10).collect();
            drop_at(&mut list, gone.iter().copied());
            let want: Vec<usize> = (0..10).filter(|i| !gone.contains(i)).collect();
            assert_eq!(list, want, "{gone:?}");
        }
    }
}
