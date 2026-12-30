//! Function addresses held in constant memory, as the words devirtualization carries them as.
//!
//! A program-scope constant may hold functions' addresses: a `constant` array of function pointers,
//! or of structs with one. A pointer loaded from it at an index the run decides is a word
//! (`devirt`'s load of a function pointer: the 8 bytes at its address, the function's word in the
//! low half), so the constant holds the words: each address becomes its function's word, a 64-bit
//! integer in the pointer's place, a null pointer the word 0, and the global's type has that
//! integer wherever it had a function pointer. Both types lay out alike (AIR's pointers are 8 bytes,
//! aligned to 8), so every address into the global names what it named.
//!
//! The words are written once no call is made direct any more: until then a load at a constant index
//! reads the address itself, and a call through it is a direct call. A global that holds the address
//! of a function without a word (one no body the entry reaches names, or a visible-function
//! reference no linked function resolves) stays as it is: the post-check refuses an entry that reads
//! it by what the missing function is.

use std::collections::BTreeMap;

use crate::budget::{Meter, LAYOUT_NESTING};
use crate::error::Error;
use crate::ir::{AddrSpace, Const, ConstId, Constant, ModuleParts, Type, TypeId};

use super::devirt::FunctionWords;
use super::link::Stubs;
use super::rewrite::{hold, scoped};

/// Make each function address in a constant global of `parts` its word in `words` (the module
/// docs).
pub(super) fn in_constants(
    parts: &mut ModuleParts,
    stubs: &Stubs,
    words: &FunctionWords,
    m: &mut Meter,
) -> Result<(), Error> {
    let globals: Vec<_> = (parts.globals.iter())
        .filter(|(_, g)| g.constant)
        .filter_map(|(id, g)| Some((id, g.init?, g.value_ty)))
        .collect();
    scoped(m, |m, held| {
        let mut to = Words {
            stubs,
            words,
            types: BTreeMap::new(),
            consts: BTreeMap::new(),
        };
        for (id, init, ty) in globals {
            m.tick(1)?;
            let Some(new) = to.ty(parts, ty, m, held)? else {
                continue;
            };
            if new == ty {
                continue;
            }
            let Some(init) = to.constant(parts, init, (ty, new), m, held)? else {
                continue;
            };
            if let Some(g) = parts.globals.get_mut(id) {
                g.value_ty = new;
                g.init = Some(init);
            }
        }
        Ok(())
    })
}

/// The types and constants made so far, each once.
struct Words<'a> {
    stubs: &'a Stubs,
    words: &'a FunctionWords,
    types: BTreeMap<TypeId, TypeId>,
    consts: BTreeMap<(ConstId, TypeId), Option<ConstId>>,
}

impl Words<'_> {
    /// `ty` with a 64-bit integer wherever it holds a function pointer (a pointer into the thread
    /// space, as a function's address is), `ty` itself where it holds none. `None` for a type
    /// nested deeper than a layout may be.
    fn ty(
        &mut self,
        parts: &mut ModuleParts,
        mut ty: TypeId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<TypeId>, Error> {
        if let Some(&new) = self.types.get(&ty) {
            return Ok(Some(new));
        }
        // Visit the children in field order, one tick on entry and one memo entry on return.
        // A parent needs only its type and the next field, even for a very wide struct.
        let mut parents = [(ty, 0usize); LAYOUT_NESTING as usize];
        let (mut depth, mut next) = (0usize, 0usize);
        loop {
            if next == 0 {
                m.tick(1)?;
            }
            let child = match parts.types.get(ty) {
                Some(Type::Array { elem, .. }) if next == 0 => Some(*elem),
                Some(Type::Struct { fields, .. }) => fields.get(next).copied(),
                _ => None,
            };
            if let Some(child) = child {
                next += 1;
                // A known child needs no descent, even at the nesting limit.
                if self.types.contains_key(&child) {
                    continue;
                }
                let Some(parent) = parents.get_mut(depth) else {
                    return Ok(None);
                };
                *parent = (ty, next);
                depth += 1;
                (ty, next) = (child, 0);
                continue;
            }
            let Some(new) = self.finish_type(parts, ty, m, held)? else {
                return Ok(None);
            };
            let Some(parent) = depth.checked_sub(1).and_then(|i| parents.get(i)) else {
                return Ok(Some(new));
            };
            depth -= 1;
            (ty, next) = *parent;
        }
    }

    /// Rebuild one type once each of its members has a word type in the memo.
    fn finish_type(
        &mut self,
        parts: &mut ModuleParts,
        ty: TypeId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<TypeId>, Error> {
        let new = match parts.types.get(ty).cloned() {
            Some(Type::Ptr {
                space: AddrSpace::Thread,
            }) => parts.types.intern(Type::Int(64), m)?,
            Some(Type::Array { elem, len }) => match self.types.get(&elem).copied() {
                None => return Ok(None),
                Some(e) if e == elem => ty,
                Some(elem) => parts.types.intern(Type::Array { elem, len }, m)?,
            },
            Some(Type::Struct { fields, packed, .. }) => {
                let mut new = Vec::with_capacity(fields.len());
                for &f in fields.iter() {
                    match self.types.get(&f).copied() {
                        Some(f) => new.push(f),
                        None => return Ok(None),
                    }
                }
                match new[..] == fields[..] {
                    true => ty,
                    false => {
                        let made = Type::Struct {
                            fields: new.into(),
                            packed,
                            name: None,
                        };
                        parts.types.intern(made, m)?
                    }
                }
            }
            _ => ty,
        };
        hold(m, held, std::mem::size_of::<(TypeId, TypeId)>() * 2)?;
        self.types.insert(ty, new);
        Ok(Some(new))
    }

    /// Constant `c` of type `from` as one of type `to`, that type with words in its function
    /// pointers' places ([`Words::ty`]). `None` where it holds the address of a function without a
    /// word, or a pointer that is neither an address nor null. As deep as its type, which
    /// [`Words::ty`] bounded.
    fn constant(
        &mut self,
        parts: &mut ModuleParts,
        c: ConstId,
        (from, to): (TypeId, TypeId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<ConstId>, Error> {
        if from == to {
            return Ok(Some(c));
        }
        if let Some(&made) = self.consts.get(&(c, from)) {
            return Ok(made);
        }
        m.tick(1)?;
        let value = match parts.consts.get(c).map(|k| k.value.clone()) {
            Some(Const::FuncAddr(f)) => match self.stubs.refusal(f) {
                Some(_) => None,
                None => (self.words.word(self.stubs.target(f))).map(|w| Const::Int(u64::from(w))),
            },
            Some(k @ (Const::Null | Const::Undef | Const::Poison)) => Some(k),
            Some(Const::Aggregate(elems)) => {
                let mut new = Vec::with_capacity(elems.len());
                hold(m, held, elems.len() * std::mem::size_of::<ConstId>())?;
                for (i, &e) in elems.iter().enumerate() {
                    let member = |ty| match parts.types.get(ty) {
                        Some(Type::Struct { fields, .. }) => fields.get(i).copied(),
                        Some(Type::Array { elem, .. }) => Some(*elem),
                        _ => None,
                    };
                    let made = match (member(from), member(to)) {
                        (Some(from), Some(to)) => self.constant(parts, e, (from, to), m, held)?,
                        _ => None,
                    };
                    let Some(e) = made else {
                        break;
                    };
                    new.push(e);
                }
                (new.len() == elems.len()).then(|| Const::Aggregate(new.into()))
            }
            _ => None,
        };
        let made = match value {
            Some(value) => Some(parts.consts.intern(Constant { ty: to, value }, m)?),
            None => None,
        };
        let entry = std::mem::size_of::<((ConstId, TypeId), Option<ConstId>)>();
        hold(m, held, entry * 2)?;
        self.consts.insert((c, from), made);
        Ok(made)
    }
}
