//! Entry pruning: the module keeps exactly what the entry reaches.
//!
//! After specialization the entry's body decides everything else: the declarations it calls, the
//! globals and constants its operands name (transitively through initializers), and the types all
//! of those use. Everything else (other entries, the static initializer, `llvm.global_ctors`,
//! unreferenced function-constant globals, the raw metadata the ABI was decoded from) is dropped,
//! and every id is renumbered densely. Functions and globals are renumbered in the order the mark
//! first reaches them, not the module's order, which carries no meaning: functions the entry, then
//! those its body calls in order, then those its constants name; globals as the walk of the
//! constants reaches them, depth first in the order the body names them and each constant names
//! its parts. LLVM's upgrade of a typed-pointer intrinsic's name declares it anew at the module's
//! end, so the two spellings of one program can list their declarations in other orders. Types and
//! constants are renumbered in first-use order of one fixed walk (kept functions in order, each
//! signature before its body, then kept globals), children first, so the pruned module depends only
//! on the entry's structure: typed- and opaque-pointer bitcode of one program prune to the same
//! module.

use crate::budget::Meter;
use crate::error::DiagName;
use crate::error::{Error, Feature, Unsupported};
use crate::ir::{Arena, Body, ConstTable, FuncId, Function, GlobalId, Idx, ModuleParts, TypeTable};

use super::link::Item;
use super::renumber::{reached, Renumber, Syms};
use super::rewrite::{filled, invariant, scoped};

/// The pruned module's parts and the renumbering of the kept globals and functions.
pub(super) struct Pruned {
    pub parts: ModuleParts,
    pub func: FuncId,
    pub gmap: Vec<Option<GlobalId>>,
    /// The renumbering of the kept functions (a post-tessellation entry's control-point
    /// function).
    pub fmap: Vec<Option<FuncId>>,
}

/// Keep what `entry` reaches in `parts`, renumbered.
pub(super) fn prune(parts: ModuleParts, entry: FuncId, m: &mut Meter) -> Result<Pruned, Error> {
    scoped(m, |m, held| prune_in(parts, entry, m, held))
}

fn prune_in(
    parts: ModuleParts,
    entry: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Pruned, Error> {
    let ModuleParts {
        symbols,
        types,
        consts,
        globals,
        funcs,
        metadata: _,
        named_md: _,
        triple,
        source_filename,
        data_layout,
    } = parts;
    let entry_fn = funcs
        .get(entry)
        .ok_or_else(|| invariant("entry out of range"))?;
    if entry_fn.body.is_none() {
        return Err(invariant("the entry has no body"));
    }

    // ---- Mark: what the entry reaches, in the order it first reaches it. ----
    let parts = (&funcs, &globals, &consts);
    let (kept_f, kept_g) = reached(parts, Item::Func(entry), false, m, held)?;
    // A defined function other than the entry that is still reachable has its address taken
    // (direct calls were refused before pruning): a function pointer, named by its symbol.
    for (f, func) in funcs.iter() {
        if f != entry && kept_f.keep.get(f.index()).copied().unwrap_or(false) && func.body.is_some()
        {
            let name = symbols.get(func.name).unwrap_or(b"?");
            let name = DiagName::new(String::from_utf8_lossy(name));
            return Err(Unsupported::not_implemented(Feature::DynamicCall)
                .naming(name)
                .into());
        }
    }

    // ---- Renumber globals and functions in the order the mark reached them. ----
    let mut gmap = filled(m, held, globals.len(), None)?;
    for (n, g) in (0u32..).zip(&kept_g.order) {
        if let Some(slot) = gmap.get_mut(g.index()) {
            *slot = Some(GlobalId::new(n));
        }
    }
    let mut fmap = filled(m, held, funcs.len(), None)?;
    for (n, f) in (0u32..).zip(&kept_f.order) {
        if let Some(slot) = fmap.get_mut(f.index()) {
            *slot = Some(FuncId::new(n));
        }
    }

    // The functions kept, by their new ids; a body another entry had goes here.
    let mut kept: Vec<(FuncId, Function)> = Vec::with_capacity(kept_f.order.len());
    m.hold::<(FuncId, Function)>(held, kept_f.order.len())?;
    for (func, &new) in funcs.into_vec().into_iter().zip(&fmap) {
        match new {
            Some(new) => kept.push((new, func)),
            None => {
                if let Some(body) = func.body {
                    Body::release_shared(body, m);
                }
            }
        }
    }
    kept.sort_unstable_by_key(|&(new, _)| new);

    let (mut new_types, mut new_consts) = (TypeTable::new(), ConstTable::new());
    let mut r = Renumber::new(
        (&types, &consts),
        (&mut new_types, &mut new_consts),
        (&gmap, &fmap),
        Syms::Same,
        m,
        held,
    )?;

    let mut new_funcs = Arena::new();
    for (_, func) in kept {
        m.tick(1)?;
        let out = r.function(func, m)?;
        new_funcs.push(out, m)?;
    }
    let mut new_globals = Arena::new();
    for &g in &kept_g.order {
        m.tick(1)?;
        let global = globals
            .get(g)
            .ok_or_else(|| invariant("global out of range"))?;
        let out = r.global(global, m)?;
        new_globals.push(out, m)?;
    }
    let func = fmap
        .get(entry.index())
        .copied()
        .flatten()
        .ok_or_else(|| invariant("the entry was pruned"))?;
    Ok(Pruned {
        parts: ModuleParts {
            symbols,
            types: new_types,
            consts: new_consts,
            globals: new_globals,
            funcs: new_funcs,
            metadata: Arena::new(),
            named_md: Vec::new(),
            triple,
            source_filename,
            data_layout,
        },
        func,
        gmap,
        fmap,
    })
}
