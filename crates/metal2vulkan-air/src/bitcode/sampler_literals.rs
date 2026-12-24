//! Constexpr samplers written as pointers.
//!
//! A compile for Metal 1.1 or 1.2 (AIR 1.8 and 1.11) gives a `constexpr sampler` no global: each
//! sample names the sampler's word itself, `inttoptr (i64 <word> to ptr addrspace(2))`. From
//! Metal 2.0 on the word is the initializer of a constant global, which `!air.sampler_states`
//! lists. [`name`] gives each such literal the global a later compile writes for it, so everything
//! after decode reads one form.
//!
//! The word's fields are those of a later one-word sampler (`abi::sampler`), bit 63 set, but for
//! the level of detail clamp, which those language versions have no option for: its bits are zero,
//! where a later compile writes the default, 0 to half's largest value. Both were read from one
//! source of each sampler option compiled for each language version.

use crate::abi::{Half, SamplerState};
use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{
    AddrSpace, CastOp, Const, ConstExpr, ConstId, Constant, Global, Linkage, Md, ModuleParts,
    NamedMd, Type,
};

/// The bit every one-word sampler sets, which carries no property of it.
const ONE_WORD: u64 = 1 << 63;

/// The bits of the level of detail clamp, its least level in the low half.
const LOD_CLAMP: u64 = 0xffff_ffff << 24;

/// The greatest level of detail of a sampler with no clamp: half's largest finite value.
const LOD_MAX: Half = Half(0x7bff);

/// The one-word sampler a later compile writes for the literal `word`; `None` where `word` is no
/// sampler's.
fn stated(word: u64) -> Option<u64> {
    let stated = match word & LOD_CLAMP {
        0 => word | u64::from(LOD_MAX.0) << 40,
        _ => word,
    };
    let state = SamplerState::from_words([stated & !ONE_WORD, 0]);
    (word & ONE_WORD != 0 && state.is_some()).then_some(stated)
}

/// Makes each sampler literal of `parts` the address of a constant global that holds its word,
/// and lists those globals in `!air.sampler_states`. A constant-space pointer whose integer is no
/// sampler's word stays what it is.
pub(super) fn name(parts: &mut ModuleParts, m: &mut Meter) -> Result<(), Error> {
    m.tick(parts.consts.len().try_into().unwrap_or(u32::MAX))?;
    let mut literals = Vec::new();
    for (id, c) in parts.consts.iter() {
        let Const::Expr(ConstExpr::Cast {
            op: CastOp::IntToPtr,
            ops: [word],
        }) = c.value
        else {
            continue;
        };
        let Some(&Type::Ptr {
            space: AddrSpace::Constant,
        }) = parts.types.get(c.ty)
        else {
            continue;
        };
        let word = parts.consts.get(word);
        if let Some(&Constant {
            ty,
            value: Const::Int(word),
        }) = word
        {
            if let (Some(Type::Int(64)), Some(word)) = (parts.types.get(ty), stated(word)) {
                m.reserve(&mut literals, 1)?;
                literals.push((id, ty, word));
            }
        }
    }
    if literals.is_empty() {
        return Ok(());
    }
    let tag = parts.symbols.intern(b"air.sampler_state", m)?;
    let tag = parts.metadata.push(Md::String(tag), m)?;
    let symbol = parts.symbols.intern(b"__air_sampler_state", m)?;
    let mut listed = Vec::new();
    m.reserve_exact(&mut listed, literals.len())?;
    for (id, word_ty, word) in literals {
        let value = Const::Int(word);
        let init = parts.consts.intern(Constant { ty: word_ty, value }, m)?;
        let global = parts.globals.push(sampler(symbol, word_ty, init), m)?;
        parts.consts.redefine(id, Const::GlobalAddr(global), m)?;
        let address = parts.metadata.push(Md::Value(id), m)?;
        let node = Md::Node {
            distinct: false,
            ops: Box::new([Some(tag), Some(address)]),
        };
        listed.push(parts.metadata.push(node, m)?);
    }
    let name = parts.symbols.intern(b"air.sampler_states", m)?;
    m.reserve(&mut parts.named_md, 1)?;
    parts.named_md.push(NamedMd {
        name,
        ops: listed.into_boxed_slice(),
    });
    Ok(())
}

/// The constant global that holds a sampler's word, as a later compile declares it.
fn sampler(name: crate::ir::Sym, value_ty: crate::ir::TypeId, init: ConstId) -> Global {
    Global {
        name,
        value_ty,
        space: AddrSpace::Constant,
        constant: true,
        init: Some(init),
        externally_initialized: false,
        thread_local: false,
        linkage: Linkage::Internal,
        visibility: Default::default(),
        unnamed_addr: Default::default(),
        align: None,
        section: None,
    }
}
