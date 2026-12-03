//! The pipeline constant blob.
//!
//! A program-scope constant that is not a closed, type-consistent `Private` variable (its
//! address merges, escapes, is compared, or it is punned or copied with `memcpy`) lives in the
//! **constant blob**: the initializers' little-endian bytes under the AIR datalayout, each at its
//! alignment (`memory::plan`).
//!
//! The blob is the **module's**: a `Private` array of `u32` words whose initializer is the bytes,
//! zero-padded to 16 bytes ([`module_bytes`]); a function binds no descriptor for it, and the
//! artifact carries none. A blob past [`MODULE_BYTES`] is refused, naming the constant data.
//!
//! A pointer into the blob is its `u32` byte offset from the blob's start: a constant global's
//! address is its blob offset, and GEPs, casts, and `select` are integer operations (the arena
//! pointer form). Loads are word-composed leaves (`memory::leaf`). The module's words are checked
//! against their length on every load: no robustness covers `Private` memory.

use std::sync::Arc;

use crate::memory::leaf::WordMem;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::{GlobalId, Value};
use crate::spirv::ir::{ConstBits, Constant, MemAccess, StorageClass, Type};

/// The blob a function reads: its bytes, which the module holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobUse {
    pub bytes: Arc<[u8]>,
}

/// The most bytes a blob the module holds may have:
/// `alloca::MAX_UNSHARED`, the most the typed objects of one function may declare. A typed
/// constant up to that size is already a `Private` variable with its initializer, so the module's
/// blob gives the make no larger initializer than one of those does.
pub const MODULE_BYTES: u64 = crate::memory::alloca::MAX_UNSHARED;

/// The bytes the module's words of a blob of `len` bytes cover: `len` rounded up to 16.
pub fn module_bytes(len: u64) -> u64 {
    len.div_ceil(16).saturating_mul(16)
}

/// The module's words of a blob: a `Private` array of `words` `u32`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleWords {
    pub global: GlobalId,
    pub words: u32,
}

/// Declare blob `blob`: the module's words.
pub fn declare(mb: &mut ModuleBuilder, blob: &BlobUse) -> BResult<ModuleWords> {
    declare_module(mb, &blob.bytes)
}

/// The module's words of `bytes`: a `Private` `u32` array initialized with the bytes'
/// little-endian words, zero-padded to [`module_bytes`].
fn declare_module(mb: &mut ModuleBuilder, bytes: &[u8]) -> BResult<ModuleWords> {
    let len = module_bytes(bytes.len() as u64) / 4;
    let words = u32::try_from(len).map_err(|_| BuildError::IdSpaceExhausted)?;
    let u32_ty = mb.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let count = mb.constant(Constant::Scalar {
        ty: u32_ty,
        bits: ConstBits(u64::from(words)),
    })?;
    let ty = mb.ty(Type::Array {
        elem: u32_ty,
        len: count,
        stride: None,
    })?;
    let mut parts = Vec::with_capacity(len as usize);
    for at in 0..len as usize {
        let mut word = [0u8; 4];
        for (i, b) in word.iter_mut().enumerate() {
            *b = bytes.get(at * 4 + i).copied().unwrap_or(0);
        }
        parts.push(mb.constant(Constant::Scalar {
            ty: u32_ty,
            bits: ConstBits(u64::from(u32::from_le_bytes(word))),
        })?);
    }
    let init = mb.constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    let global = mb.plain_global(StorageClass::Private, ty, Some(init))?;
    Ok(ModuleWords { global, words })
}

/// The module's words are constant: they are read, never written.
impl WordMem for ModuleWords {
    fn read(&mut self, fb: &mut FunctionBuilder<'_>, word: Value) -> BResult<Value> {
        let base = fb.module().global_value(self.global)?;
        let p = fb.access_chain(base, &[word])?;
        fb.load(p, MemAccess::default())
    }

    fn write(&mut self, _: &mut FunctionBuilder<'_>, _: Value, _: Value) -> BResult<()> {
        Err(BuildError::Dangling(Dangling::Global(self.global)))
    }

    fn write_bits(
        &mut self,
        _: &mut FunctionBuilder<'_>,
        _: Value,
        _: Value,
        _: Value,
    ) -> BResult<()> {
        Err(BuildError::Dangling(Dangling::Global(self.global)))
    }
}
