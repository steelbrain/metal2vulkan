//! The pipeline constant blob.
//!
//! A program-scope constant that is not a closed, type-consistent `Private` variable (its
//! address merges, escapes, is compared, or it is punned or copied with `memcpy`) lives in the
//! **constant blob**: the initializers' little-endian bytes under the AIR datalayout, each at its
//! alignment (`memory::plan`).
//!
//! The blob is the **module's**: a `Private` array of `u32` words whose initializer is the bytes,
//! zero-padded to 16 bytes ([`padded`]); a function binds no descriptor for it. A device backs
//! `Private` memory a run-time index reaches with memory of each thread, and a driver may store
//! each element of a `Private` constant in every pipeline it makes, so a function's constants
//! of [`PIPELINE_BYTES`] or more together are the **pipeline's** instead
//! ([`ConstantBlob::device`]): the artifact carries the bytes, the runtime keeps them once in
//! memory nothing writes, and the function reads them at the address it is pushed
//! (`PushField::ConstantDataAddress`). There the blob also holds each typed constant.
//!
//! [`ConstantBlob::device`]: crate::memory::plan::ConstantBlob::device
//!
//! A pointer into the blob is its `u32` byte offset from the blob's start: a constant global's
//! address is its blob offset, and GEPs, casts, and `select` are integer operations (the arena
//! pointer form). Loads are word-composed leaves (`memory::leaf`), each checked against the words'
//! length: no robustness covers `Private` memory, nor an address.

use crate::memory::leaf::WordMem;
use crate::memory::plan::ConstantBlob;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::{GlobalId, Value};
use crate::spirv::ir::{Constant, MemAccess, StorageClass, Type};

/// The bytes of a function's constants, all of them together, from which they are the pipeline's
/// and none is the module's. A driver's compile of a table in the module can grow with the table,
/// to about a second at 16 KiB, and that of a function that reads the pipeline's does not. The
/// runtime's README names the measurement (Compute encoders).
pub const PIPELINE_BYTES: u64 = 4 * 1024;

/// The bytes the words of a blob of `len` bytes cover: `len` rounded up to 16.
pub fn padded(len: u64) -> u64 {
    len.div_ceil(16).saturating_mul(16)
}

/// The words of a blob, `words` `u32`s ([`padded`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobWords {
    pub place: BlobPlace,
    pub words: u32,
}

/// Where a blob's words are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlobPlace {
    /// The module's: a `Private` array.
    Module(GlobalId),
    /// The pipeline's, in memory the function is pushed the address of: a `PhysicalStorageBuffer`
    /// pointer to a runtime array of `u32` whose element 0 is the blob's word 0, a value of the
    /// function that emits the load (`lower::access::blob::words_of`); `None` in the declaration.
    Device(Option<Value>),
}

/// Declare `blob`'s words.
pub fn declare(mb: &mut ModuleBuilder, blob: &ConstantBlob) -> BResult<BlobWords> {
    let words = u32::try_from(padded(blob.bytes.len() as u64) / 4)
        .map_err(|_| BuildError::IdSpaceExhausted)?;
    let place = match blob.device {
        true => BlobPlace::Device(None),
        false => BlobPlace::Module(declare_module(mb, &blob.bytes, words)?),
    };
    Ok(BlobWords { place, words })
}

/// The module's words of `bytes`: a `Private` array of `words` `u32`s initialized with the bytes'
/// little-endian words, the padding zero.
fn declare_module(mb: &mut ModuleBuilder, bytes: &[u8], words: u32) -> BResult<GlobalId> {
    let u32_ty = mb.uint_ty(32)?;
    let count = mb.scalar_const(u32_ty, u64::from(words))?;
    let ty = mb.ty(Type::Array {
        elem: u32_ty,
        len: count,
        stride: None,
    })?;
    let mut parts = Vec::with_capacity(words as usize);
    for at in 0..words as usize {
        let mut word = [0u8; 4];
        for (i, b) in word.iter_mut().enumerate() {
            *b = bytes.get(at * 4 + i).copied().unwrap_or(0);
        }
        parts.push(mb.scalar_const(u32_ty, u64::from(u32::from_le_bytes(word)))?);
    }
    let init = mb.constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    mb.plain_global(StorageClass::Private, ty, Some(init))
}

/// A blob's words are constant: they are read, never written.
impl WordMem for BlobWords {
    fn read(&mut self, fb: &mut FunctionBuilder<'_>, word: Value) -> BResult<Value> {
        let (base, aligned) = match self.place {
            BlobPlace::Module(global) => (fb.module().global_value(global)?, None),
            // A `PhysicalStorageBuffer` access states its alignment.
            BlobPlace::Device(Some(words)) => (words, Some(4)),
            BlobPlace::Device(None) => return Err(unplaced()),
        };
        let p = fb.access_chain(base, &[word])?;
        let access = MemAccess {
            aligned,
            ..MemAccess::default()
        };
        fb.load(p, access)
    }

    fn write(&mut self, _: &mut FunctionBuilder<'_>, _: Value, _: Value) -> BResult<()> {
        Err(unplaced())
    }

    fn write_bits(
        &mut self,
        _: &mut FunctionBuilder<'_>,
        _: Value,
        _: Value,
        _: Value,
    ) -> BResult<()> {
        Err(unplaced())
    }
}

/// A blob written, or read before its function placed its words.
fn unplaced() -> BuildError {
    BuildError::Dangling(Dangling::Value(Value::new(u32::MAX)))
}
