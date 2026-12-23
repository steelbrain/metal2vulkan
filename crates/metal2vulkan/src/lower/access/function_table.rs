//! Visible-function tables read by their resource IDs.
//!
//! Devirtualization (`air::canon::devirt`) carries a `visible_function_table` loaded from an
//! argument buffer as its 8-byte resource ID (`gpuResourceID`) and reads its words through
//! [`FunctionTable::Word`]: word `w` of the table whose resource ID is `id`, in
//! `air::canon::function_table`'s layout (1 for a table, its size, then its entries).
//!
//! A table's resource ID is the device address of its words, a multiple of 4, so a read takes no
//! binding and no search. Metal reads a table through an argument buffer without `useResource`
//! (measured on an M3 Max and an M4), and a device address needs none.
//!
//! - **The null ID** (0) reads a null table: every load is at the zero range
//!   (`PushField::ZeroAddress`), so its present word, its size and its entries are 0.
//! - **Containment.** An entry at or past the table's size is undefined in Metal; it reads 0 here
//!   (a null entry), checked against the size word, so no read leaves the table's words. The ID of
//!   a released table is undefined there and here.

use crate::air::canon::function_table::{FIRST_ENTRY_WORD, SIZE_WORD};
use crate::air::intrinsics::{AirIntrinsic, FunctionTable};
use crate::air::ir::{Callee, Inst, InstKind, ValueId};
use crate::error::Error;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::leaf::{self, WordMem};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ir::BinOp;

use super::psb::PsbMem;

/// Word `word` of the table whose resource ID is `id` ([`FunctionTable::Word`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableWord {
    /// The `i64` resource ID.
    pub id: ValueId,
    /// The `i32` word number.
    pub word: ValueId,
}

impl TableWord {
    /// An upper estimate of the SPIR-V words one read emits: the null test, the size's load and
    /// the word's, each with its address's select, and the entry's checks.
    pub const WORDS: u32 = 160;
}

/// Select the read of `inst` when it is a [`FunctionTable::Word`] call, `None` otherwise. The
/// function then keeps the zero range's address (`access::place_zero_address`).
pub fn select(cx: &mut SelectCx<'_>, inst: &Inst) -> Result<Option<TableWord>, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Ok(None);
    };
    let Callee::Air {
        op: AirIntrinsic::FunctionTable(FunctionTable::Word),
        ..
    } = call.callee
    else {
        return Ok(None);
    };
    let [id, word] = call.args[..] else {
        return Err(cx.invariant("a table word read of another arity"));
    };
    let value = |v| {
        cx.values
            .id(v)
            .ok_or_else(|| cx.invariant("an operand out of the value range"))
    };
    let read = TableWord {
        id: value(id)?,
        word: value(word)?,
    };
    cx.families.access.table_words = true;
    Ok(Some(read))
}

/// Emit read `s`, defining value `vid`: the word at the table's address, or at the zero range for
/// the null ID and for an entry at or past the table's size.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &TableWord,
) -> BResult<()> {
    let id = cx.operand(fb, s.id)?;
    let word = cx.operand(fb, s.word)?;
    let zero = cx.push_field(fb, PushField::ZeroAddress)?;
    let null = fb.u64_value(0)?;
    let live = fb.binary(BinOp::INotEqual, id, null)?;
    // Nothing writes a table's words while a dispatch or draw runs.
    let table = PsbMem::at(id).read_only(true);
    let first = fb.u32_value(FIRST_ENTRY_WORD)?;
    // The two words before the entries are every table's.
    let readable = match leaf::known(fb, word)? {
        Some(w) if w < FIRST_ENTRY_WORD => live,
        _ => {
            let at = fb.u32_value(SIZE_WORD)?;
            let size = table.outside(live, zero).read(fb, at)?;
            let header = fb.binary(BinOp::ULessThan, word, first)?;
            let entry = fb.binary(BinOp::ISub, word, first)?;
            let below = fb.binary(BinOp::ULessThan, entry, size)?;
            let inside = fb.binary(BinOp::LogicalOr, header, below)?;
            fb.binary(BinOp::LogicalAnd, inside, live)?
        }
    };
    let w = table.outside(readable, zero).read(fb, word)?;
    cx.define(vid, w);
    Ok(())
}
