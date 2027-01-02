//! The source buffers of the pulled vertex fetch: their slot forms, which [`super::finish_slots`]
//! chooses together with the function's own slots, and the word memory the fetch
//! (`lower::stage_io::fetch`) reads them through. A kernel's `[[stage_in]]` buffers and index
//! buffer are source buffers of the same fetch in the kernel's buffer table (`ResourceSlot{Kernel,
//! Buffer, n}`): Metal binds one buffer at one offset per kernel buffer index, which a stage-input
//! layout and a `[[buffer(n)]]` argument both read, so every rule below holds for them as written.
//!
//! A pulled attribute reads its source buffer `ResourceSlot{Vertex, Buffer, n}` at any offset at
//! or above the bind offset (the element index is a runtime value): its window is `Whole`. Metal
//! binds one buffer at one offset per vertex-buffer index, and a vertex descriptor layout and a
//! `[[buffer(n)]]` argument of that index both read that binding. So:
//!
//! - **Shared.** When an accessed buffer slot of the function (a buffer argument or a
//!   buffer-table element) has the source buffer's Metal index, the fetch reads through that
//!   slot. Its window widens to `Whole`, and its access is the function's plus the fetch's read.
//!   The function may write it or reach it by atomics: the fetch runs once, before any
//!   instruction of the body, so it reads what Metal's attribute holds, an input the body's writes
//!   do not change. One shape has no sharing and is `Unsupported{Lowering(StageIo),
//!   NotImplemented}` (`share`): a window that is not within the first 2³² bytes at or above the
//!   bind offset, the reach of a `Whole` window (a `u32` Metal displacement from the bind offset,
//!   through a view or a device address).
//! - **Own.** Otherwise the source buffer is a read-only `Whole` slot of its own.
//!
//! Either way every source buffer is its device address, which the fetch reads from the slot's own
//! pushed address (`SlotGuestBase`) plus its displacement, read as signed, and every read is checked
//! against the slot's buffer (`SlotBounds`): outside it a fetch reads zero at the zero range
//! (`ZeroAddress`). So is one at a constant displacement, of an attribute whose step is `Constant`:
//! the bind's offset is the encoder's, so its element may lie past the buffer too. Reads are plain:
//! a vertex function has no barrier a coherence could order them with.

use crate::error::{Error, StageIoCause, Unsupported};
use crate::lower::emit::EmitCx;
use crate::lower::stage_io::fetch;
use crate::memory::leaf::{self, Leaf, WordMem};
use crate::pipeline::interface::{
    AccessSet, BufferForm, BufferKind, BufferSlot, SlotInterface, Window,
};
use crate::pipeline::sym::{PushField, SlotRef};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp};

use super::psb::{self, PsbMem};
use super::{AccessPlan, SlotLowering};

/// How the fetch reaches a pulled source buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    /// Through memory-plan slot `slot`, an accessed slot of the same Metal index.
    Shared { slot: usize },
    /// Through a read-only `Whole` slot of its own.
    Own(SlotLowering),
}

/// One pulled source buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PulledSlot {
    /// The Metal slot: a vertex buffer, or a kernel buffer.
    pub slot: SlotRef,
    pub reach: Reach,
}

/// The window of an accessed slot of window `window` that the fetch shares (see the module docs):
/// `Whole`, which covers every window in the first 2³² bytes at or above the bind offset (the
/// proven window bounds Metal-defined accesses only, and those lie in the allocation). The slot's
/// access does not matter: the fetch precedes every access of the body. A window starting below the
/// bind offset or ending past 2³² bytes above it is refused, never truncated.
pub(super) fn share(window: Window) -> Result<Window, Error> {
    let refuse = || -> Error { Unsupported::stage_io(StageIoCause::PulledWindow).into() };
    match window {
        Window::Whole => Ok(Window::Whole),
        Window::Bounded { start, len }
            if start >= 0 && i128::from(start) + i128::from(len) <= 1i128 << 32 =>
        {
            Ok(Window::Whole)
        }
        Window::Bounded { .. } => Err(refuse()),
    }
}

/// The access of a shared slot the function accesses with `access`: the function's, plus the
/// fetch's read.
pub(super) fn shared_access(access: AccessSet) -> AccessSet {
    AccessSet {
        read: true,
        ..access
    }
}

/// The artifact's statement of every source buffer with a slot of its own: a read-only `Whole` slot
/// of its Metal vertex-buffer index, in its chosen form, which the consumer binds like any other
/// buffer slot of the stage, and which nothing but the fetch reads
/// ([`BufferSlot::attributes_alone`]). A shared source buffer is its slot's
/// [`crate::lower::select::SlotChoice`].
pub fn slot_interfaces(plan: &AccessPlan) -> impl Iterator<Item = (SlotRef, SlotInterface)> + '_ {
    plan.pulled.iter().filter_map(|p| match p.reach {
        Reach::Own(l) => Some((
            p.slot,
            SlotInterface::Buffer(BufferSlot {
                access: AccessSet::READ,
                window: Window::Whole,
                form: match l {
                    SlotLowering::View => BufferForm::Descriptor,
                    SlotLowering::Psb { .. } => BufferForm::Psb,
                },
                kind: BufferKind::Buffer,
                attributes_alone: true,
            }),
        )),
        Reach::Shared { .. } => None,
    })
}

/// The read-only word memory of a source buffer: the words at its device address.
#[derive(Clone, Copy, Debug)]
pub struct SourceMem(pub(crate) PsbMem);

impl WordMem for SourceMem {
    fn read(&mut self, fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
        self.0.read(fb, word)
    }

    fn write(&mut self, _: &mut FunctionBuilder<'_>, _: SValue, value: SValue) -> BResult<()> {
        Err(BuildError::Dangling(Dangling::Value(value)))
    }

    fn whole(&self) -> bool {
        self.0.whole()
    }

    fn read_whole(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        off: SValue,
        at: u32,
        ty: crate::spirv::ids::TypeId,
        align: u32,
    ) -> BResult<SValue> {
        self.0.read_whole(fb, off, at, ty, align)
    }

    fn write_bits(
        &mut self,
        _: &mut FunctionBuilder<'_>,
        _: SValue,
        _: SValue,
        bits: SValue,
    ) -> BResult<()> {
        Err(BuildError::Dangling(Dangling::Value(bits)))
    }
}

/// A source-buffer read prepared for the leaf: the word memory, the byte offset in it, and the
/// in-bounds condition when the read is contained.
#[derive(Clone, Copy, Debug)]
pub struct SourceRead {
    pub mem: SourceMem,
    pub off: SValue,
    pub inb: Option<SValue>,
}

impl SourceRead {
    /// Load `leaf`, contained: the value, or zero out of bounds.
    pub fn load(mut self, fb: &mut FunctionBuilder<'_>, leaf: &Leaf) -> BResult<SValue> {
        let v = leaf::load(fb, &mut self.mem, leaf, self.off)?;
        match self.inb {
            None => Ok(v),
            Some(inb) => leaf::contained(fb, leaf, inb, v),
        }
    }
}

/// An `n`-byte read of a source buffer, at the `u32` Metal displacement `m` from its bind offset,
/// read as signed: from `address` (a `u64`), the slot's own device address, the word below the
/// read and the byte offset in it (`psb::prepare_at`). Where `check` holds the checked slot and the
/// `ZeroAddress`, the read is checked as a load of the slot at a run-time offset is
/// (`emit::prepare`, `psb::in_buffer`), whether `m` is a constant or not: outside its buffer it
/// reads zero at the zero range.
fn address_read(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    address: SValue,
    m: SValue,
    (n, check): (u32, Option<(SlotRef, SValue)>),
) -> BResult<SourceRead> {
    let a = psb::prepare_at(fb, address, m)?;
    let mem = match check {
        Some((slot, zero)) => {
            let limit = cx.slot_limit(fb, slot, n)?;
            let inb = psb::in_buffer(fb, m, limit)?;
            a.mem.outside(inb, zero)
        }
        None => a.mem,
    };
    Ok(SourceRead {
        mem: SourceMem(mem),
        off: a.off,
        inb: None,
    })
}

/// Prepare an `n`-byte read of source buffer `buffer` at the `u32` Metal displacement `m` from
/// its bind offset, at its device address ([`super::finish_slots`]).
pub fn prepare(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    buffer: u32,
    m: SValue,
    n: u32,
) -> BResult<SourceRead> {
    let Source { address, check } = source(cx, fb, buffer)?;
    address_read(cx, fb, address, m, (n, check))
}

/// [`prepare`] of a read whose `u32` Metal displacement `m` is Metal's own only where `fits` (a
/// bool) holds, the read's `n` bytes then lying in the first `2^32` bytes from the bind offset.
/// Where it does not, the read lies past the first `2^32` bytes of the slot. It then reads at the
/// bind offset and yields zero bytes, Metal's answer for a fetch outside its buffer (no buffer the
/// runtime makes is longer than 2 GiB), on every device, its robustness aside: a wrapped offset
/// could land inside the buffer.
pub fn prepare_within(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    buffer: u32,
    m: SValue,
    fits: SValue,
    n: u32,
) -> BResult<SourceRead> {
    let Source { address, check } = source(cx, fb, buffer)?;
    let zero = fb.u32_value(0)?;
    let m = fb.select(fits, m, zero)?;
    let read = address_read(cx, fb, address, m, (n, check))?;
    Ok(SourceRead {
        inb: Some(fits),
        ..read
    })
}

/// Prepare a read of `n` bytes, whole words, of source buffer `buffer` at the `u32` displacement
/// `m`, a multiple of 4 below `2^31`, from its bind's address rounded down to a multiple of 4, as
/// vertex input fetches an attribute of word components. Where `fits` does not hold, `m` is not
/// Metal's displacement and the read is outside its buffer. Outside it reads zero at the zero range.
pub fn prepare_words(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    buffer: u32,
    m: SValue,
    fits: Option<SValue>,
    n: u32,
) -> BResult<SourceRead> {
    let Source { address, check } = source(cx, fb, buffer)?;
    let mask = fb.u64_value(!3)?;
    let address = fb.binary(BinOp::BitwiseAnd, address, mask)?;
    let u64_ = fb.uint_ty(64)?;
    let m64 = fb.convert(ConvOp::UConvert, m, u64_)?;
    let mem = PsbMem::at(fb.binary(BinOp::IAdd, address, m64)?);
    let off = fb.u32_value(0)?;
    let (mem, inb) = match check {
        Some((slot, zero)) => {
            let limit = cx.slot_limit(fb, slot, n)?;
            let inb = psb::in_buffer(fb, m, limit)?;
            let inb = match fits {
                Some(fits) => fb.binary(BinOp::LogicalAnd, fits, inb)?,
                None => inb,
            };
            (mem.outside(inb, zero), None)
        }
        None => (mem, fits),
    };
    Ok(SourceRead {
        mem: SourceMem(mem),
        off,
        inb,
    })
}

/// Where source buffer `buffer` is read: its own device address (`SlotGuestBase`, a `u64`), with
/// the slot and the `ZeroAddress` where the access plan checks it (`AccessPlan::variable`).
struct Source {
    address: SValue,
    check: Option<(SlotRef, SValue)>,
}

/// The form source buffer `buffer` is read in.
fn source(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, buffer: u32) -> BResult<Source> {
    let access = &cx.plan.families.access;
    let slot = fetch::slot(cx.plan.stage, buffer);
    // The form is `AccessPlan::source_lowering`'s, which the census reads too.
    if !matches!(access.source_lowering(slot), Some(SlotLowering::Psb { .. })) {
        return Err(cx.fail(format!("source buffer {slot:?} is no device address")));
    }
    let checked = access.variable.contains(&slot);
    let address = super::pointer::slot_address(cx, fb, slot)?;
    let check = match checked {
        true => Some((slot, cx.push_field(fb, PushField::ZeroAddress)?)),
        false => None,
    };
    Ok(Source { address, check })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot's window widens to `Whole` from any window in the first 2³² bytes at or above the
    /// bind offset, whatever the function's access (the fetch precedes the body's writes and
    /// atomics, so they never reach it); the shared slot's access adds the fetch's read. A window
    /// starting below the bind offset or ending past 2³² bytes above it (which a `u32` displacement
    /// cannot reach) is refused, never truncated.
    #[test]
    fn a_shared_window_widens_within_the_first_four_gigabytes() {
        let four = 1u64 << 32;
        for w in [
            Window::Whole,
            Window::Bounded { start: 0, len: 16 },
            Window::Bounded {
                start: 0,
                len: four,
            },
            Window::Bounded {
                start: (four - 16) as i64,
                len: 16,
            },
        ] {
            assert_eq!(share(w), Ok(Window::Whole), "{w:?}");
        }
        let refused = |r: Result<Window, Error>| {
            r == Err(Unsupported::stage_io(StageIoCause::PulledWindow).into())
        };
        for w in [
            Window::Bounded { start: -4, len: 64 },
            Window::Bounded {
                start: (four - 16) as i64,
                len: 20,
            },
            Window::Bounded {
                start: (four + 16) as i64,
                len: 4,
            },
            Window::Bounded {
                start: 4096,
                len: 1 << 40,
            },
            Window::Bounded {
                start: i64::MAX,
                len: u64::MAX,
            },
        ] {
            assert!(refused(share(w)), "{w:?}");
        }
        for (access, shared) in [
            (AccessSet::READ, AccessSet::READ),
            (AccessSet::WRITE, AccessSet::READ_WRITE),
            (AccessSet::READ_WRITE, AccessSet::READ_WRITE),
            (AccessSet::UNUSED, AccessSet::READ),
        ] {
            assert_eq!(shared_access(access), shared, "{access:?}");
        }
    }
}
