//! OpenCL C's work-group copies and their events, as Apple's OpenCL compiler spells them:
//! `air.async_wg_copy.p<dst>T.p<src>T(dst, src, i64 n, event)` and `air.async_wg_strided_copy`,
//! whose `i64 stride` follows `n`, between device (`p1`) and threadgroup (`p3`) memory;
//! `air.get_null_wg_event()`; and `air.wait_wg_events(i32 count, ptr events)`. An event is a
//! threadgroup pointer. Canonicalization makes each call its loads, stores and barrier
//! (`canon::group_copy`).

use super::sig::{num, Operand, Signature};
use super::ty::{Elem, NumTy};
use crate::ir::AddrSpace;

/// A decoded work-group copy or event function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GroupCopy {
    /// `air.async_wg_copy` or `air.async_wg_strided_copy`.
    Copy {
        /// The element.
        ty: NumTy,
        /// The copy is from device to threadgroup memory; else the other way.
        inward: bool,
        /// The call states a stride, in elements, of the device's side.
        strided: bool,
    },
    /// `air.get_null_wg_event`.
    NullEvent,
    /// `air.wait_wg_events`.
    Wait,
}

/// The space and element of a pointer's token, `p1` or `p3` and the element's type.
fn pointee(token: &str) -> Option<(AddrSpace, NumTy)> {
    let (space, ty) = match token.strip_prefix("p1") {
        Some(ty) => (AddrSpace::Device, ty),
        None => (AddrSpace::Threadgroup, token.strip_prefix("p3")?),
    };
    Some((space, NumTy::parse(ty)?))
}

impl GroupCopy {
    /// Parse the part of a name after `air.`. `None` is none of them, or a copy within one memory.
    pub(super) fn parse(rest: &str) -> Option<GroupCopy> {
        match rest {
            "get_null_wg_event" => return Some(GroupCopy::NullEvent),
            "wait_wg_events" => return Some(GroupCopy::Wait),
            _ => {}
        }
        let mut t = rest.split('.');
        let strided = match t.next()? {
            "async_wg_copy" => false,
            "async_wg_strided_copy" => true,
            _ => return None,
        };
        let ((to, ty), (from, read)) = (pointee(t.next()?)?, pointee(t.next()?)?);
        let known = !matches!(ty.elem, Elem::I1);
        (t.next().is_none() && known && ty == read && to != from).then_some(GroupCopy::Copy {
            ty,
            inward: to == AddrSpace::Threadgroup,
            strided,
        })
    }

    /// `event (dst, src, i64 n[, i64 stride], event)`, `event ()` or `void (i32, ptr)`.
    pub fn signature(&self) -> Signature {
        let event = Operand::Ptr(AddrSpace::Threadgroup);
        let count = num(Elem::I64, 1);
        match *self {
            GroupCopy::Copy {
                inward, strided, ..
            } => {
                let device = Operand::Ptr(AddrSpace::Device);
                let (to, from) = match inward {
                    true => (event, device),
                    false => (device, event),
                };
                match strided {
                    true => Signature::new(event, &[to, from, count, count, event]),
                    false => Signature::new(event, &[to, from, count, event]),
                }
            }
            GroupCopy::NullEvent => Signature::new(event, &[]),
            GroupCopy::Wait => Signature::new(
                Operand::Void,
                &[num(Elem::I32, 1), Operand::Ptr(AddrSpace::Thread)],
            ),
        }
    }
}
