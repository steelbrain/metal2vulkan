//! OpenCL C's `shuffle` and `shuffle2`, as Apple's OpenCL compiler spells them:
//! `air.shuffle.<R>.<S>.<M>`, `R (S x, M mask)`, and `air.shuffle2.<R>.<S>.<M>`,
//! `R (S x, S y, M mask)`. `R` is `v<n><E>` and `S` `v<m><E>` of one element `E`, `M` `v<n>i<w>`
//! with `w` the bits of `E`, and `n` and `m` each one of 2, 4, 8 and 16. Canonicalization makes each
//! call its element reads (`canon::shuffle`).

use super::sig::{Operand, Signature};
use super::ty::{Elem, NumTy};

/// A decoded `shuffle` or `shuffle2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Shuffle {
    /// The function is `shuffle2`, which reads two vectors.
    pub two: bool,
    /// The result's type.
    pub to: NumTy,
    /// The lanes of each vector read.
    pub from: u32,
}

impl Shuffle {
    /// Parse the part of a name after `air.`. `None` is no `shuffle`.
    pub(super) fn parse(rest: &str) -> Option<Shuffle> {
        let mut t = rest.split('.');
        let two = match t.next()? {
            "shuffle" => false,
            "shuffle2" => true,
            _ => return None,
        };
        let mut ty = || NumTy::parse(t.next()?);
        let (to, from, mask) = (ty()?, ty()?, ty()?);
        let lanes = |ty: NumTy| matches!(ty.lanes, 2 | 4 | 8 | 16);
        let shuffle = Shuffle {
            two,
            to,
            from: from.lanes,
        };
        (t.next().is_none()
            && lanes(to)
            && lanes(from)
            && from.elem == to.elem
            && Some(mask) == shuffle.mask())
        .then_some(shuffle)
    }

    /// The mask's type: a lane as wide as the result's for each of its lanes.
    fn mask(&self) -> Option<NumTy> {
        Some(self.to.with_elem(match self.to.elem {
            Elem::I8 => Elem::I8,
            Elem::I16 | Elem::F16 => Elem::I16,
            Elem::I32 | Elem::F32 => Elem::I32,
            Elem::I64 => Elem::I64,
            _ => return None,
        }))
    }

    /// `R (S, M)`, or `R (S, S, M)`.
    pub fn signature(&self) -> Signature {
        let from = Operand::Num(NumTy {
            elem: self.to.elem,
            lanes: self.from,
        });
        let mask = Operand::Num(self.mask().unwrap_or(self.to));
        let to = Operand::Num(self.to);
        match self.two {
            true => Signature::new(to, &[from, from, mask]),
            false => Signature::new(to, &[from, mask]),
        }
    }
}
