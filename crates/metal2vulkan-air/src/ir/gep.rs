//! The type path of a `getelementptr`: what each of its indices steps over.
//!
//! The first index steps over whole values of the source type; each later one goes into the type
//! the index before it reached, to a struct's field or an array's or vector's element.
//! [`Module::gep_steps`](super::Module::gep_steps) walks that path once per index, without an
//! allocation; each reader adds the steps up in its own arithmetic and answers a path that names
//! nothing in its own way.

use super::constant::ConstTable;
use super::id::TypeId;
use super::inst::Value;
use super::layout::TypeLayouts;
use super::types::{Type, TypeTable};

/// What an index that names no field steps over: the pointer's own elements (the first index), the
/// elements of an array of this length, or the lanes of a vector of this length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Over {
    /// Values of the source type, from the pointer on.
    Pointer,
    /// An array's elements.
    Array(u64),
    /// A vector's lanes.
    Vector(u32),
}

impl Over {
    /// The number of elements stepped over, where the type states one.
    pub fn count(self) -> Option<u64> {
        match self {
            Over::Pointer => None,
            Over::Array(len) => Some(len),
            Over::Vector(len) => Some(u64::from(len)),
        }
    }
}

/// One index of a `getelementptr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// A struct's field, this many bytes into the struct.
    Field(u64),
    /// Elements of type `elem`.
    Elements {
        /// The index operand.
        index: Value,
        /// Its value, where it is a constant.
        konst: Option<i64>,
        /// The type of one element, whose size is the step.
        elem: TypeId,
        /// What holds the elements.
        over: Over,
    },
}

/// The steps of `getelementptr src_ty, _, indices..`, in order. A step is `None`, and the last,
/// where the path names nothing: a struct's field by an index that is no constant or past its
/// fields, a struct without a layout, or an index into a type that holds no elements.
pub(crate) fn steps<'a>(
    (types, consts): (&'a TypeTable, &'a ConstTable),
    layouts: &'a TypeLayouts,
    src_ty: TypeId,
    indices: &'a [Value],
) -> impl Iterator<Item = Option<Step>> + 'a {
    let elements = move |index: Value, elem: TypeId, over: Over| Step::Elements {
        index,
        konst: consts.signed_int(types, index),
        elem,
        over,
    };
    // The type the next index goes into: `None` before the first.
    let mut within: Option<TypeId> = None;
    let mut next = move |index: Value| {
        let Some(ty) = within else {
            within = Some(src_ty);
            return Some(elements(index, src_ty, Over::Pointer));
        };
        let (into, step) = match types.get(ty)? {
            Type::Struct { fields, .. } => {
                let k = usize::try_from(consts.signed_int(types, index)?).ok()?;
                let offset = *layouts.field_offsets(ty)?.get(k)?;
                (*fields.get(k)?, Step::Field(offset))
            }
            Type::Array { elem, len } => (*elem, elements(index, *elem, Over::Array(*len))),
            Type::Vector { elem, len } => (*elem, elements(index, *elem, Over::Vector(*len))),
            _ => return None,
        };
        within = Some(into);
        Some(step)
    };
    let mut ended = false;
    indices.iter().map_while(move |&index| {
        if ended {
            return None;
        }
        let step = next(index);
        ended = step.is_none();
        Some(step)
    })
}

/// The constant byte displacement of `getelementptr src_ty, _, indices..`; `None` where an index is
/// no constant, the path names nothing, or it is not laid out.
pub(crate) fn displacement(
    tables: (&TypeTable, &ConstTable),
    layouts: &TypeLayouts,
    src_ty: TypeId,
    indices: &[Value],
) -> Option<i64> {
    let mut off = 0i64;
    for step in steps(tables, layouts, src_ty, indices) {
        let by = match step? {
            Step::Field(offset) => i64::try_from(offset).ok()?,
            Step::Elements {
                konst, elem, over, ..
            } => {
                let l = layouts.get(elem)?;
                // LLVM steps a vector by its element's allocation size, which is where the element
                // is stored only for byte-sized elements.
                if matches!(over, Over::Vector(_)) && l.alloc_size != l.store_size {
                    return None;
                }
                konst?.checked_mul(i64::try_from(l.alloc_size).ok()?)?
            }
        };
        off = off.checked_add(by)?;
    }
    Some(off)
}
