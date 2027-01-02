//! Types and the type interner.
//!
//! Pointers carry only their address space: pointee types are erased at decode and kept in the
//! decoder's decode-only `PointeeTable`. Memory uses the explicit access types of loads, stores,
//! and GEPs plus the [`super::DataLayout`]. Erasure also makes the type graph acyclic, so the
//! interner can require every referenced type to exist already: a child id is always smaller than
//! its parent's, and whole-table passes (layout, printing) run in one forward sweep with no
//! recursion.

use std::fmt;

use super::id::{Arena, Sym, TypeId};
use super::intern::{tag, Index};
use crate::budget::Meter;
use crate::error::{Error, Feature, Limit, Unsupported};
use crate::error::{InputError, InputErrorKind, Location, VerifyError};

/// An AIR type. Interned: equal types have equal [`TypeId`]s.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    /// `void`: no value.
    Void,
    /// `label`: the type of a basic block.
    Label,
    /// `metadata`: the type of a metadata operand to an intrinsic call.
    Metadata,
    /// An integer of 1..=64 bits. Widths such as `i2`/`i40` exist in the corpus; lowering decides
    /// their support.
    Int(u8),
    /// An integer of 65..=2^23 bits. LLVM's optimizer makes one of a union, or of a structure read
    /// as another type, in a function's own memory. Canonicalization makes each the 32-bit words it
    /// stands for (`canon::wide_integers`), so lowering meets none.
    Wide(u32),
    /// `half`: IEEE binary16.
    Half,
    /// `bfloat`: the 16-bit brain floating-point format (8 exponent bits, 7 mantissa bits).
    BFloat,
    /// `float`: IEEE binary32.
    Float,
    /// `double`: IEEE binary64.
    Double,
    /// A fixed vector of `len >= 1` integer, floating-point, or pointer elements.
    Vector {
        /// The element type.
        elem: TypeId,
        /// The number of lanes.
        len: u32,
    },
    /// An array of a sized element type.
    Array {
        /// The element type.
        elem: TypeId,
        /// The number of elements.
        len: u64,
    },
    /// A literal or identified struct. `name` is for diagnostics and keeps identified structs
    /// nominal (as in LLVM); no decision may branch on it.
    Struct {
        /// The field types, in order.
        fields: Box<[TypeId]>,
        /// A packed struct (`<{ ... }>`): no padding between fields, alignment 1.
        packed: bool,
        /// The identified struct's name; `None` for a literal struct.
        name: Option<Sym>,
    },
    /// An identified struct without a body (for example a texture handle's pointee in older
    /// inputs). Never interpreted by name: resource identity comes from the metadata ABI.
    OpaqueStruct {
        /// The struct's name, when the bitcode gives one.
        name: Option<Sym>,
    },
    /// A pointer into `space`; the pointee is erased.
    Ptr {
        /// The address space pointed into.
        space: AddrSpace,
    },
    /// A function type. `vararg` is representable but refused where used.
    Function {
        /// The return type; `void` when the function returns nothing.
        ret: TypeId,
        /// The parameter types, in order.
        params: Box<[TypeId]>,
        /// Whether the function takes variable arguments (`...`).
        vararg: bool,
    },
}

impl Type {
    /// The widest integer LLVM has, in bits.
    pub(crate) const WIDEST: u32 = 1 << 23;

    /// The width in bits of a floating-point type.
    pub fn float_bits(&self) -> Option<u32> {
        match self {
            Type::Half | Type::BFloat => Some(16),
            Type::Float => Some(32),
            Type::Double => Some(64),
            _ => None,
        }
    }

    /// Whether this is a floating-point scalar.
    pub fn is_float(&self) -> bool {
        self.float_bits().is_some()
    }

    /// Whether this may be a vector element.
    pub fn is_vector_element(&self) -> bool {
        matches!(self, Type::Int(_) | Type::Wide(_) | Type::Ptr { .. }) || self.is_float()
    }

    /// Whether values of this type have a size (and so may be stored, loaded, and passed).
    pub fn is_sized(&self) -> bool {
        matches!(
            self,
            Type::Int(_)
                | Type::Wide(_)
                | Type::Half
                | Type::BFloat
                | Type::Float
                | Type::Double
                | Type::Vector { .. }
                | Type::Array { .. }
                | Type::Struct { .. }
                | Type::Ptr { .. }
        )
    }

    /// Whether this is an aggregate (struct or array).
    pub fn is_aggregate(&self) -> bool {
        matches!(self, Type::Array { .. } | Type::Struct { .. })
    }

    /// The types this type refers to directly.
    pub fn children(&self) -> Vec<TypeId> {
        match self {
            Type::Vector { elem, .. } | Type::Array { elem, .. } => vec![*elem],
            Type::Struct { fields, .. } => fields.to_vec(),
            Type::Function { ret, params, .. } => std::iter::once(*ret)
                .chain(params.iter().copied())
                .collect(),
            Type::Void
            | Type::Label
            | Type::Metadata
            | Type::Int(_)
            | Type::Wide(_)
            | Type::Half
            | Type::BFloat
            | Type::Float
            | Type::Double
            | Type::OpaqueStruct { .. }
            | Type::Ptr { .. } => Vec::new(),
        }
    }
}

/// An AIR address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AddrSpace {
    /// `thread`: memory private to one thread (locals and the stack).
    Thread = 0,
    /// `device`: read-write buffer memory every thread can reach.
    Device = 1,
    /// `constant`: read-only buffer memory every thread can reach.
    Constant = 2,
    /// `threadgroup`: memory shared by the threads of one threadgroup.
    Threadgroup = 3,
    /// `threadgroup_imageblock`: a tile's imageblock, a region of threadgroup memory.
    ThreadgroupImageblock = 4,
    /// `ray_data`: a ray's payload, which the intersection functions of its traversal read and write
    /// (`[[payload]]`).
    RayData = 5,
    /// `object_data`: an object function's payload, which the mesh functions it launches read
    /// (`[[payload]]`).
    ObjectData = 6,
    /// A mesh function's output handle (`metal::mesh<..>`, an opaque struct).
    MeshOutput = 7,
    /// MSL 4.1's generic address space: a pointer declared with no address space, which a device,
    /// thread or threadgroup pointer converts to (`addrspacecast`) and keeps pointing into its
    /// space; `air.is_{device,thread,threadgroup}_pointer` asks which. Canonicalization gives each
    /// generic pointer the one space every pointer it may hold comes from (`canon::generic`).
    Generic = 8,
}

impl AddrSpace {
    /// Every address space.
    #[cfg(test)]
    pub const ALL: [AddrSpace; 9] = [
        AddrSpace::Thread,
        AddrSpace::Device,
        AddrSpace::Constant,
        AddrSpace::Threadgroup,
        AddrSpace::ThreadgroupImageblock,
        AddrSpace::RayData,
        AddrSpace::ObjectData,
        AddrSpace::MeshOutput,
        AddrSpace::Generic,
    ];

    /// The address space numbered `n` in LLVM IR.
    pub fn from_raw(n: u32) -> Result<AddrSpace, Unsupported> {
        match n {
            0 => Ok(AddrSpace::Thread),
            1 => Ok(AddrSpace::Device),
            2 => Ok(AddrSpace::Constant),
            3 => Ok(AddrSpace::Threadgroup),
            4 => Ok(AddrSpace::ThreadgroupImageblock),
            5 => Ok(AddrSpace::RayData),
            6 => Ok(AddrSpace::ObjectData),
            7 => Ok(AddrSpace::MeshOutput),
            8 => Ok(AddrSpace::Generic),
            _ => Err(Unsupported::not_implemented(Feature::AddressSpace(n))),
        }
    }

    /// The LLVM IR number of this address space.
    pub const fn raw(self) -> u32 {
        self as u32
    }
}

impl fmt::Display for AddrSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "addrspace({})", self.raw())
    }
}

/// The module's type interner.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TypeTable {
    types: Arena<TypeId, Type>,
    index: Index<TypeId>,
    /// What each type holds, by id: read from its children's at interning, which precede it.
    held: Arena<TypeId, Held>,
}

/// What a type is or holds at any depth, as a struct, array or vector does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Held {
    /// A bit for the space of each pointer ([`AddrSpace`]'s number).
    spaces: u16,
    /// How many structs and arrays nest in one another, an array of no element holding none, and at
    /// most [`u16::MAX`].
    levels: u16,
    /// Its scalars, a vector's lanes counted singly, and at most [`u32::MAX`].
    scalars: u32,
}

/// A malformed-type error at module scope.
pub(crate) fn malformed_type() -> Error {
    Error::InvalidInput(InputError::new(
        InputErrorKind::Verify(VerifyError::MalformedType),
        Location::module(),
    ))
}

impl TypeTable {
    /// An empty table.
    pub fn new() -> TypeTable {
        TypeTable::default()
    }

    /// Intern the type of a function that returns `ret` and takes `params` alone.
    pub(crate) fn function(
        &mut self,
        ret: TypeId,
        params: &[TypeId],
        meter: &mut Meter,
    ) -> Result<TypeId, Error> {
        let ty = Type::Function {
            ret,
            params: params.into(),
            vararg: false,
        };
        self.intern(ty, meter)
    }

    /// Intern `ty`, checking it is well formed: children exist, integer widths are 1..=64, or
    /// 65..=2^23 of a [`Type::Wide`],
    /// vector elements are scalars, aggregate members are sized, and function signatures take
    /// and return value types. The table is capped at [`Limit::TypeCount`].
    pub fn intern(&mut self, ty: Type, meter: &mut Meter) -> Result<TypeId, Error> {
        let tag = tag(&ty);
        if let Some(id) = self.index.find(tag, |id| self.types.get(id) == Some(&ty)) {
            return Ok(id);
        }
        self.check(&ty)?;
        meter.cap(Limit::TypeCount, self.types.len() as u64 + 1)?;
        let children = match &ty {
            Type::Struct { fields, .. } => fields.len(),
            Type::Function { params, .. } => params.len(),
            _ => 0,
        };
        meter.charge(std::mem::size_of::<TypeId>().saturating_mul(children))?;
        let held = self.held(&ty);
        let id = self.types.push(ty, meter)?;
        self.held.push(held, meter)?;
        self.index.insert(tag, id, meter)?;
        Ok(id)
    }

    /// What `ty`, whose children are interned, holds.
    fn held(&self, ty: &Type) -> Held {
        let of = |id: &TypeId| self.held.get(*id).copied().unwrap_or_default();
        let inside = |held: Held| Held {
            levels: held.levels.saturating_add(1),
            ..held
        };
        match ty {
            Type::Ptr { space } => Held {
                spaces: 1 << *space as u16,
                levels: 0,
                scalars: 1,
            },
            Type::Struct { fields, .. } => {
                let fields = fields.iter().map(|f| inside(of(f)));
                fields.fold(Held::default(), |all, f| Held {
                    spaces: all.spaces | f.spaces,
                    levels: all.levels.max(f.levels),
                    scalars: all.scalars.saturating_add(f.scalars),
                })
            }
            Type::Array { elem, len: 0 } => Held {
                spaces: of(elem).spaces,
                ..Held::default()
            },
            Type::Array { elem, len } => {
                let each = inside(of(elem));
                let len = u32::try_from(*len).unwrap_or(u32::MAX);
                Held {
                    scalars: each.scalars.saturating_mul(len),
                    ..each
                }
            }
            Type::Vector { elem, len } => Held {
                scalars: *len,
                ..of(elem)
            },
            _ => Held {
                scalars: 1,
                ..Held::default()
            },
        }
    }

    fn check(&self, ty: &Type) -> Result<(), Error> {
        let child = |id: TypeId| self.types.get(id).ok_or_else(malformed_type);
        let ok = match ty {
            Type::Int(bits) => (1..=64).contains(bits),
            Type::Wide(bits) => (65..=Type::WIDEST).contains(bits),
            Type::Vector { elem, len } => *len >= 1 && child(*elem)?.is_vector_element(),
            Type::Array { elem, .. } => child(*elem)?.is_sized(),
            Type::Struct { fields, .. } => {
                let mut ok = true;
                for &f in fields.iter() {
                    ok &= child(f)?.is_sized();
                }
                ok
            }
            Type::Function { ret, params, .. } => {
                let ret = child(*ret)?;
                let mut ok = matches!(ret, Type::Void) || ret.is_sized();
                for &p in params.iter() {
                    let p = child(p)?;
                    ok &= p.is_sized() || matches!(p, Type::Metadata);
                }
                ok
            }
            Type::Void
            | Type::Label
            | Type::Metadata
            | Type::Half
            | Type::BFloat
            | Type::Float
            | Type::Double
            | Type::OpaqueStruct { .. }
            | Type::Ptr { .. } => true,
        };
        if ok {
            Ok(())
        } else {
            Err(malformed_type())
        }
    }

    /// The id of `ty` if it is interned.
    pub fn lookup(&self, ty: &Type) -> Option<TypeId> {
        self.index
            .find(tag(ty), |id| self.types.get(id) == Some(ty))
    }

    /// The type at `id`.
    pub fn get(&self, id: TypeId) -> Option<&Type> {
        self.types.get(id)
    }

    /// The type of parameter `i` of function type `id`.
    pub(crate) fn param(&self, id: TypeId, i: usize) -> Option<TypeId> {
        match self.get(id)? {
            Type::Function { params, .. } => params.get(i).copied(),
            _ => None,
        }
    }

    /// Whether `id` is in range.
    pub fn contains(&self, id: TypeId) -> bool {
        self.types.contains(id)
    }

    /// The type the path `indices` selects inside aggregate `agg`: a struct's field, an array's
    /// element within its length. `None` for an empty path or one that leaves the aggregate.
    pub(crate) fn aggregate_leaf(&self, agg: TypeId, indices: &[u32]) -> Option<TypeId> {
        if indices.is_empty() {
            return None;
        }
        indices
            .iter()
            .try_fold(agg, |cur, &i| match self.get(cur)? {
                Type::Struct { fields, .. } => fields.get(i as usize).copied(),
                Type::Array { elem, len } if u64::from(i) < *len => Some(*elem),
                _ => None,
            })
    }

    /// The number of types.
    pub(crate) fn len(&self) -> usize {
        self.types.len()
    }

    /// Every `(id, type)` in id order; children precede parents.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (TypeId, &Type)> + '_ {
        self.types.iter()
    }

    /// Whether `id` is a pointer or an aggregate (a struct, array, or vector) that holds one at
    /// any depth. Each type's answer is kept at interning, from its children's, so asking costs
    /// one lookup however its members share types.
    pub fn holds_pointer(&self, id: TypeId) -> bool {
        self.held.get(id).is_some_and(|held| held.spaces != 0)
    }

    /// [`TypeTable::holds_pointer`] of a pointer into `space`.
    pub(crate) fn holds_pointer_into(&self, id: TypeId, space: AddrSpace) -> bool {
        let bit = 1 << space as u16;
        self.held.get(id).is_some_and(|held| held.spaces & bit != 0)
    }

    /// The scalars `id` is or holds, a vector's lanes counted singly, and how many levels of
    /// structs and arrays nest in it, an array of no element holding neither. Each stops at its
    /// type's most.
    pub(crate) fn scalars(&self, id: TypeId) -> (u32, u16) {
        let held = self.held.get(id);
        held.map_or((0, 0), |held| (held.scalars, held.levels))
    }

    /// Whether `id` is sized.
    pub fn is_sized(&self, id: TypeId) -> bool {
        self.get(id).is_some_and(Type::is_sized)
    }

    /// The element type of a vector, or `id` itself for a non-vector.
    pub fn scalar(&self, id: TypeId) -> TypeId {
        match self.get(id) {
            Some(Type::Vector { elem, .. }) => *elem,
            _ => id,
        }
    }

    /// The lane count of a vector type.
    pub fn lanes(&self, id: TypeId) -> Option<u32> {
        match self.get(id) {
            Some(Type::Vector { len, .. }) => Some(*len),
            _ => None,
        }
    }

    /// The integer width of `id` or of its vector element, of at most 64 bits.
    pub fn int_bits(&self, id: TypeId) -> Option<u8> {
        match self.get(self.scalar(id)) {
            Some(Type::Int(bits)) => Some(*bits),
            _ => None,
        }
    }

    /// The integer width of `id` or of its vector element, whether of a [`Type::Int`] or a
    /// [`Type::Wide`].
    pub(crate) fn any_int_bits(&self, id: TypeId) -> Option<u32> {
        match self.get(self.scalar(id)) {
            Some(Type::Int(bits)) => Some(u32::from(*bits)),
            Some(Type::Wide(bits)) => Some(*bits),
            _ => None,
        }
    }

    /// The floating-point width of `id` or of its vector element.
    pub fn float_bits(&self, id: TypeId) -> Option<u32> {
        self.get(self.scalar(id)).and_then(Type::float_bits)
    }

    /// The address space of a pointer type, or of a vector of pointers' element.
    pub fn ptr_space(&self, id: TypeId) -> Option<AddrSpace> {
        match self.get(self.scalar(id)) {
            Some(Type::Ptr { space }) => Some(*space),
            _ => None,
        }
    }
}
