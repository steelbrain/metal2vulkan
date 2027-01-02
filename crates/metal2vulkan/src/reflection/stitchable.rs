//! What a `[[stitchable]]` function says of its signature, as `MTLFunction` answers it
//! (`returnType`, `arguments`). A stitching graph passes values and not resources, so this is no
//! list of bindings: an argument has neither an index nor a use.

use crate::air::abi::{self, StitchingKind};
use crate::budget::Meter;
use crate::error::Error;
use crate::library::Function;
use crate::metal::{BindingAccess, DataType, TextureType};

/// The return type and the arguments of a stitchable function.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StitchableReflection {
    /// `returnType`; [`StitchableKind::Void`] for a function that returns nothing.
    pub result: StitchableType,
    /// `arguments`, in the order of the signature.
    pub arguments: Vec<StitchableArgument>,
}

/// An argument of a stitchable function.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StitchableArgument {
    /// Its name; `None` where the library was made without the names of arguments.
    pub name: Option<String>,
    /// Its type.
    pub ty: StitchableType,
}

/// A type of a stitchable function's signature.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StitchableType {
    /// Its bytes, 0 where AIR states none (`void`, an atomic).
    pub size: u32,
    /// Its alignment.
    pub alignment: u32,
    /// What it is.
    pub kind: StitchableKind,
}

/// What a [`StitchableType`] is.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StitchableKind {
    /// A scalar, a vector or a matrix. Metal answers a packed vector as the plain one.
    Data(DataType),
    /// A structure, with its members in order. An atomic is one with a name and no members.
    Struct {
        /// Its name, as the program scopes it.
        name: String,
        /// Its members.
        members: Vec<StitchableMember>,
    },
    /// An array `T[N]`.
    Array {
        /// The type of an element.
        element: Box<StitchableType>,
        /// The element count.
        length: u32,
    },
    /// A pointer or a reference, to this.
    Pointer(Box<StitchableType>),
    /// A texture.
    Texture {
        /// Its `textureType`.
        texture_type: TextureType,
        /// The type of its components.
        data_type: DataType,
        /// What the function may do with it.
        access: BindingAccess,
        /// Whether it is a depth texture.
        depth: bool,
    },
    /// A sampler.
    Sampler,
    /// Nothing: a function without a return value, and what a `void *` points to.
    Void,
    /// A type Metal gives no data type for (`MTLDataTypeNone`): an enumeration, a union,
    /// `array<T, N>`, a function table, a packed pixel type.
    Other,
}

/// A member of a structure.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StitchableMember {
    /// Its name.
    pub name: String,
    /// Its byte offset.
    pub offset: u32,
    /// Its type.
    pub ty: StitchableType,
}

/// The signature of `f`, or `None` for a function that is not stitchable, and for one of AIR 2.3,
/// which states a size and an alignment for each value and no type.
pub(crate) fn stitchable_reflection(
    f: &Function,
    m: &mut Meter,
) -> Result<Option<StitchableReflection>, Error> {
    f.with_visible(m, |module, v, m| {
        let Some(info) = &v.stitching else {
            return Ok(None);
        };
        let Some(values) = abi::stitching_values(module, v.func, m)? else {
            return Ok(None);
        };
        let result = values.result.map(named).unwrap_or(StitchableType {
            size: 0,
            alignment: 0,
            kind: StitchableKind::Void,
        });
        let mut arguments = Vec::new();
        m.reserve_exact(&mut arguments, info.arguments.len())?;
        for (a, ty) in info.arguments.iter().zip(values.arguments) {
            arguments.push(StitchableArgument {
                name: a.name.as_ref().map(ToString::to_string),
                ty: named(ty),
            });
        }
        Ok(Some(StitchableReflection { result, arguments }))
    })
    .map(Option::flatten)
}

/// AIR's types by `MTLDataType`.
fn named(v: abi::StitchingValue) -> StitchableType {
    let boxed = |v: Box<abi::StitchingValue>| Box::new(named(*v));
    let kind = match v.kind {
        StitchingKind::Plain(name) => {
            let plain = name.strip_prefix("packed_").unwrap_or(&name);
            super::types::data_type(plain).map_or(StitchableKind::Other, StitchableKind::Data)
        }
        StitchingKind::Void => StitchableKind::Void,
        StitchingKind::Sampler => StitchableKind::Sampler,
        StitchingKind::Pointer(to) => StitchableKind::Pointer(boxed(to)),
        StitchingKind::Array(element, length) => StitchableKind::Array {
            element: boxed(element),
            length,
        },
        StitchingKind::Struct(name, members) => StitchableKind::Struct {
            name,
            members: (members.into_iter())
                .map(|m| StitchableMember {
                    name: m.name,
                    offset: m.offset,
                    ty: named(m.value),
                })
                .collect(),
        },
        StitchingKind::Texture(name) => {
            let access = match name.rsplit_once(", ").map(|(_, a)| a.trim_end_matches('>')) {
                Some("write") => BindingAccess::WriteOnly,
                Some("read_write") => BindingAccess::ReadWrite,
                _ => BindingAccess::ReadOnly,
            };
            match super::types::texture(&name) {
                Some(t) => StitchableKind::Texture {
                    texture_type: t.texture_type,
                    data_type: t.data_type,
                    access,
                    depth: t.depth,
                },
                None => StitchableKind::Other,
            }
        }
        _ => StitchableKind::Other,
    };
    StitchableType {
        size: v.size,
        alignment: v.alignment,
        kind,
    }
}
