//! `!air.visible`: the functions a module exports to the Metal linker.
//!
//! Each list entry is `!{ptr @fn, !outputs, !inputs[, !stitching][, !annotation]}`:
//!
//! - `!outputs` holds at most one `!{!"air.visible_output", <attr>*}` node, the return value;
//! - `!inputs` holds one node per LLVM parameter, `!{i32 <param>, !"air.visible_input",
//!   <attr>*}` or `!{i32 <param>, !"air.visible_padding"}`;
//! - the attributes are `air.arg_type_name`, `air.arg_name` and (inputs only) `air.arg_unused`, the
//!   mark of a parameter the function does not read (it stays one of its parameters), each at most
//!   once;
//! - `!stitching` (a `[[stitchable]]` function) is `!{!"air.stitching_info", <result>,
//!   <argument>*}`, where the result is `null` (a `void` function) or a stitching type, each
//!   argument is `!{!"air.stitching_argument", <stitching type>[, !"<name>"]}`, and a stitching
//!   type is `!{!"air.stitching_type", !<descriptor>, <helper>, <helper>, <helper>, <helper>}`
//!   with each helper a function or `null`;
//! - a module of AIR 2.3 writes a stitching type as `!{!"air.stitching_type", i32 <size>,
//!   i32 <alignment>, <helper>, <helper>, <helper>}`, and `!stitching` lists its arguments' types
//!   themselves, without the `air.stitching_argument` node around each, so without a name;
//! - `!annotation` is `!{!"air.user_annotation", !"<text>"}`, the string of the function's
//!   `[[user_annotation("...")]]`.
//!
//! The recursive MSL type descriptor of a stitching type is only required to be a node here: it
//! describes the value for a stitching graph, which no translation reads (the helper functions
//! are ordinary functions of the module). Everything else is strict: an unknown key, a missing
//! operand, or a repeated attribute is an [`AbiError`]. What the descriptor says is decoded apart
//! from that, and only where it is asked for ([`stitching_values`]), so that one this module cannot
//! read refuses no shader.

use super::args::key_of;
use super::core_image::{attrs, INPUT, RESULT_NAMES};
use super::keys::Key;
use super::md::{saw_str, EntryHead, Ops, Site, Tok};
use super::{
    Stitching, StitchingArgument, StitchingKind, StitchingMember, StitchingType, StitchingValue,
    StitchingValues, VisibleFunction, VisibleOutput, VisibleParam, VisibleParamKind,
};
use crate::budget::Meter;
use crate::error::{AbiError, DiagName, Error};
use crate::ir::{FuncId, MdId, Module};

/// Decode one `!air.visible` entry.
pub(super) fn function(m: &Module, id: MdId, meter: &mut Meter) -> Result<VisibleFunction, Error> {
    let key = Some("air.visible");
    let mut head = EntryHead::read(m, id, (key, key), meter)?;
    let n = &mut head.rest;
    let (mut stitched, mut user_annotation) = (None, None);
    while !n.is_done() {
        meter.tick(1)?;
        let id = n.child(key)?;
        let again = match annotation(m, id, &head.site, meter)? {
            Some(text) => user_annotation.replace(text).is_some(),
            None => {
                (stitched.replace(stitching(m, id, &head.site, meter, |_, _| Ok(()))?)).is_some()
            }
        };
        if again {
            return Err(head.site.err(AbiError::BadValue, key));
        }
    }
    let site = &head.site;

    let mut outputs = Vec::new();
    meter.reserve_exact(&mut outputs, head.outputs.len())?;
    for &op in head.outputs {
        meter.tick(1)?;
        let op = op.ok_or_else(|| site.err(AbiError::BadValue, key))?;
        let mut o = Ops::node(m, op, site.clone())?;
        match key_of(&mut o)? {
            Key::VisibleOutput => {}
            other => return Err(site.err(AbiError::UnknownKey, Some(other.name()))),
        }
        let type_name = attrs(&mut o, &[RESULT_NAMES], meter)?.type_name;
        outputs.push(VisibleOutput { type_name });
    }

    let mut params = Vec::new();
    meter.reserve_exact(&mut params, head.inputs.len())?;
    for &op in head.inputs {
        let (param, mut i) = head.input(m, op, key, meter)?;
        let kind = match key_of(&mut i)? {
            Key::VisibleInput => {
                let a = attrs(&mut i, &[INPUT], meter)?;
                VisibleParamKind::Input {
                    type_name: a.type_name,
                    name: a.name,
                    unused: a.unused,
                }
            }
            Key::VisiblePadding => {
                i.finish()?;
                VisibleParamKind::Padding
            }
            other => return Err(i.site.err(AbiError::UnknownKey, Some(other.name()))),
        };
        params.push(VisibleParam { param, kind });
    }
    Ok(VisibleFunction {
        func: head.func,
        params,
        outputs,
        stitching: stitched,
        user_annotation,
        name: head.name,
    })
}

/// The text of node `id` where it is `!{!"air.user_annotation", !"<text>"}`; `None` for any other
/// node.
pub(super) fn annotation(
    m: &Module,
    id: MdId,
    site: &Site,
    meter: &mut Meter,
) -> Result<Option<DiagName>, Error> {
    let key = Some("air.user_annotation");
    let mut n = Ops::node(m, id, site.clone())?;
    if n.is_done() {
        return Ok(None);
    }
    match n.next(key)? {
        Tok::Str(b"air.user_annotation") => {}
        _ => return Ok(None),
    }
    let text = n.diag(key, meter)?;
    n.finish()?;
    Ok(Some(text))
}

const STITCHING_INFO: &str = "air.stitching_info";
const STITCHING_ARGUMENT: &str = "air.stitching_argument";
const STITCHING_TYPE: &str = "air.stitching_type";

/// `!{!"air.stitching_info", null | <stitching type>, <argument>*}`.
fn stitching(
    m: &Module,
    id: MdId,
    site: &Site,
    meter: &mut Meter,
    mut descriptor: impl FnMut(MdId, &mut Meter) -> Result<(), Error>,
) -> Result<Stitching, Error> {
    let key = Some(STITCHING_INFO);
    let mut n = Ops::node(m, id, site.clone())?;
    tag(&mut n, STITCHING_INFO)?;
    let result = match n.next(key)? {
        Tok::Null => None,
        Tok::Node(ty) => Some(stitching_type(m, ty, site, &mut descriptor, meter)?),
        _ => return Err(site.err(AbiError::BadValue, key)),
    };
    let mut arguments = Vec::new();
    meter.reserve_exact(&mut arguments, n.len().saturating_sub(2))?;
    while !n.is_done() {
        meter.tick(1)?;
        let arg_key = Some(STITCHING_ARGUMENT);
        let arg = n.child(key)?;
        if let Some(ty) = sized_stitching_type(m, arg, site)? {
            arguments.push(StitchingArgument { ty, name: None });
            continue;
        }
        let mut a = Ops::node(m, arg, site.clone())?;
        tag(&mut a, STITCHING_ARGUMENT)?;
        let ty = stitching_type(m, a.child(arg_key)?, site, &mut descriptor, meter)?;
        let name = if a.is_done() {
            None
        } else {
            Some(a.diag(arg_key, meter)?)
        };
        a.finish()?;
        arguments.push(StitchingArgument { ty, name });
    }
    Ok(Stitching { result, arguments })
}

/// `!{!"air.stitching_type", !<descriptor>, <helper> x 4}`, each helper a function or `null`, or
/// AIR 2.3's form ([`sized_stitching_type`]).
fn stitching_type(
    m: &Module,
    id: MdId,
    site: &Site,
    descriptor: &mut impl FnMut(MdId, &mut Meter) -> Result<(), Error>,
    meter: &mut Meter,
) -> Result<StitchingType, Error> {
    if let Some(ty) = sized_stitching_type(m, id, site)? {
        return Ok(ty);
    }
    let key = Some(STITCHING_TYPE);
    let mut n = Ops::node(m, id, site.clone())?;
    tag(&mut n, STITCHING_TYPE)?;
    descriptor(n.child(key)?, meter)?;
    let mut helpers = [None; 4];
    read_helpers(&mut n, &mut helpers, site)?;
    n.finish()?;
    Ok(StitchingType { helpers })
}

/// AIR 2.3's stitching type, `!{!"air.stitching_type", i32 <size>, i32 <alignment>, <helper> x 3}`:
/// the value's size and alignment in place of its descriptor, and one helper fewer. `None` for a
/// node that is no stitching type or whose first operand is not a number.
fn sized_stitching_type(m: &Module, id: MdId, site: &Site) -> Result<Option<StitchingType>, Error> {
    let key = Some(STITCHING_TYPE);
    let mut n = Ops::node(m, id, site.clone())?;
    let tagged = matches!(n.next(key)?, Tok::Str(s) if s == STITCHING_TYPE.as_bytes());
    if !tagged || !matches!(n.peek(), Some(Tok::Int { .. })) {
        return Ok(None);
    }
    n.u32(key)?;
    n.u32(key)?;
    let mut helpers = [None; 4];
    let [three @ .., _] = &mut helpers;
    read_helpers(&mut n, three, site)?;
    n.finish()?;
    Ok(Some(StitchingType { helpers }))
}

/// The next operands of a stitching type, each a function or `null`, into `helpers`.
fn read_helpers(n: &mut Ops<'_>, helpers: &mut [Option<FuncId>], site: &Site) -> Result<(), Error> {
    let key = Some(STITCHING_TYPE);
    for helper in helpers {
        *helper = match n.next(key)? {
            Tok::Func(f) => Some(f),
            Tok::Null => None,
            _ => return Err(site.err(AbiError::BadValue, key)),
        };
    }
    Ok(())
}

/// The node's leading tag string must be `want`; another is `UnknownKey`, naming it.
fn tag(n: &mut Ops<'_>, want: &'static str) -> Result<(), Error> {
    let s = n.string(Some(want))?;
    if s == want.as_bytes() {
        Ok(())
    } else {
        Err(n.site.unknown(Some(want), saw_str(s)))
    }
}

/// The structures, pointers and arrays a descriptor is followed through. A structure that points to
/// its own type would lead on for ever; Metal's own answer stops at the pointer.
const DEPTH: u32 = 12;

/// The MSL types of a stitchable function's signature. When the function has no stitching
/// information or gives sizes and alignments alone (AIR 2.3), returns `None`. The ordinary
/// decoder does not read the descriptors, so an unknown layout cannot prevent translation.
pub fn stitching_values(
    m: &Module,
    func: FuncId,
    meter: &mut Meter,
) -> Result<Option<StitchingValues>, Error> {
    let key = Some("air.visible");
    for named in m.named_md() {
        meter.tick(1)?;
        if m.symbols().get(named.name) != Some(b"air.visible".as_slice()) {
            continue;
        }
        for &id in &named.ops {
            let mut head = EntryHead::read(m, id, (key, key), meter)?;
            if head.func != func {
                continue;
            }
            while !head.rest.is_done() {
                meter.tick(1)?;
                let id = head.rest.child(key)?;
                if annotation(m, id, &head.site, meter)?.is_some() {
                    continue;
                }
                let mut arguments = Vec::new();
                let info = stitching(m, id, &head.site, meter, |id, meter| {
                    meter.reserve(&mut arguments, 1)?;
                    arguments.push(value(m, id, DEPTH, meter)?);
                    Ok(())
                })?;
                // A sized-only type contributes no descriptor. A void result contributes none
                // either, but is explicitly absent from the stitching information.
                if arguments.len() != info.arguments.len() + usize::from(info.result.is_some()) {
                    return Ok(None);
                }
                let result = info.result.map(|_| arguments.remove(0));
                return Ok(Some(StitchingValues { result, arguments }));
            }
        }
    }
    Ok(None)
}

const SCALARS: [&str; 12] = [
    "bool", "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "half", "bfloat",
    "float",
];

/// What the MSL type descriptor `id` says:
/// `!{!"air.<kind>_type", i32 <size>, i32 <alignment>, <attributes>, ...}`, where what follows is
///
/// - nothing for a scalar, `void` and a sampler;
/// - the element and its count (`air.vector_type`, `air.packed_vector_type`, `air.array_type`), or
///   the column and row counts (`air.matrix_type`);
/// - the pointee (`air.pointer_type`, `air.lvalue_reference_type`);
/// - the name and the list of `!{!"air.record_field", i32 <offset>, i32 <alignment>, <type>,
///   !"<name>", <attributes>}`, or `null` (`air.struct_type`);
/// - the component and the access (`air.texture_2d_array_type`, `air.depth_cube_type`).
///
/// A kind that is none of these is named and not read on ([`StitchingKind::Other`]): an
/// enumeration, a union, `array<T, N>`, a function table, a packed pixel type.
fn value(m: &Module, id: MdId, depth: u32, meter: &mut Meter) -> Result<StitchingValue, Error> {
    let key = Some(STITCHING_TYPE);
    meter.tick(1)?;
    let site = Site::module();
    let mut n = Ops::node(m, id, site.clone())?;
    let tag = n.diag(key, meter)?.to_string();
    let (size, alignment) = (n.u32(key)?, n.u32(key)?);
    // The attributes (the address space of a pointee, which Metal's answer leaves out).
    let attributes = |n: &mut Ops<'_>| match n.next(key)? {
        Tok::Null | Tok::Node(_) => Ok(()),
        _ => Err(site.err(AbiError::BadValue, key)),
    };
    attributes(&mut n)?;
    let name = (tag.strip_prefix("air.")).and_then(|t| t.strip_suffix("_type"));
    let inner = |n: &mut Ops<'_>, meter: &mut Meter| {
        let id = n.child(key)?;
        match depth.checked_sub(1) {
            Some(depth) => value(m, id, depth, meter),
            None => Ok(StitchingValue {
                size: 0,
                alignment: 0,
                kind: StitchingKind::Other(String::new()),
            }),
        }
    };
    let plain = |v: StitchingValue| match v.kind {
        StitchingKind::Plain(s) => Ok(s),
        _ => Err(site.err(AbiError::BadValue, key)),
    };
    let kind = match name {
        Some("void") => StitchingKind::Void,
        Some("sampler") => StitchingKind::Sampler,
        Some(scalar) if SCALARS.contains(&scalar) => StitchingKind::Plain(scalar.to_owned()),
        Some(vector @ ("vector" | "packed_vector")) => {
            let packed = if vector == "vector" { "" } else { "packed_" };
            let element = plain(inner(&mut n, meter)?)?;
            StitchingKind::Plain(format!("{packed}{element}{}", n.u32(key)?))
        }
        Some("matrix") => {
            let element = plain(inner(&mut n, meter)?)?;
            let columns = n.u32(key)?;
            StitchingKind::Plain(format!("{element}{columns}x{}", n.u32(key)?))
        }
        Some("array") => {
            let element = inner(&mut n, meter)?;
            meter.charge(size_of::<StitchingValue>())?;
            StitchingKind::Array(Box::new(element), n.u32(key)?)
        }
        Some("pointer" | "lvalue_reference") => {
            meter.charge(size_of::<StitchingValue>())?;
            StitchingKind::Pointer(Box::new(inner(&mut n, meter)?))
        }
        Some("struct") => {
            let name = n.diag(key, meter)?.to_string();
            let mut members = Vec::new();
            match n.next(key)? {
                Tok::Null => (),
                Tok::Node(list) => {
                    let mut list = Ops::node(m, list, site.clone())?;
                    meter.reserve_exact(&mut members, list.len())?;
                    while !list.is_done() {
                        meter.tick(1)?;
                        let mut f = Ops::node(m, list.child(key)?, site.clone())?;
                        self::tag(&mut f, "air.record_field")?;
                        let offset = f.u32(key)?;
                        f.u32(key)?;
                        let value = inner(&mut f, meter)?;
                        let name = f.diag(key, meter)?.to_string();
                        attributes(&mut f)?;
                        f.finish()?;
                        members.push(StitchingMember {
                            name,
                            offset,
                            value,
                        });
                    }
                }
                _ => return Err(site.err(AbiError::BadValue, key)),
            }
            StitchingKind::Struct(name, members)
        }
        Some(texture) if texture.starts_with("texture_") || texture.starts_with("depth_") => {
            let component = plain(inner(&mut n, meter)?)?;
            let access = match n.string(key)? {
                b"sample" => "sample",
                b"read" => "read",
                b"write" => "write",
                b"read_write" => "read_write",
                _ => return Err(site.err(AbiError::BadValue, key)),
            };
            // AIR splits what MSL writes as one word, and says of a texture buffer that it has one
            // dimension.
            let template = match texture {
                "texture_buffer_1d" => texture[.."texture_buffer".len()].to_owned(),
                _ => texture.replacen('_', "", 1),
            };
            StitchingKind::Texture(format!("{template}<{component}, {access}>"))
        }
        _ => StitchingKind::Other(tag),
    };
    if !matches!(kind, StitchingKind::Other(_)) {
        n.finish()?;
    }
    Ok(StitchingValue {
        size,
        alignment,
        kind,
    })
}
