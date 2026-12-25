//! `!air.intersection`: the `[[intersection(...)]]` functions a module defines, which an
//! intersection function table holds.
//!
//! Each list entry is `!{ptr @fn, !outputs, !inputs, !"<primitive>", <tag>*}`:
//!
//! - `!outputs` holds one node per returned value, `!{!"<role>", <attr>*}`, whose role is
//!   `air.accept_intersection`, `air.continue_search` or `air.distance`;
//! - `!inputs` holds one node per LLVM parameter, `!{i32 <param>, !"<role>", <attr>*}`, whose role
//!   is a value of the candidate, its ray or its instances ([`VALUES`]);
//! - the attributes are `air.arg_type_name`, `air.arg_name` and (inputs only) `air.arg_unused`,
//!   each at most once;
//! - the primitive is `air.triangle`, `air.bounding_box` or `air.curve`, and each tag ([`TAGS`]) is
//!   the string of one of the attribute's words, at most once: `air.multi_level_instancing` is
//!   followed by its `i32` levels. An `!{!"air.user_annotation", !"<text>"}` node may stand there
//!   too.
//!
//! Anything else is an [`AbiError`], except an input of a role Apple's compiler writes and nothing
//! here reads yet ([`UNREAD`]: a resource, the ray's payload, an argument a function constant
//! gates): `Unsupported`, as any use of an intersection function is. Nothing lowers one, so only
//! the function, its name and its annotation are kept.

use super::core_image::{attrs, NAMES, RESULT_NAMES};
use super::keys::Key;
use super::md::{saw_str, EntryHead, Ops, Tok};
use super::IntersectionFunction;
use crate::budget::Meter;
use crate::error::{AbiError, Error, Feature, Unsupported};
use crate::ir::{MdId, Module};

/// The named list, for error locations.
pub(super) const LIST: &str = "air.intersection";

const PRIMITIVES: &[&[u8]] = &[b"air.triangle", b"air.bounding_box", b"air.curve"];

const MULTI_LEVEL: &[u8] = b"air.multi_level_instancing";

const TAGS: &[&[u8]] = &[
    b"air.instancing",
    MULTI_LEVEL,
    b"air.triangle_data",
    b"air.curve_data",
    b"air.world_space_data",
    b"air.primitive_motion",
    b"air.instance_motion",
    b"air.extended_limits",
    b"air.intersection_function_buffer",
    b"air.user_data",
];

const OUTPUTS: &[&[u8]] = &[
    b"air.accept_intersection",
    b"air.continue_search",
    b"air.distance",
];

/// The roles of an input that is a value.
const VALUES: &[&[u8]] = &[
    b"air.barycentric_coord",
    b"air.front_facing",
    b"air.curve_parameter",
    b"air.distance",
    b"air.primitive_id",
    b"air.geometry_id",
    b"air.instance_id",
    b"air.instance_id_count",
    b"air.user_instance_id",
    b"air.origin",
    b"air.direction",
    b"air.min_distance",
    b"air.max_distance",
    b"air.world_space_origin",
    b"air.world_space_direction",
    b"air.object_to_world_transform",
    b"air.world_to_object_transform",
    b"air.time",
    b"air.motion_start_time",
    b"air.key_frame_count",
    b"air.geometry_intersection_function_table_offset",
    b"air.instance_intersection_function_table_offset",
    b"air.primitive_data",
];

/// What an input node states that is not read yet.
const UNREAD: &[&[u8]] = &[
    b"air.buffer",
    b"air.indirect_buffer",
    b"air.visible_function_table",
    b"air.user_data_buffer",
    b"air.payload",
    b"air.function_constant",
];

/// Decode one `!air.intersection` entry, and check it against its function's IR signature.
pub(super) fn function(
    m: &Module,
    id: MdId,
    meter: &mut Meter,
) -> Result<IntersectionFunction, Error> {
    let key = Some(LIST);
    let mut head = EntryHead::read(m, id, (key, key), meter)?;
    let bad = head.site.err(AbiError::BadValue, key);
    let tags = &mut head.rest;
    let primitive = tags.string(key)?;
    if !PRIMITIVES.contains(&primitive) {
        return Err(tags.site.unknown(key, saw_str(primitive)));
    }
    let (mut stated, mut user_annotation) = ([false; TAGS.len()], None);
    while !tags.is_done() {
        meter.tick(1)?;
        let seen = match tags.next(key)? {
            Tok::Str(tag) => {
                let at = TAGS.iter().position(|&t| t == tag);
                let at = at.ok_or_else(|| tags.site.unknown(key, saw_str(tag)))?;
                if tag == MULTI_LEVEL {
                    tags.u32(key)?;
                }
                stated.get_mut(at)
            }
            Tok::Node(id) => {
                let Some(text) = super::visible::annotation(m, id, &tags.site, meter)? else {
                    let mut n = Ops::node(m, id, tags.site.clone())?;
                    let tag = n.string(key)?;
                    return Err(n.site.unknown(key, saw_str(tag)));
                };
                if user_annotation.replace(text).is_some() {
                    return Err(bad);
                }
                continue;
            }
            _ => None,
        };
        match seen {
            Some(seen) if !*seen => *seen = true,
            _ => return Err(bad),
        }
    }

    for &op in head.outputs {
        meter.tick(1)?;
        let op = op.ok_or_else(|| bad.clone())?;
        let mut o = Ops::node(m, op, head.site.clone())?;
        let role = o.string(key)?;
        if !OUTPUTS.contains(&role) {
            return Err(o.site.unknown(key, saw_str(role)));
        }
        attrs(&mut o, &[RESULT_NAMES, &[Key::ArgName]], meter)?;
    }
    let mut params = Vec::new();
    meter.reserve_exact(&mut params, head.inputs.len())?;
    for &op in head.inputs {
        let (param, mut i) = head.input(m, op, key, meter)?;
        let role = i.string(key)?;
        if UNREAD.contains(&role) {
            return Err(Unsupported::not_implemented(Feature::Stage(6))
                .at(i.site.at(key))
                .naming(saw_str(role))
                .into());
        }
        if !VALUES.contains(&role) {
            return Err(i.site.unknown(key, saw_str(role)));
        }
        attrs(&mut i, &[NAMES, &[Key::ArgUnused]], meter)?;
        params.push(param);
    }
    super::check::intersection_function(m, &head, &params, meter)?;
    Ok(IntersectionFunction {
        func: head.func,
        user_annotation,
        name: head.name,
    })
}
