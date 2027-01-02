//! `!air.intersection`: the `[[intersection(...)]]` functions a module defines, which an
//! intersection function table holds.
//!
//! Each list entry is `!{ptr @fn, !outputs, !inputs, !"<primitive>", <tag>*}`:
//!
//! - `!outputs` holds one node per returned value, `!{!"<role>", <attr>*}`, whose role is
//!   `air.accept_intersection`, `air.continue_search` or `air.distance`;
//! - `!inputs` holds one node per LLVM parameter, `!{i32 <param>, !"<role>", <attr>*}`, whose role
//!   is a value of the candidate, its ray or its instances ([`VALUES`]), or a resource, the ray's
//!   payload or an argument a function constant gates ([`PLACES`]);
//! - the attributes are `air.arg_type_name`, `air.arg_name` and (inputs only) `air.arg_unused`,
//!   each at most once; what a [`PLACES`] node states after its role is not read;
//! - the primitive is `air.triangle`, `air.bounding_box` or `air.curve`, and each tag ([`TAGS`]) is
//!   the string of one of the attribute's words, at most once: `air.multi_level_instancing` is
//!   followed by its `i32` levels. An `!{!"air.user_annotation", !"<text>"}` node may stand there
//!   too.
//!
//! Anything else is an [`AbiError`]. Nothing lowers an intersection function, and any use of one is
//! refused, so only the function, its name, its annotation and the first [`PLACES`] role it takes,
//! which that refusal names, are kept.

use super::core_image::{attrs, INPUT, RESULT_NAMES};
use super::keys::Key;
use super::md::{saw_str, EntryHead, Ops, Tok};
use super::IntersectionFunction;
use crate::budget::Meter;
use crate::error::{AbiError, Error};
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
    b"air.opaque_primitive",
    b"air.curve_parameter",
    b"air.distance",
    b"air.primitive_id",
    b"air.geometry_id",
    b"air.instance_id",
    b"air.instance_id_count",
    b"air.user_instance_id",
    b"air.user_instance_id_count",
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
    b"air.motion_end_time",
    b"air.key_frame_count",
    b"air.geometry_intersection_function_table_offset",
    b"air.instance_intersection_function_table_offset",
    b"air.primitive_data",
    b"air.function_id",
];

/// The roles of an input that is a place in memory, and last the gate that precedes a gated
/// argument's role. A refusal of a function with several names the first here, whatever the order
/// of its parameters.
const PLACES: &[&str] = &[
    "air.payload",
    "air.buffer",
    "air.indirect_buffer",
    "air.user_data_buffer",
    "air.visible_function_table",
    GATE,
];

/// What stands before the role of an argument a function constant gates, with its predicate's node.
const GATE: &str = "air.function_constant";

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
    let (mut params, mut unread) = (Vec::new(), None);
    meter.reserve_exact(&mut params, head.inputs.len())?;
    let place = |role: &[u8]| PLACES.iter().position(|p| p.as_bytes() == role);
    for &op in head.inputs {
        let (param, mut i) = head.input(m, op, key, meter)?;
        let mut role = i.string(key)?;
        let mut first = place(role);
        if role == GATE.as_bytes() {
            i.child(key)?;
            role = i.string(key)?;
            first = place(role).or(first);
        }
        if VALUES.contains(&role) {
            attrs(&mut i, &[INPUT], meter)?;
        } else if place(role).is_none() {
            return Err(i.site.unknown(key, saw_str(role)));
        }
        unread = first.into_iter().chain(unread).min();
        params.push(param);
    }
    super::check::intersection_function(m, &head, &params, meter)?;
    Ok(IntersectionFunction {
        func: head.func,
        unread: unread.and_then(|at: usize| PLACES.get(at).copied()),
        user_annotation,
        name: head.name,
    })
}
