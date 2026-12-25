//! Structs that point to their own type, or to one that points back (the fixture
//! `self_pointing_structs`): what Metal's reflection and argument encoders answer for them on an M3
//! Max, as the conformance suite's `self_pointing_types` probe printed it.

use std::time::{Duration, Instant};

use crate::bind::ArgumentBufferLayout;
use crate::budget::Budget;
use crate::library::{FunctionConstantValues, Library};
use crate::pipeline::testing::{fixtures_dir, llvm_assemble};
use crate::reflection::{Binding, StructType};

fn library() -> Library {
    let path = fixtures_dir().join("engine/self_pointing_structs.ll");
    Library::from_air(&llvm_assemble(&path)).expect("library")
}

/// A walk that never ends fails.
fn five_seconds() -> Budget {
    Budget::with_deadline(Instant::now().checked_add(Duration::from_secs(5)))
}

/// Buffer `index` of `kernel`, as its library reflects it.
fn binding(library: &Library, kernel: &str, index: usize) -> Binding {
    let function = library.function(kernel).expect("function");
    let reflection = function.reflection(&five_seconds()).expect("reflection");
    reflection.expect("present").bindings()[index].clone()
}

/// Each pointer to a struct below `ty`, `depth` structs down: its path, and whether it leads to an
/// argument buffer.
fn pointers(ty: &StructType<'_>, path: &str, depth: u32, out: &mut Vec<(String, bool)>) {
    for member in ty.members() {
        let path = format!("{path}.{}", member.name());
        if let Some(held) = member.struct_type() {
            pointers(&held, &path, depth, out);
        }
        let pointer = member
            .pointer_type()
            .or_else(|| member.array_type()?.element_pointer_type());
        let Some(pointer) = pointer else { continue };
        let Some(pointee) = pointer.element_struct_type() else {
            continue;
        };
        out.push((path.clone(), pointer.element_is_argument_buffer()));
        if depth > 0 {
            pointers(&pointee, &path, depth - 1, out);
        }
    }
}

/// Metal answers a pointer's struct at every depth, and says of one that leads back to a struct it
/// was reached through that it is no argument buffer: the same struct is one along another path.
#[test]
fn a_struct_that_points_back_is_reflected_at_every_depth() {
    let library = library();
    let of = |kernel: &str, index: usize, depth: u32| {
        let binding = binding(&library, kernel, index);
        let buffer = binding.buffer().expect("a buffer");
        let pointer = buffer.buffer_pointer_type().expect("a pointer");
        assert!(pointer.element_is_argument_buffer(), "{kernel}");
        let mut out = Vec::new();
        let ty = buffer.buffer_struct_type().expect("a struct");
        pointers(&ty, "", depth, &mut out);
        out
    };
    let want = |rows: &[(&str, bool)]| -> Vec<(String, bool)> {
        rows.iter().map(|&(p, b)| (p.to_owned(), b)).collect()
    };
    assert_eq!(
        of("sps_list", 1, 2),
        want(&[
            (".next", false),
            (".next.next", false),
            (".next.next.next", false)
        ])
    );
    assert_eq!(
        of("sps_branch", 1, 1),
        want(&[(".sides", false), (".sides.sides", false)])
    );
    assert_eq!(
        of("sps_holder", 1, 1),
        want(&[(".held.back", false), (".held.back.held.back", false)])
    );
    // Each of a pair from its own side.
    let pair = |first: &str, second: &str| {
        let mut path = String::new();
        let mut rows = Vec::new();
        for (name, argument_buffer) in [(first, true), (second, false), (first, true)] {
            path = format!("{path}.{name}");
            rows.push((path.clone(), argument_buffer));
        }
        rows
    };
    assert_eq!(of("sps_both", 1, 2), pair("odd", "even"));
    assert_eq!(of("sps_both", 2, 2), pair("even", "odd"));
    assert_eq!(
        of("sps_web", 1, 2),
        want(&[
            (".even", true),
            (".even.odd", true),
            (".even.odd.even", false),
            (".odd", true),
            (".odd.even", true),
            (".odd.even.odd", false),
            (".web", false),
            (".web.even", true),
            (".web.even.odd", true),
            (".web.odd", true),
            (".web.odd.even", true),
            (".web.web", false),
            (".web.web.even", true),
            (".web.web.odd", true),
            (".web.web.web", false),
        ])
    );

    // As deep as it is asked for.
    let binding = binding(&library, "sps_list", 1);
    let mut link = binding.buffer().and_then(|b| b.buffer_struct_type());
    for _ in 0..100_000 {
        let next = link.as_ref().and_then(|link| link.member_by_name("next"));
        link = next
            .and_then(|next| next.pointer_type())
            .and_then(|pointer| pointer.element_struct_type());
        assert_eq!(link.as_ref().map(|link| link.members().len()), Some(2));
    }
}

/// A serialized binding holds each struct once and names it from the pointers that lead to it.
#[cfg(feature = "serde")]
#[test]
fn a_struct_that_points_back_is_serialized_once() {
    let binding = binding(&library(), "sps_web", 1);
    let text = serde_json::to_string(&binding).expect("json");
    let read: Binding = serde_json::from_str(&text).expect("a binding");
    assert_eq!(read, binding);
    // The web's own value and each of the pair's.
    assert_eq!(text.matches("\"value\"").count(), 3, "{text}");
}

/// Metal makes an encoder of such a struct, with a nested one for each pointer to an argument
/// buffer, and none for a pointer that leads back.
#[test]
fn an_encoder_of_a_struct_that_points_back_ends_there() {
    let library = library();
    let layout = |kernel: &str, index: u32| {
        let constants = FunctionConstantValues::defaults();
        let function = library.function(kernel).expect("function");
        function
            .argument_buffer_layout(index, &constants, &five_seconds())
            .expect("a layout")
    };
    /// The nested layouts, by argument index: `[0[]]` is one at index 0 that nests none.
    fn nested(layout: &ArgumentBufferLayout) -> String {
        let inner = layout.members.iter().filter_map(|member| {
            let nested = member.layout.as_ref()?;
            Some(format!("{}{}", member.id, nested_of(nested)))
        });
        format!("[{}]", inner.collect::<Vec<_>>().join(" "))
    }
    fn nested_of(layout: &ArgumentBufferLayout) -> String {
        assert_eq!((layout.encoded_length, layout.alignment), (16, 8));
        nested(layout)
    }
    let list = layout("sps_list", 1);
    assert_eq!((list.encoded_length, list.alignment), (16, 8));
    assert_eq!(nested(&list), "[]");
    let web = layout("sps_web", 1);
    assert_eq!((web.encoded_length, web.alignment), (32, 8));
    assert_eq!(nested(&web), "[0[0[]] 1[0[]]]");
    assert_eq!(nested(&layout("sps_both", 1)), "[0[]]");
    assert_eq!(nested(&layout("sps_both", 2)), "[0[]]");
}
