//! Buffers whose nodes do not name their type, as Apple's OpenGL front end leaves them: the fixtures'
//! modules with the names taken out. Metal gives no answer for such a function, so its answers for the
//! modules with the names are what these are held to.

use crate::budget::Budget;
use crate::error::{Error, Feature};
use crate::library::Library;
use crate::metal::{BindingType, DataType};
use crate::pipeline::interface::{SlotInterface, Window};
use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble_text, profile,
};

use metal2vulkan_devtools::open_gl::front_end_buffers;

use super::{diff, library_answers, render};

fn text(stem: &str) -> String {
    let path = fixtures_dir().join(format!("{stem}.ll"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"))
}

const BUFFERS: &[&str] = &["air.buffer", "air.indirect_buffer"];

/// `text` with no argument of `roles` stating `key`, which has one value.
fn without(text: &str, roles: &[&str], key: &str) -> String {
    let stated = format!(", !\"{key}\", ");
    let mut taken = 0;
    let mut lines = Vec::new();
    for line in text.lines() {
        let one = (roles.iter()).any(|role| line.contains(&format!("!\"{role}\"")));
        match line.split_once(&stated) {
            Some((head, tail)) if one => {
                let end = if tail.starts_with("!\"") {
                    "\", "
                } else {
                    ", "
                };
                let (_, rest) = tail.split_once(end).expect("a key behind it");
                lines.push(format!("{head}, {rest}"));
                taken += 1;
            }
            _ => lines.push(line.to_string()),
        }
    }
    assert!(taken > 0, "none of {roles:?} states {key}");
    lines.join("\n")
}

/// `line`, what Metal answers of a buffer, with `MTLDataTypeNone` in place of each type a buffer or a
/// pointer in it is to by name alone: any but a structure (1), whose members stand for it.
fn unnamed(line: &str) -> String {
    let mut out = String::new();
    let mut left = line;
    let next = |left: &str| {
        let ends =
            ["bufferDataType=", "*<elementType="].map(|key| Some(left.find(key)? + key.len()));
        ends.into_iter().flatten().min()
    };
    while let Some(at) = next(left) {
        let (head, tail) = left.split_at(at);
        let (of, rest) = tail.split_at(tail.find(' ').expect("fields behind it"));
        out += head;
        out += if of == "1" { of } else { "0" };
        left = rest;
    }
    out + left
}

/// A buffer whose type has no name answers all else that is stated of it as Metal answers it of the
/// same buffer with one: place, access, use, size, alignment and a structure's members. Threadgroup
/// memory, of which Metal answers no type, answers the same.
#[test]
fn a_buffer_without_its_types_name_answers_all_else() {
    let answers = library_answers();
    let mut mismatches = Vec::new();
    let mut buffers = 0;
    for stem in ["buffers", "argument_buffers", "nested_members"] {
        let named = text(&format!("reflection/{stem}"));
        let bare = without(&named, BUFFERS, "air.arg_type_name");
        let library = Library::from_air(&llvm_assemble_text(&bare)).expect("library");
        for ((_, name), want) in answers.iter().filter(|((of, _), _)| of == stem) {
            let function = library.function(name).expect("function");
            let reflection = function.reflection(&Budget::standard());
            let got = render(&reflection.expect(name).expect("present"));
            let want: Vec<String> = want.iter().map(|line| unnamed(line)).collect();
            buffers += got
                .iter()
                .filter(|l| l.contains("bufferDataType=0 "))
                .count();
            mismatches.extend(diff(&format!("{stem} {name}"), &got, &want));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    assert!(buffers > 10, "{buffers} buffers without a type");
}

/// The functions of a module in the form of Apple's OpenGL front end translate to the same words
/// with no buffer's type named as with each named, and so with no texture's or attribute's type
/// named. They translate, to words of their own, with no buffer's size, alignment or address space
/// stated. Refused is the reflection of what no compiler is known to write: a buffer that names its
/// type and states no size, threadgroup memory without one, and a texture and an attribute without
/// a name, in which alone their type stands.
#[test]
fn a_function_translates_without_its_types_names_and_sizes() {
    let named = text("metadata/open_gl_language");
    let unnamed = without(&named, BUFFERS, "air.arg_type_name");
    let others = ["air.texture", "air.vertex_input"];
    let none_named = without(&unnamed, &others, "air.arg_type_name");
    let mut sizeless = unnamed.clone();
    for key in [
        "air.arg_type_size",
        "air.arg_type_align_size",
        "air.address_space",
    ] {
        sizeless = without(&sizeless, BUFFERS, key);
    }
    let named_sizeless = without(&named, BUFFERS, "air.arg_type_size");
    let texts = [&named, &unnamed, &none_named, &sizeless, &named_sizeless];
    let [named, unnamed, none_named, sizeless, named_sizeless] =
        texts.map(|text| llvm_assemble_text(text));
    let floor = profile("runtime-floor").expect("profile");
    for entry in ["gl_vertex", "gl_cutout", "gl_cutout_edge", "gl_transform"] {
        let compiled = |bc: &[u8]| {
            let compiled = compile(bc, entry, &floor).unwrap_or_else(|e| panic!("{entry}: {e}"));
            link_and_validate(&compiled, &floor).unwrap_or_else(|e| panic!("{entry}: L3: {e}"));
            compiled.module.words.clone()
        };
        let want = compiled(&named);
        assert_eq!(compiled(&unnamed), want, "{entry}, no buffer named");
        assert_eq!(compiled(&none_named), want, "{entry}, nothing named");
        compiled(&sizeless);
    }
    for (bc, entry) in [
        (&named_sizeless, "gl_vertex"),
        (&sizeless, "gl_transform"),
        (&none_named, "gl_cutout_edge"),
    ] {
        let library = Library::from_air(bc).expect("library");
        let function = library.function(entry).expect("function");
        match function.reflection(&Budget::standard()) {
            Err(Error::Unsupported(u)) => assert_eq!(u.feature, Feature::Reflection, "{entry}"),
            other => panic!("{entry}: {other:?}"),
        }
    }
}

/// A buffer whose node is the one Apple's OpenGL front end writes, which states its place, its
/// access and `air.buffer_size` 0 whatever its size is, answers place, access and use as the module
/// that states all of it does, no type, and 0 for the size and the alignment nothing states (a
/// `constant` buffer's least alignment is 4).
#[test]
fn a_buffer_of_opengl_s_front_end_answers_what_its_node_states() {
    for fixture in ["metadata/open_gl_language", "metadata/open_gl_program"] {
        let named = text(fixture);
        let bare = front_end_buffers(&named);
        let modules = [&named, &bare].map(|text| llvm_assemble_text(text));
        for (entry, alignments) in [
            ("gl_vertex", &[4][..]),
            ("gl_cutout", &[4]),
            ("gl_cutout_edge", &[4]),
            ("gl_transform", &[4, 0, 0]),
        ] {
            let what = format!("{entry} of {fixture}");
            let [named, bare] = [0, 1].map(|at| {
                let library = Library::from_air(&modules[at]).expect("library");
                let function = library.function(entry).expect("function");
                let reflection = function.reflection(&Budget::standard());
                reflection.expect(&what).expect("present")
            });
            assert_eq!(named.bindings().len(), bare.bindings().len(), "{what}");
            let mut answered = Vec::new();
            for (a, b) in named.bindings().iter().zip(bare.bindings()) {
                let place = |b: &crate::reflection::Binding| {
                    (b.binding_type(), b.access(), b.index(), b.is_used())
                };
                assert_eq!(place(a), place(b), "{what}");
                if b.binding_type() != BindingType::Buffer {
                    continue;
                }
                let buffer = b.buffer().expect("a buffer's fields");
                let pointer = buffer.buffer_pointer_type().expect("a pointer");
                assert_eq!(buffer.buffer_data_type(), DataType::None, "{what}");
                assert_eq!(buffer.buffer_data_size(), 0, "{what}");
                assert_eq!(pointer.data_size(), 0, "{what}");
                assert_eq!(pointer.alignment(), buffer.buffer_alignment(), "{what}");
                answered.push(buffer.buffer_alignment());
            }
            assert_eq!(answered, alignments, "{what}");
        }
    }
}

/// An `air.buffer_size` of 0, which Apple's OpenGL front end states of every buffer, bounds no
/// access: the interface of its module says of each buffer what the module that states the sizes
/// says, and of one read at a place the run chooses that the module may touch all of it.
#[test]
fn a_buffer_of_opengl_s_front_end_is_reached_whole() {
    let floor = profile("runtime-floor").expect("profile");
    let named = text("metadata/open_gl_language");
    let bare = front_end_buffers(&named);
    let modules = [&named, &bare].map(|text| llvm_assemble_text(text));
    for (entry, whole) in [("gl_vertex", 0), ("gl_cutout", 0), ("gl_transform", 2)] {
        let [named, bare] = [0, 1].map(|at| {
            let compiled = compile(&modules[at], entry, &floor);
            let compiled = compiled.unwrap_or_else(|e| panic!("{entry}: {e}"));
            let reached = compiled.interface.slots.iter().filter_map(|(slot, of)| {
                let SlotInterface::Buffer(buffer) = of else {
                    return None;
                };
                Some((*slot, buffer.access, buffer.window))
            });
            reached.collect::<Vec<_>>()
        });
        assert_eq!(bare, named, "{entry}");
        let all = bare.iter().filter(|(_, _, of)| *of == Window::Whole);
        assert_eq!(all.count(), whole, "{entry}");
    }
}
