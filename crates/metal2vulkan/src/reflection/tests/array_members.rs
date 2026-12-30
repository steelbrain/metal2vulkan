//! The members of an argument buffer that refer to arrays (the fixture `references_to_arrays`), each
//! as Metal answers it by the record of the conformance case `reflection-references-to-arrays`.

use crate::budget::Budget;
use crate::library::Library;
use crate::metal::DataType;
use crate::pipeline::testing::{fixtures_dir, llvm_assemble};

/// A reference to an array of a known length answers the whole array's size, one of no length and a
/// pointer to an array one element's; and an array of numbers is no argument buffer, though AIR
/// writes one of no length as it writes an argument buffer.
#[test]
fn a_member_that_refers_to_an_array_answers_its_size() {
    let path = fixtures_dir().join("forms/references_to_arrays.ll");
    let library = Library::from_air(&llvm_assemble(&path)).expect("library");
    let function = library.function("reads_members").expect("function");
    let reflection = function
        .reflection(&Budget::standard())
        .expect("reflection");
    let reflection = reflection.expect("present");
    let buffer = reflection.bindings()[0].buffer().expect("a buffer");
    let ty = buffer.buffer_struct_type().expect("a structure");
    let got: Vec<_> = ty
        .members()
        .map(|member| {
            let pointer = member.pointer_type().expect("a pointer");
            let (of, size) = (pointer.element_type(), pointer.data_size());
            let nested = pointer.element_is_argument_buffer();
            (member.name().to_owned(), of, size, nested)
        })
        .collect();
    let want = [
        ("open", DataType::Struct, 8, true),
        ("four", DataType::Struct, 32, false),
        ("rows", DataType::Struct, 8, false),
        ("sums", DataType::UInt, 4, false),
    ];
    assert_eq!(
        got,
        want.map(|(name, of, size, nested)| (name.to_owned(), of, size, nested))
    );
}
