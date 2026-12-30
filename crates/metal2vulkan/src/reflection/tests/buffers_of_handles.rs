//! Buffers whose elements AIR gives no more of than a name: handles, a rate map's data and a
//! structure the program only declares (the fixture `buffers_of_handles`), each as Metal answers it
//! by the record of the conformance case `reflection-buffers-of-handles`.

use crate::budget::Budget;
use crate::library::Library;
use crate::metal::DataType;
use crate::pipeline::testing::{fixtures_dir, llvm_assemble};

/// Each such buffer of a kernel: its name, type, size and alignment.
type Answers = &'static [(&'static str, DataType, u64, u64)];

const HANDLES: [(&str, Answers); 4] = [
    (
        "bh_images",
        &[
            ("images", DataType::None, 8, 8),
            ("depths", DataType::None, 8, 8),
            ("drawn", DataType::None, 8, 8),
            ("words", DataType::None, 8, 8),
        ],
    ),
    (
        "bh_objects",
        &[
            ("how", DataType::None, 8, 8),
            ("tables", DataType::VisibleFunctionTable, 0, 4),
            ("lists", DataType::None, 8, 8),
            ("scenes", DataType::None, 8, 8),
        ],
    ),
    (
        "bh_rate_map",
        &[
            ("rates", DataType::None, 0, 4),
            ("more", DataType::None, 0, 4),
        ],
    ),
    (
        "bh_unseen",
        &[
            ("held", DataType::None, 0, 4),
            ("more", DataType::None, 0, 0),
        ],
    ),
];

#[test]
fn a_buffer_of_handles_answers_what_its_name_and_its_size_say() {
    let path = fixtures_dir().join("reflection/buffers_of_handles.ll");
    let library = Library::from_air(&llvm_assemble(&path)).expect("library");
    for (kernel, want) in HANDLES {
        let function = library.function(kernel).expect("function");
        let reflection = function
            .reflection(&Budget::standard())
            .expect("reflection");
        let reflection = reflection.expect("present");
        let bindings = reflection.bindings().iter();
        let named = bindings.filter(|of| want.iter().any(|(name, ..)| of.name() == *name));
        let got: Vec<_> = named
            .map(|of| {
                let buffer = of.buffer().expect("a buffer's fields");
                assert!(buffer.buffer_struct_type().is_none(), "{}", of.name());
                (
                    of.name(),
                    buffer.buffer_data_type(),
                    buffer.buffer_data_size(),
                    buffer.buffer_alignment(),
                )
            })
            .collect();
        assert_eq!(got, want, "{kernel}");
    }
}
