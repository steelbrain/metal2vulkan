//! Structures that hold pointers and resources, taken as an array of no length by reference (the
//! fixtures `arrays_of_holders` and `holders_of_objects`): each member as Metal answers it, by the
//! records of the conformance cases `reflection-arrays-of-holders` and
//! `reflection-holders-of-objects`, and the refusal of what was not recorded.

use std::collections::BTreeSet;

use crate::budget::Budget;
use crate::error::{Error, Feature};
use crate::library::Library;
use crate::metal::DataType;
use crate::pipeline::testing::{fixtures_dir, llvm_assemble_text};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use crate::reflection::types::{data_type, plain_member_type};
use crate::reflection::{Binding, StructType};

/// The text of the fixture that has `kernel`.
fn text(kernel: &str) -> String {
    let stem = match kernel.starts_with("ah_") {
        true => "arrays_of_holders",
        false => "holders_of_objects",
    };
    let path = fixtures_dir().join(format!("reflection/{stem}.ll"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"))
}

fn library(text: &str) -> Library {
    Library::from_air(&llvm_assemble_text(text)).expect("library")
}

/// Buffer 0 of `kernel`, as its library reflects it.
fn held(library: &Library, kernel: &str) -> Result<Binding, Error> {
    let function = library.function(kernel).expect("function");
    let reflection = function.reflection(&Budget::standard())?.expect("present");
    Ok(reflection.bindings()[0].clone())
}

/// Each member of `ty`: its name, place and type, that of an array's elements beside their number,
/// where it is one.
fn members(ty: &StructType<'_>) -> Vec<(String, u64, DataType, Option<(DataType, u32)>)> {
    ty.members()
        .map(|member| {
            assert_eq!(member.argument_index(), 0, "{}", member.name());
            assert!(member.pointer_type().is_none(), "{}", member.name());
            assert!(
                member.texture_reference_type().is_none(),
                "{}",
                member.name()
            );
            let array = member.array_type();
            (
                member.name().to_owned(),
                member.offset(),
                member.data_type(),
                array.map(|array| (array.element_type(), array.array_length())),
            )
        })
        .collect()
}

/// A member's name, place and type and, for a C array, whose type is its element's here, its length
/// (else 0), by the kernels that take a structure of them.
const RECORDED: &[(&[&str], &[(&str, u64, DataType, u32)])] = &[
    (
        &["ah_open", "ah_open_device"],
        &[
            ("pairs", 0, DataType::None, 0),
            ("words", 8, DataType::UInt, 0),
            ("lanes", 16, DataType::Float4, 0),
            ("at", 24, DataType::UInt, 0),
        ],
    ),
    (
        &["ah_rows"],
        &[
            ("open", 0, DataType::None, 0),
            ("four", 8, DataType::None, 0),
            ("count", 16, DataType::UInt, 0),
        ],
    ),
    (
        &["ah_shown"],
        &[
            ("image", 0, DataType::None, 0),
            ("how", 8, DataType::None, 0),
            ("at", 16, DataType::UInt, 0),
        ],
    ),
    (
        &["ah_alike"],
        &[
            ("longs", 0, DataType::ULong, 0),
            ("long_own", 8, DataType::ULong, 0),
            ("pairs", 16, DataType::Float2, 0),
            ("pair_own", 24, DataType::Float2, 0),
            ("turns", 32, DataType::Float4x4, 0),
            ("any", 40, DataType::None, 0),
            ("count", 48, DataType::None, 0),
            ("two", 56, DataType::UInt, 2),
            ("own", 72, DataType::Struct, 0),
        ],
    ),
    (
        &["ah_objects"],
        &[
            ("depth", 0, DataType::None, 0),
            ("texels", 8, DataType::None, 0),
            ("many", 16, DataType::None, 0),
            ("hows", 40, DataType::None, 0),
            ("table", 56, DataType::VisibleFunctionTable, 0),
            ("commands", 64, DataType::None, 0),
        ],
    ),
    (
        &["ah_rowed"],
        &[
            ("rows", 0, DataType::None, 0),
            ("own", 8, DataType::UInt, 0),
        ],
    ),
    (
        &["ho_traced"],
        &[
            ("scene", 0, DataType::None, 0),
            ("shape", 8, DataType::None, 0),
            ("moving", 16, DataType::None, 0),
            ("hits", 24, DataType::IntersectionFunctionTable, 0),
            ("at", 32, DataType::UInt, 0),
        ],
    ),
    (
        &["ho_states"],
        &[
            ("counted", 0, DataType::None, 0),
            ("drawn", 8, DataType::None, 0),
            ("tested", 16, DataType::None, 0),
            ("at", 24, DataType::UInt, 0),
        ],
    ),
    (
        &["ho_rows"],
        &[
            ("pairs", 0, DataType::None, 2),
            ("images", 16, DataType::None, 2),
            ("hows", 32, DataType::None, 2),
            ("scenes", 48, DataType::None, 0),
            ("tables", 64, DataType::None, 0),
            ("commands", 80, DataType::None, 0),
            ("at", 96, DataType::UInt, 0),
        ],
    ),
    (
        &["ho_plain"],
        &[
            ("numbers", 0, DataType::Struct, 0),
            ("pairs", 12, DataType::Struct, 0),
            ("own", 28, DataType::Struct, 2),
            ("kind", 44, DataType::UShort, 0),
            ("at", 48, DataType::UInt, 0),
        ],
    ),
    (
        &["ho_packed"],
        &[
            ("points", 0, DataType::Float3, 0),
            ("texels", 8, DataType::RGBA8Unorm, 0),
            ("flags", 16, DataType::Bool, 0),
            ("kinds", 24, DataType::UShort, 0),
            ("triples", 32, DataType::None, 0),
            ("count", 40, DataType::None, 0),
            ("counts", 48, DataType::None, 2),
            ("at", 64, DataType::UInt, 0),
        ],
    ),
];

#[test]
fn a_pointer_in_plain_data_answers_the_type_it_leads_to() {
    for (kernels, want) in RECORDED {
        for kernel in *kernels {
            let library = library(&text(kernel));
            let of_library = held(&library, kernel).unwrap_or_else(|e| panic!("{kernel}: {e:?}"));
            let function = FunctionDescriptor::new(library.function(kernel).expect("function"));
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
            let pipeline = descriptor.reflection(&Budget::standard()).expect(kernel);
            for binding in [&of_library, &pipeline.bindings()[0]] {
                let buffer = binding.buffer().expect("a buffer");
                let ty = buffer.buffer_struct_type().expect("a structure");
                let got = members(&ty);
                let want: Vec<_> = (want.iter())
                    .map(|&(name, at, ty, length)| match length {
                        0 => (name.to_owned(), at, ty, None),
                        _ => (name.to_owned(), at, DataType::Array, Some((ty, length))),
                    })
                    .collect();
                assert_eq!(got, want, "{kernel}");
            }
        }
    }
}

/// Every value of `MTLDataType` is a number the type grammar names, or one of the kinds and handles
/// below, which no name of a plain member stands for but those [`plain_member_type`] tells apart: a
/// name it does not know is no data type's, and a value the SDK adds fails here first.
#[test]
fn a_name_the_grammar_lacks_is_no_data_types() {
    let scalars = [
        "float", "half", "double", "bfloat", "int", "uint", "short", "ushort", "char", "uchar",
        "long", "ulong", "bool",
    ];
    let mut named = BTreeSet::new();
    for scalar in scalars {
        let mut shapes: Vec<String> = ["", "2", "3", "4", "8", "16"].map(String::from).into();
        shapes.extend((2..=4).flat_map(|c| (2..=4).map(move |r| format!("{c}x{r}"))));
        for shape in shapes {
            for name in [
                format!("{scalar}{shape}"),
                format!("packed_{scalar}{shape}"),
            ] {
                let Some(ty) = data_type(&name) else { continue };
                assert_eq!(plain_member_type(&name), Some(ty), "{name}");
                named.insert(ty.as_raw());
            }
        }
    }
    for pixel in [
        "r8unorm<half>",
        "r8snorm<half>",
        "r16unorm<float>",
        "r16snorm<float>",
        "rg8unorm<half2>",
        "rg8snorm<half2>",
        "rg16unorm<float2>",
        "rg16snorm<float2>",
        "rgba8unorm<half4>",
        "srgba8unorm<half4>",
        "rgba8snorm<half4>",
        "rgba16unorm<float4>",
        "rgba16snorm<float4>",
        "rgb10a2<half4>",
        "rg11b10f<half3>",
        "rgb9e5<half3>",
    ] {
        let ty = data_type(pixel).expect(pixel);
        assert_eq!(plain_member_type(pixel), Some(ty), "{pixel}");
        named.insert(ty.as_raw());
    }
    let kinds = [
        DataType::None,
        DataType::Struct,
        DataType::Array,
        DataType::Texture,
        DataType::Sampler,
        DataType::Pointer,
        DataType::RenderPipeline,
        DataType::ComputePipeline,
        DataType::IndirectCommandBuffer,
        DataType::VisibleFunctionTable,
        DataType::IntersectionFunctionTable,
        DataType::PrimitiveAccelerationStructure,
        DataType::InstanceAccelerationStructure,
        DataType::DepthStencilState,
        DataType::Tensor,
    ];
    named.extend(kinds.map(DataType::as_raw));
    let all: BTreeSet<_> = (0..1024)
        .filter_map(|raw| DataType::try_from(raw).ok())
        .map(DataType::as_raw)
        .collect();
    assert_eq!(named, all);
    // The structures of a program, whatever their names, and the handles that have no answer.
    for name in [
        "acceleration_structure<instancing>",
        "compute_pipeline_state",
        "array<visible_function_table, 2>",
        "Pair",
        "metal::_atomic",
        "metal::array",
        "floats",
        "halfway",
        "void",
    ] {
        assert_eq!(plain_member_type(name), Some(DataType::None), "{name}");
    }
}

/// A tensor's answer was not recorded: it is refused.
#[test]
fn a_tensor_in_plain_data_is_refused() {
    let text = text("ah_objects");
    let named = "!\"command_buffer\", !\"commands\"";
    assert!(text.contains(named));
    let other = "!\"tensor<device half, dextents<int, 2>>\", !\"commands\"";
    let refused = held(&library(&text.replace(named, other)), "ah_objects").expect_err("a tensor");
    let Error::Unsupported(refused) = refused else {
        panic!("{refused:?}");
    };
    assert_eq!(refused.feature, Feature::Reflection);
}
