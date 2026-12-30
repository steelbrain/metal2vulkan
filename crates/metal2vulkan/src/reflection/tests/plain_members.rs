//! Structures that hold pointers and resources, taken as an array of no length by reference (the
//! fixture `arrays_of_holders`): each member as Metal answers it, by the record of the conformance
//! case `reflection-arrays-of-holders`, and the refusal of what was not recorded.

use std::collections::BTreeSet;

use crate::budget::Budget;
use crate::error::{Error, Feature};
use crate::library::Library;
use crate::metal::DataType;
use crate::pipeline::testing::{fixtures_dir, llvm_assemble_text};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use crate::reflection::types::{data_type, plain_member_type};
use crate::reflection::{Binding, StructType};

fn text() -> String {
    let path = fixtures_dir().join("reflection/arrays_of_holders.ll");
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

/// A member's name, place and type, by the kernels that take a structure of them.
const RECORDED: &[(&[&str], &[(&str, u64, DataType)])] = &[
    (
        &["ah_open", "ah_open_device"],
        &[
            ("pairs", 0, DataType::None),
            ("words", 8, DataType::UInt),
            ("lanes", 16, DataType::Float4),
            ("at", 24, DataType::UInt),
        ],
    ),
    (
        &["ah_rows"],
        &[
            ("open", 0, DataType::None),
            ("four", 8, DataType::None),
            ("count", 16, DataType::UInt),
        ],
    ),
    (
        &["ah_shown"],
        &[
            ("image", 0, DataType::None),
            ("how", 8, DataType::None),
            ("at", 16, DataType::UInt),
        ],
    ),
    (
        &["ah_alike"],
        &[
            ("longs", 0, DataType::ULong),
            ("long_own", 8, DataType::ULong),
            ("pairs", 16, DataType::Float2),
            ("pair_own", 24, DataType::Float2),
            ("turns", 32, DataType::Float4x4),
            ("any", 40, DataType::None),
            ("count", 48, DataType::None),
            ("two", 56, DataType::Array),
            ("own", 72, DataType::Struct),
        ],
    ),
    (
        &["ah_objects"],
        &[
            ("depth", 0, DataType::None),
            ("texels", 8, DataType::None),
            ("many", 16, DataType::None),
            ("hows", 40, DataType::None),
            ("table", 56, DataType::VisibleFunctionTable),
            ("commands", 64, DataType::None),
        ],
    ),
    (
        &["ah_rowed"],
        &[("rows", 0, DataType::None), ("own", 8, DataType::UInt)],
    ),
];

#[test]
fn a_pointer_in_plain_data_answers_the_type_it_leads_to() {
    let library = library(&text());
    for (kernels, want) in RECORDED {
        for kernel in *kernels {
            let of_library = held(&library, kernel).unwrap_or_else(|e| panic!("{kernel}: {e:?}"));
            let function = FunctionDescriptor::new(library.function(kernel).expect("function"));
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
            let pipeline = descriptor.reflection(&Budget::standard()).expect(kernel);
            for binding in [&of_library, &pipeline.bindings()[0]] {
                let buffer = binding.buffer().expect("a buffer");
                let ty = buffer.buffer_struct_type().expect("a structure");
                let got = members(&ty);
                let two = Some((DataType::UInt, 2));
                let want: Vec<_> = (want.iter())
                    .map(|&(name, at, ty)| {
                        let array = if ty == DataType::Array { two } else { None };
                        (name.to_owned(), at, ty, array)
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
    // The structures of a program, whatever their names.
    for name in [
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

/// A name Metal has a data type for whose answer was not recorded is refused, and names itself.
#[test]
fn a_member_whose_answer_was_not_recorded_is_refused() {
    let text = text();
    let named = "!\"command_buffer\", !\"commands\"";
    assert!(text.contains(named));
    for ty in [
        "acceleration_structure<instancing>",
        "intersection_function_table<triangle_data>",
        "compute_pipeline_state",
        "render_pipeline_state",
        "depth_stencil_state",
        "tensor<device half, dextents<int, 2>>",
        "array<visible_function_table, 2>",
        "array<command_buffer, 2>",
        "array<uint, 2>",
    ] {
        let other = text.replace(named, &format!("!\"{ty}\", !\"commands\""));
        let refused = held(&library(&other), "ah_objects").expect_err(ty);
        let Error::Unsupported(refused) = refused else {
            panic!("{ty}: {refused:?}");
        };
        assert_eq!(refused.feature, Feature::Reflection, "{ty}");
    }
    let one = "i32 0, !\"Pair\", !\"pairs\", i32 8";
    assert!(text.contains(one));
    let two = text.replace(one, "i32 1, !\"Pair\", !\"pairs\", i32 8");
    held(&library(&two), "ah_open").expect_err("a C array of pointers to structures");
}
