//! What Metal looks at of a vertex or stage input descriptor: nothing where it sets no attribute,
//! whatever its layouts state, and its layouts' agreement where it sets one, whatever the function
//! reads. Each row of the tables is one Metal pipeline creation, made with and without API
//! validation under macOS 26.7.1 on a Mac's AMD GPU, which is no Apple GPU. The same Mac's Intel
//! GPU answers alike under API validation, and without it makes most of the ordinary vertex
//! functions' rows that are [`Answer::Stops`] here. The functions are the reflection fixtures', of
//! the measured ones' shapes.

use super::{binding, fixture, lavapipe};
use crate::budget::Budget;
use crate::error::{DescriptorError, Error};
use crate::library::{FunctionConstantValue, Library};
use crate::metal::{
    AttributeFormat, DataType, PixelFormat, StepFunction, VertexFormat, VertexStepFunction,
};
use crate::pipeline::testing::{fixtures_dir, llvm_assemble};
use crate::pipeline::{
    ColorAttachmentDescriptor, ComputePipelineDescriptor, FunctionDescriptor,
    RenderPipelineDescriptor, StageInputAttributeDescriptor, StageInputDescriptor,
    StageInputLayoutDescriptor, StageSource, TessellationDescriptor, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor,
};

/// Metal's answer to a pipeline creation.
#[derive(Clone, Copy)]
enum Answer {
    /// The pipeline, whose reflection lists the descriptor's buffers, each its index, whether it
    /// is used and its data size.
    Made(&'static [(u32, bool, u64)]),
    /// Metal stops at an assertion that names this buffer's layout first.
    Stops(u32),
    /// Metal stops at the step function of this buffer's layout.
    StopsAtStep(u32),
    /// An error: the descriptor does not state an attribute the function reads.
    Lacks(u32),
}
use Answer::{Lacks, Made, Stops, StopsAtStep};

/// The dynamic stride's data size, `NSUIntegerMax`.
const DYNAMIC: u64 = u64::MAX;

/// `library`'s function `name`, made with `constants`.
fn function(library: &Library, name: &str, constants: &[(u32, DataType, &[u8])]) -> StageSource {
    let mut f = FunctionDescriptor::new(library.function(name).expect(name));
    for (index, ty, bytes) in constants {
        f.constants =
            (f.constants).with_index(*index, FunctionConstantValue::new(*ty, bytes.to_vec()));
    }
    StageSource::Function(f)
}

/// The descriptor's buffers among `lines`, the bindings of a stage. None is an argument of the
/// function, so none is constant or passed by value: Metal's `isConstantBuffer` is `NO` for both
/// `vertexBuffer.N` and `stageInBuffer.N`.
fn listed(bindings: &[super::Binding], prefix: &str) -> Vec<String> {
    let of_the_descriptor = bindings.iter().filter(|b| b.name().starts_with(prefix));
    of_the_descriptor
        .inspect(|b| {
            let buffer = b.buffer().expect("a descriptor buffer");
            assert!(!buffer.is_constant(), "{}: constant", b.name());
            assert!(!buffer.is_by_value(), "{}: by value", b.name());
        })
        .map(binding)
        .collect()
}

/// The lines [`listed`] answers for the buffers `made`.
fn lines(made: &[(u32, bool, u64)], prefix: &str) -> Vec<String> {
    (made.iter().enumerate())
        .map(|(n, &(index, used, size))| {
            format!(
                "name={prefix}.{n} type=0 access=0 index={index} used={used} argument=false \
                 bufferAlignment=4 bufferDataSize={size} bufferDataType=1 bufferStructType=nil \
                 bufferPointerType=*<elementType=1 access=0 alignment=4 dataSize={size} \
                 argumentBuffer=false>",
                size = super::ns(size)
            )
        })
        .collect()
}

/// Whether `error` is ours for `answer`.
fn matches(error: &Error, answer: Answer) -> bool {
    use DescriptorError as D;
    let Error::InvalidDescriptor(why) = error else {
        return false;
    };
    match (why, answer) {
        (D::VertexLayout { layout } | D::StageInputLayout { layout }, Stops(at)) => *layout == at,
        (D::StageInputStepFunction { layout, .. }, StopsAtStep(at)) => *layout == at,
        (D::VertexAttribute { attribute } | D::StageInputAttribute { attribute }, Lacks(at)) => {
            *attribute == at
        }
        _ => false,
    }
}

/// Every row of the vertex and post-tessellation functions: the pipeline is made or refused as
/// Metal's is, and its reflection lists the descriptor's buffers Metal's lists. One made of a
/// descriptor that sets no attribute has the keys of the pipeline of no descriptor, both the
/// runtime's and the compile's own, and its vertex input.
#[test]
fn a_vertex_descriptor_is_looked_at_where_it_sets_an_attribute() {
    use VertexFormat::{Float, Float2, Float4, Invalid};
    use VertexStepFunction as S;
    let library = |stem| Library::from_air(&fixture(stem)).expect(stem);
    let leftovers = library("leftovers");
    let (render, inputs) = (library("render"), library("vertex_inputs"));
    let tessellation = library("tessellation");
    let pairs = llvm_assemble(&fixtures_dir().join("forms/option_pairs.ll"));
    let pairs = Library::from_air(&pairs).expect("option_pairs");
    let no = (DataType::Bool, &[0u8][..]);
    // Reads no buffer, reads buffer 0 itself, reads attribute 0 alone, declares attribute 1 beside
    // it and leaves it unread; then of patches, one with no attribute and one that reads 0 and 3.
    let plain = function(&leftovers, "reflection_cover", &[]);
    let own_buffer = function(&render, "reflection_vertex_plain", &[]);
    let one = function(&inputs, "reflection_gated", &[(0, no.0, no.1)]);
    let two = function(&inputs, "reflection_unread", &[]);
    let patch = function(
        &pairs,
        "pair_patch",
        &[
            (4, no.0, no.1),
            (5, no.0, no.1),
            (7, DataType::UInt, &[0; 4]),
        ],
    );
    let patch_in = function(&tessellation, "reflection_tessellation", &[]);
    let solid = function(&inputs, "reflection_solid", &[]);

    type Attributes = &'static [(u32, VertexFormat, u32, u32)];
    type Layouts = &'static [(u32, Option<u32>, S, u32)];
    const RIGHT: (u32, VertexFormat, u32, u32) = (0, Float4, 0, 0);
    const BY_16: (u32, Option<u32>, S, u32) = (0, Some(16), S::PerVertex, 1);
    const BY_28: (u32, Option<u32>, S, u32) = (0, Some(28), S::PerVertex, 1);
    const POINTS: (u32, Option<u32>, S, u32) = (0, Some(16), S::PerPatchControlPoint, 1);
    const PATCH: (u32, Option<u32>, S, u32) = (3, Some(16), S::PerPatch, 1);
    const OF_THE_PATCH: (u32, VertexFormat, u32, u32) = (3, Float4, 0, 3);
    const NONE: Attributes = &[];
    #[rustfmt::skip]
    let rows: &[(&str, &StageSource, Attributes, Layouts, Answer)] = &[
        ("A1", &plain, NONE, &[BY_28], Made(&[])),
        ("A2", &plain, NONE, &[(0, Some(28), S::PerInstance, 1)], Made(&[])),
        ("A3", &plain, NONE, &[(0, Some(0), S::PerVertex, 1)], Made(&[])),
        ("A4", &plain, NONE, &[(0, None, S::PerVertex, 1)], Made(&[])),
        ("A5", &plain, NONE, &[(0, Some(28), S::Constant, 0)], Made(&[])),
        ("A6", &plain, NONE, &[(0, Some(28), S::Constant, 1)], Made(&[])),
        ("A7", &plain, NONE, &[(0, Some(30), S::PerVertex, 1)], Made(&[])),
        ("A8", &plain, &[RIGHT], &[], Stops(0)),
        ("A9", &plain, &[(0, Float4, 0, 3)], &[BY_28], Stops(3)),
        ("A10", &plain, &[RIGHT], &[BY_28], Made(&[(0, false, 28)])),
        ("A11", &plain, &[(0, Float4, 20, 0)], &[BY_28], Made(&[(0, false, 28)])),
        ("A12", &plain, NONE, &[], Made(&[])),
        ("an unset attribute", &plain, &[(0, Invalid, 0, 0)], &[BY_28], Made(&[])),
        ("B1", &own_buffer, NONE, &[BY_28], Made(&[])),
        ("B2", &own_buffer, &[RIGHT], &[], Stops(0)),
        ("B3", &own_buffer, &[RIGHT], &[BY_28], Made(&[(0, false, 28)])),
        ("its unset attribute", &own_buffer, &[(0, Invalid, 0, 0)], &[BY_28], Made(&[])),
        ("C1", &one, &[RIGHT], &[BY_16], Made(&[(0, true, 16)])),
        ("C2", &one, &[RIGHT], &[BY_16, (1, Some(28), S::PerVertex, 1)], Stops(1)),
        ("C3", &one, &[RIGHT], &[BY_16, (1, Some(0), S::PerVertex, 1)], Made(&[(0, true, 16)])),
        ("C4", &one, &[RIGHT], &[BY_16, (1, None, S::PerVertex, 1)], Stops(1)),
        ("C5", &one, &[RIGHT], &[BY_16, (1, Some(28), S::PerInstance, 1)], Stops(1)),
        ("C6", &one, &[RIGHT, (5, Float, 0, 4)], &[BY_16], Stops(4)),
        ("C7", &one, &[RIGHT], &[], Stops(0)),
        ("C8", &one, NONE, &[BY_16], Lacks(0)),
        ("a dynamic stride read", &one, &[RIGHT], &[(0, None, S::PerVertex, 1)],
            Made(&[(0, true, DYNAMIC)])),
        ("D1", &two, &[RIGHT], &[BY_16], Made(&[(0, true, 16)])),
        ("D2", &two, &[RIGHT, (1, Float2, 0, 4)], &[BY_16], Stops(4)),
        ("D3", &two, &[RIGHT], &[BY_16, (1, Some(28), S::PerVertex, 1)], Stops(1)),
        ("F1", &patch, NONE, &[(0, Some(28), S::PerPatchControlPoint, 1)], Made(&[])),
        ("F2", &patch, &[RIGHT], &[], Stops(0)),
        ("F3", &patch, NONE, &[BY_28], Made(&[])),
        ("F4", &patch_in, &[RIGHT, OF_THE_PATCH], &[POINTS, PATCH],
            Made(&[(0, false, 16), (3, false, 16)])),
        ("F5", &patch_in, &[RIGHT, OF_THE_PATCH],
            &[POINTS, (1, Some(28), S::PerPatchControlPoint, 1), PATCH], Stops(1)),
        ("F6", &patch_in, &[RIGHT, OF_THE_PATCH, (5, Float, 0, 4)], &[POINTS, PATCH], Stops(4)),
    ];

    let (device, budget) = (lavapipe(), Budget::standard());
    let pipeline = |vertex: &StageSource, descriptor: Option<VertexDescriptor>| {
        let mut d = RenderPipelineDescriptor::new(vertex.clone());
        d.fragment = Some(solid.clone());
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::BGRA8Unorm));
        if [&patch, &patch_in]
            .iter()
            .any(|of| std::ptr::eq(*of, vertex))
        {
            d.tessellation = Some(TessellationDescriptor::default());
        }
        d.vertex_descriptor = descriptor;
        d
    };
    for &(name, vertex, attributes, layouts, answer) in rows {
        let mut descriptor = VertexDescriptor::new();
        for &(index, format, offset, buffer) in attributes {
            let attribute = VertexAttributeDescriptor::new(format, offset, buffer);
            descriptor.attributes.insert(index, attribute);
        }
        for &(buffer, stride, step_function, step_rate) in layouts {
            let mut layout = VertexBufferLayoutDescriptor::new(stride);
            (layout.step_function, layout.step_rate) = (step_function, step_rate);
            descriptor.layouts.insert(buffer, layout);
        }
        let d = pipeline(vertex, Some(descriptor));
        let (made, reflection) = (
            device.compile_render_pipeline(&d, &budget),
            d.reflection(&budget),
        );
        let Made(buffers) = answer else {
            let refused = made.map(|_| ()).expect_err(name);
            assert!(matches(&refused, answer), "{name}: {refused:?}");
            // A pipeline that lacks an attribute is refused where it compiles.
            if !matches!(answer, Lacks(_)) {
                let refused = reflection.map(|_| ()).expect_err(name);
                assert!(
                    matches(&refused, answer),
                    "{name}: its reflection: {refused:?}"
                );
            }
            continue;
        };
        let made = made.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        let reflection = reflection.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        assert_eq!(
            listed(reflection.vertex_bindings(), "vertexBuffer."),
            lines(buffers, "vertexBuffer"),
            "{name}: the descriptor's buffers"
        );
        let keys = |d: &RenderPipelineDescriptor| {
            let compiled = device.render_pipeline_key(d, &budget).expect(name).pipeline;
            (device.queried_render_descriptor_key(d), compiled)
        };
        assert_eq!(made.key, keys(&d).1, "{name}: the key it is made under");
        if buffers.is_empty() {
            let bare = pipeline(vertex, None);
            let without = device.compile_render_pipeline(&bare, &budget).expect(name);
            assert_eq!(keys(&d), keys(&bare), "{name}: as no descriptor's");
            assert_eq!(made.key, without.key, "{name}: as no descriptor's");
            assert_eq!(
                format!("{:?}", made.vertex_input),
                format!("{:?}", without.vertex_input),
                "{name}: no binding"
            );
        }
    }
}

/// [`a_vertex_descriptor_is_looked_at_where_it_sets_an_attribute`] of kernels and their stage input
/// descriptors, whose layouts' steps Metal looks at under the same condition.
#[test]
fn a_stage_input_descriptor_is_looked_at_where_it_sets_an_attribute() {
    use AttributeFormat::{Float, Float4, Invalid, UInt};
    use StepFunction as S;
    let library = |stem| Library::from_air(&fixture(stem)).expect(stem);
    let (annotations, stage_in) = (library("annotations"), library("stage_in"));
    let plain = function(&annotations, "reflection_unannotated", &[]);
    let reads = function(&stage_in, "reflection_stage_in", &[]);

    type Attributes = &'static [(u32, AttributeFormat, u32, u32)];
    type Layouts = &'static [(u32, Option<u32>, S)];
    const RIGHT: (u32, AttributeFormat, u32, u32) = (0, Float4, 0, 0);
    const SECOND: (u32, AttributeFormat, u32, u32) = (1, UInt, 16, 0);
    const BY_28: (u32, Option<u32>, S) = (0, Some(28), S::ThreadPositionInGridX);
    const NONE: Attributes = &[];
    #[rustfmt::skip]
    let rows: &[(&str, &StageSource, Attributes, Layouts, Answer)] = &[
        ("G1", &plain, NONE, &[BY_28], Made(&[])),
        ("G2", &plain, &[RIGHT], &[], Stops(0)),
        ("G3", &plain, &[RIGHT], &[BY_28], Made(&[(0, false, 28)])),
        ("G4", &plain, NONE, &[(0, Some(28), S::PerVertex)], Made(&[])),
        ("an unset attribute", &plain, &[(0, Invalid, 0, 0)], &[BY_28], Made(&[])),
        ("G5", &plain, &[RIGHT], &[(0, Some(28), S::PerVertex)], StopsAtStep(0)),
        ("G6", &reads, &[RIGHT, SECOND], &[BY_28], Made(&[(0, true, 28)])),
        ("G7", &reads, &[RIGHT, SECOND], &[BY_28, (2, Some(28), S::ThreadPositionInGridX)],
            Stops(2)),
        // Not measured of a kernel: a vertex function's is C8, which Metal answers with an error.
        ("reads and none is set", &reads, NONE, &[BY_28], Lacks(0)),
        ("G8", &reads, &[RIGHT, SECOND, (5, Float, 0, 4)], &[BY_28], Stops(4)),
    ];

    let (device, budget) = (lavapipe(), Budget::standard());
    for &(name, kernel, attributes, layouts, answer) in rows {
        let mut descriptor = StageInputDescriptor::new();
        for &(index, format, offset, buffer) in attributes {
            let attribute = StageInputAttributeDescriptor::new(format, offset, buffer);
            descriptor.attributes.insert(index, attribute);
        }
        for &(buffer, stride, step_function) in layouts {
            let mut layout = StageInputLayoutDescriptor::new(stride);
            layout.step_function = step_function;
            descriptor.layouts.insert(buffer, layout);
        }
        let bare = ComputePipelineDescriptor::new(kernel.clone());
        let mut d = bare.clone();
        d.stage_input = Some(descriptor);
        let (made, reflection) = (
            device.compile_compute_pipeline(&d, &budget),
            d.reflection(&budget),
        );
        let Made(buffers) = answer else {
            let refused = made.map(|_| ()).expect_err(name);
            assert!(matches(&refused, answer), "{name}: {refused:?}");
            // A pipeline that lacks an attribute is refused where it compiles.
            if !matches!(answer, Lacks(_)) {
                let refused = reflection.map(|_| ()).expect_err(name);
                assert!(
                    matches(&refused, answer),
                    "{name}: its reflection: {refused:?}"
                );
            }
            continue;
        };
        let made = made.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        let reflection = reflection.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        assert_eq!(
            listed(reflection.bindings(), "stageInBuffer."),
            lines(buffers, "stageInBuffer"),
            "{name}: the descriptor's buffers"
        );
        assert_eq!(made.key, device.compute_pipeline_key(&d), "{name}: its key");
        if buffers.is_empty() {
            let key = device.compute_pipeline_key(&bare);
            assert_eq!(made.key, key, "{name}: as no descriptor's");
            // The kernel itself keeps one key too.
            let StageSource::Function(f) = kernel else {
                panic!("{name}: a function");
            };
            assert_eq!(
                device.function_compile_key(f, &d.lowering_inputs()),
                device.function_compile_key(f, &bare.lowering_inputs()),
                "{name}: its kernel's key"
            );
        }
    }
}
