//! `bool` attributes (the fixtures `forms/bool_attributes` and `forms/bool_patch_attributes`): a
//! `bool` and a `bool4` of a vertex function, of a post-tessellation one's patch and control point
//! and of a kernel take the formats Metal makes a pipeline of, by the records of the conformance
//! cases `attribute-classes-of-bools` and `patch-attribute-classes-of-bools`, and no other. A vertex
//! function's takes the signed integers of 8 and 16 bits and a kernel's those of 32 bits too, none
//! of them normalized.
//! No GPU is used.

use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Cause, DescriptorError, Error, StageIoCause};
use crate::library::Library;
use crate::metal::{AttributeFormat, StepFunction, VertexFormat, VertexStepFunction};
use crate::pipeline::descriptor::{
    StageInputAttributeDescriptor, StageInputDescriptor, StageInputLayoutDescriptor,
    TessellationDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor,
};
use crate::pipeline::testing::{device, fixtures_dir, llvm_assemble};
use crate::pipeline::{
    ComputePipelineDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::spirv::testing::check_words_valid;

/// The scalar a format's name states (`Char` of `Char3`).
fn scalar(format: &str) -> &str {
    format.trim_end_matches(|digit: char| digit.is_ascii_digit())
}

fn function(library: &Library, entry: &str) -> StageSource {
    let function = library.function(entry).expect(entry);
    StageSource::Function(FunctionDescriptor::new(function))
}

/// The devices asked, and the offsets of an attribute: aligned, where fixed-function input fetches
/// it, and unaligned, where the shader does.
fn asked() -> impl Iterator<Item = (&'static str, Device, u32)> {
    let devices = ["moltenvk-m3", "lavapipe"].into_iter();
    devices.flat_map(|stem| [0, 1].map(|offset| (stem, device(stem), offset)))
}

/// The formats `entry` of the fixture `fixture` is made into a pipeline with are the signed
/// integers of 8 and 16 bits, its one attribute's layout stepping by `step`.
fn takes_a_vertex_functions(fixture: &str, entry: &str, step: VertexStepFunction) {
    let path = fixtures_dir().join(fixture);
    let library = Library::from_air(&llvm_assemble(&path)).expect("library");
    for (stem, device, offset) in asked() {
        let mut taken = Vec::new();
        for &format in VertexFormat::ALL {
            if format == VertexFormat::Invalid {
                continue;
            }
            let mut vertices = VertexDescriptor::new();
            let mut layout = VertexBufferLayoutDescriptor::new(Some(16));
            layout.step_function = step;
            vertices.layouts.insert(1, layout);
            let attribute = VertexAttributeDescriptor::new(format, offset, 1);
            vertices.attributes.insert(0, attribute);
            let mut pipeline = RenderPipelineDescriptor::new(function(&library, entry));
            pipeline.rasterization_enabled = false;
            pipeline.vertex_descriptor = Some(vertices);
            if step != VertexStepFunction::PerVertex {
                pipeline.tessellation = Some(TessellationDescriptor::default());
            }
            let name = format!("{format:?}");
            let what = format!("{stem} {entry} {name} at {offset}");
            match device.compile_render_pipeline(&pipeline, &Budget::standard()) {
                Ok(made) => {
                    for stage in &made.stages {
                        check_words_valid(&stage.spirv, &made.requirements, device.profile())
                            .unwrap_or_else(|e| panic!("{what}: {e}"));
                    }
                    taken.push(name);
                }
                Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute {
                    attribute: 0,
                })) => assert!(!matches!(scalar(&name), "Char" | "Short"), "{what}"),
                Err(e) => panic!("{what}: {e}"),
            }
        }
        assert_eq!(taken.len(), 8, "{stem} {entry} at {offset}: {taken:?}");
    }
}

#[test]
fn a_vertex_functions_bool_takes_the_formats_metal_takes() {
    for entry in ["ac_vertex_bool", "ac_vertex_bool4"] {
        takes_a_vertex_functions(
            "forms/bool_attributes.ll",
            entry,
            VertexStepFunction::PerVertex,
        );
    }
}

#[test]
fn a_patchs_bool_takes_the_formats_metal_takes() {
    for (entry, step) in [
        ("ac_point_bool", VertexStepFunction::PerPatchControlPoint),
        ("ac_point_bool4", VertexStepFunction::PerPatchControlPoint),
        ("ac_patch_bool", VertexStepFunction::PerPatch),
        ("ac_patch_bool4", VertexStepFunction::PerPatch),
    ] {
        takes_a_vertex_functions("forms/bool_patch_attributes.ll", entry, step);
    }
}

#[test]
fn a_kernels_bool_takes_the_formats_metal_takes() {
    let path = fixtures_dir().join("forms/bool_attributes.ll");
    let library = Library::from_air(&llvm_assemble(&path)).expect("library");
    for (stem, device, offset) in asked() {
        for entry in ["ac_kernel_bool", "ac_kernel_bool4"] {
            let mut taken = Vec::new();
            for &format in AttributeFormat::ALL {
                if format == AttributeFormat::Invalid {
                    continue;
                }
                let mut inputs = StageInputDescriptor::new();
                let mut layout = StageInputLayoutDescriptor::new(Some(16));
                layout.step_function = StepFunction::ThreadPositionInGridX;
                inputs.layouts.insert(1, layout);
                let attribute = StageInputAttributeDescriptor::new(format, offset, 1);
                inputs.attributes.insert(0, attribute);
                let mut pipeline = ComputePipelineDescriptor::new(function(&library, entry));
                pipeline.stage_input = Some(inputs);
                let name = format!("{format:?}");
                let what = format!("{stem} {entry} {name} at {offset}");
                match device.compile_compute_pipeline(&pipeline, &Budget::standard()) {
                    Ok(_) => taken.push(name),
                    Err(Error::Unsupported(refused)) => {
                        let class = Cause::StageIo(StageIoCause::AttributeClass);
                        assert_eq!(refused.cause, Some(class), "{what}");
                        let other = !matches!(scalar(&name), "Char" | "Short" | "Int");
                        assert!(other, "{what}");
                    }
                    Err(e) => panic!("{what}: {e}"),
                }
            }
            assert_eq!(taken.len(), 12, "{stem} {entry} at {offset}: {taken:?}");
        }
    }
}
