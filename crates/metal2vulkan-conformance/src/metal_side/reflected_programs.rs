//! Metal's side of [`crate::reflected_programs`]: a library's reflection of its functions, and the
//! reflection a pipeline's creation answers.

use super::{
    keep, made_function, metal_binding, metal_stage_bindings, set_tessellation,
    stage_input_descriptor, vertex_descriptor, MetalSide, RenderPipeline,
};
use crate::case::{Answer, Failure, Handle};
use crate::function_bindings::BindingFacts;
use crate::function_facts::ConstantValue;
use crate::reflected_programs::{
    LibraryReflection, ProgramReflection, ReflectedProgram, ATTACHMENT,
};
use crate::render::{TessellationState, VertexLayout};
use metal2vulkan::metal::{PixelFormat, PrimitiveTopologyClass};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSError, NSString};
use objc2_metal::{
    MTLBinding, MTLComputePipelineDescriptor, MTLComputePipelineReflection, MTLDevice, MTLFunction,
    MTLFunctionReflection, MTLLibrary, MTLPipelineOption, MTLPixelFormat,
    MTLPrimitiveTopologyClass, MTLRenderPipelineDescriptor, MTLRenderPipelineReflection,
};

/// Every binding of one of Metal's lists.
fn read(bindings: &NSArray<ProtocolObject<dyn MTLBinding>>) -> Answer<Vec<BindingFacts>> {
    let mut found = Vec::new();
    for binding in bindings {
        found.push(metal_binding(&binding)?);
    }
    Ok(found)
}

/// Metal refused the pipeline of `step`.
fn refused(step: &'static str, error: &NSError) -> Failure {
    Failure::named(step, error.localizedDescription().to_string())
}

/// The creation asked for a reflection and answered none.
fn unreflected() -> Failure {
    Failure::named(
        "NoReflection",
        "the creation answered no reflection".to_owned(),
    )
}

impl MetalSide {
    /// [`crate::case::Side::library_function_reflections`].
    pub(super) fn library_reflections(
        &self,
        library: Handle,
        entries: &[&str],
    ) -> Answer<Vec<Option<LibraryReflection>>> {
        let library: Retained<ProtocolObject<dyn MTLLibrary>> = self.reflecting_library(library)?;
        let mut found = Vec::new();
        for entry in entries {
            let reflection: Option<Retained<MTLFunctionReflection>> =
                library.reflectionForFunctionWithName(&NSString::from_str(entry));
            let Some(reflection) = reflection else {
                found.push(None);
                continue;
            };
            let reflection: Retained<MTLFunctionReflection> = reflection;
            // SAFETY: `userAnnotation` is a nullable NSString property of the class, which
            // `objc2-metal` names no method for yet, and `bindings` an NSArray of bindings. The
            // header states the second is never nil, and Metal answers nil for a function of no
            // arguments, which a program counts as no bindings.
            let (annotation, bindings) = unsafe {
                let annotation: Option<Retained<NSString>> =
                    msg_send![&*reflection, userAnnotation];
                let bindings: Option<Retained<NSArray<ProtocolObject<dyn MTLBinding>>>> =
                    msg_send![&*reflection, bindings];
                (annotation, bindings)
            };
            found.push(Some(LibraryReflection {
                user_annotation: annotation.map(|text| text.to_string()),
                bindings: match bindings {
                    Some(bindings) => read(&bindings)?,
                    None => Vec::new(),
                },
            }));
        }
        Ok(found)
    }

    /// [`crate::case::Side::program_reflection`].
    pub(super) fn reflected_program(
        &mut self,
        library: Handle,
        program: &ReflectedProgram,
    ) -> Answer<ProgramReflection> {
        let held = self.held_library(library)?;
        let function = |name: &str,
                        constants: &[ConstantValue]|
         -> Answer<Retained<ProtocolObject<dyn MTLFunction>>> {
            made_function(&held, name, (!constants.is_empty()).then_some(constants))
        };
        match program {
            ReflectedProgram::Kernel {
                entry,
                constants,
                stage_input,
            } => {
                let descriptor: Retained<MTLComputePipelineDescriptor> =
                    MTLComputePipelineDescriptor::new();
                descriptor.setComputeFunction(Some(&*function(entry, constants)?));
                if let Some(stage_input) = stage_input {
                    descriptor.setStageInputDescriptor(Some(&stage_input_descriptor(stage_input)));
                }
                let mut reflection = None;
                let state = self
                    .device
                    .newComputePipelineStateWithDescriptor_options_reflection_error(
                        &descriptor,
                        MTLPipelineOption::BindingInfo,
                        Some(&mut reflection),
                    )
                    .map_err(|error| refused("NewComputePipelineState", &error))?;
                let reflection: Retained<MTLComputePipelineReflection> =
                    reflection.ok_or_else(unreflected)?;
                let bindings: Retained<NSArray<ProtocolObject<dyn MTLBinding>>> =
                    reflection.bindings();
                let found = read(&bindings)?;
                // The state outlives the reflection its creation answered, as the other
                // reflecting steps' states do.
                keep(&mut self.pipelines, state);
                Ok(ProgramReflection::Kernel(found))
            }
            ReflectedProgram::Drawing {
                vertex,
                fragment,
                constants,
                inputs,
                tessellation,
            } => {
                let vertex = function(vertex, constants)?;
                let fragment = (fragment.map(|fragment| function(fragment, &[]))).transpose()?;
                let stages = [Some(&*vertex), fragment.as_deref()];
                self.reflected_drawing(
                    stages,
                    inputs.as_ref(),
                    tessellation.as_ref(),
                    PrimitiveTopologyClass::Unspecified,
                    ATTACHMENT,
                )
            }
            ReflectedProgram::Specialized {
                vertex,
                fragment,
                constants,
                inputs,
                tessellation,
                topology,
            } => {
                let vertex = function(vertex, constants)?;
                let fragment = function(fragment, constants)?;
                let stages = [Some(&*vertex), Some(&*fragment)];
                self.reflected_drawing(
                    stages,
                    inputs.as_ref(),
                    tessellation.as_ref(),
                    *topology,
                    ATTACHMENT,
                )
            }
            ReflectedProgram::Into {
                vertex,
                fragment,
                format,
            } => {
                let (vertex, fragment) = (function(vertex, &[])?, function(fragment, &[])?);
                let stages = [Some(&*vertex), Some(&*fragment)];
                let unspecified = PrimitiveTopologyClass::Unspecified;
                self.reflected_drawing(stages, None, None, unspecified, *format)
            }
            ReflectedProgram::Tile(spec) => {
                let descriptor = self.tile_descriptor_from(library, spec)?;
                let mut reflection = None;
                let state = self
                    .device
                    .newRenderPipelineStateWithTileDescriptor_options_reflection_error(
                        &descriptor,
                        MTLPipelineOption::BindingInfo,
                        Some(&mut reflection),
                    )
                    .map_err(|error| refused("NewRenderPipelineState", &error))?;
                let reflection: Retained<MTLRenderPipelineReflection> =
                    reflection.ok_or_else(unreflected)?;
                let found = metal_stage_bindings(&reflection)?;
                keep(
                    &mut self.render_pipelines,
                    RenderPipeline::unreflected(state),
                );
                Ok(ProgramReflection::Stages(found))
            }
        }
    }

    /// The reflection of the drawing pipeline of `stages` and `topology` into an attachment of
    /// `format`, fetching by `inputs`.
    fn reflected_drawing(
        &mut self,
        [vertex, fragment]: [Option<&ProtocolObject<dyn MTLFunction>>; 2],
        inputs: Option<&VertexLayout<'_>>,
        tessellation: Option<&TessellationState>,
        topology: PrimitiveTopologyClass,
        format: PixelFormat,
    ) -> Answer<ProgramReflection> {
        let descriptor: Retained<MTLRenderPipelineDescriptor> = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(vertex);
        if fragment.is_some() {
            descriptor.setFragmentFunction(fragment);
        }
        if let Some(inputs) = inputs {
            descriptor.setVertexDescriptor(Some(&vertex_descriptor(inputs)));
        }
        if let Some(state) = tessellation {
            set_tessellation(&descriptor, state);
        }
        // SAFETY: the value is an enumerator of the SDK's own `MTLPrimitiveTopologyClass` table.
        unsafe {
            descriptor
                .setInputPrimitiveTopology(MTLPrimitiveTopologyClass(topology.as_raw() as usize));
        }
        let attachments = descriptor.colorAttachments();
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let first = unsafe { attachments.objectAtIndexedSubscript(0) };
        first.setPixelFormat(MTLPixelFormat(format.as_raw() as usize));
        let mut reflection = None;
        let state = self
            .device
            .newRenderPipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::BindingInfo,
                Some(&mut reflection),
            )
            .map_err(|error| refused("NewRenderPipelineState", &error))?;
        let reflection: Retained<MTLRenderPipelineReflection> =
            reflection.ok_or_else(unreflected)?;
        let found = metal_stage_bindings(&reflection)?;
        keep(
            &mut self.render_pipelines,
            RenderPipeline::unreflected(state),
        );
        Ok(ProgramReflection::Stages(found))
    }
}
