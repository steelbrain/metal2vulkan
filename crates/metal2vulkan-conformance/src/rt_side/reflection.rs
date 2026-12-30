//! The rt side's pipeline reflection: what `MTLComputePipelineReflection` and
//! `MTLRenderPipelineReflection` answer of a pipeline's bindings.
//!
//! The runtime's pipeline descriptors are the translator's, and each answers the reflection of the
//! pipeline it describes (`ComputePipelineDescriptor::reflection`, and the render and mesh
//! descriptors'), so this side reads it there, as a consumer does. The runtime takes no
//! `MTLPipelineOption` word: whether a creation under a word answers a reflection is its
//! consumer's to decide, and a refused field here. `MTLPipelineOptionNone`, which asks for none, is
//! refused whole.

use super::fields::{stage_input_descriptor, tessellation_descriptor, vertex_descriptor};
use super::RtSide;
use crate::case::{Answer, Failure, Field, Handle, MeshReflectionSpec};
use crate::function_bindings::{
    ArrayFacts, BindingFacts, BufferFacts, MemberFacts, PayloadFacts, PointerFacts, ReferenceFacts,
    StageBindings, StageReflection, StructFacts, TextureFacts, ThreadgroupFacts, TypeFacts, DEPTH,
};
use crate::function_facts::{constant_values, ConstantValue};
use crate::pipeline_option_reflection::UnderOptions;
use crate::pipeline_options::{OptionOutcome, FRAGMENT_STAGE, KERNEL_STAGE, VERTEX_STAGE};
use crate::reflected_programs::{
    LibraryReflection, ProgramReflection, ReflectedProgram, ATTACHMENT,
};
use crate::values::PipelineOption;
use metal2vulkan::metal::{BindingAccess, PixelFormat, RenderStages};
use metal2vulkan::pipeline::TileRenderPipelineDescriptor;
use metal2vulkan::{reflection, Budget};
use metal2vulkan_runtime as rt;

/// The consumer's own: what an `MTLPipelineOption` word does
/// ([`ConsumerObject::PipelineOptions`](crate::known_gaps::ConsumerObject::PipelineOptions)).
fn options_are_the_consumers() -> Failure {
    Failure::named(
        "TheConsumers",
        "metal2vulkan-runtime takes no MTLPipelineOption (FailOnBinaryArchiveMiss, ArgumentInfo, \
         BufferTypeInfo, BindingInfo): its consumer reads the options, and asks the pipeline's \
         descriptor for its reflection where they ask for one",
    )
}

/// `Ok` for a word under which Metal reflects: every word but `MTLPipelineOptionNone`, one of an
/// undefined bit alone included (the `pipeline-options-*` recordings).
fn asks_for_reflection(options: u64) -> Answer<()> {
    if options == PipelineOption::NONE.raw() {
        return Err(options_are_the_consumers());
    }
    Ok(())
}

/// Whether a creation under a word answered a reflection.
fn reflected() -> Field<bool> {
    Err(options_are_the_consumers())
}

pub(super) fn all(bindings: &[reflection::Binding]) -> Vec<BindingFacts> {
    bindings.iter().map(binding_facts).collect()
}

impl RtSide<'_> {
    fn compute_reflection(&self, library: Handle, entry: &str) -> Answer<Vec<BindingFacts>> {
        let descriptor = rt::ComputePipelineDescriptor::new(self.kernel(library, entry)?);
        let held = (descriptor.reflection(&Budget::standard()))
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(all(held.bindings()))
    }

    fn drawing_descriptor(
        &self,
        library: Handle,
        [vertex, fragment]: [&str; 2],
        attachment: PixelFormat,
    ) -> Answer<rt::RenderPipelineDescriptor> {
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, vertex)?);
        descriptor.fragment = Some(self.kernel(library, fragment)?);
        descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(attachment));
        Ok(descriptor)
    }

    /// [`crate::case::Side::library_function_reflections`]: the translator's function of the
    /// library, as a consumer asks it.
    pub(super) fn library_reflections(
        &self,
        library: Handle,
        entries: &[&str],
    ) -> Answer<Vec<Option<LibraryReflection>>> {
        let library = self.held_library(library)?;
        (entries.iter())
            .map(|entry| {
                let held = (library.function(entry))
                    .and_then(|function| function.reflection(&Budget::standard()))
                    .map_err(|error| self.on.translation_failure(&error))?;
                Ok(held.map(|held| LibraryReflection {
                    user_annotation: held.user_annotation().map(str::to_owned),
                    bindings: all(held.bindings()),
                }))
            })
            .collect()
    }

    /// [`crate::case::Side::program_reflection`]: the reflection of the pipeline descriptor the
    /// program states. A tile pipeline's descriptor is the translator's: the runtime makes no
    /// state of one, and its consumer reads the reflection there.
    pub(super) fn reflected_program(
        &self,
        library: Handle,
        program: &ReflectedProgram,
    ) -> Answer<ProgramReflection> {
        let made = |entry: &str, constants: &[ConstantValue]| -> Answer<rt::StageSource> {
            let mut stage = self.kernel(library, entry)?;
            if let rt::StageSource::Function(function) = &mut stage {
                function.constants = constant_values(constants);
            }
            Ok(stage)
        };
        let budget = Budget::standard();
        let failed = |error: metal2vulkan::error::Error| self.on.translation_failure(&error);
        match program {
            ReflectedProgram::Kernel {
                entry,
                constants,
                stage_input,
            } => {
                let mut descriptor = rt::ComputePipelineDescriptor::new(made(entry, constants)?);
                descriptor.stage_input = stage_input.as_ref().map(stage_input_descriptor);
                let held = descriptor.reflection(&budget).map_err(failed)?;
                Ok(ProgramReflection::Kernel(all(held.bindings())))
            }
            ReflectedProgram::Drawing {
                vertex,
                constants,
                inputs,
                tessellation,
                ..
            }
            | ReflectedProgram::Specialized {
                vertex,
                constants,
                inputs,
                tessellation,
                ..
            } => {
                let mut descriptor = rt::RenderPipelineDescriptor::new(made(vertex, constants)?);
                descriptor.fragment = match program {
                    ReflectedProgram::Specialized { fragment, .. } => {
                        Some(made(fragment, constants)?)
                    }
                    ReflectedProgram::Drawing {
                        fragment: Some(fragment),
                        ..
                    } => Some(self.kernel(library, fragment)?),
                    _ => None,
                };
                descriptor.vertex_descriptor = inputs.as_ref().map(vertex_descriptor);
                descriptor.tessellation = tessellation.as_ref().map(tessellation_descriptor);
                if let ReflectedProgram::Specialized { topology, .. } = program {
                    descriptor.input_primitive_topology = *topology;
                }
                descriptor.color_attachments[0] =
                    Some(rt::ColorAttachmentDescriptor::new(ATTACHMENT));
                let held = descriptor.reflection(&budget).map_err(failed)?;
                Ok(ProgramReflection::Stages(stage_bindings(&held)))
            }
            ReflectedProgram::Into {
                vertex,
                fragment,
                format,
            } => {
                let mut descriptor =
                    rt::RenderPipelineDescriptor::new(self.kernel(library, vertex)?);
                descriptor.fragment = Some(self.kernel(library, fragment)?);
                descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(*format));
                let held = descriptor.reflection(&budget).map_err(failed)?;
                Ok(ProgramReflection::Stages(stage_bindings(&held)))
            }
            ReflectedProgram::Tile(spec) => {
                let mut descriptor =
                    TileRenderPipelineDescriptor::new(self.kernel(library, spec.entry)?);
                for (slot, &format) in
                    (descriptor.color_attachment_formats.iter_mut()).zip(spec.attachments)
                {
                    *slot = Some(format);
                }
                descriptor.threadgroup_size_matches_tile_size =
                    spec.threadgroup_size_matches_tile_size;
                let held = descriptor.reflection(&budget).map_err(failed)?;
                Ok(ProgramReflection::Stages(stage_bindings(&held)))
            }
        }
    }

    /// [`crate::case::Side::compute_pipeline_bindings`].
    pub(super) fn kernel_bindings(
        &self,
        library: Handle,
        entry: &str,
    ) -> Answer<Vec<BindingFacts>> {
        self.compute_reflection(library, entry)
    }

    /// [`crate::case::Side::compute_pipeline_under_options`].
    pub(super) fn kernel_under_options(
        &self,
        library: Handle,
        entry: &str,
        options: u64,
    ) -> Answer<OptionOutcome> {
        asks_for_reflection(options)?;
        Ok(OptionOutcome {
            reflected: reflected(),
            stages: vec![(KERNEL_STAGE, Some(self.compute_reflection(library, entry)?))],
        })
    }

    /// [`crate::case::Side::render_pipeline_under_options`].
    pub(super) fn drawing_under_options(
        &self,
        library: Handle,
        functions: [&str; 2],
        attachment: PixelFormat,
        options: u64,
    ) -> Answer<OptionOutcome> {
        asks_for_reflection(options)?;
        let held = (self.drawing_descriptor(library, functions, attachment)?)
            .reflection(&Budget::standard())
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(OptionOutcome {
            reflected: reflected(),
            stages: vec![
                (VERTEX_STAGE, Some(all(held.vertex_bindings()))),
                (FRAGMENT_STAGE, Some(all(held.fragment_bindings()))),
            ],
        })
    }

    /// [`crate::case::Side::compute_pipeline_reflection_under`]: the runtime's state of the kernel
    /// is made too, whose refusal is this call's.
    pub(super) fn kernel_reflection_under(
        &mut self,
        library: Handle,
        entry: &str,
        options: u64,
    ) -> Answer<UnderOptions> {
        asks_for_reflection(options)?;
        crate::case::Side::compute_pipeline(self, library, entry)?;
        Ok(UnderOptions {
            refused: false,
            bindings: Some(self.compute_reflection(library, entry)?),
        })
    }

    /// [`crate::case::Side::mesh_pipeline_bindings`]: the runtime's state of the functions is made
    /// too, whose refusal is this call's.
    pub(super) fn mesh_reflection(
        &mut self,
        library: Handle,
        spec: &MeshReflectionSpec<'_>,
        options: u64,
    ) -> Answer<StageReflection> {
        asks_for_reflection(options)?;
        let mut descriptor = self.mesh_stages(library, spec.object, spec.mesh)?;
        descriptor.fragment = Some(self.kernel(library, spec.fragment)?);
        for (slot, &format) in descriptor
            .color_attachments
            .iter_mut()
            .zip(spec.attachments)
        {
            *slot = Some(rt::ColorAttachmentDescriptor::new(format));
        }
        let on = self.on;
        (on.device)
            .new_mesh_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        let held = (descriptor.reflection(&Budget::standard()))
            .map_err(|error| on.translation_failure(&error))?;
        Ok(StageReflection::reflected(stage_bindings(&held)))
    }

    /// [`crate::case::Side::render_pipeline_bindings`]: the runtime's state is made too, whose
    /// refusal is this call's.
    pub(super) fn drawing_bindings(
        &mut self,
        library: Handle,
        spec: &crate::render::RenderPipelineSpec<'_>,
    ) -> Answer<StageReflection> {
        crate::case::Side::render_pipeline(self, library, spec)?;
        let held = (self.descriptor_of(library, spec)?)
            .reflection(&Budget::standard())
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(StageReflection::reflected(stage_bindings(&held)))
    }

    /// [`crate::case::Side::render_pipeline_with_reflection`]: the runtime's state, and the
    /// reflection of its descriptor kept beside it for [`RtSide::reflected_accesses`].
    pub(super) fn reflected_drawing(
        &mut self,
        library: Handle,
        functions: [&str; 2],
        attachment: PixelFormat,
    ) -> Answer<Handle> {
        let descriptor = self.drawing_descriptor(library, functions, attachment)?;
        let held = (descriptor.reflection(&Budget::standard()))
            .map_err(|error| self.on.translation_failure(&error))?;
        let on = self.on;
        let state = (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        let handle = super::keep(&mut self.render_pipelines, state);
        self.reflections.insert(handle.0, held);
        Ok(handle)
    }

    /// [`crate::case::Side::texture_accesses`]: the access of the used texture argument that covers
    /// each index in the stage's list, as Metal's side reads it from its own.
    pub(super) fn reflected_accesses(
        &self,
        pipeline: Handle,
        stage: RenderStages,
        indices: &[u64],
    ) -> Answer<Vec<Option<BindingAccess>>> {
        let held = (self.reflections.get(&pipeline.0)).ok_or_else(|| {
            Failure::named(
                "NoReflection",
                format!("pipeline {} was not created with one", pipeline.0),
            )
        })?;
        let (_, bindings) = [
            (RenderStages::VERTEX, held.vertex_bindings()),
            (RenderStages::FRAGMENT, held.fragment_bindings()),
            (RenderStages::TILE, held.tile_bindings()),
            (RenderStages::OBJECT, held.object_bindings()),
            (RenderStages::MESH, held.mesh_bindings()),
        ]
        .into_iter()
        .find(|(one, _)| *one == stage)
        .ok_or_else(|| Failure::unavailable("texture_accesses of more than one stage"))?;
        let covering = |index: u64| {
            bindings.iter().find(|binding| {
                binding.texture().is_some_and(|texture| {
                    let first = u64::from(binding.index());
                    (first..first + u64::from(texture.array_length())).contains(&index)
                })
            })
        };
        Ok((indices.iter())
            .map(|&index| {
                covering(index)
                    .filter(|binding| binding.is_used())
                    .map(reflection::Binding::access)
            })
            .collect())
    }
}

/// One reflected binding in the vocabulary both sides answer in. The kind-specific fields come from
/// the subprotocol the binding conforms to, which the translator states as an `Option` a kind.
fn binding_facts(binding: &reflection::Binding) -> BindingFacts {
    BindingFacts {
        name: binding.name().to_owned(),
        binding_type: binding.binding_type(),
        access: binding.access(),
        index: binding.index(),
        used: binding.is_used(),
        argument: binding.is_argument(),
        buffer: binding.buffer().map(|buffer| BufferFacts {
            alignment: buffer.buffer_alignment(),
            data_size: buffer.buffer_data_size(),
            data_type: buffer.buffer_data_type(),
            struct_type: buffer
                .buffer_struct_type()
                .map(|held| struct_facts(&held, DEPTH)),
            pointer_type: buffer
                .buffer_pointer_type()
                .map(|pointer| pointer_facts(&pointer, DEPTH)),
        }),
        threadgroup: binding.threadgroup().map(|threadgroup| ThreadgroupFacts {
            alignment: threadgroup.threadgroup_memory_alignment(),
            data_size: threadgroup.threadgroup_memory_data_size(),
        }),
        texture: binding.texture().map(|texture| TextureFacts {
            texture_type: texture.texture_type(),
            data_type: texture.texture_data_type(),
            depth: texture.is_depth_texture(),
            array_length: texture.array_length(),
        }),
        payload: binding.object_payload().map(|payload| PayloadFacts {
            alignment: payload.object_payload_alignment(),
            data_size: payload.object_payload_data_size(),
        }),
    }
}

/// All five stage lists of one reflection, as the Metal side reads Metal's five.
fn stage_bindings(held: &reflection::RenderPipelineReflection) -> StageBindings {
    StageBindings {
        vertex: all(held.vertex_bindings()),
        fragment: all(held.fragment_bindings()),
        tile: all(held.tile_bindings()),
        object: all(held.object_bindings()),
        mesh: all(held.mesh_bindings()),
    }
}

/// The members of a struct type, and whether `member_by_name` finds each of them.
fn struct_facts(held: &reflection::StructType<'_>, depth: u32) -> StructFacts {
    StructFacts {
        members: held
            .members()
            .map(|member| member_facts(&member, depth))
            .collect(),
        found_by_name: held.members().all(|member| {
            held.member_by_name(member.name())
                .is_some_and(|found| found.name() == member.name())
        }),
    }
}

fn member_facts(member: &reflection::StructMember<'_>, depth: u32) -> MemberFacts {
    MemberFacts {
        name: member.name().to_owned(),
        offset: member.offset(),
        data_type: member.data_type(),
        argument_index: member.argument_index(),
        kind: match depth {
            0 => TypeFacts::Deeper,
            _ => type_facts(
                member.struct_type(),
                member.array_type(),
                member.texture_reference_type(),
                member.pointer_type(),
                depth - 1,
            ),
        },
    }
}

/// Which of the four type getters answered, in the order Metal declares them.
fn type_facts(
    held_struct: Option<reflection::StructType<'_>>,
    held_array: Option<reflection::ArrayType<'_>>,
    held_reference: Option<&reflection::TextureReferenceType>,
    held_pointer: Option<reflection::PointerType<'_>>,
    depth: u32,
) -> TypeFacts {
    if let Some(held) = held_struct {
        return TypeFacts::Struct(struct_facts(&held, depth));
    }
    if let Some(held) = held_array {
        return TypeFacts::Array(Box::new(array_facts(&held, depth)));
    }
    if let Some(held) = held_reference {
        return TypeFacts::TextureReference(ReferenceFacts {
            data_type: held.texture_data_type(),
            texture_type: held.texture_type(),
            access: held.access(),
            depth: held.is_depth_texture(),
        });
    }
    if let Some(held) = held_pointer {
        return TypeFacts::Pointer(Box::new(pointer_facts(&held, depth)));
    }
    TypeFacts::Plain
}

fn array_facts(held: &reflection::ArrayType<'_>, depth: u32) -> ArrayFacts {
    ArrayFacts {
        element_type: held.element_type(),
        array_length: held.array_length(),
        stride: held.stride(),
        argument_index_stride: held.argument_index_stride(),
        element: match depth {
            0 => TypeFacts::Deeper,
            _ => type_facts(
                held.element_struct_type(),
                held.element_array_type(),
                held.element_texture_reference_type(),
                held.element_pointer_type(),
                depth - 1,
            ),
        },
    }
}

fn pointer_facts(held: &reflection::PointerType<'_>, depth: u32) -> PointerFacts {
    PointerFacts {
        element_type: held.element_type(),
        access: held.access(),
        alignment: held.alignment(),
        data_size: held.data_size(),
        element_is_argument_buffer: held.element_is_argument_buffer(),
        element: match depth {
            0 => TypeFacts::Deeper,
            // A pointer answers no texture reference of its own, which is what the nil says.
            _ => type_facts(
                held.element_struct_type(),
                held.element_array_type(),
                None,
                None,
                depth - 1,
            ),
        },
    }
}
