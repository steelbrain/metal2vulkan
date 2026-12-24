//! What an execution does the same at every stage: loading the case's function, making its
//! resources, binding them through the stage's setters, running the command buffer and reading the
//! selected output. A stage's own part (its pipeline, its pass and its dispatch or draw) is its
//! `execute_*` function's.

use super::function_tables::{make_function_tables, TablePipeline};
use super::*;
use crate::library_module::{ResolvedIntersectionFunctionTableLocation, ResolvedLinkedFunctions};
use objc2_metal::{MTLAccelerationStructure, MTLResource, MTLResourceUsage, MTLSamplerState};

type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type RenderEncoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;

/// One case and what it is executed with.
#[derive(Clone, Copy)]
pub(super) struct Execution<'a> {
    pub(super) context: &'a MetalContext,
    pub(super) case: &'a AuthoredCase,
    pub(super) source: &'a OracleSource<'a>,
    pub(super) resources: &'a LiteralResources,
    /// The declared reflection, for the families read from it (imageblocks, tessellation, depth
    /// and stencil).
    pub(super) reflection: &'a crate::air::reflect::ShaderInterface,
    /// The AIR-layer interface, for slots, argument ids and declared access.
    pub(super) interface: &'a AirInterface,
    pub(super) function_tables: &'a ResolvedLinkedFunctions,
    pub(super) pipelines: &'a BTreeMap<String, NativePipeline>,
}

/// An execution whose library is loaded: its function, the functions linked to it, and the buffers
/// and indirect command buffers the library was made for.
pub(super) struct LoadedCase<'a> {
    execution: Execution<'a>,
    pub(super) library: Library,
    pub(super) function: Function,
    pub(super) linked: MetalLinkedFunctions,
    buffers: Vec<(u32, Buffer)>,
    device_buffer_array_elements: Vec<DeviceBufferArrayElement>,
    indirect_commands: indirect_commands::NativeCommandResources,
    fuel: Option<libraries::FuelStatus>,
}

/// A loaded case with every resource its stage binds, its argument buffers and indirect command
/// buffers encoded.
pub(super) struct MadeCase<'a> {
    loaded: LoadedCase<'a>,
    function_tables: MetalFunctionTables,
    argument_buffer_buffers: Vec<ArgumentBufferBuffer>,
    argument_buffer_textures: Vec<ArgumentBufferTexture>,
    /// Held while the command buffer runs: an argument buffer names them by handle.
    _argument_buffer_samplers: Vec<samplers::Sampler>,
    textures: Vec<(u32, Texture)>,
    texture_arrays: Vec<TextureArray>,
    samplers: Vec<samplers::BoundSampler>,
    acceleration_structures: Vec<(u32, acceleration::AccelerationStructure)>,
}

impl<'a> Execution<'a> {
    pub(super) fn device(self) -> &'a ProtocolObject<dyn MTLDevice> {
        &self.context.device
    }

    /// The case's library and function, with its buffers. `reserved` are the native buffer slots
    /// the stage binds beside them (a vertex function's attribute buffers).
    pub(super) fn load(self, reserved: &[u32]) -> Result<LoadedCase<'a>, MetalRunError> {
        let device = self.device();
        let NativeBuffers {
            mut buffers,
            device_buffer_array_elements,
        } = make_buffers(device, self.resources, self.reflection, self.interface)?;
        shadow_out_of_bounds_targets(device, self.case, self.interface, &mut buffers)?;
        let indirect_commands = make_indirect_commands(device, self.case)?;
        let (library, fuel) = load_producer_library(
            device,
            self.source,
            &indirect_commands,
            self.interface,
            &mut buffers,
            reserved,
        )?;
        let constants = &self.resources.function_constants;
        let entry = NSString::from_str(&self.case.entry);
        let function = make_function(&library, &entry, constants)?;
        let linked = load_linked_functions(device, self.function_tables, constants)?;
        Ok(LoadedCase {
            execution: self,
            library,
            function,
            linked,
            buffers,
            device_buffer_array_elements,
            indirect_commands,
            fuel,
        })
    }

    /// A command buffer and its one encoder of `pass`.
    pub(super) fn render_encoder(
        self,
        pass: &MTLRenderPassDescriptor,
    ) -> Result<(CommandBuffer, RenderEncoder), String> {
        let command_buffer = self.command_buffer()?;
        let encoder = command_buffer
            .renderCommandEncoderWithDescriptor(pass)
            .ok_or_else(|| "renderCommandEncoderWithDescriptor returned nil".to_string())?;
        Ok((command_buffer, encoder))
    }

    pub(super) fn command_buffer(self) -> Result<CommandBuffer, String> {
        self.context
            .queue
            .commandBuffer()
            .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())
    }
}

/// `targets` as `pass`'s color attachments, loaded and stored.
pub(super) fn set_color_attachments(pass: &MTLRenderPassDescriptor, targets: &[(u32, Texture)]) {
    let attachments = pass.colorAttachments();
    for (index, texture) in targets {
        let attachment = unsafe { attachments.objectAtIndexedSubscript(*index as usize) };
        attachment.setTexture(Some(&**texture));
        attachment.setLoadAction(MTLLoadAction::Load);
        attachment.setStoreAction(MTLStoreAction::Store);
    }
}

impl<'a> LoadedCase<'a> {
    /// Every resource the case binds, its function tables made by `pipeline`.
    pub(super) fn make(self, pipeline: TablePipeline<'_>) -> Result<MadeCase<'a>, String> {
        let Execution {
            context,
            case,
            resources,
            interface,
            pipelines,
            ..
        } = self.execution;
        let (device, queue) = (&context.device, &context.queue);
        let (function, buffers) = (&self.function, &self.buffers);
        let commands = &self.indirect_commands.commands;
        let function_tables =
            make_function_tables(pipeline, self.execution.function_tables, &self.linked)?;
        let argument_buffer_buffers = make_argument_buffer_buffers(device, case, resources)?;
        let textures = make_textures(device, queue, resources, interface)?;
        let texture_arrays = make_texture_arrays(device, queue, resources, interface)?;
        let argument_buffer_textures =
            make_argument_buffer_textures(device, queue, resources, interface)?;
        encode_argument_buffer_buffers(
            function,
            case,
            buffers,
            &argument_buffer_buffers,
            interface,
        )?;
        encode_pipeline_templates(
            function,
            buffers,
            &case.pipeline_states,
            interface,
            pipelines,
        )?;
        encode_indirect_commands(function, buffers, commands, interface)?;
        encode_host_commands(case, commands, buffers, pipelines)?;
        encode_argument_buffer_textures(
            function,
            case,
            buffers,
            &argument_buffer_textures,
            interface,
        )?;
        let argument_buffer_samplers =
            encode_argument_buffer_samplers(device, function, case, buffers, interface)?;
        encode_argument_buffer_function_tables(function, buffers, &function_tables, interface)?;
        let samplers = make_samplers(device, case)?;
        let acceleration_structures = make_acceleration_structures(device, queue, case)?;
        Ok(MadeCase {
            loaded: self,
            function_tables,
            argument_buffer_buffers,
            argument_buffer_textures,
            _argument_buffer_samplers: argument_buffer_samplers,
            textures,
            texture_arrays,
            samplers,
            acceleration_structures,
        })
    }
}

impl MadeCase<'_> {
    /// Binds every resource through `slots`, each buffer that has a stride in `strides` with it.
    pub(super) fn bind(
        &self,
        slots: StageSlots<'_>,
        strides: &BTreeMap<u32, u32>,
    ) -> Result<(), String> {
        slots.use_argument_buffer_resources(
            &self.argument_buffer_textures,
            &self.argument_buffer_buffers,
            &self.loaded.indirect_commands.commands,
        );
        for (binding, buffer) in &self.loaded.buffers {
            let offset = shadow_offset(self.loaded.execution.case, *binding);
            slots.buffer(
                buffer,
                offset,
                strides.get(binding).copied(),
                *binding as usize,
            )?;
        }
        for (binding, structure) in &self.acceleration_structures {
            slots.acceleration_structure(structure, *binding as usize)?;
        }
        slots.function_tables(&self.function_tables)?;
        for (binding, texture) in &self.textures {
            slots.texture(texture, *binding as usize);
        }
        for (binding, elements) in &self.texture_arrays {
            for (element, texture) in elements.iter().enumerate() {
                slots.texture(texture, *binding as usize + element);
            }
        }
        for (binding, sampler, clamps) in &self.samplers {
            slots.sampler(sampler, *clamps, *binding as usize);
        }
        Ok(())
    }

    /// Commits `command_buffer`, waits for it and checks what its shader left (its fuel, the
    /// commands it encoded), then executes the case's host-executed indirect commands.
    pub(super) fn run(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        what: &str,
    ) -> Result<(), MetalRunError> {
        let loaded = &mut self.loaded;
        arm_fuel(loaded.fuel.as_mut(), &loaded.buffers);
        commit_and_wait(command_buffer, what)?;
        check_fuel(loaded.fuel.as_ref())?;
        loaded
            .indirect_commands
            .validate_readback()
            .map_err(|error| error.to_string())?;
        let Execution {
            context,
            case,
            pipelines,
            ..
        } = loaded.execution;
        execute_host_commands(
            &context.device,
            &context.queue,
            case,
            &loaded.indirect_commands.commands,
            &loaded.buffers,
            &self.argument_buffer_buffers,
            pipelines,
        )?;
        Ok(())
    }

    /// The case's selected output after its run.
    pub(super) fn output(&self, attachments: OutputAttachments<'_>) -> Result<Vec<u8>, String> {
        selected_output(
            self.loaded.execution.case,
            OutputResources {
                buffers: &self.loaded.buffers,
                device_buffer_array_elements: &self.loaded.device_buffer_array_elements,
                argument_buffer_buffers: &self.argument_buffer_buffers,
                textures: &self.textures,
                texture_arrays: &self.texture_arrays,
                argument_buffer_textures: &self.argument_buffer_textures,
                attachments,
            },
        )
    }
}

/// The encoder a stage's resources are bound on, by stage: Metal has one set of setters a stage.
#[derive(Clone, Copy)]
pub(super) enum StageSlots<'a> {
    Kernel(&'a ProtocolObject<dyn MTLComputeCommandEncoder>),
    Vertex(&'a ProtocolObject<dyn MTLRenderCommandEncoder>),
    Fragment(&'a ProtocolObject<dyn MTLRenderCommandEncoder>),
    Tile(&'a ProtocolObject<dyn MTLRenderCommandEncoder>),
    Object(&'a ProtocolObject<dyn MTLRenderCommandEncoder>),
    Mesh(&'a ProtocolObject<dyn MTLRenderCommandEncoder>),
}

/// Calls the setter `slots`'s stage has for a resource. An `else` value is what a stage without
/// that setter gives.
macro_rules! set {
    ($slots:expr, $arguments:tt, { $($stage:ident: $setter:ident),+ $(,)? } $(else $none:expr)?) => {
        match $slots {
            $(StageSlots::$stage(encoder) => {
                unsafe { encoder.$setter $arguments };
            })+
            $(_ => return $none,)?
        }
    };
}

impl StageSlots<'_> {
    pub(super) fn buffer(
        self,
        buffer: &Buffer,
        offset: usize,
        stride: Option<u32>,
        index: usize,
    ) -> Result<(), String> {
        let Some(stride) = stride else {
            set!(self, (Some(&**buffer), offset, index), {
                Kernel: setBuffer_offset_atIndex,
                Vertex: setVertexBuffer_offset_atIndex,
                Fragment: setFragmentBuffer_offset_atIndex,
                Tile: setTileBuffer_offset_atIndex,
                Object: setObjectBuffer_offset_atIndex,
                Mesh: setMeshBuffer_offset_atIndex,
            });
            return Ok(());
        };
        let stride = stride as usize;
        match self {
            Self::Kernel(encoder) => unsafe {
                encoder.setBuffer_offset_attributeStride_atIndex(buffer, offset, stride, index)
            },
            Self::Vertex(encoder) => unsafe {
                encoder.setVertexBuffer_offset_attributeStride_atIndex(
                    Some(&**buffer),
                    offset,
                    stride,
                    index,
                )
            },
            _ => {
                return Err(format!(
                    "buffer {index} has a stride at a stage without stage inputs"
                ))
            }
        }
        Ok(())
    }

    fn texture(self, texture: &Texture, index: usize) {
        set!(self, (Some(&**texture), index), {
            Kernel: setTexture_atIndex,
            Vertex: setVertexTexture_atIndex,
            Fragment: setFragmentTexture_atIndex,
            Tile: setTileTexture_atIndex,
            Object: setObjectTexture_atIndex,
            Mesh: setMeshTexture_atIndex,
        });
    }

    /// Binds `sampler` at `index`, with the LOD clamps `clamps` where they are `Some`.
    fn sampler(
        self,
        sampler: &ProtocolObject<dyn MTLSamplerState>,
        clamps: Option<(f32, f32)>,
        index: usize,
    ) {
        match clamps {
            None => set!(self, (Some(sampler), index), {
                Kernel: setSamplerState_atIndex,
                Vertex: setVertexSamplerState_atIndex,
                Fragment: setFragmentSamplerState_atIndex,
                Tile: setTileSamplerState_atIndex,
                Object: setObjectSamplerState_atIndex,
                Mesh: setMeshSamplerState_atIndex,
            }),
            Some((min, max)) => set!(self, (Some(sampler), min, max, index), {
                Kernel: setSamplerState_lodMinClamp_lodMaxClamp_atIndex,
                Vertex: setVertexSamplerState_lodMinClamp_lodMaxClamp_atIndex,
                Fragment: setFragmentSamplerState_lodMinClamp_lodMaxClamp_atIndex,
                Tile: setTileSamplerState_lodMinClamp_lodMaxClamp_atIndex,
                Object: setObjectSamplerState_lodMinClamp_lodMaxClamp_atIndex,
                Mesh: setMeshSamplerState_lodMinClamp_lodMaxClamp_atIndex,
            }),
        }
    }

    fn acceleration_structure(
        self,
        structure: &ProtocolObject<dyn MTLAccelerationStructure>,
        index: usize,
    ) -> Result<(), String> {
        set!(self, (Some(structure), index), {
            Kernel: setAccelerationStructure_atBufferIndex,
            Vertex: setVertexAccelerationStructure_atBufferIndex,
            Fragment: setFragmentAccelerationStructure_atBufferIndex,
            Tile: setTileAccelerationStructure_atBufferIndex,
        } else Err("no object or mesh function binds an acceleration structure".into()));
        Ok(())
    }

    /// Binds the tables that have a buffer index of their own; the others are in argument buffers.
    fn function_tables(self, tables: &MetalFunctionTables) -> Result<(), String> {
        let none = || Err("no object or mesh function binds a function table".to_string());
        for (binding, table) in &tables.visible {
            set!(self, (Some(&**table), *binding as usize), {
                Kernel: setVisibleFunctionTable_atBufferIndex,
                Vertex: setVertexVisibleFunctionTable_atBufferIndex,
                Fragment: setFragmentVisibleFunctionTable_atBufferIndex,
                Tile: setTileVisibleFunctionTable_atBufferIndex,
            } else none());
        }
        for (location, table) in &tables.intersection {
            let ResolvedIntersectionFunctionTableLocation::Direct { binding } = location else {
                continue;
            };
            set!(self, (Some(&**table), *binding as usize), {
                Kernel: setIntersectionFunctionTable_atBufferIndex,
                Vertex: setVertexIntersectionFunctionTable_atBufferIndex,
                Fragment: setFragmentIntersectionFunctionTable_atBufferIndex,
                Tile: setTileIntersectionFunctionTable_atBufferIndex,
            } else none());
        }
        Ok(())
    }

    /// Makes the resources argument buffers name resident. Such a resource is reached through a
    /// handle, not through a binding, so Metal does not know the encoder needs it until it is told.
    /// Until then the access is not merely slow, it is invalid: `MTL_SHADER_VALIDATION=1` drops the
    /// write and the case reads back its own authored bytes with a `qualified` status, while the
    /// plain path happens to work. Both are the same bug; only one of them says so.
    ///
    /// `Read | Write` because the manifest's role describes what the *case* does with the
    /// resource, not what the shader does with it -- the same reason [`texture_shader_usage`]
    /// takes the access from AIR rather than from the role.
    fn use_argument_buffer_resources(
        self,
        textures: &[ArgumentBufferTexture],
        buffers: &[ArgumentBufferBuffer],
        commands: &[IndirectCommands],
    ) {
        for resource in argument_buffer_resources(textures, buffers, commands) {
            self.use_resource(resource);
        }
    }

    /// A render encoder also needs the stages that reach the resource.
    fn use_resource(self, resource: &ProtocolObject<dyn MTLResource>) {
        let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
        let (encoder, stages) = match self {
            Self::Kernel(encoder) => return encoder.useResource_usage(resource, usage),
            Self::Vertex(encoder) | Self::Fragment(encoder) => {
                (encoder, MTLRenderStages::Vertex | MTLRenderStages::Fragment)
            }
            Self::Tile(encoder) => (encoder, MTLRenderStages::Tile),
            Self::Object(encoder) => (encoder, MTLRenderStages::Object),
            Self::Mesh(encoder) => (encoder, MTLRenderStages::Mesh),
        };
        encoder.useResource_usage_stages(resource, usage, stages);
    }
}
