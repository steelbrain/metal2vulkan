use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

/// An executor of authored cases: the Metal oracle that qualifies a case, and the Vulkan candidate
/// whose observations are compared against it. The old engine's candidate was retired with the old
/// engine, so a closed authoring-capability census needs every executor to run every row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Executor {
    MetalOracle,
    /// The engine's candidate (`candidate::engine`), which runs the shipping product.
    EngineCandidate,
}

impl Executor {
    pub const ALL: [Self; 2] = [Self::MetalOracle, Self::EngineCandidate];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MetalOracle => "metal_oracle",
            Self::EngineCandidate => "engine_candidate",
        }
    }
}

impl fmt::Display for Executor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Whose limit a [`ToolingRequirement`] records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Limit {
    /// This crate's tooling does not yet express, run, or observe the structure: work to model.
    /// Its rows keep the census open.
    Tooling,
    /// Metal itself cannot build a pipeline for the structure: Apple's compiler fails, as measured
    /// on the reference device, so no Metal answer exists for any tooling to produce. It stops
    /// every executor (no case can be qualified), and its rows are classified and closed without a
    /// reference: the census counts them apart and never as unresolved.
    Metal,
    /// `metal2vulkan-runtime` answers the structure with a typed refusal, or offers no call for it
    /// and the consumer refuses it itself (its README's known gaps): the Metal oracle runs it, the
    /// engine's candidate refuses it, typed, and its rows are classified and closed without a
    /// candidate run, counted apart and never as unresolved. `candidate::tests::runtime_limits`
    /// holds each such requirement: to the refusal, on the test device, where the runtime has a
    /// call for the shape, and else to the runtime publishing none. The day the runtime builds the
    /// shape that test fails, and the limit becomes [`Limit::Candidate`] until the candidate maps
    /// it.
    Runtime,
    /// The runtime builds the structure and the engine's candidate does not map it: the Metal
    /// oracle runs it, its cases stay Metal-qualified, the candidate refuses them, typed, and
    /// their rows are closed: work for this crate that keeps no case from being written. No
    /// source's structure raises one, so no census row carries it.
    Candidate,
}

impl Limit {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tooling => "tooling",
            Self::Metal => "metal",
            Self::Runtime => "runtime",
            Self::Candidate => "candidate",
        }
    }
}

impl fmt::Display for Limit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Every executor (the requirement leaves no case to author, or none to observe).
const AUTHORING: &[Executor] = &Executor::ALL;
const ENGINE: &[Executor] = &[Executor::EngineCandidate];

/// [`ToolingRequirement`] of its rows, each a variant, its stored name, the executors it stops and
/// whose [`Limit`] it is.
macro_rules! requirements {
    ($($(#[$doc:meta])* $variant:ident = $name:literal, $stops:ident, $limit:ident;)*) => {
        /// A concrete gap between harvested AIR structure and the authored execution contract.
        ///
        /// This is the shared vocabulary for classification, schema/executor capability checks,
        /// cached census rows, and focused audits. Keeping it typed prevents one component from
        /// silently inventing a requirement name that another component cannot select or resolve.
        /// Each requirement names the executors it stops ([`ToolingRequirement::stops`]): an
        /// authoring requirement (no case can express or observe the structure) stops both, and an
        /// executor requirement only the executor that does not implement the family. Each also
        /// names whose [`Limit`] it is ([`ToolingRequirement::limit`]).
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        pub enum ToolingRequirement {
            $($(#[$doc])* #[serde(rename = $name)] $variant,)*
        }

        impl ToolingRequirement {
            pub const ALL: [Self; [$($name),*].len()] = [$(Self::$variant),*];

            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)*
                }
            }

            /// The executors this requirement stops: every one, where no case can express or
            /// observe the structure or Metal cannot build its pipeline, so no candidate has a
            /// reference to be compared with; or the engine's candidate, where the Metal oracle
            /// runs it and the runtime refuses it, or the candidate (`candidate::engine`) maps no
            /// case of it. Each row's own documentation says which.
            pub const fn stops(self) -> &'static [Executor] {
                match self {
                    $(Self::$variant => $stops,)*
                }
            }

            /// Whose limit this requirement records.
            pub const fn limit(self) -> Limit {
                match self {
                    $(Self::$variant => Limit::$limit,)*
                }
            }
        }
    };
}

requirements! {
    FunctionConstantLiteral = "function_constant_literal", AUTHORING, Tooling;
    VertexAttributeLiteral = "vertex_attribute_literal", AUTHORING, Tooling;
    TessellationAttributeLiteral = "tessellation_attribute_literal", AUTHORING, Tooling;
    TessellationSystemInputLiteral = "tessellation_system_input_literal", AUTHORING, Tooling;
    FragmentImageblockMemberLiteral = "fragment_imageblock_member_literal", AUTHORING, Tooling;
    KernelStageInputLiteral = "kernel_stage_input_literal", AUTHORING, Tooling;
    StorageTextureFormatLiteral = "storage_texture_format_literal", AUTHORING, Tooling;
    ImplicitImageblockLiteral = "implicit_imageblock_literal", AUTHORING, Tooling;
    IndirectCommandBuffer = "indirect_command_buffer", AUTHORING, Tooling;
    VertexSideEffectObservation = "vertex_side_effect_observation", AUTHORING, Tooling;
    FragmentVaryingObservationType = "fragment_varying_observation_type", AUTHORING, Tooling;
    FragmentOutputObservationType = "fragment_output_observation_type", AUTHORING, Tooling;
    /// An intersection-function table held in an argument buffer.
    ArgumentBufferIntersectionFunctionTable = "argument_buffer_intersection_function_table", ENGINE, Tooling;
    /// An intersection-function table entry that links an intersection function.
    LinkedIntersectionFunction = "linked_intersection_function", ENGINE, Runtime;
    /// A device-buffer array bound to a vertex or fragment function.
    RenderDeviceBufferArray = "render_device_buffer_array", ENGINE, Tooling;
    /// An acceleration structure or intersection-function table bound to a vertex or fragment
    /// function.
    RenderAccelerationStructure = "render_acceleration_structure", ENGINE, Tooling;
    /// A depth/stencil attachment of a vertex case.
    VertexDepthStencilAttachment = "vertex_depth_stencil_attachment", ENGINE, Tooling;
    /// Render targets of a rasterization-disabled vertex case.
    RasterizationDisabledRenderTarget = "rasterization_disabled_render_target", ENGINE, Tooling;
    /// A coordinate-mapping call reads its rasterization-rate map from somewhere other than
    /// offset 0 of an entry buffer parameter (`executor_contract::rate_map`): the
    /// `rasterization_rate_map` literal places a map only there, so the map stays authored bytes,
    /// which the engine's module decodes as this crate's parameter data.
    RasterizationRateMapPlacement = "rasterization_rate_map_placement", ENGINE, Tooling;
    /// A compute kernel that samples a texture at an implicit level with a positive (or NaN)
    /// constant or run-time `min_lod_clamp`, in a form measured to crash Apple's compiler service
    /// building its compute pipeline (`executor_contract::min_lod_clamp`), so no Metal reference
    /// exists for it ([`Limit::Metal`]).
    KernelMinLodClamp = "kernel_min_lod_clamp", AUTHORING, Metal;
    /// A stage of a mesh render pipeline that its row or case needs and nothing supplies
    /// (`executor_contract::mesh`): the mesh stage of an object function whose payload the
    /// generated launch observer cannot read, the object stage of a mesh function whose payload no
    /// generated object function writes, or a row's fragment stage where its mesh function's
    /// observable effect is its rasterized output. A case supplies one by naming a partner of its
    /// own module (`MeshDraw`, whose rasterizing draw must name its fragment function), or by
    /// stating the observation or object launch whose generated stages take the partners' places
    /// (`companion::MeshStages`).
    MeshCompanion = "mesh_companion", AUTHORING, Tooling;
    /// A case gives a 32-bit float depth image a depth outside `[0, 1]`
    /// (`executor_contract::depth_range`): a `Depth32Float` texture's texels (a texture-array
    /// element's or an argument buffer's texture's among them) or a depth attachment's initial
    /// depth holds a NaN, a negative value other than `-0.0`, or a value above 1.0, which Metal's
    /// texel keeps. The runtime's upload of a 32-bit float depth leaves such a value the device's
    /// on every device (`metal2vulkan_runtime::Texture::FLOAT_DEPTH_UPLOAD_NOTE`: Vulkan defines no
    /// copy of one into a depth aspect without `VK_EXT_depth_range_unrestricted`, which it does not
    /// enable), and a draw writes depths clamped to the viewport's `[0, 1]`: no call of the runtime
    /// puts such a value where Metal holds it on every device, so the limit is the runtime's
    /// ([`Limit::Runtime`]) and the engine's candidate does not run the case. The case checker
    /// raises it from the case's literals on every device (`executor_contract::case_requirements`),
    /// never a source's structure, so no census row carries it. The Metal oracle runs it, so a case
    /// of it stays Metal-qualified ([`Self::qualifies_on_metal`]).
    DepthOutsideUnitRange = "depth_outside_unit_range", ENGINE, Runtime;
    /// An object or mesh function that declares a `[[threadgroup(n)]]` argument (its reflected
    /// threadgroup buffer, `executor_contract::mesh::mesh_threadgroup_memory_requirement`), its
    /// row or case: the runtime refuses the mesh render pipeline state of such a function at its
    /// creation on every device (`Device::new_mesh_render_pipeline_state`'s
    /// `metal2vulkan_runtime::Gap::RenderPipeline`), as the known gap its README states: "An
    /// object or mesh function with a `[[threadgroup(n)]]` argument is refused at the creation
    /// (`Gap::RenderPipeline`), as `setObjectThreadgroupMemoryLength:atIndex:` and its mesh form
    /// are not built". That sentence is its guard, and a lavapipe device test holds the refusal
    /// (`candidate::tests::engine_mesh`). So the limit is the runtime's ([`Limit::Runtime`]) and
    /// the engine's candidate does not run the case. The Metal oracle draws it, setting an object
    /// function's lengths (`setObjectThreadgroupMemoryLength:atIndex:`), so a case of it stays
    /// Metal-qualified ([`Self::qualifies_on_metal`]), and the authored compile census still
    /// compiles its pipeline as the translator compiles it (`engine::prepare_compile`). Every
    /// other object or mesh case the engine's candidate draws through the runtime
    /// (`platform::runtime_mesh`).
    MeshThreadgroupMemory = "mesh_threadgroup_memory", ENGINE, Runtime;
    /// An indexed draw that reads past its index buffer: a case's out-of-bounds target of a draw's
    /// index buffer (`executor_contract::case_requirements`). The runtime refuses a draw whose
    /// indices run past the buffer, as Metal's validation stops it
    /// (`metal2vulkan_runtime::Refusal::IndexBufferOffset`, a refusal its README states, which is
    /// its guard), so the limit is the runtime's ([`Limit::Runtime`]) and the engine's candidate
    /// does not run the case. The case checker raises it from the case's literals, never a
    /// source's structure, so no census row carries it. The Metal oracle draws it, so a case of it
    /// stays Metal-qualified ([`Self::qualifies_on_metal`]).
    IndexBufferPastEnd = "index_buffer_past_end", ENGINE, Runtime;
    /// A 64-bit texture atomic its module calls (`executor_contract::unsupported_air_requirements`):
    /// an `atomic_min` or `atomic_max` on a Metal `ulong` texture, an Apple8-family feature (Metal's
    /// feature set tables: "GPU devices in the Apple8 family support 64-bit atomic minimum and
    /// maximum using ulong, on both buffers and textures, only on macOS"). The translator refuses
    /// it on every device as `Unsupported{ImageAtomics}`, not implemented (its one exact form is a
    /// 64-bit image atomic, `shaderImageInt64Atomics`, which the runtime enables on no device), a
    /// known gap the runtime's README states, which is its guard: the limit
    /// is the runtime's ([`Limit::Runtime`]) and the engine's candidate does not run the case. The
    /// Metal oracle runs it, so a case of it stays Metal-qualified ([`Self::qualifies_on_metal`]).
    UlongTextureAtomic = "ulong_texture_atomic", ENGINE, Runtime;
    /// A depth/stencil attachment of both aspects (`executor_contract::case_requirements`), which
    /// the Metal oracle makes as Metal's separate `Depth32Float` and `Stencil8` textures, both
    /// attached to one pass: plain Metal on every Mac. The runtime does not build that form yet: it
    /// renders into no separate depth and stencil textures in one pass
    /// (`metal2vulkan_runtime::Gap::RenderPass` of `DepthStencilViews`, and its pipeline state
    /// `Gap::RenderPipeline` of `DepthStencilFormats`, known gaps its README states, which are its
    /// guard), so the limit is the runtime's ([`Limit::Runtime`]) and the engine's candidate does
    /// not run the case. The case checker raises it from the case's literals, never a source's
    /// structure, so no census row carries it. The Metal oracle draws it, so a case of it stays
    /// Metal-qualified ([`Self::qualifies_on_metal`]).
    SeparateDepthStencil = "separate_depth_stencil", ENGINE, Runtime;
    /// A compute kernel's implicit imageblock, a tile pass's coverage of it
    /// (`ImageblockResource::implicit_coverage`, `executor_contract::case_requirements`): the
    /// runtime builds no tile function, a known gap its README states. An explicit imageblock is
    /// none: the run sets its size (`ComputeCommandEncoder::set_imageblock_size`).
    KernelImageblock = "kernel_imageblock", ENGINE, Runtime;
    /// A fragment function's imageblock, the case's cells of it
    /// (`executor_contract::case_requirements`). The runtime refuses a fragment function with an
    /// `[[imageblock_data]]` input or output at creation on every device (`Error::Translation`
    /// naming `Imageblocks`, `NotImplemented`), a known gap its README states, which is its guard.
    FragmentImageblock = "fragment_imageblock", ENGINE, Runtime;
    /// A sparse texture a case binds (`executor_contract::case_requirements`). The runtime makes
    /// no sparse texture: its texture descriptor has no sparse form, so no call of it makes one.
    SparseTexture = "sparse_texture", ENGINE, Runtime;
    /// An acceleration structure or an intersection-function table bound to a compute kernel
    /// (`executor_contract::case_requirements`; a render function's is
    /// [`Self::RenderAccelerationStructure`]). The runtime makes no acceleration structure, and its
    /// compute encoder binds neither, so no call of it runs such a kernel.
    KernelAccelerationStructure = "kernel_acceleration_structure", ENGINE, Runtime;
    /// A rasterization-rate map (`executor_contract::case_requirements`): a render pass's, or one
    /// whose parameter data a buffer or an argument buffer's buffer holds. The runtime makes no
    /// rate map, and its render pass descriptor has no field for one, so no call of it makes one.
    RasterizationRateMap = "rasterization_rate_map", ENGINE, Runtime;
    /// An indirect command buffer of compute commands a case holds
    /// (`executor_contract::case_requirements`). The runtime makes none:
    /// `Device::new_indirect_command_buffer` makes render draws alone
    /// (`metal2vulkan_runtime::Gap::IndirectCommandBuffers` of `IndirectCommandsKind::CommandTypes`
    /// for a dispatch), a known gap its README states, which is its guard. A compute pipeline
    /// state made for indirect command buffers is made, and dispatches.
    IndirectComputeCommands = "indirect_compute_commands", ENGINE, Runtime;
    /// An indirect command buffer of render commands whose descriptor allows mesh draws, of
    /// threadgroups or threads (`executor_contract::case_requirements`). The runtime makes none
    /// (`metal2vulkan_runtime::Gap::IndirectCommandBuffers` of
    /// `IndirectCommandsKind::CommandTypes`), a known gap its README states, which is its guard.
    IndirectMeshDraws = "indirect_mesh_draws", ENGINE, Runtime;
    /// An indirect command buffer of render commands whose descriptor allows no mesh draw
    /// (`executor_contract::case_requirements`): plain, indexed, patch or indexed patch draws, with
    /// their own pipeline state and buffers or the encoder's, encoded by a function or by the
    /// host. The runtime makes it; the engine's candidate maps no case's indirect command buffer
    /// ([`Limit::Candidate`]).
    IndirectRenderCommands = "indirect_render_commands", ENGINE, Candidate;
    /// A render or compute pipeline state an argument buffer holds
    /// (`executor_contract::case_requirements`, the case's `pipeline_states`). The runtime's
    /// pipeline states answer no `gpuResourceID`, so no call of it gives the word a program writes
    /// into an argument buffer's pipeline-state field, and a function that sets a command's
    /// pipeline state from one is the translator's refusal
    /// (`Unsupported{GpuEncodedIndirectCommands, NotImplemented}`).
    ArgumentBufferPipelineState = "argument_buffer_pipeline_state", ENGINE, Runtime;
    /// A texture a case binds at a texture slot its function samples through a bicubic constexpr
    /// sampler, of a pixel format the runtime has no bicubic treatment for
    /// (`executor_contract::bicubic_texels`): `metal2vulkan::metal::format::bicubic_texels_word`
    /// is `None` for it (a format of 8-bit sRGB codes, such as `RGBA8Unorm_sRGB`, or of no
    /// measured family). Metal samples it; the runtime refuses the dispatch or draw that binds it
    /// (`metal2vulkan_runtime::Gap::BicubicTexels`, naming the slot and the format, a known gap its
    /// README states), so the limit is the runtime's ([`Limit::Runtime`]) and the engine's
    /// candidate does not run the case. A device test holds the refusal both ways on lavapipe:
    /// `metal2vulkan-runtime`'s `tests::bicubic` (`every_device_pushes_each_bicubic_slots_format_treatment`)
    /// dispatches the bicubic kernel with six formats' words bound and is refused at an
    /// `RGBA8Unorm_sRGB` texture, and the conformance ledger's `bicubic-texel-classes` row records
    /// the refusal of its `rgba8unorm-srgb` dispatch. The case checker raises it from the case's
    /// literals (the bound format) against the source's structure, so no census row carries it.
    /// The Metal oracle runs it, so a case of it stays Metal-qualified
    /// ([`Self::qualifies_on_metal`]).
    BicubicTexels = "bicubic_texels", ENGINE, Runtime;
    /// A texture or sampler handle a function loads from a buffer argument that binds no argument
    /// buffer (`air.buffer` with no `air.indirect_buffer` layout: a `void *` or plain-data buffer read
    /// as a struct of handles) by a load no case places (`executor_contract::layoutless_handles`):
    /// at an offset that is not a constant (an array of handles indexed at run time, which no
    /// Metal record covers yet), through a pointer itself loaded from memory (a buffer nested in
    /// the bound one), through thread memory that buffer's bytes were copied or stored into, or in
    /// code the trace does not follow (a function the module only declares that is no
    /// visible-function reference and no runtime routine, passed a pointer into that buffer). A
    /// case places a handle there as the 8 bytes of its resource ID at a byte offset of the bound
    /// buffer (`argument_buffer_textures`, `argument_buffer_samplers` naming the buffer), which
    /// each executor writes into the buffer's bytes; a handle the entry, a function it defines, or
    /// a linked function it calls (a visible-function reference or a table's entry) loads from the
    /// bound buffer's own bytes at a constant offset is placed. Classification and the checker
    /// raise it from the same text, and no case of it is authored: both executors stop.
    LayoutlessBufferHandle = "layoutless_buffer_handle", AUTHORING, Tooling;
}

impl ToolingRequirement {
    /// Whether a case carrying this requirement is still a case to keep: the Metal oracle runs it
    /// and its observation is evidence for a candidate that runs the family again, so the checker
    /// accepts it with no candidate (`executor_contract::evidence_gap`), and the engine's candidate
    /// refuses it, typed. Exactly the runtime's limits and the candidate's own
    /// ([`Limit::Runtime`], [`Limit::Candidate`]): their cases are qualified on Metal.
    pub const fn qualifies_on_metal(self) -> bool {
        matches!(self.limit(), Limit::Runtime | Limit::Candidate)
    }

    /// Whether this requirement stops `executor`.
    pub fn stops_executor(self, executor: Executor) -> bool {
        self.stops().contains(&executor)
    }

    /// Whether a row carrying this requirement keeps the authoring-capability census open: it is
    /// a tooling gap ([`Limit::Tooling`]), and every requirement stops an executor the census
    /// closes on. A [`Limit::Metal`] requirement closes its row without a reference: no tooling
    /// can give Metal an answer its compiler cannot build. A [`Limit::Runtime`] requirement closes
    /// its row without a candidate run: the product refuses the structure, typed. So does a
    /// [`Limit::Candidate`] one: the case can be written, and Metal's answer stored.
    pub fn blocks_closure(self) -> bool {
        self.limit() == Limit::Tooling
    }

    /// The requirements of `requirements` that stop `executor`.
    pub fn stopping(
        requirements: impl IntoIterator<Item = Self>,
        executor: Executor,
    ) -> std::collections::BTreeSet<Self> {
        requirements
            .into_iter()
            .filter(|requirement| requirement.stops_executor(executor))
            .collect()
    }
}

impl FromStr for ToolingRequirement {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|requirement| requirement.as_str() == value)
            .ok_or_else(|| format!("unknown tooling requirement {value:?}"))
    }
}

impl fmt::Display for ToolingRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// An effect both executors run exactly but no declared observation can capture.
///
/// Descriptive, never blocking: it is persisted and reported beside [`ToolingRequirement`], never
/// in it. A row carrying one is authorable, and its cases evidence the shader's other outputs only.
/// No report may count the semantics of an unobserved effect as verified: symbol coverage leaves
/// its calls out, and the authoring census prints each effect with [`UnobservedEffect::reason`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnobservedEffect {
    /// The commands a shader encodes into an indirect command buffer. Both executors supply the
    /// buffer under one descriptor policy and fail a run whose encoding faulted, but Metal has no
    /// host readback of encoded commands (its indirect command objects expose setters only). The
    /// one observation is executing the commands, which a case does and a fact of the source alone
    /// cannot claim.
    IndirectCommandContents,
}

impl UnobservedEffect {
    pub const ALL: [Self; 1] = [Self::IndirectCommandContents];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IndirectCommandContents => "indirect_command_contents",
        }
    }

    /// Why the effect is not observed and what evidence is owed, for reports.
    pub const fn reason(self) -> &'static str {
        match self {
            Self::IndirectCommandContents => {
                "ICB contents unobserved: no Metal readback of encoded commands; only a case \
                 that executes them observes them"
            }
        }
    }
}

impl FromStr for UnobservedEffect {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|effect| effect.as_str() == value)
            .ok_or_else(|| format!("unknown unobserved effect {value:?}"))
    }
}

impl fmt::Display for UnobservedEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_and_json_use_the_same_stable_requirement_name() {
        for requirement in ToolingRequirement::ALL {
            assert_eq!(
                serde_json::to_string(&requirement).unwrap(),
                format!("\"{requirement}\"")
            );
            assert_eq!(requirement.to_string().parse(), Ok(requirement));
        }
        for effect in UnobservedEffect::ALL {
            assert_eq!(
                serde_json::to_string(&effect).unwrap(),
                format!("\"{effect}\"")
            );
            assert_eq!(effect.to_string().parse(), Ok(effect));
            assert!(ToolingRequirement::ALL
                .iter()
                .all(|requirement| requirement.as_str() != effect.as_str()));
        }
    }

    /// Every requirement stops some executor, and an executor's name is as stable as a
    /// requirement's. A requirement that stops the Metal oracle stops every executor: when Metal
    /// cannot run a case, no candidate has an observation to be compared with. Only a tooling gap
    /// keeps the census open; the runtime's limit and the candidate's stop the candidate alone.
    #[test]
    fn every_requirement_stops_an_executor_and_a_metal_stop_is_an_authoring_stop() {
        for requirement in ToolingRequirement::ALL {
            let stops = requirement.stops();
            assert!(!stops.is_empty(), "{requirement}");
            assert!(
                stops.windows(2).all(|pair| pair[0] < pair[1]),
                "{requirement}"
            );
            if requirement.stops_executor(Executor::MetalOracle) {
                assert_eq!(stops, Executor::ALL, "{requirement}");
            }
            // Metal's own limit stops every executor and closes its row; every tooling gap keeps
            // the census open.
            match requirement.limit() {
                Limit::Metal => {
                    assert_eq!(stops, Executor::ALL, "{requirement}");
                    assert!(!requirement.blocks_closure(), "{requirement}");
                }
                Limit::Runtime | Limit::Candidate => {
                    assert_eq!(stops, [Executor::EngineCandidate], "{requirement}");
                    assert!(requirement.qualifies_on_metal(), "{requirement}");
                    assert!(!requirement.blocks_closure(), "{requirement}");
                }
                Limit::Tooling => assert!(requirement.blocks_closure(), "{requirement}"),
            }
        }
        for executor in Executor::ALL {
            assert_eq!(
                serde_json::to_string(&executor).unwrap(),
                format!("\"{executor}\"")
            );
        }
        // The old engine's candidate and the requirements that stopped only it are retired: neither
        // name parses.
        assert!(serde_json::from_str::<Executor>("\"old_engine_candidate\"").is_err());
        // So are the texture-buffer requirements: the runtime makes texture buffers, bound and in
        // argument buffers, and the engine's candidate runs them; a render function's function
        // tables and the two dynamic strides, which it runs too; and the four shapes of an
        // indirect command buffer of render commands, which are one, the runtime making them all.
        let retired = [
            "mesh_render_pipeline",
            "static_sampler_pixel_address",
            "tile_grid",
            "ulong_texture",
            "texture_buffer",
            "texture_buffer_member",
            "texture_buffer_literal",
            "render_function_table",
            "dynamic_stage_in_stride",
            "dynamic_vertex_stride",
            "indirect_draw_types",
            "indirect_command_inheritance",
            "host_encoded_indirect_commands",
            "indirect_indexed_draws",
        ];
        for retired in retired {
            assert!(retired.parse::<ToolingRequirement>().is_err(), "{retired}");
        }
    }
}
