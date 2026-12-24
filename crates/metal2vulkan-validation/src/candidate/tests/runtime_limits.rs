//! Every requirement whose limit is the runtime's ([`Limit::Runtime`]) names a shape the runtime
//! does not build, and its cases are skipped for it. These tests hold each to that: the day the
//! runtime builds one, the requirement here says so.

use crate::requirement::{Limit, ToolingRequirement};

/// What holds that the runtime does not build a requirement's shape.
enum Held {
    /// [`refused`] asks the runtime for the shape on the test device.
    Asked,
    /// The runtime publishes no type or method whose name holds the text: there is no call to ask.
    Unpublished(&'static str),
    /// The shape is no work to build: the function named, of the file named under the repository's
    /// `crates`, holds what the runtime answers it.
    Test(&'static str, &'static str),
}

/// What holds `requirement`, or `None` where the limit is not the runtime's.
fn held(requirement: ToolingRequirement) -> Option<Held> {
    use ToolingRequirement as R;
    if requirement.limit() != Limit::Runtime {
        return None;
    }
    Some(match requirement {
        R::UlongTextureAtomic
        | R::SeparateDepthStencil
        | R::KernelImageblock
        | R::FragmentImageblock
        | R::KernelAccelerationStructure
        | R::IndirectComputeCommands
        | R::IndirectMeshDraws => Held::Asked,
        R::SparseTexture => Held::Unpublished("sparse"),
        R::RasterizationRateMap => Held::Unpublished("ratemap"),
        R::LinkedIntersectionFunction => Held::Unpublished("intersectionfunction"),
        R::ArgumentBufferPipelineState => Held::Unpublished("pipelinestate::gpuresourceid"),
        // Metal's own validation stops the draw.
        R::IndexBufferPastEnd => Held::Test(
            "metal2vulkan-runtime/src/tests/draw.rs",
            "every_device_refuses_the_draws_it_does_not_build",
        ),
        // The format's treatment decides the requirement and the refusal both.
        R::BicubicTexels => Held::Test(
            "metal2vulkan-runtime/src/tests/bicubic.rs",
            "every_device_pushes_each_bicubic_slots_format_treatment",
        ),
        R::MeshThreadgroupMemory => Held::Test(
            "metal2vulkan-validation/src/candidate/tests/engine_mesh.rs",
            "an_object_function_s_threadgroup_memory_is_the_runtime_s_refusal",
        ),
        // The limit is a static note, which the runtime publishes with the depth upload.
        R::DepthOutsideUnitRange => {
            let _note = metal2vulkan_runtime::Texture::FLOAT_DEPTH_UPLOAD_NOTE;
            return None;
        }
        other => panic!("{other}: nothing holds that the runtime does not build it"),
    })
}

/// The runtime publishes nothing for a shape said to have no call (its public surface is
/// `metal2vulkan`'s `api_signatures` table, which that crate's own test holds to the sources), and
/// each test another shape rests on is there.
#[test]
fn the_runtime_offers_no_call_for_what_it_is_said_not_to_build() {
    let crates = metal2vulkan_devtools::workspace_dir().join("crates");
    let read = |file: &str| std::fs::read_to_string(crates.join(file)).unwrap();
    let table = read("metal2vulkan/tests/api_signatures.tsv");
    let published: Vec<(&str, String)> = table
        .lines()
        .filter_map(|line| {
            let mut fields = line.split('\t');
            let (kind, key) = (fields.next()?, fields.next()?);
            let item = key.strip_prefix("metal2vulkan-runtime::")?;
            matches!(kind, "struct" | "enum" | "trait" | "method")
                .then(|| (item, item.replace('_', "").to_lowercase()))
        })
        .collect();
    // The search finds what is published.
    assert!(published
        .iter()
        .any(|(_, name)| name.contains("texture::gpuresourceid")));
    for requirement in ToolingRequirement::ALL {
        match held(requirement) {
            Some(Held::Unpublished(text)) => {
                let found: Vec<&str> = (published.iter())
                    .filter(|(_, name)| name.contains(text))
                    .map(|&(item, _)| item)
                    .collect();
                assert!(found.is_empty(), "{requirement}: the runtime has {found:?}");
            }
            Some(Held::Test(file, name)) => assert!(
                read(file).contains(&format!("fn {name}(")),
                "{requirement}: {file} has no {name}"
            ),
            Some(Held::Asked) | None => {}
        }
    }
}

/// Each shape the runtime has a call for gets its typed refusal on the test device, and a state and
/// an indirect command buffer without one are made.
#[cfg(all(any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
#[test]
fn the_runtime_refuses_each_shape_it_is_said_not_to_build() {
    crate::candidate::platform::on_runtime_device(crate::gpu::TEST_DEVICE, |device| {
        asked::made(device);
        let wrong: Vec<String> = ToolingRequirement::ALL
            .into_iter()
            .filter(|&requirement| matches!(held(requirement), Some(Held::Asked)))
            .filter_map(|requirement| asked::refused(requirement, device).err())
            .collect();
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    })
    .unwrap();
}

#[cfg(all(any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
mod asked {
    use crate::requirement::ToolingRequirement;
    use metal2vulkan::library::Library;
    use metal2vulkan::metal::PixelFormat;
    use metal2vulkan::pipeline::{
        ComputePipelineDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
    };
    use metal2vulkan_runtime::{Device, IndirectCommandBufferDescriptor, IndirectCommandType};

    /// `entry` of the public fixture `file`.
    fn function(file: &str, entry: &str) -> StageSource {
        let path = metal2vulkan_devtools::fixtures_dir().join(file);
        let air = metal2vulkan_devtools::llvm_assemble(&path);
        let library = Library::from_air(&air).unwrap();
        StageSource::Function(FunctionDescriptor::new(library.function(entry).unwrap()))
    }

    /// What `device` answers a compute pipeline state of `entry` of `file`: nothing, or its error.
    fn compute(device: &Device, file: &str, entry: &str) -> Option<String> {
        let descriptor = ComputePipelineDescriptor::new(function(file, entry));
        let made = device.new_compute_pipeline_state(&descriptor, |_| Ok(Vec::new()));
        made.err().map(|error| format!("{error:?}"))
    }

    /// What `device` answers a render pipeline state that covers its target through `fragment`, or
    /// through no fragment function, with a depth attachment and, where `stencil`, a stencil one
    /// beside it.
    fn render(device: &Device, fragment: Option<StageSource>, stencil: bool) -> Option<String> {
        let vertex = function("examples/heap_draws.ll", "cover_vertex");
        let mut descriptor = RenderPipelineDescriptor::new(vertex);
        descriptor.fragment = fragment;
        descriptor.depth_format = Some(PixelFormat::Depth32Float);
        descriptor.stencil_format = stencil.then_some(PixelFormat::Stencil8);
        let made = device.new_render_pipeline_state(&descriptor, |_| Ok(Vec::new()));
        made.err().map(|error| format!("{error:?}"))
    }

    /// What `device` answers an indirect command buffer of one command of `types`.
    fn commands(device: &Device, types: IndirectCommandType) -> Option<String> {
        let mut descriptor = IndirectCommandBufferDescriptor::new();
        descriptor.command_types = types;
        let made = device.new_indirect_command_buffer(&descriptor, 1);
        made.err().map(|error| format!("{error:?}"))
    }

    /// Whether `device` refuses `requirement`'s shape by the words its error names; `Err` with
    /// what it answers instead.
    pub(super) fn refused(requirement: ToolingRequirement, device: &Device) -> Result<(), String> {
        use ToolingRequirement as R;
        let (answered, words) = match requirement {
            R::UlongTextureAtomic => (
                compute(device, "engine/unk_ulong_atomics.ll", "unk_ulong_atomics"),
                "ImageAtomics",
            ),
            R::KernelImageblock => (
                compute(
                    device,
                    "kernel_imageblock_extent.ll",
                    "kernel_imageblock_extent",
                ),
                "TileAttachments",
            ),
            R::KernelAccelerationStructure => (
                compute(
                    device,
                    "kernel_instance_as_intersect.ll",
                    "instance_as_intersect",
                ),
                "RayTracing",
            ),
            R::FragmentImageblock => {
                let file = "engine/k10ex_imageblock_read.ll";
                let fragment = function(file, "k10ex_imageblock_read");
                (render(device, Some(fragment), false), "Imageblocks")
            }
            R::SeparateDepthStencil => (render(device, None, true), "DepthStencilFormats"),
            R::IndirectComputeCommands => (
                commands(device, IndirectCommandType::CONCURRENT_DISPATCH),
                "CommandTypes",
            ),
            R::IndirectMeshDraws => (
                commands(device, IndirectCommandType::DRAW_MESH_THREADS),
                "CommandTypes",
            ),
            other => panic!("{other}: no call asks for it"),
        };
        match answered {
            Some(error) if error.contains(words) => Ok(()),
            Some(error) => Err(format!("{requirement}: {error}")),
            None => Err(format!(
                "{requirement}: the runtime builds it: the limit is the candidate's"
            )),
        }
    }

    /// Hold `device` to making what [`refused`] asks for without the refused shape.
    pub(super) fn made(device: &Device) {
        assert_eq!(render(device, None, false), None);
        assert_eq!(commands(device, IndirectCommandType::DRAW), None);
    }
}
