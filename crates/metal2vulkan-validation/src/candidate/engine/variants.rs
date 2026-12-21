//! The kernel a case's dispatch runs, compiled as the runtime compiles it.
//!
//! The runtime's state (`Compiled::of` in `metal2vulkan-runtime`) asks the translator whether a
//! kernel observes its threadgroup partition (`Device::kernel_observes_partition`). One that does
//! not, whose partial-threadgroups variant lowers, runs that variant alone: every direct
//! dispatch, of a whole grid or a ragged one, runs it in workgroups of `GRID_TILE_THREADS`
//! threads (its grid's tiles, or an image-only kernel's square workgroups or tiles), and the
//! state makes no plain module. Any other kernel runs a grid that is a whole number of
//! threadgroups on its plain module, and a `dispatchThreads` grid that is not on its
//! partial-threadgroups variant ([`KernelGrid`]). A workgroup with a partial simdgroup, which the
//! module's flattened simd tier cannot run, runs on the module's emulated-simdgroups form
//! ([`compile_kernel`]), as the runtime's encoder chooses the module a dispatch runs. The
//! authored compile census compiles a kernel so (`acceptance::PipelineRequest::Kernel`), and a
//! render or mesh pipeline as `Device::compile_render_pipeline` and
//! `Device::compile_mesh_pipeline` compile it. Everything here is device-free.
//!
//! Every lowering of a kernel takes the inputs the state makes it under ([`compile_kernel`]): its
//! descriptor's (`ComputePipelineDescriptor::lowering_inputs`), its constant-space arguments read
//! through uniform buffers where the profile binds them so
//! (`LoweringInputs::uniform_constant_buffers`), narrowed to the stage-input attributes it reads
//! (`Device::kernel_inputs_read`). Not covered: the inputs the runtime adds for a dispatch's
//! bindings, at which the state lowers a variant of its kernel. Each is decided from objects that
//! dispatch binds, which the census does not make: a texture's form on the device, a buffer's
//! address and the length of its memory. They stay at the defaults a state is made with:
//! - `srgb_storage`: texture slots the kernel writes and does not read, bound to an 8-bit sRGB
//!   texture's UNORM twin;
//! - `word_bound_buffers`: buffer slots bound at a multiple of 4 below their argument's alignment;
//! - `chroma_pairs` and `chroma_handles`: 4:2:2 textures at its slots or through handles;
//! - `two_plane_slots` and `two_plane_handles`: textures Metal holds in two planes;
//! - `xr_srgb_slots` and `xr_srgb_handles`: `BGR10_XR_sRGB` textures;
//! - `storage_constant_buffers`: constant-space slots bound where no uniform range holds them (a
//!   buffer whose range passes `maxUniformBufferRange` or whose memory's length is not a multiple
//!   of `CONSTANT_COPY_ALIGNMENT`, a `setBytes` copy past that range).
//!
//! Nor is the runtime's own half of the constant-buffer decision, its set 1's fit
//! (`Capabilities::constant_views`, `state_inputs`).

use metal2vulkan::device::Device;
use metal2vulkan::error::{Error, Feature};
use metal2vulkan::library::CompiledFunction;
use metal2vulkan::pipeline::{
    ComputePipeline, ComputePipelineDescriptor, FunctionDescriptor, KernelVariant, LoweringInputs,
    RuntimeFact, StageEntries, StageInputDescriptor, StageSource, GRID_TILE_THREADS,
};
use metal2vulkan::Budget;
use serde::{Deserialize, Serialize};

/// The grid of a kernel's dispatch, which chooses the module the kernel runs unless it runs its
/// partial-threadgroups variant alone ([`compile_kernel`]): the runtime's state makes both with
/// such a kernel (`metal2vulkan-runtime`'s `Compiled::of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelGrid {
    /// A whole number of threadgroups: the plain module (`KernelVariant::Plain`), or its
    /// emulated-simdgroups variant (`KernelVariant::EmulatedSimdgroups`).
    Whole,
    /// A `dispatchThreads` grid that is not a whole number of threadgroups: the
    /// partial-threadgroups variant (`KernelVariant::PartialThreadgroups`), or that variant on
    /// emulated simdgroups (`KernelVariant::EmulatedPartialThreadgroups`).
    Ragged,
}

impl KernelGrid {
    /// The grid of `dispatch` at threadgroup size `threads_per_threadgroup`, decided as the
    /// runtime's encoder decides it (`metal2vulkan_runtime::Dispatch::partial_threadgroups`):
    /// ragged where it ends in a partial threadgroup along some axis, else whole.
    pub fn of(dispatch: metal2vulkan_runtime::Dispatch, threads_per_threadgroup: [u32; 3]) -> Self {
        match dispatch.partial_threadgroups(threads_per_threadgroup) {
            true => KernelGrid::Ragged,
            false => KernelGrid::Whole,
        }
    }

    /// The variant this grid runs at a threadgroup of whole simdgroups, and the one it runs at a
    /// threadgroup that ends in a partial simdgroup its flattened simd tier cannot run.
    fn variants(self) -> (KernelVariant, KernelVariant) {
        match self {
            KernelGrid::Whole => (KernelVariant::Plain, KernelVariant::EmulatedSimdgroups),
            KernelGrid::Ragged => (
                KernelVariant::PartialThreadgroups,
                KernelVariant::EmulatedPartialThreadgroups,
            ),
        }
    }
}

/// Compile `function` into a compute pipeline for `device` under `budget` as the runtime's state
/// compiles it, for a dispatch over a `grid` of threadgroups of `threads_per_threadgroup`, under
/// the stage-input descriptor `stage_input` where the kernel has one: the kernel lowered under the
/// inputs the state lowers it under before a dispatch's bindings add any (`state_inputs`), and
/// its pipeline descriptor carrying the stage-input descriptor whole, as the state compiles a
/// kernel of its descriptor. The module is the one the state makes and runs for that dispatch:
/// - a kernel that does not observe its threadgroup partition (`Device::kernel_observes_partition`
///   under its partial-threadgroups variant's inputs), whose variant lowers and does not observe
///   it either, runs that variant for either grid, in workgroups of `GRID_TILE_THREADS` threads;
/// - such a kernel whose variant the translator refuses as `Feature::PartialThreadgroups` runs
///   its plain module for a whole grid, and has that refusal for a ragged one; any other error
///   lowering its variant is the state's, so this compile's;
/// - a kernel that observes it runs the grid's module ([`KernelGrid`]) at its own threadgroup
///   size.
///
/// Where the workgroup's threads are not a multiple of a `RuntimeFact::LocalSizeConstraint` the
/// module states (a partial simdgroup its flattened simd tier cannot run), its emulated-simdgroups
/// form runs instead, as the runtime's encoder chooses the module a dispatch runs: the grid's
/// emulated variant, or for a variant that runs alone the kernel's emulated-simdgroups variant
/// (`KernelVariant::EmulatedSimdgroups`), the one the state lowers beside it. The question and the
/// lowerings share one creation's specialized entries ([`StageEntries`]), as the state's do.
pub fn compile_kernel(
    device: &Device,
    function: &FunctionDescriptor,
    threads_per_threadgroup: [u32; 3],
    stage_input: Option<&StageInputDescriptor>,
    grid: KernelGrid,
    budget: &Budget,
) -> Result<ComputePipeline, Error> {
    let entries = StageEntries::default();
    let mut descriptor = ComputePipelineDescriptor::new(StageSource::Function(function.clone()));
    descriptor.stage_input = stage_input.cloned();
    let lower = |inputs: &LoweringInputs| {
        device.compile_function_from_entries(function, inputs, budget, &entries)
    };
    let pipeline = |compiled: CompiledFunction| {
        let mut descriptor = descriptor.clone();
        descriptor.kernel = StageSource::Compiled(compiled);
        device.compile_compute_pipeline(&descriptor, budget)
    };
    let stated = state_inputs(device, &descriptor);
    let plain = device.kernel_inputs_read(function, &stated, budget, &entries)?;
    let partial = plain.kernel_variant(KernelVariant::PartialThreadgroups);
    let alone = match device.kernel_observes_partition(function, &partial, budget, &entries)? {
        true => None,
        false => match lower(&partial) {
            Ok(variant) if !variant.observes_threadgroup_partition() => Some(variant),
            Ok(_) => None,
            Err(Error::Unsupported(refused))
                if refused.feature == Feature::PartialThreadgroups && grid == KernelGrid::Whole =>
            {
                None
            }
            Err(error) => return Err(error),
        },
    };
    let (module, workgroup, emulated) = match alone {
        Some(variant) => (
            pipeline(variant)?,
            [GRID_TILE_THREADS, 1, 1],
            KernelVariant::EmulatedSimdgroups,
        ),
        None => {
            let (whole_groups, emulated) = grid.variants();
            let module = pipeline(lower(&plain.kernel_variant(whole_groups))?)?;
            (module, threads_per_threadgroup, emulated)
        }
    };
    let threads = workgroup
        .iter()
        .map(|&axis| u64::from(axis))
        .product::<u64>();
    let partial_simdgroup = module.dependencies.iter().any(|dependency| {
        matches!(dependency.fact, RuntimeFact::LocalSizeConstraint { multiple }
            if !threads.is_multiple_of(u64::from(multiple.max(1))))
    });
    if partial_simdgroup {
        pipeline(lower(&plain.kernel_variant(emulated))?)
    } else {
        Ok(module)
    }
}

/// The lowering inputs the runtime's state lowers a `Function` kernel of `descriptor` under on
/// `device` before a dispatch's bindings add any, as a state's creation makes it (`Compiled::of`
/// in `metal2vulkan-runtime`): the descriptor's own (`ComputePipelineDescriptor::lowering_inputs`:
/// its stage-input descriptor, `maxCallStackDepth` and OpenCL mode), with its constant-space
/// arguments read through uniform buffers (`LoweringInputs::uniform_constant_buffers`) where the
/// device's profile binds them so (`DeviceProfile::binds_constant_buffers`). [`compile_kernel`]
/// narrows them to the stage-input attributes the kernel reads (`Device::kernel_inputs_read`), as
/// the state does.
///
/// The runtime decides `uniform_constant_buffers` from its device (`Core::constant_views`): the
/// profile's answer, and its own `Capabilities::constant_views`, whether its device's
/// `maxPerStageUpdateAfterBindResources` holds its set 1 beside twice `KERNEL_BUFFER_BINDINGS`
/// buffers of set 0. That half counts the runtime's own descriptors, which no public item answers
/// for a profile, so it is not reproduced; every profile of the census's expectation file holds it
/// (the least `maxPerStageUpdateAfterBindResources` among them is 1,000,000, against the 393,278
/// it needs). The inputs a dispatch's bindings add are left at a state's defaults (the module
/// doc lists them).
fn state_inputs(device: &Device, descriptor: &ComputePipelineDescriptor) -> LoweringInputs {
    let mut inputs = descriptor.lowering_inputs();
    inputs.uniform_constant_buffers = device.profile().binds_constant_buffers();
    inputs
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::device::DeviceDescription;

    fn device(stem: &str) -> Device {
        let path = crate::engine::profiles_dir().join(format!("{stem}.json"));
        let text = std::fs::read_to_string(path).unwrap();
        let description = DeviceDescription::from_khronos_json(&text, None).unwrap();
        Device::from_queries(description).unwrap()
    }

    /// A dispatch whose threadgroup has a partial simdgroup runs the emulated form of its grid's
    /// module on a device whose subgroups run whole simdgroups (moltenvk-m3): the
    /// emulated-simdgroups variant for a whole grid, the partial-threadgroups variant on emulated
    /// simdgroups for a ragged one; a full threadgroup runs the plain module and the
    /// partial-threadgroups variant. The four modules differ.
    #[test]
    fn a_partial_simdgroup_dispatch_compiles_the_emulated_form_of_its_grids_module() {
        use metal2vulkan::library::Library;
        use metal2vulkan_devtools::{engine_dir, llvm_assemble, AssembleError};

        let bitcode = match llvm_assemble(&engine_dir().join("simd_ops.ll")) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected simd_ops.ll: {why}"),
        };
        let device = device("moltenvk-m3");
        let library = Library::from_air(&bitcode).unwrap();
        let function = FunctionDescriptor::new(library.function("simd_sum_k").unwrap());
        let budget = Budget::standard();
        let under = |variant: KernelVariant| {
            let inputs = LoweringInputs::new().kernel_variant(variant);
            let compiled = device
                .compile_function(&function, &inputs, &budget)
                .unwrap();
            let descriptor = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
            device
                .compile_compute_pipeline(&descriptor, &budget)
                .unwrap()
        };
        let modules = KernelVariant::ALL.map(under);
        for (i, a) in modules.iter().enumerate() {
            for b in &modules[i + 1..] {
                assert_ne!(a, b);
            }
        }
        for grid in [KernelGrid::Whole, KernelGrid::Ragged] {
            let (whole_groups, emulated) = grid.variants();
            let module = |variant: KernelVariant| {
                let at = KernelVariant::ALL.iter().position(|&v| v == variant);
                &modules[at.unwrap()]
            };
            for n in [1, 4, 16] {
                let kernel =
                    compile_kernel(&device, &function, [n, 1, 1], None, grid, &budget).unwrap();
                assert_eq!(&kernel, module(emulated), "{grid:?} {n}");
            }
            let kernel =
                compile_kernel(&device, &function, [32, 1, 1], None, grid, &budget).unwrap();
            assert_eq!(&kernel, module(whole_groups), "{grid:?}");
        }
    }

    /// A kernel that does not observe its threadgroup partition runs its partial-threadgroups
    /// variant alone, as the runtime's state makes it (`Compiled::of` in
    /// `metal2vulkan-runtime`): every direct dispatch, of a whole grid or a ragged one, runs that
    /// variant in its grid's tiles (`RuntimeFact::GridTiles`), an image-only kernel's in square
    /// workgroups, and the state never makes the plain module. So the case's own row (a whole
    /// grid) and its variant row (a ragged one) both compile that variant, at every threadgroup
    /// size, on a device whose subgroups run whole simdgroups (moltenvk-m3) and one that does not
    /// (runtime-floor); the plain module differs from it.
    #[test]
    fn a_kernel_that_does_not_observe_its_partition_compiles_its_variant_for_every_grid() {
        use metal2vulkan::library::Library;
        use metal2vulkan_devtools::{engine_dir, llvm_assemble, AssembleError};

        // A kernel that stores to device memory, and an image-only one.
        for (fixture, entry) in [
            ("a4_index_word.ll", "a4_index_word"),
            ("a4_select_write.ll", "a4_select_write"),
        ] {
            let bitcode = match llvm_assemble(&engine_dir().join(fixture)) {
                Ok(bitcode) => bitcode,
                Err(AssembleError::Missing(why)) => {
                    eprintln!("SKIPPED: {why}");
                    return;
                }
                Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {fixture}: {why}"),
            };
            let library = Library::from_air(&bitcode).unwrap();
            let function = FunctionDescriptor::new(library.function(entry).unwrap());
            let budget = Budget::standard();
            for stem in ["moltenvk-m3", "runtime-floor"] {
                let device = device(stem);
                let partial =
                    LoweringInputs::new().kernel_variant(KernelVariant::PartialThreadgroups);
                let observes = device
                    .kernel_observes_partition(
                        &function,
                        &partial,
                        &budget,
                        &StageEntries::default(),
                    )
                    .unwrap();
                assert!(!observes, "{entry} {stem}");
                let under = |inputs: &LoweringInputs| {
                    let compiled = device.compile_function(&function, inputs, &budget).unwrap();
                    let descriptor =
                        ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
                    device
                        .compile_compute_pipeline(&descriptor, &budget)
                        .unwrap()
                };
                let variant = under(&partial);
                assert!(
                    (variant.dependencies.iter())
                        .any(|dependency| matches!(dependency.fact, RuntimeFact::GridTiles)),
                    "{entry} {stem}"
                );
                assert_ne!(variant, under(&LoweringInputs::new()), "{entry} {stem}");
                for grid in [KernelGrid::Whole, KernelGrid::Ragged] {
                    for n in [1, 4, 32, 64, 256] {
                        let kernel =
                            compile_kernel(&device, &function, [n, 1, 1], None, grid, &budget)
                                .unwrap();
                        assert_eq!(kernel, variant, "{entry} {stem} {grid:?} {n}");
                    }
                }
            }
        }
    }

    /// A kernel that reads a constant-space argument at constant offsets (the constant-view
    /// fixture's `cv_fields`) compiles in the form the runtime's state lowers it in on the
    /// census's device for the profile (`engine::load_device`): its constant-space arguments read
    /// through uniform buffers
    /// (`LoweringInputs::uniform_constant_buffers`) where the profile binds them so
    /// (`DeviceProfile::binds_constant_buffers`: nvidia-rtx50-linux, amd-780m-radv,
    /// intel-irisxe-anv), the table at a uniform binding of set 0 past its storage bindings;
    /// through storage buffers where it does not (gate-lavapipe, whose `maxStorageBufferRange`
    /// binds no buffer argument, and moltenvk-m3, without `robustBufferAccess2`). For either grid
    /// the module is one of the kernel's variants in that form and none in the other.
    #[test]
    fn a_constant_space_kernel_compiles_the_form_the_runtime_lowers_for_its_profile() {
        use metal2vulkan::device::KERNEL_BUFFER_BINDINGS;
        use metal2vulkan::library::Library;
        use metal2vulkan::vk::DescriptorType;
        use metal2vulkan_devtools::{fixtures_dir, llvm_assemble, AssembleError};

        let bitcode = match llvm_assemble(&fixtures_dir().join("constant_views/constant_views.ll"))
        {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => {
                panic!("llvm-as rejected constant_views.ll: {why}")
            }
        };
        let library = Library::from_air(&bitcode).unwrap();
        let function = FunctionDescriptor::new(library.function("cv_fields").unwrap());
        let budget = Budget::standard();
        for (stem, uniform) in [
            ("nvidia-rtx50-linux", true),
            ("amd-780m-radv", true),
            ("intel-irisxe-anv", true),
            ("gate-lavapipe", false),
            ("moltenvk-m3", false),
        ] {
            let device = crate::engine::load_device(stem).unwrap();
            assert_eq!(device.profile().binds_constant_buffers(), uniform, "{stem}");
            // Each variant's pipeline, its constant-space arguments through uniform buffers or not.
            let form = |through_uniforms: bool| {
                KernelVariant::ALL.map(|variant| {
                    let mut inputs = LoweringInputs::new().kernel_variant(variant);
                    inputs.uniform_constant_buffers = through_uniforms;
                    let compiled = device
                        .compile_function(&function, &inputs, &budget)
                        .unwrap();
                    let descriptor =
                        ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
                    device
                        .compile_compute_pipeline(&descriptor, &budget)
                        .unwrap()
                })
            };
            let (runtime, other) = (form(uniform), form(!uniform));
            for grid in [KernelGrid::Whole, KernelGrid::Ragged] {
                let kernel =
                    compile_kernel(&device, &function, [64, 1, 1], None, grid, &budget).unwrap();
                assert!(
                    runtime.contains(&kernel),
                    "{stem} {grid:?}: not the runtime's form"
                );
                assert!(!other.contains(&kernel), "{stem} {grid:?}: the other form");
                let set0 = kernel.layout.sets.iter().filter(|set| set.set == 0);
                let through_uniform = set0.flat_map(|set| &set.bindings).any(|binding| {
                    binding.ty == DescriptorType::UNIFORM_BUFFER
                        && binding.binding >= KERNEL_BUFFER_BINDINGS
                });
                assert_eq!(through_uniform, uniform, "{stem} {grid:?}");
            }
        }
    }

    /// A kernel with stage inputs compiles under its stage-input descriptor narrowed to the
    /// attributes it reads (`Device::kernel_inputs_read`), as the runtime's state lowers it, its
    /// pipeline descriptor carrying the descriptor whole: with an attribute it never reads beside
    /// its own (location 9, a copy of location 0), its module is one of its variants under the
    /// narrowed inputs, and none under the whole descriptor's, on moltenvk-m3 (which binds no
    /// constant buffer, so narrowing is the only difference).
    #[test]
    fn a_stage_input_kernel_compiles_under_the_attributes_it_reads() {
        use crate::executor_contract::stage_inputs::implied_descriptor;
        use metal2vulkan::library::{FunctionConstantValues, Library};
        use metal2vulkan_devtools::{engine_dir, llvm_assemble, AssembleError};

        let bitcode = match llvm_assemble(&engine_dir().join("kernel_stage_in.ll")) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => {
                panic!("llvm-as rejected kernel_stage_in.ll: {why}")
            }
        };
        let undefined = FunctionConstantValues::defaults();
        let mut stated = implied_descriptor(&bitcode, "stage_in_fetch", &undefined)
            .unwrap()
            .expect("a descriptor");
        let unread = stated.attributes[&0];
        stated.attributes.insert(9, unread);
        let library = Library::from_air(&bitcode).unwrap();
        let function = FunctionDescriptor::new(library.function("stage_in_fetch").unwrap());
        let budget = Budget::standard();
        let device = crate::engine::load_device("moltenvk-m3").unwrap();
        assert!(!device.profile().binds_constant_buffers());
        let mut whole = LoweringInputs::new();
        whole.stage_input = Some(stated.clone());
        let narrowed = device
            .kernel_inputs_read(&function, &whole, &budget, &StageEntries::default())
            .unwrap();
        assert_ne!(
            narrowed, whole,
            "the descriptor's unread attribute is narrowed away"
        );
        let form = |inputs: &LoweringInputs| {
            KernelVariant::ALL.map(|variant| {
                let inputs = inputs.kernel_variant(variant);
                let compiled = device
                    .compile_function(&function, &inputs, &budget)
                    .unwrap();
                let mut descriptor =
                    ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
                descriptor.stage_input = Some(stated.clone());
                device
                    .compile_compute_pipeline(&descriptor, &budget)
                    .unwrap()
            })
        };
        let (runtime, other) = (form(&narrowed), form(&whole));
        for grid in [KernelGrid::Whole, KernelGrid::Ragged] {
            let kernel =
                compile_kernel(&device, &function, [32, 1, 1], Some(&stated), grid, &budget)
                    .unwrap();
            assert!(
                runtime.contains(&kernel),
                "{grid:?}: not under the narrowed inputs"
            );
            assert!(
                !other.contains(&kernel),
                "{grid:?}: under the whole descriptor"
            );
        }
    }
}
