//! What a pipeline state keeps of its functions' library: once the guest released it, no more than
//! its own functions' modules, which its later variants and contents are lowered from; while it
//! lives, the very allocations of those modules the library holds, so each module is held once.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples};
    use crate::tests::labels::Label;
    use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, PixelFormat, StageSource};
    use metal2vulkan_devtools::metallib::{metallib, wrap, MtlbFunction};
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble, AssembleError};
    use std::path::Path;

    /// A metallib entry of `name` over `bitcode`.
    fn entry<'a>(name: &'a str, type_code: u8, bitcode: &[u8]) -> MtlbFunction<'a> {
        MtlbFunction {
            name,
            type_code,
            bitcode: bitcode.to_vec(),
            constants: Vec::new(),
            public: Vec::new(),
            tags: Vec::new(),
        }
    }

    /// The bitcode of `ll`, wrapped, or None where `llvm-as` is missing.
    fn module_at(ll: &Path) -> Option<Vec<u8>> {
        match llvm_assemble(ll) {
            Ok(bitcode) => Some(wrap(&bitcode)),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{}: {error:?}", ll.display()),
        }
    }

    /// The bitcode of the example `name`, wrapped, or None where `llvm-as` is missing.
    fn module(name: &str) -> Option<Vec<u8>> {
        module_at(&fixtures_dir().join(format!("examples/{name}.ll")))
    }

    /// A metallib of `first` (its name, type and module) and four other kernels, each entry over
    /// a module of its own, as Apple's toolchain writes one.
    fn with_four_others(first: MtlbFunction<'_>, other: &[u8]) -> Vec<u8> {
        let others = ["hs_sample", "hs_sample_1", "hs_sample_2", "hs_sample_3"];
        let entries: Vec<MtlbFunction<'_>> = std::iter::once(first)
            .chain(others.iter().map(|name| entry(name, 2, other)))
            .collect();
        metallib(&entries)
    }

    /// A metallib of the kernel `pool_reach` and four other kernels; a compute state of
    /// `pool_reach`, made and then the library and its function released by the guest, keeps no
    /// more of the library than `pool_reach`'s own module.
    #[test]
    fn a_state_keeps_no_more_of_a_released_library_than_its_kernels_module() {
        let (Some(kernel), Some(other)) = (module("pool_reach"), module("heap_samples")) else {
            return;
        };
        let bytes = with_four_others(entry("pool_reach", 2, &kernel), &other);
        each_device(Label::KeptLibraries, |name, _, device| {
            let library = Library::from_metallib(&bytes).expect("the metallib parses");
            let function = library.function("pool_reach").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            drop((descriptor, library));
            let kept = state.kept_library_bytes();
            println!(
                "kept_libraries: {name}: the state keeps {kept} bytes of a {}-byte library whose \
                 kernel's module is {} bytes",
                bytes.len(),
                kernel.len()
            );
            assert!(
                kept <= kernel.len() + 1024,
                "{name}: the state keeps {kept} bytes of the released library; its kernel's \
                 module is {} bytes",
                kernel.len()
            );
        });
    }

    /// A metallib of the fragment function `a2_front_facing` and four kernels; a render state of
    /// `colored_vertex` and `a2_front_facing`, made and then the libraries and the descriptor
    /// released by the guest, keeps no more of the metallib than `a2_front_facing`'s own module.
    /// `colored_vertex` is a bare module's, whose one module holds every function of its library:
    /// the state keeps that module whole.
    #[test]
    fn a_render_state_keeps_no_more_of_a_released_library_than_its_functions_module() {
        let fragment = module_at(&engine_dir().join("a2_front_facing.ll"));
        let (Some(fragment), Some(other)) = (fragment, module("heap_samples")) else {
            return;
        };
        let bytes = with_four_others(entry("a2_front_facing", 1, &fragment), &other);
        each_device(Label::KeptLibrariesRender, |name, _, device| {
            let Some(examples) = examples() else {
                return;
            };
            let library = Library::from_metallib(&bytes).expect("the metallib parses");
            let function = library.function("a2_front_facing").expect("the fragment");
            let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(function)));
            let state = (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = examples.bytes().len();
            drop((d, library, examples));
            let [vertex, kept] = state.kept_library_bytes();
            println!(
                "kept_libraries: {name}: the render state keeps {kept} bytes of a {}-byte library \
                 whose fragment's module is {} bytes, and {vertex} of its vertex's {whole}-byte \
                 module",
                bytes.len(),
                fragment.len()
            );
            assert_eq!(
                vertex, whole,
                "{name}: a bare module's function stays whole"
            );
            assert!(
                kept <= fragment.len() + 1024,
                "{name}: the render state keeps {kept} bytes of the released library; its \
                 fragment's module is {} bytes",
                fragment.len()
            );
        });
    }

    /// A live library and its states hold each module once: two compute states of `pool_reach`
    /// and a render state with the fragment `a2_front_facing`, made while their metallib lives,
    /// keep the very allocation of their function's module that the library's own functions hold,
    /// and name the library.
    #[test]
    fn a_live_library_and_its_states_hold_each_module_once() {
        let fragment = module_at(&engine_dir().join("a2_front_facing.ll"));
        let (Some(kernel), Some(fragment)) = (module("pool_reach"), fragment) else {
            return;
        };
        let bytes = metallib(&[
            entry("pool_reach", 2, &kernel),
            entry("a2_front_facing", 1, &fragment),
        ]);
        each_device(Label::KeptLibrariesLive, |name, _, device| {
            let Some(examples) = examples() else {
                return;
            };
            let library = Library::from_metallib(&bytes).expect("the metallib parses");
            let own = |function: &str| library.function(function).expect("the function");
            let compute: Vec<_> = (0..2)
                .map(|_| {
                    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                        FunctionDescriptor::new(own("pool_reach")),
                    ));
                    (device.new_compute_pipeline_state(
                        &descriptor,
                        crate::tests::no_constexpr_samplers,
                    ))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                })
                .collect();
            let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(own(
                "a2_front_facing",
            ))));
            let render = (device
                .new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            drop(d);
            let held = own("pool_reach");
            for state in &compute {
                let kept = state.kept_kernel().expect("its kernel");
                assert!(
                    std::ptr::eq(kept.bitcode(), held.bitcode()),
                    "{name}: a compute state holds the library's own allocation of its module"
                );
                assert_eq!(kept.library().as_ref(), Some(&library), "{name}");
            }
            let [_, kept] = render.kept_functions();
            let kept = kept.expect("its fragment");
            assert!(
                std::ptr::eq(kept.bitcode(), own("a2_front_facing").bitcode()),
                "{name}: a render state holds the library's own allocation of its module"
            );
            println!(
                "kept_libraries: {name}: two compute states and a render state of a live library \
                 hold its modules once"
            );
        });
    }
}
