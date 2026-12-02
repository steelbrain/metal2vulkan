//! A pipeline's reflection answers do not depend on the make: the same descriptor made again on
//! one device (the device's content found), on a second device (a content made anew), on a device
//! on a fresh cache directory (each lowering made and kept), on a device after it on that
//! directory (each lowering read from it) and in a second process on the directory answers the
//! same, byte for byte: `maxTotalThreadsPerThreadgroup`, `threadExecutionWidth`,
//! `staticThreadgroupMemoryLength`, `imageblockMemoryLengthForDimensions:` and
//! `supportIndirectCommandBuffers` of compute states (a tiling kernel, an observing one, one with
//! static threadgroup memory, one that declares its thread limit, one specialized by function
//! constants), `imageblockSampleLength` and `supportIndirectCommandBuffers` of render states
//! (with one and two colour attachments, made for indirect command buffers, a fragment function
//! specialized by function constants), and the translator's answers of a tile pipeline with
//! `threadgroupSizeMatchesTileSize`.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::within;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::{descriptor as render_descriptor, examples, ABSENT_READ};
    use crate::{
        ColorAttachmentDescriptor, ComputePipelineDescriptor, Device, DeviceOptions,
        FunctionDescriptor, Gauges, Library, PixelFormat, RenderPipelineDescriptor, StageSource,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
    use metal2vulkan::metal::DataType;
    use metal2vulkan::pipeline::TileRenderPipelineDescriptor;
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, llvm_assemble_text, AssembleError};
    use std::path::{Path, PathBuf};

    /// The second process's part: the answers on the device and directory it names.
    const SECOND: &str = "tests::reflection_answers::on_device::second_process_answers";
    /// The dimensions each `imageblockMemoryLengthForDimensions:` is asked at.
    const DIMENSIONS: [u32; 3] = [16, 16, 1];

    /// A pipeline the test makes.
    enum Subject {
        Compute(&'static str, Box<ComputePipelineDescriptor>),
        Render(&'static str, Box<RenderPipelineDescriptor>),
        Tile(&'static str, Box<TileRenderPipelineDescriptor>),
    }

    /// The library of `bitcode`'s assembly, or None where `llvm-as` is missing.
    fn library(assembled: Result<Vec<u8>, AssembleError>, what: &str) -> Option<Library> {
        match assembled {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{what}: {error:?}"),
        }
    }

    /// The engine fixture `fixture.ll`'s library, or None where `llvm-as` is missing.
    fn engine(fixture: &str) -> Option<Library> {
        let ll = engine_dir().join(format!("{fixture}.ll"));
        library(llvm_assemble(&ll), fixture)
    }

    /// The function `entry` of `library`.
    fn function(library: &Library, entry: &str) -> FunctionDescriptor {
        FunctionDescriptor::new(library.function(entry).expect("the function"))
    }

    /// The kernel `entry` of `library`.
    fn kernel(library: &Library, entry: &str) -> Box<ComputePipelineDescriptor> {
        Box::new(ComputePipelineDescriptor::new(StageSource::Function(
            function(library, entry),
        )))
    }

    /// Every subject, or None where `llvm-as` is missing.
    fn subjects() -> Option<Vec<Subject>> {
        let mut all = Vec::new();
        for (fixture, entry) in [
            ("a1_bool_from_float", "a1_bool_from_float"),
            ("icb_replay_grid_template", "icb_replay_grid_template"),
            ("a3_early_return_barrier", "a3_early_return_barrier"),
            ("compute_thread_limit", "compute_thread_limit_64"),
        ] {
            all.push(Subject::Compute(entry, kernel(&engine(fixture)?, entry)));
        }
        // `fold_config`'s configuration: the specialized path, layer 0 present with selector 1
        // and opcodes (1, 2, 3, 0), layer 1 absent, one layer.
        let bool_ = |v: u8| FunctionConstantValue::new(DataType::Bool, [v]);
        let uchar = |v: u8| FunctionConstantValue::new(DataType::UChar, [v]);
        let uchar4 = |v: [u8; 4]| FunctionConstantValue::new(DataType::UChar4, v);
        let mut folded = function(&engine("fold_config_kernel")?, "fold_config");
        folded.constants = FunctionConstantValues::defaults()
            .with_index(0, bool_(0))
            .with_index(1, bool_(1))
            .with_index(2, bool_(0))
            .with_index(3, uchar(1))
            .with_index(4, uchar(0))
            .with_index(5, uchar4([1, 2, 3, 0]))
            .with_index(6, uchar4([0; 4]))
            .with_index(7, uchar(1));
        folded.specialized = true;
        all.push(Subject::Compute(
            "fold_config specialized",
            Box::new(ComputePipelineDescriptor::new(StageSource::Function(
                folded,
            ))),
        ));
        let examples = examples()?;
        let one = render_descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut two = one.clone();
        two.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        let mut indirect = one.clone();
        indirect.support_indirect_command_buffers = true;
        let absent = library(llvm_assemble_text(ABSENT_READ), "absent_read")?;
        let mut fragment = function(&absent, "absent_read_fragment");
        fragment.constants = FunctionConstantValues::defaults()
            .with_index(0, FunctionConstantValue::new(DataType::Bool, [0]));
        fragment.specialized = true;
        let mut specialized = one.clone();
        specialized.fragment = Some(StageSource::Function(fragment));
        all.push(Subject::Render("colored, one attachment", Box::new(one)));
        all.push(Subject::Render("colored, two attachments", Box::new(two)));
        all.push(Subject::Render("colored, indirect", Box::new(indirect)));
        all.push(Subject::Render(
            "absent_read specialized",
            Box::new(specialized),
        ));
        let mut tile = TileRenderPipelineDescriptor::new(StageSource::Function(function(
            &engine("k10ts_tile_grid")?,
            "k10ts_tile_grid",
        )));
        let formats = [
            PixelFormat::R32Float,
            PixelFormat::R32Uint,
            PixelFormat::R32Uint,
        ];
        for (slot, format) in tile.color_attachment_formats.iter_mut().zip(formats) {
            *slot = Some(format);
        }
        tile.threadgroup_size_matches_tile_size = true;
        all.push(Subject::Tile("k10ts_tile_grid", Box::new(tile)));
        Some(all)
    }

    /// Each subject's answers on `device`, one line each, in order; each subject made `makes`
    /// times, every make's answers on a line.
    fn answers(name: &str, device: &Device, subjects: &[Subject], makes: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for subject in subjects {
            for _ in 0..makes {
                lines.push(match subject {
                    Subject::Compute(what, d) => {
                        let state = device
                            .new_compute_pipeline_state(d, crate::tests::no_constexpr_samplers)
                            .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                        format!(
                            "compute {what}: maxTotalThreadsPerThreadgroup {} \
                             threadExecutionWidth {} staticThreadgroupMemoryLength {} \
                             imageblockMemoryLengthForDimensions {:?} \
                             supportIndirectCommandBuffers {} requiredThreadsPerThreadgroup {:?}",
                            state.max_total_threads_per_threadgroup(),
                            state.thread_execution_width(),
                            state.static_threadgroup_memory_length(),
                            (state.imageblock_memory_length_for_dimensions(DIMENSIONS))
                                .map_err(|error| error.to_string()),
                            state.support_indirect_command_buffers(),
                            state.required_threads_per_threadgroup(),
                        )
                    }
                    Subject::Render(what, d) => {
                        let state = device
                            .new_render_pipeline_state(d, crate::tests::no_constexpr_samplers)
                            .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                        format!(
                            "render {what}: imageblockSampleLength {:?} \
                             imageblockMemoryLengthForDimensions {:?} \
                             supportIndirectCommandBuffers {}",
                            state.imageblock_sample_length().map_err(|e| e.to_string()),
                            (state.imageblock_memory_length_for_dimensions(DIMENSIONS))
                                .map_err(|error| error.to_string()),
                            state.support_indirect_command_buffers(),
                        )
                    }
                    Subject::Tile(what, d) => {
                        let translator = &device.core().translator;
                        match translator.compile_tile_pipeline(d, &Budget::standard()) {
                            Ok(pipeline) => {
                                let info = pipeline.metal_info;
                                format!(
                                    "tile {what}: maxTotalThreadsPerThreadgroup {} (Metal's {}) \
                                     threadExecutionWidth {} staticThreadgroupMemoryLength {} \
                                     supportIndirectCommandBuffers {} \
                                     threadgroupSizeMatchesTileSize {}",
                                    info.max_total_threads_per_threadgroup,
                                    info.metal_max_total_threads_per_threadgroup,
                                    info.thread_execution_width,
                                    info.static_threadgroup_memory_length,
                                    info.support_indirect_command_buffers,
                                    d.threadgroup_size_matches_tile_size,
                                )
                            }
                            Err(error) => format!("tile {what}: refused: {error}"),
                        }
                    }
                });
            }
        }
        lines
    }

    /// A device on `dir`.
    fn on_directory(name: &str, physical: &crate::PhysicalDevice, dir: &Path) -> Device {
        let options = DeviceOptions {
            pipeline_cache_dir: Some(dir.to_owned()),
            ..DeviceOptions::default()
        };
        Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// `device`'s answers of `subjects`, each made once, then the device dropped and its teardown
    /// waited for, so what it keeps on a cache directory is written; with its count of
    /// translations made and read from a directory.
    fn answers_then_drop(
        name: &str,
        device: Device,
        subjects: &[Subject],
    ) -> (Vec<String>, (u64, u64)) {
        let counters = device.counters();
        let lines = answers(name, &device, subjects, 1);
        drop(device);
        within("the teardown", || counters.gauges() == Gauges::default());
        let metrics = counters.metrics();
        (lines, (metrics.translations, metrics.translations_loaded))
    }

    /// Every make answers alike: three makes on one device, a make on a second device, a make on
    /// a fresh cache directory that lowers and keeps each translation, one after it on the
    /// directory that reads them, and one in a second process on the directory.
    #[test]
    fn every_device_answers_a_pipeline_s_reflection_alike_at_every_make() {
        let Some(subjects) = subjects() else {
            return;
        };
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let thrice = answers(name, &device, &subjects, 3);
            drop(device);
            let first: Vec<String> = thrice.iter().step_by(3).cloned().collect();
            for (at, line) in thrice.iter().enumerate() {
                assert_eq!(
                    line,
                    &first[at / 3],
                    "{name}: make {} on one device",
                    at % 3
                );
            }
            let second = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (fresh, _) = answers_then_drop(name, second, &subjects);
            assert_eq!(fresh, first, "{name}: a second device");
            let dir = std::env::temp_dir().join(format!("m2v-rt-reflect-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let (missed, made) =
                answers_then_drop(name, on_directory(name, physical, &dir), &subjects);
            assert_eq!(missed, first, "{name}: a device on a fresh directory");
            let (hit, read) =
                answers_then_drop(name, on_directory(name, physical, &dir), &subjects);
            assert!(
                read.1 > 0,
                "{name}: the device after it read its translations: {read:?}"
            );
            assert_eq!(hit, first, "{name}: a device on the directory after it");
            let out = dir.with_extension("answers");
            let test = std::env::current_exe().expect("the test binary");
            let status = std::process::Command::new(test)
                .args(["--exact", SECOND, "--ignored", "--nocapture"])
                .env("M2V_TEST_CACHE_DIR", &dir)
                .env("M2V_TEST_DEVICE", name)
                .env("M2V_TEST_ANSWERS", &out)
                .status()
                .expect("the second process");
            let other = std::fs::read_to_string(&out);
            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_file(&out);
            assert!(status.success(), "{name}: the second process");
            let other = other.expect("the second process's answers");
            assert_eq!(
                other.lines().collect::<Vec<_>>(),
                first,
                "{name}: a second process on the directory"
            );
            for line in &first {
                println!("{name}: {line}");
            }
            println!(
                "{name}: {} subjects answered alike at 7 makes (made then read on the directory: \
                 translations {made:?}, then {read:?})",
                subjects.len()
            );
        }
    }

    /// Run only by `every_device_answers_a_pipeline_s_reflection_alike_at_every_make`, in a
    /// process of its own: on the device `M2V_TEST_DEVICE` names, a device on the directory
    /// `M2V_TEST_CACHE_DIR` names makes each subject once and writes its answers to the file
    /// `M2V_TEST_ANSWERS` names, one line each.
    #[test]
    #[ignore = "the second process of every_device_answers_a_pipeline_s_reflection_alike_at_every_make"]
    fn second_process_answers() {
        let dir = PathBuf::from(std::env::var_os("M2V_TEST_CACHE_DIR").expect("the directory"));
        let out = PathBuf::from(std::env::var_os("M2V_TEST_ANSWERS").expect("the answers' file"));
        let wanted = std::env::var("M2V_TEST_DEVICE").expect("the device");
        let subjects = subjects().expect("the subjects");
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        let (name, physical) = (devices.iter())
            .find(|(name, _)| *name == wanted)
            .expect("the first process's device");
        let (lines, _) = answers_then_drop(name, on_directory(name, physical, &dir), &subjects);
        std::fs::write(&out, lines.join("\n")).expect("the answers written");
    }
}
