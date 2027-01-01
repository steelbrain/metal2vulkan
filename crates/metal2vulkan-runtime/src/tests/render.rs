//! Render pipeline states, under a device cfg on every device of the cfg's kind, of the owned
//! fixtures `examples/runtime_examples.ll` and `engine/rt6_samples.ll`.
//!
//! - The first state of a content lowers its two functions and makes one `VkPipeline` (the
//!   triangle class's); a second state of that descriptor lowers nothing, makes nothing and
//!   shares the first's compiled content, which the device's map of contents holds beside its
//!   compute kernels. Another colour format, a blended attachment, or a stencil attachment with a
//!   second colour attachment is another content.
//! - A content whose render pass object the driver fails to make is no content alive: the gauge
//!   stays as it was, and the next state of that descriptor makes it.
//! - More than one sample is refused by kind, making no `VkPipeline`.
//! - A device on a cache directory a device before it used lowers nothing at creation: both
//!   lowerings are read from the directory, and the triangle class's `VkPipeline` is made from
//!   its file; the first device writes one pipeline file for each `VkPipeline` it made, and the
//!   second writes nothing.
//! - A new content's vertex function is planned by its lowering alone, no plan before it asking
//!   where its push fields end, but for a state whose private sample mask drops a sample.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::cache::{hex, read_record};
    use crate::tests::command::on_device::{
        each_device, each_device_with, push_window_128, within,
    };
    use crate::tests::draw::on_device::descriptor;
    use crate::tests::draw::on_device::{forms, ABSENT_READ};
    use crate::tests::extended_range::on_device::coded;
    use crate::tests::skips::skipped;
    use crate::tests::{devices_of_the_cfgs_kind, keeps_creations, keeps_parts};
    use crate::{
        ColorAttachmentDescriptor, Device, DeviceOptions, Error, FunctionDescriptor, Gap, Gauges,
        Library, Metrics, PhysicalDevice, PixelFormat, RenderPipelineDescriptor,
        RenderPipelineKind, RenderPipelineState, StageSource,
    };
    use metal2vulkan::cache::{Hash256, VariantKey};
    use metal2vulkan::library::{
        FunctionCompileKey, FunctionConstantValue, FunctionConstantValues,
    };
    use metal2vulkan::metal::{BlendFactor, DataType, VertexFormat};
    use metal2vulkan::pipeline::PrecisionNote;
    use metal2vulkan::pipeline::{
        StageEntries, VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble, llvm_assemble_text};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::SystemTime;

    /// The fixture `examples/runtime_examples.ll`'s library.
    fn library() -> Library {
        library_of("examples/runtime_examples.ll")
    }

    /// The library of the fixture at `fixture` under the fixtures directory.
    fn library_of(fixture: &str) -> Library {
        let ll = fixtures_dir().join(fixture);
        Library::from_air(&llvm_assemble(&ll)).expect("the library")
    }

    /// The state of `d` on `device`, its main pipelines then finished, as a consumer finishes
    /// them once it has answered.
    fn state(name: &str, device: &Device, d: &RenderPipelineDescriptor) -> RenderPipelineState {
        crate::tests::draw::on_device::state(name, device, d)
    }

    /// Whether two states share their compiled content.
    fn shared(a: &RenderPipelineState, b: &RenderPipelineState) -> bool {
        Arc::ptr_eq(&a.inner.compiled, &b.inner.compiled)
    }

    /// The lowerings (made and read from the cache directory) and the `VkPipeline`s from `before`
    /// to `after`.
    fn made(before: &Metrics, after: &Metrics) -> (u64, u64) {
        (
            (after.translations + after.translations_loaded)
                - (before.translations + before.translations_loaded),
            after.pipelines_created - before.pipelines_created,
        )
    }

    /// Every device makes the state of `rt6_samples`' full-screen fill, whose fragment function
    /// reads its `[[sample_id]]`: SPIR-V's `SampleRateShading`, which the floor's
    /// `sampleRateShading` enables on every device. Without it in the floor, the translator
    /// refuses the function on every device.
    #[test]
    fn every_device_makes_a_state_whose_fragment_reads_its_sample() {
        let library = library_of("engine/rt6_samples.ll");
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
        d.fragment = Some(function("rt6_fill_rgba16float"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        each_device(|name, _, device| {
            let counters = device.counters();
            let before = counters.metrics();
            let made_state = state(name, &device, &d);
            assert_eq!(
                made(&before, &counters.metrics()).1,
                forms(&device),
                "{name}: the fill's pipeline"
            );
            drop(made_state);
        });
    }

    /// Every device makes the state of `dic_post_process`' full-screen pass, the shape of a
    /// model viewer's post-process state: one RGBA16Float colour, `[[stage_in]]` attribute 0 a
    /// float4 from buffer 0 at stride 16 and attribute 1 a float2 from buffer 5 at stride 8, and
    /// the fragment function's bool constants 0 false, 1 true, 3 false and 4 true. The shape
    /// alone is no draw input the encoder does not supply.
    #[test]
    fn every_device_makes_a_post_process_state_of_two_stage_in_buffers_and_bool_constants() {
        let library = library_of("engine/dic_post_process.ll");
        let bool_of = |on: bool| FunctionConstantValue::new(DataType::Bool, [u8::from(on)]);
        let constants = FunctionConstantValues::defaults()
            .with_index(0, bool_of(false))
            .with_index(1, bool_of(true))
            .with_index(3, bool_of(false))
            .with_index(4, bool_of(true));
        let function = |name| {
            let mut f = FunctionDescriptor::new(library.function(name).expect("the function"));
            f.constants = constants.clone();
            f.specialized = true;
            StageSource::Function(f)
        };
        let mut d = RenderPipelineDescriptor::new(function("dic_full_screen"));
        d.fragment = Some(function("dic_post_process"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        let mut vertex = VertexDescriptor::new();
        for (attribute, format, buffer, stride) in [
            (0, VertexFormat::Float4, 0, 16),
            (1, VertexFormat::Float2, 5, 8),
        ] {
            (vertex.attributes)
                .insert(attribute, VertexAttributeDescriptor::new(format, 0, buffer));
            (vertex.layouts).insert(buffer, VertexBufferLayoutDescriptor::new(Some(stride)));
        }
        d.vertex_descriptor = Some(vertex);
        each_device(|name, _, device| {
            match device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers) {
                Ok(made_state) => drop(made_state),
                Err(error) => panic!("{name}: {error:?}"),
            }
        });
    }

    /// The `VkPipeline`s the first state that blends into a colour has made beside its own:
    /// the draw of that colour's clear, on a driver of the row that draws one
    /// (`crate::drawn_clears`).
    fn clears_ahead(device: &Device) -> u64 {
        let core = device.core();
        let row = core.has_bug(crate::floor::DriverBug::UnblendedBetweenBlends);
        u64::from(row && core.capabilities.feedback_loop)
    }

    #[test]
    fn every_device_shares_a_render_content_among_its_states() {
        let library = library();
        let first = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let mut blended = first.clone();
        if let Some(color) = &mut blended.color_attachments[0] {
            color.blending_enabled = true;
            color.source_rgb_blend_factor = BlendFactor::SourceAlpha;
            color.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
        }
        let mut stencil = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        stencil.color_attachments[1] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        stencil.stencil_format = Some(PixelFormat::Stencil8);
        let others = [
            (
                "another format",
                descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm),
            ),
            ("blended", blended),
            ("a stencil attachment and two colours", stencil),
        ];
        each_device(|name, _, device| {
            let counters = device.counters();
            let gauges = counters.gauges();
            let before = counters.metrics();
            let a = state(name, &device, &first);
            assert_eq!(
                made(&before, &counters.metrics()),
                (2, forms(&device)),
                "{name}: the first state's lowerings and pipelines"
            );
            let held = counters.gauges();
            assert_eq!(
                (held.render_contents, held.kernel_entries),
                (gauges.render_contents + 1, gauges.kernel_entries + 1),
                "{name}: one content, held by the map"
            );
            let before = counters.metrics();
            let b = state(name, &device, &first.clone());
            assert_eq!(
                made(&before, &counters.metrics()),
                (0, 0),
                "{name}: a second state of the content"
            );
            assert!(shared(&a, &b), "{name}: one compiled content");
            for (other, d) in &others {
                let before = counters.metrics();
                let c = state(name, &device, d);
                let (lowered, pipelines) = made(&before, &counters.metrics());
                let ahead = match *other {
                    "blended" => clears_ahead(&device),
                    _ => 0,
                };
                assert_eq!(
                    pipelines,
                    forms(&device) + ahead,
                    "{name}: {other}: its own pipeline"
                );
                assert!(lowered <= 2, "{name}: {other}: at most two lowerings");
                assert!(!shared(&a, &c), "{name}: {other}: another content");
            }
            assert_eq!(
                counters.gauges().render_contents,
                gauges.render_contents + 1 + others.len() as u64,
                "{name}: a content each"
            );
            let compiled = Arc::clone(&a.inner.compiled);
            drop((a, b));
            // The map holds it still, beside this test's handle.
            assert_eq!(Arc::strong_count(&compiled), 2, "{name}: held by the map");
            println!(
                "{name}: two states of a content share it; {} other contents made apart",
                others.len()
            );
        });
    }

    /// Filled past a cap of 2, the map holds 2 render contents and forgets the least recently
    /// used, which lives while a state holds it and goes once that state does; a content
    /// forgotten compiles again, and one the map holds does not.
    #[test]
    fn every_device_bounds_its_render_contents_and_frees_a_forgotten_one_with_its_last_state() {
        let library = library();
        let [one, two, three] = [
            PixelFormat::BGRA8Unorm,
            PixelFormat::RGBA8Unorm,
            PixelFormat::RGBA16Float,
        ]
        .map(|color| descriptor(&library, "colored_fragment", color));
        each_device(|name, _, device| {
            device.core().kernels.set_cap(2);
            let counters = device.counters();
            let gauges = || {
                let gauges = counters.gauges();
                (gauges.render_contents, gauges.kernel_entries)
            };
            let lowered = || counters.metrics().translations;
            let start = lowered();
            let a = state(name, &device, &one);
            let each = lowered() - start;
            assert!(each > 0, "{name}: a lowering");
            let b = state(name, &device, &two);
            assert_eq!(gauges(), (2, 2), "{name}");
            // `one` is the least recently used, and goes from the map; its state keeps it.
            let c = state(name, &device, &three);
            assert_eq!(
                gauges(),
                (3, 2),
                "{name}: a forgotten content its state holds"
            );
            let b_again = state(name, &device, &two);
            assert!(shared(&b, &b_again), "{name}: `two` is held");
            assert_eq!(lowered() - start, 3 * each, "{name}: `two` compiled once");
            drop(a);
            assert_eq!(
                gauges(),
                (2, 2),
                "{name}: the forgotten content went with its last state"
            );
            // `one` compiles again, and `three`, now the least recently used, goes from the map.
            let a = state(name, &device, &one);
            assert_eq!(lowered() - start, 4 * each, "{name}: `one` compiled again");
            assert_eq!(gauges(), (3, 2), "{name}");
            drop(c);
            assert_eq!(gauges(), (2, 2), "{name}");
            drop((a, b, b_again));
            assert_eq!(gauges(), (2, 2), "{name}: the map holds 2");
            println!(
                "{name}: the map held 2 of 3 render contents, and freed a forgotten one with its state"
            );
        });
    }

    /// A state whose content fails to be made, as the driver has no memory for one of its render
    /// pass objects, leaves the gauge of contents alive as it was; the state made again counts
    /// one, which goes with the device. Each device runs through the view without the attachment
    /// feedback loop, whose contents alone take render pass objects.
    #[test]
    fn every_device_without_the_loop_counts_no_content_whose_make_failed() {
        let library = library();
        let d = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let view = || DeviceOptions {
            without: crate::floor::ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(view, |name, _, device| {
            let counters = device.counters();
            let contents = || counters.gauges().render_contents;
            let failing = &device.core().stands.fail_render_passes;
            failing.store(1, std::sync::atomic::Ordering::Relaxed);
            match device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers) {
                Err(Error::Vulkan { call, .. }) => {
                    assert_eq!(call, "vkCreateRenderPass2", "{name}: the call that failed")
                }
                Err(error) => panic!("{name}: {error}"),
                Ok(_) => panic!("{name}: made"),
            }
            assert_eq!(contents(), 0, "{name}: no content was made");
            let made_state = state(name, &device, &d);
            assert_eq!(contents(), 1, "{name}: the content made again");
            drop(made_state);
            println!("{name}: a content whose render pass object failed is not counted");
        });
    }

    #[test]
    fn every_device_refuses_what_it_does_not_build_by_kind() {
        let library = library();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let mut samples = plain.clone();
        samples.raster_sample_count = 3;
        let mut separate = plain.clone();
        separate.depth_format = Some(PixelFormat::Depth32Float);
        separate.stencil_format = Some(PixelFormat::Stencil8);
        let cases = [
            ("three samples", samples, RenderPipelineKind::SampleCount),
            (
                "separate depth and stencil formats",
                separate,
                RenderPipelineKind::DepthStencilFormats,
            ),
        ];
        each_device(|name, _, device| {
            let counters = device.counters();
            for (case, d, kind) in &cases {
                let before = counters.metrics().pipelines_created;
                match device.new_render_pipeline_state(d, crate::tests::no_constexpr_samplers) {
                    Err(Error::Unsupported(Gap::RenderPipeline { kind: refused })) => {
                        assert_eq!(refused, *kind, "{name}: {case}")
                    }
                    Err(error) => panic!("{name}: {case}: {error}"),
                    Ok(_) => panic!("{name}: {case}: made"),
                }
                assert_eq!(
                    counters.metrics().pipelines_created,
                    before,
                    "{name}: {case}: no pipeline"
                );
            }
            assert_eq!(counters.gauges().render_contents, 0, "{name}: no content");
            println!("{name}: {} kinds refused, no pipeline made", cases.len());
        });
    }

    /// A new content plans its vertex function once, in its lowering, which answers where the
    /// fragment function's push fields start: the translator's entries count no plan made for that
    /// answer alone. A state whose private sample mask drops a sample lowers its fragment function
    /// to learn how the mask applies before its vertex function is lowered, so it makes one such
    /// plan. Each makes the two functions' lowerings.
    #[test]
    fn every_device_plans_a_new_content_s_vertex_function_once() {
        let library = library();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let mut masked = plain.clone();
        masked.raster_sample_count = 4;
        masked.private.sample_mask = 0b0101;
        each_device(|name, _, device| {
            let counters = device.counters();
            for (what, d, want) in [("plain", &plain, 0), ("masked", &masked, 1)] {
                let (before, _) = device.core().entries.push_ends();
                let lowered = counters.metrics().translations;
                let made = state(name, &device, d);
                let (after, _) = device.core().entries.push_ends();
                assert_eq!(
                    after - before,
                    want,
                    "{name}: {what}: the vertex function's plans beside its lowering's"
                );
                assert!(
                    counters.metrics().translations - lowered >= 1,
                    "{name}: {what}: a new content lowers"
                );
                drop(made);
            }
        });
    }

    /// The pipeline cache parts in `dir`, by name, with their lengths and times.
    fn cache_parts(dir: &Path) -> Vec<(String, u64, SystemTime)> {
        let mut all = Vec::new();
        for file in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = file.file_name().to_string_lossy().into_owned();
            if name.starts_with("pipelines-") {
                let meta = file.metadata().expect("its metadata");
                all.push((name, meta.len(), meta.modified().expect("its time")));
            }
        }
        all.sort();
        all
    }

    #[test]
    fn every_device_takes_a_render_content_a_device_before_it_made_from_the_cache_directory() {
        let library = library();
        let d = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let keeps = keeps_creations(name, physical, |device| drop(state(name, device, &d)));
            let dir = std::env::temp_dir().join(format!("m2v-rt-render-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let mut first = Vec::new();
            for round in 0..2 {
                let options = DeviceOptions {
                    pipeline_cache_dir: Some(dir.clone()),
                    ..DeviceOptions::default()
                };
                let device = Device::new(physical, options)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let kept = keeps_parts(name, &device);
                let counters = device.counters();
                let made = state(name, &device, &d);
                let metrics = counters.metrics();
                let counted = (metrics.translations, metrics.translations_loaded);
                assert_eq!(
                    counted,
                    [(2, 0), (0, 2)][round],
                    "{name}: device {round}'s lowerings"
                );
                // With an on-disk cache store, finish() compiles only the default form until a
                // draw observes the other form.
                assert_eq!(metrics.pipelines_created, 1, "{name}: device {round}");
                drop(made);
                drop(device);
                // The teardown ends once the reaper wrote what it was given.
                within("the teardown", || counters.gauges() == Gauges::default());
                let files = cache_parts(&dir);
                if round == 0 {
                    let want = usize::from(kept && keeps);
                    assert_eq!(
                        files.len(),
                        want,
                        "{name}: the device's pipeline cache part"
                    );
                    first = files;
                } else {
                    let written = counters.metrics().cache_bytes_written;
                    assert_eq!(written, 0, "{name}: the second device writes nothing");
                    assert_eq!(files, first, "{name}: the part as it was");
                }
            }
            let _ = std::fs::remove_dir_all(&dir);
            println!("{name}: a second device lowers nothing and writes nothing");
        }
    }

    /// A content that differs in one half alone from one that a device before made takes the
    /// other half's library from the cache directory: the back one behind another vertex function,
    /// the front one before another colour format. A library's key in the pipeline cache names the
    /// stages and the states of its half. The parts' bound is a byte, so the first device's
    /// libraries are in a full part, and what the second one makes through it is listed nowhere
    /// else: the second lists fewer pipelines there than on an empty directory. The driver's cache
    /// hits would not tell, as Mesa's common runtime answers one for what its own disk cache held.
    #[test]
    fn every_device_finds_the_library_of_the_half_two_contents_share() {
        let library = library();
        let made = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let mut vertex = made.clone();
        vertex.vertex = StageSource::Function(FunctionDescriptor::new(
            library.function("sized_vertex").expect("the function"),
        ));
        let format = descriptor(&library, "colored_fragment", PixelFormat::RGBA16Float);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let dir = std::env::temp_dir().join(format!("m2v-rt-halves-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            // The pipelines listed in the directory's parts once a device made `of` and ended.
            let listed = |of: &RenderPipelineDescriptor| {
                crate::cache::Caches::bound_next(1, crate::cache::PIPELINE_CACHE_BOUND);
                let device = on_directory(name, physical, &dir);
                within("the seed", || device.core().caches.is_seeded());
                let header = device.core().caches.header().expect("the header");
                drop(state(name, &device, of));
                torn_down(device);
                (parts_in(&dir).iter())
                    .filter_map(|part| crate::cache::read_keys(part, &header))
                    .map(|(keys, _)| keys.len())
                    .sum::<usize>()
            };
            let probe = on_directory(name, physical, &dir);
            let libraries = probe.core().capabilities.pipeline_libraries;
            let keeps = keeps_parts(name, &probe)
                && keeps_creations(name, physical, |device| drop(state(name, device, &made)));
            torn_down(probe);
            let _ = std::fs::remove_dir_all(&dir);
            if !keeps || !libraries {
                skipped(name, "no libraries, or a pipeline cache that keeps none");
                continue;
            }
            for (what, other) in [("vertex function", &vertex), ("colour format", &format)] {
                let alone = listed(other);
                let _ = std::fs::remove_dir_all(&dir);
                let first = listed(&made);
                let behind = listed(other) - first;
                let _ = std::fs::remove_dir_all(&dir);
                assert!(
                    (1..alone).contains(&behind),
                    "{name}: another {what}: {behind} listed behind the content, {alone} alone"
                );
                println!("cache parts: {name}: another {what}: {behind} listed, {alone} alone");
            }
        }
    }

    /// A run that makes nothing new writes nothing, though each part is full: contents with a
    /// fragment function and without one, whose back library takes no stage: RADV keeps an entry
    /// for it in the cache, and ANV never answers that the cache held it. The second device writes
    /// no part, and may write the list of the parts, where the first one's teardown wrote a part it
    /// had not yet found full; the third writes nothing.
    #[test]
    fn every_device_writes_nothing_where_full_parts_hold_what_it_makes() {
        let library = library();
        let drawn = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let mut depth_only = drawn.clone();
        depth_only.fragment = None;
        depth_only.color_attachments[0] = None;
        depth_only.depth_format = Some(PixelFormat::Depth32Float);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let dir = std::env::temp_dir().join(format!("m2v-rt-nothing-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let mut parts = Vec::new();
            for round in 0..3 {
                crate::cache::Caches::bound_next(1, crate::cache::PIPELINE_CACHE_BOUND);
                let device = on_directory(name, physical, &dir);
                within("the seed", || device.core().caches.is_seeded());
                let states = [&drawn, &depth_only].map(|d| state(name, &device, d));
                let counters = device.counters();
                drop(states);
                torn_down(device);
                let written = counters.metrics().cache_bytes_written;
                assert!(
                    round == 1 || (written == 0) == (round == 2),
                    "{name}: device {round} wrote {written} bytes"
                );
                let left = parts_in(&dir);
                assert!(
                    round == 0 || left == parts,
                    "{name}: device {round} wrote a part: {left:?} after {parts:?}"
                );
                parts = left;
            }
            let _ = std::fs::remove_dir_all(&dir);
            println!("cache parts: {name}: the third device writes nothing");
        }
    }

    /// The files of the pipeline cache's parts in the cache directory `dir`, by path.
    fn parts_in(dir: &Path) -> Vec<PathBuf> {
        let files = std::fs::read_dir(dir).into_iter().flatten().flatten();
        let part = |file: &PathBuf| {
            (file.file_name()).is_some_and(|n| n.to_string_lossy().starts_with("pipelines-"))
        };
        let mut parts: Vec<_> = files.map(|file| file.path()).filter(part).collect();
        parts.sort();
        parts
    }

    /// The files of kind `kind` (`renders`, the records, or `translations`, the lowerings) under
    /// the generations of the cache directory `dir`, by path.
    fn kept_files(dir: &Path, kind: &str) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for generation in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            if generation.file_name().to_string_lossy().starts_with('g') {
                let kept = std::fs::read_dir(generation.path().join(kind));
                files.extend(kept.into_iter().flatten().flatten().map(|file| file.path()));
            }
        }
        files.sort();
        files
    }

    /// A device of `physical` on the cache directory `dir`.
    fn on_directory(name: &str, physical: &PhysicalDevice, dir: &Path) -> Device {
        let options = DeviceOptions {
            pipeline_cache_dir: Some(dir.to_owned()),
            ..DeviceOptions::default()
        };
        Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The translator's key of `d`'s descriptor on `device`, which names its record.
    fn content(device: &Device, d: &RenderPipelineDescriptor) -> Hash256 {
        *device
            .core()
            .translator
            .queried_render_descriptor_key(d)
            .digest()
    }

    /// Drops `device` and waits for its teardown, which ends once the reaper wrote what it was
    /// given.
    fn torn_down(device: Device) {
        let counters = device.counters();
        drop(device);
        within("the teardown", || counters.gauges() == Gauges::default());
    }

    /// A device on a cache directory a device before it made a render content in takes the content
    /// by its record: it reads the two lowerings the record names, and reads neither function's
    /// AIR (the translator's stage entries count no stage specialized). The negative control: with
    /// the record removed, a device reads the same two lowerings but reads both functions' AIR
    /// again, and keeps the record again. A record whose fragment lowering was removed is stale,
    /// counted, and the device lowers that function again and reads the vertex function's
    /// lowering. The record names the lowerings of the translator's keys of the content
    /// (`Device::render_variant_key`), whose fragment inputs start its push fields at the vertex
    /// function's end, as the lowering does.
    #[test]
    fn every_device_takes_a_render_content_by_its_record_without_specializing() {
        let library = library();
        let d = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let dir = std::env::temp_dir().join(format!("m2v-rt-record-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let mut key = None;
            let mut recorded = None;
            for round in 0..4 {
                if round == 2 {
                    for record in kept_files(&dir, "renders") {
                        std::fs::remove_file(record).expect("the record removed");
                    }
                }
                if round == 3 {
                    let records = kept_files(&dir, "renders");
                    assert_eq!(records.len(), 1, "{name}: the record kept again");
                    let bytes = std::fs::read(&records[0]).expect("the record");
                    let key = key.expect("the content's key");
                    let lowerings = read_record(&bytes, &key).expect("a record of the content");
                    recorded = Some((lowerings.vertex, lowerings.fragment));
                    let fragment = hex(&lowerings.fragment.expect("the fragment's lowering"));
                    let lowered = kept_files(&dir, "translations");
                    let file = lowered.iter().find(|file| file.ends_with(&fragment));
                    std::fs::remove_file(file.expect("the fragment's lowering"))
                        .expect("the fragment's lowering removed");
                }
                let device = on_directory(name, physical, &dir);
                // The content of a state made while a texture whose codes need the map lives: the
                // translator's default lowering.
                let coded = coded(name, &device);
                key = Some(content(&device, &d));
                let counters = device.counters();
                let (read_before, _) = device.core().entries.counts();
                let made = state(name, &device, &d);
                let (read_after, _) = device.core().entries.counts();
                let m = counters.metrics();
                let counted = (
                    m.render_records_read,
                    m.render_records_stale,
                    m.translations,
                    m.translations_loaded,
                );
                let want = [(0, 0, 2, 0), (1, 0, 0, 2), (0, 0, 0, 2), (0, 1, 1, 1)][round];
                assert_eq!(
                    counted, want,
                    "{name}: device {round}'s records read and stale, lowerings made and read"
                );
                let reads = read_after - read_before;
                assert_eq!(
                    reads > 0,
                    round != 1,
                    "{name}: device {round} read a stage's AIR {reads} times"
                );
                drop(made);
                if let Some(names) = recorded {
                    // As the device keys its render contents: without the loop, under the input
                    // attachments' variant, and under tile images where it reads colours by them.
                    let mut variant = VariantKey::new();
                    let capabilities = &device.core().capabilities;
                    if !capabilities.feedback_loop {
                        variant.input_attachments = capabilities.in_place_colors as u8;
                    }
                    variant.tile_image_attachments = capabilities.tile_image_color_read;
                    let keys = (device.core().translator).render_variant_key(
                        &d,
                        &variant,
                        &Budget::standard(),
                        &StageEntries::new(),
                    );
                    let keys = keys.unwrap_or_else(|error| panic!("{name}: the keys: {error}"));
                    let want = (
                        Some(*keys.vertex.digest()),
                        keys.fragment.map(|k| *k.digest()),
                    );
                    assert_eq!(names, want, "{name}: the record names the keys' lowerings");
                }
                drop(coded);
                torn_down(device);
                let records = kept_files(&dir, "renders").len();
                assert_eq!(records, 1, "{name}: device {round} leaves one record");
            }
            let _ = std::fs::remove_dir_all(&dir);
            println!("{name}: a record takes the content with no read of a function's AIR");
        }
    }

    /// Each kind of input that changes a render content's lowerings, changed once from a content a
    /// device made on a cache directory, misses that content's record on a device after it, and
    /// never reads another content's record: the library's content (one constant of its fragment
    /// function's body, every name kept), the fragment function, its constant values, and a field
    /// of the descriptor its specialization reads (the colour attachment moved from index 0 to 1,
    /// so the colour the function writes has none). The translator's keys of each changed
    /// content's compile show the change reaches a lowering's key, and the base content, made
    /// first on the second device, reads its record, so the record is there to miss. The base
    /// content's record copied over the record of the constant's content is no record of it. The
    /// device profile is the fifth kind: the same device, its translator reading a push window of
    /// 128 bytes in place of its own ([`push_window_128`]), misses its own profile's record of the
    /// base descriptor and makes a lowering. The translator's semantics and format versions are in
    /// every record, which `a_record_reads_only_as_its_own_content_s` reads, and the semantics
    /// version in every key of the translator's.
    #[test]
    fn every_device_misses_a_record_for_each_kind_of_input_that_changes_a_lowering() {
        let examples = library();
        let assemble =
            |text: &str| Library::from_air(&llvm_assemble_text(text)).expect("the library");
        let gated = assemble(ABSENT_READ);
        let added =
            "<float 0.000000e+00, float 1.000000e+00, float 0.000000e+00, float 0.000000e+00>";
        let moved = added.replace("float 1.000000e+00", "float 2.000000e+00");
        assert_eq!(
            ABSENT_READ.matches(added).count(),
            1,
            "the constant the fragment adds"
        );
        let moved = assemble(&ABSENT_READ.replace(added, &moved));
        let fragment = |library: &Library, has_t: u8| {
            let function = library.function("absent_read_fragment");
            let mut f = FunctionDescriptor::new(function.expect("the function"));
            f.constants = FunctionConstantValues::defaults()
                .with_index(0, FunctionConstantValue::new(DataType::Bool, [has_t]));
            f.specialized = true;
            StageSource::Function(f)
        };
        let with = |fragment: StageSource| {
            let vertex = examples.function("colored_vertex").expect("the function");
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(vertex),
            ));
            d.fragment = Some(fragment);
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            d
        };
        let base = with(fragment(&gated, 0));
        let mut field = base.clone();
        field.color_attachments[0] = None;
        field.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let changes = [
            ("the library's content", with(fragment(&moved, 0))),
            (
                "the fragment function",
                descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm),
            ),
            ("its constant values", with(fragment(&gated, 1))),
            ("a field its specialization reads", field),
        ];
        // The keys of each stage's lowering, as the translator keys the compile.
        let keys = |device: &Device, d: &RenderPipelineDescriptor| {
            let keys = (device.core().translator).render_variant_key(
                d,
                &VariantKey::new(),
                &Budget::standard(),
                &StageEntries::new(),
            );
            let keys = keys.unwrap_or_else(|error| panic!("the keys: {error}"));
            (keys.vertex, keys.fragment)
        };
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let dir = std::env::temp_dir().join(format!("m2v-rt-records-{}", std::process::id()));
        for (name, physical) in &devices {
            let _ = std::fs::remove_dir_all(&dir);
            let first = on_directory(name, physical, &dir);
            let own = content(&first, &base);
            drop(state(name, &first, &base));
            let base_keys: (FunctionCompileKey, Option<FunctionCompileKey>) = keys(&first, &base);
            torn_down(first);
            let device = on_directory(name, physical, &dir);
            // The base content's record, copied over the constant's content's.
            let records = kept_files(&dir, "renders");
            assert_eq!(records.len(), 1, "{name}: the base content's record");
            let over = records[0].with_file_name(hex(&content(&device, &changes[2].1)));
            std::fs::copy(&records[0], &over).expect("the record copied");
            let counters = device.counters();
            drop(state(name, &device, &base));
            let m = counters.metrics();
            assert_eq!(
                m.render_records_read, 1,
                "{name}: the base content's record read"
            );
            for (what, d) in &changes {
                assert_ne!(keys(&device, d), base_keys, "{name}: {what} changes a key");
                let before = counters.metrics();
                drop(state(name, &device, d));
                let after = counters.metrics();
                let counted = |m: &Metrics| (m.render_records_read, m.render_records_stale);
                assert_eq!(
                    counted(&after),
                    counted(&before),
                    "{name}: {what}: no record"
                );
                assert!(
                    after.translations > before.translations,
                    "{name}: {what}: a lowering made"
                );
            }
            torn_down(device);
            // The device profile: the same device read with a smaller push window, on the directory
            // that holds the base content's record.
            let options = DeviceOptions {
                pipeline_cache_dir: Some(dir.clone()),
                ..push_window_128()
            };
            let device =
                Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_ne!(
                content(&device, &base),
                own,
                "{name}: another profile's content"
            );
            let counters = device.counters();
            drop(state(name, &device, &base));
            let m = counters.metrics();
            let counted = (m.render_records_read, m.render_records_stale);
            assert_eq!(counted, (0, 0), "{name}: no record of another profile's");
            assert!(
                m.translations > 0,
                "{name}: another profile's lowering made"
            );
            torn_down(device);
            println!("{name}: each kind of input changed once misses the record");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A fragment function made for colour formats whose writes lower to the same words lowers
    /// once: `colored_fragment`'s `float4` into `BGRA8Unorm`, into `RGBA16Float`, into `R8Unorm`,
    /// which holds one of its channels, and into an unblended `R32Float`, which stores that channel
    /// as written, at Metal's default rounding. A device on the cache directory of a device that made the `BGRA8Unorm` state reads
    /// the fragment function's lowering for each other one and lowers none
    /// (`Metrics::fragment_lowerings`). Each state keeps its own format's notes: the half-float
    /// attachment stores the output's NaN as the device encodes it
    /// (`PrecisionNote::DeviceNanEncoding`), the others store none, and all but the 32-bit one
    /// convert by the device's rule (`PrecisionNote::DeviceColorConversion`).
    #[test]
    fn a_fragment_function_lowers_once_for_formats_of_the_same_words() {
        let library = library();
        let formats = [
            PixelFormat::BGRA8Unorm,
            PixelFormat::RGBA16Float,
            PixelFormat::R8Unorm,
            PixelFormat::R32Float,
        ];
        let ds = formats.map(|format| descriptor(&library, "colored_fragment", format));
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let dir = std::env::temp_dir().join(format!("m2v-rt-words-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let mut lowerings = Vec::new();
            let mut nans = Vec::new();
            let mut converted = Vec::new();
            for d in &ds {
                let device = on_directory(name, physical, &dir);
                let counters = device.counters();
                let made = state(name, &device, d);
                let notes = made.precision_notes();
                lowerings.push(counters.metrics().fragment_lowerings);
                nans.push(notes.contains(&PrecisionNote::DeviceNanEncoding));
                converted.push(notes.contains(&PrecisionNote::DeviceColorConversion));
                drop(made);
                torn_down(device);
            }
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(
                lowerings,
                [1, 0, 0, 0],
                "{name}: the fragment lowerings for {formats:?}"
            );
            assert_eq!(
                nans,
                [false, true, false, false],
                "{name}: DeviceNanEncoding by format"
            );
            assert_eq!(
                converted,
                [true, true, true, false],
                "{name}: DeviceColorConversion by format"
            );
            println!("{name}: one fragment lowering for {formats:?}, each format's notes");
        }
    }
}
