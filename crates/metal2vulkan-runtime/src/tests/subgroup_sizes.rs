//! Render stages at the subgroup size the translator pins.
//!
//! Metal runs every simdgroup 32 wide, and the translator lowers a vertex or fragment stage's
//! SIMD-group operations for that width, pinning it (`StageModule::required_subgroup_size`) on a
//! device that lists the stage in `requiredSubgroupSizeStages` with 32 between its
//! `minSubgroupSize` and `maxSubgroupSize`. Such a stage is created with
//! `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` of that size chained, as a kernel's is;
//! a stage the translator pins no size for has nothing chained and runs at the device's own size.
//!
//! - On the host: the create infos of a vertex stage with no pinned size and a fragment stage
//!   pinned at 32 chain nothing to the first and the one size structure, of 32, to the second.
//! - Under a device cfg, on a device whose fragment stage takes a pinned size of 32:
//!   `fragment_lane` (the owned fixture `engine/gsm2_fragment_lanes.ll`) writes each pixel's
//!   `[[thread_index_in_simdgroup]]` into an `R32Uint` `SIDE` square that two triangles of
//!   `fragment_lanes_vertex` cover, and every lane is below 32, as on Metal. A device whose
//!   fragment stage takes no such size (its stage unlisted, or 32 outside its sizes) skips
//!   visibly: the translator pins nothing there.
//! - Under a device cfg, on every device with `shaderQuadControl`: `fragment_simd_fills` (the
//!   owned fixture `engine/gsm2_quad_ops.ll`), whose fills read other lanes of its simdgroup, draws
//!   the same square into an `RGBA32Float` target cleared to -1, and every channel of every pixel
//!   is a word some pixel of the draw holds: its `index_at` or that plus 10000. What a lane reads
//!   from a lane that takes no part is not Metal's to promise (MSL 4.1 section 6.10.2), but it is
//!   a word of the draw, never one no invocation holds. On a device whose fragment subgroups are
//!   narrower than 32 lanes and none pins 32 (the translator's `PartialFragment` tier: lavapipe's
//!   8), a Metal lane at or above the subgroup's size never runs and a fill reads the calling
//!   lane's own word in its place, and its fragment stage reads the `SubgroupSize` builtin it tests
//!   source lanes against, which the test asserts. A device without the feature refuses the state,
//!   naming it.

use crate::render::{alpha_said, stage_infos, subgroup_sizes, Module, ALPHA_SAID};
use ash::vk;

/// A pinned stage's create info chains its size, and an unpinned stage's chains nothing.
#[test]
fn a_render_stage_is_made_at_the_subgroup_size_the_translator_pins() {
    let module = |stage, subgroup_size| Module {
        module: vk::ShaderModule::null(),
        points: None,
        entry: c"main",
        stage,
        flags: vk::PipelineShaderStageCreateFlags::empty(),
        subgroup_size,
        key: crate::cache::Key::of(&[]),
    };
    let stages = [
        module(vk::ShaderStageFlags::VERTEX, None),
        module(vk::ShaderStageFlags::FRAGMENT, Some(32)),
    ];
    let mut subgroups = subgroup_sizes(&stages);
    let infos = stage_infos(&stages, &mut subgroups, false, None);
    assert_eq!(infos.len(), 2);
    assert!(infos[0].p_next.is_null(), "the vertex stage pins no size");
    let chained = infos[1]
        .p_next
        .cast::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>();
    assert!(!chained.is_null(), "the fragment stage chains its size");
    // SAFETY: the fragment stage's chain is the one structure `stage_infos` pushed, which
    // `subgroups` holds alive and nothing writes.
    let chained = unsafe { &*chained };
    assert!(
        chained.s_type
            == vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        "the chained structure is the required subgroup size's"
    );
    assert_eq!(chained.required_subgroup_size, 32);
    assert!(chained.p_next.is_null(), "one structure chained");
}

/// The fragment stage of a state with alpha to coverage or alpha to one says which, under a constant
/// no module has; its other stages, and every stage of a state with neither, say nothing.
#[test]
fn a_fragment_stage_says_its_state_s_alpha_to_coverage_and_alpha_to_one() {
    let module = |stage| Module {
        module: vk::ShaderModule::null(),
        points: None,
        entry: c"main",
        stage,
        flags: vk::PipelineShaderStageCreateFlags::empty(),
        subgroup_size: None,
        key: crate::cache::Key::of(&[]),
    };
    let stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT].map(module);
    assert_eq!(alpha_said(false, false), None);
    let mut subgroups = subgroup_sizes(&stages);
    for info in stage_infos(&stages, &mut subgroups, false, None) {
        assert!(info.p_specialization_info.is_null());
    }
    let mut each = Vec::new();
    for (coverage, one) in [(true, false), (false, true), (true, true)] {
        let said = alpha_said(coverage, one).expect("a state with either says so");
        let alpha = vk::SpecializationInfo::default()
            .map_entries(&ALPHA_SAID)
            .data(&said);
        let mut subgroups = subgroup_sizes(&stages);
        let infos = stage_infos(&stages, &mut subgroups, false, Some(&alpha));
        assert!(infos[0].p_specialization_info.is_null(), "the vertex stage");
        assert!(std::ptr::eq(infos[1].p_specialization_info, &alpha));
        let [entry] = ALPHA_SAID;
        assert_eq!((entry.constant_id, entry.offset), (u32::MAX, 0));
        assert_eq!((entry.size, alpha.data_size), (said.len(), said.len()));
        each.push(said);
    }
    each.sort_unstable();
    each.dedup();
    assert_eq!(each.len(), 3, "each of the three says another thing");
}

/// A pipeline of points takes the module a stage has for them, any other pipeline the plain one;
/// a stage without one takes its one module in both.
#[test]
fn a_pipeline_of_points_takes_the_module_for_points() {
    use ash::vk::Handle;
    let module = |plain: u64, points: Option<u64>| Module {
        module: vk::ShaderModule::from_raw(plain),
        points: points.map(vk::ShaderModule::from_raw),
        entry: c"main",
        stage: vk::ShaderStageFlags::VERTEX,
        flags: vk::PipelineShaderStageCreateFlags::empty(),
        subgroup_size: None,
        key: crate::cache::Key::of(&[]),
    };
    let stages = [module(1, Some(2)), module(3, None)];
    for (points, taken) in [(false, [1, 3]), (true, [2, 3])] {
        let mut subgroups = subgroup_sizes(&stages);
        let infos = stage_infos(&stages, &mut subgroups, points, None);
        let modules: Vec<u64> = infos.iter().map(|info| info.module.as_raw()).collect();
        assert_eq!(modules, taken, "points: {points}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{
        floats, library, pass, read, state, target, Buffers, SIDE,
    };
    use crate::tests::skips::skipped;
    use crate::tests::spirv_instructions;
    use crate::{
        ClearColor, ColorAttachmentDescriptor, Device, Error, FunctionDescriptor, PixelFormat,
        PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState,
        StageSource, TextureUsage,
    };
    use metal2vulkan::device::VkFeature;
    use metal2vulkan::error::Feature;
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::engine_dir;
    use std::collections::BTreeSet;

    /// SPIR-V's `OpEntryPoint`, `OpDecorate`, the `Fragment` execution model, the `BuiltIn`
    /// decoration and the `SubgroupSize` builtin.
    const OP_ENTRY_POINT: u32 = 15;
    const OP_DECORATE: u32 = 71;
    const FRAGMENT: u32 = 4;
    const BUILT_IN: u32 = 11;
    const SUBGROUP_SIZE: u32 = 36;

    /// On a device whose fragment stage takes a pinned size of 32, every fragment lane is below
    /// 32, as Metal's 32-wide simdgroups give (the module docs); elsewhere the test skips.
    #[test]
    fn every_device_whose_fragment_stage_pins_32_runs_its_fragments_32_wide() {
        let lanes = library(&engine_dir().join("gsm2_fragment_lanes.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                lanes.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("fragment_lanes_vertex"));
        d.fragment = Some(function("fragment_lane"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
        each_device(|name, _, device| {
            let fragment = device.core().translator.profile().subgroups().fragment;
            if !(fragment.pinnable && fragment.fits(32)) {
                skipped(name, format_args!("its fragment stage takes no pinned subgroup size of 32 (pinnable {}, sizes {}..={})", fragment.pinnable, fragment.sizes.min, fragment.sizes.max));
                return;
            }
            let made = state(name, &device, &d);
            let flat = target(&device, PixelFormat::R32Uint, TextureUsage::RENDER_TARGET);
            square(name, &device, &made, &pass(&flat, None));
            let bytes = read(&flat, 4);
            let lanes: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                .map(|&word| u32::from_le_bytes(word))
                .collect();
            assert_eq!(lanes.len(), (SIDE * SIDE) as usize);
            let highest = lanes.iter().copied().max().unwrap_or(0);
            assert!(
                highest < 32,
                "{name}: a fragment ran at lane {highest}, past Metal's 32-wide simdgroups: {lanes:?}"
            );
            println!(
                "{name}: the fragment stage pinned at 32 (sizes {}..={}); every lane below 32, \
                 the highest {highest}",
                fragment.sizes.min, fragment.sizes.max
            );
        });
    }

    /// `fragment_simd_fills` fills each pixel's four channels from words of the draw alone, and on
    /// a device whose fragment subgroups are narrower than 32 lanes its stage reads the subgroup's
    /// size (the module docs); a device without `shaderQuadControl` refuses the state.
    #[test]
    fn every_device_fills_a_fragment_simdgroup_with_words_of_the_draw() {
        let (lanes, quads) = (
            library(&engine_dir().join("gsm2_fragment_lanes.ll")),
            library(&engine_dir().join("gsm2_quad_ops.ll")),
        );
        let function = |library: &crate::Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(&lanes, "fragment_lanes_vertex"));
        d.fragment = Some(function(&quads, "fragment_simd_fills"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        // The fixture's `index_at` of each pixel, and that plus 10000: the words the draw holds.
        let held: BTreeSet<u32> = (0..SIDE)
            .flat_map(|y| (0..SIDE).map(move |x| (x + 64 * y) as f32))
            .flat_map(|x| [x, x + 10000.0])
            .map(f32::to_bits)
            .collect();
        each_device(|name, _, device| {
            let profile = device.core().translator.profile();
            let control = (profile.enabled().features).contains(&VkFeature::ShaderQuadControl);
            let fragment = profile.subgroups().fragment;
            let narrow = fragment.supported && ![32, 64, 128].into_iter().any(|s| fragment.fits(s));
            let made =
                match device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers) {
                    Ok(made) => made,
                    Err(Error::Translation {
                        error: metal2vulkan::error::Error::Unsupported(u),
                        ..
                    }) if !control => {
                        assert_eq!(u.feature, Feature::SubgroupOperations, "{name}: {u:?}");
                        skipped(name, "no quad control; the state is refused");
                        return;
                    }
                    Err(error) => panic!("{name}: {error}"),
                };
            assert!(control, "{name}: a state made without quad control");
            (made.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
            let reads_size = fragment_reads_subgroup_size(name, &device, &d);
            if narrow {
                assert!(
                    reads_size,
                    "{name}: {}-lane fragment subgroups, and the stage reads no SubgroupSize",
                    fragment.api_size
                );
            }
            let color = target(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let mut p = pass(&color, None);
            p.color_attachments[0].clear_color = ClearColor::new(-1.0, -1.0, -1.0, -1.0);
            square(name, &device, &made, &p);
            let texels = read(&color, 16);
            let words: Vec<u32> = (texels.as_chunks::<4>().0.iter())
                .map(|&word| u32::from_le_bytes(word))
                .collect();
            assert_eq!(words.len(), (4 * SIDE * SIDE) as usize);
            let strange: Vec<(usize, f32)> = (words.iter().enumerate())
                .filter(|(_, word)| !held.contains(word))
                .map(|(at, &word)| (at, f32::from_bits(word)))
                .collect();
            assert!(
                strange.is_empty(),
                "{name}: channels no pixel of the draw holds (channel index, value): {strange:?}"
            );
            println!(
                "{name}: fragment subgroups {}..={} lanes{}; every channel of {} pixels a word of \
                 the draw",
                fragment.sizes.min,
                fragment.sizes.max,
                match narrow {
                    true => ", narrower than 32 (the stage reads SubgroupSize)",
                    false => "",
                },
                SIDE * SIDE
            );
        });
    }

    /// Whether the fragment stage of `d` as `device`'s translator makes it decorates a variable
    /// as the `SubgroupSize` builtin.
    fn fragment_reads_subgroup_size(
        name: &str,
        device: &Device,
        d: &RenderPipelineDescriptor,
    ) -> bool {
        let pipeline = (device.core().translator)
            .compile_render_pipeline(d, &Budget::standard())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let words = (pipeline.stages.iter())
            .map(|stage| &stage.spirv)
            .find(|words| {
                spirv_instructions(words)
                    .iter()
                    .any(|i| i[0] & 0xffff == OP_ENTRY_POINT && i.get(1) == Some(&FRAGMENT))
            })
            .expect("a fragment stage");
        (spirv_instructions(words).iter()).any(|i| {
            i[0] & 0xffff == OP_DECORATE && i.get(2..4) == Some(&[BUILT_IN, SUBGROUP_SIZE][..])
        })
    }

    /// `made` drawn over the whole `SIDE` square of `described`'s colour attachment, two triangles of
    /// `fragment_lanes_vertex`, and the command buffer run to its completion.
    fn square(
        name: &str,
        device: &Device,
        made: &RenderPipelineState,
        described: &RenderPassDescriptor,
    ) {
        let mut buffers = Buffers::new(device);
        let positions = buffers.of(
            device,
            &floats(&[
                -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
            ]),
        );
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut encoder = (command_buffer.render_command_encoder(described))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        draw(encoder.set_render_pipeline_state(made));
        draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
        encoder.end_encoding();
        ran(name, &command_buffer);
    }
}
