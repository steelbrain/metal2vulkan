//! A state's own content holds the map of extended-range textures (`Kinds::maps`; without it
//! `LoweringInputs::no_extended_slots` and `LoweringInputs::no_extended_handles`) where a texture
//! whose codes need it lives as the state is made, under a device cfg on every device of the cfg's
//! kind:
//!
//! - what is one: a texture or view of `BGRA10_XR` or `BGR10_XR` that shaders may read through an
//!   index, and none of render-target usage alone, with no index, of `BGR10_XR_sRGB` or held in
//!   two planes;
//! - a state made before it takes its second content at its first draw or dispatch that binds one
//!   at a slot, or that may reach one through a handle while one lives, or in a `finish_pipeline`
//!   after the texture's making, once, whichever thread comes first, and one made while one lives
//!   takes none;
//! - one a `finish_pipeline` still makes as the device's last handle goes is its state's alone, so
//!   the device ends with the state;
//! - every route reads Metal's values: a kernel's slot, a fragment and a vertex function's, a
//!   texture bound between two draws of an encoder, an argument buffer, functions the consumer
//!   compiled, a state for indirect command buffers and a pass that lacks one of the state's
//!   colours.
//!
//! `llvm-as` assembles the functions; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::Gauge;
    use crate::tests::command::on_device::{each_device, PATIENCE};
    use crate::tests::draw::on_device::{
        descriptor, examples, library, pass, read, run, state, target, Buffers, SIDE,
    };
    use crate::tests::extended_range::on_device::{
        filled, texel, Readers, LANES, LANES_TEXEL, SRGB,
    };
    use crate::tests::labels::Label;
    use crate::{
        ColorAttachmentDescriptor, Device, DeviceOptions, FunctionDescriptor, Gauges, IndexClass,
        Metrics, PixelFormat, PrimitiveType, RenderPipelineDescriptor, RenderPipelineState,
        ScissorRect, StageSource, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;
    use std::sync::Barrier;
    use std::thread;

    const LINEAR: PixelFormat = PixelFormat::BGR10XR;
    const FLOAT: PixelFormat = PixelFormat::RGBA32Float;

    /// What an `RGBA8Unorm` texture of [`PLAIN_TEXEL`] reads.
    const PLAIN: [f32; 4] = [1.0, 0.0, 1.0, 0.0];
    const PLAIN_TEXEL: [u8; 4] = [255, 0, 255, 0];

    /// Asserts `got` is `want`, each lane within a driver's own conversion of a field.
    fn near(what: &str, got: [f32; 4], want: [f32; 4]) {
        assert!(
            (0..4).all(|c| (got[c] - want[c]).abs() <= 1.0 / 1024.0),
            "{what}: {got:?} for {want:?}"
        );
    }

    /// The contents made a second time for the map, and those made at an encode.
    fn made(before: &Metrics, after: &Metrics) -> [u64; 2] {
        [
            after.extended_contents - before.extended_contents,
            after.translations_at_encode - before.translations_at_encode,
        ]
    }

    /// Whether a state made now holds the map, over a device of its own for each kind of texture:
    /// it does while one whose codes need the map lives, and no longer once the last one went.
    #[test]
    fn a_state_holds_the_map_where_a_texture_of_codes_lives_as_it_is_made() {
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in crate::tests::devices_of_the_cfgs_kind(&instance) {
            for case in ["BGRA10_XR", "BGR10_XR", "a view", "a view of two planes"] {
                let what = format!("{name}: {case}");
                let device = Device::new(&physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                (device.grant_indices(IndexClass::Texture, 1, 8))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let holds = || device.core().extended(true);
                let of = |format, usage| {
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, 4, 4);
                    d.usage = usage;
                    d
                };
                let made = |d: &TextureDescriptor, index: Option<u32>| {
                    match index {
                        Some(_) => device.new_texture(d, index),
                        None => device.new_texture_for_views(d),
                    }
                    .unwrap_or_else(|error| panic!("{what}: {error}"))
                };
                let reads = TextureUsage::SHADER_READ;
                let two = PixelFormat::RGB10A82PXR10;
                let _others = [
                    made(&of(LINEAR, TextureUsage::RENDER_TARGET), Some(1)),
                    made(&of(LINEAR, reads), None),
                    made(&of(SRGB, reads), Some(2)),
                    made(&of(two, reads), Some(3)),
                    made(&of(PixelFormat::RGBA8Unorm, reads), Some(4)),
                ];
                assert!(!holds(), "{what}: no texture whose codes need the map");
                let base = match case {
                    "BGRA10_XR" => made(&of(PixelFormat::BGRA10XR, reads), Some(5)),
                    "BGR10_XR" => made(&of(LINEAR, reads), Some(5)),
                    "a view" => made(&of(SRGB, reads), Some(5)),
                    _ => made(&of(two, reads | TextureUsage::PIXEL_FORMAT_VIEW), Some(5)),
                };
                let view = case.starts_with("a view").then(|| {
                    assert!(!holds(), "{what}: the base alone");
                    base.new_texture_view(LINEAR, TextureType::Type2D, 0..1, 0..1, Some(6))
                });
                match &view {
                    // A two-plane texture has no view in one of its planes' formats.
                    Some(Err(error)) if case == "a view of two planes" => {
                        println!("{what}: refused: {error}");
                        assert!(!holds(), "{what}: refused");
                    }
                    Some(Err(error)) => panic!("{what}: {error}"),
                    Some(Ok(_)) | None => assert!(holds(), "{what}"),
                }
                drop((view, base));
                assert!(!holds(), "{what}: none lives any more");
            }
        }
    }

    /// Readers made before the first `BGR10_XR` texture: the two through an argument buffer make
    /// their second contents at their first reads of any texture while it lives, the two at a slot
    /// at their first reads of it, and none again; those through a buffer draw through their own
    /// contents once more when none lives. Readers made after it make none.
    #[test]
    fn a_state_made_before_the_first_such_texture_takes_its_second_content_at_its_first_draw() {
        let Some(libraries) = Readers::libraries() else {
            return;
        };
        each_device(Label::ExtendedContentsAtEncode, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let metrics = || device.counters().metrics();
            let readers = Readers::new(name, &device, &libraries, false);
            let plain = filled(name, &device, PixelFormat::RGBA8Unorm, 1, PLAIN_TEXEL);
            let read = |readers: &Readers, what: &str, texture: &Texture, want: [f32; 4]| {
                let before = metrics();
                for (i, got) in readers.read(name, &device, texture).into_iter().enumerate() {
                    near(&format!("{name}: {what}: reader {i}"), got, want);
                }
                made(&before, &metrics())
            };
            let none = [0, 0];
            assert_eq!(read(&readers, "none lives", &plain, PLAIN), none, "{name}");
            let linear = filled(name, &device, LINEAR, 2, LANES_TEXEL);
            let want = texel(LINEAR, LANES);
            let first = read(&readers, "one lives", &plain, PLAIN);
            assert_eq!(first, [2, 2], "{name}: the two through a buffer");
            let first = read(&readers, "the first reads", &linear, want);
            assert_eq!(first, [2, 2], "{name}: the two at a slot");
            assert!(metrics().extended_content_nanos > 0, "{name}: their time");
            for (what, texture, want) in [
                ("another texture after it", &plain, PLAIN),
                ("the second reads", &linear, want),
            ] {
                assert_eq!(read(&readers, what, texture, want), none, "{name}: {what}");
            }
            // The device's map of contents holds both contents of these functions; the later
            // states take the one with the map and look no other up at their reads.
            let lookups = metrics().content_lookups_at_encode;
            let later = Readers::new(name, &device, &libraries, false);
            assert_eq!(read(&later, "later states", &linear, want), none, "{name}");
            assert_eq!(read(&later, "later states", &plain, PLAIN), none, "{name}");
            assert_eq!(metrics().content_lookups_at_encode, lookups, "{name}");
            drop(linear);
            let live = device.core().counters.live(Gauge::CodedTextures);
            assert_eq!(live, 0, "{name}: none lives again");
            assert_eq!(read(&readers, "none again", &plain, PLAIN), none, "{name}");
            println!(
                "{name}: 4 second contents: 2 while one lives, 2 at the first reads at a slot"
            );
        });
    }

    /// `finish_pipeline` called again after the first `BGR10_XR` texture, on another thread while
    /// the states' draws and dispatches run, makes the second contents and their pipelines, once:
    /// the reads that then need them make and wait for nothing.
    #[test]
    fn a_second_finish_makes_the_content_ahead_of_the_first_draw() {
        let Some(libraries) = Readers::libraries() else {
            return;
        };
        each_device(Label::ExtendedContentsFinished, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let metrics = || device.counters().metrics();
            let readers = Readers::new(name, &device, &libraries, false);
            let finish = |readers: &Readers| {
                for kernel in &readers.kernels {
                    kernel.finish_pipeline().expect("finished");
                }
                for draw in &readers.draws {
                    draw.finish_pipeline().expect("finished");
                }
            };
            finish(&readers);
            let before = metrics();
            finish(&readers);
            let after = metrics();
            assert_eq!(made(&before, &after), [0, 0], "{name}: no such texture");
            assert_eq!(after.pipelines_created, before.pipelines_created, "{name}");

            let plain = filled(name, &device, PixelFormat::RGBA8Unorm, 1, PLAIN_TEXEL);
            for got in readers.read(name, &device, &plain) {
                near(name, got, PLAIN);
            }
            let linear = filled(name, &device, LINEAR, 2, LANES_TEXEL);
            let before = metrics();
            thread::scope(|scope| {
                let finishing = scope.spawn(|| finish(&readers));
                loop {
                    for got in readers.read(name, &device, &plain) {
                        near(name, got, PLAIN);
                    }
                    if finishing.is_finished() {
                        break;
                    }
                }
                finishing.join().expect("the finishing thread");
            });
            let finished = metrics();
            // A reader through a buffer may need its content before the finish comes to it.
            let [contents, encoded] = made(&before, &finished);
            assert_eq!(contents, 4, "{name}: the finish's and the reads'");
            assert!(encoded <= 2, "{name}: {encoded} made by the reads");
            finish(&readers);
            let again = metrics();
            assert_eq!(made(&finished, &again), [0, 0], "{name}: a third call");
            assert_eq!(again.pipelines_created, finished.pipelines_created);
            for got in readers.read(name, &device, &linear) {
                near(name, got, texel(LINEAR, LANES));
            }
            let read = metrics();
            assert_eq!(made(&again, &read), [0, 0], "{name}: the first reads");
            assert_eq!(
                (read.pipelines_created, read.first_use_waits),
                (again.pipelines_created, again.first_use_waits),
                "{name}: the reads made and waited for no pipeline"
            );
            println!("{name}: 4 second contents, {encoded} of them at a read before the finish");
        });
    }

    /// States outlive every handle of the device while a `finish_pipeline` of each, which found a
    /// `BGR10_XR` texture alive, still makes the state's second content. The test gives that order
    /// by the count of such textures, raised once the device is torn down: the device's map keeps
    /// none of the contents, and the device goes with the last state.
    #[test]
    fn contents_made_after_the_teardown_go_with_their_states() {
        let Some(libraries) = Readers::libraries() else {
            return;
        };
        each_device(Label::ExtendedContentsTornDown, |name, instance, device| {
            let counters = device.counters();
            let (kernels, draws) = {
                let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
                let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
                let readers = Readers::new(name, &device, &libraries, false);
                let Readers { kernels, draws, .. } = readers;
                (kernels, draws)
            };
            assert_eq!(device.handles(), 1, "{name}: the test's");
            let before = counters.metrics();
            drop(device);
            counters.rise(Gauge::CodedTextures);
            for kernel in &kernels {
                kernel.finish_pipeline().expect("finished");
            }
            for draw in &draws {
                draw.finish_pipeline().expect("finished");
            }
            counters.fall(Gauge::CodedTextures);
            let after = counters.metrics();
            assert_eq!(made(&before, &after), [4, 0], "{name}: one a state");
            assert_eq!(
                counters.gauges().kernel_entries,
                0,
                "{name}: kept past the teardown, each holding the device"
            );
            drop((kernels, draws));
            assert!(
                instance.wait_until_devices_torn_down(PATIENCE),
                "{name}: gone with its last state"
            );
            assert_eq!(counters.gauges(), Gauges::default(), "{name}");
        });
    }

    /// Two threads whose first reads of the first `BGR10_XR` texture come at once make each
    /// state's second content once between them, and both read Metal's values.
    #[test]
    fn two_threads_that_first_need_the_content_at_once_make_it_once() {
        let Some(libraries) = Readers::libraries() else {
            return;
        };
        each_device(Label::ExtendedContentsAtOnce, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let readers = Readers::new(name, &device, &libraries, false);
            let linear = filled(name, &device, LINEAR, 1, LANES_TEXEL);
            let before = device.counters().metrics();
            let start = Barrier::new(2);
            thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        start.wait();
                        let encoded = readers.encode(name, &device, &linear);
                        for answer in &encoded.answers {
                            assert!(answer.is_ok(), "{name}: {answer:?}");
                        }
                        run(name, &encoded.command_buffer);
                    });
                }
            });
            let after = device.counters().metrics();
            assert_eq!(made(&before, &after), [4, 4], "{name}: one a state");
            for got in readers.read(name, &device, &linear) {
                near(name, got, texel(LINEAR, LANES));
            }
            println!("{name}: 2 threads, 4 states, 4 second contents");
        });
    }

    /// The function `name` of `library`.
    fn function(library: &crate::Library, name: &str) -> StageSource {
        let function = library.function(name).expect("the function");
        StageSource::Function(FunctionDescriptor::new(function))
    }

    /// Three draws of `state` in one encoder, each over a column of a target of its own: over
    /// `textures[0]`, `textures[1]` and `textures[0]` again, at texture slot 0 of the vertex
    /// function where `vertex`, else the fragment function's. Each column's colour.
    fn columns(
        name: &str,
        device: &Device,
        (state, vertex): (&RenderPipelineState, bool),
        textures: [&Texture; 2],
    ) -> [[f32; 4]; 3] {
        let step = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        let color = target(device, FLOAT, TextureUsage::RENDER_TARGET);
        let mut buffers = Buffers::new(device);
        let floats = crate::tests::draw::on_device::floats;
        let positions = buffers.of(device, &floats(&[-1., -1., 3., -1., -1., 3.]));
        let colors = buffers.of(device, &floats(&[0.0; 12]));
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        step(encoder.set_render_pipeline_state(state));
        if !vertex {
            step(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            step(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        }
        for (x, texture) in [textures[0], textures[1], textures[0]].iter().enumerate() {
            encoder.set_scissor_rect(ScissorRect {
                x: x as u64,
                y: 0,
                width: 1,
                height: u64::from(SIDE),
            });
            match vertex {
                true => step(encoder.set_vertex_texture(Some(texture), 0)),
                false => step(encoder.set_fragment_texture(Some(texture), 0)),
            }
            step(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        }
        encoder.end_encoding();
        run(name, &command_buffer);
        let texels = read(&color, 16);
        std::array::from_fn(|x| {
            std::array::from_fn(|c| {
                let at = 16 * x + 4 * c;
                f32::from_le_bytes(std::array::from_fn(|b| texels[at + b]))
            })
        })
    }

    /// States made before the first `BGR10_XR` texture, each drawing over another texture, over it
    /// and over the other again in one encoder: a fragment function's slot, a vertex function's, a
    /// pass that lacks the state's second colour, and a state for indirect command buffers, which
    /// holds the map from its making and makes no second content. Then the readers whose functions
    /// the consumer compiled, which hold it too.
    #[test]
    fn every_route_to_a_slot_reads_the_first_such_texture_as_metal_does() {
        let (Some(examples), Some(direct), Some(libraries)) = (
            examples(),
            library(&fixtures_dir().join("examples/icb_direct_arguments.ll")),
            Readers::libraries(),
        ) else {
            return;
        };
        let fragment = descriptor(&examples, "first_texel_fragment", FLOAT);
        let mut vertex = RenderPipelineDescriptor::new(function(&direct, "texture_vertex"));
        vertex.fragment = Some(function(&direct, "plain_fragment"));
        vertex.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FLOAT));
        let mut lacking = fragment.clone();
        lacking.color_attachments[1] = Some(ColorAttachmentDescriptor::new(FLOAT));
        let mut commands = fragment.clone();
        commands.support_indirect_command_buffers = true;
        let cases = [
            ("a fragment slot", &fragment, false, 1),
            ("a vertex slot", &vertex, true, 1),
            // Its content is the first case's, made there.
            ("a pass that lacks a colour", &lacking, false, 0),
            ("a state for command buffers", &commands, false, 0),
        ];
        each_device(Label::ExtendedContentsRoutes, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let states = cases.map(|(_, d, _, _)| state(name, &device, d));
            let compiled = Readers::new(name, &device, &libraries, true);
            let plain = filled(name, &device, PixelFormat::RGBA8Unorm, 1, PLAIN_TEXEL);
            let linear = filled(name, &device, LINEAR, 2, LANES_TEXEL);
            let want = texel(LINEAR, LANES);
            for ((case, _, vertex, contents), state) in cases.into_iter().zip(&states) {
                let what = format!("{name}: {case}");
                for contents in [contents, 0] {
                    let before = device.counters().metrics();
                    let got = columns(&what, &device, (state, vertex), [&plain, &linear]);
                    for (got, want) in got.into_iter().zip([PLAIN, want, PLAIN]) {
                        near(&what, got, want);
                    }
                    let after = device.counters().metrics();
                    assert_eq!(made(&before, &after)[0], contents, "{what}");
                }
            }
            let before = device.counters().metrics();
            for got in compiled.read(name, &device, &linear) {
                near(name, got, want);
            }
            let after = device.counters().metrics();
            assert_eq!(made(&before, &after), [0, 0], "{name}: compiled functions");
            println!("{name}: 5 routes read BGR10_XR at a slot of states made before it");
        });
    }
}
