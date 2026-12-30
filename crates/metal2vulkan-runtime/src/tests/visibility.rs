//! Visibility results (`setVisibilityResultMode:offset:`), under a device cfg on every device of the
//! cfg's kind, each pass an 8 by 8 `RGBA8Unorm` target that `colored_vertex` and
//! `colored_fragment` draw into, its visibility result buffer starting as `0xaa` bytes:
//!
//! - `Counting` writes the samples its draws pass, the CPU's count of the pixels each triangle
//!   covers at one sample: 64 for the whole target, 32 for its top half, three instances three
//!   times that, 0 for a triangle that covers no pixel and for a mode with no draw. `Boolean`
//!   writes a nonzero word where a sample passed, else 0, and its queries are not begun precise,
//!   as those of `Counting` are. `Disabled` counts nothing, and an offset no mode took keeps its
//!   bytes, a second pass rewriting only its own offset.
//! - A command buffer takes its occlusion queries from pools the device lends it and takes back as
//!   it retires, or as it drops uncommitted: 17 held at once are 17 pools, of which the device
//!   keeps 16 free and destroys the rest; a later command buffer of 300 modes takes two of them
//!   again, and makes none.
//! - Every word is written where copies of the results lie beside each other in one line of
//!   memory: 257 modes up from the buffer's second word, a word past them first, three pools'
//!   modes, a gap in a run, one result before many; the pass has one barrier more for each such
//!   meeting, and none more where one copy takes them all or each copy is of one result.
//! - 200 command buffers, one after another, each a pass that sets a `Counting` mode and draws,
//!   take one pool again and again: the pools read 1 after the 100th and the 200th, and 0 once
//!   the device drops.
//! - A mode's result counts every draw of its segment across memory barriers after draws that
//!   wrote memory, which end the rendering: `Counting` and `Boolean` across one barrier, across two,
//!   across two barriers with no draw after the second, after a barrier before its first draw, and
//!   in an `Accumulate` pass of the same command buffer, added into the word; each barrier while a
//!   query counted splits it (`Metrics::visibility_queries_split`), and each summed result is a
//!   record of the sum kernel (`Metrics::visibility_results_summed`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{each_device, within};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, readable, state, target, Buffers, BLUE,
    };
    use crate::texture::TextureObject;
    use crate::visibility::BEGINS;
    use crate::{
        Buffer, ColorAttachmentDescriptor, Error, FunctionDescriptor, IndexClass, PixelFormat,
        PrimitiveType, Refusal, RenderCommandEncoder, RenderPipelineDescriptor, StageSource,
        TextureUsage, VisibilityResultMode, VisibilityResultType,
    };
    use ash::vk;
    use metal2vulkan_devtools::engine_dir;

    /// A word no mode wrote.
    const UNWRITTEN: u64 = 0xaaaa_aaaa_aaaa_aaaa;

    /// The fixture's triangles for `colored_vertex`: the top half of clip space, the whole of it,
    /// and one of no area, three vertices each, all blue.
    fn triangles(device: &crate::Device, buffers: &mut Buffers) -> (Buffer, Buffer) {
        let top = [-1.0, 0.0, 3.0, 0.0, -1.0, 4.0];
        let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let none = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let positions: Vec<f32> = [top, whole, none].concat();
        let colors: Vec<f32> = [BLUE; 9].concat();
        (
            buffers.of(device, &floats(&positions)),
            buffers.of(device, &floats(&colors)),
        )
    }

    /// The first vertex of each triangle of [`triangles`].
    const TOP: u32 = 0;
    const WHOLE: u32 = 3;
    const NONE: u32 = 6;

    /// The 64-bit words of `buffer`, `count` of them.
    fn words(buffer: &Buffer, count: usize) -> Vec<u64> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds `count` words, which the finished command buffers wrote and
        // whose writes reach the host.
        let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 8 * count) };
        (bytes.as_chunks::<8>().0.iter())
            .map(|word| u64::from_le_bytes(*word))
            .collect()
    }

    /// [`words`], those at the places `booleans` as 1 where they are nonzero: a `Boolean` mode's
    /// word where a sample passed is the device's choice.
    fn with_booleans(buffer: &Buffer, count: usize, booleans: &[usize]) -> Vec<u64> {
        let mut words = words(buffer, count);
        for &at in booleans {
            words[at] = u64::from(words[at] != 0);
        }
        words
    }

    /// `result` as text, for comparing errors.
    fn text(result: Result<(), Error>) -> String {
        format!("{result:?}")
    }

    /// A refusal of `refusal`, as text.
    fn refused(refusal: Refusal) -> String {
        text(Err(Error::Refused(refusal)))
    }

    /// `Counting` counts the samples its draws pass, in precise queries; `Boolean` writes whether
    /// one passed, in queries that are not; `Disabled` counts none; an offset no mode took keeps
    /// its bytes; offsets 0 to 32, one run, and 56, another, are copied
    /// at the pass's end; a second pass rewrites its own offset alone.
    #[test]
    fn every_device_counts_the_samples_each_mode_s_draws_pass() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 64]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let encoder = |command_buffer: &crate::CommandBuffer| {
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder
            };
            let draw = |encoder: &mut RenderCommandEncoder, first: u32, instances: u32| {
                ok(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, instances, 0))
            };
            let (counting, boolean, disabled) = (
                VisibilityResultMode::Counting,
                VisibilityResultMode::Boolean,
                VisibilityResultMode::Disabled,
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = encoder(&command_buffer);
            BEGINS.with(|begins| begins.borrow_mut().clear());
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(counting, 8));
            draw(&mut e, TOP, 1);
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(boolean, 16));
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(boolean, 24));
            draw(&mut e, NONE, 1);
            ok(e.set_visibility_result_mode(counting, 32));
            ok(e.set_visibility_result_mode(disabled, 40));
            draw(&mut e, WHOLE, 1);
            ok(e.set_visibility_result_mode(counting, 56));
            draw(&mut e, WHOLE, 3);
            e.end_encoding();
            let begins = BEGINS.with(|begins| begins.take());
            let precise: Vec<bool> = (begins.iter())
                .map(|&control| control == vk::QueryControlFlags::PRECISE)
                .collect();
            assert_eq!(
                precise,
                [true, true, false, false, true, true],
                "{name}: which queries are precise, of the modes at offsets 0 to 32 and 56"
            );
            ran(name, &command_buffer);
            // `Boolean` writes a nonzero word, read here as 1, where a sample passed.
            let first = [64, 96, 1, 0, 0, UNWRITTEN, UNWRITTEN, 192];
            assert_eq!(
                with_booleans(&visibility, 8, &[2, 3]),
                first,
                "{name}: the first pass's words"
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = encoder(&command_buffer);
            ok(e.set_visibility_result_mode(counting, 48));
            draw(&mut e, TOP, 1);
            e.end_encoding();
            ran(name, &command_buffer);
            let second = [64, 96, 1, 0, 0, UNWRITTEN, 32, 192];
            assert_eq!(
                with_booleans(&visibility, 8, &[2, 3]),
                second,
                "{name}: the second pass's words"
            );
            println!("{name}: visibility results {second:x?}");
        });
    }

    /// A command buffer's pools come from the device and go back as it retires or drops: 17
    /// command buffers that each set a mode, held at once, hold 17 pools; dropped uncommitted,
    /// the device keeps 16 free and destroys one. A command buffer of 300 modes in one encoder,
    /// whose queries fill one pool and start a second, takes two of the free ones, makes none,
    /// and writes 0 at each of the 300 offsets, a mode with no draw counting none; after it
    /// retires the device holds 16 again, and none once it drops.
    #[test]
    fn every_device_takes_back_and_bounds_its_occlusion_pools() {
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let visibility = buffers.of(&device, &[0xaa; 8 * 301]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(32).expect("a queue");
            let counters = device.counters();
            let pools = || counters.gauges().occlusion_pools;
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let encode = |modes: u64| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                for at in 0..modes {
                    ok(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 8 * at));
                }
                encoder.end_encoding();
                command_buffer
            };
            assert_eq!(pools(), 0, "{name}: a new device's pools");
            let held: Vec<_> = (0..17).map(|_| encode(1)).collect();
            assert_eq!(pools(), 17, "{name}: one pool for each command buffer");
            drop(held);
            assert_eq!(pools(), 16, "{name}: the pools kept free");
            let command_buffer = encode(300);
            assert_eq!(pools(), 16, "{name}: 300 queries from two free pools");
            ran(name, &command_buffer);
            drop(command_buffer);
            within("the pools' return", || pools() == 16);
            let mut want = vec![0; 300];
            want.push(UNWRITTEN);
            assert_eq!(words(&visibility, 301), want, "{name}: the 300 words");
            println!("{name}: 17 pools held, 16 kept free, 300 queries from two of them");
        });
    }

    /// The words of a pass whose results several copies take, side by side: a command buffer's
    /// queries are 256 a pool, one copy takes those of one pool at offsets that follow each other,
    /// and a barrier goes between two that meet in one line of memory (`crate::visibility`), one
    /// of several results. Each mode counts its own draw, as many instances as its place in the
    /// pass gives, in a `Reset` pass, whose words are copied in place, and in an `Accumulate`
    /// pass, whose counts lie in a page of the ring, one behind the other whatever their offsets.
    #[test]
    fn every_device_writes_every_word_of_results_copied_side_by_side() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        // The words the modes take, in order, and the barriers between their copies in place.
        let up = |from: u64, count: u64| from..from + count;
        let passes: [(&str, Vec<u64>, u64); 7] = [
            ("one pool's words", up(1, 256).collect(), 0),
            ("a second pool's first word", up(1, 257).collect(), 1),
            ("three pools' words", up(1, 600).collect(), 2),
            (
                "the last word first",
                [256].into_iter().chain(up(0, 256)).collect(),
                1,
            ),
            ("a gap", up(0, 20).chain([21]).collect(), 1),
            (
                "one before many",
                [0].into_iter().chain(up(2, 20)).collect(),
                1,
            ),
            (
                "each apart from the next",
                up(0, 20).map(|n| 2 * n).collect(),
                0,
            ),
        ];
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::sized(&device, 1 << 17);
            let (positions, colors) = triangles(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for kind in [
                VisibilityResultType::Reset,
                VisibilityResultType::Accumulate,
            ] {
                let mut least = 0;
                // The first pass once more ahead of them all, for what a device does once.
                let turns = passes.iter().take(1).chain(&passes);
                for (turn, (what, places, between)) in turns.enumerate() {
                    let what = format!("{name}: {kind:?}: {what}");
                    let visibility = buffers.of(&device, &[0xaa; 8 * 602]);
                    let before = device.counters().metrics().other_barriers;
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut into = pass(&color, None);
                    into.visibility_result_buffer = Some(visibility.clone());
                    into.visibility_result_type = kind;
                    let mut encoder = (command_buffer.render_command_encoder(&into))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    ok(encoder.set_render_pipeline_state(&state));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    let mut want = vec![UNWRITTEN; 602];
                    for (n, &at) in places.iter().enumerate() {
                        let instances = 1 + n as u32 % 3;
                        let mode = VisibilityResultMode::Counting;
                        ok(encoder.set_visibility_result_mode(mode, 8 * at));
                        let whole = PrimitiveType::Triangle;
                        ok(encoder.draw_primitives(whole, WHOLE, 3, instances, 0));
                        let word = &mut want[at as usize];
                        *word = 64 * u64::from(instances);
                        if kind == VisibilityResultType::Accumulate {
                            *word += UNWRITTEN;
                        }
                    }
                    encoder.end_encoding();
                    ran(&what, &command_buffer);
                    let got = words(&visibility, 602);
                    let lost: Vec<_> = (0..602).filter(|&at| got[at] != want[at]).collect();
                    assert_eq!(
                        lost, [0; 0],
                        "{what}: words that are not the pass's: {got:x?}"
                    );
                    let barriers = device.counters().metrics().other_barriers - before;
                    match turn {
                        0 => {}
                        1 => least = barriers,
                        // In a page of the ring the counts lie elsewhere, and meet elsewhere.
                        _ if kind == VisibilityResultType::Accumulate => {}
                        _ => assert_eq!(barriers, least + between, "{what}: barriers"),
                    }
                }
            }
            println!("{name}: every word of results copied side by side");
        });
    }

    /// 200 command buffers, each a pass that sets a `Counting` mode and draws the whole target,
    /// run one after another: each takes the pool the last gave back as it retired, so the
    /// device's pools read 1 after the 100th and after the 200th, the word 64; and 0 once the
    /// device drops.
    #[test]
    fn every_device_s_occlusion_pools_stay_flat_over_200_passes_and_end_with_it() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 8]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut at = Vec::new();
            for iteration in 1..=200 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                let mut e = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(e.set_render_pipeline_state(&state));
                ok(e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(e.set_vertex_buffer(Some(&colors), 0, 1));
                ok(e.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
                e.end_encoding();
                ran(name, &command_buffer);
                if iteration == 100 || iteration == 200 {
                    at.push(counters.gauges().occlusion_pools);
                }
            }
            assert_eq!(
                at,
                [1, 1],
                "{name}: the pools after the 100th and the 200th"
            );
            assert_eq!(words(&visibility, 1), [64], "{name}: the word");
            drop((state, buffers, positions, colors, visibility, color, queue));
            drop(device);
            assert_eq!(
                counters.gauges().occlusion_pools,
                0,
                "{name}: the pools at the device's drop"
            );
            println!("{name}: 200 passes flat at 1 pool after the 100th and the 200th; 0 at drop");
        });
    }

    /// Metal's refusals of a mode, each leaving the encoder's mode as it was: no visibility result
    /// buffer, an offset off a multiple of 8, past the buffer, taken before in the encoder, and
    /// one at a byte of the buffer's allocation off a multiple of 8. `Disabled` takes any offset
    /// with no buffer. The mode set after them counts the encoder's draw.
    #[test]
    fn every_device_refuses_what_metal_refuses_of_a_visibility_mode() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 16]);
            let skewed = buffers.at(&device, &[0xaa; 16], 4);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let counting = VisibilityResultMode::Counting;
            // No buffer: `Disabled` at any offset, and no other mode.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_visibility_result_mode(VisibilityResultMode::Disabled, 1 << 40));
            assert_eq!(
                text(e.set_visibility_result_mode(VisibilityResultMode::Boolean, 0)),
                refused(Refusal::NoVisibilityResultBuffer),
                "{name}: no buffer"
            );
            e.end_encoding();
            ran(name, &command_buffer);
            // A buffer whose allocation byte is off a multiple of 8.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(skewed.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (_, at) = crate::buffer::BufferObject::device_range(&skewed);
            assert_eq!(
                text(e.set_visibility_result_mode(counting, 8)),
                refused(Refusal::ArgumentPlace {
                    place: at + 8,
                    alignment: 8
                }),
                "{name}: a skewed buffer"
            );
            e.end_encoding();
            ran(name, &command_buffer);
            // Offsets off 8, past the buffer and taken again.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_render_pipeline_state(&state));
            ok(e.set_vertex_buffer(Some(&positions), 0, 0));
            ok(e.set_vertex_buffer(Some(&colors), 0, 1));
            for offset in [4, 16, u64::MAX - 7] {
                assert_eq!(
                    text(e.set_visibility_result_mode(counting, offset)),
                    refused(Refusal::VisibilityResultOffset { offset, length: 16 }),
                    "{name}: offset {offset}"
                );
            }
            ok(e.set_visibility_result_mode(counting, 0));
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.set_visibility_result_mode(VisibilityResultMode::Disabled, 0));
            assert_eq!(
                text(e.set_visibility_result_mode(VisibilityResultMode::Boolean, 0)),
                refused(Refusal::VisibilityResultOffsetTaken { offset: 0 }),
                "{name}: offset 0 again"
            );
            ok(e.set_visibility_result_mode(counting, 8));
            ok(e.draw_primitives(PrimitiveType::Triangle, TOP, 3, 1, 0));
            e.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(words(&visibility, 2), [64, 32], "{name}: the words");
            println!("{name}: Metal's refusals of a visibility mode refused");
        });
    }

    /// The memory-writing pipeline [`every_device_counts_a_mode_s_draws_across_memory_barriers`]
    /// draws with: `cfb_ts_full`'s triangle over the whole target, through `cfb_ts_write_bytes`,
    /// which writes one word of its buffer at pixel (0, 0) of an 8 by 8 target.
    fn writing(library: &crate::Library) -> RenderPipelineDescriptor {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("cfb_ts_full"));
        d.fragment = Some(function("cfb_ts_write_bytes"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d
    }

    /// A mode's result counts every draw of its segment, each a whole 8 by 8 target, across memory
    /// barriers after draws that wrote memory, which end the pass's rendering: `Counting` across
    /// one (128) and two (192), `Boolean` across one (nonzero), `Counting` across two
    /// barriers with no draw after them (64), and after a barrier that orders nothing, before its
    /// first draw (64); then an `Accumulate` pass in the same command buffer adds a `Counting`
    /// result across a barrier (128) to the first word. The fragment function wrote its word.
    #[test]
    fn every_device_counts_a_mode_s_draws_across_memory_barriers() {
        let library = library(&engine_dir().join("cfb_tile_shadows.ll"));
        let d = writing(&library);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let counters = device.counters();
            let before = counters.metrics();
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0; 64]);
            let visibility = buffers.of(&device, &[0xaa; 48]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let (counting, boolean) = (
                VisibilityResultMode::Counting,
                VisibilityResultMode::Boolean,
            );
            let at: Vec<u8> = [0u32, 4].iter().flat_map(|w| w.to_le_bytes()).collect();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = |kind: VisibilityResultType| {
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                d.visibility_result_type = kind;
                let mut e = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(e.set_render_pipeline_state(&state));
                ok(e.set_fragment_buffer(Some(&out), 0, 0));
                ok(e.set_fragment_bytes(&at, 1));
                e
            };
            let draw = |e: &mut RenderCommandEncoder| {
                ok(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
            };
            let mut e = encoder(VisibilityResultType::Reset);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e);
            ok(e.memory_barrier());
            draw(&mut e);
            ok(e.set_visibility_result_mode(boolean, 8));
            draw(&mut e);
            ok(e.memory_barrier());
            draw(&mut e);
            ok(e.set_visibility_result_mode(counting, 16));
            draw(&mut e);
            ok(e.memory_barrier());
            ok(e.memory_barrier());
            ok(e.set_visibility_result_mode(counting, 24));
            ok(e.memory_barrier());
            draw(&mut e);
            ok(e.set_visibility_result_mode(counting, 32));
            draw(&mut e);
            ok(e.memory_barrier());
            draw(&mut e);
            ok(e.memory_barrier());
            draw(&mut e);
            e.end_encoding();
            let mut e = encoder(VisibilityResultType::Accumulate);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e);
            ok(e.memory_barrier());
            draw(&mut e);
            e.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(
                with_booleans(&visibility, 6, &[1]),
                [256, 1, 64, 64, 192, UNWRITTEN],
                "{name}: the words"
            );
            assert_eq!(words(&out, 1), [0xa533_0000], "{name}: the fragment's word");
            let after = counters.metrics();
            // One split at offsets 0, 8 and 16, two at 32, and one in the `Accumulate` pass; the
            // results summed are those of offsets 0, 8, 16 and 32, and the `Accumulate` pass's.
            assert_eq!(
                after.visibility_queries_split - before.visibility_queries_split,
                6,
                "{name}: the queries split"
            );
            assert_eq!(
                after.visibility_results_summed - before.visibility_results_summed,
                5,
                "{name}: the results summed"
            );
            println!("{name}: modes counted across memory barriers that ended the rendering");
        });
    }

    /// A word whose low half a count of 64 takes past 32 bits.
    const CARRY: u64 = 0xffff_fff8;

    /// A word that a count of 64 would take past 64 bits, were the count added to all of it.
    const WRAP: u64 = u64::MAX - 7;

    /// An `Accumulate` pass adds each `Counting` result into its word's low 32 bits, which wrap
    /// there, its high 32 bits kept, and ORs each `Boolean` result (a nonzero word) into its word;
    /// a mode with no draw, or whose draw passes no sample, keeps the word. A second `Accumulate`
    /// pass in the same command buffer, and a third in the next, add to the words the first left,
    /// and a `Reset` pass after them writes its result in place.
    #[test]
    fn every_device_adds_an_accumulate_pass_s_results_into_their_words() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let counters = device.counters();
            let before = counters.metrics();
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let start: [u64; 8] = [100, 5, 7, CARRY, WRAP, 0, 2, 9];
            let bytes: Vec<u8> = start.iter().flat_map(|w| w.to_le_bytes()).collect();
            let visibility = buffers.of(&device, &bytes);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let (counting, boolean) = (
                VisibilityResultMode::Counting,
                VisibilityResultMode::Boolean,
            );
            let encoder = |command_buffer: &crate::CommandBuffer, kind: VisibilityResultType| {
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                d.visibility_result_type = kind;
                let mut e = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(e.set_render_pipeline_state(&state));
                ok(e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(e.set_vertex_buffer(Some(&colors), 0, 1));
                e
            };
            let draw = |e: &mut RenderCommandEncoder, first: u32| {
                ok(e.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0))
            };
            let accumulate = VisibilityResultType::Accumulate;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = encoder(&command_buffer, accumulate);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(counting, 8));
            draw(&mut e, NONE);
            ok(e.set_visibility_result_mode(counting, 16));
            ok(e.set_visibility_result_mode(counting, 24));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(counting, 32));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(boolean, 40));
            draw(&mut e, WHOLE);
            ok(e.set_visibility_result_mode(boolean, 48));
            draw(&mut e, NONE);
            ok(e.set_visibility_result_mode(boolean, 56));
            e.end_encoding();
            let mut e = encoder(&command_buffer, accumulate);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, TOP);
            ok(e.set_visibility_result_mode(boolean, 48));
            draw(&mut e, TOP);
            e.end_encoding();
            ran(name, &command_buffer);
            let first = [196, 5, 7, 56, 0xffff_ffff_0000_0038, 1, 1, 9];
            assert_eq!(
                with_booleans(&visibility, 8, &[5, 6]),
                first,
                "{name}: the first command buffer's words"
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = encoder(&command_buffer, accumulate);
            ok(e.set_visibility_result_mode(counting, 0));
            draw(&mut e, WHOLE);
            e.end_encoding();
            let mut e = encoder(&command_buffer, VisibilityResultType::Reset);
            ok(e.set_visibility_result_mode(counting, 8));
            draw(&mut e, TOP);
            e.end_encoding();
            ran(name, &command_buffer);
            let second = [260, 32, 7, 56, 0xffff_ffff_0000_0038, 1, 1, 9];
            assert_eq!(
                with_booleans(&visibility, 8, &[5, 6]),
                second,
                "{name}: the second command buffer's words"
            );
            // Each mode of the three `Accumulate` passes; the `Reset` pass's is copied in place.
            let after = counters.metrics();
            let summed = after.visibility_results_summed - before.visibility_results_summed;
            assert_eq!(summed, 11, "{name}: the results summed");
            // The first pass's end made the sum kernel's pipeline, for the later passes too.
            let waits = after.first_use_own_waits - before.first_use_own_waits;
            assert_eq!(waits, 1, "{name}: waits for a kernel of the runtime's own");
            println!("{name}: Accumulate passes summed into {second:x?}");
        });
    }

    /// The sums past a page of the ring (`crate::visibility::PAGE`, 64 KiB): an `Accumulate`
    /// pass of 2,100 `Counting` modes, a record and a count each (2,048 a page), adds each mode's
    /// samples into its word through two pages; a `Reset` mode split by 8,200 memory barriers
    /// counts 8,201 draws in 8,201 queries (8,189 a page beside its record, 33 pools), its record
    /// going on in a second page that adds to the first's sum.
    #[test]
    fn every_device_sums_results_past_a_page() {
        let library = library(&engine_dir().join("cfb_tile_shadows.ll"));
        let d = writing(&library);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let counters = device.counters();
            let before = counters.metrics();
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0; 64]);
            const MODES: u64 = 2_100;
            const SPLITS: u64 = 8_200;
            let start: Vec<u8> = (0..MODES).flat_map(|n| n.to_le_bytes()).collect();
            let modes = buffers.of(&device, &start);
            let split = buffers.of(&device, &[0xaa; 16]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let counting = VisibilityResultMode::Counting;
            let at: Vec<u8> = [0u32, 4].iter().flat_map(|w| w.to_le_bytes()).collect();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = |visibility: &Buffer, kind: VisibilityResultType| {
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(visibility.clone());
                d.visibility_result_type = kind;
                let mut e = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(e.set_render_pipeline_state(&state));
                ok(e.set_fragment_buffer(Some(&out), 0, 0));
                ok(e.set_fragment_bytes(&at, 1));
                e
            };
            let draw = |e: &mut RenderCommandEncoder| {
                ok(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
            };
            let mut e = encoder(&modes, VisibilityResultType::Accumulate);
            for n in 0..MODES {
                ok(e.set_visibility_result_mode(counting, 8 * n));
                draw(&mut e);
            }
            e.end_encoding();
            let mut e = encoder(&split, VisibilityResultType::Reset);
            ok(e.set_visibility_result_mode(counting, 0));
            for _ in 0..SPLITS {
                draw(&mut e);
                ok(e.memory_barrier());
            }
            draw(&mut e);
            e.end_encoding();
            ran(name, &command_buffer);
            let want: Vec<u64> = (0..MODES).map(|n| n + 64).collect();
            assert_eq!(
                words(&modes, MODES as usize),
                want,
                "{name}: the Accumulate pass's words"
            );
            let count = 64 * (SPLITS + 1);
            assert_eq!(
                words(&split, 2),
                [count, UNWRITTEN],
                "{name}: the split mode's word"
            );
            let after = counters.metrics();
            assert_eq!(
                after.visibility_queries_split - before.visibility_queries_split,
                SPLITS,
                "{name}: the queries split"
            );
            // Each `Accumulate` mode's record, and the split mode's two, one a page.
            assert_eq!(
                after.visibility_results_summed - before.visibility_results_summed,
                MODES + 2,
                "{name}: the records summed"
            );
            println!(
                "{name}: {MODES} Accumulate modes summed through two pages; a mode split \
                 {SPLITS} times counted {count} samples through two pages"
            );
        });
    }

    /// While a mode's query counts the draws, a draw that reads its pass's attachment through a
    /// texture, which ends the rendering first (a move to the feedback layout, or a copy into the
    /// attachment's shadow), splits the query, and its samples count in the mode's word with the
    /// draw's before it (128); after the next mode set the same read ends the rendering, if at
    /// all, before its query begins (64). A read in place, on a device without the loop whose
    /// target takes the input usage, ends no rendering, but the barrier inside it that orders the
    /// pass's clear before the first such read splits the query too; the second owes none.
    #[test]
    fn every_device_counts_an_attachment_read_while_a_mode_counts() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let own = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 16]);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let in_place = !device.core().capabilities.feedback_loop && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.metrics().visibility_queries_split;
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let counting = VisibilityResultMode::Counting;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_vertex_buffer(Some(&positions), 0, 0));
            ok(e.set_vertex_buffer(Some(&colors), 0, 1));
            ok(e.set_fragment_texture(Some(&color), 0));
            ok(e.set_render_pipeline_state(&plain));
            ok(e.set_visibility_result_mode(counting, 0));
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.set_render_pipeline_state(&own));
            let read = |e: &mut RenderCommandEncoder| {
                ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0))
            };
            read(&mut e);
            ok(e.set_visibility_result_mode(counting, 8));
            read(&mut e);
            e.end_encoding();
            ran(name, &command_buffer);
            let splits = counters.metrics().visibility_queries_split - before;
            assert_eq!(splits, 1, "{name}: the queries split");
            assert_eq!(words(&visibility, 2), [128, 64], "{name}: the words");
            match in_place {
                true => println!("{name}: a clear's barrier split a mode's query, both counted"),
                false => println!("{name}: an attachment read split a mode's query, both counted"),
            }
        });
    }

    /// While a mode's query counts the draws, a read at the fragment's own pixel after a memory
    /// barrier, which a by-region barrier inside the rendering orders (through the feedback loop
    /// once the image is in the feedback layout, or in place through an input attachment), ends
    /// the query before that barrier, and the read's draw begins the next: no query spans a
    /// barrier inside the rendering. A `Counting` mode counts a plain draw and two own-pixel reads
    /// of the whole target, a memory barrier between the reads: its word holds 192, the three
    /// draws' samples. A `Boolean` mode after it, after a further memory barrier, counts an
    /// own-pixel read of the whole target, then, after another, one of a triangle of no area: its
    /// word is nonzero, as a sample passed before the barrier. The queries split, and the by-region
    /// barriers: through the loop, 3 (the first read's move ends the rendering, the `Counting`
    /// mode's second read's barrier splits, and the `Boolean` mode's second read's) and 3; in
    /// place, 3 and 4 (the `Counting` mode's first read's barrier, for the pass's clear, splits
    /// too, and the `Boolean` mode's first read's does not), or 1 and 1, the clear's, where the
    /// reading pipeline orders its reads after earlier draws (`floor::Capabilities::raster_order`);
    /// through a copy, 3 (each read's copy ends the rendering while a query counts, the `Boolean`
    /// mode's first read's before its query begins) and 0. Neither mode's first read after a mode
    /// set splits a query, as none has begun.
    #[test]
    fn every_device_splits_a_counting_query_around_a_barrier_inside_the_rendering() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let own = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = triangles(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 16]);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let looped = device.core().capabilities.feedback_loop;
            let in_place = !looped && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.metrics();
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_vertex_buffer(Some(&positions), 0, 0));
            ok(e.set_vertex_buffer(Some(&colors), 0, 1));
            ok(e.set_fragment_texture(Some(&color), 0));
            ok(e.set_render_pipeline_state(&plain));
            ok(e.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.set_render_pipeline_state(&own));
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.memory_barrier());
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.set_visibility_result_mode(VisibilityResultMode::Boolean, 8));
            ok(e.memory_barrier());
            ok(e.draw_primitives(PrimitiveType::Triangle, WHOLE, 3, 1, 0));
            ok(e.memory_barrier());
            ok(e.draw_primitives(PrimitiveType::Triangle, NONE, 3, 1, 0));
            e.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            let want = match (looped, in_place) {
                (true, _) => (3, 3),
                (false, true) if device.core().capabilities.raster_order => (1, 1),
                (false, true) => (3, 4),
                (false, false) => (3, 0),
            };
            assert_eq!(
                (
                    after.visibility_queries_split - before.visibility_queries_split,
                    after.in_pass_barriers - before.in_pass_barriers
                ),
                want,
                "{name}: the queries split and the barriers inside the rendering, the loop \
                 {looped}, in place {in_place}"
            );
            assert_eq!(
                with_booleans(&visibility, 2, &[1]),
                [192, 1],
                "{name}: the words"
            );
            println!(
                "{name}: a Counting mode counted three draws, 192 samples, and a Boolean mode \
                 saw one pass before its last read's barrier; the queries split {} times around {} \
                 barriers inside the rendering, the loop {looped}, in place {in_place}",
                want.0, want.1
            );
        });
    }
}
