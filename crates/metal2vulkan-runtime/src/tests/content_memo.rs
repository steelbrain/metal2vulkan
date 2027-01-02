//! The contents a state is drawn or dispatched through for what a pass, its draws' or dispatches'
//! bindings, or the textures alive in their queue's program ask of it (`RenderPipelineState::for_pass`,
//! `RenderPipelineState::for_draws`, `PipelineInner::variant`), each found in the device's map of
//! contents or made, every lookup counted (`Metrics::content_lookups_at_encode`). A state keeps
//! the last two it took (`crate::last_used::LastUsed`).
//!
//! Under a device cfg, on every device of the cfg's kind:
//!
//! - two render states that may reach a `float` texture through a handle (`engine/resident_draws`'
//!   `rd_entry_vertex` and `rd_entry_fragment`, of two colour write masks), set in turn with one
//!   draw each, 1,000 times, while a `GBGR422` texture lives: every draw runs a content lowered for
//!   4:2:2 textures reached through handles (`Metrics::chroma_launches`), two contents are made,
//!   and the map is looked up twice, once a state;
//! - two render states that name a colour past the pass's last colour attachment
//!   (`examples/runtime_examples`' `colored_vertex` and `colored_fragment`, of two write masks),
//!   set in turn 1,000 times with one draw each: two contents for the pass, two lookups;
//! - two compute states that may reach a `float` texture through a handle (`engine/px_edges`'
//!   `pe_argument_sample` and `pe_argument_gather`), set in turn with one dispatch each, 1,000
//!   times, while the `GBGR422` texture lives, then dispatched twice with it gone and twice with
//!   another made, nothing set between: two contents, two lookups, and the two with it gone stay
//!   with their content (`Metrics::kept_asking_runs`);
//! - one such render state, drawn in one encoder three times while no `GBGR422` texture lives, twice
//!   more with one made, and three times with it gone, nothing set between: the two draws while it
//!   lives alone run the content lowered for it, and a draw behind another with none alive asks
//!   nothing else (`RenderCommandEncoder::draw_again`);
//! - two such states and one that reaches its slots alone, set and drawn at random while such a
//!   texture is made and dropped: the commands recorded are those of draws that each ask everything
//!   (`crate::recorded_calls`);
//! - with the map held to 8 entries, twelve such render states of twelve write masks, each drawn
//!   once in each of three rounds while the `GBGR422` texture lives: twelve contents made at
//!   encode (`Metrics::translations_at_encode`), not one a draw;
//! - the user-space instructions a set of such a render state and a draw retire on the encoding
//!   thread, two states in turn, with no 4:2:2 texture alive and with one, printed per set and
//!   draw in an optimised build where the kernel offers the counter (`crate::tests::budget`), and
//!   held to lavapipe's bars on a CPU device.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::recorded_calls::{during, of_devices_made_in};
    use crate::tests::command::on_device::{each_device, each_device_in_both_forms, ran};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, stage, state, target, vertices, Buffers,
    };
    use crate::tests::small_draws::on_device::Random;
    use crate::{
        Buffer, ColorAttachmentDescriptor, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchType, IndexClass, Library, Metrics, PixelFormat, PrimitiveType,
        RenderPipelineDescriptor, RenderPipelineState, Resource, ResourceUsage, SamplerDescriptor,
        SamplerState, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::engine_dir;
    use std::sync::atomic::Ordering;

    /// The rounds of the alternations: each state set, and drawn or dispatched once, this many
    /// times.
    const ROUNDS: u64 = 1000;
    /// The texture the entries name, and the sampler.
    const TEXTURE: u32 = 4096;
    const SAMPLER: u32 = 7;

    /// `rd_entry_vertex` and `rd_entry_fragment` of `engine/resident_draws`, drawing into one
    /// `RGBA8Unorm` colour attachment that writes the channels of `mask`
    /// (`MTLColorWriteMask`'s bits).
    fn entry_descriptor(library: &Library, mask: u32) -> RenderPipelineDescriptor {
        let mut d = RenderPipelineDescriptor::new(stage(library, "rd_entry_vertex"));
        d.fragment = Some(stage(library, "rd_entry_fragment"));
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        color.write_mask = ColorWriteMask::try_from(mask).expect("a write mask");
        d.color_attachments[0] = Some(color);
        d
    }

    /// A `GBGR422` texture of shader-read usage, 64 by 8, with no index of its own: alive, it makes
    /// every state that may reach a `float` texture through a handle run its content lowered for
    /// one (`Gauges::chroma_textures`).
    fn four_two_two(name: &str, device: &Device) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::GBGR422, 64, 8);
        d.usage = TextureUsage::SHADER_READ;
        let texture = (device.new_texture_for_views(&d))
            .unwrap_or_else(|error| panic!("{name}: the 4:2:2 texture: {error}"));
        assert_eq!(
            device.counters().gauges().chroma_textures,
            1,
            "{name}: the 4:2:2 texture counted live"
        );
        texture
    }

    /// What the entries and the argument buffer name: an `RGBA8Unorm` texture at [`TEXTURE`], a
    /// sampler at [`SAMPLER`], and the position an entry points to, with the index grants.
    struct Named {
        _grants: [crate::IndexGrant; 2],
        texture: Texture,
        sampler: SamplerState,
        position: Buffer,
    }

    impl Named {
        fn new(name: &str, device: &Device, buffers: &mut Buffers) -> Named {
            let grant = |class, first| {
                (device.grant_indices(class, first, 1))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let _grants = [
                grant(IndexClass::Texture, TEXTURE),
                grant(IndexClass::Sampler, SAMPLER),
            ];
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::SHADER_READ;
            let texture = (device.new_texture(&d, Some(TEXTURE)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sampler = (device.new_sampler_state(&SamplerDescriptor::new(), SAMPLER))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let position = buffers.of(device, &floats(&[0.0, 0.0, 0.0, 1.0]));
            Named {
                _grants,
                texture,
                sampler,
                position,
            }
        }

        /// An entry of `rd_entry_vertex` and `rd_entry_fragment`: the position's address, the
        /// texture's resource ID and the sampler's.
        fn entry(&self, device: &Device, buffers: &mut Buffers) -> Buffer {
            let words = [
                self.position.gpu_address(),
                self.texture.gpu_resource_id().to_bits(),
                self.sampler.gpu_resource_id().to_bits(),
            ];
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            buffers.of(device, &bytes)
        }

        /// The argument buffer of `pe_argument_sample` and `pe_argument_gather`: the texture's
        /// resource ID and the sampler's.
        fn arguments(&self, device: &Device, buffers: &mut Buffers) -> Buffer {
            let words = [
                self.texture.gpu_resource_id().to_bits(),
                self.sampler.gpu_resource_id().to_bits(),
            ];
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            buffers.of(device, &bytes)
        }
    }

    /// One command buffer of one render encoder over `color` that sets each of `states` in turn
    /// with one draw of the entry's triangle, `rounds` times, run to its end.
    fn draw_in_turn(
        name: &str,
        device: &Device,
        states: &[RenderPipelineState],
        (named, entry, color): (&Named, &Buffer, &Texture),
        rounds: u64,
    ) {
        let queue = device.new_command_queue(2).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&pass(color, None)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let draw = |result: Result<(), crate::Error>| {
            result.unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        draw(encoder.use_resource(Resource::Texture(&named.texture), ResourceUsage::READ));
        draw(encoder.use_resource(Resource::Buffer(&named.position), ResourceUsage::READ));
        draw(encoder.set_vertex_buffer(Some(entry), 0, 0));
        draw(encoder.set_fragment_buffer(Some(entry), 0, 0));
        for _ in 0..rounds {
            for state in states {
                draw(encoder.set_render_pipeline_state(state));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            }
        }
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    /// What moved between two reads of the metrics: the lookups of the map at encode, the
    /// contents made at encode, those made for 4:2:2 textures, and the draws and dispatches that
    /// ran one.
    fn moved(before: &Metrics, after: &Metrics) -> [u64; 4] {
        [
            after.content_lookups_at_encode - before.content_lookups_at_encode,
            after.translations_at_encode - before.translations_at_encode,
            after.chroma_contents - before.chroma_contents,
            after.chroma_launches - before.chroma_launches,
        ]
    }

    /// Two render states that may reach a texture through a handle drawn in turn, two that lack
    /// a colour of the pass set in turn, and two compute states that may reach a texture through
    /// a handle dispatched in turn, each pair 1,000 times while a 4:2:2 texture lives: each pair
    /// looks the map up twice, once a state.
    #[test]
    fn every_device_looks_up_a_state_s_content_once_for_its_draws_passes_and_dispatches() {
        let (engine, examples, edges) = (
            library(&engine_dir().join("resident_draws.ll")),
            examples(),
            library(&engine_dir().join("px_edges.ll")),
        );
        let masks = [
            ColorWriteMask::ALL,
            ColorWriteMask::RED | ColorWriteMask::GREEN,
        ];
        let lacking = masks.map(|mask| {
            let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
            if let Some(color) = &mut d.color_attachments[0] {
                color.write_mask = mask;
            }
            d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            d
        });
        let kernels = ["pe_argument_sample", "pe_argument_gather"]
            .map(|kernel| ComputePipelineDescriptor::new(stage(&edges, kernel)));
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let named = Named::new(name, &device, &mut buffers);
            let entry = named.entry(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );

            // Draws of two states that may reach a texture through a handle, finished while no
            // 4:2:2 texture lived, which leaves their contents for one to the draws.
            let handles =
                [0xf, 0xc].map(|mask| state(name, &device, &entry_descriptor(&engine, mask)));
            let chroma_alive = four_two_two(name, &device);
            let before = device.counters().metrics();
            draw_in_turn(name, &device, &handles, (&named, &entry, &color), ROUNDS);
            let [lookups, made, chroma, launches] = moved(&before, &device.counters().metrics());
            println!(
                "{name}: draws: {lookups} lookups of the map, {made} contents made at encode \
                 ({chroma} for 4:2:2 textures), {launches} draws of one"
            );
            assert_eq!(
                launches,
                2 * ROUNDS,
                "{name}: draws: every draw ran a 4:2:2 content"
            );
            assert_eq!((made, chroma), (2, 2), "{name}: draws: the contents made");
            assert_eq!(lookups, 2, "{name}: draws: the map looked up once a state");

            // Passes that lack a colour each state names.
            let lacking = lacking.each_ref().map(|d| state(name, &device, d));
            let (positions, colors) = vertices(&device, &mut buffers);
            let before = device.counters().metrics();
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: passes: {error}"))
            };
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            for _ in 0..ROUNDS {
                for state in &lacking {
                    draw(encoder.set_render_pipeline_state(state));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                }
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let [lookups, made, ..] = moved(&before, &device.counters().metrics());
            println!(
                "{name}: passes: {lookups} lookups of the map, {made} contents made at encode"
            );
            assert_eq!(made, 2, "{name}: passes: the contents made");
            assert_eq!(lookups, 2, "{name}: passes: the map looked up once a state");

            // Dispatches of two compute states that may reach a texture through a handle.
            let states: Vec<ComputePipelineState> = (kernels.iter())
                .map(|d| {
                    (device.new_compute_pipeline_state(d, crate::tests::no_constexpr_samplers))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                })
                .collect();
            let arguments = named.arguments(&device, &mut buffers);
            let at = buffers.of(&device, &floats(&[0.5; 8]));
            let out = buffers.of(&device, &[0; 64]);
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let dispatch = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: dispatches: {error}"))
            };
            dispatch(encoder.use_resource(Resource::Texture(&named.texture), ResourceUsage::READ));
            dispatch(encoder.set_buffer(Some(&at), 0, 0));
            dispatch(encoder.set_buffer(Some(&out), 0, 1));
            dispatch(encoder.set_buffer(Some(&arguments), 0, 3));
            for _ in 0..ROUNDS {
                for state in &states {
                    dispatch(encoder.set_compute_pipeline_state(state));
                    dispatch(encoder.dispatch_threads([4, 1, 1], [4, 1, 1]));
                }
            }
            // The 4:2:2 texture gone, then another made, between dispatches that set nothing: the
            // state was never finished, so the first two stay with its content for them, and the
            // last two run that as what lives asks.
            drop(chroma_alive);
            for _ in 0..2 {
                dispatch(encoder.dispatch_threads([4, 1, 1], [4, 1, 1]));
            }
            let _chroma = four_two_two(name, &device);
            for _ in 0..2 {
                dispatch(encoder.dispatch_threads([4, 1, 1], [4, 1, 1]));
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            let [lookups, made, chroma, launches] = moved(&before, &after);
            println!(
                "{name}: dispatches: {lookups} lookups of the map, {made} contents made at encode \
                 ({chroma} for 4:2:2 textures), {launches} dispatches of one"
            );
            assert_eq!(
                launches,
                2 * ROUNDS + 4,
                "{name}: dispatches: every one ran a 4:2:2 content"
            );
            assert_eq!(
                after.kept_asking_runs - before.kept_asking_runs,
                2,
                "{name}: dispatches: those while none lived"
            );
            assert_eq!(
                (made, chroma),
                (2, 2),
                "{name}: dispatches: the contents made"
            );
            assert_eq!(
                lookups, 2,
                "{name}: dispatches: the map looked up once a state"
            );
        });
    }

    /// Whatever is called between draws of two render states that may reach a texture through a
    /// handle and of one that reaches its slots alone, a 4:2:2 texture made and dropped among them,
    /// the encoders record the commands they record with every draw asking all a draw asks, and
    /// their command buffer notes the same of what no slot names. Each encoder follows one whose
    /// attachments the fragment stages alone wait for, until a draw reads through a handle in the
    /// vertex stage.
    #[test]
    fn every_device_records_draws_through_handles_as_ones_that_ask_everything() {
        const ENCODERS: u64 = 16;
        const STEPS: u32 = 96;
        let engine = library(&engine_dir().join("resident_draws.ll"));
        let mut slots = entry_descriptor(&engine, 0xf);
        slots.vertex = stage(&engine, "rd_slot_vertex");
        slots.fragment = Some(stage(&engine, "rd_color_fragment"));
        of_devices_made_in(|| {
            each_device_in_both_forms(|name, _, device| {
                let mut buffers = Buffers::new(&device);
                let named = Named::new(name, &device, &mut buffers);
                let entries = [(); 2].map(|()| named.entry(&device, &mut buffers));
                let format = PixelFormat::RGBA8Unorm;
                let color = target(&device, format, TextureUsage::RENDER_TARGET);
                let states = [
                    state(name, &device, &slots),
                    state(name, &device, &entry_descriptor(&engine, 0xf)),
                    state(name, &device, &entry_descriptor(&engine, 0xc)),
                ];
                let queue = device.new_command_queue(2).expect("a queue");
                let done = |result: Result<(), crate::Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                let encode = |seed: u64, ask: bool| {
                    (device.core().stands.draws_ask).store(ask, Ordering::Relaxed);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut chroma = None;
                    let lines = during(&device, || {
                        let mut random = Random(seed);
                        for steps in [1, STEPS] {
                            let mut e = (command_buffer
                                .render_command_encoder(&pass(&color, None)))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                            done(e.use_resource(
                                Resource::Texture(&named.texture),
                                ResourceUsage::READ,
                            ));
                            done(e.use_resource(
                                Resource::Buffer(&named.position),
                                ResourceUsage::READ,
                            ));
                            for slot in 0..2 {
                                done(e.set_vertex_buffer(Some(&entries[0]), 0, slot));
                            }
                            done(e.set_fragment_buffer(Some(&entries[0]), 0, 0));
                            done(e.set_render_pipeline_state(&states[0]));
                            for _ in 0..steps {
                                match random.below(16) {
                                    0..=3 => {
                                        let state = &states[random.below(3)];
                                        done(e.set_render_pipeline_state(state));
                                    }
                                    4 | 5 => {
                                        let entry = &entries[random.below(2)];
                                        done(e.set_vertex_buffer(Some(entry), 0, 0));
                                    }
                                    6 => {
                                        chroma = match chroma.take() {
                                            None => Some(four_two_two(name, &device)),
                                            Some(_) => None,
                                        }
                                    }
                                    7 => done(e.memory_barrier()),
                                    _ => {}
                                }
                                done(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                            }
                            e.end_encoding();
                        }
                    });
                    let noted = command_buffer.unbound_for_test();
                    let again = command_buffer.draws_again_for_test();
                    ran(name, &command_buffer);
                    ((lines, noted), again)
                };
                let mut short = 0;
                for encoder in 0..ENCODERS {
                    let seed = 0x9e37_79b9_7f4a_7c15 ^ encoder << 32;
                    // The first makes what a first use makes.
                    let [_, (asked, none), (drawn, some)] =
                        [true, true, false].map(|ask| encode(seed, ask));
                    assert_eq!(none, 0, "{name}: draws that ask everything");
                    assert_eq!(
                        asked.1, drawn.1,
                        "{name}: encoder {encoder}: what it may reach"
                    );
                    let differs = (0..asked.0.len().max(drawn.0.len()))
                        .find(|&at| asked.0.get(at) != drawn.0.get(at));
                    if let Some(at) = differs {
                        panic!(
                            "{name}: encoder {encoder}, line {at}\nasked: {:?}\ndrawn: {:?}",
                            asked.0.get(at),
                            drawn.0.get(at)
                        );
                    }
                    short += some;
                }
                let all = ENCODERS * u64::from(STEPS);
                println!("{name}: {short} draws of {all} recorded through what the last one left");
                assert!(
                    3 * short > all,
                    "{name}: {short} short draws alone, of {all}"
                );
            });
        });
    }

    /// A render state that may reach a texture through a handle, drawn in one encoder with nothing
    /// set between its draws: a draw runs the content lowered for 4:2:2 textures reached through
    /// handles where one lives as it is made, though the draw before it ran the state's own. With
    /// none alive, a draw behind another asks what lives alone, of that state or of another set;
    /// with one alive, the first draw of a state set asks everything and runs that content too.
    #[test]
    fn every_device_s_next_draw_takes_the_content_a_texture_made_between_two_draws_asks() {
        let engine = library(&engine_dir().join("resident_draws.ll"));
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let named = Named::new(name, &device, &mut buffers);
            let entry = named.entry(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let [state, other] =
                [0xf, 0xc].map(|mask| state(name, &device, &entry_descriptor(&engine, mask)));
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let done = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            done(encoder.use_resource(Resource::Texture(&named.texture), ResourceUsage::READ));
            done(encoder.use_resource(Resource::Buffer(&named.position), ResourceUsage::READ));
            done(encoder.set_vertex_buffer(Some(&entry), 0, 0));
            done(encoder.set_fragment_buffer(Some(&entry), 0, 0));
            done(encoder.set_render_pipeline_state(&state));
            let draws = |encoder: &mut crate::RenderCommandEncoder, count: u32| {
                for _ in 0..count {
                    done(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
            };
            let before = device.counters().metrics();
            draws(&mut encoder, 3);
            let texture = four_two_two(name, &device);
            draws(&mut encoder, 2);
            drop(texture);
            draws(&mut encoder, 3);
            // Another such state, whose content is made for no 4:2:2 texture either.
            done(encoder.set_render_pipeline_state(&other));
            draws(&mut encoder, 2);
            let texture = four_two_two(name, &device);
            done(encoder.set_render_pipeline_state(&state));
            draws(&mut encoder, 1);
            encoder.end_encoding();
            let again = command_buffer.draws_again_for_test();
            ran(name, &command_buffer);
            drop(texture);
            let [.., launches] = moved(&before, &device.counters().metrics());
            println!("{name}: {launches} of 11 draws ran a 4:2:2 content, 3 while a texture lived");
            assert_eq!(
                launches, 3,
                "{name}: the draws that ran a 4:2:2 content, of 3 before the texture, 2 beside it, \
                 5 after it and 1 beside another"
            );
            // The second and third, the seventh and eighth, and both of the other state.
            assert_eq!(again, 6, "{name}: draws that asked what lives alone");
        });
    }

    /// With the device's map held to 8 entries, twelve render states that may reach a texture
    /// through a handle, each drawn once in each of three rounds while a 4:2:2 texture lives: each
    /// state's content is made once, twelve in all, though the map holds fewer than the states.
    #[test]
    fn every_device_makes_a_state_s_content_once_past_the_map_s_bound() {
        const STATES: u32 = 12;
        const ROUNDS: u64 = 3;
        let engine = library(&engine_dir().join("resident_draws.ll"));
        let descriptors: Vec<RenderPipelineDescriptor> = (16 - STATES..16)
            .map(|mask| entry_descriptor(&engine, mask))
            .collect();
        each_device(|name, _, device| {
            device.core().kernels.set_cap(8);
            let mut buffers = Buffers::new(&device);
            let named = Named::new(name, &device, &mut buffers);
            let entry = named.entry(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            // Finished before the texture: their contents for it are the draws' to make.
            let states: Vec<RenderPipelineState> = (descriptors.iter())
                .map(|d| state(name, &device, d))
                .collect();
            let _chroma = four_two_two(name, &device);
            let before = device.counters().metrics();
            for _ in 0..ROUNDS {
                draw_in_turn(name, &device, &states, (&named, &entry, &color), 1);
            }
            let [lookups, made, chroma, launches] = moved(&before, &device.counters().metrics());
            println!(
                "{name}: {STATES} states, {ROUNDS} rounds, a map of 8: {made} contents made at \
                 encode ({chroma} for 4:2:2 textures), {lookups} lookups of the map, {launches} \
                 draws of one"
            );
            assert_eq!(
                launches,
                u64::from(STATES) * ROUNDS,
                "{name}: the draws of one"
            );
            assert_eq!(
                (made, chroma),
                (u64::from(STATES), u64::from(STATES)),
                "{name}: each state's content made once"
            );
        });
    }

    /// The most user-space instructions a set of a render state that may reach a texture through
    /// a handle and a draw may retire on the encoding thread, two such states in turn, with no
    /// 4:2:2 texture alive, on a device opened without the validation layer, in an optimised
    /// build: lavapipe's 1,982 in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD
    /// Zen 4), plus 50, as `small_draws`' bars. No card measured it, so it holds where the device's
    /// type is a CPU's (lavapipe's) alone.
    const HANDLE_SET_DRAW_INSTRUCTIONS: u64 = 2_032;

    /// The same with a 4:2:2 texture alive, each state drawing through its content for 4:2:2
    /// textures reached through handles, which it takes from the last two it kept, with no key of
    /// its descriptor and no lookup of the device's map: lavapipe's 2,911 in the lavapipe image,
    /// plus 50, measured on no card. Some 40 of them ask, for a draw that may reach any image,
    /// whether an earlier pass wrote one with no barrier since: what lets a pass that shares nothing
    /// with those before it begin with none (`crate::unordered`).
    const HANDLE_SET_DRAW_ALIVE_INSTRUCTIONS: u64 = 2_961;

    /// The user-space instructions a set of a render state that may reach a texture through a
    /// handle and a draw retire on the encoding thread, two such states set in turn with one draw
    /// each, 512 times, in one encoder: with no 4:2:2 texture alive, where each draws through its
    /// own content, at most [`HANDLE_SET_DRAW_INSTRUCTIONS`], and with one alive, where each
    /// draws through its content for 4:2:2 textures reached through handles, at most
    /// [`HANDLE_SET_DRAW_ALIVE_INSTRUCTIONS`]. As many are recorded and run first, so the counted
    /// ones find their contents made and their command buffer's pools grown. The bars are
    /// lavapipe's and hold where the device's type is a CPU's; on a GPU, where none was measured,
    /// the test prints its counts and holds none. Printed per set and draw, and held, in an
    /// optimised build where the kernel offers the counter (Linux; `crate::tests::budget`), on a
    /// device opened without the validation layer.
    #[test]
    fn every_device_sets_and_draws_with_a_four_two_two_texture_alive_within_the_instruction_budget()
    {
        const ROUNDS: u64 = 512;
        let engine = library(&engine_dir().join("resident_draws.ll"));
        let descriptors = [0xf, 0xc].map(|mask| entry_descriptor(&engine, mask));
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let mut buffers = Buffers::new(&device);
            let named = Named::new(name, &device, &mut buffers);
            let entry = named.entry(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let states = descriptors.each_ref().map(|d| state(name, &device, d));
            let queue = device.new_command_queue(2).expect("a queue");
            let draw = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let mut per_draw = Vec::new();
            for alive in [false, true] {
                let chroma = alive.then(|| four_two_two(name, &device));
                let mut counted = 0;
                // The first round warms what the second, counted, takes.
                for measured in [false, true] {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let resources = [
                        Resource::Texture(&named.texture),
                        Resource::Buffer(&named.position),
                    ];
                    for resource in resources {
                        draw(encoder.use_resource(resource, ResourceUsage::READ));
                    }
                    draw(encoder.set_vertex_buffer(Some(&entry), 0, 0));
                    draw(encoder.set_fragment_buffer(Some(&entry), 0, 0));
                    let mut record = || {
                        for _ in 0..ROUNDS {
                            for state in &states {
                                draw(encoder.set_render_pipeline_state(state));
                                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                            }
                        }
                    };
                    match measured {
                        false => record(),
                        true => counted = counter.measure(record).expect("a count").1,
                    }
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                }
                drop(chroma);
                per_draw.push(counted / (2 * ROUNDS));
            }
            let [plain, alive] = per_draw[..] else {
                unreachable!("two measures");
            };
            let (_, vk_instance) = instance.raw();
            // SAFETY: the device's physical device is one of the instance's.
            let properties =
                unsafe { vk_instance.get_physical_device_properties(device.core().physical) };
            let held = properties.device_type == ash::vk::PhysicalDeviceType::CPU;
            println!(
                "{name}: user-space instructions a set of a render state that may reach a texture \
                 through a handle and a draw, two states in turn: {plain} with no 4:2:2 texture \
                 alive (the bar {HANDLE_SET_DRAW_INSTRUCTIONS}), {alive} with one alive (the bar \
                 {HANDLE_SET_DRAW_ALIVE_INSTRUCTIONS}){}",
                if held { "" } else { "; no bar on this device" }
            );
            crate::tests::budget::measured(name);
            assert!(
                !held || plain <= HANDLE_SET_DRAW_INSTRUCTIONS,
                "{name}: a set and draw {plain} instructions, over {HANDLE_SET_DRAW_INSTRUCTIONS}"
            );
            assert!(
                !held || alive <= HANDLE_SET_DRAW_ALIVE_INSTRUCTIONS,
                "{name}: a set and draw with a 4:2:2 texture alive {alive} instructions, over \
                 {HANDLE_SET_DRAW_ALIVE_INSTRUCTIONS}"
            );
        });
    }
}
