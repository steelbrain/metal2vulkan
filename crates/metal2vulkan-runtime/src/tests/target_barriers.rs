//! A draw that reads its own pass's colour attachment through a texture behind a memory barrier over
//! the render targets, `memoryBarrierWithScope:MTLBarrierScopeRenderTargets
//! afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment`: the texels the pass's
//! clear and the draws before the barrier left, on every device.
//!
//! The words come from Apple's documents, which give the order to Mac2 GPUs: `textureBarrier`, whose
//! place the scope took, ensures "that following fragment shaders can read textures written by
//! previous draw calls (in particular the framebuffer)" (`MTLRenderCommandEncoder.h`). Metal's
//! feature set tables (note 3) say that Apple3 through Apple11 GPUs do not support the scope, nor a
//! barrier after the fragment stage, so no conformance case holds a Mac's answer to it, and these
//! tests hold the runtime's. `textureBarrier` is the same call of the runtime's.
//!
//! The functions are the owned fixture `engine/psb_reads`': each read writes the texel's channels
//! in another order, so a draw that read is told from one that did not run.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_and_without, ran, Without};
    use crate::tests::draw::on_device::{floats, library, stage};
    use crate::{
        BarrierScope, BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandQueue, Device,
        IndexClass, LoadAction, MemoryClass, PixelFormat, PrimitiveType, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, ScissorRect, StorageMode, StoreAction,
        Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::BlendFactor;
    use metal2vulkan_devtools::engine_dir;

    /// The targets' format, and a texel's bytes in it: blue, green, red and alpha.
    const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;
    type Texel = [u8; 4];
    /// Pixels: the first column and row, and how many of each.
    type Area = [u32; 4];

    /// The first index of the test's textures.
    const FIRST: u32 = 4096;

    /// What a target holds from an earlier pass, over all of it and over its left half.
    const BEFORE: Texel = [0x99, 0x66, 0x33, 0xff];
    const BAND: Texel = [0x33, 0x99, 0xcc, 0xff];
    /// What the read's pass clears it to, and what a draw before the barrier writes.
    const CLEAR: Texel = [0x78, 0x28, 0xc8, 0xa0];
    const DRAWN: Texel = [0x5a, 0xe6, 0x1e, 0xff];
    const ZERO: Texel = [0; 4];

    /// What `psb_read` and `psb_sample` write for a texel they read.
    fn reordered([b, g, r, _]: Texel) -> Texel {
        [g, r, b, 255]
    }

    /// What `psb_masked` writes for a texel beside a mask of `alpha`, and `psb_under` for one of its
    /// mask's over a target's of `alpha`.
    fn with_alpha(texel: Texel, alpha: u8) -> Texel {
        let [b, g, r, _] = reordered(texel);
        [b, g, r, alpha]
    }

    /// A texel's colour as red, green, blue and alpha.
    fn rgba([b, g, r, a]: Texel) -> [f32; 4] {
        [r, g, b, a].map(|code| f32::from(code) / 255.0)
    }

    fn inside([left, top, width, height]: Area, x: u32, y: u32) -> bool {
        (left..left + width).contains(&x) && (top..top + height).contains(&y)
    }

    fn all([width, height]: [u32; 2]) -> Area {
        [0, 0, width, height]
    }

    /// The pipelines the draws take.
    struct States {
        solid: RenderPipelineState,
        read: RenderPipelineState,
        sample: RenderPipelineState,
        masked: RenderPipelineState,
        under: RenderPipelineState,
        /// `sample`, blended over the target by its alpha.
        blended: RenderPipelineState,
    }

    /// One draw of a rectangle that covers `area` and is scissored to it.
    struct Draw<'a> {
        state: &'a RenderPipelineState,
        area: Area,
        /// `psb_solid`'s colour.
        color: Option<Texel>,
        /// The textures the fragment function reads, each at its slot.
        reads: Vec<(&'a Texture, u32)>,
    }

    /// What a pass does with its target's texels before its first draw.
    enum Start {
        Load,
        Clear(Texel),
        DontCare,
    }

    struct Bench<'a> {
        name: &'a str,
        device: &'a Device,
        queue: CommandQueue,
        states: States,
    }

    /// A pass: its target, how it starts, the draws before the barrier, and those behind it, where it
    /// has one.
    type Pass<'a> = (&'a Texture, Start, Vec<Draw<'a>>, Option<Vec<Draw<'a>>>);

    impl Bench<'_> {
        /// A target of the test's, `at` its index: private, or over the bytes of a Shared buffer.
        fn target(&self, size: [u32; 2], at: u32, over: Option<&[u8]>) -> Texture {
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, size[0], size[1]);
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            match over {
                Some(bytes) => self.over(d, at, bytes, u64::from(size[0]) * 4),
                None => (self.device.new_texture(&d, Some(FIRST + at)))
                    .unwrap_or_else(|error| panic!("{}: a target: {error}", self.name)),
            }
        }

        /// A texture over a Shared buffer that holds `bytes`, its rows `pitch` apart.
        fn over(&self, mut d: TextureDescriptor, at: u32, bytes: &[u8], pitch: u64) -> Texture {
            d.storage_mode = StorageMode::Shared;
            let len = bytes.len() as u64;
            let block = (self.device.take_block(MemoryClass::Shared, len)).expect("a block");
            let buffer = (self.device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let contents = buffer.contents().expect("a Shared buffer");
            // SAFETY: the buffer's bytes, which no GPU work uses yet.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len())
            };
            (buffer.new_texture(&d, Some(FIRST + at), 0, pitch))
                .unwrap_or_else(|error| panic!("{}: over a buffer: {error}", self.name))
        }

        /// One command buffer of `passes`.
        fn run(&self, what: &str, passes: &[Pass<'_>]) {
            let name = self.name;
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            for (target, start, before, behind) in passes {
                let mut d = RenderPassDescriptor::default();
                let c = &mut d.color_attachments[0];
                c.texture = Some((*target).clone());
                c.store_action = StoreAction::Store;
                c.load_action = match start {
                    Start::Load => LoadAction::Load,
                    Start::Clear(_) => LoadAction::Clear,
                    Start::DontCare => LoadAction::DontCare,
                };
                if let Start::Clear(texel) = start {
                    let [red, green, blue, alpha] = texel_color(*texel);
                    c.clear_color = ClearColor {
                        red,
                        green,
                        blue,
                        alpha,
                    };
                }
                let size = target.descriptor();
                let size = [size.width, size.height];
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                let ok = |result: Result<(), crate::Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                };
                let drawn = |draws: &[Draw<'_>], encoder: &mut crate::RenderCommandEncoder| {
                    for draw in draws {
                        let [left, top, width, height] = draw.area;
                        let across = |p: u32| p as f32 / size[0] as f32 * 2.0 - 1.0;
                        let down = |p: u32| 1.0 - p as f32 / size[1] as f32 * 2.0;
                        let corners = [
                            across(left),
                            down(top + height),
                            across(left + width),
                            down(top),
                        ];
                        ok(encoder.set_render_pipeline_state(draw.state));
                        ok(encoder.set_vertex_bytes(&floats(&corners), 0));
                        if let Some(color) = draw.color {
                            ok(encoder.set_fragment_bytes(&floats(&rgba(color)), 0));
                        }
                        for (texture, slot) in &draw.reads {
                            ok(encoder.set_fragment_texture(Some(texture), *slot));
                        }
                        encoder.set_scissor_rect(ScissorRect {
                            x: u64::from(left),
                            y: u64::from(top),
                            width: u64::from(width),
                            height: u64::from(height),
                        });
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
                    }
                };
                drawn(before, &mut encoder);
                if let Some(behind) = behind {
                    ok(encoder.memory_barrier_with_scope(BarrierScope::RENDER_TARGETS));
                    drawn(behind, &mut encoder);
                }
                encoder.end_encoding();
            }
            ran(name, &command_buffer);
        }

        /// Asserts each texel of `texture`, read through a blit, is `want`'s.
        fn holds(&self, what: &str, texture: &Texture, want: impl Fn(u32, u32) -> Texel) {
            let name = self.name;
            let of = texture.descriptor();
            let (width, height) = (of.width, of.height);
            let len = u64::from(width * height * 4);
            let block = (self.device.take_block(MemoryClass::Shared, len)).expect("a block");
            let buffer = (self.device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(width * 4),
                bytes_per_image: 0,
            };
            (encoder.copy_from_texture_to_buffer(
                texture,
                TexturePlace::default(),
                [width, height, 1],
                &buffer,
                layout,
            ))
            .unwrap_or_else(|error| panic!("{name}: {what}: the read: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let contents = buffer.contents().expect("Shared");
            // SAFETY: the buffer's bytes, which no pending command reaches.
            let got = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) };
            let wrong: Vec<_> = (got.as_chunks::<4>().0.iter().zip(0..))
                .map(|(texel, at)| (texel, at % width, at / width))
                .filter(|&(texel, x, y)| *texel != want(x, y))
                .collect();
            if let Some(&(texel, x, y)) = wrong.first() {
                panic!(
                    "{name}: {what}: {} texels differ, the first at ({x}, {y}): {texel:x?}, not \
                     {:x?}",
                    wrong.len(),
                    want(x, y)
                );
            }
        }
    }

    /// The clear colour whose code a store of `texel` keeps.
    fn texel_color([b, g, r, a]: Texel) -> [f64; 4] {
        [r, g, b, a].map(|code| f64::from(code) / 255.0)
    }

    /// Runs `body` with the fixture's states on every device, and again on each with the attachment
    /// feedback loop as one without it.
    fn each(mut body: impl FnMut(&Bench<'_>)) {
        let library = library(&engine_dir().join("psb_reads.ll"));
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            for (class, first) in [(IndexClass::Texture, FIRST), (IndexClass::Sampler, 1)] {
                (device.grant_indices(class, first, 8))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let of = |fragment: &str, blended: bool| {
                let mut d = RenderPipelineDescriptor::new(stage(&library, "psb_rect"));
                d.fragment = Some(stage(&library, fragment));
                let mut c = ColorAttachmentDescriptor::new(FORMAT);
                if blended {
                    c.blending_enabled = true;
                    c.source_rgb_blend_factor = BlendFactor::SourceAlpha;
                    c.source_alpha_blend_factor = BlendFactor::SourceAlpha;
                    c.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
                    c.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
                }
                d.color_attachments[0] = Some(c);
                // `psb_sample`'s constexpr sampler, where the function keeps one.
                (device.new_render_pipeline_state(&d, |samplers| Ok(vec![1; samplers.len()])))
                    .unwrap_or_else(|error| panic!("{name}: {fragment}: {error}"))
            };
            body(&Bench {
                name,
                device: &device,
                queue: device.new_command_queue(4).expect("a queue"),
                states: States {
                    solid: of("psb_solid", false),
                    read: of("psb_read", false),
                    sample: of("psb_sample", false),
                    masked: of("psb_masked", false),
                    under: of("psb_under", false),
                    blended: of("psb_sample", true),
                },
            });
        });
    }

    /// A 32x32 target, private or over a buffer, that an earlier pass left of two colours: a pass
    /// clears it and begins with the barrier, or draws over all of it and then has the barrier, and
    /// a scissored draw behind the barrier reads the target at its own pixels or samples it there.
    /// The draw reads the clear, or the colour of the draw before the barrier.
    #[test]
    fn every_device_reads_its_own_target_behind_a_barrier_as_the_pass_left_it() {
        const SIZE: [u32; 2] = [32, 32];
        const AREA: Area = [4, 4, 20, 12];
        each(|b| {
            let s = &b.states;
            let zeros = vec![0; 32 * 32 * 4];
            let mut at = 0;
            for over in [None, Some(&zeros[..])] {
                for (how, state, first) in [
                    ("read", &s.read, None),
                    ("sampled", &s.sample, None),
                    ("read behind a draw", &s.read, Some(DRAWN)),
                ] {
                    let what = format!("{how}, over a buffer {}", over.is_some());
                    let target = b.target(SIZE, at, over);
                    at += 1;
                    let solid = |area, color| Draw {
                        state: &s.solid,
                        area,
                        color: Some(color),
                        reads: Vec::new(),
                    };
                    let own = Draw {
                        state,
                        area: AREA,
                        color: None,
                        reads: vec![(&target, 0)],
                    };
                    let before = first.map(|color| solid(all(SIZE), color));
                    b.run(
                        &what,
                        &[
                            (
                                &target,
                                Start::Clear(BEFORE),
                                vec![solid([0, 0, 16, 32], BAND)],
                                None,
                            ),
                            (
                                &target,
                                Start::Clear(CLEAR),
                                before.into_iter().collect(),
                                Some(vec![own]),
                            ),
                        ],
                    );
                    let left = first.unwrap_or(CLEAR);
                    b.holds(&what, &target, |x, y| match inside(AREA, x, y) {
                        true => reordered(left),
                        false => left,
                    });
                }
            }
        });
    }

    /// A display's target of 1728x1216 with an earlier `DontCare` pass's colours in it: a pass
    /// clears it to transparent black and begins with the barrier, and a draw in a 453x100 corner
    /// reads it beside a mask, an `A8Unorm` texture over a buffer. And one of 448x576, read whole.
    #[test]
    fn every_device_reads_a_large_target_behind_a_barrier_as_its_clear_left_it() {
        const SIZE: [u32; 2] = [1728, 1216];
        const AREA: Area = [0, 0, 453, 100];
        const TILE: [u32; 2] = [448, 576];
        let code = |y: u32| (0x40 + 8 * (y % 16)) as u8;
        each(|b| {
            let s = &b.states;
            let target = b.target(SIZE, 0, None);
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::A8Unorm, 64, 16);
            d.usage = TextureUsage::SHADER_READ;
            let rows: Vec<u8> = (0..16).flat_map(|y| [code(y); 256]).collect();
            let mask = b.over(d, 1, &rows, 256);
            let scratch = [
                (all(SIZE), [0x66, 0x66, 0x66, 0xff]),
                ([0, 0, 61, 55], [0x00, 0x33, 0xff, 0xff]),
                ([0, 0, 45, 45], [0xff, 0x99, 0x00, 0xff]),
            ];
            let scratch = scratch.map(|(area, color)| Draw {
                state: &s.solid,
                area,
                color: Some(color),
                reads: Vec::new(),
            });
            let own = Draw {
                state: &s.masked,
                area: AREA,
                color: None,
                reads: vec![(&target, 0), (&mask, 3)],
            };
            let what = "a display's target beside a mask";
            b.run(
                what,
                &[
                    (&target, Start::DontCare, scratch.into(), None),
                    (&target, Start::Clear(ZERO), Vec::new(), Some(vec![own])),
                ],
            );
            b.holds(what, &target, |x, y| match inside(AREA, x, y) {
                true => with_alpha(ZERO, code(y)),
                false => ZERO,
            });

            let tile = b.target(TILE, 2, None);
            let own = Draw {
                state: &s.read,
                area: all(TILE),
                color: None,
                reads: vec![(&tile, 0)],
            };
            let what = "a new target read whole";
            b.run(
                what,
                &[(&tile, Start::Clear(ZERO), Vec::new(), Some(vec![own]))],
            );
            b.holds(what, &tile, |_, _| reordered(ZERO));
        });
    }

    /// Three passes in a row, each begun with the barrier and one draw that reads its own target
    /// through a scissor: a new target cleared, a second cleared and read beside the first, and a
    /// third over a buffer, loaded, that takes its colour from the second and its alpha from itself.
    #[test]
    fn every_device_hands_targets_read_behind_a_barrier_from_pass_to_pass() {
        const SIZE: [u32; 2] = [896, 576];
        const AREA: Area = [0, 0, 841, 521];
        const PANEL: Texel = [0x50, 0x60, 0x70, 0xc0];
        each(|b| {
            let s = &b.states;
            let (first, second) = (b.target(SIZE, 0, None), b.target(SIZE, 1, None));
            let panel = b.target(SIZE, 2, Some(&PANEL.repeat((SIZE[0] * SIZE[1]) as usize)));
            let own = |state, reads| {
                Some(vec![Draw {
                    state,
                    area: AREA,
                    color: None,
                    reads,
                }])
            };
            b.run(
                "a chain",
                &[
                    (
                        &first,
                        Start::Clear(ZERO),
                        Vec::new(),
                        own(&s.read, vec![(&first, 0)]),
                    ),
                    (
                        &second,
                        Start::Clear(ZERO),
                        Vec::new(),
                        own(&s.masked, vec![(&second, 0), (&first, 3)]),
                    ),
                    (
                        &panel,
                        Start::Load,
                        Vec::new(),
                        own(&s.under, vec![(&panel, 0), (&second, 3)]),
                    ),
                ],
            );
            // Black and opaque, then black with the first's alpha, then black with the panel's.
            let black = |alpha, outside| {
                move |x, y| match inside(AREA, x, y) {
                    true => with_alpha(ZERO, alpha),
                    false => outside,
                }
            };
            b.holds("the chain's first", &first, black(255, ZERO));
            b.holds("the chain's second", &second, black(255, ZERO));
            b.holds("the chain's panel", &panel, black(PANEL[3], PANEL));
        });
    }

    /// A compositor's pass, twice in a command buffer over a 64x40 target: cleared, the barrier, a
    /// sample of the target over a quad of a quarter of it, then three blended quads that sample
    /// three other textures, each over part of the first. Where no later quad covers it, the first
    /// quad holds the clear it read, in both passes.
    #[test]
    fn every_device_composites_over_its_own_target_read_behind_a_barrier() {
        const SIZE: [u32; 2] = [64, 40];
        const QUAD: Area = [16, 10, 32, 20];
        const LAYERS: [(Texel, Area); 3] = [
            ([0xfa, 0x46, 0x0a, 0xff], [0, 0, 24, 16]),
            ([0x14, 0x78, 0xfa, 0xff], [40, 24, 24, 16]),
            ([0x8c, 0xb4, 0x3c, 0xff], [8, 28, 48, 8]),
        ];
        each(|b| {
            let s = &b.states;
            let target = b.target(SIZE, 0, None);
            let layers: Vec<_> = (1..)
                .zip(LAYERS)
                .map(|(at, _)| b.target(SIZE, at, None))
                .collect();
            let mut passes: Vec<_> = (layers.iter().zip(LAYERS))
                .map(|(layer, (color, _))| (layer, Start::Clear(color), Vec::new(), None))
                .collect();
            let band = Draw {
                state: &s.solid,
                area: [0, 0, 32, 40],
                color: Some(BAND),
                reads: Vec::new(),
            };
            passes.push((&target, Start::Clear(BEFORE), vec![band], None));
            for _ in 0..2 {
                let own = Draw {
                    state: &s.sample,
                    area: QUAD,
                    color: None,
                    reads: vec![(&target, 0)],
                };
                let over = (layers.iter().zip(LAYERS)).map(|(layer, (_, area))| Draw {
                    state: &s.blended,
                    area,
                    color: None,
                    reads: vec![(layer, 0)],
                });
                let draws = std::iter::once(own).chain(over).collect();
                passes.push((&target, Start::Clear(CLEAR), Vec::new(), Some(draws)));
            }
            b.run("composited", &passes);
            b.holds("composited", &target, |x, y| {
                match LAYERS.iter().rfind(|(_, area)| inside(*area, x, y)) {
                    Some((color, _)) => reordered(*color),
                    None if inside(QUAD, x, y) => reordered(CLEAR),
                    None => CLEAR,
                }
            });
        });
    }
}
