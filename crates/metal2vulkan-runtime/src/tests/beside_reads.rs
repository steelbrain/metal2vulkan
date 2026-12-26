//! A draw that samples other levels of the image its pass renders, through a texture that reaches
//! the rendered level too, the level a uniform's: the passes of a pyramid, down and up.
//!
//! Without the feedback loop such a draw samples the image itself, in the general layout, with
//! nothing copied, where Metal leaves what the rendered level holds undefined to it: the pass's
//! load wrote the level whole, and no memory barrier came in the pass. Everywhere else the read
//! of the rendered level is defined and goes through the image's shadow, into which the draw
//! copies: a loaded level, a level only part of which the pass renders, a draw after a memory
//! barrier, one of an encoder that goes on in another's rendering, a texture of the rendered level
//! alone; and so does one of an image a read declaration covers, whose reads beyond the draw's
//! slots name its home layout.
//!
//! The functions are the owned fixture `forms/pyramid_steps`, whose words tell which texels each
//! sample read.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_with, ran};
    use crate::tests::draw::on_device::{library, put, texels_of, CONSTEXPR};
    use crate::texture::TextureObject;
    use crate::{
        ClearColor, ColorAttachmentDescriptor, DeviceOptions, Error, FunctionDescriptor,
        IndexClass, LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor,
        RenderPipelineDescriptor, Resource, ResourceUsage, ScissorRect, StageSource, StorageMode,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;

    const LEVELS: u32 = 5;
    /// Past 32 pixels at level 1, to which a pass's clear rounds the area it renders.
    const WIDTH: u32 = 128;
    /// What a pass clears its level to.
    const CLEAR: u32 = 9;

    /// The part of the rendered level a draw covers.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Over {
        All,
        Left,
        Right,
    }

    /// What an encoder does between its begin and its end.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Act {
        /// A word for each pixel, with no read.
        Fill(Over),
        /// Four samples of a level of the whole pyramid, half its width to the right or to the left
        /// of the pixel or at it.
        Step(Over, u32, i32),
        /// The same of a texture of the rendered level alone.
        Own(Over),
        /// The draw before once more, with nothing set between.
        Again,
        Barrier,
        /// The pyramid declared read (`RenderCommandEncoder::use_resource`).
        Declare,
        /// The encoder ends, and one that loads the same level goes on.
        Join,
    }

    /// A pass: the level it renders, its load, the width it renders where not the level's, and
    /// what its encoder does.
    type Pass = (u32, LoadAction, Option<u32>, &'static [Act]);

    /// Passes, and whether a device without the loop copies for them.
    const ROWS: [(&str, &[Pass], bool); 11] = [
        (
            "down and up",
            &[
                (1, LoadAction::Clear, None, &[Act::Step(Over::All, 0, 0)]),
                (2, LoadAction::Clear, None, &[Act::Step(Over::All, 1, 0)]),
                (3, LoadAction::Clear, None, &[Act::Step(Over::All, 2, 0)]),
                (4, LoadAction::Clear, None, &[Act::Step(Over::All, 3, 0)]),
                (3, LoadAction::Clear, None, &[Act::Step(Over::All, 4, 0)]),
                (2, LoadAction::Clear, None, &[Act::Step(Over::All, 3, 0)]),
                (1, LoadAction::Clear, None, &[Act::Step(Over::All, 2, 0)]),
                (0, LoadAction::Clear, None, &[Act::Step(Over::All, 1, 0)]),
            ],
            false,
        ),
        (
            "a level below and one above, in a pass that keeps nothing",
            &[(
                2,
                LoadAction::DontCare,
                None,
                &[
                    Act::Fill(Over::All),
                    Act::Step(Over::Left, 1, 1),
                    Act::Step(Over::Right, 3, -1),
                ],
            )],
            false,
        ),
        (
            "the rendered level, loaded",
            &[(
                1,
                LoadAction::Load,
                None,
                &[Act::Step(Over::Left, 1, 1), Act::Step(Over::Right, 0, 0)],
            )],
            true,
        ),
        (
            "the rendered level, after a barrier",
            &[(
                1,
                LoadAction::Clear,
                None,
                &[
                    Act::Step(Over::Left, 0, 0),
                    Act::Barrier,
                    Act::Step(Over::Right, 1, -1),
                ],
            )],
            true,
        ),
        (
            "a level below, and the same draw again after a barrier",
            &[(
                1,
                LoadAction::Clear,
                None,
                &[Act::Step(Over::All, 0, 0), Act::Barrier, Act::Again],
            )],
            true,
        ),
        (
            "the rendered level, after a barrier before any draw",
            &[(
                1,
                LoadAction::Clear,
                None,
                &[Act::Barrier, Act::Step(Over::Right, 1, -1)],
            )],
            true,
        ),
        (
            "the rendered level's texture, then the pyramid, then after a barrier",
            &[(
                1,
                LoadAction::Clear,
                None,
                &[
                    Act::Own(Over::Left),
                    Act::Step(Over::All, 0, 0),
                    Act::Barrier,
                    Act::Step(Over::Right, 1, -1),
                    Act::Step(Over::Left, 3, 0),
                ],
            )],
            true,
        ),
        (
            "the rendered level's texture alone, after a draw",
            &[(
                1,
                LoadAction::Clear,
                None,
                &[Act::Fill(Over::Left), Act::Own(Over::Right)],
            )],
            true,
        ),
        (
            "a level beside what the pass renders of it",
            &[(
                1,
                LoadAction::Clear,
                Some(WIDTH / 4),
                &[Act::Step(Over::Left, 1, 1)],
            )],
            true,
        ),
        (
            "an encoder that goes on in another's rendering",
            &[(
                1,
                LoadAction::Clear,
                None,
                &[
                    Act::Fill(Over::Left),
                    Act::Join,
                    Act::Step(Over::Right, 1, -1),
                ],
            )],
            true,
        ),
        (
            "a declared pyramid",
            &[(
                1,
                LoadAction::Clear,
                None,
                &[Act::Declare, Act::Step(Over::All, 0, 0)],
            )],
            true,
        ),
    ];

    /// The pyramid's words, a level after the other, as the draws leave them one by one.
    struct Words(Vec<Vec<u32>>);

    impl Words {
        /// The bytes of level `level`.
        fn bytes(&self, level: u32) -> Vec<u8> {
            (self.0[level as usize].iter())
                .flat_map(|word| word.to_le_bytes())
                .collect()
        }

        /// The word of level `level` at `[x, y]` of 0 to 1 across it, clamped to its edges.
        fn at(&self, level: u32, [x, y]: [f32; 2]) -> u32 {
            let side = WIDTH >> level;
            let texel = |at: f32| ((at * side as f32).floor() as i32).clamp(0, side as i32 - 1);
            self.0[level as usize][(texel(y) as u32 * side + texel(x) as u32) as usize]
        }
    }

    /// The words every device leaves are those of the draws in order, and a device without the
    /// loop copies for a row where the row says so, and nothing for the others, for which it makes
    /// no shadow.
    #[test]
    fn every_device_samples_a_pyramid_beside_the_level_its_pass_renders() {
        const LOOP: &std::ffi::CStr = ash::ext::attachment_feedback_loop_layout::NAME;
        const UNIFIED: &std::ffi::CStr = c"VK_KHR_unified_image_layouts";
        let fixture = library(&fixtures_dir().join("forms").join("pyramid_steps.ll"));
        let made = |fragment: &str| {
            let function = |name: &str| {
                StageSource::Function(FunctionDescriptor::new(
                    fixture.function(name).expect("the function"),
                ))
            };
            let mut d = RenderPipelineDescriptor::new(function("pyramid_whole"));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
            d
        };
        let views: [&'static [&'static std::ffi::CStr]; 3] = [&[], &[LOOP], &[LOOP, UNIFIED]];
        for without in views {
            let options = || DeviceOptions {
                without,
                ..DeviceOptions::default()
            };
            each_device_with(options, |name, _, device| {
                let ok = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {error}"));
                };
                for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                    device.grant_indices(class, first, 8).expect("a grant");
                }
                let state = |fragment: &str| {
                    (device.new_render_pipeline_state(&made(fragment), |of| {
                        Ok(vec![CONSTEXPR; of.len()])
                    }))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                let (fill, step) = (state("pyramid_fill"), state("pyramid_step"));
                let format = PixelFormat::R32Uint;
                let mut td = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, WIDTH);
                td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                td.storage_mode = StorageMode::Shared;
                td.mipmap_level_count = LEVELS;
                let chain = device.new_texture(&td, Some(4096)).expect("a pyramid");
                let own =
                    (chain.new_texture_view(format, TextureType::Type2D, 1..2, 0..1, Some(4097)))
                        .expect("a texture of level 1");
                let queue = device.new_command_queue(4).expect("a queue");
                let has = &device.core().capabilities;
                // Where the pass renders its attachment in the general layout, and set 1 has an
                // element for the pyramid in it.
                let unified = chain.home() == ash::vk::ImageLayout::GENERAL;
                let beside = unified || device.core().arrays.fetch_elements > 0;
                let counted = !has.feedback_loop && (unified || chain.takes_input()) && beside;
                for (row, passes, copies) in ROWS {
                    let mut held = Words(
                        (0..LEVELS)
                            .map(|level| {
                                let side = WIDTH >> level;
                                (0..side * side)
                                    .map(|at| at * 17 + level * 10_007 + 3)
                                    .collect()
                            })
                            .collect(),
                    );
                    for level in 0..LEVELS {
                        put(&chain, level, 0, &held.bytes(level));
                    }
                    let before = device.counters().metrics();
                    let cb = queue.command_buffer().expect("a command buffer");
                    let mut word = 1000;
                    for &(level, load, width, acts) in passes {
                        let side = WIDTH >> level;
                        let mut d = RenderPassDescriptor {
                            render_target_width: width.unwrap_or(0),
                            ..RenderPassDescriptor::default()
                        };
                        let c = &mut d.color_attachments[0];
                        c.texture = Some(chain.clone());
                        c.level = level;
                        c.load_action = load;
                        c.clear_color = ClearColor::new(f64::from(CLEAR), 0.0, 0.0, 0.0);
                        if load == LoadAction::Clear {
                            for y in 0..side {
                                for x in 0..width.unwrap_or(side) {
                                    held.0[level as usize][(y * side + x) as usize] = CLEAR;
                                }
                            }
                        }
                        let mut encoder = cb.render_command_encoder(&d).expect("an encoder");
                        ok(encoder.set_fragment_texture(Some(&chain), 0));
                        for &act in acts {
                            let (over, from, beside) = match act {
                                Act::Fill(over) => (over, None, 0),
                                Act::Step(over, from, beside) => (over, Some(from), beside),
                                Act::Own(over) => (over, Some(0), 0),
                                // It reads another level than it renders, so leaves the same words.
                                Act::Again => {
                                    ok(encoder.draw_primitives(
                                        PrimitiveType::Triangle,
                                        0,
                                        3,
                                        1,
                                        0,
                                    ));
                                    continue;
                                }
                                Act::Barrier => {
                                    ok(encoder.memory_barrier());
                                    continue;
                                }
                                Act::Declare => {
                                    let usage = ResourceUsage::READ;
                                    ok(encoder.use_resource(Resource::Texture(&chain), usage));
                                    continue;
                                }
                                Act::Join => {
                                    encoder.end_encoding();
                                    d.color_attachments[0].load_action = LoadAction::Load;
                                    encoder = cb.render_command_encoder(&d).expect("an encoder");
                                    ok(encoder.set_fragment_texture(Some(&chain), 0));
                                    continue;
                                }
                            };
                            word += 1;
                            let scale = 1.0 / side as f32;
                            let (offset, spread) = (beside as f32 * 0.5, scale * 0.25);
                            let level_read = from.unwrap_or(0);
                            let mut bytes: Vec<u8> = [scale, scale, offset, 0.0, spread, spread]
                                .into_iter()
                                .chain([level_read as f32])
                                .flat_map(f32::to_le_bytes)
                                .collect();
                            bytes.extend(u32::to_le_bytes(word));
                            let half = side / 2;
                            let columns = match over {
                                Over::All => 0..side,
                                Over::Left => 0..half,
                                Over::Right => half..side,
                            };
                            let mut drawn = Vec::new();
                            for y in 0..side {
                                for x in columns.clone() {
                                    let at = [
                                        (x as f32 + 0.5) * scale + offset,
                                        (y as f32 + 0.5) * scale,
                                    ];
                                    let sample = |dx: f32, dy: f32| {
                                        // The rendered level's own texture holds it as its first.
                                        let level = match act {
                                            Act::Own(_) => level,
                                            _ => level_read,
                                        };
                                        held.at(level, [at[0] + dx * spread, at[1] + dy * spread])
                                    };
                                    let texel = match from {
                                        None => x * 7 + y * 131 + word,
                                        Some(_) => (sample(-1.0, -1.0))
                                            .wrapping_add(sample(1.0, -1.0).wrapping_mul(3))
                                            .wrapping_add(sample(-1.0, 1.0).wrapping_mul(5))
                                            .wrapping_add(sample(1.0, 1.0).wrapping_mul(7))
                                            .wrapping_add(word),
                                    };
                                    drawn.push(((y * side + x) as usize, texel));
                                }
                            }
                            for (at, texel) in drawn {
                                held.0[level as usize][at] = texel;
                            }
                            let single = matches!(act, Act::Own(_));
                            ok(encoder.set_render_pipeline_state(match from {
                                None => &fill,
                                Some(_) => &step,
                            }));
                            if single {
                                ok(encoder.set_fragment_texture(Some(&own), 0));
                            }
                            encoder.set_scissor_rect(ScissorRect {
                                x: columns.start.into(),
                                y: 0,
                                width: (columns.end - columns.start).into(),
                                height: side.into(),
                            });
                            ok(encoder.set_fragment_bytes(&bytes, 0));
                            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                            if single {
                                ok(encoder.set_fragment_texture(Some(&chain), 0));
                            }
                        }
                        encoder.end_encoding();
                    }
                    ran(name, &cb);
                    let after = device.counters().metrics();
                    for level in 0..LEVELS {
                        let want = held.bytes(level);
                        let got = texels_of(&chain, level, 0, want.len());
                        assert!(got == want, "{name}: {row}: level {level}'s words");
                    }
                    let copied =
                        after.attachment_read_copy_bytes - before.attachment_read_copy_bytes;
                    println!(
                        "beside_reads: {name}: loop {}, home general {unified}, counted {counted}: \
                         {row}: {copied} bytes copied, {} renderings ended early, {} barriers",
                        has.feedback_loop,
                        after.rendering_interrupts - before.rendering_interrupts,
                        after.barriers - before.barriers,
                    );
                    if has.feedback_loop {
                        assert_eq!(copied, 0, "{name}: {row}");
                    }
                    if counted {
                        assert_eq!(copied > 0, copies, "{name}: {row}: {copied} bytes copied");
                        let shadows = device.counters().gauges().shadows;
                        assert!(copies || shadows == 0, "{name}: {row}: {shadows} shadows");
                    }
                }
            });
        }
    }
}
