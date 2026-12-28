//! A draw that samples other levels of the depth image its pass writes, through a texture that
//! reaches the written level too, the level a uniform's: the passes of a pyramid of depths, down
//! and up.
//!
//! Such a draw samples the image itself, in the general layout, with nothing copied, where Metal
//! leaves what the written level holds undefined to it: the pass's load wrote the level whole, and
//! no memory barrier came in the pass. An image at home in the general layout moves nowhere and its
//! pass's rendering never ends; another moves there once a pass. Elsewhere the read of the written
//! level is defined, no device reads it in a draw that writes it, and the draw is refused: a loaded
//! level, a draw after a memory barrier. A texture of other levels alone reads them there.
//!
//! Each level's depths and its stencil are held texel by texel. One driver writes the stencil of
//! every level at level 0's place (the runtime's README, Known gaps of textures): the test asks each
//! device with two passes, says so in its output, and there holds level 0's stencil to what that
//! leaves and no other level's.
//!
//! The functions are the owned fixture `forms/depth_pyramids`, whose codes tell which texels each
//! sample read; the conformance cases `depth_pyramids` hold Metal's answers.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_with, ran};
    use crate::tests::draw::on_device::{bytes_of, library, Buffers, CONSTEXPR};
    use crate::texture::TextureObject;
    use crate::{
        AttachmentReadCause, BlitOption, BufferLayout, CompareFunction, DepthStencilDescriptor,
        DeviceOptions, DrawKind, Error, FunctionDescriptor, Gap, IndexClass, LoadAction, PassCut,
        PixelFormat, PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor, ScissorRect,
        StageSource, StencilDescriptor, StencilOperation, StoreAction, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;

    const LEVELS: u32 = 4;
    /// Past 32 pixels at level 1, to which a pass's clear rounds the area it renders.
    const SIDE: u32 = 128;
    /// The codes of a depth of one.
    const CODES: f32 = 65536.0;
    /// What a pass clears its level to.
    const CLEAR: u32 = 16384;
    const CLEAR_STENCIL: u8 = 3;

    /// The half of the written level a draw covers.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Over {
        All,
        Left,
        Right,
    }

    /// What an encoder does between its begin and its end.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Act {
        /// A code for each pixel, with no read.
        Fill(Over),
        /// Four samples of a level of the whole pyramid.
        Step(Over, u32),
        /// The same of a texture of the levels from 2 alone.
        Below(Over, u32),
        /// One of level 0, through a texture of that level alone at the slot looked at first or
        /// last, and one of a level of the whole pyramid.
        Pair(Over, u32),
        /// Writes no depth, and marks the stencil where a level's codes are even.
        Mark(Over, u32),
        Barrier,
        /// The pass is cut in two (`RenderCommandEncoder::continue_in`).
        Cut,
        /// [`Step`](Self::Step), refused, the encoder drawing on.
        Refused(Over, u32),
    }

    /// A pass: the level it writes, its load, and what its encoder does.
    type Pass = (u32, LoadAction, &'static [Act]);

    /// Passes, and how many of them move an image that is not at home in the general layout, with
    /// the renderings ended early on a device whose images are, and on one whose images are not:
    /// there a move behind a draw ends one, and a texture of other levels alone ends none.
    const ROWS: [(&str, &[Pass], u64, [u64; 2]); 10] = [
        (
            "down and up",
            &[
                (0, LoadAction::Clear, &[Act::Fill(Over::All)]),
                (1, LoadAction::Clear, &[Act::Step(Over::All, 0)]),
                (2, LoadAction::Clear, &[Act::Step(Over::All, 1)]),
                (3, LoadAction::Clear, &[Act::Step(Over::All, 2)]),
                (2, LoadAction::Clear, &[Act::Step(Over::All, 3)]),
                (1, LoadAction::Clear, &[Act::Step(Over::All, 2)]),
                (0, LoadAction::Clear, &[Act::Step(Over::All, 1)]),
            ],
            6,
            [0, 0],
        ),
        (
            "a level above and one below, in a pass that keeps nothing",
            &[(
                1,
                LoadAction::DontCare,
                &[
                    Act::Fill(Over::All),
                    Act::Step(Over::Left, 0),
                    Act::Step(Over::Right, 2),
                ],
            )],
            1,
            [0, 1],
        ),
        (
            "a texture of other levels beside the whole pyramid",
            &[(1, LoadAction::Clear, &[Act::Pair(Over::All, 2)])],
            1,
            [0, 0],
        ),
        (
            "a texture of other levels, then the pyramid, then that texture",
            &[(
                1,
                LoadAction::Clear,
                &[
                    Act::Below(Over::All, 3),
                    Act::Step(Over::Left, 0),
                    Act::Below(Over::Right, 2),
                ],
            )],
            1,
            [0, 1],
        ),
        (
            "a loaded level, and a texture of others",
            &[(
                1,
                LoadAction::Load,
                &[Act::Below(Over::Left, 2), Act::Fill(Over::Right)],
            )],
            0,
            [0, 0],
        ),
        (
            "a loaded level",
            &[(
                1,
                LoadAction::Load,
                &[Act::Refused(Over::Left, 0), Act::Below(Over::Right, 3)],
            )],
            0,
            [0, 0],
        ),
        (
            "after a barrier",
            &[(
                1,
                LoadAction::Clear,
                &[
                    Act::Step(Over::Left, 0),
                    Act::Barrier,
                    Act::Refused(Over::Right, 0),
                    Act::Fill(Over::Right),
                ],
            )],
            1,
            [0, 0],
        ),
        (
            "a pass cut before its first read",
            &[(
                1,
                LoadAction::Clear,
                &[Act::Fill(Over::All), Act::Cut, Act::Step(Over::Left, 0)],
            )],
            1,
            [0, 0],
        ),
        // A draw that writes no depth has the pass render it read-only, which ends the rendering
        // behind the draw that wrote it, and so does the next that writes it.
        (
            "a draw that writes no depth between two that do",
            &[(
                0,
                LoadAction::Clear,
                &[
                    Act::Step(Over::Left, 1),
                    Act::Mark(Over::Right, 3),
                    Act::Step(Over::Right, 2),
                ],
            )],
            1,
            [2, 2],
        ),
        (
            "a draw that writes no depth first",
            &[(
                0,
                LoadAction::Clear,
                &[Act::Mark(Over::All, 3), Act::Step(Over::Right, 1)],
            )],
            1,
            [2, 3],
        ),
    ];

    /// What the pyramid holds, as the draws leave it one by one: each level's codes and stencil. In
    /// `one_place` the stencil of every level goes over level 0's first texels.
    struct Held {
        codes: Vec<Vec<u32>>,
        stencils: Vec<Vec<u8>>,
        one_place: bool,
    }

    impl Held {
        /// A pass over level `level` leaves `value` in the stencil of its texel `at`.
        fn mark(&mut self, level: u32, at: usize, value: u8) {
            let side = (SIDE >> level) as usize;
            match self.one_place {
                true => self.stencils[0][at / side * SIDE as usize + at % side] = value,
                false => self.stencils[level as usize][at] = value,
            }
        }

        /// The code of level `level` at `at` of a side of 0 to 1.
        fn at(&self, level: u32, [x, y]: [f32; 2]) -> u32 {
            let side = SIDE >> level;
            let texel = |at: f32| ((at * side as f32) as u32).min(side - 1);
            self.codes[level as usize][(texel(y) * side + texel(x)) as usize]
        }
    }

    /// The depths every device leaves are those of the draws in order, with nothing copied; the
    /// moves to the general layout and the renderings ended early are the rows'.
    #[test]
    fn every_device_samples_a_pyramid_of_depths_beside_the_level_its_pass_writes() {
        const LOOP: &std::ffi::CStr = ash::ext::attachment_feedback_loop_layout::NAME;
        const UNIFIED: &std::ffi::CStr = c"VK_KHR_unified_image_layouts";
        let fixture = library(&fixtures_dir().join("forms").join("depth_pyramids.ll"));
        let views: [&'static [&'static std::ffi::CStr]; 4] =
            [&[], &[LOOP], &[UNIFIED], &[LOOP, UNIFIED]];
        for without in views {
            let options = || DeviceOptions {
                without,
                ..DeviceOptions::default()
            };
            each_device_with(options, |name, _, device| {
                let _grants = [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)]
                    .map(|(class, first)| device.grant_indices(class, first, 8).expect("a grant"));
                for (format, at) in [
                    (PixelFormat::Depth32Float, 4096),
                    (PixelFormat::Depth32FloatStencil8, 4100),
                ] {
                    pyramids(name, &device, &fixture, (format, at));
                }
            });
        }
    }

    /// The rows over a pyramid of `format`, its textures' indices from `at` on.
    fn pyramids(
        name: &str,
        device: &crate::Device,
        fixture: &crate::Library,
        (format, at): (PixelFormat, u32),
    ) {
        let name = &format!("{name}: {format:?}");
        let ok = |result: Result<(), Error>| {
            result.unwrap_or_else(|error| panic!("{name}: {error}"));
        };
        let stencils = format == PixelFormat::Depth32FloatStencil8;
        let state = |fragment: &str| {
            let function = |name: &str| {
                StageSource::Function(FunctionDescriptor::new(
                    fixture.function(name).expect("the function"),
                ))
            };
            let mut d = RenderPipelineDescriptor::new(function("depth_pyramid_whole"));
            d.fragment = Some(function(fragment));
            d.depth_format = Some(format);
            d.stencil_format = stencils.then_some(format);
            (device.new_render_pipeline_state(&d, |of| Ok(vec![CONSTEXPR; of.len()])))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let [fill, step, pair, mark] = ["fill", "step", "pair", "mark"]
            .map(|function| state(&format!("depth_pyramid_{function}")));
        let tests = |write: bool| {
            let mut face = StencilDescriptor::default();
            if stencils {
                face.depth_stencil_pass_operation = StencilOperation::Replace;
            }
            let mut d = DepthStencilDescriptor::default();
            d.depth_compare_function = CompareFunction::Always;
            d.depth_write_enabled = write;
            (d.front_face_stencil, d.back_face_stencil) = (face, face);
            device.new_depth_stencil_state(&d)
        };
        let (writing, still) = (tests(true), tests(false));
        let mut td = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        td.storage_mode = crate::StorageMode::Private;
        td.mipmap_level_count = LEVELS;
        let chain = device.new_texture(&td, Some(at)).expect("a pyramid");
        let part = |levels, index| {
            (chain.new_texture_view(format, TextureType::Type2D, levels, 0..1, Some(index)))
                .expect("a texture of some levels")
        };
        let (first, below) = (part(0..1, at + 1), part(2..LEVELS, at + 2));
        let queue = device.new_command_queue(4).expect("a queue");
        let general = chain.home() == ash::vk::ImageLayout::GENERAL;
        let one_place = stencils && {
            // Levels 0 and 1 cleared to 1 and to 2, and level 0's stencil copied out.
            let cb = queue.command_buffer().expect("a command buffer");
            for level in [0, 1] {
                let mut d = RenderPassDescriptor::default();
                let z = &mut d.depth_attachment;
                (z.texture, z.level) = (Some(chain.clone()), level);
                (z.load_action, z.store_action) = (LoadAction::Clear, StoreAction::Store);
                let s = &mut d.stencil_attachment;
                (s.texture, s.level) = (Some(chain.clone()), level);
                (s.load_action, s.store_action) = (LoadAction::Clear, StoreAction::Store);
                s.clear_stencil = level + 1;
                let encoder = cb.render_command_encoder(&d).expect("an encoder");
                encoder.end_encoding();
            }
            let mut buffers = Buffers::sized(device, 1 << 16);
            let out = buffers.of(device, &vec![0; (SIDE * SIDE) as usize]);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            ok(blit.copy_from_texture_to_buffer_with_options(
                &chain,
                TexturePlace::default(),
                [SIDE, SIDE, 1],
                &out,
                BufferLayout {
                    offset: 0,
                    bytes_per_row: SIDE.into(),
                    bytes_per_image: (SIDE * SIDE).into(),
                },
                BlitOption::StencilFromDepthStencil,
            ));
            blit.end_encoding();
            ran(name, &cb);
            bytes_of(&out)[0] == 2
        };
        let found = match (stencils, one_place) {
            (false, _) => "no stencil",
            (true, false) => "each level's stencil at its own place, all held",
            (true, true) => {
                "STENCILS NOT HELD past level 0: a pass writes every level's at level 0's place"
            }
        };
        println!("beside_depth_reads: {name}: {found}");
        for (row, passes, moves, interrupts) in ROWS {
            let marks = (passes.iter()).any(|p| p.2.iter().any(|act| matches!(act, Act::Mark(..))));
            if marks && !stencils {
                continue;
            }
            let mut held = Held {
                codes: (0..LEVELS)
                    .map(|level| vec![0; ((SIDE >> level) * (SIDE >> level)) as usize])
                    .collect(),
                stencils: (0..LEVELS)
                    .map(|level| vec![0; ((SIDE >> level) * (SIDE >> level)) as usize])
                    .collect(),
                one_place,
            };
            let mut word = 1000;
            // Every level filled first, each by a pass of its own.
            let filled = (0..LEVELS)
                .map(|level| (level, LoadAction::Clear, &[Act::Fill(Over::All)] as &[Act]));
            let filled: Vec<Pass> = filled.collect();
            let mut before = device.counters().metrics();
            for (passes, counted) in [(&filled[..], false), (passes, true)] {
                if counted {
                    before = device.counters().metrics();
                }
                let mut cb = queue.command_buffer().expect("a command buffer");
                for &(level, load, acts) in passes {
                    let side = SIDE >> level;
                    let mut d = RenderPassDescriptor::default();
                    let z = &mut d.depth_attachment;
                    (z.texture, z.level) = (Some(chain.clone()), level);
                    (z.load_action, z.store_action) = (load, StoreAction::Store);
                    z.clear_depth = f64::from(CLEAR) / f64::from(CODES);
                    if stencils {
                        let s = &mut d.stencil_attachment;
                        (s.texture, s.level) = (Some(chain.clone()), level);
                        (s.load_action, s.store_action) = (load, StoreAction::Store);
                        s.clear_stencil = CLEAR_STENCIL.into();
                    }
                    if load == LoadAction::Clear {
                        held.codes[level as usize].fill(CLEAR);
                        for at in 0..(side * side) as usize {
                            held.mark(level, at, CLEAR_STENCIL);
                        }
                    }
                    let mut encoder = cb.render_command_encoder(&d).expect("an encoder");
                    ok(encoder.set_fragment_texture(Some(&first), 1));
                    for &act in acts {
                        let (over, from) = match act {
                            Act::Fill(over) => (over, None),
                            Act::Step(over, from)
                            | Act::Below(over, from)
                            | Act::Pair(over, from)
                            | Act::Mark(over, from)
                            | Act::Refused(over, from) => (over, Some(from)),
                            Act::Barrier => {
                                ok(encoder.memory_barrier());
                                continue;
                            }
                            Act::Cut => {
                                let next = queue.command_buffer().expect("a command buffer");
                                let cut = (encoder.continue_in(&next))
                                    .unwrap_or_else(|error| panic!("{name}: {row}: {error}"));
                                assert_eq!(cut, PassCut::Cut, "{name}: {row}");
                                ok(cb.commit());
                                cb = next;
                                continue;
                            }
                        };
                        word += 1;
                        let marking = matches!(act, Act::Mark(..));
                        let scale = 1.0 / side as f32;
                        let spread = scale * 0.25;
                        let bound = match act {
                            Act::Below(..) => (&below, 2),
                            _ => (&chain, 0),
                        };
                        let read = from.unwrap_or(0) - from.map_or(0, |_| bound.1);
                        let mut bytes: Vec<u8> =
                            [scale, scale, 0.0, 0.0, spread, spread, read as f32]
                                .into_iter()
                                .flat_map(f32::to_le_bytes)
                                .collect();
                        bytes.extend(u32::to_le_bytes(word));
                        bytes.extend(CODES.to_le_bytes());
                        bytes.extend((1.0 / CODES).to_le_bytes());
                        let half = side / 2;
                        let columns = match over {
                            Over::All => 0..side,
                            Over::Left => 0..half,
                            Over::Right => half..side,
                        };
                        ok(encoder.set_fragment_texture(Some(bound.0), 0));
                        ok(encoder.set_render_pipeline_state(match act {
                            Act::Fill(..) => &fill,
                            Act::Pair(..) => &pair,
                            Act::Mark(..) => &mark,
                            _ => &step,
                        }));
                        let tests = if marking { &still } else { &writing };
                        ok(encoder.set_depth_stencil_state(Some(tests)));
                        encoder.set_stencil_reference_value(word & 0xff);
                        encoder.set_scissor_rect(ScissorRect {
                            x: columns.start.into(),
                            y: 0,
                            width: (columns.end - columns.start).into(),
                            height: side.into(),
                        });
                        ok(encoder.set_fragment_bytes(&bytes, 0));
                        let drew = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                        if matches!(act, Act::Refused(..)) {
                            let kind = DrawKind::AttachmentRead {
                                cause: AttachmentReadCause::DepthStencil,
                            };
                            assert!(
                                matches!(&drew, Err(Error::Unsupported(Gap::Draw { kind: k })) if *k == kind),
                                "{name}: {row}: {drew:?}"
                            );
                            continue;
                        }
                        drew.unwrap_or_else(|error| panic!("{name}: {row}: {error}"));
                        let mut drawn = Vec::new();
                        for y in 0..side {
                            for x in columns.clone() {
                                let at = |level: u32, dx: f32, dy: f32| {
                                    held.at(
                                        level,
                                        [
                                            (x as f32 + 0.5) * scale + dx * spread,
                                            (y as f32 + 0.5) * scale + dy * spread,
                                        ],
                                    )
                                };
                                let code = match (act, from) {
                                    (_, None) => x * 1031 + y * 4099 + word,
                                    (Act::Mark(..), Some(from)) => at(from, 0.0, 0.0),
                                    (Act::Pair(..), Some(from)) => {
                                        at(0, -1.0, -1.0) + at(from, -1.0, -1.0) * 3 + word
                                    }
                                    (_, Some(from)) => {
                                        at(from, -1.0, -1.0)
                                            + at(from, 1.0, -1.0) * 3
                                            + at(from, -1.0, 1.0) * 5
                                            + at(from, 1.0, 1.0) * 7
                                            + word
                                    }
                                };
                                drawn.push(((y * side + x) as usize, code & 0xffff));
                            }
                        }
                        for (at, code) in drawn {
                            if !marking {
                                held.codes[level as usize][at] = code;
                            }
                            if !marking || code & 1 == 0 {
                                held.mark(level, at, word as u8);
                            }
                        }
                    }
                    encoder.end_encoding();
                }
                ran(name, &cb);
            }
            let after = device.counters().metrics();
            assert_eq!(
                after.attachment_read_copies - before.attachment_read_copies,
                0,
                "{name}: {row}: copies"
            );
            assert_eq!(
                after.rendering_interrupts - before.rendering_interrupts,
                interrupts[usize::from(!general)],
                "{name}: {row}: renderings ended early, home general {general}"
            );
            println!(
                "beside_depth_reads: {name}: home general {general}: {row}: {} of {moves} moved, {} \
                 renderings ended early, {} barriers",
                after.home_moves - before.home_moves,
                after.rendering_interrupts - before.rendering_interrupts,
                after.barriers - before.barriers,
            );
            // Each level's depths, then its stencil, or level 0's alone where all lie in one place.
            let cb = queue.command_buffer().expect("a command buffer");
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            let mut outs = Vec::new();
            let mut buffers = Buffers::sized(device, 1 << 18);
            let depths = match stencils {
                true => BlitOption::DepthFromDepthStencil,
                false => BlitOption::None,
            };
            let marked = match (stencils, one_place) {
                (false, _) => 0,
                (true, true) => 1,
                (true, false) => LEVELS,
            };
            let depths = (0..LEVELS).map(|level| (level, depths, 4));
            let marked = (0..marked).map(|level| (level, BlitOption::StencilFromDepthStencil, 1));
            for (level, option, texel) in depths.chain(marked) {
                let side = SIDE >> level;
                let out = buffers.of(device, &vec![0; (side * side * texel) as usize]);
                let from = TexturePlace {
                    slice: 0,
                    level,
                    origin: [0; 3],
                };
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: u64::from(side * texel),
                    bytes_per_image: u64::from(side * side * texel),
                };
                let size = [side, side, 1];
                ok(blit.copy_from_texture_to_buffer_with_options(
                    &chain, from, size, &out, layout, option,
                ));
                outs.push((level, texel, out));
            }
            blit.end_encoding();
            ran(name, &cb);
            for (level, texel, out) in outs {
                let want: Vec<u8> = match texel {
                    1 => held.stencils[level as usize].clone(),
                    _ => (held.codes[level as usize].iter())
                        .flat_map(|&code| (code as f32 / CODES).to_le_bytes())
                        .collect(),
                };
                assert!(
                    bytes_of(&out) == want,
                    "{name}: {row}: level {level}, {texel} bytes a texel"
                );
            }
        }
    }
}
