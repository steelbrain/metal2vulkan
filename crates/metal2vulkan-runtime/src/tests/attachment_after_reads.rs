//! A draw renders over texels of a colour attachment that a draw before it read elsewhere than at its
//! fragments' own pixels, a memory barrier between the two, under a device cfg on every device of
//! the cfg's kind and, where it has the attachment feedback loop, again through the view without
//! it: the earlier draw reads what lay there before the later one's colour.
//!
//! The functions are the owned fixture `forms/texel_read_then_rendered`'s: a vertex function and a
//! fragment function that read a texel some way off their pixel after a loop whose
//! length a buffer gives, so that the later draw, which has none, has the time to go first. Without
//! the loop such a read is of the copy the draw takes first, which the later draw's colour does
//! not reach.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_and_without, ran, Without};
    use crate::tests::draw::on_device::{library, put, stage, state, texels_of};
    use crate::{
        ColorAttachmentDescriptor, CullMode, Error, IndexClass, LoadAction, PixelFormat,
        PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor, ScissorRect, StorageMode,
        StoreAction, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::fixtures_dir;

    /// The sides of the fixture's targets and of the corner whose pixels read.
    const SIDE: u32 = 256;
    const CORNER: u32 = 8;
    const TEXELS: u32 = CORNER * CORNER;
    /// How far off its pixel each pass reads: a device orders the colours of pixels near each other
    /// where it may not order those of pixels its rasterizers share out.
    const OFF: [[u32; 2]; 8] = [
        [8, 0],
        [16, 0],
        [32, 0],
        [64, 0],
        [128, 0],
        [0, 64],
        [128, 128],
        [248, 248],
    ];
    /// The reading functions' loop length.
    const ROUNDS: u32 = 1 << 17;

    fn done<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    #[test]
    fn every_device_reads_an_attachment_s_texels_before_a_draw_behind_a_barrier_renders_them() {
        let library = library(
            &fixtures_dir()
                .join("forms")
                .join("texel_read_then_rendered.ll"),
        );
        let format = PixelFormat::R32Uint;
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            done(name, device.grant_indices(IndexClass::Texture, 4096, 2));
            // Each writes the colour its fragment function gives alone.
            let made = |vertex: &str, fragment: &str, color: usize| {
                let mut d = RenderPipelineDescriptor::new(stage(&library, vertex));
                d.fragment = Some(stage(&library, fragment));
                for (at, slot) in d.color_attachments.iter_mut().take(2).enumerate() {
                    let mut c = ColorAttachmentDescriptor::new(format);
                    if at != color {
                        c.write_mask = ColorWriteMask::NONE;
                    }
                    *slot = Some(c);
                }
                state(name, &device, &d)
            };
            let vertices = made("late_texel_vertex", "seen_beside", 1);
            let fragments = made("whole_picture", "late_texel_fragment", 1);
            let renders = made("whole_picture", "word_under", 0);
            let made = |usage, index| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                (d.usage, d.storage_mode) = (usage, StorageMode::Shared);
                done(name, device.new_texture(&d, Some(index)))
            };
            let read = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let (under, beside) = (made(read, 4096), made(TextureUsage::RENDER_TARGET, 4097));
            let whole = ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(SIDE),
                height: u64::from(SIDE),
            };
            let corner = ScissorRect {
                width: u64::from(CORNER),
                height: u64::from(CORNER),
                ..whole
            };
            let queue = done(name, device.new_command_queue(4));
            let rounds: Vec<u8> = [ROUNDS, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
            let ended = u64::from(looped) * OFF.len() as u64;
            let (mut faults, mut counted) = (Vec::new(), Vec::new());
            for in_vertices in [true, false] {
                let (mut late, mut ends) = ([0; OFF.len()], 0);
                for (at, off) in (0..).zip(OFF) {
                    let (held, over) = ((at + 1) << 20, (at + 1) << 28);
                    let words: Vec<u8> = (0..SIDE * SIDE)
                        .flat_map(|n| (held + n).to_le_bytes())
                        .collect();
                    let off: Vec<u8> = off.iter().flat_map(|v| v.to_le_bytes()).collect();
                    put(&under, 0, 0, &words);
                    let mut d = RenderPassDescriptor::default();
                    for (c, texture) in d.color_attachments.iter_mut().zip([&under, &beside]) {
                        c.texture = Some(texture.clone());
                        c.load_action = LoadAction::Load;
                        c.store_action = StoreAction::Store;
                    }
                    let before = device.counters().metrics().rendering_interrupts;
                    let command_buffer = done(name, queue.command_buffer());
                    let mut encoder = done(name, command_buffer.render_command_encoder(&d));
                    encoder.set_cull_mode(CullMode::None);
                    encoder.set_scissor_rect(corner);
                    if in_vertices {
                        done(name, encoder.set_render_pipeline_state(&vertices));
                        done(name, encoder.set_vertex_bytes(&rounds, 0));
                        done(name, encoder.set_vertex_bytes(&off, 1));
                        done(name, encoder.set_vertex_texture(Some(&under), 0));
                        done(
                            name,
                            encoder.draw_primitives(PrimitiveType::Point, 0, TEXELS, 1, 0),
                        );
                    } else {
                        done(name, encoder.set_render_pipeline_state(&fragments));
                        done(name, encoder.set_fragment_bytes(&rounds, 0));
                        done(name, encoder.set_fragment_bytes(&off, 1));
                        done(name, encoder.set_fragment_texture(Some(&under), 0));
                        done(
                            name,
                            encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                        );
                    }
                    done(name, encoder.memory_barrier());
                    encoder.set_scissor_rect(whole);
                    // Two draws that render it: the first alone pays for the reads.
                    for _ in 0..2 {
                        done(name, encoder.set_render_pipeline_state(&renders));
                        done(name, encoder.set_fragment_bytes(&over.to_le_bytes(), 0));
                        done(
                            name,
                            encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                        );
                    }
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    ends += device.counters().metrics().rendering_interrupts - before;
                    let seen = texels_of(&beside, 0, 0, (SIDE * SIDE * 4) as usize);
                    let seen = seen.as_chunks::<4>().0;
                    let [x, y] = OFF[at as usize];
                    for n in 0..TEXELS {
                        let (column, row) = (n % CORNER, n / CORNER);
                        let word = u32::from_le_bytes(seen[(row * SIDE + column) as usize]);
                        match word {
                            _ if word == held + (row + y) * SIDE + column + x => {}
                            _ if word == over => late[at as usize] += 1,
                            _ => panic!("{name}: pixel {n} holds {word}, neither draw's"),
                        }
                    }
                }
                println!(
                    "attachment_after_reads: {name}: the loop {looped}, read by the vertices \
                     {in_vertices}: of {TEXELS} texels each at {OFF:?} the later draw's are {late:?}; \
                     the renderings ended {ends} times"
                );
                if late.iter().any(|n| *n > 0) {
                    faults.push((in_vertices, late));
                }
                counted.push(ends);
            }
            assert!(
                faults.is_empty(),
                "{name}: texels read as the later draw rendered them, by the vertices or not: \
                 {faults:?}"
            );
            assert_eq!(
                counted, [ended; 2],
                "{name}: the loop {looped}: renderings ended"
            );
        });
    }
}
