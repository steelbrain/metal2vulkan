//! Two textures over one buffer, in place, in one pass: one is rendered, and a draw of the pass
//! reads the other. Metal's textures over a buffer are the bytes their rows lie in, so where no
//! row of one has a byte of the other's, a read of one is no read of the other: it takes the
//! texels the buffer holds there, with no read through the feedback loop, no input attachment, no
//! shadow and no rendering ended for it. Where the two share a row, the read is one of the
//! attachment, and two textures over the very same rows, both read in the pass that renders one,
//! each give what it rendered. Under a device cfg, on every device of the cfg's kind, and once more without the
//! feedback loop where the device has it (`Without::FeedbackLoop`).
//!
//! `examples/runtime_examples`' `own_pixel_fragment` adds the vertices' colour to its texture's
//! texel at the fragment's own pixel, `first_texel_fragment` to its first texel. `llvm-as`
//! assembles them; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device_and_without, Without};
    use crate::tests::draw::on_device::{descriptor, examples, floats, run, state, Buffers, BLUE};
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        AttachmentReadCause, ClearColor, ColorAttachmentDescriptor, DrawKind, Error, Gap,
        IndexClass, LoadAction, MemoryClass, PixelFormat, PrimitiveType, RenderPassDescriptor,
        ScissorRect, StoreAction, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;

    /// Every texture's width and rows, and the bytes of a row, which are the pitch a device's
    /// linear image of the width has: rows of a multiple of its row alignment.
    const WIDTH: u32 = 64;
    const ROWS: u32 = 8;
    const ROW: u64 = 256;

    /// A pass over two textures of the buffer: the target at its start, cleared to green, and the
    /// other at `at`, whose texels are red.
    struct Case {
        name: &'static str,
        /// The other texture's first byte.
        at: u64,
        /// The bytes from a row's start to the next's, of both textures.
        pitch: u64,
        target: TextureUsage,
        other: TextureUsage,
        /// A draw reads the target itself first and adds nothing.
        reads_target: bool,
        /// The other texture is the pass's colour 1, loaded and written by no draw.
        beside: bool,
        /// The draw that adds blue reads the other texture, else the target.
        reads_other: bool,
        /// An earlier pass of the command buffer clears the other texture to red, else the host
        /// writes it.
        before: bool,
    }

    impl Case {
        /// Two textures of both usages, the other at `at`, read by the pass's one draw.
        const fn at(name: &'static str, at: u64) -> Case {
            Case {
                name,
                at,
                pitch: ROW,
                target: BOTH,
                other: BOTH,
                reads_target: false,
                beside: false,
                reads_other: true,
                before: false,
            }
        }

        /// Whether the two textures are over the very same rows.
        fn same(&self) -> bool {
            self.at == 0
        }

        /// Whether the other texture's first row is one of the target's: its first or its last.
        fn meets(&self) -> bool {
            self.same() || self.at == LAST_ROW
        }
    }

    const BOTH: TextureUsage = TextureUsage::RENDER_TARGET.union(TextureUsage::SHADER_READ);

    /// Past the target's rows; where they end; the last of them.
    const APART: u64 = 16_384;
    const TOUCHING: u64 = ROWS as u64 * ROW;
    const LAST_ROW: u64 = TOUCHING - ROW;

    const CASES: [Case; 10] = [
        Case {
            target: TextureUsage::RENDER_TARGET,
            other: TextureUsage::SHADER_READ,
            ..Case::at("a texture read alone beside a target rendered alone", APART)
        },
        Case::at("two textures of both usages", APART),
        Case {
            reads_target: true,
            ..Case::at("the other after the target itself was read", APART)
        },
        Case {
            beside: true,
            reads_other: false,
            ..Case::at("the target itself beside the other as colour 1", APART)
        },
        Case {
            before: true,
            ..Case::at("the other after an earlier pass rendered it", APART)
        },
        Case::at("the other from where the target ends", TOUCHING),
        Case {
            pitch: 4 * ROW,
            ..Case::at("the other's rows between the target's", 2 * ROW)
        },
        Case::at("the other's first row the target's last", LAST_ROW),
        Case {
            reads_target: true,
            ..Case::at("the same after the target itself was read", LAST_ROW)
        },
        Case {
            reads_target: true,
            ..Case::at("the target's very rows after the target itself was read", 0)
        },
    ];

    /// Every case of [`CASES`], its reading draw at the fragment's own pixel and at the first
    /// texel: every texel the draw covers, every row but the target's last, is the texel the draw
    /// names plus blue. The pass counts the reads of the target alone: through the loop one read,
    /// for which the rendering ends and begins again once, else one in place where the target
    /// takes the input attachment usage and the read is at the fragment's own pixel, else from
    /// its shadow, which the pass's clear colour fills with no copy. Where the two textures share
    /// a row, the draw of the other texture is a read of the target through the loop, the shared
    /// row green, and without the loop is refused (`AttachmentReadCause::SharedImage`), as no
    /// shadow of the target holds the other's texels at their places. One of the target's very
    /// rows reads the target there too, from a shadow of its own image, which takes a copy after
    /// the target's draw. Where the device takes one
    /// of the textures in an image of its own, as each does at a pitch that is not its linear
    /// image's (`crate::over`), the texels hold and the counts are not compared, and the
    /// textures that share a row are not run; lavapipe takes every other in place.
    #[test]
    fn every_device_reads_a_texture_beside_a_target_over_other_bytes_of_its_buffer() {
        let Some(library) = examples() else {
            return;
        };
        let format = PixelFormat::RGBA8Unorm;
        let pipeline = |fragment, beside| {
            let mut d = descriptor(&library, fragment, format);
            if beside {
                let mut second = ColorAttachmentDescriptor::new(format);
                second.write_mask = ColorWriteMask::NONE;
                d.color_attachments[1] = Some(second);
            }
            d
        };
        let mut wrong = Vec::new();
        let test = Label::DisjointOvers;
        each_device_and_without(test, Without::FeedbackLoop, |name, _, device| {
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(ROW.is_multiple_of(align), "{name}: rows {align} apart");
            let len = APART + ROW * u64::from(ROWS);
            let indices = IndexClass::Texture.range().start;
            let count = 2 * 2 * CASES.len() as u32;
            (device.grant_indices(IndexClass::Texture, indices, count))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut free = indices..indices + count;
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let contents = buffer.contents().expect("a Shared buffer");
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 2].concat()));
            let colors = [[0.0; 4], BLUE].map(|c| [c; 3].concat());
            let colors = buffers.of(&device, &floats(&colors.concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            let looped = device.core().feedback_loop;
            let reads = [
                ("own_pixel_fragment", true),
                ("first_texel_fragment", false),
            ];
            for (case, (fragment, own_pixel)) in
                (CASES.iter()).flat_map(|case| reads.map(|read| (case, read)))
            {
                let what = format!("{name}: {}, {fragment}", case.name);
                let reading = state(name, &device, &pipeline(fragment, case.beside));
                let mut made = |usage, offset| {
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, ROWS);
                    d.usage = usage;
                    (buffer.new_texture(&d, free.next(), offset, case.pitch))
                        .unwrap_or_else(|error| panic!("{what}: {error}"))
                };
                let (target, other) = (made(case.target, 0), made(case.other, case.at));
                let in_place = target.copied_over().is_none() && other.copied_over().is_none();
                if cfg!(m2v_cpu_icd) {
                    assert_eq!(in_place, case.pitch == ROW, "{what}: in place on lavapipe");
                }
                if !in_place && case.meets() {
                    println!("disjoint_overs: {what}: not in place on this device: not run");
                    continue;
                }
                let rows = (0..u64::from(ROWS)).map(|y| case.at + y * case.pitch);
                // SAFETY: each range lies in the buffer, which is alive, and every command that
                // reached it completed.
                unsafe {
                    std::ptr::write_bytes(contents.as_ptr(), 0, len as usize);
                    for at in rows.filter(|_| !case.before) {
                        let red = [255u8, 0, 0, 255].repeat(WIDTH as usize);
                        let row = contents.as_ptr().add(at as usize);
                        std::ptr::copy_nonoverlapping(red.as_ptr(), row, red.len());
                    }
                }
                settled(&device);
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                if case.before {
                    let mut pass = RenderPassDescriptor::default();
                    let c = &mut pass.color_attachments[0];
                    c.texture = Some(other.clone());
                    c.load_action = LoadAction::Clear;
                    c.clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
                    c.store_action = StoreAction::Store;
                    (command_buffer.render_command_encoder(&pass))
                        .unwrap_or_else(|error| panic!("{what}: {error}"))
                        .end_encoding();
                }
                let mut pass = RenderPassDescriptor::default();
                let c = &mut pass.color_attachments[0];
                c.texture = Some(target.clone());
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor::new(0.0, 1.0, 0.0, 1.0);
                c.store_action = StoreAction::Store;
                if case.beside {
                    let c = &mut pass.color_attachments[1];
                    c.texture = Some(other.clone());
                    c.load_action = LoadAction::Load;
                    c.store_action = StoreAction::Store;
                }
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                ok(encoder.set_render_pipeline_state(&reading));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: 0,
                    width: u64::from(WIDTH),
                    height: u64::from(ROWS - 1),
                });
                if case.reads_target {
                    ok(encoder.set_fragment_texture(Some(&target), 0));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                let source = if case.reads_other { &other } else { &target };
                ok(encoder.set_fragment_texture(Some(source), 0));
                let drawn = encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0);
                encoder.end_encoding();
                run(name, &command_buffer);
                let shared = matches!(
                    drawn,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::AttachmentRead {
                            cause: AttachmentReadCause::SharedImage
                        }
                    }))
                );
                if !looped && case.meets() && !case.same() && shared {
                    println!("disjoint_overs: {what}: refused, as the two share a row");
                    continue;
                }
                if let Err(error) = drawn {
                    wrong.push(format!("{what}: the draw is refused: {error}"));
                    continue;
                }
                let after = device.counters().metrics();
                let counted = [
                    after.attachment_loop_reads - before.attachment_loop_reads,
                    after.attachment_in_place_reads - before.attachment_in_place_reads,
                    after.attachment_read_copies - before.attachment_read_copies,
                    after.rendering_interrupts - before.rendering_interrupts,
                ];
                let inputs = target.takes_input() && (!case.beside || other.takes_input());
                let of_target = u64::from(case.reads_target || !case.reads_other);
                let want = match looped {
                    // Each image moves to the feedback layout as its first read comes.
                    true => {
                        let reads = of_target + u64::from(case.meets());
                        [reads, 0, 0, reads]
                    }
                    false => {
                        let copies = u64::from(case.same());
                        let in_place = of_target * u64::from(own_pixel && inputs);
                        [0, in_place, copies, copies]
                    }
                };
                // The rows the draw covers, each of one texel.
                let mut differ = Vec::new();
                for y in 0..u64::from(ROWS) - 1 {
                    let read = if own_pixel { y } else { 0 };
                    let meets = case.same() || (case.meets() && read == 0);
                    let green = !case.reads_other || meets;
                    let texel = if green {
                        [0u8, 255, 255, 255]
                    } else {
                        [255, 0, 255, 255]
                    };
                    // SAFETY: the row lies in the buffer, which is alive, and every command that
                    // reached it completed.
                    let row = unsafe {
                        let row = contents.as_ptr().add((y * case.pitch) as usize);
                        std::slice::from_raw_parts(row, ROW as usize)
                    };
                    if let Some(got) = row.as_chunks::<4>().0.iter().find(|t| **t != texel) {
                        differ.push(format!("row {y} {got:?} not {texel:?}"));
                    }
                }
                println!(
                    "disjoint_overs: {what}: in place {in_place}; loop reads, in-place reads, \
                     copies and interrupts {counted:?}, {} rows differ",
                    differ.len()
                );
                if !differ.is_empty() || (in_place && counted != want) {
                    wrong.push(format!(
                        "{what}: {} rows differ ({}); loop reads, in-place reads, copies and \
                         interrupts {counted:?}, not {want:?}",
                        differ.len(),
                        differ.first().map_or("", String::as_str),
                    ));
                }
            }
            drop(buffer);
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
        assert!(
            wrong.is_empty(),
            "{} wrong:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
    }
}
