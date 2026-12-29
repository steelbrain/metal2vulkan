//! Bytes draws read as words of a buffer and as texels of a texture over it, where the driver-bug
//! row `floor::DriverBug::WordsBesideTexels` applies (`crate::beside`): the draw that reads them the
//! other way than one before it ends the rendering for a barrier, once for each turn. Without the
//! row, two reads end nothing.

use crate::beside::Beside;
use crate::memory::BlockId;
use crate::over::Span;

/// The ways of reading an image's bytes, as [`Held`] notes them.
const TEXELS: u8 = 1;
const WORDS: u8 = 2;

/// An image over a buffer as a reader that looks at each at every draw holds it: its bytes, and how
/// they were read since the last barrier.
struct Held {
    lines: Span,
    read: u8,
}

/// `at` places on from the seed, below `bound`.
fn drawn(seed: &mut u64, bound: u64) -> u64 {
    *seed = (seed.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) % bound
}

/// Any run of draws, some reading images over buffers and some words of buffers, takes a barrier
/// wherever a reader that looks at every image at every draw finds one is due: images of other
/// blocks, of bytes in common, inside one another, held late or never read. While no words over an
/// image are read, none is taken.
#[test]
fn every_turn_from_one_way_of_reading_to_the_other_takes_a_barrier() {
    let span = |seed: &mut u64| {
        let start = drawn(seed, 64) * 128;
        Span {
            block: BlockId(drawn(seed, 3)),
            start,
            end: start + (1 + drawn(seed, 12)) * 128,
        }
    };
    let (mut due, mut taken, mut spared) = (0, 0, 0);
    for run in 0..400_u64 {
        let seed = &mut (run + 1);
        let few = drawn(seed, 2) == 0;
        let mut beside = Beside::default();
        let (mut held, mut used) = (Vec::<Held>::new(), Vec::<Span>::new());
        for _ in 0..60 {
            if drawn(seed, 4) == 0 {
                let lines = span(seed);
                let over = |lines: Span| used.iter().any(|words| lines.meets(*words));
                beside.hold(lines, over);
                if !held.iter().any(|image| image.lines == lines) {
                    let read = if over(lines) { WORDS } else { 0 };
                    held.push(Held { lines, read });
                }
            }
            let texels: Vec<Span> = (held.iter())
                .filter(|_| drawn(seed, 3) == 0)
                .map(|image| image.lines)
                .collect();
            let words: Vec<Span> = (0..drawn(seed, 3))
                .map(|_| span(seed))
                .filter(|words| !few || !held.iter().any(|image| image.lines.meets(*words)))
                .collect();
            used.extend(&words);
            let now: Vec<u8> = (held.iter())
                .map(|image| {
                    let texels = texels.contains(&image.lines);
                    let words = words.iter().any(|words| image.lines.meets(*words));
                    (u8::from(texels) * TEXELS) | (u8::from(words) * WORDS)
                })
                .collect();
            let turns = (held.iter().zip(&now)).any(|(image, &now)| {
                now == TEXELS && image.read & WORDS != 0 || now == WORDS && image.read & TEXELS != 0
            });
            let apart = beside.apart(words.iter().copied());
            let met = !apart && beside.read(texels.iter().copied(), words.iter().copied());
            assert!(met || !turns, "run {run}: a turn takes no barrier");
            due += u32::from(turns);
            taken += u32::from(met);
            spared += u32::from(apart && !texels.is_empty());
            for (image, now) in held.iter_mut().zip(now) {
                image.read = if met { now } else { image.read | now };
            }
        }
    }
    println!("{due} barriers due, {taken} taken; {spared} draws of images that noted nothing");
    assert!(due > 1000 && spared > 1000, "{due} due, {spared} spared");
    // One more only where words come first of an image bound and not yet read.
    assert!(taken < due + due / 4, "{taken} taken, {due} due");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::DriverBug;
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{floats, GREEN};
    use crate::tests::early_stages::on_device::{done, FORMAT, WHOLE};
    use crate::tests::passes_apart::on_device::{Kit, TRIANGLE};
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, PassCut, RenderCommandEncoder, Resource, ResourceUsage, StorageMode,
        TextureDescriptor, TextureType, TextureUsage,
    };

    /// The texture's sides in texels.
    const SIDE: u32 = 16;

    /// The images over buffers of their own that one draw after another reads.
    const MANY: usize = 6;

    /// Draws `from`'s first four words as a colour over the whole of the pass.
    fn words(kit: &Kit<'_>, encoder: &mut RenderCommandEncoder, from: &Buffer) {
        let name = kit.name;
        done(name, encoder.set_render_pipeline_state(&kit.solid));
        done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
        done(name, encoder.set_fragment_buffer(Some(from), 0, 0));
        done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
    }

    #[test]
    fn every_device_orders_reads_of_the_same_bytes_as_words_and_as_texels_where_the_row_applies() {
        each_device(|name, _, device| {
            let kit = &Kit::new(name, &device);
            let align = (device.minimum_linear_texture_alignment(FORMAT)).expect("an alignment");
            // How far apart the texture's rows start in the buffer.
            let pitch = u64::from(4 * SIDE).next_multiple_of(align);
            let mut bytes = floats(&GREEN);
            bytes.resize((u64::from(SIDE) * pitch) as usize, 0);
            let [under, other] = [0; 2].map(|_: i32| kit.buffers.borrow_mut().of(&device, &bytes));
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Shared;
            let texture = done(name, under.new_texture(&d, kit.index(), 0, pitch));
            if texture.texels_span().is_none() {
                return skipped(name, "a texture over a buffer lies in an image of its own");
            }
            let many: Vec<_> = (0..MANY)
                .map(|_| {
                    let under = kit.buffers.borrow_mut().of(&device, &bytes);
                    let texture = done(name, under.new_texture(&d, kit.index(), 0, pitch));
                    (texture, under)
                })
                .collect();
            let row = device.core().has_bug(DriverBug::WordsBesideTexels);
            let check = |row: bool| {
                let interrupts = || device.counters().metrics().rendering_interrupts;
                let turns = |what: &str, ended: u64, record: &dyn Fn(&mut RenderCommandEncoder)| {
                    let target = kit.target(8);
                    let before = interrupts();
                    let cb = kit.queue.command_buffer().expect("a command buffer");
                    let mut encoder = kit.open(&cb, &target);
                    record(&mut encoder);
                    encoder.end_encoding();
                    ran(name, &cb);
                    let ended = if row { ended } else { 0 };
                    let got = interrupts() - before;
                    assert_eq!(got, ended, "{name}: {what}, the row applying: {row}");
                };
                turns("texels, then words", 1, &|encoder| {
                    kit.sample(encoder, &texture, 1);
                    words(kit, encoder, &under);
                });
                turns("words, then texels", 1, &|encoder| {
                    words(kit, encoder, &under);
                    kit.sample(encoder, &texture, 1);
                });
                turns("each twice, by turns", 3, &|encoder| {
                    for _ in 0..2 {
                        for _ in 0..2 {
                            kit.sample(encoder, &texture, 1);
                        }
                        for _ in 0..2 {
                            words(kit, encoder, &under);
                        }
                    }
                });
                turns("words of another buffer", 0, &|encoder| {
                    words(kit, encoder, &other);
                    kit.sample(encoder, &texture, 1);
                    words(kit, encoder, &other);
                });
                turns("a buffer bound in another's place", 1, &|encoder| {
                    kit.sample(encoder, &texture, 1);
                    words(kit, encoder, &other);
                    done(name, encoder.set_fragment_buffer(Some(&under), 0, 0));
                    done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                });
                turns("words behind the texels of many images", 1, &|encoder| {
                    for (texture, _) in &many {
                        kit.sample(encoder, texture, 1);
                    }
                    words(kit, encoder, &other);
                    words(kit, encoder, &many[MANY / 2].1);
                });
                turns("declared texels, then words", 1, &|encoder| {
                    let texels = Resource::Texture(&texture);
                    done(name, encoder.use_resource(texels, ResourceUsage::READ));
                    words(kit, encoder, &other);
                    words(kit, encoder, &under);
                });
                turns("texels, declared words, then texels", 2, &|encoder| {
                    kit.sample(encoder, &texture, 1);
                    let words = Resource::Buffer(&under);
                    done(name, encoder.use_resource(words, ResourceUsage::READ));
                    kit.sample(encoder, &texture, 1);
                });
                // A pass cut into a second command buffer, which holds an earlier pass that read
                // the texture or none.
                let cut = |what: &str, earlier: bool, records: [&dyn Fn(&mut _); 2]| {
                    let [first, next] =
                        [0; 2].map(|_: i32| kit.queue.command_buffer().expect("a command buffer"));
                    if earlier {
                        kit.sampled(&next, &texture, &kit.target(8), 1);
                    }
                    let before = interrupts();
                    let mut encoder = kit.open(&first, &kit.target(8));
                    records[0](&mut encoder);
                    assert_eq!(done(name, encoder.continue_in(&next)), PassCut::Cut);
                    records[1](&mut encoder);
                    encoder.end_encoding();
                    ran(name, &first);
                    ran(name, &next);
                    let got = interrupts() - before;
                    assert_eq!(
                        got,
                        u64::from(row),
                        "{name}: {what}, the row applying: {row}"
                    );
                };
                cut(
                    "a cut, then texels and words",
                    false,
                    [&|encoder| kit.sample(encoder, &texture, 1), &|encoder| {
                        kit.sample(encoder, &texture, 1);
                        words(kit, encoder, &under);
                    }],
                );
                cut(
                    "a cut behind texels, then words",
                    true,
                    [&|encoder| words(kit, encoder, &other), &|encoder| {
                        words(kit, encoder, &other);
                        words(kit, encoder, &under);
                    }],
                );
                turns("the same draw behind declared words", 2, &|encoder| {
                    kit.sample(encoder, &texture, 1);
                    let words = Resource::Buffer(&under);
                    done(name, encoder.use_resource(words, ResourceUsage::READ));
                    done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                    done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                });
            };
            check(row);
            if !row {
                lock(&device.core().stands.driver_bugs).push(DriverBug::WordsBesideTexels);
                check(true);
            }
        });
    }
}
