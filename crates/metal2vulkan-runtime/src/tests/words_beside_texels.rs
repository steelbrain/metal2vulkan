//! Bytes draws read as words of a buffer and as texels of a texture over it, where the driver-bug
//! row `floor::DriverBug::WordsBesideTexels` applies (`crate::beside`): the draw that reads them the
//! other way than one before it ends the rendering for a barrier, once for each turn. Without the
//! row, two reads end nothing.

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
        Buffer, RenderCommandEncoder, Resource, ResourceUsage, StorageMode, TextureDescriptor,
        TextureType, TextureUsage,
    };

    /// The texture's sides in texels, and how far apart its rows start in the buffer, which holds
    /// eight more than the texture.
    const SIDE: u32 = 8;
    const PITCH: usize = 256;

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
            let mut bytes = floats(&GREEN);
            bytes.resize(2 * SIDE as usize * PITCH, 0);
            let [under, other] = [0; 2].map(|_: i32| kit.buffers.borrow_mut().of(&device, &bytes));
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Shared;
            let texture = done(name, under.new_texture(&d, kit.index(), 0, PITCH as u64));
            if texture.texels_span().is_none() {
                return skipped(name, "a texture over a buffer lies in an image of its own");
            }
            let row = device.core().has_bug(DriverBug::WordsBesideTexels);
            let check = |row: bool| {
                let turns = |what: &str, ended: u64, record: &dyn Fn(&mut RenderCommandEncoder)| {
                    let target = kit.target(8);
                    let interrupts = || device.counters().metrics().rendering_interrupts;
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
