//! Copies from a buffer into part of a texture, each byte read back, on every device of the cfg's
//! kind.
//!
//! RADV of Mesa 26.2.6 and 26.3.2 leaves a 4 x 2 cell of the texels that were there before in a few
//! of a thousand such copies into an optimal image on a Radeon 780M (README, "Known gaps of blit
//! encoders"): a driver fault no form of the runtime's avoids.
//! [`on_device::a_copy_into_part_of_a_level_leaves_no_texel_stale`] fails on such a driver and
//! passes on every other; it is run by name, on each new Mesa.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::labels::Label;
    use crate::{
        BufferLayout, Error, IndexClass, MemoryClass, PixelFormat, StorageMode, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };

    /// The texture's size: a level the fault was measured on, where it left 12 of 4,000 copies of
    /// [`BAND`] rows with a stale cell.
    const SIZE: [u32; 2] = [1920, 1080];
    /// The rows each copy writes: the level's last.
    const BAND: u32 = 216;
    const COPIES: u32 = 4000;

    /// 4,000 copies into the last 216 rows of a 1920 x 1080 `R8Unorm` texture, the bytes of each
    /// unlike each other and unlike those the copy before it wrote there; after each, the rows read
    /// back through a copy into a buffer hold that copy's bytes alone.
    #[test]
    #[ignore = "4,000 copies, for a RADV fault; run it by name with --run-ignored only"]
    fn a_copy_into_part_of_a_level_leaves_no_texel_stale() {
        each_device(Label::PartialCopies, |name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let len = u64::from(SIZE[0] * BAND);
            let shared = || {
                let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
                (device.new_buffer(block.id, 0, len, None)).expect("a buffer")
            };
            let (from, into) = (shared(), shared());
            let index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            let format = PixelFormat::R8Unorm;
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIZE[0], SIZE[1]);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let texture = (device.new_texture(&d, Some(index)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(SIZE[0]),
                bytes_per_image: len,
            };
            let place = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0, SIZE[1] - BAND, 0],
            };
            let size = [SIZE[0], BAND, 1];
            let bytes = |buffer: &crate::Buffer| {
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive and `len` bytes long; no pending work reaches it
                // where this is called, and each slice goes before the next command buffer.
                unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), len as usize) }
            };
            let mut stale = Vec::new();
            for copy in 0..COPIES {
                for (row, texels) in
                    (0u32..).zip(bytes(&from).as_chunks_mut::<{ SIZE[0] as usize }>().0)
                {
                    for (column, texel) in (0u32..).zip(texels) {
                        *texel = ((3 * column) ^ (5 * row)).wrapping_add(37 * copy) as u8;
                    }
                }
                bytes(&into).fill(0);
                // Apart, so the read-back is no part of the copy's own command buffer.
                for back in [false, true] {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                    ok(match back {
                        false => blit.copy_from_buffer(&from, layout, size, &texture, place),
                        true => {
                            blit.copy_from_texture_to_buffer(&texture, place, size, &into, layout)
                        }
                    });
                    blit.end_encoding();
                    ran(name, &command_buffer);
                }
                let (want, got) = (bytes(&from), bytes(&into));
                if want != got {
                    let at = (got.iter().zip(want.iter())).position(|(got, want)| got != want);
                    let at = at.expect("a byte that differs") as u32;
                    let row = SIZE[1] - BAND + at / SIZE[0];
                    stale.push(format!(
                        "copy {copy}: row {row}, column {}: {}",
                        at % SIZE[0],
                        got[at as usize]
                    ));
                }
            }
            println!(
                "{name}: {} of {COPIES} copies into part of a level left a texel stale",
                stale.len()
            );
            assert!(stale.is_empty(), "{name}:\n{}", stale.join("\n"));
        });
    }
}
