//! Every level of a depth texture read right behind the command that wrote it, on every device of
//! the cfg's kind: `Depth32Float` and `Depth16Unorm` of four sizes with every level they have. One
//! level at a time, so that no barrier names another, is
//!
//! - cleared by a pass, which draws nothing;
//! - copied from a buffer;
//! - given its texels by `replaceRegion`;
//!
//! and a blit of the same command buffer, or of the first one after the call, copies it out; then
//! once more with other depths, so that a cache may hold the level's bytes of before.
//!
//! On a Radeon 780M (RADV, Mesa 26.3.2) the first level of the mip tail of a `Depth32Float` texture
//! (level 0 of 16 x 16 texels and of 64 x 64, level 2 of 256 x 256, level 4 of 1024 x 1024) kept
//! what it held before the pass or the copy, until the barrier behind each named the level after it
//! too (`crate::unordered`).

use crate::tests::command::on_device::{each_device, ran};
use crate::tests::draw::on_device::Buffers;
use crate::{
    BufferLayout, CommandBuffer, Device, HostBytes, LoadAction, PixelFormat, Region,
    RenderPassDescriptor, StorageMode, StoreAction, Texture, TextureDescriptor, TexturePlace,
    TextureType, TextureUsage,
};

/// What writes a level.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Writer {
    Pass,
    Copy,
    Replace,
}

fn depth(device: &Device, format: PixelFormat, side: u32) -> Texture {
    let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Shared;
    d.mipmap_level_count = side.ilog2() + 1;
    device.new_texture_for_views(&d).expect("a texture")
}

/// A texel of `format` at `depth`.
fn texel(format: PixelFormat, depth: f32) -> Vec<u8> {
    match format {
        PixelFormat::Depth16Unorm => ((depth * 65535.0).round() as u16).to_le_bytes().to_vec(),
        _ => depth.to_le_bytes().to_vec(),
    }
}

/// Records a pass that clears `level` of `texture` to `to` and draws nothing.
fn cleared(command_buffer: &CommandBuffer, texture: &Texture, level: u32, to: f64) {
    let mut p = RenderPassDescriptor::default();
    let z = &mut p.depth_attachment;
    z.texture = Some(texture.clone());
    z.level = level;
    z.load_action = LoadAction::Clear;
    z.clear_depth = to;
    z.store_action = StoreAction::Store;
    (command_buffer.render_command_encoder(&p))
        .expect("a render encoder")
        .end_encoding();
}

#[test]
fn every_device_reads_each_level_of_a_depth_behind_its_write() {
    each_device(|name, _, device| {
        let queue = device.new_command_queue(4).expect("a queue");
        let mut wrong = Vec::new();
        for format in [PixelFormat::Depth32Float, PixelFormat::Depth16Unorm] {
            let bytes = texel(format, 0.0).len() as u32;
            for (side, writer) in [16, 64, 256, 1024]
                .into_iter()
                .flat_map(|side| [Writer::Pass, Writer::Copy, Writer::Replace].map(|w| (side, w)))
            {
                let texture = depth(&device, format, side);
                let whole = (side * side * bytes) as usize;
                let mut buffers = Buffers::sized(&device, 48 << 20);
                let turns = || (0..=side.ilog2()).flat_map(|level| [(level, 0), (level, 1)]);
                // A whole code of 16 bits, of 65535.
                let of =
                    |level: u32, turn: u32| ((level + 1) * 3000 + turn * 1000) as f32 / 65535.0;
                let texels = |level: u32, turn: u32| {
                    let many = (side >> level) * (side >> level);
                    texel(format, of(level, turn)).repeat(many as usize)
                };
                let out = buffers.of(&device, &vec![0xee; whole * 4]);
                let mut at = 0;
                for (level, turn) in turns() {
                    let given = buffers.of(&device, &texels(level, turn));
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let wide = side >> level;
                    let (row, size) = (u64::from(wide * bytes), [wide, wide, 1]);
                    let place = TexturePlace {
                        level,
                        ..TexturePlace::default()
                    };
                    let layout = |offset| BufferLayout {
                        offset,
                        bytes_per_row: row,
                        ..BufferLayout::default()
                    };
                    match writer {
                        Writer::Pass => {
                            cleared(&command_buffer, &texture, level, f64::from(of(level, turn)))
                        }
                        Writer::Copy => {}
                        // SAFETY: the texels are alive and only read during the call.
                        Writer::Replace => texture
                            .replace_region(
                                Region {
                                    origin: [0; 3],
                                    size,
                                },
                                level,
                                0,
                                HostBytes::from(texels(level, turn).as_slice()),
                                row,
                                0,
                            )
                            .expect("a replace"),
                    }
                    let mut e = command_buffer.blit_command_encoder().expect("an encoder");
                    if writer == Writer::Copy {
                        (e.copy_from_buffer(&given, layout(0), size, &texture, place))
                            .expect("a copy in");
                    }
                    (e.copy_from_texture_to_buffer(&texture, place, size, &out, layout(at)))
                        .expect("a copy out");
                    e.end_encoding();
                    // A copy's offset is a multiple of 4 on every device.
                    at += (row * u64::from(wide)).next_multiple_of(4);
                    ran(name, &command_buffer);
                }
                let held = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, as long, and no pending command reaches it.
                let held = unsafe { std::slice::from_raw_parts(held.as_ptr(), whole * 4) };
                let mut at = 0;
                for (level, turn) in turns() {
                    let want = texels(level, turn);
                    if held[at..at + want.len()] != want {
                        let what = format!("{format:?} {side} level {level} after a {writer:?}");
                        wrong.push(format!("{what}, turn {turn}"));
                    }
                    at += want.len().next_multiple_of(4);
                }
            }
        }
        assert!(wrong.is_empty(), "{name}: not what was written: {wrong:?}");
    });
}
