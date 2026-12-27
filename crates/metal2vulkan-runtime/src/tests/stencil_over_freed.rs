//! What a stencil target that is only cleared holds where images freed before it lay, on every device
//! of the cfg's kind: a `Stencil8` target that a pass cleared, then a colour one that a white triangle
//! covered, then a `Stencil8` one that a pass cleared to 0, each freed before the next is made. Every
//! texel of the last is 0, at 256 and at 1,024 texels a side.
//!
//! NVIDIA's driver (620.85.02, on an RTX 2080) left 128, 130 and 132 in the last where it lay in the
//! bytes of the other two and the colour one had storage usage. The runtime places a depth or stencil
//! image on no byte that held anything else (`crate::places::Sides`), so there it never lies there.

use crate::tests::command::on_device::{each_device, ran, within};
use crate::tests::draw::on_device::{
    descriptor, examples, floats, pass_of, state, texels_of, Buffers,
};
use crate::texture::TextureObject;
use crate::{
    LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor, StorageMode, StoreAction,
    Texture, TextureDescriptor, TextureType, TextureUsage,
};
use std::collections::BTreeMap;

/// The corners of a triangle over a whole target, in clip space.
const WHOLE: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];

#[test]
fn every_device_clears_a_stencil_where_freed_targets_lay() {
    let library = examples();
    each_device(|name, _, device| {
        let mut buffers = Buffers::new(&device);
        let corners = buffers.of(&device, &floats(&WHOLE));
        let white = buffers.of(&device, &floats(&[1.0; 12]));
        let queue = device.new_command_queue(4).expect("a queue");
        let made = |format, side, storage| {
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
            d.usage = TextureUsage::RENDER_TARGET;
            if format != PixelFormat::Stencil8 {
                d.usage = d.usage | TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            }
            d.storage_mode = storage;
            (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
        };
        let blocks = device.core().places.blocks();
        let mut wrong = Vec::new();
        let colors = [
            PixelFormat::R8Unorm,
            PixelFormat::RG8Unorm,
            PixelFormat::RGBA8Unorm,
        ];
        for (color, side) in colors.into_iter().flat_map(|c| [(c, 256), (c, 1024)]) {
            let d = descriptor(&library, "colored_fragment", color);
            let whitening = state(name, &device, &d);
            let mut places = Vec::new();
            for (format, storage) in [
                (PixelFormat::Stencil8, StorageMode::Private),
                (color, StorageMode::Private),
                (PixelFormat::Stencil8, StorageMode::Shared),
            ] {
                let target = made(format, side, storage);
                places.push(target.placed_memory());
                let colored = format == color;
                let pass = match colored {
                    true => pass_of(&target, LoadAction::Clear),
                    false => cleared_stencil(&target),
                };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: an encoder: {error}"));
                if colored {
                    (e.set_render_pipeline_state(&whitening)).expect("the state");
                    (e.set_vertex_buffer(Some(&corners), 0, 0)).expect("the corners");
                    (e.set_vertex_buffer(Some(&white), 0, 1)).expect("the colours");
                    (e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)).expect("the draw");
                }
                e.end_encoding();
                ran(name, &command_buffer);
                drop((command_buffer, pass));
                if storage == StorageMode::Shared {
                    let mut values = BTreeMap::new();
                    for value in texels_of(&target, 0, 0, (side * side) as usize) {
                        *values.entry(value).or_insert(0) += 1;
                    }
                    println!("stencils: {name}: {side} after {color:?}: {values:?} at {places:?}");
                    if values.keys().ne([&0]) {
                        wrong.push((color, side, values));
                    }
                }
                drop(target);
                within("a target freed", || device.core().places.blocks() <= blocks);
            }
        }
        assert!(wrong.is_empty(), "{name}: {wrong:?}");
    });
}

/// The descriptor of a pass that clears `target`, a stencil target, to 0 and keeps it.
fn cleared_stencil(target: &Texture) -> RenderPassDescriptor {
    let mut pass = RenderPassDescriptor::default();
    pass.stencil_attachment.texture = Some(target.clone());
    pass.stencil_attachment.load_action = LoadAction::Clear;
    pass.stencil_attachment.store_action = StoreAction::Store;
    pass
}
