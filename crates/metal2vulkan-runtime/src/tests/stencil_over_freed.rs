//! What a stencil target that is only cleared holds where images freed before it lay, on every device
//! of the cfg's kind: a `Stencil8` target that a pass cleared, then a colour one that a white triangle
//! covered, then a `Stencil8` one that a pass cleared to 0, each freed before the next is made. Every
//! texel of the last is 0, at 256 and at 1,024 texels a side. So it is with a heap's targets placed at
//! one offset, the colour one let go of before the last is placed and still alive: there each stencil
//! one, multisample or not, is an image of its own (`Device::new_heap_texture`), which moves nothing
//! from undefined, takes a place that goes back with it, and is refused off its heap as any other.
//!
//! NVIDIA's driver (620.85.02, on an RTX 2080) left 128, 130 and 132 in the last where it lay in the
//! bytes of the other two and the colour one had storage usage. The runtime places a depth or stencil
//! image on no byte that held anything else (`crate::places::Sides`), so there it never lies there.

use crate::tests::command::on_device::{each_device, ran, within};
use crate::tests::draw::on_device::{
    descriptor, examples, floats, pass_of, state, texels_of, Buffers,
};
use crate::tests::import::on_device::HostImport;
use crate::texture::TextureObject;
use crate::{
    Buffer, CommandQueue, Error, HeapRange, LoadAction, MemoryClass, PixelFormat, PrimitiveType,
    Refusal, RenderPassDescriptor, RenderPipelineState, StorageMode, StoreAction, Texture,
    TextureDescriptor, TextureType, TextureUsage,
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
            let mut d = target_of(format, side);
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
                let drawn = (format == color).then_some([&corners, &white]);
                passed(name, &queue, &target, drawn.map(|b| (&whitening, b)));
                if storage == StorageMode::Shared {
                    let values = values_of(&target, side);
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

#[test]
fn every_device_clears_a_stencil_where_a_heap_s_targets_lay() {
    const SIDE: u32 = 256;
    let library = examples();
    each_device(|name, _, device| {
        let mut buffers = Buffers::new(&device);
        let corners = buffers.of(&device, &floats(&WHOLE));
        let white = buffers.of(&device, &floats(&[1.0; 12]));
        let queue = device.new_command_queue(4).expect("a queue");
        let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let heap = HeapRange {
            block: block.id,
            offset: 0,
            len: block.len,
        };
        let placed = |d: &TextureDescriptor, heap| {
            let made = device.new_heap_texture_for_views(d, heap, 0);
            made.map_err(|error| format!("{name}: {:?} in a heap: {error}", d.pixel_format))
        };
        let moves = || device.counters().metrics().heap_moves;
        let (blocks, before) = (device.core().places.blocks(), moves());
        // The host reads it.
        let mut stencil = target_of(PixelFormat::Stencil8, SIDE);
        stencil.storage_mode = StorageMode::Shared;
        let (mut wrong, mut own) = (Vec::new(), true);
        for color in [PixelFormat::R8Unorm, PixelFormat::RGBA8Unorm] {
            let whitening = state(
                name,
                &device,
                &descriptor(&library, "colored_fragment", color),
            );
            for let_go in [true, false] {
                let mut first = Some(placed(&stencil, heap).unwrap_or_else(|why| panic!("{why}")));
                passed(name, &queue, first.as_ref().expect("the first"), None);
                if let_go {
                    first = None;
                }
                let mut over =
                    Some(placed(&target_of(color, SIDE), heap).expect("a colour target"));
                let drawn = Some((&whitening, [&corners, &white]));
                passed(name, &queue, over.as_ref().expect("the colour"), drawn);
                if let_go {
                    over = None;
                }
                let last = first.unwrap_or_else(|| placed(&stencil, heap).expect("the last"));
                own &= last.placed_memory().is_some();
                passed(name, &queue, &last, None);
                let values = values_of(&last, SIDE);
                println!("stencils: {name}: in a heap, {color:?}, let go {let_go}: {values:?}");
                if values.keys().ne([&0]) {
                    wrong.push((color, let_go, values));
                }
                drop((over, last));
            }
        }
        assert!(wrong.is_empty(), "{name}: {wrong:?}");
        assert!(own, "{name}: a place of its own each");
        assert_eq!(moves() - before, 0, "{name}: no alias, so no move");

        // A multisample one too, whose place goes back while the heap is held.
        let mut samples = stencil;
        samples.texture_type = TextureType::Type2DMultisample;
        samples.sample_count = 4;
        let sampled = placed(&samples, heap).unwrap_or_else(|why| panic!("{why}"));
        assert!(
            sampled.placed_memory().is_some(),
            "{name}: a place of its own"
        );
        drop(sampled);
        within("the places back", || {
            device.core().places.blocks() <= blocks
        });

        // Its place in the heap is checked as an image in the heap's memory is.
        let fit = device
            .heap_texture_size_and_align(&stencil)
            .expect("a size");
        let past = (heap.len - fit.size + 1).next_multiple_of(fit.align);
        match device.new_heap_texture_for_views(&stencil, heap, past) {
            Err(Error::Refused(Refusal::HeapTexturePlace { .. })) => {}
            Err(error) => panic!("{name}: past the heap: {error}"),
            Ok(_) => panic!("{name}: past the heap: made"),
        }

        // In a heap of a block no image is made in on every device, an import's.
        let Some(import) = HostImport::sized(name, &device, 1 << 20) else {
            return;
        };
        let imported = HeapRange {
            block: import.block.id,
            offset: 0,
            len: import.len,
        };
        let own = placed(&stencil, imported).unwrap_or_else(|why| panic!("{why}"));
        assert!(own.placed_memory().is_some(), "{name}: a place of its own");
        drop(own);
        import.end(&device);
    });
}

/// A render target of `format`, `side` texels a side; a colour one shaders read and write too.
fn target_of(format: PixelFormat, side: u32) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
    d.usage = TextureUsage::RENDER_TARGET;
    if format != PixelFormat::Stencil8 {
        d.usage = d.usage | TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
    }
    d.storage_mode = StorageMode::Private;
    d
}

/// Runs a pass that clears `target`: a colour one, which the state then covers with a triangle of
/// the corners and colours, where `drawn` names them, else a stencil one, to 0.
fn passed(
    name: &str,
    queue: &CommandQueue,
    target: &Texture,
    drawn: Option<(&RenderPipelineState, [&Buffer; 2])>,
) {
    let pass = match drawn {
        Some(_) => pass_of(target, LoadAction::Clear),
        None => cleared_stencil(target),
    };
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut e = (command_buffer.render_command_encoder(&pass))
        .unwrap_or_else(|error| panic!("{name}: an encoder: {error}"));
    if let Some((state, [corners, colors])) = drawn {
        (e.set_render_pipeline_state(state)).expect("the state");
        (e.set_vertex_buffer(Some(corners), 0, 0)).expect("the corners");
        (e.set_vertex_buffer(Some(colors), 0, 1)).expect("the colours");
        (e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)).expect("the draw");
    }
    e.end_encoding();
    ran(name, &command_buffer);
}

/// How many texels of `target`, a stencil target of `side` texels a side, hold each value.
fn values_of(target: &Texture, side: u32) -> BTreeMap<u8, u32> {
    let mut values = BTreeMap::new();
    for value in texels_of(target, 0, 0, (side * side) as usize) {
        *values.entry(value).or_insert(0) += 1;
    }
    values
}

/// The descriptor of a pass that clears `target`, a stencil target, to 0 and keeps it.
fn cleared_stencil(target: &Texture) -> RenderPassDescriptor {
    let mut pass = RenderPassDescriptor::default();
    pass.stencil_attachment.texture = Some(target.clone());
    pass.stencil_attachment.load_action = LoadAction::Clear;
    pass.stencil_attachment.store_action = StoreAction::Store;
    pass
}
