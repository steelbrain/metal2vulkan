//! Multisample resolves in the pass.
//!
//! - Under a device cfg, on every device of the cfg's kind: a 4-sample `RGBA8Unorm` attachment
//!   resolves into level 1 and slice 1 of a 2D array, each pixel the average of its samples (a
//!   pixel half covered within one code of the half's, the device's rounding, which the pass's
//!   static note `DeviceRoundedResolve` names), and every other level and slice of the resolve
//!   texture reads zero; a pass that resolves no color attachment carries no note. A resolving
//!   action with no resolve texture is refused, and so is an integer format's resolve; a resolve
//!   into another format or out of one sample is a gap; an `Unknown` store with a resolve
//!   texture resolves, and its encoder may then set only an action that resolves (`LateStore`). A
//!   4-sample `Depth32Float` attachment resolves by `Sample0` on every device, and by `Min` and
//!   `Max` where the device's depth resolve modes have them (else `ResolveFilter`): a pixel half
//!   covered keeps sample 0's depth, the least or the greatest. A stencil resolve by
//!   `DepthResolvedSample` keeps sample 0's stencil beside a depth that resolves by `Sample0`, and
//!   is refused by its name beside one that resolves by another filter or does not. A pass that
//!   resolves nothing walks no resolve as
//!   its encoder begins and ends, nor at a draw past a read declaration of a texture made for no
//!   shader reads, which moves from home first (not under unified image layouts, where it is at
//!   home already and the draw asks nothing); one that resolves walks its resolves.
//! - Under a device cfg, on every device of the cfg's kind and through render pass objects where it
//!   renders otherwise: a pass that attaches the depth alone, or the stencil alone, of a 4-sample
//!   `Depth32Float_Stencil8` and resolves it into a texture of the format writes that aspect, and
//!   the texture's other aspect keeps what an earlier pass resolved into it, in a texture of
//!   `RenderTarget` usage and in one of `ShaderRead` usage alone, where each pass makes one copy of
//!   the aspects it resolved. A render pass object
//!   loads that aspect and stores nothing, and is `ResolveFilter` where the device's
//!   `independentResolveNone` is false.
//! - Under a device cfg, on every device of the cfg's kind, as Metal resolves into a texture of
//!   any usage (probe `resolve_texture_usage.m`): a 4-sample `BGRA8Unorm_sRGB` attachment
//!   cleared to (0.25, 0.5, 0.75, 1) resolves into a one-sample Shared texture of `ShaderRead`
//!   usage, and of `ShaderRead | ShaderWrite`, whose image took the attachment usage, and reads
//!   the clear colour within one code; so does a 900 x 900 pass of every load `Load`, its colour
//!   beside a 4-sample `Depth32Float_Stencil8`, of what an earlier pass cleared. So does a 600 x
//!   600 such pass into a `ShaderRead` texture over a Managed and over a Shared buffer (and over a
//!   Shared one that ends at the texture's last texel, past which nothing is written), at tight
//!   rows, at its row rounded up to the device's linear alignment and at 2,560 bytes. At the
//!   rounded row, check the buffer's memory type against the linear image's requirements.
//!   In place, its linear image took the attachment usage where
//!   the device's linear tiling renders the format, and the pass copies nothing; where it took
//!   none, the pass resolves into the texture's resolve image and copies its texels into the
//!   buffer, one copy of 1,440,000 bytes counted. The buffer reads the clear within one code and
//!   keeps the bytes past each row's texels; a pass after it in the same command buffer reads the
//!   clear through the texture; a second resolve into it makes no image and no allocation; a pass
//!   of a smaller area copies its render area alone, the texels past it untouched; in place, a view
//!   of the texture of its format resolves as the texture does.
//! - Under a device cfg, on every device of the cfg's kind, a depth resolve into a `Depth32Float`
//!   texture of `ShaderRead` usage, whose image takes no attachment usage: the pass resolves into a
//!   resolve image, one counted copy each, and a second pass makes no image. A pass of two layers
//!   resolves into slices 1 and 2 of level 1 of an array of four, through an image of its own, and
//!   every other slice reads what it held. Both images go with the texture.
//! - Under a device cfg, on every device of the cfg's kind, opened as a driver of the row
//!   `DriverBug::DrawlessResolve`: the 900 x 900 pass and the 600 x 600 ones resolve by
//!   `vkCmdResolveImage` and begin no rendering, with the same bytes, copies, images and
//!   allocations, where a device without the row begins one for each; so does part of a level into
//!   a slice, the samples kept; and a pass an image resolve cannot do begins its rendering.
//! - Under a device cfg, on every device of the cfg's kind, whether it has
//!   `shaderStorageImageMultisample` or not: a 4-sample `RGBA8Unorm` texture made for shader
//!   reads, shader writes and rendering, as Metal makes one, has no storage usage in its image and
//!   no storage view (Metal's shaders only read a multisampled texture), lacks no storage element,
//!   and draws and resolves as the target above.
//! - Under a device cfg, on every device of the cfg's kind, as Metal with its validation layer off
//!   resolves (probe `resolve_depth_planes.m`): a 4-sample colour, depth and stencil each resolve
//!   into a one-sample 2D texture at `resolveDepthPlane` 3 as at 0, the same resolves and texels.
//! - Under a device cfg, on every device of the cfg's kind, with the attachment feedback loop and
//!   without: two 4-sample colours of one pass resolve into planes 1 and 3 of a 3D texture's level
//!   0, and another into plane 1 of its level 1; every other plane keeps its texels, and a plane
//!   past the depth is refused. The resolve command makes them behind the rendering, but where the row
//!   `DriverBug::PlaneResolve` stands, whose driver's command writes plane 0 alone, and there, as on
//!   a CPU device opened with it, the rendering does. So do they into planes of a 3D texture through
//!   a view of another format, and into those of one only read, beside the planes and copied into
//!   them.
//! - With transient memory available and the attachment feedback loop hidden, only an uninterrupted
//!   `MultisampleResolve` of a transient colour discards the source. Check both store operations
//!   and the resolved pixels, including after a late change of the store action.

use crate::error::{Error, Refusal};
use crate::pass::resolving;
use crate::StoreAction;

/// Which store actions resolve, and which need a resolve texture.
#[test]
fn a_resolving_action_needs_a_resolve_texture_and_unknown_resolves_where_one_is_named() {
    for store in [
        StoreAction::MultisampleResolve,
        StoreAction::StoreAndMultisampleResolve,
    ] {
        assert!(
            matches!(
                resolving(store, false),
                Err(Error::Refused(Refusal::ResolveTexture))
            ),
            "{store:?} without a resolve texture"
        );
        assert!(
            matches!(resolving(store, true), Ok(true)),
            "{store:?} with one"
        );
    }
    assert!(matches!(resolving(StoreAction::Unknown, true), Ok(true)));
    assert!(matches!(resolving(StoreAction::Unknown, false), Ok(false)));
    for store in [
        StoreAction::Store,
        StoreAction::DontCare,
        StoreAction::CustomSampleDepthStore,
    ] {
        for named in [false, true] {
            assert!(
                matches!(resolving(store, named), Ok(false)),
                "{store:?}, named {named}"
            );
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::floor::DriverBug;
    use crate::tests::command::on_device::{
        each_device, each_device_and_without, each_device_in_both_forms,
        each_device_in_both_forms_with, each_device_with, Without,
    };
    use crate::tests::command::on_device::{ran, within};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, state, target, Buffers, SIDE,
    };
    use crate::tests::layouts::{global_barriers, Recording};
    use crate::texture::TextureObject;
    use crate::{
        BlitOption, Buffer, BufferLayout, ClearColor, CullMode, DepthStencilDescriptor, Device,
        Error, Gap, HostBytes, IndexClass, Instance, LoadAction, MemoryClass,
        MultisampleDepthResolveFilter, MultisampleStencilResolveFilter, PixelFormat, PrecisionNote,
        PrimitiveType, Refusal, Region, RenderPassKind, Resource, ResourceUsage, StencilOperation,
        StorageMode, StoreAction, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage, VisibilityResultMode,
    };
    use ash::vk;

    const WHITE: [f32; 4] = [1.0; 4];

    /// A `Type2DMultisample` texture of 4 samples, `SIDE` a side.
    fn four(name: &str, device: &Device, format: PixelFormat) -> Result<Texture, Error> {
        four_of(name, device, format, SIDE)
    }

    /// A `Type2DMultisample` render target of 4 samples, `side` a side.
    fn four_of(
        name: &str,
        device: &Device,
        format: PixelFormat,
        side: u32,
    ) -> Result<Texture, Error> {
        let mut td = TextureDescriptor::new(TextureType::Type2DMultisample, format, side, side);
        td.sample_count = 4;
        td.usage = TextureUsage::RENDER_TARGET;
        td.storage_mode = StorageMode::Private;
        let made = device.new_texture_for_views(&td);
        if let Err(error) = &made {
            println!("{name}: no 4-sample {format:?}: {error}");
        }
        made
    }

    /// The bytes of `level` and `slice` of `texture`, `side` texels a side, `unit` bytes each.
    fn read_at(texture: &Texture, side: u32, unit: usize, level: u32, slice: u32) -> Vec<u8> {
        let row = side as usize * unit;
        let mut bytes = vec![0xee; row * side as usize];
        let len = bytes.len() as u64;
        let region = Region {
            origin: [0; 3],
            size: [side, side, 1],
        };
        (texture.get_bytes(&mut bytes, row as u64, len, region, level, slice)).expect("get_bytes");
        bytes
    }

    /// A white triangle over the lower-left half of the pass's 4-sample target: pixel `(x, y)`
    /// is wholly covered where `x < y`, not at all where `x > y`, and on the diagonal in samples
    /// 2 and 3 alone (`every_device_draws_four_samples_where_metal_places_them`).
    fn coverage(x: u32, y: u32) -> std::cmp::Ordering {
        x.cmp(&y)
    }

    /// `got`, the `RGBA8Unorm` resolve of the white triangle over black, `SIDE` texels a side:
    /// white where the triangle covers a pixel, black where it does not, and on the diagonal
    /// within one code of half white, opaque.
    fn resolved(name: &str, got: &[u8]) {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let at = ((y * SIDE + x) * 4) as usize;
                let texel = &got[at..at + 4];
                match coverage(x, y) {
                    std::cmp::Ordering::Less => {
                        assert_eq!(texel, [255; 4], "{name}: ({x}, {y}) covered")
                    }
                    std::cmp::Ordering::Greater => {
                        assert_eq!(texel, [0, 0, 0, 255], "{name}: ({x}, {y}) uncovered")
                    }
                    std::cmp::Ordering::Equal => {
                        for channel in &texel[..3] {
                            assert!(
                                (127..=128).contains(channel),
                                "{name}: ({x}, {y}) half covered: {texel:?}"
                            );
                        }
                        assert_eq!(texel[3], 255, "{name}: ({x}, {y})'s alpha");
                    }
                }
            }
        }
    }

    /// Records the white triangle through `state` in a pass of `d`, and runs it.
    fn drawn(
        name: &str,
        device: &Device,
        d: &crate::RenderPassDescriptor,
        state: &crate::RenderPipelineState,
        depth: Option<&crate::DepthStencilState>,
    ) {
        let mut buffers = Buffers::new(device);
        let positions = buffers.of(device, &floats(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0]));
        let colors = buffers.of(device, &floats(&WHITE.repeat(3)));
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        draw(encoder.set_render_pipeline_state(state));
        if let Some(depth) = depth {
            draw(encoder.set_depth_stencil_state(Some(depth)));
        }
        encoder.set_cull_mode(CullMode::None);
        draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    /// The pass's encoder's error, where making it fails.
    fn refused(device: &Device, d: &crate::RenderPassDescriptor) -> Option<Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        command_buffer.render_command_encoder(d).err()
    }

    fn gap(kind: RenderPassKind) -> Error {
        Error::Unsupported(Gap::RenderPass { kind })
    }

    /// The walks of passes' resolves on this thread so far.
    fn walks() -> u64 {
        crate::pass::RESOLVE_WALKS.with(std::cell::Cell::get)
    }

    /// The module's walks: none for a pass that resolves nothing, as its encoder begins and ends
    /// and at its draws.
    #[test]
    fn every_device_walks_no_resolve_for_a_pass_that_resolves_nothing() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encode = |d: &crate::RenderPassDescriptor| {
                let before = walks();
                let encoder = (command_buffer.render_command_encoder(d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                walks() - before
            };
            let single = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            assert_eq!(
                encode(&pass(&single, None)),
                0,
                "{name}: a pass that resolves nothing"
            );
            let samples = four(name, &device, PixelFormat::RGBA8Unorm)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let mut p = pass(&samples, None);
            assert_eq!(
                encode(&p),
                0,
                "{name}: a 4-sample pass that resolves nothing"
            );
            p.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            p.color_attachments[0].resolve_texture = Some(single.clone());
            assert!(
                encode(&p) > 0,
                "{name}: a pass that resolves walks its resolve"
            );

            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let zeros = buffers.of(&device, &[0; 48]);
            let index = 4096;
            (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            let mut unread =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            unread.usage = TextureUsage::RENDER_TARGET;
            let unread = (device.new_texture(&unread, Some(index)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let before = walks();
            let mut encoder = (command_buffer.render_command_encoder(&pass(&single, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_vertex_buffer(Some(&zeros), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&zeros), 0, 1));
            ok(encoder.use_resource(Resource::Texture(&unread), ResourceUsage::READ));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            assert_eq!(
                walks() - before,
                0,
                "{name}: a draw past a declaration of a texture made for no shader reads"
            );
            ran(name, &command_buffer);
        });
    }

    /// The module's color resolve and its refusals.
    #[test]
    fn every_device_resolves_four_samples_into_a_level_and_slice() {
        let library = examples();
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        each_device(|name, _, device| {
            let four_state = state(name, &device, &d);
            let samples = four(name, &device, PixelFormat::RGBA8Unorm)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let mut rd = TextureDescriptor::new(
                TextureType::Type2DArray,
                PixelFormat::RGBA8Unorm,
                2 * SIDE,
                2 * SIDE,
            );
            rd.mipmap_level_count = 2;
            rd.array_length = 2;
            rd.usage = TextureUsage::RENDER_TARGET;
            rd.storage_mode = StorageMode::Shared;
            let into = (device.new_texture_for_views(&rd))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut p = pass(&samples, None);
            // The pass clears its `RGBA8Unorm` samples: the clear's note alone.
            let clear = PrecisionNote::DeviceColorConversion;
            assert_eq!(
                p.precision_notes().into_iter().collect::<Vec<_>>(),
                [clear],
                "{name}: a pass that resolves nothing"
            );
            let c = &mut p.color_attachments[0];
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(into.clone());
            c.resolve_level = 1;
            c.resolve_slice = 1;
            assert_eq!(
                p.precision_notes().into_iter().collect::<Vec<_>>(),
                [clear, PrecisionNote::DeviceRoundedResolve],
                "{name}: the resolve's note beside the clear's"
            );
            let before = device.counters().metrics().resolves;
            drawn(name, &device, &p, &four_state, None);
            let resolves = device.counters().metrics().resolves - before;
            assert_eq!(resolves, 1, "{name}: the pass's one resolve");
            resolved(name, &read_at(&into, SIDE, 4, 1, 1));
            assert!(
                read_at(&into, SIDE, 4, 1, 0).iter().all(|&b| b == 0),
                "{name}: level 1 of slice 0 untouched"
            );
            for slice in 0..2 {
                assert!(
                    read_at(&into, 2 * SIDE, 4, 0, slice)
                        .iter()
                        .all(|&b| b == 0),
                    "{name}: level 0 of slice {slice} untouched"
                );
            }

            // An action that resolves, with no resolve texture.
            let mut none = pass(&samples, None);
            none.color_attachments[0].store_action = StoreAction::StoreAndMultisampleResolve;
            assert!(
                matches!(
                    refused(&device, &none),
                    Some(Error::Refused(Refusal::ResolveTexture))
                ),
                "{name}: no resolve texture"
            );
            // Into another pixel format.
            let other = target(
                &device,
                PixelFormat::BGRA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut p = pass(&samples, None);
            p.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            p.color_attachments[0].resolve_texture = Some(other.clone());
            assert_eq!(
                refused(&device, &p).map(|e| e.to_string()),
                Some(gap(RenderPassKind::Resolve).to_string()),
                "{name}: another format"
            );
            // Out of one sample.
            let single = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let flat = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut p = pass(&single, None);
            p.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            p.color_attachments[0].resolve_texture = Some(flat.clone());
            assert_eq!(
                refused(&device, &p).map(|e| e.to_string()),
                Some(gap(RenderPassKind::Resolve).to_string()),
                "{name}: one sample"
            );
            // The runtime's own draw resolves BGR10_XR_sRGB, whose codes no device decodes: into
            // the place a pass names and no other, the clear's codes back.
            let srgb = PixelFormat::BGR10XRSRGB;
            if four(name, &device, PixelFormat::BGR10XR).is_ok() {
                let xr = four(name, &device, srgb).expect("same 4-sample UNORM image");
                let mut rd = TextureDescriptor::new(TextureType::Type2DArray, srgb, SIDE, SIDE);
                rd.array_length = 2;
                rd.usage = TextureUsage::RENDER_TARGET;
                rd.storage_mode = StorageMode::Shared;
                let into = (device.new_texture_for_views(&rd))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut p = pass(&xr, None);
                let c = &mut p.color_attachments[0];
                c.clear_color = ClearColor {
                    red: 0.25,
                    green: 0.5,
                    blue: 1.0,
                    alpha: 1.0,
                };
                c.resolve_texture = Some(into.clone());
                c.resolve_slice = 1;
                for action in [
                    StoreAction::MultisampleResolve,
                    StoreAction::StoreAndMultisampleResolve,
                ] {
                    p.color_attachments[0].store_action = action;
                    let before = device.counters().metrics().resolves;
                    let queue = device.new_command_queue(1).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    (command_buffer.render_command_encoder(&p))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                        .end_encoding();
                    ran(name, &command_buffer);
                    let resolves = device.counters().metrics().resolves - before;
                    assert_eq!(resolves, 1, "{name}: {action:?}");
                }
                // `384 + 510 e` of each channel's encoded value `e`, blue in the low bits.
                let word = 894 | 759 << 10 | 658 << 20;
                for (slice, expected) in [(0, 0), (1, word)] {
                    for texel in read_at(&into, SIDE, 4, 0, slice).chunks(4) {
                        let got = u32::from_le_bytes(texel.try_into().expect("four bytes"));
                        let got = got & 0x3fff_ffff;
                        assert_eq!(got, expected, "{name}: slice {slice}");
                    }
                }
                println!("{name}: 4 samples of sRGB codes resolved by a draw");
            }
            // An integer format's resolve, where the device makes a 4-sample one.
            if let Ok(ints) = four(name, &device, PixelFormat::RGBA8Uint) {
                let into = target(&device, PixelFormat::RGBA8Uint, TextureUsage::RENDER_TARGET);
                let mut p = pass(&ints, None);
                p.color_attachments[0].store_action = StoreAction::MultisampleResolve;
                p.color_attachments[0].resolve_texture = Some(into.clone());
                assert!(
                    matches!(
                        refused(&device, &p),
                        Some(Error::Refused(Refusal::ResolveFormat {
                            pixel_format: PixelFormat::RGBA8Uint
                        }))
                    ),
                    "{name}: an integer resolve"
                );
            }

            // `Unknown` with a resolve texture resolves; a later action must resolve too.
            let late = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut p = pass(&samples, None);
            p.color_attachments[0].store_action = StoreAction::Unknown;
            p.color_attachments[0].resolve_texture = Some(late.clone());
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                (encoder.set_color_store_action(StoreAction::Store, 0)).map_err(|e| e.to_string()),
                Err(gap(RenderPassKind::LateStore).to_string()),
                "{name}: a late store that does not resolve"
            );
            (encoder.set_color_store_action(StoreAction::MultisampleResolve, 0))
                .unwrap_or_else(|error| panic!("{name}: a late resolve: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let cleared = read_at(&late, SIDE, 4, 0, 0);
            assert!(
                cleared.chunks(4).all(|t| t == [0, 0, 0, 255]),
                "{name}: the late resolve's cleared black"
            );
            drop((samples, into, other, single, flat, late));
            println!("{name}: four samples resolved into level 1 of slice 1");
        });
    }

    /// The module's multisampled texture made for shader writes.
    #[test]
    fn every_device_makes_a_written_multisample_target_with_no_storage_usage() {
        let library = examples();
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        each_device(|name, _, device| {
            let four_state = state(name, &device, &d);
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::RGBA8Unorm,
                SIDE,
                SIDE,
            );
            td.sample_count = 4;
            td.usage = TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE
                | TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Private;
            let samples = (device.new_texture_for_views(&td))
                .unwrap_or_else(|error| panic!("{name}: Vulkan samples 4 RGBA8 samples: {error}"));
            let usage = samples.object().image_usage();
            assert!(
                !usage.contains(vk::ImageUsageFlags::STORAGE),
                "{name}: the image's usage {:#x}",
                usage.as_raw()
            );
            assert!(
                !samples.object().has_storage_view(),
                "{name}: a storage view"
            );
            assert_eq!(
                samples.unstored(),
                None,
                "{name}: a missing storage element"
            );
            let into = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut p = pass(&samples, None);
            p.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            p.color_attachments[0].resolve_texture = Some(into.clone());
            drawn(name, &device, &p, &four_state, None);
            resolved(name, &read_at(&into, SIDE, 4, 0, 0));
            drop((samples, into));
            println!("{name}: a written 4-sample target, no storage usage, resolved");
        });
    }

    /// The module's depth resolves, and the stencil filter no Vulkan mode is.
    #[test]
    fn every_device_resolves_four_depth_samples_by_its_filters() {
        let library = examples();
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        d.depth_format = Some(PixelFormat::Depth32Float);
        each_device(|name, _, device| {
            let four_state = state(name, &device, &d);
            let mut writes = DepthStencilDescriptor::default();
            writes.depth_write_enabled = true;
            let writes = device.new_depth_stencil_state(&writes);
            let color = four(name, &device, PixelFormat::RGBA8Unorm)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let depth = four(name, &device, PixelFormat::Depth32Float)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let filters = [
                MultisampleDepthResolveFilter::Sample0,
                MultisampleDepthResolveFilter::Min,
                MultisampleDepthResolveFilter::Max,
            ];
            for filter in filters {
                let into = target(
                    &device,
                    PixelFormat::Depth32Float,
                    TextureUsage::RENDER_TARGET,
                );
                let mut p = pass(&color, None);
                let z = &mut p.depth_attachment;
                z.texture = Some(depth.clone());
                z.clear_depth = 1.0;
                z.store_action = StoreAction::MultisampleResolve;
                z.resolve_texture = Some(into.clone());
                z.depth_resolve_filter = filter;
                if filter != MultisampleDepthResolveFilter::Sample0 {
                    if let Some(error) = refused(&device, &p) {
                        assert_eq!(
                            error.to_string(),
                            gap(RenderPassKind::ResolveFilter).to_string(),
                            "{name}: {filter:?}"
                        );
                        println!("{name}: no {filter:?} depth resolve on this device");
                        continue;
                    }
                }
                drawn(name, &device, &p, &four_state, Some(&writes));
                if into.unit().is_none() {
                    println!("{name}: {filter:?}: the depth's bytes are not copied on this device");
                    continue;
                }
                let got = read_at(&into, SIDE, 4, 0, 0);
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        let at = ((y * SIDE + x) * 4) as usize;
                        let depth = f32::from_le_bytes(got[at..at + 4].try_into().unwrap());
                        let want = match (coverage(x, y), filter) {
                            (std::cmp::Ordering::Less, _) => 0.0,
                            (std::cmp::Ordering::Greater, _) => 1.0,
                            // Samples 2 and 3 drawn at depth 0, samples 0 and 1 cleared to 1.
                            (_, MultisampleDepthResolveFilter::Min) => 0.0,
                            (_, _) => 1.0,
                        };
                        assert_eq!(depth, want, "{name}: {filter:?}: ({x}, {y})");
                    }
                }
                println!("{name}: depth resolved by {filter:?}");
            }

            // A stencil resolve by the sample the depth resolve keeps, with no depth.
            if let Ok(stencil) = four(name, &device, PixelFormat::Stencil8) {
                let into = target(&device, PixelFormat::Stencil8, TextureUsage::RENDER_TARGET);
                let mut p = pass(&color, Some(&stencil));
                let s = &mut p.stencil_attachment;
                s.store_action = StoreAction::MultisampleResolve;
                s.resolve_texture = Some(into.clone());
                s.stencil_resolve_filter = MultisampleStencilResolveFilter::DepthResolvedSample;
                assert_eq!(
                    refused(&device, &p).map(|e| e.to_string()),
                    Some(gap(RenderPassKind::DepthResolvedSample).to_string()),
                    "{name}: DepthResolvedSample"
                );
            }
        });
    }

    /// The stencil of the sample the depth resolve keeps is sample 0's where the depth resolves by
    /// `Sample0`, whether a draw over the clear leaves the greater stencil or the lesser in samples
    /// 2 and 3 (conformance recording `resolve-stencil-depth-resolved-sample`). Beside a depth that
    /// resolves by `Min` or `Max`, or does not resolve, the pass is refused.
    #[test]
    fn every_device_resolves_the_stencil_of_the_sample_the_depth_resolve_keeps() {
        const FORMAT: PixelFormat = PixelFormat::Depth32FloatStencil8;
        let library = examples();
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        d.depth_format = Some(FORMAT);
        d.stencil_format = Some(FORMAT);
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let four_state = state(name, &device, &d);
            let samples = |format| {
                four(name, &device, format)
                    .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"))
            };
            let (color, both) = (samples(PixelFormat::RGBA8Unorm), samples(FORMAT));
            let resolving = |depth: Option<MultisampleDepthResolveFilter>, into: &Texture| {
                let mut p = pass(&color, None);
                let z = &mut p.depth_attachment;
                z.texture = Some(both.clone());
                z.clear_depth = 1.0;
                if let Some(filter) = depth {
                    z.store_action = StoreAction::MultisampleResolve;
                    z.resolve_texture = Some(into.clone());
                    z.depth_resolve_filter = filter;
                }
                let s = &mut p.stencil_attachment;
                s.texture = Some(both.clone());
                (s.load_action, s.clear_stencil) = (LoadAction::Clear, 5);
                s.store_action = StoreAction::MultisampleResolve;
                s.resolve_texture = Some(into.clone());
                s.stencil_resolve_filter = MultisampleStencilResolveFilter::DepthResolvedSample;
                p
            };
            for (operation, drawn_as) in [
                (StencilOperation::Zero, 0),
                (StencilOperation::Invert, 0xfa),
            ] {
                let mut writes = DepthStencilDescriptor::default();
                writes.depth_write_enabled = true;
                for face in [
                    &mut writes.front_face_stencil,
                    &mut writes.back_face_stencil,
                ] {
                    face.depth_stencil_pass_operation = operation;
                }
                let writes = device.new_depth_stencil_state(&writes);
                let into = target(&device, FORMAT, TextureUsage::RENDER_TARGET);
                let p = resolving(Some(MultisampleDepthResolveFilter::Sample0), &into);
                drawn(name, &device, &p, &four_state, Some(&writes));
                let (depths, stencils) = both_aspects(name, &device, &into);
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        let at = (y * SIDE + x) as usize;
                        // Samples 2 and 3 alone are drawn on the diagonal.
                        let want = match coverage(x, y) {
                            std::cmp::Ordering::Less => (0.0, drawn_as),
                            _ => (1.0, 5),
                        };
                        let got = (depths[at], stencils[at]);
                        assert_eq!(got, want, "{name}: {operation:?}: ({x}, {y})");
                    }
                }
                println!("{name}: {operation:?}: the stencil of the sample the depth keeps");
            }
            let into = target(&device, FORMAT, TextureUsage::RENDER_TARGET);
            for depth in [
                None,
                Some(MultisampleDepthResolveFilter::Min),
                Some(MultisampleDepthResolveFilter::Max),
            ] {
                assert_eq!(
                    refused(&device, &resolving(depth, &into)).map(|error| error.to_string()),
                    Some(gap(RenderPassKind::DepthResolvedSample).to_string()),
                    "{name}: {depth:?}"
                );
            }
        });
    }

    /// The depths and stencils of `texture`, a `Depth32Float_Stencil8` one `SIDE` a side.
    fn both_aspects(name: &str, device: &Device, texture: &Texture) -> (Vec<f32>, Vec<u8>) {
        let texels = (SIDE * SIDE) as usize;
        let mut buffers = Buffers::new(device);
        let depths = buffers.of(device, &vec![0xee; 4 * texels]);
        let stencils = buffers.of(device, &vec![0xee; texels]);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = (command_buffer.blit_command_encoder())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        for (into, option, unit) in [
            (&depths, BlitOption::DepthFromDepthStencil, 4),
            (&stencils, BlitOption::StencilFromDepthStencil, 1),
        ] {
            let at = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            };
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(SIDE) * unit,
                bytes_per_image: u64::from(SIDE * SIDE) * unit,
            };
            let size = [SIDE, SIDE, 1];
            (blit
                .copy_from_texture_to_buffer_with_options(texture, at, size, into, layout, option))
            .unwrap_or_else(|error| panic!("{name}: {option:?}: {error}"));
        }
        blit.end_encoding();
        ran(name, &command_buffer);
        let bytes = |buffer: &Buffer| {
            let contents = buffer.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, `length` bytes long, and no GPU work uses it.
            unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }
                .to_vec()
        };
        let depths = (bytes(&depths).as_chunks::<4>().0.iter())
            .map(|depth| f32::from_le_bytes(*depth))
            .collect();
        (depths, bytes(&stencils))
    }

    /// In Metal an attachment's resolve texture is written where that attachment's store action
    /// resolves, so a pass that attaches one aspect and resolves it into a texture of both leaves
    /// the other as it was (conformance recording `resolve-one-aspect-of-both`). One pass resolves
    /// both aspects of cleared samples, and a second clears and resolves one. A render pass object
    /// of a device that pairs no such resolves is refused.
    #[test]
    fn every_device_keeps_the_aspect_of_a_resolve_texture_its_pass_does_not_resolve() {
        const FORMAT: PixelFormat = PixelFormat::Depth32FloatStencil8;
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let samples = four(name, &device, FORMAT)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let objects = !device.core().capabilities.feedback_loop;
            // A pass that clears each aspect it attaches and resolves it into `into`.
            let resolving = |[depth, stencil]: [bool; 2], to: (f64, u32), into: &Texture| {
                let mut p = crate::RenderPassDescriptor::default();
                let z = &mut p.depth_attachment;
                z.texture = depth.then(|| samples.clone());
                (z.load_action, z.clear_depth) = (LoadAction::Clear, to.0);
                z.store_action = StoreAction::MultisampleResolve;
                z.resolve_texture = Some(into.clone());
                let s = &mut p.stencil_attachment;
                s.texture = stencil.then(|| samples.clone());
                (s.load_action, s.clear_stencil) = (LoadAction::Clear, to.1);
                s.store_action = StoreAction::MultisampleResolve;
                s.resolve_texture = Some(into.clone());
                p
            };
            for (case, attached, (depth, stencil), ops) in [
                (
                    "the depth alone",
                    [true, false],
                    (0.75, 5),
                    " any/store stencil load/none",
                ),
                (
                    "the stencil alone",
                    [false, true],
                    (0.25, 9),
                    " load/none stencil any/store",
                ),
            ] {
                for usage in [TextureUsage::RENDER_TARGET, TextureUsage::SHADER_READ] {
                    let into = target(&device, FORMAT, usage);
                    let both = resolving([true; 2], (0.25, 5), &into);
                    let copies = || {
                        let m = device.counters().metrics();
                        [m.resolve_copies, m.resolve_copy_bytes]
                    };
                    let before = copies();
                    passes(name, &device, &[&both]);
                    let of_both = copies();
                    let one = resolving(attached, (0.75, 9), &into);
                    let paired = device.core().resolve_modes.independent_none;
                    let error = refused(&device, &one).map(|error| error.to_string());
                    let unpaired = gap(RenderPassKind::ResolveFilter).to_string();
                    let refusal = (objects && !paired).then_some(unpaired);
                    assert_eq!(error, refusal, "{name}: {case}");
                    if refusal.is_some() {
                        println!("{name}: {case}: refused, as the device pairs no such resolves");
                        continue;
                    }
                    crate::render_pass::log_begins();
                    let of_one = copies();
                    passes(name, &device, &[&one]);
                    let begins = device.core().render_passes.begins();
                    // Five bytes a texel of both, then the depth's four or the stencil's one.
                    let texels = u64::from(SIDE * SIDE);
                    let (copy, texel) = match (usage == TextureUsage::SHADER_READ, attached[0]) {
                        (true, true) => (1, 4),
                        (true, false) => (1, 1),
                        (false, _) => (0, 0),
                    };
                    let grown = |from: [u64; 2], to: [u64; 2]| [to[0] - from[0], to[1] - from[1]];
                    assert_eq!(
                        [grown(before, of_both), grown(of_one, copies())],
                        [[copy, 5 * copy * texels], [copy, texel * texels]],
                        "{name}: {case}: {usage:?}"
                    );
                    let (depths, stencils) = both_aspects(name, &device, &into);
                    let differ = (depths.iter().filter(|&&got| got != depth)).count()
                        + (stencils.iter().filter(|&&got| got != stencil)).count();
                    println!("{name}: {case}: {differ} texels differ; begins {begins:?}");
                    assert_eq!(differ, 0, "{name}: {case}: {depths:?} {stencils:?}");
                    assert_eq!(begins.len(), usize::from(objects), "{name}: {case}");
                    assert!(
                        begins.iter().all(|begin| begin.ends_with(ops)),
                        "{name}: {case}: {begins:?} do not end with{ops}"
                    );
                }
            }
        });
    }

    /// The clear colour of probe `resolve_texture_usage.m`.
    const CLEAR: ClearColor = ClearColor {
        red: 0.25,
        green: 0.5,
        blue: 0.75,
        alpha: 1.0,
    };

    /// sRGB's encoding of the linear channel `linear`, as a byte.
    fn srgb(linear: f64) -> u8 {
        let encoded = match linear <= 0.003_130_8 {
            true => 12.92 * linear,
            false => 1.055 * linear.powf(1.0 / 2.4) - 0.055,
        };
        (encoded * 255.0).round() as u8
    }

    /// `got`, `BGRA8Unorm_sRGB` texels, each within one code of [`CLEAR`]'s, the device's
    /// rounding (`PrecisionNote::DeviceRoundedResolve`).
    fn cleared(name: &str, got: &[u8]) {
        let want = [srgb(CLEAR.blue), srgb(CLEAR.green), srgb(CLEAR.red), 255];
        for (at, texel) in got.chunks(4).enumerate() {
            assert!(
                texel.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1),
                "{name}: texel {at}: {texel:?}, not within a code of {want:?}"
            );
        }
    }

    /// A one-sample 2D texture of `format`, `usage` and `mode`, `side` a side.
    fn one(
        name: &str,
        device: &Device,
        format: PixelFormat,
        usage: TextureUsage,
        mode: StorageMode,
        side: u32,
    ) -> Texture {
        let mut td = TextureDescriptor::new(TextureType::Type2D, format, side, side);
        td.usage = usage;
        td.storage_mode = mode;
        (device.new_texture_for_views(&td)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Encodes each pass of `passes` in one command buffer, with no draw, and runs it.
    fn passes(name: &str, device: &Device, passes: &[&crate::RenderPassDescriptor]) {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        for p in passes {
            let encoder = (command_buffer.render_command_encoder(p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
        }
        ran(name, &command_buffer);
    }

    /// The options of a device that takes the driver-bug row `DriverBug::DrawlessResolve`.
    fn drawless_row() -> crate::DeviceOptions {
        crate::DeviceOptions {
            driver_bugs: &[crate::floor::DriverBug::DrawlessResolve],
            ..Default::default()
        }
    }

    /// What the drawless resolve row leaves to the rendering, whole: a pass that clears another
    /// attachment, resolves its depth too, holds a visibility result mode's query or resolves
    /// into a view of another format than its image's begins one, under the validation layer. A
    /// pass that loads two colours and resolves both begins none. Each resolves the colour's
    /// clear, and the query counts no sample. On a driver of the row the passes that begin a
    /// rendering can lose their resolve (docs/runtime/RENDER-ENCODER-GAPS.md), so their texels are
    /// printed there and not checked.
    #[test]
    fn the_drawless_row_leaves_what_an_image_resolve_cannot_do_to_the_rendering() {
        each_device_with(drawless_row, |name, instance, device| {
            const SIZE: u32 = 600;
            let affected = (crate::tests::devices_of_the_cfgs_kind(instance).iter())
                .filter(|(n, _)| n == name)
                .any(|(_, physical)| {
                    let capabilities = physical.check().expect("a device of the floor");
                    (capabilities.driver_bugs).contains(&DriverBug::DrawlessResolve)
                });
            let format = PixelFormat::BGRA8UnormSRGB;
            let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let four = |format| four_of(name, &device, format, SIZE).expect("four samples");
            let plain = |format| one(name, &device, format, usage, StorageMode::Shared, SIZE);
            let (color, other, depth) =
                (four(format), four(format), four(PixelFormat::Depth32Float));
            let unorm = plain(PixelFormat::BGRA8Unorm);
            let index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            let srgb =
                (unorm.new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(index)))
                    .expect("an sRGB view");
            let deep = one(
                name,
                &device,
                PixelFormat::Depth32Float,
                usage,
                StorageMode::Private,
                SIZE,
            );
            let block = device
                .take_block(MemoryClass::Shared, 256)
                .expect("a block");
            let count = device.new_buffer(block.id, 0, 8, None).expect("a buffer");
            let counted = count.contents().expect("host bytes");
            // SAFETY: the buffer's bytes, which no command uses yet.
            unsafe { counted.as_ptr().write_bytes(0xee, 8) };

            let mut first = pass(&color, None);
            first.color_attachments[0].clear_color = CLEAR;
            first.color_attachments[0].store_action = StoreAction::Store;
            first.color_attachments[1] = first.color_attachments[0].clone();
            first.color_attachments[1].texture = Some(other.clone());
            first.depth_attachment.texture = Some(depth.clone());
            first.depth_attachment.store_action = StoreAction::Store;
            let queue = device.new_command_queue(1).expect("a queue");
            // The renderings a pass that loads the colour and resolves it into `into`, changed by
            // `edit`, omits.
            let omits =
                |into: &Texture, query: bool, edit: &dyn Fn(&mut crate::RenderPassDescriptor)| {
                    let mut p = pass(&color, None);
                    let c = &mut p.color_attachments[0];
                    c.load_action = LoadAction::Load;
                    c.store_action = StoreAction::StoreAndMultisampleResolve;
                    c.resolve_texture = Some(into.clone());
                    edit(&mut p);
                    let before = device.counters().metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    for p in [&first, &p] {
                        let mut encoder = (command_buffer.render_command_encoder(p))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        if query && p.visibility_result_buffer.is_some() {
                            (encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0))
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                        }
                        encoder.end_encoding();
                    }
                    ran(name, &command_buffer);
                    let after = device.counters().metrics();
                    after.renderings_not_begun - before.renderings_not_begun
                };
            let check = |case: &str, texture: &Texture| {
                let bytes = read_at(texture, SIZE, 4, 0, 0);
                match affected {
                    true => println!("{name}: {case}: the first texel {:?}", &bytes[..4]),
                    false => cleared(&format!("{name}: {case}"), &bytes),
                }
            };

            let (into, both) = (plain(format), plain(format));
            let direct = omits(&into, false, &|p| {
                p.color_attachments[1] = p.color_attachments[0].clone();
                p.color_attachments[1].texture = Some(other.clone());
                p.color_attachments[1].resolve_texture = Some(both.clone());
            });
            assert_eq!(
                direct, 1,
                "{name}: two loaded colours, both resolved by the row"
            );
            cleared(name, &read_at(&into, SIZE, 4, 0, 0));
            cleared(name, &read_at(&both, SIZE, 4, 0, 0));

            let into = plain(format);
            let clears = omits(&into, false, &|p| {
                p.color_attachments[1].texture = Some(other.clone());
                p.color_attachments[1].load_action = LoadAction::Clear;
                p.color_attachments[1].store_action = StoreAction::Store;
            });
            assert_eq!(clears, 0, "{name}: another attachment clears");
            check("another attachment clears", &into);

            let into = plain(format);
            let resolves_depth = omits(&into, false, &|p| {
                p.depth_attachment.texture = Some(depth.clone());
                p.depth_attachment.load_action = LoadAction::Load;
                p.depth_attachment.store_action = StoreAction::StoreAndMultisampleResolve;
                p.depth_attachment.resolve_texture = Some(deep.clone());
            });
            assert_eq!(resolves_depth, 0, "{name}: the depth resolves too");
            check("the depth resolves too", &into);

            let into = plain(format);
            let queried = omits(&into, true, &|p| {
                p.visibility_result_buffer = Some(count.clone());
            });
            assert_eq!(queried, 0, "{name}: a query is open");
            check("a query is open", &into);
            // SAFETY: the buffer's bytes, which no command uses now.
            let samples = unsafe { counted.as_ptr().cast::<u64>().read_unaligned() };
            assert_eq!(samples, 0, "{name}: samples counted");

            let viewed = omits(&srgb, false, &|_| {});
            assert_eq!(viewed, 0, "{name}: an sRGB view of a UNORM image");
            check("an sRGB view of a UNORM image", &unorm);
            println!(
                "{name}: explicit resolves: two colours {direct}, beside a clear {clears}, a \
                 depth resolve {resolves_depth}, a query {queried}, into another format's view \
                 {viewed}"
            );
        });
    }

    /// Exercise the drawless resolve row on every driver. Resolve part of a level
    /// into the second slice, then the same samples into the first. The first
    /// resolve must preserve both the source and the destination outside the reach.
    #[test]
    fn a_loaded_colour_resolves_only_its_reach_and_keeps_the_samples_for_a_second_resolve() {
        each_device_with(drawless_row, |name, _, device| {
            const HALF: u32 = crate::pass::REACH;
            const SIZE: u32 = 2 * HALF;
            let format = PixelFormat::RGBA8Unorm;
            let source = four_of(name, &device, format, SIZE).expect("four samples");
            let mut d =
                TextureDescriptor::new(TextureType::Type2DArray, format, 2 * SIZE, 2 * SIZE);
            d.mipmap_level_count = 2;
            d.array_length = 2;
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Shared;
            let into = device.new_texture_for_views(&d).expect("a resolve target");
            let mut fill = pass(&into, None);
            let colour = &mut fill.color_attachments[0];
            colour.level = 1;
            colour.slice = 1;
            colour.clear_color = ClearColor::new(1., 0., 1., 1.);
            colour.store_action = StoreAction::Store;
            let mut first = pass(&source, None);
            first.color_attachments[0].clear_color = ClearColor::new(0., 1., 0., 1.);
            first.color_attachments[0].store_action = StoreAction::Store;
            let mut partial = pass(&source, None);
            let colour = &mut partial.color_attachments[0];
            colour.load_action = LoadAction::Load;
            colour.store_action = StoreAction::StoreAndMultisampleResolve;
            colour.resolve_texture = Some(into.clone());
            colour.resolve_level = 1;
            colour.resolve_slice = 1;
            let mut full = partial.clone();
            full.color_attachments[0].resolve_slice = 0;
            full.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            partial.render_target_width = HALF - 1;
            partial.render_target_height = HALF - 1;
            let before = device.counters().metrics();
            passes(name, &device, &[&fill, &first, &partial, &full]);
            let after = device.counters().metrics();
            assert_eq!(after.resolves - before.resolves, 2, "{name}");
            for slice in [1, 0] {
                let pixels = read_at(&into, SIZE, 4, 1, slice);
                for (i, &pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
                    let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                    let want = if slice == 0 || (x < HALF && y < HALF) {
                        [0, 255, 0, 255]
                    } else {
                        [255, 0, 255, 255]
                    };
                    assert_eq!(pixel, want, "{name}: slice {slice}, ({x}, {y})");
                }
                assert!(
                    read_at(&into, 2 * SIZE, 4, 0, slice)
                        .iter()
                        .all(|&v| v == 0),
                    "{name}"
                );
            }
            let omitted = after.renderings_not_begun - before.renderings_not_begun;
            assert_eq!(omitted, 2, "{name}: only the two clears began renderings");
            println!("{name}: level 1, slice 1 {HALF} x {HALF}, slice 0 {SIZE} x {SIZE}, {omitted} explicit resolves");
        });
    }

    /// Probe `resolve_texture_usage.m`'s case, which Metal resolves: a 4-sample
    /// `BGRA8Unorm_sRGB` attachment cleared to (0.25, 0.5, 0.75, 1) resolves into a one-sample
    /// Shared texture of `ShaderRead` usage, and of `ShaderRead | ShaderWrite`, whose image took
    /// the attachment usage. A depth one takes none: the pass resolves into its resolve image,
    /// made once, and copies that.
    #[test]
    fn every_device_resolves_into_a_texture_of_shader_read_usage() {
        each_device(|name, _, device| {
            let samples = four(name, &device, PixelFormat::BGRA8UnormSRGB)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            for usage in [
                TextureUsage::SHADER_READ,
                TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
            ] {
                let into = one(
                    name,
                    &device,
                    PixelFormat::BGRA8UnormSRGB,
                    usage,
                    StorageMode::Shared,
                    SIDE,
                );
                let image = into.object().image_usage();
                assert!(
                    image.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT),
                    "{name}: {usage:?}: the image's usage {:#x}",
                    image.as_raw()
                );
                let mut p = pass(&samples, None);
                let c = &mut p.color_attachments[0];
                c.clear_color = CLEAR;
                c.store_action = StoreAction::MultisampleResolve;
                c.resolve_texture = Some(into.clone());
                let before = device.counters().metrics().resolves;
                passes(name, &device, &[&p]);
                let resolves = device.counters().metrics().resolves - before;
                assert_eq!(resolves, 1, "{name}: {usage:?}: the pass's one resolve");
                cleared(name, &read_at(&into, SIDE, 4, 0, 0));
                println!("{name}: resolved into a texture of {usage:?}");
            }

            // A depth resolve into a texture of no `RenderTarget` usage.
            let color = four(name, &device, PixelFormat::RGBA8Unorm)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let depth = four(name, &device, PixelFormat::Depth32Float)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let into = one(
                name,
                &device,
                PixelFormat::Depth32Float,
                TextureUsage::SHADER_READ,
                StorageMode::Shared,
                SIDE,
            );
            let image = into.object().image_usage();
            assert!(
                !image.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
                "{name}: the depth image's usage {:#x}",
                image.as_raw()
            );
            for clear in [0.25, 0.75] {
                let mut p = pass(&color, None);
                let z = &mut p.depth_attachment;
                z.texture = Some(depth.clone());
                z.clear_depth = f64::from(clear);
                z.store_action = StoreAction::MultisampleResolve;
                z.resolve_texture = Some(into.clone());
                let before = device.counters().metrics();
                passes(name, &device, &[&p]);
                let after = device.counters().metrics();
                let made = [
                    after.resolves - before.resolves,
                    after.resolve_copies - before.resolve_copies,
                    after.resolve_copy_bytes - before.resolve_copy_bytes,
                    device.counters().gauges().resolve_images,
                ];
                assert_eq!(
                    made,
                    [1, 1, u64::from(SIDE * SIDE * 4), 1],
                    "{name}: {clear}"
                );
                if into.unit().is_none() {
                    println!("{name}: the depth's bytes are not copied on this device");
                    continue;
                }
                let got = read_at(&into, SIDE, 4, 0, 0);
                let depths = got
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|d| f32::from_le_bytes(*d));
                assert_eq!(depths.filter(|d| *d != clear).count(), 0, "{name}: {clear}");
            }
            drop(into);
            within("the resolve images freed", || {
                device.counters().gauges().resolve_images == 0
            });

            drop((samples, color, depth));
        });
    }

    /// A layered depth pass resolves into slices of a texture made for shader reads alone, through a
    /// resolve image of the texture's four slices, and passes of one layer through another of one:
    /// each slice reads the last clear resolved into it, 0 where none was. A depth and a stencil
    /// resolved into two slices of one such texture are the gap `Resolve`, as into any two views.
    #[test]
    fn every_device_resolves_depth_into_slices_of_a_shader_read_texture() {
        const LEVEL: u32 = 1;
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let samples = |format, layers| {
                let kind = TextureType::Type2DMultisampleArray;
                let mut td = TextureDescriptor::new(kind, format, SIDE, SIDE);
                (td.sample_count, td.array_length) = (4, layers);
                td.usage = TextureUsage::RENDER_TARGET;
                td.storage_mode = StorageMode::Private;
                (device.new_texture_for_views(&td))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let slices = |format| {
                let kind = TextureType::Type2DArray;
                let mut td = TextureDescriptor::new(kind, format, SIDE * 2, SIDE * 2);
                (td.mipmap_level_count, td.array_length) = (2, 4);
                td.usage = TextureUsage::SHADER_READ;
                td.storage_mode = StorageMode::Shared;
                (device.new_texture_for_views(&td))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let depth = samples(PixelFormat::Depth32Float, 2);
            let into = slices(PixelFormat::Depth32Float);
            let resolving = |layers: u32, slice: u32, clear: f64| {
                let mut p = crate::RenderPassDescriptor {
                    render_target_array_length: layers,
                    ..Default::default()
                };
                let z = &mut p.depth_attachment;
                z.texture = Some(depth.clone());
                (z.load_action, z.clear_depth) = (LoadAction::Clear, clear);
                z.store_action = StoreAction::MultisampleResolve;
                z.resolve_texture = Some(into.clone());
                (z.resolve_level, z.resolve_slice) = (LEVEL, slice);
                p
            };
            let before = device.counters().metrics().resolve_copy_bytes;
            let (two, one, last) = (
                resolving(2, 1, 0.25),
                resolving(1, 2, 0.5),
                resolving(1, 3, 0.75),
            );
            passes(name, &device, &[&two, &one, &last]);
            let bytes = device.counters().metrics().resolve_copy_bytes - before;
            assert_eq!(
                bytes,
                4 * u64::from(SIDE * SIDE * 4),
                "{name}: four layers copied"
            );
            assert_eq!(device.counters().gauges().resolve_images, 2, "{name}");
            for (slice, want) in [(0, 0.0), (1, 0.25), (2, 0.5), (3, 0.75)] {
                if into.unit().is_none() {
                    println!("{name}: the depth's bytes are not copied on this device");
                    break;
                }
                let got = read_at(&into, SIDE, 4, LEVEL, slice);
                let depths = got
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|d| f32::from_le_bytes(*d));
                assert_eq!(
                    depths.filter(|d| *d != want).count(),
                    0,
                    "{name}: slice {slice}"
                );
            }
            assert_eq!(
                refused(&device, &resolving(2, 3, 0.0)).map(|e| e.to_string()),
                Some(
                    Error::Refused(Refusal::AttachmentPlace {
                        level: LEVEL,
                        slice: 4
                    })
                    .to_string()
                ),
                "{name}: past the last slice"
            );
            drop((two, one, last, into));
            within("the resolve images freed", || {
                device.counters().gauges().resolve_images == 0
            });

            let both = samples(PixelFormat::Depth32FloatStencil8, 1);
            let into = slices(PixelFormat::Depth32FloatStencil8);
            let mut p = crate::RenderPassDescriptor::default();
            let z = &mut p.depth_attachment;
            (z.texture, z.resolve_texture) = (Some(both.clone()), Some(into.clone()));
            z.store_action = StoreAction::MultisampleResolve;
            let s = &mut p.stencil_attachment;
            (s.texture, s.resolve_texture) = (Some(both), Some(into));
            s.store_action = StoreAction::MultisampleResolve;
            (
                p.depth_attachment.resolve_level,
                p.stencil_attachment.resolve_level,
            ) = (1, 1);
            p.stencil_attachment.resolve_slice = 1;
            assert_eq!(
                refused(&device, &p).map(|e| e.to_string()),
                Some(gap(RenderPassKind::Resolve).to_string()),
                "{name}: a depth and a stencil into two slices"
            );
            drop((p, depth));
        });
    }

    /// The pass of a guest's walk, which Metal resolves: 900 x 900, a 4-sample
    /// `BGRA8Unorm_sRGB` colour beside a 4-sample `Depth32Float_Stencil8` depth and stencil,
    /// every load `Load`, the colour resolved into a one-sample `BGRA8Unorm_sRGB` Shared texture
    /// of `ShaderRead` usage, which reads what an earlier pass cleared the colour to. So it does
    /// on a device opened with the row `DriverBug::DrawlessResolve`, by an explicit resolve.
    #[test]
    fn every_device_resolves_a_loaded_pass_beside_depth_and_stencil_into_a_shader_read_texture() {
        const WALK: u32 = 900;
        let body = |name: &str, _: &Instance, device: Device| {
            let color = four_of(name, &device, PixelFormat::BGRA8UnormSRGB, WALK)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let depth = four_of(name, &device, PixelFormat::Depth32FloatStencil8, WALK)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let into = one(
                name,
                &device,
                PixelFormat::BGRA8UnormSRGB,
                TextureUsage::SHADER_READ,
                StorageMode::Shared,
                WALK,
            );
            let attached = |load: LoadAction| {
                let mut p = pass(&color, None);
                p.color_attachments[0].load_action = load;
                p.depth_attachment.texture = Some(depth.clone());
                p.depth_attachment.load_action = load;
                p.depth_attachment.store_action = StoreAction::Store;
                p.stencil_attachment.texture = Some(depth.clone());
                p.stencil_attachment.load_action = load;
                p.stencil_attachment.store_action = StoreAction::Store;
                p
            };
            let mut first = attached(LoadAction::Clear);
            first.color_attachments[0].clear_color = CLEAR;
            first.color_attachments[0].store_action = StoreAction::Store;
            let mut walk = attached(LoadAction::Load);
            walk.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            walk.color_attachments[0].resolve_texture = Some(into.clone());
            let before = device.counters().metrics();
            passes(name, &device, &[&first, &walk]);
            let after = device.counters().metrics();
            let resolves = after.resolves - before.resolves;
            assert_eq!(resolves, 1, "{name}: the walk's one resolve");
            let direct = after.renderings_not_begun - before.renderings_not_begun;
            assert_eq!(
                direct,
                u64::from(
                    device
                        .core()
                        .has_bug(crate::floor::DriverBug::DrawlessResolve)
                ),
                "{name}: the walk begins a rendering but on the row's driver"
            );
            cleared(name, &read_at(&into, WALK, 4, 0, 0));
            drop((color, depth, into));
            println!(
                "{name}: the 900 x 900 loaded pass resolved into a ShaderRead texture, {direct} \
                 explicit resolves"
            );
        };
        each_device(body);
        each_device_with(drawless_row, body);
    }

    /// The pass of a guest's walk into a texture over a buffer, which Metal resolves (probe
    /// `resolve_texture_usage.m`'s `over` and `over-padded`): 600 x 600, a 4-sample
    /// `BGRA8Unorm_sRGB` colour beside a 4-sample `Depth32Float_Stencil8` depth and stencil,
    /// every load `Load`, the colour resolved into a one-sample `BGRA8Unorm_sRGB` texture of
    /// `ShaderRead` usage over a Managed buffer, over a Shared one and over a Shared one that ends
    /// at the texture's last texel (whose linear image's subresource reaches past it where the rows
    /// are padded), at offset 0, its rows 2,400 bytes apart (tight), its row rounded up to the
    /// device's linear alignment, and 2,560; no resolve writes a byte of the block past the buffer.
    /// At the rounded row over a full buffer it lies in place if the linear image takes the
    /// buffer's memory type. In place, it took the attachment usage where the device's linear
    /// tiling renders its format, and the pass copies nothing. Where it took none, the pass
    /// resolves into the texture's resolve image and copies its 600 x 600 texels into the
    /// buffer, one copy counted. Check the copies of a copied texture too. The buffer's
    /// bytes read the clear within one code, and the bytes past each
    /// row's texels keep the host's. A pass after it in the same command buffer reads the texture
    /// at each pixel, its centre the clear within one code. A second resolve into the texture, in
    /// a command buffer of its own, makes no image and no allocation. A pass of a 300 x 300 area
    /// resolves Vulkan's 320 x 320 render area alone, the texels past it keeping the host's bytes.
    /// In place, a view of the texture of its format resolves as the texture does. A device opened
    /// with the row `DriverBug::DrawlessResolve` resolves explicitly to the same bytes, with the
    /// same copies, images and allocations.
    #[test]
    fn every_device_resolves_a_loaded_pass_into_a_shader_read_texture_over_a_buffer() {
        const WALK: u32 = 600;
        const ROW: u64 = WALK as u64 * 4;
        const TEXELS: u64 = WALK as u64 * WALK as u64 * 4;
        const AREA: u32 = 300;
        let library = examples();
        let _recording = Recording::start();
        let body = |name: &str, _: &Instance, device: Device| {
            let handle = device.core().device.handle();
            let format = PixelFormat::BGRA8UnormSRGB;
            let color = four_of(name, &device, format, WALK)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let depth = four_of(name, &device, PixelFormat::Depth32FloatStencil8, WALK)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let attached = |load: LoadAction| {
                let mut p = pass(&color, None);
                p.color_attachments[0].load_action = load;
                p.depth_attachment.texture = Some(depth.clone());
                p.depth_attachment.load_action = load;
                p.depth_attachment.store_action = StoreAction::Store;
                p.stencil_attachment.texture = Some(depth.clone());
                p.stencil_attachment.load_action = load;
                p.stencil_attachment.store_action = StoreAction::Store;
                p
            };
            let mut first = attached(LoadAction::Clear);
            first.color_attachments[0].clear_color = CLEAR;
            first.color_attachments[0].store_action = StoreAction::Store;
            // The pass after the resolve: each pixel of a target the texture's texel there.
            let reading = state(
                name,
                &device,
                &descriptor(&library, "own_pixel_fragment", format),
            );
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let seen = one(
                name,
                &device,
                format,
                TextureUsage::RENDER_TARGET,
                StorageMode::Shared,
                WALK,
            );
            let read = |command_buffer: &crate::CommandBuffer, over: &Texture| {
                let done =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                let mut encoder = (command_buffer.render_command_encoder(&pass(&seen, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                done(encoder.set_render_pipeline_state(&reading));
                done(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                done(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                done(encoder.set_fragment_texture(Some(over), 0));
                done(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
            };
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let rounded = ROW.next_multiple_of(align);
            let mut pitches = vec![ROW, rounded, 2_560];
            pitches.dedup();
            let mut index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 6 * pitches.len() as u32))
                .expect("a grant");
            let queue = device.new_command_queue(1).expect("a queue");
            for pitch in pitches {
                let shapes = [
                    ("Managed", true, false),
                    ("Shared", false, false),
                    ("Shared, ending at its last texel,", false, true),
                ];
                for (kind, managed, short) in shapes {
                    // A buffer that ends at the texture's last texel, where its rows are padded:
                    // the linear image's subresource reaches past it (`render_reach`).
                    let len = match short {
                        true => u64::from(WALK - 1) * pitch + ROW,
                        false => u64::from(WALK) * pitch,
                    };
                    // The block's 256 bytes past the buffer, which no resolve writes.
                    let block = (device.take_block(MemoryClass::Shared, len + 256))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let buffer = match managed {
                        true => crate::tests::managed::on_device::new_managed(
                            &device, block.id, 0, len, 0,
                        ),
                        false => device.new_buffer(block.id, 0, len, None),
                    }
                    .unwrap_or_else(|error| panic!("{name}: {kind}: {error}"));
                    let tail = (device.new_buffer(block.id, len, 256, None)).expect("a buffer");
                    let tail_bytes = tail.contents().expect("host bytes");
                    // SAFETY: the bytes past the buffer, which no command uses yet.
                    unsafe { tail_bytes.as_ptr().write_bytes(0xee, 256) };
                    let contents = buffer.contents().expect("host bytes");
                    // SAFETY: the buffer's bytes, which no command uses yet.
                    unsafe { contents.as_ptr().write_bytes(0xee, len as usize) };
                    if managed {
                        (buffer.did_modify_range(0, len)).expect("a modified range");
                    }
                    let mut td = TextureDescriptor::new(TextureType::Type2D, format, WALK, WALK);
                    td.usage = TextureUsage::SHADER_READ;
                    let over = (buffer.new_texture(&td, Some(index), 0, pitch))
                        .unwrap_or_else(|error| panic!("{name}: {kind} at {pitch}: {error}"));
                    index += 1;
                    let in_place = over.copied_over().is_none();
                    if pitch == rounded && !short {
                        let compatible = device
                            .linear_takes_buffer_memory(&buffer, &td)
                            .expect("the linear image");
                        assert_eq!(in_place, compatible, "{name}: {kind} at {pitch}");
                        if !compatible {
                            assert_eq!(
                                buffer.texture_copy_cause(&td, 0, pitch).expect("the cause"),
                                Some(crate::OverCause::ImageMemory),
                                "{name}: {kind} at {pitch}"
                            );
                        }
                    }
                    let renders = over
                        .object()
                        .image_usage()
                        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
                    assert!(
                        renders || in_place,
                        "{name}: {kind} at {pitch}: copied, the attachment usage"
                    );
                    // In place with no attachment usage: through its resolve image.
                    let through = in_place && !renders;
                    let form = match (in_place, through) {
                        (true, false) => "in place",
                        (true, true) => "in place, through its resolve image",
                        (false, _) => "copied",
                    };
                    let mut walk = attached(LoadAction::Load);
                    walk.color_attachments[0].store_action = StoreAction::MultisampleResolve;
                    walk.color_attachments[0].resolve_texture = Some(over.clone());
                    let resolve = |command_buffer: &crate::CommandBuffer| {
                        // No write of memory waits for the pass's first barrier, so that one names
                        // images alone.
                        assert!(
                            !command_buffer.orders_memory(),
                            "{name}: {kind} at {pitch}: memory written before the pass"
                        );
                        let encoder = (command_buffer.render_command_encoder(&walk))
                            .unwrap_or_else(|e| panic!("{name}: {kind} at {pitch}: {e}"));
                        let before = global_barriers(handle);
                        encoder.end_encoding();
                        // The write of the buffer's bytes waits for the next barrier; or, where the
                        // pass's end moved an image home behind it, that barrier was of every write
                        // of memory. The copy out of a resolve image comes after that move.
                        let ordered = !through && global_barriers(handle) > before;
                        assert!(
                            command_buffer.orders_memory() || ordered || !in_place,
                            "{name}: {kind} at {pitch}: {form}, a resolve into a buffer's bytes"
                        );
                        read(command_buffer, &over);
                        if managed {
                            let mut blit = command_buffer.blit_command_encoder().expect("a blit");
                            (blit.synchronize_resource(Resource::Buffer(&buffer)))
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                            blit.end_encoding();
                        }
                        ran(name, command_buffer);
                    };
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let encoder = (command_buffer.render_command_encoder(&first))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                    let before = command_buffer.metrics_for_test();
                    resolve(&command_buffer);
                    let after = device.counters().metrics();
                    assert_eq!(after.resolves - before.resolves, 1, "{name}: one resolve");
                    assert_eq!(
                        after.renderings_not_begun - before.renderings_not_begun,
                        u64::from(
                            device
                                .core()
                                .has_bug(crate::floor::DriverBug::DrawlessResolve)
                        ),
                        "{name}: {kind} at {pitch}: the resolve begins a rendering but on the \
                         row's driver"
                    );
                    let copied = after.bytes_copied - before.bytes_copied;
                    let copies = after.resolve_copies - before.resolve_copies;
                    let copy_bytes = after.resolve_copy_bytes - before.resolve_copy_bytes;
                    assert_eq!(
                        (copies, copy_bytes),
                        (u64::from(through), u64::from(through) * TEXELS),
                        "{name}: {kind} at {pitch}: {form}, the resolve copies"
                    );
                    assert!(
                        (in_place && copied == copy_bytes) || (!in_place && copied > 0),
                        "{name}: {kind} at {pitch}: {form}, {copied} bytes copied"
                    );
                    // Its resolve image is the one image the first resolve makes.
                    let made = after.image_creates.count - before.image_creates.count;
                    assert_eq!(
                        made,
                        u64::from(through),
                        "{name}: {kind} at {pitch}: images"
                    );
                    // SAFETY: the buffer's bytes, which no command uses now.
                    let held =
                        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) };
                    let (row, pitch_bytes) = (ROW as usize, pitch as usize);
                    let texels: Vec<u8> = (held.chunks(pitch_bytes))
                        .flat_map(|r| r[..row].iter().copied())
                        .collect();
                    let past = (held.chunks(pitch_bytes)).flat_map(|r| &r[row..]);
                    let changed = past.filter(|&&byte| byte != 0xee).count();
                    cleared(name, &texels);
                    assert_eq!(
                        changed, 0,
                        "{name}: {kind} at {pitch}: bytes past the texels"
                    );
                    let fnv = (texels.iter()).fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                    });
                    // Metal's centre texel, (299, 300), as the pass after the resolve read it.
                    let centre = (300 * WALK as usize + 299) * 4;
                    let read_back = read_at(&seen, WALK, 4, 0, 0);
                    let centre = &read_back[centre..centre + 4];
                    cleared(name, centre);
                    println!(
                        "resolve_over: {name}: {kind} pitch {pitch}: {form}, resolved; texels fnv \
                         {fnv:016x} (0,0)={:02x}{:02x}{:02x}{:02x}; {changed} of {} bytes past \
                         the texels changed; bytes copied {copied}, resolve copies {copies}, \
                         images made {made}; the next pass read (299,300)={:02x}{:02x}{:02x}{:02x}",
                        texels[0],
                        texels[1],
                        texels[2],
                        texels[3],
                        len - u64::from(WALK) * ROW,
                        centre[0],
                        centre[1],
                        centre[2],
                        centre[3]
                    );
                    // A second resolve into it makes no image and no allocation, and the resolve
                    // images do not grow (an earlier row's may go as the reaper frees it).
                    let images = device.counters().gauges().resolve_images;
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let before = device.counters().metrics();
                    resolve(&command_buffer);
                    let after = device.counters().metrics();
                    let made = after.image_creates.count - before.image_creates.count;
                    let allocated = after.consumer_allocations - before.consumer_allocations;
                    let again = after.resolve_copies - before.resolve_copies;
                    let copied = after.bytes_copied - before.bytes_copied;
                    let live = device.counters().gauges().resolve_images;
                    assert!(
                        made == 0 && allocated == 0 && live <= images,
                        "{name}: {kind} at {pitch}: {form}, the second resolve made {made} \
                         images and {allocated} allocations, resolve images {images} to {live}"
                    );
                    assert_eq!(again, u64::from(through), "{name}: {kind} at {pitch}");
                    println!(
                        "resolve_over: {name}: {kind} pitch {pitch}: the second resolve made \
                         {made} images and {allocated} allocations, resolve images {images} to \
                         {live}; bytes copied {copied}, resolve copies {again}"
                    );
                    // A pass of a smaller area resolves and copies Vulkan's render area alone:
                    // 300 x 300, rounded up to 320 (`pass::REACH`). The texels past it keep the
                    // host's bytes.
                    // SAFETY: the buffer's bytes, which no command uses now.
                    unsafe { contents.as_ptr().write_bytes(0xee, len as usize) };
                    if managed {
                        (buffer.did_modify_range(0, len)).expect("a modified range");
                    }
                    let reach = AREA.next_multiple_of(crate::pass::REACH);
                    let mut small = walk.clone();
                    small.render_target_width = AREA;
                    small.render_target_height = AREA;
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let before = device.counters().metrics();
                    let encoder = (command_buffer.render_command_encoder(&small))
                        .unwrap_or_else(|e| panic!("{name}: {kind} at {pitch}: {e}"));
                    encoder.end_encoding();
                    if managed {
                        let mut blit = command_buffer.blit_command_encoder().expect("a blit");
                        (blit.synchronize_resource(Resource::Buffer(&buffer)))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        blit.end_encoding();
                    }
                    ran(name, &command_buffer);
                    let after = device.counters().metrics();
                    let copy_bytes = after.resolve_copy_bytes - before.resolve_copy_bytes;
                    let area_bytes = u64::from(reach) * u64::from(reach) * 4;
                    assert_eq!(
                        copy_bytes,
                        u64::from(through) * area_bytes,
                        "{name}: {kind} at {pitch}: {form}, the smaller pass's copy"
                    );
                    // SAFETY: the buffer's bytes, which no command uses now.
                    let held =
                        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) };
                    let (mut inside, mut outside) = (Vec::new(), 0);
                    for (y, r) in held.chunks(pitch_bytes).enumerate() {
                        for (x, texel) in r[..row].chunks(4).enumerate() {
                            match x < reach as usize && y < reach as usize {
                                true => inside.extend_from_slice(texel),
                                false => outside += texel.iter().filter(|&&b| b != 0xee).count(),
                            }
                        }
                    }
                    let past = (held.chunks(pitch_bytes)).flat_map(|r| &r[row..]);
                    let past = past.filter(|&&byte| byte != 0xee).count();
                    cleared(name, &inside);
                    assert_eq!(
                        (outside, past),
                        (0, 0),
                        "{name}: {kind} at {pitch}: {form}, bytes past the {reach} x {reach} area"
                    );
                    println!(
                        "resolve_over: {name}: {kind} pitch {pitch}: a {AREA} x {AREA} pass \
                         resolved {reach} x {reach} texels; {outside} bytes of the texels past \
                         them and {past} past the rows changed; resolve copy bytes {copy_bytes}"
                    );
                    // A view of it of its format resolves as it does, in place.
                    if in_place {
                        // SAFETY: the buffer's bytes, which no command uses now.
                        unsafe { contents.as_ptr().write_bytes(0xee, len as usize) };
                        if managed {
                            (buffer.did_modify_range(0, len)).expect("a modified range");
                        }
                        let view = (over.new_texture_view(
                            format,
                            td.texture_type,
                            0..1,
                            0..1,
                            Some(index),
                        ))
                        .unwrap_or_else(|error| {
                            panic!("{name}: {kind} at {pitch}: a view: {error}")
                        });
                        index += 1;
                        let mut viewed = walk.clone();
                        viewed.color_attachments[0].resolve_texture = Some(view.clone());
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let before = device.counters().metrics();
                        let encoder = (command_buffer.render_command_encoder(&viewed))
                            .unwrap_or_else(|e| panic!("{name}: {kind} at {pitch}: a view: {e}"));
                        encoder.end_encoding();
                        if managed {
                            let mut blit = command_buffer.blit_command_encoder().expect("a blit");
                            (blit.synchronize_resource(Resource::Buffer(&buffer)))
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                            blit.end_encoding();
                        }
                        ran(name, &command_buffer);
                        let copies =
                            device.counters().metrics().resolve_copies - before.resolve_copies;
                        assert_eq!(
                            copies,
                            u64::from(through),
                            "{name}: {kind} at {pitch}: a view"
                        );
                        // SAFETY: the buffer's bytes, which no command uses now.
                        let held =
                            unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) };
                        let texels: Vec<u8> = (held.chunks(pitch_bytes))
                            .flat_map(|r| r[..row].iter().copied())
                            .collect();
                        let past = (held.chunks(pitch_bytes)).flat_map(|r| &r[row..]);
                        let changed = past.filter(|&&byte| byte != 0xee).count();
                        cleared(name, &texels);
                        assert_eq!(
                            changed, 0,
                            "{name}: {kind} at {pitch}: a view, past the texels"
                        );
                        println!(
                            "resolve_over: {name}: {kind} pitch {pitch}: a view of its format \
                             resolved; {changed} bytes past the texels changed; resolve copies {copies}"
                        );
                        drop((view, viewed));
                    }
                    // SAFETY: the bytes past the buffer, which no command uses now.
                    let past_buffer =
                        unsafe { std::slice::from_raw_parts(tail_bytes.as_ptr(), 256) };
                    let past_buffer = past_buffer.iter().filter(|&&byte| byte != 0xee).count();
                    assert_eq!(past_buffer, 0, "{name}: {kind} at {pitch}: past the buffer");
                    println!(
                        "resolve_over: {name}: {kind} pitch {pitch}: {past_buffer} of 256 bytes \
                         past the buffer changed"
                    );
                    drop((over, buffer, tail, block));
                }
            }
            drop((color, depth, seen));
        };
        each_device_in_both_forms(body);
        each_device_in_both_forms_with(drawless_row, body);
    }

    /// The attachment can require padding past the buffer rows even when the sampled
    /// image fits. A separate resolve must use the view's format as a direct one does.
    #[test]
    fn every_device_resolves_into_an_srgb_view_over_a_linear_buffer() {
        each_device(|name, _, device| {
            const SIZE: u32 = 600;
            let format = PixelFormat::BGRA8Unorm;
            let srgb = PixelFormat::BGRA8UnormSRGB;
            let samples = four_of(name, &device, srgb, SIZE).expect("four samples");
            let alignment = device
                .minimum_linear_texture_alignment(format)
                .expect("alignment");
            let pitch = (u64::from(SIZE) * 4).next_multiple_of(alignment);
            let len = u64::from(SIZE) * pitch;
            let block = device
                .take_block(MemoryClass::Shared, len + 256)
                .expect("a block");
            let buffer = device.new_buffer(block.id, 0, len, None).expect("a buffer");
            let tail = device
                .new_buffer(block.id, len, 256, None)
                .expect("a sentinel");
            let sentinel = tail.contents().expect("host bytes");
            // SAFETY: no commands are using the buffer yet.
            unsafe { sentinel.as_ptr().write_bytes(0xee, 256) };
            let mut td = TextureDescriptor::new(TextureType::Type2D, format, SIZE, SIZE);
            td.usage = TextureUsage::SHADER_READ;
            let index = IndexClass::Texture.range().start;
            device
                .grant_indices(IndexClass::Texture, index, 2)
                .expect("a grant");
            let over = buffer
                .new_texture(&td, Some(index), 0, pitch)
                .expect("a texture");
            let separate = !over
                .object()
                .image_usage()
                .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
            let in_place = over.copied_over().is_none();
            println!("{name}: pitch {pitch}, in place {in_place}, separate resolve {separate}");
            let view = over
                .new_texture_view(srgb, td.texture_type, 0..1, 0..1, Some(index + 1))
                .expect("an sRGB view");
            let linear = four_of(name, &device, format, SIZE).expect("four samples");
            let mut first = pass(&linear, None);
            first.color_attachments[0].clear_color = CLEAR;
            first.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            first.color_attachments[0].resolve_texture = Some(over.clone());
            let mut p = pass(&samples, None);
            let c = &mut p.color_attachments[0];
            c.clear_color = CLEAR;
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(view.clone());
            let counters = device.counters();
            let images = counters.gauges().resolve_images;
            let before = counters.metrics().resolve_copies;
            for _ in 0..2 {
                for (descriptor, encoded) in [(&first, false), (&p, true)] {
                    passes(name, &device, &[descriptor]);
                    let bytes = read_at(&over, SIZE, 4, 0, 0);
                    if encoded {
                        cleared(name, &bytes);
                    } else {
                        for texel in bytes.as_chunks::<4>().0 {
                            assert!(
                                texel
                                    .iter()
                                    .zip([191, 128, 64, 255])
                                    .all(|(&a, b)| a.abs_diff(b) <= 1),
                                "{name}: linear {texel:?}"
                            );
                        }
                    }
                    // SAFETY: the command buffer has completed and the sentinel is still live.
                    assert_eq!(
                        unsafe { std::slice::from_raw_parts(sentinel.as_ptr(), 256) },
                        &[0xee; 256]
                    );
                    assert_eq!(
                        counters.gauges().resolve_images - images,
                        u64::from(separate)
                    );
                }
            }
            assert_eq!(
                counters.metrics().resolve_copies - before,
                4 * u64::from(separate)
            );
            if separate {
                let before = counters.metrics().image_view_creates.count;
                let (a, _) = over
                    .resolve_attachment(0, 0, None, 1)
                    .expect("linear attachment");
                let (b, _) = view
                    .resolve_attachment(0, 0, None, 1)
                    .expect("sRGB attachment");
                assert_eq!(a.image, b.image);
                assert_ne!(a.view, b.view);
                assert_eq!(counters.metrics().image_view_creates.count, before);
            }
        });
    }

    /// Eight passes that each clear a 4-sample target and resolve it into a texture over a buffer
    /// whose linear image takes no colour attachment (`Stands::linear_attachments_dropped`), so
    /// into its resolve image: without the attachment feedback loop they make one framebuffer,
    /// which the device keeps for the seven after it, and with the loop none. The texture reads
    /// each pass's clear.
    #[test]
    fn every_device_without_the_loop_keeps_the_framebuffer_of_a_pass_into_a_resolve_image() {
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let format = PixelFormat::RGBA8Unorm;
            let samples = four(name, &device, format).expect("four samples");
            let alignment = (device.minimum_linear_texture_alignment(format)).expect("alignment");
            let pitch = (u64::from(SIDE) * 4).next_multiple_of(alignment);
            let len = u64::from(SIDE) * pitch;
            let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let mut td = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            td.usage = TextureUsage::SHADER_READ;
            let index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            let dropped = &device.core().stands.linear_attachments_dropped;
            dropped.store(true, std::sync::atomic::Ordering::Relaxed);
            let over = (buffer.new_texture(&td, Some(index), 0, pitch)).expect("a texture");
            dropped.store(false, std::sync::atomic::Ordering::Relaxed);
            let framed = || crate::render_pass::FRAMEBUFFERS_MADE.with(std::cell::Cell::get);
            let framebuffers = framed();
            for n in 0..8 {
                let clear = [[255, 0, 0, 255], [0, 255, 0, 255]][n % 2];
                let mut p = pass(&samples, None);
                let c = &mut p.color_attachments[0];
                let [red, green, blue, alpha] = clear.map(|c| f64::from(c) / 255.0);
                c.clear_color = ClearColor::new(red, green, blue, alpha);
                c.store_action = StoreAction::MultisampleResolve;
                c.resolve_texture = Some(over.clone());
                passes(name, &device, &[&p]);
                let got = read_at(&over, SIDE, 4, 0, 0);
                assert!(
                    got.chunks(4).all(|texel| texel == clear),
                    "{name}: pass {n}: not {clear:?} everywhere"
                );
            }
            let (looped, made) = (
                device.core().capabilities.feedback_loop,
                framed() - framebuffers,
            );
            let images = device.counters().gauges().resolve_images;
            println!(
                "resolve_image_framebuffer: {name}: loop {looped}: {images} resolve images, \
                 {made} framebuffers in eight passes"
            );
            // A texture in an image of its own over the buffer resolves into that image.
            assert_eq!(images, u64::from(over.copied_over().is_none()), "{name}");
            assert_eq!(made, u64::from(!looped), "{name}: framebuffers made");
        });
    }

    /// The module's resolve depth plane, read of a 3D resolve texture alone, as Metal with its
    /// validation layer off reads it (probe `resolve_depth_planes.m` in the conformance crate):
    /// a 4-sample `RGBA8Unorm` colour cleared to [`CLEAR`] beside a 4-sample `Depth32Float` depth
    /// cleared to 0.25, and in a pass of its own beside the colour a 4-sample `Stencil8` stencil
    /// cleared to `0x5a` where the device makes one, each resolved into a one-sample 2D texture,
    /// the depth and the stencil by `Sample0`: at `resolve_depth_plane` 3, each pass is made, makes
    /// as many resolves and reads the same texels as at 0, the clear (the colour within one code).
    #[test]
    fn every_device_resolves_into_a_2d_texture_at_a_depth_plane_as_at_plane_0() {
        each_device(|name, _, device| {
            let color = four(name, &device, PixelFormat::RGBA8Unorm)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let depth = four(name, &device, PixelFormat::Depth32Float)
                .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
            let stencil = four(name, &device, PixelFormat::Stencil8).ok();
            let usage = TextureUsage::RENDER_TARGET;
            // The resolves at `plane`: how many the passes made, and each resolve texture's
            // texels, where the device copies them out.
            let at = |plane: u32| {
                let into_color = target(&device, PixelFormat::RGBA8Unorm, usage);
                let into_depth = target(&device, PixelFormat::Depth32Float, usage);
                let mut p = pass(&color, None);
                let c = &mut p.color_attachments[0];
                c.clear_color = CLEAR;
                c.store_action = StoreAction::MultisampleResolve;
                c.resolve_texture = Some(into_color.clone());
                c.resolve_depth_plane = plane;
                let z = &mut p.depth_attachment;
                z.texture = Some(depth.clone());
                z.clear_depth = 0.25;
                z.store_action = StoreAction::MultisampleResolve;
                z.resolve_texture = Some(into_depth.clone());
                z.resolve_depth_plane = plane;
                let mut made = vec![p];
                let mut into = vec![("colour", into_color, 4), ("depth", into_depth, 4)];
                if let Some(stencil) = &stencil {
                    let into_stencil = target(&device, PixelFormat::Stencil8, usage);
                    let mut p = pass(&color, Some(stencil));
                    let s = &mut p.stencil_attachment;
                    s.clear_stencil = 0x5a;
                    s.store_action = StoreAction::MultisampleResolve;
                    s.resolve_texture = Some(into_stencil.clone());
                    s.resolve_depth_plane = plane;
                    made.push(p);
                    into.push(("stencil", into_stencil, 1));
                }
                let before = device.counters().metrics().resolves;
                passes(name, &device, &made.iter().collect::<Vec<_>>());
                let resolves = device.counters().metrics().resolves - before;
                let texels: Vec<(&str, Option<Vec<u8>>)> = (into.iter())
                    .map(|(what, texture, unit)| {
                        let read = texture.unit().map(|_| read_at(texture, SIDE, *unit, 0, 0));
                        (*what, read)
                    })
                    .collect();
                (resolves, texels)
            };
            let (resolves_0, texels_0) = at(0);
            let (resolves_3, texels_3) = at(3);
            assert_eq!(resolves_3, resolves_0, "{name}: the resolves at plane 3");
            for ((what, got), (_, want)) in texels_3.iter().zip(&texels_0) {
                assert_eq!(got, want, "{name}: the {what} resolve at plane 3 and at 0");
                let Some(got) = got else {
                    println!("{name}: the {what} resolve's bytes are not copied on this device");
                    continue;
                };
                match *what {
                    "colour" => {
                        let clear = [64u8, 128, 191, 255];
                        for (at, texel) in got.chunks(4).enumerate() {
                            assert!(
                                texel.iter().zip(clear).all(|(&g, w)| g.abs_diff(w) <= 1),
                                "{name}: colour texel {at}: {texel:?}, not within a code of \
                                 {clear:?}"
                            );
                        }
                    }
                    "depth" => {
                        for (at, texel) in got.chunks(4).enumerate() {
                            let depth = f32::from_le_bytes(texel.try_into().unwrap());
                            assert_eq!(depth, 0.25, "{name}: depth texel {at}");
                        }
                    }
                    _ => assert!(
                        got.iter().all(|&s| s == 0x5a),
                        "{name}: the stencil resolve: {got:?}"
                    ),
                }
                println!("{name}: the {what} resolve at plane 3 reads as at 0, the clear");
            }
            drop((color, depth, stencil));
        });
    }

    /// The module's resolves into a 3D texture's planes: a `RGBA8Unorm` texture of `SIDE` by
    /// `SIDE` by 4 and two levels, every plane written first. The colours are cleared to codes, and
    /// every sample of a pixel holds the clear, so each resolved texel is that code. Two planes of
    /// one level in one pass share the level's one barrier each way (`Resolve::follows`).
    #[test]
    fn every_device_resolves_into_the_planes_of_a_3d_texture() {
        const PLANES: u32 = 4;
        const CODES: [[f64; 4]; 3] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let body = |name: &str, _: &Instance, device: Device| {
            let device = &device;
            let mut td =
                TextureDescriptor::new(TextureType::Type3D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            td.depth = PLANES;
            td.mipmap_level_count = 2;
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Shared;
            let volume = (device.new_texture_for_views(&td))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let of = |level: u32| {
                let [side, planes] = [SIDE >> level, PLANES >> level];
                let region = Region {
                    origin: [0; 3],
                    size: [side, side, planes],
                };
                let image = (side * side * 4) as usize;
                (region, u64::from(side * 4), image, planes)
            };
            // What a plane no pass resolves into holds.
            let before = |level: u32, plane: u32| (16 * (level * PLANES + plane) + 7) as u8;
            for level in 0..2 {
                let (region, row, image, planes) = of(level);
                let bytes: Vec<u8> = (0..planes)
                    .flat_map(|plane| vec![before(level, plane); image])
                    .collect();
                let bytes = HostBytes::from(&bytes[..]);
                (volume.replace_region(region, level, 0, bytes, row, image as u64))
                    .unwrap_or_else(|error| panic!("{name}: level {level}: {error}"));
            }
            let cleared = |level: u32, to: &[(usize, u32)]| {
                let samples = (four_of(name, device, PixelFormat::RGBA8Unorm, SIDE >> level))
                    .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));
                let mut p = pass(&samples, None);
                for (at, &(color, plane)) in to.iter().enumerate() {
                    if at > 0 {
                        let mut more = p.color_attachments[0].clone();
                        more.texture =
                            four_of(name, device, PixelFormat::RGBA8Unorm, SIDE >> level).ok();
                        p.color_attachments[at] = more;
                    }
                    let c = &mut p.color_attachments[at];
                    let [red, green, blue, alpha] = CODES[color];
                    c.clear_color = ClearColor {
                        red,
                        green,
                        blue,
                        alpha,
                    };
                    c.store_action = StoreAction::MultisampleResolve;
                    c.resolve_texture = Some(volume.clone());
                    c.resolve_level = level;
                    c.resolve_depth_plane = plane;
                }
                p
            };
            let two = cleared(0, &[(0, 1), (1, 3)]);
            let one = cleared(1, &[(2, 1)]);
            let barriers = || device.counters().metrics().other_barriers;
            let before_them = barriers();
            passes(name, device, &[&two, &one]);
            let around = barriers() - before_them;
            let command = !device.core().has_bug(DriverBug::PlaneResolve);
            println!("{name}: planes resolved by the command {command}: {around} barriers");
            assert_eq!(around, if command { 4 } else { 0 }, "{name}: two a pass");
            for (level, resolved) in [
                (0, [None, Some(0), None, Some(1)]),
                (1, [None, Some(2), None, None]),
            ] {
                let (region, row, image, planes) = of(level);
                let mut got = vec![0xee; image * planes as usize];
                (volume.get_bytes(&mut got, row, image as u64, region, level, 0))
                    .expect("get_bytes");
                for (plane, got) in got.chunks(image).enumerate() {
                    let texel = match resolved[plane] {
                        Some(color) => CODES[color].map(|c| (255.0 * c) as u8),
                        None => [before(level, plane as u32); 4],
                    };
                    assert!(
                        got.chunks(4).all(|t| t == texel),
                        "{name}: level {level}, plane {plane}: {:?}, not {texel:?}",
                        &got[..4]
                    );
                }
            }
            let past = cleared(0, &[(0, PLANES)]);
            assert_eq!(
                refused(device, &past).map(|e| e.to_string()),
                Some(
                    Error::Refused(Refusal::AttachmentPlace {
                        level: 0,
                        slice: PLANES
                    })
                    .to_string()
                ),
                "{name}: a plane past the depth"
            );
            // What the resolve command does not take resolves beside the planes and is copied:
            // through a view of another format, of which the command would average the codes of
            // the image's, and into a texture only read, whose image no pass renders.
            let srgb = PixelFormat::RGBA8UnormSRGB;
            let index = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            td.usage = TextureUsage::RENDER_TARGET | TextureUsage::PIXEL_FORMAT_VIEW;
            let viewed = (device.new_texture_for_views(&td))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let view = viewed.new_texture_view(srgb, TextureType::Type3D, 0..1, 0..1, Some(index));
            let mut through = cleared(0, &[(0, 1), (1, 3)]);
            for c in &mut through.color_attachments[..2] {
                c.texture = (four_of(name, device, srgb, SIDE)).ok();
                c.resolve_texture = Some(
                    (view.as_ref().map(Texture::clone))
                        .unwrap_or_else(|error| panic!("{name}: an sRGB view: {error}")),
                );
            }
            td.usage = TextureUsage::SHADER_READ;
            let read = (device.new_texture_for_views(&td))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut unrendered = cleared(1, &[(2, 1)]);
            unrendered.color_attachments[0].resolve_texture = Some(read.clone());
            passes(name, device, &[&through, &unrendered]);
            for (what, texture, level, resolved) in [
                ("a view", &viewed, 0, &[None, Some(0), None, Some(1)][..]),
                ("a texture only read", &read, 1, &[None, Some(2)][..]),
            ] {
                let (region, row, image, planes) = of(level);
                let mut got = vec![0xee; image * planes as usize];
                (texture.get_bytes(&mut got, row, image as u64, region, level, 0))
                    .expect("get_bytes");
                for (plane, got) in got.chunks(image).enumerate() {
                    let texel = resolved[plane].map_or([0; 4], |color: usize| {
                        CODES[color].map(|c| (255.0 * c) as u8)
                    });
                    assert!(
                        got.chunks(4).all(|t| t == texel),
                        "{name}: {what}, plane {plane}: {:?}, not {texel:?}",
                        &got[..4]
                    );
                }
            }
            let mut past = cleared(1, &[(2, 2)]);
            past.color_attachments[0].resolve_texture = Some(read);
            assert_eq!(
                refused(device, &past).map(|e| e.to_string()),
                Some(Error::Refused(Refusal::AttachmentPlace { level: 1, slice: 2 }).to_string()),
                "{name}: a plane past the depth of a texture only read"
            );
        };
        each_device(body);
        each_device_with(transient_options, body);
        // The rendering's own resolve, where the row stands: NVIDIA's rendering can drop one, so
        // where the driver is not the row's own it is asked of a CPU device alone.
        if cfg!(m2v_cpu_icd) {
            each_device_with(plane_row, body);
        }
    }

    /// The options of a device that takes the driver-bug row `DriverBug::PlaneResolve`.
    fn plane_row() -> crate::DeviceOptions {
        crate::DeviceOptions {
            driver_bugs: &[DriverBug::PlaneResolve],
            ..Default::default()
        }
    }

    /// Use render pass objects even where the device offers the attachment feedback loop.
    pub(crate) fn transient_options() -> crate::DeviceOptions {
        crate::DeviceOptions {
            without: crate::floor::ATTACHMENT_READ_EXTENSIONS,
            ..Default::default()
        }
    }

    /// Check the render pass begin's two stores as well as the resolved pixels. A redundant
    /// store leaves the same pixels. A late store must keep the source even after a draw.
    #[test]
    fn only_the_final_transient_resolve_may_drop_its_source() {
        use crate::render_pass::log_begins;
        use crate::tests::draw::on_device::{read, texels, vertices, BLACK, GREEN};
        use std::sync::atomic::Ordering;
        let lib = examples();
        let format = PixelFormat::RGBA8Unorm;
        let mut pipeline = descriptor(&lib, "colored_fragment", format);
        pipeline.raster_sample_count = 4;
        each_device_with(transient_options, |name, _, device| {
            let core = device.core();
            core.stands
                .simulate_lazily_allocated
                .store(true, Ordering::Relaxed);
            let mut td = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let source = device.new_texture_for_views(&td).unwrap();
            let transient = vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
            assert!(source.object().image_usage().contains(transient), "{name}");
            let output = target(&device, format, TextureUsage::RENDER_TARGET);
            let pso = state(name, &device, &pipeline);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).unwrap();
            let inline = "inline clear/store any/store";
            let store = "secondary clear/store any/store";
            let skip = "secondary clear/discard any/store";
            let resolve = StoreAction::MultisampleResolve;
            let both = StoreAction::StoreAndMultisampleResolve;
            let expected = texels(|_, y| if y < SIDE / 2 { GREEN } else { BLACK });
            let private = four(name, &device, format).unwrap();
            for (texture, action, late, wanted) in [
                (&private, resolve, false, inline),
                (&source, both, false, inline),
                (&source, StoreAction::Unknown, true, inline),
                (&source, resolve, true, store),
                (&source, resolve, false, skip),
                (&source, resolve, true, store),
                (&source, resolve, false, skip),
            ] {
                let mut p = pass(texture, None);
                p.color_attachments[0].resolve_texture = Some(output.clone());
                p.color_attachments[0].store_action = action;
                let cmd = queue.command_buffer().unwrap();
                log_begins();
                let mut enc = cmd.render_command_encoder(&p).unwrap();
                enc.set_render_pipeline_state(&pso).unwrap();
                enc.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                enc.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .unwrap();
                if late {
                    enc.set_color_store_action(both, 0).unwrap();
                }
                enc.end_encoding();
                let begins = core.render_passes.begins();
                ran(name, &cmd);
                assert_eq!(begins, [wanted], "{name}: {action:?}, late={late}");
                assert_eq!(
                    read(&output, 4),
                    expected,
                    "{name}: {action:?}, late={late}"
                );
            }
        });
    }

    /// A `Memoryless` 4-sample attachment keeps what its encoder rendered across a rendering the
    /// encoder ends and begins again, as Metal keeps a memoryless attachment's contents for its
    /// whole render encoder. Cleared to opaque black, its top half is drawn green; then a draw
    /// whose vertex function stores (`rvc_draw_bases.ll`'s `draw_bases_in_a_vertex_function`,
    /// rasterization disabled) and a memory barrier end the rendering and begin it again, once
    /// (`Metrics::rendering_interrupts`); then a blue triangle over the whole target is drawn
    /// under a scissor over its bottom half. The pass resolves into a Shared texture, which reads
    /// green over blue, and the stores reached their buffer. Each of its two renderings resolves
    /// as it ends, the one the barrier ended and the encoder's last, so `Metrics::resolves`
    /// counts 2.
    #[test]
    fn every_device_keeps_a_memoryless_attachment_across_a_rendering_its_encoder_begins_again() {
        use crate::render_pass::log_begins;
        use crate::tests::draw::on_device::{library, read, texels, vertices, BLUE, GREEN};
        use crate::{
            ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, ScissorRect,
            StageSource,
        };
        let examples = examples();
        let engine = library(&metal2vulkan_devtools::engine_dir().join("rvc_draw_bases.ll"));
        let mut plain = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        plain.raster_sample_count = 4;
        let mut storing =
            RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
                (engine.function("draw_bases_in_a_vertex_function")).expect("the function"),
            )));
        storing.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        storing.raster_sample_count = 4;
        storing.rasterization_enabled = false;
        // `deferred`: the first rendering's draws record into a secondary command buffer.
        let check = |name: &str, device: Device, deferred: bool| {
            let plain = state(name, &device, &plain);
            let storing = state(name, &device, &storing);
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::RGBA8Unorm,
                SIDE,
                SIDE,
            );
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let memoryless = (device.new_texture_for_views(&td))
                .unwrap_or_else(|error| panic!("{name}: a Memoryless texture: {error}"));
            let resolved = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut d = crate::RenderPassDescriptor::default();
            let c = &mut d.color_attachments[0];
            c.texture = Some(memoryless.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(resolved.clone());
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let out = buffers.of(&device, &[0u8; 32 * 16]);
            let counters = device.counters();
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let before = counters.metrics();
            log_begins();
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.set_cull_mode(CullMode::None);
            // The top half green.
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            // A draw that writes memory, then the barrier that ends the rendering after it.
            draw(encoder.set_render_pipeline_state(&storing));
            draw(encoder.set_vertex_buffer(Some(&out), 0, 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(encoder.memory_barrier());
            // The bottom half blue.
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            encoder.set_scissor_rect(ScissorRect {
                x: 0,
                y: u64::from(SIDE / 2),
                width: u64::from(SIDE),
                height: u64::from(SIDE / 2),
            });
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            let begins = device.core().render_passes.begins();
            ran(name, &command_buffer);
            if deferred {
                // Both keep the samples: the second loads what the first stored.
                let want = [
                    "secondary clear/store any/store",
                    "inline load/store any/store",
                ];
                assert_eq!(begins, want, "{name}: the two renderings' begins");
            }
            let after = counters.metrics();
            assert_eq!(
                after.rendering_interrupts - before.rendering_interrupts,
                1,
                "{name}: renderings ended and begun again in the encoder"
            );
            assert_eq!(
                after.resolves - before.resolves,
                2,
                "{name}: the resolves of the encoder's two renderings"
            );
            let want = texels(|_, y| match y < SIDE / 2 {
                true => GREEN,
                false => BLUE,
            });
            assert_eq!(read(&resolved, 4), want, "{name}: the resolve");
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 32 slots of four words, which the finished draw wrote and
            // whose writes reach the host.
            let words =
                unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 32 * 4) };
            assert_eq!(
                &words[4..12],
                [1, 0, 0, 0, 2, 0, 0, 0],
                "{name}: the stores"
            );
            println!(
                "memoryless: {name}: green over blue resolved across {} rendering interrupt, {} \
                 resolves",
                after.rendering_interrupts - before.rendering_interrupts,
                after.resolves - before.resolves
            );
            drop((memoryless, resolved));
        };
        each_device(|name, _, device| check(name, device, false));
        // Force the deferred first rendering even on a device with no lazy memory type.
        each_device_with(transient_options, |name, _, device| {
            device
                .core()
                .stands
                .simulate_lazily_allocated
                .store(true, std::sync::atomic::Ordering::Relaxed);
            check(name, device, true);
        });
    }
}
