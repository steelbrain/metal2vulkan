//! Render passes into textures held as their planes (`Buffer::new_ycbcr_texture`), under a
//! device cfg, on every device of the cfg's kind. `RGB8_444_2P` and `RGB8_420_2P` render
//! through an image of floats, as the converted formats do (`ycbcr_converted`'s tests); a pass
//! into a converted texture made without render-target usage is refused.
//!
//! An `RGB8_444_2P` texture's passes, each over the planes of a Shared buffer, read back from the
//! buffer as Metal's codes, green the luma plane's, blue and red the chroma plane's: a clear, a
//! draw of a pipeline of the format over the planes loaded, a blend of one and one past `1.0`,
//! clamped at the store, a clear of a render area smaller than the texture, which keeps the
//! planes past the area rounded up to 32 pixels, a draw over a `DontCare` load, a pass with a
//! second attachment before it, a load and a store with no draw, and a pass that never begins its
//! rendering, each with the runtime's own draws it counts (`Metrics::ycbcr_load_draws`,
//! `Metrics::ycbcr_store_draws`) and the one image of floats the texture keeps
//! (`Gauges::ycbcr_float_images`), whose bytes are the device's `RGBA16Float` image's of its size
//! (`Gauges::ycbcr_float_image_bytes`); a texture of Metal's unknown usage renders too; and once a
//! texture made later took the texture's index, a pass into it is refused
//! (`YCbCrPlanesGap::Displaced`). Every clear and draw writes values on a code's grid, so the
//! device's conversion stores exactly the code (`PrecisionNote::DeviceColorConversion`, which the
//! pass carries, is about the ties). A load and a store with no draw keep every code of each
//! plane, and a pass cleared to 0.5 that blends one and one of a quarter of a `half`'s unit, and
//! of two units, stores what 16-bit floats in the pass give, as Metal's are: Metal's codes but at
//! 0.5, a tie the device may store as 127. A pass's image of floats holds the nearest-even `half`
//! of each value a draw, a clear or a load writes there, read back by a blit and held bit for bit
//! to a reference worked in `f64` over a table of the `half`'s edges. A target a pass loads beside
//! such a texture keeps its texels, by the layouts its barriers name. No such texture holds a
//! handle of the device in its planes or its images. A draw that reads the texture its pass renders
//! reads what the planes held before the pass, behind a barrier of buffers and textures too, and is
//! refused behind one that orders what the pass rendered. The tests run under the layer, its
//! synchronization validation where the job turns it on.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{each_device, fill, finished, ran, shared_event};
    use crate::tests::compute::on_device::{step as adding, words, WORDS};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, state, vertices, Buffers, CONSTEXPR,
    };
    use crate::tests::layouts::{followed, named, submitted, Ordered, Recording};
    use crate::tests::linear_planes::on_device::BARRIERS;
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        AttachmentReadCause, Buffer, BufferLayout, ClearColor, ColorAttachmentDescriptor,
        CommandBufferError, CommandQueue, Device, DispatchType, DrawKind, Error,
        FunctionDescriptor, Gap, IndexClass, LoadAction, MemoryClass, PixelFormat, PrimitiveType,
        Refusal, Region, RenderCommandEncoder, RenderPassDescriptor, RenderPipelineDescriptor,
        RenderPipelineState, ScissorRect, StageSource, StorageMode, StoreAction, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage, YCbCrMatrix, YCbCrPlanesGap,
        YCbCrRange,
    };
    use ash::vk;
    use metal2vulkan::metal::BlendFactor;
    use metal2vulkan::pipeline::PrecisionNote;
    use metal2vulkan_devtools::engine_dir;
    use std::sync::atomic::Ordering;

    /// The textures' side: past one 32-pixel step of a render area's rounding.
    const SIDE: u32 = 64;
    /// Each plane's rows' pitch, and the chroma plane's offset.
    const PITCH: u64 = 256;
    const CHROMA: u64 = PITCH * SIDE as u64;

    /// A Shared buffer of both planes, at the start of a block of its own.
    pub(crate) fn surface(name: &str, device: &Device) -> Buffer {
        let len = CHROMA + PITCH * u64::from(SIDE);
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
        (device.new_buffer(block.id, 0, len, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
    }

    /// A texture of `pf` and `usage` over `surface`'s two planes at index `at`.
    pub(crate) fn planes(
        surface: &Buffer,
        pf: PixelFormat,
        usage: TextureUsage,
        at: u32,
    ) -> Result<Texture, Error> {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
        d.usage = usage;
        let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt709);
        surface.new_ycbcr_texture(&d, Some(at), [(0, PITCH), (CHROMA, PITCH)], conversion)
    }

    /// A pass that clears `texture`, attachment 0, and stores it.
    pub(crate) fn cleared(texture: &Texture) -> RenderPassDescriptor {
        let mut pass = RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(texture.clone());
        color.load_action = LoadAction::Clear;
        color.store_action = StoreAction::Store;
        pass
    }

    /// A colour of `codes`, red, green and blue, each on its code's grid, opaque.
    fn color([r, g, b]: [u8; 3]) -> ClearColor {
        let value = |code: u8| f64::from(code) / 255.0;
        ClearColor::new(value(r), value(g), value(b), 1.0)
    }

    /// Each texel's codes, red, green and blue, in `surface`'s planes: the chroma plane's second
    /// byte, the luma plane's byte and the chroma plane's first byte, by row.
    fn codes(surface: &Buffer) -> Vec<[u8; 3]> {
        let bytes = surface
            .contents()
            .expect("a Shared buffer's bytes")
            .as_ptr();
        let len = (CHROMA + PITCH * u64::from(SIDE)) as usize;
        // SAFETY: the buffer is Shared, `len` bytes long, and no GPU work runs on it.
        let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
        let (pitch, chroma) = (PITCH as usize, CHROMA as usize);
        (0..SIDE as usize)
            .flat_map(|y| (0..SIDE as usize).map(move |x| (x, y)))
            .map(|(x, y)| {
                let pair = chroma + y * pitch + 2 * x;
                [bytes[pair + 1], bytes[y * pitch + x], bytes[pair]]
            })
            .collect()
    }

    /// The codes `texel(x, y)` gives each texel, by row.
    fn want(texel: impl Fn(u32, u32) -> [u8; 3]) -> Vec<[u8; 3]> {
        (0..SIDE)
            .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
            .map(|(x, y)| texel(x, y))
            .collect()
    }

    /// `want` against `got`, naming the first texel that differs.
    fn check(name: &str, what: &str, got: &[[u8; 3]], want: &[[u8; 3]]) {
        let first = (got.iter().zip(want)).position(|(g, w)| g != w);
        if let Some(at) = first {
            let (x, y) = (at as u32 % SIDE, at as u32 / SIDE);
            panic!(
                "{name}: {what}: texel ({x}, {y}) holds {:?}, not {:?}",
                got[at], want[at]
            );
        }
    }

    /// Where byte `at` of a 4:2:0 surface `width` texels wide lies, its luma plane at byte 0 and
    /// its chroma plane at `chroma`, both rows [`PITCH`] apart: the plane and row, then the luma
    /// texel, or the chroma pair and its channel (Cb first, as the planes hold them), or the byte
    /// past the row's `width` bytes of texels.
    fn place_420(at: usize, chroma: u64, width: u32) -> String {
        let at = at as u64;
        let (plane, offset) = match at < chroma {
            true => ("luma", at),
            false => ("chroma", at - chroma),
        };
        let (row, column) = (offset / PITCH, offset % PITCH);
        match (plane, column < u64::from(width)) {
            (_, false) => format!("{plane} row {row}, byte {column} past its texels"),
            ("luma", true) => format!("luma row {row}, texel {column}, Y"),
            _ => {
                let channel = ["Cb", "Cr"][(column % 2) as usize];
                format!("chroma row {row}, pair {}, {channel}", column / 2)
            }
        }
    }

    /// Every byte of `got` that is not `want`'s, each with its place in a 4:2:0 surface `width`
    /// texels wide whose chroma plane is at `chroma` ([`place_420`]) and the note `note` gives
    /// it, one a line.
    fn wrong_420(
        got: &[u8],
        want: &[u8],
        (chroma, width): (u64, u32),
        note: impl Fn(usize) -> &'static str,
    ) -> Vec<String> {
        (got.iter().zip(want).enumerate())
            .filter(|&(_, (byte, code))| byte != code)
            .map(|(at, (byte, code))| {
                let place = place_420(at, chroma, width);
                format!(
                    "byte {at} ({place}) holds {byte}, expected {code}{}",
                    note(at)
                )
            })
            .collect()
    }

    /// The runtime's own draws of two-plane RGB attachments so far, loads and stores.
    fn own_draws(device: &Device) -> [u64; 2] {
        let m = device.counters().metrics();
        [m.ycbcr_load_draws, m.ycbcr_store_draws]
    }

    /// The pass `pass` on `device`, through `queue`'s command buffer, its encoder given to `draw`
    /// before it ends, run to its completion; the runtime's own draws it made, loads and stores.
    /// A pass that stores records its end barrier (`Metrics::pass_home_barriers`), which orders
    /// what the pass rendered into its image of floats before the store's draws read it (one for
    /// `RGB8_444_2P`, two for `RGB8_420_2P`: luma, then chroma), on a device with unified image
    /// layouts too, where nothing moves home. A pass that loads records a barrier after each load
    /// draw, which orders the draw's writes before the rendering (`Metrics::other_barriers`). One
    /// that stores leaves its planes for a barrier of every write of memory, and one that does not
    /// may leave nothing past its end barrier.
    fn run(
        name: &str,
        device: &Device,
        queue: &crate::CommandQueue,
        pass: &RenderPassDescriptor,
        draw: impl FnOnce(&mut RenderCommandEncoder),
    ) -> [u64; 2] {
        let before = own_draws(device);
        let ended = || device.counters().metrics().pass_home_barriers;
        let ended_before = ended();
        let dispatched = || device.counters().metrics().ycbcr_store_dispatches;
        let dispatched_before = dispatched();
        let others_before = others(device);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(pass))
            .unwrap_or_else(|error| panic!("{name}: the pass: {error}"));
        draw(&mut encoder);
        encoder.end_encoding();
        let ordered = command_buffer.orders_memory();
        ran(name, &command_buffer);
        let after = own_draws(device);
        let (loads, stores) = (after[0] - before[0], after[1] - before[1]);
        assert!(
            stores == 0 || ended() > ended_before,
            "{name}: a pass that stores {stores} times records no end barrier before its store"
        );
        let stored = stores + dispatched() - dispatched_before;
        assert!(
            ordered || stored == 0 && ended() > ended_before,
            "{name}: a pass that stores {stored} times leaves its writes of the planes unnoted"
        );
        assert!(
            others(device) - others_before >= loads,
            "{name}: a pass that loads {loads} times records fewer barriers after its loads"
        );
        [loads, stores]
    }

    /// The barriers `device` recorded of `Metrics::other_barriers`'s cause so far, among them the
    /// one after each of a pass's own renderings into an image of floats before its rendering (a
    /// load's draw, and a stored clear's of its band past the rendering).
    fn others(device: &Device) -> u64 {
        device.counters().metrics().other_barriers
    }

    /// Draws `state` from `vertices`' vertex `first`, three of them.
    fn triangle(
        name: &str,
        encoder: &mut RenderCommandEncoder,
        state: &RenderPipelineState,
        (positions, colors): (&Buffer, &Buffer),
        first: u32,
    ) {
        let drew = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        drew(encoder.set_render_pipeline_state(state));
        drew(encoder.set_vertex_buffer(Some(positions), 0, 0));
        drew(encoder.set_vertex_buffer(Some(colors), 0, 1));
        drew(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
    }

    /// `d` blending its colour attachment 0 by one and one, added.
    fn one_and_one(d: &RenderPipelineDescriptor) -> RenderPipelineDescriptor {
        let mut blended = d.clone();
        if let Some(a) = blended.color_attachments[0].as_mut() {
            a.blending_enabled = true;
            a.source_rgb_blend_factor = BlendFactor::One;
            a.destination_rgb_blend_factor = BlendFactor::One;
            a.source_alpha_blend_factor = BlendFactor::One;
            a.destination_alpha_blend_factor = BlendFactor::One;
        }
        blended
    }

    /// An `RGBA8Unorm` render target of the textures' size, Shared, a pass's attachment 0 beside
    /// an `RGB8_444_2P` attachment 1, whose clear begins the pass's rendering.
    fn beside(name: &str, device: &Device) -> Texture {
        let mut other =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        other.usage = TextureUsage::RENDER_TARGET;
        other.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&other))
            .unwrap_or_else(|error| panic!("{name}: a second target: {error}"))
    }

    /// Whether `pass` carries the device's colour conversion note.
    fn converts(pass: &RenderPassDescriptor) -> bool {
        (pass.precision_notes().into_iter()).any(|n| n == PrecisionNote::DeviceColorConversion)
    }

    /// An `RGB8_444_2P` texture renders through its image of floats in each form a pass takes it,
    /// as the module's docs list, its planes holding the codes each pass leaves, and the counts
    /// of the runtime's own draws and the one image the texture keeps as they state.
    #[test]
    fn every_device_renders_an_rgb8_444_2p_texture_through_its_image_of_floats() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGB84442P);
        let blended = one_and_one(&d);
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 2))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let texture = planes(&surface, PixelFormat::RGB84442P, usage, first)
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let floats = || {
                let g = device.counters().gauges();
                (g.ycbcr_float_images, g.ycbcr_float_image_bytes)
            };
            let (images, _) = floats();
            // Every device blends the image's format, as Vulkan requires.
            let blend = state(name, &device, &blended);
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let vertices = (&positions, &colors);
            let queue = (device.new_command_queue(4)).expect("a queue");
            let top = |y: u32| y < SIDE / 2;

            // A clear, stored: the pass's image of floats made at its begin, the store counted.
            let base = [204, 102, 51];
            let mut pass = cleared(&texture);
            pass.color_attachments[0].clear_color = color(base);
            assert!(converts(&pass), "{name}: a stored pass's note");
            assert_eq!(
                floats().0,
                images,
                "{name}: no image of floats before a pass"
            );
            let own = run(name, &device, &queue, &pass, |_| {});
            assert_eq!(own, [0, 1], "{name}: a clear's own draws, loads and stores");
            let (made, bytes) = floats();
            assert_eq!(made, images + 1, "{name}: one image of floats");
            // The image is the device's `RGBA16Float` image of the texture's size, 8 bytes a
            // texel and whatever the device lays past them.
            let mut halves =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA16Float, SIDE, SIDE);
            halves.usage = usage;
            halves.storage_mode = StorageMode::Private;
            let (halves, _) = (device.image_bytes(&halves))
                .unwrap_or_else(|error| panic!("{name}: an RGBA16Float image's bytes: {error}"));
            assert!(
                halves >= u64::from(SIDE * SIDE) * 8,
                "{name}: {halves} bytes"
            );
            assert_eq!(
                bytes, halves,
                "{name}: the image of floats' bytes, an RGBA16Float image's"
            );
            check(name, "a clear", &codes(&surface), &want(|_, _| base));

            // A draw over the planes loaded: the top half green.
            let green = [0, 255, 0];
            let mut pass = cleared(&texture);
            pass.color_attachments[0].load_action = LoadAction::Load;
            let own = run(name, &device, &queue, &pass, |encoder| {
                triangle(name, encoder, &state, vertices, 0)
            });
            assert_eq!(own, [1, 1], "{name}: a loaded draw's own draws");
            let drawn = |_: u32, y: u32| if top(y) { green } else { base };
            check(name, "a draw", &codes(&surface), &want(drawn));

            // A blend of one and one of blue over the whole: past 1.0, the store clamps it.
            run(name, &device, &queue, &pass, |encoder| {
                triangle(name, encoder, &blend, vertices, 3)
            });
            let blue = |[r, g, _]: [u8; 3]| [r, g, 255];
            check(
                name,
                "a blend",
                &codes(&surface),
                &want(|x, y| blue(drawn(x, y))),
            );
            let before = codes(&surface);

            // A clear of a render area of 20 x 20 pixels: its rounding, 32 x 32, cleared, the
            // planes past it kept.
            let small = [10, 20, 30];
            let mut pass = cleared(&texture);
            pass.color_attachments[0].clear_color = color(small);
            (pass.render_target_width, pass.render_target_height) = (20, 20);
            run(name, &device, &queue, &pass, |_| {});
            let at = |x: u32, y: u32| before[(y * SIDE + x) as usize];
            let area = |x: u32, y: u32| if x < 32 && y < 32 { small } else { at(x, y) };
            check(name, "a smaller area", &codes(&surface), &want(area));

            // A draw over a `DontCare` load: the whole blue.
            let mut pass = cleared(&texture);
            pass.color_attachments[0].load_action = LoadAction::DontCare;
            let own = run(name, &device, &queue, &pass, |encoder| {
                triangle(name, encoder, &state, vertices, 3)
            });
            assert_eq!(own, [0, 1], "{name}: a DontCare draw's own draws");
            check(
                name,
                "a DontCare draw",
                &codes(&surface),
                &want(|_, _| [0, 0, 255]),
            );

            // A `DontCare` store: no store.
            let mut pass = cleared(&texture);
            pass.color_attachments[0].store_action = StoreAction::DontCare;
            pass.color_attachments[0].load_action = LoadAction::Load;
            assert!(!converts(&pass), "{name}: an unstored pass's note");
            pass.color_attachments[0].load_action = LoadAction::Clear;
            let own = run(name, &device, &queue, &pass, |_| {});
            assert_eq!(own, [0, 0], "{name}: an unstored clear's own draws");

            // A second attachment before it: both cleared.
            let other = beside(name, &device);
            let second = [40, 50, 60];
            let mut pass = cleared(&other);
            pass.color_attachments[0].clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
            let c = &mut pass.color_attachments[1];
            c.texture = Some(texture.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            c.clear_color = color(second);
            run(name, &device, &queue, &pass, |_| {});
            check(
                name,
                "beside a second",
                &codes(&surface),
                &want(|_, _| second),
            );
            let row = SIDE as usize * 4;
            let mut red = vec![0u8; row * SIDE as usize];
            let len = red.len() as u64;
            let region = crate::Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            (other.get_bytes(&mut red, row as u64, len, region, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: the second's bytes: {error}"));
            let all_red = red.chunks(4).all(|texel| texel == [255, 0, 0, 255]);
            assert!(all_red, "{name}: the second attachment");

            // A load and a store with no draw, the rendering begun by the second's clear: the
            // planes' codes through the floats and back, as they were.
            pass.color_attachments[1].load_action = LoadAction::Load;
            let own = run(name, &device, &queue, &pass, |_| {});
            assert_eq!(own, [1, 1], "{name}: a load and store's own draws");
            check(
                name,
                "a load and a store",
                &codes(&surface),
                &want(|_, _| second),
            );

            // A load and a store of no rendering: the load drawn, no store.
            let mut pass = cleared(&texture);
            pass.color_attachments[0].load_action = LoadAction::Load;
            let own = run(name, &device, &queue, &pass, |_| {});
            assert_eq!(own, [1, 0], "{name}: an unbegun pass's own draws");
            check(
                name,
                "an unbegun pass",
                &codes(&surface),
                &want(|_, _| second),
            );
            assert_eq!(floats(), (made, bytes), "{name}: still one image of floats");

            // Of Metal's unknown usage, over planes of its own, it renders too.
            let surface = self::surface(name, &device);
            let unknown = planes(
                &surface,
                PixelFormat::RGB84442P,
                TextureUsage::empty(),
                first + 1,
            )
            .unwrap_or_else(|error| panic!("{name}: unknown usage: {error}"));
            let mut pass = cleared(&unknown);
            pass.color_attachments[0].clear_color = color(base);
            run(name, &device, &queue, &pass, |_| {});
            check(name, "unknown usage", &codes(&surface), &want(|_, _| base));

            // A texture made at its index later: the pass is refused.
            let mut later =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            later.usage = TextureUsage::SHADER_READ;
            let _later = (device.new_texture(&later, Some(first)))
                .unwrap_or_else(|error| panic!("{name}: a texture at its index: {error}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let refused = command_buffer.render_command_encoder(&cleared(&texture));
            let refused = refused.map(|encoder| encoder.end_encoding());
            let displaced = matches!(
                refused,
                Err(Error::Unsupported(Gap::YCbCrPlanes {
                    cause: YCbCrPlanesGap::Displaced,
                    ..
                }))
            );
            assert!(displaced, "{name}: displaced: {:?}", refused.err());
            println!(
                "{name}: RGB8_444_2P rendered through one image of floats of {bytes} bytes; \
                 displaced refused"
            );
        });
    }

    /// The draws of [`every_device_holds_an_rgb8_444_2p_pass_in_16_bit_floats`]'s passes.
    const ADDS: [u32; 5] = [0, 1, 8, 64, 256];

    /// Metal's codes for a pass into an `RGB8_444_2P` texture cleared to 0.5 whose draws each
    /// blend one and one of a value over it, for each count of [`ADDS`], every channel of both
    /// planes alike (an Apple M3 Max, macOS 27.0.1): of a quarter of a `half`'s unit at 0.5,
    /// `2^-13`, which a tile of 16-bit floats rounds away at each add and one of 32-bit floats
    /// would keep (129 at 64 adds, 135 at 256); and of two units, `2^-10`, which both keep. 0.5's
    /// code is 128, at a tie between 127 and 128.
    const METAL_ADDS: [(f32, [u8; 5]); 2] = [
        (1.0 / 8192.0, [128; 5]),
        (1.0 / 1024.0, [128, 128, 129, 143, 191]),
    ];

    /// In a pass, an `RGB8_444_2P` texture's values are 16-bit floats, as Metal's tile holds them,
    /// decided by the passes' own codes on every device: every pass of a quarter unit stores what
    /// the clear alone stores, and the passes of two units store Metal's codes past the clear (a
    /// wider image would move the first at 64 and 256 adds, a narrower one would not move the
    /// second). The clear's 0.5 is a tie, whose code Vulkan lets the device take either side of
    /// (3.10.2): 127 or 128; where it is Metal's 128, every pass stores Metal's code. The texture
    /// renders through an image of `RGBA16Float`; the device rounds each blend's sum to it by its
    /// own rule, which Vulkan leaves open, and a quarter of a unit away rounds the same by every
    /// rule but upward. Each pass's codes are printed.
    #[test]
    fn every_device_holds_an_rgb8_444_2p_pass_in_16_bit_floats() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGB84442P);
        let d = one_and_one(&d);
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let texture = planes(&surface, PixelFormat::RGB84442P, usage, first)
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let queue = (device.new_command_queue(4)).expect("a queue");
            let stored = METAL_ADDS.map(|(add, metal)| {
                let colors = buffers.of(&device, &floats(&[add, add, add, 1.0].repeat(3)));
                let at_counts = ADDS.map(|n| {
                    let mut pass = cleared(&texture);
                    pass.color_attachments[0].clear_color = ClearColor::new(0.5, 0.5, 0.5, 1.0);
                    run(name, &device, &queue, &pass, |encoder| {
                        let drew = |result: Result<(), Error>| {
                            result.unwrap_or_else(|e| panic!("{name}: {n} adds of {add}: {e}"))
                        };
                        drew(encoder.set_render_pipeline_state(&state));
                        drew(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                        drew(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                        for _ in 0..n {
                            drew(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        }
                    });
                    let got = codes(&surface);
                    // Every texel's channels hold one code, which the pass stands for.
                    let code = got[0][0];
                    let what = format!("{n} adds of {add}");
                    check(name, &what, &got, &want(|_, _| [code; 3]));
                    code
                });
                println!(
                    "{name}: RGB8_444_2P cleared to 0.5, adds of {add} at counts {ADDS:?}: \
                     stored {at_counts:?}, Metal {metal:?}"
                );
                (add, at_counts, metal)
            });
            let [(quarter, dropped, metal_dropped), (units, kept, metal_kept)] = stored;
            let tie = dropped[0];
            println!("{name}: 0.5, a tie between codes 127 and 128, stored as {tie}; Metal 128");
            assert!(
                matches!(tie, 127 | 128) && kept[0] == tie,
                "{name}: the clear's 0.5 stored as {tie} and {}",
                kept[0]
            );
            assert_eq!(
                dropped, [tie; 5],
                "{name}: adds of {quarter} at counts {ADDS:?}, each the clear's code"
            );
            assert_eq!(
                kept[1..],
                metal_kept[1..],
                "{name}: adds of {units} at counts {ADDS:?}, past the clear"
            );
            if tie == 128 {
                assert_eq!(
                    (dropped, kept),
                    (metal_dropped, metal_kept),
                    "{name}: Metal's"
                );
            }
        });
    }

    /// A pass that loads an `RGB8_444_2P` texture and stores it with no draw, its rendering begun
    /// by a second attachment's clear, leaves every code of each plane as it was: the load's
    /// 16-bit float of a code `k`, `k / 255` rounded either way, lies under one unit of `2^-11`
    /// from it, under an eighth of a code's step, and the store's conversion to nearest gives
    /// back `k`.
    #[test]
    fn every_device_loads_and_stores_every_code_of_an_rgb8_444_2p_texture() {
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let texture = planes(&surface, PixelFormat::RGB84442P, usage, first)
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            // Every code at 16 texels of each plane, the planes' codes apart at each texel.
            let texel = |x: u32, y: u32| {
                let at = y * SIDE + x;
                [at, at + 85, at + 170].map(|code| (code % 256) as u8)
            };
            let bytes = (surface.contents()).expect("a Shared buffer's bytes");
            for (x, y) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y))) {
                let [r, g, b] = texel(x, y);
                let (row, x) = (u64::from(y) * PITCH, u64::from(x));
                for (at, code) in [
                    (row + x, g),
                    (CHROMA + row + 2 * x, b),
                    (CHROMA + row + 2 * x + 1, r),
                ] {
                    // SAFETY: the byte lies in the Shared buffer, which no GPU work uses.
                    unsafe { bytes.as_ptr().add(at as usize).write(code) };
                }
            }
            let other = beside(name, &device);
            let mut pass = cleared(&other);
            let c = &mut pass.color_attachments[1];
            c.texture = Some(texture.clone());
            c.load_action = LoadAction::Load;
            c.store_action = StoreAction::Store;
            let queue = (device.new_command_queue(4)).expect("a queue");
            let own = run(name, &device, &queue, &pass, |_| {});
            assert_eq!(own, [1, 1], "{name}: a load and store's own draws");
            check(name, "every code", &codes(&surface), &want(texel));
            println!("{name}: RGB8_444_2P loaded and stored every code of each plane as it was");
        });
    }

    /// A target a pass loads beside an `RGB8_444_2P` attachment keeps its texels: the pass's first
    /// barrier, which such a pass records at its begin, before the runtime's own draw or clear of
    /// the image of floats (`render_encoder::begin`), moves the target from its home layout, never
    /// from the undefined one, which would drop them, and the rendering names it in the layout that
    /// barrier left it in. The two-plane attachment is loaded, beside a target of its size, then
    /// cleared and stored past a smaller target, which cuts the rendering. A device without unified
    /// image layouts moves the target each time; the others never do.
    #[test]
    fn every_device_keeps_the_texels_a_pass_loads_beside_a_two_plane_attachment() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let handle = device.core().device.handle();
            let home = (device.core()).home(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let texture = planes(&surface, PixelFormat::RGB84442P, usage, first)
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let queue = (device.new_command_queue(4)).expect("a queue");
            run(name, &device, &queue, &cleared(&texture), |_| {});
            for (what, side, load, own) in [
                ("beside a load", SIDE, LoadAction::Load, [1, 1]),
                ("beside a wider clear", SIDE - 24, LoadAction::Clear, [0, 1]),
            ] {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    side,
                    side,
                );
                d.usage = usage;
                d.storage_mode = StorageMode::Shared;
                let target = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the target: {error}"));
                let texel = [51, 102, 204];
                let mut pass = cleared(&target);
                pass.color_attachments[0].clear_color = color(texel);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the target's clear: {error}"))
                    .end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                let kept = named(handle, target.image()).len();
                pass.color_attachments[0].load_action = LoadAction::Load;
                let c = &mut pass.color_attachments[1];
                c.texture = Some(texture.clone());
                c.load_action = load;
                c.store_action = StoreAction::Store;
                if load == LoadAction::Load {
                    // A third attachment's clear begins the rendering, which loads alone do not.
                    let cleared = cleared(&beside(name, &device));
                    pass.color_attachments[2] = cleared.color_attachments[0].clone();
                }
                let others_before = others(&device);
                let drawn = run(name, &device, &queue, &pass, |_| {});
                assert_eq!(drawn, own, "{name}: {what}: own draws, loads and stores");
                assert!(
                    others(&device) > others_before,
                    "{name}: {what}: no barrier after a draw or a clear of the image of floats"
                );
                let (moves, broken) = followed(&named(handle, target.image()), kept);
                println!("{name}: {what}: {moves} moves of the target, {broken:?}");
                assert_eq!(
                    moves > 0,
                    home != vk::ImageLayout::GENERAL,
                    "{name}: {what}: {moves} moves of a target at home in layout {}",
                    home.as_raw()
                );
                assert!(broken.is_empty(), "{name}: {what}: {broken:?}");
                let row = 4 * u64::from(side);
                let mut bytes = vec![0; (row * u64::from(side)) as usize];
                let len = bytes.len() as u64;
                let region = Region {
                    origin: [0; 3],
                    size: [side, side, 1],
                };
                (target.get_bytes(&mut bytes, row, len, region, 0, 0))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                let [r, g, b] = texel;
                assert!(
                    bytes.chunks(4).all(|got| got == [r, g, b, 255]),
                    "{name}: {what}: the target's texels, from {:?}",
                    &bytes[..4]
                );
            }
        });
    }

    /// A draw that reads the `RGB8_444_2P` texture its pass renders, over a quarter of the rows,
    /// after a white draw over another, reads the colour the planes held before the pass, with no
    /// barrier between them or one that orders nothing the pass rendered ([`BARRIERS`]), and is
    /// refused behind any other.
    #[test]
    fn every_device_reads_two_planes_its_pass_renders_as_they_were_before_it() {
        const HELD: [u8; 3] = [51, 102, 204];
        const QUARTER: u32 = SIDE / 4;
        let library = examples();
        let pf = PixelFormat::RGB84442P;
        let drawing = descriptor(&library, "colored_fragment", pf);
        let reading = descriptor(&library, "first_level_fragment", pf);
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            for (class, at) in [(IndexClass::Texture, first), (IndexClass::Sampler, 1)] {
                (device.grant_indices(class, at, 4))
                    .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            }
            let surface = surface(name, &device);
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let texture = planes(&surface, pf, usage, first)
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let queue = (device.new_command_queue(4)).expect("a queue");
            let [drawing, reading] = [(&drawing, vec![]), (&reading, vec![CONSTEXPR])].map(
                |(d, samplers): (_, Vec<u32>)| {
                    (device.new_render_pipeline_state(d, |_| Ok(samplers.clone())))
                        .unwrap_or_else(|error| panic!("{name}: a pipeline: {error}"))
                },
            );
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            for (at, (barrier, late)) in BARRIERS.into_iter().enumerate() {
                let mut pass = cleared(&texture);
                pass.color_attachments[0].clear_color = color(HELD);
                run(name, &device, &queue, &pass, |_| {});
                pass.color_attachments[0].load_action = LoadAction::Load;
                let mut refused = false;
                run(name, &device, &queue, &pass, |encoder| {
                    let rows = |quarter: u32| ScissorRect {
                        x: 0,
                        y: u64::from(quarter * QUARTER),
                        width: u64::from(SIDE),
                        height: u64::from(QUARTER),
                    };
                    encoder.set_scissor_rect(rows(0));
                    triangle(name, encoder, &drawing, (&positions, &colors), 6);
                    barrier(encoder, &texture)
                        .unwrap_or_else(|error| panic!("{name}: barrier {at}: {error}"));
                    encoder.set_scissor_rect(rows(1));
                    let drew = (encoder.set_render_pipeline_state(&reading))
                        .and_then(|()| encoder.set_fragment_texture(Some(&texture), 0))
                        .and_then(|()| {
                            encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0)
                        });
                    refused = match drew {
                        Ok(()) => false,
                        Err(Error::Unsupported(Gap::Draw {
                            kind: DrawKind::AttachmentRead { cause },
                        })) => cause == AttachmentReadCause::StoredPlane,
                        Err(error) => panic!("{name}: barrier {at}: {error}"),
                    };
                });
                assert_eq!(refused, late, "{name}: barrier {at}");
                let want = want(|_, y| match y / QUARTER {
                    0 => [255; 3],
                    _ => HELD,
                });
                check(name, &format!("barrier {at}"), &codes(&surface), &want);
            }
        });
    }

    /// A texture over a surface's two planes holds its second plane, the buffer an image of it in
    /// place lies over, and its image of floats once a pass made it, with no handle of the device:
    /// with a command buffer held at an event wait that keeps such textures, a two-plane RGB one
    /// that a pass rendered and one of the format with an alpha plane, the device's handles are the
    /// test's two, the device and the event. The event then goes unsignalled, and with the test's
    /// last handle the device is torn down, which ends the command buffer.
    #[test]
    fn every_device_counts_no_handle_in_a_texture_over_two_planes() {
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 2))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let surfaces = [surface(name, &device), surface(name, &device)];
            let [rgb, alpha] = [
                (PixelFormat::RGB84442P, &surfaces[0], first),
                (PixelFormat::RGB10A82PXR10, &surfaces[1], first + 1),
            ]
            .map(|(pf, surface, at)| {
                planes(surface, pf, usage, at)
                    .unwrap_or_else(|error| panic!("{name}: {pf:?}: {error}"))
            });
            let queue = device.new_command_queue(4).expect("a queue");
            run(name, &device, &queue, &cleared(&rgb), |_| {});
            assert_eq!(
                device.counters().gauges().ycbcr_float_images,
                1,
                "{name}: the image of floats"
            );
            let event = shared_event(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            fill(&command_buffer, &surfaces[0], 1);
            (command_buffer.keep_for_test(&[&rgb, &alpha], &[])).expect("kept");
            command_buffer.commit().expect("a commit");
            drop((rgb, alpha, surfaces, queue));
            assert_eq!(
                device.handles(),
                2,
                "{name}: the test's device and event, and nothing the textures hold"
            );
            drop((event, device));
            finished(name, &command_buffer);
            assert_eq!(
                command_buffer.error(),
                Some(CommandBufferError::NotRun),
                "{name}: ended by the teardown"
            );
        });
    }

    /// A pass that loads a two-plane attachment and cannot bind set 2, the device out of memory for
    /// its pool, gives no encoder and leaves the barrier owed before it owed still: of two kernels
    /// that each step the same buffer, one before the pass and one after it, the second waits for
    /// the first, by a barrier between the two dispatches of the command buffer, and steps what
    /// the first wrote.
    #[test]
    fn every_device_keeps_the_barrier_owed_before_a_pass_that_cannot_bind_its_planes() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let texture = planes(&surface, PixelFormat::RGB84442P, usage, first)
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let queue = (device.new_command_queue(4)).expect("a queue");
            run(name, &device, &queue, &cleared(&texture), |_| {});
            let mut pass = cleared(&texture);
            pass.color_attachments[0].load_action = LoadAction::Load;

            let state = adding(&device);
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let length = (WORDS * 4) as u64;
            let stepped = (device.new_buffer(block.id, 0, length, None)).expect("a buffer");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            blit.fill_buffer(&stepped, 0..length, 0).expect("a fill");
            blit.end_encoding();
            let dispatch = || {
                let mut compute = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                compute.set_compute_pipeline_state(&state).expect("a state");
                compute.set_buffer(Some(&stepped), 0, 0).expect("a buffer");
                (compute.dispatch_threadgroups([4, 1, 1], [16, 1, 1])).expect("a dispatch");
                compute.end_encoding();
            };
            dispatch();
            device
                .core()
                .stands
                .fail_plane_binds
                .store(1, Ordering::Relaxed);
            let refused = command_buffer.render_command_encoder(&pass).err();
            assert!(
                matches!(refused, Some(Error::Vulkan { .. })),
                "{name}: the pass with no set 2: {refused:?}"
            );
            assert_eq!(
                device
                    .core()
                    .stands
                    .fail_plane_binds
                    .load(Ordering::Relaxed),
                0,
                "{name}: the bind failed"
            );
            dispatch();
            ran(name, &command_buffer);
            assert!(
                words(&stepped).iter().all(|&word| word == 3),
                "{name}: two steps of zero, x * 2 + 1 each"
            );
            let submitted = submitted(device.core().device.handle());
            let between = (submitted.iter()).find_map(|order| {
                let at = |c: &Ordered| *c == Ordered::Dispatch;
                let (first, last) = (order.iter().position(at)?, order.iter().rposition(at)?);
                (first < last).then(|| order[first..last].contains(&Ordered::Barrier))
            });
            println!("{name}: a barrier between the two dispatches: {between:?}");
            assert_eq!(between, Some(true), "{name}: {submitted:?}");
        });
    }

    /// A 4:2:0 target over an 8 x 4 surface, its rows padded. The two arrays of chroma
    /// pairs are the codes Metal stores over a `420f` surface of the ramp below (an Apple M3
    /// Max, macOS 27.0.1: the conformance cases `ycbcr-plane-targets-420-draw` and
    /// `-420-load-beside-444`). A draw covers a 3 x 2 scissor starting at (1, 1), so some
    /// 2 x 2 groups mix the draw's blue and the colour loaded. A sibling's clear begins
    /// a rendering with no draw, which still resamples the chroma. Without even that
    /// clear the planes keep their original codes.
    #[test]
    fn every_device_renders_into_an_rgb8_420_2p_texture() {
        let library = examples();
        let pf = PixelFormat::RGB84202P;
        let d = descriptor(&library, "colored_fragment", pf);
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let index = IndexClass::Texture.range().start;
            let _grant = device
                .grant_indices(IndexClass::Texture, index, 2)
                .expect("a grant");
            let surface = surface(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut td = TextureDescriptor::new(TextureType::Type2D, pf, 8, 4);
            // A camera surface can request shader writes as well, without requesting reads.
            td.usage = TextureUsage::SHADER_WRITE
                | TextureUsage::RENDER_TARGET
                | TextureUsage::PIXEL_FORMAT_VIEW;
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let texture = surface
                .new_ycbcr_texture(&td, Some(index), [(0, PITCH), (CHROMA, PITCH)], conversion)
                .unwrap_or_else(|e| panic!("{name}: {pf:?} target: {e}"));
            assert_eq!(texture.descriptor().usage, td.usage);
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let (pitch, chroma) = (PITCH as usize, CHROMA as usize);
            let len = chroma + 3 * pitch;
            let ptr = surface.contents().expect("Shared bytes").as_ptr();
            let mut original = vec![0xee; len];
            for y in 0..4 {
                for x in 0..8 {
                    original[y * pitch + x] = (20 + 8 * x + 3 * y) as u8;
                }
            }
            for y in 0..2 {
                for x in 0..4 {
                    let at = chroma + y * pitch + 2 * x;
                    original[at] = (16 + 32 * x + 64 * y) as u8;
                    original[at + 1] = (224 - 48 * x - 32 * y) as u8;
                }
            }
            let reset = || {
                // SAFETY: the Shared buffer holds two SIDE-row planes. No work is in flight.
                unsafe { std::ptr::copy_nonoverlapping(original.as_ptr(), ptr, len) };
            };
            let check = |what: &str, luma: &dyn Fn(usize, usize) -> u8, pairs: [[u8; 2]; 8]| {
                // SAFETY: as above, after the pass completed.
                let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
                let mut want = vec![0xee; len];
                for y in 0..4 {
                    for x in 0..8 {
                        want[y * pitch + x] = luma(x, y);
                    }
                }
                for (i, pair) in pairs.iter().enumerate() {
                    let at = chroma + i / 4 * pitch + i % 4 * 2;
                    want[at..at + 2].copy_from_slice(pair);
                }
                // Every byte, padding too, exactly: the blue draw's two half-code means,
                // 151.5 and 183.5, store 152 and 184, the four codes' sum rounded half up. Each
                // wrong byte is named before the panic, so a failure shows its whole extent.
                let wrong = wrong_420(bytes, &want, (CHROMA, 8), |_| "");
                assert!(
                    wrong.is_empty(),
                    "{name}: {what}: {} of {len} bytes wrong:\n{}",
                    wrong.len(),
                    wrong.join("\n")
                );
            };
            reset();
            let mut pass = cleared(&texture);
            pass.color_attachments[0].clear_color = color([204, 102, 51]);
            assert!(converts(&pass), "{name}: a stored pass's note");
            assert_eq!(run(name, &device, &queue, &pass, |_| {}), [0, 2]);
            check("clear", &|_, _| 102, [[51, 204]; 8]);

            reset();
            pass.color_attachments[0].load_action = LoadAction::Load;
            assert_eq!(run(name, &device, &queue, &pass, |_| {}), [1, 0]);
            // SAFETY: the pass is complete and the buffer is Shared.
            assert_eq!(unsafe { std::slice::from_raw_parts(ptr, len) }, original);

            let own = run(name, &device, &queue, &pass, |encoder| {
                encoder.set_scissor_rect(crate::ScissorRect {
                    x: 1,
                    y: 1,
                    width: 3,
                    height: 2,
                });
                triangle(name, encoder, &state, (&positions, &colors), 3);
            });
            assert_eq!(own, [1, 2]);
            let ramp = |x, y| original[y * pitch + x];
            let drawn = |x, y| {
                if (1..4).contains(&x) && (1..3).contains(&y) {
                    0
                } else {
                    ramp(x, y)
                }
            };
            check(
                "blue",
                &drawn,
                [
                    [82, 163],
                    [152, 88],
                    [88, 124],
                    [116, 82],
                    [122, 143],
                    [184, 72],
                    [136, 100],
                    [164, 58],
                ],
            );

            reset();
            // A single pass can hold both kinds of attachment.
            let full = self::surface(name, &device);
            let other = planes(
                &full,
                PixelFormat::RGB84442P,
                TextureUsage::RENDER_TARGET,
                index + 1,
            )
            .expect("a 4:4:4 target");
            let mut initial = cleared(&other);
            initial.color_attachments[0].clear_color = color([7, 8, 9]);
            assert_eq!(run(name, &device, &queue, &initial, |_| {}), [0, 1]);
            let sibling = &mut pass.color_attachments[1];
            sibling.texture = Some(other);
            sibling.load_action = LoadAction::Clear;
            sibling.clear_color = color([90, 100, 110]);
            sibling.store_action = StoreAction::Store;
            let before = others(&device);
            assert_eq!(run(name, &device, &queue, &pass, |_| {}), [1, 3]);
            // The load's draw and the 4:4:4 clear of its band past the 8 x 4 rendering, each
            // before the rendering, each with its barrier, under unified image layouts too.
            assert!(
                others(&device) - before >= 2,
                "{name}: a load and a wider clear record fewer than two barriers"
            );
            let loaded = [
                [28, 214],
                [56, 172],
                [88, 124],
                [116, 82],
                [76, 190],
                [104, 148],
                [136, 100],
                [164, 58],
            ];
            check("load", &ramp, loaded);
            // The 4:4:4 clear reaches its own 32 x 32 band beside the 8 x 4 target.
            self::check(
                name,
                "sibling",
                &codes(&full),
                &want(|x, y| {
                    if x < 32 && y < 32 {
                        [90, 100, 110]
                    } else {
                        [7, 8, 9]
                    }
                }),
            );

            // And in the other direction, a 3 x 3 sibling leaves the 4:2:0 store's
            // whole 8 x 4 band. On an Apple M3 Max both the clear and the resampling after
            // a load reach that band, even where the rendering has no fragments (the
            // conformance cases `ycbcr-plane-targets-420-clear-beside-small` and
            // `-420-load-beside-small`).
            let mut small =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 3, 3);
            small.usage = TextureUsage::RENDER_TARGET;
            small.storage_mode = StorageMode::Shared;
            pass.color_attachments[1].texture =
                Some(device.new_texture_for_views(&small).expect("sibling"));
            reset();
            pass.color_attachments[0].load_action = LoadAction::Clear;
            let before = others(&device);
            assert_eq!(run(name, &device, &queue, &pass, |_| {}), [0, 2]);
            // The 4:2:0 clear of its 8 x 4 band past the 3 x 3 rendering, with its barrier.
            assert!(
                others(&device) > before,
                "{name}: a wider clear records no barrier before the rendering"
            );
            check("clipped clear", &|_, _| 102, [[51, 204]; 8]);
            reset();
            pass.color_attachments[0].load_action = LoadAction::Load;
            assert_eq!(run(name, &device, &queue, &pass, |_| {}), [1, 2]);
            check("clipped load", &ramp, loaded);
        });
    }

    /// A pass that loads an `RGB8_420_2P` texture and stores it with no draw, its rendering begun
    /// by a second attachment's clear, stores what a read of the texture predicts, at 8 x 4 and
    /// at 6 x 6, whose chroma plane is 3 pairs a side: each luma code as it was, each chroma pair
    /// the mean of what a read (`bind::ycbcr_convert`: the 9, 3, 3 and 1 filter of the four
    /// nearest pairs, the last pair standing for the one past the plane's edge) answers at the
    /// texels of the pair's 2 x 2 group, and the bytes between the rows as they were. So the
    /// load's filter is the read's at every texel, the edges included. Each value is its code over
    /// 255 in a 16-bit float, under an eighth of a step from it: the `half` nearest to it, ties to
    /// even, which the load rounds itself and the test reads back from the texture's image of
    /// floats ([`nearest_half`]). Each pair is the codes' sum
    /// rounded half up, as Metal stores it (`ycbcr-plane-targets-420-sweep`), halfway means
    /// included. Metal makes no such render target of an odd size
    /// (`Refusal::YCbCrTargetExtent`).
    #[test]
    fn every_device_loads_and_stores_an_rgb8_420_2p_texture_as_a_read_of_it_predicts() {
        use crate::tests::chroma_pairs::on_device as reads;
        use crate::tests::draw::on_device::kernel_state;
        use crate::SamplerDescriptor;
        let library = reads::library();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _textures = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: a sampler: {error}"));
            let read = kernel_state(&device, &library, "fpv_swz_read");
            let queue = (device.new_command_queue(4)).expect("a queue");
            let other = beside(name, &device);
            for [width, height] in [[8, 4], [6, 6]] {
                let label = format!("{name}: {width}x{height}");
                let [columns, rows] = [width, height].map(|n: u32| n / 2);
                let chroma = PITCH * u64::from(height);
                let len = (chroma + PITCH * u64::from(rows)) as usize;
                // Byte codes, each a hash of its place; the bytes between the rows 0xee.
                let mut bytes = vec![0xee; len];
                for y in 0..height {
                    for x in 0..width {
                        let at = u64::from(y) * PITCH + u64::from(x);
                        bytes[at as usize] = reads::byte(y * width + x);
                    }
                }
                for y in 0..rows {
                    for x in 0..2 * columns {
                        let at = chroma + u64::from(y) * PITCH + u64::from(x);
                        bytes[at as usize] = reads::byte(0x0100_0000 + y * 2 * columns + x);
                    }
                }
                let surface = reads::buffer_of(&label, &device, MemoryClass::Shared, &bytes);
                let pf = PixelFormat::RGB84202P;
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
                d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                let planes = [(0, PITCH), (chroma, PITCH)];
                let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
                let texture = (surface.new_ycbcr_texture(&d, Some(first), planes, conversion))
                    .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
                // What a read answers at each texel, as codes: red Cr, green Y, blue Cb.
                let at: Vec<[u8; 8]> = (0..height)
                    .flat_map(|y| (0..width).map(move |x| reads::texel_at(x, y)))
                    .collect();
                let texels = reads::run(&label, &device, (&read, &texture, &nearest), &at);
                let code = |value: f32| (f64::from(value) * 255.0).round() as u32;
                let read_at = |x: u32, y: u32| texels[(y * width + x) as usize].map(code);
                let mut pass = cleared(&other);
                let c = &mut pass.color_attachments[1];
                c.texture = Some(texture.clone());
                c.load_action = LoadAction::Load;
                c.store_action = StoreAction::Store;
                let own = run(&label, &device, &queue, &pass, |_| {});
                assert_eq!(own, [1, 2], "{label}: a load and the store's two draws");
                // The image of floats holds what the load drew: each read's code over 255 as the
                // nearest `half` to it (red Cr, green Y, blue Cb), which the load rounds itself.
                let halfs = image_halfs(&label, &device, &queue, &texture);
                for (i, texel) in halfs.iter().enumerate() {
                    let (x, y) = (i as u32 % width, i as u32 / width);
                    let what = format!("the load at ({x}, {y})");
                    for (lane, &got) in texel.iter().take(3).enumerate() {
                        held(&label, &what, read_at(x, y)[lane] as f32 / 255.0, got);
                    }
                }
                // The luma codes and the bytes between the rows as they were, and each pair the
                // sum of its group's reads rounded half up.
                let mut want = bytes.clone();
                let mut ties = Vec::new();
                for y in 0..rows {
                    for x in 0..columns {
                        let xs = [2 * x, 2 * x + 1];
                        let ys = [2 * y, 2 * y + 1];
                        let group = ys.iter().flat_map(|&j| xs.iter().map(move |&i| (i, j)));
                        // Cb, the read's blue, then Cr, its red.
                        for (k, lane) in [(0, 2), (1, 0)] {
                            let sum: u32 = group.clone().map(|(i, j)| read_at(i, j)[lane]).sum();
                            let at =
                                (chroma + u64::from(y) * PITCH + u64::from(2 * x + k)) as usize;
                            want[at] = ((sum + 2) / 4) as u8;
                            if sum % 4 == 2 {
                                ties.push(at);
                            }
                        }
                    }
                }
                let contents = (surface.contents()).expect("a Shared buffer's bytes");
                // SAFETY: the buffer is Shared, `len` bytes long, and its pass completed.
                let stored = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) };
                // Each wrong byte is named before the panic, so a failure shows its whole extent.
                let tie = |at| match ties.contains(&at) {
                    true => ", a halfway mean rounded up",
                    false => "",
                };
                let wrong = wrong_420(stored, &want, (chroma, width), tie);
                assert!(
                    wrong.is_empty(),
                    "{label}: {} of {len} bytes not what a read predicts:\n{}",
                    wrong.len(),
                    wrong.join("\n")
                );
                println!(
                    "{label}: RGB8_420_2P loaded and stored as its read predicts, {} of {} chroma \
                     codes halfway",
                    ties.len(),
                    2 * columns * rows
                );
            }
        });
    }

    /// The bits of the `half` nearest to `x`, ties to even, as a pass's image of floats holds a
    /// value written there (`metal::format::ycbcr_renders`), worked in `f64` on the `half`'s grid:
    /// a value from 65520 up is the infinity, one below 2^-25 or at it 0, each of `x`'s sign.
    /// `None` for a NaN, whose bits are the device's.
    fn nearest_half(x: f32) -> Option<u16> {
        if x.is_nan() {
            return None;
        }
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let a = f64::from(x.abs());
        // The binade's exponent: a denormal `half`'s is the smallest normal's.
        let e = match a < 2f64.powi(-14) {
            true => -14,
            false => ((x.abs().to_bits() >> 23) & 0xFF) as i32 - 127,
        };
        let unit = 2f64.powi(e - 10);
        let r = (a / unit).round_ties_even() * unit;
        let magnitude = if r >= 65536.0 {
            0x7C00
        } else if r < 2f64.powi(-14) {
            (r / 2f64.powi(-24)) as u16
        } else {
            // A normal `half`, rounded up into the next binade or not: its `f64` exponent and the
            // fraction's top ten bits.
            let bits = r.to_bits();
            let e = ((bits >> 52) & 0x7FF) as i32 - 1023;
            (((e + 15) as u16) << 10) | ((bits >> 42) & 0x3FF) as u16
        };
        Some(sign | magnitude)
    }

    /// The `f32` `n` steps from `x` (of its magnitude).
    fn step(x: f32, n: i32) -> f32 {
        f32::from_bits(x.to_bits().wrapping_add_signed(n))
    }

    /// The values whose `half`s the image of floats is held to, each of either sign: each binade's
    /// last `half`, the tie above it, which rounds up into the next binade, and an `f32` step
    /// either side of that tie; the largest finite `half`, the tie above it (from which a value is
    /// the infinity) and the steps beside it, and values far past it; the smallest `half` denormal,
    /// others and the largest, the ties between denormals below an even and an odd one with the
    /// steps beside them, and the tie above the largest, which rounds up to the smallest normal;
    /// values below the smallest denormal (2^-25, a tie, to 0, a step above it, to the smallest),
    /// an `f32` denormal among them; every 8-bit code's value and the value halfway between two
    /// codes, the sweep case's 20 drawn values between codes among them
    /// (`ycbcr-plane-targets-420-sweep`); every 37th `half`, the tie above it and the steps
    /// beside it. Then both zeros, both infinities and three NaNs.
    fn half_edges() -> Vec<f32> {
        let mut out = Vec::new();
        for e in -14..=15 {
            let last = ((2.0 - 2f64.powi(-10)) * 2f64.powi(e)) as f32;
            let tie = ((2.0 - 2f64.powi(-11)) * 2f64.powi(e)) as f32;
            out.extend([last, tie, step(tie, -1), step(tie, 1)]);
        }
        out.extend([
            65504.0,
            65519.0,
            step(65520.0, -1),
            65520.0,
            step(65520.0, 1),
        ]);
        out.extend([65536.0, 1e10, f32::MAX]);
        let denormal = 2f32.powi(-24);
        for k in [1u16, 2, 3, 511, 512, 1022, 1023] {
            out.push(f32::from(k) * denormal);
        }
        for k in [0u16, 1, 2, 3, 100, 101, 1022, 1023] {
            let tie = (f32::from(k) + 0.5) * denormal;
            out.extend([tie, step(tie, -1), step(tie, 1)]);
        }
        let quarter = 2f32.powi(-26);
        out.extend([2.0 * quarter, step(2.0 * quarter, 1), quarter]);
        out.extend([
            f32::from_bits(1),
            f32::from_bits(0x0040_0000),
            f32::MIN_POSITIVE,
        ]);
        for k in 0..=255u16 {
            out.push(f32::from(k) / 255.0);
            if k < 255 {
                out.push((f32::from(k) + 0.5) / 255.0);
            }
        }
        for h in (0..0x7BFF_u16).step_by(37) {
            let [a, b] = [h, h + 1].map(|h| f64::from(half_value(h)));
            let tie = ((a + b) / 2.0) as f32;
            out.extend([a as f32, tie, step(tie, -1), step(tie, 1)]);
        }
        let mut all: Vec<f32> = out.iter().flat_map(|&x| [x, -x]).collect();
        all.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        all.extend([f32::from_bits(0xFFC0_0000), f32::from_bits(0x7F80_0001)]);
        all
    }

    /// The value of a finite `half`'s bits `h`, of sign 0.
    fn half_value(h: u16) -> f32 {
        let (e, f) = (i32::from(h >> 10), f32::from(h & 0x3FF));
        match e {
            0 => f * 2f32.powi(-24),
            _ => (1.0 + f / 1024.0) * 2f32.powi(e - 15),
        }
    }

    /// `got`, the `half` the image of floats holds of `x`, against [`nearest_half`]: its bits, or
    /// a NaN of a NaN.
    fn held(name: &str, what: &str, x: f32, got: u16) {
        let nan = got & 0x7C00 == 0x7C00 && got & 0x3FF != 0;
        match nearest_half(x) {
            None => assert!(nan, "{name}: {what}: a NaN holds {got:#06x}, no NaN"),
            Some(want) => assert!(
                got == want,
                "{name}: {what}: {x:e} ({:#010x}) holds {got:#06x}, not {want:#06x}",
                x.to_bits()
            ),
        }
    }

    /// The `half`s of `texture`'s image of floats (`Texture::ycbcr_floats`), red, green, blue and
    /// alpha a texel, by row: a blit's copy of the image into a Shared buffer, run to its
    /// completion.
    pub(crate) fn image_halfs(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        texture: &Texture,
    ) -> Vec<[u16; 4]> {
        let image = (texture.ycbcr_floats(device))
            .unwrap_or_else(|error| panic!("{name}: the image of floats: {error}"));
        let (width, height) = (image.descriptor().width, image.descriptor().height);
        let row = 8 * u64::from(width);
        let len = row * u64::from(height);
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
        let buffer = (device.new_buffer(block.id, 0, len, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"));
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let from = TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        };
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(&image, from, [width, height, 1], &buffer, layout))
            .unwrap_or_else(|error| panic!("{name}: the image's copy: {error}"));
        encoder.end_encoding();
        ran(&format!("{name}: the image's copy"), &command_buffer);
        let contents = buffer.contents().expect("a Shared buffer's bytes");
        // SAFETY: the buffer is Shared, `len` bytes long, and its copy completed.
        let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) };
        let texels = bytes.as_chunks::<8>().0.iter();
        let halfs = |t: &[u8; 8]| -> [u16; 4] {
            std::array::from_fn(|c| u16::from_le_bytes([t[2 * c], t[2 * c + 1]]))
        };
        texels.map(halfs).collect()
    }

    /// The clear colours whose `half`s the image of floats is held to: two values halfway between
    /// codes, whose `half` rounded toward zero stores the lower code, the tie above the largest
    /// denormal, which rounds up to the smallest normal, the tie that rounds to the infinity, a
    /// negative zero, the `f32` step above 2^-25, which rounds up to the smallest denormal, a NaN,
    /// a value that rounds down to the largest finite `half`, and the tie that rounds up from the
    /// last `half` below 2 to 2.
    const CLEARS: [[f64; 4]; 3] = [
        [175.5 / 255.0, 4.5 / 255.0, 1023.5 / 16_777_216.0, 1.0],
        // 2^-25 + 2^-48.
        [65520.0, -0.0, f64::from_bits(0x3E60_0000_2000_0000), 1.0],
        [f64::NAN, -65519.0, 2.0 - 1.0 / 2048.0, 1.0],
    ];

    /// A pass's image of floats holds the `half` nearest to each value written there, ties to
    /// even, as Metal's tile holds it (`metal::format::ycbcr_renders`): a draw's outputs, each
    /// value of [`half_edges`] in a texel's red, green or blue through `rt6_fill_rgba32float`,
    /// which the function rounds by integer operations on the `f32`'s bits
    /// (`ChannelWrite::FloatNearestEven`), and each clear colour of [`CLEARS`], which the runtime
    /// rounds (`metal::format::ycbcr_clear`), the device's conversion of each exact. The image is
    /// read back by a blit and each `half` held to the reference [`nearest_half`] bit for bit, a
    /// NaN to a NaN. A device whose conversion into a `half` rounds toward zero (lavapipe's,
    /// Mesa's `lp_build_float_to_half`) stores many of these one unit below without the rounding.
    #[test]
    fn every_device_holds_the_nearest_half_of_each_value_its_image_of_floats_takes() {
        let fills = library(&engine_dir().join("rt6_samples.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                fills.function(name).expect("the function"),
            ))
        };
        let pf = PixelFormat::RGB84202P;
        let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
        d.fragment = Some(function("rt6_fill_rgba32float"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
        let edges = half_edges();
        let texels = (SIDE * SIDE) as usize;
        assert!(
            edges.len() <= 3 * texels,
            "{} values, {texels} texels",
            edges.len()
        );
        // Each texel's red, green and blue three values of the table in turn, its alpha 1.
        let mut outputs = vec![0.5f32; 4 * texels];
        for (i, texel) in outputs.chunks_mut(4).enumerate() {
            for (c, value) in texel.iter_mut().take(3).enumerate() {
                *value = edges.get(3 * i + c).copied().unwrap_or(0.5);
            }
            texel[3] = 1.0;
        }
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let index = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, index, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let texture = (planes(&surface, pf, TextureUsage::RENDER_TARGET, index))
                .unwrap_or_else(|error| panic!("{name}: the target: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let state = state(name, &device, &d);
            let mut buffers = Buffers::sized(&device, 2 * 65536);
            let values = buffers.of(&device, &floats(&outputs));
            let shape = buffers.of(&device, &[SIDE.to_le_bytes(), 1u32.to_le_bytes()].concat());
            run(name, &device, &queue, &cleared(&texture), |encoder| {
                let drew = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
                drew(encoder.set_render_pipeline_state(&state));
                drew(encoder.set_fragment_buffer(Some(&values), 0, 0));
                drew(encoder.set_fragment_buffer(Some(&shape), 0, 1));
                drew(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            });
            let halfs = image_halfs(name, &device, &queue, &texture);
            for (i, &x) in edges.iter().enumerate() {
                held(name, "a draw", x, halfs[i / 3][i % 3]);
            }
            for clear in CLEARS {
                let mut pass = cleared(&texture);
                let [r, g, b, a] = clear;
                pass.color_attachments[0].clear_color = ClearColor::new(r, g, b, a);
                run(name, &device, &queue, &pass, |_| {});
                let what = format!("the clear of {clear:?}");
                for texel in image_halfs(name, &device, &queue, &texture) {
                    for (c, &value) in clear.iter().take(3).enumerate() {
                        held(name, &what, value as f32, texel[c]);
                    }
                }
            }
            println!(
                "{name}: {} values drawn and {} clears held as their nearest halfs",
                edges.len(),
                CLEARS.len()
            );
        });
    }

    /// An `RGB8_420_2P` or `RGB10_420_2P` texture held as its planes of an odd width or height is
    /// refused where it may render, of `RenderTarget` usage or of Metal's unknown usage, as Metal
    /// makes neither (the conformance cases `ycbcr-plane-targets-odd-makes` and
    /// `ycbcr-plane-targets-odd-makes-codes10`), and made for `ShaderRead` alone; an `RGB8_444_2P`
    /// render target of an odd size is made.
    #[test]
    fn every_device_refuses_a_four_two_zero_code_render_target_of_an_odd_size() {
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let make = |pf: PixelFormat, [width, height]: [u32; 2], usage: TextureUsage| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
                d.usage = usage;
                let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
                let planes = [(0, PITCH), (CHROMA, PITCH)];
                surface.new_ycbcr_texture(&d, Some(first), planes, conversion)
            };
            let renders = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            for pf in [PixelFormat::RGB84202P, PixelFormat::RGB104202P] {
                for size in [[7, 5], [7, 4], [8, 5]] {
                    let [width, height] = size;
                    for usage in [renders, TextureUsage::empty()] {
                        let made = make(pf, size, usage);
                        let refusal = Refusal::YCbCrTargetExtent {
                            pixel_format: pf,
                            width,
                            height,
                        };
                        assert!(
                            matches!(&made, Err(Error::Refused(r)) if *r == refusal),
                            "{name}: a {width}x{height} {pf:?} texture of {usage:?}: {:?}",
                            made.err()
                        );
                    }
                    (make(pf, size, TextureUsage::SHADER_READ)).unwrap_or_else(|error| {
                        panic!("{name}: a {width}x{height} {pf:?} texture to read: {error}")
                    });
                }
            }
            (make(PixelFormat::RGB84442P, [7, 5], renders))
                .unwrap_or_else(|error| panic!("{name}: a 7x5 RGB8_444_2P target: {error}"));
            println!("{name}: odd-size 4:2:0 code render targets refused, read-only ones made");
        });
    }

    /// Whether `result` is the refusal of a texture held as its planes that renders in no pass.
    fn refused<T>(result: &Result<T, Error>) -> bool {
        matches!(
            result,
            Err(Error::Unsupported(Gap::YCbCrPlanes {
                cause: YCbCrPlanesGap::RenderTarget,
                ..
            }))
        )
    }

    /// A converted texture is made of every usage, as Metal makes `YCBCR8_420_2P` over a `420f`
    /// surface for render target alone, for shader write alone and for both beside shader read
    /// (the conformance cases `two-plane-usage-ycbcr8-420-*`, an Apple M3 Max, macOS 27.0.1), and
    /// answers it. An explicit render target renders even where a plane lacks linear storage.
    /// There a pass of unknown usage is refused for that loss. Shader write alone always fails
    /// before the pass uses a plane.
    #[test]
    fn every_device_refuses_a_pass_into_the_planes_of_a_texture_that_does_not_render() {
        use crate::tests::ycbcr_converted::on_device::lacks_storage;
        use ash::vk::Format;

        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 5))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let pf = PixelFormat::YCBCR84202P;
            let target = TextureUsage::RENDER_TARGET;
            let write = TextureUsage::SHADER_WRITE;
            let written = planes(&surface, pf, write, first + 4)
                .unwrap_or_else(|error| panic!("{name}: ShaderWrite alone: {error}"));
            assert_eq!(written.descriptor().usage, write);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = command_buffer.render_command_encoder(&cleared(&written));
            let encoder = encoder.map(|encoder| encoder.end_encoding());
            assert!(refused(&encoder), "{name}: a pass: {:?}", encoder.err());
            let lacks = [Format::R8_UNORM, Format::R8G8_UNORM]
                .into_iter()
                .any(|format| lacks_storage(&device, format));
            for (at, usage) in [
                (first, TextureUsage::UNKNOWN),
                (first + 1, TextureUsage::SHADER_READ | target),
                (first + 2, target),
                (first + 3, write | target),
            ] {
                let texture = planes(&surface, pf, usage, at)
                    .unwrap_or_else(|error| panic!("{name}: {usage:?}: {error}"));
                assert_eq!(texture.descriptor().usage, usage);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let result = command_buffer
                    .render_command_encoder(&cleared(&texture))
                    .map(|encoder| encoder.end_encoding());
                if usage == TextureUsage::UNKNOWN && lacks {
                    let gap = Gap::YCbCrPlanes {
                        pixel_format: pf,
                        cause: YCbCrPlanesGap::LinearStorage,
                    };
                    assert!(
                        matches!(result, Err(Error::Unsupported(cause)) if cause == gap),
                        "{name}: a pass of {usage:?}: {result:?}"
                    );
                    println!(
                        "{name}: a pass of unknown usage refused for its planes' linear storage"
                    );
                    continue;
                }
                result.unwrap_or_else(|error| panic!("{name}: a pass of {usage:?}: {error}"));
                ran(&format!("{name}: {usage:?}"), &command_buffer);
            }
        });
    }
}
