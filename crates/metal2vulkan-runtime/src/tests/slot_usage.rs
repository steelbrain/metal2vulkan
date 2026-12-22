//! A texture slot a function uses, bound to a texture whose usage lacks what the function's access
//! there asks: `ShaderRead` to sample, read or ask the size, `ShaderWrite` to write.
//!
//! Under a device cfg, on every device of the cfg's kind. Metal binds such a texture, plain Metal
//! reads its texels, and Metal's validation stops the dispatch or the draw (measured on an Apple
//! M3 Max, macOS 27.0.1, jobs m3-max-78392 and m3-max-78422). But for a colour render target's
//! reads (`crate::tests::usage_reads`), without the usage a slot reaches no element of the texture's, so it would read nil's null descriptor, element 0 of set
//! 1, as zeros and drop its writes. Element 0 holds no texture (index 0 is nil's,
//! `docs/RESOURCE-ID.md`), so every texture here takes an index of its own where it has one, and
//! a read of element 0 answers zero where the bound texture's texels are not.
//!
//! - The harness's `sample_down` samples slot 0 and writes slot 1, whose size it also asks: a
//!   4 x 4 texture of texel `(64, 128, 192, 255)` into a 2 x 2 one. The texel is written where the
//!   source is made for shader reads and the destination for shader writes, where both are of
//!   Metal's unknown usage, where the source is a view of a texture made for shader reads, whose
//!   usage is its texture's, and where the destination is a view made with a swizzle of a texture
//!   made for shader writes, whose usage is its texture's too (the runtime's known gap of
//!   swizzles: the write runs and stores the texel unswizzled, where Metal answers the view's
//!   usage as `ShaderRead` and `PixelFormatView` alone and its validation stops the write). A
//!   destination of `ShaderRead | RenderTarget | BlockWritesOnly` (`0x10005`) is written too:
//!   Metal's validation takes the private bit `0x10000` as granting a kernel's write, and plain
//!   Metal's write lands (an Apple M3 Max, macOS 27.0.1, job m3-max-83917). So is one
//!   from a source made for render-target use alone, a colour target, whose element reads it all
//!   the same (`crate::away`). A destination made for shader reads alone (which has no storage
//!   element) refuses the dispatch, `Refusal::TextureUsageAtSlot` with the kernel's stage, the slot
//!   and the usage, and keeps its bytes.
//! - The engine's `depth_fill_read` reads a `Depth32Float` texture made for render-target use
//!   alone, which has no index, its depths filled by a blit: the dispatch is refused, and its
//!   output keeps its bytes.
//! - `first_texel_fragment` reads fragment slot 0: a texture made for shader reads draws its
//!   texel, and one made for `PixelFormatView` alone, which has no index, refuses the draw, the
//!   pass's clear standing.
//!
//! A declaration of a read of such a texture (`use_resource`) is not refused: the read its functions
//! may make through a handle finds a null element, and the declaration counts in
//! `Metrics::unread_texture_declarations`.
//!
//! Each bind takes its texture, as Metal's does. `llvm-as` assembles the fixtures; without it the
//! test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, run, state, target, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        BufferLayout, ComputePipelineDescriptor, Device, DispatchType, Error, FunctionDescriptor,
        HostBytes, IndexClass, PixelFormat, PrimitiveType, Refusal, Region, Resource,
        ResourceUsage, SamplerDescriptor, Stage, StageSource, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureSwizzle, TextureSwizzleChannels, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};

    /// Every texel of a source.
    pub(crate) const TEXEL: [u8; 4] = [64, 128, 192, 255];
    /// Every byte a write's destination and an output hold before the work.
    pub(crate) const FILL: u8 = 0xee;

    /// What a dispatch or a draw answered: `None` where it ran, the refusal where it refused.
    fn answer(result: Result<(), Error>) -> Option<Refusal> {
        match result {
            Ok(()) => None,
            Err(Error::Refused(refusal)) => Some(refusal),
            Err(error) => panic!("not a refusal: {error}"),
        }
    }

    /// The refusal of a slot of `stage` at `index` whose texture's usage is `usage`.
    fn refused(stage: Stage, index: u32, usage: TextureUsage) -> Option<Refusal> {
        Some(Refusal::TextureUsageAtSlot {
            stage,
            index,
            usage,
        })
    }

    /// A Shared 2D `RGBA8Unorm` texture `side` texels a side, of `usage`, at `index`, each texel
    /// `texel`.
    pub(crate) fn texture(
        device: &Device,
        side: u32,
        usage: TextureUsage,
        index: Option<u32>,
        texel: [u8; 4],
    ) -> Texture {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, side, side);
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        let texture =
            (device.new_texture(&d, index)).unwrap_or_else(|error| panic!("{usage:?}: {error}"));
        let bytes: Vec<u8> = (0..side * side).flat_map(|_| texel).collect();
        let whole = Region {
            origin: [0; 3],
            size: [side, side, 1],
        };
        let row = u64::from(4 * side);
        (texture.replace_region(
            whole,
            0,
            0,
            HostBytes::from(&bytes[..]),
            row,
            row * u64::from(side),
        ))
        .unwrap_or_else(|error| panic!("{usage:?}: {error}"));
        texture
    }

    /// The texels of `texture`'s first level, `side` texels a side.
    pub(crate) fn texels(texture: &Texture, side: u32) -> Vec<u8> {
        let row = 4 * side as usize;
        let mut bytes = vec![0; row * side as usize];
        let whole = Region {
            origin: [0; 3],
            size: [side, side, 1],
        };
        (texture.get_bytes(
            &mut bytes,
            row as u64,
            (row * side as usize) as u64,
            whole,
            0,
            0,
        ))
        .expect("get_bytes");
        bytes
    }

    /// A Shared buffer's bytes, as the host reads them.
    fn bytes_of(buffer: &crate::Buffer) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, `length` bytes long, and no GPU work uses it.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
    }

    /// A kernel of `library`'s function `name`.
    pub(crate) fn kernel(library: &crate::Library, name: &str) -> ComputePipelineDescriptor {
        let function = library.function(name).expect("the kernel");
        ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)))
    }

    #[test]
    fn a_dispatch_or_draw_refuses_a_slot_whose_texture_lacks_the_usage_its_access_asks() {
        let Some(workloads) = library(&fixtures_dir().join("harness/workloads.ll")) else {
            return;
        };
        let Some(depths) = library(&engine_dir().join("depth_fill.ll")) else {
            return;
        };
        let Some(examples) = examples() else {
            return;
        };
        let sample_down = kernel(&workloads, "sample_down");
        let depth_read = kernel(&depths, "depth_fill_read");
        let first_texel = descriptor(&examples, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::SlotUsage, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sampler = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: the sampler: {error}"));
            let sampling = (device.new_compute_pipeline_state(&sample_down, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: sample_down: {error}"));
            let reading = (device.new_compute_pipeline_state(&depth_read, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: depth_fill_read: {error}"));
            let drawing = state(name, &device, &first_texel);
            let (shader_read, shader_write) =
                (TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE);
            let (view_usage, target_usage) =
                (TextureUsage::PIXEL_FORMAT_VIEW, TextureUsage::RENDER_TARGET);
            let block_writes = TextureUsage::BLOCK_WRITES_ONLY;
            let source = |usage, index| texture(&device, 4, usage, index, TEXEL);
            let destination = |usage, index| texture(&device, 2, usage, index, [FILL; 4]);
            let plain = |usage, index| {
                let texture = destination(usage, index);
                (texture.clone(), texture)
            };
            let readable = source(shader_read, Some(1));
            let viewed = source(shader_read | view_usage, Some(5));
            let plain_view = (viewed.new_texture_view(
                PixelFormat::RGBA8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(6),
            ))
            .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let swizzled_base = destination(shader_read | shader_write | view_usage, Some(11));
            let swizzle = TextureSwizzleChannels {
                red: TextureSwizzle::Blue,
                green: TextureSwizzle::Green,
                blue: TextureSwizzle::Red,
                alpha: TextureSwizzle::Alpha,
            };
            let swizzled = (swizzled_base.new_texture_view_with_swizzle(
                PixelFormat::RGBA8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                swizzle,
                Some(12),
            ))
            .unwrap_or_else(|error| panic!("{name}: the swizzled view: {error}"));
            // `sample_down`'s cases: what, the source, the destination bound and the texture its
            // write reaches, and the answer.
            let cases = [
                (
                    "read and write",
                    readable.clone(),
                    plain(shader_write, Some(2)),
                    None,
                ),
                (
                    "unknown usage",
                    source(TextureUsage::UNKNOWN, Some(3)),
                    plain(TextureUsage::UNKNOWN, Some(4)),
                    None,
                ),
                (
                    "a view of a read texture",
                    plain_view,
                    plain(shader_write, Some(7)),
                    None,
                ),
                (
                    "a render-target source",
                    source(target_usage, Some(8)),
                    plain(shader_write, Some(9)),
                    None,
                ),
                (
                    "a read-only destination",
                    readable.clone(),
                    plain(shader_read, Some(10)),
                    refused(Stage::Kernel, 1, shader_read),
                ),
                (
                    "a destination of render-target, shader-read and block-write usage",
                    readable.clone(),
                    plain(shader_read | target_usage | block_writes, Some(15)),
                    None,
                ),
                (
                    "a swizzled view's destination",
                    readable.clone(),
                    (swizzled, swizzled_base),
                    None,
                ),
            ];

            // `depth_fill_read`'s cases: a depth made for shader reads, then one made for
            // render-target use alone, which has no index.
            let depth = |usage, index| {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::Depth32Float, 4, 4);
                d.usage = usage;
                d.storage_mode = StorageMode::Private;
                (device.new_texture(&d, index))
                    .unwrap_or_else(|error| panic!("{name}: the depth: {error}"))
            };
            let depth_cases = [
                ("a read depth", depth(shader_read, Some(14)), None),
                (
                    "a render-target depth",
                    depth(target_usage, None),
                    refused(Stage::Kernel, 0, target_usage),
                ),
            ];
            let values: Vec<f32> = (1..=16).map(|i| i as f32 / 32.0).collect();
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &floats(&values));
            let outs = [0, 1].map(|_| buffers.of(&device, &[FILL; 64]));

            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: 16,
                bytes_per_image: 64,
            };
            let at = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            };
            for (_, texture, _) in &depth_cases {
                (blit.copy_from_buffer(&filled, layout, [4, 4, 1], texture, at))
                    .unwrap_or_else(|error| panic!("{name}: the depths: {error}"));
            }
            blit.end_encoding();
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bind = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: a bind: {error}"))
            };
            bind(encoder.set_compute_pipeline_state(&sampling));
            bind(encoder.set_sampler_state(Some(&sampler), 0));
            let mut answers = Vec::new();
            for (_, from, (to, _), _) in &cases {
                bind(encoder.set_texture(Some(from), 0));
                bind(encoder.set_texture(Some(to), 1));
                answers.push(answer(encoder.dispatch_threads([2, 2, 1], [2, 2, 1])));
            }
            // Slot 1 keeps the swizzled view, which `depth_fill_read` does not use.
            bind(encoder.set_compute_pipeline_state(&reading));
            for ((_, texture, _), out) in depth_cases.iter().zip(&outs) {
                bind(encoder.set_texture(Some(texture), 0));
                bind(encoder.set_buffer(Some(out), 0, 0));
                answers.push(answer(encoder.dispatch_threads([16, 1, 1], [16, 1, 1])));
            }
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");

            let mut wrong = Vec::new();
            let mut check = |what: &&str,
                             got: &Option<Refusal>,
                             want: &Option<Refusal>,
                             seen: String,
                             wanted: String| {
                if got != want || seen != wanted {
                    wrong.push(format!(
                        "{what}: answered {got:?}, want {want:?}; holds {seen}, want {wanted}"
                    ));
                }
            };
            for ((what, _, (_, reached), want), got) in cases.iter().zip(&answers) {
                let texel = match want {
                    None => TEXEL,
                    Some(_) => [FILL; 4],
                };
                let wanted: Vec<u8> = (0..4).flat_map(|_| texel).collect();
                let seen = format!("{:?}", texels(reached, 2));
                check(what, got, want, seen, format!("{wanted:?}"));
            }
            for (((what, _, want), out), got) in
                depth_cases.iter().zip(&outs).zip(&answers[cases.len()..])
            {
                let held = bytes_of(out);
                let seen: Vec<f32> = (held.chunks(4))
                    .map(|word| f32::from_le_bytes(word.try_into().expect("a word")))
                    .collect();
                let wanted = match want {
                    None => values.clone(),
                    Some(_) => vec![f32::from_le_bytes([FILL; 4]); 16],
                };
                check(what, got, want, format!("{seen:?}"), format!("{wanted:?}"));
            }

            // `first_texel_fragment`'s cases: what, the texture at fragment slot 0, the answer
            // and every pixel's texel.
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let draw_cases = [
                (
                    "a read texture's draw",
                    source(shader_read, Some(13)),
                    None,
                    TEXEL,
                ),
                (
                    "a draw of a texture for PixelFormatView alone",
                    source(view_usage, None),
                    refused(Stage::Fragment, 0, view_usage),
                    [0, 0, 0, 255],
                ),
            ];
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut drawn = Vec::new();
            for (_, texture, _, _) in &draw_cases {
                let color = target(&device, PixelFormat::RGBA8Unorm, target_usage);
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                bind(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                bind(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                bind(encoder.set_fragment_texture(Some(texture), 0));
                bind(encoder.set_render_pipeline_state(&drawing));
                let got = answer(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                drawn.push((color, got));
            }
            run(name, &command_buffer);
            for ((what, _, want, texel), (color, got)) in draw_cases.iter().zip(&drawn) {
                let wanted: Vec<u8> = (0..SIDE * SIDE).flat_map(|_| *texel).collect();
                let seen = read(color, 4);
                let first = |bytes: &[u8]| format!("{:?} in every pixel", &bytes[..4]);
                let seen = match seen == wanted {
                    true => first(&wanted),
                    false => format!("{seen:?}"),
                };
                check(what, got, want, seen, first(&wanted));
            }
            assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
            let refusals = (cases.iter().map(|case| &case.3))
                .chain(depth_cases.iter().map(|case| &case.2))
                .chain(draw_cases.iter().map(|case| &case.2))
                .filter(|want| want.is_some())
                .count();
            println!(
                "{name}: {refusals} dispatches and draws whose texture lacks what its slot's \
                 access asks refused, the bytes they would reach kept; the rest ran with their \
                 texels"
            );
        });
    }

    #[test]
    fn every_device_counts_a_declared_read_of_a_texture_made_without_shader_reads() {
        each_device(Label::SlotUsageDeclared, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (read, write) = (TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE);
            let target_usage = TextureUsage::RENDER_TARGET;
            let made = |usage, index| texture(&device, 4, usage, index, TEXEL);
            let depth = {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::Depth32Float, 4, 4);
                d.usage = target_usage;
                d.storage_mode = StorageMode::Private;
                (device.new_texture(&d, None))
                    .unwrap_or_else(|error| panic!("{name}: the depth: {error}"))
            };
            let both = ResourceUsage::READ | ResourceUsage::WRITE;
            // What, the texture, the declared usage and whether it counts.
            let cases = [
                ("a colour target", made(target_usage, Some(1)), both, 0),
                (
                    "a colour target's read",
                    made(target_usage, Some(2)),
                    ResourceUsage::READ,
                    0,
                ),
                ("a depth target's sample", depth, ResourceUsage::SAMPLE, 1),
                (
                    "a write texture's read",
                    made(write, Some(3)),
                    ResourceUsage::READ,
                    1,
                ),
                (
                    "a write texture's read and write",
                    made(write, Some(4)),
                    both,
                    0,
                ),
                (
                    "a target's write",
                    made(target_usage, Some(5)),
                    ResourceUsage::WRITE,
                    0,
                ),
                (
                    "a read texture",
                    made(read, Some(6)),
                    ResourceUsage::READ,
                    0,
                ),
                (
                    "a texture of unknown usage",
                    made(TextureUsage::UNKNOWN, Some(7)),
                    ResourceUsage::READ,
                    0,
                ),
            ];
            let color = target(&device, PixelFormat::RGBA8Unorm, target_usage);
            let queue = device.new_command_queue(1).expect("a queue");
            for (what, texture, usage, counted) in &cases {
                let before = device.counters().metrics().unread_texture_declarations;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut compute = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (compute.use_resource(Resource::Texture(texture), *usage))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                compute.end_encoding();
                let mut render = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (render.use_resource(Resource::Texture(texture), *usage))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                render.end_encoding();
                run(name, &command_buffer);
                let got = device.counters().metrics().unread_texture_declarations - before;
                assert_eq!(got, 2 * counted, "{name}: {what}");
            }
        });
    }
}
