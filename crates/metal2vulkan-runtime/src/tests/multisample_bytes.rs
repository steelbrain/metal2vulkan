//! A buffer copied into every sample of a multisample `Stencil8` or `Depth16Unorm` texture through
//! its plane option, and back out (`copyFromBuffer:...toTexture:...options:` and
//! `copyFromTexture:...toBuffer:...options:`), under a device cfg, on every device of the cfg's
//! kind.
//!
//! Metal's answer, as measured: Apple's documentation says nothing of a multisample texture in
//! either copy. Copy unit `i` of the buffer (a stencil's byte, a 16-bit depth's two) lands at texel
//! `(x, y)` of the region, sample `s`, where `i = (y * width + x) * samples + s`, rows
//! `bytesPerRow` apart; the samples outside the region keep what they held; and the copy back out
//! returns the buffer bit for bit. Measured on an Apple M3 Max (macOS 27.0.1), and on a Radeon Pro
//! 5300M and an Intel UHD Graphics 630 (macOS 26.7.1), each plainly and under Metal's API
//! validation layer, which reported nothing; the conformance rows `buffer-depth-samples-*` hold
//! the M3 Max's recording.
//!
//! Each row: a Private texture of `RenderTarget | ShaderRead` usage cleared (depth 0.25, stencil
//! 0x5a) by a pass that draws nothing; the copy in; every sample read by the owned `rt6_samples`
//! kernels (`rt6_read_stencil`, `rt6_read_depth`, one threadgroup a sample); the copy out into a
//! buffer holding 0xee. Each row runs where the device makes a texture of its sample count, and
//! each prints what the kernel read before the device's reads are checked.
//!
//! - The rows of
//!   [`every_device_copies_bytes_into_and_out_of_each_sample_of_a_depth_or_stencil_texture`]: an
//!   8 x 8 texture whole at 4 and at 2 samples, of each format; a 4 x 3 `Stencil8` region at
//!   (2, 1) of one at 4; and a 128 x 128 `Depth16Unorm` texture at 4 samples whole, whose 65,536
//!   units are every code once (`(i * 7919 + 13) mod 65536`, 7919 odd): each code goes in and back
//!   out bit for bit (`Texture::SAMPLE_DEPTH_COPY_NOTE`).
//! - The rows of
//!   [`every_device_reads_the_clear_of_a_multisample_16_bit_depth_alone_and_outside_a_region_copied_in`]:
//!   an 8 x 8 `Depth16Unorm` texture at 4 samples cleared and read with no copy, which reads the
//!   device's conversion of the clear alone, then a 4 x 3 region at (2, 1) of one copied in, whose
//!   samples outside the region keep the clear's code.
//!
//! The clear's 0.25 is `0.25 * 65535 = 16383.75` in a 16-bit depth's codes, and Vulkan lets the
//! device take either code nearest it ("Conversion From Floating-Point to Normalized Fixed-Point":
//! it should round to nearest, to 16384; KosmicKrisp on an Apple M3 Max takes 16383). The
//! conversion is the device's own, so a sample the copy leaves may hold either, each read exactly;
//! Metal's own code for this clear is not recorded.
//!
//! A 32-bit float depth (`Texture::FLOAT_DEPTH_UPLOAD_NOTE`), whose every value within `[0, 1]`
//! but a denormal goes in and comes back out bit for bit:
//!
//! - [`every_device_copies_the_bits_of_a_32_bit_float_depth_into_and_out_of_every_sample`]
//!   copies an 8 x 8 texture whole at 4 and at 2 samples, and a 4 x 3 region at (2, 1) of one at
//!   4, each buffer opening with the ends of `[0, 1]`.
//!
//! The stencil beside a depth:
//!
//! - [`every_device_copies_the_stencil_beside_a_depth_into_and_out_of_every_sample`]
//!   copies a whole `Depth32Float_Stencil8` texture of 1001 x 702 and 4 samples: the stencil
//!   copied in comes out again, and the depth beside it is the clear's; then the depth copied in
//!   comes out again, and the stencil beside it is the one before.
//! - [`every_device_copies_each_slice_s_depth_and_stencil_out_of_its_own_samples`]
//!   takes two slices of an array, whose every sample holds a depth and a stencil of its own
//!   (`Texture::import_contents`), and a view of both at an index of its own: each aspect of each
//!   slice whole, and a region of the view's second slice in rows with bytes between, which are
//!   kept.
//!
//! A texture of one usage alone:
//!
//! - [`every_device_copies_the_samples_of_a_depth_never_rendered_or_never_read`] copies a region
//!   into and out of a 16-bit and a 32-bit float depth, a stencil, and each aspect of both, of
//!   textures of `ShaderRead` and of `RenderTarget` usage alone, the samples the image has no
//!   attachment or no element for by way of a texture of the runtime's own.
//!
//! Also: [`every_device_draws_through_its_state_after_a_sample_copy_in_its_command_buffer`], a
//! render encoder after a copy in, in the same Vulkan command buffer, draws through the state the
//! encoder before the copy drew with last, not through the copy's own pipeline.
//!
//! Each row's two copies count 2 in `Metrics::sample_copies`, and a stencil row's copy in counts
//! 8 in `Metrics::stencil_bit_draws` on a device without `VK_EXT_shader_stencil_export` (the
//! stencil drawn by bits) and none on one with it; the test prints the form each device took.

use crate::tests::command::on_device::each_device;
use crate::tests::command::on_device::ran;
use crate::tests::depth_stencil_route::kernel;
use crate::tests::draw::on_device::{
    bytes_of, descriptor, examples, pass, read as texels_of, state, target, texels, vertices,
    Buffers, BLACK, GREEN,
};
use crate::tests::skips::skipped;
use crate::tests::texture_contents::refused_by_the_row;
use crate::{
    BlitOption, BufferLayout, Device, DispatchType, IndexClass, Library, LoadAction, PixelFormat,
    PrimitiveType, RenderPassDescriptor, StorageMode, StoreAction, TextureDescriptor, TexturePlace,
    TextureType, TextureUsage,
};
use metal2vulkan_devtools::{engine_dir, llvm_assemble};

/// The texture's side, but the all-codes row's.
const SIDE: u32 = 8;
/// The all-codes row's side: 128 x 128 texels of 4 samples hold 65,536 units.
const ALL_CODES: u32 = 128;
/// What the pass clears to.
const CLEAR_DEPTH: f64 = 0.25;
const CLEAR_STENCIL: u8 = 0x5a;
/// The byte the copy-back buffer holds before the copy.
const UNWRITTEN: u8 = 0xee;

/// One row: the format, the samples, the texture's side, the region's origin and size, and
/// whether the row copies the region in and back out (else it reads the clear alone).
struct Row {
    format: PixelFormat,
    samples: u32,
    side: u32,
    origin: [u32; 2],
    size: [u32; 2],
    copied: bool,
}

/// The first units of a 32-bit float depth's buffer: zero, the smallest normal, a half and the float
/// after it, the one before 1, and 1.
const EDGES: [u32; 6] = [
    0x0000_0000,
    0x0080_0000,
    0x3f00_0000,
    0x3f00_0001,
    0x3f7f_ffff,
    0x3f80_0000,
];

/// The `Depth32Float` rows, each opening with [`EDGES`].
const DEPTH32: [Row; 3] = [
    whole(PixelFormat::Depth32Float, 4, SIDE),
    whole(PixelFormat::Depth32Float, 2, SIDE),
    part(PixelFormat::Depth32Float),
];

const ROWS: [Row; 6] = [
    whole(PixelFormat::Stencil8, 4, SIDE),
    whole(PixelFormat::Stencil8, 2, SIDE),
    part(PixelFormat::Stencil8),
    whole(PixelFormat::Depth16Unorm, 4, SIDE),
    whole(PixelFormat::Depth16Unorm, 2, SIDE),
    whole(PixelFormat::Depth16Unorm, 4, ALL_CODES),
];

/// The 4-sample `Depth16Unorm` rows: the clear alone, then a region copied in.
const DEPTH16_PART: [Row; 2] = [
    Row {
        size: [0, 0],
        copied: false,
        ..part(PixelFormat::Depth16Unorm)
    },
    part(PixelFormat::Depth16Unorm),
];

const fn whole(format: PixelFormat, samples: u32, side: u32) -> Row {
    Row {
        format,
        samples,
        side,
        origin: [0, 0],
        size: [side, side],
        copied: true,
    }
}

const fn part(format: PixelFormat) -> Row {
    Row {
        format,
        samples: 4,
        side: SIDE,
        origin: [2, 1],
        size: [4, 3],
        copied: true,
    }
}

impl Row {
    fn stencil(&self) -> bool {
        self.format == PixelFormat::Stencil8
    }

    fn option(&self) -> BlitOption {
        match self.stencil() {
            true => BlitOption::StencilFromDepthStencil,
            false => BlitOption::DepthFromDepthStencil,
        }
    }

    /// A copy unit's bytes.
    fn unit(&self) -> usize {
        match self.format {
            PixelFormat::Stencil8 => 1,
            PixelFormat::Depth16Unorm => 2,
            _ => 4,
        }
    }

    /// The units the region holds: one a sample.
    fn units(&self) -> usize {
        (self.size[0] * self.size[1] * self.samples) as usize
    }

    /// Unit `i`'s value: distinct numbers of the unit's width, as the conformance rows use.
    fn value(&self, i: usize) -> u32 {
        match self.format {
            PixelFormat::Stencil8 => ((i * 37 + 11) & 0xff) as u32,
            PixelFormat::Depth16Unorm => ((i * 7919 + 13) & 0xffff) as u32,
            _ => depth32(i),
        }
    }

    fn input(&self) -> Vec<u8> {
        (0..self.units())
            .flat_map(|i| self.value(i).to_le_bytes()[..self.unit()].to_vec())
            .collect()
    }

    /// The buffer's layout: tight rows of the region's samples.
    fn layout(&self) -> BufferLayout {
        let row = u64::from(self.size[0] * self.samples) * self.unit() as u64;
        BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: row * u64::from(self.size[1]),
        }
    }

    fn name(&self) -> String {
        let (format, samples, side) = (self.format, self.samples, self.side);
        match self.copied {
            true => format!(
                "{format:?} at {samples} samples, {} x {} at ({}, {}) of {side} x {side}",
                self.size[0], self.size[1], self.origin[0], self.origin[1],
            ),
            false => format!("{format:?} at {samples} samples, cleared, no copy, {side} x {side}"),
        }
    }
}

/// Unit `i` of a 32-bit float depth's buffer: [`EDGES`], then distinct values in `(0, 1]`.
fn depth32(i: usize) -> u32 {
    (EDGES.get(i).copied()).unwrap_or_else(|| ((i + 1) as f32 / 4194304.0).to_bits())
}

/// What a row's kernel read of every sample of the texture: the samples that are not Metal's,
/// each `(x, y, sample, read, unit)`, the word read and the unit Metal holds there.
struct Read {
    what: String,
    samples: usize,
    wrong: Vec<(u32, u32, u32, u32, u32)>,
}

impl Read {
    /// Prints how many samples are not Metal's, the first, and each distinct word they read with
    /// its count.
    fn print(&self) {
        if self.wrong.is_empty() {
            println!(
                "M2V-READ {}: every one of {} samples is Metal's",
                self.what, self.samples
            );
            return;
        }
        let mut words = std::collections::BTreeMap::<u32, usize>::new();
        for &(.., read, _) in &self.wrong {
            *words.entry(read).or_default() += 1;
        }
        let words: Vec<String> = (words.iter())
            .map(|(word, count)| format!("{word:#010X} x {count}"))
            .collect();
        println!(
            "M2V-READ {}: {} of {} samples are not Metal's, the first (x, y, sample, read, unit) {:?}; the words read: {}",
            self.what,
            self.wrong.len(),
            self.samples,
            self.wrong[0],
            words.join(", ")
        );
    }

    fn check(&self) {
        assert!(
            self.wrong.is_empty(),
            "{}: {} of {} samples are not Metal's, the first (x, y, sample, read, unit) {:?}",
            self.what,
            self.wrong.len(),
            self.samples,
            self.wrong.first()
        );
    }
}

/// The owned fixture `rt6_samples`' library.
fn library() -> Library {
    Library::from_air(&llvm_assemble(&engine_dir().join("rt6_samples.ll"))).expect("the library")
}

/// Whether the word a kernel read of a sample of `format` is the unit `value`: a stencil's value,
/// a 16-bit depth's code as the float the depth reads as, or a 32-bit float depth's bits.
fn holds(format: PixelFormat, word: u32, value: u32) -> bool {
    match format {
        PixelFormat::Stencil8 => word & 0xff == value,
        PixelFormat::Depth16Unorm => {
            (f64::from(f32::from_bits(word)) - f64::from(value) / 65535.0).abs() <= 1e-7
        }
        _ => word == value,
    }
}

/// Runs `row` on `device`, its texture at index `index`: checks the copy back out and the counts,
/// and returns what the kernel read of each sample.
fn copy_row(name: &str, device: &Device, library: &Library, row: &Row, index: u32) -> Read {
    let what = format!("{name}: {}", row.name());
    let side = row.side;
    let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, row.format, side, side);
    d.sample_count = row.samples;
    d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
    d.storage_mode = StorageMode::Private;
    let texture =
        (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{what}: {error}"));
    let input = row.input();
    let samples = (side * side * row.samples) as usize;
    // The input, the copy back and the reads, each 256-aligned, in one block.
    let bytes = (2 * input.len() + 4 * samples + 768).next_multiple_of(65536);
    let mut buffers = Buffers::sized(device, bytes as u64);
    // The buffer copied in and the one copied back out, for a row that copies.
    let copies = (row.copied).then(|| {
        let source = buffers.of(device, &input);
        (source, buffers.of(device, &vec![UNWRITTEN; input.len()]))
    });
    let words = buffers.of(device, &vec![0xab; 4 * samples]);
    let state = kernel(
        name,
        device,
        library,
        match row.stencil() {
            true => "rt6_read_stencil",
            false => "rt6_read_depth",
        },
    );

    let mut pass = RenderPassDescriptor::default();
    if row.stencil() {
        let s = &mut pass.stencil_attachment;
        s.texture = Some(texture.clone());
        s.load_action = LoadAction::Clear;
        s.store_action = StoreAction::Store;
        s.clear_stencil = u32::from(CLEAR_STENCIL);
    } else {
        let z = &mut pass.depth_attachment;
        z.texture = Some(texture.clone());
        z.load_action = LoadAction::Clear;
        z.store_action = StoreAction::Store;
        z.clear_depth = CLEAR_DEPTH;
    }
    // The counts move as the copies record: read before the command buffer.
    let before = device.counters().metrics();
    let queue = device.new_command_queue(4).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    (command_buffer.render_command_encoder(&pass))
        .unwrap_or_else(|error| panic!("{what}: the clear: {error}"))
        .end_encoding();
    let at = TexturePlace {
        slice: 0,
        level: 0,
        origin: [row.origin[0], row.origin[1], 0],
    };
    let size = [row.size[0], row.size[1], 1];
    if let Some((source, _)) = &copies {
        let mut blit = (command_buffer.blit_command_encoder())
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        (blit.copy_from_buffer_with_options(
            source,
            row.layout(),
            size,
            &texture,
            at,
            row.option(),
        ))
        .unwrap_or_else(|error| panic!("{what}: the copy in: {error}"));
        blit.end_encoding();
    }
    let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
        .unwrap_or_else(|error| panic!("{what}: {error}"));
    let ok = |result: Result<(), crate::Error>, step: &str| {
        result.unwrap_or_else(|error| panic!("{what}: {step}: {error}"))
    };
    ok(encoder.set_compute_pipeline_state(&state), "the kernel");
    ok(encoder.set_texture(Some(&texture), 0), "the texture");
    ok(encoder.set_buffer(Some(&words), 0, 0), "the words");
    let shape: Vec<u8> = [side, row.samples]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    ok(encoder.set_bytes(&shape, 1), "the shape");
    ok(
        encoder.dispatch_threadgroups([side, side, row.samples], [1, 1, 1]),
        "the reads",
    );
    encoder.end_encoding();
    if let Some((_, back)) = &copies {
        let mut blit = (command_buffer.blit_command_encoder())
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        (blit.copy_from_texture_to_buffer_with_options(
            &texture,
            at,
            size,
            back,
            row.layout(),
            row.option(),
        ))
        .unwrap_or_else(|error| panic!("{what}: the copy out: {error}"));
        blit.end_encoding();
    }
    ran(&what, &command_buffer);
    let after = device.counters().metrics();

    let back = copies.map(|(_, back)| bytes_of(&back)).unwrap_or_default();
    let moved: Vec<usize> = (0..row.units())
        .filter(|&i| back[i * row.unit()..][..row.unit()] != input[i * row.unit()..][..row.unit()])
        .collect();
    assert!(
        moved.is_empty(),
        "{what}: the copy back out: {} of {} units differ, the first (unit, in, out) {:?}",
        moved.len(),
        row.units(),
        moved.first().map(|&i| {
            let unit = |bytes: &[u8]| bytes[i * row.unit()..][..row.unit()].to_vec();
            (i, unit(&input), unit(&back))
        })
    );
    let copies = after.sample_copies - before.sample_copies;
    assert_eq!(
        copies,
        2 * u64::from(row.copied),
        "{what}: the copies' count"
    );
    let bits = after.stencil_bit_draws - before.stencil_bit_draws;
    let exports = device.translator().profile().fragment().stencil_export;
    let want_bits = match row.copied && row.stencil() && !exports {
        true => 8,
        false => 0,
    };
    assert_eq!(bits, want_bits, "{what}: the stencil's draws by bits");
    if row.copied && row.stencil() {
        println!("M2V-FORM {what}: the stencil copied in with {bits} draws by bits (stencil export {exports})");
    }
    let words: Vec<u32> = (bytes_of(&words).as_chunks::<4>().0.iter())
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    // The codes the clear may leave: a stencil's value, a 16-bit depth's either code nearest
    // `0.25 * 65535` (the module docs).
    let clears = match row.format {
        PixelFormat::Stencil8 => [u32::from(CLEAR_STENCIL); 2],
        PixelFormat::Depth32Float => [(CLEAR_DEPTH as f32).to_bits(); 2],
        _ => [
            (CLEAR_DEPTH * 65535.0).floor() as u32,
            (CLEAR_DEPTH * 65535.0).ceil() as u32,
        ],
    };
    let n = row.samples;
    let mut wrong = Vec::new();
    for y in 0..side {
        for x in 0..side {
            for s in 0..n {
                let (rx, ry) = (x.wrapping_sub(row.origin[0]), y.wrapping_sub(row.origin[1]));
                let word = words[((y * side + x) * n + s) as usize];
                let (held, want) = match rx < row.size[0] && ry < row.size[1] {
                    true => {
                        let want = row.value(((ry * row.size[0] + rx) * n + s) as usize);
                        (holds(row.format, word, want), want)
                    }
                    false => {
                        let held = clears.iter().any(|&clear| holds(row.format, word, clear));
                        (held, clears[1])
                    }
                };
                if !held {
                    wrong.push((x, y, s, word, want));
                }
            }
        }
    }
    Read {
        what,
        samples,
        wrong,
    }
}

/// Runs `rows` on each device, each texture at an index of its own: every row the device makes a
/// texture of, each printing what it read, and then checks each.
fn each_device_runs(rows: &[Row]) {
    let library = library();
    each_device(|name, _, device| {
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, rows.len() as u32))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let (mut reads, mut ran) = (Vec::new(), Vec::new());
        for (at, row) in rows.iter().enumerate() {
            if !device.supports_texture_sample_count(row.samples) {
                let (row, samples) = (row.name(), row.samples);
                skipped(
                    name,
                    format_args!("{row}: makes no texture of {samples} samples"),
                );
                continue;
            }
            println!("M2V-ROW {name}: {}", row.name());
            let read = copy_row(name, &device, &library, row, 4096 + at as u32);
            read.print();
            reads.push(read);
            ran.push(row.name());
        }
        reads.iter().for_each(Read::check);
        println!("{name}: each sample as Metal holds it: {}", ran.join("; "));
    });
}

#[test]
fn every_device_copies_bytes_into_and_out_of_each_sample_of_a_depth_or_stencil_texture() {
    each_device_runs(&ROWS);
}

#[test]
fn every_device_reads_the_clear_of_a_multisample_16_bit_depth_alone_and_outside_a_region_copied_in()
{
    each_device_runs(&DEPTH16_PART);
}

/// A copy into every sample of a `Depth32Float` texture and back out keeps each `float` within
/// `[0, 1]`, both ends among them, bit for bit.
#[test]
fn every_device_copies_the_bits_of_a_32_bit_float_depth_into_and_out_of_every_sample() {
    each_device_runs(&DEPTH32);
}

/// Two render encoders draw the examples' top half in green through one state, each into a target
/// of its own, with a 4-sample `Depth16Unorm` copy in between in the same command buffer: the copy
/// binds the runtime's own graphics pipeline, so the second encoder's draw binds its state's again
/// and draws as the first did, both targets green above and black below. A draw the second
/// encoder takes through the copy's pipeline renders nothing of its colour, and the validation
/// layer reports its formats.
#[test]
fn every_device_draws_through_its_state_after_a_sample_copy_in_its_command_buffer() {
    let library = examples();
    let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
    let row = whole(PixelFormat::Depth16Unorm, 4, SIDE);
    each_device(|name, _, device| {
        if !device.supports_texture_sample_count(row.samples) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let state = state(name, &device, &d);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let source = buffers.of(&device, &row.input());
        let mut td = TextureDescriptor::new(TextureType::Type2DMultisample, row.format, SIDE, SIDE);
        td.sample_count = row.samples;
        td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        td.storage_mode = StorageMode::Private;
        let depth =
            (device.new_texture(&td, Some(4096))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let targets = [(); 2].map(|()| {
            target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            )
        });
        let before = device.counters().metrics();
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let ok = |result: Result<(), crate::Error>, step: &str| {
            result.unwrap_or_else(|error| panic!("{name}: {step}: {error}"))
        };
        let drawn = |color: &crate::Texture| {
            let mut e = (command_buffer.render_command_encoder(&pass(color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_render_pipeline_state(&state), "the state");
            ok(e.set_vertex_buffer(Some(&positions), 0, 0), "the positions");
            ok(e.set_vertex_buffer(Some(&colors), 0, 1), "the colours");
            ok(
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                "the draw",
            );
            e.end_encoding();
        };
        drawn(&targets[0]);
        let mut blit = (command_buffer.blit_command_encoder())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let at = TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        };
        ok(
            blit.copy_from_buffer_with_options(
                &source,
                row.layout(),
                [SIDE, SIDE, 1],
                &depth,
                at,
                row.option(),
            ),
            "the copy in",
        );
        blit.end_encoding();
        drawn(&targets[1]);
        ran(name, &command_buffer);
        let after = device.counters().metrics();
        assert_eq!(
            after.sample_copies - before.sample_copies,
            1,
            "{name}: the copy in"
        );
        let want = texels(|_, y| if y < 4 { GREEN } else { BLACK });
        for (at, color) in targets.iter().enumerate() {
            assert_eq!(texels_of(color, 4), want, "{name}: target {at}'s texels");
        }
        println!("{name}: both encoders drew through their state, a sample copy between them");
    });
}

/// A Private `Depth32Float_Stencil8` texture of 4 samples that is rendered, read and viewed.
fn of_both(ty: TextureType, width: u32, height: u32) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(ty, PixelFormat::Depth32FloatStencil8, width, height);
    d.sample_count = 4;
    d.usage =
        TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
    d.storage_mode = StorageMode::Private;
    d
}

/// The rows of a region of `width` texels of 4 samples, `unit` bytes each, `gap` bytes apart.
fn rows(width: u32, height: u32, unit: u64, gap: u64) -> BufferLayout {
    let bytes_per_row = u64::from(width) * 4 * unit + gap;
    BufferLayout {
        offset: 0,
        bytes_per_row,
        bytes_per_image: bytes_per_row * u64::from(height),
    }
}

const DEPTH: (BlitOption, u64) = (BlitOption::DepthFromDepthStencil, 4);
const STENCIL: (BlitOption, u64) = (BlitOption::StencilFromDepthStencil, 1);

#[test]
fn every_device_copies_the_stencil_beside_a_depth_into_and_out_of_every_sample() {
    each_device(|name, _, device| {
        let (width, height) = (1001, 702);
        if !device.supports_texture_sample_count(4) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let d = of_both(TextureType::Type2DMultisample, width, height);
        let texture =
            (device.new_texture(&d, Some(4096))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let units = (width * height * 4) as usize;
        let input: Vec<u8> = (0..units).map(|i| (i * 37 + i / 256 + 11) as u8).collect();
        let depth_input: Vec<u8> = (0..units).flat_map(|i| depth32(i).to_le_bytes()).collect();
        let bytes = 15 * units as u64 + 6 * 256;
        let mut buffers = Buffers::sized(&device, bytes.next_multiple_of(65536));
        let source = buffers.of(&device, &input);
        let depth_source = buffers.of(&device, &depth_input);
        let again = [units, 4 * units].map(|bytes| buffers.of(&device, &vec![UNWRITTEN; bytes]));
        let stencils = buffers.of(&device, &vec![UNWRITTEN; units]);
        let depths = buffers.of(&device, &vec![UNWRITTEN; 4 * units]);

        let mut pass = RenderPassDescriptor::default();
        let z = &mut pass.depth_attachment;
        z.texture = Some(texture.clone());
        (z.load_action, z.store_action) = (LoadAction::Clear, StoreAction::Store);
        z.clear_depth = CLEAR_DEPTH;
        let s = &mut pass.stencil_attachment;
        s.texture = Some(texture.clone());
        (s.load_action, s.store_action) = (LoadAction::Clear, StoreAction::Store);
        s.clear_stencil = u32::from(CLEAR_STENCIL);
        let before = device.counters().metrics();
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        (command_buffer.render_command_encoder(&pass))
            .unwrap_or_else(|error| panic!("{name}: the clear: {error}"))
            .end_encoding();
        let at = TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        };
        let size = [width, height, 1];
        let mut blit = (command_buffer.blit_command_encoder())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let (option, unit) = STENCIL;
        let layout = rows(width, height, unit, 0);
        (blit.copy_from_buffer_with_options(&source, layout, size, &texture, at, option))
            .unwrap_or_else(|error| panic!("{name}: the stencil in: {error}"));
        for (into, (option, unit)) in [(&stencils, STENCIL), (&depths, DEPTH)] {
            let layout = rows(width, height, unit, 0);
            (blit.copy_from_texture_to_buffer_with_options(
                &texture, at, size, into, layout, option,
            ))
            .unwrap_or_else(|error| panic!("{name}: {option:?} out: {error}"));
        }
        // The depth beside the stencil, then both out again.
        let (option, unit) = DEPTH;
        let layout = rows(width, height, unit, 0);
        (blit.copy_from_buffer_with_options(&depth_source, layout, size, &texture, at, option))
            .unwrap_or_else(|error| panic!("{name}: the depth in: {error}"));
        for (into, (option, unit)) in again.iter().zip([STENCIL, DEPTH]) {
            let layout = rows(width, height, unit, 0);
            (blit.copy_from_texture_to_buffer_with_options(
                &texture, at, size, into, layout, option,
            ))
            .unwrap_or_else(|error| panic!("{name}: {option:?} out again: {error}"));
        }
        blit.end_encoding();
        ran(name, &command_buffer);
        let copies = device.counters().metrics().sample_copies - before.sample_copies;
        assert_eq!(copies, 6, "{name}: the copies' count");
        let differ = |what: &str, got: &[u8], want: &[u8]| {
            let wrong = got.iter().zip(want).filter(|(got, want)| got != want);
            assert_eq!(wrong.count(), 0, "{name}: the {what}'s bytes that differ");
        };
        differ("stencil", &bytes_of(&stencils), &input);
        let clear = (CLEAR_DEPTH as f32).to_le_bytes().repeat(units);
        differ("depth", &bytes_of(&depths), &clear);
        differ(
            "stencil beside the depth copied in",
            &bytes_of(&again[0]),
            &input,
        );
        differ("depth copied in", &bytes_of(&again[1]), &depth_input);
    });
}

#[test]
fn every_device_copies_the_samples_of_a_depth_never_rendered_or_never_read() {
    each_device(|name, _, device| {
        if !device.supports_texture_sample_count(4) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let queue = device.new_command_queue(4).expect("a queue");
        let mut index = 4096;
        for (format, aspects) in [
            (PixelFormat::Depth16Unorm, &[(BlitOption::None, 2)][..]),
            (PixelFormat::Depth32Float, &[(BlitOption::None, 4)]),
            (PixelFormat::Stencil8, &[(BlitOption::None, 1)]),
            (PixelFormat::Depth32FloatStencil8, &[DEPTH, STENCIL]),
        ] {
            for usage in [TextureUsage::SHADER_READ, TextureUsage::RENDER_TARGET] {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
                d.sample_count = 4;
                d.usage = usage;
                d.storage_mode = StorageMode::Private;
                let at = (usage == TextureUsage::SHADER_READ).then_some(index);
                index += u32::from(at.is_some());
                let texture = (device.new_texture(&d, at))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let stencil = !matches!(
                    format,
                    PixelFormat::Depth16Unorm | PixelFormat::Depth32Float
                );
                if stencil && refused_by_the_row(&device, name, &texture) {
                    continue;
                }
                let mut buffers = Buffers::new(&device);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let before = device.counters().metrics();
                let place = |origin| TexturePlace {
                    slice: 0,
                    level: 0,
                    origin,
                };
                let (part, size) = (place([2, 1, 0]), [4, 3, 1]);
                let mut reads = Vec::new();
                for &(option, unit) in aspects {
                    let whole = rows(SIDE, SIDE, unit, 0);
                    let value = |i: u32, seed: u32| match unit {
                        4 => depth32((i + seed) as usize).to_le_bytes().to_vec(),
                        2 => ((i * 7919 + seed) as u16).to_le_bytes().to_vec(),
                        _ => vec![(i * 37 + seed) as u8],
                    };
                    let first: Vec<u8> = (0..SIDE * SIDE * 4).flat_map(|i| value(i, 11)).collect();
                    let second: Vec<u8> = (0..4 * 3 * 4).flat_map(|i| value(i, 300)).collect();
                    let from = [&first, &second].map(|bytes| buffers.of(&device, bytes));
                    let into = buffers.of(&device, &vec![UNWRITTEN; first.len()]);
                    let tight = rows(4, 3, unit, 0);
                    for (from, layout, at, size) in [
                        (&from[0], whole, place([0; 3]), [SIDE, SIDE, 1]),
                        (&from[1], tight, part, size),
                    ] {
                        (blit.copy_from_buffer_with_options(
                            from, layout, size, &texture, at, option,
                        ))
                        .unwrap_or_else(|error| {
                            panic!("{name}: {format:?} of {usage:?}, in: {error}")
                        });
                    }
                    let mut want = first;
                    let row = 4 * unit as usize;
                    for y in 0..3 {
                        let to = ((1 + y) * SIDE as usize + 2) * row;
                        want[to..to + 4 * row].copy_from_slice(&second[y * 4 * row..][..4 * row]);
                    }
                    reads.push((option, into, want));
                }
                // Each aspect out once every one is in.
                for ((option, into, _), &(_, unit)) in reads.iter().zip(aspects) {
                    let layout = rows(SIDE, SIDE, unit, 0);
                    let at = place([0; 3]);
                    (blit.copy_from_texture_to_buffer_with_options(
                        &texture,
                        at,
                        [SIDE, SIDE, 1],
                        into,
                        layout,
                        *option,
                    ))
                    .unwrap_or_else(|error| {
                        panic!("{name}: {format:?} of {usage:?}, out: {error}")
                    });
                }
                blit.end_encoding();
                ran(name, &command_buffer);
                for (option, into, want) in &reads {
                    assert!(
                        bytes_of(into) == *want,
                        "{name}: {format:?} of {usage:?}: {option:?}"
                    );
                }
                let copies = device.counters().metrics().sample_copies - before.sample_copies;
                assert_eq!(copies, 3 * aspects.len() as u64, "{name}: {format:?}");
                println!("{name}: {format:?} of {usage:?}: {copies} copies of its samples");
            }
        }
    });
}

#[test]
fn every_device_copies_each_slice_s_depth_and_stencil_out_of_its_own_samples() {
    each_device(|name, _, device| {
        if !device.supports_texture_sample_count(4) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d = of_both(TextureType::Type2DMultisampleArray, SIDE, SIDE);
        d.array_length = 2;
        let texture =
            (device.new_texture(&d, Some(4096))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let ty = d.texture_type;
        let view = (texture.new_texture_view(d.pixel_format, ty, 0..1, 0..2, Some(4097)))
            .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
        // Each slice's depths, then its stencils, a value of its own for each sample.
        let units = (SIDE * SIDE * 4) as usize;
        let depth = |slice: usize, i: usize| ((slice * units + i + 1) as f32 / 1024.0).to_bits();
        let stencil = |slice: usize, i: usize| (i * 37 + slice * 101 + 11) as u8;
        let pieces: Vec<Vec<u8>> = (0..2)
            .flat_map(|slice| {
                let depths = (0..units).flat_map(|i| depth(slice, i).to_le_bytes());
                let stencils = (0..units).map(|i| stencil(slice, i));
                [depths.collect(), stencils.collect()]
            })
            .collect();
        if refused_by_the_row(&device, name, &texture) {
            return;
        }
        let info = (texture.contents_info())
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .expect("contents");
        assert_eq!(info.pieces, 4, "{name}: a piece for each slice's aspect");
        for (piece, bytes) in pieces.iter().enumerate() {
            (texture.import_contents(&info, piece as u32, bytes.as_slice().into()))
                .unwrap_or_else(|error| panic!("{name}: piece {piece}: {error}"));
        }

        let mut buffers = Buffers::new(&device);
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = (command_buffer.blit_command_encoder())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut copy = |of: &crate::Texture, slice, [x, y, w, h]: [u32; 4], gap, aspect| {
            let (option, unit) = aspect;
            let layout = rows(w, h, unit, gap);
            let into = buffers.of(&device, &vec![UNWRITTEN; layout.bytes_per_image as usize]);
            let at = TexturePlace {
                slice,
                level: 0,
                origin: [x, y, 0],
            };
            let size = [w, h, 1];
            (blit.copy_from_texture_to_buffer_with_options(of, at, size, &into, layout, option))
                .unwrap_or_else(|error| panic!("{name}: {option:?} of slice {slice}: {error}"));
            (into, layout.bytes_per_row as usize)
        };
        let whole = [0, 0, SIDE, SIDE];
        let wholes = [(0, DEPTH), (0, STENCIL), (1, DEPTH), (1, STENCIL)]
            .map(|(slice, aspect)| copy(&texture, slice, whole, 0, aspect).0);
        let part = [2, 1, 4, 3];
        let parts = [DEPTH, STENCIL].map(|aspect| (copy(&view, 1, part, 16, aspect), aspect.1));
        blit.end_encoding();
        ran(name, &command_buffer);
        for (piece, into) in wholes.iter().enumerate() {
            assert_eq!(bytes_of(into), pieces[piece], "{name}: copy {piece}, whole");
        }
        for (piece, ((into, stride), unit)) in (2..).zip(&parts) {
            let ([x, y, w, h], unit) = (part.map(|n| n as usize), *unit as usize);
            let mut want = vec![UNWRITTEN; stride * h];
            for row in 0..h {
                let from = ((y + row) * SIDE as usize + x) * 4 * unit;
                let len = w * 4 * unit;
                want[row * stride..][..len].copy_from_slice(&pieces[piece][from..][..len]);
            }
            assert_eq!(
                bytes_of(into),
                want,
                "{name}: copy {piece}, of the view's region"
            );
        }
    });
}
