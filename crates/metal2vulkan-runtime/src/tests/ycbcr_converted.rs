//! Render passes into textures of the converted two-plane YCbCr formats held as their planes
//! (`Buffer::new_ycbcr_texture`), `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`,
//! `YCBCR10_420_2P`, `YCBCR10_422_2P` and `YCBCR10_444_2P`, under a device cfg, on every device of
//! the cfg's kind: each pass's planes against Metal's store of the pass's image of floats, worked
//! here in integers ([`Rule`]).
//!
//! **Metal's store** (an Apple M3 Max, macOS 27.0.1: the conformance family
//! `ycbcr-converted-targets`, every byte of its cases; of `YCBCR10_444_2P` and the 4:2:2 ones an
//! Apple M4, macOS 27.0.1, whose codes the translator's `bind::ycbcr_store` tests hold). Each
//! channel of a texel's `half` is clamped to `[0, 1]`, a NaN 0, and taken to the step `n =
//! RoundEven(2048 h)`, 0 to
//! 2048. A code of `b` bits is `clamp((off << s) + N_r n_r + N_g n_g + N_b n_b + (1 << (s - 1)) >>
//! s, 0, 2^b - 1)` with its row's shift, offset and weights; a 10-bit code is the high bits of its
//! word, the low six 0. A 4:2:0 chroma code is the mean of its 2 x 2 group's: each texel's sum
//! less the rounding term, shifted right by `s - f` (`f` 6 at 8 bits, 4 at 10), the four added,
//! `(t + 2^(f + 1)) >> (f + 2)`, clamped. A 4:2:2 one is that of its 2 x 1 group's two,
//! `(t + 2^f) >> (f + 1)`. A 4:4:4 chroma code is its texel's own.
//!
//! The tests:
//!
//! - Each of the 36 pairs of a format and a conversion (two ranges, three matrices) takes a 128 x
//!   128 pass cleared, then drawn whole from [`values`] through `rt6_fill_rgba32float`. Its planes
//!   hold [`Rule`]'s codes of its image of floats, read back by a blit. The values reach every
//!   8-bit code in each channel of `YCBCR8_444_2P` over `444f` under BT.601, and every 10-bit
//!   word in each channel of `YCBCR10_420_2P` over `xf20`, of `YCBCR10_422_2P` over `xf22` and of
//!   `YCBCR10_444_2P` over `xf44` under BT.601, so the planes of those four pairs hold every code
//!   and every word a store writes, each through the device's conversion
//!   of its value into the plane's unsigned normalized texel.
//! - A draw of the `float`s our probe drew on an Apple M4 (macOS 27.0.1), most beside a tie of the
//!   `half`s or of the codes, stores the codes Metal stored, by their digest, over `x420`, `xf20`,
//!   `x422`, `xf22`, `x444`, `xf44` and `444v` ([`PROBED`]): a 10-bit format's `float` goes to its
//!   `half` toward zero, an 8-bit one's to the nearest.
//! - A loaded pass stores the box its draws' scissors cover, one box grown at each draw, cut to
//!   the render area; a subsampled chroma plane its groups the box touches, the box rounded out
//!   to even. Every byte of the surface past what the box stores keeps its value, a 10-bit word's
//!   low bits among them. A draw through an empty scissor, or through one past the render area,
//!   adds nothing, so a loaded pass of only such draws stores nothing, and a loaded pass with no
//!   draw stores nothing either, as Metal leaves its planes (`ycbcr-converted-targets-420v-601-load`).
//! - Each format's render target over a Shared buffer lays each plane in place, not the counted
//!   copy for its linear tiling's features (`OverCause::LinearFeatures`), wherever that tiling
//!   keeps what the plane's uses take of its optimal tiling's: both copies, sampling and its
//!   linear filter, and of its storage the store's write without a format alone, as no slot
//!   reaches its storage view and the store reads none ([`STORE_KEPT`]). Each plane prints
//!   whether it lies in place, and its linear tiling's losses of the store's features and of a
//!   shader's read without a format.
//! - A kernel's write of [`values`] to every texel of a 4:4:4 texture, at a slot, stores both
//!   planes: of `YCBCR8_444_2P`, under each conversion, [`Rule`]'s codes of the values, and of
//!   `RGB8_444_2P` the code nearest each channel's (red Cr, green Y, blue Cb); the bytes between
//!   the rows keep their values. So does a write through a view in the texture's own format, and
//!   one to a texture that a pass may render too. One of Metal's unknown usage is written where
//!   the planes' linear tiling keeps the storage usage's features, and is `Gap::StorageElement`
//!   elsewhere; one to a view in the sRGB twin is that gap on every device.
//! - Each format's texture of Metal's unknown usage, which a pass may render, takes no plane's
//!   counted copy for its linear tiling's features, whatever that tiling lacks of the storage
//!   usage's: where it lacks any, the planes are made without storage, the device counts the
//!   texture (`Metrics::ycbcr_unstored_textures`) and a pass into it is refused at its start
//!   (`YCbCrPlanesGap::LinearStorage`). Over the same surface, an explicit render target must
//!   store both planes back into the buffer. The test prints the formats that lack linear storage.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::counters::OverCause;
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{floats, kernel_state, library, state, Buffers};
    use crate::tests::skips::skipped;
    use crate::tests::ycbcr_render::on_device::image_halfs;
    use crate::texture::{kept_features, linear_losses, TextureObject};
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, CommandQueue, ComputePipelineState, Device,
        DispatchType, Error, FunctionDescriptor, Gap, IndexClass, LoadAction, MemoryClass,
        PixelFormat, PrecisionNote, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, ScissorRect, StageSource,
        StorageElementCase, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
        YCbCrMatrix, YCbCrPlanesGap, YCbCrRange,
    };
    use ash::vk;
    use metal2vulkan_devtools::engine_dir;

    /// The textures' width and height.
    const SIDE: u32 = 128;
    /// The luma plane's rows' pitch, and the chroma plane's offset. A chroma plane's rows lie as
    /// far apart, a 10-bit 4:4:4 one's, longer, twice that ([`Rule::chroma_pitch`]).
    const PITCH: u64 = 256;
    const CHROMA: u64 = PITCH * SIDE as u64;
    /// The surface's bytes.
    const LEN: u64 = CHROMA + 2 * PITCH * SIDE as u64;

    /// The format features a converted target's plane, made for shader reads and writes, uses
    /// (the module docs): its copies, its sampling and linear filter, and its store's write
    /// through its storage view without a format.
    const STORE_KEPT: vk::FormatFeatureFlags2 = vk::FormatFeatureFlags2::from_raw(
        vk::FormatFeatureFlags2::TRANSFER_SRC.as_raw()
            | vk::FormatFeatureFlags2::TRANSFER_DST.as_raw()
            | vk::FormatFeatureFlags2::SAMPLED_IMAGE.as_raw()
            | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR.as_raw()
            | vk::FormatFeatureFlags2::STORAGE_IMAGE.as_raw()
            | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT.as_raw(),
    );

    /// The six formats.
    const FORMATS: [PixelFormat; 6] = [
        PixelFormat::YCBCR84202P,
        PixelFormat::YCBCR84222P,
        PixelFormat::YCBCR84442P,
        PixelFormat::YCBCR104202P,
        PixelFormat::YCBCR104222P,
        PixelFormat::YCBCR104442P,
    ];

    /// The six conversions.
    const CONVERSIONS: [(YCbCrRange, YCbCrMatrix); 6] = [
        (YCbCrRange::Video, YCbCrMatrix::Bt601),
        (YCbCrRange::Video, YCbCrMatrix::Bt709),
        (YCbCrRange::Video, YCbCrMatrix::Bt2020),
        (YCbCrRange::Full, YCbCrMatrix::Bt601),
        (YCbCrRange::Full, YCbCrMatrix::Bt709),
        (YCbCrRange::Full, YCbCrMatrix::Bt2020),
    ];

    /// One row of Metal's store: a code is `((offset << shift) + weights . n + (1 << (shift -
    /// 1))) >> shift`, clamped.
    #[derive(Clone, Copy, Debug)]
    struct Row {
        shift: u32,
        offset: i64,
        weights: [i64; 3],
    }

    /// Metal's store into the planes of a format and conversion (the module docs): its luma, Cb and
    /// Cr rows, its codes' bits and whether its chroma is half as wide, and half as tall.
    #[derive(Clone, Copy, Debug)]
    struct Rule {
        rows: [Row; 3],
        bits: u32,
        halved: [bool; 2],
    }

    impl Rule {
        /// The rule of `pf` over a surface of `range` and `matrix`. The full-range luma rows are
        /// `(2^b - 1) K / 2^26`, `K` the matrix's luma weights in units of `2^-15`; the 10-bit
        /// video luma and chroma rows four times the 8-bit ones.
        fn of(pf: PixelFormat, (range, matrix): (YCbCrRange, YCbCrMatrix)) -> Rule {
            let bits = match pf {
                PixelFormat::YCBCR104202P
                | PixelFormat::YCBCR104222P
                | PixelFormat::YCBCR104442P => 10,
                _ => 8,
            };
            let up = 1i64 << (bits - 8);
            let luma: [i64; 3] = match matrix {
                YCbCrMatrix::Bt601 => [9797, 19235, 3736],
                YCbCrMatrix::Bt709 => [6967, 23436, 2365],
                _ => [8608, 22217, 1943],
            };
            let video: [i64; 3] = match matrix {
                YCbCrMatrix::Bt601 => [33524, 65820, 12784],
                YCbCrMatrix::Bt709 => [23840, 80196, 8092],
                _ => [29456, 76024, 6648],
            };
            let chroma: [[i64; 3]; 2] = match (range, matrix) {
                (YCbCrRange::Video, YCbCrMatrix::Bt601) => {
                    [[-19380, -37964, 57344], [57344, -48056, -9288]]
                }
                (YCbCrRange::Video, YCbCrMatrix::Bt709) => {
                    [[-13144, -44200, 57344], [57344, -52092, -5252]]
                }
                (YCbCrRange::Video, _) => [[-16012, -41336, 57344], [57344, -52732, -4612]],
                (_, YCbCrMatrix::Bt601) => [[-22148, -43384, 65532], [65536, -54920, -10616]],
                (_, YCbCrMatrix::Bt709) => [[-15024, -50516, 65536], [65536, -59536, -6004]],
                _ => [[-18296, -47240, 65536], [65536, -60268, -5272]],
            };
            let y = match range {
                YCbCrRange::Full => Row {
                    shift: 26,
                    offset: 0,
                    weights: luma.map(|k| ((1 << bits) - 1) * k),
                },
                _ => Row {
                    shift: 20,
                    offset: 16 * up,
                    weights: video.map(|k| up * k),
                },
            };
            let c = |i: usize| Row {
                shift: 20,
                offset: 128 * up,
                weights: chroma[i].map(|k| up * k),
            };
            Rule {
                rows: [y, c(0), c(1)],
                bits,
                halved: match pf {
                    PixelFormat::YCBCR84202P | PixelFormat::YCBCR104202P => [true, true],
                    PixelFormat::YCBCR84222P | PixelFormat::YCBCR104222P => [true, false],
                    _ => [false, false],
                },
            }
        }

        /// The bytes between rows of the chroma plane.
        fn chroma_pitch(&self) -> u64 {
            match self.bits > 8 && !self.halved[0] {
                true => 2 * PITCH,
                false => PITCH,
            }
        }

        /// Each plane's first byte and the bytes between its rows, luma then chroma.
        fn layout(&self) -> [(u64, u64); 2] {
            [(0, PITCH), (CHROMA, self.chroma_pitch())]
        }

        /// The largest code.
        fn max(&self) -> i64 {
            (1 << self.bits) - 1
        }

        /// The unit a plane holds of `code`: the byte, or the 16-bit word of a 10-bit code in its
        /// high bits.
        fn unit(&self, code: i64) -> u16 {
            match self.bits {
                8 => code as u16,
                bits => (code << (16 - bits)) as u16,
            }
        }

        /// The code a plane's `unit` holds.
        fn code_of(&self, unit: u16) -> usize {
            match self.bits {
                8 => usize::from(unit),
                bits => usize::from(unit >> (16 - bits)),
            }
        }

        /// The sum of row `row` over steps `n`, before its rounding term.
        fn sum(&self, row: usize, n: [i64; 3]) -> i64 {
            let r = self.rows[row];
            (r.offset << r.shift) + (r.weights.iter().zip(n)).map(|(w, n)| w * n).sum::<i64>()
        }

        /// Row `row`'s code of one texel's steps `n`.
        fn code(&self, row: usize, n: [i64; 3]) -> i64 {
            let s = self.rows[row].shift;
            ((self.sum(row, n) + (1 << (s - 1))) >> s).clamp(0, self.max())
        }

        /// Row `row`'s code of a group's steps, `2^k` texels.
        fn mean(&self, row: usize, group: &[[i64; 3]]) -> i64 {
            let f = match self.bits {
                8 => 6,
                _ => 4,
            };
            let s = self.rows[row].shift;
            let t: i64 = group.iter().map(|&n| self.sum(row, n) >> (s - f)).sum();
            let k = group.len().ilog2();
            ((t + (1 << (f + k - 1))) >> (f + k)).clamp(0, self.max())
        }
    }

    /// The step `RoundEven(2048 h)` of the `half` of bits `h`, clamped to `[0, 1]` first, a NaN 0.
    fn step(h: u16) -> i64 {
        let (sign, e, f) = (h >> 15, i32::from((h >> 10) & 0x1F), f64::from(h & 0x3FF));
        if e == 0x1F {
            return if f != 0.0 || sign == 1 { 0 } else { 2048 };
        }
        if sign == 1 {
            return 0;
        }
        let value = match e {
            0 => f * 2f64.powi(-24),
            _ => (1.0 + f / 1024.0) * 2f64.powi(e - 15),
        };
        ((value.min(1.0) * 2048.0).round_ties_even()) as i64
    }

    /// The planes of a surface, as units, by row: the luma plane's `SIDE x SIDE`, and the
    /// chroma plane's pairs, Cb then Cr, of `chroma` across and down.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Planes {
        luma: Vec<u16>,
        chroma: Vec<[u16; 2]>,
        across: u32,
        down: u32,
    }

    /// A Shared buffer of both planes, at the start of a block of its own, holding `bytes`.
    fn surface(name: &str, device: &Device, bytes: &[u8]) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, LEN))
            .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
        let buffer = (device.new_buffer(block.id, 0, LEN, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"));
        let to = (buffer.contents()).expect("a Shared buffer's bytes");
        // SAFETY: the buffer is Shared and `LEN` bytes long, `bytes` as long, and no GPU work
        // uses it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.as_ptr(), LEN as usize) };
        buffer
    }

    /// The surface's bytes.
    fn bytes(surface: &Buffer) -> Vec<u8> {
        let from = (surface.contents()).expect("a Shared buffer's bytes");
        // SAFETY: the buffer is Shared, `LEN` bytes long, and no GPU work uses it.
        unsafe { std::slice::from_raw_parts(from.as_ptr(), LEN as usize) }.to_vec()
    }

    /// The units of `rule`'s planes in `bytes`.
    fn planes(rule: &Rule, bytes: &[u8]) -> Planes {
        let wide = rule.bits > 8;
        let unit = |at: u64| match wide {
            true => u16::from_le_bytes([bytes[at as usize], bytes[at as usize + 1]]),
            false => u16::from(bytes[at as usize]),
        };
        let size = 1 + u64::from(wide);
        let [across, down] = rule.halved.map(|halved| SIDE >> u32::from(halved));
        let at = |x: u32, y: u32| (u64::from(x), u64::from(y));
        Planes {
            luma: (0..SIDE)
                .flat_map(|y| (0..SIDE).map(move |x| at(x, y)))
                .map(|(x, y)| unit(y * PITCH + x * size))
                .collect(),
            chroma: (0..down)
                .flat_map(|y| (0..across).map(move |x| at(x, y)))
                .map(|(x, y)| {
                    let pair = CHROMA + y * rule.chroma_pitch() + 2 * x * size;
                    [unit(pair), unit(pair + size)]
                })
                .collect(),
            across,
            down,
        }
    }

    /// `rule`'s store of `halfs` ([`stored_steps`] of their steps).
    fn stored(rule: &Rule, halfs: &[[u16; 4]], before: &Planes, area: [[u32; 2]; 2]) -> Planes {
        let steps: Vec<_> = (halfs.iter())
            .map(|h| [step(h[0]), step(h[1]), step(h[2])])
            .collect();
        stored_steps(rule, &steps, before, area)
    }

    /// `rule`'s store of texels of `steps` (by row, `SIDE` across) over `before`: the luma texels
    /// inside `[x0, x1) x [y0, y1)`, and the chroma pairs of the box rounded out to whole groups
    /// for a subsampled plane; every other unit as `before` holds it.
    fn stored_steps(
        rule: &Rule,
        steps: &[[i64; 3]],
        before: &Planes,
        area: [[u32; 2]; 2],
    ) -> Planes {
        let [[x0, x1], [y0, y1]] = area;
        let n = |x: u32, y: u32| steps[(y * SIDE + x) as usize];
        let mut after = before.clone();
        for y in y0..y1 {
            for x in x0..x1 {
                after.luma[(y * SIDE + x) as usize] = rule.unit(rule.code(0, n(x, y)));
            }
        }
        let [tw, th] = rule.halved.map(|halved| 1 + u32::from(halved));
        let (c0, c1) = ([x0 / tw, y0 / th], [x1.div_ceil(tw), y1.div_ceil(th)]);
        for cy in c0[1]..c1[1] {
            for cx in c0[0]..c1[0] {
                let group: Vec<_> = (0..tw * th)
                    .map(|k| n(tw * cx + k % tw, th * cy + k / tw))
                    .collect();
                let pair = [1, 2].map(|row| match group[..] {
                    [n] => rule.code(row, n),
                    _ => rule.mean(row, &group),
                });
                after.chroma[(cy * after.across + cx) as usize] = pair.map(|c| rule.unit(c));
            }
        }
        after
    }

    /// `want` against `got`, naming the first unit of each plane that differs.
    fn check(name: &str, what: &str, got: &Planes, want: &Planes) {
        let first = (got.luma.iter().zip(&want.luma)).position(|(g, w)| g != w);
        if let Some(at) = first {
            let (x, y) = (at as u32 % SIDE, at as u32 / SIDE);
            panic!(
                "{name}: {what}: luma ({x}, {y}) holds {:#x}, not {:#x}",
                got.luma[at], want.luma[at]
            );
        }
        let first = (got.chroma.iter().zip(&want.chroma)).position(|(g, w)| g != w);
        if let Some(at) = first {
            let (x, y) = (at as u32 % got.across, at as u32 / got.across);
            panic!(
                "{name}: {what}: chroma ({x}, {y}) holds {:x?}, not {:x?}",
                got.chroma[at], want.chroma[at]
            );
        }
    }

    /// A splitmix64 stream, for the values and the surfaces' bytes.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Below `n`.
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// The values the full drawing writes, red, green, blue and alpha a texel, by row. Rows 0 to
    /// 95: whole 2 x 2 groups, in order, of `(0, 0, b)`, `(1, 1, b)`, `(r, 0, 0)` and `(r, 1, 1)`,
    /// each of `b` and `r` `4 k / 2048` for `k` from 0 to 512, then groups of random multiples of
    /// `1 / 2048` in `[0, 1]`. Rows 96 to 111 and the first texel of row 112: gray `k / 2048`
    /// for `k` from 0 to 2048. The rest of rows 112 to 127: [`SPECIALS`] in red, green and blue
    /// in turn, then random multiples of `1 / 1024` in `[-0.5, 1.5]`. Alpha is 1.
    fn values() -> Vec<[f32; 4]> {
        let side = SIDE as usize;
        let mut random = Random(0x5EED_C0DE);
        let mut texels = vec![[0.0f32, 0.0, 0.0, 1.0]; side * side];
        let step = |k: u64| k as f32 / 2048.0;
        let families = (0..4).flat_map(|family| {
            (0..=512u64).map(move |k| {
                let v = step(4 * k);
                match family {
                    0 => [0.0, 0.0, v],
                    1 => [1.0, 1.0, v],
                    2 => [v, 0.0, 0.0],
                    _ => [v, 1.0, 1.0],
                }
            })
        });
        let mut groups: Vec<[f32; 3]> = families.collect();
        let whole = (side / 2) * 48;
        while groups.len() < whole {
            groups.push([0, 1, 2].map(|_| step(random.below(2049))));
        }
        for (g, [r, gr, b]) in groups.into_iter().enumerate() {
            let (gx, gy) = (g % (side / 2), g / (side / 2));
            for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                texels[(2 * gy + j) * side + 2 * gx + i] = [r, gr, b, 1.0];
            }
        }
        for k in 0..=2048u64 {
            let v = step(k);
            texels[96 * side + k as usize] = [v, v, v, 1.0];
        }
        let specials = SPECIALS
            .iter()
            .flat_map(|&v| [[v, 0.5, 0.5, 1.0], [0.5, v, 0.5, 1.0], [0.5, 0.5, v, 1.0]]);
        let rest = &mut texels[96 * side + 2049..];
        let mut specials = specials.chain(std::iter::from_fn(|| {
            let mut v = || (random.below(2049) as f32) / 1024.0 - 0.5;
            Some([v(), v(), v(), 1.0])
        }));
        for texel in rest.iter_mut() {
            *texel = specials.next().expect("an endless stream");
        }
        texels
    }

    /// The values of channels a store clamps, or that lie between steps: a NaN, the infinities,
    /// a negative zero, the largest `half`s, the smallest denormal, values past `[0, 1]`, and
    /// steps' halves above and below.
    const SPECIALS: [f32; 14] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        65504.0,
        -65504.0,
        5.960_464_5e-8,
        1.0,
        1.000_976_6,
        -0.000_488_281_25,
        0.5,
        0.000_244_140_62,
        0.999_755_86,
        0.250_122_07,
    ];

    /// `rt6_fill_rgba32float`'s pipeline into a target of `pf`.
    fn fill(device: &Device, name: &str, pf: PixelFormat) -> RenderPipelineState {
        let fills = library(&engine_dir().join("rt6_samples.ll"));
        let function = |entry| {
            StageSource::Function(FunctionDescriptor::new(
                fills.function(entry).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
        d.fragment = Some(function("rt6_fill_rgba32float"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
        state(name, device, &d)
    }

    /// A texture of `pf` over `surface`'s planes at index `at`, of render-target and shader-read
    /// usage, converting by `conversion`.
    fn target(
        name: &str,
        surface: &Buffer,
        pf: PixelFormat,
        conversion: (YCbCrRange, YCbCrMatrix),
        at: u32,
    ) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
        d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
        let planes = Rule::of(pf, conversion).layout();
        (surface.new_ycbcr_texture(&d, Some(at), planes, conversion))
            .unwrap_or_else(|error| panic!("{name}: the texture: {error}"))
    }

    /// A pass into `texture`, attachment 0, loaded by `load` and stored.
    fn pass(texture: &Texture, load: LoadAction) -> RenderPassDescriptor {
        let mut pass = RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(texture.clone());
        color.load_action = load;
        color.clear_color = ClearColor::new(0.25, 0.5, 0.75, 1.0);
        color.store_action = StoreAction::Store;
        pass
    }

    /// `pass` on `device` through `queue`, its encoder given to `draw` before it ends, run to its
    /// completion.
    fn run(
        name: &str,
        queue: &CommandQueue,
        pass: &RenderPassDescriptor,
        draw: impl FnOnce(&mut RenderCommandEncoder),
    ) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(pass))
            .unwrap_or_else(|error| panic!("{name}: the pass: {error}"));
        draw(&mut encoder);
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    /// Draws `state`'s full-screen fill of `values` (`SIDE` across) through `scissor`, the whole
    /// render area where `None`.
    fn drawn(
        name: &str,
        encoder: &mut RenderCommandEncoder,
        state: &RenderPipelineState,
        (values, shape): (&Buffer, &Buffer),
        scissor: Option<[u64; 4]>,
    ) {
        let drew = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        drew(encoder.set_render_pipeline_state(state));
        drew(encoder.set_fragment_buffer(Some(values), 0, 0));
        drew(encoder.set_fragment_buffer(Some(shape), 0, 1));
        if let Some([x, y, width, height]) = scissor {
            encoder.set_scissor_rect(ScissorRect {
                x,
                y,
                width,
                height,
            });
        }
        drew(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
    }

    /// Random bytes of a surface, each 10-bit word's low six bits `100101` where `rule`'s units
    /// are words.
    fn random_bytes(rule: &Rule, random: &mut Random) -> Vec<u8> {
        let mut bytes: Vec<u8> = (0..LEN).map(|_| random.below(256) as u8).collect();
        if rule.bits > 8 {
            for word in bytes.chunks_mut(2) {
                word[0] = (word[0] & 0xC0) | 0b10_0101;
            }
        }
        bytes
    }

    /// Each converted format under each conversion, cleared and drawn whole, stores into its
    /// planes [`Rule`]'s codes of its image of floats; the planes of `444f`, `xf20`, `xf22` and
    /// `xf44` under BT.601 hold every 8-bit code and every 10-bit word in each channel (the module
    /// docs).
    #[test]
    fn every_device_stores_metal_s_codes_of_a_converted_pass_into_its_planes() {
        let values = values();
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let count = (FORMATS.len() * CONVERSIONS.len()) as u32;
            let _grant = (device.grant_indices(IndexClass::Texture, first, count))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut buffers = Buffers::sized(&device, 2 * 16 * u64::from(SIDE * SIDE));
            let fills = (buffers.of(&device, &floats(&flat)), {
                let shape = [SIDE.to_le_bytes(), 1u32.to_le_bytes()].concat();
                buffers.of(&device, &shape)
            });
            let mut at = first;
            let mut whole = Vec::new();
            for pf in FORMATS {
                let state = fill(&device, name, pf);
                for conversion in CONVERSIONS {
                    let rule = Rule::of(pf, conversion);
                    let what = format!("{pf:?} under {conversion:?}");
                    let surface = surface(name, &device, &vec![0x5A; LEN as usize]);
                    let texture = target(name, &surface, pf, conversion, at);
                    at += 1;
                    let before = planes(&rule, &bytes(&surface));
                    let cleared = pass(&texture, LoadAction::Clear);
                    // The store works Metal's code in integers, and the device rounds the
                    // plane's value, the code over its maximum, to the plane's code, which Vulkan
                    // lets be either code nearest it: the pass carries that note alone.
                    let notes: Vec<_> = cleared.precision_notes().into_iter().collect();
                    assert_eq!(
                        notes,
                        [PrecisionNote::DeviceColorConversion],
                        "{name}: {what}: the pass's notes"
                    );
                    run(name, &queue, &cleared, |encoder| {
                        drawn(name, encoder, &state, (&fills.0, &fills.1), None)
                    });
                    let halfs = image_halfs(name, &device, &queue, &texture);
                    let want = stored(&rule, &halfs, &before, [[0, SIDE], [0, SIDE]]);
                    let got = planes(&rule, &bytes(&surface));
                    check(name, &what, &got, &want);
                    let every = conversion == (YCbCrRange::Full, YCbCrMatrix::Bt601)
                        && !matches!(pf, PixelFormat::YCBCR84202P | PixelFormat::YCBCR84222P);
                    if every {
                        let max = rule.max() as usize + 1;
                        let mut seen = [vec![false; max], vec![false; max], vec![false; max]];
                        for &unit in &got.luma {
                            seen[0][rule.code_of(unit)] = true;
                        }
                        for pair in &got.chroma {
                            for (c, &unit) in pair.iter().enumerate() {
                                seen[1 + c][rule.code_of(unit)] = true;
                            }
                        }
                        let held = seen.map(|s| s.iter().filter(|&&s| s).count());
                        assert_eq!(held, [max; 3], "{name}: {what}: the codes held");
                        whole.push(format!("{pf:?} {max} codes"));
                    }
                }
            }
            println!(
                "{name}: {count} converted passes stored Metal's codes; every code and word \
                 round-tripped: {}",
                whole.join(", ")
            );
        });
    }

    /// A draw of our probe: the texture's format, its surface's range and matrix, the bytes the
    /// generator filled first, its seed, and the FNV-1a digest of the codes Metal stored, as
    /// little-endian 16-bit words: the luma codes by row, then the chroma pairs by row.
    type Probed = (PixelFormat, (YCbCrRange, YCbCrMatrix), u32, u64, u32);

    /// Our probe's draws of random `float`s on an Apple M4 under macOS 27.0.1, `SIDE` square.
    const PROBED: [Probed; 7] = {
        const VIDEO_601: (YCbCrRange, YCbCrMatrix) = (YCbCrRange::Video, YCbCrMatrix::Bt601);
        const FULL_709: (YCbCrRange, YCbCrMatrix) = (YCbCrRange::Full, YCbCrMatrix::Bt709);
        use PixelFormat as P;
        [
            (P::YCBCR104202P, VIDEO_601, 49152, 9421, 0x97e7_9cdd),
            (P::YCBCR104202P, FULL_709, 49152, 9424, 0x4163_03cc),
            (P::YCBCR104222P, VIDEO_601, 65536, 9427, 0x400c_8554),
            (P::YCBCR104222P, FULL_709, 65536, 9428, 0x9a24_9e19),
            (P::YCBCR104442P, VIDEO_601, 98304, 9409, 0x936a_163e),
            (P::YCBCR104442P, FULL_709, 98304, 9417, 0xb234_96ee),
            (P::YCBCR84442P, VIDEO_601, 49152, 9431, 0xee71_6133),
        ]
    };

    /// The values of the probe's draw of `seed`, by its own generator, which filled `filled` bytes
    /// first: each channel in `[-0.25, 1.25]`, most within three `f32` steps of a tie of a grid.
    fn probed_values(seed: u64, filled: u32) -> Vec<[f32; 4]> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 33
        };
        for _ in 0..filled {
            next();
        }
        let mut channel = || {
            let ulps = (next() % 7) as i32 - 3;
            let (kind, k) = (next() % 8, next());
            let tie = |count: u64, over: f32| {
                let tie = ((k % count) as f32 + 0.5) / over;
                f32::from_bits(tie.to_bits().wrapping_add_signed(ulps))
            };
            match kind {
                0 => tie(1024, 2048.0),
                1 => tie(2048, 2048.0),
                2 => tie(4096, 4096.0),
                3 => tie(8192, 8192.0),
                4 => tie(1023, 1023.0),
                5 => half_value((k % 0x3c01) as u16),
                6 => (k % (1 << 24)) as f32 / (1 << 24) as f32,
                _ => (k % 6145) as f32 / 4096.0 - 0.25,
            }
        };
        (0..SIDE * SIDE)
            .map(|_| [channel(), channel(), channel(), 1.0])
            .collect()
    }

    /// The value of the finite, positive `half` of bits `h`.
    fn half_value(h: u16) -> f32 {
        let (e, f) = (i32::from(h >> 10), f32::from(h & 0x3FF));
        match e {
            0 => f * 2f32.powi(-24),
            _ => (1.0 + f / 1024.0) * 2f32.powi(e - 15),
        }
    }

    /// Each of our probe's draws ([`PROBED`]) stores the codes Metal stored of it.
    #[test]
    fn every_device_stores_the_codes_metal_stored_of_drawn_floats() {
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, PROBED.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            for (at, (pf, conversion, filled, seed, metal)) in (first..).zip(PROBED) {
                let flat: Vec<f32> = (probed_values(seed, filled).into_iter().flatten()).collect();
                let mut buffers = Buffers::sized(&device, 2 * 16 * u64::from(SIDE * SIDE));
                let fills = (buffers.of(&device, &floats(&flat)), {
                    let shape = [SIDE.to_le_bytes(), 1u32.to_le_bytes()].concat();
                    buffers.of(&device, &shape)
                });
                let state = fill(&device, name, pf);
                let rule = Rule::of(pf, conversion);
                let surface = surface(name, &device, &vec![0x5A; LEN as usize]);
                let texture = target(name, &surface, pf, conversion, at);
                run(
                    name,
                    &queue,
                    &pass(&texture, LoadAction::Clear),
                    |encoder| drawn(name, encoder, &state, (&fills.0, &fills.1), None),
                );
                let got = planes(&rule, &bytes(&surface));
                let units = got.luma.iter().chain(got.chroma.iter().flatten());
                let digest = units
                    .flat_map(|&unit| (rule.code_of(unit) as u16).to_le_bytes())
                    .fold(2_166_136_261u32, |h, byte| {
                        (h ^ u32::from(byte)).wrapping_mul(16_777_619)
                    });
                assert_eq!(
                    digest, metal,
                    "{name}: {pf:?} under {conversion:?}, seed {seed}"
                );
            }
            println!("{name}: {} probed draws stored Metal's codes", PROBED.len());
        });
    }

    /// One dispatch of `write` over every texel of `texture`, its values in `fills`, in a command
    /// buffer of its own, finished: the encoder's answer.
    fn written(
        name: &str,
        queue: &CommandQueue,
        write: &ComputePipelineState,
        texture: &Texture,
        fills: &(Buffer, Buffer),
    ) -> Result<(), Error> {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        let answer = (encoder.set_compute_pipeline_state(write))
            .and_then(|()| encoder.set_texture(Some(texture), 0))
            .and_then(|()| encoder.set_buffer(Some(&fills.0), 0, 0))
            .and_then(|()| encoder.set_buffer(Some(&fills.1), 0, 1))
            .and_then(|()| encoder.dispatch_threadgroups([SIDE / 8, SIDE / 8, 1], [8, 8, 1]));
        encoder.end_encoding();
        ran(name, &command_buffer);
        answer
    }

    /// A kernel's write of every texel of a 4:4:4 texture held as its planes stores into both (the
    /// module docs): Metal's kernel writes them (the conformance cases
    /// `two-plane-usage-ycbcr8-444-*` and `two-plane-usage-rgb8-444-*`, an Apple M3 Max, macOS
    /// 27.0.1), where it leaves a 4:2:0 one's as they are (`tests::storage_element`).
    #[test]
    fn every_device_stores_a_kernel_s_write_into_both_planes_of_a_444_texture() {
        const YCBCR: PixelFormat = PixelFormat::YCBCR84442P;
        const RGB: PixelFormat = PixelFormat::RGB84442P;
        let values = values();
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        let step = |v: f32| match v.is_nan() {
            true => 0,
            false => (f64::from(v.clamp(0.0, 1.0)) * 2048.0).round_ties_even() as i64,
        };
        let steps: Vec<[i64; 3]> = (values.iter())
            .map(|v| [step(v[0]), step(v[1]), step(v[2])])
            .collect();
        let kernels = library(&engine_dir().join("xr_two_planes.ll"));
        let read_write = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let every = read_write | TextureUsage::RENDER_TARGET;
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 32))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let write = kernel_state(&device, &kernels, "xr2p_write_float");
            let mut buffers = Buffers::sized(&device, 2 * 16 * u64::from(SIDE * SIDE));
            let fills = (
                buffers.of(&device, &floats(&flat)),
                buffers.of(&device, &SIDE.to_le_bytes()),
            );
            let lacks = [vk::Format::R8_UNORM, vk::Format::R8G8_UNORM]
                .into_iter()
                .any(|format| lacks_storage(&device, format));
            let bt601 = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let mut cases: Vec<_> = (CONVERSIONS.into_iter())
                .map(|conversion| (YCBCR, conversion, read_write, false))
                .collect();
            for usage in [TextureUsage::SHADER_WRITE, every, TextureUsage::UNKNOWN] {
                cases.push((YCBCR, bt601, usage, false));
            }
            for usage in [read_write, every, TextureUsage::UNKNOWN] {
                cases.push((RGB, bt601, usage, false));
            }
            for pf in [YCBCR, RGB] {
                cases.push((pf, bt601, read_write, true));
            }
            let mut at = first..first + 32;
            let mut next = || at.next().expect("an index of the grant");
            let refused = |answer: &Result<(), Error>, pf| {
                matches!(answer, Err(Error::Unsupported(Gap::StorageElement {
                    slot: Some(0),
                    pixel_format,
                    case: StorageElementCase::Absent,
                    ..
                })) if *pixel_format == pf)
            };
            for (pf, conversion, usage, view) in cases {
                let what = format!("{pf:?} under {conversion:?} of {usage:?}, a view {view}");
                let surface = surface(name, &device, &vec![0x5A; LEN as usize]);
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
                d.usage = usage;
                let layout = [(0, PITCH), (CHROMA, PITCH)];
                let texture = (surface.new_ycbcr_texture(&d, Some(next()), layout, conversion))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the texture: {error}"));
                let viewed = |pf, at| {
                    (texture.new_texture_view(pf, TextureType::Type2D, 0..1, 0..1, Some(at)))
                        .unwrap_or_else(|error| panic!("{name}: {what}: a view: {error}"))
                };
                let target = match view {
                    true => viewed(pf, next()),
                    false => texture.clone(),
                };
                let answer = written(name, &queue, &write, &target, &fills);
                if usage == TextureUsage::UNKNOWN && lacks {
                    assert!(refused(&answer, pf), "{name}: {what}: {answer:?}");
                    println!("{name}: {what}: refused, its planes' linear tiling takes no store");
                    continue;
                }
                answer.unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                let rule = Rule::of(YCBCR, conversion);
                let held = bytes(&surface);
                let got = planes(&rule, &held);
                for row in 0..u64::from(SIDE) {
                    let pad =
                        (row * PITCH + u64::from(SIDE)) as usize..((row + 1) * PITCH) as usize;
                    assert!(
                        held[pad].iter().all(|&b| b == 0x5A),
                        "{name}: {what}: the bytes past luma row {row}"
                    );
                }
                if pf == YCBCR {
                    let want = stored_steps(&rule, &steps, &got, [[0, SIDE], [0, SIDE]]);
                    check(name, &what, &got, &want);
                } else {
                    // The device's conversion: either code nearest the value, and a NaN's its own.
                    for (k, value) in values.iter().enumerate() {
                        let codes = [got.chroma[k][1], got.luma[k], got.chroma[k][0]];
                        for (c, code) in codes.into_iter().enumerate() {
                            let v = value[c].clamp(0.0, 1.0);
                            let off = f64::from(code) - f64::from(v) * 255.0;
                            assert!(
                                v.is_nan() || off.abs() <= 0.501,
                                "{name}: {what}: texel {k}, channel {c}: {v} stores {code}"
                            );
                        }
                    }
                }
                if pf == YCBCR && view {
                    let twin = viewed(PixelFormat::YCBCR84442PSRGB, next());
                    (written(name, &queue, &write, &twin, &fills))
                        .unwrap_or_else(|error| panic!("{name}: a view in the twin: {error}"));
                    let got = planes(&rule, &bytes(&surface));
                    // Every code of the conformance case
                    // `ycbcr-converted-targets-444v-601-srgb-written` is Metal's; here the greys'.
                    for (k, value) in values.iter().enumerate() {
                        let [v, g, b, _] = *value;
                        if (v, v) != (g, b) {
                            continue;
                        }
                        let v = f64::from(v);
                        let encoded = match v <= 0.0031308 {
                            true => 12.92 * v,
                            false => 1.055 * v.powf(1.0 / 2.4) - 0.055,
                        };
                        let off = f64::from(got.luma[k]) - encoded * 255.0;
                        assert!(off.abs() <= 1.01, "{name}: a grey {v} of the twin: {off}");
                        let pair = got.chroma[k].map(i64::from);
                        assert!(
                            pair.iter().all(|c| (127..=129).contains(c)),
                            "{name}: a grey {v} of the twin: {pair:?}"
                        );
                    }
                }
            }
            println!("{name}: 4:4:4 textures written by a kernel into both planes");
        });
    }

    /// A loaded pass stores the box its draws' scissors cover, and every other byte of the surface
    /// keeps its value; draws through an empty scissor and through one past the render area add
    /// nothing, and a loaded pass with no draw stores nothing (the module docs).
    #[test]
    fn every_device_stores_a_loaded_converted_pass_inside_its_draws_box_alone() {
        let values = values();
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        let cases = [
            (
                PixelFormat::YCBCR104202P,
                (YCbCrRange::Video, YCbCrMatrix::Bt601),
            ),
            (
                PixelFormat::YCBCR84202P,
                (YCbCrRange::Video, YCbCrMatrix::Bt601),
            ),
            (
                PixelFormat::YCBCR84222P,
                (YCbCrRange::Video, YCbCrMatrix::Bt709),
            ),
            (
                PixelFormat::YCBCR104222P,
                (YCbCrRange::Full, YCbCrMatrix::Bt2020),
            ),
            (
                PixelFormat::YCBCR84442P,
                (YCbCrRange::Full, YCbCrMatrix::Bt709),
            ),
            (
                PixelFormat::YCBCR104442P,
                (YCbCrRange::Full, YCbCrMatrix::Bt601),
            ),
        ];
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, cases.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut buffers = Buffers::sized(&device, 2 * 16 * u64::from(SIDE * SIDE));
            let fills = (buffers.of(&device, &floats(&flat)), {
                let shape = [SIDE.to_le_bytes(), 1u32.to_le_bytes()].concat();
                buffers.of(&device, &shape)
            });
            let fills = (&fills.0, &fills.1);
            let mut random = Random(0xB0C5);
            for (at, (pf, conversion)) in (first..).zip(cases) {
                let state = fill(&device, name, pf);
                let rule = Rule::of(pf, conversion);
                let what = format!("{pf:?} under {conversion:?}");
                let original = random_bytes(&rule, &mut random);
                let surface = surface(name, &device, &original);
                let texture = target(name, &surface, pf, conversion, at);

                // A render area of 96 x 96; draws through scissors at (40, 40) of 4 x 4 and at
                // (9, 13) of 5 x 3, through an empty one and through one past the area: the box
                // [9, 44) x [13, 44) stored, every other byte kept.
                let mut loaded = pass(&texture, LoadAction::Load);
                (loaded.render_target_width, loaded.render_target_height) = (96, 96);
                run(name, &queue, &loaded, |encoder| {
                    for scissor in [
                        [40, 40, 4, 4],
                        [100, 100, 8, 8],
                        [9, 13, 5, 3],
                        [60, 60, 0, 0],
                    ] {
                        drawn(name, encoder, &state, fills, Some(scissor));
                    }
                });
                let halfs = image_halfs(name, &device, &queue, &texture);
                let before = planes(&rule, &original);
                let want = stored(&rule, &halfs, &before, [[9, 44], [13, 44]]);
                let got = bytes(&surface);
                check(name, &what, &planes(&rule, &got), &want);
                // Every byte past the planes' units, the rows' padding, as it was.
                let units = |bytes: &[u8]| {
                    let mut kept = bytes.to_vec();
                    let size = 1 + usize::from(rule.bits > 8);
                    for y in 0..SIDE as usize {
                        let row = y * PITCH as usize;
                        kept[row..row + SIDE as usize * size].fill(0);
                        let [pairs, rows] =
                            rule.halved.map(|halved| SIDE as usize >> u32::from(halved));
                        if y < rows {
                            let chroma = CHROMA as usize + y * rule.chroma_pitch() as usize;
                            kept[chroma..chroma + 2 * pairs * size].fill(0);
                        }
                    }
                    kept
                };
                assert!(
                    units(&got) == units(&original),
                    "{name}: {what}: a byte past the planes' units changed"
                );

                // Only draws through an empty scissor and one past the area: nothing stored.
                let kept = got;
                run(name, &queue, &loaded, |encoder| {
                    for scissor in [[100, 100, 8, 8], [60, 60, 0, 0]] {
                        drawn(name, encoder, &state, fills, Some(scissor));
                    }
                });
                assert!(
                    bytes(&surface) == kept,
                    "{name}: {what}: draws that add nothing to the box stored"
                );

                // No draw, the rendering begun by a draw into a second attachment: nothing stored.
                let mut beside = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    SIDE,
                    SIDE,
                );
                beside.usage = TextureUsage::RENDER_TARGET;
                let other = (device.new_texture_for_views(&beside))
                    .unwrap_or_else(|error| panic!("{name}: a second target: {error}"));
                let mut both = pass(&other, LoadAction::Clear);
                let c = &mut both.color_attachments[1];
                c.texture = Some(texture.clone());
                c.load_action = LoadAction::Load;
                c.store_action = StoreAction::Store;
                run(name, &queue, &both, |_| {});
                assert!(
                    bytes(&surface) == kept,
                    "{name}: {what}: a loaded pass with no draw stored"
                );
            }
            println!("{name}: loaded converted passes stored their draws' box alone");
        });
    }
    /// Each converted format's render target over a Shared buffer lays each plane in place
    /// wherever its linear tiling keeps [`STORE_KEPT`] of its optimal tiling's features (the
    /// module docs).
    #[test]
    fn every_device_lays_a_converted_target_s_planes_in_place_where_the_store_s_writes_hold() {
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, FORMATS.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let read = vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT;
            let mut held = Vec::new();
            for (at, pf) in (first..).zip(FORMATS) {
                let surface = surface(name, &device, &vec![0x5A; LEN as usize]);
                let texture = target(name, &surface, pf, conversion, at);
                let (_, chroma, _) = texture.ycbcr_target().expect("a converted target");
                for (plane, t) in [("luma", &texture), ("chroma", &chroma)] {
                    let cause = t.copied_over().map(|(_, copy)| copy.kind.cause);
                    let mut store_lost = vk::FormatFeatureFlags2::empty();
                    let mut read_lost = vk::FormatFeatureFlags2::empty();
                    for (format, _) in linear_losses(t) {
                        let (linear, optimal) = device.core().format_features(format);
                        store_lost |= optimal & STORE_KEPT & !linear;
                        read_lost |= optimal & read & !linear;
                    }
                    let form = match cause {
                        Some(cause) => format!("the counted copy for {cause:?}"),
                        None => "in place".to_owned(),
                    };
                    println!(
                        "{name}: {pf:?} {plane}: {form}; its linear tiling lacks {:#x} of the \
                         store's features and {:#x} of the read",
                        store_lost.as_raw(),
                        read_lost.as_raw()
                    );
                    if store_lost.is_empty() {
                        assert_ne!(
                            cause,
                            Some(OverCause::LinearFeatures),
                            "{name}: {pf:?} {plane}: its linear tiling keeps the store's features"
                        );
                    }
                    if !read_lost.is_empty() {
                        held.push(format!("{pf:?} {plane} ({form})"));
                    }
                }
            }
            println!(
                "{name}: converted planes whose linear tiling lacks the read: [{}]",
                held.join(", ")
            );
        });
    }

    /// Each format's texture of Metal's unknown usage over a Shared buffer, which a pass may render
    /// and which a video surface's texture that is only ever sampled takes, makes no plane the
    /// counted copy for its linear tiling's features (`OverCause::LinearFeatures`), the form it
    /// would take at each use, whatever that tiling lacks of what the
    /// storage usage asks of it ([`storage_asked`]): where it lacks any of it, its planes are made
    /// without storage, as those of a texture that never renders are, the device counts it, and a
    /// pass into it is refused at its start. An explicit render target over the same bytes is
    /// that counted copy exactly for each plane whose linear tiling lacks the storage, and stores
    /// the clear's codes in the buffer.
    #[test]
    fn every_device_copies_converted_planes_for_their_store_only_for_an_explicit_target() {
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let count = FORMATS.len() as u32;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 2 * count))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let counted = || device.counters().metrics().ycbcr_unstored_textures;
            let before = counted();
            let mut unstored = Vec::new();
            let mut copied = Vec::new();
            for (at, pf) in (first..).zip(FORMATS) {
                let surface = surface(name, &device, &vec![0x5A; LEN as usize]);
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
                d.usage = TextureUsage::UNKNOWN;
                let layout = Rule::of(pf, conversion).layout();
                let texture = (surface.new_ycbcr_texture(&d, Some(at), layout, conversion))
                    .unwrap_or_else(|error| panic!("{name}: {pf:?}: the texture: {error}"));
                let chroma = (texture.object().plane_texture()).expect("a chroma plane");
                let mut lacks = false;
                for (plane, cause, formats) in [
                    ("luma", texture.copied_over(), linear_losses(&texture)),
                    ("chroma", chroma.copied_over(), linear_losses(chroma)),
                ] {
                    let cause = cause.map(|(_, copy)| copy.kind.cause);
                    for (format, _) in formats {
                        lacks |= lacks_storage(&device, format);
                    }
                    assert_ne!(
                        cause,
                        Some(OverCause::LinearFeatures),
                        "{name}: {pf:?} {plane}: a texture that may render takes the counted \
                         copy for the store"
                    );
                }
                if lacks {
                    unstored.push(format!("{pf:?}"));
                    let attempt = queue.command_buffer().expect("a command buffer");
                    let loaded = pass(&texture, LoadAction::Load);
                    let refused =
                        (attempt.render_command_encoder(&loaded)).map(|e| e.end_encoding());
                    let linear_storage = Gap::YCbCrPlanes {
                        pixel_format: pf,
                        cause: YCbCrPlanesGap::LinearStorage,
                    };
                    assert!(
                        matches!(refused, Err(Error::Unsupported(gap)) if gap == linear_storage),
                        "{name}: {pf:?}: a pass into planes that take no store: {refused:?}"
                    );
                }

                // Only the usage changes. A clear must reach the buffer even if either plane
                // needs a copy for its storage view. Only the unknown usage can count as unstored.
                d.usage = TextureUsage::RENDER_TARGET;
                let explicit = surface
                    .new_ycbcr_texture(&d, Some(at + count), layout, conversion)
                    .unwrap_or_else(|error| panic!("{name}: {pf:?}: the explicit target: {error}"));
                let explicit_chroma = (explicit.object().plane_texture()).expect("a chroma plane");
                for (plane, cause, formats) in [
                    ("luma", explicit.copied_over(), linear_losses(&explicit)),
                    (
                        "chroma",
                        explicit_chroma.copied_over(),
                        linear_losses(explicit_chroma),
                    ),
                ] {
                    let cause = cause.map(|(_, copy)| copy.kind.cause);
                    let lacking =
                        (formats.into_iter()).any(|(format, _)| lacks_storage(&device, format));
                    assert_eq!(
                        cause == Some(OverCause::LinearFeatures),
                        lacking,
                        "{name}: {pf:?} {plane}: an explicit target is the counted copy for its \
                         store exactly where the plane's linear tiling lacks the storage: {cause:?}"
                    );
                    if lacking {
                        copied.push(format!("{pf:?} {plane}"));
                    }
                }
                let rule = Rule::of(pf, conversion);
                let original = planes(&rule, &bytes(&surface));
                run(name, &queue, &pass(&explicit, LoadAction::Clear), |_| {});
                let got = planes(&rule, &bytes(&surface));
                let halfs = image_halfs(name, &device, &queue, &explicit);
                let want = stored(&rule, &halfs, &original, [[0, SIDE], [0, SIDE]]);
                check(name, &format!("{pf:?} explicit target"), &got, &want);
            }
            assert_eq!(
                counted() - before,
                unstored.len() as u64,
                "{name}: the textures counted as made with planes that take no store"
            );
            println!(
                "{name}: converted textures whose planes' linear tiling lacks the storage: [{}]",
                unstored.join(", ")
            );
            println!(
                "{name}: explicit targets' planes that are the counted copy for their store: [{}]",
                copied.join(", ")
            );
        });
    }

    /// Whether the linear tiling of a plane lacks storage features its optimal tiling has.
    pub(crate) fn lacks_storage(device: &Device, format: vk::Format) -> bool {
        let (linear, optimal) = device.core().format_features(format);
        !linear.contains(optimal & storage_asked(format))
    }

    /// What an image's storage usage asks of `format`'s linear tiling beside its copies
    /// (`texture::kept_features`): the storage image, and its reads and writes without a format.
    fn storage_asked(format: vk::Format) -> vk::FormatFeatureFlags2 {
        let storage = kept_features(format, vk::ImageUsageFlags::STORAGE);
        storage & !kept_features(format, vk::ImageUsageFlags::empty())
    }
}
