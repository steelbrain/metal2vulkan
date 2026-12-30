//! Words a wrong answer would leave unremarked: numbers of kernels a program sees only in what it
//! draws or computes from them.
//!
//! - `constants-gathered-before-a-run`: program-scope constants made of function constants by
//!   functions, tables, conversions, bit-fields and copies, for three sets of values, with a
//!   constant that has no value asked about.
//! - `fields-at-odd-places`: the high halves of products of short integers, vectors of 64-bit
//!   integers in packed structures and in threadgroup memory, and packed fields that start between
//!   two words.
//! - `words-moved-and-held`: atomics of a buffer a word chooses, structures moved between buffers
//!   bound and named, pointers that choose between a program-scope table and a buffer, and loops of
//!   every kind over threadgroup memory.
//! - `texels-of-lines-and-samples`: signed 16-bit texels stored to a texture buffer, one sample of
//!   four that a word names, a texel stored and read back by atomics, and levels a word names of a
//!   texture and of one over a buffer's rows.
//! - `blends-of-channels-held-apart`: sixteen blends, of every operation and of the factors that
//!   read a blend color, a second output, a destination or a saturated alpha, into targets whose
//!   channels or codes no Vulkan image holds as Metal does: `A8Unorm`, `ARGB8Unorm`, `BGR10_XR` and
//!   `BGRA10_XR`. Each blend's colors are 64ths whose answers lie well apart from a tie between two
//!   codes of any of the four.
//! - `blend-colors-over-extended-ranges`: blends by the encoder's blend color and its alpha, as the
//!   source's factor and the destination's, into `BGR10_XR`, `BGRA10_XR` and their `_sRGB` twins:
//!   by a color in `[0, 1]`, by one with a channel past each end of what the formats hold, and by
//!   three set one after another in an encoder. Fades by the color and by its alpha, which take one
//!   of the two by as much as they take less of the other: by a color in `[0, 1]`, by one a little
//!   past both ends, twice in one draw over `BGR10_XR`, and beside an `RGBA8Unorm` attachment that
//!   fades by the same color. Their answers lie apart from a tie too.
//! - `words-stages-hand-on`: signed integers from a vertex and from a mesh function and of a target
//!   read back, a clip distance, a depth and a buffer write beside a discard, and the sample mask
//!   of each run of a function run once a sample.
//! - `samples-a-word-nudges`: samples and gathers whose texel offset is a word on one axis and the
//!   source's on the other, at stated levels, gradients and biases, and samples of ten-bit planes
//!   through samplers the source states, a constant offset beside each. Each texel is a number of
//!   its own or an end of its range, and each weight a quarter or three, so no filter rounds.
//! - `what-a-quadgroup-shares`: every function by which the threads of a quadgroup give one another
//!   values, in a kernel and over the whole quads of a draw.
//! - `points-of-a-rate-map`: points a kernel maps from the screen to a rate map's pixels and back,
//!   in each layer of the map of [`super::rate_map_decoders`].
//! - `places-in-a-quadgroup`: the quadgroup each thread of a threadgroup lies in and its place there,
//!   counted so that the order a GPU numbers them in is not compared, and how many quadgroups a
//!   whole threadgroup and a shorter last one have.
//! - `ten-bit-codes-unpacked`: words of signed and unsigned ten-bit codes.
//! - `words-unpacked-to-halves`: words of 8-, 16-, 10- and 5-bit normalized numbers, unpacked by each
//!   function that answers `half`s.
//! - `squared-lengths-and-curves`: squared lengths and distances, determinants, and the points and
//!   both derivatives of the Bezier, B-spline, Hermite and Catmull-Rom curves, of whole numbers
//!   whose answers are whole numbers of 64ths.
//!
//! # Why this family is safe
//!
//! One dispatch or one draw a row, of at most 16 threads or pixels, or 256 threads that each write
//! words of their own. Each loop's count is in the
//! source or is a word below 16, each access lies inside its buffer or texture, and no thread waits
//! for another but at a barrier all of its threadgroup reach.

use crate::case::{Abort, Case, Handle};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    Blend, BlendColorChannels, ColorState, MeshPipelineSpec, OverBuffer, PassColor, PassDepth,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::shader_programs::{
    answer, f32s, given, reconvergence_notice, u32s, Buffer, Row, ShaderPrograms, Word,
};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element::{self, F16, F32, I16, I32, U16, U32, U8};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, CompareFunction, DataType, PixelFormat, PrimitiveType,
    TextureUsage,
};

/// A case's name and its rows.
type Program = (&'static str, fn() -> Vec<Row>);

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    let programs: [Program; 8] = [
        ("constants-gathered-before-a-run", gathered),
        ("fields-at-odd-places", placed),
        ("words-moved-and-held", moved),
        ("points-of-a-rate-map", mapped),
        ("places-in-a-quadgroup", quad_places),
        ("ten-bit-codes-unpacked", codes),
        ("words-unpacked-to-halves", unpacked),
        ("squared-lengths-and-curves", lengths),
    ];
    let mut cases: Vec<Box<dyn Case>> = Vec::new();
    for (name, rows) in programs {
        cases.push(Box::new(ShaderPrograms {
            name,
            rows,
            allowances: match name {
                "places-in-a-quadgroup" => reconvergence_notice,
                _ => Vec::new,
            },
        }));
    }
    cases.push(Box::new(Scene::new("texels-of-lines-and-samples", texels)));
    const BLENDS: &[Degradation] = &[
        Degradation::RotatedBlendRounding,
        Degradation::ExtendedRangeBlend,
        Degradation::ExtendedRangeBlendWindow,
        Degradation::ExtendedRangeDocumentedPadding,
        Degradation::ExtendedRangeFetch,
        Degradation::UnorderedFetchWithinDraw,
    ];
    let blends = Scene::new("blends-of-channels-held-apart", blends);
    cases.push(Box::new(blends.announcing(BLENDS)));
    const EXTENDED: &[Degradation] = &[
        Degradation::ExtendedRangeBlend,
        Degradation::ExtendedRangeBlendWindow,
        Degradation::ExtendedRangeFetch,
        Degradation::UnorderedFetchWithinDraw,
    ];
    // Row: core Metal
    let extended = Scene::new("blend-colors-over-extended-ranges", blend_colors);
    cases.push(Box::new(extended.announcing(EXTENDED)));
    const STAGES: &[Degradation] = &[
        Degradation::ClippedCoverageSplit,
        Degradation::LoopedSampleOutputs,
        Degradation::UnorderedFetchWithinDraw,
    ];
    let stages = Scene::new("words-stages-hand-on", stages);
    cases.push(Box::new(stages.announcing(STAGES)));
    let samples = Scene::new("samples-a-word-nudges", samples);
    const NUDGES: &[Degradation] = &[
        Degradation::BicubicFilterArithmetic,
        Degradation::CappedLodBias,
    ];
    cases.push(Box::new(samples.announcing(NUDGES)));
    let quads = Scene::new("what-a-quadgroup-shares", quads);
    cases.push(Box::new(
        quads.announcing(&[Degradation::QuadsSplitByClipping]),
    ));
    cases
}

/// `qp_places` over `groups` threadgroups' counts of 32 places each.
fn quad_places() -> Vec<Row> {
    let of = |name: &str, groups: usize, grid: [u32; 3], threads: [u32; 3]| {
        let each = grid.iter().product::<u32>();
        (Row::new(name, "shader_programs/quad_places", &["qp_places"], each).over(grid, threads))
            .buffers([
                answer(0, 32 * groups, U32),
                answer(1, 4 * each as usize, U32),
            ])
    };
    vec![
        of("a-line", 1, [32, 1, 1], [32, 1, 1]),
        of("rows", 4, [16, 8, 1], [8, 4, 1]),
        of("a-short-last-one", 2, [24, 1, 1], [16, 1, 1]),
    ]
}

fn gathered() -> Vec<Row> {
    let of = |name: &str, kind: i32, scale: f32, on: bool, along: [i32; 3]| {
        let value = |index, data_type, bytes: Vec<u8>| ConstantValue {
            at: ConstantAt::Index(index),
            data_type,
            bytes,
        };
        let along = along.into_iter().flat_map(i32::to_le_bytes).chain([0; 4]);
        Row::new(
            name,
            "shader_programs/gathered_constants",
            &["gc_gathered"],
            8,
        )
        .constants([
            value(0, DataType::Int, kind.to_le_bytes().to_vec()),
            value(1, DataType::Float, scale.to_le_bytes().to_vec()),
            ConstantValue::bool_at(2, on),
            value(4, DataType::Int3, along.collect()),
        ])
        .buffers([answer(0, 8 * 24, U32)])
    };
    vec![
        of("small", 1, 1.5, true, [7, 8, 9]),
        of("off", 2, 3.25, false, [-1, 0x0400_0000, 5]),
        of("past-the-cases", 6, -12.75, true, [100, -200, 300]),
    ]
}

/// Words with bits in every byte, no two alike.
fn mixed(count: u32) -> impl Iterator<Item = u32> {
    (0..count).map(|at| (at + 1).wrapping_mul(0x9e37_79b9) ^ at << 7)
}

fn placed() -> Vec<Row> {
    let row = |name, entries| Row::new(name, "shader_programs/odd_places", entries, 8);
    let bytes = |count: u32| -> Vec<u8> { mixed(count).flat_map(u32::to_le_bytes).collect() };
    let ends = [
        0x8000_8000,
        0x7fff_ffff,
        0x0001_ff80,
        0xffff_0000,
        0x8080_7f7f,
        0x1234_fedc,
        0x00ff_ff00,
        0x8001_7ffe,
    ];
    // The flag is a `bool`'s byte, 0 or 1.
    let mut odd = bytes(8 * 7);
    for of in odd.as_chunks_mut::<28>().0 {
        of[1] &= 1;
    }
    // Four halves and two `bfloat`s, numbers whose sums are exact.
    let mut sharp = bytes(76);
    for (at, of) in (0u16..).zip(sharp.as_chunks_mut::<38>().0) {
        let halves = [0x3c00 + 64 * at, 0xc000, 0x4400 - 32 * at, 0x3800];
        let brains = [0x3f80 + at, 0xc1c0 - at];
        for (into, word) in (of[20..32].as_chunks_mut::<2>().0)
            .iter_mut()
            .zip(halves.into_iter().chain(brains))
        {
            *into = word.to_le_bytes();
        }
    }
    // Words 10 to 15 of each structure of 96 bytes lie between its fields.
    let between = (0..8).flat_map(|at| (10..16).map(move |word| 24 * at + word));
    vec![
        row("high-halves", &["op_high"]).buffers([given(0, ends), answer(1, 64, U32)]),
        row("vectors-of-64-bits", &["op_longs"]).buffers([
            given(0, mixed(8 * 24)),
            answer(1, 8 * 24, U32).except(between),
            Buffer::of(bytes(32)).at(2, 0).compared(U32),
        ]),
        row("fields-between-words", &["op_odds"])
            .buffers([Buffer::of(odd).at(0, 0), answer(1, 8 * 7, U32)]),
        row("structures-between-words", &["op_sharp"])
            .buffers([Buffer::of(sharp).at(0, 0), answer(1, 76, U32)]),
        row("held-by-a-threadgroup", &["op_shared"])
            .over([8, 1, 1], [4, 1, 1])
            .threadgroup_memory(64)
            .buffers([
                // Integers of 64 bits, small ones of either sign.
                given(
                    0,
                    (0..16).flat_map(|at| match at % 3 {
                        0 => [at * 5, 0],
                        1 => [at, 1],
                        _ => [u32::MAX - at, u32::MAX],
                    }),
                ),
                answer(1, 32, U32),
                answer(2, 2, U32),
            ]),
    ]
}

fn lengths() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/lengths_and_curves";
    // Five points a thread, each component a whole number from -12 to 12.
    let points =
        |threads: u32| (0..20 * threads).map(|at| ((at * 7 + at / 5) % 25).wrapping_sub(12));
    vec![
        Row::new("lengths", FIXTURE, &["lc_lengths"], 8)
            .buffers([given(0, points(8)), answer(1, 8 * 24, I32)]),
        Row::new("curves", FIXTURE, &["lc_curves"], 5)
            .buffers([given(0, points(1)), answer(1, 5 * 60, I32)]),
    ]
}

fn codes() -> Vec<Row> {
    // Each field at its ends, at zero and just past half its range.
    let codes = [
        0x0000_0000,
        0xffff_ffff,
        0x8000_0000 | 0x200 << 20 | 0x200 << 10 | 0x200,
        0x4000_0000 | 0x1ff << 20 | 0x1ff << 10 | 0x1ff,
        0xc000_0000 | 0x201 << 20 | 0x001 << 10 | 0x3ff,
        0x4000_0000 | 0x100 << 20 | 0x300 << 10 | 0x155,
        0x0aa0_5533,
        0x9234_5678,
    ];
    let row = Row::new("codes", "shader_programs/ten_bit_codes", &["tb_codes"], 8);
    vec![row.buffers([given(0, codes), answer(1, 64, F32), answer(2, 32, F32)])]
}

fn unpacked() -> Vec<Row> {
    // Every byte, in each place of a word: the ends, zero, the middle and all between.
    let words = (0..256_u32).map(|byte| {
        u32::from_le_bytes([byte, byte ^ 0xff, byte.wrapping_mul(7), byte ^ 0x80].map(|b| b as u8))
    });
    let row = Row::new(
        "words",
        "shader_programs/unpacked_halves",
        &["uh_words"],
        256,
    );
    vec![row.buffers([given(0, words), answer(1, 256 * 12, F16)])]
}

fn moved() -> Vec<Row> {
    let row =
        |name, entries, threads| Row::new(name, "shader_programs/held_words", entries, threads);
    let blank = |bytes: usize| Buffer::of(vec![0u8; bytes]).compared(U32);
    let bytes = |count: u32, by: u32| -> Vec<u8> {
        mixed(count)
            .flat_map(|word| (word ^ by).to_le_bytes())
            .collect()
    };
    let named = Buffer::argument([
        Word::Address(0, 0),
        Word::Address(1, 0),
        Word::Address(2, 0),
        Word::Address(1, 0),
    ]);
    let nothing = || Buffer::of(vec![0u8; 16]);
    vec![
        row("atomics-of-a-chosen-buffer", &["hw_tallies"], 8).buffers([
            answer(0, 16, U32),
            answer(1, 16, U32),
            answer(2, 16, U32),
            given(3, [1, 0, 0, 1, 1, 1, 0, 1]),
        ]),
        row("structures-moved", &["hw_moved"], 4).buffers([
            blank(8 * 64),
            Buffer::of(bytes(64, 0)),
            Buffer::of(bytes(48, 0x5555)).compared(U32),
            named.clone().at(0, 0),
            Buffer::of(bytes(64, 0xaaaa_0000)).at(1, 0),
            blank(8 * 64).at(2, 0),
            given(3, [1, 0, 0, 1]),
        ]),
        row("a-table-or-a-buffer", &["hw_tables"], 8).buffers([
            nothing(),
            Buffer::of(u32s([500, 600, 700, 800])),
            nothing(),
            named.at(0, 0),
            given(1, 0..8),
            answer(2, 24, U32),
        ]),
        row("loops-over-held-words", &["hw_loops"], 8).buffers([
            given(0, (0..16).map(|at| at * at + 1)),
            // Each pair's first below 14, its second any.
            given(
                1,
                [
                    0x0003_0005,
                    0x000d_0000,
                    0x0007_000d,
                    0x0100_0002,
                    0x000f_000c,
                    9,
                    1,
                    0x20_0006,
                ],
            ),
            answer(2, 72, U32),
        ]),
    ]
}

fn mapped() -> Vec<Row> {
    let map = super::rate_map_decoders::parameters().expect("the map of two layers compiles");
    // Screen points inside 256 by 128 and points of the map's pixels inside 64 by 32, which each
    // layer has more of.
    let points = (0..64).map(|at| at as f32).flat_map(|at| {
        [
            at * 3.968_75 + 0.5,
            (at * 21.0) % 127.0 + 0.25,
            at * 0.968_75 + 0.5,
            (at * 5.0) % 31.0 + 0.5,
        ]
    });
    let points = f32s(points);
    (0..2)
        .map(|layer| {
            let name = format!("layer-{layer}");
            Row::new(name, "shader_programs/mapped_points", &["mp_points"], 64).buffers([
                Buffer::of(map.clone()).at(0, 0),
                Buffer::of(points.clone()).at(1, 0),
                answer(2, 256, F32),
                given(3, [layer]),
            ])
        })
        .collect()
}

const FIXTURE: &str = "shader_programs/quiet_texels";
const SIZE: [u32; 2] = [4, 4];

/// `entry` over `threads` threads of one threadgroup, `texture` bound, and `words` at buffer 1 where
/// there are any: the `length` bytes it writes to buffer 0, where it writes any, emitted as `name`.
fn runs(
    b: &mut Bench<'_>,
    (entry, name): (&str, &str),
    texture: Handle,
    words: &[u32],
    (threads, length): (u32, usize),
) -> Result<(), Abort> {
    let kernel = b.kernel(FIXTURE, entry)?;
    let into = match length {
        0 => None,
        _ => Some(b.zeroed(length)?),
    };
    let words = match words {
        [] => None,
        words => Some(b.words(words)?),
    };
    let mut steps = vec![
        ComputeStep::Pipeline(kernel),
        ComputeStep::Texture { texture, index: 0 },
    ];
    steps.extend((0..).zip([into, words]).filter_map(|(index, buffer)| {
        Some(ComputeStep::Buffer {
            buffer: buffer?,
            offset: 0,
            index,
        })
    }));
    steps.push(ComputeStep::DispatchThreads {
        grid: [threads, 1, 1],
        threads: [threads, 1, 1],
    });
    b.compute(&steps)?;
    if let Some(into) = into {
        let element = if entry == "qt_seen" || entry == "qt_load" {
            U32
        } else {
            F32
        };
        let read = b.read(into, length)?;
        b.shows(name, read, element, 4);
    }
    Ok(())
}

fn texels(b: &mut Bench<'_>) {
    use PixelFormat as F;
    // A texel's channels and bytes, of every signed format a texture buffer has.
    for (format, texel) in [
        (F::R8Sint, 1),
        (F::RG8Sint, 2),
        (F::RGBA8Sint, 4),
        (F::R16Sint, 2),
        (F::RG16Sint, 4),
        (F::RGBA16Sint, 8),
    ] {
        b.row(&format!("a-line-of-{format:?}"), |b| {
            let length = 16 * texel;
            let buffer = b.zeroed(length as usize)?;
            let line = b.texture(
                &TextureRequest::texel_buffer(format.as_raw(), 16, buffer, 0, length.into())
                    .used(TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE)),
            )?;
            runs(b, ("qt_store", ""), line, &[], (16, 0))?;
            let stored = b.read(buffer, length as usize)?;
            b.shows("stored", stored, I16, texel);
            runs(b, ("qt_load", "loaded"), line, &[], (16, 256))
        });
    }
    b.row("a-sample-a-word-names", |b| {
        const FORMAT: PixelFormat = PixelFormat::RGBA16Float;
        let target = b.target(&TargetSpec::read(FORMAT, SIZE).multisampled(4))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let pipeline = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("qt_covers", "qt_sample", &colors).multisampled(4),
        )?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 4,
            },
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        let which: Vec<u32> = (0..16).map(|at| at * 7 % 4).collect();
        runs(b, ("qt_samples", "samples"), target, &which, (16, 256))
    });
    b.row("a-texel-stored-and-seen", |b| {
        let texture = b.texture(
            &TextureRequest::read_2d(F::R32Uint.as_raw(), SIZE[0], SIZE[1]).used(
                TextureUsage::SHADER_READ
                    .union(TextureUsage::SHADER_WRITE)
                    .union(TextureUsage::SHADER_ATOMIC),
            ),
        )?;
        runs(b, ("qt_seen", "seen"), texture, &[], (16, 64))
    });
    let numbers = |count: u32| -> Vec<u8> {
        (0..count)
            .flat_map(|at| (at as f32 + 0.5).to_le_bytes())
            .collect()
    };
    b.row("levels-a-word-names", |b| {
        let (first, second, third) = (numbers(256), numbers(64), numbers(16));
        let uploads = [
            Upload::level_0([8, 8], 128, 8, &first),
            Upload {
                level: 1,
                ..Upload::level_0([4, 4], 64, 4, &second)
            },
            Upload {
                level: 2,
                ..Upload::level_0([2, 2], 32, 2, &third)
            },
        ];
        let texture = b.texture(
            &TextureRequest::read_2d(F::RGBA32Float.as_raw(), 8, 8)
                .levels(3)
                .loaded(&uploads),
        )?;
        let levels: Vec<u32> = (0..16).map(|at| at % 3).collect();
        runs(b, ("qt_sizes", "levels"), texture, &levels, (16, 256))
    });
    b.row("rows-of-a-buffer", |b| {
        const PITCH: u32 = 256;
        let rows = (0..SIZE[1]).flat_map(|row| {
            let mut bytes: Vec<u8> = (0..4 * SIZE[0])
                .flat_map(|at| ((100 * row + at) as f32).to_le_bytes())
                .collect();
            bytes.resize(PITCH as usize, 0xee);
            bytes
        });
        let backing = b.buffer(&rows.collect::<Vec<u8>>())?;
        let over = OverBuffer::new(backing, 0, PITCH.into(), (16 * SIZE[0]).into());
        let target = b.target(&TargetSpec::read(F::RGBA32Float, SIZE).over_buffer(over))?;
        runs(b, ("qt_sizes", "rows"), target, &[0; 16], (16, 256))
    });
}

/// A blend's source and destination factors and its operation, for the color and the alpha alike,
/// then the source's and the destination's channels in 64ths.
type Mixing = (BlendFactor, BlendFactor, BlendOperation, [u8; 4], [u8; 4]);

const MIXINGS: [Mixing; 16] = {
    use BlendFactor as F;
    use BlendOperation as O;
    [
        (
            F::BlendColor,
            F::Zero,
            O::Add,
            [13, 36, 41, 18],
            [46, 46, 23, 6],
        ),
        (
            F::OneMinusBlendColor,
            F::One,
            O::Add,
            [51, 21, 25, 38],
            [59, 26, 51, 47],
        ),
        (
            F::SourceAlphaSaturated,
            F::One,
            O::Add,
            [47, 22, 36, 32],
            [59, 30, 43, 48],
        ),
        (
            F::DestinationAlpha,
            F::Zero,
            O::Add,
            [34, 30, 60, 19],
            [22, 12, 21, 16],
        ),
        (
            F::One,
            F::OneMinusDestinationAlpha,
            O::Add,
            [35, 29, 28, 34],
            [56, 42, 33, 30],
        ),
        (
            F::DestinationColor,
            F::Zero,
            O::Add,
            [56, 14, 8, 10],
            [12, 16, 28, 45],
        ),
        (
            F::BlendAlpha,
            F::OneMinusBlendAlpha,
            O::Add,
            [51, 14, 31, 53],
            [34, 52, 38, 15],
        ),
        (
            F::Source1Color,
            F::OneMinusSource1Color,
            O::Add,
            [56, 18, 24, 56],
            [16, 49, 59, 14],
        ),
        (
            F::Source1Alpha,
            F::OneMinusSource1Alpha,
            O::Add,
            [30, 10, 14, 56],
            [8, 38, 42, 14],
        ),
        (
            F::SourceAlpha,
            F::OneMinusSourceAlpha,
            O::Add,
            [16, 40, 33, 4],
            [32, 20, 57, 44],
        ),
        (
            F::One,
            F::One,
            O::Subtract,
            [31, 34, 29, 36],
            [43, 45, 52, 54],
        ),
        (
            F::One,
            F::One,
            O::ReverseSubtract,
            [29, 29, 33, 20],
            [23, 4, 25, 16],
        ),
        (F::One, F::One, O::Min, [54, 49, 58, 31], [43, 22, 10, 9]),
        (F::One, F::One, O::Max, [35, 27, 14, 50], [39, 36, 41, 55]),
        (
            F::SourceColor,
            F::OneMinusSourceColor,
            O::Subtract,
            [24, 46, 5, 5],
            [55, 56, 11, 30],
        ),
        (
            F::SourceAlpha,
            F::OneMinusDestinationAlpha,
            O::ReverseSubtract,
            [44, 4, 40, 48],
            [35, 60, 10, 28],
        ),
    ]
};

/// `setBlendColor:`'s channels and the second output's, in 64ths.
const BLEND_COLOR: [u8; 4] = [21, 25, 29, 33];
const SECOND: [u8; 4] = [37, 41, 45, 49];

fn blends(b: &mut Bench<'_>) {
    let parts = |channels: [u8; 4]| channels.map(|channel| f32::from(channel) / 64.0);
    for (format, element, lanes) in [
        (PixelFormat::A8Unorm, U8, 1),
        (PixelFormat::ARGB8Unorm, U8, 4),
        (PixelFormat::BGR10XR, U32, 1),
        (PixelFormat::BGRA10XR, U16, 4),
    ] {
        for (source, destination, operation, color, under) in MIXINGS {
            let name = format!("{format:?}/{source:?}-{destination:?}-{operation:?}");
            b.row(&name, |b| {
                let second = [source, destination].iter().any(|factor| {
                    use BlendFactor as F;
                    matches!(
                        factor,
                        F::Source1Color
                            | F::OneMinusSource1Color
                            | F::Source1Alpha
                            | F::OneMinusSource1Alpha
                    )
                });
                let term = (source, destination, operation);
                let colors = [Some(
                    ColorState::new(format).blended(Blend::separate(term, term)),
                )];
                let entry = if second { "qt_two" } else { "qt_one" };
                let pipeline = b.pipeline(
                    FIXTURE,
                    &RenderPipelineSpec::new("qt_covers", entry, &colors),
                )?;
                let drawn = b.floats(&[parts(color), parts(SECOND)].concat())?;
                let target = b.target(&TargetSpec::plain(format, SIZE))?;
                let steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::BlendColor(BlendColorChannels::new(parts(BLEND_COLOR))),
                    RenderStep::fragment_buffer(drawn, 0),
                    draw(PrimitiveType::Triangle, 3),
                ];
                let cleared = parts(under).map(f64::from);
                b.render(&[RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::cleared(target, cleared)]).drawing(steps),
                )])?;
                // The two top bits of a `BGR10_XR` word are apart from its codes: Metal's store
                // writes ones there, which the runtime leaves zeros.
                if format == PixelFormat::BGR10XR {
                    let words = b.texels(target, SIZE, element, lanes)?;
                    let (codes, padding) = super::extended_range_targets::codes_and_padding(&words);
                    b.shows("texels", codes, element, lanes * SIZE[0]);
                    b.shows("padding", padding, U8, SIZE[0]);
                    return Ok(());
                }
                b.shows_texels("texels", target, SIZE, element, lanes)
            });
        }
    }
}

/// The blends of `blend-colors-over-extended-ranges`: a name, the color's equation and the alpha's,
/// and the source's and the destination's channels in 64ths. Of each format's answers, by either
/// blend color and wherever Metal clamps it, none lies within a tenth of a code of a tie.
type Colored = (
    &'static str,
    [(BlendFactor, BlendFactor, BlendOperation); 2],
    [u8; 4],
    [u8; 4],
);

const COLORED: [Colored; 4] = {
    use BlendFactor as F;
    use BlendOperation as O;
    [
        (
            "source",
            [(F::BlendColor, F::Zero, O::Add); 2],
            [20, 15, 20, 20],
            [50, 45, 50, 50],
        ),
        (
            "one-minus",
            [(F::OneMinusBlendColor, F::One, O::Add); 2],
            [16, 30, 12, 12],
            [58, 10, 43, 42],
        ),
        (
            "destination",
            [(F::One, F::BlendColor, O::ReverseSubtract); 2],
            [34, 12, 12, 12],
            [14, 39, 43, 43],
        ),
        (
            "apart",
            [
                (F::BlendAlpha, F::OneMinusBlendColor, O::Subtract),
                (F::BlendColor, F::One, O::Add),
            ],
            [35, 57, 20, 39],
            [11, 31, 54, 13],
        ),
    ]
};

/// The fades of `blend-colors-over-extended-ranges`, whose two factors add to one: by the color,
/// the alpha the other way about, and by its alpha, the color the other way about. Each answer is a
/// whole code of the linear formats, by [`WITHIN`] and by [`AROUND`], clamped or not.
const FADES: [Colored; 2] = {
    use BlendFactor as F;
    use BlendOperation as O;
    const SOURCE: [u8; 4] = [64, 32, 0, 32];
    const UNDER: [u8; 4] = [0, 0, 32, 0];
    [
        (
            "fade",
            [
                (F::BlendColor, F::OneMinusBlendColor, O::Add),
                (F::OneMinusBlendAlpha, F::BlendAlpha, O::Add),
            ],
            SOURCE,
            UNDER,
        ),
        (
            "fade-by-alpha",
            [
                (F::OneMinusBlendAlpha, F::BlendAlpha, O::Add),
                (F::BlendAlpha, F::OneMinusBlendAlpha, O::Add),
            ],
            SOURCE,
            UNDER,
        ),
    ]
};

/// A blend color in `[0, 1]`, and one with channels a little below 0 and above 1. Metal clamps each
/// channel of the second to the values of codes 0 and 1022, `[-0.7529, 1.2510]`, as it clamps a
/// blend's source: `BGR10XR/fade-around` stores the codes 945, 333 and 320, red first. Clamped to
/// `[0, 1]`, as over `RGBA8Unorm`, they would be 894, 384 and 384, and unclamped 945, 333 and 282.
const WITHIN: [f32; 4] = [0.2, 0.4, 0.6, 0.8];
const AROUND: [f32; 4] = [1.1, -0.2, 1.4, 1.2];

fn blend_colors(b: &mut Bench<'_>) {
    let parts = |channels: [u8; 4]| channels.map(|channel| f32::from(channel) / 64.0);
    let (within, past) = (parts(BLEND_COLOR), [3.0, -2.0, 1.125, 1.5]);
    for (format, element, lanes) in [
        (PixelFormat::BGR10XR, U32, 1),
        (PixelFormat::BGRA10XR, U16, 4),
        (PixelFormat::BGR10XRSRGB, U32, 1),
        (PixelFormat::BGRA10XRSRGB, U16, 4),
    ] {
        let mut row = |name: &str, (_, terms, color, under): Colored, by: &[[f32; 4]], over| {
            b.row(&format!("{format:?}/{name}"), |b| {
                let blend = Blend::separate(terms[0], terms[1]);
                let blended = ColorState::new(format).blended(blend);
                let colors = [Some(blended)];
                let spec = RenderPipelineSpec::new("qt_covers", "qt_one", &colors);
                let pipeline = b.pipeline(FIXTURE, &spec)?;
                let drawn = b.floats(&parts(color))?;
                let target = b.target(&TargetSpec::plain(format, SIZE))?;
                let mut steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::fragment_buffer(drawn, 0),
                ];
                for &color in by {
                    steps.push(RenderStep::BlendColor(BlendColorChannels::new(color)));
                    steps.push(RenderStep::DrawInstanced {
                        primitive: PrimitiveType::Triangle,
                        first: 0,
                        count: 3,
                        instances: over,
                    });
                }
                let cleared = parts(under).map(f64::from);
                b.render(&[RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::cleared(target, cleared)]).drawing(steps),
                )])?;
                b.shows_texels("texels", target, SIZE, element, lanes)
            });
        };
        for blend in COLORED {
            row(&format!("{}-within", blend.0), blend, &[within], 1);
            row(&format!("{}-past", blend.0), blend, &[past], 1);
        }
        for fade in FADES {
            row(&format!("{}-within", fade.0), fade, &[WITHIN], 1);
            row(&format!("{}-around", fade.0), fade, &[AROUND], 1);
        }
        // The draw's second instance fades what its first left. The other linear format holds a
        // fraction of the code below it, and the `_sRGB` two order no two fragments of a draw.
        if format == PixelFormat::BGR10XR {
            row("fade-twice-in-a-draw", FADES[0], &[WITHIN], 2);
        }
        // Each draw blends by the color set before it.
        let turns = ("in-turn", COLORED[1].1, [12, 25, 13, 30], [17, 23, 22, 6]);
        let by = [[20, 12, 48, 18], [58, 24, 40, 20], [48, 46, 22, 30]].map(parts);
        row("in-turn", turns, &by, 1);
        for (name, color) in [("beside-within", WITHIN), ("beside-around", AROUND)] {
            b.row(&format!("{format:?}/{name}"), |b| {
                let term = (
                    BlendFactor::BlendColor,
                    BlendFactor::OneMinusBlendColor,
                    BlendOperation::Add,
                );
                let blend = Blend::separate(term, term);
                let formats = [format, PixelFormat::RGBA8Unorm];
                let colors = formats.map(|format| Some(ColorState::new(format).blended(blend)));
                let spec = RenderPipelineSpec::new("cover_vertex", "two_colors_fragment", &colors);
                let pipeline = b.pipeline("examples/heap_draws", &spec)?;
                let target = b.target(&TargetSpec::plain(format, SIZE))?;
                let plain = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
                let steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::BlendColor(BlendColorChannels::new(color)),
                    draw(PrimitiveType::Triangle, 3),
                ];
                let into = vec![
                    PassColor::cleared(target, [0.0, 0.5, 0.5, 0.0]),
                    PassColor::cleared(plain, [0.0; 4]),
                ];
                b.render(&[RenderWork::Pass(RenderPass::clearing(into).drawing(steps))])?;
                b.shows_texels("texels", target, SIZE, element, lanes)?;
                b.shows_texels("plain", plain, SIZE, U8, 4)
            });
        }
    }
}

const STAGES: &str = "shader_programs/handed_on";

/// A target of `format` cleared to `under`, then drawn by `steps`: its texels.
fn drawn(
    b: &mut Bench<'_>,
    format: PixelFormat,
    under: [f64; 4],
    steps: Vec<RenderStep>,
    element: Element,
) -> Result<(), Abort> {
    let target = b.target(&TargetSpec::plain(format, SIZE))?;
    let color = PassColor::cleared(target, under);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    )])?;
    b.shows_texels("texels", target, SIZE, element, 4)
}

fn stages(b: &mut Bench<'_>) {
    use PixelFormat as F;
    const UNDER: [f64; 4] = [-7.0, 11.0, 13.0, 17.0];
    b.row("signed-from-a-vertex", |b| {
        let colors = [Some(ColorState::new(F::RGBA32Sint))];
        let spec = RenderPipelineSpec::new("ho_cut", "ho_signed", &colors);
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(STAGES, &spec)?),
            draw(PrimitiveType::Triangle, 3),
        ];
        drawn(b, F::RGBA32Sint, UNDER, steps, I32)
    });
    b.row("signed-from-a-mesh", |b| {
        let of = StageFunction::named;
        let colors = [ColorState::new(F::RGBA32Sint)];
        let spec = MeshPipelineSpec::new(of("ho_mesh"), of("ho_meshed"), &colors);
        let steps = vec![
            RenderStep::Pipeline(b.mesh_pipeline_of(STAGES, &spec)?),
            RenderStep::DrawMeshThreadgroups {
                groups: [1; 3],
                mesh: [3, 1, 1],
            },
        ];
        drawn(b, F::RGBA32Sint, UNDER, steps, I32)
    });
    b.row("a-mask-of-each-run", |b| {
        let target = b.target(&TargetSpec::read(F::RGBA16Float, SIZE).multisampled(4))?;
        let colors = [Some(ColorState::new(F::RGBA16Float))];
        let spec = RenderPipelineSpec::new("ho_whole", "ho_runs", &colors).multisampled(4);
        let pipeline = b.pipeline(STAGES, &spec)?;
        let which = b.words(&[0b1010])?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::fragment_buffer(which, 0),
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(target, [0.25, 0.5, 0.75, 0.125]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        for sample in 0..4 {
            let name = format!("sample-{sample}");
            runs(b, ("qt_samples", &name), target, &[sample; 16], (16, 256))?;
        }
        Ok(())
    });
    b.row("a-depth-beside-a-discard", |b| {
        let target = b.target(&TargetSpec::plain(F::RGBA16Float, SIZE))?;
        let depth = b.target(&TargetSpec::plain(F::Depth32Float, SIZE))?;
        let colors = [Some(ColorState::new(F::RGBA16Float))];
        let spec = RenderPipelineSpec::new("ho_whole", "ho_deep", &colors)
            .depth_stencil(Some(F::Depth32Float), None);
        let pipeline = b.pipeline(STAGES, &spec)?;
        let mut state = DepthStencilDescriptor::default();
        state.depth_compare_function = CompareFunction::Less;
        state.depth_write_enabled = true;
        let state = b.depth_state(&state)?;
        let out = b.zeroed(64)?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::DepthStencilState(state),
            RenderStep::fragment_buffer(out, 0),
            draw(PrimitiveType::Triangle, 3),
        ];
        // The later half of the depths the function writes are past the cleared one.
        let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.25; 4])])
            .with_depth(PassDepth::cleared(depth, 0.53));
        b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
        b.shows_texels("color", target, SIZE, F16, 4)?;
        b.shows_texels("depth", depth, SIZE, F32, 1)?;
        let written = b.read(out, 64)?;
        b.shows("written", written, U32, 4);
        Ok(())
    });
}

const SAMPLES: &str = "shader_programs/seldom_samples";

/// `RGBA32Float` of 16 by 16 and three levels, each texel's channels numbers no other has.
fn numbered(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let numbers = |from: u32, count: u32| -> Vec<u8> {
        (from..from + count)
            .flat_map(|at| (at as f32).to_le_bytes())
            .collect()
    };
    let levels = [numbers(1, 1024), numbers(2001, 256), numbers(3001, 64)];
    let uploads: Vec<Upload<'_>> = (0u32..)
        .zip(&levels)
        .map(|(level, bytes)| {
            let side = 16 >> level;
            Upload {
                level,
                ..Upload::level_0([side; 2], 16 * side, side, bytes)
            }
        })
        .collect();
    b.texture(
        &TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), 16, 16)
            .levels(3)
            .loaded(&uploads),
    )
}

/// `entry` of `SAMPLES` over `threads` threads, which reads `texture` and writes `each` texels a
/// thread to buffer 0, with `words` at buffer 1 where there are any.
fn sampled(
    b: &mut Bench<'_>,
    entry: &str,
    texture: Handle,
    words: &[u32],
    (threads, each): (u32, u32),
) -> Result<(), Abort> {
    let length = (16 * threads * each) as usize;
    let kernel = b.kernel(SAMPLES, entry)?;
    let into = b.zeroed(length)?;
    let bound = |buffer, index| ComputeStep::Buffer {
        buffer,
        offset: 0,
        index,
    };
    let mut steps = vec![
        ComputeStep::Pipeline(kernel),
        ComputeStep::Texture { texture, index: 0 },
        bound(into, 0),
    ];
    if !words.is_empty() {
        steps.push(bound(b.words(words)?, 1));
    }
    steps.push(ComputeStep::DispatchThreads {
        grid: [threads, 1, 1],
        threads: [threads, 1, 1],
    });
    b.compute(&steps)?;
    let read = b.read(into, length)?;
    b.shows("texels", read, F32, 4 * each);
    Ok(())
}

fn samples(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
    b.row("offsets-of-a-word", |b| {
        let texture = numbered(b)?;
        let words: Vec<u32> = (0..16).map(|at| (at - 8i32) as u32).collect();
        sampled(b, "sa_offsets", texture, &words, (16, 4))
    });
    b.row("offsets-of-a-word-in-a-draw", |b| {
        let texture = numbered(b)?;
        let (by, biases) = (b.words(&[2, u32::MAX])?, b.floats(&[0.25, 1.25])?);
        let mut targets = Vec::new();
        for _ in 0..3 {
            targets.push(b.target(&TargetSpec::plain(FORMAT, SIZE))?);
        }
        let colors = [Some(ColorState::new(FORMAT)); 3];
        let pipeline = b.pipeline(
            SAMPLES,
            &RenderPipelineSpec::new("sa_covers", "sa_drawn", &colors),
        )?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::FragmentTexture { texture, index: 0 },
            RenderStep::fragment_buffer(by, 0),
            RenderStep::fragment_buffer(biases, 1),
            draw(PrimitiveType::Triangle, 3),
        ];
        let cleared = |&target: &Handle| PassColor::cleared(target, [0.0; 4]);
        let pass = RenderPass::clearing(targets.iter().map(cleared).collect());
        b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
        for (name, &target) in ["plain", "nudged", "beyond"].iter().zip(&targets) {
            b.shows_texels(name, target, SIZE, F32, 4)?;
        }
        Ok(())
    });
    // Each channel's ten-bit codes at 0 and 1023 in a pattern of its own, every padding bit a one.
    for (format, channels) in [(PixelFormat::R10UnormX6, 1), (PixelFormat::RG10UnormX12, 2)] {
        b.row(&format!("a-plane-of-{format:?}"), |b| {
            let codes = (0..16u32).flat_map(|at| {
                (0..channels).map(
                    move |channel| match (0x9d36_u32 >> (at ^ (5 * channel))) & 1 {
                        0 => 0x003f_u16,
                        _ => 0xffff,
                    },
                )
            });
            let bytes: Vec<u8> = codes.flat_map(u16::to_le_bytes).collect();
            let uploads = [Upload::level_0(
                SIZE,
                2 * channels * SIZE[0],
                SIZE[1],
                &bytes,
            )];
            let texture = b.texture(
                &TextureRequest::read_2d(format.as_raw(), SIZE[0], SIZE[1]).loaded(&uploads),
            )?;
            sampled(b, "sa_plane", texture, &[], (16, 13))
        });
    }
}

const QUADS: &str = "shader_programs/spoken_quads";

fn quads(b: &mut Bench<'_>) {
    b.row("a-kernel", |b| {
        const LENGTH: usize = 16 * 7 * 16;
        let kernel = b.kernel(QUADS, "sq_quads")?;
        let given = b.words(&mixed(32).collect::<Vec<u32>>())?;
        let into = b.zeroed(LENGTH)?;
        let bound = |buffer, index| ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        };
        b.compute(&[
            ComputeStep::Pipeline(kernel),
            bound(into, 0),
            bound(given, 1),
            ComputeStep::DispatchThreads {
                grid: [16, 1, 1],
                threads: [16, 1, 1],
            },
        ])?;
        let read = b.read(into, LENGTH)?;
        b.shows("answers", read, U32, 28);
        Ok(())
    });
    for by in [1, 2] {
        b.row(&format!("a-draw-by-{by}"), |b| {
            const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
            let targets = [
                b.target(&TargetSpec::plain(FORMAT, SIZE))?,
                b.target(&TargetSpec::plain(FORMAT, SIZE))?,
            ];
            let colors = [Some(ColorState::new(FORMAT)); 2];
            let spec = RenderPipelineSpec::new("sq_covers", "sq_drawn", &colors);
            let pipeline = b.pipeline(QUADS, &spec)?;
            let by = b.words(&[by])?;
            let steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::fragment_buffer(by, 0),
                draw(PrimitiveType::Triangle, 3),
            ];
            let cleared = targets.map(|target| PassColor::cleared(target, [0.0; 4]));
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(cleared.to_vec()).drawing(steps),
            )])?;
            b.shows_texels("first", targets[0], SIZE, F32, 4)?;
            b.shows_texels("second", targets[1], SIZE, F32, 4)
        });
    }
}
