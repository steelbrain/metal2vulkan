//! Forms a program may ask for and seldom does, most of which the runtime refuses.
//!
//! - `functions-kept-in-an-array`: visible functions a thread keeps pointers to in an array.
//! - `a-structure-of-two-names`: a visible function that takes a structure its caller declares by
//!   another name.
//! - `a-function-of-a-program-scope-buffer`: one that reads a buffer bound at program scope.
//! - `generic-pointers-kept-in-an-array`: generic pointers, of a buffer and of threadgroup memory.
//! - `generic-pointers-of-two-spaces-left-for-another`: generic pointers of a buffer or of threadgroup
//!   memory, as the thread's place picks, that threads leave one another in threadgroup memory.
//! - `addresses-of-constants-that-threads-keep`: how far apart two addresses in a program-scope table
//!   are as integers, and an address of one of two tables that a thread leaves in a buffer or in
//!   threadgroup memory and another reads through.
//! - `a-recursion-of-uneven-frames`: two functions that call each other, one with an array of 64 words
//!   across the call and one with a word, three calls deep, which the source states.
//! - `recursions-64-calls-deep`: a function that calls itself with an array of 64 words kept across the
//!   call, and two that call each other, one with that array, 64 activations of each deep, at most what
//!   the source states: 18 KiB a thread and more.
//! - `recursions-of-a-draw`: the same functions called by a vertex function and by a fragment function,
//!   four activations of each deep.
//! - `a-recursion-of-a-draw-64-calls-deep`: a fragment function's, 18 KiB a thread. A stack much deeper has
//!   no case: Metal keeps one for each thread the GPU can run at once, which on an M3 Max is some 4 GiB of
//!   memory at these 18 KiB, so the 212 KiB past which our runtime refuses a render function's would take
//!   more than the Mac has.
//! - `samplers-of-tables-in-the-source`: a sampler of a table of them, alone or beside numbers, picked by
//!   one index or two, through a reference, as a copy of its element, handed to a function, and from a
//!   table the function keeps; from a library built with optimization and from one built without.
//! - `integers-that-overflow`: sums, differences and products of each pair of a type's edges, at
//!   every width, signed and not, and whether each overflowed (but a 64-bit product, which Metal's
//!   compiler for the GPU ends on).
//! - `numbers-of-constant-expressions`: `as_type` of constants, and expressions of them, in code
//!   Metal's compiler did not optimize.
//! - `structs-moved-often`: a struct of numbers passed by value and returned 40 times over, in code
//!   Metal's compiler did not optimize.
//! - `seldom-forms-that-run`: a `switch` over a 64-bit word, a dozen steps of the same long code each
//!   behind a gate read before all of them, and generic pointers threads leave one another in
//!   threadgroup memory.
//! - `seldom-forms-of-textures`: a texture of an extended-range format of two planes viewed as its
//!   sRGB sibling and the reverse; a bicubic sample of a texture of two planes, and one written to a
//!   colour the pass has no target for; and the level of detail of one of 96 textures and one of two
//!   sampler states, chosen by words.
//! - `bytes-viewed-in-other-formats`: a surface's texture, and one over a buffer's rows, of `BGRA8Unorm`
//!   read through a view in each other format of 32 bits that reads as floats.
//!
//! # Why this family is safe
//!
//! One dispatch or one draw a row, of at most 64 threads or pixels. Each loop's count is in the
//! source, no thread takes more than 102,400 rounds of a few integer operations, each access lies
//! inside its buffer whatever the words hold, and every texture read is bound and written first.

use crate::allowance::Allowance;
use crate::case::{Abort, Case, Handle, SamplerSpec, SurfacePlane, SurfaceRoute, SurfaceTexture};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, OverBuffer, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageLinked, TargetShape, TargetSpec,
};
use crate::replay::notice_allowance;
use crate::scene::{draw, Bench, Scene};
use crate::shader_programs::{answer, given, Buffer, Image, Linked, Row, ShaderPrograms};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element::{F32, U32};
use crate::transcript::Value;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    // A case a program, as a refusal ends the case it is met in.
    let mut cases: Vec<Box<dyn Case>> = Vec::new();
    for (name, rows) in PROGRAMS {
        cases.push(Box::new(ShaderPrograms {
            name,
            rows,
            allowances: match name {
                "generic-pointers-kept-in-an-array" => thread_pointers,
                "samplers-of-tables-in-the-source" => kept_samplers,
                _ => Vec::new,
            },
        }));
    }
    cases.push(Box::new(
        Scene::new("seldom-forms-of-textures", textures).announcing(&[
            Degradation::BicubicFilterArithmetic,
            Degradation::PixelSamplerScaling,
        ]),
    ));
    cases.push(Box::new(Scene::new(
        "bytes-viewed-in-other-formats",
        viewed_words,
    )));
    cases.push(Box::new(Scene::new("recursions-of-a-draw", |b| {
        recursion(b, "df_pixel", &["df_down", "df_narrow", "df_wide"], 4)
    })));
    cases.push(Box::new(
        Scene::new("a-recursion-of-a-draw-64-calls-deep", |b| {
            recursion(b, "df_pixel_64_deep", &["df_down"], 64)
        })
        .announcing(&[Degradation::FunctionStorageAssumed]),
    ));
    cases
}

/// The notice of a pointer into thread or threadgroup memory whose bits a program reads.
fn thread_pointers() -> Vec<Allowance> {
    vec![notice_allowance(Degradation::ThreadPointerBits.code())]
}

/// The notice of a table of samplers a function keeps in thread memory: the sample goes by the word of the
/// one picked, which could state pixel coordinates.
fn kept_samplers() -> Vec<Allowance> {
    vec![notice_allowance(
        Degradation::ArgumentPixelSamplerScaling.code(),
    )]
}

/// A case's name and its rows.
pub(crate) type Program = (&'static str, fn() -> Vec<Row>);

pub(crate) const PROGRAMS: [Program; 13] = [
    ("functions-kept-in-an-array", || {
        let kept = calling("kept", CALLEES, &["rk_kept"], &["rk_twice", "rk_square"]);
        vec![kept.buffers([given(0, [0, 1, 1, 0, 2, 0, 3, 1]), answer(1, 8, U32)])]
    }),
    ("a-structure-of-two-names", || {
        vec![calling("paired", CALLEES, &["rk_paired"], &["rk_sum"]).buffers([answer(1, 8, U32)])]
    }),
    ("a-function-of-a-program-scope-buffer", || {
        let scoped = calling(
            "scoped",
            "shader_programs/seldom_bound",
            &["rk_scoped"],
            &["rk_bound"],
        );
        vec![scoped.buffers([given(0, (0..8).map(|at| 7 * at + 1)), answer(1, 8, U32)])]
    }),
    ("generic-pointers-kept-in-an-array", || {
        let kept = Row::new("kept", "shader_programs/seldom_pointers", &["rp_kept"], 4);
        vec![kept.threadgroup_memory(16).buffers([
            given(0, [3, 5, 7, 11]),
            given(1, [0, 1, 0, 0]),
            answer(2, 4, U32),
        ])]
    }),
    ("generic-pointers-of-two-spaces-left-for-another", || {
        let left = Row::new("left", "shader_programs/seldom_spaces", &["sp_left"], 8);
        vec![left.buffers([
            given(0, (0..8).map(|at| 11 * at + 1)),
            given(1, [0, 1, 1, 0, 1, 0, 0, 1]),
            answer(2, 8, U32),
        ])]
    }),
    ("addresses-of-constants-that-threads-keep", || {
        let which = || given(1, [2, 3, 5, 6, 0, 1, 4, 7]);
        let row = |name: &str, entry: &'static [&'static str]| {
            Row::new(name, "shader_programs/places_of_constants", entry, 8)
        };
        vec![
            row("apart", &["po_apart"]).buffers([answer(0, 8, U32), which()]),
            row("in-a-buffer", &["po_left"]).buffers([
                answer(0, 8, F32),
                which(),
                Buffer::of([0; 64]).at(2, 0).scratch(),
            ]),
            row("in-threadgroup-memory", &["po_shared"])
                .threadgroup_memory(64)
                .buffers([answer(0, 8, F32), which()]),
        ]
    }),
    ("a-recursion-of-uneven-frames", || {
        // Four activations, as many as `maxCallStackDepth` 4 holds of either function.
        let frames = Row::new(
            "frames",
            "shader_programs/uneven_frames",
            &["uf_three_deep"],
            8,
        );
        let deep = frames.linking(Linked {
            fixture: "shader_programs/uneven_frames",
            functions: &["uf_narrow", "uf_wide"],
            depth: 4,
        });
        vec![deep.buffers([answer(0, 8, U32), given(1, 0..8)])]
    }),
    ("recursions-64-calls-deep", || {
        // As many activations as `maxCallStackDepth` 64 holds of each function.
        let deep = |name: &str, entry: &'static [&'static str], functions, below| {
            let linked = Linked {
                fixture: FRAMES,
                functions,
                depth: 64,
            };
            (Row::new(name, FRAMES, entry, 8).linking(linked)).buffers([
                answer(0, 8, U32),
                given(1, 0..8),
                given(2, [below]),
            ])
        };
        vec![
            deep("alone", &["df_alone"], &["df_down"], 63),
            deep("by-turns", &["df_by_turns"], &["df_narrow", "df_wide"], 127),
        ]
    }),
    ("samplers-of-tables-in-the-source", || {
        const ENTRIES: [&[&str]; 6] = [
            &["st_two_indices"],
            &["st_handed_on"],
            &["st_weighed"],
            &["st_referred"],
            &["st_copied"],
            &["st_kept"],
        ];
        let mut rows = Vec::new();
        for (library, fixture) in [
            ("optimized", "shader_programs/sampler_tables"),
            ("unoptimized", "shader_programs/unoptimized_sampler_tables"),
        ] {
            for entries in ENTRIES {
                rows.push(
                    Row::new(format!("{}/{library}", entries[0]), fixture, entries, 12)
                        .buffers([answer(0, 4 * 12, F32)])
                        .textures([(0, Image::Colour(0))]),
                );
            }
        }
        rows
    }),
    ("integers-that-overflow", || {
        let types: [&'static [&'static str]; 9] = [
            &["io_char"],
            &["io_uchar"],
            &["io_short"],
            &["io_ushort"],
            &["io_int"],
            &["io_uint"],
            &["io_long_sums"],
            &["io_ulong_sums"],
            &["io_tests"],
        ];
        let library = "shader_programs/integers_that_overflow";
        (types.into_iter())
            .map(|entry| Row::new(entry[0], library, entry, 64).buffers([answer(0, 512, U32)]))
            .collect()
    }),
    ("numbers-of-constant-expressions", || {
        let library = "shader_programs/constants_reinterpreted";
        vec![
            Row::new("words", library, &["cr_words"], 8).buffers([answer(0, 128, U32)]),
            Row::new("worked", library, &["cr_worked"], 8).buffers([answer(0, 64, U32)]),
            Row::new("chosen", library, &["cr_chosen"], 8).buffers([answer(0, 32, U32)]),
        ]
    }),
    ("structs-moved-often", || {
        let library = "shader_programs/structs_moved_often";
        vec![Row::new("moved", library, &["sm_often"], 8).buffers([answer(0, 64, U32)])]
    }),
    ("seldom-forms-that-run", || {
        let words = |words: &[u64]| {
            let bytes = words.iter().flat_map(|word| word.to_le_bytes());
            Buffer::of(bytes.collect::<Vec<u8>>()).at(0, 0)
        };
        let steps = "shader_programs/seldom_steps";
        // One past 32 bits whose low half is a case's.
        let which = words(&[7, 0, 9, 0xffff_ffff, 0x1_0000_0007, 5, u64::MAX, 7]);
        vec![
            Row::new("a-switch-of-64-bits", steps, &["ss_switched"], 8)
                .buffers([which, answer(1, 16, U32)]),
            Row::new("a-dozen-long-steps", steps, &["ss_gated"], 8)
                .buffers([given(0, (0..34).map(|at| at * 5 % 9)), answer(1, 16, U32)]),
            Row::new(
                "left-for-another-thread",
                "shader_programs/seldom_holds",
                &["sh_left"],
                8,
            )
            .buffers([
                given(0, (0..8).map(|at| 11 * at + 1)),
                given(1, [3, 1, 4, 1, 5, 2, 6, 5]),
                answer(2, 8, U32),
            ]),
        ]
    }),
];

const CALLEES: &str = "shader_programs/seldom_callees";

/// Eight threads of a kernel that calls `functions` of `fixture`.
fn calling(
    name: &str,
    fixture: &'static str,
    entry: &'static [&'static str],
    functions: &'static [&'static str],
) -> Row {
    Row::new(name, "shader_programs/seldom_calls", entry, 8).linking(Linked {
        fixture,
        functions,
        depth: 1,
    })
}

const FIXTURE: &str = "shader_programs/seldom_forms";
/// The textures' width and height.
const SIZE: [u32; 2] = [4, 4];
/// What each is cleared to: values every format here holds in its range.
const COLOR: [f64; 4] = [0.75, 0.5, 0.25, 1.0];

/// `target`, cleared to `color`, as the kernel `entry` reads the texels of `read`.
fn shows_read(
    b: &mut Bench<'_>,
    target: Handle,
    color: [f64; 4],
    read: Handle,
    entry: &str,
) -> Result<(), Abort> {
    let length = 16 * (SIZE[0] * SIZE[1]) as usize;
    let into = b.zeroed(length)?;
    let kernel = b.kernel(FIXTURE, entry)?;
    b.render(&[RenderWork::Pass(RenderPass::clearing(vec![
        PassColor::cleared(target, color),
    ]))])?;
    b.compute(&[
        ComputeStep::Pipeline(kernel),
        ComputeStep::Texture {
            texture: read,
            index: 0,
        },
        ComputeStep::Buffer {
            buffer: into,
            offset: 0,
            index: 0,
        },
        ComputeStep::DispatchThreads {
            grid: [SIZE[0] * SIZE[1], 1, 1],
            threads: [SIZE[0] * SIZE[1], 1, 1],
        },
    ])?;
    let read = b.read(into, length)?;
    b.shows("texels", read, F32, 4);
    Ok(())
}

/// The whole of a texture of one level as `format`.
fn viewed(b: &mut Bench<'_>, texture: Handle, format: PixelFormat) -> Result<Handle, Abort> {
    b.view(
        texture,
        &ViewRequest {
            call: ViewCall::PixelFormat,
            format,
            texture_type: TextureType::Type2D,
            first_level: 0,
            level_count: 1,
            first_slice: 0,
            slice_count: 1,
            swizzle: TextureSwizzleChannels::DEFAULT,
        },
    )
}

/// The colour the viewed bytes are cleared to: 0x40, 0x80, 0x40, 0x40, a finite number in every
/// format of 32 bits.
const FINITE: [f64; 4] = [64.0 / 255.0, 128.0 / 255.0, 64.0 / 255.0, 64.0 / 255.0];
/// The formats of 32 bits that a shader reads as floats.
const WORDS: [PixelFormat; 10] = [
    PixelFormat::RGBA8Unorm,
    PixelFormat::RGBA8Snorm,
    PixelFormat::BGRA8Unorm,
    PixelFormat::RGB10A2Unorm,
    PixelFormat::RG11B10Float,
    PixelFormat::RGB9E5Float,
    PixelFormat::R32Float,
    PixelFormat::RG16Unorm,
    PixelFormat::RG16Snorm,
    PixelFormat::RG16Float,
];

/// A surface's texture, and one over a buffer's rows, read through a view in each format.
fn viewed_words(b: &mut Bench<'_>) {
    const PITCH: u32 = 256;
    for format in WORDS {
        b.row(&format!("a-surface-as-{format:?}"), |b| {
            let target = b.surface_texture(&SurfaceTexture {
                ostype: *b"BGRA",
                planar: false,
                planes: vec![SurfacePlane {
                    format: PixelFormat::BGRA8Unorm,
                    size: SIZE,
                    texel: 4,
                    offset: 0,
                    bytes_per_row: PITCH.into(),
                }],
                length: u64::from(PITCH * SIZE[1]),
                plane: 0,
                route: SurfaceRoute::VaApi,
                rendered: true,
                viewed: true,
            })?;
            let view = viewed(b, target, format)?;
            shows_read(b, target, FINITE, view, "sf_texels")
        });
        b.row(&format!("rows-of-a-buffer-as-{format:?}"), |b| {
            let backing = b.zeroed((PITCH * SIZE[1]) as usize)?;
            let over = OverBuffer::new(backing, 0, PITCH.into(), (4 * SIZE[0]).into());
            let target = TargetSpec::read(PixelFormat::BGRA8Unorm, SIZE).over_buffer(over);
            let target = b.target(&target.viewed())?;
            let view = viewed(b, target, format)?;
            shows_read(b, target, FINITE, view, "sf_texels")
        });
    }
}

/// The fixture whose functions call themselves and one another.
const FRAMES: &str = "shader_programs/deep_frames";

/// A triangle over 16 pixels whose vertex function's calls go four activations deep, and whose `fragment`
/// links `functions` at a `maxFragmentCallStackDepth` of `depth`.
fn recursion(b: &mut Bench<'_>, fragment: &str, functions: &[&str], depth: u32) {
    const FORMAT: PixelFormat = PixelFormat::RGBA32Uint;
    const PIXELS: [u32; 2] = [8, 2];
    b.row("drawn", |b| {
        let target = b.target(&TargetSpec::read(FORMAT, PIXELS))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let vertex = StageLinked {
            functions: &["df_down", "df_narrow", "df_wide"],
            depth: 4,
        };
        let spec = RenderPipelineSpec::new("df_covers", fragment, &colors)
            .linking(vertex, StageLinked { functions, depth });
        let pipeline = b.pipeline(FRAMES, &spec)?;
        // How many calls lie below the first, which the functions cap at what their source states.
        let bytes = (depth - 1).to_le_bytes().to_vec();
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::VertexBytes {
                bytes: bytes.clone(),
                index: 0,
            },
            RenderStep::FragmentBytes { bytes, index: 0 },
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        b.shows_texels("words", target, PIXELS, U32, 4)
    });
}

fn textures(b: &mut Bench<'_>) {
    use PixelFormat as F;
    // Neither texture holds a texel anything wrote, so none is read: whether the view is made is
    // the whole question.
    for (name, format, view) in [
        ("two-planes-as-srgb", F::RGB10A82PXR10, F::RGB10A82PXR10SRGB),
        (
            "two-planes-of-srgb-as-linear",
            F::RGB10A82PXR10SRGB,
            F::RGB10A82PXR10,
        ),
    ] {
        b.row(name, |b| {
            let texture = b.target(&TargetSpec::read(format, SIZE).unrendered())?;
            viewed(b, texture, view)?;
            b.shows_value("viewed", Value::Bool(true));
            Ok(())
        });
    }
    b.row("a-bicubic-sample-of-two-planes", |b| {
        let target = b.target(&TargetSpec::read(F::RGB10A82PXR10, SIZE))?;
        shows_read(b, target, COLOR, target, "sf_bicubic")
    });
    b.row("a-bicubic-sample-of-no-target", |b| {
        const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
        let source = b.target(&TargetSpec::read(F::RGBA8Unorm, SIZE))?;
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let pipeline = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("sf_covers", "sf_two", &colors),
        )?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::FragmentTexture {
                texture: source,
                index: 0,
            },
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[
            RenderWork::Pass(RenderPass::clearing(vec![PassColor::cleared(
                source, COLOR,
            )])),
            RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps)),
        ])?;
        b.shows_texels("plain", target, SIZE, F32, 4)
    });
    b.row("a-level-of-one-of-many", |b| {
        const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
        const PIXELS: [u32; 2] = [8, 8];
        let leveled = TargetSpec::read(F::RGBA8Unorm, [64, 64]).shaped(TargetShape::chain(7));
        let leveled = b.target(&leveled)?;
        let states = [
            b.sampler(&SamplerSpec::new())?,
            b.sampler(&SamplerSpec::new())?,
        ];
        let pick = b.words(&[95, 1])?;
        let target = b.target(&TargetSpec::read(FORMAT, PIXELS))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let pipeline = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("sf_covers", "sf_level", &colors),
        )?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::fragment_buffer(pick, 0),
            RenderStep::FragmentTextures {
                textures: vec![leveled; 96],
                first: 0,
            },
            RenderStep::FragmentSamplers {
                samplers: states.to_vec(),
                first: 0,
            },
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        b.shows_texels("levels", target, PIXELS, F32, 4)
    });
}
