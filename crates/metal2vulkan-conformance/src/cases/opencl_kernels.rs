//! Kernels of our own OpenCL C, each run in a pipeline of OpenCL mode: what it reads of each kind of
//! argument, and what the pipeline's reflection says of them.
//!
//! The kernels are `fixtures/public/opencl/*.cl`. Metal's side compiles the file itself, as Apple's
//! OpenCL has it compiled (`newLibraryWithSource:options:error:` with the compile options'
//! `sourceLanguage` 1, Apple SPI), and the runtime's side reads the module that compiler made of it
//! (`scripts/regen-opencl-fixtures`). Each argument is bound where the side's own reflection puts it
//! ([`crate::opencl_arguments`]).
//!
//! - `opencl-images`: images and a sampler, whose indices are their own and not the buffers': reads
//!   without a sampler, through constant samplers and through an argument's, and writes; a line and an
//!   array of lines, which OpenCL binds as 2D textures of height 1; an array of layers and a volume;
//!   and what each answers of its size, its channel order and its channel data type.
//! - `opencl-values`: arguments passed by value: integers of each width, a half, vectors, a structure
//!   that holds another and a union; and a structure behind a `__constant` pointer.
//! - `opencl-groups`: a kernel's required work-group size, which is the pipeline's most threads a
//!   threadgroup; `__local` memory under a barrier and an atomic; and every work-item function of a
//!   range at an offset, of dimensions the kernel states and of ones a buffer names.
//! - `opencl-conversions`: conversions that state their rounding or a saturation, of integers to
//!   `float`, floats to integers and integers to narrower ones.
//!
//! # Why this family is safe
//!
//! No kernel loops, every index it computes is of its own work-item, and each buffer and image holds
//! one element for each.

use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::opencl_arguments::{OpenClArgument, OpenClRange};
use crate::render::{Plane, ReadAt};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, SamplerAddressMode, TextureType, TextureUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("opencl-images", images).announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("opencl-values", values),
        Scene::new("opencl-groups", groups),
        Scene::new("opencl-conversions", conversions),
    ]
}

/// The bytes of `words`.
fn bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// `count` words no kernel writes, behind a pointer.
fn blank(count: usize) -> OpenClArgument {
    OpenClArgument::Pointer(bytes(vec![0xeeee_eeee; count]))
}

/// The rows every kernel has: its library's functions and its pipeline's bindings.
fn stated(b: &mut Bench<'_>, name: &str, fixture: &'static str) {
    b.row(&format!("{name}-stated"), |b| {
        b.shows_open_cl_functions("functions", fixture)?;
        b.shows_open_cl_bindings("bindings", fixture)
    });
}

// ---- Images --------------------------------------------------------------------------------------

/// An image's shape: its texture type, its size and its slices.
type Shape = (TextureType, [u32; 3], u32);

/// The texture OpenCL binds for an image of `shape` whose texels are `format`'s, `texel` bytes each:
/// its bytes are `loaded`, or none are.
fn image(
    b: &mut Bench<'_>,
    (format, texel): (PixelFormat, u32),
    (texture_type, size, slices): Shape,
    loaded: Option<&[u8]>,
) -> Result<Handle, Abort> {
    let row_pitch = size[0] * texel;
    let image_pitch = row_pitch * size[1];
    let slice = (image_pitch * size[2]) as usize;
    let uploads: Vec<Upload<'_>> = (loaded.into_iter())
        .flat_map(|bytes| (0u32..).zip(bytes.chunks_exact(slice)))
        .map(|(at, bytes)| Upload {
            level: 0,
            slice: at,
            origin: [0; 3],
            size,
            bytes,
            row_pitch,
            rows: size[1] * size[2],
            image_pitch: if size[2] > 1 { image_pitch } else { 0 },
        })
        .collect();
    let mut request = TextureRequest::read_2d(format.as_raw(), size[0], size[1])
        .used(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE);
    request.texture_type = texture_type;
    request.size = size;
    request.slices = slices;
    request.uploads = &uploads;
    b.texture(&request)
}

/// The words of `count` texels, each word its own.
fn numbered(count: u32, from: u32) -> Vec<u8> {
    bytes((0..4 * count).map(|word| from + word))
}

fn images(b: &mut Bench<'_>) {
    const IMAGES: &str = "opencl/ocl_images";
    const LAYERS: &str = "opencl/ocl_layers";
    const QUERIES: &str = "opencl/ocl_queries";
    const WORDS: (PixelFormat, u32) = (PixelFormat::RGBA32Uint, 16);
    const CODES: (PixelFormat, u32) = (PixelFormat::RGBA8Unorm, 4);
    use TextureType::{Type2D, Type2DArray, Type3D};

    stated(b, "plane", IMAGES);
    b.row("plane", |b| {
        const SIZE: [u32; 2] = [4, 2];
        let shape = (Type2D, [SIZE[0], SIZE[1], 1], 1);
        // Every code is even, so that the mean of two is whole.
        let codes: Vec<u8> = (0..32u8).map(|at| 6 * at + 16).collect();
        let [colour, copy] = [&codes[..], &[0xee; 32]].map(|held| (CODES, held));
        let filled = [0xee; 128];
        let numbers = numbered(8, 100);
        let [words, marks] = [&numbers[..], &filled].map(|held| (WORDS, held));
        let mut made = Vec::new();
        for (format, held) in [colour, copy, words, marks] {
            made.push(image(b, format, shape, Some(held))?);
        }
        let given = b.sampler(&SamplerSpec::new().addressed(SamplerAddressMode::MirrorRepeat))?;
        let arguments = [
            OpenClArgument::Image(made[0]),
            OpenClArgument::Image(made[1]),
            OpenClArgument::Sampler(given),
            blank(8 * 4 * 4),
            OpenClArgument::Image(made[2]),
            blank(8 * 4),
            OpenClArgument::Image(made[3]),
        ];
        let range = OpenClRange::new([SIZE[0], SIZE[1], 1], [SIZE[0], SIZE[1], 1], 2);
        let held = b.open_cl_run(IMAGES, &arguments, range, &[])?;
        for (name, held) in ["read", "fetched"].into_iter().zip(held) {
            b.shows(name, held, Element::U32, 4);
        }
        b.shows_texels("copy", made[1], SIZE, Element::U8, 4)?;
        b.shows_texels("marks", made[3], SIZE, Element::U32, 4)
    });
    stated(b, "layers", LAYERS);
    b.row("layers", |b| {
        let shapes: [Shape; 4] = [
            (Type2D, [4, 1, 1], 1),
            (Type2DArray, [4, 1, 1], 2),
            (Type2DArray, [4, 2, 1], 2),
            (Type3D, [4, 2, 2], 1),
        ];
        let texels = |(_, [x, y, z], slices): Shape| x * y * z * slices;
        let mut arguments = Vec::new();
        for (from, shape) in (1..).map(|at| 1000 * at).zip(shapes) {
            let held = numbered(texels(shape), from);
            arguments.push(OpenClArgument::Image(image(b, WORDS, shape, Some(&held))?));
        }
        let mut written = Vec::new();
        for shape in &shapes[..3] {
            let held = vec![0xee; 16 * texels(*shape) as usize];
            let made = image(b, WORDS, *shape, Some(&held))?;
            written.push(made);
            arguments.push(OpenClArgument::Image(made));
        }
        arguments.push(blank(16 * 4 * 4));
        let range = OpenClRange::new([4, 2, 2], [4, 2, 2], 3);
        let held = b.open_cl_run(LAYERS, &arguments, range, &[])?;
        b.shows(
            "read",
            held.into_iter().flatten().collect(),
            Element::U32,
            4,
        );
        for ((name, texture), (_, [x, y, _], slices)) in ["line", "lines", "layers"]
            .into_iter()
            .zip(written)
            .zip(shapes)
        {
            let mut held = Vec::new();
            for slice in 0..slices {
                let at = (ReadAt::new(0, slice), Plane::Whole);
                held.extend(b.texels_at(texture, at, [x, y], Element::U32, 4)?);
            }
            b.shows(name, held, Element::U32, 4 * x);
        }
        Ok(())
    });
    stated(b, "queries", QUERIES);
    b.row("queries", |b| {
        let shapes: [Shape; 6] = [
            (Type2D, [5, 3, 1], 1),
            (Type2D, [6, 2, 1], 1),
            (Type2D, [7, 1, 1], 1),
            (Type2DArray, [9, 1, 1], 3),
            (Type2DArray, [4, 2, 1], 5),
            (Type3D, [3, 4, 6], 1),
        ];
        let mut arguments = Vec::new();
        for shape in shapes {
            arguments.push(OpenClArgument::Image(image(b, CODES, shape, None)?));
        }
        arguments.extend([blank(13), blank(8)]);
        let formats: Vec<u32> = (0..12).map(|word| 0x1000 + word).collect();
        let held = b.open_cl_run(QUERIES, &arguments, OpenClRange::line(1), &formats)?;
        for ((name, held), across) in ["sizes", "formats"].into_iter().zip(held).zip([13, 2]) {
            b.shows(name, held, Element::U32, across);
        }
        Ok(())
    });
}

// ---- Values --------------------------------------------------------------------------------------

/// The kernel's `Outer`: an `Inner` of `scale`, -3 and three bytes, four floats and -9.
fn outer(scale: f32) -> Vec<u8> {
    let mut held = scale.to_le_bytes().to_vec();
    held.extend((-3i16).to_le_bytes());
    held.extend([7, 8, 9]);
    held.resize(16, 0);
    held.extend(bytes([1.25f32, -2.5, 3.75, scale].map(f32::to_bits)));
    held.push(0xf7);
    held.resize(48, 0);
    held
}

fn values(b: &mut Bench<'_>) {
    const VALUES: &str = "opencl/ocl_values";
    stated(b, "values", VALUES);
    b.row("values", |b| {
        let value = OpenClArgument::Value;
        let shorts = (0..8i16).flat_map(|at| (100 * at - 350).to_le_bytes());
        let arguments = [
            blank(41),
            value(vec![0xfb]),
            value(0xfedcu16.to_le_bytes().to_vec()),
            value((-0x1234_5678_9abci64).to_le_bytes().to_vec()),
            value(0xc248u16.to_le_bytes().to_vec()),
            value(bytes([0.5f32, -0.25, 8.0, 0.0].map(f32::to_bits))),
            value(vec![1, 2, 250, 4]),
            value(outer(6.5)),
            value(bytes([0x7fc0_1234])),
            OpenClArgument::Pointer([outer(1.0), outer(-17.5)].concat()),
            value(shorts.collect()),
            value(bytes((0..16).map(|at| 0x0101_0101 * at))),
        ];
        let held = b.open_cl_run(VALUES, &arguments, OpenClRange::line(1), &[])?;
        let out = held.into_iter().next().unwrap_or_default();
        b.shows("out", out, Element::U32, 41);
        Ok(())
    });
}

// ---- Conversions ---------------------------------------------------------------------------------

fn conversions(b: &mut Bench<'_>) {
    const CONVERSIONS: &str = "opencl/ocl_conversions";
    /// Integers a `float` holds, that lie halfway between two and past halfway, of either sign and
    /// at the ends.
    const WORDS: [i32; 12] = [
        0,
        -1,
        0x0100_0001,
        -0x0100_0001,
        0x0100_0003,
        0x0200_0005,
        i32::MAX,
        i32::MIN + 1,
        300,
        -300,
        70_000,
        -70_000,
    ];
    const FLOATS: [f32; 12] = [
        0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.25, -0.75, 255.5, 256.0, 1.0e6, -7.25,
    ];
    const WORDS_EACH: usize = 24;
    stated(b, "conversions", CONVERSIONS);
    b.row("conversions", |b| {
        let arguments = [
            blank(WORDS_EACH * WORDS.len()),
            OpenClArgument::Pointer(bytes(WORDS.map(|word| word as u32))),
            OpenClArgument::Pointer(bytes(FLOATS.map(f32::to_bits))),
        ];
        let range = OpenClRange::line(WORDS.len() as u32);
        let held = b.open_cl_run(CONVERSIONS, &arguments, range, &[])?;
        let out = held.into_iter().next().unwrap_or_default();
        b.shows("out", out, Element::U32, WORDS_EACH as u32);
        Ok(())
    });
}

// ---- Work-groups ---------------------------------------------------------------------------------

fn groups(b: &mut Bench<'_>) {
    const GROUP: &str = "opencl/ocl_group";
    const LOCAL: &str = "opencl/ocl_local";
    const ITEMS: &str = "opencl/ocl_items";
    const DIMENSIONS: &str = "opencl/ocl_dimensions";
    stated(b, "required-size", GROUP);
    b.row("required-size", |b| {
        b.shows_open_cl_max_threads("most-threads", GROUP)?;
        for (name, group) in [("in-its-size", [8, 2, 1]), ("in-smaller-groups", [4, 2, 1])] {
            let range = OpenClRange::new([16, 4, 1], group, 2);
            let held = b.open_cl_run(GROUP, &[blank(64)], range, &[])?;
            b.shows(name, held.into_iter().flatten().collect(), Element::U32, 16);
        }
        Ok(())
    });
    stated(b, "local", LOCAL);
    b.row("local", |b| {
        let arguments = [
            OpenClArgument::Pointer(bytes((0..32).map(|at| 7 * at + 1))),
            OpenClArgument::Local(32),
            blank(32),
            OpenClArgument::Local(16),
            blank(4),
        ];
        let range = OpenClRange::new([32, 1, 1], [8, 1, 1], 1);
        let held = b.open_cl_run(LOCAL, &arguments, range, &[])?;
        for ((name, held), across) in
            (["in", "reversed", "sums"].into_iter().zip(held)).zip([8, 8, 4])
        {
            b.shows(name, held, Element::U32, across);
        }
        Ok(())
    });
    stated(b, "items", ITEMS);
    for (name, range) in [
        (
            "three-dimensions",
            OpenClRange::new([8, 4, 2], [4, 2, 1], 3).at([3, 5, 7]),
        ),
        (
            "two-dimensions",
            OpenClRange::new([8, 4, 1], [4, 2, 1], 2).at([9, 0, 0]),
        ),
        ("one-dimension", OpenClRange::new([8, 1, 1], [4, 1, 1], 1)),
    ] {
        b.row(name, |b| {
            let items: u32 = range.threads.iter().product();
            let arguments = [blank(8 * items as usize), blank(6)];
            let held = b.open_cl_run(ITEMS, &arguments, range, &[])?;
            for ((name, held), across) in ["items", "whole"].into_iter().zip(held).zip([8, 6]) {
                b.shows(name, held, Element::U32, across);
            }
            Ok(())
        });
    }
    stated(b, "dimensions-a-buffer-names", DIMENSIONS);
    b.row("dimensions-a-buffer-names", |b| {
        // Not dimension 3, for which OpenCL C has the offset 0 and Metal answers the range's count
        // of dimensions, the word behind the offsets.
        let arguments = [
            OpenClArgument::Pointer(bytes((0..32).map(|at| [0, 1, 2, 4][at % 4]))),
            blank(7 * 32),
        ];
        let range = OpenClRange::new([8, 4, 1], [4, 2, 1], 2).at([3, 5, 0]);
        let held = b.open_cl_run(DIMENSIONS, &arguments, range, &[])?;
        b.shows("answers", held[1].clone(), Element::U32, 7);
        Ok(())
    });
}
