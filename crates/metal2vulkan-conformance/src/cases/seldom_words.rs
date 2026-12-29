//! Forms of the shading language that few programs write.
//!
//! - `words-behind-volatile-pointers`: a kernel whose loads and stores are volatile: of a bound
//!   buffer, of one of two buffers its thread chooses, of words and bytes an argument buffer names,
//!   of threadgroup memory and of its own; and one whose pointers are volatile, in a buffer, behind
//!   another pointer and in a thread's array.
//! - `writes-behind-a-discard`: a fragment function that discards every other pixel and then writes a
//!   buffer, a texture and an atomic counter.
//! - `high-halves-of-wide-products`: `mulhi` of 64-bit integers of each sign, one and two at a time.
//! - `pointers-in-arrays-of-structs`: kernels that put pointers into threadgroup memory, and
//!   pointers to objects of the thread, beside numbers into the elements of arrays in thread
//!   memory, at places the run knows, move the elements whole and read through what they hold.
//! - `pointers-at-chosen-places`: kernels that read or store such a pointer at one of two places the
//!   run chooses, which lie at different offsets of different objects of the thread.
//! - `null-pointers-without-optimization`: functions that are handed an object of the thread or none
//!   and compare the pointer with null, called with none alone, with both, and with a pointer the run
//!   may have stored an object's address into, in a library built without optimization.
//! - `unions-of-pointers`: a slot that holds a pointer into thread, threadgroup, device or constant
//!   memory and a tag beside it, named by the run, chosen whole, listed, written through and null.
//! - `maths-by-the-compiler-s-names`: the roundings, `exp` and `log` called by the compiler's names
//!   (`__builtin_floorf`), of `float` and `half`, alone and in the lanes of a vector.
//! - `pointers-in-packed-structures`: arrays of packed structures whose elements hold a byte and
//!   pointers into threadgroup memory, to the thread's own words and into a buffer, written, read
//!   and moved whole at places the run knows; from the compiler with its optimizations and without.
//! - `pointers-made-of-numbers`: lists that end at `(device Node *)~0ul`, places marked by it or by
//!   the pointer 1, their bits, and such marks in thread memory and in a structure. Nothing is read
//!   or written through one.
//! - `objects-in-order`: threadgroup arrays and constant tables ordered by their addresses and
//!   compared, by the compiler and by the run. Which comes first is not defined, and no word says
//!   it.
//! - `sums-closed-by-the-compiler`: loops that only add up, which the compiler replaces by a sum it
//!   takes in 65 bits, of squares from either end and of every third number, of products with
//!   factors the thread reads and with factors below zero, and as a place of a list.
//! - `sums-of-a-counter-in-64-bits`: loops that add up 64-bit numbers which count up themselves and
//!   which the compiler leaves loops, without its optimizations and, of two lanes or one inside
//!   another, with them; one that adds up what it reads; and a pointer walked by a counter.
//!
//! # Why this family is safe
//!
//! One dispatch or draw a case, each access inside its resource, each thread or pixel at words of its
//! own but for the counter, which is atomic.

use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ, USAGE_WRITE};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("words-behind-volatile-pointers", volatile),
        Scene::new("writes-behind-a-discard", discarded),
        Scene::new("high-halves-of-wide-products", products),
        // Row: none, core Metal
        Scene::new("pointers-in-arrays-of-structs", in_arrays),
        // Row: none, core Metal
        Scene::new("pointers-at-chosen-places", at_chosen_places),
        // Row: none, core Metal
        Scene::new("null-pointers-without-optimization", null_alone),
        // Row: none, core Metal
        Scene::new("unions-of-pointers", unions).announcing(&[Degradation::ThreadPointerBits]),
        // Row: none, core Metal
        Scene::new("maths-by-the-compiler-s-names", compilers_names),
        // Row: none, core Metal
        Scene::new("pointers-in-packed-structures", packed),
        // Row: none, core Metal
        Scene::new("pointers-made-of-numbers", marks),
        // Row: none, core Metal
        Scene::new("objects-in-order", in_order),
        // Row: none, core Metal
        Scene::new("sums-closed-by-the-compiler", closed_sums),
        // Row: none, core Metal
        Scene::new("sums-of-a-counter-in-64-bits", counter_sums),
    ]
}

const FIXTURE: &str = "shader_programs/seldom_words";
const THREADS: u32 = 8;

/// One dispatch of `kernel` over [`THREADS`] threads of one threadgroup, behind `steps`, with
/// `buffers` bound from slot 0.
fn dispatched(
    b: &mut Bench<'_>,
    kernel: Handle,
    buffers: &[Handle],
    mut steps: Vec<ComputeStep>,
) -> Result<(), Abort> {
    steps.push(ComputeStep::Pipeline(kernel));
    for (index, &buffer) in (0..).zip(buffers) {
        steps.push(ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        });
    }
    steps.push(ComputeStep::DispatchThreads {
        grid: [THREADS, 1, 1],
        threads: [THREADS, 1, 1],
    });
    b.compute(&steps)
}

fn volatile(b: &mut Bench<'_>) {
    b.row("a-kernel", |b| {
        let count = |from: u32, words: u32| (from..from + words).collect::<Vec<u32>>();
        let bound = b.words(&count(1, 24))?;
        let other = b.words(&count(201, 8))?;
        let words = b.words(&count(3001, 8))?;
        let bytes = b.buffer(&[10, 20, 30, 40, 250, 251, 252, 253])?;
        let named = b.arguments(&[
            ArgumentSlot::Address {
                buffer: words,
                offset: 0,
            },
            ArgumentSlot::Address {
                buffer: bytes,
                offset: 0,
            },
        ])?;
        let pick = b.words(&[0b1011_0010])?;
        let steps = vec![
            ComputeStep::UseResources {
                resources: vec![PassResource::Buffer(words), PassResource::Buffer(bytes)],
                usage: USAGE_READ | USAGE_WRITE,
            },
            ComputeStep::ThreadgroupMemory {
                length: 4 * THREADS,
                index: 0,
            },
        ];
        let buffers = [bound, named, other, pick];
        let kernel = b.kernel(FIXTURE, "sw_volatile")?;
        dispatched(b, kernel, &buffers, steps)?;
        for (name, buffer, length, element) in [
            ("bound", bound, 96, Element::U32),
            ("other", other, 32, Element::U32),
            ("named-words", words, 32, Element::U32),
            ("named-bytes", bytes, 8, Element::U8),
        ] {
            let held = b.read(buffer, length)?;
            b.shows(name, held, element, THREADS);
        }
        Ok(())
    });
    b.row("a-kernel-of-such-pointers", |b| {
        let counted = |from: u32| (from..from + 16).collect::<Vec<u32>>();
        let words = [1, 101, 1001, 2001].map(|from| b.words(&counted(from)));
        let [first, second, third, fourth] = words;
        let kept = [first?, second?, third?, fourth?];
        let slots = kept.map(|buffer| ArgumentSlot::Address { buffer, offset: 0 });
        let named = b.arguments(&slots)?;
        let outer = b.arguments(&[ArgumentSlot::Address {
            buffer: named,
            offset: 0,
        }])?;
        let out = b.zeroed(4 * THREADS as usize)?;
        let mut resources = kept.map(PassResource::Buffer).to_vec();
        resources.push(PassResource::Buffer(named));
        let steps = vec![ComputeStep::UseResources {
            resources,
            usage: USAGE_READ | USAGE_WRITE,
        }];
        let kernel = b.kernel("shader_programs/volatile_pointers", "vp_kept")?;
        dispatched(b, kernel, &[named, outer, out], steps)?;
        for (name, buffer, length) in [
            ("read", out, 32),
            ("written-by-even", kept[1], 64),
            ("written-by-odd", kept[3], 64),
        ] {
            let held = b.read(buffer, length)?;
            b.shows(name, held, Element::U32, THREADS);
        }
        Ok(())
    });
}

fn discarded(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [8, 8];
    const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
    const WORDS: PixelFormat = PixelFormat::RGBA32Uint;
    b.row("a-draw", |b| {
        let codes: Vec<u8> = (0..4 * SIZE[0] * SIZE[1]).map(|at| at as u8).collect();
        let from = b.target(&TargetSpec::read(COLOR, SIZE))?;
        let held = b.buffer(&codes)?;
        b.render(&[RenderWork::WriteTexturePlane {
            from: held,
            offset: 0,
            row_pitch: 4 * SIZE[0],
            size: SIZE,
            texture: from,
            plane: Plane::Whole,
            at: ReadAt::default(),
        }])?;
        let into = b.target(&TargetSpec::read(WORDS, SIZE).written())?;
        let zeros = b.zeroed(16 * (SIZE[0] * SIZE[1]) as usize)?;
        b.render(&[RenderWork::WriteTexturePlane {
            from: zeros,
            offset: 0,
            row_pitch: 16 * SIZE[0],
            size: SIZE,
            texture: into,
            plane: Plane::Whole,
            at: ReadAt::default(),
        }])?;
        let out = b.zeroed(4 * (SIZE[0] * SIZE[1]) as usize)?;
        let counted = b.zeroed(4)?;
        let target = b.target(&TargetSpec::read(COLOR, SIZE))?;
        let colors = [Some(ColorState::new(COLOR))];
        let spec = RenderPipelineSpec::new("sw_vertex", "sw_behind_a_discard", &colors);
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::fragment_buffer(out, 0),
            RenderStep::fragment_buffer(counted, 1),
            RenderStep::FragmentTexture {
                texture: into,
                index: 0,
            },
            RenderStep::FragmentTexture {
                texture: from,
                index: 1,
            },
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(target, [1.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        b.shows_texels("drawn", target, SIZE, Element::U8, 4)?;
        b.shows_texels("written", into, SIZE, Element::U32, 4)?;
        let words = b.read(out, 4 * (SIZE[0] * SIZE[1]) as usize)?;
        b.shows("words", words, Element::U32, SIZE[0]);
        let count = b.read(counted, 4)?;
        b.shows("counted", count, Element::U32, 1);
        Ok(())
    });
}

fn products(b: &mut Bench<'_>) {
    /// Pairs of factors: the ends of each sign's range, words with one half alone, and mixed bits.
    #[rustfmt::skip]
    const FACTORS: [u64; 16] = [
        0, u64::MAX,                                  u64::MAX, u64::MAX,
        1 << 63, 1 << 63,                             1 << 63, u64::MAX,
        0xffff_ffff, 0xffff_ffff_0000_0000,           0x1_0000_0000, 0xffff_ffff,
        0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0x7fff_ffff_ffff_ffff, 3,
    ];
    b.row("mulhi", |b| {
        let factors = b.buffer(&FACTORS.map(u64::to_le_bytes).concat())?;
        let out = b.zeroed(32 * THREADS as usize)?;
        let pipeline = b.kernel("shader_programs/wide_products", "wp_high")?;
        b.compute(&[
            ComputeStep::Pipeline(pipeline),
            ComputeStep::Buffer {
                buffer: factors,
                offset: 0,
                index: 0,
            },
            ComputeStep::Buffer {
                buffer: out,
                offset: 0,
                index: 1,
            },
            ComputeStep::DispatchThreads {
                grid: [THREADS, 1, 1],
                threads: [THREADS, 1, 1],
            },
        ])?;
        let read = b.read(out, 32 * THREADS as usize)?;
        b.shows("signed, unsigned, vectors", read, Element::U64, 4);
        Ok(())
    });
}

fn in_arrays(b: &mut Bench<'_>) {
    let kernels = [
        "oa_kinds",
        "oa_places",
        "oa_stack",
        "oa_packs",
        "oa_wide",
        "oa_moved",
        "oa_rows",
    ];
    own_objects(b, "shader_programs/object_arrays", &kernels, "");
}

fn at_chosen_places(b: &mut Bench<'_>) {
    let kernels = ["cp_put", "cp_elements", "cp_walk", "cp_maybe"];
    own_objects(b, "shader_programs/chosen_places", &kernels, "");
}

fn null_alone(b: &mut Bench<'_>) {
    let kernels = ["na_alone", "na_both", "na_hidden", "na_members"];
    own_objects(b, "shader_programs/null_alone_o0", &kernels, "");
}

fn packed(b: &mut Bench<'_>) {
    let kernels = ["po_links", "po_shelf", "po_moved"];
    own_objects(b, "shader_programs/packed_objects", &kernels, "");
    own_objects(
        b,
        "shader_programs/packed_objects_o0",
        &kernels,
        "-without-optimization",
    );
}

/// A row for each of `kernels`, its name and `form`, over 32 words given and 32 of threadgroup
/// memory for each thread.
fn own_objects(b: &mut Bench<'_>, fixture: &'static str, kernels: &[&'static str], form: &str) {
    /// The words of threadgroup memory each thread has.
    const OWN: u32 = 32;
    for &name in kernels {
        b.row(&format!("{name}{form}"), |b| {
            let given: Vec<u32> = (0..32u32)
                .map(|i| (i + 1).wrapping_mul(0x9e37_79b1).rotate_left(i))
                .collect();
            let (out, given) = (b.zeroed(4 * THREADS as usize)?, b.words(&given)?);
            let kernel = b.kernel(fixture, name)?;
            let memory = ComputeStep::ThreadgroupMemory {
                length: 4 * OWN * THREADS,
                index: 0,
            };
            dispatched(b, kernel, &[out, given], vec![memory])?;
            let words = b.read(out, 4 * THREADS as usize)?;
            b.shows("words", words, Element::U32, THREADS);
            Ok(())
        });
    }
}

fn unions(b: &mut Bench<'_>) {
    /// The bytes of threadgroup memory, four words for each thread.
    const SHARED: u32 = 16 * THREADS;
    // Whether each reads the table and threadgroup memory too.
    let kernels = [
        ("pu_named", true),
        ("pu_chosen", false),
        ("pu_listed", true),
        ("pu_changed", false),
        ("pu_absent", false),
    ];
    let words = |seed: u32, count: u32| -> Vec<u32> {
        (seed..seed + count)
            .map(|i| i.wrapping_mul(0x9e37_79b1).rotate_left(i % 32))
            .collect()
    };
    for fixture in [
        "shader_programs/pointer_unions",
        "shader_programs/pointer_unions_o0",
    ] {
        for (name, all) in kernels {
            // Metal's optimized build of `pu_changed` answers otherwise than its unoptimized one,
            // cause not known: the unoptimized one is compared.
            if name == "pu_changed" && !fixture.ends_with("_o0") {
                continue;
            }
            let row = match fixture.ends_with("_o0") {
                true => format!("{name}-without-optimization"),
                false => name.to_owned(),
            };
            b.row(&row, |b| {
                let out = b.zeroed(4 * THREADS as usize)?;
                let mut buffers = vec![out, b.words(&words(1, 48))?];
                let mut memory = Vec::new();
                if all {
                    buffers.push(b.words(&words(100, 16))?);
                    memory.push(ComputeStep::ThreadgroupMemory {
                        length: SHARED,
                        index: 0,
                    });
                }
                let kernel = b.kernel(fixture, name)?;
                dispatched(b, kernel, &buffers, memory)?;
                let words = b.read(out, 4 * THREADS as usize)?;
                b.shows("words", words, Element::U32, THREADS);
                Ok(())
            });
        }
    }
}

fn compilers_names(b: &mut Bench<'_>) {
    const FIXTURE: &str = "shader_programs/compiler_maths";
    b.row("rounded", |b| {
        // Ties to either side, fractions near a whole number, and what a `half` holds exactly.
        let numbers = [2.5f32, -2.5, 0.5, -0.5, 1.4375, 3.9375, -7.1875, 1000.5];
        let read = b.buffer(&numbers.map(f32::to_le_bytes).concat())?;
        let out = b.zeroed(4 * 32 * THREADS as usize)?;
        let kernel = b.kernel(FIXTURE, "cm_rounded")?;
        dispatched(b, kernel, &[read, out], Vec::new())?;
        let held = b.read(out, 4 * 32 * THREADS as usize)?;
        b.shows("a-line-a-number", held, Element::I32, 32);
        Ok(())
    });
    b.row("grown", |b| {
        // Exponents and numbers whose scaled answers lie far from a half.
        #[rustfmt::skip]
        let pairs = [
            0.0f32, 1.0,  1.0, 2.5,  -1.0, 0.375,  2.25, 12.0,
            -3.75, 100.0,  5.0, 0.03125,  0.25, 7.5,  7.5, 3.0,
        ];
        let read = b.buffer(&pairs.map(f32::to_le_bytes).concat())?;
        let out = b.zeroed(4 * 4 * THREADS as usize)?;
        let kernel = b.kernel(FIXTURE, "cm_grown")?;
        dispatched(b, kernel, &[read, out], Vec::new())?;
        let held = b.read(out, 4 * 4 * THREADS as usize)?;
        b.shows("exp, log, of a half", held, Element::I32, 4);
        Ok(())
    });
}

fn marks(b: &mut Bench<'_>) {
    /// The bytes of a kernel's nodes, four of 16 for each thread.
    const NODES: usize = 16 * 4 * THREADS as usize;
    let kernels = [
        ("em_walked", 3),
        ("em_pushed", 3),
        ("em_kinds", 3),
        ("em_bits", 3),
        // The two without nodes.
        ("em_listed", 2),
        ("em_viewed", 2),
    ];
    for (name, buffers) in kernels {
        b.row(name, |b| {
            let mut given: Vec<u32> = (0..32u32)
                .map(|i| (i + 1).wrapping_mul(0x9e37_79b1).rotate_left(i))
                .collect();
            // One thread's list stays empty.
            given[6] &= !15;
            let (out, given) = (b.zeroed(4 * THREADS as usize)?, b.words(&given)?);
            let nodes = b.zeroed(NODES)?;
            let kernel = b.kernel("shader_programs/end_marks", name)?;
            let bound: Vec<Handle> = [out, given, nodes].into_iter().take(buffers).collect();
            dispatched(b, kernel, &bound, Vec::new())?;
            let words = b.read(out, 4 * THREADS as usize)?;
            b.shows("words", words, Element::U32, THREADS);
            Ok(())
        });
    }
}

fn in_order(b: &mut Bench<'_>) {
    let kernels = [
        "oo_groups",
        "oo_tables",
        "oo_places",
        "oo_rows",
        "oo_sorted",
    ];
    for name in kernels {
        b.row(name, |b| {
            let given: Vec<u32> = (0..THREADS)
                .map(|i| (i + 1).wrapping_mul(0x9e37_79b1).rotate_left(i))
                .collect();
            let (out, given) = (b.zeroed(4 * THREADS as usize)?, b.words(&given)?);
            let kernel = b.kernel("shader_programs/object_order", name)?;
            dispatched(b, kernel, &[out, given], Vec::new())?;
            let words = b.read(out, 4 * THREADS as usize)?;
            b.shows("words", words, Element::U32, THREADS);
            Ok(())
        });
    }
}

fn closed_sums(b: &mut Bench<'_>) {
    let kernels = [
        "cs_squares",
        "cs_squares_above",
        "cs_down",
        "cs_thirds",
        "cs_placed",
        "cs_products",
        "cs_signed",
    ];
    // Counts from none to the most a kernel takes; the bits above are no part of a count, and are
    // read whole where a kernel takes a word as a factor.
    const COUNTS: [u32; THREADS as usize] = [
        0,
        1,
        0x0003_0002,
        0x9e37_0007,
        0x0001_0064,
        0x7fff_1235,
        0x0000_fffe,
        0xffff_ffff,
    ];
    for name in kernels {
        b.row(name, |b| {
            let (read, out) = (b.words(&COUNTS)?, b.zeroed(4 * THREADS as usize)?);
            let kernel = b.kernel("shader_programs/closed_sums", name)?;
            dispatched(b, kernel, &[read, out], Vec::new())?;
            let words = b.read(out, 4 * THREADS as usize)?;
            b.shows("a word a thread", words, Element::U32, THREADS);
            Ok(())
        });
    }
}

fn counter_sums(b: &mut Bench<'_>) {
    // Counts from none to the most a kernel takes, below bits that are no part of one.
    const COUNTS: [u32; THREADS as usize] = [
        0,
        1,
        0x3000_0002,
        0x9e37_0007,
        0x0001_0064,
        0x7fff_1235,
        0x0000_0bfe,
        0xffff_ffff,
    ];
    let optimized = ["ks_lanes", "ks_counted", "ks_loaded"];
    let unoptimized = [
        "ks_up",
        "ks_started",
        "ks_squares",
        "ks_signed",
        "ks_twice",
        "ks_lanes",
        "ks_counted",
        "ks_nested",
        "ks_loaded",
        "ks_walked",
    ];
    let rows = (optimized.map(|name| (name, "shader_programs/counter_sums", ""))).into_iter();
    let plain = unoptimized.map(|name| (name, "shader_programs/counter_sums_o0", "-unoptimized"));
    for (name, fixture, how) in rows.chain(plain) {
        b.row(&format!("{name}{how}"), |b| {
            let (read, out) = (b.words(&COUNTS)?, b.zeroed(4 * THREADS as usize)?);
            let kernel = b.kernel(fixture, name)?;
            dispatched(b, kernel, &[read, out], Vec::new())?;
            let words = b.read(out, 4 * THREADS as usize)?;
            b.shows("a word a thread", words, Element::U32, THREADS);
            Ok(())
        });
    }
}
