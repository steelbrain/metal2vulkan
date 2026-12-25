//! The words kernels write whose shapes the translator once refused or answered wrongly: pointers
//! of no named space, pointers held in a thread's memory, a table of constexpr samplers, a
//! program-scope constant made from a function constant, a buffer's last bytes, rows of four words
//! of a constant table behind tables of other lengths, zeros whose sign the arithmetic decides,
//! integers a compiler may read with the wrong sign, a kernel's own memory, and the width of a
//! SIMD-group under the attribute an older language version has for it.
//!
//! One case a fixture, one row a kernel. A row states its buffers' bytes, its function constants,
//! its grid and the buffers it reads back, and its site is each such buffer whole, one row of
//! elements a thread, so a difference names the thread and the word. What each word should be is
//! in the fixture's own source; here only Metal's recorded answer counts.
//!
//! Every output byte holds `FILL` before the dispatch, so a word the kernel leaves alone is
//! compared like any other. Every value is an integer, or a `float` whose arithmetic is exact, so
//! every byte compares exactly.
//!
//! Nothing here can fault a GPU: one threadgroup a row, every loop bounded by a constant of the
//! source, every access inside its buffer, and every sample of a texture under an address mode
//! that takes any coordinate. Two kernels of the fixtures are left out: `pooled_context`, which
//! reads through a pointer an argument buffer holds, and `thread_bits_wild`, whose pointers Metal
//! does not define.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, ArgumentSlot, Bindings, Case, Handle, Input, MetalSource, Side,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::recording::ShaderRef;
use crate::replay::notice_allowance;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{DataType, PixelFormat};

/// The byte every output buffer holds before a row runs.
const FILL: u8 = 0xab;

/// Where a row's one texture goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Texture {
    /// The kernel takes none.
    None,
    /// `setTexture:atIndex:` 0.
    Slot,
    /// The one member of an argument buffer, bound after the row's own buffers.
    Argument,
}

/// How a row reads a buffer back.
#[derive(Clone, Copy)]
struct ReadBack {
    /// The buffer's index.
    buffer: usize,
    element: Element,
    /// The elements a thread writes: one row of the site.
    a_thread: u32,
}

/// One kernel's run.
struct Row {
    entry: &'static str,
    /// The bytes of the buffers at 0 up.
    buffers: Vec<Vec<u8>>,
    constants: Vec<ConstantValue>,
    texture: Texture,
    /// Threads of the one threadgroup.
    threads: u32,
    reads: ReadBack,
    /// Whether the row states `staticThreadgroupMemoryLength` too.
    static_length: bool,
}

impl Row {
    /// `entry` over `threads` threads, writing `a_thread` elements each to buffer 0, the other
    /// buffers `inputs` from 1.
    fn new(
        entry: &'static str,
        threads: u32,
        element: Element,
        a_thread: u32,
        inputs: Vec<Vec<u8>>,
    ) -> Self {
        let out = vec![FILL; (threads * a_thread * element.size()) as usize];
        Self {
            entry,
            buffers: std::iter::once(out).chain(inputs).collect(),
            constants: Vec::new(),
            texture: Texture::None,
            threads,
            reads: ReadBack {
                buffer: 0,
                element,
                a_thread,
            },
            static_length: false,
        }
    }

    /// `entry`, one thread, over `buffers`, reading back the `last` one's `element`s.
    fn single(entry: &'static str, buffers: Vec<Vec<u8>>, element: Element) -> Self {
        let buffer = buffers.len() - 1;
        let a_thread = buffers[buffer].len() as u32 / element.size();
        Self {
            entry,
            buffers,
            constants: Vec::new(),
            texture: Texture::None,
            threads: 1,
            reads: ReadBack {
                buffer,
                element,
                a_thread,
            },
            static_length: false,
        }
    }

    fn layout(&self) -> ByteLayout {
        let ReadBack {
            element, a_thread, ..
        } = self.reads;
        ByteLayout::rows(
            self.threads,
            element,
            a_thread,
            a_thread * element.size(),
            Gaps::Compared,
        )
    }
}

/// One fixture's kernels.
pub struct KernelWords {
    name: &'static str,
    fixture: &'static str,
    rows: fn() -> Vec<Row>,
    /// The notice its kernels announce beside the suite's own: the number of a thread pointer's
    /// bits is not Metal's, and no row stores a word that depends on it.
    notice: Option<Degradation>,
}

/// `values` as little-endian bytes.
fn floats(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn generic_rows() -> Vec<Row> {
    [
        ("generic_spaces", 8),
        ("generic_null", 4),
        ("generic_slots", 4),
        ("generic_fields", 4),
        ("generic_array", 4),
        ("generic_captured", 4),
        ("generic_functor", 4),
    ]
    .into_iter()
    .map(|(entry, words)| Row::new(entry, 8, Element::F32, words, counts_up()))
    .collect()
}

/// `in[i] = i`, as the mixed generic pointers read it.
fn counts_up() -> Vec<Vec<u8>> {
    vec![floats((0..16u8).map(f32::from))]
}

/// A generic pointer into the thread's or the device's memory as the run decides.
fn generic_mixed_rows() -> Vec<Row> {
    let words = Row::new("generic_mixed", 8, Element::F32, 1, counts_up());
    vec![words]
}

/// The same written through, null, and in a third space round a loop.
fn mixed_pointer_rows() -> Vec<Row> {
    [("mixed_store", 8), ("mixed_null", 4), ("mixed_three", 2)]
        .into_iter()
        .map(|(entry, words)| Row::new(entry, 8, Element::F32, words, counts_up()))
        .collect()
}

/// Atomics through generic pointers: the third buffer holds the device words they reach.
fn generic_atomic_rows() -> Vec<Row> {
    let row = |entry, a_thread, device: usize| {
        let inputs = counts_up().into_iter().chain([vec![0; 4 * device]]);
        Row::new(entry, 8, Element::U32, a_thread, inputs.collect())
    };
    vec![row("mixed_atomic", 2, 1), row("atomic_operations", 8, 8)]
}

/// `in[i] = i + 0.5`, as both thread-pointer fixtures read it.
fn halves_up() -> Vec<u8> {
    floats((0..16u8).map(|i| f32::from(i) + 0.5))
}

fn pooled_rows() -> Vec<Row> {
    let row = |entry, more: Vec<Vec<u8>>| {
        let inputs = std::iter::once(halves_up()).chain(more).collect();
        Row::new(entry, 8, Element::F32, 8, inputs)
    };
    vec![
        row("pooled_closures", Vec::new()),
        row("pooled_bytes", vec![8i32.to_le_bytes().to_vec()]),
    ]
}

/// A thread pointer's bits through device memory, as they were and computed on.
fn pooled_spill_rows() -> Vec<Row> {
    let inputs = vec![halves_up(), vec![0; 8 * 8]];
    vec![Row::new("pooled_spill", 8, Element::F32, 8, inputs)]
}

fn thread_pointer_bits_rows() -> Vec<Row> {
    let inputs = vec![halves_up(), vec![0; 8 * 32]];
    vec![Row::new("thread_bits_moved", 8, Element::F32, 8, inputs)]
}

fn nullable_rows() -> Vec<Row> {
    vec![Row::new(
        "nullable_private",
        8,
        Element::F32,
        8,
        vec![halves_up()],
    )]
}

fn static_initializer_rows() -> Vec<Row> {
    let mut row = Row::new("k", 4, Element::U32, 4, Vec::new());
    let constant = |index, data_type, bytes: &[u8]| ConstantValue {
        at: ConstantAt::Index(index),
        data_type,
        bytes: bytes.to_vec(),
    };
    // Lanes past 127, which a signed widening would answer otherwise.
    row.constants = vec![
        constant(0, DataType::UChar4, &[3, 128, 200, 255]),
        constant(1, DataType::UChar, &[250]),
    ];
    vec![row]
}

/// The coordinates each of the table's four samplers takes: half a texel before the texture and
/// past it, one and a half before, inside, and one and a half past.
const TABLE_XS: [f32; 5] = [-0.125, 1.125, -0.375, 0.625, 1.375];

/// The 4 by 1 `RGBA8Unorm` texture the table samples: red, green, blue, white.
const TABLE_TEXELS: [u8; 16] = [
    255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
];

fn sampler_table_rows() -> Vec<Row> {
    let threads = 4 * TABLE_XS.len() as u32;
    let which: Vec<u8> = (0..threads).flat_map(|i| (i % 4).to_le_bytes()).collect();
    let xs = floats((0..threads).map(|i| TABLE_XS[(i / 4) as usize]));
    [
        ("sampler_table_slot", Texture::Slot),
        ("sampler_table_held", Texture::Argument),
    ]
    .into_iter()
    .map(|(entry, texture)| Row {
        texture,
        ..Row::new(
            entry,
            threads,
            Element::F32,
            4,
            vec![which.clone(), xs.clone()],
        )
    })
    .collect()
}

/// The last whole load of a buffer whose length is no multiple of 4.
fn load_rows(entry: &'static str, bytes: &[u8]) -> Vec<Row> {
    vec![Row::single(
        entry,
        vec![bytes.to_vec(), vec![FILL; 4]],
        Element::U32,
    )]
}

fn end_byte_rows() -> Vec<Row> {
    load_rows("buffer_end_byte_load", &[1, 2, 3, 4, 5, 0xc6])
}

fn end_byte_constant_rows() -> Vec<Row> {
    load_rows("buffer_end_byte_load_constant", &[1, 2, 3, 4, 5, 0xc6])
}

fn end_half_rows() -> Vec<Row> {
    load_rows(
        "buffer_end_half_load",
        &[1, 2, 3, 4, 5, 6, 7, 8, 0x34, 0xd2],
    )
}

fn end_store_rows() -> Vec<Row> {
    vec![Row::single(
        "buffer_end_byte_store",
        vec![vec![1, 2, 3, 4, 5, 6]],
        Element::U8,
    )]
}

/// What `zero_signs_carried` and `zero_signs_summed` read: `x` and `y` of each thread. Each zero
/// stands beside a `y` of either sign, and every sum, product and quotient of the others is exact.
/// The first `x` is the one kernel's `z`, `+0`, the second the other's `m`, `-0`. No `x` is a
/// denormal: a device may read one as a zero or not.
const CARRIED: [[f32; 2]; 8] = [
    [0.0, 2.0],
    [-0.0, 2.0],
    [0.0, -2.0],
    [-0.0, -2.0],
    [1.5, 0.5],
    [-1.5, -4.0],
    [1024.0, 0.25],
    [-0.25, 8.0],
];

/// What `zero_signs_half` reads, as bits: `x` and `y` of each thread, both zeros beside 2 and -2,
/// then 1.5, -1.5, 1024 and -0.25 beside 0.5, -4, 0.25 and 8. The second `x` is its `m`.
const HALVES: [[u16; 8]; 2] = [
    [0, 0x8000, 0, 0x8000, 0x3e00, 0xbe00, 0x6400, 0xb400],
    [
        0x4000, 0x4000, 0xc000, 0xc000, 0x3800, 0xc400, 0x3400, 0x4800,
    ],
];

/// `values` as little-endian bytes.
fn halves(values: [u16; 8]) -> Vec<u8> {
    values.into_iter().flat_map(u16::to_le_bytes).collect()
}

/// Both zeros, and values of either sign no operation of the kernel rounds; then the same zeros
/// taken by another operation at once, of `float`s and of `half`s.
fn zero_sign_rows() -> Vec<Row> {
    let xs = [0.0, -0.0, 1.5, -1.5, 3.0, -3.0, 1024.0, -0.25];
    let carried = [0, 1]
        .map(|of| floats(CARRIED.map(|pair| pair[of])))
        .to_vec();
    vec![
        Row::new("zero_signs", 8, Element::U32, 4, vec![floats(xs)]),
        Row::new("zero_signs_carried", 8, Element::U32, 4, carried.clone()),
        Row::new("zero_signs_summed", 8, Element::U32, 4, carried),
        Row::new(
            "zero_signs_half",
            8,
            Element::U16,
            8,
            HALVES.map(halves).to_vec(),
        ),
    ]
}

/// Operands about each word's boundary, of high words 0, 1, 2^31 and all ones.
fn long_operands() -> Vec<u8> {
    let lows = [0, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
    let highs = [0, 1, 0x8000_0000, 0xffff_ffff];
    let of = |high: u64| lows.map(|low: u64| (high << 32 | low).to_le_bytes());
    highs.into_iter().flat_map(of).flatten().collect()
}

/// Sums and splits of 64-bit integers, and conversions of 8 and 16-bit ones, each about the value
/// whose top bit a compiler may read as a sign.
fn integer_word_rows() -> Vec<Row> {
    let shorts = [0u16, 1, 0x7fff, 0x8000, 40_000, 0xff00, 0xfffe, 0xffff];
    let shorts = shorts.into_iter().flat_map(u16::to_le_bytes).collect();
    let bytes = vec![0, 1, 2, 126, 127, 128, 254, 255];
    vec![
        Row::new("word_sums", 16, Element::U32, 12, vec![long_operands()]),
        Row::new("word_splits", 8, Element::U32, 8, vec![long_operands()]),
        Row::new("narrow_floats", 8, Element::U32, 12, vec![bytes, shorts]),
    ]
}

fn own_memory_rows() -> Vec<Row> {
    let row = |entry, threads, static_length| Row {
        static_length,
        ..Row::new(entry, threads, Element::U32, 1, Vec::new())
    };
    vec![
        row("private_past_the_floor", 64, false),
        row("static_5", 5, true),
        row("static_257", 5, true),
    ]
}

/// `[[thread_execution_width]]` as a language version up to 2.4 states it, whole and as a `ushort`.
fn width_rows() -> Vec<Row> {
    ["wm_width_uint", "wm_width_ushort"]
        .map(|entry| Row::new(entry, 64, Element::U32, 1, Vec::new()))
        .into()
}

/// Every row of four words of the last constant table, over the tables before it.
fn table_rows() -> Vec<Row> {
    let which: Vec<u8> = (0..9u32).rev().flat_map(u32::to_le_bytes).collect();
    [
        "table_rows_165",
        "table_rows_1221",
        "table_rows_bytes",
        "table_pairs_165",
    ]
    .into_iter()
    .map(|entry| Row::new(entry, 9, Element::U32, 5, vec![which.clone()]))
    .collect()
}

/// The cases of the family.
pub fn all() -> Vec<KernelWords> {
    let case = |name, fixture, rows| KernelWords {
        name,
        fixture,
        rows,
        notice: None,
    };
    let bits = |name, fixture, rows| KernelWords {
        notice: Some(Degradation::ThreadPointerBits),
        ..case(name, fixture, rows)
    };
    vec![
        case(
            "kernel-words-generic-pointers",
            "generic_pointers",
            generic_rows,
        ),
        case(
            "kernel-words-generic-mixed",
            "generic_pointers",
            generic_mixed_rows,
        ),
        case(
            "kernel-words-mixed-pointers",
            "mixed_pointers",
            mixed_pointer_rows,
        ),
        case(
            "kernel-words-generic-atomics",
            "generic_atomics",
            generic_atomic_rows,
        ),
        case("kernel-words-pooled-cells", "pooled_cells", pooled_rows),
        case("kernel-words-zero-signs", "zero_signs", zero_sign_rows),
        case(
            "kernel-words-integer-words",
            "integer_words",
            integer_word_rows,
        ),
        bits(
            "kernel-words-pooled-spill",
            "pooled_cells",
            pooled_spill_rows,
        ),
        bits(
            "kernel-words-thread-pointer-bits",
            "thread_pointer_bits",
            thread_pointer_bits_rows,
        ),
        case(
            "kernel-words-nullable-private",
            "nullable_private",
            nullable_rows,
        ),
        case(
            "kernel-words-static-initializer-lanes",
            "fold_static_init_widen",
            static_initializer_rows,
        ),
        case(
            "kernel-words-sampler-table",
            "sampler_table",
            sampler_table_rows,
        ),
        case(
            "kernel-words-last-byte",
            "buffer_end_byte_load",
            end_byte_rows,
        ),
        case(
            "kernel-words-last-byte-constant",
            "buffer_end_byte_load_constant",
            end_byte_constant_rows,
        ),
        case(
            "kernel-words-last-half",
            "buffer_end_half_load",
            end_half_rows,
        ),
        case(
            "kernel-words-last-byte-stored",
            "buffer_end_byte_store",
            end_store_rows,
        ),
        case("kernel-words-table-rows", "table_rows", table_rows),
        case(
            "kernel-words-own-memory",
            "kernel_private_and_static_memory",
            own_memory_rows,
        ),
        case("kernel-words-width-metal-2-4", "width_metal24", width_rows),
    ]
}

impl KernelWords {
    fn fixture(&self, entry: &'static str) -> Fixture {
        Fixture {
            name: self.fixture,
            entry,
        }
    }
}

impl Case for KernelWords {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        let notices = self.notice.iter();
        notices.map(|kind| notice_allowance(kind.code())).collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let rows = (self.rows)();
        let entries: Vec<&str> = rows.iter().map(|row| row.entry).collect();
        self.fixture(rows[0].entry).shaders(&entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let rows = (self.rows)();
        let mut inputs = self.fixture(rows[0].entry).inputs()?;
        for row in &rows {
            for (index, bytes) in row.buffers.iter().enumerate() {
                inputs.push(Input::bytes(format!("{}/buffer:{index}", row.entry), bytes));
            }
            for (index, constant) in row.constants.iter().enumerate() {
                inputs.push(Input::bytes(
                    format!("{}/constant:{index}", row.entry),
                    &constant.bytes,
                ));
            }
            if row.texture != Texture::None {
                inputs.push(Input::bytes(
                    format!("{}/texture", row.entry),
                    &TABLE_TEXELS,
                ));
            }
            inputs.push(Input::bytes(
                format!("{}/threads", row.entry),
                &row.threads.to_le_bytes(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let rows = (self.rows)();
        let library = self
            .fixture(rows[0].entry)
            .library(side, sites, "library")?;
        for row in &rows {
            let at = |site: &str| format!("{}/{site}", row.entry);
            let pipeline = made(
                sites,
                &at("pipeline"),
                if row.constants.is_empty() {
                    side.compute_pipeline(library, row.entry)
                } else {
                    side.compute_pipeline_with_constants(library, row.entry, &row.constants)
                },
            )?;
            if row.static_length {
                call(
                    sites,
                    &at("static-threadgroup-memory-length"),
                    side.static_threadgroup_memory_length(pipeline),
                    |length| Value::Uint(*length),
                )?;
            }
            let mut buffers: Vec<Handle> = Vec::new();
            for (index, bytes) in row.buffers.iter().enumerate() {
                buffers.push(made(
                    sites,
                    &at(&format!("buffer/{index}")),
                    side.buffer(bytes),
                )?);
            }
            let mut textures = Vec::new();
            if row.texture != Texture::None {
                let uploads = [Upload::level_0([4, 1], 16, 1, &TABLE_TEXELS)];
                let request = TextureRequest::read_2d(PixelFormat::RGBA8Unorm.as_raw(), 4, 1)
                    .loaded(&uploads);
                let texture = made(sites, &at("texture"), side.texture(&request))?;
                if row.texture == Texture::Slot {
                    textures.push(texture);
                } else {
                    buffers.push(made(
                        sites,
                        &at("argument-buffer"),
                        side.argument_buffer(&[ArgumentSlot::Texture(texture)]),
                    )?);
                }
            }
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::new(&textures, &buffers),
                    &[],
                    [row.threads, 1, 1],
                    [row.threads, 1, 1],
                ),
            )?;
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let index = row.reads.buffer;
            let read = call(
                sites,
                &at("read-back"),
                side.read_buffer(buffers[index], 0, row.buffers[index].len()),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(row.entry, Observed::bytes(read, row.layout())));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every kernel of the family is one row of one case, and each buffer read back is whole rows
    /// of the elements its layout names.
    #[test]
    fn each_row_reads_back_whole_rows_of_one_buffer() {
        let mut entries = BTreeSet::new();
        for case in all() {
            for row in (case.rows)() {
                assert!(entries.insert(row.entry), "{}: twice", row.entry);
                let ReadBack {
                    buffer,
                    element,
                    a_thread,
                } = row.reads;
                assert_eq!(
                    row.buffers[buffer].len() as u32,
                    row.threads * a_thread * element.size(),
                    "{}",
                    row.entry
                );
            }
        }
    }
}
