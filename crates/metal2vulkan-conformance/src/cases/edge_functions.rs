//! Maths functions the Metal library writes inline, the unpacks of a word, and a 64-bit atomic
//! minimum and maximum, at the inputs where a plausible answer and Metal's part company.
//!
//! Five cases over the owned fixture `edge_functions`, one an entry point: `fdim`, `modf`,
//! `copysign`, `faceforward`, the roundings and the classifications of a `float` and of a `half`;
//! `refract` past the critical angle and `reflect`; the normalized unpacks; and `atomic_min_explicit`
//! and `atomic_max_explicit` over an `atomic_ulong`, whose words differ in the high half alone, in
//! the low half alone and in both.
//!
//! Nothing here can fault a GPU: one dispatch a case, a thread an input, no loop.

use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value};

/// The words a thread of the case writes, and what each is; no column where the output is one
/// table that every thread folds into.
type Columns = &'static [&'static str];

/// What the kernels over a `float` and a `half` write.
const NUMBERS: Columns = &[
    "class",
    "ordered",
    "fdim",
    "copysign",
    "modf-rest",
    "modf-whole",
    "trunc",
    "rint",
    "round",
    "floor",
    "ceil",
    "sign",
    "faceforward-x",
    "faceforward-y",
    "fdim-swapped",
    "copysign-swapped",
];

/// What the refraction kernel writes; its last eight words are zero.
const REFRACTIONS: Columns = &[
    "refract-x",
    "refract-y",
    "refract-z",
    "reflect-x",
    "reflect-y",
    "half-refract-x",
    "half-refract-y",
    "half-refract-z",
    "zero-8",
    "zero-9",
    "zero-10",
    "zero-11",
    "zero-12",
    "zero-13",
    "zero-14",
    "zero-15",
];

/// What the unpack kernel writes.
const UNPACKS: Columns = &[
    "snorm16-x",
    "snorm16-y",
    "unorm16-x",
    "unorm16-y",
    "snorm8-x",
    "snorm8-y",
    "snorm8-z",
    "snorm8-w",
    "unorm8-x",
    "unorm8-y",
    "unorm8-z",
    "unorm8-w",
    "unorm565-r",
    "unorm565-g",
    "unorm565-b",
    "zero-15",
];

/// The `float`s of a sweep: zeros, normals, ties, the largest whole and fractional values, the
/// extremes, infinities and NaNs. Denormals are classified alone ([`pairs`]): a function of one is the
/// device's own.
const FLOATS: &[u32] = &[
    0x0000_0000,
    0x8000_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x3f00_0000,
    0xbf00_0000,
    0x3fc0_0000,
    0xbfc0_0000,
    0x4020_0000,
    0xc020_0000,
    0xbe80_0000,
    0x3eff_ffff,
    0x4aff_ffff,
    0xcb00_0001,
    0x0080_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0001,
    0xffc1_2345,
];

/// The `half`s of a sweep, chosen as the `float`s are.
const HALVES: &[u32] = &[
    0x0000, 0x8000, 0x3c00, 0xbc00, 0x3800, 0xb800, 0x3e00, 0xbe00, 0x4100, 0xc100, 0xb400, 0x37ff,
    0x63ff, 0xe401, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e01, 0xfe55,
];

/// Every ordered pair of `values`, one a thread, whose third word is one of `values` and
/// `denormals` in turn: the word that is classified.
fn pairs(values: &[u32], denormals: [u32; 4]) -> Vec<[u32; 4]> {
    let classified = values.iter().chain(&denormals).copied().cycle();
    (values.iter())
        .flat_map(|&x| values.iter().map(move |&y| [x, y]))
        .zip(classified)
        .map(|([x, y], z)| [x, y, z, 0])
        .collect()
}

/// Incident directions and ratios of media: past the critical angle, on it, and straight down.
fn refractions() -> Vec<[u32; 4]> {
    [
        [0.6, -0.8, 2.0],
        [0.8, -0.6, 2.0],
        [-0.6, -0.8, 4.0],
        [1.0, 0.0, 1.5],
        [0.0, -1.0, 1.0],
        [0.0, -1.0, 0.5],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ]
    .iter()
    .map(|[x, y, ratio]: &[f32; 3]| [x.to_bits(), y.to_bits(), ratio.to_bits(), 0])
    .collect()
}

/// Words whose fields hold each channel's ends, middle and neighbours.
fn words() -> Vec<[u32; 4]> {
    let mut words = vec![
        0,
        u32::MAX,
        0x8000_8000,
        0x8001_8001,
        0x7fff_7fff,
        0x7fff_8000,
        0x8080_8080,
        0x8181_8181,
        0x7f7f_7f7f,
        0x0001_ffff,
        0x017f_80ff,
    ];
    words.extend((0..64).map(|step| step | step << 5 | (step & 31) << 11 | step << 24));
    words.into_iter().map(|word| [word, 0, 0, 0]).collect()
}

/// 64-bit words, low half first. Each of the four threads' groups folds its own.
fn wide_words() -> Vec<[u32; 4]> {
    [
        [0, 1],
        [u32::MAX, 0],
        [0, 0x8000_0000],
        [5, 7],
        [u32::MAX, 0],
        [0, 1],
        [u32::MAX, 0x7fff_ffff],
        [9, 7],
        [1, 1],
        [2, 0],
        [1, 0x8000_0000],
        [5, 6],
    ]
    .iter()
    .map(|&[low, high]| [low, high, 0, 0])
    .collect()
}

/// The table of 64-bit extremes before the dispatch: four pairs, a minimum's largest word and a
/// maximum's least.
fn wide_table() -> Vec<u8> {
    let pair = [[0xffu8; 8], [0; 8]].concat();
    pair.repeat(4)
}

/// A case: one entry point over one sweep.
pub struct EdgeFunctions {
    name: &'static str,
    entry: &'static str,
    /// The words the threads read, four each.
    inputs: Vec<[u32; 4]>,
    /// The columns of a thread's sixteen words; empty for the table of 64-bit extremes.
    columns: Columns,
}

/// The five cases of the family.
pub fn all() -> Vec<EdgeFunctions> {
    let case = |name, entry, inputs, columns| EdgeFunctions {
        name,
        entry,
        inputs,
        columns,
    };
    vec![
        case(
            "edge-functions-float",
            "edge_floats",
            pairs(FLOATS, [1, 0x8000_0001, 0x007f_ffff, 0x0040_0000]),
            NUMBERS,
        ),
        case(
            "edge-functions-half",
            "edge_halves",
            pairs(HALVES, [1, 0x8001, 0x03ff, 0x0200]),
            NUMBERS,
        ),
        case(
            "edge-functions-refract",
            "edge_refractions",
            refractions(),
            REFRACTIONS,
        ),
        case("edge-functions-unpack", "edge_unpacks", words(), UNPACKS),
        case(
            "edge-functions-wide-atomics",
            "edge_wide_extremes",
            wide_words(),
            &[],
        ),
    ]
}

impl EdgeFunctions {
    /// The fixture under the case's entry point.
    fn fixture(&self) -> Fixture {
        Fixture {
            name: "edge_functions",
            entry: self.entry,
        }
    }

    /// The input buffer's bytes.
    fn input_bytes(&self) -> Vec<u8> {
        (self.inputs.iter().flatten())
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }

    /// The output buffer's bytes before the dispatch.
    fn blank(&self) -> Vec<u8> {
        if self.columns.is_empty() {
            return wide_table();
        }
        vec![0; self.inputs.len() * self.columns.len() * 4]
    }

    /// The `output` node of `bytes`: a child a column, or the table whole.
    fn output_node(&self, bytes: Vec<u8>) -> Node {
        let length = bytes.len() as u64;
        if self.columns.is_empty() {
            let layout = ByteLayout::buffer(0, length, Element::U32);
            return Node::leaf("output", Observed::bytes(bytes, layout));
        }
        let pitch = self.columns.len() as u32 * 4;
        let rows = self.inputs.len() as u32;
        let column = |(at, name): (usize, &&'static str)| {
            let layout = ByteLayout {
                region: Region::Buffer {
                    offset: at as u64 * 4,
                    length,
                },
                element: Element::U32,
                row_offset: at as u32 * 4,
                row_elements: 1,
                row_pitch: pitch,
                rows,
                image_pitch: pitch * rows,
                images: 1,
                // The columns are read apart, and together they cover every word.
                gaps: Gaps::Ignored,
            };
            Node::leaf(*name, Observed::bytes(bytes.clone(), layout))
        };
        Node::branch(
            "output",
            self.columns.iter().enumerate().map(column).collect(),
        )
    }
}

impl Case for EdgeFunctions {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        [RUNTIME_TEXT, METAL_TEXT]
            .into_iter()
            .map(|extension| {
                Ok(ShaderRef {
                    fixture: format!("{}{extension}", self.fixture().name),
                    entry: self.entry.to_owned(),
                    source_sha256: crate::sha256_hex(self.fixture().text(extension)?.as_bytes()),
                })
            })
            .collect()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(self.fixture().text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(self.fixture().text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("buffer:in", &self.input_bytes()),
            Input::bytes("buffer:out", &self.blank()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = self.fixture().loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, self.entry),
        )?;
        let input = made(sites, "buffer/in", side.buffer(&self.input_bytes()))?;
        let output = made(sites, "buffer/out", side.buffer(&self.blank()))?;
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch_threads(
                pipeline,
                &Bindings::buffers(&[input, output]),
                &[],
                [self.inputs.len() as u32, 1, 1],
                [32, 1, 1],
            ),
        )?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(output, 0, self.blank().len()),
            |_| Value::Absent,
        )?;
        sites.push(self.output_node(bytes));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// A thread writes sixteen words, and each has a name of its own.
    #[test]
    fn every_word_of_a_thread_has_a_name() {
        for case in all().iter().filter(|case| !case.columns.is_empty()) {
            let names: BTreeSet<&str> = case.columns.iter().copied().collect();
            assert_eq!((case.columns.len(), names.len()), (16, 16), "{}", case.name);
        }
    }
}
