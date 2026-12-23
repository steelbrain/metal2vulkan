//! What each setter of `MTLFunctionConstantValues` gives a function constant.
//!
//! The owned fixture `function_constant_setters` holds three constants each of `float3`, `half3`,
//! `bool` and `ushort2`, and one `uint`, and writes each as its bits, or `0xa5a5a5a5` where no value
//! reached it. Its kernel is made with the case's values (`newFunctionWithName:constantValues:error:`)
//! and dispatched once:
//!
//! - `function-constant-setters-ranges`: every run of three through
//!   `setConstantValues:type:withRange:`, whose header does not say how far apart an array's values
//!   lie. A `float3`'s take 16 bytes in a C array and 12 in a packed one, so the array here holds 48
//!   bytes, each word its own.
//! - `function-constant-setters-names`: the first of each run through
//!   `setConstantValue:type:withName:`, the others left without a value.
//! - `function-constant-setters-index-then-name` and `-name-then-index`: the `uint` and the first
//!   `float3` given by index and by name, with unequal values, in either order.
//!
//! Nothing here can fault a GPU: one thread, nine words of 16 bytes, no loop.

use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Digest, Element, Node, Observed, Sites, Value};
use metal2vulkan::metal::DataType;

/// The fixture, whose kernel has its name.
const FIXTURE: &str = "function_constant_setters";

/// The bytes the kernel writes: a `uint4` for each `float3` and `half3`, one for the three `bool`s,
/// one for the three `ushort2`s, and one for the `uint`.
const BYTES: usize = 9 * 16;

/// Each output byte before the dispatch.
const BLANK: u8 = 0xEE;

/// The four runs of three: their type, the bytes of one value in an array, the first index and the
/// first name.
const RUNS: [(DataType, usize, u32, &str); 4] = [
    (DataType::Float3, 16, 1, "fcs_f1"),
    (DataType::Half3, 8, 4, "fcs_h1"),
    (DataType::Bool, 1, 7, "fcs_b1"),
    (DataType::UShort2, 4, 10, "fcs_s1"),
];

/// The bytes `length` values' array starts with: every 16-bit word its own, and a `bool`'s array 1,
/// 0 and 1. Every word is a normal `half` and every pair of them a normal `float`.
fn array(run: usize, length: usize) -> Vec<u8> {
    match RUNS[run].0 {
        DataType::Bool => [1, 0, 1][..length].to_vec(),
        _ => (0..length as u16 / 2)
            .flat_map(|word| (0x3c01 + 0x40 * word + run as u16).to_le_bytes())
            .collect(),
    }
}

/// Every run through the range setter.
fn ranges() -> Vec<ConstantValue> {
    (RUNS.iter().enumerate())
        .map(|(run, &(data_type, stride, first, _))| ConstantValue {
            at: ConstantAt::Range { first, count: 3 },
            data_type,
            bytes: array(run, 3 * stride),
        })
        .collect()
}

/// The first of each run through the name setter.
fn names() -> Vec<ConstantValue> {
    (RUNS.iter().enumerate())
        .map(|(run, &(data_type, stride, _, name))| ConstantValue {
            at: ConstantAt::Name(name.to_owned()),
            data_type,
            bytes: array(run, stride),
        })
        .collect()
}

/// The `uint` and the first `float3` by index.
fn by_index() -> Vec<ConstantValue> {
    vec![
        ConstantValue {
            at: ConstantAt::Index(13),
            data_type: DataType::UInt,
            bytes: 0x1111_1111u32.to_le_bytes().to_vec(),
        },
        ConstantValue {
            at: ConstantAt::Index(1),
            data_type: DataType::Float3,
            bytes: [1.0f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat(),
        },
    ]
}

/// The same two by name, of other values.
fn by_name() -> Vec<ConstantValue> {
    vec![
        ConstantValue {
            at: ConstantAt::Name("fcs_both".to_owned()),
            data_type: DataType::UInt,
            bytes: 0x2222_2222u32.to_le_bytes().to_vec(),
        },
        ConstantValue {
            at: ConstantAt::Name("fcs_f1".to_owned()),
            data_type: DataType::Float3,
            bytes: [5.0f32, 6.0, 7.0, 8.0].map(f32::to_le_bytes).concat(),
        },
    ]
}

/// A case of this family.
pub struct FunctionConstantSetters {
    name: &'static str,
    values: fn() -> Vec<ConstantValue>,
}

/// The family.
pub fn all() -> Vec<FunctionConstantSetters> {
    vec![
        FunctionConstantSetters {
            name: "function-constant-setters-ranges",
            values: ranges,
        },
        FunctionConstantSetters {
            name: "function-constant-setters-names",
            values: names,
        },
        FunctionConstantSetters {
            name: "function-constant-setters-index-then-name",
            values: || [by_index(), by_name()].concat(),
        },
        FunctionConstantSetters {
            name: "function-constant-setters-name-then-index",
            values: || [by_name(), by_index()].concat(),
        },
    ]
}

impl Case for FunctionConstantSetters {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{FIXTURE}{extension}"),
                entry: FIXTURE.to_owned(),
                source_sha256: crate::sha256_hex(Fixture::new(FIXTURE).text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let mut inputs = vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("buffer:out", &[BLANK; BYTES]),
        ];
        for (at, value) in (self.values)().iter().enumerate() {
            inputs.push(Input::bytes(format!("constant:{at}"), &value.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline_with_constants(library, FIXTURE, &(self.values)()),
        )?;
        let out = made(sites, "buffer/out", side.buffer(&[BLANK; BYTES]))?;
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch_threads(
                pipeline,
                &Bindings::buffers(&[out]),
                &[],
                [1, 1, 1],
                [1, 1, 1],
            ),
        )?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let bytes = call(sites, "read-back", side.read_buffer(out, 0, BYTES), |_| {
            Value::Absent
        })?;
        let layout = ByteLayout::buffer(0, BYTES as u64, Element::U32);
        sites.push(Node::leaf("words", Observed::bytes(bytes, layout)));
        Ok(())
    }
}
