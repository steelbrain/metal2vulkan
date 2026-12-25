//! What a pipeline of OpenCL mode reflects of an argument whose type OpenCL C has and MSL has not: a
//! vector of 8 or 16 and a `double`.
//!
//! The kernels are `metal2vulkan_devtools::opencl_arguments`', each argument's node renamed to the
//! type; a reflection reads the nodes alone. Each has at most 25 arguments, so Metal's pipeline
//! packs none ([`crate::cases::opencl_arguments`]).
//!
//! # Why this family is safe
//!
//! It makes pipelines and dispatches nothing.

use crate::case::{Abort, Case, Failure, Input, MetalSource, ShaderSource, Side};
use crate::function_bindings::bindings_node;
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};
use metal2vulkan_devtools::opencl_arguments::{arguments, module, retyped, typed_module, Typed};
use metal2vulkan_devtools::{try_llvm_assemble_text, AssembleError};

const LIBRARY: &str = "library";

/// The site of the bindings the reflection answers.
const BINDINGS: &str = "bindings";

const ENTRY: &str = "__entry_many";

/// A vector's or a scalar's own size, which is its alignment too.
const fn own(bytes: u32) -> Option<(u32, u32)> {
    Some((bytes, bytes))
}

/// The vectors of 8 and 16 of each scalar.
const WIDE: [Typed<'_>; 20] = [
    ("char8", own(8)),
    ("char16", own(16)),
    ("uchar8", own(8)),
    ("uchar16", own(16)),
    ("short8", own(16)),
    ("short16", own(32)),
    ("ushort8", own(16)),
    ("ushort16", own(32)),
    ("int8", own(32)),
    ("int16", own(64)),
    ("uint8", own(32)),
    ("uint16", own(64)),
    ("long8", own(64)),
    ("long16", own(128)),
    ("ulong8", own(64)),
    ("ulong16", own(128)),
    ("float8", own(32)),
    ("float16", own(64)),
    ("half8", own(16)),
    ("half16", own(32)),
];

/// `double` and its vectors.
const DOUBLES: [Typed<'_>; 6] = [
    ("double", own(8)),
    ("double2", own(16)),
    ("double3", own(32)),
    ("double4", own(32)),
    ("double8", own(64)),
    ("double16", own(128)),
];

/// A kernel of `pointers` pointers, then values, of the types `types` names in turn.
pub struct OpenClTypesCase {
    name: &'static str,
    pointers: usize,
    types: Vec<Typed<'static>>,
}

/// Every case of the family.
pub fn all() -> Vec<OpenClTypesCase> {
    let both = |types: &[Typed<'static>]| [types, types].concat();
    vec![
        OpenClTypesCase {
            name: "opencl-types-wide-pointers",
            pointers: WIDE.len(),
            types: WIDE.to_vec(),
        },
        OpenClTypesCase {
            name: "opencl-types-wide-values",
            pointers: 1,
            types: WIDE.to_vec(),
        },
        OpenClTypesCase {
            name: "opencl-types-doubles",
            pointers: DOUBLES.len(),
            types: both(&DOUBLES),
        },
    ]
}

impl OpenClTypesCase {
    /// The kernel's two texts, the one the runtime's side reads and Metal's.
    fn texts(&self) -> [String; 2] {
        let all = arguments(self.pointers, self.types.len() - self.pointers);
        [module(&all), typed_module(&all)].map(|text| retyped(&text, &self.types))
    }
}

impl Case for OpenClTypesCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let [text, typed] = self.texts();
        let named = |extension: &str, text: String| ShaderRef {
            fixture: format!("{}{extension}", self.name),
            entry: ENTRY.to_owned(),
            source_sha256: crate::sha256_hex(text.as_bytes()),
        };
        Ok(vec![
            named(crate::fixture::RUNTIME_TEXT, text),
            named(crate::fixture::METAL_TEXT, typed),
        ])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let [text, typed] = self.texts();
        Ok(vec![
            Input::bytes("air", text.as_bytes()),
            Input::bytes("air-typed", typed.as_bytes()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let [text, air_text] = self.texts();
        let bitcode = try_llvm_assemble_text(&text).map_err(|error| {
            let (AssembleError::Missing(why) | AssembleError::Rejected(why)) = error;
            Abort {
                at: LIBRARY.to_owned(),
                failure: Failure::named("FixtureNotRead", why),
            }
        })?;
        let source = ShaderSource {
            bitcode: &bitcode,
            air_text: &air_text,
            entry: ENTRY,
        };
        let library = crate::case::made(sites, LIBRARY, side.open_cl_library(&source))?;
        match side.open_cl_bindings(library, ENTRY) {
            Ok(bindings) => {
                sites.push(bindings_node(BINDINGS, &bindings));
                Ok(())
            }
            Err(failure) => {
                sites.push(Node::leaf(BINDINGS, Observed::value(failure.recorded())));
                Err(Abort {
                    at: BINDINGS.to_owned(),
                    failure,
                })
            }
        }
    }
}
