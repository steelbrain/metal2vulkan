//! What a function of OpenCL C that MSL has not answers: a kernel applies it to one element of each
//! operand's buffer a thread, and stores its result.
//!
//! The kernels are `metal2vulkan_devtools::opencl_functions`' own, in the shape Apple's OpenCL
//! compiler writes. A shuffle's and a work-group copy's answer is its operands' own elements, so
//! every byte is compared. A shuffle's masks hold elements past the vectors read, of which OpenCL C
//! reads only the low bits.
//!
//! # Why this family is safe
//!
//! Each side dispatches only where its reflection's buffers name as many arguments as the kernel
//! has, each bound to a buffer that holds an element for each thread.

use crate::case::{Abort, Case, Failure, Input, MetalSource, ShaderSource, Side};
use crate::opencl_arguments::{OpenClArgument, OpenClDispatch};
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Observed, Sites, Value};
use metal2vulkan_devtools::opencl_functions::{group_copies, Function, Kind, COPIED};
use metal2vulkan_devtools::{try_llvm_assemble_text, AssembleError};

use std::borrow::Cow;

const LIBRARY: &str = "library";

/// The site of what the result's buffer holds after the dispatch.
const RESULT: &str = "result";

const ENTRY: &str = "__entry_function";

/// The dispatch's threads, each of which reads one element of every operand.
const THREADS: u32 = 64;

/// What a case's kernel does.
#[derive(Clone, Debug)]
enum Kernel {
    /// A function that moves its operands' elements.
    Moves(Function),
    /// Work-group copies of elements of this type.
    Copies(Kind),
}

/// A kernel of one threadgroup.
#[derive(Clone, Debug)]
pub struct OpenClFunctionCase {
    name: &'static str,
    kernel: Kernel,
}

/// The shuffles: a case's name, the function, its operands and its result.
const SHUFFLES: [(&str, &str, &[Kind], Kind); 4] = [
    (
        "opencl-shuffle-8-of-2-int",
        "air.shuffle.v8i32.v2i32.v8i32",
        &[Kind::int(2), Kind::int(8)],
        Kind::int(8),
    ),
    (
        "opencl-shuffle-2-of-16-uchar",
        "air.shuffle.v2i8.v16i8.v2i8",
        &[Kind::uchar(16), Kind::uchar(2)],
        Kind::uchar(2),
    ),
    (
        "opencl-shuffle2-4-of-4-int",
        "air.shuffle2.v4i32.v4i32.v4i32",
        &[Kind::int(4), Kind::int(4), Kind::int(4)],
        Kind::int(4),
    ),
    (
        "opencl-shuffle2-16-of-8-ushort",
        "air.shuffle2.v16i16.v8i16.v16i16",
        &[Kind::ushort(8), Kind::ushort(8), Kind::ushort(16)],
        Kind::ushort(16),
    ),
];

/// Every case of the family.
pub fn all() -> Vec<OpenClFunctionCase> {
    let copies = |name, of| OpenClFunctionCase {
        name,
        kernel: Kernel::Copies(of),
    };
    let mut all = vec![
        copies("opencl-work-group-copies-int", Kind::int(1)),
        copies("opencl-work-group-copies-int4", Kind::int(4)),
    ];
    all.extend(
        SHUFFLES.map(|(name, air, operands, result)| OpenClFunctionCase {
            name,
            kernel: Kernel::Moves(Function {
                air: Cow::Borrowed(air),
                operands,
                result,
                stored: None,
            }),
        }),
    );
    all
}

/// `len` bytes for argument `k`: a fixed sequence, another for each argument.
fn bytes(k: usize, len: u32) -> Vec<u8> {
    let mut state = 0x9e37_79b9_u32.wrapping_mul(k as u32 + 1);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 11) as u8
        })
        .collect()
}

impl OpenClFunctionCase {
    /// The kernel's text, the one the runtime's side reads or, `typed`, Metal's.
    fn module(&self, typed: bool) -> String {
        match &self.kernel {
            Kernel::Moves(function) => function.module(typed),
            Kernel::Copies(of) => group_copies(*of, typed),
        }
    }

    /// The bytes each buffer holds before the dispatch.
    fn held(&self) -> Vec<Vec<u8>> {
        match &self.kernel {
            Kernel::Moves(function) => (function.buffers().iter().enumerate())
                .map(|(k, kind)| bytes(k, kind.bytes() * THREADS))
                .collect(),
            Kernel::Copies(of) => (0..3).map(|k| bytes(k, of.bytes() * COPIED)).collect(),
        }
    }

    /// The buffers compared after the dispatch, each with its site and what its bytes are.
    fn results(&self) -> Vec<(usize, &'static str, Element)> {
        match &self.kernel {
            Kernel::Moves(function) => vec![(function.operands.len(), RESULT, Element::U32)],
            Kernel::Copies(_) => vec![(1, "out", Element::U32), (2, "seen", Element::U32)],
        }
    }
}

impl Case for OpenClFunctionCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let named = |extension: &str, typed: bool| ShaderRef {
            fixture: format!("{}{extension}", self.name),
            entry: ENTRY.to_owned(),
            source_sha256: crate::sha256_hex(self.module(typed).as_bytes()),
        };
        Ok(vec![
            named(crate::fixture::RUNTIME_TEXT, false),
            named(crate::fixture::METAL_TEXT, true),
        ])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![
            Input::bytes("air", self.module(false).as_bytes()),
            Input::bytes("air-typed", self.module(true).as_bytes()),
            Input::bytes("arguments", &self.held().concat()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let bitcode = try_llvm_assemble_text(&self.module(false)).map_err(|error| {
            let (AssembleError::Missing(why) | AssembleError::Rejected(why)) = error;
            Abort {
                at: LIBRARY.to_owned(),
                failure: Failure::named("FixtureNotRead", why),
            }
        })?;
        let source = ShaderSource {
            bitcode: &bitcode,
            air_text: &self.module(true),
            entry: ENTRY,
        };
        let library = crate::case::made(sites, LIBRARY, side.open_cl_library(&source))?;
        let given: Vec<OpenClArgument> = (self.held().into_iter())
            .map(OpenClArgument::Pointer)
            .collect();
        let dispatch = OpenClDispatch {
            entry: ENTRY,
            arguments: &given,
            threads: THREADS,
        };
        let after = crate::case::call(
            sites,
            "dispatch",
            side.open_cl_dispatch(library, &dispatch),
            |held| Value::Uint(held.len() as u64),
        )?;
        for (k, site, element) in self.results() {
            let held = after.get(k).cloned().unwrap_or_default();
            let layout = ByteLayout::buffer(0, held.len() as u64, element);
            sites.leaf(site, Observed::bytes(held, layout));
        }
        Ok(())
    }
}
