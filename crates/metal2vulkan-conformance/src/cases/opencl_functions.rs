//! What a function of OpenCL C that MSL has not answers: a kernel applies it to one element of each
//! operand's buffer a thread, and stores its result.
//!
//! The kernels are `metal2vulkan_devtools::opencl_functions`' own, in the shape Apple's OpenCL
//! compiler writes. A shuffle's and a work-group copy's answer is its operands' own elements, so
//! every byte is compared. A shuffle's masks hold elements past the vectors read, of which OpenCL C
//! reads only the low bits. A maths function's answer is within OpenCL C's bound on each side, so
//! the two are compared within twice that, but for two functions whose answer on Metal was measured
//! past it. A remainder, its quotient's bits and an exponent are exact.
//!
//! # Why this family is safe
//!
//! Each side dispatches only where its reflection's buffers name as many arguments as the kernel
//! has, each bound to a buffer that holds an element for each thread.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{Abort, Case, Failure, Input, MetalSource, ShaderSource, Side};
use crate::opencl_arguments::{OpenClArgument, OpenClDispatch, OpenClRange};
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Observed, Sites, Value};
use metal2vulkan_devtools::opencl_functions::{group_copies, Function, Kind, COPIED};
use metal2vulkan_devtools::{opencl_maths, try_llvm_assemble_text, AssembleError};

use std::borrow::Cow;

const LIBRARY: &str = "library";

/// The site of what the result's buffer holds after the dispatch.
const RESULT: &str = "result";

/// The site of what the function stored through its private pointer.
const STORED: &str = "stored";

/// The slug of `docs/ACCEPTED-DIFFERENCES.md`'s entry the maths functions' answers name.
const OPENCL_BOUND: &str =
    "opencl-c-s-maths-functions-answer-within-opencl-c-s-bound-not-metal-s-bits";

const ENTRY: &str = "__entry_function";

/// The dispatch's threads, each of which reads one element of every operand.
const THREADS: u32 = 64;

/// What a case's kernel does.
#[derive(Clone, Debug)]
enum Kernel {
    /// A function that moves its operands' elements.
    Moves(Function),
    /// The maths function of this OpenCL C name.
    Maths(&'static str),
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

/// The maths functions' cases, each with its function's OpenCL C name.
const MATHS: [(&str, &str); 18] = [
    ("opencl-maths-acospi", "acospi"),
    ("opencl-maths-asinpi", "asinpi"),
    ("opencl-maths-atan2pi", "atan2pi"),
    ("opencl-maths-atanpi", "atanpi"),
    ("opencl-maths-cbrt", "cbrt"),
    ("opencl-maths-erf", "erf"),
    ("opencl-maths-erfc", "erfc"),
    ("opencl-maths-expm1", "expm1"),
    ("opencl-maths-hypot", "hypot"),
    ("opencl-maths-lgamma", "lgamma"),
    ("opencl-maths-lgamma-r", "lgamma_r"),
    ("opencl-maths-log1p", "log1p"),
    ("opencl-maths-logb", "logb"),
    ("opencl-maths-pown", "pown"),
    ("opencl-maths-remainder", "remainder"),
    ("opencl-maths-remquo", "remquo"),
    ("opencl-maths-rootn", "rootn"),
    ("opencl-maths-tgamma", "tgamma"),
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
    all.extend(MATHS.map(|(name, stem)| OpenClFunctionCase {
        name,
        kernel: Kernel::Maths(stem),
    }));
    all
}

/// The values at the edges of the maths functions' ranges, each tried with each as the second
/// operand of a function of two. None is denormal, which a device may flush.
const EDGES: [f32; 10] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.5,
    1e30,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

/// The integers tried with each of [`EDGES`].
const EXPONENTS: [i32; 8] = [0, 1, -1, 2, -3, 3, i32::MAX, i32::MIN];

/// Whether Metal answers `stem` at the edge `x` as OpenCL C defines it: an M3 Max (macOS 27.0.1)
/// answers `lgamma(-inf)` as `-inf`, `tgamma(-0)` as `inf` and `remquo(-0, 1)` as 0.
fn defined(stem: &str, x: f32) -> bool {
    match stem {
        "lgamma" | "lgamma_r" => x != f32::NEG_INFINITY,
        "remquo" | "tgamma" => x.to_bits() != (-0.0f32).to_bits(),
        _ => true,
    }
}

/// The operands of `stem`, four a thread: its edges, then a fixed sequence of the values its bound
/// holds for.
fn given(stem: &str) -> Vec<opencl_maths::Operands> {
    let mut of: Vec<opencl_maths::Operands> = match stem {
        "atan2pi" | "hypot" | "remainder" | "remquo" => (EDGES.iter())
            .flat_map(|&x| EDGES.map(|y| (x, y, 0)))
            .collect(),
        "pown" | "rootn" => (EDGES.iter())
            .flat_map(|&x| EXPONENTS.map(|n| (x, 0.0, n)))
            .collect(),
        _ => EDGES.map(|x| (x, 0.0, 0)).to_vec(),
    };
    of.retain(|&(x, ..)| defined(stem, x));
    let mut next = opencl_maths::words();
    while of.len() < THREADS as usize * 4 {
        let (x, y, n) = opencl_maths::operands(stem, &mut next);
        let held = match stem {
            "remainder" | "remquo" => opencl_maths::remquo(x, y).is_some(),
            "lgamma_r" => opencl_maths::bounded("lgamma", x, y, n).is_some(),
            // Below -34, a finite value's answer on an M3 Max can be 0.
            "tgamma" if x < -34.0 => false,
            _ => opencl_maths::bounded(stem, x, y, n).is_some(),
        };
        if held {
            of.push((x, y, n));
        }
    }
    of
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
            Kernel::Maths(stem) => Function::maths(stem).module(typed),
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
            Kernel::Maths(stem) => {
                let (function, of) = (Function::maths(stem), given(stem));
                opencl_maths::held(&function, &of)
            }
        }
    }

    /// The buffers compared after the dispatch, each with its site and what its bytes are.
    fn results(&self) -> Vec<(usize, &'static str, Element)> {
        match &self.kernel {
            Kernel::Moves(function) => vec![(function.operands.len(), RESULT, Element::U32)],
            Kernel::Copies(_) => vec![(1, "out", Element::U32), (2, "seen", Element::U32)],
            Kernel::Maths(stem) => {
                let function = Function::maths(stem);
                let at = function.operands.len();
                let stored = function.stored.map(|_| (at + 1, STORED, Element::U32));
                let mut all = vec![(at, RESULT, Element::F32)];
                all.extend(stored);
                all
            }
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

    fn allowances(&self) -> Vec<Allowance> {
        let Kernel::Maths(stem) = self.kernel else {
            return Vec::new();
        };
        let of = match stem {
            "lgamma_r" => "lgamma",
            stem => stem,
        };
        let bound = opencl_maths::BOUNDS.iter().find(|(name, _)| *name == of);
        let bound = bound.map_or(0, |(_, bound)| *bound as u32);
        // Metal's answer is within the function's bound of the value too, but for two functions, at
        // these operands: an M3 Max's `erfc` is up to 61 units from it, and its `tgamma` 192.
        let ulps = bound
            + match stem {
                "erfc" => 61,
                "tgamma" => 192,
                _ => bound,
            };
        match ulps {
            0 => Vec::new(),
            ulps => vec![Allowance::new(
                format!("case/{RESULT}"),
                Loosening::Ulps(ulps),
                Justification::accepted(OPENCL_BOUND),
            )],
        }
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
            range: OpenClRange::line(THREADS),
            formats: &[],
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
