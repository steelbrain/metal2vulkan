//! OpenCL kernels of many arguments: what each argument held for the kernel, and what the kernel
//! wrote through each pointer.
//!
//! Apple's OpenCL compiler gives a kernel's buffer-indexed arguments (pointers, and arguments
//! passed by value) the indices 0 up, however many there are, and a pipeline of OpenCL mode moves
//! them past three buffers of its own, so the 29th argument lies past Metal's 31 buffer indices.
//! The kernels are `metal2vulkan_devtools::opencl_arguments`' own, in the shape that compiler
//! writes: each pointer's buffer takes twice the word it holds and its place, and the first
//! pointer's a weighted sum of every argument, so an argument read from another's place, or as
//! nothing, moves a word.
//!
//! The probe `opencl_arguments.m` measured which form Metal's pipeline takes; the cases lie on both
//! sides of its change at 26 arguments, and on both sides of Metal's 31 indices.
//!
//! One more kernel of few arguments is declared with OpenCL C's `work_group_size_hint` and
//! `vec_type_hint`, which change nothing it computes.
//!
//! # Why this family is safe
//!
//! Each side dispatches only where its reflection's buffers name as many arguments as the kernel
//! has, each bound to a buffer of its own, and the kernel reads and writes inside them.

use crate::case::{call, Abort, Case, Failure, Input, MetalSource, ShaderSource, Side};
use crate::opencl_arguments::{words, OpenClArgument, OpenClDispatch, OpenClRange};
use crate::recording::ShaderRef;
use crate::transcript::{Sites, Value};
use metal2vulkan_devtools::opencl_arguments::{
    arguments, before, hinted, module, typed_module, Argument, THREADS,
};
use metal2vulkan_devtools::{try_llvm_assemble_text, AssembleError};

/// The site the library's make sits at.
const LIBRARY: &str = "library";

/// The site of the words each pointer's buffer holds after the dispatch.
const HELD: &str = "held";

/// The kernel's entry function.
const ENTRY: &str = "__entry_many";

/// A kernel of `pointers` pointers, then `values` values, `hinted` with OpenCL C's
/// `work_group_size_hint` and `vec_type_hint`.
pub struct OpenClArgumentsCase {
    name: &'static str,
    pointers: usize,
    values: usize,
    hinted: bool,
}

/// Every case of the family.
pub fn all() -> Vec<OpenClArgumentsCase> {
    [
        ("opencl-arguments-25-pointers", 25, 0, false),
        ("opencl-arguments-28-pointers", 28, 0, false),
        ("opencl-arguments-29-pointers", 29, 0, false),
        ("opencl-arguments-31-pointers", 31, 0, false),
        ("opencl-arguments-36-pointers", 36, 0, false),
        ("opencl-arguments-2-pointers-34-values", 2, 34, false),
        ("opencl-arguments-80-pointers-20-values", 80, 20, false),
        ("opencl-arguments-hinted", 3, 2, true),
    ]
    .map(|(name, pointers, values, hinted)| OpenClArgumentsCase {
        name,
        pointers,
        values,
        hinted,
    })
    .into()
}

impl OpenClArgumentsCase {
    fn arguments(&self) -> Vec<Argument> {
        arguments(self.pointers, self.values)
    }

    /// The kernel's two texts, the one the runtime's side reads and Metal's.
    fn texts(&self) -> [String; 2] {
        let all = self.arguments();
        let texts = [module(&all), typed_module(&all)];
        match self.hinted {
            true => texts.map(|text| hinted(&text)),
            false => texts,
        }
    }

    /// The bytes argument `k` of `all` holds before the dispatch.
    fn bytes(all: &[Argument], k: usize) -> Vec<u8> {
        (before(all, k).iter())
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }
}

impl Case for OpenClArgumentsCase {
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
        let all = self.arguments();
        let [text, typed] = self.texts();
        let held: Vec<u8> = (0..all.len()).flat_map(|k| Self::bytes(&all, k)).collect();
        Ok(vec![
            Input::bytes("air", text.as_bytes()),
            Input::bytes("air-typed", typed.as_bytes()),
            Input::bytes("arguments", &held),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let all = self.arguments();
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
        let given: Vec<OpenClArgument> = (0..all.len())
            .map(|k| match all[k] {
                Argument::Pointer => OpenClArgument::Pointer(Self::bytes(&all, k)),
                Argument::Value => OpenClArgument::Value(Self::bytes(&all, k)),
            })
            .collect();
        let dispatch = OpenClDispatch {
            entry: ENTRY,
            arguments: &given,
            range: OpenClRange::line(THREADS),
            formats: &[],
        };
        let of = |bytes: &Vec<u8>| {
            let words = words(bytes).into_iter().map(u64::from);
            Value::List(words.map(Value::Uint).collect())
        };
        call(
            sites,
            HELD,
            side.open_cl_dispatch(library, &dispatch),
            |held| Value::List(held.iter().map(of).collect()),
        )?;
        Ok(())
    }
}
