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
//! Others read up to 901 buffers in one order and write one answer that every word they read moves
//! by a factor of its own, so a buffer read before its bytes are there shows.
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
    arguments, before, fold_module, fold_word, hinted, module, typed_fold_module, typed_module,
    Argument, FOLD_THREADS, THREADS,
};
use metal2vulkan_devtools::{try_llvm_assemble_text, AssembleError};

/// The site the library's make sits at.
const LIBRARY: &str = "library";

/// The site of the words each pointer's buffer holds after the dispatch.
const HELD: &str = "held";

/// The kernel's entry function.
const ENTRY: &str = "__entry_many";

/// What a case's kernel does with its arguments.
#[derive(Clone, Copy)]
enum Kernel {
    /// [`module`]'s, of so many pointers and then so many values.
    Many(usize, usize),
    /// The same, with OpenCL C's `work_group_size_hint` and `vec_type_hint`.
    Hinted(usize, usize),
    /// [`fold_module`]'s, of so many buffers read and one written.
    Fold(usize),
}

/// A kernel of many arguments, dispatched once.
pub struct OpenClArgumentsCase {
    name: &'static str,
    kernel: Kernel,
}

/// Every case of the family.
pub fn all() -> Vec<OpenClArgumentsCase> {
    use Kernel::{Fold, Hinted, Many};
    [
        ("opencl-arguments-25-pointers", Many(25, 0)),
        ("opencl-arguments-28-pointers", Many(28, 0)),
        ("opencl-arguments-29-pointers", Many(29, 0)),
        ("opencl-arguments-31-pointers", Many(31, 0)),
        ("opencl-arguments-36-pointers", Many(36, 0)),
        ("opencl-arguments-2-pointers-34-values", Many(2, 34)),
        ("opencl-arguments-80-pointers-20-values", Many(80, 20)),
        ("opencl-arguments-hinted", Hinted(3, 2)),
        ("opencl-arguments-200-buffers-read", Fold(200)),
        ("opencl-arguments-499-buffers-read", Fold(499)),
        ("opencl-arguments-901-buffers-read", Fold(901)),
    ]
    .map(|(name, kernel)| OpenClArgumentsCase { name, kernel })
    .into()
}

impl OpenClArgumentsCase {
    fn arguments(&self) -> Vec<Argument> {
        match self.kernel {
            Kernel::Many(pointers, values) | Kernel::Hinted(pointers, values) => {
                arguments(pointers, values)
            }
            Kernel::Fold(inputs) => arguments(inputs + 1, 0),
        }
    }

    fn threads(&self) -> u32 {
        match self.kernel {
            Kernel::Fold(_) => FOLD_THREADS,
            Kernel::Many(..) | Kernel::Hinted(..) => THREADS,
        }
    }

    /// The kernel's two texts, the one the runtime's side reads and Metal's.
    fn texts(&self) -> [String; 2] {
        let all = self.arguments();
        match self.kernel {
            Kernel::Many(..) => [module(&all), typed_module(&all)],
            Kernel::Hinted(..) => [module(&all), typed_module(&all)].map(|text| hinted(&text)),
            Kernel::Fold(inputs) => [fold_module(inputs, false), typed_fold_module(inputs, false)],
        }
    }

    /// The bytes argument `k` of `all` holds before the dispatch.
    fn bytes(&self, all: &[Argument], k: usize) -> Vec<u8> {
        let words = match self.kernel {
            Kernel::Fold(inputs) if k == inputs => vec![0; FOLD_THREADS as usize],
            Kernel::Fold(_) => (0..FOLD_THREADS).map(|i| fold_word(k, i)).collect(),
            Kernel::Many(..) | Kernel::Hinted(..) => before(all, k),
        };
        words.into_iter().flat_map(u32::to_le_bytes).collect()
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
        let held: Vec<u8> = (0..all.len()).flat_map(|k| self.bytes(&all, k)).collect();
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
                Argument::Pointer => OpenClArgument::Pointer(self.bytes(&all, k)),
                Argument::Value => OpenClArgument::Value(self.bytes(&all, k)),
            })
            .collect();
        let dispatch = OpenClDispatch {
            entry: ENTRY,
            arguments: &given,
            range: OpenClRange::line(self.threads()),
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
            |held| match self.kernel {
                // The buffers read hold what they held.
                Kernel::Fold(inputs) => Value::List(held[inputs..].iter().map(of).collect()),
                Kernel::Many(..) | Kernel::Hinted(..) => Value::List(held.iter().map(of).collect()),
            },
        )?;
        Ok(())
    }
}
