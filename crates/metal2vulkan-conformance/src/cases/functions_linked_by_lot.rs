//! Kernels drawn by lot and the visible functions they link, of a library of their own
//! (`scripts/drawn-programs/linked_functions.py`).
//!
//! - `functions-linked-by-lot`: twenty kernels, each of which calls one to five functions. A
//!   function takes one to five arguments and returns a value or nothing: numbers of every width,
//!   `bool` and vectors by value; and pointers to them in the four kinds of memory, a reference or a
//!   texture. It branches, loops, returns early, writes through its pointers, and calls others of its
//!   library.
//!
//! `linked-lots.tsv` names the functions each kernel links and how deep they call. Only values are
//! folded into the words, never the bytes between a structure's members, and every number is whole,
//! so each word has one answer, which the script works out too.
//!
//! Twenty more kernels take, return and point to structures with arrays and packed vectors among their
//! members (`linked-whole.tsv`). Metal does not run them here: a structure of mixed members by value in a
//! function kept as one is near a shape that faulted an Apple GPU. The device test of this module holds
//! them, and both sets of libraries built without optimization, to the words the script works out.
//!
//! # Why this family is safe
//!
//! Every loop has its bound in the text and holds no call, no function calls one before it, and a
//! thread writes memory of its own alone.

use std::sync::LazyLock;

use crate::shader_programs::{answer, given, Image, Linked, Row, ShaderPrograms};
use crate::transcript::Element::U32;

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![ShaderPrograms {
        name: "functions-linked-by-lot",
        rows: || {
            rows(
                &LOTS,
                [
                    "shader_programs/linked_lots",
                    "shader_programs/linked_lots_callees",
                ],
            )
        },
        allowances: Vec::new,
    }]
}

/// A line a kernel: its name, how deep its calls go, the functions it links, which of the memory at
/// buffer 2 and the texture it takes, and the SHA-256 of the words it leaves.
struct Kernel {
    name: [&'static str; 1],
    depth: u32,
    functions: Vec<&'static str>,
    takes: &'static str,
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    words: &'static str,
}

static LOTS: LazyLock<Vec<Kernel>> =
    LazyLock::new(|| kernels(include_str!("../../linked-lots.tsv")));

/// The words the kernels read through buffer 1.
const GIVEN: [u32; 8] = [7, 1, 0x10, 3, 0x8000_0001, 12, 0xFFFF, 5];
/// The threads of a kernel and of its threadgroups, and the words each writes and has for itself.
const THREADS: u32 = 32;
const GROUP: u32 = 16;
const WORDS: u32 = 4;
const ROOM: u32 = 256;

fn kernels(list: &'static str) -> Vec<Kernel> {
    let kernel = |line: &'static str| {
        let mut fields = line.split('\t');
        let mut field = || fields.next().expect("a line has five fields");
        let [name, depth, functions, takes] = [(); 4].map(|()| field());
        Kernel {
            name: [name],
            depth: depth.parse().expect("a depth"),
            functions: functions.split(' ').collect(),
            takes,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            words: field(),
        }
    };
    list.lines().map(kernel).collect()
}

/// The rows of `kernels`, which lie in the fixture `own` and whose functions lie in `callees`.
fn rows(kernels: &'static [Kernel], [own, callees]: [&'static str; 2]) -> Vec<Row> {
    let row = |kernel: &'static Kernel| {
        let mut buffers = vec![answer(0, (THREADS * WORDS) as usize, U32), given(1, GIVEN)];
        if kernel.takes.contains("room") {
            buffers.push(given(2, vec![0; (THREADS * ROOM) as usize]));
        }
        Row::new(kernel.name[0], own, &kernel.name, THREADS)
            .over([THREADS, 1, 1], [GROUP, 1, 1])
            .buffers(buffers)
            .textures((kernel.takes.contains("image")).then_some((0, Image::Lot(2))))
            .linking(Linked {
                fixture: callees,
                functions: &kernel.functions,
                depth: kernel.depth,
            })
    };
    kernels.iter().map(row).collect()
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
mod beside_the_script {
    use super::*;
    use crate::case::Case;
    use crate::cut_work::VENUE;
    use crate::rt_side::{RtDevice, RtSide};
    use crate::transcript::{Sites, Value};

    static WHOLE: LazyLock<Vec<Kernel>> =
        LazyLock::new(|| kernels(include_str!("../../linked-whole.tsv")));

    /// The kernels' words are the script's: of every set where no recording of Metal's holds them, on a
    /// device over the runtime alone.
    fn answers_as_the_script(kernels: &'static [Kernel], case: ShaderPrograms) {
        let device = RtDevice::open(VENUE).expect("a device");
        let mut sites = Sites::new();
        let ran = case.run(&mut RtSide::new(&device), &mut sites);
        let answers = sites.finish();
        assert!(ran.is_ok(), "{:?}", answers.root.first_error());
        for kernel in kernels {
            let mut node = Some(&answers.root);
            for name in [kernel.name[0], "buffer/0"] {
                node = node.and_then(|node| node.child(name));
            }
            let Some(Value::Bytes(words)) = node.map(|node| &node.observed.value) else {
                panic!("{}: {node:?}", kernel.name[0]);
            };
            let digest = crate::sha256_hex(words);
            assert_eq!(digest, kernel.words, "{}: {words:?}", kernel.name[0]);
        }
    }

    #[test]
    fn functions_of_numbers_without_optimization() {
        let rows = || {
            let fixtures = [
                "shader_programs/linked_lots_o0",
                "shader_programs/linked_lots_callees_o0",
            ];
            rows(&LOTS, fixtures)
        };
        answers_as_the_script(&LOTS, unrecorded(rows));
    }

    #[test]
    fn functions_of_structures() {
        let rows = || {
            let fixtures = [
                "shader_programs/linked_whole",
                "shader_programs/linked_whole_callees",
            ];
            rows(&WHOLE, fixtures)
        };
        answers_as_the_script(&WHOLE, unrecorded(rows));
    }

    #[test]
    fn functions_of_structures_without_optimization() {
        let rows = || {
            let fixtures = [
                "shader_programs/linked_whole_o0",
                "shader_programs/linked_whole_callees_o0",
            ];
            rows(&WHOLE, fixtures)
        };
        answers_as_the_script(&WHOLE, unrecorded(rows));
    }

    fn unrecorded(rows: fn() -> Vec<Row>) -> ShaderPrograms {
        ShaderPrograms {
            name: "functions-linked-by-lot, no case",
            rows,
            allowances: Vec::new,
        }
    }
}
