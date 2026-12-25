//! Functions of OpenCL C that MSL has not, in compute pipelines of OpenCL mode: a kernel of
//! `metal2vulkan_devtools::opencl_functions` applies one to its thread's element of each operand,
//! and the result is compared with OpenCL C's definition of it. The conformance family
//! `opencl_functions` holds the same kernels against Metal's recorded answers.

use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::bytes_of;
use crate::tests::opencl_mode::{bytes_buffer, line, run, state, whole};
use crate::Device;
use metal2vulkan::library::Library;
use metal2vulkan_devtools::llvm_assemble_text;
use metal2vulkan_devtools::opencl_functions::{group_copied, group_copies, Function, Kind, COPIED};
use metal2vulkan_devtools::opencl_maths::{
    bounded, held, operands, remquo, ulps, words, Operands, BOUNDS,
};

use std::borrow::Cow;

/// The threads of each dispatch, each of which reads one element of every operand.
const THREADS: u32 = 48;

/// No dispatch offset, one dimension.
const ONE: ([u32; 3], u32) = ([0; 3], 1);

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

/// What each of `function`'s buffers holds after a dispatch over `before`.
fn dispatched(
    name: &str,
    device: &Device,
    function: &Function,
    before: &[Vec<u8>],
    threads: u32,
) -> Vec<Vec<u8>> {
    ran(
        name,
        device,
        &function.module(false),
        before,
        line(threads, 1),
    )
}

/// What each buffer of the kernel `module` holds after a dispatch over `before` of `size`'s threads
/// in its threadgroups.
fn ran(
    name: &str,
    device: &Device,
    module: &str,
    before: &[Vec<u8>],
    size: ([u32; 3], [u32; 3]),
) -> Vec<Vec<u8>> {
    let library = Library::from_air(&llvm_assemble_text(module)).expect("the library");
    let state = state(device, &library, "__entry_function");
    let buffers: Vec<_> = before.iter().map(|b| bytes_buffer(device, b)).collect();
    let args: Vec<_> = buffers.iter().map(whole).collect();
    run(name, device, &state, size, ONE, &args);
    buffers.iter().map(bytes_of).collect()
}

/// A shuffle of vectors of `from` lanes to one of `to` lanes, of elements of `size` bytes.
struct Shuffle {
    function: Function,
    from: usize,
    to: usize,
    size: usize,
}

const fn shuffle(
    air: &'static str,
    operands: &'static [Kind],
    result: Kind,
    [from, to, size]: [usize; 3],
) -> Shuffle {
    Shuffle {
        function: Function {
            air: Cow::Borrowed(air),
            operands,
            result,
            stored: None,
        },
        from,
        to,
        size,
    }
}

const SHUFFLES: [Shuffle; 6] = [
    shuffle(
        "air.shuffle.v8i32.v2i32.v8i32",
        &[Kind::int(2), Kind::int(8)],
        Kind::int(8),
        [2, 8, 4],
    ),
    shuffle(
        "air.shuffle.v4f32.v4f32.v4i32",
        &[Kind::float(4), Kind::int(4)],
        Kind::float(4),
        [4, 4, 4],
    ),
    shuffle(
        "air.shuffle.v2i8.v16i8.v2i8",
        &[Kind::uchar(16), Kind::uchar(2)],
        Kind::uchar(2),
        [16, 2, 1],
    ),
    shuffle(
        "air.shuffle2.v4i32.v4i32.v4i32",
        &[Kind::int(4), Kind::int(4), Kind::int(4)],
        Kind::int(4),
        [4, 4, 4],
    ),
    shuffle(
        "air.shuffle2.v16i16.v8i16.v16i16",
        &[Kind::ushort(8), Kind::ushort(8), Kind::ushort(16)],
        Kind::ushort(16),
        [8, 16, 2],
    ),
    shuffle(
        "air.shuffle2.v2i32.v16i32.v2i32",
        &[Kind::int(16), Kind::int(16), Kind::int(2)],
        Kind::int(2),
        [16, 2, 4],
    ),
];

impl Shuffle {
    /// What the result holds: lane `i` of a thread is the element the low bits of the mask's lane
    /// `i` number, of the vectors read one after the other.
    fn answer(&self, before: &[Vec<u8>]) -> Vec<u8> {
        let vectors = self.function.operands.len() - 1;
        let mut out = Vec::new();
        for thread in 0..THREADS as usize {
            for lane in 0..self.to {
                let at = (thread * self.to + lane) * self.size;
                // Each number of elements divides 256: the low byte holds the bits read.
                let element = usize::from(before[vectors][at]) % (vectors * self.from);
                let read = &before[element / self.from];
                let at = (thread * self.from + element % self.from) * self.size;
                out.extend_from_slice(&read[at..at + self.size]);
            }
        }
        out
    }
}

#[test]
fn opencl_mode_a_shuffle_reads_the_low_bits_of_each_mask_element() {
    each_device(|name, _, device| {
        for shuffle in &SHUFFLES {
            let function = &shuffle.function;
            let before: Vec<Vec<u8>> = (function.buffers().iter().enumerate())
                .map(|(k, kind)| {
                    let mut bytes = bytes(k, kind.bytes() * THREADS);
                    if kind.is_float() {
                        // No NaN: a float's bits move as they are but for one.
                        bytes.iter_mut().skip(3).step_by(4).for_each(|b| *b &= 0x3f);
                    }
                    bytes
                })
                .collect();
            let after = dispatched(name, &device, function, &before, THREADS);
            let result = function.operands.len();
            assert_eq!(
                after[result],
                shuffle.answer(&before),
                "{name}: {}",
                function.air
            );
            assert_eq!(
                after[..result],
                before[..result],
                "{name}: {}",
                function.air
            );
        }
        println!("{name}: {} shuffles", SHUFFLES.len());
    });
}

/// The threads of a dispatch of a maths function, each of which applies it to four values.
const MATHS: u32 = 4096;

/// The operands of a dispatch of the function `stem`.
fn given(stem: &str) -> Vec<Operands> {
    let mut next = words();
    (0..MATHS * 4).map(|_| operands(stem, &mut next)).collect()
}

/// The words of `bytes`.
fn u32s(bytes: &[u8]) -> Vec<u32> {
    let (words, []) = bytes.as_chunks() else {
        panic!("{} bytes", bytes.len());
    };
    words.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

#[test]
fn opencl_mode_a_maths_function_is_within_opencl_cs_bound() {
    each_device(|name, _, device| {
        let mut past = Vec::new();
        for (stem, bound) in BOUNDS {
            let function = Function::maths(stem);
            let of = given(stem);
            let after = dispatched(name, &device, &function, &held(&function, &of), MATHS);
            let mut worst = (0.0, String::new());
            for (&(x, y, n), got) in of.iter().zip(u32s(&after[function.operands.len()])) {
                let Some(want) = bounded(stem, x, y, n) else {
                    continue;
                };
                let got = f32::from_bits(got);
                let far = ulps(got, want);
                if far > worst.0 {
                    let given = format!("{stem}({x:e}, {y:e} or {n})");
                    worst = (far, format!("{given} = {got:e}, want {want:e}"));
                }
            }
            println!(
                "{name}: {stem}: at most {:.2} of {bound}, {}",
                worst.0, worst.1
            );
            if worst.0 > bound {
                past.push(stem);
            }
        }
        assert!(past.is_empty(), "{name}: past their bounds: {past:?}");
    });
}

#[test]
fn opencl_mode_a_remainder_is_exact() {
    each_device(|name, _, device| {
        for stem in ["remainder", "remquo"] {
            let function = Function::maths(stem);
            let of = given(stem);
            let after = dispatched(name, &device, &function, &held(&function, &of), MATHS);
            let values = u32s(&after[2]);
            let low = after.get(3).map(|bytes| u32s(bytes));
            let mut ran = 0;
            for (k, &(x, y, _)) in of.iter().enumerate() {
                let Some((want, whole)) = remquo(x, y) else {
                    continue;
                };
                ran += 1;
                assert_eq!(values[k], want.to_bits(), "{name}: {stem}({x:e}, {y:e})");
                if let Some(low) = &low {
                    let held = low[k].cast_signed();
                    assert_eq!(held, whole, "{name}: {stem}({x:e}, {y:e})");
                }
            }
            assert!(ran > 4000, "{name}: {ran}");
        }
        println!("{name}: exact remainders");
    });
}

#[test]
fn opencl_mode_a_work_group_copy_is_there_after_its_wait() {
    each_device(|name, _, device| {
        for of in [Kind::int(1), Kind::int(4), Kind::float(2), Kind::uchar(1)] {
            let len = of.bytes() * COPIED;
            let mut before: Vec<Vec<u8>> = (0..3).map(|k| bytes(k, len)).collect();
            if of.is_float() {
                // No NaN: a float's bits move as they are but for one.
                let high = before[0].iter_mut().skip(3).step_by(4);
                high.for_each(|b| *b &= 0x3f);
            }
            // Fewer threads than elements, more, and one alone.
            for threads in [48, 64, 1] {
                let module = group_copies(of, false);
                let after = ran(name, &device, &module, &before, line(threads, threads));
                let want = group_copied(of, threads, &before);
                assert_eq!(after, want, "{name}: {of:?} by {threads} threads");
            }
        }
        println!("{name}: work-group copies");
    });
}
