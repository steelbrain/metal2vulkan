//! `pow` and `powr` raised to a constant integer exponent are a chain of products
//! (`ArithStrategy::PowConstInt`), selected from the call's intrinsic, its type and its constant
//! exponent: the owned fixture `pow_constant_exponents` on the CPU SPIR-V interpreter, against
//! Metal's words for it (`pow_constant_exponents_m3.txt`, an Apple M3 Max under macOS 27.0.1, the
//! authored case `pow-and-powr-of-constant-integer-exponents-at-special-and-rounded-operands`).
//!
//! The validation compare cannot hold these words: the call's note, `NativeTranscendentals`, bounds
//! nothing, so a NaN where Metal answers a power would read as a noted difference there. This test
//! holds them word for word. `llvm-as` assembles the fixture; without it the tests skip visibly.

use crate::device::DeviceProfile;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, link_and_validate, llvm_assemble, typed_module, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::committed_profiles;

/// Metal's words (`pow_constant_exponents_m3.txt`).
const WORDS: &str = include_str!("pow_constant_exponents_m3.txt");

/// The fixture's entry.
const ENTRY: &str = "pow_constant_exponents";

/// The threads, each storing [`SCALAR`] words; threads 0 to [`VECTOR_THREADS`] - 1 then store
/// [`VECTOR`] words each past every thread's scalar words.
const THREADS: usize = 20;
const SCALAR: usize = 30;
const VECTOR_THREADS: usize = 5;
const VECTOR: usize = 16;
const OUTPUT: usize = THREADS * SCALAR + VECTOR_THREADS * VECTOR;

/// The operand that is a quiet NaN: its words are NaNs whose bits the device's arithmetic
/// propagates (`PrecisionNote::NativeNanEncoding`), Metal's `0x7fc00000` and `0x7e00`.
const NAN_OPERAND: usize = 10;

/// The words where the chain's products, each correctly rounded, differ from Metal's precise
/// `float` `pow` and `powr`, its own routine within MSL's 16 ulp: `(thread, word, ours, Metal's)`.
/// A thread's word `6j + c` is exponent `[2, 3, 8, 15, 16][j]` of `[precise::pow, fast::pow,
/// precise::powr, fast::powr, half pow, half powr][c]`. Metal's fast forms answer ours at each.
const ROUNDED: [(usize, usize, u32, u32); 11] = [
    // 1.1^15, by precise::pow and precise::powr, and (-1.1)^15 by precise::pow.
    (15, 18, 0x4085_AC07, 0x4085_AC08),
    (15, 20, 0x4085_AC07, 0x4085_AC08),
    (16, 18, 0xC085_AC07, 0xC085_AC08),
    // 3^15 = 14348907, exact, where Metal answers 14348908; 3^16 = 43046721, rounded to
    // 43046720, where Metal answers 43046724.
    (17, 18, 0x4B5A_F26B, 0x4B5A_F26C),
    (17, 20, 0x4B5A_F26B, 0x4B5A_F26C),
    (17, 24, 0x4C24_35D0, 0x4C24_35D1),
    (17, 26, 0x4C24_35D0, 0x4C24_35D1),
    // 0.7^8 and 0.7^16.
    (18, 12, 0x3D6C_204F, 0x3D6C_2050),
    (18, 14, 0x3D6C_204F, 0x3D6C_2050),
    (18, 24, 0x3B59_CB96, 0x3B59_CB97),
    (18, 26, 0x3B59_CB96, 0x3B59_CB97),
];

/// The words whose exact value is an `f32` denormal, `(±1e-20)^2`, which Metal flushes to `+0` and
/// the interpreter keeps, as a device may (`PrecisionNote::DeviceDenormals`): `(thread, word)`, ours
/// the correctly rounded [`DENORMAL_SQUARE`]. Precise `powr` of `-1e-20` is a NaN.
const DENORMALS: [(usize, usize); 7] = [
    (13, 0),
    (13, 1),
    (13, 2),
    (13, 3),
    (14, 0),
    (14, 1),
    (14, 3),
];
const DENORMAL_SQUARE: u32 = 0x0001_16C2;

/// The operands and Metal's words.
struct Oracle {
    floats: Vec<u32>,
    halves: Vec<u16>,
    metal: Vec<u32>,
}

fn oracle() -> Oracle {
    let hex = |w: &str| u32::from_str_radix(w, 16).expect("hex word");
    let lines: Vec<Vec<u32>> = WORDS
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split_whitespace().map(hex).collect())
        .collect();
    assert_eq!(lines.len(), THREADS + VECTOR_THREADS, "the oracle's lines");
    let (threads, vectors) = lines.split_at(THREADS);
    let mut o = Oracle {
        floats: Vec::new(),
        halves: Vec::new(),
        metal: Vec::new(),
    };
    for t in threads {
        assert_eq!(t.len(), 2 + SCALAR, "a thread's line");
        o.floats.push(t[0]);
        o.halves.push(u16::try_from(t[1]).expect("a half's bits"));
        o.metal.extend(&t[2..]);
    }
    for v in vectors {
        assert_eq!(v.len(), VECTOR, "a vector line");
        o.metal.extend(v);
    }
    o
}

/// The fixture assembled, or `None` (skipped visibly) without `llvm-as`.
fn assemble() -> Option<Vec<u8>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/fixtures/public/engine")
        .join(format!("{ENTRY}.ll"));
    match llvm_assemble(&path) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(t)) => {
            eprintln!("SKIPPED: {t}");
            None
        }
        Err(AssembleError::Rejected(e)) => panic!("llvm-as rejected {ENTRY}: {e}"),
    }
}

/// The words the fixture stores on `p` for the oracle's operands, on the interpreter, a thread a
/// workgroup, with the authored case's buffers: the floats and the halves, then the same as
/// `float4`s and `half4`s. `None` where the plan places a push field past the profile's push
/// window, in the stage's parameter block, which this harness does not build (the runtime floor's
/// 128-byte window).
fn interpret(bc: &[u8], p: &DeviceProfile, o: &Oracle) -> Option<Vec<u32>> {
    let (plan, m) = typed_module(bc, ENTRY, p).unwrap_or_else(|e| panic!("{ENTRY}: {e}"));
    if (plan.push.fields.iter()).any(|f| !matches!(f.loc, PushLoc::Push { .. })) {
        return None;
    }
    let floats: Vec<u8> = o.floats.iter().flat_map(|w| w.to_le_bytes()).collect();
    let halves: Vec<u8> = o.halves.iter().flat_map(|h| h.to_le_bytes()).collect();
    let buffer = |index, bytes| Buffer {
        slot: Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        }),
        address: None,
        bytes,
    };
    let res = Resources {
        buffers: vec![
            buffer(0, floats.clone()),
            buffer(1, halves.clone()),
            buffer(2, floats),
            buffer(3, halves),
            buffer(4, vec![0xcd; 4 * OUTPUT]),
        ],
        push: vec![0; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
        spec: Default::default(),
    };
    // The harness addresses each buffer and fills the push block, for the slots the module reaches
    // at their device addresses.
    let res = super::identity_harness::bind(&m, res, &Default::default());
    let config = Config {
        workgroups: [u32::try_from(THREADS).expect("threads"), 1, 1],
        ..Config::default()
    };
    let out = run(&m, &config, res).unwrap_or_else(|e| panic!("{ENTRY}: interpreter: {e}"));
    let words = out.buffers[4].as_chunks::<4>().0.iter();
    Some(words.map(|c| u32::from_le_bytes(*c)).collect())
}

/// The thread and word of output word `i`, as the oracle's lines name them: a vector word is its
/// thread's word `SCALAR` on.
fn cell(i: usize) -> (usize, usize) {
    if i < THREADS * SCALAR {
        (i / SCALAR, i % SCALAR)
    } else {
        let v = i - THREADS * SCALAR;
        (v / VECTOR, SCALAR + v % VECTOR)
    }
}

/// The operand output word `i` raises, and whether it is a `half` one (zero-extended): a thread's
/// word `6j + c` raises its own operand, a `half` one for `c` 4 and 5; a vector word `4g + l` raises
/// operand `4 t + l`, a `half` one for `g` 2 and 3.
fn operand(i: usize) -> (usize, bool) {
    match cell(i) {
        (t, w) if w < SCALAR => (t, w % 6 >= 4),
        (t, w) => (4 * t + (w - SCALAR) % 4, (w - SCALAR) / 4 >= 2),
    }
}

/// Whether `w` is a NaN of its format.
fn is_nan(half: bool, w: u32) -> bool {
    if half {
        w & 0x7C00 == 0x7C00 && w & 0x3FF != 0
    } else {
        f32::from_bits(w).is_nan()
    }
}

/// On every committed profile the fixture compiles, passes L3, and stores Metal's word for each
/// sign, zero, infinity, NaN, overflow and underflow operand of each form: the signed power of a
/// negative base and `-0` for `pow`, `fast::pow`, `fast::powr` and the `half` `pow` and `powr`
/// (with no select), and a NaN below zero and `+0` at `-0` for precise `float` `powr` (with its
/// selects). So the test fails where a form's selects come or go. Where the chain's products round
/// otherwise than Metal's precise routine it stores ours ([`ROUNDED`]); where the exact value is an
/// `f32` denormal, the interpreter's ([`DENORMALS`]); and where Metal's `half` word is a denormal on
/// a profile that rounds `half` by the device's quantize (`PrecisionNote::NativeHalfQuantize`, no
/// `shaderFloat16`), the zero of its sign, the interpreter's quantize. Every differing word of
/// every profile is reported. A profile whose push window cannot hold the fixture's push fields
/// compiles and links only.
#[test]
fn constant_exponent_powers_store_metal_s_words_but_their_own_rounding() {
    let o = oracle();
    assert_eq!(o.metal.len(), OUTPUT, "the oracle's words");
    let index = |t: usize, w: usize| t * SCALAR + w;
    let mut want = o.metal.clone();
    for (t, w, ours, metal) in ROUNDED {
        assert_eq!(
            want[index(t, w)],
            metal,
            "thread {t} word {w}: Metal's word"
        );
        assert_eq!(
            ours.abs_diff(metal),
            1,
            "thread {t} word {w}: one ulp apart"
        );
        want[index(t, w)] = ours;
    }
    for (t, w) in DENORMALS {
        assert_eq!(want[index(t, w)], 0, "thread {t} word {w}: Metal flushes");
        want[index(t, w)] = DENORMAL_SQUARE;
    }
    let Some(bc) = assemble() else {
        return;
    };
    let mut differing = Vec::new();
    let mut interpreted = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let what = format!("{ENTRY} on {stem}");
        let a = compile(&bc, ENTRY, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let quantize = a.precision.contains(&PrecisionNote::NativeHalfQuantize);
        let Some(got) = interpret(&bc, &p, &o) else {
            eprintln!("SKIPPED: {what} on the interpreter: a push field past the push window");
            continue;
        };
        interpreted += 1;
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let (t, word) = cell(i);
            let (x, half) = operand(i);
            let w = if half && quantize && w & 0x7C00 == 0 {
                w & 0x8000
            } else {
                w
            };
            let same = if x == NAN_OPERAND {
                is_nan(half, g) && is_nan(half, w)
            } else {
                g == w
            };
            if !same {
                differing.push(format!(
                    "{what}: thread {t} word {word}: {g:08x}, want {w:08x}"
                ));
            }
        }
    }
    assert!(interpreted > 0, "no profile interpreted");
    assert!(
        differing.is_empty(),
        "{} words differ:\n{}",
        differing.len(),
        differing.join("\n")
    );
}
