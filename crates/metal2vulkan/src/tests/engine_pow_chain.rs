//! `pow` and `powr` raised to a constant integer exponent are a chain of products
//! (`ArithStrategy::PowConstInt`), selected from the call's intrinsic, its type and its constant
//! exponent: the owned fixture `pow_constant_exponents` on the CPU SPIR-V interpreter, against
//! Metal's words for it (`pow_constant_exponents_m3.txt`, an Apple M3 Max under macOS 27.0.1, the
//! authored case `pow-and-powr-of-constant-integer-exponents-at-special-and-rounded-operands`).
//!
//! The validation compare cannot hold these words: the call's note, `NativeTranscendentals`, bounds
//! nothing, so a NaN where Metal answers a power would read as a noted difference there. This test
//! holds them word for word.

use crate::air::intrinsics::AirIntrinsic;
use crate::air::ir::FastMath;
use crate::device::DeviceProfile;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, link_and_validate, llvm_assemble, llvm_assemble_text, spirv_insts, typed_module,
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

/// The fixture assembled.
fn assemble() -> Vec<u8> {
    let path = metal2vulkan_devtools::engine_dir().join(format!("{ENTRY}.ll"));
    llvm_assemble(&path)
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
    let bc = assemble();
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

/// One kernel of a generated module: it loads its operand `%x` of type `ty` from buffer 0, calls
/// `call` with fast-math flags `flags` (`"fast "` or none) on it and `exponent`, and stores the
/// result back.
struct Call {
    name: String,
    ty: &'static str,
    call: &'static str,
    flags: &'static str,
    exponent: &'static str,
}

/// The shapes an exponent operand takes, `(name, type, call, exponent, whether the chain takes
/// it)`: a scalar constant of each format; a vector constant of one value in each lane, as a data
/// vector of `float` and `half` lanes and as `splat`; and those the chain does not take, which keep
/// the call's own lowering: lanes of two values, a poison lane, the all-zero vector, `undef`,
/// `poison`, values that are no integer from 2 to 16, and an exponent the kernel loads (`x`).
#[rustfmt::skip]
const SHAPES: [(&str, &str, &str, &str, bool); 16] = [
    ("scalar_float", "float", "air.pow.f32", "float 3.0", true),
    ("scalar_half", "half", "air.pow.f16", "half 0xH4200", true),
    ("data_vector_float", "<4 x float>", "air.pow.v4f32", "<4 x float> <float 3.0, float 3.0, float 3.0, float 3.0>", true),
    ("splat_float", "<4 x float>", "air.fast_powr.v4f32", "<4 x float> splat (float 16.0)", true),
    ("data_vector_half", "<4 x half>", "air.pow.v4f16", "<4 x half> <half 0xH4B80, half 0xH4B80, half 0xH4B80, half 0xH4B80>", true),
    ("two_values", "<2 x float>", "air.pow.v2f32", "<2 x float> <float 3.0, float 4.0>", false),
    ("poison_lane", "<4 x float>", "air.pow.v4f32", "<4 x float> <float 3.0, float poison, float 3.0, float 3.0>", false),
    ("zero_vector", "<4 x float>", "air.pow.v4f32", "<4 x float> zeroinitializer", false),
    ("undef_vector", "<4 x float>", "air.pow.v4f32", "<4 x float> undef", false),
    ("poison_vector", "<4 x float>", "air.pow.v4f32", "<4 x float> poison", false),
    ("one", "float", "air.pow.f32", "float 1.0", false),
    ("seventeen", "float", "air.pow.f32", "float 17.0", false),
    ("non_integral", "float", "air.pow.f32", "float 2.5", false),
    ("negative", "float", "air.pow.f32", "float -2.0", false),
    ("half_non_integral", "half", "air.pow.f16", "half 0xH4100", false),
    ("loaded", "float", "air.pow.f32", "float %x", false),
];

/// The bytes and the MSL name of the buffer element of type `ty`.
fn element(ty: &str) -> (u32, &'static str) {
    match ty {
        "float" => (4, "float"),
        "half" => (2, "half"),
        "<2 x float>" => (8, "float2"),
        "<4 x float>" => (16, "float4"),
        "<4 x half>" => (8, "half4"),
        other => panic!("no element for {other}"),
    }
}

/// The module of `calls`, assembled.
fn assemble_calls(calls: &[Call]) -> Vec<u8> {
    let mut s = String::from(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n",
    );
    let mut declared = Vec::new();
    for k in calls {
        let (bytes, _) = element(k.ty);
        s.push_str(&format!(
            "define void @{}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0) {{\nentry:\n  %x = load {ty}, ptr addrspace(1) %0, align {bytes}\n  %r = call {}{ty} @{}({ty} %x, {})\n  store {ty} %r, ptr addrspace(1) %0, align {bytes}\n  ret void\n}}\n\n",
            k.name,
            k.flags,
            k.call,
            k.exponent,
            ty = k.ty,
        ));
        if !declared.contains(&k.call) {
            declared.push(k.call);
            s.push_str(&format!(
                "declare {ty} @{}({ty}, {ty})\n\n",
                k.call,
                ty = k.ty
            ));
        }
    }
    let kernels: Vec<String> = (0..calls.len())
        .map(|i| format!("!{}", 100 + 3 * i))
        .collect();
    s.push_str(&format!(
        "!llvm.module.flags = !{{!0}}\n!air.kernel = !{{{}}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\n!0 = !{{i32 7, !\"air.max_device_buffers\", i32 31}}\n!10 = !{{}}\n!17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n",
        kernels.join(", ")
    ));
    for (i, k) in calls.iter().enumerate() {
        let (bytes, msl) = element(k.ty);
        let n = 100 + 3 * i;
        s.push_str(&format!(
            "!{n} = !{{ptr @{}, !10, !{}}}\n!{} = !{{!{}}}\n!{} = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 {bytes}, !\"air.arg_type_align_size\", i32 {bytes}, !\"air.arg_type_name\", !\"{msl}\", !\"air.arg_name\", !\"x\"}}\n",
            k.name,
            n + 1,
            n + 1,
            n + 2,
            n + 2,
        ));
    }
    llvm_assemble_text(&s)
}

/// The first committed profile.
fn first_profile() -> (String, DeviceProfile) {
    committed_profiles()
        .expect("profiles")
        .into_iter()
        .next()
        .expect("a profile")
}

/// Whether the compile `a` of a call on `ty` lanes, whose module's words are `words`, took the
/// chain: its strategy census names it (`float`), or the call kept no `Pow`, `Exp2` or `Log2`
/// (`half`, whose chain shares the census name of the other `half` functions).
fn took_chain(a: &crate::library::FunctionArtifact, ty: &str, words: &[u32]) -> bool {
    a.strategies
        .entries
        .contains_key("arith.float_fn.pow_const_int")
        || (ty.contains("half") && transcendentals(words) == 0)
}

/// The `GLSL.std.450` instructions of `words` among `Pow`, `Exp2` and `Log2`: the call's own
/// lowering, which the chain replaces.
fn transcendentals(words: &[u32]) -> usize {
    const OP_EXT_INST: u32 = crate::spv::Op::ExtInst as u32;
    const POW_EXP2_LOG2: [u32; 3] = [26, 29, 30];
    let mut n = 0;
    for inst in spirv_insts(words) {
        let code = inst[0] & 0xFFFF;
        if code == OP_EXT_INST && inst.get(4).is_some_and(|g| POW_EXP2_LOG2.contains(g)) {
            n += 1;
        }
    }
    n
}

/// The chain takes exactly the exponent operands whose every lane holds one integer from 2 to 16,
/// in the shapes the AIR front end decodes a constant of one value per lane to; every other shape
/// or value keeps the call's own lowering (its `Pow`, or `Exp2` and `Log2`), refusing nothing.
#[test]
fn the_chain_takes_every_constant_exponent_shape_and_leaves_the_rest() {
    let calls: Vec<Call> = SHAPES
        .iter()
        .map(|&(name, ty, call, exponent, _)| Call {
            name: name.to_owned(),
            ty,
            call,
            flags: "",
            exponent,
        })
        .collect();
    let bc = assemble_calls(&calls);
    let (stem, p) = first_profile();
    for (k, &(_, ty, _, _, chain)) in calls.iter().zip(&SHAPES) {
        let what = format!("{} on {stem}", k.name);
        let a = compile(&bc, &k.name, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let names: Vec<&String> = a.strategies.entries.keys().collect();
        assert_eq!(took_chain(&a, ty, &words), chain, "{what}: {names:?}");
        assert_eq!(
            transcendentals(&words) == 0,
            chain,
            "{what}: the call's own lowering"
        );
    }
}

/// The chain keeps the call's precision notes. On every committed profile, `pow`, `fast::pow`,
/// `powr` and `fast::powr` on `float`, and `pow` and `powr` on `half`, raised to the constant 3,
/// with and without fast-math flags, take the chain and record every note
/// `PrecisionNote::of_math_call` answers for the call, the notes validation reads for it, and
/// `NativeTranscendentals` among them: the chain's products are the device's, and Metal's precise
/// `float` `pow` and `powr` are its own routine, which rounds otherwise (`ROUNDED`).
#[test]
fn the_chain_records_the_calls_notes() {
    const CALLS: [(&str, &str, &str); 6] = [
        ("air.pow.f32", "float", "float 3.0"),
        ("air.fast_pow.f32", "float", "float 3.0"),
        ("air.powr.f32", "float", "float 3.0"),
        ("air.fast_powr.f32", "float", "float 3.0"),
        ("air.pow.f16", "half", "half 0xH4200"),
        ("air.powr.f16", "half", "half 0xH4200"),
    ];
    let calls: Vec<Call> = (CALLS.iter())
        .flat_map(|&(call, ty, exponent)| {
            [("", ""), ("fast ", "_fast")].map(|(flags, suffix)| Call {
                name: format!("{}{suffix}", call.replace('.', "_")),
                ty,
                call,
                flags,
                exponent,
            })
        })
        .collect();
    let bc = assemble_calls(&calls);
    let every_flag = (FastMath::ALL.iter()).fold(FastMath::NONE, |all, (flag, _)| all.union(*flag));
    for (stem, p) in committed_profiles().expect("profiles") {
        for k in &calls {
            let what = format!("{} on {stem}", k.name);
            let a = compile(&bc, &k.name, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert!(took_chain(&a, k.ty, &words), "{what}: the chain");
            let Some(AirIntrinsic::Math(call)) = AirIntrinsic::parse(k.call) else {
                panic!("{what}: a math call");
            };
            let fmf = if k.flags.is_empty() {
                FastMath::NONE
            } else {
                every_flag
            };
            let notes = PrecisionNote::of_math_call(call, fmf, &p)
                .unwrap_or_else(|| panic!("{what}: a float function"));
            assert!(
                notes.contains(&PrecisionNote::NativeTranscendentals),
                "{what}: {notes:?}"
            );
            let lost: Vec<_> = (notes.iter())
                .filter(|n| !a.precision.contains(n))
                .collect();
            assert!(
                lost.is_empty(),
                "{what}: {lost:?} not recorded in {:?}",
                a.precision
            );
        }
    }
}

/// The comparisons, selects and logical operations of `words`: what a call spends on the operands
/// its formula does not answer.
fn tests_of_operands(words: &[u32]) -> usize {
    use crate::spv::Op;
    let counted = [
        Op::Select,
        Op::FOrdEqual,
        Op::FOrdLessThan,
        Op::IEqual,
        Op::INotEqual,
        Op::ULessThan,
        Op::UGreaterThan,
        Op::UGreaterThanEqual,
        Op::ULessThanEqual,
        Op::LogicalAnd,
        Op::LogicalOr,
        Op::LogicalNot,
        Op::LogicalNotEqual,
    ]
    .map(|op| op as u32);
    (spirv_insts(words).iter())
        .filter(|inst| counted.contains(&(inst[0] & 0xFFFF)))
        .count()
}

/// A `powr` whose call carries `nnan` and `ninf`, as every one of a function compiled with fast math
/// does, is its formula and the zero of a zero base: `Log2`, `Exp2`, one comparison and one select,
/// with either symbol, on `float` and `half`, scalar and vector. One flag alone keeps every operand's
/// answer, and so does `pow` with every flag: a negative base to a whole exponent and any base to a
/// zero one are numbers.
#[test]
fn a_powr_that_rules_nans_and_infinities_out_answers_a_zero_base_alone() {
    const CALLS: [(&str, &str, &str); 5] = [
        ("air.powr.f32", "float", "float %x"),
        ("air.fast_powr.f32", "float", "float %x"),
        ("air.fast_powr.v4f32", "<4 x float>", "<4 x float> %x"),
        ("air.powr.f16", "half", "half %x"),
        ("air.powr.v4f16", "<4 x half>", "<4 x half> %x"),
    ];
    let call = |call: &'static str, ty, exponent, (flags, suffix): (&'static str, &str)| Call {
        name: format!("{}{suffix}", call.replace('.', "_")),
        ty,
        call,
        flags,
        exponent,
    };
    let (both, one) = (("nnan ninf ", "_both"), ("nnan ", "_one"));
    let mut calls = Vec::new();
    for (name, ty, exponent) in CALLS {
        for flags in [both, ("fast ", "_fast"), one] {
            calls.push(call(name, ty, exponent, flags));
        }
    }
    calls.push(call("air.fast_pow.f32", "float", "float %x", both));
    let bc = assemble_calls(&calls);
    for (stem, p) in committed_profiles().expect("profiles") {
        for k in &calls {
            let what = format!("{} on {stem}", k.name);
            let a = compile(&bc, &k.name, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let spent = tests_of_operands(&words);
            if k.name.contains("powr") && !k.name.ends_with("_one") {
                assert_eq!(transcendentals(&words), 2, "{what}: Log2 and Exp2");
                assert_eq!(spent, 2, "{what}: the zero base's test and select");
            } else {
                assert!(spent > 8, "{what}: {spent} operations of the operands");
            }
        }
    }
}
