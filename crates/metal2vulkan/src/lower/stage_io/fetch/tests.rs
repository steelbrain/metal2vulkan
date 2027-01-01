//! The pulled fetch on the CPU interpreter: the element offset of every step, the decode of every
//! Metal vertex format against [`reference`], unaligned offsets, and containment, through the
//! source buffer's device address.
//!
//! A compute harness stands in for the vertex stage (the interpreter runs compute entries): it
//! reads the element inputs (index, base instance, stride, bind offset) and the buffer's length
//! from a parameter buffer where the vertex stage reads builtins and push fields, then runs the
//! same `divided`, `displacement`, the device-address read of `access::pulled` (`psb::prepare_at`,
//! checked as a slot's load is by `psb::in_buffer` against the zero range), and `fetch_from` the
//! stage emits.

use super::*;
use crate::lower::access::psb;
use crate::lower::arith::legal::{f16_to_f64, f64_to_f16};
use crate::memory::views;
use crate::pipeline::testing::buffer_slot;
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::interp::{self, Buffer, Config, Resources};
use crate::spirv::ir::{ExecMode, ExecModel, Type, TypedModule};

/// How the harness computes the element index from its parameters.
#[derive(Clone, Copy, Debug)]
enum Elem {
    /// The index itself (per vertex, or per instance at rate 1).
    Direct,
    /// `base + (index - base) / rate`.
    Divided(u32),
    /// No element (constant step).
    Constant,
}

/// The device addresses of the data's buffer and of the zero range a checked read outside it
/// reads.
const DATA: u64 = 0x2000_0000;
const ZERO: u64 = 0x3000_0000;

/// A compute module fetching `encoding` into `form`, checked, from the data at [`DATA`] bound at
/// the bind offset of buffer 1's parameters (`index`, `base`, `stride`, bind offset, the data's
/// length), writing each lane's bits to buffer 2.
fn module(encoding: Encoding, form: Form, elem: Elem, offset: u32) -> TypedModule {
    module_from(true, encoding, form, elem, offset)
}

/// [`module`], its read checked where `checked`.
fn module_from(
    checked: bool,
    encoding: Encoding,
    form: Form,
    elem: Elem,
    offset: u32,
) -> TypedModule {
    let mut mb = ModuleBuilder::new();
    let params = views::declare_at(&mut mb, buffer_slot(1)).expect("params");
    let out = views::declare_at(&mut mb, buffer_slot(2)).expect("out");
    let void = mb.ty(Type::Void).expect("void");
    let mut f = mb.function(void).expect("function");
    let fb = &mut f;
    let p = |fb: &mut FunctionBuilder<'_>, i: u32| -> SValue {
        let w = fb.u32_value(i).expect("k");
        views::read_word(fb, params, w).expect("param")
    };
    let (index, base, stride, bind) = (p(fb, 0), p(fb, 1), p(fb, 2), p(fb, 3));
    let length = p(fb, 4);
    let element = match elem {
        Elem::Direct => Some(index),
        Elem::Divided(rate) => Some(divided(fb, index, base, rate).expect("divided")),
        Elem::Constant => None,
    };
    let m = displacement(fb, element.map(|e| (e, stride)), offset).expect("displacement");
    let u64_ = fb
        .module()
        .ty(Type::Int {
            width: 64,
            signed: false,
        })
        .expect("u64");
    let u64_const = |fb: &mut FunctionBuilder<'_>, bits: u64| -> SValue {
        let c = fb
            .module()
            .constant(crate::spirv::ir::Constant::Scalar {
                ty: u64_,
                bits: crate::spirv::ir::ConstBits(bits),
            })
            .expect("u64 constant");
        fb.module().const_value(c).expect("u64 value")
    };
    // The slot's own device address: the buffer's plus the bind offset.
    let data = u64_const(fb, DATA);
    let bind64 = fb.convert(ConvOp::UConvert, bind, u64_).expect("bind");
    let address = fb.binary(BinOp::IAdd, data, bind64).expect("address");
    let read = psb::prepare_at(fb, address, m).expect("read");
    let mem = match checked {
        true => {
            let limit = psb::limit(fb, length, encoding.bytes()).expect("limit");
            let inb = psb::in_buffer(fb, m, (bind, limit)).expect("in buffer");
            let zero = u64_const(fb, ZERO);
            read.mem.outside(inb, zero)
        }
        false => read.mem,
    };
    let read = SourceRead {
        mem: pulled::SourceMem(mem),
        off: read.off,
        inb: None,
    };
    let v = fetch_from(fb, read, encoding, form).expect("fetch");
    let u32_ = ops::ty(fb, u32_scalar()).expect("u32");
    for i in 0..u32::from(form.lanes) {
        let x = if form.lanes == 1 {
            v
        } else {
            fb.composite_extract(v, &[i]).expect("lane")
        };
        let x = match form.held {
            Held::Float(_) => fb.convert(ConvOp::Bitcast, x, u32_).expect("bits"),
            Held::Int { .. } => x,
            Held::Bool => {
                let one = fb.u32_value(1).expect("1");
                let zero = fb.u32_value(0).expect("0");
                fb.select(x, one, zero).expect("bits")
            }
        };
        let w = fb.u32_value(i).expect("k");
        let ptr = views::word_ptr(fb, out, w).expect("ptr");
        fb.store(ptr, x, MemAccess::default()).expect("store");
    }
    f.ret(None).expect("ret");
    let id = f.finish().expect("finish");
    mb.entry(
        ExecModel::GLCompute,
        id,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )
    .expect("entry");
    mb.finalize().expect("finalize")
}

/// Run the module over `data` with parameters `params` (`index`, `base`, `stride`, bind offset;
/// the data's length follows them); the output lanes' bits.
fn run(m: &TypedModule, data: &[u8], params: [u32; 4], lanes: u8) -> Vec<u32> {
    let length = u32::try_from(data.len()).expect("length");
    let buffers = vec![
        Buffer {
            slot: None,
            address: Some(DATA),
            bytes: data.to_vec(),
        },
        Buffer {
            slot: Some(buffer_slot(1)),
            address: None,
            bytes: (params.iter().chain([&length]))
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        },
        Buffer {
            slot: Some(buffer_slot(2)),
            address: None,
            bytes: vec![0; 16],
        },
        Buffer {
            slot: None,
            address: Some(ZERO),
            bytes: vec![0; 16],
        },
    ];
    let res = Resources {
        buffers,
        push: Vec::new(),
        spec: Default::default(),
    };
    let o = interp::run(m, &Config::default(), res).expect("run");
    o.buffers[2]
        .as_chunks::<4>()
        .0
        .iter()
        .take(usize::from(lanes))
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn float(lanes: u8) -> Form {
    Form {
        held: Held::Float(FloatFmt::F32),
        lanes,
    }
}

fn half_form(lanes: u8) -> Form {
    Form {
        held: Held::Float(FloatFmt::Half),
        lanes,
    }
}

fn int(bits: u8, lanes: u8) -> Form {
    Form {
        held: Held::Int {
            bits,
            container: 32,
        },
        lanes,
    }
}

fn bools(lanes: u8) -> Form {
    Form {
        held: Held::Bool,
        lanes,
    }
}

/// The bits a lane of `form` holds for reference component `x`: an `f32` (a `half` rounded as
/// `OpQuantizeToF16` does on the interpreter), or an integer masked to its width.
fn expected_bits(form: Form, x: f64) -> u32 {
    match form.held {
        Held::Float(FloatFmt::Half) => {
            let h = f64_to_f16(x);
            let h = if h & 0x7C00 == 0 { h & 0x8000 } else { h };
            (f16_to_f64(h) as f32).to_bits()
        }
        Held::Float(_) => (x as f32).to_bits(),
        Held::Bool => (x as i64 & 1) as u32,
        _ => (x as u32) & (ops::ones(form.bits()) as u32),
    }
}

fn check_lanes(what: &str, form: Form, got: &[u32], want: [f64; 4]) {
    for (i, g) in got.iter().enumerate() {
        let w = want[i];
        if form.is_float() && w.is_nan() {
            assert!(
                f32::from_bits(*g).is_nan(),
                "{what} lane {i}: {g:#x} is not NaN"
            );
        } else {
            assert_eq!(*g, expected_bits(form, w), "{what} lane {i} (want {w})");
        }
    }
}

/// A deterministic byte pattern.
fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 7) as u8
        })
        .collect()
}

/// Every Metal vertex format decodes exactly as the reference, at an unaligned byte offset
/// (index 3, stride 18, bind offset 5, attribute offset 2: byte 61), into four lanes of its class
/// (the missing components are `(0, 0, 0, 1)`) and into fewer, narrower lanes; an integer one into
/// `bool`s too, each its integer's lowest bit.
#[test]
fn every_format_decodes_exactly_at_an_unaligned_offset() {
    let at = 5 + 3 * 18 + 2;
    for (n, &format) in VertexFormat::ALL.iter().enumerate() {
        if format == VertexFormat::Invalid {
            assert!(encoding(format).is_err());
            continue;
        }
        let e = encoding(format).expect("encoding");
        let data = pattern(96, n as u32 + 1);
        let want = reference(e, &data[at..]);
        let forms = if e.is_float() {
            [float(4), float(2)].to_vec()
        } else {
            [int(32, 4), int(8, 3), bools(4)].to_vec()
        };
        for form in forms {
            let m = module(e, form, Elem::Direct, 2);
            let got = run(&m, &data, [3, 0, 18, 5], form.lanes);
            check_lanes(&format!("{format:?} {form:?}"), form, &got, want);
        }
    }
}

/// A float format into a `half` parameter rounds (except a `half` format, which is exact).
#[test]
fn a_half_parameter_rounds_float_formats() {
    let mut data = vec![0u8; 32];
    // float2 (1/3, 65504.5), half2 (a denormal, -2), uchar4n (1, 128, 255, 7).
    data[0..4].copy_from_slice(&(1.0f32 / 3.0).to_bits().to_le_bytes());
    data[4..8].copy_from_slice(&65504.5f32.to_bits().to_le_bytes());
    data[8..10].copy_from_slice(&0x0001u16.to_le_bytes());
    data[10..12].copy_from_slice(&0xC000u16.to_le_bytes());
    data[12..16].copy_from_slice(&[1, 128, 255, 7]);
    for (format, at) in [
        (VertexFormat::Float2, 0usize),
        (VertexFormat::Half2, 8),
        (VertexFormat::UChar4Normalized, 12),
    ] {
        let e = encoding(format).expect("encoding");
        let form = half_form(2);
        let m = module(e, form, Elem::Constant, at as u32);
        let got = run(&m, &data, [0, 0, 0, 0], 2);
        let want = reference(e, &data[at..]);
        if format == VertexFormat::Half2 {
            // Exact, the denormal included.
            assert_eq!(got[0], (f16_to_f64(1) as f32).to_bits());
            assert_eq!(got[1], (-2.0f32).to_bits());
        } else {
            check_lanes(&format!("{format:?}"), form, &got, want);
        }
    }
}

/// An unnormalized 8- or 16-bit integer format read into a float parameter reads each component's
/// integer value, zero- or sign-extended, as a float, and the missing ones as `(0, 0, 0, 1)`; a
/// `half` parameter rounds it to nearest even, 65520 and above to infinity. The rows are Metal's
/// measured ones on an M4 (row `r`'s component `c` the width's value `(r + 3 c) %
/// 8`; 65519 read as 65504, 65520 and 65535 as infinity, 2051 as 2052), through a view, contained
/// or not. A 32-bit format's value converts the same way, which is our reading of a cast that
/// Apple's documentation takes and Metal on an M3 Max refuses.
#[test]
fn integer_formats_read_into_float_parameters_take_their_values() {
    let u8s = [0i64, 1, 2, 127, 128, 200, 254, 255];
    let i8s = [0i64, 1, -1, 127, -128, -2, 100, -100];
    let u16s = [0i64, 1, 2049, 2051, 65504, 65519, 65520, 65535];
    let i16s = [0i64, -1, 32767, -32768, 2049, -2051, 1000, -1000];
    let u32s = [0i64, 1, 65520, 1 << 24, 2051, 0x8000_0000, 0xffff_ff00, 255];
    let i32s = [
        0i64,
        -1,
        i64::from(i32::MIN),
        65519,
        -2051,
        1 << 24,
        -65536,
        7,
    ];
    let mut converted = 0;
    for &format in VertexFormat::ALL {
        let Ok(
            e @ Encoding::Int {
                bits,
                count,
                signed,
                normalized: false,
            },
        ) = encoding(format)
        else {
            continue;
        };
        assert_eq!(
            class_match(e, AttributeClass::Int, 3),
            Ok(ClassMatch::Same),
            "{format:?}"
        );
        assert_eq!(
            class_match(e, AttributeClass::Float, 3),
            Ok(ClassMatch::IntToFloat),
            "{format:?}"
        );
        converted += 1;
        let values = match (bits, signed) {
            (8, false) => u8s,
            (8, true) => i8s,
            (16, false) => u16s,
            (16, true) => i16s,
            (_, false) => u32s,
            (_, true) => i32s,
        };
        let width = usize::from(bits / 8);
        let stride = width * usize::from(count);
        let mut data = Vec::new();
        let mut rows = Vec::new();
        for r in 0..8 {
            let mut want = [0.0, 0.0, 0.0, 1.0];
            for (c, w) in want.iter_mut().enumerate().take(usize::from(count)) {
                let v = values[(r + 3 * c) % 8];
                data.extend_from_slice(&v.to_le_bytes()[..width]);
                *w = v as f64;
            }
            rows.push(want);
        }
        data.resize(data.len() + 16, 0xEE);
        for form in [float(4), half_form(4), float(2)] {
            let m = module(e, form, Elem::Direct, 0);
            for (r, want) in rows.iter().enumerate() {
                let got = run(&m, &data, [r as u32, 0, stride as u32, 0], form.lanes);
                check_lanes(&format!("{format:?} {form:?} row {r}"), form, &got, *want);
            }
        }
    }
    assert_eq!(converted, 24);
    // Metal's half answers, exactly.
    let e = encoding(VertexFormat::UShort4).expect("encoding");
    let data: Vec<u8> = [65519u16, 65520, 2051, 2049]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let m = module(e, half_form(4), Elem::Constant, 0);
    let got = run(&m, &data, [0, 0, 0, 0], 4);
    assert_eq!(
        got,
        [65504.0f32, f32::INFINITY, 2052.0, 2048.0].map(f32::to_bits)
    );
}

/// The element of each step: per vertex (and per instance at rate 1) the index itself; per
/// instance at rate `n` with a nonzero base, `base + (instance - base) / n`; constant, the
/// attribute offset alone whatever the index.
#[test]
fn each_step_fetches_its_element() {
    let data: Vec<u8> = (0..64u32).flat_map(|w| (1000 + w).to_le_bytes()).collect();
    let e = encoding(VertexFormat::UInt).expect("encoding");
    let form = int(32, 1);
    let word = |byte: u32| 1000 + byte / 4;
    // [index, base, stride, bind offset], attribute offset, expected byte.
    let direct = module(e, form, Elem::Direct, 4);
    assert_eq!(
        run(&direct, &data, [5, 0, 12, 8], 1),
        [word(8 + 5 * 12 + 4)]
    );
    assert_eq!(run(&direct, &data, [0, 7, 12, 0], 1), [word(4)]);
    for (rate, instance, base, element) in [
        (3u32, 9u32, 2u32, 4u32),
        (3, 2, 2, 2),
        (3, 4, 2, 2),
        (3, 5, 2, 3),
        (2, 7, 0, 3),
        (4, 13, 1, 4),
    ] {
        let m = module(e, form, Elem::Divided(rate), 0);
        assert_eq!(
            run(&m, &data, [instance, base, 8, 0], 1),
            [word(element * 8)],
            "rate {rate} instance {instance} base {base}"
        );
    }
    let constant = module(e, form, Elem::Constant, 20);
    for index in [0, 3, 1000] {
        assert_eq!(run(&constant, &data, [index, 5, 8, 4], 1), [word(24)]);
    }
}

/// An element past the end of the bound range is read at offset 0 and yields zero bytes, so the
/// decoded value is `(0, 0, 0, 1)`-filled zero, never a trap or other memory; offsets that wrap
/// `u32` are contained too.
#[test]
fn an_out_of_bounds_element_reads_zero() {
    let data = pattern(32, 9);
    let e = encoding(VertexFormat::Float3).expect("encoding");
    let form = float(4);
    let m = module(e, form, Elem::Direct, 0);
    let zero = reference(e, &[0; 12]);
    for (index, stride, bind) in [
        (2u32, 12u32, 0u32),
        (1, 21, 0),
        (0, 0, 21),
        (0x1555_5556, 12, 0),
        (1, 0xFFFF_FFF8, 0),
    ] {
        let got = run(&m, &data, [index, 0, stride, bind], 4);
        let at = bind.wrapping_add(index.wrapping_mul(stride)) as usize;
        let want = if at <= 32 - 12 {
            reference(e, &data[at..])
        } else {
            zero
        };
        check_lanes(&format!("{index} {stride} {bind}"), form, &got, want);
    }
    // The last in-bounds element.
    let got = run(&m, &data, [1, 0, 20, 0], 4);
    check_lanes("last", form, &got, reference(e, &data[20..]));
}

/// Through the device address every format decodes as the reference at an unaligned bind offset
/// and element, unchecked and checked, the displacement starting at the bind offset.
#[test]
fn every_format_decodes_through_a_device_address() {
    let (bind, at) = (5u32, 5 + 3 * 18 + 2);
    for (n, &format) in VertexFormat::ALL.iter().enumerate() {
        let Ok(e) = encoding(format) else { continue };
        let data = pattern(96, n as u32 + 101);
        let want = reference(e, &data[at..]);
        let form = if e.is_float() { float(4) } else { int(32, 4) };
        for checked in [false, true] {
            let m = module_from(checked, e, form, Elem::Direct, 2);
            let got = run(&m, &data, [3, 0, 18, bind], form.lanes);
            check_lanes(&format!("{format:?} checked={checked}"), form, &got, want);
        }
    }
}

/// A checked read past the buffer from a bind offset inside it reads the zero range and yields
/// zero, including a displacement that wraps `u32` and one starting inside the buffer's last
/// bytes.
#[test]
fn an_out_of_bounds_device_address_read_is_zero() {
    let data = pattern(40, 17);
    let e = encoding(VertexFormat::Float3).expect("encoding");
    let form = float(4);
    let m = module(e, form, Elem::Direct, 0);
    let zero = reference(e, &[0; 12]);
    for (index, stride, bind) in [
        (2u32, 12u32, 8u32),
        (1, 21, 8),
        (0, 0, 29),
        (0x1555_5556, 12, 0),
        (1, 0xFFFF_FFF8, 0),
    ] {
        let got = run(&m, &data, [index, 0, stride, bind], 4);
        let at = u64::from(bind) + u64::from(index.wrapping_mul(stride));
        let want = if at + 12 <= 40 {
            reference(e, &data[at as usize..])
        } else {
            zero
        };
        check_lanes(&format!("{index} {stride} {bind}"), form, &got, want);
    }
    let got = run(&m, &data, [2, 0, 12, 4], 4);
    check_lanes("last", form, &got, reference(e, &data[28..]));
}

/// The encodings' sizes and classes agree with the Vulkan formats the fixed-function path maps
/// the same Metal formats to.
#[test]
fn encodings_agree_with_the_vulkan_vertex_formats() {
    for &format in VertexFormat::ALL {
        let Ok(e) = encoding(format) else { continue };
        let vk = crate::metal::vertex::vk_vertex_format(format).expect("vk format");
        let name = vk.name().expect("name");
        assert_eq!(
            e.is_float(),
            !(name.ends_with("_UINT") || name.ends_with("_SINT")),
            "{format:?} {name}"
        );
        let letters = name
            .trim_start_matches("VK_FORMAT_")
            .split('_')
            .next()
            .expect("components")
            .chars()
            .filter(|c| matches!(c, 'R' | 'G' | 'B' | 'A'))
            .count();
        assert_eq!(usize::from(e.components()), letters, "{format:?} {name}");
        let bits: u32 = name
            .trim_start_matches("VK_FORMAT_")
            .split('_')
            .next()
            .expect("components")
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|d| d.parse::<u32>().ok())
            .sum();
        assert_eq!(e.bytes() * 8, bits, "{format:?} {name}");
    }
}

/// The opcode of every instruction in a module's words, and how many are a `Fma`.
fn opcodes(m: TypedModule) -> (Vec<u32>, usize) {
    let words = crate::spirv::serialize::serialize(m)
        .expect("serialize")
        .words;
    let mut at = 5;
    let (mut ops, mut fmas) = (Vec::new(), 0);
    while let Some(w) = words.get(at) {
        ops.push(w & 0xFFFF);
        fmas += usize::from(
            w & 0xFFFF == crate::spv::Op::ExtInst as u32
                && words.get(at + 4) == Some(&(crate::spv::GlslStd450Op::Fma as u32)),
        );
        at += (w >> 16).max(1) as usize;
    }
    (ops, fmas)
}

/// The normalized encodings: integer fields over `2^b - 1` (or `2^(b-1) - 1`).
fn normalized_encodings() -> Vec<(VertexFormat, Encoding)> {
    VertexFormat::ALL
        .iter()
        .filter_map(|&f| Some((f, encoding(f).ok()?)))
        .filter(|(_, e)| {
            matches!(
                e,
                Encoding::Int {
                    normalized: true,
                    ..
                } | Encoding::Bgra8Unorm
                    | Encoding::Rgb10A2 { .. }
            )
        })
        .collect()
}

/// A normalized decode is the device's product of a multiple of the code ([`multiplier`]) and the
/// reciprocal of that multiple of its maximum: one `OpFMul` a component, with neither an integer
/// division sequence (`OpUDiv`) nor an `OpFDiv`, a `Fma` or an `OpFAdd`.
#[test]
fn a_normalized_decode_is_a_product_by_the_reciprocal() {
    let formats = normalized_encodings();
    assert_eq!(formats.len(), 19, "{formats:?}");
    for (format, e) in formats {
        let m = module(e, float(4), Elem::Direct, 0);
        let (ops, fmas) = opcodes(m);
        assert!(ops.contains(&(crate::spv::Op::FMul as u32)), "{format:?}");
        assert_eq!(fmas, 0, "{format:?}");
        for op in [
            crate::spv::Op::UDiv,
            crate::spv::Op::FDiv,
            crate::spv::Op::FAdd,
        ] {
            assert!(
                !ops.contains(&(op as u32)),
                "{format:?} decodes with {op:?}"
            );
        }
    }
}

/// `c / d` correctly rounded to `f32` (`f64` holds the quotient to 53 bits, so its rounding to
/// `f32` is the correctly rounded one), signed codes clamped to `-1`: Metal's fetch.
fn exact_quotient(c: i64, d: u32) -> f64 {
    f64::from(((c as f64 / f64::from(d)).max(-1.0)) as f32)
}

/// The `f32` product of code `c` and the reciprocal of `d`, `float(c) · float(1 / d)`, rounded once,
/// clamped to `-1`.
fn product(c: i64, d: u32) -> f64 {
    f64::from(((c as f32) * (1.0 / d as f32)).max(-1.0))
}

/// Every code of a normalized field of `bits` bits, and its largest.
fn codes(bits: u8, signed: bool) -> (std::ops::RangeInclusive<i64>, u32) {
    match signed {
        true => {
            let d = (1u32 << (bits - 1)) - 1;
            (-i64::from(d) - 1..=i64::from(d), d)
        }
        false => {
            let d = (1u32 << bits) - 1;
            (0..=i64::from(d), d)
        }
    }
}

/// The decode's `f32` of code `c` of a field of `bits` bits: [`product`] of `m · c` and `m · d`, `m` the
/// field's [`multiplier`].
fn decoded(c: i64, bits: u8, signed: bool) -> f64 {
    let m = multiplier(bits, signed);
    product(i64::from(m) * c, m * codes(bits, signed).1)
}

/// The one product of each field that has a [`multiplier`] is the correctly rounded quotient at
/// every code, whether a device answers it as a product or as a multiply-add of zero, where the
/// product by the maximum's reciprocal misses some codes. The converted `m · c` is exact, and the
/// constant lies nearer to `1 / (m · d)`, relatively, than any quotient lies to a midpoint between two
/// `f32`s: the table of [`multiplier`]'s doc, whose bounds these are.
#[test]
fn one_product_gives_every_code_of_a_field_with_a_multiplier_its_quotient() {
    for (bits, signed, missed, error, midpoint) in [
        (8, false, 126, -40, -32),
        (8, true, 16, -35, -32),
        (10, false, 24, -40, -35),
        (16, true, 1536, -45, -41),
    ] {
        let what = format!("{bits} bits, signed {signed}");
        let (all, d) = codes(bits, signed);
        let m = multiplier(bits, signed);
        assert!(m > 1 && m * (d + 1) < 1 << 24, "{what}");
        let r = 1.0 / (m * d) as f32;
        // `r` and `m · d` have 24 bits each, so their product is exact in an `f64`.
        let off = (f64::from(r) * f64::from(m * d) - 1.0).abs();
        assert!(off < 1.01 * 2f64.powi(error), "{what}: off by {off:e}");
        let mut misses = 0;
        for c in all {
            let want = exact_quotient(c, d);
            let n = i64::from(m) * c;
            assert_eq!(n as f32 as i64, n, "{what}: {c}");
            assert_eq!(decoded(c, bits, signed), want, "{what}: {c}");
            let fused = (n as f32).mul_add(r, 0.0).max(-1.0);
            assert_eq!(f64::from(fused), want, "{what}: {c}");
            misses += usize::from(product(c, d) != want);
            // How far the quotient lies from the nearer midpoint beside its `f32`, which an `f64`
            // tells: its error is within `2^-53`.
            let q = c.unsigned_abs() as f64 / f64::from(d);
            if c == 0 || q >= 1.0 {
                continue;
            }
            let q32 = q as f32;
            let below = f64::from(f32::from_bits(q32.to_bits() - 1));
            let above = f64::from(f32::from_bits(q32.to_bits() + 1));
            let q32 = f64::from(q32);
            let nearest = (q - (q32 + below) / 2.0)
                .abs()
                .min((q - (q32 + above) / 2.0).abs());
            assert!(
                nearest / q > 0.99 * 2f64.powi(midpoint),
                "{what}: {c} lies {:e} from a midpoint",
                nearest / q
            );
        }
        assert_eq!(misses, missed, "{what}");
    }
}

/// The unsigned 10-bit field's constant is `2^-20 + 2^-40`. The sum of a code's products with two
/// parts of `1 / 1023`, the first of 14 significant bits so that its product is exact, is the
/// quotient too where the device keeps the two products, fused with the sum or not; where it joins
/// them into one, by the parts' sum, the 24 codes the reciprocal product misses are missed, code 17
/// as Intel's Windows driver for the UHD Graphics 630 (101.2140) answered it, under `NoContraction`
/// on both.
#[test]
fn two_products_joined_miss_the_codes_one_product_gives_their_quotient() {
    let r = 1.0f32 / (multiplier(10, false) * 1023) as f32;
    assert_eq!(f64::from(r), 2f64.powi(-20) + 2f64.powi(-40));
    let reciprocal = 1.0 / 1023.0f64;
    let hi = f32::from_bits((reciprocal as f32).to_bits() & !0x3FF);
    let lo = (reciprocal - f64::from(hi)) as f32;
    let mut missed = Vec::new();
    for c in 0..=1023u16 {
        let want = exact_quotient(i64::from(c), 1023);
        let n = f32::from(c);
        assert_eq!(f64::from(n * hi + n * lo), want, "{c}");
        assert_eq!(f64::from(n.mul_add(hi, n * lo)), want, "{c}");
        if f64::from(n * (hi + lo)) != want {
            missed.push(c);
        }
    }
    let product_misses =
        |&c: &u16| product(i64::from(c), 1023) != exact_quotient(i64::from(c), 1023);
    assert_eq!(
        missed,
        (0..=1023).filter(product_misses).collect::<Vec<_>>()
    );
    assert_eq!((missed.len(), missed[0]), (24, 17));
    assert_eq!((17.0 * (hi + lo)).to_bits(), 1_015_554_568);
}

/// Every byte decodes as UNORM8 / SNORM8 (and BGRA8's reordered UNORM8) to Metal's correctly rounded
/// quotient, and so does every 16-bit signed code the reciprocal product misses, with the four
/// at the ends of the range. An unsigned 16-bit code decodes to the reciprocal product, one ulp low
/// at 512 codes, all of them here.
#[test]
fn every_byte_and_the_hard_16_bit_codes_decode_to_their_quotients() {
    let bytes: Vec<i64> = (0..=255).collect();
    // The codes the reciprocal product misses, and the range's ends, in whole elements.
    let hard = |signed: bool| -> Vec<i64> {
        let (all, d) = codes(16, signed);
        let (first, last) = (*all.start(), *all.end());
        let mut v: Vec<i64> = all
            .filter(|&c| product(c, d) != exact_quotient(c, d))
            .chain([first, first + 1, last - 1, last])
            .collect();
        v.sort_unstable();
        v.dedup();
        v.resize(v.len().next_multiple_of(4), 0);
        v
    };
    let (shorts, ushorts) = (hard(true), hard(false));
    assert_eq!((shorts.len(), ushorts.len()), (1540, 516));
    for (format, bits, signed, order, all) in [
        (
            VertexFormat::UChar4Normalized,
            8u8,
            false,
            [0, 1, 2, 3],
            &bytes,
        ),
        (VertexFormat::Char4Normalized, 8, true, [0, 1, 2, 3], &bytes),
        (
            VertexFormat::UChar4NormalizedBGRA,
            8,
            false,
            [2, 1, 0, 3],
            &bytes,
        ),
        (
            VertexFormat::Short4Normalized,
            16,
            true,
            [0, 1, 2, 3],
            &shorts,
        ),
        (
            VertexFormat::UShort4Normalized,
            16,
            false,
            [0, 1, 2, 3],
            &ushorts,
        ),
    ] {
        let e = encoding(format).expect("encoding");
        let width = usize::from(bits / 8);
        let data: Vec<u8> = all
            .iter()
            .flat_map(|c| c.to_le_bytes()[..width].to_vec())
            .collect();
        let m = module(e, float(4), Elem::Direct, 0);
        for (i, element) in all.chunks(4).enumerate() {
            let stride = 4 * width;
            let got = run(&m, &data, [i as u32, 0, stride as u32, 0], 4);
            let want = order.map(|k: usize| {
                let c = match (bits, signed) {
                    (8, true) => i64::from(element[k] as u8 as i8),
                    _ => element[k],
                };
                let d = codes(bits, signed).1;
                match (bits, signed) {
                    (16, false) => product(c, d),
                    _ => exact_quotient(c, d),
                }
            });
            assert_eq!(want, reference(e, &data[stride * i..]), "{format:?}");
            check_lanes(&format!("{format:?} element {i}"), float(4), &got, want);
        }
    }
}

/// Every 10-bit and 2-bit code of the packed 10:10:10:2 formats decodes to Metal's value: a signed
/// 10-bit field to the reciprocal product, which Metal computes so (an ULP toward zero of the
/// quotient at 96 of the 1,024 codes), an unsigned one to the correctly rounded quotient, which the
/// reciprocal product misses at 24 codes (one ulp low), and a 2-bit field to its product, exact at
/// every code.
#[test]
fn every_ten_and_two_bit_code_decodes_as_metal_s() {
    let n = 1024u32.div_ceil(3);
    let words: Vec<u32> = (0..n)
        .map(|i| {
            let code = |k: u32| (3 * i + k) % 1024;
            code(0) | (code(1) << 10) | (code(2) << 20) | (i << 30)
        })
        .collect();
    let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for (format, signed) in [
        (VertexFormat::UInt1010102Normalized, false),
        (VertexFormat::Int1010102Normalized, true),
    ] {
        let e = encoding(format).expect("encoding");
        let m = module(e, float(4), Elem::Direct, 0);
        for (i, w) in words.iter().enumerate() {
            let got = run(&m, &data, [i as u32, 0, 4, 0], 4);
            let want = [(0, 10u32), (10, 10), (20, 10), (30, 2)].map(|(at, bits)| {
                let c = (w >> at) & ((1 << bits) - 1);
                if signed {
                    let s = 32 - bits;
                    product(i64::from(((c << s) as i32) >> s), (1 << (bits - 1)) - 1)
                } else {
                    exact_quotient(i64::from(c), (1 << bits) - 1)
                }
            });
            assert_eq!(want, reference(e, &data[4 * i..]), "{format:?}");
            check_lanes(&format!("{format:?} element {i}"), float(4), &got, want);
        }
    }
    let off = |codes: std::ops::RangeInclusive<i64>, d: u32| {
        codes
            .filter(|&c| product(c, d) != exact_quotient(c, d))
            .count()
    };
    assert_eq!(
        [
            off(0..=1023, 1023),
            off(-512..=511, 511),
            off(0..=3, 3),
            off(-2..=1, 1)
        ],
        [24, 96, 0, 0]
    );
}

/// `decode_notes` records `DeviceVertexConversion` for exactly the reads whose product misses
/// Metal's fetch at some code, over every code of every normalized format's fields: into a
/// `float`, the four unsigned 16-bit formats, at 512 codes; into a `half`, the eight 16-bit ones, at
/// codes 65455 and 65519 unsigned and -32759 and 32759 signed (Metal rounds the quotient once to
/// `half`).
#[test]
fn the_conversion_note_marks_the_reads_whose_product_misses_metal_s() {
    let fields = |e: Encoding| -> Vec<(u8, bool)> {
        match e {
            Encoding::Int { bits, signed, .. } => vec![(bits, signed)],
            Encoding::Bgra8Unorm => vec![(8, false)],
            Encoding::Rgb10A2 { signed } => vec![(10, signed), (2, signed)],
            _ => unreachable!("{e:?} is not normalized"),
        }
    };
    let half = |x: f64| f16_to_f64(f64_to_f16(x));
    let mut noted = [0, 0];
    for (format, e) in normalized_encodings() {
        let mut misses = [Vec::new(), Vec::new()];
        for (bits, signed) in fields(e) {
            let (all, d) = codes(bits, signed);
            for c in all {
                let ours = decoded(c, bits, signed);
                // Metal's `float`: the quotient, but a signed 10-bit field's product.
                let metal = match e == (Encoding::Rgb10A2 { signed: true }) && bits == 10 {
                    true => product(c, d),
                    false => exact_quotient(c, d),
                };
                if ours != metal {
                    misses[0].push(c);
                }
                // Metal's `half`: the quotient rounded once.
                if half(ours) != half((c as f64 / f64::from(d)).max(-1.0)) {
                    misses[1].push(c);
                }
            }
        }
        for (i, form) in [float(4), half_form(4)].into_iter().enumerate() {
            let differs = product_differs(e, form);
            assert_eq!(differs, !misses[i].is_empty(), "{format:?} {form:?}");
            noted[i] += usize::from(differs);
        }
        if let Encoding::Int {
            bits: 16, signed, ..
        } = e
        {
            let half_codes = match signed {
                true => vec![-32759, 32759],
                false => vec![65455, 65519],
            };
            assert_eq!(misses[1], half_codes, "{format:?}");
            assert_eq!(misses[0].len(), if signed { 0 } else { 512 }, "{format:?}");
        }
    }
    assert_eq!(noted, [4, 8]);
}

/// A `half` field's widening to a `float` or `half` parameter, and a `FloatRG11B10` field's (a
/// half's bits with the mantissa's low bits zero), is the device's widening of its bits
/// (`narrow::from_bits`): a NaN field reads as a NaN whose bits are the device's (here the
/// interpreter's canonical NaN; `PrecisionNote::NativeNanEncoding` and, into a `float`,
/// `DeviceNanEncoding`, where Metal answers `0x7FC00000`), an infinity and a finite value as
/// themselves. Every finite, zero, subnormal and infinite code is bit-exact, which
/// `every_format_decodes_exactly` holds.
#[test]
fn a_narrow_floats_widening_carries_the_fields_nan_bits() {
    /// The `f32` bits of a `half` whose exponent field is all ones, by the IEEE widening: the
    /// sign, an all-ones `f32` exponent, and the 10-bit mantissa in the top of the 23-bit one.
    fn widened(h: u16) -> u32 {
        (u32::from(h) & 0x8000) << 16 | 0x7F80_0000 | (u32::from(h) & 0x3FF) << 13
    }
    /// Whether `got` is `want`'s widening: the same bits, or for a NaN any NaN.
    fn widens(got: &[u32], want: &[u32]) -> bool {
        let nan = |w: u32| f32::from_bits(w).is_nan();
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(g, w)| g == w || (nan(*g) && nan(*w)))
    }
    // half4: a quiet payload NaN, its negative, a signalling NaN, and +inf.
    let halves = [0x7E01u16, 0xFE01, 0x7C01, 0x7C00];
    let mut data = vec![0u8; 32];
    for (i, h) in halves.iter().enumerate() {
        data[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
    }
    // The `FloatRG11B10` word whose three fields each hold an all-ones exponent and a non-zero
    // mantissa: two 11-bit fields of six mantissa bits and a 10-bit one of five.
    let rg11b10 = 0x7FFu32 | 0x7FF << 11 | 0x3FF << 22;
    data[8..12].copy_from_slice(&rg11b10.to_le_bytes());
    let e = encoding(VertexFormat::Half4).expect("encoding");
    let m = module(e, float(4), Elem::Constant, 0);
    let got = run(&m, &data, [0, 0, 0, 0], 4);
    let want = halves.map(widened);
    assert!(widens(&got, &want), "Half4 into float4: {got:x?}");
    // The same codes into a `half` parameter, held widened.
    let m = module(e, half_form(4), Elem::Constant, 0);
    let got = run(&m, &data, [0, 0, 0, 0], 4);
    assert!(widens(&got, &want), "Half4 into half4: {got:x?}");
    let e = encoding(VertexFormat::FloatRG11B10).expect("encoding");
    let m = module(e, float(4), Elem::Constant, 8);
    let got = run(&m, &data, [0, 0, 0, 0], 4);
    // Each field's mantissa in the top of the `f32` one: six bits, six, then five.
    let want = [0x7FFE_0000, 0x7FFE_0000, 0x7FFC_0000, 1.0f32.to_bits()];
    assert!(widens(&got, &want), "FloatRG11B10 into float4: {got:x?}");
}

/// A float-class format (float, half, normalized, packed) read into an integer attribute is an
/// invalid descriptor naming the attribute, as Metal refuses its pipeline; into a float attribute it
/// is the format's own class.
#[test]
fn a_float_class_format_into_an_integer_attribute_is_an_invalid_descriptor() {
    let refused = Error::InvalidDescriptor(DescriptorError::VertexAttribute { attribute: 3 });
    let mut checked = 0;
    for &format in VertexFormat::ALL {
        let Ok(e) = encoding(format) else {
            continue;
        };
        if !e.is_float() {
            continue;
        }
        assert_eq!(
            class_match(e, AttributeClass::Float, 3),
            Ok(ClassMatch::Same),
            "{format:?}"
        );
        assert_eq!(
            class_match(e, AttributeClass::Int, 3),
            Err(refused.clone()),
            "{format:?}"
        );
        checked += 1;
    }
    assert!(checked > 20, "{checked}");
}
