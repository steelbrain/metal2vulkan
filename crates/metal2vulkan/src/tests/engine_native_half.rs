//! Native half rounding: a `half` result the module computes in `float` rounds through the device's
//! conversion and its widening under the float controls that make it Metal's
//! (`QuantizeForm::Controlled`), else through that conversion as it is where the profile has
//! `shaderFloat16` (`QuantizeForm::Converted`), recording `PrecisionNote::NativeHalfConversion`,
//! else through the device's quantize alone (`QuantizeForm::Device`), recording
//! `NativeHalfQuantize` on every such profile. A `half` read from memory is the device's widening
//! on every profile: its conversion where the module holds 16-bit floats, `UnpackHalf2x16`
//! elsewhere.
//!
//! The kernels read two `float`s from buffer 0 and store one result after them: a `half` sum of the
//! two narrowed, and the first narrowed alone; and, under the float controls, a `float` sum,
//! product and fused multiply-add of the two rounded to `half`, which a driver may fuse into the
//! narrowing (RADV's does).

use std::collections::BTreeSet;

use crate::air::{self, SpecRequest};
use crate::device::requirements::VkProperty;
use crate::device::DeviceProfile;
use crate::lower::arith::narrow::{
    controlled_modes, half_controls, half_in_16_bits, native_rounding, quantize_form,
};
use crate::lower::emit::emit_module;
use crate::lower::select::{select, LowerInputs};
use crate::lower::simd::WidestPin;
use crate::memory::plan::analyze_memory;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, compile_kept, description, device_nan_bits, link_and_validate, llvm_assemble_text,
    meter, profile, typed_module,
};
use crate::pipeline::PrecisionNote;
use crate::spirv::builder::QuantizeForm;
use crate::spirv::ids::{ConstId, Value};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::ir::GlslOp;
use crate::spirv::ir::{
    BinOp, ConstKind, Constant, Contraction, ConvOp, Inst, Type, TypedModule, ValueOrigin,
};
use crate::spirv::testing::committed_profiles;

/// The kernels: a name and the body defining `%r` from `%a` and `%b`.
const KERNELS: [(&str, &str); 2] = [
    (
        "half_sum",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hs = fadd half %ha, %hb\n  %r = fpext half %hs to float\n",
    ),
    (
        "half_narrow",
        "  %ha = fptrunc float %a to half\n  %r = fpext half %ha to float\n",
    ),
];

/// The module of every kernel.
fn module() -> String {
    module_of(&KERNELS)
}

/// The module of `kernels`.
fn module_of(kernels: &[(&str, &str)]) -> String {
    let mut s = String::from(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n",
    );
    for (name, body) in kernels {
        s.push_str(&format!(
            "define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0) {{\nentry:\n  %p1 = getelementptr inbounds float, ptr addrspace(1) %0, i64 1\n  %p2 = getelementptr inbounds float, ptr addrspace(1) %0, i64 2\n  %a = load float, ptr addrspace(1) %0, align 4\n  %b = load float, ptr addrspace(1) %p1, align 4\n{body}  store float %r, ptr addrspace(1) %p2, align 4\n  ret void\n}}\n\n"
        ));
    }
    let refs: Vec<String> = (0..kernels.len()).map(|i| format!("!{}", 20 + i)).collect();
    s.push_str("declare float @air.fma.f32(float, float, float)\n\n");
    s.push_str(&format!(
        "!llvm.module.flags = !{{!0}}\n!air.kernel = !{{{}}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\n",
        refs.join(", ")
    ));
    s.push_str("!0 = !{i32 7, !\"air.max_device_buffers\", i32 31}\n!10 = !{}\n!11 = !{!12}\n!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"io\"}\n!17 = !{i32 2, i32 8, i32 0}\n!18 = !{!\"Metal\", i32 4, i32 0, i32 0}\n");
    for (i, (name, _)) in kernels.iter().enumerate() {
        s.push_str(&format!("!{} = !{{ptr @{name}, !10, !11}}\n", 20 + i));
    }
    s
}

/// The module's bitcode.
fn bitcode() -> Vec<u8> {
    llvm_assemble_text(&module())
}

/// `entry` on `p` on the interpreter (whose conversion and quantize round to nearest even) with
/// inputs `x`: the stored result.
fn interpret(bitcode: &[u8], entry: &str, p: &DeviceProfile, x: [f32; 2]) -> f32 {
    let bytes = [x[0], x[1], 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let b = interpret_bytes(bitcode, entry, p, bytes);
    f32::from_le_bytes([b[8], b[9], b[10], b[11]])
}

/// `entry` on `p` on the interpreter with buffer 0 holding `bytes`: the buffer after the run.
fn interpret_bytes(bitcode: &[u8], entry: &str, p: &DeviceProfile, bytes: Vec<u8>) -> Vec<u8> {
    let mut m = meter();
    let decoded = air::decode(bitcode, &mut m).expect("decode");
    let req = SpecRequest {
        call_stack_depth: 1,
        entry: entry.to_owned(),
        ..SpecRequest::default()
    };
    let spec = air::specialize(decoded, &req, &mut m).expect("specialize");
    let memory = analyze_memory(&spec, p, &mut m).expect("memory");
    let plan = select(
        &spec,
        &memory,
        p,
        (&LowerInputs::new(), &BTreeSet::new(), WidestPin::Weighed),
        &mut m,
    )
    .expect("select");
    let mut module = emit_module(&spec, &plan, &mut m).expect("emit").module;
    module.rederive().expect("the module's records");
    let res = Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes,
        }],
        push: vec![0; plan.push.push_range.map_or(4, |(_, end)| end as usize)],
        spec: Default::default(),
    };
    let res = super::identity_harness::bind(&module, res, &Default::default());
    let mut out = run(&module, &Config::default(), res)
        .unwrap_or_else(|e| panic!("{entry}: interpreter: {e}"));
    out.buffers.swap_remove(0)
}

/// The form a profile's `half` roundings take: the controlled conversion where the profile has
/// `shaderFloat16` and its float controls, else the conversion with `shaderFloat16`, else the
/// quantize.
fn expected(p: &DeviceProfile) -> QuantizeForm {
    let float16 = p.fields().leaf.float16;
    if float16 && half_controls(p) {
        QuantizeForm::Controlled
    } else if float16 {
        QuantizeForm::Converted
    } else {
        QuantizeForm::Device
    }
}

/// Every committed profile rounds by the device's own form: the controlled conversion with no
/// note, the conversion noted `NativeHalfConversion`, and the quantize noted `NativeHalfQuantize`.
#[test]
fn half_rounding_is_the_devices_on_every_profile() {
    let profiles = committed_profiles().expect("profiles");
    let mut kinds = [0usize; 2];
    for (stem, p) in &profiles {
        let form = quantize_form(p);
        assert_eq!(form, expected(p), "{stem}");
        let note = native_rounding(form);
        let want = match form {
            QuantizeForm::Controlled => None,
            QuantizeForm::Converted => Some(PrecisionNote::NativeHalfConversion),
            QuantizeForm::Device => Some(PrecisionNote::NativeHalfQuantize),
            QuantizeForm::Integer => panic!("{stem}: no committed profile states the fault"),
        };
        assert_eq!(note, want, "{stem}");
        match note {
            Some(PrecisionNote::NativeHalfConversion) => kinds[0] += 1,
            Some(PrecisionNote::NativeHalfQuantize) => kinds[1] += 1,
            Some(other) => panic!("{stem}: {other:?}"),
            None => {}
        }
    }
    assert!(
        kinds[0] > 0 && kinds[1] > 0,
        "profiles with each native form: {kinds:?}"
    );
}

/// On MoltenVK (`shaderFloat16`, its float controls not independent) the sum is the device's 16-bit
/// `OpFAdd` and the narrowing widened back its conversion pair, each recording
/// `NativeHalfConversion`; on a profile without `shaderFloat16`
/// it quantizes and records `NativeHalfQuantize`; RADV and lavapipe (the 16-bit controls, lavapipe's
/// without `DenormPreserve`) take the controlled conversion and hold `half` at 16 bits under those
/// controls: the sum, the device's 16-bit `OpFAdd`, which a driver's compiler may compute in
/// `float` and leave unrounded, and the narrowing widened back, a conversion pair a driver's
/// compiler may fold, each record `NativeHalfConversion`.
/// Each passes L3. On the interpreter,
/// whose conversion and quantize round to nearest even, the native modules answer Metal's
/// `half(float)`, but for the quantize's zero below the smallest normal half.
#[test]
fn native_half_rounding_records_its_kind() {
    let bc = bitcode();
    let natives = [
        PrecisionNote::NativeHalfConversion,
        PrecisionNote::NativeHalfQuantize,
    ];
    // Each profile and its note for each of the kernels, in their order.
    let cases: [(&str, [Option<PrecisionNote>; 2]); 4] = [
        ("lavapipe", [Some(natives[0]); 2]),
        ("runtime-floor", [Some(natives[1]); 2]),
        ("moltenvk-m3", [Some(natives[0]); 2]),
        ("amd-780m-radv", [Some(natives[0]); 2]),
    ];
    for (stem, notes) in cases {
        let p = profile(stem).expect("profile");
        for ((name, _), note) in KERNELS.iter().zip(notes) {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let noted: Vec<_> = natives.iter().filter(|n| a.precision.contains(n)).collect();
            assert_eq!(noted, note.iter().collect::<Vec<_>>(), "{what}");
        }
    }
    // Metal's `half(float)` on the interpreter's nearest-even conversion and quantize: a tie to
    // even, the largest half below 65520 and infinity from it; a half denormal the conversion's,
    // and the quantize's zero (the device's, `NativeHalfQuantize`).
    for (stem, keeps) in [("lavapipe", true), ("runtime-floor", false)] {
        let p = profile(stem).expect("profile");
        let run = |name: &str, x: [f32; 2]| interpret(&bc, name, &p, x);
        let tie = 1.0 + 2f32.powi(-11);
        assert_eq!(run("half_narrow", [tie, 0.0]), 1.0, "{stem}: a tie to even");
        assert_eq!(run("half_narrow", [65519.0, 0.0]), 65504.0, "{stem}");
        assert_eq!(run("half_narrow", [65520.0, 0.0]), f32::INFINITY, "{stem}");
        let denormal = 3.0 * 2f32.powi(-24);
        assert_eq!(
            run("half_narrow", [denormal + 2f32.powi(-27), 0.0]),
            if keeps { denormal } else { 0.0 },
            "{stem}: a half denormal"
        );
        assert_eq!(run("half_sum", [1.0, 2f32.powi(-11)]), 1.0, "{stem}: a sum");
        assert_eq!(run("half_sum", [1.5, 2.25]), 3.75, "{stem}: an exact sum");
    }
}

/// On a profile without `shaderFloat16` (`QuantizeForm::Device`: the floor, SwiftShader, NVIDIA's
/// Pascal) a `half` sum and a narrowing alike take the device's `OpQuantizeToF16` alone, with no
/// denormal arm (no `RoundEven`), and record `NativeHalfQuantize` and require no fact; on the
/// interpreter, whose quantize flushes what is too small for a normal half, a sum or a narrowing
/// below the smallest normal half answers the zero of its sign, where Metal answers the half
/// denormal. A result from the smallest normal half up is the exactly rounded half.
#[test]
fn a_half_below_the_smallest_normal_takes_the_devices_quantize() {
    let bc = bitcode();
    let denormal = 3.0 * 2f32.powi(-24);
    let mut devices = 0;
    for (stem, p) in &committed_profiles().expect("profiles") {
        if quantize_form(p) != QuantizeForm::Device {
            continue;
        }
        devices += 1;
        for (name, _) in &KERNELS {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let r = rounding(&a.module.words);
            assert!(r.quantizes > 0, "{what}: {r:?}");
            assert_eq!(r.round_evens, 0, "{what}: a denormal arm, {r:?}");
            assert!(
                a.precision.contains(&PrecisionNote::NativeHalfQuantize),
                "{what}: {:?}",
                a.precision
            );
        }
        let run = |name: &str, x: [f32; 2]| interpret(&bc, name, p, x);
        // Two normal halves whose difference is the half denormal `3 * 2^-24`.
        let normal = 2f32.powi(-14);
        let sum = run("half_sum", [normal + denormal, -normal]);
        assert_eq!(
            sum.to_bits(),
            0,
            "{stem}: a sum below the smallest normal half"
        );
        let sum = run("half_sum", [-normal - denormal, normal]);
        assert_eq!(sum.to_bits(), (-0.0f32).to_bits(), "{stem}: its sign");
        let narrowed = run("half_narrow", [denormal, 0.0]);
        assert_eq!(
            narrowed.to_bits(),
            0,
            "{stem}: a narrowing below the smallest normal half"
        );
        let narrowed = run("half_narrow", [-denormal, 0.0]);
        assert_eq!(narrowed.to_bits(), (-0.0f32).to_bits(), "{stem}: its sign");
        assert_eq!(
            run("half_sum", [2f32.powi(-13) + 2f32.powi(-23), -normal]),
            2f32.powi(-14) + 2f32.powi(-23),
            "{stem}: a normal sum"
        );
        assert_eq!(
            run("half_narrow", [2f32.powi(-14) + 2f32.powi(-25), 0.0]),
            2f32.powi(-14),
            "{stem}: a normal narrowing's tie to even"
        );
    }
    assert!(devices > 0, "a profile without shaderFloat16");
}

/// Where the description says the device's `OpQuantizeToF16` is unusable, no module holds one: on
/// every committed profile without `shaderFloat16` the kernels round by integer arithmetic
/// (`QuantizeForm::Integer`) and record `NativeNanEncoding` and no `NativeHalfQuantize`, each
/// passes L3, and a `half` below the smallest normal one is Metal's denormal, with its sign. The
/// profile has a fingerprint of its own, so no artifact of the other form is taken for it; where
/// the description says nothing, the fingerprint is that of the fields alone. With `shaderFloat16`
/// the fact changes no module.
#[test]
fn an_unusable_quantize_is_in_no_module() {
    use crate::device::Device;
    let bc = bitcode();
    let denormal = 3.0 * 2f32.powi(-24);
    let normal = 2f32.powi(-14);
    let mut integers = 0;
    for stem in ["nvidia-pascal-linux", "runtime-floor", "lavapipe"] {
        let stated = description(stem).expect("description");
        assert!(!stated.quantize_to_f16_unusable, "{stem}");
        let mut unusable = stated.clone();
        unusable.quantize_to_f16_unusable = true;
        let [plain, faulty] = [stated, unusable]
            .map(|d| Device::from_queries(d).expect("a device").profile().clone());
        assert_eq!(plain.fields(), faulty.fields(), "{stem}");
        assert_ne!(plain.fingerprint(), faulty.fingerprint(), "{stem}");
        let sixteen = quantize_form(&plain).sixteen();
        let form = match sixteen {
            true => quantize_form(&plain),
            false => QuantizeForm::Integer,
        };
        assert_eq!(quantize_form(&faulty), form, "{stem}");
        for (name, _) in &KERNELS {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, &faulty).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, &faulty).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert_eq!(rounding(&a.module.words).quantizes, 0, "{what}");
            let quantize = PrecisionNote::NativeHalfQuantize;
            assert!(!a.precision.contains(&quantize), "{what}");
            let nan = PrecisionNote::NativeNanEncoding;
            assert!(sixteen || a.precision.contains(&nan), "{what}");
            let b = compile(&bc, name, &plain).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(
                a.module.words == b.module.words,
                sixteen,
                "{what}: the text"
            );
            assert_eq!(rounding(&b.module.words).quantizes > 0, !sixteen, "{what}");
        }
        if sixteen {
            continue;
        }
        integers += 1;
        let run = |name: &str, x: [f32; 2]| interpret(&bc, name, &faulty, x).to_bits();
        for s in [1.0f32, -1.0] {
            let want = (s * denormal).to_bits();
            assert_eq!(run("half_narrow", [s * denormal, 0.0]), want, "{stem}");
            let sum = run("half_sum", [s * (normal + denormal), s * -normal]);
            assert_eq!(sum, want, "{stem}: a sum");
            let zero = run("half_narrow", [s * 2f32.powi(-26), 0.0]);
            assert_eq!(zero, (s * 0.0).to_bits(), "{stem}: a zero's sign");
        }
    }
    assert_eq!(integers, 2, "the profiles without shaderFloat16");
}

/// The census holds the integer rounding's words: of a kernel of 48 `half` operations, each
/// rounded, its estimates are together no fewer than the module's words, on a scalar and on a
/// vector, and
/// `narrow::BY_INTEGERS` counts the roundings; without that entry they are fewer. The same kernel
/// by the quantize has no such entry.
#[test]
fn the_census_holds_the_integer_roundings() {
    use crate::device::Device;
    use crate::lower::arith::narrow::BY_INTEGERS;
    let mut kernels = Vec::new();
    for lanes in [1usize, 4] {
        let ty = |t: &str| match lanes {
            1 => t.to_owned(),
            n => format!("<{n} x {t}>"),
        };
        let (h, f) = (ty("half"), ty("float"));
        let mut body = match lanes {
            1 => String::from("  %h0 = fptrunc float %a to half\n"),
            _ => format!(
                "  %i0 = insertelement {f} zeroinitializer, float %a, i32 0\n  %i1 = insertelement {f} %i0, float %b, i32 3\n  %h0 = fptrunc {f} %i1 to {h}\n"
            ),
        };
        for i in 0..48 {
            let op = ["fadd", "fmul"][i % 2];
            body.push_str(&format!("  %h{} = {op} {h} %h{i}, %h0\n", i + 1));
        }
        body.push_str(&match lanes {
            1 => String::from("  %r = fpext half %h48 to float\n"),
            _ => format!("  %e = extractelement {h} %h48, i32 3\n  %r = fpext half %e to float\n"),
        });
        kernels.push((["halves", "halves4"][lanes / 4], body));
    }
    let kernels: Vec<(&str, &str)> = kernels.iter().map(|(n, b)| (*n, b.as_str())).collect();
    let bc = llvm_assemble_text(&module_of(&kernels));
    let plain = description("nvidia-pascal-linux").expect("description");
    let mut unusable = plain.clone();
    unusable.quantize_to_f16_unusable = true;
    for (description, integer) in [(plain, false), (unusable, true)] {
        let device = Device::from_queries(description).expect("a device");
        for (name, _) in &kernels {
            let a =
                compile(&bc, name, device.profile()).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let words = a.module.words.len() as u64;
            let estimate: u64 = a.strategies.entries.values().map(|u| u.words).sum();
            let own = a
                .strategies
                .entries
                .get(BY_INTEGERS)
                .map(|u| (u.uses, u.words));
            assert_eq!(
                own.map(|o| o.0),
                integer.then_some(49),
                "{name}: the roundings"
            );
            let own = own.map_or(0, |o| o.1);
            println!("{name}: {words} words, estimated {estimate}, {own} of them the integers'");
            assert!(
                estimate >= words,
                "{name}: {words} words, estimated {estimate}"
            );
            assert!(
                !integer || estimate - own < words,
                "{name}: {words}, {estimate}, {own}"
            );
        }
    }
}

/// The decode kernels, over one buffer of words: the two `half`s of word 0, the loop's count in
/// word 2, a `half4` in words 4 and 5, and results in words 1, 3 and 6. `@both` decodes the first
/// `half` and the `half4` before its loop, sums the first `n` `half`s in the loop (a decode each
/// trip) and stores the sum to word 1, the first `half` to word 3 and the sum of the `half4`'s
/// lanes to word 6; `@inside` stores the loop's sum alone.
fn decode_module() -> String {
    let mut s = String::from(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n",
    );
    let sum = "  %pn = getelementptr inbounds i32, ptr addrspace(1) %0, i64 2\n  %n = load i32, ptr addrspace(1) %pn, align 4\n  br label %loop\nloop:\n  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]\n  %acc = phi float [ 0.0, %entry ], [ %acc1, %loop ]\n  %iw = zext i32 %i to i64\n  %ph = getelementptr inbounds half, ptr addrspace(1) %0, i64 %iw\n  %h = load half, ptr addrspace(1) %ph, align 2\n  %x = fpext half %h to float\n  %acc1 = fadd float %acc, %x\n  %i1 = add i32 %i, 1\n  %more = icmp ult i32 %i1, %n\n  br i1 %more, label %loop, label %done\ndone:\n  %p1 = getelementptr inbounds float, ptr addrspace(1) %0, i64 1\n  store float %acc1, ptr addrspace(1) %p1, align 4\n";
    s.push_str(&format!(
        "define void @both(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0) {{\nentry:\n  %h0 = load half, ptr addrspace(1) %0, align 2\n  %x0 = fpext half %h0 to float\n  %p4 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 4\n  %hv = load <4 x half>, ptr addrspace(1) %p4, align 8\n  %xv = fpext <4 x half> %hv to <4 x float>\n  %v0 = extractelement <4 x float> %xv, i32 0\n  %v1 = extractelement <4 x float> %xv, i32 1\n  %v2 = extractelement <4 x float> %xv, i32 2\n  %v3 = extractelement <4 x float> %xv, i32 3\n  %s01 = fadd float %v0, %v1\n  %s012 = fadd float %s01, %v2\n  %vs = fadd float %s012, %v3\n{sum}  %p3 = getelementptr inbounds float, ptr addrspace(1) %0, i64 3\n  store float %x0, ptr addrspace(1) %p3, align 4\n  %p6 = getelementptr inbounds float, ptr addrspace(1) %0, i64 6\n  store float %vs, ptr addrspace(1) %p6, align 4\n  ret void\n}}\n\n"
    ));
    s.push_str(&format!(
        "define void @inside(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0) {{\nentry:\n{sum}  ret void\n}}\n\n"
    ));
    s.push_str("!llvm.module.flags = !{!0}\n!air.kernel = !{!20, !21}\n!air.version = !{!17}\n!air.language_version = !{!18}\n\n");
    s.push_str("!0 = !{i32 7, !\"air.max_device_buffers\", i32 31}\n!10 = !{}\n!11 = !{!12}\n!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"io\"}\n!17 = !{i32 2, i32 8, i32 0}\n!18 = !{!\"Metal\", i32 4, i32 0, i32 0}\n!20 = !{ptr @both, !10, !11}\n!21 = !{ptr @inside, !10, !11}\n");
    s
}

/// The `half` decodes of `m` in its functions' blocks: the device's widenings (an `OpFConvert`
/// from 16- to 32-bit floats, or a `GLSL.std.450 UnpackHalf2x16`) and the conversions of a
/// magnitude to `float` an integer decode would take (`OpConvertUToF`, which nothing else in the
/// decode kernels has).
fn decodes(m: &TypedModule) -> (usize, usize) {
    let width = |v: Value| -> Option<u8> {
        let ty = m.value(v).ok()?.ty;
        let ty = match m.types().get(ty).ok()? {
            Type::Vector { elem, .. } => *elem,
            _ => ty,
        };
        match m.types().get(ty).ok()? {
            Type::Float { width } => Some(*width),
            _ => None,
        }
    };
    let (mut device, mut integer) = (0, 0);
    for n in m.blocks().iter().flat_map(|b| b.insts.iter()) {
        match (&n.inst, n.result) {
            (
                Inst::Convert {
                    op: ConvOp::FConvert,
                    a,
                    ..
                },
                Some(r),
            ) if width(*a) == Some(16) && width(r) == Some(32) => device += 1,
            (
                Inst::Glsl {
                    op: GlslOp::UnpackHalf2x16,
                    ..
                },
                _,
            ) => device += 1,
            (
                Inst::Convert {
                    op: ConvOp::ConvertUToF,
                    ..
                },
                _,
            ) => integer += 1,
            _ => {}
        }
    }
    (device, integer)
}

/// A `half` read from memory is the device's widening of its bits on every profile, inside a loop
/// and out, with no integer decode: on MoltenVK (no 16-bit `RoundingModeRTE` or `DenormPreserve` to
/// declare) the module records `NativeNanEncoding`, `NativeHalfConversion` and
/// `DeviceHalfDenormals` (a NaN's bits and, where the device flushes 16-bit denormals, a denormal); on NVIDIA, under the float controls (its driver folds only
/// the conversion's round trip, `narrow::half_controls`), `NativeNanEncoding` alone; on lavapipe,
/// under them without `DenormPreserve` for 16 bits, `NativeNanEncoding` and `DeviceHalfDenormals`
/// (a denormal the device may flush); on the floor (no `shaderFloat16`) it is `UnpackHalf2x16` of each word, recording both
/// notes. A `half4` widens as one vector (two
/// words unpacked and shuffled where the device unpacks). Each module passes L3 and answers the
/// `half`s' values on the interpreter (whose widening is exact).
#[test]
fn a_half_decode_is_the_devices_widening_inside_loops_and_out() {
    let bc = llvm_assemble_text(&decode_module());
    // Word 0: 1.5 (0x3E00) and -2.5 (0xC100); the loop sums both; word 3 takes 1.5.
    // Words 4 and 5: 2.0 (0x4000), 1.0 (0x3C00), 0.5 (0x3800) and 0.25 (0x3400); their sum goes
    // to word 6.
    let input = [
        0x3E00 | (0xC100 << 16),
        0,
        2,
        0,
        0x4000 | (0x3C00 << 16),
        0x3800 | (0x3400 << 16),
        0,
    ];
    let conversion = PrecisionNote::NativeHalfConversion;
    // Each profile, whether its widening is noted `NativeHalfConversion`, whether it unpacks words
    // (no `shaderFloat16`), and whether it is noted `DeviceHalfDenormals` (`shaderFloat16` with
    // no `DenormPreserve` for 16 bits to declare).
    let cases = [
        ("lavapipe", false, false, true),
        ("nvidia-rtx5080-laptop", false, false, false),
        ("moltenvk-m3", true, false, true),
        ("runtime-floor", true, true, false),
    ];
    for (stem, native, unpacks, flushes) in cases {
        let p = profile(stem).expect("profile");
        for (entry, both) in [("both", true), ("inside", false)] {
            let what = format!("{entry} on {stem}");
            let (a, plan, kept) =
                compile_kept(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert!(!kept.loops().is_empty(), "{what}: the loop");
            // The loop's `half`, and before it the first `half` and the `half4`, which the unpack
            // reads as its two words.
            let reads = match (both, unpacks) {
                (false, _) => 1,
                (true, false) => 3,
                (true, true) => 4,
            };
            let (device, integer) = decodes(&kept);
            assert_eq!((device, integer), (reads, 0), "{what}: the decodes");
            assert!(device_nan_bits(&a), "{what}: {:?}", a.precision);
            assert_eq!(
                a.precision.contains(&conversion),
                native,
                "{what}: {:?}",
                a.precision
            );
            assert_eq!(
                a.precision.contains(&PrecisionNote::DeviceHalfDenormals),
                flushes,
                "{what}: {:?}",
                a.precision
            );
            let res = Resources {
                buffers: vec![Buffer {
                    slot: Some(ResourceSlot {
                        stage: Stage::Kernel,
                        kind: ResourceKind::Buffer,
                        index: 0,
                    }),
                    address: None,
                    bytes: input.iter().flat_map(|w: &u32| w.to_le_bytes()).collect(),
                }],
                push: vec![0; plan.push.push_range.map_or(4, |(_, end)| end as usize)],
                spec: Default::default(),
            };
            let res = super::identity_harness::bind(&kept, res, &Default::default());
            let out = run(&kept, &Config::default(), res)
                .unwrap_or_else(|e| panic!("{what}: interpreter: {e}"));
            let b = out.buffers.first().expect("buffer");
            let word =
                |i: usize| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
            assert_eq!(word(1), -1.0, "{what}: the loop's sum");
            if both {
                assert_eq!(word(3), 1.5, "{what}: the first half");
                assert_eq!(word(6), 3.75, "{what}: the half4's lanes");
            }
        }
    }
}

/// Whether constant `c` of `m` is `-0.0` in every lane.
fn minus_zero(m: &TypedModule, c: ConstId) -> bool {
    match m.consts().get(c).map(|d| &d.kind) {
        Ok(ConstKind::Plain(Constant::Scalar { bits, .. })) => bits.0 == 0x8000_0000,
        Ok(ConstKind::Plain(Constant::Composite { parts, .. })) => {
            parts.iter().all(|p| minus_zero(m, *p))
        }
        _ => false,
    }
}

/// The conversions to 16 bits of 32-bit values in `m` (each `half` rounding through the
/// conversion, `narrow::converted`), and how many of them convert an `OpFAdd` decorated
/// `NoContraction` whose second operand is `-0.0`.
fn barred(m: &TypedModule) -> (usize, usize) {
    let width = |v: Value| -> Option<u8> {
        let ty = m.value(v).ok()?.ty;
        let ty = match m.types().get(ty).ok()? {
            Type::Vector { elem, .. } => *elem,
            _ => ty,
        };
        match m.types().get(ty).ok()? {
            Type::Float { width } => Some(*width),
            _ => None,
        }
    };
    let insts = || m.blocks().iter().flat_map(|b| b.insts.iter());
    let defs: std::collections::HashMap<Value, &Inst> = insts()
        .filter_map(|n| n.result.map(|r| (r, &n.inst)))
        .collect();
    let (mut all, mut barred) = (0, 0);
    for n in insts() {
        if let (
            Inst::Convert {
                op: ConvOp::FConvert,
                a,
                ..
            },
            Some(r),
        ) = (&n.inst, n.result)
        {
            if width(*a) == Some(32) && width(r) == Some(16) {
                all += 1;
                if let Some(Inst::Binary {
                    op: BinOp::FAdd,
                    contract: Contraction::Forbidden,
                    b,
                    ..
                }) = defs.get(a)
                {
                    if let Ok(ValueOrigin::Const(c)) = m.value(*b).map(|d| d.origin) {
                        if minus_zero(m, c) {
                            barred += 1;
                        }
                    }
                }
            }
        }
    }
    (all, barred)
}

/// Each rounding through the conversion converts the value itself, on MoltenVK and on lavapipe's
/// description without 16-bit `RoundingModeRTE` (both `QuantizeForm::Converted`) alike: no
/// `x + -0.0` decorated `NoContraction` stands between the value and the conversion to keep the
/// device's compiler from folding it into the instruction computing the value.
#[test]
fn a_native_conversion_converts_the_value_itself() {
    use crate::device::Device;
    let bc = bitcode();
    let mut lavapipe = description("lavapipe").expect("profile");
    lavapipe.float_controls.f16.rounding_rte = false;
    let lavapipe = Device::from_queries(lavapipe)
        .expect("device")
        .profile()
        .clone();
    let moltenvk = profile("moltenvk-m3").expect("profile");
    for (stem, p) in [
        ("lavapipe without RoundingModeRTE for 16 bits", lavapipe),
        ("moltenvk-m3", moltenvk),
    ] {
        assert_eq!(quantize_form(&p), QuantizeForm::Converted, "{stem}");
        for (name, _) in &KERNELS {
            let what = format!("{name} on {stem}");
            let (a, _, kept) =
                compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (all, barred) = barred(&kept);
            assert!(all > 0, "{what}: a rounding through the conversion");
            assert_eq!(barred, 0, "{what}: conversions of an added -0.0, of {all}");
        }
    }
}

/// What a module's words say of its `half` rounding: its execution modes with a float width, the
/// conversions from 32- to 16-bit floats and back with how many carry `NoContraction`, its
/// `OpQuantizeToF16`s, and its 16-bit float arithmetic.
#[derive(Debug, Default)]
struct Rounding {
    modes: std::collections::BTreeSet<(u32, u32)>,
    narrowings: usize,
    widenings: usize,
    uncontracted: usize,
    quantizes: usize,
    /// `OpConstant`s of 32-bit float type with Metal's canonical NaN, `0x7FC00000`.
    canonical_nans: usize,
    /// `OpFAdd`s, `OpFSub`s, `OpFMul`s and extended instructions of a 16-bit float type: a `half`
    /// operation on the device's 16-bit arithmetic (`ops::f16_binary`), between exact conversions.
    f16_ops: usize,
    /// `OpLoad`s of a 16-bit integer: a 16-bit storage unit read.
    unit_loads: usize,
    /// `OpBitcast`s of a 16-bit integer to a 16-bit float: a unit read as a `half`.
    unit_halves: usize,
    /// `GLSL.std.450 RoundEven`s: the exact denormal arm a quantize no longer takes.
    round_evens: usize,
    /// `GLSL.std.450 UnpackHalf2x16`s: a `half` widened from its bits without `shaderFloat16`.
    unpacks: usize,
}

/// [`Rounding`] of `words`, read back through the test parser.
fn rounding(words: &[u32]) -> Rounding {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::{Decoration, ExecutionMode, Op};
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parsed = parse_bytes(&bytes).expect("parse");
    let word = |o: Option<&Operand>| match o {
        Some(Operand::Word(w) | Operand::IdRef(w)) => Some(*w),
        _ => None,
    };
    let mut widths = std::collections::HashMap::new();
    let mut int16 = std::collections::HashSet::new();
    let mut types = std::collections::HashMap::new();
    let mut no_contraction = std::collections::HashSet::new();
    let mut r = Rounding::default();
    let float_modes = [
        ExecutionMode::RoundingModeRTE,
        ExecutionMode::DenormPreserve,
        ExecutionMode::SignedZeroInfNanPreserve,
    ];
    for i in &parsed.instructions {
        if let (Some(t), Some(id)) = (i.result_type, i.result_id) {
            types.insert(id, t);
        }
        match i.opcode {
            Op::TypeFloat => {
                if let (Some(id), Some(w)) = (i.result_id, word(i.operands.first())) {
                    widths.insert(id, w);
                }
            }
            Op::TypeInt if word(i.operands.first()) == Some(16) => int16.extend(i.result_id),
            Op::TypeVector => {
                let elem = word(i.operands.first()).and_then(|e| widths.get(&e).copied());
                if let (Some(id), Some(w)) = (i.result_id, elem) {
                    widths.insert(id, w);
                }
            }
            Op::Decorate if word(i.operands.get(1)) == Some(Decoration::NoContraction as u32) => {
                no_contraction.extend(word(i.operands.first()));
            }
            Op::ExecutionMode => {
                if let (Some(m), Some(w)) = (word(i.operands.get(1)), word(i.operands.get(2))) {
                    if float_modes.iter().any(|f| *f as u32 == m) {
                        r.modes.insert((m, w));
                    }
                }
            }
            Op::QuantizeToF16 => r.quantizes += 1,
            Op::ExtInst => match i.operands.get(1) {
                Some(Operand::LiteralExtInstInteger(n))
                    if *n == GlslOp::RoundEven.to_spirv() as u32 =>
                {
                    r.round_evens += 1
                }
                Some(Operand::LiteralExtInstInteger(n))
                    if *n == GlslOp::UnpackHalf2x16.to_spirv() as u32 =>
                {
                    r.unpacks += 1
                }
                _ => {}
            },
            _ => {}
        }
    }
    for i in &parsed.instructions {
        let width = i.result_type.and_then(|t| widths.get(&t).copied());
        if i.opcode == Op::Constant
            && width == Some(32)
            && word(i.operands.first()) == Some(0x7FC0_0000)
        {
            r.canonical_nans += 1;
        }
    }
    for i in &parsed.instructions {
        let width = i.result_type.and_then(|t| widths.get(&t).copied());
        if matches!(i.opcode, Op::FAdd | Op::FSub | Op::FMul | Op::ExtInst) && width == Some(16) {
            r.f16_ops += 1;
        }
        let of_int16 = word(i.operands.first())
            .and_then(|a| types.get(&a))
            .is_some_and(|t| int16.contains(t));
        if i.opcode == Op::Load && i.result_type.is_some_and(|t| int16.contains(&t)) {
            r.unit_loads += 1;
        }
        if i.opcode == Op::Bitcast && width == Some(16) && of_int16 {
            r.unit_halves += 1;
        }
        if i.opcode != Op::FConvert {
            continue;
        }
        let to = i.result_type.and_then(|t| widths.get(&t).copied());
        let from = word(i.operands.first())
            .and_then(|a| types.get(&a))
            .and_then(|t| widths.get(t).copied());
        let pair = match (from, to) {
            (Some(32), Some(16)) => &mut r.narrowings,
            (Some(16), Some(32)) => &mut r.widenings,
            _ => continue,
        };
        *pair += 1;
        if i.result_id.is_some_and(|id| no_contraction.contains(&id)) {
            r.uncontracted += 1;
        }
    }
    r
}

/// Where the profile has `shaderFloat16` and the float controls that make a conversion to 16 bits
/// Metal's `half(float)` by the Vulkan spec (every ANV, RADV and RTX 50 series profile), or those
/// but 16-bit `DenormPreserve` (lavapipe, whose entry then declares no denormal mode, requires no
/// `DenormPreserve` property and records `DeviceHalfDenormals`; its interpreter keeps denormals), each
/// kernel rounds its `half` through that conversion and its widening, every one decorated
/// `NoContraction`, with no quantize, and computes its `half` sum on the device's 16-bit
/// arithmetic, which reads the roundings' 16-bit results themselves and is widened once, exactly
/// and undecorated (`spirv::half_hold`); its entry
/// declares `RoundingModeRTE`, `DenormPreserve` and `SignedZeroInfNanPreserve` for 16 bits and the
/// modes the device's independence ties to them (`RoundingModeRTE` for 32 and 64 bits on ANV,
/// whose rounding modes are not independent; `RoundingModeRTE` and `DenormPreserve` for 64 bits on
/// RADV, independent for 32 bits only); the module requires those float-controls properties,
/// records `NativeHalfConversion` for every kernel, a static note of the rounding on every device:
/// where it keeps the conversion and its widening as a pair (the narrowing alone), as a driver's
/// compiler may fold the pair or fuse the arithmetic computing it into the narrowing, and where it
/// computes on 16-bit floats from the narrowings with no pair (the sum), as a driver's compiler
/// may compute that arithmetic in `float` and leave it unrounded; and passes L3. On the
/// interpreter (whose conversion rounds to nearest even) it answers Metal's `half(float)`: a tie to
/// even, the largest half below 65520 and infinity from it, a half denormal, a zero's sign, and a
/// sum. MoltenVK, the floor and Pascal's profile keep their forms.
#[test]
fn a_controlled_conversion_rounds_half_where_the_float_controls_allow() {
    use crate::device::requirements::{FloatControl, FloatWidth};
    use crate::spv::ExecutionMode as M;
    let bc = bitcode();
    let mut controlled = Vec::new();
    for (stem, p) in &committed_profiles().expect("profiles") {
        if quantize_form(p) != QuantizeForm::Controlled {
            continue;
        }
        controlled.push(stem.clone());
        let fc = p.fields().float_controls;
        let want: std::collections::BTreeSet<(u32, u32)> = controlled_modes(p, false)
            .iter()
            .map(|m| match *m {
                crate::spirv::ir::ExecMode::RoundingModeRte { width } => {
                    (M::RoundingModeRTE as u32, u32::from(width))
                }
                crate::spirv::ir::ExecMode::DenormPreserve { width } => {
                    (M::DenormPreserve as u32, u32::from(width))
                }
                crate::spirv::ir::ExecMode::SignedZeroInfNanPreserve { width } => {
                    (M::SignedZeroInfNanPreserve as u32, u32::from(width))
                }
                other => panic!("{stem}: {other:?}"),
            })
            .collect();
        for w in [16, 32, 64] {
            let rte = want.contains(&(M::RoundingModeRTE as u32, w));
            let dp = want.contains(&(M::DenormPreserve as u32, w));
            let tied_rte = match fc.rounding_independence {
                crate::device::profile::Independence::All => w == 16,
                crate::device::profile::Independence::Only32Bit => w != 32,
                crate::device::profile::Independence::None => true,
            };
            // No denormal mode at any width where the device lacks 16-bit `DenormPreserve`.
            let tied_dp = fc.f16.denorm_preserve
                && match fc.denorm_independence {
                    crate::device::profile::Independence::All => w == 16,
                    _ => w != 32,
                };
            assert_eq!(rte, tied_rte, "{stem}: RoundingModeRTE {w}");
            assert_eq!(dp, tied_dp, "{stem}: DenormPreserve {w}");
        }
        for (name, _) in &KERNELS {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let r = rounding(&a.module.words);
            assert_eq!(r.quantizes, 0, "{what}: {r:?}");
            assert!(r.narrowings > 0 && r.widenings > 0, "{what}: {r:?}");
            let sum = *name == "half_sum";
            assert_eq!(r.f16_ops, usize::from(sum), "{what}: {r:?}");
            // The roundings' narrowings, each decorated, and one widening of the result: the
            // 16-bit sum reads the roundings' 16-bit results themselves (`spirv::half_hold`) and
            // its widening is exact and undecorated; the narrowing alone keeps its pair's
            // decorated widening.
            assert_eq!(
                (r.narrowings, r.widenings, r.uncontracted),
                if sum { (2, 1, 2) } else { (1, 1, 2) },
                "{what}: {r:?}"
            );
            // Less `SignedZeroInfNanPreserve` for 32 and 64 bits, which the entry's own `float`
            // arithmetic declares.
            let declared: std::collections::BTreeSet<(u32, u32)> = r
                .modes
                .iter()
                .copied()
                .filter(|&(m, w)| m != M::SignedZeroInfNanPreserve as u32 || w == 16)
                .collect();
            assert_eq!(declared, want, "{what}");
            for (kind, width) in [
                (FloatControl::RoundingModeRte, FloatWidth::F16),
                (FloatControl::DenormPreserve, FloatWidth::F16),
                (FloatControl::SignedZeroInfNanPreserve, FloatWidth::F16),
            ] {
                let required = kind != FloatControl::DenormPreserve || fc.f16.denorm_preserve;
                assert_eq!(
                    a.requirements
                        .properties
                        .contains(&VkProperty::FloatControl(kind, width)),
                    required,
                    "{what}: {kind:?} {width:?}"
                );
            }
            assert!(
                a.precision.contains(&PrecisionNote::NativeHalfConversion),
                "{what}: {:?}",
                a.precision
            );
            assert_eq!(
                a.precision.contains(&PrecisionNote::DeviceHalfDenormals),
                !fc.f16.denorm_preserve,
                "{what}: {:?}",
                a.precision
            );
            assert!(
                !a.precision.contains(&PrecisionNote::NativeHalfQuantize),
                "{what}"
            );
        }
        let run = |name: &str, x: [f32; 2]| interpret(&bc, name, p, x);
        let tie = 1.0 + 2f32.powi(-11);
        assert_eq!(run("half_narrow", [tie, 0.0]), 1.0, "{stem}: a tie to even");
        assert_eq!(run("half_narrow", [65519.0, 0.0]), 65504.0, "{stem}");
        assert_eq!(run("half_narrow", [65520.0, 0.0]), f32::INFINITY, "{stem}");
        let denormal = 3.0 * 2f32.powi(-24);
        assert_eq!(
            run("half_narrow", [denormal + 2f32.powi(-27), 0.0]),
            denormal,
            "{stem}: a half denormal"
        );
        let tiny = run("half_narrow", [-2f32.powi(-26), 0.0]);
        assert!(tiny == 0.0 && tiny.is_sign_negative(), "{stem}: {tiny}");
        assert_eq!(run("half_sum", [1.0, 2f32.powi(-11)]), 1.0, "{stem}: a sum");
        assert_eq!(run("half_sum", [1.5, 2.25]), 3.75, "{stem}: an exact sum");
    }
    for stem in [
        "intel-irisxe-rplp-anv",
        "amd-780m-radv",
        "nvidia-rtx50-linux",
        "nvidia-rtx5080-laptop",
        "lavapipe",
    ] {
        assert!(
            controlled.iter().any(|s| s == stem),
            "{stem}: {controlled:?}"
        );
    }
    for stem in ["moltenvk-m3", "runtime-floor", "nvidia-pascal-linux"] {
        assert!(
            !controlled.iter().any(|s| s == stem),
            "{stem}: {controlled:?}"
        );
    }
}

/// Kernels of `half` arithmetic on the two `float`s narrowed: their sum, their product, the
/// product plus the first (two roundings), and the first narrowed and widened back alone.
const NATIVE: [(&str, &str); 4] = [
    (
        "half_sum",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hs = fadd half %ha, %hb\n  %r = fpext half %hs to float\n",
    ),
    (
        "half_product",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hp = fmul half %ha, %hb\n  %r = fpext half %hp to float\n",
    ),
    (
        "half_chain",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hp = fmul half %ha, %hb\n  %hs = fadd half %hp, %ha\n  %r = fpext half %hs to float\n",
    ),
    (
        "half_narrow",
        "  %ha = fptrunc float %a to half\n  %r = fpext half %ha to float\n",
    ),
];

/// NVIDIA's driver reports every 16-bit float control, so its `half` arithmetic is the device's
/// 16-bit instructions under them: on the committed RTX 50 series profiles (`nvidia-rtx50-linux`,
/// `nvidia-rtx5080-laptop`) a `half` sum, product and product plus a sum compute on 16-bit floats,
/// one `OpFAdd` or `OpFMul` an operation, between the narrowings of the loaded `float`s, which feed
/// them directly, each recording `NativeHalfConversion` (a driver's compiler may compute them in
/// `float` and leave them unrounded); the entry declares
/// `RoundingModeRTE`, `DenormPreserve` and `SignedZeroInfNanPreserve` for 16 bits and requires
/// their properties. A `half` narrowed and widened back alone is the controlled pair
/// (`QuantizeForm::Controlled`), recorded. Each passes L3. On the interpreter each operation rounds
/// to `half`: `(1 + 2^-10)^2` is `1 + 2^-9`, and that plus `1 + 2^-10` the tie `2 + 3·2^-10`,
/// rounded to the even `2 + 2^-8` (the `float` computation, unrounded, is `2 + 3·2^-10 + 2^-20`).
/// The negative control, Pascal's profile, without `shaderFloat16`, computes in `f32` (no 16-bit
/// instruction, no 16-bit mode) and records the quantize's note on every kernel.
#[test]
fn nvidia_computes_half_on_16_bit_floats_under_the_float_controls() {
    use crate::device::requirements::{FloatControl, FloatWidth};
    use crate::device::{Device, DeviceDescription};
    use crate::spv::ExecutionMode as M;
    let bc = llvm_assemble_text(&module_of(&NATIVE));
    let of = |desc: DeviceDescription| {
        Device::from_queries(desc)
            .expect("device")
            .profile()
            .clone()
    };
    let laptop = description("nvidia-rtx5080-laptop").expect("profile");
    let nvidia = [
        (
            "nvidia-rtx50-linux",
            profile("nvidia-rtx50-linux").expect("profile"),
        ),
        ("nvidia-rtx5080-laptop", of(laptop)),
    ];
    let one = 1.0 + 2f32.powi(-10);
    for (stem, p) in &nvidia {
        assert!(half_controls(p), "{stem}");
        assert_eq!(quantize_form(p), QuantizeForm::Controlled, "{stem}");
        for (name, _) in &NATIVE {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let r = rounding(&a.module.words);
            let ops = match *name {
                "half_chain" => 2,
                "half_narrow" => 0,
                _ => 1,
            };
            assert_eq!(r.f16_ops, ops, "{what}: {r:?}");
            assert_eq!(r.quantizes, 0, "{what}: {r:?}");
            let conversion = a.precision.contains(&PrecisionNote::NativeHalfConversion);
            assert!(conversion, "{what}: {:?}", a.precision);
            if ops == 0 {
                continue;
            }
            for mode in [
                M::RoundingModeRTE,
                M::DenormPreserve,
                M::SignedZeroInfNanPreserve,
            ] {
                assert!(
                    r.modes.contains(&(mode as u32, 16)),
                    "{what}: {mode:?} {r:?}"
                );
            }
            for kind in [
                FloatControl::RoundingModeRte,
                FloatControl::DenormPreserve,
                FloatControl::SignedZeroInfNanPreserve,
            ] {
                assert!(
                    a.requirements
                        .properties
                        .contains(&VkProperty::FloatControl(kind, FloatWidth::F16)),
                    "{what}: {kind:?}"
                );
            }
        }
        let run = |name: &str| interpret(&bc, name, p, [one, one]);
        assert_eq!(run("half_sum"), 2.0 + 2f32.powi(-9), "{stem}");
        assert_eq!(run("half_product"), 1.0 + 2f32.powi(-9), "{stem}");
        assert_eq!(
            run("half_chain"),
            2.0 + 2f32.powi(-8),
            "{stem}: each operation rounded"
        );
    }
    // The negative control.
    let pascal = profile("nvidia-pascal-linux").expect("profile");
    let (stem, p) = ("nvidia-pascal-linux", pascal);
    assert!(!half_controls(&p), "{stem}");
    for (name, _) in &NATIVE {
        let what = format!("{name} on {stem}");
        let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let r = rounding(&a.module.words);
        assert_eq!(r.f16_ops, 0, "{what}: {r:?}");
        assert!(!r.modes.iter().any(|&(_, w)| w == 16), "{what}: {r:?}");
        assert!(
            a.precision
                .contains(&native_rounding(quantize_form(&p)).expect("native")),
            "{what}: {:?}",
            a.precision
        );
    }
}

/// A device with `shaderFloat16` computes `half` on its 16-bit instructions whichever 16-bit float
/// controls it can declare: MoltenVK's profile on the M3 (which KosmicKrisp's queries share), whose
/// rounding and denormal modes are not independent, so that an entry may declare neither for 16 bits
/// (VUIDs 06290 and 06292); the RTX 5080 Laptop GPU's description without 16-bit `RoundingModeRTE`,
/// without 16-bit `SignedZeroInfNanPreserve`, and with none of the three; and the Radeon 780M's
/// without `DenormPreserve` at 16 and 64 bits. Each operation is one 16-bit instruction and the
/// module holds no conversion between two of them: of the `half` chain's two operations only the
/// two loaded `float`s narrow and only the stored result widens. The entry declares exactly the
/// modes the device offers and Vulkan allows, but for `SignedZeroInfNanPreserve` without
/// `RoundingModeRTE`, which only a module with an operation that must keep zeros' signs, infinities
/// and NaNs declares (`half_narrow` has none); it passes L3, and the module records a note for each
/// control missing: `NativeHalfConversion` (as every module of 16-bit arithmetic does),
/// `DeviceHalfDenormals` without `DenormPreserve`, and `DeviceSignedZeroInfNan` where such an
/// operation runs without `SignedZeroInfNanPreserve`. On the interpreter each operation rounds to `half`.
#[test]
fn half_computes_in_16_bits_whichever_float_controls_the_device_declares() {
    use crate::device::{Device, DeviceDescription};
    use crate::spv::ExecutionMode as M;
    let bc = llvm_assemble_text(&module_of(&NATIVE));
    let described = |stem: &str| description(stem).expect("profile");
    let with = |stem: &str, edit: fn(&mut DeviceDescription)| {
        let mut desc = described(stem);
        edit(&mut desc);
        Device::from_queries(desc)
            .expect("device")
            .profile()
            .clone()
    };
    let (rte, preserve, szinp) = (
        M::RoundingModeRTE as u32,
        M::DenormPreserve as u32,
        M::SignedZeroInfNanPreserve as u32,
    );
    let laptop = "nvidia-rtx5080-laptop";
    let cases = [
        (
            "moltenvk-m3",
            with("moltenvk-m3", |_| {}),
            vec![(szinp, 16)],
        ),
        (
            "RTX 5080 Laptop GPU without RTE for 16 bits",
            with(laptop, |d| d.float_controls.f16.rounding_rte = false),
            vec![(preserve, 16), (szinp, 16)],
        ),
        (
            "RTX 5080 Laptop GPU without SignedZeroInfNanPreserve for 16 bits",
            with(laptop, |d| {
                d.float_controls.f16.signed_zero_inf_nan_preserve = false;
            }),
            vec![(rte, 16), (preserve, 16)],
        ),
        (
            "RTX 5080 Laptop GPU without a 16-bit float control",
            with(laptop, |d| {
                d.float_controls.f16.rounding_rte = false;
                d.float_controls.f16.denorm_preserve = false;
                d.float_controls.f16.signed_zero_inf_nan_preserve = false;
            }),
            vec![],
        ),
        (
            "Radeon 780M without DenormPreserve for 16 or 64 bits",
            with("amd-780m-radv", |d| {
                d.float_controls.f16.denorm_preserve = false;
                d.float_controls.f64.denorm_preserve = false;
            }),
            vec![(rte, 16), (rte, 64), (szinp, 16)],
        ),
    ];
    let one = 1.0 + 2f32.powi(-10);
    for (stem, p, modes) in &cases {
        for (name, _) in &NATIVE {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let r = rounding(&a.module.words);
            let (ops, loads) = match *name {
                "half_chain" => (2, 2),
                "half_narrow" => (0, 1),
                _ => (1, 2),
            };
            assert_eq!((r.f16_ops, r.quantizes), (ops, 0), "{what}: {r:?}");
            assert_eq!(
                (r.narrowings, r.widenings),
                (loads, 1),
                "{what}: narrowings, widenings: {r:?}"
            );
            let mut declared: Vec<(u32, u32)> = r
                .modes
                .iter()
                .copied()
                .filter(|&(m, w)| [rte, preserve, szinp].contains(&m) && w != 32)
                .collect();
            let mut want = modes.clone();
            if *name == "half_narrow" && !modes.contains(&(rte, 16)) {
                want.retain(|&mode| mode != (szinp, 16));
            }
            declared.sort_unstable();
            want.sort_unstable();
            assert_eq!(declared, want, "{what}");
            for (note, wanted) in [
                (PrecisionNote::NativeHalfConversion, true),
                (
                    PrecisionNote::DeviceHalfDenormals,
                    !want.contains(&(preserve, 16)),
                ),
                (
                    PrecisionNote::DeviceSignedZeroInfNan,
                    *name != "half_narrow" && !want.contains(&(szinp, 16)),
                ),
            ] {
                assert_eq!(
                    a.precision.contains(&note),
                    wanted,
                    "{what}: {note:?} in {:?}",
                    a.precision
                );
            }
        }
        let run = |name: &str| interpret(&bc, name, p, [one, one]);
        assert_eq!(run("half_sum"), 2.0 + 2f32.powi(-9), "{stem}");
        assert_eq!(run("half_product"), 1.0 + 2f32.powi(-9), "{stem}");
        assert_eq!(
            run("half_chain"),
            2.0 + 2f32.powi(-8),
            "{stem}: each operation rounded"
        );
    }
}

/// A device that offers `shaderFloat16` with 16-bit `RoundingModeRTE` and `SignedZeroInfNanPreserve`
/// but not 16-bit `DenormPreserve` computes `half` in 16 bits under the other two controls: the
/// committed lavapipe profile, the RTX 5080 Laptop GPU's description without
/// `shaderDenormPreserveFloat16` (the shape Turnip reports before the Adreno 8xx series), and the
/// Radeon 780M's without it, whose denormal modes are independent for 32 bits only. Each takes the
/// 16-bit instructions it takes under all three, one an operation, and the controlled pair for a
/// `half` narrowed and widened back alone; its entry declares `RoundingModeRTE` and
/// `SignedZeroInfNanPreserve` for 16 bits (and `RoundingModeRTE` for 64 bits where the 780M's
/// rounding independence ties it) and no denormal mode at any width, not the 64-bit one the 780M's
/// independence would tie to a 16-bit one (VUID 06289), and requires no `DenormPreserve` property.
/// Each passes L3, and on the interpreter rounds each operation to `half`; each records
/// `PrecisionNote::DeviceHalfDenormals` (a half denormal may flush), which the RTX 50 series
/// profile, under all three controls, does not.
#[test]
fn half_without_denorm_preserve_computes_in_16_bits_under_the_other_two_controls() {
    use crate::device::requirements::{FloatControl, FloatWidth};
    use crate::device::{Device, DeviceDescription};
    use crate::spv::ExecutionMode as M;
    let bc = llvm_assemble_text(&module_of(&NATIVE));
    let of = |desc: DeviceDescription| {
        Device::from_queries(desc)
            .expect("device")
            .profile()
            .clone()
    };
    let described = |stem: &str| description(stem).expect("profile");
    let mut laptop = described("nvidia-rtx5080-laptop");
    laptop.float_controls.f16.denorm_preserve = false;
    let mut radv = described("amd-780m-radv");
    radv.float_controls.f16.denorm_preserve = false;
    let shaped = [
        (
            "lavapipe",
            profile("lavapipe").expect("profile"),
            vec![
                (M::RoundingModeRTE as u32, 16),
                (M::SignedZeroInfNanPreserve as u32, 16),
            ],
        ),
        (
            "RTX 5080 Laptop GPU without DenormPreserve for 16 bits",
            of(laptop),
            vec![
                (M::RoundingModeRTE as u32, 16),
                (M::SignedZeroInfNanPreserve as u32, 16),
            ],
        ),
        (
            "Radeon 780M without DenormPreserve for 16 bits",
            of(radv),
            vec![
                (M::RoundingModeRTE as u32, 16),
                (M::RoundingModeRTE as u32, 64),
                (M::SignedZeroInfNanPreserve as u32, 16),
            ],
        ),
    ];
    let one = 1.0 + 2f32.powi(-10);
    for (stem, p, modes) in &shaped {
        assert!(half_controls(p), "{stem}");
        assert_eq!(quantize_form(p), QuantizeForm::Controlled, "{stem}");
        for (name, _) in &NATIVE {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let r = rounding(&a.module.words);
            let ops = match *name {
                "half_chain" => 2,
                "half_narrow" => 0,
                _ => 1,
            };
            assert_eq!(r.f16_ops, ops, "{what}: {r:?}");
            assert_eq!(r.quantizes, 0, "{what}: {r:?}");
            for mode in modes {
                assert!(r.modes.contains(mode), "{what}: {mode:?} {r:?}");
            }
            assert!(
                !r.modes.iter().any(|&(m, _)| m == M::DenormPreserve as u32),
                "{what}: {r:?}"
            );
            assert!(
                a.precision.contains(&PrecisionNote::DeviceHalfDenormals),
                "{what}: {:?}",
                a.precision
            );
            for width in [FloatWidth::F16, FloatWidth::F32, FloatWidth::F64] {
                assert!(
                    !a.requirements
                        .properties
                        .contains(&VkProperty::FloatControl(
                            FloatControl::DenormPreserve,
                            width
                        )),
                    "{what}: {width:?}"
                );
            }
            for kind in [
                FloatControl::RoundingModeRte,
                FloatControl::SignedZeroInfNanPreserve,
            ] {
                assert!(
                    a.requirements
                        .properties
                        .contains(&VkProperty::FloatControl(kind, FloatWidth::F16)),
                    "{what}: {kind:?}"
                );
            }
        }
        let run = |name: &str| interpret(&bc, name, p, [one, one]);
        assert_eq!(run("half_sum"), 2.0 + 2f32.powi(-9), "{stem}");
        assert_eq!(run("half_product"), 1.0 + 2f32.powi(-9), "{stem}");
        assert_eq!(
            run("half_chain"),
            2.0 + 2f32.powi(-8),
            "{stem}: each operation rounded"
        );
    }
    // Under all three controls the entry declares 16-bit `DenormPreserve` and records no such note.
    let full = profile("nvidia-rtx50-linux").expect("profile");
    for (name, _) in &NATIVE {
        let a = compile(&bc, name, &full).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let r = rounding(&a.module.words);
        assert!(
            r.modes.contains(&(M::DenormPreserve as u32, 16)),
            "{name}: {r:?}"
        );
        assert!(
            !a.precision.contains(&PrecisionNote::DeviceHalfDenormals),
            "{name}: {:?}",
            a.precision
        );
    }
}

/// A kernel that reads a `half` from buffer 0 and stores it widened to `float` after the two
/// `float`s the other kernels read (bytes 8 to 12), and the `half` itself after that (bytes 12 to
/// 14).
fn half_load_module() -> String {
    module()
        .replace(
            "  %a = load float, ptr addrspace(1) %0, align 4\n  %b = load float, ptr addrspace(1) %p1, align 4\n  %ha = fptrunc float %a to half\n  %r = fpext half %ha to float\n",
            "  %h = load half, ptr addrspace(1) %0, align 2\n  %p6 = getelementptr inbounds half, ptr addrspace(1) %0, i64 6\n  store half %h, ptr addrspace(1) %p6, align 2\n  %r = fpext half %h to float\n",
        )
        .replace("@half_narrow(", "@half_load(")
        .replace("ptr @half_narrow,", "ptr @half_load,")
}

/// A kernel that reads a `half` from memory and rounds nothing widens its bits by the device on
/// every committed profile, with no integer decode, and records `NativeNanEncoding` (a NaN's bits
/// the device's) and selects no canonical NaN. With `shaderFloat16` the widening is the device's
/// conversion (a 16-bit storage unit it reads is read as a 16-bit float itself): under the float
/// controls (ANV, RADV, the RTX 50 series) its entry declares them (`narrow::controlled_modes`, so
/// a half denormal widens exactly) and it records no other note; under them without 16-bit
/// `DenormPreserve` (lavapipe) it records `DeviceHalfDenormals` (a denormal the device may flush);
/// elsewhere (MoltenVK: the device's conversion, no float controls) it records
/// `NativeHalfConversion`, whose bound holds a denormal the device flushes. Without it (Pascal,
/// the LunarG baseline, SwiftShader, the floor) the widening is one `UnpackHalf2x16` of the word,
/// a 16-bit unit's zero extension where the profile has 16-bit storage, with no 16-bit float type,
/// recording `NativeHalfConversion` too. Each passes L3; on the interpreter
/// a half denormal, a zero's sign, `65504` and an infinity read as their values, and a NaN as a
/// NaN; the `half` stored back unchanged keeps its bits, NaNs included.
#[test]
fn a_half_read_from_memory_is_the_devices_widening_on_every_profile() {
    use crate::spv::ExecutionMode as M;
    let bc = llvm_assemble_text(&half_load_module());
    let mut forms = std::collections::BTreeMap::new();
    for (stem, p) in &committed_profiles().expect("profiles") {
        let form = quantize_form(p);
        *forms.entry(format!("{form:?}")).or_insert(0usize) += 1;
        let what = format!("half_load on {stem} ({form:?})");
        let (a, _, _) =
            compile_kept(&bc, "half_load", p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let r = rounding(&a.module.words);
        assert_eq!(r.narrowings, 0, "{what}: {r:?}");
        let nan = a.precision.contains(&PrecisionNote::NativeNanEncoding);
        let conversion = a.precision.contains(&PrecisionNote::NativeHalfConversion);
        match form {
            QuantizeForm::Device | QuantizeForm::Integer => {
                assert_eq!((r.widenings, r.unpacks), (0, 1), "{what}: {r:?}");
                assert!(nan && conversion, "{what}: {:?}", a.precision);
            }
            QuantizeForm::Controlled => {
                assert_eq!((r.widenings, r.unpacks), (1, 0), "{what}: {r:?}");
                // 16-bit `DenormPreserve` where the device offers it; else none, and the note.
                let preserves = p.fields().float_controls.f16.denorm_preserve;
                assert!(
                    r.modes.contains(&(M::RoundingModeRTE as u32, 16)),
                    "{what}: {r:?}"
                );
                assert_eq!(
                    r.modes.contains(&(M::DenormPreserve as u32, 16)),
                    preserves,
                    "{what}: {r:?}"
                );
                assert!(nan && !conversion, "{what}: {:?}", a.precision);
                assert_eq!(
                    a.precision.contains(&PrecisionNote::DeviceHalfDenormals),
                    !preserves,
                    "{what}: {:?}",
                    a.precision
                );
            }
            QuantizeForm::Converted => {
                assert_eq!((r.widenings, r.unpacks), (1, 0), "{what}: {r:?}");
                assert!(nan && conversion, "{what}: {:?}", a.precision);
                for mode in [M::RoundingModeRTE, M::DenormPreserve] {
                    assert!(
                        !r.modes.contains(&(mode as u32, 16)),
                        "{what}: {mode:?} {r:?}"
                    );
                }
            }
        }
        assert_eq!(r.canonical_nans, 0, "{what}: {r:?}");
        // A 16-bit unit read is that unit read as a `half` where the module widens by the device,
        // with no zero extension to a word between (`narrow::from_word_halves`).
        let unit_halves = match form {
            QuantizeForm::Device | QuantizeForm::Integer => 0,
            QuantizeForm::Controlled | QuantizeForm::Converted => r.unit_loads,
        };
        assert_eq!(r.unit_halves, unit_halves, "{what}: {r:?}");
        let run = |h: u16| {
            let mut bytes = vec![0; 16];
            bytes[..2].copy_from_slice(&h.to_le_bytes());
            let b = interpret_bytes(&bc, "half_load", p, bytes);
            let wide = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
            let kept = u16::from_le_bytes([b[12], b[13]]);
            assert_eq!(kept, h, "{what}: {h:#06x} stored back");
            f32::from_bits(wide)
        };
        assert_eq!(run(0x0001).to_bits(), 2f32.powi(-24).to_bits(), "{what}");
        assert_eq!(run(0x8000).to_bits(), (-0.0f32).to_bits(), "{what}");
        assert_eq!(run(0x7BFF), 65504.0, "{what}");
        assert_eq!(run(0xFC00), f32::NEG_INFINITY, "{what}");
        for h in [0x7E01, 0xFE00, 0x7C01, 0xFDFF] {
            assert!(run(h).is_nan(), "{what}: {h:#06x}");
        }
    }
    assert_eq!(forms.len(), 3, "a profile of each form: {forms:?}");
}

/// Kernels of one `half` `+ - *` each on the two `float`s narrowed: under fast math (`contract` and
/// `reassoc`, left to the device's compiler), under `contract` alone and with no flag (kept
/// apart).
const CONTRACTION: [(&str, &str); 5] = [
    (
        "fast_sum",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hs = fadd fast half %ha, %hb\n  %r = fpext half %hs to float\n",
    ),
    (
        "fast_difference",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hs = fsub fast half %ha, %hb\n  %r = fpext half %hs to float\n",
    ),
    (
        "fast_product",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hs = fmul fast half %ha, %hb\n  %r = fpext half %hs to float\n",
    ),
    (
        "contract_sum",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hs = fadd contract half %ha, %hb\n  %r = fpext half %hs to float\n",
    ),
    (
        "kept_product",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hs = fmul half %ha, %hb\n  %r = fpext half %hs to float\n",
    ),
];

/// The 16-bit `OpFAdd`, `OpFSub`, `OpFMul` and `GLSL.std.450 Fma` of `words`: each opcode (the
/// `Fma` as `Op::ExtInst`) and whether it is decorated `NoContraction`.
fn f16_arithmetic(words: &[u32]) -> Vec<(crate::spv::Op, bool)> {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::{Decoration, Op};
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parsed = parse_bytes(&bytes).expect("parse");
    let word = |o: Option<&Operand>| match o {
        Some(Operand::Word(w) | Operand::IdRef(w)) => Some(*w),
        _ => None,
    };
    let mut half = std::collections::HashSet::new();
    let mut no_contraction = std::collections::HashSet::new();
    for i in &parsed.instructions {
        match i.opcode {
            Op::TypeFloat if word(i.operands.first()) == Some(16) => half.extend(i.result_id),
            Op::TypeVector if word(i.operands.first()).is_some_and(|e| half.contains(&e)) => {
                half.extend(i.result_id)
            }
            Op::Decorate if word(i.operands.get(1)) == Some(Decoration::NoContraction as u32) => {
                no_contraction.extend(word(i.operands.first()));
            }
            _ => {}
        }
    }
    let fma = |i: &crate::spirv_binary::Instruction| {
        matches!(i.operands.get(1), Some(Operand::LiteralExtInstInteger(n))
            if *n == GlslOp::Fma.to_spirv() as u32)
    };
    parsed
        .instructions
        .iter()
        .filter(|i| i.result_type.is_some_and(|t| half.contains(&t)))
        .filter(|i| {
            matches!(i.opcode, Op::FAdd | Op::FSub | Op::FMul)
                || (i.opcode == Op::ExtInst && fma(i))
        })
        .map(|i| {
            let kept = i.result_id.is_some_and(|id| no_contraction.contains(&id));
            (i.opcode, kept)
        })
        .collect()
}

/// A `half` `+ - *` on the device's 16-bit arithmetic (`ops::f16_binary`) takes the AIR's own
/// contraction, as a `float` one does, on every profile with `shaderFloat16`: under fast math its one 16-bit instruction is undecorated, a product a plain
/// `OpFMul`; under `contract` alone or no flag it is kept apart, decorated `NoContraction`, a
/// product `Fma(a, b, -0.0)`. A lone operation has no neighbour to be rewritten with, so the module
/// notes nothing, as for `float`. The entry declares `SignedZeroInfNanPreserve` for 16 bits beside
/// `RoundingModeRTE`, and where it declares no `RoundingModeRTE` (moltenvk-m3) only for an
/// operation that is not fast: a fast one lets the device drop zeros' signs, infinities and NaNs, as
/// it lets Metal, and no module here records `DeviceSignedZeroInfNan`. On the interpreter each answers the rounded result either way.
#[test]
fn half_arithmetic_on_the_device_takes_the_airs_contraction() {
    use crate::spv::{ExecutionMode as M, Op};
    let bc = llvm_assemble_text(&module_of(&CONTRACTION));
    let (mut seen, mut fast_without) = (0, 0);
    for (stem, p) in &committed_profiles().expect("profiles") {
        if !half_in_16_bits(p) {
            continue;
        }
        seen += 1;
        for (name, _) in &CONTRACTION {
            let what = format!("{name} on {stem}");
            let allowed = name.starts_with("fast_");
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let want = match (name.ends_with("product"), allowed) {
                (false, _) if name.ends_with("difference") => Op::FSub,
                (false, _) => Op::FAdd,
                (true, true) => Op::FMul,
                (true, false) => Op::ExtInst,
            };
            assert_eq!(
                f16_arithmetic(&a.module.words),
                vec![(want, !allowed)],
                "{what}"
            );
            let declares = |mode: M| (rounding(&a.module.words).modes).contains(&(mode as u32, 16));
            let specials = declares(M::SignedZeroInfNanPreserve);
            assert_eq!(
                specials,
                declares(M::RoundingModeRTE) || !allowed,
                "{what}: SignedZeroInfNanPreserve"
            );
            assert!(
                !a.precision.contains(&PrecisionNote::DeviceSignedZeroInfNan),
                "{what}: {:?}",
                a.precision
            );
            fast_without += usize::from(!specials);
            assert!(
                !a.precision.contains(&PrecisionNote::FastMathRewrites),
                "{what}: {:?}",
                a.precision
            );
        }
        let run = |name: &str, x: [f32; 2]| interpret(&bc, name, p, x);
        let (x, y) = (1.0 + 2f32.powi(-10), 2f32.powi(-11));
        for name in ["fast_sum", "contract_sum"] {
            assert_eq!(
                run(name, [x, y]),
                1.0 + 2f32.powi(-9),
                "{name} on {stem}: a tie to even"
            );
        }
        assert_eq!(run("fast_difference", [x, y]), 1.0, "{stem}: a tie to even");
        for name in ["fast_product", "kept_product"] {
            assert_eq!(run(name, [x, x]), 1.0 + 2f32.powi(-9), "{name} on {stem}");
            let z = run(name, [-0.0, 1.0]);
            assert!(z == 0.0 && z.is_sign_negative(), "{name} on {stem}: {z}");
        }
    }
    assert!(seen >= 3, "every profile with 16-bit floats computes it");
    assert!(
        fast_without > 0,
        "no fast operation without RoundingModeRTE"
    );
}

/// A `half` division, on every profile, is one `OpFDiv` of `float`s with no comparison, choice or
/// product beside it: only a divisor past `2^126` is scaled, and a widened `half` is at most
/// 65504. On the interpreter each quotient is the exact one rounded once to `half`.
#[test]
fn a_half_division_is_one_float_division_with_nothing_scaled() {
    const DIVISION: [(&str, &str); 1] = [(
        "half_quotient",
        "  %ha = fptrunc float %a to half\n  %hb = fptrunc float %b to half\n  %hq = fdiv half %ha, %hb\n  %r = fpext half %hq to float\n",
    )];
    let bc = llvm_assemble_text(&module_of(&DIVISION));
    let mut seen = [0; 2];
    for (stem, p) in &committed_profiles().expect("profiles") {
        seen[usize::from(p.fields().leaf.float16)] += 1;
        let (_, m) = typed_module(&bc, "half_quotient", p).expect("compile");
        let count = |op: BinOp| {
            let insts = m.blocks().iter().flat_map(|b| &b.insts);
            insts
                .filter(|n| matches!(n.inst, Inst::Binary { op: o, .. } if o == op))
                .count()
        };
        let beside = [BinOp::FMul, BinOp::FOrdGreaterThan, BinOp::FOrdLessThan].map(count);
        let selects = m
            .blocks()
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|n| matches!(n.inst, Inst::Select { .. }))
            .count();
        assert_eq!(
            (count(BinOp::FDiv), beside, selects),
            (1, [0; 3], 0),
            "{stem}"
        );
        for (x, y, q) in [
            (1.0, 3.0, 0.333_251_95),
            (65504.0, 65504.0, 1.0),
            (2.0, 32768.0, 2f32.powi(-14)),
            (1.0, 2f32.powi(-14), 16384.0),
            (65504.0, 0.5, f32::INFINITY),
            (-1.0, 0.0, f32::NEG_INFINITY),
            (0.0, 2f32.powi(-24), 0.0),
            (1.0, 2f32.powi(-15), 32768.0),
        ] {
            // Without 16-bit floats the operands' own narrowing makes a half denormal a zero.
            if y != 0.0 && y < 2f32.powi(-14) && !p.fields().leaf.float16 {
                continue;
            }
            let r = interpret(&bc, "half_quotient", p, [x, y]);
            assert_eq!(r, q, "{x} / {y} on {stem}");
        }
    }
    assert!(
        seen.iter().all(|&n| n > 0),
        "committed profiles with shaderFloat16 and without: {seen:?}"
    );
}
