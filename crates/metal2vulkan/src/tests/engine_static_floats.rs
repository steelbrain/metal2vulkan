//! Float arithmetic of function constants in a static initializer, by its IEEE 754 value.
//!
//! A program that computes a program-scope constant such as `1 / x` or `1 / half(2^n - 1)` from a
//! function constant leaves the division to the pipeline's static initializer. A division by zero is
//! an infinity there, of a zero the canonical NaN, and a quotient below the least normal `half` a
//! subnormal one (`canon::fold`). The kernels below, in LLVM text of our own, store the bits of those
//! constants and of `r * raw[0]`: `k_strict` with a multiply of no fast-math flag, `k_fast` with a
//! `fast` one. They translate on the tested profiles and run on the CPU interpreter.

use crate::library::{FunctionConstantValue, FunctionConstantValues};
use crate::metal::DataType;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{compile_kept_specialized, llvm_assemble_text, profile};
use crate::spirv::interp::{run, Buffer, Config, Resources};

const HEAD: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@x = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant float undef, section "air.fc_initializer", align 4
@n = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i32 undef, section "air.fc_initializer", align 4
@r = internal unnamed_addr addrspace(2) global float 0.0, align 4
@q = internal unnamed_addr addrspace(2) global float 0.0, align 4
@h = internal unnamed_addr addrspace(2) global half 0.0, align 2
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @init, ptr null }]

declare half @air.convert.f.f16.u.i32(i32)

define internal void @init() section "air.static_init" {
  %x = load float, ptr addrspace(2) @x, align 4
  %r = fdiv float 1.0, %x
  store float %r, ptr addrspace(2) @r, align 4
  %d = fsub float %x, %x
  %q = fdiv float %d, %x
  store float %q, ptr addrspace(2) @q, align 4
  %n = load i32, ptr addrspace(2) @n, align 4
  %b = and i32 %n, 31
  %s = shl nsw i32 -1, %b
  %m = xor i32 %s, -1
  %c = tail call fast half @air.convert.f.f16.u.i32(i32 %m)
  %h = fdiv fast half 1.0, %c
  store half %h, ptr addrspace(2) @h, align 2
  ret void
}
"#;

const METADATA: &str = r#"
!air.kernel = !{!0, !1}
!air.function_constants = !{!2, !3}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @k_strict, !4, !7}
!1 = !{ptr @k_fast, !4, !7}
!2 = !{ptr addrspace(2) @x, !"float", !"x", i32 0}
!3 = !{ptr addrspace(2) @n, !"uint", !"n", i32 1}
!4 = !{}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
!7 = !{!8, !9}
!8 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"void", !"air.arg_name", !"raw"}
!9 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
"#;

fn module() -> String {
    let kernel = |name: &str, flags: &str| {
        format!(
            "
define void @{name}(ptr addrspace(2) %raw, ptr addrspace(1) %out) {{
  %r = load float, ptr addrspace(2) @r, align 4
  %rb = bitcast float %r to i32
  store i32 %rb, ptr addrspace(1) %out, align 4
  %q = load float, ptr addrspace(2) @q, align 4
  %qb = bitcast float %q to i32
  %o1 = getelementptr i32, ptr addrspace(1) %out, i64 1
  store i32 %qb, ptr addrspace(1) %o1, align 4
  %h = load half, ptr addrspace(2) @h, align 2
  %hs = bitcast half %h to i16
  %hb = zext i16 %hs to i32
  %o2 = getelementptr i32, ptr addrspace(1) %out, i64 2
  store i32 %hb, ptr addrspace(1) %o2, align 4
  %a = load float, ptr addrspace(2) %raw, align 4
  %p = fmul {flags}float %r, %a
  %pb = bitcast float %p to i32
  %o3 = getelementptr i32, ptr addrspace(1) %out, i64 3
  store i32 %pb, ptr addrspace(1) %o3, align 4
  ret void
}}
"
        )
    };
    format!(
        "{HEAD}{}{}{METADATA}",
        kernel("k_strict", ""),
        kernel("k_fast", "fast ")
    )
}

fn buffer(index: u32, bytes: Vec<u8>) -> Buffer {
    Buffer {
        slot: Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        }),
        address: None,
        bytes,
    }
}

/// The constants' bits are IEEE 754's on every profile, a NaN's the canonical one's; and an entry
/// whose multiply must keep an infinity asks for `SignedZeroInfNanPreserve` or records
/// `DeviceSignedZeroInfNan`, as with an infinity from anywhere else, where a `fast` one needs neither.
#[test]
fn a_static_initializer_s_float_division_has_its_ieee_value() {
    let bitcode = llvm_assemble_text(&module());
    // `x`, `n`, and the bits of `1 / x`, `(x - x) / x`, `1 / half(2^n - 1)` and `2 / x`.
    let cases = [
        (
            0.0f32,
            0u32,
            [0x7f80_0000u32, 0x7fc0_0000, 0x7c00, 0x7f80_0000],
        ),
        (-0.0, 16, [0xff80_0000, 0x7fc0_0000, 0x0000, 0xff80_0000]),
        (2.0, 15, [0x3f00_0000, 0x0000_0000, 0x0200, 0x3f80_0000]),
        (4.0, 14, [0x3e80_0000, 0x0000_0000, 0x0400, 0x3f00_0000]),
        (1.0, 8, [0x3f80_0000, 0x0000_0000, 0x1c04, 0x4000_0000]),
    ];
    let (mut failed, mut noted, mut kept) = (Vec::new(), 0, 0);
    for stem in ["moltenvk-m3", "lavapipe", "runtime-floor"] {
        let profile = profile(stem).expect("profile");
        let supported = profile
            .fields()
            .float_controls
            .f32
            .signed_zero_inf_nan_preserve;
        for entry in ["k_strict", "k_fast"] {
            for (x, n, want) in cases {
                let what = format!("{entry} on {stem}, x {x:?}, n {n}");
                let constants = FunctionConstantValues::defaults()
                    .with_index(
                        0,
                        FunctionConstantValue::new(DataType::Float, x.to_le_bytes().to_vec()),
                    )
                    .with_index(
                        1,
                        FunctionConstantValue::new(DataType::UInt, n.to_le_bytes().to_vec()),
                    );
                let (artifact, _, module) =
                    match compile_kept_specialized(&bitcode, entry, &profile, &constants) {
                        Ok(kept) => kept,
                        Err(e) => {
                            failed.push(format!("{what}: {e}"));
                            continue;
                        }
                    };
                let note = artifact
                    .precision
                    .contains(&PrecisionNote::DeviceSignedZeroInfNan);
                let strict = entry == "k_strict";
                if note != (strict && !supported) {
                    failed.push(format!("{what}: noted {note}, supported {supported}"));
                }
                noted += usize::from(note);
                kept += usize::from(strict && supported);
                let res = Resources {
                    buffers: vec![
                        buffer(0, 2.0f32.to_le_bytes().to_vec()),
                        buffer(1, vec![0; 16]),
                    ],
                    push: vec![0; 128],
                    spec: Default::default(),
                };
                let res = super::identity_harness::bind(&module, res, &Default::default());
                let cfg = Config {
                    workgroups: [1, 1, 1],
                    ..Config::default()
                };
                let got = run(&module, &cfg, res).map(|out| out.buffers[1].clone());
                let want: Vec<u8> = want.iter().flat_map(|w| w.to_le_bytes()).collect();
                if got.as_deref().ok() != Some(&want[..]) {
                    failed.push(format!("{what}: {got:x?}, want {want:x?}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    assert!(noted > 0 && kept > 0, "{noted} noted, {kept} supported");
}
