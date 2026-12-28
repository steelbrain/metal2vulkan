//! Maths by the names the compiler has for it: `__builtin_floorf` and its kin, which reach the AIR
//! as calls of LLVM's own functions (`llvm.floor.f32`).
//!
//! Metal's back end takes seven of them beside those Apple's maths library calls: `floor`, `ceil`,
//! `trunc`, `round`, `rint`, `exp` and `log`, of `float` and `half`, and the first three in the
//! lanes of a vector. Each is the function the language names, so its module is that function's,
//! word for word, notes included. The others, `llvm.sin` and `llvm.nearbyint` among them, stop Metal's
//! back end ("unable to legalize instruction") and are refused here by name.
//!
//! `llvm-as` assembles; no GPU is used. The answers are compared with Metal's by the conformance
//! case `maths-by-the-compiler-s-names`.

use crate::error::{Error, Feature};
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, llvm_assemble_text,
};
use crate::spirv::testing::committed_profiles;

/// A kernel `k` that loads a value of LLVM type `ty` (`bytes` long), calls `name` with flags `fmf`
/// and stores the answer after it.
fn module(name: &str, ty: &str, bytes: u32, fmf: &str) -> Vec<u8> {
    llvm_assemble_text(&format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-\
         f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-\
         v128:128:128-n8:16:32\"\n\
         target triple = \"air64-apple-macosx26.0.0\"\n\
         define void @k(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0) {{\n  \
         %x = load {ty}, ptr addrspace(1) %0, align {bytes}\n  \
         %r = tail call {fmf}{ty} @{name}({ty} %x)\n  \
         %to = getelementptr inbounds i8, ptr addrspace(1) %0, i64 16\n  \
         store {ty} %r, ptr addrspace(1) %to, align {bytes}\n  ret void\n}}\n\
         declare {ty} @{name}({ty})\n\
         !air.kernel = !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3}}\n\
         !3 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", \
         !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, \
         !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", \
         !\"air.arg_name\", !\"b\"}}\n\
         !air.version = !{{!4}}\n!4 = !{{i32 2, i32 8, i32 0}}\n"
    ))
}

/// The scalar and vector types a name is called with: the token of its symbol, the LLVM type and
/// its bytes.
const SCALARS: [(&str, &str, u32); 2] = [("f32", "float", 4), ("f16", "half", 2)];
const VECTORS: [(&str, &str, u32); 2] = [("v4f32", "<4 x float>", 16), ("v3f16", "<3 x half>", 8)];

#[test]
fn a_compiler_s_name_is_the_language_s_function() {
    let profiles = committed_profiles().expect("profiles");
    let mut compared = 0;
    for f in ["floor", "ceil", "trunc", "round", "rint", "exp", "log"] {
        let vectors: &[_] = if matches!(f, "floor" | "ceil" | "trunc") {
            &VECTORS
        } else {
            &[]
        };
        for &(token, ty, bytes) in SCALARS.iter().chain(vectors) {
            for fmf in ["", "fast "] {
                // Fast math has its own symbol of the two functions that are not exact.
                let mode = match (f, fmf) {
                    ("exp" | "log", "fast ") => "fast_",
                    _ => "",
                };
                let theirs = module(&format!("llvm.{f}.{token}"), ty, bytes, fmf);
                let ours = module(&format!("air.{mode}{f}.{token}"), ty, bytes, fmf);
                for (stem, p) in &profiles {
                    let at = format!("{fmf}llvm.{f}.{token} on {stem}");
                    let a = compile(&theirs, "k", p).unwrap_or_else(|e| panic!("{at}: {e:?}"));
                    let b = compile(&ours, "k", p).unwrap_or_else(|e| panic!("{at}: {e:?}"));
                    assert_eq!(a.module.words, b.module.words, "{at}");
                    assert_eq!(a.precision, b.precision, "{at}");
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 40 * profiles.len());
}

#[test]
fn a_name_metal_stops_at_is_refused_by_name() {
    for f in ["sin", "cos", "log10", "nearbyint", "roundeven"] {
        let bc = module(&format!("llvm.{f}.f32"), "float", 4, "");
        for (stem, p) in committed_profiles().expect("profiles") {
            refused(&bc, "k", &format!("llvm.{f}.f32"), &p, &stem);
        }
    }
}

/// The owned fixture translates everywhere, but for its trap: Metal makes that kernel, and no
/// document says what a thread does there.
#[test]
fn the_fixture_translates_and_its_trap_is_refused() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/compiler_maths.ll"));
    for (stem, p) in committed_profiles().expect("profiles") {
        for name in ["cm_rounded", "cm_grown"] {
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{name} on {stem}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{name} on {stem}: {e}"));
        }
        refused(&bc, "cm_trap", "llvm.trap", &p, &stem);
    }
}

/// `entry` of `bitcode` is refused as an unknown intrinsic, and the refusal names `symbol`.
fn refused(
    bitcode: &[u8],
    entry: &str,
    symbol: &str,
    p: &crate::device::DeviceProfile,
    stem: &str,
) {
    match compile(bitcode, entry, p) {
        Err(Error::Unsupported(u)) if u.feature == Feature::UnknownIntrinsic => {
            assert!(u.to_string().contains(symbol), "{symbol} on {stem}: {u}");
        }
        other => panic!(
            "{symbol} on {stem}: {:?}",
            other.map(|a| a.precision.clone())
        ),
    }
}
