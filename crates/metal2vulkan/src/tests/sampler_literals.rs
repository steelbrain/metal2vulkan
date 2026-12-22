//! A constexpr sampler of Metal 1.1 or 1.2, which each sample names by its word as a pointer,
//! compiles as the global a later compile writes for the same sampler.
//!
//! [`WORDS`] pairs the two words of one source for each sampler option Metal 1.2 has (`xcrun metal
//! -std=macos-metal1.2` and `-std=macos-metal2.0`; 1.1 writes 1.2's words but has no border): the
//! later one adds the level of detail clamp, 0 to half's largest value, and differs in nothing
//! else. `llvm-as` assembles the kernels; without it the test skips visibly.

use crate::pipeline::testing::{compile, link_and_validate, llvm_assemble_text, AssembleError};
use crate::spirv::testing::committed_profiles;

/// Each option's word in Metal 1.2 and in 2.0.
const WORDS: [(&str, u64, u64); 14] = [
    ("no option", 0x8000_0000_0008_0049, 0x807b_ff00_0008_0049),
    ("linear", 0x8000_0000_0008_0a49, 0x807b_ff00_0008_0a49),
    ("mag linear", 0x8000_0000_0008_0249, 0x807b_ff00_0008_0249),
    ("min linear", 0x8000_0000_0008_0849, 0x807b_ff00_0008_0849),
    ("mip nearest", 0x8000_0000_0008_2049, 0x807b_ff00_0008_2049),
    ("mip linear", 0x8000_0000_0008_4049, 0x807b_ff00_0008_4049),
    ("pixel", 0x8000_0000_0008_8049, 0x807b_ff00_0008_8049),
    ("repeat", 0x8000_0000_0008_0092, 0x807b_ff00_0008_0092),
    ("to zero", 0x8000_0000_0008_0000, 0x807b_ff00_0008_0000),
    ("mirrored", 0x8000_0000_0008_00db, 0x807b_ff00_0008_00db),
    ("s repeat", 0x8000_0000_0008_004a, 0x807b_ff00_0008_004a),
    ("less", 0x8000_0000_0001_0049, 0x807b_ff00_0001_0049),
    ("white border", 0x8200_0000_0008_0000, 0x827b_ff00_0008_0000),
    ("black border", 0x8100_0000_0008_0000, 0x817b_ff00_0008_0000),
];

/// The kernel `out[0] = t.sample(s, float2(0.5), level(2))`, `s` spelled `sampler`, with the
/// module's `declared` lines.
fn sampling(sampler: &str, declared: &str) -> String {
    format!(
        r#"target triple = "air64_v111-apple-macosx10.12.0"
{declared}
define void @sampled(ptr addrspace(1) %t, ptr addrspace(1) %out) {{
entry:
  %c = call fast <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {sampler}, <2 x float> <float 5.000000e-01, float 5.000000e-01>, i1 true, <2 x i32> zeroinitializer, i1 true, float 2.000000e+00)
  store <4 x float> %c, ptr addrspace(1) %out, align 16
  ret void
}}

declare <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float)

!air.kernel = !{{!0}}
!air.version = !{{!5}}
!0 = !{{ptr @sampled, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
!5 = !{{i32 1, i32 11, i32 0}}
"#
    )
}

/// The bitcode of `text`, or `None` (skipped visibly) without `llvm-as`.
fn assembled(text: &str) -> Option<Vec<u8>> {
    match llvm_assemble_text(text) {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(tool)) => {
            eprintln!("SKIPPED: {tool}");
            None
        }
        Err(AssembleError::Rejected(e)) => panic!("llvm-as: {e}"),
    }
}

#[test]
fn a_literal_sampler_compiles_as_the_global_of_a_later_compile() {
    let profiles = committed_profiles().expect("profiles");
    for (option, literal, stated) in WORDS {
        let (literal, stated) = (literal.cast_signed(), stated.cast_signed());
        let pointer = format!("inttoptr (i64 {literal} to ptr addrspace(2))");
        let global = format!(
            "@s = internal addrspace(2) constant i64 {stated}\n\
             !air.sampler_states = !{{!9}}\n!9 = !{{!\"air.sampler_state\", ptr addrspace(2) @s}}\n"
        );
        let (Some(older), Some(later)) = (
            assembled(&sampling(&pointer, "")),
            assembled(&sampling("@s", &global)),
        ) else {
            return;
        };
        for (stem, p) in &profiles {
            let made = [&older, &later].map(|bitcode| {
                let a = compile(bitcode, "sampled", p)
                    .unwrap_or_else(|e| panic!("{option} on {stem}: {e}"));
                let (_, words) = link_and_validate(&a, p)
                    .unwrap_or_else(|e| panic!("{option} on {stem}: L3: {e}"));
                let samplers: Vec<_> = (a.interface.push.fields.iter())
                    .map(|f| format!("{:?}", f.field))
                    .collect();
                (words, samplers)
            });
            let [older, later] = made;
            assert_eq!(older, later, "{option} on {stem}");
        }
    }
}

/// A constant-space pointer whose integer is no sampler's word is no sampler: the sample stays
/// refused.
#[test]
fn a_pointer_that_is_no_sampler_s_word_stays_refused() {
    // Without the bit every one-word sampler sets, and with a filter code no sampler has.
    for word in [0x0008_0049u64, 0x8000_0000_0008_0649] {
        let pointer = format!("inttoptr (i64 {} to ptr addrspace(2))", word.cast_signed());
        let Some(bitcode) = assembled(&sampling(&pointer, "")) else {
            return;
        };
        for (stem, p) in committed_profiles().expect("profiles") {
            let made = compile(&bitcode, "sampled", &p);
            assert!(
                matches!(made, Err(crate::error::Error::Unsupported(_))),
                "{word:#x} on {stem}: {:?}",
                made.map(|_| ())
            );
        }
    }
}
