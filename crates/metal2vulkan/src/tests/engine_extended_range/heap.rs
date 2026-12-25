//! A texture an argument buffer holds: a `half` read, sample or gather of it rounds its texel
//! through the device's conversion. Under padded_handles each may read a
//! single-level 10-bit plane through the same argument, and under alias_handles a write stores a
//! texture held through a view of another format as a slot's write does.

use super::*;
use crate::pipeline::testing::llvm_assemble;

/// Synthetic AIR written for this test: kernel `k` reads the `texture2d<half, access::read>` its
/// argument buffer (buffer 1, `{ texture2d<half, access::read> t; }`) holds at texel `(gid, 0)`,
/// storing the texel's first lane and its width to `out` (buffer 0).
fn half_read_kernel() -> String {
    let (vec4, suffix) = ("<4 x half>", "v4f16");
    let texture = "texture2d<half, read>";
    let first = "  %x = extractelement <4 x half> %v, i64 0\n  %e = fpext half %x to float\n  %b = bitcast float %e to i32\n";
    let read = format!(
        "  %at = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0\n  %rs = call ptr addrspace(2) @air.get_read_sampler()\n  %r = call {{ {vec4}, i8 }} @air.read_texture_2d.{suffix}(ptr addrspace(1) %t, ptr addrspace(2) %rs, <2 x i32> %at, <2 x i32> zeroinitializer, i32 0, i32 1)\n  %v = extractvalue {{ {vec4}, i8 }} %r, 0\n{first}"
    );
    format!(
        r#"%struct.M = type {{ ptr addrspace(1) }}

define void @k(ptr addrspace(1) %out, ptr addrspace(2) %m, i32 %gid) {{
  %pt = getelementptr inbounds %struct.M, ptr addrspace(2) %m, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
{read}  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %t, i32 0)
  %s = add i32 %b, %w
  %i = zext i32 %gid to i64
  %q = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store i32 %s, ptr addrspace(1) %q, align 4
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ {vec4}, i8 }} @air.read_texture_2d.{suffix}(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)

!air.kernel = !{{!0}}
!air.version = !{{!20}}
!air.language_version = !{{!21}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !7}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !8, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"M", !"air.arg_name", !"m"}}
!7 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!8 = !{{i32 0, i32 8, i32 0, !"{texture}", !"t", !"air.indirect_argument", !9}}
!9 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"{texture}", !"air.arg_name", !"t"}}
!20 = !{{i32 2, i32 8, i32 0}}
!21 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// How [`sampling_kernel`] samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sampling {
    /// A `half` sample through a constexpr sampler of these words.
    HalfSample(u64),
    /// A `half` gather of the red component through a constexpr sampler of these words.
    HalfGather(u64),
}

/// A constexpr sampler's words (AIR's `air.sampler_state` layout): clamped to the edge, no mip
/// filter where `!mip` (else nearest), both filters linear where `linear`.
const fn words(linear: bool, mip: bool) -> u64 {
    let filters = if linear { 1 << 9 | 1 << 11 } else { 0 };
    let mip = if mip { 1 << 13 } else { 0 };
    0x007b_ff00_0008_0000 | 1 | 1 << 3 | 1 << 6 | filters | mip
}

/// Synthetic AIR written for this test: kernel `k` samples or gathers (`s`) the
/// `texture2d<T, access::sample>` its argument buffer (buffer 1) holds at `(gid / 8, 0.5)`,
/// storing the result's first lane's bits to `out` (buffer 0).
fn sampling_kernel(s: Sampling) -> String {
    let (vec4, suffix) = ("<4 x half>", "v4f16");
    let texture = "texture2d<half, sample>";
    let (Sampling::HalfSample(w) | Sampling::HalfGather(w)) = s;
    let states = format!(
        "@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {w}, i64 0], align 8\n"
    );
    let (param, sampler, gid, args) = ("", "@__air_sampler_state", 2, "!3, !4, !7");
    let meta = "!air.sampler_states = !{!10}\n!10 = !{!\"air.sampler_state\", ptr addrspace(2) @__air_sampler_state}\n";
    let (call, decl) = match s {
        Sampling::HalfGather(_) => (
            format!("@air.gather_texture_2d.{suffix}(ptr addrspace(1) %t, ptr addrspace(2) {sampler}, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i32 0, i32 0)"),
            format!("declare {{ {vec4}, i8 }} @air.gather_texture_2d.{suffix}(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i32, i32)"),
        ),
        _ => (
            format!("@air.sample_texture_2d.{suffix}(ptr addrspace(1) %t, ptr addrspace(2) {sampler}, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)"),
            format!("declare {{ {vec4}, i8 }} @air.sample_texture_2d.{suffix}(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)"),
        ),
    };
    let bits = "  %e = fpext half %x to float\n  %b = bitcast float %e to i32\n";
    format!(
        r#"%struct.M = type {{ ptr addrspace(1) }}
{states}
define void @k(ptr addrspace(1) %out, ptr addrspace(2) %m, {param}i32 %gid) {{
  %pt = getelementptr inbounds %struct.M, ptr addrspace(2) %m, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %g = uitofp i32 %gid to float
  %u = fmul float %g, 1.250000e-01
  %u0 = insertelement <2 x float> <float 0.0, float 5.000000e-01>, float %u, i64 0
  %uv = shufflevector <2 x float> %u0, <2 x float> poison, <2 x i32> <i32 0, i32 1>
  %r = call {{ {vec4}, i8 }} {call}
  %v = extractvalue {{ {vec4}, i8 }} %r, 0
  %x = extractelement {vec4} %v, i64 0
{bits}  %i = zext i32 %gid to i64
  %q = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store i32 %b, ptr addrspace(1) %q, align 4
  ret void
}}

{decl}

!air.kernel = !{{!0}}
!air.version = !{{!20}}
!air.language_version = !{{!21}}
{meta}!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{{args}}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !8, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"M", !"air.arg_name", !"m"}}
!7 = !{{i32 {gid}, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!8 = !{{i32 0, i32 8, i32 0, !"{texture}", !"t", !"air.indirect_argument", !9}}
!9 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"{texture}", !"air.arg_name", !"t"}}
!20 = !{{i32 2, i32 8, i32 0}}
!21 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#,
    )
}

/// A `half` read, nearest sample or gather of a texture an argument buffer holds rounds its texel
/// through the device's conversion of the texel's `f32` value (`narrow::round_texel`): the
/// fetched texel's, merged with the decode routine's texel of a form a heap reads. On
/// `moltenvk-m3` the module records `NativeHalfConversion` for it and `HalfTexelConversion`, which
/// states a heap element's `half` against Metal's. A linear sample's filter sum is computed by the
/// device's arithmetic and rounded by `narrow::round`, which records the note too.
#[test]
fn heap_half_texels_round_by_the_device_s_conversion() {
    use crate::pipeline::testing::description;
    use crate::pipeline::PrecisionNote;
    let consts = FunctionConstantValues::defaults();
    let entry = EntryRef::Name("k");
    let inputs = LowerInputs::new();
    let cases = [
        ("read", half_read_kernel(), 2),
        (
            "nearest sample",
            sampling_kernel(Sampling::HalfSample(words(false, false))),
            1,
        ),
        (
            "gather",
            sampling_kernel(Sampling::HalfGather(words(false, false))),
            4,
        ),
        (
            "linear sample",
            sampling_kernel(Sampling::HalfSample(words(true, false))),
            4,
        ),
    ];
    let desc = description("moltenvk-m3").expect("description");
    let p = Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone();
    for (name, source, fetches) in &cases {
        let bc = assemble(source);
        for padded in [false, true] {
            let mut inputs = inputs.clone();
            inputs.padded_handles = padded;
            let what = format!("{name}, padded handles {padded}");
            let a = compile_bitcode(&bc, entry, &consts, &p, &inputs, &mut meter(), SPIRV_WORDS)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            if padded {
                assert!(
                    a.precision.contains(&PrecisionNote::DevicePackConversion),
                    "{what}"
                );
                // A read has one fetch per image class. For a constexpr
                // sampler only its chosen footprint needs any fetches.
                let n =
                    crate::pipeline::testing::count_op(&a.module.words, crate::spv::Op::ImageFetch);
                assert_eq!(n, *fetches, "{what}");
                let (plan, _) = typed_module_with(&bc, "k", &p, &inputs).unwrap();
                assert!(
                    plan.families
                        .texture
                        .heap
                        .values()
                        .any(|h| h.padded.is_some()),
                    "{what}"
                );
            }
            assert!(
                a.precision.contains(&PrecisionNote::NativeHalfConversion),
                "{what}: {:?}",
                a.precision
            );
            assert!(
                a.precision.contains(&PrecisionNote::HalfTexelConversion),
                "{what}: {:?}",
                a.precision
            );
        }
    }
}

/// Under `LoweringInputs::padded_handles` a function of any stage that reads, samples or writes
/// plain 2D textures through handles (`pph_accesses`) takes a padded plane's codes, and one that
/// reaches none compiles as without it, on every committed profile. The two interface bits a
/// runtime chooses the content by tell a reader from a writer.
#[test]
fn padded_handles_change_only_the_functions_that_reach_textures_through_handles() {
    let path = metal2vulkan_devtools::engine_dir().join("pph_accesses.ll");
    let bc = llvm_assemble(&path);
    let consts = FunctionConstantValues::defaults();
    let mut ran = 0;
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("profiles") {
        for (entry, reads, writes) in [
            ("pph_handle", true, false),
            ("pph_fragment", true, false),
            ("pph_write", false, true),
            ("pph_slot", false, false),
            ("pph_vertex", false, false),
        ] {
            let what = format!("{entry} on {stem}");
            let compiled = |padded| {
                let mut inputs = LowerInputs::new();
                inputs.padded_handles = padded;
                let entry = EntryRef::Name(entry);
                compile_bitcode(&bc, entry, &consts, &p, &inputs, &mut meter(), SPIRV_WORDS)
            };
            let Ok(plain) = compiled(false) else {
                continue;
            };
            let padded = compiled(true).unwrap_or_else(|e| panic!("{what}: {e}"));
            for a in [&plain, &padded] {
                assert_eq!(a.interface.handle_float_images, reads, "{what}");
                assert_eq!(a.interface.handle_float_writes, writes, "{what}");
                link_and_validate(a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            }
            let same = plain.module.words == padded.module.words;
            assert_eq!(same, !(reads || writes), "{what}");
            let filters = crate::pipeline::PrecisionNote::BicubicFilterArithmetic;
            assert!(!plain.precision.contains(&filters), "{what}");
            assert_eq!(padded.precision.contains(&filters), reads, "{what}");
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// Under `LoweringInputs::alias_handles` a function that writes textures through handles
/// (`pph_accesses`) holds one more store for each form a texture is held in through a view of
/// another format, and one that writes none compiles as without it, on every committed profile.
#[test]
fn alias_handles_change_only_the_functions_that_write_through_handles() {
    use crate::pipeline::testing::count_op;
    use crate::spv::Op;
    let path = metal2vulkan_devtools::engine_dir().join("pph_accesses.ll");
    let bc = llvm_assemble(&path);
    let consts = FunctionConstantValues::defaults();
    let mut ran = 0;
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("profiles") {
        for (entry, writes) in [
            ("pph_handle", false),
            ("pph_fragment", false),
            ("pph_write", true),
            ("pph_slot", false),
            ("pph_vertex", false),
        ] {
            for padded in [false, true] {
                let what = format!("{entry} on {stem}, padded handles {padded}");
                let compiled = |aliased| {
                    let mut inputs = LowerInputs::new();
                    inputs.padded_handles = padded;
                    inputs.alias_handles = aliased;
                    let entry = EntryRef::Name(entry);
                    compile_bitcode(&bc, entry, &consts, &p, &inputs, &mut meter(), SPIRV_WORDS)
                };
                let Ok(plain) = compiled(false) else {
                    continue;
                };
                let aliased = compiled(true).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(aliased.interface.handle_float_writes, writes, "{what}");
                link_and_validate(&aliased, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let same = plain.module.words == aliased.module.words;
                assert_eq!(same, !writes, "{what}");
                let stores = |words: &[u32]| count_op(words, Op::ImageWrite);
                let forms = crate::metal::format::stored_forms(&p).len();
                let more = if writes { forms } else { 0 };
                assert_eq!(
                    stores(&aliased.module.words),
                    stores(&plain.module.words) + more,
                    "{what}"
                );
                assert!(forms >= 4, "{what}: {forms} forms");
                ran += 1;
            }
        }
    }
    assert!(ran > 0);
}
