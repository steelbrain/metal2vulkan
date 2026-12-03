//! Metal's anisotropic filter: where a sample takes the device's own filter, the module's shape and
//! the notes it records; every module validated by `spirv-val` under its profile. These are shape
//! tests.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::air::abi::{Filter, MipFilter};
use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::device::Device;
use crate::library::FunctionArtifact;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::testing::{compile, link_and_validate, llvm_assemble, profile, AssembleError};

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// A public fixture's constexpr sampler words (bit 63 clear), the base of the states below.
const BASE_WORDS: u64 = 34901797601036873;

const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;

/// The constexpr sampler words of linear filters, mip filter `mip` and `maxAnisotropy` `aniso`.
fn words(mip: MipFilter, aniso: u32) -> u64 {
    let mut s = super::super::constexpr::state_of([BASE_WORDS, 0]).expect("state");
    s.min_filter = Filter::Linear;
    s.mag_filter = Filter::Linear;
    s.mip_filter = mip;
    s.max_anisotropy = aniso;
    super::super::constexpr::state_words(&s)[0]
}

fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-anisotropic-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{body}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}\n{body}"),
    }
}

/// A fragment function sampling `texture2d<float>` slot 0 at its position over 16 at its
/// implicit level, through the constexpr sampler of first state word `words`.
fn constexpr_fragment(words: u64) -> String {
    format!(
        r#"@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {words}, i64 0], align 8

define <4 x float> @k(<4 x float> %pos, ptr addrspace(1) %t) {{
  %xy = shufflevector <4 x float> %pos, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %uv = fmul <2 x float> %xy, <float 6.250000e-02, float 6.250000e-02>
  %r = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, float 0.000000e+00, i32 0)
  %v = extractvalue {{ <4 x float>, i8 }} %r, 0
  ret <4 x float> %v
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.fragment = !{{!0}}
!air.sampler_states = !{{!6}}
!0 = !{{ptr @k, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!5 = !{{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
!6 = !{{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}}
"#
    )
}

/// Committed profile `stem` without `samplerAnisotropy`: every Vulkan sampler is isotropic there,
/// so Metal's anisotropic filter is emulated (the emulation's home), the profile the emulation's
/// shape tests compile under.
fn p(stem: &str) -> DeviceProfile {
    let mut desc = crate::pipeline::testing::description(stem).expect(stem);
    desc.features.remove(&VkFeature::SamplerAnisotropy);
    Device::from_queries(desc).expect(stem).profile().clone()
}

/// Committed profile `stem` as described, `samplerAnisotropy` included: the device's own
/// anisotropic filter.
fn full(stem: &str) -> DeviceProfile {
    profile(stem).expect(stem)
}

fn ok(bc: &[u8], entry: &str, p: &DeviceProfile) -> std::sync::Arc<FunctionArtifact> {
    let a = compile(bc, entry, p).unwrap_or_else(|e| panic!("{entry}: compile: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{entry}: L3: {e}"));
    a
}

/// The count of instructions of opcode `op` in `a`'s module.
fn count(a: &FunctionArtifact, op: u16) -> usize {
    let words = &a.module.words;
    let mut n = 0;
    let mut i = 5;
    while i < words.len() {
        let len = ((words[i] >> 16) as usize).max(1);
        n += usize::from((words[i] & 0xffff) as u16 == op);
        i += len;
    }
    n
}

/// The loops of `a`'s module whose `OpLoopMerge` asks the driver not to unroll them
/// (`LoopControl` `DontUnroll`, `0x2`).
fn dont_unroll_loops(a: &FunctionArtifact) -> usize {
    const OP_LOOP_MERGE: u32 = 246;
    const DONT_UNROLL: u32 = 0x2;
    let words = &a.module.words;
    let mut n = 0;
    let mut i = 5;
    while i < words.len() {
        let len = ((words[i] >> 16) as usize).max(1);
        if words[i] & 0xffff == OP_LOOP_MERGE && len >= 4 {
            n += usize::from(words[i + 3] & DONT_UNROLL != 0);
        }
        i += len;
    }
    n
}

/// A fragment's implicit-level sample through a constexpr sampler of `maxAnisotropy` 3, 8 and 16
/// under a linear mip filter is the device's own sample on a device with `samplerAnisotropy` (the
/// runtime's floor requires it; MoltenVK's here): one implicit-level sample, unrecorded. An
/// isotropic sampler's is untouched too.
#[test]
fn a_constexpr_anisotropic_sample_takes_metals_filter() {
    for aniso in [3, 8, 16] {
        let what = format!("maxAnisotropy {aniso}");
        let Some(bc) = assemble(&what, &constexpr_fragment(words(MipFilter::Linear, aniso))) else {
            return;
        };
        let a = ok(&bc, "k", &full("moltenvk-m3"));
        assert_eq!(
            count(&a, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            1,
            "{what}, MoltenVK"
        );
        assert!(
            !a.precision.contains(&PrecisionNote::AnisotropicFilter),
            "{what}"
        );
    }
    // An isotropic sampler is untouched.
    let Some(bc) = assemble(
        "isotropic",
        &constexpr_fragment(words(MipFilter::Linear, 1)),
    ) else {
        return;
    };
    let a = ok(&bc, "k", &full("lavapipe"));
    assert_eq!(count(&a, OP_IMAGE_SAMPLE_IMPLICIT_LOD), 1, "isotropic");
    assert!(!a.precision.contains(&PrecisionNote::AnisotropicFilter));
}

/// A fragment function sampling slot 0, a texture of AIR type `tex_ty`, at its implicit level
/// through the constexpr sampler of first state word `words`: `call` makes `%v` (a `float4`) of
/// `%uv` (the position over 16) or `%uvw` (`%uv` and 0.5); `decl` is the intrinsic's declaration.
fn out_of_reach_fragment(words: u64, tex_ty: &str, call: &str, decl: &str) -> String {
    format!(
        r#"@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {words}, i64 0], align 8

define <4 x float> @k(<4 x float> %pos, ptr addrspace(1) %t) {{
  %xy = shufflevector <4 x float> %pos, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %uv = fmul <2 x float> %xy, <float 6.250000e-02, float 6.250000e-02>
  %uvw = shufflevector <2 x float> %uv, <2 x float> <float 5.000000e-01, float 5.000000e-01>, <3 x i32> <i32 0, i32 1, i32 2>
  {call}
  ret <4 x float> %v
}}

declare {decl}

!air.fragment = !{{!0}}
!air.sampler_states = !{{!6}}
!0 = !{{ptr @k, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!5 = !{{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"{tex_ty}", !"air.arg_name", !"t"}}
!6 = !{{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}}
"#
    )
}

/// [`out_of_reach_fragment`]'s call and declaration of a cube's implicit-level sample.
const CUBE_CALL: &str = "%r = call { <4 x float>, i8 } @air.sample_texture_cube.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <3 x float> %uvw, i1 false, float 0.0, float 0.0, i32 0)\n  %v = extractvalue { <4 x float>, i8 } %r, 0";
const CUBE_DECL: &str = "{ <4 x float>, i8 } @air.sample_texture_cube.v4f32(ptr addrspace(1), ptr addrspace(2), <3 x float>, i1, float, float, i32)";

/// An implicit-level sample out of the emulation's reach (a cube, a 3D texture, a depth texture, a
/// comparison) through a constexpr sampler of `maxAnisotropy` 8 is the device's own filter, and
/// records `DeviceAnisotropicFilter` (never `AnisotropicFilter`) on every device without
/// `samplerAnisotropy`: the sample stays at its implicit level, with no tap. With the feature
/// (MoltenVK's here) neither note is recorded. The same samples through an isotropic sampler record
/// neither.
#[test]
fn an_anisotropic_sample_out_of_reach_records_the_device_filter() {
    let anisotropic = words(MipFilter::Linear, 8);
    let isotropic = words(MipFilter::Linear, 1);
    // `compare_func::less` in a constexpr sampler's first word.
    let less = |w: u64| w & !(0xf << 16) | 1 << 16;
    let depth = |what: &str| {
        format!(
            "%r = call {{ float, i8 }} @air.{what}(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, i32 1, <2 x float> %uv,{} i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)\n  %f = extractvalue {{ float, i8 }} %r, 0\n  %v = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %f, i64 0",
            if what.starts_with("sample_compare") { " float 0.5," } else { "" }
        )
    };
    let cases: [(&str, u64, u64, &str, String, &str); 4] = [
        (
            "cube",
            anisotropic,
            isotropic,
            "texturecube<float, sample>",
            CUBE_CALL.to_owned(),
            CUBE_DECL,
        ),
        (
            "3d",
            anisotropic,
            isotropic,
            "texture3d<float, sample>",
            "%r = call { <4 x float>, i8 } @air.sample_texture_3d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <3 x float> %uvw, i1 true, <3 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)\n  %v = extractvalue { <4 x float>, i8 } %r, 0".to_owned(),
            "{ <4 x float>, i8 } @air.sample_texture_3d.v4f32(ptr addrspace(1), ptr addrspace(2), <3 x float>, i1, <3 x i32>, i1, float, float, i32)",
        ),
        (
            "depth",
            anisotropic,
            isotropic,
            "depth2d<float, sample>",
            depth("sample_depth_2d.f32"),
            "{ float, i8 } @air.sample_depth_2d.f32(ptr addrspace(1), ptr addrspace(2), i32, <2 x float>, i1, <2 x i32>, i1, float, float, i32)",
        ),
        (
            "compare",
            less(anisotropic),
            less(isotropic),
            "depth2d<float, sample>",
            depth("sample_compare_depth_2d.f32"),
            "{ float, i8 } @air.sample_compare_depth_2d.f32(ptr addrspace(1), ptr addrspace(2), i32, <2 x float>, float, i1, <2 x i32>, i1, float, float, i32)",
        ),
    ];
    for (name, anisotropic, isotropic, tex_ty, call, decl) in &cases {
        let text = out_of_reach_fragment(*anisotropic, tex_ty, call, decl);
        let Some(bc) = assemble(name, &text) else {
            return;
        };
        for stem in ["lavapipe", "amd-780m-radv", "intel-irisxe-anv"] {
            let what = format!("{name}, {stem}");
            let a = ok(&bc, "k", &p(stem));
            assert!(
                a.precision
                    .contains(&PrecisionNote::DeviceAnisotropicFilter),
                "{what}: {:?}",
                a.precision
            );
            assert!(
                !a.precision.contains(&PrecisionNote::AnisotropicFilter),
                "{what}"
            );
            assert_eq!(count(&a, OP_IMAGE_SAMPLE_EXPLICIT_LOD), 0, "{what}");
            assert_eq!(dont_unroll_loops(&a), 0, "{what}");
        }
        let a = ok(&bc, "k", &full("moltenvk-m3"));
        assert!(
            !a.precision
                .contains(&PrecisionNote::DeviceAnisotropicFilter),
            "{name}, MoltenVK"
        );
        let text = out_of_reach_fragment(*isotropic, tex_ty, call, decl);
        let Some(bc) = assemble(name, &text) else {
            return;
        };
        let a = ok(&bc, "k", &p("lavapipe"));
        assert!(
            !a.precision
                .contains(&PrecisionNote::DeviceAnisotropicFilter),
            "{name}, isotropic"
        );
    }
}

/// A kernel sampling `texturecube<float>` slot 0 with explicit gradients through the constexpr
/// sampler of first state word `words`, writing the texel to buffer 0.
fn constexpr_cube_kernel(words: u64) -> String {
    format!(
        r#"@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {words}, i64 0], align 8

define void @k(ptr addrspace(1) %t, ptr addrspace(1) %o, i32 %gid) {{
  %xf = uitofp i32 %gid to float
  %y = fmul float %xf, 1.562500e-02
  %d = insertelement <3 x float> <float 1.000000e+00, float 0.000000e+00, float -5.000000e-01>, float %y, i64 1
  %r = call {{ <4 x float>, i8 }} @air.sample_texture_cube_grad.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <3 x float> %d, <3 x float> <float 0.000000e+00, float 2.500000e-01, float 0.000000e+00>, <3 x float> <float 0.000000e+00, float 0.000000e+00, float 3.125000e-02>, float 0.000000e+00, i32 0)
  %v = extractvalue {{ <4 x float>, i8 }} %r, 0
  %p = getelementptr <4 x float>, ptr addrspace(1) %o, i32 %gid
  store <4 x float> %v, ptr addrspace(1) %p, align 16
  ret void
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_cube_grad.v4f32(ptr addrspace(1), ptr addrspace(2), <3 x float>, <3 x float>, <3 x float>, float, i32)

!air.kernel = !{{!0}}
!air.sampler_states = !{{!6}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube<float, sample>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"o"}}
!5 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!6 = !{{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}}
"#
    )
}

/// A cube's explicit gradients through a constexpr sampler of `maxAnisotropy` 8 or 1 under a
/// linear mip filter keep the device's own gradient sample on `moltenvk-m3`, whose sampler is
/// anisotropic: Vulkan's rule's form, recorded as `CubeGradientFootprint`, with no level query and
/// no `AnisotropicFilter`.
#[test]
fn a_cubes_explicit_gradients_take_metals_level_and_taps() {
    const GRAD: u32 = 0x4;
    for aniso in [8, 1] {
        let what = format!("maxAnisotropy {aniso}, moltenvk-m3");
        let Some(bc) = assemble(
            &what,
            &constexpr_cube_kernel(words(MipFilter::Linear, aniso)),
        ) else {
            return;
        };
        let a = ok(&bc, "k", &full("moltenvk-m3"));
        assert_eq!(count(&a, OP_IMAGE_SAMPLE_EXPLICIT_LOD), 1, "{what}");
        assert_eq!(count(&a, OP_IMAGE_QUERY_LEVELS), 0, "{what}");
        assert_eq!(gradient_masks(&a), vec![GRAD], "{what}");
        assert!(
            !a.precision.contains(&PrecisionNote::AnisotropicFilter),
            "{what}: {:?}",
            a.precision
        );
        // Vulkan's rule's form, the device's reading.
        assert!(
            a.precision.contains(&PrecisionNote::CubeGradientFootprint),
            "{what}: {:?}",
            a.precision
        );
    }
}

/// The `Grad` and `Lod` bits of each `OpImageSampleExplicitLod`'s image operands in `a`'s module.
fn gradient_masks(a: &FunctionArtifact) -> Vec<u32> {
    let words = &a.module.words;
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = ((words[i] >> 16) as usize).max(1);
        if (words[i] & 0xffff) as u16 == OP_IMAGE_SAMPLE_EXPLICIT_LOD && len > 5 {
            out.push(words[i + 5] & 0x6);
        }
        i += len;
    }
    out
}
