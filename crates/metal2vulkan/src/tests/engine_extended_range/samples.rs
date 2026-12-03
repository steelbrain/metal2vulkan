//! The extended-range sample kernels the other modules compile (`bicubic`): a sample or gather of
//! `texture2d<T, sample>` slot 0 through a constexpr sampler.

/// How a kernel's sample reaches its sampler.
#[derive(Clone, Copy, Debug)]
pub(super) enum Through {
    /// A constexpr sampler of these AIR state words ([`words`]).
    Constexpr(u64),
}

/// The AIR state words of a constexpr sampler: linear minification and magnification where
/// `linear`, else nearest, no mip filter, address `code` on every axis (0 clamp to zero, or to
/// the border of another color than transparent black; 1 clamp to edge; 2 repeat; 3 mirrored
/// repeat), pixel coordinates where `pixel`, and border color `border` (0 transparent black, 1
/// opaque black, 2 opaque white).
pub(super) fn words(linear: bool, code: u64, pixel: bool, border: u64) -> u64 {
    const BASE: u64 = 0x007b_ff00_0008_0000;
    let f = u64::from(linear);
    BASE | code | code << 3 | code << 6 | f << 9 | f << 11 | u64::from(pixel) << 15 | border << 56
}

/// A kernel sampling `texture2d<T, sample>` slot 0 (`half` texels, or `float`) through `through`
/// at `float2` buffer 0's lane `tid` with constant texel offset `offset`, storing the texel to
/// buffer 1; or with `gather`, gathering its red channel there.
pub(super) fn sample_kernel(
    through: Through,
    half: bool,
    offset: (i32, i32),
    gather: bool,
) -> String {
    let (texel, vec4, size, suffix, out_ty) = if half {
        ("half", "<4 x half>", 8, "v4f16", "half4")
    } else {
        ("float", "<4 x float>", 16, "v4f32", "float4")
    };
    let (state, states, state_md, s, params, sampler_md) = match through {
        Through::Constexpr(w) => (
            format!(
                "@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {w}, i64 0], align 8\n\n"
            ),
            "!air.sampler_states = !{!6}\n",
            "!6 = !{!\"air.sampler_state\", ptr addrspace(2) @__air_sampler_state}\n",
            "@__air_sampler_state",
            "",
            "",
        ),
    };
    let (tid_index, args_md) = match through {
        Through::Constexpr(_) => (3, "!3, !4, !5, !8"),
    };
    let (ox, oy) = offset;
    let (call, decl) = match gather {
        false => (
            format!("@air.sample_texture_2d.{suffix}(ptr addrspace(1) %t, ptr addrspace(2) {s}, <2 x float> %uv, i1 true, <2 x i32> <i32 {ox}, i32 {oy}>, i1 false, float 0.0, float 0.0, i32 0)"),
            format!("@air.sample_texture_2d.{suffix}(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)"),
        ),
        true => (
            format!("@air.gather_texture_2d.{suffix}(ptr addrspace(1) %t, ptr addrspace(2) {s}, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i32 0, i32 0)"),
            format!("@air.gather_texture_2d.{suffix}(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i32, i32)"),
        ),
    };
    format!(
        r#"{state}define void @k(ptr addrspace(1) %t, ptr addrspace(1) %c, ptr addrspace(1) %out{params}, i32 %tid) {{
  %i = zext i32 %tid to i64
  %p = getelementptr inbounds <2 x float>, ptr addrspace(1) %c, i64 %i
  %uv = load <2 x float>, ptr addrspace(1) %p, align 8
  %r = call {{ {vec4}, i8 }} {call}
  %v = extractvalue {{ {vec4}, i8 }} %r, 0
  %q = getelementptr inbounds {vec4}, ptr addrspace(1) %out, i64 %i
  store {vec4} %v, ptr addrspace(1) %q, align {size}
  ret void
}}

declare {{ {vec4}, i8 }} {decl}

!air.kernel = !{{!0}}
{states}!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{{args_md}}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<{texel}, sample>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"c"}}
!5 = !{{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 {size}, !"air.arg_type_align_size", i32 {size}, !"air.arg_type_name", !"{out_ty}", !"air.arg_name", !"out"}}
{state_md}{sampler_md}!8 = !{{i32 {tid_index}, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
"#
    )
}
