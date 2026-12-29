//! Patch draws: a render pipeline state whose vertex function is post-tessellation, and its
//! draws.
//!
//! Under a device cfg, on every device of the cfg's kind, of the owned fixture
//! `engine/tessellation.ll`'s `tess_triangle_points` (a triangle patch of three control points a
//! vertex descriptor fetches, and a per-patch tint), with a fragment function that writes the
//! colour it is given:
//! - two patches drawn, fractional odd up to 64, with their factors 8 bytes into the factor
//!   buffer past bytes of zero: the first covers the top half of clip space in its tint, and the
//!   second, whose first edge factor is 0, is culled. The pass is one submission, its barrier and
//!   its pass, and makes no pipeline and copies no byte of the runtime's own.
//! - the same patches with their control points copied into the bound vertex buffer by a blit
//!   earlier in the command buffer: the fetch reads the copied bytes, the pass's first barrier
//!   ordering the copy before it, and the state reads, writes and reaches nothing past its bound
//!   slots.
//! - the same patches of a post-tessellation function whose fields pass its push window (16 more
//!   buffer arguments, written here): its parameter block survives the control stage's placement
//!   of the vertex stage, and every buffer's address and bounds reach the function from it.
//! - the same patches behind a fragment function whose fields fill the push range (4 to 24 buffer
//!   arguments, written here): the state is made, as Metal makes it, with the control stage's
//!   range at 0 below the post-tessellation function's window, and the fragment function's fields
//!   past the range in its block.
//! - what Metal refuses is refused: a patch draw with a plain state, a plain draw with a patch
//!   state, a patch draw with no factor buffer, factors at an odd byte, a patch index buffer's
//!   offset not a multiple of 4, a control-point index buffer's offset not a multiple of its
//!   index size, and a patch draw whose state's control-point index type does not match it
//!   (`drawPatches` with one, `drawIndexedPatches` without). What the runtime does not build is a
//!   gap: a per-instance factor step and an enabled factor scale.
//! - the user-space instructions a patch draw retires, and against a plain draw's, printed per draw
//!   in an optimised build where the kernel offers the counter (Linux), without the validation
//!   layer: a patch draw that changes nothing records what a plain draw records.
//! - the owned fixture `engine/tess_draw_bases.ll`'s `draw_bases_after_tessellation`, its state's
//!   rasterization disabled: each patch of each instance of a draw from a base instance of 3,
//!   direct and indirect, writes its patch id, its instance id and the draw's base instance.
//! - the owned fixture `shader_programs/patch_simd_groups.ll`: a post-tessellation function's
//!   SIMD-group and quad-group functions, in the evaluation stage's subgroups, or refused, naming
//!   that stage.
//! - the owned fixture `engine/tess_primitive_ids.ll`: a fragment function's `[[primitive_id]]`
//!   behind a post-tessellation function reads its patch's position in the draw, patch start
//!   included, in every instance, and under a patch index buffer too, where its `[[patch_id]]`
//!   is the buffer's word there.
//! - the owned fixture `engine/tess_indexed_patches.ll`: under each control-point index type
//!   (`drawPatches` without one, `drawIndexedPatches` with `UInt16` and `UInt32`), with and
//!   without a patch index buffer, direct and indirect, each patch reads its control points
//!   through the control-point index buffer, its patch index through the patch index buffer, and
//!   its factors at its position.
//! - the patches of `tess_triangle_points` with their control points' layout at
//!   `MTLBufferLayoutStrideDynamic`: each control point is fetched at the stride its bind set.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{
        each_device, each_device_and_without, each_device_with, on_each_device, push_window_128,
        Options, Without,
    };
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, state, target, texels, vertices,
        Buffers, BLACK, BLUE, GREEN, SIDE,
    };
    use crate::tests::no_constexpr_samplers;
    use crate::tests::skips::skipped;
    use crate::tests::small_draws::on_device::a_cpu;
    use crate::{
        Buffer, ColorAttachmentDescriptor, Device, DeviceOptions, Error, FunctionDescriptor, Gap,
        Library, PatchIndexBuffers, PixelFormat, PrimitiveType, Refusal, RenderPipelineDescriptor,
        RenderPipelineKind, StageSource, TextureUsage, TriangleFillMode,
    };
    use metal2vulkan::metal::{
        TessellationControlPointIndexType, TessellationFactorStepFunction,
        TessellationPartitionMode, VertexFormat, VertexStepFunction, Winding,
    };
    use metal2vulkan::pipeline::{
        TessellationDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
        VertexDescriptor,
    };
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble_text};

    /// A fragment function that writes its `user(locn0)` colour.
    const FRAGMENT: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @tess_fragment(<4 x float> %0) local_unnamed_addr #0 {
  ret <4 x float> %0
}

attributes #0 = { mustprogress nofree nosync nounwind willreturn memory(none) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.fragment = !{!9}
!air.compile_options = !{!14, !15}
!air.version = !{!16}
!air.language_version = !{!17}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @tess_fragment, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{!13}
!13 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!14 = !{!"air.compile.denorms_disable"}
!15 = !{!"air.compile.fast_math_enable"}
!16 = !{i32 2, i32 8, i32 0}
!17 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// The buffer arguments of [`wide_vertex`]'s function.
    const WIDE: u32 = 16;

    /// [`wide_fragment`]'s text but its buffer arguments, their reads and their metadata.
    const WIDE_FRAGMENT_TEMPLATE: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @tess_wide_fragment(<4 x float> %0ARGS) local_unnamed_addr #0 {
READS  ret <4 x float> SUM
}

attributes #0 = { mustprogress nofree nosync nounwind willreturn memory(read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.fragment = !{!9}
!air.compile_options = !{!14, !15}
!air.version = !{!16}
!air.language_version = !{!17}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @tess_wide_fragment, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{!13BUFFERS}
!13 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!14 = !{!"air.compile.denorms_disable"}
!15 = !{!"air.compile.fast_math_enable"}
!16 = !{i32 2, i32 8, i32 0}
!17 = !{!"Metal", i32 4, i32 0, i32 0}
BUFFER_META"#;

    /// The buffer arguments of each of [`wide_fragment`]'s functions in a push window of
    /// `window` bytes: the narrowest pushes every field. At 256 bytes, behind a post-tessellation
    /// function whose window started at 0, 19 would end the pair's fields at 252, where the
    /// factors' 8-byte address no longer fits above them, and the widest spills; at 128 bytes
    /// every wider one spills.
    fn fragment_widths(window: u32) -> [u32; 4] {
        match window {
            256 => [4, 12, 19, 24],
            128 => [1, 2, 3, 12],
            other => panic!("no fragment widths for a push window of {other} bytes"),
        }
    }

    /// A fragment function that writes its `user(locn0)` colour plus `width` `float4` buffer
    /// arguments at indices 0 and on, each read at element 0, a read checked against the
    /// buffer's bounds.
    pub(crate) fn wide_fragment(width: u32) -> String {
        let args: String = (0..width)
            .map(|k| {
                format!(
                    r#", ptr addrspace(1) noundef readonly align 16 captures(none) "air-buffer-no-alias" %f{k}"#
                )
            })
            .collect();
        let mut reads = String::new();
        let mut sum = "%0".to_owned();
        for k in 0..width {
            reads += &format!(
                "  %v{k} = load <4 x float>, ptr addrspace(1) %f{k}, align 16\n  \
                 %s{k} = fadd fast <4 x float> {sum}, %v{k}\n"
            );
            sum = format!("%s{k}");
        }
        let buffers: String = (0..width).map(|k| format!(", !{}", 30 + k)).collect();
        let meta: String = (0..width)
            .map(|k| {
                format!(
                    "!{} = !{{i32 {}, !\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, \
                     !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 16, \
                     !\"air.arg_type_align_size\", i32 16, !\"air.arg_type_name\", !\"float4\", \
                     !\"air.arg_name\", !\"f{k}\"}}\n",
                    30 + k,
                    1 + k
                )
            })
            .collect();
        WIDE_FRAGMENT_TEMPLATE
            .replace("ARGS", &args)
            .replace("READS", &reads)
            .replace("SUM", &sum)
            .replace("BUFFERS", &buffers)
            .replace("BUFFER_META", &meta)
    }

    /// [`wide_vertex`]'s text but its buffer arguments, their reads and their metadata.
    const WIDE_TEMPLATE: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, <4 x float> }> @tess_wide_points(ptr %0, <4 x float> %1, <3 x float> noundef %2, i32 noundef %3ARGS) local_unnamed_addr #0 {
  %5 = tail call { <4 x float>, <2 x half>, <4 x i8> } @_Z12ControlPoint.MTL_CONTROL_POINT_FN(i32 0, ptr %0) #4
  %6 = extractvalue { <4 x float>, <2 x half>, <4 x i8> } %5, 0
  %7 = shufflevector <3 x float> %2, <3 x float> undef, <4 x i32> zeroinitializer
  %8 = fmul fast <4 x float> %6, %7
  %9 = tail call { <4 x float>, <2 x half>, <4 x i8> } @_Z12ControlPoint.MTL_CONTROL_POINT_FN(i32 1, ptr %0) #4
  %10 = extractvalue { <4 x float>, <2 x half>, <4 x i8> } %9, 0
  %11 = shufflevector <3 x float> %2, <3 x float> undef, <4 x i32> <i32 1, i32 1, i32 1, i32 1>
  %12 = fmul fast <4 x float> %10, %11
  %13 = fadd fast <4 x float> %12, %8
  %14 = tail call { <4 x float>, <2 x half>, <4 x i8> } @_Z12ControlPoint.MTL_CONTROL_POINT_FN(i32 2, ptr %0) #4
  %15 = extractvalue { <4 x float>, <2 x half>, <4 x i8> } %14, 0
  %16 = shufflevector <3 x float> %2, <3 x float> undef, <4 x i32> <i32 2, i32 2, i32 2, i32 2>
  %17 = fmul fast <4 x float> %15, %16
  %18 = fadd fast <4 x float> %13, %17
  %19 = tail call fast float @air.convert.f.f32.u.i32(i32 %3) #3
  %20 = insertelement <4 x float> poison, float %19, i64 0
  %21 = shufflevector <4 x float> %20, <4 x float> poison, <4 x i32> zeroinitializer
  %22 = fadd fast <4 x float> %21, %1
  %i = zext i32 %3 to i64
READS  %23 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %18, 0
  %24 = insertvalue <{ <4 x float>, <4 x float> }> %23, <4 x float> SUM, 1
  ret <{ <4 x float>, <4 x float> }> %24
}

declare { <4 x float>, <2 x half>, <4 x i8> } @_Z12ControlPoint.MTL_CONTROL_POINT_FN(i32, ptr) local_unnamed_addr #2 section "air.externally_defined"

declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #1

attributes #0 = { convergent mustprogress nofree nounwind willreturn memory(read) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #2 = { convergent mustprogress nofree nounwind willreturn memory(read) }
attributes #3 = { nounwind willreturn memory(none) }
attributes #4 = { convergent nounwind willreturn memory(read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.vertex = !{!9}
!air.compile_options = !{!23, !24}
!air.version = !{!25}
!air.language_version = !{!26}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @tess_wide_points, !10, !13, !22}
!10 = !{!11, !12}
!11 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!12 = !{!"air.vertex_output", !"user(locn0)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!13 = !{!14, !19, !20, !21BUFFERS}
!14 = !{i32 0, !"air.patch_control_point_input", !15, !16, !17, !18}
!15 = !{!"air.patch_control_point_function", ptr @_Z12ControlPoint.MTL_CONTROL_POINT_FN}
!16 = !{!"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!17 = !{!"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"half2", !"air.arg_name", !"uv", !"air.arg_unused"}
!18 = !{!"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"uchar4", !"air.arg_name", !"color", !"air.arg_unused"}
!19 = !{i32 1, !"air.patch_input", !"air.location_index", i32 5, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"tint"}
!20 = !{i32 2, !"air.position_in_patch", !"air.arg_type_name", !"float3", !"air.arg_name", !"bc"}
!21 = !{i32 3, !"air.instance_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"instance"}
!22 = !{!"air.patch", !"triangle", !"air.patch_control_point", i32 3}
!23 = !{!"air.compile.denorms_disable"}
!24 = !{!"air.compile.fast_math_enable"}
!25 = !{i32 2, i32 8, i32 0}
!26 = !{!"Metal", i32 4, i32 0, i32 0}
BUFFER_META"#;

    /// A post-tessellation function whose fields pass the vertex function's push window:
    /// `tess_triangle_points` without the control points' `half2` (its control points and its
    /// patch's tint), plus [`WIDE`] `float4` buffer arguments at indices 2 and on, each read at
    /// the instance's element, a read checked against the buffer's bounds, and added into the
    /// colour.
    fn wide_vertex() -> String {
        let args: String = (0..WIDE)
            .map(|k| {
                format!(
                    r#", ptr addrspace(1) noundef readonly align 16 captures(none) "air-buffer-no-alias" %b{k}"#
                )
            })
            .collect();
        let mut reads = String::new();
        let mut sum = "%22".to_owned();
        for k in 0..WIDE {
            reads += &format!(
                "  %p{k} = getelementptr inbounds <4 x float>, ptr addrspace(1) %b{k}, i64 %i\n  \
                 %v{k} = load <4 x float>, ptr addrspace(1) %p{k}, align 16\n  \
                 %s{k} = fadd fast <4 x float> {sum}, %v{k}\n"
            );
            sum = format!("%s{k}");
        }
        let buffers: String = (0..WIDE).map(|k| format!(", !{}", 30 + k)).collect();
        let meta: String = (0..WIDE)
            .map(|k| {
                format!(
                    "!{} = !{{i32 {}, !\"air.buffer\", !\"air.location_index\", i32 {}, i32 1, \
                     !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 16, \
                     !\"air.arg_type_align_size\", i32 16, !\"air.arg_type_name\", !\"float4\", \
                     !\"air.arg_name\", !\"b{k}\"}}\n",
                    30 + k,
                    4 + k,
                    2 + k
                )
            })
            .collect();
        WIDE_TEMPLATE
            .replace("ARGS", &args)
            .replace("READS", &reads)
            .replace("SUM", &sum)
            .replace("BUFFERS", &buffers)
            .replace("BUFFER_META", &meta)
    }

    /// The half-precision factors of one triangle patch: three edges, then the inside.
    fn factors(edges: [u16; 3], inside: u16) -> Vec<u8> {
        [edges[0], edges[1], edges[2], inside]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect()
    }

    /// 1, 3, 5, 7 and 4 in half precision.
    const ONE: u16 = 0x3c00;
    const THREE: u16 = 0x4200;
    const FIVE: u16 = 0x4500;
    const SEVEN: u16 = 0x4700;
    const FOUR: u16 = 0x4400;

    /// The fixture's post-tessellation function and the fragment function.
    pub(crate) fn libraries() -> (Library, Library) {
        let vertex = library(&engine_dir().join("tessellation.ll"));
        let fragment =
            Library::from_air(&llvm_assemble_text(FRAGMENT)).expect("the fragment library");
        (vertex, fragment)
    }

    /// `tess_triangle_points` with the fragment function into one RGBA8 attachment: control
    /// points of a position, a `half2` and a `uchar4` 24 bytes apart in buffer 0, a tint per patch
    /// in buffer 1; fractional odd up to 64, counter-clockwise, factors per patch.
    pub(crate) fn patches(libraries: &(Library, Library)) -> RenderPipelineDescriptor {
        let (vertex, fragment) = libraries;
        let function = |library: &Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(vertex, "tess_triangle_points"));
        d.fragment = Some(function(fragment, "tess_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let mut v = VertexDescriptor::new();
        for (a, format, offset, buffer) in [
            (0, VertexFormat::Float4, 0, 0),
            (1, VertexFormat::Half2, 16, 0),
            (2, VertexFormat::UChar4, 20, 0),
            (5, VertexFormat::Float4, 0, 1),
        ] {
            v.attributes
                .insert(a, VertexAttributeDescriptor::new(format, offset, buffer));
        }
        let mut points = VertexBufferLayoutDescriptor::new(Some(24));
        points.step_function = VertexStepFunction::PerPatchControlPoint;
        let mut tints = VertexBufferLayoutDescriptor::new(Some(16));
        tints.step_function = VertexStepFunction::PerPatch;
        v.layouts.insert(0, points);
        v.layouts.insert(1, tints);
        d.vertex_descriptor = Some(v);
        let mut t = TessellationDescriptor::default();
        // Metal's default step is constant: every patch would read the first patch's factors.
        t.factor_step_function = TessellationFactorStepFunction::PerPatch;
        t.partition_mode = TessellationPartitionMode::FractionalOdd;
        t.max_tessellation_factor = 64;
        t.output_winding_order = Winding::CounterClockwise;
        d.tessellation = Some(t);
        d
    }

    /// The tessellation state of `d`, a state of [`patches`].
    pub(crate) fn tessellation(d: &mut RenderPipelineDescriptor) -> &mut TessellationDescriptor {
        d.tessellation.as_mut().expect("a tessellation state")
    }

    /// The two patches' control points and tints, and their factor buffer: the top half of clip
    /// space (y up) in green, factors 3, 5, 7 and 4, then the whole of it in blue with a first
    /// edge factor of 0; the factors 8 bytes past bytes of zero.
    pub(crate) fn patch_buffers(
        device: &Device,
        buffers: &mut Buffers,
    ) -> (Buffer, Buffer, Buffer) {
        let top = [[-1.0, 0.0], [3.0, 0.0], [-1.0, 4.0]];
        let whole = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
        let points: Vec<u8> = [top, whole]
            .iter()
            .flatten()
            .flat_map(|[x, y]| {
                let mut point = floats(&[*x, *y, 0.0, 1.0]);
                // The control point's `half2` (added to the position's x) and its unread colour.
                point.extend([0; 4]);
                point.extend([0xff; 4]);
                point
            })
            .collect();
        let tints = floats(&[GREEN, BLUE].concat());
        let factor_bytes = [
            vec![0; 8],
            factors([THREE, FIVE, SEVEN], FOUR),
            factors([0, FIVE, SEVEN], FOUR),
        ]
        .concat();
        (
            buffers.of(device, &points),
            buffers.of(device, &tints),
            buffers.of(device, &factor_bytes),
        )
    }

    /// Two patches draw where their control points put them, from factors at an offset; the
    /// second, whose edge factor is 0, is culled. One submission, one barrier, one pass, no
    /// pipeline made and no byte copied.
    #[test]
    fn every_device_draws_patches_from_their_factors() {
        let libraries = libraries();
        let d = patches(&libraries);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (points, tints, factors) = patch_buffers(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            // The upload that moves the new target to its home layout, in a submission apart.
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            ran(name, &first);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
            draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
            draw(encoder.draw_patches(3, 0, 2, None, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                    after.pipelines_created - before.pipelines_created,
                    after.bytes_copied - before.bytes_copied,
                ),
                (1, 1, 1, 0, 0),
                "{name}: submissions, barriers, passes, pipelines made, bytes copied"
            );
            let want = texels(|_, y| if y < 4 { GREEN } else { BLACK });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: two patches drawn, the second culled; 1 barrier, no pipeline made");
        });
    }

    /// Under fill mode `Lines` a patch's edges draw at the encoder's line width where the device
    /// has `wideLines`, and 1 pixel wide where it does not: one triangle, factors of 1, whose
    /// lower edge lies between rows 3 and 4. At width 4 the edge covers rows 2 to 5, so row 5,
    /// below the triangle, is drawn at that width alone.
    #[test]
    fn every_device_draws_patches_edges_at_the_line_width() {
        let libraries = libraries();
        let d = patches(&libraries);
        each_device_and_without(Without::WideLines, |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let points: Vec<u8> = [[-0.75, 0.0], [0.75, 0.0], [0.0, 0.9]]
                .iter()
                .flat_map(|[x, y]| {
                    let mut point = floats(&[*x, *y, 0.0, 1.0]);
                    point.extend([0; 4]);
                    point.extend([0xff; 4]);
                    point
                })
                .collect();
            let points = buffers.of(&device, &points);
            let tints = buffers.of(&device, &floats(&GREEN));
            let factors = buffers.of(&device, &factors([ONE; 3], ONE));
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let wide = device.core().capabilities.wide_lines;
            for (width, below) in [(4.0, wide), (1.0, false)] {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
                draw(encoder.set_tessellation_factor_buffer(Some(&factors), 0, 0));
                let lines = encoder.set_triangle_fill_mode(TriangleFillMode::Lines);
                if lines.is_err() {
                    encoder.end_encoding();
                    skipped(name, "no patches drawn as their edges");
                    return;
                }
                encoder.set_line_width(width);
                draw(encoder.draw_patches(3, 0, 1, None, 1, 0));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let texels = read(&color, 4);
                // Column 4's rows whose green is drawn.
                let rows: Vec<u32> = (0..SIDE)
                    .filter(|y| texels[((y * SIDE + 4) * 4 + 1) as usize] != 0)
                    .collect();
                println!("wide_lines: {name}: a patch's edges at width {width}: rows {rows:?}");
                assert!(rows.contains(&3) || rows.contains(&4), "{name}: {rows:?}");
                assert_eq!(rows.contains(&5), below, "{name}: width {width}: {rows:?}");
            }
        });
    }

    /// [`every_device_draws_patches_from_their_factors`]'s patches with their control points
    /// copied by a blit, earlier in the same command buffer, into the vertex buffer the draw
    /// binds, which held bytes of zero: the draw fetches the copied control points, and the
    /// patches draw as that test's (control points of zero would cover no pixel). The state's
    /// functions read, write and reach nothing past their bound slots, since the control-point
    /// fetch reads only its stage-in buffers: the copy reaches the fetch through the bound vertex
    /// buffer alone. What orders the copy before the fetch is the pass's first barrier, which runs
    /// the pass after every earlier command of its command buffer whatever its state's facts and
    /// slots (`crate::render_encoder`): the pass records one, and the texels go wrong only
    /// without it.
    #[test]
    fn every_device_fetches_control_points_a_blit_wrote_before_the_pass() {
        let libraries = libraries();
        let d = patches(&libraries);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let draws = &state.inner.compiled.draws;
            assert_eq!(
                (
                    draws.reads_unbound,
                    draws.writes_unbound,
                    draws.unbound_storage,
                    draws.reaches_unbound,
                ),
                (false, false, false, false),
                "{name}: unbound reads, writes, storage textures and reach"
            );
            let mut buffers = Buffers::new(&device);
            let (staged, tints, factors) = patch_buffers(&device, &mut buffers);
            let points = buffers.of(&device, &vec![0; staged.length() as usize]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = (command_buffer.blit_command_encoder()).expect("a blit encoder");
            (blit.copy_from_buffer_to_buffer(&staged, 0, &points, 0, staged.length()))
                .unwrap_or_else(|error| panic!("{name}: the copy: {error}"));
            blit.end_encoding();
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
            draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
            draw(encoder.draw_patches(3, 0, 2, None, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                after.pass_start_barriers - before.pass_start_barriers,
                0,
                "{name}: the pass's first barrier: the copy's own last orders the copy before it"
            );
            let want = texels(|_, y| if y < 4 { GREEN } else { BLACK });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: control points a blit copied before the pass fetched");
        });
    }

    /// A control point's attribute on a layout of the `Constant` step function (rate 0) reads the
    /// layout's one element at the attribute's offset for every control point of every patch, as
    /// Metal reads it (an Apple M3 Max reads element 0 for each control point): [`patches`] with
    /// the `half2` that shifts the third control point's x from buffer 2 at offset 4, 8-byte
    /// elements. Element 0's `half2` there is 0, and element `e`'s is `e` (`e` up to 5, every
    /// control point of both patches), with 5 at offset 0, so a control point that reads another
    /// element, or the element's first bytes, moves the first patch off the top half of clip
    /// space. The patches draw as [`every_device_draws_patches_from_their_factors`]'s.
    #[test]
    fn every_device_reads_a_constant_layout_s_one_element_at_each_control_point() {
        let libraries = libraries();
        let mut d = patches(&libraries);
        let v = d.vertex_descriptor.as_mut().expect("a vertex descriptor");
        v.attributes
            .insert(1, VertexAttributeDescriptor::new(VertexFormat::Half2, 4, 2));
        let mut constant = VertexBufferLayoutDescriptor::new(Some(8));
        constant.step_function = VertexStepFunction::Constant;
        constant.step_rate = 0;
        v.layouts.insert(2, constant);
        // half 0, 1, 2, 3, 4 and 5.
        let halves: [u16; 6] = [0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500];
        let shifts: Vec<u8> = halves
            .iter()
            .flat_map(|h| [FIVE.to_le_bytes(), [0; 2], h.to_le_bytes(), [0; 2]].concat())
            .collect();
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (points, tints, factors) = patch_buffers(&device, &mut buffers);
            let shifts = buffers.of(&device, &shifts);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
            draw(encoder.set_vertex_buffer(Some(&shifts), 0, 2));
            draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
            draw(encoder.draw_patches(3, 0, 2, None, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let want = texels(|_, y| if y < 4 { GREEN } else { BLACK });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: every control point read the Constant layout's one element");
        });
    }

    /// [`patches`] with its control points' layout at `MTLBufferLayoutStrideDynamic`: the
    /// post-tessellation function fetches them at the stride their bind set, which a patch draw
    /// pushes. Bound at 24 by `set_vertex_buffer_with_attribute_stride`, the patches draw as
    /// [`every_device_draws_patches_from_their_factors`]'s; bound by `set_vertex_buffer`, at a
    /// stride of 0, every control point reads the first, and the patches cover no pixel.
    #[test]
    fn every_device_fetches_control_points_at_the_stride_their_bind_set() {
        let libraries = libraries();
        let mut d = patches(&libraries);
        let v = d.vertex_descriptor.as_mut().expect("a vertex descriptor");
        let mut points = VertexBufferLayoutDescriptor::new(None);
        points.step_function = VertexStepFunction::PerPatchControlPoint;
        v.layouts.insert(0, points);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            for stride in [24, 0] {
                let mut buffers = Buffers::new(&device);
                let (points, tints, factors) = patch_buffers(&device, &mut buffers);
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let queue = device.new_command_queue(4).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(match stride {
                    0 => encoder.set_vertex_buffer(Some(&points), 0, 0),
                    _ => {
                        encoder.set_vertex_buffer_with_attribute_stride(Some(&points), 0, stride, 0)
                    }
                });
                draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
                draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
                draw(encoder.draw_patches(3, 0, 2, None, 1, 0));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let want = texels(|_, y| if y < 4 && stride == 24 { GREEN } else { BLACK });
                assert_eq!(read(&color, 4), want, "{name}: stride {stride}: the texels");
            }
            println!("{name}: control points fetched at the stride their bind set, 24 and 0");
        });
    }

    /// `drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:`
    /// reads `MTLDrawPatchIndirectArguments` (two patches from patch 0, one instance, base
    /// instance 0), 4 bytes into its buffer, as `vkCmdDrawIndirect`'s command, the patch count
    /// the draw's vertex count: the patches draw as
    /// [`every_device_draws_patches_from_their_factors`]'s.
    #[test]
    fn every_device_draws_patches_from_indirect_arguments() {
        let libraries = libraries();
        let d = patches(&libraries);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (points, tints, factors) = patch_buffers(&device, &mut buffers);
            let words: Vec<u8> = [0xeeee_eeee_u32, 2, 1, 0, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let arguments = buffers.of(&device, &words);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
            draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
            draw(encoder.draw_patches_indirect(3, None, &arguments, 4));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let want = texels(|_, y| if y < 4 { GREEN } else { BLACK });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: two patches drawn from indirect arguments, the second culled");
        });
    }

    /// A post-tessellation function reads the draw's `[[base_instance]]` beside its
    /// `[[instance_id]]` (the owned fixture `engine/tess_draw_bases.ll`'s
    /// `draw_bases_after_tessellation`, its state's rasterization disabled): two triangle patches
    /// of two instances from base instance 3, drawn directly and from
    /// `MTLDrawPatchIndirectArguments`, every factor 1. Each patch `pid` of instance `iid` writes
    /// `pid`, `iid`, the base instance and 1 to slot `(iid % 4) * 8 + pid % 8`, as an Apple M3 Max
    /// writes them (instance ids 3 and 4, base instance 3 for each patch), and no other slot is
    /// written.
    #[test]
    fn every_device_reads_a_patch_draw_s_base_instance_after_tessellation() {
        let d = slot_patches(TessellationFactorStepFunction::PerPatch);
        let (count, instances, base) = (2u32, 2u32, 3u32);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let factors = buffers.of(
                &device,
                &[factors([ONE; 3], ONE), factors([ONE; 3], ONE)].concat(),
            );
            let words: Vec<u8> = [count, instances, 0, base]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let arguments = buffers.of(&device, &words);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for indirect in [false, true] {
                let out = buffers.of(&device, &[0u8; 32 * 16]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&out), 0, 0));
                draw(encoder.set_tessellation_factor_buffer(Some(&factors), 0, 0));
                if indirect {
                    draw(encoder.draw_patches_indirect(3, None, &arguments, 0));
                } else {
                    draw(encoder.draw_patches(3, 0, count, None, instances, base));
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds 32 slots of four words, which the finished draw wrote
                // and whose writes reach the host.
                let words =
                    unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 32 * 4) };
                let mut want = [0u32; 32 * 4];
                for iid in base..base + instances {
                    for pid in 0..count {
                        let slot = ((iid % 4) * 8 + pid % 8) as usize;
                        want[slot * 4..slot * 4 + 4].copy_from_slice(&[pid, iid, base, 1]);
                    }
                }
                assert_eq!(words, want, "{name}: indirect {indirect}: the slots");
            }
            println!("{name}: each patch of each instance read the draw's base instance");
        });
    }

    /// A post-tessellation function's SIMD-group and quad-group functions run in the subgroups of
    /// the tessellation evaluation stage (the owned fixture `shader_programs/patch_simd_groups.ll`):
    /// two quad patches at factor 8, whose vertices all hold one value. Every vertex gets that
    /// value back from each reduction of it, and the sizes of the groups, each added by its first
    /// vertex, add up to the vertices, however the device packs them. A device that lists no
    /// subgroups in that stage refuses the function, naming the stage.
    #[test]
    fn every_device_runs_simd_groups_after_tessellation_or_names_the_stage_it_lacks() {
        let library = library(&fixtures_dir().join("shader_programs/patch_simd_groups.ll"));
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            library.function("patch_simd_groups").expect("the function"),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        let mut t = TessellationDescriptor::default();
        t.partition_mode = TessellationPartitionMode::Integer;
        t.max_tessellation_factor = 16;
        d.tessellation = Some(t);
        each_device(|name, _, device| {
            let evaluation = device.core().translator.profile().subgroups().evaluation;
            if !evaluation.supported {
                let refused = device.new_render_pipeline_state(&d, no_constexpr_samplers);
                let Err(Error::Translation { error, .. }) = refused else {
                    panic!("{name}: {:?}", refused.map(|_| ()));
                };
                let said = format!("{error:?}");
                assert!(said.contains("SubgroupEvaluationStage"), "{name}: {said}");
                println!("{name}: refused, naming the evaluation stage");
                return;
            }
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            // `MTLQuadTessellationFactorsHalf`: four edges and two insides, each 8.
            let factors = buffers.of(&device, &[0x4800u16.to_le_bytes(); 12].concat());
            let out = buffers.of(&device, &[0u8; 16]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let done = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            done(encoder.set_render_pipeline_state(&state));
            done(encoder.set_vertex_buffer(Some(&out), 0, 0));
            done(encoder.set_tessellation_factor_buffer(Some(&factors), 0, 0));
            done(encoder.draw_patches(4, 0, 2, None, 1, 3));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds four words, which the finished draw wrote and whose writes
            // reach the host.
            let words = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 4) };
            let [vertices, held, members, groups] = words else {
                panic!("{name}: {words:?}");
            };
            println!("{name}: {vertices} vertices in {groups} SIMD-groups");
            // Nine points a side of each patch, the least the device can run.
            assert!(*vertices >= 2 * 81, "{name}: {words:?}");
            assert_eq!((held, members), (vertices, vertices), "{name}: {words:?}");
            assert!(*groups >= vertices.div_ceil(32), "{name}: {words:?}");
        });
    }

    /// `draw_bases_after_tessellation` (the owned fixture `engine/tess_draw_bases.ll`) with its
    /// rasterization disabled, under integer partitioning up to 16 and factor step `step`: each
    /// patch the factors do not cull writes one slot ([`drawn_slots`]).
    fn slot_patches(step: TessellationFactorStepFunction) -> RenderPipelineDescriptor {
        let engine = library(&engine_dir().join("tess_draw_bases.ll"));
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            (engine.function("draw_bases_after_tessellation")).expect("the function"),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        let mut t = TessellationDescriptor::default();
        t.factor_step_function = step;
        t.partition_mode = TessellationPartitionMode::Integer;
        t.max_tessellation_factor = 16;
        d.tessellation = Some(t);
        d
    }

    /// The patches, each an instance and a patch index, whose slot of `out` a
    /// [`slot_patches`] draw wrote, in the slots' order.
    fn drawn_slots(out: &Buffer) -> Vec<(u32, u32)> {
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds 32 slots of four words, which the finished draw wrote and whose
        // writes reach the host.
        let words = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 32 * 4) };
        (words.as_chunks::<4>().0.iter())
            .filter(|slot| slot[3] == 1)
            .map(|slot| (slot[1], slot[0]))
            .collect()
    }

    /// Under a per-instance factor step function a patch reads the factors of its instance, the
    /// base instance counted, at the instance stride the factor buffer was bound with: two patches
    /// of two instances from base instance 3, directly and from indirect arguments, over factors
    /// of zero, which cull, but instance 3's patch 0 and instance 4's patch 1. `PerInstance` gives
    /// both patches their instance's first factors, `PerPatchAndPerInstance` each patch its own;
    /// a draw before with the stride 0, of the zeros at the buffer's start, draws nothing.
    #[test]
    fn every_device_steps_the_tessellation_factors_per_instance() {
        use TessellationFactorStepFunction::{PerInstance, PerPatchAndPerInstance};
        let steps = [
            (PerInstance, vec![(3, 0), (3, 1)]),
            (PerPatchAndPerInstance, vec![(4, 1), (3, 0)]),
        ];
        let Some(states) = (steps.into_iter())
            .map(|(step, want)| Some((step, slot_patches(step), want)))
            .collect::<Option<Vec<_>>>()
        else {
            return;
        };
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let (none, all) = (factors([0; 3], 0), factors([ONE; 3], ONE));
            let mut records = vec![none; 10];
            records[3 * 2] = all.clone();
            records[4 * 2 + 1] = all;
            let factors = buffers.of(&device, &records.concat());
            let arguments = buffers.of(&device, &words(&[2, 2, 0, 3]));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for (step, d, want) in &states {
                let state = state(name, &device, d);
                for indirect in [false, true] {
                    let case = format!("{name}: {step:?}, indirect {indirect}");
                    let outs = [(); 2].map(|()| buffers.of(&device, &[0u8; 32 * 16]));
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{case}: {error}"));
                    let draw = |result: Result<(), Error>| {
                        result.unwrap_or_else(|e| panic!("{case}: {e}"));
                    };
                    draw(encoder.set_render_pipeline_state(&state));
                    for (out, stride) in outs.iter().zip([0, 16]) {
                        draw(encoder.set_vertex_buffer(Some(out), 0, 0));
                        draw(encoder.set_tessellation_factor_buffer(Some(&factors), 0, stride));
                        draw(match indirect {
                            true => encoder.draw_patches_indirect(3, None, &arguments, 0),
                            false => encoder.draw_patches(3, 0, 2, None, 2, 3),
                        });
                    }
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    assert_eq!(drawn_slots(&outs[0]), [], "{case}: stride 0");
                    assert_eq!(&drawn_slots(&outs[1]), want, "{case}: stride 16");
                }
            }
            println!("{name}: each instance read its own factors");
        });
    }

    /// A fragment function reads `[[primitive_id]]` behind a post-tessellation function (the owned
    /// fixture `engine/tess_primitive_ids.ll`, into an `RGBA32Uint` target): Metal's value there
    /// is the patch's position in its draw, patch start included, the same in every instance, for
    /// every fragment of every triangle the tessellator makes of the patch (an Apple M3 Max, every
    /// factor 4). One pass draws two patches of two instances from patch 0, then two patches of
    /// one instance from patch 2. Patch `pid` of instance `iid` covers part of the tile at column
    /// `pid % 4`, two pixels wide, and row `iid % 2`, four high, writing (`[[primitive_id]]`,
    /// `pid`, `iid`, 1): every covered texel of each drawn tile holds its patch's position, and
    /// the tiles no patch draws stay clear. Vulkan's `PrimitiveId` counts a draw's patches from 0
    /// in each instance, which the second draw's tiles tell apart.
    #[test]
    fn every_device_reads_a_patch_s_position_as_its_fragments_primitive_id() {
        let engine = library(&engine_dir().join("tess_primitive_ids.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                engine.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("tess_primitive_ids"));
        d.fragment = Some(function("tess_primitive_ids_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        let mut t = TessellationDescriptor::default();
        t.factor_step_function = TessellationFactorStepFunction::PerPatch;
        t.partition_mode = TessellationPartitionMode::Integer;
        t.max_tessellation_factor = 16;
        d.tessellation = Some(t);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let factor_bytes: Vec<u8> = (0..4).flat_map(|_| factors([FOUR; 3], FOUR)).collect();
            let factors = buffers.of(&device, &factor_bytes);
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            // Cleared to 0 in every channel: each fragment writes 1 to the last.
            let mut cleared = pass(&color, None);
            cleared.color_attachments[0].clear_color = crate::ClearColor::new(0.0, 0.0, 0.0, 0.0);
            let mut encoder = (command_buffer.render_command_encoder(&cleared))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_tessellation_factor_buffer(Some(&factors), 0, 0));
            draw(encoder.draw_patches(3, 0, 2, None, 2, 0));
            draw(encoder.draw_patches(3, 2, 2, None, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let bytes = read(&color, 16);
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            for column in 0..4u32 {
                for row in 0..2u32 {
                    let drawn = column < 2 || row == 0;
                    let mut covered = 0;
                    for y in row * 4..row * 4 + 4 {
                        for x in column * 2..column * 2 + 2 {
                            let at = 4 * (y * SIDE + x) as usize;
                            let texel = &words[at..at + 4];
                            if texel == [0; 4] {
                                continue;
                            }
                            assert!(
                                drawn,
                                "{name}: tile ({column}, {row}) at ({x}, {y}): {texel:?}"
                            );
                            assert_eq!(
                                texel,
                                [column, column, row, 1],
                                "{name}: tile ({column}, {row}) at ({x}, {y})"
                            );
                            covered += 1;
                        }
                    }
                    assert_eq!(
                        covered > 0,
                        drawn,
                        "{name}: tile ({column}, {row}) covered {covered}"
                    );
                }
            }
            println!("{name}: each patch's fragments read its position as their primitive id");
        });
    }

    /// A fragment function's `[[primitive_id]]` behind a post-tessellation function under a patch
    /// index buffer (the owned fixture `engine/tess_primitive_ids.ll`, as
    /// [`every_device_reads_a_patch_s_position_as_its_fragments_primitive_id`] draws it): Metal's
    /// `[[patch_id]]` is the buffer's word at the patch's position, past the buffer's offset, and
    /// its `[[primitive_id]]` stays the position (an Apple M3 Max). Two patches of two instances
    /// from patch 1, the patch index buffer's words past its offset of 4 bytes 9, 3, 0: patch 1 is
    /// patch 3 and patch 2 is patch 0. The tile at column 3 holds (1, 3, row, 1) and the tile at
    /// column 0 (2, 0, row, 1) in both rows; the tiles at columns 1 and 2 stay clear. Drawn
    /// directly and from `MTLDrawPatchIndirectArguments`.
    #[test]
    fn every_device_reads_a_patch_s_position_as_its_primitive_id_under_a_patch_index_buffer() {
        let engine = library(&engine_dir().join("tess_primitive_ids.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                engine.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("tess_primitive_ids"));
        d.fragment = Some(function("tess_primitive_ids_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        let mut t = TessellationDescriptor::default();
        t.factor_step_function = TessellationFactorStepFunction::PerPatch;
        t.partition_mode = TessellationPartitionMode::Integer;
        t.max_tessellation_factor = 16;
        d.tessellation = Some(t);
        // The patch index of each position past the buffer's first word.
        let pids = |p: u32| [9, 3, 0][p as usize];
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let factor_bytes: Vec<u8> = (0..4).flat_map(|_| factors([FOUR; 3], FOUR)).collect();
            let factors = buffers.of(&device, &factor_bytes);
            let patch_indices = buffers.of(&device, &words(&[7, 9, 3, 0]));
            let arguments = buffers.of(&device, &words(&[2, 2, 1, 0]));
            let queue = device.new_command_queue(4).expect("a queue");
            for indirect in [false, true] {
                let color = target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut cleared = pass(&color, None);
                cleared.color_attachments[0].clear_color =
                    crate::ClearColor::new(0.0, 0.0, 0.0, 0.0);
                let mut encoder = (command_buffer.render_command_encoder(&cleared))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_tessellation_factor_buffer(Some(&factors), 0, 0));
                let indices = Some((&patch_indices, 4));
                if indirect {
                    draw(encoder.draw_patches_indirect(3, indices, &arguments, 0));
                } else {
                    draw(encoder.draw_patches(3, 1, 2, indices, 2, 0));
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let texels: Vec<u32> = (read(&color, 16).as_chunks::<4>().0.iter())
                    .map(|w| u32::from_le_bytes(*w))
                    .collect();
                for column in 0..4u32 {
                    let position = (1..3).find(|&p| pids(p) == column);
                    for row in 0..2u32 {
                        let mut covered = 0;
                        for y in row * 4..row * 4 + 4 {
                            for x in column * 2..column * 2 + 2 {
                                let at = 4 * (y * SIDE + x) as usize;
                                let texel = &texels[at..at + 4];
                                if texel == [0; 4] {
                                    continue;
                                }
                                let want = position.map(|p| [p, column, row, 1]);
                                assert_eq!(
                                    Some(texel),
                                    want.as_ref().map(|w| &w[..]),
                                    "{name}: indirect {indirect}: tile ({column}, {row}) at \
                                     ({x}, {y})"
                                );
                                covered += 1;
                            }
                        }
                        assert_eq!(
                            covered > 0,
                            position.is_some(),
                            "{name}: indirect {indirect}: tile ({column}, {row}) covered {covered}"
                        );
                    }
                }
            }
            println!("{name}: each patch's fragments read its position, not its patch index");
        });
    }

    /// `engine/tess_indexed_patches.ll`'s `tess_indexed_patches`, its state's rasterization
    /// disabled: one `float` per control point from buffer 1 through a `PerPatchControlPoint`
    /// layout, factors per patch under the integer partition, and the control-point index type
    /// `index_type`.
    fn indexed_patches(
        engine: &Library,
        index_type: TessellationControlPointIndexType,
    ) -> RenderPipelineDescriptor {
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            engine
                .function("tess_indexed_patches")
                .expect("the function"),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        let mut v = VertexDescriptor::new();
        v.attributes
            .insert(0, VertexAttributeDescriptor::new(VertexFormat::Float, 0, 1));
        let mut points = VertexBufferLayoutDescriptor::new(Some(4));
        points.step_function = VertexStepFunction::PerPatchControlPoint;
        v.layouts.insert(1, points);
        d.vertex_descriptor = Some(v);
        let mut t = TessellationDescriptor::default();
        t.factor_step_function = TessellationFactorStepFunction::PerPatch;
        t.partition_mode = TessellationPartitionMode::Integer;
        t.max_tessellation_factor = 16;
        t.control_point_index_type = index_type;
        d.tessellation = Some(t);
        d
    }

    /// The little-endian bytes of `words`.
    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A patch's control points and patch index under a control-point index buffer and a patch
    /// index buffer, and its factors at its position (the owned fixture
    /// `engine/tess_indexed_patches.ll` through [`indexed_patches`]), as Metal reads them (an Apple
    /// M3 Max): patch `p` of a draw is patch `pid = patchIndexBuffer[patchIndexBufferOffset / 4 +
    /// p]`, or `p` without one; its control point `j` is element
    /// `controlPointIndexBuffer[controlPointIndexBufferOffset / size + pid * 3 + j]` of the layout,
    /// or `pid * 3 + j` under no index type; and its factors are the factor buffer's entry `p`.
    /// Three patches of two instances from patch 1 and base instance 3, direct and from
    /// `MTLDrawPatchIndirectArguments`, under each index type (`drawPatches` for none,
    /// `drawIndexedPatches` for `UInt16` and `UInt32`, the control-point indices one index into
    /// their buffer), with and without a patch index buffer (its words past its offset of 4 bytes
    /// 6, 5, 4, 3, 2, 1, 0: position `p` is patch `6 - p`). The layout's element `m` holds `100 +
    /// m`, the control-point index buffer's index `i` holds `40 - i`, and entries 1 and 4 of the
    /// factors cull. Each patch `pid` of instance `iid` that is drawn writes its three control
    /// points' values and `iid` to slot `(iid % 2) * 8 + pid % 8`: position 1 is culled and
    /// positions 2 and 3 drawn, whatever their patch indices, so a patch read its factors at its
    /// position, and every other slot stays 0.
    #[test]
    fn every_device_reads_control_points_and_patch_indices_through_their_index_buffers() {
        let engine = library(&engine_dir().join("tess_indexed_patches.ll"));
        use TessellationControlPointIndexType as IndexType;
        let (start, count, instances, base) = (1u32, 3u32, 2u32, 3u32);
        // One in half precision.
        const ONE: u16 = 0x3c00;
        let culled = |p: u32| p == 1 || p == 4;
        let want = |index_type: IndexType, indexed_patches: bool| {
            let mut slots = vec![0f32; 16 * 4];
            for iid in base..base + instances {
                for p in (start..start + count).filter(|&p| !culled(p)) {
                    let pid = if indexed_patches { 6 - p } else { p };
                    let value = |j: u32| match index_type {
                        IndexType::None => (100 + pid * 3 + j) as f32,
                        _ => (100 + 40 - (1 + pid * 3 + j)) as f32,
                    };
                    let slot = ((iid % 2) * 8 + pid % 8) as usize;
                    slots[slot * 4..slot * 4 + 4].copy_from_slice(&[
                        value(0),
                        value(1),
                        value(2),
                        iid as f32,
                    ]);
                }
            }
            slots
        };
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let factor_bytes: Vec<u8> = (0..8u32)
                .flat_map(|p| match culled(p) {
                    true => factors([0, ONE, ONE], ONE),
                    false => factors([ONE; 3], ONE),
                })
                .collect();
            let factors = buffers.of(&device, &factor_bytes);
            let points = buffers.of(
                &device,
                &floats(&(0..48).map(|m| 100.0 + m as f32).collect::<Vec<_>>()),
            );
            let patch_indices = buffers.of(&device, &words(&[99, 6, 5, 4, 3, 2, 1, 0]));
            let indices: Vec<u32> = (0..41).map(|i| 40 - i).collect();
            let narrow: Vec<u8> = indices
                .iter()
                .flat_map(|&i| (i as u16).to_le_bytes())
                .collect();
            let narrow = buffers.of(&device, &narrow);
            let wide = buffers.of(&device, &words(&indices));
            let arguments = buffers.of(&device, &words(&[count, instances, start, base]));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for index_type in [IndexType::None, IndexType::UInt16, IndexType::UInt32] {
                let state = state(name, &device, &indexed_patches(&engine, index_type));
                for indexed_patches in [false, true] {
                    for indirect in [false, true] {
                        let out = buffers.of(&device, &[0u8; 16 * 16]);
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut encoder = (command_buffer
                            .render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                        let draw = |result: Result<(), Error>| {
                            result.unwrap_or_else(|e| panic!("{name}: {e}"))
                        };
                        draw(encoder.set_render_pipeline_state(&state));
                        draw(encoder.set_vertex_buffer(Some(&out), 0, 0));
                        draw(encoder.set_vertex_buffer(Some(&points), 0, 1));
                        draw(encoder.set_tessellation_factor_buffer(Some(&factors), 0, 0));
                        let patch_indices = indexed_patches.then_some((&patch_indices, 4));
                        let control_points = match index_type {
                            IndexType::None => None,
                            IndexType::UInt16 => Some((&narrow, 2)),
                            _ => Some((&wide, 4)),
                        };
                        match (control_points, indirect) {
                            (None, false) => draw(encoder.draw_patches(
                                3,
                                start,
                                count,
                                patch_indices,
                                instances,
                                base,
                            )),
                            (None, true) => {
                                draw(encoder.draw_patches_indirect(3, patch_indices, &arguments, 0))
                            }
                            (Some(control_points), false) => {
                                let indices = PatchIndexBuffers {
                                    patches: patch_indices,
                                    control_points,
                                };
                                draw(encoder.draw_indexed_patches(
                                    3, start, count, indices, instances, base,
                                ))
                            }
                            (Some(control_points), true) => {
                                let indices = PatchIndexBuffers {
                                    patches: patch_indices,
                                    control_points,
                                };
                                draw(
                                    encoder
                                        .draw_indexed_patches_indirect(3, indices, &arguments, 0),
                                )
                            }
                        }
                        encoder.end_encoding();
                        ran(name, &command_buffer);
                        let contents = out.contents().expect("a Shared buffer");
                        // SAFETY: the buffer holds 16 slots of four floats, which the finished
                        // draw wrote and whose writes reach the host.
                        let got = unsafe {
                            std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 16 * 4)
                        };
                        assert_eq!(
                            got,
                            &want(index_type, indexed_patches)[..],
                            "{name}: {index_type:?}, a patch index buffer {indexed_patches}, \
                             indirect {indirect}: the slots"
                        );
                    }
                }
            }
            println!(
                "{name}: each patch read its control points and patch index through the index \
                 buffers and its factors at its position"
            );
        });
    }

    /// A post-tessellation function whose fields pass its push window ([`wide_vertex`]) spills
    /// the rest into its parameter block, which each draw writes into the ring and the function
    /// reads: the pipeline's control stage, whose fields the translator states as a second
    /// placement of the vertex stage, leaves the vertex function's block, and the block holds
    /// fields of the summed buffers. Buffer `k` holds `2^(k % 4) / 255` in channel `k / 4`, so the
    /// patch's colour is 15 in every channel only where every buffer's address and bounds reach
    /// the function where it reads them; one read through a wrong or empty field drops or repeats
    /// a bit. The second patch, whose first edge factor is 0, is culled.
    #[test]
    fn every_device_draws_patches_whose_fields_spill_into_their_block() {
        use crate::pipeline::FieldValue;
        use crate::render::{DrawPlace, VERTEX};
        let libraries = libraries();
        let wide =
            Library::from_air(&llvm_assemble_text(&wide_vertex())).expect("the wide library");
        let mut d = patches(&libraries);
        d.vertex = StageSource::Function(FunctionDescriptor::new(
            wide.function("tess_wide_points").expect("the function"),
        ));
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let draws = &state.inner.compiled.draws;
            let spilled: Vec<FieldValue> = (draws.fields.iter())
                .filter(|(place, ..)| matches!(place, DrawPlace::Block(VERTEX, _)))
                .map(|&(_, _, value)| value)
                .collect();
            assert!(
                spilled.iter().any(|value| matches!(
                    value,
                    FieldValue::BufferAddress { slot, .. } | FieldValue::BufferBounds(slot)
                        if (2..2 + WIDE).contains(slot)
                )),
                "{name}: the vertex function's block holds a summed buffer's field"
            );
            assert!(
                draws.blocks[VERTEX].is_some(),
                "{name}: the vertex function's block, past the control stage's placement"
            );
            let mut buffers = Buffers::new(&device);
            let (points, _, factors) = patch_buffers(&device, &mut buffers);
            let tints = buffers.of(&device, &[0; 32]);
            let summed: Vec<Buffer> = (0..WIDE)
                .map(|k| {
                    let mut value = [0.0; 4];
                    value[(k / 4) as usize] = f32::from(1u8 << (k % 4)) / 255.0;
                    buffers.of(&device, &floats(&value))
                })
                .collect();
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
            for (k, buffer) in summed.iter().enumerate() {
                draw(encoder.set_vertex_buffer(Some(buffer), 0, 2 + k as u32));
            }
            draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
            draw(encoder.draw_patches(3, 0, 2, None, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let black = [0, 0, 0, 255];
            let want: Vec<u8> = (0..SIDE * SIDE)
                .flat_map(|at| if at / SIDE < 4 { [15; 4] } else { black })
                .collect();
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!(
                "{name}: a patch of {} fields in its block drawn from every buffer",
                spilled.len()
            );
        });
    }

    /// A patch state whose fragment function's fields fill the device's push range behind the
    /// post-tessellation function's ([`wide_fragment`]) is made, as Metal makes it, and draws its
    /// patches, at the device's own push window and at 128 bytes (`push_window_128`): the control
    /// stage pushes the factors' address at 0, below the post-tessellation function's window, and
    /// the fragment function's fields past the range go to its block. The narrowest fragment
    /// function pushes every field. At 256 bytes a pair's fields reach past 248, where no range of
    /// the factors' address is left above them, and the widest fragment function's spill; at 128
    /// every wider one spills. Every state is made before any draw.
    /// Buffer `k` holds `2^(k / 4) / 255` in channel `k % 4` and the tints are 0, so the first
    /// patch's colour holds every bit of the buffers a function reads only where each buffer's
    /// address and bounds reach it; the second patch is culled.
    #[test]
    fn every_device_draws_patches_whose_fragment_fills_the_push_range() {
        use crate::pipeline::FieldValue;
        use crate::render::DrawPlace;
        let libraries = libraries();
        let mut fragments = Vec::new();
        for width in [1, 2, 3, 4, 12, 19, 24] {
            fragments.push((
                width,
                Library::from_air(&llvm_assemble_text(&wide_fragment(width)))
                    .expect("the wide fragment library"),
            ))
        }
        let arms: [Options; 2] = [DeviceOptions::default, push_window_128];
        for options in arms {
            each_device_with(options, |name, _, device| {
                let window = device.translator().profile().push_window();
                let widths = fragment_widths(window);
                println!("{name}: the push window is {window} bytes");
                let states: Vec<_> = (fragments.iter())
                    .filter(|(width, _)| widths.contains(width))
                    .map(|(width, library)| {
                        let mut d = patches(&libraries);
                        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                            library
                                .function("tess_wide_fragment")
                                .expect("the function"),
                        )));
                        (
                            *width,
                            state(&format!("{name}: {width} buffers"), &device, &d),
                        )
                    })
                    .collect();
                let (mut widest, mut spills) = (0, Vec::new());
                for (width, state) in &states {
                    let draws = &state.inner.compiled.draws;
                    assert!(
                        (draws.fields.iter()).any(|(place, _, value)| matches!(
                            (place, value),
                            (DrawPlace::Push(0), FieldValue::TessellationFactors)
                        )),
                        "{name}: {width} buffers: the factors' address at 0"
                    );
                    widest = widest.max(draws.push_len);
                    spills.push(draws.blocks[crate::render::FRAGMENT].is_some());
                    let mut buffers = Buffers::new(&device);
                    let (points, _, factors) = patch_buffers(&device, &mut buffers);
                    let tints = buffers.of(&device, &[0; 32]);
                    let summed: Vec<Buffer> = (0..*width)
                        .map(|k| {
                            let mut value = [0.0; 4];
                            value[(k % 4) as usize] = f32::from(1u8 << (k / 4)) / 255.0;
                            buffers.of(&device, &floats(&value))
                        })
                        .collect();
                    let color = target(
                        &device,
                        PixelFormat::RGBA8Unorm,
                        TextureUsage::RENDER_TARGET,
                    );
                    let queue = device.new_command_queue(4).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let draw = |result: Result<(), Error>| {
                        result.unwrap_or_else(|e| panic!("{name}: {e}"))
                    };
                    draw(encoder.set_render_pipeline_state(state));
                    draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
                    for (k, buffer) in summed.iter().enumerate() {
                        draw(encoder.set_fragment_buffer(Some(buffer), 0, k as u32));
                    }
                    draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
                    draw(encoder.draw_patches(3, 0, 2, None, 1, 0));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    let mut sums = [0u8; 4];
                    for k in 0..*width {
                        sums[(k % 4) as usize] += 1 << (k / 4);
                    }
                    let black = [0, 0, 0, 255];
                    let want: Vec<u8> = (0..SIDE * SIDE)
                        .flat_map(|at| if at / SIDE < 4 { sums } else { black })
                        .collect();
                    assert_eq!(read(&color, 4), want, "{name}: {width} buffers: the texels");
                    println!(
                        "{name}: {width} fragment buffers, a push range of {} bytes, the fragment \
                     function's block {:?}",
                        draws.push_len,
                        draws.blocks[crate::render::FRAGMENT]
                    );
                }
                assert_eq!(spills.first(), Some(&false), "{name}: the narrowest spills");
                match window {
                    256 => {
                        assert!(
                            widest > 248,
                            "{name}: the widest pair's fields end at {widest}, not past 248"
                        );
                        assert_eq!(spills.last(), Some(&true), "{name}: the widest pushes all");
                    }
                    _ => assert_eq!(
                        spills,
                        widths.map(|width| width > 1).to_vec(),
                        "{name}: the fragment functions whose fields spill, by width"
                    ),
                }
            });
        }
    }

    /// What Metal refuses is refused, and what the runtime does not build is a gap. Metal's
    /// validation refuses a patch index buffer's offset that is not a multiple of 4, a
    /// control-point index buffer's offset that is not a multiple of its index size,
    /// `drawPatches` through a state with a control-point index type and `drawIndexedPatches`
    /// through one without (an Apple M3 Max), directly and indirectly.
    #[test]
    fn every_device_refuses_the_patch_draws_it_does_not_build() {
        let libraries = libraries();
        let examples = examples();
        let d = patches(&libraries);
        let plain = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut per_instance = d.clone();
        let mut scaled = d.clone();
        let mut indexed = d.clone();
        tessellation(&mut per_instance).factor_step_function =
            TessellationFactorStepFunction::PerInstance;
        tessellation(&mut scaled).factor_scale_enabled = true;
        tessellation(&mut indexed).control_point_index_type =
            TessellationControlPointIndexType::UInt16;
        let stepped = per_instance.clone();
        per_instance.support_indirect_command_buffers = true;
        scaled.support_indirect_command_buffers = true;
        each_device(|name, _, device| {
            // No command of an indirect command buffer carries the stride or the scale.
            for (case, d) in [("a per-instance step", &per_instance), ("a scale", &scaled)] {
                let got = device.new_render_pipeline_state(d, crate::tests::no_constexpr_samplers);
                assert!(
                    matches!(
                        got,
                        Err(Error::Unsupported(Gap::RenderPipeline {
                            kind: RenderPipelineKind::Tessellation
                        }))
                    ),
                    "{name}: {case}: {:?}",
                    got.err()
                );
            }
            let patch_state = state(name, &device, &d);
            let indexed_state = state(name, &device, &indexed);
            let stepped_state = state(name, &device, &stepped);
            let plain_state = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (points, tints, factors) = patch_buffers(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let same = |got: Result<(), Error>, want: Result<(), Error>, case: &str| {
                assert_eq!(format!("{got:?}"), format!("{want:?}"), "{name}: {case}");
            };
            let refused = |refusal| Err::<(), _>(Error::Refused(refusal));
            encoder
                .set_render_pipeline_state(&patch_state)
                .expect("a state");
            encoder
                .set_vertex_buffer(Some(&points), 0, 0)
                .expect("a buffer");
            encoder
                .set_vertex_buffer(Some(&tints), 0, 1)
                .expect("a buffer");
            same(
                encoder.draw_patches(3, 0, 2, None, 1, 0),
                refused(Refusal::NoTessellationFactorBuffer),
                "no factor buffer",
            );
            same(
                encoder.set_tessellation_factor_buffer(Some(&factors), 9, 0),
                refused(Refusal::TessellationFactorOffset { offset: 9 }),
                "factors at an odd byte",
            );
            encoder
                .set_tessellation_factor_buffer(Some(&factors), 8, 0)
                .expect("the factors");
            same(
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                refused(Refusal::PatchDraw),
                "a plain draw of a patch state",
            );
            let arguments = buffers.of(&device, &[0u8; 16]);
            // The factor buffer's bytes as control-point indices from `offset`.
            let through = |offset| PatchIndexBuffers {
                patches: None,
                control_points: (&factors, offset),
            };
            same(
                encoder.draw_patches(3, 0, 2, Some((&factors, 2)), 1, 0),
                refused(Refusal::PatchIndexBufferOffset { offset: 2 }),
                "a patch index buffer at a byte not a multiple of 4",
            );
            same(
                encoder.draw_patches_indirect(3, Some((&factors, 6)), &arguments, 0),
                refused(Refusal::PatchIndexBufferOffset { offset: 6 }),
                "an indirect draw's patch index buffer at a byte not a multiple of 4",
            );
            same(
                encoder.draw_indexed_patches(3, 0, 2, through(0), 1, 0),
                refused(Refusal::IndexedPatchDrawWithoutIndexType),
                "an indexed patch draw of a state without a control-point index type",
            );
            same(
                encoder.draw_indexed_patches_indirect(3, through(0), &arguments, 0),
                refused(Refusal::IndexedPatchDrawWithoutIndexType),
                "an indirect indexed patch draw of a state without a control-point index type",
            );
            encoder
                .set_render_pipeline_state(&indexed_state)
                .expect("a state");
            same(
                encoder.draw_patches(3, 0, 2, None, 1, 0),
                refused(Refusal::PatchDrawWithIndexType {
                    index_type: TessellationControlPointIndexType::UInt16,
                }),
                "a patch draw of a state with a control-point index type",
            );
            same(
                encoder.draw_patches_indirect(3, None, &arguments, 0),
                refused(Refusal::PatchDrawWithIndexType {
                    index_type: TessellationControlPointIndexType::UInt16,
                }),
                "an indirect patch draw of a state with a control-point index type",
            );
            same(
                encoder.draw_indexed_patches(3, 0, 2, through(1), 1, 0),
                refused(Refusal::ControlPointIndexBufferOffset {
                    offset: 1,
                    index_size: 2,
                }),
                "control-point indices at a byte not a multiple of their size",
            );
            same(
                encoder.draw_indexed_patches_indirect(3, through(3), &arguments, 0),
                refused(Refusal::ControlPointIndexBufferOffset {
                    offset: 3,
                    index_size: 2,
                }),
                "an indirect draw's control-point indices at a byte not a multiple of their size",
            );
            encoder
                .set_render_pipeline_state(&stepped_state)
                .expect("a state");
            encoder
                .set_tessellation_factor_buffer(Some(&factors), 8, 7)
                .expect("the factors");
            same(
                encoder.draw_patches(3, 0, 2, None, 1, 0),
                refused(Refusal::TessellationFactorStride { stride: 7 }),
                "an odd instance stride of a state that steps per instance",
            );
            encoder
                .set_render_pipeline_state(&plain_state)
                .expect("a state");
            same(
                encoder.draw_patches(3, 0, 2, None, 1, 0),
                refused(Refusal::PatchDraw),
                "a patch draw of a plain state",
            );
            // The second goes on from the first, as the next one would.
            for case in ["a plain draw", "a plain draw behind it"] {
                let drawn = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                same(drawn, Ok(()), case);
            }
            encoder
                .set_render_pipeline_state(&patch_state)
                .expect("a state");
            same(
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                refused(Refusal::PatchDraw),
                "a plain draw of a patch state behind plain draws",
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            println!("{name}: each patch draw refused by kind");
        });
    }

    /// The most user-space instructions a draw may retire on a device whose type is a CPU's, each
    /// behind another like it: of a plain draw and of patches between whose draws nothing changes,
    /// of patches whose factors move and whose patch indices do. Lavapipe's counts in the lavapipe
    /// image, and 50.
    const DRAWN: [(&str, u64); 4] = [
        ("a plain draw", 344),
        ("a patch draw", 502),
        ("a patch draw, its factors elsewhere", 1_596),
        ("a patch draw, its patch indices elsewhere", 1_615),
    ];

    /// The user-space instructions each draw of [`DRAWN`] retires on the encoding thread, per draw
    /// of 512 in one encoder: a plain draw of two buffers' triangle, and a patch draw of two
    /// buffers' patches and their factors. Printed per draw in an optimised build where the kernel
    /// offers the counter (Linux; `crate::tests::budget`), the device opened without the validation
    /// layer, whose own work would hide the draws'. A patch draw that changes nothing records what a
    /// plain draw records, and looks at its factors and its index buffers beside, so on every device
    /// it is held within twice one.
    #[test]
    fn every_device_counts_a_patch_draw_s_instructions() {
        const DRAWS: u32 = 512;
        let libraries = libraries();
        let examples = examples();
        let d = patches(&libraries);
        let plain = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        let layerless = crate::tests::validation::unlayered();
        on_each_device(&layerless, |name, instance, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let patch_state = state(name, &device, &d);
            let plain_state = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let (points, tints, factors) = patch_buffers(&device, &mut buffers);
            let indices = buffers.of(&device, &words(&[0, 1, 0, 1]));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let held = a_cpu(instance, &device);
            let (mut per_draw, mut over) = (Vec::new(), Vec::new());
            for (row, (what, bar)) in DRAWN.into_iter().enumerate() {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let one = |encoder: &mut crate::RenderCommandEncoder, at: u32| {
                    let turn = u64::from(at % 2);
                    let indices = (row == 3).then_some((&indices, 8 * turn));
                    if row == 2 {
                        draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8 * turn, 0));
                    }
                    draw(match row {
                        0 => encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0),
                        _ => encoder.draw_patches(3, 0, 2, indices, 1, 0),
                    });
                };
                if row > 0 {
                    draw(encoder.set_render_pipeline_state(&patch_state));
                    draw(encoder.set_vertex_buffer(Some(&points), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&tints), 0, 1));
                    draw(encoder.set_tessellation_factor_buffer(Some(&factors), 8, 0));
                } else {
                    draw(encoder.set_render_pipeline_state(&plain_state));
                    draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                }
                // Two draws first, so the counted ones record what a draw behind another records.
                (0..2).for_each(|at| one(&mut encoder, at));
                let ((), counted) = (counter
                    .measure(|| (0..DRAWS).for_each(|at| one(&mut encoder, at))))
                .expect("a count");
                encoder.end_encoding();
                ran(name, &command_buffer);
                let count = counted / u64::from(DRAWS);
                println!(
                    "{name}: user-space instructions a draw, {what}: {count}{}",
                    match held {
                        true => format!(" (the bar {bar})"),
                        false => "; no bar on this device".to_owned(),
                    }
                );
                if held && count > bar {
                    over.push(format!("{what}: {count} over {bar}"));
                }
                per_draw.push(count);
            }
            crate::tests::budget::measured(name);
            assert!(over.is_empty(), "{name}: {over:?}");
            assert!(
                per_draw[1] <= 2 * per_draw[0],
                "{name}: a patch draw costs more than two plain ones ({} against {})",
                per_draw[1],
                per_draw[0]
            );
        });
    }
}
