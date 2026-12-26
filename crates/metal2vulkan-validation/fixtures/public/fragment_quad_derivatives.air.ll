; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/fragment_quad_derivatives.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define <4 x float> @"fragment_quad_derivatives"(<4 x float> noundef %0) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %2 = extractelement <4 x float> %0, i64 0
  %3 = fadd reassoc nnan ninf nsz arcp contract afn float %2, 0xBFE0000000000000
  %4 = extractelement <4 x float> %0, i64 1
  %5 = fadd reassoc nnan ninf nsz arcp contract afn float %4, 0xBFE0000000000000
  %6 = insertelement <3 x float> undef, float %3, i64 0
  %7 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4000000000000000
  %8 = fmul reassoc nnan ninf nsz arcp contract afn float %5, 0x4008000000000000
  %9 = fadd reassoc nnan ninf nsz arcp contract afn float %7, %8
  %10 = insertelement <3 x float> %6, float %9, i64 1
  %11 = fmul reassoc nnan ninf nsz arcp contract afn float %5, 0x401C000000000000
  %12 = insertelement <3 x float> %10, float %11, i64 2
  %13 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.fwidth.v3f32"(<3 x float> %12) convergent nounwind willreturn
  %14 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4010000000000000
  %15 = insertelement <4 x float> undef, float %14, i64 0
  %16 = fmul reassoc nnan ninf nsz arcp contract afn float %5, 0x4022000000000000
  %17 = insertelement <4 x float> %15, float %16, i64 1
  %18 = fadd reassoc nnan ninf nsz arcp contract afn float %3, %5
  %19 = insertelement <4 x float> %17, float %18, i64 2
  %20 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4026000000000000
  %21 = fmul reassoc nnan ninf nsz arcp contract afn float %5, 0x4000000000000000
  %22 = fsub reassoc nnan ninf nsz arcp contract afn float %20, %21
  %23 = insertelement <4 x float> %19, float %22, i64 3
  %24 = tail call reassoc nnan ninf nsz arcp contract afn <4 x float> (<4 x float>) @"air.fwidth.v4f32"(<4 x float> %23) convergent nounwind willreturn
  %25 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4018000000000000
  %26 = fptrunc float %25 to half
  %27 = insertelement <2 x half> undef, half %26, i64 0
  %28 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4020000000000000
  %29 = fadd reassoc nnan ninf nsz arcp contract afn float %28, %21
  %30 = fptrunc float %29 to half
  %31 = insertelement <2 x half> %27, half %30, i64 1
  %32 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x half>) @"air.fwidth.v2f16"(<2 x half> %31) convergent nounwind willreturn
  %33 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4008000000000000
  %34 = fptrunc float %33 to half
  %35 = insertelement <3 x half> undef, half %34, i64 0
  %36 = fmul reassoc nnan ninf nsz arcp contract afn float %5, 0x402C000000000000
  %37 = fptrunc float %36 to half
  %38 = insertelement <3 x half> %35, half %37, i64 1
  %39 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x402E000000000000
  %40 = fmul reassoc nnan ninf nsz arcp contract afn float %5, 0x4030000000000000
  %41 = fsub reassoc nnan ninf nsz arcp contract afn float %39, %40
  %42 = fptrunc float %41 to half
  %43 = insertelement <3 x half> %38, half %42, i64 2
  %44 = tail call reassoc nnan ninf nsz arcp contract afn <3 x half> (<3 x half>) @"air.dfdx.v3f16"(<3 x half> %43) convergent nounwind willreturn
  %45 = tail call reassoc nnan ninf nsz arcp contract afn <3 x half> (<3 x half>) @"air.dfdy.v3f16"(<3 x half> %43) convergent nounwind willreturn
  %46 = tail call i32 (float) @"air.convert.u.i32.f.f32"(float %3) readnone nounwind willreturn
  %47 = icmp ult i32 %46, 2
  br i1 %47, label %48, label %51

48:
  %49 = shufflevector <3 x float> %13, <3 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 undef>
  %50 = shufflevector <4 x float> %49, <4 x float> %24, <4 x i32> <i32 0, i32 1, i32 2, i32 4>
  br label %89

51:
  %52 = lshr i32 %46, 1
  %53 = extractelement <3 x half> %45, i64 0
  %54 = fpext half %53 to float
  %55 = insertelement <4 x float> undef, float %54, i64 0
  %56 = extractelement <3 x half> %45, i64 1
  %57 = fpext half %56 to float
  %58 = insertelement <4 x float> %55, float %57, i64 1
  %59 = extractelement <3 x half> %45, i64 2
  %60 = fpext half %59 to float
  %61 = insertelement <4 x float> %58, float %60, i64 2
  %62 = extractelement <3 x half> %44, i64 0
  %63 = fpext half %62 to float
  %64 = fadd reassoc nnan ninf nsz arcp contract afn float %57, %63
  %65 = insertelement <4 x float> %61, float %64, i64 3
  %66 = extractelement <2 x half> %32, i64 1
  %67 = fpext half %66 to float
  %68 = insertelement <4 x float> undef, float %67, i64 0
  %69 = insertelement <4 x float> %68, float %63, i64 1
  %70 = extractelement <3 x half> %44, i64 1
  %71 = fpext half %70 to float
  %72 = insertelement <4 x float> %69, float %71, i64 2
  %73 = extractelement <3 x half> %44, i64 2
  %74 = fpext half %73 to float
  %75 = insertelement <4 x float> %72, float %74, i64 3
  %76 = extractelement <4 x float> %24, i64 1
  %77 = insertelement <4 x float> undef, float %76, i64 0
  %78 = extractelement <4 x float> %24, i64 2
  %79 = insertelement <4 x float> %77, float %78, i64 1
  %80 = extractelement <4 x float> %24, i64 3
  %81 = insertelement <4 x float> %79, float %80, i64 2
  %82 = extractelement <2 x half> %32, i64 0
  %83 = fpext half %82 to float
  %84 = insertelement <4 x float> %81, float %83, i64 3
  %85 = icmp eq i32 %52, 1
  %86 = icmp eq i32 %52, 2
  %87 = select reassoc nnan ninf nsz arcp contract afn i1 %86, <4 x float> %75, <4 x float> %65
  %88 = select i1 %85, <4 x float> %84, <4 x float> %87
  br label %89

89:
  %90 = phi reassoc nnan ninf nsz arcp contract afn <4 x float> [ %50, %48 ], [ %88, %51 ]
  ret <4 x float> %90
}

declare i32 @"air.convert.u.i32.f.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.fwidth.v3f32"(<3 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <4 x float> @"air.fwidth.v4f32"(<4 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x half> @"air.fwidth.v2f16"(<2 x half>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <3 x half> @"air.dfdx.v3f16"(<3 x half>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <3 x half> @"air.dfdy.v3f16"(<3 x half>) local_unnamed_addr convergent nounwind willreturn mustprogress

!llvm.module.flags = !{!34, !35, !36, !37, !38, !39, !40, !41, !42}
!air.fragment = !{!47}
!air.compile_options = !{!48, !49, !50}
!llvm.ident = !{!51}
!air.version = !{!52}
!air.language_version = !{!53}
!air.source_file_name = !{!54}
!34 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!35 = !{i32 1, !"wchar_size", i32 4}
!36 = !{i32 7, !"frame-pointer", i32 2}
!37 = !{i32 7, !"air.max_device_buffers", i32 31}
!38 = !{i32 7, !"air.max_constant_buffers", i32 31}
!39 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!40 = !{i32 7, !"air.max_textures", i32 128}
!41 = !{i32 7, !"air.max_read_write_textures", i32 8}
!42 = !{i32 7, !"air.max_samplers", i32 16}
!43 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!44 = !{!43}
!45 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!46 = !{!45}
!47 = !{<4 x float> (<4 x float>)* @"fragment_quad_derivatives", !44, !46}
!48 = !{!"air.compile.denorms_disable"}
!49 = !{!"air.compile.fast_math_enable"}
!50 = !{!"air.compile.framebuffer_fetch_enable"}
!51 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!52 = !{i32 2, i32 8, i32 0}
!53 = !{!"Metal", i32 4, i32 0, i32 0}
!54 = !{!"fragment_quad_derivatives.metal"}
