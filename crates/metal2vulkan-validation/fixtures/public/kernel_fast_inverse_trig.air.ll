; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_fast_inverse_trig.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_fast_inverse_trig"(i32 addrspace(1)* writeonly noundef "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = load float, float addrspace(1)* %1, align 4
  %4 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %3) readnone nounwind willreturn
  %5 = bitcast i32 addrspace(1)* %0 to float addrspace(1)*
  store float %4, float addrspace(1)* %5, align 4
  %6 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  %7 = load float, float addrspace(1)* %6, align 4
  %8 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %7) readnone nounwind willreturn
  %9 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  %10 = bitcast i32 addrspace(1)* %9 to float addrspace(1)*
  store float %8, float addrspace(1)* %10, align 4
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  %12 = load float, float addrspace(1)* %11, align 4
  %13 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %12) readnone nounwind willreturn
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  %15 = bitcast i32 addrspace(1)* %14 to float addrspace(1)*
  store float %13, float addrspace(1)* %15, align 4
  %16 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  %17 = load float, float addrspace(1)* %16, align 4
  %18 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %17) readnone nounwind willreturn
  %19 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  %20 = bitcast i32 addrspace(1)* %19 to float addrspace(1)*
  store float %18, float addrspace(1)* %20, align 4
  %21 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  %22 = load float, float addrspace(1)* %21, align 4
  %23 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %22) readnone nounwind willreturn
  %24 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  %25 = bitcast i32 addrspace(1)* %24 to float addrspace(1)*
  store float %23, float addrspace(1)* %25, align 4
  %26 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  %27 = load float, float addrspace(1)* %26, align 4
  %28 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %27) readnone nounwind willreturn
  %29 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  %30 = bitcast i32 addrspace(1)* %29 to float addrspace(1)*
  store float %28, float addrspace(1)* %30, align 4
  %31 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  %32 = load float, float addrspace(1)* %31, align 4
  %33 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %32) readnone nounwind willreturn
  %34 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  %35 = bitcast i32 addrspace(1)* %34 to float addrspace(1)*
  store float %33, float addrspace(1)* %35, align 4
  %36 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  %37 = load float, float addrspace(1)* %36, align 4
  %38 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %37) readnone nounwind willreturn
  %39 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  %40 = bitcast i32 addrspace(1)* %39 to float addrspace(1)*
  store float %38, float addrspace(1)* %40, align 4
  %41 = getelementptr inbounds float, float addrspace(1)* %1, i64 8
  %42 = load float, float addrspace(1)* %41, align 4
  %43 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %42) readnone nounwind willreturn
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 8
  %45 = bitcast i32 addrspace(1)* %44 to float addrspace(1)*
  store float %43, float addrspace(1)* %45, align 4
  %46 = getelementptr inbounds float, float addrspace(1)* %1, i64 9
  %47 = load float, float addrspace(1)* %46, align 4
  %48 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %47) readnone nounwind willreturn
  %49 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 9
  %50 = bitcast i32 addrspace(1)* %49 to float addrspace(1)*
  store float %48, float addrspace(1)* %50, align 4
  %51 = getelementptr inbounds float, float addrspace(1)* %1, i64 10
  %52 = load float, float addrspace(1)* %51, align 4
  %53 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %52) readnone nounwind willreturn
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 10
  %55 = bitcast i32 addrspace(1)* %54 to float addrspace(1)*
  store float %53, float addrspace(1)* %55, align 4
  %56 = getelementptr inbounds float, float addrspace(1)* %1, i64 11
  %57 = load float, float addrspace(1)* %56, align 4
  %58 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tan.f32"(float %57) readnone nounwind willreturn
  %59 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 11
  %60 = bitcast i32 addrspace(1)* %59 to float addrspace(1)*
  store float %58, float addrspace(1)* %60, align 4
  %61 = getelementptr inbounds float, float addrspace(1)* %1, i64 12
  %62 = load float, float addrspace(1)* %61, align 4
  %63 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %62) readnone nounwind willreturn
  %64 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 12
  %65 = bitcast i32 addrspace(1)* %64 to float addrspace(1)*
  store float %63, float addrspace(1)* %65, align 4
  %66 = getelementptr inbounds float, float addrspace(1)* %1, i64 13
  %67 = load float, float addrspace(1)* %66, align 4
  %68 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %67) readnone nounwind willreturn
  %69 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 13
  %70 = bitcast i32 addrspace(1)* %69 to float addrspace(1)*
  store float %68, float addrspace(1)* %70, align 4
  %71 = getelementptr inbounds float, float addrspace(1)* %1, i64 14
  %72 = load float, float addrspace(1)* %71, align 4
  %73 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %72) readnone nounwind willreturn
  %74 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 14
  %75 = bitcast i32 addrspace(1)* %74 to float addrspace(1)*
  store float %73, float addrspace(1)* %75, align 4
  %76 = getelementptr inbounds float, float addrspace(1)* %1, i64 15
  %77 = load float, float addrspace(1)* %76, align 4
  %78 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %77) readnone nounwind willreturn
  %79 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 15
  %80 = bitcast i32 addrspace(1)* %79 to float addrspace(1)*
  store float %78, float addrspace(1)* %80, align 4
  %81 = getelementptr inbounds float, float addrspace(1)* %1, i64 16
  %82 = load float, float addrspace(1)* %81, align 4
  %83 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %82) readnone nounwind willreturn
  %84 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 16
  %85 = bitcast i32 addrspace(1)* %84 to float addrspace(1)*
  store float %83, float addrspace(1)* %85, align 4
  %86 = getelementptr inbounds float, float addrspace(1)* %1, i64 17
  %87 = load float, float addrspace(1)* %86, align 4
  %88 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %87) readnone nounwind willreturn
  %89 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 17
  %90 = bitcast i32 addrspace(1)* %89 to float addrspace(1)*
  store float %88, float addrspace(1)* %90, align 4
  %91 = getelementptr inbounds float, float addrspace(1)* %1, i64 18
  %92 = load float, float addrspace(1)* %91, align 4
  %93 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %92) readnone nounwind willreturn
  %94 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 18
  %95 = bitcast i32 addrspace(1)* %94 to float addrspace(1)*
  store float %93, float addrspace(1)* %95, align 4
  %96 = getelementptr inbounds float, float addrspace(1)* %1, i64 19
  %97 = load float, float addrspace(1)* %96, align 4
  %98 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %97) readnone nounwind willreturn
  %99 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 19
  %100 = bitcast i32 addrspace(1)* %99 to float addrspace(1)*
  store float %98, float addrspace(1)* %100, align 4
  %101 = getelementptr inbounds float, float addrspace(1)* %1, i64 20
  %102 = load float, float addrspace(1)* %101, align 4
  %103 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %102) readnone nounwind willreturn
  %104 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 20
  %105 = bitcast i32 addrspace(1)* %104 to float addrspace(1)*
  store float %103, float addrspace(1)* %105, align 4
  %106 = getelementptr inbounds float, float addrspace(1)* %1, i64 21
  %107 = load float, float addrspace(1)* %106, align 4
  %108 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %107) readnone nounwind willreturn
  %109 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 21
  %110 = bitcast i32 addrspace(1)* %109 to float addrspace(1)*
  store float %108, float addrspace(1)* %110, align 4
  %111 = getelementptr inbounds float, float addrspace(1)* %1, i64 22
  %112 = load float, float addrspace(1)* %111, align 4
  %113 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %112) readnone nounwind willreturn
  %114 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 22
  %115 = bitcast i32 addrspace(1)* %114 to float addrspace(1)*
  store float %113, float addrspace(1)* %115, align 4
  %116 = getelementptr inbounds float, float addrspace(1)* %1, i64 23
  %117 = load float, float addrspace(1)* %116, align 4
  %118 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atan.f32"(float %117) readnone nounwind willreturn
  %119 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 23
  %120 = bitcast i32 addrspace(1)* %119 to float addrspace(1)*
  store float %118, float addrspace(1)* %120, align 4
  %121 = getelementptr inbounds float, float addrspace(1)* %1, i64 24
  %122 = load float, float addrspace(1)* %121, align 4
  %123 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %122) readnone nounwind willreturn
  %124 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 24
  %125 = bitcast i32 addrspace(1)* %124 to float addrspace(1)*
  store float %123, float addrspace(1)* %125, align 4
  %126 = getelementptr inbounds float, float addrspace(1)* %1, i64 25
  %127 = load float, float addrspace(1)* %126, align 4
  %128 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %127) readnone nounwind willreturn
  %129 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 25
  %130 = bitcast i32 addrspace(1)* %129 to float addrspace(1)*
  store float %128, float addrspace(1)* %130, align 4
  %131 = getelementptr inbounds float, float addrspace(1)* %1, i64 26
  %132 = load float, float addrspace(1)* %131, align 4
  %133 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %132) readnone nounwind willreturn
  %134 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 26
  %135 = bitcast i32 addrspace(1)* %134 to float addrspace(1)*
  store float %133, float addrspace(1)* %135, align 4
  %136 = getelementptr inbounds float, float addrspace(1)* %1, i64 27
  %137 = load float, float addrspace(1)* %136, align 4
  %138 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %137) readnone nounwind willreturn
  %139 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 27
  %140 = bitcast i32 addrspace(1)* %139 to float addrspace(1)*
  store float %138, float addrspace(1)* %140, align 4
  %141 = getelementptr inbounds float, float addrspace(1)* %1, i64 28
  %142 = load float, float addrspace(1)* %141, align 4
  %143 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %142) readnone nounwind willreturn
  %144 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 28
  %145 = bitcast i32 addrspace(1)* %144 to float addrspace(1)*
  store float %143, float addrspace(1)* %145, align 4
  %146 = getelementptr inbounds float, float addrspace(1)* %1, i64 29
  %147 = load float, float addrspace(1)* %146, align 4
  %148 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %147) readnone nounwind willreturn
  %149 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 29
  %150 = bitcast i32 addrspace(1)* %149 to float addrspace(1)*
  store float %148, float addrspace(1)* %150, align 4
  %151 = getelementptr inbounds float, float addrspace(1)* %1, i64 30
  %152 = load float, float addrspace(1)* %151, align 4
  %153 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %152) readnone nounwind willreturn
  %154 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 30
  %155 = bitcast i32 addrspace(1)* %154 to float addrspace(1)*
  store float %153, float addrspace(1)* %155, align 4
  %156 = getelementptr inbounds float, float addrspace(1)* %1, i64 31
  %157 = load float, float addrspace(1)* %156, align 4
  %158 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %157) readnone nounwind willreturn
  %159 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 31
  %160 = bitcast i32 addrspace(1)* %159 to float addrspace(1)*
  store float %158, float addrspace(1)* %160, align 4
  %161 = getelementptr inbounds float, float addrspace(1)* %1, i64 32
  %162 = load float, float addrspace(1)* %161, align 4
  %163 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %162) readnone nounwind willreturn
  %164 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 32
  %165 = bitcast i32 addrspace(1)* %164 to float addrspace(1)*
  store float %163, float addrspace(1)* %165, align 4
  %166 = getelementptr inbounds float, float addrspace(1)* %1, i64 33
  %167 = load float, float addrspace(1)* %166, align 4
  %168 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %167) readnone nounwind willreturn
  %169 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 33
  %170 = bitcast i32 addrspace(1)* %169 to float addrspace(1)*
  store float %168, float addrspace(1)* %170, align 4
  %171 = getelementptr inbounds float, float addrspace(1)* %1, i64 34
  %172 = load float, float addrspace(1)* %171, align 4
  %173 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %172) readnone nounwind willreturn
  %174 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 34
  %175 = bitcast i32 addrspace(1)* %174 to float addrspace(1)*
  store float %173, float addrspace(1)* %175, align 4
  %176 = getelementptr inbounds float, float addrspace(1)* %1, i64 35
  %177 = load float, float addrspace(1)* %176, align 4
  %178 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asin.f32"(float %177) readnone nounwind willreturn
  %179 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 35
  %180 = bitcast i32 addrspace(1)* %179 to float addrspace(1)*
  store float %178, float addrspace(1)* %180, align 4
  ret void
}

declare float @"air.fast_tan.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_atan.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_asin.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!39, !40, !41, !42, !43, !44, !45, !46, !47}
!air.kernel = !{!52}
!air.compile_options = !{!53, !54, !55}
!llvm.ident = !{!56}
!air.version = !{!57}
!air.language_version = !{!58}
!air.source_file_name = !{!59}
!39 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!40 = !{i32 1, !"wchar_size", i32 4}
!41 = !{i32 7, !"frame-pointer", i32 2}
!42 = !{i32 7, !"air.max_device_buffers", i32 31}
!43 = !{i32 7, !"air.max_constant_buffers", i32 31}
!44 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!45 = !{i32 7, !"air.max_textures", i32 128}
!46 = !{i32 7, !"air.max_read_write_textures", i32 8}
!47 = !{i32 7, !"air.max_samplers", i32 16}
!48 = !{}
!49 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!50 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!51 = !{!49, !50}
!52 = !{void (i32 addrspace(1)*, float addrspace(1)*)* @"kernel_fast_inverse_trig", !48, !51}
!53 = !{!"air.compile.denorms_disable"}
!54 = !{!"air.compile.fast_math_enable"}
!55 = !{!"air.compile.framebuffer_fetch_enable"}
!56 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!57 = !{i32 2, i32 8, i32 0}
!58 = !{!"Metal", i32 4, i32 0, i32 0}
!59 = !{!"kernel_fast_inverse_trig.metal"}
