; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "-"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define i32 @"fragment_rate_map_blit"(<4 x float> noundef %0, i8 addrspace(2)* align 1 readonly nocapture noundef "air-buffer-no-alias" %1, i8 addrspace(1)* %2) local_unnamed_addr readonly nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = shufflevector <4 x float> %0, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %5 = bitcast i8 addrspace(2)* %1 to i8 addrspace(2)*
  %6 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i8 addrspace(2)*, i32) @"air.map_physical_to_screen_coordinates.v2f32.p2i8.i32"(<2 x float> %4, i8 addrspace(2)* readonly nocapture %5, i32 0) argmemonly readonly nounwind willreturn
  %7 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>) @"air.fast_floor.v2f32"(<2 x float> %6) readnone nounwind willreturn
  %8 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_width_texture_2d"(i8 addrspace(1)* readonly nocapture %2, i32 0) argmemonly readonly nounwind willreturn
  %9 = add i32 %8, -1
  %10 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %9) readnone nounwind willreturn
  %11 = insertelement <2 x float> undef, float %10, i64 0
  %12 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_height_texture_2d"(i8 addrspace(1)* readonly nocapture %2, i32 0) argmemonly readonly nounwind willreturn
  %13 = add i32 %12, -1
  %14 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %13) readnone nounwind willreturn
  %15 = insertelement <2 x float> %11, float %14, i64 1
  %16 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, <2 x float>, <2 x float>) @"air.fast_clamp.v2f32"(<2 x float> %7, <2 x float> zeroinitializer, <2 x float> %15) readnone nounwind willreturn
  %17 = tail call <2 x i32> (<2 x float>) @"air.convert.u.v2i32.f.v2f32"(<2 x float> %16) readnone nounwind willreturn
  %18 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %19 = tail call { <4 x i32>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) @"air.read_texture_2d.u.v4i32"(i8 addrspace(1)* readonly nocapture %2, i8 addrspace(2)* %18, <2 x i32> %17, <2 x i32> zeroinitializer, i32 0, i32 1) argmemonly readonly nounwind willreturn
  %20 = extractvalue { <4 x i32>, i8 } %19, 0
  %21 = extractelement <4 x i32> %20, i64 0
  ret i32 %21
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i32> @"air.convert.u.v2i32.f.v2f32"(<2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x float> @"air.fast_floor.v2f32"(<2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x float> @"air.map_physical_to_screen_coordinates.v2f32.p2i8.i32"(<2 x float>, i8 addrspace(2)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare <2 x float> @"air.fast_clamp.v2f32"(<2 x float>, <2 x float>, <2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.get_width_texture_2d"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_height_texture_2d"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i8 addrspace(2)* @"air.get_read_sampler"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i32>, i8 } @"air.read_texture_2d.u.v4i32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!43, !44, !45, !46, !47, !48, !49, !50, !51}
!air.fragment = !{!58}
!air.compile_options = !{!59, !60, !61}
!llvm.ident = !{!62}
!air.version = !{!63}
!air.language_version = !{!64}
!43 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
!44 = !{i32 1, !"wchar_size", i32 4}
!45 = !{i32 7, !"frame-pointer", i32 2}
!46 = !{i32 7, !"air.max_device_buffers", i32 31}
!47 = !{i32 7, !"air.max_constant_buffers", i32 31}
!48 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!49 = !{i32 7, !"air.max_textures", i32 128}
!50 = !{i32 7, !"air.max_read_write_textures", i32 8}
!51 = !{i32 7, !"air.max_samplers", i32 16}
!52 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint"}
!53 = !{!52}
!54 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!55 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"metal::rasterization_rate_map_data", !"air.arg_name", !"map"}
!56 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<uint, read>", !"air.arg_name", !"screen"}
!57 = !{!54, !55, !56}
!58 = !{i32 (<4 x float>, i8 addrspace(2)*, i8 addrspace(1)*)* @"fragment_rate_map_blit", !53, !57}
!59 = !{!"air.compile.denorms_disable"}
!60 = !{!"air.compile.fast_math_enable"}
!61 = !{!"air.compile.framebuffer_fetch_enable"}
!62 = !{!"Apple metal version 32023.921 (metalfe-32023.921.6)"}
!63 = !{i32 2, i32 8, i32 0}
!64 = !{!"Metal", i32 4, i32 0, i32 0}
