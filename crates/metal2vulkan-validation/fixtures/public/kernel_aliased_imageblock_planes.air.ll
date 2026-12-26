; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_aliased_imageblock_planes.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_aliased_imageblock_planes"(%"struct.metal::_imageblock_base" %0, <2 x i16> noundef %1) local_unnamed_addr nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="32" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %1, i32 0, i16 0) readonly nounwind willreturn
  %4 = bitcast i8 addrspace(4)* %3 to <4 x half> addrspace(4)*
  %5 = load <4 x half>, <4 x half> addrspace(4)* %4, align 8
  %6 = getelementptr inbounds i8, i8 addrspace(4)* %3, i64 8
  %7 = bitcast i8 addrspace(4)* %6 to <4 x half> addrspace(4)*
  %8 = load <4 x half>, <4 x half> addrspace(4)* %7, align 8
  %9 = getelementptr inbounds i8, i8 addrspace(4)* %3, i64 16
  %10 = bitcast i8 addrspace(4)* %9 to half addrspace(4)*
  %11 = load half, half addrspace(4)* %10, align 8
  %12 = extractelement <4 x half> %5, i64 0
  %13 = fadd reassoc nnan ninf nsz arcp contract afn half %12, 0xH3C00
  %14 = insertelement <4 x half> undef, half %13, i64 0
  %15 = extractelement <4 x half> %8, i64 1
  %16 = fadd reassoc nnan ninf nsz arcp contract afn half %15, 0xH4000
  %17 = insertelement <4 x half> %14, half %16, i64 1
  %18 = fadd reassoc nnan ninf nsz arcp contract afn half %11, 0xH4200
  %19 = insertelement <4 x half> %17, half %18, i64 2
  %20 = extractelement <4 x half> %5, i64 3
  %21 = fmul reassoc nnan ninf nsz arcp contract afn half %20, 0xH4000
  %22 = insertelement <4 x half> %19, half %21, i64 3
  store <4 x half> %22, <4 x half> addrspace(4)* %4, align 8
  %23 = extractelement <4 x half> %8, i64 0
  %24 = fmul reassoc nnan ninf nsz arcp contract afn half %23, 0xH4000
  %25 = insertelement <4 x half> undef, half %24, i64 0
  %26 = extractelement <4 x half> %5, i64 1
  %27 = fadd reassoc nnan ninf nsz arcp contract afn half %26, 0xH4400
  %28 = insertelement <4 x half> %25, half %27, i64 1
  %29 = fmul reassoc nnan ninf nsz arcp contract afn half %11, 0xH4200
  %30 = insertelement <4 x half> %28, half %29, i64 2
  %31 = extractelement <4 x half> %8, i64 3
  %32 = fadd reassoc nnan ninf nsz arcp contract afn half %31, 0xH4500
  %33 = insertelement <4 x half> %30, half %32, i64 3
  store <4 x half> %33, <4 x half> addrspace(4)* %7, align 8
  %34 = extractelement <4 x half> %5, i64 2
  %35 = extractelement <4 x half> %8, i64 2
  %36 = fadd reassoc nnan ninf nsz arcp contract afn half %35, %34
  %37 = fadd reassoc nnan ninf nsz arcp contract afn half %36, %11
  store half %37, half addrspace(4)* %10, align 8
  ret void
}

declare i8 addrspace(4)* @"air.imageblock_data"(<2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!45, !46, !47, !48, !49, !50, !51, !52, !53}
!air.kernel = !{!59}
!air.compile_options = !{!60, !61, !62}
!llvm.ident = !{!63}
!air.version = !{!64}
!air.language_version = !{!65}
!air.source_file_name = !{!66}
!45 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!46 = !{i32 1, !"wchar_size", i32 4}
!47 = !{i32 7, !"frame-pointer", i32 2}
!48 = !{i32 7, !"air.max_device_buffers", i32 31}
!49 = !{i32 7, !"air.max_constant_buffers", i32 31}
!50 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!51 = !{i32 7, !"air.max_textures", i32 128}
!52 = !{i32 7, !"air.max_read_write_textures", i32 8}
!53 = !{i32 7, !"air.max_samplers", i32 16}
!54 = !{}
!55 = !{i32 0, i32 8, i32 0, !"half4", !"color", i32 8, i32 8, i32 0, !"half4", !"aux", i32 16, i32 2, i32 0, !"half", !"depth"}
!56 = !{i32 0, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 24, !"air.struct_type_info", !55, !"air.alias_implicit_imageblock", !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"imageblock<ColorBlock, layout_explicit>", !"air.arg_name", !"block"}
!57 = !{i32 1, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"position"}
!58 = !{!56, !57}
!59 = !{void (%"struct.metal::_imageblock_base", <2 x i16>)* @"kernel_aliased_imageblock_planes", !54, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!64 = !{i32 2, i32 8, i32 0}
!65 = !{!"Metal", i32 4, i32 0, i32 0}
!66 = !{!"/privatevalidation/fixtures/public/kernel_aliased_imageblock_planes.metal"}
