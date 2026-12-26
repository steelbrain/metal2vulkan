; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_three_loop_shapes.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"three_loop_shapes"(i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 %2) local_unnamed_addr argmemonly nounwind norecurse nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = zext i32 %2 to i64
  %5 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %4
  %6 = load i32, i32 addrspace(1)* %5, align 4
  br label %7

7:
  %8 = phi i32 [ 0, %3 ], [ %52, %50 ]
  %9 = phi i32 [ 0, %3 ], [ %43, %50 ]
  %10 = phi i32 [ 0, %3 ], [ %13, %50 ]
  %11 = mul nuw nsw i32 %10, 7
  %12 = add i32 %11, %6
  %13 = add nuw nsw i32 %10, 1
  br label %14

14:
  %15 = phi i32 [ %8, %7 ], [ %44, %45 ]
  %16 = phi i32 [ %9, %7 ], [ %43, %45 ]
  %17 = phi i32 [ 0, %7 ], [ %46, %45 ]
  %18 = mul nuw nsw i32 %17, 3
  %19 = add i32 %12, %18
  %20 = and i32 %19, 7
  %21 = icmp eq i32 %20, 5
  br i1 %21, label %41, label %22

22:
  %23 = and i32 %19, 3
  switch i32 %23, label %31 [ i32 0, label %24 i32 1, label %26 i32 2, label %28 ]

24:
  %25 = add i32 %19, %15
  br label %33

26:
  %27 = xor i32 %19, %15
  br label %33

28:
  %29 = mul i32 %15, 3
  %30 = add i32 %29, 1
  br label %33

31:
  %32 = sub i32 %15, %19
  br label %33

33:
  %34 = phi i32 [ %32, %31 ], [ %30, %28 ], [ %27, %26 ], [ %25, %24 ]
  %35 = add i32 %16, 1
  %36 = and i32 %19, 15
  %37 = icmp eq i32 %36, 9
  %38 = add i32 %34, 2
  %39 = select i1 %37, i32 7, i32 0
  %40 = select i1 %37, i32 %34, i32 %38
  br label %41

41:
  %42 = phi i32 [ 5, %14 ], [ %39, %33 ]
  %43 = phi i32 [ %16, %14 ], [ %35, %33 ]
  %44 = phi i32 [ %15, %14 ], [ %40, %33 ]
  switch i32 %42, label %48 [ i32 0, label %45 i32 7, label %45 ]

45:
  %46 = add nuw nsw i32 %17, 1
  %47 = icmp eq i32 %46, 5
  br i1 %47, label %48, label %14, !llvm.loop !63

48:
  %49 = icmp ugt i32 %43, 16
  br i1 %49, label %54, label %50

50:
  %51 = mul i32 %44, 5
  %52 = add i32 %51, %10
  %53 = icmp eq i32 %13, 6
  br i1 %53, label %54, label %7, !llvm.loop !65

54:
  %55 = phi i32 [ 6, %50 ], [ %13, %48 ]
  %56 = phi i32 [ %52, %50 ], [ %44, %48 ]
  %57 = or i32 %6, 1
  br label %58

58:
  %59 = phi i32 [ %57, %54 ], [ %72, %70 ]
  %60 = phi i32 [ 0, %54 ], [ %61, %70 ]
  %61 = add nuw nsw i32 %60, 1
  %62 = and i32 %59, 3
  %63 = icmp eq i32 %62, 3
  br i1 %63, label %64, label %66

64:
  %65 = xor i32 %59, %56
  br label %75

66:
  %67 = icmp eq i32 %60, 9
  br i1 %67, label %68, label %70

68:
  %69 = add i32 %56, 1000
  br label %75

70:
  %71 = mul i32 %59, 3
  %72 = add i32 %71, 1
  %73 = and i32 %72, 255
  %74 = icmp eq i32 %73, 0
  br i1 %74, label %75, label %58, !llvm.loop !67

75:
  %76 = phi i32 [ %61, %64 ], [ 10, %68 ], [ %61, %70 ]
  %77 = phi i32 [ %65, %64 ], [ %69, %68 ], [ %56, %70 ]
  %78 = mul i32 %6, 3
  br label %94

79:
  %80 = add i32 %77, %76
  %81 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %4
  store i32 %80, i32 addrspace(1)* %81, align 4
  %82 = add i32 %2, 8
  %83 = zext i32 %82 to i64
  %84 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %83
  store i32 %43, i32 addrspace(1)* %84, align 4
  %85 = add i32 %2, 16
  %86 = zext i32 %85 to i64
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %86
  store i32 %55, i32 addrspace(1)* %87, align 4
  %88 = add i32 %2, 24
  %89 = zext i32 %88 to i64
  %90 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %89
  store i32 %76, i32 addrspace(1)* %90, align 4
  %91 = add i32 %2, 32
  %92 = zext i32 %91 to i64
  %93 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %92
  store i32 %117, i32 addrspace(1)* %93, align 4
  ret void

94:
  %95 = phi i32 [ 0, %75 ], [ %119, %116 ]
  %96 = phi i32 [ 0, %75 ], [ %117, %116 ]
  %97 = add i32 %95, %78
  %98 = urem i32 %97, 5
  switch i32 %98, label %108 [ i32 0, label %99 i32 2, label %99 i32 1, label %101 i32 3, label %105 ]

99:
  %100 = add i32 %96, %97
  br label %112

101:
  %102 = xor i32 %96, %97
  %103 = and i32 %97, 1
  %104 = icmp eq i32 %103, 0
  br i1 %104, label %112, label %116

105:
  %106 = mul i32 %96, 3
  %107 = add i32 %106, 1
  br label %112

108:
  %109 = icmp ugt i32 %96, 4000
  %110 = select i1 %109, i32 7, i32 %95
  %111 = add i32 %96, 5
  br label %112

112:
  %113 = phi i32 [ %111, %108 ], [ %107, %105 ], [ %102, %101 ], [ %100, %99 ]
  %114 = phi i32 [ %110, %108 ], [ %95, %105 ], [ %95, %101 ], [ %95, %99 ]
  %115 = add i32 %113, 1
  br label %116

116:
  %117 = phi i32 [ %115, %112 ], [ %102, %101 ]
  %118 = phi i32 [ %114, %112 ], [ %95, %101 ]
  %119 = add nuw nsw i32 %118, 1
  %120 = icmp ult i32 %118, 6
  br i1 %120, label %94, label %79, !llvm.loop !69
}

!llvm.module.flags = !{!41, !42, !43, !44, !45, !46, !47, !48, !49}
!air.kernel = !{!55}
!air.compile_options = !{!56, !57, !58}
!llvm.ident = !{!59}
!air.version = !{!60}
!air.language_version = !{!61}
!air.source_file_name = !{!62}
!41 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!42 = !{i32 1, !"wchar_size", i32 4}
!43 = !{i32 7, !"frame-pointer", i32 2}
!44 = !{i32 7, !"air.max_device_buffers", i32 31}
!45 = !{i32 7, !"air.max_constant_buffers", i32 31}
!46 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!47 = !{i32 7, !"air.max_textures", i32 128}
!48 = !{i32 7, !"air.max_read_write_textures", i32 8}
!49 = !{i32 7, !"air.max_samplers", i32 16}
!50 = !{}
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!53 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!54 = !{!51, !52, !53}
!55 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"three_loop_shapes", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 3, i32 0, i32 0}
!62 = !{!"/private/tmp/mirror/cfg/kernel_three_loop_shapes.metal"}
!64 = !{!"llvm.loop.mustprogress"}
!63 = distinct !{!63, !64}
!66 = !{!"llvm.loop.mustprogress"}
!65 = distinct !{!65, !66}
!68 = !{!"llvm.loop.mustprogress"}
!67 = distinct !{!67, !68}
!70 = !{!"llvm.loop.mustprogress"}
!69 = distinct !{!69, !70}
