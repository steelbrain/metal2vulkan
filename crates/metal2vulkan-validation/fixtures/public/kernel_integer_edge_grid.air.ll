; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_integer_edge_grid.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_integer_edge_grid"(i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = urem i32 %2, 12
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %5
  %7 = load i32, i32 addrspace(1)* %6, align 4
  %8 = add i32 %2, 1
  %9 = urem i32 %8, 12
  %10 = zext i32 %9 to i64
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %10
  %12 = load i32, i32 addrspace(1)* %11, align 4
  %13 = add i32 %2, 2
  %14 = urem i32 %13, 12
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %15
  %17 = load i32, i32 addrspace(1)* %16, align 4
  %18 = mul i32 %2, 17
  %19 = tail call i32 (i32, i1) @"air.clz.i32"(i32 %7, i1 false) readnone nounwind willreturn
  %20 = zext i32 %18 to i64
  %21 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %20
  store i32 %19, i32 addrspace(1)* %21, align 4
  %22 = tail call i32 (i32, i1) @"air.ctz.i32"(i32 %7, i1 false) readnone nounwind willreturn
  %23 = add i32 %18, 1
  %24 = zext i32 %23 to i64
  %25 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %24
  store i32 %22, i32 addrspace(1)* %25, align 4
  %26 = tail call i32 (i32) @"air.popcount.i32"(i32 %7) readnone nounwind willreturn
  %27 = add i32 %18, 2
  %28 = zext i32 %27 to i64
  %29 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %28
  store i32 %26, i32 addrspace(1)* %29, align 4
  %30 = tail call i32 (i32) @"air.abs.s.i32"(i32 %7) readnone nounwind willreturn
  %31 = add i32 %18, 3
  %32 = zext i32 %31 to i64
  %33 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %32
  store i32 %30, i32 addrspace(1)* %33, align 4
  %34 = tail call i32 (i32) @"air.reverse_bits.i32"(i32 %7) readnone nounwind willreturn
  %35 = add i32 %18, 4
  %36 = zext i32 %35 to i64
  %37 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %36
  store i32 %34, i32 addrspace(1)* %37, align 4
  %38 = and i32 %12, 31
  %39 = tail call i32 (i32, i32) @"air.rotate.i32"(i32 %7, i32 %38) readnone nounwind willreturn
  %40 = add i32 %18, 5
  %41 = zext i32 %40 to i64
  %42 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %41
  store i32 %39, i32 addrspace(1)* %42, align 4
  %43 = tail call i32 (i32, i32) @"air.mul_hi.u.i32"(i32 %7, i32 %12) readnone nounwind willreturn
  %44 = add i32 %18, 6
  %45 = zext i32 %44 to i64
  %46 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %45
  store i32 %43, i32 addrspace(1)* %46, align 4
  %47 = tail call i32 (i32, i32, i32) @"air.mad_sat.s.i32"(i32 %7, i32 %12, i32 %17) readnone nounwind willreturn
  %48 = add i32 %18, 7
  %49 = zext i32 %48 to i64
  %50 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %49
  store i32 %47, i32 addrspace(1)* %50, align 4
  %51 = and i32 %12, 15
  %52 = and i32 %17, 15
  %53 = add nuw nsw i32 %52, 1
  %54 = tail call i32 (i32, i32, i32) @"air.extract_bits.u.i32"(i32 %7, i32 %51, i32 %53) readnone nounwind willreturn
  %55 = add i32 %18, 8
  %56 = zext i32 %55 to i64
  %57 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %56
  store i32 %54, i32 addrspace(1)* %57, align 4
  %58 = tail call i32 (i32, i32, i32) @"air.extract_bits.s.i32"(i32 %7, i32 %51, i32 %53) readnone nounwind willreturn
  %59 = add i32 %18, 9
  %60 = zext i32 %59 to i64
  %61 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %60
  store i32 %58, i32 addrspace(1)* %61, align 4
  %62 = and i32 %7, 7
  %63 = add nuw nsw i32 %62, 1
  %64 = tail call i32 (i32, i32, i32, i32) @"air.insert_bits.u.i32"(i32 %7, i32 %12, i32 %52, i32 %63) readnone nounwind willreturn
  %65 = add i32 %18, 10
  %66 = zext i32 %65 to i64
  %67 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %66
  store i32 %64, i32 addrspace(1)* %67, align 4
  %68 = tail call i32 (i32, i32, i32) @"air.extract_bits.u.i32"(i32 %7, i32 16, i32 16) readnone nounwind willreturn
  %69 = add i32 %18, 11
  %70 = zext i32 %69 to i64
  %71 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %70
  store i32 %68, i32 addrspace(1)* %71, align 4
  %72 = tail call i32 (i32, i32, i32, i32) @"air.insert_bits.u.i32"(i32 %7, i32 %12, i32 24, i32 8) readnone nounwind willreturn
  %73 = add i32 %18, 12
  %74 = zext i32 %73 to i64
  %75 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %74
  store i32 %72, i32 addrspace(1)* %75, align 4
  %76 = trunc i32 %7 to i16
  %77 = trunc i32 %12 to i16
  %78 = tail call i16 (i16, i16) @"air.rhadd.u.i16"(i16 %76, i16 %77) readnone nounwind willreturn
  %79 = zext i16 %78 to i32
  %80 = add i32 %18, 13
  %81 = zext i32 %80 to i64
  %82 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %81
  store i32 %79, i32 addrspace(1)* %82, align 4
  %83 = trunc i32 %7 to i8
  %84 = trunc i32 %12 to i8
  %85 = tail call i8 (i8, i8) @"air.add_sat.u.i8"(i8 %83, i8 %84) readnone nounwind willreturn
  %86 = zext i8 %85 to i32
  %87 = add i32 %18, 14
  %88 = zext i32 %87 to i64
  %89 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %88
  store i32 %86, i32 addrspace(1)* %89, align 4
  %90 = tail call i8 (i8, i8) @"air.sub_sat.u.i8"(i8 %83, i8 %84) readnone nounwind willreturn
  %91 = zext i8 %90 to i32
  %92 = add i32 %18, 15
  %93 = zext i32 %92 to i64
  %94 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %93
  store i32 %91, i32 addrspace(1)* %94, align 4
  %95 = tail call i32 (i32, i32) @"air.min.s.i32"(i32 %12, i32 %17) readnone nounwind willreturn
  %96 = tail call i32 (i32, i32) @"air.max.s.i32"(i32 %12, i32 %17) readnone nounwind willreturn
  %97 = tail call i32 (i32, i32, i32) @"air.clamp.s.i32"(i32 %7, i32 %95, i32 %96) readnone nounwind willreturn
  %98 = add i32 %18, 16
  %99 = zext i32 %98 to i64
  %100 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %99
  store i32 %97, i32 addrspace(1)* %100, align 4
  ret void
}

declare i32 @"air.clz.i32"(i32, i1) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.ctz.i32"(i32, i1) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.popcount.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.abs.s.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.reverse_bits.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.rotate.i32"(i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.mul_hi.u.i32"(i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.mad_sat.s.i32"(i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.extract_bits.u.i32"(i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.extract_bits.s.i32"(i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.insert_bits.u.i32"(i32, i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.rhadd.u.i16"(i16, i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 @"air.add_sat.u.i8"(i8, i8) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 @"air.sub_sat.u.i8"(i8, i8) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.clamp.s.i32"(i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.min.s.i32"(i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.max.s.i32"(i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!53 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!54 = !{!51, !52, !53}
!55 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_integer_edge_grid", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 3, i32 1, i32 0}
!62 = !{!"kernel_integer_edge_grid.metal"}
