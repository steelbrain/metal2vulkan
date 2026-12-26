; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_float_to_integer_saturates.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_float_to_integer_saturates"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, half addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly noundef "air-buffer-no-alias" %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = load float, float addrspace(1)* %0, align 4
  %5 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  %6 = load float, float addrspace(1)* %5, align 4
  %7 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  %8 = load float, float addrspace(1)* %7, align 4
  %9 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  %10 = load float, float addrspace(1)* %9, align 4
  %11 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  %12 = load float, float addrspace(1)* %11, align 4
  %13 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  %14 = load float, float addrspace(1)* %13, align 4
  %15 = load half, half addrspace(1)* %1, align 2
  %16 = getelementptr inbounds half, half addrspace(1)* %1, i64 1
  %17 = load half, half addrspace(1)* %16, align 2
  %18 = getelementptr inbounds half, half addrspace(1)* %1, i64 2
  %19 = load half, half addrspace(1)* %18, align 2
  %20 = getelementptr inbounds half, half addrspace(1)* %1, i64 3
  %21 = load half, half addrspace(1)* %20, align 2
  %22 = getelementptr inbounds half, half addrspace(1)* %1, i64 4
  %23 = load half, half addrspace(1)* %22, align 2
  %24 = getelementptr inbounds half, half addrspace(1)* %1, i64 5
  %25 = load half, half addrspace(1)* %24, align 2
  %26 = tail call i32 (float) @"air.convert.s.i32.f.f32"(float %4) readnone nounwind willreturn
  store i32 %26, i32 addrspace(1)* %2, align 4
  %27 = tail call i32 (float) @"air.convert.u.i32.f.f32"(float %4) readnone nounwind willreturn
  %28 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 1
  store i32 %27, i32 addrspace(1)* %28, align 4
  %29 = tail call i16 (float) @"air.convert.s.i16.f.f32"(float %4) readnone nounwind willreturn
  %30 = sext i16 %29 to i32
  %31 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 2
  store i32 %30, i32 addrspace(1)* %31, align 4
  %32 = tail call i16 (float) @"air.convert.u.i16.f.f32"(float %4) readnone nounwind willreturn
  %33 = zext i16 %32 to i32
  %34 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 3
  store i32 %33, i32 addrspace(1)* %34, align 4
  %35 = tail call i8 (float) @"air.convert.s.i8.f.f32"(float %4) readnone nounwind willreturn
  %36 = sext i8 %35 to i32
  %37 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 4
  store i32 %36, i32 addrspace(1)* %37, align 4
  %38 = tail call i8 (float) @"air.convert.u.i8.f.f32"(float %4) readnone nounwind willreturn
  %39 = zext i8 %38 to i32
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 5
  store i32 %39, i32 addrspace(1)* %40, align 4
  %41 = tail call i32 (float) @"air.convert.s.i32.f.f32"(float %6) readnone nounwind willreturn
  %42 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 6
  store i32 %41, i32 addrspace(1)* %42, align 4
  %43 = tail call i32 (float) @"air.convert.u.i32.f.f32"(float %6) readnone nounwind willreturn
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 7
  store i32 %43, i32 addrspace(1)* %44, align 4
  %45 = tail call i16 (float) @"air.convert.s.i16.f.f32"(float %6) readnone nounwind willreturn
  %46 = sext i16 %45 to i32
  %47 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 8
  store i32 %46, i32 addrspace(1)* %47, align 4
  %48 = tail call i16 (float) @"air.convert.u.i16.f.f32"(float %6) readnone nounwind willreturn
  %49 = zext i16 %48 to i32
  %50 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 9
  store i32 %49, i32 addrspace(1)* %50, align 4
  %51 = tail call i8 (float) @"air.convert.s.i8.f.f32"(float %6) readnone nounwind willreturn
  %52 = sext i8 %51 to i32
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 10
  store i32 %52, i32 addrspace(1)* %53, align 4
  %54 = tail call i8 (float) @"air.convert.u.i8.f.f32"(float %6) readnone nounwind willreturn
  %55 = zext i8 %54 to i32
  %56 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 11
  store i32 %55, i32 addrspace(1)* %56, align 4
  %57 = tail call i32 (float) @"air.convert.s.i32.f.f32"(float %8) readnone nounwind willreturn
  %58 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 12
  store i32 %57, i32 addrspace(1)* %58, align 4
  %59 = tail call i32 (float) @"air.convert.u.i32.f.f32"(float %8) readnone nounwind willreturn
  %60 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 13
  store i32 %59, i32 addrspace(1)* %60, align 4
  %61 = tail call i16 (float) @"air.convert.s.i16.f.f32"(float %8) readnone nounwind willreturn
  %62 = sext i16 %61 to i32
  %63 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 14
  store i32 %62, i32 addrspace(1)* %63, align 4
  %64 = tail call i16 (float) @"air.convert.u.i16.f.f32"(float %8) readnone nounwind willreturn
  %65 = zext i16 %64 to i32
  %66 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 15
  store i32 %65, i32 addrspace(1)* %66, align 4
  %67 = tail call i8 (float) @"air.convert.s.i8.f.f32"(float %8) readnone nounwind willreturn
  %68 = sext i8 %67 to i32
  %69 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 16
  store i32 %68, i32 addrspace(1)* %69, align 4
  %70 = tail call i8 (float) @"air.convert.u.i8.f.f32"(float %8) readnone nounwind willreturn
  %71 = zext i8 %70 to i32
  %72 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 17
  store i32 %71, i32 addrspace(1)* %72, align 4
  %73 = tail call i32 (float) @"air.convert.s.i32.f.f32"(float %10) readnone nounwind willreturn
  %74 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 18
  store i32 %73, i32 addrspace(1)* %74, align 4
  %75 = tail call i32 (float) @"air.convert.u.i32.f.f32"(float %10) readnone nounwind willreturn
  %76 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 19
  store i32 %75, i32 addrspace(1)* %76, align 4
  %77 = tail call i16 (float) @"air.convert.s.i16.f.f32"(float %10) readnone nounwind willreturn
  %78 = sext i16 %77 to i32
  %79 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 20
  store i32 %78, i32 addrspace(1)* %79, align 4
  %80 = tail call i16 (float) @"air.convert.u.i16.f.f32"(float %10) readnone nounwind willreturn
  %81 = zext i16 %80 to i32
  %82 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 21
  store i32 %81, i32 addrspace(1)* %82, align 4
  %83 = tail call i8 (float) @"air.convert.s.i8.f.f32"(float %10) readnone nounwind willreturn
  %84 = sext i8 %83 to i32
  %85 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 22
  store i32 %84, i32 addrspace(1)* %85, align 4
  %86 = tail call i8 (float) @"air.convert.u.i8.f.f32"(float %10) readnone nounwind willreturn
  %87 = zext i8 %86 to i32
  %88 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 23
  store i32 %87, i32 addrspace(1)* %88, align 4
  %89 = tail call i32 (float) @"air.convert.s.i32.f.f32"(float %12) readnone nounwind willreturn
  %90 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 24
  store i32 %89, i32 addrspace(1)* %90, align 4
  %91 = tail call i32 (float) @"air.convert.u.i32.f.f32"(float %12) readnone nounwind willreturn
  %92 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 25
  store i32 %91, i32 addrspace(1)* %92, align 4
  %93 = tail call i16 (float) @"air.convert.s.i16.f.f32"(float %12) readnone nounwind willreturn
  %94 = sext i16 %93 to i32
  %95 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 26
  store i32 %94, i32 addrspace(1)* %95, align 4
  %96 = tail call i16 (float) @"air.convert.u.i16.f.f32"(float %12) readnone nounwind willreturn
  %97 = zext i16 %96 to i32
  %98 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 27
  store i32 %97, i32 addrspace(1)* %98, align 4
  %99 = tail call i8 (float) @"air.convert.s.i8.f.f32"(float %12) readnone nounwind willreturn
  %100 = sext i8 %99 to i32
  %101 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 28
  store i32 %100, i32 addrspace(1)* %101, align 4
  %102 = tail call i8 (float) @"air.convert.u.i8.f.f32"(float %12) readnone nounwind willreturn
  %103 = zext i8 %102 to i32
  %104 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 29
  store i32 %103, i32 addrspace(1)* %104, align 4
  %105 = tail call i32 (float) @"air.convert.s.i32.f.f32"(float %14) readnone nounwind willreturn
  %106 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 30
  store i32 %105, i32 addrspace(1)* %106, align 4
  %107 = tail call i32 (float) @"air.convert.u.i32.f.f32"(float %14) readnone nounwind willreturn
  %108 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 31
  store i32 %107, i32 addrspace(1)* %108, align 4
  %109 = tail call i16 (float) @"air.convert.s.i16.f.f32"(float %14) readnone nounwind willreturn
  %110 = sext i16 %109 to i32
  %111 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 32
  store i32 %110, i32 addrspace(1)* %111, align 4
  %112 = tail call i16 (float) @"air.convert.u.i16.f.f32"(float %14) readnone nounwind willreturn
  %113 = zext i16 %112 to i32
  %114 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 33
  store i32 %113, i32 addrspace(1)* %114, align 4
  %115 = tail call i8 (float) @"air.convert.s.i8.f.f32"(float %14) readnone nounwind willreturn
  %116 = sext i8 %115 to i32
  %117 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 34
  store i32 %116, i32 addrspace(1)* %117, align 4
  %118 = tail call i8 (float) @"air.convert.u.i8.f.f32"(float %14) readnone nounwind willreturn
  %119 = zext i8 %118 to i32
  %120 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 35
  store i32 %119, i32 addrspace(1)* %120, align 4
  %121 = tail call i32 (half) @"air.convert.s.i32.f.f16"(half %15) readnone nounwind willreturn
  %122 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 36
  store i32 %121, i32 addrspace(1)* %122, align 4
  %123 = tail call i32 (half) @"air.convert.u.i32.f.f16"(half %15) readnone nounwind willreturn
  %124 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 37
  store i32 %123, i32 addrspace(1)* %124, align 4
  %125 = tail call i16 (half) @"air.convert.s.i16.f.f16"(half %15) readnone nounwind willreturn
  %126 = sext i16 %125 to i32
  %127 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 38
  store i32 %126, i32 addrspace(1)* %127, align 4
  %128 = tail call i16 (half) @"air.convert.u.i16.f.f16"(half %15) readnone nounwind willreturn
  %129 = zext i16 %128 to i32
  %130 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 39
  store i32 %129, i32 addrspace(1)* %130, align 4
  %131 = tail call i8 (half) @"air.convert.s.i8.f.f16"(half %15) readnone nounwind willreturn
  %132 = sext i8 %131 to i32
  %133 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 40
  store i32 %132, i32 addrspace(1)* %133, align 4
  %134 = tail call i8 (half) @"air.convert.u.i8.f.f16"(half %15) readnone nounwind willreturn
  %135 = zext i8 %134 to i32
  %136 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 41
  store i32 %135, i32 addrspace(1)* %136, align 4
  %137 = tail call i32 (half) @"air.convert.s.i32.f.f16"(half %17) readnone nounwind willreturn
  %138 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 42
  store i32 %137, i32 addrspace(1)* %138, align 4
  %139 = tail call i32 (half) @"air.convert.u.i32.f.f16"(half %17) readnone nounwind willreturn
  %140 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 43
  store i32 %139, i32 addrspace(1)* %140, align 4
  %141 = tail call i16 (half) @"air.convert.s.i16.f.f16"(half %17) readnone nounwind willreturn
  %142 = sext i16 %141 to i32
  %143 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 44
  store i32 %142, i32 addrspace(1)* %143, align 4
  %144 = tail call i16 (half) @"air.convert.u.i16.f.f16"(half %17) readnone nounwind willreturn
  %145 = zext i16 %144 to i32
  %146 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 45
  store i32 %145, i32 addrspace(1)* %146, align 4
  %147 = tail call i8 (half) @"air.convert.s.i8.f.f16"(half %17) readnone nounwind willreturn
  %148 = sext i8 %147 to i32
  %149 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 46
  store i32 %148, i32 addrspace(1)* %149, align 4
  %150 = tail call i8 (half) @"air.convert.u.i8.f.f16"(half %17) readnone nounwind willreturn
  %151 = zext i8 %150 to i32
  %152 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 47
  store i32 %151, i32 addrspace(1)* %152, align 4
  %153 = tail call i32 (half) @"air.convert.s.i32.f.f16"(half %19) readnone nounwind willreturn
  %154 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 48
  store i32 %153, i32 addrspace(1)* %154, align 4
  %155 = tail call i32 (half) @"air.convert.u.i32.f.f16"(half %19) readnone nounwind willreturn
  %156 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 49
  store i32 %155, i32 addrspace(1)* %156, align 4
  %157 = tail call i16 (half) @"air.convert.s.i16.f.f16"(half %19) readnone nounwind willreturn
  %158 = sext i16 %157 to i32
  %159 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 50
  store i32 %158, i32 addrspace(1)* %159, align 4
  %160 = tail call i16 (half) @"air.convert.u.i16.f.f16"(half %19) readnone nounwind willreturn
  %161 = zext i16 %160 to i32
  %162 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 51
  store i32 %161, i32 addrspace(1)* %162, align 4
  %163 = tail call i8 (half) @"air.convert.s.i8.f.f16"(half %19) readnone nounwind willreturn
  %164 = sext i8 %163 to i32
  %165 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 52
  store i32 %164, i32 addrspace(1)* %165, align 4
  %166 = tail call i8 (half) @"air.convert.u.i8.f.f16"(half %19) readnone nounwind willreturn
  %167 = zext i8 %166 to i32
  %168 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 53
  store i32 %167, i32 addrspace(1)* %168, align 4
  %169 = tail call i32 (half) @"air.convert.s.i32.f.f16"(half %21) readnone nounwind willreturn
  %170 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 54
  store i32 %169, i32 addrspace(1)* %170, align 4
  %171 = tail call i32 (half) @"air.convert.u.i32.f.f16"(half %21) readnone nounwind willreturn
  %172 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 55
  store i32 %171, i32 addrspace(1)* %172, align 4
  %173 = tail call i16 (half) @"air.convert.s.i16.f.f16"(half %21) readnone nounwind willreturn
  %174 = sext i16 %173 to i32
  %175 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 56
  store i32 %174, i32 addrspace(1)* %175, align 4
  %176 = tail call i16 (half) @"air.convert.u.i16.f.f16"(half %21) readnone nounwind willreturn
  %177 = zext i16 %176 to i32
  %178 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 57
  store i32 %177, i32 addrspace(1)* %178, align 4
  %179 = tail call i8 (half) @"air.convert.s.i8.f.f16"(half %21) readnone nounwind willreturn
  %180 = sext i8 %179 to i32
  %181 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 58
  store i32 %180, i32 addrspace(1)* %181, align 4
  %182 = tail call i8 (half) @"air.convert.u.i8.f.f16"(half %21) readnone nounwind willreturn
  %183 = zext i8 %182 to i32
  %184 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 59
  store i32 %183, i32 addrspace(1)* %184, align 4
  %185 = tail call i32 (half) @"air.convert.s.i32.f.f16"(half %23) readnone nounwind willreturn
  %186 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 60
  store i32 %185, i32 addrspace(1)* %186, align 4
  %187 = tail call i32 (half) @"air.convert.u.i32.f.f16"(half %23) readnone nounwind willreturn
  %188 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 61
  store i32 %187, i32 addrspace(1)* %188, align 4
  %189 = tail call i16 (half) @"air.convert.s.i16.f.f16"(half %23) readnone nounwind willreturn
  %190 = sext i16 %189 to i32
  %191 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 62
  store i32 %190, i32 addrspace(1)* %191, align 4
  %192 = tail call i16 (half) @"air.convert.u.i16.f.f16"(half %23) readnone nounwind willreturn
  %193 = zext i16 %192 to i32
  %194 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 63
  store i32 %193, i32 addrspace(1)* %194, align 4
  %195 = tail call i8 (half) @"air.convert.s.i8.f.f16"(half %23) readnone nounwind willreturn
  %196 = sext i8 %195 to i32
  %197 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 64
  store i32 %196, i32 addrspace(1)* %197, align 4
  %198 = tail call i8 (half) @"air.convert.u.i8.f.f16"(half %23) readnone nounwind willreturn
  %199 = zext i8 %198 to i32
  %200 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 65
  store i32 %199, i32 addrspace(1)* %200, align 4
  %201 = tail call i32 (half) @"air.convert.s.i32.f.f16"(half %25) readnone nounwind willreturn
  %202 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 66
  store i32 %201, i32 addrspace(1)* %202, align 4
  %203 = tail call i32 (half) @"air.convert.u.i32.f.f16"(half %25) readnone nounwind willreturn
  %204 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 67
  store i32 %203, i32 addrspace(1)* %204, align 4
  %205 = tail call i16 (half) @"air.convert.s.i16.f.f16"(half %25) readnone nounwind willreturn
  %206 = sext i16 %205 to i32
  %207 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 68
  store i32 %206, i32 addrspace(1)* %207, align 4
  %208 = tail call i16 (half) @"air.convert.u.i16.f.f16"(half %25) readnone nounwind willreturn
  %209 = zext i16 %208 to i32
  %210 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 69
  store i32 %209, i32 addrspace(1)* %210, align 4
  %211 = tail call i8 (half) @"air.convert.s.i8.f.f16"(half %25) readnone nounwind willreturn
  %212 = sext i8 %211 to i32
  %213 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 70
  store i32 %212, i32 addrspace(1)* %213, align 4
  %214 = tail call i8 (half) @"air.convert.u.i8.f.f16"(half %25) readnone nounwind willreturn
  %215 = zext i8 %214 to i32
  %216 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 71
  store i32 %215, i32 addrspace(1)* %216, align 4
  ret void
}

declare i32 @"air.convert.s.i32.f.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.convert.u.i32.f.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.convert.s.i16.f.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.convert.u.i16.f.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 @"air.convert.s.i8.f.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 @"air.convert.u.i8.f.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.convert.s.i32.f.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.convert.u.i32.f.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.convert.s.i16.f.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.convert.u.i16.f.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 @"air.convert.s.i8.f.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 @"air.convert.u.i8.f.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fin"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"hin"}
!53 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"out"}
!54 = !{!51, !52, !53}
!55 = !{void (float addrspace(1)*, half addrspace(1)*, i32 addrspace(1)*)* @"kernel_float_to_integer_saturates", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 4, i32 0, i32 0}
!62 = !{!"kernel_float_to_integer_saturates.metal"}
