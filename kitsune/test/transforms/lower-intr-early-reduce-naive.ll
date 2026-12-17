; Check that the kit.reduce intrinsic with the `Direct` strategy is lowered
; correctly by the kit-lower-intrinsics-early-pass. This will only lower calls
; with a CPU-centric tapir target.
;
; RUN: opt -passes='kit-lower-intrinsics<early>' -S %s | FileCheck %s

declare void @reducer(ptr, i32, ptr)

; CHECK-LABEL: @custom
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: call void @reducer(ptr %[[RES]], i32 %[[N]], ptr null)
; CHECK-NEXT: ret void
define void @custom(ptr %res, i32 %n) {
  call void (i32, i32, ptr, i32, i32, i32, i32, ...) @llvm.kit.reduce(i32 1, i32 0, ptr %res, i32 %n, i32 1, i32 2, i32 1, ptr @reducer, ptr null)
  ret void
}

; CHECK-LABEL: @and
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i16 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i16, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = and i16 %[[CURR]], %[[N]]
; CHECK-NEXT: store i16 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @and(ptr %res, i16 %n) {
  call void (i32, i32, ptr, i16, i32, i32, i16, ...) @llvm.kit.reduce(i32 1, i32 1, ptr %res, i16 %n, i32 1, i32 2, i16 65535)
  ret void
}

; CHECK-LABEL: @or
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i8 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i8, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = or i8 %[[CURR]], %[[N]]
; CHECK-NEXT: store i8 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @or(ptr %res, i8 %n) {
  call void (i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 2, ptr %res, i8 %n, i32 1, i32 1, i8 0)
  ret void
}

; CHECK-LABEL: @xor
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i32, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = xor i32 %[[CURR]], %[[N]]
; CHECK-NEXT: store i32 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @xor(ptr %res, i32 %n) {
  call void (i32, i32, ptr, i32, i32, i32, i32, ...) @llvm.kit.reduce(i32 1, i32 3, ptr %res, i32 %n, i32 1, i32 4, i32 0)
  ret void
}

; CHECK-LABEL: @add
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = add i64 %[[CURR]], %[[N]]
; CHECK-NEXT: store i64 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @add(ptr %res, i64 %n) {
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %res, i64 %n, i32 1, i32 8, i64 0)
  ret void
}

; CHECK-LABEL: @fadd
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: float %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = fadd float %[[CURR]], %[[N]]
; CHECK-NEXT: store float %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fadd(ptr %res, float %n) {
  call void (i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 1, i32 6, ptr %res, float %n, i32 1, i32 4, float 0.0)
  ret void
}

; CHECK-LABEL: @mul
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i32, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = mul i32 %[[CURR]], %[[N]]
; CHECK-NEXT: store i32 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @mul(ptr %res, i32 %n) {
  call void (i32, i32, ptr, i32, i32, i32, i32, ...) @llvm.kit.reduce(i32 1, i32 7, ptr %res, i32 %n, i32 1, i32 4, i32 0)
  ret void
}

; CHECK-LABEL: @fmul
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: double %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = fmul double %[[CURR]], %[[N]]
; CHECK-NEXT: store double %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fmul(ptr %res, double %n) {
  call void (i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 1, i32 8, ptr %res, double %n, i32 1, i32 8, double 0.0)
  ret void
}

; CHECK-LABEL: @sub
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = sub i64 %[[CURR]], %[[N]]
; CHECK-NEXT: store i64 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @sub(ptr %res, i64 %n) {
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 9, ptr %res, i64 %n, i32 1, i32 8, i64 0)
  ret void
}

; CHECK-LABEL: @fsub
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: float %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = fsub float %[[CURR]], %[[N]]
; CHECK-NEXT: store float %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fsub(ptr %res, float %n) {
  call void (i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 1, i32 10, ptr %res, float %n, i32 1, i32 4, float 0.0)
  ret void
}

; CHECK-LABEL: @fmax
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: double %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call nsz double @llvm.maxnum.f64(double %[[CURR]], double %[[N]])
; CHECK-NEXT: store double %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fmax(ptr %res, double %n) {
  call void (i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 1, i32 16, ptr %res, double %n, i32 1, i32 8, double f0x0010000000000000)
  ret void
}

; CHECK-LABEL: @fmaximum
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: float %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call float @llvm.maximum.f32(float %[[CURR]], float %[[N]])
; CHECK-NEXT: store float %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fmaximum(ptr %res, float %n) {
  call void (i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 1, i32 17, ptr %res, float %n, i32 1, i32 4, float f0x00800000)
  ret void
}

; CHECK-LABEL: @fmaximumnum
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: float %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call float @llvm.maximumnum.f32(float %[[CURR]], float %[[N]])
; CHECK-NEXT: store float %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fmaximumnum(ptr %res, float %n) {
  call void (i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 1, i32 18, ptr %res, float %n, i32 1, i32 4, float f0x00800000)
  ret void
}

; CHECK-LABEL: @fmin
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: double %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call nsz double @llvm.minnum.f64(double %[[CURR]], double %[[N]])
; CHECK-NEXT: store double %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fmin(ptr %res, double %n) {
  call void (i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 1, i32 20, ptr %res, double %n, i32 1, i32 8, double f0x7FEFFFFFFFFFFFFF)
  ret void
}

; CHECK-LABEL: @fminimum
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: float %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call float @llvm.minimum.f32(float %[[CURR]], float %[[N]])
; CHECK-NEXT: store float %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fminimum(ptr %res, float %n) {
  call void (i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 1, i32 21, ptr %res, float %n, i32 1, i32 4, float f0x7F7FFFFF)
  ret void
}

; CHECK-LABEL: @fminimumnum
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: float %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call float @llvm.minimumnum.f32(float %[[CURR]], float %[[N]])
; CHECK-NEXT: store float %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @fminimumnum(ptr %res, float %n) {
  call void (i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 1, i32 22, ptr %res, float %n, i32 1, i32 4, float f0x7F7FFFFF)
  ret void
}

; CHECK-LABEL: @smax
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i8 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i8, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call i8 @llvm.smax.i8(i8 %[[CURR]], i8 %[[N]])
; CHECK-NEXT: store i8 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @smax(ptr %res, i8 %n) {
  call void (i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 24, ptr %res, i8 %n, i32 1, i32 1, i8 -128)
  ret void
}

; CHECK-LABEL: @smin
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i32, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call i32 @llvm.smin.i32(i32 %[[CURR]], i32 %[[N]])
; CHECK-NEXT: store i32 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @smin(ptr %res, i32 %n) {
  call void (i32, i32, ptr, i32, i32, i32, i32, ...) @llvm.kit.reduce(i32 1, i32 25, ptr %res, i32 %n, i32 1, i32 4, i32 0)
  ret void
}

; CHECK-LABEL: @umax
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i16 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i16, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call i16 @llvm.umax.i16(i16 %[[CURR]], i16 %[[N]])
; CHECK-NEXT: store i16 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @umax(ptr %res, i16 %n) {
  call void (i32, i32, ptr, i16, i32, i32, i16, ...) @llvm.kit.reduce(i32 1, i32 26, ptr %res, i16 %n, i32 1, i32 2, i16 -32768)
  ret void
}

; CHECK-LABEL: @umin
; CHECK-SAME: ptr %[[RES:[^,]+]]
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: %[[CURR:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call i64 @llvm.umin.i64(i64 %[[CURR]], i64 %[[N]])
; CHECK-NEXT: store i64 %[[NEW]], ptr %[[RES]]
; CHECK-NEXT: ret void
define void @umin(ptr %res, i64 %n) {
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 27, ptr %res, i64 %n, i32 1, i32 8, i64 -1)
  ret void
}
