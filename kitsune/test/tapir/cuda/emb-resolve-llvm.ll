; Check that llvm intrinsics are resolved correctly. This only checks for some
; intrinsics which is not terribly useful in the grand scheme of things.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^,]+]]
; CHECK-SAME: double %[[Y:[^)]+]]
; CHECK-NEXT: call float @__nv_tanf(float %[[X]])
; CHECK-NEXT: call double @__nv_sqrt(double %[[Y]])
; CHECK-NEXT: ret void

define void @f(float %x, double %y) {
  %call1 = call float @llvm.tan.f32(float %x)
  %call2 = call double @llvm.sqrt.f64(double %y)
  ret void
}
