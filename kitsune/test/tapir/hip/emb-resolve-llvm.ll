; Check that llvm intrinsics are resolved correctly. This only checks for some
; intrinsics which is not terribly useful in the grand scheme of things.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^,]+]]
; CHECK-SAME: double %[[Y:[^,]+]]
; CHECK-NEXT: call float @__ocml_sqrt_f32
; CHECK-NEXT: call double @__ocml_acos_f64
; CHECK-NEXT: ret void

define void @f(float %x, double %y) {
  %call1 = call float @llvm.sqrt.f32(float %x)
  %call2 = call double @llvm.acos.f64(double %y)
  ret void
}
