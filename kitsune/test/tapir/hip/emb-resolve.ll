; Check that device functions are resolved correctly. This is a very basic test.
; We really should do something a bit more comprehensive
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^,]+]]
; CHECK-SAME: double %[[Y:[^)]+]]
; CHECK: call float @__ocml_acos_f32(float %[[X]])
; CHECK: tail call double @__ocml_sqrt_f64(double %[[Y]])
; CHECK: ret void

declare float @acosf(float)
declare double @sqrt(double)

define void @f(float %x, double %y) {
  %call1 = call float @acosf(float %x)
  %call2 = tail call double @sqrt(double %y)
  ret void
}
