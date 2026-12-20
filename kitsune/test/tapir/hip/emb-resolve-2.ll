; Check that the same function encountered more than once is handled correctly
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: double %[[X:[^,]+]]
; CHECK-SAME: double %[[Y:[^)]+]]
; CHECK-NEXT: %[[SIN1:.+]] = call double @__ocml_acos_f64(double %[[X]])
; CHECK-NEXT: %[[SIN2:.+]] = call double @__ocml_acos_f64(double %[[Y]])
; CHECK-NEXT: ret void
;
; CHECK: declare double @__ocml_acos_f64(double noundef)
; CHECK-NOT: declare double @__ocml_acos_f64(double noundef)

declare double @acos(double)

define void @f(double %x, double %y) {
  %call1 = call double @acos(double %x)
  %call2 = call double @acos(double %y)
  ret void
}
