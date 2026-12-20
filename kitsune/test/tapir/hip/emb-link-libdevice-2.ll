; Check that linking libdevice bitcode works as expected. The functions used
; here are defined in two separate files.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip \
; RUN:           --tapir-hip-runtime-bcs=%S/input/libdevice.ll,%S/input/libdevice-2.ll \
; RUN:           -passes='emb-resolve-libdevice-calls,emb-link-libdevice-bitcode'\
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; We should only link in what is actually needed
; CHECK-NOT: define {{.+}} @__ocml_acos_f64
; CHECK-NOT: define {{.+}} @__ocml_sqrt_f32
; CHECK-NOT: define {{.+}} @__ocml_erfc_f32
;
; CHECK-LABEL: @f
; CHECK-SAME: %[[X:[^,]+]]
; CHECK-SAME: %[[Y:[^)]+]]
; CHECK-NEXT: call float @__ocml_acos_f32(float %[[X]])
; CHECK-NEXT: call double @__ocml_erfc_f64(double %[[Y]])
; CHECK-NEXT: ret void
;
; CHECK-DAG: define {{.+}} @__ocml_acos_f32
; CHECK-DAG: define {{.+}} @__ocml_erfc_f64

declare float @acosf(float)
declare double @erfc(double)

define void @f(float %x, double %y) {
  %call1 = call float @acosf(float %x)
  %call2 = call double @erfc(double %y)
  ret void
}
