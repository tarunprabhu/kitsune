; Check that linking libdevice bitcode works as expected. This checks that the
; LLVM linker object is driven correctly by the emb-link-libdevice-bitcode pass.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls,emb-link-libdevice-bitcode' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; We should only link in what is actually needed
; CHECK-NOT: define {{.+}} @__ocml_acos_f64
; CHECK-NOT: define {{.+}} @__ocml_sqrt_f32
;
; CHECK-LABEL: @f
; CHECK: call float @__ocml_acos_f32
; CHECK: call double @__ocml_sqrt_f64
;
; CHECK-DAG: define {{.+}} @__ocml_acos_f32
; CHECK-DAG: define {{.+}} @__ocml_sqrt_f64

declare float @acosf(float)
declare double @sqrt(double)

define void @f(float %x, double %y) {
  %acos = call float @acosf(float %x)
  %sq = call double @sqrt(double %y)
  ret void
}
