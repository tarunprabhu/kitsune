; Check that linking libdevice bitcode multiple times does not result in
; duplicate definitions or creation of a symbol with an additional LLVM suffix.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls,emb-link-libdevice-bitcode,emb-link-libdevice-bitcode' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-COUNT-1: @__cudart_sin_cos_coeffs{{.*}} =
; CHECK-COUNT-1: define {{.+}} @__nv_sinpi

declare double @__nv_sinpi(double)

define double @f(double %x) {
  %res = call double @__nv_sinpi(double %x)
  ret double %res
}
