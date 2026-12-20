; Check that linking libdevice bitcode multiple times does not result in
; duplicate definitions or creation of a symbol with an additional LLVM suffix.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls,emb-link-libdevice-bitcode,emb-link-libdevice-bitcode' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-COUNT-1: @__ocmltbl_M32_J0{{.*}} =
; CHECK-COUNT-1: define {{.+}} @__ocml_j0_f32

declare float @j0f(float)

define float @f(float %x) {
  %res = call float @j0f(float %x)
  ret float %res
}
