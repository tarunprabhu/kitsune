; Check that linking libdevice bitcode works as expected. This checks that the
; LLVM linker object is driven correctly by the emb-link-libdevice-bitcode pass.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls,emb-link-libdevice-bitcode' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; We should only link in what is actually needed
; CHECK-NOT: define {{.+}} @__nv_fast_sinf
; CHECK-NOT: define {{.+}} @__nv_cosf
;
; CHECK-LABEL: @f
; CHECK: call float @__nv_sinf
; CHECK: call fast float @__nv_fast_cosf
;
; CHECK-DAG: define {{.+}} @__nv_sinf
; CHECK-DAG: define {{.+}} @__nv_fast_cosf

declare float @sinf(float)
declare float @cosf(float)

define void @f(float %x) {
  %sin = call float @sinf(float %x)
  %cos = call fast float @cosf(float %x)
  ret void
}
