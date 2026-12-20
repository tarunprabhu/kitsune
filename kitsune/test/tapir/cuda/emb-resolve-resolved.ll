; Check that functions with the __nv and __nv_fast prefixes are left as is.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^)]+]]
; CHECK-NEXT: call float @__nv_sinf(float %[[X]])
; CHECK-NEXT: call float @__nv_fast_sinf(float %[[X]])
; CHECK-NEXT: ret void

declare float @__nv_sinf(float)
declare float @__nv_fast_sinf(float)

define void @f(float %x) {
  %call1 = call float @__nv_sinf(float %x)
  %call2 = call float @__nv_fast_sinf(float %x)
  ret void
}
