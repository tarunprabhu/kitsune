; Check that device functions are resolved correctly. This is a very basic test.
; We really should do something a bit more comprehensive
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^)]+]]
; CHECK-NEXT: call fast float @__nv_fast_sinf(float %[[X]])
; CHECK-NEXT: call fast float @__nv_fast_cosf(float %[[X]])
; CHECK-NEXT: ret void

declare float @sinf(float)
declare float @cosf(float)

define void @f(float %x) {
  %call1 = call fast float @sinf(float %x)
  %call2 = call fast float @cosf(float %x)
  ret void
}
