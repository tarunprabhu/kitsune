; Check that the same function encountered more than once is handled correctly
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^,]+]]
; CHECK-SAME: float %[[Y:[^)]+]]
; CHECK-NEXT: call float @__nv_sinf(float %[[X]])
; CHECK-NEXT: call float @__nv_sinf(float %[[Y]])
; CHECK-NEXT: ret void
;
; CHECK: declare float @__nv_sinf(float)
; CHECK-NOT: declare float @__nv_sinf(float)

declare float @sinf(float)

define void @f(float %x, float %y) {
  %call1 = call float @sinf(float %x)
  %call2 = call float @sinf(float %y)
  ret void
}
