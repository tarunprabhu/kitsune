; Check that functions with the __ocml are left as is.
;
; TODO: When fast math functions are supported in hip, this should be fixed to
; test that that prefix, if present, is also handled correctly.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^)]+]]
; CHECK-NEXT: call float @__ocml_sqrt_f32(float %[[X]])
; CHECK-NEXT: ret void

declare float @__ocml_sqrt_f32(float) #2

define void @f(float %x) {
  %call = call float @__ocml_sqrt_f32(float %x)
  ret void
}
