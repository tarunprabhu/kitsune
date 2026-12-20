; Check that a call to a library function without a declaration in the libdevice
; file, is left as it is. While this will eventually cause problems when
; generating GPU code, there is nothing wrong with leaving it unresolved here.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls'  \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^)]+]]
; CHECK-NEXT: call float @some_library_func(float %[[X]])
; CHECK-NEXT: ret void

declare float @some_library_func(float)

define void @f(float %x) {
  %val = call float @some_library_func(float %x)
  ret void
}
