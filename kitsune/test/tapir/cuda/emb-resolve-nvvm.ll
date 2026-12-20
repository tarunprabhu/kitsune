; Check that nvvm intrinsics are resolved correctly. This only checks for the
; one intrinsic which is not terribly useful in the grand scheme of things. But
; it will at least exercise a branch in the resolver.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: float %[[X:[^)]+]]
; CHECK-NEXT: call float @llvm.nvvm.sqrt.rn.f(float %[[X]])
; CHECK-NEXT: ret void

define void @f(float %x) {
  %sqrt = tail call float @llvm.nvvm.sqrt.rn.f(float %x)
  ret void
}
