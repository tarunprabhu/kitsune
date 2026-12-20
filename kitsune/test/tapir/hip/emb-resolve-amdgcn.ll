; Check that amdgcn intrinsics are resolved correctly. This only checks for a
; few intrinsics which is not terribly useful in the grand scheme of things.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: double %[[X:[^)]+]]
; CHECK-NEXT: call double @llvm.amdgcn.rsq.f64(double %[[X]])
; CHECK-NEXT: ret void

define void @f(double %x) {
  %call = call double @llvm.amdgcn.rsq.f64(double %x)
  ret void
}
