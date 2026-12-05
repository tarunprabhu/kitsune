; Calls to the kit.reduce intrinsic with the `Naive` strategy and 'Direct'
; strategies should be lowered. The lowering is identical to that used for the
; CPU-centric tapir targets. Those are tested elsewhere, so we don't duplicate
; that here. It is sufficient to check that calls to the intrinsic are not
; present in the module after the pass has run.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes=emb-lower-intrinsics 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK-NOT: @llvm.kit.reduce

define void @naive(ptr %result, i32 %v) {
  call void(i32, i32, ptr, i32, i32, i32, i32, ...) @llvm.kit.reduce(i32 4, i32 1, ptr %result, i32 %v, i32 1, i32 4, i32 65535)
  ret void
}

define void @direct(ptr %result, float %v) {
  call void(i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 4, i32 16, ptr %result, float %v, i32 2, i32 4, float f0x00800000)
  ret void
}
