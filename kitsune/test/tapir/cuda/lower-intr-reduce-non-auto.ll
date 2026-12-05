; Calls to the kit.reduce intrinsic with the `Naive` strategy and 'Direct'
; strategies should be lowered. The lowering is identical to that used for the
; CPU-centric tapir targets. Those are tested elsewhere, so we don't duplicate
; that here. It is sufficient to check that calls to the intrinsic are not
; present in the module after the pass has run.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt -passes=emb-lower-intrinsics 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK-NOT: @llvm.kit.reduce

define void @naive(ptr %result, i64 %v) {
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 2, i32 1, ptr %result, i64 %v, i32 1, i32 8, i64 0)
  ret void
}

define void @direct(ptr %result, double %v) {
  call void(i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 2, i32 21, ptr %result, double %v, i32 2, i32 8, double f0x7FEFFFFFFFFFFFFF)
  ret void
}
