; The destination of a warp shuffle reduction must have a single use.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | not opt -passes='emb-finalize-reductions' 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: incorrect number of uses. Expected 1. Got 2

define void @f(ptr %res) !kit.func !0 {
  %l1 = call noalias ptr @llvm.kit.alloca(i32 2, i32 8, i64 0)
  %l2 = call noalias ptr @llvm.kit.alloca(i32 2, i32 8, i64 0)
  %v1 = load i64, ptr %l1
  %v2 = load i64, ptr %l2
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1024, i32 5, ptr %res, i64 %v1, i32 14, i32 8, i64 0)
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1024, i32 5, ptr %res, i64 %v2, i32 14, i32 8, i64 0)
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.kernel", i32 1}
