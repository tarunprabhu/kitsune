; If the tapir loop does not have a computable trip count, we cannot generate a
; canonical induction variable.
;
; RUN: not opt -passes='kit-indvars' -S %s 2>&1 | FileCheck %s
;
; CHECK: tapir loop trip count is not finite

define void @f(i64 %b) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ %b, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %e = call i64 @end()
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %e
  br i1 %cmp, label %sync, label %header, !llvm.loop !3

sync:
  sync within %sr, label %exit

exit:
  ret void
}

declare i64 @end()

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.perfect.depth", i32 1}
!2 = !{!"tapir.loop.perfect.level", i32 1}
!3 = distinct !{!3, !0, !1, !2}
