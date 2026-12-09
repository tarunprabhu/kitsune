; If a tapir loop does not have a canonical induction variable, we cannot find
; one if the loop has multiple non-deadend exiting blocks.
;
; RUN: not opt -passes='kit-indvars' -S %s 2>&1 | FileCheck %s
;
; CHECK: tapir loop does not contain a unique non-dead-end exiting block

define void @f(i64 %b, i64 %e) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ %b, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch0

body:
  reattach within %sr, label %latch0

latch0:
  %cmpi = icmp eq i64 %i, 41
  br i1 %cmpi, label %sync, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %e
  br i1 %cmp, label %sync, label %header, !llvm.loop !3

sync:
  sync within %sr, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.perfect.depth", i32 1}
!2 = !{!"tapir.loop.perfect.level", i32 1}
!3 = distinct !{!3, !0, !1, !2}
