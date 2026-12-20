; The kit-annotate-early pass must only be run once. Since the function in this
; test has an attribute indicating that the pass has been run on it, the tapir
; loops in it will not be annotated, even though they should be.
;
; RUN: opt -passes="kit-annotate-early" -S %s | FileCheck %s

; CHECK-LABEL: @pp
; CHECK: llvm.loop ![[PP_J:[0-9]+]]
; CHECK: llvm.loop ![[PP_I:[0-9]+]]
;
; forall (i ...)
;   forall (j ...)
;
define void @pp(i64 %m, i64 %n) !kit.func !3 {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !1

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !2

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

!0 = distinct !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
!2 = distinct !{!2, !0}
!3 = distinct !{!3, !4}
!4 = !{!"kit.func.annotate.early.pass"}

; CHECK-DAG: ![[TARGET:[0-9]+]] = distinct !{!"tapir.loop.target", i32 1}
; CHECK-DAG: ![[PP_J]] = distinct !{![[PP_J]], ![[TARGET]]}
; CHECK-DAG: ![[PP_I]] = distinct !{![[PP_I]], ![[TARGET]]}
