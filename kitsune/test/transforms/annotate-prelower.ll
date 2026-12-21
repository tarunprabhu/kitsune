; Check that tapir loops intended to be executed on a CPU are annotated
; correctly.
;
; RUN: opt -passes="kit-annotate-prelower" -S %s | FileCheck %s

; CHECK-LABEL: @ps
; CHECK: !llvm.loop ![[PS_J:[0-9]+]]
; CHECK: !llvm.loop ![[PS_I:[0-9]+]]
;
; forall (i ...)
;   for (j ...)
;     ;
define void @ps(i64 %m, i64 %n) {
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
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %header2 ]
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %reattach1, label %header2, !llvm.loop !1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !2

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

; CHECK-LABEL: @sp
; CHECK: !llvm.loop ![[SP_J:[0-9]+]]
; CHECK: !llvm.loop ![[SP_I:[0-9]+]]
;
; for (i ...)
;   forall (j ...)
;     ;
define void @sp(i64 %m, i64 %n) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %body1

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
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !3

sync2:
  sync within %sr2, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit, label %header1, !llvm.loop !4

exit:
  ret void
}

;-------------------------------------------------------------------------------
;
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 512}
; CHECK-DAG: ![[LOWER:[0-9]+]] = !{!"tapir.loop.lowering.enabled"}
;
; ------------------------------------------------------------------------------
;
; forall (i ...)
;   for (j ...)
;     ;
;
; CHECK-DAG: ![[PS_J]] = distinct !{![[PS_J]]}
; CHECK-DAG: ![[PS_I]] = distinct !{![[PS_I]], ![[TARGET]], ![[LOWER]]}
;
;-------------------------------------------------------------------------------
;
; for (i ...)
;   forall (j ...)
;     ...
;
; CHECK-DAG: ![[SP_J]] = distinct !{![[SP_J]], ![[TARGET]], ![[LOWER]]}
; CHECK-DAG: ![[SP_I]] = distinct !{![[SP_I]]}
;
;-------------------------------------------------------------------------------

!0 = !{!"tapir.loop.target", i32 512}
!1 = distinct !{!1}
!2 = distinct !{!2, !0}
!3 = distinct !{!3, !0}
!4 = distinct !{!4}
