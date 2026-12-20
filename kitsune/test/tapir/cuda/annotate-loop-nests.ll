; Check that the tapir loop annotator pass annotates loops correctly. Every
; function here contains a single, imperfect loop nest.
;
; RUN: opt -passes="kit-annotate-prelower" -S %s | FileCheck %s

; CHECK-LABEL: @pep
; CHECK: !llvm.loop ![[PEP_J:[0-9]+]]
; CHECK: !llvm.loop ![[PEP_I:[0-9]+]]
;
; forall (i ...) {
;   expr
;   forall (j ...)
;     ;
; }
define void @pep(i64 %m, i64 %n) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  %0 = add i64 %m, %n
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

; CHECK-LABEL: @pepp
; CHECK: llvm.loop ![[PEPP_K:[0-9]+]]
; CHECK: llvm.loop ![[PEPP_J:[0-9]+]]
; CHECK: llvm.loop ![[PEPP_I:[0-9]+]]
;
; forall (i ...) {
;   expr;
;   forall (j ...) {
;     forall (k ...)
;       ...
;   }
; }
;
define void @pepp(i64 %m, i64 %n, i64 %p) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  %0 = add i64 %m, %n
  br label %header2

header2:
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  %sr3 = call token @llvm.syncregion.start()
  br label %header3

header3:
  %i3 = phi i64 [0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !3

exit3:
  sync within %sr3, label %end3

end3:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !4

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !5

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

; CHECK-LABEL: @ppep
; CHECK: llvm.loop ![[PPEP_K:[0-9]+]]
; CHECK: llvm.loop ![[PPEP_J:[0-9]+]]
; CHECK: llvm.loop ![[PPEP_I:[0-9]+]]
;
; forall (i ...) {
;   forall (j ...) {
;     forall (k ...) {
;       ...
;     }
;     expr
;   }
; }
;
define void @ppep(i64 %m, i64 %n, i64 %p) {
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
  %sr3 = call token @llvm.syncregion.start()
  br label %header3

header3:
  %i3 = phi i64 [0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !6

exit3:
  sync within %sr3, label %end3

end3:
  %0 = add i64 %m, %n
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !7

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !8

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

;-------------------------------------------------------------------------------
;
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 2}
; CHECK-DAG: ![[LOWER:[0-9]+]] = !{!"tapir.loop.lowering.enabled"}
;
; ------------------------------------------------------------------------------
;
; forall (i ...) {
;   expr
;   forall (j ...)
;     ;
; }
;
; CHECK-DAG: ![[PEP_J]] = distinct !{![[PEP_J]], ![[TARGET]]}
; CHECK-DAG: ![[PEP_I]] = distinct !{![[PEP_I]], ![[TARGET]], ![[LOWER]]}
;
;-------------------------------------------------------------------------------
;
; forall (i ...) {
;   expr;
;   forall (j ...) {
;     forall (k ...)
;       ...
;   }
; }
;
; CHECK-DAG: ![[PEPP_K]] = distinct !{![[PEPP_K]], ![[TARGET]]}
; CHECK-DAG: ![[PEPP_J]] = distinct !{![[PEPP_J]], ![[TARGET]]}
; CHECK-DAG: ![[PEPP_I]] = distinct !{![[PEPP_I]], ![[TARGET]], ![[LOWER]]}
;
;-------------------------------------------------------------------------------
;
; forall (i ...) {
;   forall (j ...) {
;     forall (k ...) {
;       ...
;     }
;     expr
;   }
; }
;
; CHECK-DAG: ![[PPEP_K]] = distinct !{![[PPEP_K]], ![[TARGET]]}
; CHECK-DAG: ![[PPEP_J]] = distinct !{![[PPEP_J]], ![[TARGET]]}
; CHECK-DAG: ![[PPEP_I]] = distinct !{![[PPEP_I]], ![[TARGET]], ![[LOWER]]}
;
;-------------------------------------------------------------------------------

!0 = !{!"tapir.loop.target", i32 2}
!1 = distinct !{!1, !0}
!2 = distinct !{!2, !0}
!3 = distinct !{!3, !0}
!4 = distinct !{!4, !0}
!5 = distinct !{!5, !0}
!6 = distinct !{!6, !0}
!7 = distinct !{!7, !0}
!8 = distinct !{!8, !0}
