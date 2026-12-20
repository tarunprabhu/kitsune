; Check that the kit-annotate-early pass adds the correct llvm loop metadata
; to tapir loops, but not to non-tapir loops.
;
; RUN: opt -passes="kit-annotate-early" -S %s | FileCheck %s

; CHECK-LABEL: @s
; CHECK: llvm.loop ![[S_J:[0-9]+]]
; CHECK: llvm.loop ![[S_I:[0-9]+]]
;
; for (i ...)
;   for (j ...)
;
define void @s(i64 %n) {
entry:
  %cmp.not = icmp eq i64 %n, 0
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %for.j

for.j:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %for.j ]
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %for.j, !llvm.loop !2

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !1

exit1:
  ret void
}

; CHECK-LABEL: @pp
; CHECK: llvm.loop ![[PP_J:[0-9]+]]
; CHECK: llvm.loop ![[PP_I:[0-9]+]]
;
; forall (i ...)
;   forall (j ...)
;
define void @pp(i64 %m, i64 %n) {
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
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !4

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !3

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

; CHECK-LABEL: @ps
; CHECK: llvm.loop ![[PS_J:[0-9]+]]
; CHECK: llvm.loop ![[PS_I:[0-9]+]]
;
; forall (i ...)
;   for (j ...)
define void @ps(i64 %n) {
entry:
  %syncreg = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %syncreg, label %body1, label %latch1

body1:
  br label %for.j

for.j:
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %for.j ]
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %for.j, !llvm.loop !6

exit2:
  reattach within %syncreg, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !5

sync1:
  sync within %syncreg, label %exit1

exit1:
  ret void
}

; CHECK-LABEL: @sp
; CHECK: llvm.loop ![[SP_J:[0-9]+]]
; CHECK: llvm.loop ![[SP_I:[0-9]+]]
;
; for (i ...)
;   forall (j ...)
define void @sp(i64 %n) {
entry:
  %syncreg = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %latch2 ]
  detach within %syncreg, label %body2, label %latch2

body2:
  reattach within %syncreg, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !8

sync2:
  sync within %syncreg, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !7

exit1:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1}
!2 = distinct !{!2}
!3 = distinct !{!3, !0}
!4 = distinct !{!4, !0}
!5 = distinct !{!5, !0}
!6 = distinct !{!6}
!7 = distinct !{!7}
!8 = distinct !{!8, !0}

;-------------------------------------------------------------------------------
;
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 1}
; CHECK-DAG: ![[NOUNROLL:[0-9]+]] = !{!"llvm.loop.unroll.disable"}
; CHECK-DAG: ![[NOVECTORIZE:[0-9]+]] = !{!"llvm.loop.vectorize.enable", i1 false}
;
;-------------------------------------------------------------------------------
;
; for (i ...)
;   for (j ...)
;
; CHECK-DAG: ![[S_I]] = distinct !{![[S_I]]}
; CHECK-DAG: ![[S_J]] = distinct !{![[S_J]]}
;
;-------------------------------------------------------------------------------
;
; forall (i ...)
;   forall (j ...)
;
; CHECK-DAG: ![[PP_I]] = distinct !{![[PP_I]], ![[TARGET]], {{.+}}, ![[NOUNROLL]], ![[NOVECTORIZE]]}
; CHECK-DAG: ![[PP_J]] = distinct !{![[PP_J]], ![[TARGET]], {{.+}}, ![[NOUNROLL]], ![[NOVECTORIZE]]}
;
;-------------------------------------------------------------------------------
;
; forall (i ...)
;   for (j ...)
;
; CHECK-DAG: ![[PS_I]] = distinct !{![[PS_I]], ![[TARGET]], {{.+}}, ![[NOUNROLL]], ![[NOVECTORIZE]]}
; CHECK-DAG: ![[PS_J]] = distinct !{![[PS_J]]}
;
;-------------------------------------------------------------------------------
;
; for (i ...)
;   forall (j ...)
;
; CHECK-DAG: ![[SP_I]] = distinct !{![[SP_I]]}
; CHECK-DAG: ![[SP_J]] = distinct !{![[SP_J]], ![[TARGET]], {{.+}}, ![[NOUNROLL]], ![[NOVECTORIZE]]}

