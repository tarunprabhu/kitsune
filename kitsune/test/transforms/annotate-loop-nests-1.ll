; Check that the tapir loop annotator pass annotates loops correctly. Every
; function here contains a single loop nest. Each loop nest will contain exactly
; one tapir loop. The loop nest may contain other non-tapir loops.
;
; RUN: opt -passes="kit-annotate-early" -S %s | FileCheck %s

; CHECK-LABEL: @p
; CHECK: llvm.loop ![[P:[0-9]+]]
;
; forall (i ...)
define void @p(i64 %n) {
entry:
  %syncreg = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %syncreg, label %body1, label %latch1

body1:
  reattach within %syncreg, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !0

sync1:
  sync within %syncreg, label %exit1

exit1:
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
  br i1 %cmp2, label %exit2, label %for.j, !llvm.loop !2

exit2:
  reattach within %syncreg, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !3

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
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !4

sync2:
  sync within %syncreg, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !5

exit1:
  ret void
}

;-------------------------------------------------------------------------------
;
; CHECK-DAG: ![[D1:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 1}
; CHECK-DAG: ![[L1:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 1}
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 1}
;
;-------------------------------------------------------------------------------
;
; forall (i ...)
;
; CHECK-DAG: ![[P]] = distinct !{![[P]], ![[TARGET]], ![[L1]], ![[D1]], {{.+}}}
;
;-------------------------------------------------------------------------------
;
; forall (i ...)
;   for (j ...)
;
; CHECK-DAG: ![[PS_J]] = distinct !{![[PS_J]]}
; CHECK-DAG: ![[PS_I]] = distinct !{![[PS_I]], ![[TARGET]], ![[L1]], ![[D1]], {{.+}}}
;
;-------------------------------------------------------------------------------
;
; for (i ...)
;   forall (j ...)
;
; CHECK-DAG: ![[SP_J]] = distinct !{![[SP_J]], ![[TARGET]], ![[L1]], ![[D1]], {{.+}}}
; CHECK-DAG: ![[SP_I]] = distinct !{![[SP_I]]}
;
;-------------------------------------------------------------------------------

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 1}
!2 = distinct !{!2}
!3 = distinct !{!3, !1}
!4 = distinct !{!4, !1}
!5 = distinct !{!5}
