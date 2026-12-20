; Check that loop nests that do not contain any tapir loops are not annotated
; with any tapir.loop.nest annotations. The loops here are all perfect.
;
; RUN: opt -passes="kit-annotate-prelower" -S %s \
; RUN:     | FileCheck %s

; CHECK-LABEL: @l1
; CHECK: llvm.loop ![[LOOP1_I:[0-9]+]]
;
; for (i ...)
define void @l1(i64 %n) {
entry:
  %cmp.not = icmp eq i64 %n, 0
  br label %for.i

for.i:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %for.i ]
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %for.i, !llvm.loop !0

exit1:
  ret void
}

; CHECK-LABEL: @l2
; CHECK: llvm.loop ![[LOOP2_J:[0-9]+]]
; CHECK: llvm.loop ![[LOOP2_I:[0-9]+]]
;
; for (i ...)
;   for (j ...)
define void @l2(i64 %n) {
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
  br i1 %cmp2, label %latch1, label %for.j, !llvm.loop !1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !2

exit1:
  ret void
}

; CHECK-LABEL: @l3
; CHECK: llvm.loop ![[LOOP3_K:[0-9]+]]
; CHECK: llvm.loop ![[LOOP3_J:[0-9]+]]
; CHECK: llvm.loop ![[LOOP3_I:[0-9]+]]
;
; for (i ...)
;   for (j ...)
;     for (k ...)
define void @l3(i64 %n) {
entry:
  %cmp.not = icmp eq i64 %n, 0
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %latch2 ]
  br label %for.k

for.k:
  %i3 = phi i64 [ 0, %header2 ], [ %inc3, %for.k ]
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %n
  br i1 %cmp3, label %latch2, label %for.k, !llvm.loop !3

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %header2, !llvm.loop !4

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !5

exit1:
  ret void
}

; CHECK: ![[LOOP1_I]] = distinct !{![[LOOP1_I]]}
; CHECK: ![[LOOP2_J]] = distinct !{![[LOOP2_J]]}
; CHECK: ![[LOOP2_I]] = distinct !{![[LOOP2_I]]}
; CHECK: ![[LOOP3_K]] = distinct !{![[LOOP3_K]]}
; CHECK: ![[LOOP3_J]] = distinct !{![[LOOP3_J]]}
; CHECK: ![[LOOP3_I]] = distinct !{![[LOOP3_I]]}

!0 = distinct !{!0}
!1 = distinct !{!1}
!2 = distinct !{!2}
!3 = distinct !{!3}
!4 = distinct !{!4}
!5 = distinct !{!5}
