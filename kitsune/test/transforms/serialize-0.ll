; The kit-serialize pass should have no effect on non-tapir loops.
;
; RUN: opt -passes='kit-serialize' -S %s | FileCheck %s
; RUN: opt -passes='kit-serialize<>' -serialize-verbose=0 -S %s \
; RUN:     | FileCheck %s
; RUN: opt -passes='kit-serialize<deep>' -serialize-verbose=0 -S %s \
; RUN:     | FileCheck %s
; RUN: opt -passes='kit-serialize<no-deep>' -serialize-verbose=0 -S %s \
; RUN:     | FileCheck %s

; CHECK-LABEL %f1
; CHECK: [[ENTRY:.+]]
; CHECK: br label %[[HEADER:.+]]
; CHECK: [[HEADER]]:
; CHECK: phi i64
; CHECK: add
; CHECK: icmp
; CHECK: br {{.+}}, label %[[EXIT:.+]], label %[[HEADER]]
; CHECK-SAME: !llvm.loop ![[LOOP0:[0-9]+]]
; CHECK: [[EXIT]]:
; CHECK: ret void
define void @f1(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

; CHECK-LABEL: @f4
; CHECK: [[ENTRY:.+]]:
; CHECK: [[HEADER1:.+]]:
; CHECK: %[[I1:.+]] = phi i64
; CHECK: [[HEADER2:.+]]:
; CHECK: %[[I2:.+]] = phi i64
; CHECK: [[HEADER3:.+]]:
; CHECK: %[[I3:.+]] = phi i64
; CHECK: [[HEADER4:.+]]:
; CHECK: %[[I4:.+]] = phi i64
; CHECK: add
; CHECK: icmp
; CHECK: br i1 {{.+}}, label %[[LATCH3:.+]], label %[[HEADER4]]
; CHECK-SAME: !llvm.loop ![[LOOP1:[0-9]+]]
; CHECK: [[LATCH3]]:
; CHECK: add
; CHECK: icmp
; CHECK: br i1 {{.+}}, label %[[LATCH2:.+]], label %[[HEADER3]]
; CHECK-SAME: !llvm.loop ![[LOOP2:[0-9]+]]
; CHECK: [[LATCH2]]:
; CHECK: add
; CHECK: icmp
; CHECK: br i1 {{.+}}, label %[[LATCH1:.+]], label %[[HEADER2]]
; CHECK-SAME: !llvm.loop ![[LOOP3:[0-9]+]]
; CHECK: [[LATCH1]]:
; CHECK: add
; CHECK: icmp
; CHECK: br i1 {{.+}}, label %[[EXIT:.+]], label %[[HEADER1]]
; CHECK-SAME: !llvm.loop ![[LOOP4:[0-9]+]]
; CHECK: [[EXIT]]:
; CHECK: ret void
define void @f4(i64 %n) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %latch2 ]
  br label %header3

header3:
  %i3 = phi i64 [ 0, %header2 ], [ %inc3, %latch3 ]
  br label %header4

header4:
  %i4 = phi i64 [ 0, %header3 ], [ %inc4, %header4 ]
  %inc4 = add i64 %i4, 1
  %cmp4 = icmp eq i64 %inc4, %n
  br i1 %cmp4, label %latch3, label %header4, !llvm.loop !1

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %n
  br i1 %cmp3, label %latch2, label %header3, !llvm.loop !2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %header2, !llvm.loop !3

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit, label %header1, !llvm.loop !4

exit:
  ret void
}

; CHECK-LABEL: @funresolved
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: br label %[[HEADER1]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER1]]
; CHECK-NEXT: %[[I1:.+]] = phi i64
; CHECK-SAME: [ 0, %[[ENTRY]] ]
; CHECK-SAME: [ %[[INC1:.+]], %[[LATCH1:.+]] ]
; CHECK-NEXT: br label %[[HEADER2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER2]]:
; CHECK-NEXT: %[[I2:.+]] = phi i64
; CHECK-SAME: [ 0, %[[HEADER1]] ]
; CHECK-SAME: [ %[[INC2:.+]], %[[HEADER2]] ]
; CHECK-NEXT: %[[INC2]] = add i64 %[[I2]], 1
; CHECK-NEXT: %[[CMP2:.+]] = icmp eq i64 %[[INC2]], %[[I1]]
; CHECK-NEXT: br i1 %[[CMP2]], label %[[LATCH1]], label %[[HEADER2]]
; CHECK-SAME: !llvm.loop ![[LOOP5:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH1]]:
; CHECK-NEXT: %[[INC1]] = add i64 %[[I1]], 1
; CHECK-NEXT: %[[CMP1:.+]] = icmp eq i64 %[[INC1]], %[[N]]
; CHECK-NEXT: br i1 %[[CMP1]], label %[[EXIT:.+]], label %[[HEADER1]]
; CHECK-SAME: !llvm.loop ![[LOOP6:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
define void @funresolved(i64 %n) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %header2 ]
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %i1
  br i1 %cmp2, label %latch1, label %header2, !llvm.loop !5

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit, label %header1, !llvm.loop !6

exit:
  ret void
}

; CHECK-DAG: ![[LOOP0]] = distinct !{![[LOOP0]]}
; CHECK-DAG: ![[LOOP1]] = distinct !{![[LOOP1]]}
; CHECK-DAG: ![[LOOP2]] = distinct !{![[LOOP2]]}
; CHECK-DAG: ![[LOOP3]] = distinct !{![[LOOP3]]}
; CHECK-DAG: ![[LOOP4]] = distinct !{![[LOOP4]]}
; CHECK-DAG: ![[LOOP5]] = distinct !{![[LOOP5]]}
; CHECK-DAG: ![[LOOP6]] = distinct !{![[LOOP6]]}

!0 = distinct !{!0}
!1 = distinct !{!1}
!2 = distinct !{!2}
!3 = distinct !{!3}
!4 = distinct !{!4}
!5 = distinct !{!5}
!6 = distinct !{!6}
