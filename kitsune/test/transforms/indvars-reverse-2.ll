; The kit-indvars pass should add a canonical induction variable to the tapir
; loop. It does not do anything to the existing primary induction variable. That
; effectively becomes a secondary IV.
;
; The loop in the function counts down in the range [3n, n). The canonical
; induction variable must, therefore, count up from [0, 2n).
;
; RUN: opt -passes='kit-indvars' -S %s | FileCheck %s

; CHECK-LABEL: @f
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[SR1:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: %[[N3:.+]] = mul i32 %[[N]], 3
; CHECK-NEXT: %[[N4:.+]] = mul i32 %[[N]], 4
; CHECK-NEXT: %[[N2:.+]] = shl i32 %[[N]], 1
; CHECK-NEXT: br label %[[HEADER1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER1]]:
; CHECK-NEXT: %[[C1:.+]] = phi i32
; CHECK-SAME: [ 0, %[[ENTRY]] ]
; CHECK-SAME: [ %[[NEXTC1:.+]], %[[LATCH1:.+]] ]
; CHECK-NEXT: %[[I1:.+]] = phi i32
; CHECK-SAME: [ %[[N3]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[NEXTI1:.+]], %[[LATCH1]] ]
; CHECK-NEXT: %[[END2:.+]] = add i32 %[[N]], %[[C1]]
; CHECK-NEXT: detach within %[[SR1]], label %[[BODY1:.+]], label %[[LATCH1]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY1]]:
; CHECK-NEXT: %[[SR2:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER2]]:
; CHECK-NEXT: %[[C2:.+]] = phi i32
; CHECK-SAME: [ 0, %[[BODY1]] ]
; CHECK-SAME: [ %[[NEXTC2:.+]], %[[LATCH2:.+]] ]
; CHECK-NEXT: %[[I2:.+]] = phi i32
; CHECK-SAME: [ %[[I1]], %[[BODY1]] ]
; CHECK-SAME: [ %[[NEXTI2:.+]], %[[LATCH2]] ]
; CHECK-NEXT: detach within %[[SR2]], label %[[BODY2:.+]], label %[[LATCH2]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY2]]:
; CHECK-NEXT: call void @ext(i32 %[[I1]], i32 %[[I2]])
; CHECK-NEXT: reattach within %[[SR2]], label %[[LATCH2]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH2]]:
; CHECK-NEXT: %[[NEXTI2]] = add i32 %[[I2]], 1
; CHECK-NEXT: %[[CMPI1:.+]] = icmp eq i32 %[[NEXTI2]], %[[N4]]
; CHECK-NEXT: %[[NEXTC2]] = add i32 %[[C2]], 1
; CHECK-NEXT: %[[CMPC2:.+]] = icmp eq i32 %[[NEXTC2]], %[[END2]]
; CHECK-NEXT: br i1 %[[CMPC2]], label %[[SYNC2:.+]], label %[[HEADER2]]
; CHECK-SAME: !llvm.loop ![[LOOP2:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC2]]:
; CHECK-NEXT: sync within %[[SR2]], label %[[REATTACH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH1]]:
; CHECK-NEXT: reattach within %[[SR1]], label %[[LATCH1]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH1]]:
; CHECK-NEXT: %[[NEXTI1]] = sub i32 %[[I1]], 1
; CHECK-NEXT: %[[CMPI1:.+]] = icmp eq i32 %[[NEXTI1]], %[[N]]
; CHECK-NEXT: %[[NEXTC1]] = add i32 %[[C1]], 1
; CHECK-NEXT: %[[CMPC1:.+]] = icmp eq i32 %[[NEXTC1]], %[[N2]]
; CHECK-NEXT: br i1 %[[CMPC1]], label %[[SYNC1:.+]], label %[[HEADER1]]
; CHECK-SAME: !llvm.loop ![[LOOP1:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC1]]:
; CHECK-NEXT: sync within %[[SR1]]

; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 1}
; CHECK-DAG: ![[DEPTH:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 2}
; CHECK-DAG: ![[LEVEL1:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 1}
; CHECK-DAG: ![[LEVEL2:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 2}

; CHECK-DAG: ![[LOOP1]] = distinct !{![[LOOP1]], ![[TARGET]], ![[DEPTH]], ![[LEVEL1]]}
; CHECK-DAG: ![[LOOP2]] = distinct !{![[LOOP2]], ![[TARGET]], ![[LEVEL2]]}

define void @f(i32 %n) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  %n3 = mul i32 %n, 3
  %n4 = mul i32 %n, 4
  br label %header1

header1:
  %i1 = phi i32 [ %n3, %entry ], [ %next.i1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i32 [ %i1, %body1 ], [ %next.i2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  call void @ext(i32 %i1, i32 %i2)
  reattach within %sr2, label %latch2

latch2:
  %next.i2 = add i32 %i2, 1
  %cmp.i2 = icmp eq i32 %next.i2, %n4
  br i1 %cmp.i2, label %sync2, label %header2, !llvm.loop !5

sync2:
  sync within %sr2, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %next.i1 = sub i32 %i1, 1
  %cmp.i1 = icmp eq i32 %next.i1, %n
  br i1 %cmp.i1, label %sync1, label %header1, !llvm.loop !4

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

declare void @ext(i32, i32)

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.perfect.depth", i32 2}
!2 = !{!"tapir.loop.perfect.level", i32 1}
!3 = !{!"tapir.loop.perfect.level", i32 2}
!4 = distinct !{!4, !0, !1, !2}
!5 = distinct !{!5, !0, !3}
