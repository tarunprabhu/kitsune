; If 'unresolved-always' is provided as a parameter to the kit-serialize pass,
; all unresolved loops will be serialized, even on CPU-centric tapir targets
; where such loops would otherwise not be serialized.
;
; RUN: opt -passes='kit-serialize<unresolved-always>' -serialize-verbose=0 \
; RUN:     -S %s \
; RUN:     | FileCheck %s

declare void @sideeffect()
declare i64 @ext()

; ------------------------------------------------------------------------------
; CHECK-LABEL: @f2
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[SR1:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER1:.+]]:
; CHECK-NEXT: %[[I1:.+]] = phi i64
; CHECK-NEXT: detach within %[[SR1]], label %[[BODY1:.+]], label %[[LATCH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY1]]:
; CHECK-NEXT: br label %[[HEADER2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER2]]:
; CHECK-NEXT: %[[I2:.+]] = phi i64
; CHECK-NEXT: br label %[[BODY2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY2]]:
; CHECK-NEXT: call void @sideeffect()
; CHECK-NEXT: br label %[[LATCH2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH2]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC2:.+]], label %[[HEADER2]]
; CHECK-SAME: !llvm.loop ![[LOOP2_2:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC2]]:
; CHECK-NEXT: br label %[[REATTACH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH1]]:
; CHECK-NEXT: reattach within %[[SR1]], label %[[LATCH1]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH1]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC1:.+]], label %[[HEADER1]]
; CHECK-SAME: !llvm.loop ![[LOOP2_1:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC1]]:
; CHECK-NEXT: sync within %[[SR1]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
define void @f2(i64 %n) {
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
  call void @sideeffect()
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %i1
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !7

sync2:
  sync within %sr2, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !6

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

; ------------------------------------------------------------------------------
; CHECK-LABEL: @f3
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[SR1:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK: [[HEADER:.+]]:
; CHECK-NEXT: %[[I1:.+]] = phi i64
; CHECK-NEXT: detach within %[[SR1]], label %[[BODY1:.+]], label %[[LATCH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY1]]:
; CHECK-NEXT: br label %[[HEADER2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER2]]:
; CHECK-NEXT: %[[I2:.+]] = phi i64
; CHECK-NEXT: br label %[[BODY2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY2]]:
; CHECK-NEXT: call
; CHECK-NEXT: br label %[[HEADER3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER3]]:
; CHECK-NEXT: %[[I3:.+]] = phi i64
; CHECK-NEXT: br label %[[BODY3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY3]]:
; CHECK-NEXT: call void @sideeffect()
; CHECK-NEXT: br label %[[LATCH3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH3]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC3:.+]], label %[[HEADER3]]
; CHECK-SAME: !llvm.loop ![[LOOP3_3:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC3]]:
; CHECK-NEXT: br label %[[REATTACH2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH2]]:
; CHECK-NEXT: br label %[[LATCH2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH2]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC2:.+]], label %[[HEADER2]]
; CHECK-SAME: !llvm.loop ![[LOOP3_2:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC2]]:
; CHECK-NEXT: br label %[[REATTACH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH1]]:
; CHECK-NEXT: reattach within %[[SR1]], label %[[LATCH1]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH1]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC1:.+]], label %[[HEADER1]]
; CHECK-SAME: !llvm.loop ![[LOOP3_1:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC1]]:
; CHECK-NEXT: sync within %[[SR1]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

; Both the loops at levels 2 and 3 are unresolved and must be serialized.
define void @f3(i64 %n) {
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
  %end3 = call i64 @ext()
  br label %header3

header3:
  %i3 = phi i64 [ 0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  call void @sideeffect()
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %end3
  br i1 %cmp3, label %sync3, label %header3, !llvm.loop !10

sync3:
  sync within %sr3, label %reattach2

reattach2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %i1
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !9

sync2:
  sync within %sr2, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !8

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

; ------------------------------------------------------------------------------
; CHECK-LABEL: @f3_3
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[SR1:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK: [[HEADER:.+]]:
; CHECK-NEXT: %[[I1:.+]] = phi i64
; CHECK-NEXT: detach within %[[SR1]], label %[[BODY1:.+]], label %[[LATCH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY1]]:
; CHECK-NEXT: %[[SR2:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER2]]:
; CHECK-NEXT: %[[I2:.+]] = phi i64
; CHECK-NEXT: detach within %[[SR2]], label %[[BODY2:.+]], label %[[LATCH2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY2]]:
; CHECK-NEXT: br label %[[HEADER3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER3]]:
; CHECK-NEXT: %[[I3:.+]] = phi i64
; CHECK-NEXT: br label %[[BODY3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY3]]:
; CHECK-NEXT: call void @sideeffect()
; CHECK-NEXT: br label %[[LATCH3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH3]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC3:.+]], label %[[HEADER3]]
; CHECK-SAME: !llvm.loop ![[LOOP3_3_3:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC3]]:
; CHECK-NEXT: br label %[[REATTACH2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH2]]:
; CHECK-NEXT: reattach within %[[SR2]], label %[[LATCH2]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH2]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC2:.+]], label %[[HEADER2]]
; CHECK-SAME: !llvm.loop ![[LOOP3_3_2:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC2]]:
; CHECK-NEXT: sync within %[[SR2]], label %[[REATTACH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH1]]:
; CHECK-NEXT: reattach within %[[SR1]], label %[[LATCH1]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH1]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC1:.+]], label %[[HEADER1]]
; CHECK-SAME: !llvm.loop ![[LOOP3_3_1:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC1]]:
; CHECK-NEXT: sync within %[[SR1]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

; The innermost loop at level 3 is unresolved, so the two outer loops in the
; nest of depth 3 must not be serialized.
define void @f3_3(i64 %n) {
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
  %i3 = phi i64 [ 0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  call void @sideeffect()
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %i2
  br i1 %cmp3, label %sync3, label %header3, !llvm.loop !13

sync3:
  sync within %sr3, label %reattach2

reattach2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !12

sync2:
  sync within %sr2, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !11

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

; ------------------------------------------------------------------------------
; CHECK-LABEL: @f3_2
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[SR1:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK: [[HEADER:.+]]:
; CHECK-NEXT: %[[I1:.+]] = phi i64
; CHECK-NEXT: detach within %[[SR1]], label %[[BODY1:.+]], label %[[LATCH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY1]]:
; CHECK-NEXT: br label %[[HEADER2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER2]]:
; CHECK-NEXT: %[[I2:.+]] = phi i64
; CHECK-NEXT: br label %[[BODY2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY2]]:
; CHECK-NEXT: br label %[[HEADER3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER3]]:
; CHECK-NEXT: %[[I3:.+]] = phi i64
; CHECK-NEXT: br label %[[BODY3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY3]]:
; CHECK-NEXT: call void @sideeffect()
; CHECK-NEXT: br label %[[LATCH3:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH3]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC3:.+]], label %[[HEADER3]]
; CHECK-SAME: !llvm.loop ![[LOOP3_2_3:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC3]]:
; CHECK-NEXT: br label %[[REATTACH2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH2]]:
; CHECK-NEXT: br label %[[LATCH2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH2]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC2:.+]], label %[[HEADER2]]
; CHECK-SAME: !llvm.loop ![[LOOP3_2_2:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC2]]:
; CHECK-NEXT: br label %[[REATTACH1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REATTACH1]]:
; CHECK-NEXT: reattach within %[[SR1]], label %[[LATCH1]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH1]]:
; CHECK-NEXT: add
; CHECK-NEXT: icmp
; CHECK-NEXT: br i1 %{{.+}}, label %[[SYNC1:.+]], label %[[HEADER1]]
; CHECK-SAME: !llvm.loop ![[LOOP3_2_1:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC1]]:
; CHECK-NEXT: sync within %[[SR1]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

; The loop at level 2 is unresolved, so both it and the loop at level 2 must be
; serialized because we cannot have a serial loop sandwiched between two tapir
; loops
define void @f3_2(i64 %n) {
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
  %i3 = phi i64 [ 0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  call void @sideeffect()
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %n
  br i1 %cmp3, label %sync3, label %header3, !llvm.loop !16

sync3:
  sync within %sr3, label %reattach2

reattach2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %i1
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !15

sync2:
  sync within %sr2, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !14

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

; CHECK-DAG: ![[DEPTH1:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 1}
; CHECK-DAG: ![[DEPTH2:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 2}
; CHECK-DAG: ![[LEVEL1:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 1}
; CHECK-DAG: ![[LEVEL2:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 2}
; CHECK-DAG: ![[SERIALIZED:[0-9]+]] = !{!"tapir.loop.serialized"}
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 1}

; CHECK-DAG: ![[LOOP2_1]] = distinct !{![[LOOP2_1]], ![[TARGET]], ![[DEPTH1]], ![[LEVEL1]]}
; CHECK-DAG: ![[LOOP2_2]] = distinct !{![[LOOP2_2]], ![[SERIALIZED]]}
; CHECK-DAG: ![[LOOP3_1]] = distinct !{![[LOOP3_1]], ![[TARGET]], ![[DEPTH1]], ![[LEVEL1]]}
; CHECK-DAG: ![[LOOP3_2]] = distinct !{![[LOOP3_2]], ![[SERIALIZED]]}
; CHECK-DAG: ![[LOOP3_3]] = distinct !{![[LOOP3_3]], ![[SERIALIZED]]}
; CHECK-DAG: ![[LOOP3_3_1]] = distinct !{![[LOOP3_3_1]], ![[TARGET]], ![[DEPTH2]], ![[LEVEL1]]}
; CHECK-DAG: ![[LOOP3_3_2]] = distinct !{![[LOOP3_3_2]], ![[TARGET]], ![[LEVEL2]]}
; CHECK-DAG: ![[LOOP3_3_3]] = distinct !{![[LOOP3_3_3]], ![[SERIALIZED]]}
; CHECK-DAG: ![[LOOP3_2_1]] = distinct !{![[LOOP3_2_1]], ![[TARGET]], ![[DEPTH1]], ![[LEVEL1]]}
; CHECK-DAG: ![[LOOP3_2_2]] = distinct !{![[LOOP3_2_2]], ![[SERIALIZED]]}
; CHECK-DAG: ![[LOOP3_2_3]] = distinct !{![[LOOP3_2_3]], ![[SERIALIZED]]}

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.perfect.depth", i32 2}
!2 = !{!"tapir.loop.perfect.depth", i32 3}
!3 = !{!"tapir.loop.perfect.level", i32 1}
!4 = !{!"tapir.loop.perfect.level", i32 2}
!5 = !{!"tapir.loop.perfect.level", i32 3}
!6 = distinct !{!6, !0, !1, !3}
!7 = distinct !{!7, !0, !4}
!8 = distinct !{!8, !0, !2, !3}
!9 = distinct !{!9, !0, !4}
!10 = distinct !{!10, !0, !5}
!11 = distinct !{!11, !0, !2, !3}
!12 = distinct !{!12, !0, !4}
!13 = distinct !{!13, !0, !5}
!14 = distinct !{!14, !0, !2, !3}
!15 = distinct !{!15, !0, !4}
!16 = distinct !{!16, !0, !5}
