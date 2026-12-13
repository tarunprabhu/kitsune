; Check that a call to kit.gpu.warp.ballot is always inserted by loop-spawning.
;
; RUN: opt --tapir=cuda -passes='loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s

; CHECK-LABEL: define
; CHECK-SAME: %[[LB_Z:[^,]+]]
; CHECK-SAME: %[[TC_Z:[^,]+]]
; CHECK-SAME: %[[LB_Y:[^,]+]]
; CHECK-SAME: %[[TC_Y:[^,]+]]
; CHECK-SAME: %[[LB_X:[^,]+]]
; CHECK-SAME: %[[TC_X:[^,]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NOT: {{^.+:$}}
; CHECK: %[[IVCOND_Z:.+]] = icmp ult i64 %{{.+}}, %[[TC_Z]]
; CHECK: %[[IVCOND_Y:.+]] = icmp ult i64 %{{.+}}, %[[TC_Y]]
; CHECK: %[[IVCOND_X:.+]] = icmp ult i64 %{{.+}}, %[[TC_X]]
; CHECK: %[[IVCONDZY:.+]] = and i1 %[[IVCOND_Z]], %[[IVCOND_Y]]
; CHECK: %[[IVCONDZYX:.+]] = and i1 %[[IVCONDZY]], %[[IVCOND_X]]
; CHECK: %[[VOTE:.+]] = call i64 @llvm.kit.gpu.warp.ballot(i32 2, i64 -1, i1 %[[IVCONDZYX]])
; CHECK-NEXT: br i1 %[[IVCONDZYX]], label %[[HEADER:[^,]+]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK: [[EXIT]]:
; CHECK-NEXT: ret void

define void @ppp(i64 %n1, i64 %n2, i64 %n3) {
entry:
  %sr1 = tail call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = tail call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  %sr3 = tail call token @llvm.syncregion.start()
  br label %header3

header3:
  %i3 = phi i64 [ 0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %n3
  br i1 %cmp3, label %sync3, label %header3, !llvm.loop !9

sync3:
  sync within %sr3, label %reattach2

reattach2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n2
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !8

sync2:
  sync within %sr2, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n1
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !7

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 2}
!1 = !{!"tapir.loop.spawn.strategy", i32 3}
!2 = !{!"tapir.loop.lowering.enabled"}
!3 = !{!"tapir.loop.perfect.depth", i32 3}
!4 = !{!"tapir.loop.perfect.level", i32 1}
!5 = !{!"tapir.loop.perfect.level", i32 2}
!6 = !{!"tapir.loop.perfect.level", i32 3}
!7 = distinct !{!7, !0, !1, !2, !3, !4}
!8 = distinct !{!8, !0, !1, !5}
!9 = distinct !{!9, !0, !1, !6}
