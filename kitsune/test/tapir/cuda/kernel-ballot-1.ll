; Check that a call to kit.gpu.warp.ballot is always inserted by
; kit-loop-spawning.
;
; RUN: opt --tapir=cuda -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s

; CHECK-LABEL: define
; CHECK-SAME: %[[LB_X:[^,]+]]
; CHECK-SAME: %[[TC_X:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NOT: {{^.+:$}}
; CHECK: %[[IVCOND:.+]] = icmp ult i64 %{{.+}}, %[[TC_X]]
; CHECK: %[[VOTE:.+]] = call i64 @llvm.kit.gpu.warp.ballot(i32 2, i64 -1, i1 %[[IVCOND]])
; CHECK-NEXT: br i1 %[[IVCOND]], label %[[HEADER:[^,]+]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK: [[EXIT]]:
; CHECK-NEXT: ret void
define void @p(i64 %n1) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n1
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !5

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 2}
!1 = !{!"tapir.loop.spawn.strategy", i32 3}
!2 = !{!"tapir.loop.lowering.enabled"}
!3 = !{!"tapir.loop.perfect.depth", i32 1}
!4 = !{!"tapir.loop.perfect.level", i32 1}
!5 = distinct !{!5, !0, !1, !2, !3, !4}
