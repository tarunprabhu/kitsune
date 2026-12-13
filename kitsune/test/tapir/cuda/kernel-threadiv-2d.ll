; Check that the induction variable in a kernel generated from a loop nest of
; depth 2 is computed correctly. The loop nest should be bypassed if the
; computed value is out of bounds.
;
; RUN: opt --tapir=cuda -passes='loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: define
; CHECK-SAME: i64 {{[^%]*}}%[[LB_Y:[^,]+]],
; CHECK-SAME: i64 {{[^%]*}}%[[TC_Y:[^,]+]],
; CHECK-SAME: i64 {{[^%]*}}%[[LB_X:[^,]+]],
; CHECK-SAME: i64 {{[^%]*}}%[[TC_X:[^,]+]],
; CHECK-SAME: #{{[0-9]+}}
;
; CHECK: %[[TID_Y:.+]] = {{.*}}call i32 @llvm.kit.gpu.thread.id.y(i32 2)
; CHECK: %[[BID_Y:.+]] = {{.*}}call i32 @llvm.kit.gpu.block.id.y(i32 2)
; CHECK: %[[BSZ_Y:.+]] = {{.*}}call i32 @llvm.kit.gpu.block.size.y(i32 2)
; CHECK: %[[OFF_Y:.+]] = mul i32 %[[BSZ_Y]], %[[BID_Y]]
; CHECK: %[[IVBEG32_Y:.+]] = add i32 %[[OFF_Y]], %[[TID_Y]]
; CHECK: %[[IVBEG_Y:.+]] = zext i32 %[[IVBEG32_Y]] to i64
;
; CHECK: %[[TID_X:.+]] = {{.*}}call i32 @llvm.kit.gpu.thread.id.x(i32 2)
; CHECK: %[[BID_X:.+]] = {{.*}}call i32 @llvm.kit.gpu.block.id.x(i32 2)
; CHECK: %[[BSZ_X:.+]] = {{.*}}call i32 @llvm.kit.gpu.block.size.x(i32 2)
; CHECK: %[[OFF_X:.+]] = mul i32 %[[BSZ_X]], %[[BID_X]]
; CHECK: %[[IVBEG32_X:.+]] = add i32 %[[OFF_X]], %[[TID_X]]
; CHECK: %[[IVBEG_X:.+]] = zext i32 %[[IVBEG32_X]] to i64
;
; CHECK: %[[IVCOND_Y:.+]] = icmp ult i64 %[[IVBEG_Y]], %[[TC_Y]]
; CHECK: %[[IVCOND_X:.+]] = icmp ult i64 %[[IVBEG_X]], %[[TC_X]]
; CHECK: %[[IVCOND:.+]] = and i1 %[[IVCOND_Y]], %[[IVCOND_X]]
;
; CHECK-NEXT: call i64 @llvm.kit.gpu.warp.ballot
; CHECK-NEXT: br i1 %[[IVCOND]], label %[[HEADER:[^,]+]], label %[[EXIT:.+]]
; CHECK: [[HEADER]]:
; CHECK-NEXT: phi i64
; CHECK: [[EXIT]]:
; CHECK-NEXT: ret void

define void @pp(i64 %n1, i64 %n2) {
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
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n2
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !1

sync2:
  sync within %sr2, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n1
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !0

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

!0 = distinct !{!0, !2, !3, !4, !5, !6}
!1 = distinct !{!1, !2, !3, !7}
!2 = !{!"tapir.loop.target", i32 2}
!3 = !{!"tapir.loop.spawn.strategy", i32 3}
!4 = !{!"tapir.loop.lowering.enabled"}
!5 = !{!"tapir.loop.perfect.depth", i32 2}
!6 = !{!"tapir.loop.perfect.level", i32 1}
!7 = !{!"tapir.loop.perfect.level", i32 2}
