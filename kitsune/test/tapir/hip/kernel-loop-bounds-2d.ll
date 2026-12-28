; Check that the loop bounds of the loops are replaced correctly in the
; kernel function generated from a tapir loop nest of depth 2.
;
; NOTE: The upper bound is determined by the grainsize. We deliberately do not
; check for the actual grainsize here. That will be tested elsewhere.
;
; RUN: opt --tapir=hip -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: define {{.*}}amdgpu_kernel
;
; CHECK: %[[IVBEG_Y:.+]] = zext i32 %{{.+}} to i64
; CHECK: %[[IVEND_Y:.+]] = add i64 %[[IVBEG_Y]]
; CHECK: %[[IVBEG_X:.+]] = zext i32 %{{.+}} to i64
; CHECK: %[[IVEND_X:.+]] = add i64 %[[IVBEG_X]]
;
; CHECK: %[[IV_Y:.+]] = phi i64
; CHECK-SAME: [ %[[IVBEG_Y]], %{{[^]]+}} ]
; CHECK-SAME: [ %[[IVNEXT_Y:.+]], %[[LATCH_Y:.+]] ]
;
; CHECK: %[[IV_X:.+]] = phi i64
; CHECK-SAME: [ %[[IVBEG_X]], %{{[^]]+}} ]
; CHECK-SAME: [ %[[IVNEXT_X:.+]], %[[LATCH_X:.+]] ]
;
; CHECK: [[LATCH_X]]:
; CHECK: %[[IVNEXT_X:.+]] = add {{.*}}i64 %[[IV_X]]
; CHECK: %[[IVCOND_X:.+]] = icmp eq i64 %[[IVNEXT_X]], %[[IVEND_X]]
; CHECK: br i1 %[[IVCOND_X]], label %{{.+}}, label %{{.+}}
;
; CHECK: [[LATCH_Y]]:
; CHECK: %[[IVNEXT_Y:.+]] = add {{.*}}i64 %[[IV_Y]]
; CHECK: %[[IVCOND_Y:.+]] = icmp eq i64 %[[IVNEXT_Y]], %[[IVEND_Y]]
; CHECK: br i1 %[[IVCOND_Y]], label %[[EXIT:.+]], label %{{.+}}
;
; CHECK: [[EXIT]]:
; CHECK-NEXT: ret void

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
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !1

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !0

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

!0 = distinct !{!0, !2, !3, !4, !5, !6}
!1 = distinct !{!1, !2, !3, !7}
!2 = !{!"tapir.loop.target", i32 4}
!3 = !{!"tapir.loop.spawn.strategy", i32 3}
!4 = !{!"tapir.loop.lowering.enabled"}
!5 = !{!"tapir.loop.perfect.depth", i32 2}
!6 = !{!"tapir.loop.perfect.level", i32 1}
!7 = !{!"tapir.loop.perfect.level", i32 2}
