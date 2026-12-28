; Check that the loop bounds of the loops are replaced correctly in the
; kernel function generated from a tapir loop nest of depth 3.
;
; NOTE: The upper bound is determined by the grainsize. We deliberately do not
; check for the actual grainsize here. That will be tested elsewhere.
;
; RUN: opt --tapir=cuda -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | %kit-sort \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: define {{.*}}ptx_kernel
;
; CHECK: %[[IVBEG_Z:.+]] = zext i32 %{{.+}} to i64
; CHECK: %[[IVEND_Z:.+]] = add i64 %[[IVBEG_Z]]
; CHECK: %[[IVBEG_Y:.+]] = zext i32 %{{.+}} to i64
; CHECK: %[[IVEND_Y:.+]] = add i64 %[[IVBEG_Y]]
; CHECK: %[[IVBEG_X:.+]] = zext i32 %{{.+}} to i64
; CHECK: %[[IVEND_X:.+]] = add i64 %[[IVBEG_X]]
;
; CHECK: %[[IV_Z:.+]] = phi i64
; CHECK-SAME: [ %[[IVBEG_Z]], %{{[^]]+}} ]
; CHECK-SAME: [ %[[IVNEXT_Z:.+]], %[[LATCH_Z:.+]] ]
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
; CHECK: br i1 %[[IVCOND_Y]], label %{{.+}}, label %{{.+}}
;
; CHECK: [[LATCH_Z]]:
; CHECK: %[[IVNEXT_Z:.+]] = add {{.*}}i64 %[[IV_Z]]
; CHECK: %[[IVCOND_Z:.+]] = icmp eq i64 %[[IVNEXT_Z]], %[[IVEND_Z]]
; CHECK: br i1 %[[IVCOND_Z]], label %[[EXIT:.+]], label %{{.+}}
;
; CHECK: [[EXIT]]:
; CHECK-NEXT: ret void

define void @ppp(i64 %m, i64 %n, i64 %p, ptr %c) {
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
  call void @ext3(ptr %c, i64 %i1, i64 %i2, i64 %i3)
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !2

exit3:
  sync within %sr3, label %end3

end3:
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

declare void @ext3(ptr, i64, i64, i64)

!0 = distinct !{!0, !3, !4, !5, !6, !7}
!1 = distinct !{!1, !3, !4, !8}
!2 = distinct !{!2, !3, !4, !9}
!3 = !{!"tapir.loop.target", i32 2}
!4 = !{!"tapir.loop.spawn.strategy", i32 3}
!5 = !{!"tapir.loop.lowering.enabled"}
!6 = !{!"tapir.loop.perfect.depth", i32 3}
!7 = !{!"tapir.loop.perfect.level", i32 1}
!8 = !{!"tapir.loop.perfect.level", i32 2}
!9 = !{!"tapir.loop.perfect.level", i32 3}
