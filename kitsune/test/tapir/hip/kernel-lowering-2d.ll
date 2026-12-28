; Check that the general structure of a kernel generated immediately after
; lowering of a tapir loop nest of depth 2 is as expected. In this case, two
; loops will be present in the kernel body.
;
; RUN: opt --tapir=hip -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | %kit-sort \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: define {{.*}}amdgpu_kernel
;
; CHECK: [[PH_Y:.+]]:
; CHECK: [[HEADER_Y:.+]]:
; CHECK-NEXT: phi i64
; CHECK-SAME: [ {{[^,]+}}, %[[PH_Y]] ]
; CHECK-SAME: [ {{[^,]+}}, %[[LATCH_Y:.+]] ]
; CHECK-NEXT: br label %[[BODY_Y:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY_Y]]:
; CHECK-NEXT: br label %[[HEADER_X:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER_X]]:
; CHECK-NEXT: phi i64
; CHECK-SAME: [ {{[^,]+}}, %[[BODY_Y]] ]
; CHECK-SAME: [ {{[^,]+}}, %[[LATCH_X:.+]] ]
; CHECK-NEXT: br label %[[BODY_X:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY_X]]:
; CHECK-NEXT: call void @ext2
; CHECK-NEXT: br label %[[LATCH_X]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH_X]]:
; CHECK: br i1 %{{.+}}, label %[[EXIT_X:.+]], label %[[HEADER_X]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT_X]]:
; CHECK-NEXT: br label %[[END_X:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[END_X:.+]]:
; CHECK-NEXT: br label %[[LATCH_Y]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH_Y]]:
; CHECK: br i1 %{{.+}}, label %[[EXIT_Y:.+]], label %[[HEADER_Y]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT_Y]]:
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
  call void @ext2(i64 %i1, i64 %i2)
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

declare void @ext2(i64, i64)

!0 = distinct !{!0, !2, !3, !4, !5, !6}
!1 = distinct !{!1, !2, !3, !7}
!2 = !{!"tapir.loop.target", i32 4}
!3 = !{!"tapir.loop.spawn.strategy", i32 3}
!4 = !{!"tapir.loop.lowering.enabled"}
!5 = !{!"tapir.loop.perfect.depth", i32 2}
!6 = !{!"tapir.loop.perfect.level", i32 1}
!7 = !{!"tapir.loop.perfect.level", i32 2}
