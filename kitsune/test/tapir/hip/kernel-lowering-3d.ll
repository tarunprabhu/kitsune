; Check that the general structure of a kernel generated immediately after
; lowering of a tapir loop nest of depth 3 is as expected. In this case, three
; loops will be present in the kernel body.
;
; RUN: opt --tapir=hip -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | %kit-sort \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: define {{.*}}amdgpu_kernel
;
; CHECK: [[PH_Z:.+]]:
; CHECK: [[HEADER_Z:.+]]:
; CHECK-NEXT: phi i64
; CHECK-SAME: [ {{[^,]+}}, %[[PH_Z]] ]
; CHECK-SAME: [ {{[^,]+}}, %[[LATCH_Z:.+]] ]
; CHECK-NEXT: br label %[[BODY_Z:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY_Z]]:
; CHECK-NEXT: br label %[[HEADER_Y:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER_Y:.+]]:
; CHECK-NEXT: phi i64
; CHECK-SAME: [ {{[^,]+}}, %[[BODY_Z]] ]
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
; CHECK-NEXT: call void @ext3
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
; CHECK-NEXT: br label %[[END_Y:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[END_Y:.+]]:
; CHECK-NEXT: br label %[[LATCH_Z]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH_Z]]:
; CHECK: br i1 %{{.+}}, label %[[EXIT_Z:.+]], label %[[HEADER_Z]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT_Z]]:
; CHECK-NEXT: ret void

define void @ppp(i64 %m, i64 %n, i64 %p) {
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
  call void @ext3(i64 %i1, i64 %i2, i64 %i3)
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
!3 = !{!"tapir.loop.target", i32 4}
!4 = !{!"tapir.loop.spawn.strategy", i32 3}
!5 = !{!"tapir.loop.lowering.enabled"}
!6 = !{!"tapir.loop.perfect.depth", i32 3}
!7 = !{!"tapir.loop.perfect.level", i32 1}
!8 = !{!"tapir.loop.perfect.level", i32 2}
!9 = !{!"tapir.loop.perfect.level", i32 3}
