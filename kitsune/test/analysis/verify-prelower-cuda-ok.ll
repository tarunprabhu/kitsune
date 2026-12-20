; REQUIRES: kitsune-cuda
;
; Check that no diagnostics are emitted when a perfectly nested tapir loop nest
; where the root has the 'cuda' tapir target is verified.
;
; RUN: opt -passes=kit-verify-prelower -disable-output %s 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

; forall (i ...)
;   forall (j ...)
;     for (k ...)
;       ...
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
  %i3 = phi i64 [0, %body2 ], [ %inc3, %header3 ]
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !3

exit3:
  sync within %sr3, label %end3

end3:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !2

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !1

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

!0 = !{!"tapir.loop.target", i32 2}
!1 = distinct !{!1, !0, !4, !7, !9}
!2 = distinct !{!2, !0, !5, !8}
!3 = distinct !{!3, !6}
!4 = !{!"loop.name", !"ppp.loop.i"}
!5 = !{!"loop.name", !"ppp.loop.j"}
!6 = !{!"loop.name", !"ppp.loop.k"}
!7 = !{!"tapir.loop.perfect.level", i32 1}
!8 = !{!"tapir.loop.perfect.level", i32 2}
!9 = !{!"tapir.loop.perfect.depth", i32 2}
