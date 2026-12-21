; Currently, multiple tapir targets are not supported, even if, as is the case
; here, one of them is `serial` and the other `pthreads` which should generally
; be a "safe" combination.
;
; When we do support multi-target execution, this test should be removed because
; the corresponding code in the kit-verify-prelower pass will also have been
; removed. Tests d.val (and invalid) combinations of tapir targets should be
; done in other tests.
;
; RUN: not opt --tapir=serial -passes='kit-verify-prelower' %s 2>&1 \
; RUN:     -disable-output \
; RUN:     | FileCheck %s
;
; CHECK: error: compiling with multiple tapir targets is not yet supported

; forall (i ...)    // serial
;   forall (j ...)  // pthreads
;     for (k ...)
define void @pps(i64 %m, i64 %n, i64 %p) {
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
  br label %body3

body3:
  %i3 = phi i64 [ 0, %body2 ], [ %inc3, %body3 ]
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %body3, !llvm.loop !2

exit3:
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

!0 = distinct !{!0, !3, !5, !7}
!1 = distinct !{!1, !4, !6}
!2 = distinct !{!2}
!3 = !{!"tapir.loop.target", i32 1}
!4 = !{!"tapir.loop.target", i32 1024}
!5 = !{!"tapir.loop.perfect.level", i32 1}
!6 = !{!"tapir.loop.perfect.level", i32 2}
!7 = !{!"tapir.loop.perfect.depth", i32 2}
