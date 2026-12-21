; REQUIRES: kitsune-hip
;
; If a top-level loop has the hip tapir target, check that the correct
; diagnostic is emitted when at least one subloop has an incompatible tapir
; target.
;
; NOTE: The incompatible target here is intended to be a CPU-centric target.
; An incompatible GPU-centric target is tested elsewhere since that is a
; combination that will almost certainly never be supported.
;
; RUN: not opt --passes=kit-verify-prelower %s -disable-output 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: tapir targets 'pthreads' and 'hip' are incompatible in GPU loop nest
; CHECK-NEXT: from loop 'inner.loop.cp'
; CHECK-NEXT: from function 'hip_pthreads'
; CHECK-NEXT: target on ancestor loop is 'hip'

define void @hip_pthreads(i64 %m, i64 %n, i64 %p) {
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

!0 = distinct !{!0, !3, !5, !8, !10}
!1 = distinct !{!1, !4, !6, !9}
!2 = distinct !{!2, !7}
!3 = !{!"tapir.loop.target", i32 4}
!4 = !{!"tapir.loop.target", i32 1024}
!5 = !{!"tapir.loop.name", !"outer.loop.cp"}
!6 = !{!"tapir.loop.name", !"inner.loop.cp"}
!7 = !{!"tapir.loop.name", !"serial.loop.cp"}
!8 = !{!"tapir.loop.perfect.level", i32 1}
!9 = !{!"tapir.loop.perfect.level", i32 2}
!10 = !{!"tapir.loop.perfect.depth", i32 2}
