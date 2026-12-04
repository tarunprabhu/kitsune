; The destination of a reduction must be used exactly once in a loop, unless
; it is used as the destination of other reduction calls with the same operator.
;
; RUN: not opt -passes=kit-prepare %s 2>&1 | FileCheck %s
;
; CHECK: value 'res' must only be used as destination of reduction in loop

define void @f2(ptr %res, i64 %n) {
entry:
  %sr1 = tail call token @llvm.syncregion.start()
  %cmpn = icmp ult i64 0, %n
  br i1 %cmpn, label %ph1, label %sync1

ph1:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %ph1 ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  br i1 %cmpn, label %ph2, label %sync2

ph2:
  br label %header2

header2:
  %i2 = phi i64 [ 0, %ph2 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %res, i64 %i2, i32 0, i32 8, i64 0)
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %loopexit2, label %header2, !llvm.loop !6

loopexit2:
  br label %sync2

sync2:
  sync within %sr2, label %reattach1

reattach1:
  %tmp = load i64, ptr %res
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %loopexit1, label %header1, !llvm.loop !5

loopexit1:
  br label %sync1

sync1:
  sync within %sr1, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.reduction"}
!2 = !{!"tapir.loop.perfect.depth", i32 2}
!3 = !{!"tapir.loop.perfect.level", i32 1}
!4 = !{!"tapir.loop.perfect.level", i32 2}
!5 = distinct !{!5, !0, !1, !2, !3}
!6 = distinct !{!6, !0, !1, !4}
