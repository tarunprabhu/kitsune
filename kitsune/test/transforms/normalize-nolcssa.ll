; We cannot normalize tapir loops that are not already in LCSSA form because
; there is no utility to function to do so - it can only be done by running the
; lcssa pass.
;
; RUN: not opt -passes='kit-loop-normalize' -S %s 2>&1 | FileCheck %s
;
; CHECK: loop is not in LCSSA form

declare i64 @get(i64)
declare void @put(i64)

define void @f(i64 %n) {
entry:
  %syncreg = call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i64 [ 0, %entry ], [ %inc2, %latch2 ]
  detach within %syncreg, label %body2, label %latch2

body2:
  reattach within %syncreg, label %latch2

latch2:
  %s = call i64 @get(i64 %i2)
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !0

exit2:
  sync within %syncreg, label %end2

end2:
  call void @put(i64 %s)
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 1}
