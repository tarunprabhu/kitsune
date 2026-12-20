; Tapir loops must be in loop-simplify form before the kit-prepare pass is run.
; The loop here is not in simplify-form because the unique loop exit block is
; not dominated by the header.
;
; RUN: not opt -passes='kit-prepare' -S %s 2>&1 | FileCheck %s
;
; CHECK: loop is not in loop-simplify form

define void @acc(i64 %n) {
entry:
  %syncreg = call token @llvm.syncregion.start()
  %cmp.n = icmp eq i64 %n, 0
  br i1 %cmp.n, label %exit2, label %ph2

ph2:
  br label %header2

header2:
  %i2 = phi i64 [ 0, %ph2 ], [ %inc2, %latch2 ]
  detach within %syncreg, label %body2, label %latch2

body2:
  reattach within %syncreg, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !1

exit2:
  sync within %syncreg, label %end2

end2:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1024}
!1 = distinct !{!1, !0}
