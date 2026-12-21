; Tapir loops must have the tapir loop structure.
;
; RUN: not opt -passes='kit-prepare' -S %s 2>&1 | FileCheck %s
;
; CHECK: cannot get task for tapir loop

define void @acc(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i64 [ 0, %entry ], [ %inc2, %latch2 ]
  detach within %sr, label %body2, label %cont2

body2:
  reattach within %sr, label %cont2

cont2:
  br label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !1

sync2:
  sync within %sr, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1024}
!1 = distinct !{!1, !0}
