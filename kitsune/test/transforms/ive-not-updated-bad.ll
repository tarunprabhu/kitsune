; If the secondary induction variable is not updated in the latch, it is an
; error if scalar evolution cannot compute a recurrence for it.
;
; RUN: not opt -passes='kit-ive' -S %s 2>&1 | FileCheck %s
;
; CHECK: tapir loop induction variable not updated in latch
; CHECK: from instruction 'k'

define void @f(i32 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi i64 [ 99, %entry ], [ %next.j, %latch ]
  %k = phi i64 [ 99, %entry ], [ %j, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(i64 %k)
  reattach within %sr, label %latch

latch:
  %next.i = add i32 %i, 1
  %next.j = add i64 %j, 5
  %cmp.i = icmp eq i32 %next.i, %n
  br i1 %cmp.i, label %exit, label %header, !llvm.loop !1

exit:
  ret void
}

declare void @ext(i64)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
