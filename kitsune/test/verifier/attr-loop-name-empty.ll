; The loop name attribute cannot be an empty string.
;
; RUN: not llvm-as -o /dev/null %s 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: attribute 'tapir.loop.name': invalid value
; CHECK-SAME: Cannot be an empty string

define void @f(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop, !llvm.loop !1

exit:
  ret void
}

!0 = !{!"tapir.loop.name", !""}
!1 = distinct !{!1, !0}
