; The loop threads-per-block attribute must be in the range [0, 1024]
;
; RUN: llvm-as -o /dev/null %s 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

define void @lo(i64 %n) {
entry:
  br label %lo

lo:
  %i = phi i64 [ 0, %entry ], [ %inc, %lo ]
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %lo, !llvm.loop !2

exit:
  ret void
}

define void @hi(i64 %n) {
entry:
  br label %hi

hi:
  %i = phi i64 [ 0, %entry ], [ %inc, %hi ]
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %hi, !llvm.loop !3

exit:
  ret void
}

!0 = !{!"tapir.loop.threads.per.block", i32 0}
!1 = !{!"tapir.loop.threads.per.block", i32 1024}
!2 = distinct !{!2, !0}
!3 = distinct !{!3, !1}
