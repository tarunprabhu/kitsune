; phi nodes are fine in the body of a tapir loop. This is checking that we don't
; accidentally count the number of phi nodes in the loop body when checking that
; the tapir loop has exactly one induction variable.
;
; RUN: opt -passes='kit-verify-prelower' %s -disable-output 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

define void @f1(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  %cmp.n = icmp sgt i64 %n, 0
  br i1 %cmp.n, label %left, label %right

left:
  br label %reattach

right:
  br label %reattach

reattach:
  %v = phi i64 [ 0, %left ], [ 1, %right ]
  tail call void @ext1(i64 %v)
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %sync, label %header, !llvm.loop !0

sync:
  sync within %sr, label %exit

exit:
  ret void
}

declare void @ext1(i64)

!0 = distinct !{!0, !1, !2, !3, !4}
!1 = !{!"tapir.loop.target", i32 1024}
!2 = !{!"loop.name", !"f1.loop"}
!3 = !{!"tapir.loop.perfect.level", i32 1}
!4 = !{!"tapir.loop.perfect.depth", i32 1}
