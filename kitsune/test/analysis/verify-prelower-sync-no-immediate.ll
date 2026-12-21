; Tapir loops need not be sync'ed immediately on loop exit.
;
; RUN: opt -passes='kit-verify-prelower' %s -disable-output 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

define void @f1(i64 %n) {
entry:
  %sr0 = call token @llvm.syncregion.start()
  %sr1 = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr1, label %body, label %latch

body:
  reattach within %sr1, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %loopexit, label %header, !llvm.loop !0

loopexit:
  sync within %sr0, label %sync

sync:
  sync within %sr1, label %exit

exit:
  ret void
}

!0 = distinct !{!0, !1, !2, !3, !4}
!1 = !{!"tapir.loop.target", i32 1024}
!2 = !{!"loop.name", !"f1.loop"}
!3 = !{!"tapir.loop.perfect.level", i32 1}
!4 = !{!"tapir.loop.perfect.depth", i32 1}
