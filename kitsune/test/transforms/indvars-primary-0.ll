; The kit-indvars pass expects a primary induction variable
;
; RUN: not opt -passes='kit-indvars' -S %s 2>&1 | FileCheck %s
;
; CHECK: tapir loop does not have a primary induction variable

define void @f(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  br label %header, !llvm.loop !3

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.perfect.depth", i32 1}
!2 = !{!"tapir.loop.perfect.level", i32 1}
!3 = distinct !{!3, !0, !1, !2}
