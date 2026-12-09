; The kit-indvars pass expects a primary induction variable of type integer.
;
; RUN: not opt -passes='kit-indvars' -S %s 2>&1 | FileCheck %s
;
; CHECK: tapir loop does not have a primary induction variable

define void @f(float %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi float [ 0.0, %entry ], [ %next, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %next = fadd float %i, 1.0
  %cmp = fcmp oeq float %next, %n
  br i1 %cmp, label %sync, label %header, !llvm.loop !3

sync:
  sync within %sr, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.perfect.depth", i32 1}
!2 = !{!"tapir.loop.perfect.level", i32 1}
!3 = distinct !{!3, !0, !1, !2}
