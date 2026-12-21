; Since the kit-verify-prelower pass is run just before loop spawning, all tapir
; loops must be in loop-simplify form. This is generally required by nearly all
; passes that operate on tapir loops, so we test for it several times.
;
; RUN: not opt -passes='kit-verify-prelower' %s -disable-output 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: loop is not in loop-simplify form

; The loop in this function is not in simplify form because the unique loop
; exit block is not dominated by the loop header.
define void @f0(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  %cmp.n = icmp eq i64 %n, 0
  br i1 %cmp.n, label %sync, label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %sync, label %header, !llvm.loop !3

sync:
  sync within %sr, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1024}
!1 = !{!"tapir.loop.perfect.level", i32 1}
!2 = !{!"tapir.loop.perfect.depth", i32 1}
!3 = !{!3, !0, !1, !2}
