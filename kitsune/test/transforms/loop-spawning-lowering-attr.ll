; Loops that do not have the tapir.loop.lowering.enabled attribute should not
; be processed by the kit-loop-spawning pass.
;
; RUN: opt --tapir=pthreads -passes='kit-loop-spawning' -S %s \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f
; CHECK: call ptr (i32, ptr, i64, i64, ...) @llvm.kit.async.cpu.threads.launch
define void @f(ptr %c, i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  %arrayidx = getelementptr i64, ptr %c, i64 %i
  store i64 %i, ptr %arrayidx, align 4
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

; CHECK-LABEL: @g
; CHECK-NOT: call ptr (i32, ptr, i64, i64, ...) @llvm.kit.async.cpu.threads.launch
; CHECK: detach within %sr2
; CHECK: reattach within %sr2
; CHECK: sync within %sr2
; CHECK: ret i64 %n
define i64 @g(ptr %c, i64 %n) {
entry:
  %sr2 = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr2, label %body, label %latch

body:
  %arrayidx = getelementptr i64, ptr %c, i64 %i
  store i64 %i, ptr %arrayidx, align 4
  reattach within %sr2, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %sync, label %header, !llvm.loop !1

sync:
  sync within %sr2, label %exit

exit:
  ret i64 %n
}

!0 = distinct !{!0, !2, !3, !4}
!1 = distinct !{!1, !2, !3}
!2 = !{!"tapir.loop.target", i32 1024}
!3 = !{!"tapir.loop.spawn.strategy", i32 4}
!4 = !{!"tapir.loop.lowering.enabled"}
