; The reduction strategy in tapir reduction loops must be consistent. Currently,
; this requires all strategies to be identical.
;
; RUN: opt -passes='kit-verify-early' -disable-output %s 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{^.+$}}

define void @fcpu(ptr %res1, ptr %res2, i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 1, ptr %res1, i64 %i, i32 2, i32 8, i64 0)
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 1, ptr %res2, i64 %i, i32 2, i32 8, i64 0)
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !4

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1024}
!1 = !{!"tapir.loop.reduction"}
!2 = !{!"tapir.loop.perfect.depth", i32 1}
!3 = !{!"tapir.loop.perfect.level", i32 1}
!4 = distinct !{!4, !0, !1, !2, !3}
