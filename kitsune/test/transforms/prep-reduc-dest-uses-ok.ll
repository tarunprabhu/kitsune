; The destination of a reduction can be used more than once in a loop as long as
; the reduction operations are the same. We don't check the output here - just
; that it is not an error.
;
; RUN: opt -passes=kit-prepare %s -disable-output 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{^.+$}}

define void @f2(ptr %res, i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  %cmpn = icmp ult i64 0, %n
  br i1 %cmpn, label %ph, label %sync

ph:
  br label %header

header:
  %i = phi i64 [ 0, %ph ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %res, i64 %i, i32 0, i32 8, i64 0)
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %res, i64 %i, i32 0, i32 8, i64 0)
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %loopexit, label %header, !llvm.loop !0

loopexit:
  br label %sync

sync:
  sync within %sr, label %exit

exit:
  ret void
}

!0 = !{!0, !1, !2, !3, !4}
!1 = !{!"tapir.loop.reduction"}
!2 = !{!"tapir.loop.target", i32 1}
!3 = !{!"tapir.loop.perfect.depth", i32 1}
!4 = !{!"tapir.loop.perfect.level", i32 1}
