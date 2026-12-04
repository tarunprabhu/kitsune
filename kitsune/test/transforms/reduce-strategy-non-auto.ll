; Check that non-auto reduction strategies are not overridden by the
; kit-reduce-strategy pass
;
; RUN: opt -passes='kit-reduce-strategy' -S %s | FileCheck %s

; CHECK-LABEL: @f
; CHECK: call {{.+}} @llvm.kit.reduce
; CHECK-SAME: i32 6
; CHECK-SAME: i32 1
; CHECK: call {{.+}} @llvm.kit.reduce
; CHECK-SAME: i32 5
; CHECK-SAME: i32 10

define void @f(ptr %fsum, ptr %isum, i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr, label %body1, label %latch1

body1:
  %f1 = uitofp i64 %i1 to double
  call void(i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 1024, i32 6, ptr %fsum, double %f1, i32 1, i32 8, double 0.0)
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1024, i32 5, ptr %isum, i64 %i1, i32 10, i32 8, i64 0)
  reattach within %sr, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !5

sync1:
  sync within %sr, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 512}
!1 = !{!"tapir.loop.perfect.level", i32 1}
!2 = !{!"tapir.loop.perfect.depth", i32 1}
!3 = !{!"tapir.loop.reduction"}
!4 = !{!"tapir.loop.prepared"}
!5 = distinct !{!5, !0, !1, !2, !3, !4}
