; Non-PHI instructions are allowed in the tapir loop header when eliminating
; secondary induction variables. Ensure that the derived IV values are inserted
; before these uses.
;
; RUN: opt -passes='kit-ive' -S %s | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK: %[[I:.+]] = phi i32
; CHECK-NEXT: %[[J:.+]] = phi i64
; CHECK-NEXT: %[[I64:.+]] = zext i32 %[[I]] to i64
; CHECK-NEXT: %[[STRIDE:.+]] = mul i64 %[[I64]], 5
; CHECK-NEXT: %[[JNEW:.+]] = add i64 99, %[[STRIDE]]
; CHECK-NEXT: call void @ext(i64 %[[JNEW]])
; CHECK-NEXT: detach

define void @f(i32 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi i64 [ 99, %entry ], [ %next.j, %latch ]
  call void @ext(i64 %j)
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %next.i = add i32 %i, 1
  %next.j = add i64 %j, 5
  %cmp.i = icmp eq i32 %next.i, %n
  br i1 %cmp.i, label %exit, label %header, !llvm.loop !1

exit:
  ret void
}

declare void @ext(i64)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
