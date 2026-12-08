; Check that a secondary induction variable that is an integer sub recurrence
; is handled correctly.
;
; RUN: opt -passes='kit-ive' %s -S | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[PH:.+]]:
; CHECK-NEXT: %[[SR:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: %[[JS:.+]] = call i64 @stride()
; CHECK-NEXT: %[[NEGJS:.+]] = sub i64 0, %[[JS]]
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK-NEXT: %[[I:.+]] = phi i64
; CHECK-SAME: [ 0, %[[PH]] ]
; CHECK-SAME: [ %[[NEXTI:.+]], %[[LATCH:.+]] ]
; CHECK-NEXT: %[[J:.+]] = phi i64
; CHECK-NEXT: %[[STRIDE:.+]] = mul i64 %[[I]], %[[NEGJS]]
; CHECK-NEXT: %[[JNEW:.+]] = add i64 99, %[[STRIDE]]
; CHECK-NEXT: detach within %[[SR]], label %[[BODY:.+]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: call void @ext(i64 %[[JNEW]])
; CHECK-NEXT: reattach within %[[SR]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH]]:
; CHECK-NEXT: %[[NEXTI]] = add i64 %[[I]], 1
; CHECK-NEXT: %[[NEXTJ:.+]] = sub i64 %[[J]], %[[JS]]
; CHECK-NEXT: %[[CMPI:.+]] = icmp eq i64 %[[I]], %[[N]]
; CHECK-NEXT: br i1 %[[CMPI]], label %[[EXIT:.+]], label %[[HEADER]]

define void @f(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  %js = call i64 @stride()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi i64 [ 99, %entry ], [ %next.j, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(i64 %j)
  reattach within %sr, label %latch

latch:
  %next.i = add i64 %i, 1
  %next.j = sub i64 %j, %js
  %cmp.i = icmp eq i64 %i, %n
  br i1 %cmp.i, label %exit, label %header, !llvm.loop !1

exit:
  ret void
}

declare i64 @stride()
declare void @ext(i64)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
