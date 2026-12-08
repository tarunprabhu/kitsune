; Check that a secondary induction variable that is an integer add recurrence
; is handled correctly.
;
; RUN: opt -passes='kit-ive' %s -S | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: %[[N:[^)]+]]
; CHECK-NEXT: [[PH:.+]]:
; CHECK-NEXT: %[[SR:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: %[[J0:.+]] = call i32 @init()
; CHECK-NEXT: %[[JS:.+]] = call i32 @stride()
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK-NEXT: %[[I:.+]] = phi i64
; CHECK-SAME: [ 0, %[[PH]] ]
; CHECK-SAME: [ %[[NEXTI:.+]], %[[LATCH:.+]] ]
; CHECK-NEXT: %[[J:.+]] = phi i32
; CHECK-NEXT: %[[I32:.+]] = trunc i64 %[[I]] to i32
; CHECK-NEXT: %[[STRIDE:.+]] = mul i32 %[[I32]], %[[JS]]
; CHECK-NEXT: %[[JNEW:.+]] = add i32 %[[J0]], %[[STRIDE]]
; CHECK-NEXT: detach within %[[SR]], label %[[BODY:.+]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: call void @ext(i32 %[[JNEW]])
; CHECK-NEXT: reattach within %[[SR]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH]]:
; CHECK-NEXT: %[[NEXTI]] = add i64 %[[I]], 1
; CHECK-NEXT: %[[NEXTJ:.+]] = add i32 %[[J]], %[[JS]]
; CHECK-NEXT: %[[CMPI:.+]] = icmp eq i64 %[[I]], %[[N]]
; CHECK-NEXT: br i1 %[[CMPI]], label %[[EXIT:.+]], label %[[HEADER]]

define void @f(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  %j0 = call i32 @init()
  %js = call i32 @stride()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi i32 [ %j0, %entry ], [ %next.j, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(i32 %j)
  reattach within %sr, label %latch

latch:
  %next.i = add i64 %i, 1
  %next.j = add i32 %j, %js
  %cmp.i = icmp eq i64 %i, %n
  br i1 %cmp.i, label %exit, label %header, !llvm.loop !1

exit:
  ret void
}

declare i32 @init()
declare i32 @stride()
declare void @ext(i32)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
