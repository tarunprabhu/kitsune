; Even if the secondary induction variable is not updated in the latch, we can
; eliminate the secondary IV as long as scalar evolution can compute a
; recurrence for it.
;
; RUN: opt -passes='kit-ive' -S %s | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: i32 %[[N:[^)+]]]
; CHECK-NEXT: [[PH:.+]]:
; CHECK-NEXT: %[[SR:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK-NEXT: %[[I:.+]] = phi i32
; CHECK-SAME: [ 0, %[[PH]] ]
; CHECK-SAME: [ %[[NEXTI:.+]], %[[LATCH:.+]] ]
; CHECK-NEXT: %[[J:.+]] = phi i64
; CHECK-NEXT: %[[K:.+]] = phi i64
; CHECK-NEXT: %[[I64:.+]] = zext i32 %[[I]] to i64
; CHECK-NEXT: %[[JSTRIDE:.+]] = mul i64 %[[I64]], 5
; CHECK-NEXT: %[[JNEW:.+]] = add i64 99, %[[JSTRIDE]]
; CHECK-NEXT: %[[I64:.+]] = zext i32 %[[I]] to i64
; CHECK-NEXT: %[[KSTRIDE:.+]] = mul i64 %[[I64]], 5
; CHECK-NEXT: %[[KNEW:.+]] = add i64 99, %[[KSTRIDE]]
; CHECK-NEXT: detach within %[[SR]], label %[[BODY:.+]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: call void @ext(i64 %[[JNEW]])
; CHECK-NEXT: reattach within %[[SR]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH]]:
; CHECK-NEXT: %[[NEXTI]] = add i32 %[[I]], 1
; CHECK-NEXT: %[[NEXTJ:.+]] = add i64 %[[J]], 5
; CHECK-NEXT: %[[CMPI:.+]] = icmp eq i32 %[[NEXTI]], %[[N]]
; CHECK-NEXT: br i1 %[[CMPI]], label %[[EXIT:.+]], label %[[HEADER]]

define void @f(i32 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi i64 [ 99, %entry ], [ %next.j, %latch ]
  %k = phi i64 [ 99, %entry ], [ %next.j, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(i64 %k)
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
