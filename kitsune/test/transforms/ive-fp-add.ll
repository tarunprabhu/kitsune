; Check that a secondary induction variable that is a floating point add
; recurrence is handled correctly.
;
; RUN: opt -passes='kit-ive' %s -S | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[PH:.+]]:
; CHECK-NEXT: %[[SR:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK-NEXT: %[[I:.+]] = phi i64
; CHECK-SAME: [ 0, %[[PH]] ]
; CHECK-SAME: [ %[[NEXTI:.+]], %[[LATCH:.+]] ]
; CHECK-NEXT: %[[J:.+]] = phi float
; CHECK-NEXT: %[[IF32:.+]] = sitofp i64 %[[I]] to float
; CHECK-NEXT: %[[STRIDE:.+]] = fmul float %[[IF32]], 5.000000e-01
; CHECK-NEXT: %[[NEWJ:.+]] = fadd float 9.900000e+01, %[[STRIDE]]
; CHECK-NEXT: detach within %[[SR]], label %[[BODY:.+]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: call void @ext(float %[[NEWJ]])
; CHECK-NEXT: reattach within %[[SR]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH]]:
; CHECK-NEXT: %[[NEXTI]] = add i64 %[[I]], 1
; CHECK-NEXT: %[[NEXTJ:.+]] = fadd float %[[J]], 5.000000e-01
; CHECK-NEXT: %[[CMPI:.+]] = icmp eq i64 %[[NEXTI]], %[[N]]
; CHECK-NEXT: br i1 %[[CMPI]], label %[[EXIT:.+]], label %[[HEADER]]

define void @f(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi float [ 99.0, %entry ], [ %next.j, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(float %j)
  reattach within %sr, label %latch

latch:
  %next.i = add i64 %i, 1
  %next.j = fadd float %j, 0.5
  %cmp.i = icmp eq i64 %next.i, %n
  br i1 %cmp.i, label %exit, label %header, !llvm.loop !1

exit:
  ret void
}

declare void @ext(float)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
