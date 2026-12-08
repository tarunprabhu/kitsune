; Check that a secondary induction variable that is a floating point sub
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
; CHECK-NEXT: %[[J:.+]] = phi double
; CHECK-NEXT: %[[IF64:.+]] = sitofp i64 %[[I]] to double
; CHECK-NEXT: %[[STRIDE:.+]] = fmul double %[[IF64]], 5.000000e-01
; CHECK-NEXT: %[[REPL:.+]] = fsub double 9.900000e+01, %[[STRIDE]]
; CHECK-NEXT: detach within %[[SR]], label %[[BODY:.+]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: call void @ext(double %[[REPL]])
; CHECK-NEXT: reattach within %[[SR]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH]]:
; CHECK-NEXT: %[[NEXTI]] = add i64 %[[I]], 1
; CHECK-NEXT: %[[NEXTJ:.+]] = fsub double %[[J]], 5.000000e-01
; CHECK-NEXT: %[[CMPI:.+]] = icmp eq i64 %[[NEXTI]], %[[N]]
; CHECK-NEXT: br i1 %[[CMPI]], label %[[EXIT:.+]], label %[[HEADER]]

define void @f(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi double [ 99.0, %entry ], [ %next.j, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(double %j)
  reattach within %sr, label %latch

latch:
  %next.i = add i64 %i, 1
  %next.j = fsub double %j, 0.5
  %cmp.i = icmp eq i64 %next.i, %n
  br i1 %cmp.i, label %exit, label %header, !llvm.loop !1

exit:
  ret void
}

declare void @ext(double)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
