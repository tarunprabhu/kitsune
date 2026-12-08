; Check all secondary induction variables in a tapir loop are eliminated
; correctly.
;
; RUN: opt -passes=kit-ive -S %s | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[PH:.+]]:
; CHECK-NEXT: %[[SR:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK: %[[I:.+]] = phi i64
; CHECK-SAME: [ 0, %[[PH]] ]
; CHECK-SAME: [ %[[NEXTI:.+]], %[[LATCH:.+]] ]
; CHECK-NEXT: %[[J:.+]] = phi i32
; CHECK-NEXT: %[[K:.+]] = phi float
; CHECK-NEXT: %[[IF32:.+]] = sitofp i64 %[[I]] to float
; CHECK-NEXT: %[[KSTRIDE:.+]] = fmul float %[[IF32]], 2.000000e+00
; CHECK-NEXT: %[[KNEW:.+]] = fadd float 3.000000e+00, %[[KSTRIDE]]
; CHECK-NEXT: %[[I32:.+]] = trunc i64 %[[I]] to i32
; CHECK-NEXT: %[[JSTRIDE:.+]] = mul i32 %[[I32]], 5
; CHECK-NEXT: %[[JNEW:.+]] = add i32 99, %[[JSTRIDE]]
; CHECK-NEXT: detach within %[[SR]], label %[[BODY:.+]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: call void @ext(i32 %[[JNEW]], float %[[KNEW]])
; CHECK-NEXT: reattach within %[[SR]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH]]:
; CHECK-NEXT: %[[NEXTI]] = add i64 %[[I]], 1
; CHECK-NEXT: %[[NEXTJ:.+]] = add i32 %[[J]], 5
; CHECK-NEXT: %[[NEXTK:.+]] = fadd float %[[K]], 2.0
; CHECK-NEXT: %[[CMPI:.+]] = icmp eq i64 %[[I]], %[[N]]
; CHECK-NEXT: br i1 %[[CMPI]], label %[[EXIT:.+]], label %[[HEADER]]

define void @f(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %next.i, %latch ]
  %j = phi i32 [ 99, %entry ], [ %next.j, %latch ]
  %k = phi float [ 3.0, %entry ], [ %next.k, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(i32 %j, float %k)
  reattach within %sr, label %latch

latch:
  %next.i = add i64 %i, 1
  %next.j = add i32 %j, 5
  %next.k = fadd float %k, 2.000000e+00
  %cmp.i = icmp eq i64 %i, %n
  br i1 %cmp.i, label %exit, label %header, !llvm.loop !1

exit:
  ret void
}

declare void @ext(i32, float)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
