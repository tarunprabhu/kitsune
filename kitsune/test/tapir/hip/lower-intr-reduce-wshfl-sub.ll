; Check that the kit.reduce intrinsic with the `GPUWarpShuffle` strategy is
; lowered correctly when the operator is subtraction.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes=emb-lower-intrinsics \
; RUN:     | %kit-mbc -S -o - \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: %[[REDUCED:.+]] = call double @__kit.reduce.warp.shuffle.1.cuda.sub.f64(i64 -1, double %[[VAL]])
; CHECK-NEXT: call void @__kit.reduce.warp.shuffle.final.1.cuda.sub.f64
; CHECK-SAME: ptr %[[RESULT]]
; CHECK-SAME: double %[[REDUCED]]
; CHECK-NEXT: ret void
;
; CHECK-LABEL: define linkonce_odr double @__kit.reduce.warp.shuffle.1.cuda.sub.f64
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[RES:.+]] = alloca double
; CHECK-NEXT: store double %[[VAL]], ptr %[[RES]]
; CHECK-NEXT: %[[OFF0:.+]] = udiv i32 32, 2
; CHECK-NEXT: br label %[[BODY:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: %[[OFF:.+]] = phi i32
; CHECK-SAME: [ %[[OFF0]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[OFFN:.+]], %[[BODY]] ]
; CHECK-NEXT: %[[CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[NEW:.+]] = call double @__kit.cuda.warp.shfl.down.f64(i64 %[[MASK]], double %[[CURR]], i32 %[[OFF]])
; CHECK-NEXT: %[[CURR2:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[NEW2:.+]] = fadd double %[[CURR2]], %[[NEW]]
; CHECK-NEXT: store double %[[NEW2]], ptr %[[RES]]
; CHECK-NEXT: %[[OFFN]] = udiv i32 %[[OFF]], 2
; CHECK-NEXT: %[[CMP:.+]] = icmp eq i32 %[[OFFN]], 0
; CHECK-NEXT: br i1 %[[CMP]], label %[[EXIT:.+]], label %[[BODY]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[FINAL:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: ret double %[[FINAL]]
;
; CHECK-LABEL: @__kit.reduce.warp.shuffle.final.1.cuda.sub.f64
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[LANE:.+]] = call i32 @__kit.cuda.warp.lane(i32 1)
; CHECK-NEXT: %[[IS0:.+]] = icmp eq i32 %[[LANE]], 0
; CHECK-NEXT: br i1 %[[IS0]], label %[[REDUCE:.+]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REDUCE]]:
; CHECK-NEXT: atomicrmw fsub ptr %[[RESULT]], double %[[VAL]] monotonic
; CHECK-NEXT: br label %[[EXIT]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

define void @f(ptr %result, double %v) !kit.func !0 {
  call void(i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 2, i32 10, ptr %result, double %v, i32 10, i32 4, double 0.0)
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.kernel", i32 1}
