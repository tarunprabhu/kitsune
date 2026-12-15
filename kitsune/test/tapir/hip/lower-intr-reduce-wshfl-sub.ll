; Check that the kit.reduce intrinsic with the `GPUWarpShuffle` strategy is
; lowered correctly when the operator is subtraction.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes=emb-lower-intrinsics \
; RUN:           --tapir=hip --tapir-hip-arch=gfx1103 \
; RUN:     | %kit-mbc -S -o - \
; RUN:     | FileCheck %s --check-prefixes=CHECK,W32
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes=emb-lower-intrinsics \
; RUN:           --tapir=hip --tapir-hip-arch=gfx90a \
; RUN:     | %kit-mbc -S -o - \
; RUN:     | FileCheck %s --check-prefixes=CHECK,W64

; CHECK-LABEL: @f
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[PREDICATE:.+]] = call i1 @ext()
; W32-NEXT: %[[MASK32:.+]] = call i32 @llvm.amdgcn.ballot.i32(i1 %[[PREDICATE]])
; W32-NEXT: %[[MASK:.+]] = zext i32 %[[MASK32]] to i64
; W64-NEXT: %[[MASK:.+]] = call i64 @llvm.amdgcn.ballot.i64(i1 %[[PREDICATE]])
; CHECK-NEXT: br label %[[BODY:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: %[[REDUCED:.+]] = call double @__kit.reduce.warp.shuffle.1.hip.sub.f64(i64 %[[MASK]], double %[[VAL]])
; CHECK-NEXT: call void @__kit.reduce.warp.shuffle.final.1.hip.sub.f64(ptr %[[RESULT]], double %[[REDUCED]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

; CHECK-LABEL: define linkonce_odr double @__kit.reduce.warp.shuffle.1.hip.sub.f64
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; W32-NEXT: %[[MASK32:.+]] = trunc i64 %[[MASK]] to i32
; W32-NEXT: %[[ACTIVE:.+]] = call i32 @llvm.ctpop.i32(i32 %[[MASK32]])
; W32-NEXT: %[[ISFULL:.+]] = icmp eq i32 %[[ACTIVE]], 32
; W64-NEXT: %[[ACTIVE64:.+]] = call i64 @llvm.ctpop.i64(i64 %[[MASK]])
; W64-NEXT: %[[ACTIVE:.+]] = trunc i64 %[[ACTIVE64]] to i32
; W64-NEXT: %[[ISFULL:.+]] = icmp eq i32 %[[ACTIVE]], 64
; CHECK-NEXT: br i1 %[[ISFULL]], label %[[FULL:.+]], label %[[PARTIAL:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[FULL]]:
; CHECK-NEXT: %[[RESF:.+]] = call double @__kit.reduce.warp.shuffle.full.1.hip.sub.f64(double %[[VAL]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[PARTIAL:.+]]:
; CHECK-NEXT: %[[RESP:.+]] = call double @__kit.reduce.warp.shuffle.partial.1.hip.sub.f64(i64 %[[MASK]], double %[[VAL]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[RES:.+]] = phi double
; CHECK-SAME: [ %[[RESF]], %[[FULL]] ]
; CHECK-SAME: [ %[[RESP]], %[[PARTIAL]] ]
; CHECK-NEXT: ret double %[[RES]]

; CHECK-LABEL: define {{.+}} @__kit.reduce.warp.shuffle.full.1.hip.sub.f64
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[RES:.+]] = alloca double
; CHECK-NEXT: store double %[[VAL]], ptr %[[RES]]
; W32-NEXT: %[[OFF_INIT:.+]] = udiv i32 32, 2
; W64-NEXT: %[[OFF_INIT:.+]] = udiv i32 64, 2
; CHECK-NEXT: br label %[[LOOP:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LOOP]]:
; CHECK-NEXT: %[[OFF:.+]] = phi i32
; CHECK-SAME: [ %[[OFF_INIT]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[OFF_NEXT:.+]], %[[LOOP]] ]
; CHECK-NEXT: %[[V_CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[V_NGBR:.+]] = call double @__kit.hip.warp.shfl.down.f64(i64 -1, double %[[V_CURR]], i32 %[[OFF]])
; CHECK-NEXT: %[[V_CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[V_NEW:.+]] = fadd double %[[V_CURR]], %[[V_NGBR]]
; CHECK-NEXT: store double %[[V_NEW]], ptr %[[RES]]
; CHECK-NEXT: %[[OFF_NEXT]] = udiv i32 %[[OFF]], 2
; CHECK-NEXT: %[[OFF_CMP:.+]] = icmp eq i32 %[[OFF_NEXT]], 0
; CHECK-NEXT: br i1 %[[OFF_CMP]], label %[[EXIT:.+]], label %[[LOOP]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[V_RES:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: ret double %[[V_RES]]

; CHECK-LABEL: define {{.+}} @__kit.reduce.warp.shuffle.partial.1.hip.sub.f64
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[RES:.+]] = alloca double
; CHECK-NEXT: store double %[[VAL]], ptr %[[RES]]
; CHECK-NEXT: %[[LANE:.+]] = call i32 @__kit.hip.warp.lane(i32 1)
; W32-NEXT: %[[OFF_INIT:.+]] = udiv i32 32, 2
; W64-NEXT: %[[OFF_INIT:.+]] = udiv i32 64, 2
; CHECK-NEXT: br label %[[LOOP:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LOOP]]:
; CHECK-NEXT: %[[OFF:.+]] = phi i32
; CHECK-SAME: [ %[[OFF_INIT]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[OFF_NEXT:.+]], %[[LOOP]] ]
; CHECK-NEXT: %[[V_CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[V_NGBR:.+]] = call double @__kit.hip.warp.shfl.down.f64(i64 %[[MASK]], double %[[V_CURR]], i32 %[[OFF]])
; CHECK-NEXT: %[[NGBR:.+]] = add nuw i32 %[[LANE]], %[[OFF]]
; CHECK-NEXT: %[[NGBR64:.+]] = zext i32 %[[NGBR]] to i64
; CHECK-NEXT: %[[NGBRMASK:.+]] = shl i64 1, %[[NGBR64]]
; CHECK-NEXT: %[[NGBRANDMASK:.+]] = and i64 %[[NGBRMASK]], %[[MASK]]
; CHECK-NEXT: %[[ISACTIVE:.+]] = icmp ne i64 %[[NGBRANDMASK]], 0
; CHECK-NEXT: %[[V_NEXT:.+]] = select i1 %[[ISACTIVE]], double %[[V_NGBR]], double 0.000000e+00
; CHECK-NEXT: %[[V_CURR:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: %[[V_NEW:.+]] = fadd double %[[V_CURR]], %[[V_NEXT]]
; CHECK-NEXT: store double %[[V_NEW]], ptr %[[RES]]
; CHECK-NEXT: %[[OFF_NEXT]] = udiv i32 %[[OFF]], 2
; CHECK-NEXT: %[[OFF_CMP:.+]] = icmp eq i32 %[[OFF_NEXT]], 0
; CHECK-NEXT: br i1 %[[OFF_CMP]], label %[[EXIT:.+]], label %[[LOOP]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[V_RES:.+]] = load double, ptr %[[RES]]
; CHECK-NEXT: ret double %[[V_RES]]

; CHECK-LABEL: @__kit.reduce.warp.shuffle.final.1.hip.sub.f64
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: double %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[LANE:.+]] = call i32 @__kit.hip.warp.lane(i32 1)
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
entry:
  %predicate = call i1 @ext()
  %mask = call i64 @llvm.kit.gpu.warp.ballot(i32 4, i64 -1, i1 %predicate)
  br label %body

body:
  call void(i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 4, i32 10, ptr %result, double %v, i32 10, i32 4, double 0.0)
  br label %exit

exit:
  ret void
}

declare i1 @ext()

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.kernel", i32 1}
