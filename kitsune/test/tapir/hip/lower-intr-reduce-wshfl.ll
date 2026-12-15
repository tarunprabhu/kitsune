; Check that the kit.reduce intrinsic with the `GPUWarpShuffle` strategy is
; lowered correctly.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes='emb-lower-intrinsics<gpureduce>' \
; RUN:           --tapir=hip --tapir-hip-arch=gfx1103 \
; RUN:     | %kit-mbc -S -o - \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: i64 %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[PREDICATE:.+]] = call i1 @ext()
; CHECK-NEXT: %[[MASK:.+]] = call i64 @llvm.kit.gpu.warp.ballot(i32 4, i64 -1, i1 %[[PREDICATE]])
; CHECK-NEXT: br label %[[BODY:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: %[[REDUCED:.+]] = call i64 @__kit.reduce.warp.shuffle.1.hip.umax.i64(i64 %[[MASK]], i64 %[[VAL]])
; CHECK-NEXT: call void @__kit.reduce.warp.shuffle.final.1.hip.umax.i64(ptr %[[RESULT]], i64 %[[REDUCED]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

; CHECK-LABEL: define linkonce_odr i64 @__kit.reduce.warp.shuffle.1.hip.umax.i64
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: i64 %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[ACTIVE:.+]] = call i32 @llvm.kit.gpu.warp.active(i32 4, i64 %[[MASK]])
; CHECK-NEXT: %[[WARPSIZE:.+]] = call i32 @llvm.kit.gpu.warp.size(i32 4)
; CHECK-NEXT: %[[ISFULL:.+]] = icmp eq i32 %[[ACTIVE]], %[[WARPSIZE]]
; CHECK-NEXT: br i1 %[[ISFULL]], label %[[FULL:.+]], label %[[PARTIAL:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[FULL]]:
; CHECK-NEXT: %[[RESF:.+]] = call i64 @__kit.reduce.warp.shuffle.full.1.hip.umax.i64(i64 %[[VAL]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[PARTIAL:.+]]:
; CHECK-NEXT: %[[RESP:.+]] = call i64 @__kit.reduce.warp.shuffle.partial.1.hip.umax.i64(i64 %[[MASK]], i64 %[[VAL]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[RES:.+]] = phi i64
; CHECK-SAME: [ %[[RESF]], %[[FULL]] ]
; CHECK-SAME: [ %[[RESP]], %[[PARTIAL]] ]
; CHECK-NEXT: ret i64 %[[RES]]

; CHECK-LABEL: define {{.+}} @__kit.reduce.warp.shuffle.full.1.hip.umax.i64
; CHECK-SAME: i64 %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[RES:.+]] = alloca i64
; CHECK-NEXT: store i64 %[[VAL]], ptr %[[RES]]
; CHECK-NEXT: %[[WARPSIZE:.+]] = call i32 @llvm.kit.gpu.warp.size(i32 4)
; CHECK-NEXT: %[[OFF_INIT:.+]] = udiv i32 %[[WARPSIZE]], 2
; CHECK-NEXT: br label %[[LOOP:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LOOP]]:
; CHECK-NEXT: %[[OFF:.+]] = phi i32
; CHECK-SAME: [ %[[OFF_INIT]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[OFF_NEXT:.+]], %[[LOOP]] ]
; CHECK-NEXT: %[[V_CURR:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: %[[V_NGBR:.+]] = call i64 @llvm.kit.gpu.warp.shfl.down.i64(i32 4, i64 -1, i64 %[[V_CURR]], i32 %[[OFF]])
; CHECK-NEXT: %[[V_CURR:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: %[[V_NEW:.+]] = call i64 @llvm.umax.i64(i64 %[[V_CURR]], i64 %[[V_NGBR]])
; CHECK-NEXT: store i64 %[[V_NEW]], ptr %[[RES]]
; CHECK-NEXT: %[[OFF_NEXT]] = udiv i32 %[[OFF]], 2
; CHECK-NEXT: %[[OFF_CMP:.+]] = icmp eq i32 %[[OFF_NEXT]], 0
; CHECK-NEXT: br i1 %[[OFF_CMP]], label %[[EXIT:.+]], label %[[LOOP]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[V_RES:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: ret i64 %[[V_RES]]

; CHECK-LABEL: define {{.+}} @__kit.reduce.warp.shuffle.partial.1.hip.umax.i64
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: i64 %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[RES:.+]] = alloca i64
; CHECK-NEXT: store i64 %[[VAL]], ptr %[[RES]]
; CHECK-NEXT: %[[LANE:.+]] = call i32 @llvm.kit.gpu.warp.lane(i32 4, i32 1)
; CHECK-NEXT: %[[WARPSIZE:.+]] = call i32 @llvm.kit.gpu.warp.size(i32 4)
; CHECK-NEXT: %[[OFF_INIT:.+]] = udiv i32 %[[WARPSIZE]], 2
; CHECK-NEXT: br label %[[LOOP:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LOOP]]:
; CHECK-NEXT: %[[OFF:.+]] = phi i32
; CHECK-SAME: [ %[[OFF_INIT]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[OFF_NEXT:.+]], %[[LOOP]] ]
; CHECK-NEXT: %[[V_CURR:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: %[[V_NGBR:.+]] = call i64 @llvm.kit.gpu.warp.shfl.down.i64(i32 4, i64 %[[MASK]], i64 %[[V_CURR]], i32 %[[OFF]])
; CHECK-NEXT: %[[NGBR:.+]] = add nuw i32 %[[LANE]], %[[OFF]]
; CHECK-NEXT: %[[NGBR64:.+]] = zext i32 %[[NGBR]] to i64
; CHECK-NEXT: %[[NGBRMASK:.+]] = shl i64 1, %[[NGBR64]]
; CHECK-NEXT: %[[NGBRANDMASK:.+]] = and i64 %[[NGBRMASK]], %[[MASK]]
; CHECK-NEXT: %[[ISACTIVE:.+]] = icmp ne i64 %[[NGBRANDMASK]], 0
; CHECK-NEXT: %[[V_NEXT:.+]] = select i1 %[[ISACTIVE]], i64 %[[V_NGBR]], i64 0
; CHECK-NEXT: %[[V_CURR:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: %[[V_NEW:.+]] = call i64 @llvm.umax.i64(i64 %[[V_CURR]], i64 %[[V_NEXT]])
; CHECK-NEXT: store i64 %[[V_NEW]], ptr %[[RES]]
; CHECK-NEXT: %[[OFF_NEXT]] = udiv i32 %[[OFF]], 2
; CHECK-NEXT: %[[OFF_CMP:.+]] = icmp eq i32 %[[OFF_NEXT]], 0
; CHECK-NEXT: br i1 %[[OFF_CMP]], label %[[EXIT:.+]], label %[[LOOP]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[V_RES:.+]] = load i64, ptr %[[RES]]
; CHECK-NEXT: ret i64 %[[V_RES]]

; CHECK-LABEL: define linkonce_odr void @__kit.reduce.warp.shuffle.final.1.hip.umax.i64
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: i64 %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[LANE:.+]] = call i32 @llvm.kit.gpu.warp.lane(i32 4, i32 1)
; CHECK-NEXT: %[[IS0:.+]] = icmp eq i32 %[[LANE]], 0
; CHECK-NEXT: br i1 %[[IS0]], label %[[REDUCE:.+]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REDUCE]]:
; CHECK-NEXT: atomicrmw umax ptr %[[RESULT]], i64 %[[VAL]] monotonic
; CHECK-NEXT: br label %[[EXIT]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

define void @f(ptr %result, i64 %v) !kit.func !0 {
entry:
  %predicate = call i1 @ext()
  %mask = call i64 @llvm.kit.gpu.warp.ballot(i32 4, i64 -1, i1 %predicate)
  br label %body

body:
  call void(i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 4, i32 26, ptr %result, i64 %v, i32 10, i32 8, i64 0)
  br label %exit

exit:
  ret void
}

declare i1 @ext()

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.kernel", i32 1}
