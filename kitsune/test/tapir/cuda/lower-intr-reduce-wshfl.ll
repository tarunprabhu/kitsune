; Check that the kit.reduce intrinsic with the `GPUWarpShuffle` strategy is
; lowered correctly.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt -passes='emb-lower-intrinsics<gpureduce>' \
; RUN:           --tapir=cuda --tapir-cuda-arch=sm_80 \
; RUN:     | %kit-mbc -S -o - \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: float %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[PREDICATE:.+]] = call i1 @ext()
; CHECK-NEXT: %[[MASK:.+]] = call i64 @llvm.kit.gpu.warp.ballot(i32 2, i64 -1, i1 %[[PREDICATE]])
; CHECK-NEXT: br label %[[BODY:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: %[[REDUCED:.+]] = call float @__kit.reduce.warp.shuffle.1.cuda.add.f32(i64 %[[MASK]], float %[[VAL]])
; CHECK-NEXT: call void @__kit.reduce.warp.shuffle.final.1.cuda.add.f32(ptr %[[RESULT]], float %[[REDUCED]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

; CHECK-LABEL: define linkonce_odr float @__kit.reduce.warp.shuffle.1.cuda.add.f32
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: float %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[ACTIVE:.+]] = call i32 @llvm.kit.gpu.warp.active(i32 2, i64 %[[MASK]])
; CHECK-NEXT: %[[WARPSIZE:.+]] = call i32 @llvm.kit.gpu.warp.size(i32 2)
; CHECK-NEXT: %[[ISFULL:.+]] = icmp eq i32 %[[ACTIVE]], %[[WARPSIZE]]
; CHECK-NEXT: br i1 %[[ISFULL]], label %[[FULL:.+]], label %[[PARTIAL:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[FULL]]:
; CHECK-NEXT: %[[RESF:.+]] = call float @__kit.reduce.warp.shuffle.full.1.cuda.add.f32(float %[[VAL]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[PARTIAL:.+]]:
; CHECK-NEXT: %[[RESP:.+]] = call float @__kit.reduce.warp.shuffle.partial.1.cuda.add.f32(i64 %[[MASK]], float %[[VAL]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[RES:.+]] = phi float
; CHECK-SAME: [ %[[RESF]], %[[FULL]] ]
; CHECK-SAME: [ %[[RESP]], %[[PARTIAL]] ]
; CHECK-NEXT: ret float %[[RES]]

; CHECK-LABEL: define {{.+}} @__kit.reduce.warp.shuffle.full.1.cuda.add.f32
; CHECK-SAME: float %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[RES:.+]] = alloca float
; CHECK-NEXT: store float %[[VAL]], ptr %[[RES]]
; CHECK-NEXT: %[[WARPSIZE:.+]] = call i32 @llvm.kit.gpu.warp.size(i32 2)
; CHECK-NEXT: %[[OFF_INIT:.+]] = udiv i32 %[[WARPSIZE]], 2
; CHECK-NEXT: br label %[[LOOP:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LOOP]]:
; CHECK-NEXT: %[[OFF:.+]] = phi i32
; CHECK-SAME: [ %[[OFF_INIT]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[OFF_NEXT:.+]], %[[LOOP]] ]
; CHECK-NEXT: %[[V_CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[V_NGBR:.+]] = call float @llvm.kit.gpu.warp.shfl.down.f32(i32 2, i64 -1, float %[[V_CURR]], i32 %[[OFF]])
; CHECK-NEXT: %[[V_CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[V_NEW:.+]] = fadd float %[[V_CURR]], %[[V_NGBR]]
; CHECK-NEXT: store float %[[V_NEW]], ptr %[[RES]]
; CHECK-NEXT: %[[OFF_NEXT]] = udiv i32 %[[OFF]], 2
; CHECK-NEXT: %[[OFF_CMP:.+]] = icmp eq i32 %[[OFF_NEXT]], 0
; CHECK-NEXT: br i1 %[[OFF_CMP]], label %[[EXIT:.+]], label %[[LOOP]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[V_RES:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: ret float %[[V_RES]]

; CHECK-LABEL: define {{.+}} @__kit.reduce.warp.shuffle.partial.1.cuda.add.f32
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: float %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[RES:.+]] = alloca float
; CHECK-NEXT: store float %[[VAL]], ptr %[[RES]]
; CHECK-NEXT: %[[LANE:.+]] = call i32 @llvm.kit.gpu.warp.lane(i32 2, i32 1)
; CHECK-NEXT: %[[WARPSIZE:.+]] = call i32 @llvm.kit.gpu.warp.size(i32 2)
; CHECK-NEXT: %[[OFF_INIT:.+]] = udiv i32 %[[WARPSIZE]], 2
; CHECK-NEXT: br label %[[LOOP:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LOOP]]:
; CHECK-NEXT: %[[OFF:.+]] = phi i32
; CHECK-SAME: [ %[[OFF_INIT]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[OFF_NEXT:.+]], %[[LOOP]] ]
; CHECK-NEXT: %[[V_CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[V_NGBR:.+]] = call float @llvm.kit.gpu.warp.shfl.down.f32(i32 2, i64 %[[MASK]], float %[[V_CURR]], i32 %[[OFF]])
; CHECK-NEXT: %[[NGBR:.+]] = add nuw i32 %[[LANE]], %[[OFF]]
; CHECK-NEXT: %[[NGBR64:.+]] = zext i32 %[[NGBR]] to i64
; CHECK-NEXT: %[[NGBRMASK:.+]] = shl i64 1, %[[NGBR64]]
; CHECK-NEXT: %[[NGBRANDMASK:.+]] = and i64 %[[NGBRMASK]], %[[MASK]]
; CHECK-NEXT: %[[ISACTIVE:.+]] = icmp ne i64 %[[NGBRANDMASK]], 0
; CHECK-NEXT: %[[V_NEXT:.+]] = select i1 %[[ISACTIVE]], float %[[V_NGBR]], float 0
; CHECK-NEXT: %[[V_CURR:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: %[[V_NEW:.+]] = fadd float %[[V_CURR]], %[[V_NEXT]]
; CHECK-NEXT: store float %[[V_NEW]], ptr %[[RES]]
; CHECK-NEXT: %[[OFF_NEXT]] = udiv i32 %[[OFF]], 2
; CHECK-NEXT: %[[OFF_CMP:.+]] = icmp eq i32 %[[OFF_NEXT]], 0
; CHECK-NEXT: br i1 %[[OFF_CMP]], label %[[EXIT:.+]], label %[[LOOP]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[V_RES:.+]] = load float, ptr %[[RES]]
; CHECK-NEXT: ret float %[[V_RES]]

; CHECK-LABEL: @__kit.reduce.warp.shuffle.final.1.cuda.add.f32
; CHECK-SAME: ptr %[[RESULT:[^,]+]]
; CHECK-SAME: float %[[VAL:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[LANE:.+]] = call i32 @llvm.kit.gpu.warp.lane(i32 2, i32 1)
; CHECK-NEXT: %[[IS0:.+]] = icmp eq i32 %[[LANE]], 0
; CHECK-NEXT: br i1 %[[IS0]], label %[[REDUCE:.+]], label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REDUCE]]:
; CHECK-NEXT: atomicrmw fadd ptr %[[RESULT]], float %[[VAL]] monotonic
; CHECK-NEXT: br label %[[EXIT]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void

define void @f(ptr %result, float %v) !kit.func !0 {
entry:
  %predicate = call i1 @ext()
  %mask = call i64 @llvm.kit.gpu.warp.ballot(i32 2, i64 -1, i1 %predicate)
  br label %body

body:
  call void(i32, i32, ptr, float, i32, i32, float, ...) @llvm.kit.reduce(i32 2, i32 6, ptr %result, float %v, i32 10, i32 4, float 0.0)
  br label %exit

exit:
  ret void
}

declare i1 @ext()

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.kernel", i32 1}
