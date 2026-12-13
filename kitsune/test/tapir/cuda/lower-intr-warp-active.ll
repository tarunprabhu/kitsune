; Check that the kit.gpu.warp.active intrinsic is lowered correctly.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt -passes='emb-lower-intrinsics' -S \
; RUN:         --tapir=cuda --tapir-cuda-arch=sm_80 \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f1
; CHECK-NEXT: %[[ACTIVE:.+]] = call i32 @llvm.ctpop.i32(i32 -1)
; CHECK-NEXT: ret void
define void @f1() {
  %1 = call i32 @llvm.kit.gpu.warp.active(i32 2, i64 -1)
  ret void
}

; CHECK-LABEL: @f2
; CHECK-SAME: i64 %[[MASK:[^)]+]]
; CHECK-NEXT: %[[MASK32:.+]] = trunc i64 %[[MASK]] to i32
; CHECK-NEXT: %[[ACTIVE:.+]] = call i32 @llvm.ctpop.i32(i32 %[[MASK32]])
; CHECK-NEXT: ret i32 %[[ACTIVE]]
define i32 @f2(i64 %mask) {
  %1 = call i32 @llvm.kit.gpu.warp.active(i32 2, i64 %mask)
  ret i32 %1
}
