; Check that the @llvm.kit.warp.ballot intrinsic is lowered correctly.
;
; RUN: %kit-enc %s \
; RUN:     | opt -passes='emb-lower-intrinsics' \
; RUN:           --tapir=cuda --tapir-cuda-arch=sm_80 \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f1
; CHECK-SAME: i1 %[[PREDICATE:[^)]+]]
; CHECK-NEXT: %[[R32:.+]] = call i32 @llvm.nvvm.vote.ballot.sync(i32 -1, i1 %[[PREDICATE]])
; CHECK-NEXT: %[[R64:.+]] = zext i32 %[[R32]] to i64
; CHECK-NEXT: ret void
define void @f1(i1 %predicate) {
  %1 = call i64 @llvm.kit.gpu.warp.ballot(i32 2, i64 -1, i1 %predicate)
  ret void
}

; CHECK-LABEL: @f2
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: i1 %[[PREDICATE:[^)]+]]
; CHECK-NEXT: %[[MASK32:.+]] = trunc i64 %[[MASK]] to i32
; CHECK-NEXT: %[[R32:.+]] = call i32 @llvm.nvvm.vote.ballot.sync(i32 %[[MASK32]], i1 %[[PREDICATE]])
; CHECK-NEXT: %[[R64:.+]] = zext i32 %[[R32]] to i64
; CHECK-NEXT: ret i64 %[[R64]]
define i64 @f2(i64 %mask, i1 %predicate) {
  %1 = call i64 @llvm.kit.gpu.warp.ballot(i32 2, i64 %mask, i1 %predicate)
  ret i64 %1
}
