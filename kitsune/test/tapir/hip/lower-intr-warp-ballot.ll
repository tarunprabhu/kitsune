; Check that the @llvm.kit.warp.ballot intrinsic is lowered correctly.
;
; RUN: %kit-enc %s \
; RUN:     | opt -passes='emb-lower-intrinsics' \
; RUN:           --tapir=hip --tapir-hip-arch=gfx1103 \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s --check-prefixes=CHECK,W32
;
; RUN: %kit-enc %s \
; RUN:     | opt -passes='emb-lower-intrinsics' \
; RUN:           --tapir=hip --tapir-hip-arch=gfx90a \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s --check-prefixes=CHECK,W64

; CHECK-LABEL: @f1
; CHECK-SAME: i1 %[[PREDICATE:[^)]+]]
; W32-NEXT: %[[R32:.+]] = call i32 @llvm.amdgcn.ballot.i32(i1 %[[PREDICATE]])
; W32-NEXT: %[[R64:.+]] = zext i32 %[[R32]] to i64
; W64-NEXT: %[[R64:.+]] = call i64 @llvm.amdgcn.ballot.i64(i1 %[[PREDICATE]])
; CHECK-NEXT: ret void
define void @f1(i1 %predicate) {
  %1 = call i64 @llvm.kit.gpu.warp.ballot(i32 4, i64 -1, i1 %predicate)
  ret void
}

; CHECK-LABEL: @f2
; CHECK-SAME: i64 %[[MASK:[^,]+]]
; CHECK-SAME: i1 %[[PREDICATE:[^)]+]]
; W32-NEXT: %[[R32:.+]] = call i32 @llvm.amdgcn.ballot.i32(i1 %[[PREDICATE]])
; W32-NEXT: %[[R64:.+]] = zext i32 %[[R32]] to i64
; W64-NEXT: %[[R64:.+]] = call i64 @llvm.amdgcn.ballot.i64(i1 %[[PREDICATE]])
; CHECK-NEXT: ret i64 %[[R64]]
define i64 @f2(i64 %mask, i1 %predicate) {
  %1 = call i64 @llvm.kit.gpu.warp.ballot(i32 4, i64 %mask, i1 %predicate)
  ret i64 %1
}
