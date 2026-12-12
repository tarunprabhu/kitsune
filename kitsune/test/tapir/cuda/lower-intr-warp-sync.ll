; Check that the @llvm.kit.warp.sync intrinsic is lowered correctly.
;
; RUN: %kit-enc %s \
; RUN:     | opt -passes='emb-lower-intrinsics' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f1
; CHECK-NEXT: call void @llvm.nvvm.bar.warp.sync(i32 -1)
; CHECK-NEXT: ret void
define void @f1() {
  call void @llvm.kit.gpu.warp.sync(i32 2, i64 -1)
  ret void
}

; CHECK-LABEL: @f2
; CHECK-SAME: i64 %[[MASK:[^)]+]]
; CHECK-NEXT: %[[MASK32:.+]] = trunc i64 %[[MASK]] to i32
; CHECK-NEXT: call void @llvm.nvvm.bar.warp.sync(i32 %[[MASK32]])
; CHECK-NEXT: ret void
define void @f2(i64 %mask) {
  call void @llvm.kit.gpu.warp.sync(i32 2, i64 %mask)
  ret void
}
