; Check that the @llvm.kit.warp.sync intrinsic is lowered correctly.
;
; RUN: %kit-enc %s \
; RUN:     | opt -passes='emb-lower-intrinsics' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f1
; CHECK-NEXT: fence syncscope("wavefront") release
; CHECK-NEXT: call void @llvm.amdgcn.wave.barrier()
; CHECK-NEXT: fence syncscope("wavefront") acquire
; CHECK-NEXT: ret void
define void @f1() {
  call void @llvm.kit.gpu.warp.sync(i32 4, i64 -1)
  ret void
}

; CHECK-LABEL: @f2
; CHECK-SAME: i64 %[[MASK:[^)]+]]
; CHECK-NEXT: fence syncscope("wavefront") release
; CHECK-NEXT: call void @llvm.amdgcn.wave.barrier()
; CHECK-NEXT: fence syncscope("wavefront") acquire
; CHECK-NEXT: ret void
define void @f2(i64 %mask) {
  call void @llvm.kit.gpu.warp.sync(i32 4, i64 %mask)
  ret void
}
