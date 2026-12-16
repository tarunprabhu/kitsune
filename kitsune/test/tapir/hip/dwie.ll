; Check that the embedded dead wrap intrinsic elimination pass works as
; expected.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt -passes='emb-dwie' -S \
; RUN:     | %kit-mbc -S -o - \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f0
; CHECK-NEXT: call i32 @llvm.kit.gpu.thread.id.x
; CHECK-NEXT: call ptr @llvm.kit.alloca
define void @f0() {
  %tidx = call i32 @llvm.kit.gpu.thread.id.x(i32 4)
  %buf = call ptr @llvm.kit.alloca(i32 4, i32 8, double 1.000000e+00)
  ret void
}

; CHECK-LABEL: @noret
; CHECK-NEXT: call void @llvm.kit.gpu.warp.sync
define void @noret() {
  call void @llvm.kit.gpu.warp.sync(i32 4, i64 -1)
  ret void
}

; CHECK-LABEL: @used
; CHECK-NEXT: %[[RET:.+]] = call i64 @llvm.kit.gpu.warp.ballot
; CHECK-NEXT: ret i64 %[[RET]]
define i64 @used(i1 %predicate) {
  %vote = call i64 @llvm.kit.gpu.warp.ballot(i32 4, i64 -1, i1 %predicate)
  ret i64 %vote
}

; CHECK-LABEL: @unused
; CHECK-NEXT: ret void
define void @unused(i1 %predicate) {
  %size = call i32 @llvm.kit.gpu.warp.size(i32 4)
  %vote = call i64 @llvm.kit.gpu.warp.ballot(i32 4, i64 -1, i1 %predicate)
  ret void
}
