; Direct reductions of custom reductions are not yet implemented.
;
; RUN: not opt -passes='kit-lower-intrinsics<early>' -S %s 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: NOT YET IMPLEMENTED: Custom reductions with the 'Direct' strategy

declare void @custom(ptr, i32)

define void @f(ptr %res, i32 %i) {
  call void(i32, i32, ptr, i32, i32, i32, i32, ...) @llvm.kit.reduce(i32 512, i32 0, ptr %res, i32 %i, i32 2, i32 4, i32 1, ptr @custom)
  ret void
}
