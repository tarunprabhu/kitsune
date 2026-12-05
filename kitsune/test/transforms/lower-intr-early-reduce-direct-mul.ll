; Direct reductions of multiplication reductions are not yet implemented.
;
; RUN: not --crash opt -passes='kit-lower-intrinsics-early' -S %s 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: NOT YET IMPLEMENTED: Reduction operator not supported by AtomicRMWInst

define void @f(ptr %res, i32 %i) {
  call void(i32, i32, ptr, i32, i32, i32, i32, ...) @llvm.kit.reduce(i32 512, i32 7, ptr %res, i32 %i, i32 2, i32 4, i32 1)
  ret void
}
