; Direct reductions of multiplication reductions are not yet implemented.
;
; RUN: not --crash opt -passes='kit-lower-intrinsics-early' -S %s 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: NOT YET IMPLEMENTED: Reduction operator not supported by AtomicRMWInst

define void @f(ptr %res, double %d) {
  call void(i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 512, i32 8, ptr %res, double %d, i32 2, i32 8, double 1.000000E+00)
  ret void
}
