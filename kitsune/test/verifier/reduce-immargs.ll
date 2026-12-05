; Some arguments of the reduce intrinsic are required to be compile-time
; constants. This essentially checks that the ImmArg attribute has been
; correctly applied in the intrinsic definition.
;
; RUN: not opt -passes=verify %s 2>&1 | FileCheck %s


declare void @custom(ptr %dest, i8 %v)

; CHECK: immarg operand has non-immediate parameter
; CHECK-NEXT: i32 %op
define void @bad_op(i32 %op) {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 %op, ptr %r, i8 19, i32 0, i32 8, i8 127, ptr @custom)
  ret void
}

; CHECK: immarg operand has non-immediate parameter
; CHECK-NEXT: i32 %strategy
define void @bad_strategy(i32 %strategy) {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %r, i8 19, i32 %strategy, i32 8, i8 127, ptr @custom)
  ret void
}

; CHECK: immarg operand has non-immediate parameter
; CHECK-NEXT: %size
define void @bad_size(i32 %size) {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %r, i8 19, i32 0, i32 %size, i8 127, ptr @custom)
  ret void
}
