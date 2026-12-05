; The element size in a reduce call must be a positive integer.
;
; RUN: not opt -passes=verify %s 2>&1 | FileCheck %s

; CHECK: invalid element size in reduction 'i32 -1'
define void @f1() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %r, i8 19, i32 0, i32 -1, i8 127)
  ret void
}

; CHECK: invalid element size in reduction 'i32 0'
define void @f2() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %r, i8 19, i32 0, i32 0, i8 127)
  ret void
}
