; Builtin reduce operators must not provide a reducer function.
;
; RUN: not opt -passes=verify %s 2>&1 | FileCheck %s

declare void @sum(ptr, i8)

; CHECK: invalid element size in reduction 'i32 -1'
define void @f() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %r, i8 19, i32 0, i32 -1, i8 0, ptr @sum)
  ret void
}
