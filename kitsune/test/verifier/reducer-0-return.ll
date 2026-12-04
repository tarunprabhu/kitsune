; Check that the correct error is emitted if a reducer returns a value.
;
; RUN: not opt -passes=verify %s 2>&1 | FileCheck %s
;
; CHECK: reducer 'sum' must return void

declare ptr @sum(ptr %dest, i8 %v)

define void @f() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce.i32.ptr.(i32 1, i32 0, ptr %r, i8 19, i32 0, i32 4, i8 127, ptr @sum)
  ret void
}
