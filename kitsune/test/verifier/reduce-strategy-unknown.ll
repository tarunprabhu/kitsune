; The reduce strategy must be known.
;
; RUN: not opt -passes=verify %s 2>&1 | FileCheck %s

; CHECK: unknown reduction strategy 'i32 -1'
define void @f1() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %r, i8 19, i32 -1, i32 8, i8 127)
  ret void
}

; CHECK: unknown reduction strategy 'i32 3'
define void @f2() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 5, ptr %r, i8 19, i32 3, i32 8, i8 127)
  ret void
}
