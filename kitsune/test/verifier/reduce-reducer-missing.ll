; Calls with the custom reduce operator must provide a reducer.
;
; RUN: not opt -passes=verify %s 2>&1 | FileCheck %s

; CHECK: missing reducer in custom reduction
define void @f() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 0, ptr %r, i8 19, i32 0, i32 -1, i8 0)
  ret void
}
