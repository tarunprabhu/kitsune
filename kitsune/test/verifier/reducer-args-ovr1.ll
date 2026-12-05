; The number of extra arguments passed to the kit.reduce intrinsic must match
; the number of extra parameters accepted by the reducer.
;
; RUN: not opt -passes=verify %s 2>&1 | FileCheck %s
;
; CHECK: incorrect number of params in reducer 'custom'. Expected 3. Got 2

declare void @custom(ptr %dest, i8 %v)

define void @f() {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 0, ptr %r, i8 19, i32 0, i32 8, i8 127, ptr @custom, ptr null)
  ret void
}
