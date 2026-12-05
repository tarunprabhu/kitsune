; A custom reducer does not have to be a known function.
;
; RUN: opt -passes=verify -disable-output %s 2>&1 \
; RUN:     | FileCheck %s --allow-empty

; CHECK-NOT: {{^.+$}}
define void @f(ptr %reducer) {
  %r = alloca i64
  call void(i32, i32, ptr, i8, i32, i32, i8, ...) @llvm.kit.reduce(i32 1, i32 0, ptr %r, i8 19, i32 0, i32 1, i8 0, ptr %reducer)
  ret void
}
