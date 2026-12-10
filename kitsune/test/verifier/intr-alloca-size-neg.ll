; The size argument of the kit.alloca intrinsic must be positive.
;
; RUN: not opt -passes='verify' %s 2>&1 | FileCheck %s
;
; CHECK: invalid size of alloca '-1' in call 'ptr'

define void @f() {
  %ptr = call ptr @llvm.kit.alloca(i32 1, i32 -1, ptr null)
  ret void
}
