; The second argument to the kit.alloca intrinsic must be a compile-time
; constant. This is essentially checking that the correct ImmArg annotation is
; provided in the intrinsic definition.
;
; RUN: not opt -passes='verify' %s 2>&1 | FileCheck %s
;
; CHECK: immarg operand has non-immediate parameter

define void @f(i32 %size) {
  %ptr = call noalias ptr @llvm.kit.alloca(i32 1, i32 %size, ptr null)
  ret void
}
