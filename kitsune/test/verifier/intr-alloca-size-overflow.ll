; The size argument passed to a call to the kit.alloca intrinsic must be
; consistent with the size of the initializer.
;
; RUN: not opt -passes='verify' %s 2>&1 | FileCheck %s
;
; CHECK: mismatch in alloca and initializer size in call 'ptr'

; Here, the type of the initializer has size 8 bytes, while the created alloca
; has size == 4.
define void @f() {
  %ptr = call noalias ptr @llvm.kit.alloca(i32 1, i32 4, i64 11)
  ret void
}
