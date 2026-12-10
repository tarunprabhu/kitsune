; Check that the emb-hoist-allocas pass works as expected. This pass and the
; kit-hoist-allocas pass share almost all of the implementation, so we only
; test the mixed case. More extensive testing of this pass is performed in
; `kitsune/test/transforms`.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes=emb-hoist-allocas \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s

; CHECK-LABEL: @f
; CHECK-SAME: %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %slot = alloca i32
; CHECK-NEXT: %inst1 = alloca double, i64 19
; CHECK-NEXT: %inst2 = alloca ptr
; CHECK-NEXT: %intr1 = call noalias ptr @llvm.kit.alloca.f32(i32 2, i32 4, float 1.000000e+00)
; CHECK-NEXT: %intr2 = call noalias ptr @llvm.kit.alloca.i8(i32 2, i32 1, i8 -1)
; CHECK-NEXT: call void @ext(ptr %slot)
; CHECK-NEXT: call void @ext(ptr %inst1)
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK-NEXT: %[[I:.+]] = phi i32
; CHECK-NEXT: call void @ext(ptr %intr2)
; CHECK-NEXT: store ptr null, ptr %inst2
; CHECK-NEXT: add
; CHECK-NEXT: %[[CMP:.+]] = icmp
; CHECK-NEXT: br i1 %[[CMP]], label %[[EXIT:.+]], label %[[HEADER]]
; CHECK-SAME: !llvm.loop ![[LOOP:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT ret void
define void @f(i32 %n) {
entry:
  %slot = alloca i32
  call void @ext(ptr %slot)
  %intr1 = call noalias ptr @llvm.kit.alloca.f32(i32 2, i32 4, float 1.000000e+00)
  %inst1 = alloca double, i64 19
  call void @ext(ptr %inst1)
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next, %header ]
  %intr2 = call noalias ptr @llvm.kit.alloca.i8(i32 2, i32 1, i8 -1)
  call void @ext(ptr %intr2)
  %inst2 = alloca ptr
  store ptr null, ptr %inst2
  %next = add i32 %i, 1
  %cmp = icmp eq i32 %next, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  call void @ext(ptr %inst2)
  ret void
}

declare void @ext(ptr)

!0 = distinct !{!0}
