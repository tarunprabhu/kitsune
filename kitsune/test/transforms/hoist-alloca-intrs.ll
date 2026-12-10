; Check that the kit-hoist-allocas pass hoists calls to kit.alloca intrinsic
; correctly.
;
; RUN: opt -passes=kit-hoist-allocas -S %s | FileCheck %s

; If all calls to the kit.alloca intrinsic are already at the start of the
; function entry block, nothing is moved. The order of the calls is also
; preserved.
;
; CHECK-LABEL: @none
; CHECK: [[ENTRY:.+]]:
; CHECK-NEXT: %[[DOUBLE:.+]] = call noalias ptr @llvm.kit.alloca.f64(i32 1, i32 8, double 0.000000e+00)
; CHECK-NEXT: %[[I16:.+]] = call noalias ptr @llvm.kit.alloca.i16(i32 512, i32 2, i16 -1)
; CHECK-NEXT: %[[I32:.+]] = call noalias ptr @llvm.kit.alloca.i32(i32 1024, i32 4, i32 0)
; CHECK-NEXT: call void @ext(ptr %[[I16]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
define void @none() {
entry:
  %1 = call noalias ptr @llvm.kit.alloca(i32 1, i32 8, double 0.0)
  %2 = call noalias ptr @llvm.kit.alloca(i32 512, i32 2, i16 -1)
  %3 = call noalias ptr @llvm.kit.alloca(i32 1024, i32 4, i32 0)
  call void @ext(ptr %2)
  br label %exit

exit:
  ret void
}

; If there are calls to kit.alloca in the entry block, they will be consolidated
; after the last alloca in the block, if one exists.
;
; CHECK-LABEL: @entry_no_alloca
; CHECK-NEXT: %first = call noalias ptr @llvm.kit.alloca.f64(i32 1, i32 8, double 0.000000e+00)
; CHECK-NEXT: %second = call noalias ptr @llvm.kit.alloca.i16(i32 512, i32 2, i16 -1)
; CHECK-NEXT: %third = call noalias ptr @llvm.kit.alloca.i32(i32 1024, i32 4, i32 0)
; CHECK-NEXT: call void @ext(ptr %second)
; CHECK-NEXT: br label %[[EXIT:.+]]
define void @entry_no_alloca() {
  %first = call noalias ptr @llvm.kit.alloca(i32 1, i32 8, double 0.0)
  %second = call noalias ptr @llvm.kit.alloca(i32 512, i32 2, i16 -1)
  call void @ext(ptr %second)
  %third = call noalias ptr @llvm.kit.alloca(i32 1024, i32 4, i32 0)
  br label %exit

exit:
  ret void
}

; If there are calls to kit.alloca in the entry block, they will be consolidated
; after the last alloca in the block, if one exists.
;
; CHECK-LABEL: @entry_allocas
; CHECK-NEXT: %slot = alloca ptr
; CHECK-NEXT: %first = call noalias ptr @llvm.kit.alloca.f64(i32 1, i32 8, double 0.000000e+00)
; CHECK-NEXT: %second = call noalias ptr @llvm.kit.alloca.i16(i32 512, i32 2, i16 -1)
; CHECK-NEXT: %third = call noalias ptr @llvm.kit.alloca.i32(i32 1024, i32 4, i32 0)
; CHECK-NEXT: call void @ext(ptr %second)
; CHECK-NEXT: br label %[[EXIT:.+]]
define void @entry_allocas() {
  %slot = alloca ptr
  %first = call noalias ptr @llvm.kit.alloca(i32 1, i32 8, double 0.0)
  %second = call noalias ptr @llvm.kit.alloca(i32 512, i32 2, i16 -1)
  call void @ext(ptr %second)
  %third = call noalias ptr @llvm.kit.alloca(i32 1024, i32 4, i32 0)
  br label %exit

exit:
  ret void
}

; Any calls to kit.alloca in non-entry blocks, are moved before the first
; non-alloca in the entry block. Their relative order and names should be
; preserved.
;
; CHECK-LABEL: @move
; CHECK-NEXT: %existing = alloca i32
; CHECK-NEXT: %move1 = call noalias ptr @llvm.kit.alloca.i8(i32 1, i32 1, i8 1)
; CHECK-NEXT: %move2 = call noalias ptr @llvm.kit.alloca.f32(i32 512, i32 4, float 0.000000e+00)
; CHECK-NEXT: br label %[[BB1:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BB1]]:
; CHECK-NEXT: call void @ext2(ptr %move1)
; CHECK-NEXT: br label %[[BB2:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BB2]]:
; CHECK-NEXT: call void @ext2(ptr %move1)
; CHECK-NEXT: call void @ext1(ptr %move2)
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
define void @move() {
   %existing = alloca i32
   br label %bb1

bb1:
  %move1 = call noalias ptr @llvm.kit.alloca(i32 1, i32 1, i8 1)
  call void @ext2(ptr %move1)
  br label %bb2

bb2:
  %move2 = call noalias ptr @llvm.kit.alloca(i32 512, i32 4, float 0.0)
  call void @ext2(ptr %move1)
  call void @ext1(ptr %move2)
  br label %exit

exit:
  ret void
}

; Calls to kit.alloca inside loops will also be moved.
;
; CHECK-LABEL: @in_loop
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %from_loop = call noalias ptr @llvm.kit.alloca.f64(i32 1, i32 8, double 0.000000e+00)
; CHECK-NEXT: br label %[[LOOP:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LOOP]]:
; CHECK-NEXT: %[[IV:.+]] = phi i64
; CHECK-SAME: [ 0, %[[ENTRY]] ]
; CHECK-SAME: [ %[[INC:.+]], %[[LOOP]] ]
; CHECK-NEXT: %[[INC]] = add i64 %[[IV]], 1
; CHECK-NEXT: %[[CMP:.+]] = icmp eq i64 %[[INC]], %[[N]]
; CHECK-NEXT: br i1 %[[CMP]], label %[[EXIT:.+]], label %[[LOOP]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
define void @in_loop(i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %from_loop = call noalias ptr @llvm.kit.alloca(i32 1, i32 8, double 0.0)
  %inc = add i64 %iv, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

; If any calls to kit.alloca have operands that are instructions, they are not
; moved at all.
;
; CHECK-LABEL: @dependent
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[CST:.+]] = zext i32 %[[N]] to i64
; CHECK-NEXT: call noalias ptr @llvm.kit.alloca.i64(i32 1, i32 8, i64 %[[CST]])
; CHECK-NEXT: br label %[[EXIT:.+]]
define void @dependent(i32 %n) {
entry:
  %1 = zext i32 %n to i64
  %2 = call noalias ptr @llvm.kit.alloca(i32 1, i32 8, i64 %1)
  br label %exit

exit:
  ret void
}

declare void @ext(ptr)
declare void @ext1(ptr)
declare void @ext2(ptr)

!0 = distinct !{!0}
