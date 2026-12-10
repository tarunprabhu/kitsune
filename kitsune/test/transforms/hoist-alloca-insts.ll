; Check that the kit-hoist-allocas pass hoists alloca instructions correctly.
;
; RUN: opt -passes=kit-hoist-allocas -S %s | FileCheck %s

; If all allocas are already at the start of the function entry block, nothing
; is moved. The order of the allocas is also preserved.
;
; CHECK-LABEL: @none
; CHECK: [[ENTRY:.+]]:
; CHECK-NEXT: %[[I32:.+]] = alloca i32
; CHECK-NEXT: %[[DOUBLE:.+]] = alloca double
; CHECK-NEXT: %[[PTR:.+]] = alloca ptr, i32 11
; CHECK-NEXT: call void @ext(ptr %[[DOUBLE]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
define void @none() {
entry:
  %1 = alloca i32
  %2 = alloca double
  %3 = alloca ptr, i32 11
  call void @ext(ptr %2)
  br label %exit

exit:
  ret void
}

; If alloca instructions are present in the entry block after the first
; non-alloca, they will be moved to the start of the block. Their relative order
; and names are preserved.
;
; CHECK-LABEL: @entry_no_alloca
; CHECK-NEXT: %first = alloca double, i64 4
; CHECK-NEXT: %second = alloca i16
; CHECK-NEXT: %third = alloca i32
; CHECK-NEXT: %fourth = alloca ptr,{{.*}} addrspace(1)
; CHECK-NEXT: %fifth = alloca [77 x i8]
; CHECK-NEXT: call void @ext(ptr %second)
; CHECK-NEXT: br label %[[EXIT:.+]]
define void @entry_no_alloca() {
  %first = alloca double, i64 4
  %second = alloca i16
  call void @ext(ptr %second)
  %third = alloca i32
  %fourth = alloca ptr, addrspace(1)
  %fifth = alloca [77 x i8]
  br label %exit

exit:
  ret void
}

; Alloca instructions in other blocks in the function are moved before the first
; non-alloca in the entry block.
;
; CHECK-LABEL: @move
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: %existing = alloca i32
; CHECK-NEXT: %move1 = alloca i8
; CHECK-NEXT: %move2 = alloca float, i32 %[[N]]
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
define void @move(i32 %n) {
   %existing = alloca i32
   br label %bb1

bb1:
  %move1 = alloca i8
  call void @ext2(ptr %move1)
  br label %bb2

bb2:
  %move2 = alloca float, i32 %n
  call void @ext2(ptr %move1)
  call void @ext1(ptr %move2)
  br label %exit

exit:
  ret void
}

; Alloca instructions will be moved out of loops
;
; CHECK-LABEL: @in_loop
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %from_loop = alloca double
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
  %from_loop = alloca double
  %inc = add i64 %iv, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

; If any operands of the alloca instruction are themselves instructions, the
; alloca will not be hoisted.
;
; CHECK-LABEL: @dependent
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[CST:.+]] = zext i32 %[[N]] to i64
; CHECK-NEXT: alloca i32, i64 %[[CST]]
; CHECK-NEXT: br label %[[EXIT:.+]]
define void @dependent(i32 %n) {
entry:
  %1 = zext i32 %n to i64
  %2 = alloca i32, i64 %1
  br label %exit

exit:
  ret void
}

declare void @ext(ptr)
declare void @ext1(ptr)
declare void @ext2(ptr)

!0 = distinct !{!0}
