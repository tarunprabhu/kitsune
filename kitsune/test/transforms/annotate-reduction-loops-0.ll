; Check that the kit-annotate-early pass does not add the tapir.loop.reduction
; attribute to non-tapir loops.
;
; RUN: opt -passes="kit-annotate-early" -S %s \
; RUN:     | FileCheck %s
;
; CHECK-NOT: "tapir.loop.reduction"

define void @noacc(i64 %n) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %for.j

for.j:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %for.j ]
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %for.j, !llvm.loop !2

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !1

exit1:
  ret void
}

define void @acc(i64 %n) {
entry:
  %result = alloca i64
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %for.j

for.j:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %for.j ]
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1, i32 1, ptr %result, i64 %i2, i32 0, i32 8, i64 0)
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %for.j, !llvm.loop !4

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !3

exit1:
  ret void
}

!1 = distinct !{!1}
!2 = distinct !{!2}
!3 = distinct !{!3}
!4 = distinct !{!4}
