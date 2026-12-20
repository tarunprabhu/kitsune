; Check that the kit-verify-prelower pass does not produce any output when
; there are no tapir loops in the module.
;
; RUN: opt -passes='kit-verify-prelower' %s -disable-output 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

define void @sss(i64 %m, i64 %n, i64 %p) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %latch2 ]
  br label %header3

header3:
  %i3 = phi i64 [ 0, %header2 ], [ %inc3, %header3 ]
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %latch2, label %header3, !llvm.loop !0

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %header2, !llvm.loop !1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit, label %header1, !llvm.loop !2

exit:
  ret void
}

!0 = !{!0}
!1 = !{!1}
!2 = !{!2}
