; A test consisting of some nested loops. This is mainly checking that the
; ordering produced is somewhat "reasonable". This is *not* a particularly
; complex set of loops.
;
; RUN: %kit-sort %s | FileCheck %s

; CHECK-LABEL: @f
; CHECK: entry:
; CHECK: header1:
; CHECK: body1:
; CHECK: header21:
; CHECK: body21:
; CHECK: latch21:
; CHECK: exit21:
; CHECK: header22:
; CHECK: body22:
; CHECK: latch22:
; CHECK: latch1:
; CHECK: end:
define void @f(i64 %m, i64 %n) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %body1

end:
  ret void

body1:
  br label %header21

header21:
  %j1 = phi i64 [ 0, %header1 ], [ %inc21, %latch21 ]
  br label %body21

exit21:
  br label %header22

body21:
  br label %latch21

header22:
  %j2 = phi i64 [ 0, %exit21 ], [ %inc22, %latch22 ]
  br label %body22

latch21:
  %inc21 = add i64 %j1, 1
  %cmp21 = icmp eq i64 %inc21, %n
  br i1 %cmp21, label %exit21, label %header21, !llvm.loop !1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %end, label %header1, !llvm.loop !0

latch22:
  %inc22 = add i64 %j2, 1
  %cmp22 = icmp eq i64 %inc22, %n
  br i1 %cmp22, label %latch1, label %header22, !llvm.loop !2

body22:
  br label %latch22
}

!0 = distinct !{!0}
!1 = distinct !{!1}
!2 = distinct !{!2}
