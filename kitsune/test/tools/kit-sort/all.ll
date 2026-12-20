; If the --funcs option is given, and all functions are specified, it should
; work as expected.
;
; RUN: %kit-sort --funcs=ppp,f,sorted %s | FileCheck %s

; CHECK-LABEL: @ppp
; CHECK: entry:
; CHECK: header1:
; CHECK: body1:
; CHECK: header2:
; CHECK: body2:
; CHECK: header3:
; CHECK: body3:
; CHECK: latch3:
; CHECK: exit3:
; CHECK: end3:
; CHECK: latch2:
; CHECK: exit2:
; CHECK: end2:
; CHECK: latch1:
; CHECK: exit1:
define void @ppp(i64 %tc.z, i64 %tc.y, i64 %tc.x, i1 %cond) {
entry:
  br i1 %cond, label %header1, label %exit1

body1:
  br label %header2

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %body1

header2:
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %latch2 ]
  br label %body2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %tc.y
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !1

exit2:
  br label %end2

exit1:
  ret void

end2:
  br label %latch1

body3:
  br label %latch3

body2:
  br label %header3

header3:
  %i3 = phi i64 [ 0, %body2 ], [ %inc3, %latch3 ]
  br label %body3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %tc.x
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !2

end3:
  br label %latch2

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %tc.z
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !0

exit3:
  br label %end3
}

; CHECK-LABEL: @f
; CHECK: entry:
; CHECK: check:
; CHECK: if.false:
; CHECK: if.true:
; CHECK: exit:
define void @f(i1 %cond) {
entry:
  br label %check

exit:
  ret void

check:
  br i1 %cond, label %if.true, label %if.false

if.true:
  br label %exit

if.false:
  br label %exit
}

; CHECK-LABEL: @sorted
; CHECK: entry:
; CHECK: body:
; CHECK: end:
define void @sorted() {
entry:
  br label %body

body:
  br label %end

end:
  ret void
}

!0 = distinct !{!0}
!1 = distinct !{!1}
!2 = distinct !{!2}
