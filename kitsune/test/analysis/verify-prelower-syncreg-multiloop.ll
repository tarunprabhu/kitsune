; Multiple loops in a syncregion are allowed prior to lowering. This is because
; task-simplify will have run earlier in the pipeline and may have merged the
; syncregions.
;
; RUN: opt -passes='kit-verify-prelower' %s -disable-output 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

define void @f1(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr, label %body1, label %latch1

body1:
  reattach within %sr, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !3

exit1:
  sync within %sr, label %ph2

ph2:
  br label %header2

header2:
  %i2 = phi i64 [ 0, %ph2 ], [ %inc2, %latch2 ]
  detach within %sr, label %body2, label %latch2

body2:
  reattach within %sr, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !5

exit2:
  sync within %sr, label %exit

exit:
  ret void
}

!0 = !{!"tapir.loop.target", i32 1024}
!1 = !{!"tapir.loop.perfect.level", i32 1}
!2 = !{!"tapir.loop.perfect.depth", i32 1}
!3 = distinct !{!3, !0, !1, !2, !4}
!4 = !{!"loop.name", !"f1.loop"}
!5 = distinct !{!5, !0, !1, !2, !6}
!6 = !{!"loop.name", !"f1.loop2"}
