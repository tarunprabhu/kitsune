; Check that the names of the outlined kernel functions are as expected. Here,
; all the loops have a tapir.loop.name attribute. This attribute should be used
; when computing the kernel function name.
;
; RUN: opt --tapir=cuda -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-DAG: define {{.+}} @__kitcuda_loop__stdin__6_3_{{[0-9]}}(
; CHECK-DAG: define {{.+}} @__kitcuda_loop_test_c_12_6_{{[0-9]}}(
; CHECK-DAG: define {{.+}} @__kitcuda_loop_test_c_15_6_{{[0-9]}}(

define void @_Z5scalePffm(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %sync, label %header, !llvm.loop !0

sync:
  sync within %sr, label %exit

exit:
  ret void
}

define void @xlate(i64 %n) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync1, label %header1, !llvm.loop !4

sync1:
  sync within %sr1, label %preheader2

preheader2:
  %sr2 = call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i64 [ 0, %preheader2 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %sync2, label %header2, !llvm.loop !5

sync2:
  sync within %sr2, label %exit

exit:
  ret void
}

!0 = distinct !{!0, !1, !2, !3, !6, !7, !8}
!1 = !{!"tapir.loop.spawn.strategy", i32 3}
!2 = !{!"tapir.loop.target", i32 2}
!3 = !{!"tapir.loop.lowering.enabled"}
!4 = distinct !{!4, !1, !2, !3, !6, !7, !9}
!5 = distinct !{!5, !1, !2, !3, !6, !7, !10}
!6 = !{!"tapir.loop.perfect.depth", i32 1}
!7 = !{!"tapir.loop.perfect.level", i32 1}
!8 = !{!"tapir.loop.name", !"<stdin>:6:3"}
!9 = !{!"tapir.loop.name", !"test.c:12:6"}
!10 = !{!"tapir.loop.name", !"test.c:15.6"}
