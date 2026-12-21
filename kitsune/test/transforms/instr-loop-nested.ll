; Instrumenting tapir loops that are nested within other tapir loops is not
; supported. But instrumenting tapir loops that are within regular loops is ok.
;
; RUN: opt -passes=kit-instrument -S %s \
; RUN:     --kit-instr=timer 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK-DAG: @[[PARALLEL:.+]] = private{{.*}} constant [9 x i8] c"parallel\00"
; CHECK-DAG: @[[OUTER:.+]] = private{{.*}} constant [6 x i8] c"outer\00"
;
; CHECK-LABEL: @pp
; CHECK: %[[EPOCHPP:.+]] = call ptr @__kittimer_start(ptr @[[OUTER]], i64 0)
; CHECK: phi
; CHECK: detach
; CHECK: phi
; CHECK: detach
; CHECK: reattach
; CHECK: sync
; CHECK: reattach
; CHECK: call i64 @__kittimer_stop(ptr %[[EPOCHPP]])
; CHECK: sync
; CHECK: ret void
;
; CHECK-LABEL: @sp
; CHECK: phi
; CHECK: %[[EPOCHSP:.+]] = call ptr @__kittimer_start(ptr @[[PARALLEL]], i64 0)
; CHECK: detach
; CHECK: reattach
; CHECK: call i64 @__kittimer_stop(ptr %[[EPOCHSP]])
; CHECK: sync
; CHECK: ret void

; forall (...)
;   forall (...)
define void @pp(i64 %m, i64 %n, i64 %p) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !1

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !0

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

define void @sp(i64 %m, i64 %n, i64 %p) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  %sr2 = call token @llvm.syncregion.start()
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !6

exit2:
  sync within %sr2, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !5

exit1:
  ret void
}

!0 = distinct !{!0, !2, !3}
!1 = distinct !{!1, !2, !4}
!2 = !{!"tapir.loop.target", i32 1}
!3 = !{!"tapir.loop.name", !"outer"}
!4 = !{!"tapir.loop.name", !"inner"}
!5 = distinct !{!5}
!6 = distinct !{!6, !2, !7}
!7 = !{!"tapir.loop.name", !"parallel"}
