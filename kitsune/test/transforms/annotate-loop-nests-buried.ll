; Check that the tapir loop annotator pass correctly annotates tapir loops whose
; parent is a non-tapir loop.
;
; RUN: opt -passes="kit-annotate-early" -S %s | FileCheck %s

; CHECK-LABEL: @sspp
; CHECK: !llvm.loop ![[SSPP_L:[0-9]+]]
; CHECK: !llvm.loop ![[SSPP_K:[0-9]+]]
; CHECK: !llvm.loop ![[SSPP_J:[0-9]+]]
; CHECK: !llvm.loop ![[SSPP_I:[0-9]+]]
;
; for (i ...)
;   for (j ...)
;     forall (k ...)
;       forall (j ...)
;         ...
;
define void @sspp(i64 %m, i64 %n, i64 %p, i64 %q) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %latch2 ]
  %sr3 = call token @llvm.syncregion.start()
  br label %header3

header3:
  %i3 = phi i64 [ 0, %header2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  %sr4 = call token @llvm.syncregion.start()
  br label %header.l

header.l:
  %i4 = phi i64 [ 0, %body3 ], [ %inc.l, %latch.l ]
  detach within %sr4, label %body.l, label %latch.l

body.l:
  reattach within %sr4, label %latch.l

latch.l:
  %inc.l = add i64 %i4, 1
  %cmp.l = icmp eq i64 %inc.l, %q
  br i1 %cmp.l, label %exit.l, label %header.l, !llvm.loop !1

exit.l:
  sync within %sr4, label %end.l

end.l:
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !2

exit3:
  sync within %sr3, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %header2, !llvm.loop !3

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit, label %header1, !llvm.loop !4

exit:
  ret void
}

; CHECK-LABEL: @sspep
; CHECK: !llvm.loop ![[SSPEP_L:[0-9]+]]
; CHECK: !llvm.loop ![[SSPEP_K:[0-9]+]]
; CHECK: !llvm.loop ![[SSPEP_J:[0-9]+]]
; CHECK: !llvm.loop ![[SSPEP_I:[0-9]+]]
;
; for (i ...)
;   for (j ...)
;     forall (k ...)
;       expr
;       forall (j ...)
;         ...
;
define void @sspep(i64 %m, i64 %n, i64 %p, i64 %q) {
entry:
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  br label %header2

header2:
  %i2 = phi i64 [ 0, %header1 ], [ %inc2, %latch2 ]
  %sr3 = call token @llvm.syncregion.start()
  br label %header3

header3:
  %i3 = phi i64 [ 0, %header2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  %sr4 = call token @llvm.syncregion.start()
  call void @ext(i64 %i3)
  br label %header.l

header.l:
  %i4 = phi i64 [ 0, %body3 ], [ %inc.l, %latch.l ]
  detach within %sr4, label %body.l, label %latch.l

body.l:
  reattach within %sr4, label %latch.l

latch.l:
  %inc.l = add i64 %i4, 1
  %cmp.l = icmp eq i64 %inc.l, %q
  br i1 %cmp.l, label %exit.l, label %header.l, !llvm.loop !5

exit.l:
  sync within %sr4, label %end.l

end.l:
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !6

exit3:
  sync within %sr3, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %latch1, label %header2, !llvm.loop !7

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %end, label %header1, !llvm.loop !8

end:
  ret void
}

declare void @ext(i64)

!0 = !{!"tapir.loop.target", i32 1}
!1 = distinct !{!1, !0}
!2 = distinct !{!2, !0}
!3 = distinct !{!3}
!4 = distinct !{!4}
!5 = distinct !{!5, !0}
!6 = distinct !{!6, !0}
!7 = distinct !{!7}
!8 = distinct !{!8}

;-------------------------------------------------------------------------------
;
; CHECK-DAG: ![[D2:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 2}
; CHECK-DAG: ![[L1:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 1}
; CHECK-DAG: ![[L2:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 2}
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 1}
;
;-------------------------------------------------------------------------------
;
; for (i ...)
;   for (j ...)
;     forall (k ...)
;       forall (l ...)
;
; CHECK-DAG: ![[SSPP_I]] = distinct !{![[SSPP_I]]}
; CHECK-DAG: ![[SSPP_J]] = distinct !{![[SSPP_J]]}
; CHECK-DAG: ![[SSPP_K]] = distinct !{![[SSPP_K]], ![[TARGET]], ![[L1]], ![[D2]], {{.+}}}
; CHECK-DAG: ![[SSPP_L]] = distinct !{![[SSPP_L]], ![[TARGET]], ![[L2]], {{.+}}}
;
;-------------------------------------------------------------------------------
;
; for (i ...)
;   for (j ...)
;     forall (k ...)
;       expr
;       forall (l ...)
;         ...
;
; CHECK-DAG: ![[SSPEP_I]] = distinct !{![[SSPEP_I]]}
; CHECK-DAG: ![[SSPEP_J]] = distinct !{![[SSPEP_J]]}
; CHECK-DAG: ![[SSPEP_K]] = distinct !{![[SSPEP_K]], ![[TARGET]], ![[L1]], ![[D2]], {{.+}}}
; CHECK-DAG: ![[SSPEP_L]] = distinct !{![[SSPEP_L]], ![[TARGET]], ![[L2]], {{.+}}}
;
;-------------------------------------------------------------------------------
