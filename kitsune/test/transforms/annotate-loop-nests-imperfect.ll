; The early annotator assumes that nests of tapir loops are perfect and does not
; check anything. Even if it is given obviously imperfectly nested loops, it
; will annotate them with perfect nesting levels. This is the expected behavior
; of the pass, though it is not ideal. The pass expects that the frontend will
; not have let through imperfectly nested loops.
;
; The only exception to this is when a loop at some level has a sibling at the
; same level. In this case, neither loop will be annotated. The rationale for
; this behavior is provided below:
;
;     forall (...) {           forall (...) {
;       expr;                    forall (...)
;       forall (...)               ...
;         ...                    forall (...)
;       expr;                      ...
;     }                        }
;
; Consider the loops above. In principle, we could generate GPU code from the
; loop nest on the left (we specifically mention GPU's because generating GPU
; kernels from loops is more difficult than generating CPU code). On the other
; hand, generating a GPU kernel from the loop nest on the right is extremely
; difficult and will likely never be supported.
;
; RUN: opt -passes="kit-annotate-early" -S %s | FileCheck %s

; CHECK-LABEL: @pep
; CHECK: !llvm.loop ![[PEP_J:[0-9]+]]
; CHECK: !llvm.loop ![[PEP_I:[0-9]+]]
;
; forall (i ...) {
;   expr
;   forall (j ...)
;     ;
; }
;
define void @pep(i64 %m, i64 %n) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  %0 = add i64 %m, %n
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
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !2

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

; CHECK-LABEL: @pepp
; CHECK: llvm.loop ![[PEPP_K:[0-9]+]]
; CHECK: llvm.loop ![[PEPP_J:[0-9]+]]
; CHECK: llvm.loop ![[PEPP_I:[0-9]+]]
;
; forall (i ...) {
;   expr;
;   forall (j ...) {
;     forall (k ...)
;       ...
;   }
; }
;
define void @pepp(i64 %m, i64 %n, i64 %p) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr2 = call token @llvm.syncregion.start()
  %0 = add i64 %m, %n
  br label %header2

header2:
  %i2 = phi i64 [ 0, %body1 ], [ %inc2, %latch2 ]
  detach within %sr2, label %body2, label %latch2

body2:
  %sr3 = call token @llvm.syncregion.start()
  br label %header3

header3:
  %i3 = phi i64 [0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !3

exit3:
  sync within %sr3, label %end3

end3:
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !4

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !5

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

; CHECK-LABEL: @ppep
; CHECK: llvm.loop ![[PPEP_K:[0-9]+]]
; CHECK: llvm.loop ![[PPEP_J:[0-9]+]]
; CHECK: llvm.loop ![[PPEP_I:[0-9]+]]
;
; forall (i ...) {
;   forall (j ...) {
;     forall (k ...) {
;       ...
;     }
;     expr
;   }
; }
;
define void @ppep(i64 %m, i64 %n, i64 %p) {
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
  %sr3 = call token @llvm.syncregion.start()
  br label %header3

header3:
  %i3 = phi i64 [0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !6

exit3:
  sync within %sr3, label %end3

end3:
  %0 = add i64 %m, %n
  reattach within %sr2, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %exit2, label %header2, !llvm.loop !7

exit2:
  sync within %sr2, label %end2

end2:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !8

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

; CHECK-LABEL: @psib
; CHECK: llvm.loop ![[PSIB_J1:[0-9]+]]
; CHECK: llvm.loop ![[PSIB_J2:[0-9]+]]
; CHECK: llvm.loop ![[PSIB_I:[0-9]+]]
;
; forall (i ...) {
;   forall (j1 ...)
;     ...
;   forall (j2 ...)
;     ...
; }
;
define void @psib(i64 %m, i64 %n1, i64 %n2) {
entry:
  %sr1 = call token @llvm.syncregion.start()
  br label %header1

header1:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch1 ]
  detach within %sr1, label %body1, label %latch1

body1:
  %sr21 = call token @llvm.syncregion.start()
  br label %for.j1.header

for.j1.header:
  %j1 = phi i64 [ 0, %body1 ], [ %inc21, %for.j1.latch ]
  detach within %sr21, label %for.j1.body, label %for.j1.latch

for.j1.body:
  reattach within %sr21, label %for.j1.latch

for.j1.latch:
  %inc21 = add i64 %j1, 1
  %cmp21 = icmp eq i64 %inc21, %n1
  br i1 %cmp21, label %for.j1.exit, label %for.j1.header, !llvm.loop !9

for.j1.exit:
  sync within %sr21, label %for.j1.end

for.j1.end:
  %sr22 = call token @llvm.syncregion.start()
  br label %for.j2.header

for.j2.header:
  %j2 = phi i64 [ 0, %for.j1.end ], [ %inc22, %for.j2.latch ]
  detach within %sr21, label %for.j1.body, label %for.j1.latch

for.j2.body:
  reattach within %sr22, label %for.j2.latch

for.j2.latch:
  %inc22 = add i64 %j2, 1
  %cmp22 = icmp eq i64 %inc22, %n2
  br i1 %cmp22, label %for.j2.exit, label %for.j2.header, !llvm.loop !10

for.j2.exit:
  sync within %sr22, label %reattach1

reattach1:
  reattach within %sr1, label %latch1

latch1:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %i1, %m
  br i1 %cmp1, label %exit1, label %header1, !llvm.loop !11

exit1:
  sync within %sr1, label %end1

end1:
  ret void
}

;-------------------------------------------------------------------------------
;
; CHECK-DAG: ![[D1:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 1}
; CHECK-DAG: ![[D2:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 2}
; CHECK-DAG: ![[D3:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 3}
; CHECK-DAG: ![[L1:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 1}
; CHECK-DAG: ![[L2:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 2}
; CHECK-DAG: ![[L3:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 3}
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 2}
;
; ------------------------------------------------------------------------------
;
; forall (i ...) {
;   expr;
;   forall (j ...)
;     ;
; }
;
; CHECK-DAG: ![[PEP_J]] = distinct !{![[PEP_J]], ![[TARGET]], ![[L2]], {{.+}}}
; CHECK-DAG: ![[PEP_I]] = distinct !{![[PEP_I]], ![[TARGET]], ![[L1]], ![[D2]], {{.+}}}
;
;-------------------------------------------------------------------------------
;
; forall (i ...) {
;   expr;
;   forall (j ...) {
;     forall (k ...)
;       ...
;   }
; }
;
; CHECK-DAG: ![[PEPP_K]] = distinct !{![[PEPP_K]], ![[TARGET]], ![[L3]], {{.+}}}
; CHECK-DAG: ![[PEPP_J]] = distinct !{![[PEPP_J]], ![[TARGET]], ![[L2]], {{.+}}}
; CHECK-DAG: ![[PEPP_I]] = distinct !{![[PEPP_I]], ![[TARGET]], ![[L1]], ![[D3]], {{.+}}}
;
;-------------------------------------------------------------------------------
;
; forall (i ...) {
;   forall (j ...) {
;     forall (k ...) {
;       ...
;     }
;     expr;
;   }
; }
;
; CHECK-DAG: ![[PPEP_K]] = distinct !{![[PPEP_K]], ![[TARGET]], ![[L3]], {{.+}}}
; CHECK-DAG: ![[PPEP_J]] = distinct !{![[PPEP_J]], ![[TARGET]], ![[L2]], {{.+}}}
; CHECK-DAG: ![[PPEP_I]] = distinct !{![[PPEP_I]], ![[TARGET]], ![[L1]], ![[D3]], {{.+}}}
;
;-------------------------------------------------------------------------------
;
; forall (i ...) {
;   forall (j1 ...)
;     ...
;   forall (j2 ...)
;     ...
; }
;
; CHECK-DAG: ![[PSIB_J1]] = distinct !{![[PSIB_J1]], !{{.+}}}
; CHECK-DAG: ![[PSIB_J2]] = distinct !{![[PSIB_J2]], {{.+}}}
; CHECK-DAG: ![[PSIB_I]] = distinct !{![[PSIB_I]], ![[TARGET]], ![[L1]], ![[D1]], {{.+}}}
;
;-------------------------------------------------------------------------------

!0 = !{!"tapir.loop.target", i32 2}
!1 = distinct !{!1, !0}
!2 = distinct !{!2, !0}
!3 = distinct !{!3, !0}
!4 = distinct !{!4, !0}
!5 = distinct !{!5, !0}
!6 = distinct !{!6, !0}
!7 = distinct !{!7, !0}
!8 = distinct !{!8, !0}
!9 = distinct !{!9, !0}
!10 = distinct !{!10, !0}
!11 = distinct !{!11, !0}
