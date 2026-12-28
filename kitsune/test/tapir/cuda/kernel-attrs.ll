; Check that the correct attributes have been added to and removed from the
; kernel function.
;
; NOTE: We don't yet fully understand which attributes are actually needed for
; correctness or beneficial for performance. As a result the attributes on the
; kernel may change. This test should be kept up to date with the changes made
; in the cuda tapir target.
;
; RUN: opt --tapir=cuda --tapir-cuda-arch=sm_72 \
; RUN:     --tapir-cuda-features="+ptx87" \
; RUN:     -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK: define {{.*}}ptx_kernel void {{[^#]+}}
; CHECK-SAME: #[[ATTRS:[0-9]+]]
; CHECK-SAME: !kit.func ![[MD:[0-9]+]]
;
; CHECK: attributes #[[ATTRS]] = {
; CHECK-NOT: "personality"
; CHECK-NOT: "tune-cpu"
; CHECK-SAME: "target-cpu"="sm_72"
; CHECK-SAME: "target-features"="+ptx87,+sm_72"
; CHECK-SAME: "uniform-work-group-size"
;
; CHECK-DAG: ![[MD]] = distinct !{![[MD]], ![[KERNEL:[0-9+]]]}
; CHECK-DAG: ![[KERNEL]] = !{!"kit.func.kernel", i32 2}

define void @pp(i64 %m, i64 %n) {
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

!0 = distinct !{!0, !2, !3, !4, !5, !6}
!1 = distinct !{!1, !2, !3, !7}
!2 = !{!"tapir.loop.target", i32 2}
!3 = !{!"tapir.loop.spawn.strategy", i32 3}
!4 = !{!"tapir.loop.lowering.enabled"}
!5 = !{!"tapir.loop.perfect.depth", i32 2}
!6 = !{!"tapir.loop.perfect.level", i32 1}
!7 = !{!"tapir.loop.perfect.level", i32 2}
