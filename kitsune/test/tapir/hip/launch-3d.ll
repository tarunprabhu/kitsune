; Check that a launch call and a global containing device code are present in
; the host and that the arguments to the launch call are as expected when
; lowering a tapir loop nest of depth 3.
;
; RUN: opt --tapir=hip -passes='kit-loop-spawning' -S %s \
; RUN:     | FileCheck %s
;
; CHECK-DAG: @[[DC:.+]] = constant {{.+}} !kit.gv ![[MDDC:[0-9]+]]
; CHECK-DAG: @[[G_KNAME:.+]] = private unnamed_addr constant [{{[0-9]+}} x i8] c"[[KNAME:.+]]\00"
; CHECK-DAG: @[[G_KERNEL_PROPS:.+]] = private unnamed_addr constant {{.+}} zeroinitializer, !kit.gv ![[MDKP:[0-9]+]]
;
; CHECK-LABEL: @ppp
; CHECK-SAME: i64 {{[^%]*}}%[[M:[^,]+]]
; CHECK-SAME: i64 {{[^%]*}}%[[N:[^,]+]]
; CHECK-SAME: i64 {{[^%]*}}%[[P:[^)]+]]
;
; CHECK: %[[STREAM:.+]] = {{.*}}call {{.+}} @llvm.kit.gpu.stream.new(i32 4)
; CHECK-NOT: {{.*}}call {{.+}} @llvm.kit.async.gpu.prefetch.htod
;
; CHECK: %{{[0-9]+}} = {{.*}}call {{.+}} @llvm.kit.async.gpu.kernel.launch(
; CHECK-SAME: i32 4,
; CHECK-SAME: ptr {{.*}}@[[DC]],
; CHECK-SAME: ptr {{.*}}@[[G_KNAME]],
; CHECK-SAME: i64 %[[M]],
; CHECK-SAME: i64 %[[N]],
; CHECK-SAME: i64 %[[P]],
; CHECK-SAME: i32 0,
; CHECK-SAME: ptr {{.*}}@[[G_KERNEL_PROPS]],
; CHECK-SAME: ptr %[[STREAM]],
; CHECK-SAME: i64 0,
; CHECK-SAME: i64 %[[M]],
; CHECK-SAME: i64 0,
; CHECK-SAME: i64 %[[N]],
; CHECK-SAME: i64 0,
; CHECK-SAME: i64 %[[P]],
; CHECK-SAME: i64 %[[N]])
;
; By default, we always enter a sync immediately after the launch. A later
; optimization pass may (re)move this if appropriate
;
; CHECK: call {{.+}} @llvm.kit.gpu.stream.sync(i32 4, ptr %[[STREAM]])
; CHECK: ret void
; CHECK-NEXT: }
;
; CHECK-DAG: ![[MDDC]] = distinct !{![[MDDC]], ![[DC:[0-9]+]]}
; CHECK-DAG: ![[DC]] = !{!"kit.gv.device.code", i32 4}
; CHECK-DAG: ![[MDKP]] = distinct !{![[MDKP]], ![[KP:[0-9]+]]}
; CHECK-DAG: ![[KP]] = !{!"kit.gv.kernel.properties", i32 4, !"[[KNAME]]"}

define void @ppp(i64 %m, i64 %n, i64 %p) {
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
  %i3 = phi i64 [ 0, %body2 ], [ %inc3, %latch3 ]
  detach within %sr3, label %body3, label %latch3

body3:
  call void @ext3(i64 %i1, i64 %i2, i64 %i3)
  reattach within %sr3, label %latch3

latch3:
  %inc3 = add i64 %i3, 1
  %cmp3 = icmp eq i64 %inc3, %p
  br i1 %cmp3, label %exit3, label %header3, !llvm.loop !8

exit3:
  sync within %sr3, label %end3

end3:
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

declare void @ext3(i64, i64, i64)

!0 = distinct !{!0, !2, !3, !4, !5, !6}
!1 = distinct !{!1, !2, !3, !7}
!2 = !{!"tapir.loop.target", i32 4}
!3 = !{!"tapir.loop.spawn.strategy", i32 3}
!4 = !{!"tapir.loop.lowering.enabled"}
!5 = !{!"tapir.loop.perfect.depth", i32 3}
!6 = !{!"tapir.loop.perfect.level", i32 1}
!7 = !{!"tapir.loop.perfect.level", i32 2}
!8 = distinct !{!8, !2, !3, !9}
!9 = !{!"tapir.loop.perfect.level", i32 3}
