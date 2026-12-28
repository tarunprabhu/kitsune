; Check that when debug info is available and functions containing forall loops
; are inlined, the names of the kernel functions are derived from the inlined
; location.
;
; The LLVM IR below is obtained from the following C code. Line numbers have
; been included for reference.
;
;       1| #include <kitsune.h>
;       2|
;       3| void f(long n) {
;       4|   forall (long i = 0; i < n; i++) {
;       5|     ...
;       6|   }
;       7| }
;       8|
;       9| void g1(long n) {
;      10|   f(n);
;      11| }
;      12|
;      13| void g2(long n) {
;      14|   f(n);
;      15| }
;
; RUN: opt --tapir=cuda -passes='module-inline,kit-loop-spawning' -S %s \
; RUN:     | FileCheck %s
;
; CHECK: @[[KERN_F:.+]] = {{.+}} c"__kitcuda_loop_test_c_4_3_{{[0-9]}}\00"
; CHECK: @[[KERN_G1:.+]] = {{.+}} c"__kitcuda_loop_test_c_10_3_{{[0-9]}}\00"
; CHECK: @[[KERN_G2:.+]] = {{.+}} c"__kitcuda_loop_test_c_14_3_{{[0-9]}}\00"
;
; CHECK-LABEL: @f
; CHECK: call {{.+}} @llvm.kit.async.gpu.kernel.launch
; CHECK-SAME: ptr @[[KERN_F]]
;
; CHECK-LABEL: @g1
; CHECK: call {{.+}} @llvm.kit.async.gpu.kernel.launch
; CHECK-SAME: ptr @[[KERN_G1]]
;
; CHECK-LABEL: @g2
; CHECK: call {{.+}} @llvm.kit.async.gpu.kernel.launch
; CHECK-SAME: ptr @[[KERN_G2]]

define void @f(i64 %n) !dbg !10 {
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
  br i1 %cmp, label %sync, label %header, !dbg !15, !llvm.loop !30

sync:
  sync within %sr, label %exit

exit:
  ret void
}

define void @g1(i64 %n) !dbg !16 {
  call void @f(i64 %n), !dbg !18
  ret void
}

define void @g2(i64 %n) !dbg !19 {
  call void @f(i64 %n), !dbg !21
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.c", directory: "/tmp")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!10 = distinct !DISubprogram(name: "f", scope: !1, type: !11, unit: !0)
!11 = !DISubroutineType(types: !12)
!12 = !{null, !13}
!13 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!14 = distinct !DILexicalBlock(scope: !10, file: !1, line: 6, column: 3)
!15 = !DILocation(line: 4, column: 3, scope: !14)
!16 = distinct !DISubprogram(name: "g1", scope: !1, type: !11, unit: !0)
!17 = distinct !DILexicalBlock(scope: !16, file: !1, line: 11, column: 3)
!18 = !DILocation(line: 10, column: 3, scope: !17)
!19 = distinct !DISubprogram(name: "g2", scope: !1, type: !11, unit: !0)
!20 = distinct !DILexicalBlock(scope: !19, file: !1, line: 13, column: 3)
!21 = !DILocation(line: 14, column: 3, scope: !20)
!30 = distinct !{!30, !15, !60, !61, !62, !63, !64}
!40 = distinct !{!40, !18, !60, !61, !62, !63, !64}
!50 = distinct !{!50, !21, !60, !61, !62, !63, !64}
!60 = !{!"tapir.loop.target", i32 2}
!61 = !{!"tapir.loop.spawn.strategy", i32 3}
!62 = !{!"tapir.loop.perfect.depth", i32 1}
!63 = !{!"tapir.loop.perfect.level", i32 1}
!64 = !{!"tapir.loop.lowering.enabled"}
