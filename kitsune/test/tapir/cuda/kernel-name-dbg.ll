; Check that the names of the outlined kernel functions are as expected when
; compiled with debug info.
;
; NOTE: At this time, the generated name is obtained from the source file and
; debug info, if available. The approach currently used still runs (low) risk of
; collisions with other function names. Eventually, we will switch to some form
; of name mangling to eliminate the change of collisions. When that happens,
; this test may need to be updated/removed.
;
; RUN: opt --tapir=cuda -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-DAG: define {{.+}} @__kitcuda_loop_test_c_6_3_{{[0-9]}}(
; CHECK-DAG: define {{.+}} @__kitcuda_loop_test_c_11_3_{{[0-9]}}(
; CHECK-DAG: define {{.+}} @__kitcuda_loop_test_c_14_3_{{[0-9]}}(

define void @f1(i64 %n) !dbg !10 {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync, label %header, !dbg !15, !llvm.loop !30

sync:
  sync within %sr, label %exit

exit:
  ret void
}

define void @f2(i64 %n) !dbg !16 {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i1 = phi i64 [ 0, %entry ], [ %inc1, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc1 = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc1, %n
  br i1 %cmp1, label %sync, label %header, !dbg !19, !llvm.loop !40

sync:
  sync within %sr, label %preheader2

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
  br i1 %cmp2, label %sync2, label %header2, !dbg !20, !llvm.loop !50

sync2:
  sync within %sr2, label %exit

exit:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.c", directory: "/tmp")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!10 = distinct !DISubprogram(name: "f1", scope: !1, type: !11, unit: !0)
!11 = !DISubroutineType(types: !12)
!12 = !{null, !13}
!13 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!14 = distinct !DILexicalBlock(scope: !10, file: !1, line: 6, column: 3)
!15 = !DILocation(line: 6, column: 3, scope: !14)
!16 = distinct !DISubprogram(name: "f2", scope: !1, type: !11, unit: !0)
!17 = distinct !DILexicalBlock(scope: !16, file: !1, line: 11, column: 3)
!18 = distinct !DILexicalBlock(scope: !16, file: !1, line: 13, column: 3)
!19 = !DILocation(line: 11, column: 3, scope: !17)
!20 = !DILocation(line: 14, column: 3, scope: !18)
!30 = distinct !{!30, !15, !60, !61, !62, !63, !64}
!40 = distinct !{!40, !19, !60, !61, !62, !63, !64}
!50 = distinct !{!50, !20, !60, !61, !62, !63, !64}
!60 = !{!"tapir.loop.target", i32 2}
!61 = !{!"tapir.loop.spawn.strategy", i32 3}
!62 = !{!"tapir.loop.perfect.depth", i32 1}
!63 = !{!"tapir.loop.perfect.level", i32 1}
!64 = !{!"tapir.loop.lowering.enabled"}
