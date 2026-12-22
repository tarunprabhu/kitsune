; Only PHI nodes are allowed in the header of a tapir loop. However, debug
; instructions are permitted.
;
; NOTE: The calls to the debug info intrinsics will be automatically upgraded to
; DbgRecord's when this file is parsed. But we keep this test around in case
; that ever changes.
;
; RUN: opt -passes=kit-verify-prelower -disable-output %s 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{^.+$}}

define void @f(i64 %n) !dbg !4 {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  call void @llvm.dbg.declare(metadata i64 %i, metadata !9, metadata !DIExpression()), !dbg !11
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc = add nuw i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !dbg !17, !llvm.loop !15

exit:
  sync within %sr, label %end

end:
  ret void, !dbg !17
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "-", directory: "")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "f", scope: !1, type: !6, unit: !0, retainedNodes: !8)
!6 = !DISubroutineType(types: !7)
!7 = !{}
!8 = !{!9}
!9 = !DILocalVariable(name: "n", arg: 1, scope: !4, file: !1, line: 20, type: !10)
!10 = !DIBasicType(name: "unsigned long", size: 64, encoding: DW_ATE_unsigned)
!11 = !DILocation(line: 20, scope: !4)
!12 = !DILocation(line: 22, column: 3, scope: !4)
!15 = distinct !{!15, !12, !16, !18, !19}
!16 = !{!"tapir.loop.target", i32 1}
!17 = !DILocation(line: 26, column: 1, scope: !4)
!18 = !{!"tapir.loop.perfect.level", i32 1}
!19 = !{!"tapir.loop.perfect.depth", i32 1}
