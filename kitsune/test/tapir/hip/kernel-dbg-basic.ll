; Check that debug information makes it to the kernel module. This checks some
; basic debug info nodes.
;
; RUN: opt --tapir=hip -passes='kit-loop-spawning' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: define {{.*}}amdgpu_kernel void @__kithip_loop_test_c_13_3_{{[0-9]}}
; CHECK-SAME: !dbg ![[SUBP2:[0-9]+]]
; CHECK: br i1 %cmp2
; CHECK-SAME: !dbg ![[LOOP2:[0-9]+]], !llvm.loop
;
; CHECK-LABEL: define {{.*}}amdgpu_kernel void @__kithip_loop_test_c_11_3_{{[0-9]}}
; CHECK-SAME: !dbg ![[SUBP1:[0-9]+]]
; CHECK: br i1 %cmp1
; CHECK-SAME: !dbg ![[LOOP1:[0-9]+]], !llvm.loop
;
; FIXME: There is a bug in the debug handling that results in two
; DICompileUnit's being created. In fact, one DICompileUnit is created for
; each kernel. It seems like most of the debug information from the parent
; function also gets copied over into the kernel module - this is, obviously,
; immensely wasteful. Nevertheless, we check for that here expecting this to
; fail when we eventually fix the issue.
;
; CHECK: ![[CU1:[0-9]+]] = distinct !DICompileUnit(language: DW_LANG_C11, file: ![[FILE:[0-9]+]],
; CHECK: ![[FILE]] = !DIFile(filename: "test.c", directory: "/tmp")
; CHECK: ![[CU2:[0-9]+]] = distinct !DICompileUnit(language: DW_LANG_C11, file: ![[FILE]],
;
; CHECK: ![[SUBP2]] = distinct !DISubprogram(name: "f"
; CHECK-SAME: scope: ![[FILE]]
; CHECK-SAME: unit: ![[CU1]]
; CHECK: ![[LOOP2]] = !DILocation(line: 13, column: 3
;
; CHECK: ![[SUBP1]] = distinct !DISubprogram(name: "f"
; CHECK-SAME: scope: ![[FILE]]
; CHECK-SAME: unit: ![[CU2]]
; CHECK: ![[LOOP1]] = !DILocation(line: 11, column: 3

define void @f(i64 %n) !dbg !10 {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i1 = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i1, 1
  %cmp1 = icmp eq i64 %inc, %n
  br i1 %cmp1, label %sync, label %header, !dbg !31, !llvm.loop !40

sync:
  sync within %sr, label %preheader2

preheader2:
  br label %header2, !dbg !45

header2:
  %i2 = phi i64 [ 0, %preheader2 ], [ %inc2, %latch2 ]
  detach within %sr, label %body2, label %latch2

body2:
  reattach within %sr, label %latch2

latch2:
  %inc2 = add i64 %i2, 1
  %cmp2 = icmp eq i64 %inc2, %n
  br i1 %cmp2, label %sync2, label %header2, !dbg !45, !llvm.loop !51

sync2:
  sync within %sr, label %exit

exit:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.c", directory: "/tmp")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!10 = distinct !DISubprogram(name: "f", scope: !1, type: !12, unit: !0)
!12 = !DISubroutineType(types: !13)
!13 = !{null, !15}
!15 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!21 = distinct !DILexicalBlock(scope: !10, file: !1, line: 11, column: 3)
!25 = distinct !DILexicalBlock(scope: !10, file: !1, line: 13, column: 3)
!31 = !DILocation(line: 11, column: 3, scope: !21)
!40 = distinct !{!40, !31, !42, !55, !56, !57, !58}
!42 = !{!"tapir.loop.lowering.enabled"}
!45 = !DILocation(line: 13, column: 3, scope: !25)
!51 = distinct !{!51, !45, !42, !55, !56, !57, !58}
!55 = !{!"tapir.loop.target", i32 4}
!56 = !{!"tapir.loop.spawn.strategy", i32 3}
!57 = !{!"tapir.loop.perfect.depth", i32 1}
!58 = !{!"tapir.loop.perfect.level", i32 1}
