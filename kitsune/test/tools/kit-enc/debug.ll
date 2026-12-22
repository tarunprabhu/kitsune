; Check that minimal debug info is added correctly if requested.
;
; RUN: %kit-enc --tapir=cuda -g | FileCheck %s
; RUN: %kit-enc --tapir=hip -g | FileCheck %s
;
; CHECK: !llvm.dbg.cu = !{![[UNIT:[0-9]+]]}
; CHECK: !llvm.module.flags = !{![[FLAGS:[0-9]+]]}
;
; CHECK: ![[UNIT]] = distinct !DICompileUnit
; CHECK-SAME: language: DW_LANG_C11
; CHECK-SAME: file: ![[FILE:[0-9]+]]
; CHECK-SAME: emissionKind: FullDebug
;
; CHECK: ![[FILE]] = !DIFile
; CHECK-SAME: filename: "-"
; CHECK-SAME: directory: ""
;
; CHECK: ![[FLAGS]] = !{i32 2, !"Debug Info Version", i32 3}
