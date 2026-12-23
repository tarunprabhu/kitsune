; At the time of writing, ptxas does not support "optimized debugging". This is
; when -O<N> and -g are both provided to ptxas and where <N> is greater than 0.
; If one does provide, say -O2 -g to ptxas, it will fail with an error. However,
; --tapir=cuda requires optimizations in order to generate correct code. To work
; around this, if the backend finds debug information in the code, it
; automatically sets the ptxas optimization level to 0, unless the ptxas
; optimization level has been explicitly set by the user.
;
; RUN: %kit-enc --tapir=cuda -g %s \
; RUN:     | opt --tapir=cuda -passes='kit-cgdc' -disable-output \
; RUN:           -cgdc-### 2>&1 \
; RUN:     | FileCheck %s --check-prefixes ALL,DEFAULT
;
; RUN: %kit-enc --tapir=cuda -g %s \
; RUN:     | not opt --tapir=cuda -passes='kit-cgdc' -disable-output \
; RUN:           -cgdc-### -cgdc-ptxas-O3 2>&1 \
; RUN:     | FileCheck %s --check-prefixes ALL,OVERRIDE
;
; ALL: /ptxas
; DEFAULT-SAME: --opt-level 0
; OVERRIDE-SAME: --opt-level 3
; OVERRIDE: Optimized debugging not supported

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @f() {
  ret void, !dbg !6
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "-", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "f", scope: !1, file: !1, type: !4, unit: !0)
!4 = !DISubroutineType(types: !5)
!5 = !{}
!6 = !DILocation(line: 1, column: 4, scope: !3)
