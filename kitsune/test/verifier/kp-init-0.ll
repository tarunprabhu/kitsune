; The initializer of global variables with the `kernel.properties` attribute can
; be zero.
;
; RUN: llvm-as %s -o /dev/null 2>&1 | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

@0 = constant [1 x i8] zeroinitializer, !kit.gv !0

!0 = distinct !{!0, !1}
!1 = !{!"kit.gv.kernel.properties", i32 2, !"ucl"}
