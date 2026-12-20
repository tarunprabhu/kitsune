; It is ok to have a global variable with the kernel.properties attribute that
; does not have a corresponding embedded bitcode global. The global containing
; embedded bitcode will be removed after the embedded device code is generated,
; but the global with the kernel properties will not.
;
; RUN: llvm-as %s -o /dev/null 2>&1 \
; RUN:     | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

@0 = constant { i64, i64, i64, i64 } zeroinitializer, !kit.gv !0
@1 = constant { i64, i64, i64, i64 } zeroinitializer, !kit.gv !1

!0 = distinct !{!0, !2}
!1 = distinct !{!1, !3}
!2 = !{!"kit.gv.kernel.properties", i32 2, !"birmingham"}
!3 = !{!"kit.gv.kernel.properties", i32 4, !"cardiff"}
