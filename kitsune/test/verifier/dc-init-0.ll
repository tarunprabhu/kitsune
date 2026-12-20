; Global variables with the device.code attribute can have zero initializers
;
; RUN: llvm-as %s -o /dev/null 2>&1 | FileCheck %s --allow-empty
;
; CHECK-NOT: {{.+}}

@dc.cuda = constant [0 x i8] zeroinitializer, !kit.gv !0
@dc.hip = constant [0 x i8] zeroinitializer, !kit.gv !2

!0 = distinct !{!0, !1}
!1 = !{!"kit.gv.device.code", i32 2}
!2 = distinct !{!2, !3}
!3 = !{!"kit.gv.device.code", i32 4}
