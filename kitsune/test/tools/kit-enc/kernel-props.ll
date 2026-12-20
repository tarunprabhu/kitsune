; If the input bitcode has one or more kernel functions, a global variable
; containing the kernel properties will be created for each kernel function. The
; properties themselves will not be computed.
;
; RUN: %kit-enc --tapir=hip %s | FileCheck %s
;
; CHECK-DAG: @[[GV1:.+]] = private unnamed_addr constant { i64, i64, i64, i64 } zeroinitializer, !kit.gv ![[GVATTRS1:[0-9]+]]
;
; CHECK-DAG: @[[GV2:.+]] = private unnamed_addr constant { i64, i64, i64, i64 } zeroinitializer, !kit.gv ![[GVATTRS2:[0-9]+]]
;
; CHECK-DAG: ![[GVATTRS1]] = distinct !{![[GVATTRS1]], ![[KP1:[0-9]+]]}
; CHECK-DAG: ![[KP1]] = !{!"kit.gv.kernel.properties", i32 4, !"kernel1"}
;
; CHECK-DAG: ![[GVATTRS2]] = distinct !{![[GVATTRS2]], ![[KP2:[0-9]+]]}
; CHECK-DAG: ![[KP2]] = !{!"kit.gv.kernel.properties", i32 4, !"kernel2"}

define void @device() !kit.func !0 {
  ret void
}

define void @kernel1() !kit.func !1 {
  ret void
}

define void @kernel2() !kit.func !2 {
  ret void
}

!0 = distinct !{!0, !3}
!1 = distinct !{!1, !4}
!2 = distinct !{!2, !4}
!3 = !{!"kit.func.device"}
!4 = !{!"kit.func.kernel", i32 4}
