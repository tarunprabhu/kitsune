; If both a global variable containing embedded bitcode and a global variable
; containing kernel properties exist with the same tapir target, an appropriate
; function must exist in the embedded module.
;
; The embedded bitcode will contain a kernel function named "kernel1". The
; command below replaces the reference to kernel1 which will result in a
; reference to a non-existent kernel.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | sed 's/i32 2, \!"kernel1"/i32 2, \!"kernel2"/g' \
; RUN:     | not llvm-as -o /dev/null 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: attribute 'kit.gv.kernel.properties': invalid value at index '1'
; CHECK-SAME: Kernel function does not exist in embedded module

define void @kernel1() !kit.func !0 {
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.kernel", i32 2}
