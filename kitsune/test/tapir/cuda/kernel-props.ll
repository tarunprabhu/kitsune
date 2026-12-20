; Check that the kernel properties pass updates the initializer of the kernel
; properties global variable.
;
; The kernel has been crafted to capture as many interesting properties as
; possible. If the number of captures properties changes, this test should be
; updated accordingly.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes='kit-kernel-properties' -S \
; RUN:     | FileCheck %s
;
; CHECK: @[[GV:.+]] = private unnamed_addr constant { i64, i64, i64, i64 }
; CHECK-SAME: { i64 3, i64 1, i64 2, i64 0 }
; CHECK-SAME: !kit.gv ![[GVATTRS:[0-9]+]]
;
; CHECK-DAG: ![[GVATTRS]] = distinct !{![[GVATTRS]], ![[KP:[0-9]+]]}
; CHECK-DAG: ![[KP]] = !{!"kit.gv.kernel.properties", i32 2, !"kernel"}

declare void @ext(i64)

define void @device(i64 %n) !kit.func !2 {
  %inc = add i64 %n, 1
  call void @ext(i64 %inc)
  ret void
}

define void @kernel(ptr %buf.c, ptr %buf.a, ptr %buf.b, i64 %n) !kit.func !0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  br label %body

body:
  %addr.a = getelementptr double, ptr %buf.a, i64 %i
  %addr.b = getelementptr double, ptr %buf.b, i64 %i
  %a = load double, ptr %buf.a
  %b = load double, ptr %buf.b
  %sum = fadd double %a, %b
  %addr.c = getelementptr double, ptr %buf.c, i64 %i
  store double %sum, ptr %addr.c
  %mul = mul i64 %i, 2
  call void @device(i64 %mul, double %sum)
  br label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop, !llvm.loop !4

exit:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.kernel", i32 1}
!2 = distinct !{!2, !3}
!3 = !{!"kit.func.device"}
!4 = distinct !{!4}
