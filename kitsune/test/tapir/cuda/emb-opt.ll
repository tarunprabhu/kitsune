; Check that the emb-optimize pass works as expected on embedded bitcode
; modules. We check various optimization levels, but we don't check for specific
; transformations at the various levels - just that some optimizations are
; performed.
;
; The current implementation simply uses a standard sequence of LLVM passes, but
; if that ever changes, this test should be updated to test something more
; specific.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:    | opt --tapir=cuda -passes='emb-optimize' -emb-O0 \
; RUN:    | %kit-mbc -S \
; RUN:    | FileCheck %s --check-prefix=COMMON,O0
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:    | opt --tapir=cuda -passes='emb-optimize' -emb-O1 \
; RUN:    | %kit-mbc -S \
; RUN:    | FileCheck %s --check-prefix=COMMON,O123
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:    | opt --tapir=cuda -passes='emb-optimize' -emb-O2 \
; RUN:    | %kit-mbc -S \
; RUN:    | FileCheck %s --check-prefix=COMMON,O123
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:    | opt --tapir=cuda -passes='emb-optimize' -emb-O3 \
; RUN:    | %kit-mbc -S \
; RUN:    | FileCheck %s --check-prefix=COMMON,O123

; COMMON-LABEL: @dce
; COMMON-SAME: float %[[X:[^)]+]]
; O0-NEXT: fadd float %[[X]], 1.000000e+00
; O123-NOT: fadd
; COMMON-NEXT: ret void
define void @dce(float %x) !kit.func !1 {
  %inc = fadd float %x, 1.000000
  ret void
}

; COMMON-LABEL: @loopelim
; COMMON-SAME: i64 %[[BEG:[^)]+]]
; COMMON-NEXT: [[ENTRY:.+]]:
; O0-NEXT: %end = add i64 %[[BEG]], 1
; O0-NEXT: br label %[[LOOP:.+]]
; O0-EMPTY:
; O0-NEXT: [[LOOP:.+]]:
; O0-NEXT: %[[I:.+]] = phi i64
; O0-NEXT: call void @ext(i64 %[[I]])
; O0-NEXT: add i64 %[[I]], 1
; O0-NEXT: icmp eq
; O0-NEXT: br i1 %{{.+}}, label %[[EXIT:.+]], label %[[LOOP]]
; O0-EMPTY:
; O0-NEXT: [[EXIT]]:
; O123-NEXT: call void @ext(i64 %[[BEG]])
; COMMON-NEXT: ret void
define void @loopelim(i64 %beg) !kit.func !2 {
entry:
  %end = add i64 %beg, 1
  br label %loop

loop:
  %i = phi i64 [ %beg, %entry ], [ %inc, %loop ]
  call void @ext(i64 %i)
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %end
  br i1 %cmp, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

declare void @ext(i64)

!0 = distinct !{!0}
!1 = distinct !{!1, !3}
!2 = distinct !{!2, !4}
!3 = !{!"kit.func.kernel", i32 1}
!4 = !{!"kit.func.device"}
