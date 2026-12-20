; The verifier should not complain if there are no globals containing device
; code.
;
; RUN: llvm-as %s -o /dev/null

@0 = constant [0 x i8] zeroinitializer
