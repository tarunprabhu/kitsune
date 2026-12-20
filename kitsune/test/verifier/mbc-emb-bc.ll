; The commands below will generate an embedded bitcode module that itself
; contains embedded bitcode. This is not allowed.
;
; NOTE: The bitcode embedded within the "top level" embedded bitcode is actually
; valid. Right now, it doesn't make a difference because the verifier will fail
; if it finds any global variable with the `bit.code` attribute in the embedded
; module. Just to avoid having this test spuriously fail if the verifier gets
; stricter, we must ensure that *all* the bitcode in this test is valid, no
; matter how many levels deep it is embedded.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | %kit-enc --tapir=cuda \
; RUN:     | not llvm-as -o /dev/null 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: embedded module: cannot contain embedded bitcode
; CHECK-NEXT: from global variable '.kit.emb.bc'
