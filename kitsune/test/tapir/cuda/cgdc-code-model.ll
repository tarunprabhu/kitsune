; Check that the code model in the target machine is set correctly when
; compiling embedded bitcode.
;
; At this time, we always use the small code model. It is unlikely that we will
; ever use anything else, or make this configurable.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-debug-target-machine 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: Code model: small
