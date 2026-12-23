; When creating the target machine to be used for code generation, some target
; options are set explicitly. Check that these options are as expected.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes='kit-cgdc' -disable-output \
; RUN:           -cgdc-debug-target-options 2>&1 \
; RUN:     | FileCheck %s
;
; CHECK: AllowFPOpFusion: standard
