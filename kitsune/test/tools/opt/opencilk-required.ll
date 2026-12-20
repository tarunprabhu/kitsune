; REQUIRES: kitsune-opencilk
;
; When passing --tapir=opencilk to opt directly, some options are required by
; the 'tapir-lowering' and 'kit-lowering' meta-passes. Check that an appropriate
; error is emitted when these options are not provided.
;
; RUN: not opt --tapir=opencilk %s -disable-output \
; RUN:     -passes='tapir-lowering<O1>' 2>&1 \
; RUN:     | FileCheck %s --check-prefix=RUNTIME-BC
;
; RUNTIME-BC: error: option '--tapir-opencilk-runtime-bc' must be provided exactly once
