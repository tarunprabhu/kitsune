; REQUIRES: kitsune-hip
;
; When passing --tapir=hip to opt directly, some options are required by the
; 'tapir-lowering' and 'kit-lowering' meta-passes. Check that an appropriate
; error is emitted when these options are not provided.
;
; RUN: not opt --tapir=hip %s -disable-output \
; RUN:     -passes='tapir-lowering<O1>' 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ARCH
;
; RUN: not opt --tapir=hip %s -disable-output \
; RUN:     --tapir-hip-arch=gfx90c \
; RUN:     -passes='tapir-lowering<O1>' 2>&1 \
; RUN:     | FileCheck %s --check-prefix=RUNTIME-BCS
;
; ARCH: error: option '--tapir-hip-arch' must be provided exactly once
; RUNTIME-BCS: error: option '--tapir-hip-runtime-bcs' must be provided exactly once
