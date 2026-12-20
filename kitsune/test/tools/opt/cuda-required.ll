; REQUIRES: kitsune-cuda
;
; When passing --tapir=cuda to opt directly, some options are required by the
; 'tapir-lowering' and 'kit-lowering' meta-passes. Check that an appropriate
; error is emitted when these options are not provided.
;
; RUN: not opt --tapir=cuda %s -disable-output \
; RUN:     -passes='tapir-lowering<O1>' 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ARCH
;
; RUN: not opt --tapir=cuda %s -disable-output \
; RUN:     --tapir-cuda-arch=sm_86 \
; RUN:     -passes='tapir-lowering<O1>' 2>&1 \
; RUN:     | FileCheck %s --check-prefix=RUNTIME-BC
;
; ARCH: error: option '--tapir-cuda-arch' must be provided exactly once
; RUNTIME-BC: error: option '--tapir-cuda-runtime-bc' must be provided exactly once
