; When passing --tapir=custom to opt directly, some options are required by the
; 'tapir-lowering' and 'kit-lowering' meta-passes. Check that an appropriate
; error is emitted when these options are not provided.
;
; RUN: not opt --tapir=custom %s -disable-output \
; RUN:     -passes='tapir-lowering<O1>' 2>&1 \
; RUN:     | FileCheck %s --check-prefix=PLUGIN
;
; PLUGIN: error: option '--tapir-plugin' must be provided exactly once
