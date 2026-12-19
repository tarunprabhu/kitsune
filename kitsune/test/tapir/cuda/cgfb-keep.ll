; Check that the intermediate files generated during codegen are not deleted if
; the -cgfb-keep-files option is provided.
;
; ------------------------------------------------------------------------------
; RUN: rm -rf %t
; RUN: mkdir -p %t
; RUN: export TMPDIR=%t
; RUN: export TEMP=%t
; RUN: export TMP=%t
;
; ------------------------------------------------------------------------------
;
; Check that the intermediate files are cleaned up by default.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes='kit-cgfb' -disable-output
; RUN: not ls -l %t/kit-cuda-*.*
;
; ------------------------------------------------------------------------------
;
; Check that when the -cgfb-keep-files option is used, the temporary files used
; by the various cuda code generation utilities (ptxas, fatbinary etc.) are not
; deleted after use.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgfb' -cgfb-keep-files
; RUN: ls -l %t/kit-cuda-*.* | FileCheck %s -check-prefix=EXT
; RUN: ls -l %t/kit-cuda-*.* | FileCheck %s -check-prefix=COUNT
;
; EXT-DAG: {{[.]ptx$}}
; EXT-DAG: {{[.]cubin$}}
; EXT-DAG: {{[.]cufatbin$}}
; COUNT-COUNT-3: {{.+}}
;
; ------------------------------------------------------------------------------
