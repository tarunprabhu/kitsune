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
; RUN:           -passes='kit-cgfb' -cgfb-format=bin -cgfb-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgfb' -cgfb-format=ptx -cgfb-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgfb' -cgfb-format=fb -cgfb-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgfb' -cgfb-format=fbc -cgfb-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgfb' -cgfb-format=fbptx -cgfb-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgfb' -cgfb-format=fbptxc -cgfb-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; BIN: {{^.+[.]cubin$}}
; FB: {{^.+[.]cufatbin$}}
; PTX: {{^.+[.]ptx$}}
;
; ------------------------------------------------------------------------------
