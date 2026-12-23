; Check that the intermediate files generated during codegen are not deleted if
; the -cgdc-keep-files option is provided.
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
; RUN:     | opt --tapir=cuda -passes='kit-cgdc' -disable-output
; RUN: not ls -l %t/kit-cuda-*.*
;
; ------------------------------------------------------------------------------
;
; Check that when the -cgdc-keep-files option is used, the temporary files used
; by the various cuda code generation utilities (ptxas, fatbinary etc.) are not
; deleted after use.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=bin -cgdc-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=ptx -cgdc-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=fb -cgdc-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=fbc -cgdc-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=fbptx -cgdc-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=fbptxc -cgdc-keep-files
; RUN: ls %t/kit-cuda-*.* | sort | FileCheck %s -check-prefixes=BIN,FB,PTX
; RUN: rm -rf %t/*
;
; BIN: {{^.+[.]cubin$}}
; FB: {{^.+[.]cufatbin$}}
; PTX: {{^.+[.]ptx$}}
;
; ------------------------------------------------------------------------------
