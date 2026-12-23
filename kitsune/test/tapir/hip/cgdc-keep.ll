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
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -disable-output \
; RUN:            -passes='kit-cgdc'
; RUN: not ls -l %t/kit-hip-*.*
;
; ------------------------------------------------------------------------------
;
; Check that when the -cgdc-keep-files option is used, the intermediate files
; are not deleted after use.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=default -cgdc-keep-files
; RUN: ls %t/kit-hip-*.* | sort | FileCheck %s
; RUN: rm -f %t/*
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-format=bin -cgdc-keep-files
; RUN: ls %t/kit-hip-*.* | sort | FileCheck %s
; RUN: rm -f %t/*
;
; CHECK: {{^.+[.]amdgpu[.]so$}}
; CHECK-NEXT: {{^.+[.]o$}}
; CHECK-NOT: {{^.+$}}
;
; ------------------------------------------------------------------------------
