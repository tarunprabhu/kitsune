; Check that sramecc is handled correctly when compiling embedded bitcode.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld --tapir-hip-sramecc=any \
; RUN:           -passes='kit-cgdc' -cgdc-### -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefixes ALL,ANY
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld --tapir-hip-sramecc=on \
; RUN:           -passes='kit-cgdc' -cgdc-### -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefixes ALL,ON
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld --tapir-hip-sramecc=off \
; RUN:           -passes='kit-cgdc' -cgdc-### -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefixes ALL,OFF
;
; ALL: --plugin-opt=-mcpu={{[^:]+}}
; ANY-NOT: :sramecc+
; ANY-NOT: :sramecc-
; ON-SAME: :sramecc+
; OFF-SAME: :sramecc-
