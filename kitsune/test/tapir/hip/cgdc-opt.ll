; Check that valid cgdc optimization levels are handled correctly.
;
; ------------------------------------------------------------------------------
; If a -cgdc-O<N> option is not provided, use the optimization level from the
; main tapir target options.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-arch=gfx90a --tapir-lld=ld.lld -S \
; RUN:           --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='tapir-lowering<O1>,kit-cgdc' -disable-output \
; RUN:           -cgdc-debug-target-machine 2>&1 \
; RUN:     | FileCheck %s --check-prefix O1
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-arch=gfx90a --tapir-lld=ld.lld -S \
; RUN:           --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='tapir-lowering<O3>,kit-cgdc' -disable-output \
; RUN:           -cgdc-debug-target-machine 2>&1 \
; RUN:     | FileCheck %s --check-prefix O3
;
; ------------------------------------------------------------------------------
; Otherwise, check that the optimization level makes it to the target machine.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-O0 -cgdc-debug-target-machine 2>&1 \
; RUN:     | FileCheck %s --check-prefix O0
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-O1 -cgdc-debug-target-machine 2>&1 \
; RUN:     | FileCheck %s --check-prefix O1
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-O2 -cgdc-debug-target-machine 2>&1 \
; RUN:     | FileCheck %s --check-prefix O2
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-O3 -cgdc-debug-target-machine 2>&1 \
; RUN:     | FileCheck %s --check-prefix O3
;
; ------------------------------------------------------------------------------
;
; O0: Optimization level: none (O0)
; O1: Optimization level: less (O1)
; O2: Optimization level: default (O2)
; O3: Optimization level: aggressive (O3)
;
; ------------------------------------------------------------------------------
;
; RUN: not opt --tapir=hip -passes='kit-cgdc' -cgdc-Os %s 2>&1 \
; RUN:     | FileCheck %s --check-prefix OS
;
; RUN: not opt --tapir=hip -passes='kit-cgdc' -cgdc-Oz %s 2>&1 \
; RUN:     | FileCheck %s --check-prefix OZ
;
; RUN: not opt --tapir=hip -passes='kit-cgdc' -cgdc-O4 %s 2>&1 \
; RUN:     | FileCheck %s --check-prefix O4
;
; OS: Unknown command line argument '-cgdc-Os'
; OZ: Unknown command line argument '-cgdc-Oz'
; O4: Unknown command line argument '-cgdc-O4'
;
; ------------------------------------------------------------------------------
