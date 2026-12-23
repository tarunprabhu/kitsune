; Check that the external programs invoked when compiling embedded bitcode are
; passed the correct command-line arguments.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -disable-output 2>&1 \
; RUN:     | FileCheck %s
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=default \
; RUN:           -disable-output 2>&1 \
; RUN:     | FileCheck %s
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=bin \
; RUN:           -disable-output 2>&1 \
; RUN:     | FileCheck %s
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | not opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fb \
; RUN:           -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ERROR
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | not opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fbc \
; RUN:           -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ERROR
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | not opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=ptx \
; RUN:           -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ERROR
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | not opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fbptx \
; RUN:           -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ERROR
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | not opt --tapir=hip --tapir-hip-arch=gfx906 --tapir-lld=ld.lld \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fbptxc \
; RUN:           -disable-output 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ERROR
;
; CHECK: lld{{[^ ]*}}
; CHECK-SAME: -flavor gnu
; CHECK-SAME: -m elf64_amdgpu
; CHECK-SAME: --no-undefined
; CHECK-SAME: -shared
; CHECK-SAME: --eh-frame-hdr
; CHECK-SAME: --plugin-opt=-amdgpu-internalize-symbols
; CHECK-SAME: --plugin-opt=-mcpu=gfx906
; CHECK-SAME: -o {{.+}}.so
; CHECK-SAME: {{.+}}.o
;
; ERROR: device code format '{{.+}}' not valid for tapir target 'hip'
