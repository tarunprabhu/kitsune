; Check that device functions are resolved correctly. This is a very basic test.
; We really should do something a bit more comprehensive
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' %s \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; FIXME: Kitsune does not yet support fast math functions on AMDGPU
; XFAIL: *

declare float @sinf(float)
declare float @cosf(float)

define void @f(float %x) {
  %call1 = call fast float @sinf(float %x)
  %call2 = call fast float @cosf(float %y)
  ret void
}
