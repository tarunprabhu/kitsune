; Check that Kitsune's address spaces are stripped from the kernel module when
; the prepare pass is run.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes='emb-prepare' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-NOT: addrspace(67)

define ptr addrspace(67) @f(ptr addrspace(67) %buf, i64 %n) {
  %addr = getelementptr double, ptr addrspace(67) %buf, i64 %n
  ret ptr addrspace(67) %addr
}
