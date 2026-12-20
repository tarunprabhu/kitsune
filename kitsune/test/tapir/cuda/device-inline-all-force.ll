; Check that the command line option to force inline all device functions
; (including those that have the noinline attribute) is handled correctly.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes='emb-prepare' -emb-inline-all-force \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK: define {{.+}} @device_func{{.+}} #[[ATTRS:[0-9]+]]
; CHECK: attributes #[[ATTRS]] = {
; CHECK-SAME: alwaysinline
; CHECK-NOT: noinline

define i64 @device_func(i64 %n) #0 !kit.func !0 {
  ret i64 %n
}

attributes #0 = { noinline }

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.device"}
