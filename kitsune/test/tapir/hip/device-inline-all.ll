; Check that the command line option to inline all device functions is handled
; correctly.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -passes='emb-prepare' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s -check-prefixes ALL,DEFAULT
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -passes='emb-prepare' -emb-inline-all \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s -check-prefixes ALL,INLINE
;
; ALL-LABEL: @id
; ALL-SAME: #[[ATTRS_ID:[0-9]+]]
; ALL-SAME: !kit.func ![[MD_ID:[0-9]+]]
;
; ALL-LABEL: @inc
; ALL-SAME: #[[ATTRS_INC:[0-9]+]]
; ALL-SAME: !kit.func ![[MD_INC:[0-9]+]]
;
; DEFAULT-DAG: attributes #[[ATTRS_INC]] = { nounwind "
; DEFAULT-DAG: attributes #[[ATTRS_ID]] = { noinline nounwind "
;
; ALL-DAG: ![[DEVICE:[0-9]+]] = !{!"kit.func.device"}
; ALL-DAG: ![[MD_INC]] = distinct !{![[MD_INC]], ![[DEVICE]]}
; ALL-DAG: ![[MD_ID]] = distinct !{![[MD_ID]], ![[DEVICE]]}
;
; INLINE-DAG: attributes #[[ATTRS_INC]] = { alwaysinline nounwind "
; INLINE-DAG: attributes #[[ATTRS_ID]] = { noinline nounwind "

; Function Attrs: noinline
define i64 @id(i64 %n) #0 !kit.func !1 {
  ret i64 %n
}

define i64 @inc(i64 %n) !kit.func !2 {
  %res = add i64 %n, 1
  ret i64 %res
}

attributes #0 = { noinline }

!0 = !{!"kit.func.device"}
!1 = distinct !{!1, !0}
!2 = distinct !{!2, !0}
