; Check that the correct attributes have been added to and removed from the
; device function(s).
;
; NOTE: We don't yet fully understand which attributes are actually needed for
; correctness or beneficial for performance. For the immediate future, the
; checks in this test will have to be updated to correctly reflect what HipABI
; does.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-arch=gfx906 \
; RUN:           --tapir-hip-features="+wavefrontsize32,+atomic-fadd-rtn-insts" \
; RUN:           -passes='emb-prepare' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK: define {{.+}}@device_func(
; CHECK-SAME: #[[ATTRS:[0-9]+]]
; CHECK-SAME: !kit.func ![[MD:[0-9]+]]
; CHECK: attributes #[[ATTRS]] = {
; CHECK-NOT: "personality"
; CHECK-NOT: "tune-cpu"
; CHECK-NOT: uwtable
; CHECK-SAME: nounwind
; CHECK-SAME: "target-cpu"="gfx906"
; CHECK-SAME: "target-features"="+wavefrontsize32,+atomic-fadd-rtn-insts"

; CHECK: ![[MD]] = distinct !{![[MD]], ![[DEVICE:[0-9]+]]}
; CHECK: ![[DEVICE]] = !{!"kit.func.device"}

declare i32 @mypersonality(...)

define void @device_func() #0 personality ptr @mypersonality !kit.func !0 {
  ret void
}

attributes #0 = { uwtable "target-cpu"="x86-64" "target-features"="+sse2" "tune-cpu"="generic" }

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.device"}
