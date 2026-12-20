; Check that the correct attributes have been added to and removed from the
; device function(s).
;
; NOTE: We don't yet fully understand which attributes are actually needed for
; correctness or beneficial for performance. For the immediate future, the
; checks in this test will have to be updated to correctly reflect what CudaABI
; does.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_72 \
; RUN:           --tapir-cuda-features="+ptx87" \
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
; CHECK-SAME: "target-cpu"="sm_72"
; CHECK-SAME: "target-features"="+ptx87,+sm_72"

; CHECK: ![[MD]] = distinct !{![[MD]], ![[DEVICE:[0-9]+]]}
; CHECK: ![[DEVICE]] = !{!"kit.func.device"}

declare i32 @mypersonality(...)

define void @device_func() #0 personality ptr @mypersonality !kit.func !0 {
  ret void
}

attributes #0 = { uwtable "target-cpu"="x86-64" "target-features"="+sse2" "tune-cpu"="generic" }

!0 = distinct !{!0, !1}
!1 = !{!"kit.func.device"}
