; The kit-indvars pass should add a canonical induction variable to the tapir
; loop. It does not do anything to the existing primary induction variable. That
; effectively becomes a secondary IV.
;
; The loop in the function counts down in the range [3n, n). The canonical
; induction variable must, therefore, count up from [0, 2n).
;
; RUN: opt -passes='kit-indvars' -S %s | FileCheck %s

; CHECK-LABEL: @f
; CHECK-SAME: i32 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[SR:.+]] = call token @llvm.syncregion.start()
; CHECK-NEXT: %[[N3:.+]] = mul i32 %[[N]], 3
; CHECK-NEXT: %[[N2:.+]] = shl i32 %[[N]], 1
; CHECK-NEXT: br label %[[HEADER:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[HEADER]]:
; CHECK-NEXT: %[[C:.+]] = phi i32
; CHECK-SAME: [ 0, %[[ENTRY]] ]
; CHECK-SAME: [ %[[NEXTC:.+]], %[[LATCH:.+]] ]
; CHECK-NEXT: %[[I:.+]] = phi i32
; CHECK-SAME: [ %[[N3]], %[[ENTRY]] ]
; CHECK-SAME: [ %[[NEXTI:.+]], %[[LATCH]] ]
; CHECK-NEXT: detach within %[[SR]], label %[[BODY:.+]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BODY]]:
; CHECK-NEXT: call void @ext(i32 %[[I]])
; CHECK-NEXT: reattach within %[[SR]], label %[[LATCH]]
; CHECK-EMPTY:
; CHECK-NEXT: [[LATCH]]:
; CHECK-NEXT: %[[NEXTI]] = sub i32 %[[I]], 1
; CHECK-NEXT: %[[CMPI:.+]] = icmp eq i32 %[[NEXTI]], %[[N]]
; CHECK-NEXT: %[[NEXTC]] = add i32 %[[C]], 1
; CHECK-NEXT: %[[CMPC:.+]] = icmp eq i32 %[[NEXTC]], %[[N2]]
; CHECK-NEXT: br i1 %[[CMPC]], label %[[SYNC:.+]], label %[[HEADER]]
; CHECK-SAME: !llvm.loop ![[LOOP:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SYNC]]:
; CHECK-NEXT: sync within %[[SR]]

; CHECK-DAG: ![[DEPTH:[0-9]+]] = !{!"tapir.loop.perfect.depth", i32 1}
; CHECK-DAG: ![[LEVEL:[0-9]+]] = !{!"tapir.loop.perfect.level", i32 1}
; CHECK-DAG: ![[TARGET:[0-9]+]] = !{!"tapir.loop.target", i32 1}

; CHECK-DAG: ![[LOOP]] = distinct !{![[LOOP]], ![[TARGET]], ![[DEPTH]], ![[LEVEL]]}

define void @f(i32 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  %n3 = mul i32 %n, 3
  br label %header

header:
  %i = phi i32 [ %n3, %entry ], [ %next.i, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(i32 %i)
  reattach within %sr, label %latch

latch:
  %next.i = sub i32 %i, 1
  %cmp.i = icmp eq i32 %next.i, %n
  br i1 %cmp.i, label %sync, label %header, !llvm.loop !3

sync:
  sync within %sr, label %exit

exit:
  ret void
}

declare void @ext(i32)

!0 = !{!"tapir.loop.target", i32 1}
!1 = !{!"tapir.loop.perfect.depth", i32 1}
!2 = !{!"tapir.loop.perfect.level", i32 1}
!3 = distinct !{!3, !0, !1, !2}
