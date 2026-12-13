; Check that the kit.gpu.warp.active intrinsic is lowered correctly.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes='emb-lower-intrinsics' -S \
; RUN:         --tapir=hip --tapir-hip-arch=gfx1103 \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s --check-prefixes=CHECK,W32
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes='emb-lower-intrinsics' -S \
; RUN:         --tapir=hip --tapir-hip-arch=gfx90a \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s --check-prefixes=CHECK,W64

; CHECK-LABEL: @f1
; W32-NEXT: %[[ACTIVE:.+]] = call i32 @llvm.ctpop.i32(i32 -1)
; W64-NEXT: %[[ACTIVE64:.+]] = call i64 @llvm.ctpop.i64(i64 -1)
; W64-NEXT: %[[ACTIVE:.+]] = trunc i64 %[[ACTIVE64]] to i32
; CHECK-NEXT: ret void
define void @f1() {
  %1 = call i32 @llvm.kit.gpu.warp.active(i32 4, i64 -1)
  ret void
}

; CHECK-LABEL: @f2
; CHECK-SAME: i64 %[[MASK:[^)]+]]
; W32-NEXT: %[[MASK32:.+]] = trunc i64 %[[MASK]] to i32
; W32-NEXT: %[[ACTIVE:.+]] = call i32 @llvm.ctpop.i32(i32 %[[MASK32]])
; W64-NEXT: %[[ACTIVE64:.+]] = call i64 @llvm.ctpop.i64(i64 %[[MASK]])
; W64-NEXT: %[[ACTIVE:.+]] = trunc i64 %[[ACTIVE64]] to i32
; CHECK-NEXT: ret i32 %[[ACTIVE]]
define i32 @f2(i64 %mask) {
  %1 = call i32 @llvm.kit.gpu.warp.active(i32 4, i64 %mask)
  ret i32 %1
}
