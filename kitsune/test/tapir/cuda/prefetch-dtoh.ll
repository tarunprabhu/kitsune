; Check that the prefetch pass inserts device-to-host prefetch calls correctly.
;
; FIXME:
; Currently, we do not insert such prefetch calls, so the checks here ensure
; that this call is not inserted. The test code itself is crafted to ensure that
; the array is accessed on the host after the forall loop, so when we do
; implement device-to-host prefetches, one is likely to be inserted. When we do
; implement this, this comment should be updated/removed.
;
; RUN: opt --tapir=cuda -passes='kit-prefetch' --tapir-gpu-prefetch=true -S %s \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: ptr %[[STREAM:[^,]+]]
; CHECK-SAME: ptr %[[BUF:[^)]+]]
; CHECK-NEXT: call ptr @llvm.kit.async.gpu.prefetch.htod(i32 2,
; CHECK-SAME: ptr %[[BUF]]
; CHECK-NEXT: call {{.+}} @llvm.kit.async.gpu.kernel.launch(i32 2,
; CHECK-SAME: ptr %[[BUF]]
; CHECK-NOT: call {{.+}} @llvm.kit.async.gpu.prefetch.dtoh(i32 2,
; CHECK-NEXT: call void @ext(ptr %[[BUF]])
; CHECK-NEXT: ret void
;
; -----------------------------------------------------------------------------

@.name = constant [7 x i8] c"kernel\00"

declare void @ext(ptr %buf)

define void @f(ptr %stream, ptr %buf) {
  call ptr (i32, ptr, ptr, i64, i64, i64, i32, ptr, ptr, ...) @llvm.kit.async.gpu.kernel.launch(i32 2, ptr null, ptr @.name, i64 128, i64 0, i64 -1, i32 24, ptr null, ptr %stream, ptr %buf)
  call void @ext(ptr %buf)
  ret void
}
