; Check that the prefetch pass inserts host-to-device prefetch calls correctly.
; Currently, we do not compute the number of bytes to be prefetched and always
; pass -1 indicating that the runtime should compute the number of bytes to be
; prefetched. If this changes, this test must be updated.
;
; RUN: opt --tapir=cuda -passes='kit-prefetch' --tapir-gpu-prefetch=true -S %s \
; RUN:     | FileCheck %s
;
; CHECK-LABEL: @f
; CHECK-SAME: ptr %[[STREAM:[^,]+]]
; CHECK-SAME: ptr %[[SOURCE:[^,]+]]
; CHECK-SAME: ptr %[[DEST:[^)]+]]
; CHECK-NEXT: call ptr @llvm.kit.async.gpu.prefetch.htod(i32 2, ptr %[[SOURCE]], i64 -1, ptr %[[STREAM]])
; CHECK-NEXT: call ptr @llvm.kit.async.gpu.prefetch.htod(i32 2, ptr %[[DEST]], i64 -1, ptr %[[STREAM]])
; CHECK-NEXT: call {{.+}} @llvm.kit.async.gpu.kernel.launch(i32 2,
; CHECK-SAME: ptr %[[SOURCE]]
; CHECK-SAME: ptr %[[DEST]]
; CHECK-NEXT: ret void
;
; -----------------------------------------------------------------------------

@.name = constant [7 x i8] c"kernel\00"

define void @f(ptr %stream, ptr %src, ptr %dst) {
  call ptr (i32, ptr, ptr, i64, i64, i64, i32, ptr, ptr, ...) @llvm.kit.async.gpu.kernel.launch(i32 2, ptr null, ptr @.name, i64 128, i64 0, i64 -1, i32 24, ptr null, ptr %stream, ptr %src, ptr %dst)
  ret void
}
