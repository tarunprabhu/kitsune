; Check that the --tapir-gpu-prefetch option is handled correctly
;
; RUN: opt --tapir=cuda --tapir-gpu-prefetch=true -passes=kit-prefetch -S %s \
; RUN:     | FileCheck %s -check-prefixes=COMMON,PREFETCH
;
; RUN: opt --tapir=cuda --tapir-gpu-prefetch=false -passes=kit-prefetch -S %s \
; RUN:     | FileCheck %s -check-prefixes=COMMON,NOPREFETCH

@.name = constant [7 x i8] c"kernel\00"

; COMMON-LABEL: @nolaunch
; COMMON-NEXT: ret void
define void @nolaunch() {
  ret void
}

; COMMON-LABEL: @launch
; PREFETCH-NEXT: call {{.+}} @llvm.kit.async.gpu.prefetch.htod
; NOPREFETCH-NOT: call {{.+}} @llvm.kit.async.gpu.prefetch.htod
; COMMON-NEXT: call {{.+}} @llvm.kit.async.gpu.kernel.launch
; COMMON-NEXT: ret void
define void @launch(ptr %stream) {
  call ptr (i32, ptr, ptr, i64, i64, i64, i32, ptr, ptr, ...) @llvm.kit.async.gpu.kernel.launch(i32 2, ptr null, ptr @.name, i64 128, i64 0, i64 -1, i32 24, ptr null, ptr %stream, ptr null)
  ret void
}

; COMMON-LABEL: @noptr
; PREFETCH-NOT: call {{.+}} @llvm.kit.async.gpu.prefetch.htod
; NOPRFETCH-NOT: call {{.+}} @llvm.kit.async.gpu.prefetch.htod
; COMMON-NEXT: call {{.+}} @llvm.kit.async.gpu.kernel.launch
; COMMON-NEXT: ret void
define void @noptr(ptr %stream) {
  call ptr (i32, ptr, ptr, i64, i64, i64, i32, ptr, ptr, ...) @llvm.kit.async.gpu.kernel.launch(i32 2, ptr null, ptr @.name, i64 128, i64 0, i64 -1, i32 24, ptr null, ptr %stream)
  ret void
}
