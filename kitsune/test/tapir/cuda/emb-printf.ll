; Check that calls to printf are lowered correctly.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK: %[[TYPE:.+]] = type { i64, ptr }
;
; CHECK-DAG: @[[FMT:.+]] = constant [9 x i8] c"%ld: %s\0A\00"
; CHECK-DAG: @[[STR:.+]] = constant [12 x i8] c"Hello world\00"
;
; CHECK: %[[ARGS:.+]] = alloca %[[TYPE]]
; CHECK-DAG: %[[ARG0:.+]] = getelementptr %[[TYPE]], ptr %[[ARGS]], i64 0, i32 0
; CHECK-DAG: store i64 %{{.+}}, ptr %[[ARG0]]
; CHECK-DAG: %[[ARG1:.+]] = getelementptr %[[TYPE]], ptr %[[ARGS]], i64 0, i32 1
; CHECK-DAG: store ptr @[[STR]], ptr %[[ARG1]]
; CHECK: call i32 @vprintf(ptr @[[FMT]], ptr %[[ARGS]])
; CHECK-NOT: @printf

@.fmt = constant [9 x i8] c"%ld: %s\0A\00"
@.str = constant [12 x i8] c"Hello world\00"

declare i32 @printf(ptr, ...)

define void @f(i64 %n) {
  %call = call i32 (ptr, ...) @printf(ptr @.fmt, i64 %n, ptr @.str)
  ret void
}
