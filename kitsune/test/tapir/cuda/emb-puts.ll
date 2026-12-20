; Check that calls to puts are lowered correctly.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; Calls to puts(s) are lowered to the equivalent of printf("%s\n", s). This will
; result in a global variable being created for the format string.
;
; CHECK: %[[TYPE:.+]] = type { ptr }
;
; CHECK-DAG: @[[FMT:.+]] = private unnamed_addr constant [4 x i8] c"%s\0A\00"
; CHECK-DAG: @[[STR:.+]] = constant [7 x i8] c"Line 1\00"
;
; CHECK-LABEL: @f
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[ARGS:.+]] = alloca %[[TYPE]]
; CHECK-NEXT: %[[ARG0:.+]] = getelementptr %[[TYPE]], ptr %[[ARGS]], i64 0, i32 0
; CHECK-NEXT: store ptr @[[STR]], ptr %[[ARG0]]
; CHECK-NEXT: call i32 @vprintf(ptr @[[FMT]], ptr %[[ARGS]])
; CHECK-NEXT: ret void

@.str = constant [7 x i8] c"Line 1\00", align 1

declare i32 @puts(ptr)

define void @f() {
entry:
  %call = call i32 @puts(ptr @.str)
  ret void
}
