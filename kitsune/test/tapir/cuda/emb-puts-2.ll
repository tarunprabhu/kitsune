; When multiple calls to puts exist, only a single global containing the format
; string should be created.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-runtime-bc=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK: @[[FMT:.+]] = private unnamed_addr constant [4 x i8] c"%s\0A\00"
;
; CHECK: call i32 @vprintf(
; CHECK-SAME: ptr @[[FMT]]
; CHECK: call i32 @vprintf(
; CHECK-SAME: ptr @[[FMT]]
; CHECK: ret void

@.str.1 = constant [7 x i8] c"Line 1\00", align 1
@.str.2 = constant [7 x i8] c"Line 2\00", align 1

declare i32 @puts(ptr)

define void @f() {
entry:
  %call1 = call i32 @puts(ptr @.str.1)
  %call2 = call i32 @puts(ptr @.str.2)
  ret void
}
