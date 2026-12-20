; Check that calls to printf are lowered correctly.
;
; We run optimizations after resolving libdevice calls to make things easier to
; check.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc \
; RUN:     | opt -O1 -S \
; RUN:     | FileCheck %s
;
; CHECK-DAG: @[[FMT:.+]] = constant [9 x i8] c"%ld: %s\0A\00"
; CHECK-DAG: @[[STR:.+]] = constant [12 x i8] c"Hello world\00"
;
; CHECK-LABEL: @f
; CHECK-SAME: i64 %[[N:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: call i64 @__ockl_printf_begin(i64 0)
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[FMT]]
; CHECK-NEXT: call i64 @__ockl_printf_append_args
; CHECK-SAME: i64 %[[N]]
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[STR]]
; CHECK-NEXT: ret void

@.fmt = constant [9 x i8] c"%ld: %s\0A\00", align 1
@.str = constant [12 x i8] c"Hello world\00", align 1

declare i32 @printf(ptr, ...)

define void @f(i64 %n) {
entry:
  %call = call i32 (ptr, ...) @printf(ptr @.fmt, i64 %n, ptr @.str)
  ret void
}
