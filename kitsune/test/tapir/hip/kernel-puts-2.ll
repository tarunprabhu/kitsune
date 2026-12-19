; When multiple calls to puts exist, only a single global containing the format
; string should be created.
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
; CHECK-DAG: @[[FMT:.+]] = {{.+}} c"%s\0A\00"
; CHECK-DAG: @[[STR1:.+]] = {{.+}} c"Line 1\00"
; CHECK-DAG: @[[STR2:.+]] = {{.+}} c"Line 2\00"
;
; CHECK-LABEL: @f
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: call i64 @__ockl_printf_begin(i64 0)
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[FMT]]
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[STR1]]
; CHECK-NEXT: call i64 @__ockl_printf_begin(i64 0)
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[FMT]]
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[STR2]]
; CHECK-NEXT: ret void

@.str.1 = private unnamed_addr constant [7 x i8] c"Line 1\00", align 1
@.str.2 = private unnamed_addr constant [7 x i8] c"Line 2\00", align 1

declare i32 @puts(ptr)

define void @f() {
entry:
  %call1 = call i32 @puts(ptr @.str.1)
  %call2 = call i32 @puts(ptr @.str.2)
  ret void
}
